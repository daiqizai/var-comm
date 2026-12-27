"""Independent audit: no producer imports, no OCR, no fitting on evaluation labels."""
import argparse
from collections import Counter
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import re
import zlib

import numpy as np

POINTS = {'0':0, '0.25':1, '0.5':2, '0.75':3, '1':4}
CODES = ['X','E','U','K','Blind','Fixed','TrueR','Shuffled']
TESTS = [(a,b) for a in ['E','TrueR'] for b in ['U','K','Shuffled','Fixed']]
N = 2000


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_lines(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def numeric(value):
    value = str(value).strip().replace('−','-').translate(str.maketrans('','',', ')).rstrip('%')
    if not value or set(value)-set('0123456789.+-'):
        return None
    try:
        return Decimal(value)
    except InvalidOperation:
        return None


def compare(pred, truth):
    if not pred:
        return 0,0
    x,y = numeric(pred),numeric(truth)
    if x is None or y is None:
        v = int(pred.strip().casefold()==str(truth).strip().casefold())
        return v,v
    return int(x==y), int(20*abs(x-y)<=abs(y))


def coverage(rows):
    reasons = Counter()
    passed = set()
    for r in rows:
        pred = r['clean_answer']
        ok = compare(pred,r['label'])[0]
        reason = 'strict_match' if ok else ('mismatch' if pred else 'abstain')
        check(r['readable']==bool(ok) and reason==r['reason'],'filter mismatch')
        check(all(type(t)==int and 0<=t<16 for t in r['target_cells']), 'bad target')
        if ok:
            check(bool(r['target_cells']),'accepted answer has no direct location')
            passed.add(r['table_cluster_id'])
        reasons[reason] += 1
    count = reasons['strict_match']
    return {'clusters':len(set(r['table_cluster_id'] for r in rows)), 'n':len(rows),
            'reasons':dict(reasons),'passed':count,'readable_clusters':len(passed),
            'rate':count/len(rows) if rows else None}


def wire_check(folder, p, limit, seen):
    key = p['sha256']
    check(re.fullmatch('[0-9a-f]{64}',key) and 0<p['n']<=limit,'length/hash field')
    if key in seen:
        check(seen[key]==p,'inconsistent wire record')
        return
    data = (folder/'wire'/key).read_bytes()
    check(len(data)==p['n'] and sha(data)==key,'wire digest/length mismatch')
    if p['layout']:
        n = int.from_bytes(data[:2],'big')
        check(n==p['layout'],'incorrect layout cost')
        content = zlib.decompress(data[2:n])
        while content:
            check(len(content)>=5 and content[3]<10,'bad record')
            text,content = content[4:].split(b'\0',1)
            text.decode('utf8')
        data = data[n:]
    if p['tile'] is not None:
        check(data and data[0]==p['tile'] and data[0]<16,'bad tile index')
        data = data[1:]
    if data or not p['layout'] or p['tile'] is not None:
        check(data[:4]==b'RIFF' and data[8:12]==b'WEBP' and
              int.from_bytes(data[4:8],'little')==len(data)-8,'bad WebP length')
    seen[key] = p


def ledger(folder, rows, seen):
    firsts = {}
    tiles = {}
    for r in rows:
        cap = r['budget']
        a,b = r['prior']
        check(0<=a<16 and 0<=b<16 and a!=b,'invalid prior')
        arms = r['arms']
        check(arms['Blind']['first']==arms['E']['first'] and
              arms['Blind']['minus']==arms['E']['minus'],'blind ablation mismatch')
        for arm,s in arms.items():
            index = (r['png_sha256'],cap,arm)
            state = (s['first'],s['minus']['second'],r['prior'])
            check(firsts.setdefault(index,state)==state,'query-dependent TX')
            first = s['first']
            wire_check(folder,first,(2 if arm=='U' else 1)*cap,seen)
            if arm.startswith('K'):
                check(0<first['layout']<=int(arm[1:])*cap//100 and first['tile'] in (None,a),
                      'incorrect digital allocation')
            else:
                check(first['layout']==0 and first['tile']==(a if arm=='X' else None),'invalid first')
            if arm=='U':
                check(s['feedback_bytes']==0 and s['request'] is None and
                      s['minus']==s['plus'] and s['plus']['second'] is None,'uniform violation')
                continue
            check(s['feedback_bytes']==1 and type(s['request'])==int and 0<=s['request']<16,'feedback')
            for side,i in [('minus',b if first['tile']==a else a),('plus',s['request'])]:
                pkt = s[side]['second']
                check(pkt['tile']==i and pkt['layout']==0,'feedback/fallback violation')
                wire_check(folder,pkt,cap,seen)
                k = (r['png_sha256'],cap,i)
                check(tiles.setdefault(k,pkt)==pkt,'different coding for same request')


def validate_cal(rows, cal):
    raw = json.dumps(rows,ensure_ascii=False,separators=(',',':'),sort_keys=True).encode()
    check(sha(raw)==cal['calibration_ids'],'calibration digest')
    check(all(r['role']=='dev_cal' for r in rows),'calibration leakage')
    keys = ['E','X','K25','K50','K100']
    endpoints = {}
    objective = {}
    for cap in (1000,1400):
        sub = [r for r in rows if r['budget']==cap]
        coverage(sub)
        good = [r for r in sub if r['readable']]
        m = {k:[sum(compare(r['arms'][k][s]['answer'],r['label'])[0] for r in good)/len(good)
                for s in ('minus','plus')] for k in keys+['U']}
        endpoints[str(cap)] = m
        objective[cap] = (sum(m['E']+m['U']),cap)
    chosen = max(objective,key=objective.get)
    check(endpoints==cal['cal_endpoints'] and cal['budget']==chosen,'bandwidth/calibration mismatch')
    m = endpoints[str(chosen)]
    def best(k,choices):
        return max(choices,key=lambda arm:m[arm][0]*(4-k)+m[arm][1]*k)
    actions = [best(i,keys) for i in range(5)]
    check(cal['adaptive']==actions and cal['shuffled']==actions[::-1] and cal['fixed']==actions[2]
          and cal['alpha_arm']==best(2,keys[2:]),'incorrect action choice')


def contributions(rows,cal):
    """Independent reconstruction with vectorized endpoint differences."""
    n = len(rows)
    values = {}
    for arm in CODES:
        columns = []
        for t,idx in POINTS.items():
            key = {'Fixed':cal['fixed'],'K':cal['alpha_arm'],'TrueR':cal['adaptive'][idx],
                   'Shuffled':cal['adaptive'][4-idx]}.get(arm,arm)
            column = []
            for r in rows:
                a = r['arms'][key]
                base = a['first']['n']
                slot1 = min(base,r['budget'])
                outcomes = []
                for s in ('minus','plus'):
                    o = a[s]
                    extra = o['second']['n'] if o['second'] else 0
                    total = base+extra
                    outcomes.append([*compare(o['answer'],r['label']),total,slot1,total-slot1,
                                     a['first']['layout'],a['feedback_bytes']])
                column.append(outcomes)
            pair = np.array(column)
            columns.append((pair[:,0,:]*(4-idx)+pair[:,1,:]*idx)/4)
        data = np.stack(columns,axis=2)
        for j,metric in enumerate(('strict','relaxed','forward','slot1','slot2','layout','feedback')):
            series = data[:,j,:]
            prefix = f'{arm}/{metric}/'
            for k,i in POINTS.items():
                values[prefix+k] = series[:,i]
            values[prefix+'high'] = (series[:,3]+series[:,4])/2
            values[prefix+'mean'] = series.sum(1)/5
    for k in [*POINTS,'high','mean']:
        for a,b in TESTS+[('E','X'),('E','Blind')]:
            values[f'{a}-{b}/{k}'] = values[f'{a}/strict/{k}']-values[f'{b}/strict/{k}']
    for arm in ['E','Blind']:
        values[arm+'/hit'] = np.array([int(r['arms'][arm]['request'] in r['target_cells']) for r in rows])
    values['target_available'] = np.array([int(len(r['target_cells'])>0) for r in rows])
    values['hit_gain'] = values['E/hit']-values['Blind/hit']
    values['interaction'] = (values['E/strict/1']-values['E/strict/0']
                             -values['X/strict/1']+values['X/strict/0'])
    return values


def recompute(rows,cal):
    if not rows:
        return {}
    labels = [r['table_cluster_id'] for r in rows]
    idx = {g:i for i,g in enumerate(sorted(set(labels)))}
    rng = np.random.Generator(np.random.PCG64(6202603))
    # Assign a multiplicity to each individual question via its resampled table.
    count = len(idx)
    multiplicity = np.zeros((N,count),np.int32)
    draws = rng.integers(0,count,(N,count))
    np.add.at(multiplicity,(np.arange(N)[:,None],draws),1)
    w = multiplicity[:,[idx[g] for g in labels]].astype(float)
    data = contributions(rows,cal)
    matrix = np.stack(list(data.values()),axis=1)
    dist = w.dot(matrix)/w.sum(1)[:,None]
    result = np.vstack([matrix.sum(0)/len(rows),np.percentile(dist,[2.5,97.5],axis=0)])
    return dict(zip(data,result.T))


def adjudicate(m):
    if not m:
        return dict(verdict='INSUFFICIENT_READABLE_DATA')
    hit = bool(m['hit_gain'][0]>=.10)
    reverse = bool(m['interaction'][0]>0 and m['E-X/0'][0]<0 and m['E-X/1'][0]>0)
    failed = set()
    killer = False
    for arm,baseline in TESTS:
        for k in ('mean','high','1','0.75'):
            v,l,_ = m[f'{arm}-{baseline}/{k}']
            if v<.03 or l<=0:
                failed.add(arm)
            if arm=='E' and baseline=='K' and v<.03:
                killer = True
    joint = hit and reverse and len(failed)<2 and not killer
    return dict(hit_gain_pass=hit,reversal_pass=reverse,margin_pass={a:a not in failed for a in ('E','TrueR')},
                joint_pass=joint,verdict='KILLER_WINS_ARCHIVE_PIXEL_CLAIM' if killer else
                ('PASS' if joint else 'JOINT_MMI_FAILED'))


def verify(out,summary,manifest=None,cal_file=None):
    report = json.loads(summary.read_bytes())
    cal = report['calibration']
    check(cal==json.loads((cal_file or out/'calibration.json').read_bytes()),'cal file mismatch')
    check(report['bootstrap']==dict(unit='table_cluster_id',seed=6202603,draws=N,fields=['estimate','p025','p975'])
          and set(report['arms'])==set(CODES) and cal['rho']==[0,.25,.5,.75,1],'protocol drift')
    for f in ('dev_per_sample.jsonl','dev_filter.jsonl'):
        check(sha((out/f).read_bytes())==report['sha256'][f],'file digest mismatch')
    rows = read_lines(out/'dev_per_sample.jsonl')
    check(all(r['budget']==cal['budget'] for r in rows),'wrong budget')
    seen = {}
    ledger(out,rows,seen)
    groups = {'dev_eval':[r for r in rows if r['role']=='dev_eval']}
    if report['eval_only']:
        check(groups['dev_eval']==rows,'unexpected rows in replay')
    else:
        groups.update(dev=rows,dev_cal=[r for r in rows if r['role']=='dev_cal'])
        trials = read_lines(out/'cal_trials.jsonl')
        validate_cal(trials,cal)
        ledger(out,trials,seen)
        check([r for r in trials if r['budget']==cal['budget']]==groups['dev_cal'],'cal selection')
        for b in (1000,1400):
            check([{k:v for k,v in r.items() if k not in ('budget','arms')} for r in trials if r['budget']==b]
                  ==[{k:v for k,v in r.items() if k not in ('budget','arms')} for r in groups['dev_cal']],
                  'inconsistent cal roster')
        for field in ('png_sha256','table_cluster_id'):
            check(not {r[field] for r in groups['dev_cal']}.intersection(
                r[field] for r in groups['dev_eval']),'role overlap')
    check(len(rows)==len({r['qa_id'] for r in rows}),'duplicate question')
    if manifest:
        original = {q['qa_id']:q for q in json.loads(manifest.read_bytes())['questions']
                    if not report['eval_only'] or q['role']=='dev_eval'}
        check(len(original)==len(rows) and all(all(r[k]==v for k,v in original[r['qa_id']].items())
              for r in rows),'manifest disagreement')
    counts = {g:coverage(rs) for g,rs in groups.items()}
    check(counts==report['coverage'],'coverage error')
    filters = read_lines(out/'dev_filter.jsonl')
    check(len(filters)==len(rows),'missing filter rows')
    for f,r in zip(filters,rows):
        check(f.pop('totals')==counts.get('dev',counts['dev_eval']) and
              f.pop('role_totals')==counts[r['role']] and
              f=={k:v for k,v in r.items() if k not in ('budget','arms','prior')},'filter record')
    for g in list(groups):
        if g!='dev':
            groups[g+'_readable'] = [r for r in groups[g] if r['readable']]
    check(set(groups)==set(report['results']) and report['primary']=='dev_eval_readable','wrong groups')
    error = 0.
    fields = 0
    for g,rs in groups.items():
        result = recompute(rs,cal)
        actual = report['results'][g]
        check(result.keys()==actual.keys(),'metric list')
        for k,v in result.items():
            d = float(np.max(np.abs(v-np.asarray(actual[k]))))
            check(len(actual[k])==3 and d<1e-12,f'{g} {k} error {d}')
            error = max(error,d)
            fields += 3
        if g==report['primary']:
            check(adjudicate(result)==report['mmi'],'incorrect verdict')
    return dict(verified=True,questions=len(rows),wire_packets=len(seen),scalars=fields,max_abs_error=error)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for k in ('out_dir','summary_out','manifest','cal_file'):
        parser.add_argument('--'+k,type=Path,required=k in ('out_dir','summary_out'))
    a = parser.parse_args()
    print(json.dumps(verify(a.out_dir,a.summary_out,a.manifest,a.cal_file)))
