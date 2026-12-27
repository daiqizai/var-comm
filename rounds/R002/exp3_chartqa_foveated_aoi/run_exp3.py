"""Complete paired trial, frozen replay, and cluster-weighted development report."""
from collections import Counter
import json
import numpy as np

from reader import score
from trial import GRID, jsonl, run
from vision import arguments, digest, dumps, save

NBOOT = 2000
SEED = 6202603
NAMES = dict(U='Uniform-Full-WebP', X='Exploit-HighPrior-ROI (X)',
             E='Explore-Foveated-Overview (E)', K='Killer-Digital-OCR-Layout',
             Blind='Blind-Feedback-Ablation', Fixed='Best-rho-Blind',
             TrueR='Adaptive-True-rho', Shuffled='Adaptive-Shuffled-rho')
KEYS = ('0','0.25','0.5','0.75','1')
BASES = ('K','U','Fixed','Shuffled')
CANDIDATES = ('TrueR','E')


def coverage(rows):
    n = len(rows)
    count = sum(r['readable'] for r in rows)
    return dict(n=n,passed=count,rate=count/n if n else None,
                reasons=dict(Counter(r['reason'] for r in rows)),
                clusters=len({r['table_cluster_id'] for r in rows}),
                readable_clusters=len({r['table_cluster_id'] for r in rows if r['readable']}))


def metrics(row,cal):
    """All values are question-level contributions before cluster resampling."""
    result = {}
    states = row['arms']
    y = row['label']
    for name in NAMES:
        series = []
        for j,p in enumerate(GRID):
            key = {'TrueR':cal['adaptive'][j],'Shuffled':cal['shuffled'][j],
                   'Fixed':cal['fixed'],'K':cal['alpha_arm']}.get(name,name)
            a = states[key]
            pair = []
            for branch in ['minus','plus']:
                outcome = a[branch]
                strict,relaxed = score(outcome['answer'],y)
                n = a['first']['n']
                second = outcome['second']
                s1 = min(row['budget'],n)
                s2 = second['n'] if second else n-s1
                pair.append(np.array([strict,relaxed,s1+s2,s1,s2,a['first']['layout'],
                                      a['feedback_bytes']],dtype=float))
            series.append((1-p)*pair[0]+p*pair[1])
        for k,v in zip((*KEYS,'mean','high'),[*series,np.mean(series,0),np.mean(series[-2:],0)]):
            for field,value in zip(('strict','relaxed','forward','slot1','slot2','layout','feedback'),v):
                result[f'{name}/{field}/{k}'] = value
    for name in ('E','Blind'):
        result[name+'/hit'] = int(states[name]['request'] in row['target_cells'])
    result['hit_gain'] = result['E/hit']-result['Blind/hit']
    result['target_available'] = int(bool(row['target_cells']))
    for k in (*KEYS,'mean','high'):
        for arm,base in [('E','X'),('E','Blind'),*((a,b) for a in CANDIDATES for b in BASES)]:
            result[f'{arm}-{base}/{k}'] = result[f'{arm}/strict/{k}']-result[f'{base}/strict/{k}']
    result['interaction'] = result['E-X/1']-result['E-X/0']
    return result


def estimate(rows,cal):
    if not rows:
        return {}
    values = [metrics(r,cal) for r in rows]
    labels = list(values[0])
    matrix = np.array([[v[k] for k in labels] for v in values])
    groups,ix = np.unique([r['table_cluster_id'] for r in rows],return_inverse=True)
    n = len(groups)
    totals = np.zeros((n,len(labels)))
    np.add.at(totals,ix,matrix)
    draws = np.random.default_rng(SEED).integers(n,size=(NBOOT,n))
    weights = np.array([np.bincount(d,minlength=n) for d in draws],dtype=float)
    samples = (weights @ totals)/(weights @ np.bincount(ix))[:,None]
    lo,hi = np.quantile(samples,[.025,.975],axis=0)
    return {k:[float(m),float(l),float(h)] for k,m,l,h in zip(labels,matrix.mean(0),lo,hi)}


def decision(m):
    if not m:
        return {'verdict':'INSUFFICIENT_READABLE_DATA'}
    passed = {}
    for a in CANDIDATES:
        passed[a] = all(m[f'{a}-{b}/{k}'][0]>=.03 and m[f'{a}-{b}/{k}'][1]>0
                        for b in BASES for k in ('0.75','1','high','mean'))
    hit = m['hit_gain'][0]>=.1
    reversal = m['E-X/0'][0]<0<m['E-X/1'][0] and m['interaction'][0]>0
    killer = any(m[f'E-K/{k}'][0]<.03 for k in ('0.75','1','high','mean'))
    joint = hit and reversal and any(passed.values()) and not killer
    return dict(hit_gain_pass=hit,reversal_pass=reversal,margin_pass=passed,joint_pass=joint,
                verdict='KILLER_WINS_ARCHIVE_PIXEL_CLAIM' if killer else
                        'PASS' if joint else 'JOINT_MMI_FAILED')


def report(args,rows,cal):
    out = args.out_dir
    sets = {'dev_eval':[r for r in rows if r['role']=='dev_eval']}
    if not args.eval_only:
        sets.update(dev=rows,dev_cal=[r for r in rows if r['role']=='dev_cal'])
    counts = {k:coverage(v) for k,v in sets.items()}
    subset = {k:[r for r in v if r['readable']] for k,v in sets.items() if k!='dev'}
    sets.update({k+'_readable':v for k,v in subset.items()})
    results = {k:estimate(v,cal) for k,v in sets.items()}
    save(out/'dev_filter.jsonl',jsonl(
        dict(**{k:v for k,v in row.items() if k not in ('arms','prior','budget')},
             totals=counts['dev_eval' if args.eval_only else 'dev'],role_totals=counts[row['role']])
        for row in rows))
    summary = dict(experiment='R002-EXP3',eval_only=args.eval_only,arms=NAMES,calibration=cal,
                   coverage=counts,bootstrap=dict(unit='table_cluster_id',draws=NBOOT,seed=SEED,
                   fields=['estimate','p025','p975']),results=results,
                   primary='dev_eval_readable',mmi=decision(results['dev_eval_readable']),
                   sha256={f:digest((out/f).read_bytes()) for f in ['dev_per_sample.jsonl','dev_filter.jsonl']})
    save(args.summary_out,json.dumps(summary,ensure_ascii=False,allow_nan=False,indent=2,sort_keys=True)+'\n')
    print('Coverage',counts,flush=True)
    print('Decision',summary['mmi'],flush=True)
    return summary


if __name__=='__main__':
    args = arguments()
    report(args,*run(args))
