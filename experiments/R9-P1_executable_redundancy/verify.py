"""Rebuild the decision from saved session rows without importing the inference code."""
import guard
import csv
import hashlib
import json
import math
from itertools import combinations, product
from collections import Counter
from functools import reduce
from operator import xor
import numpy as np
from common import OUT, BITS, REGIMES, ARMS, KEYS, dump, parity
from filesystem import GorillaFileSystem, SPEC, Invalid, parse
from ring import canonical, source, soundness


def read(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))


def get(name):
    return json.loads((OUT/(name+'.json')).read_text())


def close(a,b):
    np.testing.assert_allclose(a,b,atol=1e-8,rtol=1e-10)


def proof():
    a = get('stage_a_summary')
    close(a['skew_gain_pp'],.073828125)
    assert len(a['miniature'])==12
    for r in a['miniature']:
        m,k = 2**r['b'],r['k']
        weights = [math.comb(k,j)*(m-1)**(k-j) for j in range(k+1)]
        loss = sum(min(i,j)*u*v for i,u in enumerate(weights) for j,v in enumerate(weights))
        close(r['syntax'],1-loss/(2*k*m**(2*k-1)))
        close(r['outcome'],1-.5/m)
        close(r['gain_pp'],100*(r['outcome']-r['syntax']))
    total = 0
    for i,j in combinations(range(8),2):
        values = set()
        p = [0]*8
        for p[i],p[j] in product(range(16),repeat=2):
            values.add(parity(p)&255)
        assert len(values)==256
        total += len(values)
    assert total==a['mds_passed']==7168
    assert soundness()==1000


def normal(p):
    left = list(p)
    result = []
    while left:
        x,j = min((x,j) for j,x in enumerate(left)
                  if all((x-y)%16 not in (0,1,15) for y in left[:j]))
        result.append(left.pop(j))
    return tuple(result)


def scalar_frame(row,regime,winners,recorded):
    """Separate scalar, dictionary-based decoder on sampled saved sources."""
    init = list(bytes.fromhex(row['initial']))
    truth = tuple(int(x,16) for x in row['program'])
    i,j = int(row['e1']),int(row['e2'])
    rank = sorted(range(16),key=lambda k:not init[k])
    tags = {}
    outcomes = []
    states = []
    for x,y in product(range(16),repeat=2):
        p = list(truth)
        p[i],p[j] = x,y
        c,n,sy = init.copy(),0,0
        for t in p:
            if c[t]:
                c[t] -= 1
                c[(t+1)%16] += 1
                n += 1
                sy += rank.index(t)+1
        out = tuple(c)+(n,)+(tuple(p) if regime=='Trace' else ())
        states.append(tuple(c))
        outcomes.append(out)
        for a,v in [('P',parity(p)),('C_active_rank',sy),('C_parity_gf16',parity(p)),
                    ('C_weighted_mod_2',sum(u*5**k for k,u in enumerate(p))),
                    ('C_canon_parity_0',sum(p)),('S',normal(p)),('E',out),('S_raw',tuple(p))]:
            tags.setdefault(a,[]).append(v)
    index = 16*truth[i]+truth[j]
    for a,domain in [('E',b'outcome'),('S',b'canon'),('S_raw',b'raw')]:
        table = []
        for key in KEYS:
            raw = hashlib.shake_256(domain+key).digest(12800)
            table.append([reduce(xor,(int.from_bytes(raw[512*k+2*v:512*k+2*v+2],'little')
                                      for k,v in enumerate(values))) for values in tags[a]])
        tags[a] = table
    for h,b in enumerate(BITS):
        for a in ARMS:
            tables = tags[a] if a in ('S','E','S_raw') else [tags[winners[h] if a=='C' else a]]
            res = []
            for t in tables:
                keep = [k for k,v in enumerate(t) if (v^t[index])%(2**b)==0]
                if a=='P' and b>=8:
                    assert keep==[index]
                mass = Counter(outcomes[k] for k in keep)
                top = [o for o in mass if mass[o]==max(mass.values())]
                res.append([(outcomes[index] in top)/len(top),
                            sum(o[:16]!=states[index] for o in top)/len(top)])
            close(np.mean(res,axis=0),recorded[h,:,ARMS.index(a)])


def ledger():
    data = np.zeros((3,4096,4,2,5))
    frozen = get('stage_b_freeze')
    assert frozen['keys']==[key.hex() for key in KEYS]
    with open('ring.py','rb') as f:
        assert frozen['encoder_sha256']==hashlib.sha256(f.read()).hexdigest()
    assert frozen['pool_sha256']==hashlib.sha256((OUT/'stage_b_calibration_pool.csv').read_bytes()).hexdigest()
    pool = read('stage_b_calibration_pool.csv')
    index = read('stage_b_per_session.csv')
    summary = get('stage_b_summary')
    assert len(index)==len(summary['cells'])==12 and len(pool)==81
    for i,r in enumerate(REGIMES):
        subset = [row for row in pool if row['regime']==r]
        assert len(set(row['candidate'] for row in subset))==27
        winners = frozen['regimes'][r]['winners']
        for j,b in enumerate(BITS):
            win = max(subset,key=lambda v:float(v[f'b{b}']))
            assert win['candidate']==winners[j] and str(b) in win['wins'].split()
            record = index[4*i+j]
            assert record['regime']==r and int(record['b'])==b
            assert hashlib.sha256((OUT/record['file']).read_bytes()).hexdigest()==record['sha256']
            rows = read(record['file'])
            assert len(rows)==int(record['sessions'])==4096
            for n,v in enumerate(rows):
                assert [int(v[k]) for k in ('id','forward','metadata','feedback','tables','P_unique')]==[
                    n,32+b,0,0,16,int(b>=8)]
                data[i,n,j] = [[float(v[a+suffix]) for a in ARMS] for suffix in ('','_wrong')]
            cell = summary['cells'][4*i+j]
            assert (cell['regime'],cell['b'],cell['forward'],cell['winner'])==(r,b,b+32,winners[j])
            for m,key in enumerate(('accuracy','wrong')):
                close(data[i,:,j,m].mean(0)*100,[cell[key][a] for a in ARMS])
        src = read('stage_b_source_'+r+'.csv')
        init,p,holes,_ = source(r,'dev',4096)
        assert len(src)==4096 and len(set(map(tuple,holes)))==28
        for n,v in enumerate(src):
            assert int(v['id'])==n and list(bytes.fromhex(v['initial']))==list(init[n])
            assert [int(c,16) for c in v['program']]==list(p[n])
            assert [int(v['e1']),int(v['e2'])]==list(holes[n])
        assert np.array_equal(canonical(p),[normal(v.tolist()) for v in p])
        for n in (0,2017,4095):
            scalar_frame(src[n],r,winners,data[i,n])
    assert np.isfinite(data).all() and np.all((data>=0)&(data<=1))
    close(data[:2].sum(axis=3),1)
    assert (data[:,:,2:,0,2]==1).all() and (data[:,:,2:,1,2]==0).all()
    return data*100


def intervals(data):
    summary = get('stage_b_summary')
    assert (summary['bootstrap_seed'],summary['resamples'])==(912999,19999)
    rng = np.random.default_rng(912999)
    sims = np.empty((3,20000,4,2,5))
    for i,x in enumerate(data):
        sims[i,0] = x.mean(0)
        for start in range(1,20000,400):
            size = min(400,20000-start)
            ids = rng.integers(4096,size=(size,4096))
            w = np.stack([np.bincount(v,minlength=4096) for v in ids])
            sims[i,start:start+size] = np.tensordot(w,x,axes=1)/4096
    values = {}
    for i,r in enumerate(REGIMES):
        for j,b in enumerate(BITS):
            for m,metric in enumerate(('acc','wrong')):
                for a,arm in enumerate(ARMS):
                    y = sims[i,:,j,m,a]
                    values[r,b,metric,arm] = y
                    for h in range(a+1,5):
                        values[r,b,metric,arm+'-'+ARMS[h]] = y-sims[i,:,j,m,h]
    for b in BITS:
        values['Sparse-Dense',b,'acc','E-S'] = values['Sparse',b,'acc','E-S']-values['Dense',b,'acc','E-S']
    y = np.stack(list(values.values()))
    sd = y[:,1:].std(axis=1,ddof=1)
    sd[sd<1e-10] = 0.
    varying = sd>0
    z = (y[varying,1:]-y[varying,:1])/sd[varying,None]
    critical = np.percentile(abs(z).max(0),95)
    close(critical,summary['critical'])
    rebuilt = {k:[v,s,v-critical*s,v+critical*s] for k,v,s in zip(values,y[:,0],sd)}
    table = read('stage_b_intervals.csv')
    assert len(table)==len(rebuilt)==summary['intervals']==364
    for row in table:
        key = row['regime'],int(row['b']),row['metric'],row['contrast']
        close(rebuilt[key],[float(row[k]) for k in ('estimate','se','lower','upper')])
    def band(r='Sparse',b=4,c='E-S',m='acc'):
        return rebuilt[r,b,m,c][2:]
    tests = (band()[0]>=5,band(c='E-C')[0]>=2 and band(c='E-P')[0]>=2,
             band('Sparse-Dense')[0]>=3,max(map(abs,band('Trace')))<=1,
             band(c='E-C',m='wrong')[1]<=.5,(data[:,:,2:,0,2]==100).all(),band(b=2)[0]>0)
    expected = {f'B1.{i}':'PASS' if check else 'FAIL' for i,check in enumerate(tests,1)}
    assert get('gate_verdict')==dict(gates=expected,decision='PASS' if all(tests) else 'KILL')
    return float(critical)


def sandbox_checks():
    fs = GorillaFileSystem({'root':{'demo':{'type':'directory','contents':{}}}})
    seen = set()
    def call(s):
        v = parse(s)
        seen.add(v[0])
        return fs.call(v)
    assert call('pwd()')=='/demo'
    call("mkdir('d')")
    call("touch('x')")
    call("echo(content='b\\na',file_name='x')")
    assert call("ls()")==('d','x')
    assert call("cat('x')")=='b\na'
    assert call("sort('x')")==('a','b')
    assert call("wc('x',mode='l')")==2
    assert call("head('x',1)")==('b',) and call("tail('x',1)")==('a',)
    assert call("grep(pattern='b',file_name='x')")==('b',)
    call("cp('x','d')")
    assert call("du()")==6 and len(call("find('.')"))==3
    call("mv('x','y')")
    assert call("diff('y','d/x')")==()
    try:
        call("rmdir('d')")
        raise AssertionError('Removed a populated directory')
    except Invalid:
        pass
    call("cd('d')")
    call("rm('x')")
    call("cd('..')")
    call("rmdir('d')")
    assert seen==set(SPEC)


def external():
    sandbox_checks()
    summary = get('stage_c_bfcl_summary')
    frames = read('stage_c_frames.csv')
    sessions = read('stage_c_per_session.csv')
    assert summary['sessions']==120 and summary['fs_sessions']==31 and summary['eligible']==27
    assert len(summary['excluded'])==4 and len(frames)==summary['frames']==524
    assert len(sessions)==54 and len(set(x['cluster'] for x in sessions))==summary['clusters']==27
    assert summary['valid_repairs']==sum(int(x['valid']) for x in frames)
    assert summary['slot_bits']==4096 and summary['tag_bits']==[2,4,8]
    assert summary['feedback']==summary['metadata']==0
    keys = list(frames[0])[5:]
    for row in sessions:
        items = [r for r in frames if (r['session'],r['cluster'],r['erased'])==
                 (row['session'],row['cluster'],row['erased'])]
        masks = set(combinations(range(int(row['length'])),int(row['erased'])))
        assert {tuple(map(int,v['positions'].split())) for v in items}==masks
        assert len(items)==len(masks)==int(row['masks'])
        a = np.array([[float(v[k]) for k in keys] for v in items])
        assert np.isfinite(a).all()
        close(a.mean(0),[float(row[k]) for k in keys])
        for v in items:
            assert 0<int(v['outcomes'])<=int(v['valid'])
            assert int(v['strict_true_count'])<=int(v['true_count'])
            close(float(v['ratio']),int(v['valid'])/int(v['outcomes']))
            assert all(0<=float(v[p+m+str(b)])<=1 for p in ('','strict_')
                       for m in 'ESP' for b in (2,4,8))
    draws = np.random.default_rng(912003).integers(27,size=(19999,27))
    for d,cell in summary['by_erasure'].items():
        rs = sorted((row for row in sessions if row['erased']==d),key=lambda x:x['cluster'])
        assert len(rs)==27 and cell['masks']==sum(int(r['masks']) for r in rs)
        close([np.mean([float(row[k]) for row in rs]) for k in keys],[cell[k] for k in keys])
        for name,ci in cell['paired_pp'].items():
            x = np.array([float(r['E'+name[-1]])-float(r[name[2]+name[-1]]) for r in rs])*100
            close([x.mean(),*np.percentile(x[draws].mean(1),[2.5,97.5])],ci)


def isolation():
    log = get('holdout_guard_log')
    assert log['violations']==0 and log['denied']==[]
    assert set(log['blocked_substrings'])==set(guard.BLOCK)
    for name,info in log['processes'].items():
        assert info['cuda']=='' and info['omp']=='8'
        assert info['dev_reads']==(sorted([guard.MANIFEST,guard.DATA]) if name=='run_stage_c_bfcl.py' else [])
    for path in OUT.glob('*.csv'):
        assert path.stat().st_size<=2_000_000
        for row in read(path.name):
            assert not set(x.lower() for x in row.values()).intersection(
                ('nan','inf','-inf','+inf','infinity','-infinity'))
    for path in OUT.glob('*.json'):
        json.dumps(get(path.stem),allow_nan=False)


if __name__=='__main__':
    assert __debug__
    proof()
    critical = intervals(ledger())
    external()
    isolation()
    result = dict(verification='PASS',critical=critical,intervals=364,session_rows=49152,
                  scalar_replays=9,fs_commands=len(SPEC),frames=524,holdout_violations=0,
                  experiment=get('gate_verdict')['decision'])
    dump('verification',result)
    print(result)
