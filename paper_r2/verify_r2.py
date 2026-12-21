"""Run after table generation. Verify the analysis exports without the radio runtime."""
from pathlib import Path
from hashlib import sha256
import json, os
import numpy as np
from scipy.stats import spearmanr
from inference_r2 import infer,holm
os.chdir(Path(__file__).resolve().parent)
def read(name):
    return json.loads(Path('data',name+'_r2.json').read_bytes())

manifest=json.loads(Path('figures/figure_manifest_r2.json').read_bytes())
for name,d in manifest['figures'].items():
    assert sha256(Path('figures',name+'.pdf').read_bytes()).hexdigest()==d['sha256']['pdf']
assert len(manifest['figures'])==6
p=read('results_pareto')
s=read('stats_pareto')['comparisons']
th=read('theorem1_frozen_vs_prog')['comparisons']
nr=0
for left,right in [('S2_PLH_Frozen','A3_Matched_Frozen'),('S2_PLH','A3_Matched')]:
    name=left+'_vs_'+right
    rng=np.random.default_rng(20261216)
    def values(d,arm):
        runs=[p['runs'][key] for key in d[arm]['runs']]
        index={(v['job']['name'],v['job']['seed']):v['metrics'][window] for v in runs}
        return np.array([[index[n,i][metric] for i in family['seeds']] for n in family['names']])
    for scope,family in s[name].items():
        suite,window=scope.split('/')
        for metric,regimes in family['endpoints'].items():
            rec=[]
            for reg,z in regimes.items():
                d=p['groups'][suite+'/'+reg]
                assert d[right]['all']['mean_re']+1e-9>=d[left]['all']['mean_re']
                res=infer(values(d,left)-values(d,right),rng)
                rec.append(res)
                for k in ('delta','bootstrap95','p','exact_count','assignments'):
                    assert np.allclose(res[k],z[k],atol=1e-10,rtol=0),(scope,metric,reg,k)
                for k in res['mixed']:
                    assert np.allclose(res['mixed'][k],z['mixed'][k],atol=1e-10,rtol=0)
                nr+=1
            holm(rec)
            for a,b in zip(rec,regimes.values()):
                assert a['holm_p']==b['holm_p']
    obs=th[name]
    cells=list(obs['cells'].values())
    margin=np.array([z['all']['h_comparator']-z['all']['h']-z['all']['b']*z['mean_L']/z['mean_A'] for z in cells])
    assert np.allclose(margin,[z['all']['delta_thm'] for z in cells])
    for endpoint,v in [('hold','delta_hold_pp'),('psnr','delta_psnr')]:
        y=np.array([z['all'][v] for z in cells])
        checks=obs['checks']['all'][endpoint]
        assert np.sum(np.sign(margin)==np.sign(-y if endpoint=='hold' else y))==checks['correct']
        assert abs(spearmanr(margin,y).statistic-checks['spearman'])<1e-10
    print(name, 'all-frame sign checks',[(k,v['correct'],v['n']) for k,v in obs['checks']['all'].items()])
print(nr,'matched comparisons incl. secondary windows. Bootstrap, sign tests, REML and Holm verified.')
for grid,wins in [(read('theorem1_phase')['grid'],156),(json.loads(Path('data/legacy_integer_phase.json').read_bytes())['integer_grid'],308)]:
    assert len(grid['points'])==494 and sum(z['dominates'] for z in grid['points'])==wins
    for z in grid['points']:
        for a in ('ir','single','plh'):
            assert abs(z[a]['charge']-grid['N'])<1e-8
        assert z['dominates']==all(min(z[q][f] for q in ('ir','single'))-z['plh'][f]>1e-10 for f in ('hold','logD'))
canon=sum(r['summary']['counts']['exact'] for r in read('cross_hardware')['results'] if r['mode']=='canonical')
wire=read('prog_codec_audit')['wire']['summary'].values()
assert all(z['exact']==sum(z['checks'].values()) and z['invalid_terminations']==z['silent_drift']==0 for z in wire)
assert canon+read('partial')['exact']+sum(z['exact'] for z in wire)==20240
assert read('ppv_len_cal')['trials']==489840
guard=read('protocol_proof')
assert guard['exhaustive']['states']==78 and guard['exhaustive']['transitions']==1248
assert guard['simulation']['counts']['unsafe_accepts']==0
assert p['frames']+sum(v['metrics']['frames'] for v in read('results_conv')['runs'])==2035280
print('Verified six immutable PDFs, 988 phase cells, 20,240 canonical checks and exported totals.')

# Independently enumerate the collision-free quotient of the split protocol.
from itertools import product
from collections import Counter
def transition(state,inputs):
    t,old,r,prev,k=state
    first,detail,f1,f2=inputs
    bit=1-t[1] if t else 0
    base,full=(4,bit),(5,bit)
    found=[v for v in (r,prev) if v and v==t]
    assert len(found)<=1
    ok=first and (not t or bool(found))
    send=first!=f1
    delivered=send and detail
    if ok:
        prev,r=t,full if delivered else base
    if ok!=f1:
        old,t,k=t,full if send and delivered!=f2 else base,0
    elif k==2:
        t,old,k=None,None,0
    else:
        k+=1
        if old:
            t,old=old,t
    labels={}
    def canonical(v):
        return (labels.setdefault(v,len(labels)),v[1]) if v else None
    return (*map(canonical,(t,old,r,prev)),k)

todo=[(None,None,None,None,0)]
seen=set(todo)
recovery=Counter()
for q in todo:
    assert not q[2] or not q[3] or q[2][1]!=q[3][1]
    z=q
    for step in range(4):
        if z[0] is None:
            recovery[str(step)]+=1
            break
        z=transition(z,(True,True,False,False))
        if z[0] and z[0]==z[2] and z[4]==0:
            recovery['-1']+=1
            break
    else:
        raise AssertionError(q)
    for inp in product((True,False),repeat=4):
        nxt=transition(q,inp)
        if nxt not in seen:
            seen.add(nxt)
            todo.append(nxt)
assert len(seen)==78 and dict(recovery)==guard['exhaustive']['recovery_counts']
print('Re-enumerated',len(seen),'states and',16*len(seen),'transitions. Recovery histogram matches.')
