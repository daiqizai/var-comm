"""Reconstruct published estimands from CSVs without importing the benchmark."""
import guard
import csv
import hashlib
import json
import itertools
import numpy as np
from test_dp import check

assert __debug__
OUT = guard.OUT

def read(name):
    def invalid(s):
        raise ValueError(s)
    return json.loads((OUT/(name+'.json')).read_text(),parse_constant=invalid)

def rows(key,n):
    file = OUT/f'stage_b_{key}.csv'
    assert file.stat().st_size<=2_000_000
    with file.open() as fp:
        table = list(csv.reader(fp))[1:]
    assert len(table)==n
    return table

def same(x,y):
    assert np.isfinite(x).all() and np.isfinite(y).all()
    np.testing.assert_allclose(x,y,rtol=1e-8,atol=2e-7)

def main():
    check()
    a = read('stage_a_summary')
    assert a['witness']['trees']==4096
    same([a['witness']['switched'],a['witness']['fixed']['loss'],a['witness']['gain_pct']],
         [1511/1500,7/6,13.657142857])
    for r,old in [(128,25.2712),(256,16.1899)]:
        assert round(a[f'{r}_16']['gain_pct'],4)==old
        assert a[f'{r}_1']['gain_pct']==a[f'{r}_4']['gain_pct']==0
    log = read('holdout_guard_log')
    assert {'A','B'}<=log.keys() and all(v['violations']==0 for v in log.values())
    assert not (OUT/'guard_failures.jsonl').exists()
    m = json.loads(guard.read_dev(guard.MANIFEST))
    people = m['participants']
    subject = np.array(guard.read_dev(m['subject_file']).split(),int)
    assert len(subject)==7352 and np.unique(subject).tolist()==people
    for k,path in m['inertial_files'].items():
        if k.startswith('body_'):
            guard.read_dev(path)
            assert guard.reads[path]==m['inertial_sha256'][k]
    assert len(guard.reads)==8 and guard.reads==log['B']['sha256']
    seeds = (11,29,47)
    panels = list(itertools.product(('equal','four','resid'),(128,256)))
    codecs = 'NA NF NP NO CF CA CO swap shuffle'.split()
    s = read('stage_b_summary')
    ledger = s['integrity']
    for module,digest in ledger['source_sha256'].items():
        assert hashlib.sha256((guard.ROOT/(module+'.py')).read_bytes()).hexdigest()==digest
    assert ledger['device']=='cpu' and ledger['incremental_feedback']==ledger['neural_header']==0
    assert ledger['classical_header']==2 and ledger['passed']
    same(ledger['received_bits'],[r*.4+2*r*.6 for r in (128,256)])
    remaining = set(itertools.product(panels,seeds,range(7)))
    assert ledger['decoded_packets']==20*7352*18
    for item in ledger['runs']:
        f,r = item['fold'],item['short']
        remaining.remove(((item['task'],r),item['seed'],f))
        mask = [m['fold_assignment_7fold_lopo'][str(i)]==f for i in subject]
        n = sum(mask)
        assert n==item['windows'] and item['C_decodes']==8*n and item['N_decodes']==12*n
        for model,pairs in [('C',4),('N',6)]:
            assert item[model+'_ledger']==[[r//8,n],[2*r//8,n]]*pairs
        assert item['parameters']==(2*r)*(192+1+96+1+192+96)+193*96+96+192+96+97*192+192
        v = np.array([list(map(int,word)) for word in item['vectors']])
        ix = np.array(item['allocation_index'])
        assert ix.shape==(4,4,2) and ix.min()==0 and ix.max()<len(v)
        bits = v[ix]
        assert bits.shape==(4,4,2,192) and bits.max()<=6 and bits.min()>=0
        assert np.all(bits[:,:3,0]<=bits[:,:3,1])
        assert np.all(bits.sum(-1)+2==[r,2*r])
        assert item['changed_banks']==(bits[:,1]!=bits[:,2]).any((1,2)).sum()
    assert not remaining
    cells = {(*panel,k):np.full((3,21,8),np.nan) for panel in panels for k in codecs}
    for t,r,k,seed,u,*z in rows('endpoints',3402):
        cells[t,int(r),k][seeds.index(int(seed)),people.index(int(u))] = np.array(z,float)
    ep,loss = {},{}
    for key,z in cells.items():
        t,r,k = key
        assert np.isfinite(z).all() and z.min()>0
        if k in ('NF','CF','NO','CO'):
            same(z[:,:,:4],z[:,:,4:])
        if k=='swap':
            same(z,np.roll(cells[t,r,'NA'],4,axis=-1))
        if k=='CA' and not any(i['changed_banks'] for i in ledger['runs']):
            same(z,cells[t,r,'CF'])
        prob = [.16,.24,.24,.36] if k=='NP' else [.28,.12,.12,.48]
        w = 4 if t=='four' else 1
        loss[key] = (z[...,::2]*w+z[...,1::2])@np.array(prob)/(w+1)
        ep[key] = (z[...,:4]*np.repeat(prob[:2],2)+z[...,4:]*np.repeat(prob[2:],2))/[.4,.4,.6,.6]
        p = s['panels'][f'{t}_{r}']
        same(p['loss'][k],loss[key].mean())
        same(np.ravel(p['endpoints'][k]),ep[key].mean((0,1)))
    seen = set()
    for t,r,k,seed,*z in rows('by_seed',162):
        key,j = (t,int(r),k),seeds.index(int(seed))
        seen.add((key,j))
        same(np.array(z,float),[loss[key][j].mean(),*ep[key][j].mean(0)])
    assert len(seen)==162
    seen.clear()
    for t,r,k,u,n,*z in rows('per_participant',1134):
        key,i = (t,int(r),k),people.index(int(u))
        seen.add((key,i))
        assert int(n)==(subject==int(u)).sum()
        v = loss[key][:,i]
        same(np.array(z,float),[v.mean(),*v])
    assert len(seen)==1134
    # Directly resample rows, independently of the frequency-weight implementation.
    draws = np.random.default_rng(80147).integers(0,21,(10000,21))
    def boot(v):
        return np.r_[v.mean(),v[draws].mean(1)]
    def gain(a,b):
        return 100*(boot(b)-boot(a))/boot(b)
    family = {}
    for t,r in panels:
        p = s['panels'][f'{t}_{r}']
        d = {k:loss[t,r,k].mean(0) for k in codecs}
        a,b = d['NA'],d['CA']
        assert p['participant_wins']==(a<b).sum()
        assert p['seed_wins']==(loss[t,r,'NA'].mean(1)<loss[t,r,'CA'].mean(1)).sum()
        est = dict(advantage=gain(a,b),classical=gain(b,d['CF']),neural=gain(a,d['NF']),
                   shuffle=gain(d['shuffle'],d['NF']),swap=gain(d['swap'],d['NF']),
                   placebo=gain(d['NP'],d['NF']))
        est['increment'] = est['neural']-est['classical']
        est['removal_margin'] = est['neural']/5-est['shuffle']
        for j,seed in enumerate(seeds):
            est[f'seed{seed}'] = gain(loss[t,r,'NA'][j],loss[t,r,'CA'][j])
        for j,name in enumerate(('short_A','short_B','long_A','long_B')):
            est[name] = -gain(ep[t,r,'NA'][:,:,j].mean(0),ep[t,r,'CA'][:,:,j].mean(0))
        for k,v in est.items():
            same(v[0],p['contrasts_pct'][k])
            if t=='equal':
                family[f'{r}_{k}'] = v
        if t=='four':
            family[f'{r}_four_advantage'] = est['advantage']
    b = s['bootstrap']
    assert len(family)==b['family_size']==32 and b['draws']==10000 and b['seed']==80147
    sd = {k:v[1:].std(ddof=1) for k,v in family.items()}
    maxima = np.max([abs(v[1:]-v[0])/sd[k] for k,v in family.items() if sd[k]>1e-12],0)
    q = np.sort(maxima)[9500]
    same(q,b['critical'])
    ci = b['simultaneous95_pct']
    for k,v in family.items():
        same(ci[k],[v[0]-q*sd[k],v[0]+q*sd[k]])
    checks = []
    for r in [128,256]:
        p = s['panels'][f'equal_{r}']
        g = p['contrasts_pct']
        def lo(k):
            return ci[f'{r}_{k}'][0]
        def hi(k):
            return ci[f'{r}_{k}'][1]
        checks.append([g['neural']>=5 and lo('neural')>=2,
                       g['advantage']>=3 and lo('advantage')>=1,
                       g['increment']>0,
                       max(hi(k) for k in ('short_A','short_B','long_A','long_B'))<=3,
                       lo('placebo')>=-1 and hi('placebo')<=1 and g['neural']>0 and g['removal_margin']>=0,
                       p['participant_wins']>=15 and p['seed_wins']==3 and family[f'{r}_four_advantage'][0]>0,
                       True,g['increment']>=2 and lo('increment')>0])
    passing = np.all(checks,axis=0)[:7]
    passing[2] &= np.any(np.array(checks)[:,-1])
    verdict = read('gate_verdict')
    assert verdict['gates']=={f'C1-G{i+1}':'PASS' if v else 'FAIL' for i,v in enumerate(passing)}
    assert verdict['verdict']==('PASS' if passing.all() else 'KILL')
    guard.certify('verify')
    print('Verified 3402 endpoint rows, 126 fold runs, 32 simultaneous intervals, 7 gates, zero violations')

if __name__=='__main__':
    main()
