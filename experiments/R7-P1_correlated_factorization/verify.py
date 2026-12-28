import sys
sys.addaudithook(__import__("guard").audit)
import csv
import json
import numpy as np
import guard

Q = [.001,.05,.15,.25,.35,.48]
METHODS = 'CU CX Fixed Adaptive DPVQ Receiver Charged ResFixed ResAdaptive ResCU ResCX'.split()
KEYS = 'u c res add epe mse'.split()


def load(name):
    def reject(value):
        raise ValueError(value)
    return json.loads((guard.OUT/(name+'.json')).read_text(),parse_constant=reject)


def table(name):
    path = guard.OUT/(name+'.csv')
    assert path.stat().st_size<2_000_000
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key,v in row.items():
            assert v
            if key not in ('scene','method','code1','code2','target','side','model','style','raw_regime'):
                assert np.isfinite(float(v)), (key,v)
    return rows


def check(a,b):
    np.testing.assert_allclose(a,b,atol=2e-10,rtol=2e-10)


def gaussian():
    a = load('stage_a_summary')
    for key,reference in dict(uniform_gain=.962239,DU=1.020755,DX=.595566,
                              q_star=.020785,DiD=-.443508,low_bound=.01895943,
                              high_bound=.44).items():
        assert abs(a[key]-reference)<5.1e-7
    assert abs(a['lloyd_gains'][3]-.965452)<5.e-7
    assert abs(a['scalar'][-1]['D_by_X_bits'][2]-1.011079)<5.e-7
    for bound in ('low','high'):
        assert a[bound+'_bound']<a[bound+'_feasible']
    e = a['envelope']
    check(e['majority'],.02/1.75)
    for row,r,d in [(e['sweep'][0],.19105,1.020299),(e['sweep'][-1],2.88961,.574483)]:
        assert abs(row['r']-r)<5.1e-6 and abs(row['D']-d)<5.e-7
    rho = table('stage_a_rho_phase_diagram')
    assert {0,.2,.4,.6,.75,.9,1/3} <= {float(row['rho']) for row in rho}
    for row in rho:
        r = float(row['rho'])
        check([float(row['R2']),float(row['integrated'])],2*r*r/(1+r*r))
        b = float(row['joint_gain'])
        h = float(row['single_gain'])
        check(h+float(row['q_star_raw'])*(b-2*h),.02*a['uniform_gain'])
        check(h+float(row['q_star_unit'])*(b-2*h),.02*a['uniform_gain']*(1+r*r))


def ledger(row):
    assert int(row['total_bits'])==224
    for i in ('1','2'):
        k = int(row['k'+i])
        assert 0<=k<=32 and int(row['header'+i])==16
        style = row['code'+i]
        assert style in ('scalar','vq','tilt','cvq','cca','meta')
        if style in ('vq','tilt','cvq'):
            assert k%2==0
        meta = 3 if row['method']=='Charged' else 0
        assert (style=='meta')==(meta==3)
        bx = 3*k
        if style=='tilt':
            bx += min(k,32-k)//2
        if meta:
            bx -= max(0,k-29)
        assert [int(row[t+i]) for t in ('bx','bu','meta')]==[bx,96-bx-meta,meta]


def weighted(row,key,q):
    a,b,c,d = [float(row[key+t]) for t in ('11','10','01','00')]
    return .5*(b+c)+q*(a+d-b-c)


def reconstruct(names,summary):
    rows = table('stage_b_per_scene')
    sweep = table('stage_b_q_sweep')
    alloc = table('stage_b_allocations')
    assert len(rows)==14*6*len(METHODS) and len(sweep)==6*len(METHODS)
    assert len(alloc)==14*66
    idx = {(r['scene'],r['method'],float(r['q'])):r for r in rows}
    for r in rows:
        ledger(r)
    for r in table('stage_b_leakage'):
        model = r['model']
        if model.startswith('dp') or model=='fixed':
            method,q = ('DPVQ',Q[int(model[2:])]) if model!='fixed' else ('Fixed',Q[0])
            key = 'c10' if r['side']=='L' else 'c01'
            check(float(r['sse']),float(idx[r['scene'],method,q][key]))
    for s in names:
        for q in Q:
            for method in METHODS:
                for key in KEYS:
                    assert idx[s,method,q][key+'00']==idx[s,'Fixed',q][key+'00']
            for method in ('Fixed','CU','CX','ResFixed','ResCU','ResCX'):
                assert dict(idx[s,method,q],q='')==dict(idx[s,method,Q[0]],q='')
            assert dict(idx[s,'Fixed',q],method='CX')==idx[s,'CX',q]
    sw = {(r['method'],float(r['q'])):r for r in sweep}
    data = {}
    for method in METHODS:
        data[method] = {}
        for j,q in enumerate(Q):
            records = [idx[s,method,q] for s in names]
            values = {k:np.array([weighted(r,k,q) for r in records]) for k in KEYS}
            for k in KEYS:
                values[k+'0'] = np.array([float(r[k+'00']) for r in records])
            for k in ('c','add','res'):
                values[k+'loss'] = values[k]+.02*values['u']
                values[k+'base'] = values[k+'0']+.02*values['u0']
            values['share'] = np.array([int(r['bx1'])+int(r['bx2']) for r in records])/192
            for key,v in values.items():
                check(v.mean(),float(sw[method,q][key]))
                data[method].setdefault(key,[]).append(v)
        for key,x in data[method].items():
            data[method][key] = np.array(x).T
            check(np.mean(x),summary['integrated'][method][key])
    for key,arr in data['Fixed'].items():
        check(arr,data['Receiver'][key])
    for s in names:
        for style in ('scalar','meta'):
            opts = sorted([r for r in alloc if r['scene']==s and r['style']==style],key=lambda r:int(r['k']))
            assert [int(r['k']) for r in opts]==list(range(33))
            def cost(r,q,target='c',w=.02):
                endpoints = [float(r['val_'+target+j])+w*float(r['val_u'+j]) for j in ('0','5')]
                return np.interp(q,[.001,.48],endpoints)
            for q in Q:
                for method in METHODS:
                    if method=='DPVQ' or (method=='Charged')!=(style=='meta'):
                        continue
                    grid = opts[:15] if method.endswith('CU') else opts[18:] if method.endswith('CX') else opts
                    target = 'res' if method.startswith('Res') else 'c'
                    at = q if method.endswith('Adaptive') or method=='Charged' else np.mean(Q)
                    record = idx[s,method,q]
                    k = int(record['k1'])
                    assert record['k1']==record['k2'] and opts[k] in grid
                    check(cost(opts[k],at,target),min(cost(r,at,target) for r in grid))
                    for key in ('u','c','res','add'):
                        check(weighted(record,key,q),weighted(opts[k],key,q))
    for sample in summary['weight_sensitivity']:
        w = sample['w']
        results = []
        for s in names:
            opts = [r for r in alloc if r['scene']==s and r['style']=='scalar']
            stat = lambda r,q:weighted(r,'c',q)+w*weighted(r,'u',q)
            fixed = min(opts,key=lambda r:cost(r,np.mean(Q),w=w))
            chosen = [min(opts,key=lambda r:cost(r,q,w=w)) for q in Q]
            results.append([stat(fixed,np.mean(Q)),np.mean([stat(r,q) for r,q in zip(chosen,Q)]),
                            int(chosen[0]['k'])/32,int(chosen[-1]['k'])/32])
        check(np.mean(results,axis=0),[sample[k] for k in ('fixed','adaptive','low','high')])
    return data


def bootstrap(names,data,summary):
    # Direct indexing of complete scene records, independent of analysis weight matrices.
    ids = np.vstack([np.arange(14),np.random.default_rng(71027).integers(14,size=(10000,14))])
    assert summary['bootstrap_draws']==10000 and summary['seed']==71027
    mean = lambda x:x[ids].mean(axis=1)
    def metric(method,key='closs'):
        return mean(data[method][key].mean(axis=1))
    raw = table('stage_b_leakage')
    assert len(raw)==392
    tests = {}
    for target in ('raw','res'):
        for side in 'LR':
            for model in (('ridge','poly','forest','quadratic','fixed','dp0','dp1','dp2','dp3','dp4','dp5') if target=='raw' else ('ridge','poly','forest')):
                rows = {r['scene']:r for r in raw if r['target']==target and r['side']==side and r['model']==model}
                def measure(key):
                    return mean(np.array([float(rows[s][key]) for s in names]))
                denom = measure('second')-np.mean([measure(f'mean{i}')**2 for i in range(8)],axis=0)
                tests[f'{target}_{side}_{model}'] = 1-measure('sse')/denom
    for target,prefix in [('c',''),('add',''),('res','Res')]:
        base = metric('Fixed',target+'base')
        diff = data[prefix+'CX'][target+'loss']-data[prefix+'CU'][target+'loss']
        start,end = mean(diff[:,0])/base,mean(diff[:,5])/base
        if target=='add':
            tests['add_did'] = end-start
            continue
        label = 'res_' if prefix else ''
        tests[label+'did'] = end-start
        tests[label+'low'],tests[label+'high'] = start,-end
        for j,key in [(0,'low'),(5,'high')]:
            tests[label+'share_'+key] = mean(data[prefix+'Adaptive']['share'][:,j])
        tests[label+'gain'] = 1-metric(prefix+'Adaptive',target+'loss')/metric(prefix+'Fixed',target+'loss')
    tests['excess'] = metric('Adaptive')/metric('DPVQ')-1
    for key in ['mse','epe']:
        tests[key] = 1-metric('Adaptive',key)/metric('Fixed',key)
    primary = [k for k in tests if not k.startswith('res_')]
    assert set(primary)==set(summary['primary']) and len(primary)==32
    tests['rx_gain'] = 1-metric('Receiver')/metric('Fixed')
    tests['metadata_gain'] = 1-metric('Charged')/metric('Fixed')
    sd = {k:np.std(v[1:],ddof=1) for k,v in tests.items()}
    max_t = np.maximum.reduce([abs(tests[k][1:]-tests[k][0])/sd[k] for k in primary if sd[k]>1.e-12])
    c = np.percentile(max_t,95)
    check(c,summary['critical'])
    original = load('initial_summary')
    initial = [k for k in primary if not k.startswith('raw_') or k.endswith(('_ridge','_poly','_forest'))]
    assert len(initial)==16 and set(initial)==set(original['primary'])
    original_c = np.percentile(np.maximum.reduce([abs(tests[k][1:]-tests[k][0])/sd[k]
                                                  for k in initial if sd[k]>1e-12]),95)
    check(original_c,original['critical'])
    for k in initial:
        interval = tests[k][0]+np.array([-1.,1.])*original_c*sd[k]
        check(interval,original['contrasts'][k]['simultaneous'])
    lo,hi = {},{}
    for k,x in tests.items():
        ci = summary['contrasts'][k]
        check(ci['point'],x[0])
        check(ci['unadjusted'],np.percentile(x[1:],[2.5,97.5]))
        if k in primary:
            lo[k],hi[k] = x[0]-sd[k]*c,x[0]+sd[k]*c
            check(ci['simultaneous'],[lo[k],hi[k]])
    decisions = [all(hi[k]<.2 for k in hi if k.startswith('raw_')),lo['low']>=.005,
                 lo['high']>=.05,hi['share_low']<.45 and lo['share_high']>.55,
                 max(-hi['did'],lo['did'])>=.05,max(-lo['add_did'],hi['add_did'])<=.01,
                 lo['gain']>=.05,hi['excess']<=.02,lo['mse']>=.03 and lo['epe']>=.03]
    actual = load('gate_verdict')
    for i,passed in enumerate(decisions,1):
        assert actual[f'P1-G{i}']==('PASS' if passed else 'FAIL')
    assert actual['decision']==('PASS' if all(decisions) else 'KILL')
    print('Reconstructed 32 simultaneous contrasts and 9 decisions',actual)


def main():
    records = guard.manifest()
    names = [r['physical_scene_id'] for r in records]
    gaussian()
    summary = load('stage_b_summary')
    assert names==list(summary['folds']) and summary['n']==14
    data = reconstruct(names,summary)
    bootstrap(names,data,summary)
    audit = load('holdout_guard_log')
    assert audit['violations']==0 and not guard.violations
    for step in ('stage_a','stage_b','analysis'):
        item = audit[step]
        assert item['hook']=='sys.addaudithook' and item['violations']==[]
        assert item['cuda']=='' and item['omp']=='8' and item['manifest_sha256']==guard.SHA
        files = set(item['dev_files'])
        # Analysis can run standalone or inherit the stage B process audit.
        assert files<=guard.allowed
        if step=='stage_b':
            assert files==guard.allowed and len(files)==50
        elif step=='stage_a':
            assert not files
    guard.log('verification')
    print('PASS | Gaussian, 14 LOSO scenes, 224 bits, finite CSVs, 10000 paired replicates, audit log')


if __name__=='__main__':
    main()
