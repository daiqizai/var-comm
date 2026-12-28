import sys
sys.addaudithook(__import__("guard").audit)
import csv
import json
import numpy as np
from guard import OUT, dump, log
from codec import QS, P, WEIGHTS

SEED = 71027
STATES = ('11','10','01','00')


def read(name):
    with (OUT/f'stage_b_{name}.csv').open() as f:
        return list(csv.DictReader(f))


def arrays(rows,names):
    methods = list(dict.fromkeys(r['method'] for r in rows))
    raw = {(r['scene'],float(r['q']),r['method']):r for r in rows}
    data = {}
    sweep = []
    for method in methods:
        records = [raw[s,q,method] for s in names for q in QS]
        v = {}
        for key in ('u','c','res','add','epe','mse'):
            state = np.array([[float(r[key+t]) for t in STATES] for r in records])
            v[key] = np.sum(state.reshape(len(names),6,4)*P,axis=2)
            v[key+'0'] = state[:,3].reshape(len(names),6)
        for key in ('c','res','add'):
            v[key+'loss'] = v[key]+.02*v['u']
            v[key+'base'] = v[key+'0']+.02*v['u0']
        v['share'] = np.array([(int(r['bx1'])+int(r['bx2']))/192 for r in records]).reshape(-1,6)
        data[method] = v
        for j,q in enumerate(QS):
            sweep.append(dict(method=method,q=q,**{k:a[:,j].mean() for k,a in v.items()}))
    return data,sweep


def sensitivity(names,alloc):
    # Validation and test losses are affine in q and in w with the other fixed.
    raw = {(r['scene'],int(r['k'])):r for r in alloc if r['style']=='scalar'}
    rows = [raw[s,k] for s in names for k in range(33)]
    def col(key):
        return np.array([float(r[key]) for r in rows]).reshape(-1,33,1)
    def val(key):
        return col('val_'+key+'0')+(QS-.001)/.479*(col('val_'+key+'5')-col('val_'+key+'0'))
    def test(key):
        return sum(col(key+t)*p for t,p in zip(STATES,P.T))
    tables = []
    for w in WEIGHTS:
        score = val('c')+w*val('u')
        risk = test('c')+w*test('u')
        adaptive = score.argmin(1)
        fixed = score.mean(2).argmin(1)
        def loss(a):
            return np.take_along_axis(risk,a[:,None,:],axis=1).mean()
        fa,aa = loss(fixed[:,None]),loss(adaptive)
        tables.append(dict(w=w,fixed=fa,adaptive=aa,gain=1-aa/fa,
                           low=adaptive[:,0].mean()/32,high=adaptive[:,-1].mean()/32))
    return tables


def analyze():
    folds = json.loads((OUT/'folds.json').read_text())
    names = list(folds)
    data,sweep = arrays(read('per_scene'),names)
    with (OUT/'stage_b_q_sweep.csv').open('w') as stream:
        writer = csv.DictWriter(stream,sweep[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(sweep)
    n = len(names)
    draws = np.random.default_rng(SEED).integers(n,size=(10000,n))
    weights = np.vstack((np.full(n,1/n),np.eye(n)[draws].mean(1)))
    vals = {}
    leaks = read('leakage')
    for target in ('raw','res'):
        for side in 'LR':
            for model in (('ridge','poly','forest','quadratic','fixed','dp0','dp1','dp2','dp3','dp4','dp5') if target=='raw' else ('ridge','poly','forest')):
                sub = {r['scene']:r for r in leaks if (r['target'],r['side'],r['model'])==(target,side,model)}
                def stat(k):
                    return weights@np.array([float(sub[s][k]) for s in names])
                var = stat('second')-sum(stat('mean'+str(i))**2 for i in range(8))/8
                vals[target+'_'+side+'_'+model] = 1-stat('sse')/var

    def avg(method,key='closs'):
        return weights@data[method][key].mean(1)
    def endpoints(key,prefix):
        gap = data[prefix+'CX'][key+'loss']-data[prefix+'CU'][key+'loss']
        norm = avg('Fixed',key+'base')
        return (weights@gap[:,0])/norm,-(weights@gap[:,-1])/norm

    vals['low'],vals['high'] = endpoints('c','')
    vals['share_low'] = weights@data['Adaptive']['share'][:,0]
    vals['share_high'] = weights@data['Adaptive']['share'][:,-1]
    vals['did'] = -vals['high']-vals['low']
    vals['add_did'] = -sum(endpoints('add',''))
    vals['gain'] = 1-avg('Adaptive')/avg('Fixed')
    vals['excess'] = avg('Adaptive')/avg('DPVQ')-1
    for key in ('mse','epe'):
        vals[key] = 1-avg('Adaptive',key)/avg('Fixed',key)
    primary = [k for k in vals if not k.startswith('res_')]
    vals['res_low'],vals['res_high'] = endpoints('res','Res')
    vals['res_did'] = -vals['res_low']-vals['res_high']
    for endpoint,j in [('low',0),('high',-1)]:
        vals['res_share_'+endpoint] = weights@data['ResAdaptive']['share'][:,j]
    vals['res_gain'] = 1-avg('ResAdaptive','resloss')/avg('ResFixed','resloss')
    vals['metadata_gain'] = 1-avg('Charged')/avg('Fixed')
    vals['rx_gain'] = 1-avg('Receiver')/avg('Fixed')
    # Max of absolute, centered, bootstrap-SE standardized contrasts.
    se = {k:np.std(a[1:],ddof=1) for k,a in vals.items()}
    critical = np.quantile(np.max([abs(vals[k][1:]-vals[k][0])/se[k]
                                   for k in primary if se[k]>1e-12],axis=0),.95)
    ci = {}
    for k,a in vals.items():
        ci[k] = dict(point=a[0],unadjusted=np.quantile(a[1:],[.025,.975]).tolist())
        if k in primary:
            ci[k]['simultaneous'] = [a[0]-critical*se[k],a[0]+critical*se[k]]
    lo = lambda k:ci[k]['simultaneous'][0]
    hi = lambda k:ci[k]['simultaneous'][1]
    passes = [max(hi(k) for k in primary if k.startswith('raw_'))<.2,
              lo('low')>=.005,lo('high')>=.05,hi('share_low')<.45 and lo('share_high')>.55,
              hi('did')<=-.05 or lo('did')>=.05,
              lo('add_did')>=-.01 and hi('add_did')<=.01,
              lo('gain')>=.05,hi('excess')<=.02,min(lo('mse'),lo('epe'))>=.03]
    verdict = {f'P1-G{i+1}':'PASS' if ok else 'FAIL' for i,ok in enumerate(passes)}
    verdict['decision'] = 'PASS' if all(passes) else 'KILL'
    summary = dict(folds=folds,n=n,bootstrap_draws=10000,seed=SEED,critical=critical,
                   primary=primary,contrasts=ci,weight_sensitivity=sensitivity(names,read('allocations')),
                   integrated={k:{key:a.mean() for key,a in v.items()} for k,v in data.items()})
    dump('stage_b_summary.json',summary)
    dump('gate_verdict.json',verdict)
    print(verdict)
    log('analysis')


if __name__=='__main__':
    analyze()
