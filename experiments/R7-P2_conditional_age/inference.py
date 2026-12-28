import guard
import csv
import numpy as np
from guard import OUT,save

SEED = 72026
KEYS = ['gain_ratio','C_low','C_high','privileged','rotation','rotated_C',
        'older_shift','vs_fixed','vs_classical']


def statistics(table,weights):
    def avg(method,sensor='AF',col='D'):
        return weights @ table[sensor,method,col]
    def gains(label):
        return L-avg(label,col='missed')[:,0]
    f,o = 'Remote-Fresh-Only','Remote-Old-Only'
    a,b,c = 'Adaptive-Lag-Coder','Best-Fixed-Allocation','Classical-CondGauss-RemoteRD'
    L = avg(f,col='L0')[:,0]
    contrast = (avg(f)-avg(o))/L[:,None]
    rot = (avg(f,'AO')-avg(o,'AO'))[:,-1]/L
    priv = (avg('Privileged-Uncompressed-Fresh')-avg(o))[:,-1]/L
    older = avg(c,col='older_share')
    adapt = avg(a).mean(1)
    return np.column_stack([gains(f)/gains(o), contrast[:,0],contrast[:,-1],priv,
                            contrast[:,-1]-rot,rot,older[:,-1]-older[:,0],
                            1-adapt/avg(b).mean(1),1-adapt/avg(c).mean(1)])


def intervals(table,weights):
    est = statistics(table,weights)
    point,boot = est[0],est[1:]
    sd = boot.std(0,ddof=1)
    critical = np.quantile(abs((boot-point)/np.maximum(sd,1e-14)).max(1),.95)
    assert np.isfinite(est).all()
    ci = {key:dict(value=v,unadjusted=np.quantile(s,[.025,.975]).tolist(),
                   simultaneous=[v-critical*d,v+critical*d])
          for key,v,d,s in zip(KEYS,point,sd,boot.T)}
    lo,hi = (np.array([ci[key]['simultaneous'][i] for key in KEYS]) for i in [0,1])
    gates = [lo[0]>=2,hi[1]<=-.05,lo[2]>=.015,lo[3]>=.01,
             lo[4]>=.03 and hi[5]<0 and lo[2]>0,lo[6]>0,lo[7]>=.05 and lo[8]>=-.02]
    verdict = {f'P2-G{j+1}':'PASS' if g else 'FAIL' for j,g in enumerate(gates)}
    return dict(intervals=ci,critical=critical,gates=verdict,decision='PASS' if all(gates) else 'KILL')


def analyze():
    with (OUT/'stage_c_per_participant.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    sweep,summary,verdict = [],{},{}
    draws = np.random.default_rng(SEED).integers(21,size=(10000,21))
    counts = np.vstack([np.ones(21),[np.bincount(d,minlength=21) for d in draws]])
    for scope in dict.fromkeys(r['scope'] for r in rows):
        part = [r for r in rows if r['scope']==scope]
        people = sorted({int(r['participant']) for r in part})
        ps = sorted({float(r['p']) for r in part})
        table = {}
        for r in part:
            for col in ('L0','missed','arrived','D','older_share','n'):
                key = (r['sensor'],r['method'],col)
                if key not in table:
                    table[key] = np.full((21,7),np.nan)
                table[key][people.index(int(r['participant'])),ps.index(float(r['p']))] = float(r[col])
        n = table['AF','Remote-Fresh-Only','n'][:,0]
        summary[scope] = dict(participants=people,windows=int(n.sum()))
        for label,factor in [('participant',np.ones(21)),('window',n)]:
            weights = counts*factor
            weights /= weights.sum(1,keepdims=True)
            res = intervals(table,weights)
            summary[scope][label] = res
            if label=='participant':
                verdict[scope] = dict(decision=res['decision'],**res['gates'])
            for (sensor,method,col),data in table.items():
                if col!='D':
                    continue
                for j,p in enumerate(ps):
                    d = {s: weights[0] @ table[sensor,method,s][:,j]
                         for s in ['L0','missed','arrived','D','older_share']}
                    sweep.append(dict(scope=scope,weighting=label,sensor=sensor,method=method,
                                      p=p,normalized=d['D']/d['L0'],**d))
    with (OUT/'stage_c_p_sweep.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=sweep[0])
        writer.writeheader()
        writer.writerows(sweep)
    save('stage_c_summary.json',dict(seed=SEED,draws=10000,adjustment='max standardized deviation, 9 components per scope and weighting',scopes=summary))
    save('gate_verdict.json',dict(primary='locomotion',decision=verdict['locomotion']['decision'],scopes=verdict))


if __name__ == '__main__':
    analyze()
    guard.done = True
