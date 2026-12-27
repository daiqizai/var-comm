"""Document-resampled ratio estimates. The same multiplicities pair every arm."""
import numpy as np
from language import CATS,PRIORS,SEED
from audit import GROUPS

def summarize(rows,meta,audit):
    n = len(rows)
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(n,np.full(n,1/n),size=10000).astype(float)
    weights = np.vstack((np.ones(n),weights))
    def ratio(a,b):
        return np.divide(a,b,out=np.full(a.shape,np.nan),where=b!=0)
    def stat(x):
        if np.isnan(x[0]):
            return None
        lo,hi = np.nanquantile(x[1:],[.025,.975])
        return dict(estimate=float(x[0]),ci95=[float(lo),float(hi)])
    A = {}
    for g in ['pooled',*CATS,*('OOV_'+c for c in CATS),'NEG_vs_affirmative']:
        raw = np.array([r['A'].get(g,np.zeros((4,4))) for r in rows])
        num = (weights@raw.reshape(n,-1)).reshape(-1,4,4)
        denom = num[:,0,0]+num[:,0,1]
        if not denom[0]:
            A[g] = None
            continue
        out = dict(pairs=int(denom[0]),clusters=int(np.count_nonzero(raw[:,0,0])))
        for kind,i in [('posterior',0),('MAP',2)]:
            gap = ratio(num[:,:,i]-num[:,:,i+1],denom[:,None])
            v = {name:dict(D_text=stat(gap[:,j]),forward=num[0,j,i]/denom[0],
                           reverse=num[0,j,i+1]/denom[0]) for j,name in enumerate(PRIORS)}
            v['D_ctx'] = stat(gap[:,2]-gap[:,1])
            out[kind] = v
        A[g] = out
    gates = {}
    for kind in ('posterior','MAP'):
        if not A['pooled']:
            gates[kind] = None
            continue
        v = A['pooled'][kind]
        pos = [c for c in CATS if A[c] and A[c][kind][PRIORS[2]]['D_text']['estimate']>0]
        d,ctx = v[PRIORS[2]]['D_text']['ci95'],v['D_ctx']['ci95']
        gates[kind] = dict(positive=pos,D_pass=bool(d[0]>=.05),excess_pass=bool(ctx[0]>=.03),
                           D_equivalent=bool(d[0]>=-.02 and d[1]<=.02),
                           excess_equivalent=bool(ctx[0]>=-.02 and ctx[1]<=.02),
                           joint_pass=bool(d[0]>=.05 and ctx[0]>=.03 and len(pos)>=2))
    B = {}
    m = len(GROUPS)
    denom = weights@np.array([r['targets']+[r['words']] for r in rows])*8
    for ch in meta['channels']:
        keys = [k for k in rows[0]['B'] if k.startswith(ch+'/')]
        raw = np.array([[r['B'][k] for k in keys] for r in rows])
        num = (weights@raw.reshape(n,-1)).reshape(-1,len(keys),2*m+1)
        base = num[:,keys.index(ch+'/0/0'),:m]
        for j,key in enumerate(keys):
            x = num[:,j,:]
            billing = meta['wire'][key.split('/',1)[1]]
            metrics = dict(WER_general=stat(ratio(x[:,-1],denom[:,-1])),
                           wire_overhead=billing['extra_packets']/audit['source_packets'],
                           encode_cpu_ms=billing['encode_ns']/1e6,
                           decode_cpu_ms=meta['decode_ns_8'][key]/8e6)
            for i,g in enumerate(GROUPS):
                metrics[g] = dict(FER=stat(ratio(x[:,i],denom[:,i])),
                                  Q=stat(1-ratio(x[:,i],base[:,i])),
                                  active=stat(ratio(x[:,i+m],denom[:,i])))
            B[key] = metrics
    return dict(meta=meta,capacity=audit,stage_A=A,stage_B=B,gates=gates)
