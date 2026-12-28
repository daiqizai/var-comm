"""Independent terminal source coding, common draws, and receiver scoring."""
from functools import lru_cache
import numpy as np

from acoustics import C
from channel import (N, budget, send, receive, indexes, read_indexes, index_count,
                     prefix, restore, unpack)
from ldpc import Graph

BASE, RAND, SHUFFLE = 'Original','RandomPartition_g_rand','Decorrelated_Error_Shuffle'
METHODS = C['methods']
MASK = C['mask_bytes']
ZERO = np.zeros(N,np.uint8)
assert N==C['N'] and C['blocks']==4


def source_law(g):
    p = C['p_diff']
    joint = (np.eye(8)*(1-p) + (1-np.eye(8))*p/7)/8
    truth = g[:,None]^g[None,:]
    pg = (joint*truth).sum()
    assert np.isclose(pg,1/14)
    return joint,truth,pg


def moments(ea,eb,g):
    # Integrate over all speaker-specific recordings within each ordered label pair.
    joint,truth,pg = source_law(g)
    flip = ea[..., :,None]*(1-eb[...,None,:]) + (1-ea[..., :,None])*eb[...,None,:]
    eta0 = (flip*joint*(1-truth)).sum(axis=(-2,-1))/(1-pg)
    eta1 = (flip*joint*truth).sum(axis=(-2,-1))/pg
    return eta0,eta1,pg*(1-eta1)+(1-pg)*eta0


def predictions(pools,snr,random_g):
    g = np.array(pools['info']['g_rand'] if random_g else C['g'],dtype=np.uint8)
    col = C['snr'].index(snr)
    p = pools['P8'][:,col]
    q = p @ g.astype(float)
    binary = pools['P2rand' if random_g else 'P2'][:,col,1]
    pred = np.stack([g[p.argmax(axis=1)],q>0.5,binary>0.5]).astype(np.uint8)
    return g,pred,q


def calibration(pools):
    priors = {}
    for random_g in [False,True]:
        for snr in C['snr']:
            g,pred,_ = predictions(pools,snr,random_g)
            ids,y = pools['who'],pools['y']
            use = ids<40
            key = 8*ids[use]+y[use]
            counts = np.bincount(key,minlength=320)
            assert np.all(counts>0)
            errs = pred[:,use]^g[y[use]]
            rates = np.stack([np.bincount(key,weights=e)/counts for e in errs])
            rates = rates.reshape(3,40,8)
            a,b = np.where(~np.eye(40,dtype=bool))
            p = moments(rates[:,a],rates[:,b],g)[2].mean(axis=1)
            priors[(random_g,snr)] = np.clip(p,1e-6,1-1e-6)
    return priors


def pair_pools(pools,pair):
    return [[np.flatnonzero((pools['who']==40+pair*2+side)&(pools['y']==k))
             for k in range(8)] for side in (0,1)]


def layer_one(parts,g,pred):
    rows = []
    for head in pred:
        a,b = [np.array([(head[ids]^g[k]).mean() for k,ids in enumerate(end)])
               for end in parts]
        raw = [np.average(r,weights=list(map(len,end))) for r,end in zip((a,b),parts)]
        eta0,eta1,pobs = moments(a,b,g)
        rows.append(dict(e_A=raw[0],e_B=raw[1],e_A_uniform=a.mean(),e_B_uniform=b.mean(),
                         eta_0=eta0,eta_1=eta1,p_obs=pobs))
    return rows


def draw(pair,block,parts):
    rng = np.random.default_rng([C['seed'],pair,block,10])
    u = rng.integers(8,size=N,dtype=np.uint8)
    d = (rng.random(N)<C['p_diff'])*rng.integers(1,8,size=N,dtype=np.uint8)
    labels = np.stack([u,u^d])
    ids = np.empty((2,N),int)
    for side in range(2):
        for k,indices in enumerate(parts[side]):
            pos = labels[side]==k
            ids[side,pos] = rng.choice(indices,size=pos.sum())
    order = np.stack([rng.permutation(N),rng.permutation(N)])
    return labels,ids,order,rng.random((2,10))


@lru_cache(None)
def graph(m):
    return Graph(m,C['seed'])


def head_id(method):
    return method if method<3 else 1


def encode(method,bits,prob,m):
    cap,_ = budget(m)
    if method==4:
        return prefix(bits,cap)
    if method==5:
        cap = min(cap,1023)
        return indexes(-prob,index_count(cap),cap),0
    if method==3:
        mask = indexes(abs(prob-0.5),C['mask_count'],MASK)
        syn = graph(m-8*MASK).syndrome(bits)
        return mask.ljust(MASK,b'\0')+np.packbits(syn).tobytes(),len(mask)
    return np.packbits(graph(m).syndrome(bits)).tobytes(),0


def decode(method,rx,m,prior):
    cap,_ = budget(m)
    if method==4:
        a,b = [restore(data,n) for data,n in rx]
        n = min(len(a),len(b))
        estimate = ZERO.copy()
        estimate[:n] = a[:n]^b[:n]
        return estimate, None, 0, n
    if method==5:
        k = index_count(min(cap,1023))
        a,b = [read_indexes(data,k) for data,_ in rx]
        return a^b,None,0,0
    erased = None
    if method==3:
        a,b = [read_indexes(data[:n],C['mask_count']) for data,n in rx]
        erased = a|b
        rx = [(data[MASK:],0) for data,n in rx]
        m -= 8*MASK
    a,b = [unpack(data,m) for data,_ in rx]
    estimate,ok,it = graph(m).decode(a^b,prior,erased,C['bp'])
    return estimate,ok,it,0


def transmit(method,bits,prob,m,block_id,uniforms,erasures,prior):
    tx = []
    for side in range(2):
        data,aux = encode(method,bits[side],prob[side],m)
        tx.append(send(data,method,side,m,block_id,aux))
    saved = None
    for pe in erasures:
        rx = [receive([p for j,p in enumerate(packets) if uniforms[side,j]>=pe],
                      method,side,m,block_id) for side,packets in enumerate(tx)]
        if None in rx:
            yield pe,False,(ZERO,False if method<4 else None,0,0)
        else:
            # All intact recoveries of a block have the same BP inputs.
            if saved is None:
                saved = (rx,decode(method,rx,m,prior))
            assert saved[0]==rx
            yield pe,True,saved[1]


def block_moments(truth,errors):
    flip = errors[0]^errors[1]
    observed = truth^flip
    return dict(block_e_A=errors[0].mean(),block_e_B=errors[1].mean(),
                block_eta_0=flip[truth==0].mean(),block_eta_1=flip[truth==1].mean(),
                block_p_obs=observed.mean(),block_pg=truth.mean())


def score(truth,delivered,decoded):
    estimate,ok,it,n = decoded
    wrong = truth^estimate
    stats = dict(R_true=wrong.mean(),miss_rate=wrong[truth==1].mean(),
                 false_alarm_rate=wrong[truth==0].mean(),rs_success=float(delivered))
    if ok is not None:
        stats.update(bp_success=float(ok),iterations_per_block=float(it),
                     bp_failed_after_delivery=float(delivered and not ok))
    return stats,n


def evaluate(pair,pools,priors):
    parts = pair_pools(pools,pair)
    snr0,rate0,pe0 = C['main']
    samples = [draw(pair,b,parts) for b in range(C['blocks'])]
    values = {}
    for arm in (BASE,RAND,SHUFFLE):
        for snr in C['snr'] if arm==BASE else [snr0]:
            random_g = arm==RAND
            g,pred,q = predictions(pools,snr,random_g)
            real = layer_one(parts,g,pred)
            pri = priors[random_g,snr]
            for b,(labels,ids,order,uniforms) in enumerate(samples):
                true_bits = g[labels]
                truth = true_bits[0]^true_bits[1]
                prob = q[ids]
                errors = pred[:,ids]^true_bits
                if arm==SHUFFLE:
                    old = errors.sum(axis=2)
                    errors = np.take_along_axis(errors,order[None],axis=2)
                    assert np.array_equal(errors.sum(axis=2),old)
                    certainty = np.take_along_axis(abs(prob-0.5),order,axis=1)
                    prob = 0.5+np.where(errors[1]^true_bits,certainty,-certainty)
                for method,name in enumerate(METHODS):
                    h = head_id(method)
                    bits = true_bits^errors[h]
                    meta = block_moments(truth,errors[h])
                    for rate in C['rates'] if arm==BASE else [rate0]:
                        m = round(N*rate)
                        ers = C['erase'] if arm==BASE else [pe0]
                        for pe,delivered,decoded in transmit(method,bits,prob,m,
                                pair*C['blocks']+b,uniforms,ers,pri[h]):
                            measures,n = score(truth,delivered,decoded)
                            if method==4:
                                measures['prefix_slots'] = n
                            row = {**real[h],**meta,**measures}
                            if method<4:
                                row['p_prior'] = pri[h]
                            key = (arm,snr,rate,pe,name)
                            if key not in values:
                                values[key] = []
                            values[key].append(row)
    assert all(len(v)==C['blocks'] for v in values.values())
    return {k:{col:float(np.mean([r[col] for r in rows])) for col in rows[0]}
            for k,rows in values.items()}
