"""Finite binary source codes. All encoding functions take one date only."""
from functools import lru_cache
from itertools import combinations
import numpy as np
from analytical import shells
from data import rough

PAIRS=np.array([[0,1],[2,3],[0,2],[1,3]])
BYTE=np.arange(256,dtype=np.uint8)
BITS=np.unpackbits(BYTE[:,None],axis=1,bitorder='little')
POP=BITS.sum(1)
ORDER=np.argsort(POP,kind='stable')


def law(r):
    w=np.array([r,r,1-r,1-r])/2
    assert np.allclose(np.bincount(PAIRS.ravel(),np.repeat(w,2)),.5)
    return w


@lru_cache(None)
def code(b,family):
    # Evaluate 96 binary parity matrices, retaining the best exact BSC
    # joint MAP mass for an eight-bit component. A basis change mixes rows.
    assert 0<=b<=8
    rng=np.random.default_rng(1209+b)
    best=-1.
    for _ in range(96 if family!='sys' and 0<b<8 else 1):
        h=np.eye(8,b,dtype='uint8')
        if family!='sys':
            h[b:]=rng.integers(0,2,(8-b,b),dtype='uint8')
            for j in range(3*b if b>1 else 0):
                a,c=rng.choice(b,2,replace=False)
                h[:,a]^=h[:,c]
        s=((BITS@h%2).astype(int)@(1<<np.arange(b))).astype('uint8')
        idx=np.unique(s[ORDER],return_index=True)[1]
        leaders=ORDER[idx]
        assert len(leaders)==2**b
        mass=np.sum(.2**POP[leaders]*.8**(8-POP[leaders]))
        if mass>best:
            best=mass
            selected=s,leaders.astype('uint8')
    return selected


def pack(v):
    return np.packbits(v,axis=-1,bitorder='little')


def unpack(v):
    return np.unpackbits(v,axis=-1,bitorder='little')


def spread(b,m):
    return tuple(b//m+int(j<b%m) for j in range(m))


def transmit(v,rates,family='par'):
    # Logically concatenate exactly b low bits per symbol, no byte headers.
    a=pack(v)
    sent=np.empty_like(a)
    for j,b in enumerate(rates):
        sent[:,j]=code(b,family)[0][a[:,j]]
    return sent


def coset(s,rates,family='par'):
    out=np.empty_like(s)
    for j,b in enumerate(rates):
        out[:,j]=code(b,family)[1][s[:,j]]
    return unpack(out)


def joint_frames(v,candidate):
    family,param=candidate
    n=v.shape[-1]
    order=np.arange(4*n)
    if family=='cross':
        if param==0:
            order=order.reshape(4,n).T.ravel()
        else:
            order=np.random.default_rng(551+param).permutation(4*n)
        rates=spread(2*n+1,n//2)
    else:
        rates=sum((spread(int(b),n//8) for b in param),())
    assert sum(rates)==2*n+1
    return transmit(v.reshape(len(v),-1)[:,order],rates,family),rates,order


def blind(x,y,train_d,candidate,backoff=False):
    # The decoder gets only the syndrome, Y and the train dictionary.
    frame,rates,order=joint_frames(x,candidate)
    side,_,_=joint_frames(y,candidate)
    dictionary,_,_=joint_frames(train_d,candidate)
    residual=frame^side
    guess=coset(residual,rates,candidate[0])[:,np.argsort(order)].reshape(y.shape)
    bins={}
    for j,row in enumerate(dictionary):
        bins.setdefault(row.tobytes(),[]).append(j)
    # Usually the *whole* empirical support is injective. In a collision,
    # aggregate mass by demanded pair, exactly maximizing empirical success.
    hits={}
    for j,row in enumerate(residual):
        key=row.tobytes()
        if key in bins:
            hits.setdefault(key,[]).append(j)
    correct=0
    full=True
    ambiguous={}
    for key,ids in bins.items():
        if len(ids)==1 or np.all(train_d[ids]==train_d[ids[0]]):
            correct+=len(ids)
            if key in hits:
                guess[hits[key]]=train_d[ids[0]]
        else:
            full=False
            ambiguous[key]=ids
    pred=np.stack([guess[:,pair] for pair in PAIRS],1)
    if backoff:
        from extend import histogram_backoff
        fallback=histogram_backoff(train_d,order,rates,residual,candidate[0],PAIRS,code,pack,unpack)
        unseen=np.array([row.tobytes() not in bins for row in residual])
        pred[unseen]=fallback[unseen]
    optimum=np.full(4,correct,dtype=float)
    for key,ids in ambiguous.items():
        for j,pair in enumerate(PAIRS):
            values,count=np.unique(train_d[ids][:,pair],axis=0,return_counts=True)
            optimum[j]+=count.max()
            if key in hits:
                pred[hits[key],j]=values[count.argmax()]
    return pred,optimum/len(train_d),full,sum(map(len,hits.values()))


@lru_cache(None)
def allocations(n):
    a,b,c=np.indices((n+1,)*3,dtype=np.int16)
    d=2*n+1-a-b-c
    good=(d>=0)&(d<=n)
    return np.stack([v[good] for v in (a,b,c,d)],1)


def exhaustive(d,rlist,family):
    # Exact maximization on inner validation, jointly over all four
    # integer budgets for a fixed component code family and ML fallback.
    n=d.shape[-1]
    symbols=pack(d)
    matches=[]
    for b in range(9):
        s,dec=code(b,family)
        matches.append(dec[s[symbols]]==symbols)
    m=n//8
    ok=np.empty((4,len(d),n+1),float)
    for a in range(n+1):
        q,j=divmod(a,m)
        hit=matches[q][:,:,j:].all(2)
        if j:
            hit&=matches[q+1][:,:,:j].all(2)
        ok[:,:,a]=hit.T
    alloc=allocations(n)
    scores=[]
    for i,j in PAIRS:
        matrix=ok[i].T@ok[j]/len(d)
        scores.append(matrix[alloc[:,i],alloc[:,j]])
    row,col=(scores[0]+scores[1])/2,(scores[2]+scores[3])/2
    return [(family,tuple(map(int,alloc[(r*row+(1-r)*col).argmax()]))) for r in rlist]


def exact(pred,d):
    return np.stack([(pred[:,j]==d[:,pair]).all((1,2)) for j,pair in enumerate(PAIRS)],1)


def search(x,y,groups,train,test,rlist):
    n=x.shape[-1]
    validation=train & np.isin(groups,np.unique(groups[train])[::4])
    inner=train & ~validation
    assert set(groups[inner]).isdisjoint(groups[validation])
    dv=x[validation]^y[validation]
    di=x[inner]^y[inner]
    dt=x[train]^y[train]
    pool=[('cross',i) for i in range(9)]
    for fam in ('sys','par'):
        pool+=exhaustive(dv,rlist,fam)
        pool.append((fam,spread(2*n+1,4)))
        for i,j in combinations(range(4),2):
            rates=[0]*4
            rates[i]=rates[j]=n
            rates[rates.index(0)]=1
            pool.append((fam,tuple(rates)))
        for omit in range(4):
            rates=list(spread(2*n+1,3))
            rates.insert(omit,0)
            pool.append((fam,tuple(rates)))
    pool=list(dict.fromkeys(pool))
    checks=[]
    results=[]
    for cand in pool:
        dec,_,_,_=blind(x[validation],y[validation],di,cand)
        checks.append(exact(dec,dv).mean(0))
        results.append(blind(x[test],y[test],dt,cand))
    checks=np.array(checks)
    # Supplementary challenger, distinct from the frozen primary selection.
    extended=list(dict.fromkeys([pool[j] for j in range(len(pool)) if pool[j][0]=='cross']+
             [pool[int(np.argmax(checks@law(r)))] for r in rlist]+
             [cand for cand in pool if cand[0]=='sys' and cand[1].count(n)==2]))
    extra=[]
    stats=[]
    for cand in extended:
        dec,_,_,_=blind(x[validation],y[validation],di,cand,True)
        stats.append(exact(dec,dv).mean(0))
        extra.append(blind(x[test],y[test],dt,cand,True))
    # Saturation certifies global optimality for the discrete train law.
    injective=[i for i,res in enumerate(results) if res[2]]
    assert injective
    logs=[]
    out={}
    for r in rlist:
        w=law(r)
        score=checks@w
        indices={'Blind-Universal-Syndrome-Joint':range(len(pool)),
                 'Blind-Train-Opt':injective,
                 'Blind-Systematic':[j for j,c in enumerate(pool) if c[0]=='sys'],
                 'Blind-Unequal':[j for j,c in enumerate(pool) if c[0]=='par'],
                 'Blind-Cross':[j for j,c in enumerate(pool) if c[0]=='cross']}
        for method,ids in indices.items():
            # Only train information used for selection. Stable tie break.
            idx=max(ids,key=lambda j:(score[j],results[j][2]))
            dec,opt,full,hits=results[idx]
            out[r,method]=dec
            logs.append(dict(r=r,method=method,code=str(pool[idx]),inner_score=score[idx],
                             train_opt=opt@w,injective=full,heldout_support_hits=hits,
                             candidates=len(pool),allocations=len(allocations(n))))
        score=np.array(stats)@w
        idx=int(score.argmax())
        dec,opt,full,hits=extra[idx]
        method='Blind-Projected'
        out[r,method]=dec
        logs.append(dict(r=r,method=method,code=str(extended[idx]),inner_score=score[idx],
                         train_opt=opt@w,injective=full,heldout_support_hits=hits,
                         candidates=len(extended),allocations=len(allocations(n))))
    return out,logs


def adaptive(x,y,kind,budget):
    # Two possible forward messages. No access to the received feedback
    # value at fusion. Assume no flip when interpreting the response.
    n=x.shape[-1]
    group,request={
        'Row':([[0,1],[2,3]],[0,1,0,1]),
        'Col':([[0,2],[1,3]],[0,1,0,1]),
        'Overlap':([[0,1,2],[1,2,3]],[0,1,0,1])
    }[kind]
    lengths=spread(budget,len(group[0]))
    rates=[spread(b,n//8) for b in lengths]
    frames=[[transmit(x[:,q],rates[j]) for j,q in enumerate(g)] for g in group]
    answers=[]
    for flip in (0,1):
        pred=np.zeros((len(y),4,2,n),dtype='uint8')
        for i,pair in enumerate(PAIRS):
            bit=request[i]
            for k,q in enumerate(pair):
                if q in group[bit]:
                    pos=group[bit].index(q)
                    pred[:,i,k]=coset(frames[bit^flip][pos]^transmit(y[:,q],rates[pos]),rates[pos])
        answers.append(pred)
    return answers


def mixture_mass(v,p,b,alpha):
    """Exact top-K mass (up to float arithmetic) of joint empirical + iid law."""
    m=v.shape[1]
    k=1<<b
    assert 0<p<=.5 and len(v)<k
    patterns,counts=np.unique(pack(v),axis=0,return_counts=True)
    weights=unpack(patterns).sum(1).astype(int)
    # Remove observed strings from their shells. They outrank every
    # remaining string at the decision boundary, verified below.
    hist=np.bincount(weights,minlength=m+1)
    total=alpha+(1-alpha)*np.dot(hist,p**np.arange(m+1)*(1-p)**np.arange(m,-1,-1))
    left=k-len(weights)
    for w,_,size in shells(m,b):
        take=min(left,size-int(hist[w]))
        mass=(1-alpha)*p**w*(1-p)**(m-w)
        total+=take*mass
        left-=take
        if left==0:
            assert alpha*counts.min()/len(v)>=mass
            return min(1.,total)
    raise AssertionError('packing overflow')


def converse(train_d,train_y,y,alpha):
    # A fitted law conditional on a summary of Y, fully specified on
    # every Y. No independence claim about the real image distribution.
    cut=np.median(rough(train_y))
    tr=rough(train_y)>cut
    te=rough(y)>cut
    n=y.shape[-1]
    result=np.zeros((len(y),7))
    parameters=np.zeros((len(y),3))
    for flag in (False,True):
        if not (te==flag).any():
            continue
        src=train_d[tr==flag]
        if not len(src):
            src=train_d
        p=min(.5,(src.sum()+.5)/(src.size+1))
        def packing(ids):
            return mixture_mass(src[:,ids].reshape(len(src),-1),p,2*n+1,alpha)
        result[te==flag]=[packing(list(set(a)|set(b))) for a,b in combinations(PAIRS,2)]+[packing(range(4))]
        parameters[te==flag]=[cut,p,len(src)]
    return result,parameters


def bound(masses,r):
    w=law(r)
    coeff=[min(a,b) for a,b in combinations(w,2)]
    return np.minimum(w.max()+masses[:,:6]@coeff,.5+.5*masses[:,6])


def with_metadata(x,y,flip=None):
    """Raw ACK reply. The optional bit is redundant and never overrides ACK."""
    recovered=[]
    for index,pair in enumerate(PAIRS):
        if flip is None:
            ordered=pair
        else:
            # Allow even a wrong request to choose wire ordering at the archive.
            # Fixed public canonical order is restored before transmission.
            bit=(index%2)^flip
            ordered=pair[::-1] if bit else pair
        archive=pack(x[:,ordered])
        frame=archive[:,np.argsort(ordered)].reshape(len(x),-1)
        assert frame.shape[1]*8==2*x.shape[-1]
        historical=unpack(frame).reshape(len(x),2,-1)
        recovered.append(historical ^ y[:,pair])
    return np.stack(recovered,axis=1)
