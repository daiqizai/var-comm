"""Calibrated sufficient masses, alternating optimization and exact integration."""
import numpy as np
from time import perf_counter as clock
from math import comb
from functools import lru_cache
from parity import P
SEED=20261228
NAMES=['rep','scalar','jscc']
def edges(z,k=16):
    return np.r_[np.quantile(z[z<0],np.arange(1,k//2)/(k//2)),0.,
                 np.quantile(z[z>=0],np.arange(1,k//2)/(k//2))]
def bins(x,e):return np.searchsorted(e,x,side='right')
def parts(d,le,xe):
    y,l,x,v=d.T
    return y.astype(int),bins(l,le),bins(x,xe),v.astype(int)
def joint(d,le,xe,loss=(1.,1.),weight=None):
    y,l,x,v=parts(d,le,xe)
    m=np.stack([y*loss[1],(1-y)*loss[0],(v!=y)*np.array(loss)[y],np.ones(len(d)),1-v,v],1)
    a=np.zeros((len(le)+1,len(xe)+1,6))
    np.add.at(a,(l,x),m*(1/len(d) if weight is None else weight[:,None]))
    return a
def action(m):
    return (m[...,0]>m[...,1]).astype(int),(np.minimum(m[...,0],m[...,1])-m[...,2])/np.maximum(1e-300,m[...,3])
def match(gain,mass,target):
    a=np.round(gain.flatten(),13); w=mass.flatten()
    order=np.argsort(-a)
    cut=a[order[min(len(a)-1,np.searchsorted(np.cumsum(w[order]),target))]]
    at=a==cut; frac=np.clip((target-w[a>cut].sum())/max(w[at].sum(),1e-30),0,1)
    q=((a>cut)+frac*at).reshape(mass.shape)
    assert abs(np.sum(mass*q)-target)<1e-12
    return q
@lru_cache(None)
def channel(n,delta=0):
    # Puncture high bits for negative delta. Extra uses repeat the
    # thresholded sign, represented by its sufficient noise-corrupted count.
    m=n+min(0,delta); extra=max(delta,0)
    assert m>=0
    w=np.arange(2**m)
    r=np.repeat(w,extra+1); count=np.tile(np.arange(extra+1),len(w))
    dist=np.array([x.bit_count() for x in w])[(w[:,None]^r)]
    h=np.array([dist+count,dist+extra-count])
    p=P[:,None,None,None]
    prob=p**h*(1-p)**(m+extra-h)*[comb(extra,int(t)) for t in count]
    assert abs(prob.sum(-1)-1).max()<2e-13
    return prob
def project(a,w):
    # a[B,K,6] w[S,K,R] -> [S,B,R,6]
    return (w.transpose(0,2,1)@a.transpose(1,0,2).reshape(len(w[0]),-1)).reshape(len(w),w.shape[2],len(a),-1).transpose(0,2,1,3)
def optimize(a,n,c,scalar,restarts=30):
    rng=np.random.default_rng(SEED+10*n+int(scalar));K=a.shape[1];R=2**n
    W=channel(n)[:,0]
    C=a[:,:,:3].copy();C[:,:,2]+=c*a[:,:,3]
    X=C.transpose(1,0,2).reshape(K,-1)
    best=np.inf; trace=[]
    gray=np.arange(R)^(np.arange(R)>>1)
    for r in range(restarts):
        if scalar:
            # Ordered Gray paths with bit permutations and unequal spacing.
            perm=rng.permutation(n) if r else np.arange(n)
            path=np.array([sum(((int(t)>>j)&1)<<int(b) for j,b in enumerate(perm)) for t in gray])
            f=path[np.floor(np.arange(K)*R/K).astype(int)] if not r else path[np.sort(rng.integers(R,size=K))]
        else:
            f=rng.integers(R,size=K) if r else (np.arange(K)>=K//2)*(R-1)
        for it in range(100):
            mass=project(C,W[:,f])
            g=mass.argmin(3)
            val=mass.min(3).sum()/7
            if val<best:
                best=val; code=f.copy()
            # All encoder costs against the current exact Bayes receiver.
            D=np.eye(3)[g].transpose(0,2,1,3).reshape(7,R,-1)
            cost=X@(W@D).mean(0).T
            if scalar:
                cost=cost[:,path]
                dp=cost[0]; back=[]
                for row in cost[1:]:
                    mask=dp<=np.minimum.accumulate(dp)
                    back.append(np.maximum.accumulate(np.where(mask,np.arange(R),0)))
                    dp=row+np.minimum.accumulate(dp)
                idx=[np.argmin(dp)]
                for pred in reversed(back):idx.append(pred[idx[-1]])
                new=path[idx[::-1]]
            else:new=cost.argmin(1)
            if np.array_equal(new,f):break
            if it==99:break
            f=new
        trace.append([r,it+1,val,*f.tolist()])
    assert abs(project(C,W[:,code]).min(3).sum()/7-best)<1e-12
    return code,trace
def exhaustive(a,n,f,c):
    # Independent per-received-word accumulation, including the marginal RX-only likelihood.
    w=channel(n)[:,0,f]
    m=project(a,w); ref=np.zeros_like(m)
    for r in range(2**n):
        h=np.array([(int(i)^r).bit_count() for i in f])
        for j,p in enumerate(P):
            ref[j,:,r]=np.einsum('bkd,k->bd',a,p**h*(1-p)**(n-h))
    marginal=m[...,3].sum(1)
    err=max(abs(m-ref).max(),abs(marginal-w.transpose(0,2,1)@a[:,:,3].sum(0)).max())
    # Full observation posterior by enumeration of all 7 latent states vs recursive updates.
    seq=[(0,0,None),(1,1,0),(0,2,1)]
    direct=np.ones(7); recursive=np.ones(7)/7
    for b,r,v in seq:
        direct*=ref[:,b,r,3 if v is None else 4+v]
        recursive*=m[:,b,r,3 if v is None else 4+v]
        if direct.sum():
            recursive/=recursive.sum()
            err=max(err,abs(recursive-direct/direct.sum()).max())
    assert err<1e-12
    return err
def make(d,n,c,name='rep',le=None,quick=False):
    if le is None:le=edges(d[:,1])
    xe=edges(d[:,2],64 if name=='scalar' else 16)
    a=joint(d,le,xe)
    if name=='rep':f=(np.arange(16)>=8)*(2**n-1);trace=[]
    else:f,trace=optimize(a,n,c,name=='scalar',2 if quick else 30)
    err=exhaustive(a,n,f,c)
    model=dict(a=a,n=n,c=c,le=le,xe=xe,f=f,name=name,err=err)
    stats=exact(d,model)[0].mean(0)
    gain=stats[1,:,2]-stats[2,:,2]
    diff=stats[1,:,3]-stats[2,:,3]
    eligible=np.flatnonzero(abs(diff)<=.005+1e-13)
    model.update(peak=int(1+np.argmax(stats[2,1:-1,0])),star=int(eligible[gain[eligible].argmax()]) if len(eligible) else -1,
                 cal=stats,target=stats[2,:,0].mean())
    return model,trace
def price(d):
    a=joint(d,[0],[0]).sum(1)
    return float(np.clip(round(action(a)[1].max()+.025,2),.10,.35))
def kernel(model,delta=0):
    f=model['f'];n=model['n']
    sign=(np.arange(len(f))>=len(f)//2).astype(int)
    return project(model['a'],channel(n,delta)[:,sign,f%(2**(n+min(delta,0)))])
METHODS=['binary','continuous','aware','memoryless','knapsack']
def exact(d,m):
    t=clock();y,l,x,v=parts(d,m['le'],m['xe'])
    n=m['n'];c=m['c'];a=m['a']
    words=m['f'][x]
    enc=(clock()-t)*1000/len(y)
    t=clock(); W=channel(n)[:,0]; M=kernel(m)
    local=a.sum(1)
    binary=np.repeat(local.reshape(2,-1,6).sum(1),len(local)//2,axis=0)
    pred,u=action(M)
    budget=np.sum((u>c)*M[...,3])/7
    blind=M.mean(0,keepdims=True)
    matched=match(action(blind)[1],blind[...,3],budget)
    cells=[];ts=[]
    for j,mass in enumerate([binary[None,:,None],local[None,:,None],M,blind,blind]):
        pred,u=action(mass)
        q=matched if j==4 else (u>c).astype(float)
        pr,q=[np.broadcast_to(z,M.shape[:-1]) for z in (pred,q)]
        # integrate before indexing the unit, with no verifier bit as decision input
        def mean(z):
            return (z@W.transpose(0,2,1))[:,l,words].T
        call=mean(q); immediate=np.where(y[:,None],1-mean(pr),mean(pr))
        wrong=np.where(y[:,None],mean((1-pr)*(1-q)),mean(pr*(1-q)))
        miss=(y!=v)[:,None]*call
        err=wrong+miss
        cells.append(np.stack([call,err,err+c*call,immediate,miss],-1))
        ts.append((clock()-t)*1000/(7*len(y)));t=clock()
    return np.stack(cells,axis=1),enc,ts
