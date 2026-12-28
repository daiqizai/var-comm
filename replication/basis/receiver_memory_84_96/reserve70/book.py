from pathlib import Path
import sys,numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'relay69'))
from relay import SEEDS,CACHE,LIMIT,groups,weights_for,compare,bins,ci,write,read
DIR=HERE/'tables';CACHE70=HERE/'cache';R69=HERE.parent/'relay69'
def permutation(rows,last):
    # p(v|context) with 32 pseudo-observations from the add-one marginal.
    index=last.astype('i8')*256+rows
    counts=np.bincount(index,minlength=65536).reshape(256,256)
    n=len(rows)
    score=counts*(n+256)+32*(counts.sum(0)[None,:]+1)
    order=np.argsort(-score,axis=1,kind='stable').astype('u1')
    index=np.argsort(order,axis=1).astype('u1')
    return order,index
def model(x,p,kind,full):
    # One conditional alphabet per byte, indexed by the preceding byte of the same plane.
    cols=[2,3,4,5,14,15,6,7] if full else [2,3,4,5,6,7]
    prev=[0,1]+cols[:-2]
    reverse=[];forward=[];cost=[]
    for j,k in zip(cols,prev):
        v=x[:,j];u=x[:,k];z=np.arange(256,dtype='u1')
        if kind=='context':
            order,idx=permutation(v,u)
            held=np.zeros_like(u)
            for pid in np.unique(p):
                b=p==pid
                back=permutation(v[~b],u[~b])[1]
                held[b]=back[u[b],v[b]]
        else:
            order=np.tile(z,(256,1))
            if kind=='xor':order=order^z[:,None]
            idx=order
            held=idx[u,v]
        reverse.append(order);forward.append(idx)
        h=np.bincount(held,minlength=256)+1
        q=np.rint(-4*np.log2(h/h.sum())).astype(int)
        cost.append(q-q.min())
    return np.array(cost),np.array(reverse),np.array(forward),cols,prev
class Book:
    def __init__(self,params):
        self.cost,self.reverse,self.forward,self.cols,self.prev=params
        self.prefix=[];d=np.array([1],dtype='i8')
        # Each row count clips at 2**48. At most 256 summands, safe in signed 64 bits.
        for c in self.cost[::-1]:
            n=len(d)+max(c);h=np.arange(n)[:,None]-c
            ways=np.where((h>=0)&(h<len(d)),d[h.clip(0,len(d)-1)],0)
            prefix=np.minimum(np.cumsum(ways,axis=1,dtype='i8'),LIMIT)
            self.prefix.append(np.column_stack([np.zeros(n,dtype='i8'),prefix]))
            d=prefix[:,-1]
        self.prefix=self.prefix[::-1]
        self.base=np.r_[0,np.minimum(d.cumsum(),LIMIT)]
        assert self.base[-1]==LIMIT
        if len(self.cols)==6:assert self.base[-2]<LIMIT
    def rank(self,x):
        seq=[enc[x[:,b],x[:,a]] for enc,a,b in zip(self.forward,self.cols,self.prev)]
        costs=[h[c] for h,c in zip(self.cost,seq)]
        rem=sum(costs);value=self.base[rem].copy()
        for p,v,c in zip(self.prefix,seq,costs):
            value+=p[rem,v]
            rem-=c
        assert (rem==0).all()
        return np.minimum(value,LIMIT)
    def invert(self,anchor,r):
        assert np.all((r>=0)&(r<LIMIT))
        rem=np.searchsorted(self.base,r,side='right')-1
        val=r-self.base[rem]
        out=np.zeros((len(r),16),'u1');out[:,:2]=anchor
        for h,pr,dec,a,b in zip(self.cost,self.prefix,self.reverse,self.cols,self.prev):
            v=np.zeros(len(r),'i8')
            for i in range(7,-1,-1):
                mid=v+(1<<i)
                v+=np.where(pr[rem,mid]<=val,1<<i,0)
            val-=pr[rem,v]
            rem-=h[v];out[:,a]=dec[out[:,b],v]
        assert np.all(rem==0) and np.all(val==0)
        return out
def bytes48(code):
    return ((code[:,None]>>(8*np.arange(5,-1,-1)))&255).astype('u1')
def toint(data):
    return data.astype('i8')@(1<<(np.arange(5,-1,-1)*8))
def wire_check(book,x,r,options=None,cuts=None):
    # Encoded or raw bytes sent on the P role. No source fields except O at decoding.
    echo=np.arange(len(x),dtype='u1')&127
    old=np.c_[128|echo,x[:,6:8],x[:,2:6],x[:,8]]
    if options is None:
        ok=r<LIMIT;msg=r
    else:
        ok=options>0;msg=cuts[np.maximum(options-1,0)]+r
        assert np.all(msg[ok]<LIMIT)
    wire=old.copy()
    wire[ok,0]=echo[ok];wire[ok,1:7]=bytes48(msg[ok])
    assert np.all((wire[:,0]&127)==echo)
    packed=wire[:,0]<128
    incoming=toint(wire[packed,1:7])
    if options is not None:
        alt=cuts.searchsorted(incoming,side='right')
        assert np.array_equal(options[packed],alt)
        incoming=incoming-cuts[alt-1]
    rec=book.invert(x[packed,:2],incoming)
    out=wire.copy();out[packed,0]|=128
    out[packed,1:7]=np.c_[rec[:,6:8],rec[:,2:6]]
    assert np.array_equal(out,old)
    if options is None:assert np.array_equal(rec[:,14:],x[packed,14:])
    return int(ok.sum())
def capacities(q,level):
    # After reserving the second class, halve the remainder at each step.
    left=LIMIT>>level
    return np.array([LIMIT-left]+[left>>j for j in range(1,q-2)]+[left>>(q-3)],dtype='i8')
def decide(r,q,probs,order,level):
    cap=capacities(q,level)
    assert len(cap)==q-1 and cap.sum()==LIMIT and (np.diff(cap)<=0).all()
    sizes=1+(r[:,None]<cap).sum(1)
    selected=np.where(np.arange(q)[None,:]<sizes[:,None],probs,-1).argmax(1)
    choice=order[np.arange(len(r)),selected]
    return choice,sizes,selected,np.r_[0,cap.cumsum()]
