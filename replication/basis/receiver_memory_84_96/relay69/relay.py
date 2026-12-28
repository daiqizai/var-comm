from pathlib import Path
import sys,ctypes
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'follow68'))
from scores import *
D=HERE/'tables';C=HERE/'cache'
def split_capacity(k,scheme):
    if scheme=='pair':return [LIMIT]+[0]*(k-2)
    if scheme=='flat':return [(LIMIT+i)//(k-1) for i in range(k-2,-1,-1)]
    if scheme=='geo':return [LIMIT>>i for i in range(1,k-1)]+[LIMIT>>(k-2)]
    raise ValueError(scheme)
def apply(x,m,cap):
    dll=ctypes.CDLL(str(C/'rank.so'))
    assert sum(cap)==LIMIT and min(cap)>=0 and cap==sorted(cap,reverse=True)
    q=len(cap)+1
    i=ctypes.c_int;p=ctypes.c_void_p
    dll.exercise.argtypes=[i,p,p,i,p,p,p]
    dll.boundary.argtypes=[p,i,p]
    z=np.ascontiguousarray(x,'u1');m=np.ascontiguousarray(m,'u1')
    assert m.shape==(16,2,8) and z.shape==(len(z),16)
    r=np.empty(len(x),'u8');a=np.empty(len(x),'u1')
    cut=np.cumsum([0]+cap,dtype='u8')
    status=dll.exercise(len(x),m.ctypes.data,z.ctypes.data,q,cut.ctypes.data,r.ctypes.data,a.ctypes.data)
    assert status==0
    test=dll.boundary(m.ctypes.data,q,cut.ctypes.data);assert test==8*np.count_nonzero(cap)
    assert np.all(a==1+(r[:,None]<np.array(cap,dtype='u8')).sum(1))
    return r,a,test
def generate(src,r):
    audit=[];q=r['old'].shape[1]
    rng=np.random.default_rng(69011)
    order=np.argsort(-r['old'],axis=1,kind='stable')
    probs=np.take_along_axis(r['oracle_feature'],order,axis=1)
    out=dict(order=order,probs=probs)
    ranks=[]
    for scheme in ('pair','flat','geo'):
        cap=split_capacity(q,scheme)
        sizes=[];rankings=[]
        for g in groups(src):
            x=g['x'];mask=g['te']
            m=fit_cost(x[~mask],old=True)
            sel=(r['seed']==g['seed'])&(r['fold']==g['fold'])
            assert np.array_equal(x[mask],r['x'][sel])
            z=np.vstack([x[mask],rng.integers(0,256,size=(1000,16),dtype='u1')])
            rank0,a,edges=apply(z,m,cap)
            audit.append(dict(source=src,fold=g['fold'],seed=g['seed'],method=scheme,n=len(z),rand=1000,
                         options=int(a.sum()),boundary=edges,used=sum(cap),errors=0))
            sizes.append(a[:-1000]);rankings.append(rank0[:-1000])
        sizes=np.concatenate(sizes);ranks.append(np.concatenate(rankings))
        idx=np.where(np.arange(q)[None,:]<sizes[:,None],probs,-1.).argmax(1)
        out[scheme]=order[np.arange(len(idx)),idx]
        out[scheme+'_size']=sizes
        if scheme=='pair':assert np.array_equal(out[scheme],r['bit'])
    assert np.array_equal(ranks[0],ranks[1]) and np.array_equal(ranks[1],ranks[2])
    out['rank']=ranks[0]
    np.savez_compressed(C/(src+'.npz'),**out)
    return out,audit
def main():
    sums=[];records=[];trials=[];checks=[];binsizes=[]
    for src in SEEDS:
        r=dict(np.load(CACHE/(src+'.npz')))
        more,audit=generate(src,r);checks+=audit;r.update(more)
        q=r['old'].shape[1]
        for task,cap,policy in [(1,4,'dynamic'),(1,1,'dynamic'),(1,4,'passive'),(2,4,'dynamic'),(3,4,'dynamic'),(4,4,'dynamic')]:
            meta=dict(source=src,task=task,cache=cap,policy=policy)
            trial=weights_for(r,task,cap,policy)
            ids,index,n,w=trial;v=w.mean(1)
            target=r['oracle_feature'].argmax(1)
            for m in ['old','pair','geo','flat','joint_z']:
                pred=r[m].argmax(1) if r[m].ndim==2 else r[m]
                same=pred==target
                match=v@same/v.sum()
                ms=match
                for b in (['old'] if m in ('old','pair') else ['old','pair']):
                    a,det,units=compare(r,meta,trial,m,b)
                    old=r[b].argmax(1) if r[b].ndim==2 else r[b]
                    diff=same.astype(int)-(old==target)
                    d=bins(diff*v,index)
                    a.update(agreement=ms,agreement_ref=v@(old==target)/v.sum(),
                             agreement_gain=d.sum()/n.sum(),mean_options=(v@r[m+'_size']/v.sum() if m in ('pair','geo','flat') else ''))
                    a['agree_lo'],a['agree_hi']=ci(d,n)
                    sums.append(a)
                    if task==1 and cap==4 and policy=='dynamic':
                        records+=det;trials+=units
                if task==1 and cap==4 and policy=='dynamic' and m in ('pair','geo','flat'):
                    for j in range(1,q+1):
                        sel=r[m+'_size']==j
                        binsizes.append(dict(source=src,mode=m,options=j,opportunity=v@sel/n.sum(),agreement=v@(sel&same)/n.sum(),
                                   correct=v@(sel&(pred==r['y']))/n.sum()))
    for name,rows in [('summary',sums),('people',records),('trials',trials),('checks',checks),('options',binsizes)]:write(D/(name+'.csv'),rows)
if __name__=='__main__':main()
