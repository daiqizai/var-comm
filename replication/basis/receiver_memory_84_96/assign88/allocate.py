"""Development-only optimization of independent action intervals under an identical retained record set."""
from pathlib import Path
import sys,numpy as np,ctypes,itertools
P88=Path(__file__).resolve().parent
sys.path.insert(0,str(P88.parent/'rows87'))
from shadow import stem,design,source,cache,fit_cost,write,SOURCES,weights,samples,BASES,LIMIT
from book import bytes48
from mixed import limits
T=P88/'tables';C=P88/'cache'
MODELS=['fixed','size','dictionaries','guard','both']
TYPES=['joint','switch']
WIDTH=LIMIT//4;START=LIMIT-WIDTH;DELTA=WIDTH//256
def solver(gain):
    # Every row is the value for one proposed action at each budget from zero to B.
    s=gain.shape[1]-1
    D=np.full(s+1,-np.inf);D[0]=0
    steps=[];idx=np.arange(s+1)
    w=idx[:,None]-idx[None,:]
    for g in gain:
        v=np.where(w>=0,D[w]+g[None,:],-np.inf)
        t=v.argmax(1);D=v[idx,t];steps.append(t)
    caps=[]
    for a in steps[::-1]:
        j=int(a[s]);caps.append(j);s-=j
    assert s==0
    return np.array(caps[::-1]),D[-1]
def audit_dp():
    rng=np.random.default_rng(8823);report=[]
    for row in range(100):
        m=int(rng.integers(2,6));n=int(rng.integers(1,8))
        table=np.zeros((m,n+1),dtype='i8')
        table[:,1:]=np.cumsum(rng.integers(0,6,(m,n)),1)
        cap,res=solver(table)
        best=max(sum(table[i,j] for i,j in enumerate(p)) for p in itertools.product(range(n+1),repeat=m) if sum(p)==n)
        assert cap.sum()==n and res==best
        report.append(dict(case=row,options=m,blocks=n,optimum=best,errors=0))
    write(T/'dp_checks.csv',report)
def histogram(x):
    u=np.unpackbits(x[:,:8],axis=1).reshape(len(x),4,16)
    z=u[:,0]*8+u[:,1]*4+u[:,2]*2+u[:,3]
    return np.array([np.bincount(v,minlength=16) for v in z.T]).reshape(16,2,8)
def cost(x,prior):
    ct=histogram(x)+64*prior
    bits=np.rint(-4*np.log2(ct/ct.sum(-1,keepdims=True)))
    return np.clip(bits-bits.min(-1,keepdims=True),0,64).astype('u1')
def library():
    d=ctypes.CDLL(str(C/'multi.so'))
    i=ctypes.c_int;p=ctypes.c_void_p
    d.get_rank.argtypes=[i,p,p,p];d.cut_test.argtypes=[p,i,p]
    d.decode_table.argtypes=[i,p,p,i,p,p,p,p,p,p,p]
    return d
def ranks(dll,m,x):
    i=np.argsort(x[:,0].astype(int)*256+x[:,1]);z=np.ascontiguousarray(x[i])
    out=np.empty(len(z),'i8')
    assert dll.get_rank(len(z),m.ctypes.data,z.ctypes.data,out.ctypes.data)==0
    ans=np.empty_like(out);ans[i]=out
    return ans
def alloc(rank,eligible,j,w,geo,guard):
    J=len(geo);free=128 if guard else 256
    lower=geo//2 if guard else np.zeros_like(geo)
    gain=np.empty((J,free+1))
    for k in range(J):
        ids=eligible&(j==k+1);r=rank[ids,k]
        score=w[ids];p=np.argsort(r)
        gain[k]=np.r_[0.,np.cumsum(score[p])][np.searchsorted(r[p],lower[k]+DELTA*np.arange(free+1))]
    cap,v=solver(gain)
    out=lower+cap*DELTA
    assert out.sum()==WIDTH and np.all(out>=0)
    return out,v
def verify(dll,models,mz,cap,x,rz,selected,rr):
    n=len(x);q=len(cap)+1
    cuts=np.ascontiguousarray(np.r_[START,START+cap.cumsum()],'u8')
    assert cuts[-1]==LIMIT and (np.diff(cuts.astype('i8'))>=0).all()
    assert dll.cut_test(models.ctypes.data,q,cuts.ctypes.data)==0
    echo=(np.arange(n,dtype='i8')%128).astype('u1')
    legacy=np.c_[echo|128,x[:,6:8],x[:,2:6],x[:,8]]
    w=legacy.copy();save=rz<START;extra=(selected>0)&~save
    addr=rz.copy()
    addr[extra]=rr[np.flatnonzero(extra),selected[extra]-1]+cuts[selected[extra]-1].astype('i8')
    replaced=save|extra
    assert (addr[replaced]<LIMIT).all()
    w[replaced,0]=echo[replaced];w[replaced,1:7]=bytes48(addr[replaced])
    fields=np.zeros_like(legacy);bonus=np.zeros((n,2),'u1');result=np.zeros(n,'u1')
    anchor=x[:,:2].copy()
    ptr=[v.ctypes.data for v in (models,mz,cuts,anchor,echo,w,fields,bonus,result)]
    assert dll.decode_table(n,*ptr[:2],q,*ptr[2:])==0
    assert np.array_equal(legacy,fields) and np.array_equal(x[save,14:],bonus[save])
    assert np.array_equal(result,np.where(save,0,selected+1))
    return 8*int((cap>0).sum())
def compute(name,f):
    g=design(name,f);tr=~g['te'];te=~tr;x=g['x'];q=g['q'];w=weights(g['age']).mean(1)
    r=dict(np.load(cache(name,f)))
    with np.load(stem(name,f)) as u:
        support=u['mn']<START;default=u['pred']
    dll=library()
    joint=fit_cost(x[tr]);old=fit_cost(x[tr],old=True)
    assert np.array_equal(ranks(dll,old,x),r['rx'])
    hist=histogram(x[tr])+1;prior=hist/hist.sum(-1,keepdims=True)
    j=(r['order']==r['D'][:,None]).argmax(1)
    pref=np.take_along_axis(np.argsort(r['pref'],axis=1),r['order'],axis=1)
    assert np.array_equal(pref.argmin(1),j)
    cuts=limits(q,24)
    assert cuts[0]==START;geo=np.diff(cuts)
    header=dict(source=name,fold=f)
    report=[];out={};budgets=[]
    for service in TYPES:
        role=(~r['hit']) if service=='joint' else ~support
        pool=tr&role
        special=[];allr=np.full((len(x),q-1),LIMIT,'i8')
        for k in range(1,q):
            here=pool&(j==k)
            group=cost(x[here],prior);special.append(group)
            mask=here|(te&role)
            allr[mask,k-1]=ranks(dll,group,x[mask])
        for variant in MODELS:
            custom=variant in ('both','guard','dictionaries')
            models=np.ascontiguousarray(special if custom else [old]*(q-1),'u1')
            rr=allr if custom else np.broadcast_to(r['rx'][:,None],allr.shape)
            if variant in ('fixed','dictionaries'):cap=geo;objective=None
            else:cap,objective=alloc(rr,pool,j,w,geo,variant=='guard')
            avail=np.c_[np.ones(len(x),bool),(rr<cap)&role[:,None]]
            opt=np.where(avail,pref,q+1).argmin(1)
            assert not opt[~role].any()
            proposed=r['order'][np.arange(len(x)),opt]
            act=np.where(r['hit'],r['D'],proposed)
            if variant=='fixed':
                baseline=np.where(support&~r['hit'],r['old'],r['act']) if service=='switch' else r['act']
                assert np.array_equal(act[te],baseline[te])
            train=w[pool&(j>0)&(act==r['D'])].sum()
            if objective is not None:assert abs(train-objective)<1e-5
            edges=verify(dll,models,joint,cap,x[te],r['rz'][te],opt[te],rr[te])
            trial=w[te&role&(j>0)&(act==r['D'])].sum()
            report.append(dict(**header,service=service,variant=variant,train_rows=int(pool.sum()),train_need=int((pool&(j>0)).sum()),
                    train_fraction=train/w[pool&(j>0)].sum(),test_fraction=trial/w[te&role&(j>0)].sum(),n=int(te.sum()),
                    hits=int(r['hit'][te].sum()),alts=int((opt[te]>0).sum()),endpoints=edges,errors=0))
            for k,v in enumerate(cap,1):
                budgets.append(dict(**header,service=service,variant=variant,action_rank=k+1,addresses=v,fraction=v/WIDTH,
                        train=int((pool&(j==k)).sum()),test=int((te&role&(j==k)).sum())))
            out[service+'_'+variant]=act[te]
            print(name,f,service,variant,round(report[-1]['train_fraction'],6),round(report[-1]['test_fraction'],6),flush=True)
    key=name+str(f)
    out.update(default=default[te],mask=(support&~r['hit'])[te],p=g['p'][te],y=g['y'][te],age=g['age'][te],hit=r['hit'][te],D=r['D'][te],old=r['old'][te],pair=r['pair'][te])
    np.savez_compressed(C/(key+'.npz'),**out)
    write(C/(key+'_audit.csv'),report);write(C/(key+'_budget.csv'),budgets)
if __name__=='__main__':
    if sys.argv[1]=='dp':audit_dp()
    else:compute(sys.argv[1],int(sys.argv[2]))
