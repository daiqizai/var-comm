"""Additional decisions on declaring rows under fixed addresses. Software sensitivity."""
import numpy as np,sys,ctypes
from pathlib import Path
R=Path(__file__).resolve().parent;B=R.parent
sys.path.insert(0,str(B/'cut90'))
from replay import coeffs,read,candidates
import allocate as a
from shadow import predict,features,StandardScaler,Ridge
from scores import samples
def host(store,src,f,g,x,rankings,opt,tables,mz,cap):
    # Sampling within the held-out people only. Does not weight by packet arrival.
    rng=np.random.default_rng(99100+f)
    ids=g['p'][g['te']]
    ix=np.concatenate([rng.choice(np.flatnonzero(ids==i),min(512,(ids==i).sum()),replace=False) for i in np.unique(ids)])
    rng.shuffle(ix);n=len(ix);rep=5
    bits=rng.integers(0,16,size=n,dtype='u1')
    cuts=np.r_[a.START,a.START+cap.cumsum()]
    vals=[np.ascontiguousarray(k,dtype=d) for k,d in zip([tables,mz,cuts,x[ix],rankings[ix],opt[ix],bits],['u1','u1','u8','u1','u1','i4','u1'])]
    times=np.zeros((rep,n,2),'u8');stats=np.zeros((n,4),'u1');mem=np.zeros(2,'u8')
    lib=ctypes.CDLL(str(R/'cache/host.so'));run=lib.bench
    run.argtypes=[ctypes.c_int]*3+[ctypes.c_void_p]*10;run.restype=None
    run(n,rep,g['q'],*[k.ctypes.data for k in vals+[times,stats,mem]])
    store.append((times,stats,mem))
def compute(name,f,store):
    g=a.design(name,f);te=g['te'];tr=~te;u=g['x'];x=u[te].copy();q=g['q'];n=len(x)
    r=dict(np.load(a.cache(name,f)));k=name+str(f)
    b=dict(np.load(a.C/(k+'.npz')));keys=candidates(b)
    supp=np.load(a.stem(name,f))['mn']<a.START
    assert np.array_equal(b['mask'],(supp&~r['hit'])[te])
    j=(r['order']==r['D'][:,None]).argmax(1)
    caps=read(a.C/(k+'_budget.csv'))
    cap=np.array([int(v['addresses']) for v in caps if v['service']=='joint' and v['variant']=='both'],'i8')
    assert len(cap)==q-1 and cap.sum()==a.WIDTH
    hist=a.histogram(u[tr])+1;prior=hist/hist.sum(-1,keepdims=True)
    models=np.array([a.cost(u[tr&~r['hit']&(j==l)],prior) for l in range(1,q)])
    dll=a.library();rr=np.column_stack([a.ranks(dll,md,x) for md in models])
    mdl=a.fit_cost(u[tr])
    ii=np.arange(n);order=r['order'][te];ref=r['pref'][te]
    avail=np.c_[np.ones(n,bool),rr<cap]
    pref=np.take_along_axis(np.argsort(ref,axis=1),order,axis=1)
    winner=np.where(avail,pref,q+1).argmin(1)
    joint=np.where(b['hit'],b['D'],order[ii,winner])
    assert np.array_equal(keys['joint_both'],joint)
    host(store,name,f,g,x,np.argsort(pref,axis=1),np.where(b['hit'],-1,winner),models,mdl,cap)
    A,E=features(u);m=tr&supp&~r['hit']
    p=predict(np.c_[A,E],g['y'],tr&(g['y']>=0),np.ones(len(u),bool),q)
    assert np.array_equal(p.argmax(1),r['D'])
    z=StandardScaler().fit(A[m]);model=Ridge(alpha=100).fit(z.transform(A[m]),np.log(p[m]))
    ridge=model.predict(z.transform(A[te]));default=ridge.argmax(1)
    assert np.array_equal(default,b['default'][:,2])
    result={}
    for family in ['old','ridge']:
        labels=order.copy()
        if family=='ridge':labels[:,0]=default
        feasible=avail.copy()
        feasible[:,1:]&=labels[:,1:]!=labels[:,0:1]
        # Order only feasible alternatives. Rank zero always decodes to the local default.
        values=np.tile(np.arange(q),(n,1)).astype(float) if family=='old' else -np.take_along_axis(ridge,labels,axis=1)
        values[:,0]=-np.inf
        priority=np.argsort(np.argsort(np.where(feasible,values,np.inf),axis=1,kind='stable'),axis=1)
        utility=np.take_along_axis(np.argsort(ref,axis=1),labels,axis=1)
        last=np.full(n,q+1)
        for width in [1,2,3,4,8,q]:
            include=feasible&(priority<width)
            assert np.all(include[:,0]) and np.max(include.sum(1))<=width
            sel=np.where(include,utility,q+1).argmin(1)
            assert np.all(utility[ii,sel]<=last);last=utility[ii,sel]
            pred=np.where(b['mask'],labels[ii,sel],joint)
            result[family+('_all' if width==q else '_'+str(width))]=pred
    assert np.array_equal(result['old_all'],joint)
    result.update(joint=joint,optimized_switch=keys['switch_both_ridge'],literal=keys['old'],binary=keys['pair'])
    hits={k:b['hit'] for k in result};hits['literal']=hits['binary']=np.zeros(n,bool)
    for bits in [1,16]:
        # Prefix layout for an O parity bit, or the complete O. Lost address space is charged.
        valid=np.c_[np.ones(n,bool),rr<(cap>>bits)]
        target=np.where(valid,pref,q+1).argmin(1)
        ok=r['rz'][te]<(a.START>>bits)
        assert a.START//2**bits+(cap>>bits).sum()==a.LIMIT//2**bits
        key='check_'+str(bits);result[key]=np.where(ok,b['D'],order[ii,target]);hits[key]=ok
    keys=list(result.keys());return (keys,np.stack(list(result.values()),1),np.stack([hits[k] for k in keys],1),b)
def summary(name):
    st=[];v=[compute(name,f,st) for f in range(a.SOURCES[name][1])]
    keys=v[0][0];assert all(k[0]==keys for k in v)
    z=np.vstack([k[1] for k in v]);d=np.vstack([k[2] for k in v]);people=a.source(name)['person']
    p,age,D,y=[np.concatenate([k[3][i] for k in v]) for i in ['p','age','D','y']]
    ids,idx=np.unique(p,return_inverse=True);n=np.array([(people==j).sum() for j in ids])
    assert sum(n)==len(people)
    bt=np.vstack([np.ones(len(n)),samples(len(n))]);W=bt@n
    rows=[];unit=[]
    for stage,w in coeffs(age):
        if stage not in ['first','final']:continue
        def table(u):
            x=np.column_stack([np.bincount(idx,weights=w.mean(1)*v) for v in u.T])
            return x,bt@x/W[:,None]
        m,M=table(z!=D[:,None]);l,L=table(z==y[:,None]);a0,A=table(d)
        b=keys.index('joint')
        for i,k in enumerate(keys):
            delta=M[:,i]-M[:,b];tru=L[:,b]-L[:,i]
            lo,hi=np.quantile(delta[1:],[.025,.975]);tl,th=np.quantile(tru[1:],[.025,.975])
            rows.append(dict(source=name,stage=stage,method=k,records=A[0,i],mismatch=M[0,i],correct=L[0,i],gap=delta[0],lo=lo,hi=hi,
                        truth=tru[0],truth_lo=tl,truth_hi=th,better=(m[:,i]>m[:,b]).sum(),people=len(n)))
            for j,pid in enumerate(ids):unit.append(dict(source=name,stage=stage,method=k,participant=pid,n=n[j],mismatch=m[j,i],correct=l[j,i],records=a0[j,i]))
    for attr,vals in [('controls',rows),('by_person',unit)]:a.write(R/'tables'/f'{name}_{attr}.csv',vals)
    times=np.concatenate([k[0] for k in st],axis=1)/1e3;flip=np.vstack([k[1] for k in st])
    raw,decl,old,bonus=flip.T
    check=dict(source=name,checked=len(flip),flag_zero=raw.sum(),declared=decl.sum(),synchronized_errors=0,echo_rejected=len(flip),
           old_damaged=old.sum(),z_damaged=bonus.sum(),any_damaged=(old|bonus).sum(),parity_rejected=len(flip),
           sender_objects=int(st[0][2][0]),receiver_object_max=int(st[0][2][1]))
    a.write(R/'tables'/f'{name}_cache.csv',[check]);print(check,flush=True)
    trows=[]
    for typ,t in zip(['sender','reader','combined'],[times[:,:,0],times[:,:,1],times.sum(-1)]):
        q=np.quantile(t,[.5,.95,.99])
        trows.append(dict(source=name,phase=typ,trials=t.size,median_us=q[0],p95_us=q[1],p99_us=q[2],mean_us=t.mean()))
    a.write(R/'tables'/f'{name}_host.csv',trows);print(trows[-1],flush=True)
    ref=next(v for v in read(B/'cut90/tables'/f'{name}_summary.csv') if v['stage']=='first')
    for k,arg in [('optimized_switch','match'),('binary','pair_gap')]:
        row=next(v for v in rows if v['stage']=='first' and v['method']==k)
        assert abs(row['gap' if arg=='match' else 'truth']-float(ref[arg]))<1e-8
if __name__=='__main__':
    for name in sys.argv[1:]:summary(name)
