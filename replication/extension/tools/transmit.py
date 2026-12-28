"""Two statically ordered fragments. No query-dependent context is used by the receiver."""
import sys,ctypes,hashlib
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression,Ridge
B=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(B/'assign88'))
import allocate as a
from core import features
from shadow import min_record
from controls import alternatives

lib=ctypes.CDLL(str(B/'cache/standalone.so'))
ref=ctypes.CDLL(str(B/'cache/reference.so'))
I=ctypes.c_int;P=ctypes.c_void_p
for fn,args in [(lib.score_records,[I]+[P]*4),(lib.fallback_ranks,[I]+[P]*3),(lib.transact,[I,I]+[P]*10)]:
    fn.argtypes=args;fn.restype=None
ref.decode_table.argtypes=[I,P,P,I]+[P]*7;ref.decode_table.restype=I
def ptr(*arrays):
    assert all(t.flags.c_contiguous for t in arrays)
    return [t.ctypes.data for t in arrays]
def local_features(x):
    old,extra=features(x)
    # Remove O's 16 bits, all three O-to-X distance pairs and the O-to-Z pair.
    return np.column_stack((old[:,16:72],old[:,78:])),np.column_stack((extra[:,:16],extra[:,18:]))
def fit(v,y,mask,q):
    sc=StandardScaler().fit(v[mask])
    lr=LogisticRegression(C=.01,tol=1e-6,max_iter=2000,random_state=68001)
    lr.fit(sc.transform(v[mask]),y[mask]);assert lr.n_iter_.max()<2000
    def predict(x):
        probs=np.full((len(x),q),1e-12)
        probs[:,lr.classes_]=lr.predict_proba(sc.transform(x))
        return probs/probs.sum(1,keepdims=True)
    return predict
def ranking(p):return np.argsort(-p,axis=1,kind='stable').astype('u1')
def score(x,m):
    n=len(x);rz=np.empty(n,'i8');mn=np.empty(n,'i8')
    lib.score_records(n,*ptr(m,x,rz,mn))
    return rz,mn
def send(x,mz,models,cap,sendrank,seed,stream):
    n,q=len(x),len(cap)+1
    cuts=np.ascontiguousarray(np.r_[a.START,a.START+cap.cumsum()],'u8')
    sendrank=np.ascontiguousarray(sendrank,'i4')
    wire=np.zeros((n,8),'u1');old=np.zeros_like(wire);z=np.zeros((n,2),'u1')
    rec=np.zeros(n,'i4');sz=np.zeros(1,'u8')
    lib.transact(n,q,*ptr(mz,models,cuts,x,sendrank,wire,old,z,rec,sz))
    e=(np.arange(n)%128).astype('u1')
    assert np.array_equal(old,np.c_[e|128,x[:,6:8],x[:,2:6],x[:,8]])
    h=rec==-1
    assert np.array_equal(rec,sendrank) and np.array_equal(z[h],x[h,14:])
    assert np.all((wire[:,0]&127)==e)
    # Decode again using the archived implementation with every context bit complemented.
    noise=np.ascontiguousarray(x[:,:2]^255)
    tmp=np.zeros_like(old);saved=np.zeros_like(z);flags=np.zeros(n,'u1')
    assert ref.decode_table(n,*ptr(models,mz),q,*ptr(cuts,noise,e,wire,tmp,saved,flags))==0
    assert np.array_equal(tmp,old) and np.array_equal(saved,z) and np.array_equal(flags,rec+1)
    # Nothing else at this receiver: assemble its feature bytes only from decoder outputs.
    obs=np.random.default_rng(seed).integers(0,256,(n,16),dtype='u1')
    obs[:,6:8]=old[:,1:3];obs[:,2:6]=old[:,3:7];obs[:,8]=old[:,7];obs[:,14:]=z
    np.savez(B/'cache'/(stream+'.npz'),cuts=cuts,decl=np.ascontiguousarray(mz[:,0]),alt=np.ascontiguousarray(models[:,:,0]),
             wire=wire,old=old,z=z,rank=rec)
    return obs,rec,int(sz[0]),hashlib.sha256(wire.tobytes()).hexdigest()
def fold(name,f):
    g=a.design(name,f)
    x=g['x'];te=g['te'];tr=~te;idx=np.flatnonzero(te);q=g['q'];n=len(x)
    z=x.copy(); z[:,:2]=0
    mz=a.fit_cost(z[tr],method='no_anchor')
    assert np.array_equal(mz[:,0],mz[:,1])
    rz,mn=score(x,mz);support=mn<a.START
    # Confirm the conditional optimum independently and check ranking with the prefix overwritten.
    assert np.array_equal(score(min_record(z,mz),mz)[0],mn)
    assert np.array_equal(score(z,mz)[0],rz)
    possible=rz<a.START
    u,v=local_features(z);assert (u.shape[1],v.shape[1])==(62,22)
    train=tr&(g['y']>=0)
    local=fit(u,g['y'],train,q);decl=fit(np.c_[u,v],g['y'],train,q)
    order=ranking(local(u));full=decl(np.c_[u,v]);of=features(x)
    truth=fit(np.column_stack(of),g['y'],train,q)(np.column_stack(of))
    del of
    hist=a.histogram(z[tr])+1;prior=hist/hist.sum(-1,keepdims=True)
    output=[];budgets=[]
    for key,p in [('local',full),('original',truth),('no_veto',truth)]:
        pref=ranking(p);D=pref[:,0]
        hit=possible if key=='no_veto' else possible&(D==full.argmax(1));miss=support&~hit
        assert (support|~hit).all()
        if key=='local':assert np.array_equal(hit,possible)
        dev=miss&tr
        sc=StandardScaler().fit(u[dev]);ridge=Ridge(alpha=100).fit(sc.transform(u[dev]),np.log(p[dev]))
        default=ridge.predict(sc.transform(u[te])).argmax(1)
        want=np.take_along_axis(np.argsort(pref,axis=1),order,axis=1)
        needed=want.argmin(1); assert np.array_equal(order[np.arange(n),needed],D)
        pair=order[np.arange(n),want[:,:2].argmin(1)]
        info=dict(age=g['age'][te],person=g['p'][te],D=D[te],y=g['y'][te],pos=g['pos'][te],
                  hit=hit[te],possible=possible[te],support=support[te],pair=pair[te],
                  changed=(truth.argmax(1)!=full.argmax(1))[te],old=order[te,0])
        for family in ('joint','switch'):
            role=~hit if family=='joint' else ~support
            pool=tr&role
            models=[];rr=np.zeros((n,q-1),'i8')
            for k in range(1,q):
                selected=pool&(needed==k)
                model=a.cost(z[selected],prior);model[:,1]=model[:,0];models.append(model)
                r=np.empty(n,'i8');lib.fallback_ranks(n,*ptr(model,x,r));rr[:,k-1]=r
            models=np.ascontiguousarray(models,'u1')
            cap,expected=a.alloc(rr,pool,needed,np.ones(n),np.diff(a.limits(q,24)),False)
            assert cap.sum()==a.WIDTH and np.all(models[:,:,0]==models[:,:,1])
            access=np.c_[np.ones(n,bool),(rr<cap)&role[:,None]]
            option=np.where(access,want,q+1).argmin(1)
            pred=np.where(hit,full.argmax(1),order[np.arange(n),option])[te]
            assert np.sum(pool&(needed>0)&(option==needed))==expected
            if family=='switch':pred=np.where(miss[te],default,pred)
            tx=np.where(hit,-1,option)[te]
            obs,actual,memory,digest=send(x[te],mz,models,cap,tx,10600+f,f"stream_{name}_{f}_{key}_{family}")
            X,Z=local_features(obs)
            assert np.array_equal(X,u[te])
            receiver=ranking(local(X))[np.arange(len(X)),np.maximum(actual,0)]
            H=actual==-1
            assert np.array_equal(H,hit[te])
            receiver[H]=decl(np.c_[X[H],Z[H]]).argmax(1)
            if family=='switch':
                # Evaluate support using only reconstructed fields, never the sender's support flag.
                masks=(score(obs,mz)[1]<a.START)&~H
                assert np.array_equal(masks,miss[te]) and np.all(actual[masks]==0)
                receiver[masks]=ridge.predict(sc.transform(X[masks])).argmax(1)
            assert np.array_equal(pred,receiver)
            info[family]=receiver
            if family=='switch':
                ix=miss[te]
                alt=alternatives(u,D,needed,order,dev,te)
                for which,prediction in alt.items():info[which]=np.where(ix,prediction,receiver)
                info['mandatory']=np.ascontiguousarray(x[te,2:9]).view('V7').reshape(-1)
            output.append(dict(source=name,fold=f,target=key,code=family,windows=len(tx),
                records=int(H.sum()),literal=int((actual==0).sum()),alt=int((actual>0).sum()),suppressed=int((possible[te]&~H).sum()),
                incorrect_bytes=0,incorrect_record=0,incorrect_action=0,reversed_anchor_errors=0,
                wrong_echo_rejected=len(tx),table_bytes=memory,wire_sha256=digest))
            for rank,m in enumerate(cap,1):budgets.append(dict(source=name,fold=f,target=key,code=family,rank=rank,addresses=m))
        np.savez_compressed(B/'cache'/f'{name}_{f}_{key}.npz',**info)
        print(name,f,key,len(idx),hit[te].sum(),[(info[r]!=info['D']).sum() for r in ('joint','switch','pair')],flush=True)
    for label,things in [('audit',output),('budgets',budgets)]:a.write(B/'cache'/f'{name}_{f}_{label}.csv',things)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions are required.')
    fold(sys.argv[2],int(sys.argv[3]))
