"""Additional row switches with different exact-record cutoffs. No control reads the audit target."""
from pathlib import Path
import sys,numpy as np,ctypes
R=Path(__file__).resolve().parent;B=R.parent
sys.path.insert(0,str(B/'assign88'))
import allocate as a
from shadow import stem,design,cache,source,SOURCES,fit_cost,write,weights,features,predict,LIMIT,StandardScaler,Ridge,LogisticRegression
from trial import regress
from mixed import limits
C=R/'cache';T=R/'tables'
def score(name,f):
    g=design(name,f);tr=~g['te'];te=~tr;x=g['x'];q=g['q']
    r=dict(np.load(cache(name,f)));row=dict(np.load(stem(name,f)))
    ref=dict(np.load(a.C/(name+str(f)+'.npz')))
    code=fit_cost(x[tr]);dll=a.library()
    h=a.histogram(x[tr])+1;prior=h/h.sum(-1,keepdims=True)
    j=(r['order']==r['D'][:,None]).argmax(1)
    pref=np.take_along_axis(np.argsort(r['pref'],axis=1),r['order'],axis=1)
    A,E=features(g['x']);w=weights(g['age']).mean(1)
    trained=tr&(g['y']>=0)
    model=predict(np.c_[A,E],g['y'],trained,np.ones(len(te),bool),q)
    assert (model.argmax(1)==r['D']).all()
    out={};checks=[]
    for share in range(9):
        # In each standalone run the same development optimizer is used with a new pool size.
        front=share*(LIMIT//8);rem=LIMIT-front
        a.WIDTH=rem;a.START=front;a.DELTA=rem//256
        hit=r['rz']<front;support=row['mn']<front
        assert (support[hit]).all()
        expected=(~support)&tr
        actmask=support&~hit;miss=actmask&tr
        rr=np.full((len(x),q-1),LIMIT,'i8')
        books=[]
        for k in range(1,q):
            needed=expected&(j==k)
            table=a.cost(x[needed],prior);books.append(table)
            sel=needed|(te&~support)
            if rem>0:rr[sel,k-1]=a.ranks(dll,table,x[sel])
        if rem>0:cap,_=a.alloc(rr,expected,j,w,np.diff(limits(q,share*4)),False)
        else:cap=np.zeros(q-1,'i8')
        assert cap.sum()+front==LIMIT
        usable=np.c_[np.ones(len(x),bool),(rr<cap)&~support[:,None]]
        which=np.where(usable,pref,q+1).argmin(1)
        received=np.where(hit,r['D'],r['order'][np.arange(len(x)),which])
        a.verify(dll,np.ascontiguousarray(books,'u1'),code,cap,x[te],r['rz'][te],which[te],rr[te])
        masks=actmask&te
        preds=[received[te]]
        if share>0:
            assert miss.sum()>0
            norm=StandardScaler().fit(A[miss]);train=norm.transform(A[miss]);ev=norm.transform(A[masks])
            f0=LogisticRegression(C=.01,max_iter=2000,tol=1e-6).fit(train,r['D'][miss]);assert f0.n_iter_.max()<2000
            score=Ridge(alpha=100).fit(train,np.log(model[miss])).predict(ev)
            for est in [f0.predict(ev),score.argmax(1)]:
                v=received[te].copy();v[actmask[te]]=est;preds.append(v)
        for k,pred in zip(['old','logistic','ridge'],preds):
            out['v'+str(share)+'_'+k]=pred
            if share==6:
                target=ref['switch_both'].copy()
                target[ref['mask']]=ref['default'][ref['mask'],a.BASES.index(k)]
                assert np.array_equal(pred,target)
        out['v'+str(share)+'_hit']=hit[te]
        checks.append(dict(source=name,fold=f,parts=share,n=int(te.sum()),z=int(hit[te].sum()),support=int(support[te].sum()),miss_train=int(miss.sum()),errors=0))
        print(name,f,share,'ready',flush=True)
    # The simulated transmission has finished. The auxiliary audit is fitted only now.
    target=source(name)['target'][g['pos']-5]
    valid=np.isfinite(target)
    old=np.c_[A,np.eye(q)[r['D']]]
    pred=[regress(o,np.log1p(target),tr&valid,te,'ridge') for o in (old,np.c_[old,E])]
    Y=np.log1p(target[te])
    out['eligible']=valid[te]
    out['value']=np.where(valid[te],(Y-pred[0])**2-(Y-pred[1])**2,0)
    out.update(fold=np.full(te.sum(),f),pos=g['pos'][te])
    key=name+str(f);np.savez_compressed(C/(key+'.npz'),**out)
    write(C/(key+'.csv'),checks)
if __name__=='__main__':score(sys.argv[1],int(sys.argv[2]))
