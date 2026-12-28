"""A row switch that delivers precisely the joint code's declaration set."""
from pathlib import Path
import numpy as np,sys,ctypes,itertools,os
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.preprocessing import StandardScaler
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'chest84'))
from trial import design,source,SOURCES,cache,features,fit_cost,rank,choice,weights,LIMIT,samples,write
from core import predict
from mixed import send
BASES=('old','logistic','ridge','tree')
def min_record(x,m):
    # The token-level code orders by total cost and then lexicographically.
    u=np.unpackbits(x[:,:8],axis=1).reshape(len(x),4,16)
    z=np.zeros((len(x),16),'u1')
    for j in range(16):
        o,a,b,p=u[:,:,j].T
        base=a*8+b*4+p*2
        z[:,j]=(m[j,o,base+1]<m[j,o,base])
    t=np.zeros((len(x),16),'u1')
    t[:,:9]=x[:,:9]
    t[:,14:]=np.packbits(z,axis=1)
    return t
def check_small():
    rng=np.random.default_rng(8702)
    # Explicit sort for four positions. For each X check the first Z in the code.
    rows=np.array(list(itertools.product(range(16),repeat=4)),'u1')
    order=rows.astype('i8')@np.array([4096,256,16,1])
    key=(rows>>1).astype('i8')@np.array([512,64,8,1])
    tests=[]
    for j in range(12):
        cost=rng.integers(0,7,(4,16))
        if not j:cost*=0
        score=cost[np.arange(4),rows].sum(1)
        a=np.lexsort((order,score))
        row,k=np.unique(key[a],return_index=True)
        values=rows[a[k]]
        even=values & 14
        assert np.array_equal(values,even+(cost[np.arange(4),even+1]<cost[np.arange(4),even]))
        tests.append(dict(case=j,rows=len(row),points=len(a),errors=0))
    write(P/'tables'/'small.csv',tests)
def wire(g,r,md,mz,mn):
    x=g['x'];n=len(x);q=g['q']
    d=dict(x=x,full=r['rz'],rank=r['rx'],order=r['order'],preference=r['pref'])
    cuts,h,act,y=choice(d,24)
    packet,legacy,hit,dec=send(d,24,False)
    assert np.array_equal(dec,r['act']) and np.array_equal(y,dec) and np.array_equal(h,r['hit'])
    supp=mn<cuts[0]
    assert (mn<=r['rz']).all()
    packet[supp&~hit]=legacy[supp&~hit]
    echo=legacy[:,0]&127
    buf=[np.ascontiguousarray(t,dt) for t,dt in [(md,'u1'),(mz,'u1'),(cuts,'u8'),(x[:,:2],'u1'),(echo,'u1'),(packet,'u1')]]
    recovered=np.zeros_like(legacy);bonus=np.zeros((n,2),'u1');flag=np.zeros((n,2),'u1')
    dll=ctypes.CDLL(str(P/'cache/rows.so'));p=ctypes.c_void_p;i=ctypes.c_int
    dll.recover_rows.argtypes=[i,p,p,i,p,p,p,p,p,p,p]
    args=[a.ctypes.data for a in buf+[recovered,bonus,flag]]
    assert dll.recover_rows(n,*args[:2],q,*args[2:])==0
    assert np.array_equal(legacy,recovered) and np.array_equal(supp,flag[:,1])
    assert np.array_equal(flag[:,0]==0,hit) and np.array_equal(bonus[hit],x[hit,14:])
    assert np.array_equal(flag[:,0].astype(int)-1,np.where(hit,-1,np.where(supp,0,act)))
    assert np.array_equal(r['order'][np.flatnonzero(~supp),flag[~supp,0]-1],dec[~supp])
    # Include actual covered, erased but supportable and non-supportable rows.
    take=np.random.default_rng(8700)
    subset=[]
    for mask in [hit,supp&~hit,~supp]:
        ids=np.flatnonzero(mask&g['te'])
        subset.extend(take.choice(ids,size=min(10,len(ids)),replace=False))
    xs=np.ascontiguousarray(x[subset]);val=np.ascontiguousarray(mn[subset],'u8')
    dll.verify_min.argtypes=[i,p,p,p]
    assert dll.verify_min(len(xs),buf[1].ctypes.data,xs.ctypes.data,val.ctypes.data)==0
    return len(xs)
def defaults(g,r,supp):
    a,b=features(g['x']);tr=~g['te'];q=g['q']
    train=tr&(g['y']>=0)
    p=predict(np.c_[a,b],g['y'],train,np.ones(len(a),bool),q)
    assert (p.argmax(1)==r['D']).all()
    miss=supp&~r['hit'];m=tr&miss
    allpred=[r['old']]
    norm=StandardScaler().fit(a[m])
    A=norm.transform(a)
    log=LogisticRegression(C=.01,max_iter=2000,tol=1e-6).fit(A[m],r['D'][m])
    assert log.n_iter_.max()<2000
    allpred.append(log.predict(A));allpred.append(Ridge(alpha=100).fit(A[m],np.log(p[m])).predict(A).argmax(1))
    # Predict the teacher's rank in the legacy order, including rank zero.
    cls=np.argmax(r['order']==r['D'][:,None],axis=1)
    u=np.c_[a,np.eye(q)[r['old']]]
    model=ExtraTreesClassifier(n_estimators=64,max_depth=16,min_samples_leaf=20,max_features=32,random_state=8701,n_jobs=1)
    model.fit(u[m],cls[m])
    j=model.predict(u)
    allpred.append(r['order'][np.arange(len(cls)),j])
    return np.stack(allpred,axis=1).astype('u1'),int(m.sum())
def stem(name,fold):return P/'cache'/(name+str(fold)+'.npz')
def compute(name,f):
    g=design(name,f);u=g['x'];te=g['te'];tr=~te;r=dict(np.load(cache(name,f)))
    md=fit_cost(u[tr],old=True);mz=fit_cost(u[tr])
    mzx=min_record(u,mz);mn=rank(mzx,mz).astype('i8')
    supp=mn<3*LIMIT//4
    checks=wire(g,r,md,mz,mn)
    pred,count=defaults(g,r,supp)
    np.savez_compressed(stem(name,f),pred=pred,mn=mn,count=count,checks=checks)
    print(name,f,'Z events and possible rows',r['hit'][te].sum(),supp[te].sum(),'of',te.sum(),checks,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='small':check_small()
    else:compute(sys.argv[1],int(sys.argv[2]))
