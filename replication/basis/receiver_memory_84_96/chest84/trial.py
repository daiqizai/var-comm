"""Frozen one-second features, exact eight-byte checks and secondary task readers."""
from pathlib import Path
import numpy as np
import sys,ctypes,os,csv
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.ensemble import ExtraTreesRegressor
R=Path(__file__).resolve().parent;BASE=R.parent
sys.path.insert(0,str(BASE/'align79'))
from align import choice,check,write,fit_cost,rank,apply,weights,samples,LIMIT
from core import ages,features,encode_emg
SOURCES={'MHEALTH':(R,5,12),'PAMAP2':(BASE/'pam85',3,18)}
def source(name):
    with np.load(SOURCES[name][0]/'evidence/series.npz') as f:return dict(f)
def design(name,fold):
    s=source(name);q=SOURCES[name][-1]
    seq=s['seq'];p=s['person'];age=ages(seq);ix=np.flatnonzero(age>=30)
    assert (seq[ix]==seq[ix-30]).all()
    hold=p%SOURCES[name][1]==fold
    assert not set(p[hold])&set(p[~hold])
    g=encode_emg(s['features'],~hold)
    x=np.ascontiguousarray(np.c_[g[ix-30,:2],g[ix-20,:2],g[ix-10,:2],g[ix],g[ix-5,:2]])
    assert x.shape==(len(ix),16)
    return dict(x=x,te=hold[ix],p=p[ix],age=age[ix],pos=ix,seq=seq[ix],y=s['label'][ix-5],q=q,nt=hold.sum())
def reader(v,y,train,q):
    z=StandardScaler().fit(v[train]);lr=LogisticRegression(C=.01,max_iter=2000,tol=1e-6,random_state=68001)
    lr.fit(z.transform(v[train]),y[train]);assert lr.n_iter_.max()<2000
    probs=np.full((len(v),q),1e-12);probs[:,lr.classes_]=lr.predict_proba(z.transform(v))
    return np.argsort(-probs,axis=1,kind='stable').astype('u1')
def codec(g):
    x=g['x'];y=g['y'];tr=~g['te'];train=tr&(y>=0)
    v,b=features(x)
    legacy=reader(v,y,train,g['q']);full=reader(np.c_[v,b],y,train,g['q'])
    a=fit_cost(x[tr],old=True);z=fit_cost(x[tr])
    rx=apply(x,a,[LIMIT])[0].astype('i8');rz=rank(x,z).astype('i8')
    d=dict(x=x,rank=rx,full=rz,order=legacy,preference=full)
    cuts,hit,j,act=choice(d,24)
    pair=choice(d,0,True)[3]
    geo=choice(d,0,False)[3]
    assert np.array_equal(full[hit,0],act[hit])
    assert np.array_equal(geo[~hit & (j>0) & (act==full[:,0])],act[~hit & (j>0) & (act==full[:,0])])
    check(d,a,z)
    return dict(rx=rx,rz=rz,hit=hit,old=legacy[:,0],D=full[:,0],pair=pair,geo=geo,act=act,order=legacy,pref=full,index=j)
def regress(A,L,train,test,method):
    if method=='ridge':
        norm=StandardScaler().fit(A[train])
        fit=Ridge(alpha=100).fit(norm.transform(A[train]),L[train])
        return np.maximum(fit.predict(norm.transform(A[test])),0)
    assert method=='trees'
    rf=ExtraTreesRegressor(n_estimators=64,max_depth=18,min_samples_leaf=20,max_features=1.,random_state=8401,n_jobs=1)
    rf.fit(A[train],L[train])
    return np.maximum(rf.predict(A[test]),0)
def regression_features(g,r):
    v,b=features(g['x'])
    ctrl=np.c_[v,np.eye(g['q'])[r['act']]]
    return ctrl,np.c_[ctrl,b]
def folder(name):return SOURCES[name][0]
def cache(name,fold):return folder(name)/'cache'/('fold%d.npz'%fold)
def run(name,fold):
    g=design(name,fold);x=g['x'];te=g['te'];tr=~te
    print('start',name,fold,x.shape,tr.sum(),te.sum(),flush=True)
    p=cache(name,fold);p.parent.mkdir(parents=True,exist_ok=True)
    r=codec(g)
    ck=BASE/'align79/cache/MHEALTH.npz'
    if name=='MHEALTH' and ck.exists() and (BASE/'select76/cache/MHEALTH.npz').exists():
        with np.load(ck) as ref,np.load(BASE/'select76/cache/MHEALTH.npz') as old:
            ix=old['fold']==fold
            for k in ('D','old','pair','p','age'):assert np.array_equal((r if k in r else g)[k][te],old[k][ix]),k
            for k,refkey in [('hit','hits'),('act','acts')]:assert np.array_equal(r[k][te],ref[refkey][ix,3]),k
    np.savez_compressed(p,**r)
    print('checked',name,fold,int(r['hit'][te].sum()),flush=True)
    o,j=regression_features(g,r)
    target=source(name)['target'][g['pos']-5]
    valid=np.isfinite(target)&r['hit'];L=np.log1p(target)
    train=valid&tr;test=valid&te
    assert not set(g['p'][train])&set(g['p'][test])
    out=dict({k:v[te] for k,v in g.items() if k in ('age','y','pos','p')},target=target[te],train=np.array(train.sum()))
    for k in ['old','D','pair','geo','act','hit','rz','index']:out[k]=r[k][te]
    for method in ('ridge','trees'):
        for label,val in [('base',o),('extra',j)]:
            pred=np.full(te.sum(),np.nan)
            pred[valid[te]]=regress(val,L,train,test,method)
            out[method+'_'+label]=pred
    np.savez_compressed(p.parent/('pred%d.npz'%fold),**out)
    print('reviewed',name,fold,int(train.sum()),int(test.sum()),flush=True)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Use Python without -O.')
    run(sys.argv[1],int(sys.argv[2]))
