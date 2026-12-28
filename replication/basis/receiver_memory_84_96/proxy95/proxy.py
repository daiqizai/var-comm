"""Matched proxy controls with no target chest calibration. See protocol.md."""
import numpy as np,sys
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
R=Path(__file__).resolve().parent;B=R.parent
sys.path[:0]=[str(B/'work86'),str(B/'cut90')]
from moment import features_from_source,source,features,regress,load,cache,design,SOURCES,write,samples
from replay import coeffs
from core import read

def external(name):
    r,_,_=load(name);X,A=features_from_source(name)
    ok=r['hit']&np.isfinite(r['target'])
    return X[ok],A[ok,X.shape[1]:],np.log1p(r['target'][ok]),r['p'][ok],r['age'][ok]
def local(name,fold):
    g=design(name,fold)
    y=source(name)['target'][g['pos']-5]
    with np.load(cache(name,fold)) as a:
        ok=a['hit']&np.isfinite(y)
        v,b=features(g['x'][ok]);X=np.c_[v,np.eye(g['q'])[a['act'][ok]]]
    data=(X,b,np.log1p(y[ok]),g['p'][ok],g['age'][ok])
    return [tuple(col[g['te'][ok]==part] for col in data) for part in [False,True]]
def fit(train,test,fold):
    if train==test:tr,te=local(train,int(fold))
    else:tr,te=external(train),external(test)
    X,Z,y,p,_=tr;V,U,t,q,age=te
    assert Z.shape[1]==24 and not set(p)&set(q)
    group=(p if train!=test else np.searchsorted(np.unique(p),p))%3
    def predict(m,z):
        std=StandardScaler().fit(X[m])
        model=Ridge(alpha=100).fit(std.transform(X[m]),Z[m])
        return model.predict(std.transform(z))
    hat=np.full_like(Z,np.nan,dtype=float)
    for f in range(3):
        i=group==f
        assert sum(i)>0 and not set(p[i])&set(p[~i])
        hat[i]=predict(~i,X[i])
    ref=predict(np.ones(len(p),dtype=bool),V)
    assert np.isfinite(hat).all() and np.isfinite(ref).all()
    base=np.vstack((np.c_[X,hat],np.c_[V,ref]))
    full=np.c_[base,np.vstack([Z,U])]
    j=np.arange(len(base))<len(y)
    response=np.r_[y,np.full(len(q),np.nan)]
    result=dict(p=q,age=age,true=t)
    for method in ['ridge','trees']:
        for tag,h in [('base',base),('extra',full)]:
            result[method+'_'+tag]=regress(h,response,j,~j,method)
            print(train,test,fold,method,tag,len(y),len(t),flush=True)
    np.savez(R/'cache'/f'{train}_{test}_{fold}.npz',**result)
def summary(test):
    stats=[];by=[]
    for train in [test,('PAMAP2' if test=='MHEALTH' else 'MHEALTH')]:
        mode='local' if train==test else 'transfer'
        src=[dict(np.load(R/'cache'/f'{train}_{test}_{f}.npz')) for f in (range(SOURCES[test][1]) if train==test else ['all'])]
        data={k:np.concatenate([s[k] for s in src]) for k in src[0]}
        w=dict(coeffs(data['age']))['final'].mean(1)
        ref,=[s for s in read(B/'cut90/tables'/(test+'_summary.csv')) if s['stage']=='final']
        assert abs(w.sum()/int(ref['n'])-float(ref['scored']))<1e-8
        ids,index=np.unique(data['p'],return_inverse=True);boot=samples(len(ids))
        for method in ['ridge','trees']:
            vals=[np.bincount(index,weights=w*(data[method+'_'+key]-data['true'])**2) for key in ('base','extra')]
            L,G=vals;d=1-G.sum()/L.sum()
            lo,hi=np.quantile(1-(boot@G)/(boot@L),[.025,.975])
            key=dict(train=train,test=test,mode=mode,reader=method)
            stats.append(dict(**key,n=len(w),people=len(ids),control=L.sum()/w.sum(),extra=G.sum()/w.sum(),
                      rel=d,lo=lo,hi=hi,up=(L>G).sum(),net=(L.sum()-G.sum())/int(ref['n'])))
            for person,l,g in zip(ids,L,G):
                by.append(dict(**key,person=person,loss0=l,loss1=g,rel=1-g/l))
            print(test,mode,method,d,lo,hi,flush=True)
    for k,r in [('summary',stats),('people',by)]:write(R/'tables'/(test+'_'+k+'.csv'),r)
if __name__=='__main__':
    if len(sys.argv)==2:summary(sys.argv[1])
    else:fit(*sys.argv[1:])
