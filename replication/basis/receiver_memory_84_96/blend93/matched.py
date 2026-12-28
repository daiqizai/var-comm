"""Post-hoc falsification of a pure second-reader explanation of R92."""
from pathlib import Path
import sys,numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
H=Path(__file__).resolve().parent;B=H.parent
sys.path.insert(0,str(B/'shift92'))
from shift import load,features_from_source,target_data,coeffs,read,write,regress,samples

def run(train,test):
    r,_,_=load(train)
    v=target_data(test);T=v['te'];w=dict(coeffs(v['age']))['final'].mean(1)
    X,A=features_from_source(train)
    m=r['hit']&np.isfinite(r['target']);y=np.log1p(r['target'][m])
    Z=A[m,X.shape[1]:];X=X[m];ids=r['p'][m]
    V=v['base'];true=v['y']
    assert X.shape[1]==V.shape[1] and Z.shape[1]==24
    def fit(x,to,kind='trees',alt=False):
        if alt:
            return ExtraTreesRegressor(n_estimators=64,max_depth=18,min_samples_leaf=20,max_features=1.,random_state=9301,n_jobs=1).fit(x,y).predict(to)
        j=np.arange(len(x)+len(to))<len(x)
        return regress(np.vstack([x,to]),np.r_[y,np.full(len(to),np.nan)],j,~j,kind)
    def proxy():
        def estimate(tr,xt):
            norm=StandardScaler().fit(X[tr])
            return Ridge(alpha=100).fit(norm.transform(X[tr]),Z[tr]).predict(norm.transform(xt))
        p=np.full_like(Z,np.nan,dtype=float)
        for f in range(3):
            te=ids%3==f
            assert not set(ids[te])&set(ids[~te])
            p[te]=estimate(~te,X[te])
        assert np.isfinite(p).all()
        return fit(np.c_[X,p],np.c_[V,estimate(np.ones(len(ids),dtype=bool),V)])
    def sham():
        rng=np.random.default_rng(9316)
        return fit(np.c_[X,Z[rng.permutation(len(Z))]],np.c_[V,Z[rng.integers(len(Z),size=len(V))]])
    base=fit(X,V);params=[];people=[];summary=[]
    def calibrated(other,mode):
        out=np.full(len(T),np.nan)
        for f in np.unique(v['fold']):
            tr=~T&(v['fold']==f);te=T&(v['fold']==f)
            assert not set(v['person'][te])&set(v['person'][tr])
            def mean(a):return np.average(a[tr],weights=w[tr])
            meta=dict(train=train,test=test,mode=mode,fold=f,calibration=tr.sum(),held=te.sum())
            def apply(x,j):
                a=mean((true-mean(true))*(x-mean(x)))/mean((x-mean(x))**2)
                b=mean(true)-a*mean(x)
                meta['slope'+j]=a;meta['offset'+j]=b
                return np.maximum(0,a*x+b)
            p=apply(base,'0');delta=apply(other,'1')-p
            scale=np.clip(mean((true-p)*delta)/max(1e-15,mean(delta*delta)),0,1)
            meta['weight']=scale
            out[te]=p[te]+scale*delta[te];params.append(meta)
        assert np.isfinite(out[T]).all()
        return out[T]
    old,=[k for k in read(B/'shift92/tables'/(test+'_summary.csv')) if k['reader']=='trees' and k['mode']=='blend']
    target=calibrated(fit(np.c_[X,Z],np.c_[V,v['more']]),'real')
    persons,j=np.unique(v['person'][T],return_inverse=True);boot=samples(len(persons))
    def loss(p):return np.bincount(j,weights=w[T]*(p-true[T])**2)
    R=loss(target);den=w[T].sum()
    assert abs(R.sum()/den-float(old['mse1']))<1.e-8
    for key,fn in [('single',lambda:base),('seed',lambda:fit(X,V,alt=True)),('predicted',proxy),('sham',sham),('ridge',lambda:fit(X,V,'ridge'))]:
        other=calibrated(fn(),key)
        L=loss(other)
        if key=='single':assert abs(L.sum()/den-float(old['mse0']))<1.e-8
        gain=1-R.sum()/L.sum()
        lo,hi=np.quantile(1-(boot@R)/(boot@L),[.025,.975])
        h=dict(train=train,test=test,mode=key)
        summary.append(dict(**h,control=L.sum()/den,real=R.sum()/den,rel=gain,lo=lo,hi=hi,up=(L>R).sum(),people=len(persons)))
        for p,l,r1 in zip(persons,L,R):
            people.append(dict(**h,person=p,control=l,real=r1,rel=1-r1/l))
        print(train,test,key,*[round(i,6) for i in (gain,lo,hi)],flush=True)
    for key,rows in [('summary',summary),('people',people),('parameters',params)]:
        write(H/'tables'/(test+'_'+key+'.csv'),rows)
if __name__=='__main__':run(*sys.argv[1:])
