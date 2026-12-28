"""Reproduce both cross-source readers, isolate mean residual vs dispersion, then calibrate."""
from pathlib import Path
import numpy as np,sys
H=Path(__file__).resolve().parent;B=H.parent
sys.path[:0]=[str(B/'work86'),str(B/'cut90')]
from moment import features_from_source,source,features,regress,load,cache,design,SOURCES,write,samples
from replay import coeffs
from core import read
def target_data(name):
    # The mapping is frozen in the earlier transfer experiment.
    coarsen={'MHEALTH':[0,1,2,3,6,7,7,7,5,4,4,7],'PAMAP2':[2,1,0,3,4,5,7,7,7,7,6,6,7,7,7,7,7,7]}
    t=source(name)['target'];allrows=[]
    for f in range(SOURCES[name][1]):
        g=design(name,f);te=g['te']
        with np.load(cache(name,f)) as r:
            z=t[g['pos']-5];sel=np.isfinite(z)&r['hit'];x=g['x'][sel];old,more=features(x)
            labels=np.array(coarsen[name])[r['act'][sel]]
            a=np.c_[old,np.eye(8)[labels]]
            allrows.append(dict(fold=np.full(len(a),f),person=g['p'][sel],te=te[sel],age=g['age'][sel],y=np.log1p(z[sel]),
                                labeled=(g['y'][sel]>=0),base=a,more=more))
    return {k:np.concatenate([r[k] for r in allrows]) for k in allrows[0]}
def process(train,test):
    r,_,_=load(train);src=features_from_source(train)
    v=target_data(test)
    T=v['te'];m=r['hit']&np.isfinite(r['target'])
    # Both development and held-out records are predicted by the same external model.
    y=np.r_[np.log1p(r['target'][m]),np.full(len(T),np.nan)]
    tr=np.arange(len(y))<m.sum();true=v['y'];assert np.isnan(y[~tr]).all()
    vals=dict(coeffs(v['age']))
    w=vals['final'].mean(1);ref=vals['refit4'].mean(1)
    ids,j=np.unique(v['person'][T],return_inverse=True)
    n=len(ids);boot=samples(n)
    tables=[];params=[];slices=[];people=[]
    for method in ('ridge','trees'):
        def fit(k,to):
            return regress(np.vstack((src[k][m],to)),y,tr,~tr,method)
        base=fit(0,v['base']);extra=fit(1,np.c_[v['base'],v['more']])
        held=(true[T],base[T],extra[T])
        wrong1,wrong2=[(t-held[0])**2 for t in held[1:]]
        rep=1-(ref[T]@wrong2)/(ref[T]@wrong1)
        if (B/'work86/tables'/(test+'_transfer.csv')).exists():
            old,=[p for p in read(B/'work86/tables'/(test+'_transfer.csv')) if p['method']==method and p['task']=='4']
            assert abs(rep-float(old['rel']))<1e-8
        for mode in ('frozen','offset','affine','blend'):
            pair=np.stack([base,extra],axis=1)
            if mode!='frozen':
                for i in np.unique(v['fold']):
                    train_here=(v['fold']==i)&~T;target=(v['fold']==i)&T
                    assert not set(v['person'][train_here])&set(v['person'][target])
                    def mean(a):return np.average(a[train_here],weights=w[train_here])
                    row=dict(train=train,test=test,reader=method,fold=i,mode=mode,n=int(train_here.sum()),held=int(target.sum()))
                    for f,X in enumerate([base,extra]):
                        a=1. if mode=='offset' else mean((true-mean(true))*(X-mean(X)))/mean((X-mean(X))**2)
                        b=mean(true)-a*mean(X)
                        ix=(v['fold']==i)
                        pair[ix,f]=np.maximum(0,a*X[ix]+b)
                        row.update({'slope'+str(f):a,'offset'+str(f):b})
                    theta=1.
                    if mode=='blend':
                        diff=pair[:,1]-pair[:,0]
                        theta=np.clip(mean((true-pair[:,0])*diff)/max(1e-15,mean(diff*diff)),0,1)
                        pair[target,1]=pair[target,0]+theta*diff[target]
                    row['weight']=theta;params.append(row)
            a,b=(pair[T]-true[T,None]).T
            coef=w[T];den=coef.sum();key=dict(train=train,test=test,reader=method,mode=mode)
            def avg(a):return (a@coef)/den
            p0=avg(a*a);p1=avg(b*b);d=p0-p1;gain=1-p1/p0
            bias0=avg(a);bias1=avg(b)
            v0=avg((a-bias0)**2);v1=avg((b-bias1)**2)
            bias_gain=bias0**2-bias1**2
            assert abs(d-bias_gain-(v0-v1))<1e-12
            L,R=[np.bincount(j,weights=x*x*coef) for x in (a,b)]
            lo,hi=np.quantile(1-(boot@R)/(boot@L),[.025,.975])
            tables.append(dict(**key,mse0=p0,mse1=p1,gain=d,rel=gain,lo=lo,hi=hi,up=int((L>R).sum()),people=n,
                       mean0=bias0,mean1=bias1,var0=v0,var1=v1,bias_gain=bias_gain,var_gain=v0-v1,original_ratio=rep))
            for person,l,r1 in zip(ids,L,R):
                people.append(dict(**key,person=person,loss0=l,loss1=r1,relative=1-r1/l))
            for label in [False,True]:
                sel=(v['labeled'][T]==label)
                l0=avg(sel*(a*a));l1=avg(sel*(b*b))
                slices.append(dict(**key,known=int(label),share=avg(sel),base=l0,extra=l1,contribution=l0-l1,relative=1-l1/l0))
            print(test,method,mode,*(round(x,6) for x in (gain,lo,hi,bias_gain,v0-v1)),flush=True)
    for k,q in [('summary',tables),('parameters',params),('slices',slices),('people',people)]:write(H/'tables'/(test+'_'+k+'.csv'),q)
if __name__=='__main__':process(sys.argv[1],sys.argv[2])
