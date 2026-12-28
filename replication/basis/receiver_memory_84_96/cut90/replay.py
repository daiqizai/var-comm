"""All stages for a single dynamic ordering. Hold its priors, clock and cache fixed."""
import numpy as np,sys
from pathlib import Path
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'assign88'))
from results import gather,candidates,write,source,samples
from analyze import load
from core import read
def coeffs(age):
    coeff=read(R/'tables/weights.csv')
    step=age[:,None]>=30*np.arange(1,7)
    assert len(coeff)==60
    for k in ['first','second','third','final','both','early_only','late_only','refit4']:
        v=np.array([float(r[k]) for r in coeff]).reshape(10,6)
        a=step@v.T
        assert a.min()>-1e-7
        yield k,np.maximum(a,0)
def run(name):
    d=gather(name);pred=candidates(d);r,people,_=load(name)
    for k in ['p','age','hit','D','y']:assert np.array_equal(r[k],d[k])
    ids,idx=np.unique(r['p'],return_inverse=True)
    n=np.bincount(np.searchsorted(ids,people));N=n.sum()
    assert N==len(people)
    boot=samples(len(ids))
    h=d['hit'];z=h&np.isfinite(r['target']);y=d['y'];D=d['D']
    j=pred['joint_both'];s=pred['switch_both_ridge'];pair=pred['pair']
    assert (D[h]==j[h]).all() and (s[h]==j[h]).all()
    values=dict(opportunity=h*0.+1,z=h,scored=z,miss=D!=j,switch_miss=D!=s,pair_miss=D!=pair,
                match=(D!=s)*1.-(D!=j),truth=(j==y)*1.-(s==y),pair_gap=(j==y)*1.-(pair==y),label=y>=0)
    for task in ['ridge','trees']:
        for code in ['base','extra']:
            v=np.log1p(r['target'])-r[task+'_'+code]
            values[task+'_'+code]=np.where(z,v*v,0.)
    mat=np.column_stack(list(values.values()))
    summaries=[];links=[];individuals=[]
    for k,w in coeffs(r['age']):
        unit=np.column_stack([np.bincount(idx,weights=w.mean(1)*v) for v in mat.T])
        bylink=w.T@mat/N
        agg=unit.sum(0)/N
        assert np.allclose(agg,bylink.mean(0))
        row=dict(source=name,stage=k,n=N,people=len(n),**dict(zip(values,agg)))
        rep=np.vstack([agg,(boot@unit)/(boot@n)[:,None]])
        rows=dict(zip(values,rep.T))
        for model in ('ridge','trees'):
            diff=rows[model+'_base']-rows[model+'_extra']
            obs=rows[model+'_base']
            ratio=np.divide(diff,obs,out=np.full_like(diff,np.nan),where=obs>0)
            row[model+'_net']=diff[0]
            row[model+'_rel']=ratio[0] if obs[0]>0 else ''
            if np.isfinite(ratio).all():
                row[model+'_lo'],row[model+'_hi']=np.quantile(ratio[1:],[.025,.975])
            else:row[model+'_lo']=row[model+'_hi']=''
        for col in ['z','match','truth','pair_gap','miss']:
            row[col+'_lo'],row[col+'_hi']=np.quantile(rows[col][1:],[.025,.975])
        for i,person in enumerate(ids):individuals.append(dict(source=name,stage=k,person=person,n=n[i],**dict(zip(values,unit[i]))))
        for i,v in enumerate(bylink):links.append(dict(source=name,stage=k,link=i+1,**dict(zip(values,v))))
        summaries.append(row)
        print(name,k,*(round(float(row[j]),6) for j in ['opportunity','z','scored','miss','match','truth','ridge_net']),flush=True)
    for num in [summaries,links,individuals]:
        part={key:[v for v in num if v['stage']==key] for key in ['first','final','both','early_only','late_only']}
        for all_,only in [('first','early_only'),('final','late_only')]:
            for a,b,c in zip(part[all_],part[only],part['both']):
                for key in values: assert abs(a[key]-b[key]-c[key])<1e-5
    for key,a in [('summary',summaries),('trials',links),('people',individuals)]:write(R/'tables'/(name+'_'+key+'.csv'),a)
if __name__=='__main__':run(sys.argv[1])
