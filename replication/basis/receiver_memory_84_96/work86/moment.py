"""A common cohort across seven target windows and fully external secondary regression."""
from pathlib import Path
import numpy as np
import sys
HERE=Path(__file__).resolve().parent;BASE=HERE.parent
sys.path.insert(0,str(BASE/'chest84'))
from trial import design,source,cache,SOURCES,regress,weights,features,samples,write
from analyze import load,itemize
T=HERE/'tables'
SHIFT=[-10,-8,-6,-5,-4,-2,0]
def predictions(name):
    a=source(name);tar=a['target'];bags=[]
    for f in range(SOURCES[name][1]):
        g=design(name,f);j=g['pos'];tr=~g['te'];r=dict(np.load(cache(name,f)))
        k=j[:,None]+np.array(SHIFT)
        assert np.all(a['seq'][k]==g['seq'][:,None])
        y=tar[k];eligible=r['hit']&np.isfinite(y).all(1)
        train=tr&eligible;test=(~tr)&eligible
        v,b=features(g['x'])
        ctrl=np.c_[v,np.eye(g['q'])[r['act']]]
        output=dict(p=g['p'][test],age=g['age'][test],pos=j[test],y=y[test])
        for mode in ('base','extra','base_label','extra_label'):
            z=ctrl if mode.startswith('base') else np.c_[ctrl,b]
            if mode.endswith('label'):z=np.c_[z,np.eye(g['q']+1)[g['y']+1]]
            response=y if '_' not in mode else y[:,[3]]
            output[mode]=regress(z,np.log1p(response),train,test,'ridge').reshape(test.sum(),-1)
        print(name,f,train.sum(),test.sum(),flush=True)
        bags.append(output)
    v={k:np.concatenate([b[k] for b in bags]) for k in bags[0]}
    return v,a['person']
def metric(name):
    v,people=predictions(name)
    ids,index=np.unique(v['p'],return_inverse=True);n=len(ids)
    assert np.array_equal(ids,np.unique(people))
    rows=[];details=[];stat=[]
    for task in (4,1):
        w=weights(v['age'],task=task).mean(1);boot=samples(n)
        sums=lambda x:np.bincount(index,weights=w*x,minlength=n)
        den=sums(1)
        gains=[]
        for k,offset in list(enumerate(SHIFT))+[(7,-5)]:
            suffix='_label' if k==7 else ''
            y=v['y'][:,3 if k==7 else k]
            a=v['base'+suffix][:,0 if k==7 else k]
            b=v['extra'+suffix][:,0 if k==7 else k]
            l0=sums((np.log1p(y)-a)**2);l1=sums((np.log1p(y)-b)**2)
            gains.append(l0-l1)
            ratio=1-(boot@l1)/(boot@l0)
            lo,hi=np.quantile(ratio,[.025,.975])
            header=dict(source=name,task=task,offset=offset*200,reader='label' if k==7 else 'normal')
            rows.append(dict(**header,records=den.sum()/len(people),rows=len(index),mse0=l0.sum()/den.sum(),mse1=l1.sum()/den.sum(),
                      gain=(l0.sum()-l1.sum())/den.sum(),rel=1-l1.sum()/l0.sum(),lo=lo,hi=hi,up=int(sum(l1<l0))))
            for t,j in enumerate(ids):details.append(dict(**header,person=j,n=int(np.sum(people==j)),weight=den[t],l0=l0[t],l1=l1[t],gain=(l0[t]-l1[t])/den[t],rel=1-l1[t]/l0[t]))
        d=gains[3]-(gains[0]+gains[6])/2
        ci=np.quantile((boot@d)/(boot@den),[.025,.975])
        stat.append(dict(source=name,task=task,delta=d.sum()/den.sum(),lo=ci[0],hi=ci[1],up=sum(d>0),people=n))
    for tag,tab in [('timing',rows),('people',details),('contrast',stat)]:write(T/(name+'_'+tag+'.csv'),tab)
    print(name,[(t['offset'],t['reader'],round(t['rel'],5)) for t in rows if t['task']==4],stat[0])
def features_from_source(name):
    # Common action map in the order stand, sit, lie, walk, run, cycle, stairs, other.
    maps={'MHEALTH':[0,1,2,3,6,7,7,7,5,4,4,7],
          'PAMAP2':[2,1,0,3,4,5,7,7,7,7,6,6,7,7,7,7,7,7]}
    ctrl=[];z=[]
    for f in range(SOURCES[name][1]):
        g=design(name,f);h=g['te'];v,b=features(g['x'][h])
        with np.load(cache(name,f)) as r:
            c=np.asarray(maps[name])[r['act'][h]]
            ctrl.append(np.c_[v,np.eye(8)[c]])
        z.append(b)
    a=np.vstack(ctrl)
    return a,np.c_[a,np.vstack(z)]
def transfer(train_name,test_name):
    # No chest supervision from the receiving domain in fitting, selection or normalization.
    tr_data,_p,_meta=load(train_name);te_data,p,_meta=load(test_name)
    xtrain=features_from_source(train_name);xtest=features_from_source(test_name)
    rt=tr_data['hit']&np.isfinite(tr_data['target'])
    y=np.log1p(tr_data['target'][rt]);n=rt.sum();N=len(te_data['p'])
    joined=np.r_[y,np.full(N,np.nan)]
    tr=np.arange(n+N)<n;te=~tr
    out={k:v for k,v in te_data.items() if k not in ('ridge_base','ridge_extra','trees_base','trees_extra')}
    for method in ['ridge','trees']:
        for part,a,b in zip(['base','extra'],xtrain,xtest):
            data=np.vstack((a[rt],b))
            out[method+'_'+part]=regress(data,joined,tr,te,method)
        print(train_name,'->',test_name,method,flush=True)
    results=[];people=[]
    for method in ['ridge','trees']:
        for task in [4,1]:
            h=dict(train=train_name,test=test_name,task=task,method=method,fit_n=n)
            a,b,c=itemize(out,p,task,method)
            results.append({**h,**a})
            people.extend([{**h,**s} for s in b])
            print(test_name,method,task,*(round(a[k],6) for k in ['rel','person_ratio_lo','person_ratio_hi','up']),flush=True)
    for k,v in [('transfer',results),('transfer_people',people)]:write(T/(test_name+'_'+k+'.csv'),v)
if __name__=='__main__':
    if sys.argv[1]=='transfer':transfer(sys.argv[2],sys.argv[3])
    else:metric(sys.argv[1])
