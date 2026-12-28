"""Fixed-development primary and pooled post-hoc control. Positive mismatch gap favors joint."""
from allocate import *
from core import read
def gather(name,save=False):
    vals=[]
    for i in range(SOURCES[name][1]):
        key=name+str(i)
        vals.append(dict(np.load(C/(key+'.npz'))))
    for kind in (('audit','budget') if save else ()): 
        rows=sum([read(C/(name+str(i)+'_'+kind+'.csv')) for i in range(SOURCES[name][1])],[])
        write(T/(name+'_'+kind+'.csv'),rows)
    return {k:np.concatenate([v[k] for v in vals]) for k in vals[0]}
def candidates(d):
    choices={k:d[k] for k in ['pair','old','D']}
    for v in MODELS:
        choices['joint_'+v]=d['joint_'+v]
        for i,k in enumerate(BASES):choices['switch_'+v+'_'+k]=np.where(d['mask'],d['default'][:,i],d['switch_'+v])
    return choices
def aggregate(name,r,task):
    ids,index=np.unique(r['p'],return_inverse=True);y=r['y'];D=r['D'];p=source(name)['person']
    n=np.array([(p==j).sum() for j in ids]);N=n.sum();assert N==len(p)
    allpred=candidates(r);labels=list(allpred)
    q=np.stack(list(allpred.values()),axis=1)
    w=weights(r['age'],task=task)
    def sums(z):return np.stack([np.bincount(index,weights=w.mean(1)*a) for a in z.T],axis=1)
    miss=sums(q!=D[:,None]);true=sums(q==y[:,None])
    linkm=w.T@(q!=D[:,None])/N;linkt=w.T@(q==y[:,None])/N
    assert np.allclose(linkm.mean(0),miss.sum(0)/N)
    U=np.vstack((np.ones(len(ids)),samples(len(ids))));den=U@n
    M=(U@miss)/den[:,None];A=(U@true)/den[:,None]
    idx=np.arange(len(M))
    z=sums(r['hit'][:,None])[:,0]
    base=dict(source=name,task=task,n=N,people=len(n),opportunities=w.mean(1).sum()/N,records=z.sum()/N,labeled=w.mean(1)@(y>=0)/N)
    info=[];units=[];trials=[]
    for j,k in enumerate(labels):
        info.append(dict(**base,policy=k,miss=M[0,j],correct=A[0,j]))
        for i,person in enumerate(ids):
            units.append(dict(source=name,task=task,policy=k,person=person,n=n[i],z_sum=z[i],miss_sum=miss[i,j],correct_sum=true[i,j]))
        for i in range(10):
            trials.append(dict(source=name,task=task,policy=k,link=i+1,miss=linkm[i,j],correct=linkt[i,j]))
    rows=[]
    def comparison(k,variant,baseids):
        j=labels.index('joint_'+variant);ii=np.array([labels.index(s) for s in baseids])
        b=ii[M[:,ii].argmin(1)];ref=b[0]
        gap=M[idx,b]-M[:,j];truth=A[:,j]-A[idx,b]
        lo,hi=np.quantile(gap[1:],[.025,.975])
        a,c=np.quantile(truth[1:],[.025,.975])
        delta=miss[:,ref]-miss[:,j];labeldelta=true[:,j]-true[:,ref]
        links=samples(10)
        Mlink=links@linkm/10
        ld=Mlink[:,ii].min(1)-Mlink[:,j]
        l,u=np.quantile(ld,[.025,.975])
        omit=((miss.sum(0)-miss)[:,ii].min(1)-(miss.sum(0)-miss)[:,j])/(N-n)
        corr=q[:,j];other=q[:,ref];avg=w.mean(1)/N
        yfix=avg@((corr==y)&(other!=y));ybreak=avg@((corr!=y)&(other==y))
        assert abs(yfix-ybreak-truth[0])<1e-8
        rows.append(dict(**base,control=k,variant=variant,policy=labels[ref],joint_miss=M[0,j],control_miss=M[0,ref],
              gap=gap[0],lo=lo,hi=hi,up=np.sum(delta>1e-8),down=np.sum(delta< -1e-8),worst_omit=min(omit),link_lo=l,link_hi=u,
              joint_correct=A[0,j],control_correct=A[0,ref],true_gap=truth[0],true_lo=a,true_hi=c,true_up=sum(labeldelta>1e-8),
              true_fixed=yfix,true_broken=ybreak))
    for v in MODELS:
        comparison('matched',v,['switch_'+v+'_ridge'])
        comparison('best_switch',v,[k for k in labels if k.startswith('switch_')])
        comparison('fixed',v,['joint_fixed'])
        comparison('dedicated',v,['pair'])
    return rows,info,units,trials
def main(name):
    d=gather(name,save=True)
    results=[aggregate(name,d,t) for t in (1,4)]
    rows,info,units,trials=[sum((a[i] for a in results),[]) for i in range(4)]
    for tag,tab in zip(('summary','policies','people','links'),(rows,info,units,trials)):
        write(T/(name+'_'+tag+'.csv'),tab)
    for r in rows:
        if r['task']==1 and (r['control']=='matched' or r['variant']=='both'):
            print(name,r['variant'],r['control'],r['policy'],*[round(float(r[k]),5) for k in ['joint_miss','control_miss','gap','lo','hi','true_gap','true_lo','true_hi']])
    check=(P88.parent/'rows87/tables'/(name+'_summary.csv'))
    if check.exists():
        for a in read(check):
            q,=[u for u in rows if u['variant']=='fixed' and u['control']=='matched' and u['task']==int(a['task'])]
            assert abs(q['joint_miss']-float(a['joint_miss']))<1e-8
            if a['same_picked']=='ridge':assert abs(q['gap']-float(a['same_gap']))<1e-8
if __name__=='__main__':main(sys.argv[1])
