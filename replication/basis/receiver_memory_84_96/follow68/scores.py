from core import *
from functools import lru_cache
@lru_cache(None)
def samples(n):
    return np.random.default_rng(68113+n).multinomial(n,np.ones(n)/n,10000)
def bins(a,ids):return np.bincount(ids,weights=a,minlength=ids.max()+1)
def ci(a,b):
    w=samples(len(a));return tuple(np.quantile((w@a)/(w@b),[.025,.975]))
def weights_for(r,task,cap,policy):
    ids,index=np.unique(r['p'],return_inverse=True)
    assert np.array_equal(ids,np.unique(r['people']))
    n=np.array([(r['people']==k).sum() for k in ids])
    w=weights(r['age'],task,cap,policy)/len(np.unique(r['seed']))
    return ids,index,n,w
def metric(r,method):
    y=r['y'];obs=y>=0;z=r[method]
    if z.ndim==1:
        return obs&(z if method=='in_pair' else z==y),None
    a=obs&(z.argmax(1)==y)
    b=np.where(obs,-np.log(np.maximum(z[np.arange(len(y)),y],1e-12)),0)
    return a,b
def compare(r,meta,trial,method,base):
    y=r['y'];obs=y>=0;ids,index,n,w=trial
    w0=w.mean(1);v=lambda a:bins(a*w0,index)
    d,loss=metric(r,method);b,lossb=metric(r,base)
    diff=d.astype(float)-b
    wc=v(obs);delta=v(diff)
    den=n.sum()
    q={**meta,'mode':method,'ref':base,'people':len(n),'n':den,'opportunity':w0.sum()/den,'labeled':wc.sum()/den,
       'correct':(w0@d)/den,'base_correct':(w0@b)/den,'gain':delta.sum()/den,'accuracy':(w0@d)/wc.sum(),
       'ref_accuracy':(w0@b)/wc.sum(),'fixed':(w0@(diff>0))/den,'broken':(w0@(diff<0))/den,'people_up':int(sum(delta>1e-8)),'people_down':int(sum(delta< -1e-8)),'hits':'','labeled_hits':'','loss':'','ref_loss':'','loss_diff':'','loss_lo':'','loss_hi':''}
    q['lo'],q['hi']=ci(delta,n)
    q['trial_lo'],q['trial_hi']=ci(w.T@diff,np.full(w.shape[1],den))
    if meta['source']=='EMG':q['exclude34']=delta[ids!=34].sum()/n[ids!=34].sum()
    else:q['exclude34']=''
    if loss is not None and lossb is not None:
        q.update(loss=w0@loss/wc.sum(),ref_loss=w0@lossb/wc.sum(),loss_diff=w0@(loss-lossb)/wc.sum())
        q['loss_lo'],q['loss_hi']=ci(v(loss-lossb),wc)
    for a in ['joint','temporal','no_anchor']:
        if method.startswith(a+'_'):
            q['hits']=w0@r[a+'_ok']/den;q['labeled_hits']=w0@(r[a+'_ok']&obs)/den
    detail=[dict(**meta,mode=method,ref=base,person=i,n=k,labeled=ex/k,correct=dd/k,base_correct=bb/k,gain=(dd-bb)/k)
            for i,k,ex,dd,bb in zip(ids,n,wc,v(d),v(b))]
    bytrial=[dict(**meta,mode=method,ref=base,trial=i+1,gain=x) for i,x in enumerate(w.T@diff/den)]
    return q,detail,bytrial
def panels():
    comparisons=[('joint_z','joint_flag'),('joint_z','old'),('joint_flag','old'),('joint_z','bit'),
         ('temporal_z','temporal_flag'),('temporal_z','old'),('no_anchor_z','no_anchor_flag'),
         ('oracle_feature','old'),('bit','old'),('in_pair','old'),('time','old'),('old_time','old'),
         ('joint_z_time','joint_flag_time'),('full_time','old_time')]
    out=[];people=[];trials=[];classes=[];seedsout=[]
    for src,seeds in SEEDS.items():
        r=dict(np.load(CACHE/(src+'.npz')))
        for task,cache,policy in [(1,4,'dynamic'),(1,4,'passive'),(1,1,'dynamic'),(2,4,'dynamic'),(3,4,'dynamic'),(4,4,'dynamic')]:
            meta=dict(source=src,task=task,cache=cache,policy=policy)
            trial=weights_for(r,task,cache,policy)
            for m,b in comparisons:
                row,ind,units=compare(r,meta,trial,m,b);out.append(row)
                if (task,cache,policy)!=(1,4,'dynamic'):continue
                people+=ind;trials+=units
                if (m,b) in [('joint_z','joint_flag'),('bit','old'),('joint_z','bit'),('oracle_feature','old')]:
                    ids,index,n,w=trial
                    v=metric(r,m)[0];u=metric(r,b)[0];wg=w.mean(1)
                    for y in range(r['old'].shape[1]):
                        sel=r['y']==y
                        if not np.any(sel):continue
                        classes.append(dict(source=src,mode=m,ref=b,label=y+1,ticks=sel.sum()/len(seeds),n_people=len(np.unique(r['p'][sel])),
                            available=wg@(r['joint_ok']&sel)/n.sum(),labeled=wg@sel/n.sum(),correct=wg@(v&sel)/n.sum(),ref_correct=wg@(u&sel)/n.sum(),
                            gain=(wg@(v&sel)-wg@(u&sel))/n.sum()))
                    for s in seeds:
                        z={k:(val if k=='people' else val[r['seed']==s]) for k,val in r.items()}
                        a=compare(z,dict(**meta,seed=s),weights_for(z,task,cache,policy),m,b)[0];seedsout.append(a)
    for name,a in [('summary',out),('people',people),('trials',trials),('classes',classes),('seeds',seedsout)]:write(TABLE/(name+'.csv'),a)
if __name__=='__main__':panels()
