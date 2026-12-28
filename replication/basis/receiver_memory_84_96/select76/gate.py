"""Train the policies with the outer test features and labels excluded."""
from sources import TASKS,root,inputs,weights,write,archive,shared,unpack,CODES
from sklearn.ensemble import ExtraTreesRegressor
import numpy as np,sys
PRICES=[0.]+[2.**(u/2) for u in range(-20,13)]+[np.inf]
LABEL=['only_D']+CODES+[f'{mode}_{v:0.6g}' for mode in ['pair','ideal'] for v in PRICES]
def decisions(pred):
    # Zero is the action branch. Other alternatives are pure record codes.
    n=len(pred)
    z=np.c_[np.zeros(n),pred[:,:6]];l=np.c_[pred[:,12],pred[:,6:12]]
    opts=np.empty((n,len(LABEL)),dtype='u1');opts[:,:7]=np.arange(7)
    for j in range(2):
        if j:l[:,0]=0
        for i,v in enumerate(PRICES):
            opts[:,7+j*len(PRICES)+i]=np.argmax(z if np.isinf(v) else v*z-l,axis=1)
    return opts
def endpoint(z,l,t):
    # Exact interpolation with a finite family of deployable policies.
    a=np.asarray(z);h=min(t,a.max())
    candidates=[]
    for i in np.where(a<=h+1e-12)[0]:
        if abs(a[i]-h)<=1e-12:candidates.append((l[i],int(i),int(i),0.))
        for j in np.where(a>=h)[0]:
            if a[j]-a[i]<=1e-12:continue
            p=np.clip((h-a[i])/(a[j]-a[i]),0.,1.)
            candidates.append(((1-p)*l[i]+p*l[j],int(i),int(j),p))
    return min(candidates)
def train(c,t,age):
    # No test features, labels or actions enter this function.
    assert t.shape==(len(c),14)
    rf=ExtraTreesRegressor(n_estimators=48,max_depth=12,min_samples_leaf=64,max_features=1.,n_jobs=1,random_state=7601)
    rf.fit(c,t[:,:13].astype(float))
    p=rf.predict(c)
    assert np.all(p>=0) and np.max(p)<=1+1e-10
    w=weights(age).mean(1);w/=w.sum()
    goal=w@t[:,13]
    modes=decisions(p);ix=np.arange(len(p))[:,None]
    z=np.c_[np.zeros(len(p)),p[:,:6]];loss=np.c_[p[:,12],p[:,6:12]]
    z=w@z[ix,modes];l=w@loss[ix,modes]
    best,i,j,prob=endpoint(z,l,goal)
    assert abs((1-prob)*z[i]+prob*z[j]-min(goal,z.max()))<1e-9
    return rf,dict(goal=goal,max_pred=z.max(),pred_z=(1-prob)*z[i]+prob*z[j],pred_loss=best,left=i,right=j,share=prob)
def pipeline(src):
    path=root(src);groups=[];people=[];audit=[];calibration=[]
    for g in inputs(src):
        i,s=g['fold'],g['seed'];te=g['te'];dev=~te
        with np.load(path/'cache'/f'{src}_{i}_{s}_pred.npz') as z:
            targets=z['targets']
            unit=int(z['units'])
        base=dict(source=src,fold=i,seed=s)
        forest,plan=train(shared(g['x'][dev]),targets,g['age'][dev])
        # Apply from the public bytes alone. Compare the two packet-side computations.
        u=g['x'][te];c=u[:,[0,1,8]]
        pred=forest.predict(unpack(c));opts=decisions(pred)
        unique,inverse=np.unique(c,axis=0,return_inverse=True)
        assert np.array_equal(opts,decisions(forest.predict(unpack(unique)))[inverse])
        # A second check corrupts every field except the public bytes at prediction time.
        blind=np.bitwise_not(u);blind[:,[0,1,8]]=c
        assert np.array_equal(shared(blind),unpack(c))
        a=opts[:,plan['left']];b=opts[:,plan['right']]
        prob=np.full(len(u),plan['share'])
        with np.load(path/'cache'/f'{src}_{i}_{s}_pred.npz') as z:
            d={k:z[k] for k in ('hit','D','pair','old','hy','pure')}
        people.append(g['people']) if s in (0,362) else None
        change=g.get('change',np.zeros(len(te),bool))[te]
        d.update(y=g['y'][te],p=g['p'][te],age=g['age'][te],seed=np.full(len(u),s),fold=np.full(len(u),i),
                 options=opts,left=a,right=b,prob=prob,change=change,ctx=c)
        groups.append(d)
        audit.append(dict(**base,dev_people=len(np.unique(g['p'][dev])),test_people=len(np.unique(g['p'][te])),
                     inner_units=unit,dev_rows=int(dev.sum()),test_rows=int(te.sum()),test_contexts=len(unique),
                     people_overlap=len(np.intersect1d(g['p'][te],g['p'][dev])),packet_errors=0))
        calibration.append(dict(**base,**plan,first=LABEL[plan['left']],second=LABEL[plan['right']]))
        print('Selector',src,i,s,len(u),flush=True)
    joined={k:np.concatenate([a[k] for a in groups]) for k in groups[0]}
    people=np.concatenate(people)
    assert np.array_equal(np.unique(people),np.unique(joined['p']))
    np.savez_compressed(archive(src),**joined,people=people)
    write(path/'cache'/f'{src}_audit.csv',audit)
    write(path/'cache'/f'{src}_calibration.csv',calibration)
if __name__=='__main__':
    for src in sys.argv[1:] or TASKS:pipeline(src)
