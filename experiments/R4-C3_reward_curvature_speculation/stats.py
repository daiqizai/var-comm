from data import *
from collections import defaultdict
from statistics import NormalDist
def load_rows():
    groups=defaultdict(list)
    for file in ('sd15_eval_episodes.csv','bbh_eval_episodes.csv'):
        with open(file) as f:
            for r in csv.DictReader(f):
                key=(r['metric'],r['prior'],int(r['slack']),float(r['q']),float(r['early']))
                i=int(r['session'])*200+int(r['episode'])
                x=[float(r[k]) if r[k] else 0 for k in ('blind','aware','rolling','mixed','stop','oracle')]
                groups[key].append((i,x,int(r['purchase']),int(r['arrival'])<2,int(r['forecast_early'])))
    for key,group in groups.items():
        group.sort()
        assert [x[0] for x in group]==list(range(1000))
    assert len(groups)==2*(13+4*22)
    return groups
def forecast_metrics(real,pred,prob):
    real=np.array(real,dtype=bool)
    pred=np.array(pred,dtype=bool)
    prob=np.array(prob)
    cm=np.array([[np.sum((real==i)&(pred==j)) for j in [1,0]] for i in [1,0]])
    joint=cm/cm.sum()
    mi=(joint*np.log2(joint/np.outer(joint.sum(1),joint.sum(0)))).sum()
    ece=sum(abs(np.sum((real-prob)[pred==j])) for j in [1,0])/len(prob)
    return dict(EE=int(cm[0,0]),EL=int(cm[0,1]),LE=int(cm[1,0]),LL=int(cm[1,1]),
                accuracy=(real==pred).mean(),ece=ece,bits=mi)
def distribution(g):
    x=np.array([r[1] for r in g])
    return x,100*(x[:,1]-x[:,0])
def summarize(groups):
    metrics=[];slacks=[];stress=[];contrasts=[];delta=[]
    for key,g in sorted(groups.items()):
        metric,prior,slack,q,p=key
        x,d=distribution(g)
        base=dict(metric=metric,prior=prior,slack=slack,q=q,early=p,blind=x[:,0].mean(),aware=x[:,1].mean(),
                  gain_pp=d.mean(),purchase=np.mean([r[2] for r in g]))
        nominal=(slack,q,p)==(0,.85,.5)
        if nominal:
            metrics.append(dict(**base,rolling=x[:,2].mean(),mixed=x[:,3].mean(),stop=x[:,4].mean(),oracle=x[:,5].mean()))
        if metric in primary:
            if q==.85 and p==.5:slacks.append(base)
            if slack==0:
                real,pred=np.array([(r[3],r[4]) for r in g]).T
                likelihood=np.where(pred,q,1-q)
                post=p*likelihood/(p*likelihood+(1-p)*(1-likelihood))
                stress.append(dict(**base,**forecast_metrics(real,pred,post)))
        if nominal and metric in ['g1','sla','full','root']:
            for col in ([0] if metric=='g1' else [0,2,3,4]):
                y=(x[:,1]-x[:,col])*100
                delta.append(y)
                contrasts.append(dict(metric=metric,prior=prior,baseline=policies[col],pp=y.mean(),
                                      threshold=.5 if metric=='g1' else 5 if col==0 else 3))
    # Session resampling with replacement. Independently resample the 200
    # paired trace indices in each selected session, shared across policies.
    rng=np.random.default_rng(cfg['seed'])
    record['rng']=cfg['seed']
    v=np.array(delta).T
    boots=[]
    for _ in range(cfg['bootstrap']//100):
        sessions=rng.integers(0,5,size=(100,5,1))
        ids=sessions*200+rng.integers(0,200,size=(100,5,200))
        boots.append(v[ids.reshape(100,1000)].mean(1))
    samples=np.concatenate(boots)
    err=samples-v.mean(0)
    se=samples.std(0,ddof=1)
    t=err/np.where(se>1e-10,se,1)
    # simultaneous two-sided band also covers the requested one-sided bounds
    critical=np.quantile(np.max(np.abs(t),axis=1),.95)
    norm=NormalDist()
    for j,r in enumerate(contrasts):
        half=critical*se[j]
        r.update(lower=r['pp']-half,upper=r['pp']+half,se=se[j])
        low=r['metric']=='g1'
        # Conservative planning under short-session uncertainty; a zero
        # variance dev contrast does not identify power against alternatives.
        if se[j]<1e-10:
            r.update(power=None,sessions80=None)
        else:
            margin=.5 if low else 3
            alt=r['threshold']+margin
            z=(margin/se[j]-critical if low else min(margin/se[j],alt/se[j]-critical))
            n=5*((critical+norm.inv_cdf(.8))*se[j]/(.5 if low else alt))**2
            if not low:n=max(n,5*(norm.inv_cdf(.8)*se[j]/margin)**2)
            r.update(power=norm.cdf(z),sessions80=max(5,math.ceil(n)))
    write('deadline_sweep.csv',slacks)
    write('forecast_degradation.csv',stress)
    write('contrasts.csv',contrasts)
    write('utilities.csv',metrics)
    return metrics,slacks,stress,contrasts,critical
