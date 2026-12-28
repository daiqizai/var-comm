"""Extra crossed seed sensitivity; inference on fixed calibration and policies."""
from data import *
def sensitivity(groups,contrasts):
    delta=[]
    for c in contrasts:
        col=policies.index(c['baseline'])
        g=groups[(c['metric'],c['prior'],0,.85,.5)]
        delta.append([100*(row[1][1]-row[1][col]) for row in g])
    delta=np.array(delta).T
    rng=np.random.default_rng(cfg['seed'])
    record['rng']=cfg['seed']
    boots=[]
    for j in range(100):
        ids=(200*rng.integers(0,5,(100,5,1))+rng.integers(0,200,(100,5,200))).reshape(100,1000)
        b=np.empty((100,len(contrasts)))
        for n in (48,150):
            w=rng.multinomial(n,[1/n]*n,size=100)[np.arange(100)[:,None],ids%n]
            cols=[i for i,c in enumerate(contrasts) if (c['metric'] in ['full','root'])==(n==150)]
            b[:,cols]=(delta[:,cols][ids]*w[:,:,None]).sum(1)/w.sum(1,keepdims=True)
        boots.append(b)
    samples=np.concatenate(boots)
    se=samples.std(0,ddof=1)
    crit=np.quantile(np.max(abs((samples-delta.mean(0))/np.where(se>1e-10,se,1)),1),.95)
    out=[dict(metric=c['metric'],prior=c['prior'],baseline=c['baseline'],pp=c['pp'],
             lower=c['pp']-crit*se[i],upper=c['pp']+crit*se[i],se=se[i]) for i,c in enumerate(contrasts)]
    write('crossed_sensitivity.csv',out)
    return crit
