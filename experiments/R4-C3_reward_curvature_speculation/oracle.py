"""Ineligible clairvoyant replay and a relaxed upper bound kept distinct."""
from engine import *
def oracle():
    out=[]
    for task in tasks:
        data=timing(task)
        D=dl[task][0]
        util=list(utility(task))
        for s in range(5):
            m,info,paths=fit(data,s,task)
            for j,path in enumerate(paths):
                idx=int(data[200*s+j]['instance'])
                t=path.setup+path.tail
                k=0
                while k<m.N and t+path.cost[k*4]<=D:
                    t+=path.cost[k*4]
                    k+=1
                for metric,f,_,_,_,x,_ in util:
                    if f!=idx%4:continue
                    for prior,prob in priors.items():
                        score=sum(prob[a]*max(x[idx,a,:k+1]) for a in range(4)) if t<=D else 0
                        out.append(dict(task=task,session=s,episode=j,metric=metric,prior=prior,
                            depth=k,time_ns=t,clairvoyant=score))
    write('clairvoyant_episodes.csv',out)
    return {metric+'_'+p:np.mean([r['clairvoyant'] for r in out if r['metric']==metric and r['prior']==p])
            for metric,p in sorted(set((r['metric'],r['prior']) for r in out))}
