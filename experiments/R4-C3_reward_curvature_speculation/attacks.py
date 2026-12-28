"""Fixed +4 ms setup attack, distinct from changing D. Use frozen estimates."""
from engine import *
def overhead():
    cal=read('calibration')['sd']
    lib=build()
    data=timing('sd')
    accum={}
    with open('overhead_4ms_episodes.csv','w') as file:
        writer=csv.writer(file)
        writer.writerow(['session','episode','metric','prior','blind','aware','purchase'])
        for s in range(5):
            m,fitinfo,paths=fit(data,s,'sd')
            m.overhead=cal['service'][s]['cpu_ns']
            m.setup+=4e6
            for t in m.sample:t.setup+=4e6
            for t in paths:t.setup+=4e6
            D=dl['sd'][0]
            rng=np.random.default_rng(cfg['seed']+s)
            draws=rng.random((200,3))
            for metric,fold,labels,info,means,truth,tau in utility('sd'):
                if metric not in ('sla','exact'):continue
                for prior,probs in priors.items():
                    assign(m,probs,info,means)
                    opt=(F*6)()
                    purchase=lib.optimize(m,D,.5,.85,opt)
                    for j,path in enumerate(paths):
                        i=int(data[s*200+j]['instance'])
                        if i%4!=fold:continue
                        r,e,h=draws[j]
                        ti=2*int(r>=.5)+int(h<.5)
                        signal=int((r<.5)==(e<.85))
                        scores=[]
                        for policy in (0,1):
                            z=(F*100)()
                            rule=int(opt[0 if not (policy and purchase) else 2-signal])
                            lib.replay(m,path,D,.5,.85,ti,signal,purchase,rule,policy,z)
                            scores.append(sum(probs[a]*truth[i,a,int(z[a])] for a in range(4) if not z[4+a]))
                        accum.setdefault(metric+'_'+prior,[]).append(100*(scores[1]-scores[0]))
                        writer.writerow([s,j,metric,prior,*scores,purchase])
    return {k:np.mean(v) for k,v in accum.items()}
