from engine import *
def grid(metric):
    yield 0,.85,.5
    if metric in primary:
        for slack in cfg['slack']:
            if slack:yield slack,.85,.5
        for q in cfg['q']:
            for p in cfg['early']:
                if (q,p)!=(.85,.5):yield 0,q,p
def analyze():
    start=time.monotonic()
    lib=build()
    checks=parity()
    checks['counterfactual_decisions']=0
    stats={}
    calibration={}
    record['rng']=cfg['seed']
    for task in tasks:
        data=timing(task)
        stats[task]=describe(data)
        util=list(utility(task))
        calibration[task]=dict(folds=[dict(metric=k,fold=f,labels=l,info=i,curve=y,tau=t)
                                      for k,f,l,i,y,_,t in util],service=[])
        sd=task=='sd'
        dest='sd15_eval_episodes.csv' if sd else 'bbh_eval_episodes.csv'
        print(task,stats[task],flush=True)
        f=open(dest,'a' if task=='arith' else 'w')
        w=csv.writer(f)
        if task!='arith':
            w.writerow(['task','metric','prior','slack','q','early','session','episode','instance','fold','arrival','forecast_early','purchase',
                        'blind','aware','rolling','mixed','stop','oracle','endpoints','miss_masks','plans','completion_ns'])
        for session in range(5):
            m,fitinfo,paths=fit(data,session,task)
            calibration[task]['service'].append(fitinfo)
            assign(m,[.25]*4,util[0][3],util[0][4])
            D0=dl[task][0]
            # Fixed CPU dispatch charge measured on training inputs only.
            m.overhead=read('pre_depth_check/calibration')[task]['service'][session]['cpu_ns']
            fitinfo['cpu_ns']=m.overhead
            fitinfo['selection']={}
            checks['counterfactual_decisions']+=causal(lib,m,paths[0],D0)
            rng=np.random.default_rng(cfg['seed']+session)
            draws=rng.random((200,3))
            for metric,fold,labels,info,means,truth,tau in util:
                for prior,probs in priors.items():
                    assign(m,probs,info,means)
                    for slack,q,p in grid(metric):
                        D=D0*(1+slack/100)
                        opt=(F*6)()
                        purchase=lib.optimize(m,D,p,q,opt)
                        blind,early,late=map(int,opt[:3])
                        fitinfo['selection'][str((metric,fold,prior,slack,q,p))]=list(opt)
                        nominal=(slack==0 and p==.5 and q==.85)
                        for j,path in enumerate(paths):
                            idx=int(data[session*200+j]['instance'])
                            if idx%4!=fold:continue
                            r,e,h=draws[j]
                            ti=2*int(r>=p)+int(h<.5)
                            signal=int((r<p)==(e<q))
                            scores=[]; ends=[]; misses=[]; plans=[]; finish=[]
                            for policy in range(5 if nominal else 2):
                                z=(F*100)()
                                rule=blind if policy==0 or (policy==1 and not purchase) else (
                                    (early if signal else late) if policy==1 else policy)
                                lib.replay(m,path,D,p,q,ti,signal,purchase,rule,int(policy==1),z)
                                ids=[int(z[a]) for a in range(4)]
                                scores.append(sum(probs[a]*truth[idx,a,ids[a]] for a in range(4) if not z[4+a]))
                                ends.append('.'.join(map(str,ids)))
                                misses.append(sum(int(z[a+4])<<a for a in range(4)))
                                plans.append(''.join(format(int(z[i+16]),'x') for i in range(int(z[56]))))
                                finish.append('.'.join(str(round(z[i+8])) for i in range(4)))
                            if not purchase: assert scores[0]==scores[1]
                            if nominal:
                                # Relaxed clairvoyance bound: free packet, best depth and
                                # best legal endpoint, no overhead or deadline constraints.
                                scores.append(sum(probs[a]*truth[idx,a].max() for a in range(4)))
                            else:scores+=['']*4
                            w.writerow([task,metric,prior,slack,q,p,session,j,idx,fold,ti,signal,purchase,
                                        *scores,'|'.join(ends),'.'.join(map(str,misses)),'|'.join(plans),'|'.join(finish)])
            print(task,session,m.overhead,time.monotonic()-start,flush=True)
        f.close()
    save('calibration',calibration)
    save('sanity_check',checks)
    save('timing_summary',stats)
    save('analysis_runtime',dict(seconds=time.monotonic()-start))
if __name__=='__main__': analyze()
