from datafit import *
from sequential import *
import parity,oos,gzip
from records import Writer
CAP=[128,512,2048,'full']
def subset(bundle,k):
    scores,y,_=bundle; ok=y>=0
    return np.stack([y,scores[k],scores['remote'],scores['v']],1)[ok]
def train():
    train,cal,labels,keys=inputs()
    models=fittext(train,labels)
    c,T,_=textscore(cal,models,labels)
    oc=oos.fit(*c[:2])
    policy={}; logs=[];rules={}
    cost=price(subset(c,128))
    for k in CAP:
        d=subset(c,k)
        for n in (3,5):
            for name in NAMES if k==128 else ['rep']:
                print('calibrating',k,n,name,flush=True)
                model,trace=make(d,n,cost,name)
                for row in trace:logs.append([name,n,*row])
                policy[k,name,n]=model
                rules[f'{k}/{name}/{n}']={j:model[j] for j in ['c','peak','star','cal','target','le','xe','f','err']}
    with open('optimization.csv','w') as f:
        w=csv.writer(f); w.writerow(['code','n','restart','iterations','final_cost']+['bin_'+str(j) for j in range(64)])
        for row in logs:w.writerow(row+['']*(69-len(row)))
    for n in [3,5]:
        for analog in [False,True]:policy["awgn",n,analog]=make_awgn(subset(c,128),policy[128,"rep",n],analog)
    dump('calibration',(policy,oc,T))
    write('predev.json',dict(labels=labels,train=len(train),cal=len(cal),oos_count=oc['positive'],oos_c=oc['c'],
        active=oc['active_cells'],thresholds=oc['thresholds'],models=sha('text_models.pkl'),calibration=sha('calibration.pkl'),
        policy=rules,temperatures={str(k):v for k,v in T.items()},split=sha('split.csv'),protocol=sha('protocol.json'),
        manifest=sha(META),train_sha=sha(TRAIN)))
    return models,labels,keys,policy,oc,T
def evaluate_text(w,bundle,policy,oc,timing):
    scores,y,intents=bundle
    for k in CAP:
        d=subset(bundle,k)
        w.put('scores/'+str(k),d)
        for n in (3,5):
            for name in NAMES if k==128 else ['rep']:
                m=policy[k,name,n]
                w.analytic(str(k),d,m,timing[str(k)],timing['remote'],timing['v'])
    for n in (3,5):
        for i,pi in enumerate(oos.PRIORS):
            start=clock();result=oos.evaluate(scores,y,oc,n,pi)
            w.put(f'oos/{n}/{i}',result)
            w.ledger('oos/'+str(i),n,1,n,0,3,result[:,1].mean(),timing['oremote'],timing['o128']+(clock()-start)*1000/len(y),timing['v'],1.)
    d=subset(bundle,128)
    for traffic,order in [('random',np.random.default_rng(SEED).permutation(len(d))),('cluster',np.arange(len(d)))]:
        w.put('order/'+traffic,order[:,None])
        for n in (3,5):
            rep=policy[128,'rep',n]
            for L in (1,10,50,200):
                print('blocks',traffic,n,L,flush=True)
                ids=order[:len(order)//L*L]
                for name in NAMES:
                    m=policy[128,name,n]
                    def run(kind='full',M=0,regime='base',matched=False,model=m,code=name):
                        scenario=f'{traffic}/{n}/{L}/{regime}/{M}/{int(matched)}/{code}/{kind}'
                        sched=schedule(n,L,M,regime)
                        if sched is None:
                            w.impossible.add((n,L,M));return
                        out,cost=simulate(d,model,ids,L,kind,M,regime,rep['target'] if matched else None)
                        w.put('block/'+scenario,out)
                        w.ledger(scenario,n,L,int(sched[0].sum()),sched[1],3 if kind=='aware' else 0,
                                 out[:,0].mean(),cost[0]+timing['remote'],cost[1]+timing['128'],timing['v'],cost[2])
                    for kind in ['aware','full','word','memory']+(['unanimous'] if name=='rep' else []):
                        run(kind)
                        if traffic=='random':run(kind,matched=True)
                    for M in [8,16,32]:
                        for regime in ['pilot','realloc','deduct']:
                            run(M=M,regime=regime)
                            if traffic=='random' and regime!='deduct':run(M=M,regime=regime,matched=True)
                    if name=='rep':
                        for analog in [False,True]:
                            model=policy['awgn',n,analog]
                            for kind in ['aware','full']:run(kind,model=model,code='analog' if analog else 'bpsk')
def evaluate_speech(w,sp,data,mapping,timing):
    w.put('speechscores/'+sp,data)
    for n,m in mapping.items():
        w.analytic(sp,data,m,timing['local']+timing['features'],timing['remote']+timing['features'],timing['v'])
        for kind in ['aware','full','unanimous']:
            scenario=f'speech/{sp}/{n}/{kind}'
            out,cost=simulate(data,m,np.random.default_rng(SEED).permutation(len(data)),50,kind)
            w.put(scenario,out)
            w.ledger(scenario,n,50,50*n,0,3 if kind=='aware' else 0,out[:,0].mean(),cost[0]+timing['remote']+timing['features'],cost[1]+timing['local']+timing['features'],timing['v'],1.)
def dev():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and json.load(open('sanity_check.json'))['status']=='PASS'
    print('archive',flush=True)
    write('theory.json',parity.audit())
    models,labels,keys,policy,oc,T=train()
    print('predev frozen',sha('predev.json'),flush=True)
    rows=development(keys)
    bundle,_,timing=textscore(rows,models,labels,T)
    assert (bundle[1]<0).sum()==100
    l=bundle[2]
    timing['adjacent']=np.mean(l[1:]==l[:-1])
    timing['adjacent_id']=np.mean(l[l!='oos'][1:]==l[l!='oos'][:-1])
    w=Writer()
    w.put('labels',np.stack([np.searchsorted(np.unique(l),l),bundle[1]],1))
    evaluate_text(w,bundle,policy,oc,timing)
    print('audio',flush=True)
    bank=soundbank()
    speech={}
    for sp in SPK:
        print('LOSO',sp,flush=True)
        a,b,t=fold(bank,sp);timing[sp]=t
        speech[sp]={n:make(a,n,price(a))[0] for n in [3,5]}
        w.put('cal_speech/'+sp,a)
        evaluate_speech(w,sp,b,speech[sp],t)
    dump('speech_policy',speech)
    write('timing.json',timing)
    w.close()
    print('raw results complete',flush=True)
