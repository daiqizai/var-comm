from data import *
from collections import Counter
from engine import *
def challenge():
    # Independent causal tests for the live probe, including hold/pause and repair
    from live import dispatch
    checks=0
    for name,(D,arr,svc,tail) in dl.items():
        N=7 if name=='shuffle' else 8
        for b in (2,3,4):
            results=[]
            for T in arr:
                for action in range(4):
                    d=[0]*4
                    result=[]
                    for tick in range(20):
                        t=tick*svc
                        packet=action if t>=T else None
                        ids=dispatch(t,packet,b,d,N,D,svc,tail)
                        if not ids: break
                        result.append((t,ids))
                        for a in ids:d[a]+=1
                    results.append((T,result))
            for T,events in results:
                for t,other in results:
                    assert [e for e in events if e[0]<min(T,t)]==[e for e in other if e[0]<min(T,t)]
                    checks+=1
    return checks
def main():
    old=read('sanity_check')
    hist=read('audit_access')
    assert all(not e['blocked'] and set(e['seeds'])<=set(range(48)) for e in hist)
    assert set(n for e in hist for n in e['seeds'])==set(range(48))
    old['live_counterfactual_pairs']=challenge()
    old['seed_range']=[0,47]
    old['forbidden_accesses']=0
    old['live_depths']={}
    for task in tasks:
        d=timing(task)
        old['live_depths'][task]=dict(Counter(r['depth'] for r in d))
        for r in d:
            assert 0<=int(r['instance'])<(48 if task=='sd' else 150)
            T=dl[task][1][int(r['arrival'])]
            for ids,dispatch_ns,copy_ns,step_ns,elapsed,packet in r['ops']:
                if packet is not None:
                    assert packet==int(r['action']) and ids==[packet] and elapsed>=T
    count=total=0
    with open('bbh_eval_episodes.csv') as f:
        for r in csv.DictReader(f):
            if r['task']!='arith':continue
            for plan in r['plans'].split('|'):
                d=[0]*4
                for mask in plan:
                    ids=[i for i in range(4) if int(mask,16)>>i&1]
                    if len({d[i] for i in ids})>1:count+=1
                    for i in ids:d[i]+=1
                    total+=1
    old['arith_unequal_depth_masks']=[count,total]
    assert count==0
    print(old)
    save('sanity_check',old)
main()
