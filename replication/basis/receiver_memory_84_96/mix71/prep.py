import sys
from pathlib import Path
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'reserve70'))
from book import *
from core import features,predict
CACHE71=R/'cache'
D=R/'tables'
SOURCES=dict(EMG=7,HAPT=12,Breakfast=48,Gesture=18,Locomotion=5)
def stream(src):
    if src in ('EMG','HAPT'):yield from groups(src);return
    for f in range(4):
        a=dict(np.load(R/f'evidence/{src}{f}.npz'))
        for seed in (362,913):
            yield dict(x=a['x'+str(seed)],y=a['y'],te=a['te'],p=a['p'],seq=a['seq'],age=a['age'],fold=f,seed=seed,people=a['people'],q=SOURCES[src])
def run(src):
    bags=[];persons=[];checks=[];truth_classes=SOURCES[src]
    baseline=dict(np.load(CACHE/(src+'.npz'))) if src in ('EMG','HAPT') else None
    last=dict(np.load(CACHE70/(src+'.npz'))) if baseline else None
    supplied=set()
    for g in stream(src):
        te=g['te'];tr=~te;x=g['x'];p=g['p'];y=g['y'];q=g['q'];seed=g['seed'];f=g['fold']
        assert not(set(p[te])&set(p[tr])) and q==truth_classes and np.max(y)<q
        if baseline:
            s=(baseline['seed']==seed)&(baseline['fold']==f)
            assert np.array_equal(baseline['x'][s],x[te])
            old=baseline['old'][s];joint=baseline['oracle_feature'][s]
            rk=last['context'][s];full=last['context_full'][s]
        else:
            a,b=features(x)
            old=predict(a,y,tr&(y>=0),te,q);joint=predict(np.c_[a,b],y,tr&(y>=0),te,q)
            book=Book(model(x[tr],p[tr],'context',False));rk=book.rank(x[te])
            score=Book(model(x[tr],p[tr],'context',True));full=score.rank(x[te])
            wire_check(score,x[te],full)
        if f not in supplied:
            supplied.add(f);persons.append(g['people'])
        r=dict(old=old,joint=joint,rank=rk,full=full,fold=np.full(te.sum(),f),seed=np.full(te.sum(),seed))
        r.update({k:g[k][te] for k in ('p','seq','age','x','y')})
        bags.append(r)
        checks.append(dict(source=src,fold=f,seed=seed,classes=q,dev_people=len(np.unique(p[tr])),test_people=len(np.unique(p[te])),
                     ticks=len(g['people']),hot_pool=te.sum(),labeled=(y[te]>=0).sum(),unseen=int(((y[te]>=0)&~np.isin(y[te],np.unique(y[tr]))).sum()),
                     covered=int((full<LIMIT).sum())))
        print(src,f,seed,flush=True)
    r={k:np.concatenate([b[k] for b in bags]) for k in bags[0]}
    r['people']=np.concatenate(persons)
    assert len(np.unique(r['people']))==dict(EMG=36,HAPT=9,Gesture=4,Locomotion=4,Breakfast=52)[src]
    assert len(r['people'])==dict(EMG=21877,HAPT=32349,Gesture=28800,Locomotion=28800,Breakfast=59268)[src]
    # Only the ordering and decision predictions are needed after fitting.
    order=np.argsort(-r.pop('old'),axis=1,kind='stable')
    pref=np.argsort(-r.pop('joint'),axis=1,kind='stable')
    r.update(order=order.astype('u1'),preference=pref.astype('u1'))
    np.savez_compressed(CACHE71/(src+'.npz'),**r)
    return checks
if __name__=='__main__':
    CACHE71.mkdir(exist_ok=True)
    write(D/'alignment.csv',sum((run(s) for s in SOURCES),[]))
