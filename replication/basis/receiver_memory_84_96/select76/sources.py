"""All loading and pointwise scoring. Outer train-only encoders and classifiers."""
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
sys.path.insert(0,str(BASE/'mix71'))
from prep import stream
from mixed import choice,limits,send,receive
from core import LIMIT,fit_cost,rank,predict,features,ages,encode_emg,weights,write
from book import Book,model,wire_check
from relay import apply
from scores import samples
TASKS=['MHEALTH','EMG','HAPT','Breakfast','Gesture','Locomotion']
RAW=('EMG','MHEALTH','HARTH')
CODES=['bit','flips','marginal','xor','context','record_context']
def root(src):return BASE/'harth77' if src=='HARTH' else ROOT
def archive(src):return root(src)/'cache'/(src+'.npz')
def inputs(src):
    if src in TASKS[1:]:
        yield from stream(src)
        return
    fresh=src=='HARTH'
    path=BASE/('harth77' if fresh else 'external73')/'evidence/motion.npz'
    d=dict(np.load(path));p=d['person'];s=d.get('seq',p);age=ages(s);ix=np.flatnonzero(age>=30)
    assert np.all(s[ix]==s[ix-30])
    for f in range(1 if fresh else 5):
        test=d['test'] if fresh else p%5==f
        assert not np.intersect1d(p[test],p[~test]).size
        a=encode_emg(d['features'],~test)
        x=np.ascontiguousarray(np.c_[a[ix-30,:2],a[ix-20,:2],a[ix-10,:2],a[ix],a[ix-5,:2]])
        yield dict(x=x,y=d['label'][ix-5],te=test[ix],p=p[ix],age=age[ix],seq=s[ix],fold=f,seed=0,
                   people=p[test],q=12,change=(d['label'][ix-30]!=d['label'][ix])&(d['label'][ix]>=0)&(d['label'][ix-30]>=0))
def fit_fold(src,g,itr,iva,wire=False):
    # Feature and cost fitting never needs the held-out labels.
    x=g['x'];u=x[iva];tr=itr&(g['y']>=0);q=g['q']
    assert (itr^iva).any() and not (itr&iva).any() and len(np.unique(g['y'][tr]))>=2
    subset=itr|iva
    a,b=features(x[subset]);train=tr[subset];ev=iva[subset]
    labels=np.where(train,g['y'][subset],-1)
    old=predict(a,labels,train,ev,q)
    full=predict(np.c_[a,b],labels,train,ev,q)
    order=np.argsort(-old,axis=1,kind='stable').astype('u1')
    pref=np.argsort(-full,axis=1,kind='stable').astype('u1')
    t=x[itr];ids=g['p'][itr];seq=g['seq'][itr]
    bit=rank(u,fit_cost(t)).astype('i8')
    flips=rank(u,fit_cost(t,'temporal')).astype('i8')
    books={m:Book(model(t,ids,m,True)) for m in ['marginal','xor','context']}
    books['record_context']=books['context'] if len(np.unique(ids))>1 else Book(model(t,seq,'context',True))
    scores={}
    for method,book in books.items():
        rr=book.rank(u) if method!='record_context' or book is not books['context'] else scores['context']
        if wire:wire_check(book,u,rr)
        scores[method]=rr
    z=np.column_stack([bit,flips]+[scores[j] for j in CODES[2:]])
    if src in RAW:
        oldbook=Book(model(t,ids,'context',False))
        rk=oldbook.rank(u);active=scores['context']
    else:
        rk=apply(u,fit_cost(t,old=True),[LIMIT])[0].astype('i8')
        active=bit
    d=dict(order=order,preference=pref,rank=rk,full=active,x=u)
    _,hit,act,hy=choice(d,24)
    pair=choice(d,0,True)[3]
    if wire and src in RAW:
        wire8,legacy,yes,dec=send(d,24,False)
        frame,got,extra,opt=receive(oldbook,books['context'],wire8,u[:,:2],legacy[:,0]&127,limits(q,24))
        assert np.array_equal(legacy,frame) and np.array_equal(yes,got) and np.array_equal(yes,hit)
        assert np.array_equal(extra,u[hit,14:]) and np.array_equal(np.where(got,pref[:,0],order[np.arange(len(u)),opt]),hy)
        assert np.array_equal(wire8[:,7],u[:,8])
    if wire and src in TASKS:
        path=BASE/('external73' if src=='MHEALTH' else 'mix71')/'cache'
        if (path/(src+'.npz')).exists():
            family=path/'family' if src=='MHEALTH' else BASE/'strong72/cache'
            with np.load(path/(src+'.npz')) as ref,np.load(family/(src+'.npz')) as fam:
                m=(ref['fold']==g['fold'])&(ref['seed']==g['seed'])
                for key in ['order','preference','x']:assert np.array_equal(d[key],ref[key][m]),key
                for j,k in enumerate(CODES):assert np.array_equal(z[:,j],fam[k][m]),k
                for key,k in [('rank','old'),('full','active')]:assert np.array_equal(d[key],fam[k][m]),k
    return dict(hit=hit,hy=hy,pair=pair,D=pref[:,0],old=order[:,0],pure=z<LIMIT,order=order,pref=pref,
                rx=rk,rz=active,oldprob=old,jointprob=full)
def inner(src,g):
    dev=~g['te'];p=g['p'];s=g['seq']
    group=p if len(np.unique(p[dev]))>1 else s
    ids=np.unique(group[dev]);assert len(ids)>=2
    role=np.isin(group,ids[1::2])
    y=np.zeros((len(dev),14),bool)
    for fold in [0,1]:
        a=dev&(role!=fold);b=dev&(role==fold)
        assert not np.intersect1d(group[a],group[b]).size
        d=fit_fold(src,g,a,b)
        h=d['pure'];err=(~h)&(d['D']!=d['old'])[:,None]
        y[b]=np.c_[h,err,d['pair']!=d['D'],d['hit']]
    return y[dev],len(ids)
def shared(x):
    c=x[:,[0,1,8]].copy()
    return unpack(c)
def unpack(c):
    b=np.unpackbits(c,axis=1);u=b.reshape(len(c),3,8)
    h=np.column_stack([(u[:,j]!=u[:,k]).sum(1) for j,k in [(0,1),(0,2),(1,2)]])
    return np.column_stack([b,c,h]).astype('float32')
def trainset(src):
    folder=root(src)/'cache'
    folder.mkdir(exist_ok=True)
    for g in inputs(src):
        assert not np.intersect1d(g['p'][g['te']],g['p'][~g['te']]).size
        i,s=g['fold'],g['seed'];f=folder/f'{src}_{i}_{s}_pred.npz'
        y,k=inner(src,g)
        dev=~g['te'];te=~dev
        d=fit_fold(src,g,dev,te,True)
        np.savez_compressed(f,**d,targets=y,units=k)
        print('Readers and inner validation',src,i,s,len(y),len(d['D']),flush=True)
if __name__=='__main__':
    for src in sys.argv[1:] or TASKS:trainset(src)
