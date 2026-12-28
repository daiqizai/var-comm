"""Development-only choice of an ordering and matched pure/hybrid packet comparisons."""
import sys,ctypes,csv
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'review78'))
from learn import METHODS
from sources import TASKS,CODES,RAW,root,inputs,weights,LIMIT,rank,fit_cost,apply,model,Book,send,receive,choice,limits,archive,write,samples
from evaluate import grouped,frontier
from gate import LABEL

D=P/'tables';C=P/'cache'
VARIANTS=['original','only_Z','only_X','both','second_only','second_7of8']
def order_for(name,g):
    x=g['x'];te=g['te'];train=x[~te];test=x[te]
    if name in ('bit','flips'):
        key='joint' if name=='bit' else 'temporal'
        a=fit_cost(train,key,True);b=fit_cost(train,key)
        u=apply(test,a,[LIMIT])[0].astype('i8');v=rank(test,b).astype('i8')
    else:
        p=g['p'][~te];key=name
        if name=='record_context':
            key='context'
            if len(np.unique(p))==1:p=g['seq'][~te]
        a=Book(model(train,p,key,False));b=Book(model(train,p,key,True))
        u=a.rank(test);v=b.rank(test)
    return a,b,u,v
def check(d,a,b):
    _,ok,action,pred=choice(d,24)
    x=d['x'];q=d['order'].shape[1];cuts=limits(q,24)
    packet,old,yes,hy=send(d,24,False)
    assert np.array_equal(yes,ok) and np.array_equal(pred,hy)
    if isinstance(a,Book):
        stored,hit,extra,idx=receive(a,b,packet,x[:,:2],old[:,0]&127,cuts)
        assert np.array_equal(extra,x[hit,14:]) and np.array_equal(hit,ok)
        assert np.array_equal(idx,np.where(ok,0,action))
        assert np.array_equal(stored,old)
    else:
        dll=ctypes.CDLL(str(C/'wire.so'));i=ctypes.c_int;p=ctypes.c_void_p
        dll.hybrid.argtypes=[i,p,p,i,p,p,p,p,p,p,p,p]
        out=np.zeros_like(old);saved=np.zeros_like(old);bonus=np.zeros((len(old),2),'u1')
        keep=[np.ascontiguousarray(k,'u1') for k in (a,b,x,action)]
        keep.extend([np.ascontiguousarray(k,'u8') for k in (cuts,d['rank'],d['full'])])
        md,mz,z,opt,cut,one,two=[j.ctypes.data for j in keep]
        assert dll.hybrid(len(old),md,mz,q,cut,z,opt,one,two,out.ctypes.data,saved.ctypes.data,bonus.ctypes.data)==0
        assert np.array_equal(out,packet) and np.array_equal(saved,old) and np.array_equal(bonus[ok],x[ok,14:])
    return int(ok.sum()),int(((~ok)&(action>0)).sum()),int(((~ok)&(action==0)).sum())
def reserve(d):
    n,q=d['order'].shape
    rest=LIMIT//32;slots=[LIMIT//4-rest]
    for j in range(2,q):
        give=rest if j==q-1 else (rest+1)//2
        slots.append(give);rest-=give
    cap=np.asarray(slots,dtype='i8')
    assert cap.sum()==LIMIT//4 and np.all(cap[:-1]>=cap[1:])
    size=1+(d['rank'][:,None]<cap).sum(1)
    priority=np.take_along_axis(d['pref_inv'],d['order'],axis=1)
    selected=np.where(np.arange(q)[None,:]<size[:,None],priority,q+1).argmin(1)
    return np.where(d['full']<3*LIMIT//4,d['preference'][:,0],d['order'][np.arange(n),selected])
def compute(src):
    r=dict(np.load(archive(src)));rows=[];blocks=[];choices=[]
    for g in inputs(src):
        f,s=g['fold'],g['seed'];te=g['te'];x=g['x'][te]
        with np.load(root(src)/'cache'/f'{src}_{f}_{s}_pred.npz') as z:
            w=weights(g['age'][~te]).mean(1);rates=(w@z['targets'][:,:6])/w.sum()
            j=int(rates.argmax());name=CODES[j]
            a,b,rx,rz=order_for(name,g)
            d=dict(x=x,rank=rx,full=rz,order=z['order'],preference=z['pref'])
            d['pref_inv']=np.argsort(d['preference'],axis=1)
            idx=(r['seed']==s)&(r['fold']==f)
            assert np.array_equal(r['pure'][idx,j],rz<LIMIT)
            assert np.array_equal(r['old'][idx],d['order'][:,0])
            counts=check(d,a,b)
            h=[];y=[]
            for k in VARIANTS:
                u=d.copy()
                if k in ('original','only_Z'):u['rank']=z['rx']
                if k in ('original','only_X'):u['full']=z['rz']
                _,hit,opt,act=choice(u,24,k=='second_only')
                if k=='second_7of8':act=reserve(u)
                h.append(hit);y.append(act)
            assert np.array_equal(y[0],r['hy'][idx]) and np.array_equal(h[0],r['hit'][idx])
            blocks.append((np.array(h).T,np.array(y).T));choices.append(np.full(len(x),j,dtype='u1'))
            rows.append(dict(source=src,fold=f,seed=s,choice=name,**dict(zip(CODES,rates)),
                       records=counts[0],actions=counts[1],raw=counts[2],n=len(x),errors=0))
        print(src,f,s,name,flush=True)
    np.savez_compressed(C/(src+'.npz'),hits=np.vstack([v[0] for v in blocks]),acts=np.vstack([v[1] for v in blocks]),code=np.concatenate(choices))
    write(C/(src+'_audit.csv'),rows)
if __name__=='__main__':
    for src in sys.argv[1:] or TASKS:compute(src)
