from pathlib import Path
import csv,ctypes,itertools,sys,math
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
R=Path(__file__).resolve().parent
SRC=R/'evidence'
TABLE=R/'tables'
CACHE=R/'cache'
LIMIT=1<<48
SEEDS=dict(EMG=(0,),HAPT=(362,913))
def read(file):
    with file.open() as f:return list(csv.DictReader(f))
def write(file,rows):
    file.parent.mkdir(exist_ok=True,parents=True)
    with file.open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader()
        for row in rows:wr.writerow({k:round(float(v),11) if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
def coeff(task=1,cache=4,method='dynamic'):
    filt=[r for r in read(SRC/'coeff.csv') if (r['source'],int(r['task']),int(r['cache']),r['method'])==('shared',task,cache,method)]
    assert len(filt)==60
    c=np.zeros((10,6))
    for r in filt:c[int(r['unit'])-1,int(r['depth'])-1]=float(r['possible'])
    return c
def weights(age,task=1,cache=4,method='dynamic'):
    w=(age[:,None]>=30*np.arange(1,7))@coeff(task,cache,method).T
    assert (w>=-1e-8).all()
    return w
def encode_emg(a,train):
    assert a.shape==(len(train),8)
    # Mid-rank percentiles for measurement ties. No labels enter the byte map.
    words=[]
    for v in a.T:
        b=np.sort(v[train]);m=b.searchsorted(v,'left')+b.searchsorted(v,'right')
        q=np.minimum(m*128//len(b),255)
        g=q>>6;g=g^(g>>1)
        words.append((g<<6)|(q&63))
    q=np.array(words,dtype='u1').T.copy()
    planes=np.unpackbits(q,axis=1).reshape(-1,8,8).transpose(0,2,1)
    return np.packbits(planes,axis=2).squeeze(-1)
def ages(v):
    j=np.r_[0,np.flatnonzero(v[1:]!=v[:-1])+1,len(v)]
    assert len(j)-1==len(np.unique(v))
    return np.arange(len(v))-np.repeat(j[:-1],np.diff(j))
def groups(src):
    d=dict(np.load(SRC/(src.lower()+'.npz')))
    p=d['person'];v=d['record'];age=ages(v)
    ix=np.flatnonzero(age>=30);labels=d['label'][ix-5]
    for fold in range(3 if src=='EMG' else 1):
        test=p%3==fold if src=='EMG' else d['split']==2
        assert len(set(p[test])&set(p[~test]))==0
        assert np.all(v[ix-30]==v[ix])
        for seed in SEEDS[src]:
            a=encode_emg(d['rms'],~test) if src=='EMG' else d['bytes'+str(seed)]
            x=np.ascontiguousarray(np.c_[a[ix-30,:2],a[ix-20,:2],a[ix-10,:2],a[ix],a[ix-5,:2]])
            assert x.shape==(len(ix),16)
            yield dict(x=x,y=labels,te=test[ix],p=p[ix],age=age[ix],seq=v[ix],tick=ix,fold=fold,seed=seed,people=p[test],allv=v[test],q=7 if src=='EMG' else 12)
def fit_cost(x,method='joint',old=False):
    u=np.unpackbits(x,axis=1)
    o=u[:,:16];a=u[:,16:32];b=u[:,32:48];p=u[:,48:64];z=u[:,112:128]
    y=a*4+b*2+p if old else a*8+b*4+p*2+z
    k=8 if old else 16
    if method=='temporal':
        tmp=np.zeros((16,2,k),'u1')
        for i in range(2):
            for j in range(k):
                v=([j>>2,(j>>1)&1,j&1] if old else [j>>3,(j>>2)&1,j&1,(j>>1)&1])
                tmp[:,i,j]=np.abs(np.diff([i]+v)).sum()
        return tmp
    if method=='no_anchor':o=o*0
    d=np.array([np.bincount(i,minlength=k*2) for i in (k*o+y).T]).reshape(16,2,k)+1
    if method=='no_anchor':d[:,1]=d[:,0]
    costs=np.rint(-4*np.log2(d/d.sum(-1,keepdims=True))).astype(int)
    costs-=costs.min(-1,keepdims=True);assert costs.max()<=64
    return costs.astype('u1')
def rank(x,model):
    dll=ctypes.CDLL(str(CACHE/'refine.so'))
    p=ctypes.c_void_p
    dll.many.argtypes=[ctypes.c_int,p,p,p,ctypes.c_bool]
    a=np.ascontiguousarray(x,dtype='u1');m=np.ascontiguousarray(model,dtype='u1')
    out=np.empty(len(a),'u8')
    assert dll.many(len(a),m.ctypes.data,a.ctypes.data,out.ctypes.data,True)==0
    return out
def features(x):
    b=np.unpackbits(x,axis=1).astype('f8')
    v=b[:,:64].reshape(-1,4,2,8);z=b[:,112:].reshape(-1,2,8)
    old=np.column_stack([b[:,:72]]+[(v[:,i]!=v[:,j]).sum(2) for i,j in itertools.combinations(range(4),2)])
    extra=np.column_stack([z.reshape(-1,16)]+[(v[:,i]!=z).sum(2) for i in range(4)])
    return old,extra
def predict(a,y,tr,te,q):
    norm=StandardScaler().fit(a[tr])
    lr=LogisticRegression(solver='lbfgs',C=.01,max_iter=2000,tol=1e-6,random_state=68001)
    lr.fit(norm.transform(a[tr]),y[tr]);assert lr.n_iter_.max()<2000
    m=np.full((te.sum(),q),1e-12)
    m[:,lr.classes_]=lr.predict_proba(norm.transform(a[te]))
    m/=m.sum(1,keepdims=True)
    return m
def assemble(src):
    bags=[];audit=[]
    for g in groups(src):
        x=g['x'];te=g['te'];label=g['y'];valid=label>=0;train=(~te)&valid
        old,extra=features(x)
        fit=lambda v:predict(v,label,train,te,g['q'])
        base=fit(old);joint=fit(np.c_[old,extra])
        t=g['age']/5
        time=np.exp(-0.5*((t[:,None]-np.arange(0,100,2))/2)**2)
        r=dict(old=base,oracle_feature=joint,time=fit(time),old_time=fit(np.c_[old,time]),full_time=fit(np.c_[old,time,extra]))
        assert not (set(g['p'][train])&set(g['p'][te]))
        for mode in ('joint','temporal','no_anchor'):
            model=fit_cost(x[~te],mode)
            ranks=rank(x,model);hit=ranks<LIMIT
            flag=fit(np.c_[old,hit]);new=fit(np.c_[old,hit,extra*hit[:,None]])
            new[~hit[te]]=flag[~hit[te]]
            r[mode+'_flag']=flag;r[mode+'_z']=new;r[mode+'_ok']=hit[te]
            if mode=='joint':
                r['joint_flag_time']=fit(np.c_[old,hit,time])
                v=fit(np.c_[old,hit,time,extra*hit[:,None]])
                v[~hit[te]]=r['joint_flag_time'][~hit[te]]
                r['joint_z_time']=v
            audit.append(dict(source=src,fold=g['fold'],seed=g['seed'],codec=mode,
                        train_people=len(set(g['p'][train])),test_people=len(set(g['p'][te])),
                        all_ticks=len(g['people']),valid_age=int(te.sum()),labeled=int(valid[te].sum()),
                        hits=int(hit[te].sum()),labeled_hits=int((hit[te]&valid[te]).sum()),
                        classes_fit=len(set(label[train])),classes_test=len(set(label[te&valid])),messages=len(x),errors=0))
        order=np.argsort(-base,axis=1,kind='stable')[:,:2]
        chosen=order[np.arange(len(base)),np.take_along_axis(joint,order,axis=1).argmax(1)]
        r['bit']=chosen;r['in_pair']=(order==label[te,None]).any(1)
        r.update({k:g[k][te] for k in ('p','seq','age','tick','y','x')})
        r.update(seed=np.full(te.sum(),g['seed']),fold=np.full(te.sum(),g['fold']))
        bags.append(r)
        print('Computed',src,g['fold'],g['seed'],flush=True)
    out={k:np.concatenate([r[k] for r in bags]) for k in bags[0]}
    d=dict(np.load(SRC/(src.lower()+'.npz')))
    ok=np.ones(len(d['person']),bool) if src=='EMG' else d['split']==2
    out['people']=d['person'][ok]
    assert len(set(out['people']))==(36 if src=='EMG' else 9)
    for s in SEEDS[src]:
        assert np.array_equal(np.sort(out['tick'][out['seed']==s]),np.flatnonzero(ok&(ages(d['record'])>=30)))
    np.savez_compressed(CACHE/(src+'.npz'),**out)
    return audit
if __name__=='__main__':
    CACHE.mkdir(exist_ok=True)
    write(TABLE/'folds.csv',sum((assemble(s) for s in SEEDS),[]))
