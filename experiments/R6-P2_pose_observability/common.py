import guard
import ctypes
import json
import subprocess
import numpy as np
from pathlib import Path

BUDGETS = (256, 512, 1024)
RATES = (6, 9, 12)
I = np.eye(6)
UNIFORM, SOURCE, HIST, ORACLE = 'ZeroFB-Uniform','ZeroFB-SourceOpt','ZeroFB-SharedHist','Oracle-FullRx'
V, U, POL, SC, SH, SV = 'FB-Eigenvector-vmin','FB-TransDir-ut','FB-PolicyCodebook','FB-ScalarUncert','FB-Shuffled','FB-Shuffled-vmin'
inv = np.linalg.inv
T = lambda x: x.swapaxes(-1, -2)

def dump(file, data):
    Path('results/'+file+'.json').write_text(json.dumps(data, indent=2, allow_nan=False, default=lambda x:x.item())+'\n')

def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-15)

def rows(p,n,s,sd):
    # Relative lengths must scale in p, translation prior and residual sd.
    return np.concatenate((np.cross(p,n)*.05,n*(.05*s)),axis=-1)/sd

def axes(h):
    cov = inv(h)
    sub = cov[...,3:,:]
    return (np.linalg.eigh(h)[1][...,0], np.linalg.eigh(T(sub)@sub)[1][...,-1],
            np.trace(sub[...,3:],axis1=-2,axis2=-1))

def match(x, book):
    return np.concatenate([np.abs(z@book.T).argmax(1) for z in np.array_split(x,1+len(x)//512)])

def sphere(x,k,rng):
    # Projective Lloyd with antipodal sign alignment.
    c=x[rng.choice(len(x),k,replace=False)]
    for _ in range(7):
        labels=match(x,c)
        z=np.zeros_like(c)
        np.add.at(z,labels,x*np.where((x*c[labels]).sum(1,keepdims=True)<0,-1,1))
        empty=np.linalg.norm(z,axis=1)<1e-12
        z[empty]=x[rng.choice(len(x),empty.sum(),replace=False)]
        c=unit(z)
    return c

def shuffled(scalar,rng,block=12):
    order=np.argsort(scalar)
    perm=order.copy()
    for chunk in np.array_split(order,max(1,len(order)//block)):
        ids=rng.permutation(chunk)
        perm[ids]=np.roll(ids,1)
    return perm

def packets(h_train,h,b,seed):
    rng=np.random.default_rng(seed)
    a=axes(h_train)
    t=axes(h)
    codes={}
    for name,i in [(V,0),(U,1)]:
        c=sphere(a[i],2**b,rng)
        idx=match(t[i],c)
        # Directional posterior model, two conditional variances fit on train.
        cov=inv(h_train)
        hi=np.mean((a[i][:,None,:]@cov@a[i][:,:,None]))
        lo=(np.trace(cov,axis1=1,axis2=2).mean()-hi)/5
        vec=c[idx]
        codes[name]=(idx,lo*I+(hi-lo)*vec[:,:,None]*vec[:,None,:])
    edges=np.quantile(a[2],np.arange(1,2**b)/2**b)
    idx=np.searchsorted(edges,t[2])
    q=np.quantile(a[2],(np.arange(2**b)+.5)/2**b)
    codes[SC]=(idx,I*q[idx,None,None]/3)
    return codes

def greedy(j,cov,num,mode='risk',variance=None):
    # Batched exact rank-one marginal scores. Mask sent candidates.
    ids=np.arange(len(j))
    mask=np.zeros(j.shape[:2])
    out=np.empty((len(j),num),int)
    a=j@cov
    den=1+(a*j).sum(2)
    if variance is not None:
        den+=variance[:,0,None]
    for t in range(num):
        if mode=='D':
            score=den
        else:
            tr=a[:,:,3:]
            score=np.einsum('nmi,nmi->nm',tr,tr)/den
        m=(score+mask).argmax(1)
        out[:,t]=m
        mask[ids,m]=-np.inf
        if t+1<num:
            v=a[ids,m]
            g=(j@v[:,:,None])[...,0]
            fac=g/den[ids,m,None]
            den-=g*fac
            if variance is not None:
                den+=(variance[:,t+1]-variance[:,t])[:,None]
            a-=fac[:,:,None]*v[:,None,:]
    return out

def select(j,ix):
    return j[np.arange(len(j))[:,None],ix]

def compile_search():
    subprocess.run(['gcc','-O3','-funroll-loops','-ffp-contract=off','-fPIC','-shared','risk.c','-o','.cache/risk.so','-lm'],check=True)
    global search
    search=ctypes.CDLL('./.cache/risk.so').search
    search.restype=None
    search.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*4
    rng=np.random.default_rng(19)
    h=rng.normal(size=(15,6,6))
    d=rng.normal(size=(100,2,6,6))
    h=I+T(h)@h
    d=T(d)@d
    truth=np.trace(inv(h[:,None,None]+d)[...,3:,3:],axis1=-1,axis2=-2).mean(2)
    idx,risk=lookup(h,d)
    np.testing.assert_allclose(risk,truth.min(1),rtol=1e-11)
    assert np.array_equal(idx,truth.argmin(1))

def lookup(h,d):
    h,d=[np.ascontiguousarray(x,dtype='d') for x in (h,d)]
    assert h.shape==(len(h),6,6) and d.shape==(len(d),2,6,6)
    idx=np.empty(len(h),np.int32)
    risk=np.empty(len(h))
    search(len(h),len(d),*(x.ctypes.data for x in [h,d,idx,risk]))
    assert np.isfinite(risk).all()
    return idx,risk

def designs(book,refs,counts):
    # Run each policy on two common empirical source draws from training.
    result={n:[] for n in counts}
    for sub in np.array_split(book,1+len(book)//256):
        j=np.broadcast_to(refs,(len(sub),*refs.shape)).reshape(2*len(sub),-1,6)
        x=select(j,greedy(j,inv(sub).repeat(2,axis=0),max(counts)))
        for n in counts:
            result[n].append((T(x[:,:n])@x[:,:n]).reshape(-1,2,6,6))
    return {n:np.concatenate(y) for n,y in result.items()}

def policy_vq(train,test,refs,b,counts,seed):
    """One generalized Lloyd update, exact empirical translation-risk distortion.
    Codewords parametrize greedy policies over normal and lever arm attributes.
    Never evaluate an unknown current source at the encoder.
    """
    rng=np.random.default_rng(seed)
    k=2**b
    init=train[rng.choice(len(train),k,replace=False)]
    ds=designs(init,refs,counts)
    # Independent of test. Subsample encoder training for the largest book.
    fit=train[rng.choice(len(train),min(len(train),4096),replace=False)]
    result={}
    for n in counts:
        d=ds[n]
        lab,old=lookup(fit,d)
        cnt=np.bincount(lab,minlength=k)
        active=np.where(cnt>0)[0]
        means=np.zeros_like(init)
        np.add.at(means,lab,inv(fit))
        prop=inv(means[active]/cnt[active,None,None])
        alt=designs(prop,refs,[n])[n]
        new=d.copy()
        new[active]=alt
        risk=np.trace(inv(fit[:,None]+new[lab])[...,3:,3:],axis1=-1,axis2=-2).mean(1)
        accept=np.bincount(lab,weights=risk-old,minlength=k)[active]<0
        book=init.copy()
        book[active[accept]]=prop[accept]
        d[active[accept]]=alt[accept]
        idx,_=lookup(test,d)
        result[n]=(idx,inv(book[idx]))
    return result
