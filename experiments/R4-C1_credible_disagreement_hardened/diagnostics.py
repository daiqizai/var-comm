"""Additional checks on frozen decisions. These never select or revise gates."""
from seal import *
if __name__=='__main__':install('diagnostics_access.json')
from datafit import *
from sequential import *
from analysis import csvfile
from scipy.stats import norm as gaussian
def all_traffic(policy,T):
    models,labels=pickle.load(open(ROOT/'text_models.pkl','rb'))
    rows=json.load(open(DEV))
    (s,y,l),_,timing=textscore(rows,models,labels,T)
    # Label sentinel is never fed into filtering. No classification risk is
    # defined for OOS under the binary intent problem. Keep only CSI metrics.
    d=np.stack([np.zeros(len(y)),s[128],s['remote'],s['v']],1)
    raw=[];times=[]
    for traffic,ids in [('cluster',np.arange(len(y))),('random',np.random.default_rng(SEED).permutation(len(y)))]:
        adjacent=np.mean(l[ids][1:]==l[ids][:-1])
        for n in [3,5]:
            for name in NAMES:
                for L in [1,10,50,200]:
                    for kind in ['full','word']+(['unanimous'] if name=='rep' else []):
                        t0=clock()
                        for offset,order in [(0,ids[:len(ids)//L*L]),(len(ids)//L,ids[len(ids)//L*L:])]:
                            if not len(order):continue
                            length=min(L,len(order))
                            out,cost=simulate(d,policy[128,name,n],order,length,kind)
                            for i,a in enumerate(out):
                                raw.append(dict(traffic=traffic,adjacent=adjacent,n=n,code=name,L=L,kind=kind,block=i+offset,
                                            count=length,call=a[0],mse=a[4],bias=a[5],logloss=a[6]))
                        times.append(dict(traffic=traffic,n=n,code=name,L=L,kind=kind,uses=n*len(ids),
                                          wall_ms_per_packet=(clock()-t0)*1000/(7*len(ids))))
    csvfile('traffic_raw',raw);csvfile('traffic_time',times)
def soft_crosscheck(model):
    # Exact risk on packet 2, marginalizing over the observable history
    # (b,r, V if requested), plus an independent generative simulation.
    n=model['n']; c=model['c']; a=model['a']; f=model['f']; K=len(f)
    m=kernel(model).reshape(7,-1,6)
    first=action(m.mean(0))[1]>c
    histories=np.concatenate([m[:,~first,3],m[:,first,4],m[:,first,5]],1).T/7
    histories=histories[histories.sum(1)>0]
    assert np.max(abs(histories.sum(0)-1/7))<1e-12
    loss=m[:,:,:3].copy();loss[:,:,2]+=c*m[:,:,3]
    exact=(histories@loss.reshape(7,-1)).reshape(len(histories),-1,3).min(2).sum()
    # Independent MC samples category, label, V, and flips. Binary joint
    # follows from P(Y), P(V), P(Y != V).
    y1=a[:,:,0];v1=a[:,:,5];both=(y1+v1-a[:,:,2])/2
    probs=np.stack([a[:,:,3]-y1-v1+both,v1-both,y1-both,both],-1)
    assert probs.min()>-1e-12
    rng=np.random.default_rng(SEED+n);N=100000
    j=rng.integers(7,size=N)
    prior=np.ones((N,7))/7
    for t in (0,1):
        ids=rng.choice(probs.size,N,p=probs.ravel().clip(0))
        b,x,z=np.unravel_index(ids,probs.shape)
        r=f[x]^((rng.random((N,n))<P[j,None])@(1<<np.arange(n)))
        sym=m[:,b*2**n+r].transpose(1,0,2)
        pred,call=receive(sym,prior,c)
        if t==0:
            prior=update(prior,sym,call,z[call]%2,'full',None)
        else:
            risk=(np.where(call,z%2,pred)!=z//2)+c*call
    se=risk.std(ddof=1)/np.sqrt(N)
    assert abs(exact-risk.mean())<5*se
    return dict(n=n,code=model['name'],trials=N,exact=exact,monte_carlo=risk.mean(),se=se)
def extras():
    policy,oc,T=pickle.load(open('calibration.pkl','rb'))
    all_traffic(policy,T)
    csvfile('soft_mc',[soft_crosscheck(policy[128,k,n]) for n in (3,5) for k in NAMES])
    csvfile('awgn_grid',[dict(p=p,snr=gaussian.isf(p)**2/2,sigma=1/gaussian.isf(p),check=gaussian.sf(gaussian.isf(p))) for p in P])
if __name__=='__main__':extras()
