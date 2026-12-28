"""Packet simulation. All history is updated after the current action."""
from codec import *
from scipy.special import ndtri
def schedule(n,L,M,regime):
    extra=M//L+(np.arange(L)<M%L).astype(int)
    if regime=='deduct':size=n-extra
    elif regime=='realloc':size=n+extra
    else:size=np.full(L,n)
    pilots=M if regime in ['pilot','deduct'] else 0
    if size.min()<0:return None
    assert size.sum()+pilots==n*L+(M if regime in ['pilot','realloc'] else 0)
    return size,pilots

def receive(likelihood,prior,price,remaining=None,left=None):
    # likelihood [block,state,6] indexed by current local margin & received symbol
    mix=(prior[:,:,None]*likelihood).sum(1)
    pred,gain=action(mix)
    call=gain>price
    if remaining is not None:call=(call & (remaining>0))|(remaining==left)
    return pred,call
def update(prior,likelihood,call,observed,kind,zlike):
    assert len(observed)==call.sum()
    if kind=='unanimous': evidence=zlike
    elif kind=='word': evidence=likelihood
    else:
        evidence=likelihood[:,:,3].copy()
        ind=np.flatnonzero(call)
        evidence[ind]=likelihood[ind,:,4+observed]
    prior=prior*evidence
    assert np.all(prior.sum(1)>0)
    return prior/prior.sum(1,keepdims=True)
def wavebook(n,amplitude):
    # Orthogonal complement carries confidence magnitude with fixed norm.
    e=np.ones(n)/np.sqrt(n)
    z=np.arange(n)-(n-1)/2;z=z/np.linalg.norm(z)
    return np.sqrt(n)*(amplitude[:,None]*e+np.sqrt(np.maximum(0,1-amplitude**2))[:,None]*z)
def make_awgn(d,m,analog):
    model=m.copy()
    model['analog']=analog
    if analog:
        idx=bins(d[:,2],m['xe'])
        a=np.tanh(d[:,2]/2)
        vals=np.array([a[idx==k].mean() if np.any(idx==k) else 0 for k in range(len(m['f']))])
    else: vals=np.where(m['f']>0,1.,-1.)
    model['waves']=wavebook(m['n'],vals)
    return model
def awgn_likelihood(rx,local,m):
    sigma=1/ndtri(1-P)
    # Unique signs for repetition. Quadrature at calibration conditional means for analog.
    waves=m['waves']; a=m['a']
    if not m['analog']:
        waves=waves[[0,-1]]
        a=a.reshape(len(a),2,-1,6).sum(2)
    d2=np.sum((rx[:,None,:]-waves[None])**2,2)
    log=-.5*d2[:,None,:]/sigma[None,:,None]**2-rx.shape[1]*np.log(sigma[None,:,None])
    return np.exp(log-log.max((1,2),keepdims=True))@a[local]
def simulate(d,m,order,L,kind='full',M=0,regime='base',quota=None):
    n=m['n']; size,pilots=schedule(n,L,M,regime)
    assert len(order)%L==0 and len(order)<=len(d)
    B=len(order)//L; S=B*7
    # All states integrated with paired channel randomness across receivers.
    ids=np.tile(order.reshape(B,L),(7,1))
    state=np.repeat(np.arange(7),B)
    p=P[state]
    rng=np.random.default_rng(SEED+L+n*1000)
    start=clock()
    y,loc,x,v=parts(d,m['le'],m['xe'])
    aw='waves' in m
    if aw:
        tx=wavebook(n,np.tanh(d[:,2]/2) if m['analog'] else np.where(d[:,2]>=0,1.,-1.))
        assert abs((tx*tx).sum(1)-n).max()<1e-12
        peak=float(np.max(tx**2))
    else:
        tx=m['f'][x]
        peak=1.
    enc=(clock()-start)*1000/len(d)
    if aw:
        rx=tx[ids]+rng.normal(size=(S,L,n))/ndtri(1-p)[:,None,None]
    else:
        # independent common bit-flip streams for paired base and reallocated links
        noise=rng.random((S,L,n))<p[:,None,None]
        raw=tx[ids]^(noise@(1<<np.arange(n)))
        extra=np.maximum(size-n,0)
        errors=rng.binomial(extra,p[:,None])
        count=np.where(d[ids,2]>=0,extra-errors,errors)
        rx=(raw%(1<<np.minimum(n,size)))*(extra+1)+count
    flips=np.random.default_rng(SEED+M+L).binomial(pilots,p)
    start=clock()
    prior=np.full((S,7),1/7)
    if pilots:
        prior*=P**flips[:,None]*(1-P)**(pilots-flips[:,None])
        prior/=prior.sum(1,keepdims=True)
    if kind=='aware':prior=np.eye(7)[state]
    if not aw:
        tables={k:kernel(m,int(k)-n).transpose(1,2,0,3) for k in set(size)}
        if kind=='word':marg=tables[n][:,:,:,3].sum(0)
    out=np.zeros((S,7))
    if quota is not None:
        # Dither only by preassigned block index. No observed future volume.
        slots=np.diff(np.floor(np.arange(B+1)*L*quota+.5)).astype(int)
        remaining=np.tile(slots,7)
    for t in range(L):
        i=ids[:,t]; r=rx[:,t]
        likelihood=awgn_likelihood(r,loc[i],m) if aw else tables[size[t]][loc[i],r]
        pred,call=receive(likelihood,prior,m['c'],remaining if quota is not None else None,L-t)
        if quota is not None:remaining-=call
        observed=v[i[call]]
        decoded=pred.copy();decoded[call]=observed
        out[:,4]+=(prior@P-p)**2
        out[:,5]+=prior@P-p
        out[:,6]+=-np.log(np.maximum(prior[np.arange(S),state],1e-300))
        if kind not in ('aware','memory'):
            zlike=None
            if kind=='unanimous':
                assert m['name']=='rep' and size[t]==n
                u=P**n+(1-P)**n
                zlike=np.where(((r==0)|(r==2**n-1))[:,None],u,1-u)
            prior=update(prior,marg[r] if kind=='word' else likelihood,call,observed,kind,zlike)
        # Evaluation only, never fed to receiver
        out[:,0]+=call
        out[:,1]+=decoded!=y[i]
        out[:,2]+=(decoded!=y[i])+call*m['c']
        out[:,3]+=call&(decoded!=y[i])
    if quota is not None:assert not remaining.any()
    dec=(clock()-start)*1000/(S*L)
    return out.reshape(7,B,-1).mean(0)/L,[enc,dec,peak]
