"""Finite empirical channels. No simulated posterior draws."""
import itertools
import numpy as np
from scipy.special import xlogy

METRICS = ('agreement', 'brier', 'log', 'error')
CHANNELS = ('weak','strong','weak_prov','strong_prov')
DIFS = [m+'_diff' for m in METRICS]
LIMITS = np.array([.005, .001, .002])
REPS = 2000


def counts(y,s,t,k,fold=None,nf=1):
    if fold is None:
        fold = np.zeros(len(y), int)
    return np.bincount(((fold*2+y)*k+s)*k+t, minlength=nf*2*k*k).reshape(nf,2,k,k)


def condition(joint):
    """Normalize over the final two (rendered S',T') axes."""
    z = joint.sum(axis=(-3,-2,-1),keepdims=True)
    st = joint.sum(axis=-3)/z[...,0,:,:]
    prior = joint[...,1,:,:].sum(axis=(-2,-1),keepdims=True)/z[...,0,:,:]
    pos = joint[...,1,:,:]/z[...,0,:,:]
    def mean(axis):
        den = st.sum(axis=axis,keepdims=True)
        return np.divide(pos.sum(axis=axis,keepdims=True),den,
                         out=np.broadcast_to(prior,den.shape).copy(),where=den>0)
    return st,prior,mean(-1),mean(-2)


def empirical(joint,p):
    # Distributional identities on a single empirical law, separate from OOF scores.
    st,mu,rs,rt = condition(joint.astype(float))
    u,v = rs-mu,rt-mu
    align = (st*u*v).sum()
    nv = (st*v*v).sum()
    contrast = 2*p*(1-p)*align+(1-p)**2*nv
    result = dict(prevalence=mu.item(), alignment=align, norm_u2=(st*u*u).sum(),
                  norm_v2=nv, contrast=contrast)
    def functional(r):
        var = (st*r*(1-r)).sum()
        bits = -(st*(xlogy(r,r)+xlogy(1-r,1-r))).sum()/np.log(2)
        return np.array([1-2*var,var,bits,(st*np.minimum(r,1-r)).sum()])
    w,z = p*rs+(1-p)*mu,p*rs+(1-p)*rt
    # Factual agreement follows the branch mixture, not downstream accuracy.
    a,b = functional(w),functional(z)
    c,d = [p*functional(rs)+(1-p)*functional(r) for r in (mu,rt)]
    a[0],b[0] = c[0],d[0]
    assert abs(b[1]-a[1]+contrast)<1e-12
    assert abs(b[0]-a[0]-2*(1-p)*nv)<1e-12
    for key,row in zip(CHANNELS,(a,b,c,d)):
        result.update({'law_'+key+'_'+m:x for m,x in zip(METRICS,row)})
    result.update({'law_'+m:x for m,x in zip(DIFS,b-a)})
    return result,u.ravel(),v.ravel()


def marginal_error(table):
    """Each branch preserves the full (Y,S,T) law, hence every mixture does."""
    law = table/table.sum()
    worst = 0.
    for axis in (1,2):
        labels = np.indices(law.shape)[axis].ravel()
        pi = law.ravel()
        kernel = (labels[:,None]==labels)*pi[None,:]
        denom = kernel.sum(axis=1,keepdims=True)
        kernel = np.divide(kernel,denom,out=np.broadcast_to(pi,kernel.shape).copy(),where=denom>0)
        worst = max(worst,np.max(abs(pi@kernel-pi)),np.max(abs(kernel.sum(axis=1)-1)))
    return worst


def integrate(table,ps,with_tags):
    """Yield arrays indexed [resample,fold,Y,S,T,channel,metric].

    The decoder depends on S',T'. Given the selected branch we average its
    losses over *all* fitted renderer outputs conditional on the source view.
    """
    st,mu,rs,rt = condition(table)
    y = np.arange(2).reshape(1,1,2,1,1)
    def costs(r):
        r = r[...,None,:,:]
        prob = np.where(y==1,r,1-r)
        bits = -np.log2(np.clip(prob,1e-12,1-1e-12))
        return np.stack(np.broadcast_arrays(prob,(y-r)**2,bits,
                        np.where(np.abs(prob-.5)<1e-14,.5,prob<.5)),axis=-1)
    def expected(c,axis):
        weights = st[...,None,:,:,None]
        num = c*weights
        total = num.sum(axis=(-3,-2),keepdims=True)
        if axis is None:
            return total
        den = weights.sum(axis=axis,keepdims=True)
        summed = num.sum(axis=axis,keepdims=True)
        return np.divide(summed,den,out=np.broadcast_to(total,summed.shape).copy(),where=den>0)
    if with_tags:
        tagged_s = costs(rs)
    for p in ps:
        rows = []
        for other,axis in ((mu,None),(rt,-3)):
            c = costs(np.broadcast_to(p*rs+(1-p)*other,st.shape))
            # Agreement scores the rendered Y' itself, not a decoded guess.
            c[...,0] = np.where(y==1, (table[:,:,1]/table.sum(axis=2).clip(min=1))[:,:,None],
                                (table[:,:,0]/table.sum(axis=2).clip(min=1))[:,:,None])
            score = p*expected(c,-2)+(1-p)*expected(c,axis)
            rows.append(score)
            if with_tags:
                tag = p*tagged_s+(1-p)*costs(other)
                tag[...,0] = score[...,0]  # agreement is unchanged by tagging
                rows.append(tag)
        if with_tags:
            rows = [rows[i] for i in (0,2,1,3)]
        yield np.stack(np.broadcast_arrays(*rows),axis=-2)


def resample_weights(seed,n):
    indices = np.random.default_rng(seed+1).integers(n,size=(REPS,n))
    w = np.zeros((REPS,n),dtype=np.int32)
    for i,draw in enumerate(indices):
        w[i] = np.bincount(draw,minlength=n)
    return w


def bootstrap(y,s,t,fold,k,ps,weights,frozen=None):
    """Refit tables with all copies of an ID kept together, or freeze at confirm."""
    nf = int(max(fold))+1
    code = ((fold*2+y)*k+s)*k+t
    cells = np.zeros((len(weights),nf*2*k*k))
    for j in np.unique(code):
        cells[:,j] = weights[:,code==j].sum(axis=1)
    cells = cells.reshape(len(weights),nf,2,k,k)
    out = np.empty((len(weights),len(ps),4))
    for start in range(0,len(weights),100):
        sl = slice(start,start+100)
        test = cells[sl]
        fit = test.sum(axis=1,keepdims=True)-test if frozen is None else frozen[None]
        for i,arr in enumerate(integrate(fit,ps,False)):
            diff = arr[...,1,:]-arr[...,0,:]
            out[sl,i] = (diff*test[...,None]).sum(axis=(1,2,3,4))/len(y)
    return out


def cluster_boot(speaker_rows):
    pairs = np.array([[r[key] for key in DIFS] for r in speaker_rows])
    n = len(pairs)
    idx = np.array(list(itertools.product(range(n), repeat=n)))
    return pairs[idx].mean(axis=1)


def summarize(values):
    a,b,c,d = values.mean(axis=0)
    row = {chan+'_'+m:x for chan,scores in zip(CHANNELS,(a,b,c,d))
           for m,x in zip(METRICS,scores)}
    row.update(dict(zip(DIFS,b-a)))
    for i,m in enumerate(METRICS[1:],1):
        row[m+'_recovery'] = (b[i]-d[i])/(b[i]-a[i]) if b[i]>a[i] else None
        row[m+'_paired_recovery'] = 1-(d[i]-c[i])/(b[i]-a[i]) if b[i]>a[i] else None
    return row


def intervals(rows,draws,holm):
    """Basic equal-tail intervals. Holm testing is performed separately per endpoint."""
    n = len(rows)
    for i,key in enumerate(DIFS):
        est = np.array([r[key] for r in rows])
        err = draws[:,:,i]-est[:,None]
        low = (err<=est[:,None]).sum(axis=1)
        high = (err>=est[:,None]).sum(axis=1)
        raw = np.minimum(1.,2*(1+np.minimum(low,high))/(draws.shape[1]+1))
        order = np.argsort(raw,kind='stable')
        adjusted = 0.
        for j,ix in enumerate(order):
            r = rows[ix]
            if not holm:
                lo,hi = np.quantile(draws[ix,:,i],[.025,.975])
                r[key+'_cluster_lo'],r[key+'_cluster_hi'] = lo,hi
                continue
            # Use the first (most stringent) rank within ties.
            rank = int((raw<raw[ix]).sum())
            factor = n-rank
            adjusted = min(1.,max(adjusted,raw[ix]*factor))
            r[key+'_p'],r[key+'_holm_p'] = raw[ix],adjusted
            r[key+'_holm_rank'] = rank+1
            for name,mult in [('basic',1),('holm',factor),('simultaneous',n)]:
                tail = .025/mult
                lo,hi = est[ix]-np.quantile(err[ix],[1-tail,tail])
                r[key+'_'+name+'_lo'],r[key+'_'+name+'_hi'] = lo,hi
    for r in rows:
        r['positive'] = all(r[k]>0 for k in DIFS[:3])
        r['threshold'] = all(r[k]>=lim for k,lim in zip(DIFS,LIMITS))
        if holm:
            r['hit'] = r['threshold'] and all(r[k+'_holm_lo']>0 and r[k+'_holm_p']<=.05
                                               for k in DIFS[:3])
            r['simultaneous_hit'] = r['hit'] and all(r[k+'_simultaneous_lo']>0 for k in DIFS[:3])
