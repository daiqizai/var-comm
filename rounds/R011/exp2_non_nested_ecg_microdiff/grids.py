"""Training-only scalar quantizer design in physical mV."""
import numpy as np

from wire import AUX

SYMMETRIC = 'Sym_{}_3_3_32B'
UNILATERAL = 'Unilat_NonNested_{}_3_4_34B'
NESTED = 'Nested_BoundaryPreserving_3_4_34B'
AUXILIARY = 'AuxBoundaryRefine_3_3_Plus2B_34B'
TASK = 'JointTaskOpt_NonUniform_3_4_34B'
SLIDES = ['Slide_0.25','Slide_0.50','Slide_0.75']
FAMILIES = ('Uniform','LloydMax','Quantile')


def mid(cuts, v):
    edges = np.r_[-v,cuts,v]
    return (edges[:-1]+edges[1:])/2


def centers(x, cuts, v):
    idx = np.searchsorted(cuts,x.ravel(),'right')
    n = np.bincount(idx,minlength=len(cuts)+1)
    return np.clip(np.divide(np.bincount(idx,x.ravel(),minlength=len(n)), n,
                             out=mid(cuts,v), where=n>0),-v,v)


def moments(x, v):
    # Collapse saturated observations into indivisible endpoint groups.
    values, idx = np.unique(np.clip(x.ravel(),-v,v),return_inverse=True)
    stats = np.array([np.bincount(idx,w) for w in (None,x.ravel(),x.ravel()**2)])
    return values, np.pad(stats.cumsum(1), ((0,0),(1,0)))


def distortion(stats, v):
    n, s, ss = stats
    c = np.clip(s/np.maximum(n,1),-v,v)
    return ss-2*s*c+n*c*c


def lloyd_max(x, k, v):
    # Exact 1D squared-error segmentation with monotone optimal split indices.
    vals, sums = moments(x, v)
    m = len(vals)
    loss = distortion(sums,v)
    loss[0] = np.inf
    paths = []
    for size in range(2,k+1):
        out, back = np.full(m+1,np.inf), np.zeros(m+1,int)

        def fill(lo,hi,left,right):
            if hi < lo:
                return
            end = (lo+hi)//2
            sl = slice(left,min(end,right+1))
            costs = loss[sl]+distortion(sums[:,end,None]-sums[:,sl],v)
            best = costs.argmin()
            out[end], back[end] = costs[best], left+best
            fill(lo,end-1,left,back[end])
            fill(end+1,hi,back[end],right)

        fill(size,m,size-1,m-1)
        paths.append(back)
        loss = out
    cuts = []
    for back in paths[::-1]:
        m = back[m]
        cuts.append((vals[m-1]+vals[m])/2)
    reconstruction = centers(x, cuts[::-1], v)
    # Use nearest-neighbour boundaries in any empty gaps in the ADC histogram.
    return (reconstruction[:-1]+reconstruction[1:])/2


def nested(x, cuts, recon, v, uniform):
    idx = np.searchsorted(cuts,x.ravel(),'right')
    cell = np.bincount(idx,(x.ravel()-recon[idx])**2).argmax()
    values, stats = moments(x.ravel()[idx==cell],v)
    left = stats[:,1:-1]
    right = stats[:,-1,None]-left
    if uniform:
        edges = np.r_[-v,cuts,v]
        split = (values[:-1]+values[1:])/2
        def cost(s, c):
            return s[2]-2*c*s[1]+c*c*s[0]
        best = (cost(left,(edges[cell]+split)/2)+cost(right,(edges[cell+1]+split)/2)).argmin()
    else:
        best = (distortion(left,v)+distortion(right,v)).argmin()
    return np.sort(np.r_[cuts,(values[best]+values[best+1])/2])


def task_design(x, y, d, h, first, non, nest, v):
    # Grid dynamic programming. Each interval contributes additive SSE or
    # balanced decision cost summed across the three fixed first-lead cells.
    cuts = np.unique(np.r_[np.quantile(y,np.arange(1,256)/256),
                            np.linspace(-v,v,257)[1:-1],non,nest])
    cuts = cuts[(cuts > -v) & (cuts < v)]
    m = len(cuts)+1
    index = (np.searchsorted(first,x,'right')*m + np.searchsorted(cuts,y,'right')).ravel()
    pos = h.sum(1,keepdims=True)
    neg = h.shape[1]-pos
    valid = (pos>0)&(neg>0)
    def cumulative(w):
        values = np.bincount(index,None if w is None else w.ravel(),minlength=3*m)
        return np.pad(values.reshape(3,m).cumsum(1),((0,0),(1,0)))
    sums = np.array([cumulative(w) for w in
                     (None,y,y*y,d,d*d,h,h*valid/np.maximum(pos,1),
                      (~h)*valid/np.maximum(neg,1))])
    costs = np.full((3,m+1,m+1),np.inf)
    for end in range(1,m+1):
        stats = sums[:,:,end,None]-sums[:,:,:end]
        n, _, _, s, ss, high, wp, wn = stats
        voltage = distortion(stats[:3].sum(1),v)
        diff = (ss-s*s/np.maximum(n,1)).sum(0)
        ber = np.where(2*high>=n,wn,wp).sum(0)
        costs[:,:end,end] = [diff,ber,(diff+voltage)/2]
    paths = []
    loss = costs[:,0,:]
    for _ in range(3):
        steps = loss[:,:,None]+costs
        paths.append(steps.argmin(1))
        loss = steps.min(1)
    result = []
    for objective in range(3):
        end = m
        solution = []
        for back in paths[::-1]:
            end = back[objective,end]
            solution.append(cuts[end-1])
        result.append(np.array(solution[::-1]))
    return result


def designs(x,y,d,h,v,family):
    if family == 'Uniform':
        a, b = np.array([-v/3,v/3]), np.array([-v/2,0.,v/2])
    elif family == 'LloydMax':
        a, b = lloyd_max(np.stack([x,y]),3,v), lloyd_max(y,4,v)
    else:
        a, b = np.quantile([x,y],[1/3,2/3]), np.quantile(y,[.25,.5,.75])
    base = mid(a,v) if family == 'Uniform' else centers(y,a,v)
    # The shared Lloyd-Max quantizer uses the pooled centroids too.
    if family == 'LloydMax':
        base = centers(np.stack([x,y]),a,v)
    nest = nested(y,a,base,v,family=="Uniform")
    tasks = task_design(x,y,d,h,a,b,nest,v)
    designs_out = {}
    def add(name, cuts, mode=4, recon=None):
        mids = mid(cuts,v)
        if mode == AUX:
            edges = np.r_[-v,cuts,v]
            sub = np.sort(np.r_[cuts,mids])
            mids = np.r_[mids,mid(sub,v)]
            recon = np.r_[base,centers(y,sub,v)]
            assert np.all(np.diff(edges)>0)
        if recon is None:
            recon = centers(y,cuts,v)
        assert np.all(np.diff(np.r_[-v,cuts,v])>0)
        designs_out[name] = dict(first=a,second=cuts,mode=mode,voltage=recon,
                                  mid1=mid(a,v),mid2=mids)
    add(SYMMETRIC.format(family),a,3,base)
    add(UNILATERAL.format(family),b,4,mid(b,v) if family=='Uniform' else None)
    add(NESTED,nest,4,mid(nest,v) if family=="Uniform" else None)
    add(AUXILIARY,a,AUX)
    for name, cuts in zip([TASK,TASK+'_BER',TASK+'_mu0.5'], tasks):
        add(name,cuts)
    for name, lam in zip(SLIDES,[.25,.5,.75]):
        cuts = (1-lam)*b+lam*nest
        add(name,cuts,4,mid(cuts,v) if family=="Uniform" else None)
    return designs_out
