import numpy as np

INF = float('inf')


def frontier(cost,rates,cap):
    # Two independent exact-spend multiple-choice knapsacks.
    v = np.full((2,cap+1),INF)
    v[:,0] = 0
    hist = []
    tmp = np.empty((len(rates),2,cap+1))
    for t in range(24):
        for i,r in enumerate(rates):
            tmp[i,:,:r] = INF
            tmp[i,:,r:] = v[:,:cap+1-r]+cost[:,t,i,None]
        hist.append(tmp.argmin(0))
        v = tmp.min(0)
    return v,np.array(hist)


def trace(hist,rates,spend):
    out = np.zeros((2,24),dtype='i')
    r = np.array(rates)
    for t in reversed(range(24)):
        out[:,t] = hist[t,[0,1],spend]
        spend = spend-r[out[:,t]]
    assert not spend.any()
    return out


def classic(cost,old=False):
    if old:
        # Indices are numbers of full and 21-sign blocks. Each cell is exact.
        v = np.full((2,25,25),INF)
        v[:,0,0] = 0
        hist = []
        tmp = np.full((3,2,25,25),INF)
        for t in range(24):
            tmp[0] = v+cost[:,t,0,None,None]
            tmp[1,:,:,1:] = v[:,:,:-1]+cost[:,t,1,None,None]
            tmp[2,:,1:,:] = v[:,:-1,:]+cost[:,t,2,None,None]
            hist.append(tmp.argmin(0))
            v = tmp.min(0)
        f,g = np.where(np.isfinite(v[0]))
        spend = 128*f+21*g
        idx = np.argsort(spend)
        spent = spend[idx]
        val = v[:,f[idx],g[idx]]
        cap = 3520
    else:
        val,hist = frontier(cost,[0,1,2],48)
        spent = np.arange(49)*64
        cap = 432*8
    # For mean 0, the private optimum sends every missing sign then magnitudes.
    # Each absent magnitude costs exactly 1/4. All signs always fit.
    repair = np.maximum(512-spent,0)*.25
    hi = np.searchsorted(spent,cap-spent,side='right')-1
    def solve(h,e):
        p = np.array([e,1-e]) if h==0 else np.array([1-e,e])
        d = p[:,None]*val+(1-p[:,None])*repair
        low = np.minimum.accumulate(d[1])
        i = (d[0]+low[hi]).argmin()
        j = d[1,:hi[i]+1].argmin()
        target = d[0,i]+d[1,j]
        if not old:
            return trace(hist,[0,1,2],np.array([i,j])),target
        a,b = f[idx[[i,j]]],g[idx[[i,j]]]
        out = np.zeros((2,24),dtype='i')
        for t in reversed(range(24)):
            out[:,t] = hist[t][[0,1],a,b]
            a -= out[:,t]==2
            b -= out[:,t]==1
        assert not (a+b).any()
        return out,target
    return solve


def learned(cost):
    # 12 B for 48 two-bit rate indices. Full blocks form a prefix per end,
    # with both prefix lengths in the charged header. Other rates: 0,2,4,8 B.
    # DP grows the non-prefix suffix backwards.
    rates = [0,1,2,4]
    cap = 218
    v = np.full((2,cap+1),INF)
    v[:,0]=0
    best = np.full_like(v,INF)
    cuts = np.zeros_like(v,dtype='i')
    hist = []
    tmp = np.empty((4,2,cap+1))
    for t in range(24,-1,-1):
        k = t*8
        cand = v[:,:cap+1-k]
        better = cand<best[:,k:]
        best[:,k:][better] = cand[better]
        cuts[:,k:][better] = t
        if not t:
            break
        for i,r in enumerate(rates):
            tmp[i,:,:r] = INF
            tmp[i,:,r:] = v[:,:cap+1-r]+cost[:,t-1,i,None]
        hist.append(tmp.argmin(0))
        v = tmp.min(0)
    best[:,:32] = INF
    low = np.minimum.accumulate(best[1])
    def solve(h,e,mult):
        p = np.array([e*mult,1-e]) if h==0 else np.array([1-e,e*mult])
        p = np.maximum(1e-12,p)
        i = (p[0]*best[0]+p[1]*low[::-1]).argmin()
        j = best[1,:cap-i+1].argmin()
        out = np.full((2,24),4,dtype='i')
        for a,k in enumerate((i,j)):
            t = cuts[a,k]
            k -= 8*t
            for u in range(t,24):
                out[a,u] = hist[23-u][a,k]
                k -= rates[out[a,u]]
            assert k==0
        return out
    return solve
