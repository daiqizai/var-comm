"""Degree-three graphs and flooding log-likelihood sum-product decoding."""
import numpy as np

N = 16384


def make_checks(m, seed):
    # Permute a balanced multiset of row sockets. Rewire colliding columns
    # with fresh random columns until no row pair occurs twice.
    rng = np.random.default_rng([seed, m, 301])
    h = rng.permutation(np.arange(3*N)%m).reshape(3,N)
    for _ in range(100):
        a,b,c = np.sort(h,axis=0)
        keys = np.concatenate((a*m+b,b*m+c,a*m+c))
        order = np.argsort(keys)
        dup = order[1:][np.diff(keys[order])==0]%N
        bad = np.union1d(np.flatnonzero((a==b)|(b==c)),dup)
        if len(bad)==0:
            return h
        # Swap one entire column's sockets into three distinct donor columns.
        used = np.setdiff1d(np.arange(N),bad)
        donors = rng.choice(used,size=(3,len(bad)),replace=False)
        for row in range(3):
            x = donors[row]
            h[row,bad],h[row,x] = h[row,x],h[row,bad]
    raise RuntimeError('graph construction failed')


class Graph:
    def __init__(self, m, seed):
        self.m = m
        self.h = make_checks(m,seed)
        rows = self.h.ravel()
        idx = np.argsort(rows, kind='stable')
        self.rev = np.argsort(idx).reshape(3,N)
        self.var = idx%N
        deg = np.bincount(rows)
        self.start = np.cumsum(deg)-deg
        self.groups = []
        for d in np.unique(deg):
            j = np.flatnonzero(deg==d)
            assert j[-1]-j[0]+1 == len(j)
            self.groups.append((slice(j[0],j[-1]+1),
                                slice(self.start[j[0]],self.start[j[-1]]+d),int(d)))

    def syndrome(self, x):
        return np.bitwise_xor.reduceat(x[self.var], self.start)

    def decode(self, s, p, erase, options):
        assert 0 < p < 1 and options['column_weight']==3 and len(s)==self.m
        damping = options['damping']
        prior = np.full(N,np.log((1-p)/p),dtype=np.float64)
        if erase is not None:
            prior[erase.astype(bool)] = 0.
        sign = 1.0-2.0*s
        msg = np.zeros(3*N)
        post = prior
        for it in range(1,options['max_iter']+1):
            t = np.tanh(0.5*(post[self.var]-msg))
            for rows, edges, d in self.groups:
                a = t[edges].reshape(-1,d)
                # Prefix/suffix products exclude the target edge, also at zero LLR.
                products = np.empty_like(a)
                products[:,0] = sign[rows]
                products[:,1:] = a[:,:-1]
                np.cumprod(products,axis=1,out=products)
                products[:,:-1] *= np.cumprod(a[:,1:][:,::-1],axis=1)[:,::-1]
                np.clip(products,-1+1e-15,1-1e-15,out=products)
                msg[edges] *= damping
                msg[edges] += (2*(1-damping))*np.arctanh(products.ravel())
            ma,mb,mc = msg[self.rev]
            post = prior + ma + mb + mc
            decision = (post<0).astype(np.uint8)
            if np.array_equal(self.syndrome(decision),s):
                return decision, True, it
        return np.zeros(N,np.uint8), False, it
