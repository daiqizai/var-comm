"""Training-only transform fitting and shared constrained progressive search."""
import guard
import numpy as np
from scipy.sparse import csr_matrix
from itertools import combinations

RATES = (2,4,6,8)
PCA = 'Ordinary-Energy-PCA'
WAVE = 'Ordinary-Wavelet-BitPlane'
CLASS = 'Classical-StructOpt-Ordering'
PROP = 'Proposed-CND-Aware-Ordering'
FOLD = 'Deliberately-Folded'
METHODS = [PCA,WAVE,FOLD,CLASS,PROP]


def haar():
    # Separable 2D Haar pyramid, level 0 is coarsest.
    basis = []
    for n in (1,2,4,8):
        k = 16//n
        lo = np.ones(k)/np.sqrt(k)
        hi = lo.copy()
        hi[k//2:] *= -1
        for u,v in ((lo,hi),(hi,lo),(hi,hi)):
            for a,b in np.ndindex(n,n):
                q = np.zeros((16,16))
                q[a*k:(a+1)*k,b*k:(b+1)*k] = np.outer(u,v)
                basis.append(q.ravel())
    return np.array(basis)


def fit_coords(pop):
    x,w = pop.x,pop.w
    mean = w@x
    cov = x.T@(x*w[:,None])-np.outer(mean,mean)
    eig,U = np.linalg.eigh(cov)
    pc = U[:,-1:-9:-1].T.copy()
    pc *= np.sign(pc[np.arange(8),abs(pc).argmax(1)])[:,None]
    H = haar()
    np.testing.assert_allclose(H@H.T,np.eye(255),atol=1e-12)
    # First (sign) bit-plane. Rank by the exact per-coefficient reduction
    # from the unconditional scalar mean to the two conditional centroids.
    gain = []
    for h in np.array_split(H,8):
        y = x@h.T
        mask = (y>=0).astype(float)
        p = w@mask
        gain.extend((w@(y*mask)-p*(w@y))**2/(p*(1-p)))
    rank = np.argsort(-np.array(gain),kind='stable')[:8]
    y,xg = np.mgrid[-7.5:8,-7.5:8]
    env = np.exp(-(xg*xg+y*y)/32)
    steer = np.array([((xg+s*y)*env).ravel() for s in (1,-1)])
    steer /= np.linalg.norm(steer,axis=1)[:,None]
    mat = np.vstack([pc,H[rank],steer])
    offset = np.r_[pc@mean,np.zeros(10)]
    info = dict(pca_variances=eig[::-1][:8].tolist(), haar_indices=rank.tolist(),
                haar_gains=np.array(gain)[rank].tolist(),filters=mat.tolist(),
                thresholds=offset.tolist())
    return mat,offset,info


def coordinates(pop, mat, offset):
    return (pop.x@mat.T >= offset).T.copy().astype(np.uint8)


def pack(bits, seq):
    c = np.zeros(bits.shape[1],np.uint8)
    for j in seq:
        c = 2*c+bits[j]
    return c


def encode(pop, mat, offset, orders):
    bits = coordinates(pop,mat,offset)
    codes = {k:pack(bits,v) for k,v in orders.items()}
    # Only this isolated positive control gets the folded angle.
    codes[FOLD] = np.floor(256*((2*pop.t/np.pi)%1)).astype(np.uint8)
    return codes


class Search:
    """Share exact FIT subset scores. Sum axis risks or positive local
    contributions to the non-CND quadratic form, respectively."""
    def __init__(self,pop,bits):
        # Collapse identical words before repeated pixel moment calculations.
        word = (1<<np.arange(len(bits)))@bits
        words,idx = np.unique(word,return_inverse=True)
        self.bit = ((words[None,:]>>np.arange(len(bits))[:,None])&1).astype(np.uint8)
        self.sx = csr_matrix((pop.w,(idx,np.arange(len(idx)))),
                             shape=(len(words),len(idx)))@pop.x
        self.mass = np.bincount(idx,weights=pop.w)
        self.norm = pop.w@pop.norm
        self.mses = {}
        self.axes = {}
        i = np.argsort(pop.t)
        self.t = pop.t[i]
        self.u = pop.u[i]
        self.w = pop.w[i]
        self.bits = bits[:,i]
        self.bank = set(range(len(bits)))
        self.target = {r:self.mse(tuple(range(r))) for r in RATES}

    def mse(self,seq):
        key = tuple(sorted(seq))
        if key not in self.mses:
            c = pack(self.bit,key)
            p = np.bincount(c,weights=self.mass,minlength=2**len(seq))
            A = csr_matrix((np.ones(len(c)),(c,np.arange(len(c)))),shape=(len(p),len(c)))
            sx = A@self.sx
            self.mses[key] = 2*(self.norm-np.sum(np.einsum('ij,ij->i',sx,sx)/
                                                np.maximum(p,1e-30))/256)
        return self.mses[key]

    def axis(self,seq):
        key = tuple(sorted(seq))
        if key not in self.axes:
            c = pack(self.bits,key)
            n = 2**len(key)
            # Angular order within cell. Subtract twice every negative dot
            # product from the signed resultant (both pair directions).
            i = np.argsort(c,kind='stable')
            a = c[i]
            p = np.bincount(a,weights=self.w[i],minlength=n)
            start = np.r_[0,np.bincount(a,minlength=n).cumsum()]
            v = self.u[i]*self.w[i,None]
            prefix = np.vstack(([0.,0.],v.cumsum(axis=0)))
            pos = self.t[i]+4.*a
            left = np.maximum(start[a],np.searchsorted(pos,pos-np.pi/2))
            neg = np.einsum('ij,ij->i',v,prefix[left]-prefix[start[a]])
            dot = (np.sum(np.diff(prefix[start],axis=0)**2,axis=1)
                   -4*np.bincount(a,weights=neg,minlength=n))
            risk = 2*p-2*dot/np.maximum(p,1e-30)
            self.axes[key] = risk
        return self.axes[key]

    def excess(self,seq):
        # p_parent times sum_j alpha_j (P_j-P)^T D (P_j-P).
        parent = seq[:-2]
        keys = sorted(seq)
        idx = np.arange(2**len(seq))
        dest = np.zeros_like(idx)
        for j in sorted(parent):
            dest = 2*dest+((idx>>(len(seq)-1-keys.index(j)))&1)
        q = np.bincount(dest,weights=self.axis(seq),minlength=2**len(parent))-self.axis(parent)
        return np.maximum(q,0).sum()

    def optimize(self,method):
        beam = [()]
        trace = []
        for r in RATES:
            def objective(seq):
                a = sum(self.axis(seq[:i]).sum() for i in RATES if i<=r)
                if method==CLASS:
                    return (a,seq)
                return (sum(self.excess(seq[:i]) for i in RATES if i<=r),a,seq)

            def feasible(seq):
                return all(abs(self.mse(seq[:i])/self.target[i]-1)<=.02
                           for i in RATES if i<=r)
            pool = {s+pair for s in beam for pair in combinations(sorted(self.bank-set(s)),2)}
            pool.add(tuple(range(r)))
            pool = {s for s in pool if feasible(s)}
            # Exchange any two coordinates, including with unselected ones.
            for s in sorted(pool,key=objective)[:4]:
                for j in range(r):
                    for k in self.bank:
                        alt = list(s)
                        if k in s:
                            alt[s.index(k)] = s[j]
                        alt[j] = k
                        alt = tuple(v for m in range(0,r,2) for v in sorted(alt[m:m+2]))
                        if feasible(alt):
                            pool.add(alt)
            beam = sorted(pool,key=objective)[:4]
            trace.append(dict(rate=r,feasible=len(pool),best=beam[0]))
            print(method,r,len(self.mses),len(self.axes),beam[0],flush=True)
        return beam[0],trace


def train(pop):
    mat,offset,info = fit_coords(pop)
    bits = coordinates(pop,mat,offset)
    orders = {PCA:tuple(range(8)), WAVE:tuple(range(8,16))}
    search = Search(pop,bits)
    info['search'] = {}
    for method in (CLASS,PROP):
        orders[method],info['search'][method] = search.optimize(method)
    info['orders'] = orders
    info['training'] = {k:[dict(rate=r,mse=search.mse(s[:r]),
                          axis=search.axis(s[:r]).sum(),positive_q=search.excess(s[:r]))
                          for r in RATES] for k,s in orders.items()}
    return mat, offset, orders, info
