"""Exact batch simulator. All encoders operate on complete programs."""
import guard
from collections import Counter
from itertools import combinations
import hashlib
import numpy as np
from common import BITS, KEYS, parity

PAIRS = np.array(list(combinations(range(8), 2)))
REPAIRS = np.indices((16,16), dtype='u1').reshape(2,256)
PAR = np.array([[parity([0]*i+[x]) for x in range(16)] for i in range(8)])
# Independent 16-bit tables per position and byte value, domain separated.
TABLES = {d: np.stack([np.frombuffer(hashlib.shake_256(d.encode()+key).digest(25*256*2),
                                      dtype='<u2').reshape(25,256) for key in KEYS], axis=-1)
          for d in ('raw','canon','outcome')}
BATCH = 64


def source(regime, split, count):
    rng = np.random.default_rng([912027, {'cal': 1, 'dev': 2}[split],
                                 {'Sparse': 1, 'Dense': 2, 'Trace': 3}[regime]])
    init = (rng.random((count,16)) < .25).astype('i2')
    if regime == 'Dense':
        init.fill(8)
    p = rng.integers(16, size=(count,8), dtype='u1')
    holes = PAIRS[rng.integers(28, size=count)]
    truth = 16*p[np.arange(count),holes[:,0]] + p[np.arange(count),holes[:,1]]
    return init,p,holes,truth


def canonical(p):
    """Greedy lexicographic topological sort of all original dependent pairs."""
    idx = np.arange(8, dtype='i2')
    bit = 1 << idx
    diff = (p[:,:,None] - p[:,None,:]) & 15
    deps = ((diff <= 1) | (diff == 15)) & (idx[:,None] > idx)
    masks = (deps * bit).sum(axis=2, dtype='i2')
    remaining = np.full((len(p),1), 255, dtype='i2')
    out = np.empty_like(p)
    for i in range(8):
        available = ((remaining & masks) == 0) & ((remaining & bit) != 0)
        values = np.where(available, p, 16)
        choice = values.argmin(axis=1)
        out[:,i] = values[np.arange(len(p)),choice]
        remaining[:,0] ^= bit[choice]
    assert out.max() < 16
    return out


def execute(initial, p):
    c = initial.copy()
    rows = np.arange(len(c))
    active = np.zeros_like(c)
    for x in p.T:
        success = c[rows,x] > 0
        c[rows,x] -= success
        c[rows,(x+1)&15] += success
        active[rows,x] += success
    n = active.sum(axis=1)
    return c, n, active


def soundness():
    rng = np.random.default_rng(923)
    initial = rng.integers(0,10,size=(1000,16),dtype='i2')
    p = rng.integers(16,size=(1000,8),dtype='u1')
    cp = canonical(p)
    assert np.array_equal(cp, canonical(cp))
    assert np.array_equal(np.sort(cp),np.sort(p))
    for a,b in zip(execute(initial,p),execute(initial,cp)):
        assert np.array_equal(a,b)
    return len(p)


def tabulate(domain, values):
    tables = TABLES[domain]
    tags = tables[0,values[:,0]]
    for j in range(1,values.shape[1]):
        tags ^= tables[j, values[:,j]]
    return tags


def labels(values):
    contiguous = np.ascontiguousarray(values, dtype='u1')
    return np.unique(contiguous.view('V'+str(values.shape[1])).ravel(),
                     return_inverse=True)[1].reshape(-1,256)


class Batch:
    def __init__(self, initial, p, holes, truth, trace):
        self.truth = truth.astype(int)
        self.trace = trace
        variants = np.repeat(p[:,None,:],256,axis=1)
        for k in range(2):
            variants[np.arange(len(p)),:,holes[:,k]] = REPAIRS[k]
        assert np.array_equal(variants[np.arange(len(p)),self.truth],p)
        self.p = variants.reshape(-1,8)
        self.initial = initial.repeat(256, axis=0)
        self.final,self.n,self.active = execute(self.initial,self.p)
        self.delta = self.final - self.initial
        self.keys = np.column_stack([self.final,self.n]).astype('u1')
        self.states = labels(self.final)
        if trace:
            self.keys = np.column_stack([self.keys,self.p])
            self.outcomes = np.broadcast_to(np.arange(256),self.states.shape)
        else:
            self.outcomes = labels(self.keys)
        self.syndrome = np.bitwise_xor.reduce(PAR[np.arange(8),self.p],axis=1)
        # For every message, not only the sampled one.
        assert (np.diff(np.sort((self.syndrome & 255).reshape(-1,256)),axis=1)==1).all()

    def score(self, tags, b):
        """Filter on the transmitted tag, aggregate by outcome, average MAP ties."""
        n = len(self.truth)
        tags = (tags.reshape(n,256,-1) & ((1<<b)-1))
        seeds = tags.shape[2]
        rows = np.arange(n)
        sent = tags[rows,self.truth]
        r,j,h = np.nonzero(tags == sent[:,None,:])
        group = (r*seeds+h).astype(int)
        ng = n*seeds
        true = j == self.truth[r]
        same = self.states[r,j] == self.states[r,self.truth[r]]
        if self.trace:
            # Every survivor is a distinct outcome.
            tally = np.bincount(group,minlength=ng)
            hit = 1/tally
            state_hit = np.bincount(group[same],minlength=ng)/tally
        else:
            # Compact local codes avoid allocating a dense global label matrix.
            key = (group << 24) + self.outcomes[r,j]
            unique,inv,cnt = np.unique(key,return_inverse=True,return_counts=True)
            groups = unique >> 24
            best = np.zeros(ng, dtype=int)
            np.maximum.at(best,groups,cnt)
            top = cnt == best[groups]
            ties = np.bincount(groups[top],minlength=ng)
            hit = np.zeros(ng)
            hit[group[true]] = top[inv[true]] / ties[group[true]]
            # Equal final states imply equal successful transfers: a nonzero
            # circulation requires >=16 steps. Hence state and outcome coincide.
            state_hit = hit
        return np.stack((hit,1-state_hit),axis=1).reshape(n,seeds,2).mean(axis=1)


def batches(regime, split):
    data = source(regime,split,1024 if split=='cal' else 4096)
    for start in range(0,len(data[0]),BATCH):
        yield Batch(*(v[start:start+BATCH] for v in data),regime=='Trace')


def fit_bins(cal):
    # Fit to all equiprobable completions, never privilege the hidden answer.
    freq = Counter()
    for x in cal:
        freq.update(map(bytes,x.delta.astype('i1')))
    return [v for v,_ in freq.most_common(4095)]


def pool(x, bins):
    """All fixed candidates, mapping name to low-bit checksum or width-specific tags."""
    i = np.arange(16,dtype=int)
    p = x.p
    s = x.syndrome
    a = x.active
    ax = np.bitwise_xor.reduce((a & 1)*i,axis=1)
    result = {'C_parity_gf16':s}
    for k,w in enumerate(([1,2,3,4,5,6,7,8], [1,3,5,7,11,13,17,19],
                          [1,5,25,125,625,3125,15625,78125], [3,1,4,1,5,9,2,6])):
        result[f'C_weighted_mod_{k}'] = p @ np.array(w)
    # Sum of per-symbol weights = linear function of multiplicity histogram.
    for k,w in enumerate((i, i*i+3*i+1, (i+1)**3, (5**i)%4096, (13*i*i+7*i)//2)):
        result[f'C_canon_parity_{k}'] = w[p].sum(axis=1)
    result['C_nsuccess_mod'] = x.n | (ax<<4) | ((s&15)<<8)
    result['C_active_parity'] = ax | (x.n<<4) | ((s&15)<<8)
    result['C_active_parity_shift'] = (ax ^ x.n) | (x.n<<4) | ((s&15)<<8)
    # Index active edges by cyclic position among initially occupied counters
    # followed by empty counters. Encode sums or parity of their ranks.
    full = x.initial > 0
    rank = np.where(full,full.cumsum(1),full.sum(1)[:,None]+(~full).cumsum(1))
    result['C_active_rank'] = (rank*a).sum(1)
    result['C_active_rank_xor'] = np.bitwise_xor.reduce((a&1)*rank,axis=1) | (x.n<<5)
    result['C_active_rank_mask'] = ((a&1)*(1<<(rank-1))).sum(1) ^ (x.n<<8)
    for k,w in enumerate((i, (i+1)**2, (5**i)%4096, (3**i)%4096,
                          (11*i*i+3*i)//2, (i+1)**3 + i)):
        result[f'C_direct_delta_pack_{k}'] = x.delta @ w + (2*k+1)*x.n
    for k,w in enumerate((i+1,(3**i)%4096,(i+1)**2, (13*i*i+7*i)//2)):
        result[f'C_active_sum_{k}'] = a @ w
    order = {v:j+1 for j,v in enumerate(bins)}
    ids = np.array([order.get(bytes(v),0) for v in x.delta.astype('i1')])
    result['C_direct_delta_frequent'] = {b:np.where(ids < (1<<b),ids,0) for b in BITS}
    return result


def at_width(v,b):
    return v[b] if isinstance(v,dict) else v
