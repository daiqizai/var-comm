"""Independent small-case checks, with no station input."""
import itertools
import numpy as np
from data import spans, fronts
from model import HSMM
import wire as w
from masks import hours, packets


def test_wire():
    rng = np.random.default_rng(11)
    for n,k in sorted(set(w.layout(b,s)[1:] for b in (4,6,8,12) for s in (0,3,4)) | {(3,1),(4,2)}):
        if not k: continue
        src = [rng.bytes(48) for _ in range(k)]
        pk = w.encode(src,n,0,0,k)
        for i,p in enumerate(pk):
            assert len(p)==64 and w.unpack(p) is not None
            if i<k: assert p[16:]==src[i]
            for j in range(64):
                assert w.unpack(p[:j]+bytes([p[j]^1])+p[j+1:]) is None
        for group in itertools.combinations(pk,k):
            assert list(w.recover(list(map(w.unpack,group)),n,k).values())==src
    for n in (0,1,14,15,23):
        ev = tuple((i*12,1,4+i) for i in range(n))
        aux = rng.integers(0,2,330).astype(bool)
        for a in (None,aux):
            p,m = w.summary(ev,a)
            d,v = w.desummary(p[:m],a is not None)
            assert d==ev and np.array_equal(a,v)
        if n<=15:
            p,m = w.witness(ev,rng)
            assert w.filter_list([ev],p,m)==[ev]
    for raw in [bytes(50),rng.bytes(34),b'0123456789'*10]:
        assert w.zstd(w.zstd(raw),len(raw))==raw
        assert w.expand(w.shortest(raw,raw),len(raw))==raw
    x = rng.normal(size=(336,4))*[7,8,5,1]+[10,5,1012,1]
    for k in range(1,10):
        for i in range(k):
            p = w.block(x,k,i)
            ids,v = w.readblock(p,k,i)
            assert np.array_equal(v[:,:3],np.rint(x[ids,:3]))
            assert np.array_equal(v[:,3]*4,w.level(x[ids,3]))
    for burst in (False,True):
        a = hours(rng,20,burst)
        assert a.mean()==.2
        if burst: assert all(24<=j-i<=64 for mask in a.reshape(-1,336) for i,j in spans(mask))
        assert packets(rng,20,8,burst).mean()==.2


def enumerate_test():
    # Exhaust all 2^6 possible completions of a real-length synthetic bridge.
    x = np.tile([10.,8.,1012.,0.],(336,1))
    x[::4,3] = 2
    model = HSMM([x,x])
    y = x.copy()
    y[10:16]=np.nan
    y[9,3]=2
    mode,mm,wet,first,seq = model.infer(y,64)
    weights = []
    for s in itertools.product([0,1],repeat=6):
        rain = np.r_[True,s,True]
        state = 2
        wt = 1.
        for h in rain[1:]:
            wt *= model.prob[state,int(h)]
            state = (state+1)*int(h)
        # Include the observed wet hour's exit to dry at hour 17.
        weights.append(wt*model.prob[state,0])
    patterns = np.array(list(itertools.product([0,1],repeat=6)))
    prob = np.array(weights)/sum(weights)
    assert np.allclose(wet[10:16],prob@patterns)
    assert np.allclose(first[10:16],prob@(patterns*(patterns.cumsum(1)==1)))
    assert np.allclose(prob[(seq[:,10:16]>0)@2**np.arange(5,-1,-1)],np.sort(prob)[::-1])
    nxt = np.c_[patterns[:,1:],np.ones(64,int)]
    assert np.allclose(mm[10:16,3],prob@model.means[np.where(patterns,2,nxt),3])


if __name__=='__main__':
    test_wire()
    enumerate_test()
    print('CRC, all k-subsets of RS, codecs, masks, list ranking and bridge enumeration passed')
