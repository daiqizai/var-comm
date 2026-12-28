import guard
import itertools
import numpy as np
from progressive import plans,joint

def check():
    rng = np.random.default_rng(812)
    feasible = np.array([v for v in itertools.product(range(4),repeat=4) if sum(v) in [3,6]])
    pairs = [(a,b) for a in feasible if sum(a)==3 for b in feasible if sum(b)==6 and (a<=b).all()]
    nested = []
    for _ in range(50):
        cost = np.cumsum(rng.random((4,4)),axis=1)[:,::-1]
        oracle,dp,tight = plans(cost,3,6)
        nested.append(tight)
        def value(v):
            return cost[np.arange(4),v].sum()
        for x in oracle:
            assert np.isclose(value(x),min(value(v) for v in feasible if sum(v)==sum(x)))
        for p,allocation in dp.items():
            def loss(pair):
                return p*value(pair[0])+(1-p)*value(pair[1])
            target = min(map(loss,pairs))
            for a,b in (allocation,joint(cost,3,6,p)):
                assert sum(a)==3 and sum(b)==6 and (a<=b).all()
                assert abs(loss((a,b))-target)<1e-12
    assert 0<sum(nested)<len(nested)
    print('DP vs exhaustive, 150 comparisons, non-nesting cases',nested.count(False))

if __name__=='__main__':
    check()
