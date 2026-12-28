"""Binary source counting and random linear binning, no simulated errors."""
import math
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, product


@lru_cache(None)
def shells(m,b):
    left=1<<b
    count=1
    out=[]
    for w in range(m+1):
        take=min(count,left)
        out.append((w,take,count))
        left-=take
        if not left:
            break
        count=count*(m-w)//(w+1)
    return out


def mass(m,b,p,random_code=False):
    # Rank j (one-based) fails with probability at most (j-1) / 2**b.
    numerator=0
    k=1<<b
    rank=0
    a=round(100*p)
    prob=(100-a)**m
    for w,take,count in shells(m,b):
        coeff=take*(2*k-2*rank-take+1) if random_code else take
        numerator+=coeff*prob
        rank+=take
        prob=prob*a//(100-a)
    return Fraction(numerator,(100**m)*(2*k if random_code else 1))


def verify():
    for m in range(1,8):
        for b in range(m+1):
            probs=sorted((Fraction(3**sum(v)*7**(m-sum(v)),10**m)
                          for v in product(range(2),repeat=m)),reverse=True)
            assert mass(m,b,.3)==sum(probs[:2**b])
            assert mass(m,b,.3,True)==sum(x*(1-Fraction(i,2**b)) for i,x in enumerate(probs[:2**b]))
    weights=[45,45,5,5]
    for k,target in [(1,8730),(2,9700),(4,10000)]:
        sets=list(combinations(range(4),k))
        best=max(sum(w*(97*(i in a or i in b)+3*(i in a and i in b))
                     for i,w in enumerate(weights)) for a,b in product(sets,repeat=2))
        assert best==target
    s=mass(192,129,.3)
    ub=Fraction(45,100)+Fraction(7,10)*s
    assert round(float(s),12)==.000171811253 and round(float(ub),9)==.450120268
    assert ub<=Fraction(450121,10**6) and Fraction(873,1000)-ub>=Fraction(422879,10**6)
    return dict(S=float(s),blind_upper=float(ub),adaptive_lower=.873,gap_pp=87.3-100*float(ub))


def curves():
    for n,p in product((8,16,32,64,128,256,512,1024,2048),(0.10,0.15,0.18,0.20,0.30)):
        h=-p*math.log2(p)-(1-p)*math.log2(1-p)
        s=float(mass(3*n,2*n+1,p))
        t=float(mass(4*n,2*n+1,p))
        # One common region code for each allocated length, iid regions.
        a=float(mass(n,n//2,p,True))
        b=float(mass(n,2*n//3,p,True))
        universal=a*a
        overlap=.97*b*b
        yield dict(n=n,p=p,h=h,S3=s,S4=t,review_upper_unclipped=.45+.7*s,
                   review_upper=min(1.,.45+.7*s),blind_upper=min(.45+.5*t+.2*s,.5+.5*t,1.),
                   universal_lower=universal,blind_lower=max(.45,.5*b*b,universal),
                   noisy_overlap_lower=overlap,noisy_specialization_lower=.873,
                   adaptive_lower=max(universal,overlap,.873),
                   adaptive_upper=min(1.,.873+12*s,.97+4*t))
