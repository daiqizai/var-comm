import guard
from fractions import Fraction as F
from itertools import combinations, product
from math import comb
from common import gf, parity, BITS, dump


def miniature(b, k):
    m = 1 << b
    q = F(1, m)
    # Exact binomial bucket masses. E[min(X,Y)] = sum Pr(X>=i)^2.
    pmf = [comb(k, i)*q**i*(1-q)**(k-i) for i in range(k+1)]
    loss = sum(sum(pmf[i:])**2 for i in range(1, k+1))*F(m, 2*k)
    assert loss == F(m, 2*k)*sum(min(i, j)*p*r for i,p in enumerate(pmf)
                                 for j,r in enumerate(pmf))
    return 1-q/2, 1-loss


def skew():
    # Enumerate all 4^6 syntax tag tables on two identical class mass profiles.
    masses = [498, 1, 1]*2
    loss = 0
    for table in product(range(4), repeat=6):
        counts = [[0]*4 for _ in range(2)]
        for i,t in enumerate(table):
            counts[i//3][t] += masses[i]
        loss += sum(map(min, *counts))
    return F(7, 8) - (1 - F(loss, 1000*4**6))


def exhaustive():
    total = 0
    for i,j in combinations(range(8), 2):
        p = list(range(8))
        p[i] = p[j] = 0
        known = parity(p)
        inv = next(a for a in range(1,16) if gf(a, (i+1) ^ (j+1)) == 1)
        for x,y in product(range(16), repeat=2):
            p[i],p[j] = x,y
            s = (parity(p) ^ known) & 255
            u,v = s & 15, s >> 4
            second = gf(inv, v ^ gf(i+1, u))
            assert (u ^ second, second) == (x,y)
            total += 1
    assert total == 7168
    return total


def results():
    rows = []
    for b,k in product(BITS, (1,2,8)):
        e,s = miniature(b,k)
        rows.append(dict(b=b,k=k,outcome=float(e),syntax=float(s),gain_pp=float(100*(e-s)),
                         exact_gain=str(e-s)))
        assert (k != 1 or e == s)
    return dict(miniature=rows,skew_gain_pp=float(100*skew()),mds_passed=exhaustive())


if __name__ == '__main__':
    result = results()
    dump('stage_a_summary', result)
    print(result)
