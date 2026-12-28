"""Exact sign certificates and independent codebook checks for Theorem 20."""
import csv
from fractions import Fraction as F
from math import comb, lcm
from pathlib import Path
import sys

import sympy as sp

from exact import calc
from oracle import best, canon, combine

PRICE = sp.Symbol('x')
INTERVALS = {12: (F(163, 100), F(2)), 13: (F(87, 50), F(5, 2)),
             14: (F(46, 25), F(27, 10))}


def save(name, rows):
    with (dest / (name + '.csv')).open('w', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def harmonic(n, x):
    a, b = n // 2, n - n // 2
    return (a-1-x)*(b-1-x) / (a*(b-1-x)+b*(a-1-x))


def bernstein(poly, left, right):
    """Coefficients on [left,right] via the power basis on [0,1]."""
    a = sp.Poly(poly, PRICE).all_coeffs()[::-1]
    r = len(a)-1
    w = right-left
    terms = [sum(a[j]*comb(j, k)*left**(j-k)*w**k for j in range(k, r+1))
             for k in range(r+1)]
    return [sum(terms[j]*F(comb(k, j), comb(r, j)) for j in range(k+1))
            for k in range(r+1)]


def algebra():
    records = []
    x, v = PRICE, 1+PRICE
    for q, (lo, limit) in INTERVALS.items():
        d = (q-1)//2
        e = q-1-d
        def positive(tag, expr, left, right, parts=1):
            p, r = sp.cancel(expr).as_numer_denom()
            if r.subs(x, (left+right)/2) < 0:
                p, r = -p, -r
            for i in range(parts):
                a = left+(right-left)*F(i, parts)
                b = left+(right-left)*F(i+1, parts)
                num = bernstein(p, a, b)
                den = bernstein(r, a, b)
                assert min(num)>0 and min(den)>0, (q, tag, a, b, num, den)
                records.append(dict(q=q, test=tag, left=a, right=b, num_degree=len(num)-1,
                                    den_degree=len(den)-1, min_num=min(num), min_den=min(den)))
        chi_eq = (q-x)*harmonic(q-1, x)-x*x
        assert chi_eq.subs(x, lo)>0 and chi_eq.subs(x, lo+F(1, 100))<0
        assert lo+F(1, 100) < F(d-1, 2)
        for n, b, left, tag in [(q-1, 0, limit, 'price'), (q-2, 0, lo, 'active'),
                                (q-1, 2, lo, 'supplier')]:
            g = lo*x-harmonic(n, x)*((v-lo)*(q-b/v)-x)
            positive(tag, g, left, F(n//2-1), 8)
        pieces = [(harmonic(q-1, x), lo, min(F(d-1, 2), limit))]
        if q == 14:
            pieces.append(((d-v)/(2*d-1), F(5, 2), limit))
        for c, left, right in pieces:
            z = sp.cancel((c+x/q)/(v+c))
            f = sp.cancel(c*(1-z))
            small = f/(d-v)
            other = 1-z-d*small
            assert sp.cancel(f-(v*z-x/q)) == 0
            if left == F(5, 2):
                assert z.subs(x, left) == F(125, 1148)
                assert sp.cancel(other-f-x*small) == 0
                pivot = F(21, 200)
                assert z.subs(x, right) < pivot
                assert z.subs(x, left) + (left-lo)*pivot < left/q
                assert z.diff(x).subs(x, left) + pivot > F(1, q)
            else:
                assert sp.cancel(other-f-v*other/e) == 0
            for tag, g in [('decreasing declaration', -z.diff(x)), ('convex', z.diff(x, 2)),
                           ('decreasing reward', -f.diff(x)), ('atom order', z-small),
                           ('supplier comparison', other-v*z), ('light choice', other-v*small)]:
                positive(tag, g, left, right)
            assert z.subs(x, right)>F(1, q)
    save('low_signs', records)
    print('Exact interval sign certificates', len(records), flush=True)


def law(q, price):
    """Use actual group sizes and the active edit constraints, independent of low.py."""
    d = (q-1)//2
    e = q-1-d
    v = 1+price
    c = min(harmonic(q-1, price), (d-v)/(2*d-1))
    z = (c+price/q)/(v+c)
    x = c*(1-z)/(d-v)
    y = (1-z-d*x)/e
    assert z>x>=y>0
    return z, [(z, 0)]+[(x, 1)]*d+[(y, 2)]*e


def sources():
    records = []
    tol = F(1, 10**53)
    for q, (left, right) in INTERVALS.items():
        # Check both sides of the changes of branch and the q=14 kink.
        quotas = {F(i, 1000) for i in range(99, 136)}
        quotas.update((F(1, 50), F(1, q), F(3, 40), F(125, 1148), F(1, 10**6)))
        for p in (F(7, 4), F(2), F(9, 4), F(5, 2), F(13, 5)):
            if left+F(1, 100) < p <= right:
                quotas.add(law(q, p)[0])
        grid = []
        for i in range(201):
            price = left + (right-left)*F(i, 200)
            z, _ = law(q, price)
            if price/q >= z:
                grid.append((price, z))
        for T in sorted(quotas):
            ans = calc(2, q, T/2)
            if not ans['reason'].startswith('Theorem 20'):
                # The central formula takes over at chi/q.
                assert (q-T*q)*harmonic(q-1, q*T) <= (q*T)**2
                continue
            assert ans['status'] in ('exact', 'exact_algebraic')
            chosen = ans['candidate_sources'][0]
            poly = sp.Poly.from_list(chosen['polynomial'][::-1], PRICE)
            assert poly.count_roots(*chosen['root'])==1
            price = sum(chosen['root'])/2
            z, row = law(q, price)
            other = [(F(1, q), 0)]*q
            unit = lcm(*(w.denominator for w, _ in row+other))
            rows = tuple(canon((int(w*unit), a) for w, a in r) for r in (row, other))
            joint, switch = [combine(rows, cap, 2) for cap in (q, 1)]
            scores = [best(h, T*unit) for h in (joint, switch)]
            gap = (scores[0]-scores[1])/(2*unit)
            assert 0 <= 1-scores[0]/(2*unit) < tol
            assert gap<=ans['upper'] and ans['upper']-gap < tol
            assert ans['upper']-ans['lower'] < tol
            if ans['status']=='exact':
                assert ans['upper']==gap
            for p, mass in grid:
                assert p*(min(mass, T)-F(1, q))+mass <= 2*ans['upper']
            records.append(dict(q=q, u=T/2, branch=chosen['branch'], status=ans['status'],
                                joint_vertices=len(joint), switch_vertices=len(switch),
                                matching_53_places=1, grid=len(grid),
                                rational_gap=gap if ans['status']=='exact' else ''))
    save('low_sources', records)
    print('Independent low-quota sources', len(records), 'grid comparisons',
          sum(r['grid'] for r in records), flush=True)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    dest = Path(sys.argv[1])
    dest.mkdir(exist_ok=True, parents=True)
    algebra()
    sources()
