"""Independent checks of Theorem 21, including the two-action supplier."""
import csv
from fractions import Fraction as F
from math import lcm
from pathlib import Path
import sys

import sympy as sp

from exact import calc
from oracle import best, canon, combine
from slope import _data, supplier


def save(name, rows):
    with (dest / (name+'.csv')).open('w', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def algebra():
    d, x, w = sp.symbols('d x w', positive=True)
    v = 1+x
    A, B = (d-2)/2, (d-1)/2
    for e in (d, d+1):
        q = d+e+1
        c = sp.cancel((d-v)*(e-v)/(d*(e-v)+e*(d-v)))
        a = 1-1/q
        z = sp.cancel((c+x/q)/(v+c))
        f = sp.cancel(c*(1-z))
        r = sp.cancel(f/z)
        n = sp.cancel(x*(1+a*x)*c.diff(x)+c*((q-1)*c-1))
        assert sp.cancel(q*(c+x/q)**2*r.diff(x)-n)==0
        assert sp.cancel(n.diff(x)-2*a*(q*c+x)*c.diff(x)-x*(1+a*x)*c.diff(x, 2))==0
        assert sp.cancel((v+c)**2*f.diff(x)-v*(1+a*x)*c.diff(x)
                         -c*(a*c-1/q))==0
        assert sp.cancel((v+c)*z.diff(x)-(1-z)*c.diff(x)-1/q+z)==0
        # Numerator and denominator with positive coefficients on d >= 7.
        for expr in (n.subs(x, A), -n.subs(x, B), 2/q-z.subs(x, A),
                     A**2-(q-A)*c.subs(x, A), (q-1)*c.subs(x, 1)-1):
            p, r = sp.cancel(expr.subs(d, w+7)).as_numer_denom()
            assert p.subs(w, 0)*r.subs(w, 0)>0
            for h in (p, r):
                assert min(sp.Poly(h*h.subs(w, 0), w).all_coeffs())>=0
        # v*y >= x/q on x <= (d-1)/2, equivalently d=2x+1+w.
        expr = q*v*f/(e-v)-x
        p, r = sp.cancel(expr.subs(d, 2*x+1+w)).as_numer_denom()
        assert p.subs({x: 1, w: 0})*r.subs({x: 1, w: 0})>0
        for h in (p, r):
            assert min(sp.Poly(h*h.subs({x: 1, w: 0}), x, w).coeffs())>0
    print('Slope derivatives, endpoint signs and atom constraints verified', flush=True)


def source(q, mode, T):
    d = (q-1)//2
    e = q-1-d
    ans = calc(2, q, T/2)
    if mode == 'supplier':
        price, g, z, slope = supplier(d)
        row = [(z, 0)]+[((1-z)/(2*d), j) for j in (1, 2) for _ in range(d)]
        b = price+1
        other = [(F(1, 2*d), 0)]*(2*d+1-b)+[(g/b, 1)]*b
        target = slope*T/2
        if q%2==0:
            row.append((F(0), 0))
            other.append((F(0), 0))
        assert ans['status']=='bounds' and target==ans['lower_bounds']['two_action_supplier']
    else:
        if mode == 'contact':
            assert ans['status'] in ('exact', 'exact_algebraic')
            price = sum(ans['candidate_sources'][0]['root'])/2
            target = ans['upper']
        else:
            price = sum(ans['initial_price' if mode=='initial' else 'peak_price'])/2
            target = ans['lower_bounds'][mode]
        v = 1+price
        c = 1/(d/(d-v)+e/(e-v))
        z = (c+price/q)/(v+c)
        f = c*(1-z)
        row = [(z, 0)]+[(f/(d-v), 1)]*d+[(f/(e-v), 2)]*e
        other = [(F(1, q), 0)]*q
    unit = lcm(*(w.denominator for w, _ in row+other))
    rows = tuple(canon((int(w*unit), a) for w, a in r) for r in (row, other))
    assert all(sum(w for w, _ in r)==unit and len(r)==q for r in rows)
    joint, switch = [combine(rows, cap, 2) for cap in (q, 1)]
    J, S = [best(h, T*unit) for h in (joint, switch)]
    gap = (J-S)/(2*unit)
    assert 0<=gap<=ans['upper'] and target-gap<F(1, 10**53), (mode, q, T, gap, target)
    if mode == 'contact':
        if ans['status']=='exact':
            assert gap==target
        assert abs(gap-target)<F(1, 10**53)
    if mode == 'supplier':
        assert gap==target and J<2*unit
    return dict(q=q, mode=mode, u=T/2, status=ans['status'], joint_vertices=len(joint),
                switch_vertices=len(switch), meets_lower=1, meets_upper=1,
                rational_gap=gap if mode=='supplier' or ans['status']=='exact' else '')


def sources():
    rows = []
    for q in range(15, 21):
        d = (q-1)//2
        e = q-1-d
        for mode in ('supplier', 'initial', 'peak'):
            for T in (F(1, q), F(3, 2*q)):
                rows.append(source(q, mode, T))
        # Test the exact interval at rational prices and at a rational quota.
        for price in [F(d-2, 2)-F(i, 25) for i in range(5)]:
            v = 1+price
            c = 1/(d/(d-v)+e/(e-v))
            Z = (c+price/q)/(v+c)
            assert Z < price/q
            rows.append(source(q, 'contact', Z))
        if q > 15:
            rows.append(source(q, 'contact', F(2, q)))
    save('slope_sources', rows)
    print('Actual joint and switch frontiers on', len(rows), 'source instances', flush=True)


def sweeps():
    rows = []
    for d in [7, 8, 9, 15, 16, 31, 32, 127, 128, 511, 1024, 32767, 2**31-1]:
        for q in (2*d+1, 2*d+2):
            e = q-1-d
            _, _, N, (p, r), (u, w) = _data(q)
            def mass(x):
                v = 1+x
                c = 1/(d/(d-v)+e/(e-v))
                return (c+x/q)/(v+c)
            def derivative(x):
                # Differentiate 1/c, independent of the polynomial constructor.
                a, b = d-1-x, e-1-x
                inv = d/a+e/b
                return (q-1)-inv-x*(1+(q-1)*x/q)*(d/a**2+e/b**2)
            assert derivative(p)>=0>=derivative(r) and mass(u)>=u/q and mass(w)<=w/q
            assert sp.Poly.from_list(N[::-1], sp.Symbol('x')).count_roots(p,r)==1
            assert mass(p)<F(2, q)
            for T, expected in [(mass(p)+F(1, q*10**40), True),
                                (mass(r)-F(1, q*10**40), False)]:
                ans = calc(2, q, T/2)
                assert (ans['status']!='bounds') == expected
            for factor in [F(1, 8), F(1, 2), F(9, 10), F(1), F(2), F(4)]:
                ans = calc(2, q, factor/q)
                assert 0<ans['lower']<=ans['upper']<F(1, 4)
                if factor>=1:
                    assert ans['status']!='bounds'
                limit = factor/8 if factor<=1 else F(1,4)-1/(8*factor)
                err = max(abs(ans[k]-limit) for k in ('lower','upper'))
                if d>=32767:
                    assert err < F(3, q)
                rows.append(dict(q=q, qu=factor, status=ans['status'], limit=limit,
                                 lower_trillionths=int(ans['lower']*10**12),
                                 upper_trillionths=-int((-ans['upper']*10**12)//1),
                                 peak_checked=1, both_sides_checked=1))
    save('slope_scale', rows)
    print('Price-root and scaling checks',len(rows),flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    dest = Path(sys.argv[1])
    dest.mkdir(exist_ok=True, parents=True)
    algebra()
    sources()
    sweeps()
