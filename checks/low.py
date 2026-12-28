"""Two payloads at low quotas for 12, 13 or 14 records (Theorem 20).

The caller has checked 0 < T = 2u < chi/q. Each piece is an interval of
prices with the coefficients of the numerator and denominator of z(lambda),
constant first. The second piece at q=14 accounts for a switch that keeps
the more massive cell while declaring an extra letter from that same cell.
"""
from fractions import Fraction as F
from functools import lru_cache

if __package__:
    from .finite import _primitive, _result, _subtract, isolate
else:
    from finite import _primitive, _result, _subtract, isolate


PIECES = {
    12: [(F(163, 100), F(2), [240, -59, 1], [828, 348, -120])],
    13: [(F(87, 50), F(5, 2), [65, -1], [221, 143])],
    14: [(F(46, 25), F(5, 2), [420, -83, 1], [1414, 658, -168]),
         (F(5, 2), F(27, 10), [70, -3], [224, 140])],
}


@lru_cache(maxsize=3)
def _initial_root(q):
    left, _, num, den = PIECES[q][0]
    # At the central contact q*z(chi) = chi.
    poly = _primitive(_subtract([q*x for x in num], [0] + den))
    (a, b), = isolate(poly, left, left + F(1, 100))
    return tuple(poly), a, b


def low_pair(q, T):
    poly, a, b = _initial_root(q)
    options = [dict(branch='initial', variable='chi', polynomial=list(poly),
                    root=[a, b], T=T, expression='chi*T/2',
                    lower=a*T/2, upper=b*T/2)]
    t = F(1, q)
    if T > t:
        # On each piece z decreases, so any contact with T < chi/q
        # has lambda > chi. At a shared endpoint keep a single copy.
        for left, right, num, den in PIECES[q]:
            p = _primitive(_subtract(num, [T*x for x in den]))
            for l, r in isolate(p, left, right):
                if l == left and left == F(5, 2):
                    continue
                options.append(dict(branch='contact', variable='lambda', polynomial=p,
                    root=[l, r], T=T, z=T, expression='(T+lambda*(T-1/q))/2',
                    lower=(T+l*(T-t))/2, upper=(T+r*(T-t))/2))
    return _result('Theorem 20, low quotas for 12 to 14 records', options)
