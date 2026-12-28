"""Theorem 21. Two payloads, q >= 15, T = 2u below the central contact."""
from fractions import Fraction as F
from functools import lru_cache

if __package__:
    from .even import X, _at_root
    from .finite import _primitive, _result, isolate
else:
    from even import X, _at_root
    from finite import _primitive, _result, isolate


@lru_cache(maxsize=64)
def _data(q):
    d = (q-1)//2
    e = q-1-d
    left, right = F(d-2, 2), F(d-1, 2)
    if d == e:
        num, den = d-1-X, X*0+2*d
    else:
        l, r = d-1-X, e-1-X
        num, den = l*r, d*r+e*l
    # c = num/den. The sign of the derivative of the ratio is the sign of N.
    deriv = num.derivative()*den - num*den.derivative()
    N = _primitive(X*(1+F(q-1, q)*X)*deriv + num*((q-1)*num-den))
    chi = _primitive((q-X)*num-X*X*den)
    (cmin, cmax), = isolate(chi, F(1), left)
    (pmin, pmax), = isolate(N, left, right)
    return num, den, N, (pmin, pmax), (cmin, cmax)


def _c(q, x):
    d = (q-1)//2
    e = q-1-d
    return 1/(d/(d-1-x)+e/(e-1-x))


def _mass(q, x):
    c = _c(q, x)
    return (c+x/q)/(1+x+c)


def supplier(d):
    """Integer price, two action groups on the second row, odd core of 2d+1 records."""
    l = (d-2)//2
    g = F(l, 2*d)
    c = F(d-1-l, 2*d)
    z = (c+g)/(1+l+c)
    return l, g, z, c*(1-z)/z


def larger_pair(q, T):
    num, den, N, peak, chi = _data(q)
    d, t = (q-1)//2, F(1, q)
    pmin, pmax = peak
    # Z is decreasing. Check N at the algebraic contact to decide the branch
    # exactly, even if T is arbitrarily close to Z(peak).
    bounds = {'initial': chi[0]*T/2}
    if T >= _mass(q, F(d-1, 2)):
        poly = _primitive(num*(1-T) - den*(T+X*(T-t)))
        (a, b), = isolate(poly, F(1), F(d-1, 2))
        candidate = dict(variable='lambda', polynomial=poly, root=[a, b], T=T, z=T,
                         expression='(T+lambda*(T-1/q))/2',
                         lower=(T+a*(T-t))/2, upper=(T+b*(T-t))/2)
        if _at_root(poly, a, b, [N], []) is not None:
            return _result('Theorem 21, low-quota contact', [candidate])
        bounds['contact'] = candidate['lower']
    # Below the exact interval, the peak source can overdeliver.
    bounds['peak'] = (_mass(q, pmax) + (pmin if T >= t else pmax)*(T-t))/2
    _, _, z, slope = supplier(d)
    if T <= z:
        bounds['two_action_supplier'] = slope*T/2
    c = _c(q, pmin)
    upper = c*(1+(1-t)*pmax)/(c+t*pmin)*T/2
    lower = max(bounds.values())
    assert 0 < lower <= upper
    return dict(status='bounds', lower=lower, upper=upper, candidate_sources=[],
                reason='Theorem 21, below the exact low-quota interval',
                lower_bounds=bounds, peak_price=list(peak), peak_polynomial=N,
                initial_price=list(chi))
