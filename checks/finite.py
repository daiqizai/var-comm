"""Exact algebraic choices for the terminal band and the two-payload formula.

Only the standard library is needed. Polynomial coefficients in this module
are low degree first. The public certificate uses that ordering as well.
"""
from fractions import Fraction as F
from math import gcd, lcm


def _trim(p):
    p = list(p)
    while p and not p[-1]:
        p.pop()
    return p


def _primitive(p):
    p = _trim(p)
    den = lcm(*(v.denominator for v in p))
    a = [int(v * den) for v in p]
    return [v // gcd(*a) for v in a]


def _derivative(p):
    return _trim(i * a for i, a in enumerate(p) if i)


def _product(p, q):
    a = [0] * (len(p) + len(q) - 1)
    for i, x in enumerate(p):
        for j, y in enumerate(q):
            a[i + j] += x * y
    return _trim(a)


def _subtract(p, q):
    a = list(p) + [0] * max(0, len(q) - len(p))
    for j, v in enumerate(q):
        a[j] -= v
    return _trim(a)


def _value(p, x):
    # Only signs are used. Evaluate denominator^degree * p(x) in integers.
    a, b = x.numerator, x.denominator
    y, scale = 0, 1
    for v in reversed(p):
        y, scale = y * a + v * scale, scale * b
    return y


def _divide(f, g):
    f = list(f)
    q = [0] * (len(f) - len(g) + 1)
    while f and len(f) >= len(g):
        shift = len(f) - len(g)
        q[shift] = F(f[-1], g[-1])
        f = _subtract(f, [0] * shift + [q[shift] * v for v in g])
    return _primitive(q), _primitive(f)


def _sturm(p):
    seq = [p, _derivative(p)]
    while seq[-1]:
        _, rem = _divide(seq[-2], seq[-1])
        seq.append([-v for v in rem])
    return seq[:-1]


def isolate(p, left, right, bits=210):
    """Disjoint isolators for distinct roots in [left,right], including rational endpoints."""
    p = _primitive(p)
    if len(p) < 2:
        return []
    # Remove multiplicities, since signs at a repeated root of the whole chain vanish.
    g = _sturm(p)[-1]
    if len(g) > 1:
        p, rem = _divide(p, g)
        if rem:
            raise ArithmeticError("inexact polynomial gcd")
    seq = _sturm(p)

    def changes(x):
        values = [_value(h, x) for h in seq]
        signs = [v > 0 for v in values if v]
        return sum(i != j for i, j in zip(signs, signs[1:]))

    roots = [(left, left)] if not _value(p, left) else []
    todo = [(left, right, changes(left), changes(right))]
    # Sturm variations count roots in (a,b]. Detect rational roots by the leading coefficient.
    width = F(1, max(1 << bits, 4 * p[-1] ** 2))
    while todo:
        a, b, va, vb = todo.pop()
        if va == vb:
            continue
        if va - vb == 1:
            if not _value(p, b):
                roots.append((b, b))
                continue
            if b - a <= width and _value(p, a):
                x = ((a + b) / 2).limit_denominator(abs(p[-1]))
                roots.append((x, x) if a < x < b and not _value(p, x) else (a, b))
                continue
        mid = (a + b) / 2
        vm = changes(mid)
        todo.extend(((mid, b, vm, vb), (a, mid, va, vm)))
    return roots


def _result(reason, choices):
    # The maximum of the listed algebraic expressions IS the exact
    # representation, even if two value intervals happen to overlap.
    lower = max(x["lower"] for x in choices)
    upper = max(x["upper"] for x in choices)
    return dict(status="exact" if lower == upper else "exact_algebraic",
                lower=lower, upper=upper, reason=reason,
                candidate_sources=[x for x in choices if x["upper"] >= lower])


def terminal(m, S):
    """m W = max (S-r)r(1-r)/(2(2-r)), attained at the unique interior critical point."""
    p = _primitive([2*S, -4*(S+1), S+7, -2])
    (a, b), = isolate(p, F(0), min(S, F(1, 2)))
    return _result("Theorem 14, terminal band", [
        dict(variable="r", polynomial=p, root=[a, b], S=S,
             expression="(S-r)*r*(1-r)/(2*m*(2-r))",
             lower=(S-b)*a*(1-b)/(2*m*(2-a)),
             upper=(S-a)*b*(1-a)/(2*m*(2-b)))])


def initial(d, u):
    """Positive root chi, used for the initial lines for d=4,5."""
    p = _primitive([-(2*d+1)*(d-1), 3*d, 2*d-1])
    (a, b), = isolate(p, F(1), F(d-1, 2))
    return _result("Theorem 15, initial line", [
        dict(variable="chi", polynomial=p, root=[a, b], expression="chi*u",
             lower=a*u, upper=b*u)])


def _stationary(num, den):
    return _primitive(_subtract(_product(_derivative(num), den),
                                _product(num, _derivative(den))))


def two_payloads(d, T):
    """Theorem 15. 1/2 < T=2u < 1. V is the total delivery of the second book."""
    def base(z):
        return (1+(2*d-1)*z)/(2*d-2)

    choices = []
    # On a boundary V = l + k*z, take the derivative of
    # z(1-z)(V-T)/(V(V-z)). Constants independent of z are omitted.
    for branch, l, k in [("floor", F(1, 2*d-2), F(2*d-1, 2*d-2)),
                         ("ceiling", F(1), F(1))]:
        p = _stationary(_product([0, 1, -1], [l-T, k]),
                        _product([l, k], [l, k-1]))
        choices.extend((branch, p, a, b) for a, b in isolate(p, F(1, 2), T))
        for x in (F(1, 2), T):
            choices.append((branch, _primitive([-x, 1]), x, x))
    p = _primitive([T, -2*T, 0, 1])
    choices.extend(("interior", p, a, b) for a, b in isolate(p, F(1, 2), T))

    bounds = []
    for branch, p, a, b in choices:
        # Clip the interior formula to the legal interval. An out-of-range root
        # now evaluates on a boundary and cannot increase the true maximum.
        if branch == "floor":
            lo, hi = base(a), base(b)
        elif branch == "ceiling":
            lo, hi = 1+a, 1+b
        else:
            lo = max(base(a), min(1+a, T/b))
            hi = max(base(b), min(1+b, T/a))
        if hi <= T:
            continue
        # capping V below at T only adds zero-valued points
        lo = max(lo, T)
        den = max(lo-b, (1+a)/(2*d-2))
        bounds.append(dict(branch=branch, variable="z", polynomial=p, root=[a, b],
                           V=[lo, hi], T=T, expression="z*(1-z)*(V-T)/(4*V*(V-z))",
                           lower=a*(1-b)*(lo-T)/(4*hi*(hi-a)),
                           upper=b*(1-a)*(hi-T)/(4*lo*den)))
    return _result("Theorem 15, two-payload maximum", bounds)
