"""Exact mixture flow. The first coordinate is x and the second is y."""
import guard
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.special import expit

P = json.loads((guard.ROOT / "protocol.json").read_text())
GRID = np.array(P["grid"])
ARMS = np.array(P["arms"])
PRIOR = -np.log(9.)


def rng(namespace):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([902, namespace])))


def sources(split):
    n, ns = P[split]
    g = rng(ns)
    f = np.where(g.random(n) < .1, 1, -1)
    h = np.where(g.random(n) < .5, 1, -1)
    return f, h, g.standard_normal((n, 2))


def initial(data, c):
    f, h, z = data
    return f*(1+c*h) + 1.5*z[:, 0], h + 1.5*z[:, 1]


def logits(x, y, s, c):
    # log weight ratios within each F for H=+1 over H=-1
    base = (2/s**2)*(y-c)
    shift = (2*c/s**2)*x
    return base+shift, base-shift


def odds(x, y, s, c):
    if not c:
        return PRIOR + (2/s**2)*x
    plus, minus = logits(x, y, s, c)
    return (PRIOR + (2*(1-c)/s**2)*x
            + np.logaddexp(0., plus) - np.logaddexp(0., minus))


def mean(x, y, s, c):
    if not c:
        return np.tanh(.5*PRIOR + x/s**2), np.tanh(y/s**2)
    # Condition on H first. Weight its two possibilities by marginal likelihood.
    lo = (1-c)/s**2*x
    hi = (1+c)/s**2*x
    log_h = (2/s**2)*(y-c) - (hi-lo) + (
        np.logaddexp(0., PRIOR+2*hi) - np.logaddexp(0., PRIOR+2*lo))
    w = expit(log_h)
    mx = (1-w)*(1-c)*np.tanh(.5*PRIOR+lo) + w*(1+c)*np.tanh(.5*PRIOR+hi)
    return mx, 2*w-1


def score(x, y, s, c):
    a, b = mean(x, y, s, c)
    return (a-x)/s**2, (b-y)/s**2


def integrate(state, segment, mult, c):
    x, y = state
    start, end = P["sigma"][segment:segment+2]
    n = mult*P["steps"][segment]
    h = (end-start)/n
    for j in range(n):
        s = start + j*h
        u, v = score(x, y, s, c)
        mid = s + h/2
        u, v = score(x - h*s/2*u, y - h*s/2*v, mid, c)
        x, y = x - h*mid*u, y - h*mid*v
    return x, y


def pulse(state, s, d, c, calibrated, checks):
    x, y = state
    if not d:
        return state
    old = odds(x, y, s, c)
    if not calibrated:
        new = x+d
    else:
        # Everywhere 2(1-c)/s² <= d ell/dx <= 2(1+c)/s².
        target = old+d
        edge = x + d*s*s/(1-c)
        lo, hi = np.minimum(x, edge), np.maximum(x, edge)
        a, b = odds(lo, y, s, c), odds(hi, y, s, c)
        assert np.all((a < target) & (target < b))
        for _ in range(47):
            mid = (lo+hi)/2
            val = odds(mid, y, s, c)
            assert np.all((val >= a-1e-12) & (val <= b+1e-12))
            left = val < target
            lo, hi = np.where(left, mid, lo), np.where(left, hi, mid)
            a, b = np.where(left, val, a), np.where(left, b, val)
        new = (lo+hi)/2
        width = np.max(hi-lo)
        residual = np.max(np.abs(odds(new, y, s, c)-old-d))
        assert width < 1e-12 and residual < 1e-11 and np.all((new-x)*d > 0)
        checks.append((x.size, width, residual))
    return new, y


def simulate(data, condition, mult):
    c, calibrated = P["conditions"][condition]
    first = integrate(initial(data, c), 0, mult, c)
    zero = integrate(first, 1, mult, c)
    base = odds(*integrate(zero, 2, mult, c), .2, c)

    def at(d):
        checks = []
        prefixes = {0: zero}
        evidence = []
        for sign in (1, -1):
            kicked = pulse(first, 1., sign*d, c, calibrated, checks)
            prefixes[sign] = integrate(kicked, 1, mult, c)
            evidence.append(np.abs(odds(*kicked, 1., c)-odds(*first, 1., c)).mean())
        out = []
        for a, b in ARMS[:-1]:
            state = pulse(prefixes[a], .4, b*d, c, calibrated, checks)
            if b:
                evidence.append(np.abs(odds(*state, .4, c)-odds(*prefixes[a], .4, c)).mean())
            out.append(odds(*integrate(state, 2, mult, c), .2, c))
        return np.stack(out+[base]), checks, [np.mean(evidence[:2]), np.mean(evidence[2:])]

    # Exact reuse of identical deterministic paths, with 128 or 256 evaluations
    # along each complete trajectory including the common prefix.
    with ThreadPoolExecutor(max_workers=7) as pool:
        arrays, records, evidence = zip(*pool.map(at, GRID))
    result = np.stack(arrays)
    assert np.isfinite(result).all()
    checks = np.array(sum(records, [])) if calibrated else np.zeros((1, 3))
    return result, dict(bisections=int(checks[:, 0].sum()), width=checks[:, 1].max(),
                        residual=checks[:, 2].max(), mean_abs_evidence=evidence)
