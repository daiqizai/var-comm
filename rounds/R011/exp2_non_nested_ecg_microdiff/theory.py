"""Rational integration and an independent, boundary-corrected midpoint grid."""
from fractions import Fraction as F
from math import log2

import numpy as np

Q3 = (F(1, 3), F(2, 3))
Q4 = (F(1, 4), F(1, 2), F(3, 4))
NEST = (F(1, 6), *Q3)
GRID = 10**6


def mse(cuts):
    return sum((b-a)**3 for a, b in zip((0, *cuts), (*cuts, 1))) / 12


def joint(d, cuts):
    x = (0, *(b+d for b in Q3), 1)  # saturation includes Z-D outside [0,1]
    y = (0, *cuts, 1)
    return [[max(F(0), min(b, h)-max(a, l)) for l, h in zip(y, y[1:])]
            for a, b in zip(x, x[1:])]


def grid_errors(d, cuts, matrix):
    # Run-length count grid midpoints, then split the few bins containing jumps.
    x = np.array(Q3, float) + float(d)
    y = np.array(cuts, float)
    jumps = np.union1d(x, y)
    edges = np.unique(np.r_[0, np.ceil(GRID*jumps-.5).astype(int), GRID])
    z = (edges[:-1] + .5) / GRID
    hist = np.zeros_like(matrix, dtype=float)
    np.add.at(hist, (x.searchsorted(z, 'right'), y.searchsorted(z, 'right')), np.diff(edges))
    actual = np.array(matrix, float)
    raw = np.max(abs(hist/GRID-actual))
    for k in np.unique(np.floor(GRID*jumps).astype(int)):
        a, b = k/GRID, (k+1)/GRID
        mid = (k+.5)/GRID
        hist[x.searchsorted(mid, 'right'), y.searchsorted(mid, 'right')] -= 1
        parts = np.r_[a, jumps[(a < jumps) & (jumps < b)], b]
        z = (parts[1:]+parts[:-1])/2
        np.add.at(hist, (x.searchsorted(z, 'right'), y.searchsorted(z, 'right')),
                  GRID*np.diff(parts))
    corrected = np.max(abs(hist/GRID-actual))
    assert corrected < 1e-12
    return float(raw), float(corrected)


def risks(delta, cuts):
    matrices = [joint(d, cuts) for d in (0, delta, -delta)]
    errors = [grid_errors(d, cuts, mat) for d, mat in zip((0, delta, -delta), matrices)]
    for mat in matrices:
        assert sum(map(sum, mat)) == 1
    p0, pp, pm = [np.array(m, object) for m in matrices]
    p1 = (pp+pm)/2
    risk, mmse, mi = F(0), delta**2/2, 0.
    for u, v, w in zip(p0.flat, p1.flat, (pp-pm).flat):
        if u+v:
            risk += min(u, v)/2
            mmse -= (delta*w/4)**2 / ((u+v)/2)
            for p in (u, v):
                if p:
                    mi += float(p)/2*log2(2*p/(u+v))
    row = dict(risk=float(risk), mmse=float(mmse), mi_bits=mi,
               risk_exact=str(risk), mmse_exact=str(mmse), identical=bool(np.array_equal(p0, p1)),
               P_0_plus_minus=[[[str(q) for q in line] for line in m] for m in matrices],
               midpoint_max_error=max(e[0] for e in errors),
               corrected_max_error=max(e[1] for e in errors))
    return risk, mmse, row


def certificate():
    assert [mse(q) for q in (Q3, Q4, NEST)] == [F(1,108), F(1,192), F(1,144)]
    rows = []
    for delta in [F(k, 200) for k in range(1, 41)] + [F(1, 12)]:
        r, m, a = risks(delta, Q3)
        s, n, b = risks(delta, Q4)
        t, o, c = risks(delta, NEST)
        assert r == F(1, 2)-delta and m == delta**2/2-delta**3-delta**4/(8*(F(1,3)-delta/4))
        assert t <= r and o <= m
        if delta <= F(1, 12):
            assert b['identical'] and abs(b['mi_bits']) < 1e-15
            assert s == F(1, 2) > r and n == delta**2/2-9*delta**4 > m
        else:
            assert not b['identical'] and b['mi_bits'] > 0
        rows.append(dict(delta=float(delta), q33=a, q34=b, nested=c))
    slide = []
    for k in range(101):
        lam = F(k, 100)
        cuts = tuple(a*(1-lam)+b*lam for a, b in zip(Q4, NEST))
        _, _, row = risks(F(1, 20), cuts)
        slide.append(dict(lambda_value=float(lam), cuts=list(map(str, cuts)),
                          node2_mse=float(mse(cuts)), **row))
    identities = {
        'R33': '1/2 - delta for 0 < delta < 1/3',
        'D33': 'delta^2/2 - delta^3 - delta^4/(8*(1/3-delta/4)) for 0 < delta < 1/3',
        'small_regime': '0 < delta <= 1/12',
        'R34_small': '1/2', 'MI34_small_bits': 0, 'D34_small': 'delta^2/2 - 9 delta^4',
        'proof': 'Each moving Q3 cut stays in its own Q4 bin. The joint masses '
                 'are affine in the shift, so averaging opposite shifts gives P0. '
                 'Four cells have nonzero signed first moments of magnitude delta^2/2, '
                 'with probabilities 1/12,1/6,1/6,1/12. D34-D33 is at least '
                 'delta^3*(1-9*delta)>0 in this regime. Merging the first two nested '
                 'cells recovers Q3 for any shift, so both Bayes risks can only decrease.'
    }
    return dict(identities=identities, single_mse_exact=['1/108','1/192','1/144'], reduction_pct=[0,43.75,25],
                correction='Nested widths 1/6,1/6,1/3,1/3 imply 1/144, not 7/972. '
                           'Opportunity cost 18.75 percentage points of Q3 MSE.',
                grid_bins=GRID, grid='Midpoints with fractional integration of jump bins',
                sweep=rows[:-1], boundary=rows[-1], highlights=[rows[9], rows[16]],
                slide_delta=0.05, slide=slide)
