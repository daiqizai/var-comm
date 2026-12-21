MCS = [(2, 120), (2, 193), (2, 308), (2, 449), (2, 602), (4, 378), (4, 490), (4, 616), (6, 466),
       (6, 567), (6, 666), (6, 772), (6, 873)]

import json
from pathlib import Path
from time import perf_counter
from functools import lru_cache
import numpy as np
from scipy.special import ndtr
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parent
X, W = np.polynomial.hermite.hermgauss(9)
X *= np.sqrt(2)
W /= np.sqrt(np.pi)
LN2 = np.log(2.)
DB = np.log(10) / 10


def mimo(gamma):
    """Linear post-MMSE SINRs, last axis indexes spatial layers."""
    g = np.asarray(gamma)
    return np.log2(1 + g).sum(-1), ((1 - (1 + g)**(-2.0)) / LN2**2).sum(-1)


def ppv(db, k, n, offset=0.):
    """Two equal effective layers. k in bits per TB, n in REs."""
    g = np.exp(DB * (db - offset))
    C = (2 / LN2) * np.log1p(g)
    V = (2 / LN2**2) * g * (g + 2) / (1 + g)**2
    return ndtr((k - n * C) / np.sqrt(n * V))


def predict(mu, sigma, k1, n1, k2, n2, offsets=(0., 0., 0.)):
    """Marginals for RV0, accumulated redundancy and standalone second TB."""
    e = ppv(mu + sigma * X, np.array([[k1], [k1], [k2]]), np.array([[n1], [n1 + n2], [n2]]),
            np.asarray(offsets)[:, None])
    return e @ W


def score(y, p):
    return dict(r2=1 - float(np.sum((y - p)**2) / np.sum((y - y.mean())**2)),
                mae=float(abs(y - p).mean()))


def calibrate():
    data = json.loads((ROOT / 'awgn_r1.json').read_text())
    results = []
    ys = []
    ps = []
    shared = []
    heldout = []
    for m in range(len(MCS)):
        curves = []
        for row in data[2 * m:2 * m + 2]:
            assert row['m'] == m
            x, y = np.array([(r['db'], r['errors'] / r['trials']) for r in row['curve']]).T
            curves.append((x, y, row['k'], row['n']))

        def fit(group):

            def loss(d):
                return sum(np.sum((ppv(x, k, n, d) - y)**2) for x, y, k, n in group)

            # Saturated PPV tails can fool a single bounded search.
            center = min(np.linspace(-8, 12, 201), key=loss)
            return float(
                minimize_scalar(loss, bounds=(center - .1, center + .1), method='bounded').x)

        d = fit(curves)
        for ir, (x, y, k, n) in enumerate(curves):
            off = fit([curves[ir]])
            p = ppv(x, k, n, off)
            for i in range(len(x)):
                mask = np.arange(len(x)) != i
                loo = fit([(x[mask], y[mask], k, n)])
                heldout.append(ppv(x[i], k, n, loo))
            ys.extend(y)
            ps.extend(p)
            shared.extend(ppv(x, k, n, d))
            results.append(dict(m=m, ir=bool(ir), offset_db=off, shared_db=d, **score(y, p)))
    return dict(curves=results,
                by_rv=score(np.array(ys), np.array(ps)),
                shared=score(np.array(ys), np.array(shared)),
                leave_one_snr_out=score(np.array(ys), np.array(heldout)))


@lru_cache(None)
def offsets():
    d = json.loads((ROOT / 'fbl_theory_r1.json').read_text())['awgn']['curves']
    return np.array([a['offset_db'] for a in d]).reshape(-1, 2)


def source_fit():
    rows = [
        r for r in json.loads((ROOT / 'source_cal_r1.json').read_text())['rows']
        if r['type'] == 'P' and r['idx'] == 0
    ]
    # Local exponential approximation to the low/middle operating region.
    pts = []
    for q in (0, 12, 24, 36):
        sample = [r for r in rows if r['qp'] == q]
        gm = lambda k: np.exp(np.log([r[k] for r in sample]).mean())
        pts.append(
            dict(q=q,
                 B=8 * (gm('mono_bytes') - 4),
                 D=gm('full_mse'),
                 hold=gm('hold_mse'),
                 base=gm('base_map_mse'),
                 theta=np.mean([(r['base_bytes'] - 4) / (r['base_bytes'] + r['detail_bytes'] - 8)
                                for r in sample])))
    x = np.array([p['B'] for p in pts])
    y = np.log2([p['D'] for p in pts])
    slope, intercept = np.polyfit(x, y, 1)
    return dict(D0=2**intercept, beta=-slope, log_fit=score(y, slope * x + intercept), points=pts)


def grid(src, cal, order=1536):
    # Continuous grants, fixed common expected charge N, common peak 2N.
    # Parameterize the equality constraint by u = n1/N, solve n2 exactly.
    N = 1008.
    point = src['points'][2]
    B = point['B']
    m = int(np.argmin([abs(2 * q * r / 1024 - (B + 32) / N) for q, r in MCS]))
    d0, d12 = [a['offset_db'] for a in cal['curves'] if a['m'] == m]
    logF = np.log(src['D0']) - LN2 * src['beta'] * B
    logH = np.log(point['hold'])
    U = np.linspace(.25, 1, 151)[:, None]
    n1 = N * U
    from scipy.special import roots_legendre
    z, w = roots_legendre(order)
    z *= 9
    w *= np.exp(-.5 * z * z)
    w /= w.sum()
    rows = []
    quadrature = []

    def entry(hold, cost, eta, charge):
        return dict(hold=float(hold), logD=float(cost), eta=float(eta), charge=float(charge))

    for mu in range(19):
        for sigma in [0., .1, *np.arange(.25, 6.01, .25)]:
            g = mu + sigma * z
            mono = ppv(g, B + 32, N, d0) @ w
            quadrature.append(abs(mono - ppv(mu + sigma * X, B + 32, N, d0) @ W))
            single = entry(mono, logF + (logH - logF) * mono, 1, N)
            # At fixed eta, solve charge(n1)=N. Bracket the largest
            # crossing on a fine mesh because the IR charge need not be monotone.
            ratio = (1 / np.array([.67, .75, .80]) - 1)[:, None]
            mesh = np.linspace(N * .65, N, 141)
            p1 = ppv(g, B + 32, mesh[:, None], d0) @ w
            residual = mesh * (1 + ratio * p1) - N
            ix = np.max(np.where(residual <= 0, np.arange(len(mesh)), -1), axis=1)
            lo = mesh[ix, None]
            hi = np.minimum(N, lo + mesh[1] - mesh[0])
            for _ in range(39):
                mid = .5 * (lo + hi)
                err = ppv(g, B + 32, mid, d0) @ w
                under = mid * (1 + ratio * err[:, None]) <= N
                lo, hi = np.where(under, mid, lo), np.where(under, hi, mid)
            first = ppv(g, B + 32, lo, d0)
            total = lo * (1 + ratio)
            fail = np.minimum(first, ppv(g, B + 32, total, d12)) @ w
            i = np.argmin(fail)
            ir = entry(fail[i], logF + (logH - logF) * fail[i], lo[i, 0] / total[i, 0],
                       lo[i, 0] + (first[i] @ w) * (total[i, 0] - lo[i, 0]))

            def plh(theta):
                logB = np.log(src['D0']) - LN2 * src['beta'] * theta * B
                e = ppv(g, theta * B + 32, n1, d0)
                prob = (1 - e) @ w
                n2 = (N - n1[:, 0]) / np.maximum(1e-300, prob)
                total = n1[:, 0] + n2
                eta = n1[:, 0] / total
                valid = (total <= 2 * N + 1e-8) & (eta >= .5) & (
                    n2 * 12 >= (1 - theta) * B + 64) & (n1[:, 0] * 12 >= theta * B + 32)
                if not valid.any(): return None
                detail = ppv(g, (1 - theta) * B + 64, np.clip(n2, 1, 2 * N)[:, None], d0)
                hold = e @ w
                base = ((1 - e) * detail) @ w
                cost = logF + hold * (logH - logF) + base * (logB - logF)
                j = np.argmin(np.where(valid, cost, np.inf))
                return entry(hold[j], cost[j], eta[j], n1[j, 0] + prob[j] * n2[j])

            p = plh(point['theta'])
            etas = [a and a['eta'] for a in (plh(.5), p, plh(.75))]
            win = bool(p and ir
                       and all(p[k] < min(ir[k], single[k]) - 1e-10 for k in ('hold', 'logD')))
            rows.append(
                dict(mu=mu, sigma=sigma, single=single, ir=ir, plh=p, etas=etas, dominates=win))
    summaries = []
    for mu in range(19):
        r = [a for a in rows if a['mu'] == mu and a['sigma'] > 0]
        wins = [a['sigma'] for a in r if a['dominates']]
        tail = [a['sigma'] for i, a in enumerate(r) if all(v['dominates'] for v in r[i:])]
        summaries.append(dict(mu=mu, wins=wins, first_sustained=min(tail, default=None)))
    return dict(N=N,
                peak=2 * N,
                m=m,
                gh9_full_bler_mean_abs_error=np.mean(quadrature),
                gh9_full_bler_max_abs_error=max(quadrature),
                theta=point['theta'],
                B=B,
                points=rows,
                summary=summaries,
                monotonicity_violations=sum(
                    None not in a['etas'] and min(np.diff(a['etas'])) < -1e-8 for a in rows),
                max_charge_error=max(
                    abs(a[k]['charge'] - N) for a in rows for k in ('single', 'ir', 'plh') if a[k]))


def run():
    cal = calibrate()
    src = source_fit()
    start = perf_counter()
    for i in range(10000):
        predict(8., 2., 2048, 756, 512, 252, (1., 1., 1.))
    ms = (perf_counter() - start) / 10
    print(cal['shared'], cal['by_rv'], ms, src, flush=True)
    g = grid(src, cal)
    print(g['max_charge_error'], g['monotonicity_violations'], flush=True)
    out = dict(protocol=dict(
        layer_count=2,
        awgn_n1=756,
        awgn_n2=252,
        rv=[0, 2],
        awgn_decoder='layered NMS 0.75, 24 iterations',
        snr_units='dB per layer',
        reference_integration='1536-point Gauss-Legendre on [-9,9] standard deviations',
        eta_theta_order=[.5, g['theta'], .75],
        objective='myopic expected log RGB8 MSE with common expected charge'),
               mcs=MCS,
               awgn=cal,
               source=src,
               gh9_mean_ms=ms,
               grid=g)
    (ROOT / 'fbl_theory_r1.json'
     ).write_text(json.dumps(out, indent=2, allow_nan=False, default=lambda a: a.item()) + '\n')


if __name__ == '__main__':
    run()
