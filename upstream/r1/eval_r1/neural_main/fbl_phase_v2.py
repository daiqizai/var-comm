"""Equal expected data charge. Keep the frozen Theorem 1 continuous-source experiment."""
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.special import roots_legendre
from neural_r1.fbl_theory import ROOT, MCS, LN2, ppv, offsets, source_fit

X, W = np.polynomial.hermite.hermgauss(15)
X *= np.sqrt(2)
W /= np.sqrt(np.pi)


def failure(g, bits, first, total, d0, d12):
    e = ppv(g, bits, first, d0)
    return e, np.minimum(e, ppv(g, bits, total, d12))


def outcomes(e, combined, detail, weights=W, eco=False):
    """Last axis is the shared SINR. The clean NACK branch always attempts rescue."""
    h = combined @ weights
    f = np.zeros_like(h) if eco else ((1-e)*(1-detail)) @ weights
    b = ((e-combined) + (1-e)*(1 if eco else detail)) @ weights
    return h, b, f


def predict(mu, sigma, k, n1, kd, n2, m, md):
    g = mu + sigma*X
    e, a = failure(g, k, n1, n1+n2, *offsets()[m])
    return outcomes(e, a, ppv(g, kd, n2, offsets()[md, 0]))


def reference(order=1536):
    z, w = roots_legendre(order)
    z *= 9
    w *= np.exp(-.5*z*z)
    return z, w/w.sum()


def grid(src, order=1536):
    N = 1008.
    p = src['points'][2]
    B, theta = p['B'], p['theta']
    m = int(np.argmin([abs(2*q*r/1024 - (B+32)/N) for q, r in MCS]))
    d0, d12 = offsets()[m]
    logF = np.log(src['D0']) - LN2*src['beta']*B
    A = np.log(p['hold']) - logF
    z, w = reference(order)
    rows, errors = [], []
    ratios = (1/np.array([.67, .75, .80])-1)[:, None]
    mesh = np.linspace(.65*N, N, 141)
    # Preserve the original 0.005 eta mesh, separate 32/64 bit framing costs.
    splits = np.arange(100, 200)[:, None]/200
    n1, n2 = N*splits, N*(1-splits)
    for mu in range(19):
        for sigma in [0., .1, *np.arange(.25, 6.01, .25)]:
            g = mu + sigma*z
            mono = ppv(g, B+32, N, d0) @ w
            errors.append(abs(mono-ppv(mu+sigma*X, B+32, N, d0) @ W))

            def entry(h, b, L, eta, peak, charge, first):
                return dict(hold=h, base=b, full=max(0., 1-h-b), logD=logF+h*A+b*L,
                            excess=h*A+b*L, eta=eta, peak=peak, charge=charge, first_bler=first)

            single = entry(mono, 0., 0., 1., N, N, mono)
            # Largest crossing wins for each IR split by nested failure monotonicity.
            residual = mesh*(1+ratios*(ppv(g, B+32, mesh[:, None], d0) @ w))-N
            ix = np.max(np.where(residual <= 0, np.arange(len(mesh)), -1), axis=1)
            assert min(ix) >= 0
            lo = mesh[ix, None]
            hi = np.minimum(N, lo+mesh[1]-mesh[0])
            for _ in range(44):
                mid = (lo+hi)/2
                under = mid*(1+ratios*(ppv(g, B+32, mid, d0) @ w)[:, None]) <= N
                lo, hi = np.where(under, mid, lo), np.where(under, hi, mid)
            total = lo*(1+ratios)
            e, a = failure(g, B+32, lo, total, d0, d12)
            irs = [entry(h, 0., 0., l/t, t, l+r*(t-l), r)
                   for h,l,t,r in zip(a@w,lo[:,0],total[:,0],e@w)]
            ir = min(irs, key=lambda x:x['hold'])

            def plh(th):
                k, kd = th*B+32, (1-th)*B+64
                valid = ((12*n1 >= k) & (12*n2 >= kd)).ravel()
                e, a = failure(g, k, n1, N, d0, d12)
                h, b, f = outcomes(e, a, ppv(g, kd, n2, d0), w)
                assert np.max(abs(h+b+f-1)) < 1e-12
                L = LN2*src['beta']*(1-th)*B
                j = np.argmin(np.where(valid, h*A+b*L, np.inf))
                return entry(h[j], b[j], L, splits[j,0], N, N, e[j]@w)

            s = plh(theta)
            # Compare excesses to avoid subtracting nearly equal absolute log costs.
            def wins(other, tol):
                return all(s[k]+tol < min(single[k], other[k]) for k in ('hold','excess'))
            rows.append(dict(mu=mu, sigma=sigma, single=single, ir=ir, ir75=irs[1], plh=s,
                             etas=[plh(.5)['eta'], s['eta'], plh(.75)['eta']],
                             dominates=wins(ir, 1e-10), strict=wins(ir, 0.),
                             dominates75=wins(irs[1], 1e-10)))
    return dict(N=N, m=m, B=B, theta=theta, A=A, L=LN2*src['beta']*(1-theta)*B,
                points=rows, gh15_full_bler_max_abs_error=max(errors),
                gh15_full_bler_mean_abs_error=np.mean(errors),
                max_charge_error=max(abs(r[k]['charge']-N) for r in rows for k in
                                     ('single','ir','ir75','plh')),
                summary=[dict(mu=m, **{k:[r['sigma'] for r in rows if r['mu']==m and r[k]]
                                       for k in ('dominates','strict','dominates75')}) for m in range(19)])


def main():
    cal = json.loads((ROOT/'fbl_theory_r1.json').read_text())['awgn']
    src = source_fit()
    offsets()
    start = perf_counter()
    for _ in range(10000):
        predict(8., 2., 2048, 576, 1024, 432, 6, 5)
    ms = (perf_counter()-start)/10
    g = grid(src)
    assert len(g['points']) == 494 and g['max_charge_error'] < 1e-8
    result = dict(protocol=dict(reference='1536-point Gauss-Legendre over ±9 normal SD',
                  model='frozen continuous payload, RV2 rescue, clean feedback, no pilot overhead',
                  rv=[0,2], layers=2, eta_theta_order=[.5,g['theta'],.75]),
                  gh15_mean_ms=ms, mcs=MCS, awgn=cal, source=src, grid=g)
    Path('fbl_theory_v2.json').write_text(json.dumps(result, indent=2, allow_nan=False,
                                                   default=lambda v:v.item())+'\n')
    lines = ['# Theorem 1 with RV2 rescue', '',
             'The frozen QP 24 P-frame fit fixes the payload and compares continuous grants. '
             'The 1,008 data RE model excludes pilots. The packet experiment uses integer TBS and 952 data RE at a 1,024 RE grant.',
             f"Payload {g['B']:.4f} bits, Base fraction {g['theta']:.6f}, common MCS offset index {g['m']}. "
             'Monolithic and Base framing add 32 bits each. Detail retains the original 64-bit cost. '
             'PLH searches η from 0.5 to 0.995 in steps of 0.005 subject to 12 bits/RE. '
             'It uses the entire grant on either feedback branch. IR solves n₁ + E[e₁] n₂ = 1,008 '
             'at each of 67%, 75% and 80% and takes the lowest failure probability. '
             'Its peak exceeds the common charge whenever the ACK probability is positive, up to numerical precision.',
             '', 'With a shared SINR draw, h = E[min(e₁, e₁₂)] and b = E[e₁ − min(e₁, e₁₂) + (1 − e₁)e_det]. '
             'Writing A = ln(D_H/D_F) and L = ln(D_B/D_F), strict improvement requires h + bL/A < min(h_IR, h_G0). '
             'This implies lower hold probability because bL/A is nonnegative. The grid uses the original exponential distortion fit.',
             '', f"Maximum charge residual {g['max_charge_error']:.3g} RE. Reference integration uses 1,536 Legendre nodes over ±9σ. "
             f"Direct GH15 took {ms:.4f} ms per three-outcome prediction. Its single-shot BLER mean and maximum absolute errors were "
             f"{g['gh15_full_bler_mean_abs_error']:.5f} and {g['gh15_full_bler_max_abs_error']:.5f}.",
             '', '## Winning σ values in dB by μ', '',
             'All 494 cells include σ = 0, 0.1 and 0.25 through 6 in steps of 0.25. '
             'The robust columns require margins above 10⁻¹⁰ in both hold and expected log MSE. '
             'The strict column compares excess costs without tolerance and can include negligible numerical tails.',
             '', '| μ | Robust vs best IR and G0 | Strict vs best IR and G0 | Robust vs IR75 and G0 |','|---:|---|---|---|']
    for r in g['summary']:
        lines.append(f"| {r['mu']} | "+' | '.join(', '.join(f'{v:g}' for v in r[k]) or '—'
                      for k in ('dominates','strict','dominates75'))+' |')
    for k in ('dominates','strict','dominates75'):
        lines.append(f"\n`{k}` covers {sum(len(r[k]) for r in g['summary'])}/494 points.")
    Path('theory_summary_v2.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    main()
