"""Theorem 1 on the frozen v2 continuous-source grid under the R2 length model."""

import json
import numpy as np
from ppv_len_model_r2 import HERE, delta, ROOT, ppv, LN2
from fbl_phase_v2 import MCS, X, W, reference, failure, outcomes, source_fit


def grid(src, order=1536):
    N = 1008.0
    p = src["points"][2]
    B, theta = p["B"], p["theta"]
    m = int(np.argmin([abs(2 * q * r / 1024 - (B + 32) / N) for q, r in MCS]))
    d0 = delta(m, N)
    logF = np.log(src["D0"]) - LN2 * src["beta"] * B
    A = np.log(p["hold"]) - logF
    z, w = reference(order)
    rows, errors = [], []
    ratios = (1 / np.array([0.67, 0.75, 0.80]) - 1)[:, None]
    mesh = np.linspace(0.65 * N, N, 141)
    # Preserve the original 0.005 eta mesh, separate 32/64 bit framing costs.
    splits = np.arange(100, 200)[:, None] / 200
    n1, n2 = N * splits, N * (1 - splits)
    for mu in range(19):
        for sigma in [0.0, 0.1, *np.arange(0.25, 6.01, 0.25)]:
            g = mu + sigma * z
            mono = ppv(g, B + 32, N, d0) @ w
            errors.append(abs(mono - ppv(mu + sigma * X, B + 32, N, d0) @ W))

            def entry(h, b, L, eta, peak, charge, first):
                return dict(
                    hold=h,
                    base=b,
                    full=max(0.0, 1 - h - b),
                    logD=logF + h * A + b * L,
                    excess=h * A + b * L,
                    eta=eta,
                    peak=peak,
                    charge=charge,
                    first_bler=first,
                )

            single = entry(mono, 0.0, 0.0, 1.0, N, N, mono)
            # Largest crossing wins for each IR split by nested failure monotonicity.
            residual = (
                mesh
                * (
                    1
                    + ratios
                    * (ppv(g, B + 32, mesh[:, None], delta(m, mesh[:, None])) @ w)
                )
                - N
            )
            ix = np.max(np.where(residual <= 0, np.arange(len(mesh)), -1), axis=1)
            assert min(ix) >= 0
            lo = mesh[ix, None]
            hi = np.minimum(N, lo + mesh[1] - mesh[0])
            for _ in range(44):
                mid = (lo + hi) / 2
                under = (
                    mid
                    * (1 + ratios * (ppv(g, B + 32, mid, delta(m, mid)) @ w)[:, None])
                    <= N
                )
                lo, hi = np.where(under, mid, lo), np.where(under, hi, mid)
            total = lo * (1 + ratios)
            e, a = failure(g, B + 32, lo, total, delta(m, lo), delta(m, total, True))
            irs = [
                entry(h, 0.0, 0.0, l / t, t, l + r * (t - l), r)
                for h, l, t, r in zip(a @ w, lo[:, 0], total[:, 0], e @ w)
            ]
            ir = min(irs, key=lambda x: x["hold"])

            def plh(th):
                k, kd = th * B + 32, (1 - th) * B + 64
                valid = ((12 * n1 >= k) & (12 * n2 >= kd)).ravel()
                e, a = failure(g, k, n1, N, delta(m, n1), delta(m, N, True))
                h, b, f = outcomes(e, a, ppv(g, kd, n2, delta(m, n2)), w)
                assert np.max(abs(h + b + f - 1)) < 1e-12
                L = LN2 * src["beta"] * (1 - th) * B
                j = np.argmin(np.where(valid, h * A + b * L, np.inf))
                return entry(h[j], b[j], L, splits[j, 0], N, N, e[j] @ w)

            s = plh(theta)

            # Compare excesses to avoid subtracting nearly equal absolute log costs.
            def wins(other, tol):
                return all(
                    s[k] + tol < min(single[k], other[k]) for k in ("hold", "excess")
                )

            rows.append(
                dict(
                    mu=mu,
                    sigma=sigma,
                    single=single,
                    ir=ir,
                    ir75=irs[1],
                    plh=s,
                    etas=[plh(0.5)["eta"], s["eta"], plh(0.75)["eta"]],
                    dominates=wins(ir, 1e-10),
                    strict=wins(ir, 0.0),
                    dominates75=wins(irs[1], 1e-10),
                )
            )
    return dict(
        N=N,
        m=m,
        B=B,
        theta=theta,
        A=A,
        L=LN2 * src["beta"] * (1 - theta) * B,
        points=rows,
        gh15_full_bler_max_abs_error=max(errors),
        gh15_full_bler_mean_abs_error=np.mean(errors),
        max_charge_error=max(
            abs(r[k]["charge"] - N)
            for r in rows
            for k in ("single", "ir", "ir75", "plh")
        ),
        summary=[
            dict(
                mu=m,
                **{
                    k: [r["sigma"] for r in rows if r["mu"] == m and r[k]]
                    for k in ("dominates", "strict", "dominates75")
                },
            )
            for m in range(19)
        ],
    )


def verify(g):
    A, L = g["A"], g["L"]
    assert 0 < L < A and len(g["points"]) == 494 and g["max_charge_error"] < 1e-8
    for r in g["points"]:
        p = r["plh"]
        for key in ["single", "ir", "ir75", "plh"]:
            x = r[key]
            assert min(x["hold"], x["base"], x["full"]) >= -1e-13
            assert abs(sum(x[k] for k in ("hold", "base", "full")) - 1) < 1e-12
            assert x["peak"] <= 2 * g["N"]
        h = min(r["single"]["hold"], r["ir"]["hold"])
        margin = h - (p["hold"] + p["base"] * L / A)
        r["theorem_margin"] = margin
        assert abs(margin * A - (h * A - p["excess"])) < 1e-12
        assert r["dominates"] == (margin > max(1e-10 / A, 1e-10 - p["base"] * L / A))
        if abs(margin) > 1.0e-13:
            assert (margin > 0) == r["strict"]


if __name__ == "__main__":
    src = source_fit()
    g = grid(src)
    check = grid(src, 768)
    for v in (g, check):
        verify(v)
    fixed = json.loads(
        (ROOT.parent / "eval_r1/neural_main/fbl_theory_v2.json").read_text()
    )["grid"]
    assert all(g[k] == fixed[k] for k in ("N", "m", "theta", "B", "A", "L"))

    def compare(v):
        assert all(
            (a["mu"], a["sigma"]) == (b["mu"], b["sigma"])
            for a, b in zip(g["points"], v["points"])
        )
        return dict(
            dominates=sum(bool(r["dominates"]) for r in v["points"]),
            changed=sum(
                bool(a["dominates"] != b["dominates"])
                for a, b in zip(g["points"], v["points"])
            ),
            max_gap_change=max(
                abs(
                    (a["ir"]["excess"] - a["plh"]["excess"])
                    - (b["ir"]["excess"] - b["plh"]["excess"])
                )
                for a, b in zip(g["points"], v["points"])
            ),
        )

    report = dict(
        reference=compare(g), fixed_r1=compare(fixed), order768=compare(check)
    )
    print(report)
    (HERE / "theorem1_phase_r2.json").write_text(
        json.dumps(
            dict(
                protocol="R1 v2 continuous payload with R2 AWGN stage offsets. Equal expected data RE, clean feedback, "
                "no pilots. 1536-point Gauss-Legendre over +/-9 normal SD. Dominance requires both "
                "hold and excess margins >1e-10. Strict flags are sensitive to floating point ties.",
                source=src,
                verification=report,
                grid=g,
            ),
            default=lambda a: a.item(),
            allow_nan=False,
            indent=2,
        )
        + "\n"
    )
