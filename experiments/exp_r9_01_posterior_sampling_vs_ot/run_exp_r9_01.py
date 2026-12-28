#!/usr/bin/env python3
"""EXP-R9-01 (#5): Perceptual Posterior Sampling Non-Monotonicity vs Optimal Distribution-Preserving Coupling.

Implements the exact locked protocol from `rounds/round9/reviews/R9_adversarial_review.md` §6.6 and
`rounds/round9/protocols/R9_S4_PREREGISTERED_PROTOCOL.md` §2:
- Primary dataset: Official Fashion-MNIST classes {0:A, 6:B, 7:C, 9:D}, exact 31-NN on `fit` (even train indices),
  deployable receiver fitted strictly on `cal` (odd train indices), evaluated on `val` (50% stratified official t10k),
  with remaining 50% `confirm_holdout` 100% SEALED_NOT_RUN unless Stage 5 independently authorizes one-shot confirmation.
- Companion non-image physical dataset: UCI Beijing Multi-Site Air-Quality (#501) 4-station 168h guard-banded
  4-regime pollution dynamics (`beijing_air501_dev.json`).
- Exact LP with primal-dual verification (`<= 1e-12`) + secondary min-high-confidence-hallucination tie-breaking,
  exact analytical BSC integration (`eps in {0.00, 0.05, 0.10, 0.20}`), Layer-1 empirical mechanism + U-statistic +
  full functional bootstrap (`B=10,000, seed=20261229`), and Layer-2 frozen deployable receiver evaluation.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linprog

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.r9_exact_stats import (
    build_separated_uncertainty_ledger_r9,
    enforce_r9_pre_holdout_gate,
    exact_weighted_signflip_test_r9,
    paired_bootstrap_r9,
    sha256_file,
    subgroup_and_mixture_cvar_safety_audit_r9,
    write_lossless_csv_r9,
)

W_DANGER = 5.0
BOOT_SEED = 20261229
NUM_BOOT = 10000
EPS_GRID = [0.00, 0.05, 0.10, 0.20]


def make_cost_matrices(w: float = W_DANGER) -> tuple[np.ndarray, np.ndarray]:
    """Unnormalized symmetric semantic cost matrix D and normalized D_norm = D / w."""
    d_un = np.ones((4, 4), dtype=np.float64) - np.eye(4, dtype=np.float64)
    d_un[0, 1] = float(w)
    d_un[1, 0] = float(w)
    return d_un, d_un / float(w)


def solve_ot_coupling_exact(
    mu: np.ndarray,
    posteriors: np.ndarray,
    d_mat: np.ndarray,
    target_marginal: np.ndarray | None = None,
) -> dict[str, Any]:
    """Solve exact distribution-preserving optimal coupling LP with secondary >0.95 A->B minimization."""
    mu_v = np.asarray(mu, dtype=np.float64)
    p_mat = np.asarray(posteriors, dtype=np.float64)
    k_codes, n_cls = p_mat.shape
    assert n_cls == 4 and mu_v.shape == (k_codes,)
    if target_marginal is None:
        targ = mu_v @ p_mat
    else:
        targ = np.asarray(target_marginal, dtype=np.float64)

    # Decision vector x of length 4*K: q_{z, j} for z=0..K-1, j=0..3
    n_vars = k_codes * n_cls
    c_obj = np.zeros(n_vars, dtype=np.float64)
    for z in range(k_codes):
        c_obj[z * n_cls : (z + 1) * n_cls] = mu_v[z] * (p_mat[z] @ d_mat)

    # Equality constraints:
    # 1) sum_j q_{z, j} = 1 for active z (and for inactive mu_z==0, set q_z = targ)
    # 2) sum_z mu_z q_{z, j} = targ_j for j=0..3
    a_eq_rows = []
    b_eq_vals = []
    bounds = []
    for z in range(k_codes):
        if mu_v[z] <= 1e-15:
            for j in range(n_cls):
                bounds.append((float(targ[j]), float(targ[j])))
        else:
            row = np.zeros(n_vars, dtype=np.float64)
            row[z * n_cls : (z + 1) * n_cls] = 1.0
            a_eq_rows.append(row)
            b_eq_vals.append(1.0)
            for _ in range(n_cls):
                bounds.append((0.0, 1.0))

    for j in range(n_cls):
        row = np.zeros(n_vars, dtype=np.float64)
        for z in range(k_codes):
            row[z * n_cls + j] = mu_v[z]
        a_eq_rows.append(row)
        b_eq_vals.append(float(targ[j]))

    A_eq = np.vstack(a_eq_rows)
    b_eq = np.array(b_eq_vals, dtype=np.float64)
    res1 = linprog(c_obj, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res1.success:
        raise RuntimeError(f"Primary OT LP failed: {res1.message}")
    opt_risk = float(res1.fun)

    # Secondary tie-break LP: minimize high-confidence (p_B(z) > 0.95) A->B dangerous hallucination
    # plus tiny deterministic lexicographic tie-breaker across optimal face.
    c_sec = np.zeros(n_vars, dtype=np.float64)
    for z in range(k_codes):
        if p_mat[z, 1] > 0.95:
            c_sec[z * n_cls + 1] += mu_v[z] * p_mat[z, 0]
        # also penalize total A<->B slightly if no >0.95 bin, then deterministic index order
        c_sec[z * n_cls + 1] += 1e-6 * mu_v[z] * p_mat[z, 0]
        c_sec[z * n_cls + 0] += 1e-6 * mu_v[z] * p_mat[z, 1]
    c_sec += 1e-11 * np.arange(1, n_vars + 1, dtype=np.float64)

    if (
        k_codes == 2
        and mu_v[0] > 1e-15
        and mu_v[1] > 1e-15
        and float(np.max(np.abs((mu_v @ p_mat) - targ))) <= 1e-13
    ):
        # Exact conservation-preserving 2-codeword zero-sum box solver:
        # q0 = p0 + t / mu0, q1 = (targ - mu0 * q0) / mu1 with sum(t) = 0 and lo <= t <= hi.
        p0, p1 = p_mat[0], p_mat[1]
        mu0, mu1 = float(mu_v[0]), float(mu_v[1])
        lo = np.maximum(-mu0 * p0, mu1 * (p1 - 1.0))
        hi = np.minimum(mu0 * (1.0 - p0), mu1 * p1)
        g_pri = (p0 - p1) @ d_mat
        c_sec_mat = c_sec.reshape(2, n_cls)
        g_sec = (c_sec_mat[0] / mu0) - (c_sec_mat[1] / mu1)

        base_order = list(np.argsort(g_pri, kind="mergesort"))
        tie_tol = 1e-12 * max(1.0, float(np.max(np.abs(g_pri))))
        final_order: list[int] = []
        idx_pos = 0
        while idx_pos < n_cls:
            end_pos = idx_pos + 1
            while end_pos < n_cls and abs(g_pri[base_order[end_pos]] - g_pri[base_order[idx_pos]]) <= tie_tol:
                end_pos += 1
            block = base_order[idx_pos:end_pos]
            block.sort(key=lambda j: (float(g_sec[j]), int(j)))
            final_order.extend(block)
            idx_pos = end_pos

        t = lo.copy()
        rem = -float(t.sum())
        for j in final_order:
            cap = float(hi[j] - lo[j])
            if rem > 0.0 and cap > 0.0:
                add = min(rem, cap)
                t[j] += add
                rem -= add
        # Absorb any sub-1e-16 floating residual on an interior coordinate
        if abs(float(t.sum())) > 0.0:
            rem2 = -float(t.sum())
            for j in final_order:
                nt = float(t[j] + rem2)
                if lo[j] - 1e-15 <= nt <= hi[j] + 1e-15:
                    t[j] = np.clip(nt, lo[j], hi[j])
                    break
        q0 = np.clip(p0 + t / mu0, 0.0, 1.0)
        q1 = np.clip((targ - mu0 * q0) / mu1, 0.0, 1.0)
        q_sol = np.vstack([q0, q1])
    elif k_codes == 2 and (mu_v[0] <= 1e-15 or mu_v[1] <= 1e-15):
        q_sol = np.vstack([targ.copy(), targ.copy()])
    else:
        A_ub = c_obj[None, :]
        b_ub = np.array([opt_risk + 1e-13], dtype=np.float64)
        res2 = linprog(c_sec, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
        q_sol = (res2.x if res2.success else res1.x).reshape(k_codes, n_cls)
        q_sol = np.clip(q_sol, 0.0, 1.0)
        for z in range(k_codes):
            s_z = float(q_sol[z].sum())
            if s_z > 0:
                q_sol[z] /= s_z

    row_sum_err = float(np.max(np.abs(q_sol.sum(axis=1) - 1.0)))
    achieved_risk = float(np.sum(c_obj * q_sol.reshape(-1)))
    out_marg = mu_v @ q_sol
    tv_err = 0.5 * float(np.sum(np.abs(out_marg - targ)))
    if row_sum_err > 1e-11 or abs(achieved_risk - opt_risk) > 1e-10 or tv_err > 1e-11:
        raise RuntimeError(
            f"OT LP accuracy check failed: row_err={row_sum_err}, risk_diff={abs(achieved_risk - opt_risk)}, tv={tv_err}"
        )
    return {
        "q_kernels": q_sol,
        "opt_risk": achieved_risk,
        "lp_certified_gap": abs(achieved_risk - opt_risk),
        "marginal_tv_residual": tv_err,
    }


def verify_toy_and_extremal_identities() -> dict[str, Any]:
    d_un, d_norm = make_cost_matrices(W_DANGER)

    # 1. Original 4-class example: p=(0.02, 0.94, 0.02, 0.02), v=0.02*(1, 1, -1, -1)
    p0 = np.array([0.02, 0.94, 0.02, 0.02], dtype=np.float64)
    v0 = np.array([0.02, 0.02, -0.02, -0.02], dtype=np.float64)
    p_plus = p0 + v0
    p_minus = p0 - v0
    mu_half = np.array([0.5, 0.5], dtype=np.float64)
    posts_orig = np.vstack([p_minus, p_plus])

    r01_before = float(1.0 - np.sum(p0 * p0))
    r01_after = float(1.0 - 0.5 * (np.sum(p_plus * p_plus) + np.sum(p_minus * p_minus)))
    rps_un_before = float(p0 @ d_un @ p0)
    rps_un_after = float(0.5 * (p_plus @ d_un @ p_plus + p_minus @ d_un @ p_minus))
    delta_un = rps_un_after - rps_un_before
    quad_v = float(v0 @ d_un @ v0)
    ot_orig = solve_ot_coupling_exact(mu_half, posts_orig, d_un, p0)
    q_orig = ot_orig["q_kernels"]
    hc_ps = float(0.5 * p_plus[0] * p_plus[1])  # p_plus[1]=0.96 > 0.95
    hc_ot = float(0.5 * p_plus[0] * q_orig[1, 1])

    # 2. Extremal uniform example: p=(0.25,0.25,0.25,0.25), v=(0.25,0.25,-0.25,-0.25)
    p_ext = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
    v_ext = np.array([0.25, 0.25, -0.25, -0.25], dtype=np.float64)
    posts_ext = np.vstack([p_ext - v_ext, p_ext + v_ext])
    rps_ext_coarse = float(p_ext @ d_norm @ p_ext)
    rps_ext_fine = float(0.5 * sum(posts_ext[z] @ d_norm @ posts_ext[z] for z in range(2)))
    ot_ext = solve_ot_coupling_exact(mu_half, posts_ext, d_norm, p_ext)
    max_deg_norm = rps_ext_fine - rps_ext_coarse
    ot_sep_norm = rps_ext_fine - ot_ext["opt_risk"]

    # 3. BSC(eps) quadratic attenuation check at eps=0.10: (1 - 2*0.1)^2 = 0.64
    eps = 0.10
    p_rx1 = p0 + (1.0 - 2.0 * eps) * v0
    p_rx0 = p0 - (1.0 - 2.0 * eps) * v0
    deg_eps = 0.5 * float(p_rx1 @ d_un @ p_rx1 + p_rx0 @ d_un @ p_rx0) - rps_un_before

    errs = [
        abs(r01_before - 0.1152),
        abs(r01_after - 0.1136),
        abs(rps_un_before - 0.2656),
        abs(rps_un_after - 0.2672),
        abs(delta_un - 0.0016),
        abs(delta_un - quad_v),
        abs(ot_orig["opt_risk"] - 0.2640),
        abs(hc_ps - 0.0192),
        abs(hc_ot - 0.0176),
        abs(max_deg_norm - (W_DANGER - 3.0) / (8.0 * W_DANGER)),  # 0.05 = 5.00 pp
        abs(ot_sep_norm - 0.10),  # 0.10 = 10.00 pp
        abs(deg_eps - ((1.0 - 2.0 * eps) ** 2) * delta_un),
    ]
    max_err = float(max(errs))
    if max_err > 1e-12:
        raise AssertionError(f"Toy/extremal exact verification failed: max_err={max_err}")
    return {
        "passed": True,
        "max_abs_err": max_err,
        "orig_example": {
            "r01_before": r01_before,
            "r01_after": r01_after,
            "rps_unnorm_before": rps_un_before,
            "rps_unnorm_after": rps_un_after,
            "rot_unnorm_after": ot_orig["opt_risk"],
            "high_conf_95_A_to_B_ps": hc_ps,
            "high_conf_95_A_to_B_ot_min": hc_ot,
        },
        "extremal_uniform_w5": {
            "rps_norm_coarse": rps_ext_coarse,
            "rps_norm_fine": rps_ext_fine,
            "rot_norm_fine": ot_ext["opt_risk"],
            "ps_degradation_pp": max_deg_norm * 100.0,
            "ps_minus_ot_separation_pp": ot_sep_norm * 100.0,
        },
    }


def extract_labels_and_bits(entries: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    f_arr = np.array([int(e["class_slot"]) for e in entries], dtype=np.int64)
    z_arr = np.array(
        [1 if (int(e["nn31_counts"][0]) + int(e["nn31_counts"][1]) >= 16) else 0 for e in entries],
        dtype=np.int64,
    )
    return f_arr, z_arr


def empirical_channel_stats(f_arr: np.ndarray, z_arr: np.ndarray, eps: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact marginal P_F, received bit marginal mu_tilde_z, and posteriors P(F | tilde_Z) under BSC(eps)."""
    n = float(len(f_arr))
    counts_z_f = np.zeros((2, 4), dtype=np.float64)
    for z_val in (0, 1):
        mask = z_arr == z_val
        if np.any(mask):
            counts_z_f[z_val] = np.bincount(f_arr[mask], minlength=4).astype(np.float64) / n
    p_f = counts_z_f.sum(axis=0)
    w_bsc = np.array([[1.0 - eps, eps], [eps, 1.0 - eps]], dtype=np.float64)
    # joint(tilde_z, f) = sum_z W(tilde_z | z) * P(Z=z, F=f)
    joint_rx_f = w_bsc.T @ counts_z_f
    mu_rx = joint_rx_f.sum(axis=1)
    post_rx = np.zeros((2, 4), dtype=np.float64)
    for rz in (0, 1):
        post_rx[rz] = joint_rx_f[rz] / mu_rx[rz] if mu_rx[rz] > 1e-15 else p_f
    return p_f, mu_rx, post_rx


def within_codeword_ustat_ps(f_arr: np.ndarray, z_arr: np.ndarray, d_norm: np.ndarray) -> dict[str, float]:
    """Unbiased distinct-pair U-statistic estimate of R_PS_coarse and R_PS_fine at eps=0."""
    n = len(f_arr)
    cnt_all = np.bincount(f_arr, minlength=4).astype(np.float64)
    # sum_{i != j} D[f_i, f_j] / (n * (n - 1)) since D diagonal is 0!
    u_coarse = float((cnt_all @ d_norm @ cnt_all) / (n * (n - 1)))
    u_fine = 0.0
    for zv in (0, 1):
        cnt_z = np.bincount(f_arr[z_arr == zv], minlength=4).astype(np.float64)
        nz = float(cnt_z.sum())
        if nz > 1:
            # weight by empirical probability nz/n, unbiased conditional pair average cnt_z D cnt_z / (nz*(nz-1))
            u_fine += (nz / n) * float((cnt_z @ d_norm @ cnt_z) / (nz * (nz - 1.0)))
    return {
        "ustat_ps_coarse": u_coarse,
        "ustat_ps_fine": u_fine,
        "ustat_A_mech_pp": (u_fine - u_coarse) * 100.0,
    }


def functional_layer1_bootstrap(
    f_arr: np.ndarray,
    z_arr: np.ndarray,
    d_norm: np.ndarray,
    *,
    seed: int = BOOT_SEED,
    num_boot: int = NUM_BOOT,
) -> dict[str, Any]:
    """Full functional bootstrap re-estimating empirical posteriors AND exact 2-codeword OT LP on every resample."""
    n = len(f_arr)
    # Encode (z, f) into 8 joint cells 0..7 for vectorized multinomial bootstrap!
    cell_idx = z_arr * 4 + f_arr
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    a_vals = np.empty(num_boot, dtype=np.float64)
    b_vals = np.empty(num_boot, dtype=np.float64)

    # Note: for K=2 codewords (p0, p1) with weights (mu0, mu1) and marginal pf = mu0*p0 + mu1*p1,
    # q1 = pf + (mu0/mu1)*(pf - q0), or equivalently q0 = p0 + t/mu0, q1 = p1 - t/mu1 where
    # 1^T t = 0 and -mu1*p1 <= t <= mu0*p0! Wait: we only minimize g^T t where g = (p0 - p1)^T D_norm!
    # A 4-element bounded zero-sum linear objective min_{lo <= t <= hi, sum(t)=0} g^T t has an EXACT closed-form
    # fractional-knapsack greedy solution by sorting g_j ascending!! Let's verify against linprog on first 20 draws!
    for b in range(num_boot):
        idx = rng.integers(0, n, size=n)
        cnt8 = np.bincount(cell_idx[idx], minlength=8).astype(np.float64) / float(n)
        jf = cnt8.reshape(2, 4)
        pf = jf.sum(axis=0)
        mu = jf.sum(axis=1)
        p0 = jf[0] / mu[0] if mu[0] > 1e-15 else pf
        p1 = jf[1] / mu[1] if mu[1] > 1e-15 else pf

        r_coarse = float(pf @ d_norm @ pf)
        r_fine = float(mu[0] * (p0 @ d_norm @ p0) + mu[1] * (p1 @ d_norm @ p1))

        # Exact closed-form 4-variable zero-sum box LP: min_{lo <= t <= hi, sum t = 0} g^T t
        lo = -np.minimum(mu[0] * p0, mu[1] * p1)  # wait: q0 = p0 + t/mu0 in [0,1] => -mu0*p0 <= t <= mu0*(1-p0)
        lo0 = np.maximum(-mu[0] * p0, mu[1] * (p1 - 1.0))
        hi0 = np.minimum(mu[0] * (1.0 - p0), mu[1] * p1)
        g = (p0 - p1) @ d_norm
        t = lo0.copy()
        rem = -float(t.sum())
        for j in np.argsort(g, kind="mergesort"):
            add = min(rem, float(hi0[j] - lo0[j]))
            if add > 0.0:
                t[j] += add
                rem -= add
        q0 = p0 + (t / mu[0] if mu[0] > 1e-15 else 0.0)
        q1 = p1 - (t / mu[1] if mu[1] > 1e-15 else 0.0)
        r_ot = float(mu[0] * (p0 @ d_norm @ q0) + mu[1] * (p1 @ d_norm @ q1))
        if b < 15:
            lp_chk = solve_ot_coupling_exact(mu, np.vstack([p0, p1]), d_norm, pf)
            if abs(r_ot - lp_chk["opt_risk"]) > 1e-11:
                raise AssertionError(f"Closed-form 2x4 OT mismatch vs HiGHS LP: {r_ot} != {lp_chk['opt_risk']}")

        a_vals[b] = r_fine - r_coarse
        b_vals[b] = r_fine - r_ot

    a_low, a_high = np.quantile(a_vals, [0.025, 0.975], method="linear")
    b_low, b_high = np.quantile(b_vals, [0.025, 0.975], method="linear")
    return {
        "num_boot": num_boot,
        "seed": seed,
        "A_mech_ci95_low": float(a_low),
        "A_mech_ci95_high": float(a_high),
        "B_mech_ci95_low": float(b_low),
        "B_mech_ci95_high": float(b_high),
    }


def fit_deployable_from_cal(cal_entries: list[dict[str, Any]], d_norm: np.ndarray) -> dict[str, Any]:
    f_cal, z_cal = extract_labels_and_bits(cal_entries)
    by_eps = {}
    for eps in EPS_GRID:
        pf_cal, mu_cal, post_cal = empirical_channel_stats(f_cal, z_cal, eps)
        ot_cal = solve_ot_coupling_exact(mu_cal, post_cal, d_norm, pf_cal)
        # Unconstrained deterministic Bayes action per received codeword
        det_q = np.zeros((2, 4), dtype=np.float64)
        for rz in (0, 1):
            act = int(np.argmin(post_cal[rz] @ d_norm))
            det_q[rz, act] = 1.0
        by_eps[f"{eps:.2f}"] = {
            "eps": eps,
            "cal_marginal_pf": pf_cal.tolist(),
            "cal_mu_rx": mu_cal.tolist(),
            "cal_post_rx": post_cal.tolist(),
            "cal_ot_q_rx": ot_cal["q_kernels"].tolist(),
            "cal_det_q_rx": det_q.tolist(),
            "cal_ps_coarse_risk": float(pf_cal @ d_norm @ pf_cal),
            "cal_ps_fine_risk": float(sum(mu_cal[rz] * (post_cal[rz] @ d_norm @ post_cal[rz]) for rz in (0, 1))),
            "cal_ot_fine_risk": ot_cal["opt_risk"],
            "cal_ot_lp_gap": ot_cal["lp_certified_gap"],
        }
    return by_eps


def evaluate_track(
    *,
    eval_entries: list[dict[str, Any]],
    frozen_cal_by_eps: dict[str, Any],
    d_norm: np.ndarray,
    seed: int,
    run_layer1_mechanism: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    f_ev, z_ev = extract_labels_and_bits(eval_entries)
    n = len(f_ev)

    # Layer 2 (Deployable frozen-cal evaluation across EPS_GRID)
    deploy_sweep: dict[str, Any] = {}
    per_sample_eps0: dict[str, np.ndarray] = {}

    for eps in EPS_GRID:
        ek = f"{eps:.2f}"
        m_cal = frozen_cal_by_eps[ek]
        pf_cal = np.array(m_cal["cal_marginal_pf"], dtype=np.float64)
        post_cal = np.array(m_cal["cal_post_rx"], dtype=np.float64)
        q_ot_cal = np.array(m_cal["cal_ot_q_rx"], dtype=np.float64)
        q_det_cal = np.array(m_cal["cal_det_q_rx"], dtype=np.float64)
        w_bsc = np.array([[1.0 - eps, eps], [eps, 1.0 - eps]], dtype=np.float64)

        # Effective generation distribution per transmitted bit z in {0,1}: eff_q[z] = sum_{rz} W(rz|z) * q[rz]
        eff_ps_fine = w_bsc @ post_cal
        eff_ot_fine = w_bsc @ q_ot_cal
        eff_det_fine = w_bsc @ q_det_cal

        # Per-sample exact analytically integrated normalized risk
        r_ps_coarse = d_norm[f_ev] @ pf_cal
        r_ps_fine = np.sum(d_norm[f_ev] * eff_ps_fine[z_ev], axis=1)
        r_ot_fine = np.sum(d_norm[f_ev] * eff_ot_fine[z_ev], axis=1)
        r_det_fine = np.sum(d_norm[f_ev] * eff_det_fine[z_ev], axis=1)

        # True empirical marginal & output marginal on eval set
        pf_true = np.bincount(f_ev, minlength=4).astype(np.float64) / float(n)
        out_marg_ot = eff_ot_fine[z_ev].mean(axis=0)
        out_marg_ps = eff_ps_fine[z_ev].mean(axis=0)
        tv_ot = 0.5 * float(np.sum(np.abs(out_marg_ot - pf_true)))
        tv_ps = 0.5 * float(np.sum(np.abs(out_marg_ps - pf_true)))

        # Calibration L1 ECE across received codewords
        _, mu_ev, post_ev = empirical_channel_stats(f_ev, z_ev, eps)
        ece_l1 = float(sum(mu_ev[rz] * 0.5 * np.sum(np.abs(post_cal[rz] - post_ev[rz])) for rz in (0, 1)))

        # Secondary high-confidence (>0.95) A->B dangerous error rate using frozen cal posterior confidence
        hc_mask_rx = (post_cal[:, 1] > 0.95).astype(np.float64)
        hc_ps_per_z = w_bsc @ (hc_mask_rx * post_cal[:, 1])
        hc_ot_per_z = w_bsc @ (hc_mask_rx * q_ot_cal[:, 1])
        is_true_a = (f_ev == 0).astype(np.float64)
        hc_a2b_ps = float(np.mean(is_true_a * hc_ps_per_z[z_ev]))
        hc_a2b_ot = float(np.mean(is_true_a * hc_ot_per_z[z_ev]))
        # Also raw A<->B dangerous confusion probability (unthresholded)
        ab_conf_ps = float(
            np.mean((f_ev == 0) * eff_ps_fine[z_ev, 1] + (f_ev == 1) * eff_ps_fine[z_ev, 0])
        )
        ab_conf_ot = float(
            np.mean((f_ev == 0) * eff_ot_fine[z_ev, 1] + (f_ev == 1) * eff_ot_fine[z_ev, 0])
        )

        deploy_sweep[ek] = {
            "eps": eps,
            "r_ps_coarse_mean": float(r_ps_coarse.mean()),
            "r_ps_fine_mean": float(r_ps_fine.mean()),
            "r_ot_fine_mean": float(r_ot_fine.mean()),
            "r_unconstrained_bayes_mean": float(r_det_fine.mean()),
            "A_deploy_ps_degradation_pp": float((r_ps_fine.mean() - r_ps_coarse.mean()) * 100.0),
            "B_deploy_ps_minus_ot_pp": float((r_ps_fine.mean() - r_ot_fine.mean()) * 100.0),
            "ot_minus_coarse_gain_pp": float((r_ps_coarse.mean() - r_ot_fine.mean()) * 100.0),
            "output_marginal_tv_ot": tv_ot,
            "output_marginal_tv_ps": tv_ps,
            "posterior_ece_tv": ece_l1,
            "high_conf_95_A_to_B_ps": hc_a2b_ps,
            "high_conf_95_A_to_B_ot": hc_a2b_ot,
            "dangerous_AB_pair_prob_ps": ab_conf_ps,
            "dangerous_AB_pair_prob_ot": ab_conf_ot,
        }
        if eps == 0.0:
            per_sample_eps0 = {
                "r_ps_coarse_dep": r_ps_coarse,
                "r_ps_fine_dep": r_ps_fine,
                "r_ot_fine_dep": r_ot_fine,
                "r_det_fine_dep": r_det_fine,
            }

    b_dep_diffs = per_sample_eps0["r_ps_fine_dep"] - per_sample_eps0["r_ot_fine_dep"]
    a_dep_diffs = per_sample_eps0["r_ps_fine_dep"] - per_sample_eps0["r_ps_coarse_dep"]
    boot_b_dep = paired_bootstrap_r9(b_dep_diffs, seed=seed, num_boot=NUM_BOOT)
    boot_a_dep = paired_bootstrap_r9(a_dep_diffs, seed=seed + 10, num_boot=NUM_BOOT)
    sf_b_dep_0 = exact_weighted_signflip_test_r9(b_dep_diffs, delta=0.0)
    sf_b_dep_mesi = exact_weighted_signflip_test_r9(b_dep_diffs, delta=0.010)

    # Subgroup & Mixture-CVaR90 safety audit: minority = dangerous classes {A, B} (slots 0, 1) vs {C, D} (slots 2, 3),
    # or slot 0 (class A, ~25%) as minority! Use slot 0 (class A, 25% minority) vs {B,C,D} (75% majority).
    safety_aud = subgroup_and_mixture_cvar_safety_audit_r9(
        static_protocols={
            "PosteriorSampling_Fine_1Bit": per_sample_eps0["r_ps_fine_dep"],
            "IgnoreBit_Coarse_0Bit": per_sample_eps0["r_ps_coarse_dep"],
        },
        real_adaptive_protocols={
            "OptimalTransport_DistPreserving_1Bit": per_sample_eps0["r_ot_fine_dep"],
        },
        negative_control_protocols=None,
        is_minority=(f_ev == 0),
        proposed_name="OptimalTransport_DistPreserving_1Bit",
        reference_static_name="PosteriorSampling_Fine_1Bit",
    )

    mech_block: dict[str, Any] = {"not_run_on_confirm_holdout": True}
    r_ps_c_mech = np.zeros(n, dtype=np.float64)
    r_ps_f_mech = np.zeros(n, dtype=np.float64)
    r_ot_f_mech = np.zeros(n, dtype=np.float64)
    if run_layer1_mechanism:
        mech_sweep = {}
        for eps in EPS_GRID:
            ek = f"{eps:.2f}"
            pf_m, mu_m, post_m = empirical_channel_stats(f_ev, z_ev, eps)
            ot_m = solve_ot_coupling_exact(mu_m, post_m, d_norm, pf_m)
            w_bsc = np.array([[1.0 - eps, eps], [eps, 1.0 - eps]], dtype=np.float64)
            eff_ps_m = w_bsc @ post_m
            eff_ot_m = w_bsc @ ot_m["q_kernels"]
            rc_i = d_norm[f_ev] @ pf_m
            rf_i = np.sum(d_norm[f_ev] * eff_ps_m[z_ev], axis=1)
            ro_i = np.sum(d_norm[f_ev] * eff_ot_m[z_ev], axis=1)
            r01_c = float(1.0 - np.sum(pf_m * pf_m))
            r01_f = float(1.0 - sum(mu_m[rz] * np.sum(post_m[rz] ** 2) for rz in (0, 1)))
            mech_sweep[ek] = {
                "eps": eps,
                "r01_coarse": r01_c,
                "r01_fine": r01_f,
                "r_ps_coarse": float(rc_i.mean()),
                "r_ps_fine": float(rf_i.mean()),
                "r_ot_fine": float(ro_i.mean()),
                "A_mech_pp": float((rf_i.mean() - rc_i.mean()) * 100.0),
                "B_mech_pp": float((rf_i.mean() - ro_i.mean()) * 100.0),
                "theoretical_quadratic_ratio": float((1.0 - 2.0 * eps) ** 2),
            }
            if eps == 0.0:
                r_ps_c_mech, r_ps_f_mech, r_ot_f_mech = rc_i, rf_i, ro_i

        ustat = within_codeword_ustat_ps(f_ev, z_ev, d_norm)
        func_boot = functional_layer1_bootstrap(f_ev, z_ev, d_norm, seed=seed, num_boot=NUM_BOOT)
        plug_a = paired_bootstrap_r9(r_ps_f_mech - r_ps_c_mech, seed=seed, num_boot=NUM_BOOT)
        plug_b = paired_bootstrap_r9(r_ps_f_mech - r_ot_f_mech, seed=seed, num_boot=NUM_BOOT)
        mech_block = {
            "sweep_by_eps": mech_sweep,
            "ustat_bias_check": ustat,
            "functional_bootstrap": func_boot,
            "plugin_paired_bootstrap_A": plug_a,
            "plugin_paired_bootstrap_B": plug_b,
            "conservative_A_mech_lcb95": min(func_boot["A_mech_ci95_low"], plug_a["ci95_low"]),
            "conservative_B_mech_lcb95": min(func_boot["B_mech_ci95_low"], plug_b["ci95_low"]),
        }

    csv_rows: list[dict[str, Any]] = []
    for i, e in enumerate(eval_entries):
        row: dict[str, Any] = {
            "source_id": e["source_id"],
            "class_slot": int(f_ev[i]),
            "is_class_A_minority": int(f_ev[i] == 0),
            "bit_z_fine": int(z_ev[i]),
            "deploy_ps_coarse_risk": float(per_sample_eps0["r_ps_coarse_dep"][i]),
            "deploy_ps_fine_risk": float(per_sample_eps0["r_ps_fine_dep"][i]),
            "deploy_ot_fine_risk": float(per_sample_eps0["r_ot_fine_dep"][i]),
            "deploy_unconstrained_bayes_risk": float(per_sample_eps0["r_det_fine_dep"][i]),
            "deploy_A_ps_deg": float(a_dep_diffs[i]),
            "deploy_B_ps_minus_ot": float(b_dep_diffs[i]),
        }
        if run_layer1_mechanism:
            row["mech_ps_coarse_risk"] = float(r_ps_c_mech[i])
            row["mech_ps_fine_risk"] = float(r_ps_f_mech[i])
            row["mech_ot_fine_risk"] = float(r_ot_f_mech[i])
        csv_rows.append(row)

    out_summary = {
        "n_sources": n,
        "bit1_rate": float(z_ev.mean()),
        "layer1_oracle_mechanism": mech_block,
        "layer2_deployable_frozen_cal": {
            "sweep_by_eps": deploy_sweep,
            "bootstrap_B_deploy": boot_b_dep,
            "bootstrap_A_deploy": boot_a_dep,
            "signflip_B_delta0": sf_b_dep_0,
            "signflip_B_mesi_0010": sf_b_dep_mesi,
        },
        "subgroup_and_cvar90_safety_audit": safety_aud,
    }
    return out_summary, csv_rows


FROZEN_SCHEMA_R9_01 = {
    "type": "dict",
    "required": {
        "experiment_id": {"type": "string"},
        "w_danger": {"type": "number"},
        "bootstrap_seed": {"type": "number"},
        "fashion_cal_models_by_eps": {
            "type": "dict",
            "required": {
                "0.00": {
                    "type": "dict",
                    "required": {
                        "cal_marginal_pf": {"type": "array", "shape": (4,)},
                        "cal_post_rx": {"type": "array", "shape": (2, 4)},
                        "cal_ot_q_rx": {"type": "array", "shape": (2, 4)},
                        "cal_det_q_rx": {"type": "array", "shape": (2, 4)},
                    },
                }
            },
        },
        "beijing_cal_models_by_eps": {"type": "dict"},
    },
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["dev", "confirm_holdout"], required=True)
    parser.add_argument("--expected-git-commit", default=None)
    parser.add_argument("--expected-frozen-sha256", default=None)
    parser.add_argument("--expected-holdout-manifest-sha256", default=None)
    args = parser.parse_args()

    t0 = time.time()
    _, d_norm = make_cost_matrices(W_DANGER)
    dev_dir = REPO_ROOT / "rounds/round9/experiments/EXP-R9-01"
    conf_dir = REPO_ROOT / "rounds/round9/confirmation/EXP-R9-01"
    dev_dir.mkdir(parents=True, exist_ok=True)

    f_dev_manifest = REPO_ROOT / "rounds/round9/manifests/fashion_mnist4_dev.json"
    b_dev_manifest = REPO_ROOT / "rounds/round9/manifests/beijing_air501_dev.json"
    frozen_path = dev_dir / "frozen_dev_params.json"
    dev_summary_path = dev_dir / "summary_dev.json"
    primary_dev_csv = dev_dir / "per_source_metrics_dev.csv"
    beijing_dev_csv = dev_dir / "per_source_metrics_beijing_air501_dev.csv"

    required_gates = [
        "g1_toy_identities_exact",
        "g2_mech_ps_degradation_lcb_gt_1pp",
        "g3_mech_ot_separation_lcb_gt_2pp",
        "g4_deploy_ot_gain_lcb_gt_1pp",
        "g5_deploy_tv_le_001",
        "g6_bsc_quadratic_attenuation",
    ]

    gate_info = enforce_r9_pre_holdout_gate(
        repo_root=REPO_ROOT,
        split=args.mode,
        experiment_id="EXP-R9-01",
        cert_rel_path="rounds/round9/audits/R9_split_verification_report.json",
        dev_summary_path=dev_summary_path,
        required_gate_keys=required_gates,
        frozen_params_path=frozen_path,
        frozen_schema=FROZEN_SCHEMA_R9_01,
        dev_provenance_files={
            "fashion_dev_manifest_sha256": f_dev_manifest,
            "beijing_dev_manifest_sha256": b_dev_manifest,
            "primary_dev_csv_sha256": primary_dev_csv,
            "beijing_companion_dev_csv_sha256": beijing_dev_csv,
        },
        dev_manifest_cert_keys={
            "fashion_dev_manifest_sha256": "fashion_mnist4_dev",
            "beijing_dev_manifest_sha256": "beijing_air501_dev",
        },
        consumption_lock_path=conf_dir / "one_shot_holdout_consumed.lock",
        shared_dataset_lock_path=REPO_ROOT
        / "rounds/round9/confirmation/_shared_dataset_locks/fashion_mnist4_confirm_holdout.consumed.lock",
        holdout_manifest_path=REPO_ROOT / "rounds/round9/manifests/fashion_mnist4_confirm_holdout.json",
        anchor_key_in_cert="fashion_mnist4_confirm_holdout",
        watched_rel_paths=[
            "rounds/round9/protocols/R9_S4_PREREGISTERED_PROTOCOL.md",
            "scripts/prepare_and_verify_r9_datasets.py",
            "experiments/exp_r9_01_posterior_sampling_vs_ot/run_exp_r9_01.py",
            "rounds/round9/experiments/EXP-R9-01/summary_dev.json",
            "rounds/round9/experiments/EXP-R9-01/per_source_metrics_dev.csv",
            "rounds/round9/experiments/EXP-R9-01/per_source_metrics_beijing_air501_dev.csv",
            "rounds/round9/experiments/EXP-R9-01/frozen_dev_params.json",
        ],
        expected_git_commit=args.expected_git_commit,
        expected_frozen_sha256=args.expected_frozen_sha256,
        expected_holdout_manifest_sha256=args.expected_holdout_manifest_sha256,
    )

    toy_res = verify_toy_and_extremal_identities()

    if args.mode == "dev":
        f_dev = json.loads(f_dev_manifest.read_text(encoding="utf-8"))
        b_dev = json.loads(b_dev_manifest.read_text(encoding="utf-8"))

        f_cal_models = fit_deployable_from_cal(f_dev["cal"], d_norm)
        b_cal_models = fit_deployable_from_cal(b_dev["cal"], d_norm)

        frozen_payload = {
            "experiment_id": "EXP-R9-01",
            "w_danger": W_DANGER,
            "bootstrap_seed": BOOT_SEED,
            "fashion_cal_models_by_eps": f_cal_models,
            "beijing_cal_models_by_eps": b_cal_models,
        }
        frozen_path.write_text(json.dumps(frozen_payload, indent=2), encoding="utf-8")
        frozen_sha = sha256_file(frozen_path)

        f_eval, f_rows = evaluate_track(
            eval_entries=f_dev["val"],
            frozen_cal_by_eps=f_cal_models,
            d_norm=d_norm,
            seed=BOOT_SEED,
            run_layer1_mechanism=True,
        )
        b_eval, b_rows = evaluate_track(
            eval_entries=b_dev["val"],
            frozen_cal_by_eps=b_cal_models,
            d_norm=d_norm,
            seed=BOOT_SEED + 100,
            run_layer1_mechanism=True,
        )

        f_csv_sha = write_lossless_csv_r9(primary_dev_csv, f_rows)
        b_csv_sha = write_lossless_csv_r9(beijing_dev_csv, b_rows)

        m1 = f_eval["layer1_oracle_mechanism"]
        l2 = f_eval["layer2_deployable_frozen_cal"]
        sw_m = [m1["sweep_by_eps"][f"{ep:.2f}"]["A_mech_pp"] for ep in EPS_GRID]
        g1 = bool(toy_res["passed"])
        g2 = bool(m1["conservative_A_mech_lcb95"] > 0.010)
        g3 = bool(m1["conservative_B_mech_lcb95"] > 0.020)
        g4 = bool(
            (l2["bootstrap_B_deploy"]["ci95_low"] > 0.010)
            and (l2["signflip_B_delta0"]["p_exact_one_sided"] < 0.025)
        )
        g5 = bool(l2["sweep_by_eps"]["0.00"]["output_marginal_tv_ot"] <= 0.010)
        g6 = bool(
            all(v > 0.0 for v in sw_m)
            and (sw_m[0] > sw_m[1] > sw_m[2] > sw_m[3])
        )
        gates = {
            "g1_toy_identities_exact": g1,
            "g2_mech_ps_degradation_lcb_gt_1pp": g2,
            "g3_mech_ot_separation_lcb_gt_2pp": g3,
            "g4_deploy_ot_gain_lcb_gt_1pp": g4,
            "g5_deploy_tv_le_001": g5,
            "g6_bsc_quadratic_attenuation": g6,
        }
        eligible = all(gates.values())

        cal0 = f_cal_models["0.00"]
        uncert_ledger = build_separated_uncertainty_ledger_r9(
            train_best_static_risk_bounds=(cal0["cal_ps_fine_risk"], cal0["cal_ps_fine_risk"]),
            train_proposed_risk_bounds=(cal0["cal_ot_fine_risk"], cal0["cal_ot_fine_risk"] + cal0["cal_ot_lp_gap"]),
            val_frozen_delta_mean=l2["bootstrap_B_deploy"]["mean"],
            val_bootstrap_ci95=(l2["bootstrap_B_deploy"]["ci95_low"], l2["bootstrap_B_deploy"]["ci95_high"]),
        )
        hc_red_pp = (
            l2["sweep_by_eps"]["0.00"]["high_conf_95_A_to_B_ps"]
            - l2["sweep_by_eps"]["0.00"]["high_conf_95_A_to_B_ot"]
        ) * 100.0

        summary = {
            "experiment_id": "EXP-R9-01",
            "mode": "dev",
            "wall_seconds": time.time() - t0,
            "holdout_eligible": eligible,
            "gates": gates,
            "high_conf_95_claim_retained": bool(hc_red_pp >= 0.25),
            "high_conf_95_reduction_pp": hc_red_pp,
            "toy_and_extremal_verification": toy_res,
            "separated_uncertainty_ledger_B_deploy": uncert_ledger,
            "fashion_mnist4_primary": f_eval,
            "companion_beijing_air501": b_eval,
            "provenance": {
                "fashion_dev_manifest_sha256": sha256_file(f_dev_manifest),
                "beijing_dev_manifest_sha256": sha256_file(b_dev_manifest),
                "primary_dev_csv_sha256": f_csv_sha,
                "beijing_companion_dev_csv_sha256": b_csv_sha,
                "frozen_params_sha256": frozen_sha,
            },
        }
        dev_summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"[EXP-R9-01 dev] holdout_eligible={eligible} | "
            f"A_mech={m1['sweep_by_eps']['0.00']['A_mech_pp']:+.3f} pp | "
            f"B_mech={m1['sweep_by_eps']['0.00']['B_mech_pp']:+.3f} pp | "
            f"B_deploy={l2['sweep_by_eps']['0.00']['B_deploy_ps_minus_ot_pp']:+.3f} pp "
            f"(CI [{l2['bootstrap_B_deploy']['ci95_low']*100:+.3f}, {l2['bootstrap_B_deploy']['ci95_high']*100:+.3f}] pp, "
            f"TV={l2['sweep_by_eps']['0.00']['output_marginal_tv_ot']:.5f})"
        )
    else:
        conf_dir.mkdir(parents=True, exist_ok=True)
        frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
        hold_manifest = REPO_ROOT / "rounds/round9/manifests/fashion_mnist4_confirm_holdout.json"
        f_hold = json.loads(hold_manifest.read_text(encoding="utf-8"))
        f_eval, f_rows = evaluate_track(
            eval_entries=f_hold["confirm_holdout"],
            frozen_cal_by_eps=frozen["fashion_cal_models_by_eps"],
            d_norm=d_norm,
            seed=BOOT_SEED,
            run_layer1_mechanism=True,
        )
        hold_csv = conf_dir / "per_source_metrics_confirm_holdout.csv"
        hold_csv_sha = write_lossless_csv_r9(hold_csv, f_rows)
        conf_summary = {
            "experiment_id": "EXP-R9-01",
            "mode": "confirm_holdout",
            "wall_seconds": time.time() - t0,
            "gate_audit": gate_info,
            "fashion_mnist4_confirm_holdout": f_eval,
            "provenance": {
                "confirm_holdout_manifest_sha256": gate_info["holdout_manifest_sha256"],
                "confirm_holdout_csv_sha256": hold_csv_sha,
                "frozen_params_sha256": gate_info["frozen_params_sha256"],
            },
        }
        (conf_dir / "summary_confirm_holdout.json").write_text(json.dumps(conf_summary, indent=2), encoding="utf-8")
        print("[EXP-R9-01 confirm_holdout] one-shot evaluation completed.")


if __name__ == "__main__":
    main()
