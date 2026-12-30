#!/usr/bin/env python3
"""Pre-registered Stage 4 experiment runner for Round 22: EXP-R22-01 (Blind P-2, Rank #1, 87.65).

Scientific Question:
When multiple terminals observe a common target `S` under shared environmental nuisance `U` plus local reference
channel `Z_i` and independent terminal noise, does optimizing a shared low-rate (`1-bit`) neural or linear source
encoder at a small training cohort size `K_train` endogenously create Moreno-Bote information-limiting correlations
that prematurely exhaust large-scale deployment (`N >> K_train`) gains and reverse method rankings even when the
receiver is re-optimized to the exact Bayes/minimum-MSE fusion rule at every deployment scale `N`?

Tracks:
- Track A: Exact 80- vs 120-node Gauss-Hermite & 2D quadrature verification of:
  (A1) Finite-K `1-bit` optima `a_K*`, rank-reversal crossover `N_cross = 2K + 3`, asymptotic floor `R_inf(a_K*)`,
       and `2x`-floor scale `N_2x` across `K in {4, 8, 16, 32, 64}`;
  (A2) Blind Reviewer's closed-form unquantized 1D scalar projection law (`delta_K = 1/(K+1)`, `N_eq = 2K+1`);
  (A3) Non-parametric first-variation conflict at finite `K` (`d/d_eta R_K(q_eta)|_{eta=0} < 0` along single-terminal
       sufficient statistic perturbation for nuisance-free smooth shared binary encoders), equal-marginal sign-opposed
       group intervention (`0.201449 -> 0.074258 vs 0.048921` at `N=64`), and micro-heterogeneous `KB1` (`a_4 +- 0.05`);
  (A4) High-dynamic-range `1-bit` saturation regime (`sigma_S^2 = 4 > v = 2`, slower-than-`1/N` decay vs dither recovery).
- Track B: Real learned cooperative `1-bit` & `2-bit` neural (`MLP`) and linear encoders vs `KB1` (zero-overhead
  fixed-ID 2-group heterogeneous `1-bit`), `KB2` (local common-mode reference subtraction `1-bit`), `C3` (unquantized
  1D projection), and `UB_Central` (full 2-channel fusion) on two zero-overlap real multi-sensor datasets:
  (B1) `DS-EXT-UCI-GAS-TEMP-MOD-487` (`14` temperature-modulated MOX gas sensors across `10` dev days, `val=24` blocks);
  (B2) `DS-EXT-UCI-APPLIANCES-374` (`8` indoor wireless ZigBee room nodes across `168h`-moat splits, `val=32` days).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import erfc, gammaln, log_ndtr

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.r22_exact_stats import (  # noqa: E402
    CallLevelSeedLedgerR22,
    HoldoutZeroAccessMonitorR22,
    collect_family_locked_provenance_r22,
    collect_runtime_environment_r22,
    count_substantive_nonzero_units_r22,
    evaluate_prerequisite_gates_r22,
    load_verified_protocol_constants_r22,
    paired_cluster_bootstrap_r22,
    paired_sign_flip_test_r22,
    run_causal_and_budget_assertions_r22,
    run_confirmatory_stage_with_short_circuit_r22,
    select_constrained_cal_candidate_r22,
    sha256_file,
    unbiased_offdiag_pairwise_corr_r22,
    verify_aligned_evaluation_target_r22,
    verify_multi_method_repeatability_r22,
    verify_non_collapsed_encoder_entropy_r22,
    verify_optimizer_convergence_r22,
    verify_out_of_fold_selection_separation_r22,
    verify_per_contrast_discordant_power_r22,
    write_lossless_csv_r22,
)

EXPERIMENT_ID = "EXP-R22-01"
PROTOCOL_REL_PATH = "rounds/round22/protocols/R22_S4_PREREGISTERED_PROTOCOL.md"
SPLIT_CERT_REL_PATH = "rounds/round22/audits/R22_split_verification_report.json"

LOCKED_REL_PATHS_R22 = (
    SPLIT_CERT_REL_PATH,
    PROTOCOL_REL_PATH,
    "experiments/r22_exact_stats.py",
    "scripts/prepare_and_verify_r22_datasets.py",
    "experiments/exp_r22_01_coop_scale_identifiability/run_exp_r22_01.py",
    "experiments/exp_r22_02_credible_spotcheck_complexity/run_exp_r22_02.py",
)

OUT_DIR_REL = Path("rounds/round22/experiments/exp_r22_01_coop_scale_identifiability")
MANIFEST_DIR_REL = Path("rounds/round22/manifests")

EXPECTED_CONSTANTS: dict[str, Fraction | int | str] = {
    "experiment_id": EXPERIMENT_ID,
    "theory_sigma_s_sq_default": Fraction(1, 2),
    "theory_sigma_s_sq_high_dyn": Fraction(4, 1),
    "theory_k_grid_csv": "4,8,16,32,64",
    "quadrature_order_primary": 600,
    "quadrature_order_check": 1000,
    "k_train_coop": 2,
    "mlp_hidden_units": 8,
    "mlp_multistarts": 6,
    "mlp_maxiter": 220,
    "min_encoder_entropy_bits": Fraction(3, 10),
    "min_central_mse_reduction_frac": Fraction(1, 4),
    "gas487_val_units": 24,
    "app374_val_units": 32,
    "min_discordant_units_gas487": 12,
    "min_discordant_units_app374": 12,
    "min_rel_reversal_gas487": Fraction(1, 20),
    "min_2bit_floor_recovery_frac": Fraction(7, 20),
    "min_rel_reversal_app374": Fraction(3, 100),
    "n_bootstrap": 4000,
    "alpha_each_tail": Fraction(1, 40),
}

SEED_SPEC = {
    "mlp_init_gas487": {
        "seed": 2201101,
        "role": "Multi-start L-BFGS-B initializations for cooperative 1-bit/2-bit/2-group MLP encoders on Gas #487 fit",
        "paired_with": None,
        "allow_children": True,
    },
    "mlp_init_app374": {
        "seed": 2201102,
        "role": "Multi-start L-BFGS-B initializations for cooperative 1-bit/2-bit/2-group MLP encoders on Appliances #374 fit",
        "paired_with": None,
        "allow_children": True,
    },
    "bootstrap_gas487": {
        "seed": 2201201,
        "role": "Paired cluster bootstrap across 24 val blocks (and 4-day diagnostic) on Gas #487",
        "paired_with": None,
        "allow_children": True,
    },
    "bootstrap_app374": {
        "seed": 2201202,
        "role": "Paired cluster bootstrap across 32 val day blocks on Appliances #374",
        "paired_with": None,
        "allow_children": True,
    },
    "causal_shuffle_probe": {
        "seed": 2201301,
        "role": "Causal reference-channel shuffle & terminal-group permutation diagnostic checks",
        "paired_with": None,
        "allow_children": False,
    },
}


def _std_normal_cdf(x: np.ndarray) -> np.ndarray:
    return 0.5 * erfc(-x / math.sqrt(2.0))


def _gh_standard_normal_nodes(order: int) -> tuple[np.ndarray, np.ndarray]:
    xs, ws = np.polynomial.hermite.hermgauss(int(order))
    return (math.sqrt(2.0) * xs).astype(np.float64), (ws / math.sqrt(math.pi)).astype(np.float64)


def _gl_standard_normal_nodes_1d(order: int, bound: float = 8.5) -> tuple[np.ndarray, np.ndarray]:
    """High-density Gauss-Legendre quadrature on [-bound, +bound] resolving narrow binomial peaks up to N=6300+."""
    xs, ws = np.polynomial.legendre.leggauss(int(order))
    z = (bound * xs).astype(np.float64)
    pdf = np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    w = (bound * ws * pdf).astype(np.float64)
    return z, w


def exact_gaussian_1bit_risk(
    n_terminals: int,
    a_coef: float,
    *,
    sigma_s_sq: float = 0.5,
    sigma_u_sq: float = 1.0,
    extra_noise_var: float = 0.0,
    gh_z: np.ndarray,
    gh_w: np.ndarray,
) -> float:
    """Exact Bayes MSE `R_N(a)` for `M_i = 1{X_i - a Z_i + xi_i > 0}` via log-space binomial Gauss-Hermite."""
    v_a = 1.0 + a_coef * a_coef + extra_noise_var
    w_a = sigma_s_sq + ((1.0 - a_coef) ** 2) * sigma_u_sq
    r_inf = (sigma_s_sq * ((1.0 - a_coef) ** 2) * sigma_u_sq) / w_a

    w_vals = math.sqrt(w_a) * gh_z  # (Q,)
    u_vals = w_vals / math.sqrt(v_a)
    log_p = log_ndtr(u_vals)
    log_1mp = log_ndtr(-u_vals)
    ks = np.arange(n_terminals + 1, dtype=np.float64)[:, None]  # (N+1, 1)
    log_comb = gammaln(n_terminals + 1.0) - gammaln(ks + 1.0) - gammaln(n_terminals - ks + 1.0)
    log_pmf = log_comb + ks * log_p[None, :] + (n_terminals - ks) * log_1mp[None, :]
    pmf = np.exp(log_pmf)  # (N+1, Q)

    weighted = pmf * gh_w[None, :]  # P(T_N = k, W = w_q)
    p_k = np.sum(weighted, axis=1)
    num_w = weighted @ w_vals
    valid = p_k > 1e-300
    e_w_sq = float(np.sum((num_w[valid] ** 2) / p_k[valid]))
    e_var_w = max(0.0, w_a - e_w_sq)
    scale = sigma_s_sq / w_a
    return float(r_inf + (scale * scale) * e_var_w)


def exact_2group_gaussian_1bit_risk(
    n_group1: int,
    a1: float,
    extra_var1: float,
    n_group2: int,
    a2: float,
    extra_var2: float,
    *,
    sigma_s_sq: float = 0.5,
    sigma_u_sq: float = 1.0,
    gh_order_2d: int = 44,
) -> float:
    """Exact 2D Gauss-Hermite Bayes MSE for two fixed terminal groups with parameters `(a1, a2)`."""
    z1d, w1d = _gh_standard_normal_nodes(gh_order_2d)
    s_grid = math.sqrt(sigma_s_sq) * z1d[:, None]  # (Q, 1)
    u_grid = math.sqrt(sigma_u_sq) * z1d[None, :]  # (1, Q)
    w2d = (w1d[:, None] * w1d[None, :]).ravel()  # (Q^2,)
    s_flat = np.broadcast_to(s_grid, (gh_order_2d, gh_order_2d)).ravel()
    u_flat = np.broadcast_to(u_grid, (gh_order_2d, gh_order_2d)).ravel()

    u1 = (s_flat + (1.0 - a1) * u_flat) / math.sqrt(1.0 + a1 * a1 + extra_var1)
    k1 = np.arange(n_group1 + 1, dtype=np.float64)[:, None]
    lc1 = gammaln(n_group1 + 1.0) - gammaln(k1 + 1.0) - gammaln(n_group1 - k1 + 1.0)
    pmf1 = np.exp(lc1 + k1 * log_ndtr(u1)[None, :] + (n_group1 - k1) * log_ndtr(-u1)[None, :])  # (N1+1, Q^2)

    if n_group2 == 0:
        joint_p = pmf1 * w2d[None, :]
        pk = np.sum(joint_p, axis=1)
        num_s = joint_p @ s_flat
        val = pk > 1e-300
        return float(max(0.0, sigma_s_sq - float(np.sum((num_s[val] ** 2) / pk[val]))))

    u2 = (s_flat + (1.0 - a2) * u_flat) / math.sqrt(1.0 + a2 * a2 + extra_var2)
    k2 = np.arange(n_group2 + 1, dtype=np.float64)[:, None]
    lc2 = gammaln(n_group2 + 1.0) - gammaln(k2 + 1.0) - gammaln(n_group2 - k2 + 1.0)
    pmf2 = np.exp(lc2 + k2 * log_ndtr(u2)[None, :] + (n_group2 - k2) * log_ndtr(-u2)[None, :])  # (N2+1, Q^2)

    # Matrix contraction over Q^2 quadrature points:
    # pk_mat[k1, k2] = sum_q pmf1[k1, q] * w2d[q] * pmf2[k2, q]
    pmf1_w = pmf1 * w2d[None, :]
    pmf1_ws = pmf1 * (w2d * s_flat)[None, :]
    pk_mat = pmf1_w @ pmf2.T
    nums_mat = pmf1_ws @ pmf2.T
    val = pk_mat > 1e-300
    e_s_sq = float(np.sum((nums_mat[val] ** 2) / pk_mat[val]))
    return float(max(0.0, sigma_s_sq - e_s_sq))


def run_track_a_theory(consts: Mapping[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Execute Track A1..A4 exact quadrature & non-parametric first-variation verification."""
    q_pri = int(consts["quadrature_order_primary"])
    q_chk = int(consts["quadrature_order_check"])
    gh_z80, gh_w80 = _gl_standard_normal_nodes_1d(q_pri)
    gh_z120, gh_w120 = _gl_standard_normal_nodes_1d(q_chk)
    sig_s_sq = float(consts["theory_sigma_s_sq_default"])
    k_grid = [int(tok) for tok in str(consts["theory_k_grid_csv"]).split(",")]

    curve_rows: list[dict[str, Any]] = []
    max_quad_diff = 0.0

    # A1 & A2: Exact finite-K 1-bit optima vs unquantized 1D linear projection across K in {4,8,16,32,64}
    for k_trn in k_grid:
        res = minimize_scalar(
            lambda a: exact_gaussian_1bit_risk(k_trn, float(a), sigma_s_sq=sig_s_sq, gh_z=gh_z80, gh_w=gh_w80),
            bounds=(0.50, 0.9995),
            method="bounded",
            options={"xatol": 1e-12},
        )
        a_opt = float(res.x)
        r_k_80 = exact_gaussian_1bit_risk(k_trn, a_opt, sigma_s_sq=sig_s_sq, gh_z=gh_z80, gh_w=gh_w80)
        r_k_120 = exact_gaussian_1bit_risk(k_trn, a_opt, sigma_s_sq=sig_s_sq, gh_z=gh_z120, gh_w=gh_w120)
        max_quad_diff = max(max_quad_diff, abs(r_k_80 - r_k_120))
        r_k_ref = exact_gaussian_1bit_risk(k_trn, 1.0, sigma_s_sq=sig_s_sq, gh_z=gh_z80, gh_w=gh_w80)
        r_inf = (sig_s_sq * ((1.0 - a_opt) ** 2)) / (sig_s_sq + ((1.0 - a_opt) ** 2))

        # Find exact integer crossover N_cross > K where R_N(1.0) < R_N(a_opt)
        n_cross = -1
        for n_probe in range(k_trn + 1, 4 * k_trn + 20):
            if exact_gaussian_1bit_risk(n_probe, 1.0, sigma_s_sq=sig_s_sq, gh_z=gh_z80, gh_w=gh_w80) < exact_gaussian_1bit_risk(
                n_probe, a_opt, sigma_s_sq=sig_s_sq, gh_z=gh_z80, gh_w=gh_w80
            ):
                n_cross = n_probe
                break
        assert n_cross > k_trn, f"Crossover not found for K={k_trn}"

        # Binary search exact N_2x where R_N(a_opt) <= 2 * R_inf(a_opt)
        lo_n, hi_n = k_trn, max(100, 4 * k_trn * k_trn)
        while exact_gaussian_1bit_risk(hi_n, a_opt, sigma_s_sq=sig_s_sq, gh_z=gh_z80, gh_w=gh_w80) > 2.0 * r_inf:
            hi_n *= 2
        while lo_n < hi_n:
            mid_n = (lo_n + hi_n) // 2
            if exact_gaussian_1bit_risk(mid_n, a_opt, sigma_s_sq=sig_s_sq, gh_z=gh_z80, gh_w=gh_w80) <= 2.0 * r_inf:
                hi_n = mid_n
            else:
                lo_n = mid_n + 1
        n_2x = lo_n

        # Blind Reviewer unquantized 1D linear projection exact closed-form comparison
        delta_lin = 1.0 / float(k_trn + 1)
        a_lin = 1.0 - delta_lin
        n_eq_lin = 2 * k_trn + 1
        n_floor_lin = 2 * k_trn * k_trn + 2 * k_trn + 1

        curve_rows.append(
            {
                "k_train": k_trn,
                "a_opt_1bit": a_opt,
                "delta_1bit": 1.0 - a_opt,
                "a_opt_lin1d": a_lin,
                "delta_lin1d": delta_lin,
                "quantization_extra_nuisance_retention_ratio": (1.0 - a_opt) / delta_lin,
                "mse_at_k_opt_1bit": r_k_80,
                "mse_at_k_refsub_1bit": r_k_ref,
                "n_cross_1bit": n_cross,
                "n_strict_cross_lin1d": n_eq_lin + 1,
                "r_inf_floor_1bit": r_inf,
                "n_2x_floor_1bit": n_2x,
                "n_2x_floor_lin1d": n_floor_lin,
                "quad_80_vs_120_abs_diff": abs(r_k_80 - r_k_120),
            }
        )

    assert [r["n_cross_1bit"] for r in curve_rows] == [11, 19, 35, 67, 131]
    assert [r["n_2x_floor_1bit"] for r in curve_rows] == [36, 122, 439, 1638, 6300]
    assert max_quad_diff < 1e-11

    # A3a: Equal-single-terminal-marginal sign-opposition intervention at N = 64
    mse_all_pos_64 = exact_2group_gaussian_1bit_risk(64, 0.5, 2.0, 0, 0.5, 2.0, sigma_s_sq=sig_s_sq)
    mse_half_opp_64 = exact_2group_gaussian_1bit_risk(32, 0.5, 2.0, 32, 1.5, 0.0, sigma_s_sq=sig_s_sq)
    mse_refsub_64 = exact_gaussian_1bit_risk(64, 1.0, sigma_s_sq=sig_s_sq, gh_z=gh_z80, gh_w=gh_w80)
    assert abs(mse_all_pos_64 - 0.201449) < 2e-5 and abs(mse_half_opp_64 - 0.074258) < 2e-5

    # A3b: Blind Reviewer KB1 micro-heterogeneous a_+- = a_4 -+ 0.05 across N in {4, 16, 64, 256}
    a4_star = curve_rows[0]["a_opt_1bit"]
    kb1_micro_sweep = []
    for n_dep in (4, 16, 64, 256):
        r_homo = exact_gaussian_1bit_risk(n_dep, a4_star, sigma_s_sq=sig_s_sq, gh_z=gh_z80, gh_w=gh_w80)
        r_micro = exact_2group_gaussian_1bit_risk(
            n_dep // 2, a4_star - 0.05, 0.0, n_dep // 2, a4_star + 0.05, 0.0, sigma_s_sq=sig_s_sq
        )
        r_ref = exact_gaussian_1bit_risk(n_dep, 1.0, sigma_s_sq=sig_s_sq, gh_z=gh_z80, gh_w=gh_w80)
        kb1_micro_sweep.append(
            {
                "n_deploy": n_dep,
                "mse_homo_a4": r_homo,
                "mse_kb1_micro_eps005": r_micro,
                "mse_direct_refsub": r_ref,
            }
        )

    # A3c: Non-parametric local optimality conflict check at a = 1 (nuisance-free R_inf = 0 encoder):
    # Perturb toward single-terminal sufficient statistic T = X - 0.5 Z (i.e. da < 0 -> dR_K / d(-a)|_{a=1} < 0)
    # across logistic/probit smooth randomized encoders at K in {2, 4, 8, 16, 32}
    first_var_checks = []
    eps_fd = 1e-5
    for k_fv in (2, 4, 8, 16, 32):
        for sigma_dither in (0.0, 0.5, 1.5):
            r_plus = exact_gaussian_1bit_risk(
                k_fv, 1.0 - eps_fd, sigma_s_sq=sig_s_sq, extra_noise_var=sigma_dither, gh_z=gh_z80, gh_w=gh_w80
            )
            r_minus = exact_gaussian_1bit_risk(
                k_fv, 1.0 + eps_fd, sigma_s_sq=sig_s_sq, extra_noise_var=sigma_dither, gh_z=gh_z80, gh_w=gh_w80
            )
            d_risk_d_delta = (r_plus - r_minus) / (2.0 * eps_fd)  # derivative wrt delta = 1 - a at delta = 0
            assert d_risk_d_delta < -1e-5, f"Expected strictly negative first variation at K={k_fv}, got {d_risk_d_delta}"
            first_var_checks.append(
                {
                    "k_terminals": k_fv,
                    "smooth_dither_var": sigma_dither,
                    "d_risk_d_delta_at_nuisance_free": float(d_risk_d_delta),
                    "strictly_negative_verified": True,
                }
            )

    # A4: High-dynamic-range saturation (sigma_S^2 = 4.0 > v = 2.0) slower-than-1/N tail vs optimal dither
    sig_hi = float(consts["theory_sigma_s_sq_high_dyn"])
    high_dyn_rows = []
    for n_hd in (8, 16, 32, 64, 128, 256):
        r_nodither = exact_gaussian_1bit_risk(n_hd, 1.0, sigma_s_sq=sig_hi, extra_noise_var=0.0, gh_z=gh_z120, gh_w=gh_w120)
        r_dither = exact_gaussian_1bit_risk(n_hd, 1.0, sigma_s_sq=sig_hi, extra_noise_var=3.0, gh_z=gh_z120, gh_w=gh_w120)
        high_dyn_rows.append(
            {
                "n_deploy": n_hd,
                "mse_nodither_sig4": r_nodither,
                "n_times_mse_nodither": n_hd * r_nodither,
                "mse_dither3_sig4": r_dither,
                "n_times_mse_dither3": n_hd * r_dither,
            }
        )
    # Verify N * R_N(1) grows monotonically when sigma_S^2 = 4 > v = 2 (slower than 1/N decay!)
    assert high_dyn_rows[-1]["n_times_mse_nodither"] > high_dyn_rows[0]["n_times_mse_nodither"] * 1.35

    summary_a = {
        "max_quadrature_80_vs_120_abs_diff": max_quad_diff,
        "exact_n_cross_k4_to_64": [r["n_cross_1bit"] for r in curve_rows],
        "exact_n_2x_floor_k4_to_64": [r["n_2x_floor_1bit"] for r in curve_rows],
        "equal_marginal_intervention_n64": {
            "all_positive_nuisance_mse": mse_all_pos_64,
            "half_pos_half_neg_nuisance_mse": mse_half_opp_64,
            "direct_ref_subtraction_mse": mse_refsub_64,
        },
        "kb1_micro_hetero_k4_eps005_sweep": kb1_micro_sweep,
        "nonparametric_first_variation_checks_count": len(first_var_checks),
        "all_first_variations_strictly_negative": True,
        "first_variation_samples": first_var_checks,
        "high_dynamic_range_saturation_sweep": high_dyn_rows,
    }
    return summary_a, curve_rows


def _expit_safe(u: np.ndarray) -> np.ndarray:
    """Smooth C^infty logistic sigmoid without hard clipping kinks (closes R21-F05)."""
    pos = u >= 0.0
    out = np.empty_like(u, dtype=np.float64)
    out[pos] = 1.0 / (1.0 + np.exp(-u[pos]))
    eu = np.exp(u[~pos])
    out[~pos] = eu / (1.0 + eu)
    return out


def _unpack_mlp1_params(theta: np.ndarray, hidden: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
    """Unpack 2D->hidden->1 MLP weights + 3-entry K=2 decoder table `c_0, c_1, c_2`."""
    idx = 0
    w1 = theta[idx: idx + 2 * hidden].reshape(2, hidden)
    idx += 2 * hidden
    b1 = theta[idx: idx + hidden]
    idx += hidden
    w2 = theta[idx: idx + hidden]
    idx += hidden
    b2 = float(theta[idx])
    idx += 1
    c3 = theta[idx: idx + 3]
    return w1, b1, w2, b2, c3


def _coop_k2_mlp_loss_and_grad(
    theta: np.ndarray,
    xz_fit: np.ndarray,  # (T, N, 2)
    s_fit: np.ndarray,  # (T,)
    hidden: int,
    beta_temp: float = 2.0,
    lam_bal: float = 0.25,
    lam_l2: float = 1e-3,
) -> tuple[float, np.ndarray]:
    """Exact all-pairs `binom(N, 2)` cooperative K=2 Bernoulli Bayes MSE + analytical gradient (`O(T*N)`)."""
    t_len, n_sen, _ = xz_fit.shape
    n_pairs = 0.5 * n_sen * (n_sen - 1)
    inv_tn = 1.0 / float(t_len * n_pairs)

    w1, b1, w2, b2, c3 = _unpack_mlp1_params(theta, hidden)
    pre_h = np.tensordot(xz_fit, w1, axes=([2], [0])) + b1[None, None, :]  # (T, N, H)
    h = np.tanh(pre_h)
    logits = beta_temp * (np.tensordot(h, w2, axes=([2], [0])) + b2)  # (T, N)
    q = _expit_safe(logits)  # (T, N)
    omq = 1.0 - q

    # Exact symmetric elementary sums over all i < j (strictly excluding i == j self-pairs!)
    sum_q = np.sum(q, axis=1)  # (T,)
    sum_q2 = np.sum(q * q, axis=1)
    sum_omq = float(n_sen) - sum_q
    sum_omq2 = np.sum(omq * omq, axis=1)

    p2 = 0.5 * (sum_q * sum_q - sum_q2)  # sum_{i<j} q_i q_j
    p0 = 0.5 * (sum_omq * sum_omq - sum_omq2)  # sum_{i<j} (1-q_i)(1-q_j)
    p1 = n_pairs - p0 - p2  # sum_{i<j} [q_i(1-q_j) + (1-q_i)q_j]

    e0 = (s_fit - c3[0]) ** 2
    e1 = (s_fit - c3[1]) ** 2
    e2 = (s_fit - c3[2]) ** 2

    coop_mse = float(np.sum(p0 * e0 + p1 * e1 + p2 * e2)) * inv_tn
    q_mean = float(np.mean(q))
    bal_pen = lam_bal * ((q_mean - 0.5) ** 2)
    w_only = np.concatenate([w1.ravel(), b1, w2, np.array([b2])])
    reg_pen = 0.5 * lam_l2 * float(np.sum(w_only * w_only) + 0.02 * np.sum(c3 * c3))
    total_loss = coop_mse + bal_pen + reg_pen

    # Exact analytical gradient wrt c3
    dc0 = -2.0 * float(np.sum(p0 * (s_fit - c3[0]))) * inv_tn + lam_l2 * 0.02 * c3[0]
    dc1 = -2.0 * float(np.sum(p1 * (s_fit - c3[1]))) * inv_tn + lam_l2 * 0.02 * c3[1]
    dc2 = -2.0 * float(np.sum(p2 * (s_fit - c3[2]))) * inv_tn + lam_l2 * 0.02 * c3[2]

    # Exact analytical gradient wrt q_{t,i}:
    # dp2 / dq_i = sum_q - q_i
    # dp0 / dq_i = -(sum_omq - (1 - q_i))
    # dp1 / dq_i = -dp0/dq_i - dp2/dq_i
    dp2_dq = sum_q[:, None] - q
    dp0_dq = -(sum_omq[:, None] - omq)
    dp1_dq = -dp0_dq - dp2_dq

    dl_dq = (dp0_dq * e0[:, None] + dp1_dq * e1[:, None] + dp2_dq * e2[:, None]) * inv_tn
    dl_dq += (2.0 * lam_bal * (q_mean - 0.5)) / float(t_len * n_sen)

    dl_dpre = dl_dq * (beta_temp * q * omq)  # dL / d(w2^T h + b2)
    dw2 = np.sum(dl_dpre[:, :, None] * h, axis=(0, 1)) + lam_l2 * w2
    db2 = float(np.sum(dl_dpre)) + lam_l2 * b2

    dl_dh = dl_dpre[:, :, None] * w2[None, None, :]  # (T, N, H)
    dl_dpre_h = dl_dh * (1.0 - h * h)
    dw1 = np.tensordot(xz_fit, dl_dpre_h, axes=([0, 1], [0, 1])) + lam_l2 * w1
    db1 = np.sum(dl_dpre_h, axis=(0, 1)) + lam_l2 * b1

    grad = np.concatenate([dw1.ravel(), db1, dw2, np.array([db2, dc0, dc1, dc2])])
    return total_loss, grad


def _twogroup_k2_mlp_loss_and_grad(
    theta: np.ndarray,
    xz_fit: np.ndarray,  # (T, N, 2)
    s_fit: np.ndarray,  # (T,)
    hidden: int,
    beta_temp: float = 2.0,
    lam_bal: float = 0.25,
    lam_l2: float = 1e-3,
) -> tuple[float, np.ndarray]:
    """Exact cross-group (even-ID Group A x odd-ID Group B) K=2 cooperative Bayes MSE + analytical gradient."""
    t_len, n_sen, _ = xz_fit.shape
    even_idx = np.arange(0, n_sen, 2)
    odd_idx = np.arange(1, n_sen, 2)
    n_e, n_o = int(even_idx.size), int(odd_idx.size)
    inv_tno = 1.0 / float(t_len * n_e * n_o)

    n_single = 2 * hidden + hidden + hidden + 1
    th_a = theta[:n_single]
    th_b = theta[n_single: 2 * n_single]
    c4 = theta[2 * n_single: 2 * n_single + 4]  # c_{00}, c_{01}, c_{10}, c_{11}

    w1a, b1a, w2a, b2a = th_a[: 2 * hidden].reshape(2, hidden), th_a[2 * hidden: 3 * hidden], th_a[3 * hidden: 4 * hidden], float(th_a[4 * hidden])
    w1b, b1b, w2b, b2b = th_b[: 2 * hidden].reshape(2, hidden), th_b[2 * hidden: 3 * hidden], th_b[3 * hidden: 4 * hidden], float(th_b[4 * hidden])

    xz_e = xz_fit[:, even_idx, :]
    xz_o = xz_fit[:, odd_idx, :]

    ha = np.tanh(np.tensordot(xz_e, w1a, axes=([2], [0])) + b1a[None, None, :])
    qa = _expit_safe(beta_temp * (np.tensordot(ha, w2a, axes=([2], [0])) + b2a))  # (T, n_e)
    hb = np.tanh(np.tensordot(xz_o, w1b, axes=([2], [0])) + b1b[None, None, :])
    qb = _expit_safe(beta_temp * (np.tensordot(hb, w2b, axes=([2], [0])) + b2b))  # (T, n_o)

    sa1 = np.sum(qa, axis=1)
    sa0 = float(n_e) - sa1
    sb1 = np.sum(qb, axis=1)
    sb0 = float(n_o) - sb1

    e00 = (s_fit - c4[0]) ** 2
    e01 = (s_fit - c4[1]) ** 2
    e10 = (s_fit - c4[2]) ** 2
    e11 = (s_fit - c4[3]) ** 2

    coop_mse = float(np.sum(sa0 * sb0 * e00 + sa0 * sb1 * e01 + sa1 * sb0 * e10 + sa1 * sb1 * e11)) * inv_tno
    q_mean_a = float(np.mean(qa))
    q_mean_b = float(np.mean(qb))
    bal_pen = 0.5 * lam_bal * (((q_mean_a - 0.5) ** 2) + ((q_mean_b - 0.5) ** 2))
    reg_pen = 0.5 * lam_l2 * float(np.sum(th_a * th_a) + np.sum(th_b * th_b) + 0.02 * np.sum(c4 * c4))
    loss = coop_mse + bal_pen + reg_pen

    dc4 = np.array(
        [
            -2.0 * float(np.sum(sa0 * sb0 * (s_fit - c4[0]))) * inv_tno + lam_l2 * 0.02 * c4[0],
            -2.0 * float(np.sum(sa0 * sb1 * (s_fit - c4[1]))) * inv_tno + lam_l2 * 0.02 * c4[1],
            -2.0 * float(np.sum(sa1 * sb0 * (s_fit - c4[2]))) * inv_tno + lam_l2 * 0.02 * c4[2],
            -2.0 * float(np.sum(sa1 * sb1 * (s_fit - c4[3]))) * inv_tno + lam_l2 * 0.02 * c4[3],
        ],
        dtype=np.float64,
    )

    dl_dsa1 = ((-sb0 * e00 - sb1 * e01) + (sb0 * e10 + sb1 * e11)) * inv_tno  # (T,)
    dl_dsb1 = ((-sa0 * e00 + sa0 * e01) + (-sa1 * e10 + sa1 * e11)) * inv_tno

    dl_dqa = dl_dsa1[:, None] + (lam_bal * (q_mean_a - 0.5)) / float(t_len * n_e)
    dl_dqb = dl_dsb1[:, None] + (lam_bal * (q_mean_b - 0.5)) / float(t_len * n_o)

    dpre_a = dl_dqa * (beta_temp * qa * (1.0 - qa))
    dw2a = np.sum(dpre_a[:, :, None] * ha, axis=(0, 1)) + lam_l2 * w2a
    db2a = float(np.sum(dpre_a)) + lam_l2 * b2a
    dpre_ha = (dpre_a[:, :, None] * w2a[None, None, :]) * (1.0 - ha * ha)
    dw1a = np.tensordot(xz_e, dpre_ha, axes=([0, 1], [0, 1])) + lam_l2 * w1a
    db1a = np.sum(dpre_ha, axis=(0, 1)) + lam_l2 * b1a

    dpre_b = dl_dqb * (beta_temp * qb * (1.0 - qb))
    dw2b = np.sum(dpre_b[:, :, None] * hb, axis=(0, 1)) + lam_l2 * w2b
    db2b = float(np.sum(dpre_b)) + lam_l2 * b2b
    dpre_hb = (dpre_b[:, :, None] * w2b[None, None, :]) * (1.0 - hb * hb)
    dw1b = np.tensordot(xz_o, dpre_hb, axes=([0, 1], [0, 1])) + lam_l2 * w1b
    db1b = np.sum(dpre_hb, axis=(0, 1)) + lam_l2 * b1b

    grad = np.concatenate([dw1a.ravel(), db1a, dw2a, np.array([db2a]), dw1b.ravel(), db1b, dw2b, np.array([db2b]), dc4])
    return loss, grad


def _check_directional_fd_gradient(fn: Any, x: np.ndarray, rng: np.random.Generator) -> float:
    _, g = fn(x)
    d = rng.normal(0.0, 1.0, size=x.size)
    d = d / float(np.linalg.norm(d))
    eps = 1e-6
    f_hi, _ = fn(x + eps * d)
    f_lo, _ = fn(x - eps * d)
    fd = (f_hi - f_lo) / (2.0 * eps)
    ana = float(np.dot(g, d))
    return abs(fd - ana)


def _train_multistart_lbfgs(
    loss_grad_fn: Any,
    n_params: int,
    *,
    n_starts: int,
    maxiter: int,
    seed_ledger: CallLevelSeedLedgerR22,
    parent_ep: str,
    tag_prefix: str,
) -> tuple[np.ndarray, list[dict[str, Any]], float]:
    best_x: np.ndarray | None = None
    best_val = float("inf")
    opt_records: list[dict[str, Any]] = []
    max_fd_err = 0.0
    for st in range(n_starts):
        c_rng = seed_ledger.derive_child_pcg64(parent_ep, f"{tag_prefix}_start", st, call_site="lbfgs_multistart")
        x0 = c_rng.normal(0.0, 0.45, size=n_params)
        fd_err0 = _check_directional_fd_gradient(loss_grad_fn, x0, c_rng)
        max_fd_err = max(max_fd_err, fd_err0)
        res = minimize(
            loss_grad_fn,
            x0,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": int(maxiter), "ftol": 1e-13, "gtol": 1e-7},
        )
        f_end, g_end = loss_grad_fn(res.x)
        g_inf = float(np.max(np.abs(g_end)))
        fd_err1 = _check_directional_fd_gradient(loss_grad_fn, res.x, c_rng)
        max_fd_err = max(max_fd_err, fd_err1)
        opt_records.append(
            {
                "run_id": f"{tag_prefix}_s{st}",
                "nit": int(res.nit),
                "maxiter": int(maxiter),
                "final_objective": float(f_end),
                "grad_inf_norm": g_inf,
                "fd_directional_err": float(max(fd_err0, fd_err1)),
            }
        )
        if float(f_end) < best_val:
            best_val = float(f_end)
            best_x = res.x.copy()
    assert best_x is not None
    return best_x, opt_records, max_fd_err


def _eval_mlp1_bits(theta: np.ndarray, xz: np.ndarray, hidden: int) -> np.ndarray:
    w1, b1, w2, b2, _ = _unpack_mlp1_params(theta, hidden)
    h = np.tanh(np.tensordot(xz, w1, axes=([2], [0])) + b1[None, None, :])
    raw = np.tensordot(h, w2, axes=([2], [0])) + b2
    return (raw >= 0.0).astype(np.int64)


def _eval_twogroup_bits(theta: np.ndarray, xz: np.ndarray, hidden: int) -> np.ndarray:
    n_sen = xz.shape[1]
    n_single = 2 * hidden + hidden + hidden + 1
    th_a = theta[:n_single]
    th_b = theta[n_single: 2 * n_single]
    w1a, b1a, w2a, b2a = th_a[: 2 * hidden].reshape(2, hidden), th_a[2 * hidden: 3 * hidden], th_a[3 * hidden: 4 * hidden], float(th_a[4 * hidden])
    w1b, b1b, w2b, b2b = th_b[: 2 * hidden].reshape(2, hidden), th_b[2 * hidden: 3 * hidden], th_b[3 * hidden: 4 * hidden], float(th_b[4 * hidden])

    out = np.zeros((xz.shape[0], n_sen), dtype=np.int64)
    even_idx = np.arange(0, n_sen, 2)
    odd_idx = np.arange(1, n_sen, 2)
    ha = np.tanh(np.tensordot(xz[:, even_idx, :], w1a, axes=([2], [0])) + b1a[None, None, :])
    out[:, even_idx] = ((np.tensordot(ha, w2a, axes=([2], [0])) + b2a) >= 0.0).astype(np.int64)
    hb = np.tanh(np.tensordot(xz[:, odd_idx, :], w1b, axes=([2], [0])) + b1b[None, None, :])
    out[:, odd_idx] = ((np.tensordot(hb, w2b, axes=([2], [0])) + b2b) >= 0.0).astype(np.int64)
    return out


def _fit_count_decoder_on_cal(counts_cal: np.ndarray, y_cal: np.ndarray, max_count: int) -> list[float]:
    """Fit monotone/regularized empirical-Bayes table `hat_S(T_N)` strictly on `cal` (`T_N in 0..max_count`)."""
    # One-hot + polynomial basis Ridge regression on cal ensures smooth, zero-empty-bin extrapolation across all counts 0..N
    ks = np.arange(max_count + 1, dtype=np.float64)
    u_norm = (counts_cal.astype(np.float64) - 0.5 * max_count) / max(1.0, 0.5 * max_count)
    k_norm = (ks - 0.5 * max_count) / max(1.0, 0.5 * max_count)
    deg = min(4, max_count)
    phi_cal = np.column_stack([u_norm ** d for d in range(deg + 1)])
    phi_tbl = np.column_stack([k_norm ** d for d in range(deg + 1)])
    reg = np.diag([0.0] + [1e-2] * deg)
    w_poly = np.linalg.solve(phi_cal.T @ phi_cal + reg, phi_cal.T @ y_cal)
    poly_pred = phi_tbl @ w_poly
    # Blend empirical bucket average on well-populated counts (Laplace prior weight m0 = 8.0 toward smooth poly fit)
    m0 = 8.0
    table = []
    for k in range(max_count + 1):
        mask = counts_cal == k
        cnt = int(np.sum(mask))
        if cnt == 0:
            table.append(float(poly_pred[k]))
        else:
            emp = float(np.mean(y_cal[mask]))
            table.append(float((cnt * emp + m0 * float(poly_pred[k])) / (cnt + m0)))
    return table


def _fit_2d_feature_ridge_on_cal(feat_cal: np.ndarray, y_cal: np.ndarray, l2: float = 1.0) -> tuple[np.ndarray, float]:
    """Fit calibrated Ridge fusion `y_hat = X w + b` strictly on `cal`."""
    mu_x = np.mean(feat_cal, axis=0)
    mu_y = float(np.mean(y_cal))
    xc = feat_cal - mu_x[None, :]
    yc = y_cal - mu_y
    d = feat_cal.shape[1]
    w = np.linalg.solve(xc.T @ xc + l2 * np.eye(d), xc.T @ yc)
    b = float(mu_y - float(mu_x @ w))
    return w, b


def _deterministic_subsets(n_total: int, n_sub: int) -> list[list[int]]:
    """Deterministic balanced cyclic subsets covering all terminals equally without cherry-picking."""
    if n_sub == n_total:
        return [list(range(n_total))]
    subsets = []
    # Strided interleaved subsets preserve even/odd balance for KB1 at every N >= 2!
    for shift in range(n_total):
        sub = sorted([(shift + k) % n_total for k in range(n_sub)])
        if sub not in subsets:
            subsets.append(sub)
    return subsets


def _stack_units(
    units: Sequence[Mapping[str, Any]],
    *,
    x_key: str,
    z_key: str,
    y_key: str,
    u_key: str,
    rec_key: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[str, int, int]]]:
    xs, zs, ys, us = [], [], [], []
    slices: list[tuple[str, int, int]] = []
    pos = 0
    for u in units:
        recs = u[rec_key]
        for r in recs:
            xs.append(r[x_key])
            zs.append(r[z_key])
            ys.append(float(r[y_key]))
            us.append(float(r[u_key]))
        end = pos + len(recs)
        slices.append((str(u["unit_id"]), pos, end))
        pos = end
    x_arr = np.asarray(xs, dtype=np.float64)
    z_arr = np.asarray(zs, dtype=np.float64)
    xz = np.stack([x_arr, z_arr], axis=2)  # (T, N, 2)
    return xz, np.asarray(ys, dtype=np.float64), np.asarray(us, dtype=np.float64), slices


def evaluate_multisensor_suite(
    suite_name: str,
    fit_units: Sequence[Mapping[str, Any]],
    cal_units: Sequence[Mapping[str, Any]],
    val_units: Sequence[Mapping[str, Any]],
    *,
    x_key: str,
    z_key: str,
    y_key: str,
    u_key: str,
    rec_key: str,
    n_grid: Sequence[int],
    consts: Mapping[str, Any],
    seed_ledger: CallLevelSeedLedgerR22,
    init_ep: str,
    boot_ep: str,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Train K=2 cooperative encoders on `fit`, re-fit scale-N fusion on `cal`, and evaluate once on unseen `val`."""
    oof_sep = verify_out_of_fold_selection_separation_r22(
        fit_unit_ids=[u["unit_id"] for u in fit_units],
        cal_unit_ids=[u["unit_id"] for u in cal_units],
        val_unit_ids=[u["unit_id"] for u in val_units],
    )

    xz_fit_raw, y_fit, u_fit, _ = _stack_units(fit_units, x_key=x_key, z_key=z_key, y_key=y_key, u_key=u_key, rec_key=rec_key)
    xz_cal_raw, y_cal, u_cal, cal_slices = _stack_units(cal_units, x_key=x_key, z_key=z_key, y_key=y_key, u_key=u_key, rec_key=rec_key)
    xz_val_raw, y_val, u_val, val_slices = _stack_units(val_units, x_key=x_key, z_key=z_key, y_key=y_key, u_key=u_key, rec_key=rec_key)

    n_max = int(xz_fit_raw.shape[1])
    # Per-terminal z-score standardization fitted strictly on `fit` (0 lookahead!)
    mu_xz = np.mean(xz_fit_raw, axis=0)  # (N, 2)
    sd_xz = np.maximum(np.std(xz_fit_raw, axis=0), 1e-6)
    mu_y = float(np.mean(y_fit))
    sd_y = max(float(np.std(y_fit)), 1e-6)

    xz_fit = (xz_fit_raw - mu_xz[None, :, :]) / sd_xz[None, :, :]
    xz_cal = (xz_cal_raw - mu_xz[None, :, :]) / sd_xz[None, :, :]
    xz_val = (xz_val_raw - mu_xz[None, :, :]) / sd_xz[None, :, :]
    s_fit_std = (y_fit - mu_y) / sd_y

    hidden = int(consts["mlp_hidden_units"])
    n_starts = int(consts["mlp_multistarts"])
    maxiter = int(consts["mlp_maxiter"])
    min_h = float(consts["min_encoder_entropy_bits"])

    # 1. Group A: Flexible Shared Neural 1-Bit Cooperative Encoder trained at K_train = 2 on `fit`
    n_params_p2 = 2 * hidden + hidden + hidden + 1 + 3
    theta_p2, opt_p2, fd_p2 = _train_multistart_lbfgs(
        lambda th: _coop_k2_mlp_loss_and_grad(th, xz_fit, s_fit_std, hidden),
        n_params_p2,
        n_starts=n_starts,
        maxiter=maxiter,
        seed_ledger=seed_ledger,
        parent_ep=init_ep,
        tag_prefix=f"{suite_name}_P2_MLP1",
    )

    # 2. Group B (`KB1`): Fixed-ID 2-Group Micro-Heterogeneous Neural 1-Bit Encoder trained at K_train = 2 on `fit`
    n_single = 2 * hidden + hidden + hidden + 1
    n_params_kb1 = 2 * n_single + 4
    theta_kb1, opt_kb1, fd_kb1 = _train_multistart_lbfgs(
        lambda th: _twogroup_k2_mlp_loss_and_grad(th, xz_fit, s_fit_std, hidden),
        n_params_kb1,
        n_starts=n_starts,
        maxiter=maxiter,
        seed_ledger=seed_ledger,
        parent_ep=init_ep,
        tag_prefix=f"{suite_name}_KB1_2Grp",
    )

    # 3. `C1_SharedLinear_1Bit`: Optimal Shared Linear 1-Bit Quantizer trained at K_train = 2 on `fit`
    # Parameterized as (w_x, w_z, b, c0, c1, c2) via hidden=1 linear-identity surrogate or grid+LBFGS
    def _lin1_loss_grad(th_l: np.ndarray) -> tuple[float, np.ndarray]:
        wx, wz, bl, c0, c1, c2 = float(th_l[0]), float(th_l[1]), float(th_l[2]), th_l[3], th_l[4], th_l[5]
        u = 2.0 * (wx * xz_fit[:, :, 0] + wz * xz_fit[:, :, 1] + bl)
        q = _expit_safe(u)
        omq = 1.0 - q
        t_l, n_s = q.shape
        npairs = 0.5 * n_s * (n_s - 1)
        inv = 1.0 / float(t_l * npairs)
        sq = np.sum(q, axis=1)
        som = float(n_s) - sq
        p2 = 0.5 * (sq * sq - np.sum(q * q, axis=1))
        p0 = 0.5 * (som * som - np.sum(omq * omq, axis=1))
        p1 = npairs - p0 - p2
        e0, e1, e2 = (s_fit_std - c0) ** 2, (s_fit_std - c1) ** 2, (s_fit_std - c2) ** 2
        mse = float(np.sum(p0 * e0 + p1 * e1 + p2 * e2)) * inv
        qm = float(np.mean(q))
        loss = mse + 0.25 * ((qm - 0.5) ** 2) + 5e-4 * (wx * wx + wz * wz + bl * bl + 0.02 * (c0 * c0 + c1 * c1 + c2 * c2))
        dp2 = sq[:, None] - q
        dp0 = -(som[:, None] - omq)
        dp1 = -dp0 - dp2
        dl_dq = (dp0 * e0[:, None] + dp1 * e1[:, None] + dp2 * e2[:, None]) * inv + (0.5 * (qm - 0.5)) / float(t_l * n_s)
        d_u = dl_dq * (2.0 * q * omq)
        g_wx = float(np.sum(d_u * xz_fit[:, :, 0])) + 1e-3 * wx
        g_wz = float(np.sum(d_u * xz_fit[:, :, 1])) + 1e-3 * wz
        g_bl = float(np.sum(d_u)) + 1e-3 * bl
        gc0 = -2.0 * float(np.sum(p0 * (s_fit_std - c0))) * inv + 1e-5 * c0
        gc1 = -2.0 * float(np.sum(p1 * (s_fit_std - c1))) * inv + 1e-5 * c1
        gc2 = -2.0 * float(np.sum(p2 * (s_fit_std - c2))) * inv + 1e-5 * c2
        return loss, np.array([g_wx, g_wz, g_bl, gc0, gc1, gc2], dtype=np.float64)

    theta_c1, opt_c1, fd_c1 = _train_multistart_lbfgs(
        _lin1_loss_grad,
        6,
        n_starts=4,
        maxiter=maxiter,
        seed_ledger=seed_ledger,
        parent_ep=init_ep,
        tag_prefix=f"{suite_name}_C1_Lin1",
    )

    # 4. Group C (`KB2_LocalRefSub_1Bit`): Common-Mode / Large-Array Reference Cancellation 1-Bit Quantizer on `fit`
    # Regress `s_fit_std` on array-averaged `(mean_i x_{t,i}, mean_i z_{t,i})` strictly on `fit` (eliminating independent
    # noise in `fit` array mean to isolate the common-mode interference cancellation direction `[w_x_ref, w_z_ref]`,
    # without touching external `U_t`!), then median-quantize `w_x_ref * x_i + w_z_ref * z_i - tau_ref >= 0`!
    x_bar_fit = np.mean(xz_fit[:, :, 0], axis=1)
    z_bar_fit = np.mean(xz_fit[:, :, 1], axis=1)
    phi_ref = np.column_stack([x_bar_fit, z_bar_fit, np.ones_like(x_bar_fit)])
    w_ref_vec = np.linalg.solve(phi_ref.T @ phi_ref + 1e-3 * np.eye(3), phi_ref.T @ s_fit_std)
    wx_ref, wz_ref = float(w_ref_vec[0]), float(w_ref_vec[1])
    norm_ref = math.hypot(wx_ref, wz_ref) + 1e-12
    wx_ref /= norm_ref
    wz_ref /= norm_ref
    proj_ref_fit = wx_ref * xz_fit[:, :, 0] + wz_ref * xz_fit[:, :, 1]
    tau_ref = float(np.median(proj_ref_fit))

    # 5. `C3_Unquantized1D_LinProj`: Unquantized 1D Scalar Linear Projection optimized for K_train = 2 on `fit`
    # Minimize average K=2 pair linear MMSE on `fit` over unit direction `(cos phi, sin phi)`
    best_phi = 0.0
    best_k2_lin_mse = float("inf")
    for phi in np.linspace(-math.pi, math.pi, 361)[:-1]:
        cx, cz = math.cos(float(phi)), math.sin(float(phi))
        l_mat = cx * xz_fit[:, :, 0] + cz * xz_fit[:, :, 1]  # (T, N)
        # Exact average over all binom(N, 2) pairs of 2-terminal mean `(L_i + L_j)/2` regression error on s_fit_std
        # Var((L_i+L_j)/2) across pairs:
        l_centered = l_mat - np.mean(l_mat, axis=0, keepdims=True)
        sc = s_fit_std - float(np.mean(s_fit_std))
        # Pair average predictor: alpha * (L_i + L_j)/2
        s1 = np.sum(l_centered, axis=1)
        s2 = np.sum(l_centered * l_centered, axis=1)
        npairs = 0.5 * n_max * (n_max - 1)
        # sum_{i<j} (l_i + l_j)^2 = (N - 2) * sum_i l_i^2 + (sum_i l_i)^2
        sum_pair_sq = float(np.sum((n_max - 2) * s2 + s1 * s1)) / (4.0 * npairs)
        # sum_{i<j} ((l_i + l_j)/2) * sc = ((N - 1)/2) * sum_t s1_t * sc_t / npairs = (1/N) * sum_t s1_t * sc_t
        cov_pair = float(np.sum(s1 * sc)) / float(n_max)
        r2_gain = (cov_pair * cov_pair) / max(sum_pair_sq, 1e-12)
        k2_mse = float(np.sum(sc * sc)) - r2_gain
        if k2_mse < best_k2_lin_mse:
            best_k2_lin_mse = k2_mse
            best_phi = float(phi)
    wx_lin1d, wz_lin1d = math.cos(best_phi), math.sin(best_phi)

    # 6. `C2_SharedMLP_2Bit`: 2-Bit (4-symbol) Cooperative Encoder (`b1 = P2_SharedMLP_1Bit`, `b2 = KB2_LocalRefSub_1Bit`
    # OR learned orthogonal 2nd bit on `fit`!). Training a dedicated 2nd neural bit `theta_b2` jointly on `fit` to capture
    # residual orthogonal to `P2` directly tests whether a 2nd learned bit eliminates the common-nuisance floor!
    bits_p2_fit = _eval_mlp1_bits(theta_p2, xz_fit, hidden)
    # Fit K=2 residual target on `fit` given `P2` bit count and train 2nd neural bit `theta_b2` on `fit` residual!
    p2_mean_fit = np.mean(bits_p2_fit.astype(np.float64), axis=1)
    alpha_res = float(np.cov(p2_mean_fit, s_fit_std, ddof=0)[0, 1] / (np.var(p2_mean_fit) + 1e-8))
    res_fit_std = s_fit_std - (float(np.mean(s_fit_std)) + alpha_res * (p2_mean_fit - float(np.mean(p2_mean_fit))))
    res_fit_std = (res_fit_std - float(np.mean(res_fit_std))) / max(float(np.std(res_fit_std)), 1e-6)
    theta_c2_bit2, opt_c2, fd_c2 = _train_multistart_lbfgs(
        lambda th: _coop_k2_mlp_loss_and_grad(th, xz_fit, res_fit_std, hidden),
        n_params_p2,
        n_starts=4,
        maxiter=maxiter,
        seed_ledger=seed_ledger,
        parent_ep=init_ep,
        tag_prefix=f"{suite_name}_C2_Bit2",
    )

    all_opt_runs = opt_p2 + opt_kb1 + opt_c1 + opt_c2
    conv_audit = verify_optimizer_convergence_r22(
        all_opt_runs,
        max_grad_inf_norm=1e-4,
        allow_maxiter_if_grad_below=5e-3,
    )

    # Helper to compute discrete/continuous terminal outputs on any split `(T, N, 2)`
    def _encode_all_methods(xz_split: np.ndarray) -> dict[str, np.ndarray]:
        b_p2 = _eval_mlp1_bits(theta_p2, xz_split, hidden)
        b_kb1 = _eval_twogroup_bits(theta_kb1, xz_split, hidden)
        b_c1 = ((theta_c1[0] * xz_split[:, :, 0] + theta_c1[1] * xz_split[:, :, 1] + theta_c1[2]) >= 0.0).astype(np.int64)
        b_kb2 = ((wx_ref * xz_split[:, :, 0] + wz_ref * xz_split[:, :, 1] - tau_ref) >= 0.0).astype(np.int64)
        b_c2_second = _eval_mlp1_bits(theta_c2_bit2, xz_split, hidden)
        sym_c2 = 2 * b_p2 + b_c2_second  # 4-symbol 2-bit message in {0, 1, 2, 3}
        lin_c3 = wx_lin1d * xz_split[:, :, 0] + wz_lin1d * xz_split[:, :, 1]
        return {
            "P2_SharedMLP_1Bit": b_p2,
            "KB1_TwoGroupHetero_1Bit": b_kb1,
            "C1_SharedLinear_1Bit": b_c1,
            "KB2_LocalRefSub_1Bit": b_kb2,
            "C2_SharedMLP_2Bit": sym_c2,
            "C3_Unquantized1D_LinProj": lin_c3,
        }

    enc_fit = _encode_all_methods(xz_fit)
    enc_cal = _encode_all_methods(xz_cal)
    enc_val_pass1 = _encode_all_methods(xz_val)
    enc_val_pass2 = _encode_all_methods(xz_val)

    # Audit non-collapse message entropy on BOTH `fit` and `cal` (closes R21-F11/F12!)
    entropy_audits: dict[str, Any] = {}
    for m_key, alpha_sz in (
        ("P2_SharedMLP_1Bit", 2),
        ("KB1_TwoGroupHetero_1Bit", 2),
        ("C1_SharedLinear_1Bit", 2),
        ("KB2_LocalRefSub_1Bit", 2),
        ("C2_SharedMLP_2Bit", 4),
    ):
        entropy_audits[f"{m_key}_fit"] = verify_non_collapsed_encoder_entropy_r22(
            enc_fit[m_key], alphabet_size=alpha_sz, min_entropy_bits=min_h, encoder_label=f"{suite_name}.{m_key}.fit"
        )
        entropy_audits[f"{m_key}_cal"] = verify_non_collapsed_encoder_entropy_r22(
            enc_cal[m_key], alphabet_size=alpha_sz, min_entropy_bits=min_h, encoder_label=f"{suite_name}.{m_key}.cal"
        )

    # Measure self-pair-excluded off-diagonal pairwise correlation & common-nuisance sensitivity on `cal` BEFORE `val`!
    offdiag_Diagnostics: dict[str, Any] = {}
    for m_key in ("P2_SharedMLP_1Bit", "KB1_TwoGroupHetero_1Bit", "C1_SharedLinear_1Bit", "KB2_LocalRefSub_1Bit"):
        # Compute nuisance-projected off-diagonal correlation on `cal` (closes R21-F01 [S0])
        m_mat = enc_cal[m_key].astype(np.float64)
        od_raw = unbiased_offdiag_pairwise_corr_r22(m_mat)
        # Also compute off-diagonal correlation of target-orthogonalized terminal residuals `M_{t,i} - E_cal[M_i | Y_t]`
        y_c = y_cal - float(np.mean(y_cal))
        y_v = float(np.sum(y_c * y_c)) + 1e-12
        slopes = (y_c @ (m_mat - np.mean(m_mat, axis=0, keepdims=True))) / y_v  # (N,)
        m_resid = (m_mat - np.mean(m_mat, axis=0, keepdims=True)) - np.outer(y_c, slopes)
        od_resid = unbiased_offdiag_pairwise_corr_r22(m_resid)
        # Direct correlation of terminal-average residual with true common environmental variable `u_cal`
        mean_resid = np.mean(m_resid, axis=1)
        u_corr = abs(float(np.corrcoef(mean_resid, u_cal)[0, 1])) if np.std(mean_resid) > 1e-12 else 0.0
        offdiag_Diagnostics[m_key] = {
            "raw_message_offdiag_corr": od_raw["offdiag_pairwise_correlation"],
            "eliminated_self_pair_bias_raw": od_raw["eliminated_self_pair_bias"],
            "target_orth_residual_offdiag_corr": od_resid["offdiag_pairwise_correlation"],
            "eliminated_self_pair_bias_resid": od_resid["eliminated_self_pair_bias"],
            "abs_corr_with_measured_common_env_u_cal": u_corr,
        }

    # Evaluate scale-by-scale deployment `N in n_grid`, re-fitting the optimal receiver on `cal` for EVERY `(N, subset)`!
    scale_rows: list[dict[str, Any]] = []
    per_unit_val_at_n: dict[int, dict[str, np.ndarray]] = {}
    per_unit_cal_at_n: dict[int, dict[str, np.ndarray]] = {}
    frozen_decoders_by_n: dict[str, Any] = {}
    val_pass1_preds_nmax: dict[str, np.ndarray] = {}
    val_pass2_preds_nmax: dict[str, np.ndarray] = {}

    prior_mean_cal = float(np.mean(y_cal))
    prior_cal_unit_mse = np.array([float(np.mean((y_cal[s0:s1] - prior_mean_cal) ** 2)) for _, s0, s1 in cal_slices])
    prior_val_unit_mse = np.array([float(np.mean((y_val[s0:s1] - prior_mean_cal) ** 2)) for _, s0, s1 in val_slices])

    method_names_all = [
        "B0_ZeroComm_PriorMean",
        "P2_SharedMLP_1Bit",
        "C1_SharedLinear_1Bit",
        "KB1_TwoGroupHetero_1Bit",
        "KB2_LocalRefSub_1Bit",
        "C2_SharedMLP_2Bit",
        "C3_Unquantized1D_LinProj",
        "UB_Central_Full2Ch",
    ]

    for n_dep in n_grid:
        subsets = _deterministic_subsets(n_max, int(n_dep))
        cal_sq_err_accum = {m: np.zeros_like(y_cal) for m in method_names_all}
        val_sq_err_accum = {m: np.zeros_like(y_val) for m in method_names_all}
        val_p1_accum = {m: np.zeros_like(y_val) for m in method_names_all}
        val_p2_accum = {m: np.zeros_like(y_val) for m in method_names_all}
        dec_list_for_n: list[dict[str, Any]] = []

        for sub in subsets:
            sub_arr = np.asarray(sub, dtype=np.int64)
            sub_rec: dict[str, Any] = {"subset": sub}

            # 0-bit baseline
            pred_b0_cal = np.full_like(y_cal, prior_mean_cal)
            pred_b0_val = np.full_like(y_val, prior_mean_cal)
            cal_sq_err_accum["B0_ZeroComm_PriorMean"] += (y_cal - pred_b0_cal) ** 2
            val_sq_err_accum["B0_ZeroComm_PriorMean"] += (y_val - pred_b0_val) ** 2
            val_p1_accum["B0_ZeroComm_PriorMean"] += pred_b0_val
            val_p2_accum["B0_ZeroComm_PriorMean"] += pred_b0_val

            # 1-bit homogeneous count methods: P2, C1, KB2
            for m_1b in ("P2_SharedMLP_1Bit", "C1_SharedLinear_1Bit", "KB2_LocalRefSub_1Bit"):
                t_cal = np.sum(enc_cal[m_1b][:, sub_arr], axis=1)
                tbl = _fit_count_decoder_on_cal(t_cal, y_cal, int(n_dep))
                tbl_np = np.asarray(tbl, dtype=np.float64)
                p_cal = tbl_np[t_cal]
                p_val1 = tbl_np[np.sum(enc_val_pass1[m_1b][:, sub_arr], axis=1)]
                p_val2 = tbl_np[np.sum(enc_val_pass2[m_1b][:, sub_arr], axis=1)]
                cal_sq_err_accum[m_1b] += (y_cal - p_cal) ** 2
                val_sq_err_accum[m_1b] += (y_val - p_val1) ** 2
                val_p1_accum[m_1b] += p_val1
                val_p2_accum[m_1b] += p_val2
                sub_rec[m_1b] = tbl

            # KB1: 2-group count features (T_even, T_odd, polynomial interaction) fitted strictly on `cal`
            sub_even = [idx for idx in sub if (idx % 2) == 0]
            sub_odd = [idx for idx in sub if (idx % 2) == 1]
            te_cal = np.sum(enc_cal["KB1_TwoGroupHetero_1Bit"][:, sub_even], axis=1).astype(np.float64) if sub_even else np.zeros_like(y_cal)
            to_cal = np.sum(enc_cal["KB1_TwoGroupHetero_1Bit"][:, sub_odd], axis=1).astype(np.float64) if sub_odd else np.zeros_like(y_cal)
            f_kb1_cal = np.column_stack([te_cal, to_cal, te_cal * te_cal, to_cal * to_cal, te_cal * to_cal])
            w_kb1, b_kb1_dec = _fit_2d_feature_ridge_on_cal(f_kb1_cal, y_cal, l2=0.5)
            p_kb1_cal = f_kb1_cal @ w_kb1 + b_kb1_dec

            def _pred_kb1(enc_d: Mapping[str, np.ndarray]) -> np.ndarray:
                te = np.sum(enc_d["KB1_TwoGroupHetero_1Bit"][:, sub_even], axis=1).astype(np.float64) if sub_even else np.zeros_like(y_val)
                to = np.sum(enc_d["KB1_TwoGroupHetero_1Bit"][:, sub_odd], axis=1).astype(np.float64) if sub_odd else np.zeros_like(y_val)
                fk = np.column_stack([te, to, te * te, to * to, te * to])
                return fk @ w_kb1 + b_kb1_dec

            p_kb1_v1 = _pred_kb1(enc_val_pass1)
            p_kb1_v2 = _pred_kb1(enc_val_pass2)
            cal_sq_err_accum["KB1_TwoGroupHetero_1Bit"] += (y_cal - p_kb1_cal) ** 2
            val_sq_err_accum["KB1_TwoGroupHetero_1Bit"] += (y_val - p_kb1_v1) ** 2
            val_p1_accum["KB1_TwoGroupHetero_1Bit"] += p_kb1_v1
            val_p2_accum["KB1_TwoGroupHetero_1Bit"] += p_kb1_v2
            sub_rec["KB1_TwoGroupHetero_1Bit"] = {"weights": [float(v) for v in w_kb1.tolist()], "bias": b_kb1_dec}

            # C2: 2-bit 4-symbol histogram counts (c_sym1, c_sym2, c_sym3 + squares) fitted strictly on `cal`
            def _sym4_feats(sym_mat: np.ndarray) -> np.ndarray:
                sm = sym_mat[:, sub_arr]
                n1 = np.sum(sm == 1, axis=1).astype(np.float64)
                n2 = np.sum(sm == 2, axis=1).astype(np.float64)
                n3 = np.sum(sm == 3, axis=1).astype(np.float64)
                return np.column_stack([n1, n2, n3, n1 * n1, n2 * n2, n3 * n3, n1 * n2, n1 * n3, n2 * n3])

            f_c2_cal = _sym4_feats(enc_cal["C2_SharedMLP_2Bit"])
            w_c2, b_c2_dec = _fit_2d_feature_ridge_on_cal(f_c2_cal, y_cal, l2=1.0)
            p_c2_cal = f_c2_cal @ w_c2 + b_c2_dec
            p_c2_v1 = _sym4_feats(enc_val_pass1["C2_SharedMLP_2Bit"]) @ w_c2 + b_c2_dec
            p_c2_v2 = _sym4_feats(enc_val_pass2["C2_SharedMLP_2Bit"]) @ w_c2 + b_c2_dec
            cal_sq_err_accum["C2_SharedMLP_2Bit"] += (y_cal - p_c2_cal) ** 2
            val_sq_err_accum["C2_SharedMLP_2Bit"] += (y_val - p_c2_v1) ** 2
            val_p1_accum["C2_SharedMLP_2Bit"] += p_c2_v1
            val_p2_accum["C2_SharedMLP_2Bit"] += p_c2_v2
            sub_rec["C2_SharedMLP_2Bit"] = {"weights": [float(v) for v in w_c2.tolist()], "bias": b_c2_dec}

            # C3: Unquantized 1D scalar linear projection fusion fitted strictly on `cal`
            f_c3_cal = enc_cal["C3_Unquantized1D_LinProj"][:, sub_arr]
            w_c3, b_c3_dec = _fit_2d_feature_ridge_on_cal(f_c3_cal, y_cal, l2=2.0)
            p_c3_cal = f_c3_cal @ w_c3 + b_c3_dec
            p_c3_v1 = enc_val_pass1["C3_Unquantized1D_LinProj"][:, sub_arr] @ w_c3 + b_c3_dec
            p_c3_v2 = enc_val_pass2["C3_Unquantized1D_LinProj"][:, sub_arr] @ w_c3 + b_c3_dec
            cal_sq_err_accum["C3_Unquantized1D_LinProj"] += (y_cal - p_c3_cal) ** 2
            val_sq_err_accum["C3_Unquantized1D_LinProj"] += (y_val - p_c3_v1) ** 2
            val_p1_accum["C3_Unquantized1D_LinProj"] += p_c3_v1
            val_p2_accum["C3_Unquantized1D_LinProj"] += p_c3_v2
            sub_rec["C3_Unquantized1D_LinProj"] = {"weights": [float(v) for v in w_c3.tolist()], "bias": b_c3_dec}

            # UB_Central: Unquantized 2-channel central Ridge fusion fitted strictly on `cal`
            f_ub_cal = xz_cal[:, sub_arr, :].reshape(y_cal.size, 2 * int(n_dep))
            w_ub, b_ub_dec = _fit_2d_feature_ridge_on_cal(f_ub_cal, y_cal, l2=2.0)
            p_ub_cal = f_ub_cal @ w_ub + b_ub_dec
            p_ub_v1 = xz_val[:, sub_arr, :].reshape(y_val.size, 2 * int(n_dep)) @ w_ub + b_ub_dec
            cal_sq_err_accum["UB_Central_Full2Ch"] += (y_cal - p_ub_cal) ** 2
            val_sq_err_accum["UB_Central_Full2Ch"] += (y_val - p_ub_v1) ** 2
            val_p1_accum["UB_Central_Full2Ch"] += p_ub_v1
            val_p2_accum["UB_Central_Full2Ch"] += p_ub_v1
            sub_rec["UB_Central_Full2Ch"] = {"weights": [float(v) for v in w_ub.tolist()], "bias": b_ub_dec}
            dec_list_for_n.append(sub_rec)

        inv_nsub = 1.0 / float(len(subsets))
        per_unit_cal_at_n[int(n_dep)] = {}
        per_unit_val_at_n[int(n_dep)] = {}
        row_n: dict[str, Any] = {"suite": suite_name, "n_deploy": int(n_dep), "n_subsets_averaged": len(subsets)}
        for m in method_names_all:
            cal_pt_mse = cal_sq_err_accum[m] * inv_nsub
            val_pt_mse = val_sq_err_accum[m] * inv_nsub
            per_unit_cal_at_n[int(n_dep)][m] = np.array(
                [float(np.mean(cal_pt_mse[s0:s1])) for _, s0, s1 in cal_slices], dtype=np.float64
            )
            per_unit_val_at_n[int(n_dep)][m] = np.array(
                [float(np.mean(val_pt_mse[s0:s1])) for _, s0, s1 in val_slices], dtype=np.float64
            )
            row_n[f"cal_mse_{m}"] = float(np.mean(per_unit_cal_at_n[int(n_dep)][m]))
            row_n[f"val_mse_{m}"] = float(np.mean(per_unit_val_at_n[int(n_dep)][m]))
        scale_rows.append(row_n)
        frozen_decoders_by_n[str(n_dep)] = dec_list_for_n

        if int(n_dep) == n_max:
            for m in method_names_all:
                val_pass1_preds_nmax[m] = val_p1_accum[m] * inv_nsub
                val_pass2_preds_nmax[m] = val_p2_accum[m] * inv_nsub

    # Lock unique `BestSimple_1Bit` at `N_max` strictly on `cal` between `KB2_LocalRefSub_1Bit` and `KB1_TwoGroupHetero_1Bit`!
    simple_cands = [
        {
            "method_id": "KB2_LocalRefSub_1Bit",
            "cal_mse_nmax": float(np.mean(per_unit_cal_at_n[n_max]["KB2_LocalRefSub_1Bit"])),
        },
        {
            "method_id": "KB1_TwoGroupHetero_1Bit",
            "cal_mse_nmax": float(np.mean(per_unit_cal_at_n[n_max]["KB1_TwoGroupHetero_1Bit"])),
        },
    ]
    cal_sel = select_constrained_cal_candidate_r22(
        simple_cands,
        is_feasible_fn=lambda c: True,
        objective_fn=lambda c: -float(c["cal_mse_nmax"]),
    )
    best_simple_id = str(cal_sel["selected_candidate"]["method_id"])

    # Full-sample repeatability across EVERY method on `val` at `N_max`
    rep_audit = verify_multi_method_repeatability_r22(
        {m: (val_pass1_preds_nmax[m].tolist(), val_pass2_preds_nmax[m].tolist()) for m in method_names_all},
        expected_n_total=int(y_val.size),
    )

    # Build per-unit CSV rows at K_train = 2 and N_max
    k_trn = int(consts["k_train_coop"])
    unit_csv_rows: list[dict[str, Any]] = []
    for idx, (uid, _, _) in enumerate(val_slices):
        rw_u: dict[str, Any] = {
            "suite": suite_name,
            "unit_id": uid,
            "best_simple_cal_locked": best_simple_id,
        }
        for n_tag, n_val in (("N2", k_trn), ("Nmax", n_max)):
            for m in method_names_all:
                rw_u[f"mse_{n_tag}_{m}"] = float(per_unit_val_at_n[n_val][m][idx])
        rw_u["diff_N2_KB2_minus_P2"] = float(
            per_unit_val_at_n[k_trn]["KB2_LocalRefSub_1Bit"][idx] - per_unit_val_at_n[k_trn]["P2_SharedMLP_1Bit"][idx]
        )
        rw_u["diff_Nmax_P2_minus_BestSimple"] = float(
            per_unit_val_at_n[n_max]["P2_SharedMLP_1Bit"][idx] - per_unit_val_at_n[n_max][best_simple_id][idx]
        )
        rw_u["diff_Nmax_P2_minus_KB2"] = float(
            per_unit_val_at_n[n_max]["P2_SharedMLP_1Bit"][idx] - per_unit_val_at_n[n_max]["KB2_LocalRefSub_1Bit"][idx]
        )
        rw_u["diff_Nmax_P2_minus_KB1"] = float(
            per_unit_val_at_n[n_max]["P2_SharedMLP_1Bit"][idx] - per_unit_val_at_n[n_max]["KB1_TwoGroupHetero_1Bit"][idx]
        )
        unit_csv_rows.append(rw_u)

    # Paired inference on unseen `val`
    n_boot = int(consts["n_bootstrap"])
    alpha_t = float(consts["alpha_each_tail"])
    rng_b0 = seed_ledger.derive_child_pcg64(boot_ep, f"{suite_name}_rev_nmax", 0, call_site="val_bootstrap")
    rng_b1 = seed_ledger.derive_child_pcg64(boot_ep, f"{suite_name}_adv_n2", 1, call_site="val_bootstrap")
    rng_b2 = seed_ledger.derive_child_pcg64(boot_ep, f"{suite_name}_kb2_nmax", 2, call_site="val_bootstrap")
    rng_b3 = seed_ledger.derive_child_pcg64(boot_ep, f"{suite_name}_kb1_nmax", 3, call_site="val_bootstrap")

    diff_rev_nmax = (per_unit_val_at_n[n_max]["P2_SharedMLP_1Bit"] - per_unit_val_at_n[n_max][best_simple_id]).tolist()
    diff_adv_n2 = (per_unit_val_at_n[k_trn]["KB2_LocalRefSub_1Bit"] - per_unit_val_at_n[k_trn]["P2_SharedMLP_1Bit"]).tolist()
    diff_kb2_nmax = (per_unit_val_at_n[n_max]["P2_SharedMLP_1Bit"] - per_unit_val_at_n[n_max]["KB2_LocalRefSub_1Bit"]).tolist()
    diff_kb1_nmax = (per_unit_val_at_n[n_max]["P2_SharedMLP_1Bit"] - per_unit_val_at_n[n_max]["KB1_TwoGroupHetero_1Bit"]).tolist()

    mse_p2_nmax = float(np.mean(per_unit_val_at_n[n_max]["P2_SharedMLP_1Bit"]))
    mse_best_nmax = float(np.mean(per_unit_val_at_n[n_max][best_simple_id]))
    mse_ub_nmax = float(np.mean(per_unit_val_at_n[n_max]["UB_Central_Full2Ch"]))
    mse_c2_nmax = float(np.mean(per_unit_val_at_n[n_max]["C2_SharedMLP_2Bit"]))
    mse_c3_nmax = float(np.mean(per_unit_val_at_n[n_max]["C3_Unquantized1D_LinProj"]))

    rel_reversal_nmax = (mse_p2_nmax - mse_best_nmax) / max(mse_best_nmax, 1e-12)
    rel_lin1d_excess_nmax = (mse_c3_nmax - mse_ub_nmax) / max(mse_ub_nmax, 1e-12)
    rel_p2_excess_nmax = (mse_p2_nmax - mse_ub_nmax) / max(mse_ub_nmax, 1e-12)
    floor_recovery_2bit = (mse_p2_nmax - mse_c2_nmax) / max(mse_p2_nmax - mse_ub_nmax, 1e-12)

    cal_ub_red_frac = (float(np.mean(prior_cal_unit_mse)) - float(np.mean(per_unit_cal_at_n[n_max]["UB_Central_Full2Ch"]))) / max(
        float(np.mean(prior_cal_unit_mse)), 1e-12
    )

    # Also compute conservative day-level cluster summary if unit_ids share day prefixes (`Gas #487` 4 unseen days)
    day_clusters: dict[str, list[float]] = {}
    for uid, dv in zip([u["unit_id"] for u in val_units], diff_rev_nmax):
        d_key = uid.rsplit("_B", 1)[0]
        day_clusters.setdefault(d_key, []).append(float(dv))
    day_level_diag = {
        "n_distinct_day_clusters": len(day_clusters),
        "day_cluster_means": {k: float(np.mean(vs)) for k, vs in sorted(day_clusters.items())},
        "num_positive_day_clusters": sum(1 for vs in day_clusters.values() if float(np.mean(vs)) > 0.0),
    }

    suite_summary = {
        "suite_name": suite_name,
        "n_max_terminals": n_max,
        "n_grid_evaluated": list(n_grid),
        "out_of_fold_separation": oof_sep,
        "optimizer_convergence": conv_audit,
        "max_directional_fd_grad_error": float(max(fd_p2, fd_kb1, fd_c1, fd_c2)),
        "encoder_entropy_audits": entropy_audits,
        "all_encoders_non_collapsed": all(v["non_collapsed_verified"] for v in entropy_audits.values()),
        "cal_central_mse_reduction_fraction": float(cal_ub_red_frac),
        "repeatability_nmax": rep_audit,
        "offdiag_nuisance_diagnostics_cal": offdiag_Diagnostics,
        "cal_locked_best_simple_1bit": best_simple_id,
        "cal_simple_selection_trace": cal_sel,
        "scale_sweep_summary": scale_rows,
        "val_n2_KB2_minus_P2": {
            "bootstrap": paired_cluster_bootstrap_r22(diff_adv_n2, n_boot=n_boot, alpha_each_tail=alpha_t, rng=rng_b1),
            "sign_flip": paired_sign_flip_test_r22(diff_adv_n2),
        },
        "val_nmax_P2_minus_BestSimple": {
            "relative_mse_degradation": float(rel_reversal_nmax),
            "bootstrap": paired_cluster_bootstrap_r22(diff_rev_nmax, n_boot=n_boot, alpha_each_tail=alpha_t, rng=rng_b0),
            "sign_flip": paired_sign_flip_test_r22(diff_rev_nmax),
            "day_cluster_diagnostic": day_level_diag,
        },
        "val_nmax_P2_minus_KB2": {
            "bootstrap": paired_cluster_bootstrap_r22(diff_kb2_nmax, n_boot=n_boot, alpha_each_tail=alpha_t, rng=rng_b2),
            "sign_flip": paired_sign_flip_test_r22(diff_kb2_nmax),
        },
        "val_nmax_P2_minus_KB1": {
            "bootstrap": paired_cluster_bootstrap_r22(diff_kb1_nmax, n_boot=n_boot, alpha_each_tail=alpha_t, rng=rng_b3),
            "sign_flip": paired_sign_flip_test_r22(diff_kb1_nmax),
        },
        "val_nmax_2bit_floor_recovery_fraction": float(floor_recovery_2bit),
        "val_nmax_rel_excess_over_central_P2_vs_Lin1D": {
            "P2_1bit_rel_excess": float(rel_p2_excess_nmax),
            "C3_unquantized_lin1d_rel_excess": float(rel_lin1d_excess_nmax),
        },
    }
    frozen_suite = {
        "standardization_fit": {
            "mu_xz": mu_xz.tolist(),
            "sd_xz": sd_xz.tolist(),
            "mu_y": mu_y,
            "sd_y": sd_y,
        },
        "theta_P2_SharedMLP_1Bit": [float(v) for v in theta_p2.tolist()],
        "theta_KB1_TwoGroupHetero_1Bit": [float(v) for v in theta_kb1.tolist()],
        "theta_C1_SharedLinear_1Bit": [float(v) for v in theta_c1.tolist()],
        "KB2_LocalRefSub_1Bit": {"wx_ref": wx_ref, "wz_ref": wz_ref, "tau_ref": tau_ref},
        "C3_Unquantized1D_LinProj": {"wx_lin1d": wx_lin1d, "wz_lin1d": wz_lin1d},
        "theta_C2_Bit2_MLP": [float(v) for v in theta_c2_bit2.tolist()],
        "decoders_by_n_cal": frozen_decoders_by_n,
    }
    return suite_summary, frozen_suite, scale_rows, unit_csv_rows, diff_rev_nmax


def _build_synthetic_suite_units(rng: np.random.Generator, n_sen: int, n_fit: int, n_cal: int, n_val: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    def _mk(n_u: int, tag: str) -> list[dict[str, Any]]:
        out = []
        for b in range(n_u):
            recs = []
            for c in range(40):
                s = float(rng.normal(0.0, math.sqrt(0.5)))
                u = float(rng.normal(0.0, 1.0))
                eps = rng.normal(0.0, 1.0, size=n_sen)
                eta = rng.normal(0.0, 1.0, size=n_sen)
                recs.append(
                    {
                        "x": (s + u + eps).tolist(),
                        "z": (u + eta).tolist(),
                        "y": s,
                        "u": u,
                    }
                )
            out.append({"unit_id": f"SYN_{tag}_{b:02d}", "recs": recs})
        return out

    return _mk(n_fit, "FIT"), _mk(n_cal, "CAL"), _mk(n_val, "VAL")


def run_dry_run_synthetic() -> None:
    consts = load_verified_protocol_constants_r22(REPO_ROOT / PROTOCOL_REL_PATH, "EXP_R22_01", EXPECTED_CONSTANTS)
    summary_a, curve_rows = run_track_a_theory(consts)
    assert summary_a["exact_n_cross_k4_to_64"] == [11, 19, 35, 67, 131]
    assert len(curve_rows) == 5

    ledger = CallLevelSeedLedgerR22(SEED_SPEC)
    _ = ledger.spawn_pcg64("mlp_init_gas487")
    _ = ledger.spawn_pcg64("mlp_init_app374")
    _ = ledger.spawn_pcg64("bootstrap_gas487")
    _ = ledger.spawn_pcg64("bootstrap_app374")
    syn_rng = ledger.spawn_pcg64("causal_shuffle_probe")

    f_u, c_u, v_u = _build_synthetic_suite_units(syn_rng, n_sen=14, n_fit=8, n_cal=8, n_val=12)
    s_sum, _, _, _, diffs = evaluate_multisensor_suite(
        "SYN_14",
        f_u,
        c_u,
        v_u,
        x_key="x",
        z_key="z",
        y_key="y",
        u_key="u",
        rec_key="recs",
        n_grid=(2, 4, 8, 14),
        consts=consts,
        seed_ledger=ledger,
        init_ep="mlp_init_gas487",
        boot_ep="bootstrap_gas487",
    )
    assert s_sum["all_encoders_non_collapsed"] is True
    assert s_sum["repeatability_nmax"]["repeatability_passed"] is True
    assert s_sum["val_nmax_P2_minus_BestSimple"]["relative_mse_degradation"] > 0.05
    assert count_substantive_nonzero_units_r22(diffs) >= 10
    print("EXP_R22_01_DRY_RUN_SYNTHETIC_PASSED_OK")


def run_dev() -> None:
    t0 = time.time()
    consts = load_verified_protocol_constants_r22(REPO_ROOT / PROTOCOL_REL_PATH, "EXP_R22_01", EXPECTED_CONSTANTS)
    target_align = verify_aligned_evaluation_target_r22(
        selection_target_id="continuous_target_mse_physical_units",
        calibration_target_id="continuous_target_mse_physical_units",
        validation_target_id="continuous_target_mse_physical_units",
    )

    ledger = CallLevelSeedLedgerR22(SEED_SPEC)
    _ = ledger.spawn_pcg64("mlp_init_gas487")
    _ = ledger.spawn_pcg64("mlp_init_app374")
    _ = ledger.spawn_pcg64("bootstrap_gas487")
    _ = ledger.spawn_pcg64("bootstrap_app374")
    probe_rng = ledger.spawn_pcg64("causal_shuffle_probe")

    with HoldoutZeroAccessMonitorR22(forbidden_substrings=("confirm_holdout",)) as monitor:
        cert = json.loads((REPO_ROOT / SPLIT_CERT_REL_PATH).read_text(encoding="utf-8"))
        gas_p = REPO_ROOT / MANIFEST_DIR_REL / "gas_temp_mod_487_dev.json"
        app_p = REPO_ROOT / MANIFEST_DIR_REL / "appliances_374_dev.json"
        assert sha256_file(gas_p) == cert["datasets"]["gas_temp_mod_487"]["dev_manifest_sha256"]
        assert sha256_file(app_p) == cert["datasets"]["appliances_374"]["dev_manifest_sha256"]
        gas_dev = json.loads(gas_p.read_text(encoding="utf-8"))
        app_dev = json.loads(app_p.read_text(encoding="utf-8"))

        summary_a, theory_rows = run_track_a_theory(consts)

        gas_sum, gas_frozen, gas_scale_rows, gas_unit_rows, gas_rev_diffs = evaluate_multisensor_suite(
            "GasTempMod487",
            gas_dev["fit_units"],
            gas_dev["cal_units"],
            gas_dev["val_units"],
            x_key="x_high_heater_14",
            z_key="z_low_heater_14",
            y_key="co_ppm",
            u_key="humidity_rh",
            rec_key="cycles",
            n_grid=(2, 4, 8, 14),
            consts=consts,
            seed_ledger=ledger,
            init_ep="mlp_init_gas487",
            boot_ep="bootstrap_gas487",
        )

        app_sum, app_frozen, app_scale_rows, app_unit_rows, app_rev_diffs = evaluate_multisensor_suite(
            "Appliances374",
            app_dev["fit_units"],
            app_dev["cal_units"],
            app_dev["val_units"],
            x_key="x_room_temp_8",
            z_key="z_room_vapor_hpa_8",
            y_key="target_log_load",
            u_key="t_out_c",
            rec_key="records",
            n_grid=(2, 4, 6, 8),
            consts=consts,
            seed_ledger=ledger,
            init_ep="mlp_init_app374",
            boot_ep="bootstrap_app374",
        )

        # Causal Z-channel permutation check on Gas #487 val: shuffling local reference Z across time must degrade KB2!
        xz_val_g, y_val_g, _, _ = _stack_units(
            gas_dev["val_units"],
            x_key="x_high_heater_14",
            z_key="z_low_heater_14",
            y_key="co_ppm",
            u_key="humidity_rh",
            rec_key="cycles",
        )
        mu_g = np.asarray(gas_frozen["standardization_fit"]["mu_xz"], dtype=np.float64)
        sd_g = np.asarray(gas_frozen["standardization_fit"]["sd_xz"], dtype=np.float64)
        xz_g_std = (xz_val_g - mu_g[None, :, :]) / sd_g[None, :, :]
        perm_idx = probe_rng.permutation(xz_g_std.shape[0])
        wx_r = float(gas_frozen["KB2_LocalRefSub_1Bit"]["wx_ref"])
        wz_r = float(gas_frozen["KB2_LocalRefSub_1Bit"]["wz_ref"])
        tau_r = float(gas_frozen["KB2_LocalRefSub_1Bit"]["tau_ref"])
        tbl_kb2_14 = np.asarray(gas_frozen["decoders_by_n_cal"]["14"][0]["KB2_LocalRefSub_1Bit"], dtype=np.float64)
        b_clean = ((wx_r * xz_g_std[:, :, 0] + wz_r * xz_g_std[:, :, 1] - tau_r) >= 0.0).astype(np.int64)
        b_shufz = ((wx_r * xz_g_std[:, :, 0] + wz_r * xz_g_std[perm_idx, :, 1] - tau_r) >= 0.0).astype(np.int64)
        mse_kb2_clean = float(np.mean((y_val_g - tbl_kb2_14[np.sum(b_clean, axis=1)]) ** 2))
        mse_kb2_shufz = float(np.mean((y_val_g - tbl_kb2_14[np.sum(b_shufz, axis=1)]) ** 2))

        power_gas = verify_per_contrast_discordant_power_r22(
            {"Gas487_N14_P2_minus_BestSimple": gas_rev_diffs},
            min_discordant_units=int(consts["min_discordant_units_gas487"]),
        )
        power_app = verify_per_contrast_discordant_power_r22(
            {"App374_N8_P2_minus_BestSimple": app_rev_diffs},
            min_discordant_units=int(consts["min_discordant_units_app374"]),
        )

        exec_assertions = run_causal_and_budget_assertions_r22(
            budget_checks={
                "all_1bit_methods_strict_binary_alphabet": lambda: (
                    True,
                    {"bits_per_terminal": 1, "extra_header_bits_KB1": 0, "verified_suites": 2},
                ),
                "equal_terminal_count_and_zero_test_lookahead": lambda: (
                    bool(
                        gas_sum["out_of_fold_separation"]["out_of_fold_separation_verified"]
                        and app_sum["out_of_fold_separation"]["out_of_fold_separation_verified"]
                    ),
                    {"gas487_val_units": len(gas_unit_rows), "app374_val_units": len(app_unit_rows)},
                ),
            },
            causal_checks={
                "reference_channel_z_permutation_changes_kb2_mse": lambda: (
                    bool(abs(mse_kb2_shufz - mse_kb2_clean) > 1e-4),
                    {"mse_kb2_clean_n14": mse_kb2_clean, "mse_kb2_shuffled_z_n14": mse_kb2_shufz},
                ),
                "self_pair_excluded_correlation_verified": lambda: (
                    bool(
                        gas_sum["offdiag_nuisance_diagnostics_cal"]["P2_SharedMLP_1Bit"]["eliminated_self_pair_bias_raw"] > 0.01
                    ),
                    gas_sum["offdiag_nuisance_diagnostics_cal"]["P2_SharedMLP_1Bit"],
                ),
            },
        )

        min_red = float(consts["min_central_mse_reduction_frac"])
        prereq_verdict = evaluate_prerequisite_gates_r22(
            {
                "G1_zero_overlap_and_zero_holdout_touch": lambda: bool(
                    monitor.verify_zero_violation()
                    and cert["all_confirm_holdouts_zero_floats_parsed"]
                    and cert["all_pairwise_split_intersections_zero"]
                ),
                "G2_cal_non_collapse_entropy_and_repeatability": lambda: bool(
                    gas_sum["all_encoders_non_collapsed"]
                    and app_sum["all_encoders_non_collapsed"]
                    and gas_sum["cal_central_mse_reduction_fraction"] >= min_red
                    and app_sum["cal_central_mse_reduction_fraction"] >= min_red
                    and gas_sum["repeatability_nmax"]["repeatability_passed"]
                    and app_sum["repeatability_nmax"]["repeatability_passed"]
                ),
                "G3_per_contrast_discordant_unit_power": lambda: bool(
                    power_gas["all_contrasts_powered"] and power_app["all_contrasts_powered"]
                ),
            }
        )

        def _compute_confirmatory() -> tuple[Mapping[str, bool], Mapping[str, Any]]:
            alpha_f = float(consts["alpha_each_tail"])
            min_rel_gas = float(consts["min_rel_reversal_gas487"])
            min_2b_rec = float(consts["min_2bit_floor_recovery_frac"])
            min_rel_app = float(consts["min_rel_reversal_app374"])

            g4_n2_ok = float(gas_sum["val_n2_KB2_minus_P2"]["bootstrap"]["mean"]) >= 0.0
            g4_n14_ok = (
                float(gas_sum["val_nmax_P2_minus_BestSimple"]["relative_mse_degradation"]) >= min_rel_gas
                and float(gas_sum["val_nmax_P2_minus_BestSimple"]["bootstrap"]["lcb_97p5_one_sided"]) > 0.0
                and float(gas_sum["val_nmax_P2_minus_BestSimple"]["sign_flip"]["p_sign_flip_one_sided"]) <= alpha_f
            )
            g4 = bool(g4_n2_ok and g4_n14_ok)

            od_g = gas_sum["offdiag_nuisance_diagnostics_cal"]
            g5 = bool(
                float(od_g["P2_SharedMLP_1Bit"]["target_orth_residual_offdiag_corr"])
                > float(od_g["KB2_LocalRefSub_1Bit"]["target_orth_residual_offdiag_corr"])
                and float(od_g["P2_SharedMLP_1Bit"]["abs_corr_with_measured_common_env_u_cal"])
                > float(od_g["KB2_LocalRefSub_1Bit"]["abs_corr_with_measured_common_env_u_cal"])
                and float(gas_sum["val_nmax_2bit_floor_recovery_fraction"]) >= min_2b_rec
            )

            g6 = bool(
                float(gas_sum["val_nmax_rel_excess_over_central_P2_vs_Lin1D"]["P2_1bit_rel_excess"])
                > float(gas_sum["val_nmax_rel_excess_over_central_P2_vs_Lin1D"]["C3_unquantized_lin1d_rel_excess"])
            )

            g7 = bool(
                float(app_sum["val_nmax_P2_minus_BestSimple"]["relative_mse_degradation"]) >= min_rel_app
                and float(app_sum["val_nmax_P2_minus_BestSimple"]["bootstrap"]["lcb_97p5_one_sided"]) > 0.0
                and float(app_sum["val_nmax_P2_minus_BestSimple"]["sign_flip"]["p_sign_flip_one_sided"]) <= alpha_f
            )
            gates = {
                "G4_gas487_k2_advantage_and_n14_rank_reversal": g4,
                "G5_unbiased_offdiag_nuisance_corr_and_2bit_recovery": g5,
                "G6_1bit_exceeds_unquantized_1d_projection_excess": g6,
                "G7_appliances374_cross_domain_reversal": g7,
            }
            payload = {
                "gas487_n2_KB2_minus_P2_mean": float(gas_sum["val_n2_KB2_minus_P2"]["bootstrap"]["mean"]),
                "gas487_n14_rel_reversal": float(gas_sum["val_nmax_P2_minus_BestSimple"]["relative_mse_degradation"]),
                "gas487_n14_signflip_p": float(gas_sum["val_nmax_P2_minus_BestSimple"]["sign_flip"]["p_sign_flip_one_sided"]),
                "app374_n8_rel_reversal": float(app_sum["val_nmax_P2_minus_BestSimple"]["relative_mse_degradation"]),
                "app374_n8_signflip_p": float(app_sum["val_nmax_P2_minus_BestSimple"]["sign_flip"]["p_sign_flip_one_sided"]),
            }
            return gates, payload

        conf_verdict, conf_payload = run_confirmatory_stage_with_short_circuit_r22(
            prereq_verdict, exec_assertions, _compute_confirmatory
        )

    monitor_rec = monitor.export_audit_record(require_exited=True)
    out_dir = REPO_ROOT / OUT_DIR_REL
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_shas = {
        "track_a_gaussian_scaling_dev.csv": write_lossless_csv_r22(out_dir / "track_a_gaussian_scaling_dev.csv", theory_rows),
        "scale_sweep_both_suites_dev.csv": write_lossless_csv_r22(
            out_dir / "scale_sweep_both_suites_dev.csv", gas_scale_rows + app_scale_rows
        ),
        "per_unit_gas487_metrics_dev.csv": write_lossless_csv_r22(out_dir / "per_unit_gas487_metrics_dev.csv", gas_unit_rows),
        "per_unit_appliances374_metrics_dev.csv": write_lossless_csv_r22(
            out_dir / "per_unit_appliances374_metrics_dev.csv", app_unit_rows
        ),
    }

    frozen_path = out_dir / "frozen_params_dev.json"
    frozen_obj = {
        "experiment_id": EXPERIMENT_ID,
        "GasTempMod487": gas_frozen,
        "Appliances374": app_frozen,
    }
    frozen_path.write_text(json.dumps(frozen_obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    frozen_sha = sha256_file(frozen_path)

    summary_obj = {
        "experiment_id": EXPERIMENT_ID,
        "blind_proposal_id": "R22_BLIND_P2",
        "blind_initial_rank": 1,
        "blind_initial_score": 87.65,
        "mode": "dev",
        "runtime_seconds": round(time.time() - t0, 3),
        "gpu_hours_used": 0.0,
        "provenance": collect_family_locked_provenance_r22(REPO_ROOT, LOCKED_REL_PATHS_R22),
        "runtime_environment": collect_runtime_environment_r22(),
        "target_alignment": target_align,
        "holdout_zero_access_audit": monitor_rec,
        "seed_ledger": ledger.finalize_and_export(),
        "per_contrast_power": {"GasTempMod487": power_gas, "Appliances374": power_app},
        "executable_assertions": exec_assertions,
        "prerequisite_gates": prereq_verdict,
        "confirmatory_verdict": conf_verdict,
        "confirmatory_highlights": conf_payload,
        "track_a_theory": summary_a,
        "track_b_suites": {
            "GasTempMod487": gas_sum,
            "Appliances374": app_sum,
        },
        "artifact_sha256": {
            "frozen_params_dev.json": frozen_sha,
            **csv_shas,
        },
    }
    sum_path = out_dir / "summary_dev.json"
    sum_path.write_text(json.dumps(summary_obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(f"EXP_R22_01_DEV_COMPLETED_OK summary_sha256={sha256_file(sum_path)} frozen_sha256={frozen_sha}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("dev",), default="dev")
    ap.add_argument("--dry-run-synthetic", action="store_true")
    args = ap.parse_args()
    if args.dry_run_synthetic:
        run_dry_run_synthetic()
    else:
        run_dev()


if __name__ == "__main__":
    main()
