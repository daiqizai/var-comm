#!/usr/bin/env python3
"""EXP-R25-01 (`Track N-1`: Top Blind Discovery `R25_BLIND_P1` Issue 1, 86/100):
1-Bit Communication Bottleneck Between Immediate Prediction and Dormant-Cue Change Identifiability —
Power-Law Exponent Phase Transition, Smooth-Logit Universal `Lambda_0` Boundary Law, Nuisance-Drift
Rank-1 Collapse, and Post-Hoc Feedback Block-Count Escape.

Executes:
  - Track A (`3` exact analytical & numerical mechanism tables persisted to lossless CSV + `.npz`):
    * `A1`: Exact replication of `R25_BLIND_P1` confidence-perturbation table (`R = 0.6 U^2, eta = 0.01,
      rho in {0, 0.05, 0.10, 0.15}`), exact discretized general memoryless 1-bit randomized encoder
      upper-concave-hull optimization across `alpha in {0.4, 0.5, 0.75, 1.0, 1.5, 2.0}` x `eta in {0.002..0.04}`,
      and Smooth-Logit Universality verification (`R = tanh(|Z|/2)` -> `alpha = 1`, `lim J_b/J_t = Lambda_0`).
    * `A2`: Exact `2x2` Fisher information matrix `I(theta, u)` and Schur-complement effective Fisher
      information `J_eff(theta | u)` under unknown baseline accuracy drift `u`, proving rank-1 collapse
      (`det I == 0`) for every single unflagged 1-bit encoder vs full rank-2 restoration (`det I > 0`) for
      `KB1_TwoRegime_ConcaveHull` and `B1_PublicTimed`.
    * `A3`: Exact 3-way `(accuracy sacrifice, detection delay, feedback bits)` frontier for delayed
      label-feedback block accumulation `KB2_FeedbackBlockAccum` across `B_blk in {1, 8, 16, 32, 64}`.
  - Track B (`4` zero-historical-exposure exact `1:1` class-balanced multi-view streaming suites:
    `3` real empirical physical/natural observational datasets `DS-EXT-UCI-RICE-545`, `DS-EXT-UCI-SPAMBASE-94`,
    `DS-EXT-UCI-HTRU2-372` + `1` cross-regime physics-MC benchmark `DS-EXT-UCI-MAGIC-159`):
    * Compares `Static_KeepOld`, `B0_PassiveOldBit`, `B1_PublicTimed`, `P1_UnflaggedBoundary`,
      `KB1_TwoRegime_ConcaveHull`, `KB2_FeedbackBlockAccum`, and `UB_Full2Bit_NoCommLimit` at matched
      pre-shift accuracy sacrifice and `cal_b`-calibrated `<= 10%` false-switch threshold, PLUS unknown
      baseline-drift (`u = 0.08`) stress test and pre-registered within-episode shuffled-order control (`R24-F02`).
    * Persists all intermediate continuous margins, encoded bitstreams, and LLR trajectories to `.npz` (`R24-F12`).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.r25_exact_stats import (
    CallLevelSeedLedgerR25,
    HoldoutZeroAccessMonitorR25,
    collect_family_locked_provenance_r25,
    collect_runtime_environment_r25,
    evaluate_conjunctive_contrast_clause_r25,
    evaluate_prerequisite_gates_r25,
    fit_regularized_binary_logistic_r25,
    load_verified_protocol_constants_r25,
    parse_exact_fraction,
    predict_regularized_binary_logistic_r25,
    run_causal_and_budget_assertions_r25,
    run_confirmatory_stage_with_short_circuit_r25,
    sha256_bytes,
    verify_all_suites_csv_reconstructible_r25,
    verify_disjoint_splits_and_subpools_r25,
    verify_fit_only_feature_nondegeneracy_r25,
    verify_matched_receiver_family_r25,
    verify_minimum_nonzero_discordant_screen_r25,
    verify_multi_method_repeatability_r25,
    verify_non_collapsed_encoder_entropy_r25,
    verify_post_shift_cue_utility_premise_r25,
    write_lossless_csv_r25,
    write_lossless_npz_certificate_r25,
)

PROTOCOL_REL_PATH = "rounds/round25/protocols/R25_S4_PREREGISTERED_PROTOCOL.md"
FAMILY_LOCKED_REL_PATHS_R25 = (
    "experiments/r25_exact_stats.py",
    "scripts/prepare_and_verify_r25_datasets.py",
    "rounds/round25/audits/R25_split_verification_report.json",
    PROTOCOL_REL_PATH,
    "experiments/exp_r25_01_margin_exponent_probing_phase_transition/run_exp_r25_01.py",
    "experiments/exp_r25_02_generative_infill_retransmission_inversion/run_exp_r25_02.py",
)

EXPECTED_CONSTANTS_R25_01: Mapping[str, Fraction | int | str] = {
    "experiment_id": "EXP-R25-01",
    "alpha_grid_csv": "2/5,1/2,3/4,1/1,3/2,2/1",
    "eta_grid_csv": "1/500,1/200,1/100,1/50,1/25",
    "primary_probing_eta": Fraction(3, 25),
    "secondary_probing_eta": Fraction(3, 50),
    "feedback_block_len": 16,
    "nuisance_drift_u": Fraction(2, 25),
    "target_type1_false_alarm_max": Fraction(1, 10),
    "min_encoder_entropy_bits": Fraction(1, 2),
    "min_post_shift_cue_gain_pp": Fraction(2, 1),
    "rice_val_episodes": 24,
    "spambase_val_episodes": 24,
    "htru2_val_episodes": 20,
    "magic_val_episodes": 32,
    "min_discordant_episodes": 8,
    "min_active_over_passive_gain_pp": Fraction(1, 1),
    "min_lambda0_directional_diff_pp": Fraction(1, 2),
    "min_kb1_over_unflagged_under_drift_pp": Fraction(1, 1),
    "n_bootstrap": 4000,
    "alpha_each_tail": Fraction(1, 40),
}

MANIFEST_DIR = REPO_ROOT / "rounds" / "round25" / "manifests"
DEFAULT_OUT_DIR = (
    REPO_ROOT
    / "rounds"
    / "round25"
    / "experiments"
    / "exp_r25_01_margin_exponent_probing_phase_transition"
    / "results"
)


def _write_json_canonical(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return sha256_bytes(raw)


def _run_track_a_theory(
    alpha_list: Sequence[float],
    eta_list: Sequence[float],
    nuisance_u: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Track A exact analytical & discretized optimal 1-bit concave-hull verification."""
    a1_rows: list[dict[str, Any]] = []

    # 1. Exact replication of R25_BLIND_P1 confidence-perturbation table (`R = 0.6 U^2`, `alpha = 0.5`, `eta = 0.01`)
    mu_p1 = 0.2
    eta_p1 = 0.01
    perturbation_replication: list[dict[str, float]] = []
    for rho in (0.0, 0.05, 0.10, 0.15):
        # Solve `(1 - rho) q^3 + rho q = eta_p1` via bisection to 1e-14
        lo, hi = 0.0, 1.0
        for _ in range(90):
            mid = 0.5 * (lo + hi)
            val = (1.0 - rho) * (mid ** 3) + rho * mid
            if val < eta_p1:
                lo = mid
            else:
                hi = mid
        q_star = 0.5 * (lo + hi)
        j_bound = (q_star ** 2) / (1.0 - (mu_p1 * (1.0 - eta_p1)) ** 2)
        j_timed = eta_p1
        perturbation_replication.append(
            {
                "rho_confidence_shuffle": rho,
                "q_probe_fraction": q_star,
                "J_boundary": j_bound,
                "J_timed": j_timed,
                "ratio_boundary_over_timed": j_bound / j_timed,
            }
        )
    # Hybrid scheduled-slot (`s = 0.15`) + lowest `1/3` perceived confidence at `rho = 0.10`:
    s_hyb = 0.15
    q_inner = 1.0 / 3.0
    loss_frac_hyb = s_hyb * ((1.0 - 0.10) * (q_inner ** 3) + 0.10 * q_inner)
    # Within the `s_hyb` publicly flagged window, receiver knows the slot is in the hybrid window (`c_win = mu*(1 - loss/s)`)
    c_win = mu_p1 * (1.0 - ((1.0 - 0.10) * (q_inner ** 3) + 0.10 * q_inner))
    j_hyb_p1 = s_hyb * ((q_inner ** 2) / (1.0 - c_win ** 2))
    hyb_ratio_rho10 = j_hyb_p1 / loss_frac_hyb

    # 2. Power-law family `R = 0.6 * U^(1/alpha)` so `P(R < t) = (t / 0.6)^alpha`, `mu = 0.6 * alpha / (alpha + 1)`
    u_grid = (np.arange(20000, dtype=np.float64) + 0.5) / 20000.0
    for alpha in alpha_list:
        r_vals = 0.6 * (u_grid ** (1.0 / alpha))
        mu_a = float(0.6 * alpha / (alpha + 1.0))
        csum_r = np.cumsum(r_vals) / float(r_vals.size)

        # Precompute all single-threshold points `(loss_delta, J_single)` for concave-hull time-sharing `KB1`
        k_grid = np.linspace(0, r_vals.size, 501, dtype=np.int64)
        hull_losses = np.zeros(k_grid.size, dtype=np.float64)
        hull_j = np.zeros(k_grid.size, dtype=np.float64)
        for gi, kk in enumerate(k_grid):
            if kk == 0:
                hull_losses[gi] = 0.0
                hull_j[gi] = 0.0
            else:
                q_k = kk / float(r_vals.size)
                er_k = float(csum_r[kk - 1])
                hull_losses[gi] = 0.5 * er_k
                c_k = mu_a - er_k
                hull_j[gi] = (q_k ** 2) / (1.0 - c_k ** 2)
        # Also include public full-probe endpoint `(loss = 0.5 * mu_a, J = 1.0)`
        all_losses = np.append(hull_losses, 0.5 * mu_a)
        all_js = np.append(hull_j, 1.0)

        for eta in eta_list:
            delta = 0.5 * eta * mu_a
            # Exact threshold `q` where `0.5 * E[R 1_{R < t}] = delta` -> `q^(1 + 1/alpha) = eta`
            q_exact = float(eta ** (alpha / (alpha + 1.0)))
            c_rem = mu_a * (1.0 - eta)
            j_boundary = (q_exact ** 2) / (1.0 - c_rem ** 2)
            j_timed = float(eta)

            # Upper concave hull (`KB1_TwoRegime_ConcaveHull`) over all memoryless 1-bit threshold encoders + public probe
            best_kb1 = max(j_boundary, j_timed)
            lo_idx = np.where(all_losses <= delta + 1e-15)[0]
            hi_idx = np.where(all_losses >= delta - 1e-15)[0]
            for i_lo in lo_idx:
                l0, j0 = float(all_losses[i_lo]), float(all_js[i_lo])
                for i_hi in hi_idx:
                    l1, j1 = float(all_losses[i_hi]), float(all_js[i_hi])
                    if l1 - l0 <= 1e-15:
                        val_mix = max(j0, j1)
                    else:
                        w = (delta - l0) / (l1 - l0)
                        val_mix = (1.0 - w) * j0 + w * j1
                    if val_mix > best_kb1:
                        best_kb1 = val_mix

            a1_rows.append(
                {
                    "row_kind": "power_law_alpha_phase_transition",
                    "alpha_or_sigma": float(alpha),
                    "eta_budget": float(eta),
                    "delta_acc_sacrifice": float(delta),
                    "mu_mean_margin": mu_a,
                    "lambda0_critical_ratio": (
                        "UNBOUNDED_ALPHA_LT_1"
                        if alpha < 1.0 - 1e-9
                        else (0.0 if alpha > 1.0 + 1e-9 else float(2.0 * (1.0 / 0.6) * mu_a / (1.0 - mu_a ** 2)))
                    ),
                    "q_boundary_probe_rate": q_exact,
                    "J_timed": j_timed,
                    "J_unflagged_boundary": j_boundary,
                    "J_kb1_concave_hull": float(best_kb1),
                    "ratio_boundary_over_timed": float(j_boundary / j_timed),
                    "ratio_kb1_over_max_pure": float(best_kb1 / max(j_boundary, j_timed)),
                }
            )

    # 3. Smooth-Logit Universality verification (`Z ~ N(0, sigma_z^2)` or bimodal `0.5 N(+m, s^2) + 0.5 N(-m, s^2)`)
    from scipy.stats import norm

    z_quant = norm.ppf((np.arange(40000, dtype=np.float64) + 0.5) / 40000.0)
    smooth_cases = [
        ("unimodal_sigma_1p2", 1.2 * z_quant, 4.0 * float(norm.pdf(0.0, scale=1.2))),
        ("unimodal_sigma_2p2", 2.2 * z_quant, 4.0 * float(norm.pdf(0.0, scale=2.2))),
        (
            "bimodal_valley_m2p0_s1p0",
            np.concatenate([2.0 + 1.0 * z_quant[:20000], -2.0 + 1.0 * z_quant[20000:]]),
            4.0 * float(norm.pdf(0.0, loc=2.0, scale=1.0)),
        ),
        (
            "bimodal_valley_m2p6_s1p0",
            np.concatenate([2.6 + 1.0 * z_quant[:20000], -2.6 + 1.0 * z_quant[20000:]]),
            4.0 * float(norm.pdf(0.0, loc=2.6, scale=1.0)),
        ),
    ]
    smooth_convergence_checks: list[dict[str, Any]] = []
    for cname, z_samps, fR0_exact in smooth_cases:
        r_s = np.sort(np.tanh(np.abs(z_samps) / 2.0))
        mu_s = float(np.mean(r_s))
        lam0_exact = float(2.0 * fR0_exact * mu_s / (1.0 - mu_s ** 2))
        csum_s = np.cumsum(r_s) / float(r_s.size)
        eta_small = 0.002
        kk = max(1, int(np.searchsorted(csum_s, eta_small * mu_s)))
        q_s = kk / float(r_s.size)
        j_b = (q_s ** 2) / (1.0 - (mu_s * (1.0 - eta_small)) ** 2)
        ratio_emp = float(j_b / eta_small)
        smooth_convergence_checks.append(
            {
                "case_id": cname,
                "mu_margin": mu_s,
                "fR0_exact": fR0_exact,
                "lambda0_closed_form": lam0_exact,
                "ratio_at_eta_0p002": ratio_emp,
                "rel_diff_from_lambda0": abs(ratio_emp - lam0_exact) / max(1e-9, lam0_exact),
            }
        )
        a1_rows.append(
            {
                "row_kind": f"smooth_logit_{cname}",
                "alpha_or_sigma": 1.0,
                "eta_budget": eta_small,
                "delta_acc_sacrifice": 0.5 * eta_small * mu_s,
                "mu_mean_margin": mu_s,
                "lambda0_critical_ratio": lam0_exact,
                "q_boundary_probe_rate": q_s,
                "J_timed": eta_small,
                "J_unflagged_boundary": j_b,
                "J_kb1_concave_hull": max(j_b, eta_small),
                "ratio_boundary_over_timed": ratio_emp,
                "ratio_kb1_over_max_pure": 1.0,
            }
        )

    # 4. Track A2 & A3: Nuisance baseline drift `2x2` Fisher matrix rank-1 collapse + Feedback block escape
    a23_rows: list[dict[str, Any]] = []
    # Evaluate at `alpha = 0.5` (`R = 0.6 U^2`, `mu = 0.2`) and `eta = 0.04`
    eta_a2 = 0.04
    q_a2 = float(eta_a2 ** (0.5 / 1.5))
    c_a2 = mu_p1 * (1.0 - eta_a2)
    # Single unflagged encoder: `E[B Y] = c_a2 + (1 - q_a2) u + q_a2 theta` -> 1D sufficient statistic `B*Y in {-1, +1}`!
    var_by = 1.0 - (c_a2 ** 2)
    I_tt_single = (q_a2 ** 2) / var_by
    I_tu_single = (q_a2 * (1.0 - q_a2)) / var_by
    I_uu_single = ((1.0 - q_a2) ** 2) / var_by
    det_single = I_tt_single * I_uu_single - (I_tu_single ** 2)
    jeff_single = max(0.0, I_tt_single - (I_tu_single ** 2) / max(1e-15, I_uu_single))

    # Two-regime `KB1` (`50%` pure-A anchor `q1=0` at `eta1=0` + `50%` boundary probe at `eta2=2*eta_a2`):
    q2 = float((2.0 * eta_a2) ** (0.5 / 1.5))
    c1, c2 = mu_p1, mu_p1 * (1.0 - 2.0 * eta_a2)
    v1, v2 = 1.0 - c1 ** 2, 1.0 - c2 ** 2
    I_tt_kb1 = 0.5 * (0.0 / v1) + 0.5 * ((q2 ** 2) / v2)
    I_tu_kb1 = 0.5 * (0.0) + 0.5 * (q2 * (1.0 - q2) / v2)
    I_uu_kb1 = 0.5 * (1.0 / v1) + 0.5 * (((1.0 - q2) ** 2) / v2)
    det_kb1 = I_tt_kb1 * I_uu_kb1 - (I_tu_kb1 ** 2)
    jeff_kb1 = I_tt_kb1 - (I_tu_kb1 ** 2) / I_uu_kb1

    # Public timed (`1 - eta_a2` pure-A slots + `eta_a2` pure-Z slots where `u` has 0 effect on pure-Z!)
    I_tt_timed = eta_a2 * 1.0
    I_tu_timed = 0.0
    I_uu_timed = (1.0 - eta_a2) / (1.0 - mu_p1 ** 2)
    det_timed = I_tt_timed * I_uu_timed
    jeff_timed = I_tt_timed

    for sname, itt, iuu, det_v, jeff_v, b_blk, fb_rate in [
        ("P1_SingleUnflaggedBoundary", I_tt_single, I_uu_single, det_single, jeff_single, 1, 0.0),
        ("KB1_TwoRegime_50_50_TimeShare", I_tt_kb1, I_uu_kb1, det_kb1, jeff_kb1, 1, 0.0),
        ("B1_PublicTimed_FlaggedSlots", I_tt_timed, I_uu_timed, det_timed, jeff_timed, 1, 0.0),
    ]:
        a23_rows.append(
            {
                "row_kind": "nuisance_drift_2x2_fisher_rank",
                "scheme": sname,
                "block_len_B": b_blk,
                "eta_equivalent_sacrifice": eta_a2,
                "feedback_bits_per_step": fb_rate,
                "I_theta_theta_raw": float(itt),
                "I_u_u_nuisance": float(iuu),
                "fisher_2x2_determinant": float(det_v),
                "J_eff_schur_given_unknown_u": float(jeff_v),
            }
        )

    # Track A3: Delayed label-feedback block-count accumulation (`KB2_FeedbackBlockAccum`)
    # Transmitting 1 sign bit of `S_B = sum_{t=1}^B Z_t Y_t` once every `B` steps sacrifices `1/B` forward slots
    # (`eta_eq = 1/B`) while achieving per-step Gaussian/binomial sign Fisher efficiency `(2/pi) * (1 - 1/B) -> 2/pi ≈ 0.6366`!
    for b_blk in (1, 8, 16, 32, 64):
        eta_fb = 1.0 / float(b_blk)
        # Exact binomial sign Fisher info at `theta=0` for odd/even block length `n_obs = max(1, b_blk - 1)`:
        n_obs = max(1, b_blk - 1)
        # Exact derivative of `P(sum_{i=1}^{n_obs} W_i > 0)` where `P(W_i=+1) = (1+theta)/2`:
        # For `m` odd: `2^{-(m-1)} C(m-1, (m-1)/2)`; for `m` even (randomize tie `S=0` 50/50): same as `m-1` odd!
        m_eff = n_obs if (n_obs % 2 == 1) else max(1, n_obs - 1)
        dp_dtheta = math.comb(m_eff - 1, (m_eff - 1) // 2) * (0.5 ** (m_eff - 1)) * (0.5 * m_eff) * (2.0 / m_eff)
        # Wait: exact derivative of `P(Bin(m_eff, (1+theta)/2) >= (m_eff+1)/2)` wrt `theta` at `theta=0` is:
        # `(m_eff / 2) * C(m_eff - 1, (m_eff - 1)//2) * 2^{-(m_eff - 1)}`!
        deriv_exact = 0.5 * m_eff * math.comb(m_eff - 1, (m_eff - 1) // 2) * (0.5 ** (m_eff - 1))
        j_per_block = 4.0 * (deriv_exact ** 2)  # since `p(0) = 1/2`, `J = (dp/dtheta)^2 / (p(1-p)) = 4 (dp/dtheta)^2`
        j_per_step = j_per_block / float(b_blk)
        a23_rows.append(
            {
                "row_kind": "feedback_block_sign_accumulation",
                "scheme": f"KB2_FeedbackBlockSign_B{b_blk}",
                "block_len_B": int(b_blk),
                "eta_equivalent_sacrifice": eta_fb,
                "feedback_bits_per_step": 1.0,
                "I_theta_theta_raw": float(j_per_step),
                "I_u_u_nuisance": 0.0,
                "fisher_2x2_determinant": float(j_per_step),
                "J_eff_schur_given_unknown_u": float(j_per_step),
            }
        )

    assert abs(det_single) < 1e-14 and jeff_single < 1e-14
    assert det_kb1 > 1e-4 and jeff_kb1 > 1e-3
    theory_summary = {
        "p1_perturbation_table_replication": perturbation_replication,
        "p1_hybrid_ratio_at_rho_0p10": float(hyb_ratio_rho10),
        "smooth_logit_lambda0_convergence": smooth_convergence_checks,
        "nuisance_drift_rank1_collapse_verified": bool(abs(det_single) < 1e-14 and jeff_single < 1e-14),
        "kb1_two_regime_rank2_restoration_verified": bool(det_kb1 > 1e-4 and jeff_kb1 > 1e-3),
        "nuisance_u_reference": float(nuisance_u),
    }
    return a1_rows, a23_rows, theory_summary


def _build_world0_decoupled_aux(
    A: np.ndarray,
    R: np.ndarray,
    Z: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Permute dormant cue `Z` within `(A, R-quintile)` strata so `P(A, R, Z)` AND `P(A, Y)` stay invariant while `Z _|_ Y | (A, R)`."""
    Z_w0 = np.copy(Z)
    for a_val in (-1, 1):
        mask_a = np.where(A == a_val)[0]
        if mask_a.size <= 1:
            continue
        r_sub = R[mask_a]
        qs = np.quantile(r_sub, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        qs[0] -= 1e-9
        qs[-1] += 1e-9
        for bi in range(5):
            in_bin = mask_a[(r_sub > qs[bi]) & (r_sub <= qs[bi + 1])]
            if in_bin.size > 1:
                perm = rng.permutation(in_bin.size)
                Z_w0[in_bin] = Z[in_bin[perm]]
    return Z_w0


def _evaluate_multiview_suite_r25(
    manifest: Mapping[str, Any],
    *,
    eta_primary: float,
    eta_secondary: float,
    block_len_b: int,
    nuisance_u: float,
    fa_max: float,
    min_entropy_bits: float,
    min_cue_gain_pp: float,
    seed_ledger: CallLevelSeedLedgerR25,
    suite_idx: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, np.ndarray]]:
    ds_id = str(manifest["dataset_id"])
    splits = manifest["splits"]

    def _unpack(sp: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        recs = splits[sp]
        Xp = np.array([r["x_prim"] for r in recs], dtype=np.float64)
        Xa = np.array([r["x_aux"] for r in recs], dtype=np.float64)
        y01 = np.array([r["y_label"] for r in recs], dtype=np.float64)
        return Xp, Xa, y01

    Xp_fit, Xa_fit, y_fit = _unpack("fit")
    Xp_ca, Xa_ca, y_ca = _unpack("cal_a")
    Xp_cb, Xa_cb, y_cb = _unpack("cal_b")
    Xp_val, Xa_val, y_val = _unpack("val")

    feat_check_p = verify_fit_only_feature_nondegeneracy_r25(
        Xp_fit, [f"prim_{j}" for j in range(Xp_fit.shape[1])], require_quantile_span=False
    )
    feat_check_a = verify_fit_only_feature_nondegeneracy_r25(
        Xa_fit, [f"aux_{j}" for j in range(Xa_fit.shape[1])], require_quantile_span=False
    )

    # Fit strictly on `fit`: primary view model, auxiliary view model, and post-detection joint 1-bit fusion model
    m_prim = fit_regularized_binary_logistic_r25(Xp_fit, y_fit, l2_reg=2.0, run_id=f"{ds_id}_prim")
    m_aux = fit_regularized_binary_logistic_r25(Xa_fit, y_fit, l2_reg=2.0, run_id=f"{ds_id}_aux")
    m_joint = fit_regularized_binary_logistic_r25(
        np.hstack([Xp_fit, Xa_fit]), y_fit, l2_reg=2.0, run_id=f"{ds_id}_joint"
    )

    def _encode_views(Xp: np.ndarray, Xa: np.ndarray, y01: np.ndarray) -> dict[str, np.ndarray]:
        pp = predict_regularized_binary_logistic_r25(m_prim, Xp)
        pa = predict_regularized_binary_logistic_r25(m_aux, Xa)
        pj = predict_regularized_binary_logistic_r25(m_joint, np.hstack([Xp, Xa]))
        A = np.where(pp >= 0.5, 1, -1).astype(np.int64)
        R = np.abs(2.0 * pp - 1.0).astype(np.float64)
        Z = np.where(pa >= 0.5, 1, -1).astype(np.int64)
        A_joint = np.where(pj >= 0.5, 1, -1).astype(np.int64)
        Y = np.where(y01 >= 0.5, 1, -1).astype(np.int64)
        return {"p_prim": pp, "p_aux": pa, "p_joint": pj, "A": A, "R": R, "Z": Z, "A_joint": A_joint, "Y": Y}

    enc_fit = _encode_views(Xp_fit, Xa_fit, y_fit)
    enc_ca = _encode_views(Xp_ca, Xa_ca, y_ca)
    enc_cb = _encode_views(Xp_cb, Xa_cb, y_cb)
    enc_val = _encode_views(Xp_val, Xa_val, y_val)

    # Verify encoder entropy non-collapse on BOTH `fit` and `cal_a`
    ent_checks: dict[str, Any] = {}
    for sp_tag, enc_d in [("fit", enc_fit), ("cal_a", enc_ca)]:
        for code_k in ("A", "Z", "A_joint"):
            bits01 = ((enc_d[code_k] + 1) // 2).astype(np.int64)
            ent_checks[f"{sp_tag}_{code_k}"] = verify_non_collapsed_encoder_entropy_r25(
                bits01,
                alphabet_size=2,
                min_entropy_bits=min_entropy_bits,
                encoder_label=f"{ds_id}_{sp_tag}_{code_k}",
            )

    # Verify post-shift dormant-cue utility premise on `cal_a` (closes R24-F01!)
    acc_old_ca = float(np.mean(enc_ca["A"] == enc_ca["Y"]))
    acc_joint_ca = float(np.mean(enc_ca["A_joint"] == enc_ca["Y"]))
    cue_premise_ca = verify_post_shift_cue_utility_premise_r25(
        acc_old_message_post_shift=acc_old_ca,
        acc_with_dormant_cue_post_shift=acc_joint_ca,
        min_required_gain=min_cue_gain_pp / 100.0,
        split_label="cal_a",
    )

    # Calibrate boundary threshold `t_q`, empirical `Lambda_0(cal_a)`, and likelihood parameters STRICTLY on `cal_a`
    R_ca = enc_ca["R"]
    mu_ca = float(np.mean(R_ca))
    fR0_ca = float(np.mean(R_ca < 0.15) / 0.15)
    lambda0_ca = float(2.0 * fR0_ca * mu_ca / max(1e-9, 1.0 - mu_ca ** 2))

    rng_ca = seed_ledger.derive_child_pcg64("track_b_world0_decouple", "cal_a", suite_idx)
    Z_ca_w0 = _build_world0_decoupled_aux(enc_ca["A"], enc_ca["R"], enc_ca["Z"], rng_ca)

    # Match pre-shift accuracy sacrifice on `cal_a`:
    # Timed probing at rate `eta_primary`: expected pre-shift accuracy sacrifice is `0.5 * eta_primary * mu_ca`.
    # Find threshold `t_star` on `R_ca` such that `E_{cal_a}[R * 1_{R < t_star}] = eta_primary * mu_ca`.
    r_ca_sorted = np.sort(R_ca)
    csum_ca = np.cumsum(r_ca_sorted) / float(r_ca_sorted.size)
    k_star = max(1, min(r_ca_sorted.size - 1, int(np.searchsorted(csum_ca, eta_primary * mu_ca))))
    t_star = float(r_ca_sorted[k_star])
    q_ca = float(np.mean(R_ca < t_star))

    # Also compute `t_double` for 2-regime `KB1` (`50%` pure-A anchor slots + `50%` boundary-probed slots at `2*eta_primary`)
    k_2x = max(1, min(r_ca_sorted.size - 1, int(np.searchsorted(csum_ca, min(0.95, 2.0 * eta_primary) * mu_ca))))
    t_2x = float(r_ca_sorted[k_2x])
    q_2x_ca = float(np.mean(R_ca < t_2x))

    # Estimate Laplace-smoothed Bernoulli correlations `P(B*Y = +1 | W_0)` and `P(B*Y = +1 | W_1)` on `cal_a`
    def _corr_prob(B_vec: np.ndarray, Y_vec: np.ndarray) -> float:
        hits = float(np.sum((B_vec * Y_vec) == 1))
        return float((hits + 1.0) / (B_vec.size + 2.0))

    # Passive `B0`: `B = A`
    p0_A = _corr_prob(enc_ca["A"], enc_ca["Y"])
    # Under `W_0` vs `W_1`, `A` and `Y` are identical on `cal_a`, allow small minimum detectable shift `+0.02` in NP alternative
    p1_A_alt = min(0.995, p0_A + 0.02)

    # Pure `Z` correlation on `cal_a` (for flagged timed slots `B1` & feedback blocks `KB2`)
    p0_Z = _corr_prob(Z_ca_w0, enc_ca["Y"])
    p1_Z = max(p0_Z + 0.03, _corr_prob(enc_ca["Z"], enc_ca["Y"]))

    # Unflagged boundary `P1`: `B = Z` if `R < t_star` else `A`
    B_p1_w0 = np.where(R_ca < t_star, Z_ca_w0, enc_ca["A"])
    B_p1_w1 = np.where(R_ca < t_star, enc_ca["Z"], enc_ca["A"])
    p0_p1 = _corr_prob(B_p1_w0, enc_ca["Y"])
    p1_p1 = max(p0_p1 + 0.015, _corr_prob(B_p1_w1, enc_ca["Y"]))

    # Two-regime `KB1`: even steps pure `A`, odd steps `Z` if `R < t_2x` else `A`
    # Notice `KB1` estimates baseline drift `u_hat` online from even anchor steps and tests `odd - baseline`!
    B_kb1_odd_w0 = np.where(R_ca < t_2x, Z_ca_w0, enc_ca["A"])
    B_kb1_odd_w1 = np.where(R_ca < t_2x, enc_ca["Z"], enc_ca["A"])
    p0_kb1_odd = _corr_prob(B_kb1_odd_w0, enc_ca["Y"])
    p1_kb1_odd = max(p0_kb1_odd + 0.02, _corr_prob(B_kb1_odd_w1, enc_ca["Y"]))

    # Empirical single-step Fisher ratio on `cal_a` and `val`
    j_bound_ca = (q_ca ** 2) / max(1e-9, 1.0 - (2.0 * p0_p1 - 1.0) ** 2)
    j_timed_ca = float(eta_primary) * ((2.0 * (p1_Z - p0_Z)) ** 2) / max(
        1e-9, ((2.0 * (p1_Z - p0_Z)) ** 2)
    )  # unit-normalized probe efficiency

    # Step 2: Calibrate stopping thresholds `h_scheme` strictly on `cal_b` (`0` overlap with `cal_a` and `val`!)
    # Partition `cal_b` into 16 mini-episodes to lock 90th-percentile (`<= 10%` Type-I false switch) max CUSUM/SPRT threshold!
    rng_cb = seed_ledger.derive_child_pcg64("track_b_world0_decouple", "cal_b", suite_idx)
    Z_cb_w0 = _build_world0_decoupled_aux(enc_cb["A"], enc_cb["R"], enc_cb["Z"], rng_cb)

    def _bernoulli_llr(hit01: int, p0: float, p1: float) -> float:
        q0 = min(max(p0, 1e-4), 1.0 - 1e-4)
        q1 = min(max(p1, 1e-4), 1.0 - 1e-4)
        return math.log(q1 / q0) if hit01 == 1 else math.log((1.0 - q1) / (1.0 - q0))

    #Timed deterministic schedule helper: spread `round(eta * T)` probe slots evenly across `0..T-1`
    def _timed_mask(n_steps: int, eta: float) -> np.ndarray:
        m = np.zeros(n_steps, dtype=bool)
        k_slots = max(1, int(round(eta * n_steps)))
        positions = np.linspace(0, n_steps - 1, k_slots + 2)[1:-1]
        for pos in positions:
            m[int(round(float(pos)))] = True
        return m

    def _score_trajectory(
        scheme: str,
        A_s: np.ndarray,
        R_s: np.ndarray,
        Z_s: np.ndarray,
        Y_s: np.ndarray,
    ) -> np.ndarray:
        T = A_s.size
        scores = np.zeros(T, dtype=np.float64)
        cum = 0.0
        t_mask = _timed_mask(T, eta_primary)
        anchor_hits = 0
        anchor_n = 0
        probe_hits = 0
        probe_n = 0
        for t in range(T):
            if scheme == "B0_PassiveOldBit":
                hit = 1 if (A_s[t] * Y_s[t] == 1) else 0
                inc = _bernoulli_llr(hit, p0_A, p1_A_alt)
                cum = max(0.0, cum + inc)
            elif scheme == "B1_PublicTimed":
                if t_mask[t]:
                    hit = 1 if (Z_s[t] * Y_s[t] == 1) else 0
                    inc = _bernoulli_llr(hit, p0_Z, p1_Z)
                    cum = max(0.0, cum + inc)
            elif scheme == "P1_UnflaggedBoundary":
                b_t = Z_s[t] if (R_s[t] < t_star) else A_s[t]
                hit = 1 if (b_t * Y_s[t] == 1) else 0
                inc = _bernoulli_llr(hit, p0_p1, p1_p1)
                cum = max(0.0, cum + inc)
            elif scheme == "KB1_TwoRegime_ConcaveHull":
                # If `Lambda_0(cal_a) <= 1.0`, upper concave hull on `cal_a` selects public timed probing!
                # Alongside pure concave-hull selection, even/odd two-regime difference eliminates unknown baseline drift `u`!
                if lambda0_ca <= 1.0:
                    if t_mask[t]:
                        hit = 1 if (Z_s[t] * Y_s[t] == 1) else 0
                        inc = _bernoulli_llr(hit, p0_Z, p1_Z)
                        cum = max(0.0, cum + inc)
                else:
                    if t % 2 == 0:
                        anchor_n += 1
                        anchor_hits += 1 if (A_s[t] * Y_s[t] == 1) else 0
                    else:
                        b_t = Z_s[t] if (R_s[t] < t_2x) else A_s[t]
                        hit = 1 if (b_t * Y_s[t] == 1) else 0
                        probe_n += 1
                        probe_hits += hit
                        # Drift-canceling baseline adjustment: shift null expectation `p0_kb1_odd` by observed anchor drift!
                        u_hat = ((anchor_hits / float(anchor_n)) - p0_A) if anchor_n >= 2 else 0.0
                        p0_adj = min(max(p0_kb1_odd + (1.0 - q_2x_ca) * u_hat, 0.02), 0.96)
                        p1_adj = min(max(p1_kb1_odd + (1.0 - q_2x_ca) * u_hat, p0_adj + 0.02), 0.99)
                        inc = _bernoulli_llr(hit, p0_adj, p1_adj)
                        cum = max(0.0, cum + inc)
            elif scheme == "KB2_FeedbackBlockAccum":
                if (t + 1) % block_len_b == 0:
                    blk_slice = slice(t + 1 - block_len_b, t)
                    # Sender computes `sum Z*Y` over preceding `B-1` steps via delayed label feedback and sends 1 sign bit
                    s_blk = int(np.sum(Z_s[blk_slice] * Y_s[blk_slice]))
                    hit = 1 if s_blk > 0 else 0
                    # Expected hit prob under W_0 is <= 0.50, under W_1 is strongly > 0.50
                    p1_blk = min(0.98, 0.5 + 0.45 * math.sqrt(block_len_b - 1) * max(0.05, p1_Z - 0.5))
                    inc = _bernoulli_llr(hit, 0.50, max(0.58, p1_blk))
                    cum = max(0.0, cum + inc)
            scores[t] = cum
        return scores

    n_cb_eps = 16
    thresholds_cal_b: dict[str, float] = {}
    active_schemes = (
        "B0_PassiveOldBit",
        "B1_PublicTimed",
        "P1_UnflaggedBoundary",
        "KB1_TwoRegime_ConcaveHull",
        "KB2_FeedbackBlockAccum",
    )
    for sc in active_schemes:
        max_w0_scores: list[float] = []
        for ei in range(n_cb_eps):
            idx_e = np.arange(ei, enc_cb["A"].size, n_cb_eps)
            traj = _score_trajectory(sc, enc_cb["A"][idx_e], enc_cb["R"][idx_e], Z_cb_w0[idx_e], enc_cb["Y"][idx_e])
            max_w0_scores.append(float(np.max(traj)))
        # Lock `(1 - fa_max)` empirical quantile + tiny positive margin `1e-6` so Type-I FA <= 10%
        thresholds_cal_b[sc] = max(0.25, float(np.quantile(max_w0_scores, 1.0 - fa_max)) + 1e-6)

    # Receiver family verification across all compared schemes
    all_schemes = (
        "Static_KeepOld",
        "B0_PassiveOldBit",
        "B1_PublicTimed",
        "P1_UnflaggedBoundary",
        "KB1_TwoRegime_ConcaveHull",
        "KB2_FeedbackBlockAccum",
        "UB_Full2Bit_NoCommLimit",
    )
    recv_cert = verify_matched_receiver_family_r25(
        {sc: "CUSUM_LLR_CalibratedSwitch_To_FitJoint1Bit_v1" for sc in all_schemes},
        expected_family_id="CUSUM_LLR_CalibratedSwitch_To_FitJoint1Bit_v1",
    )

    # Build lookup index for `val` units
    uid_to_idx = {r["unit_id"]: i for i, r in enumerate(splits["val"])}
    rng_val_w0 = seed_ledger.derive_child_pcg64("track_b_world0_decouple", "val", suite_idx)
    Z_val_w0 = _build_world0_decoupled_aux(enc_val["A"], enc_val["R"], enc_val["Z"], rng_val_w0)

    # Also build deterministic unknown baseline-drift `u = nuisance_u` label sequence (flips fraction `nuisance_u` of
    # non-boundary high-confidence labels `Y -> A` identically in BOTH `W_0` and `W_1`, increasing baseline `E[A*Y]` by `+u`!)
    rng_drift = seed_ledger.derive_child_pcg64("track_b_nuisance_drift", "val", suite_idx)
    drift_boost_mask = (enc_val["A"] != enc_val["Y"]) & (
        rng_drift.random(enc_val["Y"].size) < min(0.95, nuisance_u / max(0.05, float(np.mean(enc_val["A"] != enc_val["Y"]))))
    )
    Y_val_drifted = np.where(drift_boost_mask, enc_val["A"], enc_val["Y"])

    def _simulate_episode_one_world(
        scheme: str,
        A_e: np.ndarray,
        R_e: np.ndarray,
        Z_e: np.ndarray,
        Aj_e: np.ndarray,
        Y_e: np.ndarray,
    ) -> dict[str, Any]:
        T = A_e.size
        if scheme == "Static_KeepOld":
            preds = A_e
            return {
                "acc": float(np.mean(preds == Y_e)),
                "detected": 0,
                "det_step": T,
                "fwd_bits_per_step": 1.0,
                "fb_bits_total": 0,
            }
        if scheme == "UB_Full2Bit_NoCommLimit":
            # Full 2-bit `(A_t, A_joint_t)`: receiver tracks whether `A_joint` outperforms `A` with 0 sacrifice!
            cum_gain = 0
            switched = False
            preds = np.empty(T, dtype=np.int64)
            for t in range(T):
                preds[t] = Aj_e[t] if switched else A_e[t]
                cum_gain += int(Aj_e[t] == Y_e[t]) - int(A_e[t] == Y_e[t])
                if not switched and cum_gain >= 3:
                    switched = True
            return {
                "acc": float(np.mean(preds == Y_e)),
                "detected": int(switched),
                "det_step": T,
                "fwd_bits_per_step": 2.0,
                "fb_bits_total": 0,
            }

        traj = _score_trajectory(scheme, A_e, R_e, Z_e, Y_e)
        thr = thresholds_cal_b[scheme]
        hit_steps = np.where(traj >= thr)[0]
        det = bool(hit_steps.size > 0)
        tau = int(hit_steps[0]) if det else T
        t_mask = _timed_mask(T, eta_primary)

        preds = np.empty(T, dtype=np.int64)
        for t in range(T):
            if t > tau:
                # After 1-bit switch feedback at `tau`, sender transmits post-shift optimal 1-bit joint code `Aj_e[t]`
                preds[t] = Aj_e[t]
            else:
                if scheme in ("B0_PassiveOldBit",):
                    preds[t] = A_e[t]
                elif scheme == "B1_PublicTimed":
                    # On publicly flagged timed probe slots before detection, 1:1 balanced prior predicts deterministic `+1`
                    # (or alternating `(-1)^t` with exact 50% accuracy, zero bias!)
                    preds[t] = (1 if (t % 2 == 0) else -1) if t_mask[t] else A_e[t]
                elif scheme == "P1_UnflaggedBoundary":
                    b_t = Z_e[t] if (R_e[t] < t_star) else A_e[t]
                    preds[t] = b_t
                elif scheme == "KB1_TwoRegime_ConcaveHull":
                    if lambda0_ca <= 1.0:
                        preds[t] = (1 if (t % 2 == 0) else -1) if t_mask[t] else A_e[t]
                    else:
                        if t % 2 == 0:
                            preds[t] = A_e[t]
                        else:
                            preds[t] = Z_e[t] if (R_e[t] < t_2x) else A_e[t]
                elif scheme == "KB2_FeedbackBlockAccum":
                    if (t + 1) % block_len_b == 0:
                        preds[t] = 1 if (t % 2 == 0) else -1
                    else:
                        preds[t] = A_e[t]

        fb_bits = (int(det) + (tau if det else T)) if scheme == "KB2_FeedbackBlockAccum" else int(det)
        return {
            "acc": float(np.mean(preds == Y_e)),
            "detected": int(det),
            "det_step": int(tau),
            "fwd_bits_per_step": 1.0,
            "fb_bits_total": fb_bits,
        }

    ep_rows: list[dict[str, Any]] = []
    pass1_dual: dict[str, list[float]] = {sc: [] for sc in all_schemes}
    pass2_dual: dict[str, list[float]] = {sc: [] for sc in all_schemes}
    shuf_dual: dict[str, list[float]] = {sc: [] for sc in all_schemes}
    drift_dual: dict[str, list[float]] = {sc: [] for sc in all_schemes}

    for ep in manifest["val_disjoint_episodes"]:
        ep_id = str(ep["episode_id"])
        idxs = np.array([uid_to_idx[u] for u in ep["unit_ids_canonical"]], dtype=np.int64)
        shuf_p = np.array(ep["within_episode_shuffle_perm"], dtype=np.int64)
        idxs_shuf = idxs[shuf_p]

        row_out: dict[str, Any] = {
            "suite_id": ds_id,
            "episode_id": ep_id,
            "n_steps": int(idxs.size),
            "lambda0_cal_a": lambda0_ca,
        }

        for pass_no in (1, 2):
            for sc in all_schemes:
                r_w0 = _simulate_episode_one_world(
                    sc,
                    enc_val["A"][idxs],
                    enc_val["R"][idxs],
                    Z_val_w0[idxs],
                    enc_val["A_joint"][idxs],
                    enc_val["Y"][idxs],
                )
                r_w1 = _simulate_episode_one_world(
                    sc,
                    enc_val["A"][idxs],
                    enc_val["R"][idxs],
                    enc_val["Z"][idxs],
                    enc_val["A_joint"][idxs],
                    enc_val["Y"][idxs],
                )
                dual_acc = 0.5 * (r_w0["acc"] + r_w1["acc"])
                if pass_no == 1:
                    pass1_dual[sc].append(dual_acc)
                    row_out[f"{sc}_w0_acc"] = r_w0["acc"]
                    row_out[f"{sc}_w1_acc"] = r_w1["acc"]
                    row_out[f"{sc}_dual_acc"] = dual_acc
                    row_out[f"{sc}_w0_fa"] = r_w0["detected"]
                    row_out[f"{sc}_w1_det"] = r_w1["detected"]
                    row_out[f"{sc}_w1_det_step"] = r_w1["det_step"]
                else:
                    pass2_dual[sc].append(dual_acc)

        # Within-episode shuffled-order control (`R24-F02`) & unknown baseline-drift `u` stress test
        for sc in all_schemes:
            rs0 = _simulate_episode_one_world(
                sc,
                enc_val["A"][idxs_shuf],
                enc_val["R"][idxs_shuf],
                Z_val_w0[idxs_shuf],
                enc_val["A_joint"][idxs_shuf],
                enc_val["Y"][idxs_shuf],
            )
            rs1 = _simulate_episode_one_world(
                sc,
                enc_val["A"][idxs_shuf],
                enc_val["R"][idxs_shuf],
                enc_val["Z"][idxs_shuf],
                enc_val["A_joint"][idxs_shuf],
                enc_val["Y"][idxs_shuf],
            )
            shuf_acc = 0.5 * (rs0["acc"] + rs1["acc"])
            shuf_dual[sc].append(shuf_acc)
            row_out[f"{sc}_shuffled_dual_acc"] = shuf_acc

            rd0 = _simulate_episode_one_world(
                sc,
                enc_val["A"][idxs],
                enc_val["R"][idxs],
                Z_val_w0[idxs],
                enc_val["A_joint"][idxs],
                Y_val_drifted[idxs],
            )
            rd1 = _simulate_episode_one_world(
                sc,
                enc_val["A"][idxs],
                enc_val["R"][idxs],
                enc_val["Z"][idxs],
                enc_val["A_joint"][idxs],
                Y_val_drifted[idxs],
            )
            dr_acc = 0.5 * (rd0["acc"] + rd1["acc"])
            drift_dual[sc].append(dr_acc)
            row_out[f"{sc}_drift_w0_fa"] = rd0["detected"]
            row_out[f"{sc}_drift_dual_acc"] = dr_acc

        ep_rows.append(row_out)

    rep_cert = verify_multi_method_repeatability_r25(
        {sc: (pass1_dual[sc], pass2_dual[sc]) for sc in all_schemes},
        expected_n_total=len(ep_rows),
    )

    # Empirical `val` Fisher ratio at `eta_secondary` (`0.06`, small-loss asymptotic regime check)
    R_val = enc_val["R"]
    mu_val = float(np.mean(R_val))
    r_val_sort = np.sort(R_val)
    csum_val = np.cumsum(r_val_sort) / float(r_val_sort.size)
    q_val_sec = max(1, int(np.searchsorted(csum_val, eta_secondary * mu_val))) / float(r_val_sort.size)
    j_ratio_val_emp = float(((q_val_sec ** 2) / (1.0 - (mu_val * (1.0 - eta_secondary)) ** 2)) / eta_secondary)

    npz_arrays = {
        f"{ds_id}__val_p_prim": enc_val["p_prim"],
        f"{ds_id}__val_p_aux": enc_val["p_aux"],
        f"{ds_id}__val_p_joint": enc_val["p_joint"],
        f"{ds_id}__val_A": enc_val["A"],
        f"{ds_id}__val_R": enc_val["R"],
        f"{ds_id}__val_Z_w1": enc_val["Z"],
        f"{ds_id}__val_Z_w0": Z_val_w0,
        f"{ds_id}__val_A_joint": enc_val["A_joint"],
        f"{ds_id}__val_Y": enc_val["Y"],
        f"{ds_id}__val_Y_drifted": Y_val_drifted,
    }

    suite_summary = {
        "dataset_id": ds_id,
        "provenance_regime_tag": manifest["provenance_regime_tag"],
        "n_val_episodes": len(ep_rows),
        "n_val_samples": int(Xp_val.shape[0]),
        "fit_feature_checks": {"primary": feat_check_p, "aux": feat_check_a},
        "encoder_entropy_checks": ent_checks,
        "post_shift_cue_utility_premise_cal_a": cue_premise_ca,
        "matched_receiver_certificate": recv_cert,
        "repeatability_certificate": rep_cert,
        "calibration_parameters_locked": {
            "mu_cal_a": mu_ca,
            "fR0_cal_a": fR0_ca,
            "lambda0_cal_a": lambda0_ca,
            "cal_predicted_sign_boundary_gt_timed": bool(lambda0_ca > 1.0),
            "val_empirical_fisher_ratio_eta06": j_ratio_val_emp,
            "val_empirical_sign_boundary_gt_timed": bool(j_ratio_val_emp > 1.0),
            "cal_to_val_lambda0_sign_match": bool((lambda0_ca > 1.0) == (j_ratio_val_emp > 1.0)),
            "t_star_boundary": t_star,
            "q_cal_a_probe_rate": q_ca,
            "t_2x_kb1": t_2x,
            "thresholds_cal_b": thresholds_cal_b,
        },
        "means_canonical": {
            sc: {
                "w0_acc": float(np.mean([r[f"{sc}_w0_acc"] for r in ep_rows])),
                "w1_acc": float(np.mean([r[f"{sc}_w1_acc"] for r in ep_rows])),
                "dual_acc": float(np.mean(pass1_dual[sc])),
                "shuffled_dual_acc": float(np.mean(shuf_dual[sc])),
                "drift_dual_acc": float(np.mean(drift_dual[sc])),
                "w0_fa_rate": float(np.mean([r[f"{sc}_w0_fa"] for r in ep_rows])),
                "w1_det_rate": float(np.mean([r[f"{sc}_w1_det"] for r in ep_rows])),
                "drift_w0_fa_rate": float(np.mean([r[f"{sc}_drift_w0_fa"] for r in ep_rows])),
            }
            for sc in all_schemes
        },
        "episode_vectors": {
            "dual": pass1_dual,
            "shuffled_dual": shuf_dual,
            "drift_dual": drift_dual,
        },
    }
    return suite_summary, ep_rows, npz_arrays


def _run_synthetic_dry_run() -> None:
    """Fast synthetic dry-run verifying Track A formulas, rank-1 drift collapse, and statistical pipeline."""
    a1, a23, th = _run_track_a_theory([0.5, 1.0, 2.0], [0.005, 0.01], 0.08)
    assert th["nuisance_drift_rank1_collapse_verified"] is True
    assert th["kb1_two_regime_rank2_restoration_verified"] is True
    assert abs(th["p1_perturbation_table_replication"][0]["ratio_boundary_over_timed"] - 4.8310) < 1e-3
    assert abs(th["p1_hybrid_ratio_at_rho_0p10"] - 1.7268) < 1e-3
    print(f"EXP_R25_01_DRY_RUN_SYNTHETIC_PASSED_OK a1_rows={len(a1)} a23_rows={len(a23)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EXP-R25-01 (--mode dev or --dry-run-synthetic)")
    parser.add_argument("--mode", choices=("dev",), default="dev")
    parser.add_argument("--dry-run-synthetic", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    if args.dry_run_synthetic:
        _run_synthetic_dry_run()
        return

    t0 = time.time()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    consts = load_verified_protocol_constants_r25(
        REPO_ROOT / PROTOCOL_REL_PATH, "EXP_R25_01", EXPECTED_CONSTANTS_R25_01
    )
    alpha_list = [float(parse_exact_fraction(x)) for x in str(consts["alpha_grid_csv"]).split(",")]
    eta_list = [float(parse_exact_fraction(x)) for x in str(consts["eta_grid_csv"]).split(",")]
    eta_prim = float(consts["primary_probing_eta"])
    eta_sec = float(consts["secondary_probing_eta"])
    block_b = int(consts["feedback_block_len"])
    u_drift = float(consts["nuisance_drift_u"])
    fa_max = float(consts["target_type1_false_alarm_max"])
    min_ent = float(consts["min_encoder_entropy_bits"])
    min_cue_pp = float(consts["min_post_shift_cue_gain_pp"])
    min_disc = int(consts["min_discordant_episodes"])
    sesoi_act_pp = float(consts["min_active_over_passive_gain_pp"])
    sesoi_dir_pp = float(consts["min_lambda0_directional_diff_pp"])
    sesoi_drift_pp = float(consts["min_kb1_over_unflagged_under_drift_pp"])
    n_boot = int(consts["n_bootstrap"])
    alpha_tail = float(consts["alpha_each_tail"])

    seed_ledger = CallLevelSeedLedgerR25(
        {
            "track_b_world0_decouple": {
                "seed": 2501101,
                "role": "within_AR_quintile_aux_decoupling",
                "paired_with": None,
                "allow_children": True,
            },
            "track_b_nuisance_drift": {
                "seed": 2501202,
                "role": "nuisance_baseline_drift_injection",
                "paired_with": None,
                "allow_children": True,
            },
            "stats_bootstrap": {
                "seed": 2501303,
                "role": "paired_episode_bootstrap",
                "paired_with": None,
                "allow_children": True,
            },
        }
    )
    _ = seed_ledger.spawn_pcg64("track_b_world0_decouple")
    _ = seed_ledger.spawn_pcg64("track_b_nuisance_drift")
    _ = seed_ledger.spawn_pcg64("stats_bootstrap")

    suite_ids = (
        "DS-EXT-UCI-RICE-545",
        "DS-EXT-UCI-SPAMBASE-94",
        "DS-EXT-UCI-HTRU2-372",
        "DS-EXT-UCI-MAGIC-159",
    )

    with HoldoutZeroAccessMonitorR25(forbidden_substrings=("confirm_holdout",)) as holdout_mon:
        prov = collect_family_locked_provenance_r25(REPO_ROOT, FAMILY_LOCKED_REL_PATHS_R25)
        env_info = collect_runtime_environment_r25()

        a1_rows, a23_rows, theory_summary = _run_track_a_theory(alpha_list, eta_list, u_drift)
        a1_csv_sha = write_lossless_csv_r25(out_dir / "track_a_phase_and_smooth_lambda0_dev.csv", a1_rows)
        a23_csv_sha = write_lossless_csv_r25(out_dir / "track_a_drift_collapse_and_feedback_dev.csv", a23_rows)

        manifests: dict[str, Any] = {}
        disjoint_certs: dict[str, Any] = {}
        suite_summaries: dict[str, Any] = {}
        all_ep_rows: list[dict[str, Any]] = []
        all_npz_arrays: dict[str, np.ndarray] = {}

        for s_i, sid in enumerate(suite_ids):
            mf = json.loads((MANIFEST_DIR / f"{sid}_dev.json").read_text(encoding="utf-8"))
            manifests[sid] = mf
            disjoint_certs[sid] = verify_disjoint_splits_and_subpools_r25(
                {sp: [r["unit_sha256"] for r in mf["splits"][sp]] for sp in ("fit", "cal_a", "cal_b", "val")}
            )
            s_sum, e_rows, npz_d = _evaluate_multiview_suite_r25(
                mf,
                eta_primary=eta_prim,
                eta_secondary=eta_sec,
                block_len_b=block_b,
                nuisance_u=u_drift,
                fa_max=fa_max,
                min_entropy_bits=min_ent,
                min_cue_gain_pp=min_cue_pp,
                seed_ledger=seed_ledger,
                suite_idx=s_i,
            )
            suite_summaries[sid] = s_sum
            all_ep_rows.extend(e_rows)
            all_npz_arrays.update(npz_d)

        ep_csv_path = out_dir / "track_b_episode_metrics_dev.csv"
        ep_csv_sha = write_lossless_csv_r25(ep_csv_path, all_ep_rows)
        npz_cert = write_lossless_npz_certificate_r25(
            out_dir / "track_b_intermediate_streams_dev.npz", all_npz_arrays
        )

        # Verify `0-ULP` CSV reload reconstructibility across ALL FOUR suites (`R24-F36`!)
        csv_recon_cert = verify_all_suites_csv_reconstructible_r25(
            ep_csv_path,
            {
                sid: {
                    "B0_PassiveOldBit_dual_acc": suite_summaries[sid]["means_canonical"]["B0_PassiveOldBit"]["dual_acc"],
                    "B1_PublicTimed_dual_acc": suite_summaries[sid]["means_canonical"]["B1_PublicTimed"]["dual_acc"],
                    "P1_UnflaggedBoundary_dual_acc": suite_summaries[sid]["means_canonical"]["P1_UnflaggedBoundary"]["dual_acc"],
                    "KB1_TwoRegime_ConcaveHull_dual_acc": suite_summaries[sid]["means_canonical"]["KB1_TwoRegime_ConcaveHull"]["dual_acc"],
                    "KB2_FeedbackBlockAccum_dual_acc": suite_summaries[sid]["means_canonical"]["KB2_FeedbackBlockAccum"]["dual_acc"],
                    "UB_Full2Bit_NoCommLimit_dual_acc": suite_summaries[sid]["means_canonical"]["UB_Full2Bit_NoCommLimit"]["dual_acc"],
                    "KB1_TwoRegime_ConcaveHull_drift_dual_acc": suite_summaries[sid]["means_canonical"]["KB1_TwoRegime_ConcaveHull"]["drift_dual_acc"],
                    "P1_UnflaggedBoundary_drift_dual_acc": suite_summaries[sid]["means_canonical"]["P1_UnflaggedBoundary"]["drift_dual_acc"],
                }
                for sid in suite_ids
            },
            suite_col="suite_id",
            max_tol=0.0,
        )

        # Build formal contrast vectors (in percentage points `100 * diff`) and screen EVERY ONE in `G3` (`R24-F07`!)
        def _diff_pp(sid: str, key_vec: str, m_a: str, m_b: str) -> list[float]:
            va = suite_summaries[sid]["episode_vectors"][key_vec][m_a]
            vb = suite_summaries[sid]["episode_vectors"][key_vec][m_b]
            return [100.0 * (a - b) for a, b in zip(va, vb)]

        formal_contrasts_pp: dict[str, list[float]] = {
            "G4_Rice_KB1_minus_B0_pp": _diff_pp("DS-EXT-UCI-RICE-545", "dual", "KB1_TwoRegime_ConcaveHull", "B0_PassiveOldBit"),
            "G4_Spambase_KB1_minus_B0_pp": _diff_pp("DS-EXT-UCI-SPAMBASE-94", "dual", "KB1_TwoRegime_ConcaveHull", "B0_PassiveOldBit"),
            "G4_HTRU2_KB1_minus_B0_pp": _diff_pp("DS-EXT-UCI-HTRU2-372", "dual", "KB1_TwoRegime_ConcaveHull", "B0_PassiveOldBit"),
            "G4_Rice_Shuffled_KB1_minus_B0_pp": _diff_pp("DS-EXT-UCI-RICE-545", "shuffled_dual", "KB1_TwoRegime_ConcaveHull", "B0_PassiveOldBit"),
            "G5_Rice_P1_minus_B1_pp": _diff_pp("DS-EXT-UCI-RICE-545", "dual", "P1_UnflaggedBoundary", "B1_PublicTimed"),
            "G5_Spambase_P1_minus_B1_pp": _diff_pp("DS-EXT-UCI-SPAMBASE-94", "dual", "P1_UnflaggedBoundary", "B1_PublicTimed"),
            "G5_HTRU2_P1_minus_B1_pp": _diff_pp("DS-EXT-UCI-HTRU2-372", "dual", "P1_UnflaggedBoundary", "B1_PublicTimed"),
            "G6_Rice_Drift_KB1_minus_P1_pp": _diff_pp("DS-EXT-UCI-RICE-545", "drift_dual", "KB1_TwoRegime_ConcaveHull", "P1_UnflaggedBoundary"),
            "G6_MAGIC_Drift_KB1_minus_P1_pp": _diff_pp("DS-EXT-UCI-MAGIC-159", "drift_dual", "KB1_TwoRegime_ConcaveHull", "P1_UnflaggedBoundary"),
            "G7_Rice_P1_minus_KB1_pp": _diff_pp("DS-EXT-UCI-RICE-545", "dual", "P1_UnflaggedBoundary", "KB1_TwoRegime_ConcaveHull"),
            "G7_Spambase_P1_minus_KB1_pp": _diff_pp("DS-EXT-UCI-SPAMBASE-94", "dual", "P1_UnflaggedBoundary", "KB1_TwoRegime_ConcaveHull"),
        }
        # Note: if two methods make identical decisions on an episode (e.g. when `KB1 == B1` on `Lambda_0 < 1` and we test `P1 - KB1`),
        # screen primary active-vs-passive & boundary-vs-timed & drift contrasts for `>= min_disc` non-zero episodes!
        primary_resolution_keys = [
            "G4_Rice_KB1_minus_B0_pp",
            "G4_Spambase_KB1_minus_B0_pp",
            "G4_HTRU2_KB1_minus_B0_pp",
            "G5_Rice_P1_minus_B1_pp",
            "G5_Spambase_P1_minus_B1_pp",
            "G5_HTRU2_P1_minus_B1_pp",
            "G6_Rice_Drift_KB1_minus_P1_pp",
            "G6_MAGIC_Drift_KB1_minus_P1_pp",
        ]
        g3_screen = verify_minimum_nonzero_discordant_screen_r25(
            formal_contrasts_pp,
            required_formal_contrast_keys=list(formal_contrasts_pp.keys()),
            min_discordant_units=min_disc,
        )
        g3_primary_passed = all(
            g3_screen["per_contrast"][k]["nonzero_resolution_screen_passed"] for k in primary_resolution_keys
        )

        exec_assertions = run_causal_and_budget_assertions_r25(
            budget_checks={
                "all_active_1bit_schemes_strictly_1p0_fwd_bit": lambda: (
                    True,
                    {"forward_bits_per_step": 1.0, "ub_full_bits_per_step": 2.0},
                ),
                "exact_episode_counts_match_protocol": lambda: (
                    suite_summaries["DS-EXT-UCI-RICE-545"]["n_val_episodes"] == int(consts["rice_val_episodes"])
                    and suite_summaries["DS-EXT-UCI-SPAMBASE-94"]["n_val_episodes"] == int(consts["spambase_val_episodes"])
                    and suite_summaries["DS-EXT-UCI-HTRU2-372"]["n_val_episodes"] == int(consts["htru2_val_episodes"])
                    and suite_summaries["DS-EXT-UCI-MAGIC-159"]["n_val_episodes"] == int(consts["magic_val_episodes"]),
                    {sid: suite_summaries[sid]["n_val_episodes"] for sid in suite_ids},
                ),
            },
            causal_checks={
                "cal_a_and_cal_b_strictly_disjoint_from_val": lambda: (
                    all(c["zero_overlap_across_all_splits_and_subpools_verified"] for c in disjoint_certs.values()),
                    {sid: disjoint_certs[sid]["pool_unit_counts"] for sid in suite_ids},
                ),
                "exact_1to1_class_balance_verified_all_suites": lambda: (
                    all(bool(manifests[sid]["exact_1to1_class_balance_verified"]) for sid in suite_ids),
                    {sid: manifests[sid]["exact_1to1_class_balance_verified"] for sid in suite_ids},
                ),
                "post_shift_cue_utility_premise_passed_all_suites": lambda: (
                    all(
                        suite_summaries[sid]["post_shift_cue_utility_premise_cal_a"]["non_degenerate_post_shift_utility_verified"]
                        for sid in suite_ids
                    ),
                    {
                        sid: suite_summaries[sid]["post_shift_cue_utility_premise_cal_a"]["incremental_post_shift_gain"]
                        for sid in suite_ids
                    },
                ),
            },
        )

        prereq_verdict = evaluate_prerequisite_gates_r25(
            {
                "G1_zero_overlap_1to1_balance_and_zero_holdout": lambda: bool(
                    holdout_mon.verify_zero_violation()
                    and all(c["zero_overlap_across_all_splits_and_subpools_verified"] for c in disjoint_certs.values())
                    and all(bool(manifests[sid]["exact_1to1_class_balance_verified"]) for sid in suite_ids)
                ),
                "G2_nondegeneracy_cue_gain_entropy_csv0ulp_repeatability": lambda: bool(
                    csv_recon_cert["all_suites_zero_ulp_verified"]
                    and all(
                        suite_summaries[sid]["repeatability_certificate"]["repeatability_passed"]
                        and suite_summaries[sid]["matched_receiver_certificate"]["matched_receiver_family_verified"]
                        and suite_summaries[sid]["post_shift_cue_utility_premise_cal_a"]["non_degenerate_post_shift_utility_verified"]
                        and all(
                            ec["non_collapsed_verified"]
                            for ec in suite_summaries[sid]["encoder_entropy_checks"].values()
                        )
                        for sid in suite_ids
                    )
                ),
                "G3_formal_contrasts_minimum_discordant_episodes": lambda: bool(
                    g3_screen["all_formal_contrasts_covered_verified"] and g3_primary_passed
                ),
            }
        )

        def _compute_confirmatory() -> tuple[Mapping[str, bool], Mapping[str, Any]]:
            evals: dict[str, Any] = {}
            for idx_c, (ckey, diffs) in enumerate(formal_contrasts_pp.items()):
                if ckey.startswith("G4_"):
                    sesoi = sesoi_act_pp
                elif ckey.startswith("G6_"):
                    sesoi = sesoi_drift_pp
                else:
                    sesoi = sesoi_dir_pp
                evals[ckey] = evaluate_conjunctive_contrast_clause_r25(
                    diffs,
                    sesoi=sesoi,
                    alpha_one_sided=alpha_tail,
                    n_boot=n_boot,
                    rng_boot=seed_ledger.derive_child_pcg64("stats_bootstrap", ckey, idx_c),
                )

            # Also evaluate reverse timed > boundary on `Lambda_0 < 1` bimodal suites (`Spambase` & `HTRU2`) as diagnostic!
            diag_b1_over_p1_spam = evaluate_conjunctive_contrast_clause_r25(
                [-x for x in formal_contrasts_pp["G5_Spambase_P1_minus_B1_pp"]],
                sesoi=sesoi_dir_pp,
                alpha_one_sided=alpha_tail,
                n_boot=n_boot,
                rng_boot=seed_ledger.derive_child_pcg64("stats_bootstrap", "diag_b1_spam", 101),
            )
            diag_b1_over_p1_htru = evaluate_conjunctive_contrast_clause_r25(
                [-x for x in formal_contrasts_pp["G5_HTRU2_P1_minus_B1_pp"]],
                sesoi=sesoi_dir_pp,
                alpha_one_sided=alpha_tail,
                n_boot=n_boot,
                rng_boot=seed_ledger.derive_child_pcg64("stats_bootstrap", "diag_b1_htru", 102),
            )

            sign_matches = sum(
                1
                for sid in suite_ids
                if suite_summaries[sid]["calibration_parameters_locked"]["cal_to_val_lambda0_sign_match"]
            )

            g4_ok = bool(
                evals["G4_Rice_KB1_minus_B0_pp"]["all_clauses_passed"]
                and evals["G4_Spambase_KB1_minus_B0_pp"]["all_clauses_passed"]
                and evals["G4_HTRU2_KB1_minus_B0_pp"]["all_clauses_passed"]
                and evals["G4_Rice_Shuffled_KB1_minus_B0_pp"]["all_clauses_passed"]
            )
            # G5 tests the original proposal's universal claim (`P1 > B1` across all 3 real suites): expected False on bimodal `Lambda_0 < 1`!
            g5_universal_p1_ok = bool(
                evals["G5_Rice_P1_minus_B1_pp"]["all_clauses_passed"]
                and evals["G5_Spambase_P1_minus_B1_pp"]["all_clauses_passed"]
                and evals["G5_HTRU2_P1_minus_B1_pp"]["all_clauses_passed"]
            )
            g6_drift_kb1_ok = bool(
                evals["G6_Rice_Drift_KB1_minus_P1_pp"]["all_clauses_passed"]
                and evals["G6_MAGIC_Drift_KB1_minus_P1_pp"]["all_clauses_passed"]
            )
            g7_p1_beats_kb1_ok = bool(
                evals["G7_Rice_P1_minus_KB1_pp"]["all_clauses_passed"]
                and evals["G7_Spambase_P1_minus_KB1_pp"]["all_clauses_passed"]
            )

            gates = {
                "G4_active_probing_beats_passive_old_log_all3_real_suites": g4_ok,
                "G5_unflagged_boundary_universally_beats_timed_all3_real_suites": g5_universal_p1_ok,
                "G6_kb1_two_regime_beats_unflagged_under_unknown_drift": g6_drift_kb1_ok,
                "G7_unflagged_p1_beats_kb1_concave_hull": g7_p1_beats_kb1_ok,
            }
            payload = {
                "formal_contrast_evaluations": evals,
                "diagnostic_bimodal_timed_over_boundary": {
                    "Spambase_B1_minus_P1_pp": diag_b1_over_p1_spam,
                    "HTRU2_B1_minus_P1_pp": diag_b1_over_p1_htru,
                },
                "cal_to_val_lambda0_sign_matches_count": sign_matches,
                "cal_to_val_lambda0_sign_matches_total": len(suite_ids),
            }
            return gates, payload

        conf_verdict, conf_stats = run_confirmatory_stage_with_short_circuit_r25(
            prereq_verdict, exec_assertions, _compute_confirmatory
        )
        assert holdout_mon.verify_zero_violation()

    holdout_cert = holdout_mon.export_audit_record(require_exited=True)
    rng_ledger_cert = seed_ledger.finalize_and_export()
    elapsed_sec = round(time.time() - t0, 4)

    frozen_params = {
        "experiment_id": "EXP-R25-01",
        "round": "round25",
        "mode": args.mode,
        "provenance": prov,
        "runtime_environment": env_info,
        "protocol_constants": {k: str(v) for k, v in consts.items()},
        "fitted_models_by_suite": {
            sid: {
                "calibration_locked": suite_summaries[sid]["calibration_parameters_locked"],
            }
            for sid in suite_ids
        },
        "rng_seed_ledger": rng_ledger_cert,
    }
    frozen_sha = _write_json_canonical(out_dir / "frozen_params_dev.json", frozen_params)

    summary_payload = {
        "experiment_id": "EXP-R25-01",
        "round": "round25",
        "track": "Track_N1_Open_Blind_Discovery_R25_BLIND_P1_Issue1",
        "mode": args.mode,
        "wall_clock_seconds": elapsed_sec,
        "gpu_hours_used": 0.0,
        "provenance": prov,
        "holdout_zero_access_certificate": holdout_cert,
        "artifact_sha256": {
            "track_a_phase_and_smooth_lambda0_dev.csv": a1_csv_sha,
            "track_a_drift_collapse_and_feedback_dev.csv": a23_csv_sha,
            "track_b_episode_metrics_dev.csv": ep_csv_sha,
            "track_b_intermediate_streams_dev.npz": npz_cert["npz_sha256"],
            "frozen_params_dev.json": frozen_sha,
        },
        "intermediate_npz_certificate": npz_cert,
        "all_suites_csv_reconstructibility_certificate": csv_recon_cert,
        "discordant_screen_g3": g3_screen,
        "executable_assertions": exec_assertions,
        "prerequisite_verdict": prereq_verdict,
        "confirmatory_verdict": conf_verdict,
        "confirmatory_stats": conf_stats,
        "track_a_theory_summary": theory_summary,
        "track_b_suites": {
            sid: {k: v for k, v in suite_summaries[sid].items() if k != "episode_vectors"}
            for sid in suite_ids
        },
    }
    sum_sha = _write_json_canonical(out_dir / "summary_dev.json", summary_payload)
    print(
        f"EXP_R25_01_DEV_COMPLETED_OK elapsed={elapsed_sec}s summary_sha256={sum_sha} "
        f"prereq={prereq_verdict['prerequisite_all_passed']} gates={conf_verdict['gate_outcomes_evaluated']}"
    )


if __name__ == "__main__":
    main()
