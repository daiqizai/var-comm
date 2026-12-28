#!/usr/bin/env python3
"""Exact rational & analytical broadcast coordination core for Round 11 EXP-R11-02.

Implements all formulas, 10 mandatory baselines, Shuffled-CSI controls (both frozen-policy
shuffle and recalibrated-LUT shuffle), moderate-penalty interior check (`c_mis = 1.5`), and
two-slot falsification protocols (`TwoSlot_OR_Repeat`, `TwoSlot_2PC_ACK_Commit`) specified in
Stage 3 Blind Adversarial Review (§1.3 & §3.2).
"""
from __future__ import annotations

from fractions import Fraction
from typing import Any, Mapping, Sequence

import numpy as np


def exact_broadcast_regime_params(
    p_q: Fraction,
    rho_q: Fraction,
    b_gain_q: Fraction,
    c_fa_q: Fraction,
    c_mis_q: Fraction,
) -> dict[str, Any]:
    """Compute exact 1-slot, 2-slot-OR, and 2-slot-2PC broadcast parameters in `Fraction` arithmetic."""
    if not (Fraction(0, 1) < p_q < Fraction(1, 1)):
        raise ValueError(f"p_q must lie in (0, 1), got {p_q!r}")
    if not (Fraction(0, 1) <= rho_q <= Fraction(1, 1)):
        raise ValueError(f"rho_q must lie in [0, 1], got {rho_q!r}")
    if b_gain_q <= 0 or c_fa_q < 0 or c_mis_q < 0:
        raise ValueError("Invalid payoff parameters")

    q_miss = Fraction(1, 1) - p_q
    a_11 = p_q * p_q + rho_q * p_q * q_miss
    b_asym = Fraction(2, 1) * p_q * q_miss * (Fraction(1, 1) - rho_q)
    p_00 = q_miss * q_miss + rho_q * p_q * q_miss
    if a_11 + b_asym + p_00 != Fraction(1, 1):
        raise AssertionError("1-slot probability conservation failed")

    big_a = (b_gain_q + c_fa_q) * a_11
    tau_1 = (c_fa_q * a_11 + c_mis_q * b_asym) / big_a

    # Critical correlation rho_c(p): threshold where tau_1 == 1
    denom_rc = q_miss * (b_gain_q + Fraction(2, 1) * c_mis_q)
    rho_c = Fraction(1, 1) - (b_gain_q / denom_rc)

    # 2-slot OR repeated broadcast (act at common deadline iff received in slot 1 OR slot 2)
    a_or = Fraction(1, 1) - Fraction(2, 1) * (q_miss * q_miss) + (p_00 * p_00)
    b_or = Fraction(2, 1) * ((q_miss * q_miss) - (p_00 * p_00))
    p00_or = p_00 * p_00
    if a_or + b_or + p00_or != Fraction(1, 1):
        raise AssertionError("2-slot OR probability conservation failed")
    big_a_or = (b_gain_q + c_fa_q) * a_or
    tau_or = (c_fa_q * a_or + c_mis_q * b_or) / big_a_or

    # 2-slot Two-Phase Commit (PREPARE -> lossless 1+1 bit ACK -> COMMIT iff both got slot 1)
    a_2pc = a_11 * a_11
    b_2pc = a_11 * b_asym
    big_a_2pc = (b_gain_q + c_fa_q) * a_2pc
    tau_2pc = tau_1  # identical threshold since U_2PC = a_11 * U_1slot

    return {
        "p_float": float(p_q),
        "rho_float": float(rho_q),
        "rho_critical_float": float(rho_c),
        "a_11_q": a_11,
        "b_asym_q": b_asym,
        "p_00_q": p_00,
        "A_slope_q": big_a,
        "tau_1slot_q": tau_1,
        "a_11_float": float(a_11),
        "b_asym_float": float(b_asym),
        "p_00_float": float(p_00),
        "A_slope_float": float(big_a),
        "tau_1slot_float": float(tau_1),
        "u_1slot_y1_float": float(a_11 * b_gain_q - b_asym * c_mis_q),
        "u_1slot_y0_float": float(-a_11 * c_fa_q - b_asym * c_mis_q),
        "a_or_q": a_or,
        "b_or_q": b_or,
        "A_or_q": big_a_or,
        "tau_or_q": tau_or,
        "a_or_float": float(a_or),
        "b_or_float": float(b_or),
        "tau_or_float": float(tau_or),
        "u_or_y1_float": float(a_or * b_gain_q - b_or * c_mis_q),
        "u_or_y0_float": float(-a_or * c_fa_q - b_or * c_mis_q),
        "a_2pc_q": a_2pc,
        "b_2pc_q": b_2pc,
        "A_2pc_q": big_a_2pc,
        "tau_2pc_q": tau_2pc,
        "u_2pc_y1_float": float(a_2pc * b_gain_q - b_2pc * c_mis_q),
        "u_2pc_y0_float": float(-a_2pc * c_fa_q - b_2pc * c_mis_q),
    }


def fit_10bin_posterior_calibrator(
    scores_fit: np.ndarray,
    scores_cal: np.ndarray,
    y_cal: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Fit fixed 10-bin decile score edges on `fit` and empirical event posteriors on `cal` (§3.2.三)."""
    s_fit = np.asarray(scores_fit, dtype=np.float64)
    s_cal = np.asarray(scores_cal, dtype=np.float64)
    yc = np.asarray(y_cal, dtype=np.int64)
    if s_fit.ndim != 1 or s_cal.ndim != 1 or yc.ndim != 1 or s_cal.shape[0] != yc.shape[0]:
        raise ValueError("Invalid score/label dimensions in calibrator")
    if s_fit.shape[0] < n_bins or s_cal.shape[0] < n_bins:
        raise ValueError("Insufficient samples for n_bins")

    # Interior quantile edges from `fit` only (9 interior cutpoints -> 10 bins 0..9)
    qs = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    edges = np.quantile(s_fit, qs).astype(np.float64)
    # Ensure non-decreasing
    edges = np.maximum.accumulate(edges)

    bins_cal = np.searchsorted(edges, s_cal, side="right").astype(np.int64)
    global_rate = float(np.mean(yc))
    bin_counts = np.zeros(n_bins, dtype=np.int64)
    bin_pos = np.zeros(n_bins, dtype=np.int64)
    bin_r = np.zeros(n_bins, dtype=np.float64)
    for b in range(n_bins):
        mask = bins_cal == b
        cnt = int(np.sum(mask))
        pos = int(np.sum(yc[mask]))
        bin_counts[b] = cnt
        bin_pos[b] = pos
        # Exact empirical posterior on `cal` (fallback to global `cal` rate only if a bin has 0 samples)
        bin_r[b] = (float(pos) / float(cnt)) if cnt > 0 else global_rate

    return {
        "n_bins": int(n_bins),
        "edges_float": [float(v) for v in edges.tolist()],
        "cal_bin_counts": [int(v) for v in bin_counts.tolist()],
        "cal_bin_pos_counts": [int(v) for v in bin_pos.tolist()],
        "cal_bin_posteriors": [float(v) for v in bin_r.tolist()],
        "cal_global_event_rate": global_rate,
    }


def fit_all_bcast_policies_on_cal(
    cal_bins: np.ndarray,
    y_cal: np.ndarray,
    cal_bin_posteriors: Sequence[float],
    reg_L: Mapping[str, Any],
    reg_H: Mapping[str, Any],
    *,
    pi_L_q: Fraction = Fraction(1, 2),
    shuffle_seed: int = 110201,
) -> dict[str, Any]:
    """Freeze all 10 single-slot & two-slot decision tables on `cal` strictly prior to `val` evaluation."""
    cb = np.asarray(cal_bins, dtype=np.int64)
    yc = np.asarray(y_cal, dtype=np.int64)
    n_bins = len(cal_bin_posteriors)
    n_cal = int(yc.shape[0])
    pi_H_q = Fraction(1, 1) - pi_L_q
    pi_L = float(pi_L_q)
    pi_H = float(pi_H_q)

    uL_y1, uL_y0 = float(reg_L["u_1slot_y1_float"]), float(reg_L["u_1slot_y0_float"])
    uH_y1, uH_y0 = float(reg_H["u_1slot_y1_float"]), float(reg_H["u_1slot_y0_float"])
    uL_cal = np.where(yc == 1, uL_y1, uL_y0)
    uH_cal = np.where(yc == 1, uH_y1, uH_y0)
    u_mix_cal = pi_L * uL_cal + pi_H * uH_cal

    tau_L = float(reg_L["tau_1slot_float"])
    tau_H = float(reg_H["tau_1slot_float"])
    tau_mix_q = (pi_L_q * reg_L["A_slope_q"] * reg_L["tau_1slot_q"] + pi_H_q * reg_H["A_slope_q"] * reg_H["tau_1slot_q"]) / (
        pi_L_q * reg_L["A_slope_q"] + pi_H_q * reg_H["A_slope_q"]
    )
    tau_mix = float(tau_mix_q)

    # B3: Non-monotone calibrated posterior conditional LUT (strongest CSI-blind 1-slot baseline!)
    b3_lut = [0] * n_bins
    # M2: Full conditional (bin, rho) calibrated empirical LUT (theoretical ceiling check!)
    m2_lut_L = [0] * n_bins
    m2_lut_H = [0] * n_bins
    for b in range(n_bins):
        mask = cb == b
        if np.any(mask):
            b3_lut[b] = 1 if float(np.sum(u_mix_cal[mask])) > 0.0 else 0
            m2_lut_L[b] = 1 if float(np.sum(uL_cal[mask])) > 0.0 else 0
            m2_lut_H[b] = 1 if float(np.sum(uH_cal[mask])) > 0.0 else 0
        else:
            r_b = float(cal_bin_posteriors[b])
            b3_lut[b] = 1 if r_b > tau_mix else 0
            m2_lut_L[b] = 1 if r_b > tau_L else 0
            m2_lut_H[b] = 1 if r_b > tau_H else 0

    # B4: CSI-only trigger (no semantic posterior r_i)
    b4_act_L = 1 if float(np.sum(uL_cal)) > 0.0 else 0
    b4_act_H = 1 if float(np.sum(uH_cal)) > 0.0 else 0

    # B5: CSI-gated + single calibrated threshold across bin levels
    gate_L = 1 if tau_L <= 1.0 else 0
    gate_H = 1 if tau_H <= 1.0 else 0
    best_b5_val = -1e30
    best_b5_bmin = n_bins
    for b_min in range(n_bins + 1):
        act_vec = (cb >= b_min).astype(np.float64)
        val = float(np.mean(act_vec * (pi_L * gate_L * uL_cal + pi_H * gate_H * uH_cal)))
        if val > best_b5_val + 1e-15:
            best_b5_val = val
            best_b5_bmin = b_min

    # B7: Shuffled-CSI + Recalibrated LUT on `cal` (§3.2.七 second control!)
    # Draw independent pseudo-regime label tilde_k in {0 (L), 1 (H)} while actual channel remains (pi_L, pi_H) independent!
    rng_shuf = np.random.Generator(np.random.PCG64(int(shuffle_seed)))
    pseudo_k_cal = (rng_shuf.random(n_cal) >= pi_L).astype(np.int64)
    b7_lut_pseudo0 = [0] * n_bins
    b7_lut_pseudo1 = [0] * n_bins
    for b in range(n_bins):
        m0 = (cb == b) & (pseudo_k_cal == 0)
        m1 = (cb == b) & (pseudo_k_cal == 1)
        b7_lut_pseudo0[b] = (1 if float(np.sum(u_mix_cal[m0])) > 0.0 else 0) if np.any(m0) else b3_lut[b]
        b7_lut_pseudo1[b] = (1 if float(np.sum(u_mix_cal[m1])) > 0.0 else 0) if np.any(m1) else b3_lut[b]

    # Two-slot analytical thresholds & calibrated blind OR-LUT:
    tau_or_L = float(reg_L["tau_or_float"])
    tau_or_H = float(reg_H["tau_or_float"])
    tau_or_mix_q = (pi_L_q * reg_L["A_or_q"] * reg_L["tau_or_q"] + pi_H_q * reg_H["A_or_q"] * reg_H["tau_or_q"]) / (
        pi_L_q * reg_L["A_or_q"] + pi_H_q * reg_H["A_or_q"]
    )
    uL_or_cal = np.where(yc == 1, float(reg_L["u_or_y1_float"]), float(reg_L["u_or_y0_float"]))
    uH_or_cal = np.where(yc == 1, float(reg_H["u_or_y1_float"]), float(reg_H["u_or_y0_float"]))
    u_or_mix_cal = pi_L * uL_or_cal + pi_H * uH_or_cal
    or_blind_lut = [0] * n_bins
    for b in range(n_bins):
        mask = cb == b
        if np.any(mask):
            or_blind_lut[b] = 1 if float(np.sum(u_or_mix_cal[mask])) > 0.0 else 0
        else:
            or_blind_lut[b] = 1 if float(cal_bin_posteriors[b]) > float(tau_or_mix_q) else 0

    return {
        "tau_L_float": tau_L,
        "tau_H_float": tau_H,
        "tau_mix_float": tau_mix,
        "b3_blind_posterior_lut": b3_lut,
        "b4_csi_only_actions": [b4_act_L, b4_act_H],
        "b5_csi_gate_flags": [gate_L, gate_H],
        "b5_min_bin_threshold": int(best_b5_bmin),
        "b7_shuffled_recal_lut_pseudo0": b7_lut_pseudo0,
        "b7_shuffled_recal_lut_pseudo1": b7_lut_pseudo1,
        "m2_full_cal_lut_L": m2_lut_L,
        "m2_full_cal_lut_H": m2_lut_H,
        "tau_or_L_float": tau_or_L,
        "tau_or_H_float": tau_or_H,
        "tau_or_mix_float": float(tau_or_mix_q),
        "two_slot_or_blind_lut": or_blind_lut,
    }


def evaluate_bcast_policies_exact(
    eval_bins: np.ndarray,
    y_eval: np.ndarray,
    cal_bin_posteriors: Sequence[float],
    frozen_policies: Mapping[str, Any],
    reg_L: Mapping[str, Any],
    reg_H: Mapping[str, Any],
    *,
    pi_L: float = 0.5,
    eval_shuffle_seed: int = 110202,
) -> dict[str, Any]:
    """Evaluate exact analytically-integrated realized utilities per sample across all 10 policies."""
    eb = np.asarray(eval_bins, dtype=np.int64)
    ye = np.asarray(y_eval, dtype=np.int64)
    n_eval = int(ye.shape[0])
    pi_H = 1.0 - float(pi_L)

    r_i = np.array([float(cal_bin_posteriors[int(b)]) for b in eb], dtype=np.float64)
    uL_true = np.where(ye == 1, float(reg_L["u_1slot_y1_float"]), float(reg_L["u_1slot_y0_float"]))
    uH_true = np.where(ye == 1, float(reg_H["u_1slot_y1_float"]), float(reg_H["u_1slot_y0_float"]))

    tau_L = float(frozen_policies["tau_L_float"])
    tau_H = float(frozen_policies["tau_H_float"])
    tau_mix = float(frozen_policies["tau_mix_float"])

    # Actions (a_L, a_H) for each 1-slot policy:
    # M1: Adaptive Joint Analytical threshold on calibrated posterior r_i
    m1_L = (r_i > tau_L).astype(np.float64)
    m1_H = (r_i > tau_H).astype(np.float64)

    # M2: Full conditional (bin, rho) calibrated LUT
    lut_m2_L = np.asarray(frozen_policies["m2_full_cal_lut_L"], dtype=np.float64)
    lut_m2_H = np.asarray(frozen_policies["m2_full_cal_lut_H"], dtype=np.float64)
    m2_L = lut_m2_L[eb]
    m2_H = lut_m2_H[eb]

    # B0: Always Silent
    b0_L = np.zeros(n_eval, dtype=np.float64)
    b0_H = np.zeros(n_eval, dtype=np.float64)

    # B1: Always Broadcast
    b1_L = np.ones(n_eval, dtype=np.float64)
    b1_H = np.ones(n_eval, dtype=np.float64)

    # B2: Analytical Mixed-Channel Static Threshold tau_0*
    b2_act = (r_i > tau_mix).astype(np.float64)

    # B3: Deadliest CSI-blind Calibrated Posterior Conditional LUT
    lut_b3 = np.asarray(frozen_policies["b3_blind_posterior_lut"], dtype=np.float64)
    b3_act = lut_b3[eb]

    # B4: CSI-only trigger (no semantic posterior)
    b4_L = np.full(n_eval, float(frozen_policies["b4_csi_only_actions"][0]), dtype=np.float64)
    b4_H = np.full(n_eval, float(frozen_policies["b4_csi_only_actions"][1]), dtype=np.float64)

    # B5: CSI-gated + single calibrated bin threshold
    b5_base = (eb >= int(frozen_policies["b5_min_bin_threshold"])).astype(np.float64)
    b5_L = b5_base * float(frozen_policies["b5_csi_gate_flags"][0])
    b5_H = b5_base * float(frozen_policies["b5_csi_gate_flags"][1])

    # B6: Shuffled-CSI applied to frozen M1 policy (exact analytic expectation over independent pseudo-CSI draw
    # AND explicit deterministic seed realization for sample-level audit!)
    rng_eval = np.random.Generator(np.random.PCG64(int(eval_shuffle_seed)))
    pseudo_L_for_trueL = rng_eval.random(n_eval) < pi_L
    pseudo_L_for_trueH = rng_eval.random(n_eval) < pi_L
    b6_L_realized = np.where(pseudo_L_for_trueL, m1_L, m1_H)
    b6_H_realized = np.where(pseudo_L_for_trueH, m1_L, m1_H)
    b6_mix_analytic_act = pi_L * m1_L + pi_H * m1_H

    # B7: Shuffled-CSI + Recalibrated LUT on `cal`
    lut_b7_0 = np.asarray(frozen_policies["b7_shuffled_recal_lut_pseudo0"], dtype=np.float64)
    lut_b7_1 = np.asarray(frozen_policies["b7_shuffled_recal_lut_pseudo1"], dtype=np.float64)
    b7_L_realized = np.where(pseudo_L_for_trueL, lut_b7_0[eb], lut_b7_1[eb])
    b7_H_realized = np.where(pseudo_L_for_trueH, lut_b7_0[eb], lut_b7_1[eb])

    def util_vec(aL: np.ndarray, aH: np.ndarray) -> np.ndarray:
        return pi_L * aL * uL_true + pi_H * aH * uH_true

    v_m1 = util_vec(m1_L, m1_H)
    v_m2 = util_vec(m2_L, m2_H)
    v_b0 = util_vec(b0_L, b0_H)
    v_b1 = util_vec(b1_L, b1_H)
    v_b2 = util_vec(b2_act, b2_act)
    v_b3 = util_vec(b3_act, b3_act)
    v_b4 = util_vec(b4_L, b4_H)
    v_b5 = util_vec(b5_L, b5_H)
    v_b6_realized = util_vec(b6_L_realized, b6_H_realized)
    v_b6_analytic = util_vec(b6_mix_analytic_act, b6_mix_analytic_act)
    v_b7_realized = util_vec(b7_L_realized, b7_H_realized)

    # Model-predicted analytic Jensen gap g(r_i) (§3.2.六 calibration audit):
    a_slope_L = float(reg_L["A_slope_float"])
    a_slope_H = float(reg_H["A_slope_float"])
    u_pred_L = a_slope_L * (r_i - tau_L)
    u_pred_H = a_slope_H * (r_i - tau_H)
    u_pred_mix = pi_L * u_pred_L + pi_H * u_pred_H
    g_model_vec = (pi_L * np.maximum(0.0, u_pred_L) + pi_H * np.maximum(0.0, u_pred_H)) - np.maximum(0.0, u_pred_mix)

    # Two-slot protocols (2-slot OR Repeated Broadcast & 2-slot 2PC ACK+COMMIT):
    uL_or = np.where(ye == 1, float(reg_L["u_or_y1_float"]), float(reg_L["u_or_y0_float"]))
    uH_or = np.where(ye == 1, float(reg_H["u_or_y1_float"]), float(reg_H["u_or_y0_float"]))
    or_csi_L = (r_i > float(frozen_policies["tau_or_L_float"])).astype(np.float64)
    or_csi_H = (r_i > float(frozen_policies["tau_or_H_float"])).astype(np.float64)
    or_blind_act = np.asarray(frozen_policies["two_slot_or_blind_lut"], dtype=np.float64)[eb]
    v_2slot_or_csi = pi_L * or_csi_L * uL_or + pi_H * or_csi_H * uH_or
    v_2slot_or_blind = or_blind_act * (pi_L * uL_or + pi_H * uH_or)

    uL_2pc = np.where(ye == 1, float(reg_L["u_2pc_y1_float"]), float(reg_L["u_2pc_y0_float"]))
    uH_2pc = np.where(ye == 1, float(reg_H["u_2pc_y1_float"]), float(reg_H["u_2pc_y0_float"]))
    v_2slot_2pc_csi = pi_L * m1_L * uL_2pc + pi_H * m1_H * uH_2pc

    return {
        "r_posterior_vec": r_i,
        "v_M1_adaptive_analytical": v_m1,
        "v_M2_adaptive_full_lut": v_m2,
        "v_B0_silent": v_b0,
        "v_B1_always_bcast": v_b1,
        "v_B2_mixed_threshold": v_b2,
        "v_B3_blind_posterior_lut": v_b3,
        "v_B4_csi_only": v_b4,
        "v_B5_csi_gate_single_thresh": v_b5,
        "v_B6_shuffled_frozen_realized": v_b6_realized,
        "v_B6_shuffled_frozen_analytic": v_b6_analytic,
        "v_B7_shuffled_recal_lut": v_b7_realized,
        "delta_M1_minus_B3_vec": v_m1 - v_b3,
        "delta_M1_minus_B2_vec": v_m1 - v_b2,
        "delta_M1_minus_B7_vec": v_m1 - v_b7_realized,
        "g_model_jensen_vec": g_model_vec,
        "v_2slot_OR_csi": v_2slot_or_csi,
        "v_2slot_OR_blind": v_2slot_or_blind,
        "delta_2slot_OR_csi_minus_blind_vec": v_2slot_or_csi - v_2slot_or_blind,
        "v_2slot_2PC_csi": v_2slot_2pc_csi,
        "prop_r_ge_0p65": float(np.mean(r_i >= 0.65)),
    }


def _self_test_bcast_exact_core() -> None:
    """Verify exact reproduction of every rational number & integral in Stage 3 Blind Review §1.3."""
    p = Fraction(4, 5)
    b = Fraction(1, 1)
    cfa = Fraction(1, 2)
    cmis = Fraction(5, 2)
    rL = exact_broadcast_regime_params(p, Fraction(0, 1), b, cfa, cmis)
    rH = exact_broadcast_regime_params(p, Fraction(3, 4), b, cfa, cmis)

    assert rL["a_11_q"] == Fraction(16, 25) and rL["b_asym_q"] == Fraction(8, 25)
    assert rL["tau_1slot_q"] == Fraction(7, 6)
    assert rL["rho_critical_float"] == float(Fraction(1, 6))
    assert rH["a_11_q"] == Fraction(19, 25) and rH["b_asym_q"] == Fraction(2, 25)
    assert rH["tau_1slot_q"] == Fraction(29, 57)

    # 2-slot OR check (§1.3.(2).D):
    assert rL["a_or_q"] == Fraction(576, 625) and rL["b_or_q"] == Fraction(48, 625)
    assert rL["tau_or_q"] == Fraction(17, 36)
    assert rH["a_or_q"] == Fraction(591, 625) and rH["b_or_q"] == Fraction(18, 625)
    assert rH["tau_or_q"] == Fraction(227, 591)

    # Uniform r ~ U[0, 1] exact integral check (§1.3.E: Delta V = 0.049724..., two-slot ~ 0.00136)
    r_grid = np.linspace(0.00005, 0.99995, 10000)
    g1 = 0.5 * np.maximum(0.0, 0.96 * r_grid - 1.12) + 0.5 * np.maximum(0.0, 1.14 * r_grid - 0.58) - np.maximum(
        0.0, 1.05 * r_grid - 0.85
    )
    assert abs(float(np.mean(g1)) - 0.04972431077694235) < 1e-6
    print("R11_BCAST_EXACT_CORE_SELF_TEST_OK")


if __name__ == "__main__":
    _self_test_bcast_exact_core()
