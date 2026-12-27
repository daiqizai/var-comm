#!/usr/bin/env python3
"""EXP-R7-01 (Candidate #5): Unchanged-Reliable-Subchannel Double Semantic Reversal
and Observation-Noise Cliff under 262,144 Joint 3-Bit Codebooks.

Implements Section II of rounds/round7/protocols/R7_S4_PREREGISTERED_PROTOCOL.md and
Section 4.2 of rounds/round7/reviews/R7_adversarial_review.md with 100% zero deviation.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.r7_exact_stats import (
    enforce_r7_pre_holdout_gate,
    exact_weighted_signflip_test_r7,
    paired_bootstrap_r7,
    sha256_file,
)

Q1_RELIABLE = 0.025
P_WEAK_STATES = (0.10, 0.25, 0.40)
STATE_LABELS = ("p010", "p025", "p040")

# 6 source states s in {0..5} <-> (A, B) in {(0,0),(0,1),(1,0),(1,1),(2,0),(2,1)}
LOSS_MATRIX_6X6 = np.zeros((6, 6), dtype=np.float64)
for _s_true in range(6):
    _a_t, _b_t = divmod(_s_true, 2)
    for _s_hat in range(6):
        _a_h, _b_h = divmod(_s_hat, 2)
        LOSS_MATRIX_6X6[_s_true, _s_hat] = float(_a_h != _a_t) + 2.0 * float(_b_h != _b_t)

# Precompute all 8^6 = 262,144 deterministic 3-bit codebooks: shape (262144, 6) uint8
_GRID = np.indices((8, 8, 8, 8, 8, 8), dtype=np.uint8).reshape(6, -1).T.copy()  # (262144, 6)
ALL_CODEBOOKS_262144 = _GRID
BIT1_OF_ALL_262144 = ((ALL_CODEBOOKS_262144 >> 2) & 1).astype(np.uint8)  # (262144, 6)


def build_channel_matrix_3bit(q1: float, p: float) -> np.ndarray:
    """W[c, y] = Pr(Y = y | C = c) for c, y in {0..7}, MSB = q1, lower 2 bits = p."""
    w = np.zeros((8, 8), dtype=np.float64)
    probs = (q1, p, p)
    for c in range(8):
        for y in range(8):
            diff = c ^ y
            pr = 1.0
            for bit_pos, ep in zip((2, 1, 0), probs):
                flip = (diff >> bit_pos) & 1
                pr *= ep if flip else (1.0 - ep)
            w[c, y] = pr
    return w


def build_channel_matrix_1bit(q1: float) -> np.ndarray:
    return np.array([[1.0 - q1, q1], [q1, 1.0 - q1]], dtype=np.float64)


def canonical_bit1_tuple(h6: tuple[int, ...]) -> tuple[int, ...]:
    comp = tuple(1 - b for b in h6)
    return h6 if h6 <= comp else comp


def classify_bit1_semantics(h6: tuple[int, ...]) -> str:
    c = canonical_bit1_tuple(h6)
    if c == (0, 0, 0, 0, 0, 0):
        return "constant"
    if c == (0, 1, 0, 1, 0, 1):
        return "pure_B"
    if c[0] == c[1] and c[2] == c[3] and c[4] == c[5]:
        return "pure_A_bipartition"
    # Check if B=1 states {1, 3, 5} all map to same bit while B=0 states split A
    if c[1] == c[3] == c[5] and len({c[0], c[2], c[4]}) == 2:
        return "joint_merge_B1_split_A_when_B0"
    return f"joint_other_{''.join(map(str, c))}"


def evaluate_all_262144_on_joint_6x6(
    joint_et: np.ndarray,
    w_chan: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Given 6x6 joint distribution J[e, t] = Pr(E=e, T=t) and 8x8 channel W[c, y],
    compute exact Bayes risk across ALL 262,144 encoders and optimal decoding table d[f, y] in {0..5}.
    """
    # For each codeword c in 0..7 and evidence e in 0..5:
    # M[f, y, t] = sum_{e=0}^5 W[f(e), y] * J[e, t]
    # Precompute K[e, c, y, t] = J[e, t] * W[c, y] -> shape (6, 8, 8, 6)
    n_f = ALL_CODEBOOKS_262144.shape[0]
    m_fyt = np.zeros((n_f, 8, 6), dtype=np.float64)
    for e in range(6):
        # W[f[:, e], :] has shape (262144, 8); outer with J[e, :] (6,) -> (262144, 8, 6)
        w_fe = w_chan[ALL_CODEBOOKS_262144[:, e]]  # (262144, 8)
        m_fyt += w_fe[:, :, None] * joint_et[e][None, None, :]

    # Expected loss for choosing action d in 0..5 at received y:
    # E_loss[f, y, d] = sum_{t=0}^5 M[f, y, t] * LOSS_MATRIX_6X6[t, d]
    exp_loss_fyd = m_fyt @ LOSS_MATRIX_6X6  # (262144, 8, 6)

    # Deterministic tie-breaking: smallest action index d within 1e-15 of minimum!
    min_loss_fy = exp_loss_fyd.min(axis=2)  # (262144, 8)
    within_tol = exp_loss_fyd <= (min_loss_fy[:, :, None] + 1e-15)
    # argmax on boolean returns FIRST True index (smallest d in 0..5)!
    dec_fy = np.argmax(within_tol, axis=2).astype(np.uint8)  # (262144, 8)
    risks_f = min_loss_fy.sum(axis=1)  # (262144,)
    return risks_f, dec_fy


def evaluate_single_bit_64_on_joint_6x6(joint_et: np.ndarray, q1: float) -> tuple[np.ndarray, list[tuple[int, ...]]]:
    """Evaluate all 64 1-bit Boolean functions h: {0..5} -> {0, 1} over BSC(q1)."""
    h_grid = np.indices((2, 2, 2, 2, 2, 2), dtype=np.uint8).reshape(6, -1).T.copy()  # (64, 6)
    w1 = build_channel_matrix_1bit(q1)  # (2, 2)
    m_hyt = np.zeros((64, 2, 6), dtype=np.float64)
    for e in range(6):
        m_hyt += w1[h_grid[:, e]][:, :, None] * joint_et[e][None, None, :]
    exp_loss = m_hyt @ LOSS_MATRIX_6X6  # (64, 2, 6)
    risks_h = exp_loss.min(axis=2).sum(axis=1)  # (64,)
    min_r = float(risks_h.min())
    tied_top = [tuple(int(x) for x in h_grid[i]) for i in range(64) if risks_h[i] <= min_r + 1e-12]
    return risks_h, tied_top


def solve_full_suite_on_joint_6x6(joint_train: np.ndarray, *, tol: float = 1e-12) -> dict[str, Any]:
    """Solve all 7 protocol policies across p in {0.10, 0.25, 0.40} on a 6x6 training joint matrix."""
    w_mats = [build_channel_matrix_3bit(Q1_RELIABLE, p) for p in P_WEAK_STATES]
    risks_by_s: list[np.ndarray] = []
    decs_by_s: list[np.ndarray] = []
    for w in w_mats:
        rf, df = evaluate_all_262144_on_joint_6x6(joint_train, w)
        risks_by_s.append(rf)
        decs_by_s.append(df)

    risk_mat = np.stack(risks_by_s, axis=0)  # (3, 262144)
    mean_risk_fixed = risk_mat.mean(axis=0)  # (262144,)

    # 1. GlobalAdaptive_262144 per state (lexicographically first index = canonical tuple argmin!)
    adapt_idx: list[int] = []
    adapt_tied_counts: list[int] = []
    adapt_bit1_canon_sets: list[list[str]] = []
    adapt_bit1_sem_sets: list[list[str]] = []
    for s in range(3):
        r_min = float(risk_mat[s].min())
        tied_mask = risk_mat[s] <= r_min + tol
        idx_best = int(np.argmax(tied_mask))
        adapt_idx.append(idx_best)
        adapt_tied_counts.append(int(tied_mask.sum()))
        b1_tuples = sorted({canonical_bit1_tuple(tuple(int(x) for x in BIT1_OF_ALL_262144[i])) for i in np.where(tied_mask)[0]})
        adapt_bit1_canon_sets.append(["".join(map(str, t)) for t in b1_tuples])
        adapt_bit1_sem_sets.append(sorted({classify_bit1_semantics(t) for t in b1_tuples}))

    # 2. GlobalFixed_262144
    r_fix_min = float(mean_risk_fixed.min())
    fix_idx = int(np.argmax(mean_risk_fixed <= r_fix_min + tol))

    # 3. FreezeBit1_Adapt23: group 262,144 codebooks by bit-1 tuple (64 groups of 4,096)
    bit1_id = (
        (BIT1_OF_ALL_262144[:, 0].astype(np.int32) << 5)
        | (BIT1_OF_ALL_262144[:, 1].astype(np.int32) << 4)
        | (BIT1_OF_ALL_262144[:, 2].astype(np.int32) << 3)
        | (BIT1_OF_ALL_262144[:, 3].astype(np.int32) << 2)
        | (BIT1_OF_ALL_262144[:, 4].astype(np.int32) << 1)
        | BIT1_OF_ALL_262144[:, 5].astype(np.int32)
    )
    best_freeze1_mean = float("inf")
    freeze1_per_state_idx = [0, 0, 0]
    freeze1_h_id = 0
    for hid in range(64):
        mask_h = bit1_id == hid
        sub_idxs = np.where(mask_h)[0]
        state_picks = []
        state_vals = []
        for s in range(3):
            sub_r = risk_mat[s, sub_idxs]
            m_sub = float(sub_r.min())
            pick = int(sub_idxs[int(np.argmax(sub_r <= m_sub + tol))])
            state_picks.append(pick)
            state_vals.append(float(risk_mat[s, pick]))
        avg_v = sum(state_vals) / 3.0
        if avg_v < best_freeze1_mean - tol:
            best_freeze1_mean = avg_v
            freeze1_per_state_idx = state_picks
            freeze1_h_id = hid

    # 4. PriorityFirst_AllTiedTop1
    _, priority_h_list = evaluate_single_bit_64_on_joint_6x6(joint_train, Q1_RELIABLE)
    priority_h_ids = {
        (h[0] << 5) | (h[1] << 4) | (h[2] << 3) | (h[3] << 2) | (h[4] << 1) | h[5]
        for h in priority_h_list
    }
    prio_mask = np.isin(bit1_id, sorted(priority_h_ids))
    prio_sub = np.where(prio_mask)[0]
    prio_idx = [
        int(prio_sub[int(np.argmax(risk_mat[s, prio_sub] <= float(risk_mat[s, prio_sub].min()) + tol))])
        for s in range(3)
    ]

    # 5. ForceBFirst_Joint23: h = (0,1,0,1,0,1) -> id 21 or complement (1,0,1,0,1,0) -> id 42
    bfirst_sub = np.where((bit1_id == 21) | (bit1_id == 42))[0]
    bfirst_idx = [
        int(bfirst_sub[int(np.argmax(risk_mat[s, bfirst_sub] <= float(risk_mat[s, bfirst_sub].min()) + tol))])
        for s in range(3)
    ]

    # 6. ForceAFirst_Joint23: pure non-constant A functions (6 functions out of 64)
    afirst_ids = []
    for a0, a1, a2 in itertools.product((0, 1), repeat=3):
        if len({a0, a1, a2}) < 2:
            continue
        h = (a0, a0, a1, a1, a2, a2)
        afirst_ids.append((h[0] << 5) | (h[1] << 4) | (h[2] << 3) | (h[3] << 2) | (h[4] << 1) | h[5])
    afirst_sub = np.where(np.isin(bit1_id, afirst_ids))[0]
    afirst_idx = [
        int(afirst_sub[int(np.argmax(risk_mat[s, afirst_sub] <= float(risk_mat[s, afirst_sub].min()) + tol))])
        for s in range(3)
    ]

    # 7. ShuffledSenderState_BayesRx: sender uniformly picks tilde_s in {0,1,2} -> f_{tilde_s}^*;
    # receiver knows true state s and decodes via exact mixture W_mix[s][e, y] = (1/3) sum_{ts} W_s[f_ts(e), y]
    shuf_dec_by_s: list[list[int]] = []
    shuf_train_risks: list[float] = []
    for s in range(3):
        w_s = w_mats[s]
        w_mix_ey = np.zeros((6, 8), dtype=np.float64)
        for ts in range(3):
            f_ts = ALL_CODEBOOKS_262144[adapt_idx[ts]]
            w_mix_ey += w_s[f_ts] / 3.0
        # M[y, t] = sum_e w_mix_ey[e, y] * joint_train[e, t]
        m_yt = w_mix_ey.T @ joint_train  # (8, 6)
        el_yd = m_yt @ LOSS_MATRIX_6X6  # (8, 6)
        min_y = el_yd.min(axis=1)
        dec_y = [int(np.argmax(el_yd[y] <= min_y[y] + 1e-15)) for y in range(8)]
        shuf_dec_by_s.append(dec_y)
        shuf_train_risks.append(float(min_y.sum()))

    def pack_scheme(per_state_f_idx: list[int]) -> dict[str, Any]:
        codes = [[int(x) for x in ALL_CODEBOOKS_262144[per_state_f_idx[s]]] for s in range(3)]
        decs = [[int(x) for x in decs_by_s[s][per_state_f_idx[s]]] for s in range(3)]
        tr_r = [float(risk_mat[s, per_state_f_idx[s]]) for s in range(3)]
        return {
            "f_indices": per_state_f_idx,
            "codebooks_by_state": codes,
            "decoders_by_state": decs,
            "train_risk_by_state": tr_r,
            "train_mean_risk": float(sum(tr_r) / 3.0),
        }

    inter_all3 = set(adapt_bit1_canon_sets[0]) & set(adapt_bit1_canon_sets[1]) & set(adapt_bit1_canon_sets[2])

    return {
        "GlobalAdaptive_262144": pack_scheme(adapt_idx),
        "GlobalFixed_262144": pack_scheme([fix_idx, fix_idx, fix_idx]),
        "FreezeBit1_Adapt23": pack_scheme(freeze1_per_state_idx),
        "PriorityFirst_AllTiedTop1": pack_scheme(prio_idx),
        "ForceBFirst_Joint23": pack_scheme(bfirst_idx),
        "ForceAFirst_Joint23": pack_scheme(afirst_idx),
        "ShuffledSenderState_BayesRx": {
            "sender_codebooks_pool": [[int(x) for x in ALL_CODEBOOKS_262144[adapt_idx[ts]]] for ts in range(3)],
            "decoders_by_state": shuf_dec_by_s,
            "train_risk_by_state": shuf_train_risks,
            "train_mean_risk": float(sum(shuf_train_risks) / 3.0),
        },
        "diagnostics": {
            "priority_top1_tied_count": len(priority_h_list),
            "freeze1_best_h_id": int(freeze1_h_id),
            "adaptive_tied_optima_counts_by_state": adapt_tied_counts,
            "adaptive_bit1_canonical_sets_by_state": dict(zip(STATE_LABELS, adapt_bit1_canon_sets)),
            "adaptive_bit1_semantics_by_state": dict(zip(STATE_LABELS, adapt_bit1_sem_sets)),
            "bit1_three_state_common_intersection": sorted(inter_all3),
            "all_optima_force_bit1_change": len(inter_all3) == 0,
            "train_v_adapt": float(mean_risk_fixed[fix_idx] - sum(risk_mat[s, adapt_idx[s]] for s in range(3)) / 3.0),
            "train_v_freeze1": float(best_freeze1_mean - sum(risk_mat[s, adapt_idx[s]] for s in range(3)) / 3.0),
        },
    }


def precompute_cell_loss_table_6x6(scheme: dict[str, Any], *, is_shuffled: bool = False) -> dict[str, Any]:
    """Compute exact 6x6 expected loss table L_bar[e, t] (averaged over 3 states and 8 channel outputs),
    plus A-error table and B-miss (when true B=1) table.
    """
    w_mats = [build_channel_matrix_3bit(Q1_RELIABLE, p) for p in P_WEAK_STATES]
    total_et = np.zeros((6, 6), dtype=np.float64)
    a_err_et = np.zeros((6, 6), dtype=np.float64)
    b_err_et = np.zeros((6, 6), dtype=np.float64)
    per_state_et = []

    for s in range(3):
        w_s = w_mats[s]
        dec_y = scheme["decoders_by_state"][s]
        if not is_shuffled:
            code_e = scheme["codebooks_by_state"][s]
            w_ey = np.array([w_s[code_e[e]] for e in range(6)], dtype=np.float64)  # (6, 8)
        else:
            pool = scheme["sender_codebooks_pool"]
            w_ey = sum(np.array([w_s[pool[ts][e]] for e in range(6)], dtype=np.float64) for ts in range(3)) / 3.0

        loss_yd = np.array([LOSS_MATRIX_6X6[:, dec_y[y]] for y in range(8)], dtype=np.float64)  # (8, 6) -> [y, t]
        a_yd = np.array([[float((dec_y[y] // 2) != (t // 2)) for t in range(6)] for y in range(8)], dtype=np.float64)
        b_yd = np.array([[float((dec_y[y] % 2) != (t % 2)) for t in range(6)] for y in range(8)], dtype=np.float64)

        st_tot = w_ey @ loss_yd
        per_state_et.append(st_tot)
        total_et += st_tot / 3.0
        a_err_et += (w_ey @ a_yd) / 3.0
        b_err_et += (w_ey @ b_yd) / 3.0

    return {
        "mean_loss_et": total_et,
        "a_err_et": a_err_et,
        "b_err_et": b_err_et,
        "per_state_loss_et": per_state_et,
    }


def ratio_weighted_bootstrap(
    diffs: np.ndarray,
    weights: np.ndarray,
    *,
    seed: int,
    num_boot: int = 10000,
) -> dict[str, Any]:
    """Exact ratio-estimator weighted bootstrap sum(w_I * d_I) / sum(w_I) using NumPy PCG64."""
    d = np.asarray(diffs, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    n = int(d.shape[0])
    w_mean = float(np.sum(w * d) / np.sum(w))
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    boot_vals = np.empty(int(num_boot), dtype=np.float64)
    # Chunked resampling to keep peak RAM < 150 MB for n=8493, B=10000
    chunk = 500
    for start in range(0, int(num_boot), chunk):
        end = min(int(num_boot), start + chunk)
        idx = rng.integers(0, n, size=(end - start, n))
        num = (w[idx] * d[idx]).sum(axis=1)
        den = w[idx].sum(axis=1)
        boot_vals[start:end] = num / den

    ci95_lo, ci95_hi = np.quantile(boot_vals, [0.025, 0.975], method="linear")
    ci975_lo, ci975_hi = np.quantile(boot_vals, [0.0125, 0.9875], method="linear")
    return {
        "n_physical_sources": n,
        "num_boot": int(num_boot),
        "bootstrap_seed": int(seed),
        "weighted_mean": w_mean,
        "ci95_low": float(ci95_lo),
        "ci95_high": float(ci95_hi),
        "holm_m2_ci975_low": float(ci975_lo),
        "holm_m2_ci975_high": float(ci975_hi),
        "prob_boot_gt_0": float(np.mean(boot_vals > 0.0)),
    }


def verify_ideal_theoretical_model() -> dict[str, Any]:
    """Self-test against R7_adversarial_review.md Section 3.#5 exact fractions:
    V_adapt = 119/6000, V_freeze1 = 2509/144000.
    """
    p6 = np.array([7, 1, 7, 1, 7, 1], dtype=np.float64) / 24.0
    j_ideal = np.diag(p6)
    res = solve_full_suite_on_joint_6x6(j_ideal)
    v_ad = res["diagnostics"]["train_v_adapt"]
    v_fr = res["diagnostics"]["train_v_freeze1"]
    assert abs(v_ad - (119.0 / 6000.0)) < 1e-13, f"Ideal V_adapt mismatch: {v_ad}"
    assert abs(v_fr - (2509.0 / 144000.0)) < 1e-13, f"Ideal V_freeze1 mismatch: {v_fr}"
    return {
        "verified": True,
        "ideal_v_adapt": v_ad,
        "ideal_v_adapt_exact_119_over_6000": 119.0 / 6000.0,
        "ideal_v_freeze1": v_fr,
        "ideal_v_freeze1_exact_2509_over_144000": 2509.0 / 144000.0,
        "ideal_bit1_semantics_by_state": res["diagnostics"]["adaptive_bit1_semantics_by_state"],
    }


def run_obs_error_sweep(p6_vec: np.ndarray) -> list[dict[str, Any]]:
    """Sweep sender B-observation flip rate eps in {0.00, 0.01, 0.02, 0.05, 0.10}."""
    out = []
    for eps in (0.00, 0.01, 0.02, 0.05, 0.10):
        j_mat = np.zeros((6, 6), dtype=np.float64)
        for t in range(6):
            a_t, b_t = divmod(t, 2)
            e_same = 2 * a_t + b_t
            e_flip = 2 * a_t + (1 - b_t)
            j_mat[e_same, t] += (1.0 - eps) * p6_vec[t]
            j_mat[e_flip, t] += eps * p6_vec[t]
        sol = solve_full_suite_on_joint_6x6(j_mat)
        out.append(
            {
                "b_obs_flip_eps": eps,
                "v_adapt": sol["diagnostics"]["train_v_adapt"],
                "v_freeze1": sol["diagnostics"]["train_v_freeze1"],
                "bit1_semantics_by_state": sol["diagnostics"]["adaptive_bit1_semantics_by_state"],
                "all_optima_force_bit1_change": sol["diagnostics"]["all_optima_force_bit1_change"],
            }
        )
    return out


CATEGORICAL_COLS_ADULT = (
    "obs_workclass",
    "obs_marital_status",
    "obs_occupation",
    "obs_relationship",
    "obs_race",
    "obs_sex",
    "obs_native_country",
)
NUMERIC_COLS_ADULT = ("obs_age", "obs_hours_per_week")


def fit_track2_adult_posterior_model(train_recs: list[dict[str, Any]]) -> dict[str, Any]:
    """Fit pure JSON-serializable L2 multinomial logistic regression + temperature calibration on train_fit/train_cal."""
    n = len(train_recs)
    rng = np.random.Generator(np.random.PCG64(711001))
    perm = rng.permutation(n)
    n_fit = int(round(0.80 * n))
    fit_recs = [train_recs[i] for i in perm[:n_fit]]
    cal_recs = [train_recs[i] for i in perm[n_fit:]]

    vocab: dict[str, list[str]] = {}
    for col in CATEGORICAL_COLS_ADULT:
        vocab[col] = sorted({str(r[col]) for r in fit_recs})

    num_fit = np.array([[float(r[c]) for c in NUMERIC_COLS_ADULT] for r in fit_recs], dtype=np.float64)
    num_mean = num_fit.mean(axis=0)
    num_std = np.where(num_fit.std(axis=0) < 1e-8, 1.0, num_fit.std(axis=0))

    model_spec = {
        "vocab": vocab,
        "num_mean": num_mean.tolist(),
        "num_std": num_std.tolist(),
    }

    def featurize(recs: list[dict[str, Any]]) -> np.ndarray:
        parts = []
        num_arr = np.array([[float(r[c]) for c in NUMERIC_COLS_ADULT] for r in recs], dtype=np.float64)
        parts.append((num_arr - num_mean[None, :]) / num_std[None, :])
        for col in CATEGORICAL_COLS_ADULT:
            cats = vocab[col]
            cmap = {v: idx for idx, v in enumerate(cats)}
            oh = np.zeros((len(recs), len(cats)), dtype=np.float64)
            for i, r in enumerate(recs):
                j = cmap.get(str(r[col]), -1)
                if j >= 0:
                    oh[i, j] = 1.0
            parts.append(oh)
        return np.hstack(parts)

    x_fit = featurize(fit_recs)
    y_fit = np.array([2 * int(r["A_edu_tier3"]) + int(r["B_cap_event"]) for r in fit_recs], dtype=np.int64)
    w_fit = np.array([float(r["fnlwgt_sum"]) for r in fit_recs], dtype=np.float64)
    w_fit = w_fit / w_fit.mean()

    clf = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")
    clf.fit(x_fit, y_fit, sample_weight=w_fit)
    coef = clf.coef_.astype(np.float64)  # (6, D)
    intercept = clf.intercept_.astype(np.float64)  # (6,)

    x_cal = featurize(cal_recs)
    y_cal = np.array([2 * int(r["A_edu_tier3"]) + int(r["B_cap_event"]) for r in cal_recs], dtype=np.int64)
    w_cal = np.array([float(r["fnlwgt_sum"]) for r in cal_recs], dtype=np.float64)
    logits_cal = x_cal @ coef.T + intercept[None, :]

    def nll_temp(log_t: np.ndarray) -> float:
        temp = float(np.exp(log_t[0]))
        z = logits_cal / temp
        z = z - z.max(axis=1, keepdims=True)
        log_p = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        return -float(np.sum(w_cal * log_p[np.arange(len(y_cal)), y_cal]) / np.sum(w_cal))

    opt = minimize(nll_temp, x0=np.array([0.0]), method="BFGS")
    temperature = float(np.exp(opt.x[0]))
    model_spec["coef"] = coef.tolist()
    model_spec["intercept"] = intercept.tolist()
    model_spec["temperature"] = temperature

    # Compute calibrated posteriors on cal_recs to build 6-bin evidence partition & certified continuous decoders
    z_cal = logits_cal / temperature
    z_cal -= z_cal.max(axis=1, keepdims=True)
    pi_cal = np.exp(z_cal)
    pi_cal /= pi_cal.sum(axis=1, keepdims=True)

    # 6-bin discretization: assign each sample to its Bayes-optimal clean action argmin_d (pi @ LOSS)[d]
    clean_losses = pi_cal @ LOSS_MATRIX_6X6
    e_cal = np.argmin(clean_losses, axis=1)
    joint_6x6_cal = np.zeros((6, 6), dtype=np.float64)
    w_cal_sum = float(w_cal.sum())
    for i in range(len(cal_recs)):
        joint_6x6_cal[int(e_cal[i]), int(y_cal[i])] += float(w_cal[i]) / w_cal_sum

    discrete_sol = solve_full_suite_on_joint_6x6(joint_6x6_cal)

    # Exhaustive GPU certification over ALL 6^8 = 1,679,616 receiver decoding tables d: {0..7} -> {0..5}!
    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
    dec_tables = np.indices((6, 6, 6, 6, 6, 6, 6, 6), dtype=np.int64).reshape(8, -1).T.copy()  # (1679616, 8)
    loss_samples_d = pi_cal @ LOSS_MATRIX_6X6  # (N_cal, 6)
    w_norm = (w_cal / w_cal_sum).astype(np.float32)

    lt_t = torch.tensor(loss_samples_d, dtype=torch.float32, device=device)  # (N_cal, 6)
    wn_t = torch.tensor(w_norm, dtype=torch.float32, device=device)  # (N_cal,)
    best_cont_decs: list[list[int]] = []
    best_cont_cal_risks: list[float] = []

    for p in P_WEAK_STATES:
        w_p = torch.tensor(build_channel_matrix_3bit(Q1_RELIABLE, p), dtype=torch.float32, device=device)  # (8, 8)
        best_r = float("inf")
        best_d_idx = 0
        chunk_d = 16384
        for start in range(0, dec_tables.shape[0], chunk_d):
            end = min(dec_tables.shape[0], start + chunk_d)
            dt_chunk = torch.tensor(dec_tables[start:end], dtype=torch.long, device=device)  # (B, 8)
            # For each sample n, received y, table b: L_sample[n, dt_chunk[b, y]] -> better:
            # Effective codeword action weights Q[b, c, a] = sum_{y=0}^7 W_p[c, y] * 1[dt_chunk[b, y] == a] -> (B, 8, 6)!
            one_hot_bya = torch.nn.functional.one_hot(dt_chunk, num_classes=6).to(torch.float32)  # (B, 8, 6) [b, y, a]
            q_bca = torch.einsum("cy,bya->bca", w_p, one_hot_bya)  # (B, 8, 6)
            # Expected loss per (n, b, c) = sum_a lt_t[n, a] * q_bca[b, c, a]
            # Batch over B in sub-chunks of 2048 so (N_cal=5096) * 2048 * 8 * 4B ~ 330 MB VRAM!
            for sb in range(0, q_bca.shape[0], 2048):
                q_sub = q_bca[sb : sb + 2048]  # (Bs, 8, 6)
                el_nbc = torch.einsum("na,bca->nbc", lt_t, q_sub)  # (N_cal, Bs, 8)
                min_nb = el_nbc.min(dim=2).values  # (N_cal, Bs)
                r_b = torch.mv(min_nb.T, wn_t)  # (Bs,)
                m_val = float(r_b.min().item())
                if m_val < best_r - 1e-7:
                    best_r = m_val
                    best_d_idx = start + sb + int(torch.argmin(r_b).item())
        best_cont_decs.append([int(x) for x in dec_tables[best_d_idx]])
        best_cont_cal_risks.append(best_r)

    return {
        "model_spec": model_spec,
        "discrete_6bin_solution": discrete_sol,
        "continuous_certified_decoders_by_state": best_cont_decs,
        "continuous_certified_cal_risk_by_state": best_cont_cal_risks,
    }


def predict_track2_posteriors_from_spec(recs: list[dict[str, Any]], model_spec: dict[str, Any]) -> np.ndarray:
    vocab = model_spec["vocab"]
    num_mean = np.array(model_spec["num_mean"], dtype=np.float64)
    num_std = np.array(model_spec["num_std"], dtype=np.float64)
    coef = np.array(model_spec["coef"], dtype=np.float64)
    intercept = np.array(model_spec["intercept"], dtype=np.float64)
    temp = float(model_spec["temperature"])

    parts = []
    num_arr = np.array([[float(r[c]) for c in NUMERIC_COLS_ADULT] for r in recs], dtype=np.float64)
    parts.append((num_arr - num_mean[None, :]) / num_std[None, :])
    for col in CATEGORICAL_COLS_ADULT:
        cats = vocab[col]
        cmap = {v: idx for idx, v in enumerate(cats)}
        oh = np.zeros((len(recs), len(cats)), dtype=np.float64)
        for i, r in enumerate(recs):
            j = cmap.get(str(r[col]), -1)
            if j >= 0:
                oh[i, j] = 1.0
        parts.append(oh)
    x_mat = np.hstack(parts)
    z = (x_mat @ coef.T + intercept[None, :]) / temp
    z -= z.max(axis=1, keepdims=True)
    pi = np.exp(z)
    pi /= pi.sum(axis=1, keepdims=True)
    return pi


def evaluate_track1_records(
    recs: list[dict[str, Any]],
    suite: dict[str, Any],
    *,
    a_key: str,
    b_key: str,
    w_key: str | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    scheme_names = [
        "GlobalAdaptive_262144",
        "GlobalFixed_262144",
        "FreezeBit1_Adapt23",
        "PriorityFirst_AllTiedTop1",
        "ForceBFirst_Joint23",
        "ForceAFirst_Joint23",
        "ShuffledSenderState_BayesRx",
    ]
    tables = {
        name: precompute_cell_loss_table_6x6(suite[name], is_shuffled=(name == "ShuffledSenderState_BayesRx"))
        for name in scheme_names
    }

    rows: list[dict[str, Any]] = []
    weights = np.array([float(r[w_key]) if w_key else 1.0 for r in recs], dtype=np.float64)
    w_sum = float(weights.sum())

    for i, r in enumerate(recs):
        a = int(r[a_key])
        b = int(r[b_key])
        t = 2 * a + b
        row: dict[str, Any] = {
            "source_id": r["source_id"],
            "A_true": a,
            "B_true": b,
            "state6": t,
            "sample_weight": float(weights[i]),
        }
        for name in scheme_names:
            row[f"loss_{name}"] = float(tables[name]["mean_loss_et"][t, t])
        row["a_err_adapt"] = float(tables["GlobalAdaptive_262144"]["a_err_et"][t, t])
        row["b_err_adapt"] = float(tables["GlobalAdaptive_262144"]["b_err_et"][t, t])
        row["a_err_fixed"] = float(tables["GlobalFixed_262144"]["a_err_et"][t, t])
        row["b_err_fixed"] = float(tables["GlobalFixed_262144"]["b_err_et"][t, t])
        row["paired_gain_adapt_vs_fixed"] = row["loss_GlobalFixed_262144"] - row["loss_GlobalAdaptive_262144"]
        row["paired_gain_adapt_vs_freeze1"] = row["loss_FreezeBit1_Adapt23"] - row["loss_GlobalAdaptive_262144"]
        row["paired_gain_adapt_vs_priority"] = row["loss_PriorityFirst_AllTiedTop1"] - row["loss_GlobalAdaptive_262144"]
        rows.append(row)

    d_adapt = np.array([rw["paired_gain_adapt_vs_fixed"] for rw in rows], dtype=np.float64)
    d_freeze1 = np.array([rw["paired_gain_adapt_vs_freeze1"] for rw in rows], dtype=np.float64)
    d_prio = np.array([rw["paired_gain_adapt_vs_priority"] for rw in rows], dtype=np.float64)

    w_norm = weights / (w_sum / len(weights))
    metrics: dict[str, Any] = {
        "n_physical_sources": len(rows),
        "weighted_means_by_scheme": {
            name: float(np.sum(weights * np.array([rw[f"loss_{name}"] for rw in rows])) / w_sum)
            for name in scheme_names
        },
        "unweighted_means_by_scheme": {
            name: float(np.mean([rw[f"loss_{name}"] for rw in rows])) for name in scheme_names
        },
        "b1_conditional_miss_rate_adapt_weighted": float(
            np.sum(weights[[rw["B_true"] == 1 for rw in rows]] * np.array([rw["b_err_adapt"] for rw in rows if rw["B_true"] == 1]))
            / max(1e-12, np.sum(weights[[rw["B_true"] == 1 for rw in rows]]))
        ),
        "b1_conditional_miss_rate_fixed_weighted": float(
            np.sum(weights[[rw["B_true"] == 1 for rw in rows]] * np.array([rw["b_err_fixed"] for rw in rows if rw["B_true"] == 1]))
            / max(1e-12, np.sum(weights[[rw["B_true"] == 1 for rw in rows]]))
        ),
        "v_adapt_ratio_weighted_bootstrap": ratio_weighted_bootstrap(d_adapt, weights, seed=711003, num_boot=10000),
        "v_freeze1_ratio_weighted_bootstrap": ratio_weighted_bootstrap(d_freeze1, weights, seed=711003, num_boot=10000),
        "v_priority_ratio_weighted_bootstrap": ratio_weighted_bootstrap(d_prio, weights, seed=711003, num_boot=10000),
        "v_adapt_unweighted_bootstrap": paired_bootstrap_r7(d_adapt, seed=711003, num_boot=10000),
        "v_freeze1_unweighted_bootstrap": paired_bootstrap_r7(d_freeze1, seed=711003, num_boot=10000),
        "v_adapt_weighted_signflip": exact_weighted_signflip_test_r7(w_norm * d_adapt, delta=0.0, scale_factor=1000, cap=100),
        "v_freeze1_weighted_signflip": exact_weighted_signflip_test_r7(w_norm * d_freeze1, delta=0.0, scale_factor=1000, cap=100),
    }
    return rows, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EXP-R7-01 (Round 7 Candidate #5)")
    parser.add_argument("--mode", choices=("dev", "confirm_holdout"), required=True)
    parser.add_argument("--expected-git-commit", default=None)
    parser.add_argument("--expected-frozen-sha256", default=None)
    parser.add_argument("--expected-holdout-manifest-sha256", default=None)
    args = parser.parse_args()

    t_start = time.time()
    out_dir = REPO_ROOT / "rounds/round7/experiments/EXP-R7-01"
    out_dir.mkdir(parents=True, exist_ok=True)
    dev_summary_path = out_dir / "summary_dev.json"
    dev_csv_path = out_dir / "per_source_metrics_dev.csv"
    frozen_params_path = out_dir / "frozen_dev_params.json"
    lock_path = out_dir / "one_shot_holdout_consumed.lock"
    holdout_manifest_path = REPO_ROOT / "rounds/round7/manifests/uci_adult2_confirm_holdout.json"

    required_gates = [
        "s1_g1_natural_v_adapt_ge_0010",
        "s1_g2_natural_v_freeze1_ge_0008",
        "s1_g3_holm_ci_and_p_pass",
        "s1_g4_all_optima_bit1_change",
        "s2_g1_uncertain_v_adapt_ge_0005",
        "s2_g2_uncertain_v_freeze1_gt_0",
    ]
    watched = [
        "experiments/exp_r7_01_reliable_bit_semantic_reversal/run_exp_r7_01.py",
        "rounds/round7/experiments/EXP-R7-01/summary_dev.json",
        "rounds/round7/experiments/EXP-R7-01/per_source_metrics_dev.csv",
        "rounds/round7/experiments/EXP-R7-01/frozen_dev_params.json",
    ]

    gate_info = enforce_r7_pre_holdout_gate(
        repo_root=REPO_ROOT,
        split=args.mode,
        experiment_id="EXP-R7-01",
        dev_summary_path=dev_summary_path,
        required_gate_keys=required_gates,
        frozen_params_path=frozen_params_path,
        consumption_lock_path=lock_path,
        holdout_manifest_path=holdout_manifest_path,
        anchor_key_in_cert="uci_adult2_confirm_holdout",
        watched_rel_paths=watched,
        expected_git_commit=args.expected_git_commit,
        expected_frozen_sha256=args.expected_frozen_sha256,
        expected_holdout_manifest_sha256=args.expected_holdout_manifest_sha256,
    )

    if args.mode == "dev":
        ideal_check = verify_ideal_theoretical_model()
        adult_dev = json.loads((REPO_ROOT / "rounds/round7/manifests/uci_adult2_dev.json").read_text(encoding="utf-8"))
        tr_recs = adult_dev["train"]
        va_recs = adult_dev["val"]

        # Empirical train 6-state probabilities (weighted by Census fnlwgt AND unweighted)
        p6_w = np.zeros(6, dtype=np.float64)
        p6_u = np.zeros(6, dtype=np.float64)
        for r in tr_recs:
            idx = 2 * int(r["A_edu_tier3"]) + int(r["B_cap_event"])
            p6_w[idx] += float(r["fnlwgt_sum"])
            p6_u[idx] += 1.0
        p6_w /= p6_w.sum()
        p6_u /= p6_u.sum()

        suite_weighted = solve_full_suite_on_joint_6x6(np.diag(p6_w))
        suite_unweighted = solve_full_suite_on_joint_6x6(np.diag(p6_u))

        # Marginal-preserving decorrelated control P(A) x P(B) on train
        pa = np.array([p6_w[0] + p6_w[1], p6_w[2] + p6_w[3], p6_w[4] + p6_w[5]], dtype=np.float64)
        pb = np.array([p6_w[0] + p6_w[2] + p6_w[4], p6_w[1] + p6_w[3] + p6_w[5]], dtype=np.float64)
        p6_decorr = np.array([pa[a] * pb[b] for a in range(3) for b in range(2)], dtype=np.float64)
        suite_decorr = solve_full_suite_on_joint_6x6(np.diag(p6_decorr))

        # Observation-error sweep on natural weighted Census prior
        obs_sweep_natural = run_obs_error_sweep(p6_w)
        obs_sweep_ideal = run_obs_error_sweep(np.array([7, 1, 7, 1, 7, 1], dtype=np.float64) / 24.0)

        # Cross-domain physical sensor Track 1 check on UCI Dry Bean #602
        bean_dev = json.loads((REPO_ROOT / "rounds/round7/manifests/uci_drybean602_dev.json").read_text(encoding="utf-8"))
        p6_bean = np.zeros(6, dtype=np.float64)
        for r in bean_dev["train"]:
            p6_bean[2 * int(r["A_area_tertile3"]) + int(r["B_solidity_defect"])] += 1.0
        p6_bean /= p6_bean.sum()
        suite_bean = solve_full_suite_on_joint_6x6(np.diag(p6_bean))
        _, bean_val_metrics = evaluate_track1_records(
            bean_dev["val"], suite_bean, a_key="A_area_tertile3", b_key="B_solidity_defect", w_key=None
        )

        # Primary evaluation on UCI Adult #2 val (N=8,493)
        val_rows, val_metrics = evaluate_track1_records(
            va_recs, suite_weighted, a_key="A_edu_tier3", b_key="B_cap_event", w_key="fnlwgt_sum"
        )
        _, val_unweighted_scheme_metrics = evaluate_track1_records(
            va_recs, suite_unweighted, a_key="A_edu_tier3", b_key="B_cap_event", w_key=None
        )

        v_adapt_val = val_metrics["v_adapt_ratio_weighted_bootstrap"]["weighted_mean"]
        v_freeze1_val = val_metrics["v_freeze1_ratio_weighted_bootstrap"]["weighted_mean"]
        p1_raw = val_metrics["v_adapt_weighted_signflip"]["p_exact_one_sided"]
        p2_raw = val_metrics["v_freeze1_weighted_signflip"]["p_exact_one_sided"]
        # Holm-Bonferroni for m=2 co-primary hypotheses
        if p1_raw <= p2_raw:
            p1_holm = min(1.0, 2.0 * p1_raw)
            p2_holm = min(1.0, max(p1_holm, p2_raw))
        else:
            p2_holm = min(1.0, 2.0 * p2_raw)
            p1_holm = min(1.0, max(p2_holm, p1_raw))

        s1_g1 = bool(v_adapt_val >= 0.010)
        s1_g2 = bool(v_freeze1_val >= 0.008)
        s1_g3 = bool(
            val_metrics["v_adapt_ratio_weighted_bootstrap"]["holm_m2_ci975_low"] > 0.0
            and val_metrics["v_freeze1_ratio_weighted_bootstrap"]["holm_m2_ci975_low"] > 0.0
            and p1_holm < 0.025
            and p2_holm < 0.025
        )
        s1_g4 = bool(suite_weighted["diagnostics"]["all_optima_force_bit1_change"])
        stage1_all_pass = s1_g1 and s1_g2 and s1_g3 and s1_g4

        track2_result: dict[str, Any] = {"executed": False, "reason": "Stage 1 circuit breaker halted execution"}
        s2_g1 = False
        s2_g2 = False
        track2_frozen_bundle: dict[str, Any] | None = None

        if stage1_all_pass:
            t2_fit = fit_track2_adult_posterior_model(tr_recs)
            track2_frozen_bundle = t2_fit
            pi_val = predict_track2_posteriors_from_spec(va_recs, t2_fit["model_spec"])
            clean_l = pi_val @ LOSS_MATRIX_6X6
            e_val = np.argmin(clean_l, axis=1)
            t2_suite = t2_fit["discrete_6bin_solution"]
            t2_tables = {
                k: precompute_cell_loss_table_6x6(t2_suite[k], is_shuffled=(k == "ShuffledSenderState_BayesRx"))
                for k in ("GlobalAdaptive_262144", "GlobalFixed_262144", "FreezeBit1_Adapt23")
            }
            w_val = np.array([float(r["fnlwgt_sum"]) for r in va_recs], dtype=np.float64)
            d_t2_ad = np.empty(len(va_recs), dtype=np.float64)
            d_t2_fr = np.empty(len(va_recs), dtype=np.float64)
            for i, r in enumerate(va_recs):
                t_true = 2 * int(r["A_edu_tier3"]) + int(r["B_cap_event"])
                ev = int(e_val[i])
                l_ad = float(t2_tables["GlobalAdaptive_262144"]["mean_loss_et"][ev, t_true])
                l_fx = float(t2_tables["GlobalFixed_262144"]["mean_loss_et"][ev, t_true])
                l_fr = float(t2_tables["FreezeBit1_Adapt23"]["mean_loss_et"][ev, t_true])
                val_rows[i]["t2_evidence_bin"] = ev
                val_rows[i]["t2_loss_adapt"] = l_ad
                val_rows[i]["t2_loss_fixed"] = l_fx
                val_rows[i]["t2_loss_freeze1"] = l_fr
                d_t2_ad[i] = l_fx - l_ad
                d_t2_fr[i] = l_fr - l_ad

            b_t2_ad = ratio_weighted_bootstrap(d_t2_ad, w_val, seed=711003, num_boot=10000)
            b_t2_fr = ratio_weighted_bootstrap(d_t2_fr, w_val, seed=711003, num_boot=10000)
            sf_t2_ad = exact_weighted_signflip_test_r7(
                (w_val / w_val.mean()) * d_t2_ad, delta=0.0, scale_factor=1000, cap=100
            )
            s2_g1 = bool(
                b_t2_ad["weighted_mean"] >= 0.005
                and b_t2_ad["ci95_low"] > 0.0
                and sf_t2_ad["p_exact_one_sided"] < 0.025
            )
            s2_g2 = bool(b_t2_fr["weighted_mean"] > 0.0 and b_t2_fr["ci95_low"] > 0.0)
            track2_result = {
                "executed": True,
                "v_adapt_ratio_weighted_bootstrap": b_t2_ad,
                "v_freeze1_ratio_weighted_bootstrap": b_t2_fr,
                "v_adapt_weighted_signflip": sf_t2_ad,
                "discrete_6bin_train_diagnostics": t2_suite["diagnostics"],
                "continuous_1679616_certified_cal_risk_by_state": t2_fit["continuous_certified_cal_risk_by_state"],
                "continuous_1679616_certified_cal_mean_risk": float(
                    sum(t2_fit["continuous_certified_cal_risk_by_state"]) / 3.0
                ),
            }

        # Write per_source_metrics_dev.csv
        fieldnames = list(val_rows[0].keys())
        with dev_csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for rw in val_rows:
                out_rw = {
                    k: (f"{v:.12f}" if isinstance(v, float) else v)
                    for k, v in rw.items()
                }
                writer.writerow(out_rw)

        frozen_payload = {
            "experiment_id": "EXP-R7-01",
            "stage1_status": "stage1_passed" if stage1_all_pass else "stage1_halted",
            "stage2_executed": bool(stage1_all_pass),
            "train_prior_6_weighted": p6_w.tolist(),
            "train_prior_6_unweighted": p6_u.tolist(),
            "track1_frozen_suite_weighted": suite_weighted,
            "track2_frozen_bundle": track2_frozen_bundle,
        }
        frozen_params_path.write_text(json.dumps(frozen_payload, indent=2), encoding="utf-8")

        gates = {
            "s1_g1_natural_v_adapt_ge_0010": s1_g1,
            "s1_g2_natural_v_freeze1_ge_0008": s1_g2,
            "s1_g3_holm_ci_and_p_pass": s1_g3,
            "s1_g4_all_optima_bit1_change": s1_g4,
            "s2_g1_uncertain_v_adapt_ge_0005": s2_g1,
            "s2_g2_uncertain_v_freeze1_gt_0": s2_g2,
        }
        holdout_eligible = all(gates.values())

        summary = {
            "experiment_id": "EXP-R7-01",
            "anonymous_candidate_id": "#5",
            "split": "dev",
            "holdout_eligible": holdout_eligible,
            "stage1_all_pass": stage1_all_pass,
            "stage2_executed": bool(stage1_all_pass),
            "gates": gates,
            "holm_p_values": {
                "p_v_adapt_raw": p1_raw,
                "p_v_freeze1_raw": p2_raw,
                "p_v_adapt_holm_m2": p1_holm,
                "p_v_freeze1_holm_m2": p2_holm,
            },
            "ideal_theoretical_verification": ideal_check,
            "adult_census_natural_priors": {
                "train_6state_fnlwgt_weighted": p6_w.tolist(),
                "train_6state_unweighted": p6_u.tolist(),
                "train_marginal_B_rate_weighted": float(p6_w[1] + p6_w[3] + p6_w[5]),
                "train_marginal_B_rate_unweighted": float(p6_u[1] + p6_u[3] + p6_u[5]),
            },
            "track1_train_diagnostics_weighted": suite_weighted["diagnostics"],
            "track1_train_diagnostics_unweighted": suite_unweighted["diagnostics"],
            "track1_decorrelated_AB_control": suite_decorr["diagnostics"],
            "track1_val_primary_weighted": val_metrics,
            "track1_val_unweighted_control": val_unweighted_scheme_metrics,
            "observation_error_sweep_natural_adult": obs_sweep_natural,
            "observation_error_sweep_ideal_theory": obs_sweep_ideal,
            "cross_domain_physical_drybean_track1": {
                "train_6state_prior": p6_bean.tolist(),
                "train_diagnostics": suite_bean["diagnostics"],
                "val_metrics": bean_val_metrics,
            },
            "track2_uncertain_evidence": track2_result,
            "elapsed_seconds": round(time.time() - t_start, 3),
            "provenance": {
                "protocol_sha256": sha256_file(REPO_ROOT / "rounds/round7/protocols/R7_S4_PREREGISTERED_PROTOCOL.md"),
                "split_cert_sha256": sha256_file(REPO_ROOT / "rounds/round7/audits/R7_split_verification_report.json"),
                "prep_script_sha256": sha256_file(REPO_ROOT / "scripts/prepare_and_verify_r7_datasets.py"),
                "stats_module_sha256": sha256_file(REPO_ROOT / "experiments/r7_exact_stats.py"),
                "this_script_sha256": sha256_file(Path(__file__).resolve()),
                "adult_dev_manifest_sha256": sha256_file(REPO_ROOT / "rounds/round7/manifests/uci_adult2_dev.json"),
                "drybean_dev_manifest_sha256": sha256_file(REPO_ROOT / "rounds/round7/manifests/uci_drybean602_dev.json"),
                "frozen_params_sha256": sha256_file(frozen_params_path),
                "per_source_csv_sha256": sha256_file(dev_csv_path),
            },
        }
        dev_summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"[EXP-R7-01 dev DONE] V_adapt={v_adapt_val:.6f} | V_freeze1={v_freeze1_val:.6f} | "
            f"stage1_pass={stage1_all_pass} | stage2_exec={stage1_all_pass} | holdout_eligible={holdout_eligible}"
        )
        return

    # === 100% PURE FROZEN ONE-SHOT CONFIRM_HOLDOUT ===
    frozen = json.loads(frozen_params_path.read_text(encoding="utf-8"))
    ho_data = json.loads(holdout_manifest_path.read_text(encoding="utf-8"))
    ho_recs = ho_data["confirm_holdout"]

    ho_rows, ho_t1_metrics = evaluate_track1_records(
        ho_recs, frozen["track1_frozen_suite_weighted"], a_key="A_edu_tier3", b_key="B_cap_event", w_key="fnlwgt_sum"
    )
    t2_bundle = frozen["track2_frozen_bundle"]
    assert t2_bundle is not None
    pi_ho = predict_track2_posteriors_from_spec(ho_recs, t2_bundle["model_spec"])
    e_ho = np.argmin(pi_ho @ LOSS_MATRIX_6X6, axis=1)
    t2_suite = t2_bundle["discrete_6bin_solution"]
    t2_tables = {
        k: precompute_cell_loss_table_6x6(t2_suite[k], is_shuffled=(k == "ShuffledSenderState_BayesRx"))
        for k in ("GlobalAdaptive_262144", "GlobalFixed_262144", "FreezeBit1_Adapt23")
    }
    w_ho = np.array([float(r["fnlwgt_sum"]) for r in ho_recs], dtype=np.float64)
    d_t2_ad = np.empty(len(ho_recs), dtype=np.float64)
    d_t2_fr = np.empty(len(ho_recs), dtype=np.float64)
    for i, r in enumerate(ho_recs):
        t_true = 2 * int(r["A_edu_tier3"]) + int(r["B_cap_event"])
        ev = int(e_ho[i])
        l_ad = float(t2_tables["GlobalAdaptive_262144"]["mean_loss_et"][ev, t_true])
        l_fx = float(t2_tables["GlobalFixed_262144"]["mean_loss_et"][ev, t_true])
        l_fr = float(t2_tables["FreezeBit1_Adapt23"]["mean_loss_et"][ev, t_true])
        ho_rows[i]["t2_evidence_bin"] = ev
        ho_rows[i]["t2_loss_adapt"] = l_ad
        ho_rows[i]["t2_loss_fixed"] = l_fx
        ho_rows[i]["t2_loss_freeze1"] = l_fr
        d_t2_ad[i] = l_fx - l_ad
        d_t2_fr[i] = l_fr - l_ad

    ho_csv = out_dir / "per_source_metrics_confirm_holdout.csv"
    with ho_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(ho_rows[0].keys()))
        writer.writeheader()
        for rw in ho_rows:
            writer.writerow({k: (f"{v:.12f}" if isinstance(v, float) else v) for k, v in rw.items()})

    ho_summary = {
        "experiment_id": "EXP-R7-01",
        "split": "confirm_holdout",
        "gate_verification": gate_info,
        "track1_confirm_holdout": ho_t1_metrics,
        "track2_confirm_holdout": {
            "v_adapt_ratio_weighted_bootstrap": ratio_weighted_bootstrap(d_t2_ad, w_ho, seed=711003, num_boot=10000),
            "v_freeze1_ratio_weighted_bootstrap": ratio_weighted_bootstrap(d_t2_fr, w_ho, seed=711003, num_boot=10000),
            "v_adapt_weighted_signflip": exact_weighted_signflip_test_r7(
                (w_ho / w_ho.mean()) * d_t2_ad, delta=0.0, scale_factor=1000, cap=100
            ),
        },
        "confirm_holdout_csv_sha256": sha256_file(ho_csv),
    }
    (out_dir / "summary_confirm_holdout.json").write_text(json.dumps(ho_summary, indent=2), encoding="utf-8")
    print("[EXP-R7-01 confirm_holdout DONE]")


if __name__ == "__main__":
    main()
