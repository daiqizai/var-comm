#!/usr/bin/env python3
"""
EXP-R3-02: Non-Refinability of Optimal Coarse Semantic Partitions under Receiver Private Weak View
on Official UCI Multiple Features #72 (dev = 995 deduplicated single handwritten digits across 6 views;
confirm_holdout = 999 digits strictly sealed).

Strictly enforces rounds/round3/experiments/R3_S4_PREREGISTERED_PROTOCOL.md & Blind Reviewer Section 5:
  - P0 physical holdout isolation: --split dev NEVER opens uci_mfeat72_confirm_holdout.json!
  - P1 complete real-time SHA-256 provenance: records SHA-256 of script, common_stats.py, manifest, frozen_dev_params.json, and CSV!
  - 1 row = 1 natural physical handwritten digit (zero multi-source stitching; all 10 classes 0..9 locked).
  - Exact global search over ALL 4^10 = 1,048,576 two-packet progressive hard-class codebooks + Continuous 10-dim posterior
    4-choice progressive quantizer + Two mandatory causal ablations (No Weak View & Shared Weak View) + fac robustness check!
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

WT_ROOT = Path(__file__).resolve().parents[2]
if str(WT_ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(WT_ROOT / "experiments"))

import common_stats  # noqa: E402
from common_stats import load_locked_manifest, paired_bootstrap_ci  # noqa: E402

P_LOW = 0.10
P_HIGH = 0.90
P_BAR = 0.50


def file_sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def json_dumps(obj: object, **kwargs) -> str:
    def _conv(o: object):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(f"Unserializable {type(o)}")
    return json.dumps(obj, default=_conv, **kwargs)


def fit_calibrated_multinomial(X_tr: np.ndarray, y_tr: np.ndarray, l2: float = 6.0) -> dict:
    """Fit L2-regularized 10-class multinomial logistic + inner-slice temperature scaling STRICTLY inside X_tr, y_tr."""
    rng = np.random.default_rng(202612282)
    perm = rng.permutation(len(X_tr))
    n_fit = max(60, int(0.80 * len(X_tr)))
    f_idx, c_idx = perm[:n_fit], perm[n_fit:]

    Xf, yf = X_tr[f_idx], y_tr[f_idx]
    Xc, yc = X_tr[c_idx], y_tr[c_idx]
    mu = Xf.mean(axis=0)
    sd = np.maximum(Xf.std(axis=0), 1e-5)
    Xfn = (Xf - mu) / sd
    d = Xfn.shape[1]
    K = 10
    Y_oh = np.eye(K, dtype=np.float64)[yf]

    def obj(wb_flat: np.ndarray) -> tuple[float, np.ndarray]:
        W = wb_flat[: d * K].reshape(d, K)
        b = wb_flat[d * K :]
        probs = softmax(Xfn @ W + b[None, :], axis=1)
        nll = -np.sum(Y_oh * np.log(np.maximum(probs, 1e-12))) / len(yf)
        reg = 0.5 * l2 * np.sum(W ** 2) / len(yf)
        diff = (probs - Y_oh) / len(yf)
        gW = Xfn.T @ diff + (l2 / len(yf)) * W
        gb = diff.sum(axis=0)
        return float(nll + reg), np.concatenate([gW.ravel(), gb])

    res = minimize(obj, np.zeros(d * K + K), jac=True, method="L-BFGS-B", options={"maxiter": 250})
    W_hat = res.x[: d * K].reshape(d, K)
    b_hat = res.x[d * K :]

    temp = 1.0
    if len(Xc) >= 20:
        raw_c = ((Xc - mu) / sd) @ W_hat + b_hat[None, :]
        Yc_oh = np.eye(K, dtype=np.float64)[yc]
        def cal_nll(t_arr: np.ndarray) -> float:
            tv = max(float(t_arr[0]), 0.05)
            pc = softmax(raw_c * tv, axis=1)
            return float(-np.sum(Yc_oh * np.log(np.maximum(pc, 1e-12))) / len(yc))
        rc = minimize(cal_nll, np.array([1.0]), method="Nelder-Mead")
        if rc.success and rc.x[0] > 0.05:
            temp = float(rc.x[0])

    return {"mu": mu.tolist(), "sd": sd.tolist(), "W": W_hat.tolist(), "b": b_hat.tolist(), "temp": temp}


def predict_10class_posterior(X: np.ndarray, clf: dict) -> np.ndarray:
    mu = np.asarray(clf["mu"], dtype=np.float64)
    sd = np.asarray(clf["sd"], dtype=np.float64)
    W = np.asarray(clf["W"], dtype=np.float64)
    b = np.asarray(clf["b"], dtype=np.float64)
    return np.clip(softmax((((X - mu) / sd) @ W + b[None, :]) * float(clf["temp"]), axis=1), 1e-6, 1.0)


# ==============================================================================
# Exact 4^10 = 1,048,576 Hard-Class Progressive Search & Continuous 4-Choice VQ
# ==============================================================================

def fit_exact_1m_progressive_codebooks(p_tx_tr: np.ndarray, q_rx_tr: np.ndarray, y_tr: np.ndarray) -> dict:
    """Exact global search over ALL 4^10 = 1,048,576 two-packet mappings f: {0..9} -> {00, 01, 10, 11}!
    Uses exact subset dynamic programming over all 1,024 subsets S subseteq {0..9} and all 3^10 = 59,049 sub-splits.
    """
    N = len(y_tr)
    yhat_tx = np.argmax(p_tx_tr, axis=1)  # [N] in 0..9

    # Smoothed empirical confusion likelihood L_cy[c, y] = P(yhat_tx = c | Y = y) on training fold
    cnt_cy = np.zeros((10, 10), dtype=np.float64)
    for c in range(10):
        mk = (yhat_tx == c)
        if mk.any():
            cnt_cy[c] = np.bincount(y_tr[mk], minlength=10)
    L_cy = (cnt_cy + 0.25) / np.maximum(cnt_cy.sum(axis=0, keepdims=True) + 2.5, 1e-9)  # [10, 10]

    # Group sample indices by predicted class c in 0..9 for ultra-fast exact subset evaluation
    idx_by_c = [np.flatnonzero(yhat_tx == c) for c in range(10)]

    # Precompute exact training error count cell_err[mask] for ALL 1,024 subsets mask in 0..1023
    cell_err = np.zeros(1024, dtype=np.float64)
    L_mask = np.zeros((1024, 10), dtype=np.float64)
    for mask in range(1, 1024):
        lsb = mask & -mask
        c_bit = lsb.bit_length() - 1
        L_mask[mask] = L_mask[mask ^ lsb] + L_cy[c_bit]
        s_idx_list = [idx_by_c[c] for c in range(10) if (mask >> c) & 1 and len(idx_by_c[c]) > 0]
        if not s_idx_list:
            cell_err[mask] = 0.0
            continue
        s_idx = np.concatenate(s_idx_list)
        fused = q_rx_tr[s_idx] * L_mask[mask][None, :]  # [|S|, 10]
        pred_y = np.argmax(fused, axis=1)
        cell_err[mask] = float(np.sum(pred_y != y_tr[s_idx]))

    # For every 1-packet subset mask in 0..1023, find exact optimal 2nd-packet split mask = sub | (mask ^ sub)
    best_sub_err = np.zeros(1024, dtype=np.float64)
    best_sub_mask = np.zeros(1024, dtype=np.int32)
    for mask in range(1, 1024):
        best_e = cell_err[mask]  # sub = 0 (unsplit)
        best_s = 0
        sub = (mask - 1) & mask
        while sub > 0:
            # Symmetry: only need sub < (mask ^ sub)
            comp = mask ^ sub
            if sub < comp:
                e_val = cell_err[sub] + cell_err[comp]
                if e_val < best_e - 1e-12:
                    best_e = e_val
                    best_s = sub
            sub = (sub - 1) & mask
        best_sub_err[mask] = best_e
        best_sub_mask[mask] = best_s

    # Now evaluate ALL 512 distinct 1st-packet partitions (A0 = m1, A1 = 1023 ^ m1) for m1 in 0..511!
    R1_vec = np.zeros(512, dtype=np.float64)
    R2_vec = np.zeros(512, dtype=np.float64)
    for m1 in range(512):
        comp1 = 1023 ^ m1
        R1_vec[m1] = (cell_err[m1] + cell_err[comp1]) / N
        R2_vec[m1] = (best_sub_err[m1] + best_sub_err[comp1]) / N

    def pack_codebook(m1_idx: int) -> dict:
        comp1 = 1023 ^ m1_idx
        s00 = int(best_sub_mask[m1_idx])
        s01 = int(m1_idx ^ s00)
        s10 = int(best_sub_mask[comp1])
        s11 = int(comp1 ^ s10)
        class_to_cw = [0] * 10
        for c in range(10):
            bit = 1 << c
            if s00 & bit:
                class_to_cw[c] = 0
            elif s01 & bit:
                class_to_cw[c] = 1
            elif s10 & bit:
                class_to_cw[c] = 2
            else:
                class_to_cw[c] = 3
        return {
            "class_to_cw": class_to_cw,
            "L_cy": L_cy.tolist(),
            "train_R1": float(R1_vec[m1_idx]),
            "train_R2": float(R2_vec[m1_idx]),
        }

    # 1) Greedy 1-packet-first tree: among all argmin R1_vec (within 1e-12), pick the one with minimum R2_vec!
    min_r1 = float(R1_vec.min())
    f1_ties = np.flatnonzero(np.abs(R1_vec - min_r1) < 1e-12)
    m_greedy = int(f1_ties[int(np.argmin(R2_vec[f1_ties]))])

    # 2) Global 1,048,576 optimum at p = 0.10, p_bar = 0.50 (Best Fixed!), p = 0.90, and p = 1.00
    m_p01 = int(np.argmin((1.0 - P_LOW) * R1_vec + P_LOW * R2_vec))
    m_pbar = int(np.argmin((1.0 - P_BAR) * R1_vec + P_BAR * R2_vec))
    m_p09 = int(np.argmin((1.0 - P_HIGH) * R1_vec + P_HIGH * R2_vec))
    m_p10 = int(np.argmin(R2_vec))

    return {
        "greedy_tree": pack_codebook(m_greedy),
        "best_p01": pack_codebook(m_p01),
        "best_fixed_pbar": pack_codebook(m_pbar),
        "best_p09": pack_codebook(m_p09),
        "best_2pkt_only": pack_codebook(m_p10),
        "non_refinability_gap_G_train_pp": float(100.0 * (R2_vec[m_greedy] - R2_vec.min())),
    }


def fit_cont4_progressive_vq(p_tx_tr: np.ndarray, q_rx_tr: np.ndarray, y_tr: np.ndarray, p_design: float, init_hard: dict) -> dict:
    """Reviewer Section 5.4 #5 Deadliest Continuous Baseline:
    Uses full 10-dim sender continuous posterior p_tx(y | X) to assign progressive 2-bit codeword m=(b1, b2) in {0..3}
    minimizing expected Bayesian fusion error against receiver's private weak-view distribution Z | Y!
    """
    N = len(y_tr)
    yhat_tx = np.argmax(p_tx_tr, axis=1)
    init_m = np.array([init_hard["class_to_cw"][c] for c in yhat_tx], dtype=np.int32)

    rng = np.random.default_rng(202612285 ^ int(round(p_design * 1000)))
    candidates_m = [init_m]
    for _ in range(6):
        # Perturb class-level & posterior cluster seeds
        perm_c = rng.integers(0, 4, size=10)
        candidates_m.append(perm_c[yhat_tx])

    idx_by_true_y = [np.flatnonzero(y_tr == y) for y in range(10)]
    best_obj = 1e9
    best_spec = None

    for m_seed in candidates_m:
        m_cur = m_seed.copy()
        for _ in range(10):
            b1_cur = (m_cur >> 1) & 1
            # Fit smoothed message likelihoods L1[2, 10] = P(m1=b1 | Y=y) and L2[4, 10] = P(M=m | Y=y)
            L1 = np.zeros((2, 10), dtype=np.float64)
            L2 = np.zeros((4, 10), dtype=np.float64)
            for y in range(10):
                iy = idx_by_true_y[y]
                ny = max(len(iy), 1)
                for b1 in (0, 1):
                    L1[b1, y] = (np.sum(b1_cur[iy] == b1) + 0.25) / (ny + 0.5)
                for m in range(4):
                    L2[m, y] = (np.sum(m_cur[iy] == m) + 0.25) / (ny + 1.0)

            # Compute exact class-conditional expected receiver error e1_bar[2, 10] and e2_bar[4, 10] on tr_idx
            e1_bar = np.zeros((2, 10), dtype=np.float64)
            e2_bar = np.zeros((4, 10), dtype=np.float64)
            for y in range(10):
                iy = idx_by_true_y[y]
                if len(iy) == 0:
                    continue
                qz = q_rx_tr[iy]  # [N_y, 10]
                for b1 in (0, 1):
                    pred1 = np.argmax(qz * L1[b1][None, :], axis=1)
                    e1_bar[b1, y] = float(np.mean(pred1 != y))
                for m in range(4):
                    pred2 = np.argmax(qz * L2[m][None, :], axis=1)
                    e2_bar[m, y] = float(np.mean(pred2 != y))

            # Effective cost matrix W_cost[4, 10] for sender posterior p_tx [N, 10]
            W_cost = np.zeros((4, 10), dtype=np.float64)
            for m in range(4):
                b1 = (m >> 1) & 1
                W_cost[m] = (1.0 - p_design) * e1_bar[b1] + p_design * e2_bar[m]

            m_new = np.argmin(p_tx_tr @ W_cost.T, axis=1)
            if np.array_equal(m_new, m_cur):
                break
            m_cur = m_new

        # Finalize L1, L2, W_cost and evaluate exact training risk at p_design
        b1_f = (m_cur >> 1) & 1
        r1_tr = 0.0
        r2_tr = 0.0
        for i in range(N):
            p1_y = int(np.argmax(q_rx_tr[i] * L1[b1_f[i]]))
            p2_y = int(np.argmax(q_rx_tr[i] * L2[m_cur[i]]))
            r1_tr += float(p1_y != y_tr[i])
            r2_tr += float(p2_y != y_tr[i])
        obj_tr = ((1.0 - p_design) * r1_tr + p_design * r2_tr) / N
        if obj_tr < best_obj - 1e-12:
            best_obj = obj_tr
            best_spec = {
                "p_design": float(p_design),
                "W_cost": W_cost.tolist(),
                "L1": L1.tolist(),
                "L2": L2.tolist(),
                "train_risk": float(obj_tr),
            }

    assert best_spec is not None
    return best_spec


def eval_hard_prog_per_sample(p_tx: np.ndarray, q_rx: np.ndarray, y_true: np.ndarray, cb: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return 1-packet error [N] (0 or 100 pp) and 2-packet error [N] (0 or 100 pp) on TRUE labels y_true!"""
    yhat = np.argmax(p_tx, axis=1)
    c2m = np.asarray(cb["class_to_cw"], dtype=np.int32)
    L_cy = np.asarray(cb["L_cy"], dtype=np.float64)
    m_vec = c2m[yhat]
    b1_vec = (m_vec >> 1) & 1

    L1 = np.zeros((2, 10), dtype=np.float64)
    L2 = np.zeros((4, 10), dtype=np.float64)
    for c in range(10):
        L1[(c2m[c] >> 1) & 1] += L_cy[c]
        L2[c2m[c]] += L_cy[c]

    e1 = np.zeros(len(y_true), dtype=np.float64)
    e2 = np.zeros(len(y_true), dtype=np.float64)
    for i in range(len(y_true)):
        y1 = int(np.argmax(q_rx[i] * L1[b1_vec[i]]))
        y2 = int(np.argmax(q_rx[i] * L2[m_vec[i]]))
        e1[i] = 100.0 * float(y1 != y_true[i])
        e2[i] = 100.0 * float(y2 != y_true[i])
    return e1, e2


def eval_cont_prog_per_sample(p_tx: np.ndarray, q_rx: np.ndarray, y_true: np.ndarray, spec: dict) -> tuple[np.ndarray, np.ndarray]:
    W_cost = np.asarray(spec["W_cost"], dtype=np.float64)
    L1 = np.asarray(spec["L1"], dtype=np.float64)
    L2 = np.asarray(spec["L2"], dtype=np.float64)
    m_vec = np.argmin(p_tx @ W_cost.T, axis=1)
    b1_vec = (m_vec >> 1) & 1

    e1 = np.zeros(len(y_true), dtype=np.float64)
    e2 = np.zeros(len(y_true), dtype=np.float64)
    for i in range(len(y_true)):
        y1 = int(np.argmax(q_rx[i] * L1[b1_vec[i]]))
        y2 = int(np.argmax(q_rx[i] * L2[m_vec[i]]))
        e1[i] = 100.0 * float(y1 != y_true[i])
        e2[i] = 100.0 * float(y2 != y_true[i])
    return e1, e2


def compute_tail_cvar10_diff(adapt_risk: np.ndarray, fixed_risk: np.ndarray, n_boot: int = 4000, seed: int = 20261228) -> dict:
    n = len(adapt_risk)
    k = max(1, int(np.ceil(0.10 * n)))
    cvar_a = float(np.mean(np.sort(adapt_risk)[-k:]))
    cvar_f = float(np.mean(np.sort(fixed_risk)[-k:]))
    pt = cvar_a - cvar_f
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    diffs = np.sort(adapt_risk[idx], axis=1)[:, -k:].mean(axis=1) - np.sort(fixed_risk[idx], axis=1)[:, -k:].mean(axis=1)
    return {
        "cvar10_adapt_pp": cvar_a,
        "cvar10_fixed_pp": cvar_f,
        "delta_tail_adapt_minus_fixed_pp": pt,
        "ucb95_pp": float(np.quantile(diffs, 0.95)),
        "worst10pct_paired_loss_increase_pp": float(np.mean(np.sort(adapt_risk - fixed_risk)[-k:])),
        "passes_unified_tail_redline": bool(pt <= 0.50 and float(np.quantile(diffs, 0.95)) <= 1.00),
    }


def run_setting(X_tx: np.ndarray, X_rx: np.ndarray | None, y_all: np.ndarray, folds: np.ndarray, split: str, frozen_set: dict | None, tag: str) -> tuple[dict[str, np.ndarray], dict, dict]:
    """Run complete 5-fold out-of-fold evaluation for one view setting (main pix->mor, ablation no-weak-view, ablation shared, or fac->mor)."""
    N = len(y_all)
    cols = {k: np.zeros(N, dtype=np.float64) for k in (
        "FL_R1", "FL_R2", "FH_R1", "FH_R2", "FFix_R1", "FFix_R2", "Greedy_R1", "Greedy_R2",
        "CL_R1", "CL_R2", "CH_R1", "CH_R2", "CFix_R1", "CFix_R2",
    )}
    fold_list = []

    if split == "dev":
        p_tx_oof = np.zeros((N, 10), dtype=np.float64)
        q_rx_oof = np.zeros((N, 10), dtype=np.float64)
        for f_id in range(5):
            va_idx = np.flatnonzero(folds == f_id)
            tr_idx = np.flatnonzero(folds != f_id)

            clf_tx = fit_calibrated_multinomial(X_tx[tr_idx], y_all[tr_idx])
            p_va = predict_10class_posterior(X_tx[va_idx], clf_tx)
            p_tx_oof[va_idx] = p_va

            if X_rx is not None:
                clf_rx = fit_calibrated_multinomial(X_rx[tr_idx], y_all[tr_idx], l2=3.0)
                q_va = predict_10class_posterior(X_rx[va_idx], clf_rx)
            else:
                pri = (np.bincount(y_all[tr_idx], minlength=10) + 0.5) / (len(tr_idx) + 5.0)
                clf_rx = {"prior": pri.tolist()}
                q_va = np.tile(pri[None, :], (len(va_idx), 1))
            q_rx_oof[va_idx] = q_va

            # Inner 4-fold OOF strictly inside tr_idx!
            p_tr_in = np.zeros((len(tr_idx), 10), dtype=np.float64)
            q_tr_in = np.zeros((len(tr_idx), 10), dtype=np.float64)
            other_f = sorted(set(folds[tr_idx].tolist()))
            for inf in other_f:
                in_va_loc = np.flatnonzero(folds[tr_idx] == inf)
                in_tr_loc = np.flatnonzero(folds[tr_idx] != inf)
                in_va_gi = tr_idx[in_va_loc]
                in_tr_gi = tr_idx[in_tr_loc]
                ictx = fit_calibrated_multinomial(X_tx[in_tr_gi], y_all[in_tr_gi])
                p_tr_in[in_va_loc] = predict_10class_posterior(X_tx[in_va_gi], ictx)
                if X_rx is not None:
                    icrx = fit_calibrated_multinomial(X_rx[in_tr_gi], y_all[in_tr_gi], l2=3.0)
                    q_tr_in[in_va_loc] = predict_10class_posterior(X_rx[in_va_gi], icrx)
                else:
                    ipri = (np.bincount(y_all[in_tr_gi], minlength=10) + 0.5) / (len(in_tr_gi) + 5.0)
                    q_tr_in[in_va_loc] = np.tile(ipri[None, :], (len(in_va_gi), 1))

            hard_cb = fit_exact_1m_progressive_codebooks(p_tr_in, q_tr_in, y_all[tr_idx])
            c_low = fit_cont4_progressive_vq(p_tr_in, q_tr_in, y_all[tr_idx], P_LOW, hard_cb["best_p01"])
            c_fix = fit_cont4_progressive_vq(p_tr_in, q_tr_in, y_all[tr_idx], P_BAR, hard_cb["best_fixed_pbar"])
            c_high = fit_cont4_progressive_vq(p_tr_in, q_tr_in, y_all[tr_idx], P_HIGH, hard_cb["best_p09"])

            y_va = y_all[va_idx]
            cols["FL_R1"][va_idx], cols["FL_R2"][va_idx] = eval_hard_prog_per_sample(p_va, q_va, y_va, hard_cb["best_p01"])
            cols["FH_R1"][va_idx], cols["FH_R2"][va_idx] = eval_hard_prog_per_sample(p_va, q_va, y_va, hard_cb["best_p09"])
            cols["FFix_R1"][va_idx], cols["FFix_R2"][va_idx] = eval_hard_prog_per_sample(p_va, q_va, y_va, hard_cb["best_fixed_pbar"])
            cols["Greedy_R1"][va_idx], cols["Greedy_R2"][va_idx] = eval_hard_prog_per_sample(p_va, q_va, y_va, hard_cb["greedy_tree"])

            cols["CL_R1"][va_idx], cols["CL_R2"][va_idx] = eval_cont_prog_per_sample(p_va, q_va, y_va, c_low)
            cols["CH_R1"][va_idx], cols["CH_R2"][va_idx] = eval_cont_prog_per_sample(p_va, q_va, y_va, c_high)
            cols["CFix_R1"][va_idx], cols["CFix_R2"][va_idx] = eval_cont_prog_per_sample(p_va, q_va, y_va, c_fix)

            hf_va = 0.5 * ((0.9 * cols["FFix_R1"][va_idx] + 0.1 * cols["FFix_R2"][va_idx]) + (0.1 * cols["FFix_R1"][va_idx] + 0.9 * cols["FFix_R2"][va_idx]))
            ha_va = 0.5 * ((0.9 * cols["FL_R1"][va_idx] + 0.1 * cols["FL_R2"][va_idx]) + (0.1 * cols["FH_R1"][va_idx] + 0.9 * cols["FH_R2"][va_idx]))
            cf_va = 0.5 * ((0.9 * cols["CFix_R1"][va_idx] + 0.1 * cols["CFix_R2"][va_idx]) + (0.1 * cols["CFix_R1"][va_idx] + 0.9 * cols["CFix_R2"][va_idx]))
            ca_va = 0.5 * ((0.9 * cols["CL_R1"][va_idx] + 0.1 * cols["CL_R2"][va_idx]) + (0.1 * cols["CH_R1"][va_idx] + 0.9 * cols["CH_R2"][va_idx]))
            fold_list.append({
                "fold": f_id,
                "train_non_refinability_gap_G_pp": hard_cb["non_refinability_gap_G_train_pp"],
                "V_adapt_hard_pp": float(np.mean(hf_va - ha_va)),
                "V_adapt_cont_pp": float(np.mean(cf_va - ca_va)),
            })

        # Fit frozen full-dev bundle
        clf_tx_full = fit_calibrated_multinomial(X_tx, y_all)
        if X_rx is not None:
            clf_rx_full = fit_calibrated_multinomial(X_rx, y_all, l2=3.0)
        else:
            clf_rx_full = {"prior": ((np.bincount(y_all, minlength=10) + 0.5) / (N + 5.0)).tolist()}
        hard_full = fit_exact_1m_progressive_codebooks(p_tx_oof, q_rx_oof, y_all)
        cl_full = fit_cont4_progressive_vq(p_tx_oof, q_rx_oof, y_all, P_LOW, hard_full["best_p01"])
        cf_full = fit_cont4_progressive_vq(p_tx_oof, q_rx_oof, y_all, P_BAR, hard_full["best_fixed_pbar"])
        ch_full = fit_cont4_progressive_vq(p_tx_oof, q_rx_oof, y_all, P_HIGH, hard_full["best_p09"])
        frozen_out = {"clf_tx": clf_tx_full, "clf_rx": clf_rx_full, "hard": hard_full, "c_low": cl_full, "c_fix": cf_full, "c_high": ch_full}
    else:
        assert frozen_set is not None
        p_va = predict_10class_posterior(X_tx, frozen_set["clf_tx"])
        if X_rx is not None:
            q_va = predict_10class_posterior(X_rx, frozen_set["clf_rx"])
        else:
            q_va = np.tile(np.asarray(frozen_set["clf_rx"]["prior"])[None, :], (N, 1))
        hard_cb = frozen_set["hard"]
        cols["FL_R1"], cols["FL_R2"] = eval_hard_prog_per_sample(p_va, q_va, y_all, hard_cb["best_p01"])
        cols["FH_R1"], cols["FH_R2"] = eval_hard_prog_per_sample(p_va, q_va, y_all, hard_cb["best_p09"])
        cols["FFix_R1"], cols["FFix_R2"] = eval_hard_prog_per_sample(p_va, q_va, y_all, hard_cb["best_fixed_pbar"])
        cols["Greedy_R1"], cols["Greedy_R2"] = eval_hard_prog_per_sample(p_va, q_va, y_all, hard_cb["greedy_tree"])
        cols["CL_R1"], cols["CL_R2"] = eval_cont_prog_per_sample(p_va, q_va, y_all, frozen_set["c_low"])
        cols["CH_R1"], cols["CH_R2"] = eval_cont_prog_per_sample(p_va, q_va, y_all, frozen_set["c_high"])
        cols["CFix_R1"], cols["CFix_R2"] = eval_cont_prog_per_sample(p_va, q_va, y_all, frozen_set["c_fix"])
        frozen_out = frozen_set

    # Exact analytically marginalized risks at p=0.10, p=0.90, and pooled 0.5*(p=0.10 + p=0.90) (= 0.5*R1 + 0.5*R2 for fixed!)
    hard_p01_FL = (1.0 - P_LOW) * cols["FL_R1"] + P_LOW * cols["FL_R2"]
    hard_p01_FH = (1.0 - P_LOW) * cols["FH_R1"] + P_LOW * cols["FH_R2"]
    hard_p09_FL = (1.0 - P_HIGH) * cols["FL_R1"] + P_HIGH * cols["FL_R2"]
    hard_p09_FH = (1.0 - P_HIGH) * cols["FH_R1"] + P_HIGH * cols["FH_R2"]

    hard_fix_pool = 0.5 * (cols["FFix_R1"] + cols["FFix_R2"])
    hard_greedy_pool = 0.5 * (cols["Greedy_R1"] + cols["Greedy_R2"])
    hard_ada_pool = 0.5 * (hard_p01_FL + hard_p09_FH)
    hard_shf_pool = 0.5 * (hard_p01_FH + hard_p09_FL)

    cont_p01_CL = (1.0 - P_LOW) * cols["CL_R1"] + P_LOW * cols["CL_R2"]
    cont_p01_CH = (1.0 - P_LOW) * cols["CH_R1"] + P_LOW * cols["CH_R2"]
    cont_p09_CL = (1.0 - P_HIGH) * cols["CL_R1"] + P_HIGH * cols["CL_R2"]
    cont_p09_CH = (1.0 - P_HIGH) * cols["CH_R1"] + P_HIGH * cols["CH_R2"]
    cont_fix_pool = 0.5 * (cols["CFix_R1"] + cols["CFix_R2"])
    cont_ada_pool = 0.5 * (cont_p01_CL + cont_p09_CH)
    cont_shf_pool = 0.5 * (cont_p01_CH + cont_p09_CL)

    cols["hard_fix_pool"] = hard_fix_pool
    cols["hard_ada_pool"] = hard_ada_pool
    cols["cont_fix_pool"] = cont_fix_pool
    cols["cont_ada_pool"] = cont_ada_pool

    v_hard = hard_fix_pool - hard_ada_pool
    v_cont = cont_fix_pool - cont_ada_pool

    rep = {
        "tag": tag,
        "R1_FH_minus_FL_pp": paired_bootstrap_ci(cols["FH_R1"] - cols["FL_R1"]),
        "R2_FL_minus_FH_pp": paired_bootstrap_ci(cols["FL_R2"] - cols["FH_R2"]),
        "p01_crossover_FH_minus_FL_pp": paired_bootstrap_ci(hard_p01_FH - hard_p01_FL),
        "p09_crossover_FL_minus_FH_pp": paired_bootstrap_ci(hard_p09_FL - hard_p09_FH),
        "Pooled_GreedyTree_err_pct": paired_bootstrap_ci(hard_greedy_pool),
        "Pooled_Hard1M_Fixed_pbar_err_pct": paired_bootstrap_ci(hard_fix_pool),
        "Pooled_Hard1M_Adaptive_err_pct": paired_bootstrap_ci(hard_ada_pool),
        "Pooled_Cont4_Fixed_err_pct": paired_bootstrap_ci(cont_fix_pool),
        "Pooled_Cont4_Adaptive_err_pct": paired_bootstrap_ci(cont_ada_pool),
        "V_adapt_hard_vs_best_fixed_pp": paired_bootstrap_ci(v_hard),
        "V_adapt_hard_vs_greedy_tree_pp": paired_bootstrap_ci(hard_greedy_pool - hard_ada_pool),
        "V_adapt_cont_vs_best_fixed_pp": paired_bootstrap_ci(v_cont),
        "hard_saved_vs_shuffled_p_pp": paired_bootstrap_ci(hard_shf_pool - hard_ada_pool),
        "cont_saved_vs_shuffled_p_pp": paired_bootstrap_ci(cont_shf_pool - cont_ada_pool),
        "tail_cvar10_hard": compute_tail_cvar10_diff(hard_ada_pool, hard_fix_pool),
        "tail_cvar10_cont": compute_tail_cvar10_diff(cont_ada_pool, cont_fix_pool),
        "fold_diagnostics": fold_list,
    }
    return cols, rep, frozen_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "confirm_holdout"], required=True)
    ap.add_argument("--frozen-params", type=str, default="")
    ap.add_argument("--out-dir", type=str, required=True)
    args = ap.parse_args()

    t0_wall = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # STRICT P0 ISOLATION: --split dev NEVER opens uci_mfeat72_confirm_holdout.json!
    items = load_locked_manifest(WT_ROOT, "uci_mfeat72_dev.json", "uci_mfeat72_confirm_holdout.json", args.split, "digit_id")
    N = len(items)
    y_all = np.array([int(it["digit_class"]) for it in items], dtype=np.int32)
    X_pix = np.array([it["views"]["pix"] for it in items], dtype=np.float64)
    X_mor = np.array([it["views"]["mor"] for it in items], dtype=np.float64)
    X_fac = np.array([it["views"]["fac"] for it in items], dtype=np.float64)
    X_pix_mor = np.concatenate([X_pix, X_mor], axis=1)

    # Deterministic class-stratified 5-fold assignment
    folds = np.zeros(N, dtype=np.int32)
    if args.split == "dev":
        for cls in range(10):
            c_idx = np.flatnonzero(y_all == cls)
            folds[c_idx] = np.arange(len(c_idx)) % 5
    else:
        folds[:] = -1

    print(f"[EXP-R3-02] Split={args.split}, N_single_digits={N}", flush=True)
    fr_in = json.loads(Path(args.frozen_params).read_text()) if (args.split == "confirm_holdout" and args.frozen_params) else {}

    c_main, r_main, f_main = run_setting(X_pix, X_mor, y_all, folds, args.split, fr_in.get("main_pix_mor"), "main_pix_to_private_mor")
    c_nowk, r_nowk, f_nowk = run_setting(X_pix, None, y_all, folds, args.split, fr_in.get("ablation_no_weak_view"), "ablation1_no_receiver_weak_view")
    c_shrd, r_shrd, f_shrd = run_setting(X_pix_mor, X_mor, y_all, folds, args.split, fr_in.get("ablation_shared_weak_view"), "ablation2_shared_weak_view")
    c_fac, r_fac, f_fac = run_setting(X_fac, X_mor, y_all, folds, args.split, fr_in.get("robustness_fac_mor"), "robustness_fac_to_private_mor")

    frozen_path = out_dir / "frozen_dev_params.json"
    if args.split == "dev":
        frozen_path.write_text(json_dumps({
            "main_pix_mor": f_main,
            "ablation_no_weak_view": f_nowk,
            "ablation_shared_weak_view": f_shrd,
            "robustness_fac_mor": f_fac,
        }))
    else:
        frozen_path = Path(args.frozen_params)

    rows = []
    for i, it in enumerate(items):
        row = {
            "digit_id": it["digit_id"],
            "digit_class": int(y_all[i]),
            "fold": int(folds[i]),
        }
        for k_name, arr in c_main.items():
            row[f"main_{k_name}"] = float(arr[i])
        row["noweak_hard_fix_pool"] = float(c_nowk["hard_fix_pool"][i])
        row["noweak_hard_ada_pool"] = float(c_nowk["hard_ada_pool"][i])
        row["shared_hard_fix_pool"] = float(c_shrd["hard_fix_pool"][i])
        row["shared_hard_ada_pool"] = float(c_shrd["hard_ada_pool"][i])
        row["fac_hard_fix_pool"] = float(c_fac["hard_fix_pool"][i])
        row["fac_hard_ada_pool"] = float(c_fac["hard_ada_pool"][i])
        rows.append(row)

    csv_path = out_dir / f"per_source_metrics_{args.split}.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    v_main_hard = c_main["hard_fix_pool"] - c_main["hard_ada_pool"]
    v_nowk_hard = c_nowk["hard_fix_pool"] - c_nowk["hard_ada_pool"]
    extra_over_noweak = v_main_hard - v_nowk_hard
    n_pos_folds = sum(1 for fd in r_main["fold_diagnostics"] if fd["V_adapt_hard_pp"] > 0.0) if args.split == "dev" else 5

    man_file = WT_ROOT / "datasets" / "manifests" / ("uci_mfeat72_dev.json" if args.split == "dev" else "uci_mfeat72_confirm_holdout.json")
    summary = {
        "experiment_id": "EXP-R3-02",
        "split": args.split,
        "n_independent_single_digits": N,
        "progressive_link_budget_bits": [1, 1],
        "packet2_delivery_states": [P_LOW, P_HIGH],
        "elapsed_sec": time.time() - t0_wall,
        "provenance_sha256": {
            "script_sha256": file_sha256(Path(__file__)),
            "common_stats_sha256": file_sha256(Path(common_stats.__file__)),
            "manifest_sha256": file_sha256(man_file),
            "frozen_params_sha256": file_sha256(frozen_path),
            "per_source_csv_sha256": file_sha256(csv_path),
        },
        "main_pix_to_private_mor": r_main,
        "ablation1_no_receiver_weak_view": r_nowk,
        "ablation2_shared_weak_view": r_shrd,
        "robustness_fac_to_private_mor": r_fac,
        "kill_criteria_verdict": {
            "extra_V_adapt_over_no_weak_view_pp": paired_bootstrap_ci(extra_over_noweak),
            "n_positive_outer_folds_of_5_hard": n_pos_folds,
            "k1_crossover_passed": bool(
                r_main["R1_FH_minus_FL_pp"]["mean"] >= 1.50
                and r_main["R2_FL_minus_FH_pp"]["mean"] >= 1.50
                and r_main["p01_crossover_FH_minus_FL_pp"]["mean"] >= 1.50
                and r_main["p09_crossover_FL_minus_FH_pp"]["mean"] >= 1.50
            ),
            "k2_hard_v_adapt_passed": bool(
                r_main["V_adapt_hard_vs_best_fixed_pp"]["mean"] >= 1.00
                and r_main["V_adapt_hard_vs_best_fixed_pp"]["ci95_low"] > 0.25
            ),
            "k3_cont_v_adapt_passed": bool(
                r_main["V_adapt_cont_vs_best_fixed_pp"]["mean"] >= 0.75
                and r_main["V_adapt_cont_vs_best_fixed_pp"]["ci95_low"] > 0.0
            ),
            "k4_extra_over_no_weak_view_passed": bool(
                paired_bootstrap_ci(extra_over_noweak)["mean"] >= 0.50
                and paired_bootstrap_ci(extra_over_noweak)["ci95_low"] > 0.0
            ),
            "k5_folds_and_tail_passed": bool(
                n_pos_folds >= 4 and r_main["tail_cvar10_hard"]["passes_unified_tail_redline"]
            ),
        },
    }
    summary["kill_criteria_verdict"]["all_survival_redlines_passed"] = bool(
        summary["kill_criteria_verdict"]["k1_crossover_passed"]
        and summary["kill_criteria_verdict"]["k2_hard_v_adapt_passed"]
        and summary["kill_criteria_verdict"]["k3_cont_v_adapt_passed"]
        and summary["kill_criteria_verdict"]["k4_extra_over_no_weak_view_passed"]
        and summary["kill_criteria_verdict"]["k5_folds_and_tail_passed"]
    )
    (out_dir / f"summary_{args.split}.json").write_text(json_dumps(summary, indent=2))
    print(json_dumps({
        "main_V_hard": r_main["V_adapt_hard_vs_best_fixed_pp"],
        "main_V_cont": r_main["V_adapt_cont_vs_best_fixed_pp"],
        "verdict": summary["kill_criteria_verdict"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
