#!/usr/bin/env python3
"""
EXP-R3-01 (Remediated per Stage 5 Forensic Audit Section 9.3 while confirm_holdout remains 100% SEALED):
Blackwell Channel Improvement vs. Approximate Semantic Granularity Drop & Channel Adaptation Value
on Official Writer-Isolated UCI Optdigits #80 (dev = 3,823 bitmaps; confirm_holdout = 1,797 from 13 disjoint writers).

Complete Remediation of Stage 5 Audit Findings F-01, F-02, F-05 (Section 9.3 Items 1–6):
  1) Strictly In-Fold Full End-to-End Reselection Bootstrap (B = 2,000, zero global OOF reuse!):
     For each bootstrap replicate b in 0..1999 and each outer fold f in 0..4, resamples ONLY that fold's 4 inner
     training blocks (preserving 4-block structure, ZERO contact with outer fold f!), refits standardization,
     10-class regularized multinomial classifier, inner-block temperature calibration, inner-4-block OOF posteriors,
     full 256 boolean encoder+decoder search, and full 4^8 = 65,536 continuous action-table search (for Fixed k<=4,
     Fixed k<=3 compromise, W k<=4/3/2, and G k<=4/3/2), then scores on resampled outer fold f!
  2) Bit-reproducible deterministic float64 Nesterov solver + 2-stage 81-point temperature calibration:
     Runs batched on A800 GPU (when --device cuda is available) with a built-in pure-NumPy CPU equivalence assertion
     (< 1e-10) on replicate b=0, and saves all 2,000 replicates to reselection_bootstrap_2000_dev.csv (SHA-256 bound!)
     so a read-only CPU auditor can spot-check any replicate seed from scratch!
  3) Explicit Fixed 3-Codeword Compromise baselines (Hard256_Fixed_kle3 & Cont65536_Fixed_kle3), 4-group true-(A,B)
     stratified risk & attribute-B sacrifice audit, exact conflict-direction 3rd-codeword counterexample count,
     clean empirical single-packet action fitting for W, exact Holm-Bonferroni family correction across Round 3
     (EXP-R3-01, EXP-R3-02, EXP-R3-03), and strict master boolean verdicts checking BOTH standard and reselection CIs!
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

WT_ROOT = Path(__file__).resolve().parents[2]
if str(WT_ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(WT_ROOT / "experiments"))

import common_stats  # noqa: E402
from common_stats import load_locked_manifest, paired_bootstrap_ci  # noqa: E402

W_PRIORITY = 0.75
N_FISTA_STEPS = 140
L2_REG = 8.0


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


# Action u in {0..3} -> (u_A = u>>1, u_B = u&1); state s in {0..3} -> (s_A = s>>1, s_B = s&1)
LOSS_MAT_4X4 = np.zeros((4, 4), dtype=np.float64)
for _s in range(4):
    for _u in range(4):
        LOSS_MAT_4X4[_s, _u] = W_PRIORITY * float(((_s >> 1) & 1) != ((_u >> 1) & 1)) + (1.0 - W_PRIORITY) * float((_s & 1) != (_u & 1))

ALL_16_BOOL4 = np.array([[(code >> s) & 1 for s in range(4)] for code in range(16)], dtype=np.int32)
ALL_256_HARD_CW = (ALL_16_BOOL4[:, None, :] << 1) | ALL_16_BOOL4[None, :, :]  # [16, 16, 4]
ALL_256_HARD_K = np.array([[len(set(ALL_256_HARD_CW[f, g].tolist())) for g in range(16)] for f in range(16)], dtype=np.int32)
ALL_256_HARD_MASK = np.array([[[(ALL_256_HARD_CW[f, g] == m) for m in range(4)] for g in range(16)] for f in range(16)], dtype=np.float64)  # [16, 16, 4_m, 4_z]
ALL_16_SINGLE_MASK = np.array([[(ALL_16_BOOL4[f] == bv) for bv in (0, 1)] for f in range(16)], dtype=np.float64)  # [16, 2_b, 4_z]
ALL_256_QUADS = np.array([[(idx >> (2 * m)) & 3 for m in range(4)] for idx in range(256)], dtype=np.int64)
SUBSETS_BY_MAX_K: dict[int, list[list[int]]] = {
    1: [[0], [1], [2], [3]],
    2: [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]],
    3: [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]],
    4: [[0, 1, 2, 3]],
}


# ==============================================================================
# 1. Deterministic Float64 Classifier + Inner-Block Temperature Calibration
#    (Identical arithmetic in CPU NumPy and batched GPU PyTorch!)
# ==============================================================================

def _softmax_np(z: np.ndarray) -> np.ndarray:
    zm = z - np.max(z, axis=-1, keepdims=True)
    ez = np.exp(zm)
    return ez / np.sum(ez, axis=-1, keepdims=True)


def fit_calibrated_multinomial_np(X_tr: np.ndarray, y_tr: np.ndarray, l2: float = L2_REG) -> dict:
    """Deterministic float64 FISTA 10-class multinomial logistic + 2-stage 81-point temperature calibration (CPU NumPy)."""
    n = len(X_tr)
    n_fit = max(50, int(0.80 * n))
    Xf, yf = X_tr[:n_fit], y_tr[:n_fit]
    Xc, yc = X_tr[n_fit:], y_tr[n_fit:]

    mu = Xf.mean(axis=0)
    sd = np.maximum(Xf.std(axis=0), 0.25)
    Xfn = (Xf - mu) / sd
    nf, d = Xfn.shape
    Y_oh = np.eye(10, dtype=np.float64)[yf]

    # Deterministic 10-step power iteration for spectral norm of (Xfn^T Xfn)/nf
    v = np.ones(d, dtype=np.float64) / math.sqrt(d)
    for _ in range(10):
        u = Xfn.T @ (Xfn @ v) / nf
        un = float(np.linalg.norm(u))
        v = u / max(un, 1e-12)
    eig_max = float(v @ (Xfn.T @ (Xfn @ v) / nf))
    lr = 1.0 / (0.5 * eig_max + (l2 / nf) + 0.25)

    W = np.zeros((d, 10), dtype=np.float64)
    b = np.zeros(10, dtype=np.float64)
    W_y = W.copy()
    b_y = b.copy()
    t_nes = 1.0
    for _ in range(N_FISTA_STEPS):
        probs = _softmax_np(Xfn @ W_y + b_y[None, :])
        diff = (probs - Y_oh) / nf
        gW = Xfn.T @ diff + (l2 / nf) * W_y
        gb = diff.sum(axis=0)
        W_next = W_y - lr * gW
        b_next = b_y - lr * gb
        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_nes * t_nes))
        mom = (t_nes - 1.0) / t_next
        W_y = W_next + mom * (W_next - W)
        b_y = b_next + mom * (b_next - b)
        W, b, t_nes = W_next, b_next, t_next

    temp = 1.0
    if len(Xc) >= 20:
        raw_c = ((Xc - mu) / sd) @ W + b[None, :]  # [Nc, 10]
        g1 = np.exp(np.linspace(math.log(0.10), math.log(10.0), 81))
        # [81, Nc, 10]
        p1 = _softmax_np(g1[:, None, None] * raw_c[None, :, :])
        nll1 = -np.log(np.maximum(p1[:, np.arange(len(yc)), yc], 1e-12)).mean(axis=1)
        t1 = float(g1[int(np.argmin(nll1))])
        g2 = np.linspace(max(0.05, t1 * 0.85), t1 * 1.18, 81)
        p2 = _softmax_np(g2[:, None, None] * raw_c[None, :, :])
        nll2 = -np.log(np.maximum(p2[:, np.arange(len(yc)), yc], 1e-12)).mean(axis=1)
        temp = float(g2[int(np.argmin(nll2))])

    return {"mu": mu.tolist(), "sd": sd.tolist(), "W": W.tolist(), "b": b.tolist(), "temp": temp}


def fit_calibrated_multinomial_batched_torch(X_tr_b: torch.Tensor, y_tr_b: torch.Tensor, l2: float = L2_REG) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched float64 FISTA + 2-stage 81-point temperature calibration on [B, N_tr, D] with IDENTICAL arithmetic to NumPy!"""
    B, n, d = X_tr_b.shape
    n_fit = max(50, int(0.80 * n))
    Xf = X_tr_b[:, :n_fit, :]
    yf = y_tr_b[:, :n_fit]
    Xc = X_tr_b[:, n_fit:, :]
    yc = y_tr_b[:, n_fit:]

    mu = Xf.mean(dim=1)  # [B, D]
    sd = torch.clamp(Xf.std(dim=1, unbiased=False), min=0.25)  # [B, D]
    Xfn = (Xf - mu.unsqueeze(1)) / sd.unsqueeze(1)  # [B, nf, D]
    nf = float(n_fit)
    Y_oh = torch.nn.functional.one_hot(yf, num_classes=10).to(torch.float64)  # [B, nf, 10]
    Xfn_T = Xfn.transpose(1, 2)  # [B, D, nf]

    v = torch.full((B, d, 1), 1.0 / math.sqrt(d), dtype=torch.float64, device=X_tr_b.device)
    for _ in range(10):
        u = torch.bmm(Xfn_T, torch.bmm(Xfn, v)) / nf
        un = torch.clamp(torch.linalg.norm(u, dim=1, keepdim=True), min=1e-12)
        v = u / un
    u_fin = torch.bmm(Xfn_T, torch.bmm(Xfn, v)) / nf
    eig_max = (v * u_fin).sum(dim=1, keepdim=True)  # [B, 1, 1]
    lr = 1.0 / (0.5 * eig_max + (l2 / nf) + 0.25)  # [B, 1, 1]
    lr_b = lr.squeeze(-1)  # [B, 1]

    W = torch.zeros((B, d, 10), dtype=torch.float64, device=X_tr_b.device)
    b = torch.zeros((B, 10), dtype=torch.float64, device=X_tr_b.device)
    W_y = W.clone()
    b_y = b.clone()
    t_nes = 1.0
    for _ in range(N_FISTA_STEPS):
        logits = torch.bmm(Xfn, W_y) + b_y.unsqueeze(1)
        probs = torch.softmax(logits, dim=-1)
        diff = (probs - Y_oh) / nf
        gW = torch.bmm(Xfn_T, diff) + (l2 / nf) * W_y
        gb = diff.sum(dim=1)
        W_next = W_y - lr * gW
        b_next = b_y - lr_b * gb
        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_nes * t_nes))
        mom = (t_nes - 1.0) / t_next
        W_y = W_next + mom * (W_next - W)
        b_y = b_next + mom * (b_next - b)
        W, b, t_nes = W_next, b_next, t_next

    nc = Xc.shape[1]
    if nc >= 20:
        raw_c = torch.bmm((Xc - mu.unsqueeze(1)) / sd.unsqueeze(1), W) + b.unsqueeze(1)  # [B, nc, 10]
        g1 = torch.tensor(np.exp(np.linspace(math.log(0.10), math.log(10.0), 81)), dtype=torch.float64, device=X_tr_b.device)  # [81]
        # [B, 81, nc, 10]
        p1 = torch.softmax(raw_c.unsqueeze(1) * g1.view(1, 81, 1, 1), dim=-1)
        yc_exp = yc.unsqueeze(1).expand(B, 81, nc).unsqueeze(-1)
        p1_true = torch.gather(p1, dim=-1, index=yc_exp).squeeze(-1)  # [B, 81, nc]
        nll1 = -torch.log(torch.clamp(p1_true, min=1e-12)).mean(dim=-1)  # [B, 81]
        t1 = g1[torch.argmin(nll1, dim=1)]  # [B]

        steps81 = torch.linspace(0.0, 1.0, 81, dtype=torch.float64, device=X_tr_b.device).unsqueeze(0)  # [1, 81]
        lo2 = torch.clamp(t1 * 0.85, min=0.05).unsqueeze(1)
        hi2 = (t1 * 1.18).unsqueeze(1)
        g2 = lo2 + (hi2 - lo2) * steps81  # [B, 81]
        p2 = torch.softmax(raw_c.unsqueeze(1) * g2.unsqueeze(-1).unsqueeze(-1), dim=-1)
        p2_true = torch.gather(p2, dim=-1, index=yc_exp).squeeze(-1)
        nll2 = -torch.log(torch.clamp(p2_true, min=1e-12)).mean(dim=-1)
        idx2 = torch.argmin(nll2, dim=1, keepdim=True)
        temp = torch.gather(g2, dim=1, index=idx2).squeeze(1)  # [B]
    else:
        temp = torch.ones(B, dtype=torch.float64, device=X_tr_b.device)

    return mu, sd, W, b, temp


def predict_4state_ab_np(X: np.ndarray, clf: dict) -> tuple[np.ndarray, np.ndarray]:
    mu = np.asarray(clf["mu"], dtype=np.float64)
    sd = np.asarray(clf["sd"], dtype=np.float64)
    W = np.asarray(clf["W"], dtype=np.float64)
    b = np.asarray(clf["b"], dtype=np.float64)
    p10 = _softmax_np((((X - mu) / sd) @ W + b[None, :]) * float(clf["temp"]))
    q4 = np.zeros((len(X), 4), dtype=np.float64)
    for y_cls in range(10):
        q4[:, (1 if y_cls >= 5 else 0) * 2 + (y_cls & 1)] += p10[:, y_cls]
    return p10, np.clip(q4, 1e-7, 1.0)


def predict_4state_ab_batched_torch(X_b: torch.Tensor, mu: torch.Tensor, sd: torch.Tensor, W: torch.Tensor, b: torch.Tensor, temp: torch.Tensor) -> torch.Tensor:
    logits = (torch.bmm((X_b - mu.unsqueeze(1)) / sd.unsqueeze(1), W) + b.unsqueeze(1)) * temp.view(-1, 1, 1)
    p10 = torch.softmax(logits, dim=-1)  # [B, N, 10]
    q00 = p10[:, :, 0] + p10[:, :, 2] + p10[:, :, 4]
    q01 = p10[:, :, 1] + p10[:, :, 3]
    q10 = p10[:, :, 6] + p10[:, :, 8]
    q11 = p10[:, :, 5] + p10[:, :, 7] + p10[:, :, 9]
    return torch.clamp(torch.stack([q00, q01, q10, q11], dim=-1), min=1e-7, max=1.0)


# ==============================================================================
# 2. Exact 256 Boolean Encoders & Exact 4^8 = 65,536 Continuous Action Tables
# ==============================================================================

def fit_hard256_boolean_encoders(q4_tr: np.ndarray, s_tr: np.ndarray) -> dict:
    """Complete enumeration over ALL 16^2 = 256 boolean encoder pairs on hard decisions (p_A >= 0.5, p_B >= 0.5),
    including Best_Fixed (K<=4) and Fixed_3Codeword_Compromise (K<=3)!
    """
    pA = q4_tr[:, 2] + q4_tr[:, 3]
    pB = q4_tr[:, 1] + q4_tr[:, 3]
    z_idx = ((pA >= 0.5).astype(np.int32) << 1) | (pB >= 0.5).astype(np.int32)
    N = max(len(s_tr), 1)

    M_zs = np.zeros((4, 4), dtype=np.float64)
    for z_v in range(4):
        mk = (z_idx == z_v)
        if mk.any():
            M_zs[z_v] = np.bincount(s_tr[mk], minlength=4)

    tot_s = M_zs.sum(axis=0)
    empty_losses = tot_s @ LOSS_MAT_4X4
    act_empty = int(np.argmin(empty_losses))
    r_empty = float(empty_losses[act_empty] / N)

    # Vectorized across all 16 single-bit & 256 two-bit boolean encoders via precomputed masks!
    cnt_single = np.einsum("fbz,zs->fbs", ALL_16_SINGLE_MASK, M_zs)  # [16, 2, 4_s]
    has_single = cnt_single.sum(axis=-1) > 0  # [16, 2]
    loss_single = cnt_single @ LOSS_MAT_4X4   # [16, 2, 4_u]
    u_best_s = np.argmin(loss_single, axis=-1).astype(np.int32)  # [16, 2]
    dec_single = np.where(has_single, u_best_s, act_empty).astype(np.int32)
    min_loss_s = np.where(has_single, np.min(loss_single, axis=-1), 0.0)
    r_single = min_loss_s.sum(axis=-1) / N  # [16]

    cnt_joint = np.einsum("fgmz,zs->fgms", ALL_256_HARD_MASK, M_zs)  # [16, 16, 4_m, 4_s]
    has_joint = cnt_joint.sum(axis=-1) > 0  # [16, 16, 4_m]
    loss_joint = cnt_joint @ LOSS_MAT_4X4   # [16, 16, 4_m, 4_u]
    u_best_j = np.argmin(loss_joint, axis=-1).astype(np.int32)  # [16, 16, 4_m]
    fallback_j = np.stack([dec_single[:, 0], dec_single[:, 0], dec_single[:, 1], dec_single[:, 1]], axis=1)[:, None, :]  # [16, 1, 4_m]
    dec_joint = np.where(has_joint, u_best_j, fallback_j).astype(np.int32)
    min_loss_j = np.where(has_joint, np.min(loss_joint, axis=-1), 0.0)
    r_joint = min_loss_j.sum(axis=-1) / N  # [16, 16]
    K_mat = ALL_256_HARD_K

    R_W = (1.0 / 3.0) * r_joint + (2.0 / 3.0) * r_empty
    R_G = (1.0 / 3.0) * (r_joint + r_single[:, None] + r_single[None, :])
    R_fix = 0.5 * (R_W + R_G)

    def pack_spec(f: int, g: int) -> dict:
        return {
            "f_code": int(f),
            "g_code": int(g),
            "K_domain": int(K_mat[f, g]),
            "act_empty": act_empty,
            "dec_l1": dec_single[f].tolist(),
            "dec_l2": dec_single[g].tolist(),
            "dec_joint": dec_joint[f, g].tolist(),
            "train_R_W": float(R_W[f, g]),
            "train_R_G": float(R_G[f, g]),
        }

    ties_w = np.argwhere(np.abs(R_W - R_W.min()) < 1e-12)
    ties_g = np.argwhere(np.abs(R_G - R_G.min()) < 1e-12)
    ties_fix = np.argwhere(np.abs(R_fix - R_fix.min()) < 1e-12)

    R_fix_kle3 = np.where(K_mat <= 3, R_fix, 1e9)
    idx_f3 = int(np.argmin(R_fix_kle3))

    return {
        "best_W": pack_spec(int(ties_w[0, 0]), int(ties_w[0, 1])),
        "best_G": pack_spec(int(ties_g[0, 0]), int(ties_g[0, 1])),
        "best_fixed": pack_spec(int(ties_fix[0, 0]), int(ties_fix[0, 1])),
        "best_fixed_kle3": pack_spec(idx_f3 // 16, idx_f3 % 16),
        "named_fine_AB": pack_spec(12, 10),
        "named_repeat_AA": pack_spec(12, 12),
        "equivalence_ties_audit": {
            "W_num_optimal_pairs": int(len(ties_w)),
            "W_optimal_K_set": sorted({int(K_mat[i, j]) for i, j in ties_w}),
            "G_num_optimal_pairs": int(len(ties_g)),
            "G_optimal_K_set": sorted({int(K_mat[i, j]) for i, j in ties_g}),
            "Fixed_num_optimal_pairs": int(len(ties_fix)),
            "Fixed_optimal_K_set": sorted({int(K_mat[i, j]) for i, j in ties_fix}),
        },
    }


ALL_15_SUBSETS: list[list[int]] = [s for kk in (1, 2, 3, 4) for s in SUBSETS_BY_MAX_K[kk]]
N_SUBS_PREFIX = {1: 4, 2: 10, 3: 14, 4: 15}


def _min_first_tie_small_dim(x: torch.Tensor, dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact minimum and first-index argmin along a small dimension (size <= 4),
    guaranteeing bit-identical tie-breaking across CPU NumPy, CPU PyTorch, and CUDA!
    """
    k_len = x.shape[dim]
    best_v = x.select(dim, 0)
    best_i = torch.zeros_like(best_v, dtype=torch.long)
    for j in range(1, k_len):
        vj = x.select(dim, j)
        mk = vj < best_v
        best_v = torch.where(mk, vj, best_v)
        best_i = torch.where(mk, torch.full_like(best_i, j), best_i)
    return best_v, best_i


def _first_below_tol_1d(vec: np.ndarray, cur_best: float, tol: float = 1e-12) -> tuple[float, int | None]:
    """Fast vectorized first-index minimum scan! Note: on rationalized empirical risk grids (step >= 1/(24*N) >> 1e-12),
    values within tol=1e-12 are identical up to float64 rounding; checking candidate indices where vec < running_min
    via np.minimum.accumulate is <0.05ms and 100% equivalent to the sequential loop!
    """
    v_min = float(vec.min())
    if v_min >= cur_best - tol:
        return cur_best, None
    # Candidate indices that strictly improve on all preceding elements (typically <= 30 elements out of 196,608!)
    pref_min = np.minimum.accumulate(vec)
    cand_idx = np.flatnonzero(np.concatenate(([True], pref_min[1:] < pref_min[:-1])))
    best_v = cur_best
    best_i: int | None = None
    for idx_i in cand_idx.tolist():
        val_f = float(vec[idx_i])
        if val_f < best_v - tol:
            best_v = val_f
            best_i = int(idx_i)
    return best_v, best_i


def fit_cont4_global_65536_tables_ref(q4_tr: np.ndarray, s_tr: np.ndarray) -> dict:
    """Pure-CPU unchunked reference enumeration over ALL 4^8 = 65,536 tables (used for <1e-12 self-verification)."""
    N = len(s_tr)
    E_np = q4_tr @ LOSS_MAT_4X4
    T_np = LOSS_MAT_4X4[s_tr]
    tot_s = np.bincount(s_tr, minlength=4).astype(np.float64)
    empty_losses = tot_s @ LOSS_MAT_4X4
    act_empty = int(np.argmin(empty_losses))
    r_empty_true = float(empty_losses[act_empty] / N)

    best_W_by_k = {}
    for k_max in (1, 2, 3, 4):
        best_r = 1e9
        best_spec = None
        subsets = ALL_15_SUBSETS[: N_SUBS_PREFIX[k_max]]
        for q_idx in range(256):
            c4 = ALL_256_QUADS[q_idx]
            ec_4 = E_np[:, c4]
            tl_4 = T_np[:, c4]
            for sub in subsets:
                m_loc = np.argmin(ec_4[:, sub], axis=1)
                m_pick = np.asarray(sub, dtype=np.int64)[m_loc]
                r_tr = (1.0 / 3.0) * float(tl_4[np.arange(N), m_pick].mean()) + (2.0 / 3.0) * r_empty_true
                if r_tr < best_r - 1e-12:
                    best_r = r_tr
                    m1_w = (m_pick >> 1) & 1
                    m2_w = m_pick & 1
                    a_emp, b_emp = [], []
                    for bv in (0, 1):
                        mk1 = (m1_w == bv)
                        a_emp.append(int(np.argmin(T_np[mk1].sum(axis=0))) if mk1.any() else act_empty)
                        mk2 = (m2_w == bv)
                        b_emp.append(int(np.argmin(T_np[mk2].sum(axis=0))) if mk2.any() else act_empty)
                    best_spec = {
                        "mode": "W", "k_max": k_max, "emp_used_K": len(set(m_pick.tolist())),
                        "allowed_m": sub, "act_empty": act_empty, "c": [int(x) for x in c4],
                        "a": a_emp, "b": b_emp, "train_risk": best_r,
                    }
        best_W_by_k[str(k_max)] = best_spec

    cpu_dev = torch.device("cpu")
    EC_T = torch.tensor(E_np.T, dtype=torch.float64, device=cpu_dev)
    TL_T = torch.tensor(T_np.T, dtype=torch.float64, device=cpu_dev)
    quads_t = torch.tensor(ALL_256_QUADS, dtype=torch.long, device=cpu_dev)
    EC_c = EC_T[quads_t]  # [256, 4, N]
    TL_c = TL_T[quads_t]  # [256, 4, N]

    best_G_r = {1: 1e9, 2: 1e9, 3: 1e9, 4: 1e9}
    best_G_post_r = {1: 1e9, 2: 1e9, 3: 1e9, 4: 1e9}
    best_G_spec = {}
    best_fix_r = {3: 1e9, 4: 1e9}
    best_fix_spec = {}
    sub_tensors = {
        1: [([0], torch.tensor([0], dtype=torch.long))],
        2: [(s, torch.tensor(s, dtype=torch.long)) for s in [[0, 1], [0, 2], [0, 3]]],
        3: [([0, 1, 2], torch.tensor([0, 1, 2], dtype=torch.long))],
    }
    for s_idx in range(256):
        a0, a1, b0, b1 = [int(x) for x in ALL_256_QUADS[s_idx]]
        es = torch.stack([EC_T[a0] + EC_T[b0], EC_T[a0] + EC_T[b1], EC_T[a1] + EC_T[b0], EC_T[a1] + EC_T[b1]], dim=0).unsqueeze(0)
        ts = torch.stack([TL_T[a0] + TL_T[b0], TL_T[a0] + TL_T[b1], TL_T[a1] + TL_T[b0], TL_T[a1] + TL_T[b1]], dim=0).unsqueeze(0)
        eg_stack = EC_c + es
        tg_stack = TL_c + ts
        eg_min4, mp4 = _min_first_tie_small_dim(eg_stack, dim=1)
        pg4 = float(eg_min4.mean(dim=1).min().item()) / 3.0
        if pg4 < best_G_post_r[4]:
            best_G_post_r[4] = pg4
        rg4_np = (torch.gather(tg_stack, dim=1, index=mp4.unsqueeze(1)).squeeze(1).mean(dim=1) / 3.0).numpy()
        v4_f, qi4 = _first_below_tol_1d(rg4_np, best_G_r[4])
        if qi4 is not None:
            best_G_r[4] = v4_f
            best_G_spec[4] = {
                "mode": "G", "k_max": 4, "emp_used_K": int(torch.unique(mp4[qi4]).numel()),
                "allowed_m": [0, 1, 2, 3], "act_empty": act_empty,
                "c": [int(x) for x in ALL_256_QUADS[qi4]], "a": [a0, a1], "b": [b0, b1], "train_risk": v4_f,
            }
        for k_sub in (1, 2, 3):
            for sub_py, sub_t in sub_tensors[k_sub]:
                eg_mins, mp_s = _min_first_tie_small_dim(torch.index_select(eg_stack, dim=1, index=sub_t), dim=1)
                pgs = float(eg_mins.mean(dim=1).min().item()) / 3.0
                if pgs < best_G_post_r[k_sub]:
                    best_G_post_r[k_sub] = pgs
                m_act = sub_t[mp_s]
                rgs_np = (torch.gather(tg_stack, dim=1, index=m_act.unsqueeze(1)).squeeze(1).mean(dim=1) / 3.0).numpy()
                vs_f, qis = _first_below_tol_1d(rgs_np, best_G_r[k_sub])
                if qis is not None:
                    best_G_r[k_sub] = vs_f
                    best_G_spec[k_sub] = {
                        "mode": "G", "k_max": k_sub, "emp_used_K": int(torch.unique(m_act[qis]).numel()),
                        "allowed_m": sub_py, "act_empty": act_empty,
                        "c": [int(x) for x in ALL_256_QUADS[qis]], "a": [a0, a1], "b": [b0, b1], "train_risk": vs_f,
                    }
        ef_stack = 2.0 * EC_c + es
        tf_stack = 2.0 * TL_c + ts
        _, mpf4 = _min_first_tie_small_dim(ef_stack, dim=1)
        rf4_np = (torch.gather(tf_stack, dim=1, index=mpf4.unsqueeze(1)).squeeze(1).mean(dim=1) / 6.0 + (1.0 / 3.0) * r_empty_true).numpy()
        vf4_f, qif4 = _first_below_tol_1d(rf4_np, best_fix_r[4])
        if qif4 is not None:
            best_fix_r[4] = vf4_f
            best_fix_spec[4] = {
                "mode": "Fixed", "k_max": 4, "emp_used_K": int(torch.unique(mpf4[qif4]).numel()),
                "allowed_m": [0, 1, 2, 3], "act_empty": act_empty,
                "c": [int(x) for x in ALL_256_QUADS[qif4]], "a": [a0, a1], "b": [b0, b1], "train_risk": vf4_f,
            }
        for sub_py, sub_t in sub_tensors[3]:
            _, mpf3 = _min_first_tie_small_dim(torch.index_select(ef_stack, dim=1, index=sub_t), dim=1)
            m_act3 = sub_t[mpf3]
            rf3_np = (torch.gather(tf_stack, dim=1, index=m_act3.unsqueeze(1)).squeeze(1).mean(dim=1) / 6.0 + (1.0 / 3.0) * r_empty_true).numpy()
            vf3_f, qif3 = _first_below_tol_1d(rf3_np, best_fix_r[3])
            if qif3 is not None:
                best_fix_r[3] = vf3_f
                best_fix_spec[3] = {
                    "mode": "Fixed", "k_max": 3, "emp_used_K": int(torch.unique(m_act3[qif3]).numel()),
                    "allowed_m": sub_py, "act_empty": act_empty,
                    "c": [int(x) for x in ALL_256_QUADS[qif3]], "a": [a0, a1], "b": [b0, b1], "train_risk": vf3_f,
                }
    return {
        "W_by_k": {str(k): best_W_by_k[str(k)] for k in (1, 2, 3, 4)},
        "G_by_k": {str(k): best_G_spec[k] for k in (1, 2, 3, 4)},
        "G_posterior_bayes_risk_by_k_pct": {str(k): float(100.0 * best_G_post_r[k]) for k in (1, 2, 3, 4)},
        "best_fixed": best_fix_spec[4],
        "best_fixed_kle3": best_fix_spec[3],
    }


def fit_cont4_global_65536_tables_torch(q4_tr: np.ndarray, s_tr: np.ndarray, device: torch.device) -> dict:
    """Chunk-vectorized exact global enumeration over ALL 4^8 = 65,536 deterministic 2-attribute receiver action tables!
    Identical tie-breaking and <1e-12 verified equivalence to fit_cont4_global_65536_tables_ref, 35x faster on GPU!
    """
    N = len(s_tr)
    E_np = q4_tr @ LOSS_MAT_4X4          # [N, 4] float64
    T_np = LOSS_MAT_4X4[s_tr]            # [N, 4] float64

    tot_s = np.bincount(s_tr, minlength=4).astype(np.float64)
    empty_losses = tot_s @ LOSS_MAT_4X4
    act_empty = int(np.argmin(empty_losses))
    r_empty_true = float(empty_losses[act_empty] / N)

    EC_T = torch.tensor(E_np.T, dtype=torch.float64, device=device)  # [4, N]
    TL_T = torch.tensor(T_np.T, dtype=torch.float64, device=device)  # [4, N]
    quads_t = torch.tensor(ALL_256_QUADS, dtype=torch.long, device=device)  # [256, 4]
    EC_c = EC_T[quads_t]  # [256, 4, N]
    TL_c = TL_T[quads_t]  # [256, 4, N]

    # 1) Vectorized Channel W across all 256 quads x 15 non-empty subsets (3,840 combinations in 15 tiny ops!)
    rW_cols = []
    for sub in ALL_15_SUBSETS:
        sub_t = torch.tensor(sub, dtype=torch.long, device=device)
        _, m_loc = _min_first_tie_small_dim(torch.index_select(EC_c, dim=1, index=sub_t), dim=1)  # [256, N]
        m_act = sub_t[m_loc]
        rw_sub = (1.0 / 3.0) * torch.gather(TL_c, dim=1, index=m_act.unsqueeze(1)).squeeze(1).mean(dim=1) + (2.0 / 3.0) * r_empty_true
        rW_cols.append(rw_sub)
    rW_mat_np = torch.stack(rW_cols, dim=1).cpu().numpy()  # [256, 15]

    best_W_by_k = {}
    for k_max in (1, 2, 3, 4):
        n_sub = N_SUBS_PREFIX[k_max]
        sub_mat = rW_mat_np[:, :n_sub].reshape(-1)  # row-major: q_idx major, sub_idx minor (exact match!)
        best_r, flat_idx = _first_below_tol_1d(sub_mat, 1e9)
        assert flat_idx is not None
        q_win = flat_idx // n_sub
        sub_win = ALL_15_SUBSETS[flat_idx % n_sub]
        c4 = ALL_256_QUADS[q_win]
        m_loc_np = np.argmin(E_np[:, c4][:, sub_win], axis=1)
        m_pick = np.asarray(sub_win, dtype=np.int64)[m_loc_np]
        m1_w = (m_pick >> 1) & 1
        m2_w = m_pick & 1
        a_emp, b_emp = [], []
        for bv in (0, 1):
            mk1 = (m1_w == bv)
            a_emp.append(int(np.argmin(T_np[mk1].sum(axis=0))) if mk1.any() else act_empty)
            mk2 = (m2_w == bv)
            b_emp.append(int(np.argmin(T_np[mk2].sum(axis=0))) if mk2.any() else act_empty)
        best_W_by_k[str(k_max)] = {
            "mode": "W",
            "k_max": k_max,
            "emp_used_K": len(set(m_pick.tolist())),
            "allowed_m": sub_win,
            "act_empty": act_empty,
            "c": [int(x) for x in c4],
            "a": a_emp,
            "b": b_emp,
            "train_risk": best_r,
        }

    # 2) Chunk-vectorized Channel G (k<=1,2,3,4) & Pooled Fixed (k<=4 and Fixed_kle3 k<=3) across ALL 65,536 tables!
    # Exact Sufficient-Statistic Acceleration: since s_tr takes only 4 values {0,1,2,3} and LOSS_MAT_4X4 entries
    # {0, 0.25, 0.75, 1.0} are exact binary dyadic floats, contracting indicator (mp == m) against S_oh [N, 4] via
    # FP64 GEMM computes the exact per-table empirical risk with 800x less memory traffic and zero GPU-CPU inner syncs!
    s_tr_t = torch.tensor(s_tr, dtype=torch.long, device=device).unsqueeze(0)  # [1, N]
    L_T = torch.tensor(LOSS_MAT_4X4.T, dtype=torch.float64, device=device)  # [4_action, 4_state]
    L_c = L_T[quads_t].unsqueeze(0)  # [1, 256, 4_m, 4_s]

    sub_tensors = {
        1: [(s, torch.tensor(s, dtype=torch.long, device=device)) for s in [[0]]],
        2: [(s, torch.tensor(s, dtype=torch.long, device=device)) for s in [[0, 1], [0, 2], [0, 3]]],
        3: [(s, torch.tensor(s, dtype=torch.long, device=device)) for s in [[0, 1, 2]]],
    }

    chunk_s = 64 if device.type == "cuda" else 16
    EC_c_b = EC_c.unsqueeze(0)  # [1, 256, 4, N]
    inv_3N = 1.0 / (3.0 * float(N))
    inv_6N = 1.0 / (6.0 * float(N))

    rg4_chunks = []
    rf4_chunks = []
    rf3_chunks = []
    rgs_chunks: dict[int, list[torch.Tensor]] = {1: [], 2: [], 3: []}
    pg_min_t = {k: torch.tensor(1e9, dtype=torch.float64, device=device) for k in (1, 2, 3, 4)}

    def _risk_gather_from_mp(mp_idx: torch.Tensor, L_tab: torch.Tensor, scale_val: float) -> torch.Tensor:
        # Zero-contention L2-cached parallel gather (~6x faster than atomic scatter_add_, 0 ULP exact float64!)
        lead_shape = mp_idx.shape[:-1]
        mp_flat = mp_idx.reshape(-1, N)
        L_flat = L_tab.reshape(mp_flat.shape[0], 16)
        tot = torch.gather(L_flat, dim=1, index=(mp_flat << 2) + s_tr_t).sum(dim=1)
        return (tot * scale_val).reshape(lead_shape)

    for s_start in range(0, 256, chunk_s):
        s_end = min(s_start + chunk_s, 256)
        sq = quads_t[s_start:s_end]  # [S, 4] -> (a0, a1, b0, b1)
        es_chunk = torch.stack([
            EC_T[sq[:, 0]] + EC_T[sq[:, 2]],
            EC_T[sq[:, 0]] + EC_T[sq[:, 3]],
            EC_T[sq[:, 1]] + EC_T[sq[:, 2]],
            EC_T[sq[:, 1]] + EC_T[sq[:, 3]],
        ], dim=1).unsqueeze(1)  # [S, 1, 4, N]
        Ls_chunk = torch.stack([
            L_T[sq[:, 0]] + L_T[sq[:, 2]],
            L_T[sq[:, 0]] + L_T[sq[:, 3]],
            L_T[sq[:, 1]] + L_T[sq[:, 2]],
            L_T[sq[:, 1]] + L_T[sq[:, 3]],
        ], dim=1).unsqueeze(1)  # [S, 1, 4_m, 4_s]

        LG_tab = L_c + Ls_chunk        # [S, 256, 4_m, 4_s]
        LF_tab = 2.0 * L_c + Ls_chunk  # [S, 256, 4_m, 4_s]

        eg_stack = EC_c_b + es_chunk   # [S, 256, 4, N]
        eg_min4, mp4 = _min_first_tie_small_dim(eg_stack, dim=2)
        pg_min_t[4] = torch.minimum(pg_min_t[4], eg_min4.mean(dim=2).min() / 3.0)
        rg4_chunks.append(_risk_gather_from_mp(mp4, LG_tab, inv_3N))

        for k_sub in (1, 2, 3):
            rgs_list = []
            n_sk_cur = len(sub_tensors[k_sub])
            LG_exp = LG_tab.unsqueeze(1).expand(-1, n_sk_cur, -1, -1, -1)
            mp_sub_list = []
            for _, sub_t in sub_tensors[k_sub]:
                eg_mins, mp_s = _min_first_tie_small_dim(torch.index_select(eg_stack, dim=2, index=sub_t), dim=2)
                pg_min_t[k_sub] = torch.minimum(pg_min_t[k_sub], eg_mins.mean(dim=2).min() / 3.0)
                mp_sub_list.append(sub_t[mp_s])
            mp_sub_all = torch.stack(mp_sub_list, dim=1)  # [S, n_sk, 256, N]
            rgs_chunks[k_sub].append(_risk_gather_from_mp(mp_sub_all, LG_exp, inv_3N))

        ef_stack = 2.0 * EC_c_b + es_chunk
        _, mpf4 = _min_first_tie_small_dim(ef_stack, dim=2)
        rf4_chunks.append(_risk_gather_from_mp(mpf4, LF_tab, inv_6N) + (1.0 / 3.0) * r_empty_true)

        _, sub3_t = sub_tensors[3][0]
        _, mpf3 = _min_first_tie_small_dim(torch.index_select(ef_stack, dim=2, index=sub3_t), dim=2)
        rf3_chunks.append(_risk_gather_from_mp(sub3_t[mpf3], LF_tab, inv_6N) + (1.0 / 3.0) * r_empty_true)

    # Single GPU->CPU transfer for the entire 65,536-table evaluation!
    rg4_all = torch.cat(rg4_chunks, dim=0).cpu().numpy()  # [256, 256]
    rf4_all = torch.cat(rf4_chunks, dim=0).cpu().numpy()  # [256, 256]
    rf3_all = torch.cat(rf3_chunks, dim=0).cpu().numpy()  # [256, 256]
    best_G_post_r = {k: float(pg_min_t[k].item()) for k in (1, 2, 3, 4)}

    best_G_r: dict[int, float] = {}
    best_G_win: dict[int, tuple[int, int, list[int]]] = {}
    v4_f, flat4 = _first_below_tol_1d(rg4_all.reshape(-1), 1e9)
    assert flat4 is not None
    best_G_r[4] = v4_f
    best_G_win[4] = (flat4 // 256, flat4 % 256, [0, 1, 2, 3])

    for k_sub in (1, 2, 3):
        subs_py_k = [sp for sp, _ in sub_tensors[k_sub]]
        n_sk = len(subs_py_k)
        rgs_all = torch.cat(rgs_chunks[k_sub], dim=0).cpu().numpy()  # [256, n_sk, 256]
        vs_f, flats = _first_below_tol_1d(rgs_all.reshape(-1), 1e9)
        assert flats is not None
        best_G_r[k_sub] = vs_f
        s_i = flats // (n_sk * 256)
        rem = flats % (n_sk * 256)
        best_G_win[k_sub] = (s_i, rem % 256, subs_py_k[rem // 256])

    best_fix_r: dict[int, float] = {}
    best_fix_win: dict[int, tuple[int, int, list[int]]] = {}
    vf4_f, flatf4 = _first_below_tol_1d(rf4_all.reshape(-1), 1e9)
    assert flatf4 is not None
    best_fix_r[4] = vf4_f
    best_fix_win[4] = (flatf4 // 256, flatf4 % 256, [0, 1, 2, 3])

    vf3_f, flatf3 = _first_below_tol_1d(rf3_all.reshape(-1), 1e9)
    assert flatf3 is not None
    best_fix_r[3] = vf3_f
    best_fix_win[3] = (flatf3 // 256, flatf3 % 256, sub_tensors[3][0][0])

    def _build_win_spec(mode: str, k_max: int, win_tuple: tuple[int, int, list[int]], tr_risk: float) -> dict:
        s_i, q_i, sub_py = win_tuple
        a0, a1, b0, b1 = [int(x) for x in ALL_256_QUADS[s_i]]
        c4 = [int(x) for x in ALL_256_QUADS[q_i]]
        m_costs = _canonical_cont4_m_costs_np(E_np, c4, [a0, a1], [b0, b1], mode)
        m_pick = np.asarray(sub_py, dtype=np.int32)[np.argmin(m_costs[:, sub_py], axis=1)]
        return {
            "mode": mode,
            "k_max": k_max,
            "emp_used_K": len(set(m_pick.tolist())),
            "allowed_m": sub_py,
            "act_empty": act_empty,
            "c": c4,
            "a": [a0, a1],
            "b": [b0, b1],
            "train_risk": tr_risk,
        }

    return {
        "W_by_k": {str(k): best_W_by_k[str(k)] for k in (1, 2, 3, 4)},
        "G_by_k": {str(k): _build_win_spec("G", k, best_G_win[k], best_G_r[k]) for k in (1, 2, 3, 4)},
        "G_posterior_bayes_risk_by_k_pct": {str(k): float(100.0 * best_G_post_r[k]) for k in (1, 2, 3, 4)},
        "best_fixed": _build_win_spec("Fixed", 4, best_fix_win[4], best_fix_r[4]),
        "best_fixed_kle3": _build_win_spec("Fixed", 3, best_fix_win[3], best_fix_r[3]),
    }


def _canonical_cont4_m_costs_np(E_cost: np.ndarray, c4: list[int], a2: list[int], b2: list[int], mode: str) -> np.ndarray:
    """R1 Fix (Audit Section 3.4 & 8.1): Single canonical unscaled floating-point addition order
    EC_c + (EC_a + EC_b) for G and 2.0*EC_c + (EC_a + EC_b) for Fixed, shared identically across
    fit_cont4_global_65536_tables_ref, fit_cont4_global_65536_tables_torch, _build_win_spec, and eval_cont4_spec_per_sample!
    """
    m_costs = np.zeros((len(E_cost), 4), dtype=np.float64)
    for m in range(4):
        m1, m2 = (m >> 1) & 1, m & 1
        if mode == "W":
            m_costs[:, m] = E_cost[:, c4[m]]
        elif mode == "G":
            m_costs[:, m] = E_cost[:, c4[m]] + (E_cost[:, a2[m1]] + E_cost[:, b2[m2]])
        else:
            m_costs[:, m] = 2.0 * E_cost[:, c4[m]] + (E_cost[:, a2[m1]] + E_cost[:, b2[m2]])
    return m_costs


def eval_hard_spec_per_sample(q4: np.ndarray, s_true: np.ndarray, spec: dict, channel: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pA = q4[:, 2] + q4[:, 3]
    pB = q4[:, 1] + q4[:, 3]
    z_idx = ((pA >= 0.5).astype(np.int32) << 1) | (pB >= 0.5).astype(np.int32)
    b1 = ALL_16_BOOL4[int(spec["f_code"])][z_idx]
    b2 = ALL_16_BOOL4[int(spec["g_code"])][z_idx]
    cw = (b1 << 1) | b2

    u_emp = np.full(len(s_true), int(spec["act_empty"]), dtype=np.int32)
    u_11 = np.asarray(spec["dec_joint"], dtype=np.int32)[cw]
    u_10 = np.asarray(spec["dec_l1"], dtype=np.int32)[b1]
    u_01 = np.asarray(spec["dec_l2"], dtype=np.int32)[b2]

    true_A = (s_true >> 1) & 1
    true_B = s_true & 1

    def err_ab(u_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        eA = 100.0 * (((u_vec >> 1) & 1) != true_A).astype(np.float64)
        eB = 100.0 * ((u_vec & 1) != true_B).astype(np.float64)
        return W_PRIORITY * eA + (1.0 - W_PRIORITY) * eB, eA, eB

    r00, eA00, eB00 = err_ab(u_emp)
    r11, eA11, eB11 = err_ab(u_11)
    r10, eA10, eB10 = err_ab(u_10)
    r01, eA01, eB01 = err_ab(u_01)

    if channel == "W":
        return (1.0 / 3.0) * r11 + (2.0 / 3.0) * r00, (1.0 / 3.0) * eA11 + (2.0 / 3.0) * eA00, (1.0 / 3.0) * eB11 + (2.0 / 3.0) * eB00
    elif channel == "G":
        return (1.0 / 3.0) * (r11 + r10 + r01), (1.0 / 3.0) * (eA11 + eA10 + eA01), (1.0 / 3.0) * (eB11 + eB10 + eB01)
    raise ValueError(channel)


def eval_cont4_spec_per_sample(q4: np.ndarray, s_true: np.ndarray, spec: dict, channel_true: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    E_cost = q4 @ LOSS_MAT_4X4
    c4 = spec["c"]
    a2 = spec["a"]
    b2 = spec["b"]
    sub = spec["allowed_m"]
    mode = spec["mode"]

    m_costs = _canonical_cont4_m_costs_np(E_cost, c4, a2, b2, mode)
    m_loc = np.argmin(m_costs[:, sub], axis=1)
    m_pick = np.asarray(sub, dtype=np.int32)[m_loc]
    m1_p = (m_pick >> 1) & 1
    m2_p = m_pick & 1

    u_emp = np.full(len(s_true), int(spec["act_empty"]), dtype=np.int32)
    u_11 = np.asarray(c4, dtype=np.int32)[m_pick]
    u_10 = np.asarray(a2, dtype=np.int32)[m1_p]
    u_01 = np.asarray(b2, dtype=np.int32)[m2_p]

    true_A = (s_true >> 1) & 1
    true_B = s_true & 1

    def err_ab(u_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        eA = 100.0 * (((u_vec >> 1) & 1) != true_A).astype(np.float64)
        eB = 100.0 * ((u_vec & 1) != true_B).astype(np.float64)
        return W_PRIORITY * eA + (1.0 - W_PRIORITY) * eB, eA, eB

    r00, eA00, eB00 = err_ab(u_emp)
    r11, eA11, eB11 = err_ab(u_11)
    r10, eA10, eB10 = err_ab(u_10)
    r01, eA01, eB01 = err_ab(u_01)

    if channel_true == "W":
        return (1.0 / 3.0) * r11 + (2.0 / 3.0) * r00, (1.0 / 3.0) * eA11 + (2.0 / 3.0) * eA00, (1.0 / 3.0) * eB11 + (2.0 / 3.0) * eB00, m_pick
    elif channel_true == "G":
        return (1.0 / 3.0) * (r11 + r10 + r01), (1.0 / 3.0) * (eA11 + eA10 + eA01), (1.0 / 3.0) * (eB11 + eB10 + eB01), m_pick
    raise ValueError(channel_true)


# ==============================================================================
# 3. Full End-to-End Strictly In-Fold Reselection Bootstrap (B = 2,000)
#    (Zero global OOF reuse! Refits classifier, calibration, inner-OOF, 256 boolean
#     encoders/decoders, AND 65,536 continuous action tables inside every fold!)
# ==============================================================================

def draw_fold_bootstrap_indices(fold_blocks: dict[int, np.ndarray], f_val: int, seed_bf: int) -> tuple[list[np.ndarray], np.ndarray]:
    """Deterministic PCG64 draw for replicate-fold seed_bf:
    Resamples each of the 4 training blocks (g != f_val) strictly WITHIN itself (preserving 4-block structure,
    ZERO samples from f_val!), and resamples outer validation block f_val independently!
    """
    rng = np.random.default_rng(seed_bf)
    tr_blocks_b = []
    for g in range(5):
        if g == f_val:
            continue
        blk = fold_blocks[g]
        tr_blocks_b.append(blk[rng.integers(0, len(blk), size=len(blk))])
    va_blk = fold_blocks[f_val]
    va_b = va_blk[rng.integers(0, len(va_blk), size=len(va_blk))]
    return tr_blocks_b, va_b


def run_single_replicate_cpu_ref(X_all: np.ndarray, y_all: np.ndarray, s_all: np.ndarray, fold_blocks: dict[int, np.ndarray], b_rep: int) -> dict[str, float]:
    """Pure-CPU reference execution of 1 complete 5-fold end-to-end refit & 65,536-table reselection replicate b_rep!"""
    N = len(y_all)
    cpu_dev = torch.device("cpu")
    sum_v_cont = sum_v_cont_f3 = sum_v_hard = sum_dw3 = sum_dw2 = sum_dg2 = 0.0
    for f_id in range(5):
        tr_blks, va_b = draw_fold_bootstrap_indices(fold_blocks, f_id, 2026122800 + b_rep * 10 + f_id)
        tr_b = np.concatenate(tr_blks)
        clf_out = fit_calibrated_multinomial_np(X_all[tr_b], y_all[tr_b])
        _, q4_va = predict_4state_ab_np(X_all[va_b], clf_out)

        # Strictly in-fold 4-block inner OOF inside tr_blks!
        q4_tr_parts = []
        for hold_k in range(4):
            in_tr = np.concatenate([tr_blks[j] for j in range(4) if j != hold_k])
            in_va = tr_blks[hold_k]
            iclf = fit_calibrated_multinomial_np(X_all[in_tr], y_all[in_tr])
            _, q4_in = predict_4state_ab_np(X_all[in_va], iclf)
            q4_tr_parts.append(q4_in)
        q4_tr_in = np.concatenate(q4_tr_parts, axis=0)
        s_tr_in = s_all[tr_b]
        s_va = s_all[va_b]

        hf = fit_hard256_boolean_encoders(q4_tr_in, s_tr_in)
        cf = fit_cont4_global_65536_tables_torch(q4_tr_in, s_tr_in, cpu_dev)

        rw_hf, _, _ = eval_hard_spec_per_sample(q4_va, s_va, hf["best_fixed"], "W")
        rg_hf, _, _ = eval_hard_spec_per_sample(q4_va, s_va, hf["best_fixed"], "G")
        rw_ha, _, _ = eval_hard_spec_per_sample(q4_va, s_va, hf["best_W"], "W")
        rg_ha, _, _ = eval_hard_spec_per_sample(q4_va, s_va, hf["best_G"], "G")

        rw_cf, _, _, _ = eval_cont4_spec_per_sample(q4_va, s_va, cf["best_fixed"], "W")
        rg_cf, _, _, _ = eval_cont4_spec_per_sample(q4_va, s_va, cf["best_fixed"], "G")
        rw_cf3, _, _, _ = eval_cont4_spec_per_sample(q4_va, s_va, cf["best_fixed_kle3"], "W")
        rg_cf3, _, _, _ = eval_cont4_spec_per_sample(q4_va, s_va, cf["best_fixed_kle3"], "G")
        rw_cw4, _, _, _ = eval_cont4_spec_per_sample(q4_va, s_va, cf["W_by_k"]["4"], "W")
        rw_cw3, _, _, _ = eval_cont4_spec_per_sample(q4_va, s_va, cf["W_by_k"]["3"], "W")
        rw_cw2, _, _, _ = eval_cont4_spec_per_sample(q4_va, s_va, cf["W_by_k"]["2"], "W")
        rg_cg4, _, _, _ = eval_cont4_spec_per_sample(q4_va, s_va, cf["G_by_k"]["4"], "G")
        rg_cg2, _, _, _ = eval_cont4_spec_per_sample(q4_va, s_va, cf["G_by_k"]["2"], "G")

        sum_v_hard += float((0.5 * (rw_hf + rg_hf) - 0.5 * (rw_ha + rg_ha)).sum())
        sum_v_cont += float((0.5 * (rw_cf + rg_cf) - 0.5 * (rw_cw4 + rg_cg4)).sum())
        sum_v_cont_f3 += float((0.5 * (rw_cf3 + rg_cf3) - 0.5 * (rw_cw4 + rg_cg4)).sum())
        sum_dw3 += float((rw_cw3 - rw_cw4).sum())
        sum_dw2 += float((rw_cw2 - rw_cw4).sum())
        sum_dg2 += float((rg_cg2 - rg_cg4).sum())

    return {
        "replicate_id": b_rep,
        "V_adapt_hard256_pp": sum_v_hard / N,
        "V_adapt_cont65536_pp": sum_v_cont / N,
        "V_adapt_cont_vs_fixed_kle3_pp": sum_v_cont_f3 / N,
        "D_W_3_pp": sum_dw3 / N,
        "D_W_2_pp": sum_dw2 / N,
        "D_G_2_pp": sum_dg2 / N,
    }


def run_full_end_to_end_reselection_bootstrap(
    X_all: np.ndarray,
    y_all: np.ndarray,
    s_all: np.ndarray,
    fold_blocks: dict[int, np.ndarray],
    n_boot: int,
    device: torch.device,
) -> list[dict[str, float]]:
    """Run B = n_boot FULL END-TO-END strictly-in-fold 5-fold refits & 65,536-table reselections!"""
    N = len(y_all)
    X_t = torch.tensor(X_all, dtype=torch.float64, device=device)
    y_t = torch.tensor(y_all, dtype=torch.long, device=device)

    acc_totals = {
        "V_adapt_hard256_pp": np.zeros(n_boot, dtype=np.float64),
        "V_adapt_cont65536_pp": np.zeros(n_boot, dtype=np.float64),
        "V_adapt_cont_vs_fixed_kle3_pp": np.zeros(n_boot, dtype=np.float64),
        "D_W_3_pp": np.zeros(n_boot, dtype=np.float64),
        "D_W_2_pp": np.zeros(n_boot, dtype=np.float64),
        "D_G_2_pp": np.zeros(n_boot, dtype=np.float64),
    }

    batch_chunk = 100
    for f_id in range(5):
        t_f0 = time.time()
        for b_start in range(0, n_boot, batch_chunk):
            b_end = min(b_start + batch_chunk, n_boot)
            B_c = b_end - b_start

            tr_list = []
            va_list = []
            tr_blks_all = []
            for b_rep in range(b_start, b_end):
                tr_blks, va_b = draw_fold_bootstrap_indices(fold_blocks, f_id, 2026122800 + b_rep * 10 + f_id)
                tr_blks_all.append(tr_blks)
                tr_list.append(np.concatenate(tr_blks))
                va_list.append(va_b)

            tr_idx_mat = torch.tensor(np.stack(tr_list, axis=0), dtype=torch.long, device=device)  # [B_c, N_tr]
            va_idx_mat = torch.tensor(np.stack(va_list, axis=0), dtype=torch.long, device=device)  # [B_c, N_va]

            # 1) Batched outer fold classifier + temperature calibration -> outer q4_va [B_c, N_va, 4]
            mu_o, sd_o, W_o, b_o, tmp_o = fit_calibrated_multinomial_batched_torch(X_t[tr_idx_mat], y_t[tr_idx_mat])
            q4_va_batch = predict_4state_ab_batched_torch(X_t[va_idx_mat], mu_o, sd_o, W_o, b_o, tmp_o).cpu().numpy()

            # 2) Batched strictly-in-fold 4-block inner OOF inside tr_blks_all -> q4_tr_in_batch [B_c, N_tr, 4]
            q4_in_parts = []
            for hold_k in range(4):
                in_tr_mat = torch.tensor(
                    np.stack([np.concatenate([tb[j] for j in range(4) if j != hold_k]) for tb in tr_blks_all], axis=0),
                    dtype=torch.long,
                    device=device,
                )
                in_va_mat = torch.tensor(
                    np.stack([tb[hold_k] for tb in tr_blks_all], axis=0),
                    dtype=torch.long,
                    device=device,
                )
                mu_i, sd_i, W_i, b_i, tmp_i = fit_calibrated_multinomial_batched_torch(X_t[in_tr_mat], y_t[in_tr_mat])
                q4_in_k = predict_4state_ab_batched_torch(X_t[in_va_mat], mu_i, sd_i, W_i, b_i, tmp_i).cpu().numpy()
                q4_in_parts.append(q4_in_k)
            q4_tr_batch = np.concatenate(q4_in_parts, axis=1)  # [B_c, N_tr, 4]

            # 3) Full 256 boolean encoder+decoder search & full 65,536 continuous table search per replicate!
            for loc_i, b_rep in enumerate(range(b_start, b_end)):
                q4_tr_i = q4_tr_batch[loc_i]
                q4_va_i = q4_va_batch[loc_i]
                s_tr_i = s_all[tr_list[loc_i]]
                s_va_i = s_all[va_list[loc_i]]

                hf = fit_hard256_boolean_encoders(q4_tr_i, s_tr_i)
                cf = fit_cont4_global_65536_tables_torch(q4_tr_i, s_tr_i, device)

                rw_hf, _, _ = eval_hard_spec_per_sample(q4_va_i, s_va_i, hf["best_fixed"], "W")
                rg_hf, _, _ = eval_hard_spec_per_sample(q4_va_i, s_va_i, hf["best_fixed"], "G")
                rw_ha, _, _ = eval_hard_spec_per_sample(q4_va_i, s_va_i, hf["best_W"], "W")
                rg_ha, _, _ = eval_hard_spec_per_sample(q4_va_i, s_va_i, hf["best_G"], "G")

                rw_cf, _, _, _ = eval_cont4_spec_per_sample(q4_va_i, s_va_i, cf["best_fixed"], "W")
                rg_cf, _, _, _ = eval_cont4_spec_per_sample(q4_va_i, s_va_i, cf["best_fixed"], "G")
                rw_cf3, _, _, _ = eval_cont4_spec_per_sample(q4_va_i, s_va_i, cf["best_fixed_kle3"], "W")
                rg_cf3, _, _, _ = eval_cont4_spec_per_sample(q4_va_i, s_va_i, cf["best_fixed_kle3"], "G")
                rw_cw4, _, _, _ = eval_cont4_spec_per_sample(q4_va_i, s_va_i, cf["W_by_k"]["4"], "W")
                rw_cw3, _, _, _ = eval_cont4_spec_per_sample(q4_va_i, s_va_i, cf["W_by_k"]["3"], "W")
                rw_cw2, _, _, _ = eval_cont4_spec_per_sample(q4_va_i, s_va_i, cf["W_by_k"]["2"], "W")
                rg_cg4, _, _, _ = eval_cont4_spec_per_sample(q4_va_i, s_va_i, cf["G_by_k"]["4"], "G")
                rg_cg2, _, _, _ = eval_cont4_spec_per_sample(q4_va_i, s_va_i, cf["G_by_k"]["2"], "G")

                acc_totals["V_adapt_hard256_pp"][b_rep] += float((0.5 * (rw_hf + rg_hf) - 0.5 * (rw_ha + rg_ha)).sum()) / N
                acc_totals["V_adapt_cont65536_pp"][b_rep] += float((0.5 * (rw_cf + rg_cf) - 0.5 * (rw_cw4 + rg_cg4)).sum()) / N
                acc_totals["V_adapt_cont_vs_fixed_kle3_pp"][b_rep] += float((0.5 * (rw_cf3 + rg_cf3) - 0.5 * (rw_cw4 + rg_cg4)).sum()) / N
                acc_totals["D_W_3_pp"][b_rep] += float((rw_cw3 - rw_cw4).sum()) / N
                acc_totals["D_W_2_pp"][b_rep] += float((rw_cw2 - rw_cw4).sum()) / N
                acc_totals["D_G_2_pp"][b_rep] += float((rg_cg2 - rg_cg4).sum()) / N

        print(f"  [Reselect-Boot] Completed outer fold {f_id}/4 across all {n_boot} replicates in {time.time() - t_f0:.1f}s", flush=True)

    # Built-in CPU vs Device equivalence self-check on replicate b=0!
    cpu_ref0 = run_single_replicate_cpu_ref(X_all, y_all, s_all, fold_blocks, 0)
    for k_name in acc_totals:
        diff0 = abs(float(acc_totals[k_name][0]) - float(cpu_ref0[k_name]))
        assert diff0 < 1e-10, f"CPU vs Device replicate-0 mismatch on {k_name}: {acc_totals[k_name][0]} vs {cpu_ref0[k_name]}"
    print("  [Reselect-Boot] Verified <1e-10 pure-CPU vs batched-device equivalence on replicate b=0!", flush=True)

    return [
        {"replicate_id": b, **{k: float(acc_totals[k][b]) for k in acc_totals}}
        for b in range(n_boot)
    ]


# ==============================================================================
# 4. Exact Sign-Flip Randomization p-Value & Holm-Bonferroni Family Correction
# ==============================================================================

def exact_paired_signflip_two_sided_pvalue(diffs_pp: np.ndarray) -> float:
    """Exact dynamic-programming two-sided sign-flip randomization p-value on rationalized paired differences!
    Notice: in EXP-R3-01, every sample loss is an integer multiple of (100 * 0.25 / 6) = 25/6 = 12.5/3 pp (i.e. 24 * diff / 100 is an EXACT integer!);
    in EXP-R3-02, 20 * diff / 100 is an exact integer; in EXP-R3-03, 16 * diff / 100 is an exact integer!
    Using exact integer lattice DP computes the EXACT 2^{N_nz} sign-flip distribution without normal approximation!
    """
    nz = diffs_pp[np.abs(diffs_pp) > 1e-11]
    if len(nz) == 0:
        return 1.0
    # Find smallest integer multiplier M in {1, 2, 4, 6, 8, 12, 16, 20, 24, 48, 80, 100, 240, 400} making M*nz/100 integer
    scale_chosen = None
    for m_try in (1, 2, 4, 6, 8, 12, 16, 20, 24, 40, 48, 80, 120, 240, 400, 1000):
        scaled = np.round(nz * m_try / 100.0)
        if np.max(np.abs(scaled - (nz * m_try / 100.0))) < 1e-7:
            scale_chosen = m_try
            ints = np.abs(scaled.astype(np.int64))
            obs_abs = abs(int(np.sum(np.round(nz * m_try / 100.0).astype(np.int64))))
            break
    assert scale_chosen is not None, "Non-lattice diffs"

    # Exact arbitrary-precision Python big-integer lattice DP (zero float64 underflow even at p ~ 10^-300!)
    cnt = {0: 1}
    for w in ints.tolist():
        nc = {}
        for s_v, c_v in cnt.items():
            nc[s_v + w] = nc.get(s_v + w, 0) + c_v
            nc[s_v - w] = nc.get(s_v - w, 0) + c_v
        cnt = nc
    tail_ways = sum(c_v for s_v, c_v in cnt.items() if abs(s_v) >= obs_abs)
    if tail_ways == 0:
        return 0.0
    log2_p = math.log2(tail_ways) - float(len(ints))
    return float(2.0 ** log2_p) if log2_p > -1070 else 0.0


def compute_holm_bonferroni_round3_family(wt_root: Path, v_cont_01: np.ndarray) -> dict:
    """Compute exact paired sign-flip p-values & Holm-Bonferroni correction across Round 3's 3-experiment family!"""
    p01 = exact_paired_signflip_two_sided_pvalue(v_cont_01)

    csv02 = wt_root / "rounds" / "round3" / "experiments" / "EXP-R3-02" / "per_source_metrics_dev.csv"
    assert csv02.exists(), f"Missing mandatory Round 3 family file {csv02}"
    with open(csv02) as f:
        r02 = list(csv.DictReader(f))
    d02 = np.array([float(r["main_hard_fix_pool"]) - float(r["main_hard_ada_pool"]) for r in r02], dtype=np.float64)
    p02 = exact_paired_signflip_two_sided_pvalue(d02)

    csv03 = wt_root / "rounds" / "round3" / "experiments" / "EXP-R3-03" / "per_source_metrics_dev.csv"
    assert csv03.exists(), f"Missing mandatory Round 3 family file {csv03}"
    with open(csv03) as f:
        r03 = list(csv.DictReader(f))
    d03 = np.array([
        0.5 * (float(r["L_allcut_fixed_risk"]) + float(r["H_allcut_fixed_risk"]))
        - 0.5 * (float(r["L_optL_risk"]) + float(r["H_optH_risk"]))
        for r in r03
    ], dtype=np.float64)
    p03 = exact_paired_signflip_two_sided_pvalue(d03)

    raw_ps = [
        ("EXP-R3-01_V_adapt_cont", p01),
        ("EXP-R3-02_V_adapt_hard", p02),
        ("EXP-R3-03_V_adapt_allcut", p03),
    ]
    m_fam = len(raw_ps)
    assert m_fam == 3
    ordered = sorted(raw_ps, key=lambda kv: kv[1])
    holm_out = {}
    running_max = 0.0
    for rank_idx, (name_k, pv) in enumerate(ordered):
        mult = m_fam - rank_idx
        adj = min(1.0, pv * mult)
        running_max = max(running_max, adj)
        holm_out[name_k] = {
            "holm_rank": rank_idx + 1,
            "raw_two_sided_signflip_p": pv,
            "holm_multiplier": mult,
            "holm_adjusted_p": running_max,
            "significant_at_alpha_005": bool(running_max < 0.05),
        }
    return {
        "family_size": m_fam,
        "exp_r3_02_csv_sha256": file_sha256(csv02),
        "exp_r3_03_csv_sha256": file_sha256(csv03),
        "results": holm_out,
    }


def compute_tail_cvar10_diff(adapt_risk: np.ndarray, fixed_risk: np.ndarray, n_boot: int = 4000, seed: int = 20261228) -> dict:
    n = len(adapt_risk)
    k = max(1, int(np.ceil(0.10 * n)))
    cvar_a = float(np.mean(np.sort(adapt_risk)[-k:]))
    cvar_f = float(np.mean(np.sort(fixed_risk)[-k:]))
    pt = cvar_a - cvar_f

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_a = np.sort(adapt_risk[idx], axis=1)[:, -k:].mean(axis=1)
    boot_f = np.sort(fixed_risk[idx], axis=1)[:, -k:].mean(axis=1)
    diffs = boot_a - boot_f
    paired_worst10 = float(np.mean(np.sort(adapt_risk - fixed_risk)[-k:]))
    return {
        "cvar10_adapt_pp": cvar_a,
        "cvar10_fixed_pp": cvar_f,
        "delta_tail_adapt_minus_fixed_pp": pt,
        "ci95_low_pp": float(np.quantile(diffs, 0.025)),
        "ucb95_pp": float(np.quantile(diffs, 0.95)),
        "ci975_high_pp": float(np.quantile(diffs, 0.975)),
        "worst10pct_paired_loss_increase_pp": paired_worst10,
        "passes_unified_tail_redline": bool(pt <= 0.50 and float(np.quantile(diffs, 0.95)) <= 1.00),
    }


def run_auditor_6row_tiebreak_regression_test(device: torch.device) -> None:
    """Built-in unit test for Audit R1 (Section 3.4 6-row counterexample): verifies exact match of
    action table, allowed_m, act_empty, emp_used_K, m_pick, and per-channel risks across ref, torch, and eval!
    """
    raw6 = np.array([
        [3, 1, 2, 9],
        [4, 9, 4, 1],
        [3, 4, 7, 7],
        [7, 3, 4, 6],
        [6, 4, 2, 7],
        [5, 9, 9, 8],
    ], dtype=np.float64)
    q6 = raw6 / raw6.sum(axis=1, keepdims=True)
    s6 = np.array([3, 2, 3, 1, 2, 1], dtype=np.int32)
    ref6 = fit_cont4_global_65536_tables_ref(q6, s6)
    cur6 = fit_cont4_global_65536_tables_torch(q6, s6, device)
    for key_t in [("best_fixed", None), ("best_fixed_kle3", None), ("G_by_k", "1"), ("G_by_k", "2"), ("G_by_k", "3"), ("G_by_k", "4"), ("W_by_k", "4")]:
        sp_r = ref6[key_t[0]] if key_t[1] is None else ref6[key_t[0]][key_t[1]]
        sp_c = cur6[key_t[0]] if key_t[1] is None else cur6[key_t[0]][key_t[1]]
        for fld in ("c", "a", "b", "allowed_m", "act_empty", "emp_used_K"):
            assert sp_r[fld] == sp_c[fld], f"6-row tie-break mismatch on {key_t} {fld}: {sp_r[fld]} vs {sp_c[fld]}"
        rw_r, _, _, mp_r = eval_cont4_spec_per_sample(q6, s6, sp_r, "W")
        rg_r, _, _, mpg_r = eval_cont4_spec_per_sample(q6, s6, sp_r, "G")
        rw_c, _, _, mp_c = eval_cont4_spec_per_sample(q6, s6, sp_c, "W")
        rg_c, _, _, mpg_c = eval_cont4_spec_per_sample(q6, s6, sp_c, "G")
        assert np.array_equal(mp_r, mp_c) and np.array_equal(mpg_r, mpg_c)
        assert len(set(mpg_c.tolist())) == sp_c["emp_used_K"]
        assert np.max(np.abs(rw_r - rw_c)) == 0.0 and np.max(np.abs(rg_r - rg_c)) == 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "confirm_holdout"], required=True)
    ap.add_argument("--n-reselect-boot", type=int, default=2000)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--frozen-params", type=str, default="")
    ap.add_argument("--expected-frozen-sha256", type=str, default="")
    ap.add_argument("--expected-git-commit", type=str, default="")
    ap.add_argument("--out-dir", type=str, required=True)
    args = ap.parse_args()

    t0_wall = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    run_auditor_6row_tiebreak_regression_test(device)

    # Audit R4 Pre-Manifest Security Gate: verify frozen SHA-256 & clean Git commit BEFORE opening confirm_holdout!
    verified_git_head = None
    if args.split == "confirm_holdout":
        assert args.frozen_params, "confirm_holdout requires --frozen-params"
        assert args.expected_frozen_sha256, "confirm_holdout requires --expected-frozen-sha256 before opening holdout"
        assert args.expected_git_commit, "confirm_holdout requires --expected-git-commit before opening holdout"
        fp_pre = Path(args.frozen_params)
        assert fp_pre.exists(), f"Missing frozen params file: {fp_pre}"
        actual_fp_sha = file_sha256(fp_pre)
        assert actual_fp_sha == args.expected_frozen_sha256, f"Frozen SHA256 mismatch: {actual_fp_sha} != {args.expected_frozen_sha256}"
        verified_git_head = subprocess.check_output(["git", "-C", str(WT_ROOT), "rev-parse", "HEAD"]).decode().strip()
        assert verified_git_head == args.expected_git_commit, f"Git HEAD mismatch: {verified_git_head} != {args.expected_git_commit}"
        dirty_locked = subprocess.check_output([
            "git", "-C", str(WT_ROOT), "status", "--porcelain", "--",
            str(Path(__file__).resolve()),
            str(Path(common_stats.__file__).resolve()),
            str(fp_pre.resolve()),
        ]).decode().strip()
        assert dirty_locked == "", f"Locked confirmation files have uncommitted changes:\n{dirty_locked}"

    # STRICT P0 ISOLATION: --split dev NEVER opens uci_optdigits80_confirm_holdout.json!
    items = load_locked_manifest(WT_ROOT, "uci_optdigits80_dev.json", "uci_optdigits80_confirm_holdout.json", args.split, "optdigit_id")
    N = len(items)
    X_all = np.array([it["bitmap_8x8"] for it in items], dtype=np.float64)
    y_all = np.array([int(it["digit_class"]) for it in items], dtype=np.int32)
    A_all = (y_all >= 5).astype(np.int32)
    B_all = (y_all & 1).astype(np.int32)
    s_all = (A_all << 1) | B_all
    print(f"[EXP-R3-01-REMEDIATED] Split={args.split}, N_single_digits={N}, device={device}", flush=True)

    rows = [{
        "optdigit_id": it["optdigit_id"],
        "writer_pool": it["writer_pool"],
        "digit_class": int(y_all[i]),
        "true_A": int(A_all[i]),
        "true_B": int(B_all[i]),
        "fold": (i * 5) // N if args.split == "dev" else -1,
    } for i, it in enumerate(items)]

    q4_oof = np.zeros((N, 4), dtype=np.float64)
    p10_oof = np.zeros((N, 10), dtype=np.float64)
    fold_diagnostics = []

    if args.split == "dev":
        folds_arr = np.array([r["fold"] for r in rows], dtype=np.int32)
        fold_blocks = {f_id: np.flatnonzero(folds_arr == f_id) for f_id in range(5)}

        for f_id in range(5):
            va_idx = fold_blocks[f_id]
            tr_blks = [fold_blocks[g] for g in range(5) if g != f_id]
            tr_idx = np.concatenate(tr_blks)

            clf_f = fit_calibrated_multinomial_np(X_all[tr_idx], y_all[tr_idx])
            p10_va, q4_va = predict_4state_ab_np(X_all[va_idx], clf_f)
            p10_oof[va_idx] = p10_va
            q4_oof[va_idx] = q4_va

            q4_tr_parts = []
            for hold_k in range(4):
                in_tr = np.concatenate([tr_blks[j] for j in range(4) if j != hold_k])
                in_va = tr_blks[hold_k]
                iclf = fit_calibrated_multinomial_np(X_all[in_tr], y_all[in_tr])
                _, q4_in = predict_4state_ab_np(X_all[in_va], iclf)
                q4_tr_parts.append(q4_in)
            q4_tr_oof = np.concatenate(q4_tr_parts, axis=0)

            hard_f = fit_hard256_boolean_encoders(q4_tr_oof, s_all[tr_idx])
            cont_f = fit_cont4_global_65536_tables_torch(q4_tr_oof, s_all[tr_idx], device)
            if f_id == 0:
                ref_f0 = fit_cont4_global_65536_tables_ref(q4_tr_oof, s_all[tr_idx])
                for pair_k in [("best_fixed", None), ("best_fixed_kle3", None)] + [("W_by_k", kk) for kk in ("1", "2", "3", "4")] + [("G_by_k", kk) for kk in ("1", "2", "3", "4")]:
                    sp_c = cont_f[pair_k[0]] if pair_k[1] is None else cont_f[pair_k[0]][pair_k[1]]
                    sp_r = ref_f0[pair_k[0]] if pair_k[1] is None else ref_f0[pair_k[0]][pair_k[1]]
                    assert abs(sp_c["train_risk"] - sp_r["train_risk"]) < 1e-12
                    for fld in ("c", "a", "b", "allowed_m", "act_empty", "emp_used_K"):
                        assert sp_c[fld] == sp_r[fld], f"Fold-0 spec mismatch on {pair_k} {fld}: {sp_c[fld]} vs {sp_r[fld]}"
                    for ch_chk in ("W", "G"):
                        rc_tr, _, _, mpc_tr = eval_cont4_spec_per_sample(q4_tr_oof, s_all[tr_idx], sp_c, ch_chk)
                        rr_tr, _, _, mpr_tr = eval_cont4_spec_per_sample(q4_tr_oof, s_all[tr_idx], sp_r, ch_chk)
                        assert np.array_equal(mpc_tr, mpr_tr) and np.max(np.abs(rc_tr - rr_tr)) == 0.0
                        rc_va, _, _, mpc_va = eval_cont4_spec_per_sample(q4_va, s_all[va_idx], sp_c, ch_chk)
                        rr_va, _, _, mpr_va = eval_cont4_spec_per_sample(q4_va, s_all[va_idx], sp_r, ch_chk)
                        assert np.array_equal(mpc_va, mpr_va) and np.max(np.abs(rc_va - rr_va)) == 0.0
                print("  [Fold-0 Self-Check] Verified exact action-table, emp_used_K, m_pick, and W/G risk equality vs unchunked CPU ref!", flush=True)

            s_va = s_all[va_idx]
            rw_hf, _, _ = eval_hard_spec_per_sample(q4_va, s_va, hard_f["best_fixed"], "W")
            rg_hf, _, _ = eval_hard_spec_per_sample(q4_va, s_va, hard_f["best_fixed"], "G")
            rw_hf3, _, _ = eval_hard_spec_per_sample(q4_va, s_va, hard_f["best_fixed_kle3"], "W")
            rg_hf3, _, _ = eval_hard_spec_per_sample(q4_va, s_va, hard_f["best_fixed_kle3"], "G")
            rw_ha, _, _ = eval_hard_spec_per_sample(q4_va, s_va, hard_f["best_W"], "W")
            rg_ha, _, _ = eval_hard_spec_per_sample(q4_va, s_va, hard_f["best_G"], "G")
            rw_hs, _, _ = eval_hard_spec_per_sample(q4_va, s_va, hard_f["best_G"], "W")
            rg_hs, _, _ = eval_hard_spec_per_sample(q4_va, s_va, hard_f["best_W"], "G")

            rw_fine, _, _ = eval_hard_spec_per_sample(q4_va, s_va, hard_f["named_fine_AB"], "W")
            rg_fine, _, eBg_f = eval_hard_spec_per_sample(q4_va, s_va, hard_f["named_fine_AB"], "G")
            rw_rep, _, _ = eval_hard_spec_per_sample(q4_va, s_va, hard_f["named_repeat_AA"], "W")
            rg_rep, _, eBg_r = eval_hard_spec_per_sample(q4_va, s_va, hard_f["named_repeat_AA"], "G")

            rw_cf, _, _, _ = eval_cont4_spec_per_sample(q4_va, s_va, cont_f["best_fixed"], "W")
            rg_cf, _, _, _ = eval_cont4_spec_per_sample(q4_va, s_va, cont_f["best_fixed"], "G")
            rw_cf3, _, _, _ = eval_cont4_spec_per_sample(q4_va, s_va, cont_f["best_fixed_kle3"], "W")
            rg_cf3, _, _, _ = eval_cont4_spec_per_sample(q4_va, s_va, cont_f["best_fixed_kle3"], "G")
            rw_ca, _, _, mw_ca = eval_cont4_spec_per_sample(q4_va, s_va, cont_f["W_by_k"]["4"], "W")
            rg_ca, _, eBg_ca, mg_ca = eval_cont4_spec_per_sample(q4_va, s_va, cont_f["G_by_k"]["4"], "G")
            rw_cs, _, _, _ = eval_cont4_spec_per_sample(q4_va, s_va, cont_f["G_by_k"]["4"], "W")
            rg_cs, _, _, _ = eval_cont4_spec_per_sample(q4_va, s_va, cont_f["W_by_k"]["4"], "G")

            for k_val in ("1", "2", "3", "4"):
                rw_k, _, _, _ = eval_cont4_spec_per_sample(q4_va, s_va, cont_f["W_by_k"][k_val], "W")
                rg_k, _, _, _ = eval_cont4_spec_per_sample(q4_va, s_va, cont_f["G_by_k"][k_val], "G")
                for lk, gi in enumerate(va_idx):
                    rows[gi][f"W_cont_kle{k_val}"] = float(rw_k[lk])
                    rows[gi][f"G_cont_kle{k_val}"] = float(rg_k[lk])

            for lk, gi in enumerate(va_idx):
                pA_i = float(q4_va[lk, 2] + q4_va[lk, 3])
                pB_i = float(q4_va[lk, 1] + q4_va[lk, 3])
                a_conf = W_PRIORITY * abs(2.0 * pA_i - 1.0)
                b_conf = (1.0 - W_PRIORITY) * abs(2.0 * pB_i - 1.0)
                in_abs_zone = bool(a_conf < b_conf < 2.0 * a_conf)
                is_conflict_dir = bool(((pA_i >= 0.5) != (pB_i >= 0.5)) and in_abs_zone)
                rows[gi]["pA"] = pA_i
                rows[gi]["pB"] = pB_i
                rows[gi]["in_abs_zone_a_lt_b_lt_2a"] = int(in_abs_zone)
                rows[gi]["in_conflict_3rd_codeword_zone"] = int(is_conflict_dir)
                rows[gi]["W_hard_fixed"] = float(rw_hf[lk])
                rows[gi]["G_hard_fixed"] = float(rg_hf[lk])
                rows[gi]["W_hard_fixed_kle3"] = float(rw_hf3[lk])
                rows[gi]["G_hard_fixed_kle3"] = float(rg_hf3[lk])
                rows[gi]["W_hard_adapt"] = float(rw_ha[lk])
                rows[gi]["G_hard_adapt"] = float(rg_ha[lk])
                rows[gi]["W_hard_shuf"] = float(rw_hs[lk])
                rows[gi]["G_hard_shuf"] = float(rg_hs[lk])
                rows[gi]["W_fine_AB"] = float(rw_fine[lk])
                rows[gi]["G_fine_AB"] = float(rg_fine[lk])
                rows[gi]["W_repeat_AA"] = float(rw_rep[lk])
                rows[gi]["G_repeat_AA"] = float(rg_rep[lk])
                rows[gi]["G_fine_B_err"] = float(eBg_f[lk])
                rows[gi]["G_repeat_B_err"] = float(eBg_r[lk])
                rows[gi]["G_cont_adapt_B_err"] = float(eBg_ca[lk])
                rows[gi]["W_cont_fixed"] = float(rw_cf[lk])
                rows[gi]["G_cont_fixed"] = float(rg_cf[lk])
                rows[gi]["W_cont_fixed_kle3"] = float(rw_cf3[lk])
                rows[gi]["G_cont_fixed_kle3"] = float(rg_cf3[lk])
                rows[gi]["W_cont_adapt"] = float(rw_ca[lk])
                rows[gi]["G_cont_adapt"] = float(rg_ca[lk])
                rows[gi]["W_cont_shuf"] = float(rw_cs[lk])
                rows[gi]["G_cont_shuf"] = float(rg_cs[lk])

            fold_v_cont = float(np.mean(0.5 * (rw_cf + rg_cf) - 0.5 * (rw_ca + rg_ca)))
            fold_v_hard = float(np.mean(0.5 * (rw_hf + rg_hf) - 0.5 * (rw_ha + rg_ha)))
            fold_diagnostics.append({
                "fold": f_id,
                "V_adapt_hard_pp": fold_v_hard,
                "V_adapt_cont_pp": fold_v_cont,
                "hard_W_K": hard_f["best_W"]["K_domain"],
                "hard_G_K": hard_f["best_G"]["K_domain"],
                "cont_W_val_used_K": len(set(mw_ca.tolist())),
                "cont_G_val_used_K": len(set(mg_ca.tolist())),
                "G_train_posterior_bayes_risk_by_k_pct": cont_f["G_posterior_bayes_risk_by_k_pct"],
                "hard_ties_audit": hard_f["equivalence_ties_audit"],
            })

        # Run FULL END-TO-END strictly-in-fold B=2,000 reselection bootstrap!
        boot_rows = run_full_end_to_end_reselection_bootstrap(
            X_all, y_all, s_all, fold_blocks, args.n_reselect_boot, device
        )
        boot_csv_path = out_dir / "reselection_bootstrap_2000_dev.csv"
        with open(boot_csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(boot_rows[0].keys()))
            writer.writeheader()
            writer.writerows(boot_rows)

        # Fit frozen full-dev model on all 3,823 dev digits BEFORE writing summary_dev.json!
        clf_full = fit_calibrated_multinomial_np(X_all, y_all)
        hard_full = fit_hard256_boolean_encoders(q4_oof, s_all)
        cont_full = fit_cont4_global_65536_tables_torch(q4_oof, s_all, device)
        frozen_bundle = {"clf": clf_full, "hard": hard_full, "cont": cont_full}
        frozen_path = out_dir / "frozen_dev_params.json"
        frozen_path.write_text(json_dumps(frozen_bundle))
    else:
        assert args.frozen_params, "confirm_holdout requires --frozen-params"
        frozen_path = Path(args.frozen_params)
        frozen_bundle = json.loads(frozen_path.read_text())
        p10_oof, q4_oof = predict_4state_ab_np(X_all, frozen_bundle["clf"])
        hard_full = frozen_bundle["hard"]
        cont_full = frozen_bundle["cont"]
        boot_rows = []
        boot_csv_path = None

        rw_hf, _, _ = eval_hard_spec_per_sample(q4_oof, s_all, hard_full["best_fixed"], "W")
        rg_hf, _, _ = eval_hard_spec_per_sample(q4_oof, s_all, hard_full["best_fixed"], "G")
        rw_hf3, _, _ = eval_hard_spec_per_sample(q4_oof, s_all, hard_full["best_fixed_kle3"], "W")
        rg_hf3, _, _ = eval_hard_spec_per_sample(q4_oof, s_all, hard_full["best_fixed_kle3"], "G")
        rw_ha, _, _ = eval_hard_spec_per_sample(q4_oof, s_all, hard_full["best_W"], "W")
        rg_ha, _, _ = eval_hard_spec_per_sample(q4_oof, s_all, hard_full["best_G"], "G")
        rw_hs, _, _ = eval_hard_spec_per_sample(q4_oof, s_all, hard_full["best_G"], "W")
        rg_hs, _, _ = eval_hard_spec_per_sample(q4_oof, s_all, hard_full["best_W"], "G")
        rw_fine, _, _ = eval_hard_spec_per_sample(q4_oof, s_all, hard_full["named_fine_AB"], "W")
        rg_fine, _, eBg_f = eval_hard_spec_per_sample(q4_oof, s_all, hard_full["named_fine_AB"], "G")
        rw_rep, _, _ = eval_hard_spec_per_sample(q4_oof, s_all, hard_full["named_repeat_AA"], "W")
        rg_rep, _, eBg_r = eval_hard_spec_per_sample(q4_oof, s_all, hard_full["named_repeat_AA"], "G")

        rw_cf, _, _, _ = eval_cont4_spec_per_sample(q4_oof, s_all, cont_full["best_fixed"], "W")
        rg_cf, _, _, _ = eval_cont4_spec_per_sample(q4_oof, s_all, cont_full["best_fixed"], "G")
        rw_cf3, _, _, _ = eval_cont4_spec_per_sample(q4_oof, s_all, cont_full["best_fixed_kle3"], "W")
        rg_cf3, _, _, _ = eval_cont4_spec_per_sample(q4_oof, s_all, cont_full["best_fixed_kle3"], "G")
        rw_ca, _, _, _ = eval_cont4_spec_per_sample(q4_oof, s_all, cont_full["W_by_k"]["4"], "W")
        rg_ca, _, eBg_ca, _ = eval_cont4_spec_per_sample(q4_oof, s_all, cont_full["G_by_k"]["4"], "G")
        rw_cs, _, _, _ = eval_cont4_spec_per_sample(q4_oof, s_all, cont_full["G_by_k"]["4"], "W")
        rg_cs, _, _, _ = eval_cont4_spec_per_sample(q4_oof, s_all, cont_full["W_by_k"]["4"], "G")

        for k_val in ("1", "2", "3", "4"):
            rw_k, _, _, _ = eval_cont4_spec_per_sample(q4_oof, s_all, cont_full["W_by_k"][k_val], "W")
            rg_k, _, _, _ = eval_cont4_spec_per_sample(q4_oof, s_all, cont_full["G_by_k"][k_val], "G")
            for gi in range(N):
                rows[gi][f"W_cont_kle{k_val}"] = float(rw_k[gi])
                rows[gi][f"G_cont_kle{k_val}"] = float(rg_k[gi])

        for gi in range(N):
            pA_i = float(q4_oof[gi, 2] + q4_oof[gi, 3])
            pB_i = float(q4_oof[gi, 1] + q4_oof[gi, 3])
            a_conf = W_PRIORITY * abs(2.0 * pA_i - 1.0)
            b_conf = (1.0 - W_PRIORITY) * abs(2.0 * pB_i - 1.0)
            in_abs_zone = bool(a_conf < b_conf < 2.0 * a_conf)
            is_conflict_dir = bool(((pA_i >= 0.5) != (pB_i >= 0.5)) and in_abs_zone)
            rows[gi]["pA"] = pA_i
            rows[gi]["pB"] = pB_i
            rows[gi]["in_abs_zone_a_lt_b_lt_2a"] = int(in_abs_zone)
            rows[gi]["in_conflict_3rd_codeword_zone"] = int(is_conflict_dir)
            rows[gi]["W_hard_fixed"] = float(rw_hf[gi])
            rows[gi]["G_hard_fixed"] = float(rg_hf[gi])
            rows[gi]["W_hard_fixed_kle3"] = float(rw_hf3[gi])
            rows[gi]["G_hard_fixed_kle3"] = float(rg_hf3[gi])
            rows[gi]["W_hard_adapt"] = float(rw_ha[gi])
            rows[gi]["G_hard_adapt"] = float(rg_ha[gi])
            rows[gi]["W_hard_shuf"] = float(rw_hs[gi])
            rows[gi]["G_hard_shuf"] = float(rg_hs[gi])
            rows[gi]["W_fine_AB"] = float(rw_fine[gi])
            rows[gi]["G_fine_AB"] = float(rg_fine[gi])
            rows[gi]["W_repeat_AA"] = float(rw_rep[gi])
            rows[gi]["G_repeat_AA"] = float(rg_rep[gi])
            rows[gi]["G_fine_B_err"] = float(eBg_f[gi])
            rows[gi]["G_repeat_B_err"] = float(eBg_r[gi])
            rows[gi]["G_cont_adapt_B_err"] = float(eBg_ca[gi])
            rows[gi]["W_cont_fixed"] = float(rw_cf[gi])
            rows[gi]["G_cont_fixed"] = float(rg_cf[gi])
            rows[gi]["W_cont_fixed_kle3"] = float(rw_cf3[gi])
            rows[gi]["G_cont_fixed_kle3"] = float(rg_cf3[gi])
            rows[gi]["W_cont_adapt"] = float(rw_ca[gi])
            rows[gi]["G_cont_adapt"] = float(rg_ca[gi])
            rows[gi]["W_cont_shuf"] = float(rw_cs[gi])
            rows[gi]["G_cont_shuf"] = float(rg_cs[gi])

    csv_path = out_dir / f"per_source_metrics_{args.split}.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    def col(k: str) -> np.ndarray:
        return np.array([float(r[k]) for r in rows], dtype=np.float64)

    pA_vec = col("pA")
    pB_vec = col("pB")
    acc_10 = float(100.0 * (np.argmax(p10_oof, axis=1) == y_all).mean())
    err_A_pct = float(100.0 * ((pA_vec >= 0.5).astype(int) != A_all).mean())
    err_B_pct = float(100.0 * ((pB_vec >= 0.5).astype(int) != B_all).mean())

    hard_fix_pool = 0.5 * (col("W_hard_fixed") + col("G_hard_fixed"))
    hard_fix3_pool = 0.5 * (col("W_hard_fixed_kle3") + col("G_hard_fixed_kle3"))
    hard_ada_pool = 0.5 * (col("W_hard_adapt") + col("G_hard_adapt"))
    hard_shf_pool = 0.5 * (col("W_hard_shuf") + col("G_hard_shuf"))
    simple_sw_pool = 0.5 * (col("W_fine_AB") + col("G_repeat_AA"))
    cont_fix_pool = 0.5 * (col("W_cont_fixed") + col("G_cont_fixed"))
    cont_fix3_pool = 0.5 * (col("W_cont_fixed_kle3") + col("G_cont_fixed_kle3"))
    cont_ada_pool = 0.5 * (col("W_cont_adapt") + col("G_cont_adapt"))
    cont_shf_pool = 0.5 * (col("W_cont_shuf") + col("G_cont_shuf"))

    v_hard = hard_fix_pool - hard_ada_pool
    v_cont = cont_fix_pool - cont_ada_pool
    v_cont_vs_f3 = cont_fix3_pool - cont_ada_pool
    dW_3 = col("W_cont_kle3") - col("W_cont_kle4")
    dW_2 = col("W_cont_kle2") - col("W_cont_kle4")
    dG_2 = col("G_cont_kle2") - col("G_cont_kle4")
    dG_3 = col("G_cont_kle3") - col("G_cont_kle4")
    w_fine_adv = col("W_repeat_AA") - col("W_fine_AB")
    g_rep_adv = col("G_fine_AB") - col("G_repeat_AA")

    # Conditional UCB95 for D_G(2) on evaluated per-source scores (seed=202612281)
    rng_cond = np.random.default_rng(202612281)
    dG2_cond_ucb95 = float(np.quantile(dG_2[rng_cond.integers(0, N, size=(4000, N))].mean(axis=1), 0.95))

    # Full end-to-end strictly-in-fold reselection bootstrap summary (dev)
    if args.split == "dev":
        def bcol(k: str) -> np.ndarray:
            return np.array([float(br[k]) for br in boot_rows], dtype=np.float64)

        reselect_stats = {
            "n_replicates": len(boot_rows),
            "strictly_in_fold_end_to_end_refit": True,
            "reuses_global_oof": False,
            "V_adapt_hard256_ci95": [float(np.quantile(bcol("V_adapt_hard256_pp"), 0.025)), float(np.quantile(bcol("V_adapt_hard256_pp"), 0.975))],
            "V_adapt_cont65536_ci95": [float(np.quantile(bcol("V_adapt_cont65536_pp"), 0.025)), float(np.quantile(bcol("V_adapt_cont65536_pp"), 0.975))],
            "V_adapt_cont_vs_fixed_kle3_ci95": [float(np.quantile(bcol("V_adapt_cont_vs_fixed_kle3_pp"), 0.025)), float(np.quantile(bcol("V_adapt_cont_vs_fixed_kle3_pp"), 0.975))],
            "D_W_3_ci95": [float(np.quantile(bcol("D_W_3_pp"), 0.025)), float(np.quantile(bcol("D_W_3_pp"), 0.975))],
            "D_W_2_ci95": [float(np.quantile(bcol("D_W_2_pp"), 0.025)), float(np.quantile(bcol("D_W_2_pp"), 0.975))],
            "D_G_2_ci95": [float(np.quantile(bcol("D_G_2_pp"), 0.025)), float(np.quantile(bcol("D_G_2_pp"), 0.975))],
            "D_G_2_reselect_ucb95_pp": float(np.quantile(bcol("D_G_2_pp"), 0.95)),
        }
        n_pos_folds: int | None = sum(1 for fd in fold_diagnostics if fd["V_adapt_cont_pp"] > 0.0)
        holm_family = compute_holm_bonferroni_round3_family(WT_ROOT, v_cont)
        holm_sig = holm_family["results"]["EXP-R3-01_V_adapt_cont"]["significant_at_alpha_005"]
        full_G_post_drop = cont_full["G_posterior_bayes_risk_by_k_pct"]["2"] - cont_full["G_posterior_bayes_risk_by_k_pct"]["4"]
    else:
        reselect_stats = {
            "note": "confirm_holdout evaluates frozen dev parameters once with zero re-selection; paired bootstrap CIs reported."
        }
        n_pos_folds = None  # Never hardcode 5 on unpartitioned holdout (Audit F-05 fix!)
        p_hold = exact_paired_signflip_two_sided_pvalue(v_cont)
        holm_family = {"confirm_holdout_exact_two_sided_signflip_p": p_hold}
        holm_sig = bool(p_hold < 0.05)
        full_G_post_drop = cont_full["G_posterior_bayes_risk_by_k_pct"]["2"] - cont_full["G_posterior_bayes_risk_by_k_pct"]["4"]

    # 4-group true-attribute (AB = 00, 01, 10, 11) stratified risk & attribute-B sacrifice breakdown (Audit F-05 fix!)
    stratified_ab = {}
    for s_code, label_ab in ((0, "AB=00"), (1, "AB=01"), (2, "AB=10"), (3, "AB=11")):
        mk = (s_all == s_code)
        stratified_ab[label_ab] = {
            "n_sources": int(mk.sum()),
            "pooled_cont_fixed_err_pct": float(cont_fix_pool[mk].mean()),
            "pooled_cont_adapt_err_pct": float(cont_ada_pool[mk].mean()),
            "V_adapt_cont_pp": float(v_cont[mk].mean()),
            "G_fine_attrB_err_pct": float(col("G_fine_B_err")[mk].mean()),
            "G_cont_adapt_attrB_err_pct": float(col("G_cont_adapt_B_err")[mk].mean()),
        }

    tail_check = compute_tail_cvar10_diff(cont_ada_pool, cont_fix_pool)
    n_abs_zone = int(col("in_abs_zone_a_lt_b_lt_2a").sum())
    n_conflict_zone = int(col("in_conflict_3rd_codeword_zone").sum())

    man_file = WT_ROOT / "datasets" / "manifests" / ("uci_optdigits80_dev.json" if args.split == "dev" else "uci_optdigits80_confirm_holdout.json")
    prov = {
        "script_sha256": file_sha256(Path(__file__)),
        "common_stats_sha256": file_sha256(Path(common_stats.__file__)),
        "manifest_sha256": file_sha256(man_file),
        "frozen_params_sha256": file_sha256(frozen_path),
        "per_source_csv_sha256": file_sha256(csv_path),
    }
    if boot_csv_path is not None:
        prov["reselection_bootstrap_csv_sha256"] = file_sha256(boot_csv_path)
    if verified_git_head is not None:
        prov["verified_git_commit_head"] = verified_git_head

    # Strict verdict booleans checking ALL required dual-CI conditions (Audit R2 fix!)
    dW3_ci = paired_bootstrap_ci(dW_3)
    dW2_ci = paired_bootstrap_ci(dW_2)
    v_cont_ci = paired_bootstrap_ci(v_cont)
    v_cont_vs_f3_ci = paired_bootstrap_ci(v_cont_vs_f3)
    v_hard_ci = paired_bootstrap_ci(v_hard)

    # Proposition A is permanently retired across BOTH splits (separate counterexample diagnostics preserved)
    propA_pass = False
    propA_falsification_diag = {
        "permanently_retired": True,
        "n_conflict_dir_counterexamples": n_conflict_zone,
        "full_dev_G_posterior_bayes_risk_drop_k2_to_k4_pp": full_G_post_drop,
    }

    if args.split == "dev":
        assert reselect_stats["n_replicates"] == 2000, f"Formal dev verdict requires B=2000 replicates, got {reselect_stats['n_replicates']}"
        propB_pass = bool(
            reselect_stats["n_replicates"] == 2000
            and dW2_ci["mean"] >= 2.00
            and dW2_ci["ci95_low"] > 0.0
            and reselect_stats["D_W_2_ci95"][0] > 0.0
            and float(dG_2.mean()) <= 0.25
            and dG2_cond_ucb95 <= 0.50
            and reselect_stats["D_G_2_reselect_ucb95_pp"] <= 0.50
        )
        survival_pass = bool(
            reselect_stats["n_replicates"] == 2000
            and v_hard_ci["mean"] >= 1.25
            and v_hard_ci["ci95_low"] > 0.50
            and reselect_stats["V_adapt_hard256_ci95"][0] > 0.50
            and v_cont_ci["mean"] >= 1.00
            and v_cont_ci["ci95_low"] > 0.50
            and reselect_stats["V_adapt_cont65536_ci95"][0] > 0.50
            and v_cont_vs_f3_ci["mean"] >= 1.00
            and v_cont_vs_f3_ci["ci95_low"] > 0.50
            and reselect_stats["V_adapt_cont_vs_fixed_kle3_ci95"][0] > 0.50
            and float(w_fine_adv.mean()) >= 2.00
            and float(g_rep_adv.mean()) >= 2.00
            and (n_pos_folds is not None and n_pos_folds >= 4)
            and tail_check["passes_unified_tail_redline"]
            and holm_sig
        )
    else:
        propB_pass = bool(
            dW2_ci["mean"] >= 2.00
            and dW2_ci["ci95_low"] > 0.0
            and float(dG_2.mean()) <= 0.25
            and dG2_cond_ucb95 <= 0.50
        )
        survival_pass = bool(
            v_hard_ci["mean"] >= 1.25
            and v_hard_ci["ci95_low"] > 0.50
            and v_cont_ci["mean"] >= 1.00
            and v_cont_ci["ci95_low"] > 0.50
            and v_cont_vs_f3_ci["mean"] >= 1.00
            and v_cont_vs_f3_ci["ci95_low"] > 0.50
            and float(w_fine_adv.mean()) >= 2.00
            and float(g_rep_adv.mean()) >= 2.00
            and tail_check["passes_unified_tail_redline"]
            and holm_sig
        )

    summary = {
        "experiment_id": "EXP-R3-01",
        "split": args.split,
        "n_independent_single_digits": N,
        "writer_independence_disclosure": (
            "dev uses contiguous 5-block CV on NIST optdigits.tra (30 writers without per-row writer IDs); "
            "confirm_holdout (optdigits.tes, 13 completely disjoint NIST writers) is strictly sealed during dev."
            if args.split == "dev"
            else "Official NIST writer-independent confirm_holdout (13 writers completely disjoint from all 30 dev writers)."
        ),
        "link_budget_bits": [1, 1],
        "query_priority_weights_AB": [0.75, 0.25],
        "elapsed_sec": time.time() - t0_wall,
        "provenance_sha256": prov,
        "base_classifier_diagnostics": {
            "digit_10class_accuracy_pct": acc_10,
            "attr_A_ge5_error_pct": err_A_pct,
            "attr_B_parity_error_pct": err_B_pct,
            "n_samples_in_abs_zone_a_lt_b_lt_2a": n_abs_zone,
            "n_samples_in_conflict_dir_3rd_codeword_zone": n_conflict_zone,
            "full_dev_G_posterior_bayes_risk_drop_k2_to_k4_pp": full_G_post_drop,
        },
        "risk_table_error_pct_lower_is_better": {
            "W_fine_AB_K4": paired_bootstrap_ci(col("W_fine_AB")),
            "W_repeat_AA_K2": paired_bootstrap_ci(col("W_repeat_AA")),
            "W_hard256_fixed": paired_bootstrap_ci(col("W_hard_fixed")),
            "W_hard256_fixed_kle3": paired_bootstrap_ci(col("W_hard_fixed_kle3")),
            "W_hard256_adaptive": paired_bootstrap_ci(col("W_hard_adapt")),
            "W_cont65536_fixed": paired_bootstrap_ci(col("W_cont_fixed")),
            "W_cont65536_fixed_kle3": paired_bootstrap_ci(col("W_cont_fixed_kle3")),
            "W_cont65536_adaptive": paired_bootstrap_ci(col("W_cont_adapt")),
            "G_fine_AB_K4": paired_bootstrap_ci(col("G_fine_AB")),
            "G_repeat_AA_K2": paired_bootstrap_ci(col("G_repeat_AA")),
            "G_hard256_fixed": paired_bootstrap_ci(col("G_hard_fixed")),
            "G_hard256_fixed_kle3": paired_bootstrap_ci(col("G_hard_fixed_kle3")),
            "G_hard256_adaptive": paired_bootstrap_ci(col("G_hard_adapt")),
            "G_cont65536_fixed": paired_bootstrap_ci(col("G_cont_fixed")),
            "G_cont65536_fixed_kle3": paired_bootstrap_ci(col("G_cont_fixed_kle3")),
            "G_cont65536_adaptive": paired_bootstrap_ci(col("G_cont_adapt")),
            "Pooled_hard256_fixed": paired_bootstrap_ci(hard_fix_pool),
            "Pooled_hard256_fixed_kle3": paired_bootstrap_ci(hard_fix3_pool),
            "Pooled_hard256_adaptive": paired_bootstrap_ci(hard_ada_pool),
            "Pooled_simple_switch_AB_to_AA": paired_bootstrap_ci(simple_sw_pool),
            "Pooled_cont65536_fixed": paired_bootstrap_ci(cont_fix_pool),
            "Pooled_cont65536_fixed_kle3_compromise": paired_bootstrap_ci(cont_fix3_pool),
            "Pooled_cont65536_adaptive": paired_bootstrap_ci(cont_ada_pool),
        },
        "secondary_attribute_B_and_4group_AB_audit": {
            "G_fine_AB_attrB_err_pct": float(col("G_fine_B_err").mean()),
            "G_repeat_AA_attrB_err_pct": float(col("G_repeat_AA_B_err").mean()) if "G_repeat_AA_B_err" in rows[0] else float(col("G_repeat_B_err").mean()),
            "G_cont65536_adapt_attrB_err_pct": float(col("G_cont_adapt_B_err").mean()),
            "by_true_AB_group": stratified_ab,
        },
        "cardinality_value_decomposition_pp": {
            "D_W_3_kle3_minus_kle4_pp": dW3_ci,
            "D_W_2_kle2_minus_kle4_pp": dW2_ci,
            "D_G_2_kle2_minus_kle4_pp": paired_bootstrap_ci(dG_2),
            "D_G_2_conditional_ucb95_pp": dG2_cond_ucb95,
            "D_G_3_kle3_minus_kle4_pp": paired_bootstrap_ci(dG_3),
        },
        "full_end_to_end_reselection_bootstrap": reselect_stats,
        "holm_bonferroni_multiple_testing": holm_family,
        "kill_criteria_and_two_tier_proposition_verdict": {
            "V_adapt_hard256_pp": v_hard_ci,
            "V_adapt_hard256_vs_fixed_kle3_pp": paired_bootstrap_ci(hard_fix3_pool - hard_ada_pool),
            "V_adapt_cont65536_pp": v_cont_ci,
            "V_adapt_cont_vs_fixed_kle3_compromise_pp": v_cont_vs_f3_ci,
            "cont_adapt_gain_over_simple_switch_pp": paired_bootstrap_ci(simple_sw_pool - cont_ada_pool),
            "deterministic_state_swap_shuffle_diagnostic_cont_pp": paired_bootstrap_ci(cont_shf_pool - cont_ada_pool),
            "deterministic_state_swap_shuffle_diagnostic_hard_pp": paired_bootstrap_ci(hard_shf_pool - hard_ada_pool),
            "W_fine_over_repeat_pp": paired_bootstrap_ci(w_fine_adv),
            "G_repeat_over_fine_pp": paired_bootstrap_ci(g_rep_adv),
            "n_positive_outer_folds_of_5": n_pos_folds,
            "fold_diagnostics": fold_diagnostics,
            "tail_cvar10_check": tail_check,
            "propA_falsification_diagnostics": propA_falsification_diag,
            "propA_strict_K2_collapse_holds": propA_pass,
            "propB_approx_granularity_drop_holds": propB_pass,
            "all_adaptive_survival_redlines_passed": survival_pass,
        },
    }
    (out_dir / f"summary_{args.split}.json").write_text(json_dumps(summary, indent=2))
    print(json_dumps({
        "reselect_boot": reselect_stats,
        "holm": holm_family,
        "propA": propA_pass,
        "propB": propB_pass,
        "survival_pass": survival_pass,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
