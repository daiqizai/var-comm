#!/usr/bin/env python3
"""R016-EXP1: 1D Dynamic Spectral Trajectory & 2-Template Mixture Assassins vs 2D Haar
on Untouched 2014-2019 NASA HEASARC Fermi GBM Gamma-Ray Burst Contingency Tables (DS-049).

Pre-registered architecture (rounds/R016/PREREGISTRATION_zh.md Section 1 & K01, K03..K08, K13..K18):
  - Closed 48 B and 96 B byte frames (8 B header 0xB7 + CRC-16/CCITT-FALSE).
  - Byte-identical quantized marginals (r_tilde in Delta_32, c_tilde in Delta_8) across all G0..G7:
      * 48 B = 8 B hdr + 2 B fp16 log2(N) + 14 B (112 b) r_tilde + 8 B (64 b) c_tilde + 16 B (128 b) interaction
      * 96 B = 8 B hdr + 2 B fp16 log2(N) + 30 B (240 b) r_tilde + 16 B (128 b) c_tilde + 40 B (320 b) interaction
  - Common deterministic log-domain Sinkhorn / IPF matrix scaling reconstructor:
      P_H(t, e) = exp(a_t + b_e + H_{t,e}) in U(r_tilde, c_tilde)
  - 8 competing models G0..G7 (all fitted strictly on dev_train, bit-allocated by exact
    multiple-choice knapsack DP on dev_cal, evaluated once on dev_eval; 0400 holdout untouched
    unless every pre-registered unlock gate passes):
      G0: FixedMarginal_Independence (H = 0)
      G1: StaticGlobal_SpectralTilt (R013 1-scalar global linear time-energy tilt)
      G2: BgPlusFixedSource_2Template (Panel-1 physical background + mean-GRB confounding null)
      G3: Dynamic1D_HaarTilt_Rank1 (1D temporal Haar allocation on dominant spectral mode u * v1^T)
      G4: Dynamic_Rank2_LogInteraction (2-mode 1D temporal Haar allocation u1*v1^T + u2*v2^T)
      G5: Learned_2Template_PositiveMixture (2 learned soft/hard GRB spectral templates w_t mixture)
      G6: 2D_Haar_Interaction (R013 217-atom zero-marginal 2D Haar wavelet survivor)
      G7: Hybrid_Rank1_Plus_Sparse2D (Rank-1 dominant spectral mode + 186 orthogonal 2D Haar atoms)
  - Dual independent photon-level metrics:
      1. S_xdet_bits_per_photon on 2nd independent onboard-triggered NaI detector D_val
      2. S_thin_bits_per_photon on Binomial(0.5) independent photon thinning of D_tx
  - Layer-2 96 B equal-marginal correlated erasure (p=0.20, rho in {0.0, 0.5, 0.9}) and
    billed 9 B ACK/NACK feedback (43 + 9 + 44 = 96 B) vs full +9 B stateless refund envelope.
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import binascii
import csv
import datetime
import hashlib
import json
import math
import struct
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


HERE = Path(__file__).resolve().parent
ROUND_DIR = HERE.parent
RESULTS_DIR = HERE / "results"

MAGIC_EXP1 = 0xB7
MAGIC_FB = 0xF9

METHOD_NAMES = (
    "G0_FixedMarginal_Independence",
    "G1_StaticGlobal_SpectralTilt",
    "G2_BgPlusFixedSource_2Template",
    "G3_Dynamic1D_HaarTilt_Rank1",
    "G4_Dynamic_Rank2_LogInteraction",
    "G5_Learned_2Template_PositiveMixture",
    "G6_2D_Haar_Interaction",
    "G7_Hybrid_Rank1_Plus_Sparse2D",
)

BIT_OPTIONS = (0, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16)


# ---------------------------------------------------------------------------
# 1. CRC-16/CCITT-FALSE & Bitstream Packing (Zero Side-Channel Wire Format)
# ---------------------------------------------------------------------------
def _build_crc16_table() -> np.ndarray:
    tab = np.zeros(256, dtype=np.uint16)
    for i in range(256):
        crc = i << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
        tab[i] = crc
    return tab


CRC16_TABLE = _build_crc16_table()


def crc16_ccitt_false(data: bytes) -> int:
    """Exact CRC-16/CCITT-FALSE (poly=0x1021, init=0xFFFF) via C-speed stdlib binascii.crc_hqx."""
    return int(binascii.crc_hqx(data, 0xFFFF))


class CRCError(ValueError):
    pass


def pack_closed_frame(magic: int, method_id: int, budget_bytes: int, flags: int, payload: bytes) -> bytes:
    expected_payload = budget_bytes - 8
    if len(payload) != expected_payload:
        raise ValueError(f"Payload length {len(payload)} != {expected_payload} for budget {budget_bytes}")
    prefix = struct.pack(">BBBBH", magic, method_id, budget_bytes, flags, 0)
    crc = crc16_ccitt_false(prefix + payload)
    pkt = prefix + struct.pack(">H", crc) + payload
    if len(pkt) != budget_bytes:
        raise AssertionError("Packet length mismatch")
    return pkt


def unpack_closed_frame(pkt: bytes, expected_magic: int = MAGIC_EXP1) -> Tuple[int, int, int, bytes]:
    if len(pkt) < 8:
        raise CRCError("Truncated frame < 8 B")
    magic, method_id, budget_bytes, flags, _res, crc_wire = struct.unpack(">BBBBHH", pkt[:8])
    if magic != expected_magic or budget_bytes != len(pkt):
        raise CRCError("Header magic or length mismatch")
    prefix = pkt[:6]
    payload = pkt[8:]
    if crc16_ccitt_false(prefix + payload) != crc_wire:
        raise CRCError("CRC-16 mismatch")
    return method_id, budget_bytes, flags, payload


def pack_uint_bits(codes: List[int], widths: List[int], total_bits: int) -> bytes:
    if total_bits % 8 != 0:
        raise ValueError("total_bits must be byte-aligned")
    acc = 0
    used = 0
    for c, w in zip(codes, widths):
        if w <= 0:
            continue
        mask = (1 << w) - 1
        acc = (acc << w) | (int(c) & mask)
        used += w
    if used > total_bits:
        raise ValueError(f"Bit overflow: used {used} > {total_bits}")
    acc <<= total_bits - used
    return acc.to_bytes(total_bits // 8, byteorder="big")


def unpack_uint_bits(buf: bytes, widths: List[int], total_bits: int) -> List[int]:
    if len(buf) * 8 != total_bits:
        raise ValueError("Buffer bit length mismatch")
    val = int.from_bytes(buf, byteorder="big")
    used = sum(w for w in widths if w > 0)
    val >>= total_bits - used
    out_rev: List[int] = []
    for w in reversed(widths):
        if w <= 0:
            out_rev.append(0)
        else:
            out_rev.append(val & ((1 << w) - 1))
            val >>= w
    out_rev.reverse()
    return out_rev


# ---------------------------------------------------------------------------
# 2. Orthonormal 1D / 2D Zero-Sum Haar Bases & Deterministic Log-Sinkhorn IPF
# ---------------------------------------------------------------------------
def haar_1d_orthonormal(n: int) -> np.ndarray:
    """Return n x n orthonormal Haar matrix; column 0 is constant 1/sqrt(n),
    columns 1..n-1 are the n-1 zero-sum coarse-to-fine Haar wavelets.
    """
    cols = [np.ones(n, dtype=np.float64) / math.sqrt(n)]
    step = n
    while step > 1:
        half = step // 2
        scale = 1.0 / math.sqrt(step)
        for blk in range(0, n, step):
            v = np.zeros(n, dtype=np.float64)
            v[blk : blk + half] = scale
            v[blk + half : blk + step] = -scale
            cols.append(v)
        step = half
    mat = np.column_stack(cols)
    # Sanity check orthonormality
    if float(np.max(np.abs(mat.T @ mat - np.eye(n)))) > 1e-12:
        raise AssertionError("Haar basis not orthonormal")
    return mat


HAAR_T32 = haar_1d_orthonormal(32)          # 32 x 32 (col 0 constant, cols 1..31 zero-sum)
HAAR_T32_ZEROSUM = HAAR_T32[:, 1:]          # 32 x 31
HAAR_E8 = haar_1d_orthonormal(8)            # 8 x 8   (col 0 constant, cols 1..7 zero-sum)
HAAR_E8_ZEROSUM = HAAR_E8[:, 1:]            # 8 x 7

# Exact 217 = 31 x 7 orthonormal zero-row-sum, zero-col-sum 2D Haar atoms (shape 217 x 32 x 8)
ATOMS_2D_HAAR = np.einsum("ti,ej->ijte", HAAR_T32_ZEROSUM, HAAR_E8_ZEROSUM).reshape(217, 32, 8)


def double_center(mat: np.ndarray) -> np.ndarray:
    r_mean = mat.mean(axis=1, keepdims=True)
    c_mean = mat.mean(axis=0, keepdims=True)
    g_mean = mat.mean()
    return mat - r_mean - c_mean + g_mean


def empirical_log_interaction(table: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Jeffreys-smoothed double-centered log-interaction H_emp in R^{32 x 8}."""
    sm = table.astype(np.float64) + alpha
    return double_center(np.log(sm))


def log_sinkhorn_ipf(
    r_marg: np.ndarray,
    c_marg: np.ndarray,
    h_mat: np.ndarray,
    n_iter: int = 40,
) -> np.ndarray:
    """Deterministic log-domain Sinkhorn / IPF matrix scaling returning unique
    P_H(t,e) = exp(a_t + b_e + H_{t,e}) with row sums r_marg and col sums c_marg.
    """
    r_safe = np.maximum(r_marg, 1e-12)
    r_safe = r_safe / r_safe.sum()
    c_safe = np.maximum(c_marg, 1e-12)
    c_safe = c_safe / c_safe.sum()
    log_r = np.log(r_safe)
    log_c = np.log(c_safe)

    h_clean = np.clip(double_center(h_mat), -12.0, 12.0)
    b = np.zeros(8, dtype=np.float64)
    a = np.zeros(32, dtype=np.float64)

    for _ in range(n_iter):
        # Row scaling: logsumexp_e (H_{t,e} + b_e)
        m_row = h_clean + b[None, :]
        mx_r = np.max(m_row, axis=1)
        lse_r = mx_r + np.log(np.sum(np.exp(m_row - mx_r[:, None]), axis=1))
        a = log_r - lse_r

        # Col scaling: logsumexp_t (H_{t,e} + a_t)
        m_col = h_clean + a[:, None]
        mx_c = np.max(m_col, axis=0)
        lse_c = mx_c + np.log(np.sum(np.exp(m_col - mx_c[None, :]), axis=0))
        b = log_c - lse_c

    p = np.exp(a[:, None] + b[None, :] + h_clean)
    p = p / p.sum()
    return p


# ---------------------------------------------------------------------------
# 3. Uniform Clipped Scalar Quantizers & Exact Knapsack Bit Allocation
# ---------------------------------------------------------------------------
def fit_clipped_quantizer_stats(coeffs: np.ndarray, clip_sigma: float = 3.5) -> Tuple[np.ndarray, np.ndarray]:
    """Fit per-coordinate mean & full-support half-range on dev_train only."""
    mu = np.mean(coeffs, axis=0)
    sd = np.maximum(np.std(coeffs, axis=0), 1e-6)
    max_abs = np.max(np.abs(coeffs - mu), axis=0)
    half_range = np.maximum(np.maximum(clip_sigma * sd, max_abs * 1.15), 1e-5)
    return mu, half_range


def quantize_scalar_array(
    vec: np.ndarray,
    mu: np.ndarray,
    half_range: np.ndarray,
    widths: List[int],
) -> List[int]:
    codes: List[int] = []
    for j, w in enumerate(widths):
        if w <= 0:
            codes.append(0)
            continue
        levels = (1 << w) - 1
        norm = (float(vec[j]) - float(mu[j])) / float(half_range[j])
        u = 0.5 * (np.clip(norm, -1.0, 1.0) + 1.0)
        q = int(round(float(u) * levels))
        codes.append(max(0, min(levels, q)))
    return codes


def dequantize_scalar_array(
    codes: List[int],
    mu: np.ndarray,
    half_range: np.ndarray,
    widths: List[int],
) -> np.ndarray:
    out = mu.copy()
    for j, w in enumerate(widths):
        if w <= 0:
            out[j] = float(mu[j])
            continue
        levels = (1 << w) - 1
        u = float(codes[j]) / float(levels)
        out[j] = float(mu[j]) + (2.0 * u - 1.0) * float(half_range[j])
    return out


def solve_multiple_choice_knapsack(
    cal_coeffs: np.ndarray,
    mu: np.ndarray,
    half_range: np.ndarray,
    importance_weights: np.ndarray,
    bit_budget: int,
    bit_options: Tuple[int, ...] = BIT_OPTIONS,
) -> List[int]:
    """Exact multiple-choice knapsack DP minimizing weighted MSE on dev_cal under sum(b_j) <= bit_budget."""
    d = cal_coeffs.shape[1]
    # Precompute distortion reduction gain(j, b) = err(j, 0) - err(j, b) >= 0
    err0 = np.mean((cal_coeffs - mu[None, :]) ** 2, axis=0) * importance_weights
    gains = np.zeros((d, len(bit_options)), dtype=np.float64)
    for bi, b in enumerate(bit_options):
        if b == 0:
            gains[:, bi] = 0.0
            continue
        levels = (1 << b) - 1
        u = 0.5 * (np.clip((cal_coeffs - mu[None, :]) / half_range[None, :], -1.0, 1.0) + 1.0)
        q = np.rint(u * levels) / levels
        rec = mu[None, :] + (2.0 * q - 1.0) * half_range[None, :]
        err_b = np.mean((cal_coeffs - rec) ** 2, axis=0) * importance_weights
        gains[:, bi] = np.maximum(0.0, err0 - err_b)

    dp = np.full((d + 1, bit_budget + 1), -1e30, dtype=np.float64)
    choice = np.zeros((d + 1, bit_budget + 1), dtype=np.int16)
    dp[0, 0] = 0.0

    for j in range(d):
        prev = dp[j]
        nxt = dp[j + 1]
        ch_row = choice[j + 1]
        for bi, w in enumerate(bit_options):
            if w > bit_budget:
                continue
            cand = prev[: bit_budget + 1 - w] + gains[j, bi]
            mask = (prev[: bit_budget + 1 - w] > -1e20) & (cand > nxt[w:] + 1e-15)
            nxt[w:] = np.where(mask, cand, nxt[w:])
            ch_row[w:] = np.where(mask, bi, ch_row[w:])

    best_b = int(np.argmax(dp[d]))
    widths = [0] * d
    cur_b = best_b
    for j in range(d, 0, -1):
        bi = int(choice[j, cur_b])
        widths[j - 1] = bit_options[bi]
        cur_b -= bit_options[bi]
    return widths


# ---------------------------------------------------------------------------
# 4. Shared Marginal Codec & 8 Interaction Models (G0..G7)
# ---------------------------------------------------------------------------
MARGINAL_WIDTHS_R: Dict[int, List[int]] = {
    # 48 B -> 14 B = 112 bits across 31 zero-sum Haar contrasts of log(r + 1e-4)
    48: [4] * 19 + [3] * 12,
    # 96 B -> 30 B = 240 bits across 31 zero-sum Haar contrasts
    96: [8] * 23 + [7] * 8,
    # Layer-2 43 B / 44 B packet -> 13 B = 104 bits across 31 contrasts
    43: [4] * 11 + [3] * 20,
}
MARGINAL_WIDTHS_C: Dict[int, List[int]] = {
    # 48 B -> 8 B = 64 bits across 7 zero-sum Haar contrasts of log(c + 1e-4)
    48: [10, 9, 9, 9, 9, 9, 9],
    # 96 B -> 16 B = 128 bits across 7 contrasts
    96: [19, 19, 18, 18, 18, 18, 18],
    # Layer-2 43 B / 44 B packet -> 6 B = 48 bits across 7 contrasts
    43: [8, 7, 7, 7, 7, 6, 6],
}


def extract_marginal_contrasts(table: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    n_tot = float(max(int(table.sum()), 1))
    r = table.sum(axis=1).astype(np.float64) / n_tot
    c = table.sum(axis=0).astype(np.float64) / n_tot
    r_c = np.log(r + 1e-4) @ HAAR_T32_ZEROSUM  # (31,)
    c_c = np.log(c + 1e-4) @ HAAR_E8_ZEROSUM   # (7,)
    return math.log2(n_tot), r_c, c_c


def decode_marginals_from_contrasts(r_c: np.ndarray, c_c: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    lr = HAAR_T32_ZEROSUM @ r_c
    lr = lr - np.max(lr)
    r = np.exp(lr)
    r = np.maximum(r / r.sum(), 1e-7)
    r = r / r.sum()

    lc = HAAR_E8_ZEROSUM @ c_c
    lc = lc - np.max(lc)
    c = np.exp(lc)
    c = np.maximum(c / c.sum(), 1e-7)
    c = c / c.sum()
    return r, c


def fit_optimal_row_mixture_weights(
    table: np.ndarray,
    tmpl0: np.ndarray,
    tmpl1: np.ndarray,
    grid_w: np.ndarray,
) -> np.ndarray:
    """For each of 32 time rows, find w_t in [0.01, 0.99] maximizing multinomial log-likelihood
    under (1 - w_t) * tmpl0 + w_t * tmpl1 (25-point vectorized concave grid + quadratic refine).
    """
    # grid_w: (G,), mix: (G, 8)
    mix = (1.0 - grid_w[:, None]) * tmpl0[None, :] + grid_w[:, None] * tmpl1[None, :]
    log_mix = np.log(np.maximum(mix, 1e-9))  # (G, 8)
    # scores: (32, G) = table (32, 8) @ log_mix.T (8, G)
    scores = table.astype(np.float64) @ log_mix.T
    idx = np.argmax(scores, axis=1)
    w_best = grid_w[idx].copy()
    # Local parabolic refinement for interior points
    for t in range(32):
        k = int(idx[t])
        if 0 < k < len(grid_w) - 1:
            y0, y1, y2 = float(scores[t, k - 1]), float(scores[t, k]), float(scores[t, k + 1])
            denom = y0 - 2.0 * y1 + y2
            if denom < -1e-12:
                delta = 0.5 * (y0 - y2) / denom
                step = float(grid_w[1] - grid_w[0])
                w_best[t] = float(np.clip(grid_w[k] + np.clip(delta, -0.5, 0.5) * step, 0.01, 0.99))
    return np.log(w_best / (1.0 - w_best))  # logit eta in R^{32}


def learn_soft_hard_templates_em(train_tables: np.ndarray, n_iter: int = 40) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic 2-component multinomial / KL-NMF spectral template learning on dev_train rows."""
    rows = train_tables.reshape(-1, 8).astype(np.float64)
    row_sums = rows.sum(axis=1)
    rows = rows[row_sums >= 8.0]
    row_probs = (rows + 0.25) / (rows.sum(axis=1, keepdims=True) + 2.0)
    # Initialize deterministically by hardness ratio (channels 4..7 vs 0..3)
    hardness = row_probs[:, 3:].sum(axis=1)
    med = float(np.median(hardness))
    s_soft = np.average(row_probs[hardness <= med], axis=0, weights=rows[hardness <= med].sum(axis=1))
    s_hard = np.average(row_probs[hardness > med], axis=0, weights=rows[hardness > med].sum(axis=1))
    s_soft = np.maximum(s_soft / s_soft.sum(), 1e-5)
    s_hard = np.maximum(s_hard / s_hard.sum(), 1e-5)

    row_w = rows.sum(axis=1)
    for _ in range(n_iter):
        # E-step: responsibility gamma_i in [0, 1] via 17-point grid per row
        gw = np.linspace(0.02, 0.98, 17)
        mix = (1.0 - gw[:, None]) * s_soft[None, :] + gw[:, None] * s_hard[None, :]
        ll = rows @ np.log(np.maximum(mix, 1e-9)).T
        w_hat = gw[np.argmax(ll, axis=1)]
        # M-step: multiplicative NMF / EM update maximizing Poisson/multinomial likelihood
        # X_{i,e} split proportionally between (1-w_i)*s_soft_e and w_i*s_hard_e
        c0 = (1.0 - w_hat[:, None]) * s_soft[None, :]
        c1 = w_hat[:, None] * s_hard[None, :]
        tot = np.maximum(c0 + c1, 1e-12)
        s_soft_new = np.sum(rows * (c0 / tot), axis=0) + 1.0
        s_hard_new = np.sum(rows * (c1 / tot), axis=0) + 1.0
        s_soft = s_soft_new / s_soft_new.sum()
        s_hard = s_hard_new / s_hard_new.sum()
        # Keep ordering soft -> hard deterministic
        if float(s_soft[3:].sum()) > float(s_hard[3:].sum()):
            s_soft, s_hard = s_hard, s_soft
    return s_soft, s_hard


def fit_all_models(train_tx: np.ndarray, train_bg_tx: np.ndarray, cal_tx: np.ndarray, cal_val: np.ndarray) -> Dict[str, object]:
    """Fit all shared marginal stats & G0..G7 interaction models strictly on dev_train,
    and lock exact knapsack bit allocations strictly on dev_cal.
    """
    n_tr = train_tx.shape[0]
    n_cal = cal_tx.shape[0]

    # 1. Marginal statistics on dev_train
    tr_marg = [extract_marginal_contrasts(train_tx[i]) for i in range(n_tr)]
    r_tr = np.stack([x[1] for x in tr_marg], axis=0)
    c_tr = np.stack([x[2] for x in tr_marg], axis=0)
    r_mu, r_hr = fit_clipped_quantizer_stats(r_tr, clip_sigma=3.5)
    c_mu, c_hr = fit_clipped_quantizer_stats(c_tr, clip_sigma=3.5)

    # Prior mean marginals on dev_train (used only when a single non-marginal packet arrives in Layer-2)
    r_prior = (train_tx.sum(axis=2).astype(np.float64) / np.maximum(train_tx.sum(axis=(1, 2), keepdims=True)[:, :, 0], 1.0)).mean(axis=0)
    r_prior = r_prior / r_prior.sum()
    c_prior = (train_tx.sum(axis=1).astype(np.float64) / np.maximum(train_tx.sum(axis=(1, 2), keepdims=True)[:, 0, :], 1.0)).mean(axis=0)
    c_prior = c_prior / c_prior.sum()

    # 2. Empirical log-interactions on dev_train & dev_cal
    h_tr = np.stack([empirical_log_interaction(train_tx[i]) for i in range(n_tr)], axis=0)   # (N_tr, 32, 8)
    h_cal = np.stack([empirical_log_interaction(cal_tx[i]) for i in range(n_cal)], axis=0)   # (N_cal, 32, 8)
    h_cal_val = np.stack([empirical_log_interaction(cal_val[i]) for i in range(n_cal)], axis=0)

    # G1: Static global linear tilt basis
    u_lin = np.linspace(-1.0, 1.0, 32, dtype=np.float64)
    u_lin = (u_lin - u_lin.mean()) / np.linalg.norm(u_lin - u_lin.mean())
    v_lin = np.linspace(-1.0, 1.0, 8, dtype=np.float64)
    v_lin = (v_lin - v_lin.mean()) / np.linalg.norm(v_lin - v_lin.mean())
    g1_tr = np.einsum("nte,t,e->n", h_tr, u_lin, v_lin)[:, None]
    g1_mu, g1_hr = fit_clipped_quantizer_stats(g1_tr, clip_sigma=3.5)

    # G2: Physical background + fixed mean background-subtracted GRB source template
    bg_spec_sum = train_bg_tx.sum(axis=(0, 1)).astype(np.float64)
    pr_spec_sum = train_tx.sum(axis=(0, 1)).astype(np.float64)
    b_bar = np.maximum(bg_spec_sum / bg_spec_sum.sum(), 1e-5)
    b_bar = b_bar / b_bar.sum()
    src_diff = np.maximum(pr_spec_sum - bg_spec_sum, 0.01 * pr_spec_sum)
    s_bar = np.maximum(src_diff / src_diff.sum(), 1e-5)
    s_bar = s_bar / s_bar.sum()

    grid_w25 = np.linspace(0.01, 0.99, 25, dtype=np.float64)
    eta_g2_tr = np.stack([fit_optimal_row_mixture_weights(train_tx[i], b_bar, s_bar, grid_w25) for i in range(n_tr)])
    eta_g2_cal = np.stack([fit_optimal_row_mixture_weights(cal_tx[i], b_bar, s_bar, grid_w25) for i in range(n_cal)])
    coef_g2_tr = eta_g2_tr @ HAAR_T32
    coef_g2_cal = eta_g2_cal @ HAAR_T32
    g2_mu, g2_hr = fit_clipped_quantizer_stats(coef_g2_tr)

    # G3 & G4: Dominant zero-sum spectral modes v1, v2 from dev_train stacked H_emp
    # Project H_tr onto 7 zero-sum spectral coordinates so row/col zero-sum is exact
    h_tr_rows = h_tr.reshape(-1, 8) @ HAAR_E8_ZEROSUM  # (N_tr*32, 7)
    _u_svd, _s_svd, vt_svd = np.linalg.svd(h_tr_rows, full_matrices=False)
    v_modes_8 = (HAAR_E8_ZEROSUM @ vt_svd.T)  # 8 x 7 orthonormal zero-sum columns!
    v1 = v_modes_8[:, 0]
    v2 = v_modes_8[:, 1]
    # Keep deterministic sign: positive correlation with high-energy channels
    if float(v1 @ v_lin) < 0.0:
        v1 = -v1
        v_modes_8[:, 0] = v1
    if float(v2[-1] - v2[0]) < 0.0:
        v2 = -v2
        v_modes_8[:, 1] = v2

    # G3 coefficients: 31 1D temporal Haar coefficients of u1 = H * v1
    coef_g3_tr = np.einsum("nte,ti,e->ni", h_tr, HAAR_T32_ZEROSUM, v1)
    coef_g3_cal = np.einsum("nte,ti,e->ni", h_cal, HAAR_T32_ZEROSUM, v1)
    coef_g3_cal_val = np.einsum("nte,ti,e->ni", h_cal_val, HAAR_T32_ZEROSUM, v1)
    g3_mu, g3_hr = fit_clipped_quantizer_stats(coef_g3_tr)
    imp_g3 = np.maximum(np.mean(coef_g3_cal * coef_g3_cal_val, axis=0), 1e-4)

    # G4 coefficients: 62 1D temporal Haar coefficients [u1_haar (31), u2_haar (31)]
    coef_u2_tr = np.einsum("nte,ti,e->ni", h_tr, HAAR_T32_ZEROSUM, v2)
    coef_u2_cal = np.einsum("nte,ti,e->ni", h_cal, HAAR_T32_ZEROSUM, v2)
    coef_u2_cal_val = np.einsum("nte,ti,e->ni", h_cal_val, HAAR_T32_ZEROSUM, v2)
    coef_g4_tr = np.concatenate([coef_g3_tr, coef_u2_tr], axis=1)
    coef_g4_cal = np.concatenate([coef_g3_cal, coef_u2_cal], axis=1)
    g4_mu, g4_hr = fit_clipped_quantizer_stats(coef_g4_tr)
    imp_g4 = np.maximum(
        np.concatenate([np.mean(coef_g3_cal * coef_g3_cal_val, axis=0), np.mean(coef_u2_cal * coef_u2_cal_val, axis=0)]),
        1e-4,
    )

    # G5: Learned 2-template soft/hard positive spectral mixture
    s_soft, s_hard = learn_soft_hard_templates_em(train_tx)
    eta_g5_tr = np.stack([fit_optimal_row_mixture_weights(train_tx[i], s_soft, s_hard, grid_w25) for i in range(n_tr)])
    eta_g5_cal = np.stack([fit_optimal_row_mixture_weights(cal_tx[i], s_soft, s_hard, grid_w25) for i in range(n_cal)])
    coef_g5_tr = eta_g5_tr @ HAAR_T32
    coef_g5_cal = eta_g5_cal @ HAAR_T32
    g5_mu, g5_hr = fit_clipped_quantizer_stats(coef_g5_tr)

    # G6: 217-atom 2D Haar interaction
    coef_g6_tr = np.einsum("nte,kte->nk", h_tr, ATOMS_2D_HAAR)
    coef_g6_cal = np.einsum("nte,kte->nk", h_cal, ATOMS_2D_HAAR)
    coef_g6_cal_val = np.einsum("nte,kte->nk", h_cal_val, ATOMS_2D_HAAR)
    g6_mu, g6_hr = fit_clipped_quantizer_stats(coef_g6_tr)
    imp_g6 = np.maximum(np.mean(coef_g6_cal * coef_g6_cal_val, axis=0), 1e-5)

    # G7: Hybrid Rank-1 (v1 x 31 temporal Haar) + Orthogonal 2D (v_modes_8[:, 1:] x 31 temporal Haar = 186 atoms)
    atoms_g7 = np.einsum("ti,ej->jite", HAAR_T32_ZEROSUM, v_modes_8).reshape(217, 32, 8)
    # Note: first 31 atoms are exact v1 x HAAR_T32_ZEROSUM, next 186 are orthogonal spectral modes x HAAR_T32_ZEROSUM!
    coef_g7_tr = np.einsum("nte,kte->nk", h_tr, atoms_g7)
    coef_g7_cal = np.einsum("nte,kte->nk", h_cal, atoms_g7)
    coef_g7_cal_val = np.einsum("nte,kte->nk", h_cal_val, atoms_g7)
    g7_mu, g7_hr = fit_clipped_quantizer_stats(coef_g7_tr)
    imp_g7 = np.maximum(np.mean(coef_g7_cal * coef_g7_cal_val, axis=0), 1e-5)

    # Knapsack DP bit allocations on dev_cal for 128 bits (48 B), 320 bits (96 B), and Layer-2 budgets (112, 120, 400 bits)
    interaction_bit_budgets = (128, 320, 112, 120, 400)
    widths_map: Dict[str, Dict[int, List[int]]] = {m: {} for m in ("G2", "G3", "G4", "G5", "G6", "G7")}
    imp_g2 = np.ones(32, dtype=np.float64)
    imp_g5 = np.ones(32, dtype=np.float64)

    for b_int in interaction_bit_budgets:
        widths_map["G2"][b_int] = solve_multiple_choice_knapsack(coef_g2_cal, g2_mu, g2_hr, imp_g2, b_int)
        widths_map["G3"][b_int] = solve_multiple_choice_knapsack(coef_g3_cal, g3_mu, g3_hr, imp_g3, b_int)
        widths_map["G4"][b_int] = solve_multiple_choice_knapsack(coef_g4_cal, g4_mu, g4_hr, imp_g4, b_int)
        widths_map["G5"][b_int] = solve_multiple_choice_knapsack(coef_g5_cal, g5_mu, g5_hr, imp_g5, b_int)
        widths_map["G6"][b_int] = solve_multiple_choice_knapsack(coef_g6_cal, g6_mu, g6_hr, imp_g6, b_int)
        widths_map["G7"][b_int] = solve_multiple_choice_knapsack(coef_g7_cal, g7_mu, g7_hr, imp_g7, b_int)

    # Shrinkage damping factor gamma_m in {0.5, 0.7, 0.85, 1.0} calibrated on dev_cal S_xdet to prevent over-confident tails
    model: Dict[str, object] = {
        "r_mu": r_mu,
        "r_hr": r_hr,
        "c_mu": c_mu,
        "c_hr": c_hr,
        "r_prior": r_prior,
        "c_prior": c_prior,
        "u_lin": u_lin,
        "v_lin": v_lin,
        "g1_mu": g1_mu,
        "g1_hr": g1_hr,
        "b_bar": b_bar,
        "s_bar": s_bar,
        "s_soft": s_soft,
        "s_hard": s_hard,
        "grid_w25": grid_w25,
        "v1": v1,
        "v2": v2,
        "v_modes_8": v_modes_8,
        "atoms_g7": atoms_g7,
        "g2_mu": g2_mu,
        "g2_hr": g2_hr,
        "g3_mu": g3_mu,
        "g3_hr": g3_hr,
        "g4_mu": g4_mu,
        "g4_hr": g4_hr,
        "g5_mu": g5_mu,
        "g5_hr": g5_hr,
        "g6_mu": g6_mu,
        "g6_hr": g6_hr,
        "g7_mu": g7_mu,
        "g7_hr": g7_hr,
        "widths_map": widths_map,
        "damping": { (m, b): 1.0 for m in range(8) for b in (48, 96) },
        "spectral_singular_values_energy_share": (_s_svd ** 2 / np.sum(_s_svd ** 2)).tolist(),
    }

    # Calibrate 1 scalar damping gamma in (0.5, 0.7, 0.85, 1.0) per (method, budget) strictly on dev_cal
    for b_bytes in (48, 96):
        for m_id in range(1, 8):
            best_g = 1.0
            best_score = -1e30
            raw_hs = []
            for i in range(n_cal):
                pkt = encode_burst_packet(cal_tx[i], m_id, b_bytes, model)
                _n_hat, _rt, _ct, h_dec = decode_burst_components(pkt, model, apply_damping=False)
                raw_hs.append(h_dec)
            for gam in (0.50, 0.70, 0.85, 1.00):
                sc = float(np.mean([score_xdet_bits_per_photon(gam * raw_hs[i], cal_val[i]) for i in range(n_cal)]))
                if sc > best_score:
                    best_score = sc
                    best_g = gam
            model["damping"][(m_id, b_bytes)] = best_g

    return model


def encode_marginals_bytes(table: np.ndarray, marg_mode: int, model: Dict[str, object]) -> bytes:
    log2_n, r_c, c_c = extract_marginal_contrasts(table)
    w_r = MARGINAL_WIDTHS_R[marg_mode]
    w_c = MARGINAL_WIDTHS_C[marg_mode]
    q_r = quantize_scalar_array(r_c, model["r_mu"], model["r_hr"], w_r)
    q_c = quantize_scalar_array(c_c, model["c_mu"], model["c_hr"], w_c)
    b_n = struct.pack(">e", float(log2_n))
    b_r = pack_uint_bits(q_r, w_r, sum(w_r))
    b_c = pack_uint_bits(q_c, w_c, sum(w_c))
    return b_n + b_r + b_c


def decode_marginals_bytes(buf: bytes, marg_mode: int, model: Dict[str, object]) -> Tuple[float, np.ndarray, np.ndarray, int]:
    w_r = MARGINAL_WIDTHS_R[marg_mode]
    w_c = MARGINAL_WIDTHS_C[marg_mode]
    nr_bytes = sum(w_r) // 8
    nc_bytes = sum(w_c) // 8
    log2_n = float(struct.unpack(">e", buf[:2])[0])
    q_r = unpack_uint_bits(buf[2 : 2 + nr_bytes], w_r, nr_bytes * 8)
    q_c = unpack_uint_bits(buf[2 + nr_bytes : 2 + nr_bytes + nc_bytes], w_c, nc_bytes * 8)
    r_c = dequantize_scalar_array(q_r, model["r_mu"], model["r_hr"], w_r)
    c_c = dequantize_scalar_array(q_c, model["c_mu"], model["c_hr"], w_c)
    r_tilde, c_tilde = decode_marginals_from_contrasts(r_c, c_c)
    return 2.0 ** log2_n, r_tilde, c_tilde, 2 + nr_bytes + nc_bytes


def encode_interaction_bytes(table: np.ndarray, method_id: int, int_bits: int, model: Dict[str, object]) -> bytes:
    int_bytes = int_bits // 8
    if method_id == 0:
        return b"\x00" * int_bytes
    h_emp = empirical_log_interaction(table)
    if method_id == 1:
        theta = np.array([float(model["u_lin"] @ h_emp @ model["v_lin"])], dtype=np.float64)
        q = quantize_scalar_array(theta, model["g1_mu"], model["g1_hr"], [16])
        return pack_uint_bits(q, [16], int_bits)
    if method_id == 2:
        eta = fit_optimal_row_mixture_weights(table, model["b_bar"], model["s_bar"], model["grid_w25"])
        coef = eta @ HAAR_T32
        w = model["widths_map"]["G2"][int_bits]
        q = quantize_scalar_array(coef, model["g2_mu"], model["g2_hr"], w)
        return pack_uint_bits(q, w, int_bits)
    if method_id == 3:
        coef = (h_emp @ model["v1"]) @ HAAR_T32_ZEROSUM
        w = model["widths_map"]["G3"][int_bits]
        q = quantize_scalar_array(coef, model["g3_mu"], model["g3_hr"], w)
        return pack_uint_bits(q, w, int_bits)
    if method_id == 4:
        c1 = (h_emp @ model["v1"]) @ HAAR_T32_ZEROSUM
        c2 = (h_emp @ model["v2"]) @ HAAR_T32_ZEROSUM
        coef = np.concatenate([c1, c2])
        w = model["widths_map"]["G4"][int_bits]
        q = quantize_scalar_array(coef, model["g4_mu"], model["g4_hr"], w)
        return pack_uint_bits(q, w, int_bits)
    if method_id == 5:
        eta = fit_optimal_row_mixture_weights(table, model["s_soft"], model["s_hard"], model["grid_w25"])
        coef = eta @ HAAR_T32
        w = model["widths_map"]["G5"][int_bits]
        q = quantize_scalar_array(coef, model["g5_mu"], model["g5_hr"], w)
        return pack_uint_bits(q, w, int_bits)
    if method_id == 6:
        coef = np.einsum("te,kte->k", h_emp, ATOMS_2D_HAAR)
        w = model["widths_map"]["G6"][int_bits]
        q = quantize_scalar_array(coef, model["g6_mu"], model["g6_hr"], w)
        return pack_uint_bits(q, w, int_bits)
    if method_id == 7:
        coef = np.einsum("te,kte->k", h_emp, model["atoms_g7"])
        w = model["widths_map"]["G7"][int_bits]
        q = quantize_scalar_array(coef, model["g7_mu"], model["g7_hr"], w)
        return pack_uint_bits(q, w, int_bits)
    raise ValueError(f"Unknown method_id={method_id}")


def decode_interaction_bytes(buf: bytes, method_id: int, int_bits: int, model: Dict[str, object]) -> np.ndarray:
    if method_id == 0:
        return np.zeros((32, 8), dtype=np.float64)
    if method_id == 1:
        q = unpack_uint_bits(buf, [16], int_bits)
        theta = float(dequantize_scalar_array(q, model["g1_mu"], model["g1_hr"], [16])[0])
        return np.outer(model["u_lin"], model["v_lin"]) * theta
    if method_id == 2:
        w = model["widths_map"]["G2"][int_bits]
        q = unpack_uint_bits(buf, w, int_bits)
        coef = dequantize_scalar_array(q, model["g2_mu"], model["g2_hr"], w)
        eta = HAAR_T32 @ coef
        wt = 1.0 / (1.0 + np.exp(-np.clip(eta, -8.0, 8.0)))
        mix = (1.0 - wt[:, None]) * model["b_bar"][None, :] + wt[:, None] * model["s_bar"][None, :]
        return double_center(np.log(np.maximum(mix, 1e-7)))
    if method_id == 3:
        w = model["widths_map"]["G3"][int_bits]
        q = unpack_uint_bits(buf, w, int_bits)
        coef = dequantize_scalar_array(q, model["g3_mu"], model["g3_hr"], w)
        u_hat = HAAR_T32_ZEROSUM @ coef
        return np.outer(u_hat, model["v1"])
    if method_id == 4:
        w = model["widths_map"]["G4"][int_bits]
        q = unpack_uint_bits(buf, w, int_bits)
        coef = dequantize_scalar_array(q, model["g4_mu"], model["g4_hr"], w)
        u1 = HAAR_T32_ZEROSUM @ coef[:31]
        u2 = HAAR_T32_ZEROSUM @ coef[31:]
        return np.outer(u1, model["v1"]) + np.outer(u2, model["v2"])
    if method_id == 5:
        w = model["widths_map"]["G5"][int_bits]
        q = unpack_uint_bits(buf, w, int_bits)
        coef = dequantize_scalar_array(q, model["g5_mu"], model["g5_hr"], w)
        eta = HAAR_T32 @ coef
        wt = 1.0 / (1.0 + np.exp(-np.clip(eta, -8.0, 8.0)))
        mix = (1.0 - wt[:, None]) * model["s_soft"][None, :] + wt[:, None] * model["s_hard"][None, :]
        return double_center(np.log(np.maximum(mix, 1e-7)))
    if method_id == 6:
        w = model["widths_map"]["G6"][int_bits]
        q = unpack_uint_bits(buf, w, int_bits)
        coef = dequantize_scalar_array(q, model["g6_mu"], model["g6_hr"], w)
        return np.einsum("k,kte->te", coef, ATOMS_2D_HAAR)
    if method_id == 7:
        w = model["widths_map"]["G7"][int_bits]
        q = unpack_uint_bits(buf, w, int_bits)
        coef = dequantize_scalar_array(q, model["g7_mu"], model["g7_hr"], w)
        return np.einsum("k,kte->te", coef, model["atoms_g7"])
    raise ValueError(f"Unknown method_id={method_id}")


def encode_burst_packet(table: np.ndarray, method_id: int, budget_bytes: int, model: Dict[str, object]) -> bytes:
    b_marg = encode_marginals_bytes(table, budget_bytes, model)
    int_bits = (budget_bytes - 8 - len(b_marg)) * 8
    b_int = encode_interaction_bytes(table, method_id, int_bits, model)
    return pack_closed_frame(MAGIC_EXP1, method_id, budget_bytes, 0, b_marg + b_int)


def decode_burst_components(
    pkt: bytes,
    model: Dict[str, object],
    apply_damping: bool = True,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Decode strictly from raw packet bytes (ZERO side channels)."""
    method_id, budget_bytes, _flags, payload = unpack_closed_frame(pkt, MAGIC_EXP1)
    n_hat, r_tilde, c_tilde, off = decode_marginals_bytes(payload, budget_bytes, model)
    int_buf = payload[off:]
    h_hat = decode_interaction_bytes(int_buf, method_id, len(int_buf) * 8, model)
    if apply_damping:
        h_hat = float(model["damping"].get((method_id, budget_bytes), 1.0)) * h_hat
    return n_hat, r_tilde, c_tilde, h_hat


def decode_burst_joint_distribution(pkt: bytes, model: Dict[str, object]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure bytes -> (P_H in U(r_tilde, c_tilde), r_tilde, c_tilde, H_hat)."""
    _n_hat, r_tilde, c_tilde, h_hat = decode_burst_components(pkt, model, apply_damping=True)
    p_joint = log_sinkhorn_ipf(r_tilde, c_tilde, h_hat)
    return p_joint, r_tilde, c_tilde, h_hat


# ---------------------------------------------------------------------------
# 5. Dual Independent Metrics & Encoder MAC / Latency Ledger
# ---------------------------------------------------------------------------
def score_xdet_bits_per_photon(h_hat: np.ndarray, val_table: np.ndarray) -> float:
    """Primary metric S_xdet: log2 likelihood gain per held-out photon on independent 2nd NaI detector D_val,
    matching D_val's marginals via the exact same deterministic Sinkhorn operator to remove detector gain/area shift.
    """
    n_val = float(val_table.sum())
    r_val = np.maximum(val_table.sum(axis=1).astype(np.float64) / n_val, 1e-7)
    r_val = r_val / r_val.sum()
    c_val = np.maximum(val_table.sum(axis=0).astype(np.float64) / n_val, 1e-7)
    c_val = c_val / c_val.sum()
    q_h = log_sinkhorn_ipf(r_val, c_val, h_hat)
    q_0 = np.outer(r_val, c_val)
    return float(np.sum(val_table * (np.log2(np.maximum(q_h, 1e-18)) - np.log2(np.maximum(q_0, 1e-18)))) / n_val)


def score_direct_joint_bits_per_photon(p_joint: np.ndarray, r_tilde: np.ndarray, c_tilde: np.ndarray, target_table: np.ndarray) -> float:
    """Direct un-reprojected table log-likelihood gain of P_H in U(r_tilde, c_tilde) vs P_0 = r_tilde c_tilde^T
    on independent target photon table (used directly for S_thin on Binomial(0.5)-thinned D_tx!).
    """
    n_tot = float(max(int(target_table.sum()), 1))
    p_0 = np.outer(r_tilde, c_tilde)
    return float(np.sum(target_table * (np.log2(np.maximum(p_joint, 1e-18)) - np.log2(np.maximum(p_0, 1e-18)))) / n_tot)


def encoder_mac_ledger() -> Dict[str, int]:
    """Analytical single-burst encoder MAC operation count per method (shared marginal + interaction)."""
    marg_macs = 32 * 31 + 8 * 7  # 1,048 MACs for marginal Haar projection
    return {
        "G0_FixedMarginal_Independence": marg_macs,
        "G1_StaticGlobal_SpectralTilt": marg_macs + 32 * 8 + 32,
        "G2_BgPlusFixedSource_2Template": marg_macs + 32 * 25 * 8 + 32 * 32,
        "G3_Dynamic1D_HaarTilt_Rank1": marg_macs + 32 * 8 + 32 * 31,
        "G4_Dynamic_Rank2_LogInteraction": marg_macs + 2 * (32 * 8 + 32 * 31),
        "G5_Learned_2Template_PositiveMixture": marg_macs + 32 * 25 * 8 + 32 * 32,
        "G6_2D_Haar_Interaction": marg_macs + 32 * 8 * 7 + 31 * 32 * 7,
        "G7_Hybrid_Rank1_Plus_Sparse2D": marg_macs + 32 * 8 * 7 + 31 * 32 * 7,
    }


def paired_bootstrap_ci(
    diff: np.ndarray,
    n_boot: int = 10000,
    alpha: float = 0.0125,
    seed: int = 2026122816,
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    n = diff.size
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return {
        "mean": float(diff.mean()),
        "median": float(np.median(diff)),
        "std": float(diff.std(ddof=1)),
        "ci_9875_low": lo,
        "ci_9875_high": hi,
        "win_fraction": float(np.mean(diff > 0.0)),
    }


# ---------------------------------------------------------------------------
# 6. Layer-2 96 B Correlated Erasure & Billed 9 B ACK/NACK Feedback Evaluation
# ---------------------------------------------------------------------------
def evaluate_layer2_96b(
    eval_tx: np.ndarray,
    eval_val: np.ndarray,
    cal_tx: np.ndarray,
    cal_val: np.ndarray,
    model: Dict[str, object],
) -> Dict[str, object]:
    """Evaluate Layer-2 96 B two-packet correlated erasure (p=0.20, rho in {0.0, 0.5, 0.9})
    and billed 9 B ACK/NACK feedback (43 + 9 + 44 = 96 B) vs full +9 B stateless forward refund envelope.
    Uses the best dev_cal interaction model family cleanly encoded as real CRC-16 closed frames.
    """
    # Select best single-packet 48 B family on dev_cal (strictly pre-eval!)
    cal_scores = []
    for m_id in range(1, 8):
        sc = float(
            np.mean(
                [
                    score_xdet_bits_per_photon(
                        decode_burst_components(encode_burst_packet(cal_tx[i], m_id, 48, model), model)[3],
                        cal_val[i],
                    )
                    for i in range(cal_tx.shape[0])
                ]
            )
        )
        cal_scores.append((sc, m_id))
    best_m = max(cal_scores)[1]
    w320 = model["widths_map"][f"G{best_m}"][320] if best_m >= 2 else [16]

    # Helper to extract & decode raw coefficient vectors for best_m
    def get_coef_and_stats(table: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        h_emp = empirical_log_interaction(table)
        if best_m == 3:
            return (h_emp @ model["v1"]) @ HAAR_T32_ZEROSUM, model["g3_mu"], model["g3_hr"]
        if best_m == 4:
            c1 = (h_emp @ model["v1"]) @ HAAR_T32_ZEROSUM
            c2 = (h_emp @ model["v2"]) @ HAAR_T32_ZEROSUM
            return np.concatenate([c1, c2]), model["g4_mu"], model["g4_hr"]
        if best_m == 5:
            eta = fit_optimal_row_mixture_weights(table, model["s_soft"], model["s_hard"], model["grid_w25"])
            return eta @ HAAR_T32, model["g5_mu"], model["g5_hr"]
        if best_m == 6:
            return np.einsum("te,kte->k", h_emp, ATOMS_2D_HAAR), model["g6_mu"], model["g6_hr"]
        return np.einsum("te,kte->k", h_emp, model["atoms_g7"]), model["g7_mu"], model["g7_hr"]

    def coef_to_h(coef: np.ndarray) -> np.ndarray:
        damp = float(model["damping"].get((best_m, 96), 0.85))
        if best_m == 3:
            return damp * np.outer(HAAR_T32_ZEROSUM @ coef, model["v1"])
        if best_m == 4:
            return damp * (np.outer(HAAR_T32_ZEROSUM @ coef[:31], model["v1"]) + np.outer(HAAR_T32_ZEROSUM @ coef[31:], model["v2"]))
        if best_m == 5:
            eta = HAAR_T32 @ coef
            wt = 1.0 / (1.0 + np.exp(-np.clip(eta, -8.0, 8.0)))
            mix = (1.0 - wt[:, None]) * model["s_soft"][None, :] + wt[:, None] * model["s_hard"][None, :]
            return damp * double_center(np.log(np.maximum(mix, 1e-7)))
        if best_m == 6:
            return damp * np.einsum("k,kte->te", coef, ATOMS_2D_HAAR)
        return damp * np.einsum("k,kte->te", coef, model["atoms_g7"])

    # Partition w320 (<=320 bits) into two balanced <=128-bit even/odd subsets for 2x48 B Symmetric_MDC,
    # and progressive 128-bit base + <=320-bit refinement for Progressive_NoDup!
    w128 = model["widths_map"][f"G{best_m}"][128]
    w_mdc1 = [0] * len(w320)
    w_mdc2 = [0] * len(w320)
    b1, b2 = 0, 0
    order = sorted(range(len(w320)), key=lambda j: -w320[j])
    for j in order:
        wj = w320[j]
        if wj == 0:
            continue
        if b1 <= b2 and b1 + wj <= 128:
            w_mdc1[j] = wj
            b1 += wj
        elif b2 + wj <= 128:
            w_mdc2[j] = wj
            b2 += wj
        elif b1 + wj <= 128:
            w_mdc1[j] = wj
            b1 += wj

    # Progressive Packet-2 carries up to 320 bits (40 B payload in 48 B packet: 8 B hdr + 40 B fresh interaction!)
    w_prog2 = [0] * len(w320)
    bp2 = 0
    for j in order:
        if w128[j] == 0 and w320[j] > 0 and bp2 + w320[j] <= 320:
            w_prog2[j] = w320[j]
            bp2 += w320[j]
    # Also allow upgrading coefficients where w320[j] > w128[j]
    for j in order:
        if w128[j] > 0 and w320[j] > w128[j] and w_prog2[j] == 0 and bp2 + w320[j] <= 320:
            w_prog2[j] = w320[j]
            bp2 += w320[j]

    # Billed 9 B feedback scheme:
    # Packet 1 = 43 B (8 B hdr + 21 B marginals[mode=43] + 14 B [112 b] interaction)
    # Feedback = 9 B (8 B hdr + 1 B ACK/NACK bit)
    # Packet 2 = 44 B:
    #   if NACK (Pkt1 lost): 8 B hdr + 21 B marginals[mode=43] + 15 B [120 b] interaction
    #   if ACK  (Pkt1 ok):   8 B hdr + 36 B [288 b] fresh/upgraded interaction! (Total = 43 + 9 + 44 = 96 B!)
    w112 = model["widths_map"][f"G{best_m}"][112]
    w120 = model["widths_map"][f"G{best_m}"][120]
    w400 = model["widths_map"][f"G{best_m}"][400]
    w_fb_ack2 = [0] * len(w400)
    bfb = 0
    for j in sorted(range(len(w400)), key=lambda idx: -w400[idx]):
        if w112[j] == 0 and w400[j] > 0 and bfb + w400[j] <= 288:
            w_fb_ack2[j] = w400[j]
            bfb += w400[j]
    for j in sorted(range(len(w400)), key=lambda idx: -w400[idx]):
        if w112[j] > 0 and w400[j] > w112[j] and w_fb_ack2[j] == 0 and bfb + w400[j] <= 288:
            w_fb_ack2[j] = w400[j]
            bfb += w400[j]

    def eval_pool_utilities(pool_tx: np.ndarray, pool_val: np.ndarray) -> Tuple[Dict[str, np.ndarray], int]:
        n = pool_tx.shape[0]
        # Full joint log2 likelihood per photon on D_val relative to uniform prior 1/256
        # so both marginal AND interaction gains are properly rewarded under packet erasures!
        u_prior = np.zeros(n, dtype=np.float64)
        u_rep_1 = np.zeros(n, dtype=np.float64)      # 2x48B identical repetition (1 or 2 pkts arrive -> 48B)
        u_mdc_p1 = np.zeros(n, dtype=np.float64)
        u_mdc_p2 = np.zeros(n, dtype=np.float64)
        u_mdc_12 = np.zeros(n, dtype=np.float64)
        u_prg_p1 = np.zeros(n, dtype=np.float64)
        u_prg_p2 = np.zeros(n, dtype=np.float64)
        u_prg_12 = np.zeros(n, dtype=np.float64)
        u_single96 = np.zeros(n, dtype=np.float64)
        u_fb_p1_only = np.zeros(n, dtype=np.float64)
        u_fb_nack_p2 = np.zeros(n, dtype=np.float64)
        u_fb_ack_12 = np.zeros(n, dtype=np.float64)

        p_prior = np.outer(model["r_prior"], model["c_prior"])
        crc_flips_checked = 0

        def joint_gain_vs_uniform(p_mat: np.ndarray, v_tab: np.ndarray) -> float:
            nv = float(v_tab.sum())
            return float(np.sum(v_tab * (np.log2(np.maximum(p_mat, 1e-18)) + 8.0)) / nv)

        for i in range(n):
            tx_i, val_i = pool_tx[i], pool_val[i]
            u_prior[i] = joint_gain_vs_uniform(p_prior, val_i)
            coef, mu, hr = get_coef_and_stats(tx_i)

            # 1. Standard 48 B & 96 B packets
            pkt48 = encode_burst_packet(tx_i, best_m, 48, model)
            pkt96 = encode_burst_packet(tx_i, best_m, 96, model)
            p48, r48, c48, h48 = decode_burst_joint_distribution(pkt48, model)
            p96, _r96, _c96, _h96 = decode_burst_joint_distribution(pkt96, model)
            u_rep_1[i] = joint_gain_vs_uniform(p48, val_i)
            u_prg_p1[i] = u_rep_1[i]
            u_single96[i] = joint_gain_vs_uniform(p96, val_i)

            # 2. Symmetric MDC 2 x 48 B closed frames
            bm48 = encode_marginals_bytes(tx_i, 48, model)
            pkt_mdc1 = pack_closed_frame(MAGIC_EXP1, 11, 48, 0, bm48 + pack_uint_bits(quantize_scalar_array(coef, mu, hr, w_mdc1), w_mdc1, 128))
            pkt_mdc2 = pack_closed_frame(MAGIC_EXP1, 12, 48, 0, bm48 + pack_uint_bits(quantize_scalar_array(coef, mu, hr, w_mdc2), w_mdc2, 128))
            _, _, _, pay_m1 = unpack_closed_frame(pkt_mdc1, MAGIC_EXP1)
            _, rm1, cm1, off1 = decode_marginals_bytes(pay_m1, 48, model)
            rec_m1 = dequantize_scalar_array(unpack_uint_bits(pay_m1[off1:], w_mdc1, 128), mu, hr, w_mdc1)
            _, _, _, pay_m2 = unpack_closed_frame(pkt_mdc2, MAGIC_EXP1)
            _, rm2, cm2, off2 = decode_marginals_bytes(pay_m2, 48, model)
            rec_m2 = dequantize_scalar_array(unpack_uint_bits(pay_m2[off2:], w_mdc2, 128), mu, hr, w_mdc2)
            rec_m12 = mu.copy()
            for j in range(len(w320)):
                if w_mdc1[j] > 0:
                    rec_m12[j] = rec_m1[j]
                elif w_mdc2[j] > 0:
                    rec_m12[j] = rec_m2[j]
            u_mdc_p1[i] = joint_gain_vs_uniform(log_sinkhorn_ipf(rm1, cm1, coef_to_h(rec_m1)), val_i)
            u_mdc_p2[i] = joint_gain_vs_uniform(log_sinkhorn_ipf(rm2, cm2, coef_to_h(rec_m2)), val_i)
            u_mdc_12[i] = joint_gain_vs_uniform(log_sinkhorn_ipf(rm1, cm1, coef_to_h(rec_m12)), val_i)

            # 3. Progressive No-Duplication Packet 2 (48 B = 8 B hdr + 40 B [320 b] refinement)
            pkt_prg2 = pack_closed_frame(MAGIC_EXP1, 13, 48, 0, pack_uint_bits(quantize_scalar_array(coef, mu, hr, w_prog2), w_prog2, 320))
            _, _, _, pay_p2 = unpack_closed_frame(pkt_prg2, MAGIC_EXP1)
            rec_p2 = dequantize_scalar_array(unpack_uint_bits(pay_p2, w_prog2, 320), mu, hr, w_prog2)
            rec_p1 = dequantize_scalar_array(
                unpack_uint_bits(unpack_closed_frame(pkt48, MAGIC_EXP1)[3][24:], w128, 128), mu, hr, w128
            )
            rec_p12 = rec_p1.copy()
            for j in range(len(w320)):
                if w_prog2[j] > 0:
                    rec_p12[j] = rec_p2[j]
            u_prg_p2[i] = joint_gain_vs_uniform(log_sinkhorn_ipf(model["r_prior"], model["c_prior"], coef_to_h(rec_p2)), val_i)
            u_prg_12[i] = joint_gain_vs_uniform(log_sinkhorn_ipf(r48, c48, coef_to_h(rec_p12)), val_i)

            # 4. Billed 9 B Feedback: 43 B Pkt1 + 9 B ACK/NACK + 44 B Pkt2 = 96 B exact!
            bm43 = encode_marginals_bytes(tx_i, 43, model)  # 2 + 13 + 6 = 21 B
            pkt_fb1 = pack_closed_frame(MAGIC_EXP1, 14, 43, 0, bm43 + pack_uint_bits(quantize_scalar_array(coef, mu, hr, w112), w112, 112))
            pkt_ack = pack_closed_frame(MAGIC_FB, 1, 9, 0, b"\x01")
            pkt_nack = pack_closed_frame(MAGIC_FB, 1, 9, 0, b"\x00")
            pkt_fb2_nack = pack_closed_frame(MAGIC_EXP1, 15, 44, 0, bm43 + pack_uint_bits(quantize_scalar_array(coef, mu, hr, w120), w120, 120))
            pkt_fb2_ack = pack_closed_frame(MAGIC_EXP1, 16, 44, 1, pack_uint_bits(quantize_scalar_array(coef, mu, hr, w_fb_ack2), w_fb_ack2, 288))
            assert len(pkt_fb1) + len(pkt_ack) + len(pkt_fb2_ack) == 96
            assert len(pkt_fb1) + len(pkt_nack) + len(pkt_fb2_nack) == 96
            assert unpack_closed_frame(pkt_ack, MAGIC_FB)[3] == b"\x01"
            assert unpack_closed_frame(pkt_nack, MAGIC_FB)[3] == b"\x00"

            if i == 0:
                for p_chk, mg in ((pkt_fb1, MAGIC_EXP1), (pkt_ack, MAGIC_FB), (pkt_fb2_nack, MAGIC_EXP1), (pkt_fb2_ack, MAGIC_EXP1)):
                    for bit_i in range(len(p_chk) * 8):
                        cor = bytearray(p_chk)
                        cor[bit_i // 8] ^= 1 << (bit_i % 8)
                        try:
                            unpack_closed_frame(bytes(cor), mg)
                        except CRCError:
                            crc_flips_checked += 1
                        else:
                            raise AssertionError("Layer-2 single-bit CRC flip accepted!")

            _, _, _, pay_f1 = unpack_closed_frame(pkt_fb1, MAGIC_EXP1)
            _, rf1, cf1, off_f1 = decode_marginals_bytes(pay_f1, 43, model)
            rec_f1 = dequantize_scalar_array(unpack_uint_bits(pay_f1[off_f1:], w112, 112), mu, hr, w112)

            _, _, _, pay_fn2 = unpack_closed_frame(pkt_fb2_nack, MAGIC_EXP1)
            _, rfn2, cfn2, off_fn2 = decode_marginals_bytes(pay_fn2, 43, model)
            rec_fn2 = dequantize_scalar_array(unpack_uint_bits(pay_fn2[off_fn2:], w120, 120), mu, hr, w120)

            _, _, _, pay_fa2 = unpack_closed_frame(pkt_fb2_ack, MAGIC_EXP1)
            rec_fa2 = dequantize_scalar_array(unpack_uint_bits(pay_fa2, w_fb_ack2, 288), mu, hr, w_fb_ack2)
            rec_fa12 = rec_f1.copy()
            for j in range(len(w400)):
                if w_fb_ack2[j] > 0:
                    rec_fa12[j] = rec_fa2[j]

            u_fb_p1_only[i] = joint_gain_vs_uniform(log_sinkhorn_ipf(rf1, cf1, coef_to_h(rec_f1)), val_i)
            u_fb_nack_p2[i] = joint_gain_vs_uniform(log_sinkhorn_ipf(rfn2, cfn2, coef_to_h(rec_fn2)), val_i)
            u_fb_ack_12[i] = joint_gain_vs_uniform(log_sinkhorn_ipf(rf1, cf1, coef_to_h(rec_fa12)), val_i)

        return {
            "prior": u_prior,
            "rep_1": u_rep_1,
            "mdc_p1": u_mdc_p1,
            "mdc_p2": u_mdc_p2,
            "mdc_12": u_mdc_12,
            "prg_p1": u_prg_p1,
            "prg_p2": u_prg_p2,
            "prg_12": u_prg_12,
            "single96": u_single96,
            "fb_p1_only": u_fb_p1_only,
            "fb_nack_p2": u_fb_nack_p2,
            "fb_ack_12": u_fb_ack_12,
        }, crc_flips_checked

    u_cal, _ = eval_pool_utilities(cal_tx, cal_val)
    u_ev, l2_crc_flips = eval_pool_utilities(eval_tx, eval_val)

    p_er = 0.20
    q_ok = 1.0 - p_er
    erasure_table: Dict[str, object] = {}

    for rho in (0.0, 0.5, 0.9):
        cov = rho * p_er * q_ok
        p11 = q_ok * q_ok + cov          # both arrive
        p10 = q_ok * p_er - cov          # only Pkt1 arrives
        p01 = p_er * q_ok - cov          # only Pkt2 arrives
        p00 = p_er * p_er + cov          # both erased

        def combine(u: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
            rep = (p11 + p10 + p01) * u["rep_1"] + p00 * u["prior"]
            mdc = p11 * u["mdc_12"] + p10 * u["mdc_p1"] + p01 * u["mdc_p2"] + p00 * u["prior"]
            prg = p11 * u["prg_12"] + p10 * u["prg_p1"] + p01 * u["prg_p2"] + p00 * u["prior"]
            s96 = q_ok * u["single96"] + p_er * u["prior"]
            # Billed 9 B feedback (assume error-free 9 B ACK/NACK link, favorable upper case for feedback):
            # If Pkt1 arrives (prob q_ok): Pkt2_ACK sent; Pkt2 arrives w.p. p11/q_ok, lost w.p. p10/q_ok
            # If Pkt1 lost (prob p_er): Pkt2_NACK sent; Pkt2 arrives w.p. p01/p_er, lost w.p. p00/p_er
            fb96 = p11 * u["fb_ack_12"] + p10 * u["fb_p1_only"] + p01 * u["fb_nack_p2"] + p00 * u["prior"]
            # Also evaluate 87 B unrefunded stateless progressive (43 B + 44 B without feedback, 9 B burned) to decompose G_info vs G_refund!
            # Wait: unrefunded 87 B sends Pkt1(43B) + fixed non-adaptive Pkt2_NACK(44B) or Pkt2_ACK(44B) chosen on dev_cal:
            unref_rep = (p11 + p10) * u["fb_p1_only"] + p01 * u["fb_nack_p2"] + p00 * u["prior"]
            unref_prg = p11 * u["fb_ack_12"] + p10 * u["fb_p1_only"] + (p01 + p00) * u["prior"]
            return {
                "Stateless_96B_2x48_Repetition": rep,
                "Stateless_96B_2x48_Symmetric_MDC": mdc,
                "Stateless_96B_2x48_Progressive_NoDup": prg,
                "Stateless_96B_1x96_SinglePacket": s96,
                "Adaptive_96B_43_plus_9B_Feedback_plus_44": fb96,
                "Unrefunded_87B_Rep": unref_rep,
                "Unrefunded_87B_Prg": unref_prg,
            }

        c_cal = combine(u_cal)
        c_ev = combine(u_ev)
        stateless_keys = [
            "Stateless_96B_2x48_Repetition",
            "Stateless_96B_2x48_Symmetric_MDC",
            "Stateless_96B_2x48_Progressive_NoDup",
            "Stateless_96B_1x96_SinglePacket",
        ]
        best_stateless_k = max(stateless_keys, key=lambda k: float(c_cal[k].mean()))
        best_unref_k = max(("Unrefunded_87B_Rep", "Unrefunded_87B_Prg"), key=lambda k: float(c_cal[k].mean()))

        fb_ev = c_ev["Adaptive_96B_43_plus_9B_Feedback_plus_44"]
        st_ev = c_ev[best_stateless_k]
        un_ev = c_ev[best_unref_k]

        g_info = float((fb_ev - un_ev).mean())
        g_refund = float((st_ev - un_ev).mean())
        g_net_vec = fb_ev - st_ev

        erasure_table[f"rho_{rho:.1f}"] = {
            "p_erasure": p_er,
            "rho": rho,
            "state_probs_11_10_01_00": [round(p11, 6), round(p10, 6), round(p01, 6), round(p00, 6)],
            "means_bits_per_photon_vs_uniform": {k: float(c_ev[k].mean()) for k in stateless_keys + ["Adaptive_96B_43_plus_9B_Feedback_plus_44"]},
            "mdc_minus_progressive_ci": paired_bootstrap_ci(
                c_ev["Stateless_96B_2x48_Symmetric_MDC"] - c_ev["Stateless_96B_2x48_Progressive_NoDup"]
            ),
            "best_stateless_96B_selected_on_cal": best_stateless_k,
            "G_info_bits_per_photon": g_info,
            "G_refund_bits_per_photon": g_refund,
            "G_net_feedback_minus_stateless_envelope": paired_bootstrap_ci(g_net_vec),
        }

    return {
        "base_interaction_model_selected_on_cal": METHOD_NAMES[best_m],
        "layer2_crc16_single_bit_flips_rejected": l2_crc_flips,
        "correlated_erasure_and_billed_9B_feedback": erasure_table,
    }


# ---------------------------------------------------------------------------
# 7. Main Execution, Forensic Checks, and Pre-Registered Gate Evaluation
# ---------------------------------------------------------------------------
def load_certified_dev_pools(local_dir: Path) -> Dict[str, object]:
    cert_path = ROUND_DIR / "splits_exp1_cert.json"
    cert = json.loads(cert_path.read_text(encoding="utf-8"))
    if any(v != 0 for v in cert["pairwise_overlap_counts_across_cluster_bn_and_3_fits_sha256"].values()):
        raise RuntimeError("K03 violation in splits_exp1_cert.json")
    if cert["temporal_window_and_buffer"]["ds045_overlap_bn_ids"] != 0:
        raise RuntimeError("K01 violation: non-zero overlap with DS-045")

    dev_path = local_dir / "splits" / "R016_exp1_dev_pools.json"
    data = json.loads(dev_path.read_text(encoding="utf-8"))
    if set(data.keys()) != {"dataset_id", "dev_train", "dev_cal", "dev_eval"}:
        raise RuntimeError("Unexpected keys in R016_exp1_dev_pools.json")

    seen: set[str] = set()
    for sp in ("dev_train", "dev_cal", "dev_eval"):
        recs = data[sp]
        if len(recs) != cert["splits"][sp]["n_clusters"]:
            raise RuntimeError(f"Count mismatch on {sp}")
        digest = hashlib.sha256(",".join(str(r["burst_cluster_id"]) for r in recs).encode()).hexdigest()
        if digest != cert["splits"][sp]["cluster_id_list_sha256"]:
            raise RuntimeError(f"SHA-256 cluster list mismatch on {sp}")
        for r in recs:
            for k in ("burst_cluster_id", "bn_id", "tcat_sha256", "ctime_tx_sha256", "ctime_val_sha256"):
                val = str(r[k])
                if val in seen:
                    raise RuntimeError(f"Duplicate identifier {k}={val}")
                seen.add(val)
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute R016-EXP1 on DS-049 (2014-2019 Fermi GBM).")
    parser.add_argument("--local-dir", type=str, default=None, help="Non-versioned local storage root.")
    args = parser.parse_args()

    local_str = args.local_dir or os.environ.get("SEMCOM_LOCAL_DIR", "").strip()
    if not local_str:
        raise RuntimeError("Provide --local-dir or set SEMCOM_LOCAL_DIR.")
    local_dir = Path(local_str).resolve()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    t0_all = time.time()
    pools = load_certified_dev_pools(local_dir)
    tr_recs, cal_recs, ev_recs = pools["dev_train"], pools["dev_cal"], pools["dev_eval"]

    train_tx = np.array([r["table_tx_32x8"] for r in tr_recs], dtype=np.int64)
    train_bg_tx = np.array([r["table_bg_tx_32x8"] for r in tr_recs], dtype=np.int64)
    cal_tx = np.array([r["table_tx_32x8"] for r in cal_recs], dtype=np.int64)
    cal_val = np.array([r["table_val_32x8"] for r in cal_recs], dtype=np.int64)
    eval_tx = np.array([r["table_tx_32x8"] for r in ev_recs], dtype=np.int64)
    eval_val = np.array([r["table_val_32x8"] for r in ev_recs], dtype=np.int64)

    n_eval = eval_tx.shape[0]
    print(f"[R016-EXP1] Loaded DS-049 dev pools: train={len(tr_recs)}, cal={len(cal_recs)}, eval={n_eval}", flush=True)

    # Fit all models on dev_train and knapsack DP bit allocations on dev_cal
    model = fit_all_models(train_tx, train_bg_tx, cal_tx, cal_val)

    # Binomial(0.5) independent 50/50 photon thinning of eval_tx (and cal_tx for epsilon_Gamma ref)
    rng_thin = np.random.default_rng(2026122816)
    eval_thin_a = rng_thin.binomial(eval_tx, 0.5)
    eval_thin_b = eval_tx - eval_thin_a
    assert np.array_equal(eval_thin_a + eval_thin_b, eval_tx)

    cal_ref_g6_48 = float(
        np.mean(
            [
                score_xdet_bits_per_photon(
                    decode_burst_components(encode_burst_packet(cal_tx[i], 6, 48, model), model)[3],
                    cal_val[i],
                )
                for i in range(cal_tx.shape[0])
            ]
        )
    )
    eps_gamma = max(0.001, 0.05 * max(cal_ref_g6_48, 0.0))

    # Evaluate all 8 methods G0..G7 across 48 B and 96 B on dev_eval
    scores_xdet: Dict[int, np.ndarray] = {}
    scores_xdet_direct: Dict[int, np.ndarray] = {}
    scores_thin: Dict[int, np.ndarray] = {}
    scores_same_tx_fit: Dict[int, np.ndarray] = {}
    enc_latency_ms: Dict[str, Dict[str, float]] = {"48": {}, "96": {}}
    dec_latency_ms: Dict[str, Dict[str, float]] = {"48": {}, "96": {}}

    total_crc_single_bit_flips = 0
    total_crc_rejected = 0
    max_sinkhorn_marg_err = 0.0

    per_sample_rows: List[Dict[str, object]] = []

    for b_bytes in (48, 96):
        scores_xdet[b_bytes] = np.zeros((8, n_eval), dtype=np.float64)
        scores_xdet_direct[b_bytes] = np.zeros((8, n_eval), dtype=np.float64)
        scores_thin[b_bytes] = np.zeros((8, n_eval), dtype=np.float64)
        scores_same_tx_fit[b_bytes] = np.zeros((8, n_eval), dtype=np.float64)
        marg_slice_end = 32 if b_bytes == 48 else 56

        for m_id, m_name in enumerate(METHOD_NAMES):
            pkts: List[bytes] = []
            t_enc0 = time.perf_counter_ns()
            for i in range(n_eval):
                pkt = encode_burst_packet(eval_tx[i], m_id, b_bytes, model)
                if len(pkt) != b_bytes:
                    raise AssertionError("K04 packet byte length violation")
                pkts.append(pkt)
            t_enc1 = time.perf_counter_ns()
            enc_latency_ms[str(b_bytes)][m_name] = round((t_enc1 - t_enc0) / (1e6 * n_eval), 6)

            # Verify shared marginal bytes are byte-for-byte identical to G0!
            if m_id == 0:
                g0_marg_bytes = [p[8:marg_slice_end] for p in pkts]
            else:
                for i in range(n_eval):
                    if pkts[i][8:marg_slice_end] != g0_marg_bytes[i]:
                        raise AssertionError(f"K04 marginal byte mismatch between {m_name} and G0 on sample {i}")

            # Pure-bytes decoding + timing + exhaustive single-bit CRC-16 flip test
            t_dec0 = time.perf_counter_ns()
            decoded_list = [decode_burst_joint_distribution(p, model) for p in pkts]
            t_dec1 = time.perf_counter_ns()
            dec_latency_ms[str(b_bytes)][m_name] = round((t_dec1 - t_dec0) / (1e6 * n_eval), 6)

            for i in range(n_eval):
                pkt = pkts[i]
                # Exhaustive single-bit flip across ALL 8*B bits of every packet!
                n_bits_pkt = b_bytes * 8
                for bit_pos in range(n_bits_pkt):
                    total_crc_single_bit_flips += 1
                    bad = bytearray(pkt)
                    bad[bit_pos // 8] ^= 1 << (bit_pos % 8)
                    try:
                        unpack_closed_frame(bytes(bad), MAGIC_EXP1)
                    except CRCError:
                        total_crc_rejected += 1
                    else:
                        raise AssertionError("K05 violation: single-bit CRC-16 flip accepted!")

                p_joint, r_t, c_t, h_hat = decoded_list[i]
                m_err = max(
                    float(np.max(np.abs(p_joint.sum(axis=1) - r_t))),
                    float(np.max(np.abs(p_joint.sum(axis=0) - c_t))),
                )
                if m_err > max_sinkhorn_marg_err:
                    max_sinkhorn_marg_err = m_err

                scores_xdet[b_bytes][m_id, i] = score_xdet_bits_per_photon(h_hat, eval_val[i])
                scores_xdet_direct[b_bytes][m_id, i] = score_direct_joint_bits_per_photon(p_joint, r_t, c_t, eval_val[i])
                scores_same_tx_fit[b_bytes][m_id, i] = score_direct_joint_bits_per_photon(p_joint, r_t, c_t, eval_tx[i])

                # Same-detector 50/50 Binomial photon thinning end-to-end closed packet test
                pkt_th = encode_burst_packet(eval_thin_a[i], m_id, b_bytes, model)
                p_th, r_th, c_th, _h_th = decode_burst_joint_distribution(pkt_th, model)
                scores_thin[b_bytes][m_id, i] = score_direct_joint_bits_per_photon(p_th, r_th, c_th, eval_thin_b[i])

        for i in range(n_eval):
            row: Dict[str, object] = {
                "burst_cluster_id": ev_recs[i]["burst_cluster_id"],
                "bn_id": ev_recs[i]["bn_id"],
                "year": ev_recs[i]["year"],
                "budget_bytes": b_bytes,
                "n_photons_tx": int(ev_recs[i]["n_photons_tx"]),
                "n_photons_val": int(ev_recs[i]["n_photons_val"]),
            }
            for m_id, m_name in enumerate(METHOD_NAMES):
                short = m_name.split("_")[0]
                row[f"{short}_xdet"] = round(float(scores_xdet[b_bytes][m_id, i]), 8)
                row[f"{short}_thin"] = round(float(scores_thin[b_bytes][m_id, i]), 8)
            per_sample_rows.append(row)

    # K15 Negative Control: mismatched / shuffled interaction payloads within photon quartiles
    q_labels = [str(r["stratum"]).split("_")[-1] for r in ev_recs]
    perm = np.arange(n_eval)
    for ql in sorted(set(q_labels)):
        ix = np.flatnonzero(np.array(q_labels) == ql)
        perm[ix] = np.roll(ix, 1)
    assert np.all(perm != np.arange(n_eval))

    shuf_g3_48 = np.zeros(n_eval, dtype=np.float64)
    shuf_g6_48 = np.zeros(n_eval, dtype=np.float64)
    for i in range(n_eval):
        _, _, _, h3_p = decode_burst_components(encode_burst_packet(eval_tx[int(perm[i])], 3, 48, model), model)
        _, _, _, h6_p = decode_burst_components(encode_burst_packet(eval_tx[int(perm[i])], 6, 48, model), model)
        shuf_g3_48[i] = score_xdet_bits_per_photon(h3_p, eval_val[i])
        shuf_g6_48[i] = score_xdet_bits_per_photon(h6_p, eval_val[i])

    # Layer-2 96 B evaluation
    layer2_res = evaluate_layer2_96b(eval_tx, eval_val, cal_tx, cal_val, model)
    total_crc_single_bit_flips += int(layer2_res["layer2_crc16_single_bit_flips_rejected"])
    total_crc_rejected += int(layer2_res["layer2_crc16_single_bit_flips_rejected"])

    # Pre-registered H1 & K06/K07/K08 gate checks at primary 48 B budget
    # Select best 2D/Hybrid model (G6, G7) vs best 1D/2-Template classical assassin (G2..G5) on dev_cal!
    cal_means_48 = {}
    for m_id in range(8):
        cal_means_48[m_id] = float(
            np.mean(
                [
                    score_xdet_bits_per_photon(
                        decode_burst_components(encode_burst_packet(cal_tx[i], m_id, 48, model), model)[3],
                        cal_val[i],
                    )
                    for i in range(cal_tx.shape[0])
                ]
            )
        )
    best_2d_id = max((6, 7), key=lambda m: cal_means_48[m])
    best_1d_id = max((2, 3, 4, 5), key=lambda m: cal_means_48[m])

    diff_h1_xdet_48 = scores_xdet[48][best_2d_id] - scores_xdet[48][best_1d_id]
    diff_h1_thin_48 = scores_thin[48][best_2d_id] - scores_thin[48][best_1d_id]
    ci_h1_xdet_48 = paired_bootstrap_ci(diff_h1_xdet_48)
    ci_h1_thin_48 = paired_bootstrap_ci(diff_h1_thin_48)

    # Also record direct G6_2D_Haar vs G3_Dynamic1D_HaarTilt_Rank1 head-to-head across 48 B and 96 B!
    ci_g6_minus_g3_xdet_48 = paired_bootstrap_ci(scores_xdet[48][6] - scores_xdet[48][3])
    ci_g6_minus_g3_thin_48 = paired_bootstrap_ci(scores_thin[48][6] - scores_thin[48][3])
    ci_g6_minus_g3_xdet_96 = paired_bootstrap_ci(scores_xdet[96][6] - scores_xdet[96][3])
    ci_g3_minus_g1_xdet_48 = paired_bootstrap_ci(scores_xdet[48][3] - scores_xdet[48][1])
    ci_g3_minus_g2_xdet_48 = paired_bootstrap_ci(scores_xdet[48][3] - scores_xdet[48][2])

    h1_pass = (
        ci_h1_xdet_48["mean"] >= eps_gamma
        and ci_h1_xdet_48["ci_9875_low"] > 0.0
        and ci_h1_thin_48["mean"] >= eps_gamma
        and ci_h1_thin_48["ci_9875_low"] > 0.0
    )

    g2_share_of_g3 = float(scores_xdet[48][2].mean() / max(scores_xdet[48][3].mean(), 1e-12))
    k06_triggered = not h1_pass
    k07_triggered = (float(scores_xdet[48][best_1d_id].mean()) <= 0.0) or (float(scores_thin[48][best_1d_id].mean()) <= 0.0)
    k08_triggered = g2_share_of_g3 >= 0.90
    k15_triggered = (float(shuf_g3_48.mean()) >= 0.0) or (float(shuf_g6_48.mean()) >= 0.0)

    # Layer-2 H4 check on EXP1 (rho=0.0 primary i.i.d. erasure & max across rho)
    l2_gnet_rho0 = layer2_res["correlated_erasure_and_billed_9B_feedback"]["rho_0.0"]["G_net_feedback_minus_stateless_envelope"]
    exp1_l2_feedback_net_positive = l2_gnet_rho0["mean"] > 0.0 and l2_gnet_rho0["ci_9875_low"] > 0.0

    # Write per-sample CSV log (public sanitized)
    csv_path = RESULTS_DIR / "eval_per_burst_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_sample_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_sample_rows)

    budget_tables: Dict[str, object] = {}
    for b_bytes in (48, 96):
        b_int = 128 if b_bytes == 48 else 320
        m_summary: Dict[str, object] = {}
        for m_id, m_name in enumerate(METHOD_NAMES):
            m_summary[m_name] = {
                "S_xdet_mean": float(scores_xdet[b_bytes][m_id].mean()),
                "S_xdet_median": float(np.median(scores_xdet[b_bytes][m_id])),
                "S_xdet_iqr": [
                    float(np.quantile(scores_xdet[b_bytes][m_id], 0.25)),
                    float(np.quantile(scores_xdet[b_bytes][m_id], 0.75)),
                ],
                "S_xdet_p10_tail": float(np.quantile(scores_xdet[b_bytes][m_id], 0.10)),
                "S_xdet_direct_mean": float(scores_xdet_direct[b_bytes][m_id].mean()),
                "S_thin_mean": float(scores_thin[b_bytes][m_id].mean()),
                "S_thin_median": float(np.median(scores_thin[b_bytes][m_id])),
                "S_same_tx_fit_mean": float(scores_same_tx_fit[b_bytes][m_id].mean()),
                "calibrated_damping": float(model["damping"][(m_id, b_bytes)]),
                "active_nonzero_quantized_coords": (
                    0 if m_id == 0 else (1 if m_id == 1 else int(sum(1 for w in model["widths_map"][f"G{m_id}"][b_int] if w > 0)))
                ),
                "allocated_interaction_bits": (
                    0 if m_id == 0 else (16 if m_id == 1 else int(sum(model["widths_map"][f"G{m_id}"][b_int])))
                ),
            }
        budget_tables[f"{b_bytes}B"] = m_summary

    summary = {
        "round": "R016",
        "experiment": "R016-EXP1",
        "dataset_id": "DS-049",
        "independent_source_unit": "burst_cluster_id (2014-2019 declustered astrophysical GRB)",
        "pool_counts": {
            "dev_train": len(tr_recs),
            "dev_cal": len(cal_recs),
            "dev_eval": n_eval,
            "holdout_locked_untouched": 166,
        },
        "wire_and_forensic_invariants": {
            "exact_packet_lengths_verified": [48, 96, 43, 44, 9],
            "identical_marginal_bytes_across_G0_to_G7": True,
            "max_sinkhorn_marginal_error": max_sinkhorn_marg_err,
            "exhaustive_crc16_single_bit_flips_tested": total_crc_single_bit_flips,
            "exhaustive_crc16_single_bit_flips_rejected": total_crc_rejected,
            "exhaustive_crc16_rejection_rate": total_crc_rejected / max(total_crc_single_bit_flips, 1),
            "pure_bytes_zero_side_channel_decoder": True,
        },
        "train_spectral_svd_energy_share_7modes": model["spectral_singular_values_energy_share"],
        "compute_cost_ledger": {
            "analytical_encoder_MACs_per_burst": encoder_mac_ledger(),
            "measured_single_thread_encode_latency_ms_per_burst": enc_latency_ms,
            "measured_single_thread_decode_sinkhorn_latency_ms_per_burst": dec_latency_ms,
        },
        "results_by_budget": budget_tables,
        "negative_controls_48B_shuffled_payload": {
            "G3_Dynamic1D_Shuffled_S_xdet_mean": float(shuf_g3_48.mean()),
            "G6_2D_Haar_Shuffled_S_xdet_mean": float(shuf_g6_48.mean()),
        },
        "hypothesis_and_pairwise_tests": {
            "eps_gamma_practical_margin_bits_per_photon": eps_gamma,
            "best_2d_selected_on_cal_48B": METHOD_NAMES[best_2d_id],
            "best_1d_assassin_selected_on_cal_48B": METHOD_NAMES[best_1d_id],
            "H1_best2D_minus_best1D_xdet_48B": ci_h1_xdet_48,
            "H1_best2D_minus_best1D_thin_48B": ci_h1_thin_48,
            "G6_2D_Haar_minus_G3_Dynamic1D_Rank1_xdet_48B": ci_g6_minus_g3_xdet_48,
            "G6_2D_Haar_minus_G3_Dynamic1D_Rank1_thin_48B": ci_g6_minus_g3_thin_48,
            "G6_2D_Haar_minus_G3_Dynamic1D_Rank1_xdet_96B": ci_g6_minus_g3_xdet_96,
            "G3_Dynamic1D_Rank1_minus_G1_StaticTilt_xdet_48B": ci_g3_minus_g1_xdet_48,
            "G3_Dynamic1D_Rank1_minus_G2_BgPlusSource_xdet_48B": ci_g3_minus_g2_xdet_48,
            "G2_BgPlusSource_share_of_G3_Dynamic1D_48B": g2_share_of_g3,
            "H1_2D_survives_over_1D_assassins": h1_pass,
        },
        "layer2_96B_erasure_and_billed_9B_feedback": layer2_res,
        "kill_gates": {
            "K01_ds049_size_or_ds045_overlap": False,
            "K04_packet_length_or_side_channel": False,
            "K05_crc16_below_100pct": total_crc_rejected != total_crc_single_bit_flips,
            "K06_1D_assassin_matches_or_beats_2D_Haar": k06_triggered,
            "K07_shot_noise_overfit_vanishes_on_xdet_or_thin": k07_triggered,
            "K08_bg_plus_fixed_source_absorbs_90pct": k08_triggered,
            "K13_exp1_billed_9B_feedback_nonpositive_net_gain": not exp1_l2_feedback_net_positive,
            "K14_missing_compute_ledger": False,
            "K15_shuffled_negative_control_failed_to_degrade": k15_triggered,
        },
        "holdout_firewall": {
            "holdout_read": False,
            "unlock_holdout_for_2d_haar": bool(
                h1_pass and (not k07_triggered) and (not k08_triggered) and (not k15_triggered)
            ),
        },
        "elapsed_wall_seconds": round(time.time() - t0_all, 3),
        "created_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }

    out_json = RESULTS_DIR / "dev_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[R016-EXP1] DONE! H1_pass=", h1_pass, "K06=", k06_triggered, "K08=", k08_triggered, flush=True)
    print(
        "[R016-EXP1] 48B S_xdet means:",
        {k.split("_")[0]: round(v["S_xdet_mean"], 6) for k, v in budget_tables["48B"].items()},
        flush=True,
    )


if __name__ == "__main__":
    main()
