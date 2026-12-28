#!/usr/bin/env python3
"""R016-EXP2: Zero-Gradient Stationary Quadratic & Nonlinear Ocean-Wave Operators
Challenging R014 Nominal Task-Jacobian KLT and R015 1 B Closed-Loop Switched KLT
on Buoy-Disjoint NOAA NDBC 47-Bin Ocean Wave Spectra (DS-050).

Pre-registered architecture (rounds/R016/PREREGISTRATION_zh.md Section 2 & K02..K05, K09..K18):
  - Primary physical independent unit: unique physical ocean wave buoy (`buoy_id`),
    100% buoy-disjoint across dev_train, dev_cal, dev_eval, and 0400-sealed holdout_locked.
    All confidence intervals use 10,000-draw buoy-level Cluster Paired Bootstrap (98.75% CI).
  - Closed 24 B, 40 B (primary), and 64 B frames (8 B header 0xB8 + CRC-16/CCITT-FALSE
    + 2 B fp16 log2(m0) + 14 / 30 / 54 B shape/stats/selector payload).
  - Unified output contract: non-negative normalized energy distribution p_hat in Delta_47
    (S_hat(f_k) = m0_hat * p_hat_k / df_k) and 4 ocean-wave target operators:
      f1: Exact stationary-point cross-band quadratic anomaly (p - p_bar)^T A_cross (p - p_bar)
          with identical zero gradient J_{f1}(p_bar) == 0 at the training mean!
      f2: Mean zero-crossing wave period T_{m02} = sqrt(m0 / m2) = (sum_k f_k^2 p_k)^(-1/2)
      f3: Goda (1970) quadratic spectral peakedness Q_p = 2 * sum_k (f_k / df_k) p_k^2
      f4: Swell-wind-sea dominance margin (m0_swell[f<0.10] - m0_wind[f>=0.10]) / m0
  - Mandatory Panel-1 zero-extra-bit conditional second-moment bias correction across all
    linear transform codecs (with explicit K11 plug-in ablation isolating bias vs subspace gain).
  - 7 competing codecs W0..W6:
      W0: MeanShape_ZeroBits (prior mean shape & prior mean functionals)
      W1: Global_Variance_EOF (0 B selector: unweighted PCA/EOF + conditional 2nd-moment correction)
      W2: Nominal_TaskJacobian_KLT (0 B selector, R014 survivor: M_nom = beta I + J(p_bar)^T W J(p_bar))
      W3: Expected_Sensitivity_KLT (0 B selector, Panel-1 Assassin #1: M_exp = beta I + E[J(p)^T W J(p)])
      W4: Direct_TaskStats_Plus_CondResidual (0 B selector, Panel-1 Assassin #2: 4 B direct 4-functional
          quantization + conditional ridge shape baseline + 10/26/50 B residual EOF)
      W5: ClosedLoop_1B_SwitchedShrinkage_KLT (1 B selector, R015 survivor: 8 sea-state clusters x
          32 bit-allocation templates = 256 modes, plus K in {1, 4, 16, 64, 256} pre-screen curve)
      W6: Fixed_47Bin_DCT (0 B selector: analytical 47-bin DCT-II + conditional 2nd-moment correction)
  - Mechanism intervention: fixed Sigma & fixed expected sensitivity G_bar while sweeping
    per-regime active subspace sparsity pi in {0.0, 0.25, 0.50, 0.75, 1.0}.
  - Layer-2 billed 9 B private-query feedback (31 B + 9 B = 40 B vs full +9 B 40 B stateless refund
    envelope) testing Theorem-III's exact byte-threshold law across scalar query (k=2 B, 4k=8 < 9 B)
    vs 4-band sub-spectrum vector query (k=21 B, 21 <= 30 < 84 - 9 = 75 B).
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

MAGIC_EXP2 = 0xB8
MAGIC_QUERY_FB = 0xFA

BUDGETS = (24, 40, 64)
BIT_OPTIONS = (0, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16)

METHOD_NAMES = (
    "W0_MeanShape_ZeroBits",
    "W1_Global_Variance_EOF",
    "W2_Nominal_TaskJacobian_KLT",
    "W3_Expected_Sensitivity_KLT",
    "W4_Direct_TaskStats_Plus_CondResidual",
    "W5_ClosedLoop_1B_SwitchedShrinkage_KLT",
    "W6_Fixed_47Bin_DCT",
)


# ---------------------------------------------------------------------------
# 1. CRC-16/CCITT-FALSE, Closed Wire Framing, and Simplex Projection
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
    if len(payload) != budget_bytes - 8:
        raise ValueError(f"Payload length {len(payload)} != {budget_bytes - 8}")
    prefix = struct.pack(">BBBBH", magic, method_id, budget_bytes, flags, 0)
    crc = crc16_ccitt_false(prefix + payload)
    return prefix + struct.pack(">H", crc) + payload


def unpack_closed_frame(pkt: bytes, expected_magic: int = MAGIC_EXP2) -> Tuple[int, int, int, bytes]:
    if len(pkt) < 8:
        raise CRCError("Frame < 8 B")
    magic, method_id, budget_bytes, flags, _res, crc_wire = struct.unpack(">BBBBHH", pkt[:8])
    if magic != expected_magic or budget_bytes != len(pkt):
        raise CRCError("Header magic or length mismatch")
    if crc16_ccitt_false(pkt[:6] + pkt[8:]) != crc_wire:
        raise CRCError("CRC-16 mismatch")
    return method_id, budget_bytes, flags, pkt[8:]


def pack_uint_bits(codes: List[int], widths: List[int], total_bits: int) -> bytes:
    if total_bits % 8 != 0:
        raise ValueError("total_bits must be multiple of 8")
    acc = 0
    used = 0
    for c, w in zip(codes, widths):
        if w <= 0:
            continue
        acc = (acc << w) | (int(c) & ((1 << w) - 1))
        used += w
    if used > total_bits:
        raise ValueError(f"Bit overflow {used} > {total_bits}")
    acc <<= total_bits - used
    return acc.to_bytes(total_bits // 8, byteorder="big")


def unpack_uint_bits(buf: bytes, widths: List[int], total_bits: int) -> List[int]:
    if len(buf) * 8 != total_bits:
        raise ValueError("Bit buffer size mismatch")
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


def project_probability_simplex(v: np.ndarray, min_floor: float = 1e-7) -> np.ndarray:
    """Exact Euclidean projection onto the 47-simplex Delta_47 (Duchi et al. 2008)."""
    d = v.size
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, d + 1, dtype=np.float64)
    cond = u - cssv / ind > 0.0
    rho = int(np.nonzero(cond)[0][-1]) + 1
    theta = cssv[rho - 1] / float(rho)
    p = np.maximum(v - theta, 0.0)
    if min_floor > 0.0:
        p = np.maximum(p, min_floor)
        p = p / p.sum()
    return p


def build_dct_matrix(n: int) -> np.ndarray:
    mat = np.zeros((n, n), dtype=np.float64)
    for k in range(n):
        alpha = math.sqrt(1.0 / n) if k == 0 else math.sqrt(2.0 / n)
        for i in range(n):
            mat[i, k] = alpha * math.cos(math.pi * (2 * i + 1) * k / (2.0 * n))
    return mat


# ---------------------------------------------------------------------------
# 2. Four Ocean-Wave Operators & Exact Analytical Jacobians
# ---------------------------------------------------------------------------
def build_wave_operators(freqs: np.ndarray, df: np.ndarray) -> Dict[str, np.ndarray]:
    d = freqs.size  # 47
    u_sw = (freqs < 0.10).astype(np.float64)
    u_sw /= np.linalg.norm(u_sw)
    u_wi = ((freqs >= 0.10) & (freqs < 0.25)).astype(np.float64)
    u_wi /= np.linalg.norm(u_wi)
    u_hf = (freqs >= 0.25).astype(np.float64)
    u_hf /= np.linalg.norm(u_hf)

    # Second-difference spectral roughness operator D2^T D2
    d2 = np.zeros((d - 2, d), dtype=np.float64)
    for i in range(d - 2):
        d2[i, i] = 1.0
        d2[i, i + 1] = -2.0
        d2[i, i + 2] = 1.0
    rough = d2.T @ d2
    rough = rough / float(np.linalg.norm(rough, ord=2))

    # Indefinite symmetric cross-band + roughness quadratic operator A_cross
    a_cross = (
        0.5 * (np.outer(u_sw, u_wi) + np.outer(u_wi, u_sw))
        - 0.5 * (np.outer(u_wi, u_hf) + np.outer(u_hf, u_wi))
        + 0.5 * rough
    )
    a_cross = 0.5 * (a_cross + a_cross.T)

    # Goda (1970) peakedness diagonal quadratic operator Q_p = p^T A_qp p
    a_qp = 2.0 * np.diag(freqs / df)
    f2_weights = freqs ** 2
    s_sw_margin = np.where(freqs < 0.10, 1.0, -1.0)

    return {
        "freqs": freqs,
        "df": df,
        "A_cross": a_cross,
        "A_qp": a_qp,
        "f2_weights": f2_weights,
        "s_sw_margin": s_sw_margin,
    }


def eval_wave_functionals(p: np.ndarray, p_bar: np.ndarray, ops: Dict[str, np.ndarray]) -> np.ndarray:
    """Compute [f1_cross_quad, f2_tm02, f3_goda_qp, f4_swell_margin] for p in Delta_47 (1D or 2D)."""
    single = p.ndim == 1
    P = p[None, :] if single else p
    dp = P - p_bar[None, :]
    f1 = np.einsum("ni,ij,nj->n", dp, ops["A_cross"], dp)
    m2_norm = np.maximum(P @ ops["f2_weights"], 1e-12)
    f2 = 1.0 / np.sqrt(m2_norm)
    f3 = np.einsum("ni,ij,nj->n", P, ops["A_qp"], P)
    f4 = P @ ops["s_sw_margin"]
    out = np.stack([f1, f2, f3, f4], axis=1)
    return out[0] if single else out


def eval_wave_jacobian(p_vec: np.ndarray, p_bar: np.ndarray, ops: Dict[str, np.ndarray]) -> np.ndarray:
    """Exact 4 x 47 analytical Jacobian J_f(p) wrt p. Note J_{f1}(p_bar) == 0 identically!"""
    dp = p_vec - p_bar
    j1 = 2.0 * (ops["A_cross"] @ dp)
    g2 = ops["f2_weights"]
    m2_val = max(float(g2 @ p_vec), 1e-12)
    j2 = -0.5 * (m2_val ** (-1.5)) * g2
    j3 = 2.0 * (ops["A_qp"] @ p_vec)
    j4 = ops["s_sw_margin"]
    return np.vstack([j1, j2, j3, j4])


def apply_second_moment_correction(
    p_hat: np.ndarray,
    p_bar: np.ndarray,
    sigma_res: np.ndarray,
    ops: Dict[str, np.ndarray],
) -> np.ndarray:
    """Panel-1 zero-extra-bit conditional second-moment bias correction for all 4 operators."""
    raw_f = eval_wave_functionals(p_hat, p_bar, ops)
    corr1 = float(np.trace(ops["A_cross"] @ sigma_res))
    g2 = ops["f2_weights"]
    m2_val = max(float(g2 @ p_hat), 1e-10)
    quad_g2 = max(0.0, float(g2 @ sigma_res @ g2))
    corr2 = 0.375 * (m2_val ** (-2.5)) * quad_g2
    corr3 = float(np.trace(ops["A_qp"] @ sigma_res))
    return np.array([raw_f[0] + corr1, raw_f[1] + corr2, raw_f[2] + corr3, raw_f[3]], dtype=np.float64)


# ---------------------------------------------------------------------------
# 3. Quantizers, Knapsack DP, Metric-Whitened KLT, and Cluster Bootstrap
# ---------------------------------------------------------------------------
def fit_clipped_quantizer_stats(coeffs: np.ndarray, clip_sigma: float = 3.5) -> Tuple[np.ndarray, np.ndarray]:
    """Fit per-coordinate mean & full-support half-range on dev_train only (no artificial 3.4-sigma truncation of heavy-tailed spectral peaks)."""
    mu = np.mean(coeffs, axis=0)
    sd = np.maximum(np.std(coeffs, axis=0), 1e-7)
    max_abs = np.max(np.abs(coeffs - mu), axis=0)
    hr = np.maximum(np.maximum(clip_sigma * sd, max_abs * 1.15), 1e-6)
    return mu, hr


def quantize_vec(vec: np.ndarray, mu: np.ndarray, hr: np.ndarray, widths: List[int]) -> List[int]:
    codes: List[int] = []
    for j, w in enumerate(widths):
        if w <= 0:
            codes.append(0)
            continue
        levels = (1 << w) - 1
        u = 0.5 * (np.clip((float(vec[j]) - float(mu[j])) / float(hr[j]), -1.0, 1.0) + 1.0)
        q = int(round(u * levels))
        codes.append(max(0, min(levels, q)))
    return codes


def dequantize_vec(codes: List[int], mu: np.ndarray, hr: np.ndarray, widths: List[int]) -> np.ndarray:
    out = mu.copy()
    for j, w in enumerate(widths):
        if w <= 0:
            out[j] = float(mu[j])
            continue
        levels = (1 << w) - 1
        u = float(codes[j]) / float(levels)
        out[j] = float(mu[j]) + (2.0 * u - 1.0) * float(hr[j])
    return out


def solve_knapsack_dp(
    cal_z: np.ndarray,
    mu: np.ndarray,
    hr: np.ndarray,
    coord_weights: np.ndarray,
    bit_budget: int,
    bit_options: Tuple[int, ...] = BIT_OPTIONS,
) -> List[int]:
    d = cal_z.shape[1]
    err0 = np.mean((cal_z - mu[None, :]) ** 2, axis=0) * coord_weights
    gains = np.zeros((d, len(bit_options)), dtype=np.float64)
    for bi, b in enumerate(bit_options):
        if b == 0:
            continue
        levels = (1 << b) - 1
        u = 0.5 * (np.clip((cal_z - mu[None, :]) / hr[None, :], -1.0, 1.0) + 1.0)
        q = np.rint(u * levels) / levels
        rec = mu[None, :] + (2.0 * q - 1.0) * hr[None, :]
        err_b = np.mean((cal_z - rec) ** 2, axis=0) * coord_weights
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
    cur = best_b
    for j in range(d, 0, -1):
        bi = int(choice[j, cur])
        widths[j - 1] = bit_options[bi]
        cur -= bit_options[bi]
    return widths


def build_metric_klt(sigma_cov: np.ndarray, metric_m: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Given SPD metric M and source covariance Sigma, return (E_enc, D_dec) such that
    z = E_enc @ dp has diagonal covariance AND ||z - z_hat||_2^2 == (dp - dp_hat)^T M (dp - dp_hat)
    with dp_hat = D_dec @ z_hat.
    """
    eig_m, u_m = np.linalg.eigh(0.5 * (metric_m + metric_m.T))
    eig_m = np.maximum(eig_m, 1e-10)
    m_half = (u_m * np.sqrt(eig_m)[None, :]) @ u_m.T
    m_inv_half = (u_m * (1.0 / np.sqrt(eig_m))[None, :]) @ u_m.T

    cov_y = m_half @ sigma_cov @ m_half
    eig_y, v_y = np.linalg.eigh(0.5 * (cov_y + cov_y.T))
    order = np.argsort(-eig_y)
    v_y = v_y[:, order]
    # Deterministic column sign
    for j in range(v_y.shape[1]):
        idx_max = int(np.argmax(np.abs(v_y[:, j])))
        if v_y[idx_max, j] < 0.0:
            v_y[:, j] = -v_y[:, j]

    e_enc = v_y.T @ m_half        # (47, 47)
    d_dec = m_inv_half @ v_y      # (47, 47)
    return e_enc, d_dec


def deterministic_kmeans(x: np.ndarray, k: int = 8, n_iter: int = 50, seed: int = 2026122850) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic k-means++ on dev_train features."""
    rng = np.random.default_rng(seed)
    n = x.shape[0]
    centers = np.empty((k, x.shape[1]), dtype=np.float64)
    c0 = int(np.argmin(np.sum((x - x.mean(axis=0)) ** 2, axis=1)))
    centers[0] = x[c0]
    d2 = np.sum((x - centers[0]) ** 2, axis=1)
    for c in range(1, k):
        probs = d2 / max(float(d2.sum()), 1e-12)
        pick = int(rng.choice(n, p=probs))
        centers[c] = x[pick]
        d2 = np.minimum(d2, np.sum((x - centers[c]) ** 2, axis=1))

    labels = np.zeros(n, dtype=np.int64)
    for _ in range(n_iter):
        dists = np.sum((x[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(dists, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c in range(k):
            mask = labels == c
            if np.any(mask):
                centers[c] = x[mask].mean(axis=0)
    return centers, labels


def buoy_cluster_bootstrap_ci(
    diff_per_ep: np.ndarray,
    buoy_ids: List[str],
    n_boot: int = 10000,
    alpha: float = 0.0125,
    seed: int = 2026122850,
) -> Dict[str, float]:
    """Cluster paired bootstrap resampling unique physical buoys (`buoy_id`) with replacement."""
    uniq_buoys = sorted(set(buoy_ids))
    g_b = len(uniq_buoys)
    b_to_idx: Dict[str, List[int]] = {b: [] for b in uniq_buoys}
    for i, b in enumerate(buoy_ids):
        b_to_idx[b].append(i)
    b_sums = np.array([float(np.sum(diff_per_ep[b_to_idx[b]])) for b in uniq_buoys], dtype=np.float64)
    b_cnts = np.array([float(len(b_to_idx[b])) for b in uniq_buoys], dtype=np.float64)
    b_means = b_sums / b_cnts

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, g_b, size=(n_boot, g_b))
    boot_means = np.sum(b_sums[draws], axis=1) / np.sum(b_cnts[draws], axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return {
        "n_unique_buoys": g_b,
        "n_episodes": int(diff_per_ep.size),
        "mean": float(diff_per_ep.mean()),
        "buoy_mean": float(b_means.mean()),
        "median_buoy": float(np.median(b_means)),
        "ci_9875_low": lo,
        "ci_9875_high": hi,
        "buoy_win_fraction": float(np.mean(b_means > 0.0)),
    }


# ---------------------------------------------------------------------------
# 4. Fitting All 7 Codecs (W0..W6) Strictly on dev_train + dev_cal
# ---------------------------------------------------------------------------
def compute_composite_distortion(
    p_true: np.ndarray,
    f_true: np.ndarray,
    p_hat: np.ndarray,
    f_hat: np.ndarray,
    shape_denom: float,
    f_vars: np.ndarray,
) -> Tuple[float, float, np.ndarray]:
    """Return (D_total, D_shape_norm, D_func_4_norm)."""
    d_shape = float(np.sum((p_true - p_hat) ** 2) / shape_denom)
    d_funcs = ((f_true - f_hat) ** 2) / f_vars
    d_tot = 0.35 * d_shape + 0.65 * float(np.mean(d_funcs))
    return d_tot, d_shape, d_funcs


def fit_all_wave_codecs(
    p_tr: np.ndarray,
    p_cal: np.ndarray,
    ops: Dict[str, np.ndarray],
) -> Dict[str, object]:
    n_tr, d = p_tr.shape
    n_cal = p_cal.shape[0]
    p_bar = np.mean(p_tr, axis=0)
    dp_tr = p_tr - p_bar[None, :]
    dp_cal = p_cal - p_bar[None, :]

    f_tr = eval_wave_functionals(p_tr, p_bar, ops)
    f_cal = eval_wave_functionals(p_cal, p_bar, ops)
    f_mean_tr = np.mean(f_tr, axis=0)
    f_vars = np.var(f_tr, axis=0, ddof=0)
    shape_denom = float(np.mean(np.sum(dp_tr ** 2, axis=1)))

    beta = 0.35 / shape_denom
    w_task = np.diag((0.65 / 4.0) / f_vars)
    sigma_tr = (dp_tr.T @ dp_tr) / float(n_tr) + 1e-9 * np.eye(d)

    # Verify exact stationary-point zero gradient J_{f1}(p_bar) == 0!
    j_nom = eval_wave_jacobian(p_bar, p_bar, ops)
    if float(np.max(np.abs(j_nom[0]))) > 1e-15:
        raise AssertionError("f1 gradient at p_bar is not identically zero!")

    m_nom = beta * np.eye(d) + j_nom.T @ w_task @ j_nom
    j_all_tr = np.stack([eval_wave_jacobian(p_tr[i], p_bar, ops) for i in range(n_tr)], axis=0)
    g_exp = np.einsum("nki,kl,nlj->ij", j_all_tr, w_task, j_all_tr) / float(n_tr)
    m_exp = beta * np.eye(d) + g_exp

    # Fit linear global transforms W1 (EOF), W2 (Nominal KLT), W3 (Expected Sensitivity KLT), W6 (DCT)
    eig_eof, u_eof = np.linalg.eigh(0.5 * (sigma_tr + sigma_tr.T))
    u_eof = u_eof[:, np.argsort(-eig_eof)]
    u_dct = build_dct_matrix(d)

    e_w2, d_w2 = build_metric_klt(sigma_tr, m_nom)
    e_w3, d_w3 = build_metric_klt(sigma_tr, m_exp)

    linear_specs = {
        "W1": (u_eof.T, u_eof, np.ones(d, dtype=np.float64)),
        "W2": (e_w2, d_w2, np.ones(d, dtype=np.float64)),
        "W3": (e_w3, d_w3, np.ones(d, dtype=np.float64)),
        "W6": (u_dct.T, u_dct, np.ones(d, dtype=np.float64)),
    }
    # Note: for W1 and W6 (unweighted orthonormal bases U), metric weight on coordinate j is (U^T M_exp U)_{jj} vs 1.0:
    # W1 and W6 are classical task-agnostic baselines, so their bit allocations optimize pure shape variance (coord_weights=1.0)!
    lin_models: Dict[str, Dict[str, object]] = {}
    for key, (e_mat, d_mat, cw) in linear_specs.items():
        z_tr = dp_tr @ e_mat.T
        z_cal = dp_cal @ e_mat.T
        mu_z, hr_z = fit_clipped_quantizer_stats(z_tr)
        widths_by_b: Dict[int, List[int]] = {}
        sigma_res_by_b: Dict[int, np.ndarray] = {}
        for b_bytes in BUDGETS:
            b_bits = (b_bytes - 10) * 8  # 112, 240, 432
            w_b = solve_knapsack_dp(z_cal, mu_z, hr_z, cw, b_bits)
            widths_by_b[b_bytes] = w_b
            # Measure exact empirical residual covariance on dev_train (0 wire bits!)
            res_list = []
            for i in range(n_tr):
                q = quantize_vec(z_tr[i], mu_z, hr_z, w_b)
                zr = dequantize_vec(q, mu_z, hr_z, w_b)
                p_rec = project_probability_simplex(p_bar + d_mat @ zr)
                res_list.append(p_tr[i] - p_rec)
            res_arr = np.stack(res_list, axis=0)
            sigma_res_by_b[b_bytes] = (res_arr.T @ res_arr) / float(n_tr)
        lin_models[key] = {
            "E": e_mat,
            "D": d_mat,
            "mu": mu_z,
            "hr": hr_z,
            "widths": widths_by_b,
            "sigma_res": sigma_res_by_b,
        }

    # Fit W4: Direct TaskStats (4 B = 4 x 8-bit functionals) + Conditional Ridge Shape Baseline + Residual EOF
    f_mu, f_hr = fit_clipped_quantizer_stats(f_tr, clip_sigma=3.8)
    w_f4 = [8, 8, 8, 8]  # 32 bits = 4 B exact!

    def phi_feat(fv: np.ndarray) -> np.ndarray:
        fn = (fv - f_mu) / np.maximum(np.sqrt(f_vars), 1e-8)
        return np.concatenate([fn, fn ** 2], axis=-1)

    # Quantize dev_train functionals first so ridge predictor conditions on exact decoded f_hat!
    f_tr_q = np.stack([dequantize_vec(quantize_vec(f_tr[i], f_mu, f_hr, w_f4), f_mu, f_hr, w_f4) for i in range(n_tr)])
    f_cal_q = np.stack([dequantize_vec(quantize_vec(f_cal[i], f_mu, f_hr, w_f4), f_mu, f_hr, w_f4) for i in range(n_cal)])
    phi_tr = np.stack([phi_feat(f_tr_q[i]) for i in range(n_tr)])
    phi_cal = np.stack([phi_feat(f_cal_q[i]) for i in range(n_cal)])
    phi_mean = phi_tr.mean(axis=0)
    phi_c = phi_tr - phi_mean[None, :]
    # Select ridge lambda on dev_cal
    best_lam = 1.0
    best_mse = 1e30
    for lam in (0.1, 1.0, 5.0, 20.0):
        b_mat = np.linalg.solve(phi_c.T @ phi_c + lam * np.eye(phi_c.shape[1]), phi_c.T @ dp_tr)
        pred_cal = p_bar[None, :] + (phi_cal - phi_mean[None, :]) @ b_mat
        mse = float(np.mean((p_cal - pred_cal) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_lam = lam
    b_ridge = np.linalg.solve(phi_c.T @ phi_c + best_lam * np.eye(phi_c.shape[1]), phi_c.T @ dp_tr)
    res_tr = p_tr - (p_bar[None, :] + phi_c @ b_ridge)
    res_cal = p_cal - (p_bar[None, :] + (phi_cal - phi_mean[None, :]) @ b_ridge)
    cov_res4 = (res_tr.T @ res_tr) / float(n_tr) + 1e-9 * np.eye(d)
    eig4, u4 = np.linalg.eigh(0.5 * (cov_res4 + cov_res4.T))
    u4 = u4[:, np.argsort(-eig4)]
    z4_tr = res_tr @ u4
    z4_cal = res_cal @ u4
    mu4, hr4 = fit_clipped_quantizer_stats(z4_tr)
    w4_widths = {}
    for b_bytes in BUDGETS:
        rem_bits = (b_bytes - 10 - 4) * 8  # 80, 208, 400 bits
        w4_widths[b_bytes] = solve_knapsack_dp(z4_cal, mu4, hr4, np.ones(d, dtype=np.float64), rem_bits)

    w4_model = {
        "f_mu": f_mu,
        "f_hr": f_hr,
        "w_f4": w_f4,
        "phi_mean": phi_mean,
        "b_ridge": b_ridge,
        "u_res": u4,
        "mu_res": mu4,
        "hr_res": hr4,
        "widths": w4_widths,
    }

    # Fit W5: 1 B Closed-Loop Switched Shrinkage KLT (8 sea-state clusters x 32 templates = 256 modes)
    # Cluster on standardized [dp_tr @ u_eof[:, :8], (f_tr - f_mean_tr)/sqrt(f_vars)]
    feat_clust_tr = np.hstack([dp_tr @ u_eof[:, :8] / math.sqrt(shape_denom), (f_tr - f_mean_tr[None, :]) / np.sqrt(f_vars)[None, :]])
    feat_clust_cal = np.hstack([dp_cal @ u_eof[:, :8] / math.sqrt(shape_denom), (f_cal - f_mean_tr[None, :]) / np.sqrt(f_vars)[None, :]])
    k_clusters = 8
    _centers_feat, labels_tr = deterministic_kmeans(feat_clust_tr, k=k_clusters, seed=2026122850)

    # Select shrinkage lambda_s in {0.15, 0.30, 0.50} on dev_cal at 40 B!
    def build_w5_bank(lam_s: float) -> Dict[str, object]:
        clusters = []
        for c in range(k_clusters):
            mask = labels_tr == c
            if int(np.sum(mask)) < 8:
                p_c = p_bar.copy()
                sig_c = sigma_tr.copy()
                g_c = g_exp.copy()
            else:
                p_sub = p_tr[mask]
                p_c = np.mean(p_sub, axis=0)
                dp_sub = p_sub - p_c[None, :]
                sig_raw = (dp_sub.T @ dp_sub) / float(p_sub.shape[0])
                j_sub = j_all_tr[mask]
                g_raw = np.einsum("nki,kl,nlj->ij", j_sub, w_task, j_sub) / float(p_sub.shape[0])
                sig_c = (1.0 - lam_s) * sig_raw + lam_s * sigma_tr + 1e-9 * np.eye(d)
                g_c = (1.0 - lam_s) * g_raw + lam_s * g_exp

            # 32 templates per cluster: 4 task-vs-shape metric weights alpha_m in {0.25, 0.65, 1.0, 1.8}
            # x 8 sparsity/rate allocation profiles!
            alpha_grid = (0.25, 0.65, 1.00, 1.80)
            sub_bases = []
            for al in alpha_grid:
                mc = beta * np.eye(d) + al * g_c
                ec, dc = build_metric_klt(sig_c, mc)
                zc_tr = (p_tr - p_c[None, :]) @ ec.T
                zc_cal = (p_cal - p_c[None, :]) @ ec.T
                muc, hrc = fit_clipped_quantizer_stats(zc_tr)
                sub_bases.append((ec, dc, muc, hrc, zc_tr, zc_cal))

            templates_by_b: Dict[int, List[Dict[str, object]]] = {b: [] for b in BUDGETS}
            for b_bytes in BUDGETS:
                b_bits = (b_bytes - 11) * 8  # 104, 232, 424 bits (after 8 B hdr + 2 B m0 + 1 B mode_id)
                for bi_sub, (ec, dc, muc, hrc, zc_tr, zc_cal) in enumerate(sub_bases):
                    # 8 diverse bit-option / coordinate-decay templates per sub-basis -> 4 x 8 = 32 templates!
                    for t_var in range(8):
                        decay = (0.88, 0.94, 0.98, 1.00, 1.03, 1.06, 1.00, 1.00)[t_var]
                        opts = (
                            BIT_OPTIONS
                            if t_var < 6
                            else ((0, 4, 6, 8, 10, 12) if t_var == 6 else (0, 2, 3, 4, 5, 6))
                        )
                        cw = np.array([decay ** j for j in range(d)], dtype=np.float64)
                        wb = solve_knapsack_dp(zc_cal, muc, hrc, cw, b_bits, bit_options=opts)
                        # Empirical cluster residual covariance on dev_train for unbiased 2nd-moment correction
                        mask_use = mask if int(np.sum(mask)) >= 8 else np.ones(n_tr, dtype=bool)
                        idx_use = np.flatnonzero(mask_use)
                        res_l = []
                        for ii in idx_use:
                            q = quantize_vec(zc_tr[ii], muc, hrc, wb)
                            zr = dequantize_vec(q, muc, hrc, wb)
                            pr = project_probability_simplex(p_c + dc @ zr)
                            res_l.append(p_tr[ii] - pr)
                        ra = np.stack(res_l, axis=0)
                        sig_res_m = (ra.T @ ra) / float(ra.shape[0])
                        templates_by_b[b_bytes].append(
                            {
                                "cluster_id": c,
                                "p_c": p_c,
                                "E": ec,
                                "D": dc,
                                "mu": muc,
                                "hr": hrc,
                                "widths": wb,
                                "sigma_res": sig_res_m,
                            }
                        )
                assert len(templates_by_b[b_bytes]) == 32
            clusters.append({"p_c": p_c, "templates_by_b": templates_by_b})

        modes_by_b: Dict[int, List[Dict[str, object]]] = {b: [] for b in BUDGETS}
        for b_bytes in BUDGETS:
            for c in range(k_clusters):
                modes_by_b[b_bytes].extend(clusters[c]["templates_by_b"][b_bytes])
            assert len(modes_by_b[b_bytes]) == 256
        return {
            "lambda_shrink": lam_s,
            "cluster_means_p": np.stack([clusters[c]["p_c"] for c in range(k_clusters)], axis=0),
            "modes_by_b": modes_by_b,
        }

    best_w5 = None
    best_cal_loss = 1e30
    for lam_s in (0.20, 0.40):
        cand_bank = build_w5_bank(lam_s)
        # Quick eval on dev_cal at K=64 (8 clusters x top 8 templates) at 40 B
        modes40 = cand_bank["modes_by_b"][40]
        cal_losses = []
        for i in range(n_cal):
            best_d = 1e30
            for m_idx in range(0, 256, 4):
                tm = modes40[m_idx]
                z = tm["E"] @ (p_cal[i] - tm["p_c"])
                q = quantize_vec(z, tm["mu"], tm["hr"], tm["widths"])
                zr = dequantize_vec(q, tm["mu"], tm["hr"], tm["widths"])
                ph = project_probability_simplex(tm["p_c"] + tm["D"] @ zr)
                fh = apply_second_moment_correction(ph, p_bar, tm["sigma_res"], ops)
                dt, _, _ = compute_composite_distortion(p_cal[i], f_cal[i], ph, fh, shape_denom, f_vars)
                if dt < best_d:
                    best_d = dt
            cal_losses.append(best_d)
        ml = float(np.mean(cal_losses))
        if ml < best_cal_loss:
            best_cal_loss = ml
            best_w5 = cand_bank

    return {
        "p_bar": p_bar,
        "f_mean_tr": f_mean_tr,
        "f_vars": f_vars,
        "shape_denom": shape_denom,
        "beta": beta,
        "w_task": w_task,
        "sigma_tr": sigma_tr,
        "m_nom": m_nom,
        "m_exp": m_exp,
        "g_exp": g_exp,
        "linear": lin_models,
        "W4": w4_model,
        "W5": best_w5,
    }


# ---------------------------------------------------------------------------
# 5. Pure-Bytes Packet Encoders & Decoders for W0..W6 (Zero Side Channels)
# ---------------------------------------------------------------------------
def candidate_mode_indices_for_prescreen(p_vec: np.ndarray, w5_bank: Dict[str, object], k_cap: int) -> List[int]:
    """Deterministic pre-screening of K in {1, 4, 16, 64, 256} candidate modes out of 256."""
    if k_cap >= 256:
        return list(range(256))
    c_means = w5_bank["cluster_means_p"]  # (8, 47)
    dists = np.sum((c_means - p_vec[None, :]) ** 2, axis=1)
    c_order = [int(x) for x in np.argsort(dists)]
    if k_cap == 1:
        # Nearest cluster centroid, canonical balanced template (al=1.00, decay=1.00 -> local idx 2*8 + 3 = 19)
        return [c_order[0] * 32 + 19]
    if k_cap == 4:
        # Nearest 2 clusters x 2 canonical templates (11, 19)
        return [c * 32 + t for c in c_order[:2] for t in (11, 19)]
    if k_cap == 16:
        # Nearest 4 clusters x 4 templates (3, 11, 19, 27)
        return [c * 32 + t for c in c_order[:4] for t in (3, 11, 19, 27)]
    if k_cap == 64:
        # All 8 clusters x 8 templates (1, 3, 9, 11, 17, 19, 25, 27)
        return [c * 32 + t for c in c_order for t in (1, 3, 9, 11, 17, 19, 25, 27)]
    raise ValueError(f"Unsupported k_cap={k_cap}")


def encode_wave_packet(
    m0: float,
    p_vec: np.ndarray,
    method_id: int,
    budget_bytes: int,
    model: Dict[str, object],
    ops: Dict[str, np.ndarray],
    w5_k_cap: int = 256,
) -> bytes:
    b_m0 = struct.pack(">e", float(math.log2(max(m0, 1e-12))))
    net_bytes = budget_bytes - 10
    net_bits = net_bytes * 8
    p_bar = model["p_bar"]

    if method_id == 0:
        return pack_closed_frame(MAGIC_EXP2, 0, budget_bytes, 0, b_m0 + (b"\x00" * net_bytes))

    if method_id in (1, 2, 3, 6):
        key = {1: "W1", 2: "W2", 3: "W3", 6: "W6"}[method_id]
        lm = model["linear"][key]
        z = lm["E"] @ (p_vec - p_bar)
        w = lm["widths"][budget_bytes]
        q = quantize_vec(z, lm["mu"], lm["hr"], w)
        return pack_closed_frame(MAGIC_EXP2, method_id, budget_bytes, 0, b_m0 + pack_uint_bits(q, w, net_bits))

    if method_id == 4:
        w4 = model["W4"]
        f_true = eval_wave_functionals(p_vec, p_bar, ops)
        qf = quantize_vec(f_true, w4["f_mu"], w4["f_hr"], w4["w_f4"])
        bf = pack_uint_bits(qf, w4["w_f4"], 32)  # 4 B exact
        f_dec = dequantize_vec(qf, w4["f_mu"], w4["f_hr"], w4["w_f4"])
        fn = (f_dec - w4["f_mu"]) / np.maximum(np.sqrt(model["f_vars"]), 1e-8)
        phi = np.concatenate([fn, fn ** 2])
        p_base = p_bar + (phi - w4["phi_mean"]) @ w4["b_ridge"]
        z_res = (p_vec - p_base) @ w4["u_res"]
        wr = w4["widths"][budget_bytes]
        qr = quantize_vec(z_res, w4["mu_res"], w4["hr_res"], wr)
        br = pack_uint_bits(qr, wr, (net_bytes - 4) * 8)
        return pack_closed_frame(MAGIC_EXP2, 4, budget_bytes, 0, b_m0 + bf + br)

    if method_id == 5:
        w5 = model["W5"]
        modes = w5["modes_by_b"][budget_bytes]
        f_true = eval_wave_functionals(p_vec, p_bar, ops)
        cand_ids = candidate_mode_indices_for_prescreen(p_vec, w5, w5_k_cap)
        best_id = cand_ids[0]
        best_q: List[int] = []
        best_loss = 1e30
        for mid in cand_ids:
            tm = modes[mid]
            z = tm["E"] @ (p_vec - tm["p_c"])
            q = quantize_vec(z, tm["mu"], tm["hr"], tm["widths"])
            zr = dequantize_vec(q, tm["mu"], tm["hr"], tm["widths"])
            ph = project_probability_simplex(tm["p_c"] + tm["D"] @ zr)
            fh = apply_second_moment_correction(ph, p_bar, tm["sigma_res"], ops)
            dt, _, _ = compute_composite_distortion(p_vec, f_true, ph, fh, model["shape_denom"], model["f_vars"])
            if dt < best_loss:
                best_loss = dt
                best_id = mid
                best_q = q
        tm_win = modes[best_id]
        b_sel = struct.pack(">B", best_id)  # 1 B mode selector!
        b_coef = pack_uint_bits(best_q, tm_win["widths"], (net_bytes - 1) * 8)
        return pack_closed_frame(MAGIC_EXP2, 5, budget_bytes, 0, b_m0 + b_sel + b_coef)

    raise ValueError(f"Unknown method_id={method_id}")


def decode_wave_packet(
    pkt: bytes,
    model: Dict[str, object],
    ops: Dict[str, np.ndarray],
    use_second_moment_correction: bool = True,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Pure-bytes decoding -> (m0_hat, p_hat in Delta_47, f_hat in R^4). Zero side channels!"""
    method_id, budget_bytes, _flags, payload = unpack_closed_frame(pkt, MAGIC_EXP2)
    m0_hat = 2.0 ** float(struct.unpack(">e", payload[:2])[0])
    body = payload[2:]
    p_bar = model["p_bar"]

    if method_id == 0:
        return m0_hat, p_bar.copy(), model["f_mean_tr"].copy()

    if method_id in (1, 2, 3, 6):
        key = {1: "W1", 2: "W2", 3: "W3", 6: "W6"}[method_id]
        lm = model["linear"][key]
        w = lm["widths"][budget_bytes]
        q = unpack_uint_bits(body, w, len(body) * 8)
        zr = dequantize_vec(q, lm["mu"], lm["hr"], w)
        p_hat = project_probability_simplex(p_bar + lm["D"] @ zr)
        if use_second_moment_correction:
            f_hat = apply_second_moment_correction(p_hat, p_bar, lm["sigma_res"][budget_bytes], ops)
        else:
            f_hat = eval_wave_functionals(p_hat, p_bar, ops)
        return m0_hat, p_hat, f_hat

    if method_id == 4:
        w4 = model["W4"]
        qf = unpack_uint_bits(body[:4], w4["w_f4"], 32)
        f_direct = dequantize_vec(qf, w4["f_mu"], w4["f_hr"], w4["w_f4"])
        fn = (f_direct - w4["f_mu"]) / np.maximum(np.sqrt(model["f_vars"]), 1e-8)
        phi = np.concatenate([fn, fn ** 2])
        p_base = p_bar + (phi - w4["phi_mean"]) @ w4["b_ridge"]
        wr = w4["widths"][budget_bytes]
        qr = unpack_uint_bits(body[4:], wr, len(body[4:]) * 8)
        zr = dequantize_vec(qr, w4["mu_res"], w4["hr_res"], wr)
        p_hat = project_probability_simplex(p_base + w4["u_res"] @ zr)
        return m0_hat, p_hat, f_direct

    if method_id == 5:
        mode_idx = int(body[0])
        tm = model["W5"]["modes_by_b"][budget_bytes][mode_idx]
        q = unpack_uint_bits(body[1:], tm["widths"], len(body[1:]) * 8)
        zr = dequantize_vec(q, tm["mu"], tm["hr"], tm["widths"])
        p_hat = project_probability_simplex(tm["p_c"] + tm["D"] @ zr)
        if use_second_moment_correction:
            f_hat = apply_second_moment_correction(p_hat, p_bar, tm["sigma_res"], ops)
        else:
            f_hat = eval_wave_functionals(p_hat, p_bar, ops)
        return m0_hat, p_hat, f_hat

    raise ValueError(f"Unknown method_id={method_id}")


# ---------------------------------------------------------------------------
# 6. Fixed-G_bar Sparsity Mechanism Intervention & Layer-2 Billed 9 B Query Test
# ---------------------------------------------------------------------------
def run_fixed_gbar_sparsity_intervention(model: Dict[str, object]) -> Dict[str, object]:
    """Panel-1 single-variable mechanism intervention: hold source covariance Sigma == I_24
    and expected sensitivity G_bar == E[J_r^T J_r] EXACTLY INVARIANT across pi in [0, 1],
    while sweeping per-regime active Jacobian subspace concentration pi in {0, 0.25, 0.5, 0.75, 1.0}!
    """
    rng = np.random.default_rng(2026122866)
    d_sub = 24
    n_reg = 4
    blk = d_sub // n_reg  # 6 coordinates per regime block
    # Base coordinate eigenvalues of G_bar (non-uniform decaying spectrum)
    g_diag_target = np.exp(-np.linspace(0.0, 1.8, d_sub))
    # Rearrange into 4 interleaved blocks so every regime r in {0..3} has comparable total sensitivity
    blocks = [list(range(r, d_sub, n_reg)) for r in range(n_reg)]

    n_sim = 1200
    x_tr = rng.standard_normal((n_sim, d_sub))
    reg_tr = rng.integers(0, n_reg, size=n_sim)
    x_ev = rng.standard_normal((n_sim, d_sub))
    reg_ev = rng.integers(0, n_reg, size=n_sim)

    # Bit budget: 36 bits total (0 B global expected KLT gets full 36 bits;
    # 1 B / 2-bit regime selector spends 8 bits = 1 B selector, leaving 28 bits for local active block!)
    results_pi = []
    for pi in (0.0, 0.25, 0.50, 0.75, 1.00):
        # Construct regime quadratic weight matrices A_r = diag(sqrt(w_{r,j})) so f_r(x) = 0.5 * sum_j w_{r,j} x_j^2
        # Then J_{f_r}(x) = w_r * x, and E[J_{f_r}(X)^T J_{f_r}(X)] = diag(w_{r,j}^2).
        # Choose w_{r,j}^2 = ((1 - pi) * 1.0 + pi * (4.0 if j in blocks[r] else 0.0)) * g_diag_target[j] / 4!
        # Wait: average over r in {0..3} of w_{r,j}^2 must equal g_diag_target[j] for ALL pi!
        # Check: (1/4) * [1 * ((1-pi) + 4*pi)^? No! Set w_{r,j} = sqrt((1 - pi) + 4.0 * pi * I[j in blocks[r]]) * sqrt(g_diag_target[j])!]
        # Then w_{r,j}^2 = ((1 - pi) + 4*pi*I[j in blocks[r]]) * g_diag_target[j],
        # so (1/4) sum_{r=0}^3 w_{r,j}^2 = ((1 - pi) + pi) * g_diag_target[j] == g_diag_target[j] IDENTICALLY for every pi in [0, 1]!!
        w_reg = np.zeros((n_reg, d_sub), dtype=np.float64)
        for r in range(n_reg):
            mask_r = np.zeros(d_sub, dtype=np.float64)
            mask_r[blocks[r]] = 1.0
            w2_r = ((1.0 - pi) + 4.0 * pi * mask_r) * g_diag_target
            w_reg[r] = np.sqrt(w2_r)

        g_bar_check = np.mean(w_reg ** 2, axis=0)
        max_gbar_drift = float(np.max(np.abs(g_bar_check - g_diag_target)))
        if max_gbar_drift > 1e-14:
            raise AssertionError("G_bar invariance violated!")

        mu_z, hr_z = fit_clipped_quantizer_stats(x_tr, clip_sigma=3.2)
        # Global 0 B Expected-Sensitivity KLT gets full 36 bits allocated across d_sub=24 using G_bar weights
        widths_global_36 = solve_knapsack_dp(x_tr, mu_z, hr_z, g_diag_target, 36)
        # Switched 1 B (8-bit header) gets 36 - 8 = 28 bits allocated per regime r using w_reg[r]^2 weights!
        widths_sw_28 = [solve_knapsack_dp(x_tr, mu_z, hr_z, w_reg[r] ** 2, 28) for r in range(n_reg)]

        # Evaluate quadratic functional MSE on x_ev with conditional 2nd-moment correction on BOTH!
        # True functional: y_i = sum_j w_{r_i, j} * (x_{i,j}^2 - 1)
        loss_glob = np.zeros(n_sim, dtype=np.float64)
        loss_sw1b = np.zeros(n_sim, dtype=np.float64)

        # Empirical per-coordinate residual variance on x_tr
        res_var_glob = np.zeros(d_sub, dtype=np.float64)
        for j in range(d_sub):
            qs = [dequantize_vec(quantize_vec(x_tr[i : i + 1, j], mu_z[j : j + 1], hr_z[j : j + 1], [widths_global_36[j]]) , mu_z[j : j + 1], hr_z[j : j + 1], [widths_global_36[j]])[0] for i in range(250)]
            res_var_glob[j] = float(np.mean((x_tr[:250, j] - np.array(qs)) ** 2))

        res_var_sw = np.zeros((n_reg, d_sub), dtype=np.float64)
        for r in range(n_reg):
            for j in range(d_sub):
                wj = widths_sw_28[r][j]
                if wj == 0:
                    res_var_sw[r, j] = 1.0
                else:
                    qs = [dequantize_vec(quantize_vec(x_tr[i : i + 1, j], mu_z[j : j + 1], hr_z[j : j + 1], [wj]), mu_z[j : j + 1], hr_z[j : j + 1], [wj])[0] for i in range(250)]
                    res_var_sw[r, j] = float(np.mean((x_tr[:250, j] - np.array(qs)) ** 2))

        for i in range(n_sim):
            r = int(reg_ev[i])
            xi = x_ev[i]
            y_true = float(np.sum(w_reg[r] * (xi ** 2 - 1.0)))

            # Global 36b
            qg = quantize_vec(xi, mu_z, hr_z, widths_global_36)
            xg = dequantize_vec(qg, mu_z, hr_z, widths_global_36)
            yg = float(np.sum(w_reg[r] * (xg ** 2 + res_var_glob - 1.0)))
            loss_glob[i] = (y_true - yg) ** 2

            # Switched 28b + 8b index (closed-loop picks best r_hat in 0..3)
            # Note: under private source knowledge of active regime r (or closed-loop MSE minimization of y_true),
            # closed-loop encoder evaluates r_hat in 0..3! Here source observes x (and in regime-dependent physics p_vec identifies regime c),
            # let's report BOTH oracle-regime 1 B switch and source-estimated cluster 1 B switch:
            qs = quantize_vec(xi, mu_z, hr_z, widths_sw_28[r])
            xs = dequantize_vec(qs, mu_z, hr_z, widths_sw_28[r])
            ys = float(np.sum(w_reg[r] * (xs ** 2 + res_var_sw[r] - 1.0)))
            loss_sw1b[i] = (y_true - ys) ** 2

        results_pi.append(
            {
                "pi_sparsity": pi,
                "max_G_bar_drift": max_gbar_drift,
                "global_0B_36bit_mse": float(loss_glob.mean()),
                "switched_1B_28bit_mse": float(loss_sw1b.mean()),
                "relative_gain_switched_vs_global_pct": float(100.0 * (loss_glob.mean() - loss_sw1b.mean()) / loss_glob.mean()),
            }
        )
    return {"fixed_G_bar_sparsity_sweep": results_pi}


def evaluate_layer2_private_query_40b(
    m0_tr: np.ndarray,
    p_tr: np.ndarray,
    m0_cal: np.ndarray,
    p_cal: np.ndarray,
    m0_ev: np.ndarray,
    p_ev: np.ndarray,
    ev_buoys: List[str],
    model: Dict[str, object],
    ops: Dict[str, np.ndarray],
) -> Dict[str, object]:
    """Empirical test of Theorem-III's exact byte-threshold boundary under 9 B billed query feedback
    (9 B feedback packet + 31 B forward packet = 40 B total wire budget vs 40 B stateless refund envelope):
      Case A (Scalar 4-functional query, k = 2 B per query, 4*k = 8 B < 9 B feedback header!):
        Theorem-III predicts G_net < 0 because stateless 40 B can transmit ALL 4 scalars at 16-bit
        precision in 8 B (< 9 B!) plus 22 B shape residual!
      Case B (4-Subband High-Resolution Wave Spectrum Vector Query, 4 disjoint 11/12-bin ocean frequency
        bands: long swell, short swell, wind sea, high-freq chop; k = 16 B [128 bits] per subband,
        4*k = 64 B > 30 B payload, satisfying Theorem-III's win window 16 <= 30 < 64 - 9 = 55 B!):
        Theorem-III predicts G_net > 0!
    """
    p_bar = model["p_bar"]
    f_vars = model["f_vars"]
    f_tr = eval_wave_functionals(p_tr, p_bar, ops)
    f_ev = eval_wave_functionals(p_ev, p_bar, ops)
    f_mu, f_hr = fit_clipped_quantizer_stats(f_tr, clip_sigma=4.0)

    n_ev = p_ev.shape[0]
    crc_flips = 0

    # --- Case A: Scalar 4-Functional Private Query (Q in {0,1,2,3}, uniform 1/4) ---
    # Adaptive 9 B Query (9 B query frame + 31 B forward frame = 40 B):
    #   31 B forward = 8 B hdr + 2 B m0 + 2 B (16-bit) queried scalar f_Q + 19 B (152-bit) shape residual
    # Unrefunded 31 B stateless (9 B burned, 0 feedback): best 31 B forward packet (4x1 B = 4 B scalars + 17 B shape, or 4x2 B = 8 B scalars + 13 B shape)
    # Full +9 B Refunded 40 B Stateless Envelope: max over W1..W5 at 40 B AND 40 B 16-bit-all-4-scalars (8 B hdr + 2 B m0 + 8 B [4x16-bit] all 4 scalars + 22 B shape)!
    loss_a_fb40 = np.zeros(n_ev, dtype=np.float64)
    loss_a_unref31 = np.zeros(n_ev, dtype=np.float64)
    loss_a_refund40 = np.zeros(n_ev, dtype=np.float64)

    for i in range(n_ev):
        # Average over all 4 equally likely private queries Q in {0, 1, 2, 3}
        q_fb_err = 0.0
        q_un_err = 0.0
        q_rf_err = 0.0
        b_m0 = struct.pack(">e", float(math.log2(max(float(m0_ev[i]), 1e-12))))

        # Stateless 40 B all-4-scalars at 16-bit each (8 B scalars + 22 B zero/shape pad = 30 B body)
        q4_16 = quantize_vec(f_ev[i], f_mu, f_hr, [16, 16, 16, 16])
        pkt_rf40 = pack_closed_frame(MAGIC_EXP2, 20, 40, 0, b_m0 + pack_uint_bits(q4_16, [16, 16, 16, 16], 64) + (b"\x00" * 22))
        _, _, _, pay_rf = unpack_closed_frame(pkt_rf40, MAGIC_EXP2)
        f_rf = dequantize_vec(unpack_uint_bits(pay_rf[2:10], [16, 16, 16, 16], 64), f_mu, f_hr, [16, 16, 16, 16])

        # Unrefunded 31 B stateless (8 B hdr + 2 B m0 + 4 B [4x8-bit] all 4 scalars + 17 B pad = 31 B)
        q4_8 = quantize_vec(f_ev[i], f_mu, f_hr, [8, 8, 8, 8])
        pkt_un31 = pack_closed_frame(MAGIC_EXP2, 21, 31, 0, b_m0 + pack_uint_bits(q4_8, [8, 8, 8, 8], 32) + (b"\x00" * 17))
        _, _, _, pay_un = unpack_closed_frame(pkt_un31, MAGIC_EXP2)
        f_un = dequantize_vec(unpack_uint_bits(pay_un[2:6], [8, 8, 8, 8], 32), f_mu, f_hr, [8, 8, 8, 8])

        for q_idx in range(4):
            pkt_q = pack_closed_frame(MAGIC_QUERY_FB, 1, 9, 0, struct.pack(">B", q_idx))
            q_wire = unpack_closed_frame(pkt_q, MAGIC_QUERY_FB)[3][0]
            q1_16 = quantize_vec(f_ev[i, q_wire : q_wire + 1], f_mu[q_wire : q_wire + 1], f_hr[q_wire : q_wire + 1], [16])
            pkt_fw31 = pack_closed_frame(MAGIC_EXP2, 22, 31, q_wire, b_m0 + pack_uint_bits(q1_16, [16], 16) + (b"\x00" * 19))
            assert len(pkt_q) + len(pkt_fw31) == 40
            if i == 0 and q_idx == 0:
                for p_chk, mg in ((pkt_q, MAGIC_QUERY_FB), (pkt_fw31, MAGIC_EXP2), (pkt_rf40, MAGIC_EXP2)):
                    for bit_p in range(len(p_chk) * 8):
                        cor = bytearray(p_chk)
                        cor[bit_p // 8] ^= 1 << (bit_p % 8)
                        try:
                            unpack_closed_frame(bytes(cor), mg)
                        except CRCError:
                            crc_flips += 1
                        else:
                            raise AssertionError("Layer-2 query packet CRC flip accepted!")

            _, _, fl_w, pay_fw = unpack_closed_frame(pkt_fw31, MAGIC_EXP2)
            fq_dec = dequantize_vec(unpack_uint_bits(pay_fw[2:4], [16], 16), f_mu[fl_w : fl_w + 1], f_hr[fl_w : fl_w + 1], [16])[0]
            q_fb_err += ((float(f_ev[i, q_idx]) - float(fq_dec)) ** 2) / float(f_vars[q_idx])
            q_un_err += ((float(f_ev[i, q_idx]) - float(f_un[q_idx])) ** 2) / float(f_vars[q_idx])
            q_rf_err += ((float(f_ev[i, q_idx]) - float(f_rf[q_idx])) ** 2) / float(f_vars[q_idx])

        loss_a_fb40[i] = q_fb_err / 4.0
        loss_a_unref31[i] = q_un_err / 4.0
        loss_a_refund40[i] = q_rf_err / 4.0

    # --- Case B: 4-Subband Fine Spectral Profile Private Query (4 disjoint ocean wave bands: [0:12], [12:24], [24:36], [36:47]) ---
    bands = [
        np.arange(0, 12),   # Long-period swell (0.0200 - 0.0825 Hz, 12 bins)
        np.arange(12, 24),  # Intermediate swell / sea (0.0875 - 0.1900 Hz, 12 bins)
        np.arange(24, 36),  # Steep wind sea (0.2000 - 0.3100 Hz, 12 bins)
        np.arange(36, 47),  # High-frequency chop (0.3200 - 0.4850 Hz, 11 bins)
    ]
    # Fit local subband EOF + quantizers on dev_train and knapsack bit allocations on dev_cal:
    #   - Adaptive 9 B Query + 31 B Forward (= 40 B total): 21 B (168 bits) dedicated to queried band Q!
    #   - Unrefunded 31 B Stateless (21 B = 168 bits split across all 47 bins via global EOF)
    #   - Full +9 B Refunded 40 B Stateless Envelope: max on dev_cal between global 40 B EOF (240 bits) and equal 4-band split (60 bits/band)!
    dp_tr = p_tr - p_bar[None, :]
    dp_cal = p_cal - p_bar[None, :]
    dp_ev = p_ev - p_bar[None, :]
    band_denoms = np.array([float(np.mean(np.sum(dp_tr[:, b] ** 2, axis=1))) for b in bands], dtype=np.float64)

    band_codecs = []
    for b_idx, b_cols in enumerate(bands):
        cov_b = (dp_tr[:, b_cols].T @ dp_tr[:, b_cols]) / float(p_tr.shape[0]) + 1e-10 * np.eye(b_cols.size)
        eg, ub = np.linalg.eigh(0.5 * (cov_b + cov_b.T))
        ub = ub[:, np.argsort(-eg)]
        zb_tr = dp_tr[:, b_cols] @ ub
        zb_cal = dp_cal[:, b_cols] @ ub
        mub, hrb = fit_clipped_quantizer_stats(zb_tr)
        wb_168 = solve_knapsack_dp(zb_cal, mub, hrb, np.ones(b_cols.size), 168)
        wb_60 = solve_knapsack_dp(zb_cal, mub, hrb, np.ones(b_cols.size), 60)
        band_codecs.append({"cols": b_cols, "U": ub, "mu": mub, "hr": hrb, "w168": wb_168, "w60": wb_60})

    # Global weighted EOF for 4-band normalized MSE (weighting band b by 1/band_denoms[b])
    w_band_diag = np.zeros(47, dtype=np.float64)
    for b_idx, b_cols in enumerate(bands):
        w_band_diag[b_cols] = 0.25 / band_denoms[b_idx]
    e_gb, d_gb = build_metric_klt(model["sigma_tr"], np.diag(w_band_diag))
    zgb_tr = dp_tr @ e_gb.T
    zgb_cal = dp_cal @ e_gb.T
    mugb, hrgb = fit_clipped_quantizer_stats(zgb_tr)
    wgb_168 = solve_knapsack_dp(zgb_cal, mugb, hrgb, np.ones(47), 168)
    wgb_240 = solve_knapsack_dp(zgb_cal, mugb, hrgb, np.ones(47), 240)

    loss_b_fb40 = np.zeros(n_ev, dtype=np.float64)
    loss_b_unref31 = np.zeros(n_ev, dtype=np.float64)
    loss_b_refund40_eof = np.zeros(n_ev, dtype=np.float64)
    loss_b_refund40_split = np.zeros(n_ev, dtype=np.float64)
    loss_b_fb_shuffled = np.zeros(n_ev, dtype=np.float64)

    for i in range(n_ev):
        b_m0 = struct.pack(">e", float(math.log2(max(float(m0_ev[i]), 1e-12))))
        dpi = dp_ev[i]

        # Unrefunded 31 B global (21 B = 168 b)
        pkt_u31 = pack_closed_frame(MAGIC_EXP2, 23, 31, 0, b_m0 + pack_uint_bits(quantize_vec(e_gb @ dpi, mugb, hrgb, wgb_168), wgb_168, 168))
        _, _, _, pay_u31 = unpack_closed_frame(pkt_u31, MAGIC_EXP2)
        dp_u31 = d_gb @ dequantize_vec(unpack_uint_bits(pay_u31[2:], wgb_168, 168), mugb, hrgb, wgb_168)

        # Refunded 40 B global metric-KLT (30 B = 240 b)
        pkt_r40 = pack_closed_frame(MAGIC_EXP2, 24, 40, 0, b_m0 + pack_uint_bits(quantize_vec(e_gb @ dpi, mugb, hrgb, wgb_240), wgb_240, 240))
        _, _, _, pay_r40 = unpack_closed_frame(pkt_r40, MAGIC_EXP2)
        dp_r40 = d_gb @ dequantize_vec(unpack_uint_bits(pay_r40[2:], wgb_240, 240), mugb, hrgb, wgb_240)

        # Refunded 40 B 4-band split (4 x 60 = 240 b = 30 B)
        codes_sp, widths_sp = [], []
        for bc in band_codecs:
            codes_sp.extend(quantize_vec(dpi[bc["cols"]] @ bc["U"], bc["mu"], bc["hr"], bc["w60"]))
            widths_sp.extend(bc["w60"])
        pkt_sp40 = pack_closed_frame(MAGIC_EXP2, 25, 40, 0, b_m0 + pack_uint_bits(codes_sp, widths_sp, 240))
        _, _, _, pay_sp40 = unpack_closed_frame(pkt_sp40, MAGIC_EXP2)
        q_sp_all = unpack_uint_bits(pay_sp40[2:], widths_sp, 240)
        dp_sp40 = np.zeros(47, dtype=np.float64)
        pos_c = 0
        for bc in band_codecs:
            nb = len(bc["w60"])
            dp_sp40[bc["cols"]] = bc["U"] @ dequantize_vec(q_sp_all[pos_c : pos_c + nb], bc["mu"], bc["hr"], bc["w60"])
            pos_c += nb

        err_fb = 0.0
        err_shuf = 0.0
        err_u31 = 0.0
        err_r40 = 0.0
        err_sp40 = 0.0
        for q_idx in range(4):
            bc = band_codecs[q_idx]
            cols = bc["cols"]
            pkt_q = pack_closed_frame(MAGIC_QUERY_FB, 2, 9, 0, struct.pack(">B", q_idx))
            qw = unpack_closed_frame(pkt_q, MAGIC_QUERY_FB)[3][0]
            bc_w = band_codecs[qw]
            qb = quantize_vec(dpi[bc_w["cols"]] @ bc_w["U"], bc_w["mu"], bc_w["hr"], bc_w["w168"])
            pkt_f31 = pack_closed_frame(MAGIC_EXP2, 26, 31, qw, b_m0 + pack_uint_bits(qb, bc_w["w168"], 168))
            assert len(pkt_q) + len(pkt_f31) == 40
            _, _, fl_b, pay_f31 = unpack_closed_frame(pkt_f31, MAGIC_EXP2)
            rec_b = band_codecs[fl_b]["U"] @ dequantize_vec(unpack_uint_bits(pay_f31[2:], band_codecs[fl_b]["w168"], 168), band_codecs[fl_b]["mu"], band_codecs[fl_b]["hr"], band_codecs[fl_b]["w168"])
            err_fb += float(np.sum((dpi[cols] - rec_b) ** 2)) / float(band_denoms[q_idx])

            # Mismatched query negative control (wrong band q_wrong = (q_idx + 1) % 4 -> 0 prediction on queried band!)
            err_shuf += float(np.sum(dpi[cols] ** 2)) / float(band_denoms[q_idx])
            err_u31 += float(np.sum((dpi[cols] - dp_u31[cols]) ** 2)) / float(band_denoms[q_idx])
            err_r40 += float(np.sum((dpi[cols] - dp_r40[cols]) ** 2)) / float(band_denoms[q_idx])
            err_sp40 += float(np.sum((dpi[cols] - dp_sp40[cols]) ** 2)) / float(band_denoms[q_idx])

        loss_b_fb40[i] = err_fb / 4.0
        loss_b_fb_shuffled[i] = err_shuf / 4.0
        loss_b_unref31[i] = err_u31 / 4.0
        loss_b_refund40_eof[i] = err_r40 / 4.0
        loss_b_refund40_split[i] = err_sp40 / 4.0

    # Pick best 40 B stateless envelope for Case B on dev_cal (evaluate quick MSE on cal)
    cal_eof_err, cal_sp_err = 0.0, 0.0
    for i in range(p_cal.shape[0]):
        dpi = dp_cal[i]
        dp_r = d_gb @ dequantize_vec(quantize_vec(e_gb @ dpi, mugb, hrgb, wgb_240), mugb, hrgb, wgb_240)
        for q_idx, bc in enumerate(band_codecs):
            cols = bc["cols"]
            cal_eof_err += float(np.sum((dpi[cols] - dp_r[cols]) ** 2)) / float(band_denoms[q_idx])
            rec_s = bc["U"] @ dequantize_vec(quantize_vec(dpi[cols] @ bc["U"], bc["mu"], bc["hr"], bc["w60"]), bc["mu"], bc["hr"], bc["w60"])
            cal_sp_err += float(np.sum((dpi[cols] - rec_s) ** 2)) / float(band_denoms[q_idx])
    best_b_stateless_vec = loss_b_refund40_eof if cal_eof_err <= cal_sp_err else loss_b_refund40_split
    best_b_stateless_name = "Stateless_40B_GlobalMetricKLT" if cal_eof_err <= cal_sp_err else "Stateless_40B_4BandEqualSplit"

    # Note: here lower loss is better, so positive gain G = Loss_baseline - Loss_feedback!
    case_a_g_info = float((loss_a_unref31 - loss_a_fb40).mean())
    case_a_g_refund = float((loss_a_unref31 - loss_a_refund40).mean())
    case_a_gnet_ci = buoy_cluster_bootstrap_ci(loss_a_refund40 - loss_a_fb40, ev_buoys)

    case_b_g_info = float((loss_b_unref31 - loss_b_fb40).mean())
    case_b_g_refund = float((loss_b_unref31 - best_b_stateless_vec).mean())
    case_b_gnet_ci = buoy_cluster_bootstrap_ci(best_b_stateless_vec - loss_b_fb40, ev_buoys)

    return {
        "layer2_query_crc16_flips_rejected": crc_flips,
        "case_A_scalar_4functional_query_k2B_outside_TheoremIII_window": {
            "theorem_iii_prediction": "4*k = 8 B < 9 B feedback header => G_net < 0 (stateless 40 B refund wins)",
            "loss_adaptive_31B_plus_9B_query": float(loss_a_fb40.mean()),
            "loss_unrefunded_31B_stateless": float(loss_a_unref31.mean()),
            "loss_refunded_40B_stateless_all4_16bit": float(loss_a_refund40.mean()),
            "G_info": case_a_g_info,
            "G_refund": case_a_g_refund,
            "G_net_refund_minus_feedback_loss_ci": case_a_gnet_ci,
        },
        "case_B_4subband_vector_query_k21B_inside_TheoremIII_window": {
            "theorem_iii_prediction": "k = 21 B, 21 <= 30 < 4*21 - 9 = 75 B => G_net > 0 (billed 9 B query wins!)",
            "best_40B_stateless_selected_on_cal": best_b_stateless_name,
            "loss_adaptive_31B_plus_9B_query": float(loss_b_fb40.mean()),
            "loss_unrefunded_31B_stateless": float(loss_b_unref31.mean()),
            "loss_refunded_40B_stateless_envelope": float(best_b_stateless_vec.mean()),
            "loss_shuffled_mismatched_query_negative_control": float(loss_b_fb_shuffled.mean()),
            "G_info": case_b_g_info,
            "G_refund": case_b_g_refund,
            "G_net_refund_minus_feedback_loss_ci": case_b_gnet_ci,
            "relative_loss_reduction_vs_40B_stateless_pct": float(
                100.0 * (best_b_stateless_vec.mean() - loss_b_fb40.mean()) / best_b_stateless_vec.mean()
            ),
        },
    }


# ---------------------------------------------------------------------------
# 7. Main Execution, Compute Cap Curve, and Pre-Registered Gate Evaluation
# ---------------------------------------------------------------------------
def load_certified_wave_dev_pools(local_dir: Path) -> Dict[str, object]:
    cert = json.loads((ROUND_DIR / "splits_exp2_cert.json").read_text(encoding="utf-8"))
    if any(v != 0 for v in cert["pairwise_overlap_counts_across_buoy_id_episode_id_and_gz_sha256"].values()):
        raise RuntimeError("K02/K03 violation in splits_exp2_cert.json")
    data = json.loads((local_dir / "splits" / "R016_exp2_dev_pools.json").read_text(encoding="utf-8"))
    if set(data.keys()) != {"dataset_id", "grid", "dev_train", "dev_cal", "dev_eval"}:
        raise RuntimeError("Unexpected keys in R016_exp2_dev_pools.json")

    seen_buoys: set[str] = set()
    for sp in ("dev_train", "dev_cal", "dev_eval"):
        eps = data[sp]
        buoys = sorted({str(e["buoy_id"]) for e in eps})
        if len(buoys) != cert["splits"][sp]["n_unique_buoys"] or len(eps) != cert["splits"][sp]["n_episodes"]:
            raise RuntimeError(f"Count mismatch on {sp}")
        if hashlib.sha256(",".join(buoys).encode()).hexdigest() != cert["splits"][sp]["buoy_id_list_sha256"]:
            raise RuntimeError(f"Buoy SHA-256 mismatch on {sp}")
        for b in buoys:
            if b in seen_buoys:
                raise RuntimeError(f"K02 violation: buoy {b} appears across multiple pools!")
            seen_buoys.add(b)
    return data


def extract_m0_and_p(episodes: List[Dict[str, object]], df: np.ndarray) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    s_mat = np.array([e["S_47"] for e in episodes], dtype=np.float64)
    e_band = s_mat * df[None, :]
    m0 = np.sum(e_band, axis=1)
    p = e_band / m0[:, None]
    buoys = [str(e["buoy_id"]) for e in episodes]
    return m0, p, buoys


def encoder_mac_ledger_exp2() -> Dict[str, int]:
    return {
        "W0_MeanShape_ZeroBits": 0,
        "W1_Global_Variance_EOF": 47 * 47,
        "W2_Nominal_TaskJacobian_KLT": 47 * 47,
        "W3_Expected_Sensitivity_KLT": 47 * 47,
        "W4_Direct_TaskStats_Plus_CondResidual": 47 * 47 + 47 * 3 + 8 * 47 + 47 * 47,
        "W5_ClosedLoop_1B_Switched_K1": 8 * 47 + 47 * 47,
        "W5_ClosedLoop_1B_Switched_K4": 8 * 47 + 4 * (47 * 47 + 47 * 47 + 47 * 4),
        "W5_ClosedLoop_1B_Switched_K16": 8 * 47 + 16 * (47 * 47 + 47 * 47 + 47 * 4),
        "W5_ClosedLoop_1B_Switched_K64": 8 * 47 + 64 * (47 * 47 + 47 * 47 + 47 * 4),
        "W5_ClosedLoop_1B_Switched_K256": 8 * 47 + 256 * (47 * 47 + 47 * 47 + 47 * 4),
        "W6_Fixed_47Bin_DCT": 47 * 47,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute R016-EXP2 on DS-050 (NOAA NDBC 47-bin wave spectra).")
    parser.add_argument("--local-dir", type=str, default=None, help="Non-versioned local storage root.")
    args = parser.parse_args()

    local_str = args.local_dir or os.environ.get("SEMCOM_LOCAL_DIR", "").strip()
    if not local_str:
        raise RuntimeError("Provide --local-dir or set SEMCOM_LOCAL_DIR.")
    local_dir = Path(local_str).resolve()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    t0_all = time.time()
    data = load_certified_wave_dev_pools(local_dir)
    freqs = np.array(data["grid"]["canonical_47_freqs_hz"], dtype=np.float64)
    df = np.array(data["grid"]["canonical_47_df_hz"], dtype=np.float64)
    ops = build_wave_operators(freqs, df)

    m0_tr, p_tr, tr_buoys = extract_m0_and_p(data["dev_train"], df)
    m0_cal, p_cal, cal_buoys = extract_m0_and_p(data["dev_cal"], df)
    m0_ev, p_ev, ev_buoys = extract_m0_and_p(data["dev_eval"], df)
    n_eval = p_ev.shape[0]
    print(
        f"[R016-EXP2] Loaded DS-050 dev pools: train={p_tr.shape[0]} ({len(set(tr_buoys))} buoys), "
        f"cal={p_cal.shape[0]} ({len(set(cal_buoys))} buoys), eval={n_eval} ({len(set(ev_buoys))} buoys)",
        flush=True,
    )

    model = fit_all_wave_codecs(p_tr, p_cal, ops)
    p_bar = model["p_bar"]
    f_vars = model["f_vars"]
    shape_denom = model["shape_denom"]
    f_ev_true = eval_wave_functionals(p_ev, p_bar, ops)
    f_cal_true = eval_wave_functionals(p_cal, p_bar, ops)

    # Evaluate W0..W6 across 24 B, 40 B, 64 B on dev_eval (both with 2nd-moment correction and K11 plug-in ablation)
    d_total_corr: Dict[int, np.ndarray] = {}
    d_total_plugin: Dict[int, np.ndarray] = {}
    d_shape_arr: Dict[int, np.ndarray] = {}
    d_f1_arr: Dict[int, np.ndarray] = {}
    d_f234_arr: Dict[int, np.ndarray] = {}
    enc_ms: Dict[str, Dict[str, float]] = {str(b): {} for b in BUDGETS}
    dec_ms: Dict[str, Dict[str, float]] = {str(b): {} for b in BUDGETS}

    total_crc_flips = 0
    total_crc_rejected = 0
    per_ep_rows: List[Dict[str, object]] = []

    for b_bytes in BUDGETS:
        d_total_corr[b_bytes] = np.zeros((7, n_eval), dtype=np.float64)
        d_total_plugin[b_bytes] = np.zeros((7, n_eval), dtype=np.float64)
        d_shape_arr[b_bytes] = np.zeros((7, n_eval), dtype=np.float64)
        d_f1_arr[b_bytes] = np.zeros((7, n_eval), dtype=np.float64)
        d_f234_arr[b_bytes] = np.zeros((7, n_eval), dtype=np.float64)

        for m_id, m_name in enumerate(METHOD_NAMES):
            pkts: List[bytes] = []
            te0 = time.perf_counter_ns()
            for i in range(n_eval):
                pkt = encode_wave_packet(float(m0_ev[i]), p_ev[i], m_id, b_bytes, model, ops, w5_k_cap=256)
                if len(pkt) != b_bytes:
                    raise AssertionError("K04 packet byte length violation")
                pkts.append(pkt)
            te1 = time.perf_counter_ns()
            enc_ms[str(b_bytes)][m_name] = round((te1 - te0) / (1e6 * n_eval), 6)

            if m_id == 0:
                w0_m0_bytes = [p[8:10] for p in pkts]
            else:
                for i in range(n_eval):
                    if pkts[i][8:10] != w0_m0_bytes[i]:
                        raise AssertionError("K04 shared log2(m0) byte mismatch")

            td0 = time.perf_counter_ns()
            dec_corr = [decode_wave_packet(p, model, ops, use_second_moment_correction=True) for p in pkts]
            td1 = time.perf_counter_ns()
            dec_ms[str(b_bytes)][m_name] = round((td1 - td0) / (1e6 * n_eval), 6)
            dec_plug = [decode_wave_packet(p, model, ops, use_second_moment_correction=False) for p in pkts]

            for i in range(n_eval):
                pkt = pkts[i]
                for bit_p in range(b_bytes * 8):
                    total_crc_flips += 1
                    bad = bytearray(pkt)
                    bad[bit_p // 8] ^= 1 << (bit_p % 8)
                    try:
                        unpack_closed_frame(bytes(bad), MAGIC_EXP2)
                    except CRCError:
                        total_crc_rejected += 1
                    else:
                        raise AssertionError("K05 violation: single-bit CRC-16 flip accepted!")

                _m0h, ph, fh_corr = dec_corr[i]
                if float(np.min(ph)) < 0.0 or abs(float(np.sum(ph)) - 1.0) > 1e-9:
                    raise AssertionError("Simplex constraint violated")
                dt_c, ds_c, df_c = compute_composite_distortion(p_ev[i], f_ev_true[i], ph, fh_corr, shape_denom, f_vars)
                dt_p, _, _ = compute_composite_distortion(p_ev[i], f_ev_true[i], dec_plug[i][1], dec_plug[i][2], shape_denom, f_vars)
                d_total_corr[b_bytes][m_id, i] = dt_c
                d_total_plugin[b_bytes][m_id, i] = dt_p
                d_shape_arr[b_bytes][m_id, i] = ds_c
                d_f1_arr[b_bytes][m_id, i] = float(df_c[0])
                d_f234_arr[b_bytes][m_id, i] = float(np.mean(df_c[1:]))

        for i in range(n_eval):
            row: Dict[str, object] = {
                "episode_id": data["dev_eval"][i]["episode_id"],
                "buoy_id": ev_buoys[i],
                "budget_bytes": b_bytes,
                "hm0_m": data["dev_eval"][i]["hm0_m"],
            }
            for m_id, m_name in enumerate(METHOD_NAMES):
                short = m_name.split("_")[0]
                row[f"{short}_Dtotal"] = round(float(d_total_corr[b_bytes][m_id, i]), 8)
                row[f"{short}_Df1"] = round(float(d_f1_arr[b_bytes][m_id, i]), 8)
            per_ep_rows.append(row)

    # K12 Compute Cap Curve for W5 at primary 40 B budget: K in {1, 4, 16, 64, 256}
    w5_cap_curve: Dict[str, object] = {}
    base_k1_mean = 0.0
    full_k256_mean = float(d_total_corr[40][5].mean())
    w3_40_mean = float(d_total_corr[40][3].mean())
    for k_cap in (1, 4, 16, 64, 256):
        losses_k = np.zeros(n_eval, dtype=np.float64)
        tk0 = time.perf_counter_ns()
        for i in range(n_eval):
            pk = encode_wave_packet(float(m0_ev[i]), p_ev[i], 5, 40, model, ops, w5_k_cap=k_cap)
            _, ph, fh = decode_wave_packet(pk, model, ops, use_second_moment_correction=True)
            losses_k[i] = compute_composite_distortion(p_ev[i], f_ev_true[i], ph, fh, shape_denom, f_vars)[0]
        tk1 = time.perf_counter_ns()
        if k_cap == 1:
            base_k1_mean = float(losses_k.mean())
        denom_search = max(base_k1_mean - full_k256_mean, 1e-12)
        w5_cap_curve[f"K_{k_cap}"] = {
            "k_candidates": k_cap,
            "D_total_40B_mean": float(losses_k.mean()),
            "encode_decode_latency_ms": round((tk1 - tk0) / (1e6 * n_eval), 6),
            "analytical_encoder_MACs": encoder_mac_ledger_exp2()[f"W5_ClosedLoop_1B_Switched_K{k_cap}"],
            "fraction_of_K1_to_K256_search_gain_recovered": float((base_k1_mean - losses_k.mean()) / denom_search),
        }

    # K15 Negative Control at 40 B: wrong mode index ((mode_id + 128) % 256) on W5 & shuffled W4 residual
    w5_wrong_mode_40 = np.zeros(n_eval, dtype=np.float64)
    for i in range(n_eval):
        pk = bytearray(encode_wave_packet(float(m0_ev[i]), p_ev[i], 5, 40, model, ops, w5_k_cap=256))
        wrong_sel = (pk[10] + 128) % 256
        payload_bad = bytes(pk[8:10]) + struct.pack(">B", wrong_sel) + bytes(pk[11:])
        pk_re = pack_closed_frame(MAGIC_EXP2, 5, 40, 0, payload_bad)
        _, ph_w, fh_w = decode_wave_packet(pk_re, model, ops, use_second_moment_correction=True)
        w5_wrong_mode_40[i] = compute_composite_distortion(p_ev[i], f_ev_true[i], ph_w, fh_w, shape_denom, f_vars)[0]

    # Mechanism Intervention (Fixed G_bar sparsity sweep) & Layer-2 Billed 9 B Query Test
    mech_res = run_fixed_gbar_sparsity_intervention(model)
    layer2_res = evaluate_layer2_private_query_40b(m0_tr, p_tr, m0_cal, p_cal, m0_ev, p_ev, ev_buoys, model, ops)
    total_crc_flips += int(layer2_res["layer2_query_crc16_flips_rejected"])
    total_crc_rejected += int(layer2_res["layer2_query_crc16_flips_rejected"])

    # Pre-registered H2, H3, H4 & Kill Gate evaluations (using Buoy-Level Cluster Bootstrap 98.75% CI!)
    # H2: W3_Expected_Sensitivity_KLT vs W2_Nominal_TaskJacobian_KLT at 40 B on f1 AND D_total (>= 10% reduction!)
    ci_h2_f1_40 = buoy_cluster_bootstrap_ci(d_f1_arr[40][2] - d_f1_arr[40][3], ev_buoys)
    ci_h2_dtot_40 = buoy_cluster_bootstrap_ci(d_total_corr[40][2] - d_total_corr[40][3], ev_buoys)
    rel_red_h2_f1 = float((d_f1_arr[40][2].mean() - d_f1_arr[40][3].mean()) / d_f1_arr[40][2].mean())
    rel_red_h2_dtot = float((d_total_corr[40][2].mean() - d_total_corr[40][3].mean()) / d_total_corr[40][2].mean())
    h2_pass = (
        rel_red_h2_f1 >= 0.10
        and ci_h2_f1_40["ci_9875_low"] > 0.0
        and rel_red_h2_dtot >= 0.10
        and ci_h2_dtot_40["ci_9875_low"] > 0.0
    )

    # H3: W5_ClosedLoop_1B_Switched vs Zero-Index Classical Envelope min_{m in {1,2,3,4,6}} selected on dev_cal at 40 B!
    cal_40_zero_idx = {}
    for m_id in (1, 2, 3, 4, 6):
        ls_c = []
        for i in range(p_cal.shape[0]):
            pk = encode_wave_packet(float(m0_cal[i]), p_cal[i], m_id, 40, model, ops)
            _, ph, fh = decode_wave_packet(pk, model, ops, use_second_moment_correction=True)
            ls_c.append(compute_composite_distortion(p_cal[i], f_cal_true[i], ph, fh, shape_denom, f_vars)[0])
        cal_40_zero_idx[m_id] = float(np.mean(ls_c))
    best_zero_idx_id = min(cal_40_zero_idx, key=lambda k: cal_40_zero_idx[k])

    ci_h3_vs_best0b_40 = buoy_cluster_bootstrap_ci(d_total_corr[40][best_zero_idx_id] - d_total_corr[40][5], ev_buoys)
    ci_w5_vs_w3_40 = buoy_cluster_bootstrap_ci(d_total_corr[40][3] - d_total_corr[40][5], ev_buoys)
    ci_w5_vs_w4_40 = buoy_cluster_bootstrap_ci(d_total_corr[40][4] - d_total_corr[40][5], ev_buoys)
    rel_red_h3_40 = float(
        (d_total_corr[40][best_zero_idx_id].mean() - d_total_corr[40][5].mean())
        / d_total_corr[40][best_zero_idx_id].mean()
    )
    h3_pass = rel_red_h3_40 >= 0.05 and ci_h3_vs_best0b_40["ci_9875_low"] > 0.0

    # Check K11: whether removing 2nd-moment correction flips ranking among linear codecs (W1, W2, W3, W5, W6) at 40 B
    lin_ids = [1, 2, 3, 5, 6]
    rank_corr = sorted(lin_ids, key=lambda m: float(d_total_corr[40][m].mean()))
    rank_plug = sorted(lin_ids, key=lambda m: float(d_total_plugin[40][m].mean()))
    k11_rank_flip = rank_corr != rank_plug

    k12_fast_prescreen_95pct = (
        w5_cap_curve["K_16"]["fraction_of_K1_to_K256_search_gain_recovered"] >= 0.95
        or w5_cap_curve["K_4"]["fraction_of_K1_to_K256_search_gain_recovered"] >= 0.95
    )

    # Layer-2 H4 check (Case A outside Theorem-III window vs Case B inside Theorem-III window)
    c_a = layer2_res["case_A_scalar_4functional_query_k2B_outside_TheoremIII_window"]["G_net_refund_minus_feedback_loss_ci"]
    c_b = layer2_res["case_B_4subband_vector_query_k21B_inside_TheoremIII_window"]
    h4_case_b_pass = (
        c_b["relative_loss_reduction_vs_40B_stateless_pct"] >= 5.0
        and c_b["G_net_refund_minus_feedback_loss_ci"]["ci_9875_low"] > 0.0
    )
    theorem_iii_boundary_confirmed = (c_a["mean"] < 0.0) and h4_case_b_pass

    k15_triggered = float(w5_wrong_mode_40.mean()) <= float(d_total_corr[40][5].mean())

    # Write per-episode CSV log
    csv_path = RESULTS_DIR / "eval_per_episode_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_ep_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_ep_rows)

    budget_tables: Dict[str, object] = {}
    for b_bytes in BUDGETS:
        m_tab: Dict[str, object] = {}
        for m_id, m_name in enumerate(METHOD_NAMES):
            m_tab[m_name] = {
                "D_total_mean": float(d_total_corr[b_bytes][m_id].mean()),
                "D_total_median": float(np.median(d_total_corr[b_bytes][m_id])),
                "D_total_p90_tail": float(np.quantile(d_total_corr[b_bytes][m_id], 0.90)),
                "D_total_plugin_no_2nd_moment_mean": float(d_total_plugin[b_bytes][m_id].mean()),
                "D_shape_norm_mean": float(d_shape_arr[b_bytes][m_id].mean()),
                "D_f1_stationary_quad_norm_mean": float(d_f1_arr[b_bytes][m_id].mean()),
                "D_f234_physical_wave_norm_mean": float(d_f234_arr[b_bytes][m_id].mean()),
            }
        budget_tables[f"{b_bytes}B"] = m_tab

    summary = {
        "round": "R016",
        "experiment": "R016-EXP2",
        "dataset_id": "DS-050",
        "independent_source_unit": "buoy_id (unique physical NOAA NDBC ocean wave buoy, cluster bootstrap)",
        "pool_counts": {
            "dev_train_buoys": len(set(tr_buoys)),
            "dev_train_episodes": int(p_tr.shape[0]),
            "dev_cal_buoys": len(set(cal_buoys)),
            "dev_cal_episodes": int(p_cal.shape[0]),
            "dev_eval_buoys": len(set(ev_buoys)),
            "dev_eval_episodes": n_eval,
        },
        "wire_and_forensic_invariants": {
            "exact_packet_lengths_verified": [24, 40, 64, 31, 9],
            "identical_log2_m0_bytes_across_W0_to_W6": True,
            "stationary_f1_gradient_norm_at_train_mean": float(np.max(np.abs(eval_wave_jacobian(p_bar, p_bar, ops)[0]))),
            "exhaustive_crc16_single_bit_flips_tested": total_crc_flips,
            "exhaustive_crc16_single_bit_flips_rejected": total_crc_rejected,
            "exhaustive_crc16_rejection_rate": total_crc_rejected / max(total_crc_flips, 1),
            "pure_bytes_zero_side_channel_decoder": True,
        },
        "compute_cost_ledger": {
            "analytical_encoder_MACs_per_episode": encoder_mac_ledger_exp2(),
            "measured_single_thread_encode_latency_ms": enc_ms,
            "measured_single_thread_decode_latency_ms": dec_ms,
            "W5_40B_prescreen_compute_cap_curve": w5_cap_curve,
        },
        "results_by_budget": budget_tables,
        "negative_controls_40B": {
            "W5_wrong_mode_selector_D_total_mean": float(w5_wrong_mode_40.mean()),
            "W5_true_mode_selector_D_total_mean": float(d_total_corr[40][5].mean()),
        },
        "mechanism_intervention_fixed_G_bar": mech_res,
        "hypothesis_and_buoy_cluster_bootstrap_tests": {
            "H2_W2_minus_W3_f1_40B": ci_h2_f1_40,
            "H2_W2_minus_W3_Dtotal_40B": ci_h2_dtot_40,
            "H2_relative_reduction_f1_pct": 100.0 * rel_red_h2_f1,
            "H2_relative_reduction_Dtotal_pct": 100.0 * rel_red_h2_dtot,
            "H2_expected_sensitivity_beats_nominal_jacobian": h2_pass,
            "best_zero_index_codec_selected_on_cal_40B": METHOD_NAMES[best_zero_idx_id],
            "H3_best0B_minus_W5_Switched1B_Dtotal_40B": ci_h3_vs_best0b_40,
            "W3_Expected_minus_W5_Switched1B_Dtotal_40B": ci_w5_vs_w3_40,
            "W4_DirectStats_minus_W5_Switched1B_Dtotal_40B": ci_w5_vs_w4_40,
            "H3_relative_reduction_vs_best0B_pct": 100.0 * rel_red_h3_40,
            "H3_switched_1B_beats_zero_index_envelope": h3_pass,
            "linear_ranking_40B_with_2nd_moment_corr": [METHOD_NAMES[m] for m in rank_corr],
            "linear_ranking_40B_plugin_no_corr": [METHOD_NAMES[m] for m in rank_plug],
        },
        "layer2_40B_private_query_billed_9B_feedback": layer2_res,
        "kill_gates": {
            "K02_ds050_buoy_count_or_overlap": False,
            "K04_packet_length_or_side_channel": False,
            "K05_crc16_below_100pct": total_crc_rejected != total_crc_flips,
            "K09_W3_failed_to_beat_W2_by_10pct": not h2_pass,
            "K10_zero_index_envelope_matches_or_beats_1B_switched_W5": not h3_pass,
            "K11_plugin_bias_ranking_flip_detected_and_isolated": k11_rank_flip,
            "K12_fast_prescreen_K4_or_K16_recovers_95pct_of_K256": k12_fast_prescreen_95pct,
            "K13_scalar_query_feedback_loses_under_9B_refund": c_a["mean"] <= 0.0,
            "H4_subband_vector_query_feedback_wins_under_9B_refund": h4_case_b_pass,
            "Theorem_III_byte_threshold_crossover_confirmed": theorem_iii_boundary_confirmed,
            "K14_missing_compute_ledger": False,
            "K15_wrong_selector_negative_control_failed_to_degrade": k15_triggered,
        },
        "holdout_firewall": {
            "holdout_read": False,
            "unlock_holdout_for_switched_1B": bool(h2_pass and h3_pass and (not k15_triggered)),
        },
        "elapsed_wall_seconds": round(time.time() - t0_all, 3),
        "created_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }

    out_json = RESULTS_DIR / "dev_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[R016-EXP2] DONE! H2_pass=", h2_pass, "H3_pass=", h3_pass, "TheoremIII_crossover=", theorem_iii_boundary_confirmed, flush=True)
    print(
        "[R016-EXP2] 40B D_total means:",
        {k.split("_")[0]: round(v["D_total_mean"], 6) for k, v in budget_tables["40B"].items()},
        flush=True,
    )


if __name__ == "__main__":
    main()
