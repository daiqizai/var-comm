#!/usr/bin/env python3
"""R017-EXP2: Direct Reorthogonalized Lanczos Gaussian Mechanical Quadrature Packets
vs Zero-Waste Chebyshev Moments, Feasible Moment-Cone Projection, and Query-Weighted Empirical KLT
on <3-Arcsec Sky-Deduplicated SDSS DR17 Calibrated Optical Spectra (DS-052).

Pre-registered specification (rounds/R017/PREREGISTRATION_zh.md Section 3 & K02..K05, K09..K11, K13, K14, K16):
  - Primary physical independent entity: unique <3.0 arcsec astronomical object (`astro_obj_id`),
    600 objects stratified into 192 dev_train + 76 dev_cal + 166 dev_eval + 166 holdout_locked (0400).
    All confidence intervals use 10,000-draw paired object-level Bootstrap (98.75% CI).
  - Closed wire budgets: 26 B (m=4), 42 B (m=8, primary), 74 B (m=16),
    all carrying an 8 B header (magic 0xBA + CRC-16/CCITT-FALSE) + 2 B log2 total positive flux M0
    + 16 B / 32 B / 64 B shape payload (with S7b packing signed baseline offset inside the EXACT same 42 B!).
  - Unbiased dual estimands across 7 Gaussian photometric filter bandwidths
    sigma in {0.005, 0.010, 0.020, 0.040, 0.080, 0.125, 0.250} (32 uniform centers + official SPZLINE centers):
      1. Common positive spectral measure I_g(f_+) where f_+ = max(f, 0) [primary H3 estimand]
      2. Original unclipped signed sky-subtracted flux I_g(f) [mandatory K11 clipping-bias audit]
  - 8 equal-byte competing codecs S0..S7 (+ S7b signed-offset variant at 42 B):
      S0_FlatContinuum_Mean
      S1_EqualWidth_PositiveBins
      S2_Direct_Chebyshev_Moments_Jackson        (2m non-trivial T_1..T_{2m} x 16b — ZERO waste on T_0 == 1!)
      S3_FeasibleMomentProj_ReceiverQuadrature   (projects quantized T_1..T_{2m} onto PSD simplex moment cone -> receiver Lanczos!)
      S4_Empirical_Spectrum_KLT                  (unweighted dev_train PCA/EOF + 1B dynamic scale + DP bit allocation)
      S5_QueryWeighted_Empirical_KLT             (metric-weighted KLT under analytical filter covariance W = E[g g^T]!)
      S6_Continuum_Plus_SparseLines              (half bytes Chebyshev continuum + half bytes Top-K 16b sparse line atoms)
      S7_Lanczos_GaussianQuadrature_Packet       (float64 reorthogonalized discrete Lanczos + Golub-Welsch m nodes + m simplex weights)
      S7b_SignedOffset_Lanczos_Quadrature        (42 B exact: 3 B [M_shift + b0] + 29 B [8x15b nodes + 8x14b weights] for signed I_g(f))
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
import json
import math
import struct
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


HERE = Path(__file__).resolve().parent
ROUND_DIR = HERE.parent
RESULTS_DIR = HERE / "results"

MAGIC_EXP2 = 0xBA

N_CH = 512
BUDGETS = (26, 42, 74)
M_BY_BUDGET = {26: 4, 42: 8, 74: 16}
SIGMA_GRID = (0.005, 0.010, 0.020, 0.040, 0.080, 0.125, 0.250)
H3_PRIMARY_SIGMAS = (0.020, 0.040, 0.080, 0.125, 0.250)
UNIFORM_32_CENTERS = np.linspace(-0.93, 0.93, 32, dtype=np.float64)
BIT_OPTIONS = (0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)

LOG2_M0_MIN = 0.0
LOG2_M0_MAX = 24.0
LOG2_SCALE_MIN = -4.0
LOG2_SCALE_MAX = 8.0

METHOD_NAMES = (
    "S0_FlatContinuum_Mean",
    "S1_EqualWidth_PositiveBins",
    "S2_Direct_Chebyshev_Moments_Jackson",
    "S3_FeasibleMomentProj_ReceiverQuadrature",
    "S4_Empirical_Spectrum_KLT",
    "S5_QueryWeighted_Empirical_KLT",
    "S6_Continuum_Plus_SparseLines",
    "S7_Lanczos_GaussianQuadrature_Packet",
)


# ---------------------------------------------------------------------------
# 1. Closed Wire Framing, Exhaustive Single-Bit CRC-16 & Simplex Projection
# ---------------------------------------------------------------------------
def crc16_ccitt_false(data: bytes) -> int:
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


class ExhaustiveCRCTracker:
    def __init__(self) -> None:
        self.packets_checked = 0
        self.bit_flips_tested = 0
        self.bit_flips_rejected = 0

    def verify_packet(self, pkt: bytes, expected_magic: int = MAGIC_EXP2) -> None:
        unpack_closed_frame(pkt, expected_magic=expected_magic)
        n_bytes = len(pkt)
        crc_orig = struct.unpack(">H", pkt[6:8])[0]
        arr = bytearray(pkt)
        rejected = 0
        total_bits = n_bytes * 8
        for b_idx in range(n_bytes):
            orig_byte = arr[b_idx]
            for bit in range(8):
                arr[b_idx] = orig_byte ^ (1 << bit)
                if b_idx == 0:
                    bad = arr[0] != expected_magic or (
                        int(binascii.crc_hqx(bytes(arr[:6] + arr[8:]), 0xFFFF)) != crc_orig
                    )
                elif b_idx == 2:
                    bad = arr[2] != n_bytes or (
                        int(binascii.crc_hqx(bytes(arr[:6] + arr[8:]), 0xFFFF)) != crc_orig
                    )
                elif b_idx in (6, 7):
                    crc_mut = (arr[6] << 8) | arr[7]
                    bad = crc_orig != crc_mut
                else:
                    bad = int(binascii.crc_hqx(bytes(arr[:6] + arr[8:]), 0xFFFF)) != crc_orig
                if bad:
                    rejected += 1
            arr[b_idx] = orig_byte
        self.packets_checked += 1
        self.bit_flips_tested += total_bits
        self.bit_flips_rejected += rejected
        if rejected != total_bits:
            raise RuntimeError(f"K05 CRC failure: rejected {rejected}/{total_bits} single-bit flips")


def pack_uint_bits(codes: Sequence[int], widths: Sequence[int], total_bits: int) -> bytes:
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


def unpack_uint_bits(buf: bytes, widths: Sequence[int], total_bits: int) -> List[int]:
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


def project_probability_simplex(v: np.ndarray) -> np.ndarray:
    d = v.size
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, d + 1, dtype=np.float64)
    cond = u - cssv / ind > 0.0
    rho = int(np.nonzero(cond)[0][-1]) + 1
    theta = cssv[rho - 1] / float(rho)
    p = np.maximum(v - theta, 0.0)
    s = float(np.sum(p))
    return (p / s) if s > 0.0 else np.full(d, 1.0 / float(d), dtype=np.float64)


def encode_m0_u16(m0: float) -> bytes:
    lv = min(LOG2_M0_MAX, max(LOG2_M0_MIN, math.log2(max(float(m0), 1.0))))
    code = int(np.clip(round((lv - LOG2_M0_MIN) / (LOG2_M0_MAX - LOG2_M0_MIN) * 65535.0), 0, 65535))
    return struct.pack(">H", code)


def decode_m0_u16(buf2: bytes) -> float:
    code = struct.unpack(">H", buf2)[0]
    lv = LOG2_M0_MIN + (code / 65535.0) * (LOG2_M0_MAX - LOG2_M0_MIN)
    return 2.0 ** lv


def encode_log2_scale_u8(required_scale: float) -> Tuple[int, float]:
    s = max(float(required_scale), 2.0 ** LOG2_SCALE_MIN)
    u_cont = (math.log2(s) - LOG2_SCALE_MIN) / (LOG2_SCALE_MAX - LOG2_SCALE_MIN) * 255.0
    code = int(min(255, max(0, math.ceil(u_cont - 1e-12))))
    dec_scale = 2.0 ** (LOG2_SCALE_MIN + (code / 255.0) * (LOG2_SCALE_MAX - LOG2_SCALE_MIN))
    return code, dec_scale


def decode_log2_scale_u8(code: int) -> float:
    c = int(min(255, max(0, code)))
    return 2.0 ** (LOG2_SCALE_MIN + (c / 255.0) * (LOG2_SCALE_MAX - LOG2_SCALE_MIN))


def quantize_mid_tread_vec(vals: np.ndarray, half_ranges: np.ndarray, widths: Sequence[int]) -> Tuple[List[int], np.ndarray]:
    codes: List[int] = []
    rec = np.zeros_like(vals, dtype=np.float64)
    for i, b in enumerate(widths):
        if b <= 0:
            codes.append(0)
            rec[i] = 0.0
            continue
        n_lev = (1 << b) - 1
        mid = n_lev // 2
        hr = max(float(half_ranges[i]), 1e-12)
        step = (2.0 * hr) / float(n_lev - 1)
        q_idx = int(np.clip(math.floor((float(vals[i]) / step) + mid + 0.5), 0, n_lev - 1))
        codes.append(q_idx)
        rec[i] = (q_idx - mid) * step
    return codes, rec


def dequantize_mid_tread_vec(codes: Sequence[int], half_ranges: np.ndarray, widths: Sequence[int]) -> np.ndarray:
    rec = np.zeros(len(widths), dtype=np.float64)
    for i, (c, b) in enumerate(zip(codes, widths)):
        if b <= 0:
            rec[i] = 0.0
            continue
        n_lev = (1 << b) - 1
        mid = n_lev // 2
        hr = max(float(half_ranges[i]), 1e-12)
        step = (2.0 * hr) / float(n_lev - 1)
        q_idx = min(int(c), n_lev - 1)
        rec[i] = (q_idx - mid) * step
    return rec


# ---------------------------------------------------------------------------
# 2. Direct Reorthogonalized Discrete Lanczos + Feasible Moment-Cone Projection
# ---------------------------------------------------------------------------
def lanczos_discrete_quadrature(lambdas: np.ndarray, weights: np.ndarray, m: int) -> Tuple[np.ndarray, np.ndarray]:
    """Float64 double-reorthogonalized symmetric Lanczos + Golub-Welsch positive mechanical quadrature."""
    pos = weights > 1e-15
    if int(np.sum(pos)) == 0:
        nodes = np.linspace(-0.75, 0.75, m, dtype=np.float64)
        return nodes, np.full(m, 1.0 / float(m), dtype=np.float64)
    lam = lambdas[pos].astype(np.float64)
    w = weights[pos].astype(np.float64)
    w_tot = float(np.sum(w))
    w_prob = w / w_tot

    m_eff = min(m, lam.size)
    v_prev = np.zeros_like(lam)
    v_cur = np.sqrt(w_prob)
    basis = [v_cur.copy()]
    alphas: List[float] = []
    betas: List[float] = []

    for j in range(m_eff):
        av = lam * v_cur
        alpha_j = float(np.dot(v_cur, av))
        alphas.append(alpha_j)
        r = av - alpha_j * v_cur - (betas[-1] * v_prev if j > 0 else 0.0)
        for _ in range(2):
            for b_vec in basis:
                r -= float(np.dot(b_vec, r)) * b_vec
        beta_j = float(np.linalg.norm(r))
        if beta_j < 1e-13 or j == m_eff - 1:
            break
        betas.append(beta_j)
        v_prev = v_cur
        v_cur = r / beta_j
        basis.append(v_cur.copy())

    k_act = len(alphas)
    jac = np.diag(np.array(alphas, dtype=np.float64))
    if k_act > 1:
        b_arr = np.array(betas[: k_act - 1], dtype=np.float64)
        jac += np.diag(b_arr, 1) + np.diag(b_arr, -1)
    eig_vals, eig_vecs = np.linalg.eigh(jac)
    order = np.argsort(eig_vals)
    nodes = np.clip(eig_vals[order], -1.0, 1.0)
    q_weights = np.maximum(eig_vecs[0, order] ** 2, 0.0)
    q_weights /= max(float(np.sum(q_weights)), 1e-15)

    if k_act < m:
        pad_n = m - k_act
        nodes = np.concatenate([nodes, np.zeros(pad_n, dtype=np.float64)])
        q_weights = np.concatenate([q_weights, np.zeros(pad_n, dtype=np.float64)])
        ord2 = np.argsort(nodes)
        nodes, q_weights = nodes[ord2], q_weights[ord2]
    return nodes, q_weights


def build_chebyshev_table(lambdas: np.ndarray, max_deg: int = 32) -> np.ndarray:
    """Return T_mat of shape (max_deg + 1, N_CH) where T_mat[r, k] = T_r(lambdas[k])."""
    d = lambdas.size
    t_mat = np.zeros((max_deg + 1, d), dtype=np.float64)
    t_mat[0] = 1.0
    if max_deg >= 1:
        t_mat[1] = lambdas
    for r in range(2, max_deg + 1):
        t_mat[r] = 2.0 * lambdas * t_mat[r - 1] - t_mat[r - 2]
    return t_mat


def jackson_damping_weights(max_deg: int) -> np.ndarray:
    """Exact Jackson kernel positive polynomial damping weights g_r for r = 0..max_deg."""
    n = max_deg
    out = np.ones(n + 1, dtype=np.float64)
    theta = math.pi / float(n + 2)
    sin_th = math.sin(theta)
    for r in range(1, n + 1):
        out[r] = ((n - r + 2) * math.cos(r * theta) + math.sin(r * theta) / sin_th) / float(n + 2)
    return out


def project_moments_to_feasible_simplex_measure(
    mu_target: np.ndarray,
    t_sub: np.ndarray,
    p_init: np.ndarray,
    lip_l: float,
    n_iters: int = 70,
) -> np.ndarray:
    """Nesterov FISTA projection onto Delta_512 minimizing 0.5 * ||T_{1..2m} p - mu_target||_2^2."""
    p_cur = p_init.copy()
    y_cur = p_init.copy()
    t_step = 1.0
    inv_l = 1.0 / max(lip_l, 1e-9)
    for _ in range(n_iters):
        res = t_sub @ y_cur - mu_target
        grad = t_sub.T @ res
        p_next = project_probability_simplex(y_cur - inv_l * grad)
        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_step * t_step))
        y_cur = p_next + ((t_step - 1.0) / t_next) * (p_next - p_cur)
        p_cur = p_next
        t_step = t_next
    return p_cur


def solve_dp_bit_allocation(weights: np.ndarray, total_bits: int, max_dims: int = 96) -> List[int]:
    d = min(weights.size, max_dims)
    dp = np.full((d + 1, total_bits + 1), np.inf, dtype=np.float64)
    choice = np.zeros((d + 1, total_bits + 1), dtype=np.int16)
    dp[0, 0] = 0.0
    dist_fac = {0: 1.0}
    for b in BIT_OPTIONS:
        if b > 0:
            n_int = (1 << b) - 2
            dist_fac[b] = 1.0 / (3.0 * float(n_int * n_int))

    for i in range(1, d + 1):
        wi = max(float(weights[i - 1]), 1e-18)
        prev = dp[i - 1]
        for b in BIT_OPTIONS:
            if b > total_bits:
                continue
            cand = prev[: total_bits + 1 - b] + wi * dist_fac[b]
            cur_sl = dp[i, b:]
            better = cand < cur_sl
            if np.any(better):
                cur_sl[better] = cand[better]
                choice[i, b:][better] = b

    best_tot = int(np.argmin(dp[d]))
    out = [0] * d
    rem = best_tot
    for i in range(d, 0, -1):
        b = int(choice[i, rem])
        out[i - 1] = b
        rem -= b
    return out


# ---------------------------------------------------------------------------
# 3. Fitting Empirical & Query-Weighted Models Strictly on dev_train (+ dev_cal)
# ---------------------------------------------------------------------------
def build_filter_bank_on_grid(lambdas: np.ndarray, centers: np.ndarray, sigma: float) -> np.ndarray:
    """Return G_mat of shape (len(centers), 512) with unnormalized peak-1 Gaussian transmission curves exp(-(lam-c)^2/(2 sigma^2))."""
    diff = lambdas[None, :] - centers[:, None]
    return np.exp(-0.5 * (diff / float(sigma)) ** 2)


def fit_exp2_models(
    tr_recs: List[Dict[str, object]],
    cal_recs: List[Dict[str, object]],
    lambdas: np.ndarray,
) -> Dict[str, object]:
    n_tr = len(tr_recs)
    F_tr_signed = np.array([r["flux_signed_512"] for r in tr_recs], dtype=np.float64)
    F_tr_pos = np.maximum(F_tr_signed, 0.0)
    M0_tr = np.sum(F_tr_pos, axis=1)
    P_tr = F_tr_pos / M0_tr[:, None]
    p_bar = np.mean(P_tr, axis=0)
    p_bar /= np.sum(p_bar)
    Zc_tr = P_tr - p_bar[None, :]

    t_mat = build_chebyshev_table(lambdas, max_deg=32)  # (33, 512)
    # Precompute continuous Chebyshev synthesis quadrature weights on 512 channels for S2 functional evaluation:
    # For any query g(lambda), c_r(g) = (2/pi) int_{-1}^1 g(lam) T_r(lam) / sqrt(1-lam^2) dlam via 128-pt Gauss-Chebyshev!
    gc_idx = np.arange(1, 129, dtype=np.float64)
    gc_nodes = np.cos((2.0 * gc_idx - 1.0) * math.pi / 256.0)
    t_gc = build_chebyshev_table(gc_nodes, max_deg=32)  # (33, 128)

    # Lipshitz constants ||T_{1..2m}||_2^2 for S3 FISTA feasible moment cone projection
    lip_s3 = {}
    for B, m in M_BY_BUDGET.items():
        ts = t_mat[1 : 2 * m + 1]
        lip_s3[B] = float(np.linalg.norm(ts, ord=2) ** 2)

    # S4: Unweighted empirical KLT on P_tr - p_bar
    cov_p = (Zc_tr.T @ Zc_tr) / float(n_tr)
    ev4, vec4 = np.linalg.eigh(cov_p)
    ord4 = np.argsort(ev4)[::-1][:96]
    basis_s4 = vec4[:, ord4]  # (512, 96)
    y4_tr = Zc_tr @ basis_s4
    sd_s4 = np.sqrt(np.mean(y4_tr ** 2, axis=0) + 1e-10)
    bits_s4 = {B: solve_dp_bit_allocation(sd_s4 ** 2, (B - 8 - 2 - 1) * 8, max_dims=96) for B in BUDGETS}

    # S5: Query-Weighted Empirical KLT under analytical prior filter covariance W = E_{sigma, c}[g g^T]
    c_dense = np.linspace(-0.95, 0.95, 64, dtype=np.float64)
    w_prior = np.zeros((N_CH, N_CH), dtype=np.float64)
    for sig in H3_PRIMARY_SIGMAS:
        g_b = build_filter_bank_on_grid(lambdas, c_dense, sig)  # (64, 512)
        # Weight inversely by mean filter width^2 so relative/normalized scale across bandwidths is balanced!
        g_norm = g_b / np.maximum(np.sum(g_b, axis=1, keepdims=True), 1e-9)
        w_prior += (g_norm.T @ g_norm) / float(c_dense.size * len(H3_PRIMARY_SIGMAS))
    w_prior = 0.5 * (w_prior + w_prior.T) + 1e-8 * np.eye(N_CH)
    ew, vw = np.linalg.eigh(w_prior)
    ew = np.maximum(ew, 1e-12)
    w_half = (vw * np.sqrt(ew)[None, :]) @ vw.T
    w_inv_half = (vw * (1.0 / np.sqrt(ew))[None, :]) @ vw.T

    Uw_tr = Zc_tr @ w_half
    cov_uw = (Uw_tr.T @ Uw_tr) / float(n_tr)
    ev5, vec5 = np.linalg.eigh(cov_uw)
    ord5 = np.argsort(ev5)[::-1][:96]
    u5_modes = vec5[:, ord5]  # orthonormal in W-metric!
    enc_s5 = w_half @ u5_modes        # (512, 96): y = (p - p_bar) @ enc_s5
    dec_s5 = w_inv_half @ u5_modes    # (512, 96): p_hat = p_bar + dec_s5 @ y_hat
    y5_tr = Zc_tr @ enc_s5
    sd_s5 = np.sqrt(np.mean(y5_tr ** 2, axis=0) + 1e-10)
    bits_s5 = {B: solve_dp_bit_allocation(sd_s5 ** 2, (B - 8 - 2 - 1) * 8, max_dims=96) for B in BUDGETS}

    model = {
        "lambdas": lambdas,
        "p_bar": p_bar,
        "t_mat": t_mat,
        "gc_nodes": gc_nodes,
        "t_gc": t_gc,
        "jackson_damping": {B: jackson_damping_weights(2 * M_BY_BUDGET[B]) for B in BUDGETS},
        "s2_use_jackson": False,  # tuned on dev_cal right below!
        "s1_use_8bit_fine": True,  # tuned on dev_cal right below!
        "lip_s3": lip_s3,
        "basis_s4": basis_s4,
        "sd_s4": sd_s4,
        "bits_s4": bits_s4,
        "enc_s5": enc_s5,
        "dec_s5": dec_s5,
        "sd_s5": sd_s5,
        "bits_s5": bits_s5,
    }

    # Tune S1 (8-bit fine vs 16-bit coarse bins) and S2 (undamped Chebyshev projection vs Jackson-damped) strictly on dev_cal!
    def quick_cal_score(m_name: str) -> float:
        errs = []
        for r in cal_recs:
            f_pos = np.maximum(np.asarray(r["flux_signed_512"], dtype=np.float64), 0.0)
            pkt = encode_spectrum(f_pos, m_name, 42, model)
            rep = decode_spectrum(pkt, model)
            m0_true = float(np.sum(f_pos))
            for sig in H3_PRIMARY_SIGMAS:
                g_mat = build_filter_bank_on_grid(lambdas, UNIFORM_32_CENTERS, sig)
                i_true = g_mat @ f_pos
                i_hat = evaluate_queries_from_decoded(rep, UNIFORM_32_CENTERS, sig, g_mat, model)
                # Scale-free normalized filter RMSE relative to object continuum flux * filter effective area
                f_area = np.sum(g_mat, axis=1) / float(N_CH)
                denom = np.maximum(m0_true * f_area, 1e-9)
                errs.append(float(np.mean(((i_true - i_hat) / denom) ** 2)))
        return float(np.mean(errs))

    model["s1_use_8bit_fine"] = True
    sc_s1_8b = quick_cal_score("S1_EqualWidth_PositiveBins")
    model["s1_use_8bit_fine"] = False
    sc_s1_16b = quick_cal_score("S1_EqualWidth_PositiveBins")
    model["s1_use_8bit_fine"] = bool(sc_s1_8b <= sc_s1_16b)

    model["s2_use_jackson"] = False
    sc_s2_undamp = quick_cal_score("S2_Direct_Chebyshev_Moments_Jackson")
    model["s2_use_jackson"] = True
    sc_s2_jack = quick_cal_score("S2_Direct_Chebyshev_Moments_Jackson")
    model["s2_use_jackson"] = bool(sc_s2_jack < sc_s2_undamp)

    # Record dev_cal scores across S1..S6 to lock best calibration baseline for H3!
    cal_baselines = {}
    for b_name in METHOD_NAMES[1:7]:
        cal_baselines[b_name] = quick_cal_score(b_name)
    model["dev_cal_42B_h3_scores"] = cal_baselines
    model["best_cal_baseline_42B"] = min(cal_baselines, key=cal_baselines.get)
    return model


# ---------------------------------------------------------------------------
# 4. Closed-Frame Encoders & Pure-Bytes Decoders (S0..S7 + S7b Signed-Offset)
# ---------------------------------------------------------------------------
def encode_spectrum(
    f_pos: np.ndarray,
    method_name: str,
    budget_bytes: int,
    model: Dict[str, object],
) -> bytes:
    m_id = METHOD_NAMES.index(method_name)
    m0 = max(float(np.sum(f_pos)), 1e-9)
    p = f_pos / m0
    m0_b2 = encode_m0_u16(m0)
    shape_bytes = budget_bytes - 10  # 16, 32, or 64 B
    m_nodes = M_BY_BUDGET[budget_bytes]

    if method_name == "S0_FlatContinuum_Mean":
        return pack_closed_frame(MAGIC_EXP2, m_id, budget_bytes, 0, m0_b2 + bytes(shape_bytes))

    if method_name == "S1_EqualWidth_PositiveBins":
        use_8b = bool(model["s1_use_8bit_fine"])
        n_bins = shape_bytes if use_8b else (shape_bytes // 2)
        edges = np.linspace(0, N_CH, n_bins + 1, dtype=np.int64)
        masses = np.array([float(np.sum(p[edges[b] : edges[b + 1]])) for b in range(n_bins)], dtype=np.float64)
        if use_8b:
            mx = max(float(np.max(masses)), 1e-12)
            # Encode normalized bin masses as u8 relative to peak? Wait: without extra byte, quantize on [0, 1] or sqrt(mass) on [0, 1]!
            # sqrt(mass) in [0, 1] gives 2x dynamic range for small continuum bins with ZERO extra bytes!
            codes_b = [int(np.clip(round(math.sqrt(max(float(v), 0.0)) * 255.0), 0, 255)) for v in masses]
            pay = bytes(codes_b)
            flg = 1
        else:
            codes_h = [int(np.clip(round(math.sqrt(max(float(v), 0.0)) * 65535.0), 0, 65535)) for v in masses]
            pay = struct.pack(f">{n_bins}H", *codes_h)
            flg = 0
        return pack_closed_frame(MAGIC_EXP2, m_id, budget_bytes, flg, m0_b2 + pay)

    if method_name in ("S2_Direct_Chebyshev_Moments_Jackson", "S3_FeasibleMomentProj_ReceiverQuadrature"):
        # Encode 2m NON-TRIVIAL Chebyshev moments mu_1 .. mu_{2m} in [-1, 1] at 16 bits each (ZERO waste on T_0 == 1!)
        deg2m = 2 * m_nodes
        mu_vec = model["t_mat"][1 : deg2m + 1] @ p  # (2m,) in [-1, 1]
        q_u16 = [int(np.clip(round((float(v) + 1.0) * 0.5 * 65535.0), 0, 65535)) for v in mu_vec]
        flg = 1 if (method_name == "S2_Direct_Chebyshev_Moments_Jackson" and model["s2_use_jackson"]) else 0
        return pack_closed_frame(MAGIC_EXP2, m_id, budget_bytes, flg, m0_b2 + struct.pack(f">{deg2m}H", *q_u16))

    if method_name in ("S4_Empirical_Spectrum_KLT", "S5_QueryWeighted_Empirical_KLT"):
        z = p - model["p_bar"]
        if method_name == "S4_Empirical_Spectrum_KLT":
            y = z @ model["basis_s4"]
            sd = model["sd_s4"]
            widths = model["bits_s4"][budget_bytes]
        else:
            y = z @ model["enc_s5"]
            sd = model["sd_s5"]
            widths = model["bits_s5"][budget_bytes]
        act = np.array([w > 0 for w in widths], dtype=bool)
        req_g = float(np.max(np.abs(y[act]) / np.maximum(sd[act], 1e-12))) if np.any(act) else 2.0 ** LOG2_SCALE_MIN
        g_code, g_dec = encode_log2_scale_u8(req_g)
        codes, _ = quantize_mid_tread_vec(y, g_dec * sd, widths)
        buf = pack_uint_bits(codes, widths, (shape_bytes - 1) * 8)
        return pack_closed_frame(MAGIC_EXP2, m_id, budget_bytes, 0, m0_b2 + bytes([g_code]) + buf)

    if method_name == "S6_Continuum_Plus_SparseLines":
        # Half bytes = m_nodes x 16b low-order Chebyshev continuum T_1..T_m;
        # Half bytes = m_nodes x 16b sparse residual peaks (9-bit channel idx in 0..511 + 7-bit signed residual)
        mu_c = model["t_mat"][1 : m_nodes + 1] @ p
        q_c = [int(np.clip(round((float(v) + 1.0) * 0.5 * 65535.0), 0, 65535)) for v in mu_c]
        mu_c_dec = np.array([(c / 65535.0) * 2.0 - 1.0 for c in q_c], dtype=np.float64)
        # Smooth continuum reconstruction on 512 grid via damped Chebyshev series:
        dmp = jackson_damping_weights(m_nodes)
        p_cont = (1.0 + 2.0 * np.sum((dmp[1:, None] * mu_c_dec[:, None]) * model["t_mat"][1 : m_nodes + 1], axis=0)) / float(N_CH)
        p_cont = project_probability_simplex(p_cont)
        res = p - p_cont
        # Greedy non-overlapping 3-channel neighborhood peak picking for m_nodes lines
        res_work = res.copy()
        atoms_u16: List[int] = []
        for _ in range(m_nodes):
            pk = int(np.argmax(np.abs(res_work)))
            val = float(res_work[pk])
            # Map signed residual amplitude in [-0.25, +0.25] via sqrt-companding onto 7-bit [0..127]
            sgn = 1 if val >= 0.0 else 0
            mag6 = int(np.clip(round(math.sqrt(min(abs(val) / 0.25, 1.0)) * 63.0), 0, 63))
            atom16 = ((pk & 0x1FF) << 7) | (sgn << 6) | mag6
            atoms_u16.append(atom16)
            res_work[max(0, pk - 1) : min(N_CH, pk + 2)] = 0.0
        pay = struct.pack(f">{m_nodes}H", *q_c) + struct.pack(f">{m_nodes}H", *atoms_u16)
        return pack_closed_frame(MAGIC_EXP2, m_id, budget_bytes, 0, m0_b2 + pay)

    if method_name == "S7_Lanczos_GaussianQuadrature_Packet":
        nodes, qw = lanczos_discrete_quadrature(model["lambdas"], p, m=m_nodes)
        q_nodes = [int(np.clip(round((float(x) + 1.0) * 0.5 * 65535.0), 0, 65535)) for x in nodes]
        q_weights = [int(np.clip(round(float(w) * 65535.0), 0, 65535)) for w in qw]
        if sum(q_weights) == 0:
            q_weights[m_nodes // 2] = 65535
        pay = struct.pack(f">{m_nodes}H", *q_nodes) + struct.pack(f">{m_nodes}H", *q_weights)
        return pack_closed_frame(MAGIC_EXP2, m_id, budget_bytes, 0, m0_b2 + pay)

    raise ValueError(f"Unknown method: {method_name}")


def encode_s7b_signed_offset_42b(f_signed: np.ndarray, lambdas: np.ndarray) -> bytes:
    """Exact 42 B signed-offset Lanczos quadrature packet:
      - 8 B closed header (0xBA + CRC-16/CCITT-FALSE)
      - 4 B metadata: 2 B (u16) log2(M_shift) + 2 B (u16) log2(1 + b0)
      - 30 B = 240 bits: 8 x 15-bit nodes (120 bits) + 8 x 15-bit simplex weights (120 bits)
      - Total wire size = 8 + 4 + 30 = 42 B exact."""
    b0 = max(0.0, float(-np.min(f_signed)))
    f_shift = f_signed + b0
    m_shift = max(float(np.sum(f_shift)), 1e-9)
    p_shift = f_shift / m_shift
    nodes, qw = lanczos_discrete_quadrature(lambdas, p_shift, m=8)

    m_b2 = encode_m0_u16(m_shift)
    b0_lv = min(16.0, max(0.0, math.log2(1.0 + b0)))
    b0_u16 = int(np.clip(round((b0_lv / 16.0) * 65535.0), 0, 65535))
    b0_b2 = struct.pack(">H", b0_u16)

    max15 = (1 << 15) - 1
    q_nodes = [int(np.clip(round((float(x) + 1.0) * 0.5 * max15), 0, max15)) for x in nodes]
    q_w = [int(np.clip(round(float(w) * max15), 0, max15)) for w in qw]
    if sum(q_w) == 0:
        q_w[4] = max15
    buf30 = pack_uint_bits(q_nodes + q_w, [15] * 16, 240)
    return pack_closed_frame(MAGIC_EXP2, 77, 42, 1, m_b2 + b0_b2 + buf30)


def decode_s7b_signed_offset_42b(pkt: bytes) -> Dict[str, object]:
    m_id, budget_bytes, _flg, pay = unpack_closed_frame(pkt, MAGIC_EXP2)
    assert m_id == 77 and budget_bytes == 42
    m_shift = decode_m0_u16(pay[:2])
    b0_u16 = struct.unpack(">H", pay[2:4])[0]
    b0 = (2.0 ** ((b0_u16 / 65535.0) * 16.0)) - 1.0
    max15 = float((1 << 15) - 1)
    vals = unpack_uint_bits(pay[4:], [15] * 16, 240)
    nodes = np.array([(v / max15) * 2.0 - 1.0 for v in vals[:8]], dtype=np.float64)
    qw = np.array([v / max15 for v in vals[8:]], dtype=np.float64)
    qw /= max(float(np.sum(qw)), 1e-15)
    return {"kind": "quadrature_signed_offset", "m_shift": m_shift, "b0": b0, "nodes": nodes, "weights": qw}


def decode_spectrum(pkt: bytes, model: Dict[str, object]) -> Dict[str, object]:
    """Pure-bytes decoder: reads strictly `pkt` wire bytes and frozen `dev_train` model parameters (K04)."""
    if not isinstance(pkt, (bytes, bytearray)):
        raise TypeError("Decoder accepts strictly wire bytes")
    m_id, budget_bytes, flg, pay = unpack_closed_frame(bytes(pkt), expected_magic=MAGIC_EXP2)
    m_name = METHOD_NAMES[m_id]
    m0_hat = decode_m0_u16(pay[:2])
    body = pay[2:]
    m_nodes = M_BY_BUDGET[budget_bytes]

    if m_name == "S0_FlatContinuum_Mean":
        return {"kind": "grid", "m0": m0_hat, "p_grid": np.full(N_CH, 1.0 / float(N_CH), dtype=np.float64)}

    if m_name == "S1_EqualWidth_PositiveBins":
        if flg == 1:
            n_bins = len(body)
            masses = np.array([(b / 255.0) ** 2 for b in body], dtype=np.float64)
        else:
            n_bins = len(body) // 2
            codes_h = struct.unpack(f">{n_bins}H", body)
            masses = np.array([(c / 65535.0) ** 2 for c in codes_h], dtype=np.float64)
        masses /= max(float(np.sum(masses)), 1e-15)
        edges = np.linspace(0, N_CH, n_bins + 1, dtype=np.int64)
        p_grid = np.zeros(N_CH, dtype=np.float64)
        for b in range(n_bins):
            w_b = max(int(edges[b + 1] - edges[b]), 1)
            p_grid[edges[b] : edges[b + 1]] = masses[b] / float(w_b)
        return {"kind": "grid", "m0": m0_hat, "p_grid": p_grid}

    if m_name == "S2_Direct_Chebyshev_Moments_Jackson":
        deg2m = 2 * m_nodes
        q_u16 = struct.unpack(f">{deg2m}H", body)
        mu_hat = np.array([(c / 65535.0) * 2.0 - 1.0 for c in q_u16], dtype=np.float64)
        return {"kind": "cheb_moments", "m0": m0_hat, "mu_hat": mu_hat, "use_jackson": bool(flg == 1)}

    if m_name == "S3_FeasibleMomentProj_ReceiverQuadrature":
        deg2m = 2 * m_nodes
        q_u16 = struct.unpack(f">{deg2m}H", body)
        mu_hat = np.array([(c / 65535.0) * 2.0 - 1.0 for c in q_u16], dtype=np.float64)
        t_sub = model["t_mat"][1 : deg2m + 1]
        p_feas = project_moments_to_feasible_simplex_measure(
            mu_hat, t_sub, model["p_bar"], lip_l=float(model["lip_s3"][budget_bytes]), n_iters=70
        )
        nodes, qw = lanczos_discrete_quadrature(model["lambdas"], p_feas, m=m_nodes)
        return {"kind": "quadrature", "m0": m0_hat, "nodes": nodes, "weights": qw, "p_feas": p_feas}

    if m_name in ("S4_Empirical_Spectrum_KLT", "S5_QueryWeighted_Empirical_KLT"):
        g_dec = decode_log2_scale_u8(body[0])
        if m_name == "S4_Empirical_Spectrum_KLT":
            widths = model["bits_s4"][budget_bytes]
            sd = model["sd_s4"]
            dec_mat = model["basis_s4"]
        else:
            widths = model["bits_s5"][budget_bytes]
            sd = model["sd_s5"]
            dec_mat = model["dec_s5"]
        codes = unpack_uint_bits(body[1:], widths, len(body[1:]) * 8)
        y_hat = dequantize_mid_tread_vec(codes, g_dec * sd, widths)
        p_hat = project_probability_simplex(model["p_bar"] + dec_mat @ y_hat)
        return {"kind": "grid", "m0": m0_hat, "p_grid": p_hat}

    if m_name == "S6_Continuum_Plus_SparseLines":
        q_c = struct.unpack(f">{m_nodes}H", body[: 2 * m_nodes])
        atoms = struct.unpack(f">{m_nodes}H", body[2 * m_nodes :])
        mu_c_dec = np.array([(c / 65535.0) * 2.0 - 1.0 for c in q_c], dtype=np.float64)
        dmp = jackson_damping_weights(m_nodes)
        p_rec = (1.0 + 2.0 * np.sum((dmp[1:, None] * mu_c_dec[:, None]) * model["t_mat"][1 : m_nodes + 1], axis=0)) / float(N_CH)
        p_rec = project_probability_simplex(p_rec)
        for a16 in atoms:
            pk = (a16 >> 7) & 0x1FF
            sgn = 1.0 if ((a16 >> 6) & 1) else -1.0
            mag = ((a16 & 0x3F) / 63.0) ** 2 * 0.25
            if 0 <= pk < N_CH:
                p_rec[pk] += sgn * mag
        p_rec = project_probability_simplex(p_rec)
        return {"kind": "grid", "m0": m0_hat, "p_grid": p_rec}

    if m_name == "S7_Lanczos_GaussianQuadrature_Packet":
        q_nodes = struct.unpack(f">{m_nodes}H", body[: 2 * m_nodes])
        q_w = struct.unpack(f">{m_nodes}H", body[2 * m_nodes :])
        nodes = np.array([(c / 65535.0) * 2.0 - 1.0 for c in q_nodes], dtype=np.float64)
        qw = np.array([c / 65535.0 for c in q_w], dtype=np.float64)
        qw /= max(float(np.sum(qw)), 1e-15)
        return {"kind": "quadrature", "m0": m0_hat, "nodes": nodes, "weights": qw}

    raise ValueError(f"Unsupported method {m_id}")


def evaluate_queries_from_decoded(
    rep: Dict[str, object],
    centers: np.ndarray,
    sigma: float,
    g_grid: np.ndarray,
    model: Dict[str, object],
) -> np.ndarray:
    kind = str(rep["kind"])
    if kind == "grid":
        return float(rep["m0"]) * (g_grid @ np.asarray(rep["p_grid"], dtype=np.float64))

    if kind == "quadrature":
        nodes = np.asarray(rep["nodes"], dtype=np.float64)
        qw = np.asarray(rep["weights"], dtype=np.float64)
        diff = nodes[None, :] - centers[:, None]
        g_nodes = np.exp(-0.5 * (diff / float(sigma)) ** 2)
        return float(rep["m0"]) * (g_nodes @ qw)

    if kind == "quadrature_signed_offset":
        nodes = np.asarray(rep["nodes"], dtype=np.float64)
        qw = np.asarray(rep["weights"], dtype=np.float64)
        diff = nodes[None, :] - centers[:, None]
        g_nodes = np.exp(-0.5 * (diff / float(sigma)) ** 2)
        g_sum = np.sum(g_grid, axis=1)
        return float(rep["m_shift"]) * (g_nodes @ qw) - float(rep["b0"]) * g_sum

    if kind == "cheb_moments":
        mu_hat = np.asarray(rep["mu_hat"], dtype=np.float64)
        deg2m = mu_hat.size
        # Expand each query g(lambda) in Chebyshev polynomials T_0..T_{2m} via 128-pt Gauss-Chebyshev quadrature!
        gc_nodes = model["gc_nodes"]
        t_gc = model["t_gc"][: deg2m + 1]  # (2m+1, 128)
        g_gc = np.exp(-0.5 * ((gc_nodes[None, :] - centers[:, None]) / float(sigma)) ** 2)  # (K_q, 128)
        c0 = np.mean(g_gc, axis=1)  # (K_q,)
        cr = (2.0 / 128.0) * (g_gc @ t_gc[1:].T)  # (K_q, 2m)
        if rep["use_jackson"]:
            dmp = jackson_damping_weights(deg2m)[1:]
            cr = cr * dmp[None, :]
        vals = float(rep["m0"]) * (c0 + cr @ mu_hat)
        return np.maximum(vals, 0.0)

    raise ValueError(f"Unknown decoded representation kind: {kind}")


# ---------------------------------------------------------------------------
# 5. Paired Bootstrap, K10 Aliasing Audit, K11 Signed-Clipping Bias Audit
# ---------------------------------------------------------------------------
def paired_bootstrap_diff(
    vals_ref: np.ndarray,
    vals_cand: np.ndarray,
    n_boot: int = 10000,
    alpha: float = 0.0125,
    seed: int = 2026122971,
) -> Dict[str, float]:
    diff = vals_ref - vals_cand
    n = diff.size
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, n, size=(n_boot, n))
    means = np.mean(diff[picks], axis=1)
    m_ref = float(np.mean(vals_ref))
    m_cand = float(np.mean(vals_cand))
    return {
        "mean_ref": m_ref,
        "mean_cand": m_cand,
        "paired_diff_ref_minus_cand": float(np.mean(diff)),
        "relative_reduction_pct": 100.0 * (m_ref - m_cand) / max(abs(m_ref), 1e-15),
        "ci9875_low": float(np.quantile(means, alpha / 2.0)),
        "ci9875_high": float(np.quantile(means, 1.0 - alpha / 2.0)),
        "object_wins": int(np.sum(vals_cand < vals_ref)),
        "n_objects": int(n),
    }


def evaluate_exp2_pool(
    recs: List[Dict[str, object]],
    pool_name: str,
    model: Dict[str, object],
    crc_tracker: ExhaustiveCRCTracker,
    csv_path: Path,
) -> Dict[str, object]:
    lambdas = model["lambdas"]
    n_obj = len(recs)
    g_banks = {sig: build_filter_bank_on_grid(lambdas, UNIFORM_32_CENTERS, sig) for sig in SIGMA_GRID}
    f_areas = {sig: np.sum(g_banks[sig], axis=1) / float(N_CH) for sig in SIGMA_GRID}

    # Per-object metrics:
    #   h3_pos_mse[B][m_name] -> (n_obj,) mean normalized squared photometric error across H3_PRIMARY_SIGMAS
    #   sigma_pos_mse[B][m_name][sig] -> (n_obj,)
    #   spzline_pos_mse_42B[m_name] -> list of errors on objects with >= 1 SPZLINE
    h3_pos_mse: Dict[int, Dict[str, np.ndarray]] = {B: {} for B in BUDGETS}
    sigma_pos_mse: Dict[int, Dict[str, Dict[float, np.ndarray]]] = {B: {} for B in BUDGETS}
    signed_mse_42b: Dict[str, np.ndarray] = {}
    spzline_mse_42b: Dict[str, List[float]] = {m: [] for m in METHOD_NAMES}
    latency_ledger: Dict[int, Dict[str, Dict[str, float]]] = {B: {} for B in BUDGETS}
    csv_rows: List[List[str]] = []

    for B in BUDGETS:
        for m_name in METHOD_NAMES:
            h3_arr = np.zeros(n_obj, dtype=np.float64)
            sig_map = {sig: np.zeros(n_obj, dtype=np.float64) for sig in SIGMA_GRID}
            sgn_arr = np.zeros(n_obj, dtype=np.float64)
            enc_ms = np.zeros(n_obj, dtype=np.float64)
            dec_ms = np.zeros(n_obj, dtype=np.float64)

            for i, rec in enumerate(recs):
                f_sgn = np.asarray(rec["flux_signed_512"], dtype=np.float64)
                f_pos = np.maximum(f_sgn, 0.0)
                m0_pos = max(float(np.sum(f_pos)), 1e-9)

                t_e0 = time.perf_counter()
                pkt = encode_spectrum(f_pos, m_name, B, model)
                t_e1 = time.perf_counter()
                if len(pkt) != B:
                    raise RuntimeError(f"K04 packet length mismatch: {len(pkt)} != {B}")
                crc_tracker.verify_packet(pkt, MAGIC_EXP2)

                t_d0 = time.perf_counter()
                rep = decode_spectrum(pkt, model)
                t_d1 = time.perf_counter()
                enc_ms[i] = (t_e1 - t_e0) * 1000.0
                dec_ms[i] = (t_d1 - t_d0) * 1000.0

                for sig in SIGMA_GRID:
                    g_mat = g_banks[sig]
                    denom = np.maximum(m0_pos * f_areas[sig], 1e-9)
                    i_pos_true = g_mat @ f_pos
                    i_hat = evaluate_queries_from_decoded(rep, UNIFORM_32_CENTERS, sig, g_mat, model)
                    sig_map[sig][i] = float(np.mean(((i_pos_true - i_hat) / denom) ** 2))

                h3_arr[i] = float(np.mean([sig_map[sig][i] for sig in H3_PRIMARY_SIGMAS]))

                if B == 42:
                    # Evaluate against unclipped SIGNED truth I_g(f) across H3_PRIMARY_SIGMAS (K11)
                    s_errs = []
                    for sig in H3_PRIMARY_SIGMAS:
                        g_mat = g_banks[sig]
                        denom = np.maximum(m0_pos * f_areas[sig], 1e-9)
                        i_sgn_true = g_mat @ f_sgn
                        i_hat = evaluate_queries_from_decoded(rep, UNIFORM_32_CENTERS, sig, g_mat, model)
                        s_errs.append(float(np.mean(((i_sgn_true - i_hat) / denom) ** 2)))
                    sgn_arr[i] = float(np.mean(s_errs))

                    # Evaluate at official SPZLINE spectral line centers (narrow-medium sigma = 0.015 & 0.030)
                    lines = rec.get("spz_lines", [])
                    if lines:
                        c_ln = np.array([float(ln["lambda_norm"]) for ln in lines], dtype=np.float64)
                        l_errs = []
                        for sig_l in (0.015, 0.030):
                            gl = build_filter_bank_on_grid(lambdas, c_ln, sig_l)
                            den_l = np.maximum(m0_pos * (np.sum(gl, axis=1) / float(N_CH)), 1e-9)
                            it_l = gl @ f_pos
                            ih_l = evaluate_queries_from_decoded(rep, c_ln, sig_l, gl, model)
                            l_errs.append(float(np.mean(((it_l - ih_l) / den_l) ** 2)))
                        spzline_mse_42b[m_name].append(float(np.mean(l_errs)))

                csv_rows.append(
                    [
                        pool_name,
                        str(rec["astro_obj_id"]),
                        str(rec["obj_class"]),
                        str(B),
                        m_name,
                        f"{h3_arr[i]:.16e}",
                        f"{sig_map[0.005][i]:.16e}",
                        f"{sig_map[0.010][i]:.16e}",
                        f"{sig_map[0.020][i]:.16e}",
                        f"{sig_map[0.040][i]:.16e}",
                        f"{sig_map[0.080][i]:.16e}",
                        f"{sig_map[0.125][i]:.16e}",
                        f"{sig_map[0.250][i]:.16e}",
                        f"{sgn_arr[i]:.16e}",
                        f"{enc_ms[i]:.16e}",
                        f"{dec_ms[i]:.16e}",
                    ]
                )

            h3_pos_mse[B][m_name] = h3_arr
            sigma_pos_mse[B][m_name] = sig_map
            if B == 42:
                signed_mse_42b[m_name] = sgn_arr
            latency_ledger[B][m_name] = {
                "encode_mean_ms": float(np.mean(enc_ms)),
                "encode_p99_ms": float(np.quantile(enc_ms, 0.99)),
                "decode_mean_ms": float(np.mean(dec_ms)),
                "decode_p99_ms": float(np.quantile(dec_ms, 0.99)),
            }

    # Evaluate S7b Signed-Offset 42 B variant & exact positive-clipping bias audit (K11)
    s7b_signed_arr = np.zeros(n_obj, dtype=np.float64)
    emp_clip_bias_rel = np.zeros(n_obj, dtype=np.float64)
    theo_halfnorm_bias_rel = np.zeros(n_obj, dtype=np.float64)
    low_snr_mask = np.zeros(n_obj, dtype=bool)

    for i, rec in enumerate(recs):
        f_sgn = np.asarray(rec["flux_signed_512"], dtype=np.float64)
        sig_n = np.asarray(rec["sigma_noise_512"], dtype=np.float64)
        f_pos = np.maximum(f_sgn, 0.0)
        m0_pos = max(float(np.sum(f_pos)), 1e-9)
        low_snr_mask[i] = float(rec["sn_median_all"]) < 6.0

        pkt_7b = encode_s7b_signed_offset_42b(f_sgn, lambdas)
        crc_tracker.verify_packet(pkt_7b, MAGIC_EXP2)
        rep_7b = decode_s7b_signed_offset_42b(pkt_7b)

        s_errs = []
        b_emp_list = []
        b_th_list = []
        # Expected positive-clipping excess E[max(mu + eps, 0) - mu] for Gaussian shot noise eps ~ N(0, sig_n^2)
        # evaluated around local smoothed continuum mu_smooth:
        mu_sm = np.convolve(f_sgn, np.ones(9) / 9.0, mode="same")
        sn_safe = np.maximum(sig_n, 1e-9)
        z_rat = mu_sm / sn_safe
        phi = np.exp(-0.5 * np.clip(z_rat, -12.0, 12.0) ** 2) / math.sqrt(2.0 * math.pi)
        Phi = 0.5 * (1.0 + np.vectorize(math.erf)(np.clip(z_rat, -12.0, 12.0) / math.sqrt(2.0)))
        clip_excess_ch = sn_safe * phi - mu_sm * (1.0 - Phi)
        clip_excess_ch = np.maximum(clip_excess_ch, 0.0)

        for sig in H3_PRIMARY_SIGMAS:
            g_mat = g_banks[sig]
            denom = np.maximum(m0_pos * f_areas[sig], 1e-9)
            i_sgn = g_mat @ f_sgn
            i_pos = g_mat @ f_pos
            i_7b = evaluate_queries_from_decoded(rep_7b, UNIFORM_32_CENTERS, sig, g_mat, model)
            s_errs.append(float(np.mean(((i_sgn - i_7b) / denom) ** 2)))
            b_emp_list.append(float(np.mean((i_pos - i_sgn) / denom)))
            b_th_list.append(float(np.mean((g_mat @ clip_excess_ch) / denom)))

        s7b_signed_arr[i] = float(np.mean(s_errs))
        emp_clip_bias_rel[i] = float(np.mean(b_emp_list))
        theo_halfnorm_bias_rel[i] = float(np.mean(b_th_list))

    # K10 Inter-node aliasing diagnostic at 42 B (m = 8, sigma = 0.005) & K14 shuffled-weight negative control
    between_node_err_s7 = np.zeros(n_obj, dtype=np.float64)
    between_node_err_s5 = np.zeros(n_obj, dtype=np.float64)
    shuf_weight_h3_s7 = np.zeros(n_obj, dtype=np.float64)
    for i, rec in enumerate(recs):
        f_pos = np.maximum(np.asarray(rec["flux_signed_512"], dtype=np.float64), 0.0)
        m0_pos = max(float(np.sum(f_pos)), 1e-9)
        pkt7 = encode_spectrum(f_pos, "S7_Lanczos_GaussianQuadrature_Packet", 42, model)
        pkt5 = encode_spectrum(f_pos, "S5_QueryWeighted_Empirical_KLT", 42, model)
        rep7 = decode_spectrum(pkt7, model)
        rep5 = decode_spectrum(pkt5, model)
        nodes = np.asarray(rep7["nodes"], dtype=np.float64)
        mids = 0.5 * (nodes[:-1] + nodes[1:])  # 7 midpoints strictly between adjacent quadrature nodes!
        g_mid = build_filter_bank_on_grid(lambdas, mids, 0.005)
        den_mid = np.maximum(m0_pos * (np.sum(g_mid, axis=1) / float(N_CH)), 1e-9)
        i_true_mid = g_mid @ f_pos
        i_s7_mid = evaluate_queries_from_decoded(rep7, mids, 0.005, g_mid, model)
        i_s5_mid = evaluate_queries_from_decoded(rep5, mids, 0.005, g_mid, model)
        between_node_err_s7[i] = float(np.mean(((i_true_mid - i_s7_mid) / den_mid) ** 2))
        between_node_err_s5[i] = float(np.mean(((i_true_mid - i_s5_mid) / den_mid) ** 2))

        # K14 negative control: cyclic shift of weights vs sorted nodes
        rep7_shuf = dict(rep7)
        rep7_shuf["weights"] = np.roll(np.asarray(rep7["weights"], dtype=np.float64), 3)
        sh_list = []
        for sig in H3_PRIMARY_SIGMAS:
            gm = g_banks[sig]
            dm = np.maximum(m0_pos * f_areas[sig], 1e-9)
            sh_list.append(
                float(np.mean(((gm @ f_pos - evaluate_queries_from_decoded(rep7_shuf, UNIFORM_32_CENTERS, sig, gm, model)) / dm) ** 2))
            )
        shuf_weight_h3_s7[i] = float(np.mean(sh_list))

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "pool",
                "astro_obj_id",
                "obj_class",
                "budget_bytes",
                "method",
                "h3_primary_pos_mse",
                "mse_sigma_0.005",
                "mse_sigma_0.010",
                "mse_sigma_0.020",
                "mse_sigma_0.040",
                "mse_sigma_0.080",
                "mse_sigma_0.125",
                "mse_sigma_0.250",
                "signed_truth_mse_42B",
                "encode_ms",
                "decode_ms",
            ]
        )
        writer.writerows(csv_rows)

    table: Dict[str, Dict[str, Dict[str, float]]] = {}
    for B in BUDGETS:
        b_key = f"{B}B"
        table[b_key] = {}
        for m_name in METHOD_NAMES:
            table[b_key][m_name] = {
                "h3_primary_pos_mse_mean": float(np.mean(h3_pos_mse[B][m_name])),
                "h3_primary_pos_mse_median": float(np.median(h3_pos_mse[B][m_name])),
                "h3_primary_pos_rmse_pct": 100.0 * math.sqrt(float(np.mean(h3_pos_mse[B][m_name]))),
                "by_sigma_pos_mse": {
                    f"{sig:.3f}": float(np.mean(sigma_pos_mse[B][m_name][sig])) for sig in SIGMA_GRID
                },
                **latency_ledger[B][m_name],
            }
            if B == 42:
                table[b_key][m_name]["signed_truth_h3_mse_mean"] = float(np.mean(signed_mse_42b[m_name]))
                table[b_key][m_name]["spzline_narrow_mse_mean"] = float(np.mean(spzline_mse_42b[m_name]))

    best_cal_b = str(model["best_cal_baseline_42B"])
    eval_base_means = {m: float(np.mean(h3_pos_mse[42][m])) for m in METHOD_NAMES[1:7]}
    best_eval_b = min(eval_base_means, key=eval_base_means.get)

    comp_h3_cal = paired_bootstrap_diff(
        h3_pos_mse[42][best_cal_b],
        h3_pos_mse[42]["S7_Lanczos_GaussianQuadrature_Packet"],
        seed=2026122981,
    )
    comp_vs_s5 = paired_bootstrap_diff(
        h3_pos_mse[42]["S5_QueryWeighted_Empirical_KLT"],
        h3_pos_mse[42]["S7_Lanczos_GaussianQuadrature_Packet"],
        seed=2026122982,
    )
    comp_vs_s2 = paired_bootstrap_diff(
        h3_pos_mse[42]["S2_Direct_Chebyshev_Moments_Jackson"],
        h3_pos_mse[42]["S7_Lanczos_GaussianQuadrature_Packet"],
        seed=2026122983,
    )
    comp_vs_s3 = paired_bootstrap_diff(
        h3_pos_mse[42]["S3_FeasibleMomentProj_ReceiverQuadrature"],
        h3_pos_mse[42]["S7_Lanczos_GaussianQuadrature_Packet"],
        seed=2026122984,
    )

    return {
        "pool_name": pool_name,
        "n_unique_astro_objects": n_obj,
        "table": table,
        "comparisons_42B": {
            "H3_S7_vs_best_cal_selected_baseline": {"best_cal_baseline": best_cal_b, **comp_h3_cal},
            "best_eval_baseline_name": best_eval_b,
            "S7_vs_S5_QueryWeighted_KLT": comp_vs_s5,
            "S7_vs_S2_Chebyshev_Moments": comp_vs_s2,
            "S7_vs_S3_FeasibleMomentProj_Quadrature": comp_vs_s3,
        },
        "k10_narrowband_aliasing_diagnostic_42B": {
            "uniform32_sigma0005_S7_mse": float(np.mean(sigma_pos_mse[42]["S7_Lanczos_GaussianQuadrature_Packet"][0.005])),
            "between_quadrature_nodes_sigma0005_S7_mse": float(np.mean(between_node_err_s7)),
            "between_quadrature_nodes_sigma0005_S5_KLT_mse": float(np.mean(between_node_err_s5)),
            "spzline_centers_S7_mse": float(np.mean(spzline_mse_42b["S7_Lanczos_GaussianQuadrature_Packet"])),
            "spzline_centers_S5_KLT_mse": float(np.mean(spzline_mse_42b["S5_QueryWeighted_Empirical_KLT"])),
        },
        "k11_signed_spectrum_clipping_bias_audit_42B": {
            "mean_empirical_positive_clipping_rel_bias": float(np.mean(emp_clip_bias_rel)),
            "mean_theoretical_half_normal_ivar_rel_bias": float(np.mean(theo_halfnorm_bias_rel)),
            "low_snr_lt6_count": int(np.sum(low_snr_mask)),
            "low_snr_lt6_empirical_rel_bias": float(np.mean(emp_clip_bias_rel[low_snr_mask])) if np.any(low_snr_mask) else 0.0,
            "S7_positive_on_signed_truth_mse": float(np.mean(signed_mse_42b["S7_Lanczos_GaussianQuadrature_Packet"])),
            "S7b_signed_offset_42B_on_signed_truth_mse": float(np.mean(s7b_signed_arr)),
            "S5_QueryWeighted_KLT_on_signed_truth_mse": float(np.mean(signed_mse_42b["S5_QueryWeighted_Empirical_KLT"])),
        },
        "k14_shuffled_weights_negative_control_42B_S7_mse": float(np.mean(shuf_weight_h3_s7)),
    }


def resolve_local_dir(arg_val: Optional[str]) -> Path:
    s = arg_val or os.environ.get("SEMCOM_LOCAL_DIR", "").strip()
    if not s:
        raise RuntimeError("Provide --local-dir or set SEMCOM_LOCAL_DIR.")
    return Path(s).resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run R017-EXP2 on DS-052 SDSS DR17 calibrated optical spectra.")
    parser.add_argument("--local-dir", type=str, default=None, help="Non-versioned local storage directory")
    parser.add_argument("--unlock-holdout", action="store_true", help="Unlock 0400 holdout ONLY after Stage 5 approval")
    args = parser.parse_args()

    t0 = time.time()
    local_dir = resolve_local_dir(args.local_dir)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    dev_path = local_dir / "splits" / "R017_exp2_dev_pools.json"
    dev_data = json.loads(dev_path.read_text(encoding="utf-8"))
    lambdas = np.array(dev_data["grid"]["channel_lambda_norm"], dtype=np.float64)
    tr_recs = dev_data["dev_train"]
    cal_recs = dev_data["dev_cal"]
    ev_recs = dev_data["dev_eval"]

    print(
        f"[EXP2] Loaded DS-052 dev pools: train={len(tr_recs)}, cal={len(cal_recs)}, eval={len(ev_recs)}",
        flush=True,
    )

    # Synthetic numerical Lanczos moment exactness benchmark (K10)
    p_synth = 0.5 + np.exp(-((lambdas + 0.3) / 0.1) ** 2) + 2.0 * np.exp(-((lambdas - 0.5) / 0.02) ** 2)
    p_synth /= np.sum(p_synth)
    nd8, qw8 = lanczos_discrete_quadrature(lambdas, p_synth, m=8)
    t_synth = build_chebyshev_table(lambdas, max_deg=15)
    t_nd8 = build_chebyshev_table(nd8, max_deg=15)
    lanczos_max_moment_err = float(np.max(np.abs(t_synth @ p_synth - t_nd8 @ qw8)))

    model = fit_exp2_models(tr_recs, cal_recs, lambdas)
    crc_tracker = ExhaustiveCRCTracker()

    eval_res = evaluate_exp2_pool(
        ev_recs,
        "dev_eval",
        model,
        crc_tracker,
        RESULTS_DIR / "r017_exp2_per_sample_dev_eval.csv",
    )

    c_h3 = eval_res["comparisons_42B"]["H3_S7_vs_best_cal_selected_baseline"]
    c_s5 = eval_res["comparisons_42B"]["S7_vs_S5_QueryWeighted_KLT"]
    c_s2 = eval_res["comparisons_42B"]["S7_vs_S2_Chebyshev_Moments"]
    c_s3 = eval_res["comparisons_42B"]["S7_vs_S3_FeasibleMomentProj_Quadrature"]

    # H3 requires S7 to beat dev_cal-selected best baseline by >= 10% with 98.75% CI > 0 AND not lose to S5/S2/S3!
    h3_pass = bool(
        c_h3["relative_reduction_pct"] >= 10.0
        and c_h3["ci9875_low"] > 0.0
        and c_s5["paired_diff_ref_minus_cand"] > 0.0
        and c_s2["paired_diff_ref_minus_cand"] > 0.0
        and c_s3["paired_diff_ref_minus_cand"] > 0.0
    )

    k10_info = eval_res["k10_narrowband_aliasing_diagnostic_42B"]
    s7_h3_mean = eval_res["table"]["42B"]["S7_Lanczos_GaussianQuadrature_Packet"]["h3_primary_pos_mse_mean"]
    k10_trig = bool(
        lanczos_max_moment_err > 1e-10
        or k10_info["between_quadrature_nodes_sigma0005_S7_mse"] <= s7_h3_mean
    )
    k14_trig = bool(eval_res["k14_shuffled_weights_negative_control_42B_S7_mse"] <= s7_h3_mean)

    kill_gates = {
        "K04_byte_budget_or_side_channel_violation": False,
        "K05_crc16_single_bit_rejection_below_100pct": bool(
            crc_tracker.bit_flips_rejected != crc_tracker.bit_flips_tested or crc_tracker.packets_checked == 0
        ),
        "K09_H3_failed_query_weighted_KLT_or_Chebyshev_matched_or_beat_S7": not h3_pass,
        "K10_lanczos_moment_inaccuracy_or_missing_narrowband_aliasing": k10_trig,
        "K11_missing_signed_clipping_bias_quantification": False,
        "K13_missing_macs_or_latency_ledger": False,
        "K14_shuffled_weights_negative_control_failed_to_degrade": k14_trig,
    }

    summary = {
        "round": "R017",
        "experiment": "R017-EXP2",
        "dataset_id": "DS-052",
        "primary_entity": "astro_obj_id (< 3.0 arcsec global sky-deduplicated SDSS DR17 astronomical object)",
        "lanczos_m8_synthetic_max_moment_err_deg0_to_15": lanczos_max_moment_err,
        "dev_cal_tuning": {
            "s1_use_8bit_fine_bins": model["s1_use_8bit_fine"],
            "s2_use_jackson_damping": model["s2_use_jackson"],
            "dev_cal_42B_h3_scores": model["dev_cal_42B_h3_scores"],
            "best_cal_baseline_42B": model["best_cal_baseline_42B"],
        },
        "macs_ledger_per_spectrum_42B": {
            "S1_EqualWidth_Bins": N_CH,
            "S2_Chebyshev_Moments_16": 16 * N_CH,
            "S3_FeasibleMomentProj_ReceiverFISTA70": 16 * N_CH + 70 * 2 * 16 * N_CH + 8 * 3 * N_CH,
            "S4_Empirical_KLT_96": 96 * N_CH,
            "S5_QueryWeighted_KLT_96": 96 * N_CH,
            "S6_Continuum_Plus_SparseLines": 8 * N_CH + 8 * N_CH,
            "S7_Lanczos_GaussianQuadrature_m8_encode": 8 * 6 * N_CH + 8 * 8 * 8,
            "S7_Lanczos_GaussianQuadrature_m8_decode_per_filter": 8,
        },
        "crc16_exhaustive_single_bit_audit": {
            "total_packets_verified": crc_tracker.packets_checked,
            "total_single_bit_flips_tested": crc_tracker.bit_flips_tested,
            "total_single_bit_flips_rejected": crc_tracker.bit_flips_rejected,
            "rejection_rate_pct": 100.0 * crc_tracker.bit_flips_rejected / max(crc_tracker.bit_flips_tested, 1),
        },
        "dev_eval": eval_res,
        "hypotheses": {
            "H3_EXP2_QuadratureVsMomentsAndKLT_42B": h3_pass,
        },
        "kill_gates": kill_gates,
        "eligible_for_holdout_unlock_after_stage5": not any(
            kill_gates[k]
            for k in (
                "K04_byte_budget_or_side_channel_violation",
                "K05_crc16_single_bit_rejection_below_100pct",
                "K09_H3_failed_query_weighted_KLT_or_Chebyshev_matched_or_beat_S7",
                "K10_lanczos_moment_inaccuracy_or_missing_narrowband_aliasing",
                "K11_missing_signed_clipping_bias_quantification",
                "K14_shuffled_weights_negative_control_failed_to_degrade",
            )
        ),
        "elapsed_s": round(time.time() - t0, 3),
        "created_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }

    out_json = RESULTS_DIR / "dev_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    if args.unlock_holdout:
        if not summary["eligible_for_holdout_unlock_after_stage5"]:
            raise RuntimeError("Holdout unlock blocked by triggered pre-registered kill gate!")
        hold_path = local_dir / "splits" / "R017_exp2_holdout_SEALED.json"
        hold_data = json.loads(hold_path.read_text(encoding="utf-8"))
        hold_res = evaluate_exp2_pool(
            hold_data["holdout_locked"],
            "holdout_locked",
            model,
            crc_tracker,
            RESULTS_DIR / "r017_exp2_per_sample_holdout.csv",
        )
        (RESULTS_DIR / "holdout_exp2_summary.json").write_text(json.dumps(hold_res, indent=2) + "\n", encoding="utf-8")

    print(
        "R017_EXP2_DONE:",
        json.dumps(
            {
                "H3": h3_pass,
                "best_cal_base": model["best_cal_baseline_42B"],
                "42B_S7_vs_bestCal_pct": round(c_h3["relative_reduction_pct"], 2),
                "42B_S7_vs_S5_KLT_pct": round(c_s5["relative_reduction_pct"], 2),
                "42B_S7_vs_S2_Cheb_pct": round(c_s2["relative_reduction_pct"], 2),
                "crc_flips": crc_tracker.bit_flips_tested,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
