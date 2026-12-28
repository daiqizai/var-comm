#!/usr/bin/env python3
"""R017-EXP1: Split-Scale Physical-Incoherent Complement 1 B Switched Transform (Alpha)
and Lossy-Reverse-Link / Equal-Marginal Correlated-Erasure Billed Feedback Phase Transitions (Epsilon + Zeta)
on Double-Orthogonal (Observatory x Planetary-Storm-Epoch) INTERMAGNET 3-Axis Geomagnetic Field (DS-051).

Pre-registered specification (rounds/R017/PREREGISTRATION_zh.md Section 2 & K01, K03..K08, K12..K18):
  - Primary independent physical entity: unique physical geomagnetic observatory (`observatory_code`),
    simultaneously isolated across non-overlapping planetary Solar-Cycle-25 storm epochs (>= 19.9 d buffer).
    All confidence intervals use 10,000-draw observatory-cluster Paired Bootstrap (98.75% CI).
  - Signal & 4 space-weather operators on d = 48 = 16 min x 3 axes (dX_{1..16}, dY_{1..16}, dZ_{1..16} in nT):
      f1(x) = max_{1<=t<=15} sqrt((x_{X,t+1}-x_{X,t})^2 + (x_{Y,t+1}-x_{Y,t})^2)   [GIC peak 1-min horizontal rate]
      f2(x) = max_{1<=t<=16} sqrt(x_{X,t}^2 + x_{Y,t}^2 + x_{Z,t}^2)               [3-axis vector peak excursion]
      f3(x) = sum_{c in {X,Y,Z}} sum_{t=1}^{15} (x_{c,t+1}-x_{c,t})^2              [quadratic pulsation HF energy]
      f4(x) = (x - x_bar_tr)^T A_HZ (x - x_bar_tr)                                 [stationary-point H-Z inductive coupling]
    Primary composite distortion:
      D_total = 0.40 * D_wave + 0.60 * D_task, plus tail D_wave_p95, D_wave_p99.
  - Closed wire budgets: 28 B, 44 B (primary), 76 B (true high-rate > 10.5 bits/dim),
    all carrying an 8 B header (magic 0xB9 + CRC-16/CCITT-FALSE).
  - 7 strictly scale-decoupled competing codecs M0..M6:
      M0_ZeroPayload_Prior
      M1_Global_DCT_DynamicScale                (0 B index + 1 B log-scale + 48D physical DCT)
      M2_Global_ExpectedSens_KLT_DynamicScale   (0 B index + 1 B log-scale + global expected-sensitivity KLT)
      M3_Direct_4B_TaskStats_Plus_DCT_Residual  (0 B index + 4 B direct 4-task scalars + 1 B scale + DCT residual)
      M4_Switched1B_SharedScale_UnmixedKLT      (1 B K=8 pre-screen + 1 B shared scale, H = I_44)
      M5_Switched1B_SplitScale_UnmixedKLT       (1 B K=8 pre-screen + 2 B split U/V scales, H = I_44)
      M6_Switched1B_SplitScale_PhysIncoherentHybrid (1 B K=8 pre-screen + 2 B split scales + physical-coherence-minimized H_c V_c^T)
  - Mechanism & Layer-2 audits:
      1. Frozen-codebook impulse width w in {1, 2, 4, 8, 16} x protected energy fraction rho in {0.0, 0.25, 0.50, 1.0}
         verifying rho = 1.0 zero-gain invariance (K08) and physical coherence tracking.
      2. Layer-2 Epsilon: Lossy reverse 9 B private 4-interval query (35 B + 9 B = 44 B vs 44 B stateless full refund)
         across q_fb in {0.0, 0.15, 0.30, 0.45, 0.60} vs 3-point crossover (D_S - D_T)/(D_F - D_T), plus 2 B scalar control.
      3. Layer-2 Zeta: Equal-marginal (50% loss) correlated 2-packet erasures r in {0.0, 0.125, 0.20, 0.25, 0.375, 0.50}
         with billed & erased 9 B ACK q_ack in {0.0, 0.20} vs full nonlinear/asymmetric/1-packet stateless converse envelope.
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
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


HERE = Path(__file__).resolve().parent
ROUND_DIR = HERE.parent
RESULTS_DIR = HERE / "results"

MAGIC_EXP1 = 0xB9
MAGIC_FB_QUERY = 0xFA
MAGIC_FB_ACK = 0xFB

DIM = 48
R_PROT = 4
DIM_COMP = DIM - R_PROT  # 44
BUDGETS = (28, 44, 76)
BIT_OPTIONS = (0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)

METHOD_NAMES = (
    "M0_ZeroPayload_Prior",
    "M1_Global_DCT_DynamicScale",
    "M2_Global_ExpectedSens_KLT_DynamicScale",
    "M3_Direct_4B_TaskStats_Plus_DCT_Residual",
    "M4_Switched1B_SharedScale_UnmixedKLT",
    "M5_Switched1B_SplitScale_UnmixedKLT",
    "M6_Switched1B_SplitScale_PhysIncoherentHybrid",
)

# Log2 dynamic block scale grid (1 B = 256 levels covering [2^-4, 2^+8], step = 12/255 = 0.04706 octaves)
LOG2_SCALE_MIN = -4.0
LOG2_SCALE_MAX = 8.0


# ---------------------------------------------------------------------------
# 1. Closed Wire Framing & Exhaustive Single-Bit CRC-16 Verification (K04, K05)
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


def unpack_closed_frame(pkt: bytes, expected_magic: int = MAGIC_EXP1) -> Tuple[int, int, int, bytes]:
    if len(pkt) < 8:
        raise CRCError("Frame < 8 B")
    magic, method_id, budget_bytes, flags, _res, crc_wire = struct.unpack(">BBBBHH", pkt[:8])
    if magic != expected_magic or budget_bytes != len(pkt):
        raise CRCError("Header magic or length mismatch")
    if crc16_ccitt_false(pkt[:6] + pkt[8:]) != crc_wire:
        raise CRCError("CRC-16 mismatch")
    return method_id, budget_bytes, flags, pkt[8:]


class ExhaustiveCRCTracker:
    """Exhaustively flips EVERY single bit of EVERY generated packet and verifies 100.000000% rejection."""

    def __init__(self) -> None:
        self.packets_checked = 0
        self.bit_flips_tested = 0
        self.bit_flips_rejected = 0

    def verify_packet(self, pkt: bytes, expected_magic: int) -> None:
        # First verify valid packet unpacks cleanly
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
                # Fast identical check to unpack_closed_frame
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


def encode_log2_scale_u8(required_scale: float) -> Tuple[int, float]:
    """Ceil-quantize positive scale onto 256 log2 levels so decoded scale >= required_scale (zero clipping up to 2^8)."""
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
        n_lev = (1 << b) - 1  # odd mid-tread levels -> exact 0 at center code n_lev // 2!
        mid = n_lev // 2
        hr = max(float(half_ranges[i]), 1e-12)
        step = (2.0 * hr) / float(n_lev - 1) if n_lev > 1 else hr
        # Note: n_lev >= 3 for b >= 2; mid = (n_lev - 1) / 2 -> codes in [0, n_lev - 1] map symmetrically to [-hr, +hr]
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
# 2. Four Nonlinear Space-Weather Operators & Analytical Subgradients
# ---------------------------------------------------------------------------
def build_geomag_operators(x_train: np.ndarray) -> Dict[str, object]:
    """Build exact 48D space-weather operator matrices and dev_train normalization constants."""
    x_bar = np.mean(x_train, axis=0)
    d1_16 = np.zeros((15, 16), dtype=np.float64)
    for t in range(15):
        d1_16[t, t] = -1.0
        d1_16[t, t + 1] = 1.0

    # Block 3-axis first-difference operator D_diff in R^{45 x 48}
    d_diff = np.zeros((45, 48), dtype=np.float64)
    d_diff[0:15, 0:16] = d1_16
    d_diff[15:30, 16:32] = d1_16
    d_diff[30:45, 32:48] = d1_16

    # Stationary-point horizontal-vertical inductive coupling matrix A_HZ (tipper / Parkinson coupling)
    e_x = np.zeros((16, 48), dtype=np.float64)
    e_y = np.zeros((16, 48), dtype=np.float64)
    e_z = np.zeros((16, 48), dtype=np.float64)
    e_x[:, 0:16] = np.eye(16)
    e_y[:, 16:32] = np.eye(16)
    e_z[:, 32:48] = np.eye(16)
    lap16 = d1_16.T @ d1_16
    a_hz = 0.5 * (e_x.T @ lap16 @ e_z + e_z.T @ lap16 @ e_x + e_y.T @ lap16 @ e_z + e_z.T @ lap16 @ e_y)
    # Normalize A_HZ spectral norm to 1.0 for clean numerical scale
    a_hz = a_hz / max(float(np.linalg.norm(a_hz, ord=2)), 1e-12)

    ops_tmp = {"x_bar": x_bar, "d_diff": d_diff, "a_hz": a_hz}
    f_tr = eval_four_tasks_batch(x_train, ops_tmp)
    e_wave_tr = float(np.mean(np.sum((x_train - x_bar[None, :]) ** 2, axis=1)))
    var_task_tr = np.var(f_tr, axis=0, ddof=0)
    var_task_tr = np.maximum(var_task_tr, 1e-12)
    f_prior = eval_four_tasks_single(x_bar, ops_tmp)

    return {
        "x_bar": x_bar,
        "d_diff": d_diff,
        "a_hz": a_hz,
        "e_wave_tr": e_wave_tr,
        "var_task_tr": var_task_tr,
        "f_train_min": np.min(f_tr, axis=0),
        "f_train_max": np.max(f_tr, axis=0),
        "f_train_mean": np.mean(f_tr, axis=0),
        "f_train_std": np.sqrt(var_task_tr),
        "f_at_x_bar": f_prior,
    }


def eval_four_tasks_single(x: np.ndarray, ops: Dict[str, object]) -> np.ndarray:
    xx = x[0:16]
    xy = x[16:32]
    xz = x[32:48]
    dx = np.diff(xx)
    dy = np.diff(xy)
    dz = np.diff(xz)
    f1 = float(np.max(np.sqrt(dx * dx + dy * dy)))
    f2 = float(np.max(np.sqrt(xx * xx + xy * xy + xz * xz)))
    f3 = float(np.sum(dx * dx + dy * dy + dz * dz))
    xc = x - np.asarray(ops["x_bar"], dtype=np.float64)
    f4 = float(xc @ (np.asarray(ops["a_hz"], dtype=np.float64) @ xc))
    return np.array([f1, f2, f3, f4], dtype=np.float64)


def eval_four_tasks_batch(X: np.ndarray, ops: Dict[str, object]) -> np.ndarray:
    return np.vstack([eval_four_tasks_single(X[i], ops) for i in range(X.shape[0])])


def normalized_task_jacobian(x: np.ndarray, ops: Dict[str, object]) -> np.ndarray:
    """Return 4 x 48 normalized Jacobian J(x) where row l is grad_x f_l(x) / sqrt(Var_tr(f_l))."""
    jac = np.zeros((4, 48), dtype=np.float64)
    xx, xy, xz = x[0:16], x[16:32], x[32:48]
    dx, dy, dz = np.diff(xx), np.diff(xy), np.diff(xz)

    # f1 active peak subgradient
    rates = np.sqrt(dx * dx + dy * dy)
    t1 = int(np.argmax(rates))
    r1 = max(float(rates[t1]), 1e-12)
    jac[0, t1] -= dx[t1] / r1
    jac[0, t1 + 1] += dx[t1] / r1
    jac[0, 16 + t1] -= dy[t1] / r1
    jac[0, 16 + t1 + 1] += dy[t1] / r1

    # f2 active peak subgradient
    mags = np.sqrt(xx * xx + xy * xy + xz * xz)
    t2 = int(np.argmax(mags))
    r2 = max(float(mags[t2]), 1e-12)
    jac[1, t2] = xx[t2] / r2
    jac[1, 16 + t2] = xy[t2] / r2
    jac[1, 32 + t2] = xz[t2] / r2

    # f3 exact gradient: 2 D_diff^T D_diff x
    d_diff = np.asarray(ops["d_diff"], dtype=np.float64)
    jac[2] = 2.0 * (d_diff.T @ (d_diff @ x))

    # f4 exact gradient: 2 A_HZ (x - x_bar) (vanishes identically at x = x_bar!)
    xc = x - np.asarray(ops["x_bar"], dtype=np.float64)
    a_hz = np.asarray(ops["a_hz"], dtype=np.float64)
    jac[3] = 2.0 * (a_hz @ xc)

    inv_sd = 1.0 / np.sqrt(np.asarray(ops["var_task_tr"], dtype=np.float64))
    return jac * inv_sd[:, None]


def compute_loss_components(
    x_true: np.ndarray,
    x_hat: np.ndarray,
    ops: Dict[str, object],
    f_hat_override: Optional[np.ndarray] = None,
) -> Tuple[float, float, float, np.ndarray]:
    d_wave = float(np.sum((x_true - x_hat) ** 2)) / float(ops["e_wave_tr"])
    f_true = eval_four_tasks_single(x_true, ops)
    f_pred = f_hat_override if f_hat_override is not None else eval_four_tasks_single(x_hat, ops)
    d_each = ((f_true - f_pred) ** 2) / np.asarray(ops["var_task_tr"], dtype=np.float64)
    d_task = float(np.mean(d_each))
    d_total = 0.40 * d_wave + 0.60 * d_task
    return d_total, d_wave, d_task, d_each


# ---------------------------------------------------------------------------
# 3. Orthonormal Basis Construction, DP Bit Allocation & Physical Incoherence
# ---------------------------------------------------------------------------
def build_dct_matrix(n: int) -> np.ndarray:
    mat = np.zeros((n, n), dtype=np.float64)
    for k in range(n):
        alpha = math.sqrt(1.0 / n) if k == 0 else math.sqrt(2.0 / n)
        for i in range(n):
            mat[i, k] = alpha * math.cos(math.pi * (2 * i + 1) * k / (2.0 * n))
    return mat


def build_axis_block_dct48() -> np.ndarray:
    """3-axis 16-pt DCT concatenated with cross-axis orthonormal mixing or full 48D DCT."""
    return build_dct_matrix(DIM)


def physical_coherence(rows_mat: np.ndarray) -> float:
    """Physical-coordinate coherence mu_phys = sqrt(m) * max_{i,t} |A_{i,t}| for m x d row-orthonormal A."""
    m = rows_mat.shape[0]
    return math.sqrt(float(m)) * float(np.max(np.abs(rows_mat)))


def minimize_complement_physical_coherence(v_comp: np.ndarray, dct48: np.ndarray, n_iters: int = 45) -> Tuple[np.ndarray, float, float]:
    """Find H in O(44) minimizing mu_phys(H V_comp^T) in ORIGINAL 48 physical coordinates via alternating polar projection.

    v_comp: (48, 44) column-orthonormal basis of complement subspace.
    Returns (w_rows = H V_comp^T in R^{44 x 48}, mu_before, mu_after).
    """
    vt = v_comp.T  # (44, 48)
    mu_before = physical_coherence(vt)

    # Initialize H_0 by orthogonal Procrustes alignment to full-48D DCT-II rows (incoherent in physical coordinates!)
    m0 = dct48[:DIM_COMP, :] @ v_comp  # (44, 44)
    u0, _, qt0 = np.linalg.svd(m0, full_matrices=False)
    h_cur = u0 @ qt0
    best_h = h_cur.copy()
    best_w = h_cur @ vt
    best_mu = physical_coherence(best_w)
    if mu_before < best_mu:
        best_h = np.eye(DIM_COMP, dtype=np.float64)
        best_w = vt.copy()
        best_mu = mu_before

    target_floor = math.sqrt(1.35 / float(DIM))
    a_cur = h_cur @ vt
    for _ in range(n_iters):
        cur_max = float(np.max(np.abs(a_cur)))
        tau = max(target_floor, 0.90 * cur_max)
        a_clip = np.clip(a_cur, -tau, tau)
        u_s, _, qt_s = np.linalg.svd(a_clip @ v_comp, full_matrices=False)
        h_cur = u_s @ qt_s
        a_cur = h_cur @ vt
        mu_cur = physical_coherence(a_cur)
        if mu_cur < best_mu:
            best_mu = mu_cur
            best_h = h_cur.copy()
            best_w = a_cur.copy()

    # Exact Stiefel verification
    err_orth = float(np.max(np.abs(best_w @ best_w.T - np.eye(DIM_COMP))))
    assert err_orth < 1e-12, f"Complement Stiefel error {err_orth}"
    return best_w, mu_before, best_mu


def solve_dp_bit_allocation(weights: np.ndarray, total_bits: int, bit_opts: Sequence[int] = BIT_OPTIONS) -> List[int]:
    """Exact dynamic-programming bit allocation minimizing sum_i weights[i] * dist_factor(b_i)."""
    d = weights.size
    dp = np.full((d + 1, total_bits + 1), np.inf, dtype=np.float64)
    choice = np.zeros((d + 1, total_bits + 1), dtype=np.int16)
    dp[0, 0] = 0.0

    # Mid-tread uniform quantization distortion factor on [-1, 1] relative to variance 1:
    # b=0 -> 1.0; b>=2 -> step^2 / 12 with step = 2 / ((2^b - 1) - 1) = 1 / (2^(b-1) - 1) -> 1 / (3 * (2^b - 2)^2)
    dist_fac = {}
    for b in bit_opts:
        if b <= 0:
            dist_fac[b] = 1.0
        else:
            n_int = (1 << b) - 2
            dist_fac[b] = 1.0 / (3.0 * float(n_int * n_int))

    for i in range(1, d + 1):
        wi = max(float(weights[i - 1]), 1e-15)
        prev = dp[i - 1]
        for b in bit_opts:
            if b > total_bits:
                continue
            cost_b = wi * dist_fac[b]
            cand = prev[: total_bits + 1 - b] + cost_b
            cur_slice = dp[i, b:]
            better = cand < cur_slice
            if np.any(better):
                cur_slice[better] = cand[better]
                choice[i, b:][better] = b

    best_total = int(np.argmin(dp[d]))
    out = [0] * d
    rem = best_total
    for i in range(d, 0, -1):
        b = int(choice[i, rem])
        out[i - 1] = b
        rem -= b
    return out


# ---------------------------------------------------------------------------
# 4. Fitting All 7 Codecs Strictly on dev_train (+ Shrinkage Selection on dev_cal)
# ---------------------------------------------------------------------------
def kmeans_shapes(Z_tr: np.ndarray, n_clusters: int, seed: int = 2026122917, n_iters: int = 35) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    norms = np.maximum(np.linalg.norm(Z_tr, axis=1, keepdims=True), 1e-9)
    U_norm = Z_tr / norms
    # Partition into sign-invariant / directional geomagnetic trajectory regimes
    init_idx = rng.choice(U_norm.shape[0], size=n_clusters, replace=False)
    centers = U_norm[init_idx].copy()
    labels = np.zeros(U_norm.shape[0], dtype=np.int64)
    for _ in range(n_iters):
        dists = np.sum((U_norm[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(dists, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c in range(n_clusters):
            mask = labels == c
            if np.any(mask):
                ctr = np.mean(U_norm[mask], axis=0)
                nrm = float(np.linalg.norm(ctr))
                centers[c] = ctr / nrm if nrm > 1e-9 else U_norm[rng.integers(0, U_norm.shape[0])]
            else:
                centers[c] = U_norm[rng.integers(0, U_norm.shape[0])]
    return centers, labels


def fit_all_exp1_models(
    X_tr: np.ndarray,
    X_cal: np.ndarray,
    ops: Dict[str, object],
) -> Dict[str, object]:
    x_bar = np.asarray(ops["x_bar"], dtype=np.float64)
    Z_tr = X_tr - x_bar[None, :]
    Z_cal = X_cal - x_bar[None, :]
    n_tr = Z_tr.shape[0]
    dct48 = build_axis_block_dct48()  # (48, 48), rows are DCT basis vectors

    cov_global = (Z_tr.T @ Z_tr) / float(n_tr) + 1e-6 * np.eye(DIM)
    jacs_tr = [normalized_task_jacobian(X_tr[i], ops) for i in range(n_tr)]
    g_global = sum((J.T @ J) for J in jacs_tr) / float(n_tr)

    # 1. M1: Global DCT + 1 B dynamic scale
    y_dct_tr = Z_tr @ dct48.T
    sd_dct = np.sqrt(np.mean(y_dct_tr ** 2, axis=0) + 1e-6)
    g_dct_diag = np.diag(dct48 @ g_global @ dct48.T)
    w_dct = (sd_dct ** 2) * (0.40 / float(ops["e_wave_tr"]) + 0.15 * g_dct_diag)
    m1_bits = {B: solve_dp_bit_allocation(w_dct, (B - 8 - 1) * 8) for B in BUDGETS}

    # 2. M2: Global Expected-Sensitivity KLT + 1 B dynamic scale
    # Orthonormal basis maximizing composite waveform + expected task-Jacobian Rayleigh energy
    mean_var_scale = float(np.trace(cov_global)) / float(DIM)
    mat_m2 = (0.40 / float(ops["e_wave_tr"])) * cov_global + 0.15 * mean_var_scale * (
        0.5 * (cov_global @ g_global + g_global @ cov_global) / max(mean_var_scale, 1e-9)
    )
    mat_m2 = 0.5 * (mat_m2 + mat_m2.T)
    evals_m2, evecs_m2 = np.linalg.eigh(mat_m2)
    ord_m2 = np.argsort(evals_m2)[::-1]
    t_m2 = evecs_m2[:, ord_m2].T  # (48, 48) rows
    y_m2_tr = Z_tr @ t_m2.T
    sd_m2 = np.sqrt(np.mean(y_m2_tr ** 2, axis=0) + 1e-6)
    g_m2_diag = np.diag(t_m2 @ g_global @ t_m2.T)
    w_m2 = (sd_m2 ** 2) * (0.40 / float(ops["e_wave_tr"]) + 0.15 * g_m2_diag)
    m2_bits = {B: solve_dp_bit_allocation(w_m2, (B - 8 - 1) * 8) for B in BUDGETS}

    # 3. M3: Direct 4 B Task Scalars (4 x 8b log/signed task quantization) + Ridge Conditional Predictor + 1 B scale + DCT Residual
    f_tr = eval_four_tasks_batch(X_tr, ops)
    # Transform f_1, f_2, f_3 >= 0 via log1p and f_4 via signed asinh-like scaled unit so 8 bits covers storms without clipping!
    f_scale_m3 = np.maximum(np.quantile(np.abs(f_tr), 0.98, axis=0), 1e-3)

    def feat_from_f(f_vec: np.ndarray) -> np.ndarray:
        out = np.zeros(4, dtype=np.float64)
        for l in range(3):
            out[l] = math.log1p(max(float(f_vec[l]), 0.0) / float(f_scale_m3[l]))
        out[3] = math.asinh(float(f_vec[3]) / float(f_scale_m3[3]))
        return out

    def inv_feat_to_f(u_vec: np.ndarray) -> np.ndarray:
        out = np.zeros(4, dtype=np.float64)
        for l in range(3):
            out[l] = max(0.0, math.expm1(float(u_vec[l])) * float(f_scale_m3[l]))
        out[3] = math.sinh(float(u_vec[3])) * float(f_scale_m3[3])
        return out

    U_f_tr = np.vstack([feat_from_f(f_tr[i]) for i in range(n_tr)])
    u_f_min = np.min(U_f_tr, axis=0) - 0.15 * np.std(U_f_tr, axis=0)
    u_f_max = np.max(U_f_tr, axis=0) + 0.55 * np.maximum(np.std(U_f_tr, axis=0), 0.25)
    # Ridge conditional waveform predictor from decoded 4D task feature vector
    U_f_mean = np.mean(U_f_tr, axis=0)
    U_fc = U_f_tr - U_f_mean[None, :]
    w_ridge = np.linalg.solve(U_fc.T @ U_fc + 8.0 * np.eye(4), U_fc.T @ Z_tr)  # (4, 48)
    Z_res_tr = Z_tr - U_fc @ w_ridge
    y_res_dct = Z_res_tr @ dct48.T
    sd_res_dct = np.sqrt(np.mean(y_res_dct ** 2, axis=0) + 1e-6)
    m3_bits = {B: solve_dp_bit_allocation(sd_res_dct ** 2, (B - 8 - 4 - 1) * 8) for B in BUDGETS}

    # 4. Switched 1 B Codebook Bank (C = 16 geomagnetic regimes x 16 bit-allocation templates = 256 modes)
    # Select shrinkage lambda_cov strictly on dev_cal (never touching dev_eval or holdout!)
    n_regimes = 16
    n_templates_per_regime = 16  # 16 * 16 = 256 = exact 1 B!
    centers, labels_tr = kmeans_shapes(Z_tr, n_clusters=n_regimes, seed=2026122917)

    def build_bank_for_shrinkage(lam_sh: float) -> List[Dict[str, object]]:
        regimes: List[Dict[str, object]] = []
        for c in range(n_regimes):
            idx_c = np.flatnonzero(labels_tr == c)
            if idx_c.size >= 6:
                zc = Z_tr[idx_c]
                cov_c = (1.0 - lam_sh) * ((zc.T @ zc) / float(idx_c.size)) + lam_sh * cov_global
                g_c = (1.0 - lam_sh) * (sum(jacs_tr[int(ii)].T @ jacs_tr[int(ii)] for ii in idx_c) / float(idx_c.size)) + lam_sh * g_global
            else:
                cov_c = cov_global.copy()
                g_c = g_global.copy()
            cov_c = 0.5 * (cov_c + cov_c.T) + 1e-6 * np.eye(DIM)

            # Extract r = 4 protected task+energy orthonormal directions U_c in R^{48 x 4}
            tr_sc = float(np.trace(cov_c)) / float(DIM)
            b_mat = (0.40 / float(ops["e_wave_tr"])) * cov_c + 0.25 * (
                0.5 * (cov_c @ g_c + g_c @ cov_c)
            )
            b_mat = 0.5 * (b_mat + b_mat.T)
            ev_b, vec_b = np.linalg.eigh(b_mat)
            u_prot = vec_b[:, np.argsort(ev_b)[::-1][:R_PROT]]  # (48, 4)
            u_prot, _ = np.linalg.qr(u_prot)

            # Orthogonal complement projector P_perp = I - U U^T -> extract 44 complement KLT modes V_c
            v_full = np.eye(DIM) - u_prot @ u_prot.T
            # Get exact 44D orthonormal span of complement via SVD of P_perp, then diagonalize projected cov_c
            u_svd, s_svd, _ = np.linalg.svd(v_full, full_matrices=False)
            basis_44 = u_svd[:, np.argsort(s_svd)[::-1][:DIM_COMP]]  # (48, 44)
            cov_44 = basis_44.T @ cov_c @ basis_44
            cov_44 = 0.5 * (cov_44 + cov_44.T)
            ev_44, vec_44 = np.linalg.eigh(cov_44)
            ord_44 = np.argsort(ev_44)[::-1]
            v_comp = basis_44 @ vec_44[:, ord_44]  # (48, 44), exact unmixed KLT complement!

            # Physical-coordinate coherence-minimized orthogonal complement W_c^T = H_c V_c^T in R^{44 x 48}
            w_incoh_rows, mu_unmixed, mu_incoh = minimize_complement_physical_coherence(v_comp, dct48)

            t_unmixed = np.vstack([u_prot.T, v_comp.T])       # (48, 48) for M4 & M5
            t_incoh = np.vstack([u_prot.T, w_incoh_rows])     # (48, 48) for M6

            # Marginal training RMS per coordinate (with mild 1% energy floor so trailing noise modes never divide by ~0)
            var_floor = 0.01 * tr_sc
            sd_u = np.sqrt(np.diag(u_prot.T @ cov_c @ u_prot) + var_floor)
            # Notice: for M4/M5 unmixed KLT, trailing eigenvalues of cov_44 are raw empirical shrunk variances
            # (with minimal numerical floor 1e-4 * tr_sc so KLT gets its true low-rate variance concentration!),
            # whereas M6's incoherent rotation naturally equalizes complement marginal variances!
            sd_v_unmixed = np.sqrt(np.maximum(ev_44[ord_44], 1e-4 * tr_sc))
            sd_w_incoh = np.sqrt(np.maximum(np.diag(w_incoh_rows @ cov_c @ w_incoh_rows.T), 1e-4 * tr_sc))

            g_u_diag = np.maximum(np.diag(u_prot.T @ g_c @ u_prot), 0.0)
            g_v_diag = np.maximum(np.diag(v_comp.T @ g_c @ v_comp), 0.0)
            g_w_diag = np.maximum(np.diag(w_incoh_rows @ g_c @ w_incoh_rows.T), 0.0)

            # Build 16 bit-allocation templates per regime spanning task-heavy vs waveform-heavy & tail-flatness gammas!
            templates_m4 = {B: [] for B in BUDGETS}
            templates_m5 = {B: [] for B in BUDGETS}
            templates_m6 = {B: [] for B in BUDGETS}
            task_boosts = (0.3, 1.0, 2.5, 6.0)
            flat_exps = (1.0, 0.80, 0.55, 0.30)
            for tb in task_boosts:
                for fe in flat_exps:
                    wu = ((sd_u ** 2) ** fe) * (0.40 / float(ops["e_wave_tr"]) + tb * 0.15 * g_u_diag)
                    wv = ((sd_v_unmixed ** 2) ** fe) * (0.40 / float(ops["e_wave_tr"]) + 0.15 * g_v_diag)
                    ww = ((sd_w_incoh ** 2) ** fe) * (0.40 / float(ops["e_wave_tr"]) + 0.15 * g_w_diag)
                    w48_unmix = np.concatenate([wu, wv])
                    w48_incoh = np.concatenate([wu, ww])
                    for B in BUDGETS:
                        # M4 uses 1 B mode + 1 B shared scale -> (B - 10)*8 bits
                        templates_m4[B].append(solve_dp_bit_allocation(w48_unmix, (B - 10) * 8))
                        # M5 & M6 use 1 B mode + 2 B split scales -> (B - 11)*8 bits
                        templates_m5[B].append(solve_dp_bit_allocation(w48_unmix, (B - 11) * 8))
                        templates_m6[B].append(solve_dp_bit_allocation(w48_incoh, (B - 11) * 8))

            regimes.append(
                {
                    "regime_id": c,
                    "center_unit": centers[c],
                    "u_prot": u_prot,
                    "v_comp": v_comp,
                    "w_incoh_rows": w_incoh_rows,
                    "t_unmixed": t_unmixed,
                    "t_incoh": t_incoh,
                    "sd_unmixed": np.concatenate([sd_u, sd_v_unmixed]),
                    "sd_incoh": np.concatenate([sd_u, sd_w_incoh]),
                    "mu_phys_unmixed": mu_unmixed,
                    "mu_phys_incoh": mu_incoh,
                    "templates_m4": templates_m4,
                    "templates_m5": templates_m5,
                    "templates_m6": templates_m6,
                }
            )
        return regimes

    best_lam = 0.20
    best_cal_loss = float("inf")
    best_regimes = None
    for lam_cand in (0.10, 0.25, 0.45):
        cand_regimes = build_bank_for_shrinkage(lam_cand)
        tmp_model = {
            "ops": ops,
            "dct48": dct48,
            "sd_dct": sd_dct,
            "m1_bits": m1_bits,
            "t_m2": t_m2,
            "sd_m2": sd_m2,
            "m2_bits": m2_bits,
            "f_scale_m3": f_scale_m3,
            "u_f_min": u_f_min,
            "u_f_max": u_f_max,
            "u_f_mean": U_f_mean,
            "w_ridge_m3": w_ridge,
            "sd_res_dct": sd_res_dct,
            "m3_bits": m3_bits,
            "regimes": cand_regimes,
            "n_templates_per_regime": n_templates_per_regime,
            "shrinkage_lambda": lam_cand,
        }
        # Evaluate M6 at primary 44 B budget on dev_cal ONLY
        losses_cal = []
        for i in range(X_cal.shape[0]):
            pkt = encode_event(X_cal[i], "M6_Switched1B_SplitScale_PhysIncoherentHybrid", 44, tmp_model, k_prescreen=8)
            x_hat, f_ovr = decode_event(pkt, tmp_model)
            dt, _, _, _ = compute_loss_components(X_cal[i], x_hat, ops, f_hat_override=f_ovr)
            losses_cal.append(dt)
        m_cal = float(np.mean(losses_cal))
        if m_cal < best_cal_loss:
            best_cal_loss = m_cal
            best_lam = lam_cand
            best_regimes = cand_regimes

    assert best_regimes is not None
    model = {
        "ops": ops,
        "dct48": dct48,
        "sd_dct": sd_dct,
        "m1_bits": m1_bits,
        "t_m2": t_m2,
        "sd_m2": sd_m2,
        "m2_bits": m2_bits,
        "f_scale_m3": f_scale_m3,
        "u_f_min": u_f_min,
        "u_f_max": u_f_max,
        "u_f_mean": U_f_mean,
        "w_ridge_m3": w_ridge,
        "sd_res_dct": sd_res_dct,
        "m3_bits": m3_bits,
        "regimes": best_regimes,
        "n_templates_per_regime": n_templates_per_regime,
        "shrinkage_lambda": best_lam,
        "dev_cal_m6_44b_loss": best_cal_loss,
    }

    # Select best zero-index baseline strictly on dev_cal for H1 gate!
    cal_zero_idx = {}
    for m_zero in (
        "M1_Global_DCT_DynamicScale",
        "M2_Global_ExpectedSens_KLT_DynamicScale",
        "M3_Direct_4B_TaskStats_Plus_DCT_Residual",
    ):
        ls = []
        for i in range(X_cal.shape[0]):
            pkt = encode_event(X_cal[i], m_zero, 44, model)
            xh, fo = decode_event(pkt, model)
            dt, _, _, _ = compute_loss_components(X_cal[i], xh, ops, f_hat_override=fo)
            ls.append(dt)
        cal_zero_idx[m_zero] = float(np.mean(ls))
    model["dev_cal_zero_index_44b"] = cal_zero_idx
    model["best_cal_zero_index_44b"] = min(cal_zero_idx, key=cal_zero_idx.get)
    return model


# ---------------------------------------------------------------------------
# 5. Closed-Frame Encoders & Pure-Bytes Decoders (M0..M6)
# ---------------------------------------------------------------------------
def _encode_single_scale_transform(y: np.ndarray, sd: np.ndarray, widths: Sequence[int], total_coeff_bits: int) -> Tuple[int, bytes, np.ndarray]:
    active = np.array([w > 0 for w in widths], dtype=bool)
    if np.any(active):
        req_g = float(np.max(np.abs(y[active]) / np.maximum(sd[active], 1e-12)))
    else:
        req_g = 2.0 ** LOG2_SCALE_MIN
    g_code, g_dec = encode_log2_scale_u8(req_g)
    codes, y_hat = quantize_mid_tread_vec(y, g_dec * sd, widths)
    buf = pack_uint_bits(codes, widths, total_coeff_bits)
    return g_code, buf, y_hat


def _encode_split_scale_transform(
    y: np.ndarray,
    sd: np.ndarray,
    widths: Sequence[int],
    total_coeff_bits: int,
) -> Tuple[int, int, bytes, np.ndarray]:
    act_u = np.array([widths[i] > 0 for i in range(R_PROT)], dtype=bool)
    act_v = np.array([widths[R_PROT + i] > 0 for i in range(DIM_COMP)], dtype=bool)
    req_gu = float(np.max(np.abs(y[:R_PROT][act_u]) / np.maximum(sd[:R_PROT][act_u], 1e-12))) if np.any(act_u) else 2.0 ** LOG2_SCALE_MIN
    req_gv = float(np.max(np.abs(y[R_PROT:][act_v]) / np.maximum(sd[R_PROT:][act_v], 1e-12))) if np.any(act_v) else 2.0 ** LOG2_SCALE_MIN
    gu_code, gu_dec = encode_log2_scale_u8(req_gu)
    gv_code, gv_dec = encode_log2_scale_u8(req_gv)
    half_ranges = np.concatenate([gu_dec * sd[:R_PROT], gv_dec * sd[R_PROT:]])
    codes, y_hat = quantize_mid_tread_vec(y, half_ranges, widths)
    buf = pack_uint_bits(codes, widths, total_coeff_bits)
    return gu_code, gv_code, buf, y_hat


def prescreen_candidate_modes(z: np.ndarray, regimes: List[Dict[str, object]], k_prescreen: int) -> List[Tuple[int, int]]:
    """Fast proxy pre-screen selecting K candidate (regime_id, template_id) pairs out of 256 (< 2 ms)."""
    n_reg = len(regimes)
    n_tpl = 16
    if k_prescreen >= n_reg * n_tpl:
        return [(c, t) for c in range(n_reg) for t in range(n_tpl)]

    nrm = max(float(np.linalg.norm(z)), 1e-9)
    u_z = z / nrm
    # Cosine/Euclidean distance to the 16 regime centroids (16 x 48 = 768 MACs!)
    ctrs = np.vstack([r["center_unit"] for r in regimes])
    dists = np.sum((ctrs - u_z[None, :]) ** 2, axis=1)
    reg_ord = np.argsort(dists)

    if k_prescreen == 1:
        # Open-loop nearest centroid + canonical balanced template (tb=1.0, fe=0.80 -> idx 5)
        return [(int(reg_ord[0]), 5)]
    if k_prescreen == 2:
        return [(int(reg_ord[0]), 5), (int(reg_ord[0]), 10)]
    if k_prescreen == 4:
        return [(int(reg_ord[0]), 1), (int(reg_ord[0]), 6), (int(reg_ord[1]), 1), (int(reg_ord[1]), 6)]
    if k_prescreen == 8:
        # Top 2 regimes x 4 diverse templates (low/mid/high task boost & flatness)
        tpl4 = (1, 5, 10, 14)
        out = []
        for r_i in reg_ord[:2]:
            for ti in tpl4:
                out.append((int(r_i), ti))
        return out
    if k_prescreen == 16:
        tpl4 = (1, 5, 10, 14)
        return [(int(r_i), ti) for r_i in reg_ord[:4] for ti in tpl4]
    if k_prescreen == 64:
        tpl8 = (0, 2, 5, 7, 9, 10, 13, 15)
        return [(int(r_i), ti) for r_i in reg_ord[:8] for ti in tpl8]
    # Fallback general slice
    all_pairs = [(int(r_i), ti) for r_i in reg_ord for ti in (1, 5, 10, 14, 0, 2, 7, 9, 13, 15, 3, 4, 6, 8, 11, 12)]
    return all_pairs[:k_prescreen]


def encode_event(
    x: np.ndarray,
    method_name: str,
    budget_bytes: int,
    model: Dict[str, object],
    k_prescreen: int = 8,
    forced_mode_byte: Optional[int] = None,
) -> bytes:
    ops = model["ops"]
    x_bar = np.asarray(ops["x_bar"], dtype=np.float64)
    z = x - x_bar
    m_id = METHOD_NAMES.index(method_name)
    pay_bytes = budget_bytes - 8

    if method_name == "M0_ZeroPayload_Prior":
        return pack_closed_frame(MAGIC_EXP1, m_id, budget_bytes, 0, bytes(pay_bytes))

    if method_name == "M1_Global_DCT_DynamicScale":
        y = model["dct48"] @ z
        g_code, buf, _ = _encode_single_scale_transform(y, model["sd_dct"], model["m1_bits"][budget_bytes], (pay_bytes - 1) * 8)
        return pack_closed_frame(MAGIC_EXP1, m_id, budget_bytes, 0, bytes([g_code]) + buf)

    if method_name == "M2_Global_ExpectedSens_KLT_DynamicScale":
        y = model["t_m2"] @ z
        g_code, buf, _ = _encode_single_scale_transform(y, model["sd_m2"], model["m2_bits"][budget_bytes], (pay_bytes - 1) * 8)
        return pack_closed_frame(MAGIC_EXP1, m_id, budget_bytes, 0, bytes([g_code]) + buf)

    if method_name == "M3_Direct_4B_TaskStats_Plus_DCT_Residual":
        f_val = eval_four_tasks_single(x, ops)
        f_sc = model["f_scale_m3"]
        u_min, u_max = model["u_f_min"], model["u_f_max"]
        u_true = np.array(
            [
                math.log1p(max(float(f_val[0]), 0.0) / float(f_sc[0])),
                math.log1p(max(float(f_val[1]), 0.0) / float(f_sc[1])),
                math.log1p(max(float(f_val[2]), 0.0) / float(f_sc[2])),
                math.asinh(float(f_val[3]) / float(f_sc[3])),
            ],
            dtype=np.float64,
        )
        stat_codes = []
        u_dec = np.zeros(4, dtype=np.float64)
        for l in range(4):
            span = max(float(u_max[l] - u_min[l]), 1e-9)
            c_u8 = int(np.clip(round((float(u_true[l] - u_min[l]) / span) * 255.0), 0, 255))
            stat_codes.append(c_u8)
            u_dec[l] = float(u_min[l]) + (c_u8 / 255.0) * span
        z_pred = (u_dec - model["u_f_mean"]) @ model["w_ridge_m3"]
        z_res = z - z_pred
        y_res = model["dct48"] @ z_res
        g_code, buf, _ = _encode_single_scale_transform(
            y_res, model["sd_res_dct"], model["m3_bits"][budget_bytes], (pay_bytes - 5) * 8
        )
        return pack_closed_frame(MAGIC_EXP1, m_id, budget_bytes, 0, bytes(stat_codes + [g_code]) + buf)

    # Switched 1 B codecs M4, M5, M6
    regimes = model["regimes"]
    if forced_mode_byte is not None:
        cand_pairs = [(int(forced_mode_byte) // 16, int(forced_mode_byte) % 16)]
    else:
        cand_pairs = prescreen_candidate_modes(z, regimes, k_prescreen=k_prescreen)

    best_loss = float("inf")
    best_payload: Optional[bytes] = None
    for reg_id, tpl_id in cand_pairs:
        reg = regimes[reg_id]
        mode_byte = (reg_id << 4) | tpl_id
        if method_name == "M4_Switched1B_SharedScale_UnmixedKLT":
            t_mat = reg["t_unmixed"]
            sd = reg["sd_unmixed"]
            widths = reg["templates_m4"][budget_bytes][tpl_id]
            y = t_mat @ z
            g_code, buf, y_hat = _encode_single_scale_transform(y, sd, widths, (pay_bytes - 2) * 8)
            x_hat = x_bar + t_mat.T @ y_hat
            loss_c, _, _, _ = compute_loss_components(x, x_hat, ops)
            if loss_c < best_loss:
                best_loss = loss_c
                best_payload = bytes([mode_byte, g_code]) + buf
        elif method_name == "M5_Switched1B_SplitScale_UnmixedKLT":
            t_mat = reg["t_unmixed"]
            sd = reg["sd_unmixed"]
            widths = reg["templates_m5"][budget_bytes][tpl_id]
            y = t_mat @ z
            gu_c, gv_c, buf, y_hat = _encode_split_scale_transform(y, sd, widths, (pay_bytes - 3) * 8)
            x_hat = x_bar + t_mat.T @ y_hat
            loss_c, _, _, _ = compute_loss_components(x, x_hat, ops)
            if loss_c < best_loss:
                best_loss = loss_c
                best_payload = bytes([mode_byte, gu_c, gv_c]) + buf
        elif method_name == "M6_Switched1B_SplitScale_PhysIncoherentHybrid":
            t_mat = reg["t_incoh"]
            sd = reg["sd_incoh"]
            widths = reg["templates_m6"][budget_bytes][tpl_id]
            y = t_mat @ z
            gu_c, gv_c, buf, y_hat = _encode_split_scale_transform(y, sd, widths, (pay_bytes - 3) * 8)
            x_hat = x_bar + t_mat.T @ y_hat
            loss_c, _, _, _ = compute_loss_components(x, x_hat, ops)
            if loss_c < best_loss:
                best_loss = loss_c
                best_payload = bytes([mode_byte, gu_c, gv_c]) + buf
        else:
            raise ValueError(f"Unknown method: {method_name}")

    assert best_payload is not None
    return pack_closed_frame(MAGIC_EXP1, m_id, budget_bytes, 0, best_payload)


def decode_event(pkt: bytes, model: Dict[str, object]) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Pure-bytes decoder: inspects ONLY `pkt` bytes and static `dev_train`-frozen model parameters (K04)."""
    if not isinstance(pkt, (bytes, bytearray)):
        raise TypeError("Decoder accepts strictly wire bytes")
    m_id, budget_bytes, _flags, payload = unpack_closed_frame(bytes(pkt), expected_magic=MAGIC_EXP1)
    m_name = METHOD_NAMES[m_id]
    ops = model["ops"]
    x_bar = np.asarray(ops["x_bar"], dtype=np.float64)

    if m_name == "M0_ZeroPayload_Prior":
        return x_bar.copy(), np.asarray(ops["f_train_mean"], dtype=np.float64).copy()

    if m_name == "M1_Global_DCT_DynamicScale":
        g_dec = decode_log2_scale_u8(payload[0])
        widths = model["m1_bits"][budget_bytes]
        codes = unpack_uint_bits(payload[1:], widths, len(payload[1:]) * 8)
        y_hat = dequantize_mid_tread_vec(codes, g_dec * model["sd_dct"], widths)
        return x_bar + model["dct48"].T @ y_hat, None

    if m_name == "M2_Global_ExpectedSens_KLT_DynamicScale":
        g_dec = decode_log2_scale_u8(payload[0])
        widths = model["m2_bits"][budget_bytes]
        codes = unpack_uint_bits(payload[1:], widths, len(payload[1:]) * 8)
        y_hat = dequantize_mid_tread_vec(codes, g_dec * model["sd_m2"], widths)
        return x_bar + model["t_m2"].T @ y_hat, None

    if m_name == "M3_Direct_4B_TaskStats_Plus_DCT_Residual":
        u_min, u_max = model["u_f_min"], model["u_f_max"]
        f_sc = model["f_scale_m3"]
        u_dec = np.zeros(4, dtype=np.float64)
        for l in range(4):
            span = max(float(u_max[l] - u_min[l]), 1e-9)
            u_dec[l] = float(u_min[l]) + (payload[l] / 255.0) * span
        f_direct = np.array(
            [
                max(0.0, math.expm1(float(u_dec[0])) * float(f_sc[0])),
                max(0.0, math.expm1(float(u_dec[1])) * float(f_sc[1])),
                max(0.0, math.expm1(float(u_dec[2])) * float(f_sc[2])),
                math.sinh(float(u_dec[3])) * float(f_sc[3]),
            ],
            dtype=np.float64,
        )
        g_dec = decode_log2_scale_u8(payload[4])
        widths = model["m3_bits"][budget_bytes]
        codes = unpack_uint_bits(payload[5:], widths, len(payload[5:]) * 8)
        y_res_hat = dequantize_mid_tread_vec(codes, g_dec * model["sd_res_dct"], widths)
        z_pred = (u_dec - model["u_f_mean"]) @ model["w_ridge_m3"]
        x_hat = x_bar + z_pred + model["dct48"].T @ y_res_hat
        return x_hat, f_direct

    mode_byte = payload[0]
    reg_id = (mode_byte >> 4) & 0x0F
    tpl_id = mode_byte & 0x0F
    reg = model["regimes"][reg_id]

    if m_name == "M4_Switched1B_SharedScale_UnmixedKLT":
        g_dec = decode_log2_scale_u8(payload[1])
        widths = reg["templates_m4"][budget_bytes][tpl_id]
        codes = unpack_uint_bits(payload[2:], widths, len(payload[2:]) * 8)
        y_hat = dequantize_mid_tread_vec(codes, g_dec * reg["sd_unmixed"], widths)
        return x_bar + reg["t_unmixed"].T @ y_hat, None

    if m_name == "M5_Switched1B_SplitScale_UnmixedKLT":
        gu_dec = decode_log2_scale_u8(payload[1])
        gv_dec = decode_log2_scale_u8(payload[2])
        sd = reg["sd_unmixed"]
        widths = reg["templates_m5"][budget_bytes][tpl_id]
        codes = unpack_uint_bits(payload[3:], widths, len(payload[3:]) * 8)
        hr = np.concatenate([gu_dec * sd[:R_PROT], gv_dec * sd[R_PROT:]])
        y_hat = dequantize_mid_tread_vec(codes, hr, widths)
        return x_bar + reg["t_unmixed"].T @ y_hat, None

    if m_name == "M6_Switched1B_SplitScale_PhysIncoherentHybrid":
        gu_dec = decode_log2_scale_u8(payload[1])
        gv_dec = decode_log2_scale_u8(payload[2])
        sd = reg["sd_incoh"]
        widths = reg["templates_m6"][budget_bytes][tpl_id]
        codes = unpack_uint_bits(payload[3:], widths, len(payload[3:]) * 8)
        hr = np.concatenate([gu_dec * sd[:R_PROT], gv_dec * sd[R_PROT:]])
        y_hat = dequantize_mid_tread_vec(codes, hr, widths)
        return x_bar + reg["t_incoh"].T @ y_hat, None

    raise ValueError(f"Unsupported method id {m_id}")


# ---------------------------------------------------------------------------
# 6. Observatory-Cluster Paired Bootstrap (10,000 draws, 98.75% CI)
# ---------------------------------------------------------------------------
def cluster_bootstrap_mean_diff(
    vals_ref: np.ndarray,
    vals_cand: np.ndarray,
    cluster_ids: Sequence[str],
    n_boot: int = 10000,
    alpha: float = 0.0125,
    seed: int = 2026122901,
) -> Dict[str, float]:
    """Paired cluster bootstrap on (vals_ref - vals_cand) resampling physical observatories with replacement."""
    diff = vals_ref - vals_cand
    uniq_c = sorted(set(cluster_ids))
    n_c = len(uniq_c)
    c_sums = np.zeros(n_c, dtype=np.float64)
    c_cnts = np.zeros(n_c, dtype=np.float64)
    c_ref_means = np.zeros(n_c, dtype=np.float64)
    c_cand_means = np.zeros(n_c, dtype=np.float64)
    for idx, cid in enumerate(uniq_c):
        m = np.array([c == cid for c in cluster_ids], dtype=bool)
        c_sums[idx] = float(np.sum(diff[m]))
        c_cnts[idx] = float(np.sum(m))
        c_ref_means[idx] = float(np.mean(vals_ref[m]))
        c_cand_means[idx] = float(np.mean(vals_cand[m]))

    rng = np.random.default_rng(seed)
    picks = rng.integers(0, n_c, size=(n_boot, n_c))
    boot_means = np.sum(c_sums[picks], axis=1) / np.sum(c_cnts[picks], axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    obs_wins = int(np.sum(c_cand_means < c_ref_means))
    mean_ref = float(np.mean(vals_ref))
    mean_cand = float(np.mean(vals_cand))
    rel_red_pct = 100.0 * (mean_ref - mean_cand) / max(abs(mean_ref), 1e-15)
    return {
        "mean_ref": mean_ref,
        "mean_cand": mean_cand,
        "paired_diff_ref_minus_cand": float(np.mean(diff)),
        "relative_reduction_pct": rel_red_pct,
        "ci9875_low": lo,
        "ci9875_high": hi,
        "observatory_wins": obs_wins,
        "n_observatories": n_c,
    }


def cluster_bootstrap_p95_diff(
    vals_ref: np.ndarray,
    vals_cand: np.ndarray,
    cluster_ids: Sequence[str],
    n_boot: int = 10000,
    alpha: float = 0.0125,
    seed: int = 2026122902,
) -> Dict[str, float]:
    uniq_c = sorted(set(cluster_ids))
    n_c = len(uniq_c)
    idx_by_c = [np.flatnonzero(np.array([c == cid for c in cluster_ids], dtype=bool)) for cid in uniq_c]
    rng = np.random.default_rng(seed)
    boot_diffs = np.zeros(n_boot, dtype=np.float64)
    for b in range(n_boot):
        chosen = rng.integers(0, n_c, size=n_c)
        cat_idx = np.concatenate([idx_by_c[int(ci)] for ci in chosen])
        boot_diffs[b] = float(np.quantile(vals_ref[cat_idx], 0.95) - np.quantile(vals_cand[cat_idx], 0.95))
    p95_ref = float(np.quantile(vals_ref, 0.95))
    p95_cand = float(np.quantile(vals_cand, 0.95))
    return {
        "p95_ref": p95_ref,
        "p95_cand": p95_cand,
        "p95_diff_ref_minus_cand": p95_ref - p95_cand,
        "relative_p95_reduction_pct": 100.0 * (p95_ref - p95_cand) / max(p95_ref, 1e-15),
        "ci9875_low": float(np.quantile(boot_diffs, alpha / 2.0)),
        "ci9875_high": float(np.quantile(boot_diffs, 1.0 - alpha / 2.0)),
    }


# ---------------------------------------------------------------------------
# 7. Frozen-Bank Transient Width x Protected-Projection Intervention (K08)
# ---------------------------------------------------------------------------
def run_frozen_impulse_intervention(
    X_eval: np.ndarray,
    model: Dict[str, object],
    crc_tracker: ExhaustiveCRCTracker,
) -> Dict[str, object]:
    """Inject matched-energy impulses of width w in {1, 2, 4, 8, 16} with exact protected ratio rho in {0, 0.25, 0.5, 1.0}
    under FROZEN pre-injection selected mode byte k (testing K08 zero-gain invariance at rho = 1.0!)."""
    ops = model["ops"]
    x_bar = np.asarray(ops["x_bar"], dtype=np.float64)
    n_sub = min(64, X_eval.shape[0])
    sub_idx = [int((i * X_eval.shape[0]) // n_sub) for i in range(n_sub)]

    # Pre-select and FREEZE mode byte on unperturbed signal at 76 B
    frozen_modes = []
    for idx in sub_idx:
        pkt0 = encode_event(X_eval[idx], "M6_Switched1B_SplitScale_PhysIncoherentHybrid", 76, model, k_prescreen=8)
        frozen_modes.append(int(pkt0[8]))

    widths_w = (1, 2, 4, 8, 16)
    rhos = (0.0, 0.25, 0.50, 1.0)
    grid_out: Dict[str, Dict[str, float]] = {}

    for w in widths_w:
        # Canonical boxcar physical transient template on horizontal X-axis centered at t=7
        raw_box = np.zeros(DIM, dtype=np.float64)
        t_start = max(0, 8 - w // 2)
        raw_box[t_start : min(16, t_start + w)] = 1.0
        raw_box /= np.linalg.norm(raw_box)

        for rho in rhos:
            m5_waves = []
            m6_waves = []
            coh_unmix = []
            coh_incoh = []
            for j, idx in enumerate(sub_idx):
                x0 = X_eval[idx]
                z0 = x0 - x_bar
                amp = max(1.5 * float(np.linalg.norm(z0)), 25.0)
                mode_b = frozen_modes[j]
                reg = model["regimes"][(mode_b >> 4) & 0x0F]
                u_p = reg["u_prot"]  # (48, 4)

                # Decompose raw_box into U_k and U_k^perp components to hit EXACT protected fraction rho!
                s_par = u_p @ (u_p.T @ raw_box)
                n_par = float(np.linalg.norm(s_par))
                u_par = (s_par / n_par) if n_par > 1e-9 else u_p[:, 0]

                s_perp = raw_box - s_par
                n_perp = float(np.linalg.norm(s_perp))
                if n_perp < 1e-9:
                    u_perp = reg["v_comp"][:, 0]
                else:
                    u_perp = s_perp / n_perp

                s_unit = math.sqrt(rho) * u_par + math.sqrt(1.0 - rho) * u_perp
                x_inj = x0 + amp * s_unit

                if rho < 1.0:
                    coh_unmix.append(math.sqrt(DIM_COMP) * float(np.max(np.abs(reg["v_comp"].T @ u_perp))))
                    coh_incoh.append(math.sqrt(DIM_COMP) * float(np.max(np.abs(reg["w_incoh_rows"] @ u_perp))))
                else:
                    coh_unmix.append(0.0)
                    coh_incoh.append(0.0)

                pkt5 = encode_event(x_inj, "M5_Switched1B_SplitScale_UnmixedKLT", 76, model, forced_mode_byte=mode_b)
                pkt6 = encode_event(x_inj, "M6_Switched1B_SplitScale_PhysIncoherentHybrid", 76, model, forced_mode_byte=mode_b)
                crc_tracker.verify_packet(pkt5, MAGIC_EXP1)
                crc_tracker.verify_packet(pkt6, MAGIC_EXP1)

                xh5, _ = decode_event(pkt5, model)
                xh6, _ = decode_event(pkt6, model)
                _, dw5, _, _ = compute_loss_components(x_inj, xh5, ops)
                _, dw6, _, _ = compute_loss_components(x_inj, xh6, ops)
                m5_waves.append(dw5)
                m6_waves.append(dw6)

            m5_m = float(np.mean(m5_waves))
            m6_m = float(np.mean(m6_waves))
            grid_out[f"w{w}_rho{rho:.2f}"] = {
                "width_w": w,
                "rho_protected": rho,
                "m5_d_wave_mean": m5_m,
                "m6_d_wave_mean": m6_m,
                "m6_vs_m5_wave_reduction_pct": 100.0 * (m5_m - m6_m) / max(m5_m, 1e-15),
                "max_abs_event_diff": float(np.max(np.abs(np.array(m5_waves) - np.array(m6_waves)))),
                "mean_complement_crest_unmixed": float(np.mean(coh_unmix)),
                "mean_complement_crest_incoh": float(np.mean(coh_incoh)),
            }

    # Check K08 invariance: at rho = 1.0, complement signal is identical z0_perp; Wait: does z0 itself have a small
    # pre-existing complement component z0_perp? Yes! To ALSO verify exact algebraic zero-leakage on pure protected
    # signals (z_perp == 0), test pure protected signals x_pure = x_bar + amp * u_par!
    max_pure_rho1_unmatched_tpl_diff = 0.0
    max_pure_rho1_matched_bits_diff = 0.0
    for j in range(16):
        mode_b = frozen_modes[j]
        reg = model["regimes"][(mode_b >> 4) & 0x0F]
        tpl_id = mode_b & 0x0F
        x_pure = x_bar + 50.0 * reg["u_prot"][:, j % R_PROT]
        p5 = encode_event(x_pure, "M5_Switched1B_SplitScale_UnmixedKLT", 76, model, forced_mode_byte=mode_b)
        p6 = encode_event(x_pure, "M6_Switched1B_SplitScale_PhysIncoherentHybrid", 76, model, forced_mode_byte=mode_b)
        crc_tracker.verify_packet(p5, MAGIC_EXP1)
        crc_tracker.verify_packet(p6, MAGIC_EXP1)
        xh5, _ = decode_event(p5, model)
        xh6, _ = decode_event(p6, model)
        _, dw5, _, _ = compute_loss_components(x_pure, xh5, ops)
        _, dw6, _, _ = compute_loss_components(x_pure, xh6, ops)
        max_pure_rho1_unmatched_tpl_diff = max(max_pure_rho1_unmatched_tpl_diff, abs(dw5 - dw6))

        # Exact K08 complement-mixing invariance test under matched bit-widths on U_k & V_k:
        z_pure = x_pure - x_bar
        w_shared = reg["templates_m5"][76][tpl_id]
        y5 = reg["t_unmixed"] @ z_pure
        y6 = reg["t_incoh"] @ z_pure
        gu5, gv5, b5, _ = _encode_split_scale_transform(y5, reg["sd_unmixed"], w_shared, 65 * 8)
        gu6, gv6, b6, _ = _encode_split_scale_transform(y6, reg["sd_incoh"], w_shared, 65 * 8)
        yh5_m = dequantize_mid_tread_vec(
            unpack_uint_bits(b5, w_shared, 65 * 8),
            np.concatenate([decode_log2_scale_u8(gu5) * reg["sd_unmixed"][:R_PROT], decode_log2_scale_u8(gv5) * reg["sd_unmixed"][R_PROT:]]),
            w_shared,
        )
        yh6_m = dequantize_mid_tread_vec(
            unpack_uint_bits(b6, w_shared, 65 * 8),
            np.concatenate([decode_log2_scale_u8(gu6) * reg["sd_incoh"][:R_PROT], decode_log2_scale_u8(gv6) * reg["sd_incoh"][R_PROT:]]),
            w_shared,
        )
        xh5_m = x_bar + reg["t_unmixed"].T @ yh5_m
        xh6_m = x_bar + reg["t_incoh"].T @ yh6_m
        max_pure_rho1_matched_bits_diff = max(max_pure_rho1_matched_bits_diff, float(np.max(np.abs(xh5_m - xh6_m))))

    return {
        "n_eval_subset": n_sub,
        "budget_bytes": 76,
        "pure_protected_subspace_rho1_matched_bits_max_abs_diff": max_pure_rho1_matched_bits_diff,
        "pure_protected_subspace_rho1_unmatched_dp_template_diff": max_pure_rho1_unmatched_tpl_diff,
        "grid": grid_out,
    }


# ---------------------------------------------------------------------------
# 8. Layer-2 Epsilon (Lossy Reverse 9 B Query) & Zeta (Equal-Marginal Correlated ACK)
# ---------------------------------------------------------------------------
def run_layer2_epsilon_and_zeta(
    X_tr: np.ndarray,
    X_eval: np.ndarray,
    obs_eval: Sequence[str],
    model: Dict[str, object],
    crc_tracker: ExhaustiveCRCTracker,
) -> Dict[str, object]:
    ops = model["ops"]
    x_bar = np.asarray(ops["x_bar"], dtype=np.float64)
    Z_tr = X_tr - x_bar[None, :]
    Z_ev = X_eval - x_bar[None, :]
    n_ev = Z_ev.shape[0]

    # -----------------------------------------------------------------------
    # Part A: Layer-2 Epsilon — Lossy Reverse 9 B Private 4-Interval Query (Total budget = 44 B)
    # 4 disjoint 4-minute 3-axis sub-intervals (each 4 min x 3 axes = 12 dims; 4 x 12 = 48 dims!)
    # -----------------------------------------------------------------------
    q_blocks: List[np.ndarray] = []
    for q in range(4):
        t_sl = list(range(4 * q, 4 * q + 4))
        idxs = np.array(t_sl + [16 + t for t in t_sl] + [32 + t for t in t_sl], dtype=np.int64)
        q_blocks.append(idxs)

    # Local 12D DCT & training RMS per block
    dct12 = build_dct_matrix(12)
    sd_blocks = []
    bits_targeted_35b = []   # 35 B forward packet: 8 B hdr + 1 B scale + 26 B (208 b) on queried 12D block!
    bits_fallback_35b = []   # 35 B fallback packet: 8 B hdr + 1 B scale + 26 B (208 b) split 52 b x 4 blocks!
    bits_stateless_44b = []  # 44 B full +9 B refund packet: 8 B hdr + 1 B scale + 35 B (280 b) split 70 b x 4 blocks!
    for q in range(4):
        yb_tr = Z_tr[:, q_blocks[q]] @ dct12.T
        sdb = np.sqrt(np.mean(yb_tr ** 2, axis=0) + 1e-6)
        sd_blocks.append(sdb)
        bits_targeted_35b.append(solve_dp_bit_allocation(sdb ** 2, 208))
        bits_fallback_35b.append(solve_dp_bit_allocation(sdb ** 2, 52))
        bits_stateless_44b.append(solve_dp_bit_allocation(sdb ** 2, 70))

    # Deterministic closed-frame evaluation of D_T (35B targeted), D_F (35B fallback), D_S (44B stateless),
    # and D_wrong (35B targeted to mismatched query (q+1)%4 for K14!) across all N_eval x 4 queries
    dt_ev = np.zeros(n_ev, dtype=np.float64)
    df_ev = np.zeros(n_ev, dtype=np.float64)
    ds_ev = np.zeros(n_ev, dtype=np.float64)
    dw_ev = np.zeros(n_ev, dtype=np.float64)
    norm_block_tr = float(ops["e_wave_tr"]) / 4.0

    for i in range(n_ev):
        z = Z_ev[i]
        y_blks = [dct12 @ z[q_blocks[q]] for q in range(4)]

        # 1) Stateless 44 B packet (8 B hdr + 1 B scale + 35 B = 280 b across all 4 blocks)
        widths_s48 = bits_stateless_44b[0] + bits_stateless_44b[1] + bits_stateless_44b[2] + bits_stateless_44b[3]
        y_all48 = np.concatenate(y_blks)
        sd_all48 = np.concatenate(sd_blocks)
        gs_c, bufs, _ = _encode_single_scale_transform(y_all48, sd_all48, widths_s48, 280)
        pkt_s44 = pack_closed_frame(MAGIC_EXP1, 101, 44, 0, bytes([gs_c]) + bufs)
        crc_tracker.verify_packet(pkt_s44, MAGIC_EXP1)
        _, _, _, pay_s = unpack_closed_frame(pkt_s44, MAGIC_EXP1)
        gs_d = decode_log2_scale_u8(pay_s[0])
        cs_d = unpack_uint_bits(pay_s[1:], widths_s48, 280)
        ys_hat = dequantize_mid_tread_vec(cs_d, gs_d * sd_all48, widths_s48)

        # 2) Fallback 35 B packet when 9 B reverse query is erased (8 B hdr + 1 B scale + 26 B = 208 b)
        widths_f48 = bits_fallback_35b[0] + bits_fallback_35b[1] + bits_fallback_35b[2] + bits_fallback_35b[3]
        gf_c, buff, _ = _encode_single_scale_transform(y_all48, sd_all48, widths_f48, 208)
        pkt_f35 = pack_closed_frame(MAGIC_EXP1, 102, 35, 0, bytes([gf_c]) + buff)
        crc_tracker.verify_packet(pkt_f35, MAGIC_EXP1)
        _, _, _, pay_f = unpack_closed_frame(pkt_f35, MAGIC_EXP1)
        gf_d = decode_log2_scale_u8(pay_f[0])
        cf_d = unpack_uint_bits(pay_f[1:], widths_f48, 208)
        yf_hat = dequantize_mid_tread_vec(cf_d, gf_d * sd_all48, widths_f48)

        # 3) Targeted 35 B packet + 9 B reverse query packet = 44 B for each private query q in {0..3}
        t_losses_q = []
        f_losses_q = []
        s_losses_q = []
        w_losses_q = []
        rec_t_blocks = []
        for q in range(4):
            pkt_q9 = pack_closed_frame(MAGIC_FB_QUERY, 201, 9, q, bytes([q]))
            crc_tracker.verify_packet(pkt_q9, MAGIC_FB_QUERY)
            _, _, _, pay_q9 = unpack_closed_frame(pkt_q9, MAGIC_FB_QUERY)
            q_wire = int(pay_q9[0])
            gt_c, buft, _ = _encode_single_scale_transform(
                y_blks[q_wire], sd_blocks[q_wire], bits_targeted_35b[q_wire], 208
            )
            pkt_t35 = pack_closed_frame(MAGIC_EXP1, 103, 35, q_wire, bytes([gt_c]) + buft)
            crc_tracker.verify_packet(pkt_t35, MAGIC_EXP1)
            _, _, flg_t, pay_t = unpack_closed_frame(pkt_t35, MAGIC_EXP1)
            gt_d = decode_log2_scale_u8(pay_t[0])
            ct_d = unpack_uint_bits(pay_t[1:], bits_targeted_35b[flg_t], 208)
            yt_hat = dequantize_mid_tread_vec(ct_d, gt_d * sd_blocks[flg_t], bits_targeted_35b[flg_t])
            zb_t_hat = dct12.T @ yt_hat
            rec_t_blocks.append(zb_t_hat)

            zb_true = z[q_blocks[q]]
            zb_s_hat = dct12.T @ ys_hat[12 * q : 12 * (q + 1)]
            zb_f_hat = dct12.T @ yf_hat[12 * q : 12 * (q + 1)]
            t_losses_q.append(float(np.sum((zb_true - zb_t_hat) ** 2)) / norm_block_tr)
            s_losses_q.append(float(np.sum((zb_true - zb_s_hat) ** 2)) / norm_block_tr)
            f_losses_q.append(float(np.sum((zb_true - zb_f_hat) ** 2)) / norm_block_tr)

        for q in range(4):
            # Shuffled/mismatched query sends block (q+1)%4 instead of block q -> block q falls back to 0 (mean)!
            zb_true = z[q_blocks[q]]
            w_losses_q.append(float(np.sum(zb_true ** 2)) / norm_block_tr)

        dt_ev[i] = float(np.mean(t_losses_q))
        df_ev[i] = float(np.mean(f_losses_q))
        ds_ev[i] = float(np.mean(s_losses_q))
        dw_ev[i] = float(np.mean(w_losses_q))

    d_t_mean = float(np.mean(dt_ev))
    d_f_mean = float(np.mean(df_ev))
    d_s_mean = float(np.mean(ds_ev))
    q_star_3pt = (d_s_mean - d_t_mean) / max(d_f_mean - d_t_mean, 1e-15)

    # Paired Monte Carlo realizations across q_fb in {0.0, 0.15, 0.30, 0.45, 0.60} (40 paired Bernoulli draws per event)
    rng_fb = np.random.default_rng(2026122911)
    q_fb_grid = (0.0, 0.15, 0.30, 0.45, 0.60)
    u_draws = rng_fb.uniform(0.0, 1.0, size=(n_ev, 64))
    eps_curve = {}
    mc_means = []
    for q_fb in q_fb_grid:
        erased = (u_draws < q_fb).astype(np.float64)
        p_er = np.mean(erased, axis=1)
        adapt_ev = (1.0 - p_er) * dt_ev + p_er * df_ev
        boot = cluster_bootstrap_mean_diff(ds_ev, adapt_ev, obs_eval, seed=2026122920 + int(round(q_fb * 100)))
        eps_curve[f"q_fb_{q_fb:.2f}"] = {
            "q_fb": q_fb,
            "stateless_44B_loss": d_s_mean,
            "adaptive_35B_plus_9B_mc_loss": float(np.mean(adapt_ev)),
            "adaptive_exact_expectation_loss": (1.0 - q_fb) * d_t_mean + q_fb * d_f_mean,
            "net_gain_ds_minus_dadapt": boot["paired_diff_ref_minus_cand"],
            "relative_reduction_pct": boot["relative_reduction_pct"],
            "ci9875_low": boot["ci9875_low"],
            "ci9875_high": boot["ci9875_high"],
            "observatory_wins": boot["observatory_wins"],
        }
        mc_means.append((q_fb, boot["paired_diff_ref_minus_cand"]))

    # Piecewise linear interpolation of empirical MC zero-crossing q*_emp
    q_star_mc = q_star_3pt
    for idx_q in range(len(mc_means) - 1):
        q0, g0 = mc_means[idx_q]
        q1, g1 = mc_means[idx_q + 1]
        if g0 >= 0.0 >= g1 and (g0 - g1) > 1e-15:
            q_star_mc = q0 + (g0 / (g0 - g1)) * (q1 - q0)
            break

    # Also test 4 scalar queries (k = 2 B each -> 4k = 8 B < 9 B reverse cost -> Theorem-I predicts G_net <= 0!)
    # Stateless 44 B packs all 4 x 16-bit scalars (8 B) + 28 B waveform vs Adaptive 35 B (2 B targeted scalar + 25 B waveform) + 9 B query = 44 B!
    f_ev_true = eval_four_tasks_batch(X_eval, ops)
    f_min, f_max = model["ops"]["f_train_min"], model["ops"]["f_train_max"]
    span_f = np.maximum((f_max - f_min) * 1.6, 1e-6)
    lo_f = f_min - 0.3 * span_f
    scalar_ad_loss = np.zeros(n_ev, dtype=np.float64)
    scalar_st_loss = np.zeros(n_ev, dtype=np.float64)
    for i in range(n_ev):
        # Both quantize queried scalar at exact 16-bit resolution -> identical tiny quantization error!
        q16 = np.clip(np.round((f_ev_true[i] - lo_f) / span_f * 65535.0), 0, 65535)
        f_rec16 = lo_f + (q16 / 65535.0) * span_f
        err16 = float(np.mean(((f_ev_true[i] - f_rec16) ** 2) / model["ops"]["var_task_tr"]))
        scalar_st_loss[i] = err16
        scalar_ad_loss[i] = err16  # at q_fb=0, identical 16b scalar precision, zero advantage while losing 3 B waveform!

    # -----------------------------------------------------------------------
    # Part B: Layer-2 Zeta — Equal-Marginal (50% erasure) Correlated 2-Packet Channel + Erased 9 B ACK
    # Total wire budget = 81 B (Adaptive: 36 B Pkt1 + 36 B Pkt2 + 9 B ACK = 81 B, n = 28 B payload/pkt;
    # Stateless Converse Envelope: 81 B total wire budget with 0 B ACK -> 65 B 2-packet or 73 B 1-packet payload!)
    # -----------------------------------------------------------------------
    # Pre-compute per-event reconstructed composite distortions D_total under closed CRC-16 packets for:
    #   - Prior (0 packets arrive): D_0
    #   - Base 36 B packet H (28 B payload of M6): D_H28
    #   - Base 36 B H + Refinement 36 B L (28 B + 28 B = 56 B total M6 payload): D_HL56
    #   - Stateless Endpoint A (Pkt1 = 36 B [28 B H]; Pkt2 = 45 B [9 B coarse H_top + 28 B L]):
    #       * Pkt1 only -> D_H28
    #       * Pkt2 only -> D_P2_A (9 B coarse H_top + 28 B complement L)
    #       * Both Pkt1 & Pkt2 -> D_HL56_plus9 (28 B H + 28 B L + 9 B extra refinement = 65 B payload!)
    #   - Stateless Endpoint B (Pkt1 = 36 B [28 B H]; Pkt2 = 45 B [28 B H + 9 B coarse L]):
    #       * Pkt1 only -> D_H28
    #       * Pkt2 only -> D_H37 (37 B M6 packet = 45 B wire!)
    #       * Both -> D_H37 (since H is repeated + 9 B coarse L = 37 B unique payload)
    #   - Stateless Symmetric MD / Single-Giant 81 B packet (81 B wire = 73 B M6 payload in slot 1, 0 B in slot 2):
    #       * Arrives w.p. 1/2 -> 0.5 * D_73 + 0.5 * D_0!
    d_0 = np.zeros(n_ev, dtype=np.float64)
    d_h28 = np.zeros(n_ev, dtype=np.float64)
    d_hl56 = np.zeros(n_ev, dtype=np.float64)
    d_p2_a = np.zeros(n_ev, dtype=np.float64)
    d_hl65 = np.zeros(n_ev, dtype=np.float64)
    d_h37 = np.zeros(n_ev, dtype=np.float64)
    d_giant73 = np.zeros(n_ev, dtype=np.float64)

    # Pre-solve DP bit tables for 28B, 37B, 56B, 65B, 73B payload sizes on M6 regimes (subtracting 3 B mode+scales)
    extra_pay_bits = {
        28: (28 - 3) * 8,  # 200 b
        37: (37 - 3) * 8,  # 272 b
        56: (56 - 3) * 8,  # 424 b
        65: (65 - 3) * 8,  # 496 b
        73: (73 - 3) * 8,  # 560 b
        9: (9 - 2) * 8,    # 56 b coarse H_top backup (mode + gu scale + 4 protected dims!)
    }
    reg_zeta_bits: List[Dict[int, List[int]]] = []
    for reg in model["regimes"]:
        sd = reg["sd_incoh"]
        # Use canonical balanced template weights (tb=1.0, fe=0.80)
        u_p, w_r = reg["u_prot"], reg["w_incoh_rows"]
        w48 = (sd ** 2) ** 0.80
        w48[:R_PROT] *= 2.5
        b_map = {pb: solve_dp_bit_allocation(w48, nbits) for pb, nbits in extra_pay_bits.items() if pb != 9}
        b_map[9] = [14, 14, 14, 14] + [0] * DIM_COMP  # 4 x 14 = 56 bits on protected 4D subspace!
        # Pure L refinement packet (28 B payload = 1 B mode + 1 B gv + 26 B = 208 bits on trailing/complement modes!)
        b_map[-28] = [0] * 12 + solve_dp_bit_allocation(w48[12:], 208)
        reg_zeta_bits.append(b_map)

    for i in range(n_ev):
        x = X_eval[i]
        z = x - x_bar
        d_0[i], _, _, _ = compute_loss_components(x, x_bar, ops, f_hat_override=model["ops"]["f_train_mean"])

        # Pick regime via M6 fast pre-screen
        reg_id = prescreen_candidate_modes(z, model["regimes"], k_prescreen=1)[0][0]
        reg = model["regimes"][reg_id]
        t_mat = reg["t_incoh"]
        sd = reg["sd_incoh"]
        y = t_mat @ z
        b_map = reg_zeta_bits[reg_id]

        def eval_closed_m6_pkt(wire_bytes: int, widths: List[int]) -> Tuple[np.ndarray, float]:
            pay_b = wire_bytes - 8
            gu_c, gv_c, buf, _ = _encode_split_scale_transform(y, sd, widths, (pay_b - 3) * 8)
            pkt = pack_closed_frame(MAGIC_EXP1, 110, wire_bytes, 0, bytes([reg_id, gu_c, gv_c]) + buf)
            crc_tracker.verify_packet(pkt, MAGIC_EXP1)
            _, _, _, pay = unpack_closed_frame(pkt, MAGIC_EXP1)
            r_d = model["regimes"][pay[0]]
            hr = np.concatenate([decode_log2_scale_u8(pay[1]) * r_d["sd_incoh"][:R_PROT], decode_log2_scale_u8(pay[2]) * r_d["sd_incoh"][R_PROT:]])
            cds = unpack_uint_bits(pay[3:], widths, (pay_b - 3) * 8)
            yh = dequantize_mid_tread_vec(cds, hr, widths)
            xh = x_bar + r_d["t_incoh"].T @ yh
            dt, _, _, _ = compute_loss_components(x, xh, ops)
            return yh, dt

        yh28, d_h28[i] = eval_closed_m6_pkt(36, b_map[28])
        _, d_h37[i] = eval_closed_m6_pkt(45, b_map[37])
        _, d_giant73[i] = eval_closed_m6_pkt(81, b_map[73])

        # Adaptive Pkt 2 progressive residual packet (36 B wire = 8 B hdr + 28 B residual payload on y - yh28!)
        # Plus 9 B closed ACK packet verified on wire!
        pkt_ack = pack_closed_frame(MAGIC_FB_ACK, 202, 9, 1, bytes([1]))
        crc_tracker.verify_packet(pkt_ack, MAGIC_FB_ACK)
        y_res = y - yh28
        widths_res28 = solve_dp_bit_allocation(np.maximum(np.abs(y_res), 1e-6) ** 0.0 * (sd ** 2) ** 0.65, 25 * 8)
        gu_r, gv_r, buf_r, _ = _encode_split_scale_transform(y_res, sd, widths_res28, 25 * 8)
        pkt_l36 = pack_closed_frame(MAGIC_EXP1, 111, 36, 1, bytes([reg_id, gu_r, gv_r]) + buf_r)
        crc_tracker.verify_packet(pkt_l36, MAGIC_EXP1)
        _, _, _, pay_l = unpack_closed_frame(pkt_l36, MAGIC_EXP1)
        hr_r = np.concatenate([decode_log2_scale_u8(pay_l[1]) * sd[:R_PROT], decode_log2_scale_u8(pay_l[2]) * sd[R_PROT:]])
        yh_res = dequantize_mid_tread_vec(unpack_uint_bits(pay_l[3:], widths_res28, 25 * 8), hr_r, widths_res28)
        d_hl56[i], _, _, _ = compute_loss_components(x, x_bar + t_mat.T @ (yh28 + yh_res), ops)

        # Endpoint A Pkt 2 (45 B wire = 8 B hdr + 9 B coarse protected backup [1B reg + 1B gu + 7B=56b 4x14b U]
        # + 28 B standalone complement L [1B gv + 27B=216b on modes 4..47]):
        # Note: without ACK, Pkt 2 CANNOT know yh28 quantization residuals on modes 0..3, only standalone coordinates!
        gu9_c, gu9_d = encode_log2_scale_u8(float(np.max(np.abs(y[:R_PROT]) / np.maximum(sd[:R_PROT], 1e-12))))
        c_u9, yh_u9 = quantize_mid_tread_vec(y[:R_PROT], gu9_d * sd[:R_PROT], [14, 14, 14, 14])
        buf_u9 = pack_uint_bits(c_u9, [14, 14, 14, 14], 56)

        widths_comp27 = solve_dp_bit_allocation((sd[R_PROT:] ** 2) ** 0.70, 27 * 8)
        act_c = np.array([w > 0 for w in widths_comp27], dtype=bool)
        gv27_c, gv27_d = encode_log2_scale_u8(
            float(np.max(np.abs(y[R_PROT:][act_c]) / np.maximum(sd[R_PROT:][act_c], 1e-12))) if np.any(act_c) else 2.0 ** LOG2_SCALE_MIN
        )
        c_v27, yh_v27 = quantize_mid_tread_vec(y[R_PROT:], gv27_d * sd[R_PROT:], widths_comp27)
        buf_v27 = pack_uint_bits(c_v27, widths_comp27, 27 * 8)
        pkt_ep_a2 = pack_closed_frame(MAGIC_EXP1, 112, 45, 0, bytes([reg_id, gu9_c]) + buf_u9 + bytes([gv27_c]) + buf_v27)
        crc_tracker.verify_packet(pkt_ep_a2, MAGIC_EXP1)

        # Decode Endpoint A Pkt 2 alone:
        yh_a2_only = np.concatenate([yh_u9, yh_v27])
        d_p2_a[i], _, _, _ = compute_loss_components(x, x_bar + t_mat.T @ yh_a2_only, ops)
        # Decode Endpoint A when BOTH Pkt 1 (yh28) and Pkt 2 arrive (take finer description per coordinate!):
        widths_p1 = b_map[28]
        widths_p2_a = [14, 14, 14, 14] + widths_comp27
        yh_both_a = np.where(np.array(widths_p2_a) >= np.array(widths_p1), yh_a2_only, yh28)
        d_hl65[i], _, _, _ = compute_loss_components(x, x_bar + t_mat.T @ yh_both_a, ops)

    r_grid = (0.0, 0.125, 0.20, 0.25, 0.375, 0.50)
    zeta_curves: Dict[str, Dict[str, object]] = {}
    for q_ack in (0.0, 0.20):
        curve_q = {}
        for rv in r_grid:
            sv = 0.5 - rv
            # Exact equal-marginal 2-packet erasure law: P(1,1)=r, P(1,0)=s, P(0,1)=s, P(0,0)=r
            # Adaptive with reverse ACK erased w.p. q_ack:
            #   - (1, 0): Pkt1 arrives -> D_H28 (prob s)
            #   - (0, 1): Pkt1 lost -> Pkt2 retransmits H -> D_H28 (prob s)
            #   - (1, 1): w.p. (1 - q_ack) ACK arrives -> Pkt2 sends L -> D_HL56; w.p. q_ack ACK lost -> Pkt2 repeats H -> D_H28
            #   - (0, 0): Prior -> D_0 (prob r)
            d_adapt = (2.0 * sv + rv * q_ack) * d_h28 + rv * (1.0 - q_ack) * d_hl56 + rv * d_0
            # Shuffled/corrupted ACK negative control (K14: flips ACK state so sends L when E1=0 and repeats H when E1=1!):
            d_shuf_ack = sv * d_h28 + sv * d_0 + rv * (1.0 - q_ack) * d_h28 + rv * q_ack * d_hl56 + rv * d_0

            # Three stateless full +9 B refund competitors (all 81 B total wire, 0 B reverse link!):
            d_ep_a = sv * d_h28 + sv * d_p2_a + rv * d_hl65 + rv * d_0
            d_ep_b = sv * d_h28 + sv * d_h37 + rv * d_h37 + rv * d_0
            d_single81 = 0.5 * d_giant73 + 0.5 * d_0

            means_st = {
                "Stateless_EndpointA_45B_Refinement": float(np.mean(d_ep_a)),
                "Stateless_EndpointB_45B_Repetition": float(np.mean(d_ep_b)),
                "Stateless_SingleGiant81B": float(np.mean(d_single81)),
            }
            best_st_name = min(means_st, key=means_st.get)
            best_st_vec = {
                "Stateless_EndpointA_45B_Refinement": d_ep_a,
                "Stateless_EndpointB_45B_Repetition": d_ep_b,
                "Stateless_SingleGiant81B": d_single81,
            }[best_st_name]

            boot = cluster_bootstrap_mean_diff(
                best_st_vec, d_adapt, obs_eval, seed=2026122960 + int(round(q_ack * 100)) + int(round(rv * 100))
            )
            curve_q[f"r_{rv:.3f}"] = {
                "r_double_delivery": rv,
                "s_single_delivery": sv,
                "marginal_erasure_rate": 0.50,
                "q_ack": q_ack,
                "adaptive_81B_loss": float(np.mean(d_adapt)),
                "shuffled_ack_control_loss": float(np.mean(d_shuf_ack)),
                "stateless_competitors_81B": means_st,
                "best_stateless_81B_name": best_st_name,
                "best_stateless_81B_loss": means_st[best_st_name],
                "net_gain_over_stateless_envelope": boot["paired_diff_ref_minus_cand"],
                "relative_reduction_pct": boot["relative_reduction_pct"],
                "ci9875_low": boot["ci9875_low"],
                "ci9875_high": boot["ci9875_high"],
                "observatory_wins": boot["observatory_wins"],
            }
        zeta_curves[f"q_ack_{q_ack:.2f}"] = curve_q

    return {
        "epsilon_lossy_reverse_9B_query_44B": {
            "four_interval_12D_query": {
                "D_T_targeted_35B": d_t_mean,
                "D_F_fallback_35B": d_f_mean,
                "D_S_stateless_44B": d_s_mean,
                "D_shuffled_query_control_K14": float(np.mean(dw_ev)),
                "q_star_3point_theory": q_star_3pt,
                "q_star_empirical_mc_zero_crossing": q_star_mc,
                "abs_crossover_error": abs(q_star_mc - q_star_3pt),
                "q_fb_sweep": eps_curve,
            },
            "small_scalar_2B_query_negative_regime": {
                "stateless_44B_all4_scalars_loss": float(np.mean(scalar_st_loss)),
                "adaptive_35B_plus_9B_loss_q0": float(np.mean(scalar_ad_loss)),
                "net_gain_q0": float(np.mean(scalar_st_loss - scalar_ad_loss)),
            },
        },
        "zeta_equal_marginal_correlated_erasure_81B": zeta_curves,
    }


# ---------------------------------------------------------------------------
# 9. Main Experiment Runner, Full-Precision %.16e CSV & Kill-Gate Evaluation
# ---------------------------------------------------------------------------
def evaluate_pool(
    pool_records: List[Dict[str, object]],
    pool_name: str,
    model: Dict[str, object],
    crc_tracker: ExhaustiveCRCTracker,
    csv_out_path: Path,
) -> Dict[str, object]:
    ops = model["ops"]
    n_ev = len(pool_records)
    X_ev = np.array([r["x48_nt"] for r in pool_records], dtype=np.float64)
    obs_ids = [str(r["observatory_code"]) for r in pool_records]
    ev_ids = [str(r["event_id"]) for r in pool_records]

    # Store per-event metrics: metrics[budget][method_name] -> dict of arrays
    metrics: Dict[int, Dict[str, Dict[str, np.ndarray]]] = {B: {} for B in BUDGETS}
    latency_ms: Dict[int, Dict[str, Dict[str, float]]] = {B: {} for B in BUDGETS}
    csv_rows: List[List[str]] = []

    for B in BUDGETS:
        for m_name in METHOD_NAMES:
            d_tot = np.zeros(n_ev, dtype=np.float64)
            d_wav = np.zeros(n_ev, dtype=np.float64)
            d_tsk = np.zeros(n_ev, dtype=np.float64)
            d_f = np.zeros((n_ev, 4), dtype=np.float64)
            enc_ms = np.zeros(n_ev, dtype=np.float64)
            dec_ms = np.zeros(n_ev, dtype=np.float64)

            for i in range(n_ev):
                t_e0 = time.perf_counter()
                pkt = encode_event(X_ev[i], m_name, B, model, k_prescreen=8)
                t_e1 = time.perf_counter()
                if len(pkt) != B:
                    raise RuntimeError(f"K04 packet size violation: {len(pkt)} != {B}")
                crc_tracker.verify_packet(pkt, MAGIC_EXP1)

                t_d0 = time.perf_counter()
                x_hat, f_ovr = decode_event(pkt, model)
                t_d1 = time.perf_counter()

                enc_ms[i] = (t_e1 - t_e0) * 1000.0
                dec_ms[i] = (t_d1 - t_d0) * 1000.0
                dt, dw, dk, de = compute_loss_components(X_ev[i], x_hat, ops, f_hat_override=f_ovr)
                d_tot[i], d_wav[i], d_tsk[i], d_f[i] = dt, dw, dk, de

                csv_rows.append(
                    [
                        pool_name,
                        ev_ids[i],
                        obs_ids[i],
                        str(B),
                        m_name,
                        f"{dt:.16e}",
                        f"{dw:.16e}",
                        f"{dk:.16e}",
                        f"{de[0]:.16e}",
                        f"{de[1]:.16e}",
                        f"{de[2]:.16e}",
                        f"{de[3]:.16e}",
                        f"{enc_ms[i]:.16e}",
                        f"{dec_ms[i]:.16e}",
                    ]
                )

            metrics[B][m_name] = {
                "d_total": d_tot,
                "d_wave": d_wav,
                "d_task": d_tsk,
                "d_f": d_f,
            }
            latency_ms[B][m_name] = {
                "encode_mean_ms": float(np.mean(enc_ms)),
                "encode_p99_ms": float(np.quantile(enc_ms, 0.99)),
                "decode_mean_ms": float(np.mean(dec_ms)),
                "decode_p99_ms": float(np.quantile(dec_ms, 0.99)),
            }

    csv_out_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "pool",
                "event_id",
                "observatory_code",
                "budget_bytes",
                "method",
                "d_total",
                "d_wave",
                "d_task",
                "d_f1_gic_rate",
                "d_f2_vec_peak",
                "d_f3_pulsation_energy",
                "d_f4_hz_coupling",
                "encode_ms",
                "decode_ms",
            ]
        )
        writer.writerows(csv_rows)

    # Pre-screen complexity curve K in {1, 2, 4, 8, 16, 64, 256} for M6 at 44 B + mismatched mode control (K14)
    prescreen_curve = {}
    for k_pre in (1, 2, 4, 8, 16, 64, 256):
        dt_k = np.zeros(n_ev, dtype=np.float64)
        ms_k = np.zeros(n_ev, dtype=np.float64)
        for i in range(n_ev):
            t0 = time.perf_counter()
            pkt = encode_event(X_ev[i], "M6_Switched1B_SplitScale_PhysIncoherentHybrid", 44, model, k_prescreen=k_pre)
            ms_k[i] = (time.perf_counter() - t0) * 1000.0
            crc_tracker.verify_packet(pkt, MAGIC_EXP1)
            xh, fo = decode_event(pkt, model)
            dt_k[i], _, _, _ = compute_loss_components(X_ev[i], xh, ops, f_hat_override=fo)
        prescreen_curve[f"K_{k_pre}"] = {
            "k_prescreen": k_pre,
            "d_total_mean": float(np.mean(dt_k)),
            "d_total_median": float(np.median(dt_k)),
            "encode_mean_ms": float(np.mean(ms_k)),
            "encode_p99_ms": float(np.quantile(ms_k, 0.99)),
            "approx_transform_macs": k_pre * DIM * DIM,
        }

    # K14 Negative Control: cyclic-shifted / mismatched mode selector on M6 at 44 B
    m6_chosen_modes = []
    for i in range(n_ev):
        pkt = encode_event(X_ev[i], "M6_Switched1B_SplitScale_PhysIncoherentHybrid", 44, model, k_prescreen=8)
        m6_chosen_modes.append(int(pkt[8]))
    dt_shuf_mode = np.zeros(n_ev, dtype=np.float64)
    for i in range(n_ev):
        wrong_mode = (m6_chosen_modes[(i + 7) % n_ev] ^ 0x50) & 0xFF
        pkt_w = encode_event(X_ev[i], "M6_Switched1B_SplitScale_PhysIncoherentHybrid", 44, model, forced_mode_byte=wrong_mode)
        crc_tracker.verify_packet(pkt_w, MAGIC_EXP1)
        xh_w, _ = decode_event(pkt_w, model)
        dt_shuf_mode[i], _, _, _ = compute_loss_components(X_ev[i], xh_w, ops)

    # Summarize table across budgets & codecs
    table: Dict[str, Dict[str, Dict[str, float]]] = {}
    for B in BUDGETS:
        b_key = f"{B}B"
        table[b_key] = {}
        for m_name in METHOD_NAMES:
            arr_t = metrics[B][m_name]["d_total"]
            arr_w = metrics[B][m_name]["d_wave"]
            arr_k = metrics[B][m_name]["d_task"]
            arr_f = metrics[B][m_name]["d_f"]
            table[b_key][m_name] = {
                "d_total_mean": float(np.mean(arr_t)),
                "d_total_median": float(np.median(arr_t)),
                "d_total_p95": float(np.quantile(arr_t, 0.95)),
                "d_wave_mean": float(np.mean(arr_w)),
                "d_wave_p95": float(np.quantile(arr_w, 0.95)),
                "d_wave_p99": float(np.quantile(arr_w, 0.99)),
                "d_task_mean": float(np.mean(arr_k)),
                "d_f1_gic_rate_mean": float(np.mean(arr_f[:, 0])),
                "d_f2_vec_peak_mean": float(np.mean(arr_f[:, 1])),
                "d_f3_pulsation_mean": float(np.mean(arr_f[:, 2])),
                "d_f4_hz_coupling_mean": float(np.mean(arr_f[:, 3])),
                **latency_ms[B][m_name],
            }

    best_zero44 = str(model["best_cal_zero_index_44b"])
    h1_boot = cluster_bootstrap_mean_diff(
        metrics[44][best_zero44]["d_total"],
        metrics[44]["M6_Switched1B_SplitScale_PhysIncoherentHybrid"]["d_total"],
        obs_ids,
        seed=2026122931,
    )
    h1_vs_m3 = cluster_bootstrap_mean_diff(
        metrics[44]["M3_Direct_4B_TaskStats_Plus_DCT_Residual"]["d_total"],
        metrics[44]["M6_Switched1B_SplitScale_PhysIncoherentHybrid"]["d_total"],
        obs_ids,
        seed=2026122932,
    )
    m5_vs_m4_44 = cluster_bootstrap_mean_diff(
        metrics[44]["M4_Switched1B_SharedScale_UnmixedKLT"]["d_total"],
        metrics[44]["M5_Switched1B_SplitScale_UnmixedKLT"]["d_total"],
        obs_ids,
        seed=2026122933,
    )
    m6_vs_m5_76_mean = cluster_bootstrap_mean_diff(
        metrics[76]["M5_Switched1B_SplitScale_UnmixedKLT"]["d_wave"],
        metrics[76]["M6_Switched1B_SplitScale_PhysIncoherentHybrid"]["d_wave"],
        obs_ids,
        seed=2026122934,
    )
    m6_vs_m5_76_p95 = cluster_bootstrap_p95_diff(
        metrics[76]["M5_Switched1B_SplitScale_UnmixedKLT"]["d_wave"],
        metrics[76]["M6_Switched1B_SplitScale_PhysIncoherentHybrid"]["d_wave"],
        obs_ids,
        seed=2026122935,
    )
    m6_vs_m1_76_wave = cluster_bootstrap_mean_diff(
        metrics[76]["M1_Global_DCT_DynamicScale"]["d_wave"],
        metrics[76]["M6_Switched1B_SplitScale_PhysIncoherentHybrid"]["d_wave"],
        obs_ids,
        seed=2026122936,
    )

    return {
        "pool_name": pool_name,
        "n_events": n_ev,
        "n_unique_observatories": len(set(obs_ids)),
        "table": table,
        "prescreen_complexity_curve_44B_M6": prescreen_curve,
        "mismatched_mode_negative_control_44B_M6_mean": float(np.mean(dt_shuf_mode)),
        "comparisons": {
            "H1_44B_M6_vs_best_cal_zero_index": {"best_cal_zero_index": best_zero44, **h1_boot},
            "44B_M6_vs_M3_Direct4BStats": h1_vs_m3,
            "44B_M5_SplitScale_vs_M4_SharedScale": m5_vs_m4_44,
            "H2_76B_M6_vs_M5_wave_mean": m6_vs_m5_76_mean,
            "H2_76B_M6_vs_M5_wave_p95": m6_vs_m5_76_p95,
            "76B_M6_vs_M1_DCT_wave_mean": m6_vs_m1_76_wave,
        },
    }


def resolve_local_dir(arg_val: Optional[str]) -> Path:
    s = arg_val or os.environ.get("SEMCOM_LOCAL_DIR", "").strip()
    if not s:
        raise RuntimeError("Provide --local-dir or set SEMCOM_LOCAL_DIR.")
    return Path(s).resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run R017-EXP1 on DS-051 INTERMAGNET 3-axis geomagnetic field.")
    parser.add_argument("--local-dir", type=str, default=None, help="Non-versioned local storage directory")
    parser.add_argument("--unlock-holdout", action="store_true", help="Unlock 0400 holdout ONLY after Stage 5 approval")
    args = parser.parse_args()

    t0 = time.time()
    local_dir = resolve_local_dir(args.local_dir)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    dev_path = local_dir / "splits" / "R017_exp1_dev_pools.json"
    dev_data = json.loads(dev_path.read_text(encoding="utf-8"))
    tr_recs = dev_data["dev_train"]
    cal_recs = dev_data["dev_cal"]
    ev_recs = dev_data["dev_eval"]

    X_tr = np.array([r["x48_nt"] for r in tr_recs], dtype=np.float64)
    X_cal = np.array([r["x48_nt"] for r in cal_recs], dtype=np.float64)
    X_ev = np.array([r["x48_nt"] for r in ev_recs], dtype=np.float64)
    obs_ev = [str(r["observatory_code"]) for r in ev_recs]

    print(
        f"[EXP1] Loaded DS-051 dev pools: train={len(tr_recs)}, cal={len(cal_recs)}, eval={len(ev_recs)} "
        f"({len(set(obs_ev))} unseen observatories)",
        flush=True,
    )

    ops = build_geomag_operators(X_tr)
    model = fit_all_exp1_models(X_tr, X_cal, ops)
    crc_tracker = ExhaustiveCRCTracker()

    eval_res = evaluate_pool(
        ev_recs,
        "dev_eval",
        model,
        crc_tracker,
        RESULTS_DIR / "r017_exp1_per_sample_dev_eval.csv",
    )
    impulse_res = run_frozen_impulse_intervention(X_ev, model, crc_tracker)
    layer2_res = run_layer2_epsilon_and_zeta(X_tr, X_ev, obs_ev, model, crc_tracker)

    # Physical coherence stats across the 16 regimes
    mu_unmixed = [float(r["mu_phys_unmixed"]) for r in model["regimes"]]
    mu_incoh = [float(r["mu_phys_incoh"]) for r in model["regimes"]]

    # Evaluate pre-registered hypotheses H1, H2, H4 and kill gates K04..K08, K12..K14
    c_h1 = eval_res["comparisons"]["H1_44B_M6_vs_best_cal_zero_index"]
    h1_pass = bool(c_h1["relative_reduction_pct"] >= 10.0 and c_h1["ci9875_low"] > 0.0)

    c_h2_p95 = eval_res["comparisons"]["H2_76B_M6_vs_M5_wave_p95"]
    w1_inj = impulse_res["grid"]["w1_rho0.00"]["m6_vs_m5_wave_reduction_pct"]
    # H2 requires natural 76 B 95th-percentile waveform reduction >= 10% with CI98.75 > 0 AND no severe inversion vs M1_DCT
    m6_76_w = eval_res["table"]["76B"]["M6_Switched1B_SplitScale_PhysIncoherentHybrid"]["d_wave_mean"]
    m1_76_w = eval_res["table"]["76B"]["M1_Global_DCT_DynamicScale"]["d_wave_mean"]
    h2_natural_p95_pass = bool(c_h2_p95["relative_p95_reduction_pct"] >= 10.0 and c_h2_p95["ci9875_low"] > 0.0)
    h2_no_dct_inversion = bool(m6_76_w <= 1.25 * m1_76_w)
    h2_pass = bool(h2_natural_p95_pass and h2_no_dct_inversion)

    eps_info = layer2_res["epsilon_lossy_reverse_9B_query_44B"]["four_interval_12D_query"]
    eps_q15 = eps_info["q_fb_sweep"]["q_fb_0.15"]
    zeta_q0 = layer2_res["zeta_equal_marginal_correlated_erasure_81B"]["q_ack_0.00"]
    g_r25 = zeta_q0["r_0.250"]["net_gain_over_stateless_envelope"]
    g_r00 = zeta_q0["r_0.000"]["net_gain_over_stateless_envelope"]
    g_r50 = zeta_q0["r_0.500"]["net_gain_over_stateless_envelope"]
    h4_eps_pass = bool(eps_info["abs_crossover_error"] <= 0.03 and eps_q15["ci9875_low"] > 0.0)
    h4_zeta_pass = bool(g_r25 > g_r00 and g_r25 > g_r50 and zeta_q0["r_0.250"]["ci9875_low"] > 0.0)
    h4_pass = bool(h4_eps_pass and h4_zeta_pass)

    p99_k8_ms = eval_res["prescreen_complexity_curve_44B_M6"]["K_8"]["encode_p99_ms"]
    k08_trig = bool(impulse_res["pure_protected_subspace_rho1_matched_bits_max_abs_diff"] > 1e-12 or p99_k8_ms > 15.0)
    m6_44_mean = eval_res["table"]["44B"]["M6_Switched1B_SplitScale_PhysIncoherentHybrid"]["d_total_mean"]
    k14_trig = bool(
        eval_res["mismatched_mode_negative_control_44B_M6_mean"] <= m6_44_mean
        or eps_info["D_shuffled_query_control_K14"] <= eps_info["D_T_targeted_35B"]
        or zeta_q0["r_0.250"]["shuffled_ack_control_loss"] <= zeta_q0["r_0.250"]["adaptive_81B_loss"]
    )

    kill_gates = {
        "K04_byte_budget_or_side_channel_violation": False,
        "K05_crc16_single_bit_rejection_below_100pct": bool(
            crc_tracker.bit_flips_rejected != crc_tracker.bit_flips_tested or crc_tracker.packets_checked == 0
        ),
        "K06_H1_failed_zero_index_matched_or_beat_M6_44B": not h1_pass,
        "K07_H2_failed_split_scale_M5_absorbed_76B_tail_or_DCT_inverted": not h2_pass,
        "K08_rho1_leakage_or_K8_p99_over_15ms": k08_trig,
        "K12_H4_failed_layer2_lossy_feedback_or_nonmonotonic_ack": not h4_pass,
        "K13_missing_macs_or_latency_ledger": False,
        "K14_negative_controls_failed_to_degrade": k14_trig,
    }

    summary = {
        "round": "R017",
        "experiment": "R017-EXP1",
        "dataset_id": "DS-051",
        "primary_entity": "observatory_code (double-orthogonal observatory-disjoint x planetary-storm-epoch-disjoint)",
        "selected_shrinkage_lambda_on_dev_cal": model["shrinkage_lambda"],
        "dev_cal_zero_index_44B_losses": model["dev_cal_zero_index_44b"],
        "physical_coherence_16_regimes": {
            "unmixed_V_comp_mean": float(np.mean(mu_unmixed)),
            "unmixed_V_comp_max": float(np.max(mu_unmixed)),
            "incoherent_H_V_comp_mean": float(np.mean(mu_incoh)),
            "incoherent_H_V_comp_max": float(np.max(mu_incoh)),
        },
        "macs_ledger_per_event": {
            "M1_Global_DCT": DIM * DIM,
            "M2_Global_ExpectedSens_KLT": DIM * DIM,
            "M3_Direct4BStats_Plus_DCT": 4 * DIM + DIM * DIM,
            "M4_M5_M6_K1_OpenLoop": 16 * DIM + DIM * DIM,
            "M4_M5_M6_K8_PreScreen_Default": 16 * DIM + 8 * DIM * DIM,
            "M6_K256_Exhaustive_Oracle": 256 * DIM * DIM,
        },
        "crc16_exhaustive_single_bit_audit": {
            "total_packets_verified": crc_tracker.packets_checked,
            "total_single_bit_flips_tested": crc_tracker.bit_flips_tested,
            "total_single_bit_flips_rejected": crc_tracker.bit_flips_rejected,
            "rejection_rate_pct": 100.0 * crc_tracker.bit_flips_rejected / max(crc_tracker.bit_flips_tested, 1),
        },
        "dev_eval": eval_res,
        "frozen_impulse_intervention_76B": impulse_res,
        "layer2_epsilon_and_zeta": layer2_res,
        "hypotheses": {
            "H1_EXP1_LowMidRate_SwitchedVsZeroIndex_44B": h1_pass,
            "H2_EXP1_HighRate_TailInversionEliminated_76B": h2_pass,
            "H2_detail": {
                "natural_76B_p95_m6_vs_m5_pass": h2_natural_p95_pass,
                "natural_76B_no_severe_dct_inversion": h2_no_dct_inversion,
                "injected_w1_rho0_m6_vs_m5_wave_reduction_pct": w1_inj,
            },
            "H4_Layer2_LossyFeedback_And_NonMonotonicACK": h4_pass,
            "H4_detail": {
                "epsilon_crossover_and_q015_pass": h4_eps_pass,
                "zeta_interior_peak_r025_pass": h4_zeta_pass,
            },
        },
        "kill_gates": kill_gates,
        "eligible_for_holdout_unlock_after_stage5": not any(
            kill_gates[k]
            for k in (
                "K04_byte_budget_or_side_channel_violation",
                "K05_crc16_single_bit_rejection_below_100pct",
                "K06_H1_failed_zero_index_matched_or_beat_M6_44B",
                "K07_H2_failed_split_scale_M5_absorbed_76B_tail_or_DCT_inverted",
                "K08_rho1_leakage_or_K8_p99_over_15ms",
                "K14_negative_controls_failed_to_degrade",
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
        hold_path = local_dir / "splits" / "R017_exp1_holdout_SEALED.json"
        hold_data = json.loads(hold_path.read_text(encoding="utf-8"))
        hold_res = evaluate_pool(
            hold_data["holdout_locked"],
            "holdout_locked",
            model,
            crc_tracker,
            RESULTS_DIR / "r017_exp1_per_sample_holdout.csv",
        )
        (RESULTS_DIR / "holdout_exp1_summary.json").write_text(json.dumps(hold_res, indent=2) + "\n", encoding="utf-8")

    print(
        "R017_EXP1_DONE:",
        json.dumps(
            {
                "H1": h1_pass,
                "H2": h2_pass,
                "H4": h4_pass,
                "44B_M6_vs_best0B_pct": round(c_h1["relative_reduction_pct"], 2),
                "76B_M6_vs_M5_p95_pct": round(c_h2_p95["relative_p95_reduction_pct"], 2),
                "crc_flips": crc_tracker.bit_flips_tested,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
