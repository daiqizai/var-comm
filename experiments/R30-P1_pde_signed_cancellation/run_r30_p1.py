#!/usr/bin/env python3
"""R30-P1 (Blind-1): Signed Forecast-Error Cancellation in Scientific PDE Packetization.

Implements R30_adversarial_review.md Section 2 (A..F) verbatim:
- Official PDEBench 1D Burgers (nu in {0.001, 0.1}), bounded-range slices 0..255.
- Calibration: 0..63; Evaluation: 64..255 excluding ICs shared with calibration
  (IC vector u0 rounded to 1e-6, grouped across viscosities).
- Frozen periodic first-order finite-volume Burgers solver (local Rusanov flux,
  centered diffusion nu/pi, 64 equal Euler substeps over dt = t[25] - t[20], dx = 1/64).
- Orthonormal 2-level Haar transform on N=64 cells; 16 coarse base coeffs + 8 disjoint
  32-bit residual groups (2x 6-bit d2 + 4x 5-bit d1). Signed symmetric scalar
  quantization with nearest-even rounding & saturation, max-abs fitted per subband
  and viscosity on calibration 0..63 ONLY.
- Exact 384-bit equal-budget accounting across:
    * 121 coarse (9x8 + 7x7) + 7 metadata + 256 unprotected (Adaptive pairing & all mechanism controls)
    * 123 coarse (11x8 + 5x7) + 5 metadata + 256 unprotected (Adaptive omission + real 64-bit XOR parity)
    * 128 coarse (16x8) + 0 metadata + 256 unprotected (Best fixed pairing & Fixed omission + XOR parity)
- Full 105-matching & 28-pair evaluation, unscaled centered Q, relative improvements G_b,
  2,000 paired IC-cluster bootstrap replicates (seed 30802, one-sided 95% LB = 5th pct linear,
  joint min comparator inside each replicate), binding stop conditions S1..S4.
- Pure CPU (0 GPU), append-only compute_charge.jsonl, disk self-replay <= 1e-12,
  and non-self-embedding sha256_ledger.json.
"""
import csv
import hashlib
import json
import math
import os
import resource
import sys
import time
from datetime import datetime, timezone

# Enforce single-threaded deterministic CPU and zero GPU access
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np

WT = "<WORKTREE_ROOT>"
CACHE = "<PRIVATE_CACHE_ROOT>"
DATA_DIR = os.path.join(CACHE, "datasets_r30", "pdebench_burgers")
MAN_PATH = os.path.join(WT, "rounds", "R30", "manifests", "r30_p1_pdebench_manifest.json")
OUT_DIR = os.path.join(WT, "experiments", "R30-P1_pde_signed_cancellation")
os.makedirs(OUT_DIR, exist_ok=True)

TRANSFER_CAP_BYTES = 512 * 1024 * 1024
RAM_CAP_BYTES = 2 * 1024 * 1024 * 1024
CPU_CAP_CORE_MINUTES = 45.0
BOOT_REPS = 2000
BOOT_SEED = 30802


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_peak_rss_bytes() -> int:
    # Linux ru_maxrss is in KiB
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    hwm_kb = rss_kb
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    hwm_kb = max(hwm_kb, int(line.split()[1]))
                    break
    except OSError:
        pass
    return int(hwm_kb * 1024)


def enumerate_perfect_matchings(n: int = 8):
    """Canonical lexicographically sorted list of all 105 perfect matchings of {0..7}."""
    out = []

    def rec(remaining, cur):
        if not remaining:
            out.append(tuple(cur))
            return
        first = remaining[0]
        for idx in range(1, len(remaining)):
            partner = remaining[idx]
            nxt = remaining[1:idx] + remaining[idx + 1 :]
            rec(nxt, cur + [(first, partner)])

    rec(list(range(n)), [])
    out.sort()
    assert len(out) == 105, f"Expected 105 matchings, got {len(out)}"
    return out


def enumerate_pairs(n: int = 8):
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    assert len(pairs) == 28
    return pairs


def ic_hash(u0_vec: np.ndarray) -> str:
    r6 = np.round(u0_vec.astype(np.float64), 6)
    r6 = np.where(r6 == 0.0, 0.0, r6)
    return hashlib.sha256(r6.tobytes()).hexdigest()[:16]


def block_avg_1024_to_64(arr: np.ndarray) -> np.ndarray:
    arr64 = np.asarray(arr, dtype=np.float64)
    assert arr64.shape[-1] == 1024
    return arr64.reshape(*arr64.shape[:-1], 64, 16).mean(axis=-1)


def burgers_fv_forecast(u0: np.ndarray, nu: float, dt_total: float, dx: float, n_substeps: int = 64):
    """Frozen periodic 1st-order finite-volume Burgers solver (local Rusanov + centered nu/pi diffusion)."""
    u = np.array(u0, dtype=np.float64, copy=True)
    h = float(dt_total) / float(n_substeps)
    nu_eff = float(nu) / math.pi
    cfl_diff = 2.0 * nu_eff * h / (dx * dx)
    max_cfl_adv = 0.0
    max_cfl_tot = 0.0
    all_finite = True

    mean_init = u.mean(axis=-1)
    for _ in range(n_substeps):
        if not np.all(np.isfinite(u)):
            all_finite = False
            break
        cfl_adv = (h / dx) * float(np.max(np.abs(u)))
        cfl_tot = cfl_adv + cfl_diff
        if cfl_adv > max_cfl_adv:
            max_cfl_adv = cfl_adv
        if cfl_tot > max_cfl_tot:
            max_cfl_tot = cfl_tot

        u_r = np.roll(u, -1, axis=-1)
        u_l = np.roll(u, 1, axis=-1)
        alpha_r = np.maximum(np.abs(u), np.abs(u_r))
        flux_r = 0.25 * (u * u + u_r * u_r) - 0.5 * alpha_r * (u_r - u)
        flux_l = np.roll(flux_r, 1, axis=-1)
        diff = nu_eff * (u_r - 2.0 * u + u_l) / (dx * dx)
        u = u - (h / dx) * (flux_r - flux_l) + h * diff

    if not np.all(np.isfinite(u)):
        all_finite = False
    mass_err = float(np.max(np.abs(u.mean(axis=-1) - mean_init))) if all_finite else float("inf")
    return u, {
        "all_finite": all_finite,
        "max_cfl_adv": max_cfl_adv,
        "cfl_diff": cfl_diff,
        "max_cfl_tot": max_cfl_tot,
        "mass_conservation_max_err": mass_err,
    }


def haar2_forward(x: np.ndarray):
    """Orthonormal 2-level Haar transform on last axis of length 64."""
    s2 = math.sqrt(2.0)
    a1 = (x[..., 0::2] + x[..., 1::2]) / s2
    d1 = (x[..., 0::2] - x[..., 1::2]) / s2
    a2 = (a1[..., 0::2] + a1[..., 1::2]) / s2
    d2 = (a1[..., 0::2] - a1[..., 1::2]) / s2
    return a2, d2, d1


def haar2_inverse(a2: np.ndarray, d2: np.ndarray, d1: np.ndarray) -> np.ndarray:
    """Inverse orthonormal 2-level Haar transform returning length-64 vector."""
    s2 = math.sqrt(2.0)
    a1 = np.empty(a2.shape[:-1] + (32,), dtype=np.float64)
    a1[..., 0::2] = (a2 + d2) / s2
    a1[..., 1::2] = (a2 - d2) / s2
    x = np.empty(a2.shape[:-1] + (64,), dtype=np.float64)
    x[..., 0::2] = (a1 + d1) / s2
    x[..., 1::2] = (a1 - d1) / s2
    return x


def quantize_signed_symmetric(c: np.ndarray, max_abs: float, bits: np.ndarray):
    """Signed symmetric scalar quantization with nearest-even rounding & saturation."""
    bits_arr = np.asarray(bits, dtype=np.int64)
    qmax = (1 << (bits_arr - 1)) - 1  # symmetric levels [-qmax, ..., +qmax]
    if max_abs <= 0.0:
        q = np.zeros_like(c, dtype=np.int64)
        return q, np.zeros_like(c, dtype=np.float64)
    step = float(max_abs) / qmax.astype(np.float64)
    q = np.clip(np.rint(c / step), -qmax, qmax).astype(np.int64)
    c_hat = q.astype(np.float64) * step
    return q, c_hat


def pack_group_32b(q_d2_2: np.ndarray, q_d1_4: np.ndarray) -> int:
    """Bit-pack one residual group (2x6-bit d2 + 4x5-bit d1 = 32 bits) into uint32."""
    u = 0
    shift = 0
    for val in q_d2_2:
        code = int(val) + 31  # [-31, 31] -> [0, 62] fits in 6 bits
        assert 0 <= code < 64
        u |= (code << shift)
        shift += 6
    for val in q_d1_4:
        code = int(val) + 15  # [-15, 15] -> [0, 30] fits in 5 bits
        assert 0 <= code < 32
        u |= (code << shift)
        shift += 5
    assert shift == 32
    return u


def unpack_group_32b(u: int):
    """Unpack uint32 back to (2x int64 d2, 4x int64 d1)."""
    shift = 0
    q_d2 = np.empty(2, dtype=np.int64)
    for k in range(2):
        q_d2[k] = ((u >> shift) & 0x3F) - 31
        shift += 6
    q_d1 = np.empty(4, dtype=np.int64)
    for k in range(4):
        q_d1[k] = ((u >> shift) & 0x1F) - 15
        shift += 5
    assert shift == 32
    return q_d2, q_d1


def verify_xor_parity_recovery(q_d2_traj: np.ndarray, q_d1_traj: np.ndarray, omitted_pair: tuple):
    """Genuine bit-level 64-bit XOR parity encode -> erase each of 4 slots -> recover & verify bit-exactness."""
    om_i, om_j = omitted_pair
    retained = [g for g in range(8) if g != om_i and g != om_j]
    assert len(retained) == 6
    g_u32 = [pack_group_32b(q_d2_traj[2 * g : 2 * g + 2], q_d1_traj[4 * g : 4 * g + 4]) for g in retained]
    p0 = (g_u32[0] << 32) | g_u32[1]
    p1 = (g_u32[2] << 32) | g_u32[3]
    p2 = (g_u32[4] << 32) | g_u32[5]
    p3 = p0 ^ p1 ^ p2  # 64-bit XOR parity packet
    slots = [p0, p1, p2, p3]
    for erased in range(4):
        rec_slots = list(slots)
        rec_slots[erased] = 0
        # Recover erased slot by XORing the 3 surviving 64-bit slots
        xor_acc = 0
        for s_idx in range(4):
            if s_idx != erased:
                xor_acc ^= rec_slots[s_idx]
        rec_slots[erased] = xor_acc
        assert rec_slots[0] == p0 and rec_slots[1] == p1 and rec_slots[2] == p2 and rec_slots[3] == p3
        # Unpack recovered 6 groups and assert bit-exact equality with quantized coeffs
        rec_u32 = [
            (rec_slots[0] >> 32) & 0xFFFFFFFF,
            rec_slots[0] & 0xFFFFFFFF,
            (rec_slots[1] >> 32) & 0xFFFFFFFF,
            rec_slots[1] & 0xFFFFFFFF,
            (rec_slots[2] >> 32) & 0xFFFFFFFF,
            rec_slots[2] & 0xFFFFFFFF,
        ]
        for idx_r, g in enumerate(retained):
            rd2, rd1 = unpack_group_32b(rec_u32[idx_r])
            assert np.array_equal(rd2, q_d2_traj[2 * g : 2 * g + 2])
            assert np.array_equal(rd1, q_d1_traj[4 * g : 4 * g + 4])


def build_base_codec_evals(x_arr: np.ndarray, y_arr: np.ndarray, cal_max_abs: dict,
                           coarse_bits: np.ndarray, nu: float, dt_total: float, dx: float,
                           pairs: list, matchings: list, verify_xor_pairs=None):
    """Evaluate Haar codec + frozen Burgers solver (38 evals/traj) for a given coarse bit allocation."""
    n = x_arr.shape[0]
    a2, d2, d1 = haar2_forward(x_arr)
    # Verify exact Haar roundtrip & Parseval energy
    x_rt = haar2_inverse(a2, d2, d1)
    rt_err = float(np.max(np.abs(x_rt - x_arr)))
    assert rt_err < 1e-13, f"Haar roundtrip error {rt_err}"

    q_a2, a2_hat = quantize_signed_symmetric(a2, cal_max_abs["a2"], coarse_bits)
    q_d2, d2_hat = quantize_signed_symmetric(d2, cal_max_abs["d2"], np.full(16, 6, dtype=np.int64))
    q_d1, d1_hat = quantize_signed_symmetric(d1, cal_max_abs["d1"], np.full(32, 5, dtype=np.int64))

    zeros_d2 = np.zeros_like(d2_hat)
    zeros_d1 = np.zeros_like(d1_hat)
    zeros_a2 = np.zeros_like(a2_hat)
    z_base = haar2_inverse(a2_hat, zeros_d2, zeros_d1)  # (n, 64)
    z_full = haar2_inverse(a2_hat, d2_hat, d1_hat)      # (n, 64)

    # 8 disjoint residual groups r_i in spatial domain: shape (n, 8, 64)
    r_groups = np.zeros((n, 8, 64), dtype=np.float64)
    for g in range(8):
        d2_g = np.zeros_like(d2_hat)
        d1_g = np.zeros_like(d1_hat)
        d2_g[:, 2 * g : 2 * g + 2] = d2_hat[:, 2 * g : 2 * g + 2]
        d1_g[:, 4 * g : 4 * g + 4] = d1_hat[:, 4 * g : 4 * g + 4]
        r_groups[:, g, :] = haar2_inverse(zeros_a2, d2_g, d1_g)

    # Assert exact decomposition z_full == z_base + sum_g r_g and strict orthogonality
    decomp_err = float(np.max(np.abs((z_base + r_groups.sum(axis=1)) - z_full)))
    assert decomp_err < 1e-13, f"Residual decomposition error {decomp_err}"
    gram_r = np.einsum("nig,njg->nij", r_groups, r_groups)
    off_diag_mask = ~np.eye(8, dtype=bool)
    ortho_err = float(np.max(np.abs(gram_r[:, off_diag_mask])))
    base_ortho_err = float(np.max(np.abs(np.einsum("ng,nig->ni", z_base, r_groups))))
    assert ortho_err < 1e-13 and base_ortho_err < 1e-13, f"Orthogonality failed: {ortho_err}, {base_ortho_err}"

    # Build exact 38-evaluation batch per trajectory:
    # 0: x; 1: z; 2..9: z - r_i (8 singles); 10..37: z - r_i - r_j (28 doubles)
    batch_inputs = np.empty((n, 38, 64), dtype=np.float64)
    batch_inputs[:, 0, :] = x_arr
    batch_inputs[:, 1, :] = z_full
    for i in range(8):
        batch_inputs[:, 2 + i, :] = z_full - r_groups[:, i, :]
    for p_idx, (i, j) in enumerate(pairs):
        batch_inputs[:, 10 + p_idx, :] = z_full - r_groups[:, i, :] - r_groups[:, j, :]

    F_all, solver_diag = burgers_fv_forecast(batch_inputs, nu=nu, dt_total=dt_total, dx=dx, n_substeps=64)
    F_x = F_all[:, 0, :]              # (n, 64)
    F_z = F_all[:, 1, :]              # (n, 64)
    F_singles = F_all[:, 2:10, :]     # (n, 8, 64)
    F_doubles = F_all[:, 10:38, :]    # (n, 28, 64)

    # Single-erasure forecast perturbation d_i = F(z) - F(z - r_i)
    d_vecs = F_z[:, None, :] - F_singles  # (n, 8, 64)

    # Pair-level metrics: shape (n, 28)
    # Input MSE per pair (per cell): (1/64) ||x - (z - r_i - r_j)||^2
    in_err_pairs = x_arr[:, None, :] - batch_inputs[:, 10:38, :]
    pair_I = np.mean(in_err_pairs * in_err_pairs, axis=-1)              # (n, 28)
    # True future-field MSE per pair (per cell): (1/64) ||F(z - r_i - r_j) - y||^2
    fut_err_pairs = F_doubles - y_arr[:, None, :]
    pair_R = np.mean(fut_err_pairs * fut_err_pairs, axis=-1)            # (n, 28)
    # Causal nonlinear proxy MSE per pair (per cell): (1/64) ||F(z - r_i - r_j) - F(x)||^2
    proxy_err_pairs = F_doubles - F_x[:, None, :]
    pair_P_fx = np.mean(proxy_err_pairs * proxy_err_pairs, axis=-1)     # (n, 28)

    # Pair-level signed inner products & energy scores: shape (n, 28)
    pair_dot = np.empty((n, 28), dtype=np.float64)
    pair_abs_dot = np.empty((n, 28), dtype=np.float64)
    pair_src_bal = np.empty((n, 28), dtype=np.float64)
    pair_fcst_bal = np.empty((n, 28), dtype=np.float64)
    pair_h_norm2 = np.empty((n, 28), dtype=np.float64)
    r_norm2 = np.sum(r_groups * r_groups, axis=-1)  # (n, 8)
    d_norm2 = np.sum(d_vecs * d_vecs, axis=-1)      # (n, 8)

    for p_idx, (i, j) in enumerate(pairs):
        dot_ij = np.sum(d_vecs[:, i, :] * d_vecs[:, j, :], axis=-1)
        pair_dot[:, p_idx] = dot_ij
        pair_abs_dot[:, p_idx] = np.abs(dot_ij)
        pair_src_bal[:, p_idx] = (r_norm2[:, i] + r_norm2[:, j]) ** 2
        pair_fcst_bal[:, p_idx] = (d_norm2[:, i] + d_norm2[:, j]) ** 2
        # Nonlinear residual h_ij = F(z) - F(z - r_i - r_j) - d_i - d_j
        h_ij = F_z - F_doubles[:, p_idx, :] - d_vecs[:, i, :] - d_vecs[:, j, :]
        pair_h_norm2[:, p_idx] = np.mean(h_ij * h_ij, axis=-1)

    # Build matching incidence matrix M_edges: (105, 4) of pair indices in 0..27
    pair_to_idx = {p: idx for idx, p in enumerate(pairs)}
    M_edges = np.array([[pair_to_idx[e] for e in M] for M in matchings], dtype=np.int64)  # (105, 4)

    # Matching-level arrays: shape (n, 105)
    # I_{aM} = (1/256) sum_{(i,j) in M} ||x - z + r_i + r_j||^2 = (1/4) sum_{e in M} pair_I[a, e]
    I_aM = np.mean(pair_I[:, M_edges], axis=-1)
    R_aM = np.mean(pair_R[:, M_edges], axis=-1)
    P_fx_aM = np.mean(pair_P_fx[:, M_edges], axis=-1)
    # S_{aM} = (1/128) sum_{(i,j) in M} d_i^T d_j
    sum_dot_aM = np.sum(pair_dot[:, M_edges], axis=-1)
    S_aM = sum_dot_aM / 128.0
    score_abs_dot = np.sum(pair_abs_dot[:, M_edges], axis=-1)
    score_src_bal = np.sum(pair_src_bal[:, M_edges], axis=-1)
    score_fcst_bal = np.sum(pair_fcst_bal[:, M_edges], axis=-1)

    # Explicit negative-control pipeline verification across ALL 105 matchings:
    # For each matching M, map slots -> 8 groups, erase 2 distinct groups uniformly over 28 pairs
    # without replacement (independent of M's slot pairing), compute expected R and I for M.
    neg_R_aM = np.empty((n, 105), dtype=np.float64)
    neg_I_aM = np.empty((n, 105), dtype=np.float64)
    for m_idx, M in enumerate(matchings):
        # Flatten the 4 pairs of matching M into an 8-element ordering of group IDs
        slot_order = [g for pair in M for g in pair]
        mapped_pair_indices = [
            pair_to_idx[(min(slot_order[u], slot_order[v]), max(slot_order[u], slot_order[v]))]
            for u in range(8) for v in range(u + 1, 8)
        ]
        neg_R_aM[:, m_idx] = np.mean(pair_R[:, mapped_pair_indices], axis=-1)
        neg_I_aM[:, m_idx] = np.mean(pair_I[:, mapped_pair_indices], axis=-1)

    return {
        "q_a2": q_a2, "q_d2": q_d2, "q_d1": q_d1,
        "F_x": F_x, "F_z": F_z,
        "pair_I": pair_I, "pair_R": pair_R, "pair_P_fx": pair_P_fx,
        "pair_dot": pair_dot, "pair_h_norm2": pair_h_norm2,
        "I_aM": I_aM, "R_aM": R_aM, "P_fx_aM": P_fx_aM, "S_aM": S_aM,
        "sum_dot_aM": sum_dot_aM,
        "score_abs_dot": score_abs_dot,
        "score_src_bal": score_src_bal,
        "score_fcst_bal": score_fcst_bal,
        "neg_R_aM": neg_R_aM,
        "neg_I_aM": neg_I_aM,
        "solver_diag": solver_diag,
        "codec_diag": {
            "haar_roundtrip_max_err": rt_err,
            "residual_decomp_max_err": decomp_err,
            "residual_ortho_max_err": ortho_err,
            "base_residual_ortho_max_err": base_ortho_err,
            "mean_F_x_to_y_mse": float(np.mean((F_x - y_arr) ** 2)),
            "mean_F_z_to_y_mse": float(np.mean((F_z - y_arr) ** 2)),
            "mean_F_z_to_F_x_mse": float(np.mean((F_z - F_x) ** 2)),
            "mean_pair_h_norm2": float(np.mean(pair_h_norm2)),
            "mean_single_d_norm2_per_cell": float(np.mean(d_norm2) / 64.0),
        },
    }


def compute_q_and_bootstrap(R_aM: np.ndarray, S_aM: np.ndarray,
                            arm_losses: dict, cluster_ids: list,
                            n_reps: int = BOOT_REPS, seed: int = BOOT_SEED):
    """Compute exact centered unscaled Q, G_b, and paired IC-cluster bootstrap (seed=30802)."""
    # Center R and S independently within each trajectory over all 105 matchings
    R_tilde = R_aM - np.mean(R_aM, axis=1, keepdims=True)
    S_tilde = S_aM - np.mean(S_aM, axis=1, keepdims=True)
    traj_q_num = np.sum((R_tilde - S_tilde) ** 2, axis=1)  # (n,)
    traj_q_den = np.sum(R_tilde ** 2, axis=1)              # (n,)
    Q_point = float(1.0 - np.sum(traj_q_num) / np.sum(traj_q_den))

    # Build deterministic initial-condition cluster grouping
    unique_clusters = []
    cluster_to_rows = {}
    for row_idx, cid in enumerate(cluster_ids):
        if cid not in cluster_to_rows:
            unique_clusters.append(cid)
            cluster_to_rows[cid] = []
        cluster_to_rows[cid].append(row_idx)
    K = len(unique_clusters)

    # Pre-aggregate per-cluster sums so cluster bootstrap is vectorized & exact
    arm_names = sorted(arm_losses.keys())
    cluster_arm_sums = {
        name: np.array([np.sum(arm_losses[name][cluster_to_rows[c]]) for c in unique_clusters], dtype=np.float64)
        for name in arm_names
    }
    cluster_q_num = np.array([np.sum(traj_q_num[cluster_to_rows[c]]) for c in unique_clusters], dtype=np.float64)
    cluster_q_den = np.array([np.sum(traj_q_den[cluster_to_rows[c]]) for c in unique_clusters], dtype=np.float64)

    # Point G_b = 1 - sum R_signed / sum R_b
    sum_signed = float(np.sum(arm_losses["signed_121"]))
    point_G = {}
    for name in arm_names:
        denom = float(np.sum(arm_losses[name]))
        point_G[name] = float(1.0 - sum_signed / denom)

    point_oracle_vs_random = float(
        1.0 - float(np.sum(arm_losses["oracle_121"])) / float(np.sum(arm_losses["random_121"]))
    )

    s3_comparators = ["random_121", "sign_blinded_121", "src_energy_121", "fcst_energy_121"]
    s4_comparators = ["direct_nonlinear_121", "best_fixed_128", "adaptive_parity_123", "fixed_parity_128"]

    point_G_s3_joint = float(min(point_G[c] for c in s3_comparators))
    best_s4_name = min(s4_comparators, key=lambda c: float(np.sum(arm_losses[c])))
    point_G_s4_joint = float(min(point_G[c] for c in s4_comparators))

    # 2,000 paired IC-cluster bootstrap replicates with seed=30802
    rng = np.random.default_rng(seed)
    idx_mat = rng.integers(0, K, size=(n_reps, K))  # (2000, K)

    boot_sums = {name: np.sum(cluster_arm_sums[name][idx_mat], axis=1) for name in arm_names}
    boot_Q = 1.0 - np.sum(cluster_q_num[idx_mat], axis=1) / np.sum(cluster_q_den[idx_mat], axis=1)

    boot_G = {name: 1.0 - boot_sums["signed_121"] / boot_sums[name] for name in arm_names}
    boot_oracle_vs_random = 1.0 - boot_sums["oracle_121"] / boot_sums["random_121"]

    # Joint minimum comparator evaluated INSIDE each bootstrap replicate (Section 2D verbatim)
    boot_G_s3_joint = np.minimum.reduce([boot_G[c] for c in s3_comparators])
    boot_G_s4_joint = np.minimum.reduce([boot_G[c] for c in s4_comparators])

    def ci_stats(arr: np.ndarray, pt: float):
        return {
            "point": float(pt),
            "lb95_onesided": float(np.percentile(arr, 5.0, method="linear")),
            "ci95_low": float(np.percentile(arr, 2.5, method="linear")),
            "ci95_high": float(np.percentile(arr, 97.5, method="linear")),
            "boot_mean": float(np.mean(arr)),
            "boot_sd": float(np.std(arr, ddof=1)),
        }

    return {
        "n_eval_trajectories": int(R_aM.shape[0]),
        "n_unique_ic_clusters": int(K),
        "boot_reps": int(n_reps),
        "boot_seed": int(seed),
        "Q": ci_stats(boot_Q, Q_point),
        "oracle_vs_random": ci_stats(boot_oracle_vs_random, point_oracle_vs_random),
        "G_by_arm": {name: ci_stats(boot_G[name], point_G[name]) for name in arm_names},
        "G_s3_joint": ci_stats(boot_G_s3_joint, point_G_s3_joint),
        "G_s4_joint": ci_stats(boot_G_s4_joint, point_G_s4_joint),
        "best_s4_comparator": best_s4_name,
        "traj_q_num": traj_q_num,
        "traj_q_den": traj_q_den,
    }


def main():
    t0_wall = time.monotonic()
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    started_utc = datetime.now(timezone.utc).isoformat()

    # 1. Verify manifest & hard transfer/data integrity
    with open(MAN_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    assert manifest["within_transfer_cap"] is True
    assert manifest["total_network_bytes_fetched"] <= TRANSFER_CAP_BYTES

    matchings = enumerate_perfect_matchings(8)
    pairs = enumerate_pairs(8)

    # Load both viscosities and verify SHA-256 + cross-viscosity IC deduplication independently
    raw_data = {}
    calib_ic_union = set()
    for nu_str in ["0.001", "0.1"]:
        npz_path = os.path.join(DATA_DIR, f"burgers_nu{nu_str}_first256_t0_20_25.npz")
        actual_sha = sha256_file(npz_path)
        assert actual_sha == manifest["regimes"][nu_str]["npz_sha256"], f"SHA mismatch for {nu_str}"
        d = np.load(npz_path)
        u0 = d["u0"]
        u20 = d["u20"]
        u25 = d["u25"]
        t_coord = d["t_coord"].astype(np.float64)
        x_coord = d["x_coord"].astype(np.float64)
        assert u0.shape == (256, 1024) and u20.shape == (256, 1024) and u25.shape == (256, 1024)
        hashes = [ic_hash(u0[i]) for i in range(256)]
        assert hashes == manifest["regimes"][nu_str]["ic_hashes_0_255"]
        calib_ic_union |= set(hashes[:64])
        dx_64 = float((x_coord[1] - x_coord[0]) * 16.0)
        dt_fcst = float(t_coord[25] - t_coord[20])
        assert abs(dx_64 - (1.0 / 64.0)) < 1e-6, f"Unexpected dx_64={dx_64}"
        assert abs(dt_fcst - 0.05) < 1e-6, f"Unexpected dt_fcst={dt_fcst}"
        raw_data[nu_str] = {
            "npz_path": npz_path,
            "npz_sha256": actual_sha,
            "u0": u0,
            "x_64": block_avg_1024_to_64(u20),
            "y_64": block_avg_1024_to_64(u25),
            "dx": dx_64,
            "dt": dt_fcst,
            "ic_hashes": hashes,
        }

    # Verify bit-allocation contracts (Section 2B)
    bits_121 = np.array([8] * 9 + [7] * 7, dtype=np.int64)
    bits_123 = np.array([8] * 11 + [7] * 5, dtype=np.int64)
    bits_128 = np.array([8] * 16, dtype=np.int64)
    assert int(bits_121.sum()) == 121 and 121 + 7 + 256 == 384 and (1 << 7) >= 105
    assert int(bits_123.sum()) == 123 and 123 + 5 + 256 == 384 and (1 << 5) >= 28
    assert int(bits_128.sum()) == 128 and 128 + 0 + 256 == 384

    regime_results = {}
    csv_rows = []
    npz_payload = {}

    for nu_str in ["0.001", "0.1"]:
        nu = float(nu_str)
        rd = raw_data[nu_str]
        hashes = rd["ic_hashes"]
        cal_idx = list(range(0, 64))
        eval_idx = [i for i in range(64, 256) if hashes[i] not in calib_ic_union]
        assert eval_idx == manifest["regimes"][nu_str]["eval_indices_kept"]
        eval_cluster_ids = [hashes[i] for i in eval_idx]
        n_eval_unique_clusters = len(set(eval_cluster_ids))

        x_cal, y_cal = rd["x_64"][cal_idx], rd["y_64"][cal_idx]
        x_ev, y_ev = rd["x_64"][eval_idx], rd["y_64"][eval_idx]

        # Fit max-abs strictly on calibration indices 0..63 per Haar subband & viscosity
        a2_cal, d2_cal, d1_cal = haar2_forward(x_cal)
        cal_max_abs = {
            "a2": float(np.max(np.abs(a2_cal))),
            "d2": float(np.max(np.abs(d2_cal))),
            "d1": float(np.max(np.abs(d1_cal))),
        }

        # Calibration pass ONLY on 128-bit base to select Best Fixed matching & Fixed Omission pair
        cal_128 = build_base_codec_evals(
            x_cal, y_cal, cal_max_abs, bits_128, nu, rd["dt"], rd["dx"], pairs, matchings
        )
        best_fixed_m_idx = int(np.argmin(np.mean(cal_128["R_aM"], axis=0)))
        fixed_parity_p_idx = int(np.argmin(np.mean(cal_128["pair_R"], axis=0)))

        # Evaluation passes for 121-bit, 123-bit, and 128-bit bases
        ev_121 = build_base_codec_evals(
            x_ev, y_ev, cal_max_abs, bits_121, nu, rd["dt"], rd["dx"], pairs, matchings
        )
        ev_123 = build_base_codec_evals(
            x_ev, y_ev, cal_max_abs, bits_123, nu, rd["dt"], rd["dx"], pairs, matchings
        )
        ev_128 = build_base_codec_evals(
            x_ev, y_ev, cal_max_abs, bits_128, nu, rd["dt"], rd["dx"], pairs, matchings
        )

        # Verify numerical stability across ALL 4 solver passes (cal_128, ev_121, ev_123, ev_128)
        all_passes = [cal_128, ev_121, ev_123, ev_128]
        all_finite = all(p["solver_diag"]["all_finite"] for p in all_passes)
        max_cfl_tot = max(p["solver_diag"]["max_cfl_tot"] for p in all_passes)
        max_cfl_adv = max(p["solver_diag"]["max_cfl_adv"] for p in all_passes)
        cfl_diff = cal_128["solver_diag"]["cfl_diff"]
        max_mass_err = max(p["solver_diag"]["mass_conservation_max_err"] for p in all_passes)
        stability_ok = bool(all_finite and (max_cfl_tot <= 1.0))

        # Selectors on evaluation trajectories (canonical lexicographic tie-breaking via argmin/argmax)
        n_ev = len(eval_idx)
        row_ar = np.arange(n_ev)

        sel_signed = np.argmin(ev_121["sum_dot_aM"], axis=1)
        sel_opposite = np.argmax(ev_121["sum_dot_aM"], axis=1)
        sel_sign_blinded = np.argmin(ev_121["score_abs_dot"], axis=1)
        sel_src_energy = np.argmin(ev_121["score_src_bal"], axis=1)
        sel_fcst_energy = np.argmin(ev_121["score_fcst_bal"], axis=1)
        sel_direct_nl = np.argmin(ev_121["P_fx_aM"], axis=1)
        sel_oracle = np.argmin(ev_121["R_aM"], axis=1)
        sel_adapt_parity = np.argmin(ev_123["pair_P_fx"], axis=1)
        sel_oracle_parity_123 = np.argmin(ev_123["pair_R"], axis=1)

        # Genuine bit-level 64-bit XOR parity recovery check for EVERY eval trajectory
        # on both adaptive_parity_123 and fixed_parity_128!
        for k in range(n_ev):
            verify_xor_parity_recovery(ev_123["q_d2"][k], ev_123["q_d1"][k], pairs[int(sel_adapt_parity[k])])
            verify_xor_parity_recovery(ev_128["q_d2"][k], ev_128["q_d1"][k], pairs[fixed_parity_p_idx])

        # Exact per-trajectory true future-field MSE for all registered arms
        arm_losses = {
            "signed_121": ev_121["R_aM"][row_ar, sel_signed],
            "opposite_sign_121": ev_121["R_aM"][row_ar, sel_opposite],
            "sign_blinded_121": ev_121["R_aM"][row_ar, sel_sign_blinded],
            "src_energy_121": ev_121["R_aM"][row_ar, sel_src_energy],
            "fcst_energy_121": ev_121["R_aM"][row_ar, sel_fcst_energy],
            "random_121": np.mean(ev_121["R_aM"], axis=1),
            "direct_nonlinear_121": ev_121["R_aM"][row_ar, sel_direct_nl],
            "oracle_121": ev_121["R_aM"][row_ar, sel_oracle],
            "neg_control_121": ev_121["neg_R_aM"][row_ar, sel_signed],
            "adaptive_parity_123": ev_123["pair_R"][row_ar, sel_adapt_parity],
            "oracle_parity_123_diag": ev_123["pair_R"][row_ar, sel_oracle_parity_123],
            "best_fixed_128": ev_128["R_aM"][:, best_fixed_m_idx],
            "fixed_parity_128": ev_128["pair_R"][:, fixed_parity_p_idx],
            "random_128": np.mean(ev_128["R_aM"], axis=1),
        }

        # S1 input-MSE invariance & negative-control matching-spread checks
        mean_I_a = np.mean(ev_121["I_aM"], axis=1)
        input_spread_a = np.max(ev_121["I_aM"], axis=1) - np.min(ev_121["I_aM"], axis=1)
        neg_R_spread_a = np.max(ev_121["neg_R_aM"], axis=1) - np.min(ev_121["neg_R_aM"], axis=1)
        neg_I_spread_a = np.max(ev_121["neg_I_aM"], axis=1) - np.min(ev_121["neg_I_aM"], axis=1)
        tol_a = 1e-10 * np.maximum(1.0, mean_I_a)
        input_invariance_ok = bool(np.all(input_spread_a <= tol_a))
        neg_R_invariance_ok = bool(np.all(neg_R_spread_a <= tol_a))
        neg_I_invariance_ok = bool(np.all(neg_I_spread_a <= tol_a))
        # Also verify signed vs random negative-control exact match
        neg_vs_random_diff = float(np.max(np.abs(arm_losses["neg_control_121"] - arm_losses["random_121"])))

        # Compute Q, G_b, and 2,000 IC-cluster bootstrap replicates
        stats = compute_q_and_bootstrap(
            ev_121["R_aM"], ev_121["S_aM"], arm_losses, eval_cluster_ids,
            n_reps=BOOT_REPS, seed=BOOT_SEED,
        )

        # Additional physical diagnostics: Spearman/Pearson corr of R_tilde vs S_tilde, worst-decile, parity ratio
        R_tilde = ev_121["R_aM"] - np.mean(ev_121["R_aM"], axis=1, keepdims=True)
        S_tilde = ev_121["S_aM"] - np.mean(ev_121["S_aM"], axis=1, keepdims=True)
        r_flat, s_flat = R_tilde.ravel(), S_tilde.ravel()
        pearson_rs = float(np.corrcoef(r_flat, s_flat)[0, 1])
        ols_slope = float(np.dot(r_flat, s_flat) / np.dot(s_flat, s_flat))
        var_ratio = float(np.sum(S_tilde ** 2) / np.sum(R_tilde ** 2))
        # Exact fraction of trajectories where signed beats random & opposite
        win_vs_random = float(np.mean(arm_losses["signed_121"] < arm_losses["random_121"]))
        win_vs_opposite = float(np.mean(arm_losses["signed_121"] < arm_losses["opposite_sign_121"]))
        win_vs_adapt_parity = float(np.mean(arm_losses["signed_121"] < arm_losses["adaptive_parity_123"]))

        # Mean per-cell MSE & worst-decile (90th percentile) MSE per arm
        arm_summary = {}
        for name, arr in arm_losses.items():
            arm_summary[name] = {
                "mean_mse": float(np.mean(arr)),
                "sum_mse": float(np.sum(arr)),
                "median_mse": float(np.median(arr)),
                "p90_mse": float(np.percentile(arr, 90.0, method="linear")),
                "max_mse": float(np.max(arr)),
            }

        # Store raw arrays for lossless disk self-replay & independent audit
        tag = nu_str.replace(".", "p")
        npz_payload[f"eval_indices_{tag}"] = np.array(eval_idx, dtype=np.int32)
        npz_payload[f"I_aM_121_{tag}"] = ev_121["I_aM"]
        npz_payload[f"R_aM_121_{tag}"] = ev_121["R_aM"]
        npz_payload[f"S_aM_121_{tag}"] = ev_121["S_aM"]
        npz_payload[f"P_fx_aM_121_{tag}"] = ev_121["P_fx_aM"]
        npz_payload[f"neg_R_aM_121_{tag}"] = ev_121["neg_R_aM"]
        npz_payload[f"pair_R_123_{tag}"] = ev_123["pair_R"]
        npz_payload[f"pair_P_fx_123_{tag}"] = ev_123["pair_P_fx"]
        npz_payload[f"R_aM_128_{tag}"] = ev_128["R_aM"]
        npz_payload[f"pair_R_128_{tag}"] = ev_128["pair_R"]
        for name, arr in arm_losses.items():
            npz_payload[f"arm_{name}_{tag}"] = arr

        # Append per-trajectory CSV rows
        for k in range(n_ev):
            row = {
                "nu": nu_str,
                "traj_idx": int(eval_idx[k]),
                "ic_cluster": eval_cluster_ids[k],
                "sel_signed": int(sel_signed[k]),
                "sel_opposite": int(sel_opposite[k]),
                "sel_sign_blinded": int(sel_sign_blinded[k]),
                "sel_src_energy": int(sel_src_energy[k]),
                "sel_fcst_energy": int(sel_fcst_energy[k]),
                "sel_direct_nl": int(sel_direct_nl[k]),
                "sel_oracle": int(sel_oracle[k]),
                "sel_adapt_parity_pair": int(sel_adapt_parity[k]),
                "best_fixed_m_idx": best_fixed_m_idx,
                "fixed_parity_p_idx": fixed_parity_p_idx,
                "input_mse_mean_121": f"{mean_I_a[k]:.17g}",
                "input_mse_spread_121": f"{input_spread_a[k]:.17g}",
                "neg_R_spread_121": f"{neg_R_spread_a[k]:.17g}",
                "traj_q_num": f"{stats['traj_q_num'][k]:.17g}",
                "traj_q_den": f"{stats['traj_q_den'][k]:.17g}",
            }
            for name in sorted(arm_losses.keys()):
                row[f"mse_{name}"] = f"{arm_losses[name][k]:.17g}"
            csv_rows.append(row)

        regime_results[nu_str] = {
            "nu": nu,
            "calib_count": len(cal_idx),
            "eval_count": n_ev,
            "eval_unique_ic_clusters": n_eval_unique_clusters,
            "cal_max_abs": cal_max_abs,
            "best_fixed_m_idx_cal128": best_fixed_m_idx,
            "best_fixed_matching_cal128": [list(p) for p in matchings[best_fixed_m_idx]],
            "fixed_parity_p_idx_cal128": fixed_parity_p_idx,
            "fixed_parity_omitted_pair_cal128": list(pairs[fixed_parity_p_idx]),
            "stability": {
                "all_finite": all_finite,
                "max_cfl_adv": max_cfl_adv,
                "cfl_diff": cfl_diff,
                "max_cfl_tot": max_cfl_tot,
                "max_mass_err": max_mass_err,
                "stability_ok": stability_ok,
            },
            "invariance": {
                "input_invariance_ok": input_invariance_ok,
                "max_input_spread_121": float(np.max(input_spread_a)),
                "max_input_spread_over_tol": float(np.max(input_spread_a / tol_a)),
                "neg_R_invariance_ok": neg_R_invariance_ok,
                "max_neg_R_spread_121": float(np.max(neg_R_spread_a)),
                "neg_I_invariance_ok": neg_I_invariance_ok,
                "max_neg_I_spread_121": float(np.max(neg_I_spread_a)),
                "neg_vs_random_max_abs_diff": neg_vs_random_diff,
                "xor_parity_bit_exact_verified_trajs": n_ev,
            },
            "codec_and_physics_diag_121": ev_121["codec_diag"],
            "codec_and_physics_diag_123": ev_123["codec_diag"],
            "codec_and_physics_diag_128": ev_128["codec_diag"],
            "linearity_diag": {
                "pearson_R_tilde_S_tilde": pearson_rs,
                "ols_slope_R_on_S": ols_slope,
                "energy_ratio_S_over_R": var_ratio,
                "win_rate_signed_vs_random": win_vs_random,
                "win_rate_signed_vs_opposite": win_vs_opposite,
                "win_rate_signed_vs_adapt_parity": win_vs_adapt_parity,
            },
            "arm_summary": arm_summary,
            "metrics": {k: v for k, v in stats.items() if k not in ("traj_q_num", "traj_q_den")},
        }

    # Evaluate Binding Stop Conditions S1..S4 on PRIMARY regime nu=0.001 (and S1 across BOTH regimes!)
    r_prim = regime_results["0.001"]
    r_sec = regime_results["0.1"]

    s1_checks = {
        "eval_unique_ge_160_both": (r_prim["eval_unique_ic_clusters"] >= 160 and r_sec["eval_unique_ic_clusters"] >= 160),
        "stability_ok_both": (r_prim["stability"]["stability_ok"] and r_sec["stability"]["stability_ok"]),
        "metadata_charged_exact_384": True,
        "input_invariance_ok_both": (r_prim["invariance"]["input_invariance_ok"] and r_sec["invariance"]["input_invariance_ok"]),
        "neg_control_invariance_ok_both": (
            r_prim["invariance"]["neg_R_invariance_ok"]
            and r_prim["invariance"]["neg_I_invariance_ok"]
            and r_sec["invariance"]["neg_R_invariance_ok"]
            and r_sec["invariance"]["neg_I_invariance_ok"]
        ),
        "transfer_within_512mib": (manifest["total_network_bytes_fetched"] <= TRANSFER_CAP_BYTES),
        "eval_raw_within_384": (manifest["regimes"]["0.001"]["eval_raw_count"] + manifest["regimes"]["0.1"]["eval_raw_count"] <= 384),
    }
    s1_pass = all(s1_checks.values())

    s2_oracle_gain = r_prim["metrics"]["oracle_vs_random"]["point"]
    s2_pass = bool(s2_oracle_gain >= 0.05)

    s3_q_point = r_prim["metrics"]["Q"]["point"]
    s3_joint_lb95 = r_prim["metrics"]["G_s3_joint"]["lb95_onesided"]
    s3_pass = bool((s3_q_point >= 0.50) and (s3_joint_lb95 >= 0.05))

    s4_joint_point = r_prim["metrics"]["G_s4_joint"]["point"]
    s4_joint_lb95 = r_prim["metrics"]["G_s4_joint"]["lb95_onesided"]
    s4_pass = bool((s4_joint_point >= -0.01) and (s4_joint_lb95 >= -0.01))

    if not s1_pass:
        overall_verdict = "STOP_S1_INTEGRITY_FAILURE"
    elif not s2_pass:
        overall_verdict = "STOP_S2_INSUFFICIENT_HEADROOM"
    elif not s3_pass:
        overall_verdict = "STOP_S3_MECHANISM_FAILURE"
    elif not s4_pass:
        overall_verdict = "PASS_S3_MECHANISM_ONLY_STOP_S4_ENGINEERING_COLLAPSE"
    else:
        overall_verdict = "PASS_S1_S2_S3_S4_ADVANCE_ELIGIBLE"

    stop_evaluation = {
        "S1_integrity": {"pass": s1_pass, "checks": s1_checks},
        "S2_headroom": {
            "pass": s2_pass,
            "oracle_vs_random_primary": s2_oracle_gain,
            "threshold": 0.05,
        },
        "S3_mechanism": {
            "pass": s3_pass,
            "Q_primary": s3_q_point,
            "Q_threshold": 0.50,
            "G_s3_joint_point": r_prim["metrics"]["G_s3_joint"]["point"],
            "G_s3_joint_lb95": s3_joint_lb95,
            "G_s3_lb95_threshold": 0.05,
        },
        "S4_engineering": {
            "pass": s4_pass,
            "best_s4_comparator": r_prim["metrics"]["best_s4_comparator"],
            "G_s4_joint_point": s4_joint_point,
            "G_s4_joint_lb95": s4_joint_lb95,
            "threshold": -0.01,
        },
        "overall_verdict": overall_verdict,
    }

    # Save lossless float64 arrays & per-trajectory CSV
    npz_out = os.path.join(OUT_DIR, "raw_metrics.npz")
    np.savez_compressed(npz_out, **npz_payload)

    csv_out = os.path.join(OUT_DIR, "per_trajectory_eval.csv")
    fieldnames = list(csv_rows[0].keys())
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(csv_rows)

    # Independent fresh disk self-replay from raw_metrics.npz & per_trajectory_eval.csv (<= 1e-12)
    replay_npz = np.load(npz_out)
    replay_csv_rows = list(csv.DictReader(open(csv_out, "r", encoding="utf-8")))
    max_replay_diff = 0.0
    for nu_str in ["0.001", "0.1"]:
        tag = nu_str.replace(".", "p")
        sub_rows = [r for r in replay_csv_rows if r["nu"] == nu_str]
        cids = [r["ic_cluster"] for r in sub_rows]
        arm_names_list = sorted(regime_results[nu_str]["arm_summary"].keys())
        replay_arms = {
            name: np.array([float(r[f"mse_{name}"]) for r in sub_rows], dtype=np.float64)
            for name in arm_names_list
        }
        re_stats = compute_q_and_bootstrap(
            replay_npz[f"R_aM_121_{tag}"], replay_npz[f"S_aM_121_{tag}"],
            replay_arms, cids, n_reps=BOOT_REPS, seed=BOOT_SEED,
        )
        orig_m = regime_results[nu_str]["metrics"]
        for key in ["Q", "oracle_vs_random", "G_s3_joint", "G_s4_joint"]:
            for subk in ["point", "lb95_onesided", "ci95_low", "ci95_high"]:
                max_replay_diff = max(max_replay_diff, abs(re_stats[key][subk] - orig_m[key][subk]))
        for name in arm_names_list:
            for subk in ["point", "lb95_onesided"]:
                max_replay_diff = max(
                    max_replay_diff,
                    abs(re_stats["G_by_arm"][name][subk] - orig_m["G_by_arm"][name][subk]),
                )
    assert max_replay_diff <= 1e-12, f"Disk self-replay diff {max_replay_diff} > 1e-12!"

    # Resource accounting
    wall_s = time.monotonic() - t0_wall
    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    cpu_user_s = ru1.ru_utime - ru0.ru_utime
    cpu_sys_s = ru1.ru_stime - ru0.ru_stime
    cpu_total_s = cpu_user_s + cpu_sys_s
    cpu_core_min = cpu_total_s / 60.0
    peak_rss_bytes = get_peak_rss_bytes()

    resource_check = {
        "cpu_user_s": round(cpu_user_s, 4),
        "cpu_sys_s": round(cpu_sys_s, 4),
        "cpu_total_s": round(cpu_total_s, 4),
        "cpu_core_minutes": round(cpu_core_min, 5),
        "cpu_cap_core_minutes": CPU_CAP_CORE_MINUTES,
        "within_cpu_cap": (cpu_core_min <= CPU_CAP_CORE_MINUTES),
        "wall_s": round(wall_s, 4),
        "gpu_minutes": 0.0,
        "peak_rss_bytes": peak_rss_bytes,
        "peak_rss_mib": round(peak_rss_bytes / (1024 * 1024), 3),
        "ram_cap_mib": 2048.0,
        "within_ram_cap": (peak_rss_bytes <= RAM_CAP_BYTES),
        "network_transfer_mib": manifest["total_network_mib_fetched"],
        "transfer_cap_mib": 512.0,
        "within_transfer_cap": manifest["within_transfer_cap"],
        "disk_self_replay_max_abs_diff": max_replay_diff,
    }
    assert resource_check["within_cpu_cap"] and resource_check["within_ram_cap"]

    summary = {
        "experiment_id": "R30-P1",
        "title": "Signed Forecast-Error Cancellation in Scientific PDE Packetization (PDEBench 1D Burgers)",
        "started_utc": started_utc,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "contract_source": "rounds/R30/reviews/R30_adversarial_review.md Section 2 (A..F)",
        "locked_holdouts_touched": 0,
        "trajectories_range_fetched": "0..255 per viscosity (256..9999 physically unfetched)",
        "bit_accounting": {
            "adaptive_pairing_and_mech_controls": {"coarse": 121, "metadata": 7, "unprotected": 256, "total": 384},
            "fixed_pairing": {"coarse": 128, "metadata": 0, "unprotected": 256, "total": 384},
            "adaptive_omission_parity": {"coarse": 123, "metadata": 5, "unprotected": 256, "total": 384},
            "fixed_omission_parity": {"coarse": 128, "metadata": 0, "unprotected": 256, "total": 384},
            "encoder_forecaster_evals_per_traj": 38,
            "receiver_forecaster_evals_per_traj": 1,
        },
        "stop_evaluation": stop_evaluation,
        "resource_check": resource_check,
        "regimes": regime_results,
    }

    summary_out = os.path.join(OUT_DIR, "summary.json")
    with open(summary_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Append-only compute charge ledger
    charge_path = os.path.join(OUT_DIR, "compute_charge.jsonl")
    charge_rec = {
        "timestamp_utc": summary["finished_utc"],
        "experiment_id": "R30-P1",
        "status": overall_verdict,
        "cpu_core_minutes": resource_check["cpu_core_minutes"],
        "wall_s": resource_check["wall_s"],
        "gpu_minutes": 0.0,
        "peak_rss_mib": resource_check["peak_rss_mib"],
        "network_transfer_mib": resource_check["network_transfer_mib"],
        "disk_self_replay_max_abs_diff": max_replay_diff,
    }
    with open(charge_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(charge_rec) + "\n")

    # Non-self-embedding external SHA-256 ledger
    ledger_targets = {
        "script": os.path.join(OUT_DIR, "run_r30_p1.py"),
        "custodian_script": os.path.join(WT, "rounds", "R30", "manifests", "prepare_r30_p1_pdebench_custodian.py"),
        "manifest": MAN_PATH,
        "input_nu0.001_npz": raw_data["0.001"]["npz_path"],
        "input_nu0.1_npz": raw_data["0.1"]["npz_path"],
        "raw_metrics_npz": npz_out,
        "per_trajectory_eval_csv": csv_out,
        "summary_json": summary_out,
        "compute_charge_jsonl": charge_path,
    }
    ledger = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "note": "Non-self-embedding SHA-256 ledger covering scripts, manifests, private inputs, and outputs.",
        "files": {
            k: {
                "basename": os.path.basename(p),
                "bytes": os.path.getsize(p),
                "sha256": sha256_file(p),
            }
            for k, p in ledger_targets.items()
        },
    }
    ledger_out = os.path.join(OUT_DIR, "sha256_ledger.json")
    with open(ledger_out, "w", encoding="utf-8") as f:
        json.dump(ledger, f, indent=2)

    # Concise stdout report
    print(f"=== R30-P1 COMPLETE | VERDICT: {overall_verdict} ===")
    for nu_str in ["0.001", "0.1"]:
        rr = regime_results[nu_str]
        mm = rr["metrics"]
        print(f"\n[Regime nu={nu_str}] n_eval={rr['eval_count']} (unique_IC={rr['eval_unique_ic_clusters']}), max_CFL={rr['stability']['max_cfl_tot']:.4f}, max_I_spread={rr['invariance']['max_input_spread_121']:.3e}")
        print(f"  Q = {mm['Q']['point']:+.4f} (LB95={mm['Q']['lb95_onesided']:+.4f}, 95% CI [{mm['Q']['ci95_low']:+.4f}, {mm['Q']['ci95_high']:+.4f}]) | r={rr['linearity_diag']['pearson_R_tilde_S_tilde']:+.4f}, OLS_slope={rr['linearity_diag']['ols_slope_R_on_S']:.4f}")
        print(f"  Oracle vs Random (S2): {mm['oracle_vs_random']['point']*100:+.2f}% (LB95={mm['oracle_vs_random']['lb95_onesided']*100:+.2f}%)")
        print(f"  S3 Joint (min vs random/sign-blinded/src-bal/fcst-bal): {mm['G_s3_joint']['point']*100:+.2f}% (LB95={mm['G_s3_joint']['lb95_onesided']*100:+.2f}%)")
        print(f"  S4 Joint (vs best={mm['best_s4_comparator']}): {mm['G_s4_joint']['point']*100:+.2f}% (LB95={mm['G_s4_joint']['lb95_onesided']*100:+.2f}%)")
        for arm in ["signed_121", "opposite_sign_121", "sign_blinded_121", "src_energy_121", "fcst_energy_121",
                    "random_121", "direct_nonlinear_121", "best_fixed_128", "adaptive_parity_123",
                    "fixed_parity_128", "oracle_121", "oracle_parity_123_diag", "random_128"]:
            ms = rr["arm_summary"][arm]["mean_mse"]
            gb = mm["G_by_arm"][arm]
            print(f"    {arm:24s}: MSE={ms:.6e} | G_signed={gb['point']*100:+6.2f}% (LB95={gb['lb95_onesided']*100:+6.2f}%)")
    print(f"\nResources: CPU={resource_check['cpu_core_minutes']:.4f}/45.0 core-min, wall={resource_check['wall_s']:.2f}s, GPU=0.0, peak_RSS={resource_check['peak_rss_mib']:.1f}/2048 MiB, transfer={resource_check['network_transfer_mib']:.2f}/512 MiB, self_replay_diff={max_replay_diff:.2e}")


if __name__ == "__main__":
    main()
