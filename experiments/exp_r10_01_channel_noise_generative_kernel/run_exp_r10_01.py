#!/usr/bin/env python3
"""EXP-R10-01: Physical Channel Noise as a Measure-Preserving Generative Innovation Kernel
vs Digital Index Bottleneck Under Full-Sequence Conditional Distribution Preservation.

Implements Round 10 Stage 4 pre-registered protocol Section 2 (R10_adversarial_review.md Section 4.8)
with 100% proactive closure of R9-F01..F08 via `experiments/r10_exact_stats.py`.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import betaincinv, logsumexp, roots_legendre

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.r10_exact_stats import (
    build_separated_uncertainty_ledger_r10,
    enforce_r10_pre_holdout_gate,
    exact_rational_argmin_r10,
    exact_weighted_signflip_test_r10,
    holm_bonferroni_family_r10,
    paired_bootstrap_r10,
    sha256_file,
    validate_frozen_schema_r10,
    verify_manifest_descriptor_r10,
    verify_seed_ledger_r10,
    write_lossless_csv_r10,
)

CERT_REL_PATH = "rounds/round10/audits/R10_split_verification_report.json"
OUT_DIR = REPO_ROOT / "rounds/round10/experiments/exp_r10_01_channel_noise_generative_kernel"
MANIFEST_DIR = REPO_ROOT / "rounds/round10/manifests"

REGISTERED_SEEDS_R10_01 = {
    "sc_u3_boot_hamming_gap": 20261229,
    "sc_u3_boot_raw_mse_rel": 20261230,
    "power235_u3_boot_hamming_gap": 20261231,
    "power235_u3_boot_raw_mse_rel": 20261232,
}

EXPECTED_SC_DESCRIPTOR = {
    "dataset_id": "DS-EXT-GOOGLE-SPEECH-COMMANDS-FULL-V002-U3",
    "unit_of_independence": "unique_human_speaker_id",
    "words_included": ["left", "right", "seven", "six"],
    "selection_rule": "lexicographically_first_valid_16khz_wav_per_speaker",
    "feature_definition": "3_equal_contiguous_windows_each_split_into_2_equal_halves_U_j=(E_j1-E_j2)/(E_j1+E_j2)",
    "split_seed_pcg64": 20261229,
    "n_fit": 855,
    "n_cal": 428,
    "n_val": 855,
}

EXPECTED_POWER_DESCRIPTOR = {
    "dataset_id": "DS-EXT-UCI-HOUSEHOLD-POWER-235",
    "unit_of_independence": "guard_banded_360min_6hour_power_waveform_block_id",
    "signal_column": "Global_active_power",
    "window_minutes": 360,
    "min_guard_band_minutes": 10080,
    "feature_definition": "3_equal_contiguous_windows_each_split_into_2_equal_halves_U_j=(E_j1-E_j2)/(E_j1+E_j2)",
    "n_fit": 1798,
    "n_cal": 899,
    "n_val": 1798,
}

TRACK_FROZEN_SCHEMA = {
    "type": "dict",
    "required": {
        "p_star": {"type": "number", "min_val": 0.17, "max_val": 0.18},
        "tau1": {"type": "number", "min_val": -1.0, "max_val": 1.0},
        "tau2": {"type": "array", "shape": (2,), "min_val": -1.0, "max_val": 1.0},
        "tau3": {"type": "array", "shape": (4,), "min_val": -1.0, "max_val": 1.0},
        "leaf_counts": {"type": "array", "shape": (8,), "dtype": "int", "int_range": (1, 100000)},
        "leaf_means": {"type": "array", "shape": (8, 3), "min_val": -1.0, "max_val": 1.0},
        "leaf_sq_norms": {"type": "array", "shape": (8,), "min_val": 0.0, "max_val": 3.0},
        "leaf_second_moments": {"type": "array", "shape": (8, 3, 3), "min_val": -1.0, "max_val": 1.0},
        "d2_best_index_map": {"type": "array", "shape": (8,), "dtype": "int", "int_range": (0, 1)},
        "d2_posterior_q": {"type": "array", "shape": (2, 8), "row_simplex": True},
        "d3_cond_means": {"type": "array", "shape": (2, 3), "min_val": -1.0, "max_val": 1.0},
        "d4_centroids": {"type": "array", "shape": (2, 3), "min_val": -1.0, "max_val": 1.0},
        "d5_cluster_means": {"type": "array", "shape": (2, 3), "min_val": -1.0, "max_val": 1.0},
        "d5_cluster_sq_norms": {"type": "array", "shape": (2,), "min_val": 0.0, "max_val": 3.0},
        "d5_cluster_second_moments": {"type": "array", "shape": (2, 3, 3), "min_val": -1.0, "max_val": 1.0},
        "d5_leaf_q": {"type": "array", "shape": (2, 8), "row_simplex": True},
        "d6_prior_leaf_q": {"type": "array", "shape": (8,), "row_simplex": True},
        "fit_points_u3": {"type": "array", "min_len": 100, "min_val": -1.0, "max_val": 1.0},
        "fit_leaf_ids": {"type": "array", "min_len": 100, "dtype": "int", "int_range": (0, 7)},
        "fit_d4_cluster_ids": {"type": "array", "min_len": 100, "dtype": "int", "int_range": (0, 1)},
    },
}

FROZEN_SCHEMA_R10_01 = {
    "type": "dict",
    "required": {
        "experiment_id": {"type": "string", "allowed": ["EXP-R10-01"]},
        "tracks": {
            "type": "dict",
            "exact_keys": ["sc_u3", "power235_u3"],
            "dict_of": TRACK_FROZEN_SCHEMA,
        },
    },
}

REQUIRED_GATES_R10_01 = [
    "g1_converse_and_gaussian_identities_exact",
    "g2_direct_joint_tv_ucb_le_010",
    "g3_generalized_converse_hamming_gap_lcb_ge_1pp",
    "g4_raw3d_rel_mse_reduction_martingale_lcb_ge_5pct",
    "g5_companion_power235_directional_and_tv_safe",
]


def h2_binary(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return float(-p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p))


def h2_inv(target: float) -> float:
    if target <= 0.0:
        return 0.0
    if target >= 1.0:
        return 0.5
    lo, hi = 0.0, 0.5
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if h2_binary(mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def hamming_3bit_matrix() -> np.ndarray:
    mat = np.zeros((8, 8), dtype=np.int64)
    for a in range(8):
        for b in range(8):
            xor = a ^ b
            mat[a, b] = ((xor >> 2) & 1) + ((xor >> 1) & 1) + (xor & 1)
    return mat


HAMMING_MAT = hamming_3bit_matrix()
HAMMING_NORM = HAMMING_MAT.astype(np.float64) / 3.0


def canonical_13_directions() -> np.ndarray:
    dirs: list[np.ndarray] = []
    for dx, dy, dz in itertools.product((-1, 0, 1), repeat=3):
        if dx == 0 and dy == 0 and dz == 0:
            continue
        first_nz = dx if dx != 0 else (dy if dy != 0 else dz)
        if first_nz < 0:
            continue
        v = np.array([dx, dy, dz], dtype=np.float64)
        dirs.append(v / float(np.linalg.norm(v)))
    assert len(dirs) == 13
    return np.vstack(dirs)


DIRS_13 = canonical_13_directions()


def exact_1d_w2_discrete(vals_a: np.ndarray, weights_a: np.ndarray, vals_b: np.ndarray, weights_b: np.ndarray) -> float:
    """Exact 1D Wasserstein-2 distance between two discrete 1D probability measures."""
    oa = np.argsort(vals_a, kind="mergesort")
    va = vals_a[oa]
    wa = weights_a[oa]
    ob = np.argsort(vals_b, kind="mergesort")
    vb = vals_b[ob]
    wb = weights_b[ob]

    mask_a = wa > 0.0
    va, wa = va[mask_a], wa[mask_a]
    wa = wa / float(wa.sum())
    mask_b = wb > 0.0
    vb, wb = vb[mask_b], wb[mask_b]
    wb = wb / float(wb.sum())

    ca = np.cumsum(wa)
    ca[-1] = 1.0
    cb = np.cumsum(wb)
    cb[-1] = 1.0

    grid = np.unique(np.concatenate(([0.0], ca, cb)))
    mids = 0.5 * (grid[:-1] + grid[1:])
    dw = grid[1:] - grid[:-1]
    ia = np.clip(np.searchsorted(ca, mids, side="right"), 0, len(va) - 1)
    ib = np.clip(np.searchsorted(cb, mids, side="right"), 0, len(vb) - 1)
    diff = va[ia] - vb[ib]
    return float(math.sqrt(max(0.0, float(np.sum(dw * diff * diff)))))


def exact_sliced_w2_13(
    eval_u3: np.ndarray,
    gen_points_u3: np.ndarray,
    gen_weights: np.ndarray,
) -> float:
    n_ev = eval_u3.shape[0]
    w_ev = np.full(n_ev, 1.0 / float(n_ev), dtype=np.float64)
    w2s = []
    for d in DIRS_13:
        pa = eval_u3 @ d
        pb = gen_points_u3 @ d
        w2s.append(exact_1d_w2_discrete(pa, w_ev, pb, gen_weights))
    return float(np.mean(w2s))


def verify_toy_and_converse_identities() -> dict[str, Any]:
    p_star = h2_inv(2.0 / 3.0)
    err_h2 = abs(h2_binary(p_star) - (2.0 / 3.0))
    d_direct = p_star
    d_index_unif = 2.0 * p_star * (1.0 - p_star)
    gap_binary = d_index_unif - d_direct

    # Section 4.4 majority-vote counterexample under relaxed unconditional uniformity
    # C^3 uniform, X^3 uniform independent: Z^3 = X^3 xor C^3 uniform; B = maj(Z^3); X_hat^3 = C^3 xor (B,B,B)
    uncond_counts = np.zeros(8, dtype=np.int64)
    tot_hd = 0
    for c in range(8):
        for x in range(8):
            z = x ^ c
            wt = ((z >> 2) & 1) + ((z >> 1) & 1) + (z & 1)
            b = 1 if wt >= 2 else 0
            bbb = 7 if b == 1 else 0
            xh = c ^ bbb
            uncond_counts[xh] += 1
            tot_hd += int(HAMMING_MAT[x, xh])
    d_maj_counter = tot_hd / float(64 * 3)
    uncond_tv = 0.5 * float(np.sum(np.abs(uncond_counts / 64.0 - 0.125)))

    # Section 4.6 continuous Gaussian converse at R = 1 bit/dim
    r_g = 1.0
    d_index_g = 2.0 * (2.0 ** (-2.0 * r_g))
    d_direct_g = 2.0 * (1.0 - math.sqrt(1.0 - 2.0 ** (-2.0 * r_g)))

    ok = (
        err_h2 <= 1e-13
        and abs(d_maj_counter - 0.25) <= 1e-15
        and uncond_tv <= 1e-15
        and d_maj_counter < d_index_unif
        and abs(d_index_g - 0.5) <= 1e-15
        and d_direct_g < d_index_g
    )
    return {
        "exact_ok": bool(ok),
        "p_star": p_star,
        "h2_p_star_abs_err": err_h2,
        "d_direct_binary": d_direct,
        "d_index_converse_uniform_binary": d_index_unif,
        "binary_gap_pp": gap_binary * 100.0,
        "unconditional_majority_counterexample_distortion": d_maj_counter,
        "unconditional_majority_tv_to_uniform": uncond_tv,
        "gaussian_R1_converse_lb": d_index_g,
        "gaussian_R1_direct_awgn": d_direct_g,
    }


def apply_median_tree(u3: np.ndarray, tau1: float, tau2: np.ndarray, tau3: np.ndarray) -> np.ndarray:
    """Section 4.8B: boundary equality assigned strictly to low group 0 (bit = 1 iff u > tau)."""
    b1 = (u3[:, 0] > tau1).astype(np.int64)
    b2 = (u3[:, 1] > tau2[b1]).astype(np.int64)
    idx12 = 2 * b1 + b2
    b3 = (u3[:, 2] > tau3[idx12]).astype(np.int64)
    return 4 * b1 + 2 * b2 + b3


def solve_global_3d_2means(fit_u3: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Finite-sample global 2-center VQ on raw 3D vectors via 2,048 Fibonacci-sphere hyperplane sweeps + Lloyd."""
    n = fit_u3.shape[0]
    # Build 2,048 Fibonacci sphere directions + 13 canonical directions
    idx = np.arange(2048, dtype=np.float64)
    phi = math.pi * (3.0 - math.sqrt(5.0))
    y = 1.0 - (idx / 2047.0) * 2.0
    radius = np.sqrt(np.maximum(0.0, 1.0 - y * y))
    theta = phi * idx
    fib_dirs = np.column_stack((np.cos(theta) * radius, y, np.sin(theta) * radius))
    all_dirs = np.vstack((DIRS_13, fib_dirs))

    tot_sum = fit_u3.sum(axis=0)
    tot_sq = float(np.sum(fit_u3 * fit_u3))

    top_candidates: list[tuple[float, np.ndarray, np.ndarray]] = []
    k_range = np.arange(1, n, dtype=np.float64)[:, None]
    nk_range = (n - np.arange(1, n, dtype=np.float64))[:, None]

    for d in all_dirs:
        proj = fit_u3 @ d
        order = np.argsort(proj, kind="mergesort")
        u_ord = fit_u3[order]
        csum = np.cumsum(u_ord, axis=0)[:-1]  # (n-1, 3)
        rsum = tot_sum[None, :] - csum
        # Minimizing SSE = tot_sq - ||csum||^2/k - ||rsum||^2/(n-k); tie-free when proj[k-1] < proj[k]
        strict_sep = proj[:-1] < (proj[1:] - 1e-15)
        if not np.any(strict_sep):
            continue
        gain = np.sum(csum * csum, axis=1) / k_range[:, 0] + np.sum(rsum * rsum, axis=1) / nk_range[:, 0]
        gain_valid = np.where(strict_sep, gain, -1.0)
        best_k_idx = int(np.argmax(gain_valid))
        sse = tot_sq - float(gain_valid[best_k_idx])
        k_cnt = best_k_idx + 1
        c0 = csum[best_k_idx] / float(k_cnt)
        c1 = rsum[best_k_idx] / float(n - k_cnt)
        top_candidates.append((sse, c0, c1))

    top_candidates.sort(key=lambda t: t[0])
    best_sse = float("inf")
    best_centroids: np.ndarray | None = None
    best_assign: np.ndarray | None = None

    for _, c0_init, c1_init in top_candidates[:64]:
        c0 = c0_init.copy()
        c1 = c1_init.copy()
        for _ in range(100):
            d0 = np.sum((fit_u3 - c0[None, :]) ** 2, axis=1)
            d1 = np.sum((fit_u3 - c1[None, :]) ** 2, axis=1)
            assign = (d1 < d0).astype(np.int64)
            if assign.sum() == 0 or assign.sum() == n:
                break
            new_c0 = fit_u3[assign == 0].mean(axis=0)
            new_c1 = fit_u3[assign == 1].mean(axis=0)
            if np.allclose(new_c0, c0, atol=1e-14, rtol=0.0) and np.allclose(new_c1, c1, atol=1e-14, rtol=0.0):
                c0, c1 = new_c0, new_c1
                break
            c0, c1 = new_c0, new_c1

        # Canonicalize c0 <= c1 lexicographically
        if tuple(c1.tolist()) < tuple(c0.tolist()):
            c0, c1 = c1, c0
        d0 = np.sum((fit_u3 - c0[None, :]) ** 2, axis=1)
        d1 = np.sum((fit_u3 - c1[None, :]) ** 2, axis=1)
        assign = (d1 < d0).astype(np.int64)
        if assign.sum() == 0 or assign.sum() == n:
            continue
        sse = float(np.sum(np.where(assign == 0, d0, d1)))
        cand_cents = np.vstack((c0, c1))
        if sse < best_sse - 1e-13:
            best_sse = sse
            best_centroids = cand_cents
            best_assign = assign
        elif abs(sse - best_sse) <= 1e-13 and best_centroids is not None:
            if tuple(cand_cents.ravel().tolist()) < tuple(best_centroids.ravel().tolist()):
                best_centroids = cand_cents
                best_assign = assign

    assert best_centroids is not None and best_assign is not None
    return best_centroids, best_assign


def fit_track_parameters(fit_u3: np.ndarray, p_star: float) -> dict[str, Any]:
    tau1 = float(np.median(fit_u3[:, 0]))
    b1 = (fit_u3[:, 0] > tau1).astype(np.int64)
    tau2 = np.array([float(np.median(fit_u3[b1 == v, 1])) for v in (0, 1)], dtype=np.float64)
    b2 = (fit_u3[:, 1] > tau2[b1]).astype(np.int64)
    idx12 = 2 * b1 + b2
    tau3 = np.array([float(np.median(fit_u3[idx12 == v, 2])) for v in range(4)], dtype=np.float64)
    leaf_ids = apply_median_tree(fit_u3, tau1, tau2, tau3)

    leaf_counts = np.bincount(leaf_ids, minlength=8)
    if int(leaf_counts.min()) <= 0:
        raise RuntimeError(f"Empty leaf in median whitening tree: {leaf_counts.tolist()}")

    leaf_means = np.zeros((8, 3), dtype=np.float64)
    leaf_sq_norms = np.zeros(8, dtype=np.float64)
    leaf_second = np.zeros((8, 3, 3), dtype=np.float64)
    for x in range(8):
        pts = fit_u3[leaf_ids == x]
        leaf_means[x] = pts.mean(axis=0)
        leaf_sq_norms[x] = float(np.mean(np.sum(pts * pts, axis=1)))
        leaf_second[x] = (pts.T @ pts) / float(pts.shape[0])

    # D2: Exact rational argmin over all 127 canonical non-trivial 1-bit index functions f: {0..7} -> {0,1} with f(0)=0
    counts_q = [int(c) for c in leaf_counts.tolist()]
    n_tot = sum(counts_q)
    candidates_f: list[tuple[int, ...]] = []
    for bits7 in itertools.product((0, 1), repeat=7):
        f_map = (0,) + bits7
        s1 = sum(counts_q[x] for x in range(8) if f_map[x] == 1)
        if 0 < s1 < n_tot:
            candidates_f.append(f_map)
    assert len(candidates_f) == 127

    def exact_d2_hamming_cost(f_map: tuple[int, ...]) -> Fraction:
        s0 = sum(counts_q[x] for x in range(8) if f_map[x] == 0)
        s1 = n_tot - s0
        num0 = sum(
            counts_q[x] * counts_q[xh] * int(HAMMING_MAT[x, xh])
            for x in range(8)
            if f_map[x] == 0
            for xh in range(8)
            if f_map[xh] == 0
        )
        num1 = sum(
            counts_q[x] * counts_q[xh] * int(HAMMING_MAT[x, xh])
            for x in range(8)
            if f_map[x] == 1
            for xh in range(8)
            if f_map[xh] == 1
        )
        return (Fraction(num0, s0) + Fraction(num1, s1)) / Fraction(3 * n_tot, 1)

    best_f, _ = exact_rational_argmin_r10(candidates_f, exact_d2_hamming_cost, lambda f: f)
    d2_q = np.zeros((2, 8), dtype=np.float64)
    d3_means = np.zeros((2, 3), dtype=np.float64)
    for m in (0, 1):
        mask_m = np.array([best_f[x] == m for x in leaf_ids], dtype=bool)
        c_m = np.bincount(leaf_ids[mask_m], minlength=8).astype(np.float64)
        d2_q[m] = c_m / float(c_m.sum())
        d3_means[m] = fit_u3[mask_m].mean(axis=0)

    # D4 & D5: Global 2-center VQ on raw 3D fit vectors
    d4_cents, d4_assign = solve_global_3d_2means(fit_u3)
    d5_means = np.zeros((2, 3), dtype=np.float64)
    d5_sq = np.zeros(2, dtype=np.float64)
    d5_sec = np.zeros((2, 3, 3), dtype=np.float64)
    d5_leaf_q = np.zeros((2, 8), dtype=np.float64)
    for m in (0, 1):
        pts_m = fit_u3[d4_assign == m]
        d5_means[m] = pts_m.mean(axis=0)
        d5_sq[m] = float(np.mean(np.sum(pts_m * pts_m, axis=1)))
        d5_sec[m] = (pts_m.T @ pts_m) / float(pts_m.shape[0])
        cm_leaf = np.bincount(leaf_ids[d4_assign == m], minlength=8).astype(np.float64)
        d5_leaf_q[m] = cm_leaf / float(cm_leaf.sum())

    d6_prior_q = leaf_counts.astype(np.float64) / float(n_tot)

    return {
        "p_star": float(p_star),
        "tau1": tau1,
        "tau2": tau2.tolist(),
        "tau3": tau3.tolist(),
        "leaf_counts": [int(c) for c in leaf_counts.tolist()],
        "leaf_means": leaf_means.tolist(),
        "leaf_sq_norms": leaf_sq_norms.tolist(),
        "leaf_second_moments": leaf_second.tolist(),
        "d2_best_index_map": [int(v) for v in best_f],
        "d2_posterior_q": d2_q.tolist(),
        "d3_cond_means": d3_means.tolist(),
        "d4_centroids": d4_cents.tolist(),
        "d5_cluster_means": d5_means.tolist(),
        "d5_cluster_sq_norms": d5_sq.tolist(),
        "d5_cluster_second_moments": d5_sec.tolist(),
        "d5_leaf_q": d5_leaf_q.tolist(),
        "d6_prior_leaf_q": d6_prior_q.tolist(),
        "fit_points_u3": fit_u3.tolist(),
        "fit_leaf_ids": [int(v) for v in leaf_ids.tolist()],
        "fit_d4_cluster_ids": [int(v) for v in d4_assign.tolist()],
    }


def bsc3_transition_matrix(p: float) -> np.ndarray:
    w = np.zeros((8, 8), dtype=np.float64)
    for x in range(8):
        for xh in range(8):
            d = int(HAMMING_MAT[x, xh])
            w[x, xh] = (p ** d) * ((1.0 - p) ** (3 - d))
    return w


def clopper_pearson_two_sided(k: int, n: int, alpha: float) -> tuple[float, float]:
    lo = 0.0 if k == 0 else float(betaincinv(k, n - k + 1, 0.5 * alpha))
    hi = 1.0 if k == n else float(betaincinv(k + 1, n - k, 1.0 - 0.5 * alpha))
    return lo, hi


def simplex_box_vertices(lows: np.ndarray, highs: np.ndarray) -> list[np.ndarray]:
    """Enumerate all extreme points of {p in Delta^7 : lows <= p <= highs} (at most 1 free coordinate)."""
    d = len(lows)
    verts: list[np.ndarray] = []
    for free_idx in range(d):
        others = [j for j in range(d) if j != free_idx]
        for bits in itertools.product((0, 1), repeat=d - 1):
            p = np.empty(d, dtype=np.float64)
            s_oth = 0.0
            for b, j in zip(bits, others):
                val = highs[j] if b == 1 else lows[j]
                p[j] = val
                s_oth += val
            rem = 1.0 - s_oth
            if lows[free_idx] - 1e-12 <= rem <= highs[free_idx] + 1e-12:
                p[free_idx] = min(highs[free_idx], max(lows[free_idx], rem))
                p /= float(p.sum())
                verts.append(p)
    if not verts:
        raise RuntimeError("Empty Bonferroni Clopper-Pearson simplex confidence domain!")
    return verts


def shannon_entropy_bits(p: np.ndarray) -> float:
    pos = p[p > 0.0]
    return float(-np.sum(pos * np.log2(pos)))


def min_entropy_in_tv_ball(p: np.ndarray, tau_tv: float) -> float:
    """Exact minimum Shannon entropy over {q in Delta^7 : 0.5 * ||p - q||_1 <= tau_tv} via Schur majorization."""
    q = np.sort(p)[::-1].copy()
    rem = min(float(tau_tv), 1.0 - float(q[0]))
    for idx in range(len(q) - 1, 0, -1):
        if rem <= 0.0:
            break
        take = min(rem, float(q[idx]))
        q[idx] -= take
        q[0] += take
        rem -= take
    return shannon_entropy_bits(q)


def exact_max_linear_on_simplex_box(c_vec: np.ndarray, lows: np.ndarray, highs: np.ndarray) -> float:
    """Exact max_{lows <= p <= highs, sum p = 1} c_vec^T p via greedy bounded knapsack."""
    p = lows.copy()
    rem = 1.0 - float(p.sum())
    order = np.argsort(-c_vec, kind="mergesort")
    for idx in order:
        if rem <= 0.0:
            break
        cap = float(highs[idx] - lows[idx])
        add = min(rem, cap)
        p[idx] += add
        rem -= add
    return float(np.dot(c_vec, p))


def certify_joint_distribution_and_converse(
    eval_leaf_counts: np.ndarray,
    w_bsc: np.ndarray,
    p_star: float,
    alpha_dist: float = 0.025,
) -> dict[str, Any]:
    """Section 4.8E-F exact simultaneous Bonferroni Clopper-Pearson polytope TV UCB & generalized converse."""
    n = int(eval_leaf_counts.sum())
    alpha_per_state = float(alpha_dist) / 8.0
    lows = np.zeros(8, dtype=np.float64)
    highs = np.zeros(8, dtype=np.float64)
    for x in range(8):
        lows[x], highs[x] = clopper_pearson_two_sided(int(eval_leaf_counts[x]), n, alpha_per_state)

    # Exact TV_UCB(D1) = max_{p in P} 0.5 * ||p - W^T p||_1 = max_{s in {-1,+1}^8} max_{p in P} 0.5 * ((I - W) s)^T p
    i_minus_w = np.eye(8, dtype=np.float64) - w_bsc
    tv_ucb_d1 = 0.0
    for signs in itertools.product((-1.0, 1.0), repeat=8):
        s_vec = np.array(signs, dtype=np.float64)
        c_vec = 0.5 * (i_minus_w @ s_vec)
        val = exact_max_linear_on_simplex_box(c_vec, lows, highs)
        if val > tv_ucb_d1:
            tv_ucb_d1 = val

    # Exact minimum H_X and minimum H_Y (over TV ball of radius tv_ucb_d1) across all extreme points of P
    verts = simplex_box_vertices(lows, highs)
    hx_lcb = min(shannon_entropy_bits(v) for v in verts)
    hy_lcb = min(min_entropy_in_tv_ball(v, tv_ucb_d1) for v in verts)

    def z_from_h(h_val: float) -> float:
        arg = max(0.0, (h_val - 1.0) / 3.0)
        p_eq = h2_inv(arg)
        return float((1.0 - 2.0 * p_eq) ** 2)

    zx = z_from_h(hx_lcb)
    zy = z_from_h(hy_lcb)
    d_index_generalized_lcb = 0.5 * (1.0 - math.sqrt(zx * zy))
    hamming_advantage_converse_lcb = d_index_generalized_lcb - float(p_star)

    return {
        "n_eval": n,
        "alpha_dist_total": alpha_dist,
        "bonferroni_per_state_alpha": alpha_per_state,
        "clopper_pearson_lows": lows.tolist(),
        "clopper_pearson_highs": highs.tolist(),
        "n_polytope_vertices_checked": len(verts),
        "d1_joint_tv_simultaneous_ucb975": tv_ucb_d1,
        "hx_simultaneous_lcb975_bits": hx_lcb,
        "hy_tv_ball_simultaneous_lcb975_bits": hy_lcb,
        "generalized_converse_d_index_lcb975": d_index_generalized_lcb,
        "generalized_converse_hamming_gap_lcb975": hamming_advantage_converse_lcb,
        "generalized_converse_hamming_gap_lcb975_pp": hamming_advantage_converse_lcb * 100.0,
    }


def exact_martingale_mixture_evalue(l_digital: np.ndarray, l_direct: np.ndarray, rho: float) -> tuple[float, float, float]:
    """Exact Section 4.8F Fubini martingale mixture E-value: E(rho) = int_0^1 prod_i (1 + lam * Z_i(rho)) d_lam."""
    z = ((1.0 - float(rho)) * l_digital - l_direct) / 12.0
    if float(z.min()) < -1.0 - 1e-12 or float(z.max()) > 1.0 + 1e-12:
        raise RuntimeError(f"Martingale increment Z_i out of [-1, 1]: [{z.min()}, {z.max()}]")
    z = np.clip(z, -1.0, 1.0)

    def quad_log_e(n_nodes: int) -> float:
        nodes, weights = roots_legendre(n_nodes)
        lams = 0.5 * (nodes + 1.0)  # [0, 1]
        w_half = 0.5 * weights
        # log prod_i (1 + lam * z_i)
        terms = np.log1p(lams[:, None] * z[None, :])
        log_prods = np.sum(terms, axis=1)
        return float(logsumexp(log_prods + np.log(w_half)))

    log_e256 = quad_log_e(256)
    log_e512 = quad_log_e(512)
    quad_diff = abs(log_e256 - log_e512)
    if quad_diff > 1e-10:
        raise RuntimeError(f"Gauss-Legendre quadrature mismatch: {quad_diff}")
    e_val = float(math.exp(min(700.0, log_e512)))
    p_markov = min(1.0, float(math.exp(-max(0.0, log_e512))))
    return e_val, log_e512, p_markov


def invert_martingale_relative_mse_lcb(
    l_digital: np.ndarray,
    l_direct: np.ndarray,
    target_log_e: float,
) -> float:
    lo, hi = -0.95, 0.95
    _, log_lo, _ = exact_martingale_mixture_evalue(l_digital, l_direct, lo)
    if log_lo < target_log_e:
        return lo
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        _, log_mid, _ = exact_martingale_mixture_evalue(l_digital, l_direct, mid)
        if log_mid >= target_log_e:
            lo = mid
        else:
            hi = mid
    return lo


def evaluate_track(
    *,
    track_name: str,
    records: list[dict[str, Any]],
    frozen_track: dict[str, Any],
    seed_hamming: int,
    seed_mse: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    p_star = float(frozen_track["p_star"])
    tau1 = float(frozen_track["tau1"])
    tau2 = np.asarray(frozen_track["tau2"], dtype=np.float64)
    tau3 = np.asarray(frozen_track["tau3"], dtype=np.float64)
    leaf_means = np.asarray(frozen_track["leaf_means"], dtype=np.float64)
    leaf_sq_norms = np.asarray(frozen_track["leaf_sq_norms"], dtype=np.float64)
    leaf_second = np.asarray(frozen_track["leaf_second_moments"], dtype=np.float64)

    d2_map = np.asarray(frozen_track["d2_best_index_map"], dtype=np.int64)
    d2_q = np.asarray(frozen_track["d2_posterior_q"], dtype=np.float64)
    d3_means = np.asarray(frozen_track["d3_cond_means"], dtype=np.float64)
    d4_cents = np.asarray(frozen_track["d4_centroids"], dtype=np.float64)
    d5_means = np.asarray(frozen_track["d5_cluster_means"], dtype=np.float64)
    d5_sq = np.asarray(frozen_track["d5_cluster_sq_norms"], dtype=np.float64)
    d5_sec = np.asarray(frozen_track["d5_cluster_second_moments"], dtype=np.float64)
    d5_leaf_q = np.asarray(frozen_track["d5_leaf_q"], dtype=np.float64)
    d6_prior_q = np.asarray(frozen_track["d6_prior_leaf_q"], dtype=np.float64)

    fit_pts = np.asarray(frozen_track["fit_points_u3"], dtype=np.float64)
    fit_leaf_ids = np.asarray(frozen_track["fit_leaf_ids"], dtype=np.int64)
    fit_d4_ids = np.asarray(frozen_track["fit_d4_cluster_ids"], dtype=np.int64)
    fit_leaf_counts = np.asarray(frozen_track["leaf_counts"], dtype=np.int64)
    fit_d4_counts = np.bincount(fit_d4_ids, minlength=2)

    u3 = np.array([r["u3"] for r in records], dtype=np.float64)
    n = u3.shape[0]
    x_true = apply_median_tree(u3, tau1, tau2, tau3)
    eval_leaf_counts = np.bincount(x_true, minlength=8)
    p_emp = eval_leaf_counts.astype(np.float64) / float(n)
    u_sq = np.sum(u3 * u3, axis=1)  # (n,)

    # Exact leaf MSE cost matrix for every sample i and leaf x_hat in {0..7}: ||u_i||^2 - 2 u_i^T mu_{x_hat} + s_{x_hat}
    leaf_mse_sum = u_sq[:, None] - 2.0 * (u3 @ leaf_means.T) + leaf_sq_norms[None, :]  # (n, 8) in [0, 12]

    w_bsc = bsc3_transition_matrix(p_star)

    # D7 (Section 4.5): Zero-error dual-subchannel no-CSI content protection leaves 1 noiseless bit (X_1 or X_2)
    # + 1 BSC(p_star) bit + 1 regenerated bit -> kernel averaging S=0 and S=1 equally:
    w_d7 = np.zeros((8, 8), dtype=np.float64)
    for x in range(8):
        x1, x2, _ = (x >> 2) & 1, (x >> 1) & 1, x & 1
        for xh in range(8):
            y1, y2, _ = (xh >> 2) & 1, (xh >> 1) & 1, xh & 1
            # State S=0: y1 == x1 noiseless, y2 ~ BSC(p_star)(x2), y3 ~ Bern(0.5)
            p_s0 = (1.0 if y1 == x1 else 0.0) * (p_star if y2 != x2 else (1.0 - p_star)) * 0.5
            # State S=1: y2 == x2 noiseless, y1 ~ BSC(p_star)(x1), y3 ~ Bern(0.5)
            p_s1 = (1.0 if y2 == x2 else 0.0) * (p_star if y1 != x1 else (1.0 - p_star)) * 0.5
            w_d7[x, xh] = 0.5 * (p_s0 + p_s1)

    # Per-sample kernels K(x_hat | i) of shape (n, 8)
    k_d1 = w_bsc[x_true]
    m_d2 = d2_map[x_true]
    k_d2 = d2_q[m_d2]

    d0_raw = np.sum((u3 - d4_cents[0][None, :]) ** 2, axis=1)
    d1_raw = np.sum((u3 - d4_cents[1][None, :]) ** 2, axis=1)
    g_d4 = (d1_raw < d0_raw).astype(np.int64)
    k_d5 = d5_leaf_q[g_d4]
    k_d6 = np.broadcast_to(d6_prior_q[None, :], (n, 8))
    k_d7 = w_d7[x_true]

    # Deterministic D3 & D4 induced whitened state & raw squared-error sum
    d3_pred_u = d3_means[m_d2]
    d3_leaf = apply_median_tree(d3_pred_u, tau1, tau2, tau3)
    k_d3 = np.eye(8, dtype=np.float64)[d3_leaf]

    d4_pred_u = d4_cents[g_d4]
    d4_leaf = apply_median_tree(d4_pred_u, tau1, tau2, tau3)
    k_d4 = np.eye(8, dtype=np.float64)[d4_leaf]

    # Per-sample Hamming losses in [0, 1]
    ham_row_true = HAMMING_NORM[x_true]  # (n, 8)
    h_d1 = np.sum(k_d1 * ham_row_true, axis=1)
    h_d2 = np.sum(k_d2 * ham_row_true, axis=1)
    h_d3 = np.sum(k_d3 * ham_row_true, axis=1)
    h_d4 = np.sum(k_d4 * ham_row_true, axis=1)
    h_d5 = np.sum(k_d5 * ham_row_true, axis=1)
    h_d6 = np.sum(k_d6 * ham_row_true, axis=1)
    h_d7 = np.sum(k_d7 * ham_row_true, axis=1)

    # Per-sample expected 3D squared error sums L_i in [0, 12]
    l_d1 = np.sum(k_d1 * leaf_mse_sum, axis=1)
    l_d2 = np.sum(k_d2 * leaf_mse_sum, axis=1)
    l_d3 = np.sum((u3 - d3_pred_u) ** 2, axis=1)
    l_d4 = np.sum((u3 - d4_pred_u) ** 2, axis=1)
    l_d5 = u_sq - 2.0 * np.sum(u3 * d5_means[g_d4], axis=1) + d5_sq[g_d4]
    l_d6 = np.sum(k_d6 * leaf_mse_sum, axis=1)
    l_d7 = np.sum(k_d7 * leaf_mse_sum, axis=1)

    # Empirical evaluation 3D covariance
    mu_eval = u3.mean(axis=0)
    cov_eval = ((u3 - mu_eval[None, :]).T @ (u3 - mu_eval[None, :])) / float(n)

    def summarize_leaf_mixture_method(k_mat: np.ndarray, h_vec: np.ndarray, l_vec: np.ndarray) -> dict[str, Any]:
        q_out = k_mat.mean(axis=0)
        tv = 0.5 * float(np.sum(np.abs(q_out - p_emp)))
        mu_out = q_out @ leaf_means
        sec_out = np.tensordot(q_out, leaf_second, axes=([0], [0]))
        cov_out = sec_out - np.outer(mu_out, mu_out)
        cov_frob = float(np.linalg.norm(cov_out - cov_eval, ord="fro"))
        # Exact fit-point weights for sliced W2
        pt_weights = q_out[fit_leaf_ids] / fit_leaf_counts[fit_leaf_ids].astype(np.float64)
        sw2 = exact_sliced_w2_13(u3, fit_pts, pt_weights)
        return {
            "hamming_distortion": float(h_vec.mean()),
            "raw3d_mse_sum": float(l_vec.mean()),
            "raw3d_mse_per_dim": float(l_vec.mean() / 3.0),
            "joint_8state_tv_empirical": tv,
            "output_8state_probs": q_out.tolist(),
            "cov_frobenius_diff": cov_frob,
            "sliced_w2_13dir": sw2,
        }

    def summarize_deterministic_2pt(
        k_mat: np.ndarray,
        h_vec: np.ndarray,
        l_vec: np.ndarray,
        assign_01: np.ndarray,
        pts_2x3: np.ndarray,
    ) -> dict[str, Any]:
        q_out = k_mat.mean(axis=0)
        tv = 0.5 * float(np.sum(np.abs(q_out - p_emp)))
        w2 = np.bincount(assign_01, minlength=2).astype(np.float64) / float(n)
        mu_out = w2 @ pts_2x3
        sec_out = w2[0] * np.outer(pts_2x3[0], pts_2x3[0]) + w2[1] * np.outer(pts_2x3[1], pts_2x3[1])
        cov_out = sec_out - np.outer(mu_out, mu_out)
        cov_frob = float(np.linalg.norm(cov_out - cov_eval, ord="fro"))
        sw2 = exact_sliced_w2_13(u3, pts_2x3, w2)
        return {
            "hamming_distortion": float(h_vec.mean()),
            "raw3d_mse_sum": float(l_vec.mean()),
            "raw3d_mse_per_dim": float(l_vec.mean() / 3.0),
            "joint_8state_tv_empirical": tv,
            "output_8state_probs": q_out.tolist(),
            "cov_frobenius_diff": cov_frob,
            "sliced_w2_13dir": sw2,
        }

    # D5 summary uses exact cluster second moments & fit cluster weights
    q_d5 = k_d5.mean(axis=0)
    tv_d5 = 0.5 * float(np.sum(np.abs(q_d5 - p_emp)))
    w_c_d5 = np.bincount(g_d4, minlength=2).astype(np.float64) / float(n)
    mu_d5 = w_c_d5 @ d5_means
    sec_d5 = w_c_d5[0] * d5_sec[0] + w_c_d5[1] * d5_sec[1]
    cov_d5 = sec_d5 - np.outer(mu_d5, mu_d5)
    cov_frob_d5 = float(np.linalg.norm(cov_d5 - cov_eval, ord="fro"))
    pt_w_d5 = w_c_d5[fit_d4_ids] / fit_d4_counts[fit_d4_ids].astype(np.float64)
    sw2_d5 = exact_sliced_w2_13(u3, fit_pts, pt_w_d5)

    methods = {
        "D1_Direct_BSC_Generative_Kernel": summarize_leaf_mixture_method(k_d1, h_d1, l_d1),
        "D2_Digital_1Bit_Hamming_PosteriorSampling": summarize_leaf_mixture_method(k_d2, h_d2, l_d2),
        "D3_Digital_1Bit_Deterministic_CondMean": summarize_deterministic_2pt(k_d3, h_d3, l_d3, m_d2, d3_means),
        "D4_Raw3D_Global2Means_Deterministic": summarize_deterministic_2pt(k_d4, h_d4, l_d4, g_d4, d4_cents),
        "D5_Raw3D_Global2Means_PosteriorResampling": {
            "hamming_distortion": float(h_d5.mean()),
            "raw3d_mse_sum": float(l_d5.mean()),
            "raw3d_mse_per_dim": float(l_d5.mean() / 3.0),
            "joint_8state_tv_empirical": tv_d5,
            "output_8state_probs": q_d5.tolist(),
            "cov_frobenius_diff": cov_frob_d5,
            "sliced_w2_13dir": sw2_d5,
        },
        "D6_Independent_Prior_Regeneration_0Bit": summarize_leaf_mixture_method(k_d6, h_d6, l_d6),
        "D7_Static_NoCSI_ContentProtection_Baseline": summarize_leaf_mixture_method(k_d7, h_d7, l_d7),
    }

    dist_cert = certify_joint_distribution_and_converse(eval_leaf_counts, w_bsc, p_star, alpha_dist=0.025)

    # Exact Fubini martingale mixture tests against BOTH D2 and D5 (Bonferroni alpha = 0.025 / 2 = 0.0125 -> E >= 80)
    target_log_e = math.log(80.0)
    e_d2_05, log_e_d2_05, p_d2_05 = exact_martingale_mixture_evalue(l_d2, l_d1, 0.05)
    e_d5_05, log_e_d5_05, p_d5_05 = exact_martingale_mixture_evalue(l_d5, l_d1, 0.05)
    _, _, p_d2_00 = exact_martingale_mixture_evalue(l_d2, l_d1, 0.00)
    _, _, p_d5_00 = exact_martingale_mixture_evalue(l_d5, l_d1, 0.00)
    rho_lcb_d2 = invert_martingale_relative_mse_lcb(l_d2, l_d1, target_log_e)
    rho_lcb_d5 = invert_martingale_relative_mse_lcb(l_d5, l_d1, target_log_e)
    simultaneous_rel_mse_lcb975 = min(rho_lcb_d2, rho_lcb_d5)

    best_digital_name = (
        "D2_Digital_1Bit_Hamming_PosteriorSampling"
        if float(l_d2.mean()) <= float(l_d5.mean())
        else "D5_Raw3D_Global2Means_PosteriorResampling"
    )
    l_best_dig = l_d2 if float(l_d2.mean()) <= float(l_d5.mean()) else l_d5
    rel_mse_reduction_point = float((l_best_dig.mean() - l_d1.mean()) / l_best_dig.mean())

    boot_ham_d2_minus_d1 = paired_bootstrap_r10(h_d2 - h_d1, seed=seed_hamming, num_boot=10000)
    boot_mse_best_minus_d1 = paired_bootstrap_r10((l_best_dig - l_d1) / 3.0, seed=seed_mse, num_boot=10000)
    sf_ham = exact_weighted_signflip_test_r10(h_d2 - h_d1, delta=0.01, scale_factor=1000, cap=1000)

    csv_rows: list[dict[str, Any]] = []
    for i, rec in enumerate(records):
        csv_rows.append(
            {
                "source_id": rec["source_id"],
                "split_role": rec["split_role"],
                "u1": float(u3[i, 0]),
                "u2": float(u3[i, 1]),
                "u3": float(u3[i, 2]),
                "whitened_state_x": int(x_true[i]),
                "d2_index_m": int(m_d2[i]),
                "d4_cluster_g": int(g_d4[i]),
                "ham_D1": float(h_d1[i]),
                "ham_D2": float(h_d2[i]),
                "ham_D3": float(h_d3[i]),
                "ham_D4": float(h_d4[i]),
                "ham_D5": float(h_d5[i]),
                "ham_D6": float(h_d6[i]),
                "ham_D7": float(h_d7[i]),
                "raw_mse_sum_D1": float(l_d1[i]),
                "raw_mse_sum_D2": float(l_d2[i]),
                "raw_mse_sum_D3": float(l_d3[i]),
                "raw_mse_sum_D4": float(l_d4[i]),
                "raw_mse_sum_D5": float(l_d5[i]),
                "raw_mse_sum_D6": float(l_d6[i]),
                "raw_mse_sum_D7": float(l_d7[i]),
            }
        )

    track_summary = {
        "track_name": track_name,
        "n_physical_units": n,
        "empirical_8state_counts": [int(c) for c in eval_leaf_counts.tolist()],
        "empirical_8state_probs": p_emp.tolist(),
        "methods": methods,
        "distribution_and_generalized_converse_certificate": dist_cert,
        "martingale_relative_mse_test": {
            "bonferroni_alpha_each": 0.0125,
            "required_evalue_threshold": 80.0,
            "required_log_evalue_threshold": target_log_e,
            "vs_D2_at_5pct": {
                "evalue": e_d2_05,
                "log_evalue": log_e_d2_05,
                "markov_p_at_5pct": p_d2_05,
                "markov_p_at_0pct": p_d2_00,
                "inverted_rel_mse_lcb975": rho_lcb_d2,
            },
            "vs_D5_at_5pct": {
                "evalue": e_d5_05,
                "log_evalue": log_e_d5_05,
                "markov_p_at_5pct": p_d5_05,
                "markov_p_at_0pct": p_d5_00,
                "inverted_rel_mse_lcb975": rho_lcb_d5,
            },
            "best_distribution_preserving_digital_competitor": best_digital_name,
            "relative_raw3d_mse_reduction_point": rel_mse_reduction_point,
            "simultaneous_rel_mse_reduction_lcb975": simultaneous_rel_mse_lcb975,
            "passes_5pct_simultaneous_gate": bool(min(log_e_d2_05, log_e_d5_05) >= target_log_e),
        },
        "paired_bootstrap_hamming_D2_minus_D1": boot_ham_d2_minus_d1,
        "paired_bootstrap_raw_mse_per_dim_BestDig_minus_D1": boot_mse_best_minus_d1,
        "exact_signflip_hamming_D2_minus_D1_gt_1pp": sf_ham,
    }
    return track_summary, csv_rows


def run_dev() -> dict[str, Any]:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sc_dev_path = MANIFEST_DIR / "sc_u3_dev.json"
    pow_dev_path = MANIFEST_DIR / "power235_u3_dev.json"
    cert_path = REPO_ROOT / CERT_REL_PATH

    sc_dev = json.loads(sc_dev_path.read_text(encoding="utf-8"))
    pow_dev = json.loads(pow_dev_path.read_text(encoding="utf-8"))
    cert = json.loads(cert_path.read_text(encoding="utf-8"))

    verify_manifest_descriptor_r10(sc_dev, EXPECTED_SC_DESCRIPTOR, dataset_label="sc_u3_dev")
    verify_manifest_descriptor_r10(pow_dev, EXPECTED_POWER_DESCRIPTOR, dataset_label="power235_u3_dev")
    verify_manifest_descriptor_r10(cert["descriptors"]["sc_u3"], EXPECTED_SC_DESCRIPTOR, dataset_label="cert.sc_u3")
    verify_manifest_descriptor_r10(
        cert["descriptors"]["power235_u3"], EXPECTED_POWER_DESCRIPTOR, dataset_label="cert.power235_u3"
    )

    used_seeds = {
        "sc_u3_boot_hamming_gap": 20261229,
        "sc_u3_boot_raw_mse_rel": 20261230,
        "power235_u3_boot_hamming_gap": 20261231,
        "power235_u3_boot_raw_mse_rel": 20261232,
    }
    seed_ledger = verify_seed_ledger_r10(REGISTERED_SEEDS_R10_01, used_seeds)

    toy_check = verify_toy_and_converse_identities()
    p_star = float(toy_check["p_star"])

    sc_fit_u3 = np.array([r["u3"] for r in sc_dev["fit"]], dtype=np.float64)
    pow_fit_u3 = np.array([r["u3"] for r in pow_dev["fit"]], dtype=np.float64)

    frozen_obj = {
        "experiment_id": "EXP-R10-01",
        "tracks": {
            "sc_u3": fit_track_parameters(sc_fit_u3, p_star),
            "power235_u3": fit_track_parameters(pow_fit_u3, p_star),
        },
    }
    validate_frozen_schema_r10(frozen_obj, FROZEN_SCHEMA_R10_01)
    frozen_path = OUT_DIR / "frozen_dev_params.json"
    frozen_path.write_text(json.dumps(frozen_obj, indent=2) + "\n", encoding="utf-8")
    frozen_sha = sha256_file(frozen_path)

    # Evaluate on cal (diagnostic check) and val (primary pre-registered endpoint)
    sc_cal_sum, _ = evaluate_track(
        track_name="sc_u3_cal",
        records=sc_dev["cal"],
        frozen_track=frozen_obj["tracks"]["sc_u3"],
        seed_hamming=seed_ledger["sc_u3_boot_hamming_gap"],
        seed_mse=seed_ledger["sc_u3_boot_raw_mse_rel"],
    )
    sc_val_sum, sc_val_rows = evaluate_track(
        track_name="sc_u3_val",
        records=sc_dev["val"],
        frozen_track=frozen_obj["tracks"]["sc_u3"],
        seed_hamming=seed_ledger["sc_u3_boot_hamming_gap"],
        seed_mse=seed_ledger["sc_u3_boot_raw_mse_rel"],
    )
    pow_val_sum, pow_val_rows = evaluate_track(
        track_name="power235_u3_val",
        records=pow_dev["val"],
        frozen_track=frozen_obj["tracks"]["power235_u3"],
        seed_hamming=seed_ledger["power235_u3_boot_hamming_gap"],
        seed_mse=seed_ledger["power235_u3_boot_raw_mse_rel"],
    )

    sc_csv_path = OUT_DIR / "per_source_metrics_sc_u3_dev.csv"
    pow_csv_path = OUT_DIR / "per_source_metrics_power235_u3_dev.csv"
    sc_csv_sha = write_lossless_csv_r10(sc_csv_path, sc_val_rows)
    pow_csv_sha = write_lossless_csv_r10(pow_csv_path, pow_val_rows)

    # Fit-level exact optimization bounds for separated uncertainty ledger (D2 exact 127 enumeration -> 0 gap)
    sc_fit_eval, _ = evaluate_track(
        track_name="sc_u3_fit",
        records=sc_dev["fit"],
        frozen_track=frozen_obj["tracks"]["sc_u3"],
        seed_hamming=seed_ledger["sc_u3_boot_hamming_gap"],
        seed_mse=seed_ledger["sc_u3_boot_raw_mse_rel"],
    )
    fit_d2_h = sc_fit_eval["methods"]["D2_Digital_1Bit_Hamming_PosteriorSampling"]["hamming_distortion"]
    fit_d1_h = sc_fit_eval["methods"]["D1_Direct_BSC_Generative_Kernel"]["hamming_distortion"]
    separated_ledger = build_separated_uncertainty_ledger_r10(
        train_best_static_dual_primal_bounds=(fit_d2_h, fit_d2_h),
        train_proposed_dual_primal_bounds=(fit_d1_h, fit_d1_h),
        val_frozen_delta_mean=sc_val_sum["paired_bootstrap_hamming_D2_minus_D1"]["mean"],
        val_bootstrap_ci95=(
            sc_val_sum["paired_bootstrap_hamming_D2_minus_D1"]["ci95_low"],
            sc_val_sum["paired_bootstrap_hamming_D2_minus_D1"]["ci95_high"],
        ),
        scale_to_pp=True,
    )

    dc_sc = sc_val_sum["distribution_and_generalized_converse_certificate"]
    mt_sc = sc_val_sum["martingale_relative_mse_test"]
    dc_pw = pow_val_sum["distribution_and_generalized_converse_certificate"]
    pw_m = pow_val_sum["methods"]

    gates = {
        "g1_converse_and_gaussian_identities_exact": bool(toy_check["exact_ok"]),
        "g2_direct_joint_tv_ucb_le_010": bool(dc_sc["d1_joint_tv_simultaneous_ucb975"] <= 0.10),
        "g3_generalized_converse_hamming_gap_lcb_ge_1pp": bool(
            dc_sc["generalized_converse_hamming_gap_lcb975"] >= 0.01
            and sc_val_sum["paired_bootstrap_hamming_D2_minus_D1"]["ci95_low"] >= 0.01
        ),
        "g4_raw3d_rel_mse_reduction_martingale_lcb_ge_5pct": bool(mt_sc["passes_5pct_simultaneous_gate"]),
        "g5_companion_power235_directional_and_tv_safe": bool(
            dc_pw["d1_joint_tv_simultaneous_ucb975"] <= 0.10
            and pw_m["D1_Direct_BSC_Generative_Kernel"]["hamming_distortion"]
            < pw_m["D2_Digital_1Bit_Hamming_PosteriorSampling"]["hamming_distortion"]
            and pw_m["D1_Direct_BSC_Generative_Kernel"]["raw3d_mse_sum"]
            < min(
                pw_m["D2_Digital_1Bit_Hamming_PosteriorSampling"]["raw3d_mse_sum"],
                pw_m["D5_Raw3D_Global2Means_PosteriorResampling"]["raw3d_mse_sum"],
            )
        ),
    }
    holdout_eligible = all(gates[k] for k in REQUIRED_GATES_R10_01)

    # Family p-value for step-down Holm check across Round 10 experiments (worst Markov p across D2/D5 at 5% MESI, scaled *2 for internal Bonferroni)
    family_p_one_sided = min(
        1.0,
        2.0
        * max(
            float(mt_sc["vs_D2_at_5pct"]["markov_p_at_5pct"]),
            float(mt_sc["vs_D5_at_5pct"]["markov_p_at_5pct"]),
        ),
    )

    summary = {
        "experiment_id": "EXP-R10-01",
        "split": "dev",
        "runtime_seconds": round(time.time() - t0, 3),
        "gpu_hours_used": 0.0,
        "seed_ledger": seed_ledger,
        "toy_and_converse_verification": toy_check,
        "sc_u3_cal_diagnostic": sc_cal_sum,
        "sc_u3_val_primary": sc_val_sum,
        "power235_u3_val_companion": pow_val_sum,
        "separated_uncertainty_ledger_hamming_pp": separated_ledger,
        "gates": gates,
        "holdout_eligible": holdout_eligible,
        "family_primary_p_one_sided": family_p_one_sided,
        "holm_single_preview": holm_bonferroni_family_r10({"EXP-R10-01": family_p_one_sided}, alpha_one_sided=0.025),
        "provenance": {
            "frozen_params_sha256": frozen_sha,
            "sc_u3_dev_manifest_sha256": sha256_file(sc_dev_path),
            "power235_u3_dev_manifest_sha256": sha256_file(pow_dev_path),
            "sc_u3_val_csv_sha256": sc_csv_sha,
            "power235_u3_val_csv_sha256": pow_csv_sha,
        },
    }
    sum_path = OUT_DIR / "summary_dev.json"
    sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "experiment_id": "EXP-R10-01",
                "split": "dev",
                "gates": gates,
                "holdout_eligible": holdout_eligible,
                "sc_d1_tv_ucb975": dc_sc["d1_joint_tv_simultaneous_ucb975"],
                "sc_converse_gap_lcb_pp": dc_sc["generalized_converse_hamming_gap_lcb975_pp"],
                "sc_rel_mse_point": mt_sc["relative_raw3d_mse_reduction_point"],
                "sc_rel_mse_lcb975": mt_sc["simultaneous_rel_mse_reduction_lcb975"],
                "pow_rel_mse_point": pow_val_sum["martingale_relative_mse_test"]["relative_raw3d_mse_reduction_point"],
            },
            indent=2,
        )
    )
    return summary


def run_confirm_holdout(
    *,
    expected_git_commit: str | None,
    expected_frozen_sha256: str | None,
    expected_sc_holdout_sha256: str | None,
    expected_power_holdout_sha256: str | None,
) -> dict[str, Any]:
    t0 = time.time()
    frozen_path = OUT_DIR / "frozen_dev_params.json"
    dev_sum_path = OUT_DIR / "summary_dev.json"
    peer_r10_02_sum = (
        REPO_ROOT / "rounds/round10/experiments/exp_r10_02_fwer_selective_field_display/summary_dev.json"
    )
    peers = {"EXP-R10-02": peer_r10_02_sum} if peer_r10_02_sum.is_file() else None

    gate_sc = enforce_r10_pre_holdout_gate(
        repo_root=REPO_ROOT,
        split="confirm_holdout",
        experiment_id="EXP-R10-01",
        cert_rel_path=CERT_REL_PATH,
        dev_summary_path=dev_sum_path,
        required_gate_keys=REQUIRED_GATES_R10_01,
        frozen_params_path=frozen_path,
        frozen_schema=FROZEN_SCHEMA_R10_01,
        dev_provenance_files={
            "sc_u3_dev_manifest_sha256": MANIFEST_DIR / "sc_u3_dev.json",
            "power235_u3_dev_manifest_sha256": MANIFEST_DIR / "power235_u3_dev.json",
            "sc_u3_val_csv_sha256": OUT_DIR / "per_source_metrics_sc_u3_dev.csv",
            "power235_u3_val_csv_sha256": OUT_DIR / "per_source_metrics_power235_u3_dev.csv",
        },
        dev_manifest_cert_keys={
            "sc_u3_dev_manifest_sha256": "sc_u3_dev",
            "power235_u3_dev_manifest_sha256": "power235_u3_dev",
        },
        consumption_lock_path=OUT_DIR / ".confirm_holdout_sc_u3_consumed.lock",
        shared_dataset_lock_path=MANIFEST_DIR / ".sc_u3_confirm_holdout_consumed.lock",
        holdout_manifest_path=MANIFEST_DIR / "sc_u3_confirm_holdout.json",
        anchor_key_in_cert="sc_u3_confirm_holdout",
        watched_rel_paths=[
            "rounds/round10/protocols/R10_S4_PREREGISTERED_PROTOCOL.md",
            "experiments/exp_r10_01_channel_noise_generative_kernel/run_exp_r10_01.py",
            "rounds/round10/experiments/exp_r10_01_channel_noise_generative_kernel/summary_dev.json",
            "rounds/round10/experiments/exp_r10_01_channel_noise_generative_kernel/frozen_dev_params.json",
            "rounds/round10/experiments/exp_r10_01_channel_noise_generative_kernel/per_source_metrics_sc_u3_dev.csv",
            "rounds/round10/experiments/exp_r10_01_channel_noise_generative_kernel/per_source_metrics_power235_u3_dev.csv",
        ],
        expected_git_commit=expected_git_commit,
        expected_frozen_sha256=expected_frozen_sha256,
        expected_holdout_manifest_sha256=expected_sc_holdout_sha256,
        family_p_extractor=lambda s: float(s["family_primary_p_one_sided"]),
        family_peer_dev_summaries=peers,
        alpha_one_sided=0.025,
    )

    gate_pow = enforce_r10_pre_holdout_gate(
        repo_root=REPO_ROOT,
        split="confirm_holdout",
        experiment_id="EXP-R10-01",
        cert_rel_path=CERT_REL_PATH,
        dev_summary_path=dev_sum_path,
        required_gate_keys=REQUIRED_GATES_R10_01,
        frozen_params_path=frozen_path,
        frozen_schema=FROZEN_SCHEMA_R10_01,
        dev_provenance_files={
            "sc_u3_dev_manifest_sha256": MANIFEST_DIR / "sc_u3_dev.json",
            "power235_u3_dev_manifest_sha256": MANIFEST_DIR / "power235_u3_dev.json",
            "sc_u3_val_csv_sha256": OUT_DIR / "per_source_metrics_sc_u3_dev.csv",
            "power235_u3_val_csv_sha256": OUT_DIR / "per_source_metrics_power235_u3_dev.csv",
        },
        dev_manifest_cert_keys={
            "sc_u3_dev_manifest_sha256": "sc_u3_dev",
            "power235_u3_dev_manifest_sha256": "power235_u3_dev",
        },
        consumption_lock_path=OUT_DIR / ".confirm_holdout_power235_u3_consumed.lock",
        shared_dataset_lock_path=MANIFEST_DIR / ".power235_u3_confirm_holdout_consumed.lock",
        holdout_manifest_path=MANIFEST_DIR / "power235_u3_confirm_holdout.json",
        anchor_key_in_cert="power235_u3_confirm_holdout",
        watched_rel_paths=[
            "rounds/round10/protocols/R10_S4_PREREGISTERED_PROTOCOL.md",
            "experiments/exp_r10_01_channel_noise_generative_kernel/run_exp_r10_01.py",
            "rounds/round10/experiments/exp_r10_01_channel_noise_generative_kernel/summary_dev.json",
            "rounds/round10/experiments/exp_r10_01_channel_noise_generative_kernel/frozen_dev_params.json",
        ],
        expected_git_commit=expected_git_commit,
        expected_frozen_sha256=expected_frozen_sha256,
        expected_holdout_manifest_sha256=expected_power_holdout_sha256,
        family_p_extractor=lambda s: float(s["family_primary_p_one_sided"]),
        family_peer_dev_summaries=peers,
        alpha_one_sided=0.025,
    )

    frozen_obj = json.loads(frozen_path.read_text(encoding="utf-8"))
    sc_hold = json.loads((MANIFEST_DIR / "sc_u3_confirm_holdout.json").read_text(encoding="utf-8"))
    pow_hold = json.loads((MANIFEST_DIR / "power235_u3_confirm_holdout.json").read_text(encoding="utf-8"))

    sc_hold_sum, sc_hold_rows = evaluate_track(
        track_name="sc_u3_confirm_holdout",
        records=sc_hold["confirm_holdout"],
        frozen_track=frozen_obj["tracks"]["sc_u3"],
        seed_hamming=REGISTERED_SEEDS_R10_01["sc_u3_boot_hamming_gap"],
        seed_mse=REGISTERED_SEEDS_R10_01["sc_u3_boot_raw_mse_rel"],
    )
    pow_hold_sum, pow_hold_rows = evaluate_track(
        track_name="power235_u3_confirm_holdout",
        records=pow_hold["confirm_holdout"],
        frozen_track=frozen_obj["tracks"]["power235_u3"],
        seed_hamming=REGISTERED_SEEDS_R10_01["power235_u3_boot_hamming_gap"],
        seed_mse=REGISTERED_SEEDS_R10_01["power235_u3_boot_raw_mse_rel"],
    )

    sc_csv_sha = write_lossless_csv_r10(OUT_DIR / "per_source_metrics_sc_u3_confirm_holdout.csv", sc_hold_rows)
    pow_csv_sha = write_lossless_csv_r10(OUT_DIR / "per_source_metrics_power235_u3_confirm_holdout.csv", pow_hold_rows)

    out = {
        "experiment_id": "EXP-R10-01",
        "split": "confirm_holdout",
        "runtime_seconds": round(time.time() - t0, 3),
        "gate_receipts": {"sc_u3": gate_sc, "power235_u3": gate_pow},
        "sc_u3_confirm_holdout": sc_hold_sum,
        "power235_u3_confirm_holdout": pow_hold_sum,
        "provenance": {
            "sc_u3_confirm_csv_sha256": sc_csv_sha,
            "power235_u3_confirm_csv_sha256": pow_csv_sha,
        },
    }
    (OUT_DIR / "summary_confirm_holdout.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"experiment_id": "EXP-R10-01", "split": "confirm_holdout", "done": True}, indent=2))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["dev", "confirm_holdout"], required=True)
    parser.add_argument("--expected-git-commit", default=None)
    parser.add_argument("--expected-frozen-sha256", default=None)
    parser.add_argument("--expected-holdout-manifest-sha256", default=None)
    parser.add_argument("--expected-companion-holdout-manifest-sha256", default=None)
    args = parser.parse_args()

    if args.mode == "dev":
        run_dev()
    else:
        run_confirm_holdout(
            expected_git_commit=args.expected_git_commit,
            expected_frozen_sha256=args.expected_frozen_sha256,
            expected_sc_holdout_sha256=args.expected_holdout_manifest_sha256,
            expected_power_holdout_sha256=args.expected_companion_holdout_manifest_sha256,
        )


if __name__ == "__main__":
    main()
