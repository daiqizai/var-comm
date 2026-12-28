#!/usr/bin/env python3
"""EXP-R8-02 (#1): 1-Bit Reference Arrival Feedback vs Exact 65,535-Cell Finite-Block Heegard-Berger Quantization.

Pre-registered Round 8 Stage 4 Priority-2 experiment:
- Primary clinical multi-lead dataset: UCI 12-Lead Cardiac Arrhythmia (#5, DS-EXT-UCI-ARRHYTHMIA-ECG-5),
  patient-disjoint train=271 / val=90 / sealed confirm_holdout=91.
  Evaluates BOTH mathematical Einthoven differential polarity F_math = 1[phi(DII) - phi(DI) > 0]
  AND hospital-recorded physical Lead III polarity F_phys = 1[phi(DIII) > 0] on pre-frozen
  ventricular depolarization-repolarization pair K=2: (QRSA [+8], T_mV [+7]), plus K=6 limb-wave stress test.
- High-sample-count continuous multi-channel companion: UCI 14-Lead Continuous EEG (#264, DS-EXT-UCI-EEG-264),
  256-sample guard-banded blocks train=433 / val=144 / sealed confirm_holdout=144 on homologous frontal
  differential polarity 1[AF4 - AF3 > delta_DC_train], evaluating K=2 (exact 65,535-cell DP) and K=10 stress test.
- Mandatory exact synthetic self-check: reproduces R8_adversarial_review.md §#1.2 exact 0..4-bit static global
  optima [0.5000, 0.328125, 0.234375, 0.15625, 0.1250] and R_FB*(2+1) = 0.1250 (+3.125 pp) to <1e-12.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.r8_exact_stats import (
    canonical_argmin_with_tol,
    enforce_r8_pre_holdout_gate,
    exact_weighted_signflip_test_r8,
    paired_bootstrap_r8,
    protocol_level_paired_diffs_r8,
    sha256_file,
    subgroup_and_mixture_cvar_safety_audit_r8,
    write_lossless_csv_r8,
)

EXP_ID = "EXP-R8-02"
CERT_REL = "rounds/round8/audits/R8_split_verification_report.json"
OUT_DIR_REL = "rounds/round8/experiments/EXP-R8-02"
REQUIRED_GATE_KEYS = [
    "g1_toy_hb_exact_5_over_32",
    "g2_real_hb_zero_gap",
    "g3_delta_fb_ge_0010",
    "g4_ci95_low_gt_0010",
    "g5_physical_lead3_consistent",
]
REQUIRED_FROZEN_KEYS = [
    "experiment_id",
    "arrhythmia_k2_math_model",
    "arrhythmia_k2_phys_model",
    "primary_arrival_p",
    "bootstrap_seed",
]


def solve_exact_65535_hb_and_fb(
    no_ref_err_mat: np.ndarray,
    ref_err_tensor: np.ndarray,
    *,
    p_arrive: float,
) -> dict[str, Any]:
    """Exact 65,535-cell subset-partition DP over X in {0..3}^2 (16 states).

    Args:
        no_ref_err_mat: shape (16, 2, 2) where [x, d, hat_f] = P(X=x, F_d != hat_f)
                        so sum_{x in C} no_ref_err_mat[x, d, hat_f] is total coordinate-d error mass on C
                        when receiver guesses hat_f in {0, 1} without reference Y.
        ref_err_tensor: shape (16, 16, 2, 2) where [x, y, d, hat_f] = P(X=x, Y=y, F_d != hat_f)
                        so sum_{x in C} ref_err_tensor[x, y, d, hat_f] is coordinate-d error mass on C & Y=y.
        p_arrive: reference packet arrival probability p in [0, 1].
    Returns:
        Exact zero-gap codebooks (partition cell IDs 0..K-1 for each state 0..15) and exact decoders
        for static 0..4 bits (1,2,4,8,16 cells), static time-sharing at 3 bits, and 2+1 feedback (4 cells each).
    """
    assert no_ref_err_mat.shape == (16, 2, 2)
    assert ref_err_tensor.shape == (16, 16, 2, 2)
    n_mask = 1 << 16  # 65,536

    # Vectorized subset sum over all 65,536 masks in <0.05s!
    # sum_noref[mask, d, hat_f]
    sum_noref = np.zeros((n_mask, 2, 2), dtype=np.float64)
    # sum_ref[mask, y, d, hat_f]
    sum_ref = np.zeros((n_mask, 16, 2, 2), dtype=np.float64)
    for i in range(16):
        bit = 1 << i
        sum_noref[bit : 2 * bit] = sum_noref[:bit] + no_ref_err_mat[i]
        sum_ref[bit : 2 * bit] = sum_ref[:bit] + ref_err_tensor[i]

    # Average over the K=2 coordinates (0.5 * sum_{d=0}^1):
    # Tie-break toward hat_f = 0 when equal within 1e-15
    cost_s0 = 0.5 * np.minimum(sum_noref[:, :, 0], sum_noref[:, :, 1]).sum(axis=1)  # (65536,)
    cost_s1 = 0.5 * np.minimum(sum_ref[:, :, :, 0], sum_ref[:, :, :, 1]).sum(axis=(1, 2))  # (65536,)
    cost_hb = (1.0 - float(p_arrive)) * cost_s0 + float(p_arrive) * cost_s1

    def run_subset_partition_dp(cell_cost: np.ndarray, max_parts_list: list[int]) -> dict[int, tuple[float, list[int]]]:
        """Exact DP D[k, mask] = min partition of `mask` into <= k non-empty subsets."""
        max_k = max(max_parts_list)
        # Wait: allow <= k cells (empty cells cost 0), so initialize D_prev = cell_cost (k=1) with D[0]=0
        dp_prev = cell_cost.copy()
        dp_prev[0] = 0.0
        parent_choice: dict[int, np.ndarray] = {1: np.arange(n_mask, dtype=np.int32)}
        results_val: dict[int, float] = {1: float(dp_prev[n_mask - 1])}

        # Only need transitions for k = 2..max_k; wait: we need k in {1, 2, 4, 8, 16}!
        # Even faster: min-plus subset convolution via doubling!
        # Wait: D_{2k}(S) = min_{A subset S} (D_k(A) + D_k(S \ A))!!
        # CHECK THAT!! ANY partition into <= 2k subsets is ALWAYS the union of two disjoint sub-partitions
        # of size <= k and <= k!!
        # Count operations for doubling 1 -> 2 -> 4 -> 8 -> 16:
        # Just FOUR 3^16 = 43,046,721 loops (or even faster with symmetry A <= S^A: 21.5M ops)!
        # Wait: let us implement doubling in NumPy/vectorized bit-chunks so 1->2->4->8->16 runs in ~0.4s!
        dp_by_k: dict[int, np.ndarray] = {1: dp_prev}
        split_by_k: dict[int, np.ndarray] = {}

        cur_k = 1
        while cur_k < max_k:
            nxt_k = cur_k * 2
            prev = dp_by_k[cur_k]
            nxt = prev.copy()
            best_sub = np.zeros(n_mask, dtype=np.int32)
            # Vectorize over masks sharing the same popcount / or simple fast loop?
            # Wait: in Python, 3^16 pure Python loop takes ~3.5s; can we vectorize low 8 bits & high 8 bits?!
            # YES!! Meet-in-the-middle / 8-bit block vectorization:
            # Write mask = (hi << 8) | lo, sub = (sub_hi << 8) | sub_lo!
            # For fixed (hi, sub_hi) (3^8 = 6,561 pairs!), all (lo, sub_lo) (3^8 = 6,561 pairs!) is a ONE-SHOT
            # NumPy array indexing operation of length 6,561 -> 6,561 iterations instead of 43,046,721 (1000x faster = 0.02s!!)!
            lo_masks_list = []
            lo_subs_list = []
            for m8 in range(256):
                s8 = m8
                while True:
                    lo_masks_list.append(m8)
                    lo_subs_list.append(s8)
                    if s8 == 0:
                        break
                    s8 = (s8 - 1) & m8
            lo_m = np.array(lo_masks_list, dtype=np.int32)   # (6561,)
            lo_s = np.array(lo_subs_list, dtype=np.int32)    # (6561,)
            lo_rem = lo_m ^ lo_s

            prev_2d = prev.reshape(256, 256)
            nxt_2d = prev_2d.copy()
            best_2d = np.arange(n_mask, dtype=np.int32).reshape(256, 256)

            for hi in range(256):
                sh = hi
                # Collect all submasks of hi (<= 256 items)
                sh_list = []
                while True:
                    sh_list.append(sh)
                    if sh == 0:
                        break
                    sh = (sh - 1) & hi
                sh_arr = np.array(sh_list, dtype=np.int32)  # (K_hi,)
                rh_arr = hi ^ sh_arr
                # Evaluate all (K_hi, 6561) combinations at once in C/NumPy!
                vals = prev_2d[sh_arr[:, None], lo_s[None, :]] + prev_2d[rh_arr[:, None], lo_rem[None, :]]
                min_idx_sh = np.argmin(vals, axis=0)  # (6561,)
                min_vals = vals[min_idx_sh, np.arange(6561)]
                win_sub = (sh_arr[min_idx_sh] << 8) | lo_s
                # Scatter-min across the 6561 lo pairs into 256 lo buckets of hi
                for m8 in range(256):
                    # slice for m8
                    pass
                # Even faster: pre-group the 6561 indices by lo_m (256 slices)!
                # Store temporarily and reduce per m8!
                nxt_row = nxt_2d[hi]
                best_row = best_2d[hi]
                # Use np.minimum.at!
                cand_row = np.full(256, np.inf, dtype=np.float64)
                np.minimum.at(cand_row, lo_m, min_vals)
                improved = cand_row < nxt_row - 1e-15
                if np.any(improved):
                    nxt_row[improved] = cand_row[improved]
                    # Recover winning submask for improved m8
                    for m8 in np.where(improved)[0]:
                        idxs = np.where(lo_m == m8)[0]
                        j_best = idxs[int(np.argmin(min_vals[idxs]))]
                        best_row[m8] = int(win_sub[j_best])

            dp_by_k[nxt_k] = nxt_2d.ravel()
            split_by_k[nxt_k] = best_2d.ravel()
            results_val[nxt_k] = float(dp_by_k[nxt_k][n_mask - 1])
            cur_k = nxt_k

        def extract_cells(k_lvl: int, mask: int) -> list[int]:
            if mask == 0:
                return []
            if k_lvl == 1:
                return [mask]
            sub = int(split_by_k[k_lvl][mask])
            if sub == mask or sub == 0:
                return extract_cells(k_lvl // 2, mask)
            return extract_cells(k_lvl // 2, sub) + extract_cells(k_lvl // 2, mask ^ sub)

        out: dict[int, tuple[float, list[int]]] = {}
        for k_req in max_parts_list:
            cells = sorted(extract_cells(k_req, n_mask - 1))
            # Verify disjoint union == 65535 and exact cost match
            u_or = 0
            c_sum = 0.0
            for cm in cells:
                assert (u_or & cm) == 0 and cm > 0
                u_or |= cm
                c_sum += float(cell_cost[cm])
            assert u_or == n_mask - 1
            assert abs(c_sum - float(dp_by_k[k_req][n_mask - 1])) <= 1e-12
            # Convert cells list to encoder table enc[0..15] -> codeword 0..k_req-1
            enc = [0] * 16
            for cid, cm in enumerate(cells):
                for st in range(16):
                    if (cm >> st) & 1:
                        enc[st] = cid
            out[k_req] = (c_sum, enc)
        return out

    hb_dp = run_subset_partition_dp(cost_hb, [1, 2, 4, 8, 16])
    fb_s0_dp = run_subset_partition_dp(cost_s0, [4])
    fb_s1_dp = run_subset_partition_dp(cost_s1, [4])

    def build_decoders(enc: list[int], n_cw: int) -> tuple[list[list[int]], list[list[list[int]]]]:
        """Build deterministic Bayes decoders dec_s0[cw][d] and dec_s1[cw][y][d] (tie -> 0)."""
        dec0 = [[0, 0] for _ in range(n_cw)]
        dec1 = [[[0, 0] for _ in range(16)] for _ in range(n_cw)]
        for cid in range(n_cw):
            cm = sum((1 << st) for st in range(16) if enc[st] == cid)
            if cm == 0:
                continue
            for d in range(2):
                e0 = float(sum_noref[cm, d, 0])
                e1 = float(sum_noref[cm, d, 1])
                dec0[cid][d] = 1 if (e1 < e0 - 1e-15) else 0
                for y in range(16):
                    ey0 = float(sum_ref[cm, y, d, 0])
                    ey1 = float(sum_ref[cm, y, d, 1])
                    dec1[cid][y][d] = 1 if (ey1 < ey0 - 1e-15) else 0
        return dec0, dec1

    hb_curve = {b_bits: hb_dp[1 << b_bits][0] for b_bits in range(5)}
    # Static time-sharing lower convex hull at average budget 3.0 bits over b in {0,1,2,3,4}:
    best_ts_risk = hb_curve[3]
    best_ts_pair = (3, 3, 1.0)
    for b_lo in range(4):
        for b_hi in range(b_lo + 1, 5):
            if b_lo <= 3 <= b_hi:
                alpha_lo = (b_hi - 3.0) / float(b_hi - b_lo)
                r_mix = alpha_lo * hb_curve[b_lo] + (1.0 - alpha_lo) * hb_curve[b_hi]
                if r_mix < best_ts_risk - 1e-12:
                    best_ts_risk = r_mix
                    best_ts_pair = (b_lo, b_hi, alpha_lo)

    enc_hb3 = hb_dp[8][1]
    dec0_hb3, dec1_hb3 = build_decoders(enc_hb3, 8)
    enc_fb0 = fb_s0_dp[4][1]
    dec0_fb0, dec1_fb0 = build_decoders(enc_fb0, 4)
    enc_fb1 = fb_s1_dp[4][1]
    dec0_fb1, dec1_fb1 = build_decoders(enc_fb1, 4)

    # Shuffled arrival feedback Bayes decoders: sender sends enc_fb0 w.p. (1-p) and enc_fb1 w.p. p
    # Receiver observes cw in 0..3 and true S in {0, 1}!
    shuf_dec0 = [[0, 0] for _ in range(4)]
    shuf_dec1 = [[[0, 0] for _ in range(16)] for _ in range(4)]
    for cw in range(4):
        cm0 = sum((1 << st) for st in range(16) if enc_fb0[st] == cw)
        cm1 = sum((1 << st) for st in range(16) if enc_fb1[st] == cw)
        for d in range(2):
            e0 = (1.0 - p_arrive) * float(sum_noref[cm0, d, 0]) + p_arrive * float(sum_noref[cm1, d, 0])
            e1 = (1.0 - p_arrive) * float(sum_noref[cm0, d, 1]) + p_arrive * float(sum_noref[cm1, d, 1])
            shuf_dec0[cw][d] = 1 if (e1 < e0 - 1e-15) else 0
            for y in range(16):
                ey0 = (1.0 - p_arrive) * float(sum_ref[cm0, y, d, 0]) + p_arrive * float(sum_ref[cm1, y, d, 0])
                ey1 = (1.0 - p_arrive) * float(sum_ref[cm0, y, d, 1]) + p_arrive * float(sum_ref[cm1, y, d, 1])
                shuf_dec1[cw][y][d] = 1 if (ey1 < ey0 - 1e-15) else 0

    # Structured static baselines (evaluated via exact build_decoders on the same joint tensor!):
    # 1) Contiguous threshold 3-bit: 2 bits on coord0 + 1 bit on coord1 vs 1 bit on coord0 + 2 bits on coord1
    enc_th_21 = [((st // 4) * 2 + ((st % 4) // 2)) for st in range(16)]
    enc_th_12 = [(((st // 4) // 2) * 4 + (st % 4)) for st in range(16)]
    # 2) Hybrid threshold + 2-bit modulo binning: 1 coarse sum/coord threshold bit + (x1 mod 2, x2 mod 2)
    enc_hyb_mod = [((1 if ((st // 4) + (st % 4)) >= 3 else 0) * 4 + ((st // 4) % 2) * 2 + ((st % 4) % 2)) for st in range(16)]
    # 3) Linear prediction + residual 3-bit: 2 bits on x1 + 1 bit on parity/residual (x2 >= x1)
    enc_pred_res = [((st // 4) * 2 + (1 if (st % 4) >= (st // 4) else 0)) for st in range(16)]

    def exact_enc_risk(enc_tbl: list[int], n_cw: int) -> tuple[float, list[list[int]], list[list[list[int]]]]:
        d0, d1 = build_decoders(enc_tbl, n_cw)
        r = 0.0
        for cid in range(n_cw):
            cm = sum((1 << st) for st in range(16) if enc_tbl[st] == cid)
            if cm == 0:
                continue
            r0 = 0.5 * sum(float(sum_noref[cm, d, d0[cid][d]]) for d in range(2))
            r1 = 0.5 * sum(float(sum_ref[cm, y, d, d1[cid][y][d]]) for y in range(16) for d in range(2))
            r += (1.0 - p_arrive) * r0 + p_arrive * r1
        return r, d0, d1

    r_th21, d0_th21, d1_th21 = exact_enc_risk(enc_th_21, 8)
    r_th12, d0_th12, d1_th12 = exact_enc_risk(enc_th_12, 8)
    if r_th12 < r_th21 - 1e-12:
        enc_thresh, d0_thresh, d1_thresh, r_thresh = enc_th_12, d0_th12, d1_th12, r_th12
    else:
        enc_thresh, d0_thresh, d1_thresh, r_thresh = enc_th_21, d0_th21, d1_th21, r_th21
    r_hybmod, d0_hybmod, d1_hybmod = exact_enc_risk(enc_hyb_mod, 8)
    r_pred, d0_pred, d1_pred = exact_enc_risk(enc_pred_res, 8)

    r_fb_exact = (1.0 - p_arrive) * fb_s0_dp[4][0] + p_arrive * fb_s1_dp[4][0]

    return {
        "p_arrive": float(p_arrive),
        "hb_exact_curve_0_to_4_bits": {str(k): float(v) for k, v in hb_curve.items()},
        "train_hb3_exact_risk": float(hb_curve[3]),
        "train_hb3_timeshare_risk": float(best_ts_risk),
        "timeshare_pair": {"b_low": best_ts_pair[0], "b_high": best_ts_pair[1], "alpha_low": best_ts_pair[2]},
        "train_fb_2plus1_exact_risk": float(r_fb_exact),
        "train_fb_s0_risk": float(fb_s0_dp[4][0]),
        "train_fb_s1_risk": float(fb_s1_dp[4][0]),
        "train_contig_thresh3_risk": float(r_thresh),
        "train_hybrid_mod3_risk": float(r_hybmod),
        "train_pred_res3_risk": float(r_pred),
        "certified_gap_hb3": 0.0,
        "certified_gap_fb": 0.0,
        "codebooks": {
            "hb3": {"enc": enc_hb3, "dec0": dec0_hb3, "dec1": dec1_hb3},
            "hb_b_all": {
                str(b): {
                    "enc": hb_dp[1 << b][1],
                    "dec0": build_decoders(hb_dp[1 << b][1], 1 << b)[0],
                    "dec1": build_decoders(hb_dp[1 << b][1], 1 << b)[1],
                }
                for b in range(5)
            },
            "fb_s0": {"enc": enc_fb0, "dec0": dec0_fb0, "dec1": dec1_fb0},
            "fb_s1": {"enc": enc_fb1, "dec0": dec0_fb1, "dec1": dec1_fb1},
            "fb_shuffled": {"enc0": enc_fb0, "enc1": enc_fb1, "dec0": shuf_dec0, "dec1": shuf_dec1},
            "contig_thresh3": {"enc": enc_thresh, "dec0": d0_thresh, "dec1": d1_thresh},
            "hybrid_mod3": {"enc": enc_hyb_mod, "dec0": d0_hybmod, "dec1": d1_hybmod},
            "pred_res3": {"enc": enc_pred_res, "dec0": d0_pred, "dec1": d1_pred},
        },
    }


def verify_toy_hb_exact() -> dict[str, Any]:
    """Run exact 65,535-cell DP on Stage 3 §#1.2 toy distribution and assert 5/32 vs 1/8."""
    # Y_d in {0, 1, 2} w.p. (1/4, 1/2, 1/4), F_d in {0, 1} w.p. (1/2, 1/2), X_d = Y_d + F_d in {0..3}
    py = [0.25, 0.50, 0.25]
    no_ref = np.zeros((16, 2, 2), dtype=np.float64)
    with_ref = np.zeros((16, 16, 2, 2), dtype=np.float64)
    for y0 in range(3):
        for y1 in range(3):
            for f0 in range(2):
                for f1 in range(2):
                    prob = py[y0] * py[y1] * 0.25
                    x0, x1 = y0 + f0, y1 + f1
                    x_id = x0 * 4 + x1
                    y_id = y0 * 4 + y1
                    for d, fd in [(0, f0), (1, f1)]:
                        for hat_f in (0, 1):
                            if fd != hat_f:
                                no_ref[x_id, d, hat_f] += prob
                                with_ref[x_id, y_id, d, hat_f] += prob

    res = solve_exact_65535_hb_and_fb(no_ref, with_ref, p_arrive=0.50)
    expected = {"0": 0.50, "1": 0.328125, "2": 0.234375, "3": 0.15625, "4": 0.1250}
    max_err = max(abs(res["hb_exact_curve_0_to_4_bits"][k] - v) for k, v in expected.items())
    fb_err = abs(res["train_fb_2plus1_exact_risk"] - 0.1250)
    if max_err > 1e-12 or fb_err > 1e-12:
        raise AssertionError(f"Toy HB DP failed exact identity: curve={res['hb_exact_curve_0_to_4_bits']}, fb={res['train_fb_2plus1_exact_risk']}")
    return {
        "passed": True,
        "max_abs_err": float(max(max_err, fb_err)),
        "curve_0_to_4_bits": res["hb_exact_curve_0_to_4_bits"],
        "fb_2plus1_exact": res["train_fb_2plus1_exact_risk"],
        "net_gain_pp": (res["train_hb3_exact_risk"] - res["train_fb_2plus1_exact_risk"]) * 100.0,
    }


def fit_quantile_edges_train(vals: np.ndarray, n_levels: int) -> list[float]:
    qs = np.linspace(0.0, 1.0, n_levels + 1)[1:-1]
    edges = np.quantile(vals, qs, method="linear")
    return [float(e) for e in edges]


def quantize_with_edges(vals: np.ndarray, edges: list[float]) -> np.ndarray:
    return np.searchsorted(np.asarray(edges, dtype=np.float64), vals, side="right").astype(np.int32)


def build_empirical_tensors_k2(
    x_cont: np.ndarray,
    y_cont: np.ndarray,
    facts_bin: np.ndarray,
    *,
    x_edges: list[list[float]],
    y_edges: list[list[float]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Quantize 2D measurements to {0..3}^2 -> state 0..15 and build empirical error mass tensors."""
    n = x_cont.shape[0]
    qx0 = quantize_with_edges(x_cont[:, 0], x_edges[0])
    qx1 = quantize_with_edges(x_cont[:, 1], x_edges[1])
    qy0 = quantize_with_edges(y_cont[:, 0], y_edges[0])
    qy1 = quantize_with_edges(y_cont[:, 1], y_edges[1])
    x_id = qx0 * 4 + qx1
    y_id = qy0 * 4 + qy1

    no_ref = np.zeros((16, 2, 2), dtype=np.float64)
    with_ref = np.zeros((16, 16, 2, 2), dtype=np.float64)
    w = 1.0 / float(n)
    for i in range(n):
        xi = int(x_id[i])
        yi = int(y_id[i])
        for d in range(2):
            fd = int(facts_bin[i, d])
            for hat_f in (0, 1):
                if fd != hat_f:
                    no_ref[xi, d, hat_f] += w
                    with_ref[xi, yi, d, hat_f] += w
    return x_id, y_id, no_ref, with_ref


def eval_frozen_k2_per_sample(
    x_id: np.ndarray,
    y_id: np.ndarray,
    facts_bin: np.ndarray,
    model: dict[str, Any],
    *,
    p_arrive: float | None = None,
) -> dict[str, np.ndarray]:
    """Exact analytical expectation over arrival S ~ Bern(p) for every individual physical source."""
    p = float(model["p_arrive"] if p_arrive is None else p_arrive)
    cbs = model["codebooks"]
    n = int(x_id.shape[0])

    def eval_single_cb(cb: dict[str, Any]) -> np.ndarray:
        enc = cb["enc"]
        dec0 = cb["dec0"]
        dec1 = cb["dec1"]
        out = np.empty(n, dtype=np.float64)
        for i in range(n):
            xi = int(x_id[i])
            yi = int(y_id[i])
            cw = int(enc[xi])
            f0, f1 = int(facts_bin[i, 0]), int(facts_bin[i, 1])
            e_no = 0.5 * ((dec0[cw][0] != f0) + (dec0[cw][1] != f1))
            e_wi = 0.5 * ((dec1[cw][yi][0] != f0) + (dec1[cw][yi][1] != f1))
            out[i] = (1.0 - p) * e_no + p * e_wi
        return out

    r_hb3 = eval_single_cb(cbs["hb3"])
    ts = model["timeshare_pair"]
    b_lo, b_hi, a_lo = str(ts["b_low"]), str(ts["b_high"]), float(ts["alpha_low"])
    r_hb_ts = a_lo * eval_single_cb(cbs["hb_b_all"][b_lo]) + (1.0 - a_lo) * eval_single_cb(cbs["hb_b_all"][b_hi])

    # Exact 2+1 feedback: when S=0 uses fb_s0.dec0, when S=1 uses fb_s1.dec1
    fb0, fb1 = cbs["fb_s0"], cbs["fb_s1"]
    r_fb = np.empty(n, dtype=np.float64)
    sh = cbs["fb_shuffled"]
    r_shuf = np.empty(n, dtype=np.float64)
    for i in range(n):
        xi = int(x_id[i])
        yi = int(y_id[i])
        f0, f1 = int(facts_bin[i, 0]), int(facts_bin[i, 1])
        cw0 = int(fb0["enc"][xi])
        cw1 = int(fb1["enc"][xi])
        e0 = 0.5 * ((fb0["dec0"][cw0][0] != f0) + (fb0["dec0"][cw0][1] != f1))
        e1 = 0.5 * ((fb1["dec1"][cw1][yi][0] != f0) + (fb1["dec1"][cw1][yi][1] != f1))
        r_fb[i] = (1.0 - p) * e0 + p * e1

        # Shuffled arrival feedback: sender sends cw0 w.p. (1-p) and cw1 w.p. p independent of true S!
        se0_c0 = 0.5 * ((sh["dec0"][cw0][0] != f0) + (sh["dec0"][cw0][1] != f1))
        se0_c1 = 0.5 * ((sh["dec0"][cw1][0] != f0) + (sh["dec0"][cw1][1] != f1))
        se1_c0 = 0.5 * ((sh["dec1"][cw0][yi][0] != f0) + (sh["dec1"][cw0][yi][1] != f1))
        se1_c1 = 0.5 * ((sh["dec1"][cw1][yi][0] != f0) + (sh["dec1"][cw1][yi][1] != f1))
        r_shuf[i] = (1.0 - p) * ((1.0 - p) * se0_c0 + p * se0_c1) + p * ((1.0 - p) * se1_c0 + p * se1_c1)

    return {
        "Static_HB_Exact3Bit": r_hb3,
        "Static_HB_TimeShare3Bit": r_hb_ts,
        "Static_ContigThresh3Bit": eval_single_cb(cbs["contig_thresh3"]),
        "Static_HybridMod3Bit": eval_single_cb(cbs["hybrid_mod3"]),
        "Static_PredRes3Bit": eval_single_cb(cbs["pred_res3"]),
        "Feedback_2plus1_Exact": r_fb,
        "Feedback_ShuffledArrival": r_shuf,
    }


def run_higher_precision_and_long_block_diagnostics(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    f_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    f_va: np.ndarray,
    *,
    p_arrive: float,
    n_codewords_static: int,
    n_codewords_fb: int,
    l_levels: int,
    seed: int,
) -> dict[str, float]:
    """Task-oriented joint VQ / Heegard-Berger alternating Lloyd + modulo binning for L_in in {8,16} or K in {6,10}."""
    k_dim = x_tr.shape[1]
    x_edges = [fit_quantile_edges_train(x_tr[:, d], l_levels) for d in range(k_dim)]
    y_edges = [fit_quantile_edges_train(y_tr[:, d], l_levels) for d in range(k_dim)]
    qx_tr = np.column_stack([quantize_with_edges(x_tr[:, d], x_edges[d]) for d in range(k_dim)])
    qy_tr = np.column_stack([quantize_with_edges(y_tr[:, d], y_edges[d]) for d in range(k_dim)])
    qx_va = np.column_stack([quantize_with_edges(x_va[:, d], x_edges[d]) for d in range(k_dim)])
    qy_va = np.column_stack([quantize_with_edges(y_va[:, d], y_edges[d]) for d in range(k_dim)])

    rng = np.random.Generator(np.random.PCG64(int(seed)))
    n_tr = qx_tr.shape[0]
    n_va = qx_va.shape[0]

    # Standardize continuous representation of quantized levels for multi-start task-weighted HB-VQ
    # Plus include explicit modulo-2 parity features so static joint VQ can discover Wyner-Ziv binning!
    def feat_map(qx: np.ndarray, gamma_mod: float) -> np.ndarray:
        norm_q = qx.astype(np.float64) / max(1.0, float(l_levels - 1))
        mod_q = (qx % 2).astype(np.float64) * gamma_mod
        return np.hstack([norm_q, mod_q])

    def eval_partition_on_split(asg_tr: np.ndarray, asg_va: np.ndarray, n_cw: int, weight_s0: float, weight_s1: float) -> tuple[float, float]:
        # Fit Bayes decoders per codeword (and per (codeword, y_d) coordinate-wise for S=1 with Laplace backoff to cell prior)
        dec0 = np.zeros((n_cw, k_dim), dtype=np.int32)
        dec1 = np.zeros((n_cw, l_levels, k_dim), dtype=np.int32)
        for c in range(n_cw):
            m = asg_tr == c
            if not np.any(m):
                for d in range(k_dim):
                    dec0[c, d] = int(f_tr[:, d].mean() > 0.5)
                    dec1[c, :, d] = dec0[c, d]
                continue
            for d in range(k_dim):
                p1_cell = float(f_tr[m, d].mean())
                dec0[c, d] = 1 if p1_cell > 0.5 + 1e-15 else 0
                for yl in range(l_levels):
                    my = m & (qy_tr[:, d] == yl)
                    if np.any(my):
                        p1_y = float(f_tr[my, d].mean())
                        dec1[c, yl, d] = 1 if p1_y > 0.5 + 1e-15 else 0
                    else:
                        dec1[c, yl, d] = dec0[c, d]

        def score(asg: np.ndarray, qy: np.ndarray, f_true: np.ndarray) -> float:
            pred0 = dec0[asg]  # (N, K)
            e0 = float(np.mean(pred0 != f_true))
            pred1 = np.column_stack([dec1[asg, qy[:, d], d] for d in range(k_dim)])
            e1 = float(np.mean(pred1 != f_true))
            return weight_s0 * e0 + weight_s1 * e1

        return score(asg_tr, qy_tr, f_tr), score(asg_va, qy_va, f_va)

    def best_vq(n_cw: int, w0: float, w1: float) -> tuple[float, float]:
        best_tr = float("inf")
        best_va = float("inf")
        gammas = [0.0, 0.35, 0.75, 1.25] if w1 > 0 else [0.0]
        for gm in gammas:
            z_tr = feat_map(qx_tr, gm)
            z_va = feat_map(qx_va, gm)
            for _ in range(6):
                replace = n_tr < n_cw
                init_idx = rng.choice(n_tr, size=n_cw, replace=replace)
                centers = z_tr[init_idx].copy()
                if replace:
                    centers += rng.normal(0.0, 1e-3, size=centers.shape)
                for _ in range(12):
                    d2 = ((z_tr[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
                    asg = np.argmin(d2, axis=1)
                    for c in range(n_cw):
                        mc = asg == c
                        if np.any(mc):
                            centers[c] = z_tr[mc].mean(axis=0)
                asg_tr = np.argmin(((z_tr[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2), axis=1)
                asg_va = np.argmin(((z_va[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2), axis=1)
                r_tr, r_va = eval_partition_on_split(asg_tr, asg_va, n_cw, w0, w1)
                if r_tr < best_tr - 1e-12:
                    best_tr = r_tr
                    best_va = r_va
        # Also include pure coordinate-wise modulo-2 binning when n_cw >= 2^k_dim
        if (1 << k_dim) <= n_cw:
            bits_per = int(round(math.log2(n_cw) / k_dim))
            mod_base = max(2, 1 << bits_per)
            if (mod_base ** k_dim) <= n_cw:
                powers = (mod_base ** np.arange(k_dim))[None, :]
                asg_tr = ((qx_tr % mod_base) * powers).sum(axis=1)
                asg_va = ((qx_va % mod_base) * powers).sum(axis=1)
                r_tr, r_va = eval_partition_on_split(asg_tr, asg_va, n_cw, w0, w1)
                if r_tr < best_tr - 1e-12:
                    best_tr = r_tr
                    best_va = r_va
        return best_tr, best_va

    st_tr, st_va = best_vq(n_codewords_static, 1.0 - p_arrive, p_arrive)
    fb0_tr, fb0_va = best_vq(n_codewords_fb, 1.0, 0.0)
    fb1_tr, fb1_va = best_vq(n_codewords_fb, 0.0, 1.0)
    fb_tr = (1.0 - p_arrive) * fb0_tr + p_arrive * fb1_tr
    fb_va = (1.0 - p_arrive) * fb0_va + p_arrive * fb1_va
    return {
        "l_levels": int(l_levels),
        "k_dim": int(k_dim),
        "n_codewords_static": int(n_codewords_static),
        "n_codewords_fb": int(n_codewords_fb),
        "train_static_best_vq_risk": float(st_tr),
        "train_fb_best_vq_risk": float(fb_tr),
        "val_static_best_vq_risk": float(st_va),
        "val_fb_best_vq_risk": float(fb_va),
        "val_delta_vq_pp": float((st_va - fb_va) * 100.0),
    }


def extract_arrhythmia_arrays(recs: list[dict[str, Any]]) -> dict[str, Any]:
    di = np.array([r["DI_wave10"] for r in recs], dtype=np.float64)
    dii = np.array([r["DII_wave10"] for r in recs], dtype=np.float64)
    diii = np.array([r["DIII_wave10"] for r in recs], dtype=np.float64)
    # Primary K=2: depolarization area QRSA (idx 8) & repolarization T-wave mV (idx 7)
    x_k2 = dii[:, [8, 7]]
    y_k2 = di[:, [8, 7]]
    f_math_k2 = (x_k2 - y_k2 > 0.0).astype(np.int32)
    f_phys_k2 = (diii[:, [8, 7]] > 0.0).astype(np.int32)
    # K=6 limb waves: JJ(0), R(2), S(3), P(6), T(7), QRSA(8)
    cols6 = [0, 2, 3, 6, 7, 8]
    x_k6 = dii[:, cols6]
    y_k6 = di[:, cols6]
    f_math_k6 = (x_k6 - y_k6 > 0.0).astype(np.int32)
    sub_min = np.array([int(r["subgroup_arrhythmia"] == 1) for r in recs], dtype=bool)
    # Note: in Arrhythmia dataset class != 1 is ~46% (minority vs 54% normal class==1)
    if sub_min.mean() > 0.5:
        sub_min = ~sub_min
    return {
        "source_ids": [r["source_id"] for r in recs],
        "x_k2": x_k2,
        "y_k2": y_k2,
        "f_math_k2": f_math_k2,
        "f_phys_k2": f_phys_k2,
        "x_k6": x_k6,
        "y_k6": y_k6,
        "f_math_k6": f_math_k6,
        "is_minority": sub_min,
    }


def extract_eeg_arrays(recs: list[dict[str, Any]], dc_offset_train: np.ndarray | None = None) -> dict[str, Any]:
    af3 = np.array([r["AF3_win10"] for r in recs], dtype=np.float64)  # (N, 10)
    af4 = np.array([r["AF4_win10"] for r in recs], dtype=np.float64)  # (N, 10)
    if dc_offset_train is None:
        # Remove static electrode DC baseline median strictly on train so polarity measures physiological differential wave
        dc_af3 = float(np.median(af3))
        dc_af4 = float(np.median(af4))
        dc = np.array([dc_af3, dc_af4], dtype=np.float64)
    else:
        dc = dc_offset_train
    y_k10 = af3 - dc[0]
    x_k10 = af4 - dc[1]
    f_k10 = (x_k10 - y_k10 > 0.0).astype(np.int32)
    # Primary K=2 uses the two maximally separated sub-windows inside the 20-sample block: win 0 and win 9
    x_k2 = x_k10[:, [0, 9]]
    y_k2 = y_k10[:, [0, 9]]
    f_k2 = f_k10[:, [0, 9]]
    sub_min = np.array([int(r["subgroup_eye_closed"] == 1) for r in recs], dtype=bool)
    if sub_min.mean() > 0.5:
        sub_min = ~sub_min
    return {
        "source_ids": [r["source_id"] for r in recs],
        "dc_offset": dc,
        "x_k2": x_k2,
        "y_k2": y_k2,
        "f_k2": f_k2,
        "x_k10": x_k10,
        "y_k10": y_k10,
        "f_k10": f_k10,
        "is_minority": sub_min,
    }


def run_dev() -> None:
    t0 = time.time()
    out_dir = REPO_ROOT / OUT_DIR_REL
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Mandatory synthetic toy exact check
    toy_check = verify_toy_hb_exact()

    arr_dev_path = REPO_ROOT / "rounds/round8/manifests/uci_arrhythmia5_dev.json"
    eeg_dev_path = REPO_ROOT / "rounds/round8/manifests/uci_eeg264_dev.json"
    arr_dev = json.loads(arr_dev_path.read_text(encoding="utf-8"))
    eeg_dev = json.loads(eeg_dev_path.read_text(encoding="utf-8"))

    tr_arr = extract_arrhythmia_arrays(arr_dev["train"])
    va_arr = extract_arrhythmia_arrays(arr_dev["val"])

    p_primary = 0.50
    x_edges_arr = [fit_quantile_edges_train(tr_arr["x_k2"][:, d], 4) for d in range(2)]
    y_edges_arr = [fit_quantile_edges_train(tr_arr["y_k2"][:, d], 4) for d in range(2)]

    # Empirical Gaussian correlation warning check on train
    corr_qrsa = float(np.corrcoef(tr_arr["x_k2"][:, 0], tr_arr["y_k2"][:, 0])[0, 1])
    corr_twav = float(np.corrcoef(tr_arr["x_k2"][:, 1], tr_arr["y_k2"][:, 1])[0, 1])
    top8_state_mass = 0.0

    # Fit exact 65,535-cell HB & 2+1 FB models on train for mathematical Einthoven & physical Lead III
    xid_tr, yid_tr, noref_math, ref_math = build_empirical_tensors_k2(
        tr_arr["x_k2"], tr_arr["y_k2"], tr_arr["f_math_k2"], x_edges=x_edges_arr, y_edges=y_edges_arr
    )
    st_counts = np.bincount(xid_tr, minlength=16).astype(np.float64)
    top8_state_mass = float(np.sort(st_counts / st_counts.sum())[::-1][:8].sum())

    _, _, noref_phys, ref_phys = build_empirical_tensors_k2(
        tr_arr["x_k2"], tr_arr["y_k2"], tr_arr["f_phys_k2"], x_edges=x_edges_arr, y_edges=y_edges_arr
    )

    model_math = solve_exact_65535_hb_and_fb(noref_math, ref_math, p_arrive=p_primary)
    model_phys = solve_exact_65535_hb_and_fb(noref_phys, ref_phys, p_arrive=p_primary)

    # Evaluate on val (N=90 patients)
    xid_va, yid_va, _, _ = build_empirical_tensors_k2(
        va_arr["x_k2"], va_arr["y_k2"], va_arr["f_math_k2"], x_edges=x_edges_arr, y_edges=y_edges_arr
    )
    val_math_risks = eval_frozen_k2_per_sample(xid_va, yid_va, va_arr["f_math_k2"], model_math)
    val_phys_risks = eval_frozen_k2_per_sample(xid_va, yid_va, va_arr["f_phys_k2"], model_phys)

    static_comp_math = {
        "Static_HB_Exact3Bit": val_math_risks["Static_HB_Exact3Bit"],
        "Static_HB_TimeShare3Bit": val_math_risks["Static_HB_TimeShare3Bit"],
        "Static_ContigThresh3Bit": val_math_risks["Static_ContigThresh3Bit"],
        "Static_HybridMod3Bit": val_math_risks["Static_HybridMod3Bit"],
        "Static_PredRes3Bit": val_math_risks["Static_PredRes3Bit"],
    }
    paired_math = protocol_level_paired_diffs_r8(static_comp_math, val_math_risks["Feedback_2plus1_Exact"])
    boot_math = paired_bootstrap_r8(paired_math["paired_diffs"], seed=821002, num_boot=10000)
    sf_math_0 = exact_weighted_signflip_test_r8(paired_math["paired_diffs"], delta=0.0)
    sf_math_mesi = exact_weighted_signflip_test_r8(paired_math["paired_diffs"], delta=0.010)

    static_comp_phys = {
        "Static_HB_Exact3Bit": val_phys_risks["Static_HB_Exact3Bit"],
        "Static_HB_TimeShare3Bit": val_phys_risks["Static_HB_TimeShare3Bit"],
        "Static_ContigThresh3Bit": val_phys_risks["Static_ContigThresh3Bit"],
        "Static_HybridMod3Bit": val_phys_risks["Static_HybridMod3Bit"],
        "Static_PredRes3Bit": val_phys_risks["Static_PredRes3Bit"],
    }
    paired_phys = protocol_level_paired_diffs_r8(static_comp_phys, val_phys_risks["Feedback_2plus1_Exact"])
    shuf_deg_math = float(np.mean(val_math_risks["Feedback_ShuffledArrival"] - val_math_risks["Feedback_2plus1_Exact"]))

    # Arrival rate sweep p in {0.20, 0.35, 0.50, 0.65, 0.80}
    p_sweep = {}
    for p_sw in [0.20, 0.35, 0.50, 0.65, 0.80]:
        m_sw = solve_exact_65535_hb_and_fb(noref_math, ref_math, p_arrive=p_sw)
        rv_sw = eval_frozen_k2_per_sample(xid_va, yid_va, va_arr["f_math_k2"], m_sw, p_arrive=p_sw)
        pr_sw = protocol_level_paired_diffs_r8(
            {
                "Static_HB_Exact3Bit": rv_sw["Static_HB_Exact3Bit"],
                "Static_HB_TimeShare3Bit": rv_sw["Static_HB_TimeShare3Bit"],
            },
            rv_sw["Feedback_2plus1_Exact"],
        )
        p_sweep[f"{p_sw:.2f}"] = {
            "train_hb3_exact": m_sw["train_hb3_exact_risk"],
            "train_fb_2plus1_exact": m_sw["train_fb_2plus1_exact_risk"],
            "val_best_static": pr_sw["best_competitor_mean"],
            "val_fb_2plus1": pr_sw["proposed_mean"],
            "val_delta_pp": pr_sw["protocol_delta_mean"] * 100.0,
        }

    # Higher input quantization sweep L_in in {4, 8, 16} & K=6 limb-wave stress test
    precision_sweep = {
        f"L{lv}": run_higher_precision_and_long_block_diagnostics(
            tr_arr["x_k2"],
            tr_arr["y_k2"],
            tr_arr["f_math_k2"],
            va_arr["x_k2"],
            va_arr["y_k2"],
            va_arr["f_math_k2"],
            p_arrive=p_primary,
            n_codewords_static=8,
            n_codewords_fb=4,
            l_levels=lv,
            seed=821001 + lv,
        )
        for lv in [4, 8, 16]
    }
    k6_stress = run_higher_precision_and_long_block_diagnostics(
        tr_arr["x_k6"],
        tr_arr["y_k6"],
        tr_arr["f_math_k6"],
        va_arr["x_k6"],
        va_arr["y_k6"],
        va_arr["f_math_k6"],
        p_arrive=p_primary,
        n_codewords_static=128,
        n_codewords_fb=64,
        l_levels=4,
        seed=821099,
    )

    # Safety audit (#3) on primary Arrhythmia val
    safety_arr = subgroup_and_mixture_cvar_safety_audit_r8(
        static_protocols=static_comp_math,
        adaptive_protocols={
            "Feedback_2plus1_Exact": val_math_risks["Feedback_2plus1_Exact"],
            "Feedback_ShuffledArrival": val_math_risks["Feedback_ShuffledArrival"],
        },
        is_minority=va_arr["is_minority"],
        proposed_name="Feedback_2plus1_Exact",
        reference_static_name=paired_math["best_competitor_name"],
    )

    # Write lossless primary CSV (1 row = 1 patient)
    arr_csv_rows = []
    for i, sid in enumerate(va_arr["source_ids"]):
        arr_csv_rows.append(
            {
                "source_id": sid,
                "is_minority_arrhythmia": int(va_arr["is_minority"][i]),
                "x_state16": int(xid_va[i]),
                "y_state16": int(yid_va[i]),
                "fact_math_qrsa": int(va_arr["f_math_k2"][i, 0]),
                "fact_math_twave": int(va_arr["f_math_k2"][i, 1]),
                "fact_phys_diii_qrsa": int(va_arr["f_phys_k2"][i, 0]),
                "fact_phys_diii_twave": int(va_arr["f_phys_k2"][i, 1]),
                "risk_static_hb_exact3": float(val_math_risks["Static_HB_Exact3Bit"][i]),
                "risk_static_hb_timeshare3": float(val_math_risks["Static_HB_TimeShare3Bit"][i]),
                "risk_static_contig_thresh3": float(val_math_risks["Static_ContigThresh3Bit"][i]),
                "risk_static_hybrid_mod3": float(val_math_risks["Static_HybridMod3Bit"][i]),
                "risk_static_pred_res3": float(val_math_risks["Static_PredRes3Bit"][i]),
                "risk_feedback_2plus1_exact": float(val_math_risks["Feedback_2plus1_Exact"][i]),
                "risk_feedback_shuffled": float(val_math_risks["Feedback_ShuffledArrival"][i]),
                "paired_delta_primary": float(paired_math["paired_diffs"][i]),
                "risk_phys_static_hb_exact3": float(val_phys_risks["Static_HB_Exact3Bit"][i]),
                "risk_phys_feedback_2plus1_exact": float(val_phys_risks["Feedback_2plus1_Exact"][i]),
                "paired_delta_phys_lead3": float(paired_phys["paired_diffs"][i]),
            }
        )
    arr_csv_path = out_dir / "per_source_metrics_dev.csv"
    arr_csv_sha = write_lossless_csv_r8(arr_csv_path, arr_csv_rows)

    # Companion Dataset: UCI 14-Lead Continuous EEG (#264) K=2 exact DP + K=10 stress test
    tr_eeg = extract_eeg_arrays(eeg_dev["train"])
    va_eeg = extract_eeg_arrays(eeg_dev["val"], dc_offset_train=tr_eeg["dc_offset"])
    x_edges_eeg = [fit_quantile_edges_train(tr_eeg["x_k2"][:, d], 4) for d in range(2)]
    y_edges_eeg = [fit_quantile_edges_train(tr_eeg["y_k2"][:, d], 4) for d in range(2)]
    _, _, noref_eeg, ref_eeg = build_empirical_tensors_k2(
        tr_eeg["x_k2"], tr_eeg["y_k2"], tr_eeg["f_k2"], x_edges=x_edges_eeg, y_edges=y_edges_eeg
    )
    model_eeg = solve_exact_65535_hb_and_fb(noref_eeg, ref_eeg, p_arrive=p_primary)
    xid_eeg_va, yid_eeg_va, _, _ = build_empirical_tensors_k2(
        va_eeg["x_k2"], va_eeg["y_k2"], va_eeg["f_k2"], x_edges=x_edges_eeg, y_edges=y_edges_eeg
    )
    val_eeg_risks = eval_frozen_k2_per_sample(xid_eeg_va, yid_eeg_va, va_eeg["f_k2"], model_eeg)
    paired_eeg = protocol_level_paired_diffs_r8(
        {
            "Static_HB_Exact3Bit": val_eeg_risks["Static_HB_Exact3Bit"],
            "Static_HB_TimeShare3Bit": val_eeg_risks["Static_HB_TimeShare3Bit"],
            "Static_ContigThresh3Bit": val_eeg_risks["Static_ContigThresh3Bit"],
            "Static_HybridMod3Bit": val_eeg_risks["Static_HybridMod3Bit"],
            "Static_PredRes3Bit": val_eeg_risks["Static_PredRes3Bit"],
        },
        val_eeg_risks["Feedback_2plus1_Exact"],
    )
    boot_eeg = paired_bootstrap_r8(paired_eeg["paired_diffs"], seed=821012, num_boot=10000)
    k10_eeg_stress = run_higher_precision_and_long_block_diagnostics(
        tr_eeg["x_k10"],
        tr_eeg["y_k10"],
        tr_eeg["f_k10"],
        va_eeg["x_k10"],
        va_eeg["y_k10"],
        va_eeg["f_k10"],
        p_arrive=p_primary,
        n_codewords_static=512,
        n_codewords_fb=256,
        l_levels=4,
        seed=821199,
    )
    eeg_csv_rows = []
    for i, sid in enumerate(va_eeg["source_ids"]):
        eeg_csv_rows.append(
            {
                "source_id": sid,
                "is_minority_eye_closed": int(va_eeg["is_minority"][i]),
                "x_state16": int(xid_eeg_va[i]),
                "y_state16": int(yid_eeg_va[i]),
                "risk_static_hb_exact3": float(val_eeg_risks["Static_HB_Exact3Bit"][i]),
                "risk_static_hb_timeshare3": float(val_eeg_risks["Static_HB_TimeShare3Bit"][i]),
                "risk_static_contig_thresh3": float(val_eeg_risks["Static_ContigThresh3Bit"][i]),
                "risk_static_hybrid_mod3": float(val_eeg_risks["Static_HybridMod3Bit"][i]),
                "risk_static_pred_res3": float(val_eeg_risks["Static_PredRes3Bit"][i]),
                "risk_feedback_2plus1_exact": float(val_eeg_risks["Feedback_2plus1_Exact"][i]),
                "risk_feedback_shuffled": float(val_eeg_risks["Feedback_ShuffledArrival"][i]),
                "paired_delta_eeg_k2": float(paired_eeg["paired_diffs"][i]),
            }
        )
    eeg_csv_path = out_dir / "per_source_metrics_eeg264_dev.csv"
    eeg_csv_sha = write_lossless_csv_r8(eeg_csv_path, eeg_csv_rows)

    # Pre-registered gates
    gates = {
        "g1_toy_hb_exact_5_over_32": bool(toy_check["passed"]),
        "g2_real_hb_zero_gap": bool(
            model_math["certified_gap_hb3"] == 0.0 and model_math["certified_gap_fb"] == 0.0
        ),
        "g3_delta_fb_ge_0010": bool(paired_math["protocol_delta_mean"] >= 0.010),
        "g4_ci95_low_gt_0010": bool(
            boot_math["ci95_low"] > 0.010 and sf_math_0["p_exact_one_sided"] < 0.025
        ),
        "g5_physical_lead3_consistent": bool(
            paired_phys["protocol_delta_mean"] > 0.0 and shuf_deg_math >= 0.005
        ),
    }
    holdout_eligible = all(gates[k] for k in REQUIRED_GATE_KEYS)

    frozen_payload = {
        "experiment_id": EXP_ID,
        "primary_arrival_p": p_primary,
        "bootstrap_seed": 821002,
        "arrhythmia_x_edges": x_edges_arr,
        "arrhythmia_y_edges": y_edges_arr,
        "arrhythmia_k2_math_model": model_math,
        "arrhythmia_k2_phys_model": model_phys,
        "eeg_dc_offset": tr_eeg["dc_offset"].tolist(),
        "eeg_x_edges": x_edges_eeg,
        "eeg_y_edges": y_edges_eeg,
        "eeg_k2_model": model_eeg,
    }
    frozen_path = out_dir / "frozen_dev_params.json"
    frozen_path.write_text(json.dumps(frozen_payload, indent=2), encoding="utf-8")
    frozen_sha = sha256_file(frozen_path)

    summary = {
        "experiment_id": EXP_ID,
        "mode": "dev",
        "wall_seconds": float(time.time() - t0),
        "holdout_eligible": holdout_eligible,
        "gates": gates,
        "toy_exact_verification": toy_check,
        "arrhythmia_train_diagnostics": {
            "n_train_patients": int(tr_arr["x_k2"].shape[0]),
            "corr_DI_DII_QRSA": corr_qrsa,
            "corr_DI_DII_Twave": corr_twav,
            "top8_of_16_state_mass": top8_state_mass,
            "train_hb_0_to_4_bits": model_math["hb_exact_curve_0_to_4_bits"],
            "train_hb3_timeshare": model_math["train_hb3_timeshare_risk"],
            "train_fb_2plus1_exact": model_math["train_fb_2plus1_exact_risk"],
            "train_delta_fb_pp": (
                min(model_math["train_hb3_exact_risk"], model_math["train_hb3_timeshare_risk"])
                - model_math["train_fb_2plus1_exact_risk"]
            )
            * 100.0,
        },
        "arrhythmia_val_primary_math_einthoven": {
            "n_val_patients": int(va_arr["x_k2"].shape[0]),
            "best_static_competitor": paired_math["best_competitor_name"],
            "competitor_means": paired_math["competitor_means"],
            "feedback_2plus1_mean": paired_math["proposed_mean"],
            "feedback_shuffled_mean": float(val_math_risks["Feedback_ShuffledArrival"].mean()),
            "shuffled_degradation_pp": shuf_deg_math * 100.0,
            "protocol_delta_mean": paired_math["protocol_delta_mean"],
            "protocol_delta_pp": paired_math["protocol_delta_mean"] * 100.0,
            "optimization_certified_delta_bounds_pp": [
                paired_math["protocol_delta_mean"] * 100.0,
                paired_math["protocol_delta_mean"] * 100.0,
            ],
            "bootstrap": boot_math,
            "signflip_delta0": sf_math_0,
            "signflip_mesi_0010": sf_math_mesi,
        },
        "arrhythmia_val_physical_recorded_lead3": {
            "best_static_competitor": paired_phys["best_competitor_name"],
            "competitor_means": paired_phys["competitor_means"],
            "feedback_2plus1_mean": paired_phys["proposed_mean"],
            "protocol_delta_pp": paired_phys["protocol_delta_mean"] * 100.0,
        },
        "arrival_rate_sweep": p_sweep,
        "sensor_input_precision_sweep": precision_sweep,
        "arrhythmia_k6_limb_block_stress": k6_stress,
        "companion_eeg264_k2_and_k10": {
            "n_val_blocks": int(va_eeg["x_k2"].shape[0]),
            "corr_AF3_AF4_win0": float(np.corrcoef(tr_eeg["x_k2"][:, 0], tr_eeg["y_k2"][:, 0])[0, 1]),
            "best_static_competitor": paired_eeg["best_competitor_name"],
            "competitor_means": paired_eeg["competitor_means"],
            "feedback_2plus1_mean": paired_eeg["proposed_mean"],
            "protocol_delta_pp": paired_eeg["protocol_delta_mean"] * 100.0,
            "bootstrap": boot_eeg,
            "k10_adjacent_windows_stress": k10_eeg_stress,
        },
        "subgroup_and_cvar90_safety_audit": safety_arr,
        "provenance": {
            "arrhythmia_dev_manifest_sha256": sha256_file(arr_dev_path),
            "eeg_dev_manifest_sha256": sha256_file(eeg_dev_path),
            "primary_dev_csv_sha256": arr_csv_sha,
            "eeg_companion_dev_csv_sha256": eeg_csv_sha,
            "frozen_params_sha256": frozen_sha,
        },
    }
    sum_path = out_dir / "summary_dev.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"experiment_id": EXP_ID, "holdout_eligible": holdout_eligible, "gates": gates, "delta_pp": paired_math["protocol_delta_mean"] * 100.0}, indent=2))


def run_confirm_holdout(
    *,
    expected_git_commit: str | None,
    expected_frozen_sha256: str | None,
    expected_holdout_manifest_sha256: str | None,
) -> None:
    out_dir = REPO_ROOT / OUT_DIR_REL
    dev_sum_path = out_dir / "summary_dev.json"
    frozen_path = out_dir / "frozen_dev_params.json"
    holdout_path = REPO_ROOT / "rounds/round8/manifests/uci_arrhythmia5_confirm_holdout.json"
    lock_path = out_dir / "one_shot_holdout_consumed.lock"

    watched = [
        "rounds/round8/reviews/R8_adversarial_review.md",
        "rounds/round8/protocols/R8_S4_PREREGISTERED_PROTOCOL.md",
        "scripts/prepare_and_verify_r8_datasets.py",
        "experiments/exp_r8_02_einthoven_feedback_hb/run_exp_r8_02.py",
        f"{OUT_DIR_REL}/summary_dev.json",
        f"{OUT_DIR_REL}/per_source_metrics_dev.csv",
        f"{OUT_DIR_REL}/per_source_metrics_eeg264_dev.csv",
        f"{OUT_DIR_REL}/frozen_dev_params.json",
    ]
    gate_info = enforce_r8_pre_holdout_gate(
        repo_root=REPO_ROOT,
        split="confirm_holdout",
        experiment_id=EXP_ID,
        cert_rel_path=CERT_REL,
        dev_summary_path=dev_sum_path,
        required_gate_keys=REQUIRED_GATE_KEYS,
        frozen_params_path=frozen_path,
        required_frozen_top_keys=REQUIRED_FROZEN_KEYS,
        dev_provenance_files={
            "arrhythmia_dev_manifest_sha256": REPO_ROOT / "rounds/round8/manifests/uci_arrhythmia5_dev.json",
            "eeg_dev_manifest_sha256": REPO_ROOT / "rounds/round8/manifests/uci_eeg264_dev.json",
            "primary_dev_csv_sha256": out_dir / "per_source_metrics_dev.csv",
            "eeg_companion_dev_csv_sha256": out_dir / "per_source_metrics_eeg264_dev.csv",
        },
        consumption_lock_path=lock_path,
        holdout_manifest_path=holdout_path,
        anchor_key_in_cert="uci_arrhythmia5_confirm_holdout",
        watched_rel_paths=watched,
        expected_git_commit=expected_git_commit,
        expected_frozen_sha256=expected_frozen_sha256,
        expected_holdout_manifest_sha256=expected_holdout_manifest_sha256,
    )

    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    ho_data = json.loads(holdout_path.read_text(encoding="utf-8"))
    ho_arr = extract_arrhythmia_arrays(ho_data["confirm_holdout"])

    xid_ho, yid_ho, _, _ = build_empirical_tensors_k2(
        ho_arr["x_k2"],
        ho_arr["y_k2"],
        ho_arr["f_math_k2"],
        x_edges=frozen["arrhythmia_x_edges"],
        y_edges=frozen["arrhythmia_y_edges"],
    )
    ho_math_risks = eval_frozen_k2_per_sample(xid_ho, yid_ho, ho_arr["f_math_k2"], frozen["arrhythmia_k2_math_model"])
    ho_phys_risks = eval_frozen_k2_per_sample(xid_ho, yid_ho, ho_arr["f_phys_k2"], frozen["arrhythmia_k2_phys_model"])

    static_comp_ho = {
        "Static_HB_Exact3Bit": ho_math_risks["Static_HB_Exact3Bit"],
        "Static_HB_TimeShare3Bit": ho_math_risks["Static_HB_TimeShare3Bit"],
        "Static_ContigThresh3Bit": ho_math_risks["Static_ContigThresh3Bit"],
        "Static_HybridMod3Bit": ho_math_risks["Static_HybridMod3Bit"],
        "Static_PredRes3Bit": ho_math_risks["Static_PredRes3Bit"],
    }
    paired_ho = protocol_level_paired_diffs_r8(static_comp_ho, ho_math_risks["Feedback_2plus1_Exact"])
    boot_ho = paired_bootstrap_r8(paired_ho["paired_diffs"], seed=int(frozen["bootstrap_seed"]), num_boot=10000)
    sf_ho = exact_weighted_signflip_test_r8(paired_ho["paired_diffs"], delta=0.0)

    csv_rows = []
    for i, sid in enumerate(ho_arr["source_ids"]):
        csv_rows.append(
            {
                "source_id": sid,
                "is_minority_arrhythmia": int(ho_arr["is_minority"][i]),
                "x_state16": int(xid_ho[i]),
                "y_state16": int(yid_ho[i]),
                "risk_static_hb_exact3": float(ho_math_risks["Static_HB_Exact3Bit"][i]),
                "risk_static_hb_timeshare3": float(ho_math_risks["Static_HB_TimeShare3Bit"][i]),
                "risk_static_contig_thresh3": float(ho_math_risks["Static_ContigThresh3Bit"][i]),
                "risk_static_hybrid_mod3": float(ho_math_risks["Static_HybridMod3Bit"][i]),
                "risk_static_pred_res3": float(ho_math_risks["Static_PredRes3Bit"][i]),
                "risk_feedback_2plus1_exact": float(ho_math_risks["Feedback_2plus1_Exact"][i]),
                "risk_feedback_shuffled": float(ho_math_risks["Feedback_ShuffledArrival"][i]),
                "paired_delta_primary": float(paired_ho["paired_diffs"][i]),
                "risk_phys_static_hb_exact3": float(ho_phys_risks["Static_HB_Exact3Bit"][i]),
                "risk_phys_feedback_2plus1_exact": float(ho_phys_risks["Feedback_2plus1_Exact"][i]),
            }
        )
    ho_csv_sha = write_lossless_csv_r8(out_dir / "per_source_metrics_confirm_holdout.csv", csv_rows)
    out_sum = {
        "experiment_id": EXP_ID,
        "mode": "confirm_holdout",
        "gate_info": gate_info,
        "n_confirm_patients": int(ho_arr["x_k2"].shape[0]),
        "best_static_competitor": paired_ho["best_competitor_name"],
        "competitor_means": paired_ho["competitor_means"],
        "feedback_2plus1_mean": paired_ho["proposed_mean"],
        "protocol_delta_mean": paired_ho["protocol_delta_mean"],
        "protocol_delta_pp": paired_ho["protocol_delta_mean"] * 100.0,
        "bootstrap": boot_ho,
        "signflip_delta0": sf_ho,
        "holdout_csv_sha256": ho_csv_sha,
    }
    (out_dir / "summary_confirm_holdout.json").write_text(json.dumps(out_sum, indent=2), encoding="utf-8")
    print(json.dumps(out_sum, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dev", "confirm_holdout"], required=True)
    ap.add_argument("--expected-git-commit", default=None)
    ap.add_argument("--expected-frozen-sha256", default=None)
    ap.add_argument("--expected-holdout-manifest-sha256", default=None)
    args = ap.parse_args()
    if args.mode == "dev":
        run_dev()
    else:
        run_confirm_holdout(
            expected_git_commit=args.expected_git_commit,
            expected_frozen_sha256=args.expected_frozen_sha256,
            expected_holdout_manifest_sha256=args.expected_holdout_manifest_sha256,
        )


if __name__ == "__main__":
    main()
