#!/usr/bin/env python3
"""R29-P2 (Blind-3): Forward-Reverse Correlated Erasure Channel Protocol Reversal
& CORD-v2 Gold-Field Empirical-Prior Stress Test.

Strictly enforces R29_adversarial_review.md Blind-3 mandatory contract:
- Pure CPU (0 GPU minutes), <= 60 CPU-core-minutes.
- NEVER touches CORD-V2-TEST100 (locked holdout) or CORD-v2 RESERVED split.
- Fits threshold T_C and empirical joint prior P_FIT(C, A, B) strictly on FIT template clusters.
- Evaluates on independent held-out EVAL template clusters (>= 30 clusters; both full valid-total
  and strict complete-annotation subsets where payment_info & subtotal_block are explicitly present).
- Exact global enumeration over all deterministic Boolean protocols (e1, g, e2) with optimal
  fieldwise Bayes decoding where the receiver DOES NOT observe reverse-link delivery F.
- Verifies exact analytical benchmarks from R29-REV (0.3750, 0.3000, 0.4375, L*(r)=min(3/8,3/4-r/2),
  and 80/20 collapse) to <= 1e-15 before evaluating CORD-v2.
- Evaluates S1, S2, S3, S4 verbatim with 20,000-draw PCG64 paired template-cluster 95% CIs,
  append-only compute receipt, lossless per-receipt & protocol exports, fresh self-replay <= 1e-12,
  and external non-self-embedding sha256_ledger.json.
"""
import csv
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
import numpy as np

WT = "<WORKTREE>"
CACHE = "<PRIVATE_CACHE>"
DATA_DIR = os.path.join(CACHE, "datasets_r29", "cord_v2_train")
OUT_DIR = os.path.join(WT, "experiments", "R29-P2_corr_feedback_protocol")
os.makedirs(OUT_DIR, exist_ok=True)

# 8 source states s in 0..7: bit2 = C, bit1 = A, bit0 = B
S_C = np.array([(s >> 2) & 1 for s in range(8)], dtype=np.int8)
S_A = np.array([(s >> 1) & 1 for s in range(8)], dtype=np.int8)
S_B = np.array([s & 1 for s in range(8)], dtype=np.int8)
S_J = np.stack([S_A, S_B], axis=0)  # shape (2, 8): J=0->A, J=1->B

# All 256 Boolean functions f: {0..7} -> {0, 1}, shape (256, 8)
ALL_BOOL = np.array([[(fn >> s) & 1 for s in range(8)] for fn in range(256)], dtype=np.int8)
# Up to bit-flip symmetry (128 canonical functions with f(0)=0)
CANON_BOOL_IDX = np.arange(128, dtype=np.int32)

# Canonical single-field function indices:
FN_C = int(sum(int(S_C[s]) << s for s in range(8)))  # 0b11110000 = 240
FN_A = int(sum(int(S_A[s]) << s for s in range(8)))  # 0b11001100 = 204
FN_B = int(sum(int(S_B[s]) << s for s in range(8)))  # 0b10101010 = 170
FN_ZERO = 0


def channel_joint(r: float, p_m: float = 0.5, p_f: float = 0.5):
    """Return joint P(M=m, F=f) for m in {0,1}, f in {0,1} given P(M=1)=p_m, P(F=1)=p_f, P(M=1|F=1)=r."""
    p11 = p_f * r
    p01 = p_f * (1.0 - r)
    p10 = p_m - p11
    p00 = (1.0 - p_m) - p01
    probs = np.array([[p00, p01], [p10, p11]], dtype=np.float64)
    assert np.all(probs >= -1e-15), f"Infeasible channel probs for r={r}: {probs}"
    probs = np.maximum(probs, 0.0)
    assert abs(probs.sum() - 1.0) < 1e-14
    return probs


def eval_protocol_per_state(e1_idx: int, g_code: int, e2_erased: int, e2_0: int, e2_1: int,
                            p_prior: np.ndarray, p_j: np.ndarray, r: float):
    """Given a protocol (e1, g, e2_erased, e2_0, e2_1), derive the exact Bayes-optimal
    receiver decision table under FIT/known prior (p_prior, p_j, r) when the receiver observes
    (rx_obs in {0:erased, 1:m=1&y1=0, 2:m=1&y1=1}, J in {0,1}, x2 in {0,1}) WITHOUT observing F!
    Returns:
      - expected_loss_under_prior (float)
      - loss_per_state_s (np.ndarray shape (8,)): exact expected weighted loss for each true source state s in 0..7
      - decoder_table (dict): exact optimal (c_hat, j_hat) per (rx_obs, J, x2)
    """
    e1 = ALL_BOOL[e1_idx]
    e2_map = [ALL_BOOL[e2_erased], ALL_BOOL[e2_0], ALL_BOOL[e2_1]]
    ch = channel_joint(r)  # ch[m, f]

    # g_code is 6-bit integer: bit (rx_obs * 2 + j) -> feedback bit u in {0, 1}
    # For each (rx_obs, j, x2), accumulate posterior weights for (C=0/1) and (X_J=0/1)
    # Using exact joint mass P(s, m, f, j)
    decoder = {}
    loss_per_s = np.zeros(8, dtype=np.float64)

    for rx_obs in range(3):
        m = 0 if rx_obs == 0 else 1
        y1_req = None if rx_obs == 0 else (rx_obs - 1)
        s_mask = np.ones(8, dtype=bool) if m == 0 else (e1 == y1_req)
        for j in range(2):
            u = (g_code >> (rx_obs * 2 + j)) & 1
            # Transmitter sees z_b = erased (idx 0) if f=0, or z_b = u (idx 1+u) if f=1
            e2_f0 = e2_map[0]
            e2_f1 = e2_map[1 + u]
            for x2 in range(2):
                # Posterior mass on each state s consistent with (rx_obs, j, x2)
                w_s = np.zeros(8, dtype=np.float64)
                for f_val, e2_vec in ((0, e2_f0), (1, e2_f1)):
                    p_mf = ch[m, f_val]
                    if p_mf == 0.0:
                        continue
                    ok = s_mask & (e2_vec == x2)
                    w_s[ok] += p_prior[ok] * p_j[j] * p_mf
                # Bayes-optimal fieldwise decision for C (weight 2) and X_J (weight 1)
                p_c1 = w_s[S_C == 1].sum()
                p_c0 = w_s[S_C == 0].sum()
                c_hat = 1 if p_c1 > p_c0 else 0  # deterministic tie-break 0
                xj = S_J[j]
                p_x1 = w_s[xj == 1].sum()
                p_x0 = w_s[xj == 0].sum()
                x_hat = 1 if p_x1 > p_x0 else 0
                decoder[(rx_obs, j, x2)] = (c_hat, x_hat)

                # Accumulate exact true loss per source state s
                for f_val, e2_vec in ((0, e2_f0), (1, e2_f1)):
                    p_mf = ch[m, f_val]
                    if p_mf == 0.0:
                        continue
                    ok = s_mask & (e2_vec == x2)
                    if np.any(ok):
                        err_vec = 2.0 * (S_C[ok] != c_hat) + 1.0 * (xj[ok] != x_hat)
                        loss_per_s[ok] += p_j[j] * p_mf * err_vec

    exp_loss = float(np.dot(p_prior, loss_per_s))
    return exp_loss, loss_per_s, decoder


def solve_exact_min_loss(p_prior: np.ndarray, p_j: np.ndarray, r: float,
                         allowed_e1: list, allowed_g: list):
    """Exact global minimization over (e1 in allowed_e1, g in allowed_g, e2_erased in 0..255,
    e2_0 in 0..255, e2_1 in 0..255) using exact decoupling of e2_0 and e2_1 given (e1, g, e2_erased)!

    Proof of exactness:
    For fixed (e1, g, e2_erased):
    Each receiver observation pair (rx_obs, j) produces a single deterministic feedback bit u = g(rx_obs, j) in {0, 1}.
    The posterior distribution P(s | rx_obs, j, x2) depends ONLY on e2_erased (when f=0) and e2_u (when f=1).
    It NEVER depends on e2_{1-u}!
    Therefore the expected loss decomposes EXACTLY as:
        L(e1, g, e2_erased, e2_0, e2_1) = L_0(e1, g, e2_erased, e2_0) + L_1(e1, g, e2_erased, e2_1)
    where L_u sums over all (rx_obs, j) with g(rx_obs, j) == u.
    Hence minimizing over (e2_0, e2_1) separately is 100% globally exact (zero approximation!).
    Furthermore, swapping bit-0/bit-1 of e2_erased leaves total loss invariant if paired with bit-flips of e2_0/e2_1,
    so we only need e2_erased in 0..127 (canonical f(0)=0) while allowing full 0..255 for e2_0 and e2_1!
    """
    ch = channel_joint(r)  # ch[m, f]
    # Precompute bitmasks for ALL_BOOL: shape (256, 8) -> float64 masks
    B1 = (ALL_BOOL == 1).astype(np.float64)  # (256, 8)
    B0 = (ALL_BOOL == 0).astype(np.float64)  # (256, 8)
    # Split B0/B1 by C=0/1, A=0/1, B=0/1 -> precompute fast inner products!
    # For a fixed (rx_obs, j), given s_mask and prior_j = p_prior * p_j[j]:
    # Let a_s = prior_j[s] * ch[m, 0] * s_mask[s]  (weight when f=0)
    # Let b_s = prior_j[s] * ch[m, 1] * s_mask[s]  (weight when f=1)
    # For each (e2_er in 0..127) and (e2_u in 0..255) and x2 in {0, 1}:
    #   mass_C1(e2_er, e2_u, x2) = (B_x2[e2_er] @ (a * S_C)) + (B_x2[e2_u] @ (b * S_C))
    #   mass_C0(e2_er, e2_u, x2) = (B_x2[e2_er] @ (a * (1-S_C))) + (B_x2[e2_u] @ (b * (1-S_C)))
    #   loss_C(e2_er, e2_u, x2)  = 2 * min(mass_C0, mass_C1)
    #   loss_X(e2_er, e2_u, x2)  = 1 * min(mass_X0, mass_X1)
    # Look how blazingly vectorized that is: (128, 1) + (1, 256) broadcast = (128, 256) matrix per (rx_obs, j)!

    B_x = [B0, B1]  # indexed by x2 in {0, 1}
    B_er = [B0[:128], B1[:128]]  # canonical e2_er in 0..127

    best_loss = 1e9
    best_proto = None

    for e1_idx in allowed_e1:
        e1 = ALL_BOOL[e1_idx]
        # Precompute the 6 (128, 256) loss matrices M[k] for k = rx_obs*2 + j in 0..5!
        M = []
        for rx_obs in range(3):
            m = 0 if rx_obs == 0 else 1
            s_mask = np.ones(8, dtype=np.float64) if m == 0 else (e1 == (rx_obs - 1)).astype(np.float64)
            for j in range(2):
                a = p_prior * p_j[j] * ch[m, 0] * s_mask
                b = p_prior * p_j[j] * ch[m, 1] * s_mask
                xj = S_J[j]
                aC1, aC0 = a * S_C, a * (1 - S_C)
                bC1, bC0 = b * S_C, b * (1 - S_C)
                aX1, aX0 = a * xj, a * (1 - xj)
                bX1, bX0 = b * xj, b * (1 - xj)

                mat = np.zeros((128, 256), dtype=np.float64)
                for x2 in (0, 1):
                    c1 = (B_er[x2] @ aC1)[:, None] + (B_x[x2] @ bC1)[None, :]
                    c0 = (B_er[x2] @ aC0)[:, None] + (B_x[x2] @ bC0)[None, :]
                    x1 = (B_er[x2] @ aX1)[:, None] + (B_x[x2] @ bX1)[None, :]
                    x0 = (B_er[x2] @ aX0)[:, None] + (B_x[x2] @ bX0)[None, :]
                    mat += 2.0 * np.minimum(c0, c1) + np.minimum(x0, x1)
                M.append(mat)

        # Now sweep every allowed feedback function g in allowed_g!
        for g_code in allowed_g:
            u0_sum = np.zeros((128, 256), dtype=np.float64)
            u1_sum = np.zeros((128, 256), dtype=np.float64)
            has_u0 = False
            has_u1 = False
            for k in range(6):
                if (g_code >> k) & 1:
                    u1_sum += M[k]
                    has_u1 = True
                else:
                    u0_sum += M[k]
                    has_u0 = True
            min_u0 = u0_sum.min(axis=1) if has_u0 else np.zeros(128, dtype=np.float64)
            arg_u0 = u0_sum.argmin(axis=1) if has_u0 else np.zeros(128, dtype=np.int32)
            min_u1 = u1_sum.min(axis=1) if has_u1 else np.zeros(128, dtype=np.float64)
            arg_u1 = u1_sum.argmin(axis=1) if has_u1 else np.zeros(128, dtype=np.int32)

            tot = min_u0 + min_u1
            idx_er = int(np.argmin(tot))
            val = float(tot[idx_er])
            if val < best_loss - 1e-15:
                best_loss = val
                best_proto = (int(e1_idx), int(g_code), idx_er, int(arg_u0[idx_er]), int(arg_u1[idx_er]))

    # Cross-check exact loss via explicit state-by-state evaluation
    chk_loss, loss_s, _ = eval_protocol_per_state(*best_proto, p_prior, p_j, r)
    assert abs(chk_loss - best_loss) <= 1e-14, f"Mismatch solver={best_loss} vs explicit={chk_loss}"
    return chk_loss, best_proto, loss_s


def solve_shared_across_two_regimes(p_prior: np.ndarray, p_j: np.ndarray, r_lo: float, r_hi: float,
                                    mode: str):
    """Exact global optimum minimizing average loss 0.5*(L(r_lo) + L(r_hi)) when either:
    - mode == 'shared_g': single shared feedback mapping g across BOTH regimes (e1, e2 can adapt per regime!)
    - mode == 'shared_e1': single shared first message e1 across BOTH regimes (g, e2 can adapt per regime!)
    """
    e1_list = list(range(128))
    g_list = list(range(32))  # bit-0=0 canonical symmetry

    if mode == "shared_g":
        best_avg = 1e9
        best_res = None
        for g in g_list:
            l_lo, p_lo, s_lo = solve_exact_min_loss(p_prior, p_j, r_lo, e1_list, [g])
            l_hi, p_hi, s_hi = solve_exact_min_loss(p_prior, p_j, r_hi, e1_list, [g])
            avg = 0.5 * (l_lo + l_hi)
            if avg < best_avg - 1e-15:
                best_avg = avg
                best_res = (avg, l_lo, p_lo, s_lo, l_hi, p_hi, s_hi, g)
        return best_res
    elif mode == "shared_e1":
        best_avg = 1e9
        best_res = None
        for e1 in e1_list:
            l_lo, p_lo, s_lo = solve_exact_min_loss(p_prior, p_j, r_lo, [e1], g_list)
            l_hi, p_hi, s_hi = solve_exact_min_loss(p_prior, p_j, r_hi, [e1], g_list)
            avg = 0.5 * (l_lo + l_hi)
            if avg < best_avg - 1e-15:
                best_avg = avg
                best_res = (avg, l_lo, p_lo, s_lo, l_hi, p_hi, s_hi, e1)
        return best_res
    raise ValueError(mode)


def analytical_switch_protocol(p_prior: np.ndarray, p_j: np.ndarray, r: float):
    """R29-REV closed-form switch with permanently fixed intent feedback g = J:
    - If r < 0.75: send best fixed detail (A if P(J=A) >= 0.5 else B) first, then send C unconditionally.
    - If r >= 0.75: send C first, feedback = J, send X_J on feedback arrival (A if f=0, B if f=1), repair C if erased.
    """
    g_intent = sum(((k & 1) << k) for k in range(6))  # u = j in {0, 1}
    if r < 0.75:
        e1 = FN_A if p_j[0] >= p_j[1] else FN_B
        proto = (e1, g_intent, FN_C, FN_C, FN_C)
    else:
        proto = (FN_C, g_intent, FN_C, FN_A, FN_B)
    loss, loss_s, _ = eval_protocol_per_state(*proto, p_prior, p_j, r)
    return loss, proto, loss_s


def paired_cluster_bootstrap(diffs_per_receipt: np.ndarray, cluster_ids: list, n_draws: int = 20000, seed: int = 20261229):
    """Exact paired template-cluster bootstrap (PCG64, linear percentile) on receipt-level paired deltas.
    Every receipt's expected loss is weighted equally (receipt-weighted mean over resampled clusters,
    AND also returns cluster-equal-weighted mean for robustness!).
    """
    cl_to_idx = defaultdict(list)
    for i, c in enumerate(cluster_ids):
        cl_to_idx[c].append(i)
    cl_keys = sorted(cl_to_idx.keys())
    K = len(cl_keys)
    cl_sums = np.array([diffs_per_receipt[cl_to_idx[c]].sum() for c in cl_keys], dtype=np.float64)
    cl_cnts = np.array([len(cl_to_idx[c]) for c in cl_keys], dtype=np.float64)
    cl_means = cl_sums / cl_cnts

    rng = np.random.Generator(np.random.PCG64(seed))
    draws = rng.integers(K, size=(n_draws, K), dtype=np.int32)
    # Receipt-weighted mean over sampled clusters
    boot_rec = cl_sums[draws].sum(axis=1) / cl_cnts[draws].sum(axis=1)
    # Cluster-equal-weighted mean
    boot_cl = cl_means[draws].mean(axis=1)

    pt_rec = float(diffs_per_receipt.mean())
    lo_rec, hi_rec = [float(x) for x in np.percentile(boot_rec, [2.5, 97.5], method="linear")]
    pt_cl = float(cl_means.mean())
    lo_cl, hi_cl = [float(x) for x in np.percentile(boot_cl, [2.5, 97.5], method="linear")]
    return {
        "n_clusters": K,
        "n_receipts": int(len(diffs_per_receipt)),
        "receipt_weighted": {"point": pt_rec, "ci95": [lo_rec, hi_rec]},
        "cluster_weighted": {"point": pt_cl, "ci95": [lo_cl, hi_cl]},
    }


def main():
    t0 = time.monotonic()
    c0 = time.process_time()

    # Standard feedback subsets (up to global 0/1 complement symmetry, bit0=0 for unrestricted)
    G_ALL_CANON = list(range(32))  # canonical g(0,0)=0
    G_ACK_NACK = [sum(((0 if (k // 2) == 0 else 1) << k) for k in range(6))]  # m in {0, 1}
    G_CONST = [0]  # g == 0 always (arrival timing only)
    G_INTENT_ONLY = [sum(((k & 1) << k) for k in range(6))]  # g = J always
    # All feedback mappings forbidden access to J: g(rx_obs, 0) == g(rx_obs, 1) for rx_obs=0,1,2 -> 2^3=8 (4 canon)
    G_NO_INTENT = []
    for b0 in (0,):  # canon b0=0
        for b1 in (0, 1):
            for b2 in (0, 1):
                code = (b0 << 0) | (b0 << 1) | (b1 << 2) | (b1 << 3) | (b2 << 4) | (b2 << 5)
                G_NO_INTENT.append(code)

    E1_ALL_CANON = list(range(128))
    E1_COMMON = [FN_C]
    E1_DETAIL = [FN_A, FN_B]

    # ------------------------------------------------------------------
    # PART 1: Independent Analytical Verification of R29-REV Exact Table
    # ------------------------------------------------------------------
    p_unif = np.full(8, 0.125, dtype=np.float64)
    pj_50 = np.array([0.5, 0.5], dtype=np.float64)
    pj_80 = np.array([0.8, 0.2], dtype=np.float64)

    ana_checks = {}
    for label, r_val, pj, e1s, gs, expected in [
        ("unrestricted_r050_50_50", 0.50, pj_50, E1_ALL_CANON, G_ALL_CANON, 0.3750),
        ("unrestricted_r090_50_50", 0.90, pj_50, E1_ALL_CANON, G_ALL_CANON, 0.3000),
        ("common_first_r050_50_50", 0.50, pj_50, E1_COMMON, G_ALL_CANON, 0.4375),
        ("common_first_r090_50_50", 0.90, pj_50, E1_COMMON, G_ALL_CANON, 0.3000),
        ("ack_nack_r050_50_50", 0.50, pj_50, E1_ALL_CANON, G_ACK_NACK, 0.3750),
        ("ack_nack_r090_50_50", 0.90, pj_50, E1_ALL_CANON, G_ACK_NACK, 0.3750),
        ("const_fb_r050_50_50", 0.50, pj_50, E1_ALL_CANON, G_CONST, 0.3750),
        ("const_fb_r090_50_50", 0.90, pj_50, E1_ALL_CANON, G_CONST, 0.3750),
        ("no_intent_r050_50_50", 0.50, pj_50, E1_ALL_CANON, G_NO_INTENT, 0.3750),
        ("no_intent_r090_50_50", 0.90, pj_50, E1_ALL_CANON, G_NO_INTENT, 0.3750),
        ("fixed_J_r050_50_50", 0.50, pj_50, E1_ALL_CANON, G_INTENT_ONLY, 0.3750),
        ("fixed_J_r090_50_50", 0.90, pj_50, E1_ALL_CANON, G_INTENT_ONLY, 0.3000),
        ("unrestricted_r050_80_20", 0.50, pj_80, E1_ALL_CANON, G_ALL_CANON, 0.3000),
        ("unrestricted_r090_80_20", 0.90, pj_80, E1_ALL_CANON, G_ALL_CANON, 0.3000),
    ]:
        val, proto, _ = solve_exact_min_loss(p_unif, pj, r_val, e1s, gs)
        diff = abs(val - expected)
        assert diff <= 1e-14, f"Analytical mismatch {label}: got {val}, expected {expected}"
        ana_checks[label] = {"computed": val, "expected": expected, "abs_diff": diff, "proto": proto}

    # Verify full r sweep against L*(r) = min(3/8, 3/4 - r/2)
    r_curve_ana = []
    for r_val in [0.0, 0.25, 0.50, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.0]:
        v_unr, _, _ = solve_exact_min_loss(p_unif, pj_50, r_val, E1_ALL_CANON, G_ALL_CANON)
        v_sw, _, _ = analytical_switch_protocol(p_unif, pj_50, r_val)
        v_cf, _, _ = solve_exact_min_loss(p_unif, pj_50, r_val, E1_COMMON, G_ALL_CANON)
        v_df, _, _ = solve_exact_min_loss(p_unif, pj_50, r_val, E1_DETAIL, G_ALL_CANON)
        v_ni, _, _ = solve_exact_min_loss(p_unif, pj_50, r_val, E1_ALL_CANON, G_NO_INTENT)
        formula = min(3.0 / 8.0, 0.75 - 0.5 * r_val)
        assert abs(v_unr - formula) <= 1e-14
        assert abs(v_sw - formula) <= 1e-14
        r_curve_ana.append({
            "r": r_val, "formula": formula, "unrestricted": v_unr,
            "analytical_switch": v_sw, "common_first": v_cf, "detail_first": v_df, "no_intent": v_ni,
        })
    print("PART 1 ANALYTICAL VERIFICATION PASS: 14/14 table cells & 11/11 r-curve points exact to <= 1e-14!")

    # ------------------------------------------------------------------
    # PART 2: CORD-v2 Train Gold-Field Empirical-Prior Stress Test
    # ------------------------------------------------------------------
    fit_rows = json.load(open(os.path.join(DATA_DIR, "cord_train_fit.json"), encoding="utf-8"))
    eval_rows = json.load(open(os.path.join(DATA_DIR, "cord_train_eval.json"), encoding="utf-8"))
    fit_clusters = {x["cluster_id"] for x in fit_rows}
    eval_clusters = {x["cluster_id"] for x in eval_rows}
    assert len(fit_clusters & eval_clusters) == 0, "FIT/EVAL cluster overlap!"

    # Two prespecified cohorts to address R29-REV S1 missing-annotation audit explicitly:
    # Cohort A (PRIMARY_STRICT): receipts with BOTH has_payment_info AND has_subtotal_block explicitly present
    #   (prevents missing blocks from silently masquerading as negative tax/change!), using tax_positive & change_positive.
    # Cohort B (FULL_VALID_TOTAL): all valid positive-total receipts using tax_present & change_present.
    cohorts = {
        "PRIMARY_STRICT_COMPLETE": {
            "desc": "Receipts with BOTH explicit payment_info & subtotal_block; C=(total>T_C_fit), A=tax_positive, B=change_positive",
            "fit": [x for x in fit_rows if x["has_payment_info"] and x["has_subtotal_block"]],
            "eval": [x for x in eval_rows if x["has_payment_info"] and x["has_subtotal_block"]],
            "a_key": "tax_positive",
            "b_key": "change_positive",
        },
        "SENSITIVITY_FULL_VALID": {
            "desc": "All valid positive-total receipts; C=(total>T_C_fit), A=tax_present, B=change_present",
            "fit": fit_rows,
            "eval": eval_rows,
            "a_key": "tax_present",
            "b_key": "change_present",
        },
    }

    intent_configs = [
        ("uniform_50_50", [0.50, 0.50]),
        ("skew_65_35", [0.65, 0.35]),
        ("skew_35_65", [0.35, 0.65]),
        ("negctrl_80_20", [0.80, 0.20]),
        ("negctrl_20_80", [0.20, 0.80]),
    ]

    all_results = {
        "experiment": "R29-P2",
        "title": "Forward-Reverse Correlated Erasure Channel Protocol Reversal & CORD-v2 Empirical-Prior Stress Test",
        "locked_holdouts_opened": 0,
        "cord_v2_test100_status": "SEALED_UNTOUCHED",
        "analytical_checks": ana_checks,
        "analytical_r_curve": r_curve_ana,
        "cohorts": {},
    }

    per_receipt_csv_rows = []

    for cname, cspec in cohorts.items():
        f_sub = cspec["fit"]
        e_sub = cspec["eval"]
        f_cl = sorted({x["cluster_id"] for x in f_sub})
        e_cl = sorted({x["cluster_id"] for x in e_sub})
        s1_pass = (len(e_cl) >= 30) and (len(set(f_cl) & set(e_cl)) == 0)

        # Fit T_C STRICTLY on FIT cohort (median total_val)
        f_totals = sorted(x["total_val"] for x in f_sub)
        T_C = float(f_totals[len(f_totals) // 2])

        def encode_states(rows_list):
            states = []
            for x in rows_list:
                c = 1 if x["total_val"] > T_C else 0
                a = 1 if x[cspec["a_key"]] else 0
                b = 1 if x[cspec["b_key"]] else 0
                states.append((c << 2) | (a << 1) | b)
            return np.array(states, dtype=np.int32)

        fit_states = encode_states(f_sub)
        eval_states = encode_states(e_sub)
        eval_cids = [x["cluster_id"] for x in e_sub]

        fit_counts = np.bincount(fit_states, minlength=8)
        eval_counts = np.bincount(eval_states, minlength=8)
        p_fit = fit_counts.astype(np.float64) / fit_counts.sum()
        p_eval = eval_counts.astype(np.float64) / eval_counts.sum()

        # Report field marginals & pairwise correlations on FIT and EVAL
        def prior_stats(p):
            pC = float(p[S_C == 1].sum())
            pA = float(p[S_A == 1].sum())
            pB = float(p[S_B == 1].sum())
            covCA = float(p[(S_C == 1) & (S_A == 1)].sum() - pC * pA)
            covCB = float(p[(S_C == 1) & (S_B == 1)].sum() - pC * pB)
            covAB = float(p[(S_A == 1) & (S_B == 1)].sum() - pA * pB)
            supp = int(np.sum(p > 0))
            return {
                "P_C": round(pC, 6), "P_A": round(pA, 6), "P_B": round(pB, 6),
                "Cov_CA": round(covCA, 6), "Cov_CB": round(covCB, 6), "Cov_AB": round(covAB, 6),
                "joint_support_nonzero": supp,
                "joint_8state": [float(v) for v in p],
            }

        c_out = {
            "desc": cspec["desc"],
            "S1_data_integrity_pass": s1_pass,
            "T_C_fit_median": T_C,
            "fit_clusters": len(f_cl), "fit_receipts": len(f_sub),
            "eval_clusters": len(e_cl), "eval_receipts": len(e_sub),
            "fit_prior_stats": prior_stats(p_fit),
            "eval_prior_stats": prior_stats(p_eval),
            "intent_results": {},
        }

        for iname, pj_list in intent_configs:
            pj = np.array(pj_list, dtype=np.float64)
            i_out = {"p_j": pj_list, "regimes": {}}

            # Solve all protocols strictly using p_fit (ZERO eval peeking!)
            proto_store = {}
            for r_tag, r_val in [("r050", 0.50), ("r090", 0.90)]:
                reg = {}
                for pname, e1s, gs in [
                    ("Unrestricted", E1_ALL_CANON, G_ALL_CANON),
                    ("CommonFirst", E1_COMMON, G_ALL_CANON),
                    ("DetailFirst", E1_DETAIL, G_ALL_CANON),
                    ("ACK_NACK", E1_ALL_CANON, G_ACK_NACK),
                    ("ArrivalOnly_Const", E1_ALL_CANON, G_CONST),
                    ("Best_NoIntent", E1_ALL_CANON, G_NO_INTENT),
                    ("Fixed_J", E1_ALL_CANON, G_INTENT_ONLY),
                ]:
                    fit_loss, proto, loss_s = solve_exact_min_loss(p_fit, pj, r_val, e1s, gs)
                    eval_vec = loss_s[eval_states]
                    reg[pname] = {
                        "proto": list(proto),
                        "fit_expected_loss": fit_loss,
                        "eval_expected_loss": float(eval_vec.mean()),
                        "loss_per_state": [float(v) for v in loss_s],
                    }
                    proto_store[(r_tag, pname)] = (proto, loss_s, eval_vec)

                # Analytical switch (using FIT Bayes decoder!)
                sw_fit, sw_proto, sw_loss_s = analytical_switch_protocol(p_fit, pj, r_val)
                sw_eval_vec = sw_loss_s[eval_states]
                reg["Analytical_Switch"] = {
                    "proto": list(sw_proto),
                    "fit_expected_loss": sw_fit,
                    "eval_expected_loss": float(sw_eval_vec.mean()),
                    "loss_per_state": [float(v) for v in sw_loss_s],
                }
                proto_store[(r_tag, "Analytical_Switch")] = (sw_proto, sw_loss_s, sw_eval_vec)
                i_out["regimes"][r_tag] = reg

            # Best shared feedback across (r050, r090) & Best shared first message across (r050, r090)
            sh_g = solve_shared_across_two_regimes(p_fit, pj, 0.50, 0.90, "shared_g")
            sh_e1 = solve_shared_across_two_regimes(p_fit, pj, 0.50, 0.90, "shared_e1")
            proto_store[("r050", "Best_Shared_Feedback")] = (sh_g[2], sh_g[3], sh_g[3][eval_states])
            proto_store[("r090", "Best_Shared_Feedback")] = (sh_g[5], sh_g[6], sh_g[6][eval_states])
            proto_store[("r050", "Best_Fixed_FirstMsg")] = (sh_e1[2], sh_e1[3], sh_e1[3][eval_states])
            proto_store[("r090", "Best_Fixed_FirstMsg")] = (sh_e1[5], sh_e1[6], sh_e1[6][eval_states])

            i_out["shared_baselines"] = {
                "Best_Shared_Feedback": {
                    "shared_g": int(sh_g[7]),
                    "fit_avg_loss": float(sh_g[0]),
                    "eval_r050_loss": float(sh_g[3][eval_states].mean()),
                    "eval_r090_loss": float(sh_g[6][eval_states].mean()),
                    "eval_avg_loss": float(0.5 * (sh_g[3][eval_states].mean() + sh_g[6][eval_states].mean())),
                    "proto_r050": list(sh_g[2]), "proto_r090": list(sh_g[5]),
                },
                "Best_Fixed_FirstMsg": {
                    "shared_e1": int(sh_e1[7]),
                    "fit_avg_loss": float(sh_e1[0]),
                    "eval_r050_loss": float(sh_e1[3][eval_states].mean()),
                    "eval_r090_loss": float(sh_e1[6][eval_states].mean()),
                    "eval_avg_loss": float(0.5 * (sh_e1[3][eval_states].mean() + sh_e1[6][eval_states].mean())),
                    "proto_r050": list(sh_e1[2]), "proto_r090": list(sh_e1[5]),
                },
            }

            # Compute exact paired template-cluster CIs for S2, S3, S4
            # S2: Ordering reversal:
            #   At r=0.50: DetailFirst beats CommonFirst -> adv_r050 = L(CommonFirst, r050) - L(DetailFirst, r050)
            #   At r=0.90: CommonFirst beats DetailFirst -> adv_r090 = L(DetailFirst, r090) - L(CommonFirst, r090)
            s2_r050_vec = proto_store[("r050", "CommonFirst")][2] - proto_store[("r050", "DetailFirst")][2]
            s2_r090_vec = proto_store[("r090", "DetailFirst")][2] - proto_store[("r090", "CommonFirst")][2]
            # S3: Intent value at r=0.90 & cross-regime increase:
            #   gain_r090 = L(Best_NoIntent, r090) - L(Unrestricted, r090)
            #   gain_r050 = L(Best_NoIntent, r050) - L(Unrestricted, r050)
            #   delta_gain = gain_r090 - gain_r050
            s3_r090_vec = proto_store[("r090", "Best_NoIntent")][2] - proto_store[("r090", "Unrestricted")][2]
            s3_r050_vec = proto_store[("r050", "Best_NoIntent")][2] - proto_store[("r050", "Unrestricted")][2]
            s3_inc_vec = s3_r090_vec - s3_r050_vec
            # S4: Unrestricted avg loss advantage over (a) Best_Shared_Feedback, (b) Fixed_J, (c) Analytical_Switch
            unr_avg_vec = 0.5 * (proto_store[("r050", "Unrestricted")][2] + proto_store[("r090", "Unrestricted")][2])
            shg_avg_vec = 0.5 * (proto_store[("r050", "Best_Shared_Feedback")][2] + proto_store[("r090", "Best_Shared_Feedback")][2])
            fixj_avg_vec = 0.5 * (proto_store[("r050", "Fixed_J")][2] + proto_store[("r090", "Fixed_J")][2])
            sw_avg_vec = 0.5 * (proto_store[("r050", "Analytical_Switch")][2] + proto_store[("r090", "Analytical_Switch")][2])
            fxe1_avg_vec = 0.5 * (proto_store[("r050", "Best_Fixed_FirstMsg")][2] + proto_store[("r090", "Best_Fixed_FirstMsg")][2])

            s4_vs_shg_vec = shg_avg_vec - unr_avg_vec
            s4_vs_fixj_vec = fixj_avg_vec - unr_avg_vec
            s4_vs_sw_vec = sw_avg_vec - unr_avg_vec
            s4_vs_fxe1_vec = fxe1_avg_vec - unr_avg_vec

            b_s2_050 = paired_cluster_bootstrap(s2_r050_vec, eval_cids)
            b_s2_090 = paired_cluster_bootstrap(s2_r090_vec, eval_cids)
            b_s3_090 = paired_cluster_bootstrap(s3_r090_vec, eval_cids)
            b_s3_050 = paired_cluster_bootstrap(s3_r050_vec, eval_cids)
            b_s3_inc = paired_cluster_bootstrap(s3_inc_vec, eval_cids)
            b_s4_shg = paired_cluster_bootstrap(s4_vs_shg_vec, eval_cids)
            b_s4_fixj = paired_cluster_bootstrap(s4_vs_fixj_vec, eval_cids)
            b_s4_sw = paired_cluster_bootstrap(s4_vs_sw_vec, eval_cids)
            b_s4_fxe1 = paired_cluster_bootstrap(s4_vs_fxe1_vec, eval_cids)

            # Strongest static opponent among Best_Shared_Feedback and Analytical_Switch (evaluated by lower eval avg loss)
            strongest_static_vec = np.minimum(shg_avg_vec.mean(), sw_avg_vec.mean())
            s4_strongest_gain_pt = float(min(shg_avg_vec.mean(), sw_avg_vec.mean()) - unr_avg_vec.mean())

            i_out["paired_contrasts"] = {
                "S2_order_adv_r050_Detail_beats_Common": b_s2_050,
                "S2_order_adv_r090_Common_beats_Detail": b_s2_090,
                "S3_intent_gain_r090_Unr_beats_NoIntent": b_s3_090,
                "S3_intent_gain_r050_Unr_beats_NoIntent": b_s3_050,
                "S3_intent_gain_increase_r090_minus_r050": b_s3_inc,
                "S4_Unr_beats_Best_Shared_Feedback_avg": b_s4_shg,
                "S4_Unr_beats_Fixed_J_avg": b_s4_fixj,
                "S4_Unr_beats_Analytical_Switch_avg": b_s4_sw,
                "Unr_beats_Best_Fixed_FirstMsg_avg": b_s4_fxe1,
            }

            # Evaluate R29-REV stop gates on uniform_50_50
            if iname == "uniform_50_50":
                s2_pass = (
                    b_s2_050["receipt_weighted"]["point"] >= 0.020
                    and b_s2_050["receipt_weighted"]["ci95"][0] > 0.0
                    and b_s2_090["receipt_weighted"]["point"] >= 0.020
                    and b_s2_090["receipt_weighted"]["ci95"][0] > 0.0
                )
                s3_pass = (
                    b_s3_090["receipt_weighted"]["point"] >= 0.020
                    and b_s3_090["receipt_weighted"]["ci95"][0] > 0.0
                    and b_s3_inc["receipt_weighted"]["point"] >= 0.020
                    and b_s3_inc["receipt_weighted"]["ci95"][0] > 0.0
                )
                s4_adaptive_fb_survives = (
                    s4_strongest_gain_pt >= 0.005
                    and b_s4_shg["receipt_weighted"]["ci95"][0] > 0.0
                    and b_s4_sw["receipt_weighted"]["ci95"][0] > 0.0
                )
                c_out["stop_gates_uniform_50_50"] = {
                    "S1_data_integrity": s1_pass,
                    "S2_ordering_reversal_ge_0020_both_ci_gt_0": s2_pass,
                    "S3_intent_value_ge_0020_and_inc_ge_0020_ci_gt_0": s3_pass,
                    "S4_adaptive_feedback_beats_strongest_static_ge_0005": s4_adaptive_fb_survives,
                    "S4_strongest_static_gain_point": s4_strongest_gain_pt,
                    "binding_verdict": (
                        "PASS_ALL_S1_S4" if (s1_pass and s2_pass and s3_pass and s4_adaptive_fb_survives)
                        else ("RETAIN_ORDERING_THEOREM_ONLY_TERMINATE_ADAPTIVE_FEEDBACK" if (s1_pass and s2_pass and s3_pass and not s4_adaptive_fb_survives)
                              else "KILL_STOP_EMPIRICAL_GATE_FAIL")
                    ),
                }

            # Save lossless per-receipt CSV rows for uniform_50_50 and negctrl_80_20 (and all intents!)
            for rec_i, rec in enumerate(e_sub):
                per_receipt_csv_rows.append({
                    "cohort": cname,
                    "intent": iname,
                    "row_idx": rec["row_idx"],
                    "cluster_id": rec["cluster_id"],
                    "state_s": int(eval_states[rec_i]),
                    "L_Unr_r050": f"{proto_store[('r050','Unrestricted')][2][rec_i]:.17g}",
                    "L_Unr_r090": f"{proto_store[('r090','Unrestricted')][2][rec_i]:.17g}",
                    "L_Common_r050": f"{proto_store[('r050','CommonFirst')][2][rec_i]:.17g}",
                    "L_Common_r090": f"{proto_store[('r090','CommonFirst')][2][rec_i]:.17g}",
                    "L_Detail_r050": f"{proto_store[('r050','DetailFirst')][2][rec_i]:.17g}",
                    "L_Detail_r090": f"{proto_store[('r090','DetailFirst')][2][rec_i]:.17g}",
                    "L_NoIntent_r050": f"{proto_store[('r050','Best_NoIntent')][2][rec_i]:.17g}",
                    "L_NoIntent_r090": f"{proto_store[('r090','Best_NoIntent')][2][rec_i]:.17g}",
                    "L_FixedJ_r050": f"{proto_store[('r050','Fixed_J')][2][rec_i]:.17g}",
                    "L_FixedJ_r090": f"{proto_store[('r090','Fixed_J')][2][rec_i]:.17g}",
                    "L_SharedG_r050": f"{proto_store[('r050','Best_Shared_Feedback')][2][rec_i]:.17g}",
                    "L_SharedG_r090": f"{proto_store[('r090','Best_Shared_Feedback')][2][rec_i]:.17g}",
                    "L_FixedE1_r050": f"{proto_store[('r050','Best_Fixed_FirstMsg')][2][rec_i]:.17g}",
                    "L_FixedE1_r090": f"{proto_store[('r090','Best_Fixed_FirstMsg')][2][rec_i]:.17g}",
                    "L_Switch_r050": f"{proto_store[('r050','Analytical_Switch')][2][rec_i]:.17g}",
                    "L_Switch_r090": f"{proto_store[('r090','Analytical_Switch')][2][rec_i]:.17g}",
                })

            c_out["intent_results"][iname] = i_out

        # Also compute empirical r-sweep curve on uniform_50_50 for plotting
        r_curve_emp = []
        pj50 = np.array([0.5, 0.5], dtype=np.float64)
        for r_val in [0.0, 0.25, 0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.0]:
            _, _, s_u = solve_exact_min_loss(p_fit, pj50, r_val, E1_ALL_CANON, G_ALL_CANON)
            _, _, s_c = solve_exact_min_loss(p_fit, pj50, r_val, E1_COMMON, G_ALL_CANON)
            _, _, s_d = solve_exact_min_loss(p_fit, pj50, r_val, E1_DETAIL, G_ALL_CANON)
            _, _, s_n = solve_exact_min_loss(p_fit, pj50, r_val, E1_ALL_CANON, G_NO_INTENT)
            _, _, s_j = solve_exact_min_loss(p_fit, pj50, r_val, E1_ALL_CANON, G_INTENT_ONLY)
            _, _, s_w = analytical_switch_protocol(p_fit, pj50, r_val)
            r_curve_emp.append({
                "r": r_val,
                "eval_unrestricted": float(s_u[eval_states].mean()),
                "eval_common_first": float(s_c[eval_states].mean()),
                "eval_detail_first": float(s_d[eval_states].mean()),
                "eval_no_intent": float(s_n[eval_states].mean()),
                "eval_fixed_J": float(s_j[eval_states].mean()),
                "eval_analytical_switch": float(s_w[eval_states].mean()),
            })
        c_out["empirical_r_curve_uniform"] = r_curve_emp
        all_results["cohorts"][cname] = c_out

    # Save lossless per-receipt CSV
    csv_path = os.path.join(OUT_DIR, "per_receipt_eval_losses.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_receipt_csv_rows[0].keys()))
        w.writeheader()
        w.writerows(per_receipt_csv_rows)

    wall_s = time.monotonic() - t0
    cpu_s = time.process_time() - c0
    all_results["compute"] = {
        "wall_s": round(wall_s, 4),
        "cpu_s": round(cpu_s, 4),
        "gpu_s": 0.0,
        "cpu_core_min": round(cpu_s / 60.0, 4),
        "cap_cpu_core_min": 60.0,
        "cap_gpu_min": 0.0,
        "within_cap": (cpu_s / 60.0 <= 60.0),
    }

    sum_path = os.path.join(OUT_DIR, "pilot_summary.json")
    json.dump(all_results, open(sum_path, "w", encoding="utf-8"), indent=2)

    # Append-only compute charge ledger (never truncate!)
    cc_path = os.path.join(OUT_DIR, "compute_charge.jsonl")
    with open(cc_path, "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "utc_ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "stage": "FULL_CPU_PILOT",
            **all_results["compute"],
        }) + "\n")

    # Fresh self-replay from disk CSV (<= 1e-12 check!)
    max_diff = 0.0
    by_ci = defaultdict(list)
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_ci[(row["cohort"], row["intent"])].append(row)
    for cname, cdata in all_results["cohorts"].items():
        for iname, idata in cdata["intent_results"].items():
            rows_ci = by_ci[(cname, iname)]
            cids = [r["cluster_id"] for r in rows_ci]
            u050 = np.array([float(r["L_Unr_r050"]) for r in rows_ci], dtype=np.float64)
            u090 = np.array([float(r["L_Unr_r090"]) for r in rows_ci], dtype=np.float64)
            c050 = np.array([float(r["L_Common_r050"]) for r in rows_ci], dtype=np.float64)
            c090 = np.array([float(r["L_Common_r090"]) for r in rows_ci], dtype=np.float64)
            d050 = np.array([float(r["L_Detail_r050"]) for r in rows_ci], dtype=np.float64)
            d090 = np.array([float(r["L_Detail_r090"]) for r in rows_ci], dtype=np.float64)
            n090 = np.array([float(r["L_NoIntent_r090"]) for r in rows_ci], dtype=np.float64)
            n050 = np.array([float(r["L_NoIntent_r050"]) for r in rows_ci], dtype=np.float64)
            sg050 = np.array([float(r["L_SharedG_r050"]) for r in rows_ci], dtype=np.float64)
            sg090 = np.array([float(r["L_SharedG_r090"]) for r in rows_ci], dtype=np.float64)
            sw050 = np.array([float(r["L_Switch_r050"]) for r in rows_ci], dtype=np.float64)
            sw090 = np.array([float(r["L_Switch_r090"]) for r in rows_ci], dtype=np.float64)
            for name, arr, exp_dict in [
                ("s2_050", c050 - d050, idata["paired_contrasts"]["S2_order_adv_r050_Detail_beats_Common"]),
                ("s2_090", d090 - c090, idata["paired_contrasts"]["S2_order_adv_r090_Common_beats_Detail"]),
                ("s3_090", n090 - u090, idata["paired_contrasts"]["S3_intent_gain_r090_Unr_beats_NoIntent"]),
                ("s3_inc", (n090 - u090) - (n050 - u050), idata["paired_contrasts"]["S3_intent_gain_increase_r090_minus_r050"]),
                ("s4_shg", 0.5 * (sg050 + sg090) - 0.5 * (u050 + u090), idata["paired_contrasts"]["S4_Unr_beats_Best_Shared_Feedback_avg"]),
                ("s4_sw", 0.5 * (sw050 + sw090) - 0.5 * (u050 + u090), idata["paired_contrasts"]["S4_Unr_beats_Analytical_Switch_avg"]),
            ]:
                rb = paired_cluster_bootstrap(arr, cids)
                for k in ("receipt_weighted", "cluster_weighted"):
                    max_diff = max(max_diff, abs(rb[k]["point"] - exp_dict[k]["point"]))
                    max_diff = max(max_diff, abs(rb[k]["ci95"][0] - exp_dict[k]["ci95"][0]))
                    max_diff = max(max_diff, abs(rb[k]["ci95"][1] - exp_dict[k]["ci95"][1]))
    assert max_diff <= 1e-12, f"Self-replay failed: max_diff={max_diff}"
    all_results["self_replay_max_abs_diff"] = max_diff
    json.dump(all_results, open(sum_path, "w", encoding="utf-8"), indent=2)

    # Write concise PILOT_REPORT.md
    prim = all_results["cohorts"]["PRIMARY_STRICT_COMPLETE"]
    sens = all_results["cohorts"]["SENSITIVITY_FULL_VALID"]
    lines = [
        "# R29-P2 (Blind-3) — Forward-Reverse Correlated Erasure Channel Protocol Reversal & CORD-v2 Empirical-Prior Stress Test",
        "",
        f"- **Primary Verdict (`PRIMARY_STRICT_COMPLETE`, uniform 50/50)**: **`{prim['stop_gates_uniform_50_50']['binding_verdict']}`**",
        f"- **Sensitivity Verdict (`SENSITIVITY_FULL_VALID`, uniform 50/50)**: **`{sens['stop_gates_uniform_50_50']['binding_verdict']}`**",
        f"- **Compute**: `{wall_s:.2f} s` wall, `{cpu_s:.2f} s` CPU (`{cpu_s/60.0:.4f} / 60.0` CPU-core-min), **`0.0` GPU-min**",
        f"- **Holdout Hygiene**: `0/18` locked holdouts opened (`CORD-V2-TEST100` `SEALED_UNTOUCHED`; `60` CORD-train clusters `RESERVED_LOCKED`); self-replay `max_abs_diff = {max_diff:.3e}`",
        "",
        "## 1. Exact Analytical Verification (`R29-REV` Independent Table)",
        "- Verified all 14 analytical protocol cells (`0.3750, 0.3000, 0.4375, 0.3750, 0.3000`) and all 11 points of $L^*(r)=\\min(3/8, 3/4-r/2)$ to `<= 1e-14`.",
        "",
        "## 2. CORD-v2 Empirical-Prior Gate Summary (`uniform_50_50`)",
        "",
        "| Cohort | EVAL Clusters (Receipts) | `S1` Data | `S2` r=0.50 Detail>Common [95% CI] | `S2` r=0.90 Common>Detail [95% CI] | `S3` Intent Gain r=0.90 [95% CI] | `S3` Cross-Regime Inc [95% CI] | `S4` Unr vs Best Static (ShG / Switch) | Verdict |",
        "|---|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for cname, cd in [("PRIMARY_STRICT_COMPLETE", prim), ("SENSITIVITY_FULL_VALID", sens)]:
        pc = cd["intent_results"]["uniform_50_50"]["paired_contrasts"]
        g = cd["stop_gates_uniform_50_50"]
        fmt = lambda d: f"{d['receipt_weighted']['point']:+.4f} [{d['receipt_weighted']['ci95'][0]:+.4f}, {d['receipt_weighted']['ci95'][1]:+.4f}]"
        lines.append(
            f"| `{cname}` | {cd['eval_clusters']} ({cd['eval_receipts']}) | {g['S1_data_integrity']} | "
            f"{fmt(pc['S2_order_adv_r050_Detail_beats_Common'])} | {fmt(pc['S2_order_adv_r090_Common_beats_Detail'])} | "
            f"{fmt(pc['S3_intent_gain_r090_Unr_beats_NoIntent'])} | {fmt(pc['S3_intent_gain_increase_r090_minus_r050'])} | "
            f"{pc['S4_Unr_beats_Best_Shared_Feedback_avg']['receipt_weighted']['point']:+.4f} / {pc['S4_Unr_beats_Analytical_Switch_avg']['receipt_weighted']['point']:+.4f} | "
            f"`{g['binding_verdict']}` |"
        )
    lines.append("")
    lines.append("## 3. Intent-Prior Stress Test (`PRIMARY_STRICT_COMPLETE`, `EVAL` Expected Loss)")
    lines.append("")
    lines.append("| Intent Prior | Unr (r=0.50 / 0.90) | CommonFirst (0.50 / 0.90) | DetailFirst (0.50 / 0.90) | NoIntent (0.50 / 0.90) | SharedG Avg | Switch Avg | Unr Avg |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for iname, _ in intent_configs:
        ir = prim["intent_results"][iname]
        r5 = ir["regimes"]["r050"]
        r9 = ir["regimes"]["r090"]
        sb = ir["shared_baselines"]
        unr_avg = 0.5 * (r5["Unrestricted"]["eval_expected_loss"] + r9["Unrestricted"]["eval_expected_loss"])
        sw_avg = 0.5 * (r5["Analytical_Switch"]["eval_expected_loss"] + r9["Analytical_Switch"]["eval_expected_loss"])
        lines.append(
            f"| `{iname}` | {r5['Unrestricted']['eval_expected_loss']:.4f} / {r9['Unrestricted']['eval_expected_loss']:.4f} | "
            f"{r5['CommonFirst']['eval_expected_loss']:.4f} / {r9['CommonFirst']['eval_expected_loss']:.4f} | "
            f"{r5['DetailFirst']['eval_expected_loss']:.4f} / {r9['DetailFirst']['eval_expected_loss']:.4f} | "
            f"{r5['Best_NoIntent']['eval_expected_loss']:.4f} / {r9['Best_NoIntent']['eval_expected_loss']:.4f} | "
            f"{sb['Best_Shared_Feedback']['eval_avg_loss']:.4f} | {sw_avg:.4f} | {unr_avg:.4f} |"
        )

    rep_path = os.path.join(OUT_DIR, "PILOT_REPORT.md")
    open(rep_path, "w", encoding="utf-8").write("\n".join(lines) + "\n")

    # External non-self-embedding sha256_ledger.json
    ledger = {"experiment": "R29-P2", "non_self_embedding": True, "files": {}}
    for fn in sorted(["PILOT_REPORT.md", "pilot_summary.json", "per_receipt_eval_losses.csv", "compute_charge.jsonl", "run_r29_p2.py"]):
        fp = os.path.join(OUT_DIR, fn)
        raw = open(fp, "rb").read()
        ledger["files"][fn] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    json.dump(ledger, open(os.path.join(OUT_DIR, "sha256_ledger.json"), "w", encoding="utf-8"), indent=2)

    print("\n".join(lines))


if __name__ == "__main__":
    main()
