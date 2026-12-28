#!/usr/bin/env python3
"""EXP-R8-01 (#4): Random-Deadline Receiver Query Topology Phase Transition vs Certified 3-Level Progressive Coding.

Pre-registered Round 8 Stage 4 Priority-1 experiment:
- Primary clinical dataset: PhysioNet PTB-XL v1.0.3 (DS-EXT-PHYSIONET-PTBXL-103), collapsed strictly to
  1 canonical baseline ECG min(ecg_id) per unique patient_id (train=15,023 / val=1,942 / sealed holdout=1,904).
  Evaluates:
    1. Primary zero-cherry-picking ontology `PTBXL_Clinical8` (8 official top-level SCP diagnostic/form/rhythm/axis flags)
    2. Pre-registered modular multi-domain ontology `PTBXL_Modular4x2` (4 record domains x 2 co-varying attributes)
- Cross-dataset continuous multi-lead waveform companion: UCI 12-Lead Cardiac Arrhythmia (#5), comparing
  `Arrhythmia_ModularLeads4x2` (4 leads x [R>med, T>med]) vs `Arrhythmia_Dispersed8` (8 leads [T>med]).
- Mandatory exact 16-state subset-tree DP self-checks:
    1. F_block at h=0.20 reproduces D_03*=17.25%, D_12*=14.00%, D_21*=18.00% (and Uniform 20.8333% vs 25.00% vs 33.3333%)
    2. F_dense at h=0.20 reproduces D_03*=16.50%, D_12*=23.00%, D_21*=30.00% (to <= 1e-12).
- Compares certified `0+3`, exact `1+2` (all 128 <=2-partitions, certified zero gap), exact `2+1` (all 2,795 <=4-partitions,
  exact zero gap), `ShuffledQuery_1plus2`, and `MixedDirection_FRF` (1-fwd -> 1-rev -> 1-fwd killer baseline).
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, milp

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.r8_exact_stats import (
    enforce_r8_pre_holdout_gate,
    exact_weighted_signflip_test_r8,
    paired_bootstrap_r8,
    protocol_level_paired_diffs_r8,
    sha256_file,
    subgroup_and_mixture_cvar_safety_audit_r8,
    write_lossless_csv_r8,
)

EXP_ID = "EXP-R8-01"
CERT_REL = "rounds/round8/audits/R8_split_verification_report.json"
OUT_DIR_REL = "rounds/round8/experiments/EXP-R8-01"
REQUIRED_GATE_KEYS = [
    "g1_toy_identities_exact",
    "g2_zero_or_tight_opt_cert",
    "g3_clinical8_delta_q_ge_0010",
    "g4_patient_ci95_low_gt_0010",
    "g5_shuffled_query_degrades",
]
REQUIRED_FROZEN_KEYS = [
    "experiment_id",
    "primary_abc",
    "bootstrap_seed",
    "ptbxl_clinical8_model",
    "ptbxl_modular4x2_model",
]

ALL256_BITS = ((np.arange(256)[:, None] >> np.arange(8)[None, :]) & 1).astype(np.int16)


def enumerate_set_partitions_up_to_k(n_items: int, max_k: int) -> list[list[list[int]]]:
    """Enumerate all unlabeled set partitions of {0..n_items-1} into 1..max_k non-empty parts."""
    results: list[list[list[int]]] = []

    def backtrack(idx: int, parts: list[list[int]]) -> None:
        if idx == n_items:
            results.append([list(p) for p in parts])
            return
        for p in parts:
            p.append(idx)
            backtrack(idx + 1, parts)
            p.pop()
        if len(parts) < max_k:
            parts.append([idx])
            backtrack(idx + 1, parts)
            parts.pop()

    backtrack(0, [])
    return results


ALL_128_BIPARTITIONS = enumerate_set_partitions_up_to_k(8, 2)
ALL_2795_QUADPARTITIONS = enumerate_set_partitions_up_to_k(8, 4)
assert len(ALL_128_BIPARTITIONS) == 128
assert len(ALL_2795_QUADPARTITIONS) == 2795


def exact_tree_dp_small_states(states_bits: np.ndarray, probs: np.ndarray, abc: tuple[float, float, float]) -> float:
    """Exact 2^M subset-tree DP for M <= 16 source states (verifies F_block and F_dense to 0 ULP)."""
    m_states, k_tasks = states_bits.shape
    assert m_states <= 16
    a, b, c = abc
    n_mask = 1 << m_states
    p_mat = probs[:, None] * states_bits.astype(np.float64)
    sum_p = np.zeros(n_mask, dtype=np.float64)
    sum_p1 = np.zeros((n_mask, k_tasks), dtype=np.float64)
    for i in range(m_states):
        bit = 1 << i
        sum_p[bit : 2 * bit] = sum_p[:bit] + probs[i]
        sum_p1[bit : 2 * bit] = sum_p1[:bit] + p_mat[i]
    loss_1 = np.minimum(sum_p1, sum_p[:, None] - sum_p1).sum(axis=1) / float(k_tasks)

    t3 = c * loss_1
    t2 = np.zeros(n_mask, dtype=np.float64)
    for mask in range(1, n_mask):
        lsb = mask & -mask
        rem = mask ^ lsb
        best = t3[mask]
        sub = rem
        while True:
            left = sub | lsb
            val = t3[left] + t3[mask ^ left]
            if val < best:
                best = val
            if sub == 0:
                break
            sub = (sub - 1) & rem
        t2[mask] = b * loss_1[mask] + best

    t1 = np.zeros(n_mask, dtype=np.float64)
    for mask in range(1, n_mask):
        lsb = mask & -mask
        rem = mask ^ lsb
        best = t2[mask]
        sub = rem
        while True:
            left = sub | lsb
            val = t2[left] + t2[mask ^ left]
            if val < best:
                best = val
            if sub == 0:
                break
            sub = (sub - 1) & rem
        t1[mask] = a * loss_1[mask] + best

    full = n_mask - 1
    lsb = full & -full
    rem = full ^ lsb
    ans = t1[full]
    sub = rem
    while True:
        left = sub | lsb
        val = t1[left] + t1[full ^ left]
        if val < ans:
            ans = val
        if sub == 0:
            break
        sub = (sub - 1) & rem
    return float(ans)


def exact_p_median_highs(d_mat: np.ndarray, mu: np.ndarray, p_fac: int) -> tuple[float, list[int]]:
    """Exact discrete p-median solver via HiGHS facility-location MILP (gap == 0)."""
    m_st, n_cand = d_mat.shape
    p_eff = min(int(p_fac), n_cand)
    n_var = n_cand + m_st * n_cand
    c_obj = np.concatenate([np.zeros(n_cand), (mu[:, None] * d_mat).ravel()])
    integrality = np.concatenate([np.ones(n_cand, dtype=int), np.zeros(m_st * n_cand, dtype=int)])
    r_list = [np.zeros(n_cand, dtype=int)]
    c_list = [np.arange(n_cand)]
    v_list = [np.ones(n_cand)]
    r_list.append(1 + np.repeat(np.arange(m_st), n_cand))
    c_list.append(n_cand + np.arange(m_st * n_cand))
    v_list.append(np.ones(m_st * n_cand))
    r_ineq = 1 + m_st + np.arange(m_st * n_cand)
    r_list.append(np.concatenate([r_ineq, r_ineq]))
    c_list.append(np.concatenate([n_cand + np.arange(m_st * n_cand), np.tile(np.arange(n_cand), m_st)]))
    v_list.append(np.concatenate([np.ones(m_st * n_cand), -np.ones(m_st * n_cand)]))
    a_csc = sp.csc_matrix(
        (np.concatenate(v_list), (np.concatenate(r_list), np.concatenate(c_list))),
        shape=(1 + m_st + m_st * n_cand, n_var),
    )
    lb = np.concatenate([[float(p_eff)], np.ones(m_st), np.full(m_st * n_cand, -np.inf)])
    ub = np.concatenate([[float(p_eff)], np.ones(m_st), np.zeros(m_st * n_cand)])
    res = milp(c=c_obj, integrality=integrality, bounds=Bounds(0.0, 1.0), constraints=LinearConstraint(a_csc, lb, ub))
    if not res.success:
        raise RuntimeError(f"HiGHS p-median failed: {res.message}")
    y_sol = np.round(res.x[:n_cand]).astype(int)
    chosen = np.where(y_sol == 1)[0].tolist()
    while len(chosen) < p_fac:
        chosen.append(chosen[-1])
    return float(res.fun), chosen[:p_fac]


def exact_partitioned_2plus2_highs(
    d_mat: np.ndarray,
    mu: np.ndarray,
    w_lvl1: float,
    w_lvl2: float,
    u0: int,
    u1: int,
) -> tuple[float, list[int], list[int]]:
    """Exact zero-gap partitioned (2+2) facility location for fixed coarse pair (u0, u1).

    Solves min_{|V0|<=2, |V1|<=2} sum_m mu_m min_{r in {0,1}, v in V_r} (w_lvl1 * D[m, u_r] + w_lvl2 * D[m, v]).
    For a 2-level forward tree (as in `1+2`), this gives the 100% EXACT global optimum for fixed (u0, u1)!
    For a 3-level forward tree (`0+3`), adding w_lvl3 * d8_opt gives a tight certified global lower bound!
    """
    m_st, n_cand = d_mat.shape
    if n_cand == 1:
        val = float((mu * np.minimum((w_lvl1 + w_lvl2) * d_mat[:, 0], (w_lvl1 + w_lvl2) * d_mat[:, 0])).sum())
        return val, [0, 0], [0, 0]
    p_per = min(2, n_cand)
    c0 = mu[:, None] * (w_lvl1 * d_mat[:, u0, None] + w_lvl2 * d_mat)
    c1 = mu[:, None] * (w_lvl1 * d_mat[:, u1, None] + w_lvl2 * d_mat)
    c_both = np.hstack([c0, c1])
    n2 = 2 * n_cand
    n_var = n2 + m_st * n2
    c_obj = np.concatenate([np.zeros(n2), c_both.ravel()])
    integrality = np.concatenate([np.ones(n2, dtype=int), np.zeros(m_st * n2, dtype=int)])

    r_list = [np.zeros(n_cand, dtype=int), np.ones(n_cand, dtype=int)]
    c_list = [np.arange(n_cand), np.arange(n_cand, n2)]
    v_list = [np.ones(n_cand), np.ones(n_cand)]
    r_list.append(2 + np.repeat(np.arange(m_st), n2))
    c_list.append(n2 + np.arange(m_st * n2))
    v_list.append(np.ones(m_st * n2))
    r_ineq = 2 + m_st + np.arange(m_st * n2)
    r_list.append(np.concatenate([r_ineq, r_ineq]))
    c_list.append(np.concatenate([n2 + np.arange(m_st * n2), np.tile(np.arange(n2), m_st)]))
    v_list.append(np.concatenate([np.ones(m_st * n2), -np.ones(m_st * n_cand * 2)]))
    a_csc = sp.csc_matrix(
        (np.concatenate(v_list), (np.concatenate(r_list), np.concatenate(c_list))),
        shape=(2 + m_st + m_st * n2, n_var),
    )
    # Use <= p_per (allowing identical sibling leaves when optimal!)
    lb = np.concatenate([[-np.inf, -np.inf], np.ones(m_st), np.full(m_st * n2, -np.inf)])
    ub = np.concatenate([[float(p_per), float(p_per)], np.ones(m_st), np.zeros(m_st * n2)])
    res = milp(c=c_obj, integrality=integrality, bounds=Bounds(0.0, 1.0), constraints=LinearConstraint(a_csc, lb, ub))
    if not res.success:
        raise RuntimeError(f"HiGHS partitioned 2+2 failed: {res.message}")
    y_sol = np.round(res.x[:n2]).astype(int)
    v0 = np.where(y_sol[:n_cand] == 1)[0].tolist()
    v1 = np.where(y_sol[n_cand:] == 1)[0].tolist()
    if not v0:
        v0 = [u0, u0]
    while len(v0) < 2:
        v0.append(v0[-1])
    if not v1:
        v1 = [u1, u1]
    while len(v1) < 2:
        v1.append(v1[-1])
    return float(res.fun), v0[:2], v1[:2]


def solve_0plus3_certified_8bit(
    uniq_bits: np.ndarray,
    mu: np.ndarray,
    abc: tuple[float, float, float],
    *,
    seed: int = 810001,
) -> dict[str, Any]:
    """Certified 3-level progressive unidirectional code (0+3) over all 256 reconstruction centers."""
    a, b, c = abc
    m_st = uniq_bits.shape[0]
    d_mat = np.abs(uniq_bits[:, None, :].astype(np.int16) - ALL256_BITS[None, :, :]).sum(axis=2).astype(np.float64) / 8.0

    if m_st <= 16:
        # Exact 2^M subset tree DP gives 0-ULP exact value; polish primal centers to match it
        exact_val = exact_tree_dp_small_states(uniq_bits, mu, abc)
    else:
        exact_val = None

    rng = np.random.Generator(np.random.PCG64(int(seed)))
    best_ub = float("inf")
    best_u = [0, 0]
    best_w = [0, 0, 0, 0]
    best_v = [0] * 8

    n_restarts = 64
    for _ in range(n_restarts):
        u = rng.integers(0, 256, size=2)
        w = rng.integers(0, 256, size=4)
        v = rng.integers(0, 256, size=8)
        for _ in range(25):
            costs = np.column_stack([a * d_mat[:, u[l // 4]] + b * d_mat[:, w[l // 2]] + c * d_mat[:, v[l]] for l in range(8)])
            asg = np.argmin(costs, axis=1)
            nu, nw, nv = u.copy(), w.copy(), v.copy()
            for r in range(2):
                mr = (asg // 4) == r
                if np.any(mr):
                    nu[r] = int(np.argmin((mu[mr, None] * d_mat[mr]).sum(axis=0)))
            for s in range(4):
                ms = (asg // 2) == s
                if np.any(ms):
                    nw[s] = int(np.argmin((mu[ms, None] * d_mat[ms]).sum(axis=0)))
            for l in range(8):
                ml = asg == l
                if np.any(ml):
                    nv[l] = int(np.argmin((mu[ml, None] * d_mat[ml]).sum(axis=0)))
            if np.array_equal(nu, u) and np.array_equal(nw, w) and np.array_equal(nv, v):
                break
            u, w, v = nu, nw, nv

        # 3-pass exact single-node coordinate polish over all 256 centers
        for _ in range(3):
            for l in range(8):
                oths = [k for k in range(8) if k != l]
                bo = np.min(np.column_stack([a * d_mat[:, u[k // 4]] + b * d_mat[:, w[k // 2]] + c * d_mat[:, v[k]] for k in oths]), axis=1)
                cand = a * d_mat[:, u[l // 4], None] + b * d_mat[:, w[l // 2], None] + c * d_mat
                v[l] = int(np.argmin((mu[:, None] * np.minimum(bo[:, None], cand)).sum(axis=0)))
            for s in range(4):
                oths = [k for k in range(8) if (k // 2) != s]
                bo = np.min(np.column_stack([a * d_mat[:, u[k // 4]] + b * d_mat[:, w[k // 2]] + c * d_mat[:, v[k]] for k in oths]), axis=1)
                f_this = np.minimum(c * d_mat[:, v[2 * s]], c * d_mat[:, v[2 * s + 1]])
                cand = (a * d_mat[:, u[s // 2]] + f_this)[:, None] + b * d_mat
                w[s] = int(np.argmin((mu[:, None] * np.minimum(bo[:, None], cand)).sum(axis=0)))
            for r in range(2):
                oths = [k for k in range(8) if (k // 4) != r]
                bo = np.min(np.column_stack([a * d_mat[:, u[k // 4]] + b * d_mat[:, w[k // 2]] + c * d_mat[:, v[k]] for k in oths]), axis=1)
                sub_this = np.min(
                    np.column_stack(
                        [
                            b * d_mat[:, w[2 * r + so]] + np.minimum(c * d_mat[:, v[4 * r + 2 * so]], c * d_mat[:, v[4 * r + 2 * so + 1]])
                            for so in range(2)
                        ]
                    ),
                    axis=1,
                )
                cand = sub_this[:, None] + a * d_mat
                u[r] = int(np.argmin((mu[:, None] * np.minimum(bo[:, None], cand)).sum(axis=0)))

        costs = np.column_stack([a * d_mat[:, u[l // 4]] + b * d_mat[:, w[l // 2]] + c * d_mat[:, v[l]] for l in range(8)])
        val = float((mu * costs.min(axis=1)).sum())
        if val < best_ub - 1e-12:
            best_ub = val
            best_u = u.astype(int).tolist()
            best_w = w.astype(int).tolist()
            best_v = v.astype(int).tolist()

    if exact_val is not None:
        assert abs(best_ub - exact_val) <= 1e-12, f"Small-state 0+3 primal missed exact DP: {best_ub} vs {exact_val}"
        return {
            "u2": best_u,
            "w4": best_w,
            "v8": best_v,
            "train_ub": float(exact_val),
            "train_lb": float(exact_val),
            "certified_gap": 0.0,
            "n_surviving_coarse_pairs": 0,
        }

    # Special case a=0, b=0, c=1 -> pure 8-median!
    d8_opt, v8_exact = exact_p_median_highs(d_mat, mu, 8)
    if a == 0.0 and b == 0.0:
        best_ub = float(c * d8_opt)
        best_v = v8_exact
        best_w = [v8_exact[0], v8_exact[2], v8_exact[4], v8_exact[6]]
        best_u = [v8_exact[0], v8_exact[4]]
        return {
            "u2": best_u,
            "w4": best_w,
            "v8": best_v,
            "train_ub": best_ub,
            "train_lb": best_ub,
            "certified_gap": 0.0,
            "n_surviving_coarse_pairs": 0,
        }

    d4_opt, _ = exact_p_median_highs(d_mat, mu, 4)
    iu, ju = np.triu_indices(256, k=0)
    d2_pairs = (mu[:, None] * np.minimum(d_mat[:, iu], d_mat[:, ju])).sum(axis=0)
    decoupled_all = a * d2_pairs + b * d4_opt + c * d8_opt
    surv = np.where(decoupled_all <= best_ub + 1e-11)[0]
    # Sort surviving pairs by decoupled lower bound ascending
    surv = surv[np.argsort(decoupled_all[surv])]

    if len(surv) == 0:
        cert_lb = best_ub
    else:
        max_exact_pairs = min(len(surv), 35)
        lbs = []
        for idx in surv[:max_exact_pairs]:
            val_uw, _, _ = exact_partitioned_2plus2_highs(d_mat, mu, a, b, int(iu[idx]), int(ju[idx]))
            lbs.append(val_uw + c * d8_opt)
        if len(surv) > max_exact_pairs:
            lbs.append(float(decoupled_all[surv[max_exact_pairs]]))
        cert_lb = min(best_ub, float(min(lbs)))

    return {
        "u2": best_u,
        "w4": best_w,
        "v8": best_v,
        "train_ub": float(best_ub),
        "train_lb": float(cert_lb),
        "certified_gap": float(max(0.0, best_ub - cert_lb)),
        "n_surviving_coarse_pairs": int(len(surv)),
    }


def solve_subset_2bit_progressive_exact(
    sub_bits: np.ndarray,
    mu: np.ndarray,
    b_wt: float,
    c_wt: float,
) -> dict[str, Any]:
    """Exact zero-gap 2-bit progressive forward code on k-task subset G (1 <= k <= 8).

    Returns sum-of-errors (NOT divided by k, so caller divides by 8 across all 8 tasks!).
    """
    k = sub_bits.shape[1]
    if k == 0 or (b_wt == 0.0 and c_wt == 0.0):
        return {"u2": [0, 0], "v4": [0, 0, 0, 0], "total_hamming_cost": 0.0, "gap": 0.0}

    codes = (sub_bits.astype(np.int32) * (1 << np.arange(k))[None, :]).sum(axis=1)
    ui, inv = np.unique(codes, return_inverse=True)
    mu_sub = np.bincount(inv, weights=mu).astype(np.float64)
    ubits = ((ui[:, None] >> np.arange(k)[None, :]) & 1).astype(np.int16)

    n_cand = 1 << k
    cands = ((np.arange(n_cand)[:, None] >> np.arange(k)[None, :]) & 1).astype(np.int16)
    d_mat = np.abs(ubits[:, None, :] - cands[None, :, :]).sum(axis=2).astype(np.float64)  # unnormalized Hamming 0..k

    if b_wt == 0.0:
        d4, v4 = exact_p_median_highs(d_mat, mu_sub, 4)
        return {"u2": [v4[0], v4[2]], "v4": v4, "total_hamming_cost": float(c_wt * d4), "gap": 0.0}

    if n_cand <= 16:
        # Brute-force ALL subtrees tau = (u in [Nc], v0 <= v1 in [Nc]) and ALL pairs (tau0 <= tau1)!
        # For k <= 4, Nc <= 16 -> <= 16 * 136 = 2,176 subtrees -> 2.36M pairs in C/NumPy (~0.02s, 0 gap)!
        iv, jv = np.triu_indices(n_cand, k=0)
        n_pairs = len(iv)
        # psi[m, u, p] = b_wt * D[m, u] + c_wt * min(D[m, iv[p]], D[m, jv[p]])
        fine_min = c_wt * np.minimum(d_mat[:, iv], d_mat[:, jv])  # (M_sub, P)
        psi = (b_wt * d_mat[:, :, None] + fine_min[:, None, :]).reshape(len(mu_sub), n_cand * n_pairs)  # (M_sub, T)
        n_tau = psi.shape[1]
        best_val = float("inf")
        best_t0, best_t1 = 0, 0
        chunk = 128
        for s in range(0, n_tau, chunk):
            e = min(n_tau, s + chunk)
            # (M_sub, B, T)
            pmin = np.minimum(psi[:, s:e, None], psi[:, None, :])
            scores = np.tensordot(mu_sub, pmin, axes=([0], [0]))  # (B, T)
            idx_flat = int(np.argmin(scores))
            b_ofs, t1 = divmod(idx_flat, n_tau)
            val = float(scores[b_ofs, t1])
            if val < best_val - 1e-13:
                best_val = val
                best_t0 = s + b_ofs
                best_t1 = t1
        u0, p0 = divmod(best_t0, n_pairs)
        u1, p1 = divmod(best_t1, n_pairs)
        return {
            "u2": [int(u0), int(u1)],
            "v4": [int(iv[p0]), int(jv[p0]), int(iv[p1]), int(jv[p1])],
            "total_hamming_cost": best_val,
            "gap": 0.0,
        }

    # For k in {5, 6, 7, 8} (Nc in {32, 64, 128, 256}):
    # 1) Fast primal UB via 32-start Lloyd + polish
    rng = np.random.Generator(np.random.PCG64(810100 + k))
    best_ub = float("inf")
    best_u = [0, 0]
    best_v = [0, 0, 0, 0]
    for _ in range(32):
        u = rng.integers(0, n_cand, size=2)
        v = rng.integers(0, n_cand, size=4)
        for _ in range(15):
            costs = np.column_stack([b_wt * d_mat[:, u[l // 2]] + c_wt * d_mat[:, v[l]] for l in range(4)])
            asg = np.argmin(costs, axis=1)
            for r in range(2):
                mr = (asg // 2) == r
                if np.any(mr):
                    u[r] = int(np.argmin((mu_sub[mr, None] * d_mat[mr]).sum(axis=0)))
            for l in range(4):
                ml = asg == l
                if np.any(ml):
                    v[l] = int(np.argmin((mu_sub[ml, None] * d_mat[ml]).sum(axis=0)))
        for l in range(4):
            oths = [q for q in range(4) if q != l]
            bo = np.min(np.column_stack([b_wt * d_mat[:, u[q // 2]] + c_wt * d_mat[:, v[q]] for q in oths]), axis=1)
            v[l] = int(np.argmin((mu_sub[:, None] * np.minimum(bo[:, None], b_wt * d_mat[:, u[l // 2], None] + c_wt * d_mat)).sum(axis=0)))
        for r in range(2):
            ob = 1 - r
            bo = np.min(np.column_stack([b_wt * d_mat[:, u[ob]] + c_wt * d_mat[:, v[2 * ob + so]] for so in range(2)]), axis=1)
            ft = np.minimum(c_wt * d_mat[:, v[2 * r]], c_wt * d_mat[:, v[2 * r + 1]])
            u[r] = int(np.argmin((mu_sub[:, None] * np.minimum(bo[:, None], ft[:, None] + b_wt * d_mat)).sum(axis=0)))
        val = float((mu_sub * np.column_stack([b_wt * d_mat[:, u[l // 2]] + c_wt * d_mat[:, v[l]] for l in range(4)]).min(axis=1)).sum())
        if val < best_ub - 1e-12:
            best_ub = val
            best_u = u.astype(int).tolist()
            best_v = v.astype(int).tolist()

    # 2) Prune (u0 <= u1) using exact 4-median d4_opt, then solve exact_partitioned_2plus2_highs on ALL surviving pairs!
    d4_opt, _ = exact_p_median_highs(d_mat, mu_sub, 4)
    iu, ju = np.triu_indices(n_cand, k=0)
    d2_pairs = (mu_sub[:, None] * np.minimum(d_mat[:, iu], d_mat[:, ju])).sum(axis=0)
    surv = np.where(b_wt * d2_pairs + c_wt * d4_opt <= best_ub + 1e-11)[0]
    surv = surv[np.argsort(d2_pairs[surv])]

    for idx in surv:
        # Re-check pruning against dynamically tightened best_ub!
        if b_wt * float(d2_pairs[idx]) + c_wt * d4_opt > best_ub + 1e-12:
            break
        val_ex, v0_ex, v1_ex = exact_partitioned_2plus2_highs(d_mat, mu_sub, b_wt, c_wt, int(iu[idx]), int(ju[idx]))
        if val_ex < best_ub - 1e-12:
            best_ub = val_ex
            best_u = [int(iu[idx]), int(ju[idx])]
            best_v = v0_ex + v1_ex

    return {"u2": best_u, "v4": best_v, "total_hamming_cost": float(best_ub), "gap": 0.0}


def solve_subset_1bit_exact(sub_bits: np.ndarray, mu: np.ndarray) -> dict[str, Any]:
    """Exact 2-median (1 forward bit) on k-task subset G (returns unnormalized Hamming sum)."""
    k = sub_bits.shape[1]
    if k == 0:
        return {"v2": [0, 0], "total_hamming_cost": 0.0}
    codes = (sub_bits.astype(np.int32) * (1 << np.arange(k))[None, :]).sum(axis=1)
    ui, inv = np.unique(codes, return_inverse=True)
    mu_sub = np.bincount(inv, weights=mu).astype(np.float64)
    ubits = ((ui[:, None] >> np.arange(k)[None, :]) & 1).astype(np.int16)
    n_cand = 1 << k
    cands = ((np.arange(n_cand)[:, None] >> np.arange(k)[None, :]) & 1).astype(np.int16)
    d_mat = np.abs(ubits[:, None, :] - cands[None, :, :]).sum(axis=2).astype(np.float64)
    iu, ju = np.triu_indices(n_cand, k=0)
    d2_pairs = (mu_sub[:, None] * np.minimum(d_mat[:, iu], d_mat[:, ju])).sum(axis=0)
    best_idx = int(np.argmin(d2_pairs))
    return {
        "v2": [int(iu[best_idx]), int(ju[best_idx])],
        "total_hamming_cost": float(d2_pairs[best_idx]),
    }


def solve_all_protocols_on_distribution(
    uniq_bits: np.ndarray,
    mu: np.ndarray,
    abc: tuple[float, float, float],
    *,
    seed: int = 810001,
) -> dict[str, Any]:
    """Fit exact/certified 0+3, 1+2, 2+1, ShuffledQuery_1plus2, and MixedDirection_FRF on (uniq_bits, mu)."""
    a, b, c = abc
    # Task-wise marginal prior majority guess (used whenever 0 forward bits have arrived!)
    p1_marginal = (mu[:, None] * uniq_bits.astype(np.float64)).sum(axis=0)
    prior_guess = (p1_marginal > 0.5 + 1e-15).astype(np.int32)
    prior_task_err = np.where(prior_guess == 1, 1.0 - p1_marginal, p1_marginal)
    d_prior_avg = float(prior_task_err.mean())

    # 1. Certified 0+3
    sol_03 = solve_0plus3_certified_8bit(uniq_bits, mu, abc, seed=seed)

    # 2. Exact 1+2 over all 128 <=2-partitions (caching all 256 subsets!)
    sub_2bit_cache: dict[int, dict[str, Any]] = {}
    for mask in range(1, 256):
        cols = [j for j in range(8) if (mask >> j) & 1]
        sub_2bit_cache[mask] = solve_subset_2bit_progressive_exact(uniq_bits[:, cols], mu, b, c)

    best_12_risk = float("inf")
    best_12_parts: list[list[int]] = []
    for parts in ALL_128_BIPARTITIONS:
        bc_sum = 0.0
        for g in parts:
            g_mask = sum(1 << j for j in g)
            bc_sum += sub_2bit_cache[g_mask]["total_hamming_cost"]
        risk = a * d_prior_avg + bc_sum / 8.0
        if risk < best_12_risk - 1e-12:
            best_12_risk = risk
            best_12_parts = parts

    sol_12_groups = []
    for g in best_12_parts:
        g_mask = sum(1 << j for j in g)
        sol_12_groups.append({"tasks": g, "code": sub_2bit_cache[g_mask]})

    # 3. Exact 2+1 over all 2,795 <=4-partitions (caching all 255 non-empty subsets' exact 2-medians!)
    sub_1bit_cache: dict[int, dict[str, Any]] = {}
    for mask in range(1, 256):
        cols = [j for j in range(8) if (mask >> j) & 1]
        sub_1bit_cache[mask] = solve_subset_1bit_exact(uniq_bits[:, cols], mu)

    best_21_risk = float("inf")
    best_21_parts: list[list[int]] = []
    for parts in ALL_2795_QUADPARTITIONS:
        c_sum = 0.0
        for g in parts:
            g_mask = sum(1 << j for j in g)
            c_sum += sub_1bit_cache[g_mask]["total_hamming_cost"]
        risk = (a + b) * d_prior_avg + c * (c_sum / 8.0)
        if risk < best_21_risk - 1e-12:
            best_21_risk = risk
            best_21_parts = parts

    sol_21_groups = []
    for g in best_21_parts:
        g_mask = sum(1 << j for j in g)
        sol_21_groups.append({"tasks": g, "code": sub_1bit_cache[g_mask]})

    # 4. MixedDirection_FRF (1-fwd -> 1-rev -> 1-fwd killer interactive baseline):
    # Slot 1 sends 1 forward bit splitting states into (S0, S1) via Voronoi partition of (u0, u1).
    # Test top-24 2-median pairs (u0 < u1) + 0+3's coarse pair, and for EACH branch r in {0, 1},
    # optimize exact 128-bipartition 1-bit conditional answer at slot 3!
    d_mat8 = np.abs(uniq_bits[:, None, :].astype(np.int16) - ALL256_BITS[None, :, :]).sum(axis=2).astype(np.float64)
    iu, ju = np.triu_indices(256, k=1)
    d2_scores = (mu[:, None] * np.minimum(d_mat8[:, iu], d_mat8[:, ju])).sum(axis=0) / 8.0
    cand_pair_idxs = np.argsort(d2_scores)[:20].tolist()
    u0_03, u1_03 = sorted(sol_03["u2"])
    if u0_03 < u1_03:
        for pidx in range(len(iu)):
            if iu[pidx] == u0_03 and ju[pidx] == u1_03 and pidx not in cand_pair_idxs:
                cand_pair_idxs.append(pidx)
                break

    best_frf_risk = float("inf")
    best_frf_model: dict[str, Any] = {}
    for pidx in cand_pair_idxs:
        u0_c, u1_c = int(iu[pidx]), int(ju[pidx])
        # Tie-break toward branch 0
        go0 = d_mat8[:, u0_c] <= d_mat8[:, u1_c]
        branch_models = []
        tot_risk = 0.0
        for r_idx, mask_r in enumerate([go0, ~go0]):
            if not np.any(mask_r):
                branch_models.append({"empty": True, "u_center": u0_c if r_idx == 0 else u1_c, "groups": []})
                continue
            p_branch = float(mu[mask_r].sum())
            mu_cond = mu[mask_r] / p_branch
            bits_r = uniq_bits[mask_r]
            # Optimal branch center at slots 1 & 2 (no new forward bit at slot 2):
            p1_r = (mu_cond[:, None] * bits_r.astype(np.float64)).sum(axis=0)
            u_opt_bits = (p1_r > 0.5 + 1e-15).astype(np.int32)
            u_opt_int = int((u_opt_bits * (1 << np.arange(8))).sum())
            err_ab_r = float(np.where(u_opt_bits == 1, 1.0 - p1_r, p1_r).mean())

            # At slot 3 (weight c): optimize exact 128 bipartitions on conditional distribution (bits_r, mu_cond)
            cache_r: dict[int, dict[str, Any]] = {}
            for m_sub in range(1, 256):
                cols = [j for j in range(8) if (m_sub >> j) & 1]
                cache_r[m_sub] = solve_subset_1bit_exact(bits_r[:, cols], mu_cond)
            best_c_r = float("inf")
            best_p_r: list[list[int]] = []
            for parts in ALL_128_BIPARTITIONS:
                cs = sum(cache_r[sum(1 << j for j in g)]["total_hamming_cost"] for g in parts) / 8.0
                if cs < best_c_r - 1e-12:
                    best_c_r = cs
                    best_p_r = parts
            tot_risk += p_branch * ((a + b) * err_ab_r + c * best_c_r)
            branch_models.append(
                {
                    "empty": False,
                    "u_center": u_opt_int,
                    "groups": [{"tasks": g, "code": cache_r[sum(1 << j for j in g)]} for g in best_p_r],
                }
            )
        if tot_risk < best_frf_risk - 1e-12:
            best_frf_risk = tot_risk
            best_frf_model = {"split_u0": u0_c, "split_u1": u1_c, "branches": branch_models, "train_risk": float(tot_risk)}

    return {
        "abc": [float(a), float(b), float(c)],
        "prior_guess_bits": prior_guess.tolist(),
        "train_prior_risk": d_prior_avg,
        "sol_0plus3": sol_03,
        "sol_1plus2": {"train_risk": float(best_12_risk), "certified_gap": 0.0, "groups": sol_12_groups},
        "sol_2plus1": {"train_risk": float(best_21_risk), "certified_gap": 0.0, "groups": sol_21_groups},
        "sol_frf": best_frf_model,
    }


def eval_protocols_per_patient(mat8: np.ndarray, model: dict[str, Any], *, abc_override: tuple[float, float, float] | None = None) -> dict[str, np.ndarray]:
    """Exact analytical task-uniform & deadline-expected Hamming distortion per patient (0 Monte Carlo noise)."""
    a, b, c = model["abc"] if abc_override is None else abc_override
    n = mat8.shape[0]
    prior_bits = np.asarray(model["prior_guess_bits"], dtype=np.int16)
    err_prior = np.abs(mat8.astype(np.int16) - prior_bits[None, :]).mean(axis=1).astype(np.float64)

    # 1. 0+3: sender chooses leaf l in 0..7 minimizing a*d(x, u_{l//4}) + b*d(x, w_{l//2}) + c*d(x, v_l)
    s03 = model["sol_0plus3"]
    u_vecs = ALL256_BITS[s03["u2"]]
    w_vecs = ALL256_BITS[s03["w4"]]
    v_vecs = ALL256_BITS[s03["v8"]]
    du = np.abs(mat8[:, None, :].astype(np.int16) - u_vecs[None, :, :]).sum(axis=2) / 8.0
    dw = np.abs(mat8[:, None, :].astype(np.int16) - w_vecs[None, :, :]).sum(axis=2) / 8.0
    dv = np.abs(mat8[:, None, :].astype(np.int16) - v_vecs[None, :, :]).sum(axis=2) / 8.0
    # Use training abc for frozen encoder leaf selection, evaluate with evaluation (a,b,c)
    a_tr, b_tr, c_tr = model["abc"]
    enc_costs03 = np.column_stack([a_tr * du[:, l // 4] + b_tr * dw[:, l // 2] + c_tr * dv[:, l] for l in range(8)])
    asg03 = np.argmin(enc_costs03, axis=1)
    r_03 = np.array([a * du[i, asg03[i] // 4] + b * dw[i, asg03[i] // 2] + c * dv[i, asg03[i]] for i in range(n)], dtype=np.float64)

    # 2. 1+2 & ShuffledQuery_1plus2
    groups12 = model["sol_1plus2"]["groups"]
    bc_12 = np.zeros(n, dtype=np.float64)
    bc_12_shuf = np.zeros(n, dtype=np.float64)
    n_g12 = len(groups12)
    for g_idx, g_obj in enumerate(groups12):
        tasks = g_obj["tasks"]
        k = len(tasks)
        cands = ((np.arange(1 << k)[:, None] >> np.arange(k)[None, :]) & 1).astype(np.int16)
        u_g = cands[g_obj["code"]["u2"]]
        v_g = cands[g_obj["code"]["v4"]]
        sub_x = mat8[:, tasks].astype(np.int16)
        du_g = np.abs(sub_x[:, None, :] - u_g[None, :, :]).sum(axis=2)
        dv_g = np.abs(sub_x[:, None, :] - v_g[None, :, :]).sum(axis=2)
        enc_g = np.column_stack([b_tr * du_g[:, l // 2] + c_tr * dv_g[:, l] for l in range(4)])
        asg_g = np.argmin(enc_g, axis=1)
        for i in range(n):
            bc_12[i] += (b * du_g[i, asg_g[i] // 2] + c * dv_g[i, asg_g[i]]) / 8.0

        # If receiver queries the OTHER group's bit index when task j in `tasks` is needed:
        # Under uniform random query bit q_shuf in {0, 1} (when n_g12 == 2, 50% right group, 50% wrong group -> falls back to prior on `tasks`!)
        if n_g12 == 1:
            for i in range(n):
                bc_12_shuf[i] += (b * du_g[i, asg_g[i] // 2] + c * dv_g[i, asg_g[i]]) / 8.0
        else:
            wrong_prior_ham = np.abs(sub_x - prior_bits[None, tasks]).sum(axis=1)
            for i in range(n):
                corr_cost = b * du_g[i, asg_g[i] // 2] + c * dv_g[i, asg_g[i]]
                wrong_cost = (b + c) * wrong_prior_ham[i]
                bc_12_shuf[i] += (0.5 * corr_cost + 0.5 * wrong_cost) / 8.0

    r_12 = a * err_prior + bc_12
    r_12_shuf = a * err_prior + bc_12_shuf

    # 3. 2+1
    groups21 = model["sol_2plus1"]["groups"]
    c_21 = np.zeros(n, dtype=np.float64)
    for g_obj in groups21:
        tasks = g_obj["tasks"]
        k = len(tasks)
        cands = ((np.arange(1 << k)[:, None] >> np.arange(k)[None, :]) & 1).astype(np.int16)
        v2_g = cands[g_obj["code"]["v2"]]
        sub_x = mat8[:, tasks].astype(np.int16)
        dv_g = np.abs(sub_x[:, None, :] - v2_g[None, :, :]).sum(axis=2)
        c_21 += dv_g.min(axis=1) / 8.0
    r_21 = (a + b) * err_prior + c * c_21

    # 4. MixedDirection_FRF
    frf = model["sol_frf"]
    u0_s = ALL256_BITS[frf["split_u0"]]
    u1_s = ALL256_BITS[frf["split_u1"]]
    d_s0 = np.abs(mat8.astype(np.int16) - u0_s[None, :]).sum(axis=1)
    d_s1 = np.abs(mat8.astype(np.int16) - u1_s[None, :]).sum(axis=1)
    go0 = d_s0 <= d_s1
    r_frf = np.zeros(n, dtype=np.float64)
    for r_idx, mask_r in enumerate([go0, ~go0]):
        if not np.any(mask_r):
            continue
        br = frf["branches"][r_idx]
        ub_vec = ALL256_BITS[br["u_center"]]
        sub_mat = mat8[mask_r].astype(np.int16)
        eab = np.abs(sub_mat - ub_vec[None, :]).mean(axis=1)
        ec = np.zeros(sub_mat.shape[0], dtype=np.float64)
        for g_obj in br["groups"]:
            tasks = g_obj["tasks"]
            k = len(tasks)
            cands = ((np.arange(1 << k)[:, None] >> np.arange(k)[None, :]) & 1).astype(np.int16)
            v2_g = cands[g_obj["code"]["v2"]]
            dv_g = np.abs(sub_mat[:, tasks][:, None, :] - v2_g[None, :, :]).sum(axis=2)
            ec += dv_g.min(axis=1) / 8.0
        r_frf[mask_r] = (a + b) * eab + c * ec

    return {
        "Unidirectional_0plus3": r_03,
        "Query_1plus2": r_12,
        "Query_2plus1": r_21,
        "Query_1plus2_Shuffled": r_12_shuf,
        "Interactive_FRF_1_1_1": r_frf,
    }


def verify_two_toys_exact() -> dict[str, Any]:
    """Run mandatory Stage 3 §3.A two toy benchmarks and assert <= 1e-12 agreement."""
    x4 = np.array(list(itertools.product([0, 1], repeat=4)), dtype=np.uint8)
    p16 = np.full(16, 1.0 / 16.0, dtype=np.float64)
    f_block = np.repeat(x4, 2, axis=1)
    x1, x2, x3, x4b = x4[:, 0], x4[:, 1], x4[:, 2], x4[:, 3]
    f_dense = np.stack([x1, x2, x1 ^ x2, x3, x1 ^ x3, x2 ^ x3, x1 ^ x2 ^ x3, x4b], axis=1).astype(np.uint8)

    blk_h02 = solve_all_protocols_on_distribution(f_block, p16, (0.20, 0.16, 0.64))
    blk_uni = solve_all_protocols_on_distribution(f_block, p16, (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0))
    dns_h02 = solve_all_protocols_on_distribution(f_dense, p16, (0.20, 0.16, 0.64))

    checks = [
        (blk_h02["sol_0plus3"]["train_ub"], 0.1725),
        (blk_h02["sol_1plus2"]["train_risk"], 0.1400),
        (blk_h02["sol_2plus1"]["train_risk"], 0.1800),
        (blk_uni["sol_0plus3"]["train_ub"], 5.0 / 24.0),
        (blk_uni["sol_1plus2"]["train_risk"], 0.2500),
        (blk_uni["sol_2plus1"]["train_risk"], 1.0 / 3.0),
        (dns_h02["sol_0plus3"]["train_ub"], 0.1650),
        (dns_h02["sol_1plus2"]["train_risk"], 0.2300),
        (dns_h02["sol_2plus1"]["train_risk"], 0.3000),
    ]
    max_err = max(abs(a - b) for a, b in checks)
    if max_err > 1e-12:
        raise AssertionError(f"Toy exactness gate failed (max_err={max_err}): {checks}")
    return {
        "passed": True,
        "max_abs_err": float(max_err),
        "f_block_geom_h020": {
            "d03": blk_h02["sol_0plus3"]["train_ub"],
            "d12": blk_h02["sol_1plus2"]["train_risk"],
            "d21": blk_h02["sol_2plus1"]["train_risk"],
            "frf": blk_h02["sol_frf"]["train_risk"],
        },
        "f_block_uniform": {
            "d03": blk_uni["sol_0plus3"]["train_ub"],
            "d12": blk_uni["sol_1plus2"]["train_risk"],
            "d21": blk_uni["sol_2plus1"]["train_risk"],
            "frf": blk_uni["sol_frf"]["train_risk"],
        },
        "f_dense_geom_h020": {
            "d03": dns_h02["sol_0plus3"]["train_ub"],
            "d12": dns_h02["sol_1plus2"]["train_risk"],
            "d21": dns_h02["sol_2plus1"]["train_risk"],
            "frf": dns_h02["sol_frf"]["train_risk"],
        },
    }


def compress_empirical_8bit(mat8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    codes = (mat8.astype(np.int32) * (1 << np.arange(8))[None, :]).sum(axis=1)
    ui, cnt = np.unique(codes, return_counts=True)
    mu = cnt.astype(np.float64) / float(cnt.sum())
    ubits = ((ui[:, None] >> np.arange(8)[None, :]) & 1).astype(np.uint8)
    return ubits, mu


def total_correlation_bits(mat8: np.ndarray) -> float:
    ubits, mu = compress_empirical_8bit(mat8)
    h_joint = float(-np.sum(mu * np.log2(np.clip(mu, 1e-15, 1.0))))
    p1 = mat8.mean(axis=0)
    h_marg = float(
        sum(
            -(p * np.log2(max(p, 1e-15)) + (1.0 - p) * np.log2(max(1.0 - p, 1e-15)))
            for p in p1
        )
    )
    return float(h_marg - h_joint)


def run_dev() -> None:
    t0 = time.time()
    out_dir = REPO_ROOT / OUT_DIR_REL
    out_dir.mkdir(parents=True, exist_ok=True)

    toy_res = verify_two_toys_exact()

    ptb_dev_path = REPO_ROOT / "rounds/round8/manifests/ptbxl_dev.json"
    arr_dev_path = REPO_ROOT / "rounds/round8/manifests/uci_arrhythmia5_dev.json"
    ptb_dev = json.loads(ptb_dev_path.read_text(encoding="utf-8"))
    arr_dev = json.loads(arr_dev_path.read_text(encoding="utf-8"))

    primary_abc = (0.20, 0.16, 0.64)  # Truncated geometric h = 0.20

    # 1. Primary ontology: PTBXL_Clinical8
    tr_clin8 = np.array([r["tasks_clinical8"] for r in ptb_dev["train"]], dtype=np.uint8)
    va_clin8 = np.array([r["tasks_clinical8"] for r in ptb_dev["val"]], dtype=np.uint8)
    va_ids = [r["source_id"] for r in ptb_dev["val"]]
    va_human = np.array([bool(r["validated_by_human"]) for r in ptb_dev["val"]], dtype=bool)
    # Minority subgroup: age >= 65 (~42% elderly patients vs ~58% <65)
    va_minority = np.array([int(r["subgroup_age_ge65"]) == 1 for r in ptb_dev["val"]], dtype=bool)

    ub_clin, mu_clin = compress_empirical_8bit(tr_clin8)
    model_clin8 = solve_all_protocols_on_distribution(ub_clin, mu_clin, primary_abc, seed=810001)
    risks_clin8 = eval_protocols_per_patient(va_clin8, model_clin8)

    # Note: primary metric defined in Stage 3 §3.A is Delta_Q = D_03* - min(D_12*, D_21*).
    # To evaluate D_03* - min_{m in {1+2, 2+1}} Mean(D_m) identically on dev & holdout without sign reversal:
    # Select best query protocol q* in {Query_1plus2, Query_2plus1} by split mean risk!
    best_q_check = protocol_level_paired_diffs_r8(
        {"Query_1plus2": risks_clin8["Query_1plus2"], "Query_2plus1": risks_clin8["Query_2plus1"]},
        risks_clin8["Unidirectional_0plus3"],
    )
    # best_q_check["best_competitor_name"] IS argmin_{m in {1+2, 2+1}} Mean(D_m)!
    best_query_name = best_q_check["best_competitor_name"]
    delta_q_paired = risks_clin8["Unidirectional_0plus3"] - risks_clin8[best_query_name]
    delta_q_mean = float(delta_q_paired.mean())

    boot_clin8 = paired_bootstrap_r8(delta_q_paired, seed=810002, num_boot=10000)
    sf_clin8_0 = exact_weighted_signflip_test_r8(delta_q_paired, delta=0.0)
    sf_clin8_mesi = exact_weighted_signflip_test_r8(delta_q_paired, delta=0.010)
    shuf_deg_clin8 = float((risks_clin8["Query_1plus2_Shuffled"] - risks_clin8["Query_1plus2"]).mean())

    # Optimization-certified bounds on train Delta_Q: [L_03 - min(U_12, U_21), U_03 - min(L_12, L_21)]
    tr_min_q = min(model_clin8["sol_1plus2"]["train_risk"], model_clin8["sol_2plus1"]["train_risk"])
    train_opt_delta_bounds = [
        float(model_clin8["sol_0plus3"]["train_lb"] - tr_min_q),
        float(model_clin8["sol_0plus3"]["train_ub"] - tr_min_q),
    ]

    # Human-validated subset sensitivity on val
    delta_q_human_val = float(delta_q_paired[va_human].mean()) if np.any(va_human) else float("nan")

    # 2. Pre-registered modular multi-domain ontology: PTBXL_Modular4x2
    tr_mod8 = np.array([r["tasks_modular4x2"] for r in ptb_dev["train"]], dtype=np.uint8)
    va_mod8 = np.array([r["tasks_modular4x2"] for r in ptb_dev["val"]], dtype=np.uint8)
    ub_mod, mu_mod = compress_empirical_8bit(tr_mod8)
    model_mod8 = solve_all_protocols_on_distribution(ub_mod, mu_mod, primary_abc, seed=810011)
    risks_mod8 = eval_protocols_per_patient(va_mod8, model_mod8)
    bq_mod = protocol_level_paired_diffs_r8(
        {"Query_1plus2": risks_mod8["Query_1plus2"], "Query_2plus1": risks_mod8["Query_2plus1"]},
        risks_mod8["Unidirectional_0plus3"],
    )["best_competitor_name"]
    delta_q_mod = risks_mod8["Unidirectional_0plus3"] - risks_mod8[bq_mod]
    boot_mod8 = paired_bootstrap_r8(delta_q_mod, seed=810012, num_boot=10000)

    # 3. Secondary deadline sweep across Uniform, Full C=3, and hazard grid h in {0.0, 0.10, 0.20, 0.25, 0.279241, 0.35, 0.50}
    deadline_sweep: dict[str, Any] = {}
    grid_specs = [
        ("Uniform_1_3", (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)),
        ("Full_C3", (0.0, 0.0, 1.0)),
    ] + [
        (f"Geom_h_{h:.4f}", (h, h * (1.0 - h), (1.0 - h) ** 2))
        for h in [0.00, 0.10, 0.20, 0.25, 0.279241, 0.35, 0.50]
    ]
    for d_name, d_abc in grid_specs:
        m_c = solve_all_protocols_on_distribution(ub_clin, mu_clin, d_abc, seed=810100)
        rv_c = eval_protocols_per_patient(va_clin8, m_c)
        m_m = solve_all_protocols_on_distribution(ub_mod, mu_mod, d_abc, seed=810200)
        rv_m = eval_protocols_per_patient(va_mod8, m_m)
        deadline_sweep[d_name] = {
            "abc": list(d_abc),
            "clinical8": {
                "train_03_ub": m_c["sol_0plus3"]["train_ub"],
                "train_03_lb": m_c["sol_0plus3"]["train_lb"],
                "val_0plus3": float(rv_c["Unidirectional_0plus3"].mean()),
                "val_1plus2": float(rv_c["Query_1plus2"].mean()),
                "val_2plus1": float(rv_c["Query_2plus1"].mean()),
                "val_frf": float(rv_c["Interactive_FRF_1_1_1"].mean()),
                "val_delta_q_pp": float(
                    (rv_c["Unidirectional_0plus3"].mean() - min(rv_c["Query_1plus2"].mean(), rv_c["Query_2plus1"].mean())) * 100.0
                ),
            },
            "modular4x2": {
                "train_03_ub": m_m["sol_0plus3"]["train_ub"],
                "train_03_lb": m_m["sol_0plus3"]["train_lb"],
                "val_0plus3": float(rv_m["Unidirectional_0plus3"].mean()),
                "val_1plus2": float(rv_m["Query_1plus2"].mean()),
                "val_2plus1": float(rv_m["Query_2plus1"].mean()),
                "val_frf": float(rv_m["Interactive_FRF_1_1_1"].mean()),
                "val_delta_q_pp": float(
                    (rv_m["Unidirectional_0plus3"].mean() - min(rv_m["Query_1plus2"].mean(), rv_m["Query_2plus1"].mean())) * 100.0
                ),
            },
        }

    # 4. Cross-dataset continuous multi-lead waveform companion: UCI 12-Lead Arrhythmia (#5)
    def build_arr_suites(recs: list[dict[str, Any]], medians: dict[str, np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        # ModularLeads4x2: 4 leads [DI, DII, V1(0..9 of V1_V6), V5(40..49 of V1_V6)] x [R-wave(+2), T-wave(+7)]
        di = np.array([r["DI_wave10"] for r in recs], dtype=np.float64)
        dii = np.array([r["DII_wave10"] for r in recs], dtype=np.float64)
        diii = np.array([r["DIII_wave10"] for r in recs], dtype=np.float64)
        avl = np.array([r["aVR_aVL_aVF_wave30"][10:20] for r in recs], dtype=np.float64)
        v_all = np.array([r["V1_V6_wave60"] for r in recs], dtype=np.float64)
        v_leads = [v_all[:, 10 * k : 10 * (k + 1)] for k in range(6)]

        raw_mod = np.column_stack(
            [di[:, 2], di[:, 7], dii[:, 2], dii[:, 7], v_leads[0][:, 2], v_leads[0][:, 7], v_leads[4][:, 2], v_leads[4][:, 7]]
        )
        raw_disp = np.column_stack(
            [di[:, 7], dii[:, 7], diii[:, 7], avl[:, 7], v_leads[0][:, 7], v_leads[1][:, 7], v_leads[3][:, 7], v_leads[5][:, 7]]
        )
        if medians is None:
            meds = {"mod": np.median(raw_mod, axis=0), "disp": np.median(raw_disp, axis=0)}
        else:
            meds = medians
        b_mod = (raw_mod > meds["mod"][None, :]).astype(np.uint8)
        b_disp = (raw_disp > meds["disp"][None, :]).astype(np.uint8)
        return b_mod, b_disp, meds

    tr_arr_mod, tr_arr_disp, arr_meds = build_arr_suites(arr_dev["train"])
    va_arr_mod, va_arr_disp, _ = build_arr_suites(arr_dev["val"], medians=arr_meds)
    ub_am, mu_am = compress_empirical_8bit(tr_arr_mod)
    ub_ad, mu_ad = compress_empirical_8bit(tr_arr_disp)
    m_arr_mod = solve_all_protocols_on_distribution(ub_am, mu_am, primary_abc, seed=810301)
    m_arr_disp = solve_all_protocols_on_distribution(ub_ad, mu_ad, primary_abc, seed=810302)
    rv_arr_mod = eval_protocols_per_patient(va_arr_mod, m_arr_mod)
    rv_arr_disp = eval_protocols_per_patient(va_arr_disp, m_arr_disp)

    # 5. Mandatory (#3) Subgroup & Mixture CVaR_0.90 safety audit on primary PTBXL_Clinical8
    safety_clin8 = subgroup_and_mixture_cvar_safety_audit_r8(
        static_protocols={"Unidirectional_0plus3": risks_clin8["Unidirectional_0plus3"]},
        adaptive_protocols={
            "Query_1plus2": risks_clin8["Query_1plus2"],
            "Query_2plus1": risks_clin8["Query_2plus1"],
            "Interactive_FRF_1_1_1": risks_clin8["Interactive_FRF_1_1_1"],
        },
        is_minority=va_minority,
        proposed_name=best_query_name,
        reference_static_name="Unidirectional_0plus3",
    )

    # Write ALL 3 lossless CSVs (primary PTBXL_Clinical8, companion PTBXL_Modular4x2, companion Arrhythmia)
    clin_rows = []
    for i, sid in enumerate(va_ids):
        clin_rows.append(
            {
                "source_id": sid,
                "is_minority_age_ge65": int(va_minority[i]),
                "validated_by_human": int(va_human[i]),
                "risk_0plus3": float(risks_clin8["Unidirectional_0plus3"][i]),
                "risk_1plus2": float(risks_clin8["Query_1plus2"][i]),
                "risk_2plus1": float(risks_clin8["Query_2plus1"][i]),
                "risk_1plus2_shuffled": float(risks_clin8["Query_1plus2_Shuffled"][i]),
                "risk_interactive_frf": float(risks_clin8["Interactive_FRF_1_1_1"][i]),
                "paired_delta_q_primary": float(delta_q_paired[i]),
            }
        )
    clin_csv_sha = write_lossless_csv_r8(out_dir / "per_source_metrics_dev.csv", clin_rows)

    mod_rows = []
    for i, sid in enumerate(va_ids):
        mod_rows.append(
            {
                "source_id": sid,
                "is_minority_age_ge65": int(va_minority[i]),
                "risk_0plus3": float(risks_mod8["Unidirectional_0plus3"][i]),
                "risk_1plus2": float(risks_mod8["Query_1plus2"][i]),
                "risk_2plus1": float(risks_mod8["Query_2plus1"][i]),
                "risk_1plus2_shuffled": float(risks_mod8["Query_1plus2_Shuffled"][i]),
                "risk_interactive_frf": float(risks_mod8["Interactive_FRF_1_1_1"][i]),
                "paired_delta_q_modular4x2": float(delta_q_mod[i]),
            }
        )
    mod_csv_sha = write_lossless_csv_r8(out_dir / "per_source_metrics_ptbxl_modular4x2_dev.csv", mod_rows)

    arr_rows = []
    for i, r_rec in enumerate(arr_dev["val"]):
        arr_rows.append(
            {
                "source_id": r_rec["source_id"],
                "mod_risk_0plus3": float(rv_arr_mod["Unidirectional_0plus3"][i]),
                "mod_risk_1plus2": float(rv_arr_mod["Query_1plus2"][i]),
                "mod_risk_2plus1": float(rv_arr_mod["Query_2plus1"][i]),
                "mod_risk_frf": float(rv_arr_mod["Interactive_FRF_1_1_1"][i]),
                "disp_risk_0plus3": float(rv_arr_disp["Unidirectional_0plus3"][i]),
                "disp_risk_1plus2": float(rv_arr_disp["Query_1plus2"][i]),
                "disp_risk_2plus1": float(rv_arr_disp["Query_2plus1"][i]),
                "disp_risk_frf": float(rv_arr_disp["Interactive_FRF_1_1_1"][i]),
            }
        )
    arr_csv_sha = write_lossless_csv_r8(out_dir / "per_source_metrics_arrhythmia_topology_dev.csv", arr_rows)

    gap_03 = float(model_clin8["sol_0plus3"]["certified_gap"])
    gates = {
        "g1_toy_identities_exact": bool(toy_res["passed"]),
        "g2_zero_or_tight_opt_cert": bool(
            gap_03 <= 0.002
            and model_clin8["sol_1plus2"]["certified_gap"] <= 1e-9
            and model_clin8["sol_2plus1"]["certified_gap"] <= 1e-9
        ),
        "g3_clinical8_delta_q_ge_0010": bool(delta_q_mean >= 0.010 and (delta_q_mean - gap_03) >= 0.010),
        "g4_patient_ci95_low_gt_0010": bool(
            boot_clin8["ci95_low"] > 0.010 and sf_clin8_0["p_exact_one_sided"] < 0.025
        ),
        "g5_shuffled_query_degrades": bool(shuf_deg_clin8 >= 0.005),
    }
    holdout_eligible = all(gates[k] for k in REQUIRED_GATE_KEYS)

    frozen_payload = {
        "experiment_id": EXP_ID,
        "primary_abc": list(primary_abc),
        "bootstrap_seed": 810002,
        "best_query_protocol_clinical8": best_query_name,
        "ptbxl_clinical8_model": model_clin8,
        "ptbxl_modular4x2_model": model_mod8,
        "arrhythmia_medians": {k: v.tolist() for k, v in arr_meds.items()},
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
        "toy_exact_verification": toy_res,
        "ptbxl_clinical8_primary": {
            "n_train_patients": int(tr_clin8.shape[0]),
            "n_val_patients": int(va_clin8.shape[0]),
            "n_unique_train_states": int(ub_clin.shape[0]),
            "total_correlation_bits_train": total_correlation_bits(tr_clin8),
            "train_0plus3_ub": model_clin8["sol_0plus3"]["train_ub"],
            "train_0plus3_lb": model_clin8["sol_0plus3"]["train_lb"],
            "train_0plus3_certified_gap": gap_03,
            "train_1plus2_exact": model_clin8["sol_1plus2"]["train_risk"],
            "train_2plus1_exact": model_clin8["sol_2plus1"]["train_risk"],
            "train_interactive_frf": model_clin8["sol_frf"]["train_risk"],
            "train_opt_certified_delta_q_bounds_pp": [x * 100.0 for x in train_opt_delta_bounds],
            "val_protocol_means": {k: float(v.mean()) for k, v in risks_clin8.items()},
            "best_query_protocol": best_query_name,
            "val_delta_q_mean": delta_q_mean,
            "val_delta_q_pp": delta_q_mean * 100.0,
            "val_delta_q_human_validated_subset_pp": delta_q_human_val * 100.0,
            "val_shuffled_1plus2_degradation_pp": shuf_deg_clin8 * 100.0,
            "bootstrap": boot_clin8,
            "signflip_delta0": sf_clin8_0,
            "signflip_mesi_0010": sf_clin8_mesi,
        },
        "ptbxl_modular4x2_companion": {
            "n_unique_train_states": int(ub_mod.shape[0]),
            "total_correlation_bits_train": total_correlation_bits(tr_mod8),
            "train_0plus3_ub": model_mod8["sol_0plus3"]["train_ub"],
            "train_0plus3_lb": model_mod8["sol_0plus3"]["train_lb"],
            "train_0plus3_certified_gap": model_mod8["sol_0plus3"]["certified_gap"],
            "train_1plus2_exact": model_mod8["sol_1plus2"]["train_risk"],
            "train_2plus1_exact": model_mod8["sol_2plus1"]["train_risk"],
            "train_interactive_frf": model_mod8["sol_frf"]["train_risk"],
            "val_protocol_means": {k: float(v.mean()) for k, v in risks_mod8.items()},
            "best_query_protocol": bq_mod,
            "val_delta_q_pp": float(delta_q_mod.mean() * 100.0),
            "bootstrap": boot_mod8,
        },
        "deadline_and_hazard_phase_diagram": deadline_sweep,
        "companion_arrhythmia_lead_topology": {
            "modular_leads_4x2": {
                "total_correlation_bits_train": total_correlation_bits(tr_arr_mod),
                "val_protocol_means": {k: float(v.mean()) for k, v in rv_arr_mod.items()},
                "val_delta_q_pp": float(
                    (rv_arr_mod["Unidirectional_0plus3"].mean() - min(rv_arr_mod["Query_1plus2"].mean(), rv_arr_mod["Query_2plus1"].mean()))
                    * 100.0
                ),
            },
            "dispersed_leads_8": {
                "total_correlation_bits_train": total_correlation_bits(tr_arr_disp),
                "val_protocol_means": {k: float(v.mean()) for k, v in rv_arr_disp.items()},
                "val_delta_q_pp": float(
                    (rv_arr_disp["Unidirectional_0plus3"].mean() - min(rv_arr_disp["Query_1plus2"].mean(), rv_arr_disp["Query_2plus1"].mean()))
                    * 100.0
                ),
            },
        },
        "subgroup_and_cvar90_safety_audit": safety_clin8,
        "provenance": {
            "ptbxl_dev_manifest_sha256": sha256_file(ptb_dev_path),
            "arrhythmia_dev_manifest_sha256": sha256_file(arr_dev_path),
            "primary_dev_csv_sha256": clin_csv_sha,
            "modular4x2_companion_dev_csv_sha256": mod_csv_sha,
            "arrhythmia_companion_dev_csv_sha256": arr_csv_sha,
            "frozen_params_sha256": frozen_sha,
        },
    }
    (out_dir / "summary_dev.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"experiment_id": EXP_ID, "holdout_eligible": holdout_eligible, "gates": gates, "val_delta_q_pp": delta_q_mean * 100.0}, indent=2))


def run_confirm_holdout(
    *,
    expected_git_commit: str | None,
    expected_frozen_sha256: str | None,
    expected_holdout_manifest_sha256: str | None,
) -> None:
    out_dir = REPO_ROOT / OUT_DIR_REL
    dev_sum_path = out_dir / "summary_dev.json"
    frozen_path = out_dir / "frozen_dev_params.json"
    holdout_path = REPO_ROOT / "rounds/round8/manifests/ptbxl_fold10_confirm_holdout.json"
    lock_path = out_dir / "one_shot_holdout_consumed.lock"

    watched = [
        "rounds/round8/reviews/R8_adversarial_review.md",
        "rounds/round8/protocols/R8_S4_PREREGISTERED_PROTOCOL.md",
        "scripts/prepare_and_verify_r8_datasets.py",
        "experiments/exp_r8_01_deadline_query_topology/run_exp_r8_01.py",
        f"{OUT_DIR_REL}/summary_dev.json",
        f"{OUT_DIR_REL}/per_source_metrics_dev.csv",
        f"{OUT_DIR_REL}/per_source_metrics_ptbxl_modular4x2_dev.csv",
        f"{OUT_DIR_REL}/per_source_metrics_arrhythmia_topology_dev.csv",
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
            "ptbxl_dev_manifest_sha256": REPO_ROOT / "rounds/round8/manifests/ptbxl_dev.json",
            "arrhythmia_dev_manifest_sha256": REPO_ROOT / "rounds/round8/manifests/uci_arrhythmia5_dev.json",
            "primary_dev_csv_sha256": out_dir / "per_source_metrics_dev.csv",
            "modular4x2_companion_dev_csv_sha256": out_dir / "per_source_metrics_ptbxl_modular4x2_dev.csv",
            "arrhythmia_companion_dev_csv_sha256": out_dir / "per_source_metrics_arrhythmia_topology_dev.csv",
        },
        consumption_lock_path=lock_path,
        holdout_manifest_path=holdout_path,
        anchor_key_in_cert="ptbxl_fold10_confirm_holdout",
        watched_rel_paths=watched,
        expected_git_commit=expected_git_commit,
        expected_frozen_sha256=expected_frozen_sha256,
        expected_holdout_manifest_sha256=expected_holdout_manifest_sha256,
    )

    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    ho_data = json.loads(holdout_path.read_text(encoding="utf-8"))
    ho_clin8 = np.array([r["tasks_clinical8"] for r in ho_data["confirm_holdout"]], dtype=np.uint8)
    ho_ids = [r["source_id"] for r in ho_data["confirm_holdout"]]
    ho_min = np.array([int(r["subgroup_age_ge65"]) == 1 for r in ho_data["confirm_holdout"]], dtype=bool)

    risks_ho = eval_protocols_per_patient(ho_clin8, frozen["ptbxl_clinical8_model"])
    bq_ho = protocol_level_paired_diffs_r8(
        {"Query_1plus2": risks_ho["Query_1plus2"], "Query_2plus1": risks_ho["Query_2plus1"]},
        risks_ho["Unidirectional_0plus3"],
    )["best_competitor_name"]
    delta_ho = risks_ho["Unidirectional_0plus3"] - risks_ho[bq_ho]
    boot_ho = paired_bootstrap_r8(delta_ho, seed=int(frozen["bootstrap_seed"]), num_boot=10000)
    sf_ho = exact_weighted_signflip_test_r8(delta_ho, delta=0.0)

    rows = []
    for i, sid in enumerate(ho_ids):
        rows.append(
            {
                "source_id": sid,
                "is_minority_age_ge65": int(ho_min[i]),
                "risk_0plus3": float(risks_ho["Unidirectional_0plus3"][i]),
                "risk_1plus2": float(risks_ho["Query_1plus2"][i]),
                "risk_2plus1": float(risks_ho["Query_2plus1"][i]),
                "risk_1plus2_shuffled": float(risks_ho["Query_1plus2_Shuffled"][i]),
                "risk_interactive_frf": float(risks_ho["Interactive_FRF_1_1_1"][i]),
                "paired_delta_q_primary": float(delta_ho[i]),
            }
        )
    ho_csv_sha = write_lossless_csv_r8(out_dir / "per_source_metrics_confirm_holdout.csv", rows)
    out_sum = {
        "experiment_id": EXP_ID,
        "mode": "confirm_holdout",
        "gate_info": gate_info,
        "n_confirm_patients": int(ho_clin8.shape[0]),
        "best_query_protocol": bq_ho,
        "protocol_means": {k: float(v.mean()) for k, v in risks_ho.items()},
        "delta_q_mean": float(delta_ho.mean()),
        "delta_q_pp": float(delta_ho.mean() * 100.0),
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
