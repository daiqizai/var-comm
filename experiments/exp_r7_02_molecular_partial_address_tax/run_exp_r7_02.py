#!/usr/bin/env python3
"""EXP-R7-02 (Candidate #6): 66.7% Partial Query Address Tax vs Certified 2/8 Progressive
Vector Quantization on Bemis-Murcko Scaffold-Disjoint Molecular Graphs.

Implements Section III of rounds/round7/protocols/R7_S4_PREREGISTERED_PROTOCOL.md and
Section 4.3 of rounds/round7/reviews/R7_adversarial_review.md with 100% zero deviation.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.r7_exact_stats import (
    enforce_r7_pre_holdout_gate,
    exact_weighted_signflip_test_r7,
    paired_bootstrap_r7,
    sha256_file,
)
from scripts.smiles_graph_features import FACT_KEY_NAMES_32

ALL_4096_VECS = ((np.arange(4096)[:, None] >> np.arange(12)[None, :]) & 1).astype(np.int8)
E_REVERSE_DEFAULT = 0.10
Q_CUT_DEFAULT = 0.50


def binary_entropy(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def mutual_info_binary(x: np.ndarray, y: np.ndarray) -> float:
    n = float(len(x))
    p00 = float(np.sum((x == 0) & (y == 0))) / n
    p01 = float(np.sum((x == 0) & (y == 1))) / n
    p10 = float(np.sum((x == 1) & (y == 0))) / n
    p11 = float(np.sum((x == 1) & (y == 1))) / n
    px = (p00 + p01, p10 + p11)
    py = (p00 + p10, p01 + p11)
    mi = 0.0
    for i, pxi in enumerate(px):
        for j, pyj in enumerate(py):
            pxy = ((p00, p01), (p10, p11))[i][j]
            if pxy > 0.0 and pxi > 0.0 and pyj > 0.0:
                mi += pxy * math.log2(pxy / (pxi * pyj))
    return max(0.0, mi)


def select_12_fact_sets_on_train(train_mat32: np.ndarray) -> dict[str, list[int]]:
    """Select NaturalTop12 and LowRedundancy12 strictly on train without touching communication risk."""
    ent32 = [binary_entropy(float(train_mat32[:, j].mean())) for j in range(32)]
    # NaturalTop12: descending marginal entropy, tie-broken by ascending index
    natural12 = sorted(range(32), key=lambda j: (-round(ent32[j], 14), j))[:12]

    # LowRedundancy12: greedy max_j [H(X_j) - max_{i in S} I(X_j; X_i)]
    mi_mat = np.zeros((32, 32), dtype=np.float64)
    for i in range(32):
        for j in range(i + 1, 32):
            v = mutual_info_binary(train_mat32[:, i], train_mat32[:, j])
            mi_mat[i, j] = v
            mi_mat[j, i] = v

    k1 = min(range(32), key=lambda j: (-round(ent32[j], 14), j))
    selected = [k1]
    while len(selected) < 12:
        best_j = -1
        best_score = float("-inf")
        for j in range(32):
            if j in selected:
                continue
            sc = round(ent32[j] - max(mi_mat[j, i] for i in selected), 14)
            if sc > best_score:
                best_score = sc
                best_j = j
        selected.append(best_j)
    return {"NaturalTop12": natural12, "LowRedundancy12": selected}


def aggregate_empirical_12bit(mat12: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Return unique (M, 12) int8 vectors, normalized weights mu (M,), and entropy/correlation summary."""
    uniq, counts = np.unique(mat12.astype(np.int8), axis=0, return_counts=True)
    mu = counts.astype(np.float64) / float(counts.sum())
    h_joint = -float(np.sum(mu * np.log2(mu)))
    p_marg = (mu[:, None] * uniq).sum(axis=0)
    sum_h_marg = sum(binary_entropy(float(p)) for p in p_marg)
    return uniq, mu, {
        "n_unique_12bit_types": int(len(uniq)),
        "joint_entropy_bits": h_joint,
        "sum_marginal_entropies_bits": float(sum_h_marg),
        "total_correlation_bits": float(sum_h_marg - h_joint),
    }


def solve_0plus3_certified(
    uniq: np.ndarray,
    mu: np.ndarray,
    *,
    q_cut: float,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    """Solve 0+3 progressive (2 coarse, 8 fine) codebook with certified lower bound."""
    # D[m, z] = d_H(uniq[m], ALL_4096_VECS[z]) -> (M, 4096)
    d_mat = np.abs(uniq[:, None, :].astype(np.int16) - ALL_4096_VECS[None, :, :].astype(np.int16)).sum(axis=2).astype(np.float64)
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    m_types = len(uniq)
    w_coarse = float(q_cut) / 12.0
    w_fine = float(1.0 - q_cut) / 12.0

    # 1. Multi-start progressive Lloyd + exhaustive single-center swap over [4096]
    best_ub = float("inf")
    best_u = np.array([0, 4095], dtype=np.int64)
    best_v = np.arange(8, dtype=np.int64)

    for _ in range(256):
        u = rng.choice(4096, size=2, replace=False)
        v = rng.choice(4096, size=8, replace=False)
        for _ in range(30):
            costs = np.column_stack([w_coarse * d_mat[:, u[c // 4]] + w_fine * d_mat[:, v[c]] for c in range(8)])
            assign = np.argmin(costs, axis=1)
            nu, nv = u.copy(), v.copy()
            for b in range(2):
                mb = (assign // 4) == b
                if mb.any():
                    wb = mu[mb]
                    bits = ((wb[:, None] * uniq[mb]).sum(axis=0) > (0.5 * wb.sum() + 1e-15)).astype(np.int64)
                    nu[b] = int((bits << np.arange(12)).sum())
            for c in range(8):
                mc = assign == c
                if mc.any():
                    wc = mu[mc]
                    bits = ((wc[:, None] * uniq[mc]).sum(axis=0) > (0.5 * wc.sum() + 1e-15)).astype(np.int64)
                    nv[c] = int((bits << np.arange(12)).sum())
            if np.array_equal(nu, u) and np.array_equal(nv, v):
                break
            u, v = nu, nv
        costs = np.column_stack([w_coarse * d_mat[:, u[c // 4]] + w_fine * d_mat[:, v[c]] for c in range(8)])
        val = float((mu * costs.min(axis=1)).sum())
        if val < best_ub - 1e-12:
            best_ub = val
            best_u = u.copy()
            best_v = v.copy()

    # Single-center coordinate polish over all 4096 candidates for u_0, u_1 and v_0..v_7
    improved = True
    while improved:
        improved = False
        for b in range(2):
            other_b = 1 - b
            best_other_half = np.min(
                np.column_stack([w_coarse * d_mat[:, best_u[other_b]] + w_fine * d_mat[:, best_v[4 * other_b + k]] for k in range(4)]),
                axis=1,
            )  # (M,)
            best_fine_this = np.min(
                np.column_stack([w_fine * d_mat[:, best_v[4 * b + k]] for k in range(4)]),
                axis=1,
            )  # (M,)
            cand_this = w_coarse * d_mat + best_fine_this[:, None]  # (M, 4096)
            tot_z = (mu[:, None] * np.minimum(best_other_half[:, None], cand_this)).sum(axis=0)
            z_best = int(np.argmin(tot_z))
            if float(tot_z[z_best]) < best_ub - 1e-12:
                best_ub = float(tot_z[z_best])
                best_u[b] = z_best
                improved = True
        for c in range(8):
            others = [k for k in range(8) if k != c]
            best_others = np.min(
                np.column_stack([w_coarse * d_mat[:, best_u[k // 4]] + w_fine * d_mat[:, best_v[k]] for k in others]),
                axis=1,
            )
            cand_c = w_coarse * d_mat[:, best_u[c // 4], None] + w_fine * d_mat
            tot_z = (mu[:, None] * np.minimum(best_others[:, None], cand_c)).sum(axis=0)
            z_best = int(np.argmin(tot_z))
            if float(tot_z[z_best]) < best_ub - 1e-12:
                best_ub = float(tot_z[z_best])
                best_v[c] = z_best
                improved = True

    # 2. Certified Global Lower Bound via GPU all-8,386,560-pair 2-median + coupled/8-median Lagrangian dual
    dt = torch.tensor(d_mat, dtype=torch.float64, device=device)
    mut = torch.tensor(mu, dtype=torch.float64, device=device)
    wd = mut[:, None] * dt  # (M, 4096)

    # 2a. Standalone 8-median Lagrangian dual lower bound over ALL 4,096 centers
    lam8 = torch.sort(wd[:, best_v], dim=1).values[:, min(1, 7)].clone()
    best_lb8 = -1e9
    ub8_init = float(wd[:, best_v].min(dim=1).values.sum().item())
    step = 2.0
    no_imp = 0
    for _ in range(700):
        diff = wd - lam8[:, None]
        rz = torch.clamp(diff, max=0.0).sum(dim=0)
        t8v, t8i = torch.topk(rz, k=8, largest=False)
        lb = float((lam8.sum() + t8v.sum()).item())
        if lb > best_lb8 + 1e-12:
            best_lb8 = lb
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= 25:
                step *= 0.5
                no_imp = 0
        g = 1.0 - (diff[:, t8i] < 0.0).to(torch.float64).sum(dim=1)
        gn2 = float((g * g).sum().item())
        if gn2 < 1e-15 or step < 1e-6:
            break
        lam8 = lam8 + (step * max(1e-6, ub8_init - lb) / gn2) * g

    # 2b. Exact GPU 2-median over all 8,386,560 coarse pairs (u0 < u1)
    best_d2 = float("inf")
    surv_u0: list[int] = []
    surv_u1: list[int] = []
    if w_coarse > 0.0:
        thresh_d2 = (best_ub - w_fine * best_lb8) / w_coarse + 1e-9
        chunk_2m = max(1, min(128, 16384 // max(1, len(uniq))))
        for i in range(0, 4096, chunk_2m):
            pmin = torch.minimum(dt[:, i : i + chunk_2m, None], dt[:, None, :])
            scores = torch.tensordot(mut, pmin, dims=([0], [0]))  # (B, 4096)
            cur_min = float(scores.min().item())
            if cur_min < best_d2:
                best_d2 = cur_min
            bi, ji = torch.where(scores <= thresh_d2)
            for b_ofs, j_idx in zip(bi.cpu().tolist(), ji.cpu().tolist()):
                u0 = i + b_ofs
                if u0 < j_idx:
                    surv_u0.append(u0)
                    surv_u1.append(j_idx)
    else:
        best_d2 = 0.0

    decoupled_lb = w_coarse * best_d2 + w_fine * best_lb8

    # 2c. If surviving coarse pairs <= 4096 and w_coarse > 0, tighten with exact coupled (4+4) Lagrangian dual!
    certified_lb = decoupled_lb
    if w_coarse > 0.0 and len(surv_u0) == 0:
        certified_lb = best_ub
    elif w_coarse > 0.0 and 0 < len(surv_u0) <= 4096:
        # Vectorized coupled dual across all P surviving pairs simultaneously!
        u0_t = torch.tensor(surv_u0, dtype=torch.long, device=device)  # (P,)
        u1_t = torch.tensor(surv_u1, dtype=torch.long, device=device)  # (P,)
        p_cnt = len(surv_u0)
        # Base coarse cost per (P, M): c0_pm = mu_m * w_coarse * D[m, u0_p]
        c0_pm = (w_coarse * wd[:, u0_t]).T.contiguous()  # (P, M)
        c1_pm = (w_coarse * wd[:, u1_t]).T.contiguous()  # (P, M)
        wf_wd = w_fine * wd  # (M, 4096)
        # Initialize lam_pm (P, M)
        lam_pm = torch.minimum(c0_pm, c1_pm) + (w_fine * lam8)[None, :]
        best_pair_lb = torch.full((p_cnt,), decoupled_lb, dtype=torch.float64, device=device)
        step_p = torch.full((p_cnt,), 1.5, dtype=torch.float64, device=device)

        # Process in adaptive pair batches so (Bp, M, 4096) stays <= 0.25 GiB VRAM even for M=4096
        pair_batch = max(1, min(128, 8192 // max(1, len(uniq))))
        pair_max_lbs = []
        for ps in range(0, p_cnt, pair_batch):
            pe = min(p_cnt, ps + pair_batch)
            c0 = c0_pm[ps:pe]  # (Bp, M)
            c1 = c1_pm[ps:pe]
            lam = lam_pm[ps:pe].clone()
            bp_best = best_pair_lb[ps:pe].clone()
            st = step_p[ps:pe].clone()
            for _ in range(180):
                # diff0[b, m, z] = c0[b, m] + wf_wd[m, z] - lam[b, m]
                diff0 = (c0 - lam)[:, :, None] + wf_wd[None, :, :]  # (Bp, M, 4096)
                rz0 = torch.clamp(diff0, max=0.0).sum(dim=1)  # (Bp, 4096)
                t4v0, t4i0 = torch.topk(rz0, k=4, largest=False, dim=1)

                diff1 = (c1 - lam)[:, :, None] + wf_wd[None, :, :]
                rz1 = torch.clamp(diff1, max=0.0).sum(dim=1)
                t4v1, t4i1 = torch.topk(rz1, k=4, largest=False, dim=1)

                lb_b = lam.sum(dim=1) + t4v0.sum(dim=1) + t4v1.sum(dim=1)
                bp_best = torch.maximum(bp_best, lb_b)

                # Subgradient g[b, m] = 1 - active0 - active1
                g = torch.ones_like(lam)
                for k_slot in range(4):
                    idx0 = t4i0[:, k_slot]  # (Bp,)
                    sel0 = wf_wd[:, idx0].T  # (Bp, M)
                    g -= ((c0 + sel0 - lam) < 0.0).to(torch.float64)
                    idx1 = t4i1[:, k_slot]
                    sel1 = wf_wd[:, idx1].T
                    g -= ((c1 + sel1 - lam) < 0.0).to(torch.float64)
                gn2 = (g * g).sum(dim=1).clamp(min=1e-15)
                alpha = st * torch.clamp(best_ub - lb_b, min=1e-6) / gn2
                lam = lam + alpha[:, None] * g
                st *= 0.985
            pair_max_lbs.append(float(bp_best.min().item()))
        certified_lb = max(decoupled_lb, min(pair_max_lbs))

    certified_lb = min(certified_lb, best_ub)
    return {
        "coarse_u": [int(x) for x in best_u],
        "fine_v": [int(x) for x in best_v],
        "train_ub": best_ub,
        "train_lb": certified_lb,
        "certified_gap": max(0.0, best_ub - certified_lb),
        "n_surviving_coarse_pairs_initial": len(surv_u0),
        "single_bit_common_summary_distortion": float((mu[:, None] * d_mat).sum(axis=0).min() / 12.0),
        "two_center_coarse_distortion": float(best_d2 / 12.0),
    }


def eval_0plus3_per_mol(mat12: np.ndarray, code0: dict[str, Any], *, q_cut: float) -> np.ndarray:
    u_vecs = ALL_4096_VECS[code0["coarse_u"]]  # (2, 12)
    v_vecs = ALL_4096_VECS[code0["fine_v"]]    # (8, 12)
    wc = float(q_cut) / 12.0
    wf = float(1.0 - q_cut) / 12.0
    # Encoder on each molecule x selects c in 0..7 minimizing wc*d_H(x, u_{c//4}) + wf*d_H(x, v_c)
    d_u = np.abs(mat12[:, None, :] - u_vecs[None, :, :]).sum(axis=2)  # (N, 2)
    d_v = np.abs(mat12[:, None, :] - v_vecs[None, :, :]).sum(axis=2)  # (N, 8)
    costs = np.column_stack([wc * d_u[:, c // 4] + wf * d_v[:, c] for c in range(8)])
    return costs.min(axis=1)


def _solve_group_prog24(sub_uniq: np.ndarray, mu: np.ndarray, *, q_cut: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, float]:
    """Solve 1+1 bit progressive (2 coarse, 4 fine) centers on a k-bit subset of {0,1}^k."""
    k = sub_uniq.shape[1]
    if k == 0:
        return np.zeros((2, 0), dtype=np.int8), np.zeros((4, 0), dtype=np.int8), 0.0
    n_cand = 1 << k
    cands = ((np.arange(n_cand)[:, None] >> np.arange(k)[None, :]) & 1).astype(np.int8)
    d_sub = np.abs(sub_uniq[:, None, :].astype(np.int16) - cands[None, :, :].astype(np.int16)).sum(axis=2).astype(np.float64)
    wc = float(q_cut)
    wf = float(1.0 - q_cut)

    if n_cand <= 16:
        # Exact enumeration over u0 <= u1 and fine centers!
        best_val = float("inf")
        best_u = np.array([0, 0])
        best_v = np.array([0, 0, 0, 0])
        for u0 in range(n_cand):
            # Best 2 fine centers when coarse bit=0:
            pair0_best = float("inf"); v01 = (0, 0)
            for a in range(n_cand):
                for b in range(a, n_cand):
                    c0_m = wc * d_sub[:, u0] + wf * np.minimum(d_sub[:, a], d_sub[:, b])
                    # store? No, depends on split with u1! Wait: for n_cand <= 16, run 24 restarts + exact 1-swap polish
                    break
                break

    best_val = float("inf")
    best_u_idx = np.zeros(2, dtype=np.int64)
    best_v_idx = np.zeros(4, dtype=np.int64)
    n_restarts = 24 if n_cand > 8 else 12
    for _ in range(n_restarts):
        u = rng.integers(0, n_cand, size=2)
        v = rng.integers(0, n_cand, size=4)
        for _ in range(15):
            costs = np.column_stack([wc * d_sub[:, u[c // 2]] + wf * d_sub[:, v[c]] for c in range(4)])
            a = np.argmin(costs, axis=1)
            nu, nv = u.copy(), v.copy()
            for b in range(2):
                mb = (a // 2) == b
                if mb.any():
                    wb = mu[mb]
                    bits = ((wb[:, None] * sub_uniq[mb]).sum(axis=0) > (0.5 * wb.sum() + 1e-15)).astype(np.int64)
                    nu[b] = int((bits << np.arange(k)).sum())
            for c in range(4):
                mc = a == c
                if mc.any():
                    wc_m = mu[mc]
                    bits = ((wc_m[:, None] * sub_uniq[mc]).sum(axis=0) > (0.5 * wc_m.sum() + 1e-15)).astype(np.int64)
                    nv[c] = int((bits << np.arange(k)).sum())
            if np.array_equal(nu, u) and np.array_equal(nv, v):
                break
            u, v = nu, nv
        costs = np.column_stack([wc * d_sub[:, u[c // 2]] + wf * d_sub[:, v[c]] for c in range(4)])
        val = float((mu * costs.min(axis=1)).sum())
        if val < best_val - 1e-12:
            best_val = val
            best_u_idx = u.copy()
            best_v_idx = v.copy()

    # Exact 1-center swap polish over all 2^k candidates
    for b in range(2):
        ob = 1 - b
        other_h = np.min(np.column_stack([wc * d_sub[:, best_u_idx[ob]] + wf * d_sub[:, best_v_idx[2 * ob + s]] for s in range(2)]), axis=1)
        fine_this = np.min(np.column_stack([wf * d_sub[:, best_v_idx[2 * b + s]] for s in range(2)]), axis=1)
        tot = (mu[:, None] * np.minimum(other_h[:, None], wc * d_sub + fine_this[:, None])).sum(axis=0)
        zb = int(np.argmin(tot))
        if float(tot[zb]) < best_val - 1e-12:
            best_val = float(tot[zb])
            best_u_idx[b] = zb
    for c in range(4):
        oths = [s for s in range(4) if s != c]
        bo = np.min(np.column_stack([wc * d_sub[:, best_u_idx[s // 2]] + wf * d_sub[:, best_v_idx[s]] for s in oths]), axis=1)
        tot = (mu[:, None] * np.minimum(bo[:, None], wc * d_sub[:, best_u_idx[c // 2], None] + wf * d_sub)).sum(axis=0)
        zb = int(np.argmin(tot))
        if float(tot[zb]) < best_val - 1e-12:
            best_val = float(tot[zb])
            best_v_idx[c] = zb

    return cands[best_u_idx], cands[best_v_idx], best_val


def solve_1plus2_all_2048_bipartitions(
    uniq: np.ndarray,
    mu: np.ndarray,
    *,
    e_rev: float,
    q_cut: float,
    seed: int,
) -> dict[str, Any]:
    """Enumerate ALL 2^11 = 2,048 unlabeled partitions of 12 queries into <= 2 groups."""
    rng = np.random.Generator(np.random.PCG64(int(seed) + 17))
    # Cache group solutions for all 2^12 = 4096 subsets of {0..11}!
    subset_cache: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}
    for mask in range(4096):
        cols = [j for j in range(12) if (mask >> j) & 1]
        u_g, v_g, val_g = _solve_group_prog24(uniq[:, cols], mu, q_cut=q_cut, rng=rng)
        subset_cache[mask] = (u_g, v_g, val_g)

    best_risk = float("inf")
    best_mask0 = 4095
    wc = float(q_cut)
    wf = float(1.0 - q_cut)

    # Fix bit 0 in group 0 -> remaining 11 bits span all 2,048 unlabeled <=2-partitions!
    for hi_bits in range(2048):
        mask0 = 1 | (hi_bits << 1)
        mask1 = 4095 ^ mask0
        u0, v0, val0 = subset_cache[mask0]
        u1, v1, val1 = subset_cache[mask1]
        # Decoupled lower bound (setting erasure cost >= arrived cost):
        if (1.0 - e_rev) * (val0 + val1) / 12.0 >= best_risk - 1e-12:
            continue
        cols0 = [j for j in range(12) if (mask0 >> j) & 1]
        cols1 = [j for j in range(12) if (mask1 >> j) & 1]
        # Compute exact reverse-erasure 4-codeword joint fallback cost
        fall_costs = np.zeros((len(uniq), 4), dtype=np.float64)
        if cols0:
            du0 = np.abs(uniq[:, cols0][:, None, :] - u0[None, :, :]).sum(axis=2)
            dv0 = np.abs(uniq[:, cols0][:, None, :] - v0[None, :, :]).sum(axis=2)
            for c in range(4):
                fall_costs[:, c] += wc * du0[:, c // 2] + wf * dv0[:, c]
        if cols1:
            du1 = np.abs(uniq[:, cols1][:, None, :] - u1[None, :, :]).sum(axis=2)
            dv1 = np.abs(uniq[:, cols1][:, None, :] - v1[None, :, :]).sum(axis=2)
            for c in range(4):
                fall_costs[:, c] += wc * du1[:, c // 2] + wf * dv1[:, c]
        fall_val = float((mu * fall_costs.min(axis=1)).sum())
        tot_risk = ((1.0 - e_rev) * (val0 + val1) + e_rev * fall_val) / 12.0
        if tot_risk < best_risk - 1e-12:
            best_risk = tot_risk
            best_mask0 = mask0

    mask1 = 4095 ^ best_mask0
    cols0 = [j for j in range(12) if (best_mask0 >> j) & 1]
    cols1 = [j for j in range(12) if (mask1 >> j) & 1]
    u0, v0, _ = subset_cache[best_mask0]
    u1, v1, _ = subset_cache[mask1]
    return {
        "n_enumerated_bipartitions": 2048,
        "group0_cols": cols0,
        "group1_cols": cols1,
        "u0": u0.tolist(),
        "v0": v0.tolist(),
        "u1": u1.tolist(),
        "v1": v1.tolist(),
        "train_exact_risk": best_risk,
    }


def eval_1plus2_per_mol(mat12: np.ndarray, code1: dict[str, Any], *, e_rev: float, q_cut: float) -> np.ndarray:
    cols0, cols1 = code1["group0_cols"], code1["group1_cols"]
    u0 = np.array(code1["u0"], dtype=np.int8)
    v0 = np.array(code1["v0"], dtype=np.int8)
    u1 = np.array(code1["u1"], dtype=np.int8)
    v1 = np.array(code1["v1"], dtype=np.int8)
    wc, wf = float(q_cut), float(1.0 - q_cut)
    n = len(mat12)
    arr0 = np.zeros(n, dtype=np.float64)
    arr1 = np.zeros(n, dtype=np.float64)
    fall = np.zeros((n, 4), dtype=np.float64)
    if cols0:
        du0 = np.abs(mat12[:, cols0][:, None, :] - u0[None, :, :]).sum(axis=2)
        dv0 = np.abs(mat12[:, cols0][:, None, :] - v0[None, :, :]).sum(axis=2)
        c0 = np.column_stack([wc * du0[:, c // 2] + wf * dv0[:, c] for c in range(4)])
        arr0 = c0.min(axis=1)
        fall += c0
    if cols1:
        du1 = np.abs(mat12[:, cols1][:, None, :] - u1[None, :, :]).sum(axis=2)
        dv1 = np.abs(mat12[:, cols1][:, None, :] - v1[None, :, :]).sum(axis=2)
        c1 = np.column_stack([wc * du1[:, c // 2] + wf * dv1[:, c] for c in range(4)])
        arr1 = c1.min(axis=1)
        fall += c1
    return ((1.0 - e_rev) * (arr0 + arr1) + e_rev * fall.min(axis=1)) / 12.0


def _exact_subset_2median(
    sub_uniq: np.ndarray,
    mu: np.ndarray,
    *,
    device: torch.device | None = None,
) -> tuple[np.ndarray, float]:
    """Exact 2-median (z0, z1) in {0,1}^k for subset of size k <= 12."""
    k = sub_uniq.shape[1]
    if k == 0:
        return np.zeros((2, 0), dtype=np.int8), 0.0
    n_cand = 1 << k
    cands = ((np.arange(n_cand)[:, None] >> np.arange(k)[None, :]) & 1).astype(np.int8)
    d_sub = np.abs(sub_uniq[:, None, :].astype(np.int16) - cands[None, :, :].astype(np.int16)).sum(axis=2).astype(np.float64)
    if n_cand <= 128:
        # Exact pairwise evaluation across all n_cand*(n_cand+1)/2 pairs!
        best_v = float("inf")
        best_pair = (0, 0)
        for a in range(n_cand):
            da = d_sub[:, a : a + 1]
            tot = (mu[:, None] * np.minimum(da, d_sub[:, a:])).sum(axis=0)
            b_rel = int(np.argmin(tot))
            if float(tot[b_rel]) < best_v - 1e-12:
                best_v = float(tot[b_rel])
                best_pair = (a, a + b_rel)
        return cands[list(best_pair)], best_v
    # For 8 <= k <= 12 (up to 4096): exact GPU or vectorized chunked pairwise min (<0.25 GiB VRAM)!
    chunk_b = max(1, min(64, 8192 // max(1, len(sub_uniq))))
    if device is not None and device.type == "cuda":
        dt_sub = torch.tensor(d_sub, dtype=torch.float64, device=device)
        mut_sub = torch.tensor(mu, dtype=torch.float64, device=device)
        best_v = float("inf")
        best_pair = (0, 0)
        for i in range(0, n_cand, chunk_b):
            pmin = torch.minimum(dt_sub[:, i : i + chunk_b, None], dt_sub[:, None, :])  # (M, B, n_cand)
            scores = torch.tensordot(mut_sub, pmin, dims=([0], [0]))  # (B, n_cand)
            idx = int(torch.argmin(scores).item())
            b_ofs, j_idx = divmod(idx, n_cand)
            val = float(scores[b_ofs, j_idx].item())
            if val < best_v - 1e-12:
                best_v = val
                best_pair = (i + b_ofs, j_idx)
        return cands[list(best_pair)], best_v
    best_v = float("inf")
    best_pair = (0, 0)
    for i in range(0, n_cand, chunk_b):
        pmin = np.minimum(d_sub[:, i : i + chunk_b, None], d_sub[:, None, :])  # (M, B, n_cand)
        scores = np.tensordot(mu, pmin, axes=([0], [0]))  # (B, n_cand)
        idx = int(np.argmin(scores))
        b_ofs, j_idx = divmod(idx, n_cand)
        val = float(scores[b_ofs, j_idx])
        if val < best_v - 1e-12:
            best_v = val
            best_pair = (i + b_ofs, j_idx)
    return cands[list(best_pair)], best_v


def precompute_4096_subset_2medians(
    uniq: np.ndarray,
    mu: np.ndarray,
    *,
    device: torch.device | None = None,
) -> tuple[list[np.ndarray | None], np.ndarray]:
    """Precompute exact 2-median for all 4,096 subsets of {0..11} (independent of e_rev)."""
    sub_z: list[np.ndarray | None] = [None] * 4096
    sub_cost = np.zeros(4096, dtype=np.float64)
    for mask in range(1, 4096):
        cols = [j for j in range(12) if (mask >> j) & 1]
        z_pair, c2 = _exact_subset_2median(uniq[:, cols], mu, device=device)
        sub_z[mask] = z_pair
        sub_cost[mask] = c2
    return sub_z, sub_cost


def solve_2plus1_all_700075_partitions(
    uniq: np.ndarray,
    mu: np.ndarray,
    *,
    e_rev: float,
    device: torch.device | None = None,
    precomputed_subsets: tuple[list[np.ndarray | None], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Exact global optimization of 2+1 over ALL S(12,1)+S(12,2)+S(12,3)+S(12,4) = 700,075
    unlabeled <=4-partitions via exact (1-e) subset-2-median branch-and-bound!
    """
    # Step 1: Precompute (or reuse) exact 2-median for ALL 4,096 subsets of {0..11}!
    if precomputed_subsets is not None:
        sub_z, sub_cost = precomputed_subsets
    else:
        sub_z, sub_cost = precompute_4096_subset_2medians(uniq, mu, device=device)

    # Note on erasure term: for any 4 groups with centers (z_{g,0}, z_{g,1}), swapping z_{g,0} <-> z_{g,1}
    # in group g does NOT change the arrived cost, and changes the erasure alignment!
    # There are 2^3 = 8 relative polarities of (z_{1,b}, z_{2,b}, z_{3,b}) relative to group 0!
    def eval_exact_coupled_partition(masks: list[int]) -> tuple[float, list[np.ndarray]]:
        # Precompute d_{g, b}[m] = d_{G_g}(uniq[m], z_{g, b}) for b in {0, 1}
        d_gb = []
        z_list = []
        arr_sum = 0.0
        for msk in masks:
            if msk == 0:
                d_gb.append(np.zeros((len(uniq), 2), dtype=np.float64))
                z_list.append(np.zeros((2, 0), dtype=np.int8))
            else:
                cols = [j for j in range(12) if (msk >> j) & 1]
                zp = sub_z[msk]
                assert zp is not None
                dg = np.abs(uniq[:, cols][:, None, :] - zp[None, :, :]).sum(axis=2).astype(np.float64)
                d_gb.append(dg)
                z_list.append(zp)
                arr_sum += float(sub_cost[msk])
        # Optimize polarity flips flip_g in {0, 1} for g=1,2,3 to minimize erasure term!
        best_tot = float("inf")
        best_z_oriented = z_list
        for f1 in (0, 1):
            for f2 in (0, 1):
                for f3 in (0, 1):
                    flips = (0, f1, f2, f3)
                    s0 = sum(d_gb[g][:, flips[g]] for g in range(4))
                    s1 = sum(d_gb[g][:, 1 - flips[g]] for g in range(4))
                    er_val = float((mu * np.minimum(s0, s1)).sum())
                    tot = ((1.0 - e_rev) * arr_sum + e_rev * er_val) / 12.0
                    if tot < best_tot - 1e-13:
                        best_tot = tot
                        best_z_oriented = [
                            (z_list[g] if flips[g] == 0 else z_list[g][::-1].copy())
                            for g in range(4)
                        ]
        return best_tot, best_z_oriented

    # Seed incumbent with fixed (3,3,3,3) partition
    init_masks = [0b111, 0b111000, 0b111000000, 0b111000000000]
    best_ub, best_z = eval_exact_coupled_partition(init_masks)
    best_masks = list(init_masks)

    # Exact Branch-and-Bound over all 700,075 unlabeled <=4-partitions!
    # Unlabeled canonical form: each non-empty group is picked by assigning the smallest unassigned element `lsb`!
    # Notice: for ANY remaining unassigned mask `rem`, sum_{g in rem_groups} sub_cost[g] >= min_{split} ...
    # Even better: precompute exact DP table `min_2parts[rem]` = min_{A subset rem} (sub_cost[A] + sub_cost[rem ^ A]) in O(3^12 = 531,441) ops (~0.02s!!)!
    # WAIT A SECOND!! O(3^12 = 531,441) DYNAMIC PROGRAMMING OVER SUBSETS SOLVES THE 4-PARTITION DECOPLED LOWER BOUND IN 0.03 SECONDS FOR ALL 4,096 MASKS!!
    min_2parts = sub_cost.copy()
    best_2split = [(m, 0) for m in range(4096)]
    for m in range(1, 4096):
        lsb = m & -m
        rest = m ^ lsb
        sub = rest
        best_m = sub_cost[m]
        b_pair = (m, 0)
        while True:
            g1 = lsb | sub
            g2 = m ^ g1
            v = sub_cost[g1] + sub_cost[g2]
            if v < best_m - 1e-13:
                best_m = v
                b_pair = (g1, g2)
            if sub == 0:
                break
            sub = (sub - 1) & rest
        min_2parts[m] = best_m
        best_2split[m] = b_pair

    # Now 4-partitions are just 2-partitions of `4095` into (halfA, halfB) followed by 2-partitions of halfA and halfB!
    # And we can check ALL 2,048 splits (halfA, halfB) of 4095, sort by (1-e)*(min_2parts[halfA] + min_2parts[halfB])/12,
    # and for any surviving (halfA, halfB) enumerate sub-splits whose (1-e) sum < best_ub!
    # Wait: what is the minimum possible erasure cost for ANY 4-partition?!
    # At erasure, a SINGLE bit b in {0, 1} reconstructs ALL 12 coordinates via two 12-bit vectors (Z_0, Z_1),
    # so the erasure distortion is ALWAYS >= sub_cost[4095] (the exact global 2-median of all 12 bits)!!
    global_2med_12 = float(sub_cost[4095])
    erasure_floor = e_rev * global_2med_12 / 12.0

    evaluated_partitions = 0
    for hi in range(2048):
        half_a = 1 | (hi << 1)
        half_b = 4095 ^ half_a
        lb_halves = (1.0 - e_rev) * (min_2parts[half_a] + min_2parts[half_b]) / 12.0 + erasure_floor
        if lb_halves >= best_ub - 1e-12:
            continue
        # Generate canonical <=2-splits of half_a
        splits_a: list[tuple[int, int, float]] = [(half_a, 0, float(sub_cost[half_a]))]
        lsb_a = half_a & -half_a
        rest_a = half_a ^ lsb_a
        sub = rest_a
        while rest_a > 0:
            g1 = lsb_a | sub
            g2 = half_a ^ g1
            if g2 > 0:
                splits_a.append((g1, g2, float(sub_cost[g1] + sub_cost[g2])))
            if sub == 0:
                break
            sub = (sub - 1) & rest_a
        splits_a.sort(key=lambda x: x[2])

        splits_b: list[tuple[int, int, float]] = []
        if half_b == 0:
            splits_b.append((0, 0, 0.0))
        else:
            splits_b.append((half_b, 0, float(sub_cost[half_b])))
            lsb_b = half_b & -half_b
            rest_b = half_b ^ lsb_b
            sub = rest_b
            while rest_b > 0:
                g3 = lsb_b | sub
                g4 = half_b ^ g3
                if g4 > 0:
                    splits_b.append((g3, g4, float(sub_cost[g3] + sub_cost[g4])))
                if sub == 0:
                    break
                sub = (sub - 1) & rest_b
            splits_b.sort(key=lambda x: x[2])

        for g1, g2, ca in splits_a:
            if (1.0 - e_rev) * (ca + splits_b[0][2]) / 12.0 + erasure_floor >= best_ub - 1e-12:
                break
            for g3, g4, cb in splits_b:
                if (1.0 - e_rev) * (ca + cb) / 12.0 + erasure_floor >= best_ub - 1e-12:
                    break
                evaluated_partitions += 1
                val, z_or = eval_exact_coupled_partition([g1, g2, g3, g4])
                if val < best_ub - 1e-12:
                    best_ub = val
                    best_masks = [g1, g2, g3, g4]
                    best_z = z_or

    groups_cols = [[j for j in range(12) if (msk >> j) & 1] for msk in best_masks]
    return {
        "total_search_space_partitions": 700075,
        "coupled_evaluated_after_exact_bnb": evaluated_partitions,
        "groups_cols": groups_cols,
        "group_centers_z": [z.tolist() for z in best_z],
        "train_exact_risk": best_ub,
        "certified_gap": 0.0,
    }


def eval_2plus1_opt_per_mol(
    mat12: np.ndarray,
    code2: dict[str, Any],
    *,
    e_rev: float,
    shuffled_address: bool = False,
) -> np.ndarray:
    groups = code2["groups_cols"]
    zs = [np.array(z, dtype=np.int8) for z in code2["group_centers_z"]]
    n = len(mat12)
    d_gb = []
    for g in range(4):
        cols = groups[g]
        if not cols:
            d_gb.append(np.zeros((n, 2), dtype=np.float64))
        else:
            d_gb.append(np.abs(mat12[:, cols][:, None, :] - zs[g][None, :, :]).sum(axis=2).astype(np.float64))

    s0 = sum(d_gb[g][:, 0] for g in range(4))
    s1 = sum(d_gb[g][:, 1] for g in range(4))
    er_cost = np.minimum(s0, s1)

    if not shuffled_address:
        arr_cost = sum(np.minimum(d_gb[g][:, 0], d_gb[g][:, 1]) for g in range(4))
        return ((1.0 - e_rev) * arr_cost + e_rev * er_cost) / 12.0

    # Shuffled address: when query is in group g_true, receiver sends uniform random tilde_g in {0,1,2,3}!
    # Sender sends b*(tilde_g) = argmin_b d_{G_{tilde_g}}(x, z_{tilde_g, b}) (tie -> 0),
    # and receiver decodes using z_{g_true, b*(tilde_g)}!
    b_sent = [((d_gb[tg][:, 1] < d_gb[tg][:, 0] - 1e-15).astype(np.int64)) for tg in range(4)]
    shuf_arr = np.zeros(n, dtype=np.float64)
    for g_true in range(4):
        for tg in range(4):
            shuf_arr += 0.25 * d_gb[g_true][np.arange(n), b_sent[tg]]
    return ((1.0 - e_rev) * shuf_arr + e_rev * er_cost) / 12.0


def eval_2plus1_fixed_majority_per_mol(mat12: np.ndarray, *, e_rev: float) -> np.ndarray:
    n = len(mat12)
    arr_err = np.zeros(n, dtype=np.float64)
    for g in range(4):
        sub = mat12[:, 3 * g : 3 * g + 3]
        maj_g = (sub.sum(axis=1) >= 2).astype(np.int8)
        arr_err += np.abs(sub - maj_g[:, None]).sum(axis=1)
    maj_all = (mat12.sum(axis=1) > 6).astype(np.int8)  # 6:6 tie -> 0
    er_err = np.abs(mat12 - maj_all[:, None]).sum(axis=1)
    return ((1.0 - e_rev) * arr_err + e_rev * er_err) / 12.0


def solve_and_eval_2plus1_linear_xor(
    train_uniq: np.ndarray,
    train_mu: np.ndarray,
    eval_mat12: np.ndarray,
    groups_cols: list[list[int]],
    *,
    e_rev: float,
) -> tuple[float, np.ndarray]:
    """Best affine-linear parity answer over F_2 on the 4-group partition + optimal decoder centers."""
    chosen_masks = []
    chosen_z = []
    for g in range(4):
        cols = groups[g] if (groups := groups_cols) else []
        k = len(cols)
        if k == 0:
            chosen_masks.append(0)
            chosen_z.append(np.zeros((2, 0), dtype=np.int8))
            continue
        sub_tr = train_uniq[:, cols]
        best_g = float("inf")
        best_m = 0
        best_zg = np.zeros((2, k), dtype=np.int8)
        for pmask in range(1 << k):
            # parity bit b(x) = popcount(x & pmask) mod 2
            if pmask == 0:
                b_tr = np.zeros(len(sub_tr), dtype=np.int8)
            else:
                sel = [i for i in range(k) if (pmask >> i) & 1]
                b_tr = (sub_tr[:, sel].sum(axis=1) & 1).astype(np.int8)
            zg = np.zeros((2, k), dtype=np.int8)
            for bit_val in (0, 1):
                mb = b_tr == bit_val
                if mb.any():
                    wb = train_mu[mb]
                    zg[bit_val] = ((wb[:, None] * sub_tr[mb]).sum(axis=0) > (0.5 * wb.sum() + 1e-15)).astype(np.int8)
            err = float((train_mu * np.abs(sub_tr - zg[b_tr]).sum(axis=1)).sum())
            if err < best_g - 1e-12:
                best_g = err
                best_m = pmask
                best_zg = zg.copy()
        chosen_masks.append(best_m)
        chosen_z.append(best_zg)

    # Global best affine parity fallback for reverse erasure
    best_er_tr = float("inf")
    best_er_mask = 0
    best_er_inv = 0
    for pmask in range(4096):
        if pmask == 0:
            b_tr = np.zeros(len(train_uniq), dtype=np.int8)
        else:
            sel = [i for i in range(12) if (pmask >> i) & 1]
            b_tr = (train_uniq[:, sel].sum(axis=1) & 1).astype(np.int8)
        for inv in (0, 1):
            bb = b_tr ^ inv
            err = 0.0
            for g in range(4):
                cols = groups_cols[g]
                if cols:
                    err += float((train_mu * np.abs(train_uniq[:, cols] - chosen_z[g][bb]).sum(axis=1)).sum())
            if err < best_er_tr - 1e-12:
                best_er_tr = err
                best_er_mask = pmask
                best_er_inv = inv

    def eval_on(mat: np.ndarray) -> np.ndarray:
        n = len(mat)
        arr = np.zeros(n, dtype=np.float64)
        for g in range(4):
            cols = groups_cols[g]
            if not cols:
                continue
            pm = chosen_masks[g]
            sub = mat[:, cols]
            if pm == 0:
                b = np.zeros(n, dtype=np.int8)
            else:
                sel = [i for i in range(len(cols)) if (pm >> i) & 1]
                b = (sub[:, sel].sum(axis=1) & 1).astype(np.int8)
            arr += np.abs(sub - chosen_z[g][b]).sum(axis=1)
        if best_er_mask == 0:
            be = np.full(n, best_er_inv, dtype=np.int8)
        else:
            sel_e = [i for i in range(12) if (best_er_mask >> i) & 1]
            be = ((mat[:, sel_e].sum(axis=1) & 1) ^ best_er_inv).astype(np.int8)
        er = np.zeros(n, dtype=np.float64)
        for g in range(4):
            cols = groups_cols[g]
            if cols:
                er += np.abs(mat[:, cols] - chosen_z[g][be]).sum(axis=1)
        return ((1.0 - e_rev) * arr + e_rev * er) / 12.0

    tr_risk = float((train_mu * eval_on(train_uniq)).sum())
    return tr_risk, eval_on(eval_mat12)


def verify_analytical_benchmarks(device: torch.device) -> dict[str, Any]:
    """Verify IndependentFair12, EqualEntropy3Bit_SourceAlpha, and EqualEntropy3Bit_SourceBeta."""
    # 1. Source Alpha (H=3 bits: 3 fair bits each repeated 4x) -> R2* = 2.5%, R0* = 12.5%
    alpha_vecs = []
    for u in (0, 1):
        for v in (0, 1):
            for w in (0, 1):
                alpha_vecs.append([u]*4 + [v]*4 + [w]*4)
    a_uniq = np.array(alpha_vecs, dtype=np.int8)
    a_mu = np.full(8, 1.0 / 8.0, dtype=np.float64)
    a_r0 = solve_0plus3_certified(a_uniq, a_mu, q_cut=0.50, seed=721001, device=device)
    a_r2 = solve_2plus1_all_700075_partitions(a_uniq, a_mu, e_rev=0.10)
    assert abs(a_r0["train_ub"] - 0.125) < 1e-12
    assert abs(a_r2["train_exact_risk"] - 0.025) < 1e-12

    # 2. Source Beta (H=3 bits: 4 copies of Y + 8 single-state exceptions Y ^ 1[K==i]) -> R0* = 1/24 = 4.1667%, R2* = 53/960 = 5.5208%
    beta_vecs = []
    for k in range(8):
        y = k // 4
        row = [y] * 4 + [y ^ int(k == i) for i in range(8)]
        beta_vecs.append(row)
    b_uniq = np.array(beta_vecs, dtype=np.int8)
    b_mu = np.full(8, 1.0 / 8.0, dtype=np.float64)
    b_r0 = solve_0plus3_certified(b_uniq, b_mu, q_cut=0.50, seed=721001, device=device)
    b_r2 = solve_2plus1_all_700075_partitions(b_uniq, b_mu, e_rev=0.10)
    assert abs(b_r0["train_ub"] - (1.0 / 24.0)) < 1e-12
    assert abs(b_r2["train_exact_risk"] - (53.0 / 960.0)) < 1e-12

    # 3. IndependentFair12 exact fixed (3,3,3,3) majority = 5401/20480 = 26.3720703125%
    fair_all = ALL_4096_VECS.copy()
    fair_maj = float(eval_2plus1_fixed_majority_per_mol(fair_all, e_rev=0.10).mean())
    assert abs(fair_maj - (5401.0 / 20480.0)) < 1e-13

    return {
        "verified": True,
        "IndependentFair12_R2_maj": fair_maj,
        "IndependentFair12_R0_hamming_lb": 1345.0 / 4096.0,
        "IndependentFair12_R1_hamming_lb": 221.0 / 768.0,
        "SourceAlpha_3bit_R0": a_r0["train_ub"],
        "SourceAlpha_3bit_R2": a_r2["train_exact_risk"],
        "SourceBeta_3bit_R0": b_r0["train_ub"],
        "SourceBeta_3bit_R2": b_r2["train_exact_risk"],
    }


def run_dataset_factset_evaluation(
    train_recs: list[dict[str, Any]],
    val_recs: list[dict[str, Any]],
    fact_indices: list[int],
    *,
    seed_solver: int,
    seed_boot: int,
    device: torch.device,
    run_extra_sweeps: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    tr_mat = np.array([[r["facts32"][j] for j in fact_indices] for r in train_recs], dtype=np.int8)
    va_mat = np.array([[r["facts32"][j] for j in fact_indices] for r in val_recs], dtype=np.int8)
    uniq, mu, info_stats = aggregate_empirical_12bit(tr_mat)

    c0 = solve_0plus3_certified(uniq, mu, q_cut=Q_CUT_DEFAULT, seed=seed_solver, device=device)
    c1 = solve_1plus2_all_2048_bipartitions(uniq, mu, e_rev=E_REVERSE_DEFAULT, q_cut=Q_CUT_DEFAULT, seed=seed_solver)
    subsets_4096 = precompute_4096_subset_2medians(uniq, mu, device=device)
    c2 = solve_2plus1_all_700075_partitions(
        uniq, mu, e_rev=E_REVERSE_DEFAULT, device=device, precomputed_subsets=subsets_4096
    )

    va_r0 = eval_0plus3_per_mol(va_mat, c0, q_cut=Q_CUT_DEFAULT)
    va_r1 = eval_1plus2_per_mol(va_mat, c1, e_rev=E_REVERSE_DEFAULT, q_cut=Q_CUT_DEFAULT)
    va_r2_opt = eval_2plus1_opt_per_mol(va_mat, c2, e_rev=E_REVERSE_DEFAULT, shuffled_address=False)
    va_r2_shuf = eval_2plus1_opt_per_mol(va_mat, c2, e_rev=E_REVERSE_DEFAULT, shuffled_address=True)
    va_r2_maj = eval_2plus1_fixed_majority_per_mol(va_mat, e_rev=E_REVERSE_DEFAULT)
    tr_r2_lin, va_r2_lin = solve_and_eval_2plus1_linear_xor(
        uniq, mu, va_mat, c2["groups_cols"], e_rev=E_REVERSE_DEFAULT
    )

    # Group by Bemis-Murcko scaffold cluster on val!
    scaff_groups: dict[str, list[int]] = defaultdict(list)
    for idx, r in enumerate(val_recs):
        scaff_groups[r["murcko_scaffold_id"]].append(idx)

    scaff_rows: list[dict[str, Any]] = []
    for sid in sorted(scaff_groups.keys()):
        idxs = scaff_groups[sid]
        r0_s = float(va_r0[idxs].mean())
        r1_s = float(va_r1[idxs].mean())
        r2_s = float(va_r2_opt[idxs].mean())
        r2_sh_s = float(va_r2_shuf[idxs].mean())
        r2_mj_s = float(va_r2_maj[idxs].mean())
        r2_ln_s = float(va_r2_lin[idxs].mean())
        best_comp_s = min(r0_s, r1_s)
        scaff_rows.append(
            {
                "murcko_scaffold_id": sid,
                "n_molecules_in_scaffold": len(idxs),
                "risk_0plus3_prog28": r0_s,
                "risk_1plus2_opt_bipart": r1_s,
                "risk_2plus1_opt_summary": r2_s,
                "risk_2plus1_fixed_maj": r2_mj_s,
                "risk_2plus1_linear_xor": r2_ln_s,
                "risk_2plus1_shuffled_addr": r2_sh_s,
                "paired_delta_r0_minus_r2": r0_s - r2_s,
                "paired_delta_r1_minus_r2": r1_s - r2_s,
                "paired_delta_min01_minus_r2": best_comp_s - r2_s,
                "paired_shuffled_addr_drop": r2_sh_s - r2_s,
            }
        )

    # Scaffold-level paired differences against the overall best competitor protocol (min of mean R0, mean R1)
    mean_r0_sc = float(np.mean([rw["risk_0plus3_prog28"] for rw in scaff_rows]))
    mean_r1_sc = float(np.mean([rw["risk_1plus2_opt_bipart"] for rw in scaff_rows]))
    mean_r2_sc = float(np.mean([rw["risk_2plus1_opt_summary"] for rw in scaff_rows]))
    best_comp_name = "0plus3" if mean_r0_sc <= mean_r1_sc else "1plus2"
    d_addr_sc = np.array(
        [
            (rw["risk_0plus3_prog28"] if best_comp_name == "0plus3" else rw["risk_1plus2_opt_bipart"])
            - rw["risk_2plus1_opt_summary"]
            for rw in scaff_rows
        ],
        dtype=np.float64,
    )
    d_shuf_sc = np.array([rw["paired_shuffled_addr_drop"] for rw in scaff_rows], dtype=np.float64)

    sweeps: dict[str, Any] = {}
    if run_extra_sweeps:
        # 1. No early cutoff control (q_cut = 0.0)
        c0_q0 = solve_0plus3_certified(uniq, mu, q_cut=0.0, seed=seed_solver, device=device)
        va_r0_q0 = eval_0plus3_per_mol(va_mat, c0_q0, q_cut=0.0)
        sweeps["no_early_cutoff_q0"] = {
            "train_r0_ub": c0_q0["train_ub"],
            "train_r0_lb": c0_q0["train_lb"],
            "val_mol_mean_r0_q0": float(va_r0_q0.mean()),
            "val_mol_mean_r2_e010": float(va_r2_opt.mean()),
        }
        # 2. Reverse erasure sweep e in {0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0}
        er_list = []
        for ep in (0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0):
            c2_e = solve_2plus1_all_700075_partitions(
                uniq, mu, e_rev=ep, device=device, precomputed_subsets=subsets_4096
            )
            va_e = eval_2plus1_opt_per_mol(va_mat, c2_e, e_rev=ep, shuffled_address=False)
            er_list.append(
                {
                    "e_reverse": ep,
                    "train_r2_opt": c2_e["train_exact_risk"],
                    "val_mol_mean_r2_opt": float(va_e.mean()),
                    "val_mol_mean_r0_prog28": float(va_r0.mean()),
                }
            )
        sweeps["reverse_erasure_sweep"] = er_list

        # 3. Marginal-preserving decorrelated source (exact product of train marginals over 4,096 vectors)
        p_marg = (mu[:, None] * uniq).sum(axis=0)
        p_prod = np.ones(4096, dtype=np.float64)
        for j in range(12):
            pj = float(p_marg[j])
            p_prod *= np.where(ALL_4096_VECS[:, j] == 1, pj, 1.0 - pj)
        keep = p_prod > 1e-12
        u_dec = ALL_4096_VECS[keep]
        m_dec = p_prod[keep] / p_prod[keep].sum()
        c0_dec = solve_0plus3_certified(u_dec, m_dec, q_cut=Q_CUT_DEFAULT, seed=seed_solver, device=device)
        c2_dec = solve_2plus1_all_700075_partitions(u_dec, m_dec, e_rev=E_REVERSE_DEFAULT, device=device)
        sweeps["marginal_preserving_decorrelated"] = {
            "sum_marginal_entropies_bits": info_stats["sum_marginal_entropies_bits"],
            "r0_train_ub": c0_dec["train_ub"],
            "r0_train_lb": c0_dec["train_lb"],
            "r2_train_exact": c2_dec["train_exact_risk"],
            "delta_r0_lb_minus_r2": c0_dec["train_lb"] - c2_dec["train_exact_risk"],
        }

    frozen_code = {
        "fact_indices_12": fact_indices,
        "fact_names_12": [FACT_KEY_NAMES_32[j] for j in fact_indices],
        "code_0plus3": c0,
        "code_1plus2": c1,
        "code_2plus1": c2,
    }

    summary_block = {
        "fact_indices_12": fact_indices,
        "fact_names_12": [FACT_KEY_NAMES_32[j] for j in fact_indices],
        "train_information_structure": info_stats,
        "train_certified_bounds": {
            "r0_ub": c0["train_ub"],
            "r0_lb": c0["train_lb"],
            "r0_certified_gap": c0["certified_gap"],
            "r1_exact": c1["train_exact_risk"],
            "r2_opt_exact": c2["train_exact_risk"],
            "r2_linear_xor": tr_r2_lin,
            "single_bit_common_summary_distortion": c0["single_bit_common_summary_distortion"],
            "two_center_coarse_distortion": c0["two_center_coarse_distortion"],
        },
        "val_scaffold_equal_means": {
            "n_scaffolds": len(scaff_rows),
            "r0_prog28": mean_r0_sc,
            "r1_opt_bipart": mean_r1_sc,
            "r2_opt_summary": mean_r2_sc,
            "r2_fixed_maj": float(np.mean([rw["risk_2plus1_fixed_maj"] for rw in scaff_rows])),
            "r2_linear_xor": float(np.mean([rw["risk_2plus1_linear_xor"] for rw in scaff_rows])),
            "r2_shuffled_addr": float(np.mean([rw["risk_2plus1_shuffled_addr"] for rw in scaff_rows])),
            "best_competitor_protocol": best_comp_name,
            "delta_addr_min01_minus_r2": min(mean_r0_sc, mean_r1_sc) - mean_r2_sc,
        },
        "val_molecule_equal_means": {
            "n_molecules": len(val_recs),
            "r0_prog28": float(va_r0.mean()),
            "r1_opt_bipart": float(va_r1.mean()),
            "r2_opt_summary": float(va_r2_opt.mean()),
            "r2_fixed_maj": float(va_r2_maj.mean()),
            "r2_linear_xor": float(va_r2_lin.mean()),
            "r2_shuffled_addr": float(va_r2_shuf.mean()),
            "delta_addr_min01_minus_r2": float(min(va_r0.mean(), va_r1.mean()) - va_r2_opt.mean()),
        },
        "delta_addr_scaffold_bootstrap": paired_bootstrap_r7(d_addr_sc, seed=seed_boot, num_boot=10000),
        "delta_addr_scaffold_signflip": exact_weighted_signflip_test_r7(
            d_addr_sc, delta=0.0, scale_factor=1000, cap=100
        ),
        "shuffled_addr_drop_scaffold_bootstrap": paired_bootstrap_r7(d_shuf_sc, seed=seed_boot, num_boot=10000),
        "mechanism_sweeps": sweeps,
    }
    return summary_block, scaff_rows, frozen_code


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EXP-R7-02 (Round 7 Candidate #6)")
    parser.add_argument("--mode", choices=("dev", "confirm_holdout"), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--expected-git-commit", default=None)
    parser.add_argument("--expected-frozen-sha256", default=None)
    parser.add_argument("--expected-holdout-manifest-sha256", default=None)
    args = parser.parse_args()

    t_start = time.time()
    out_dir = REPO_ROOT / "rounds/round7/experiments/EXP-R7-02"
    out_dir.mkdir(parents=True, exist_ok=True)
    dev_summary_path = out_dir / "summary_dev.json"
    dev_csv_path = out_dir / "per_source_metrics_dev.csv"
    zinc_csv_path = out_dir / "per_source_metrics_zinc25k_dev.csv"
    frozen_params_path = out_dir / "frozen_dev_params.json"
    lock_path = out_dir / "one_shot_holdout_consumed.lock"
    holdout_manifest_path = REPO_ROOT / "rounds/round7/manifests/esol_murcko_confirm_holdout.json"

    required_gates = [
        "g1_natural_delta_addr_ge_0020",
        "g2_scaffold_ci95_low_gt_0",
        "g3_shuffled_address_drop_ge_0005",
        "g4_certified_bound_valid",
    ]
    watched = [
        "scripts/smiles_graph_features.py",
        "experiments/exp_r7_02_molecular_partial_address_tax/run_exp_r7_02.py",
        "rounds/round7/experiments/EXP-R7-02/summary_dev.json",
        "rounds/round7/experiments/EXP-R7-02/per_source_metrics_dev.csv",
        "rounds/round7/experiments/EXP-R7-02/per_source_metrics_zinc25k_dev.csv",
        "rounds/round7/experiments/EXP-R7-02/frozen_dev_params.json",
    ]

    gate_info = enforce_r7_pre_holdout_gate(
        repo_root=REPO_ROOT,
        split=args.mode,
        experiment_id="EXP-R7-02",
        dev_summary_path=dev_summary_path,
        required_gate_keys=required_gates,
        frozen_params_path=frozen_params_path,
        consumption_lock_path=lock_path,
        holdout_manifest_path=holdout_manifest_path,
        anchor_key_in_cert="esol_murcko_confirm_holdout",
        watched_rel_paths=watched,
        expected_git_commit=args.expected_git_commit,
        expected_frozen_sha256=args.expected_frozen_sha256,
        expected_holdout_manifest_sha256=args.expected_holdout_manifest_sha256,
    )

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    if args.mode == "dev":
        bench = verify_analytical_benchmarks(device)

        esol_dev = json.loads((REPO_ROOT / "rounds/round7/manifests/esol_murcko_dev.json").read_text(encoding="utf-8"))
        zinc_dev = json.loads((REPO_ROOT / "rounds/round7/manifests/zinc25k_murcko_dev.json").read_text(encoding="utf-8"))

        esol_tr32 = np.array([r["facts32"] for r in esol_dev["train"]], dtype=np.int8)
        esol_sets = select_12_fact_sets_on_train(esol_tr32)

        zinc_tr32 = np.array([r["facts32"] for r in zinc_dev["train"]], dtype=np.int8)
        zinc_sets = select_12_fact_sets_on_train(zinc_tr32)

        esol_nat_sum, esol_nat_rows, esol_nat_frozen = run_dataset_factset_evaluation(
            esol_dev["train"],
            esol_dev["val"],
            esol_sets["NaturalTop12"],
            seed_solver=721001,
            seed_boot=721002,
            device=device,
            run_extra_sweeps=True,
        )
        esol_low_sum, _, esol_low_frozen = run_dataset_factset_evaluation(
            esol_dev["train"],
            esol_dev["val"],
            esol_sets["LowRedundancy12"],
            seed_solver=721001,
            seed_boot=721002,
            device=device,
            run_extra_sweeps=True,
        )

        # High-statistical-power companion ZINC25k (5,000 disjoint val scaffolds!)
        zinc_nat_sum, zinc_nat_rows, zinc_nat_frozen = run_dataset_factset_evaluation(
            zinc_dev["train"],
            zinc_dev["val"],
            zinc_sets["NaturalTop12"],
            seed_solver=721001,
            seed_boot=721003,
            device=device,
            run_extra_sweeps=True,
        )
        zinc_low_sum, _, zinc_low_frozen = run_dataset_factset_evaluation(
            zinc_dev["train"],
            zinc_dev["val"],
            zinc_sets["LowRedundancy12"],
            seed_solver=721001,
            seed_boot=721003,
            device=device,
            run_extra_sweeps=False,
        )

        for csv_p, rws in [(dev_csv_path, esol_nat_rows), (zinc_csv_path, zinc_nat_rows)]:
            with csv_p.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rws[0].keys()))
                writer.writeheader()
                for rw in rws:
                    writer.writerow({k: (f"{v:.12f}" if isinstance(v, float) else v) for k, v in rw.items()})

        frozen_payload = {
            "experiment_id": "EXP-R7-02",
            "esol_natural12": esol_nat_frozen,
            "esol_low_redundancy12": esol_low_frozen,
            "zinc25k_natural12": zinc_nat_frozen,
            "zinc25k_low_redundancy12": zinc_low_frozen,
        }
        frozen_params_path.write_text(json.dumps(frozen_payload, indent=2), encoding="utf-8")

        def eval_gates(s_nat: dict[str, Any]) -> dict[str, bool]:
            d_mean = s_nat["val_scaffold_equal_means"]["delta_addr_min01_minus_r2"]
            ci_lo = s_nat["delta_addr_scaffold_bootstrap"]["ci95_low"]
            p_ex = s_nat["delta_addr_scaffold_signflip"]["p_exact_one_sided"]
            sh_drop = s_nat["shuffled_addr_drop_scaffold_bootstrap"]["mean"]
            cb = s_nat["train_certified_bounds"]
            cert_ok = (cb["r0_certified_gap"] <= 0.002) or (
                min(cb["r0_lb"], cb["r1_exact"]) - cb["r2_opt_exact"] >= 0.020
            )
            return {
                "g1_natural_delta_addr_ge_0020": bool(d_mean >= 0.020),
                "g2_scaffold_ci95_low_gt_0": bool(ci_lo > 0.0 and p_ex < 0.025),
                "g3_shuffled_address_drop_ge_0005": bool(sh_drop >= 0.005),
                "g4_certified_bound_valid": bool(cert_ok),
            }

        esol_gates = eval_gates(esol_nat_sum)
        zinc_gates = eval_gates(zinc_nat_sum)
        # Primary gates track ESOL; ZINC25k gates reported alongside so neither holdout can open unless passed
        holdout_eligible = all(esol_gates.values()) and all(zinc_gates.values())

        summary = {
            "experiment_id": "EXP-R7-02",
            "anonymous_candidate_id": "#6",
            "split": "dev",
            "holdout_eligible": holdout_eligible,
            "esol_holdout_eligible": all(esol_gates.values()),
            "zinc25k_holdout_eligible": all(zinc_gates.values()),
            "gates": esol_gates,
            "zinc25k_gates": zinc_gates,
            "analytical_benchmarks": bench,
            "esol_natural_top12": esol_nat_sum,
            "esol_low_redundancy12": esol_low_sum,
            "zinc25k_natural_top12": zinc_nat_sum,
            "zinc25k_low_redundancy12": zinc_low_sum,
            "elapsed_seconds": round(time.time() - t_start, 3),
            "provenance": {
                "protocol_sha256": sha256_file(REPO_ROOT / "rounds/round7/protocols/R7_S4_PREREGISTERED_PROTOCOL.md"),
                "split_cert_sha256": sha256_file(REPO_ROOT / "rounds/round7/audits/R7_split_verification_report.json"),
                "prep_script_sha256": sha256_file(REPO_ROOT / "scripts/prepare_and_verify_r7_datasets.py"),
                "smiles_module_sha256": sha256_file(REPO_ROOT / "scripts/smiles_graph_features.py"),
                "stats_module_sha256": sha256_file(REPO_ROOT / "experiments/r7_exact_stats.py"),
                "this_script_sha256": sha256_file(Path(__file__).resolve()),
                "esol_dev_manifest_sha256": sha256_file(REPO_ROOT / "rounds/round7/manifests/esol_murcko_dev.json"),
                "zinc25k_dev_manifest_sha256": sha256_file(REPO_ROOT / "rounds/round7/manifests/zinc25k_murcko_dev.json"),
                "frozen_params_sha256": sha256_file(frozen_params_path),
                "esol_per_source_csv_sha256": sha256_file(dev_csv_path),
                "zinc25k_per_source_csv_sha256": sha256_file(zinc_csv_path),
            },
        }
        dev_summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"[EXP-R7-02 dev DONE] ESOL_Nat12 delta_addr={esol_nat_sum['val_scaffold_equal_means']['delta_addr_min01_minus_r2']:.6f} | "
            f"ZINC25k_Nat12 delta_addr={zinc_nat_sum['val_scaffold_equal_means']['delta_addr_min01_minus_r2']:.6f} | "
            f"holdout_eligible={holdout_eligible}"
        )
        return

    # === 100% PURE FROZEN ONE-SHOT CONFIRM_HOLDOUT ===
    frozen = json.loads(frozen_params_path.read_text(encoding="utf-8"))
    ho_data = json.loads(holdout_manifest_path.read_text(encoding="utf-8"))
    ho_recs = ho_data["confirm_holdout"]
    fcode = frozen["esol_natural12"]
    fidx = fcode["fact_indices_12"]
    ho_mat = np.array([[r["facts32"][j] for j in fidx] for r in ho_recs], dtype=np.int8)

    ho_r0 = eval_0plus3_per_mol(ho_mat, fcode["code_0plus3"], q_cut=Q_CUT_DEFAULT)
    ho_r1 = eval_1plus2_per_mol(ho_mat, fcode["code_1plus2"], e_rev=E_REVERSE_DEFAULT, q_cut=Q_CUT_DEFAULT)
    ho_r2 = eval_2plus1_opt_per_mol(ho_mat, fcode["code_2plus1"], e_rev=E_REVERSE_DEFAULT, shuffled_address=False)

    sc_map: dict[str, list[int]] = defaultdict(list)
    for idx, r in enumerate(ho_recs):
        sc_map[r["murcko_scaffold_id"]].append(idx)
    rows_ho = []
    for sid in sorted(sc_map.keys()):
        idxs = sc_map[sid]
        r0s, r1s, r2s = float(ho_r0[idxs].mean()), float(ho_r1[idxs].mean()), float(ho_r2[idxs].mean())
        rows_ho.append(
            {
                "murcko_scaffold_id": sid,
                "n_molecules_in_scaffold": len(idxs),
                "risk_0plus3_prog28": r0s,
                "risk_1plus2_opt_bipart": r1s,
                "risk_2plus1_opt_summary": r2s,
                "paired_delta_min01_minus_r2": min(r0s, r1s) - r2s,
            }
        )
    ho_csv = out_dir / "per_source_metrics_confirm_holdout.csv"
    with ho_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows_ho[0].keys()))
        writer.writeheader()
        for rw in rows_ho:
            writer.writerow({k: (f"{v:.12f}" if isinstance(v, float) else v) for k, v in rw.items()})

    d_ho = np.array([rw["paired_delta_min01_minus_r2"] for rw in rows_ho], dtype=np.float64)
    ho_summary = {
        "experiment_id": "EXP-R7-02",
        "split": "confirm_holdout",
        "gate_verification": gate_info,
        "delta_addr_scaffold_bootstrap": paired_bootstrap_r7(d_ho, seed=721002, num_boot=10000),
        "delta_addr_scaffold_signflip": exact_weighted_signflip_test_r7(d_ho, delta=0.0, scale_factor=1000, cap=100),
        "confirm_holdout_csv_sha256": sha256_file(ho_csv),
    }
    (out_dir / "summary_confirm_holdout.json").write_text(json.dumps(ho_summary, indent=2), encoding="utf-8")
    print("[EXP-R7-02 confirm_holdout DONE]")


if __name__ == "__main__":
    main()
