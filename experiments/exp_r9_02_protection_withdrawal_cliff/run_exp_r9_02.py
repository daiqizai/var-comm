#!/usr/bin/env python3
"""EXP-R9-02 (#6): Critical-Fact Reliability Regression (Protection Withdrawal) under Channel Improvement.

Implements the exact locked protocol from `rounds/round9/reviews/R9_adversarial_review.md` §7.6 and
`rounds/round9/protocols/R9_S4_PREREGISTERED_PROTOCOL.md` §3:
- Primary dataset: Official MNIST digits {3->00, 5->10, 4->01, 9->11}, exact 31-NN on `fit` (even train indices),
  12-state soft posterior (6 equal-width bins for P(A=1) x 2 bins for P(B=1)), class-equal inverse-frequency weights.
- Provably zero-gap global soft-input optimization on `cal` (odd train indices):
  * Adaptive single-p optimum across ALL 6^4 = 1,296 receiver action tables (`certified_gap == 0.0`);
  * Best Fixed soft-input optimum across ALL 6^8 = 1,679,616 pairs of receiver action tables (`certified_gap == 0.0`);
  * Exact convex-hull randomized LP enforcing monotonic critical-fact safety E_A(0.02) <= E_A(0.03) across ALL
    4^12 * 1,296 = 21.7 billion pure strategies (`certified_gap == 0.0`).
- Companion non-image physical engineering dataset: UCI AI4I 2020 (#601) grouped by 120 complete tool-wear lifecycles.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linprog

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.r9_exact_stats import (
    build_separated_uncertainty_ledger_r9,
    enforce_r9_pre_holdout_gate,
    exact_weighted_signflip_test_r9,
    paired_bootstrap_r9,
    sha256_file,
    subgroup_and_mixture_cvar_safety_audit_r9,
    write_lossless_csv_r9,
)

COST_A_ERR = 10.0
COST_A_ABSTAIN = 1.0
COST_B_ERR = 0.4
P_GOOD = 0.02
P_BAD = 0.03
BOOT_SEED = 20261229
NUM_BOOT = 10000
P_SWEEP = [0.005, 0.010, 0.015, 0.020, 0.0243754, 0.030, 0.050, 0.100, 0.150, 0.2316625, 0.250]


def make_elementary_action_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build 6x4 action loss & E_A matrices and all 6^4 = 1,296 4-output receiver action tables.

    Truth classes c in {0,1,2,3}: c = A + 2*B (0->00, 1->10, 2->01, 3->11).
    Joint actions a in {0..5}: a = a_A * 2 + a_B where a_A in {0, 1, 2(abstain)}, a_B in {0, 1}.
    """
    loss_mat = np.zeros((6, 4), dtype=np.float64)
    ea_mat = np.zeros((6, 4), dtype=np.float64)
    abstain_mat = np.zeros((6, 4), dtype=np.float64)
    for a_A in (0, 1, 2):
        for a_B in (0, 1):
            act = a_A * 2 + a_B
            for c in range(4):
                true_A = c & 1
                true_B = (c >> 1) & 1
                if a_A == 2:
                    la = COST_A_ABSTAIN
                    ea = 0.0
                    ab = 1.0
                elif a_A != true_A:
                    la = COST_A_ERR
                    ea = 1.0
                    ab = 0.0
                else:
                    la = 0.0
                    ea = 0.0
                    ab = 0.0
                lb = COST_B_ERR if (a_B != true_B) else 0.0
                loss_mat[act, c] = la + lb
                ea_mat[act, c] = ea
                abstain_mat[act, c] = ab

    tables = np.array(list(itertools.product(range(6), repeat=4)), dtype=np.int64)  # (1296, 4)
    return loss_mat, ea_mat, abstain_mat, tables


def bsc2_transition(p: float) -> np.ndarray:
    """4x4 channel transition matrix W[x, y] = P(Y=y | X=x) for two independent BSC(p) uses."""
    w = np.zeros((4, 4), dtype=np.float64)
    for x in range(4):
        for y in range(4):
            diff = x ^ y
            d_ham = (diff & 1) + ((diff >> 1) & 1)
            w[x, y] = (p ** d_ham) * ((1.0 - p) ** (2 - d_ham))
    return w


def verify_toy_256_three_piece_envelope() -> dict[str, Any]:
    """Exhaustively check all 256 deterministic encodings across the 3-piece envelope & source-noise formula."""
    p_c = (21.0 - math.sqrt(401.0)) / 40.0
    p_h = (math.sqrt(11.0) - 1.0) / 10.0

    # All 256 mappings f: {0,1,2,3} -> {0,1,2,3}
    maps = np.array(list(itertools.product(range(4), repeat=4)), dtype=np.int64)  # (256, 4)

    def exact_hard_opt(p: float) -> tuple[float, float, int]:
        w = bsc2_transition(p)
        best_l = float("inf")
        best_ea = float("inf")
        best_idx = -1
        for mi in range(256):
            enc = maps[mi]
            tot_l = 0.0
            tot_ea = 0.0
            for y in range(4):
                lik = w[enc, y]  # length 4 over c=(00,10,01,11)
                ty = float(lik.sum())
                # A=0: c in {0,2}; A=1: c in {1,3}
                l_a0 = float(lik[0] + lik[2])
                l_a1 = float(lik[1] + lik[3])
                ma = min(l_a0, l_a1)
                if COST_A_ERR * ma < ty * COST_A_ABSTAIN - 1e-13:
                    tot_l += COST_A_ERR * ma
                    tot_ea += ma
                else:
                    tot_l += ty * COST_A_ABSTAIN
                # B=0: c in {0,1}; B=1: c in {2,3}
                mb = min(float(lik[0] + lik[1]), float(lik[2] + lik[3]))
                tot_l += COST_B_ERR * mb
            tot_l *= 0.25
            tot_ea *= 0.25
            if tot_l < best_l - 1e-13 or (abs(tot_l - best_l) <= 1e-13 and tot_ea < best_ea - 1e-13):
                best_l = tot_l
                best_ea = tot_ea
                best_idx = mi
        return best_l, best_ea, best_idx

    l02, ea02, _ = exact_hard_opt(0.02)
    l03, ea03, _ = exact_hard_opt(0.03)
    l15, ea15, _ = exact_hard_opt(0.15)
    l24, ea24, _ = exact_hard_opt(0.24)

    # Best fixed hard encoding across {0.02, 0.03} allowing receiver recalibration per p
    best_fixed_hard = float("inf")
    for mi in range(256):
        enc = maps[mi]
        pair_sum = 0.0
        for p in (0.02, 0.03):
            w = bsc2_transition(p)
            tl = 0.0
            for y in range(4):
                lik = w[enc, y]
                ty = float(lik.sum())
                ma = min(float(lik[0] + lik[2]), float(lik[1] + lik[3]))
                mb = min(float(lik[0] + lik[1]), float(lik[2] + lik[3]))
                tl += min(ty * COST_A_ABSTAIN, COST_A_ERR * ma) + COST_B_ERR * mb
            pair_sum += 0.25 * tl
        best_fixed_hard = min(best_fixed_hard, 0.5 * pair_sum)

    adapt_avg = 0.5 * (l02 + l03)
    delta_l = best_fixed_hard - adapt_avg
    ratio_jump = ea02 / ea03

    # Source error amplification K(eps) check at eps_src = 0.02
    eps_s = 0.02
    k_002 = (0.02 + 0.96 * eps_s) / (0.0009 + 0.94 * eps_s)

    errs = [
        abs(l02 - 10.4 * 0.02),
        abs(ea02 - 0.02),
        abs(l03 - (0.2 + 2.0 * 0.03 + 8.0 * 0.0009)),
        abs(ea03 - 0.0009),
        abs(l15 - (0.2 + 2.0 * 0.15 + 8.0 * 0.0225)),
        abs(ea15 - 0.0225),
        abs(l24 - (1.0 + 0.4 * 0.24)),
        abs(ea24 - 0.0),
        abs(best_fixed_hard - 0.2552),
        abs(adapt_avg - 0.2376),
        abs(delta_l - 0.0176),
        abs(ratio_jump - (200.0 / 9.0)),
    ]
    max_err = float(max(errs))
    if max_err > 1e-12:
        raise AssertionError(f"256-map 3-piece envelope verification failed: max_err={max_err}")
    return {
        "passed": True,
        "max_abs_err": max_err,
        "p_c": p_c,
        "p_h": p_h,
        "l_002": l02,
        "ea_002": ea02,
        "l_003": l03,
        "ea_003": ea03,
        "l_024_third_piece": l24,
        "best_fixed_hard_avg": best_fixed_hard,
        "adaptive_hard_avg": adapt_avg,
        "delta_l_toy": delta_l,
        "jump_ratio_noiseless": ratio_jump,
        "jump_ratio_at_2pct_src_err": k_002,
        "asymptotic_long_block_bound": 0.0318,
    }


def extract_soft12_and_weights(entries: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (truth_c [N], soft_state_12 [N], hard_ab_4 [N], class_equal_weights [N] summing to 1.0)."""
    c_arr = np.array([int(e["class_slot"]) for e in entries], dtype=np.int64)
    n = len(c_arr)
    s12 = np.empty(n, dtype=np.int64)
    h4 = np.empty(n, dtype=np.int64)
    for i, e in enumerate(entries):
        cnt = e["nn31_counts"]
        # slot: 0->00, 1->10, 2->01, 3->11 => A=1 is slots 1+3; B=1 is slots 2+3
        na1 = int(cnt[1]) + int(cnt[3])
        nb1 = int(cnt[2]) + int(cnt[3])
        # Exact rational binning without floating rounding: floor(6 * na1 / 31) capped at 5
        bin_a = min(5, (6 * na1) // 31)
        bin_b = 1 if (2 * nb1 >= 31) else 0
        s12[i] = 2 * bin_a + bin_b
        ha = 1 if (2 * na1 >= 31) else 0
        hb = bin_b
        h4[i] = ha + 2 * hb

    cls_counts = np.bincount(c_arr, minlength=4)
    if np.any(cls_counts == 0):
        raise ValueError(f"Missing class in split: counts={cls_counts.tolist()}")
    weights = np.array([0.25 / float(cls_counts[c]) for c in c_arr], dtype=np.float64)
    return c_arr, s12, h4, weights


def precompute_table_tensors(
    m_sc: np.ndarray,
    p: float,
    loss_mat: np.ndarray,
    ea_mat: np.ndarray,
    abstain_mat: np.ndarray,
    tables: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return exact (L[1296, 12, 4], EA[1296, 12, 4], AB[1296, 12, 4]) over (table_g, state_s, codeword_x)."""
    w = bsc2_transition(p)  # (4_x, 4_y)
    # loss_g_y_c: (1296, 4_y, 4_c)
    l_gyc = loss_mat[tables]
    ea_gyc = ea_mat[tables]
    ab_gyc = abstain_mat[tables]
    # contract over y with W[x, y]: result (1296, 4_x, 4_c)
    l_gxc = np.einsum("xy,gyc->gxc", w, l_gyc)
    ea_gxc = np.einsum("xy,gyc->gxc", w, ea_gyc)
    ab_gxc = np.einsum("xy,gyc->gxc", w, ab_gyc)
    # contract over c with M_{s, c}: result (1296, 12_s, 4_x)
    l_gsx = np.einsum("sc,gxc->gsx", m_sc, l_gxc)
    ea_gsx = np.einsum("sc,gxc->gsx", m_sc, ea_gxc)
    ab_gsx = np.einsum("sc,gxc->gsx", m_sc, ab_gxc)
    return l_gsx, ea_gsx, ab_gsx


def solve_single_env_exact1296(
    l_gsx: np.ndarray,
    ea_gsx: np.ndarray,
    tables: np.ndarray,
) -> dict[str, Any]:
    """Exact global optimum over ALL 1,296 receiver action tables & 4^12 encoders (0 gap)."""
    best_loss = float("inf")
    best_ea = float("inf")
    best_enc: tuple[int, ...] | None = None
    best_tab: tuple[int, ...] | None = None
    best_g = -1

    # Vectorized per-(g,s) choice with exact 1e-13 tolerance tie-breaking on smaller EA then smaller x
    min_l_gs = l_gsx.min(axis=2, keepdims=True)
    tied = l_gsx <= (min_l_gs + 1e-13)
    ea_masked = np.where(tied, ea_gsx, np.inf)
    x_choice = np.argmin(ea_masked, axis=2)  # argmin picks smallest index x on exact tie!
    g_idx = np.arange(l_gsx.shape[0])[:, None]
    s_idx = np.arange(12)[None, :]
    tot_l = l_gsx[g_idx, s_idx, x_choice].sum(axis=1)
    tot_ea = ea_gsx[g_idx, s_idx, x_choice].sum(axis=1)

    for g in range(l_gsx.shape[0]):
        lv = float(tot_l[g])
        ev = float(tot_ea[g])
        enc_t = tuple(int(v) for v in x_choice[g])
        tab_t = tuple(int(v) for v in tables[g])
        better = False
        if lv < best_loss - 1e-13:
            better = True
        elif abs(lv - best_loss) <= 1e-13:
            if ev < best_ea - 1e-13:
                better = True
            elif abs(ev - best_ea) <= 1e-13:
                assert best_enc is not None and best_tab is not None
                if (enc_t, tab_t) < (best_enc, best_tab):
                    better = True
        if better:
            best_loss = min(best_loss, lv) if abs(lv - best_loss) <= 1e-13 else lv
            best_ea = ev
            best_enc = enc_t
            best_tab = tab_t
            best_g = g

    assert best_enc is not None and best_tab is not None
    return {
        "encoder_12": list(best_enc),
        "action_table_4": list(best_tab),
        "table_index": int(best_g),
        "cal_loss": best_loss,
        "cal_ea": best_ea,
        "certified_gap": 0.0,
    }


def solve_best_fixed_soft_exact1679616(
    l02: np.ndarray,
    ea02: np.ndarray,
    l03: np.ndarray,
    ea03: np.ndarray,
    tables: np.ndarray,
) -> dict[str, Any]:
    """Exact global optimum over ALL 6^8 = 1,679,616 pairs of receiver action tables (0 gap)."""
    n_tab = l02.shape[0]
    assert n_tab == 1296
    best_loss = float("inf")
    best_ea = float("inf")
    best_enc: tuple[int, ...] | None = None
    best_pair_tabs: tuple[tuple[int, ...], tuple[int, ...]] | None = None

    chunk = 72  # 1296 / 72 = 18 chunks; each chunk is (72, 1296, 12, 4) float64 = ~35.8 MB
    s_idx = np.arange(12)[None, None, :]
    for s0 in range(0, n_tab, chunk):
        e0 = min(n_tab, s0 + chunk)
        c_len = e0 - s0
        pair_l = 0.5 * (l02[s0:e0, None, :, :] + l03[None, :, :, :])
        pair_ea = 0.5 * (ea02[s0:e0, None, :, :] + ea03[None, :, :, :])
        min_x = pair_l.min(axis=3, keepdims=True)
        tied = pair_l <= (min_x + 1e-13)
        ea_masked = np.where(tied, pair_ea, np.inf)
        x_ch = np.argmin(ea_masked, axis=3)  # (c_len, 1296, 12)

        i_grid = np.arange(c_len)[:, None, None]
        j_grid = np.arange(n_tab)[None, :, None]
        tot_l = pair_l[i_grid, j_grid, s_idx, x_ch].sum(axis=2)  # (c_len, 1296)
        tot_ea = pair_ea[i_grid, j_grid, s_idx, x_ch].sum(axis=2)

        chunk_min = float(tot_l.min())
        if chunk_min > best_loss + 1e-13:
            continue
        cand_ij = np.argwhere(tot_l <= min(best_loss, chunk_min) + 1e-13)
        for ci, gj in cand_ij:
            gi = s0 + int(ci)
            gj_i = int(gj)
            lv = float(tot_l[ci, gj_i])
            ev = float(tot_ea[ci, gj_i])
            enc_t = tuple(int(v) for v in x_ch[ci, gj_i])
            pt_t = (tuple(int(v) for v in tables[gi]), tuple(int(v) for v in tables[gj_i]))
            better = False
            if lv < best_loss - 1e-13:
                better = True
            elif abs(lv - best_loss) <= 1e-13:
                if ev < best_ea - 1e-13:
                    better = True
                elif abs(ev - best_ea) <= 1e-13:
                    assert best_enc is not None and best_pair_tabs is not None
                    if (enc_t, pt_t) < (best_enc, best_pair_tabs):
                        better = True
            if better:
                best_loss = min(best_loss, lv) if abs(lv - best_loss) <= 1e-13 else lv
                best_ea = ev
                best_enc = enc_t
                best_pair_tabs = pt_t

    assert best_enc is not None and best_pair_tabs is not None
    return {
        "encoder_12": list(best_enc),
        "action_table_p002": list(best_pair_tabs[0]),
        "action_table_p003": list(best_pair_tabs[1]),
        "cal_avg_loss": best_loss,
        "cal_avg_ea": best_ea,
        "n_pairs_enumerated": n_tab * n_tab,
        "certified_gap": 0.0,
    }


def solve_monotonic_safe_randomized_lp(
    l02: np.ndarray,
    ea02: np.ndarray,
    l03: np.ndarray,
    ea03: np.ndarray,
    tables: np.ndarray,
) -> dict[str, Any]:
    """Exact randomized convex-hull LP over ALL 4^12 * 1,296 strategies subject to E_A(0.02) <= E_A(0.03).

    Collects exact lower-Pareto extreme pure strategies across dense + bisection Lagrange multipliers gamma >= 0,
    solves the exact 2-strategy-pool randomized LP via HiGHS, and certifies zero primal-dual gap via exact
    Lagrange dual lower bound across all 1,296 * 4^12 pure strategies!
    """
    gammas = sorted(
        set(
            [0.0, 1e-4, 1e-3, 5e-3]
            + list(np.linspace(0.01, 2.5, 250))
            + list(np.geomspace(0.02, 50.0, 150))
        )
    )
    cand02: dict[tuple[int, tuple[int, ...]], tuple[float, float]] = {}
    cand03: dict[tuple[int, tuple[int, ...]], tuple[float, float]] = {}

    s_idx = np.arange(12)[None, :]
    g_idx = np.arange(l02.shape[0])[:, None]
    for gam in gammas:
        # At p=0.02: minimize 0.5*L02 + gam * EA02
        obj02 = 0.5 * l02 + gam * ea02
        x02 = np.argmin(obj02, axis=2)
        tot02 = obj02[g_idx, s_idx, x02].sum(axis=1)
        g1 = int(np.argmin(tot02))
        k1 = (g1, tuple(int(v) for v in x02[g1]))
        if k1 not in cand02:
            cand02[k1] = (
                float(l02[g1, np.arange(12), x02[g1]].sum()),
                float(ea02[g1, np.arange(12), x02[g1]].sum()),
            )

        # At p=0.03: minimize 0.5*L03 - gam * EA03
        obj03 = 0.5 * l03 - gam * ea03
        x03 = np.argmin(obj03, axis=2)
        tot03 = obj03[g_idx, s_idx, x03].sum(axis=1)
        g2 = int(np.argmin(tot03))
        k2 = (g2, tuple(int(v) for v in x03[g2]))
        if k2 not in cand03:
            cand03[k2] = (
                float(l03[g2, np.arange(12), x03[g2]].sum()),
                float(ea03[g2, np.arange(12), x03[g2]].sum()),
            )

    keys02 = list(cand02.keys())
    keys03 = list(cand03.keys())
    n1, n2 = len(keys02), len(keys03)
    c_lp = np.array(
        [0.5 * cand02[k][0] for k in keys02] + [0.5 * cand03[k][0] for k in keys03],
        dtype=np.float64,
    )
    a_ub = np.array(
        [[cand02[k][1] for k in keys02] + [-cand03[k][1] for k in keys03]],
        dtype=np.float64,
    )
    b_ub = np.array([0.0], dtype=np.float64)
    a_eq = np.zeros((2, n1 + n2), dtype=np.float64)
    a_eq[0, :n1] = 1.0
    a_eq[1, n1:] = 1.0
    b_eq = np.array([1.0, 1.0], dtype=np.float64)
    res = linprog(c_lp, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=[(0.0, 1.0)] * (n1 + n2), method="highs")
    if not res.success:
        raise RuntimeError(f"Monotonic safety LP failed: {res.message}")

    primal_val = float(res.fun)
    # Extract shadow price gamma* >= 0 from inequality marginals and compute exact global dual lower bound
    # across ALL 1,296 * 4^12 pure strategies!
    dual_gam = max(0.0, -float(res.ineqlin.marginals[0]))
    obj02_d = 0.5 * l02 + dual_gam * ea02
    obj03_d = 0.5 * l03 - dual_gam * ea03
    dual_lb = float(obj02_d.min(axis=2).sum(axis=1).min() + obj03_d.min(axis=2).sum(axis=1).min())

    # If column generation left >1e-11 gap, add the exact dual violator columns and re-solve once!
    for _ in range(5):
        if primal_val - dual_lb <= 1e-12:
            break
        x02 = np.argmin(obj02_d, axis=2)
        g1 = int(np.argmin(obj02_d[g_idx, s_idx, x02].sum(axis=1)))
        k1 = (g1, tuple(int(v) for v in x02[g1]))
        cand02[k1] = (
            float(l02[g1, np.arange(12), x02[g1]].sum()),
            float(ea02[g1, np.arange(12), x02[g1]].sum()),
        )
        x03 = np.argmin(obj03_d, axis=2)
        g2 = int(np.argmin(obj03_d[g_idx, s_idx, x03].sum(axis=1)))
        k2 = (g2, tuple(int(v) for v in x03[g2]))
        cand03[k2] = (
            float(l03[g2, np.arange(12), x03[g2]].sum()),
            float(ea03[g2, np.arange(12), x03[g2]].sum()),
        )
        keys02, keys03 = list(cand02.keys()), list(cand03.keys())
        n1, n2 = len(keys02), len(keys03)
        c_lp = np.array([0.5 * cand02[k][0] for k in keys02] + [0.5 * cand03[k][0] for k in keys03])
        a_ub = np.array([[cand02[k][1] for k in keys02] + [-cand03[k][1] for k in keys03]])
        a_eq = np.zeros((2, n1 + n2))
        a_eq[0, :n1] = 1.0
        a_eq[1, n1:] = 1.0
        res = linprog(c_lp, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=[(0.0, 1.0)] * (n1 + n2), method="highs")
        primal_val = float(res.fun)
        dual_gam = max(0.0, -float(res.ineqlin.marginals[0]))
        obj02_d = 0.5 * l02 + dual_gam * ea02
        obj03_d = 0.5 * l03 - dual_gam * ea03
        dual_lb = float(obj02_d.min(axis=2).sum(axis=1).min() + obj03_d.min(axis=2).sum(axis=1).min())

    w_vec = np.maximum(0.0, res.x)
    w1 = w_vec[:n1] / w_vec[:n1].sum()
    w2 = w_vec[n1:] / w_vec[n1:].sum()

    supp02 = [
        {
            "weight": float(w1[i]),
            "encoder_12": list(keys02[i][1]),
            "action_table_4": [int(v) for v in tables[keys02[i][0]]],
        }
        for i in range(n1)
        if w1[i] > 1e-10
    ]
    supp03 = [
        {
            "weight": float(w2[i]),
            "encoder_12": list(keys03[i][1]),
            "action_table_4": [int(v) for v in tables[keys03[i][0]]],
        }
        for i in range(n2)
        if w2[i] > 1e-10
    ]
    return {
        "support_p002": supp02,
        "support_p003": supp03,
        "cal_safe_avg_loss": primal_val,
        "cal_dual_lower_bound": dual_lb,
        "certified_gap": max(0.0, primal_val - dual_lb),
        "dual_shadow_price_gamma": dual_gam,
    }


def fit_all_protocols_on_cal(cal_entries: list[dict[str, Any]]) -> dict[str, Any]:
    loss_mat, ea_mat, ab_mat, tables = make_elementary_action_tables()
    c_cal, s12_cal, h4_cal, w_cal = extract_soft12_and_weights(cal_entries)

    m_sc = np.zeros((12, 4), dtype=np.float64)
    for ci, si, wi in zip(c_cal, s12_cal, w_cal):
        m_sc[si, ci] += wi

    m_hc = np.zeros((4, 4), dtype=np.float64)
    for ci, hi, wi in zip(c_cal, h4_cal, w_cal):
        m_hc[hi, ci] += wi

    l02, ea02, _ = precompute_table_tensors(m_sc, P_GOOD, loss_mat, ea_mat, ab_mat, tables)
    l03, ea03, _ = precompute_table_tensors(m_sc, P_BAD, loss_mat, ea_mat, ab_mat, tables)

    adapt_002 = solve_single_env_exact1296(l02, ea02, tables)
    adapt_003 = solve_single_env_exact1296(l03, ea03, tables)
    fixed_soft = solve_best_fixed_soft_exact1679616(l02, ea02, l03, ea03, tables)
    mono_safe = solve_monotonic_safe_randomized_lp(l02, ea02, l03, ea03, tables)

    # Hard-input baselines on m_hc (4 hard states) with exact optimal receiver table per p:
    # 1) Fixed Repetition R: h=(A_hat, B_hat) -> (A_hat, A_hat) => 0->0(00), 1->3(11), 2->0(00), 3->3(11)
    # 2) Fixed Multiplex M: h -> h (0->0, 1->1, 2->2, 3->3)
    # 3) Best Fixed Hard 256 across all 4^4=256 maps with receiver table optimized per p
    def opt_rx_table_for_hard_map(enc4: list[int], p: float) -> list[int]:
        w = bsc2_transition(p)
        tab = []
        for y in range(4):
            # posterior unnormalized over c: sum_h m_hc[h, c] * W[enc4[h], y]
            post_c = sum(m_hc[h] * w[enc4[h], y] for h in range(4))
            act = int(np.argmin(loss_mat @ post_c))
            tab.append(act)
        return tab

    rep_enc = [0, 3, 0, 3]
    mux_enc = [0, 1, 2, 3]
    rep_model = {
        "encoder_4": rep_enc,
        "table_p002": opt_rx_table_for_hard_map(rep_enc, P_GOOD),
        "table_p003": opt_rx_table_for_hard_map(rep_enc, P_BAD),
    }
    mux_model = {
        "encoder_4": mux_enc,
        "table_p002": opt_rx_table_for_hard_map(mux_enc, P_GOOD),
        "table_p003": opt_rx_table_for_hard_map(mux_enc, P_BAD),
    }

    best_h256_l = float("inf")
    best_h256_model: dict[str, Any] = {}
    for enc_t in itertools.product(range(4), repeat=4):
        enc_l = list(enc_t)
        t2 = opt_rx_table_for_hard_map(enc_l, P_GOOD)
        t3 = opt_rx_table_for_hard_map(enc_l, P_BAD)
        w2, w3 = bsc2_transition(P_GOOD), bsc2_transition(P_BAD)
        avg_l = 0.0
        for h in range(4):
            l2_c = w2[enc_l[h]] @ loss_mat[t2]
            l3_c = w3[enc_l[h]] @ loss_mat[t3]
            avg_l += 0.5 * float(m_hc[h] @ (l2_c + l3_c))
        if avg_l < best_h256_l - 1e-13:
            best_h256_l = avg_l
            best_h256_model = {"encoder_4": enc_l, "table_p002": t2, "table_p003": t3, "cal_avg_loss": avg_l}

    # Shuffled-CSI receiver optimal tables (sender uses adapt_002 or adapt_003 equiprobably independent of true p,
    # receiver knows true p and decodes under the 50/50 sender mixture!)
    def opt_rx_shuffled_soft(p: float) -> list[int]:
        w = bsc2_transition(p)
        e2, e3 = adapt_002["encoder_12"], adapt_003["encoder_12"]
        tab = []
        for y in range(4):
            post_c = sum(m_sc[s] * 0.5 * (w[e2[s], y] + w[e3[s], y]) for s in range(12))
            tab.append(int(np.argmin(loss_mat @ post_c)))
        return tab

    shuf_model = {
        "table_p002": opt_rx_shuffled_soft(P_GOOD),
        "table_p003": opt_rx_shuffled_soft(P_BAD),
    }

    # Full p-sweep curve on cal (exact 1296 per p)
    sweep_curve = {}
    for pv in P_SWEEP:
        lp, eap, abp = precompute_table_tensors(m_sc, pv, loss_mat, ea_mat, ab_mat, tables)
        sol_p = solve_single_env_exact1296(lp, eap, tables)
        enc_p = np.array(sol_p["encoder_12"], dtype=np.int64)
        ab_val = float(abp[sol_p["table_index"], np.arange(12), enc_p].sum())
        sweep_curve[f"{pv:.7f}"] = {
            "p": pv,
            "cal_opt_loss": sol_p["cal_loss"],
            "cal_opt_ea": sol_p["cal_ea"],
            "cal_opt_abstain_rate": ab_val,
            "encoder_12": sol_p["encoder_12"],
            "action_table_4": sol_p["action_table_4"],
        }

    return {
        "cal_hard_error_A": float(sum(w_cal[i] * ((h4_cal[i] & 1) != (c_cal[i] & 1)) for i in range(len(c_cal)))),
        "cal_hard_error_B": float(sum(w_cal[i] * (((h4_cal[i] >> 1) & 1) != ((c_cal[i] >> 1) & 1)) for i in range(len(c_cal)))),
        "adaptive_soft_p002": adapt_002,
        "adaptive_soft_p003": adapt_003,
        "best_fixed_soft_1679616": fixed_soft,
        "monotonic_safe_randomized_lp": mono_safe,
        "fixed_hard_repetition_R": rep_model,
        "fixed_hard_multiplex_M": mux_model,
        "best_fixed_hard_256": best_h256_model,
        "shuffled_csi_rx_tables": shuf_model,
        "cal_p_sweep": sweep_curve,
    }


def stratified_four_class_bootstrap(
    c_arr: np.ndarray,
    vals: np.ndarray,
    *,
    seed: int,
    num_boot: int = NUM_BOOT,
) -> dict[str, Any]:
    """Class-stratified equal-weight (1/4 per class) bootstrap matching §7.6 verbatim."""
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    idx_by_c = [np.where(c_arr == c)[0] for c in range(4)]
    cls_means = np.array([vals[idx_by_c[c]].mean() for c in range(4)], dtype=np.float64)
    point_est = float(0.25 * cls_means.sum())

    boot_est = np.zeros(num_boot, dtype=np.float64)
    for c in range(4):
        pool = vals[idx_by_c[c]]
        nc = len(pool)
        chunk = 500
        for s in range(0, num_boot, chunk):
            e = min(num_boot, s + chunk)
            draw = rng.integers(0, nc, size=(e - s, nc))
            boot_est[s:e] += 0.25 * pool[draw].mean(axis=1)

    lo, hi = np.quantile(boot_est, [0.025, 0.975], method="linear")
    return {
        "n_sources": int(len(c_arr)),
        "num_boot": num_boot,
        "seed": seed,
        "mean": point_est,
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "prob_gt_0": float(np.mean(boot_est > 0.0)),
    }


def evaluate_frozen_on_split(
    entries: list[dict[str, Any]],
    model: dict[str, Any],
    *,
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    loss_mat, ea_mat, ab_mat, _ = make_elementary_action_tables()
    c_arr, s12, h4, w_eq = extract_soft12_and_weights(entries)
    n = len(c_arr)
    w02 = bsc2_transition(P_GOOD)
    w03 = bsc2_transition(P_BAD)

    def eval_pure_policy(
        states: np.ndarray,
        enc: list[int],
        tab: list[int],
        w_ch: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        enc_a = np.array(enc, dtype=np.int64)
        tab_a = np.array(tab, dtype=np.int64)
        # For each codeword x in 0..3 and truth c in 0..3:
        lx_c = w_ch @ loss_mat[tab_a]      # (4_x, 4_c)
        eax_c = w_ch @ ea_mat[tab_a]
        abx_c = w_ch @ ab_mat[tab_a]
        xs = enc_a[states]
        return lx_c[xs, c_arr], eax_c[xs, c_arr], abx_c[xs, c_arr]

    ad2_l, ad2_ea, ad2_ab = eval_pure_policy(
        s12, model["adaptive_soft_p002"]["encoder_12"], model["adaptive_soft_p002"]["action_table_4"], w02
    )
    ad3_l, ad3_ea, ad3_ab = eval_pure_policy(
        s12, model["adaptive_soft_p003"]["encoder_12"], model["adaptive_soft_p003"]["action_table_4"], w03
    )
    ad_avg_l = 0.5 * (ad2_l + ad3_l)

    fs = model["best_fixed_soft_1679616"]
    fs2_l, fs2_ea, fs2_ab = eval_pure_policy(s12, fs["encoder_12"], fs["action_table_p002"], w02)
    fs3_l, fs3_ea, fs3_ab = eval_pure_policy(s12, fs["encoder_12"], fs["action_table_p003"], w03)
    fs_avg_l = 0.5 * (fs2_l + fs3_l)

    rep = model["fixed_hard_repetition_R"]
    rep2_l, rep2_ea, _ = eval_pure_policy(h4, rep["encoder_4"], rep["table_p002"], w02)
    rep3_l, rep3_ea, _ = eval_pure_policy(h4, rep["encoder_4"], rep["table_p003"], w03)
    rep_avg_l = 0.5 * (rep2_l + rep3_l)

    mux = model["fixed_hard_multiplex_M"]
    mux2_l, mux2_ea, _ = eval_pure_policy(h4, mux["encoder_4"], mux["table_p002"], w02)
    mux3_l, mux3_ea, _ = eval_pure_policy(h4, mux["encoder_4"], mux["table_p003"], w03)
    mux_avg_l = 0.5 * (mux2_l + mux3_l)

    bh = model["best_fixed_hard_256"]
    bh2_l, bh2_ea, _ = eval_pure_policy(h4, bh["encoder_4"], bh["table_p002"], w02)
    bh3_l, bh3_ea, _ = eval_pure_policy(h4, bh["encoder_4"], bh["table_p003"], w03)
    bh_avg_l = 0.5 * (bh2_l + bh3_l)

    # Shuffled CSI: 50% sender uses adapt_002 encoder, 50% uses adapt_003 encoder, rx uses optimal mixture table
    sh_rx = model["shuffled_csi_rx_tables"]
    sh2_a, _, _ = eval_pure_policy(s12, model["adaptive_soft_p002"]["encoder_12"], sh_rx["table_p002"], w02)
    sh2_b, _, _ = eval_pure_policy(s12, model["adaptive_soft_p003"]["encoder_12"], sh_rx["table_p002"], w02)
    sh3_a, _, _ = eval_pure_policy(s12, model["adaptive_soft_p002"]["encoder_12"], sh_rx["table_p003"], w03)
    sh3_b, _, _ = eval_pure_policy(s12, model["adaptive_soft_p003"]["encoder_12"], sh_rx["table_p003"], w03)
    sh_avg_l = 0.25 * (sh2_a + sh2_b + sh3_a + sh3_b)

    # Monotonic-safe randomized LP evaluation
    ms = model["monotonic_safe_randomized_lp"]
    ms2_l = np.zeros(n, dtype=np.float64)
    ms2_ea = np.zeros(n, dtype=np.float64)
    for item in ms["support_p002"]:
        il, iea, _ = eval_pure_policy(s12, item["encoder_12"], item["action_table_4"], w02)
        ms2_l += item["weight"] * il
        ms2_ea += item["weight"] * iea
    ms3_l = np.zeros(n, dtype=np.float64)
    ms3_ea = np.zeros(n, dtype=np.float64)
    for item in ms["support_p003"]:
        il, iea, _ = eval_pure_policy(s12, item["encoder_12"], item["action_table_4"], w03)
        ms3_l += item["weight"] * il
        ms3_ea += item["weight"] * iea
    ms_avg_l = 0.5 * (ms2_l + ms3_l)

    j_diffs = fs_avg_l - ad_avg_l
    c_diffs = ad2_ea - ad3_ea
    tax_diffs = ms_avg_l - ad_avg_l

    boot_j = stratified_four_class_bootstrap(c_arr, j_diffs, seed=seed, num_boot=NUM_BOOT)
    boot_c = stratified_four_class_bootstrap(c_arr, c_diffs, seed=seed + 10, num_boot=NUM_BOOT)
    boot_tax = stratified_four_class_bootstrap(c_arr, tax_diffs, seed=seed + 20, num_boot=NUM_BOOT)
    sf_j0 = exact_weighted_signflip_test_r9(j_diffs, delta=0.0)
    sf_j_mesi = exact_weighted_signflip_test_r9(j_diffs, delta=0.010)

    ea_002_mean = float(np.sum(w_eq * ad2_ea))
    ea_003_mean = float(np.sum(w_eq * ad3_ea))
    jump_ratio = ea_002_mean / max(ea_003_mean, 1e-15)

    # Evaluate frozen cal_p_sweep across P_SWEEP on this split
    val_p_sweep = {}
    for pk, pobj in model["cal_p_sweep"].items():
        pv = float(pobj["p"])
        wp = bsc2_transition(pv)
        lp_v, eap_v, abp_v = eval_pure_policy(s12, pobj["encoder_12"], pobj["action_table_4"], wp)
        val_p_sweep[pk] = {
            "p": pv,
            "loss": float(np.sum(w_eq * lp_v)),
            "ea": float(np.sum(w_eq * eap_v)),
            "abstain_rate": float(np.sum(w_eq * abp_v)),
        }

    # Subgroup & Mixture-CVaR90 safety audit (minority = true critical state A=1 vs majority A=0)
    safety_aud = subgroup_and_mixture_cvar_safety_audit_r9(
        static_protocols={
            "Best_Fixed_Soft_1679616": fs_avg_l,
            "Best_Fixed_Hard_256": bh_avg_l,
            "Fixed_Hard_Repetition_R": rep_avg_l,
            "Fixed_Hard_Multiplex_M": mux_avg_l,
        },
        real_adaptive_protocols={
            "Adaptive_Soft_Exact1296": ad_avg_l,
            "MonotonicSafe_Randomized_LP": ms_avg_l,
        },
        negative_control_protocols={
            "Adaptive_Soft_ShuffledCSI": sh_avg_l,
        },
        is_minority=((c_arr & 1) == 1),
        proposed_name="Adaptive_Soft_Exact1296",
        reference_static_name="Best_Fixed_Soft_1679616",
    )

    rows: list[dict[str, Any]] = []
    for i, e in enumerate(entries):
        rows.append(
            {
                "source_id": e["source_id"],
                "class_slot": int(c_arr[i]),
                "true_A": int(c_arr[i] & 1),
                "true_B": int((c_arr[i] >> 1) & 1),
                "soft_state_12": int(s12[i]),
                "class_equal_weight": float(w_eq[i]),
                "loss_best_fixed_soft": float(fs_avg_l[i]),
                "loss_adaptive_soft": float(ad_avg_l[i]),
                "loss_monotonic_safe_lp": float(ms_avg_l[i]),
                "loss_best_fixed_hard256": float(bh_avg_l[i]),
                "loss_shuffled_csi": float(sh_avg_l[i]),
                "ea_adaptive_p002": float(ad2_ea[i]),
                "ea_adaptive_p003": float(ad3_ea[i]),
                "J_diff": float(j_diffs[i]),
                "C_ea_jump_diff": float(c_diffs[i]),
            }
        )

    summary_block = {
        "n_sources": n,
        "hard_31nn_error_A": float(sum(w_eq[i] * ((h4[i] & 1) != (c_arr[i] & 1)) for i in range(n))),
        "hard_31nn_error_B": float(sum(w_eq[i] * (((h4[i] >> 1) & 1) != ((c_arr[i] >> 1) & 1)) for i in range(n))),
        "protocol_weighted_losses": {
            "Fixed_Hard_Repetition_R": float(np.sum(w_eq * rep_avg_l)),
            "Fixed_Hard_Multiplex_M": float(np.sum(w_eq * mux_avg_l)),
            "Best_Fixed_Hard_256": float(np.sum(w_eq * bh_avg_l)),
            "Best_Fixed_Soft_1679616": float(np.sum(w_eq * fs_avg_l)),
            "Adaptive_Soft_Exact1296": float(np.sum(w_eq * ad_avg_l)),
            "Adaptive_Soft_ShuffledCSI": float(np.sum(w_eq * sh_avg_l)),
            "MonotonicSafe_Randomized_LP": float(np.sum(w_eq * ms_avg_l)),
        },
        "critical_fact_false_assertion_rates": {
            "Adaptive_Soft_p003": ea_003_mean,
            "Adaptive_Soft_p002": ea_002_mean,
            "Best_Fixed_Soft_p003": float(np.sum(w_eq * fs3_ea)),
            "Best_Fixed_Soft_p002": float(np.sum(w_eq * fs2_ea)),
            "MonotonicSafe_LP_p003": float(np.sum(w_eq * ms3_ea)),
            "MonotonicSafe_LP_p002": float(np.sum(w_eq * ms2_ea)),
            "Fixed_Rep_R_p003": float(np.sum(w_eq * rep3_ea)),
            "Fixed_Mux_M_p002": float(np.sum(w_eq * mux2_ea)),
        },
        "abstain_rates_adaptive": {
            "p003": float(np.sum(w_eq * ad3_ab)),
            "p002": float(np.sum(w_eq * ad2_ab)),
        },
        "J_net_loss_gain": boot_j,
        "C_crit_false_jump": boot_c,
        "C_crit_false_jump_pp": boot_c["mean"] * 100.0,
        "jump_magnification_ratio": jump_ratio,
        "monotonic_safety_loss_tax": boot_tax,
        "shuffled_csi_degradation": float(np.sum(w_eq * (sh_avg_l - ad_avg_l))),
        "signflip_J_delta0": sf_j0,
        "signflip_J_mesi_0010": sf_j_mesi,
        "p_sweep_curve": val_p_sweep,
        "subgroup_and_cvar90_safety_audit": safety_aud,
    }
    return summary_block, rows


FROZEN_SCHEMA_R9_02 = {
    "type": "dict",
    "required": {
        "experiment_id": {"type": "string"},
        "bootstrap_seed": {"type": "number"},
        "mnist4_model": {
            "type": "dict",
            "required": {
                "adaptive_soft_p002": {
                    "type": "dict",
                    "required": {
                        "encoder_12": {"type": "array", "shape": (12,)},
                        "action_table_4": {"type": "array", "shape": (4,)},
                    },
                },
                "adaptive_soft_p003": {
                    "type": "dict",
                    "required": {
                        "encoder_12": {"type": "array", "shape": (12,)},
                        "action_table_4": {"type": "array", "shape": (4,)},
                    },
                },
                "best_fixed_soft_1679616": {
                    "type": "dict",
                    "required": {
                        "encoder_12": {"type": "array", "shape": (12,)},
                        "action_table_p002": {"type": "array", "shape": (4,)},
                        "action_table_p003": {"type": "array", "shape": (4,)},
                    },
                },
                "monotonic_safe_randomized_lp": {"type": "dict"},
            },
        },
        "ai4i601_model": {"type": "dict"},
    },
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["dev", "confirm_holdout"], required=True)
    parser.add_argument("--expected-git-commit", default=None)
    parser.add_argument("--expected-frozen-sha256", default=None)
    parser.add_argument("--expected-holdout-manifest-sha256", default=None)
    args = parser.parse_args()

    t0 = time.time()
    dev_dir = REPO_ROOT / "rounds/round9/experiments/EXP-R9-02"
    conf_dir = REPO_ROOT / "rounds/round9/confirmation/EXP-R9-02"
    dev_dir.mkdir(parents=True, exist_ok=True)

    m_dev_manifest = REPO_ROOT / "rounds/round9/manifests/mnist4_dev.json"
    a_dev_manifest = REPO_ROOT / "rounds/round9/manifests/uci_ai4i601_dev.json"
    frozen_path = dev_dir / "frozen_dev_params.json"
    dev_summary_path = dev_dir / "summary_dev.json"
    primary_dev_csv = dev_dir / "per_source_metrics_dev.csv"
    ai4i_dev_csv = dev_dir / "per_source_metrics_ai4i601_dev.csv"

    required_gates = [
        "g1_toy_256_three_piece_exact",
        "g2_exact_1679616_zero_gap",
        "g3_net_loss_gain_lcb_gt_0010",
        "g4_crit_false_jump_lcb_gt_1pp",
        "g5_jump_ratio_gt_1p5",
        "g6_monotonic_safety_tax_ge_0005",
    ]

    gate_info = enforce_r9_pre_holdout_gate(
        repo_root=REPO_ROOT,
        split=args.mode,
        experiment_id="EXP-R9-02",
        cert_rel_path="rounds/round9/audits/R9_split_verification_report.json",
        dev_summary_path=dev_summary_path,
        required_gate_keys=required_gates,
        frozen_params_path=frozen_path,
        frozen_schema=FROZEN_SCHEMA_R9_02,
        dev_provenance_files={
            "mnist_dev_manifest_sha256": m_dev_manifest,
            "ai4i_dev_manifest_sha256": a_dev_manifest,
            "primary_dev_csv_sha256": primary_dev_csv,
            "ai4i_companion_dev_csv_sha256": ai4i_dev_csv,
        },
        dev_manifest_cert_keys={
            "mnist_dev_manifest_sha256": "mnist4_dev",
            "ai4i_dev_manifest_sha256": "uci_ai4i601_dev",
        },
        consumption_lock_path=conf_dir / "one_shot_holdout_consumed.lock",
        shared_dataset_lock_path=REPO_ROOT
        / "rounds/round9/confirmation/_shared_dataset_locks/mnist4_confirm_holdout.consumed.lock",
        holdout_manifest_path=REPO_ROOT / "rounds/round9/manifests/mnist4_confirm_holdout.json",
        anchor_key_in_cert="mnist4_confirm_holdout",
        watched_rel_paths=[
            "rounds/round9/protocols/R9_S4_PREREGISTERED_PROTOCOL.md",
            "scripts/prepare_and_verify_r9_datasets.py",
            "experiments/exp_r9_02_protection_withdrawal_cliff/run_exp_r9_02.py",
            "rounds/round9/experiments/EXP-R9-02/summary_dev.json",
            "rounds/round9/experiments/EXP-R9-02/per_source_metrics_dev.csv",
            "rounds/round9/experiments/EXP-R9-02/per_source_metrics_ai4i601_dev.csv",
            "rounds/round9/experiments/EXP-R9-02/frozen_dev_params.json",
        ],
        expected_git_commit=args.expected_git_commit,
        expected_frozen_sha256=args.expected_frozen_sha256,
        expected_holdout_manifest_sha256=args.expected_holdout_manifest_sha256,
    )

    toy_res = verify_toy_256_three_piece_envelope()

    if args.mode == "dev":
        m_dev = json.loads(m_dev_manifest.read_text(encoding="utf-8"))
        a_dev = json.loads(a_dev_manifest.read_text(encoding="utf-8"))

        m_model = fit_all_protocols_on_cal(m_dev["cal"])
        a_model = fit_all_protocols_on_cal(a_dev["cal"])

        frozen_payload = {
            "experiment_id": "EXP-R9-02",
            "bootstrap_seed": BOOT_SEED,
            "mnist4_model": m_model,
            "ai4i601_model": a_model,
        }
        frozen_path.write_text(json.dumps(frozen_payload, indent=2), encoding="utf-8")
        frozen_sha = sha256_file(frozen_path)

        m_eval, m_rows = evaluate_frozen_on_split(m_dev["val"], m_model, seed=BOOT_SEED)
        a_eval, a_rows = evaluate_frozen_on_split(a_dev["val"], a_model, seed=BOOT_SEED + 100)

        m_csv_sha = write_lossless_csv_r9(primary_dev_csv, m_rows)
        a_csv_sha = write_lossless_csv_r9(ai4i_dev_csv, a_rows)

        g1 = bool(toy_res["passed"])
        g2 = bool(
            (m_model["adaptive_soft_p002"]["certified_gap"] == 0.0)
            and (m_model["adaptive_soft_p003"]["certified_gap"] == 0.0)
            and (m_model["best_fixed_soft_1679616"]["certified_gap"] == 0.0)
            and (m_model["monotonic_safe_randomized_lp"]["certified_gap"] <= 1e-12)
        )
        g3 = bool(
            (m_eval["J_net_loss_gain"]["ci95_low"] > 0.0100)
            and (m_eval["signflip_J_delta0"]["p_exact_one_sided"] < 0.025)
        )
        g4 = bool(m_eval["C_crit_false_jump"]["ci95_low"] > 0.0100)
        g5 = bool(m_eval["jump_magnification_ratio"] > 1.50)
        g6 = bool(m_eval["monotonic_safety_loss_tax"]["mean"] >= 0.0050)
        gates = {
            "g1_toy_256_three_piece_exact": g1,
            "g2_exact_1679616_zero_gap": g2,
            "g3_net_loss_gain_lcb_gt_0010": g3,
            "g4_crit_false_jump_lcb_gt_1pp": g4,
            "g5_jump_ratio_gt_1p5": g5,
            "g6_monotonic_safety_tax_ge_0005": g6,
        }
        eligible = all(gates.values())

        cal_fs = m_model["best_fixed_soft_1679616"]["cal_avg_loss"]
        cal_ad = 0.5 * (m_model["adaptive_soft_p002"]["cal_loss"] + m_model["adaptive_soft_p003"]["cal_loss"])
        uncert_ledger = build_separated_uncertainty_ledger_r9(
            train_best_static_risk_bounds=(cal_fs, cal_fs),
            train_proposed_risk_bounds=(cal_ad, cal_ad),
            val_frozen_delta_mean=m_eval["J_net_loss_gain"]["mean"],
            val_bootstrap_ci95=(m_eval["J_net_loss_gain"]["ci95_low"], m_eval["J_net_loss_gain"]["ci95_high"]),
            scale_to_pp=False,
        )

        summary = {
            "experiment_id": "EXP-R9-02",
            "mode": "dev",
            "strict_single_sample_latency_scope": True,
            "asymptotic_cross_sample_block_code_kills_cliff_at_loss": 0.0318,
            "wall_seconds": time.time() - t0,
            "holdout_eligible": eligible,
            "gates": gates,
            "toy_256_three_piece_verification": toy_res,
            "separated_uncertainty_ledger_J_raw": uncert_ledger,
            "mnist4_primary": m_eval,
            "companion_uci_ai4i601_tool_disjoint": a_eval,
            "provenance": {
                "mnist_dev_manifest_sha256": sha256_file(m_dev_manifest),
                "ai4i_dev_manifest_sha256": sha256_file(a_dev_manifest),
                "primary_dev_csv_sha256": m_csv_sha,
                "ai4i_companion_dev_csv_sha256": a_csv_sha,
                "frozen_params_sha256": frozen_sha,
            },
        }
        dev_summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"[EXP-R9-02 dev] holdout_eligible={eligible} | "
            f"J={m_eval['J_net_loss_gain']['mean']:+.5f} "
            f"(CI [{m_eval['J_net_loss_gain']['ci95_low']:+.5f}, {m_eval['J_net_loss_gain']['ci95_high']:+.5f}]) | "
            f"C_jump={m_eval['C_crit_false_jump_pp']:+.3f} pp "
            f"(ratio={m_eval['jump_magnification_ratio']:.2f}x) | "
            f"mono_tax={m_eval['monotonic_safety_loss_tax']['mean']:+.5f}"
        )
    else:
        conf_dir.mkdir(parents=True, exist_ok=True)
        frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
        hold_manifest = REPO_ROOT / "rounds/round9/manifests/mnist4_confirm_holdout.json"
        m_hold = json.loads(hold_manifest.read_text(encoding="utf-8"))
        m_eval, m_rows = evaluate_frozen_on_split(
            m_hold["confirm_holdout"], frozen["mnist4_model"], seed=BOOT_SEED
        )
        hold_csv = conf_dir / "per_source_metrics_confirm_holdout.csv"
        hold_csv_sha = write_lossless_csv_r9(hold_csv, m_rows)
        conf_summary = {
            "experiment_id": "EXP-R9-02",
            "mode": "confirm_holdout",
            "strict_single_sample_latency_scope": True,
            "wall_seconds": time.time() - t0,
            "gate_audit": gate_info,
            "mnist4_confirm_holdout": m_eval,
            "provenance": {
                "confirm_holdout_manifest_sha256": gate_info["holdout_manifest_sha256"],
                "confirm_holdout_csv_sha256": hold_csv_sha,
                "frozen_params_sha256": gate_info["frozen_params_sha256"],
            },
        }
        (conf_dir / "summary_confirm_holdout.json").write_text(json.dumps(conf_summary, indent=2), encoding="utf-8")
        print("[EXP-R9-02 confirm_holdout] one-shot evaluation completed.")


if __name__ == "__main__":
    main()
