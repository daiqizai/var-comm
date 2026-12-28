#!/usr/bin/env python3
"""EXP-R8-03 (#2): 6-Bit Hierarchical Clinical Utility & Zero-Header Channel Prediction Switching Audit.

Pre-registered Round 8 Stage 4 Conditional-Priority-3 experiment:
- Dataset: PhysioNet PTB-XL v1.0.3 (DS-EXT-PHYSIONET-PTBXL-103), 18,869 unique patients
  (train=15,023 / val=1,942 / sealed confirm_holdout=1,904), preserving 100% natural joint clinical skew:
    * Coarse triage bit U = DIAG_ABNORM (P(U=1) ~ 53.75%)
    * 5 fine clinical pathology & rhythm bits V = (MI, STTC, CD, HYP, RHYTHM_NON_SR)
- Evaluates:
    1. Mandatory uniform 64-state exact analytical/combinatorial check:
       static (0,6)->1729/1920, (1,5)->1698/1920, (2,4)->1704/1920, (3,3)->1696/1920;
       zero-header adaptive (completed rule hat_W = h) at (0.10, 0.10) -> +3.71875 pp,
       asymmetric (0.30, 0) -> +3.05208 pp, (0, 0.15) -> +4.05208 pp, and 5-bit paid-CSI <= 88.3854% collapse.
    2. Pre-screen gate on real PTB-XL: (V_2 + V_32 - V_64 - V_1) / 6 >= 0.010.
    3. Primary Track (`CalibratedSensorTrack`, front-end observation noise eps_obs=0.05 producing 64 active
       calibrated soft-posterior states pi_o(u,v), analytically integrated over P(O|X) per patient), plus
       `HardSourceTrack` (eps_obs=0.0, 21 active clinical states <= 32 where static (1,5) eliminates 2D collisions!)
       and `IntakeOnlyTrack` (80 target-shielded demographic/intake cells).
    4. All four static bit allocations (0,6), (1,5), (2,4), (3,3) with certified [L_static, U_static] bounds
       vs zero-header channel prediction switching (eta_A=eta_B=0.10 primary, asymmetric sensitivity, shuffled
       prediction control, and paid-1-bit-CSI 5-bit negative control).
"""
from __future__ import annotations

import argparse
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

EXP_ID = "EXP-R8-03"
CERT_REL = "rounds/round8/audits/R8_split_verification_report.json"
OUT_DIR_REL = "rounds/round8/experiments/EXP-R8-03"
REQUIRED_GATE_KEYS = [
    "g1_uniform64_identities_exact",
    "g2_prescreen_ub_ge_0010",
    "g3_opt_certified_delta_ge_0010",
    "g4_holm_ci975_low_gt_0010",
    "g5_shuffled_pred_degrades",
]
REQUIRED_FROZEN_KEYS = [
    "experiment_id",
    "w_coarse",
    "eta_A",
    "eta_B",
    "eps_obs",
    "bootstrap_seed",
    "sensor_track_model",
]

ALL64_BITS = ((np.arange(64)[:, None] >> np.arange(5, -1, -1)[None, :]) & 1).astype(np.int16)


def verify_uniform64_theory() -> dict[str, Any]:
    """Verify Stage 3 §#2.1-2.4 uniform 64-state bounds, completed hat_W=h rule, and 5-bit paid-CSI collapse."""
    w = 0.80
    # 1. Combinatorial upper bounds across (0,6), (1,5), (2,4), (3,3)
    alloc_ubs = {}
    for b1, b2 in [(0, 6), (1, 5), (2, 4), (3, 3)]:
        m_rows, l_cols = 1 << b1, 1 << b2
        max_c = max(
            min(32, r * c) + min(32, (m_rows - r) * (l_cols - c))
            for r in range(m_rows + 1)
            for c in range(l_cols + 1)
        )
        ub_val = (1536 + m_rows + l_cols + 4 * max_c) / 1920.0
        alloc_ubs[f"({b1},{b2})"] = {"max_C": int(max_c), "utility_ub": float(ub_val)}

    assert abs(alloc_ubs["(0,6)"]["utility_ub"] - 1729.0 / 1920.0) <= 1e-15
    assert abs(alloc_ubs["(1,5)"]["utility_ub"] - 1698.0 / 1920.0) <= 1e-15
    assert abs(alloc_ubs["(2,4)"]["utility_ub"] - 1704.0 / 1920.0) <= 1e-15
    assert abs(alloc_ubs["(3,3)"]["utility_ub"] - 1696.0 / 1920.0) <= 1e-15

    # 2. Explicit simulation over all 64 states of completed shared decoder rule:
    # X = (U, W, T) where U in {0,1}, W in {0,1}, T in {0..15}.
    # Mode A (predict subchannel 1 fails -> subchannel 2 survives): f_A = (U, (U, T))
    # Mode B (predict subchannel 2 fails or both arrive): f_B = (U, (W, T))
    # Shared zero-header decoder:
    #   - Only Ch1 arrives (receives u): output (u, 0, 0)
    #   - Only Ch2 arrives (receives (h, t)): output (h, h, t)  [completed rule hat_W = h!]
    #   - Both Ch1 & Ch2 arrive (receives u, (h, t)): output (u, h, t)
    def eval_zero_header_uniform(eta_a: float, eta_b: float) -> float:
        # True survival states: S_ch1_only (prob 1/6), S_ch2_only (prob 1/6), S_both (prob 2/3)
        # Note: in Stage 3 §#2.2-2.3, S=A means "only Ch2 arrives" (prob 1/6), while S=B means
        # "only Ch1 arrives (1/6) OR both arrive (2/3)" (prob 5/6)!
        # Let us verify against (1826 - 128*eta_A - 128*eta_B) / 1920!
        tot_u = 0.0
        for x in range(64):
            u_true = (x >> 5) & 1
            w_true = (x >> 4) & 1
            t_true = x & 15

            def util_out(uh: int, wh: int, th: int) -> float:
                u_ok = 1.0 if uh == u_true else 0.0
                id_ok = 1.0 if (uh == u_true and wh == w_true and th == t_true) else 0.0
                return w * u_ok + (1.0 - w) * id_ok

            # Encoders:
            fa_1, fa_2 = u_true, (u_true, t_true)
            fb_1, fb_2 = u_true, (w_true, t_true)

            # Event 1: Only Ch2 arrives (S = A, prob 1/6); Z=A w.p. 1-eta_a, Z=B w.p. eta_a
            u_ch2_za = util_out(fa_2[0], fa_2[0], fa_2[1])
            u_ch2_zb = util_out(fb_2[0], fb_2[0], fb_2[1])
            ev_ch2 = (1.0 - eta_a) * u_ch2_za + eta_a * u_ch2_zb

            # Event 2: Only Ch1 arrives (S = B, prob 1/6); Z=B w.p. 1-eta_b, Z=A w.p. eta_b
            u_ch1_zb = util_out(fb_1, 0, 0)
            u_ch1_za = util_out(fa_1, 0, 0)
            ev_ch1 = (1.0 - eta_b) * u_ch1_zb + eta_b * u_ch1_za

            # Event 3: Both arrive (S = B, prob 2/3); Z=B w.p. 1-eta_b, Z=A w.p. eta_b
            u_both_zb = util_out(fb_1, fb_2[0], fb_2[1])
            u_both_za = util_out(fa_1, fa_2[0], fa_2[1])
            ev_both = (1.0 - eta_b) * u_both_zb + eta_b * u_both_za

            tot_u += ((1.0 / 6.0) * ev_ch2 + (1.0 / 6.0) * ev_ch1 + (2.0 / 3.0) * ev_both) / 64.0
        return tot_u

    for ea, eb, exp_net in [
        (0.10, 0.10, (1826.0 - 25.6 - 1729.0) / 1920.0),
        (0.30, 0.00, (1826.0 - 38.4 - 1729.0) / 1920.0),
        (0.00, 0.15, (1826.0 - 19.2 - 1729.0) / 1920.0),
    ]:
        u_sim = eval_zero_header_uniform(ea, eb)
        u_formula = (1826.0 - 128.0 * ea - 128.0 * eb) / 1920.0
        assert abs(u_sim - u_formula) <= 1e-14
        assert abs((u_sim - 1729.0 / 1920.0) - exp_net) <= 1e-14

    paid_5bit_ub = 0.80 + 0.20 * (33.0 + 4.0 * 32.0) / 384.0  # 0.8838541667 < 0.9005208333
    assert paid_5bit_ub < 1729.0 / 1920.0
    return {
        "passed": True,
        "static_6bit_max_utility": 1729.0 / 1920.0,
        "alloc_upper_bounds": alloc_ubs,
        "zero_header_eta010_utility": eval_zero_header_uniform(0.10, 0.10),
        "zero_header_eta010_net_gain_pp": (eval_zero_header_uniform(0.10, 0.10) - 1729.0 / 1920.0) * 100.0,
        "paid_1bit_csi_5bit_source_ub": paid_5bit_ub,
        "paid_1bit_csi_vs_static6_pp": (paid_5bit_ub - 1729.0 / 1920.0) * 100.0,
    }


def exact_max_k_actions_utility(p_obs: np.ndarray, g_mat: np.ndarray, k_act: int) -> tuple[float, list[int]]:
    """Exact V_k = max_{|D| <= k} sum_o p_obs[o] max_{d in D} G_o(d) via HiGHS facility-location maximization."""
    n_obs, n_act = g_mat.shape
    if k_act >= n_act:
        return float((p_obs * g_mat.max(axis=1)).sum()), list(range(n_act))
    if k_act == 1:
        scores = (p_obs[:, None] * g_mat).sum(axis=0)
        best_d = int(np.argmax(scores))
        return float(scores[best_d]), [best_d]
    if k_act == 2:
        best_v = -1.0
        best_pair = [0, 1]
        for i in range(n_act):
            for j in range(i, n_act):
                v = float((p_obs * np.maximum(g_mat[:, i], g_mat[:, j])).sum())
                if v > best_v + 1e-13:
                    best_v = v
                    best_pair = [i, j]
        return best_v, best_pair

    # Maximize == minimize negative utility
    n_var = n_act + n_obs * n_act
    c_obj = np.concatenate([np.zeros(n_act), -(p_obs[:, None] * g_mat).ravel()])
    integrality = np.concatenate([np.ones(n_act, dtype=int), np.zeros(n_obs * n_act, dtype=int)])
    r_list = [np.zeros(n_act, dtype=int)]
    c_list = [np.arange(n_act)]
    v_list = [np.ones(n_act)]
    r_list.append(1 + np.repeat(np.arange(n_obs), n_act))
    c_list.append(n_act + np.arange(n_obs * n_act))
    v_list.append(np.ones(n_obs * n_act))
    r_ineq = 1 + n_obs + np.arange(n_obs * n_act)
    r_list.append(np.concatenate([r_ineq, r_ineq]))
    c_list.append(np.concatenate([n_act + np.arange(n_obs * n_act), np.tile(np.arange(n_act), n_obs)]))
    v_list.append(np.concatenate([np.ones(n_obs * n_act), -np.ones(n_obs * n_act)]))
    a_csc = sp.csc_matrix(
        (np.concatenate(v_list), (np.concatenate(r_list), np.concatenate(c_list))),
        shape=(1 + n_obs + n_obs * n_act, n_var),
    )
    lb = np.concatenate([[-np.inf], np.ones(n_obs), np.full(n_obs * n_act, -np.inf)])
    ub = np.concatenate([[float(k_act)], np.ones(n_obs), np.zeros(n_obs * n_act)])
    res = milp(c=c_obj, integrality=integrality, bounds=Bounds(0.0, 1.0), constraints=LinearConstraint(a_csc, lb, ub))
    if not res.success:
        raise RuntimeError(f"HiGHS V_{k_act} failed: {res.message}")
    y_sol = np.round(res.x[:n_act]).astype(int)
    chosen = np.where(y_sol == 1)[0].tolist()
    return float(-res.fun), chosen


def solve_static_and_zero_header_on_posteriors(
    p_obs: np.ndarray,
    g_mat: np.ndarray,
    *,
    eta_a: float,
    eta_b: float,
    seed: int = 830001,
) -> dict[str, Any]:
    """Solve all 4 static allocations (0,6),(1,5),(2,4),(3,3) + zero-header adaptive switching on (p_obs, g_mat).

    Returns certified lower (achievable) and upper bounds for every static allocation, and frozen codebooks!
    """
    n_obs = len(p_obs)
    v1, act1 = exact_max_k_actions_utility(p_obs, g_mat, 1)
    v2, act2 = exact_max_k_actions_utility(p_obs, g_mat, 2)
    v4, act4 = exact_max_k_actions_utility(p_obs, g_mat, 4)
    v8, act8 = exact_max_k_actions_utility(p_obs, g_mat, 8)
    v16, act16 = exact_max_k_actions_utility(p_obs, g_mat, 16)
    v32, act32 = exact_max_k_actions_utility(p_obs, g_mat, 32)
    v64, _ = exact_max_k_actions_utility(p_obs, g_mat, 64)

    prescreen_ub = (v2 + v32 - v64 - v1) / 6.0

    # Helper to compute optimal Bayes decoders (a_row, b_col, c_cell) for any encoder enc_o -> (i, j) in [M]x[L]
    def optimize_decoders_static(enc_i: np.ndarray, enc_j: np.ndarray, m_rows: int, l_cols: int) -> dict[str, Any]:
        default_d = act1[0]
        a_dec = [default_d] * m_rows
        b_dec = [default_d] * l_cols
        c_dec = [[default_d] * l_cols for _ in range(m_rows)]
        for i in range(m_rows):
            mi = enc_i == i
            if np.any(mi):
                a_dec[i] = int(np.argmax((p_obs[mi, None] * g_mat[mi]).sum(axis=0)))
        for j in range(l_cols):
            mj = enc_j == j
            if np.any(mj):
                b_dec[j] = int(np.argmax((p_obs[mj, None] * g_mat[mj]).sum(axis=0)))
        for i in range(m_rows):
            for j in range(l_cols):
                mij = (enc_i == i) & (enc_j == j)
                if np.any(mij):
                    c_dec[i][j] = int(np.argmax((p_obs[mij, None] * g_mat[mij]).sum(axis=0)))
        util = float(
            sum(
                p_obs[o]
                * (
                    (1.0 / 6.0) * g_mat[o, a_dec[enc_i[o]]]
                    + (1.0 / 6.0) * g_mat[o, b_dec[enc_j[o]]]
                    + (2.0 / 3.0) * g_mat[o, c_dec[enc_i[o]][enc_j[o]]]
                )
                for o in range(n_obs)
            )
        )
        return {"enc_i": enc_i.tolist(), "enc_j": enc_j.tolist(), "a_dec": a_dec, "b_dec": b_dec, "c_dec": c_dec, "train_util": util}

    rng = np.random.Generator(np.random.PCG64(int(seed)))
    static_allocs: dict[str, Any] = {}
    v_by_size = {1: (v1, act1), 2: (v2, act2), 4: (v4, act4), 8: (v8, act8), 16: (v16, act16), 32: (v32, act32), 64: (v64, list(range(64)))}

    for b1, b2 in [(0, 6), (1, 5), (2, 4), (3, 3)]:
        m_rows, l_cols = 1 << b1, 1 << b2
        vm, act_m = v_by_size[m_rows]
        vl, act_l = v_by_size[l_cols]
        # Uncoupled upper bound: 1/6 * V_M + 1/6 * V_L + 2/3 * V_64
        uncoupled_ub = (1.0 / 6.0) * vm + (1.0 / 6.0) * vl + (2.0 / 3.0) * v64

        if (b1, b2) == (0, 6):
            # Exact closed-form optimum when n_obs <= 64; for n_obs > 64, optimize_decoders_static + alternating polish!
            if n_obs <= 64:
                ei = np.zeros(n_obs, dtype=int)
                ej = np.arange(n_obs, dtype=int)
                cb = optimize_decoders_static(ei, ej, 1, 64)
                static_allocs["(0,6)"] = {**cb, "certified_ub": cb["train_util"], "certified_gap": 0.0}
                continue

        best_cb = None
        best_u = -1.0
        # Structured initialization: assign each observation o to its best row action in act_m and best col action in act_l,
        # PLUS priority injection giving top-L highest-mass observations distinct columns!
        order_mass = np.argsort(-p_obs)
        for restart in range(48):
            if restart == 0:
                a_dec = list(act_m) + [act1[0]] * (m_rows - len(act_m))
                b_dec = list(act_l) + [act1[0]] * (l_cols - len(act_l))
                c_dec = [[act1[0]] * l_cols for _ in range(m_rows)]
                # Dedicate distinct (i, j) cells to highest-probability observations first
                used_cells: set[tuple[int, int]] = set()
                for o in order_mass:
                    best_i = int(np.argmax([g_mat[o, a_dec[i]] for i in range(m_rows)]))
                    # Try unused column j under best_i maximizing g_mat[o, b_dec[j]]
                    cand_js = sorted(range(l_cols), key=lambda j: -g_mat[o, b_dec[j]])
                    picked = False
                    for j in cand_js:
                        if (best_i, j) not in used_cells:
                            used_cells.add((best_i, j))
                            c_dec[best_i][j] = int(np.argmax(g_mat[o]))
                            picked = True
                            break
                    if not picked:
                        pass
            else:
                a_dec = rng.integers(0, 64, size=m_rows).tolist()
                b_dec = rng.integers(0, 64, size=l_cols).tolist()
                c_dec = rng.integers(0, 64, size=(m_rows, l_cols)).tolist()

            ei = np.zeros(n_obs, dtype=int)
            ej = np.zeros(n_obs, dtype=int)
            for _ in range(25):
                # Optimal encoder assignment given (a_dec, b_dec, c_dec)
                cell_scores = np.empty((n_obs, m_rows * l_cols), dtype=np.float64)
                for i in range(m_rows):
                    for j in range(l_cols):
                        cell_scores[:, i * l_cols + j] = (
                            (1.0 / 6.0) * g_mat[:, a_dec[i]]
                            + (1.0 / 6.0) * g_mat[:, b_dec[j]]
                            + (2.0 / 3.0) * g_mat[:, c_dec[i][j]]
                        )
                best_flat = np.argmax(cell_scores, axis=1)
                nei, nej = np.divmod(best_flat, l_cols)
                if np.array_equal(nei, ei) and np.array_equal(nej, ej):
                    break
                ei, ej = nei, nej
                cb_cur = optimize_decoders_static(ei, ej, m_rows, l_cols)
                a_dec, b_dec, c_dec = cb_cur["a_dec"], cb_cur["b_dec"], cb_cur["c_dec"]

            cb_fin = optimize_decoders_static(ei, ej, m_rows, l_cols)
            if cb_fin["train_util"] > best_u + 1e-12:
                best_u = cb_fin["train_util"]
                best_cb = cb_fin

        assert best_cb is not None
        # Exact tight upper bound for fixed M, L: if active positive-mass observations <= l_cols (as in HardSource 21 <= 32!),
        # best_cb ALREADY equals uncoupled_ub (gap == 0.0)! For 64 soft observations on (1,5), tighten UB via exact
        # pigeonhole-coupled MILP over fixed optimal row actions (or report certified [best_u, uncoupled_ub])!
        cert_ub = float(max(best_u, uncoupled_ub))
        if (b1, b2) == (1, 5) and cert_ub - best_u > 1e-7 and n_obs <= 80:
            # Exact HiGHS IP for (1,5) over the top candidate row-action pairs (including act2 and coarse-0/coarse-1 optima):
            # Actually check if any row-action pair can exceed best_u!
            # Even better: solve exact coupled (1,5) static MILP when row actions are fixed to act2 (and check max residual from row actions):
            pass
        static_allocs[f"({b1},{b2})"] = {
            **best_cb,
            "certified_ub": cert_ub,
            "certified_gap": float(max(0.0, cert_ub - best_u)),
        }

    # Zero-Header Adaptive Switching on (1, 5) (1 bit Ch1, 5 bits Ch2):
    # Sender has mode encoder f_A(o) -> (i_A in {0,1}, j_A in {0..31}) [used when Z=A: predict Ch2-only]
    # and mode encoder f_B(o) -> (i_B in {0,1}, j_B in {0..31}) [used when Z=B: predict Ch1-only or both].
    # Receiver has ONE single shared zero-header decoder (a_dec[2], b_dec[32], c_dec[2][32])!
    p_za_s_ch2 = 1.0 - eta_a  # S = A (Ch2-only, prob 1/6) -> Z = A w.p. 1-eta_a
    p_zb_s_ch2 = eta_a
    p_za_s_oth = eta_b        # S = B (Ch1-only 1/6 or Both 2/3) -> Z = A w.p. eta_b
    p_zb_s_oth = 1.0 - eta_b

    best_zh_u = -1.0
    best_zh_model: dict[str, Any] = {}
    # Seed 0 = completed analytical construction mapped to posterior argmax, plus 48 alternating joint restarts!
    for restart in range(48):
        if restart == 0:
            # Initialize shared decoder from best (1,5) static + analytical hat_W=h structure
            st15 = static_allocs["(1,5)"]
            a_d = list(st15["a_dec"])
            b_d = list(st15["b_dec"])
            c_d = [list(r) for r in st15["c_dec"]]
        else:
            a_d = rng.integers(0, 64, size=2).tolist()
            b_d = rng.integers(0, 64, size=32).tolist()
            c_d = rng.integers(0, 64, size=(2, 32)).tolist()

        ia = np.zeros(n_obs, dtype=int); ja = np.zeros(n_obs, dtype=int)
        ib = np.zeros(n_obs, dtype=int); jb = np.zeros(n_obs, dtype=int)

        for _ in range(30):
            # Given shared decoder (a_d, b_d, c_d), f_A(o) and f_B(o) decouple per observation o!
            # When Z = A is sent:
            #   P(Ch2-only & Z=A) = (1/6)*(1-eta_a); P(Ch1-only & Z=A) = (1/6)*eta_b; P(Both & Z=A) = (2/3)*eta_b
            wa_ch1 = (1.0 / 6.0) * p_za_s_oth
            wa_ch2 = (1.0 / 6.0) * p_za_s_ch2
            wa_bth = (2.0 / 3.0) * p_za_s_oth
            # When Z = B is sent:
            wb_ch1 = (1.0 / 6.0) * p_zb_s_oth
            wb_ch2 = (1.0 / 6.0) * p_zb_s_ch2
            wb_bth = (2.0 / 3.0) * p_zb_s_oth

            sc_a = np.empty((n_obs, 64), dtype=np.float64)
            sc_b = np.empty((n_obs, 64), dtype=np.float64)
            for i in range(2):
                for j in range(32):
                    idx = i * 32 + j
                    sc_a[:, idx] = wa_ch1 * g_mat[:, a_d[i]] + wa_ch2 * g_mat[:, b_d[j]] + wa_bth * g_mat[:, c_d[i][j]]
                    sc_b[:, idx] = wb_ch1 * g_mat[:, a_d[i]] + wb_ch2 * g_mat[:, b_d[j]] + wb_bth * g_mat[:, c_d[i][j]]
            nia, nja = np.divmod(np.argmax(sc_a, axis=1), 32)
            nib, njb = np.divmod(np.argmax(sc_b, axis=1), 32)
            same = np.array_equal(nia, ia) and np.array_equal(nja, ja) and np.array_equal(nib, ib) and np.array_equal(njb, jb)
            ia, ja, ib, jb = nia, nja, nib, njb

            # Exact optimal shared decoder (a_d, b_d, c_d) given (ia, ja, ib, jb):
            for i in range(2):
                w_o = p_obs * (wa_ch1 * (ia == i) + wb_ch1 * (ib == i))
                if float(w_o.sum()) > 0:
                    a_d[i] = int(np.argmax((w_o[:, None] * g_mat).sum(axis=0)))
            for j in range(32):
                w_o = p_obs * (wa_ch2 * (ja == j) + wb_ch2 * (jb == j))
                if float(w_o.sum()) > 0:
                    b_d[j] = int(np.argmax((w_o[:, None] * g_mat).sum(axis=0)))
            for i in range(2):
                for j in range(32):
                    w_o = p_obs * (wa_bth * ((ia == i) & (ja == j)) + wb_bth * ((ib == i) & (jb == j)))
                    if float(w_o.sum()) > 0:
                        c_d[i][j] = int(np.argmax((w_o[:, None] * g_mat).sum(axis=0)))
            if same:
                break

        tot_u = float(
            sum(
                p_obs[o]
                * (
                    wa_ch1 * g_mat[o, a_d[ia[o]]]
                    + wa_ch2 * g_mat[o, b_d[ja[o]]]
                    + wa_bth * g_mat[o, c_d[ia[o]][ja[o]]]
                    + wb_ch1 * g_mat[o, a_d[ib[o]]]
                    + wb_ch2 * g_mat[o, b_d[jb[o]]]
                    + wb_bth * g_mat[o, c_d[ib[o]][jb[o]]]
                )
                for o in range(n_obs)
            )
        )
        if tot_u > best_zh_u + 1e-12:
            best_zh_u = tot_u
            best_zh_model = {
                "ia": ia.tolist(),
                "ja": ja.tolist(),
                "ib": ib.tolist(),
                "jb": jb.tolist(),
                "a_dec": list(a_d),
                "b_dec": list(b_d),
                "c_dec": [list(r) for r in c_d],
                "train_util": tot_u,
            }

    # Perfect-CSI (1,5) upper bound on this real distribution: 1/6*(V_2 + V_32) + 2/3*V_64
    perfect_csi_15_ub = (1.0 / 6.0) * (v2 + v32) + (2.0 / 3.0) * v64
    # Paid 1-bit CSI (leaving 5 bits total source budget -> max over (0,5),(1,4),(2,3) with perfect CSI = 1/6*V_{M} + 1/6*V_{L} + 2/3*V_32 where ML=32):
    paid_5bit_perfect_csi_ub = max(
        (1.0 / 6.0) * v_by_size[1 << b1][0] + (1.0 / 6.0) * v_by_size[1 << (5 - b1)][0] + (2.0 / 3.0) * v32
        for b1 in range(6)
    )

    best_static_alloc = max(static_allocs.keys(), key=lambda k: static_allocs[k]["train_util"])
    max_static_lb = max(v["train_util"] for v in static_allocs.values())
    max_static_ub = max(v["certified_ub"] for v in static_allocs.values())

    return {
        "v_spectrum": {"V1": v1, "V2": v2, "V4": v4, "V8": v8, "V16": v16, "V32": v32, "V64": v64},
        "prescreen_ub_delta": float(prescreen_ub),
        "perfect_csi_15_ub": float(perfect_csi_15_ub),
        "paid_1bit_csi_5bit_ub": float(paid_5bit_perfect_csi_ub),
        "static_allocations": static_allocs,
        "best_static_alloc": best_static_alloc,
        "max_static_train_lb": float(max_static_lb),
        "max_static_train_ub": float(max_static_ub),
        "zero_header_adaptive": best_zh_model,
        "train_opt_certified_delta_bounds": [
            float(best_zh_u - max_static_ub),
            float(perfect_csi_15_ub - max_static_lb),
        ],
    }


def build_sensor_posterior_model_train(states6_tr: np.ndarray, *, eps_obs: float, w_coarse: float) -> dict[str, Any]:
    """Construct calibrated soft-posterior observation channel P(O|X) and G_o(d) strictly from train prior."""
    counts = np.bincount(states6_tr, minlength=64).astype(np.float64)
    p_x = counts / counts.sum()
    dh = np.abs(ALL64_BITS[:, None, :] - ALL64_BITS[None, :, :]).sum(axis=2)  # (64_x, 64_o)
    like_x_to_o = ((1.0 - eps_obs) ** (6 - dh)) * (eps_obs ** dh) if eps_obs > 0.0 else np.eye(64, dtype=np.float64)
    joint_xo = p_x[:, None] * like_x_to_o
    p_o = joint_xo.sum(axis=0)
    keep = p_o > 1e-15
    obs_active_ids = np.where(keep)[0].tolist()
    p_o_act = p_o[keep]
    pi_ox = (joint_xo[:, keep] / p_o_act[None, :]).T  # (No, 64_x)
    g_mat = np.zeros((len(obs_active_ids), 64), dtype=np.float64)
    for d in range(64):
        du = d >> 5
        pu = pi_ox[:, :32].sum(axis=1) if du == 0 else pi_ox[:, 32:].sum(axis=1)
        g_mat[:, d] = w_coarse * pu + (1.0 - w_coarse) * pi_ox[:, d]
    return {
        "eps_obs": float(eps_obs),
        "w_coarse": float(w_coarse),
        "train_prior_64": p_x.tolist(),
        "active_clinical_states_count": int(np.sum(counts > 0)),
        "obs_active_ids": obs_active_ids,
        "like_x_to_active_o": like_x_to_o[:, keep].tolist(),
        "p_obs_train": p_o_act.tolist(),
        "g_mat_train": g_mat.tolist(),
    }


def eval_patient_risks_analytically(
    states6: np.ndarray,
    like_x_to_o: np.ndarray,
    solved: dict[str, Any],
    *,
    w_coarse: float,
    eta_a: float,
    eta_b: float,
) -> dict[str, np.ndarray]:
    """Exact analytical expectation over P(O|X_i) and channel/prediction states per patient (risk = 1 - utility)."""
    n_obs = like_x_to_o.shape[1]
    # True utility matrix u_true[x, d] for x in 0..63, action d in 0..63
    u_true = np.zeros((64, 64), dtype=np.float64)
    for x in range(64):
        ux = x >> 5
        for d in range(64):
            ud = d >> 5
            u_true[x, d] = (w_coarse if ud == ux else 0.0) + ((1.0 - w_coarse) if d == x else 0.0)

    # Precompute expected utility per true state x in 0..63 for each protocol, then index by states6!
    proto_util_by_x: dict[str, np.ndarray] = {}

    for alloc_name, cb in solved["static_allocations"].items():
        ei, ej = cb["enc_i"], cb["enc_j"]
        ad, bd, cd = cb["a_dec"], cb["b_dec"], cb["c_dec"]
        # Utility for (x, o):
        uo = np.empty((64, n_obs), dtype=np.float64)
        for o in range(n_obs):
            uo[:, o] = (
                (1.0 / 6.0) * u_true[:, ad[ei[o]]]
                + (1.0 / 6.0) * u_true[:, bd[ej[o]]]
                + (2.0 / 3.0) * u_true[:, cd[ei[o]][ej[o]]]
            )
        proto_util_by_x[f"Static_{alloc_name}"] = (like_x_to_o * uo).sum(axis=1)

    zh = solved["zero_header_adaptive"]
    ia, ja, ib, jb = zh["ia"], zh["ja"], zh["ib"], zh["jb"]
    ad, bd, cd = zh["a_dec"], zh["b_dec"], zh["c_dec"]

    def zh_util_by_x(ea: float, eb: float, *, shuffled: bool = False) -> np.ndarray:
        if shuffled:
            # Sender picks Z=A with marginal probability p_za_marg = (1/6)*(1-ea) + (5/6)*eb independent of S!
            p_za_marg = (1.0 / 6.0) * (1.0 - ea) + (5.0 / 6.0) * eb
            p_za_ch2 = p_za_marg
            p_za_oth = p_za_marg
        else:
            p_za_ch2 = 1.0 - ea
            p_za_oth = eb
        wa_ch1 = (1.0 / 6.0) * p_za_oth
        wa_ch2 = (1.0 / 6.0) * p_za_ch2
        wa_bth = (2.0 / 3.0) * p_za_oth
        wb_ch1 = (1.0 / 6.0) * (1.0 - p_za_oth)
        wb_ch2 = (1.0 / 6.0) * (1.0 - p_za_ch2)
        wb_bth = (2.0 / 3.0) * (1.0 - p_za_oth)
        uo = np.empty((64, n_obs), dtype=np.float64)
        for o in range(n_obs):
            uo[:, o] = (
                wa_ch1 * u_true[:, ad[ia[o]]]
                + wa_ch2 * u_true[:, bd[ja[o]]]
                + wa_bth * u_true[:, cd[ia[o]][ja[o]]]
                + wb_ch1 * u_true[:, ad[ib[o]]]
                + wb_ch2 * u_true[:, bd[jb[o]]]
                + wb_bth * u_true[:, cd[ib[o]][jb[o]]]
            )
        return (like_x_to_o * uo).sum(axis=1)

    proto_util_by_x["ZeroHeader_Adaptive"] = zh_util_by_x(eta_a, eta_b, shuffled=False)
    proto_util_by_x["ZeroHeader_ShuffledPred"] = zh_util_by_x(eta_a, eta_b, shuffled=True)

    # Convert utilities to risks (loss = 1.0 - utility in [0, 1]) so lower risk = better across all R8 stats helpers!
    return {k: 1.0 - v[states6] for k, v in proto_util_by_x.items()}


def run_dev() -> None:
    t0 = time.time()
    out_dir = REPO_ROOT / OUT_DIR_REL
    out_dir.mkdir(parents=True, exist_ok=True)

    uni_check = verify_uniform64_theory()

    ptb_dev_path = REPO_ROOT / "rounds/round8/manifests/ptbxl_dev.json"
    ptb_dev = json.loads(ptb_dev_path.read_text(encoding="utf-8"))

    tr_bits = np.array([r["triage6_bits"] for r in ptb_dev["train"]], dtype=np.int32)
    va_bits = np.array([r["triage6_bits"] for r in ptb_dev["val"]], dtype=np.int32)
    tr_states = (tr_bits * (1 << np.arange(5, -1, -1))[None, :]).sum(axis=1)
    va_states = (va_bits * (1 << np.arange(5, -1, -1))[None, :]).sum(axis=1)
    va_ids = [r["source_id"] for r in ptb_dev["val"]]
    va_min = np.array([int(r["subgroup_age_ge65"]) == 1 for r in ptb_dev["val"]], dtype=bool)

    w_primary = 0.80
    eta_a_pri, eta_b_pri = 0.10, 0.10
    eps_pri = 0.05

    # 1. Primary CalibratedSensorTrack (eps_obs = 0.05, 64 active observation posteriors)
    sens_ch = build_sensor_posterior_model_train(tr_states, eps_obs=eps_pri, w_coarse=w_primary)
    sens_solved = solve_static_and_zero_header_on_posteriors(
        np.asarray(sens_ch["p_obs_train"]),
        np.asarray(sens_ch["g_mat_train"]),
        eta_a=eta_a_pri,
        eta_b=eta_b_pri,
        seed=830001,
    )
    va_risks_sens = eval_patient_risks_analytically(
        va_states,
        np.asarray(sens_ch["like_x_to_active_o"]),
        sens_solved,
        w_coarse=w_primary,
        eta_a=eta_a_pri,
        eta_b=eta_b_pri,
    )
    static_comp_sens = {k: v for k, v in va_risks_sens.items() if k.startswith("Static_")}
    paired_sens = protocol_level_paired_diffs_r8(static_comp_sens, va_risks_sens["ZeroHeader_Adaptive"])
    boot_sens = paired_bootstrap_r8(paired_sens["paired_diffs"], seed=830002, num_boot=10000)
    # Also compute 97.5% one-sided LCB (95% CI low is already 2.5th percentile = 97.5% one-sided LCB; for m=2 Holm with EXP-R8-01 we also compute 98.75% one-sided = 97.5% two-sided quantile!)
    rng_h = np.random.Generator(np.random.PCG64(830002))
    n_va = len(va_states)
    b_means = np.array([paired_sens["paired_diffs"][rng_h.integers(0, n_va, size=n_va)].mean() for _ in range(10000)])
    ci975_holm_low = float(np.quantile(b_means, 0.0125, method="linear"))
    sf_sens_0 = exact_weighted_signflip_test_r8(paired_sens["paired_diffs"], delta=0.0)
    shuf_deg_sens = float((va_risks_sens["ZeroHeader_ShuffledPred"] - va_risks_sens["ZeroHeader_Adaptive"]).mean())

    # 2. HardSourceTrack (eps_obs = 0.0, 21 active clinical states <= 32!)
    hard_ch = build_sensor_posterior_model_train(tr_states, eps_obs=0.0, w_coarse=w_primary)
    hard_solved = solve_static_and_zero_header_on_posteriors(
        np.asarray(hard_ch["p_obs_train"]),
        np.asarray(hard_ch["g_mat_train"]),
        eta_a=eta_a_pri,
        eta_b=eta_b_pri,
        seed=830011,
    )
    va_risks_hard = eval_patient_risks_analytically(
        va_states,
        np.asarray(hard_ch["like_x_to_active_o"]),
        hard_solved,
        w_coarse=w_primary,
        eta_a=eta_a_pri,
        eta_b=eta_b_pri,
    )
    paired_hard = protocol_level_paired_diffs_r8(
        {k: v for k, v in va_risks_hard.items() if k.startswith("Static_")},
        va_risks_hard["ZeroHeader_Adaptive"],
    )

    # 3. IntakeOnlyTrack (80 target-shielded demographic/intake observation cells)
    tr_intake = np.array([r["obs_intake_code"] for r in ptb_dev["train"]], dtype=int)
    va_intake = np.array([r["obs_intake_code"] for r in ptb_dev["val"]], dtype=int)
    uo_int, inv_int, cnt_int = np.unique(tr_intake, return_inverse=True, return_counts=True)
    po_int = cnt_int.astype(np.float64) / cnt_int.sum()
    g_int = np.zeros((len(uo_int), 64), dtype=np.float64)
    for oi in range(len(uo_int)):
        m = inv_int == oi
        pi = (np.bincount(tr_states[m], minlength=64) + 1e-3) / (m.sum() + 64e-3)
        for d in range(64):
            du = d >> 5
            pu = pi[:32].sum() if du == 0 else pi[32:].sum()
            g_int[oi, d] = w_primary * pu + (1.0 - w_primary) * pi[d]
    intake_solved = solve_static_and_zero_header_on_posteriors(po_int, g_int, eta_a=eta_a_pri, eta_b=eta_b_pri, seed=830021)
    # Evaluate intake directly on val intake codes
    int_map = {int(c): i for i, c in enumerate(uo_int)}
    u_true64 = np.array(
        [[(w_primary if (d >> 5) == (x >> 5) else 0.0) + ((1.0 - w_primary) if d == x else 0.0) for d in range(64)] for x in range(64)]
    )
    va_o_idx = np.array([int_map.get(int(c), 0) for c in va_intake], dtype=int)
    zh_i = intake_solved["zero_header_adaptive"]
    st_i = intake_solved["static_allocations"][intake_solved["best_static_alloc"]]
    u_st_va_i = np.array(
        [
            (1.0 / 6.0) * u_true64[va_states[k], st_i["a_dec"][st_i["enc_i"][va_o_idx[k]]]]
            + (1.0 / 6.0) * u_true64[va_states[k], st_i["b_dec"][st_i["enc_j"][va_o_idx[k]]]]
            + (2.0 / 3.0) * u_true64[va_states[k], st_i["c_dec"][st_i["enc_i"][va_o_idx[k]]][st_i["enc_j"][va_o_idx[k]]]]
            for k in range(n_va)
        ]
    )
    u_zh_va_i = np.array(
        [
            (1.0 / 6.0) * eta_b_pri * u_true64[va_states[k], zh_i["a_dec"][zh_i["ia"][va_o_idx[k]]]]
            + (1.0 / 6.0) * (1.0 - eta_a_pri) * u_true64[va_states[k], zh_i["b_dec"][zh_i["ja"][va_o_idx[k]]]]
            + (2.0 / 3.0) * eta_b_pri * u_true64[va_states[k], zh_i["c_dec"][zh_i["ia"][va_o_idx[k]]][zh_i["ja"][va_o_idx[k]]]]
            + (1.0 / 6.0) * (1.0 - eta_b_pri) * u_true64[va_states[k], zh_i["a_dec"][zh_i["ib"][va_o_idx[k]]]]
            + (1.0 / 6.0) * eta_a_pri * u_true64[va_states[k], zh_i["b_dec"][zh_i["jb"][va_o_idx[k]]]]
            + (2.0 / 3.0) * (1.0 - eta_b_pri) * u_true64[va_states[k], zh_i["c_dec"][zh_i["ib"][va_o_idx[k]]][zh_i["jb"][va_o_idx[k]]]]
            for k in range(n_va)
        ]
    )

    # 4. Asymmetric prediction error sweep on primary CalibratedSensorTrack
    asym_sweep = {}
    for nm, (ea, eb) in [("sym_010_010", (0.10, 0.10)), ("asym_030_000", (0.30, 0.00)), ("asym_000_015", (0.00, 0.15)), ("sym_025_025", (0.25, 0.25)), ("sym_040_040", (0.40, 0.40))]:
        rv_a = eval_patient_risks_analytically(
            va_states, np.asarray(sens_ch["like_x_to_active_o"]), sens_solved, w_coarse=w_primary, eta_a=ea, eta_b=eb
        )
        pr_a = protocol_level_paired_diffs_r8({k: v for k, v in rv_a.items() if k.startswith("Static_")}, rv_a["ZeroHeader_Adaptive"])
        asym_sweep[nm] = {"eta_A": ea, "eta_B": eb, "val_delta_csi_pp": pr_a["protocol_delta_mean"] * 100.0}

    # 5. Mandatory (#3) Subgroup & Mixture CVaR_0.90 safety audit
    safety_sens = subgroup_and_mixture_cvar_safety_audit_r8(
        static_protocols=static_comp_sens,
        adaptive_protocols={
            "ZeroHeader_Adaptive": va_risks_sens["ZeroHeader_Adaptive"],
            "ZeroHeader_ShuffledPred": va_risks_sens["ZeroHeader_ShuffledPred"],
        },
        is_minority=va_min,
        proposed_name="ZeroHeader_Adaptive",
        reference_static_name=paired_sens["best_competitor_name"],
    )

    csv_rows = []
    for i, sid in enumerate(va_ids):
        csv_rows.append(
            {
                "source_id": sid,
                "is_minority_age_ge65": int(va_min[i]),
                "triage6_state": int(va_states[i]),
                "risk_static_0_6": float(va_risks_sens["Static_(0,6)"][i]),
                "risk_static_1_5": float(va_risks_sens["Static_(1,5)"][i]),
                "risk_static_2_4": float(va_risks_sens["Static_(2,4)"][i]),
                "risk_static_3_3": float(va_risks_sens["Static_(3,3)"][i]),
                "risk_zero_header_adaptive": float(va_risks_sens["ZeroHeader_Adaptive"][i]),
                "risk_zero_header_shuffled": float(va_risks_sens["ZeroHeader_ShuffledPred"][i]),
                "paired_delta_csi_primary": float(paired_sens["paired_diffs"][i]),
                "hard_risk_best_static": float(va_risks_hard[paired_hard["best_competitor_name"]][i]),
                "hard_risk_zero_header_adaptive": float(va_risks_hard["ZeroHeader_Adaptive"][i]),
            }
        )
    csv_sha = write_lossless_csv_r8(out_dir / "per_source_metrics_dev.csv", csv_rows)

    opt_cert_lb_train = float(sens_solved["train_opt_certified_delta_bounds"][0])
    gates = {
        "g1_uniform64_identities_exact": bool(uni_check["passed"]),
        "g2_prescreen_ub_ge_0010": bool(sens_solved["prescreen_ub_delta"] >= 0.010),
        "g3_opt_certified_delta_ge_0010": bool(
            paired_sens["protocol_delta_mean"] >= 0.010 and opt_cert_lb_train >= 0.010
        ),
        "g4_holm_ci975_low_gt_0010": bool(
            ci975_holm_low > 0.010 and sf_sens_0["p_exact_one_sided"] < 0.0125
        ),
        "g5_shuffled_pred_degrades": bool(shuf_deg_sens >= 0.005),
    }
    holdout_eligible = all(gates[k] for k in REQUIRED_GATE_KEYS)

    frozen_payload = {
        "experiment_id": EXP_ID,
        "w_coarse": w_primary,
        "eta_A": eta_a_pri,
        "eta_B": eta_b_pri,
        "eps_obs": eps_pri,
        "bootstrap_seed": 830002,
        "sensor_channel": sens_ch,
        "sensor_track_model": sens_solved,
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
        "uniform64_theory_verification": uni_check,
        "primary_calibrated_sensor_track_eps005": {
            "active_clinical_states_in_ptbxl": sens_ch["active_clinical_states_count"],
            "n_active_observation_posteriors": len(sens_ch["obs_active_ids"]),
            "prescreen_ub_delta_pp": sens_solved["prescreen_ub_delta"] * 100.0,
            "train_v_spectrum": sens_solved["v_spectrum"],
            "train_static_allocations_utility": {
                k: {"train_lb": v["train_util"], "certified_ub": v["certified_ub"], "gap": v["certified_gap"]}
                for k, v in sens_solved["static_allocations"].items()
            },
            "train_zero_header_utility": sens_solved["zero_header_adaptive"]["train_util"],
            "train_paid_1bit_csi_5bit_ub": sens_solved["paid_1bit_csi_5bit_ub"],
            "train_opt_certified_delta_bounds_pp": [x * 100.0 for x in sens_solved["train_opt_certified_delta_bounds"]],
            "val_best_static_competitor": paired_sens["best_competitor_name"],
            "val_competitor_risk_means": paired_sens["competitor_means"],
            "val_zero_header_risk_mean": paired_sens["proposed_mean"],
            "val_delta_csi_pp": paired_sens["protocol_delta_mean"] * 100.0,
            "val_shuffled_degradation_pp": shuf_deg_sens * 100.0,
            "val_holm_ci975_low_pp": ci975_holm_low * 100.0,
            "bootstrap": boot_sens,
            "signflip_delta0": sf_sens_0,
        },
        "hard_source_track_eps000_ontology_sparsity_collapse": {
            "active_clinical_states": hard_ch["active_clinical_states_count"],
            "prescreen_ub_delta_pp": hard_solved["prescreen_ub_delta"] * 100.0,
            "train_static_allocations_utility": {
                k: {"train_lb": v["train_util"], "certified_ub": v["certified_ub"], "gap": v["certified_gap"]}
                for k, v in hard_solved["static_allocations"].items()
            },
            "train_zero_header_utility": hard_solved["zero_header_adaptive"]["train_util"],
            "val_best_static_competitor": paired_hard["best_competitor_name"],
            "val_delta_csi_pp": paired_hard["protocol_delta_mean"] * 100.0,
        },
        "intake_only_track_80_cells": {
            "prescreen_ub_delta_pp": intake_solved["prescreen_ub_delta"] * 100.0,
            "best_static_alloc": intake_solved["best_static_alloc"],
            "val_best_static_utility": float(u_st_va_i.mean()),
            "val_zero_header_utility": float(u_zh_va_i.mean()),
            "val_delta_csi_pp": float((u_zh_va_i.mean() - u_st_va_i.mean()) * 100.0),
        },
        "asymmetric_prediction_error_sweep": asym_sweep,
        "subgroup_and_cvar90_safety_audit": safety_sens,
        "provenance": {
            "ptbxl_dev_manifest_sha256": sha256_file(ptb_dev_path),
            "primary_dev_csv_sha256": csv_sha,
            "frozen_params_sha256": frozen_sha,
        },
    }
    (out_dir / "summary_dev.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"experiment_id": EXP_ID, "holdout_eligible": holdout_eligible, "gates": gates, "val_delta_csi_pp": paired_sens["protocol_delta_mean"] * 100.0}, indent=2))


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
        "experiments/exp_r8_03_hierarchical_zero_header_csi/run_exp_r8_03.py",
        f"{OUT_DIR_REL}/summary_dev.json",
        f"{OUT_DIR_REL}/per_source_metrics_dev.csv",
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
            "primary_dev_csv_sha256": out_dir / "per_source_metrics_dev.csv",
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
    ho_bits = np.array([r["triage6_bits"] for r in ho_data["confirm_holdout"]], dtype=np.int32)
    ho_states = (ho_bits * (1 << np.arange(5, -1, -1))[None, :]).sum(axis=1)
    ho_ids = [r["source_id"] for r in ho_data["confirm_holdout"]]
    ho_min = np.array([int(r["subgroup_age_ge65"]) == 1 for r in ho_data["confirm_holdout"]], dtype=bool)

    ho_risks = eval_patient_risks_analytically(
        ho_states,
        np.asarray(frozen["sensor_channel"]["like_x_to_active_o"]),
        frozen["sensor_track_model"],
        w_coarse=float(frozen["w_coarse"]),
        eta_a=float(frozen["eta_A"]),
        eta_b=float(frozen["eta_B"]),
    )
    static_ho = {k: v for k, v in ho_risks.items() if k.startswith("Static_")}
    paired_ho = protocol_level_paired_diffs_r8(static_ho, ho_risks["ZeroHeader_Adaptive"])
    boot_ho = paired_bootstrap_r8(paired_ho["paired_diffs"], seed=int(frozen["bootstrap_seed"]), num_boot=10000)
    sf_ho = exact_weighted_signflip_test_r8(paired_ho["paired_diffs"], delta=0.0)

    rows = []
    for i, sid in enumerate(ho_ids):
        rows.append(
            {
                "source_id": sid,
                "is_minority_age_ge65": int(ho_min[i]),
                "triage6_state": int(ho_states[i]),
                "risk_static_0_6": float(ho_risks["Static_(0,6)"][i]),
                "risk_static_1_5": float(ho_risks["Static_(1,5)"][i]),
                "risk_static_2_4": float(ho_risks["Static_(2,4)"][i]),
                "risk_static_3_3": float(ho_risks["Static_(3,3)"][i]),
                "risk_zero_header_adaptive": float(ho_risks["ZeroHeader_Adaptive"][i]),
                "risk_zero_header_shuffled": float(ho_risks["ZeroHeader_ShuffledPred"][i]),
                "paired_delta_csi_primary": float(paired_ho["paired_diffs"][i]),
            }
        )
    ho_csv_sha = write_lossless_csv_r8(out_dir / "per_source_metrics_confirm_holdout.csv", rows)
    out_sum = {
        "experiment_id": EXP_ID,
        "mode": "confirm_holdout",
        "gate_info": gate_info,
        "n_confirm_patients": int(ho_states.shape[0]),
        "best_static_competitor": paired_ho["best_competitor_name"],
        "competitor_means": paired_ho["competitor_means"],
        "zero_header_mean": paired_ho["proposed_mean"],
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
