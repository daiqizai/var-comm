#!/usr/bin/env python3
"""
EXP-R4-03 (Pre-Registered Round 4 E3 / Candidate #1):
Causal Finite-ACK Feedback Net Value Under Equal Two-Way Bit Budget Opportunity Cost,
Markov Channel Dwell-Time Phase Diagram, and Iso-Delivery-Rate Correlation Separation.

Strictly implements R4_adversarial_review.md Section 3 (#1) & Section 4.4:
  1) Experiment A (Blackwell-ordered W vs G under 2-state Markov switching P(S_{t+1} != S_t) = 1/L):
     - Pre-registered grid: m in {1, 2, 5, 10, 20, inf}, B_blk in {1..32}, L in {2, 4, 8, 16, 25, 32, 50, 64, 128, 256},
       reverse-to-forward bit exchange rate lambda_ex in {1.0 (primary), 0.0, 0.5, 2.0}.
     - Pre-registered primary operating point: (m = 5, B_blk = 8, L = 50, lambda_ex = 1.0).
     - Five mandatory baselines:
       * F0: Global optimal fixed [1,1] continuous-posterior table (65,536 tables)
       * F1: Equal-budget (2B + 1 bits/block) fixed strategy upgrading 1 predetermined sample/block to optimal [2,1]
       * F2: Equal-budget (2B + 1 bits/block) optimal predetermined integer bit upgrade across {[2,1], [1,2], [2,0], [0,2]}
       * A0: Free oracle current-state upper bound (no feedback deduction, perfect instantaneous state)
       * A1: Causal history-only 1-bit/block mode feedback using block-horizon predictive risk minimization bar_q_{t,B},
             paying exact forward opportunity cost lambda_ex * Delta_up / B_blk!
       * Plus Time-Shuffled History Negative Control (verifying temporal predictability requirement).
     - Computes BOTH closed-form analytical Markov expectations AND paired causal HMM filter replay, plus pre-registered
       measure profitable area A_+(V_net > 0) and A_+(V_net > +0.30 pp) over B in {1..32} x log-uniform L in [2, 256].
  2) Experiment B (Iso-Delivery-Rate Correlation Family P_rho at fixed marginal delivery bar_p = 0.50):
     - Separately tests whether pure packet-arrival correlation rho in [-0.60, +0.80] without any mean delivery-rate change
       independently induces representation switching and positive V_adapt!
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

WT_ROOT = Path(__file__).resolve().parents[2]
if str(WT_ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(WT_ROOT / "experiments"))
if str(WT_ROOT / "experiments" / "EXP-R3-01-blackwell-granularity") not in sys.path:
    sys.path.insert(0, str(WT_ROOT / "experiments" / "EXP-R3-01-blackwell-granularity"))
if str(WT_ROOT / "experiments" / "EXP-R4-01-cross-person-transfer") not in sys.path:
    sys.path.insert(0, str(WT_ROOT / "experiments" / "EXP-R4-01-cross-person-transfer"))
if str(WT_ROOT / "experiments" / "EXP-R4-02-alphabet-compatibility") not in sys.path:
    sys.path.insert(0, str(WT_ROOT / "experiments" / "EXP-R4-02-alphabet-compatibility"))

import common_stats  # noqa: E402
from run_exp_r3_01 import (  # noqa: E402
    ALL_256_QUADS,
    LOSS_MAT_4X4,
    eval_cont4_spec_per_sample,
    file_sha256,
    fit_cont4_global_65536_tables_torch,
    json_dumps,
)
from run_exp_r4_01 import person_cluster_bootstrap_ci  # noqa: E402
from run_exp_r4_02 import eval_alphabet_spec_per_sample, fit_exact_alphabet_tables_gpu  # noqa: E402

M_WINDOWS = [1, 2, 5, 10, 20, "inf"]
B_GRID = list(range(1, 33))
L_GRID = [2, 4, 8, 16, 25, 32, 50, 64, 128, 256]
LAMBDA_GRID = [1.0, 0.0, 0.5, 2.0]


def exact_wg_markov_mode_accuracy(m_win: int | str, B_blk: int, L_dwell: float, thresh_qG: float) -> tuple[float, float]:
    """Exact closed-form Markov mode-selection probabilities for symmetric 2-state Markov chain (W <-> G) with P(switch)=1/L!
    Returns (p_pickG_given_future_W, p_pickW_given_future_G) averaged over the B_blk future samples j=1..B_blk!
    Note: Under W=(2/3,0,0,1/3) and G=(0,1/3,1/3,1/3), at each past step:
      - With prob 1/3, mask is '11' (equal likelihood 1/3 under W and G -> carries belief forward by 1 step).
      - With prob 2/3, mask is '00' (reveals S_{t-k}=W with prob 1) or '10/01' (reveals S_{t-k}=G with prob 1)!
    Thus the most recent informative observation occurred at lag k in {0, 1, ..., m-1} with geometric weight (2/3)*(1/3)^k,
    or no informative observation occurred in m steps with prob (1/3)^m (posterior q_t = 0.5)!
    """
    a = 1.0 - 2.0 / float(L_dwell)
    h_B = sum(a ** j for j in range(1, B_blk + 1)) / float(B_blk)

    # Accumulate P(pick_W, S_{t+j}=G) and P(pick_G, S_{t+j}=W) over lag distribution
    # Note: if lag k revealed S_{t-k} = s_rev in {W, G}:
    #   q_t(G | S_{t-k}=G) = 0.5 + 0.5 * a^k,  bar_q(G) = 0.5 + 0.5 * a^k * h_B
    #   q_t(G | S_{t-k}=W) = 0.5 - 0.5 * a^k,  bar_q(G) = 0.5 - 0.5 * a^k * h_B
    #   And conditional on S_{t-k} = G, average prob that future block is G is bar_q_G = 0.5 + 0.5 * a^k * h_B (and W is 1 - bar_q_G)!
    p_mis_G_given_W = 0.0  # alpha = P(hat_s = G | true future = W)
    p_mis_W_given_G = 0.0  # beta  = P(hat_s = W | true future = G)

    max_k = 250 if m_win == "inf" else int(m_win)
    rem_prob = 1.0
    for k in range(max_k):
        wk = (2.0 / 3.0) * ((1.0 / 3.0) ** k)
        rem_prob -= wk
        # Case 1: lag k revealed S_{t-k} = W (happens with marginal prob 0.5)
        bar_q_if_W = 0.5 - 0.5 * (a ** k) * h_B
        pick_W_if_W = (bar_q_if_W < thresh_qG)
        # Under S_{t-k}=W (prior 0.5): future block has P(future=W | S_{t-k}=W) = 1 - bar_q_if_W, P(future=G | S_{t-k}=W) = bar_q_if_W
        # Divide by marginal P(future=W)=0.5 -> conditional contribution has factor 1.0!
        if pick_W_if_W:
            p_mis_W_given_G += wk * bar_q_if_W
        else:
            p_mis_G_given_W += wk * (1.0 - bar_q_if_W)

        # Case 2: lag k revealed S_{t-k} = G (happens with marginal prob 0.5)
        bar_q_if_G = 0.5 + 0.5 * (a ** k) * h_B
        pick_W_if_G = (bar_q_if_G < thresh_qG)
        if pick_W_if_G:
            p_mis_W_given_G += wk * bar_q_if_G
        else:
            p_mis_G_given_W += wk * (1.0 - bar_q_if_G)

    if rem_prob > 1e-15:
        # Uninformative all-'11' window: q_t = 0.5 -> bar_q = 0.5; future W and G each have prob 0.5
        pick_W_tie = (0.5 < thresh_qG)
        if pick_W_tie:
            p_mis_W_given_G += rem_prob
        else:
            p_mis_G_given_W += rem_prob

    return float(p_mis_G_given_W), float(p_mis_W_given_G)


def simulate_paired_hmm_replay(
    m_win: int | str,
    B_blk: int,
    L_dwell: float,
    thresh_qG: float,
    n_blocks: int = 12000,
    shuffle_history: bool = False,
    seed: int = 202612283,
) -> tuple[float, float]:
    """Paired causal recursive HMM forward-filter trajectory replay (verifies exact analytical formula & tests time-shuffled negative control!)."""
    rng = np.random.default_rng(seed)
    T_tot = (n_blocks + 5) * B_blk
    p_sw = 1.0 / float(L_dwell)
    a = 1.0 - 2.0 * p_sw

    states = np.zeros(T_tot, dtype=np.int32)  # 0 = W, 1 = G
    states[0] = int(rng.integers(0, 2))
    flips = rng.random(T_tot) < p_sw
    for t in range(1, T_tot):
        states[t] = states[t - 1] ^ int(flips[t])

    # Generate paired arrival masks: 0='00', 1='single(10/01)', 2='11'
    u_draw = rng.random(T_tot)
    masks = np.where(
        states == 0,
        np.where(u_draw < 2.0 / 3.0, 0, 2),
        np.where(u_draw < 2.0 / 3.0, 1, 2),
    )
    obs_masks = rng.permutation(masks) if shuffle_history else masks

    h_B = sum(a ** j for j in range(1, B_blk + 1)) / float(B_blk)
    # Forward recursive belief q_G[t] = P(S_t = G | obs_masks[0..t]) for m_win == 'inf'
    q_rec = np.full(T_tot, 0.5, dtype=np.float64)
    q_prior = 0.5
    for t in range(T_tot):
        if t > 0:
            q_prior = (1.0 - p_sw) * q_rec[t - 1] + p_sw * (1.0 - q_rec[t - 1])
        m_obs = int(obs_masks[t])
        if m_obs == 0:
            q_rec[t] = 0.0
        elif m_obs == 1:
            q_rec[t] = 1.0
        else:
            q_rec[t] = q_prior

    mis_G_on_W = 0
    tot_W = 0
    mis_W_on_G = 0
    tot_G = 0
    start_blk = 4
    for blk in range(start_blk, start_blk + n_blocks):
        t_end = blk * B_blk - 1  # last observed sample BEFORE current block starts!
        if m_win == "inf":
            qt = q_rec[t_end]
        else:
            mw = int(m_win)
            q_cur = 0.5
            for tau in range(max(0, t_end - mw + 1), t_end + 1):
                if tau > max(0, t_end - mw + 1):
                    q_cur = (1.0 - p_sw) * q_cur + p_sw * (1.0 - q_cur)
                mo = int(obs_masks[tau])
                if mo == 0:
                    q_cur = 0.0
                elif mo == 1:
                    q_cur = 1.0
            qt = q_cur
        bar_q = 0.5 + (qt - 0.5) * h_B
        pick_G = int(bar_q >= thresh_qG)
        blk_states = states[t_end + 1 : t_end + 1 + B_blk]
        n_g = int(blk_states.sum())
        n_w = B_blk - n_g
        tot_W += n_w
        tot_G += n_g
        if pick_G == 1:
            mis_G_on_W += n_w
        else:
            mis_W_on_G += n_g

    return mis_G_on_W / max(tot_W, 1), mis_W_on_G / max(tot_G, 1)


def fit_and_eval_iso_delivery_rho(
    q4_tr: np.ndarray,
    s_tr: np.ndarray,
    q4_va: np.ndarray,
    s_va: np.ndarray,
    rho_low: float,
    rho_high: float,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Experiment B: Strictly equal marginal delivery bar_p = 0.50 across ALL rho!
    P_rho = (p00, p10, p01, p11) = (0.25*(1+rho), 0.25*(1-rho), 0.25*(1-rho), 0.25*(1+rho)).
    Exhaustively optimizes 65,536 continuous receiver action tables for rho_low, rho_high, and 0.5*(P_low + P_high)!
    """
    N_tr = len(s_tr)
    E_tr = q4_tr @ LOSS_MAT_4X4
    T_tr = LOSS_MAT_4X4[s_tr]
    tot_s = np.bincount(s_tr, minlength=4).astype(np.float64)
    act_empty = int(np.argmin(tot_s @ LOSS_MAT_4X4))
    r_emp_tr = float((tot_s @ LOSS_MAT_4X4)[act_empty] / N_tr)

    EC_T = torch.tensor(E_tr.T, dtype=torch.float64, device=device)
    L_T = torch.tensor(LOSS_MAT_4X4.T, dtype=torch.float64, device=device)
    s_tr_t = torch.tensor(s_tr, dtype=torch.long, device=device).unsqueeze(0)
    quads_t = torch.tensor(ALL_256_QUADS, dtype=torch.long, device=device)
    EC_c = EC_T[quads_t].unsqueeze(0)  # [1, 256, 4, N]
    L_c = L_T[quads_t].unsqueeze(0)    # [1, 256, 4, 4_s]

    def _solve_for_probs(p00: float, ps: float, p11: float) -> dict:
        best_r = 1e9
        best_win = None
        chunk_s = 64 if device.type == "cuda" else 16
        for s_st in range(0, 256, chunk_s):
            s_en = min(s_st + chunk_s, 256)
            sq = quads_t[s_st:s_en]
            es = torch.stack([
                EC_T[sq[:, 0]] + EC_T[sq[:, 2]],
                EC_T[sq[:, 0]] + EC_T[sq[:, 3]],
                EC_T[sq[:, 1]] + EC_T[sq[:, 2]],
                EC_T[sq[:, 1]] + EC_T[sq[:, 3]],
            ], dim=1).unsqueeze(1)
            Ls = torch.stack([
                L_T[sq[:, 0]] + L_T[sq[:, 2]],
                L_T[sq[:, 0]] + L_T[sq[:, 3]],
                L_T[sq[:, 1]] + L_T[sq[:, 2]],
                L_T[sq[:, 1]] + L_T[sq[:, 3]],
            ], dim=1).unsqueeze(1)

            ecost = p11 * EC_c + ps * es  # [S, 256, 4, N]
            bv = ecost[:, :, 0, :]
            mp = torch.zeros_like(bv, dtype=torch.long)
            for j in range(1, 4):
                vj = ecost[:, :, j, :]
                mk = vj < bv
                bv = torch.where(mk, vj, bv)
                mp = torch.where(mk, j, mp)

            S_cur = sq.shape[0]
            L_flat = (p11 * L_c + ps * Ls).reshape(S_cur * 256, 16)
            mp_flat = mp.reshape(S_cur * 256, N_tr)
            r_vec = torch.gather(L_flat, dim=1, index=(mp_flat << 2) + s_tr_t).mean(dim=1) + p00 * r_emp_tr
            mr, _ = torch.min(r_vec, dim=0)
            mf = float(mr.item())
            if mf < best_r - 1e-12:
                r_np = r_vec.cpu().numpy()
                loc = int(np.flatnonzero(r_np <= mf + 1e-12)[0])
                best_r = float(r_np[loc])
                best_win = (s_st + loc // 256, loc % 256)
        assert best_win is not None
        si, qi = best_win
        a0, a1, b0, b1 = [int(x) for x in ALL_256_QUADS[si]]
        c4 = [int(x) for x in ALL_256_QUADS[qi]]
        return {"p00": p00, "ps": ps, "p11": p11, "act_empty": act_empty, "a": [a0, a1], "b": [b0, b1], "c": c4}

    def _eval_rho_spec(spec: dict, rho_true: float) -> np.ndarray:
        p11_t = 0.25 * (1.0 + rho_true)
        ps_t = 0.25 * (1.0 - rho_true)
        p00_t = 0.25 * (1.0 + rho_true)
        E_va = q4_va @ LOSS_MAT_4X4
        T_va = 100.0 * LOSS_MAT_4X4[s_va]
        c4, a2, b2 = spec["c"], spec["a"], spec["b"]
        mc = np.zeros((len(s_va), 4), dtype=np.float64)
        for m in range(4):
            mc[:, m] = spec["p11"] * E_va[:, c4[m]] + spec["ps"] * (E_va[:, a2[(m >> 1) & 1]] + E_va[:, b2[m & 1]])
        mp = np.argmin(mc, axis=1)
        r00 = T_va[:, int(spec["act_empty"])]
        r11 = T_va[np.arange(len(s_va)), np.asarray(c4)[mp]]
        r10 = T_va[np.arange(len(s_va)), np.asarray(a2)[(mp >> 1) & 1]]
        r01 = T_va[np.arange(len(s_va)), np.asarray(b2)[mp & 1]]
        return p00_t * r00 + ps_t * (r10 + r01) + p11_t * r11

    p11_l, ps_l = 0.25 * (1.0 + rho_low), 0.25 * (1.0 - rho_low)
    p11_h, ps_h = 0.25 * (1.0 + rho_high), 0.25 * (1.0 - rho_high)
    sp_l = _solve_for_probs(p11_l, ps_l, p11_l)
    sp_h = _solve_for_probs(p11_h, ps_h, p11_h)
    sp_f = _solve_for_probs(0.5 * (p11_l + p11_h), 0.5 * (ps_l + ps_h), 0.5 * (p11_l + p11_h))

    fix_pool = 0.5 * (_eval_rho_spec(sp_f, rho_low) + _eval_rho_spec(sp_f, rho_high))
    ada_pool = 0.5 * (_eval_rho_spec(sp_l, rho_low) + _eval_rho_spec(sp_h, rho_high))
    return fix_pool, ada_pool


def evaluate_feedback_cost_on_modality(
    mod_tag: str,
    q4_oof: np.ndarray,
    s_true: np.ndarray,
    folds: np.ndarray,
    person_ids: list[str],
    source_ids: list[str],
    inner_by_fold: dict[int, tuple[np.ndarray, np.ndarray]],
    device: torch.device,
) -> tuple[dict, list[dict]]:
    N = len(s_true)
    rows = [{"modality": mod_tag, "source_id": source_ids[i], "person_id": person_ids[i], "fold": int(folds[i])} for i in range(N)]
    fold_thresh_qG = {}

    for f_id in range(5):
        va_idx = np.flatnonzero(folds == f_id)
        q4_in, s_in = inner_by_fold[f_id]
        q4_va, s_va = q4_oof[va_idx], s_true[va_idx]

        # Fit [1,1] = (2,2) tables AND equal-budget 1-bit upgrade candidates {[2,1]=(4,2), [1,2]=(2,4), [2,0]=(4,1), [0,2]=(1,4)} strictly in-fold!
        cf_22 = fit_cont4_global_65536_tables_torch(q4_in, s_in, device)
        up_42 = fit_exact_alphabet_tables_gpu(q4_in, s_in, 4, 2, device)["best_fixed"]
        up_24 = fit_exact_alphabet_tables_gpu(q4_in, s_in, 2, 4, device)["best_fixed"]
        up_41 = fit_exact_alphabet_tables_gpu(q4_in, s_in, 4, 1, device)["best_fixed"]
        up_14 = fit_exact_alphabet_tables_gpu(q4_in, s_in, 1, 4, device)["best_fixed"]
        best_f2_up = min([up_42, up_24, up_41, up_14], key=lambda sp: sp["train_risk"])

        # Training-fold empirical mismatch penalties Delta_W and Delta_G for optimal Bayesian block-mode threshold!
        rw_w_in, _, _, _ = eval_cont4_spec_per_sample(q4_in, s_in, cf_22["W_by_k"]["4"], "W")
        rw_g_in, _, _, _ = eval_cont4_spec_per_sample(q4_in, s_in, cf_22["G_by_k"]["4"], "W")
        rg_g_in, _, _, _ = eval_cont4_spec_per_sample(q4_in, s_in, cf_22["G_by_k"]["4"], "G")
        rg_w_in, _, _, _ = eval_cont4_spec_per_sample(q4_in, s_in, cf_22["W_by_k"]["4"], "G")
        dW_tr = max(float((rw_g_in - rw_w_in).mean()), 1e-6)
        dG_tr = max(float((rg_w_in - rg_g_in).mean()), 1e-6)
        fold_thresh_qG[f_id] = dW_tr / (dW_tr + dG_tr)

        # Out-of-fold per-sample risks under true/mismatched modes and F1/F2 upgraded packets!
        rw_f0, _, _, _ = eval_cont4_spec_per_sample(q4_va, s_va, cf_22["best_fixed"], "W")
        rg_f0, _, _, _ = eval_cont4_spec_per_sample(q4_va, s_va, cf_22["best_fixed"], "G")
        rw_eW, _, _, _ = eval_cont4_spec_per_sample(q4_va, s_va, cf_22["W_by_k"]["4"], "W")
        rw_eG, _, _, _ = eval_cont4_spec_per_sample(q4_va, s_va, cf_22["G_by_k"]["4"], "W")
        rg_eG, _, _, _ = eval_cont4_spec_per_sample(q4_va, s_va, cf_22["G_by_k"]["4"], "G")
        rg_eW, _, _, _ = eval_cont4_spec_per_sample(q4_va, s_va, cf_22["W_by_k"]["4"], "G")

        rw_42, _, _, _ = eval_alphabet_spec_per_sample(q4_va, s_va, up_42, "W")
        rg_42, _, _, _ = eval_alphabet_spec_per_sample(q4_va, s_va, up_42, "G")
        rw_f2u, _, _, _ = eval_alphabet_spec_per_sample(q4_va, s_va, best_f2_up, "W")
        rg_f2u, _, _, _ = eval_alphabet_spec_per_sample(q4_va, s_va, best_f2_up, "G")

        iso_fix, iso_ada = fit_and_eval_iso_delivery_rho(q4_in, s_in, q4_va, s_va, -0.60, 0.80, device)

        for lk, gi in enumerate(va_idx):
            f0_p = 0.5 * (rw_f0[lk] + rg_f0[lk])
            up42_p = 0.5 * (rw_42[lk] + rg_42[lk])
            upf2_p = 0.5 * (rw_f2u[lk] + rg_f2u[lk])
            rows[gi]["F0_pool_risk"] = float(f0_p)
            rows[gi]["A0_oracle_pool_risk"] = float(0.5 * (rw_eW[lk] + rg_eG[lk]))
            rows[gi]["W_eW"] = float(rw_eW[lk])
            rows[gi]["W_eG_mismatch"] = float(rw_eG[lk])
            rows[gi]["G_eG"] = float(rg_eG[lk])
            rows[gi]["G_eW_mismatch"] = float(rg_eW[lk])
            rows[gi]["delta_up_F1_21_pp"] = float(f0_p - up42_p)
            rows[gi]["delta_up_F2_opt_pp"] = float(f0_p - upf2_p)
            rows[gi]["iso_p05_V_adapt_rho_m06_to_p08_pp"] = float(iso_fix[lk] - iso_ada[lk])

    def col(k: str) -> np.ndarray:
        return np.array([float(r[k]) for r in rows], dtype=np.float64)

    f0_vec = col("F0_pool_risk")
    a0_vec = col("A0_oracle_pool_risk")
    w_eW, w_eG = col("W_eW"), col("W_eG_mismatch")
    g_eG, g_eW = col("G_eG"), col("G_eW_mismatch")
    dup_f1 = col("delta_up_F1_21_pp")
    dup_f2 = col("delta_up_F2_opt_pp")
    mean_thresh = float(np.mean(list(fold_thresh_qG.values())))

    def net_gain_vec(m_win: int | str, B_blk: int, L_dw: float, lam: float = 1.0, use_f2: bool = True) -> np.ndarray:
        # Per-fold exact analytical Markov mismatch rates using fold's training threshold!
        a1_risk = np.zeros(N, dtype=np.float64)
        for f_id in range(5):
            idx_f = np.flatnonzero(folds == f_id)
            al, be = exact_wg_markov_mode_accuracy(m_win, B_blk, L_dw, fold_thresh_qG[f_id])
            rw_m = (1.0 - al) * w_eW[idx_f] + al * w_eG[idx_f]
            rg_m = (1.0 - be) * g_eG[idx_f] + be * g_eW[idx_f]
            a1_risk[idx_f] = 0.5 * (rw_m + rg_m)
        opp = (dup_f2 if use_f2 else dup_f1) * (lam / float(B_blk))
        f_eq_risk = f0_vec - opp
        return f_eq_risk - a1_risk

    # Primary pre-registered operating point: m=5, B_blk=8, L=50, lambda_ex=1.0
    v_primary_f2 = net_gain_vec(5, 8, 50, 1.0, use_f2=True)
    v_primary_f1 = net_gain_vec(5, 8, 50, 1.0, use_f2=False)
    for i in range(N):
        rows[i]["V_net_primary_m5_B8_L50_vs_F2_pp"] = float(v_primary_f2[i])

    # Paired HMM trajectory verification + time-shuffled history negative control at primary point (m=5, B=8, L=50)
    al_sim, be_sim = simulate_paired_hmm_replay(5, 8, 50, mean_thresh, shuffle_history=False)
    al_shf, be_shf = simulate_paired_hmm_replay(5, 8, 50, mean_thresh, shuffle_history=True)
    al_ana, be_ana = exact_wg_markov_mode_accuracy(5, 8, 50, mean_thresh)

    v_sim_vec = (f0_vec - dup_f2 / 8.0) - 0.5 * (((1.0 - al_sim) * w_eW + al_sim * w_eG) + ((1.0 - be_sim) * g_eG + be_sim * g_eW))
    v_shf_vec = (f0_vec - dup_f2 / 8.0) - 0.5 * (((1.0 - al_shf) * w_eW + al_shf * w_eG) + ((1.0 - be_shf) * g_eG + be_shf * g_eW))

    # Window sweep at B=8, L=50
    m_curve = {str(mw): person_cluster_bootstrap_ci(net_gain_vec(mw, 8, 50, 1.0), person_ids, n_boot=4000)["person_equal_mean"] for mw in M_WINDOWS}
    # Lambda exchange rate sweep at m=5, B=8, L=50
    lam_curve = {f"lambda_{lv:.1f}": person_cluster_bootstrap_ci(net_gain_vec(5, 8, 50, lv), person_ids, n_boot=4000)["person_equal_mean"] for lv in LAMBDA_GRID}

    # Pre-registered 2D phase diagram area over B in {1..32} (equal weight) x log-uniform L in [2, 256] (64 log-spaced points) at m=5, lambda=1.0!
    L_dense = np.exp(np.linspace(math.log(2.0), math.log(256.0), 64))
    pos_cnt = 0
    gt030_cnt = 0
    tot_pts = len(B_GRID) * len(L_dense)
    b_curve_L50 = {}
    for b_val in B_GRID:
        b_curve_L50[str(b_val)] = float(person_cluster_bootstrap_ci(net_gain_vec(5, b_val, 50, 1.0), person_ids, n_boot=500)["person_equal_mean"])
        for l_val in L_dense.tolist():
            # Fast person-equal mean via pre-aggregated person means!
            vn = person_cluster_bootstrap_ci(net_gain_vec(5, b_val, l_val, 1.0), person_ids, n_boot=2)["person_equal_mean"]
            if vn > 0.0:
                pos_cnt += 1
            if vn > 0.30:
                gt030_cnt += 1

    l_curve_B8 = {str(lv): float(person_cluster_bootstrap_ci(net_gain_vec(5, 8, lv, 1.0), person_ids, n_boot=2000)["person_equal_mean"]) for lv in L_GRID}

    ci_prim = person_cluster_bootstrap_ci(v_primary_f2, person_ids, n_boot=10000)
    ci_iso = person_cluster_bootstrap_ci(col("iso_p05_V_adapt_rho_m06_to_p08_pp"), person_ids, n_boot=10000)

    res = {
        "modality": mod_tag,
        "free_oracle_A0_vs_F0_pp": person_cluster_bootstrap_ci(f0_vec - a0_vec, person_ids, n_boot=5000),
        "forward_1bit_upgrade_value_F2_pp": person_cluster_bootstrap_ci(dup_f2, person_ids, n_boot=5000),
        "primary_operating_point_m5_B8_L50_lambda1": {
            "V_net_vs_F2_optimal_equal_budget_pp": ci_prim,
            "V_net_vs_F1_21_equal_budget_pp": person_cluster_bootstrap_ci(v_primary_f1, person_ids, n_boot=5000),
            "paired_hmm_trajectory_replay_mean_pp": person_cluster_bootstrap_ci(v_sim_vec, person_ids, n_boot=2000)["person_equal_mean"],
            "time_shuffled_history_negative_control_pp": person_cluster_bootstrap_ci(v_shf_vec, person_ids, n_boot=4000),
            "analytical_vs_hmm_sim_mismatch_check": {
                "alpha_ana": al_ana, "alpha_sim": al_sim,
                "beta_ana": be_ana, "beta_sim": be_sim,
            },
            "supports_engineering_net_gain_ci95_low_gt_030pp": bool(ci_prim["ci95_low"] > 0.30),
            "eliminates_net_gain_ci95_high_le_0": bool(ci_prim["ci95_high"] <= 0.0),
        },
        "window_m_curve_at_B8_L50_pp": m_curve,
        "block_B_curve_at_m5_L50_pp": b_curve_L50,
        "dwell_L_curve_at_m5_B8_pp": l_curve_B8,
        "exchange_rate_lambda_sensitivity_pp": lam_curve,
        "phase_diagram_profitable_area_m5_B1to32_logUniformL2to256": {
            "A_plus_Vnet_gt_0_pct": 100.0 * pos_cnt / tot_pts,
            "A_plus_Vnet_gt_030pp_pct": 100.0 * gt030_cnt / tot_pts,
        },
        "experiment_B_iso_delivery_barp05_rho_m06_to_p08_V_adapt_pp": ci_iso,
    }
    return res, rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof-npz", type=str, required=True)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--out-dir", type=str, required=True)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device if args.device != "auto" else "cpu")

    npz_p = Path(args.oof_npz)
    d = np.load(npz_p, allow_pickle=False)
    sp_in = {f: (d[f"speech_inner_q4_f{f}"], d[f"speech_inner_s_f{f}"]) for f in range(5)}
    pen_in = {f: (d[f"pendigits_inner_q4_f{f}"], d[f"pendigits_inner_s_f{f}"]) for f in range(5)}

    sp_res, sp_rows = evaluate_feedback_cost_on_modality(
        "SpeechCommands_Core10",
        d["speech_q4_oof"],
        d["speech_s_true"],
        d["speech_folds"],
        [str(x) for x in d["speech_person_ids"].tolist()],
        [str(x) for x in d["speech_source_ids"].tolist()],
        sp_in,
        device,
    )
    pen_res, pen_rows = evaluate_feedback_cost_on_modality(
        "Pendigits81_Kinematic",
        d["pendigits_q4_oof"],
        d["pendigits_s_true"],
        d["pendigits_folds"],
        [str(x) for x in d["pendigits_person_ids"].tolist()],
        [str(x) for x in d["pendigits_source_ids"].tolist()],
        pen_in,
        device,
    )

    all_rows = sp_rows + pen_rows
    csv_p = out_dir / "per_source_metrics_dev.csv"
    with open(csv_p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    summary = {
        "experiment_id": "EXP-R4-03",
        "split": "dev",
        "elapsed_sec": time.time() - t0,
        "provenance_sha256": {
            "script_sha256": file_sha256(Path(__file__)),
            "common_stats_sha256": file_sha256(Path(common_stats.__file__)),
            "input_frozen_oof_npz_sha256": file_sha256(npz_p),
            "per_source_csv_sha256": file_sha256(csv_p),
        },
        "speech_commands_core10": sp_res,
        "uci_pendigits81_kinematic": pen_res,
    }
    (out_dir / "summary_dev.json").write_text(json_dumps(summary, indent=2))
    print(json_dumps({
        "speech_primary_Vnet": sp_res["primary_operating_point_m5_B8_L50_lambda1"]["V_net_vs_F2_optimal_equal_budget_pp"],
        "pendigits_primary_Vnet": pen_res["primary_operating_point_m5_B8_L50_lambda1"]["V_net_vs_F2_optimal_equal_budget_pp"],
        "speech_area": sp_res["phase_diagram_profitable_area_m5_B1to32_logUniformL2to256"],
        "pendigits_area": pen_res["phase_diagram_profitable_area_m5_B1to32_logUniformL2to256"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
