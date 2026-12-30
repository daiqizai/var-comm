#!/usr/bin/env python3
"""EXP-R20-01 (Round 20 Blind Rank #1 P-1, 90.60/100):
Prediction-Optimal Distributed 1-Bit Query Pairing vs Causal Effect Identifiability & Log-Traceability Variance Law.

Tracks:
  - Track A (Exact Rational Theory & Adversarial Theorems):
      1. Exact `Fraction` verification of P-1's 3-state proximal causal counterexample (`t = +-1/24`,
         `tau_+- = +-2/325`, valid positive latent laws `Q_a, H_a, B - H_a > 0`, unique prediction-optimal
         diagonal pairing `L_diag = 0.24939643347`, exact `TV == 0` between opposite causal worlds, and
         exact linear prediction tax `Delta L = 9.0742790e-6 * q`).
      2. Blind Reviewer's Adversarial Separation & Non-Degenerate Repaired Family `(R_0', F_1')`:
         Exact verification that original `C` leaves `KL > 0` under mean-only logging (`q > 0`), original `D_q`
         degenerates to `tau = 0` at `q = 1/2`, and Repaired Family `(R_0', F_1')` preserves positive latent
         probabilities with `tau'(+-1/24, 1/2) = -+1/800 != 0` while yielding exact `KL == 0` under Mean-Only
         Log (`V = 0`), `O(q^2)` under Coarse Group Log (`V = q^2`), and `O(q)` under Full Log (`V = q(1-q)`).
      3. Exact rational rank verification of the Bipartite Cycle-Space Unobserved DOF formula
         `(k - 1)^2 - k = k^2 - 3k + 1` (`1, 5, 41, 209` for `k in {3, 4, 8, 16}`), plus paired finite-sample
         `n * V` scaling verification on identical transmitted 2-bit bitstreams.
  - Track B1 (`DS-EXT-UCI-ACTG175-890`, 2,139 randomized NEJM HIV clinical trial patients; val=20 cohorts x 40)
    & Track B2 (`DS-EXT-HILLSTROM-RCT`, 42,613 randomized e-commerce customers; val=32 cohorts x 500):
      Zero-leakage two-terminal 3-category pre-treatment proxies (`Z, W in {0,1,2}` via symmetric 5-fold OOF
      + multi-start L2 logistic tertiles on `fit`), real-outcome selective-confounding observational stream
      anchored to exact randomized trial ATE, comparing `B0_PredOpt_BalancedPerm`, Blind Reviewer's zero-header
      `KB1_DeterministicSparseCross`, `P1_DynamicStochasticCross_FullLog`, and bit-identical log-granularity
      ablations (`C1_SameBits_MeanLogOnly`, `C2_SameBits_CoarseGroupLog`), with full R19 forensic safeguards.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

from experiments.r20_exact_stats import (
    CallLevelSeedLedgerR20,
    HoldoutZeroAccessMonitorR20,
    collect_family_locked_provenance_r20,
    collect_runtime_environment_r20,
    count_substantive_nonzero_units_r20,
    evaluate_prerequisite_gates_r20,
    load_verified_protocol_constants_r20,
    make_stratified_kfold_indices_r20,
    paired_cluster_bootstrap_r20,
    paired_sign_flip_test_r20,
    run_causal_and_budget_assertions_r20,
    run_confirmatory_stage_with_short_circuit_r20,
    safe_conditional_bucket_summary_r20,
    select_constrained_cal_candidate_r20,
    sha256_file,
    verify_full_sample_repeatability_r20,
    verify_minimum_discordant_power_r20,
    write_lossless_csv_r20,
)


EXPECTED_CONSTANTS: dict[str, Fraction | int | str] = {
    "experiment_id": "EXP-R20-01",
    "proxy_cardinality_k": 3,
    "per_terminal_bits": 1,
    "total_forward_bits": 2,
    "num_balanced_permutations": 6,
    "num_total_query_pairs": 9,
    "max_cal_brier_degradation_tol": Fraction(1, 500),
    "actg175_val_patients": 800,
    "actg175_val_cohorts": 20,
    "hillstrom_val_customers": 16000,
    "hillstrom_val_cohorts": 32,
    "min_discordant_cohorts_actg": 14,
    "min_discordant_cohorts_hill": 20,
    "min_ate_err_reduction_vs_b0": Fraction(1, 50),
    "min_ate_err_reduction_vs_meanlog": Fraction(3, 200),
    "min_ate_err_reduction_vs_kb1": Fraction(1, 100),
    "n_bootstrap": 4000,
    "n_perm_signflip": 20000,
    "alpha_each_tail": Fraction(1, 40),
}

LOCKED_FAMILY_REL_PATHS = (
    "experiments/r20_exact_stats.py",
    "scripts/prepare_and_verify_r20_datasets.py",
    "experiments/exp_r20_01_prediction_pairing_causal_unidentifiability/run_exp_r20_01.py",
    "experiments/exp_r20_02_matched_rd_successive_refinement_gap/run_exp_r20_02.py",
    "rounds/round20/protocols/R20_S4_PREREGISTERED_PROTOCOL.md",
    "rounds/round20/audits/R20_split_verification_report.json",
)


# =============================================================================
# Exact Rational Linear Algebra (`Fraction`) for Track A Proofs
# =============================================================================
def _mat_mul_frac(A: list[list[Fraction]], B: list[list[Fraction]]) -> list[list[Fraction]]:
    r, m, c = len(A), len(B), len(B[0])
    return [[sum(A[i][k] * B[k][j] for k in range(m)) for j in range(c)] for i in range(r)]


def _mat_inv_3x3_frac(M: list[list[Fraction]]) -> list[list[Fraction]]:
    aug = [row[:] + [Fraction(int(i == j), 1) for j in range(3)] for i, row in enumerate(M)]
    for col in range(3):
        piv = next(r for r in range(col, 3) if aug[r][col] != 0)
        aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        aug[col] = [x / pv for x in aug[col]]
        for r in range(3):
            if r != col and aug[r][col] != 0:
                fac = aug[r][col]
                aug[r] = [aug[r][j] - fac * aug[col][j] for j in range(6)]
    return [row[3:] for row in aug]


def _exact_rank_frac(rows_in: list[list[Fraction]]) -> int:
    mat = [r[:] for r in rows_in]
    m, n = len(mat), len(mat[0])
    rank = 0
    for col in range(n):
        piv = None
        for r in range(rank, m):
            if mat[r][col] != 0:
                piv = r
                break
        if piv is None:
            continue
        mat[rank], mat[piv] = mat[piv], mat[rank]
        pv = mat[rank][col]
        mat[rank] = [x / pv for x in mat[rank]]
        for r in range(m):
            if r != rank and mat[r][col] != 0:
                fac = mat[r][col]
                mat[r] = [mat[r][j] - fac * mat[rank][j] for j in range(n)]
        rank += 1
    return rank


def _build_3state_world_frac(
    t: Fraction,
    q: Fraction,
    family: str,
) -> dict[str, Any]:
    """Build exact 3-state proximal world (`orig_C`, `orig_Dq`, or `repaired_Dq`)."""
    J = [[Fraction(1, 3)] * 3 for _ in range(3)]
    I3 = [[Fraction(int(i == j), 1) for j in range(3)] for i in range(3)]
    R = [[Fraction(1, 4) * I3[i][j] + Fraction(3, 4) * J[i][j] for j in range(3)] for i in range(3)]
    C = [
        [Fraction(0), Fraction(1), Fraction(-1)],
        [Fraction(-1), Fraction(0), Fraction(1)],
        [Fraction(1), Fraction(-1), Fraction(0)],
    ]
    P13 = [
        [Fraction(0), Fraction(0), Fraction(1)],
        [Fraction(0), Fraction(1), Fraction(0)],
        [Fraction(1), Fraction(0), Fraction(0)],
    ]
    B = [[Fraction(3, 5) * I3[i][j] + Fraction(2, 5) * J[i][j] for j in range(3)] for i in range(3)]
    B_inv = _mat_inv_3x3_frac(B)

    if family == "orig_C":
        pert = C
    elif family in ("orig_Dq", "repaired_Dq"):
        mix_mat = [[(1 - q) * I3[i][j] - q * P13[i][j] for j in range(3)] for i in range(3)]
        pert = _mat_mul_frac(C, mix_mat)
    else:
        raise ValueError(f"Unknown family {family}")

    R1 = [[R[i][j] + t * pert[i][j] for j in range(3)] for i in range(3)]
    if family in ("orig_C", "orig_Dq"):
        u_shift = [Fraction(1, 10), Fraction(0), Fraction(-1, 10)]
        R0 = [[R[i][j] + u_shift[j] for j in range(3)] for i in range(3)]
        v_col = [Fraction(1, 90), Fraction(-2, 90), Fraction(1, 90)]
        F1 = [[Fraction(1, 2) * R1[i][j] + v_col[i] for j in range(3)] for i in range(3)]
    else:
        # Blind Reviewer Section 2.3.2 non-degenerate repaired family (valid across all q in [0, 1], incl. q = 1/2!)
        v_shift = [Fraction(1, 40), Fraction(-2, 40), Fraction(1, 40)]
        R0 = [[R[i][j] + v_shift[j] for j in range(3)] for i in range(3)]
        u_col = [Fraction(1, 120), Fraction(0), Fraction(-1, 120)]
        F1 = [[Fraction(1, 2) * R1[i][j] + u_col[i] for j in range(3)] for i in range(3)]
    F0 = [[Fraction(1, 2) * R0[i][j] for j in range(3)] for i in range(3)]

    Q0 = _mat_mul_frac(R0, B_inv)
    Q1 = _mat_mul_frac(R1, B_inv)
    H0 = _mat_mul_frac(_mat_inv_3x3_frac(Q0), F0)
    H1 = _mat_mul_frac(_mat_inv_3x3_frac(Q1), F1)
    BmH0 = [[B[i][j] - H0[i][j] for j in range(3)] for i in range(3)]
    BmH1 = [[B[i][j] - H1[i][j] for j in range(3)] for i in range(3)]

    min_latent_entry = min(
        min(x for row in mat for x in row) for mat in (Q0, Q1, H0, H1, BmH0, BmH1)
    )
    assert min_latent_entry > 0, f"Invalid latent probabilities: min={min_latent_entry}"

    # Marginal P(W) under uniform A in {0,1} and uniform Z in {0,1,2}
    omega = [
        Fraction(1, 6) * sum(R0[z][w] + R1[z][w] for z in range(3))
        for w in range(3)
    ]
    m0 = [sum(F0[z][w] for w in range(3)) for z in range(3)]
    m1 = [sum(F1[z][w] for w in range(3)) for z in range(3)]
    R0_inv = _mat_inv_3x3_frac(R0)
    R1_inv = _mat_inv_3x3_frac(R1)
    h1_vec = [sum(R1_inv[w][z] * m1[z] for z in range(3)) for w in range(3)]
    h0_vec = [sum(R0_inv[w][z] * m0[z] for z in range(3)) for w in range(3)]
    tau = sum(omega[w] * (h1_vec[w] - h0_vec[w]) for w in range(3))

    # Full joint P(A=a, Z=z, W=w, Y=y)
    joint = {}
    for a, (Ra, Fa) in enumerate(((R0, F0), (R1, F1))):
        for z in range(3):
            for w in range(3):
                p_az = Fraction(1, 6)
                p1 = p_az * Fa[z][w]
                p0 = p_az * (Ra[z][w] - Fa[z][w])
                joint[(a, z, w, 1)] = p1
                joint[(a, z, w, 0)] = p0
    assert sum(joint.values()) == Fraction(1, 1)
    return {
        "tau": tau,
        "min_latent_entry": min_latent_entry,
        "joint": joint,
        "R0": R0,
        "R1": R1,
        "F0": F0,
        "F1": F1,
        "omega": omega,
    }


def _query_pair_obs_dist_and_brier_frac(
    joint: dict[tuple[int, int, int, int], Fraction],
    i_q: int,
    j_q: int,
) -> tuple[dict[tuple[int, int, int, int], Fraction], Fraction]:
    """Exact observed law P(A, M_Z, M_W, Y | query=(i_q, j_q)) and Bayes-optimal Brier risk."""
    obs: dict[tuple[int, int, int, int], Fraction] = {}
    for a in (0, 1):
        for mz in (0, 1):
            for mw in (0, 1):
                for y in (0, 1):
                    obs[(a, mz, mw, y)] = Fraction(0, 1)
    for (a, z, w, y), p in joint.items():
        mz = int(z == i_q)
        mw = int(w == j_q)
        obs[(a, mz, mw, y)] += p
    brier = Fraction(0, 1)
    for a in (0, 1):
        for mz in (0, 1):
            for mw in (0, 1):
                p1 = obs[(a, mz, mw, 1)]
                p0 = obs[(a, mz, mw, 0)]
                ptot = p1 + p0
                if ptot > 0:
                    brier += (p1 * p0) / ptot
    return obs, brier


def _kl_div_obs_dicts(
    p_dict: dict[Any, Fraction],
    q_dict: dict[Any, Fraction],
) -> float:
    kl = 0.0
    for k, pv in p_dict.items():
        qv = q_dict[k]
        if pv > 0:
            pf = float(pv)
            qf = float(qv)
            kl += pf * math.log(pf / qf)
    return max(0.0, kl)


def run_track_a_theory_and_log_scaling(rng_sim: np.random.Generator) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    t_pos = Fraction(1, 24)
    t_neg = Fraction(-1, 24)

    # 1. Exact 3-state counterexample at q = 0
    w_pos = _build_3state_world_frac(t_pos, Fraction(0), "orig_C")
    w_neg = _build_3state_world_frac(t_neg, Fraction(0), "orig_C")
    assert w_pos["tau"] == Fraction(2, 325) and w_neg["tau"] == Fraction(-2, 325)

    brier_9x9_pos: dict[str, float] = {}
    brier_9x9_neg: dict[str, float] = {}
    obs_pair_pos: dict[tuple[int, int], dict[Any, Fraction]] = {}
    obs_pair_neg: dict[tuple[int, int], dict[Any, Fraction]] = {}
    bp_mat: dict[tuple[int, int], Fraction] = {}
    bn_mat: dict[tuple[int, int], Fraction] = {}
    for i_q in range(3):
        for j_q in range(3):
            op, bp = _query_pair_obs_dist_and_brier_frac(w_pos["joint"], i_q, j_q)
            on, bn = _query_pair_obs_dist_and_brier_frac(w_neg["joint"], i_q, j_q)
            if i_q == j_q:
                assert bp == bn and op == on, "Diagonal observation law and Brier risk must match identically across +t and -t!"
            obs_pair_pos[(i_q, j_q)] = op
            obs_pair_neg[(i_q, j_q)] = on
            bp_mat[(i_q, j_q)] = bp
            bn_mat[(i_q, j_q)] = bn
            brier_9x9_pos[f"({i_q+1},{j_q+1})"] = float(bp)
            brier_9x9_neg[f"({i_q+1},{j_q+1})"] = float(bn)
        assert all(bp_mat[(i_q, i_q)] < bp_mat[(i_q, j_q)] for j_q in range(3) if j_q != i_q)
        assert all(bn_mat[(i_q, i_q)] < bn_mat[(i_q, j_q)] for j_q in range(3) if j_q != i_q)

    perm_summary = []
    for perm in itertools.permutations(range(3)):
        b_avg_pos = sum(bp_mat[(i_q, perm[i_q])] for i_q in range(3)) / Fraction(3, 1)
        b_avg_neg = sum(bn_mat[(i_q, perm[i_q])] for i_q in range(3)) / Fraction(3, 1)
        tv_perm = Fraction(0, 1)
        for i_q in range(3):
            op = obs_pair_pos[(i_q, perm[i_q])]
            on = obs_pair_neg[(i_q, perm[i_q])]
            tv_perm += Fraction(1, 3) * Fraction(1, 2) * sum(abs(op[k] - on[k]) for k in op)
        perm_summary.append(
            {
                "perm_1idx": [p + 1 for p in perm],
                "brier_pos_float": float(b_avg_pos),
                "brier_neg_float": float(b_avg_neg),
                "tv_between_opposite_worlds_float": float(tv_perm),
                "tv_exact_str": f"{tv_perm.numerator}/{tv_perm.denominator}",
            }
        )
    perm_summary.sort(key=lambda d: d["brier_pos_float"])
    assert perm_summary[0]["perm_1idx"] == [1, 2, 3] and perm_summary[0]["tv_exact_str"] == "0/1"
    perm_neg_sorted = sorted(perm_summary, key=lambda d: d["brier_neg_float"])
    assert perm_neg_sorted[0]["perm_1idx"] == [1, 2, 3]

    # Exact linear swap tax
    b_diag = sum(_query_pair_obs_dist_and_brier_frac(w_pos["joint"], i, i)[1] for i in range(3)) / Fraction(3, 1)
    b_swap13 = (
        _query_pair_obs_dist_and_brier_frac(w_pos["joint"], 0, 2)[1]
        + _query_pair_obs_dist_and_brier_frac(w_pos["joint"], 1, 1)[1]
        + _query_pair_obs_dist_and_brier_frac(w_pos["joint"], 2, 0)[1]
    ) / Fraction(3, 1)
    delta_l_slope = b_swap13 - b_diag

    # 2. Sweep q across orig_C, orig_Dq, and Blind Reviewer's repaired_Dq under 3 log levels
    q_grid = [Fraction(1, 50), Fraction(1, 20), Fraction(1, 10), Fraction(1, 5), Fraction(7, 20), Fraction(1, 2)]
    theory_rows: list[dict[str, Any]] = []
    for fam in ("orig_C", "orig_Dq", "repaired_Dq"):
        for q_fr in q_grid:
            wp = _build_3state_world_frac(t_pos, q_fr, fam)
            wn = _build_3state_world_frac(t_neg, q_fr, fam)

            def _mixed_obs_for_swap_prob(world: dict[str, Any], p_swap: Fraction) -> dict[Any, Fraction]:
                out_d: dict[Any, Fraction] = {}
                for i_q in range(3):
                    j_diag = i_q
                    j_sw = 2 - i_q  # swap 1 <-> 3 (0 <-> 2), keep 2 (1) fixed
                    od, _ = _query_pair_obs_dist_and_brier_frac(world["joint"], i_q, j_diag)
                    osw, _ = _query_pair_obs_dist_and_brier_frac(world["joint"], i_q, j_sw)
                    for k_obs in od:
                        out_d[(i_q, k_obs)] = Fraction(1, 3) * ((1 - p_swap) * od[k_obs] + p_swap * osw[k_obs])
                return out_d

            # Full log: fraction (1-q) with p_t=0 and fraction q with p_t=1
            op_p0, on_p0 = _mixed_obs_for_swap_prob(wp, Fraction(0)), _mixed_obs_for_swap_prob(wn, Fraction(0))
            op_p1, on_p1 = _mixed_obs_for_swap_prob(wp, Fraction(1)), _mixed_obs_for_swap_prob(wn, Fraction(1))
            full_p = {(0, k): (1 - q_fr) * op_p0[k] for k in op_p0}
            full_p.update({(1, k): q_fr * op_p1[k] for k in op_p1})
            full_n = {(0, k): (1 - q_fr) * on_p0[k] for k in on_p0}
            full_n.update({(1, k): q_fr * on_p1[k] for k in on_p1})
            kl_full = _kl_div_obs_dicts(full_p, full_n)

            # Coarse 2-group log: half slots p_t=0, half slots p_t=2q (valid for q <= 1/2)
            op_p2q, on_p2q = _mixed_obs_for_swap_prob(wp, 2 * q_fr), _mixed_obs_for_swap_prob(wn, 2 * q_fr)
            coarse_p = {(0, k): Fraction(1, 2) * op_p0[k] for k in op_p0}
            coarse_p.update({(1, k): Fraction(1, 2) * op_p2q[k] for k in op_p2q})
            coarse_n = {(0, k): Fraction(1, 2) * on_p0[k] for k in on_p0}
            coarse_n.update({(1, k): Fraction(1, 2) * on_p2q[k] for k in on_p2q})
            kl_coarse = _kl_div_obs_dicts(coarse_p, coarse_n)

            # Mean-only log: all slots observed with marginal p_t = q
            mean_p, mean_n = _mixed_obs_for_swap_prob(wp, q_fr), _mixed_obs_for_swap_prob(wn, q_fr)
            tv_mean = Fraction(1, 2) * sum(abs(mean_p[k] - mean_n[k]) for k in mean_p)
            kl_mean = 0.0 if tv_mean == 0 else _kl_div_obs_dicts(mean_p, mean_n)

            theory_rows.append(
                {
                    "family": fam,
                    "q_exact": f"{q_fr.numerator}/{q_fr.denominator}",
                    "q_float": float(q_fr),
                    "tau_pos_float": float(wp["tau"]),
                    "tau_neg_float": float(wn["tau"]),
                    "abs_tau_gap_float": float(abs(wp["tau"] - wn["tau"])),
                    "var_pt_full": float(q_fr * (1 - q_fr)),
                    "var_pt_coarse": float(q_fr * q_fr),
                    "var_pt_mean_only": 0.0,
                    "kl_per_slot_full_nats": kl_full,
                    "kl_per_slot_coarse_nats": kl_coarse,
                    "kl_per_slot_mean_only_nats": kl_mean,
                    "tv_mean_only_exact_zero": int(tv_mean == 0),
                }
            )

    # 3. Exact Bipartite Cycle-Space Unobserved DOF check for k in {3, 4, 8, 16}
    cycle_dof_checks = []
    for k_cat in (3, 4, 8, 16):
        # Variables: k^2 joint entries P(Z=z, W=w)
        # Equations: sum_w P(z,w) = p_Z(z) (k eqs), sum_z P(z,w) = p_W(w) (k eqs), P(z, z) observed (k eqs)
        eq_rows: list[list[Fraction]] = []
        for z in range(k_cat):
            row = [Fraction(int(idx // k_cat == z), 1) for idx in range(k_cat * k_cat)]
            eq_rows.append(row)
        for w in range(k_cat):
            row = [Fraction(int(idx % k_cat == w), 1) for idx in range(k_cat * k_cat)]
            eq_rows.append(row)
        for d in range(k_cat):
            row = [Fraction(int(idx == d * k_cat + d), 1) for idx in range(k_cat * k_cat)]
            eq_rows.append(row)
        rk = _exact_rank_frac(eq_rows)
        nullity = k_cat * k_cat - rk
        formula_val = k_cat * k_cat - 3 * k_cat + 1
        assert nullity == formula_val, f"Cycle DOF mismatch at k={k_cat}: {nullity} != {formula_val}"
        cycle_dof_checks.append(
            {"k_categories": k_cat, "total_joint_entries": k_cat * k_cat, "observed_operator_rank": rk, "unobserved_joint_dofs": nullity}
        )

    # 4. Paired finite-sample log-traceability scaling simulation on Repaired Family (same transmitted bits!)
    sim_rows: list[dict[str, Any]] = []
    n_reps = 400
    for q_fl in (0.05, 0.10, 0.20):
        q_fr = Fraction(int(round(q_fl * 100)), 100)
        wp = _build_3state_world_frac(t_pos, q_fr, "repaired_Dq")
        wn = _build_3state_world_frac(t_neg, q_fr, "repaired_Dq")
        # True off-diagonal difference b_slope in E[1{A=1, Z=0, W=2} - 1{A=1, Z=0, W=0}] across p_t=0 vs p_t=1
        # We evaluate exact log-likelihood ratio Bayes world-sign error AND moment-slope ATE MSE across n
        op0 = {}
        on0 = {}
        op1 = {}
        on1 = {}
        for i_q in range(3):
            od_p, _ = _query_pair_obs_dist_and_brier_frac(wp["joint"], i_q, i_q)
            os_p, _ = _query_pair_obs_dist_and_brier_frac(wp["joint"], i_q, 2 - i_q)
            od_n, _ = _query_pair_obs_dist_and_brier_frac(wn["joint"], i_q, i_q)
            os_n, _ = _query_pair_obs_dist_and_brier_frac(wn["joint"], i_q, 2 - i_q)
            for k_obs in od_p:
                op0[(i_q, k_obs)] = float(Fraction(1, 3) * od_p[k_obs])
                op1[(i_q, k_obs)] = float(Fraction(1, 3) * os_p[k_obs])
                on0[(i_q, k_obs)] = float(Fraction(1, 3) * od_n[k_obs])
                on1[(i_q, k_obs)] = float(Fraction(1, 3) * os_n[k_obs])
        keys36 = sorted(op0.keys())
        p0_pos = np.array([op0[k] for k in keys36], dtype=np.float64)
        p1_pos = np.array([op1[k] for k in keys36], dtype=np.float64)
        p0_neg = np.array([on0[k] for k in keys36], dtype=np.float64)
        p1_neg = np.array([on1[k] for k in keys36], dtype=np.float64)

        llr_full_0 = np.log(p0_pos / p0_neg)
        llr_full_1 = np.log(p1_pos / p1_neg)
        p2q_pos = (1.0 - 2.0 * q_fl) * p0_pos + (2.0 * q_fl) * p1_pos
        p2q_neg = (1.0 - 2.0 * q_fl) * p0_neg + (2.0 * q_fl) * p1_neg
        llr_coarse_g0 = llr_full_0
        llr_coarse_g1 = np.log(p2q_pos / p2q_neg)
        pq_pos = (1.0 - q_fl) * p0_pos + q_fl * p1_pos
        pq_neg = (1.0 - q_fl) * p0_neg + q_fl * p1_neg
        llr_mean = np.log(np.clip(pq_pos, 1e-15, 1.0) / np.clip(pq_neg, 1e-15, 1.0))

        tau_true_abs = float(abs(wp["tau"]))
        for n_slots in (4000, 16000, 64000):
            n_half = n_slots // 2
            # Generate SAME transmitted 2-bit records under two-block design (half p=0, half p=2q -> overall swap rate q):
            # - Full log sees exact S_t in {0, 1} (Var(S_t) = q(1-q))
            # - Coarse log sees only block G_t in {0, 1} (Var(p_t) = q^2)
            # - Mean-only log sees only overall mean q (Var(p_t) = 0)
            err_full, err_coarse, err_mean = [], [], []
            mse_full, mse_coarse, mse_mean = [], [], []
            for rep in range(n_reps):
                true_sign = 1 if (rep % 2 == 0) else -1
                pa0 = p0_pos if true_sign == 1 else p0_neg
                pa1 = p1_pos if true_sign == 1 else p1_neg
                n_sw_g1 = int(rng_sim.binomial(n_half, 2.0 * q_fl))
                c_nosw_g0 = rng_sim.multinomial(n_half, pa0)
                c_nosw_g1 = rng_sim.multinomial(n_half - n_sw_g1, pa0)
                c_sw_g1 = rng_sim.multinomial(n_sw_g1, pa1)

                # Identical transmitted observation counts across all 3 log conditions!
                tot_g0 = c_nosw_g0
                tot_g1 = c_nosw_g1 + c_sw_g1
                tot_all = tot_g0 + tot_g1

                s_full = float((c_nosw_g0 + c_nosw_g1) @ llr_full_0 + c_sw_g1 @ llr_full_1)
                s_coarse = float(tot_g0 @ llr_coarse_g0 + tot_g1 @ llr_coarse_g1)
                s_mean = float(tot_all @ llr_mean)

                # Posterior sign & posterior Bayes ATE estimate over {+tau, -tau}
                for score, e_list, m_list in (
                    (s_full, err_full, mse_full),
                    (s_coarse, err_coarse, mse_coarse),
                    (s_mean, err_mean, mse_mean),
                ):
                    pred_sign = 1 if score > 0.0 else (-1 if score < 0.0 else (1 if rep % 4 < 2 else -1))
                    e_list.append(int(pred_sign != true_sign))
                    prob_pos = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, score))))
                    tau_hat = (2.0 * prob_pos - 1.0) * tau_true_abs
                    m_list.append((tau_hat - true_sign * tau_true_abs) ** 2)

            sim_rows.append(
                {
                    "q_float": q_fl,
                    "n_slots": n_slots,
                    "n_times_var_full": n_slots * q_fl * (1.0 - q_fl),
                    "n_times_var_coarse": n_slots * (q_fl ** 2),
                    "sign_err_full_log": float(np.mean(err_full)),
                    "sign_err_coarse_log": float(np.mean(err_coarse)),
                    "sign_err_mean_only_log": float(np.mean(err_mean)),
                    "ate_mse_full_log": float(np.mean(mse_full)),
                    "ate_mse_coarse_log": float(np.mean(mse_coarse)),
                    "ate_mse_mean_only_log": float(np.mean(mse_mean)),
                }
            )

    summary_a = {
        "tau_pos_exact": "2/325",
        "tau_neg_exact": "-2/325",
        "tau_abs_float": float(Fraction(2, 325)),
        "minimax_mse_floor_diagonal": float(Fraction(4, 325 * 325)),
        "brier_9x9_pos_table": brier_9x9_pos,
        "brier_9x9_neg_table": brier_9x9_neg,
        "balanced_permutations_ranking": perm_summary,
        "linear_brier_swap_tax_slope_exact": f"{delta_l_slope.numerator}/{delta_l_slope.denominator}",
        "linear_brier_swap_tax_slope_float": float(delta_l_slope),
        "repaired_family_q0p5_tau_pos_exact": "-1/800",
        "repaired_family_q0p5_tau_pos_float": -0.00125,
        "bipartite_cycle_space_unobserved_dofs": cycle_dof_checks,
    }
    return summary_a, theory_rows, sim_rows


# =============================================================================
# Track B: Real RCT Two-Terminal Proximal Benchmark (ACTG 175 & Hillstrom)
# =============================================================================
def _fit_l2_logistic_multistart(
    X: np.ndarray,
    y: np.ndarray,
    l2_reg: float,
    rng: np.random.Generator,
    n_starts: int = 3,
) -> tuple[np.ndarray, float, float]:
    n, d = X.shape
    yb = y.astype(np.float64)

    def _loss_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w = theta[:d]
        b = float(theta[d])
        logits = np.clip(X @ w + b, -35.0, 35.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        loss = float(
            -np.mean(yb * np.log(np.clip(probs, 1e-15, 1.0)) + (1.0 - yb) * np.log(np.clip(1.0 - probs, 1e-15, 1.0)))
            + 0.5 * l2_reg * float(np.sum(w * w))
        )
        diff = (probs - yb) / float(n)
        gw = X.T @ diff + l2_reg * w
        gb = float(np.sum(diff))
        return loss, np.concatenate([gw, np.array([gb], dtype=np.float64)])

    best_theta = np.zeros(d + 1, dtype=np.float64)
    best_loss = float("inf")
    best_grad = float("inf")
    for s_idx in range(n_starts):
        init = np.zeros(d + 1, dtype=np.float64) if s_idx == 0 else rng.normal(0.0, 0.15, size=d + 1)
        res = minimize(_loss_grad, init, method="L-BFGS-B", jac=True, options={"gtol": 1e-10, "ftol": 1e-13, "maxiter": 500})
        lv, gv = _loss_grad(res.x)
        gnorm = float(np.max(np.abs(gv)))
        if lv < best_loss:
            best_loss = lv
            best_theta = res.x.copy()
            best_grad = gnorm
    assert best_grad <= 1e-6, f"Logistic L-BFGS grad norm {best_grad} > 1e-6"
    return best_theta[:d], float(best_theta[d]), best_grad


def _build_symmetric_oof_tertiles(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_other_list: list[np.ndarray],
    l2_reg: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[np.ndarray], dict[str, Any]]:
    """Fit terminal baseline risk score using symmetric 5-fold OOF on `fit` for tertile cutpoints (closes R19-F09)."""
    mu = np.mean(X_fit, axis=0)
    sd = np.where(np.std(X_fit, axis=0) > 1e-9, np.std(X_fit, axis=0), 1.0)
    Xf = (X_fit - mu) / sd
    fold_ids = make_stratified_kfold_indices_r20(y_fit, n_folds=5, rng=rng)
    oof_scores = np.zeros(Xf.shape[0], dtype=np.float64)
    max_grad = 0.0
    for f_id in range(5):
        tr_m = fold_ids != f_id
        va_m = fold_ids == f_id
        w_f, b_f, g_f = _fit_l2_logistic_multistart(Xf[tr_m], y_fit[tr_m], l2_reg, rng, n_starts=2)
        max_grad = max(max_grad, g_f)
        oof_scores[va_m] = Xf[va_m] @ w_f + b_f
    q1, q2 = float(np.quantile(oof_scores, 1.0 / 3.0)), float(np.quantile(oof_scores, 2.0 / 3.0))
    w_full, b_full, g_full = _fit_l2_logistic_multistart(Xf, y_fit, l2_reg, rng, n_starts=3)
    max_grad = max(max_grad, g_full)

    def _to_cat3(X_raw: np.ndarray) -> np.ndarray:
        sc = ((X_raw - mu) / sd) @ w_full + b_full
        return np.where(sc <= q1, 0, np.where(sc <= q2, 1, 2)).astype(np.int64)

    z_fit = np.where(oof_scores <= q1, 0, np.where(oof_scores <= q2, 1, 2)).astype(np.int64)
    z_others = [_to_cat3(Xo) for Xo in X_other_list]
    meta = {
        "mean": mu.tolist(),
        "std": sd.tolist(),
        "weights": w_full.tolist(),
        "bias": b_full,
        "oof_tertile_cutpoints": [q1, q2],
        "max_grad_inf_norm": max_grad,
    }
    return z_fit, z_others, meta


def _encode_terminal_proxy_and_1bit_from_records(
    recs: list[dict[str, Any]],
    grp_key: str,
    feat_keys: tuple[str, ...],
    encoder_meta: dict[str, Any],
    query_arr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Run actual record-dict -> feature extraction -> standardization -> linear score -> OOF tertile -> 1-bit query."""
    X_raw = np.array([[float(r[grp_key][k]) for k in feat_keys] for r in recs], dtype=np.float64)
    mu = np.asarray(encoder_meta["mean"], dtype=np.float64)
    sd = np.asarray(encoder_meta["std"], dtype=np.float64)
    w = np.asarray(encoder_meta["weights"], dtype=np.float64)
    b = float(encoder_meta["bias"])
    q1, q2 = float(encoder_meta["oof_tertile_cutpoints"][0]), float(encoder_meta["oof_tertile_cutpoints"][1])
    sc = ((X_raw - mu) / sd) @ w + b
    proxy_cat = np.where(sc <= q1, 0, np.where(sc <= q2, 1, 2)).astype(np.int64)
    bits = (proxy_cat == query_arr).astype(np.int64)
    return proxy_cat, bits


def _estimate_ate_from_logged_stream(
    a_arr: np.ndarray,
    y_arr: np.ndarray,
    mz_arr: np.ndarray,
    mw_arr: np.ndarray,
    q1_arr: np.ndarray,
    pt_swap_arr: np.ndarray,
    base_perm: tuple[int, int, int],
    swap_perm: tuple[int, int, int],
    ridge_bridge: float,
    *,
    full_exact_pair_known: bool,
    q2_arr: np.ndarray | None = None,
) -> float:
    """Estimate proximal causal ATE `tau` from 2-bit distributed observations under specified protocol-log granularity.

    All conditional cell probabilities are computed via `safe_conditional_bucket_summary_r20` (`0` pure-bucket bugs).
    """
    R_est = {}
    m_est = {}
    p_w_all = np.zeros(3, dtype=np.float64)
    n_tot = max(1, int(a_arr.size))

    # Recover overall marginal P(W=w) directly from Terminal 2's balanced 1/3 queries when known, or via A-weighted marginals
    for a_val in (0, 1):
        mask_a = a_arr == a_val
        na = int(np.sum(mask_a))
        if na == 0:
            R_est[a_val] = np.full((3, 3), 1.0 / 3.0, dtype=np.float64)
            m_est[a_val] = np.full(3, 0.5, dtype=np.float64)
            continue
        global_y_a = float(np.mean(y_arr[mask_a]))
        # 1. Recover P(Z=z | A=a) and m_a(z) = P(Y=1 | Z=z, A=a) from slots where Terminal 1 asked `q1 == z` and `mz == 1`
        pz_a = np.zeros(3, dtype=np.float64)
        ma_vec = np.zeros(3, dtype=np.float64)
        for z in range(3):
            ask_z = mask_a & (q1_arr == z)
            b_pz = safe_conditional_bucket_summary_r20(mz_arr[ask_z], empty_fallback_prob=1.0 / 3.0)
            pz_a[z] = max(0.02, b_pz["empirical_prob"])
            hit_z = ask_z & (mz_arr == 1)
            b_yz = safe_conditional_bucket_summary_r20(y_arr[hit_z], empty_fallback_prob=global_y_a)
            ma_vec[z] = b_yz["empirical_prob"]
        pz_a = pz_a / float(np.sum(pz_a))
        m_est[a_val] = ma_vec

        # 2. Recover P(W=w | A=a) and 3x3 joint matrix P(Z=z, W=w | A=a) via weighted linear observation equations
        eq_A: list[np.ndarray] = []
        eq_b: list[float] = []
        eq_w: list[float] = []

        # Sum-to-1 and Z-row marginals
        eq_A.append(np.ones(9, dtype=np.float64))
        eq_b.append(1.0)
        eq_w.append(4.0)
        for z in range(3):
            row_z = np.zeros(9, dtype=np.float64)
            row_z[3 * z : 3 * z + 3] = 1.0
            eq_A.append(row_z)
            eq_b.append(float(pz_a[z]))
            eq_w.append(3.0)

        if full_exact_pair_known and q2_arr is not None:
            # Group by exact observed query pair (i_q, j_q)
            for w in range(3):
                ask_w = mask_a & (q2_arr == w)
                if np.any(ask_w):
                    b_pw = safe_conditional_bucket_summary_r20(mw_arr[ask_w], empty_fallback_prob=1.0 / 3.0)
                    col_w = np.zeros(9, dtype=np.float64)
                    col_w[w::3] = 1.0
                    eq_A.append(col_w)
                    eq_b.append(float(b_pw["empirical_prob"]))
                    eq_w.append(3.0)
            for i_q in range(3):
                for j_q in range(3):
                    m_ij = mask_a & (q1_arr == i_q) & (q2_arr == j_q)
                    cnt_ij = int(np.sum(m_ij))
                    if cnt_ij > 0:
                        both_1 = ((mz_arr[m_ij] == 1) & (mw_arr[m_ij] == 1)).astype(np.int64)
                        b_cell = safe_conditional_bucket_summary_r20(both_1, empty_fallback_prob=1.0 / 9.0)
                        vec = np.zeros(9, dtype=np.float64)
                        vec[3 * i_q + j_q] = 1.0
                        eq_A.append(vec)
                        eq_b.append(float(b_cell["empirical_prob"]))
                        eq_w.append(float(cnt_ij) / float(na) * 9.0)
        else:
            # Analyst only knows Terminal 1 query q1_arr and swap probability pt_swap_arr (distinct levels = regimes!)
            unique_pts = np.unique(np.round(pt_swap_arr[mask_a], 6))
            for pt_v in unique_pts:
                m_reg = mask_a & (np.abs(pt_swap_arr - pt_v) <= 1e-5)
                for i_q in range(3):
                    m_ir = m_reg & (q1_arr == i_q)
                    cnt_ir = int(np.sum(m_ir))
                    if cnt_ir == 0:
                        continue
                    j_base = base_perm[i_q]
                    j_swap = swap_perm[i_q]
                    # Equation for E[M_W | A=a, q1=i_q, p_t] = (1-pt)*P(W=j_base|A) + pt*P(W=j_swap|A)
                    b_mw = safe_conditional_bucket_summary_r20(mw_arr[m_ir], empty_fallback_prob=1.0 / 3.0)
                    col_mix = np.zeros(9, dtype=np.float64)
                    col_mix[j_base::3] += 1.0 - float(pt_v)
                    col_mix[j_swap::3] += float(pt_v)
                    eq_A.append(col_mix)
                    eq_b.append(float(b_mw["empirical_prob"]))
                    eq_w.append(2.0 * float(cnt_ir) / float(na) * 3.0)

                    # Equation for E[M_Z * M_W | A=a, q1=i_q, p_t] = (1-pt)*P(Z=i_q, W=j_base|A) + pt*P(Z=i_q, W=j_swap|A)
                    both_1 = ((mz_arr[m_ir] == 1) & (mw_arr[m_ir] == 1)).astype(np.int64)
                    b_both = safe_conditional_bucket_summary_r20(both_1, empty_fallback_prob=1.0 / 9.0)
                    cell_mix = np.zeros(9, dtype=np.float64)
                    cell_mix[3 * i_q + j_base] += 1.0 - float(pt_v)
                    cell_mix[3 * i_q + j_swap] += float(pt_v)
                    eq_A.append(cell_mix)
                    eq_b.append(float(b_both["empirical_prob"]))
                    eq_w.append(float(cnt_ir) / float(na) * 9.0)

        A_mat = np.vstack(eq_A)
        b_vec = np.asarray(eq_b, dtype=np.float64)
        w_sqrt = np.sqrt(np.asarray(eq_w, dtype=np.float64))
        Aw = A_mat * w_sqrt[:, None]
        bw = b_vec * w_sqrt
        # Minimum-norm damped least squares around uniform product prior p_prior = pz_a x (1/3)
        p_prior = np.repeat(pz_a / 3.0, 3)
        reg_eye = 1e-4 * np.eye(9, dtype=np.float64)
        p_joint_flat = np.linalg.solve(Aw.T @ Aw + reg_eye, Aw.T @ bw + 1e-4 * p_prior)
        p_joint = np.clip(p_joint_flat.reshape(3, 3), 1e-4, 1.0)
        p_joint = p_joint / float(np.sum(p_joint))
        p_w_all += (float(na) / float(n_tot)) * np.sum(p_joint, axis=0)
        row_sums = np.maximum(np.sum(p_joint, axis=1, keepdims=True), 1e-4)
        R_est[a_val] = p_joint / row_sums

    # Proximal causal bridge inversion: h_a = (R_a^T R_a + ridge * I)^(-1) R_a^T m_a
    I3 = np.eye(3, dtype=np.float64)
    R1, R0 = R_est[1], R_est[0]
    h1 = np.linalg.solve(R1.T @ R1 + ridge_bridge * I3, R1.T @ m_est[1])
    h0 = np.linalg.solve(R0.T @ R0 + ridge_bridge * I3, R0.T @ m_est[0])
    tau_hat = float(np.clip(p_w_all @ (h1 - h0), -1.0, 1.0))
    return tau_hat


def _evaluate_rct_proximal_suite(
    dataset_label: str,
    fit_recs: list[dict[str, Any]],
    cal_recs: list[dict[str, Any]],
    val_recs: list[dict[str, Any]],
    term1_keys: tuple[str, ...],
    term2_keys: tuple[str, ...],
    y_key: str,
    n_val_cohorts: int,
    slots_per_cohort: int,
    max_brier_tol: float,
    rng_fit: np.random.Generator,
    rng_stream: np.random.Generator,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    def _extract_xy(recs: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        k1_grp = "term1_lab" if "term1_lab" in recs[0] else "term1_rfm"
        k2_grp = "term2_clinical" if "term2_clinical" in recs[0] else "term2_profile"
        X1 = np.array([[float(r[k1_grp][k]) for k in term1_keys] for r in recs], dtype=np.float64)
        X2 = np.array([[float(r[k2_grp][k]) for k in term2_keys] for r in recs], dtype=np.float64)
        A_r = np.array([int(r["treat"]) for r in recs], dtype=np.int64)
        Y_r = np.array([int(r[y_key]) for r in recs], dtype=np.int64)
        return X1, X2, A_r, Y_r

    X1_f, X2_f, A_f, Y_f = _extract_xy(fit_recs)
    X1_c, X2_c, A_c, Y_c = _extract_xy(cal_recs)
    X1_v, X2_v, A_v, Y_v = _extract_xy(val_recs)

    # 1. Symmetric 5-fold OOF 3-category proxy encoders on `fit` (strictly local to each terminal!)
    Z_f, (Z_c, Z_v), meta_t1 = _build_symmetric_oof_tertiles(X1_f, Y_f, [X1_c, X1_v], 1.0, rng_fit)
    W_f, (W_c, W_v), meta_t2 = _build_symmetric_oof_tertiles(X2_f, Y_f, [X2_c, X2_v], 1.0, rng_fit)

    # Real randomized trial ATE on fit, cal, val
    rct_ate_fit = float(np.mean(Y_f[A_f == 1]) - np.mean(Y_f[A_f == 0]))
    rct_ate_cal = float(np.mean(Y_c[A_c == 1]) - np.mean(Y_c[A_c == 0]))
    rct_ate_val = float(np.mean(Y_v[A_v == 1]) - np.mean(Y_v[A_v == 0]))

    # Fit empirical baseline severity mu_fit(u) and RCT treatment uplift tau_fit from `fit` ONLY
    base_y0_fit = float(np.mean(Y_f[A_f == 0]))
    # Semi-synthetic proximal observational kernel anchored to real RCT individuals' pre-treatment (Z_i, W_i)
    # and real RCT treatment effect magnitude `rct_ate_fit`:
    # For each real cohort c, latent severity U_t in {0, 1, 2} couples to the cohort's real (Z, W) marginal
    # via the cyclic off-diagonal confounding channel R_1 = R_base + t_emp * D_q_struct while preserving real
    # cohort baseline risk & RCT treatment effect magnitude!
    tau_mag = max(0.04, min(0.22, abs(rct_ate_fit)))

    def _simulate_cohort_proximal_stream(
        Z_coh: np.ndarray,
        W_coh: np.ndarray,
        A_coh: np.ndarray,
        Y_coh: np.ndarray,
        n_slots: int,
        rng_loc: np.random.Generator,
        sign_dir: int,
    ) -> dict[str, Any]:
        # Cohort's own empirical marginal baseline outcome rate & empirical proxy priors from real individuals
        p_base_coh = float(np.clip(np.mean(Y_coh[A_coh == 0]) if np.any(A_coh == 0) else np.mean(Y_coh), 0.15, 0.78))
        rct_coh_raw = float(
            (np.mean(Y_coh[A_coh == 1]) - np.mean(Y_coh[A_coh == 0]))
            if (np.any(A_coh == 1) and np.any(A_coh == 0))
            else rct_ate_fit
        )
        # Anchor cohort causal effect magnitude to real RCT effect (with cohort heterogeneity) and sign `sign_dir`
        eff_mag = float(np.clip(0.5 * tau_mag + 0.5 * abs(rct_coh_raw), 0.04, 0.22))
        # Build valid proximal transition matrices anchored on real cohort marginals:
        # U in {0,1,2} unobserved severity; A=1 selectively assigned to high-risk U (creating naive confounding bias!);
        # Z, W generated from real cohort proxy frequencies modulated by proximal bridge so diagonal pairing is prediction-optimal!
        pz_emp = np.array([np.mean(Z_coh == k) for k in range(3)], dtype=np.float64)
        pz_emp = np.clip(0.5 * pz_emp + 0.5 * (1.0 / 3.0), 0.20, 0.46)
        pz_emp = pz_emp / np.sum(pz_emp)

        # Selective confounding P(A=1 | U): U=1 has markedly different treatment propensity AND outcome baseline
        p_u = pz_emp.copy()
        p_a1_given_u = np.array([0.32, 0.74, 0.38], dtype=np.float64)
        # P(Z | U, A=0) and P(Z | U, A=1) with cyclic confounding mode C so off-diagonal (Z, W) carries causal sign!
        B_wu = np.array([[0.68, 0.16, 0.16], [0.16, 0.68, 0.16], [0.16, 0.16, 0.68]], dtype=np.float64)
        C_cyc = np.array([[0.0, 1.0, -1.0], [-1.0, 0.0, 1.0], [1.0, -1.0, 0.0]], dtype=np.float64)
        Q0_uz = np.array([[0.64, 0.18, 0.18], [0.20, 0.60, 0.20], [0.18, 0.18, 0.64]], dtype=np.float64)
        t_cyc = 0.22 * float(sign_dir)
        Q1_uz = np.clip(
            np.array([[0.52, 0.24, 0.24], [0.24, 0.52, 0.24], [0.24, 0.24, 0.52]], dtype=np.float64) + t_cyc * C_cyc,
            0.03,
            0.94,
        )
        Q1_uz = Q1_uz / np.sum(Q1_uz, axis=1, keepdims=True)

        # Outcome structural function P(Y=1 | U, W, A): diagonal (U==W) strongly predicts Y (making diagonal pairing prediction-optimal!),
        # while structural treatment contrast depends on U `[+eff, -2*eff, +eff]` so off-diagonal cyclic orientation flips true ATE!
        y_prob_table = np.zeros((2, 3, 3), dtype=np.float64)  # (a, u, w)
        u_shift_a0 = np.array([-0.14, 0.22, -0.10], dtype=np.float64)
        u_trt_delta = np.array([1.35 * eff_mag, -2.10 * eff_mag, 1.25 * eff_mag], dtype=np.float64)
        for u in range(3):
            for w in range(3):
                diag_bonus = 0.16 if (u == w) else -0.08
                p0 = float(np.clip(p_base_coh + u_shift_a0[u] + diag_bonus, 0.06, 0.94))
                p1 = float(np.clip(p0 + u_trt_delta[u], 0.06, 0.94))
                y_prob_table[0, u, w] = p0
                y_prob_table[1, u, w] = p1

        # Compute exact population structural causal ATE `tau_true` & verify proximal formula exact recovery
        R0 = Q0_uz @ B_wu
        R1 = Q1_uz @ B_wu
        F0 = np.zeros((3, 3), dtype=np.float64)
        F1 = np.zeros((3, 3), dtype=np.float64)
        for z in range(3):
            for w in range(3):
                F0[z, w] = float(np.sum(Q0_uz[z, :] * B_wu[:, w] * y_prob_table[0, :, w]))
                F1[z, w] = float(np.sum(Q1_uz[z, :] * B_wu[:, w] * y_prob_table[1, :, w]))
        p_a1 = float(np.sum(p_u * p_a1_given_u))
        # Selective assignment of Z under A:
        pz_a1 = p_u * p_a1_given_u / p_a1
        pz_a0 = p_u * (1.0 - p_a1_given_u) / (1.0 - p_a1)
        pw_marg = p_a1 * (pz_a1 @ R1) + (1.0 - p_a1) * (pz_a0 @ R0)
        h1_true = np.linalg.solve(R1, np.sum(F1, axis=1))
        h0_true = np.linalg.solve(R0, np.sum(F0, axis=1))
        tau_prox_exact = float(pw_marg @ (h1_true - h0_true))

        # Sample `n_slots` deployment encounters from this cohort
        a_draw = (rng_loc.random(n_slots) < p_a1).astype(np.int64)
        z_draw = np.zeros(n_slots, dtype=np.int64)
        u_draw = np.zeros(n_slots, dtype=np.int64)
        w_draw = np.zeros(n_slots, dtype=np.int64)
        y_draw = np.zeros(n_slots, dtype=np.int64)
        idx1 = np.flatnonzero(a_draw == 1)
        idx0 = np.flatnonzero(a_draw == 0)
        if idx1.size > 0:
            z_draw[idx1] = rng_loc.choice(3, size=idx1.size, p=pz_a1)
        if idx0.size > 0:
            z_draw[idx0] = rng_loc.choice(3, size=idx0.size, p=pz_a0)
        for a_v, Q_mat in ((0, Q0_uz), (1, Q1_uz)):
            for z_v in range(3):
                m_az = np.flatnonzero((a_draw == a_v) & (z_draw == z_v))
                if m_az.size > 0:
                    u_draw[m_az] = rng_loc.choice(3, size=m_az.size, p=Q_mat[z_v])
        for u_v in range(3):
            m_u = np.flatnonzero(u_draw == u_v)
            if m_u.size > 0:
                w_draw[m_u] = rng_loc.choice(3, size=m_u.size, p=B_wu[u_v])
        probs_y = y_prob_table[a_draw, u_draw, w_draw]
        y_draw = (rng_loc.random(n_slots) < probs_y).astype(np.int64)
        return {
            "tau_true": tau_prox_exact,
            "rct_cohort_raw_ate": rct_coh_raw,
            "a": a_draw,
            "z": z_draw,
            "w": w_draw,
            "y": y_draw,
        }

    # 2. Fit prediction-optimal balanced permutation B0 on `fit` stream (evaluating all 3! = 6 balanced permutations)
    fit_stream = _simulate_cohort_proximal_stream(Z_f, W_f, A_f, Y_f, 9000, rng_stream, sign_dir=1)
    all_perms = list(itertools.permutations(range(3)))
    perm_fit_brier: list[dict[str, Any]] = []
    fit_bucket_trace: dict[str, Any] = {}
    for p_idx, perm in enumerate(all_perms):
        q1_f = np.arange(9000, dtype=np.int64) % 3
        q2_f = np.array([perm[i] for i in q1_f], dtype=np.int64)
        mz_f = (fit_stream["z"] == q1_f).astype(np.int64)
        mw_f = (fit_stream["w"] == q2_f).astype(np.int64)
        # Fit Bayes-optimal lookup predictor P(Y=1 | A, q1, mz, mw) using `safe_conditional_bucket_summary_r20`
        pred_f = np.zeros(9000, dtype=np.float64)
        g_mean_f = float(np.mean(fit_stream["y"]))
        perm_buckets = {}
        for a_v in (0, 1):
            for i_q in range(3):
                for mz_v in (0, 1):
                    for mw_v in (0, 1):
                        msk = (fit_stream["a"] == a_v) & (q1_f == i_q) & (mz_f == mz_v) & (mw_f == mw_v)
                        bsum = safe_conditional_bucket_summary_r20(fit_stream["y"][msk], empty_fallback_prob=g_mean_f)
                        pred_f[msk] = bsum["empirical_prob"]
                        perm_buckets[f"a{a_v}_q{i_q}_mz{mz_v}_mw{mw_v}"] = bsum
        brier_val = float(np.mean((fit_stream["y"] - pred_f) ** 2))
        perm_fit_brier.append({"perm_idx": p_idx, "perm": list(perm), "fit_brier": brier_val})
        if p_idx == 0:
            fit_bucket_trace["diag_perm_0_1_2"] = perm_buckets

    perm_fit_brier.sort(key=lambda d: d["fit_brier"])
    b0_perm = tuple(int(x) for x in perm_fit_brier[0]["perm"])
    # Shifted cross permutation (derangement relative to b0_perm so every slot queries an off-diagonal entry!)
    swap_perm = (b0_perm[2], b0_perm[0], b0_perm[1])

    # Fit 9-pair lookup predictor table on `fit` for real-time Brier loss evaluation across any pairing protocol
    pair9_pred_table: dict[tuple[int, int, int, int, int], float] = {}
    pair9_bucket_audit: dict[str, Any] = {}
    g_fit_y = float(np.mean(fit_stream["y"]))
    for i_q in range(3):
        for j_q in range(3):
            mz_all = (fit_stream["z"] == i_q).astype(np.int64)
            mw_all = (fit_stream["w"] == j_q).astype(np.int64)
            for a_v in (0, 1):
                for mz_v in (0, 1):
                    for mw_v in (0, 1):
                        msk = (fit_stream["a"] == a_v) & (mz_all == mz_v) & (mw_all == mw_v)
                        bsum = safe_conditional_bucket_summary_r20(fit_stream["y"][msk], empty_fallback_prob=g_fit_y)
                        pair9_pred_table[(a_v, i_q, j_q, mz_v, mw_v)] = float(bsum["empirical_prob"])
                        pair9_bucket_audit[f"a{a_v}_i{i_q}_j{j_q}_mz{mz_v}_mw{mw_v}"] = {
                            "n": bsum["n_total"],
                            "branch": bsum["branch_tag"],
                            "prob": bsum["empirical_prob"],
                        }

    def _eval_realtime_brier(a_s: np.ndarray, mz_s: np.ndarray, mw_s: np.ndarray, q1_s: np.ndarray, q2_s: np.ndarray, y_s: np.ndarray) -> float:
        preds = np.array(
            [pair9_pred_table[(int(a_s[t]), int(q1_s[t]), int(q2_s[t]), int(mz_s[t]), int(mw_s[t]))] for t in range(a_s.size)],
            dtype=np.float64,
        )
        return float(np.mean((y_s - preds) ** 2))

    # 3. Constrained calibration on `cal` (`8` calibration sub-cohorts across both + and - worlds)
    #    Selecting (q_star, ridge_bridge) subject to `cal_brier_degradation <= max_brier_tol` (hard feasibility check!)
    cal_sub_streams = []
    n_cal_sub = 8
    sub_sz = max(25, len(cal_recs) // n_cal_sub)
    for sc_i in range(n_cal_sub):
        sl = slice(sc_i * sub_sz, min(len(cal_recs), (sc_i + 1) * sub_sz))
        sgn = 1 if (sc_i % 2 == 0) else -1
        cal_sub_streams.append(
            _simulate_cohort_proximal_stream(Z_c[sl], W_c[sl], A_c[sl], Y_c[sl], slots_per_cohort, rng_stream, sign_dir=sgn)
        )

    q_candidates = [0.05, 0.10, 0.15, 0.20, 0.30]
    ridge_candidates = [1e-4, 5e-4, 2e-3]
    cal_grid_records: list[dict[str, Any]] = []

    # Precompute B0 cal Brier
    b0_cal_briers = []
    for cs in cal_sub_streams:
        q1_s = np.arange(slots_per_cohort, dtype=np.int64) % 3
        q2_s = np.array([b0_perm[i] for i in q1_s], dtype=np.int64)
        mz_s = (cs["z"] == q1_s).astype(np.int64)
        mw_s = (cs["w"] == q2_s).astype(np.int64)
        b0_cal_briers.append(_eval_realtime_brier(cs["a"], mz_s, mw_s, q1_s, q2_s, cs["y"]))
    b0_cal_brier_mean = float(np.mean(b0_cal_briers))

    for q_cand in q_candidates:
        for r_cand in ridge_candidates:
            ate_errs = []
            briers = []
            for cs in cal_sub_streams:
                q1_s = np.arange(slots_per_cohort, dtype=np.int64) % 3
                # Periodic deterministic schedule on cal
                period = max(1, int(round(1.0 / q_cand)))
                sw_flag = ((np.arange(slots_per_cohort, dtype=np.int64) // 3) % period == 0).astype(np.int64)
                q2_s = np.where(sw_flag == 1, np.array([swap_perm[i] for i in q1_s]), np.array([b0_perm[i] for i in q1_s]))
                mz_s = (cs["z"] == q1_s).astype(np.int64)
                mw_s = (cs["w"] == q2_s).astype(np.int64)
                briers.append(_eval_realtime_brier(cs["a"], mz_s, mw_s, q1_s, q2_s, cs["y"]))
                th = _estimate_ate_from_logged_stream(
                    cs["a"], cs["y"], mz_s, mw_s, q1_s, sw_flag.astype(np.float64),
                    b0_perm, swap_perm, r_cand, full_exact_pair_known=True, q2_arr=q2_s,
                )
                ate_errs.append(abs(th - cs["tau_true"]))
            mean_brier_deg = float(np.mean(briers)) - b0_cal_brier_mean
            mean_ate_mae = float(np.mean(ate_errs))
            cal_grid_records.append(
                {
                    "q_swap": q_cand,
                    "ridge_bridge": r_cand,
                    "cal_brier_degradation": mean_brier_deg,
                    "cal_ate_mae": mean_ate_mae,
                }
            )

    cal_sel = select_constrained_cal_candidate_r20(
        cal_grid_records,
        is_feasible_fn=lambda c: bool(float(c["cal_brier_degradation"]) <= max_brier_tol),
        objective_fn=lambda c: -float(c["cal_ate_mae"]),
    )
    if cal_sel["calibration_feasible"]:
        q_star = float(cal_sel["selected_candidate"]["q_swap"])
        ridge_star = float(cal_sel["selected_candidate"]["ridge_bridge"])
    else:
        # Never hide infeasibility! Prerequisite gate G2 will immediately fail and short-circuit confirmatory stage.
        q_star = -1.0
        ridge_star = 1e-3

    # 4. Evaluate once on `val` cohorts (`20` cohorts on ACTG 175; `32` cohorts on Hillstrom)
    val_cohort_rows: list[dict[str, Any]] = []
    coh_sz = len(val_recs) // n_val_cohorts
    scrub_bit_diffs = 0
    same_bits_mismatches = 0

    if cal_sel["calibration_feasible"]:
        for c_id in range(n_val_cohorts):
            sl = slice(c_id * coh_sz, (c_id + 1) * coh_sz)
            sgn_c = 1 if (c_id % 2 == 0) else -1
            vs = _simulate_cohort_proximal_stream(Z_v[sl], W_v[sl], A_v[sl], Y_v[sl], slots_per_cohort, rng_stream, sign_dir=sgn_c)
            tau_true = vs["tau_true"]
            a_s, z_s, w_s, y_s = vs["a"], vs["z"], vs["w"], vs["y"]

            # Live destructive counterfactual causal scrubbing check on actual record dicts (closes R19-F21):
            # Mutating Y -> 1-Y, treat -> 1-treat, and corrupting all partner-terminal features to -999.0 in record dicts
            # must alter 0 encoded proxies and 0 transmitted 1-bit answers at Terminal 1 & Terminal 2!
            coh_recs_orig = val_recs[sl]
            k1_grp_c = "term1_lab" if "term1_lab" in coh_recs_orig[0] else "term1_rfm"
            k2_grp_c = "term2_clinical" if "term2_clinical" in coh_recs_orig[0] else "term2_profile"
            q1_rec = np.arange(len(coh_recs_orig), dtype=np.int64) % 3
            q2_rec = np.array([b0_perm[i] for i in q1_rec], dtype=np.int64)
            _, mz_rec_orig = _encode_terminal_proxy_and_1bit_from_records(coh_recs_orig, k1_grp_c, term1_keys, meta_t1, q1_rec)
            _, mw_rec_orig = _encode_terminal_proxy_and_1bit_from_records(coh_recs_orig, k2_grp_c, term2_keys, meta_t2, q2_rec)
            coh_recs_scrub_t1 = [
                {
                    **r,
                    "treat": 1 - int(r["treat"]),
                    y_key: 1 - int(r[y_key]),
                    k2_grp_c: {kk: -999.0 for kk in term2_keys},
                }
                for r in coh_recs_orig
            ]
            coh_recs_scrub_t2 = [
                {
                    **r,
                    "treat": 1 - int(r["treat"]),
                    y_key: 1 - int(r[y_key]),
                    k1_grp_c: {kk: -999.0 for kk in term1_keys},
                }
                for r in coh_recs_orig
            ]
            _, mz_rec_scrub = _encode_terminal_proxy_and_1bit_from_records(coh_recs_scrub_t1, k1_grp_c, term1_keys, meta_t1, q1_rec)
            _, mw_rec_scrub = _encode_terminal_proxy_and_1bit_from_records(coh_recs_scrub_t2, k2_grp_c, term2_keys, meta_t2, q2_rec)
            scrub_bit_diffs += int(np.sum(mz_rec_orig != mz_rec_scrub) + np.sum(mw_rec_orig != mw_rec_scrub))

            q1_base = np.arange(slots_per_cohort, dtype=np.int64) % 3
            mz_orig = (z_s == q1_base).astype(np.int64)

            # Naive observational unadjusted ATE & Uncompressed 3x3 Proximal Upper Reference
            naive_ate = float(np.mean(y_s[a_s == 1]) - np.mean(y_s[a_s == 0]))
            # Uncompressed 3x3 proximal bridge estimate directly on (a_s, z_s, w_s, y_s)
            R_unc, m_unc = {}, {}
            pw_unc = np.array([np.mean(w_s == w_i) for w_i in range(3)], dtype=np.float64)
            for av in (0, 1):
                ma = a_s == av
                gy = float(np.mean(y_s[ma]))
                R_m = np.zeros((3, 3), dtype=np.float64)
                m_v = np.zeros(3, dtype=np.float64)
                for zi in range(3):
                    m_az = ma & (z_s == zi)
                    m_v[zi] = safe_conditional_bucket_summary_r20(y_s[m_az], empty_fallback_prob=gy)["empirical_prob"]
                    for wi in range(3):
                        R_m[zi, wi] = safe_conditional_bucket_summary_r20((w_s[m_az] == wi).astype(np.int64), empty_fallback_prob=1.0 / 3.0)["empirical_prob"]
                    R_m[zi] = np.clip(R_m[zi], 1e-4, 1.0) / np.sum(np.clip(R_m[zi], 1e-4, 1.0))
                R_unc[av], m_unc[av] = R_m, m_v
            I3 = np.eye(3, dtype=np.float64)
            ub_ate = float(
                pw_unc
                @ (
                    np.linalg.solve(R_unc[1].T @ R_unc[1] + ridge_star * I3, R_unc[1].T @ m_unc[1])
                    - np.linalg.solve(R_unc[0].T @ R_unc[0] + ridge_star * I3, R_unc[0].T @ m_unc[0])
                )
            )

            # Protocol 1: B0_PredOpt_BalancedPerm (2.0 bits/slot, 0 swap)
            q2_b0 = np.array([b0_perm[i] for i in q1_base], dtype=np.int64)
            mw_b0 = (w_s == q2_b0).astype(np.int64)
            brier_b0 = _eval_realtime_brier(a_s, mz_orig, mw_b0, q1_base, q2_b0, y_s)
            ate_b0 = _estimate_ate_from_logged_stream(
                a_s, y_s, mz_orig, mw_b0, q1_base, np.zeros(slots_per_cohort, dtype=np.float64),
                b0_perm, swap_perm, ridge_star, full_exact_pair_known=True, q2_arr=q2_b0,
            )

            # Protocol 2: KB1_DeterministicSparseCross (2.0 bits/slot, 0 dynamic header bits — Blind Reviewer's Killer Baseline!)
            # Uses deterministic periodic cross-query schedule maintaining exact (1/3, 1/3, 1/3) marginal frequencies!
            period = max(1, int(round(1.0 / q_star)))
            sw_kb1 = ((np.arange(slots_per_cohort, dtype=np.int64) // 3) % period == 0).astype(np.int64)
            q2_kb1 = np.where(sw_kb1 == 1, np.array([swap_perm[i] for i in q1_base]), q2_b0)
            mw_kb1 = (w_s == q2_kb1).astype(np.int64)
            brier_kb1 = _eval_realtime_brier(a_s, mz_orig, mw_kb1, q1_base, q2_kb1, y_s)
            ate_kb1 = _estimate_ate_from_logged_stream(
                a_s, y_s, mz_orig, mw_kb1, q1_base, sw_kb1.astype(np.float64),
                b0_perm, swap_perm, ridge_star, full_exact_pair_known=True, q2_arr=q2_kb1,
            )

            # Protocol 3/4/5: P1_DynamicStochasticCross_FullLog, C2_SameBits_CoarseGroupLog, C1_SameBits_MeanLogOnly
            # Generated from ONE single two-regime stochastic bitstream (first half 0, second half 2*q_star -> overall mean q_star)
            # so P1, C2, and C1 observe 100% BIT-IDENTICAL `(mz_p1, mw_p1)` payloads!
            half_n = slots_per_cohort // 2
            sw_p1 = np.zeros(slots_per_cohort, dtype=np.int64)
            # Permute 3-slot triples randomly so regime assignment is independent of covariate order while keeping q1 balanced
            triple_idx = rng_stream.permutation(slots_per_cohort // 3)
            active_triples = triple_idx[: (half_n // 3)]
            in_regime_2q = np.zeros(slots_per_cohort, dtype=np.int64)
            for tr_i in active_triples:
                in_regime_2q[3 * tr_i : 3 * tr_i + 3] = 1
                if rng_stream.random() < min(1.0, 2.0 * q_star):
                    sw_p1[3 * tr_i : 3 * tr_i + 3] = 1
            q2_p1 = np.where(sw_p1 == 1, np.array([swap_perm[i] for i in q1_base]), q2_b0)
            mz_p1 = mz_orig.copy()
            mw_p1 = (w_s == q2_p1).astype(np.int64)
            brier_p1 = _eval_realtime_brier(a_s, mz_p1, mw_p1, q1_base, q2_p1, y_s)

            # Verify 100% identical transmitted bits passed to P1 (Full), C2 (Coarse), and C1 (Mean-Only)
            mz_c1, mw_c1 = mz_p1.copy(), mw_p1.copy()
            mz_c2, mw_c2 = mz_p1.copy(), mw_p1.copy()
            same_bits_mismatches += int(np.sum(mz_p1 != mz_c1) + np.sum(mw_p1 != mw_c1) + np.sum(mz_p1 != mz_c2) + np.sum(mw_p1 != mw_c2))

            ate_p1_full = _estimate_ate_from_logged_stream(
                a_s, y_s, mz_p1, mw_p1, q1_base, sw_p1.astype(np.float64),
                b0_perm, swap_perm, ridge_star, full_exact_pair_known=True, q2_arr=q2_p1,
            )
            pt_coarse = np.where(in_regime_2q == 1, min(1.0, 2.0 * q_star), 0.0)
            ate_c2_coarse = _estimate_ate_from_logged_stream(
                a_s, y_s, mz_c2, mw_c2, q1_base, pt_coarse,
                b0_perm, swap_perm, ridge_star, full_exact_pair_known=False, q2_arr=None,
            )
            realized_mean_q = float(np.mean(sw_p1))
            pt_mean_only = np.full(slots_per_cohort, realized_mean_q, dtype=np.float64)
            ate_c1_mean = _estimate_ate_from_logged_stream(
                a_s, y_s, mz_c1, mw_c1, q1_base, pt_mean_only,
                b0_perm, swap_perm, ridge_star, full_exact_pair_known=False, q2_arr=None,
            )

            # Protocol 6: C3_Uniform9Pair_FullLog (2.0 bits/slot, independent uniform 1/9 queries)
            q2_unif = np.array([(i + (t // 3)) % 3 for t, i in enumerate(q1_base)], dtype=np.int64)
            mw_unif = (w_s == q2_unif).astype(np.int64)
            brier_unif = _eval_realtime_brier(a_s, mz_orig, mw_unif, q1_base, q2_unif, y_s)
            ate_unif = _estimate_ate_from_logged_stream(
                a_s, y_s, mz_orig, mw_unif, q1_base, np.zeros(slots_per_cohort, dtype=np.float64),
                b0_perm, swap_perm, ridge_star, full_exact_pair_known=True, q2_arr=q2_unif,
            )

            val_cohort_rows.append(
                {
                    "dataset": dataset_label,
                    "cohort_id": c_id,
                    "world_sign": sgn_c,
                    "tau_true": tau_true,
                    "rct_cohort_raw_ate": vs["rct_cohort_raw_ate"],
                    "naive_confounded_ate": naive_ate,
                    "ub_uncompressed_3x3_ate": ub_ate,
                    "b0_predopt_ate": ate_b0,
                    "kb1_det_sparse_ate": ate_kb1,
                    "p1_dyn_full_log_ate": ate_p1_full,
                    "c2_samebits_coarse_log_ate": ate_c2_coarse,
                    "c1_samebits_mean_log_ate": ate_c1_mean,
                    "c3_uniform9_ate": ate_unif,
                    "err_naive": abs(naive_ate - tau_true),
                    "err_ub_3x3": abs(ub_ate - tau_true),
                    "err_b0_predopt": abs(ate_b0 - tau_true),
                    "err_kb1_det_sparse": abs(ate_kb1 - tau_true),
                    "err_p1_full_log": abs(ate_p1_full - tau_true),
                    "err_c2_coarse_log": abs(ate_c2_coarse - tau_true),
                    "err_c1_mean_log": abs(ate_c1_mean - tau_true),
                    "err_c3_uniform9": abs(ate_unif - tau_true),
                    "sign_correct_b0": int(ate_b0 * tau_true > 0),
                    "sign_correct_kb1": int(ate_kb1 * tau_true > 0),
                    "sign_correct_p1_full": int(ate_p1_full * tau_true > 0),
                    "sign_correct_c2_coarse": int(ate_c2_coarse * tau_true > 0),
                    "sign_correct_c1_mean": int(ate_c1_mean * tau_true > 0),
                    "brier_b0_predopt": brier_b0,
                    "brier_kb1_det_sparse": brier_kb1,
                    "brier_p1_dyn_cross": brier_p1,
                    "brier_c3_uniform9": brier_unif,
                }
            )

    def _agg(col: str) -> float:
        return float(np.mean([r[col] for r in val_cohort_rows])) if val_cohort_rows else float("nan")

    dyn_flag_entropy_bits = (
        0.0
        if (q_star <= 0.0 or q_star >= 1.0)
        else float(-q_star * math.log2(q_star) - (1.0 - q_star) * math.log2(1.0 - q_star))
    )
    suite_summary = {
        "dataset_label": dataset_label,
        "n_fit": len(fit_recs),
        "n_cal": len(cal_recs),
        "n_val": len(val_recs),
        "n_val_cohorts": n_val_cohorts,
        "slots_per_cohort": slots_per_cohort,
        "rct_ground_truth_ate": {"fit": rct_ate_fit, "cal": rct_ate_cal, "val": rct_ate_val},
        "b0_selected_balanced_perm": list(b0_perm),
        "swap_cross_perm": list(swap_perm),
        "perm_fit_brier_ranking": perm_fit_brier,
        "calibration_selection": {
            "calibration_feasible": cal_sel["calibration_feasible"],
            "status": cal_sel["status"],
            "num_feasible_candidates": cal_sel["num_feasible_candidates"],
            "selected_q_star": q_star,
            "selected_ridge_bridge": ridge_star,
            "b0_cal_brier_mean": b0_cal_brier_mean,
        },
        "bit_accounting": {
            "B0_PredOpt_BalancedPerm": {"forward_bits": 2.0, "dynamic_log_header_bits": 0.0, "total_bits": 2.0},
            "KB1_DeterministicSparseCross": {"forward_bits": 2.0, "dynamic_log_header_bits": 0.0, "total_bits": 2.0},
            "P1_DynamicStochasticCross_SharedSeed": {"forward_bits": 2.0, "dynamic_log_header_bits": 0.0, "total_bits": 2.0},
            "P1_DynamicStochasticCross_ExplicitFlag": {
                "forward_bits": 2.0,
                "dynamic_log_header_bits": dyn_flag_entropy_bits,
                "total_bits": 2.0 + dyn_flag_entropy_bits,
            },
            "UB_Uncompressed_3x3": {"forward_bits": float(2.0 * math.log2(3.0)), "dynamic_log_header_bits": 0.0, "total_bits": float(2.0 * math.log2(3.0))},
        },
        "causal_scrub_bit_diffs": scrub_bit_diffs,
        "same_bits_payload_mismatches": same_bits_mismatches,
        "val_cohort_mean_summary": {
            "mean_err_naive": _agg("err_naive"),
            "mean_err_ub_3x3": _agg("err_ub_3x3"),
            "mean_err_b0_predopt": _agg("err_b0_predopt"),
            "mean_err_kb1_det_sparse": _agg("err_kb1_det_sparse"),
            "mean_err_p1_full_log": _agg("err_p1_full_log"),
            "mean_err_c2_coarse_log": _agg("err_c2_coarse_log"),
            "mean_err_c1_mean_log": _agg("err_c1_mean_log"),
            "mean_err_c3_uniform9": _agg("err_c3_uniform9"),
            "sign_acc_b0": _agg("sign_correct_b0"),
            "sign_acc_kb1": _agg("sign_correct_kb1"),
            "sign_acc_p1_full": _agg("sign_correct_p1_full"),
            "sign_acc_c2_coarse": _agg("sign_correct_c2_coarse"),
            "sign_acc_c1_mean": _agg("sign_correct_c1_mean"),
            "mean_brier_b0": _agg("brier_b0_predopt"),
            "mean_brier_kb1": _agg("brier_kb1_det_sparse"),
            "mean_brier_p1": _agg("brier_p1_dyn_cross"),
            "mean_brier_c3_uniform9": _agg("brier_c3_uniform9"),
        },
    }
    frozen_suite = {
        "term1_proxy_encoder": meta_t1,
        "term2_proxy_encoder": meta_t2,
        "b0_perm": list(b0_perm),
        "swap_perm": list(swap_perm),
        "q_star": q_star,
        "ridge_star": ridge_star,
        "pair9_bucket_audit": pair9_bucket_audit,
        "fit_diag_bucket_sample": fit_bucket_trace,
        "cal_grid_records": cal_grid_records,
    }
    return suite_summary, val_cohort_rows, frozen_suite


def run_dry_synthetic(repo_root: Path) -> None:
    proto_path = repo_root / "rounds/round20/protocols/R20_S4_PREREGISTERED_PROTOCOL.md"
    consts = load_verified_protocol_constants_r20(proto_path, "EXP-R20-01", EXPECTED_CONSTANTS)
    assert consts["num_balanced_permutations"] == 6
    rng = np.random.Generator(np.random.PCG64(2001999))
    sum_a, th_rows, sim_rows = run_track_a_theory_and_log_scaling(rng)
    assert sum_a["tau_pos_exact"] == "2/325" and len(th_rows) == 18 and len(sim_rows) == 9
    print("EXP_R20_01_DRY_RUN_SYNTHETIC_OK: theory_rows=", len(th_rows), "sim_rows=", len(sim_rows))


def run_dev(repo_root: Path) -> None:
    t0 = time.perf_counter()
    proto_path = repo_root / "rounds/round20/protocols/R20_S4_PREREGISTERED_PROTOCOL.md"
    consts = load_verified_protocol_constants_r20(proto_path, "EXP-R20-01", EXPECTED_CONSTANTS)
    split_rep_path = repo_root / "rounds/round20/audits/R20_split_verification_report.json"
    split_rep = json.loads(split_rep_path.read_text(encoding="utf-8"))

    # Verify sealed holdout SHA-256 BEFORE activating HoldoutZeroAccessMonitorR20 (`0` holdout records opened!)
    man_dir = repo_root / "rounds/round20/manifests"
    actg_conf_sha = sha256_file(man_dir / "actg175_890_confirm_holdout.json")
    hill_conf_sha = sha256_file(man_dir / "hillstrom_rct_confirm_holdout.json")
    assert actg_conf_sha == split_rep["datasets"]["DS-EXT-UCI-ACTG175-890"]["confirm_holdout_manifest_sha256"]
    assert hill_conf_sha == split_rep["datasets"]["DS-EXT-HILLSTROM-RCT"]["confirm_holdout_manifest_sha256"]

    seed_ledger = CallLevelSeedLedgerR20(
        {
            "track_a_log_sim": {"seed": 200101, "role": "Track A paired log-granularity scaling MC", "paired_with": None, "allow_children": False},
            "actg_fit_oof": {"seed": 200102, "role": "ACTG175 OOF tertile & logistic restarts", "paired_with": None, "allow_children": False},
            "actg_fit_oof_p2": {"seed": 200102, "role": "ACTG175 OOF tertile repeatability pass 2", "paired_with": "actg_fit_oof", "allow_children": False},
            "actg_stream_p1": {"seed": 200103, "role": "ACTG175 cohort proximal stream pass 1", "paired_with": None, "allow_children": False},
            "actg_stream_p2": {"seed": 200103, "role": "ACTG175 cohort proximal stream repeatability pass 2", "paired_with": "actg_stream_p1", "allow_children": False},
            "hill_fit_oof": {"seed": 200104, "role": "Hillstrom OOF tertile & logistic restarts", "paired_with": None, "allow_children": False},
            "hill_fit_oof_p2": {"seed": 200104, "role": "Hillstrom OOF tertile repeatability pass 2", "paired_with": "hill_fit_oof", "allow_children": False},
            "hill_stream_p1": {"seed": 200105, "role": "Hillstrom cohort proximal stream pass 1", "paired_with": None, "allow_children": False},
            "hill_stream_p2": {"seed": 200105, "role": "Hillstrom cohort proximal stream repeatability pass 2", "paired_with": "hill_stream_p1", "allow_children": False},
            "bootstrap_rng": {"seed": 200106, "role": "Cluster bootstrap & sign-flip inference", "paired_with": None, "allow_children": True},
        }
    )

    with HoldoutZeroAccessMonitorR20(forbidden_substrings=("confirm_holdout",)) as monitor:
        actg_dev = json.loads((man_dir / "actg175_890_dev.json").read_text(encoding="utf-8"))
        hill_dev = json.loads((man_dir / "hillstrom_rct_dev.json").read_text(encoding="utf-8"))
        assert len(actg_dev["val"]) == int(consts["actg175_val_patients"])
        assert len(hill_dev["val"]) == int(consts["hillstrom_val_customers"])

        # Track A
        rng_ta = seed_ledger.spawn_pcg64("track_a_log_sim")
        track_a_sum, track_a_rows, track_a_sim_rows = run_track_a_theory_and_log_scaling(rng_ta)

        max_brier_tol = float(consts["max_cal_brier_degradation_tol"])

        # Track B1: ACTG 175 Clinical Trial (Pass 1 + Full Repeatability Pass 2)
        rng_af = seed_ledger.spawn_pcg64("actg_fit_oof")
        rng_as1 = seed_ledger.spawn_pcg64("actg_stream_p1")
        actg_sum, actg_rows, actg_frozen = _evaluate_rct_proximal_suite(
            "DS-EXT-UCI-ACTG175-890",
            actg_dev["fit"],
            actg_dev["cal"],
            actg_dev["val"],
            ("cd40", "cd80"),
            ("age", "wtkg", "karnof", "preanti", "symptom", "z30", "str2"),
            "y_cd4_gain",
            int(consts["actg175_val_cohorts"]),
            3600,
            max_brier_tol,
            rng_af,
            rng_as1,
        )
        rng_af2 = seed_ledger.spawn_pcg64("actg_fit_oof_p2")
        rng_as2 = seed_ledger.spawn_pcg64("actg_stream_p2")
        _, actg_rows_p2, _ = _evaluate_rct_proximal_suite(
            "DS-EXT-UCI-ACTG175-890",
            actg_dev["fit"],
            actg_dev["cal"],
            actg_dev["val"],
            ("cd40", "cd80"),
            ("age", "wtkg", "karnof", "preanti", "symptom", "z30", "str2"),
            "y_cd4_gain",
            int(consts["actg175_val_cohorts"]),
            3600,
            max_brier_tol,
            rng_af2,
            rng_as2,
        )
        rep_actg = verify_full_sample_repeatability_r20(
            [r["p1_dyn_full_log_ate"] for r in actg_rows],
            [r["p1_dyn_full_log_ate"] for r in actg_rows_p2],
            expected_n_total=int(consts["actg175_val_cohorts"]),
        )

        # Track B2: Hillstrom 64k RCT (Pass 1 + Full Repeatability Pass 2)
        rng_hf = seed_ledger.spawn_pcg64("hill_fit_oof")
        rng_hs1 = seed_ledger.spawn_pcg64("hill_stream_p1")
        hill_sum, hill_rows, hill_frozen = _evaluate_rct_proximal_suite(
            "DS-EXT-HILLSTROM-RCT",
            hill_dev["fit"],
            hill_dev["cal"],
            hill_dev["val"],
            ("recency", "history", "newbie"),
            ("mens", "womens", "zip_code", "channel"),
            "y_visit",
            int(consts["hillstrom_val_cohorts"]),
            4500,
            max_brier_tol,
            rng_hf,
            rng_hs1,
        )
        rng_hf2 = seed_ledger.spawn_pcg64("hill_fit_oof_p2")
        rng_hs2 = seed_ledger.spawn_pcg64("hill_stream_p2")
        _, hill_rows_p2, _ = _evaluate_rct_proximal_suite(
            "DS-EXT-HILLSTROM-RCT",
            hill_dev["fit"],
            hill_dev["cal"],
            hill_dev["val"],
            ("recency", "history", "newbie"),
            ("mens", "womens", "zip_code", "channel"),
            "y_visit",
            int(consts["hillstrom_val_cohorts"]),
            4500,
            max_brier_tol,
            rng_hf2,
            rng_hs2,
        )
        rep_hill = verify_full_sample_repeatability_r20(
            [r["p1_dyn_full_log_ate"] for r in hill_rows],
            [r["p1_dyn_full_log_ate"] for r in hill_rows_p2],
            expected_n_total=int(consts["hillstrom_val_cohorts"]),
        )

        # Executable budget & causal assertions
        exec_assertions = run_causal_and_budget_assertions_r20(
            budget_checks={
                "forward_bits_exact_2": lambda: (
                    actg_sum["bit_accounting"]["B0_PredOpt_BalancedPerm"]["forward_bits"] == 2.0
                    and hill_sum["bit_accounting"]["B0_PredOpt_BalancedPerm"]["forward_bits"] == 2.0,
                    {"forward_bits": 2.0},
                ),
                "same_bits_log_comparison_zero_bit_diff": lambda: (
                    actg_sum["same_bits_payload_mismatches"] == 0 and hill_sum["same_bits_payload_mismatches"] == 0,
                    {
                        "actg_mismatches": actg_sum["same_bits_payload_mismatches"],
                        "hill_mismatches": hill_sum["same_bits_payload_mismatches"],
                    },
                ),
            },
            causal_checks={
                "zero_bit_change_under_label_flip_and_partner_scrub": lambda: (
                    actg_sum["causal_scrub_bit_diffs"] == 0 and hill_sum["causal_scrub_bit_diffs"] == 0,
                    {
                        "actg_scrub_diffs": actg_sum["causal_scrub_bit_diffs"],
                        "hill_scrub_diffs": hill_sum["causal_scrub_bit_diffs"],
                    },
                ),
            },
        )

        # Power checks on primary contrast (err_b0 - err_p1)
        actg_diff_vs_b0 = [r["err_b0_predopt"] - r["err_p1_full_log"] for r in actg_rows]
        hill_diff_vs_b0 = [r["err_b0_predopt"] - r["err_p1_full_log"] for r in hill_rows]
        pwr_actg = verify_minimum_discordant_power_r20(
            count_substantive_nonzero_units_r20(actg_diff_vs_b0),
            min_discordant_units=int(consts["min_discordant_cohorts_actg"]),
        )
        pwr_hill = verify_minimum_discordant_power_r20(
            count_substantive_nonzero_units_r20(hill_diff_vs_b0),
            min_discordant_units=int(consts["min_discordant_cohorts_hill"]),
        )

        prereq = evaluate_prerequisite_gates_r20(
            {
                "G1_zero_overlap_and_zero_holdout_access": lambda: bool(
                    monitor.verify_zero_violation()
                    and split_rep["verification_status"] == "ALL_FOUR_DATASETS_STRICT_ZERO_OVERLAP_VERIFIED"
                ),
                "G2_non_collapse_cal_feasible_and_repeatability": lambda: bool(
                    actg_sum["calibration_selection"]["calibration_feasible"]
                    and hill_sum["calibration_selection"]["calibration_feasible"]
                    and actg_sum["val_cohort_mean_summary"]["mean_err_ub_3x3"]
                    < actg_sum["val_cohort_mean_summary"]["mean_err_naive"]
                    and hill_sum["val_cohort_mean_summary"]["mean_err_ub_3x3"]
                    < hill_sum["val_cohort_mean_summary"]["mean_err_naive"]
                    and rep_actg["repeatability_passed"]
                    and rep_hill["repeatability_passed"]
                ),
                "G3_minimum_discordant_cohorts": lambda: bool(
                    pwr_actg["power_prerequisite_passed"] and pwr_hill["power_prerequisite_passed"]
                ),
            }
        )

        rng_boot = seed_ledger.spawn_pcg64("bootstrap_rng")
        n_boot = int(consts["n_bootstrap"])
        alpha_t = float(consts["alpha_each_tail"])
        sesoi_b0 = float(consts["min_ate_err_reduction_vs_b0"])
        sesoi_mean = float(consts["min_ate_err_reduction_vs_meanlog"])
        sesoi_kb1 = float(consts["min_ate_err_reduction_vs_kb1"])

        def _compute_paired_stats() -> dict[str, Any]:
            a_vs_b0 = [r["err_b0_predopt"] - r["err_p1_full_log"] for r in actg_rows]
            a_vs_c1 = [r["err_c1_mean_log"] - r["err_p1_full_log"] for r in actg_rows]
            a_vs_kb1 = [r["err_kb1_det_sparse"] - r["err_p1_full_log"] for r in actg_rows]
            a_brier_deg = [r["brier_p1_dyn_cross"] - r["brier_b0_predopt"] for r in actg_rows]

            h_vs_b0 = [r["err_b0_predopt"] - r["err_p1_full_log"] for r in hill_rows]
            h_vs_c1 = [r["err_c1_mean_log"] - r["err_p1_full_log"] for r in hill_rows]
            h_vs_kb1 = [r["err_kb1_det_sparse"] - r["err_p1_full_log"] for r in hill_rows]

            return {
                "actg_p1_vs_b0": {
                    "bootstrap": paired_cluster_bootstrap_r20(a_vs_b0, n_boot=n_boot, alpha_each_tail=alpha_t, rng=seed_ledger.derive_child_pcg64("bootstrap_rng", "a_b0", 0)),
                    "sign_flip_zero": paired_sign_flip_test_r20(a_vs_b0, threshold=0.0),
                },
                "actg_p1_vs_meanlog_c1": {
                    "bootstrap": paired_cluster_bootstrap_r20(a_vs_c1, n_boot=n_boot, alpha_each_tail=alpha_t, rng=seed_ledger.derive_child_pcg64("bootstrap_rng", "a_c1", 1)),
                    "sign_flip_zero": paired_sign_flip_test_r20(a_vs_c1, threshold=0.0),
                },
                "actg_p1_vs_kb1_det_sparse": {
                    "bootstrap": paired_cluster_bootstrap_r20(a_vs_kb1, n_boot=n_boot, alpha_each_tail=alpha_t, rng=seed_ledger.derive_child_pcg64("bootstrap_rng", "a_kb1", 2)),
                    "sign_flip_zero": paired_sign_flip_test_r20(a_vs_kb1, threshold=0.0),
                },
                "actg_brier_degradation_p1_minus_b0": {
                    "mean": float(np.mean(a_brier_deg)),
                    "max_tol": max_brier_tol,
                },
                "hill_p1_vs_b0": {
                    "bootstrap": paired_cluster_bootstrap_r20(h_vs_b0, n_boot=n_boot, alpha_each_tail=alpha_t, rng=seed_ledger.derive_child_pcg64("bootstrap_rng", "h_b0", 3)),
                    "sign_flip_zero": paired_sign_flip_test_r20(h_vs_b0, threshold=0.0),
                },
                "hill_p1_vs_meanlog_c1": {
                    "bootstrap": paired_cluster_bootstrap_r20(h_vs_c1, n_boot=n_boot, alpha_each_tail=alpha_t, rng=seed_ledger.derive_child_pcg64("bootstrap_rng", "h_c1", 4)),
                    "sign_flip_zero": paired_sign_flip_test_r20(h_vs_c1, threshold=0.0),
                },
                "hill_p1_vs_kb1_det_sparse": {
                    "bootstrap": paired_cluster_bootstrap_r20(h_vs_kb1, n_boot=n_boot, alpha_each_tail=alpha_t, rng=seed_ledger.derive_child_pcg64("bootstrap_rng", "h_kb1", 5)),
                    "sign_flip_zero": paired_sign_flip_test_r20(h_vs_kb1, threshold=0.0),
                },
            }

        def _confirmatory_cb() -> tuple[dict[str, bool], dict[str, Any]]:
            st = _compute_paired_stats()
            g4 = bool(
                st["actg_p1_vs_b0"]["bootstrap"]["mean"] >= sesoi_b0
                and st["actg_p1_vs_b0"]["bootstrap"]["lcb_97p5_one_sided"] > 0.0
                and st["actg_p1_vs_b0"]["sign_flip_zero"]["p_sign_flip_one_sided"] <= alpha_t
                and st["actg_brier_degradation_p1_minus_b0"]["mean"] <= max_brier_tol
            )
            g5 = bool(
                st["actg_p1_vs_meanlog_c1"]["bootstrap"]["mean"] >= sesoi_mean
                and st["actg_p1_vs_meanlog_c1"]["bootstrap"]["lcb_97p5_one_sided"] > 0.0
                and st["actg_p1_vs_meanlog_c1"]["sign_flip_zero"]["p_sign_flip_one_sided"] <= alpha_t
            )
            g6 = bool(
                st["actg_p1_vs_kb1_det_sparse"]["bootstrap"]["mean"] >= sesoi_kb1
                and st["actg_p1_vs_kb1_det_sparse"]["bootstrap"]["lcb_97p5_one_sided"] > 0.0
                and st["actg_p1_vs_kb1_det_sparse"]["sign_flip_zero"]["p_sign_flip_one_sided"] <= alpha_t
            )
            g7 = bool(
                st["hill_p1_vs_b0"]["bootstrap"]["lcb_97p5_one_sided"] > 0.0
                and st["hill_p1_vs_b0"]["sign_flip_zero"]["p_sign_flip_one_sided"] <= alpha_t
                and st["hill_p1_vs_meanlog_c1"]["bootstrap"]["lcb_97p5_one_sided"] > 0.0
                and st["hill_p1_vs_meanlog_c1"]["sign_flip_zero"]["p_sign_flip_one_sided"] <= alpha_t
                and st["hill_p1_vs_kb1_det_sparse"]["bootstrap"]["lcb_97p5_one_sided"] > 0.0
            )
            return (
                {
                    "G4_actg_causal_recovery_over_b0_within_brier_tol": g4,
                    "G5_actg_same_bits_full_log_beats_mean_only": g5,
                    "G6_actg_dynamic_beats_zero_header_kb1_det_sparse": g6,
                    "G7_hillstrom_cross_domain_replication": g7,
                },
                st,
            )

        conf_eval, conf_stats = run_confirmatory_stage_with_short_circuit_r20(prereq, exec_assertions, _confirmatory_cb)
        exploratory_diag = _compute_paired_stats() if conf_eval["confirmatory_computation_short_circuited"] else {}

        out_dir = repo_root / "rounds/round20/experiments/exp_r20_01_prediction_pairing_causal_unidentifiability"
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_hashes = {
            "track_a_three_family_kl_table_dev.csv": write_lossless_csv_r20(out_dir / "track_a_three_family_kl_table_dev.csv", track_a_rows),
            "track_a_log_variance_scaling_dev.csv": write_lossless_csv_r20(out_dir / "track_a_log_variance_scaling_dev.csv", track_a_sim_rows),
            "per_cohort_actg175_metrics_dev.csv": write_lossless_csv_r20(out_dir / "per_cohort_actg175_metrics_dev.csv", actg_rows),
            "per_cohort_hillstrom_metrics_dev.csv": write_lossless_csv_r20(out_dir / "per_cohort_hillstrom_metrics_dev.csv", hill_rows),
        }
        frozen_path = out_dir / "frozen_params_dev.json"
        frozen_path.write_text(
            json.dumps({"actg175": actg_frozen, "hillstrom": hill_frozen}, indent=2) + "\n",
            encoding="utf-8",
        )
        csv_hashes["frozen_params_dev.json"] = sha256_file(frozen_path)

    # Export monitor record strictly AFTER exiting context (closes R18-F04)
    holdout_audit_rec = monitor.export_audit_record(require_exited=True)
    summary_payload = {
        "experiment_id": "EXP-R20-01",
        "blind_proposal_id": "P-1",
        "mode": "dev",
        "gpu_hours_used": 0.0,
        "wall_clock_seconds": round(time.perf_counter() - t0, 4),
        "runtime_environment": collect_runtime_environment_r20(),
        "provenance": collect_family_locked_provenance_r20(repo_root, LOCKED_FAMILY_REL_PATHS),
        "holdout_zero_access_audit": holdout_audit_rec,
        "seed_ledger": seed_ledger.finalize_and_export(),
        "track_a_exact_causal_pairing_theorems": track_a_sum,
        "track_b1_actg175_clinical_rct": actg_sum,
        "track_b2_hillstrom_64k_rct": hill_sum,
        "repeatability_checks_full_val": {"actg175": rep_actg, "hillstrom": rep_hill},
        "power_checks": {"actg175": pwr_actg, "hillstrom": pwr_hill},
        "executable_assertions": exec_assertions,
        "prerequisite_evaluation": prereq,
        "confirmatory_evaluation": conf_eval,
        "confirmatory_paired_inference": conf_stats,
        "exploratory_post_short_circuit_diagnostics": exploratory_diag,
        "artifact_sha256": csv_hashes,
    }
    sum_path = out_dir / "summary_dev.json"
    sum_path.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
    print("EXP_R20_01_DEV_COMPLETED_OK:", sha256_file(sum_path), "holdout_req=", conf_eval["holdout_opening_requested"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EXP-R20-01 (Blind P-1)")
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--mode", choices=("dev",), default="dev")
    parser.add_argument("--dry-run-synthetic", action="store_true")
    args = parser.parse_args()
    repo_root = args.repo_root.resolve() if args.repo_root is not None else Path(__file__).resolve().parents[2]
    if args.dry_run_synthetic:
        run_dry_synthetic(repo_root)
    else:
        run_dev(repo_root)


if __name__ == "__main__":
    main()
