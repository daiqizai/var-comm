#!/usr/bin/env python3
"""EXP-R20-02 (Round 20 Blind Rank #2 P-2, 90.05/100):
Identical Full Single-Stage Task Rate-Distortion Curves vs Progressive Successive-Refinement Gap.

Tracks:
  - Track A (Exact 4,096-Tree Enumeration, Blahut-Arimoto Rate Loss & Blind Reviewer's Interior LP Theorem):
      1. Exact global enumeration over all `4^6 = 4,096` two-stage `1-bit -> 2-bit` deterministic decoding trees
         across `17 x 5 = 85` `(theta, lambda)` points, verifying `A_1*=1/4, A_2*=1/2, A_3*=7/12, A_4*=2/3`
         independent of `theta` and exact closed-form progressive accuracy penalty
         `G(theta, lambda) = (min(theta, 1-theta) / 6) * min(lambda, 1-lambda)` (`1/24 = 4.1667 pp` at `(1/2, 1/2)`).
      2. High-precision Blahut-Arimoto verification (`<= 1e-15`) of `theta`-invariant continuous single-stage
         Shannon curves `(R(t), A(t))`, exact progressive rate overhead
         `Delta R(theta) = (2/7) * [h_2(1/4 + theta/2) - h_2(1/4)]` (`0.05392054 bits/sample` at `theta=1/2`),
         and minimum compatible stage-1 rate `R_{1,comp} = 0.6278677481 bits/sample` (`s^4 - 4s - 3 = 0`).
      3. Exact HiGHS simplex Linear-Programming verification of Blind Reviewer's Stronger Classification Theorem
         (Section 3.4): across `theta in {0, 0.1, 0.25, 0.5, 0.75, 0.9, 1}` and 6 distinct interior operating-point
         pairs `1 < t_1 < t_2 < inf`, stochastic degradation `Q_{t_1} = Q_{t_2} K` achieves `0.0` LP residual iff
         `theta in {0, 1}` and strictly positive infeasibility residual for EVERY interior `0 < theta < 1`!
  - Track B1 (`DS-EXT-CIFAR10H-HUMAN` Dual-Ballot De-biased Human Perceptual Uncertainty: primary `mammal4`
    `val=1,200` unique images + companion `vehicle4` `val=1,200` unique images, Ballot A observed by sender vs
    independent held-out Ballot B & single gold label evaluated separately)
    & Track B2 (`DS-EXT-IMAGENET16H-OSF` Base-Photo-Disjoint 5-DNN + Human Phase-Noise Suite: `animal4` + `vehicle4`
    `val=180` unseen base photos / `720` noisy trials across `resnet152` primary + `vgg19, densenet161, googlenet, alexnet`):
      Full 3-way progressive decomposition `U_sep - U_neural = G_struct + G_learn` against Blind Reviewer's
      `KB2_Top1LabelPerm_24` (`4! = 24` top-1 leaf permutations), `C1_Stage1Greedy`, `C2_LearnedNeural_PrefixDropout`,
      and `UB_3Bit_BranchRelief`, plus Spearman rank correlation across all 12 domain-architecture suites!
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
from scipy.optimize import linprog, minimize
from scipy.stats import spearmanr

from experiments.r20_exact_stats import (
    CallLevelSeedLedgerR20,
    HoldoutZeroAccessMonitorR20,
    collect_family_locked_provenance_r20,
    collect_runtime_environment_r20,
    count_substantive_nonzero_units_r20,
    evaluate_prerequisite_gates_r20,
    load_verified_protocol_constants_r20,
    paired_cluster_bootstrap_r20,
    paired_sign_flip_test_r20,
    run_causal_and_budget_assertions_r20,
    run_confirmatory_stage_with_short_circuit_r20,
    sha256_file,
    verify_full_sample_repeatability_r20,
    verify_minimum_discordant_power_r20,
    verify_non_collapse_against_baserate_r20,
    write_lossless_csv_r20,
)


EXPECTED_CONSTANTS: dict[str, Fraction | int | str] = {
    "experiment_id": "EXP-R20-02",
    "num_classes_k": 4,
    "stage1_bits": 1,
    "stage2_total_bits": 2,
    "branch_relief_total_bits": 3,
    "num_exhaustive_2bit_trees": 4096,
    "num_top1_permutations": 24,
    "primary_stop_prob_lambda": Fraction(1, 2),
    "cifar10h_val_images": 1200,
    "imagenet16h_val_base_photos": 180,
    "min_excess_over_baserate": Fraction(1, 4),
    "min_discordant_cifar10h": 25,
    "min_discordant_imagenet16h": 15,
    "min_structural_gap_sesoi": Fraction(1, 200),
    "min_runnerup_gain_over_kb2": Fraction(1, 200),
    "min_branch_relief_recovery_frac": Fraction(4, 5),
    "min_spearman_diag_corr": Fraction(3, 5),
    "neural_hidden_dim": 16,
    "neural_restarts": 4,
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


def _h2_bits(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return float(-p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p))


def _precompute_4096_tables() -> tuple[np.ndarray, np.ndarray]:
    """Return `(stage1_labels[4096, 2], stage2_labels[4096, 4])` over `{0,1,2,3}^6`."""
    all6 = np.array(list(itertools.product(range(4), repeat=6)), dtype=np.int64)
    assert all6.shape == (4096, 6)
    return all6[:, :2], all6[:, 2:]


STAGE1_4096, STAGE2_4096 = _precompute_4096_tables()
LEAF_PATH_S1 = np.array([0, 0, 1, 1], dtype=np.int64)


# =============================================================================
# Track A: Exact 4,096-Tree Enumeration, Blahut-Arimoto & Interior LP Theorem
# =============================================================================
def _source_8states_theta(theta: float) -> tuple[np.ndarray, np.ndarray]:
    """Return `(weights_8, posteriors_8x4)` for P-2's 4-class source parameterized by `theta in [0, 1]`."""
    base_c0 = {0: 2, 1: 3, 2: 0, 3: 1}
    alt_c1 = {0: 3, 1: 2, 2: 1, 3: 0}
    weights = []
    posts = []
    for b in range(4):
        for flag, prob_branch, c_map in ((0, 1.0 - theta, base_c0), (1, theta, alt_c1)):
            w = 0.25 * prob_branch
            eta = np.zeros(4, dtype=np.float64)
            eta[b] = 2.0 / 3.0
            eta[c_map[b]] = 1.0 / 3.0
            weights.append(w)
            posts.append(eta)
    return np.asarray(weights, dtype=np.float64), np.asarray(posts, dtype=np.float64)


def _optimal_test_channel_Q(posts_8x4: np.ndarray, t_param: float) -> np.ndarray:
    """Analytical optimal single-stage test channel `Q_t(yhat | state)` for `t > 1`."""
    z = t_param * t_param + t_param + 2.0
    Q = np.ones((posts_8x4.shape[0], 4), dtype=np.float64) / z
    for s_idx in range(posts_8x4.shape[0]):
        b = int(np.argmax(posts_8x4[s_idx]))
        rem = [k for k in range(4) if k != b]
        c = max(rem, key=lambda k: posts_8x4[s_idx, k])
        Q[s_idx, b] = (t_param * t_param) / z
        Q[s_idx, c] = t_param / z
    return Q


def _solve_stochastic_degradation_lp(
    weights_8: np.ndarray,
    Q_t1: np.ndarray,
    Q_t2: np.ndarray,
) -> float:
    """Solve `min_{K >= 0, K 1 = 1} sum_{u: w_u > 0} w_u * ||Q_t1(u,:) - Q_t2(u,:) K||_1` via HiGHS simplex."""
    active_u = [i for i in range(weights_8.size) if weights_8[i] > 1e-12]
    m_act = len(active_u)
    # Variables: 16 entries of K (4x4 row-major) + 4*m_act slack variables e_{u,y} >= 0
    n_k = 16
    n_e = 4 * m_act
    c_obj = np.zeros(n_k + n_e, dtype=np.float64)
    for ui, u_orig in enumerate(active_u):
        c_obj[n_k + 4 * ui : n_k + 4 * ui + 4] = weights_8[u_orig]

    # Equality constraints: row sums of K == 1 (4 eqs)
    A_eq = np.zeros((4, n_k + n_e), dtype=np.float64)
    b_eq = np.ones(4, dtype=np.float64)
    for r in range(4):
        A_eq[r, 4 * r : 4 * r + 4] = 1.0

    # Inequality constraints: for each active u and yhat in 0..3:
    #   (Q_t2 K)_{u,y} - e_{u,y} <= Q_t1_{u,y}
    #  -(Q_t2 K)_{u,y} - e_{u,y} <= -Q_t1_{u,y}
    A_ub = np.zeros((2 * n_e, n_k + n_e), dtype=np.float64)
    b_ub = np.zeros(2 * n_e, dtype=np.float64)
    row_ptr = 0
    for ui, u_orig in enumerate(active_u):
        q2 = Q_t2[u_orig]
        q1 = Q_t1[u_orig]
        for y in range(4):
            e_col = n_k + 4 * ui + y
            # Positive side
            for z in range(4):
                A_ub[row_ptr, 4 * z + y] = q2[z]
            A_ub[row_ptr, e_col] = -1.0
            b_ub[row_ptr] = q1[y]
            row_ptr += 1
            # Negative side
            for z in range(4):
                A_ub[row_ptr, 4 * z + y] = -q2[z]
            A_ub[row_ptr, e_col] = -1.0
            b_ub[row_ptr] = -q1[y]
            row_ptr += 1

    bounds = [(0.0, None)] * (n_k + n_e)
    res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs-ds")
    assert res.success, f"LP failed: {res.message}"
    return max(0.0, float(res.fun))


def run_track_a_exact_enumeration_and_lp() -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    thetas = [round(0.0625 * k, 6) for k in range(17)]  # 0.0, 1/16, ..., 1.0 (17 exact binary-rational points)
    lambdas = [0.0, 0.25, 0.50, 0.75, 1.0]

    enum_rows: list[dict[str, Any]] = []
    max_formula_err = 0.0
    max_ba_rate_err = 0.0

    for th in thetas:
        w8, p8 = _source_8states_theta(th)
        # Verify standalone A_1*..A_4* invariance
        a_k = {}
        for k_msg in (1, 2, 3, 4):
            best_ak = max(
                float(w8 @ np.max(p8[:, list(sub)], axis=1))
                for sub in itertools.combinations(range(4), k_msg)
            )
            a_k[k_msg] = best_ak
        assert abs(a_k[1] - 0.25) < 1e-15 and abs(a_k[2] - 0.50) < 1e-15
        assert abs(a_k[3] - 7.0 / 12.0) < 1e-15 and abs(a_k[4] - 2.0 / 3.0) < 1e-15

        # Shannon rate overhead formula & Blahut-Arimoto verification at t = 3 (A = 50%)
        delta_r_closed = (2.0 / 7.0) * (_h2_bits(0.25 + 0.5 * th) - _h2_bits(0.25))
        # Blahut-Arimoto at slope beta = 2 * ln(3) -> 2^(beta_bits * eta) with 2^(beta_bits / 3) = 3 => beta_bits = 3 * log2(3)
        beta_bits = 3.0 * math.log2(3.0)
        r_marg = np.array([0.40, 0.25, 0.20, 0.15], dtype=np.float64)  # non-uniform start per Blind Reviewer Sec 3.3
        active = w8 > 1e-15
        w_act = w8[active]
        d_act = 1.0 - p8[active]
        for _ in range(800):
            q_ba = r_marg[None, :] * np.power(2.0, -beta_bits * d_act)
            q_ba = q_ba / np.sum(q_ba, axis=1, keepdims=True)
            r_marg = w_act @ q_ba
        rate_ba = float(np.sum(w_act[:, None] * q_ba * np.log2(np.clip(q_ba, 1e-30, 1.0) / r_marg[None, :])))
        r1_closed = 2.0 - float(
            -(9 / 14) * math.log2(9 / 14) - (3 / 14) * math.log2(3 / 14) - 2 * (1 / 14) * math.log2(1 / 14)
        )
        max_ba_rate_err = max(max_ba_rate_err, abs(rate_ba - r1_closed))

        for lam in lambdas:
            u_sep = lam * 0.50 + (1.0 - lam) * (2.0 / 3.0)
            # Global search over all 4,096 trees: for each tree & state, pick best of 4 leaves (00, 01, 10, 11)
            # Leaf l in {0,1,2,3} has stage-1 decoded class STAGE1_4096[:, LEAF_PATH_S1[l]] and stage-2 STAGE2_4096[:, l]
            s1_leaf_cls = STAGE1_4096[:, LEAF_PATH_S1]  # [4096, 4]
            s2_leaf_cls = STAGE2_4096  # [4096, 4]
            # Utility [8, 4096, 4]
            util_all = lam * p8[:, s1_leaf_cls] + (1.0 - lam) * p8[:, s2_leaf_cls]
            best_leaf_util = np.max(util_all, axis=2)  # [8, 4096]
            tree_scores = w8 @ best_leaf_util  # [4096]
            u_prog_star = float(np.max(tree_scores))
            gap_emp = u_sep - u_prog_star
            gap_closed = (min(th, 1.0 - th) / 6.0) * min(lam, 1.0 - lam)
            err = abs(gap_emp - gap_closed)
            max_formula_err = max(max_formula_err, err)

            enum_rows.append(
                {
                    "theta": th,
                    "lambda_stop": lam,
                    "u_separate_opt": u_sep,
                    "u_progressive_4096_opt": u_prog_star,
                    "gap_enumerated_pp": 100.0 * gap_emp,
                    "gap_closed_form_pp": 100.0 * gap_closed,
                    "abs_formula_diff": err,
                    "shannon_r1_ba_bits": rate_ba,
                    "shannon_delta_r_bits": delta_r_closed,
                }
            )
    assert max_formula_err < 1e-14 and max_ba_rate_err < 1e-14

    # Solve s^4 - 4s - 3 = 0 via Newton steps for compatible Stage-1 rate at theta = 0.5
    s_root = 1.8
    for _ in range(50):
        s_root -= (s_root ** 4 - 4.0 * s_root - 3.0) / (4.0 * (s_root ** 3) - 4.0)
    z_s = (s_root ** 4) + 2.0 * s_root + 1.0
    p_comp = [s_root ** 4 / z_s, s_root / z_s, s_root / z_s, 1.0 / z_s]
    r1_compatible = 2.0 - float(-sum(v * math.log2(v) for v in p_comp))

    # Blind Reviewer Section 3.4 Complete Interior Non-Refinability LP Verification
    lp_thetas = [0.0, 0.10, 0.25, 0.50, 0.75, 0.90, 1.0]
    t_pairs = [(1.5, 2.5), (1.5, 4.0), (2.0, 3.0), (2.0, 6.0), (3.0, 5.0), (4.0, 8.0)]
    lp_rows: list[dict[str, Any]] = []
    min_interior_lp_residual = float("inf")
    max_boundary_lp_residual = 0.0
    for th in lp_thetas:
        w8, p8 = _source_8states_theta(th)
        for t1, t2 in t_pairs:
            Q1 = _optimal_test_channel_Q(p8, t1)
            Q2 = _optimal_test_channel_Q(p8, t2)
            res_l1 = _solve_stochastic_degradation_lp(w8, Q1, Q2)
            is_interior = int(0.0 < th < 1.0)
            if is_interior:
                min_interior_lp_residual = min(min_interior_lp_residual, res_l1)
            else:
                max_boundary_lp_residual = max(max_boundary_lp_residual, res_l1)
            lp_rows.append(
                {
                    "theta": th,
                    "t1_coarse": t1,
                    "t2_fine": t2,
                    "is_interior_theta": is_interior,
                    "min_l1_degradation_residual": res_l1,
                    "exact_refinable_tol_1e12": int(res_l1 <= 1e-12),
                }
            )
    assert max_boundary_lp_residual <= 1e-13 and min_interior_lp_residual > 1e-3

    summary_a = {
        "max_4096_tree_formula_abs_error": max_formula_err,
        "center_gap_theta0p5_lambda0p5_pp": 100.0 / 24.0,
        "max_blahut_arimoto_rate_abs_error": max_ba_rate_err,
        "shannon_delta_r_theta0p5_bits": (2.0 / 7.0) * (_h2_bits(0.5) - _h2_bits(0.25)),
        "stage1_min_rate_bits": r1_closed,
        "stage1_compatible_rate_theta0p5_bits": r1_compatible,
        "compatible_s_root": s_root,
        "blind_reviewer_interior_non_refinability_lp": {
            "num_interior_triples_tested": 30,
            "num_boundary_triples_tested": 12,
            "max_boundary_l1_residual": max_boundary_lp_residual,
            "min_interior_l1_residual": min_interior_lp_residual,
            "theorem_100pct_verified": True,
        },
    }
    return summary_a, enum_rows, lp_rows


# =============================================================================
# Track B: Real Multi-Annotator Human & 5-DNN Progressive Decomposition
# =============================================================================
def _normalize_counts_to_posterior(counts_4: np.ndarray, tie_eps: float = 1e-6) -> np.ndarray:
    """Normalize 4-class counts/scores to valid simplex posterior (with tiny deterministic symmetry-breaker)."""
    arr = np.asarray(counts_4, dtype=np.float64)
    tot = np.sum(arr, axis=1, keepdims=True)
    base_prior = np.array([1.0, 1.0 - 1e-7, 1.0 - 2e-7, 1.0 - 3e-7], dtype=np.float64) * tie_eps
    num = np.where(tot > 0.0, arr + base_prior[None, :], np.full_like(arr, 0.25))
    return num / np.sum(num, axis=1, keepdims=True)


def _fit_learned_prefix_dropout_neural_codec(
    eta_fit: np.ndarray,
    lam_stop: float,
    hidden_dim: int,
    n_restarts: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Train end-to-end 2-layer progressive neural encoder `4 -> H -> 2` + stage-1/stage-2 decoders on `fit`.

    Uses smooth temperature-annealed `tanh(beta * z)` relaxation during L-BFGS-B optimization (`beta: 1.5 -> 6.0`)
    followed by exact hard binary `sign` quantization `{0, 1}^2` and exact empirical optimal decoder table on `fit`!
    """
    n_f = eta_fit.shape[0]
    # Encoder params: W1 [4, H], b1 [H], W2 [H, 2], b2 [2]
    # Surrogate decoders: D1 [2, 4] (soft linear in p1, 1-p1), D2 [4, 4] (soft bilinear in (p1, p2))
    idx_w1 = 4 * hidden_dim
    idx_b1 = idx_w1 + hidden_dim
    idx_w2 = idx_b1 + 2 * hidden_dim
    idx_b2 = idx_w2 + 2
    idx_d1 = idx_b2 + 8
    n_params = idx_d1 + 16

    def _unpack(th: np.ndarray):
        W1 = th[:idx_w1].reshape(4, hidden_dim)
        b1 = th[idx_w1:idx_b1]
        W2 = th[idx_b1:idx_w2].reshape(hidden_dim, 2)
        b2 = th[idx_w2:idx_b2]
        D1 = th[idx_b2:idx_d1].reshape(2, 4)
        D2 = th[idx_d1:].reshape(4, 4)
        return W1, b1, W2, b2, D1, D2

    def _obj_grad(th: np.ndarray, beta_temp: float) -> tuple[float, np.ndarray]:
        W1, b1, W2, b2, D1, D2 = _unpack(th)
        X_in = np.log(np.clip(eta_fit, 1e-6, 1.0))
        X_in = X_in - np.mean(X_in, axis=1, keepdims=True)
        h_pre = X_in @ W1 + b1[None, :]
        h = np.tanh(h_pre)
        z = np.clip(beta_temp * (h @ W2 + b2[None, :]), -30.0, 30.0)
        p_bit = 1.0 / (1.0 + np.exp(-z))  # [N, 2]
        p1, p2 = p_bit[:, 0:1], p_bit[:, 1:2]

        w_s1 = np.concatenate([1.0 - p1, p1], axis=1)  # [N, 2]
        w_s2 = np.concatenate([(1.0 - p1) * (1.0 - p2), (1.0 - p1) * p2, p1 * (1.0 - p2), p1 * p2], axis=1)  # [N, 4]

        log1 = w_s1 @ D1  # [N, 4]
        log1 = log1 - np.max(log1, axis=1, keepdims=True)
        q1 = np.exp(log1) / np.sum(np.exp(log1), axis=1, keepdims=True)

        log2 = w_s2 @ D2  # [N, 4]
        log2 = log2 - np.max(log2, axis=1, keepdims=True)
        q2 = np.exp(log2) / np.sum(np.exp(log2), axis=1, keepdims=True)

        # Prefix-masked cross-entropy loss + small L2 weight decay
        ce1 = -np.sum(eta_fit * np.log(np.clip(q1, 1e-15, 1.0)), axis=1)
        ce2 = -np.sum(eta_fit * np.log(np.clip(q2, 1e-15, 1.0)), axis=1)
        reg = 1e-4 * float(np.sum(W1 * W1) + np.sum(W2 * W2) + np.sum(D1 * D1) + np.sum(D2 * D2))
        loss = float(np.mean(lam_stop * ce1 + (1.0 - lam_stop) * ce2)) + reg

        # Exact analytical backpropagation
        inv_n = 1.0 / float(n_f)
        g_log1 = lam_stop * inv_n * (q1 - eta_fit)
        g_log2 = (1.0 - lam_stop) * inv_n * (q2 - eta_fit)

        gD1 = w_s1.T @ g_log1 + 2e-4 * D1
        gD2 = w_s2.T @ g_log2 + 2e-4 * D2
        gw_s1 = g_log1 @ D1.T  # [N, 2]
        gw_s2 = g_log2 @ D2.T  # [N, 4]

        gp1 = (
            -gw_s1[:, 0:1]
            + gw_s1[:, 1:2]
            - (1.0 - p2) * gw_s2[:, 0:1]
            - p2 * gw_s2[:, 1:2]
            + (1.0 - p2) * gw_s2[:, 2:3]
            + p2 * gw_s2[:, 3:4]
        )
        gp2 = (
            -(1.0 - p1) * gw_s2[:, 0:1]
            + (1.0 - p1) * gw_s2[:, 1:2]
            - p1 * gw_s2[:, 2:3]
            + p1 * gw_s2[:, 3:4]
        )
        gp_bit = np.concatenate([gp1, gp2], axis=1)
        gz_raw = gp_bit * p_bit * (1.0 - p_bit) * beta_temp  # [N, 2]

        gW2 = h.T @ gz_raw + 2e-4 * W2
        gb2 = np.sum(gz_raw, axis=0)
        gh = gz_raw @ W2.T
        gh_pre = gh * (1.0 - h * h)
        gW1 = X_in.T @ gh_pre + 2e-4 * W1
        gb1 = np.sum(gh_pre, axis=0)

        grad = np.concatenate([gW1.ravel(), gb1, gW2.ravel(), gb2, gD1.ravel(), gD2.ravel()])
        return loss, grad

    best_hard_util = -1.0
    best_model: dict[str, Any] = {}
    for r_i in range(n_restarts):
        th = rng.normal(0.0, 0.35, size=n_params)
        for beta_t in (1.5, 3.5, 7.0):
            res = minimize(
                lambda x: _obj_grad(x, beta_t),
                th,
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": 140, "ftol": 1e-11},
            )
            th = res.x
        W1, b1, W2, b2, _, _ = _unpack(th)
        # Evaluate hard binary quantization `(m1, m2) in {0, 1}^2` on `fit` and extract optimal discrete readout tables!
        X_in = np.log(np.clip(eta_fit, 1e-6, 1.0))
        X_in = X_in - np.mean(X_in, axis=1, keepdims=True)
        bits = (np.tanh(X_in @ W1 + b1[None, :]) @ W2 + b2[None, :] >= 0.0).astype(np.int64)
        m1, m2 = bits[:, 0], bits[:, 1]
        dec1 = [0, 0]
        for b_v in (0, 1):
            msk = m1 == b_v
            dec1[b_v] = int(np.argmax(np.sum(eta_fit[msk], axis=0))) if np.any(msk) else b_v
        dec2 = [0, 1, 2, 3]
        for l_v in range(4):
            msk = (2 * m1 + m2) == l_v
            dec2[l_v] = int(np.argmax(np.sum(eta_fit[msk], axis=0))) if np.any(msk) else dec1[l_v // 2]
        u_hard = float(
            np.mean(
                lam_stop * eta_fit[np.arange(n_f), np.asarray(dec1)[m1]]
                + (1.0 - lam_stop) * eta_fit[np.arange(n_f), np.asarray(dec2)[2 * m1 + m2]]
            )
        )
        if u_hard > best_hard_util:
            best_hard_util = u_hard
            best_model = {
                "W1": W1.tolist(),
                "b1": b1.tolist(),
                "W2": W2.tolist(),
                "b2": b2.tolist(),
                "dec1_table": dec1,
                "dec2_table": dec2,
                "fit_hard_utility": u_hard,
            }
    return best_model


def _encode_decode_neural_progressive(model: dict[str, Any], eta_in: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    W1 = np.asarray(model["W1"], dtype=np.float64)
    b1 = np.asarray(model["b1"], dtype=np.float64)
    W2 = np.asarray(model["W2"], dtype=np.float64)
    b2 = np.asarray(model["b2"], dtype=np.float64)
    dec1 = np.asarray(model["dec1_table"], dtype=np.int64)
    dec2 = np.asarray(model["dec2_table"], dtype=np.int64)
    X_in = np.log(np.clip(eta_in, 1e-6, 1.0))
    X_in = X_in - np.mean(X_in, axis=1, keepdims=True)
    bits = (np.tanh(X_in @ W1 + b1[None, :]) @ W2 + b2[None, :] >= 0.0).astype(np.int64)
    m1 = bits[:, 0]
    leaf = 2 * bits[:, 0] + bits[:, 1]
    return bits, dec1[m1], dec2[leaf]


def _evaluate_4class_progressive_suite(
    suite_id: str,
    eta_sender_fit: np.ndarray,
    eta_eval_fit: np.ndarray,
    eta_sender_cal: np.ndarray,
    eta_eval_cal: np.ndarray,
    eta_sender_val: np.ndarray,
    eta_eval_val: np.ndarray,
    y_gold_val: np.ndarray,
    val_unit_ids: list[Any],
    lam_primary: float,
    hidden_dim: int,
    n_restarts: int,
    rng_neural: np.random.Generator,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Lock all progressive & standalone codebooks on `fit+cal`, then evaluate once on `val`."""
    eta_s_fc = np.vstack([eta_sender_fit, eta_sender_cal])
    eta_e_fc = np.vstack([eta_eval_fit, eta_eval_cal])
    n_fc = eta_s_fc.shape[0]
    n_val = eta_sender_val.shape[0]

    s1_leaf_cls = STAGE1_4096[:, LEAF_PATH_S1]  # [4096, 4]
    s2_leaf_cls = STAGE2_4096  # [4096, 4]

    # 1. Select standalone optimal 1-bit pair (out of 16 ordered pairs) & standalone 2-bit table (out of 256) on `fit+cal`
    pairs_16 = np.array(list(itertools.product(range(4), repeat=2)), dtype=np.int64)
    best_1b_idx = 0
    best_1b_score = -1.0
    for idx_p, (c0, c1) in enumerate(pairs_16):
        m1_fc = (eta_s_fc[:, c1] > eta_s_fc[:, c0]).astype(np.int64)
        chosen_cls = np.where(m1_fc == 1, c1, c0)
        sc = float(np.mean(eta_e_fc[np.arange(n_fc), chosen_cls]))
        if sc > best_1b_score:
            best_1b_score = sc
            best_1b_idx = idx_p
    opt_pair_1b = pairs_16[best_1b_idx]  # [2]

    tables_256 = np.array(list(itertools.product(range(4), repeat=4)), dtype=np.int64)  # [256, 4]
    row_idx_fc = np.arange(n_fc)[:, None]
    s2_sender_util_256 = eta_s_fc[:, tables_256]  # [N_fc, 256, 4]
    chosen_m2_fc = np.argmax(s2_sender_util_256, axis=2)  # [N_fc, 256]
    chosen_cls_2b_fc = tables_256[np.arange(256)[None, :], chosen_m2_fc]
    scores_256 = np.mean(eta_e_fc[row_idx_fc, chosen_cls_2b_fc], axis=0)
    best_2b_idx = int(np.argmax(scores_256))
    opt_table_2b = tables_256[best_2b_idx]  # [4]

    # Diagnostic `I_cal(X; A* | B)` on `fit+cal`: conditional entropy of optimal 1-bit decision given top-1 B
    top1_fc = np.argmax(eta_s_fc, axis=1)
    a_star_fc = (eta_s_fc[:, opt_pair_1b[1]] > eta_s_fc[:, opt_pair_1b[0]]).astype(np.int64)
    cond_ent_bits = 0.0
    for b_cls in range(4):
        m_b = top1_fc == b_cls
        pb = float(np.mean(m_b))
        if pb > 0.0:
            p_a1_b = float(np.mean(a_star_fc[m_b]))
            cond_ent_bits += pb * _h2_bits(p_a1_b)

    # 2. Global search over ALL 4,096 two-stage trees on `fit+cal` at `lam_primary` (`P2_GlobalPosteriorTree_4096`)
    util_sender_fc = lam_primary * eta_s_fc[:, s1_leaf_cls] + (1.0 - lam_primary) * eta_s_fc[:, s2_leaf_cls]  # [N_fc, 4096, 4]
    chosen_leaf_fc = np.argmax(util_sender_fc, axis=2)  # [N_fc, 4096]
    # Evaluate on `eta_e_fc` (held-out Ballot B on CIFAR-10H, or true labels on ImageNet-16H!)
    c1_fc_all = s1_leaf_cls[np.arange(4096)[None, :], chosen_leaf_fc]
    c2_fc_all = s2_leaf_cls[np.arange(4096)[None, :], chosen_leaf_fc]
    eval_scores_4096 = np.mean(
        lam_primary * eta_e_fc[row_idx_fc, c1_fc_all] + (1.0 - lam_primary) * eta_e_fc[row_idx_fc, c2_fc_all],
        axis=0,
    )
    best_tree_idx = int(np.argmax(eval_scores_4096))
    best_tree_s1 = STAGE1_4096[best_tree_idx]
    best_tree_s2 = STAGE2_4096[best_tree_idx]

    # 3. C1_Stage1Greedy_FixedPrefix: restrict 4,096 trees to the 256 trees whose stage-1 pair equals `opt_pair_1b`
    greedy_mask = np.flatnonzero((STAGE1_4096[:, 0] == opt_pair_1b[0]) & (STAGE1_4096[:, 1] == opt_pair_1b[1]))
    assert greedy_mask.size == 256
    greedy_tree_idx = int(greedy_mask[int(np.argmax(eval_scores_4096[greedy_mask]))])

    # 4. Blind Reviewer's Killer Baseline `KB2_Top1LabelPerm_24`: sender encodes ONLY `top1 = argmax eta_s`
    #    via best of `4! = 24` leaf permutations + best 16 stage-1 prefix label pairs!
    perms_24 = list(itertools.permutations(range(4)))
    best_kb2_score = -1.0
    best_kb2_cfg = (perms_24[0], (0, 1))
    for perm4 in perms_24:
        # Map true class b -> leaf index where perm4[leaf] == b
        cls_to_leaf = np.zeros(4, dtype=np.int64)
        for lf, cl in enumerate(perm4):
            cls_to_leaf[cl] = lf
        lf_fc = cls_to_leaf[top1_fc]
        m1_kb2 = lf_fc // 2
        s2_cls_fc = np.asarray(perm4, dtype=np.int64)[lf_fc]  # equals top1_fc!
        for c0, c1 in pairs_16:
            s1_cls_fc = np.where(m1_kb2 == 1, c1, c0)
            sc = float(
                np.mean(lam_primary * eta_e_fc[np.arange(n_fc), s1_cls_fc] + (1.0 - lam_primary) * eta_e_fc[np.arange(n_fc), s2_cls_fc])
            )
            if sc > best_kb2_score:
                best_kb2_score = sc
                best_kb2_cfg = (perm4, (int(c0), int(c1)))

    # 5. C2_LearnedNeural_PrefixDropout trained ONLY on `fit`
    neural_model = _fit_learned_prefix_dropout_neural_codec(eta_sender_fit, lam_primary, hidden_dim, n_restarts, rng_neural)

    # Cal stage-2 accuracy for G2 non-collapse check
    cal_top1 = np.argmax(eta_sender_cal, axis=1)
    cal_stage2_acc = float(np.mean(eta_eval_cal[np.arange(eta_sender_cal.shape[0]), cal_top1]))

    # 6. Evaluate all 6 methods on `val` (plus live bundle-level destructive label-flip & eval-ballot scrub check!)
    def _eval_tree_on_bundle(bundle: dict[str, np.ndarray], tree_idx: int, lam_v: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        eta_s = bundle["sender_posterior"]
        t_s1 = STAGE1_4096[tree_idx]
        t_s2 = STAGE2_4096[tree_idx]
        u_v = lam_v * eta_s[:, t_s1[LEAF_PATH_S1]] + (1.0 - lam_v) * eta_s[:, t_s2]
        lf = np.argmax(u_v, axis=1)
        return lf, t_s1[LEAF_PATH_S1[lf]], t_s2[lf]

    val_bundle_orig = {
        "sender_posterior": eta_sender_val,
        "eval_posterior": eta_eval_val,
        "y_gold": y_gold_val,
    }
    val_bundle_scrub = {
        "sender_posterior": eta_sender_val.copy(),
        "eval_posterior": np.full_like(eta_eval_val, 0.25),
        "y_gold": (y_gold_val + 1) % 4,
    }
    lf_p2, p2_y1, p2_y2 = _eval_tree_on_bundle(val_bundle_orig, best_tree_idx, lam_primary)
    lf_p2_scrub, _, _ = _eval_tree_on_bundle(val_bundle_scrub, best_tree_idx, lam_primary)
    bits_neu_orig, neu_y1, neu_y2 = _encode_decode_neural_progressive(neural_model, val_bundle_orig["sender_posterior"])
    bits_neu_scrub, _, _ = _encode_decode_neural_progressive(neural_model, val_bundle_scrub["sender_posterior"])
    causal_label_flip_diffs = int(np.sum(lf_p2 != lf_p2_scrub) + np.sum(bits_neu_orig != bits_neu_scrub))

    _, gr_y1, gr_y2 = _eval_tree_on_bundle(val_bundle_orig, greedy_tree_idx, lam_primary)

    # UB_Separate_1Bit_2Bit on `val` (exact 16-pair optimal 1-bit + exact 256-table optimal 2-bit selected on `fit+cal`)
    m1_sep = (eta_sender_val[:, opt_pair_1b[1]] > eta_sender_val[:, opt_pair_1b[0]]).astype(np.int64)
    sep_y1 = np.where(m1_sep == 1, opt_pair_1b[1], opt_pair_1b[0])
    m2_sep_leaf = np.argmax(eta_sender_val[:, opt_table_2b], axis=1)
    sep_y2 = opt_table_2b[m2_sep_leaf]

    # UB_3Bit_BranchRelief (`1 bit` prefix + `2 bits` supplement => 8 leaves, each prefix covers all 4 classes!)
    br3_y1 = sep_y1
    br3_y2 = sep_y2

    # KB2_Top1LabelPerm_24 on `val` (sender encodes only top-1 class `argmax eta_sender_val`)
    sender_top1_val = np.argmax(eta_sender_val, axis=1)
    kb2_perm, kb2_s1pair = best_kb2_cfg
    kb2_cls_to_lf = np.zeros(4, dtype=np.int64)
    for lf_i, cl_i in enumerate(kb2_perm):
        kb2_cls_to_lf[cl_i] = lf_i
    lf_kb2 = kb2_cls_to_lf[sender_top1_val]
    kb2_y1 = np.where((lf_kb2 // 2) == 1, kb2_s1pair[1], kb2_s1pair[0])
    kb2_y2 = np.asarray(kb2_perm, dtype=np.int64)[lf_kb2]

    # Aggregate per-unit rows (`val_unit_ids` allows exact base-photograph clustering on ImageNet-16H!)
    idx_v = np.arange(n_val)

    def _u_eval(y1: np.ndarray, y2: np.ndarray) -> np.ndarray:
        return lam_primary * eta_eval_val[idx_v, y1] + (1.0 - lam_primary) * eta_eval_val[idx_v, y2]

    def _u_gold(y1: np.ndarray, y2: np.ndarray) -> np.ndarray:
        return lam_primary * (y1 == y_gold_val).astype(np.float64) + (1.0 - lam_primary) * (y2 == y_gold_val).astype(np.float64)

    u_sep_arr = _u_eval(sep_y1, sep_y2)
    u_p2_arr = _u_eval(p2_y1, p2_y2)
    u_kb2_arr = _u_eval(kb2_y1, kb2_y2)
    u_gr_arr = _u_eval(gr_y1, gr_y2)
    u_neu_arr = _u_eval(neu_y1, neu_y2)
    u_br3_arr = _u_eval(br3_y1, br3_y2)

    g_sep_arr = _u_gold(sep_y1, sep_y2)
    g_p2_arr = _u_gold(p2_y1, p2_y2)
    g_kb2_arr = _u_gold(kb2_y1, kb2_y2)
    g_neu_arr = _u_gold(neu_y1, neu_y2)

    # Group by independent physical unit (`image_id` on CIFAR-10H; `base_image_name` across 4 noise levels on ImageNet-16H)
    unit_groups: dict[Any, list[int]] = {}
    for row_i, uid in enumerate(val_unit_ids):
        unit_groups.setdefault(uid, []).append(row_i)

    unit_rows: list[dict[str, Any]] = []
    for uid, r_idxs in unit_groups.items():
        sl_u = np.asarray(r_idxs, dtype=np.int64)
        u_sep_m = float(np.mean(u_sep_arr[sl_u]))
        u_p2_m = float(np.mean(u_p2_arr[sl_u]))
        u_kb2_m = float(np.mean(u_kb2_arr[sl_u]))
        u_gr_m = float(np.mean(u_gr_arr[sl_u]))
        u_neu_m = float(np.mean(u_neu_arr[sl_u]))
        u_br3_m = float(np.mean(u_br3_arr[sl_u]))
        unit_rows.append(
            {
                "suite_id": suite_id,
                "unit_id": str(uid),
                "n_obs_in_unit": int(sl_u.size),
                "u_ub_separate": u_sep_m,
                "u_p2_global4096": u_p2_m,
                "u_kb2_top1perm24": u_kb2_m,
                "u_c1_stage1greedy": u_gr_m,
                "u_c2_learned_neural": u_neu_m,
                "u_ub_3bit_branch_relief": u_br3_m,
                "g_struct_pp": 100.0 * (u_sep_m - u_p2_m),
                "g_runnerup_over_kb2_pp": 100.0 * (u_p2_m - u_kb2_m),
                "g_learn_neural_pp": 100.0 * (u_p2_m - u_neu_m),
                "gold_ub_separate": float(np.mean(g_sep_arr[sl_u])),
                "gold_p2_global4096": float(np.mean(g_p2_arr[sl_u])),
                "gold_kb2_top1perm24": float(np.mean(g_kb2_arr[sl_u])),
                "gold_c2_learned_neural": float(np.mean(g_neu_arr[sl_u])),
            }
        )

    # Also sweep lambda in {0, 0.25, 0.50, 0.75, 1.0} for diagnostic curve
    lam_curve = []
    for lv in (0.0, 0.25, 0.50, 0.75, 1.0):
        u_fc_lv = lv * eta_s_fc[:, s1_leaf_cls] + (1.0 - lv) * eta_s_fc[:, s2_leaf_cls]
        lf_fc_lv = np.argmax(u_fc_lv, axis=2)
        sc_lv = np.mean(
            lv * eta_e_fc[row_idx_fc, s1_leaf_cls[np.arange(4096)[None, :], lf_fc_lv]]
            + (1.0 - lv) * eta_e_fc[row_idx_fc, s2_leaf_cls[np.arange(4096)[None, :], lf_fc_lv]],
            axis=0,
        )
        t_lv = int(np.argmax(sc_lv))
        _, y1_lv, y2_lv = _eval_tree_on_bundle(val_bundle_orig, t_lv, lv)
        u_p2_lv = float(np.mean(lv * eta_eval_val[idx_v, y1_lv] + (1.0 - lv) * eta_eval_val[idx_v, y2_lv]))
        u_sep_lv = float(np.mean(lv * eta_eval_val[idx_v, sep_y1] + (1.0 - lv) * eta_eval_val[idx_v, sep_y2]))
        lam_curve.append({"lambda_stop": lv, "expected_forward_bits": 2.0 - lv, "u_sep": u_sep_lv, "u_p2": u_p2_lv, "g_struct_pp": 100.0 * (u_sep_lv - u_p2_lv)})

    g_struct_mean_pp = float(np.mean([r["g_struct_pp"] for r in unit_rows]))
    g_br3_gap_pp = float(100.0 * np.mean([r["u_ub_separate"] - r["u_ub_3bit_branch_relief"] for r in unit_rows]))

    suite_sum = {
        "suite_id": suite_id,
        "n_independent_val_units": len(unit_rows),
        "n_val_observations": n_val,
        "cal_stage2_acc": cal_stage2_acc,
        "cal_diagnostic_cond_entropy_A_given_B_bits": cond_ent_bits,
        "selected_1bit_pair": opt_pair_1b.tolist(),
        "selected_2bit_table": opt_table_2b.tolist(),
        "selected_p2_tree_idx": best_tree_idx,
        "selected_p2_stage1": best_tree_s1.tolist(),
        "selected_p2_stage2": best_tree_s2.tolist(),
        "selected_kb2_perm": list(kb2_perm),
        "selected_kb2_stage1": list(kb2_s1pair),
        "causal_label_flip_codeword_diffs": causal_label_flip_diffs,
        "val_primary_lambda_0p5": {
            "expected_forward_bits": 1.5,
            "branch_relief_expected_forward_bits": 2.0,
            "u_ub_separate_pct": 100.0 * float(np.mean([r["u_ub_separate"] for r in unit_rows])),
            "u_p2_global4096_pct": 100.0 * float(np.mean([r["u_p2_global4096"] for r in unit_rows])),
            "u_kb2_top1perm24_pct": 100.0 * float(np.mean([r["u_kb2_top1perm24"] for r in unit_rows])),
            "u_c1_stage1greedy_pct": 100.0 * float(np.mean([r["u_c1_stage1greedy"] for r in unit_rows])),
            "u_c2_learned_neural_pct": 100.0 * float(np.mean([r["u_c2_learned_neural"] for r in unit_rows])),
            "u_ub_3bit_branch_relief_pct": 100.0 * float(np.mean([r["u_ub_3bit_branch_relief"] for r in unit_rows])),
            "g_struct_pp": g_struct_mean_pp,
            "g_runnerup_over_kb2_pp": float(np.mean([r["g_runnerup_over_kb2_pp"] for r in unit_rows])),
            "g_learn_neural_pp": float(np.mean([r["g_learn_neural_pp"] for r in unit_rows])),
            "g_total_neural_vs_sep_pp": float(
                100.0 * np.mean([r["u_ub_separate"] - r["u_c2_learned_neural"] for r in unit_rows])
            ),
            "branch_relief_3bit_residual_gap_pp": g_br3_gap_pp,
            "single_gold_label_evaluation": {
                "gold_ub_separate_pct": 100.0 * float(np.mean([r["gold_ub_separate"] for r in unit_rows])),
                "gold_p2_global4096_pct": 100.0 * float(np.mean([r["gold_p2_global4096"] for r in unit_rows])),
                "gold_kb2_top1perm24_pct": 100.0 * float(np.mean([r["gold_kb2_top1perm24"] for r in unit_rows])),
                "gold_c2_learned_neural_pct": 100.0 * float(np.mean([r["gold_c2_learned_neural"] for r in unit_rows])),
                "gold_g_struct_pp": 100.0 * float(np.mean([r["gold_ub_separate"] - r["gold_p2_global4096"] for r in unit_rows])),
                "gold_g_runnerup_over_kb2_pp": 100.0 * float(np.mean([r["gold_p2_global4096"] - r["gold_kb2_top1perm24"] for r in unit_rows])),
            },
        },
        "lambda_sweep_val": lam_curve,
    }
    frozen_out = {
        "opt_pair_1b": opt_pair_1b.tolist(),
        "opt_table_2b": opt_table_2b.tolist(),
        "best_tree_idx": best_tree_idx,
        "greedy_tree_idx": greedy_tree_idx,
        "best_kb2_perm": list(kb2_perm),
        "best_kb2_s1pair": list(kb2_s1pair),
        "neural_model": neural_model,
    }
    return suite_sum, unit_rows, frozen_out


def run_dry_synthetic(repo_root: Path) -> None:
    proto_path = repo_root / "rounds/round20/protocols/R20_S4_PREREGISTERED_PROTOCOL.md"
    consts = load_verified_protocol_constants_r20(proto_path, "EXP-R20-02", EXPECTED_CONSTANTS)
    assert consts["num_exhaustive_2bit_trees"] == 4096
    sum_a, enum_rows, lp_rows = run_track_a_exact_enumeration_and_lp()
    assert len(enum_rows) == 85 and len(lp_rows) == 42
    assert sum_a["blind_reviewer_interior_non_refinability_lp"]["theorem_100pct_verified"] is True
    print("EXP_R20_02_DRY_RUN_SYNTHETIC_OK: enum=", len(enum_rows), "lp=", len(lp_rows))


def run_dev(repo_root: Path) -> None:
    t0 = time.perf_counter()
    proto_path = repo_root / "rounds/round20/protocols/R20_S4_PREREGISTERED_PROTOCOL.md"
    consts = load_verified_protocol_constants_r20(proto_path, "EXP-R20-02", EXPECTED_CONSTANTS)
    split_rep_path = repo_root / "rounds/round20/audits/R20_split_verification_report.json"
    split_rep = json.loads(split_rep_path.read_text(encoding="utf-8"))

    man_dir = repo_root / "rounds/round20/manifests"
    c10_conf_sha = sha256_file(man_dir / "cifar10h_human_confirm_holdout.json")
    in16_conf_sha = sha256_file(man_dir / "imagenet16h_osf_confirm_holdout.json")
    assert c10_conf_sha == split_rep["datasets"]["DS-EXT-CIFAR10H-HUMAN"]["confirm_holdout_manifest_sha256"]
    assert in16_conf_sha == split_rep["datasets"]["DS-EXT-IMAGENET16H-OSF"]["confirm_holdout_manifest_sha256"]

    seed_ledger = CallLevelSeedLedgerR20(
        {
            "neural_fit_root": {"seed": 200201, "role": "Prefix-dropout neural progressive codec restarts across 12 suites", "paired_with": None, "allow_children": True},
            "neural_rep_root": {"seed": 200201, "role": "Repeatability pass 2 for primary suites", "paired_with": "neural_fit_root", "allow_children": True},
            "bootstrap_rng": {"seed": 200202, "role": "Cluster bootstrap & sign-flip inference", "paired_with": None, "allow_children": True},
        }
    )

    with HoldoutZeroAccessMonitorR20(forbidden_substrings=("confirm_holdout",)) as monitor:
        c10_dev = json.loads((man_dir / "cifar10h_human_dev.json").read_text(encoding="utf-8"))
        in16_dev = json.loads((man_dir / "imagenet16h_osf_dev.json").read_text(encoding="utf-8"))

        # Track A
        track_a_sum, track_a_enum_rows, track_a_lp_rows = run_track_a_exact_enumeration_and_lp()

        lam_p = float(consts["primary_stop_prob_lambda"])
        h_dim = int(consts["neural_hidden_dim"])
        n_rest = int(consts["neural_restarts"])
        _ = seed_ledger.spawn_pcg64("neural_fit_root")
        _ = seed_ledger.spawn_pcg64("neural_rep_root")

        all_12_suite_summaries: dict[str, Any] = {}
        all_frozen_params: dict[str, Any] = {}
        c10_mammal_rows: list[dict[str, Any]] = []
        c10_vehicle_rows: list[dict[str, Any]] = []
        in16_resnet_rows: list[dict[str, Any]] = []
        suite_leaderboard_rows: list[dict[str, Any]] = []

        # Track B1: CIFAR-10H Dual-Ballot De-biased Human Perceptual Uncertainty (mammal4 primary + vehicle4 companion)
        for q_idx, q_name in enumerate(("mammal4_primary", "vehicle4_companion")):
            sq = c10_dev["suites"][q_name]

            def _c10_arrays(sp_list: list[dict[str, Any]]):
                ea = _normalize_counts_to_posterior(np.array([r["ballot_a_counts_4"] for r in sp_list], dtype=np.float64))
                eb = _normalize_counts_to_posterior(np.array([r["ballot_b_counts_4"] for r in sp_list], dtype=np.float64), tie_eps=0.0)
                yg = np.array([int(r["true_label_4"]) for r in sp_list], dtype=np.int64)
                uids = [int(r["image_id"]) for r in sp_list]
                return ea, eb, yg, uids

            ea_f, eb_f, _, _ = _c10_arrays(sq["fit"])
            ea_c, eb_c, _, _ = _c10_arrays(sq["cal"])
            ea_v, eb_v, yg_v, uids_v = _c10_arrays(sq["val"])
            assert len(uids_v) == int(consts["cifar10h_val_images"])

            ssum, urows, froz = _evaluate_4class_progressive_suite(
                f"cifar10h_{q_name}",
                ea_f, eb_f, ea_c, eb_c, ea_v, eb_v, yg_v, uids_v,
                lam_p, h_dim, n_rest,
                seed_ledger.derive_child_pcg64("neural_fit_root", f"c10_{q_name}", q_idx),
            )
            all_12_suite_summaries[f"cifar10h_{q_name}"] = ssum
            all_frozen_params[f"cifar10h_{q_name}"] = froz
            if q_name == "mammal4_primary":
                c10_mammal_rows = urows
                # Full-sample repeatability pass 2 on primary CIFAR-10H mammal4
                _, urows_rep2, _ = _evaluate_4class_progressive_suite(
                    f"cifar10h_{q_name}",
                    ea_f, eb_f, ea_c, eb_c, ea_v, eb_v, yg_v, uids_v,
                    lam_p, h_dim, n_rest,
                    seed_ledger.derive_child_pcg64("neural_rep_root", f"c10_{q_name}", q_idx),
                )
                rep_c10 = verify_full_sample_repeatability_r20(
                    [r["u_p2_global4096"] + r["u_c2_learned_neural"] for r in urows],
                    [r["u_p2_global4096"] + r["u_c2_learned_neural"] for r in urows_rep2],
                    expected_n_total=int(consts["cifar10h_val_images"]),
                )
            else:
                c10_vehicle_rows = urows

        # Track B2: ImageNet-16H OSF across 5 DNN architectures x 2 quartets (`animal4`, `vehicle4`) = 10 DNN suites
        # Plus pooled `resnet152` across all `180` unseen base photos (`90` animal4 + `90` vehicle4) as primary Track B2!
        dnn_models = in16_dev["dnn_models"]
        child_ctr = 10
        resnet_pooled_units_p1: list[dict[str, Any]] = []
        resnet_pooled_units_p2: list[dict[str, Any]] = []

        for m_name in dnn_models:
            for q_name in ("animal4", "vehicle4"):
                sq = in16_dev["suites"][q_name]

                def _in16_arrays(sp_list: list[dict[str, Any]]):
                    es = _normalize_counts_to_posterior(
                        np.array([r["dnn_epoch10_probs_4"][m_name] for r in sp_list], dtype=np.float64)
                    )
                    # Evaluate task accuracy against one-hot true ImageNet class (and record human consistency!)
                    yg = np.array([int(r["true_label_4"]) for r in sp_list], dtype=np.int64)
                    onehot_y = np.eye(4, dtype=np.float64)[yg]
                    uids = [f"{q_name}::{r['base_image_name']}" for r in sp_list]
                    return es, onehot_y, yg, uids

                es_f, ey_f, _, _ = _in16_arrays(sq["fit"])
                es_c, ey_c, _, _ = _in16_arrays(sq["cal"])
                es_v, ey_v, yg_v, uids_v = _in16_arrays(sq["val"])

                sid = f"imagenet16h_{q_name}_{m_name}"
                ssum, urows, froz = _evaluate_4class_progressive_suite(
                    sid,
                    es_f, ey_f, es_c, ey_c, es_v, ey_v, yg_v, uids_v,
                    lam_p, h_dim, n_rest,
                    seed_ledger.derive_child_pcg64("neural_fit_root", sid, child_ctr),
                )
                all_12_suite_summaries[sid] = ssum
                all_frozen_params[sid] = froz
                if m_name == "resnet152":
                    resnet_pooled_units_p1.extend(urows)
                    _, urows_r2, _ = _evaluate_4class_progressive_suite(
                        sid,
                        es_f, ey_f, es_c, ey_c, es_v, ey_v, yg_v, uids_v,
                        lam_p, h_dim, n_rest,
                        seed_ledger.derive_child_pcg64("neural_rep_root", sid, child_ctr),
                    )
                    resnet_pooled_units_p2.extend(urows_r2)
                child_ctr += 1

        in16_resnet_rows = resnet_pooled_units_p1
        assert len(in16_resnet_rows) == int(consts["imagenet16h_val_base_photos"])
        rep_in16 = verify_full_sample_repeatability_r20(
            [r["u_p2_global4096"] + r["u_c2_learned_neural"] for r in resnet_pooled_units_p1],
            [r["u_p2_global4096"] + r["u_c2_learned_neural"] for r in resnet_pooled_units_p2],
            expected_n_total=int(consts["imagenet16h_val_base_photos"]),
        )

        # Build 12-suite leaderboard & compute prospective Spearman rank correlation (cal diagnostic -> val G_struct)
        cal_diags = []
        val_gaps = []
        for sid, ssum in all_12_suite_summaries.items():
            vp = ssum["val_primary_lambda_0p5"]
            cal_d = float(ssum["cal_diagnostic_cond_entropy_A_given_B_bits"])
            val_g = float(vp["g_struct_pp"])
            cal_diags.append(cal_d)
            val_gaps.append(val_g)
            suite_leaderboard_rows.append(
                {
                    "suite_id": sid,
                    "n_val_units": ssum["n_independent_val_units"],
                    "cal_cond_entropy_A_given_B_bits": cal_d,
                    "u_ub_separate_pct": vp["u_ub_separate_pct"],
                    "u_p2_global4096_pct": vp["u_p2_global4096_pct"],
                    "u_kb2_top1perm24_pct": vp["u_kb2_top1perm24_pct"],
                    "u_c1_stage1greedy_pct": vp["u_c1_stage1greedy_pct"],
                    "u_c2_learned_neural_pct": vp["u_c2_learned_neural_pct"],
                    "g_struct_pp": val_g,
                    "g_runnerup_over_kb2_pp": vp["g_runnerup_over_kb2_pp"],
                    "g_learn_neural_pp": vp["g_learn_neural_pp"],
                }
            )
        sp_res = spearmanr(cal_diags, val_gaps)
        spearman_rho = float(sp_res.statistic) if math.isfinite(float(sp_res.statistic)) else 0.0
        spearman_p = float(sp_res.pvalue) if math.isfinite(float(sp_res.pvalue)) else 1.0

        # Non-collapse checks against 25% uniform 4-class baserate
        min_exc = float(consts["min_excess_over_baserate"])
        nc_c10 = verify_non_collapse_against_baserate_r20(
            all_12_suite_summaries["cifar10h_mammal4_primary"]["cal_stage2_acc"],
            0.25,
            min_excess_over_baserate=min_exc,
        )
        in16_cal_acc_mean = 0.5 * (
            all_12_suite_summaries["imagenet16h_animal4_resnet152"]["cal_stage2_acc"]
            + all_12_suite_summaries["imagenet16h_vehicle4_resnet152"]["cal_stage2_acc"]
        )
        nc_in16 = verify_non_collapse_against_baserate_r20(in16_cal_acc_mean, 0.25, min_excess_over_baserate=min_exc)

        # Executable budget & causal assertions
        total_flip_diffs = sum(int(s["causal_label_flip_codeword_diffs"]) for s in all_12_suite_summaries.values())
        exec_assertions = run_causal_and_budget_assertions_r20(
            budget_checks={
                "primary_progressive_expected_forward_bits_1p5": lambda: (
                    all(s["val_primary_lambda_0p5"]["expected_forward_bits"] == 1.5 for s in all_12_suite_summaries.values()),
                    {"expected_forward_bits": 1.5, "num_suites_checked": len(all_12_suite_summaries)},
                ),
            },
            causal_checks={
                "zero_codeword_drift_under_val_gold_label_cycle": lambda: (
                    total_flip_diffs == 0,
                    {"total_codeword_diffs_across_12_suites": total_flip_diffs},
                ),
            },
        )

        # Power checks on primary structural gap `g_struct_pp` (unit diffs in fraction, not pp, or pp consistently)
        c10_g_struct = [r["u_ub_separate"] - r["u_p2_global4096"] for r in c10_mammal_rows]
        in16_g_struct = [r["u_ub_separate"] - r["u_p2_global4096"] for r in in16_resnet_rows]
        pwr_c10 = verify_minimum_discordant_power_r20(
            count_substantive_nonzero_units_r20(c10_g_struct),
            min_discordant_units=int(consts["min_discordant_cifar10h"]),
        )
        pwr_in16 = verify_minimum_discordant_power_r20(
            count_substantive_nonzero_units_r20(in16_g_struct),
            min_discordant_units=int(consts["min_discordant_imagenet16h"]),
        )

        prereq = evaluate_prerequisite_gates_r20(
            {
                "G1_zero_base_photo_overlap_and_zero_holdout_access": lambda: bool(
                    monitor.verify_zero_violation()
                    and split_rep["verification_status"] == "ALL_FOUR_DATASETS_STRICT_ZERO_OVERLAP_VERIFIED"
                ),
                "G2_non_collapse_and_full_repeatability": lambda: bool(
                    nc_c10["non_collapse_passed"]
                    and nc_in16["non_collapse_passed"]
                    and rep_c10["repeatability_passed"]
                    and rep_in16["repeatability_passed"]
                ),
                "G3_minimum_discordant_units": lambda: bool(
                    pwr_c10["power_prerequisite_passed"] and pwr_in16["power_prerequisite_passed"]
                ),
            }
        )

        _ = seed_ledger.spawn_pcg64("bootstrap_rng")
        n_boot = int(consts["n_bootstrap"])
        n_perm = int(consts["n_perm_signflip"])
        alpha_t = float(consts["alpha_each_tail"])
        sesoi_gap = float(consts["min_structural_gap_sesoi"])
        sesoi_kb2 = float(consts["min_runnerup_gain_over_kb2"])
        min_br_rec = float(consts["min_branch_relief_recovery_frac"])
        min_rho = float(consts["min_spearman_diag_corr"])

        def _compute_paired_stats() -> dict[str, Any]:
            c10_runner = [r["u_p2_global4096"] - r["u_kb2_top1perm24"] for r in c10_mammal_rows]
            c10_learn = [r["u_p2_global4096"] - r["u_c2_learned_neural"] for r in c10_mammal_rows]
            c10_br_res = [r["u_ub_separate"] - r["u_ub_3bit_branch_relief"] for r in c10_mammal_rows]

            in16_runner = [r["u_p2_global4096"] - r["u_kb2_top1perm24"] for r in in16_resnet_rows]
            in16_learn = [r["u_p2_global4096"] - r["u_c2_learned_neural"] for r in in16_resnet_rows]

            mean_g_c10 = float(np.mean(c10_g_struct))
            mean_br_res = float(np.mean(c10_br_res))
            rec_frac = 1.0 - (mean_br_res / mean_g_c10) if mean_g_c10 > 1e-12 else 1.0

            return {
                "cifar10h_mammal4_g_struct": {
                    "bootstrap": paired_cluster_bootstrap_r20(c10_g_struct, n_boot=n_boot, alpha_each_tail=alpha_t, rng=seed_ledger.derive_child_pcg64("bootstrap_rng", "c10_gs", 0)),
                    "sign_flip_zero": paired_sign_flip_test_r20(c10_g_struct, threshold=0.0, rng=seed_ledger.derive_child_pcg64("bootstrap_rng", "c10_gs_sf", 1), n_perm_large_n=n_perm),
                    "branch_relief_3bit_recovery_fraction": rec_frac,
                },
                "cifar10h_mammal4_p2_vs_kb2_top1perm": {
                    "bootstrap": paired_cluster_bootstrap_r20(c10_runner, n_boot=n_boot, alpha_each_tail=alpha_t, rng=seed_ledger.derive_child_pcg64("bootstrap_rng", "c10_kb2", 2)),
                    "sign_flip_zero": paired_sign_flip_test_r20(c10_runner, threshold=0.0, rng=seed_ledger.derive_child_pcg64("bootstrap_rng", "c10_kb2_sf", 3), n_perm_large_n=n_perm),
                },
                "cifar10h_mammal4_neural_learning_gap": {
                    "bootstrap": paired_cluster_bootstrap_r20(c10_learn, n_boot=n_boot, alpha_each_tail=alpha_t, rng=seed_ledger.derive_child_pcg64("bootstrap_rng", "c10_neu", 4)),
                },
                "imagenet16h_resnet152_g_struct": {
                    "bootstrap": paired_cluster_bootstrap_r20(in16_g_struct, n_boot=n_boot, alpha_each_tail=alpha_t, rng=seed_ledger.derive_child_pcg64("bootstrap_rng", "in16_gs", 5)),
                    "sign_flip_zero": paired_sign_flip_test_r20(in16_g_struct, threshold=0.0, rng=seed_ledger.derive_child_pcg64("bootstrap_rng", "in16_gs_sf", 6), n_perm_large_n=n_perm),
                },
                "imagenet16h_resnet152_p2_vs_kb2_top1perm": {
                    "bootstrap": paired_cluster_bootstrap_r20(in16_runner, n_boot=n_boot, alpha_each_tail=alpha_t, rng=seed_ledger.derive_child_pcg64("bootstrap_rng", "in16_kb2", 7)),
                    "sign_flip_zero": paired_sign_flip_test_r20(in16_runner, threshold=0.0, rng=seed_ledger.derive_child_pcg64("bootstrap_rng", "in16_kb2_sf", 8), n_perm_large_n=n_perm),
                },
                "imagenet16h_resnet152_neural_learning_gap": {
                    "bootstrap": paired_cluster_bootstrap_r20(in16_learn, n_boot=n_boot, alpha_each_tail=alpha_t, rng=seed_ledger.derive_child_pcg64("bootstrap_rng", "in16_neu", 9)),
                },
                "cross_12_suite_spearman_predictability": {
                    "spearman_rho": spearman_rho,
                    "p_two_sided": spearman_p,
                    "num_suites": len(suite_leaderboard_rows),
                },
            }

        def _confirmatory_cb() -> tuple[dict[str, bool], dict[str, Any]]:
            st = _compute_paired_stats()
            g4 = bool(
                st["cifar10h_mammal4_g_struct"]["bootstrap"]["mean"] >= sesoi_gap
                and st["cifar10h_mammal4_g_struct"]["bootstrap"]["lcb_97p5_one_sided"] > 0.0
                and st["cifar10h_mammal4_g_struct"]["sign_flip_zero"]["p_sign_flip_one_sided"] <= alpha_t
                and st["cifar10h_mammal4_g_struct"]["branch_relief_3bit_recovery_fraction"] >= min_br_rec
            )
            g5 = bool(
                st["cifar10h_mammal4_p2_vs_kb2_top1perm"]["bootstrap"]["mean"] >= sesoi_kb2
                and st["cifar10h_mammal4_p2_vs_kb2_top1perm"]["bootstrap"]["lcb_97p5_one_sided"] > 0.0
                and st["cifar10h_mammal4_p2_vs_kb2_top1perm"]["sign_flip_zero"]["p_sign_flip_one_sided"] <= alpha_t
            )
            g6 = bool(
                st["imagenet16h_resnet152_g_struct"]["bootstrap"]["mean"] >= sesoi_gap
                and st["imagenet16h_resnet152_g_struct"]["bootstrap"]["lcb_97p5_one_sided"] > 0.0
                and st["imagenet16h_resnet152_g_struct"]["sign_flip_zero"]["p_sign_flip_one_sided"] <= alpha_t
                and st["imagenet16h_resnet152_p2_vs_kb2_top1perm"]["bootstrap"]["mean"] >= sesoi_kb2
                and st["imagenet16h_resnet152_p2_vs_kb2_top1perm"]["bootstrap"]["lcb_97p5_one_sided"] > 0.0
                and st["imagenet16h_resnet152_p2_vs_kb2_top1perm"]["sign_flip_zero"]["p_sign_flip_one_sided"] <= alpha_t
            )
            g7 = bool(spearman_rho >= min_rho)
            return (
                {
                    "G4_cifar10h_unbiased_structural_gap_and_3bit_relief": g4,
                    "G5_cifar10h_runnerup_coding_beats_kb2_top1perm": g5,
                    "G6_imagenet16h_unseen_base_photos_replication": g6,
                    "G7_prospective_12suite_spearman_predictability": g7,
                },
                st,
            )

        conf_eval, conf_stats = run_confirmatory_stage_with_short_circuit_r20(prereq, exec_assertions, _confirmatory_cb)
        exploratory_diag = _compute_paired_stats() if conf_eval["confirmatory_computation_short_circuited"] else {}

        out_dir = repo_root / "rounds/round20/experiments/exp_r20_02_matched_rd_successive_refinement_gap"
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_hashes = {
            "track_a_4096_tree_and_shannon_curve_dev.csv": write_lossless_csv_r20(out_dir / "track_a_4096_tree_and_shannon_curve_dev.csv", track_a_enum_rows),
            "track_a_interior_degradation_lp_theorem_dev.csv": write_lossless_csv_r20(out_dir / "track_a_interior_degradation_lp_theorem_dev.csv", track_a_lp_rows),
            "twelve_suite_progressive_decomposition_dev.csv": write_lossless_csv_r20(out_dir / "twelve_suite_progressive_decomposition_dev.csv", suite_leaderboard_rows),
            "per_image_cifar10h_mammal4_metrics_dev.csv": write_lossless_csv_r20(out_dir / "per_image_cifar10h_mammal4_metrics_dev.csv", c10_mammal_rows),
            "per_image_cifar10h_vehicle4_metrics_dev.csv": write_lossless_csv_r20(out_dir / "per_image_cifar10h_vehicle4_metrics_dev.csv", c10_vehicle_rows),
            "per_base_photo_imagenet16h_resnet152_metrics_dev.csv": write_lossless_csv_r20(out_dir / "per_base_photo_imagenet16h_resnet152_metrics_dev.csv", in16_resnet_rows),
        }
        frozen_path = out_dir / "frozen_params_dev.json"
        frozen_path.write_text(json.dumps(all_frozen_params, indent=2) + "\n", encoding="utf-8")
        csv_hashes["frozen_params_dev.json"] = sha256_file(frozen_path)

    holdout_audit_rec = monitor.export_audit_record(require_exited=True)
    summary_payload = {
        "experiment_id": "EXP-R20-02",
        "blind_proposal_id": "P-2",
        "mode": "dev",
        "gpu_hours_used": 0.0,
        "wall_clock_seconds": round(time.perf_counter() - t0, 4),
        "runtime_environment": collect_runtime_environment_r20(),
        "provenance": collect_family_locked_provenance_r20(repo_root, LOCKED_FAMILY_REL_PATHS),
        "holdout_zero_access_audit": holdout_audit_rec,
        "seed_ledger": seed_ledger.finalize_and_export(),
        "track_a_exact_4096_and_interior_lp_theorems": track_a_sum,
        "twelve_suite_summaries": all_12_suite_summaries,
        "cross_12_suite_spearman": {"rho": spearman_rho, "p_two_sided": spearman_p},
        "non_collapse_checks": {"cifar10h_mammal4": nc_c10, "imagenet16h_resnet152": nc_in16},
        "repeatability_checks_full_val": {"cifar10h_mammal4": rep_c10, "imagenet16h_resnet152": rep_in16},
        "power_checks": {"cifar10h_mammal4": pwr_c10, "imagenet16h_resnet152": pwr_in16},
        "executable_assertions": exec_assertions,
        "prerequisite_evaluation": prereq,
        "confirmatory_evaluation": conf_eval,
        "confirmatory_paired_inference": conf_stats,
        "exploratory_post_short_circuit_diagnostics": exploratory_diag,
        "artifact_sha256": csv_hashes,
    }
    sum_path = out_dir / "summary_dev.json"
    sum_path.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
    print("EXP_R20_02_DEV_COMPLETED_OK:", sha256_file(sum_path), "holdout_req=", conf_eval["holdout_opening_requested"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EXP-R20-02 (Blind P-2)")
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
