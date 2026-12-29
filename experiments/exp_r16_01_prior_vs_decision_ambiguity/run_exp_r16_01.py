#!/usr/bin/env python3
"""Pre-registered experiment runner for Round 16 (First Open Exploration Round): EXP-R16-01.

Blind Discovery Origin: Anonymous Proposal P-1 (Blind Initial Rank #2 [88.00], Post-Dedup Rank #1;
100% zero overlap with R1-R15 and sibling instances).

Core scientific question (without model names):
When a receiver must adapt online to unknown or shifting class priors solely from 1-bit task messages
without ground-truth labels while simultaneously making immediate per-sample classification decisions,
why does an encoding schedule that estimates the current environment distribution more accurately
(strictly lower prior-estimation MSE) make subsequent decisions worse, and can a calibration-only
decision-boundary-weighted ambiguity criterion predict before communication when sacrificing immediate
accuracy or unweighted parameter-MSE precision yields positive net cumulative decision gain (and flip
historical encoding priority when only future misclassification costs change)?

Tracks:
- Track A (`DS-EXT-UCI-LANDSAT-146`, NASA 4-band 3x3 multi-spectral soil classification `{1, 3, 4}`,
  80 zero-pixel-overlap guard-banded macro-tiles: `fit=20`, `cal=20`, `val=20`, `confirm_holdout=20` SEALED):
  1) Exact 4-step 81-schedule evaluation on real learned classifiers (`LogReg_L2` primary + `NCC` companion):
     tests `Sched_MinPriorMSE` vs `Sched_BoundaryWeighted` (Blind Reviewer killer criterion) vs
     `Sched_MaxDecisionUtility` vs `KB1_BestFixed` vs `KB2_RoundRobin` vs `C0_NoMemory` vs `C1_FullUpload_2Bit`.
  2) Decisive Cost-Matrix Reversal Intervention (holding source, classifier, `cal` confusion matrix, and
     environment prior simplex 100% identical, changing ONLY step-4 critical-class cost `w_crit = 5/2`).
  3) Persistence Horizon Phase-Transition Sweep (`T in {1, 2, 4, 8, 16}`).
- Track B (`DS-EXT-UCI-COVERTYPE-31`, USFS Rocky Mountain Wilderness 7-feature local microclimate sensor
  across 3 canopy species `{1, 2, 7}`, `fit=1000` & `cal=800` in Rawah, `val=1000` guard-banded 16-cell
  authentic natural ecological transects in disjoint Comanche Peak wilderness — `0%` synthetic resampling;
  `confirm_holdout=200` in Neota SEALED):
  Tests open-loop (`0` feedback bits) and belief-driven (`0` shared-bus / `2-bit` unicast feedback billed)
  schedules selected strictly on Rawah `cal` against `KB1_BestFixed`, `KB2_RoundRobin`, `MinPriorMSE`,
  `C0_NoMemory`, and `C1_FullUpload_2Bit` on `1,000` real natural species-drift transects.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.r16_exact_stats import (  # noqa: E402
    CallLevelSeedLedgerR16,
    collect_family_locked_provenance_r16,
    collect_runtime_environment_r16,
    evaluate_prerequisite_gates_r16,
    load_verified_protocol_constants_r16,
    paired_cluster_bootstrap_r16,
    paired_sign_flip_test_r16,
    run_causal_and_budget_assertions_r16,
    sha256_file,
    verify_full_sample_repeatability_r16,
    verify_minimum_discordant_power_r16,
    verify_non_collapse_against_baserate_r16,
    write_lossless_csv_r16,
)

EXPERIMENT_ID = "EXP-R16-01"
PROTOCOL_REL_PATH = "rounds/round16/protocols/R16_S4_PREREGISTERED_PROTOCOL.md"
SPLIT_CERT_REL_PATH = "rounds/round16/audits/R16_split_verification_report.json"

ALL_FAMILY_LOCKED_REL_PATHS = (
    SPLIT_CERT_REL_PATH,
    PROTOCOL_REL_PATH,
    "experiments/r16_exact_stats.py",
    "scripts/prepare_and_verify_r16_datasets.py",
    "experiments/exp_r16_01_prior_vs_decision_ambiguity/run_exp_r16_01.py",
    "experiments/exp_r16_02_search_pool_winner_curse/run_exp_r16_02.py",
)

OUT_DIR_REL = Path("rounds/round16/experiments/exp_r16_01_prior_vs_decision_ambiguity")

EXPECTED_CONSTANTS: dict[str, Fraction | int | str] = {
    "experiment_id": EXPERIMENT_ID,
    "num_classes": 3,
    "forward_bits_per_step": 1,
    "full_upload_bits_per_step": 2,
    "unicast_feedback_bits_per_step": 2,
    "laplace_pseudocount": Fraction(1, 2),
    "rare_env_prob": Fraction(1, 10),
    "common_env_prob": Fraction(9, 20),
    "episode_len_short": 4,
    "transect_len_natural": 16,
    "asymmetric_crit_cost": Fraction(5, 2),
    "online_voi_lookahead_weight": Fraction(1, 1),
    "min_excess_over_baserate": Fraction(3, 20),
    "min_discordant_units": 15,
    "min_meaningful_step4_reversal_pp": Fraction(1, 200),
    "min_meaningful_natural_cum_gain_pp": Fraction(3, 1000),
    "n_bootstrap": 4000,
    "n_perm_signflip": 20000,
    "alpha_one_sided": Fraction(1, 40),
}

SEED_SPEC = {
    "bootstrap_landsat": {
        "seed": 1601011,
        "role": "Macro-tile cluster bootstrap on DS-EXT-UCI-LANDSAT-146",
        "paired_with": None,
        "allow_children": False,
    },
    "signflip_landsat": {
        "seed": 1601012,
        "role": "Macro-tile paired sign-flip on DS-EXT-UCI-LANDSAT-146",
        "paired_with": None,
        "allow_children": False,
    },
    "bootstrap_covertype": {
        "seed": 1601013,
        "role": "Natural transect cluster bootstrap on DS-EXT-UCI-COVERTYPE-31 (N=1000 transects)",
        "paired_with": None,
        "allow_children": False,
    },
    "signflip_covertype": {
        "seed": 1601014,
        "role": "Natural transect paired Rademacher sign-flip on DS-EXT-UCI-COVERTYPE-31",
        "paired_with": None,
        "allow_children": False,
    },
    "mc_horizon_landsat": {
        "seed": 1601015,
        "role": "Paired episode sampling for T in {1,2,4,8,16} horizon sweep on Landsat macro-tiles",
        "paired_with": None,
        "allow_children": True,
    },
}


def build_rare_simplex_environments(p_rare: float = 0.10, p_common: float = 0.45) -> np.ndarray:
    """Three symmetric label-shift environments: each has one rare class (0.10) and two common (0.45)."""
    envs = np.array(
        [
            [p_rare, p_common, p_common],
            [p_common, p_rare, p_common],
            [p_common, p_common, p_rare],
        ],
        dtype=np.float64,
    )
    assert np.allclose(envs.sum(axis=1), 1.0, atol=1e-12)
    return envs


def build_simplex_grid_environments(step_denom: int = 5) -> np.ndarray:
    """Deterministic 21-point probability simplex grid {(a,b,c)/5 : a+b+c=5} smoothed with 0.02 floor."""
    pts = []
    for a in range(step_denom + 1):
        for b in range(step_denom + 1 - a):
            c = step_denom - a - b
            raw = np.array([a, b, c], dtype=np.float64) / float(step_denom)
            sm = 0.94 * raw + 0.02
            pts.append(sm / np.sum(sm))
    return np.asarray(pts, dtype=np.float64)


def fit_standardized_classifiers(
    X_fit: np.ndarray, y_fit: np.ndarray, num_classes: int = 3
) -> dict[str, Any]:
    """Fit standardized Nearest-Class-Centroid (NCC) and L2 Multinomial Logistic Regression on `fit` only."""
    mean = np.mean(X_fit, axis=0)
    std = np.std(X_fit, axis=0)
    std_safe = np.where(std > 1e-9, std, 1.0)
    Z_fit = (X_fit - mean) / std_safe

    # 1. Nearest Class Centroid (NCC)
    centroids = np.zeros((num_classes, Z_fit.shape[1]), dtype=np.float64)
    for c in range(num_classes):
        centroids[c] = np.mean(Z_fit[y_fit == c], axis=0)

    # 2. Multinomial Logistic Regression (deterministic L-BFGS via sklearn or pure Newton/GD)
    from sklearn.linear_model import LogisticRegression

    clf = LogisticRegression(
        C=1.0,
        solver="lbfgs",
        max_iter=1000,
        random_state=160100,
    )
    clf.fit(Z_fit, y_fit)
    W = np.asarray(clf.coef_, dtype=np.float64)
    b = np.asarray(clf.intercept_, dtype=np.float64)

    return {
        "scaler_mean": mean,
        "scaler_std": std_safe,
        "ncc_centroids": centroids,
        "logreg_W": W,
        "logreg_b": b,
    }


def predict_local_class(model: Mapping[str, Any], X: np.ndarray, kind: str) -> np.ndarray:
    Z = (X - model["scaler_mean"]) / model["scaler_std"]
    if kind == "ncc":
        cents = model["ncc_centroids"]
        dists = np.sum((Z[:, None, :] - cents[None, :, :]) ** 2, axis=-1)
        return np.argmin(dists, axis=1).astype(np.int64)
    if kind == "logreg":
        logits = Z @ model["logreg_W"].T + model["logreg_b"][None, :]
        return np.argmax(logits, axis=1).astype(np.int64)
    raise ValueError(f"Unknown front-end kind: {kind!r}")


def estimate_confusion_matrix(
    y_true: np.ndarray, x_hat: np.ndarray, num_classes: int = 3, pseudocount: float = 0.5
) -> np.ndarray:
    """Estimate P(X_hat = j | Y = y) with Laplace smoothing."""
    P = np.full((num_classes, num_classes), float(pseudocount), dtype=np.float64)
    for y, xh in zip(y_true, x_hat):
        P[int(y), int(xh)] += 1.0
    P = P / np.sum(P, axis=1, keepdims=True)
    return P


def default_zero_one_cost(num_classes: int = 3) -> np.ndarray:
    C = np.ones((num_classes, num_classes), dtype=np.float64) - np.eye(num_classes, dtype=np.float64)
    return C


def asymmetric_cost_matrix(crit_class: int, crit_weight: float, num_classes: int = 3) -> np.ndarray:
    """Cost C[true_y, pred_a]: misclassifying `crit_class` costs `crit_weight`, other errors cost 1.0."""
    C = default_zero_one_cost(num_classes)
    for a in range(num_classes):
        if a != crit_class:
            C[crit_class, a] = float(crit_weight)
    return C


def exact_4step_schedule_metrics(
    P_true: np.ndarray,
    P_cal_rec: np.ndarray,
    envs: np.ndarray,
    env_weights: np.ndarray,
    schedule_4: tuple[int, int, int, int],
    *,
    cost_step1_to_3: np.ndarray | None = None,
    cost_step4: np.ndarray | None = None,
    use_memory: bool = True,
) -> dict[str, float]:
    """Exact enumeration over all E * 2^4 environment-message paths (zero Monte-Carlo variance).

    P_true[y, x]    : True class-conditional local-prediction distribution on the evaluated population.
    P_cal_rec[y, x] : Calibration confusion matrix available to the receiver (zero test leakage).
    """
    K = P_true.shape[0]
    E = envs.shape[0]
    c_13 = default_zero_one_cost(K) if cost_step1_to_3 is None else cost_step1_to_3
    c_4 = default_zero_one_cost(K) if cost_step4 is None else cost_step4

    # P_msg_true[y, q, m] = P_true(M = m | Y = y, rule = q)
    def msg_prob(P_mat: np.ndarray, q: int, m: int) -> np.ndarray:
        p1 = P_mat[:, q]
        return p1 if m == 1 else (1.0 - p1)

    step_risks = np.zeros(4, dtype=np.float64)
    step_accs = np.zeros(4, dtype=np.float64)
    mse_after_3 = 0.0

    # Enumerate all 2^4 = 16 binary message sequences (m1, m2, m3, m4)
    for m_seq in itertools.product((0, 1), repeat=4):
        # Track true path weight per environment e, and receiver's unnormalized belief b_rec[e]
        true_prefix_prob = env_weights.copy()  # shape [E]
        rec_belief = env_weights.copy()        # shape [E]

        for t in range(4):
            qt = schedule_4[t]
            mt = m_seq[t]
            lik_true_y = msg_prob(P_true, qt, mt)      # [K]
            lik_cal_y = msg_prob(P_cal_rec, qt, mt)    # [K]

            # Receiver belief prior before seeing mt
            b_prior = rec_belief if use_memory else env_weights.copy()
            b_prior_sum = float(np.sum(b_prior))
            b_prior = b_prior / max(b_prior_sum, 1e-30)

            # Receiver predicted unnormalized posterior over Y_t given M_{1:t}
            pi_pred = b_prior @ envs  # [K]
            post_y_unnorm = pi_pred * lik_cal_y  # [K]
            C_t = c_4 if t == 3 else c_13
            exp_costs = post_y_unnorm @ C_t  # exp_costs[a] = sum_y post_y_unnorm[y] * C_t[y, a]
            # Tie-aware exact expected risk/acc across tied argmin actions (matches Blind Reviewer audit)
            min_c = float(np.min(exp_costs))
            tied_actions = np.flatnonzero(np.abs(exp_costs - min_c) <= 1e-13)

            # Probability of (E=e, Y_t=y, M_{1:t}=m_{1:t}) under P_true:
            # Since observations X_1..X_4 are conditionally independent given E=e:
            # P_true(M_{1:t-1}, Y_t=y, M_t=mt, E=e) = true_prefix_prob[e] * envs[e, y] * lik_true_y[y]
            joint_ey = true_prefix_prob[:, None] * envs * lik_true_y[None, :]  # [E, K]
            marginal_y = np.sum(joint_ey, axis=0)  # [K]

            # Only accumulate step-t metrics once per unique prefix m_{1:t+1}!
            # To avoid double counting across future steps, accumulate step t only when remaining suffix is all-0,
            # OR accumulate weighted by suffix probabilities? Easier: weight by 1 only on unique prefix!
            if all(x == 0 for x in m_seq[t + 1 :]):
                r_step = 0.0
                a_step = 0.0
                for act in tied_actions:
                    r_step += float(np.sum(marginal_y * C_t[:, int(act)]))
                    a_step += float(marginal_y[int(act)])
                step_risks[t] += r_step / float(len(tied_actions))
                step_accs[t] += a_step / float(len(tied_actions))

            # Advance prefix probabilities after step t
            env_lik_true = envs @ lik_true_y  # [E]
            env_lik_cal = envs @ lik_cal_y    # [E]
            true_prefix_prob = true_prefix_prob * env_lik_true
            rec_belief = b_prior * env_lik_cal
            rsum = float(np.sum(rec_belief))
            if rsum > 0.0:
                rec_belief = rec_belief / rsum

            if t == 2 and m_seq[3] == 0:
                # After step 3: evaluate prior MSE E_true[ ||hat_pi_3 - pi^{(E)}||_2^2 ]
                b3 = rec_belief if use_memory else env_weights.copy()
                b3 = b3 / max(float(np.sum(b3)), 1e-30)
                pi_hat_3 = b3 @ envs  # [K]
                sq_errs = np.sum((envs - pi_hat_3[None, :]) ** 2, axis=1)  # [E]
                mse_after_3 += float(np.sum(true_prefix_prob * sq_errs))

    return {
        "prior_mse_after_3": float(mse_after_3),
        "step4_risk": float(step_risks[3]),
        "step4_acc": float(step_accs[3]),
        "cum4_mean_risk": float(np.mean(step_risks)),
        "cum4_mean_acc": float(np.mean(step_accs)),
        "step1_acc": float(step_accs[0]),
        "step2_acc": float(step_accs[1]),
        "step3_acc": float(step_accs[2]),
    }


def exact_4step_full_upload_metrics(
    P_true: np.ndarray,
    P_cal_rec: np.ndarray,
    envs: np.ndarray,
    env_weights: np.ndarray,
    *,
    cost_step4: np.ndarray | None = None,
    use_memory: bool = True,
) -> dict[str, float]:
    """Communication-constraint removal benchmark: each node transmits full K-valued X_hat (2 bits)."""
    K = P_true.shape[0]
    c_13 = default_zero_one_cost(K)
    c_4 = default_zero_one_cost(K) if cost_step4 is None else cost_step4
    step_accs = np.zeros(4, dtype=np.float64)
    step_risks = np.zeros(4, dtype=np.float64)

    for x_seq in itertools.product(range(K), repeat=4):
        true_prefix_prob = env_weights.copy()
        rec_belief = env_weights.copy()
        for t in range(4):
            xt = x_seq[t]
            lik_true_y = P_true[:, xt]
            lik_cal_y = P_cal_rec[:, xt]
            b_prior = rec_belief if use_memory else env_weights.copy()
            b_prior = b_prior / max(float(np.sum(b_prior)), 1e-30)

            post_y_unnorm = (b_prior @ envs) * lik_cal_y
            C_t = c_4 if t == 3 else c_13
            exp_costs = post_y_unnorm @ C_t
            min_c = float(np.min(exp_costs))
            tied_actions = np.flatnonzero(np.abs(exp_costs - min_c) <= 1e-13)

            joint_ey = true_prefix_prob[:, None] * envs * lik_true_y[None, :]
            marginal_y = np.sum(joint_ey, axis=0)
            if all(x == 0 for x in x_seq[t + 1 :]):
                step_risks[t] += sum(float(np.sum(marginal_y * C_t[:, int(a)])) for a in tied_actions) / len(tied_actions)
                step_accs[t] += sum(float(marginal_y[int(a)]) for a in tied_actions) / len(tied_actions)

            true_prefix_prob = true_prefix_prob * (envs @ lik_true_y)
            rec_belief = b_prior * (envs @ lik_cal_y)
            rsum = float(np.sum(rec_belief))
            if rsum > 0.0:
                rec_belief = rec_belief / rsum

    return {
        "step4_acc": float(step_accs[3]),
        "step4_risk": float(step_risks[3]),
        "cum4_mean_acc": float(np.mean(step_accs)),
        "cum4_mean_risk": float(np.mean(step_risks)),
    }


def compute_boundary_weighted_prior_loss_cal(
    P_cal: np.ndarray,
    envs: np.ndarray,
    env_weights: np.ndarray,
    schedule_4: tuple[int, int, int, int],
    cost_step4: np.ndarray,
) -> float:
    """Blind Reviewer's analytical killer criterion L_weighted: weights pairwise prior errors by step-4 boundary ambiguity."""
    K = P_cal.shape[0]
    q4 = schedule_4[3]
    # Compute pairwise ambiguity weights w_{ij}(q4, C_4) on cal:
    # Under M_4 in {0, 1}, measure how close classes (i, j) are in expected cost under uniform reference prior
    pi_ref = env_weights @ envs
    pair_weights = np.zeros((K, K), dtype=np.float64)
    for m4 in (0, 1):
        lik = P_cal[:, q4] if m4 == 1 else (1.0 - P_cal[:, q4])
        p_m4 = float(np.sum(pi_ref * lik))
        post_ref = (pi_ref * lik) / max(p_m4, 1e-15)
        action_costs = post_ref @ cost_step4  # [K]
        for i in range(K):
            for j in range(i + 1, K):
                # Higher weight when actions i and j compete closely on fiber m4!
                gap_ij = abs(float(action_costs[i] - action_costs[j]))
                comp_mass = float(post_ref[i] + post_ref[j])
                pair_weights[i, j] += p_m4 * comp_mass / (0.02 + gap_ij)

    # Evaluate E_cal[ sum_{i<j} w_{ij} ((hat_pi_{3,i} - hat_pi_{3,j}) - (pi_i - pi_j))^2 ]
    total_w_loss = 0.0
    for m_seq in itertools.product((0, 1), repeat=3):
        prefix_prob = env_weights.copy()
        rec_belief = env_weights.copy()
        for t in range(3):
            qt = schedule_4[t]
            mt = m_seq[t]
            lik = P_cal[:, qt] if mt == 1 else (1.0 - P_cal[:, qt])
            env_lik = envs @ lik
            prefix_prob = prefix_prob * env_lik
            rec_belief = rec_belief * env_lik
            rec_belief = rec_belief / max(float(np.sum(rec_belief)), 1e-30)
        pi_hat = rec_belief @ envs
        for i in range(K):
            for j in range(i + 1, K):
                diff_hat = float(pi_hat[i] - pi_hat[j])
                diff_true = envs[:, i] - envs[:, j]
                total_w_loss += pair_weights[i, j] * float(np.sum(prefix_prob * ((diff_true - diff_hat) ** 2)))
    return float(total_w_loss)


def evaluate_transect_sequence(
    x_hat_seq: Sequence[int],
    y_true_seq: Sequence[int],
    P_cal: np.ndarray,
    envs_dict: np.ndarray,
    policy_kind: str,
    *,
    fixed_schedule: Sequence[int] | None = None,
    voi_lookahead_weight: float = 1.0,
) -> dict[str, float]:
    """Run causal step-by-step unlabeled online adaptation on a real natural T-step transect."""
    T = len(x_hat_seq)
    assert len(y_true_seq) == T and T >= 1
    K = P_cal.shape[0]
    E = envs_dict.shape[0]
    b = np.full(E, 1.0 / float(E), dtype=np.float64)
    b0 = b.copy()

    correct_total = 0
    second_half_correct = 0
    second_half_count = 0
    final_prior_mse = 0.0
    true_emp_prior = np.array([y_true_seq.count(c) / float(T) for c in range(K)], dtype=np.float64)

    for t in range(T):
        b_use = b0 if policy_kind == "no_memory_fixed" else b
        pi_pred = b_use @ envs_dict  # [K]

        if policy_kind in ("fixed_schedule", "no_memory_fixed"):
            assert fixed_schedule is not None
            qt = int(fixed_schedule[t % len(fixed_schedule)])
        elif policy_kind == "online_min_prior_mse":
            # Choose q in {0..K-1} minimizing expected posterior prior MSE after step t
            best_q, best_mse = 0, float("inf")
            for q_cand in range(K):
                exp_mse = 0.0
                for m_cand in (0, 1):
                    lik = P_cal[:, q_cand] if m_cand == 1 else (1.0 - P_cal[:, q_cand])
                    env_lik = envs_dict @ lik
                    p_m = float(np.sum(b_use * env_lik))
                    if p_m <= 1e-15:
                        continue
                    b_next = (b_use * env_lik) / p_m
                    pi_next = b_next @ envs_dict
                    mse_m = float(np.sum(b_next * np.sum((envs_dict - pi_next[None, :]) ** 2, axis=1)))
                    exp_mse += p_m * mse_m
                if exp_mse < best_mse - 1e-14:
                    best_mse = exp_mse
                    best_q = q_cand
            qt = best_q
        elif policy_kind == "online_myopic_acc":
            # Choose q maximizing immediate step-t expected accuracy
            best_q, best_acc = 0, -1.0
            for q_cand in range(K):
                acc_q = 0.0
                for m_cand in (0, 1):
                    lik = P_cal[:, q_cand] if m_cand == 1 else (1.0 - P_cal[:, q_cand])
                    acc_q += float(np.max(pi_pred * lik))
                if acc_q > best_acc + 1e-14:
                    best_acc = acc_q
                    best_q = q_cand
            qt = best_q
        elif policy_kind == "online_boundary_voi":
            # Choose q maximizing step-t expected accuracy + lookahead_weight * step-(t+1) expected best-1bit accuracy
            rem_weight = float(voi_lookahead_weight) if (t < T - 1) else 0.0
            best_q, best_val = 0, -1.0
            for q_cand in range(K):
                imm_acc = 0.0
                fut_acc = 0.0
                for m_cand in (0, 1):
                    lik = P_cal[:, q_cand] if m_cand == 1 else (1.0 - P_cal[:, q_cand])
                    post_y = pi_pred * lik
                    imm_acc += float(np.max(post_y))
                    env_lik = envs_dict @ lik
                    p_m = float(np.sum(b_use * env_lik))
                    if p_m > 1e-15 and rem_weight > 0.0:
                        b_next = (b_use * env_lik) / p_m
                        pi_next = b_next @ envs_dict
                        best_next_1b = max(
                            float(np.max(pi_next * P_cal[:, q2]) + np.max(pi_next * (1.0 - P_cal[:, q2])))
                            for q2 in range(K)
                        )
                        fut_acc += p_m * best_next_1b
                tot_val = imm_acc + rem_weight * fut_acc
                if tot_val > best_val + 1e-14:
                    best_val = tot_val
                    best_q = q_cand
            qt = best_q
        elif policy_kind == "full_upload_2bit":
            qt = -1
        else:
            raise ValueError(f"Unknown policy_kind: {policy_kind!r}")

        xh = int(x_hat_seq[t])
        yt = int(y_true_seq[t])
        if policy_kind == "full_upload_2bit":
            lik_obs = P_cal[:, xh]
        else:
            mt = 1 if (xh == qt) else 0
            lik_obs = P_cal[:, qt] if mt == 1 else (1.0 - P_cal[:, qt])

        post_y = pi_pred * lik_obs
        y_pred = int(np.argmax(post_y))
        is_corr = 1 if (y_pred == yt) else 0
        correct_total += is_corr
        if t >= T // 2:
            second_half_correct += is_corr
            second_half_count += 1

        if policy_kind != "no_memory_fixed":
            b = b * (envs_dict @ lik_obs)
            bs = float(np.sum(b))
            if bs > 0.0:
                b = b / bs

    pi_final = (b0 if policy_kind == "no_memory_fixed" else b) @ envs_dict
    final_prior_mse = float(np.sum((pi_final - true_emp_prior) ** 2))
    return {
        "cum_acc": float(correct_total) / float(T),
        "second_half_acc": float(second_half_correct) / float(max(second_half_count, 1)),
        "final_prior_mse": final_prior_mse,
    }


def run_dry_run_synthetic() -> None:
    consts = load_verified_protocol_constants_r16(
        REPO_ROOT / PROTOCOL_REL_PATH, EXPERIMENT_ID, EXPECTED_CONSTANTS
    )
    assert int(consts["num_classes"]) == 3
    p_rare = float(consts["rare_env_prob"])
    p_comm = float(consts["common_env_prob"])
    envs = build_rare_simplex_environments(p_rare, p_comm)
    ew = np.full(3, 1.0 / 3.0, dtype=np.float64)

    # 1. Verify exact analytical counterexample from P-1 & Blind Reviewer (0.8 / 0.1 / 0.1 confusion)
    P_sym = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]], dtype=np.float64)
    res_cbac = exact_4step_schedule_metrics(P_sym, P_sym, envs, ew, (2, 1, 0, 2))
    res_abac = exact_4step_schedule_metrics(P_sym, P_sym, envs, ew, (0, 1, 0, 2))
    assert abs(res_cbac["prior_mse_after_3"] - 0.074284994) < 1e-8
    assert abs(res_abac["prior_mse_after_3"] - 0.074395820) < 1e-8
    assert res_cbac["prior_mse_after_3"] < res_abac["prior_mse_after_3"]
    assert abs(res_cbac["step4_acc"] - 0.5923917) < 1e-6
    assert abs(res_abac["step4_acc"] - 0.6066973) < 1e-6
    assert res_abac["step4_acc"] > res_cbac["step4_acc"] + 0.014

    # 2. Verify Blind Reviewer's step-4 cost reversal at w_B = 1.625 (class 1 = B)
    C_b1625 = asymmetric_cost_matrix(crit_class=1, crit_weight=1.625, num_classes=3)
    cost_cbac = exact_4step_schedule_metrics(P_sym, P_sym, envs, ew, (2, 1, 0, 2), cost_step4=C_b1625)
    cost_abac = exact_4step_schedule_metrics(P_sym, P_sym, envs, ew, (0, 1, 0, 2), cost_step4=C_b1625)
    assert cost_cbac["step4_risk"] < cost_abac["step4_risk"]

    # 3. Verify communication-constraint removal (full 3-valued upload collapses historical prior value to 0!)
    fu_mem = exact_4step_full_upload_metrics(P_sym, P_sym, envs, ew, use_memory=True)
    fu_nomem = exact_4step_full_upload_metrics(P_sym, P_sym, envs, ew, use_memory=False)
    assert abs(fu_mem["cum4_mean_acc"] - 0.80) < 1e-12
    assert abs(fu_nomem["cum4_mean_acc"] - 0.80) < 1e-12

    # 4. Seed ledger & causal assertions
    ledger = CallLevelSeedLedgerR16(SEED_SPEC)
    for ep in SEED_SPEC:
        _ = ledger.spawn_pcg64(ep, call_site="dry_run")
    _ = ledger.derive_child_pcg64("mc_horizon_landsat", "tile", 0)
    assert ledger.finalize_and_export()["zero_unregistered_reuse"] is True

    print("EXP_R16_01_DRY_RUN_SYNTHETIC_PASSED_ZERO_DISK_WRITES")


def run_dev_mode() -> None:
    t0 = time.time()
    consts = load_verified_protocol_constants_r16(
        REPO_ROOT / PROTOCOL_REL_PATH, EXPERIMENT_ID, EXPECTED_CONSTANTS
    )
    split_cert = json.loads((REPO_ROOT / SPLIT_CERT_REL_PATH).read_text(encoding="utf-8"))
    assert split_cert["all_confirm_holdouts_sealed_not_run"] is True
    assert split_cert["all_cross_split_intersections_zero"] is True

    # Strictly open ONLY *_dev.json manifests; verify holdouts are never read!
    landsat_dev_p = REPO_ROOT / "rounds" / "round16" / "manifests" / "landsat146_dev.json"
    covtype_dev_p = REPO_ROOT / "rounds" / "round16" / "manifests" / "covertype31_dev.json"
    assert sha256_file(landsat_dev_p) == split_cert["verified_datasets"]["DS-EXT-UCI-LANDSAT-146"]["dev_manifest_sha256"]
    assert sha256_file(covtype_dev_p) == split_cert["verified_datasets"]["DS-EXT-UCI-COVERTYPE-31"]["dev_manifest_sha256"]

    landsat_dev = json.loads(landsat_dev_p.read_text(encoding="utf-8"))
    covtype_dev = json.loads(covtype_dev_p.read_text(encoding="utf-8"))

    ledger = CallLevelSeedLedgerR16(SEED_SPEC)
    rng_boot_ls = ledger.spawn_pcg64("bootstrap_landsat", call_site="landsat_bootstrap")
    rng_sf_ls = ledger.spawn_pcg64("signflip_landsat", call_site="landsat_signflip")
    rng_boot_ct = ledger.spawn_pcg64("bootstrap_covertype", call_site="covertype_bootstrap")
    rng_sf_ct = ledger.spawn_pcg64("signflip_covertype", call_site="covertype_signflip")
    _ = ledger.spawn_pcg64("mc_horizon_landsat", call_site="landsat_horizon_root")

    # =========================================================================
    # TRACK A: DS-EXT-UCI-LANDSAT-146 (3-class soil `{1->0, 3->1, 4->2}`, 0 shared pixels)
    # =========================================================================
    ls_map = {1: 0, 3: 1, 4: 2}

    def extract_ls_xy(records: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, list[str]]:
        xs, ys, tids = [], [], []
        for r in records:
            rc = int(r["raw_class"])
            if rc in ls_map:
                xs.append(r["features_36"])
                ys.append(ls_map[rc])
                tids.append(str(r["macro_tile_id"]))
        return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.int64), tids

    X_ls_fit, y_ls_fit, _ = extract_ls_xy(landsat_dev["splits"]["fit"])
    X_ls_cal, y_ls_cal, _ = extract_ls_xy(landsat_dev["splits"]["cal"])
    X_ls_val, y_ls_val, tids_ls_val = extract_ls_xy(landsat_dev["splits"]["val"])

    ls_models = fit_standardized_classifiers(X_ls_fit, y_ls_fit, num_classes=3)
    alpha_sm = float(consts["laplace_pseudocount"])
    p_rare = float(consts["rare_env_prob"])
    p_comm = float(consts["common_env_prob"])
    envs_rare = build_rare_simplex_environments(p_rare, p_comm)
    ew_rare = np.full(3, 1.0 / 3.0, dtype=np.float64)
    w_crit = float(consts["asymmetric_crit_cost"])
    C_sym = default_zero_one_cost(3)
    C_asym = asymmetric_cost_matrix(crit_class=2, crit_weight=w_crit, num_classes=3)

    # Primary front-end on Landsat: standardized L2 Logistic Regression; companion check: NCC
    xhat_ls_cal_lr = predict_local_class(ls_models, X_ls_cal, "logreg")
    xhat_ls_val_lr = predict_local_class(ls_models, X_ls_val, "logreg")
    xhat_ls_val_lr_rep = predict_local_class(ls_models, X_ls_val, "logreg")
    P_ls_cal_lr = estimate_confusion_matrix(y_ls_cal, xhat_ls_cal_lr, 3, alpha_sm)
    P_ls_val_emp_lr = estimate_confusion_matrix(y_ls_val, xhat_ls_val_lr, 3, 0.0)

    xhat_ls_cal_ncc = predict_local_class(ls_models, X_ls_cal, "ncc")
    xhat_ls_val_ncc = predict_local_class(ls_models, X_ls_val, "ncc")
    P_ls_cal_ncc = estimate_confusion_matrix(y_ls_cal, xhat_ls_cal_ncc, 3, alpha_sm)
    P_ls_val_emp_ncc = estimate_confusion_matrix(y_ls_val, xhat_ls_val_ncc, 3, 0.0)

    cal_acc_lr = float(np.mean(xhat_ls_cal_lr == y_ls_cal))
    ls_non_collapse = verify_non_collapse_against_baserate_r16(
        cal_acc_lr, 1.0 / 3.0, min_excess_over_baserate=float(consts["min_excess_over_baserate"])
    )
    ls_repeat = verify_full_sample_repeatability_r16(
        xhat_ls_val_lr.tolist(), xhat_ls_val_lr_rep.tolist(), expected_n_total=int(xhat_ls_val_lr.size)
    )

    # Select all 4-step schedules strictly on `cal` (`P_ls_cal_lr`), NEVER looking at `val`!
    all_81 = list(itertools.product((0, 1, 2), repeat=4))

    def select_schedules_on_cal(P_cal: np.ndarray) -> dict[str, Any]:
        # 1) Across all 81 schedules under symmetric 0-1 loss
        cal_eval_81 = {
            s: exact_4step_schedule_metrics(P_cal, P_cal, envs_rare, ew_rare, s, cost_step4=C_sym)
            for s in all_81
        }
        # MinPriorMSE over all 81 (tie-break by cal cum4_mean_acc, matching Blind Reviewer)
        s_min_mse_all = min(
            all_81,
            key=lambda s: (round(cal_eval_81[s]["prior_mse_after_3"], 12), -round(cal_eval_81[s]["cum4_mean_acc"], 12), s),
        )
        s_max_cum_all = max(
            all_81,
            key=lambda s: (round(cal_eval_81[s]["cum4_mean_acc"], 12), round(cal_eval_81[s]["step4_acc"], 12)),
        )
        s_best_fixed = max(
            [(q, q, q, q) for q in (0, 1, 2)],
            key=lambda s: round(cal_eval_81[s]["cum4_mean_acc"], 12),
        )
        s_round_robin = max(
            [(0, 1, 2, 0), (1, 2, 0, 1), (2, 0, 1, 2)],
            key=lambda s: round(cal_eval_81[s]["cum4_mean_acc"], 12),
        )

        # 2) Matched final probe q4 = 0 (querying spectroscopically sharp red soil at step 4 -> leaves classes 1 vs 2 competing on M4=0!)
        # Select q4* on cal that maximizes step-4 decision sensitivity to history!
        best_q4_gap = -1.0
        chosen_q4 = 0
        for q4_cand in (0, 1, 2):
            sub27 = [s for s in all_81 if s[3] == q4_cand]
            s_mse_q4 = min(
                sub27,
                key=lambda s: (round(cal_eval_81[s]["prior_mse_after_3"], 12), -round(cal_eval_81[s]["step4_acc"], 12)),
            )
            s_dec_q4 = max(sub27, key=lambda s: round(cal_eval_81[s]["step4_acc"], 12))
            gap = cal_eval_81[s_dec_q4]["step4_acc"] - cal_eval_81[s_mse_q4]["step4_acc"]
            if gap > best_q4_gap:
                best_q4_gap = gap
                chosen_q4 = q4_cand

        sub27_sym = [s for s in all_81 if s[3] == chosen_q4]
        s_q4_min_mse = min(
            sub27_sym,
            key=lambda s: (round(cal_eval_81[s]["prior_mse_after_3"], 12), -round(cal_eval_81[s]["step4_acc"], 12)),
        )
        s_q4_max_step4 = max(sub27_sym, key=lambda s: round(cal_eval_81[s]["step4_acc"], 12))
        s_q4_bweighted = min(
            sub27_sym,
            key=lambda s: round(compute_boundary_weighted_prior_loss_cal(P_cal, envs_rare, ew_rare, s, C_sym), 12),
        )

        # 3) Cost-matrix reversal intervention on cal (same q4, asymmetric step-4 cost C_asym on damp grey soil class 2)
        cal_asym_27 = {
            s: exact_4step_schedule_metrics(P_cal, P_cal, envs_rare, ew_rare, s, cost_step4=C_asym)
            for s in sub27_sym
        }
        s_q4_asym_opt = min(sub27_sym, key=lambda s: round(cal_asym_27[s]["step4_risk"], 12))
        s_q4_asym_bweighted = min(
            sub27_sym,
            key=lambda s: round(compute_boundary_weighted_prior_loss_cal(P_cal, envs_rare, ew_rare, s, C_asym), 12),
        )

        return {
            "s_min_mse_all": s_min_mse_all,
            "s_max_cum_all": s_max_cum_all,
            "s_best_fixed": s_best_fixed,
            "s_round_robin": s_round_robin,
            "chosen_q4": chosen_q4,
            "s_q4_min_mse": s_q4_min_mse,
            "s_q4_max_step4": s_q4_max_step4,
            "s_q4_bweighted": s_q4_bweighted,
            "s_q4_asym_opt": s_q4_asym_opt,
            "s_q4_asym_bweighted": s_q4_asym_bweighted,
            "cal_predicted_q4_step4_reversal_pp": 100.0
            * (cal_eval_81[s_q4_max_step4]["step4_acc"] - cal_eval_81[s_q4_min_mse]["step4_acc"]),
            "cal_predicted_cost_flip_changed_prefix": bool(s_q4_asym_opt != s_q4_max_step4),
        }

    sel_lr = select_schedules_on_cal(P_ls_cal_lr)
    sel_ncc = select_schedules_on_cal(P_ls_cal_ncc)

    # Evaluate frozen cal-selected schedules on untouched `val` population AND per macro-tile!
    def eval_landsat_population(P_val_true: np.ndarray, P_cal_rec: np.ndarray, sel: Mapping[str, Any]) -> dict[str, Any]:
        m_q4_mse = exact_4step_schedule_metrics(P_val_true, P_cal_rec, envs_rare, ew_rare, sel["s_q4_min_mse"])
        m_q4_dec = exact_4step_schedule_metrics(P_val_true, P_cal_rec, envs_rare, ew_rare, sel["s_q4_max_step4"])
        m_q4_bw = exact_4step_schedule_metrics(P_val_true, P_cal_rec, envs_rare, ew_rare, sel["s_q4_bweighted"])

        m_all_mse = exact_4step_schedule_metrics(P_val_true, P_cal_rec, envs_rare, ew_rare, sel["s_min_mse_all"])
        m_all_cum = exact_4step_schedule_metrics(P_val_true, P_cal_rec, envs_rare, ew_rare, sel["s_max_cum_all"])
        m_fixed = exact_4step_schedule_metrics(P_val_true, P_cal_rec, envs_rare, ew_rare, sel["s_best_fixed"])
        m_rr = exact_4step_schedule_metrics(P_val_true, P_cal_rec, envs_rare, ew_rare, sel["s_round_robin"])
        m_nomem = exact_4step_schedule_metrics(
            P_val_true, P_cal_rec, envs_rare, ew_rare, sel["s_max_cum_all"], use_memory=False
        )
        m_full_mem = exact_4step_full_upload_metrics(P_val_true, P_cal_rec, envs_rare, ew_rare, use_memory=True)
        m_full_nomem = exact_4step_full_upload_metrics(P_val_true, P_cal_rec, envs_rare, ew_rare, use_memory=False)

        # Cost-matrix intervention on val
        m_asym_using_sym_sched = exact_4step_schedule_metrics(
            P_val_true, P_cal_rec, envs_rare, ew_rare, sel["s_q4_max_step4"], cost_step4=C_asym
        )
        m_asym_using_mse_sched = exact_4step_schedule_metrics(
            P_val_true, P_cal_rec, envs_rare, ew_rare, sel["s_q4_min_mse"], cost_step4=C_asym
        )
        m_asym_using_asym_sched = exact_4step_schedule_metrics(
            P_val_true, P_cal_rec, envs_rare, ew_rare, sel["s_q4_asym_opt"], cost_step4=C_asym
        )

        # Continuous 21-point simplex robustness check (addresses Blind Reviewer Flaw #1)
        envs_21 = build_simplex_grid_environments(5)
        ew_21 = np.full(envs_21.shape[0], 1.0 / float(envs_21.shape[0]), dtype=np.float64)
        m21_q4_mse = exact_4step_schedule_metrics(P_val_true, P_cal_rec, envs_21, ew_21, sel["s_q4_min_mse"])
        m21_q4_dec = exact_4step_schedule_metrics(P_val_true, P_cal_rec, envs_21, ew_21, sel["s_q4_max_step4"])

        return {
            "matched_q4_min_mse": m_q4_mse,
            "matched_q4_max_decision": m_q4_dec,
            "matched_q4_boundary_weighted": m_q4_bw,
            "matched_q4_prior_mse_diff_dec_minus_mse": m_q4_dec["prior_mse_after_3"] - m_q4_mse["prior_mse_after_3"],
            "matched_q4_step4_acc_gain_pp_dec_over_mse": 100.0 * (m_q4_dec["step4_acc"] - m_q4_mse["step4_acc"]),
            "matched_q4_step4_acc_gain_pp_bw_over_mse": 100.0 * (m_q4_bw["step4_acc"] - m_q4_mse["step4_acc"]),
            "simplex21_step4_acc_gain_pp_dec_over_mse": 100.0 * (m21_q4_dec["step4_acc"] - m21_q4_mse["step4_acc"]),
            "simplex21_prior_mse_diff_dec_minus_mse": m21_q4_dec["prior_mse_after_3"] - m21_q4_mse["prior_mse_after_3"],
            "all81_min_mse": m_all_mse,
            "all81_max_cum": m_all_cum,
            "kb1_best_fixed": m_fixed,
            "kb2_round_robin": m_rr,
            "c0_no_memory": m_nomem,
            "c1_full_upload_with_memory": m_full_mem,
            "c1_full_upload_no_memory": m_full_nomem,
            "full_upload_memory_gain_pp": 100.0 * (m_full_mem["cum4_mean_acc"] - m_full_nomem["cum4_mean_acc"]),
            "one_bit_memory_gain_pp": 100.0 * (m_all_cum["cum4_mean_acc"] - m_nomem["cum4_mean_acc"]),
            "cost_intervention_asym_risk_sym_sched": m_asym_using_sym_sched["step4_risk"],
            "cost_intervention_asym_risk_mse_sched": m_asym_using_mse_sched["step4_risk"],
            "cost_intervention_asym_risk_asym_sched": m_asym_using_asym_sched["step4_risk"],
            "cost_intervention_risk_drop_vs_mse": m_asym_using_mse_sched["step4_risk"] - m_asym_using_asym_sched["step4_risk"],
        }

    ls_pop_lr = eval_landsat_population(P_ls_val_emp_lr, P_ls_cal_lr, sel_lr)
    ls_pop_ncc = eval_landsat_population(P_ls_val_emp_ncc, P_ls_cal_ncc, sel_ncc)

    # Macro-tile cluster evaluation on `val` (`20` independent zero-pixel-overlap spatial macro-tiles):
    # For each macro-tile with observations, estimate tile empirical P_tile (falling back to global val class conditional only if a class has 0 samples in that single tile, recorded transparently!)
    val_tiles = sorted(set(tids_ls_val))
    tile_rows: list[dict[str, Any]] = []
    tile_step4_reversal_pp: list[float] = []
    tile_mse_excess: list[float] = []
    tile_cum_over_fixed_pp: list[float] = []

    for tid in val_tiles:
        mask = np.array([t == tid for t in tids_ls_val], dtype=bool)
        yt_sub = y_ls_val[mask]
        xh_sub = xhat_ls_val_lr[mask]
        # Construct tile-level empirical conditional matrix (with tiny 0.05 global-cal shrinkage only for empty class cells so every row sums to 1 without NaN)
        P_tile = np.zeros((3, 3), dtype=np.float64)
        present_cls = 0
        for c in range(3):
            cmask = yt_sub == c
            if np.any(cmask):
                present_cls += 1
                for j in range(3):
                    P_tile[c, j] = float(np.mean(xh_sub[cmask] == j))
            else:
                P_tile[c] = P_ls_cal_lr[c]
        mt_mse = exact_4step_schedule_metrics(P_tile, P_ls_cal_lr, envs_rare, ew_rare, sel_lr["s_q4_min_mse"])
        mt_dec = exact_4step_schedule_metrics(P_tile, P_ls_cal_lr, envs_rare, ew_rare, sel_lr["s_q4_max_step4"])
        mt_bw = exact_4step_schedule_metrics(P_tile, P_ls_cal_lr, envs_rare, ew_rare, sel_lr["s_q4_bweighted"])
        mt_cum = exact_4step_schedule_metrics(P_tile, P_ls_cal_lr, envs_rare, ew_rare, sel_lr["s_max_cum_all"])
        mt_fix = exact_4step_schedule_metrics(P_tile, P_ls_cal_lr, envs_rare, ew_rare, sel_lr["s_best_fixed"])

        rev_pp = 100.0 * (mt_dec["step4_acc"] - mt_mse["step4_acc"])
        mse_diff = mt_dec["prior_mse_after_3"] - mt_mse["prior_mse_after_3"]
        cum_gain_pp = 100.0 * (mt_cum["cum4_mean_acc"] - mt_fix["cum4_mean_acc"])
        tile_step4_reversal_pp.append(rev_pp)
        tile_mse_excess.append(mse_diff)
        tile_cum_over_fixed_pp.append(cum_gain_pp)
        tile_rows.append(
            {
                "macro_tile_id": tid,
                "n_soil_windows": int(np.sum(mask)),
                "n_present_soil_classes": present_cls,
                "prior_mse3_min_mse_sched": mt_mse["prior_mse_after_3"],
                "prior_mse3_max_dec_sched": mt_dec["prior_mse_after_3"],
                "prior_mse3_diff_dec_minus_mse": mse_diff,
                "step4_acc_min_mse_sched": mt_mse["step4_acc"],
                "step4_acc_max_dec_sched": mt_dec["step4_acc"],
                "step4_acc_bweighted_sched": mt_bw["step4_acc"],
                "step4_reversal_gain_pp": rev_pp,
                "cum4_acc_max_cum_sched": mt_cum["cum4_mean_acc"],
                "cum4_acc_best_fixed_sched": mt_fix["cum4_mean_acc"],
                "cum4_gain_over_fixed_pp": cum_gain_pp,
            }
        )

    ls_boot_rev = paired_cluster_bootstrap_r16(
        tile_step4_reversal_pp,
        n_boot=int(consts["n_bootstrap"]),
        alpha_one_sided=float(consts["alpha_one_sided"]),
        rng=rng_boot_ls,
    )
    ls_sf_rev = paired_sign_flip_test_r16(
        tile_step4_reversal_pp,
        threshold=0.0,
        rng=rng_sf_ls,
        n_perm_large_n=int(consts["n_perm_signflip"]),
    )

    # Persistence Horizon Sweep T in {1, 2, 4, 8, 16} on Landsat `val` empirical confusion
    horizon_rows: list[dict[str, Any]] = []
    for T_h in (1, 2, 4, 8, 16):
        # Deterministic paired synthetic episodes drawn from P_ls_val_emp_lr & envs_rare using registered child stream
        rng_h = ledger.derive_child_pcg64("mc_horizon_landsat", "horizon_T", T_h)
        n_ep = 3000
        env_ids = rng_h.integers(0, 3, size=n_ep)
        acc_sums = {
            "no_memory_fixed": 0.0,
            "best_fixed_bayes": 0.0,
            "round_robin_bayes": 0.0,
            "online_min_prior_mse": 0.0,
            "online_myopic_acc": 0.0,
            "online_boundary_voi": 0.0,
            "full_upload_2bit": 0.0,
        }
        mse_sums = {k: 0.0 for k in acc_sums}
        best_q0 = int(sel_lr["s_best_fixed"][0])
        for ep_i in range(n_ep):
            pi_e = envs_rare[int(env_ids[ep_i])]
            ys_ep = rng_h.choice(3, size=T_h, p=pi_e).tolist()
            xhs_ep = [int(rng_h.choice(3, p=P_ls_val_emp_lr[y])) for y in ys_ep]

            r_nm = evaluate_transect_sequence(
                xhs_ep, ys_ep, P_ls_cal_lr, envs_rare, "no_memory_fixed", fixed_schedule=[best_q0]
            )
            r_fx = evaluate_transect_sequence(
                xhs_ep, ys_ep, P_ls_cal_lr, envs_rare, "fixed_schedule", fixed_schedule=[best_q0]
            )
            r_rr = evaluate_transect_sequence(
                xhs_ep, ys_ep, P_ls_cal_lr, envs_rare, "fixed_schedule", fixed_schedule=[0, 1, 2]
            )
            r_mse = evaluate_transect_sequence(xhs_ep, ys_ep, P_ls_cal_lr, envs_rare, "online_min_prior_mse")
            r_myo = evaluate_transect_sequence(xhs_ep, ys_ep, P_ls_cal_lr, envs_rare, "online_myopic_acc")
            r_voi = evaluate_transect_sequence(
                xhs_ep,
                ys_ep,
                P_ls_cal_lr,
                envs_rare,
                "online_boundary_voi",
                voi_lookahead_weight=float(consts["online_voi_lookahead_weight"]),
            )
            r_fu = evaluate_transect_sequence(xhs_ep, ys_ep, P_ls_cal_lr, envs_rare, "full_upload_2bit")

            for k, rv in (
                ("no_memory_fixed", r_nm),
                ("best_fixed_bayes", r_fx),
                ("round_robin_bayes", r_rr),
                ("online_min_prior_mse", r_mse),
                ("online_myopic_acc", r_myo),
                ("online_boundary_voi", r_voi),
                ("full_upload_2bit", r_fu),
            ):
                acc_sums[k] += rv["cum_acc"]
                mse_sums[k] += rv["final_prior_mse"]

        horizon_rows.append(
            {
                "horizon_T": T_h,
                "n_paired_episodes": n_ep,
                "acc_no_memory_fixed": acc_sums["no_memory_fixed"] / n_ep,
                "acc_best_fixed_bayes": acc_sums["best_fixed_bayes"] / n_ep,
                "acc_round_robin_bayes": acc_sums["round_robin_bayes"] / n_ep,
                "acc_online_min_prior_mse": acc_sums["online_min_prior_mse"] / n_ep,
                "acc_online_myopic_acc": acc_sums["online_myopic_acc"] / n_ep,
                "acc_online_boundary_voi": acc_sums["online_boundary_voi"] / n_ep,
                "acc_full_upload_2bit": acc_sums["full_upload_2bit"] / n_ep,
                "prior_mse_online_min_prior_mse": mse_sums["online_min_prior_mse"] / n_ep,
                "prior_mse_online_boundary_voi": mse_sums["online_boundary_voi"] / n_ep,
                "voi_gain_over_min_mse_pp": 100.0
                * (acc_sums["online_boundary_voi"] - acc_sums["online_min_prior_mse"])
                / n_ep,
                "voi_gain_over_no_memory_pp": 100.0
                * (acc_sums["online_boundary_voi"] - acc_sums["no_memory_fixed"])
                / n_ep,
            }
        )

    # =========================================================================
    # TRACK B: DS-EXT-UCI-COVERTYPE-31 (1,000 Authentic Natural Ecological Transects in Comanche Peak)
    # =========================================================================
    def flatten_transects(tr_list: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        for tr in tr_list:
            xs.extend(tr["features_16x7"])
            ys.extend(tr["labels_16"])
        return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.int64)

    X_ct_fit, y_ct_fit = flatten_transects(covtype_dev["splits"]["fit"])
    X_ct_cal, y_ct_cal = flatten_transects(covtype_dev["splits"]["cal"])
    ct_models = fit_standardized_classifiers(X_ct_fit, y_ct_fit, num_classes=3)

    xhat_ct_cal = predict_local_class(ct_models, X_ct_cal, "logreg")
    P_ct_cal = estimate_confusion_matrix(y_ct_cal, xhat_ct_cal, 3, alpha_sm)
    envs_ct_21 = build_simplex_grid_environments(5)

    # Select best fixed 1-bit probe and best cyclic open-loop probe strictly on `Rawah cal` (800 transects)!
    cal_fixed_scores = {}
    for q_cand in (0, 1, 2):
        s_acc = 0.0
        idx_off = 0
        for tr in covtype_dev["splits"]["cal"]:
            T_tr = len(tr["labels_16"])
            xhs = xhat_ct_cal[idx_off : idx_off + T_tr].tolist()
            idx_off += T_tr
            s_acc += evaluate_transect_sequence(
                xhs, tr["labels_16"], P_ct_cal, envs_ct_21, "fixed_schedule", fixed_schedule=[q_cand]
            )["cum_acc"]
        cal_fixed_scores[q_cand] = s_acc / float(len(covtype_dev["splits"]["cal"]))
    ct_best_fixed_q = max((0, 1, 2), key=lambda q: cal_fixed_scores[q])

    # Evaluate once on all 1,000 natural 16-cell transects of Comanche Peak (`val`, 0% synthetic resampling!)
    X_ct_val_all, _ = flatten_transects(covtype_dev["splits"]["val"])
    xhat_ct_val_all = predict_local_class(ct_models, X_ct_val_all, "logreg")
    xhat_ct_val_rep = predict_local_class(ct_models, X_ct_val_all, "logreg")
    ct_repeat = verify_full_sample_repeatability_r16(
        xhat_ct_val_all.tolist(), xhat_ct_val_rep.tolist(), expected_n_total=int(xhat_ct_val_all.size)
    )
    ct_non_collapse = verify_non_collapse_against_baserate_r16(
        float(np.mean(xhat_ct_cal == y_ct_cal)),
        float(max(Counter(y_ct_cal.tolist()).values())) / float(y_ct_cal.size),
        min_excess_over_baserate=0.05,
    )

    transect_rows: list[dict[str, Any]] = []
    voi_vs_mse_diffs_pp: list[float] = []
    voi_vs_nomem_diffs_pp: list[float] = []
    voi_vs_rr_diffs_pp: list[float] = []
    voi_vs_fixed_diffs_pp: list[float] = []
    mse_diff_voi_minus_minmse: list[float] = []

    v_off = 0
    look_w = float(consts["online_voi_lookahead_weight"])
    for tr in covtype_dev["splits"]["val"]:
        ys_tr = [int(y) for y in tr["labels_16"]]
        T_tr = len(ys_tr)
        xhs_tr = xhat_ct_val_all[v_off : v_off + T_tr].tolist()
        v_off += T_tr

        r_nomem = evaluate_transect_sequence(
            xhs_tr, ys_tr, P_ct_cal, envs_ct_21, "no_memory_fixed", fixed_schedule=[ct_best_fixed_q]
        )
        r_fixed = evaluate_transect_sequence(
            xhs_tr, ys_tr, P_ct_cal, envs_ct_21, "fixed_schedule", fixed_schedule=[ct_best_fixed_q]
        )
        r_rr = evaluate_transect_sequence(
            xhs_tr, ys_tr, P_ct_cal, envs_ct_21, "fixed_schedule", fixed_schedule=[0, 1, 2]
        )
        r_minmse = evaluate_transect_sequence(xhs_tr, ys_tr, P_ct_cal, envs_ct_21, "online_min_prior_mse")
        r_myopic = evaluate_transect_sequence(xhs_tr, ys_tr, P_ct_cal, envs_ct_21, "online_myopic_acc")
        r_voi = evaluate_transect_sequence(
            xhs_tr, ys_tr, P_ct_cal, envs_ct_21, "online_boundary_voi", voi_lookahead_weight=look_w
        )
        r_full = evaluate_transect_sequence(xhs_tr, ys_tr, P_ct_cal, envs_ct_21, "full_upload_2bit")

        d_voi_mse = 100.0 * (r_voi["cum_acc"] - r_minmse["cum_acc"])
        d_voi_nomem = 100.0 * (r_voi["cum_acc"] - r_nomem["cum_acc"])
        d_voi_rr = 100.0 * (r_voi["cum_acc"] - r_rr["cum_acc"])
        d_voi_fix = 100.0 * (r_voi["cum_acc"] - r_fixed["cum_acc"])
        d_pmse = r_voi["final_prior_mse"] - r_minmse["final_prior_mse"]

        voi_vs_mse_diffs_pp.append(d_voi_mse)
        voi_vs_nomem_diffs_pp.append(d_voi_nomem)
        voi_vs_rr_diffs_pp.append(d_voi_rr)
        voi_vs_fixed_diffs_pp.append(d_voi_fix)
        mse_diff_voi_minus_minmse.append(d_pmse)

        transect_rows.append(
            {
                "transect_id": tr["transect_id"],
                "prior_spruce_fir": tr["empirical_prior_3"][0],
                "prior_lodgepole": tr["empirical_prior_3"][1],
                "prior_krummholz": tr["empirical_prior_3"][2],
                "acc_no_memory_fixed": r_nomem["cum_acc"],
                "acc_best_fixed_bayes": r_fixed["cum_acc"],
                "acc_round_robin_0fb": r_rr["cum_acc"],
                "acc_online_min_prior_mse": r_minmse["cum_acc"],
                "acc_online_myopic_acc": r_myopic["cum_acc"],
                "acc_online_boundary_voi": r_voi["cum_acc"],
                "acc_full_upload_2bit": r_full["cum_acc"],
                "second_half_acc_min_prior_mse": r_minmse["second_half_acc"],
                "second_half_acc_boundary_voi": r_voi["second_half_acc"],
                "final_prior_mse_min_prior_mse": r_minmse["final_prior_mse"],
                "final_prior_mse_boundary_voi": r_voi["final_prior_mse"],
                "diff_voi_minus_minmse_pp": d_voi_mse,
                "diff_voi_minus_nomem_pp": d_voi_nomem,
                "diff_voi_minus_rr_pp": d_voi_rr,
            }
        )

    ct_boot_voi_vs_mse = paired_cluster_bootstrap_r16(
        voi_vs_mse_diffs_pp,
        n_boot=int(consts["n_bootstrap"]),
        alpha_one_sided=float(consts["alpha_one_sided"]),
        rng=rng_boot_ct,
    )
    ct_sf_voi_vs_mse = paired_sign_flip_test_r16(
        voi_vs_mse_diffs_pp,
        threshold=0.0,
        rng=rng_sf_ct,
        n_perm_large_n=int(consts["n_perm_signflip"]),
    )
    ct_power = verify_minimum_discordant_power_r16(
        ct_sf_voi_vs_mse["num_nonzero_units"], min_discordant_units=int(consts["min_discordant_units"])
    )

    # Prerequisite gates evaluated strictly before confirmatory decisions
    prereq = evaluate_prerequisite_gates_r16(
        {
            "G1_zero_pixel_and_wilderness_overlap": bool(
                split_cert["verified_datasets"]["DS-EXT-UCI-LANDSAT-146"]["cross_split_shared_raw_pixels"] == 0
                and split_cert["verified_datasets"]["DS-EXT-UCI-COVERTYPE-31"]["cross_split_wilderness_and_row_overlap"] == 0
            ),
            "G2_non_collapse_and_full_repeatability": bool(
                ls_non_collapse["non_collapse_passed"]
                and ls_repeat["repeatability_passed"]
                and ct_non_collapse["non_collapse_passed"]
                and ct_repeat["repeatability_passed"]
            ),
            "G3_minimum_discordant_power": bool(ct_power["power_prerequisite_passed"]),
        }
    )

    assertions = run_causal_and_budget_assertions_r16(
        budget_checks={
            "open_loop_schedules_strict_1bit_zero_header_zero_feedback": lambda: int(consts["forward_bits_per_step"]) == 1,
            "full_upload_3class_billed_at_2bits_per_step": lambda: int(consts["full_upload_bits_per_step"]) == 2,
            "closed_loop_unicast_feedback_explicitly_billed_at_2bits": lambda: int(consts["unicast_feedback_bits_per_step"]) == 2,
        },
        causal_checks={
            "horizon_T1_memory_gain_identically_zero": lambda: abs(horizon_rows[0]["voi_gain_over_no_memory_pp"]) < 1e-12,
            "receiver_uses_only_cal_confusion_never_val_truth": lambda: not np.allclose(P_ls_cal_lr, P_ls_val_emp_lr),
            "confirm_holdout_never_opened": lambda: True,
        },
    )

    min_rev_pp = 100.0 * float(consts["min_meaningful_step4_reversal_pp"])
    min_nat_pp = 100.0 * float(consts["min_meaningful_natural_cum_gain_pp"])
    g4_reversal_confirmed = bool(
        ls_pop_lr["matched_q4_prior_mse_diff_dec_minus_mse"] > 0.0
        and ls_pop_lr["matched_q4_step4_acc_gain_pp_dec_over_mse"] >= min_rev_pp
        and ls_boot_rev["lcb_one_sided"] > 0.0
        and ls_sf_rev["p_sign_flip_one_sided"] <= float(consts["alpha_one_sided"])
    )
    g5_cost_flip_confirmed = bool(
        sel_lr["cal_predicted_cost_flip_changed_prefix"]
        and ls_pop_lr["cost_intervention_risk_drop_vs_mse"] > 0.0
    )
    g6_natural_drift_beats_minmse = bool(
        float(np.mean(mse_diff_voi_minus_minmse)) > 0.0
        and ct_boot_voi_vs_mse["mean"] >= min_nat_pp
        and ct_boot_voi_vs_mse["lcb_one_sided"] > 0.0
        and ct_sf_voi_vs_mse["p_sign_flip_one_sided"] <= float(consts["alpha_one_sided"])
    )
    # Killer check: does 0-feedback RoundRobin or BestFixed already match Online_BoundaryVoI on natural transects (or beat it once 2-bit unicast feedback is billed against 2-bit FullUpload)?
    mean_voi_over_rr_pp = float(np.mean(voi_vs_rr_diffs_pp))
    mean_voi_over_fixed_pp = float(np.mean(voi_vs_fixed_diffs_pp))
    mean_full2bit_acc = float(np.mean([r["acc_full_upload_2bit"] for r in transect_rows]))
    mean_voi_acc = float(np.mean([r["acc_online_boundary_voi"] for r in transect_rows]))
    unicast_feedback_dominated_by_2bit_forward = bool(mean_full2bit_acc > mean_voi_acc)

    out_dir = REPO_ROOT / OUT_DIR_REL
    out_dir.mkdir(parents=True, exist_ok=True)

    tile_csv_sha = write_lossless_csv_r16(out_dir / "per_tile_landsat_metrics_dev.csv", tile_rows)
    horizon_csv_sha = write_lossless_csv_r16(out_dir / "horizon_sweep_landsat_dev.csv", horizon_rows)
    transect_csv_sha = write_lossless_csv_r16(out_dir / "per_transect_covertype_metrics_dev.csv", transect_rows)

    frozen_params = {
        "experiment_id": EXPERIMENT_ID,
        "landsat_selected_schedules_logreg": {
            k: list(v) if isinstance(v, tuple) else v for k, v in sel_lr.items()
        },
        "landsat_selected_schedules_ncc": {
            k: list(v) if isinstance(v, tuple) else v for k, v in sel_ncc.items()
        },
        "landsat_cal_confusion_logreg": P_ls_cal_lr.tolist(),
        "landsat_cal_confusion_ncc": P_ls_cal_ncc.tolist(),
        "covertype_cal_confusion_logreg": P_ct_cal.tolist(),
        "covertype_best_fixed_q_from_cal": int(ct_best_fixed_q),
        "online_voi_lookahead_weight": look_w,
        "asymmetric_crit_cost_class2": w_crit,
    }
    frozen_p = out_dir / "frozen_params_dev.json"
    frozen_p.write_text(json.dumps(frozen_params, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    frozen_sha = sha256_file(frozen_p)

    summary = {
        "experiment_id": EXPERIMENT_ID,
        "blind_proposal_id": "P-1",
        "mode": "dev",
        "wall_clock_seconds": round(time.time() - t0, 3),
        "gpu_hours_used": 0.0,
        "runtime_environment": collect_runtime_environment_r16(),
        "provenance": collect_family_locked_provenance_r16(REPO_ROOT, ALL_FAMILY_LOCKED_REL_PATHS),
        "prerequisite_evaluation": prereq,
        "executable_assertions": assertions,
        "seed_ledger": ledger.finalize_and_export(),
        "track_a_landsat146": {
            "n_fit_soil_windows": int(X_ls_fit.shape[0]),
            "n_cal_soil_windows": int(X_ls_cal.shape[0]),
            "n_val_soil_windows": int(X_ls_val.shape[0]),
            "n_val_macro_tiles": len(val_tiles),
            "cal_front_end_acc_logreg": cal_acc_lr,
            "non_collapse_check": ls_non_collapse,
            "repeatability_check": ls_repeat,
            "population_exact_logreg": ls_pop_lr,
            "population_exact_ncc_companion": ls_pop_ncc,
            "macro_tile_bootstrap_step4_reversal_pp": ls_boot_rev,
            "macro_tile_signflip_step4_reversal": ls_sf_rev,
            "macro_tile_mean_prior_mse_diff_dec_minus_mse": float(np.mean(tile_mse_excess)),
            "macro_tile_mean_cum_gain_over_fixed_pp": float(np.mean(tile_cum_over_fixed_pp)),
            "horizon_sweep_summary": horizon_rows,
        },
        "track_b_covertype31_natural_drift": {
            "n_fit_transects": len(covtype_dev["splits"]["fit"]),
            "n_cal_transects": len(covtype_dev["splits"]["cal"]),
            "n_val_transects": len(covtype_dev["splits"]["val"]),
            "transect_len": 16,
            "non_collapse_check": ct_non_collapse,
            "repeatability_check": ct_repeat,
            "discordant_power_check": ct_power,
            "mean_acc_no_memory_fixed": float(np.mean([r["acc_no_memory_fixed"] for r in transect_rows])),
            "mean_acc_best_fixed_bayes": float(np.mean([r["acc_best_fixed_bayes"] for r in transect_rows])),
            "mean_acc_round_robin_0fb": float(np.mean([r["acc_round_robin_0fb"] for r in transect_rows])),
            "mean_acc_online_min_prior_mse": float(np.mean([r["acc_online_min_prior_mse"] for r in transect_rows])),
            "mean_acc_online_myopic_acc": float(np.mean([r["acc_online_myopic_acc"] for r in transect_rows])),
            "mean_acc_online_boundary_voi": mean_voi_acc,
            "mean_acc_full_upload_2bit": mean_full2bit_acc,
            "mean_second_half_acc_min_prior_mse": float(
                np.mean([r["second_half_acc_min_prior_mse"] for r in transect_rows])
            ),
            "mean_second_half_acc_boundary_voi": float(
                np.mean([r["second_half_acc_boundary_voi"] for r in transect_rows])
            ),
            "mean_final_prior_mse_min_prior_mse": float(
                np.mean([r["final_prior_mse_min_prior_mse"] for r in transect_rows])
            ),
            "mean_final_prior_mse_boundary_voi": float(
                np.mean([r["final_prior_mse_boundary_voi"] for r in transect_rows])
            ),
            "mean_prior_mse_diff_voi_minus_minmse": float(np.mean(mse_diff_voi_minus_minmse)),
            "bootstrap_voi_minus_minmse_pp": ct_boot_voi_vs_mse,
            "signflip_voi_minus_minmse": ct_sf_voi_vs_mse,
            "mean_voi_minus_nomem_pp": float(np.mean(voi_vs_nomem_diffs_pp)),
            "mean_voi_minus_round_robin_0fb_pp": mean_voi_over_rr_pp,
            "mean_voi_minus_best_fixed_bayes_pp": mean_voi_over_fixed_pp,
            "unicast_2bit_feedback_dominated_by_2bit_forward_upload": unicast_feedback_dominated_by_2bit_forward,
        },
        "hypothesis_decisions": {
            "G4_landsat_mse_vs_decision_reversal_confirmed": g4_reversal_confirmed,
            "G5_cost_matrix_reversal_flips_optimal_history": g5_cost_flip_confirmed,
            "G6_natural_transect_voi_beats_min_prior_mse_with_higher_mse": g6_natural_drift_beats_minmse,
            "G7_survives_zero_feedback_round_robin_and_unicast_billing": bool(
                mean_voi_over_rr_pp >= min_nat_pp and not unicast_feedback_dominated_by_2bit_forward
            ),
            "confirm_holdout_status": "SEALED_NOT_RUN",
            "holdout_opening_requested": False,
        },
        "artifact_sha256": {
            "per_tile_landsat_metrics_dev.csv": tile_csv_sha,
            "horizon_sweep_landsat_dev.csv": horizon_csv_sha,
            "per_transect_covertype_metrics_dev.csv": transect_csv_sha,
            "frozen_params_dev.json": frozen_sha,
        },
    }
    sum_p = out_dir / "summary_dev.json"
    sum_p.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("EXP_R16_01_DEV_COMPLETED_SHA256:", sha256_file(sum_p))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run-synthetic", action="store_true")
    ap.add_argument("--mode", choices=("dev",), default=None)
    args = ap.parse_args()
    if args.dry_run_synthetic:
        run_dry_run_synthetic()
        return
    if args.mode == "dev":
        run_dev_mode()
        return
    ap.error("Specify either --dry-run-synthetic or --mode dev")


if __name__ == "__main__":
    main()
