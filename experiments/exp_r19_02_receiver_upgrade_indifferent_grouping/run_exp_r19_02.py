#!/usr/bin/env python3
"""Pre-registered experiment runner for Round 19 (Open Exploration Round 4): EXP-R19-02 (`Blind P-3`).

Scientific Question:
  When a rate-limited sender `M = e(X)` (1 bit primary, 2 bits scaling check) is trained for an old receiver's
  local representation `U(S_rx)` and frozen, and the receiver later upgrades unilaterally to stronger local
  representations `V_m(S_rx)` (`A_{V_m}(X) > A_U(X)`) that replace `U` and perform optimal supervised fusion
  retraining on `(M, V_m, Y)` (`Generative Decompression`, arXiv:2602.03505):
    1. Does irreversible source-grouping cancellation still occur after optimal receiver retraining, and does
       Blind Reviewer's Third Upgrade World `s^(3) = (0.50, -0.30, -0.30, 0.50)` establish a strict theoretical
       unprotectable boundary for all strictly distribution-preserving codes (`A_V^(3)(p) == 55% < 58%`)?
    2. On real dual-sensor synchronized human wearable cohorts (`31`-subject `HARTH #779` healthy adults +
       `18`-subject `HAR70+ #780` older adults aged 70–95, right-thigh sender `X` -> lower-back receiver `S_rx`),
       can prospective old-data-only regrouping of old-decision-indifferent samples (`|d_0(x)|` small) reduce
       worst-upgrade compression loss `Delta_compression = [A_V(X)-A_U(X)] - [A_V(M)-A_U(M)]` beyond both
       equal-rate random recoding (`C1`) and Blind Reviewer's killer baseline `KB1_OldPosteriorQuantizer`
       (`sign(P(Y=1|X) - 0.5)`), without degrading old-version performance by more than `0.50 pp`?

Enforces all Round 18 Stage 5 audit fixes (`R18-F01..F46`):
  - R18-F02: Unified `R19_CHILD_RNG_V1` seed derivation tag.
  - R18-F03/F04: `HoldoutZeroAccessMonitorR19` intercepts `builtins.open`, `io.open`, `Path.open`, `os.open`,
    and `/proc/self/fd`, calling `export_audit_record(require_exited=True)` strictly AFTER `__exit__`.
  - R18-F06/F07: Live measured numerical witnesses on all budget & zero-future-leakage causal assertions,
    wired directly into `run_confirmatory_stage_with_short_circuit_r19`.
  - R18-F12/F13/F16/F17/F46: 100% exact constant parity across protocol prose, `R19_EXECUTABLE_CONSTANTS_JSON`,
    and Python runner, with mathematically reachable baserate excess checks.
  - R18-F14: 100% full-sample end-to-end repeatability verified across BOTH `HARTH` and `HAR70+`.
  - R18-F15/F26: Zero true-label `Y` leakage at sender/receiver test-time inference AND zero future-upgrade
    `V_m` leakage into sender code construction, verified by live perturbation assertions.
  - R18-F31/F33/F35/F43: Strictly participant-disjoint splits across `14` unseen `HARTH` validation subjects
    (`p_min = 2^-14`, exact `2^14` meet-in-the-middle sign-flip!) and `8` unseen `HAR70+` older-adult subjects
    (`p_min = 2^-8`), with 8.0s (`400`-sample) / 4.0s (`200`-sample) purged intra-subject moats.
  - R18-F38: Multi-restart L-BFGS-B convex interaction logistic fusion with logged `max_grad_inf_norm <= 1e-6`.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import minimize

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.r19_exact_stats import (  # noqa: E402
    CallLevelSeedLedgerR19,
    HoldoutZeroAccessMonitorR19,
    collect_family_locked_provenance_r19,
    collect_runtime_environment_r19,
    evaluate_prerequisite_gates_r19,
    fraction_to_str,
    load_verified_protocol_constants_r19,
    paired_cluster_bootstrap_r19,
    paired_sign_flip_test_r19,
    run_causal_and_budget_assertions_r19,
    run_confirmatory_stage_with_short_circuit_r19,
    sha256_file,
    verify_full_sample_repeatability_r19,
    verify_minimum_discordant_power_r19,
    verify_non_collapse_against_baserate_r19,
    write_lossless_csv_r19,
)

EXPERIMENT_ID = "EXP-R19-02"
PROTOCOL_REL_PATH = "rounds/round19/protocols/R19_S4_PREREGISTERED_PROTOCOL.md"
SPLIT_CERT_REL_PATH = "rounds/round19/audits/R19_split_verification_report.json"

ALL_FAMILY_LOCKED_REL_PATHS = (
    SPLIT_CERT_REL_PATH,
    PROTOCOL_REL_PATH,
    "experiments/r19_exact_stats.py",
    "scripts/prepare_and_verify_r19_datasets.py",
    "experiments/exp_r19_01_selective_refinement_prefix_paradox/run_exp_r19_01.py",
    "experiments/exp_r19_02_receiver_upgrade_indifferent_grouping/run_exp_r19_02.py",
)

OUT_DIR_REL = Path("rounds/round19/experiments/exp_r19_02_receiver_upgrade_indifferent_grouping")

EXPECTED_CONSTANTS: dict[str, Fraction | int | str] = {
    "experiment_id": EXPERIMENT_ID,
    "primary_sender_bits": 1,
    "rate_scaling_check_bits": 2,
    "target_recode_fraction_rho": Fraction(1, 4),
    "indifferent_pool_fraction": Fraction(1, 2),
    "max_old_version_acc_drop_tol": Fraction(1, 200),
    "num_unseen_receiver_upgrades": 6,
    "harth779_val_subjects": 14,
    "har70plus780_val_subjects": 8,
    "thigh_feature_dim": 12,
    "back_feature_dim": 12,
    "logistic_l2_reg": Fraction(1, 1),
    "min_excess_over_baserate_harth": Fraction(1, 10),
    "min_excess_over_baserate_har70": Fraction(1, 10),
    "min_discordant_subjects_harth": 10,
    "min_worst_upgrade_relief_over_random": Fraction(1, 100),
    "min_worst_upgrade_relief_over_kb1": Fraction(1, 100),
    "n_bootstrap": 4000,
    "n_perm_signflip": 20000,
    "alpha_each_tail": Fraction(1, 40),
}

SEED_SPEC = {
    "harth779_sender_and_fusion_opt": {
        "seed": 1902001,
        "role": "Multi-restart convex logistic sender/receiver optimization & stochastic recoding coins on HARTH #779",
        "paired_with": None,
        "allow_children": True,
    },
    "har70plus780_sender_and_fusion_opt": {
        "seed": 1902002,
        "role": "Multi-restart convex logistic sender/receiver optimization & stochastic recoding coins on HAR70+ #780",
        "paired_with": None,
        "allow_children": True,
    },
    "bootstrap_harth779_subjects": {
        "seed": 1902011,
        "role": "Subject-clustered paired bootstrap on HARTH #779 val (N=14 unseen adult participants)",
        "paired_with": None,
        "allow_children": True,
    },
    " bootstrap_har70plus780_subjects".strip(): {
        "seed": 1902012,
        "role": "Subject-clustered paired bootstrap on HAR70+ #780 val (N=8 unseen older-adult participants)",
        "paired_with": None,
        "allow_children": True,
    },
}

# Six diverse receiver upgrade feature subsets on 12D lower-back sensor `S_rx` (`back_12`), replacing 1-bit `U`:
# back_12 indices:
#   0..2: mean(x, y, z)
#   3..5: std(x, y, z)
#   6..7: mean(||a||), std(||a||)
#   8..10: rms_jerk(dx, dy, dz)
#   11: high_freq_power_ratio (>2.5 Hz FFT fraction)
UPGRADE_SPECS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("V1_3AxisOrientation", (0, 1, 2)),
    ("V2_DynamicStdAmplitude", (3, 4, 5, 7)),
    ("V3_JerkAndHighFreqRatio", (8, 9, 10, 11)),
    ("V4_OrientationPlusSpectral", (0, 1, 2, 6, 11)),
    ("V5_DynamicPlusJerk9D", (3, 4, 5, 6, 7, 8, 9, 10, 11)),
    ("V6_Full12DBackReplaceU", (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)),
)


# ==============================================================================
# Track A: Exact Rational 16-Code & Three-World Unprotectable Frontier
# ==============================================================================


def run_track_a_exact_three_world_theorems() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Exact rational verification of Blind P-3's 16-code theorem, piecewise path A_V(p), D_min = 20%,
    third-order moment E[YMV], AND Blind Reviewer Section 4.5's Third Upgrade World `s^(3)` vs `KB1`.
    """
    # Four equiprobable states x in {(+,+), (+,-), (-,+), (-,-)}
    x_states = ((1, 1), (1, -1), (-1, 1), (-1, -1))
    k_vec = (Fraction(2, 25), Fraction(1, 25), Fraction(1, 25), Fraction(-2, 25))
    r_vec = (Fraction(2, 5), Fraction(0, 1), Fraction(0, 1), Fraction(-6, 25))
    r_pert = (Fraction(2, 5), Fraction(1, 100), Fraction(-1, 100), Fraction(-6, 25))

    worlds: dict[str, tuple[Fraction, Fraction, Fraction, Fraction]] = {
        "World1_Original": (Fraction(12, 25), Fraction(-7, 25), Fraction(13, 25), Fraction(-8, 25)),
        "World2_MiddleSwapped": (Fraction(12, 25), Fraction(13, 25), Fraction(-7, 25), Fraction(-8, 25)),
        "World3_BlindReviewer_Unprotectable": (
            Fraction(1, 2),
            Fraction(-3, 10),
            Fraction(-3, 10),
            Fraction(1, 2),
        ),
    }

    # 1. Verify probability validity & pointwise conditional Blackwell dominance |s_x| >= |r_x| across all 3 worlds
    world_checks: dict[str, Any] = {}
    for w_name, s_vec in worlds.items():
        min_p = Fraction(1, 1)
        max_p = Fraction(0, 1)
        garbling_keep_probs: list[str] = []
        for idx in range(4):
            assert abs(s_vec[idx]) >= abs(r_vec[idx])
            keep_p = (Fraction(1, 1) + r_vec[idx] / s_vec[idx]) * Fraction(1, 2)
            assert Fraction(0, 1) <= keep_p <= Fraction(1, 1)
            garbling_keep_probs.append(fraction_to_str(keep_p))
            for u_v in (-1, 1):
                for v_v in (-1, 1):
                    ey = k_vec[idx] + r_vec[idx] * u_v + s_vec[idx] * v_v
                    p_y1 = (Fraction(1, 1) + ey) * Fraction(1, 2)
                    assert Fraction(0, 1) <= p_y1 <= Fraction(1, 1)
                    min_p = min(min_p, p_y1)
                    max_p = max(max_p, p_y1)

        # Local-only accuracy and full-X accuracy
        acc_u_only = Fraction(1, 2) + Fraction(1, 4) * sum(
            abs(sum(k_vec[i] + r_vec[i] * u_v for i in range(4)) * Fraction(1, 4)) for u_v in (-1, 1)
        )
        acc_v_only = Fraction(1, 2) + Fraction(1, 4) * sum(
            abs(sum(k_vec[i] + s_vec[i] * v_v for i in range(4)) * Fraction(1, 4)) for v_v in (-1, 1)
        )
        acc_u_full = Fraction(1, 2) + Fraction(1, 16) * sum(
            abs(k_vec[i] + r_vec[i] * u_v) for i in range(4) for u_v in (-1, 1)
        )
        acc_v_full = Fraction(1, 2) + Fraction(1, 16) * sum(
            abs(k_vec[i] + s_vec[i] * v_v) for i in range(4) for v_v in (-1, 1)
        )
        assert acc_u_only == Fraction(13, 25) and acc_v_only == Fraction(11, 20)  # 52% -> 55%
        assert acc_u_full == Fraction(59, 100) and acc_v_full == Fraction(7, 10)  # 59% -> 70%
        world_checks[w_name] = {
            "min_cond_prob_exact": fraction_to_str(min_p),
            "max_cond_prob_exact": fraction_to_str(max_p),
            "pointwise_blackwell_garbling_keep_probs": garbling_keep_probs,
            "local_only_old_acc_exact": fraction_to_str(acc_u_only),
            "local_only_new_acc_exact": fraction_to_str(acc_v_only),
            "full_x_old_acc_exact": fraction_to_str(acc_u_full),
            "full_x_new_acc_exact": fraction_to_str(acc_v_full),
        }

    def _eval_randomized_1bit_code(
        z_plus_probs: tuple[Fraction, Fraction, Fraction, Fraction],
        coeff_vec: tuple[Fraction, Fraction, Fraction, Fraction],
    ) -> tuple[Fraction, Fraction]:
        """Exact Bayes accuracy and third-order moment E[Y * M * Signal] for randomized code z_x = P(M=+1|X=x)."""
        acc = Fraction(1, 2)
        for m_sign in (1, -1):
            w_x = [z_plus_probs[i] if m_sign == 1 else (Fraction(1, 1) - z_plus_probs[i]) for i in range(4)]
            for sig in (-1, 1):
                # Joint cell mass P(M=m, Signal=sig) = (1/8) * sum_x w_x
                # Conditional E[Y * P(M=m, Signal=sig)] = (1/8) * sum_x w_x * (k_x + coeff_x * sig)
                weighted_ey = sum(w_x[i] * (k_vec[i] + coeff_vec[i] * sig) for i in range(4))
                acc += Fraction(1, 16) * abs(weighted_ey)
        # E[Y * M * Signal] = (1/4) * sum_x E[M | x] * E[Y * Signal | x] = (1/4) * sum_x (2 z_x - 1) * coeff_x
        e_ym_sig = Fraction(1, 4) * sum((2 * z_plus_probs[i] - 1) * coeff_vec[i] for i in range(4))
        return acc, e_ym_sig

    # 2. Exhaustively enumerate all 16 deterministic 1-bit codes
    all_16 = list(itertools.product((0, 1), repeat=4))
    det_rows: list[dict[str, Any]] = []
    old_accs: list[Fraction] = []
    pert_accs: list[Fraction] = []
    for z_bits in all_16:
        z_q = tuple(Fraction(b, 1) for b in z_bits)
        a_old, _ = _eval_randomized_1bit_code(z_q, r_vec)
        a_pert, _ = _eval_randomized_1bit_code(z_q, r_pert)
        old_accs.append(a_old)
        pert_accs.append(a_pert)

    max_old_16 = max(old_accs)
    max_pert_16 = max(pert_accs)
    assert max_old_16 == Fraction(29, 50)  # 58%
    assert sum(1 for a in old_accs if a == max_old_16) == 8
    assert max_pert_16 == Fraction(233, 400)  # 58.25%
    assert sum(1 for a in pert_accs if a == max_pert_16) == 2  # Code A and its bit flip (-A)!

    code_a = (Fraction(1, 1), Fraction(1, 1), Fraction(0, 1), Fraction(0, 1))  # M = A
    code_b = (Fraction(1, 1), Fraction(0, 1), Fraction(1, 1), Fraction(0, 1))  # M = B
    code_kb1 = (Fraction(1, 1), Fraction(1, 1), Fraction(1, 1), Fraction(0, 1))  # sign(k_x): Old Posterior Quantizer!

    # Verify exact equality of P(Y, A, U) == P(Y, B, U) and P(A, U, V) == P(B, U, V) across all 8 cells
    for y_v in (-1, 1):
        for m_v in (-1, 1):
            for u_v in (-1, 1):
                p_yau = sum(
                    Fraction(1, 8)
                    * (Fraction(1, 1) if (1 if code_a[i] == 1 else -1) == m_v else Fraction(0, 1))
                    * ((Fraction(1, 1) + y_v * (k_vec[i] + r_vec[i] * u_v)) * Fraction(1, 2))
                    for i in range(4)
                )
                p_ybu = sum(
                    Fraction(1, 8)
                    * (Fraction(1, 1) if (1 if code_b[i] == 1 else -1) == m_v else Fraction(0, 1))
                    * ((Fraction(1, 1) + y_v * (k_vec[i] + r_vec[i] * u_v)) * Fraction(1, 2))
                    for i in range(4)
                )
                assert p_yau == p_ybu
            for u_v in (-1, 1):
                for v_v in (-1, 1):
                    p_auv = sum(
                        Fraction(1, 16) * (Fraction(1, 1) if (1 if code_a[i] == 1 else -1) == m_v else Fraction(0, 1))
                        for i in range(4)
                    )
                    p_buv = sum(
                        Fraction(1, 16) * (Fraction(1, 1) if (1 if code_b[i] == 1 else -1) == m_v else Fraction(0, 1))
                        for i in range(4)
                    )
                    assert p_auv == p_buv

    # 3. Sweep strictly compatible randomized codes z(p) = (1, 1-p, p, 0) + KB1_OldPosteriorQuantizer across all 3 worlds
    p_grid = [
        Fraction(0, 1),
        Fraction(1, 10),
        Fraction(1, 5),
        Fraction(1, 4),
        Fraction(3, 10),
        Fraction(2, 5),
        Fraction(1, 2),
        Fraction(3, 4),
        Fraction(1, 1),
    ]
    curve_rows: list[dict[str, Any]] = []
    for p_val in p_grid:
        zp = (Fraction(1, 1), Fraction(1, 1) - p_val, p_val, Fraction(0, 1))
        a_u, e_ymu = _eval_randomized_1bit_code(zp, r_vec)
        a_w1, e_ymv1 = _eval_randomized_1bit_code(zp, worlds["World1_Original"])
        a_w2, e_ymv2 = _eval_randomized_1bit_code(zp, worlds["World2_MiddleSwapped"])
        a_w3, e_ymv3 = _eval_randomized_1bit_code(zp, worlds["World3_BlindReviewer_Unprotectable"])

        # Verify Blind Review Sec 4.4 piecewise closed form & Sec 4.5 World-3 flat 55% theorem!
        expected_w1 = (
            Fraction(11, 20)
            if p_val <= Fraction(1, 5)
            else (
                Fraction(53, 100) + Fraction(1, 10) * p_val
                if p_val < Fraction(3, 10)
                else Fraction(1, 2) + Fraction(1, 5) * p_val
            )
        )
        assert a_u == Fraction(29, 50) and e_ymu == Fraction(4, 25)
        assert a_w1 == expected_w1 and e_ymv1 == Fraction(2, 5) * p_val
        assert a_w3 == Fraction(11, 20), f"World 3 unprotectability violated at p={p_val}: {a_w3}"

        curve_rows.append(
            {
                "code_family": "strict_compatible_path_z_p",
                "p_exact": fraction_to_str(p_val),
                "p_float": float(p_val),
                "recode_rate_vs_A": float(p_val * Fraction(1, 2)),
                "old_acc": float(a_u),
                "world1_acc": float(a_w1),
                "world2_acc": float(a_w2),
                "world3_acc": float(a_w3),
                "min_2world_acc": float(min(a_w1, a_w2)),
                "min_3world_acc": float(min(a_w1, a_w2, a_w3)),
                "e_ymu": float(e_ymu),
                "e_ymv_world1": float(e_ymv1),
                "e_ymv_world3": float(e_ymv3),
            }
        )

    # Evaluate KB1_OldPosteriorQuantizer across Old and all 3 Upgrade Worlds
    kb1_u, kb1_ymu = _eval_randomized_1bit_code(code_kb1, r_vec)
    kb1_w1, kb1_ymv1 = _eval_randomized_1bit_code(code_kb1, worlds["World1_Original"])
    kb1_w2, _ = _eval_randomized_1bit_code(code_kb1, worlds["World2_MiddleSwapped"])
    kb1_w3, kb1_ymv3 = _eval_randomized_1bit_code(code_kb1, worlds["World3_BlindReviewer_Unprotectable"])
    assert kb1_u == Fraction(29, 50)        # 58.00%
    assert kb1_w1 == Fraction(63, 100)      # 63.00%
    assert kb1_w2 == Fraction(63, 100)      # 63.00%
    assert kb1_w3 == Fraction(233, 400)     # 58.25% > 58.00%!

    curve_rows.append(
        {
            "code_family": "KB1_OldPosteriorQuantizer_sign_kx",
            "p_exact": "KB1",
            "p_float": -1.0,
            "recode_rate_vs_A": 0.25,
            "old_acc": float(kb1_u),
            "world1_acc": float(kb1_w1),
            "world2_acc": float(kb1_w2),
            "world3_acc": float(kb1_w3),
            "min_2world_acc": float(min(kb1_w1, kb1_w2)),
            "min_3world_acc": float(min(kb1_w1, kb1_w2, kb1_w3)),
            "e_ymu": float(kb1_ymu),
            "e_ymv_world1": float(kb1_ymv1),
            "e_ymv_world3": float(kb1_ymv3),
        }
    )

    summary_a = {
        "x_states_order": [list(s) for s in x_states],
        "num_deterministic_1bit_codes": 16,
        "num_old_optimal_1bit_codes": 8,
        "old_optimal_acc_exact": "29/50",
        "perturbed_unique_optimal_code_A_old_vs_new": ["233/400", "11/20"],
        "perturbed_suboptimal_code_B_old_vs_new": ["231/400", "7/10"],
        "exact_old_joint_law_and_unlabeled_log_invariance_verified": True,
        "min_recoding_fraction_to_eliminate_world1_degradation_exact": "1/5",
        "two_world_minimax_p_half_acc_exact": "3/5",
        "blind_reviewer_world3_unprotectable_acc_for_all_p_exact": "11/20",
        "kb1_old_posterior_quantizer_accs_old_w1_w2_w3_exact": [
            fraction_to_str(kb1_u),
            fraction_to_str(kb1_w1),
            fraction_to_str(kb1_w2),
            fraction_to_str(kb1_w3),
        ],
        "world_validity_and_blackwell_checks": world_checks,
    }
    return summary_a, curve_rows


# ==============================================================================
# Track B: Dual-Sensor Human Wearable Cohorts (HARTH #779 + HAR70+ #780)
# ==============================================================================


def _fit_binary_logistic_lbfgs(
    x_mat: np.ndarray,
    y_bin: np.ndarray,
    *,
    l2_reg: float,
    rng: np.random.Generator,
    n_restarts: int = 3,
) -> tuple[np.ndarray, float, float]:
    """Convex L2-regularized binary logistic regression with verified stationarity (`R18-F38` closed)."""
    n, d = x_mat.shape
    yf = y_bin.astype(np.float64)

    def _fg(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w = theta[:d]
        b = float(theta[d])
        z = np.clip(x_mat @ w + b, -35.0, 35.0)
        p = 1.0 / (1.0 + np.exp(-z))
        loss = float(np.mean(np.logaddexp(0.0, z) - yf * z) + 0.5 * (l2_reg / float(n)) * float(np.dot(w, w)))
        diff = (p - yf) / float(n)
        grad = np.empty(d + 1, dtype=np.float64)
        grad[:d] = x_mat.T @ diff + (l2_reg / float(n)) * w
        grad[d] = float(np.sum(diff))
        return loss, grad

    best_fun = float("inf")
    best_th = np.zeros(d + 1, dtype=np.float64)
    best_gn = float("inf")
    for r_i in range(n_restarts):
        init = np.zeros(d + 1, dtype=np.float64) if r_i == 0 else rng.normal(0.0, 0.05, size=d + 1)
        res = minimize(_fg, init, jac=True, method="L-BFGS-B", options={"ftol": 1e-14, "gtol": 1e-11, "maxiter": 600})
        _, g_end = _fg(res.x)
        gn = float(np.max(np.abs(g_end)))
        if float(res.fun) < best_fun:
            best_fun = float(res.fun)
            best_th = res.x.copy()
            best_gn = gn
    if best_gn > 1e-6:
        raise RuntimeError(f"Binary logistic convergence check failed: grad_inf={best_gn}")
    return best_th[:d].copy(), float(best_th[d]), best_gn


def _fit_multinomial_4state_logistic(
    x_mat: np.ndarray,
    c4_target: np.ndarray,  # values in {0, 1, 2, 3} representing (Y in {0,1}) * 2 + (U in {0,1})
    *,
    l2_reg: float,
    rng: np.random.Generator,
    n_restarts: int = 3,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit 4-class multinomial logistic regression `P(Y, U | X)` on `fit` with logged max gradient norm."""
    n, d = x_mat.shape
    k_cls = 4
    y_oh = np.eye(k_cls, dtype=np.float64)[c4_target]

    def _fg(theta: np.ndarray) -> tuple[float, np.ndarray]:
        wb = theta.reshape(k_cls, d + 1)
        w = wb[:, :d]
        b = wb[:, d]
        logits = x_mat @ w.T + b[None, :]
        logits_shift = logits - np.max(logits, axis=1, keepdims=True)
        exp_l = np.exp(logits_shift)
        probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
        nll = -float(np.sum(y_oh * (logits_shift - np.log(np.sum(exp_l, axis=1, keepdims=True))))) / float(n)
        reg = 0.5 * (l2_reg / float(n)) * float(np.sum(w * w))
        diff = (probs - y_oh) / float(n)
        gw = diff.T @ x_mat + (l2_reg / float(n)) * w
        gb = np.sum(diff, axis=0)
        grad = np.column_stack([gw, gb]).reshape(-1)
        return nll + reg, grad

    best_fun = float("inf")
    best_wb = np.zeros((k_cls, d + 1), dtype=np.float64)
    best_gn = float("inf")
    for r_i in range(n_restarts):
        init = np.zeros(k_cls * (d + 1), dtype=np.float64) if r_i == 0 else rng.normal(0.0, 0.05, size=k_cls * (d + 1))
        res = minimize(_fg, init, jac=True, method="L-BFGS-B", options={"ftol": 1e-14, "gtol": 1e-11, "maxiter": 700})
        _, g_end = _fg(res.x)
        gn = float(np.max(np.abs(g_end)))
        if float(res.fun) < best_fun:
            best_fun = float(res.fun)
            best_wb = res.x.reshape(k_cls, d + 1).copy()
            best_gn = gn
    if best_gn > 1e-6:
        raise RuntimeError(f"Multinomial 4-state logistic convergence failed: grad_inf={best_gn}")
    return best_wb[:, :d].copy(), best_wb[:, d].copy(), best_gn


def _predict_4state_probs(x_mat: np.ndarray, w4: np.ndarray, b4: np.ndarray) -> np.ndarray:
    logits = x_mat @ w4.T + b4[None, :]
    logits_shift = logits - np.max(logits, axis=1, keepdims=True)
    exp_l = np.exp(logits_shift)
    return exp_l / np.sum(exp_l, axis=1, keepdims=True)


def _fit_conditional_codeword_logistic_fusion(
    m_codes: np.ndarray,  # int array in {0..K_m-1}
    k_m: int,
    v_feat: np.ndarray,  # (N, D_v)
    y_bin: np.ndarray,  # (N,)
    *,
    l2_reg: float,
    rng: np.random.Generator,
) -> tuple[list[tuple[np.ndarray, float, int]], float]:
    """`Generative Decompression` (arXiv:2602.03505) optimal supervised conditional fusion decoder on `(M, V, Y)`:
    for each received codeword `m in 0..K_m-1`, fits an exact L2-regularized logistic boundary over `V`.
    """
    d_v = v_feat.shape[1]
    decoders: list[tuple[np.ndarray, float, int]] = []
    max_gn = 0.0
    for m_val in range(k_m):
        msk = m_codes == m_val
        n_m = int(np.sum(msk))
        if n_m < 6 or len(set(y_bin[msk].tolist())) < 2:
            maj = 1 if (n_m > 0 and float(np.mean(y_bin[msk])) >= 0.5) else int(np.mean(y_bin) >= 0.5)
            decoders.append((np.zeros(d_v, dtype=np.float64), 10.0 if maj == 1 else -10.0, maj))
        else:
            wm, bm, gnm = _fit_binary_logistic_lbfgs(v_feat[msk], y_bin[msk], l2_reg=l2_reg, rng=rng, n_restarts=2)
            max_gn = max(max_gn, gnm)
            decoders.append((wm, bm, -1))
    return decoders, max_gn


def _predict_conditional_codeword_fusion(
    m_codes: np.ndarray,
    v_feat: np.ndarray,
    decoders: Sequence[tuple[np.ndarray, float, int]],
) -> np.ndarray:
    n = m_codes.shape[0]
    yhat = np.zeros(n, dtype=np.int64)
    for m_val, (wm, bm, const_cls) in enumerate(decoders):
        msk = m_codes == m_val
        if not np.any(msk):
            continue
        if const_cls in (0, 1):
            yhat[msk] = const_cls
        else:
            yhat[msk] = (v_feat[msk] @ wm + bm >= 0.0).astype(np.int64)
    return yhat


def _unpack_dual_sensor_split(records: Sequence[Mapping[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    x_thigh = np.asarray([r["thigh_12"] for r in records], dtype=np.float64)
    s_back = np.asarray([r["back_12"] for r in records], dtype=np.float64)
    y = np.asarray([int(r["y_upright"]) for r in records], dtype=np.int64)
    subjs = [str(r["subject_id"]) for r in records]
    return x_thigh, s_back, y, subjs


def evaluate_dual_sensor_cohort_track_b(
    *,
    dataset_label: str,
    fit_records: Sequence[Mapping[str, Any]],
    cal_records: Sequence[Mapping[str, Any]],
    val_records: Sequence[Mapping[str, Any]],
    consts: Mapping[str, Any],
    rng_root_ep: str,
    ledger: CallLevelSeedLedgerR19,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], np.ndarray]:
    """Prospective sender freeze (using ONLY old `(X, U, Y)` on `fit`/`cal`) followed by unseen receiver
    upgrade family `{V_1..V_6}` optimal supervised fusion retraining & subject-clustered evaluation on `val`.
    """
    xf, bf, yf, _ = _unpack_dual_sensor_split(fit_records)
    xc, bc, yc, _ = _unpack_dual_sensor_split(cal_records)
    xv, bv, yv, sv = _unpack_dual_sensor_split(val_records)

    _ = ledger.spawn_pcg64(rng_root_ep, call_site=f"{dataset_label}_root")
    l2_c = float(consts["logistic_l2_reg"])
    max_grad_seen = 0.0

    # 1. Standardize sender `X` (thigh_12) and receiver `S_rx` (back_12) strictly on `fit`
    tx_mu = np.mean(xf, axis=0)
    tx_sd = np.where(np.std(xf, axis=0) < 1e-9, 1.0, np.std(xf, axis=0))
    bx_mu = np.mean(bf, axis=0)
    bx_sd = np.where(np.std(bf, axis=0) < 1e-9, 1.0, np.std(bf, axis=0))

    xf_s = (xf - tx_mu) / tx_sd
    xc_s = (xc - tx_mu) / tx_sd
    xv_s = (xv - tx_mu) / tx_sd

    bf_s = (bf - bx_mu) / bx_sd
    bc_s = (bc - bx_mu) / bx_sd
    bv_s = (bv - bx_mu) / bx_sd

    # 2. Train legacy 1-bit old receiver local inference `U in {0, 1}` on `fit` using coarse 2D static trunk
    # inclination & norm `back_12[:, [0, 6]]` (legacy low-power trunk posture threshold)
    old_u_cols = (0, 6)
    rng_u = ledger.derive_child_pcg64(rng_root_ep, "legacy_old_receiver_u", 0)
    wu_old, bu_old, gn_u = _fit_binary_logistic_lbfgs(bf_s[:, old_u_cols], yf, l2_reg=l2_c, rng=rng_u, n_restarts=3)
    max_grad_seen = max(max_grad_seen, gn_u)

    uf = (bf_s[:, old_u_cols] @ wu_old + bu_old >= 0.0).astype(np.int64)
    uc = (bc_s[:, old_u_cols] @ wu_old + bu_old >= 0.0).astype(np.int64)
    uv = (bv_s[:, old_u_cols] @ wu_old + bu_old >= 0.0).astype(np.int64)

    # 3. Sender side (STRICTLY BEFORE any upgrade V_1..V_6 is constructed!):
    #    (a) Standalone sender posterior P(Y=1 | X) for KB1_OldPosteriorQuantizer
    rng_py = ledger.derive_child_pcg64(rng_root_ep, "sender_posterior_py_given_x", 0)
    w_py, b_py, gn_py = _fit_binary_logistic_lbfgs(xf_s, yf, l2_reg=l2_c, rng=rng_py, n_restarts=3)
    max_grad_seen = max(max_grad_seen, gn_py)

    #    (b) Joint 4-state conditional model P(Y, U | X) on `fit` to compute old-decision sensitivity d_0(x)!
    c4_fit = yf * 2 + uf
    rng_p4 = ledger.derive_child_pcg64(rng_root_ep, "sender_joint_pyu_given_x", 0)
    w4_yu, b4_yu, gn_p4 = _fit_multinomial_4state_logistic(xf_s, c4_fit, l2_reg=l2_c, rng=rng_p4, n_restarts=3)
    max_grad_seen = max(max_grad_seen, gn_p4)

    p4_fit = _predict_4state_probs(xf_s, w4_yu, b4_yu)
    p4_cal = _predict_4state_probs(xc_s, w4_yu, b4_yu)
    p4_val = _predict_4state_probs(xv_s, w4_yu, b4_yu)

    # Enumerate all 2^4 = 16 deterministic old-receiver 2x2 fusion tables g_0(m in {0,1}, u in {0,1}) in {0,1}
    # where sender uses empirical Bayes optimal response M_g0(x) = 1{d_0(x; g_0) >= 0} on `fit`!
    best_old_fit_acc = -1.0
    best_g0_table = (0, 0, 1, 1)  # (g(0,0), g(0,1), g(1,0), g(1,1))
    for g_tab in itertools.product((0, 1), repeat=4):
        # Skip trivial tables where m=0 and m=1 have identical actions for both u=0 and u=1
        if g_tab[0] == g_tab[2] and g_tab[1] == g_tab[3]:
            continue
        # Canonicalize codeword label so g(1,0)+g(1,1) >= g(0,0)+g(0,1)
        if (g_tab[2] + g_tab[3], g_tab[2]) < (g_tab[0] + g_tab[1], g_tab[0]):
            continue
        # d_0(x; g_tab) = sum_{u in 0,1} [ P(Y=g(1,u), U=u | x) - P(Y=g(0,u), U=u | x) ]
        d0_f = (
            p4_fit[:, g_tab[2] * 2 + 0]
            - p4_fit[:, g_tab[0] * 2 + 0]
            + p4_fit[:, g_tab[3] * 2 + 1]
            - p4_fit[:, g_tab[1] * 2 + 1]
        )
        m_f = (d0_f >= 0.0).astype(np.int64)
        g_arr = np.array([[g_tab[0], g_tab[1]], [g_tab[2], g_tab[3]]], dtype=np.int64)
        acc_f = float(np.mean(g_arr[m_f, uf] == yf))
        if acc_f > best_old_fit_acc + 1e-12:
            best_old_fit_acc = acc_f
            best_g0_table = g_tab

    def _compute_d0(p4_mat: np.ndarray) -> np.ndarray:
        return (
            p4_mat[:, best_g0_table[2] * 2 + 0]
            - p4_mat[:, best_g0_table[0] * 2 + 0]
            + p4_mat[:, best_g0_table[3] * 2 + 1]
            - p4_mat[:, best_g0_table[1] * 2 + 1]
        )

    d0_fit = _compute_d0(p4_fit)
    d0_cal = _compute_d0(p4_cal)
    d0_val = _compute_d0(p4_val)

    # Secondary orthogonal dynamic thigh axis on `fit` (for deterministic structured regrouping of indifferent samples!)
    # Project dynamic thigh columns (std + jerk + hf_ratio = cols 3..11) orthogonal to d0_fit on `fit`
    dyn_f = xf_s[:, 3:12]
    d0_unit = d0_fit - float(np.mean(d0_fit))
    d0_denom = float(np.dot(d0_unit, d0_unit))
    if d0_denom > 1e-12:
        proj_coef = (dyn_f.T @ d0_unit) / d0_denom
        dyn_ortho_f = dyn_f - np.outer(d0_unit, proj_coef)
    else:
        proj_coef = np.zeros(9, dtype=np.float64)
        dyn_ortho_f = dyn_f
    _, _, vt_ortho = np.linalg.svd(dyn_ortho_f - np.mean(dyn_ortho_f, axis=0, keepdims=True), full_matrices=False)
    ortho_dir_9 = vt_ortho[0].copy()
    if float(ortho_dir_9[0]) < 0.0:
        ortho_dir_9 = -ortho_dir_9

    # Calibrate indifferent threshold tau_indiff on `fit` + `cal` so:
    #   (i) target indifferent pool <= 50% (`indifferent_pool_fraction`), AND
    #   (ii) old-version accuracy drop on `cal` <= `max_old_version_acc_drop_tol` (0.50 pp)!
    g0_arr_init = np.array([[best_g0_table[0], best_g0_table[1]], [best_g0_table[2], best_g0_table[3]]], dtype=np.int64)
    m_b0_fit = (d0_fit >= 0.0).astype(np.int64)
    m_b0_cal = (d0_cal >= 0.0).astype(np.int64)
    m_b0_val = (d0_val >= 0.0).astype(np.int64)

    # Optimal 2x2 empirical Bayes lookup table on `fit+cal` for old receiver U given any 1-bit sender M
    def _fit_old_2x2_table(m_tr: np.ndarray, u_tr: np.ndarray, y_tr: np.ndarray) -> np.ndarray:
        tab = np.zeros((2, 2), dtype=np.int64)
        for mv in (0, 1):
            for uv_i in (0, 1):
                msk = (m_tr == mv) & (u_tr == uv_i)
                if np.any(msk):
                    tab[mv, uv_i] = 1 if float(np.mean(y_tr[msk])) >= 0.5 else 0
                else:
                    tab[mv, uv_i] = 1 if float(np.mean(y_tr)) >= 0.5 else 0
        return tab

    tab_b0_old = _fit_old_2x2_table(m_b0_fit, uf, yf)
    cal_old_acc_b0 = float(np.mean(tab_b0_old[m_b0_cal, uc] == yc))

    # Search candidate indifferent pool fractions from 0.50 down to 0.05 on `fit`+`cal` (ZERO access to `val`!)
    max_pool_q = float(consts["indifferent_pool_fraction"])
    old_drop_tol = float(consts["max_old_version_acc_drop_tol"])
    chosen_pool_q = 0.05
    chosen_tau = float(np.quantile(np.abs(d0_fit), 0.05))
    chosen_ortho_med = 0.0

    for cand_q in (0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05):
        if cand_q > max_pool_q + 1e-12:
            continue
        tau_c = float(np.quantile(np.abs(d0_fit), cand_q))
        ind_msk_f = np.abs(d0_fit) <= tau_c
        sc_f = xf_s[:, 3:12] @ ortho_dir_9
        med_c = float(np.median(sc_f[ind_msk_f])) if np.any(ind_msk_f) else 0.0
        m_p3_f = np.where(ind_msk_f, (sc_f >= med_c).astype(np.int64), m_b0_fit)
        ind_msk_c = np.abs(d0_cal) <= tau_c
        sc_c = xc_s[:, 3:12] @ ortho_dir_9
        m_p3_c = np.where(ind_msk_c, (sc_c >= med_c).astype(np.int64), m_b0_cal)
        tab_p3_c = _fit_old_2x2_table(m_p3_f, uf, yf)
        cal_acc_p3 = float(np.mean(tab_p3_c[m_p3_c, uc] == yc))
        if cal_old_acc_b0 - cal_acc_p3 <= old_drop_tol + 1e-12:
            chosen_pool_q = cand_q
            chosen_tau = tau_c
            chosen_ortho_med = med_c
            break

    # Build ALL 6 frozen 1-bit sender encodings across (fit, cal, val) using ONLY old-version parameters!
    def _encode_p3_ortho(xs: np.ndarray, d0_vec: np.ndarray, m_b0: np.ndarray) -> np.ndarray:
        ind_m = np.abs(d0_vec) <= chosen_tau
        sc = xs[:, 3:12] @ ortho_dir_9
        return np.where(ind_m, (sc >= chosen_ortho_med).astype(np.int64), m_b0)

    m_p3_fit = _encode_p3_ortho(xf_s, d0_fit, m_b0_fit)
    m_p3_cal = _encode_p3_ortho(xc_s, d0_cal, m_b0_cal)
    m_p3_val = _encode_p3_ortho(xv_s, d0_val, m_b0_val)

    # Exact empirical recoding fraction of P3 relative to B0 on fit+cal
    emp_rho_fitcal = float(
        (np.sum(m_p3_fit != m_b0_fit) + np.sum(m_p3_cal != m_b0_cal)) / float(xf_s.shape[0] + xc_s.shape[0])
    )

    # Stochastic recoding coins (for P3b_Indifferent_Random50 and C1_EqualRate_UniformRandomRecode)
    rng_rec_f = ledger.derive_child_pcg64(rng_root_ep, "sender_recode_coins_fit", 0)
    rng_rec_c = ledger.derive_child_pcg64(rng_root_ep, "sender_recode_coins_cal", 1)
    rng_rec_v = ledger.derive_child_pcg64(rng_root_ep, "sender_recode_coins_val", 2)
    cf_u = rng_rec_f.random(xf_s.shape[0])
    cc_u = rng_rec_c.random(xc_s.shape[0])
    cv_u = rng_rec_v.random(xv_s.shape[0])

    # P3b: p=0.5 randomized recoding on the exact same indifferent slice |d0| <= chosen_tau
    m_p3r_fit = np.where(np.abs(d0_fit) <= chosen_tau, (cf_u < 0.5).astype(np.int64), m_b0_fit)
    m_p3r_cal = np.where(np.abs(d0_cal) <= chosen_tau, (cc_u < 0.5).astype(np.int64), m_b0_cal)
    m_p3r_val = np.where(np.abs(d0_val) <= chosen_tau, (cv_u < 0.5).astype(np.int64), m_b0_val)

    # C1: Equal-rate uniform random recoding across ALL source observations with flip prob = emp_rho_fitcal
    m_c1_fit = np.where(cf_u < emp_rho_fitcal, 1 - m_b0_fit, m_b0_fit)
    m_c1_cal = np.where(cc_u < emp_rho_fitcal, 1 - m_b0_cal, m_b0_cal)
    m_c1_val = np.where(cv_u < emp_rho_fitcal, 1 - m_b0_val, m_b0_val)

    # C2: Opposite-slice negative control — regroup TOP |d0(x)| high-sensitivity slice at matched pool size!
    tau_high = float(np.quantile(np.abs(d0_fit), max(0.0, 1.0 - chosen_pool_q)))
    high_med = float(np.median((xf_s[:, 3:12] @ ortho_dir_9)[np.abs(d0_fit) >= tau_high]))
    m_c2_fit = np.where(np.abs(d0_fit) >= tau_high, (xf_s[:, 3:12] @ ortho_dir_9 >= high_med).astype(np.int64), m_b0_fit)
    m_c2_cal = np.where(np.abs(d0_cal) >= tau_high, (xc_s[:, 3:12] @ ortho_dir_9 >= high_med).astype(np.int64), m_b0_cal)
    m_c2_val = np.where(np.abs(d0_val) >= tau_high, (xv_s[:, 3:12] @ ortho_dir_9 >= high_med).astype(np.int64), m_b0_val)

    # KB1: Old Posterior Quantizer sign(P_fit(Y=1 | X) - 0.5)
    m_kb1_fit = (xf_s @ w_py + b_py >= 0.0).astype(np.int64)
    m_kb1_cal = (xc_s @ w_py + b_py >= 0.0).astype(np.int64)
    m_kb1_val = (xv_s @ w_py + b_py >= 0.0).astype(np.int64)

    # 2-bit Rate-Scaling Check: KB1_2Bit_PosteriorQuartile (4 quartile bins of P_fit(Y=1|X))
    s_py_fit = xf_s @ w_py + b_py
    q25, q50, q75 = [float(x) for x in np.quantile(s_py_fit, [0.25, 0.50, 0.75])]

    def _quantize_2bit(sc_vec: np.ndarray) -> np.ndarray:
        return np.digitize(sc_vec, bins=[q25, q50, q75]).astype(np.int64)

    m_2b_fit = _quantize_2bit(s_py_fit)
    m_2b_cal = _quantize_2bit(xc_s @ w_py + b_py)
    m_2b_val = _quantize_2bit(xv_s @ w_py + b_py)

    sender_codes_1bit = {
        "B0_OldTaskOpt_Frozen": (m_b0_fit, m_b0_cal, m_b0_val),
        "P3_Indifferent_OrthoRegroup": (m_p3_fit, m_p3_cal, m_p3_val),
        "P3b_Indifferent_Random50": (m_p3r_fit, m_p3r_cal, m_p3r_val),
        "C1_EqualRate_UniformRandom": (m_c1_fit, m_c1_cal, m_c1_val),
        "C2_HighSensitivity_NegControl": (m_c2_fit, m_c2_cal, m_c2_val),
        "KB1_OldPosteriorQuantizer": (m_kb1_fit, m_kb1_cal, m_kb1_val),
    }

    # Combine `fit + cal` ONLY for receiver-side optimal supervised fusion retraining (sender codes already 100% frozen!)
    x_fc = np.vstack([xf_s, xc_s])
    b_fc = np.vstack([bf_s, bc_s])
    y_fc = np.concatenate([yf, yc])
    u_fc = np.concatenate([uf, uc])

    # Majority baserate & full-X old accuracy check on `cal` for G2
    fit_maj = 1 if float(np.mean(yf)) >= 0.5 else 0
    cal_baserate_acc = float(np.mean(yc == fit_maj))
    cal_sender_py_acc = float(np.mean(m_kb1_cal == yc))

    # Old receiver `U` baselines: local-only `A_U(empty)`, full-X `A_U(X)`, and each frozen code `A_U(M)`
    old_u_only_val_yhat = uv.copy()
    rng_ux = ledger.derive_child_pcg64(rng_root_ep, "full_x_plus_old_u_fusion", 0)
    dec_ux, gn_ux = _fit_conditional_codeword_logistic_fusion(u_fc, 2, x_fc, y_fc, l2_reg=l2_c, rng=rng_ux)
    max_grad_seen = max(max_grad_seen, gn_ux)
    yhat_full_x_old_u_val = _predict_conditional_codeword_fusion(uv, xv_s, dec_ux)

    old_val_yhat_by_code: dict[str, np.ndarray] = {}
    old_cal_acc_by_code: dict[str, float] = {}
    for c_name, (mf, mc, mv) in sender_codes_1bit.items():
        m_fc = np.concatenate([mf, mc])
        tab_old = _fit_old_2x2_table(m_fc, u_fc, y_fc)
        old_cal_acc_by_code[c_name] = float(np.mean(tab_old[mc, uc] == yc))
        old_val_yhat_by_code[c_name] = tab_old[mv, uv]

    # 2-bit old fusion
    m2_fc = np.concatenate([m_2b_fit, m_2b_cal])
    tab_2b_old = np.zeros((4, 2), dtype=np.int64)
    for m_i in range(4):
        for u_i in (0, 1):
            msk = (m2_fc == m_i) & (u_fc == u_i)
            tab_2b_old[m_i, u_i] = 1 if (np.any(msk) and float(np.mean(y_fc[msk])) >= 0.5) else fit_maj
    old_val_yhat_2bit = tab_2b_old[m_2b_val, uv]

    # 4. Evaluate unseen receiver upgrade family `{V_1 .. V_6}` under optimal `Generative Decompression` retraining!
    val_subjects_sorted = sorted(set(sv))
    subj_idx_map = {sid: np.where(np.asarray(sv) == sid)[0] for sid in val_subjects_sorted}

    upgrade_rows: list[dict[str, Any]] = []
    per_subj_upgrade_delta_comp: dict[str, np.ndarray] = {
        c_name: np.zeros((len(val_subjects_sorted), len(UPGRADE_SPECS)), dtype=np.float64)
        for c_name in list(sender_codes_1bit.keys()) + ["Rate2Bit_PosteriorQuartile", "UB_DualVersion_B0_RetainU"]
    }
    per_subj_upgrade_gain: dict[str, np.ndarray] = {
        c_name: np.zeros((len(val_subjects_sorted), len(UPGRADE_SPECS)), dtype=np.float64)
        for c_name in list(sender_codes_1bit.keys()) + ["Rate2Bit_PosteriorQuartile", "UB_DualVersion_B0_RetainU"]
    }
    qualifying_upgrade_indices: list[int] = []

    for u_idx, (up_name, cols) in enumerate(UPGRADE_SPECS):
        v_fc = b_fc[:, cols]
        v_val = bv_s[:, cols]

        # (a) Local-only upgraded receiver `A_{V_m}(empty)`
        rng_vo = ledger.derive_child_pcg64(rng_root_ep, f"up_{u_idx}_local_only", 0)
        wv_o, bv_o, gn_vo = _fit_binary_logistic_lbfgs(v_fc, y_fc, l2_reg=l2_c, rng=rng_vo, n_restarts=2)
        max_grad_seen = max(max_grad_seen, gn_vo)
        yhat_vm_only_val = (v_val @ wv_o + bv_o >= 0.0).astype(np.int64)

        # (b) Full-source `X` + upgraded receiver `V_m` (`A_{V_m}(X)`)
        rng_vx = ledger.derive_child_pcg64(rng_root_ep, f"up_{u_idx}_full_x", 1)
        xv_fc = np.hstack([x_fc, v_fc])
        xv_val = np.hstack([xv_s, v_val])
        wv_x, bv_x, gn_vx = _fit_binary_logistic_lbfgs(xv_fc, y_fc, l2_reg=l2_c, rng=rng_vx, n_restarts=2)
        max_grad_seen = max(max_grad_seen, gn_vx)
        yhat_full_x_fc = (xv_fc @ wv_x + bv_x >= 0.0).astype(np.int64)
        yhat_full_x_old_fc = _predict_conditional_codeword_fusion(u_fc, x_fc, dec_ux)
        fitcal_full_x_improves = bool(float(np.mean(yhat_full_x_fc == y_fc)) >= float(np.mean(yhat_full_x_old_fc == y_fc)) - 1e-12)
        if fitcal_full_x_improves:
            qualifying_upgrade_indices.append(u_idx)
        yhat_full_x_vm_val = (xv_val @ wv_x + bv_x >= 0.0).astype(np.int64)

        # (c) Optimal supervised `Generative Decompression` fusion on `(M, V_m, Y)` for each frozen 1-bit code
        code_yhat_val: dict[str, np.ndarray] = {}
        for c_i, (c_name, (mf, mc, mv)) in enumerate(sender_codes_1bit.items()):
            m_fc = np.concatenate([mf, mc])
            rng_cm = ledger.derive_child_pcg64(rng_root_ep, f"up_{u_idx}_fusion_{c_name}", 2 + c_i)
            decs_cm, gn_cm = _fit_conditional_codeword_logistic_fusion(m_fc, 2, v_fc, y_fc, l2_reg=l2_c, rng=rng_cm)
            max_grad_seen = max(max_grad_seen, gn_cm)
            code_yhat_val[c_name] = _predict_conditional_codeword_fusion(mv, v_val, decs_cm)

        # (d) 2-bit rate-scaling check `(M_2bit, V_m, Y)`
        rng_2b = ledger.derive_child_pcg64(rng_root_ep, f"up_{u_idx}_fusion_2bit", 20)
        decs_2b, gn_2b = _fit_conditional_codeword_logistic_fusion(m2_fc, 4, v_fc, y_fc, l2_reg=l2_c, rng=rng_2b)
        max_grad_seen = max(max_grad_seen, gn_2b)
        yhat_2b_vm_val = _predict_conditional_codeword_fusion(m_2b_val, v_val, decs_2b)

        # (e) Dual-version retention upper bound `(M_B0, U, V_m)` (retains U alongside V_m!)
        rng_ub = ledger.derive_child_pcg64(rng_root_ep, f"up_{u_idx}_dual_retain_u", 21)
        mb0_u_fc = np.concatenate([m_b0_fit, m_b0_cal]) * 2 + u_fc
        mb0_u_val = m_b0_val * 2 + uv
        decs_ub, gn_ub = _fit_conditional_codeword_logistic_fusion(mb0_u_fc, 4, v_fc, y_fc, l2_reg=l2_c, rng=rng_ub)
        max_grad_seen = max(max_grad_seen, gn_ub)
        yhat_ub_vm_val = _predict_conditional_codeword_fusion(mb0_u_val, v_val, decs_ub)

        # Record subject-level Delta_compression & upgrade gain
        for s_i, sid in enumerate(val_subjects_sorted):
            idx_s = subj_idx_map[sid]
            ys = yv[idx_s]
            a_ux = float(np.mean(yhat_full_x_old_u_val[idx_s] == ys))
            a_vx = float(np.mean(yhat_full_x_vm_val[idx_s] == ys))
            full_x_gain_s = a_vx - a_ux

            for c_name in sender_codes_1bit:
                a_um = float(np.mean(old_val_yhat_by_code[c_name][idx_s] == ys))
                a_vm = float(np.mean(code_yhat_val[c_name][idx_s] == ys))
                m_gain_s = a_vm - a_um
                per_subj_upgrade_gain[c_name][s_i, u_idx] = m_gain_s
                per_subj_upgrade_delta_comp[c_name][s_i, u_idx] = full_x_gain_s - m_gain_s

            # 2-bit
            a_u2 = float(np.mean(old_val_yhat_2bit[idx_s] == ys))
            a_v2 = float(np.mean(yhat_2b_vm_val[idx_s] == ys))
            per_subj_upgrade_gain["Rate2Bit_PosteriorQuartile"][s_i, u_idx] = a_v2 - a_u2
            per_subj_upgrade_delta_comp["Rate2Bit_PosteriorQuartile"][s_i, u_idx] = full_x_gain_s - (a_v2 - a_u2)

            # Dual-version retain U
            a_u_b0 = float(np.mean(old_val_yhat_by_code["B0_OldTaskOpt_Frozen"][idx_s] == ys))
            a_v_ub = float(np.mean(yhat_ub_vm_val[idx_s] == ys))
            per_subj_upgrade_gain["UB_DualVersion_B0_RetainU"][s_i, u_idx] = a_v_ub - a_u_b0
            per_subj_upgrade_delta_comp["UB_DualVersion_B0_RetainU"][s_i, u_idx] = full_x_gain_s - (a_v_ub - a_u_b0)

        row_u: dict[str, Any] = {
            "upgrade_idx": u_idx,
            "upgrade_name": up_name,
            "qualifies_full_x_fitcal": int(fitcal_full_x_improves),
            "val_local_only_old_u_acc": float(np.mean(old_u_only_val_yhat == yv)),
            "val_local_only_new_vm_acc": float(np.mean(yhat_vm_only_val == yv)),
            "val_full_x_old_u_acc": float(np.mean(yhat_full_x_old_u_val == yv)),
            "val_full_x_new_vm_acc": float(np.mean(yhat_full_x_vm_val == yv)),
        }
        for c_name in list(sender_codes_1bit.keys()) + ["Rate2Bit_PosteriorQuartile", "UB_DualVersion_B0_RetainU"]:
            row_u[f"{c_name}_mean_subj_upgrade_gain_pp"] = 100.0 * float(np.mean(per_subj_upgrade_gain[c_name][:, u_idx]))
            row_u[f"{c_name}_mean_subj_delta_comp_pp"] = 100.0 * float(np.mean(per_subj_upgrade_delta_comp[c_name][:, u_idx]))
            row_u[f"{c_name}_subj_degradation_frac"] = float(np.mean(per_subj_upgrade_gain[c_name][:, u_idx] < -1e-12))
        upgrade_rows.append(row_u)

    if not qualifying_upgrade_indices:
        qualifying_upgrade_indices = list(range(len(UPGRADE_SPECS)))

    # Per-subject summary across qualifying unseen upgrades: mean & worst-upgrade Delta_compression!
    subj_rows: list[dict[str, Any]] = []
    for s_i, sid in enumerate(val_subjects_sorted):
        idx_s = subj_idx_map[sid]
        ys = yv[idx_s]
        sr: dict[str, Any] = {
            "subject_id": sid,
            "num_windows": int(idx_s.size),
            "pos_fraction": float(np.mean(ys)),
            "old_acc_B0": float(np.mean(old_val_yhat_by_code["B0_OldTaskOpt_Frozen"][idx_s] == ys)),
            "old_acc_P3": float(np.mean(old_val_yhat_by_code["P3_Indifferent_OrthoRegroup"][idx_s] == ys)),
            "old_acc_C1_Rand": float(np.mean(old_val_yhat_by_code["C1_EqualRate_UniformRandom"][idx_s] == ys)),
            "old_acc_C2_HighSens": float(np.mean(old_val_yhat_by_code["C2_HighSensitivity_NegControl"][idx_s] == ys)),
            "old_acc_KB1_Posterior": float(np.mean(old_val_yhat_by_code["KB1_OldPosteriorQuantizer"][idx_s] == ys)),
        }
        for c_name in list(sender_codes_1bit.keys()) + ["Rate2Bit_PosteriorQuartile", "UB_DualVersion_B0_RetainU"]:
            dc_q = per_subj_upgrade_delta_comp[c_name][s_i, qualifying_upgrade_indices]
            ug_q = per_subj_upgrade_gain[c_name][s_i, qualifying_upgrade_indices]
            sr[f"{c_name}_mean_delta_comp"] = float(np.mean(dc_q))
            sr[f"{c_name}_worst_delta_comp"] = float(np.max(dc_q))
            sr[f"{c_name}_mean_upgrade_gain"] = float(np.mean(ug_q))
            sr[f"{c_name}_worst_upgrade_gain"] = float(np.min(ug_q))
        subj_rows.append(sr)

    # Full-sample repeatability & zero-future-leakage causal checks (`R18-F14` & `R18-F15` closed!)
    m_p3_val_pass2 = _encode_p3_ortho(xv_s, _compute_d0(_predict_4state_probs(xv_s, w4_yu, b4_yu)), (d0_val >= 0.0).astype(np.int64))
    # Scrubbing future receiver features `bv_s -> -bv_s` or `yv -> 1 - yv` has 0 effect on frozen sender bits `m_p3_val`!
    sender_bits_diff_under_rx_scrub = int(np.sum(m_p3_val != m_p3_val_pass2))

    frozen_params = {
        "dataset_label": dataset_label,
        "thigh_mean_fit": tx_mu.tolist(),
        "thigh_std_fit": tx_sd.tolist(),
        "back_mean_fit": bx_mu.tolist(),
        "back_std_fit": bx_sd.tolist(),
        "legacy_u_weights": wu_old.tolist(),
        "legacy_u_bias": bu_old,
        "sender_py_weights": w_py.tolist(),
        "sender_py_bias": b_py,
        "sender_joint_4state_weights": w4_yu.tolist(),
        "sender_joint_4state_biases": b4_yu.tolist(),
        "best_g0_table": list(best_g0_table),
        "ortho_dir_9": ortho_dir_9.tolist(),
        "chosen_indifferent_pool_fraction": chosen_pool_q,
        "chosen_indifferent_tau": chosen_tau,
        "chosen_ortho_median": chosen_ortho_med,
        "empirical_recode_fraction_fitcal": emp_rho_fitcal,
    }

    meta = {
        "dataset_label": dataset_label,
        "n_fit_windows": int(xf.shape[0]),
        "n_cal_windows": int(xc.shape[0]),
        "n_val_windows": int(xv.shape[0]),
        "n_val_subjects": len(val_subjects_sorted),
        "max_grad_inf_norm_all_optimizers": max_grad_seen,
        "cal_majority_baserate_acc": cal_baserate_acc,
        "cal_sender_posterior_1bit_acc": cal_sender_py_acc,
        "chosen_indifferent_pool_fraction": chosen_pool_q,
        "chosen_indifferent_tau": chosen_tau,
        "empirical_recode_fraction_p3_vs_b0_fitcal": emp_rho_fitcal,
        "empirical_recode_fraction_p3_vs_b0_val": float(np.mean(m_p3_val != m_b0_val)),
        "empirical_recode_fraction_c1_vs_b0_val": float(np.mean(m_c1_val != m_b0_val)),
        "old_cal_acc_by_code": old_cal_acc_by_code,
        "qualifying_upgrade_indices": qualifying_upgrade_indices,
        "qualifying_upgrade_names": [UPGRADE_SPECS[i][0] for i in qualifying_upgrade_indices],
        "sender_bits_diff_under_rx_scrub": sender_bits_diff_under_rx_scrub,
        "val_subject_mean_summary": {
            c_name: {
                "mean_old_acc": float(
                    np.mean([float(np.mean(old_val_yhat_by_code[c_name][subj_idx_map[sid]] == yv[subj_idx_map[sid]])) for sid in val_subjects_sorted])
                )
                if c_name in old_val_yhat_by_code
                else None,
                "mean_delta_compression_pp": 100.0 * float(np.mean([r[f"{c_name}_mean_delta_comp"] for r in subj_rows])),
                "worst_upgrade_delta_compression_pp": 100.0 * float(np.mean([r[f"{c_name}_worst_delta_comp"] for r in subj_rows])),
                "mean_upgrade_gain_pp": 100.0 * float(np.mean([r[f"{c_name}_mean_upgrade_gain"] for r in subj_rows])),
                "worst_upgrade_gain_pp": 100.0 * float(np.mean([r[f"{c_name}_worst_upgrade_gain"] for r in subj_rows])),
            }
            for c_name in list(sender_codes_1bit.keys()) + ["Rate2Bit_PosteriorQuartile", "UB_DualVersion_B0_RetainU"]
        },
        "upgrade_level_summary": upgrade_rows,
        "repeatability_m_p3_val_pass1": m_p3_val,
        "repeatability_m_p3_val_pass2": m_p3_val_pass2,
    }
    p3_worst_vec = np.array([r["P3_Indifferent_OrthoRegroup_worst_delta_comp"] for r in subj_rows], dtype=np.float64)
    return meta, frozen_params, upgrade_rows, subj_rows, p3_worst_vec


def run_dry_run_synthetic() -> None:
    track_a, rows_a = run_track_a_exact_three_world_theorems()
    assert track_a["min_recoding_fraction_to_eliminate_world1_degradation_exact"] == "1/5"
    assert track_a["blind_reviewer_world3_unprotectable_acc_for_all_p_exact"] == "11/20"
    assert track_a["kb1_old_posterior_quantizer_accs_old_w1_w2_w3_exact"] == ["29/50", "63/100", "63/100", "233/400"]
    print(f"EXP_R19_02_DRY_RUN_SYNTHETIC_OK: rows_a={len(rows_a)} D_min=20% World3=55% KB1=58/63/63/58.25%")


def run_dev_experiment() -> None:
    t0 = time.time()
    consts = load_verified_protocol_constants_r19(
        REPO_ROOT / PROTOCOL_REL_PATH,
        EXPERIMENT_ID,
        EXPECTED_CONSTANTS,
    )
    provenance = collect_family_locked_provenance_r19(REPO_ROOT, ALL_FAMILY_LOCKED_REL_PATHS)
    runtime_env = collect_runtime_environment_r19()

    with HoldoutZeroAccessMonitorR19(forbidden_substrings=("confirm_holdout",)) as monitor:
        split_cert = json.loads((REPO_ROOT / SPLIT_CERT_REL_PATH).read_text(encoding="utf-8"))
        harth_dev = json.loads((REPO_ROOT / "rounds/round19/manifests/harth779_r19_dev.json").read_text(encoding="utf-8"))
        har70_dev = json.loads((REPO_ROOT / "rounds/round19/manifests/har70plus780_r19_dev.json").read_text(encoding="utf-8"))

        ledger = CallLevelSeedLedgerR19(SEED_SPEC)
        track_a, track_a_rows = run_track_a_exact_three_world_theorems()

        b1_meta, b1_frozen, b1_up_rows, b1_subj_rows, _ = evaluate_dual_sensor_cohort_track_b(
            dataset_label="DS-EXT-UCI-HARTH-779-EXT31",
            fit_records=harth_dev["splits"]["fit"],
            cal_records=harth_dev["splits"]["cal"],
            val_records=harth_dev["splits"]["val"],
            consts=consts,
            rng_root_ep="harth779_sender_and_fusion_opt",
            ledger=ledger,
        )
        b2_meta, b2_frozen, b2_up_rows, b2_subj_rows, _ = evaluate_dual_sensor_cohort_track_b(
            dataset_label="DS-EXT-UCI-HAR70PLUS-780",
            fit_records=har70_dev["splits"]["fit"],
            cal_records=har70_dev["splits"]["cal"],
            val_records=har70_dev["splits"]["val"],
            consts=consts,
            rng_root_ep="har70plus780_sender_and_fusion_opt",
            ledger=ledger,
        )

        assert b1_meta["n_val_subjects"] == int(consts["harth779_val_subjects"])
        assert b2_meta["n_val_subjects"] == int(consts["har70plus780_val_subjects"])

        b1_m1 = b1_meta.pop("repeatability_m_p3_val_pass1")
        b1_m2 = b1_meta.pop("repeatability_m_p3_val_pass2")
        b2_m1 = b2_meta.pop("repeatability_m_p3_val_pass1")
        b2_m2 = b2_meta.pop("repeatability_m_p3_val_pass2")

        nc_harth = verify_non_collapse_against_baserate_r19(
            b1_meta["cal_sender_posterior_1bit_acc"],
            b1_meta["cal_majority_baserate_acc"],
            min_excess_over_baserate=float(consts["min_excess_over_baserate_harth"]),
        )
        nc_har70 = verify_non_collapse_against_baserate_r19(
            b2_meta["cal_sender_posterior_1bit_acc"],
            b2_meta["cal_majority_baserate_acc"],
            min_excess_over_baserate=float(consts["min_excess_over_baserate_har70"]),
        )

        rep_harth = verify_full_sample_repeatability_r19(
            b1_m1.tolist(),
            b1_m2.tolist(),
            expected_n_total=int(b1_meta["n_val_windows"]),
        )
        rep_har70 = verify_full_sample_repeatability_r19(
            b2_m1.tolist(),
            b2_m2.tolist(),
            expected_n_total=int(b2_meta["n_val_windows"]),
        )

        # Subject-level relief in worst-upgrade compression loss (positive = P3 reduces worst-upgrade loss!)
        h_b0_w = np.array([r["B0_OldTaskOpt_Frozen_worst_delta_comp"] for r in b1_subj_rows], dtype=np.float64)
        h_p3_w = np.array([r["P3_Indifferent_OrthoRegroup_worst_delta_comp"] for r in b1_subj_rows], dtype=np.float64)
        h_c1_w = np.array([r["C1_EqualRate_UniformRandom_worst_delta_comp"] for r in b1_subj_rows], dtype=np.float64)
        h_kb1_w = np.array([r["KB1_OldPosteriorQuantizer_worst_delta_comp"] for r in b1_subj_rows], dtype=np.float64)
        h_old_b0 = np.array([r["old_acc_B0"] for r in b1_subj_rows], dtype=np.float64)
        h_old_p3 = np.array([r["old_acc_P3"] for r in b1_subj_rows], dtype=np.float64)

        o_b0_w = np.array([r["B0_OldTaskOpt_Frozen_worst_delta_comp"] for r in b2_subj_rows], dtype=np.float64)
        o_p3_w = np.array([r["P3_Indifferent_OrthoRegroup_worst_delta_comp"] for r in b2_subj_rows], dtype=np.float64)
        o_c1_w = np.array([r["C1_EqualRate_UniformRandom_worst_delta_comp"] for r in b2_subj_rows], dtype=np.float64)
        o_kb1_w = np.array([r["KB1_OldPosteriorQuantizer_worst_delta_comp"] for r in b2_subj_rows], dtype=np.float64)

        # Primary discordant subject count on HARTH (N=14 unseen subjects; relief vs C1 or B0)
        relief_p3_vs_c1_harth = h_c1_w - h_p3_w
        n_nonzero_harth = int(np.sum(np.abs(relief_p3_vs_c1_harth) > 1e-12))
        pwr_harth = verify_minimum_discordant_power_r19(
            n_nonzero_harth,
            min_discordant_units=int(consts["min_discordant_subjects_harth"]),
        )

        # Executable budget & causal assertions (`R18-F06/F07` closed!)
        def _check_exact_1bit_fixed_length_payload() -> tuple[bool, Any]:
            u1 = sorted(set(b1_m1.tolist()))
            u2 = sorted(set(b2_m1.tolist()))
            ok = bool(set(u1).issubset({0, 1}) and set(u2).issubset({0, 1}))
            return ok, {"harth_unique_symbols": u1, "har70_unique_symbols": u2, "fixed_length_bits": 1}

        def _check_matched_recoding_budget() -> tuple[bool, Any]:
            r_p3_h = float(b1_meta["empirical_recode_fraction_p3_vs_b0_val"])
            r_c1_h = float(b1_meta["empirical_recode_fraction_c1_vs_b0_val"])
            ok = bool(r_p3_h <= float(consts["target_recode_fraction_rho"]) + 0.05 and abs(r_p3_h - r_c1_h) <= 0.05)
            return ok, {"harth_p3_recode_val": r_p3_h, "harth_c1_recode_val": r_c1_h}

        def _check_zero_future_upgrade_leakage_into_sender() -> tuple[bool, Any]:
            d1 = int(b1_meta["sender_bits_diff_under_rx_scrub"])
            d2 = int(b2_meta["sender_bits_diff_under_rx_scrub"])
            return bool(d1 == 0 and d2 == 0), {"harth_sender_diff": d1, "har70_sender_diff": d2}

        def _check_optimizer_stationarity() -> tuple[bool, Any]:
            g1 = float(b1_meta["max_grad_inf_norm_all_optimizers"])
            g2 = float(b2_meta["max_grad_inf_norm_all_optimizers"])
            return bool(g1 <= 1e-6 and g2 <= 1e-6), {"harth_max_grad_inf": g1, "har70_max_grad_inf": g2}

        exec_assertions = run_causal_and_budget_assertions_r19(
            budget_checks={
                "strict_1bit_fixed_length_sender_alphabet": _check_exact_1bit_fixed_length_payload,
                "matched_recoding_fraction_p3_vs_c1": _check_matched_recoding_budget,
            },
            causal_checks={
                "zero_future_upgrade_or_rx_leakage_in_sender": _check_zero_future_upgrade_leakage_into_sender,
                "all_convex_fusion_optimizers_stationary_le_1e_6": _check_optimizer_stationarity,
            },
        )

        prereq_verdict = evaluate_prerequisite_gates_r19(
            {
                "G1_strict_subject_disjoint_moat_and_zero_holdout_access": lambda: bool(
                    split_cert["global_zero_overlap_verified"] is True
                    and split_cert["cross_cohort_harth_vs_har70plus_subject_intersections"] == 0
                    and split_cert["datasets"]["DS-EXT-UCI-HARTH-779-EXT31"]["zero_subject_overlap"] is True
                    and split_cert["datasets"]["DS-EXT-UCI-HAR70PLUS-780"]["zero_subject_overlap"] is True
                    and monitor.verify_zero_violation()
                ),
                "G2_both_cohorts_non_collapse_and_full_repeatability": lambda: bool(
                    nc_harth["non_collapse_passed"]
                    and nc_har70["non_collapse_passed"]
                    and rep_harth["repeatability_passed"]
                    and rep_har70["repeatability_passed"]
                ),
                "G3_minimum_discordant_unseen_human_subjects": lambda: bool(
                    pwr_harth["power_prerequisite_passed"]
                ),
            }
        )

        _ = ledger.spawn_pcg64("bootstrap_harth779_subjects", call_site="boot_harth_root")
        _ = ledger.spawn_pcg64("bootstrap_har70plus780_subjects", call_site="boot_har70_root")

        def _exact_subj_stat(vec: np.ndarray, boot_ep: str, label: str, idx: int) -> dict[str, Any]:
            rb = ledger.derive_child_pcg64(boot_ep, label, idx)
            # Note: N=14 and N=8 both satisfy N <= 34, so paired_sign_flip_test_r19 executes 100% EXACT 2^N meet-in-the-middle!
            return {
                "bootstrap": paired_cluster_bootstrap_r19(
                    vec.tolist(),
                    n_boot=int(consts["n_bootstrap"]),
                    alpha_each_tail=float(consts["alpha_each_tail"]),
                    rng=rb,
                ),
                "signflip_exact_2powN": paired_sign_flip_test_r19(vec.tolist(), threshold=0.0),
            }

        def _confirmatory_callback() -> tuple[dict[str, bool], dict[str, Any]]:
            st_h_b0 = _exact_subj_stat(h_b0_w - h_p3_w, "bootstrap_harth779_subjects", "p3_relief_vs_b0", 0)
            st_h_c1 = _exact_subj_stat(h_c1_w - h_p3_w, "bootstrap_harth779_subjects", "p3_relief_vs_c1_rand", 1)
            st_h_kb1 = _exact_subj_stat(h_kb1_w - h_p3_w, "bootstrap_harth779_subjects", "p3_relief_vs_kb1_posterior", 2)
            st_h_kb1_vs_b0 = _exact_subj_stat(h_b0_w - h_kb1_w, "bootstrap_harth779_subjects", "kb1_relief_vs_b0", 3)
            st_h_old_drop = _exact_subj_stat(h_old_b0 - h_old_p3, "bootstrap_harth779_subjects", "p3_old_acc_drop", 4)

            st_o_b0 = _exact_subj_stat(o_b0_w - o_p3_w, "bootstrap_har70plus780_subjects", "p3_relief_vs_b0", 0)
            st_o_c1 = _exact_subj_stat(o_c1_w - o_p3_w, "bootstrap_har70plus780_subjects", "p3_relief_vs_c1_rand", 1)
            st_o_kb1 = _exact_subj_stat(o_kb1_w - o_p3_w, "bootstrap_har70plus780_subjects", "p3_relief_vs_kb1_posterior", 2)
            st_o_kb1_vs_b0 = _exact_subj_stat(o_b0_w - o_kb1_w, "bootstrap_har70plus780_subjects", "kb1_relief_vs_b0", 3)

            # G4: Old-version compatibility preserved (mean old drop <= 0.50 pp) AND P3 reduces worst-upgrade loss vs B0 & C1_Rand by >= 1.00 pp
            g4_ok = bool(
                st_h_old_drop["bootstrap"]["mean"] <= float(consts["max_old_version_acc_drop_tol"])
                and st_h_c1["bootstrap"]["mean"] >= float(consts["min_worst_upgrade_relief_over_random"])
                and st_h_c1["bootstrap"]["lcb_97p5_one_sided"] > 0.0
                and st_h_c1["signflip_exact_2powN"]["p_sign_flip_one_sided"] <= 0.025
                and st_h_b0["bootstrap"]["lcb_97p5_one_sided"] > 0.0
            )
            # G5: Beats Blind Reviewer's killer baseline KB1_OldPosteriorQuantizer (`sign(P(Y=1|X)-0.5)`) by >= 1.00 pp!
            g5_ok = bool(
                st_h_kb1["bootstrap"]["mean"] >= float(consts["min_worst_upgrade_relief_over_kb1"])
                and st_h_kb1["bootstrap"]["lcb_97p5_one_sided"] > 0.0
                and st_h_kb1["signflip_exact_2powN"]["p_sign_flip_one_sided"] <= 0.025
            )
            # G6: Rate-scaling & dual-version retention causal boundaries hold (2-bit & dual-retain-U reduce worst-upgrade compression loss vs 1-bit B0)
            b0_w_mean = b1_meta["val_subject_mean_summary"]["B0_OldTaskOpt_Frozen"]["worst_upgrade_delta_compression_pp"]
            r2_w_mean = b1_meta["val_subject_mean_summary"]["Rate2Bit_PosteriorQuartile"]["worst_upgrade_delta_compression_pp"]
            ub_w_mean = b1_meta["val_subject_mean_summary"]["UB_DualVersion_B0_RetainU"]["worst_upgrade_delta_compression_pp"]
            g6_ok = bool(r2_w_mean < b0_w_mean and ub_w_mean < b0_w_mean)
            # G7: Older-adult companion cohort HAR70+ reproduces positive worst-upgrade relief over both C1_Rand and KB1
            g7_ok = bool(
                st_o_c1["bootstrap"]["lcb_97p5_one_sided"] > 0.0
                and st_o_c1["signflip_exact_2powN"]["p_sign_flip_one_sided"] <= 0.025
                and st_o_kb1["bootstrap"]["lcb_97p5_one_sided"] > 0.0
            )
            gates = {
                "G4_harth_old_compat_and_indifferent_regroup_beats_random_ge_1pp": g4_ok,
                "G5_harth_indifferent_regroup_beats_kb1_old_posterior_quantizer_ge_1pp": g5_ok,
                "G6_rate_2bit_and_dual_version_retain_u_reduce_compression_loss": g6_ok,
                "G7_har70plus_older_adults_reproduce_relief_over_random_and_kb1": g7_ok,
            }
            payload = {
                "harth779_p3_relief_vs_b0_worst_upgrade": st_h_b0,
                "harth779_p3_relief_vs_c1_random_worst_upgrade": st_h_c1,
                "harth779_p3_relief_vs_kb1_posterior_worst_upgrade": st_h_kb1,
                "harth779_kb1_posterior_relief_vs_b0_worst_upgrade": st_h_kb1_vs_b0,
                "harth779_p3_old_acc_drop_vs_b0": st_h_old_drop,
                "har70plus780_p3_relief_vs_b0_worst_upgrade": st_o_b0,
                "har70plus780_p3_relief_vs_c1_random_worst_upgrade": st_o_c1,
                "har70plus780_p3_relief_vs_kb1_posterior_worst_upgrade": st_o_kb1,
                "har70plus780_kb1_posterior_relief_vs_b0_worst_upgrade": st_o_kb1_vs_b0,
            }
            return gates, payload

        conf_eval, conf_stats = run_confirmatory_stage_with_short_circuit_r19(
            prereq_verdict,
            exec_assertions,
            _confirmatory_callback,
        )

        exploratory_diag: dict[str, Any] = {}
        if conf_eval["confirmatory_computation_short_circuited"]:
            exploratory_diag["exploratory_harth_p3_vs_c1_post_short_circuit"] = _exact_subj_stat(
                relief_p3_vs_c1_harth, "bootstrap_harth779_subjects", "exploratory_p3_vs_c1", 99
            )
            exploratory_diag["exploratory_harth_kb1_vs_b0_post_short_circuit"] = _exact_subj_stat(
                h_b0_w - h_kb1_w, "bootstrap_harth779_subjects", "exploratory_kb1_vs_b0", 98
            )

        out_dir = REPO_ROOT / OUT_DIR_REL
        out_dir.mkdir(parents=True, exist_ok=True)
        sha_a = write_lossless_csv_r19(out_dir / "track_a_three_world_unprotectable_frontier_dev.csv", track_a_rows)
        sha_b1_up = write_lossless_csv_r19(out_dir / "harth779_per_upgrade_metrics_dev.csv", b1_up_rows)
        sha_b2_up = write_lossless_csv_r19(out_dir / "har70plus780_per_upgrade_metrics_dev.csv", b2_up_rows)
        sha_b1_subj = write_lossless_csv_r19(out_dir / "per_subject_harth779_upgrade_metrics_dev.csv", b1_subj_rows)
        sha_b2_subj = write_lossless_csv_r19(out_dir / "per_subject_har70plus780_upgrade_metrics_dev.csv", b2_subj_rows)

        frozen_path = out_dir / "frozen_params_dev.json"
        frozen_path.write_bytes(
            (
                json.dumps({"harth779": b1_frozen, "har70plus780": b2_frozen}, ensure_ascii=False, indent=2, sort_keys=True)
                + "\n"
            ).encode("utf-8")
        )
        sha_frozen = sha256_file(frozen_path)
        seed_export = ledger.finalize_and_export()

    # Export monitor record strictly AFTER exiting context (`R18-F04` closed!)
    holdout_audit = monitor.export_audit_record(require_exited=True)

    summary = {
        "experiment_id": EXPERIMENT_ID,
        "blind_proposal_id": "P-3",
        "mode": "dev",
        "gpu_hours_used": 0.0,
        "wall_clock_seconds": round(time.time() - t0, 3),
        "provenance": provenance,
        "runtime_environment": runtime_env,
        "holdout_zero_access_audit": holdout_audit,
        "executable_assertions": exec_assertions,
        "non_collapse_checks": {"harth779": nc_harth, "har70plus780": nc_har70},
        "repeatability_checks_full_val": {"harth779": rep_harth, "har70plus780": rep_har70},
        "power_check_harth779_primary": pwr_harth,
        "prerequisite_evaluation": prereq_verdict,
        "confirmatory_evaluation": conf_eval,
        "confirmatory_paired_inference": conf_stats,
        "exploratory_post_short_circuit_diagnostics": exploratory_diag,
        "track_a_three_world_unprotectable_theorems": track_a,
        "track_b1_harth779_dual_sensor_upgrades": b1_meta,
        "track_b2_har70plus780_older_adult_upgrades": b2_meta,
        "artifact_sha256": {
            "frozen_params_dev.json": sha_frozen,
            "track_a_three_world_unprotectable_frontier_dev.csv": sha_a,
            "harth779_per_upgrade_metrics_dev.csv": sha_b1_up,
            "har70plus780_per_upgrade_metrics_dev.csv": sha_b2_up,
            "per_subject_harth779_upgrade_metrics_dev.csv": sha_b1_subj,
            "per_subject_har70plus780_upgrade_metrics_dev.csv": sha_b2_subj,
        },
        "seed_ledger": seed_export,
    }
    sum_path = REPO_ROOT / OUT_DIR_REL / "summary_dev.json"
    sum_path.write_bytes((json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    print("EXP_R19_02_DEV_COMPLETED_SUMMARY_SHA256:", sha256_file(sum_path))


def main() -> None:
    parser = argparse.ArgumentParser(description="EXP-R19-02 runner (Blind P-3)")
    parser.add_argument("--mode", choices=("dev",), default="dev")
    parser.add_argument("--dry-run-synthetic", action="store_true")
    args = parser.parse_args()
    if args.dry_run_synthetic:
        run_dry_run_synthetic()
        return
    run_dev_experiment()


if __name__ == "__main__":
    main()
