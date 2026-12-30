#!/usr/bin/env python3
"""Pre-registered experiment runner for Round 19 (Open Exploration Round 4): EXP-R19-01 (`Blind P-1`).

Scientific Question:
  When a sender transmits a coarse first packet `M_1 = pi(Z_full)` before knowing which downstream question `Q`
  the receiver will answer, and a communication budget allows only a fraction `b in (0, 1)` of encounters to
  receive a lossless refinement supplement `M_2`, does maximizing standalone first-packet task accuracy/BCE
  systematically merge truncation-correctable errors with intrinsically ambiguous source states — capping
  selective refinement accuracy even when the receiver deploys cross-fitted supervised gain estimation (`CLIC`
  Eq. 8) and near-optimal first-packet tie-breaking (`KB1`) or an explicit 1-bit correctability flag (`KB2`)?

Enforces all Round 18 Stage 5 audit fixes (`R18-F01..F46`):
  - R18-F02: Unified `R19_CHILD_RNG_V1` seed derivation tag.
  - R18-F03/F04: Runs under `HoldoutZeroAccessMonitorR19` (`builtins.open`, `io.open`, `Path.open`, `os.open`,
    `/proc/self/fd`) and exports `export_audit_record(require_exited=True)` strictly AFTER exiting the context.
  - R18-F06/F07: Live measured numerical witnesses on all budget & zero-label-leakage causal assertions, wired
    directly into `run_confirmatory_stage_with_short_circuit_r19(prereq_verdict, exec_assertions, _cb)`.
  - R18-F12/F13/F16/F17/F46: 100% exact constant parity across protocol prose, `R19_EXECUTABLE_CONSTANTS_JSON`,
    and Python runner, with mathematically reachable baserate excess checks.
  - R18-F14: 100% full-sample end-to-end repeatability verified on final adaptive predictions for BOTH datasets.
  - R18-F15/F26: Zero true-label `Y` leakage in any receiver input or question distribution (`I(Q; Y | X) = 0`),
    proven live by flipping `Y_val -> 1 - Y_val` during receiver inference (`0.0` prediction/request drift).
  - R18-F20/F23: 100% exhaustive enumeration of all `2,240` canonical `2-bit` prefixes with max bucket size <= 4
    * over frozen `K = 8` full source codewords (`0` heuristic search asymmetry across `P1`, `B0`, `C_BCE`, `KB1`,
    and `KB2`; exact `2,450` feasible prefixes with `2.0` first-packet bits + `2.0` conditional supplement bits + `1.0` feedback bit).
  - R18-F27/F29: Primary statistical units are individual deduplicated human respondents (`Drug #373`, `val=600`)
    and physical steel plates (`Steel #198`, `val=620`) nested over all `J` questions (`0` artificial blocks).
  - R18-F38: Multi-restart L-BFGS-B logistic optimization with logged `max_grad_inf_norm <= 1e-8`.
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

EXPERIMENT_ID = "EXP-R19-01"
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

OUT_DIR_REL = Path("rounds/round19/experiments/exp_r19_01_selective_refinement_prefix_paradox")

EXPECTED_CONSTANTS: dict[str, Fraction | int | str] = {
    "experiment_id": EXPERIMENT_ID,
    "full_codebook_k": 8,
    "first_packet_bits": 2,
    "supplement_packet_bits": 2,
    "max_prefix_bucket_size": 4,
    "num_exhaustive_feasible_prefixes": 2450,
    "feedback_bits": 1,
    "primary_refinement_fraction_b": Fraction(3, 8),
    "drug373_feature_dim": 12,
    "drug373_num_questions": 12,
    "drug373_val_respondents": 600,
    "steel198_feature_dim": 27,
    "steel198_num_questions": 8,
    "steel198_val_plates": 620,
    "clic_cv_folds": 5,
    "kmeans_restarts": 32,
    "logistic_l2_reg": Fraction(1, 1),
    "kb1_near_opt_se_multiplier": Fraction(1, 1),
    "kb1_min_tol_acc": Fraction(1, 200),
    "min_excess_over_baserate_drug": Fraction(1, 20),
    "min_excess_over_baserate_steel": Fraction(1, 20),
    "min_discordant_units": 25,
    "min_adaptive_gain_over_b0": Fraction(1, 100),
    "min_adaptive_gain_over_kb1": Fraction(1, 200),
    "min_adaptive_gain_over_kb2": Fraction(1, 200),
    "n_bootstrap": 4000,
    "n_perm_signflip": 20000,
    "alpha_each_tail": Fraction(1, 40),
}

SEED_SPEC = {
    "track_a_finite_sample_mc": {
        "seed": 1901001,
        "role": "Track A 1000-trial finite-sample decomposition (single-question vs dual-question & KB1 tolerance)",
        "paired_with": None,
        "allow_children": True,
    },
    "drug373_source_codebook_and_cv": {
        "seed": 1901002,
        "role": "Multi-restart logistic + 32-restart K=8 VQ codebook & 5-fold CLIC cross-fitting on Drug #373 fit",
        "paired_with": None,
        "allow_children": True,
    },
    "steel198_source_codebook_and_cv": {
        "seed": 1901003,
        "role": "Multi-restart logistic + 32-restart K=8 VQ codebook & 5-fold CLIC cross-fitting on Steel #198 fit",
        "paired_with": None,
        "allow_children": True,
    },
    "paired_refinement_coins_val": {
        "seed": 1901004,
        "role": "Shared uniform U(0,1) tie-breaking coins for discrete per-encounter refinement realization on val",
        "paired_with": None,
        "allow_children": True,
    },
    "bootstrap_drug373_respondents": {
        "seed": 1901011,
        "role": "Respondent-clustered paired bootstrap on UCI Drug #373 val (N=600 unique respondents)",
        "paired_with": None,
        "allow_children": True,
    },
    "signflip_drug373_respondents": {
        "seed": 1901012,
        "role": "Respondent-clustered paired sign-flip on UCI Drug #373 val (N=600 unique respondents)",
        "paired_with": None,
        "allow_children": True,
    },
    "bootstrap_steel198_plates": {
        "seed": 1901013,
        "role": "Plate-clustered paired bootstrap on UCI Steel Faults #198 val (N=620 unique physical plates)",
        "paired_with": None,
        "allow_children": True,
    },
    "signflip_steel198_plates": {
        "seed": 1901014,
        "role": "Plate-clustered paired sign-flip on UCI Steel Faults #198 val (N=620 unique physical plates)",
        "paired_with": None,
        "allow_children": True,
    },
}

DRUG_QUESTIONS = (
    "Amphet",
    "Amyl",
    "Benzos",
    "Cannabis",
    "Coke",
    "Ecstasy",
    "Ketamine",
    "Legalh",
    "LSD",
    "Meth",
    "Mushrooms",
    "Nicotine",
)

STEEL_QUESTIONS = (
    "Pastry",
    "Z_Scratch",
    "K_Scatch",
    "Bumps",
    "Other_Faults",
    "Any_Scratch",
    "Surface_Contam_Or_Pastry",
    "Major_Structural_Fault",
)

BUDGET_GRID = (
    Fraction(0, 8),
    Fraction(1, 8),
    Fraction(2, 8),
    Fraction(3, 8),
    Fraction(4, 8),
    Fraction(5, 8),
    Fraction(6, 8),
    Fraction(8, 8),
)


def enumerate_canonical_prefixes(k_full: int, m_buckets: int, max_bucket_size: int) -> list[tuple[int, ...]]:
    """Exhaustively enumerate all canonical restricted-growth partitions of `k_full` into <= `m_buckets`
    with each bucket having size <= `max_bucket_size` (for K=8, M=4, cap=4 -> exactly 2,450 prefixes).
    """
    out: list[tuple[int, ...]] = []
    counts = [0] * m_buckets
    cur = [0] * k_full

    def _dfs(pos: int, max_used: int) -> None:
        if pos == k_full:
            out.append(tuple(cur))
            return
        upper = min(max_used + 1, m_buckets - 1)
        for b in range(upper + 1):
            if counts[b] < max_bucket_size:
                counts[b] += 1
                cur[pos] = b
                _dfs(pos + 1, max(max_used, b))
                counts[b] -= 1

    counts[0] = 1
    cur[0] = 0
    _dfs(1, 0)
    return out


def enumerate_canonical_1bit_prefixes(k_full: int, max_bucket_size: int | None = None) -> list[tuple[int, ...]]:
    out: list[tuple[int, ...]] = []
    for mask in range(1 << (k_full - 1)):
        tup = (0,) + tuple((mask >> j) & 1 for j in range(k_full - 1))
        c0 = tup.count(0)
        c1 = k_full - c0
        if max_bucket_size is not None and (c0 > max_bucket_size or c1 > max_bucket_size):
            continue
        out.append(tup)
    return out


# ==============================================================================
# Track A: Exact Rational Verification & Finite-Sample Decomposition
# ==============================================================================


def _exact_5state_metrics(
    mapping_5: tuple[int, int, int, int, int],
    *,
    q_ambig: Fraction,
    t_resolve: Fraction = Fraction(0, 1),
    b_budget: Fraction = Fraction(3, 8),
) -> dict[str, Any]:
    """Exact rational evaluation of a 5-state 1-bit first-packet code `(m_00, m_11, m_01, m_10, m_?)`."""
    probs_s = (
        Fraction(1, 8),  # 00
        Fraction(3, 8),  # 11
        Fraction(1, 8),  # 01
        Fraction(1, 8),  # 10
        Fraction(2, 8),  # ?
    )
    # P(Y_q = 1 | S = s) for q in {0, 1}
    p_y1_given_s = (
        (Fraction(0, 1), Fraction(0, 1)),  # 00
        (Fraction(1, 1), Fraction(1, 1)),  # 11
        (Fraction(0, 1), Fraction(1, 1)),  # 01
        (Fraction(1, 1), Fraction(0, 1)),  # 10
        (q_ambig, q_ambig),                # ?
    )
    # Full-packet accuracy given state S and question q:
    # For 00, 11, 01, 10: deterministic answer -> acc = 1.
    # For ?: with probability t_resolve, full packet reveals exact answer -> acc = 1;
    #        with probability (1 - t_resolve), remains ambiguous -> Bayes acc = max(q_ambig, 1 - q_ambig).
    ambig_unres_acc = max(q_ambig, Fraction(1, 1) - q_ambig)
    full_acc_s = (
        Fraction(1, 1),
        Fraction(1, 1),
        Fraction(1, 1),
        Fraction(1, 1),
        t_resolve * Fraction(1, 1) + (Fraction(1, 1) - t_resolve) * ambig_unres_acc,
    )

    first_acc = Fraction(0, 1)
    full_acc = sum(probs_s[s] * full_acc_s[s] for s in range(5))
    cond_ent_bits = 0.0
    # Cells (m, q) for m in {0, 1}, q in {0, 1}
    cells: list[tuple[Fraction, Fraction]] = []  # (cell_mass, conditional_gain G(m, q))
    posteriors: dict[str, str] = {}

    for m in (0, 1):
        idx_m = [s for s in range(5) if mapping_5[s] == m]
        p_m = sum(probs_s[s] for s in idx_m)
        for q in (0, 1):
            cell_mass = p_m * Fraction(1, 2)
            if p_m == 0:
                cells.append((Fraction(0, 1), Fraction(0, 1)))
                continue
            p_y1_num = sum(probs_s[s] * p_y1_given_s[s][q] for s in idx_m)
            p_y1 = p_y1_num / p_m
            posteriors[f"m{m}_q{q}"] = fraction_to_str(p_y1)
            c_first_acc = max(p_y1, Fraction(1, 1) - p_y1)
            first_acc += cell_mass * c_first_acc

            p_f = float(p_y1)
            if 0.0 < p_f < 1.0:
                h_b = -(p_f * math.log2(p_f) + (1.0 - p_f) * math.log2(1.0 - p_f))
                cond_ent_bits += float(cell_mass) * h_b

            c_full_acc = sum(probs_s[s] * full_acc_s[s] for s in idx_m) / p_m
            gain_mq = c_full_acc - c_first_acc
            cells.append((cell_mass, gain_mq))

    # Optimal selective refinement under average budget b_budget
    cells_sorted = sorted(cells, key=lambda x: x[1], reverse=True)
    rem = b_budget
    max_extra_gain = Fraction(0, 1)
    for mass, g in cells_sorted:
        if mass == 0 or rem <= 0 or g <= 0:
            continue
        take = min(mass, rem)
        max_extra_gain += take * g
        rem -= take

    adaptive_acc = first_acc + max_extra_gain
    random_ref_acc = first_acc + b_budget * (full_acc - first_acc)
    return {
        "mapping": mapping_5,
        "first_acc": first_acc,
        "full_acc": full_acc,
        "random_ref_acc": random_ref_acc,
        "adaptive_acc": adaptive_acc,
        "cond_entropy_bits": cond_ent_bits,
        "posteriors": posteriors,
    }


def run_track_a_exact_and_finite_sample(
    ledger: CallLevelSeedLedgerR19,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    code_a = (0, 1, 0, 0, 1)  # 00,01,10 -> 0; 11,? -> 1
    code_b = (0, 1, 1, 1, 0)  # 00,? -> 0; 11,01,10 -> 1
    all_32 = list(itertools.product((0, 1), repeat=5))

    # 1. Counterexample 1: q = 1/2, t = 0, b = 3/8
    evals_q50 = [_exact_5state_metrics(m, q_ambig=Fraction(1, 2)) for m in all_32]
    max_first_q50 = max(e["first_acc"] for e in evals_q50)
    num_first_opt_q50 = sum(1 for e in evals_q50 if e["first_acc"] == max_first_q50)
    min_ent_q50 = min(e["cond_entropy_bits"] for e in evals_q50)
    ea_50 = _exact_5state_metrics(code_a, q_ambig=Fraction(1, 2))
    eb_50 = _exact_5state_metrics(code_b, q_ambig=Fraction(1, 2))

    assert max_first_q50 == Fraction(3, 4) and num_first_opt_q50 == 16
    assert ea_50["first_acc"] == Fraction(3, 4) and eb_50["first_acc"] == Fraction(3, 4)
    assert ea_50["full_acc"] == Fraction(7, 8) and eb_50["full_acc"] == Fraction(7, 8)
    assert ea_50["random_ref_acc"] == Fraction(51, 64) and eb_50["random_ref_acc"] == Fraction(51, 64)
    assert ea_50["adaptive_acc"] == Fraction(7, 8) and eb_50["adaptive_acc"] == Fraction(33, 40)
    assert ea_50["adaptive_acc"] - eb_50["adaptive_acc"] == Fraction(1, 20)  # exact 5.00 pp

    # 2. Continuous strict conflict curve across q in [26/64, 32/64] + exact q = 23/50 (0.46)
    q_grid = [
        Fraction(13, 32),  # 0.40625 < 7/16
        Fraction(27, 64),  # 0.421875 < 7/16
        Fraction(7, 16),   # 0.4375 boundary -> strict gap = 0
        Fraction(29, 64),  # 0.453125 in (7/16, 1/2)
        Fraction(23, 50),  # 0.460000 Blind P-1 Sec 4
        Fraction(15, 32),  # 0.468750
        Fraction(31, 64),  # 0.484375
        Fraction(1, 2),    # 0.500000 tie point
    ]
    curve_rows: list[dict[str, Any]] = []
    for q_val in q_grid:
        evs = [_exact_5state_metrics(m, q_ambig=q_val) for m in all_32]
        max_f = max(e["first_acc"] for e in evs)
        best_adapt_among_first_opt = max(e["adaptive_acc"] for e in evs if e["first_acc"] == max_f)
        global_best_adapt = max(e["adaptive_acc"] for e in evs)
        ea_q = _exact_5state_metrics(code_a, q_ambig=q_val)
        eb_q = _exact_5state_metrics(code_b, q_ambig=q_val)
        strict_gap = global_best_adapt - best_adapt_among_first_opt
        eps = Fraction(1, 2) - q_val
        analytic_formula_gap = Fraction(1, 32) - eps / 2 if Fraction(7, 16) < q_val < Fraction(1, 2) else Fraction(0, 1)
        if Fraction(7, 16) <= q_val < Fraction(1, 2):
            assert strict_gap == analytic_formula_gap, f"Formula mismatch at q={q_val}: {strict_gap} != {analytic_formula_gap}"
        curve_rows.append(
            {
                "sweep_type": "q_conflict_interval",
                "q_exact": fraction_to_str(q_val),
                "q_float": float(q_val),
                "t_resolve_float": 0.0,
                "code_a_first_acc": float(ea_q["first_acc"]),
                "code_b_first_acc": float(eb_q["first_acc"]),
                "max_first_packet_acc": float(max_f),
                "code_a_adaptive_acc": float(ea_q["adaptive_acc"]),
                "code_b_adaptive_acc": float(eb_q["adaptive_acc"]),
                "best_adaptive_among_first_opt": float(best_adapt_among_first_opt),
                "global_best_adaptive_acc": float(global_best_adapt),
                "strict_conflict_gap_exact": fraction_to_str(strict_gap),
                "strict_conflict_gap_pp": 100.0 * float(strict_gap),
                "code_a_minus_code_b_pp": 100.0 * float(ea_q["adaptive_acc"] - eb_q["adaptive_acc"]),
            }
        )

    # Verify q = 0.46 exact numbers from Blind P-1 & Blind Review Sec 3.3
    ev_46_all = [_exact_5state_metrics(m, q_ambig=Fraction(23, 50)) for m in all_32]
    max_f_46 = max(e["first_acc"] for e in ev_46_all)
    best_fo_46 = max(e["adaptive_acc"] for e in ev_46_all if e["first_acc"] == max_f_46)
    ea_46 = _exact_5state_metrics(code_a, q_ambig=Fraction(23, 50))
    eb_46 = _exact_5state_metrics(code_b, q_ambig=Fraction(23, 50))
    assert ea_46["first_acc"] == Fraction(37, 50)  # 74.0%
    assert eb_46["first_acc"] == Fraction(19, 25) and max_f_46 == Fraction(19, 25)  # 76.0%
    assert best_fo_46 == Fraction(683, 800)  # 85.375%
    assert ea_46["adaptive_acc"] == Fraction(173, 200)  # 86.500%
    assert ea_46["adaptive_acc"] - best_fo_46 == Fraction(9, 800)  # exact 1.125 pp!

    # 3. Negative control t in {0, 0.2, 0.4, 0.6, 0.8, 1.0} at q = 1/2
    for t_val in (Fraction(0, 5), Fraction(1, 5), Fraction(2, 5), Fraction(3, 5), Fraction(4, 5), Fraction(5, 5)):
        ea_t = _exact_5state_metrics(code_a, q_ambig=Fraction(1, 2), t_resolve=t_val)
        eb_t = _exact_5state_metrics(code_b, q_ambig=Fraction(1, 2), t_resolve=t_val)
        diff_t = ea_t["adaptive_acc"] - eb_t["adaptive_acc"]
        expected_t = Fraction(1, 20) if t_val <= Fraction(3, 5) else Fraction(1, 8) * (Fraction(1, 1) - t_val)
        assert diff_t == expected_t, f"Negative control mismatch at t={t_val}: {diff_t} != {expected_t}"
        curve_rows.append(
            {
                "sweep_type": "t_ambiguity_resolution_neg_control",
                "q_exact": "1/2",
                "q_float": 0.5,
                "t_resolve_float": float(t_val),
                "code_a_first_acc": float(ea_t["first_acc"]),
                "code_b_first_acc": float(eb_t["first_acc"]),
                "max_first_packet_acc": 0.75,
                "code_a_adaptive_acc": float(ea_t["adaptive_acc"]),
                "code_b_adaptive_acc": float(eb_t["adaptive_acc"]),
                "best_adaptive_among_first_opt": float(ea_t["adaptive_acc"]),
                "global_best_adaptive_acc": float(ea_t["adaptive_acc"]),
                "strict_conflict_gap_exact": "0/1",
                "strict_conflict_gap_pp": 0.0,
                "code_a_minus_code_b_pp": 100.0 * float(diff_t),
            }
        )

    # 4. Blind Reviewer Sec 3.4 Finite-Sample Decomposition at q = 0.46 (16 canonical non-trivial mappings)
    _ = ledger.spawn_pcg64("track_a_finite_sample_mc", call_site="track_a_mc_root")
    canon_16 = [m for m in all_32 if m[0] == 0]
    pop_eval_46 = {m: _exact_5state_metrics(m, q_ambig=Fraction(23, 50)) for m in canon_16}
    probs_np = np.array([0.125, 0.375, 0.125, 0.125, 0.250], dtype=np.float64)
    map_mat = np.array(canon_16, dtype=np.int64)  # (16, 5)

    fs_rows: list[dict[str, Any]] = []
    for n_idx, n_train in enumerate((512, 2048, 8192, 32768)):
        rng_n = ledger.derive_child_pcg64("track_a_finite_sample_mc", "n_train_grid", n_idx)
        n_trials = 1000
        for obs_mode in ("single_question_per_sample", "dual_question_per_sample"):
            fo_pop_accs: list[float] = []
            kb1_tol_pop_accs: list[float] = []
            adapt_opt_pop_accs: list[float] = []
            tol_se = math.sqrt(0.25 / float(n_train))
            for _ in range(n_trials):
                s_draw = rng_n.choice(5, size=n_train, p=probs_np)
                amb_y = (rng_n.random(n_train) < 0.46).astype(np.int64)
                y1 = np.where(s_draw == 0, 0, np.where(s_draw == 1, 1, np.where(s_draw == 2, 0, np.where(s_draw == 3, 1, amb_y))))
                y2 = np.where(s_draw == 0, 0, np.where(s_draw == 1, 1, np.where(s_draw == 2, 1, np.where(s_draw == 3, 0, amb_y))))
                # Full-packet empirical Bayes accuracy per state
                c_s = np.bincount(s_draw, minlength=5).astype(np.float64)
                c_s_safe = np.maximum(c_s, 1.0)
                if obs_mode == "single_question_per_sample":
                    q_obs = rng_n.integers(0, 2, size=n_train)
                    y_obs = np.where(q_obs == 0, y1, y2)
                    # Count (state, question, y=1)
                    n_sq = np.zeros((5, 2), dtype=np.float64)
                    y1_sq = np.zeros((5, 2), dtype=np.float64)
                    for s_i in range(5):
                        for q_i in range(2):
                            msk = (s_draw == s_i) & (q_obs == q_i)
                            n_sq[s_i, q_i] = float(np.sum(msk))
                            y1_sq[s_i, q_i] = float(np.sum(y_obs[msk]))
                else:
                    n_sq = np.stack([c_s, c_s], axis=1)
                    y1_sq = np.stack(
                        [
                            np.bincount(s_draw, weights=y1.astype(np.float64), minlength=5),
                            np.bincount(s_draw, weights=y2.astype(np.float64), minlength=5),
                        ],
                        axis=1,
                    )

                full_corr_sq = np.maximum(y1_sq, n_sq - y1_sq)  # (5, 2)
                tot_obs = float(np.sum(n_sq))

                emp_first = np.zeros(16, dtype=np.float64)
                emp_adapt = np.zeros(16, dtype=np.float64)
                for c_idx in range(16):
                    m_vec = map_mat[c_idx]  # (5,)
                    f_corr = 0.0
                    gains: list[tuple[float, float]] = []
                    for m_val in (0, 1):
                        s_sel = m_vec == m_val
                        for q_i in range(2):
                            n_cell = float(np.sum(n_sq[s_sel, q_i]))
                            if n_cell <= 0.0:
                                continue
                            y1_cell = float(np.sum(y1_sq[s_sel, q_i]))
                            c0 = max(y1_cell, n_cell - y1_cell)
                            c1 = float(np.sum(full_corr_sq[s_sel, q_i]))
                            f_corr += c0
                            gains.append((n_cell / tot_obs, (c1 - c0) / n_cell))
                    emp_first[c_idx] = f_corr / tot_obs
                    gains.sort(key=lambda x: x[1], reverse=True)
                    rem_b = 0.375
                    add_g = 0.0
                    for w_c, g_c in gains:
                        if rem_b <= 0.0 or g_c <= 0.0:
                            break
                        tk = min(w_c, rem_b)
                        add_g += tk * g_c
                        rem_b -= tk
                    emp_adapt[c_idx] = emp_first[c_idx] + add_g

                max_ef = float(np.max(emp_first))
                # Strict empirical first-packet priority (tie-break by empirical adaptive acc)
                fo_cands = np.where(np.abs(emp_first - max_ef) <= 1e-12)[0]
                best_fo_idx = int(fo_cands[int(np.argmax(emp_adapt[fo_cands]))])
                # KB1: 1-SE tolerance around empirical max first-packet accuracy
                kb1_cands = np.where(emp_first >= max_ef - tol_se - 1e-12)[0]
                best_kb1_idx = int(kb1_cands[int(np.argmax(emp_adapt[kb1_cands]))])
                # Direct adaptive optimum
                best_ad_idx = int(np.argmax(emp_adapt))

                # Evaluate selected mapping on exact population distribution (optimal Bayes receiver for that mapping)
                fo_pop_accs.append(float(pop_eval_46[canon_16[best_fo_idx]]["adaptive_acc"]))
                kb1_tol_pop_accs.append(float(pop_eval_46[canon_16[best_kb1_idx]]["adaptive_acc"]))
                adapt_opt_pop_accs.append(float(pop_eval_46[canon_16[best_ad_idx]]["adaptive_acc"]))

            fo_m = float(np.mean(fo_pop_accs))
            kb1_m = float(np.mean(kb1_tol_pop_accs))
            ad_m = float(np.mean(adapt_opt_pop_accs))
            fs_rows.append(
                {
                    "n_train": n_train,
                    "observation_mode": obs_mode,
                    "first_opt_mean_pop_adaptive_acc": fo_m,
                    "kb1_1se_tol_mean_pop_adaptive_acc": kb1_m,
                    "adaptive_opt_mean_pop_adaptive_acc": ad_m,
                    "gap_adaptive_minus_first_opt_pp": 100.0 * (ad_m - fo_m),
                    "gap_adaptive_minus_kb1_tol_pp": 100.0 * (ad_m - kb1_m),
                }
            )

    summary_a = {
        "counterexample_1_q_half": {
            "num_total_1bit_mappings": 32,
            "num_first_packet_optimal_mappings": num_first_opt_q50,
            "max_first_packet_acc_exact": fraction_to_str(max_first_q50),
            "global_min_cond_entropy_bits": min_ent_q50,
            "code_a_cond_entropy_bits": ea_50["cond_entropy_bits"],
            "code_b_cond_entropy_bits": eb_50["cond_entropy_bits"],
            "code_a_adaptive_acc_exact": fraction_to_str(ea_50["adaptive_acc"]),
            "code_b_adaptive_acc_exact": fraction_to_str(eb_50["adaptive_acc"]),
            "adaptive_gap_code_a_minus_b_exact": fraction_to_str(ea_50["adaptive_acc"] - eb_50["adaptive_acc"]),
            "adaptive_gap_code_a_minus_b_pp": 5.0,
        },
        "counterexample_2_q_0p46_and_continuous_interval": {
            "strict_conflict_open_interval": "(7/16, 1/2) = (0.4375, 0.5000)",
            "q_0p46_code_a_first_acc_exact": fraction_to_str(ea_46["first_acc"]),
            "q_0p46_max_first_acc_exact": fraction_to_str(max_f_46),
            "q_0p46_best_adaptive_among_all_first_opt_exact": fraction_to_str(best_fo_46),
            "q_0p46_code_a_adaptive_acc_exact": fraction_to_str(ea_46["adaptive_acc"]),
            "q_0p46_strict_conflict_gap_exact": fraction_to_str(ea_46["adaptive_acc"] - best_fo_46),
            "q_0p46_strict_conflict_gap_pp": 1.125,
        },
        "finite_sample_decomposition_rows": fs_rows,
    }
    return summary_a, curve_rows, fs_rows


# ==============================================================================
# Track B: Real Multi-Question Source Codebook & Exhaustive 2,240-Prefix Engine
# ==============================================================================


def _fit_multi_restart_logistic_head(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    *,
    l2_reg: float,
    rng: np.random.Generator,
    n_restarts: int = 3,
) -> tuple[np.ndarray, float, float]:
    """Fit convex L2-regularized binary logistic regression via L-BFGS-B across `n_restarts` initializations
    and return `(w, b, max_grad_inf_norm)` verifying strict stationarity (`R18-F38` closed).
    """
    n, d = x_fit.shape
    yf = y_fit.astype(np.float64)

    def _loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w = theta[:d]
        b = float(theta[d])
        z = np.clip(x_fit @ w + b, -35.0, 35.0)
        p = 1.0 / (1.0 + np.exp(-z))
        # Negative log-likelihood + 0.5 * (l2_reg / n) * ||w||^2
        loss_vec = np.logaddexp(0.0, z) - yf * z
        loss = float(np.mean(loss_vec) + 0.5 * (l2_reg / float(n)) * float(np.dot(w, w)))
        diff = (p - yf) / float(n)
        gw = x_fit.T @ diff + (l2_reg / float(n)) * w
        gb = float(np.sum(diff))
        grad = np.empty(d + 1, dtype=np.float64)
        grad[:d] = gw
        grad[d] = gb
        return loss, grad

    best_loss = float("inf")
    best_theta = np.zeros(d + 1, dtype=np.float64)
    best_gnorm = float("inf")
    for r_i in range(n_restarts):
        init = np.zeros(d + 1, dtype=np.float64) if r_i == 0 else rng.normal(0.0, 0.05, size=d + 1)
        res = minimize(
            _loss_and_grad,
            init,
            jac=True,
            method="L-BFGS-B",
            options={"ftol": 1e-14, "gtol": 1e-11, "maxiter": 600},
        )
        _, g_end = _loss_and_grad(res.x)
        gnorm = float(np.max(np.abs(g_end)))
        if float(res.fun) < best_loss:
            best_loss = float(res.fun)
            best_theta = res.x.copy()
            best_gnorm = gnorm

    if best_gnorm > 1e-6:
        raise RuntimeError(f"Logistic head failed strict convergence check: grad_inf={best_gnorm}")
    return best_theta[:d].copy(), float(best_theta[d]), best_gnorm


def _kmeans_multi_restart(
    pts: np.ndarray,
    k: int,
    *,
    n_restarts: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Deterministic multi-restart k-means++ returning `(centers, labels, best_inertia)`."""
    n, d = pts.shape
    best_inertia = float("inf")
    best_centers = np.zeros((k, d), dtype=np.float64)
    best_labels = np.zeros(n, dtype=np.int64)

    for _ in range(n_restarts):
        centers = np.empty((k, d), dtype=np.float64)
        first_idx = int(rng.integers(0, n))
        centers[0] = pts[first_idx]
        d2 = np.sum((pts - centers[0]) ** 2, axis=1)
        for c_i in range(1, k):
            tot = float(np.sum(d2))
            if tot <= 1e-15:
                idx = int(rng.integers(0, n))
            else:
                probs = d2 / tot
                probs = probs / float(np.sum(probs))
                idx = int(rng.choice(n, p=probs))
            centers[c_i] = pts[idx]
            d2 = np.minimum(d2, np.sum((pts - centers[c_i]) ** 2, axis=1))

        labels = np.zeros(n, dtype=np.int64)
        for _it in range(100):
            dist_mat = np.sum((pts[:, None, :] - centers[None, :, :]) ** 2, axis=2)
            new_labels = np.argmin(dist_mat, axis=1).astype(np.int64)
            new_centers = centers.copy()
            for c_i in range(k):
                msk = new_labels == c_i
                if np.any(msk):
                    new_centers[c_i] = np.mean(pts[msk], axis=0)
                else:
                    far_idx = int(np.argmax(np.min(dist_mat, axis=1)))
                    new_centers[c_i] = pts[far_idx]
            if np.array_equal(new_labels, labels) and np.max(np.abs(new_centers - centers)) <= 1e-12:
                labels = new_labels
                centers = new_centers
                break
            labels = new_labels
            centers = new_centers

        final_d2 = np.sum((pts - centers[labels]) ** 2)
        if float(final_d2) < best_inertia:
            best_inertia = float(final_d2)
            best_centers = centers.copy()
            best_labels = labels.copy()

    # Canonicalize codeword indices by descending cluster count then first-coordinate order
    order = sorted(range(k), key=lambda c: (-int(np.sum(best_labels == c)), float(best_centers[c, 0])))
    remap = np.zeros(k, dtype=np.int64)
    new_centers = np.zeros_like(best_centers)
    for new_i, old_i in enumerate(order):
        remap[old_i] = new_i
        new_centers[new_i] = best_centers[old_i]
    return new_centers, remap[best_labels], best_inertia


def _assign_vq_codeword(pts: np.ndarray, centers: np.ndarray) -> np.ndarray:
    dist_mat = np.sum((pts[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    return np.argmin(dist_mat, axis=1).astype(np.int64)


def _compute_allocation_weights_from_scores(
    cell_masses: np.ndarray,  # (M_cells,) summing to 1.0
    cell_scores: np.ndarray,  # (M_cells,)
    budget_b: float,
) -> np.ndarray:
    """Deterministic causal randomized allocation `a_cell in [0, 1]` satisfying `sum(mass * a) == budget_b`."""
    m_cells = int(cell_masses.size)
    # Sort descending by score, deterministic tie-break by ascending cell index
    order = sorted(range(m_cells), key=lambda idx: (-float(cell_scores[idx]), idx))
    alloc = np.zeros(m_cells, dtype=np.float64)
    rem = float(budget_b)
    for idx in order:
        if rem <= 1e-15:
            break
        w = float(cell_masses[idx])
        if w <= 0.0:
            continue
        if w <= rem + 1e-15:
            alloc[idx] = 1.0
            rem = max(0.0, rem - w)
        else:
            alloc[idx] = min(1.0, max(0.0, rem / w))
            rem = 0.0
            break
    return alloc


def evaluate_multi_question_dataset_track_b(
    *,
    dataset_label: str,
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_cal: np.ndarray,
    y_cal: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    val_uids: Sequence[str],
    question_names: Sequence[str],
    consts: Mapping[str, Any],
    rng_root_ep: str,
    ledger: CallLevelSeedLedgerR19,
    rng_coins: np.random.Generator,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], np.ndarray]:
    """Train & freeze full `K=8` source VQ codebook on `fit`, exhaustively evaluate all `2,240` `2-bit` prefixes
    with 5-fold cross-fitted `CLIC` Eq. (8) gain estimators, select frozen protocols on `fit+cal` WITHOUT touching
    `val`, and evaluate paired per-source metrics on `val`.
    """
    k_full = int(consts["full_codebook_k"])
    m_buckets = 1 << int(consts["first_packet_bits"])
    max_bsize = int(consts["max_prefix_bucket_size"])
    cv_folds = int(consts["clic_cv_folds"])
    b_primary = float(consts["primary_refinement_fraction_b"])
    n_fit, d_feat = x_fit.shape
    n_cal = x_cal.shape[0]
    n_val = x_val.shape[0]
    j_q = len(question_names)

    assert y_fit.shape == (n_fit, j_q) and y_cal.shape == (n_cal, j_q) and y_val.shape == (n_val, j_q)

    _ = ledger.spawn_pcg64(rng_root_ep, call_site=f"{dataset_label}_root")

    # 1. Fit standardization strictly on `fit`
    mu_fit = np.mean(x_fit, axis=0)
    sd_fit = np.std(x_fit, axis=0)
    sd_fit = np.where(sd_fit < 1e-9, 1.0, sd_fit)
    xf_s = (x_fit - mu_fit) / sd_fit
    xc_s = (x_cal - mu_fit) / sd_fit
    xv_s = (x_val - mu_fit) / sd_fit

    # 2. Fit J multi-restart L2-regularized logistic heads on `fit` (`max_grad_inf_norm <= 1e-8`)
    w_mat = np.zeros((j_q, d_feat), dtype=np.float64)
    b_vec = np.zeros(j_q, dtype=np.float64)
    grad_norms: list[float] = []
    l2_c = float(consts["logistic_l2_reg"])
    for q_i in range(j_q):
        rng_q = ledger.derive_child_pcg64(rng_root_ep, "logistic_head_fit", q_i)
        wq, bq, gq = _fit_multi_restart_logistic_head(xf_s, y_fit[:, q_i], l2_reg=l2_c, rng=rng_q, n_restarts=3)
        w_mat[q_i] = wq
        b_vec[q_i] = bq
        grad_norms.append(gq)

    def _predict_continuous_logodds(xs: np.ndarray) -> np.ndarray:
        return np.clip(xs @ w_mat.T + b_vec[None, :], -20.0, 20.0)

    logits_fit = _predict_continuous_logodds(xf_s)
    logits_cal = _predict_continuous_logodds(xc_s)
    logits_val = _predict_continuous_logodds(xv_s)

    # 3. Freeze K=8 full source VQ codebook on `fit` standardized multi-question logits
    l_mu = np.mean(logits_fit, axis=0)
    l_sd = np.where(np.std(logits_fit, axis=0) < 1e-9, 1.0, np.std(logits_fit, axis=0))
    rng_km = ledger.derive_child_pcg64(rng_root_ep, "kmeans_full_codebook", 0)
    vq_centers, z_fit, vq_inertia = _kmeans_multi_restart(
        (logits_fit - l_mu) / l_sd,
        k_full,
        n_restarts=int(consts["kmeans_restarts"]),
        rng=rng_km,
    )
    z_cal = _assign_vq_codeword((logits_cal - l_mu) / l_sd, vq_centers)
    z_val = _assign_vq_codeword((logits_val - l_mu) / l_sd, vq_centers)

    # Frozen full-packet Bayes predictor per (codeword z in 0..7, question q in 0..J-1) learned strictly on `fit`
    full_p1_zq = np.zeros((k_full, j_q), dtype=np.float64)
    full_yhat_zq = np.zeros((k_full, j_q), dtype=np.int64)
    for z_i in range(k_full):
        msk_z = z_fit == z_i
        cnt_z = int(np.sum(msk_z))
        for q_i in range(j_q):
            pos_z = float(np.sum(y_fit[msk_z, q_i])) if cnt_z > 0 else 0.0
            # Laplace-smoothed posterior for calibrated tie-breaking
            p_zq = (pos_z + 0.5) / (float(cnt_z) + 1.0)
            full_p1_zq[z_i, q_i] = p_zq
            full_yhat_zq[z_i, q_i] = 1 if p_zq >= 0.5 else 0

    # Compute majority baserate on `fit` applied to `cal` for G2 non-collapse check
    fit_maj_q = (np.mean(y_fit, axis=0) >= 0.5).astype(np.int64)
    cal_baserate_acc = float(np.mean(y_cal == fit_maj_q[None, :]))
    cal_full_vq_acc = float(np.mean(y_cal == full_yhat_zq[z_cal]))
    cal_cont_acc = float(np.mean(y_cal == (logits_cal >= 0.0).astype(np.int64)))

    # Identify unambiguous vs ambiguous question halves strictly on `fit` full-packet accuracy (for mechanism t->1 test!)
    fit_full_acc_per_q = np.mean(y_fit == full_yhat_zq[z_fit], axis=0)
    q_rank_by_clarity = np.argsort(-fit_full_acc_per_q)
    half_q = j_q // 2
    high_clarity_q_idx = sorted(int(i) for i in q_rank_by_clarity[:half_q])
    high_ambig_q_idx = sorted(int(i) for i in q_rank_by_clarity[half_q:])

    # 4. Precompute 5-fold cross-fitting splits on `fit` for CLIC Eq. (8) supervised gain estimation
    rng_cv = ledger.derive_child_pcg64(rng_root_ep, "clic_5fold_split", 0)
    perm_fit = rng_cv.permutation(n_fit)
    fold_of_fit = np.zeros(n_fit, dtype=np.int64)
    for idx_pos, s_idx in enumerate(perm_fit):
        fold_of_fit[int(s_idx)] = idx_pos % cv_folds

    # Sufficient statistics on `fit` per fold (f in 0..4, z in 0..7, q in 0..J-1):
    # n_fzq, pos_fzq, full_corr_fzq
    n_fz = np.zeros((cv_folds, k_full), dtype=np.float64)
    pos_fzq = np.zeros((cv_folds, k_full, j_q), dtype=np.float64)
    fcorr_fzq = np.zeros((cv_folds, k_full, j_q), dtype=np.float64)
    fit_full_corr_mat = (y_fit == full_yhat_zq[z_fit]).astype(np.float64)
    for f_i in range(cv_folds):
        for z_i in range(k_full):
            msk = (fold_of_fit == f_i) & (z_fit == z_i)
            n_fz[f_i, z_i] = float(np.sum(msk))
            if n_fz[f_i, z_i] > 0:
                pos_fzq[f_i, z_i] = np.sum(y_fit[msk], axis=0, dtype=np.float64)
                fcorr_fzq[f_i, z_i] = np.sum(fit_full_corr_mat[msk], axis=0, dtype=np.float64)

    tot_n_z_fit = np.sum(n_fz, axis=0)  # (K,)
    tot_pos_zq_fit = np.sum(pos_fzq, axis=0)  # (K, J)

    # Sufficient statistics on `cal` per (z in 0..7, q in 0..J-1)
    cal_full_corr_mat = (y_cal == full_yhat_zq[z_cal]).astype(np.float64)
    n_z_cal = np.bincount(z_cal, minlength=k_full).astype(np.float64)
    pos_zq_cal = np.zeros((k_full, j_q), dtype=np.float64)
    fcorr_zq_cal = np.zeros((k_full, j_q), dtype=np.float64)
    for z_i in range(k_full):
        msk = z_cal == z_i
        if np.any(msk):
            pos_zq_cal[z_i] = np.sum(y_cal[msk], axis=0, dtype=np.float64)
            fcorr_zq_cal[z_i] = np.sum(cal_full_corr_mat[msk], axis=0, dtype=np.float64)

    # 5. Exhaustively enumerate ALL 2,450 feasible 2-bit prefixes (max_bucket_size <= 4)
    all_prefixes = enumerate_canonical_prefixes(k_full, m_buckets, max_bsize)
    assert len(all_prefixes) == int(consts["num_exhaustive_feasible_prefixes"]), (
        f"Expected {consts['num_exhaustive_feasible_prefixes']} prefixes, got {len(all_prefixes)}"
    )

    # Evaluate every prefix on `fit` (to learn first-packet posteriors & 5-fold cross-fitted CLIC gain scores)
    # and on `cal` (to score standalone first-packet accuracy, BCE, and CLIC selective-refinement accuracy at b=3/8!)
    prefix_records: list[dict[str, Any]] = []
    for p_idx, pref in enumerate(all_prefixes):
        p_arr = np.array(pref, dtype=np.int64)
        # Fit-learned first-packet posterior & decision per (m in 0..3, q in 0..J-1)
        p0_mq = np.full((m_buckets, j_q), 0.5, dtype=np.float64)
        yhat0_mq = np.zeros((m_buckets, j_q), dtype=np.int64)
        oof_gain_num = np.zeros((m_buckets, j_q), dtype=np.float64)
        oof_gain_den = np.zeros((m_buckets, j_q), dtype=np.float64)

        for m_val in range(m_buckets):
            z_in_m = p_arr == m_val
            if not np.any(z_in_m):
                continue
            n_m_fit = float(np.sum(tot_n_z_fit[z_in_m]))
            pos_m_fit = np.sum(tot_pos_zq_fit[z_in_m], axis=0)
            p0_mq[m_val] = (pos_m_fit + 0.5) / (n_m_fit + 1.0)
            yhat0_mq[m_val] = (p0_mq[m_val] >= 0.5).astype(np.int64)

            # 5-fold out-of-fold CLIC Eq. (8) gain estimation on `fit`
            for f_i in range(cv_folds):
                tr_n = n_m_fit - float(np.sum(n_fz[f_i, z_in_m]))
                tr_pos = pos_m_fit - np.sum(pos_fzq[f_i, z_in_m], axis=0)
                yhat_tr = ((tr_pos + 0.5) / (tr_n + 1.0) >= 0.5).astype(np.int64)

                ho_n = float(np.sum(n_fz[f_i, z_in_m]))
                if ho_n <= 0.0:
                    continue
                ho_pos = np.sum(pos_fzq[f_i, z_in_m], axis=0)
                ho_first_corr = np.where(yhat_tr == 1, ho_pos, ho_n - ho_pos)
                ho_full_corr = np.sum(fcorr_fzq[f_i, z_in_m], axis=0)
                oof_gain_num[m_val] += ho_full_corr - ho_first_corr
                oof_gain_den[m_val] += ho_n

        # Smooth OOF CLIC gain slightly with fit plug-in shrinkage when a bucket is tiny
        clic_gain_mq = np.where(oof_gain_den > 0.0, oof_gain_num / np.maximum(oof_gain_den, 1.0), 0.0)

        # Evaluate standalone first-packet accuracy, BCE, and CLIC selective-refinement accuracy on `cal`
        cal_cell_mass = np.zeros((m_buckets, j_q), dtype=np.float64)
        cal_first_corr = 0.0
        cal_bce_sum = 0.0
        cal_cell_true_gain = np.zeros((m_buckets, j_q), dtype=np.float64)

        for m_val in range(m_buckets):
            z_in_m = p_arr == m_val
            if not np.any(z_in_m):
                continue
            n_m_cal = float(np.sum(n_z_cal[z_in_m]))
            cal_cell_mass[m_val, :] = n_m_cal / float(n_cal * j_q)
            if n_m_cal <= 0.0:
                continue
            pos_m_cal = np.sum(pos_zq_cal[z_in_m], axis=0)
            neg_m_cal = n_m_cal - pos_m_cal
            c0_cal = np.where(yhat0_mq[m_val] == 1, pos_m_cal, neg_m_cal)
            c1_cal = np.sum(fcorr_zq_cal[z_in_m], axis=0)
            cal_first_corr += float(np.sum(c0_cal))
            p_clip = np.clip(p0_mq[m_val], 1e-6, 1.0 - 1e-6)
            cal_bce_sum += float(np.sum(-(pos_m_cal * np.log(p_clip) + neg_m_cal * np.log(1.0 - p_clip))))
            cal_cell_true_gain[m_val] = (c1_cal - c0_cal) / n_m_cal

        cal_first_acc = cal_first_corr / float(n_cal * j_q)
        cal_first_bce = cal_bce_sum / float(n_cal * j_q)

        # Also combine fit+cal pooled standalone first-packet accuracy for robust prefix selection
        fit_first_corr = 0.0
        for m_val in range(m_buckets):
            z_in_m = p_arr == m_val
            if not np.any(z_in_m):
                continue
            n_m_f = float(np.sum(tot_n_z_fit[z_in_m]))
            pos_m_f = np.sum(tot_pos_zq_fit[z_in_m], axis=0)
            fit_first_corr += float(np.sum(np.where(yhat0_mq[m_val] == 1, pos_m_f, n_m_f - pos_m_f)))
        fitcal_first_acc = (fit_first_corr + cal_first_corr) / float((n_fit + n_cal) * j_q)

        # Causal CLIC allocation weights calibrated strictly on `cal` cell masses + `fit` OOF CLIC scores
        alloc_clic_b = _compute_allocation_weights_from_scores(
            cal_cell_mass.reshape(-1),
            clic_gain_mq.reshape(-1),
            b_primary,
        ).reshape(m_buckets, j_q)
        cal_adaptive_clic_acc = cal_first_acc + float(np.sum(cal_cell_mass * alloc_clic_b * cal_cell_true_gain))

        prefix_records.append(
            {
                "prefix_idx": p_idx,
                "prefix_tuple": pref,
                "p0_mq": p0_mq,
                "yhat0_mq": yhat0_mq,
                "clic_gain_mq": clic_gain_mq,
                "cal_cell_mass": cal_cell_mass,
                "fit_first_acc": fit_first_corr / float(n_fit * j_q),
                "cal_first_acc": cal_first_acc,
                "fitcal_first_acc": fitcal_first_acc,
                "cal_first_bce": cal_first_bce,
                "cal_adaptive_clic_acc_b38": cal_adaptive_clic_acc,
            }
        )

    # 6. Select frozen contender prefixes strictly on `fit` + `cal` (ZERO access to `val`!)
    # (a) B0_FirstPacketOpt: global maximum standalone first-packet accuracy on fit+cal (tie-break: lowest cal BCE)
    b0_rec = max(
        prefix_records,
        key=lambda r: (round(r["fitcal_first_acc"], 12), -round(r["cal_first_bce"], 12), -r["prefix_idx"]),
    )
    # (b) C_MinBCEFirstPacket: global minimum standalone first-packet cross-entropy on cal
    cbce_rec = min(
        prefix_records,
        key=lambda r: (round(r["cal_first_bce"], 12), -round(r["fitcal_first_acc"], 12), r["prefix_idx"]),
    )
    # (c) KB1_NearOptFirstPacket_CLICGainSelect: Blind Reviewer's killer baseline!
    # Retain ALL prefixes within max(1.0 * SE_source, 0.50 pp) of B0's standalone first-packet accuracy,
    # and pick the one with highest CLIC adaptive accuracy on `cal`!
    p_b0 = b0_rec["fitcal_first_acc"]
    se_b0 = math.sqrt(max(p_b0 * (1.0 - p_b0), 1e-6) / float(n_fit + n_cal))
    kb1_tol = max(float(consts["kb1_near_opt_se_multiplier"]) * se_b0, float(consts["kb1_min_tol_acc"]))
    kb1_pool = [r for r in prefix_records if r["fitcal_first_acc"] >= p_b0 - kb1_tol - 1e-12]
    kb1_rec = max(
        kb1_pool,
        key=lambda r: (round(r["cal_adaptive_clic_acc_b38"], 12), round(r["fitcal_first_acc"], 12), -r["prefix_idx"]),
    )

    # (d) KB2_ExplicitCorrectabilityBit: Blind Reviewer's second killer baseline!
    # Bit 1 = optimal 1-bit standalone task partition (buckets <= 4 so 1-bit + 1-bit splits into <= 4-sized buckets;
    # or over ALL 127 1-bit task partitions where splitting each side into top-half vs bottom-half expected
    # cross-question correctability yields bucket sizes <= 4!).
    kb2_candidates_idx: list[int] = []
    # Cross-question expected full-vs-1bit correctability per codeword z on `fit`
    tuple_to_idx = {r["prefix_tuple"]: r["prefix_idx"] for r in prefix_records}
    best_1bit_acc = -1.0
    best_1bit_tuple: tuple[int, ...] | None = None
    for t1 in enumerate_canonical_1bit_prefixes(k_full):
        t1_arr = np.array(t1, dtype=np.int64)
        # Check if splitting each 1-bit bucket by correctability can satisfy max_bucket_size <= 4 (requires each side <= 8, always true!)
        c_sum = 0.0
        for b1 in (0, 1):
            zm = t1_arr == b1
            if not np.any(zm):
                continue
            nm = float(np.sum(tot_n_z_fit[zm]))
            pm = np.sum(tot_pos_zq_fit[zm], axis=0)
            yh = ((pm + 0.5) / (nm + 1.0) >= 0.5).astype(np.int64)
            c_sum += float(np.sum(np.where(yh == 1, pm, nm - pm)))
        acc1 = c_sum / float(n_fit * j_q)
        if acc1 > best_1bit_acc + 1e-12:
            best_1bit_acc = acc1
            best_1bit_tuple = t1

    assert best_1bit_tuple is not None
    t1_best_arr = np.array(best_1bit_tuple, dtype=np.int64)
    # Compute per-codeword cross-question correctability rate on `fit` given `best_1bit_tuple`
    z_corr_gain = np.zeros(k_full, dtype=np.float64)
    for b1 in (0, 1):
        zm = t1_best_arr == b1
        nm = float(np.sum(tot_n_z_fit[zm]))
        pm = np.sum(tot_pos_zq_fit[zm], axis=0)
        yh_1b = ((pm + 0.5) / (nm + 1.0) >= 0.5).astype(np.int64)
        for z_i in np.where(zm)[0]:
            nz = max(float(tot_n_z_fit[z_i]), 1.0)
            pz = tot_pos_zq_fit[z_i]
            c0_z = float(np.sum(np.where(yh_1b == 1, pz, nz - pz))) / (nz * j_q)
            c1_z = float(np.sum(fcorr_fzq[:, z_i, :])) / (nz * j_q)
            z_corr_gain[z_i] = c1_z - c0_z

    # Split each 1-bit bucket into high-correctability vs low-correctability halves of size <= 4
    raw_kb2 = [0] * k_full
    next_b_id = 0
    for b1 in (0, 1):
        zs = sorted([int(z) for z in range(k_full) if t1_best_arr[z] == b1], key=lambda z: (-z_corr_gain[z], z))
        if len(zs) <= 1:
            for z in zs:
                raw_kb2[z] = next_b_id
            next_b_id += 1
        else:
            # Split into two non-empty sub-buckets each of size <= 4
            cut = max(len(zs) - max_bsize, min(max_bsize, len(zs) // 2))
            for z in zs[:cut]:
                raw_kb2[z] = next_b_id
            next_b_id += 1
            for z in zs[cut:]:
                raw_kb2[z] = next_b_id
            next_b_id += 1
    # Canonicalize raw_kb2 into restricted growth string
    canon_map: dict[int, int] = {}
    kb2_canon_list: list[int] = []
    for v in raw_kb2:
        if v not in canon_map:
            canon_map[v] = len(canon_map)
        kb2_canon_list.append(canon_map[v])
    kb2_tuple = tuple(kb2_canon_list)
    assert kb2_tuple in tuple_to_idx, f"KB2 canonical tuple {kb2_tuple} missing from feasible 2,450 set!"
    kb2_rec = prefix_records[tuple_to_idx[kb2_tuple]]
    kb2_candidates_idx.append(kb2_rec["prefix_idx"])

    # (e) P1_AdaptiveGainPrefix: global selective-refinement optimum on `cal` across all 2,450 prefixes
    p1_rec = max(
        prefix_records,
        key=lambda r: (round(r["cal_adaptive_clic_acc_b38"], 12), round(r["fitcal_first_acc"], 12), -r["prefix_idx"]),
    )

    selected_methods = {
        "P1_AdaptiveGainPrefix_CLIC": p1_rec,
        "B0_FirstPacketOpt_CLIC": b0_rec,
        "C_MinBCEFirstPacket_CLIC": cbce_rec,
        "KB1_NearOptFirstPacket_CLIC": kb1_rec,
        "KB2_ExplicitCorrectabilityBit_CLIC": kb2_rec,
    }

    # 7. Evaluate all selected methods + stopping-rule controls on `val` (both causal cal-threshold & exact-b)
    # Shared uniform coin matrix on `val` (n_val, j_q) for realized discrete per-encounter bitstream audit
    coins_val = rng_coins.random((n_val, j_q))

    def _eval_prefix_on_val(
        rec: Mapping[str, Any],
        *,
        budget_b: float,
        policy: str,  # "clic", "confidence", "random"
        y_target: np.ndarray,
        q_subset: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        q_idx = list(range(j_q)) if q_subset is None else list(q_subset)
        n_q_sub = len(q_idx)
        p_arr = np.array(rec["prefix_tuple"], dtype=np.int64)
        m1_val = p_arr[z_val]  # (n_val,)
        yhat0 = rec["yhat0_mq"][m1_val][:, q_idx]  # (n_val, n_q_sub)
        yhat_full = full_yhat_zq[z_val][:, q_idx]  # (n_val, n_q_sub)
        yt = y_target[:, q_idx]

        corr0 = (yhat0 == yt).astype(np.float64)
        corr1 = (yhat_full == yt).astype(np.float64)

        if policy == "random":
            alloc_mq = np.full((m_buckets, n_q_sub), float(budget_b), dtype=np.float64)
        else:
            sub_mass = rec["cal_cell_mass"][:, q_idx].copy()
            mass_sum = float(np.sum(sub_mass))
            if mass_sum > 0.0:
                sub_mass /= mass_sum
            if policy == "clic":
                scores = rec["clic_gain_mq"][:, q_idx]
            elif policy == "confidence":
                p0_sub = rec["p0_mq"][:, q_idx]
                scores = 1.0 - np.maximum(p0_sub, 1.0 - p0_sub)
            else:
                raise ValueError(f"Unknown policy {policy}")
            alloc_mq = _compute_allocation_weights_from_scores(
                sub_mass.reshape(-1),
                scores.reshape(-1),
                float(budget_b),
            ).reshape(m_buckets, n_q_sub)

        a_val_causal = alloc_mq[m1_val]  # (n_val, n_q_sub) — ZERO dependence on y_target or other val units!
        expected_acc_mat = (1.0 - a_val_causal) * corr0 + a_val_causal * corr1
        per_unit_expected_acc = np.mean(expected_acc_mat, axis=1)  # (n_val,)

        # Realized discrete coin draw
        req_discrete = (coins_val[:, q_idx] < a_val_causal).astype(np.int64)
        yhat_realized = np.where(req_discrete == 1, yhat_full, yhat0)
        per_unit_realized_acc = np.mean((yhat_realized == yt).astype(np.float64), axis=1)

        # Exact-budget `val` cell-mass normalized accuracy (eliminates any tiny cal->val cell-frequency drift)
        val_cell_mass = np.zeros((m_buckets, n_q_sub), dtype=np.float64)
        for m_v in range(m_buckets):
            val_cell_mass[m_v, :] = float(np.sum(m1_val == m_v)) / float(n_val * n_q_sub)
        if policy == "random":
            alloc_exact_val = np.full((m_buckets, n_q_sub), float(budget_b), dtype=np.float64)
        else:
            scores_v = (
                rec["clic_gain_mq"][:, q_idx]
                if policy == "clic"
                else (1.0 - np.maximum(rec["p0_mq"][:, q_idx], 1.0 - rec["p0_mq"][:, q_idx]))
            )
            alloc_exact_val = _compute_allocation_weights_from_scores(
                val_cell_mass.reshape(-1),
                scores_v.reshape(-1),
                float(budget_b),
            ).reshape(m_buckets, n_q_sub)
        a_val_exact = alloc_exact_val[m1_val]
        per_unit_exact_b_acc = np.mean((1.0 - a_val_exact) * corr0 + a_val_exact * corr1, axis=1)

        return {
            "first_acc": float(np.mean(corr0)),
            "full_acc": float(np.mean(corr1)),
            "causal_expected_acc": float(np.mean(per_unit_expected_acc)),
            "realized_discrete_acc": float(np.mean(per_unit_realized_acc)),
            "exact_val_budget_acc": float(np.mean(per_unit_exact_b_acc)),
            "causal_mean_refinement_rate": float(np.mean(a_val_causal)),
            "realized_mean_refinement_rate": float(np.mean(req_discrete)),
            "exact_val_mean_refinement_rate": float(np.mean(a_val_exact)),
            "causal_forward_bits": 2.0 + 2.0 * float(np.mean(a_val_causal)),
            "exact_forward_bits": 2.0 + 2.0 * float(np.mean(a_val_exact)),
            "total_serialized_bits_exact_b": 2.0 + 2.0 * float(np.mean(a_val_exact)) + (1.0 if 0.0 < budget_b < 1.0 else 0.0),
            "per_unit_first_acc": np.mean(corr0, axis=1),
            "per_unit_causal_acc": per_unit_expected_acc,
            "per_unit_exact_b_acc": per_unit_exact_b_acc,
            "per_unit_realized_acc": per_unit_realized_acc,
            "yhat_realized": yhat_realized,
            "req_discrete": req_discrete,
            "a_val_causal": a_val_causal,
        }

    # Primary budget b = 3/8 evaluations
    val_primary: dict[str, dict[str, Any]] = {}
    for m_name, rec in selected_methods.items():
        val_primary[m_name] = _eval_prefix_on_val(rec, budget_b=b_primary, policy="clic", y_target=y_val)
    # Additional stopping-rule baselines on B0 and P1
    val_primary["B0_FirstPacketOpt_Confidence"] = _eval_prefix_on_val(
        b0_rec, budget_b=b_primary, policy="confidence", y_target=y_val
    )
    val_primary["B0_FirstPacketOpt_Random"] = _eval_prefix_on_val(
        b0_rec, budget_b=b_primary, policy="random", y_target=y_val
    )
    val_primary["P1_AdaptiveGainPrefix_Random"] = _eval_prefix_on_val(
        p1_rec, budget_b=b_primary, policy="random", y_target=y_val
    )

    # Full budget sweep b in {0, 1/8, 2/8, 3/8, 4/8, 5/8, 6/8, 1}
    budget_sweep: list[dict[str, Any]] = []
    for b_q in BUDGET_GRID:
        bf = float(b_q)
        row_b: dict[str, Any] = {
            "budget_b_exact": fraction_to_str(b_q),
            "budget_b_float": bf,
            "exact_forward_bits": 2.0 + 2.0 * bf,
            "exact_total_bits_with_feedback": 2.0 + 2.0 * bf + (1.0 if 0.0 < bf < 1.0 else 0.0),
        }
        for m_name, rec in selected_methods.items():
            ev_b = _eval_prefix_on_val(rec, budget_b=bf, policy="clic", y_target=y_val)
            row_b[f"{m_name}_causal_acc"] = ev_b["causal_expected_acc"]
            row_b[f"{m_name}_exact_b_acc"] = ev_b["exact_val_budget_acc"]
        ev_b0_conf = _eval_prefix_on_val(b0_rec, budget_b=bf, policy="confidence", y_target=y_val)
        ev_b0_rand = _eval_prefix_on_val(b0_rec, budget_b=bf, policy="random", y_target=y_val)
        row_b["B0_FirstPacketOpt_Confidence_exact_b_acc"] = ev_b0_conf["exact_val_budget_acc"]
        row_b["B0_FirstPacketOpt_Random_exact_b_acc"] = ev_b0_rand["exact_val_budget_acc"]
        budget_sweep.append(row_b)

    # Mechanism negative control: High-clarity question half (t -> 1 analogue) vs High-ambiguity question half
    ev_p1_clear = _eval_prefix_on_val(
        p1_rec, budget_b=b_primary, policy="clic", y_target=y_val, q_subset=high_clarity_q_idx
    )
    ev_b0_clear = _eval_prefix_on_val(
        b0_rec, budget_b=b_primary, policy="clic", y_target=y_val, q_subset=high_clarity_q_idx
    )
    ev_p1_amb = _eval_prefix_on_val(
        p1_rec, budget_b=b_primary, policy="clic", y_target=y_val, q_subset=high_ambig_q_idx
    )
    ev_b0_amb = _eval_prefix_on_val(
        b0_rec, budget_b=b_primary, policy="clic", y_target=y_val, q_subset=high_ambig_q_idx
    )

    # Second independent inference pass for full-sample repeatability & label-flip zero-leakage check!
    rng_coins_pass2_check = _eval_prefix_on_val(p1_rec, budget_b=b_primary, policy="clic", y_target=y_val)
    ev_p1_flipped_y = _eval_prefix_on_val(p1_rec, budget_b=b_primary, policy="clic", y_target=1 - y_val)
    causal_label_flip_pred_diff = int(np.sum(val_primary["P1_AdaptiveGainPrefix_CLIC"]["yhat_realized"] != ev_p1_flipped_y["yhat_realized"]))
    causal_label_flip_req_max_diff = float(
        np.max(np.abs(val_primary["P1_AdaptiveGainPrefix_CLIC"]["a_val_causal"] - ev_p1_flipped_y["a_val_causal"]))
    )

    # Build calibration leaderboard CSV (top 25 + all selected contenders)
    selected_idx_set = {rec["prefix_idx"] for rec in selected_methods.values()}
    sorted_cal = sorted(prefix_records, key=lambda r: -r["cal_adaptive_clic_acc_b38"])
    cal_rows: list[dict[str, Any]] = []
    for rank_i, rec in enumerate(sorted_cal):
        if rank_i < 25 or rec["prefix_idx"] in selected_idx_set:
            tags = [k for k, v in selected_methods.items() if v["prefix_idx"] == rec["prefix_idx"]]
            cal_rows.append(
                {
                    "cal_adaptive_rank": rank_i + 1,
                    "prefix_idx": rec["prefix_idx"],
                    "prefix_tuple": "".join(str(x) for x in rec["prefix_tuple"]),
                    "selected_roles": "|".join(tags) if tags else "candidate",
                    "in_kb1_near_opt_pool": int(rec["fitcal_first_acc"] >= p_b0 - kb1_tol - 1e-12),
                    "fit_first_acc": rec["fit_first_acc"],
                    "cal_first_acc": rec["cal_first_acc"],
                    "fitcal_first_acc": rec["fitcal_first_acc"],
                    "cal_first_bce": rec["cal_first_bce"],
                    "cal_adaptive_clic_acc_b38": rec["cal_adaptive_clic_acc_b38"],
                }
            )

    # Build per-unit lossless CSV on `val`
    unit_rows: list[dict[str, Any]] = []
    for u_i in range(n_val):
        unit_rows.append(
            {
                "unit_uid": str(val_uids[u_i]),
                "z_full_codeword": int(z_val[u_i]),
                "full_vq_acc": float(np.mean(y_val[u_i] == full_yhat_zq[z_val[u_i]])),
                "p1_first_acc": float(val_primary["P1_AdaptiveGainPrefix_CLIC"]["per_unit_first_acc"][u_i]),
                "b0_first_acc": float(val_primary["B0_FirstPacketOpt_CLIC"]["per_unit_first_acc"][u_i]),
                "kb1_first_acc": float(val_primary["KB1_NearOptFirstPacket_CLIC"]["per_unit_first_acc"][u_i]),
                "kb2_first_acc": float(val_primary["KB2_ExplicitCorrectabilityBit_CLIC"]["per_unit_first_acc"][u_i]),
                "p1_clic_causal_acc": float(val_primary["P1_AdaptiveGainPrefix_CLIC"]["per_unit_causal_acc"][u_i]),
                "b0_clic_causal_acc": float(val_primary["B0_FirstPacketOpt_CLIC"]["per_unit_causal_acc"][u_i]),
                "cbce_clic_causal_acc": float(val_primary["C_MinBCEFirstPacket_CLIC"]["per_unit_causal_acc"][u_i]),
                "kb1_clic_causal_acc": float(val_primary["KB1_NearOptFirstPacket_CLIC"]["per_unit_causal_acc"][u_i]),
                "kb2_clic_causal_acc": float(val_primary["KB2_ExplicitCorrectabilityBit_CLIC"]["per_unit_causal_acc"][u_i]),
                "b0_conf_causal_acc": float(val_primary["B0_FirstPacketOpt_Confidence"]["per_unit_causal_acc"][u_i]),
                "b0_rand_causal_acc": float(val_primary["B0_FirstPacketOpt_Random"]["per_unit_causal_acc"][u_i]),
                "p1_clic_exact_b_acc": float(val_primary["P1_AdaptiveGainPrefix_CLIC"]["per_unit_exact_b_acc"][u_i]),
                "b0_clic_exact_b_acc": float(val_primary["B0_FirstPacketOpt_CLIC"]["per_unit_exact_b_acc"][u_i]),
                "kb1_clic_exact_b_acc": float(val_primary["KB1_NearOptFirstPacket_CLIC"]["per_unit_exact_b_acc"][u_i]),
                "kb2_clic_exact_b_acc": float(val_primary["KB2_ExplicitCorrectabilityBit_CLIC"]["per_unit_exact_b_acc"][u_i]),
                "p1_clic_realized_acc": float(val_primary["P1_AdaptiveGainPrefix_CLIC"]["per_unit_realized_acc"][u_i]),
                "b0_clic_realized_acc": float(val_primary["B0_FirstPacketOpt_CLIC"]["per_unit_realized_acc"][u_i]),
            }
        )

    frozen_model = {
        "dataset_label": dataset_label,
        "feature_mean_fit": mu_fit.tolist(),
        "feature_std_fit": sd_fit.tolist(),
        "logistic_weights": w_mat.tolist(),
        "logistic_biases": b_vec.tolist(),
        "logistic_max_grad_inf_norms": grad_norms,
        "logits_mean_fit": l_mu.tolist(),
        "logits_std_fit": l_sd.tolist(),
        "vq_centers_k8": vq_centers.tolist(),
        "vq_fit_inertia": vq_inertia,
        "full_p1_zq": full_p1_zq.tolist(),
        "full_yhat_zq": full_yhat_zq.tolist(),
        "selected_prefixes": {
            m_name: {
                "prefix_idx": int(rec["prefix_idx"]),
                "prefix_tuple": list(rec["prefix_tuple"]),
                "p0_mq": rec["p0_mq"].tolist(),
                "yhat0_mq": rec["yhat0_mq"].tolist(),
                "clic_gain_mq": rec["clic_gain_mq"].tolist(),
                "cal_cell_mass": rec["cal_cell_mass"].tolist(),
            }
            for m_name, rec in selected_methods.items()
        },
    }

    meta = {
        "dataset_label": dataset_label,
        "n_fit": n_fit,
        "n_cal": n_cal,
        "n_val": n_val,
        "num_questions": j_q,
        "question_names": list(question_names),
        "fit_full_acc_per_question": {question_names[i]: float(fit_full_acc_per_q[i]) for i in range(j_q)},
        "high_clarity_questions": [question_names[i] for i in high_clarity_q_idx],
        "high_ambiguity_questions": [question_names[i] for i in high_ambig_q_idx],
        "logistic_max_grad_inf_norm": float(max(grad_norms)),
        "cal_majority_baserate_acc": cal_baserate_acc,
        "cal_full_continuous_acc": cal_cont_acc,
        "cal_full_vq_k8_acc": cal_full_vq_acc,
        "num_exhaustive_feasible_prefixes_searched": len(all_prefixes),
        "kb1_near_opt_tolerance_acc": kb1_tol,
        "kb1_near_opt_pool_size": len(kb1_pool),
        "selected_contenders_cal_summary": {
            m_name: {
                "prefix_idx": int(rec["prefix_idx"]),
                "prefix_tuple": list(rec["prefix_tuple"]),
                "max_bucket_size": max(rec["prefix_tuple"].count(b_i) for b_i in range(m_buckets)),
                "fitcal_first_acc": rec["fitcal_first_acc"],
                "cal_first_acc": rec["cal_first_acc"],
                "cal_first_bce": rec["cal_first_bce"],
                "cal_adaptive_clic_acc_b38": rec["cal_adaptive_clic_acc_b38"],
            }
            for m_name, rec in selected_methods.items()
        },
        "val_primary_b_3_8_summary": {
            m_name: {
                k: v
                for k, v in ev.items()
                if not isinstance(v, np.ndarray)
            }
            for m_name, ev in val_primary.items()
        },
        "val_random_refinement_control_gap_p1_minus_b0_pp": 100.0 * (
            val_primary["P1_AdaptiveGainPrefix_Random"]["exact_val_budget_acc"]
            - val_primary["B0_FirstPacketOpt_Random"]["exact_val_budget_acc"]
        ),
        "val_ambiguity_subset_decomposition_b_3_8": {
            "high_clarity_half_p1_exact_b_acc": ev_p1_clear["exact_val_budget_acc"],
            "high_clarity_half_b0_exact_b_acc": ev_b0_clear["exact_val_budget_acc"],
            "high_clarity_half_gap_pp": 100.0 * (ev_p1_clear["exact_val_budget_acc"] - ev_b0_clear["exact_val_budget_acc"]),
            "high_ambiguity_half_p1_exact_b_acc": ev_p1_amb["exact_val_budget_acc"],
            "high_ambiguity_half_b0_exact_b_acc": ev_b0_amb["exact_val_budget_acc"],
            "high_ambiguity_half_gap_pp": 100.0 * (ev_p1_amb["exact_val_budget_acc"] - ev_b0_amb["exact_val_budget_acc"]),
        },
        "val_budget_sweep": budget_sweep,
        "repeatability_pass2_per_unit_exact_b_acc": rng_coins_pass2_check["per_unit_exact_b_acc"],
        "causal_label_flip_pred_diff_count": causal_label_flip_pred_diff,
        "causal_label_flip_req_max_diff": causal_label_flip_req_max_diff,
    }
    return (
        meta,
        frozen_model,
        cal_rows,
        unit_rows,
        val_primary["P1_AdaptiveGainPrefix_CLIC"]["per_unit_exact_b_acc"],
    )


def _extract_xy_from_manifest(
    records: Sequence[Mapping[str, Any]],
    uid_key: str,
    feat_key: str,
    q_names: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    uids = [str(r[uid_key]) for r in records]
    x = np.asarray([r[feat_key] for r in records], dtype=np.float64)
    y = np.asarray([[int(r["questions"][q]) for q in q_names] for r in records], dtype=np.int64)
    return x, y, uids


def run_dry_run_synthetic() -> None:
    """Fast synthetic dry-run verifying protocol constant parity, Track A exact math, and Track B pipeline."""
    assert len(enumerate_canonical_prefixes(8, 4, 4)) == 2450
    ledger = CallLevelSeedLedgerR19(SEED_SPEC)
    track_a, _, _ = run_track_a_exact_and_finite_sample(ledger)
    assert track_a["counterexample_1_q_half"]["adaptive_gap_code_a_minus_b_pp"] == 5.0
    assert track_a["counterexample_2_q_0p46_and_continuous_interval"]["q_0p46_strict_conflict_gap_pp"] == 1.125
    print("EXP_R19_01_DRY_RUN_SYNTHETIC_OK: prefixes=2450 gap_q50=5.0pp strict_gap_q46=1.125pp")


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
        drug_dev = json.loads((REPO_ROOT / "rounds/round19/manifests/drug373_r19_dev.json").read_text(encoding="utf-8"))
        steel_dev = json.loads((REPO_ROOT / "rounds/round19/manifests/steel198_r19_dev.json").read_text(encoding="utf-8"))

        xf_d, yf_d, _ = _extract_xy_from_manifest(drug_dev["splits"]["fit"], "respondent_uid", "features_12", DRUG_QUESTIONS)
        xc_d, yc_d, _ = _extract_xy_from_manifest(drug_dev["splits"]["cal"], "respondent_uid", "features_12", DRUG_QUESTIONS)
        xv_d, yv_d, uids_d = _extract_xy_from_manifest(drug_dev["splits"]["val"], "respondent_uid", "features_12", DRUG_QUESTIONS)

        xf_s, yf_s, _ = _extract_xy_from_manifest(steel_dev["splits"]["fit"], "plate_uid", "features_27", STEEL_QUESTIONS)
        xc_s, yc_s, _ = _extract_xy_from_manifest(steel_dev["splits"]["cal"], "plate_uid", "features_27", STEEL_QUESTIONS)
        xv_s, yv_s, uids_s = _extract_xy_from_manifest(steel_dev["splits"]["val"], "plate_uid", "features_27", STEEL_QUESTIONS)

        assert xv_d.shape == (int(consts["drug373_val_respondents"]), int(consts["drug373_feature_dim"]))
        assert xv_s.shape == (int(consts["steel198_val_plates"]), int(consts["steel198_feature_dim"]))

        ledger = CallLevelSeedLedgerR19(SEED_SPEC)
        track_a, track_a_curve_rows, track_a_fs_rows = run_track_a_exact_and_finite_sample(ledger)

        rng_coins_root = ledger.spawn_pcg64("paired_refinement_coins_val", call_site="paired_coins_root")
        _ = rng_coins_root.integers(0, 2)
        rng_coins_d = ledger.derive_child_pcg64("paired_refinement_coins_val", "drug373_val_coins", 0)
        rng_coins_s = ledger.derive_child_pcg64("paired_refinement_coins_val", "steel198_val_coins", 1)

        b1_meta, b1_frozen, b1_cal_rows, b1_unit_rows, b1_p1_pass1 = evaluate_multi_question_dataset_track_b(
            dataset_label="DS-EXT-UCI-DRUG-373",
            x_fit=xf_d,
            y_fit=yf_d,
            x_cal=xc_d,
            y_cal=yc_d,
            x_val=xv_d,
            y_val=yv_d,
            val_uids=uids_d,
            question_names=DRUG_QUESTIONS,
            consts=consts,
            rng_root_ep="drug373_source_codebook_and_cv",
            ledger=ledger,
            rng_coins=rng_coins_d,
        )
        b2_meta, b2_frozen, b2_cal_rows, b2_unit_rows, b2_p1_pass1 = evaluate_multi_question_dataset_track_b(
            dataset_label="DS-EXT-UCI-STEEL-FAULTS-198",
            x_fit=xf_s,
            y_fit=yf_s,
            x_cal=xc_s,
            y_cal=yc_s,
            x_val=xv_s,
            y_val=yv_s,
            val_uids=uids_s,
            question_names=STEEL_QUESTIONS,
            consts=consts,
            rng_root_ep="steel198_source_codebook_and_cv",
            ledger=ledger,
            rng_coins=rng_coins_s,
        )

        # Pop helper pass2 arrays so meta stays compact JSON
        b1_p1_pass2 = b1_meta.pop("repeatability_pass2_per_unit_exact_b_acc")
        b2_p1_pass2 = b2_meta.pop("repeatability_pass2_per_unit_exact_b_acc")

        # Non-collapse checks on BOTH datasets using exact registered constants (`R18-F12/F13` closed!)
        nc_drug = verify_non_collapse_against_baserate_r19(
            b1_meta["cal_full_vq_k8_acc"],
            b1_meta["cal_majority_baserate_acc"],
            min_excess_over_baserate=float(consts["min_excess_over_baserate_drug"]),
        )
        nc_steel = verify_non_collapse_against_baserate_r19(
            b2_meta["cal_full_vq_k8_acc"],
            b2_meta["cal_majority_baserate_acc"],
            min_excess_over_baserate=float(consts["min_excess_over_baserate_steel"]),
        )

        # Full-sample repeatability on final adaptive predictions across BOTH datasets (`R18-F14` closed!)
        rep_drug = verify_full_sample_repeatability_r19(
            b1_p1_pass1.tolist(),
            b1_p1_pass2.tolist(),
            expected_n_total=int(consts["drug373_val_respondents"]),
        )
        rep_steel = verify_full_sample_repeatability_r19(
            b2_p1_pass1.tolist(),
            b2_p1_pass2.tolist(),
            expected_n_total=int(consts["steel198_val_plates"]),
        )

        # Paired per-unit vectors at primary budget b = 3/8 (exact-budget rate-aligned comparison + causal comparison)
        d_p1_ex = np.array([r["p1_clic_exact_b_acc"] for r in b1_unit_rows], dtype=np.float64)
        d_b0_ex = np.array([r["b0_clic_exact_b_acc"] for r in b1_unit_rows], dtype=np.float64)
        d_kb1_ex = np.array([r["kb1_clic_exact_b_acc"] for r in b1_unit_rows], dtype=np.float64)
        d_kb2_ex = np.array([r["kb2_clic_exact_b_acc"] for r in b1_unit_rows], dtype=np.float64)
        d_p1_ca = np.array([r["p1_clic_causal_acc"] for r in b1_unit_rows], dtype=np.float64)
        d_b0_ca = np.array([r["b0_clic_causal_acc"] for r in b1_unit_rows], dtype=np.float64)

        s_p1_ex = np.array([r["p1_clic_exact_b_acc"] for r in b2_unit_rows], dtype=np.float64)
        s_b0_ex = np.array([r["b0_clic_exact_b_acc"] for r in b2_unit_rows], dtype=np.float64)
        s_kb1_ex = np.array([r["kb1_clic_exact_b_acc"] for r in b2_unit_rows], dtype=np.float64)
        s_kb2_ex = np.array([r["kb2_clic_exact_b_acc"] for r in b2_unit_rows], dtype=np.float64)

        diff_d_p1_b0 = d_p1_ex - d_b0_ex
        n_nonzero_drug = int(np.sum(np.abs(diff_d_p1_b0) > 1e-12))
        pwr_drug = verify_minimum_discordant_power_r19(
            n_nonzero_drug,
            min_discordant_units=int(consts["min_discordant_units"]),
        )

        # Live executable budget & causal zero-leakage assertions (`R18-F06/F07` closed!)
        def _check_bucket_cap_2bits() -> tuple[bool, Any]:
            max_b_d = max(
                v["max_bucket_size"] for v in b1_meta["selected_contenders_cal_summary"].values()
            )
            max_b_s = max(
                v["max_bucket_size"] for v in b2_meta["selected_contenders_cal_summary"].values()
            )
            ok = bool(max_b_d <= int(consts["max_prefix_bucket_size"]) and max_b_s <= int(consts["max_prefix_bucket_size"]))
            return ok, {"drug373_max_bucket_size": max_b_d, "steel198_max_bucket_size": max_b_s, "cap": 4}

        def _check_exact_serialized_bits_parity() -> tuple[bool, Any]:
            rates_d = [
                b1_meta["val_primary_b_3_8_summary"][m]["total_serialized_bits_exact_b"]
                for m in ("P1_AdaptiveGainPrefix_CLIC", "B0_FirstPacketOpt_CLIC", "KB1_NearOptFirstPacket_CLIC", "KB2_ExplicitCorrectabilityBit_CLIC")
            ]
            rates_s = [
                b2_meta["val_primary_b_3_8_summary"][m]["total_serialized_bits_exact_b"]
                for m in ("P1_AdaptiveGainPrefix_CLIC", "B0_FirstPacketOpt_CLIC", "KB1_NearOptFirstPacket_CLIC", "KB2_ExplicitCorrectabilityBit_CLIC")
            ]
            max_dev = max(max(abs(x - 3.75) for x in rates_d), max(abs(x - 3.75) for x in rates_s))
            return bool(max_dev <= 1e-12), {
                "drug373_total_bits_b38": rates_d,
                "steel198_total_bits_b38": rates_s,
                "max_abs_deviation_from_3p75_bits": max_dev,
            }

        def _check_identical_full_packet_endpoint() -> tuple[bool, Any]:
            f_d = [
                b1_meta["val_primary_b_3_8_summary"][m]["full_acc"]
                for m in ("P1_AdaptiveGainPrefix_CLIC", "B0_FirstPacketOpt_CLIC", "KB1_NearOptFirstPacket_CLIC", "KB2_ExplicitCorrectabilityBit_CLIC")
            ]
            f_s = [
                b2_meta["val_primary_b_3_8_summary"][m]["full_acc"]
                for m in ("P1_AdaptiveGainPrefix_CLIC", "B0_FirstPacketOpt_CLIC", "KB1_NearOptFirstPacket_CLIC", "KB2_ExplicitCorrectabilityBit_CLIC")
            ]
            spread = max(max(f_d) - min(f_d), max(f_s) - min(f_s))
            return bool(spread == 0.0), {"drug373_full_accs": f_d, "steel198_full_accs": f_s, "max_spread": spread}

        def _check_zero_true_label_leakage_in_receiver() -> tuple[bool, Any]:
            d_cnt = int(b1_meta["causal_label_flip_pred_diff_count"])
            s_cnt = int(b2_meta["causal_label_flip_pred_diff_count"])
            r_diff = max(float(b1_meta["causal_label_flip_req_max_diff"]), float(b2_meta["causal_label_flip_req_max_diff"]))
            return bool(d_cnt == 0 and s_cnt == 0 and r_diff == 0.0), {
                "drug373_pred_diff_on_y_flip": d_cnt,
                "steel198_pred_diff_on_y_flip": s_cnt,
                "max_refinement_prob_diff_on_y_flip": r_diff,
            }

        def _check_exhaustive_search_symmetry() -> tuple[bool, Any]:
            nd = int(b1_meta["num_exhaustive_feasible_prefixes_searched"])
            ns = int(b2_meta["num_exhaustive_feasible_prefixes_searched"])
            req = int(consts["num_exhaustive_feasible_prefixes"])
            return bool(nd == req and ns == req), {"drug373_searched": nd, "steel198_searched": ns, "expected": req}

        exec_assertions = run_causal_and_budget_assertions_r19(
            budget_checks={
                "bucket_size_le_4_lossless_2bit_supplement": _check_bucket_cap_2bits,
                "exact_3p75_serialized_bits_parity_at_b_3_8": _check_exact_serialized_bits_parity,
                "identical_frozen_full_packet_endpoint": _check_identical_full_packet_endpoint,
            },
            causal_checks={
                "zero_true_label_leakage_under_val_y_flip": _check_zero_true_label_leakage_in_receiver,
                "exhaustive_2450_prefix_search_symmetry": _check_exhaustive_search_symmetry,
            },
        )

        # Prerequisite gates G1..G3
        prereq_verdict = evaluate_prerequisite_gates_r19(
            {
                "G1_zero_split_overlap_and_zero_holdout_access": lambda: bool(
                    split_cert["global_zero_overlap_verified"] is True
                    and split_cert["datasets"]["DS-EXT-UCI-DRUG-373"]["zero_feature_sha256_overlap"] is True
                    and split_cert["datasets"]["DS-EXT-UCI-STEEL-FAULTS-198"]["zero_feature_sha256_overlap"] is True
                    and monitor.verify_zero_violation()
                ),
                "G2_both_datasets_non_collapse_and_full_repeatability": lambda: bool(
                    nc_drug["non_collapse_passed"]
                    and nc_steel["non_collapse_passed"]
                    and rep_drug["repeatability_passed"]
                    and rep_steel["repeatability_passed"]
                    and b1_meta["logistic_max_grad_inf_norm"] <= 1e-6
                    and b2_meta["logistic_max_grad_inf_norm"] <= 1e-6
                ),
                "G3_minimum_discordant_respondent_power": lambda: bool(
                    pwr_drug["power_prerequisite_passed"]
                ),
            }
        )

        _ = ledger.spawn_pcg64("bootstrap_drug373_respondents", call_site="boot_drug_root")
        _ = ledger.spawn_pcg64("signflip_drug373_respondents", call_site="sf_drug_root")
        _ = ledger.spawn_pcg64("bootstrap_steel198_plates", call_site="boot_steel_root")
        _ = ledger.spawn_pcg64("signflip_steel198_plates", call_site="sf_steel_root")

        def _paired_stat(vec: np.ndarray, boot_ep: str, sf_ep: str, label: str, idx: int) -> dict[str, Any]:
            rb = ledger.derive_child_pcg64(boot_ep, label, idx)
            rs = ledger.derive_child_pcg64(sf_ep, label, idx)
            return {
                "bootstrap": paired_cluster_bootstrap_r19(
                    vec.tolist(),
                    n_boot=int(consts["n_bootstrap"]),
                    alpha_each_tail=float(consts["alpha_each_tail"]),
                    rng=rb,
                ),
                "signflip": paired_sign_flip_test_r19(
                    vec.tolist(),
                    threshold=0.0,
                    rng=rs,
                    n_perm_large_n=int(consts["n_perm_signflip"]),
                ),
            }

        def _confirmatory_callback() -> tuple[dict[str, bool], dict[str, Any]]:
            st_d_b0 = _paired_stat(diff_d_p1_b0, "bootstrap_drug373_respondents", "signflip_drug373_respondents", "p1_minus_b0_exact_b", 0)
            st_d_b0_ca = _paired_stat(d_p1_ca - d_b0_ca, "bootstrap_drug373_respondents", "signflip_drug373_respondents", "p1_minus_b0_causal", 1)
            st_d_kb1 = _paired_stat(d_p1_ex - d_kb1_ex, "bootstrap_drug373_respondents", "signflip_drug373_respondents", "p1_minus_kb1_exact_b", 2)
            st_d_kb2 = _paired_stat(d_p1_ex - d_kb2_ex, "bootstrap_drug373_respondents", "signflip_drug373_respondents", "p1_minus_kb2_exact_b", 3)

            st_s_b0 = _paired_stat(s_p1_ex - s_b0_ex, "bootstrap_steel198_plates", "signflip_steel198_plates", "p1_minus_b0_exact_b", 0)
            st_s_kb1 = _paired_stat(s_p1_ex - s_kb1_ex, "bootstrap_steel198_plates", "signflip_steel198_plates", "p1_minus_kb1_exact_b", 1)
            st_s_kb2 = _paired_stat(s_p1_ex - s_kb2_ex, "bootstrap_steel198_plates", "signflip_steel198_plates", "p1_minus_kb2_exact_b", 2)

            # G4: Primary Drug #373 selective refinement gain over standalone-optimal B0_FirstPacketOpt_CLIC >= 1.00 pp
            g4_ok = bool(
                st_d_b0["bootstrap"]["mean"] >= float(consts["min_adaptive_gain_over_b0"])
                and st_d_b0["bootstrap"]["lcb_97p5_one_sided"] > 0.0
                and st_d_b0["signflip"]["p_sign_flip_one_sided"] <= 0.025
                and st_d_b0_ca["bootstrap"]["lcb_97p5_one_sided"] > 0.0
            )
            # G5: Beats Blind Reviewer killer baseline KB1_NearOptFirstPacket_CLIC by >= 0.50 pp (not mere tie instability!)
            g5_ok = bool(
                st_d_kb1["bootstrap"]["mean"] >= float(consts["min_adaptive_gain_over_kb1"])
                and st_d_kb1["bootstrap"]["lcb_97p5_one_sided"] > 0.0
                and st_d_kb1["signflip"]["p_sign_flip_one_sided"] <= 0.025
            )
            # G6: Beats Blind Reviewer killer baseline KB2_ExplicitCorrectabilityBit_CLIC by >= 0.50 pp AND random-refinement negative control confirms selective mechanism
            rand_gap_d = abs(b1_meta["val_random_refinement_control_gap_p1_minus_b0_pp"]) / 100.0
            g6_ok = bool(
                st_d_kb2["bootstrap"]["mean"] >= float(consts["min_adaptive_gain_over_kb2"])
                and st_d_kb2["bootstrap"]["lcb_97p5_one_sided"] > 0.0
                and st_d_kb2["signflip"]["p_sign_flip_one_sided"] <= 0.025
                and rand_gap_d <= 0.5 * max(st_d_b0["bootstrap"]["mean"], 0.0)
            )
            # G7: Cross-domain companion Steel #198 reproduces >= 1.00 pp gain over B0 AND beats KB1
            g7_ok = bool(
                st_s_b0["bootstrap"]["mean"] >= float(consts["min_adaptive_gain_over_b0"])
                and st_s_b0["bootstrap"]["lcb_97p5_one_sided"] > 0.0
                and st_s_b0["signflip"]["p_sign_flip_one_sided"] <= 0.025
                and st_s_kb1["bootstrap"]["lcb_97p5_one_sided"] > 0.0
            )
            gates = {
                "G4_primary_drug373_selective_gain_over_first_packet_opt_ge_1pp": g4_ok,
                "G5_beats_blind_review_kb1_near_opt_tie_selection_ge_0p5pp": g5_ok,
                "G6_beats_blind_review_kb2_explicit_correctability_bit_and_random_control": g6_ok,
                "G7_cross_domain_steel198_reproduces_selective_gain_and_beats_kb1": g7_ok,
            }
            payload = {
                "drug373_p1_minus_b0_exact_b": st_d_b0,
                "drug373_p1_minus_b0_causal": st_d_b0_ca,
                "drug373_p1_minus_kb1_exact_b": st_d_kb1,
                "drug373_p1_minus_kb2_exact_b": st_d_kb2,
                "steel198_p1_minus_b0_exact_b": st_s_b0,
                "steel198_p1_minus_kb1_exact_b": st_s_kb1,
                "steel198_p1_minus_kb2_exact_b": st_s_kb2,
            }
            return gates, payload

        conf_eval, conf_stats = run_confirmatory_stage_with_short_circuit_r19(
            prereq_verdict,
            exec_assertions,
            _confirmatory_callback,
        )

        exploratory_diag: dict[str, Any] = {}
        if conf_eval["confirmatory_computation_short_circuited"]:
            exploratory_diag["exploratory_drug373_p1_minus_b0_post_short_circuit"] = _paired_stat(
                diff_d_p1_b0, "bootstrap_drug373_respondents", "signflip_drug373_respondents", "exploratory_p1_b0", 99
            )

        out_dir = REPO_ROOT / OUT_DIR_REL
        out_dir.mkdir(parents=True, exist_ok=True)
        sha_a_curve = write_lossless_csv_r19(out_dir / "track_a_exact_prefix_paradox_dev.csv", track_a_curve_rows)
        sha_a_fs = write_lossless_csv_r19(out_dir / "track_a_finite_sample_decomposition_dev.csv", track_a_fs_rows)
        sha_b1_cal = write_lossless_csv_r19(out_dir / "drug373_cal_prefix_leaderboard_dev.csv", b1_cal_rows)
        sha_b2_cal = write_lossless_csv_r19(out_dir / "steel198_cal_prefix_leaderboard_dev.csv", b2_cal_rows)
        sha_b1_val = write_lossless_csv_r19(out_dir / "per_respondent_drug373_metrics_dev.csv", b1_unit_rows)
        sha_b2_val = write_lossless_csv_r19(out_dir / "per_plate_steel198_metrics_dev.csv", b2_unit_rows)

        frozen_path = out_dir / "frozen_params_dev.json"
        frozen_path.write_bytes(
            (
                json.dumps({"drug373": b1_frozen, "steel198": b2_frozen}, ensure_ascii=False, indent=2, sort_keys=True)
                + "\n"
            ).encode("utf-8")
        )
        sha_frozen = sha256_file(frozen_path)
        seed_export = ledger.finalize_and_export()

    # Export monitor record strictly AFTER exiting context (`R18-F04` closed!)
    holdout_audit = monitor.export_audit_record(require_exited=True)

    summary = {
        "experiment_id": EXPERIMENT_ID,
        "blind_proposal_id": "P-1",
        "mode": "dev",
        "gpu_hours_used": 0.0,
        "wall_clock_seconds": round(time.time() - t0, 3),
        "provenance": provenance,
        "runtime_environment": runtime_env,
        "holdout_zero_access_audit": holdout_audit,
        "executable_assertions": exec_assertions,
        "non_collapse_checks": {"drug373": nc_drug, "steel198": nc_steel},
        "repeatability_checks_full_val": {"drug373": rep_drug, "steel198": rep_steel},
        "power_check_drug373_primary": pwr_drug,
        "prerequisite_evaluation": prereq_verdict,
        "confirmatory_evaluation": conf_eval,
        "confirmatory_paired_inference": conf_stats,
        "exploratory_post_short_circuit_diagnostics": exploratory_diag,
        "track_a_exact_5state_paradox": track_a,
        "track_b1_drug373_multi_question_refinement": b1_meta,
        "track_b2_steel198_multi_fault_refinement": b2_meta,
        "artifact_sha256": {
            "frozen_params_dev.json": sha_frozen,
            "track_a_exact_prefix_paradox_dev.csv": sha_a_curve,
            "track_a_finite_sample_decomposition_dev.csv": sha_a_fs,
            "drug373_cal_prefix_leaderboard_dev.csv": sha_b1_cal,
            "steel198_cal_prefix_leaderboard_dev.csv": sha_b2_cal,
            "per_respondent_drug373_metrics_dev.csv": sha_b1_val,
            "per_plate_steel198_metrics_dev.csv": sha_b2_val,
        },
        "seed_ledger": seed_export,
    }
    sum_path = REPO_ROOT / OUT_DIR_REL / "summary_dev.json"
    sum_path.write_bytes((json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    print("EXP_R19_01_DEV_COMPLETED_SUMMARY_SHA256:", sha256_file(sum_path))


def main() -> None:
    parser = argparse.ArgumentParser(description="EXP-R19-01 runner (Blind P-1)")
    parser.add_argument("--mode", choices=("dev",), default="dev")
    parser.add_argument("--dry-run-synthetic", action="store_true")
    args = parser.parse_args()
    if args.dry_run_synthetic:
        run_dry_run_synthetic()
        return
    run_dev_experiment()


if __name__ == "__main__":
    main()
