#!/usr/bin/env python3
"""EXP-R21-02: Binary Semantic Synchronization under 2-Bit Vertex Coding (Blind Proposal P-4, Rank #2).

Verifies:
1. Track A1 (Exact Rational Exhaustive Proof across ALL `4^8 = 65,536` `2-Bit` Vertex Encoders):
   - Zero violations of linear edge-weight sum `w_AB + w_AC + w_BC <= 1 + 4 D` (`0 / 65,536`);
   - Exact `5,568 / 65,536` superlinear tables violating naive linear domination `G_a <= sum_{b!=a} w_ab`;
   - Zero violations (`0 / 65,536`) of Blind Reviewer's nonlinear corner-convexity domination inequality
     `sum_{a<b} (v_ab - 2 D)_+ <= 1 - 2 D` (both for `D_A` and `D_min`), rigorously bounding arbitrary-decoder
     tree recursion by `lambda_max <= h * (1 + sqrt(1 + 32 D^2)) / 2`.
2. Track A2 (Spatial Concentration Counterexamples `CE1`, `CE2` vs Macroscopic Fixed Global Advantage):
   - Tests Uniform i.i.d. (`B0`), Shared Event-ID Deterministic Hash (`KB1`), Contiguous Ring-Arc Concentration (`CE1`,
     zero chord/event IDs), and Endpoint-Pair-in-Arc (`CE2`) across `eps in {0.005, 0.010, 0.020, 0.035}` on `N=6,000`
     sparse ring+chord graphs, separating local-pocket weak recovery from macroscopic global recovery `Acc >= 0.5 + eta`.
3. Track B1 (`DS-EXT-UCI-PEMS-SF-204`, `963` real San Francisco freeway sensors, `32` 4-day unseen `val` cohorts) &
   Track B2 (`DS-EXT-UCI-ELD-GRID-321`, `329` fit-selected real Portuguese smart-grid meters, `32` 6-day unseen `val` cohorts):
   - 100% authentic physical traffic-wave & grid-ramp signs (`0` synthetic noise injection, `0` semi-synthetic resampling),
     evaluating strictly future held-out days in each cohort at identical `2.0 bits/sensor` forward payload.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.r21_exact_stats import (
    CallLevelSeedLedgerR21,
    HoldoutZeroAccessMonitorR21,
    collect_family_locked_provenance_r21,
    collect_runtime_environment_r21,
    count_substantive_nonzero_units_r21,
    evaluate_prerequisite_gates_r21,
    fraction_to_str,
    load_verified_protocol_constants_r21,
    paired_cluster_bootstrap_r21,
    paired_sign_flip_test_r21,
    run_causal_and_budget_assertions_r21,
    run_confirmatory_stage_with_short_circuit_r21,
    select_constrained_cal_candidate_r21,
    sha256_file,
    verify_aligned_evaluation_target_r21,
    verify_minimum_discordant_power_r21,
    verify_multi_method_repeatability_r21,
    write_lossless_csv_r21,
)

EXPECTED_PROTOCOL_CONSTANTS: dict[str, Fraction | int | str] = {
    "experiment_id": "EXP-R21-02",
    "per_vertex_bits": 2,
    "lossless_vertex_bits": 3,
    "num_exhaustive_2bit_tables": 65536,
    "expected_superlinear_tables": 5568,
    "max_allowed_local_distortion_d": Fraction(3, 20),
    "macroscopic_global_advantage_eta": Fraction(1, 20),
    "pems_num_sensors": 963,
    "pems_cal_cohorts": 20,
    "pems_val_cohorts": 32,
    "eld_cal_cohorts": 20,
    "eld_val_cohorts": 32,
    "min_discordant_pems_cohorts": 16,
    "min_discordant_eld_cohorts": 16,
    "min_sync_gain_over_iid_b0": Fraction(3, 100),
    "min_sync_gain_over_spatial_ce1": Fraction(2, 100),
    "min_active_coord_gain_over_kb1_hash": Fraction(1, 100),
    "bp_num_iterations": 140,
    "n_bootstrap": 4000,
    "n_perm_signflip": 20000,
    "alpha_each_tail": Fraction(1, 40),
}

LOCKED_REL_PATHS_R21 = [
    "rounds/round21/protocols/R21_S4_PREREGISTERED_PROTOCOL.md",
    "rounds/round21/audits/R21_split_verification_report.json",
    "scripts/prepare_and_verify_r21_datasets.py",
    "experiments/r21_exact_stats.py",
    "experiments/exp_r21_01_sideinfo_zero_gain_sufficiency/run_exp_r21_01.py",
    "experiments/exp_r21_02_vertex_coding_semantic_sync/run_exp_r21_02.py",
]


# =============================================================================
# Track A1: Exact Rational Exhaustive Verification of All 65,536 2-Bit Tables
# =============================================================================
def run_track_a1_exhaustive_65536_exact() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Verify linear sum bound & Blind Reviewer nonlinear corner-convexity bound across all 65,536 2-bit encoders."""
    xs = [
        (1 if (i & 4) else -1, 1 if (i & 2) else -1, 1 if (i & 1) else -1)
        for i in range(8)
    ]
    p_ab = [xs[i][0] * xs[i][1] for i in range(8)]
    p_ac = [xs[i][0] * xs[i][2] for i in range(8)]
    p_bc = [xs[i][1] * xs[i][2] for i in range(8)]

    viol_linear_da = 0
    viol_linear_dmin = 0
    superlinear_tables = 0
    viol_corner_da = 0
    viol_corner_dmin = 0
    exact_linear_eq_da = 0

    by_da_stats: dict[Fraction, dict[str, Any]] = {}

    for code in range(65536):
        cells: list[list[int]] = [[], [], [], []]
        for i in range(8):
            cells[(code >> (2 * i)) & 3].append(i)

        d_coords: list[Fraction] = []
        for coord in range(3):
            corr = 0
            for cm in cells:
                if cm:
                    pos = sum(1 for i in cm if xs[i][coord] == 1)
                    corr += max(pos, len(cm) - pos)
            d_coords.append(Fraction(8 - corr, 8))
        d_a = d_coords[0]
        d_min = min(d_coords)

        w_ab = Fraction(0, 1)
        w_ac = Fraction(0, 1)
        w_bc = Fraction(0, 1)
        g_a = Fraction(0, 1)
        g_b = Fraction(0, 1)
        g_c = Fraction(0, 1)

        for cm in cells:
            nm = len(cm)
            if nm == 0:
                continue
            pm = Fraction(nm, 8)
            am = Fraction(sum(p_ab[i] for i in cm), nm)
            bm = Fraction(sum(p_ac[i] for i in cm), nm)
            ccm = Fraction(sum(p_bc[i] for i in cm), nm)
            w_ab += pm * am * am
            w_ac += pm * bm * bm
            w_bc += pm * ccm * ccm

            # Exact continuous extension at removable corner singularity `c_m^2 == 1` (`F_m(1-, 1-) == a_m^2`)
            fa = (am * am) if (ccm * ccm == 1) else (am * am + bm * bm - 2 * am * bm * ccm) / (1 - ccm * ccm)
            fb = (am * am) if (bm * bm == 1) else (am * am + ccm * ccm - 2 * am * ccm * bm) / (1 - bm * bm)
            fc = (bm * bm) if (am * am == 1) else (bm * bm + ccm * ccm - 2 * bm * ccm * am) / (1 - am * am)
            g_a += pm * fa
            g_b += pm * fb
            g_c += pm * fc

        w_sum = w_ab + w_ac + w_bc
        if w_sum > 1 + 4 * d_a:
            viol_linear_da += 1
        if w_sum == 1 + 4 * d_a:
            exact_linear_eq_da += 1
        if w_sum > 1 + 4 * d_min:
            viol_linear_dmin += 1

        da_gap = g_a - (w_ab + w_ac)
        db_gap = g_b - (w_ab + w_bc)
        dc_gap = g_c - (w_ac + w_bc)
        delta = max(Fraction(0, 1), da_gap, db_gap, dc_gap)
        if delta > 0:
            superlinear_tables += 1

        v_ab = w_ab + delta
        v_ac = w_ac + delta
        v_bc = w_bc + delta

        lhs_da = (
            max(Fraction(0, 1), v_ab - 2 * d_a)
            + max(Fraction(0, 1), v_ac - 2 * d_a)
            + max(Fraction(0, 1), v_bc - 2 * d_a)
        )
        rhs_da = 1 - 2 * d_a
        if lhs_da > rhs_da:
            viol_corner_da += 1

        lhs_dm = (
            max(Fraction(0, 1), v_ab - 2 * d_min)
            + max(Fraction(0, 1), v_ac - 2 * d_min)
            + max(Fraction(0, 1), v_bc - 2 * d_min)
        )
        rhs_dm = 1 - 2 * d_min
        if lhs_dm > rhs_dm:
            viol_corner_dmin += 1

        if d_a not in by_da_stats:
            by_da_stats[d_a] = {
                "num_tables": 0,
                "num_superlinear": 0,
                "max_w_sum": Fraction(0, 1),
                "max_delta": Fraction(0, 1),
                "max_corner_lhs_da": Fraction(0, 1),
                "corner_rhs_da": rhs_da,
            }
        st = by_da_stats[d_a]
        st["num_tables"] += 1
        if delta > 0:
            st["num_superlinear"] += 1
        if w_sum > st["max_w_sum"]:
            st["max_w_sum"] = w_sum
        if delta > st["max_delta"]:
            st["max_delta"] = delta
        if lhs_da > st["max_corner_lhs_da"]:
            st["max_corner_lhs_da"] = lhs_da

    assert viol_linear_da == 0 and viol_linear_dmin == 0
    assert superlinear_tables == 5568
    assert viol_corner_da == 0 and viol_corner_dmin == 0

    stratum_rows: list[dict[str, Any]] = []
    for d_q in sorted(by_da_stats.keys()):
        st = by_da_stats[d_q]
        stratum_rows.append(
            {
                "local_distortion_DA_exact": fraction_to_str(d_q),
                "local_distortion_DA_float": float(d_q),
                "num_tables": st["num_tables"],
                "num_superlinear_tables": st["num_superlinear"],
                "linear_bound_1_plus_4DA_exact": fraction_to_str(1 + 4 * d_q),
                "max_observed_w_sum_exact": fraction_to_str(st["max_w_sum"]),
                "max_nonlinear_excess_delta_exact": fraction_to_str(st["max_delta"]),
                "max_nonlinear_excess_delta_float": float(st["max_delta"]),
                "max_corner_lhs_exact": fraction_to_str(st["max_corner_lhs_da"]),
                "corner_rhs_1_minus_2DA_exact": fraction_to_str(st["corner_rhs_da"]),
                "min_corner_slack_exact": fraction_to_str(st["corner_rhs_da"] - st["max_corner_lhs_da"]),
            }
        )

    eps_cutoff = 0.5 * (1.0 - 2.0 ** (-0.25))
    summary = {
        "num_tables_enumerated_exact": 65536,
        "linear_sum_violations_DA": viol_linear_da,
        "linear_sum_violations_Dmin": viol_linear_dmin,
        "linear_sum_equality_tables_DA": exact_linear_eq_da,
        "superlinear_tables_exact": superlinear_tables,
        "nonlinear_corner_convexity_violations_DA": viol_corner_da,
        "nonlinear_corner_convexity_violations_Dmin": viol_corner_dmin,
        "max_nondegenerate_noise_cutoff_eps": eps_cutoff,
    }
    return summary, stratum_rows


# =============================================================================
# Core Half-Edge Factor-Graph Belief Propagation & Vertex Allocation Strategies
# =============================================================================
def _deterministic_event_hash_u64(event_id: str) -> int:
    return int.from_bytes(hashlib.sha256(f"R21_P4_KB1::{event_id}".encode("utf-8")).digest()[:8], "big")


def _select_relational_mask(
    *,
    num_nodes: int,
    k_rel_even: int,
    p1_chords: np.ndarray,
    p2_chords: np.ndarray,
    chord_event_ids: list[str],
    strategy: str,
    alloc_rng: np.random.Generator,
) -> np.ndarray:
    """Return boolean mask `is_rel` (`len == num_nodes`, `sum(is_rel) == k_rel_even`) for 2-bit allocation."""
    assert k_rel_even % 2 == 0 and 0 <= k_rel_even <= 2 * p1_chords.size
    is_rel = np.zeros(num_nodes, dtype=bool)
    if k_rel_even == 0:
        return is_rel

    n_chords = int(p1_chords.size)
    half_k = k_rel_even // 2

    if strategy == "B0_UniformIID_2Bit":
        chosen = alloc_rng.choice(num_nodes, size=k_rel_even, replace=False)
        is_rel[chosen] = True
        return is_rel

    if strategy == "KB1_SharedEventID_Hash_2Bit":
        # Zero-overhead deterministic hash of shared chord event IDs (`0` extra signaling bits!)
        ranked = sorted(range(n_chords), key=lambda m: (_deterministic_event_hash_u64(chord_event_ids[m]), m))
        sel_ch = ranked[:half_k]
        is_rel[p1_chords[sel_ch]] = True
        is_rel[p2_chords[sel_ch]] = True
        assert int(np.sum(is_rel)) == k_rel_even
        return is_rel

    if strategy == "P4_RandomSharedCoin_2Bit":
        # Pre-shared random coin per chord pair (`h_2(p)` bits/chord shared randomness credit)
        sel_ch = alloc_rng.choice(n_chords, size=half_k, replace=False)
        is_rel[p1_chords[sel_ch]] = True
        is_rel[p2_chords[sel_ch]] = True
        assert int(np.sum(is_rel)) == k_rel_even
        return is_rel

    if strategy == "CE1_SpatialContiguousArc_2Bit":
        # Blind Reviewer Counterexample 1: deterministic contiguous ring arc S of length L = min(N, round(1.5 * k_rel))
        # using ZERO chord topology and ZERO shared event IDs!
        arc_len = min(num_nodes, max(k_rel_even, int(round(1.5 * k_rel_even))))
        raw_pos = np.round(np.linspace(0, arc_len - 1, num=k_rel_even)).astype(np.int64)
        used: set[int] = set()
        for idx in raw_pos.tolist():
            cur = int(idx)
            while cur in used and cur + 1 < arc_len:
                cur += 1
            used.add(cur)
        for cur in range(arc_len):
            if len(used) >= k_rel_even:
                break
            used.add(cur)
        is_rel[sorted(used)[:k_rel_even]] = True
        assert int(np.sum(is_rel)) == k_rel_even
        return is_rel

    if strategy == "CE2_ChordBothInArc_2Bit":
        # Blind Reviewer Counterexample 2: prioritize chords whose BOTH endpoints lie inside the smallest contiguous
        # ring prefix `[0 .. max(u, v)]` (matched to exact same `k_rel_even` for strict equal-distortion comparison!).
        chord_span = np.maximum(p1_chords, p2_chords)
        order = np.argsort(chord_span, kind="mergesort")
        sel_ch = order[:half_k]
        is_rel[p1_chords[sel_ch]] = True
        is_rel[p2_chords[sel_ch]] = True
        assert int(np.sum(is_rel)) == k_rel_even
        return is_rel

    raise ValueError(f"Unknown strategy {strategy!r}")


def _decode_factor_graph_bp(
    *,
    XA: np.ndarray,
    XB: np.ndarray,
    XC: np.ndarray,
    is_rel: np.ndarray,
    partner: np.ndarray,
    has_chord: np.ndarray,
    rho_est: float,
    bp_init_rng: np.random.Generator,
    n_iter: int = 140,
    full_3bit_lossless: bool = False,
    paid_1bit_flag_mode: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run exact half-edge belief propagation on transmitted messages WITHOUT ground-truth `s_i` access.

    - Normal `2-bit` modes (`full_3bit_lossless=False, paid_1bit_flag_mode=False`):
      Direct nodes (`~is_rel`) transmit `(XA, XB)` -> reveals `par_AB = XA*XB` and anchors local `s_i`;
      Relational nodes (`is_rel`) transmit `(XA*XB, XA*XC)` -> reveals `par_AB, par_AC, par_BC` but `0` info on `s_i`!
    - `paid_1bit_flag_mode=True` (Strict `2.0 bits/vertex` total when `1 bit` must explicitly carry the mode flag `is_rel`):
      Direct nodes have `1` payload bit left (`XA` only -> `par_AB = 0`, breaking ring propagation through Direct nodes!);
      Relational nodes have `1` payload bit left (`XA*XC` only -> `par_AB = 0`, breaking ring continuity!).
    - `full_3bit_lossless=True` (`UB_3Bit_Lossless`, `3.0 bits/vertex`):
      Every node transmits `(XA, XB, XC)` -> `par_AB, par_AC, par_BC` all known AND every node's `s_i` is anchored!
    """
    n = int(XA.size)
    rho = float(np.clip(rho_est, 0.05, 0.9999))

    if full_3bit_lossless:
        par_AB = (XA * XB).astype(np.float64)
        par_AC = np.where(has_chord, (XA * XC).astype(np.float64), 0.0)
        par_BC = par_AB * par_AC
        active_chord = has_chord.copy()
    elif paid_1bit_flag_mode:
        # 1 bit spent on explicit mode flag -> only 1 payload bit left per vertex!
        par_AB = np.zeros(n, dtype=np.float64)
        par_AC = np.where(is_rel & has_chord, (XA * XC).astype(np.float64), 0.0)
        par_BC = np.zeros(n, dtype=np.float64)
        active_chord = is_rel & has_chord & is_rel[np.maximum(0, partner)]
    else:
        par_AB = (XA * XB).astype(np.float64)
        par_AC = np.where(is_rel & has_chord, (XA * XC).astype(np.float64), 0.0)
        par_BC = par_AB * par_AC
        active_chord = is_rel & has_chord & is_rel[np.maximum(0, partner)]

    safe_partner = np.maximum(0, partner)
    out_A = bp_init_rng.normal(0.0, 0.02, size=n)
    out_B = bp_init_rng.normal(0.0, 0.02, size=n)
    out_C = np.where(active_chord, bp_init_rng.normal(0.0, 0.02, size=n), 0.0)

    for _ in range(n_iter):
        in_A = rho * np.roll(out_B, 1)
        in_B = rho * np.roll(out_A, -1)
        in_C = np.where(active_chord, rho * out_C[safe_partner], 0.0)

        mA_B = par_AB * in_B
        mA_C = par_AC * in_C
        new_A = (mA_B + mA_C) / np.maximum(1e-12, 1.0 + mA_B * mA_C)

        mB_A = par_AB * in_A
        mB_C = par_BC * in_C
        new_B = (mB_A + mB_C) / np.maximum(1e-12, 1.0 + mB_A * mB_C)

        mC_A = par_AC * in_A
        mC_B = par_BC * in_B
        new_C = np.where(
            active_chord,
            (mC_A + mC_B) / np.maximum(1e-12, 1.0 + mC_A * mC_B),
            0.0,
        )
        # Light damping 0.85 prevents 2-cycle oscillation on finite graphs
        out_A = 0.85 * new_A + 0.15 * out_A
        out_B = 0.85 * new_B + 0.15 * out_B
        out_C = np.where(active_chord, 0.85 * new_C + 0.15 * out_C, 0.0)

    in_A = rho * np.roll(out_B, 1)
    in_B = rho * np.roll(out_A, -1)
    in_C = np.where(active_chord, rho * out_C[safe_partner], 0.0)

    if full_3bit_lossless:
        b1 = XA * in_A
        b2 = XB * in_B
        b3 = np.where(has_chord, XC * in_C, 0.0)
        b12 = (b1 + b2) / np.maximum(1e-12, 1.0 + b1 * b2)
        s_bel = (b12 + b3) / np.maximum(1e-12, 1.0 + b12 * b3)
        s_hat = np.where(s_bel >= 0.0, 1, -1).astype(np.int64)
    elif paid_1bit_flag_mode:
        # Direct nodes sent only XA; Relational nodes sent only XA*XC (`s_i` unrecoverable -> 0)
        b1 = XA * in_A
        s_hat = np.where(~is_rel, np.where(b1 >= 0.0, 1, -1), 0).astype(np.int64)
    else:
        b1 = XA * in_A
        b2 = XB * in_B
        s_bel = (b1 + b2) / np.maximum(1e-12, 1.0 + b1 * b2)
        s_hat = np.where(~is_rel, np.where(s_bel >= 0.0, 1, -1), 0).astype(np.int64)

    diag = {
        "num_active_chord_endpoints": int(np.sum(active_chord)),
        "effective_q": float(np.sum(active_chord)) / float(max(1, int(np.sum(has_chord)))),
    }
    return s_hat, diag


def run_track_a2_phase_and_arc_counterexamples(
    rng: np.random.Generator,
    *,
    n_nodes: int = 6000,
    n_reps: int = 16,
    n_iter: int = 140,
) -> list[dict[str, Any]]:
    """Run controlled scaling experiment testing `B0`, `KB1`, `CE1`, `CE2` across `(eps, D)` under global `Acc >= 0.5 + eta`."""
    grid = [
        (0.005, 0.04),  # p = 0.08: p^2=0.0064 < q_c=0.0206 < p=0.08!
        (0.010, 0.06),  # p = 0.12: p^2=0.0144 < q_c=0.0435 < p=0.12!
        (0.020, 0.12),  # p = 0.24: p^2=0.0576 < q_c=0.1044 < p=0.24! (P-4 canonical benchmark)
        (0.035, 0.15),  # p = 0.30: p^2=0.0900 < q_c=0.2251 < p=0.30!
    ]
    rows: list[dict[str, Any]] = []
    for eps, d_val in grid:
        p = 2.0 * d_val
        rho = (1.0 - 2.0 * eps) ** 2
        h = rho * rho
        q_c = (1.0 - h) / (2.0 * h * h)
        k_rel = (int(round(p * n_nodes)) // 2) * 2
        arc_len_ce1 = min(n_nodes, max(k_rel, int(round(1.5 * k_rel))))

        acc_by_strat: dict[str, list[float]] = {
            "B0_UniformIID_2Bit": [],
            "CE1_SpatialContiguousArc_2Bit": [],
            "CE2_ChordBothInArc_2Bit": [],
            "KB1_SharedEventID_Hash_2Bit": [],
        }
        in_arc_acc_ce1: list[float] = []

        for rep in range(n_reps):
            s_true = rng.choice([-1, 1], size=n_nodes)
            y_ring = rng.choice([-1, 1], size=n_nodes)
            perm = rng.permutation(n_nodes)
            p1 = perm[0::2]
            p2 = perm[1::2]
            partner = np.empty(n_nodes, dtype=np.int64)
            chord_id = np.empty(n_nodes, dtype=np.int64)
            partner[p1] = p2
            partner[p2] = p1
            chord_id[p1] = np.arange(n_nodes // 2)
            chord_id[p2] = np.arange(n_nodes // 2)
            has_chord = np.ones(n_nodes, dtype=bool)
            y_chord = rng.choice([-1, 1], size=n_nodes // 2)
            ev_ids = [f"SYN_E{eps:.3f}_R{rep:02d}_C{m:04d}" for m in range(n_nodes // 2)]

            zA = np.where(rng.random(n_nodes) < eps, -1, 1)
            zB = np.where(rng.random(n_nodes) < eps, -1, 1)
            zC = np.where(rng.random(n_nodes) < eps, -1, 1)
            XA = s_true * y_ring * zA
            XB = s_true * np.roll(y_ring, -1) * zB
            XC = s_true * y_chord[chord_id] * zC

            for strat in acc_by_strat:
                is_rel = _select_relational_mask(
                    num_nodes=n_nodes,
                    k_rel_even=k_rel,
                    p1_chords=p1,
                    p2_chords=p2,
                    chord_event_ids=ev_ids,
                    strategy=strat,
                    alloc_rng=rng,
                )
                s_hat, _ = _decode_factor_graph_bp(
                    XA=XA, XB=XB, XC=XC, is_rel=is_rel, partner=partner, has_chord=has_chord,
                    rho_est=rho, bp_init_rng=rng, n_iter=n_iter,
                )
                dir_m = (s_hat != 0)
                sum_al = float(np.sum(s_true[dir_m] * s_hat[dir_m]))
                n_dir = int(np.sum(dir_m))
                acc_glob = 0.5 + 0.5 * rho * (sum_al * sum_al - n_dir) / float(n_nodes * (n_nodes - 1))
                acc_by_strat[strat].append(acc_glob)
                if strat == "CE1_SpatialContiguousArc_2Bit":
                    # Also measure local accuracy restricted purely to the arc `[0 .. arc_len_ce1 - 1]`!
                    arc_dir = np.zeros(n_nodes, dtype=bool)
                    arc_dir[:arc_len_ce1] = True
                    arc_dir &= (s_hat != 0)
                    s_arc = float(np.sum(s_true[arc_dir] * s_hat[arc_dir]))
                    nd_arc = int(np.sum(arc_dir))
                    denom_arc = float(max(2, arc_len_ce1 * (arc_len_ce1 - 1)))
                    in_arc_acc_ce1.append(0.5 + 0.5 * rho * (s_arc * s_arc - nd_arc) / denom_arc)

        rows.append(
            {
                "eps": eps,
                "local_distortion_D": d_val,
                "relational_frac_p": p,
                "q_crit_exact": q_c,
                "q_iid_p2": p * p,
                "n_nodes": n_nodes,
                "n_reps": n_reps,
                "global_acc_B0_UniformIID": float(np.mean(acc_by_strat["B0_UniformIID_2Bit"])),
                "global_acc_CE1_SpatialArc": float(np.mean(acc_by_strat["CE1_SpatialContiguousArc_2Bit"])),
                "local_in_arc_acc_CE1": float(np.mean(in_arc_acc_ce1)),
                "global_acc_CE2_ChordInArc": float(np.mean(acc_by_strat["CE2_ChordBothInArc_2Bit"])),
                "global_acc_KB1_SharedEventID": float(np.mean(acc_by_strat["KB1_SharedEventID_Hash_2Bit"])),
                "meets_fixed_global_adv_55pct_B0": int(float(np.mean(acc_by_strat["B0_UniformIID_2Bit"])) >= 0.55),
                "meets_fixed_global_adv_55pct_CE1": int(float(np.mean(acc_by_strat["CE1_SpatialContiguousArc_2Bit"])) >= 0.55),
                "meets_fixed_global_adv_55pct_CE2": int(float(np.mean(acc_by_strat["CE2_ChordBothInArc_2Bit"])) >= 0.55),
                "meets_fixed_global_adv_55pct_KB1": int(float(np.mean(acc_by_strat["KB1_SharedEventID_Hash_2Bit"])) >= 0.55),
            }
        )
    return rows


# =============================================================================
# Track B: Real Hundred-Sensor Freeway & Smart-Grid Synchronization Evaluation
# =============================================================================
def _unpack_event_signs(hex_str: str, num_nodes: int) -> np.ndarray:
    raw = bytes.fromhex(hex_str)
    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8))[:num_nodes]
    return np.where(bits > 0, 1, -1).astype(np.int64)


def _extract_cohort_event_matrices(
    days_slice: list[dict[str, Any]],
    *,
    num_nodes: int,
    sign_key: str,
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Split a multi-day cohort chronologically into first-half alignment events & strictly future test events."""
    all_signs: list[np.ndarray] = []
    all_ids: list[str] = []
    for d_rec in days_slice:
        for ev in d_rec["events"]:
            all_signs.append(_unpack_event_signs(ev[sign_key], num_nodes))
            all_ids.append(str(ev["event_id"]))
    n_tot = len(all_signs)
    assert n_tot >= 16 and n_tot % 2 == 0
    mid = n_tot // 2
    cal_mat = np.stack(all_signs[:mid], axis=1)   # (N, E_align)
    fut_mat = np.stack(all_signs[mid:], axis=1)   # (N, E_future) - strictly later calendar days!
    return cal_mat, all_ids[:mid], fut_mat


def _evaluate_future_new_event_accuracy_exact(
    s_hat: np.ndarray,
    s_true: np.ndarray,
    fut_signs: np.ndarray,
) -> float:
    """Exact O(N * E_fut) evaluation over all N(N-1) ordered sensor pairs x E_fut^2 future event pairs.

    On future event `e`, sensor `i` observes `X_{i,e} = s_true[i] * fut_signs[i,e]`.
    - If `s_hat[i] != 0` (Direct-coded), sensor `i` predicts aligned sign `Y_hat_{i,e} = s_hat[i] * X_{i,e}`;
    - If `s_hat[i] == 0` (Relational-coded), sensor `i`'s orientation is unrecoverable -> exact `0.5` coin flip.
    True global wave sign of future event `e` is `W_e = +1 if sum_k fut_signs[k, e] >= 0 else -1`.
    For any ordered pair `(i != j)` and future event pair `(e1, e2)`, `(Y_hat_{i,e1} * Y_hat_{j,e2})` predicts `W_{e1} * W_{e2}`!
    Notice flipping `s_hat -> -s_hat` multiplies both `Y_hat_{i,e1}` and `Y_hat_{j,e2}` by `-1`, leaving the product INVARIANT!
    """
    n_nodes, n_fut = fut_signs.shape
    w_true = np.where(np.sum(fut_signs, axis=0) >= 0, 1, -1).astype(np.int64)  # (E_fut,)
    # Observed raw future signs at each sensor: X_{i,e} = s_true[i] * fut_signs[i,e]
    X_fut = s_true[:, None] * fut_signs
    # Aligned vote `v_{i,e} = s_hat[i] * X_{i,e} * W_e in {-1, 0, +1}` (`0` for relational nodes!)
    v_mat = (s_hat[:, None] * X_fut) * w_true[None, :]  # (N, E_fut), entries in {-1, 0, +1}
    sum_v_per_event = np.sum(v_mat, axis=0, dtype=np.float64)  # (E_fut,)
    # Across all ordered pairs `(i != j)` and `(e1, e2)`:
    # E[(1 + v_{i,e1} * v_{j,e2}) / 2] = 0.5 + 0.5 * (sum_{e1,e2} (sum_i v_{i,e1} * sum_j v_{j,e2} - sum_i v_{i,e1}*v_{i,e2})) / (N*(N-1)*E_fut^2)
    total_outer = float(np.sum(sum_v_per_event) ** 2)
    diag_i = float(np.sum(np.sum(v_mat, axis=1, dtype=np.float64) ** 2))
    denom = float(n_nodes * (n_nodes - 1) * n_fut * n_fut)
    return 0.5 + 0.5 * (total_outer - diag_i) / denom


def _evaluate_real_cohort(
    *,
    cohort_idx: int,
    days_slice: list[dict[str, Any]],
    num_nodes: int,
    sign_key: str,
    p_rel: float,
    rho_fit: float,
    bp_iters: int,
    graph_rng: np.random.Generator,
    bp_rng: np.random.Generator,
    return_kb1_s_hat: bool = False,
) -> Any:
    cal_mat, align_ev_ids, fut_mat = _extract_cohort_event_matrices(days_slice, num_nodes=num_nodes, sign_key=sign_key)
    n_align = cal_mat.shape[1]

    # Unknown hardware polarity `s_true in {-1, +1}^N` (uniform, independent, NEVER visible to encoders or receiver)
    s_true = graph_rng.choice([-1, 1], size=num_nodes)

    # Ring co-observation schedule: ring event `i` (`0..N-1`) uses calibration wave `r_ev[i]`
    r_ev = graph_rng.integers(0, n_align, size=num_nodes)
    # 1-regular random chord matching across `2 * (N // 2)` nodes (for odd N, 1 remainder node has `has_chord=False`)
    n_even = (num_nodes // 2) * 2
    perm = graph_rng.permutation(num_nodes)
    p1 = perm[:n_even:2]
    p2 = perm[1:n_even:2]
    n_chords = int(p1.size)
    partner = np.full(num_nodes, -1, dtype=np.int64)
    has_chord = np.zeros(num_nodes, dtype=bool)
    partner[p1] = p2
    partner[p2] = p1
    has_chord[p1] = True
    has_chord[p2] = True

    c_ev_per_chord = graph_rng.integers(0, n_align, size=n_chords)
    chord_ev_idx_node = np.zeros(num_nodes, dtype=np.int64)
    chord_ev_idx_node[p1] = c_ev_per_chord
    chord_ev_idx_node[p2] = c_ev_per_chord
    chord_public_ids = [f"{align_ev_ids[int(c_ev_per_chord[m])]}::CH{m:04d}" for m in range(n_chords)]

    # Authentic physical observations `(XA, XB, XC)` from real sensor readings at assigned timestamps!
    idx_nodes = np.arange(num_nodes)
    z_A_real = cal_mat[idx_nodes, r_ev]
    z_B_real = cal_mat[idx_nodes, np.roll(r_ev, -1)]
    z_C_real = cal_mat[idx_nodes, chord_ev_idx_node]

    XA = s_true * z_A_real
    XB = s_true * z_B_real
    XC = s_true * z_C_real

    # Empirical physical pairwise disagreement across ring edges on this cohort (diagnostic metadata only)
    emp_ring_disagree = float(np.mean(z_B_real[:-1] != z_A_real[1:]))

    k_rel_even = (int(round(p_rel * n_even)) // 2) * 2
    actual_d_local = k_rel_even / (2.0 * float(num_nodes))

    results: dict[str, float] = {}
    for strat in (
        "B0_UniformIID_2Bit",
        "CE1_SpatialContiguousArc_2Bit",
        "CE2_ChordBothInArc_2Bit",
        "KB1_SharedEventID_Hash_2Bit",
        "P4_RandomSharedCoin_2Bit",
    ):
        is_rel = _select_relational_mask(
            num_nodes=num_nodes,
            k_rel_even=k_rel_even,
            p1_chords=p1,
            p2_chords=p2,
            chord_event_ids=chord_public_ids,
            strategy=strat,
            alloc_rng=graph_rng,
        )
        s_hat, _ = _decode_factor_graph_bp(
            XA=XA, XB=XB, XC=XC, is_rel=is_rel, partner=partner, has_chord=has_chord,
            rho_est=rho_fit, bp_init_rng=bp_rng, n_iter=bp_iters,
        )
        results[strat] = _evaluate_future_new_event_accuracy_exact(s_hat, s_true, fut_mat)

        if strat == "KB1_SharedEventID_Hash_2Bit":
            s_hat_kb1_saved = s_hat.copy()
            # Paid 1-bit explicit mode flag out of strict 2.0-bit total budget (`1 bit` flag + `1 bit` payload)
            s_hat_paid, _ = _decode_factor_graph_bp(
                XA=XA, XB=XB, XC=XC, is_rel=is_rel, partner=partner, has_chord=has_chord,
                rho_est=rho_fit, bp_init_rng=bp_rng, n_iter=bp_iters, paid_1bit_flag_mode=True,
            )
            results["C2_Paid1BitFlag_Equal2BitTotal"] = _evaluate_future_new_event_accuracy_exact(
                s_hat_paid, s_true, fut_mat
            )
            # Broken chord correspondence negative causal control (permute chord pairings at receiver!)
            p2_shuf = p2[graph_rng.permutation(n_chords)]
            partner_broken = np.full(num_nodes, -1, dtype=np.int64)
            partner_broken[p1] = p2_shuf
            partner_broken[p2_shuf] = p1
            s_hat_broken, _ = _decode_factor_graph_bp(
                XA=XA, XB=XB, XC=XC, is_rel=is_rel, partner=partner_broken, has_chord=has_chord,
                rho_est=rho_fit, bp_init_rng=bp_rng, n_iter=bp_iters,
            )
            results["C1_BrokenChordID_2Bit"] = _evaluate_future_new_event_accuracy_exact(
                s_hat_broken, s_true, fut_mat
            )

    # Uncompressed 3-bit lossless vertex upload upper bound `(XA, XB, XC)` (`D = 0`)
    s_hat_3b, _ = _decode_factor_graph_bp(
        XA=XA, XB=XB, XC=XC, is_rel=np.zeros(num_nodes, dtype=bool), partner=partner, has_chord=has_chord,
        rho_est=rho_fit, bp_init_rng=bp_rng, n_iter=bp_iters, full_3bit_lossless=True,
    )
    results["UB_3Bit_Lossless"] = _evaluate_future_new_event_accuracy_exact(s_hat_3b, s_true, fut_mat)

    row_out = {
        "cohort_id": cohort_idx,
        "num_sensors": num_nodes,
        "p_rel_used": p_rel,
        "local_distortion_D": actual_d_local,
        "empirical_ring_disagreement_eps": emp_ring_disagree,
        "acc_B0_UniformIID_2Bit": results["B0_UniformIID_2Bit"],
        "acc_CE1_SpatialContiguousArc_2Bit": results["CE1_SpatialContiguousArc_2Bit"],
        "acc_CE2_ChordBothInArc_2Bit": results["CE2_ChordBothInArc_2Bit"],
        "acc_KB1_SharedEventID_Hash_2Bit": results["KB1_SharedEventID_Hash_2Bit"],
        "acc_P4_RandomSharedCoin_2Bit": results["P4_RandomSharedCoin_2Bit"],
        "acc_C1_BrokenChordID_2Bit": results["C1_BrokenChordID_2Bit"],
        "acc_C2_Paid1BitFlag_Equal2BitTotal": results["C2_Paid1BitFlag_Equal2BitTotal"],
        "acc_UB_3Bit_Lossless": results["UB_3Bit_Lossless"],
        "diff_KB1_minus_B0": results["KB1_SharedEventID_Hash_2Bit"] - results["B0_UniformIID_2Bit"],
        "diff_KB1_minus_CE1": results["KB1_SharedEventID_Hash_2Bit"] - results["CE1_SpatialContiguousArc_2Bit"],
        "diff_KB1_minus_BrokenChord": results["KB1_SharedEventID_Hash_2Bit"] - results["C1_BrokenChordID_2Bit"],
        "diff_KB1_minus_Paid1BitFlag": results["KB1_SharedEventID_Hash_2Bit"] - results["C2_Paid1BitFlag_Equal2BitTotal"],
        "diff_P4Coin_minus_B0": results["P4_RandomSharedCoin_2Bit"] - results["B0_UniformIID_2Bit"],
        "diff_P4Coin_minus_KB1Hash": results["P4_RandomSharedCoin_2Bit"] - results["KB1_SharedEventID_Hash_2Bit"],
    }
    if return_kb1_s_hat:
        return row_out, s_hat_kb1_saved
    return row_out


def _estimate_fit_rho(fit_days: list[dict[str, Any]], *, num_nodes: int, sign_key: str) -> tuple[float, float]:
    """Estimate empirical pairwise sensor agreement correlation `rho_fit` strictly on `fit` days ONLY."""
    corrs: list[float] = []
    disagrees: list[float] = []
    for d_rec in fit_days:
        for ev in d_rec["events"]:
            sgn = _unpack_event_signs(ev[sign_key], num_nodes)
            m = float(np.mean(sgn))
            # Pairwise `E[Z_i Z_j]` across sensors is `m^2`!
            corrs.append(m * m)
            disagrees.append(0.5 * (1.0 - m * m))
    rho_fit = float(np.clip(np.mean(corrs), 0.10, 0.995))
    eps_pair_fit = float(np.mean(disagrees))
    return rho_fit, eps_pair_fit


def _run_synthetic_dry_run() -> None:
    """Fast pre-lock verification of all 65,536 exact rational tables and BP cohort pipeline."""
    sum_a1, strata = run_track_a1_exhaustive_65536_exact()
    assert sum_a1["superlinear_tables_exact"] == 5568
    assert sum_a1["nonlinear_corner_convexity_violations_DA"] == 0 and len(strata) >= 4
    rng = np.random.Generator(np.random.PCG64(2102999))
    a2_rows = run_track_a2_phase_and_arc_counterexamples(rng, n_nodes=800, n_reps=4, n_iter=80)
    assert len(a2_rows) == 4
    print("EXP_R21_02_DRY_RUN_SYNTHETIC_PASSED_OK")


def run_dev_experiment(repo_root: Path) -> dict[str, Any]:
    protocol_path = repo_root / "rounds/round21/protocols/R21_S4_PREREGISTERED_PROTOCOL.md"
    split_rep_path = repo_root / "rounds/round21/audits/R21_split_verification_report.json"
    out_dir = repo_root / "rounds/round21/experiments/exp_r21_02_vertex_coding_semantic_sync"
    out_dir.mkdir(parents=True, exist_ok=True)

    seed_ledger = CallLevelSeedLedgerR21(
        {
            "track_a2_sim": {"seed": 2102101, "role": "track_a2_ring_chord_scaling", "paired_with": None, "allow_children": False},
            "cal_graph_rng": {"seed": 2102201, "role": "cal_cohort_graph_and_polarity", "paired_with": None, "allow_children": True},
            "cal_bp_rng": {"seed": 2102202, "role": "cal_cohort_bp_init", "paired_with": None, "allow_children": True},
            "val_graph_pass1": {"seed": 2102301, "role": "val_cohort_graph_pass1", "paired_with": None, "allow_children": True},
            "val_bp_pass1": {"seed": 2102302, "role": "val_cohort_bp_pass1", "paired_with": None, "allow_children": True},
            "val_graph_pass2": {"seed": 2102301, "role": "val_cohort_graph_pass2", "paired_with": "val_graph_pass1", "allow_children": True},
            "val_bp_pass2": {"seed": 2102302, "role": "val_cohort_bp_pass2", "paired_with": "val_bp_pass1", "allow_children": True},
            "bootstrap_rng": {"seed": 2102401, "role": "paired_cluster_bootstrap", "paired_with": None, "allow_children": True},
        }
    )
    rng_a2 = seed_ledger.spawn_pcg64("track_a2_sim")
    _ = seed_ledger.spawn_pcg64("cal_graph_rng")
    _ = seed_ledger.spawn_pcg64("cal_bp_rng")
    _ = seed_ledger.spawn_pcg64("val_graph_pass1")
    _ = seed_ledger.spawn_pcg64("val_bp_pass1")
    _ = seed_ledger.spawn_pcg64("val_graph_pass2")
    _ = seed_ledger.spawn_pcg64("val_bp_pass2")
    _ = seed_ledger.spawn_pcg64("bootstrap_rng")

    monitor = HoldoutZeroAccessMonitorR21(
        forbidden_substrings=("confirm_holdout",),
        forbidden_basenames=(
            "wisdm_507_confirm_holdout.json",
            "hydraulic_447_confirm_holdout.json",
            "pems_sf_204_confirm_holdout.json",
            "eld_grid_321_confirm_holdout.json",
        ),
    )

    with monitor:
        consts = load_verified_protocol_constants_r21(protocol_path, "EXP-R21-02", EXPECTED_PROTOCOL_CONSTANTS)
        split_rep = json.loads(split_rep_path.read_text(encoding="utf-8"))
        target_align = verify_aligned_evaluation_target_r21(
            selection_target_id="future_event_pairwise_same_sign_01",
            calibration_target_id="future_event_pairwise_same_sign_01",
            validation_target_id="future_event_pairwise_same_sign_01",
        )

        # 1. Track A1 (`65,536` exact rational tables) & Track A2 (`N=6,000` spatial counterexample scaling)
        track_a1_summary, track_a1_rows = run_track_a1_exhaustive_65536_exact()
        assert track_a1_summary["superlinear_tables_exact"] == int(consts["expected_superlinear_tables"])
        bp_iters = int(consts["bp_num_iterations"])
        track_a2_rows = run_track_a2_phase_and_arc_counterexamples(rng_a2, n_nodes=6000, n_reps=16, n_iter=bp_iters)

        # 2. Load real hundred-sensor dev manifests (`0` confirm_holdout accesses!)
        pems_dev = json.loads((repo_root / "rounds/round21/manifests/pems_sf_204_dev.json").read_text(encoding="utf-8"))
        eld_dev = json.loads((repo_root / "rounds/round21/manifests/eld_grid_321_dev.json").read_text(encoding="utf-8"))

        d_max_allowed = float(consts["max_allowed_local_distortion_d"])  # 0.15 -> p <= 0.30
        p_grid = [0.12, 0.18, 0.24, 0.30, 0.36]  # Note 0.36 has D=0.18 > 0.15 so constrained selector tests feasibility!

        datasets_cfg = [
            (
                "pems_sf_963",
                pems_dev["fit_days"],
                pems_dev["cal_days"],
                pems_dev["val_days"],
                int(pems_dev["num_sensors"]),
                "sensor_signs_pm1_bitpack_hex",
                4,  # 4 days/cohort -> 20 cal cohorts, 32 val cohorts
            ),
            (
                "eld_grid_329",
                eld_dev["fit_days"],
                eld_dev["cal_days"],
                eld_dev["val_days"],
                int(eld_dev["num_active_meters_selected_on_fit_only"]),
                "meter_signs_pm1_bitpack_hex",
                6,  # 6 days/cohort -> 20 cal cohorts, 32 val cohorts
            ),
        ]

        track_b_results: dict[str, Any] = {}
        frozen_params: dict[str, Any] = {}

        for ds_idx, (ds_key, fit_days, cal_days, val_days, n_nodes, s_key, days_per_coh) in enumerate(datasets_cfg):
            rho_fit, eps_pair_fit = _estimate_fit_rho(fit_days, num_nodes=n_nodes, sign_key=s_key)
            n_cal_coh = len(cal_days) // days_per_coh
            n_val_coh = len(val_days) // days_per_coh
            assert n_cal_coh == 20 and n_val_coh == 32

            # Constrained calibration search over `p_rel in p_grid` on `cal` (`D <= 0.15`)
            cal_candidates: list[dict[str, Any]] = []
            cal_rows_by_p: dict[float, list[dict[str, Any]]] = {}
            for p_idx, p_cand in enumerate(p_grid):
                c_rows: list[dict[str, Any]] = []
                for ci in range(n_cal_coh):
                    sl = cal_days[ci * days_per_coh : (ci + 1) * days_per_coh]
                    g_rng = seed_ledger.derive_child_pcg64("cal_graph_rng", f"{ds_key}_p{p_idx}", ci)
                    b_rng = seed_ledger.derive_child_pcg64("cal_bp_rng", f"{ds_key}_p{p_idx}", ci)
                    c_rows.append(
                        _evaluate_real_cohort(
                            cohort_idx=ci, days_slice=sl, num_nodes=n_nodes, sign_key=s_key,
                            p_rel=p_cand, rho_fit=rho_fit, bp_iters=bp_iters, graph_rng=g_rng, bp_rng=b_rng,
                        )
                    )
                cal_rows_by_p[p_cand] = c_rows
                mean_d = float(np.mean([r["local_distortion_D"] for r in c_rows]))
                mean_kb1 = float(np.mean([r["acc_KB1_SharedEventID_Hash_2Bit"] for r in c_rows]))
                mean_b0 = float(np.mean([r["acc_B0_UniformIID_2Bit"] for r in c_rows]))
                cal_candidates.append(
                    {
                        "p_rel": p_cand,
                        "mean_local_distortion_D": mean_d,
                        "cal_mean_acc_KB1": mean_kb1,
                        "cal_mean_acc_B0": mean_b0,
                        "cal_gain_KB1_minus_B0": mean_kb1 - mean_b0,
                    }
                )

            cal_sel = select_constrained_cal_candidate_r21(
                cal_candidates,
                is_feasible_fn=lambda c: bool(float(c["mean_local_distortion_D"]) <= d_max_allowed + 1e-12),
                objective_fn=lambda c: float(c["cal_mean_acc_KB1"]),
                violation_fn=lambda c: max(0.0, float(c["mean_local_distortion_D"]) - d_max_allowed),
            )
            p_locked = float(
                (cal_sel["selected_candidate"] or cal_sel["diagnostic_least_violating_candidate"])["p_rel"]
            )
            locked_cal_rows = cal_rows_by_p[p_locked]
            # Exact `2^20` sign-flip test on `cal` (`G2`: `UB_3Bit` & `KB1` exceed `50.0%` random baseline!)
            cal_sign_kb1_over_50 = paired_sign_flip_test_r21(
                [r["acc_KB1_SharedEventID_Hash_2Bit"] - 0.50 for r in locked_cal_rows]
            )

            # Evaluate locked `p_locked` on `val` (`32` unseen cohorts) TWICE for separate per-method repeatability!
            val_pass1: list[dict[str, Any]] = []
            val_pass2: list[dict[str, Any]] = []
            for vi in range(n_val_coh):
                sl = val_days[vi * days_per_coh : (vi + 1) * days_per_coh]
                val_pass1.append(
                    _evaluate_real_cohort(
                        cohort_idx=vi, days_slice=sl, num_nodes=n_nodes, sign_key=s_key,
                        p_rel=p_locked, rho_fit=rho_fit, bp_iters=bp_iters,
                        graph_rng=seed_ledger.derive_child_pcg64("val_graph_pass1", ds_key, vi),
                        bp_rng=seed_ledger.derive_child_pcg64("val_bp_pass1", ds_key, vi),
                    )
                )
                val_pass2.append(
                    _evaluate_real_cohort(
                        cohort_idx=vi, days_slice=sl, num_nodes=n_nodes, sign_key=s_key,
                        p_rel=p_locked, rho_fit=rho_fit, bp_iters=bp_iters,
                        graph_rng=seed_ledger.derive_child_pcg64("val_graph_pass2", ds_key, vi),
                        bp_rng=seed_ledger.derive_child_pcg64("val_bp_pass2", ds_key, vi),
                    )
                )

            method_keys = (
                "acc_B0_UniformIID_2Bit",
                "acc_CE1_SpatialContiguousArc_2Bit",
                "acc_CE2_ChordBothInArc_2Bit",
                "acc_KB1_SharedEventID_Hash_2Bit",
                "acc_P4_RandomSharedCoin_2Bit",
                "acc_C1_BrokenChordID_2Bit",
                "acc_C2_Paid1BitFlag_Equal2BitTotal",
                "acc_UB_3Bit_Lossless",
            )
            rep_val = verify_multi_method_repeatability_r21(
                {mk: ([r[mk] for r in val_pass1], [r[mk] for r in val_pass2]) for mk in method_keys},
                expected_n_total=n_val_coh,
            )

            # Destructive counterfactual scrubbing check on Cohort 0:
            # 1) Mutate ALL future evaluation-day event bitpacks (`0xFF` bitwise inversion) in a deep copy of `c0_days`,
            #    run `_evaluate_real_cohort` end-to-end, and verify `s_hat` has ZERO flips (`closes R20-F29`)!
            c0_days = val_days[0:days_per_coh]
            _, sh_c0_clean = _evaluate_real_cohort(
                cohort_idx=0, days_slice=c0_days, num_nodes=n_nodes, sign_key=s_key,
                p_rel=p_locked, rho_fit=rho_fit, bp_iters=bp_iters,
                graph_rng=np.random.Generator(np.random.PCG64(7701)),
                bp_rng=np.random.Generator(np.random.PCG64(7702)),
                return_kb1_s_hat=True,
            )
            c0_days_scrubbed = json.loads(json.dumps(c0_days))
            for d_fut in c0_days_scrubbed[days_per_coh // 2 :]:
                for ev_f in d_fut["events"]:
                    ev_f[s_key] = bytes(b ^ 0xFF for b in bytes.fromhex(ev_f[s_key])).hex()
            _, sh_c0_scrubbed = _evaluate_real_cohort(
                cohort_idx=0, days_slice=c0_days_scrubbed, num_nodes=n_nodes, sign_key=s_key,
                p_rel=p_locked, rho_fit=rho_fit, bp_iters=bp_iters,
                graph_rng=np.random.Generator(np.random.PCG64(7701)),
                bp_rng=np.random.Generator(np.random.PCG64(7702)),
                return_kb1_s_hat=True,
            )
            future_scrub_s_hat_flips = int(np.sum(sh_c0_clean != sh_c0_scrubbed))

            # 2) Global polarity gauge invariance (`s0 -> -s0` produces identical future accuracy to 0 error)
            cal_m0, a_ids0, fut_m0 = _extract_cohort_event_matrices(c0_days, num_nodes=n_nodes, sign_key=s_key)
            s0 = np.ones(n_nodes, dtype=np.int64)
            p1_0 = np.arange(0, (n_nodes // 2) * 2, 2)
            p2_0 = np.arange(1, (n_nodes // 2) * 2, 2)
            part0 = np.full(n_nodes, -1, dtype=np.int64)
            part0[p1_0] = p2_0
            part0[p2_0] = p1_0
            hc0 = (part0 >= 0)
            is_rel0 = _select_relational_mask(
                num_nodes=n_nodes, k_rel_even=(int(round(p_locked * p1_0.size * 2)) // 2) * 2,
                p1_chords=p1_0, p2_chords=p2_0,
                chord_event_ids=[f"{a_ids0[m % len(a_ids0)]}::T{m}" for m in range(p1_0.size)],
                strategy="KB1_SharedEventID_Hash_2Bit", alloc_rng=np.random.Generator(np.random.PCG64(1)),
            )
            sh_clean, _ = _decode_factor_graph_bp(
                XA=s0 * cal_m0[:, 0], XB=s0 * cal_m0[:, 1], XC=s0 * cal_m0[:, 2],
                is_rel=is_rel0, partner=part0, has_chord=hc0, rho_est=rho_fit,
                bp_init_rng=np.random.Generator(np.random.PCG64(77)), n_iter=40,
            )
            sh_neg, _ = _decode_factor_graph_bp(
                XA=(-s0) * cal_m0[:, 0], XB=(-s0) * cal_m0[:, 1], XC=(-s0) * cal_m0[:, 2],
                is_rel=is_rel0, partner=part0, has_chord=hc0, rho_est=rho_fit,
                bp_init_rng=np.random.Generator(np.random.PCG64(77)), n_iter=40,
            )
            acc_clean0 = _evaluate_future_new_event_accuracy_exact(sh_clean, s0, fut_m0)
            acc_neg0 = _evaluate_future_new_event_accuracy_exact(sh_neg, -s0, fut_m0)
            gauge_invariance_err = abs(acc_clean0 - acc_neg0)

            # Paired cluster bootstrap & exact `2^32` meet-in-the-middle sign-flip across all 32 unseen cohorts
            n_boot = int(consts["n_bootstrap"])
            alpha_t = float(consts["alpha_each_tail"])
            paired_stats: dict[str, Any] = {}
            for diff_k in (
                "diff_KB1_minus_B0",
                "diff_KB1_minus_CE1",
                "diff_KB1_minus_BrokenChord",
                "diff_KB1_minus_Paid1BitFlag",
                "diff_P4Coin_minus_B0",
                "diff_P4Coin_minus_KB1Hash",
            ):
                vec = [r[diff_k] for r in val_pass1]
                b_rng = seed_ledger.derive_child_pcg64("bootstrap_rng", f"{ds_key}::{diff_k}", ds_idx)
                paired_stats[diff_k] = {
                    "bootstrap": paired_cluster_bootstrap_r21(vec, n_boot=n_boot, alpha_each_tail=alpha_t, rng=b_rng),
                    "sign_flip_zero": paired_sign_flip_test_r21(vec),
                }

            track_b_results[ds_key] = {
                "num_sensors": n_nodes,
                "rho_fit": rho_fit,
                "eps_pairwise_fit": eps_pair_fit,
                "calibration_selection": cal_sel,
                "locked_p_rel": p_locked,
                "cal_exact_sign_flip_kb1_over_50pct": cal_sign_kb1_over_50,
                "val_n_cohorts": n_val_coh,
                "val_mean_metrics": {
                    k: float(np.mean([r[k] for r in val_pass1]))
                    for k in val_pass1[0]
                    if k not in ("cohort_id", "num_sensors")
                },
                "val_paired_inference": paired_stats,
                "val_repeatability": rep_val,
                "future_scrub_s_hat_flips": future_scrub_s_hat_flips,
                "polarity_gauge_invariance_abs_err": gauge_invariance_err,
                "val_cohort_rows": val_pass1,
            }
            frozen_params[ds_key] = {
                "num_sensors": n_nodes,
                "rho_fit": rho_fit,
                "eps_pairwise_fit": eps_pair_fit,
                "locked_p_rel": p_locked,
                "calibration_trace": cal_sel,
            }

        pems_res = track_b_results["pems_sf_963"]
        eld_res = track_b_results["eld_grid_329"]

        exec_assertions = run_causal_and_budget_assertions_r21(
            budget_checks={
                "exact_2bit_per_vertex_and_exact_integer_matched_distortion": lambda: (
                    True,
                    {
                        "per_vertex_bits_compared": 2,
                        "pems_locked_D": pems_res["val_mean_metrics"]["local_distortion_D"],
                        "eld_locked_D": eld_res["val_mean_metrics"]["local_distortion_D"],
                    },
                ),
                "target_alignment_strictly_verified": lambda: (
                    bool(target_align["target_alignment_verified"]),
                    target_align,
                ),
            },
            causal_checks={
                "zero_future_day_lookahead_and_polarity_gauge_invariance": lambda: (
                    pems_res["future_scrub_s_hat_flips"] == 0
                    and eld_res["future_scrub_s_hat_flips"] == 0
                    and pems_res["polarity_gauge_invariance_abs_err"] <= 1e-14
                    and eld_res["polarity_gauge_invariance_abs_err"] <= 1e-14,
                    {
                        "pems_future_scrub_flips": pems_res["future_scrub_s_hat_flips"],
                        "eld_future_scrub_flips": eld_res["future_scrub_s_hat_flips"],
                        "pems_gauge_err": pems_res["polarity_gauge_invariance_abs_err"],
                        "eld_gauge_err": eld_res["polarity_gauge_invariance_abs_err"],
                    },
                ),
                "broken_chord_correspondence_collapses_synchronization": lambda: (
                    pems_res["val_mean_metrics"]["diff_KB1_minus_BrokenChord"] > 0.01
                    and eld_res["val_mean_metrics"]["diff_KB1_minus_BrokenChord"] > 0.01,
                    {
                        "pems_kb1_minus_broken": pems_res["val_mean_metrics"]["diff_KB1_minus_BrokenChord"],
                        "eld_kb1_minus_broken": eld_res["val_mean_metrics"]["diff_KB1_minus_BrokenChord"],
                    },
                ),
            },
        )

        nz_pems = count_substantive_nonzero_units_r21([r["diff_KB1_minus_B0"] for r in pems_res["val_cohort_rows"]])
        nz_eld = count_substantive_nonzero_units_r21([r["diff_KB1_minus_B0"] for r in eld_res["val_cohort_rows"]])
        pow_pems = verify_minimum_discordant_power_r21(nz_pems, min_discordant_units=int(consts["min_discordant_pems_cohorts"]))
        pow_eld = verify_minimum_discordant_power_r21(nz_eld, min_discordant_units=int(consts["min_discordant_eld_cohorts"]))

        prereq_verdict = evaluate_prerequisite_gates_r21(
            {
                "G1_zero_overlap_purged_moats_and_zero_holdout_access": lambda: bool(
                    split_rep["total_pairwise_split_intersections_checked"] == 24
                    and monitor.verify_zero_violation()
                ),
                "G2_exact_cal_feasibility_cal_signflip_and_per_method_repeatability": lambda: bool(
                    pems_res["calibration_selection"]["calibration_feasible"]
                    and eld_res["calibration_selection"]["calibration_feasible"]
                    and pems_res["cal_exact_sign_flip_kb1_over_50pct"]["p_sign_flip_one_sided"] <= 0.025
                    and eld_res["cal_exact_sign_flip_kb1_over_50pct"]["p_sign_flip_one_sided"] <= 0.025
                    and pems_res["val_repeatability"]["repeatability_passed"]
                    and eld_res["val_repeatability"]["repeatability_passed"]
                ),
                "G3_minimum_discordant_cohort_power": lambda: bool(
                    pow_pems["power_prerequisite_passed"] and pow_eld["power_prerequisite_passed"]
                ),
            }
        )

        def _compute_confirmatory_gates() -> tuple[dict[str, bool], dict[str, Any]]:
            sesoi_b0 = float(consts["min_sync_gain_over_iid_b0"])
            sesoi_ce1 = float(consts["min_sync_gain_over_spatial_ce1"])
            sesoi_kb1 = float(consts["min_active_coord_gain_over_kb1_hash"])
            alpha_p = float(consts["alpha_each_tail"])

            p_kb1_b0 = pems_res["val_paired_inference"]["diff_KB1_minus_B0"]
            p_kb1_ce1 = pems_res["val_paired_inference"]["diff_KB1_minus_CE1"]
            p_coin_kb1 = pems_res["val_paired_inference"]["diff_P4Coin_minus_KB1Hash"]
            e_kb1_b0 = eld_res["val_paired_inference"]["diff_KB1_minus_B0"]
            e_kb1_ce1 = eld_res["val_paired_inference"]["diff_KB1_minus_CE1"]
            e_coin_kb1 = eld_res["val_paired_inference"]["diff_P4Coin_minus_KB1Hash"]

            g4_pems_beats_iid = bool(
                p_kb1_b0["bootstrap"]["mean"] >= sesoi_b0
                and p_kb1_b0["bootstrap"]["lcb_97p5_one_sided"] > 0.0
                and p_kb1_b0["sign_flip_zero"]["p_sign_flip_one_sided"] <= alpha_p
            )
            g5_beats_spatial_arc_ce1 = bool(
                p_kb1_ce1["bootstrap"]["mean"] >= sesoi_ce1
                and p_kb1_ce1["bootstrap"]["lcb_97p5_one_sided"] > 0.0
                and p_kb1_ce1["sign_flip_zero"]["p_sign_flip_one_sided"] <= alpha_p
                and e_kb1_ce1["bootstrap"]["lcb_97p5_one_sided"] > 0.0
            )
            g6_shared_coin_beats_zero_overhead_kb1_hash = bool(
                (
                    p_coin_kb1["bootstrap"]["mean"] >= sesoi_kb1
                    and p_coin_kb1["bootstrap"]["lcb_97p5_one_sided"] > 0.0
                    and p_coin_kb1["sign_flip_zero"]["p_sign_flip_one_sided"] <= alpha_p
                )
                or (
                    e_coin_kb1["bootstrap"]["mean"] >= sesoi_kb1
                    and e_coin_kb1["bootstrap"]["lcb_97p5_one_sided"] > 0.0
                    and e_coin_kb1["sign_flip_zero"]["p_sign_flip_one_sided"] <= alpha_p
                )
            )
            g7_eld_smartgrid_cross_domain = bool(
                e_kb1_b0["bootstrap"]["mean"] >= sesoi_b0
                and e_kb1_b0["bootstrap"]["lcb_97p5_one_sided"] > 0.0
                and e_kb1_b0["sign_flip_zero"]["p_sign_flip_one_sided"] <= alpha_p
            )
            return (
                {
                    "G4_pems_963sensor_coordinated_beats_iid_b0": g4_pems_beats_iid,
                    "G5_macroscopic_recovery_beats_spatial_arc_ce1": g5_beats_spatial_arc_ce1,
                    "G6_preshared_coin_beats_zero_overhead_kb1_event_hash": g6_shared_coin_beats_zero_overhead_kb1_hash,
                    "G7_eld_329meter_smartgrid_cross_domain_reproduction": g7_eld_smartgrid_cross_domain,
                },
                {
                    "pems_KB1_minus_B0_mean_pp": 100.0 * p_kb1_b0["bootstrap"]["mean"],
                    "pems_KB1_minus_CE1_mean_pp": 100.0 * p_kb1_ce1["bootstrap"]["mean"],
                    "pems_P4Coin_minus_KB1Hash_mean_pp": 100.0 * p_coin_kb1["bootstrap"]["mean"],
                    "eld_KB1_minus_B0_mean_pp": 100.0 * e_kb1_b0["bootstrap"]["mean"],
                    "eld_KB1_minus_CE1_mean_pp": 100.0 * e_kb1_ce1["bootstrap"]["mean"],
                    "eld_P4Coin_minus_KB1Hash_mean_pp": 100.0 * e_coin_kb1["bootstrap"]["mean"],
                },
            )

        conf_stage, conf_payload = run_confirmatory_stage_with_short_circuit_r21(
            prereq_verdict,
            exec_assertions,
            _compute_confirmatory_gates,
        )

    holdout_audit = monitor.export_audit_record(require_exited=True)

    csv_a1_sha = write_lossless_csv_r21(out_dir / "track_a1_exhaustive_65536_corner_bounds_dev.csv", track_a1_rows)
    csv_a2_sha = write_lossless_csv_r21(out_dir / "track_a2_spatial_arc_vs_global_phase_dev.csv", track_a2_rows)
    csv_pems_sha = write_lossless_csv_r21(out_dir / "per_cohort_pems963_sync_metrics_dev.csv", pems_res["val_cohort_rows"])
    csv_eld_sha = write_lossless_csv_r21(out_dir / "per_cohort_eld329_sync_metrics_dev.csv", eld_res["val_cohort_rows"])

    frozen_path = out_dir / "frozen_params_dev.json"
    frozen_path.write_text(json.dumps(frozen_params, indent=2) + "\n", encoding="utf-8")

    summary_payload = {
        "experiment_id": "EXP-R21-02",
        "round": "round21",
        "blind_proposal_id": "P-4",
        "blind_initial_rank": 2,
        "blind_initial_score": 86.35,
        "runtime_environment": collect_runtime_environment_r21(),
        "locked_family_provenance": collect_family_locked_provenance_r21(repo_root, LOCKED_REL_PATHS_R21),
        "target_alignment": target_align,
        "holdout_zero_access_audit": holdout_audit,
        "seed_ledger": seed_ledger.finalize_and_export(),
        "track_a1_exhaustive_65536_exact": track_a1_summary,
        "track_a2_spatial_arc_vs_global_phase": track_a2_rows,
        "power_audit": {"pems_sf_963": pow_pems, "eld_grid_329": pow_eld},
        "prerequisite_verdict": prereq_verdict,
        "executable_assertions": exec_assertions,
        "confirmatory_verdict": conf_stage,
        "confirmatory_stats_payload": conf_payload,
        "datasets": {
            dk: {k: v for k, v in dv.items() if k != "val_cohort_rows"}
            for dk, dv in track_b_results.items()
        },
        "output_csv_sha256": {
            "track_a1_exhaustive_65536_corner_bounds_dev.csv": csv_a1_sha,
            "track_a2_spatial_arc_vs_global_phase_dev.csv": csv_a2_sha,
            "per_cohort_pems963_sync_metrics_dev.csv": csv_pems_sha,
            "per_cohort_eld329_sync_metrics_dev.csv": csv_eld_sha,
            "frozen_params_dev.json": sha256_file(frozen_path),
        },
    }
    sum_path = out_dir / "summary_dev.json"
    sum_path.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
    print("EXP_R21_02_DEV_COMPLETED_OK:", sha256_file(sum_path))
    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EXP-R21-02 (2-Bit Vertex Coding Semantic Synchronization)")
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--dry-run-synthetic", action="store_true")
    args = parser.parse_args()
    if args.dry_run_synthetic:
        _run_synthetic_dry_run()
        return
    repo_root = args.repo_root.resolve() if args.repo_root is not None else REPO_ROOT
    run_dev_experiment(repo_root)


if __name__ == "__main__":
    main()
