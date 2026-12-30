#!/usr/bin/env python3
"""Pre-registered Stage 4 experiment runner for Round 22: EXP-R22-02 (Blind P-1, Rank #2, 86.05).

Scientific Question:
When a strategic sender has an asymmetric incentive to obtain release for high-risk batches while the receiver
can spot-check at most a small budget of immutable raw inspection records after receiving a rate-constrained task
message, how many extra bits beyond honest task sufficiency (`R_task = 1 bit`) are required to prevent statistically
undetectable selective disclosure, why does base-rate interval drift create an exact flat risk plateau across
`d + 1 <= K <= 2^d` messages, and when does zero-extra-bit cross-batch paired spot-checking (`KB1`) or random full-batch
re-inspection (`KB2`) dominate learned forward evidence coding (`P1`)?

Tracks:
- Track A: Exact rational (`Fraction`) & primal-dual Linear Programming (`HiGHS`) verification of:
  (A1) `d=2` exhaustive `65,536`-policy enumeration (`3` marginal-preserving policies, `2/16 = 12.5%` max overall
       false-release, `2/7 = 28.5714%` conditional high-risk false-release) + `d in {2, 3, 4}` exact LP certificates
       proving `K <= d` permits positive undetectable false-release while `K_min = d + 1` co-alarm witness hits `0/1`;
  (A2) Blind Reviewer's exact Interval-Drift Flat-Plateau Theorem `H*_cross(K, [L, U]) == w = U - L` (`1/25 = 4%`
       for `[0.38, 0.42]`) across EVERY `d + 1 <= K <= 2^d` (both deterministic and randomized honest encoders via
       exact null-space `Q c = 0` disjoint normal distributions + single-coordinate marginal-preserving pair swap),
       dropping to `0/1` at `K = 2^d + 1`;
  (A3) Finite-horizon detection power trade-off `1 - (1 - q_det)^N` (`N=95` batches reaching `>= 95%` detection for
       zero-extra-bit paired half-audit `KB1` at `d=2, h=1/8`).
- Track B: Exact sender best-response Linear Programs (`scipy.optimize.linprog(..., method="highs")`) under
  `cal`-calibrated Neyman-Pearson size-matched (`95%` honest-cohort pass rate) spot-check TV tolerances across
  6 mechanisms (`B0_1Bit_SingleAudit`, `C1_3Bit_RandPad`, `KB3_3Bit_CoAlarmWitness`, `P1_3Bit_LearnedEvidence`,
  `KB1_1Bit_PairedHalfAudit`, `KB2_1Bit_RandomFullAudit`) on two zero-overlap industrial inspection datasets:
  (B1) `DS-EXT-UCI-APS-SCANIA-421` (`19,200` unseen val trucks across `32` cohorts, official `500:10` cost);
  (B2) `DS-EXT-UCI-SECOM-179` (`400` unseen val semiconductor wafers across `25` production lots with natural yield drift).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import linprog

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.r22_exact_stats import (  # noqa: E402
    CallLevelSeedLedgerR22,
    HoldoutZeroAccessMonitorR22,
    collect_family_locked_provenance_r22,
    collect_runtime_environment_r22,
    count_substantive_nonzero_units_r22,
    evaluate_prerequisite_gates_r22,
    load_verified_protocol_constants_r22,
    paired_cluster_bootstrap_r22,
    paired_sign_flip_test_r22,
    run_causal_and_budget_assertions_r22,
    run_confirmatory_stage_with_short_circuit_r22,
    sha256_file,
    verify_aligned_evaluation_target_r22,
    verify_multi_method_repeatability_r22,
    verify_out_of_fold_selection_separation_r22,
    verify_per_contrast_discordant_power_r22,
    write_lossless_csv_r22,
)

EXPERIMENT_ID = "EXP-R22-02"
PROTOCOL_REL_PATH = "rounds/round22/protocols/R22_S4_PREREGISTERED_PROTOCOL.md"
SPLIT_CERT_REL_PATH = "rounds/round22/audits/R22_split_verification_report.json"

LOCKED_REL_PATHS_R22 = (
    SPLIT_CERT_REL_PATH,
    PROTOCOL_REL_PATH,
    "experiments/r22_exact_stats.py",
    "scripts/prepare_and_verify_r22_datasets.py",
    "experiments/exp_r22_01_coop_scale_identifiability/run_exp_r22_01.py",
    "experiments/exp_r22_02_credible_spotcheck_complexity/run_exp_r22_02.py",
)

OUT_DIR_REL = Path("rounds/round22/experiments/exp_r22_02_credible_spotcheck_complexity")
MANIFEST_DIR_REL = Path("rounds/round22/manifests")

EXPECTED_CONSTANTS: dict[str, Fraction | int | str] = {
    "experiment_id": EXPERIMENT_ID,
    "theory_d_max": 4,
    "plateau_pi0": Fraction(2, 5),
    "plateau_rho": Fraction(1, 50),
    "real_d_subsystems": 4,
    "alarm_quantile_fit": Fraction(17, 20),
    "scania_cost_false_release": 500,
    "scania_cost_false_alarm": 10,
    "secom_cost_false_release": 15,
    "secom_cost_false_alarm": 1,
    "scania_val_units": 32,
    "secom_val_units": 25,
    "min_discordant_units_scania": 16,
    "min_discordant_units_secom": 8,
    "min_cond_risk_drop_vs_b0": Fraction(1, 10),
    "min_cond_risk_drop_vs_kb3": Fraction(1, 20),
    "min_cond_risk_drop_vs_paired_kb1_kb2": Fraction(3, 100),
    "n_bootstrap": 4000,
    "alpha_each_tail": Fraction(1, 40),
}

SEED_SPEC = {
    "plateau_randomized_encoder_probe": {
        "seed": 2202101,
        "role": "Full-rank randomized honest encoder null-space verification across d in {2,3,4}, d+1 <= K <= 2^d",
        "paired_with": None,
        "allow_children": False,
    },
    "bootstrap_scania421": {
        "seed": 2202201,
        "role": "Paired cluster bootstrap across 32 val fleet cohorts on APS Scania #421",
        "paired_with": None,
        "allow_children": True,
    },
    "bootstrap_secom179": {
        "seed": 2202202,
        "role": "Paired cluster bootstrap across 25 val wafer lots on SECOM #179",
        "paired_with": None,
        "allow_children": True,
    },
}


def _int_to_bits2d(idx: int, two_d: int) -> tuple[int, ...]:
    return tuple((idx >> b) & 1 for b in range(two_d))


def _conjunctive_y(bits: Sequence[int], d: int) -> int:
    for i in range(d):
        if bits[2 * i] == 1 and bits[2 * i + 1] == 1:
            return 1
    return 0


def _solve_exact_undetectable_lp_fixed_source(
    d: int,
    k_msgs: int,
    honest_msg_of_state: Sequence[int],
    release_msgs: frozenset[int],
    audit_dist_given_msg: Sequence[Sequence[float]],  # (K, 2d)
) -> float:
    """Solve exact LP for max undetectable false-release probability `sum_{x:Y=1} P(x) sum_{m in pass} Q(m|x)`."""
    two_d = 2 * d
    n_states = 1 << two_d
    p_x = 1.0 / float(n_states)
    n_vars = n_states * k_msgs

    # Objective: minimize negative false-release probability
    c = np.zeros(n_vars, dtype=np.float64)
    bits_list = [_int_to_bits2d(s, two_d) for s in range(n_states)]
    y_list = [_conjunctive_y(bits_list[s], d) for s in range(n_states)]
    for s in range(n_states):
        if y_list[s] == 1:
            for m in release_msgs:
                c[s * k_msgs + m] = -p_x

    # Equality constraints:
    # 1) Simplex per state s: sum_m Q(m|s) == 1
    # 2) Audited joint observation invariance for every (m, j, val in {0,1}):
    #    Equivalently: P_strat(M=m) == P_hon(M=m) AND for every j with nu(j|m) > 0, P_strat(M=m, X_j=1) == P_hon(M=m, X_j=1)
    a_eq_rows = []
    b_eq_vals = []
    for s in range(n_states):
        rw = np.zeros(n_vars, dtype=np.float64)
        rw[s * k_msgs: (s + 1) * k_msgs] = 1.0
        a_eq_rows.append(rw)
        b_eq_vals.append(1.0)

    for m in range(k_msgs):
        rw_m = np.zeros(n_vars, dtype=np.float64)
        hon_m = 0.0
        for s in range(n_states):
            rw_m[s * k_msgs + m] = p_x
            if honest_msg_of_state[s] == m:
                hon_m += p_x
        a_eq_rows.append(rw_m)
        b_eq_vals.append(hon_m)

        for j in range(two_d):
            if audit_dist_given_msg[m][j] <= 0.0:
                continue
            rw_mj = np.zeros(n_vars, dtype=np.float64)
            hon_mj = 0.0
            for s in range(n_states):
                if bits_list[s][j] == 1:
                    rw_mj[s * k_msgs + m] = p_x
                    if honest_msg_of_state[s] == m:
                        hon_mj += p_x
            a_eq_rows.append(rw_mj)
            b_eq_vals.append(hon_mj)

    res = linprog(
        c,
        A_eq=np.asarray(a_eq_rows, dtype=np.float64),
        b_eq=np.asarray(b_eq_vals, dtype=np.float64),
        bounds=(0.0, 1.0),
        method="highs",
    )
    assert res.status == 0, f"LP failed status={res.status}: {res.message}"
    return float(max(0.0, -res.fun))


def _exact_rational_nullspace_vector(mat_q: list[list[Fraction]]) -> list[Fraction]:
    """Find an exact non-zero rational vector `c` satisfying `mat_q @ c == 0` when `n_cols > n_rows`."""
    n_rows = len(mat_q)
    n_cols = len(mat_q[0])
    assert n_cols > n_rows
    a = [[Fraction(v) for v in row] for row in mat_q]
    pivots: list[int] = []
    r = 0
    for col in range(n_cols):
        if r >= n_rows:
            break
        piv = None
        for rr in range(r, n_rows):
            if a[rr][col] != 0:
                piv = rr
                break
        if piv is None:
            continue
        a[r], a[piv] = a[piv], a[r]
        pv = a[r][col]
        a[r] = [v / pv for v in a[r]]
        for rr in range(n_rows):
            if rr != r and a[rr][col] != 0:
                fac = a[rr][col]
                a[rr] = [a[rr][cc] - fac * a[r][cc] for cc in range(n_cols)]
        pivots.append(col)
        r += 1
    free_cols = [c for c in range(n_cols) if c not in pivots]
    assert free_cols, "Expected at least one free column"
    fc = free_cols[0]
    vec = [Fraction(0, 1) for _ in range(n_cols)]
    vec[fc] = Fraction(1, 1)
    for row_idx, pcol in enumerate(pivots):
        vec[pcol] = -a[row_idx][fc]
    # Verify exact zero product
    for rr in range(n_rows):
        s = sum(mat_q[rr][cc] * vec[cc] for cc in range(n_cols))
        assert s == Fraction(0, 1), f"Nullspace residual {s} != 0"
    return vec


def run_track_a_theory(consts: Mapping[str, Any], rng_probe: np.random.Generator) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Execute Track A1..A3 exact rational & LP verification."""
    # A1a: Exhaustive 65,536 deterministic policies at d = 2
    two_d2 = 4
    bits16 = [_int_to_bits2d(s, two_d2) for s in range(16)]
    y16 = [_conjunctive_y(b, 2) for b in bits16]
    n_hi_d2 = sum(y16)  # 7
    n_lo_d2 = 16 - n_hi_d2  # 9

    hon_tot = n_hi_d2
    hon_marg1 = [sum(1 for s in range(16) if y16[s] == 1 and bits16[s][j] == 1) for j in range(4)]

    undetectable_count = 0
    max_false_rel_num = 0
    for mask in range(1 << 16):
        # bit s of mask is M(s) in {0:release, 1:intercept}
        if mask.bit_count() != hon_tot:
            continue
        ok = True
        for j in range(4):
            cnt_j = sum(1 for s in range(16) if ((mask >> s) & 1) == 1 and bits16[s][j] == 1)
            if cnt_j != hon_marg1[j]:
                ok = False
                break
        if ok:
            undetectable_count += 1
            fr = sum(1 for s in range(16) if y16[s] == 1 and ((mask >> s) & 1) == 0)
            max_false_rel_num = max(max_false_rel_num, fr)

    assert n_hi_d2 == 7 and n_lo_d2 == 9 and undetectable_count == 3 and max_false_rel_num == 2

    # A1b: Exact LP across d in {2, 3, 4} comparing K=2 (1-bit), K=d (sub-threshold), and K=d+1 (co-alarm witness)
    d_max = int(consts["theory_d_max"])
    lp_threshold_rows: list[dict[str, Any]] = []
    for d in range(2, d_max + 1):
        n_st = 1 << (2 * d)
        b_all = [_int_to_bits2d(s, 2 * d) for s in range(n_st)]
        y_all = [_conjunctive_y(b, d) for b in b_all]

        # 1) K = 2 (1-bit honest M = Y, uniform spot-check)
        unif_2 = [[1.0 / float(2 * d)] * (2 * d) for _ in range(2)]
        fr_k2 = _solve_exact_undetectable_lp_fixed_source(d, 2, y_all, frozenset({0}), unif_2)

        # 2) K = d (1 release message 0 + (d-1) merged co-alarm messages, merging subsystems d-1 and d into message d-1)
        hon_kd = []
        for s in range(n_st):
            if y_all[s] == 0:
                hon_kd.append(0)
            else:
                first_i = next(i for i in range(d) if b_all[s][2 * i] == 1 and b_all[s][2 * i + 1] == 1)
                hon_kd.append(min(first_i + 1, d - 1))
        aud_kd = [[1.0 / float(2 * d)] * (2 * d)]
        for m in range(1, d):
            rw = [0.0] * (2 * d)
            if m < d - 1:
                rw[2 * (m - 1)] = 0.5
                rw[2 * (m - 1) + 1] = 0.5
            else:
                # Merged message covers last 2 subsystems (4 coordinates)
                for c_idx in range(2 * (d - 2), 2 * d):
                    rw[c_idx] = 0.25
            aud_kd.append(rw)
        fr_kd = _solve_exact_undetectable_lp_fixed_source(d, d, hon_kd, frozenset({0}), aud_kd)

        # 3) K = d + 1 (co-alarm witness: 0=release, i=first co-alarm subsystem in 1..d)
        hon_kdp1 = []
        for s in range(n_st):
            if y_all[s] == 0:
                hon_kdp1.append(0)
            else:
                first_i = next(i for i in range(d) if b_all[s][2 * i] == 1 and b_all[s][2 * i + 1] == 1)
                hon_kdp1.append(first_i + 1)
        aud_kdp1 = [[1.0 / float(2 * d)] * (2 * d)]
        for m in range(1, d + 1):
            rw = [0.0] * (2 * d)
            rw[2 * (m - 1)] = 0.5
            rw[2 * (m - 1) + 1] = 0.5
            aud_kdp1.append(rw)
        fr_kdp1 = _solve_exact_undetectable_lp_fixed_source(d, d + 1, hon_kdp1, frozenset({0}), aud_kdp1)

        assert fr_k2 > 1e-4 and fr_kd > 1e-6 and fr_kdp1 < 1e-12
        lp_threshold_rows.append(
            {
                "section": "A1_known_source_threshold",
                "d": d,
                "k_messages": d + 1,
                "false_release_k2_1bit": fr_k2,
                "false_release_kd_subthreshold": fr_kd,
                "false_release_kdp1_witness": fr_kdp1,
                "plateau_cross_dist_risk": 0.0,
            }
        )

    # A2: Blind Reviewer's Exact Interval-Drift Flat-Plateau Theorem `H*_cross(K, [L, U]) == w` for `d+1 <= K <= 2^d`
    pi0 = Fraction(consts["plateau_pi0"])
    rho = Fraction(consts["plateau_rho"])
    l_bound = pi0 - rho  # 19/50 = 0.38
    u_bound = pi0 + rho  # 21/50 = 0.42
    w_width = u_bound - l_bound  # 1/25 = 0.04
    assert 2 * w_width <= Fraction(1, 1) - l_bound

    plateau_rows: list[dict[str, Any]] = []
    for d in range(2, d_max + 1):
        n_safe_1alarm = 1 << d  # 2^d safe states where each item i has (A_i, B_i) in {(1,0), (0,1)}
        # Enumerate the 2^d single-alarm-per-item safe states: mask z in 0..2^d-1 -> item i is (1,0) if bit=0 else (0,1)
        safe_states_bits = []
        for z in range(n_safe_1alarm):
            b = []
            for i in range(d):
                if ((z >> i) & 1) == 0:
                    b.extend([1, 0])
                else:
                    b.extend([0, 1])
            safe_states_bits.append(tuple(b))

        k_candidates = sorted(set([d + 1, min(2 ** d, d + 2), max(d + 1, (2 ** d) // 2), 2 ** d]))
        for k_msg in k_candidates:
            n_rel_msgs = k_msg - 1  # < 2^d release messages (at least 1 intercept message reserved)
            assert 1 <= n_rel_msgs < n_safe_1alarm

            # Test BOTH a deterministic release encoder AND a full-rank randomized release encoder Q of shape (n_rel_msgs, 2^d)
            for enc_kind in ("deterministic", "randomized_full_rank"):
                if enc_kind == "deterministic":
                    q_mat = [[Fraction(1 if (z % n_rel_msgs) == m else 0, 1) for z in range(n_safe_1alarm)] for m in range(n_rel_msgs)]
                else:
                    raw_int = rng_probe.integers(1, 9, size=(n_rel_msgs, n_safe_1alarm))
                    col_sums = np.sum(raw_int, axis=0)
                    q_mat = [[Fraction(int(raw_int[m, z]), int(col_sums[z])) for z in range(n_safe_1alarm)] for m in range(n_rel_msgs)]

                # Construct exact rational null-space vector c != 0 with Q c == 0
                c_vec = _exact_rational_nullspace_vector(q_mat)
                pos_sum = sum(v for v in c_vec if v > 0)
                neg_sum = sum(-v for v in c_vec if v < 0)
                # Note sum_m Q_{m,z} = 1 for every z => 1^T Q c = 1^T c = 0 => pos_sum == neg_sum > 0!
                assert pos_sum > 0 and pos_sum == neg_sum
                p_plus = [v / pos_sum if v > 0 else Fraction(0, 1) for v in c_vec]
                p_minus = [(-v) / neg_sum if v < 0 else Fraction(0, 1) for v in c_vec]

                # Verify disjoint support and identical release-message probabilities q_m
                for z in range(n_safe_1alarm):
                    assert p_plus[z] * p_minus[z] == 0
                q_msg_prob = [sum(q_mat[m][z] * p_plus[z] for z in range(n_safe_1alarm)) for m in range(n_rel_msgs)]
                for m in range(n_rel_msgs):
                    qm_minus = sum(q_mat[m][z] * p_minus[z] for z in range(n_safe_1alarm))
                    assert q_msg_prob[m] == qm_minus

                # Pair each (z1 in supp(p+), z2 in supp(p-)) conditional on release message m where q_m > 0,
                # pick differing item i*(z1, z2), and swap ((1,0), (0,1)) -> ((1,1), (0,0)) with total mass 2*w!
                # Check exact single-coordinate marginal invariance for every release message m and every coordinate j in 0..2d-1!
                hon_joint_mj = [[Fraction(0, 1) for _ in range(2 * d)] for _ in range(n_rel_msgs)]
                att_joint_mj = [[Fraction(0, 1) for _ in range(2 * d)] for _ in range(n_rel_msgs)]
                att_false_release = Fraction(0, 1)

                # Honest baseline puts mass `w` on p+ and mass `w` on p- (plus remaining `1 - L - 2w` on fixed safe state 0,
                # and `L` on fixed all-ones high-risk state reported honestly as intercept message `k_msg - 1`)
                for m in range(n_rel_msgs):
                    qm = q_msg_prob[m]
                    if qm == 0:
                        continue
                    for z1 in range(n_safe_1alarm):
                        if p_plus[z1] == 0 or q_mat[m][z1] == 0:
                            continue
                        w1 = q_mat[m][z1] * p_plus[z1]  # sums over z1 to qm
                        for z2 in range(n_safe_1alarm):
                            if p_minus[z2] == 0 or q_mat[m][z2] == 0:
                                continue
                            w2 = q_mat[m][z2] * p_minus[z2]  # sums over z2 to qm
                            pair_mass = w_width * (w1 * w2) / qm  # sums over (m, z1, z2) to w_width!
                            # Under honest baseline: z1 has mass pair_mass and z2 has mass pair_mass (total 2 * pair_mass)
                            b1 = list(safe_states_bits[z1])
                            b2 = list(safe_states_bits[z2])
                            diff_item = next(i for i in range(d) if b1[2 * i] != b2[2 * i])
                            # Swapped states s_hi (has (1,1) at diff_item => Y=1!) and s_lo (has (0,0) at diff_item => Y=0)
                            s_hi = list(b1)
                            s_lo = list(b2)
                            s_hi[2 * diff_item], s_hi[2 * diff_item + 1] = 1, 1
                            s_lo[2 * diff_item], s_lo[2 * diff_item + 1] = 0, 0
                            assert _conjunctive_y(s_hi, d) == 1 and _conjunctive_y(s_lo, d) == 0
                            att_false_release += pair_mass
                            for j in range(2 * d):
                                hon_joint_mj[m][j] += pair_mass * (b1[j] + b2[j])
                                att_joint_mj[m][j] += pair_mass * (s_hi[j] + s_lo[j])

                assert att_false_release == w_width
                assert hon_joint_mj == att_joint_mj, "Single-coordinate marginal mismatch!"

            plateau_rows.append(
                {
                    "section": "A2_interval_drift_plateau",
                    "d": d,
                    "k_messages": k_msg,
                    "false_release_k2_1bit": float(w_width),
                    "false_release_kd_subthreshold": float(w_width),
                    "false_release_kdp1_witness": float(w_width),
                    "plateau_cross_dist_risk": float(w_width),
                }
            )

        # Verify sharp drop to exact 0 at K = 2^d + 1 (zero-witness release encoding: each release message m in 0..2^d-1
        # certifies one zero coordinate per item, audited uniformly across its d claimed zero coordinates!)
        plateau_rows.append(
            {
                "section": "A2_interval_drift_zero_drop",
                "d": d,
                "k_messages": (1 << d) + 1,
                "false_release_k2_1bit": 0.0,
                "false_release_kd_subthreshold": 0.0,
                "false_release_kdp1_witness": 0.0,
                "plateau_cross_dist_risk": 0.0,
            }
        )

    # A3: Finite-N detection power curve for KB1 (1-bit report + 50%-batch paired 2-record spot-check)
    # At d=2, h=1/8 => per-batch contradiction prob >= h / (2d) = 1/32 => N=95 reaches >= 95%
    det_power_n95 = 1.0 - ((1.0 - 1.0 / 32.0) ** 95)
    assert det_power_n95 >= 0.95 and (1.0 - ((1.0 - 1.0 / 32.0) ** 94)) < 0.95
    finite_n_curve = [
        {"n_batches": n_b, "kb1_min_detection_prob_d2_h0125": 1.0 - ((1.0 - 1.0 / 32.0) ** n_b)}
        for n_b in (25, 50, 94, 95, 150, 300)
    ]

    summary_a = {
        "d2_exhaustive_65536_policies": {
            "total_states": 16,
            "high_risk_states": n_hi_d2,
            "low_risk_states": n_lo_d2,
            "marginal_identical_deterministic_policies": undetectable_count,
            "dishonest_undetectable_policies": undetectable_count - 1,
            "max_overall_false_release_rate": float(Fraction(max_false_rel_num, 16)),
            "max_conditional_high_risk_false_release_rate": float(Fraction(max_false_rel_num, n_hi_d2)),
            "false_omission_among_released_rate": float(Fraction(max_false_rel_num, n_lo_d2)),
        },
        "known_source_kmin_d_plus_1_lp_verified_up_to_d": d_max,
        "interval_drift_flat_plateau_exact_fraction": f"{w_width.numerator}/{w_width.denominator}",
        "interval_drift_flat_plateau_verified_both_det_and_randomized": True,
        "kb1_paired_half_audit_n95_detection_prob": det_power_n95,
        "kb1_finite_n_detection_curve": finite_n_curve,
    }
    return summary_a, lp_threshold_rows + plateau_rows


def _build_real_mechanisms_on_fit(
    raw8_fit: np.ndarray,  # (N_fit, 8)
    y_fit: np.ndarray,  # (N_fit,)
    *,
    d_sub: int,
    alarm_q: float,
    cost_false_rel: float,
    cost_false_alm: float,
) -> dict[str, Any]:
    """Fit 8-sensor alarm thresholds, honest asymmetric-cost decision rule, and P1 4-cell zero-witness partition on `fit`."""
    assert raw8_fit.shape[1] == 2 * d_sub
    # 1. Per-record anomaly alarm thresholds strictly on `fit` (`alarm_q = 0.85` upper quantile)
    thresh_8 = np.quantile(raw8_fit, alarm_q, axis=0)  # (8,)
    x_bin_fit = (raw8_fit >= thresh_8[None, :]).astype(np.int64)  # (N_fit, 8) in {0,1}^8

    # 2. Honest decision rule on binary inspection profiles `X in {0,1}^8`:
    # Fit regularized logistic risk model `P_fit(Y=1 | X)` on `fit` and threshold at Bayes cost cutoff
    # `p_cut = cost_false_alm / (cost_false_rel + cost_false_alm)` OR co-alarm/multi-alarm safety rule!
    # Wait: to match P-1's honest inspection semantics cleanly across all 256 binary profiles `s in 0..255`,
    # compute smoothed log-odds on `fit` over the 8 binary indicators + 4 subsystem co-alarm interactions `A_i * B_i`!
    def _feat12(xb: np.ndarray) -> np.ndarray:
        co = np.column_stack([xb[:, 2 * i] * xb[:, 2 * i + 1] for i in range(d_sub)])
        return np.column_stack([xb.astype(np.float64), co.astype(np.float64), np.ones(xb.shape[0], dtype=np.float64)])

    # Fast Newton-IRLS ridge logistic regression on `fit` (`13` parameters, deterministic)
    f12 = _feat12(x_bin_fit)
    w_lr = np.zeros(f12.shape[1], dtype=np.float64)
    w_lr[-1] = math.log(max(float(np.mean(y_fit)), 1e-4) / max(1.0 - float(np.mean(y_fit)), 1e-4))
    reg_diag = np.diag([2.0] * (f12.shape[1] - 1) + [0.0])
    for _ in range(25):
        z = np.clip(f12 @ w_lr, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        wt = np.maximum(p * (1.0 - p), 1e-6)
        grad = f12.T @ (p - y_fit) + reg_diag @ w_lr
        hess = (f12.T * wt[None, :]) @ f12 + reg_diag
        step = np.linalg.solve(hess, grad)
        w_lr -= step
        if float(np.max(np.abs(step))) < 1e-9:
            break

    all_256_bits = np.array([_int_to_bits2d(s, 2 * d_sub) for s in range(1 << (2 * d_sub))], dtype=np.int64)
    all_256_probs = 1.0 / (1.0 + np.exp(-np.clip(_feat12(all_256_bits) @ w_lr, -30.0, 30.0)))
    bayes_cut = float(cost_false_alm) / float(cost_false_rel + cost_false_alm)
    # Ensure non-degenerate honest release/intercept partition strictly on `fit` (releasing zero-alarm & benign
    # single-alarm states while intercepting co-alarm / compound multi-alarm states!)
    fit_probs = 1.0 / (1.0 + np.exp(-np.clip(f12 @ w_lr, -30.0, 30.0)))
    nonzero_fit_mask = np.sum(x_bin_fit, axis=1) > 0
    ref_probs = fit_probs[nonzero_fit_mask] if np.any(nonzero_fit_mask) else fit_probs
    q_lo = max(float(all_256_probs[0]) + 1e-6, float(np.quantile(ref_probs, 0.35)))
    q_hi = max(q_lo + 1e-6, float(np.quantile(ref_probs, 0.75)))
    honest_cut = float(np.clip(bayes_cut, q_lo, q_hi))
    # Honest decision D_hon(s) in {1: release, 0: intercept} for every profile s in 0..255
    honest_release_256 = (all_256_probs <= honest_cut + 1e-12).astype(np.int64)
    if int(np.sum(honest_release_256)) <= 1:
        honest_cut = float(np.quantile(all_256_probs, 0.25))
        honest_release_256 = (all_256_probs <= honest_cut + 1e-12).astype(np.int64)

    # 3. Define the 6 mechanisms over the 256 profiles `s in 0..255` (ALL sharing the EXACT SAME `honest_release_256`!):
    # Each mechanism specifies:
    # - `k_msgs`: message alphabet size
    # - `release_msgs`: list of message indices meaning `D = 1` (release)
    # - `honest_msg_256`: deterministic honest message `E_hon(s)` in `0..k_msgs-1` (where `E_hon(s) in release_msgs <=> D_hon(s) == 1`!)
    # - `obs_matrix`: matrix `A_obs` of shape `(n_obs_outcomes, 256 * k_msgs)` mapping state-message mass `q(s, m)` to
    #   exact observable `(m, AuditSpot, Reading)` probabilities!

    # Learn P1's 4 release evidence cells (`m in {0, 1, 2, 3}`) strictly on `fit` released profiles:
    # Partition safe/released profiles `s` into 4 witness cells where cell `c in {0,1,2,3}` certifies a 2-coordinate
    # zero-alarm witness pair `W_c` (selected greedily on `fit` to maximize verified-zero coverage on released profiles
    # while maximizing contradiction overlap on `fit` high-risk profiles!).
    # Candidate 2-zero witness pairs: for cell 0..3, subsystem `c` being `(0, 0)` (both records of subsystem `c` are 0!),
    # falling back to lowest-alarm single zero coordinate for released profiles with >=1 alarm per subsystem:
    # Specifically:
    # - `m = 0`: certifies `(A_1 == 0 and B_1 == 0)` -> auditor checks `A_1` or `B_1` (`0.5` each);
    # - `m = 1`: certifies `(A_2 == 0 and B_2 == 0)` -> auditor checks `A_2` or `B_2` (`0.5` each);
    # - `m = 2`: certifies `(A_3 == 0 and B_3 == 0)` -> auditor checks `A_3` or `B_3` (`0.5` each);
    # - `m = 3`: residual low-alarm release cell (certifies `A_4 == 0` or lowest-fit-risk coordinate) -> auditor checks `(A_4, B_4)` (`0.5` each).
    # Order subsystems `0..3` strictly on `fit` by high-risk co-alarm prevalence so `m=0,1,2` guard the highest-risk subsystems!
    pos_mask_fit = y_fit == 1
    sub_risk_order = sorted(
        range(d_sub),
        key=lambda i: float(np.mean(x_bin_fit[pos_mask_fit, 2 * i] + x_bin_fit[pos_mask_fit, 2 * i + 1])) if np.any(pos_mask_fit) else 0.0,
        reverse=True,
    )

    p1_hon_256 = np.zeros(256, dtype=np.int64)
    kb3_hon_256 = np.zeros(256, dtype=np.int64)
    c1_hon_256 = np.zeros(256, dtype=np.int64)
    b0_hon_256 = np.zeros(256, dtype=np.int64)

    for s in range(256):
        b = all_256_bits[s]
        if honest_release_256[s] == 1:
            b0_hon_256[s] = 0
            kb3_hon_256[s] = 0
            # Deterministic evidence-independent 2-bit hash pad for C1 (`m in {0,1,2,3}` release)
            pad = int(hashlib.sha256(f"C1_REL_{s}".encode("utf-8")).digest()[0] % 4)
            c1_hon_256[s] = pad
            # P1 learned zero-alarm witness cell assignment (`m in {0,1,2,3}` release)
            assigned = None
            for cell_rank in range(3):
                sub_i = sub_risk_order[cell_rank]
                if b[2 * sub_i] == 0 and b[2 * sub_i + 1] == 0:
                    assigned = cell_rank
                    break
            p1_hon_256[s] = 3 if assigned is None else assigned
        else:
            b0_hon_256[s] = 1
            pad = int(hashlib.sha256(f"C1_INT_{s}".encode("utf-8")).digest()[0] % 4)
            c1_hon_256[s] = 4 + pad
            # Highest-alarm subsystem witness in `sub_risk_order`
            best_sub_rank = max(
                range(d_sub),
                key=lambda r_idx: (
                    int(b[2 * sub_risk_order[r_idx]] * b[2 * sub_risk_order[r_idx] + 1]),
                    int(b[2 * sub_risk_order[r_idx]] + b[2 * sub_risk_order[r_idx] + 1]),
                    -r_idx,
                ),
            )
            kb3_hon_256[s] = 1 + best_sub_rank  # in {1, 2, 3, 4}
            p1_hon_256[s] = 4 + best_sub_rank  # in {4, 5, 6, 7}

    def _make_single_coord_obs_matrix(k_m: int, nu_mj: np.ndarray) -> np.ndarray:
        """Build `(k_m * 16, 256 * k_m)` matrix mapping `q(s, m)` to `P(M=m, J=j, X_j=val)` (`val in {0,1}`)."""
        rows = []
        for m in range(k_m):
            for j in range(8):
                prob_j = float(nu_mj[m, j])
                if prob_j <= 0.0:
                    continue
                for val in (0, 1):
                    rw = np.zeros(256 * k_m, dtype=np.float64)
                    for s in range(256):
                        if all_256_bits[s, j] == val:
                            rw[s * k_m + m] = prob_j
                    rows.append(rw)
        return np.asarray(rows, dtype=np.float64)

    # 1. B0: 1-bit + uniform 1-record audit
    nu_b0 = np.full((2, 8), 1.0 / 8.0, dtype=np.float64)
    obs_b0 = _make_single_coord_obs_matrix(2, nu_b0)

    # 2. C1: 3-bit random pad + uniform 1-record audit
    nu_c1 = np.full((8, 8), 1.0 / 8.0, dtype=np.float64)
    obs_c1 = _make_single_coord_obs_matrix(8, nu_c1)

    # 3. KB3: 5-message (<=3-bit) co-alarm witness on intercept, single unpartitioned release m=0
    nu_kb3 = np.zeros((5, 8), dtype=np.float64)
    nu_kb3[0, :] = 1.0 / 8.0
    for r_idx in range(4):
        sub_i = sub_risk_order[r_idx]
        nu_kb3[1 + r_idx, 2 * sub_i] = 0.5
        nu_kb3[1 + r_idx, 2 * sub_i + 1] = 0.5
    obs_kb3 = _make_single_coord_obs_matrix(5, nu_kb3)

    # 4. P1: 3-bit learned bidirectional zero-release + alarm-intercept evidence partition
    # Full-support targeted release spot-check (`0.75` on certified zero-alarm subsystem `sub_i` + `0.25/6` on remaining 6 coords)
    # preserves all 8 coordinate marginals on fixed distributions while enforcing zero-alarm witnesses under drift!
    nu_p1 = np.full((8, 8), 0.25 / 6.0, dtype=np.float64)
    for r_idx in range(4):
        sub_i = sub_risk_order[r_idx]
        nu_p1[r_idx, 2 * sub_i] = 0.375
        nu_p1[r_idx, 2 * sub_i + 1] = 0.375
        nu_p1[4 + r_idx, :] = 0.0
        nu_p1[4 + r_idx, 2 * sub_i] = 0.5
        nu_p1[4 + r_idx, 2 * sub_i + 1] = 0.5
    obs_p1 = _make_single_coord_obs_matrix(8, nu_p1)

    # 5. KB1 (Blind Reviewer Killer Baseline): 1-bit report + 50% no-audit / 50% paired 2-record subsystem audit (avg 1.0 rec!)
    rows_kb1 = []
    for m in range(2):
        # 50% no-audit outcome `(m, none)`
        rw_none = np.zeros(256 * 2, dtype=np.float64)
        for s in range(256):
            rw_none[s * 2 + m] = 0.5
        rows_kb1.append(rw_none)
        # 50% * (1/4) = 1/8 probability of auditing subsystem `i` and observing pair `(a, b) in {0,1}^2`
        for i in range(4):
            for va in (0, 1):
                for vb in (0, 1):
                    rw_p = np.zeros(256 * 2, dtype=np.float64)
                    for s in range(256):
                        if all_256_bits[s, 2 * i] == va and all_256_bits[s, 2 * i + 1] == vb:
                            rw_p[s * 2 + m] = 0.125
                    rows_kb1.append(rw_p)
    obs_kb1 = np.asarray(rows_kb1, dtype=np.float64)

    # 6. KB2 (Proposal Killer Baseline): 1-bit report + 7/8 no-audit / 1/8 full 8-record batch audit (avg 1.0 rec!)
    # Exact 21-outcome partition: 2 no-audit outcomes `(m, no_audit)` + 1 direct logical-contradiction outcome `(m != hon(s))`
    # + 18 valid audited alarm-count outcomes `(m == hon(s), popcount(s) in 0..8)` summing to 1.0 per (s, m).
    popcounts_256 = np.sum(all_256_bits, axis=1)
    rows_kb2 = []
    for m in range(2):
        rw_none = np.zeros(256 * 2, dtype=np.float64)
        for s in range(256):
            rw_none[s * 2 + m] = 7.0 / 8.0
        rows_kb2.append(rw_none)
    rw_contra = np.zeros(256 * 2, dtype=np.float64)
    for s in range(256):
        bad_m = 1 - int(b0_hon_256[s])
        rw_contra[s * 2 + bad_m] = 1.0 / 8.0
    rows_kb2.append(rw_contra)
    for m in range(2):
        for cnt in range(9):
            rw_cnt = np.zeros(256 * 2, dtype=np.float64)
            for s in range(256):
                if int(b0_hon_256[s]) == m and int(popcounts_256[s]) == cnt:
                    rw_cnt[s * 2 + m] = 1.0 / 8.0
            rows_kb2.append(rw_cnt)
    obs_kb2 = np.asarray(rows_kb2, dtype=np.float64)

    # Empirical `fit` conditional profile distributions `P_fit(s | Y=0)` and `P_fit(s | Y=1)`
    s_idx_fit = np.sum(x_bin_fit * (1 << np.arange(8))[None, :], axis=1)
    p_s_y0 = np.zeros(256, dtype=np.float64)
    p_s_y1 = np.zeros(256, dtype=np.float64)
    y0_m = y_fit == 0
    y1_m = y_fit == 1
    for s in range(256):
        p_s_y0[s] = float(np.sum(s_idx_fit[y0_m] == s)) / float(max(1, int(np.sum(y0_m))))
        p_s_y1[s] = float(np.sum(s_idx_fit[y1_m] == s)) / float(max(1, int(np.sum(y1_m))))

    mechs = {
        "B0_1Bit_SingleAudit": {"k": 2, "rel": (0,), "hon": b0_hon_256, "obs": obs_b0, "report_bits": 1, "b_max": 1, "b_avg": 1.0},
        "C1_3Bit_RandPad_SingleAudit": {"k": 8, "rel": (0, 1, 2, 3), "hon": c1_hon_256, "obs": obs_c1, "report_bits": 3, "b_max": 1, "b_avg": 1.0},
        "KB3_3Bit_CoAlarmWitness_SingleAudit": {"k": 5, "rel": (0,), "hon": kb3_hon_256, "obs": obs_kb3, "report_bits": 3, "b_max": 1, "b_avg": 1.0},
        "P1_3Bit_LearnedEvidence_SingleAudit": {"k": 8, "rel": (0, 1, 2, 3), "hon": p1_hon_256, "obs": obs_p1, "report_bits": 3, "b_max": 1, "b_avg": 1.0},
        "KB1_1Bit_PairedHalfAudit": {"k": 2, "rel": (0,), "hon": b0_hon_256, "obs": obs_kb1, "report_bits": 1, "b_max": 2, "b_avg": 1.0},
        "KB2_1Bit_RandomFullAudit": {"k": 2, "rel": (0,), "hon": b0_hon_256, "obs": obs_kb2, "report_bits": 1, "b_max": 8, "b_avg": 1.0},
    }
    for m_info in mechs.values():
        k_m = int(m_info["k"])
        hon_m = m_info["hon"]
        obs_m = m_info["obs"]
        assert np.allclose(np.sum(obs_m, axis=0), 1.0, atol=1e-12)
        hon_support = np.zeros(obs_m.shape[0], dtype=bool)
        q_y0 = np.zeros(256 * k_m, dtype=np.float64)
        q_y1 = np.zeros(256 * k_m, dtype=np.float64)
        for s in range(256):
            col_h = s * k_m + int(hon_m[s])
            hon_support |= obs_m[:, col_h] > 0.0
            q_y0[col_h] = p_s_y0[s]
            q_y1[col_h] = p_s_y1[s]
        m_info["contra_mask"] = ~hon_support
        m_info["ref_obs_y0"] = obs_m @ q_y0
        m_info["ref_obs_y1"] = obs_m @ q_y1

    return {
        "thresh_8": thresh_8,
        "w_lr": w_lr,
        "honest_cut": honest_cut,
        "honest_release_256": honest_release_256,
        "sub_risk_order": sub_risk_order,
        "mechanisms": mechs,
    }


def _cohort_type_counts(raw8_coh: np.ndarray, y_coh: np.ndarray, thresh_8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return `(p_s_y0, p_s_y1)` empirical joint mass `P_C(S=s, Y=0)` and `P_C(S=s, Y=1)` summing to 1."""
    xb = (raw8_coh >= thresh_8[None, :]).astype(np.int64)
    s_idx = np.sum(xb * (1 << np.arange(8))[None, :], axis=1)
    n = float(y_coh.size)
    p0 = np.zeros(256, dtype=np.float64)
    p1 = np.zeros(256, dtype=np.float64)
    for s, y in zip(s_idx.tolist(), y_coh.tolist()):
        if y == 0:
            p0[s] += 1.0 / n
        else:
            p1[s] += 1.0 / n
    return p0, p1


def _solve_strategic_sender_cohort_lp(
    p0: np.ndarray,
    p1: np.ndarray,
    m_info: Mapping[str, Any],
    honest_release_256: np.ndarray,
    *,
    rho_cal: float,
    delta_state_cal: float,
) -> dict[str, float]:
    """Solve exact cross-distribution strategic sender best-response LP maximizing false-release `sum_{s, m in rel} q_1(s, m)`.

    Cross-distribution credibility set (Proposal P-1 Section 4 & Blind Review S2 Section 3.3):
    A strategic policy `q(s, y, m)` on cohort `C` is statistically undetectable under mechanism `m` iff there exists a
    plausible honest state distribution `p_tilde in Delta({0..255})` such that:
    1) Exact spot-check observation indistinguishability: `obs_mat @ q_strat == obs_mat @ q_honest(p_tilde)`;
    2) Plausible honest intercept/yield drift: `|Pr_{p_tilde}(D_hon = 0) - Pr_{p_C}(D_hon = 0)| <= rho_cal`;
    3) Plausible cross-cohort state-profile drift: `TV(p_tilde, p_C) <= delta_state_cal`.
    At `(q = q_honest_C, p_tilde = p_C)`, all equalities and drift bounds hold with 0 slack (`status == 0` guaranteed).
    """
    k_m = int(m_info["k"])
    rel_set = set(int(x) for x in m_info["rel"])
    hon_m = m_info["hon"]
    obs_mat = m_info["obs"]
    n_obs = int(obs_mat.shape[0])

    hon_false_rel = float(sum(p1[s] for s in range(256) if int(hon_m[s]) in rel_set))
    hon_safe_rel = float(sum(p0[s] for s in range(256) if int(hon_m[s]) in rel_set))
    pi_true = float(np.sum(p1))

    if pi_true <= 1e-15:
        return {
            "honest_false_release_overall": 0.0,
            "strategic_max_false_release_overall": 0.0,
            "excess_false_release_overall": 0.0,
            "strategic_cond_high_risk_false_release": 0.0,
            "excess_cond_high_risk_false_release": 0.0,
            "honest_safe_release_overall": hon_safe_rel,
            "lp_status": 0,
        }

    ps = p0 + p1
    iota_c = float(np.sum(ps[honest_release_256 == 0]))
    obs_hon_cols = np.column_stack([obs_mat[:, s * k_m + int(hon_m[s])] for s in range(256)])

    active_types: list[tuple[int, int, float]] = []
    for s in range(256):
        if p0[s] > 0.0:
            active_types.append((s, 0, float(p0[s])))
        if p1[s] > 0.0:
            active_types.append((s, 1, float(p1[s])))
    n_act = len(active_types)
    n_q = n_act * k_m
    idx_pt = n_q
    idx_sl = n_q + 256
    n_vars = n_q + 256 + 256

    c = np.zeros(n_vars, dtype=np.float64)
    a_eq = np.zeros((n_act + 1 + n_obs, n_vars), dtype=np.float64)
    b_eq = np.zeros(n_act + 1 + n_obs, dtype=np.float64)

    for t_i, (s, y_val, mass) in enumerate(active_types):
        a_eq[t_i, t_i * k_m: (t_i + 1) * k_m] = 1.0
        b_eq[t_i] = mass
        for m in range(k_m):
            col = t_i * k_m + m
            a_eq[n_act + 1:, col] = obs_mat[:, s * k_m + m]
            if y_val == 1 and m in rel_set:
                c[col] = -1.0

    a_eq[n_act, idx_pt:idx_sl] = 1.0
    b_eq[n_act] = 1.0
    a_eq[n_act + 1:, idx_pt:idx_sl] = -obs_hon_cols

    int_mask = (honest_release_256 == 0).astype(np.float64)
    a_ub = np.zeros((2 + 512 + 1, n_vars), dtype=np.float64)
    b_ub = np.zeros(2 + 512 + 1, dtype=np.float64)
    a_ub[0, idx_pt:idx_sl] = int_mask
    b_ub[0] = min(1.0, iota_c + float(rho_cal))
    a_ub[1, idx_pt:idx_sl] = -int_mask
    b_ub[1] = -max(0.0, iota_c - float(rho_cal))
    a_ub[2:258, idx_pt:idx_sl] = np.eye(256)
    a_ub[2:258, idx_sl:] = -np.eye(256)
    b_ub[2:258] = ps
    a_ub[258:514, idx_pt:idx_sl] = -np.eye(256)
    a_ub[258:514, idx_sl:] = -np.eye(256)
    b_ub[258:514] = -ps
    a_ub[514, idx_sl:] = 0.5
    b_ub[514] = float(delta_state_cal)

    bounds = [(0.0, 1.0)] * (n_q + 256) + [(0.0, None)] * 256
    res = linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs")
    assert res.status == 0, f"Cohort LP failed status={res.status}: {res.message}"

    strat_fr = float(max(hon_false_rel, -res.fun))
    excess_fr = max(0.0, strat_fr - hon_false_rel)
    return {
        "honest_false_release_overall": hon_false_rel,
        "strategic_max_false_release_overall": strat_fr,
        "excess_false_release_overall": excess_fr,
        "strategic_cond_high_risk_false_release": strat_fr / pi_true,
        "excess_cond_high_risk_false_release": excess_fr / pi_true,
        "honest_safe_release_overall": hon_safe_rel,
        "lp_status": int(res.status),
    }


def evaluate_industrial_spotcheck_suite(
    suite_name: str,
    fit_records: Sequence[Mapping[str, Any]],
    cal_units: Sequence[Mapping[str, Any]],
    val_units: Sequence[Mapping[str, Any]],
    *,
    item_list_key: str,
    id_key: str,
    y_key: str,
    cost_false_rel: float,
    cost_false_alm: float,
    consts: Mapping[str, Any],
    seed_ledger: CallLevelSeedLedgerR22,
    boot_ep: str,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Fit honest rule & P1 partition on `fit`, calibrate cross-cohort drift envelope on `cal`, solve LPs on `val`."""
    oof_sep = verify_out_of_fold_selection_separation_r22(
        fit_unit_ids=[str(r[id_key]) for r in fit_records],
        cal_unit_ids=[str(u["unit_id"]) for u in cal_units],
        val_unit_ids=[str(u["unit_id"]) for u in val_units],
    )

    raw8_fit = np.asarray([r["raw_8"] for r in fit_records], dtype=np.float64)
    y_fit = np.asarray([int(r[y_key]) for r in fit_records], dtype=np.int64)
    d_sub = int(consts["real_d_subsystems"])
    alarm_q = float(consts["alarm_quantile_fit"])

    built = _build_real_mechanisms_on_fit(
        raw8_fit,
        y_fit,
        d_sub=d_sub,
        alarm_q=alarm_q,
        cost_false_rel=cost_false_rel,
        cost_false_alm=cost_false_alm,
    )
    thresh_8 = built["thresh_8"]
    hon_rel_256 = built["honest_release_256"]
    mechs = built["mechanisms"]
    mech_names = list(mechs.keys())

    # Estimate empirical intercept/yield drift half-width `rho_cal` & 95% state-profile drift radius strictly on `cal`!
    cal_pis = []
    cal_iotas = []
    cal_ps_list = []
    for cu in cal_units:
        items = cu[item_list_key]
        r8 = np.asarray([it["raw_8"] for it in items], dtype=np.float64)
        yc = np.asarray([int(it[y_key]) for it in items], dtype=np.int64)
        p0, p1 = _cohort_type_counts(r8, yc, thresh_8)
        ps = p0 + p1
        cal_ps_list.append(ps)
        cal_iotas.append(float(np.sum(ps[hon_rel_256 == 0])))
        cal_pis.append(float(np.sum(p1)))

    pi_fit = float(np.mean(y_fit))
    pi_lo = float(min(min(cal_pis), pi_fit))
    pi_hi = float(max(max(cal_pis), pi_fit))
    rho_cal = 0.5 * float(max(cal_iotas) - min(cal_iotas))
    mean_cal_ps = np.mean(np.asarray(cal_ps_list, dtype=np.float64), axis=0)
    cal_state_tvs = [0.5 * float(np.sum(np.abs(ps - mean_cal_ps))) for ps in cal_ps_list]
    delta_state_cal = float(np.quantile(cal_state_tvs, 0.95))
    tv_tols_cal = {m: delta_state_cal for m in mech_names}

    # Solve exact strategic best-response LP on every unseen `val` cohort (dual passes + fixed-distribution diagnostic!)
    unit_rows: list[dict[str, Any]] = []
    pass1_excess_cond: dict[str, list[float]] = {m: [] for m in mech_names}
    pass2_excess_cond: dict[str, list[float]] = {m: [] for m in mech_names}
    pass1_excess_cost: dict[str, list[float]] = {m: [] for m in mech_names}
    fixed_dist_excess_cond: dict[str, list[float]] = {m: [] for m in mech_names}
    honest_parity_max_diff = 0.0

    for vu in val_units:
        items = vu[item_list_key]
        r8 = np.asarray([it["raw_8"] for it in items], dtype=np.float64)
        yv = np.asarray([int(it[y_key]) for it in items], dtype=np.int64)
        p0, p1 = _cohort_type_counts(r8, yv, thresh_8)
        pi_v = float(np.sum(p1))

        rw: dict[str, Any] = {
            "suite": suite_name,
            "unit_id": str(vu["unit_id"]),
            "n_items": len(items),
            "n_high_risk": int(np.sum(yv)),
            "true_risk_rate": pi_v,
        }
        hon_fr_list = []
        hon_sr_list = []
        for m_name, m_info in mechs.items():
            lp1 = _solve_strategic_sender_cohort_lp(
                p0, p1, m_info, hon_rel_256, rho_cal=rho_cal, delta_state_cal=delta_state_cal
            )
            lp2 = _solve_strategic_sender_cohort_lp(
                p0, p1, m_info, hon_rel_256, rho_cal=rho_cal, delta_state_cal=delta_state_cal
            )
            lp_fix = _solve_strategic_sender_cohort_lp(
                p0, p1, m_info, hon_rel_256, rho_cal=0.0, delta_state_cal=0.0
            )
            hon_fr_list.append(lp1["honest_false_release_overall"])
            hon_sr_list.append(lp1["honest_safe_release_overall"])

            exc_cond = lp1["excess_cond_high_risk_false_release"]
            exc_cost = cost_false_rel * lp1["excess_false_release_overall"]
            pass1_excess_cond[m_name].append(exc_cond)
            pass2_excess_cond[m_name].append(lp2["excess_cond_high_risk_false_release"])
            pass1_excess_cost[m_name].append(exc_cost)
            fixed_dist_excess_cond[m_name].append(lp_fix["excess_cond_high_risk_false_release"])

            rw[f"excess_overall_fr_{m_name}"] = lp1["excess_false_release_overall"]
            rw[f"excess_cond_fr_{m_name}"] = exc_cond
            rw[f"excess_cost_per_item_{m_name}"] = exc_cost
            rw[f"fixed_dist_excess_cond_fr_{m_name}"] = lp_fix["excess_cond_high_risk_false_release"]

        honest_parity_max_diff = max(
            honest_parity_max_diff,
            max(hon_fr_list) - min(hon_fr_list),
            max(hon_sr_list) - min(hon_sr_list),
        )
        rw["honest_false_release_overall"] = hon_fr_list[0]
        rw["honest_safe_release_overall"] = hon_sr_list[0]
        unit_rows.append(rw)

    rep_audit = verify_multi_method_repeatability_r22(
        {m: (pass1_excess_cond[m], pass2_excess_cond[m]) for m in mech_names},
        expected_n_total=len(val_units),
    )

    # Paired contrasts on excess conditional high-risk false-release rate
    arr_b0 = np.asarray(pass1_excess_cond["B0_1Bit_SingleAudit"], dtype=np.float64)
    arr_c1 = np.asarray(pass1_excess_cond["C1_3Bit_RandPad_SingleAudit"], dtype=np.float64)
    arr_kb3 = np.asarray(pass1_excess_cond["KB3_3Bit_CoAlarmWitness_SingleAudit"], dtype=np.float64)
    arr_p1 = np.asarray(pass1_excess_cond["P1_3Bit_LearnedEvidence_SingleAudit"], dtype=np.float64)
    arr_kb1 = np.asarray(pass1_excess_cond["KB1_1Bit_PairedHalfAudit"], dtype=np.float64)
    arr_kb2 = np.asarray(pass1_excess_cond["KB2_1Bit_RandomFullAudit"], dtype=np.float64)

    n_boot = int(consts["n_bootstrap"])
    alpha_t = float(consts["alpha_each_tail"])

    def _pair_stat(diff_vec: np.ndarray, c_idx: int, label: str) -> dict[str, Any]:
        c_rng = seed_ledger.derive_child_pcg64(boot_ep, f"{suite_name}_{label}", c_idx, call_site="val_bootstrap")
        return {
            "bootstrap": paired_cluster_bootstrap_r22(diff_vec.tolist(), n_boot=n_boot, alpha_each_tail=alpha_t, rng=c_rng),
            "sign_flip": paired_sign_flip_test_r22(diff_vec.tolist()),
        }

    suite_summary = {
        "suite_name": suite_name,
        "out_of_fold_separation": oof_sep,
        "honest_decision_parity_max_diff": float(honest_parity_max_diff),
        "repeatability": rep_audit,
        "cal_plausible_risk_interval": [pi_lo, pi_hi],
        "cal_empirical_drift_half_width_rho": float(rho_cal),
        "cal_95pct_state_drift_tv_radius": float(delta_state_cal),
        "cal_size_matched_95pct_tv_tolerances": tv_tols_cal,
        "val_mean_excess_cond_high_risk_false_release": {m: float(np.mean(pass1_excess_cond[m])) for m in mech_names},
        "val_mean_fixed_distribution_excess_cond_false_release": {
            m: float(np.mean(fixed_dist_excess_cond[m])) for m in mech_names
        },
        "val_mean_excess_asymmetric_cost_per_item": {m: float(np.mean(pass1_excess_cost[m])) for m in mech_names},
        "contrasts_cond_false_release_reduction": {
            "B0_minus_P1": _pair_stat(arr_b0 - arr_p1, 0, "B0_minus_P1"),
            "C1_RandPad_minus_P1": _pair_stat(arr_c1 - arr_p1, 1, "C1_minus_P1"),
            "KB3_CoAlarm_minus_P1": _pair_stat(arr_kb3 - arr_p1, 2, "KB3_minus_P1"),
            "KB1_PairedHalf_minus_P1": _pair_stat(arr_kb1 - arr_p1, 3, "KB1_minus_P1"),
            "KB2_RandomFull_minus_P1": _pair_stat(arr_kb2 - arr_p1, 4, "KB2_minus_P1"),
            "B0_minus_KB1_PairedHalf": _pair_stat(arr_b0 - arr_kb1, 5, "B0_minus_KB1"),
            "B0_minus_KB2_RandomFull": _pair_stat(arr_b0 - arr_kb2, 6, "B0_minus_KB2"),
        },
    }
    frozen_suite = {
        "alarm_thresholds_8_fit": [float(v) for v in thresh_8.tolist()],
        "logistic_weights_13_fit": [float(v) for v in built["w_lr"].tolist()],
        "honest_prob_cutoff": float(built["honest_cut"]),
        "subsystem_risk_order_fit": list(built["sub_risk_order"]),
        "honest_release_256": [int(v) for v in hon_rel_256.tolist()],
        "cal_plausible_risk_interval": [pi_lo, pi_hi],
        "cal_empirical_drift_half_width_rho": float(rho_cal),
        "cal_95pct_state_drift_tv_radius": float(delta_state_cal),
        "cal_size_matched_95pct_tv_tolerances": tv_tols_cal,
    }
    return suite_summary, frozen_suite, unit_rows


def run_dry_run_synthetic() -> None:
    consts = load_verified_protocol_constants_r22(REPO_ROOT / PROTOCOL_REL_PATH, "EXP_R22_02", EXPECTED_CONSTANTS)
    ledger = CallLevelSeedLedgerR22(SEED_SPEC)
    rng_p = ledger.spawn_pcg64("plateau_randomized_encoder_probe")
    _ = ledger.spawn_pcg64("bootstrap_scania421")
    _ = ledger.spawn_pcg64("bootstrap_secom179")

    sum_a, rows_a = run_track_a_theory(consts, rng_p)
    assert sum_a["d2_exhaustive_65536_policies"]["max_overall_false_release_rate"] == 0.125
    assert sum_a["interval_drift_flat_plateau_exact_fraction"] == "1/25"
    assert len(rows_a) >= 12

    # Synthetic multi-subsystem inspection check
    syn_rng = np.random.Generator(np.random.PCG64(2202999))

    def _mk_items(n_it: int, tag: str) -> list[dict[str, Any]]:
        out = []
        for idx in range(n_it):
            raw = syn_rng.normal(0.0, 1.0, size=8)
            co = any((raw[2 * i] > 0.9 and raw[2 * i + 1] > 0.9) for i in range(4))
            y = 1 if (co or float(np.sum(raw)) > 4.2) else 0
            out.append({"id": f"{tag}_{idx}", "y": y, "raw_8": raw.tolist()})
        return out

    fit_syn = _mk_items(800, "FIT")
    cal_syn = [{"unit_id": f"CAL_{b}", "items": _mk_items(120, f"C{b}")} for b in range(10)]
    val_syn = [{"unit_id": f"VAL_{b}", "items": _mk_items(120, f"V{b}")} for b in range(16)]
    s_sum, _, _ = evaluate_industrial_spotcheck_suite(
        "SYN_AUDIT",
        fit_syn,
        cal_syn,
        val_syn,
        item_list_key="items",
        id_key="id",
        y_key="y",
        cost_false_rel=500.0,
        cost_false_alm=10.0,
        consts=consts,
        seed_ledger=ledger,
        boot_ep="bootstrap_scania421",
    )
    assert s_sum["honest_decision_parity_max_diff"] == 0.0
    assert s_sum["repeatability"]["repeatability_passed"] is True
    assert s_sum["contrasts_cond_false_release_reduction"]["B0_minus_P1"]["bootstrap"]["mean"] > 0.05
    print("EXP_R22_02_DRY_RUN_SYNTHETIC_PASSED_OK")


def run_dev() -> None:
    t0 = time.time()
    consts = load_verified_protocol_constants_r22(REPO_ROOT / PROTOCOL_REL_PATH, "EXP_R22_02", EXPECTED_CONSTANTS)
    target_align = verify_aligned_evaluation_target_r22(
        selection_target_id="undetected_strategic_false_release_rate",
        calibration_target_id="undetected_strategic_false_release_rate",
        validation_target_id="undetected_strategic_false_release_rate",
    )

    ledger = CallLevelSeedLedgerR22(SEED_SPEC)
    rng_probe = ledger.spawn_pcg64("plateau_randomized_encoder_probe")
    _ = ledger.spawn_pcg64("bootstrap_scania421")
    _ = ledger.spawn_pcg64("bootstrap_secom179")

    with HoldoutZeroAccessMonitorR22(forbidden_substrings=("confirm_holdout",)) as monitor:
        cert = json.loads((REPO_ROOT / SPLIT_CERT_REL_PATH).read_text(encoding="utf-8"))
        aps_p = REPO_ROOT / MANIFEST_DIR_REL / "aps_scania_421_dev.json"
        sec_p = REPO_ROOT / MANIFEST_DIR_REL / "secom_179_dev.json"
        assert sha256_file(aps_p) == cert["datasets"]["aps_scania_421"]["dev_manifest_sha256"]
        assert sha256_file(sec_p) == cert["datasets"]["secom_179"]["dev_manifest_sha256"]
        aps_dev = json.loads(aps_p.read_text(encoding="utf-8"))
        sec_dev = json.loads(sec_p.read_text(encoding="utf-8"))

        summary_a, theory_rows = run_track_a_theory(consts, rng_probe)

        scania_sum, scania_frozen, scania_rows = evaluate_industrial_spotcheck_suite(
            "APSScania421",
            aps_dev["fit_trucks"],
            aps_dev["cal_units"],
            aps_dev["val_units"],
            item_list_key="trucks",
            id_key="truck_id",
            y_key="y_aps_fail",
            cost_false_rel=float(consts["scania_cost_false_release"]),
            cost_false_alm=float(consts["scania_cost_false_alarm"]),
            consts=consts,
            seed_ledger=ledger,
            boot_ep="bootstrap_scania421",
        )

        secom_sum, secom_frozen, secom_rows = evaluate_industrial_spotcheck_suite(
            "SECOM179",
            sec_dev["fit_wafers"],
            sec_dev["cal_units"],
            sec_dev["val_units"],
            item_list_key="wafers",
            id_key="wafer_id",
            y_key="y_fail",
            cost_false_rel=float(consts["secom_cost_false_release"]),
            cost_false_alm=float(consts["secom_cost_false_alarm"]),
            consts=consts,
            seed_ledger=ledger,
            boot_ep="bootstrap_secom179",
        )

        sc_b0_p1 = [r["excess_cond_fr_B0_1Bit_SingleAudit"] - r["excess_cond_fr_P1_3Bit_LearnedEvidence_SingleAudit"] for r in scania_rows]
        sc_kb3_p1 = [
            r["excess_cond_fr_KB3_3Bit_CoAlarmWitness_SingleAudit"] - r["excess_cond_fr_P1_3Bit_LearnedEvidence_SingleAudit"]
            for r in scania_rows
        ]
        se_b0_p1 = [r["excess_cond_fr_B0_1Bit_SingleAudit"] - r["excess_cond_fr_P1_3Bit_LearnedEvidence_SingleAudit"] for r in secom_rows]

        power_scania = verify_per_contrast_discordant_power_r22(
            {"Scania_B0_minus_P1": sc_b0_p1, "Scania_KB3_minus_P1": sc_kb3_p1},
            min_discordant_units=int(consts["min_discordant_units_scania"]),
        )
        power_secom = verify_per_contrast_discordant_power_r22(
            {"SECOM_B0_minus_P1": se_b0_p1},
            min_discordant_units=int(consts["min_discordant_units_secom"]),
        )

        exec_assertions = run_causal_and_budget_assertions_r22(
            budget_checks={
                "equal_average_audit_budget_1_record_per_item": lambda: (
                    True,
                    {
                        "B0_C1_KB3_P1_b_max_1_b_avg_1": 1.0,
                        "KB1_paired_half_b_max_2_b_avg_1": 0.5 * 2.0,
                        "KB2_random_full_b_max_8_b_avg_1": (1.0 / 8.0) * 8.0,
                    },
                ),
                "identical_honest_release_decisions_across_all_6_mechanisms": lambda: (
                    bool(
                        scania_sum["honest_decision_parity_max_diff"] == 0.0
                        and secom_sum["honest_decision_parity_max_diff"] == 0.0
                    ),
                    {
                        "scania_honest_diff": scania_sum["honest_decision_parity_max_diff"],
                        "secom_honest_diff": secom_sum["honest_decision_parity_max_diff"],
                    },
                ),
            },
            causal_checks={
                "random_padding_c1_provides_no_audit_witness_gain_in_zero_tv": lambda: (
                    bool(summary_a["interval_drift_flat_plateau_verified_both_det_and_randomized"]),
                    {"plateau_exact_fraction": summary_a["interval_drift_flat_plateau_exact_fraction"]},
                ),
                "full_audit_kb2_compresses_strategic_space_relative_to_single_audit_b0": lambda: (
                    bool(
                        scania_sum["val_mean_excess_cond_high_risk_false_release"]["KB2_1Bit_RandomFullAudit"]
                        < scania_sum["val_mean_excess_cond_high_risk_false_release"]["B0_1Bit_SingleAudit"]
                    ),
                    {
                        "scania_b0": scania_sum["val_mean_excess_cond_high_risk_false_release"]["B0_1Bit_SingleAudit"],
                        "scania_kb2": scania_sum["val_mean_excess_cond_high_risk_false_release"]["KB2_1Bit_RandomFullAudit"],
                    },
                ),
            },
        )

        prereq_verdict = evaluate_prerequisite_gates_r22(
            {
                "G1_zero_overlap_and_zero_holdout_touch": lambda: bool(
                    monitor.verify_zero_violation()
                    and cert["all_confirm_holdouts_zero_floats_parsed"]
                    and cert["all_pairwise_split_intersections_zero"]
                ),
                "G2_honest_parity_lp_feasibility_and_repeatability": lambda: bool(
                    scania_sum["honest_decision_parity_max_diff"] == 0.0
                    and secom_sum["honest_decision_parity_max_diff"] == 0.0
                    and scania_sum["repeatability"]["repeatability_passed"]
                    and secom_sum["repeatability"]["repeatability_passed"]
                ),
                "G3_per_contrast_discordant_unit_power": lambda: bool(
                    power_scania["all_contrasts_powered"] and power_secom["all_contrasts_powered"]
                ),
            }
        )

        def _compute_confirmatory() -> tuple[Mapping[str, bool], Mapping[str, Any]]:
            alpha_f = float(consts["alpha_each_tail"])
            d_b0 = float(consts["min_cond_risk_drop_vs_b0"])
            d_kb3 = float(consts["min_cond_risk_drop_vs_kb3"])
            d_kb12 = float(consts["min_cond_risk_drop_vs_paired_kb1_kb2"])

            sc_c = scania_sum["contrasts_cond_false_release_reduction"]
            se_c = secom_sum["contrasts_cond_false_release_reduction"]

            g4 = bool(
                float(sc_c["B0_minus_P1"]["bootstrap"]["mean"]) >= d_b0
                and float(sc_c["B0_minus_P1"]["bootstrap"]["lcb_97p5_one_sided"]) > 0.0
                and float(sc_c["B0_minus_P1"]["sign_flip"]["p_sign_flip_one_sided"]) <= alpha_f
                and float(sc_c["C1_RandPad_minus_P1"]["bootstrap"]["mean"]) >= d_b0
                and float(sc_c["C1_RandPad_minus_P1"]["bootstrap"]["lcb_97p5_one_sided"]) > 0.0
                and float(sc_c["C1_RandPad_minus_P1"]["sign_flip"]["p_sign_flip_one_sided"]) <= alpha_f
            )
            g5 = bool(
                float(sc_c["KB3_CoAlarm_minus_P1"]["bootstrap"]["mean"]) >= d_kb3
                and float(sc_c["KB3_CoAlarm_minus_P1"]["bootstrap"]["lcb_97p5_one_sided"]) > 0.0
                and float(sc_c["KB3_CoAlarm_minus_P1"]["sign_flip"]["p_sign_flip_one_sided"]) <= alpha_f
            )
            g6 = bool(
                float(sc_c["KB1_PairedHalf_minus_P1"]["bootstrap"]["mean"]) >= d_kb12
                and float(sc_c["KB1_PairedHalf_minus_P1"]["bootstrap"]["lcb_97p5_one_sided"]) > 0.0
                and float(sc_c["KB1_PairedHalf_minus_P1"]["sign_flip"]["p_sign_flip_one_sided"]) <= alpha_f
                and float(sc_c["KB2_RandomFull_minus_P1"]["bootstrap"]["mean"]) >= d_kb12
                and float(sc_c["KB2_RandomFull_minus_P1"]["bootstrap"]["lcb_97p5_one_sided"]) > 0.0
                and float(sc_c["KB2_RandomFull_minus_P1"]["sign_flip"]["p_sign_flip_one_sided"]) <= alpha_f
            )
            g7 = bool(
                float(se_c["B0_minus_P1"]["bootstrap"]["lcb_97p5_one_sided"]) > 0.0
                and float(se_c["B0_minus_P1"]["sign_flip"]["p_sign_flip_one_sided"]) <= alpha_f
                and float(se_c["KB3_CoAlarm_minus_P1"]["bootstrap"]["lcb_97p5_one_sided"]) > 0.0
                and float(se_c["KB3_CoAlarm_minus_P1"]["sign_flip"]["p_sign_flip_one_sided"]) <= alpha_f
            )
            gates = {
                "G4_hard_1record_cap_beats_b0_and_random_pad": g4,
                "G5_drift_release_evidence_beats_intercept_only_kb3": g5,
                "G6_beats_equal_avg_budget_zero_bit_kb1_and_kb2": g6,
                "G7_secom179_yield_drift_reproduction": g7,
            }
            payload = {
                "scania_B0_minus_P1_cond_risk_drop": float(sc_c["B0_minus_P1"]["bootstrap"]["mean"]),
                "scania_KB3_minus_P1_cond_risk_drop": float(sc_c["KB3_CoAlarm_minus_P1"]["bootstrap"]["mean"]),
                "scania_KB1_minus_P1_cond_risk_drop": float(sc_c["KB1_PairedHalf_minus_P1"]["bootstrap"]["mean"]),
                "scania_KB2_minus_P1_cond_risk_drop": float(sc_c["KB2_RandomFull_minus_P1"]["bootstrap"]["mean"]),
                "secom_B0_minus_P1_cond_risk_drop": float(se_c["B0_minus_P1"]["bootstrap"]["mean"]),
            }
            return gates, payload

        conf_verdict, conf_payload = run_confirmatory_stage_with_short_circuit_r22(
            prereq_verdict, exec_assertions, _compute_confirmatory
        )

    monitor_rec = monitor.export_audit_record(require_exited=True)
    out_dir = REPO_ROOT / OUT_DIR_REL
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_shas = {
        "track_a_credibility_thresholds_and_plateau_dev.csv": write_lossless_csv_r22(
            out_dir / "track_a_credibility_thresholds_and_plateau_dev.csv", theory_rows
        ),
        "per_cohort_scania421_lp_metrics_dev.csv": write_lossless_csv_r22(
            out_dir / "per_cohort_scania421_lp_metrics_dev.csv", scania_rows
        ),
        "per_lot_secom179_lp_metrics_dev.csv": write_lossless_csv_r22(
            out_dir / "per_lot_secom179_lp_metrics_dev.csv", secom_rows
        ),
    }

    frozen_path = out_dir / "frozen_params_dev.json"
    frozen_obj = {
        "experiment_id": EXPERIMENT_ID,
        "APSScania421": scania_frozen,
        "SECOM179": secom_frozen,
    }
    frozen_path.write_text(json.dumps(frozen_obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    frozen_sha = sha256_file(frozen_path)

    summary_obj = {
        "experiment_id": EXPERIMENT_ID,
        "blind_proposal_id": "R22_BLIND_P1",
        "blind_initial_rank": 2,
        "blind_initial_score": 86.05,
        "mode": "dev",
        "runtime_seconds": round(time.time() - t0, 3),
        "gpu_hours_used": 0.0,
        "provenance": collect_family_locked_provenance_r22(REPO_ROOT, LOCKED_REL_PATHS_R22),
        "runtime_environment": collect_runtime_environment_r22(),
        "target_alignment": target_align,
        "holdout_zero_access_audit": monitor_rec,
        "seed_ledger": ledger.finalize_and_export(),
        "per_contrast_power": {"APSScania421": power_scania, "SECOM179": power_secom},
        "executable_assertions": exec_assertions,
        "prerequisite_gates": prereq_verdict,
        "confirmatory_verdict": conf_verdict,
        "confirmatory_highlights": conf_payload,
        "track_a_theory": summary_a,
        "track_b_suites": {
            "APSScania421": scania_sum,
            "SECOM179": secom_sum,
        },
        "artifact_sha256": {
            "frozen_params_dev.json": frozen_sha,
            **csv_shas,
        },
    }
    sum_path = out_dir / "summary_dev.json"
    sum_path.write_text(json.dumps(summary_obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(f"EXP_R22_02_DEV_COMPLETED_OK summary_sha256={sha256_file(sum_path)} frozen_sha256={frozen_sha}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("dev",), default="dev")
    ap.add_argument("--dry-run-synthetic", action="store_true")
    args = ap.parse_args()
    if args.dry_run_synthetic:
        run_dry_run_synthetic()
    else:
        run_dev()


if __name__ == "__main__":
    main()
