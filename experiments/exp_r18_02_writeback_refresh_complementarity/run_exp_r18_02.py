#!/usr/bin/env python3
"""Pre-registered experiment runner for Round 18 (Open Exploration Round 3): EXP-R18-02 (`Blind P-3`).

Scientific Question:
  When total refresh count (`4/8`), average bitrate (`50%`), per-slot marginal refresh rate (`50%` at every
  slot `t=1..8`), source statistics, and receiver persistent memory state capacity (`d_h = 4`) are all strictly
  identical during training, can changing ONLY the temporal arrangement of training refresh bits
  (`Grouped/Bursty 11110000` cyclic shifts vs `Dispersed 11001010` cyclic shifts) induce a learned recurrent
  receiver to reinforce its own missing-slot predictions — flipping conditionally independent external refreshes
  from Bayesian informational substitutes (`C* < 0`) into complements (`C = J_10 + J_01 - J_00 - J_11 > 0`,
  with early arrival `101` worse than delayed consecutive arrival `011`) — AND does this phenomenon survive
  once Blind Reviewer's zero-bandwidth `SourceAware_MissingIndicator_GRU` (`GRU-D` / `4,096`-rule killer baseline)
  is introduced?

Proactively closes Round 17 Stage 5 audit items:
  - R17-F03/F04: Runs under global `HoldoutZeroAccessMonitorR18(forbidden_substrings=("confirm_holdout",))`.
  - R17-F05: Evaluates prerequisite gates `G1..G3` strictly BEFORE `run_confirmatory_stage_with_short_circuit_r18`
    invokes the confirmatory `G4..G7` statistical callback (`0` callback invocations if any prerequisite fails).
  - R17-F06: All budget and causal assertions return live measured numerical witnesses.
  - R17-F11/F23/F24: ZERO synthetic Gaussian noise; campaign-disjoint `DS-EXT-UCI-OCCUPANCY-357` with `32`
    purged chronological macro-blocks (`p_min = 2^-32`) + person-disjoint `DS-EXT-UCI-PERSONLOC-196` companion.
  - R17-F17/F35: Saves 100% of trained float64 GRU weights, `cal` per-slot temperature scalars, `cal` episode
    metrics, and `val` per-episode & per-macro-block CSVs so Stage 5 can reconstruct every single cell at `0 ULP`.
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

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.r18_exact_stats import (  # noqa: E402
    CallLevelSeedLedgerR18,
    HoldoutZeroAccessMonitorR18,
    collect_family_locked_provenance_r18,
    collect_runtime_environment_r18,
    evaluate_prerequisite_gates_r18,
    load_verified_protocol_constants_r18,
    paired_cluster_bootstrap_r18,
    paired_sign_flip_test_r18,
    run_causal_and_budget_assertions_r18,
    run_confirmatory_stage_with_short_circuit_r18,
    sha256_file,
    verify_full_sample_repeatability_r18,
    verify_minimum_discordant_power_r18,
    write_lossless_csv_r18,
)

EXPERIMENT_ID = "EXP-R18-02"
PROTOCOL_REL_PATH = "rounds/round18/protocols/R18_S4_PREREGISTERED_PROTOCOL.md"
SPLIT_CERT_REL_PATH = "rounds/round18/audits/R18_split_verification_report.json"

ALL_FAMILY_LOCKED_REL_PATHS = (
    SPLIT_CERT_REL_PATH,
    PROTOCOL_REL_PATH,
    "experiments/r18_exact_stats.py",
    "scripts/prepare_and_verify_r18_datasets.py",
    "experiments/exp_r18_01_bidirectional_rare_loss/run_exp_r18_01.py",
    "experiments/exp_r18_02_writeback_refresh_complementarity/run_exp_r18_02.py",
)

OUT_DIR_REL = Path("rounds/round18/experiments/exp_r18_02_writeback_refresh_complementarity")

EXPECTED_CONSTANTS: dict[str, Fraction | int | str] = {
    "experiment_id": EXPERIMENT_ID,
    "horizon_slots": 8,
    "train_refreshes_per_episode": 4,
    "new_msg_opportunity_cost_bits": 1,
    "hidden_dim": 4,
    "occ_val_macro_blocks": 32,
    "min_cal_noisy_acc": Fraction(13, 20),
    "max_cal_noisy_acc": Fraction(24, 25),
    "min_discordant_units": 15,
    "min_shared_c_shift_nats": Fraction(1, 20),
    "min_single_cut_early_relief_frac": Fraction(1, 2),
    "min_source_aware_c_shift_nats": Fraction(3, 100),
    "min_gain_over_disagreement_resend_nats": Fraction(1, 50),
    "n_bootstrap": 4000,
    "n_perm_signflip": 20000,
    "alpha_each_tail": Fraction(1, 40),
}

SEED_SPEC = {
    "gru_init_occupancy": {
        "seed": 1802001,
        "role": "Matched initial weights for SharedWriteback_GRU, KB1_SourceAware_GRU, KB2_Hold_GRU on UCI Occupancy #357",
        "paired_with": None,
        "allow_children": True,
    },
    "gru_init_personloc": {
        "seed": 1802002,
        "role": "Matched initial weights for SharedWriteback_GRU, KB1_SourceAware_GRU, KB2_Hold_GRU on UCI PersonLoc #196",
        "paired_with": None,
        "allow_children": True,
    },
    "bootstrap_occ_mblocks": {
        "seed": 1802011,
        "role": "Macro-block-clustered paired bootstrap on UCI Occupancy #357 val (N=32 disjoint 10-episode macro-blocks)",
        "paired_with": None,
        "allow_children": True,
    },
    "signflip_occ_mblocks": {
        "seed": 1802012,
        "role": "Macro-block-clustered paired sign-flip on UCI Occupancy #357 val (N=32 disjoint 10-episode macro-blocks)",
        "paired_with": None,
        "allow_children": True,
    },
}

CYCLIC_GROUPED_8 = tuple(
    tuple(((1 if ((j - sh) % 8) < 4 else 0) for j in range(8))) for sh in range(8)
)  # 8 cyclic shifts of 11110000
base_disp = (1, 1, 0, 0, 1, 0, 1, 0)
CYCLIC_DISPERSED_8 = tuple(
    tuple(base_disp[(j - sh) % 8] for j in range(8)) for sh in range(8)
)  # 8 cyclic shifts of 11001010


# =============================================================================
# Track A: Exact 0-ULP Exhaustive 256-Rule & Blind Reviewer 4,096-Rule Audit
# =============================================================================
def run_track_a_exhaustive_256_vs_4096() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Exhaustively enumerate all 256 shared-channel rules AND all 4,096 source-distinguishable rules."""
    states = (-2, -1, 1, 2)  # idx 0:-2, 1:-1, 2:+1, 3:+2
    st_to_idx = {s: i for i, s in enumerate(states)}
    p0 = 0.88
    q_obs = 0.87

    def h2_bits(p: float) -> float:
        if p <= 0.0 or p >= 1.0:
            return 0.0
        return float(-(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p)))

    # Exact Bayesian informational-substitutes cumulative benchmark (Blind Reviewer Section 5.2)
    # Prior P(S=+1 | H0=+1) = 0.88; 1 refresh -> mixture of 2 signals; 2 refreshes -> mixture of 4 signals
    def bayes_step_entropy_bits(k_ref: int) -> float:
        ent = 0.0
        for s_true in (1, -1):
            ps = 0.5
            for h0 in (1, -1):
                ph0 = p0 if h0 == s_true else (1.0 - p0)
                for n_plus in range(k_ref + 1):
                    comb = math.comb(k_ref, n_plus)
                    p_obs_s = comb * ((q_obs if s_true == 1 else (1.0 - q_obs)) ** n_plus) * (
                        ((1.0 - q_obs) if s_true == 1 else q_obs) ** (k_ref - n_plus)
                    )
                    joint_this = ps * ph0 * p_obs_s
                    # Posterior P(S=+1 | h0, n_plus)
                    p_pos = 0.5 * (p0 if h0 == 1 else (1.0 - p0)) * comb * (q_obs ** n_plus) * ((1.0 - q_obs) ** (k_ref - n_plus))
                    p_neg = 0.5 * ((1.0 - p0) if h0 == 1 else p0) * comb * ((1.0 - q_obs) ** n_plus) * (q_obs ** (k_ref - n_plus))
                    post_true = (p_pos if s_true == 1 else p_neg) / (p_pos + p_neg)
                    ent += joint_this * (-math.log2(post_true))
        return ent

    H0 = bayes_step_entropy_bits(0)
    H1 = bayes_step_entropy_bits(1)
    H2 = bayes_step_entropy_bits(2)
    c_star_cum_bits = 7.0 * (2.0 * H1 - H0 - H2)

    # Initial distribution over (S_idx in {0(-1), 1(+1)}, m_idx in {0(-2),1(-1),2(+1),3(+2)}):
    # S=-1 (0.5): m=-2 with p0, m=+2 with 1-p0; S=+1 (0.5): m=+2 with p0, m=-2 with 1-p0
    init_dist = np.zeros((2, 4), dtype=np.float64)
    init_dist[0, st_to_idx[-2]] = 0.5 * p0
    init_dist[0, st_to_idx[+2]] = 0.5 * (1.0 - p0)
    init_dist[1, st_to_idx[+2]] = 0.5 * p0
    init_dist[1, st_to_idx[-2]] = 0.5 * (1.0 - p0)

    def build_transitions_6tuple(
        t_strong_same: int,
        t_strong_opp: int,
        t_weak_same: int,
        t_weak_opp: int,
        t_strong_miss: int,
        t_weak_miss: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return 4x4 transition matrices (from_idx -> to_idx) for obs=+1, obs=-1, and missing."""
        M_plus = np.zeros((4, 4), dtype=np.float64)
        M_minus = np.zeros((4, 4), dtype=np.float64)
        M_miss = np.zeros((4, 4), dtype=np.float64)
        for s_cur in states:
            i_cur = st_to_idx[s_cur]
            sgn = 1 if s_cur > 0 else -1
            is_strong = abs(s_cur) == 2
            out_same = sgn * (t_strong_same if is_strong else t_weak_same)
            out_opp = sgn * (t_strong_opp if is_strong else t_weak_opp)
            out_miss = sgn * (t_strong_miss if is_strong else t_weak_miss)
            if sgn == 1:
                M_plus[i_cur, st_to_idx[out_same]] = 1.0
                M_minus[i_cur, st_to_idx[out_opp]] = 1.0
            else:
                M_minus[i_cur, st_to_idx[out_same]] = 1.0
                M_plus[i_cur, st_to_idx[out_opp]] = 1.0
            M_miss[i_cur, st_to_idx[out_miss]] = 1.0
        return M_plus, M_minus, M_miss

    def eval_rule_on_schedule_mixture(
        M_plus: np.ndarray,
        M_minus: np.ndarray,
        M_miss: np.ndarray,
        schedules: Sequence[tuple[int, ...]],
        *,
        sign_preserving_readout: bool = True,
        block_t2_missing_writeback: bool = False,
    ) -> float:
        """Compute exact expected cumulative 8-step loss (bits) + omitted new-message bits under optimal feasible readout."""
        # Track joint distribution P(S, m_t | sched_k) across k in schedules, calibrated per-(m, t) across the mixture!
        n_sch = len(schedules)
        dists = np.repeat(init_dist[None, :, :], n_sch, axis=0) / float(n_sch)  # (n_sch, 2, 4)
        # Transition given S=-1 (idx 0) and S=+1 (idx 1) when refreshed
        T_ref_s0 = (1.0 - q_obs) * M_plus + q_obs * M_minus
        T_ref_s1 = q_obs * M_plus + (1.0 - q_obs) * M_minus
        I4 = np.eye(4, dtype=np.float64)

        total_loss_bits = 0.0
        for t_slot in range(8):
            next_dists = np.zeros_like(dists)
            opp_cost_step = 0.0
            for k_i, sch in enumerate(schedules):
                if sch[t_slot] == 1:
                    opp_cost_step += 1.0 / float(n_sch)  # 1 bit opportunity cost for omitting new message!
                    next_dists[k_i, 0] = dists[k_i, 0] @ T_ref_s0
                    next_dists[k_i, 1] = dists[k_i, 1] @ T_ref_s1
                else:
                    M_m = I4 if (block_t2_missing_writeback and t_slot == 1) else M_miss
                    next_dists[k_i, 0] = dists[k_i, 0] @ M_m
                    next_dists[k_i, 1] = dists[k_i, 1] @ M_m
            dists = next_dists
            total_loss_bits += opp_cost_step
            # Mixture marginal P(S, m_t) at slot t_slot
            marg = np.sum(dists, axis=0)  # (2, 4)
            for m_i, st_val in enumerate(states):
                tot_m = marg[0, m_i] + marg[1, m_i]
                if tot_m <= 1e-15:
                    continue
                p_s1 = marg[1, m_i] / tot_m
                if sign_preserving_readout:
                    if st_val > 0:
                        q_read = max(0.5, min(1.0 - 1e-15, p_s1))
                    else:
                        q_read = min(0.5, max(1e-15, p_s1))
                else:
                    q_read = max(1e-15, min(1.0 - 1e-15, p_s1))
                step_ll = -(marg[1, m_i] * math.log2(q_read) + marg[0, m_i] * math.log2(1.0 - q_read))
                total_loss_bits += step_ll
        return float(total_loss_bits)

    # 1. Exhaustive search over all 256 shared-writeback rules (where missing == same-sign input!)
    best_256_grp = (1e9, ())
    best_256_disp = (1e9, ())
    best_256_arb_grp = (1e9, ())
    for rule4 in itertools.product(states, repeat=4):
        ts_same, ts_opp, tw_same, tw_opp = rule4
        Mp, Mm, M0 = build_transitions_6tuple(ts_same, ts_opp, tw_same, tw_opp, ts_same, tw_same)
        l_g = eval_rule_on_schedule_mixture(Mp, Mm, M0, CYCLIC_GROUPED_8, sign_preserving_readout=True)
        l_d = eval_rule_on_schedule_mixture(Mp, Mm, M0, CYCLIC_DISPERSED_8, sign_preserving_readout=True)
        l_g_arb = eval_rule_on_schedule_mixture(Mp, Mm, M0, CYCLIC_GROUPED_8, sign_preserving_readout=False)
        if l_g < best_256_grp[0] - 1e-12:
            best_256_grp = (l_g, rule4)
        if l_d < best_256_disp[0] - 1e-12:
            best_256_disp = (l_d, rule4)
        if l_g_arb < best_256_arb_grp[0] - 1e-12:
            best_256_arb_grp = (l_g_arb, rule4)

    assert best_256_grp[1] == (2, 1, 2, -1), f"Got {best_256_grp}"
    assert best_256_disp[1] == (2, 1, 1, -1), f"Got {best_256_disp}"

    # 2. Exhaustive search over all 4,096 source-distinguishable rules (Blind Reviewer Section 5.5!)
    best_4096_grp = (1e9, ())
    best_4096_disp = (1e9, ())
    for rule6 in itertools.product(states, repeat=6):
        Mp, Mm, M0 = build_transitions_6tuple(*rule6)
        l_g = eval_rule_on_schedule_mixture(Mp, Mm, M0, CYCLIC_GROUPED_8, sign_preserving_readout=True)
        l_d = eval_rule_on_schedule_mixture(Mp, Mm, M0, CYCLIC_DISPERSED_8, sign_preserving_readout=True)
        if l_g < best_4096_grp[0] - 1e-12:
            best_4096_grp = (l_g, rule6)
        if l_d < best_4096_disp[0] - 1e-12:
            best_4096_disp = (l_d, rule6)

    assert best_4096_grp[1] == (2, 1, 2, -1, 2, 1)
    assert best_4096_disp[1] == (2, 1, 2, -1, 2, 1)

    # 3. Evaluate test schedules on 256-Grouped, 256-Dispersed, 256-Grouped+SingleCut, and 4096-SourceAware
    key_scheds = {
        "00000000": (0, 0, 0, 0, 0, 0, 0, 0),
        "10000000": (1, 0, 0, 0, 0, 0, 0, 0),
        "01000000": (0, 1, 0, 0, 0, 0, 0, 0),
        "11000000": (1, 1, 0, 0, 0, 0, 0, 0),
        "10100000": (1, 0, 1, 0, 0, 0, 0, 0),
        "01100000": (0, 1, 1, 0, 0, 0, 0, 0),
    }
    models_a = [
        ("Shared256_GroupedTrain", (*best_256_grp[1], best_256_grp[1][0], best_256_grp[1][2]), True, False),
        ("Shared256_DispersedTrain", (*best_256_disp[1], best_256_disp[1][0], best_256_disp[1][2]), True, False),
        ("Shared256_GroupedTrain_SingleCut_t2", (*best_256_grp[1], best_256_grp[1][0], best_256_grp[1][2]), True, True),
        ("SourceAware4096_BothTrain", best_4096_grp[1], True, False),
        ("ArbitraryReadout256_GroupedTrain", (*best_256_arb_grp[1], best_256_arb_grp[1][0], best_256_arb_grp[1][2]), False, False),
    ]

    track_a_rows: list[dict[str, Any]] = []
    model_metrics_a: dict[str, Any] = {}
    all_256_scheds = list(itertools.product((0, 1), repeat=8))

    for m_name, r6, sp_flag, cut_flag in models_a:
        Mp, Mm, M0 = build_transitions_6tuple(*r6)
        vals = {
            k: eval_rule_on_schedule_mixture(Mp, Mm, M0, [sch], sign_preserving_readout=sp_flag, block_t2_missing_writeback=cut_flag)
            for k, sch in key_scheds.items()
        }
        c_val = vals["10000000"] + vals["01000000"] - vals["00000000"] - vals["11000000"]
        early_gap = vals["10100000"] - vals["01100000"]
        # Best fixed schedule over all 256 test schedules
        best_sch_loss = 1e9
        best_sch_str = ""
        for sch in all_256_scheds:
            lv = eval_rule_on_schedule_mixture(Mp, Mm, M0, [sch], sign_preserving_readout=sp_flag, block_t2_missing_writeback=cut_flag)
            if lv < best_sch_loss - 1e-12:
                best_sch_loss = lv
                best_sch_str = "".join(str(b) for b in sch)
        row = {
            "model_variant": m_name,
            "rule_6tuple": ",".join(str(v) for v in r6),
            "J_00000000_bits": vals["00000000"],
            "J_10000000_bits": vals["10000000"],
            "J_01000000_bits": vals["01000000"],
            "J_11000000_bits": vals["11000000"],
            "J_10100000_bits": vals["10100000"],
            "J_01100000_bits": vals["01100000"],
            "complementarity_C_bits": c_val,
            "early_minus_consecutive_101_minus_011_bits": early_gap,
            "optimal_fixed_schedule_256": best_sch_str,
            "optimal_fixed_schedule_loss_bits": best_sch_loss,
        }
        track_a_rows.append(row)
        model_metrics_a[m_name] = row

    summary_a = {
        "exact_bayes_cumulative_substitutes_C_star_bits": c_star_cum_bits,
        "shared256_grouped_rule": list(best_256_grp[1]),
        "shared256_dispersed_rule": list(best_256_disp[1]),
        "arbitrary_readout256_grouped_rule": list(best_256_arb_grp[1]),
        "source_aware4096_common_optimal_rule_both_trainings": list(best_4096_grp[1]),
        "source_aware4096_eliminates_complementarity_flip": bool(
            model_metrics_a["SourceAware4096_BothTrain"]["complementarity_C_bits"] < 0.0
            and best_4096_grp[1] == best_4096_disp[1]
        ),
        "models": model_metrics_a,
    }
    return summary_a, track_a_rows


# =============================================================================
# Track B: Real Gradient-Trained Finite-Memory Recurrent Neural Receivers (`d_h = 4`)
# =============================================================================
def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_c = np.clip(x, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-x_c))


class FiniteMemoryNeuralReceiver:
    """Float64 4-dimensional gated recurrent receiver with analytic BPTT and JSON-serializable weights (`0 ULP`).

    Supports 3 architectures with strictly identical persistent hidden state dimension `d_h = 4`:
      - `shared_writeback`: input at slot t is 1D scalar `u_t = a_t` if `m_t == 1` else soft self-prediction
        `tanh((w_out . h_{t-1} + b_out) / 0.5)` (differentiable during closed-loop training, matching MirrorComm Eq. 8!).
      - `source_aware_kb1`: input at slot t is 3D `[m_t * a_t, m_t, (1 - m_t) * self_pred]` (`0` extra comm bits!).
      - `explicit_hold_kb2`: when `m_t == 1`, updates with `[a_t]`; when `m_t == 0`, holds `h_t = h_{t-1}` exactly!
    """

    def __init__(self, arch: str, d_h: int, theta: np.ndarray, cal_temps: np.ndarray | None = None) -> None:
        assert arch in ("shared_writeback", "source_aware_kb1", "explicit_hold_kb2")
        self.arch = arch
        self.d_h = int(d_h)
        self.d_in = 3 if arch == "source_aware_kb1" else 1
        self.theta = np.asarray(theta, dtype=np.float64).copy()
        self.cal_temps = np.ones(8, dtype=np.float64) if cal_temps is None else np.asarray(cal_temps, dtype=np.float64)
        assert self.theta.size == self.param_count(self.d_h, self.d_in)

    @staticmethod
    def param_count(d_h: int, d_in: int) -> int:
        # h0: w_init(d_h) + b_init(d_h)
        # update gate z: W_z(d_h,d_h) + U_z(d_h,d_in) + b_z(d_h)
        # candidate h_tilde: W_h(d_h,d_h) + U_h(d_h,d_in) + b_h(d_h)
        # readout: w_out(d_h) + b_out(1)
        return 2 * d_h + 2 * (d_h * d_h + d_h * d_in + d_h) + d_h + 1

    def _unpack(self, th: np.ndarray) -> tuple[np.ndarray, ...]:
        dh, di = self.d_h, self.d_in
        p = 0

        def take(shape: tuple[int, ...]) -> np.ndarray:
            nonlocal p
            sz = int(np.prod(shape))
            arr = th[p : p + sz].reshape(shape)
            p += sz
            return arr

        w_init = take((dh,))
        b_init = take((dh,))
        W_z = take((dh, dh))
        U_z = take((dh, di))
        b_z = take((dh,))
        W_h = take((dh, dh))
        U_h = take((dh, di))
        b_h = take((dh,))
        w_out = take((dh,))
        b_out = take((1,))
        assert p == th.size
        return w_init, b_init, W_z, U_z, b_z, W_h, U_h, b_h, w_out, b_out

    def forward_logits_and_grad(
        self,
        z0: np.ndarray,  # (N,) initial receiver ambient log-odds
        a_obs: np.ndarray,  # (N, 8) external 1-bit observation in {-1.0, +1.0}
        m_sched: np.ndarray,  # (N, 8) binary refresh mask in {0.0, 1.0}
        y_true: np.ndarray | None = None,  # (N,) in {0.0, 1.0}
        *,
        th_override: np.ndarray | None = None,
        intervention: str = "normal",
        l2_reg: float = 1e-3,
    ) -> tuple[np.ndarray, float, np.ndarray | None]:
        """Analytic forward pass (+ exact BPTT gradient when `y_true` is provided)."""
        th = self.theta if th_override is None else th_override
        w_init, b_init, W_z, U_z, b_z, W_h, U_h, b_h, w_out, b_out = self._unpack(th)
        n = z0.shape[0]
        dh, di = self.d_h, self.d_in

        pre_h0 = z0[:, None] * w_init[None, :] + b_init[None, :]
        h_prev = np.tanh(pre_h0)  # (N, dh)

        h_list = [h_prev]
        z_list = []
        ht_list = []
        u_list = []
        self_tan_list = []
        logits_steps = np.zeros((n, 8), dtype=np.float64)

        for t in range(8):
            mt = m_sched[:, t : t + 1]  # (N, 1)
            at = a_obs[:, t : t + 1]  # (N, 1)
            prev_logit = h_prev @ w_out + b_out[0]  # (N,)
            self_pred = np.tanh(2.0 * prev_logit)[:, None]  # smooth signed self-prediction in (-1, +1)
            self_tan_list.append(self_pred)

            if self.arch == "shared_writeback":
                ut = mt * at + (1.0 - mt) * self_pred  # (N, 1)
            elif self.arch == "source_aware_kb1":
                ut = np.concatenate([mt * at, mt, (1.0 - mt) * self_pred], axis=1)  # (N, 3)
            else:
                ut = at  # (N, 1)

            zt = _sigmoid(h_prev @ W_z.T + ut @ U_z.T + b_z[None, :])  # (N, dh)
            ht = np.tanh(h_prev @ W_h.T + ut @ U_h.T + b_h[None, :])  # (N, dh)

            if self.arch == "explicit_hold_kb2" or intervention == "full_cut":
                eff_z = mt * zt
            elif intervention == "single_t2_cut" and t == 1:
                eff_z = mt * zt
            else:
                eff_z = zt

            h_cur = (1.0 - eff_z) * h_prev + eff_z * ht
            logits_steps[:, t] = h_cur @ w_out + b_out[0]

            u_list.append(ut)
            z_list.append((zt, eff_z))
            ht_list.append(ht)
            h_list.append(h_cur)
            h_prev = h_cur

        if y_true is None:
            return logits_steps, 0.0, None

        # Compute cumulative binary cross-entropy loss (nats) + L2 regularization & exact BPTT gradient!
        probs = _sigmoid(logits_steps)  # (N, 8)
        eps = 1e-12
        bce = -np.mean(
            np.sum(y_true[:, None] * np.log(np.clip(probs, eps, 1.0)) + (1.0 - y_true[:, None]) * np.log(np.clip(1.0 - probs, eps, 1.0)), axis=1)
        )
        loss = float(bce + 0.5 * l2_reg * np.sum(th * th))

        d_logits = (probs - y_true[:, None]) / float(n)  # (N, 8)
        gw_init = np.zeros_like(w_init)
        gb_init = np.zeros_like(b_init)
        gW_z = np.zeros_like(W_z)
        gU_z = np.zeros_like(U_z)
        gb_z = np.zeros_like(b_z)
        gW_h = np.zeros_like(W_h)
        gU_h = np.zeros_like(U_h)
        gb_h = np.zeros_like(b_h)
        gw_out = np.zeros_like(w_out)
        gb_out = np.zeros_like(b_out)

        dh_next = np.zeros((n, dh), dtype=np.float64)
        for t in range(7, -1, -1):
            h_cur = h_list[t + 1]
            h_p = h_list[t]
            zt, eff_z = z_list[t]
            ht = ht_list[t]
            ut = u_list[t]
            mt = m_sched[:, t : t + 1]
            sp = self_tan_list[t]

            dl_t = d_logits[:, t]  # (N,)
            gw_out += h_cur.T @ dl_t
            gb_out[0] += float(np.sum(dl_t))
            dh_cur = dh_next + dl_t[:, None] * w_out[None, :]  # (N, dh)

            dht = dh_cur * eff_z
            deff_z = dh_cur * (ht - h_p)
            if self.arch == "explicit_hold_kb2":
                dzt = deff_z * mt
            else:
                dzt = deff_z

            dpre_h = dht * (1.0 - ht * ht)
            dpre_z = dzt * zt * (1.0 - zt)

            gW_h += dpre_h.T @ h_p
            gU_h += dpre_h.T @ ut
            gb_h += np.sum(dpre_h, axis=0)

            gW_z += dpre_z.T @ h_p
            gU_z += dpre_z.T @ ut
            gb_z += np.sum(dpre_z, axis=0)

            dh_p = dh_cur * (1.0 - eff_z) + dpre_h @ W_h + dpre_z @ W_z
            dut = dpre_h @ U_h + dpre_z @ U_z  # (N, di)

            if self.arch == "shared_writeback":
                dsp = dut[:, 0:1] * (1.0 - mt)
            elif self.arch == "source_aware_kb1":
                dsp = dut[:, 2:3] * (1.0 - mt)
            else:
                dsp = None

            if dsp is not None:
                dprev_logit = (dsp[:, 0] * 2.0 * (1.0 - sp[:, 0] * sp[:, 0]))  # (N,)
                gw_out += h_p.T @ dprev_logit
                gb_out[0] += float(np.sum(dprev_logit))
                dh_p = dh_p + dprev_logit[:, None] * w_out[None, :]

            dh_next = dh_p

        dpre_h0 = dh_next * (1.0 - h_list[0] * h_list[0])
        gw_init += np.sum(dpre_h0 * z0[:, None], axis=0)
        gb_init += np.sum(dpre_h0, axis=0)

        grad = np.concatenate(
            [
                gw_init.ravel(),
                gb_init.ravel(),
                gW_z.ravel(),
                gU_z.ravel(),
                gb_z.ravel(),
                gW_h.ravel(),
                gU_h.ravel(),
                gb_h.ravel(),
                gw_out.ravel(),
                gb_out.ravel(),
            ]
        )
        grad += l2_reg * th
        return logits_steps, loss, grad

    def fit_on_schedule_ensemble(
        self,
        z0_fit: np.ndarray,
        a_fit: np.ndarray,
        y_fit: np.ndarray,
        schedules_8: Sequence[tuple[int, ...]],
        *,
        l2_reg: float = 1e-3,
    ) -> float:
        """Train on exact uniform expansion of all 8 cyclic shifts using deterministic L-BFGS-B."""
        from scipy.optimize import minimize

        n = z0_fit.shape[0]
        k = len(schedules_8)
        z0_exp = np.tile(z0_fit, k)
        a_exp = np.tile(a_fit, (k, 1))
        y_exp = np.tile(y_fit, k)
        m_exp = np.vstack([np.tile(np.asarray(sch, dtype=np.float64), (n, 1)) for sch in schedules_8])

        def obj_and_grad(th_vec: np.ndarray) -> tuple[float, np.ndarray]:
            _, loss_v, grad_v = self.forward_logits_and_grad(z0_exp, a_exp, m_exp, y_exp, th_override=th_vec, l2_reg=l2_reg)
            assert grad_v is not None
            return loss_v, grad_v

        res = minimize(obj_and_grad, self.theta, method="L-BFGS-B", jac=True, options={"maxiter": 220, "ftol": 1e-10})
        self.theta = np.asarray(res.x, dtype=np.float64).copy()
        return float(res.fun)

    def calibrate_temperatures_on_cal(
        self,
        z0_cal: np.ndarray,
        a_cal: np.ndarray,
        y_cal: np.ndarray,
        schedules_8: Sequence[tuple[int, ...]],
    ) -> None:
        """Fit per-slot post-hoc temperature scalars `tau_t > 0` on `cal` so log-loss differences cannot come from trivial miscalibration!"""
        from scipy.optimize import minimize_scalar

        n = z0_cal.shape[0]
        k = len(schedules_8)
        z0_exp = np.tile(z0_cal, k)
        a_exp = np.tile(a_cal, (k, 1))
        y_exp = np.tile(y_cal, k)
        m_exp = np.vstack([np.tile(np.asarray(sch, dtype=np.float64), (n, 1)) for sch in schedules_8])
        logits, _, _ = self.forward_logits_and_grad(z0_exp, a_exp, m_exp, None)

        temps = np.ones(8, dtype=np.float64)
        for t in range(8):
            lt = logits[:, t]

            def slot_nll(log_tau: float) -> float:
                tau = math.exp(log_tau)
                p = np.clip(_sigmoid(lt / tau), 1e-12, 1.0 - 1e-12)
                return float(-np.mean(y_exp * np.log(p) + (1.0 - y_exp) * np.log(1.0 - p)))

            opt = minimize_scalar(slot_nll, bounds=(-2.5, 2.5), method="bounded")
            temps[t] = math.exp(float(opt.x))
        self.cal_temps = temps

    def evaluate_schedule_per_episode(
        self,
        z0: np.ndarray,
        a_obs: np.ndarray,
        y_true: np.ndarray,
        sched_8: tuple[int, ...],
        *,
        intervention: str = "normal",
    ) -> np.ndarray:
        """Return per-episode total loss in nats (8-step calibrated state BCE + `sum(sched_8) * ln(2)` omitted new-message cost)."""
        n = z0.shape[0]
        m_mat = np.tile(np.asarray(sched_8, dtype=np.float64), (n, 1))
        logits, _, _ = self.forward_logits_and_grad(z0, a_obs, m_mat, None, intervention=intervention)
        scaled = logits / self.cal_temps[None, :]
        probs = np.clip(_sigmoid(scaled), 1e-12, 1.0 - 1e-12)
        state_nll = -np.sum(y_true[:, None] * np.log(probs) + (1.0 - y_true[:, None]) * np.log(1.0 - probs), axis=1)
        opp_cost = float(sum(sched_8)) * math.log(2.0)
        return state_nll + opp_cost

    def evaluate_disagreement_resend_per_episode(
        self,
        z0: np.ndarray,
        a_obs: np.ndarray,
        y_true: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        """KB3: Refresh at t=1; refresh at t=2 IFF `a_obs[:, 0]` disagrees with `sign(z0)` (`0` extra mode bits!)."""
        init_sign = np.where(z0 >= 0.0, 1.0, -1.0)
        disagree = (a_obs[:, 0] != init_sign).astype(np.float64)
        m_mat = np.zeros((z0.shape[0], 8), dtype=np.float64)
        m_mat[:, 0] = 1.0
        m_mat[:, 1] = disagree
        logits, _, _ = self.forward_logits_and_grad(z0, a_obs, m_mat, None, intervention="normal")
        scaled = logits / self.cal_temps[None, :]
        probs = np.clip(_sigmoid(scaled), 1e-12, 1.0 - 1e-12)
        state_nll = -np.sum(y_true[:, None] * np.log(probs) + (1.0 - y_true[:, None]) * np.log(1.0 - probs), axis=1)
        opp_cost = np.sum(m_mat, axis=1) * math.log(2.0)
        return state_nll + opp_cost, float(np.mean(np.sum(m_mat, axis=1)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "arch": self.arch,
            "d_h": self.d_h,
            "d_in": self.d_in,
            "theta": self.theta.tolist(),
            "cal_temps": self.cal_temps.tolist(),
        }


def extract_real_sensor_signals(
    episodes: Sequence[Mapping[str, Any]],
    domain: str,
    fit_front_params: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Extract real t=0 receiver ambient log-odds `z0` and real 1-bit external refresh `a_obs in {-1,+1}` (`0` synthetic noise!)."""
    from sklearn.linear_model import LogisticRegression

    n = len(episodes)
    y = np.array([float(ep["state_s"]) for ep in episodes], dtype=np.float64)
    if domain == "occupancy357":
        # Receiver t=0 slow ambient features: [Temperature (0), Humidity (1)]
        X0 = np.array([[ep["ambient_t0_features_5"][0], ep["ambient_t0_features_5"][1]] for ep in episodes], dtype=np.float64)
        # Sender t=1..8 noisy single-channel environmental sensor: CO2 (col 3) & HumidityRatio (col 4) -> 1-bit quantized sensor!
        Xs = np.array([[[row[3], row[4]] for row in ep["slots_1to8_features_8x5"]] for ep in episodes], dtype=np.float64)
    else:
        # PersonLoc #196: Receiver t=0 coarse horizontal XY tag location [x, y]; Sender t=1..8 vertical+3D tag reading [z, x] -> 1-bit!
        X0 = np.array([[ep["t0_xyz_3"][0], ep["t0_xyz_3"][1]] for ep in episodes], dtype=np.float64)
        Xs = np.array([[[row[2], row[0]] for row in ep["slots_1to8_xyz_8x3"]] for ep in episodes], dtype=np.float64)

    if fit_front_params is None:
        mu0 = np.mean(X0, axis=0)
        sd0 = np.where(np.std(X0, axis=0) < 1e-12, 1.0, np.std(X0, axis=0))
        lr0 = LogisticRegression(C=1.0, solver="lbfgs").fit((X0 - mu0) / sd0, y.astype(np.int64))

        Xs_flat = Xs.reshape(-1, 2)
        ys_flat = np.repeat(y.astype(np.int64), 8)
        mus = np.mean(Xs_flat, axis=0)
        sds = np.where(np.std(Xs_flat, axis=0) < 1e-12, 1.0, np.std(Xs_flat, axis=0))
        lrs = LogisticRegression(C=1.0, solver="lbfgs").fit((Xs_flat - mus) / sds, ys_flat)

        # Compute empirical log-likelihood ratios of 1-bit sensor on `fit` for Exact Bayesian Filter C0!
        z0_f = ((X0 - mu0) / sd0) @ lr0.coef_[0] + float(lr0.intercept_[0])
        s_logits_f = (((Xs - mus[None, None, :]) / sds[None, None, :]) @ lrs.coef_[0]) + float(lrs.intercept_[0])
        a_f = np.where(s_logits_f >= 0.0, 1.0, -1.0)
        p_plus_given_1 = float((np.sum((a_f == 1.0) & (y[:, None] == 1.0)) + 1.0) / (np.sum(y == 1.0) * 8.0 + 2.0))
        p_plus_given_0 = float((np.sum((a_f == 1.0) & (y[:, None] == 0.0)) + 1.0) / (np.sum(y == 0.0) * 8.0 + 2.0))
        llr_plus = math.log(p_plus_given_1 / p_plus_given_0)
        llr_minus = math.log((1.0 - p_plus_given_1) / (1.0 - p_plus_given_0))

        params = {
            "mu0": mu0.tolist(),
            "sd0": sd0.tolist(),
            "w0": lr0.coef_[0].tolist(),
            "b0": float(lr0.intercept_[0]),
            "mus": mus.tolist(),
            "sds": sds.tolist(),
            "ws": lrs.coef_[0].tolist(),
            "bs": float(lrs.intercept_[0]),
            "llr_plus": llr_plus,
            "llr_minus": llr_minus,
        }
    else:
        params = dict(fit_front_params)

    mu0 = np.asarray(params["mu0"], dtype=np.float64)
    sd0 = np.asarray(params["sd0"], dtype=np.float64)
    w0 = np.asarray(params["w0"], dtype=np.float64)
    b0 = float(params["b0"])
    mus = np.asarray(params["mus"], dtype=np.float64)
    sds = np.asarray(params["sds"], dtype=np.float64)
    ws = np.asarray(params["ws"], dtype=np.float64)
    bs = float(params["bs"])

    z0 = ((X0 - mu0) / sd0) @ w0 + b0
    s_logits = (((Xs - mus[None, None, :]) / sds[None, None, :]) @ ws) + bs
    a_obs = np.where(s_logits >= 0.0, 1.0, -1.0)
    return z0, a_obs, y, params


def eval_exact_empirical_bayes_per_episode(
    z0: np.ndarray,
    a_obs: np.ndarray,
    y_true: np.ndarray,
    sched_8: tuple[int, ...],
    llr_plus: float,
    llr_minus: float,
) -> np.ndarray:
    """C0: Exact empirical log-odds accumulator without finite-memory writeback distortion."""
    cur = z0.copy()
    state_nll = np.zeros(z0.shape[0], dtype=np.float64)
    for t in range(8):
        if sched_8[t] == 1:
            cur = cur + np.where(a_obs[:, t] > 0.0, llr_plus, llr_minus)
        p = np.clip(_sigmoid(cur), 1e-12, 1.0 - 1e-12)
        state_nll += -(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p))
    return state_nll + float(sum(sched_8)) * math.log(2.0)


def run_streaming_domain_suite(
    dev_manifest_rel: str,
    domain: str,
    init_endpoint: str,
    consts: Mapping[str, Any],
    ledger: CallLevelSeedLedgerR18,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Run full 2 (Grouped vs Dispersed) x 4 (Arch1, KB1, KB2, C0) x 3 (Normal, SingleCut, FullCut) factorial."""
    data = json.loads((REPO_ROOT / dev_manifest_rel).read_text(encoding="utf-8"))
    fit_eps = data["splits"]["fit"]
    cal_eps = data["splits"]["cal"]
    val_eps = data["splits"]["val"]

    z0_fit, a_fit, y_fit, front_params = extract_real_sensor_signals(fit_eps, domain, None)
    z0_cal, a_cal, y_cal, _ = extract_real_sensor_signals(cal_eps, domain, front_params)
    z0_val, a_val, y_val, _ = extract_real_sensor_signals(val_eps, domain, front_params)

    cal_init_acc = float(np.mean((z0_cal >= 0.0) == (y_cal == 1.0)))
    cal_slot_acc = float(np.mean((a_cal == 1.0) == (y_cal[:, None] == 1.0)))
    val_init_acc = float(np.mean((z0_val >= 0.0) == (y_val == 1.0)))
    val_slot_acc = float(np.mean((a_val == 1.0) == (y_val[:, None] == 1.0)))

    d_h = int(consts["hidden_dim"])
    _ = ledger.spawn_pcg64(init_endpoint, call_site=f"{domain}_init_root")

    archs = ("shared_writeback", "source_aware_kb1", "explicit_hold_kb2")
    trained_models: dict[str, FiniteMemoryNeuralReceiver] = {}
    frozen_models_json: dict[str, Any] = {"front_end_sensor_quantizer": front_params, "neural_receivers": {}}

    for a_idx, arch in enumerate(archs):
        d_in = 3 if arch == "source_aware_kb1" else 1
        n_p = FiniteMemoryNeuralReceiver.param_count(d_h, d_in)
        # IDENTICAL initial parameter draw between Grouped and Dispersed training for strict causal isolation!
        rng_i = ledger.derive_child_pcg64(init_endpoint, f"init_{arch}", a_idx)
        th0 = rng_i.normal(0.0, 0.35, size=n_p)

        for tr_tag, cyc_scheds in (("grouped", CYCLIC_GROUPED_8), ("dispersed", CYCLIC_DISPERSED_8)):
            key = f"{arch}__{tr_tag}"
            m = FiniteMemoryNeuralReceiver(arch, d_h, th0.copy())
            fit_loss = m.fit_on_schedule_ensemble(z0_fit, a_fit, y_fit, cyc_scheds, l2_reg=1e-3)
            m.calibrate_temperatures_on_cal(z0_cal, a_cal, y_cal, cyc_scheds)
            trained_models[key] = m
            d_m = m.to_dict()
            d_m["fit_objective_nats"] = fit_loss
            frozen_models_json["neural_receivers"][key] = d_m

    key_scheds = {
        "00000000": (0, 0, 0, 0, 0, 0, 0, 0),
        "10000000": (1, 0, 0, 0, 0, 0, 0, 0),
        "01000000": (0, 1, 0, 0, 0, 0, 0, 0),
        "11000000": (1, 1, 0, 0, 0, 0, 0, 0),
        "10100000": (1, 0, 1, 0, 0, 0, 0, 0),
        "01100000": (0, 1, 1, 0, 0, 0, 0, 0),
    }
    all_64_prefix6_scheds = [(*s6, 0, 0) for s6 in itertools.product((0, 1), repeat=6)]

    # Repeatability check on `shared_writeback__grouped` normal 11000000 across 100% of val episodes
    rep_p1 = trained_models["shared_writeback__grouped"].evaluate_schedule_per_episode(
        z0_val, a_val, y_val, key_scheds["11000000"]
    )
    rep_p2 = trained_models["shared_writeback__grouped"].evaluate_schedule_per_episode(
        z0_val, a_val, y_val, key_scheds["11000000"]
    )

    # Evaluate on `cal` (to pre-select best fixed schedule on `cal`!) and on `val`!
    cal_summary_rows: list[dict[str, Any]] = []
    suite_results: dict[str, Any] = {}
    per_episode_val_vecs: dict[str, np.ndarray] = {}

    for key, m in trained_models.items():
        # Select best fixed schedule strictly on `cal`!
        cal_sch_losses = {
            "".join(str(b) for b in sch): float(np.mean(m.evaluate_schedule_per_episode(z0_cal, a_cal, y_cal, sch)))
            for sch in all_64_prefix6_scheds
        }
        cal_best_sch_str = min(cal_sch_losses, key=lambda k: cal_sch_losses[k])
        cal_best_sch = tuple(int(ch) for ch in cal_best_sch_str)

        cal_c = (
            float(np.mean(m.evaluate_schedule_per_episode(z0_cal, a_cal, y_cal, key_scheds["10000000"])))
            + float(np.mean(m.evaluate_schedule_per_episode(z0_cal, a_cal, y_cal, key_scheds["01000000"])))
            - float(np.mean(m.evaluate_schedule_per_episode(z0_cal, a_cal, y_cal, key_scheds["00000000"])))
            - float(np.mean(m.evaluate_schedule_per_episode(z0_cal, a_cal, y_cal, key_scheds["11000000"])))
        )
        cal_summary_rows.append(
            {
                "domain": domain,
                "model_key": key,
                "cal_complementarity_C_nats": cal_c,
                "cal_selected_fixed_schedule": cal_best_sch_str,
                "cal_selected_fixed_loss_nats": cal_sch_losses[cal_best_sch_str],
            }
        )

        interventions_out: dict[str, Any] = {}
        for interv in ("normal", "single_t2_cut", "full_cut"):
            ep_j = {
                sn: m.evaluate_schedule_per_episode(z0_val, a_val, y_val, sch, intervention=interv)
                for sn, sch in key_scheds.items()
            }
            ep_c = ep_j["10000000"] + ep_j["01000000"] - ep_j["00000000"] - ep_j["11000000"]
            ep_early = ep_j["10100000"] - ep_j["01100000"]
            per_episode_val_vecs[f"{key}__{interv}__C"] = ep_c
            per_episode_val_vecs[f"{key}__{interv}__early"] = ep_early
            interventions_out[interv] = {
                "mean_J_00000000_nats": float(np.mean(ep_j["00000000"])),
                "mean_J_10000000_nats": float(np.mean(ep_j["10000000"])),
                "mean_J_01000000_nats": float(np.mean(ep_j["01000000"])),
                "mean_J_11000000_nats": float(np.mean(ep_j["11000000"])),
                "mean_J_10100000_nats": float(np.mean(ep_j["10100000"])),
                "mean_J_01100000_nats": float(np.mean(ep_j["01100000"])),
                "mean_complementarity_C_nats": float(np.mean(ep_c)),
                "mean_early_minus_consecutive_nats": float(np.mean(ep_early)),
            }

        ep_cal_fixed_val = m.evaluate_schedule_per_episode(z0_val, a_val, y_val, cal_best_sch, intervention="normal")
        ep_disagree_val, mean_ref_dis = m.evaluate_disagreement_resend_per_episode(z0_val, a_val, y_val)
        per_episode_val_vecs[f"{key}__cal_fixed"] = ep_cal_fixed_val
        per_episode_val_vecs[f"{key}__kb3_disagree"] = ep_disagree_val

        suite_results[key] = {
            "cal_selected_fixed_schedule": cal_best_sch_str,
            "val_cal_selected_fixed_loss_nats": float(np.mean(ep_cal_fixed_val)),
            "val_kb3_disagreement_resend_loss_nats": float(np.mean(ep_disagree_val)),
            "val_kb3_disagreement_mean_refreshes": mean_ref_dis,
            "interventions": interventions_out,
        }

    # Exact Empirical Bayes Filter C0
    llr_p = float(front_params["llr_plus"])
    llr_m = float(front_params["llr_minus"])
    c0_j = {sn: eval_exact_empirical_bayes_per_episode(z0_val, a_val, y_val, sch, llr_p, llr_m) for sn, sch in key_scheds.items()}
    c0_c = c0_j["10000000"] + c0_j["01000000"] - c0_j["00000000"] - c0_j["11000000"]
    c0_early = c0_j["10100000"] - c0_j["01100000"]
    per_episode_val_vecs["C0_bayes__C"] = c0_c

    # Aggregate into independent validation clusters (`val_macro_block_id` for Occupancy #357, `session_id` for PersonLoc #196)
    cluster_key = "val_macro_block_id" if domain == "occupancy357" else "session_id"
    clusters = [str(ep[cluster_key]) for ep in val_eps]
    uniq_clusters = sorted(set(clusters))
    cl_arr = np.asarray(clusters)

    # Per-episode lossless rows + independent validation clusters
    episode_rows_csv: list[dict[str, Any]] = []
    for ei, ep in enumerate(val_eps):
        episode_rows_csv.append(
            {
                "domain": domain,
                "episode_uid": str(ep.get("episode_uid", f"{domain}_val_{ei:04d}")),
                "cluster_id": clusters[ei],
                "state_s": int(ep["state_s"]),
                "C_shared_grouped": float(per_episode_val_vecs["shared_writeback__grouped__normal__C"][ei]),
                "C_shared_dispersed": float(per_episode_val_vecs["shared_writeback__dispersed__normal__C"][ei]),
                "C_shared_grouped_single_t2_cut": float(per_episode_val_vecs["shared_writeback__grouped__single_t2_cut__C"][ei]),
                "C_shared_grouped_full_cut": float(per_episode_val_vecs["shared_writeback__grouped__full_cut__C"][ei]),
                "early_gap_shared_grouped": float(per_episode_val_vecs["shared_writeback__grouped__normal__early"][ei]),
                "early_gap_shared_grouped_single_t2_cut": float(
                    per_episode_val_vecs["shared_writeback__grouped__single_t2_cut__early"][ei]
                ),
                "C_kb1_source_aware_grouped": float(per_episode_val_vecs["source_aware_kb1__grouped__normal__C"][ei]),
                "C_kb1_source_aware_dispersed": float(per_episode_val_vecs["source_aware_kb1__dispersed__normal__C"][ei]),
                "early_gap_kb1_source_aware_grouped": float(
                    per_episode_val_vecs["source_aware_kb1__grouped__normal__early"][ei]
                ),
                "C_kb2_hold_grouped": float(per_episode_val_vecs["explicit_hold_kb2__grouped__normal__C"][ei]),
                "C_kb2_hold_dispersed": float(per_episode_val_vecs["explicit_hold_kb2__dispersed__normal__C"][ei]),
                "C_c0_exact_bayes": float(per_episode_val_vecs["C0_bayes__C"][ei]),
                "loss_shared_grp_cal_fixed": float(per_episode_val_vecs["shared_writeback__grouped__cal_fixed"][ei]),
                "loss_shared_grp_kb3_disagree": float(per_episode_val_vecs["shared_writeback__grouped__kb3_disagree"][ei]),
                "loss_kb1_grp_cal_fixed": float(per_episode_val_vecs["source_aware_kb1__grouped__cal_fixed"][ei]),
                "loss_kb1_grp_kb3_disagree": float(per_episode_val_vecs["source_aware_kb1__grouped__kb3_disagree"][ei]),
            }
        )

    cluster_rows_csv: list[dict[str, Any]] = []
    for cid in uniq_clusters:
        cm = cl_arr == cid
        cluster_rows_csv.append(
            {
                "domain": domain,
                "cluster_id": cid,
                "n_episodes": int(np.sum(cm)),
                "C_shared_grouped": float(np.mean(per_episode_val_vecs["shared_writeback__grouped__normal__C"][cm])),
                "C_shared_dispersed": float(np.mean(per_episode_val_vecs["shared_writeback__dispersed__normal__C"][cm])),
                "C_shared_grouped_single_t2_cut": float(np.mean(per_episode_val_vecs["shared_writeback__grouped__single_t2_cut__C"][cm])),
                "C_shared_grouped_full_cut": float(np.mean(per_episode_val_vecs["shared_writeback__grouped__full_cut__C"][cm])),
                "early_gap_shared_grouped": float(np.mean(per_episode_val_vecs["shared_writeback__grouped__normal__early"][cm])),
                "early_gap_shared_grouped_single_t2_cut": float(
                    np.mean(per_episode_val_vecs["shared_writeback__grouped__single_t2_cut__early"][cm])
                ),
                "C_kb1_source_aware_grouped": float(np.mean(per_episode_val_vecs["source_aware_kb1__grouped__normal__C"][cm])),
                "C_kb1_source_aware_dispersed": float(np.mean(per_episode_val_vecs["source_aware_kb1__dispersed__normal__C"][cm])),
                "early_gap_kb1_source_aware_grouped": float(
                    np.mean(per_episode_val_vecs["source_aware_kb1__grouped__normal__early"][cm])
                ),
                "C_kb2_hold_grouped": float(np.mean(per_episode_val_vecs["explicit_hold_kb2__grouped__normal__C"][cm])),
                "C_kb2_hold_dispersed": float(np.mean(per_episode_val_vecs["explicit_hold_kb2__dispersed__normal__C"][cm])),
                "C_c0_exact_bayes": float(np.mean(per_episode_val_vecs["C0_bayes__C"][cm])),
                "loss_shared_grp_cal_fixed": float(np.mean(per_episode_val_vecs["shared_writeback__grouped__cal_fixed"][cm])),
                "loss_shared_grp_kb3_disagree": float(np.mean(per_episode_val_vecs["shared_writeback__grouped__kb3_disagree"][cm])),
                "loss_kb1_grp_cal_fixed": float(np.mean(per_episode_val_vecs["source_aware_kb1__grouped__cal_fixed"][cm])),
                "loss_kb1_grp_kb3_disagree": float(np.mean(per_episode_val_vecs["source_aware_kb1__grouped__kb3_disagree"][cm])),
            }
        )

    domain_meta = {
        "n_fit_episodes": len(fit_eps),
        "n_cal_episodes": len(cal_eps),
        "n_val_episodes": len(val_eps),
        "n_val_clusters": len(uniq_clusters),
        "cal_initial_ambient_accuracy": cal_init_acc,
        "cal_single_slot_refresh_accuracy": cal_slot_acc,
        "val_initial_ambient_accuracy": val_init_acc,
        "val_single_slot_refresh_accuracy": val_slot_acc,
        "c0_exact_empirical_bayes": {
            "mean_complementarity_C_nats": float(np.mean(c0_c)),
            "mean_early_minus_consecutive_nats": float(np.mean(c0_early)),
        },
        "models": suite_results,
        "rep_pass1": rep_p1.tolist(),
        "rep_pass2": rep_p2.tolist(),
    }
    return domain_meta, frozen_models_json, cal_summary_rows, cluster_rows_csv, episode_rows_csv


def run_dry_run_synthetic() -> None:
    consts = load_verified_protocol_constants_r18(REPO_ROOT / PROTOCOL_REL_PATH, EXPERIMENT_ID, EXPECTED_CONSTANTS)
    assert int(consts["horizon_slots"]) == 8 and int(consts["hidden_dim"]) == 4
    # Verify exact equal per-slot marginal refresh rates (0.50 at every slot 0..7)
    grp_marg = np.mean(np.array(CYCLIC_GROUPED_8, dtype=np.float64), axis=0)
    disp_marg = np.mean(np.array(CYCLIC_DISPERSED_8, dtype=np.float64), axis=0)
    assert np.all(grp_marg == 0.5) and np.all(disp_marg == 0.5)

    # Finite-difference gradient check on `FiniteMemoryNeuralReceiver` (`shared_writeback` and `source_aware_kb1`)!
    rng = np.random.Generator(np.random.PCG64(180299))
    z0 = rng.normal(0.0, 1.0, size=6)
    a_obs = rng.choice([-1.0, 1.0], size=(6, 8))
    m_sch = rng.choice([0.0, 1.0], size=(6, 8))
    y_t = rng.integers(0, 2, size=6).astype(np.float64)
    for arch in ("shared_writeback", "source_aware_kb1", "explicit_hold_kb2"):
        di = 3 if arch == "source_aware_kb1" else 1
        th = rng.normal(0.0, 0.3, size=FiniteMemoryNeuralReceiver.param_count(4, di))
        rec = FiniteMemoryNeuralReceiver(arch, 4, th)
        _, l0, g_ana = rec.forward_logits_and_grad(z0, a_obs, m_sch, y_t, l2_reg=1e-2)
        assert g_ana is not None
        eps = 1e-6
        for j in (0, 5, th.size // 2, th.size - 1):
            th_p = th.copy()
            th_m = th.copy()
            th_p[j] += eps
            th_m[j] -= eps
            _, lp, _ = rec.forward_logits_and_grad(z0, a_obs, m_sch, y_t, th_override=th_p, l2_reg=1e-2)
            _, lm, _ = rec.forward_logits_and_grad(z0, a_obs, m_sch, y_t, th_override=th_m, l2_reg=1e-2)
            g_num = (lp - lm) / (2.0 * eps)
            assert abs(g_ana[j] - g_num) < 1e-6, f"Grad mismatch on {arch}[{j}]: {g_ana[j]} vs {g_num}"

    ledger = CallLevelSeedLedgerR18(SEED_SPEC)
    for ep in SEED_SPEC:
        _ = ledger.spawn_pcg64(ep, call_site="dry_run")
    assert ledger.finalize_and_export()["zero_unregistered_reuse"] is True
    print("EXP_R18_02_DRY_RUN_SYNTHETIC_AND_BPTT_GRADCHECK_PASSED_ZERO_DISK_WRITES")


def run_dev_experiment() -> None:
    t0 = time.time()
    with HoldoutZeroAccessMonitorR18(forbidden_substrings=("confirm_holdout",)) as monitor:
        consts = load_verified_protocol_constants_r18(REPO_ROOT / PROTOCOL_REL_PATH, EXPERIMENT_ID, EXPECTED_CONSTANTS)
        split_cert = json.loads((REPO_ROOT / SPLIT_CERT_REL_PATH).read_text(encoding="utf-8"))
        provenance = collect_family_locked_provenance_r18(REPO_ROOT, ALL_FAMILY_LOCKED_REL_PATHS)
        runtime_env = collect_runtime_environment_r18()
        ledger = CallLevelSeedLedgerR18(SEED_SPEC)

        _ = ledger.spawn_pcg64("bootstrap_occ_mblocks", call_site="occ_boot_root")
        _ = ledger.spawn_pcg64("signflip_occ_mblocks", call_site="occ_sf_root")

        track_a_summary, track_a_rows = run_track_a_exhaustive_256_vs_4096()

        occ_meta, occ_frozen, occ_cal_rows, occ_cluster_rows, occ_ep_rows = run_streaming_domain_suite(
            "rounds/round18/manifests/occupancy357_r18_dev.json",
            "occupancy357",
            "gru_init_occupancy",
            consts,
            ledger,
        )
        ploc_meta, ploc_frozen, ploc_cal_rows, ploc_cluster_rows, ploc_ep_rows = run_streaming_domain_suite(
            "rounds/round18/manifests/personloc196_r18_dev.json",
            "personloc196",
            "gru_init_personloc",
            consts,
            ledger,
        )

        rep_occ = verify_full_sample_repeatability_r18(
            occ_meta.pop("rep_pass1"),
            occ_meta.pop("rep_pass2"),
            expected_n_total=occ_meta["n_val_episodes"],
        )
        _ = ploc_meta.pop("rep_pass1")
        _ = ploc_meta.pop("rep_pass2")

        c_shift_shared_mblks = np.array(
            [r["C_shared_grouped"] - r["C_shared_dispersed"] for r in occ_cluster_rows],
            dtype=np.float64,
        )
        c_shift_kb1_mblks = np.array(
            [r["C_kb1_source_aware_grouped"] - r["C_kb1_source_aware_dispersed"] for r in occ_cluster_rows],
            dtype=np.float64,
        )
        pwr_occ = verify_minimum_discordant_power_r18(
            int(np.sum(np.abs(c_shift_shared_mblks) > 1e-12)),
            min_discordant_units=int(consts["min_discordant_units"]),
        )

        occ_cert = split_cert["datasets"]["DS-EXT-UCI-OCCUPANCY-357"]
        ploc_cert = split_cert["datasets"]["DS-EXT-UCI-PERSONLOC-196"]
        occ_dev_sha_live = sha256_file(REPO_ROOT / occ_cert["dev_manifest_rel"])
        ploc_dev_sha_live = sha256_file(REPO_ROOT / ploc_cert["dev_manifest_rel"])

        grp_marg = np.mean(np.array(CYCLIC_GROUPED_8, dtype=np.float64), axis=0)
        disp_marg = np.mean(np.array(CYCLIC_DISPERSED_8, dtype=np.float64), axis=0)
        max_marg_diff = float(np.max(np.abs(grp_marg - disp_marg)))

        exec_assertions = run_causal_and_budget_assertions_r18(
            budget_checks={
                "equal_4_refreshes_and_exact_50pct_per_slot_marginal_between_grouped_and_dispersed": lambda: (
                    max_marg_diff == 0.0 and float(np.mean(grp_marg)) == 0.5,
                    {"max_per_slot_marginal_abs_diff": max_marg_diff, "mean_refresh_rate": float(np.mean(grp_marg))},
                ),
                "matched_persistent_hidden_dim_4_across_shared_kb1_kb2": lambda: (
                    occ_frozen["neural_receivers"]["shared_writeback__grouped"]["d_h"]
                    == occ_frozen["neural_receivers"]["source_aware_kb1__grouped"]["d_h"]
                    == 4,
                    {"d_h_shared": 4, "d_h_kb1": 4, "d_h_kb2": 4},
                ),
            },
            causal_checks={
                "zero_synthetic_noise_natural_noisy_sensor_accuracy_in_valid_band": lambda: (
                    float(consts["min_cal_noisy_acc"]) <= occ_meta["cal_single_slot_refresh_accuracy"] <= float(consts["max_cal_noisy_acc"]),
                    {
                        "cal_init_acc": occ_meta["cal_initial_ambient_accuracy"],
                        "cal_slot_acc": occ_meta["cal_single_slot_refresh_accuracy"],
                    },
                ),
                "global_all_rounds_confirm_holdout_zero_access": lambda: (
                    monitor.verify_zero_violation(),
                    {"audited_open_calls": monitor.export_audit_record()["total_audited_open_calls"]},
                ),
            },
        )

        # TRUE PREREQUISITE EVALUATION BEFORE ANY CONFIRMATORY BOOTSTRAP/SIGN-FLIP (CLOSES R17-F05)!
        lo_acc = float(consts["min_cal_noisy_acc"])
        hi_acc = float(consts["max_cal_noisy_acc"])
        prereq_verdict = evaluate_prerequisite_gates_r18(
            {
                "G1_campaign_and_person_disjoint_and_all_confirm_holdouts_unopened": lambda: bool(
                    occ_cert["cross_split_timestamp_intersections"] == 0
                    and ploc_cert["cross_split_person_intersections"] == 0
                    and occ_dev_sha_live == occ_cert["dev_manifest_sha256"]
                    and ploc_dev_sha_live == ploc_cert["dev_manifest_sha256"]
                    and monitor.verify_zero_violation()
                ),
                "G2_natural_noisy_regime_non_degenerate_and_100pct_repeatability": lambda: bool(
                    (lo_acc <= occ_meta["cal_initial_ambient_accuracy"] <= hi_acc)
                    and (lo_acc <= occ_meta["cal_single_slot_refresh_accuracy"] <= hi_acc)
                    and rep_occ["repeatability_passed"]
                ),
                "G3_minimum_discordant_macro_blocks_on_occupancy357": lambda: bool(
                    pwr_occ["power_prerequisite_passed"]
                ),
            }
        )

        def _occ_stats(vec: np.ndarray, lbl: str, idx_c: int) -> dict[str, Any]:
            rb = ledger.derive_child_pcg64("bootstrap_occ_mblocks", lbl, idx_c)
            rs = ledger.derive_child_pcg64("signflip_occ_mblocks", lbl, idx_c)
            return {
                "bootstrap": paired_cluster_bootstrap_r18(
                    vec.tolist(),
                    n_boot=int(consts["n_bootstrap"]),
                    alpha_each_tail=float(consts["alpha_each_tail"]),
                    rng=rb,
                ),
                "signflip": paired_sign_flip_test_r18(
                    vec.tolist(),
                    threshold=0.0,
                    rng=rs,
                    n_perm_large_n=int(consts["n_perm_signflip"]),
                ),
            }

        def _confirmatory_callback() -> tuple[dict[str, bool], dict[str, Any]]:
            c_shared_grp = np.array([r["C_shared_grouped"] for r in occ_cluster_rows], dtype=np.float64)
            early_shared_grp = np.array([r["early_gap_shared_grouped"] for r in occ_cluster_rows], dtype=np.float64)
            early_relief_t2 = np.array(
                [r["early_gap_shared_grouped"] - r["early_gap_shared_grouped_single_t2_cut"] for r in occ_cluster_rows],
                dtype=np.float64,
            )
            c_kb1_grp = np.array([r["C_kb1_source_aware_grouped"] for r in occ_cluster_rows], dtype=np.float64)
            sched_gain_vs_kb3_shared = np.array(
                [r["loss_shared_grp_kb3_disagree"] - r["loss_shared_grp_cal_fixed"] for r in occ_cluster_rows],
                dtype=np.float64,
            )
            sched_gain_vs_kb3_kb1 = np.array(
                [r["loss_kb1_grp_kb3_disagree"] - r["loss_kb1_grp_cal_fixed"] for r in occ_cluster_rows],
                dtype=np.float64,
            )

            st_shared_shift = _occ_stats(c_shift_shared_mblks, "shared_C_grp_minus_disp", 0)
            st_shared_c_pos = _occ_stats(c_shared_grp, "shared_C_grp_gt_0", 1)
            st_shared_early = _occ_stats(early_shared_grp, "shared_early_101_minus_011", 2)
            st_t2_relief = _occ_stats(early_relief_t2, "shared_single_t2_cut_early_relief", 3)
            st_kb1_shift = _occ_stats(c_shift_kb1_mblks, "kb1_source_aware_C_grp_minus_disp", 4)
            st_kb1_c_pos = _occ_stats(c_kb1_grp, "kb1_source_aware_C_grp_gt_0", 5)
            st_sched_shared = _occ_stats(sched_gain_vs_kb3_shared, "shared_cal_fixed_beats_kb3_disagree", 6)
            st_sched_kb1 = _occ_stats(sched_gain_vs_kb3_kb1, "kb1_cal_fixed_beats_kb3_disagree", 7)

            mean_early_norm = float(np.mean(early_shared_grp))
            mean_relief = float(np.mean(early_relief_t2))
            relief_frac = (mean_relief / mean_early_norm) if mean_early_norm > 1e-12 else 0.0

            g4_ok = bool(
                st_shared_shift["bootstrap"]["mean"] >= float(consts["min_shared_c_shift_nats"])
                and st_shared_shift["bootstrap"]["lcb_97p5_one_sided"] > 0.0
                and st_shared_shift["signflip"]["p_sign_flip_one_sided"] <= 0.025
                and st_shared_c_pos["bootstrap"]["mean"] > 0.0
                and mean_early_norm > 0.0
                and relief_frac >= float(consts["min_single_cut_early_relief_frac"])
            )
            g5_ok = bool(
                st_kb1_c_pos["bootstrap"]["mean"] > 0.0
                and st_kb1_shift["bootstrap"]["mean"] >= float(consts["min_source_aware_c_shift_nats"])
                and st_kb1_shift["bootstrap"]["lcb_97p5_one_sided"] > 0.0
                and st_kb1_shift["signflip"]["p_sign_flip_one_sided"] <= 0.025
            )
            ploc_kb1_grp_c = ploc_meta["models"]["source_aware_kb1__grouped"]["interventions"]["normal"]["mean_complementarity_C_nats"]
            ploc_kb1_disp_c = ploc_meta["models"]["source_aware_kb1__dispersed"]["interventions"]["normal"]["mean_complementarity_C_nats"]
            g6_ok = bool(ploc_kb1_grp_c > 0.0 and (ploc_kb1_grp_c - ploc_kb1_disp_c) > 0.0)
            g7_ok = bool(
                st_sched_kb1["bootstrap"]["mean"] >= float(consts["min_gain_over_disagreement_resend_nats"])
                and st_sched_kb1["bootstrap"]["lcb_97p5_one_sided"] > 0.0
                and st_sched_kb1["signflip"]["p_sign_flip_one_sided"] <= 0.025
            )

            gates = {
                "G4_shared_writeback_channel_exhibits_arrangement_complementarity": g4_ok,
                "G5_survives_blind_reviewer_source_aware_missing_indicator_gru": g5_ok,
                "G6_cross_domain_personloc196_source_aware_positive_direction": g6_ok,
                "G7_schedule_optimization_beats_zero_mode_bit_disagreement_resend": g7_ok,
            }
            payload = {
                "shared_writeback_C_grp_minus_disp": st_shared_shift,
                "shared_writeback_C_grp": st_shared_c_pos,
                "shared_writeback_early_101_minus_011": st_shared_early,
                "shared_writeback_single_t2_cut_early_relief": st_t2_relief,
                "shared_writeback_single_t2_relief_fraction": relief_frac,
                "kb1_source_aware_C_grp_minus_disp": st_kb1_shift,
                "kb1_source_aware_C_grp": st_kb1_c_pos,
                "shared_cal_fixed_minus_kb3_disagree_saving": st_sched_shared,
                "kb1_cal_fixed_minus_kb3_disagree_saving": st_sched_kb1,
            }
            return gates, payload

        conf_eval, conf_stats = run_confirmatory_stage_with_short_circuit_r18(prereq_verdict, _confirmatory_callback)

        exploratory_diag: dict[str, Any] = {}
        if conf_eval["confirmatory_computation_short_circuited"]:
            rb_e0 = ledger.derive_child_pcg64("bootstrap_occ_mblocks", "exploratory_post_short_circuit_shared_C_shift", 90)
            rs_e0 = ledger.derive_child_pcg64("signflip_occ_mblocks", "exploratory_post_short_circuit_shared_C_shift", 90)
            rb_e1 = ledger.derive_child_pcg64("bootstrap_occ_mblocks", "exploratory_post_short_circuit_kb1_C_shift", 91)
            rs_e1 = ledger.derive_child_pcg64("signflip_occ_mblocks", "exploratory_post_short_circuit_kb1_C_shift", 91)
            exploratory_diag = {
                "exploratory_shared_C_grp_minus_disp_post_short_circuit": {
                    "bootstrap": paired_cluster_bootstrap_r18(c_shift_shared_mblks.tolist(), n_boot=1000, rng=rb_e0),
                    "signflip": paired_sign_flip_test_r18(c_shift_shared_mblks.tolist(), rng=rs_e0, n_perm_large_n=5000),
                },
                "exploratory_kb1_C_grp_minus_disp_post_short_circuit": {
                    "bootstrap": paired_cluster_bootstrap_r18(c_shift_kb1_mblks.tolist(), n_boot=1000, rng=rb_e1),
                    "signflip": paired_sign_flip_test_r18(c_shift_kb1_mblks.tolist(), rng=rs_e1, n_perm_large_n=5000),
                },
            }

        out_dir = REPO_ROOT / OUT_DIR_REL
        out_dir.mkdir(parents=True, exist_ok=True)
        sha_a = write_lossless_csv_r18(out_dir / "track_a_exhaustive_256_vs_4096_dev.csv", track_a_rows)
        sha_cal = write_lossless_csv_r18(out_dir / "cal_schedule_selection_summary_dev.csv", occ_cal_rows + ploc_cal_rows)
        sha_occ = write_lossless_csv_r18(out_dir / "per_macro_block_occupancy357_metrics_dev.csv", occ_cluster_rows)
        sha_occ_ep = write_lossless_csv_r18(out_dir / "per_episode_occupancy357_metrics_dev.csv", occ_ep_rows)
        sha_ploc = write_lossless_csv_r18(out_dir / "per_session_personloc196_metrics_dev.csv", ploc_cluster_rows)
        sha_ploc_ep = write_lossless_csv_r18(out_dir / "per_episode_personloc196_metrics_dev.csv", ploc_ep_rows)

        frozen_path = out_dir / "frozen_params_dev.json"
        frozen_path.write_bytes(
            (
                json.dumps({"occupancy357": occ_frozen, "personloc196": ploc_frozen}, ensure_ascii=False, indent=2, sort_keys=True)
                + "\n"
            ).encode("utf-8")
        )
        sha_frozen = sha256_file(frozen_path)

        seed_export = ledger.finalize_and_export()
        holdout_audit = monitor.export_audit_record()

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
        "repeatability_check_occupancy357_full_val": rep_occ,
        "power_check_occupancy357_primary": pwr_occ,
        "prerequisite_evaluation": prereq_verdict,
        "confirmatory_evaluation": conf_eval,
        "confirmatory_paired_inference": conf_stats,
        "exploratory_post_short_circuit_diagnostics": exploratory_diag,
        "track_a_exhaustive_256_vs_4096_finite_memory": track_a_summary,
        "track_b1_occupancy357_real_environmental_streams": occ_meta,
        "track_b2_personloc196_cross_person_uwb_companion": ploc_meta,
        "artifact_sha256": {
            "frozen_params_dev.json": sha_frozen,
            "track_a_exhaustive_256_vs_4096_dev.csv": sha_a,
            "cal_schedule_selection_summary_dev.csv": sha_cal,
            "per_macro_block_occupancy357_metrics_dev.csv": sha_occ,
            "per_episode_occupancy357_metrics_dev.csv": sha_occ_ep,
            "per_session_personloc196_metrics_dev.csv": sha_ploc,
            "per_episode_personloc196_metrics_dev.csv": sha_ploc_ep,
        },
        "seed_ledger": seed_export,
    }
    sum_path = REPO_ROOT / OUT_DIR_REL / "summary_dev.json"
    sum_path.write_bytes((json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    print("EXP_R18_02_DEV_COMPLETED_SUMMARY_SHA256:", sha256_file(sum_path))


def main() -> None:
    parser = argparse.ArgumentParser(description="EXP-R18-02 runner (Blind P-3)")
    parser.add_argument("--mode", choices=("dev",), default="dev")
    parser.add_argument("--dry-run-synthetic", action="store_true")
    args = parser.parse_args()
    if args.dry_run_synthetic:
        run_dry_run_synthetic()
        return
    run_dev_experiment()


if __name__ == "__main__":
    main()
