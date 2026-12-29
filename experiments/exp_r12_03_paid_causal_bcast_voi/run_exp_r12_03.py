#!/usr/bin/env python3
"""Stage 4 & Stage 5 runner for Round 12 EXP-R12-03 (E3: Paid Causal Spatial-Correlation Learning, Resource Substitution & Calibration Safety Radius).

Evaluates all 13 pre-registered policies (`S0..S12`) across:
  - `Environment A` (Fixed-marginal `q = 4/5`, `rho_L = 0, rho_H = 3/4`, unknown Markov dwell
    `T in {2,4,8,16,21,32,64,128}` causal 16-state mixture HMM filter);
  - `Environment B` (Real IEEE 802.15.4 100-packet multi-receiver broadcast bursts from OpenWSN
    Mercator `lille` 50-node testbed, qualifying triples selected strictly on `fit` via exact
    `3/4 <= q_1, q_2 <= 17/20, |q_1 - q_2| <= 1/20`);
  - `Environment C` (37-slot circular spatial-shift counterfactual isolating spatial correlation);
under BOTH resource accounting regimes (`Table A` strict 1-slot with `lambda_resource in {0, 146/625}`
and `Table B` 2-slot substitutable budget `B_extra = 2` with `c_L = 1/16, c_H = 1/4` and exact
zero-feedback finite-horizon DP retransmission `S10`), PLUS:
  - Analytical & empirical continuous quadratic control negative check (`G_dyn <= 0.001795 << 0.015`);
  - Directional 10-bin & task-level disagreement calibration audit (`E_dis`, `E_signed`, `delta_safe`);
  - Exact Round 11 Tetouan 0-indexed Bin-8 (`cal = 106/151 = 0.70199 -> val = 0.53125`) cross-audit (§E3.1);
  - 7-day moving-block bootstrap (`10,000` replicates, `PCG64` seed `0`, `1/60` one-sided quantile LCB).
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy.special import expit, logit

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.r12_exact_stats import (
    CallLevelSeedLedgerR12,
    collect_runtime_environment_r12,
    collect_watched_file_digests_r12,
    compute_disagreement_calibration_certificate_r12,
    compute_within_block_lag1_autocorr_r12,
    enforce_r12_pre_holdout_gate,
    exact_rational_weighted_signflip_test_r12,
    sha256_file,
    verify_manifest_descriptor_r12,
    verify_protocol_rational_constants_r12,
    write_lossless_csv_r12,
)
from experiments.exp_r12_01_continuous_fact_forgetting.cont_vq_core import (
    fit_standardizer_and_logistic_scorer,
)
from experiments.exp_r12_03_paid_causal_bcast_voi.paid_voi_bcast_core import (
    DWELL_GRID_ENV_A,
    audit_10bin_and_tasklevel_calibration,
    build_s10_dp_table,
    evaluate_all_policies_table_a_1slot,
    evaluate_all_policies_table_b_2slot,
    moving_block_bootstrap_one_sided_lcb,
    verify_quadratic_control_bound_and_sim,
)

EXPECTED_CONSTANTS_E3: dict[str, Fraction | int | str] = {
    "q_marginal_env_a": Fraction(4, 5),
    "rho_L_env_a": Fraction(0, 1),
    "rho_H_env_a": Fraction(3, 4),
    "qual_q_min": Fraction(3, 4),
    "qual_q_max": Fraction(17, 20),
    "qual_abs_dq_max": Fraction(1, 20),
    "logistic_l2_reg": Fraction(1, 200),
    "U0_conservative": Fraction(7, 10),
    "tau_H_threshold": Fraction(35, 76),
    "tau_L_threshold": Fraction(35, 64),
    "lambda_resource_table_a": Fraction(146, 625),
    "B_extra_bcast_units": 2,
    "c_L_ack_cost": Fraction(1, 16),
    "c_H_ack_cost": Fraction(1, 4),
    "ewma_forget_factor": Fraction(15, 16),
    "ewma_prior_pseudocount": 16,
    "voi_lookahead_horizon": 8,
    "spatial_shift_slots_env_c": 37,
    "sesoi_delta_net": Fraction(3, 200),
    "min_delta_safe_gate": Fraction(1, 100),
    "alpha_bonferroni_one_sided": Fraction(1, 60),
    "moving_block_len_days": 7,
    "moving_block_boot_iters": 10000,
    "min_qualifying_triples_g1": 10,
}

WATCHED_REL_PATHS_E3: tuple[str, ...] = (
    "rounds/round12/protocols/R12_S4_PREREGISTERED_PROTOCOL.md",
    "scripts/prepare_and_verify_r12_datasets.py",
    "experiments/exp_r12_01_continuous_fact_forgetting/cont_vq_core.py",
    "experiments/exp_r12_03_paid_causal_bcast_voi/paid_voi_bcast_core.py",
    "experiments/exp_r12_03_paid_causal_bcast_voi/run_exp_r12_03.py",
)

FROZEN_SCHEMA_E3: dict[str, Any] = {
    "type": "dict",
    "required": {
        "experiment_id": {"type": "string", "allowed": ["EXP-R12-03"]},
        "task_scorer_and_platt": {"type": "dict", "allow_extra_keys": True},
        "env_B_selected_policies": {"type": "dict", "allow_extra_keys": True},
        "env_A_selected_policies": {"type": "dict", "allow_extra_keys": True},
    },
}


def hex25_to_bits100(hex_str: str) -> np.ndarray:
    mask = int(hex_str, 16)
    return np.array([(mask >> pk) & 1 for pk in range(100)], dtype=np.int64)


def unpack_mercator_bursts(recs: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    n = len(recs)
    r1 = np.empty((n, 100), dtype=np.int64)
    r2 = np.empty((n, 100), dtype=np.int64)
    camps: list[str] = []
    triples: list[str] = []
    for i, r in enumerate(recs):
        r1[i] = hex25_to_bits100(r["r1_hex25"])
        r2[i] = hex25_to_bits100(r["r2_hex25"])
        camps.append(str(r["campaign_id"]))
        triples.append(str(r["triple_id"]))
    return r1, r2, camps, triples


def fit_frozen_platt_calibrator(logits_cal: np.ndarray, f_cal: np.ndarray) -> tuple[float, float]:
    """One-shot frozen 1D logistic calibration `sigma(a + b * logit)` fitted strictly on `cal` (§E3.2)."""
    from scipy.optimize import minimize

    z = np.asarray(logits_cal, dtype=np.float64)
    y = np.asarray(f_cal, dtype=np.float64)
    mu = float(np.mean(z))
    sd = float(np.std(z))
    if sd <= 1e-12:
        p_bar = float(np.clip(np.mean(y), 1e-6, 1.0 - 1e-6))
        return float(np.log(p_bar / (1.0 - p_bar))), 0.0
    zs = (z - mu) / sd
    lam = float(Fraction(1, 200))
    n = float(zs.shape[0])

    def obj_grad(th: np.ndarray) -> tuple[float, np.ndarray]:
        b0, w1 = float(th[0]), float(th[1])
        lg = b0 + w1 * zs
        loss = float(np.mean(np.logaddexp(0.0, lg) - y * lg) + lam * (w1 * w1))
        diff = (expit(lg) - y) / n
        g = np.array([float(np.sum(diff)), float(np.dot(zs, diff)) + 2.0 * lam * w1], dtype=np.float64)
        return loss, g

    res = minimize(obj_grad, np.zeros(2, dtype=np.float64), jac=True, method="L-BFGS-B", options={"gtol": 1e-13})
    b0, w1 = float(res.x[0]), float(res.x[1])
    slope = w1 / sd
    intercept = b0 - (w1 * mu / sd)
    return intercept, slope


def pair_bursts_with_task_stream(
    n_bursts: int,
    r_stream: np.ndarray,
    f_stream: np.ndarray,
    day_stream: np.ndarray,
    slots_per_burst: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministically tile chronological task stream across 100-slot (Table A) or 50-task (Table B) bursts (§E3.2)."""
    tot_needed = n_bursts * slots_per_burst
    reps = (tot_needed + r_stream.shape[0] - 1) // r_stream.shape[0]
    r_tiled = np.tile(r_stream, reps)[:tot_needed].reshape(n_bursts, slots_per_burst)
    f_tiled = np.tile(f_stream, reps)[:tot_needed].reshape(n_bursts, slots_per_burst)
    d_tiled = np.tile(day_stream, reps)[:tot_needed].reshape(n_bursts, slots_per_burst)
    # Representative test day index of each burst's task block
    burst_day = d_tiled[:, 0]
    return r_tiled, f_tiled, burst_day


def simulate_env_a_markov_bursts(
    n_bursts_per_dwell: int,
    rng: np.random.Generator,
    dwell_grid: tuple[int, ...] = DWELL_GRID_ENV_A,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate exact Markov-switching 100-packet bursts for `Environment A` (`q=4/5, rho_L=0, rho_H=3/4`, §E3.4)."""
    p_l = np.array([0.04, 0.16, 0.16, 0.64], dtype=np.float64)
    p_h = np.array([0.16, 0.04, 0.04, 0.76], dtype=np.float64)
    tot_b = n_bursts_per_dwell * len(dwell_grid)
    r1 = np.empty((tot_b, 100), dtype=np.int64)
    r2 = np.empty((tot_b, 100), dtype=np.int64)
    true_j = np.empty((tot_b, 100), dtype=np.float64)
    true_T = np.empty(tot_b, dtype=np.int64)

    idx = 0
    for T in dwell_grid:
        sw = 1.0 / float(T)
        for _ in range(n_bursts_per_dwell):
            st = int(rng.integers(0, 2))  # 0 -> L, 1 -> H
            true_T[idx] = T
            for t in range(100):
                if t > 0 and float(rng.random()) < sw:
                    st = 1 - st
                true_j[idx, t] = 0.76 if st == 1 else 0.64
                probs = p_h if st == 1 else p_l
                out_code = int(rng.choice(4, p=probs))
                r1[idx, t] = (out_code >> 1) & 1
                r2[idx, t] = out_code & 1
            idx += 1
    return r1, r2, true_j, true_T


def compute_wireless_fit_statistics(r1_fit: np.ndarray, r2_fit: np.ndarray, r_post_fit: np.ndarray, f_fit: np.ndarray) -> dict[str, Any]:
    q1 = float(np.mean(r1_fit))
    q2 = float(np.mean(r2_fit))
    j_bar = float(np.mean(r1_fit * r2_fit))
    # 2-slot OR co-delivery on consecutive pairs (0,1), (2,3), ..., (98,99)
    r1_or = np.maximum(r1_fit[:, 0::2], r1_fit[:, 1::2])
    r2_or = np.maximum(r2_fit[:, 0::2], r2_fit[:, 1::2])
    j_rep = float(np.mean(r1_or * r2_or))

    codes = (r1_fit << 1) | r2_fit
    p4 = [float(np.mean(codes == c)) for c in range(4)]

    # Best fixed action on `fit`: compare U0 = 0.7 vs E_fit[2 * F * j_bar]
    u_always_1 = 2.0 * float(np.mean(f_fit)) * j_bar
    best_fixed = 1 if u_always_1 > 0.7 else 0

    # 32-bin histogram of training task posteriors for fast exact VoI quadrature
    edges = np.linspace(0.0, 1.0, 33)
    counts, _ = np.histogram(r_post_fit, bins=edges)
    weights = counts.astype(np.float64) / float(np.sum(counts))
    mids = 0.5 * (edges[:-1] + edges[1:])
    nz = weights > 0
    return {
        "q1_fit": q1,
        "q2_fit": q2,
        "j_bar_fit": j_bar,
        "j_rep_fit": j_rep,
        "p4_fit": p4,
        "best_fixed_action_fit": best_fixed,
        "r_hist_grid": mids[nz].tolist(),
        "r_hist_weights": weights[nz].tolist(),
    }


def select_hyperparams_on_cal(
    r1_cal: np.ndarray,
    r2_cal: np.ndarray,
    r_cal: np.ndarray,
    f_cal: np.ndarray,
    day_cal: np.ndarray,
    fit_stats: dict[str, Any],
    dp_s10: dict[str, Any],
    env_mode: str,
) -> dict[str, Any]:
    """Freeze S5 period in {4, 8, 16}, S6 prefix in {4, 8}, and best adaptive vs reference policies strictly on `cal` (§E3.5 & E3.8)."""
    rp50, ft50, _ = pair_bursts_with_task_stream(r1_cal.shape[0], r_cal, f_cal, day_cal, 50)
    rp100, ft100, _ = pair_bursts_with_task_stream(r1_cal.shape[0], r_cal, f_cal, day_cal, 100)

    best_s5 = 4
    best_s5_v = -1e9
    for per in (4, 8, 16):
        res = evaluate_all_policies_table_b_2slot(
            r1_cal,
            r2_cal,
            rp50,
            ft50,
            env_mode=env_mode,
            ack_cost_subunits=1,
            fit_stats=fit_stats,
            dp_s10=dp_s10,
            frozen_hyper={"s5_period": per, "s6_prefix": 4},
        )
        v = res["policies"]["S5_periodic_sparse_ack_plus_dp_rep"]["V_net_realized"]
        if v > best_s5_v:
            best_s5_v = v
            best_s5 = per

    best_s6 = 4
    best_s6_v = -1e9
    for pref in (4, 8):
        res = evaluate_all_policies_table_b_2slot(
            r1_cal,
            r2_cal,
            rp50,
            ft50,
            env_mode=env_mode,
            ack_cost_subunits=1,
            fit_stats=fit_stats,
            dp_s10=dp_s10,
            frozen_hyper={"s5_period": best_s5, "s6_prefix": pref},
        )
        v = res["policies"]["S6_burst_prefix_ack_plus_dp_rep"]["V_net_realized"]
        if v > best_s6_v:
            best_s6_v = v
            best_s6 = pref

    shadow_1slot = (1.0 / 16.0) * float(Fraction(146, 625))
    frozen_h = {
        "s5_period": best_s5,
        "s6_prefix": best_s6,
        "s8_voi_thresh_low": shadow_1slot,
    }

    # Select single winning adaptive policy gamma* and single strongest non-oracle reference gamma_0* on `cal`!
    cal_tb_low = evaluate_all_policies_table_b_2slot(
        r1_cal, r2_cal, rp50, ft50, env_mode=env_mode, ack_cost_subunits=1, fit_stats=fit_stats, dp_s10=dp_s10, frozen_hyper=frozen_h
    )
    adaptive_candidates = (
        "S4_paid_ack_causal_filter",
        "S5_periodic_sparse_ack_plus_dp_rep",
        "S6_burst_prefix_ack_plus_dp_rep",
        "S7_disagreement_ack_plus_dp_rep",
        "S8_voi_hybrid_ack_and_dp_rep",
        "S9_3slot_digest_plus_dp_rep",
    )
    non_corr_reference_candidates = (
        "S0_best_fixed_action",
        "S1_static_indep_q1q2",
        "S2_static_mean_cooccur",
        "S3_marginal_tracker_only",
        "S10_zero_fb_causal_dp_rep2",
    )
    gamma_star = max(adaptive_candidates, key=lambda k: cal_tb_low["policies"][k]["V_net_realized"])
    gamma_0_star = max(non_corr_reference_candidates, key=lambda k: cal_tb_low["policies"][k]["V_net_realized"])

    cal_ta = evaluate_all_policies_table_a_1slot(
        r1_cal, r2_cal, rp100, ft100, env_mode=env_mode, fit_stats=fit_stats, frozen_hyper=frozen_h
    )
    ta_adaptive = (
        "S4_full_ack_causal_filter",
        "S5_periodic_sparse_ack",
        "S6_burst_prefix_ack",
        "S7_disagreement_gated_ack",
        "S8_voi_selective_ack",
        "S9_3slot_all_rx_digest",
    )
    ta_ref = (
        "S0_best_fixed_action",
        "S1_static_indep_q1q2",
        "S2_static_mean_cooccur",
        "S3_marginal_tracker_only",
    )
    gamma_star_1slot = max(ta_adaptive, key=lambda k: cal_ta["policies"][k]["G_net_cL_lam146_625"])
    gamma_0_star_1slot = max(ta_ref, key=lambda k: cal_ta["policies"][k]["G_net_cL_lam146_625"])

    frozen_h["gamma_star_table_b_low"] = gamma_star
    frozen_h["gamma_0_star_table_b_low"] = gamma_0_star
    frozen_h["gamma_star_table_a_low"] = gamma_star_1slot
    frozen_h["gamma_0_star_table_a_low"] = gamma_0_star_1slot
    return frozen_h


def audit_r11_tetouan_bin8_provenance() -> dict[str, Any]:
    """Mandatory §E3.1 cross-audit of Round 11 Tetouan 0-indexed Bin 8 directional calibration drift."""
    r11_frozen_p = REPO_ROOT / "rounds" / "round11" / "experiments" / "exp_r11_02_frozen_params_dev.json"
    r11_csv_p = REPO_ROOT / "rounds" / "round11" / "experiments" / "exp_r11_02_tetouan_dev_per_sample.csv"
    if not (r11_frozen_p.is_file() and r11_csv_p.is_file()):
        return {"available": False}

    r11_fr = json.loads(r11_frozen_p.read_text(encoding="utf-8"))["tetouan849_bcast"]["calibrator_10bin"]
    import csv as _csv

    with r11_csv_p.open("r", encoding="utf-8") as f:
        rows = list(_csv.DictReader(f))
    n_val = len(rows)
    w_j = np.zeros(10, dtype=np.float64)
    r_val_j = np.zeros(10, dtype=np.float64)
    s_cal_j = np.asarray(r11_fr["cal_bin_posteriors"], dtype=np.float64)
    # In Round 11 cmis=2.5, M1 acts in H (0.5 * slope_H) on bins {8, 9} while B3 acts in {L, H} on bin {9}:
    # Wait: let's compute exact slope difference B_j on each bin from M1 vs B3 actions!
    # Under p=0.8, rho_H=0.75: a_11_H = 0.76, b_asym_H = 0.08, B_gain=1.0, c_fa=0.5 => slope wrt Y is (1.0 + 0.5)*0.76 = 1.14,
    # multiplied by state weight pi_H = 0.5 => B_8 = 0.5 * 1.14 = 0.57! Let's check exact realized vs model difference per bin!
    b_slope = np.zeros(10, dtype=np.float64)
    b_slope[8] = 0.5 * 1.5 * 0.76  # 0.57 (since only 0-indexed bin 8 differs: M1=(L:0,H:1) vs B3=(L:0,H:0)!)

    for b in range(10):
        sub = [rw for rw in rows if int(rw["posterior_bin"]) == b]
        w_j[b] = len(sub) / float(n_val)
        r_val_j[b] = (sum(int(rw["y_true_event"]) for rw in sub) / float(len(sub))) if sub else float(s_cal_j[b])

    e_j = r_val_j - s_cal_j
    v_model = sum(
        w_j[b] * (0.5 * (0.76 * s_cal_j[b] - 0.76 * 0.5 * (1.0 - s_cal_j[b]) - 0.08 * 2.5))
        for b in (8,)
    )
    cert = compute_disagreement_calibration_certificate_r12(
        w_j.tolist(), b_slope.tolist(), v_nominal=v_model, c_info=0.0, observed_errors_e_j=e_j.tolist()
    )
    return {
        "available": True,
        "bin8_0indexed_cal_count": int(r11_fr["cal_bin_counts"][8]),
        "bin8_0indexed_cal_pos": int(r11_fr["cal_bin_pos_counts"][8]),
        "bin8_0indexed_cal_posterior": float(s_cal_j[8]),
        "bin8_0indexed_val_weight": float(w_j[8]),
        "bin8_0indexed_val_empirical_rate": float(r_val_j[8]),
        "bin8_0indexed_signed_error": float(e_j[8]),
        "certificate": cert,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["dev", "confirm_holdout"], required=True)
    parser.add_argument("--expected-git-commit", default=None)
    parser.add_argument("--expected-frozen-sha256", default=None)
    args = parser.parse_args()

    t0 = time.time()
    protocol_path = REPO_ROOT / "rounds" / "round12" / "protocols" / "R12_S4_PREREGISTERED_PROTOCOL.md"
    verified_consts = verify_protocol_rational_constants_r12(protocol_path, "EXP_R12_03", EXPECTED_CONSTANTS_E3)

    cert_rel = "rounds/round12/audits/R12_split_verification_report.json"
    cert = json.loads((REPO_ROOT / cert_rel).read_text(encoding="utf-8"))
    man_dir = REPO_ROOT / "rounds" / "round12" / "manifests"
    out_dir = REPO_ROOT / "rounds" / "round12" / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)

    dev_summary_path = out_dir / "exp_r12_03_dev_summary.json"
    frozen_params_path = out_dir / "exp_r12_03_frozen_params_dev.json"
    per_triple_csv_path = out_dir / f"exp_r12_03_mercator_{args.mode}_per_triple.csv"
    per_day_csv_path = out_dir / f"exp_r12_03_mercator_{args.mode}_per_day_unit.csv"

    gate_receipt = enforce_r12_pre_holdout_gate(
        repo_root=REPO_ROOT,
        split=args.mode,
        experiment_id="EXP-R12-03",
        expected_family_experiment_ids=("EXP-R12-01", "EXP-R12-02", "EXP-R12-03"),
        family_dev_summary_paths={
            "EXP-R12-01": out_dir / "exp_r12_01_dev_summary.json",
            "EXP-R12-02": out_dir / "exp_r12_02_dev_summary.json",
            "EXP-R12-03": out_dir / "exp_r12_03_dev_summary.json",
        },
        cert_rel_path=cert_rel,
        dev_summary_path=dev_summary_path,
        required_gate_keys=(
            "G1_packet_aligned_min10_triples_and_day_coverage",
            "G2_strict_causality_and_zero_budget_violations",
            "G3_real_2slot_low_price_net_gain_lcb_gt_0p015",
            "G4_beats_S2_S3_S10_and_shift37_halves_gain",
            "G5_delta_safe_ge_0p01_and_high_price_nonneg",
        ),
        frozen_params_path=frozen_params_path,
        frozen_schema=FROZEN_SCHEMA_E3,
        frozen_cross_validator=None,
        dev_provenance_files={
            "mercator802154_bcast_dev_sha256": man_dir / "mercator802154_bcast_dev.json",
            "tetouan849_voibcast_dev_sha256": man_dir / "tetouan849_voibcast_dev.json",
            "mercator_per_triple_csv_sha256": out_dir / "exp_r12_03_mercator_dev_per_triple.csv",
            "mercator_per_day_csv_sha256": out_dir / "exp_r12_03_mercator_dev_per_day_unit.csv",
        },
        dev_manifest_cert_keys={
            "mercator802154_bcast_dev_sha256": "mercator802154_bcast_dev",
            "tetouan849_voibcast_dev_sha256": "tetouan849_voibcast_dev",
        },
        experiment_consumption_lock_path=out_dir / "exp_r12_03_confirm_holdout.lock",
        holdout_targets=(
            {
                "anchor_key_in_cert": "mercator802154_bcast_confirm_holdout",
                "expected_holdout_sha256": cert["pre_anchored_confirm_holdout_sha256"]["mercator802154_bcast_confirm_holdout"],
                "shared_dataset_lock_path": out_dir / "shared_dataset_mercator802154_bcast_confirm_holdout.lock",
                "holdout_manifest_path": man_dir / "mercator802154_bcast_confirm_holdout.json",
            },
            {
                "anchor_key_in_cert": "tetouan849_voibcast_confirm_holdout",
                "expected_holdout_sha256": cert["pre_anchored_confirm_holdout_sha256"]["tetouan849_voibcast_confirm_holdout"],
                "shared_dataset_lock_path": out_dir / "shared_dataset_tetouan849_voibcast_confirm_holdout.lock",
                "holdout_manifest_path": man_dir / "tetouan849_voibcast_confirm_holdout.json",
            },
        ),
        watched_rel_paths=WATCHED_REL_PATHS_E3,
        audit_clearance_path=REPO_ROOT / "rounds" / "round12" / "confirmation" / "R12_S5_holdout_clearance_EXP_R12_03.json",
        expected_git_commit=args.expected_git_commit,
        expected_frozen_sha256=args.expected_frozen_sha256,
        family_p_extractor=lambda obj: float(obj["holm_primary_p_one_sided"]),
        alpha_one_sided=0.05 / 1.0,
    )

    merc_dev = json.loads((man_dir / "mercator802154_bcast_dev.json").read_text(encoding="utf-8"))
    tet_dev = json.loads((man_dir / "tetouan849_voibcast_dev.json").read_text(encoding="utf-8"))
    verify_manifest_descriptor_r12(
        merc_dev,
        {
            "dataset_id": "DS-EXT-OPENWSN-MERCATOR-802154",
            "manifest_role": "dev",
            "n_qualifying_triples": int(cert["datasets"]["mercator802154_bcast"]["n_qualifying_triples"]),
            "n_fit": int(cert["datasets"]["mercator802154_bcast"]["n_fit_bursts_100pkt"]),
            "n_cal": int(cert["datasets"]["mercator802154_bcast"]["n_cal_bursts_100pkt"]),
            "n_val": int(cert["datasets"]["mercator802154_bcast"]["n_val_bursts_100pkt"]),
        },
        dataset_label="mercator802154_bcast_dev",
        split_list_count_keys={"fit": "n_fit", "cal": "n_cal", "val": "n_val"},
    )
    verify_manifest_descriptor_r12(
        tet_dev,
        {
            "dataset_id": "DS-EXT-UCI-TETOUAN-POWER-849",
            "manifest_role": "dev",
            "min_guard_band_empty_hours": 168,
            "n_fit": int(cert["datasets"]["tetouan849_voibcast"]["n_fit"]),
            "n_cal": int(cert["datasets"]["tetouan849_voibcast"]["n_cal"]),
            "n_val": int(cert["datasets"]["tetouan849_voibcast"]["n_val"]),
        },
        dataset_label="tetouan849_voibcast_dev",
        split_list_count_keys={"fit": "n_fit", "cal": "n_cal", "val": "n_val"},
    )

    seed_ledger = CallLevelSeedLedgerR12(
        {
            "moving_block_bootstrap_seed0": {
                "seed": 0,
                "role": "e3_7day_moving_block_bootstrap_10000_seed0",
                "paired_with": None,
            },
            "env_a_fit_sim": {"seed": 120301, "role": "env_A_markov_fit_bursts", "paired_with": None},
            "env_a_cal_sim": {"seed": 120302, "role": "env_A_markov_cal_bursts", "paired_with": None},
            "env_a_eval_sim": {"seed": 120303, "role": "env_A_markov_eval_bursts", "paired_with": None},
        }
    )

    # Step 1: Fit Tetouan load-rise logistic regression (`lambda_reg = 1/200`) on `fit` and Platt calibration on `cal` (§E3.2)
    x_t_fit = np.array([r["features_8d"] for r in tet_dev["fit"]], dtype=np.float64)
    f_t_fit = np.array([r["fact_rise_next"] for r in tet_dev["fit"]], dtype=np.int64)
    d_t_fit = np.array([r["day_index"] for r in tet_dev["fit"]], dtype=np.int64)

    x_t_cal = np.array([r["features_8d"] for r in tet_dev["cal"]], dtype=np.float64)
    f_t_cal = np.array([r["fact_rise_next"] for r in tet_dev["cal"]], dtype=np.int64)
    d_t_cal = np.array([r["day_index"] for r in tet_dev["cal"]], dtype=np.int64)

    if args.mode == "dev":
        tet_eval_recs = tet_dev["val"]
        merc_eval_recs = merc_dev["val"]
    else:
        tet_hold = json.loads((man_dir / "tetouan849_voibcast_confirm_holdout.json").read_text(encoding="utf-8"))
        merc_hold = json.loads((man_dir / "mercator802154_bcast_confirm_holdout.json").read_text(encoding="utf-8"))
        tet_eval_recs = tet_hold["confirm_holdout"]
        merc_eval_recs = merc_hold["confirm_holdout"]

    x_t_eval = np.array([r["features_8d"] for r in tet_eval_recs], dtype=np.float64)
    f_t_eval = np.array([r["fact_rise_next"] for r in tet_eval_recs], dtype=np.int64)
    d_t_eval = np.array([r["day_index"] for r in tet_eval_recs], dtype=np.int64)

    task_prep = fit_standardizer_and_logistic_scorer(x_t_fit, f_t_fit, lambda_reg_q=Fraction(1, 200))
    keep = np.asarray(task_prep["keep_indices"], dtype=np.int64)
    mu_r = np.asarray(task_prep["mu_raw_active"], dtype=np.float64)
    sd_r = np.asarray(task_prep["std_raw_active"], dtype=np.float64)
    b_lr = float(task_prep["logistic_b"])
    w_lr = np.asarray(task_prep["logistic_w"], dtype=np.float64)

    logits_fit = b_lr + ((x_t_fit[:, keep] - mu_r) / sd_r) @ w_lr
    logits_cal = b_lr + ((x_t_cal[:, keep] - mu_r) / sd_r) @ w_lr
    logits_eval = b_lr + ((x_t_eval[:, keep] - mu_r) / sd_r) @ w_lr

    platt_a, platt_b = fit_frozen_platt_calibrator(logits_cal, f_t_cal)
    r_post_fit = expit(platt_a + platt_b * logits_fit)
    r_post_cal = expit(platt_a + platt_b * logits_cal)
    r_post_eval = expit(platt_a + platt_b * logits_eval)

    # Step 2: Unpack Real Wireless Broadcast Traces (`Environment B`: OpenWSN Mercator IEEE 802.15.4 100-pkt bursts)
    r1_b_fit, r2_b_fit, _, _ = unpack_mercator_bursts(merc_dev["fit"])
    r1_b_cal, r2_b_cal, _, _ = unpack_mercator_bursts(merc_dev["cal"])
    r1_b_eval, r2_b_eval, camps_b_eval, triples_b_eval = unpack_mercator_bursts(merc_eval_recs)

    fit_stats_b = compute_wireless_fit_statistics(r1_b_fit, r2_b_fit, r_post_fit, f_t_fit)
    dp_s10_b = build_s10_dp_table(r_post_fit, fit_stats_b["j_bar_fit"], fit_stats_b["j_rep_fit"], horizon=50, max_reps=2)
    frozen_hyper_b = select_hyperparams_on_cal(
        r1_b_cal, r2_b_cal, r_post_cal, f_t_cal, d_t_cal, fit_stats_b, dp_s10_b, env_mode="env_B"
    )

    rp100_b_ev, ft100_b_ev, day100_b_ev = pair_bursts_with_task_stream(
        r1_b_eval.shape[0], r_post_eval, f_t_eval, d_t_eval, 100
    )
    rp50_b_ev, ft50_b_ev, day50_b_ev = pair_bursts_with_task_stream(
        r1_b_eval.shape[0], r_post_eval, f_t_eval, d_t_eval, 50
    )

    # Evaluate Environment B: Table A (1-slot) + Table B (2-slot low-price c_L=1/16 & high-price c_H=1/4)
    env_b_table_a = evaluate_all_policies_table_a_1slot(
        r1_b_eval, r2_b_eval, rp100_b_ev, ft100_b_ev, env_mode="env_B", fit_stats=fit_stats_b, frozen_hyper=frozen_hyper_b
    )
    env_b_table_b_low = evaluate_all_policies_table_b_2slot(
        r1_b_eval,
        r2_b_eval,
        rp50_b_ev,
        ft50_b_ev,
        env_mode="env_B",
        ack_cost_subunits=1,
        fit_stats=fit_stats_b,
        dp_s10=dp_s10_b,
        frozen_hyper=frozen_hyper_b,
    )
    env_b_table_b_high = evaluate_all_policies_table_b_2slot(
        r1_b_eval,
        r2_b_eval,
        rp50_b_ev,
        ft50_b_ev,
        env_mode="env_B",
        ack_cost_subunits=4,
        fit_stats=fit_stats_b,
        dp_s10=dp_s10_b,
        frozen_hyper=frozen_hyper_b,
    )

    # Environment C: Full 37-slot circular shift counterfactual on BOTH training and eval bursts (§E3.4)!
    r2_c_fit = np.roll(r2_b_fit, 37, axis=1)
    r2_c_eval = np.roll(r2_b_eval, 37, axis=1)
    fit_stats_c = compute_wireless_fit_statistics(r1_b_fit, r2_c_fit, r_post_fit, f_t_fit)
    dp_s10_c = build_s10_dp_table(r_post_fit, fit_stats_c["j_bar_fit"], fit_stats_c["j_rep_fit"], horizon=50, max_reps=2)
    env_c_table_b_low = evaluate_all_policies_table_b_2slot(
        r1_b_eval,
        r2_c_eval,
        rp50_b_ev,
        ft50_b_ev,
        env_mode="env_B",
        ack_cost_subunits=1,
        fit_stats=fit_stats_c,
        dp_s10=dp_s10_c,
        frozen_hyper=frozen_hyper_b,
    )

    # Report actual wireless statistics in Env B vs Env C (marginals, co-occurrence, spatial & temporal correlation)
    q1_eval_b = float(np.mean(r1_b_eval))
    q2_eval_b = float(np.mean(r2_b_eval))
    j_eval_b = float(np.mean(r1_b_eval * r2_b_eval))
    j_eval_c = float(np.mean(r1_b_eval * r2_c_eval))
    den_b = max(1e-12, float(np.sqrt(q1_eval_b * (1.0 - q1_eval_b) * q2_eval_b * (1.0 - q2_eval_b))))
    rho_spatial_b = (j_eval_b - q1_eval_b * q2_eval_b) / den_b
    rho_spatial_c = (j_eval_c - q1_eval_b * q2_eval_b) / den_b
    # Lag-1 temporal correlation of joint delivery within 100-packet bursts
    j_seq_b = (r1_b_eval * r2_b_eval).astype(np.float64)
    j_prev, j_next = j_seq_b[:, :-1].reshape(-1), j_seq_b[:, 1:].reshape(-1)
    rho_temp_lag1_b = (
        float(np.corrcoef(j_prev, j_next)[0, 1]) if float(np.std(j_prev)) > 1e-12 else 0.0
    )

    # Step 3: Evaluate Environment A (Fixed-Marginal q=4/5, Unknown Dwell T in {2,4,8,16,21,32,64,128})
    r1_a_fit, r2_a_fit, _, _ = simulate_env_a_markov_bursts(40, seed_ledger.spawn_pcg64("env_a_fit_sim"))
    r1_a_cal, r2_a_cal, _, _ = simulate_env_a_markov_bursts(30, seed_ledger.spawn_pcg64("env_a_cal_sim"))
    r1_a_eval, r2_a_eval, true_j_a_eval, true_T_a_eval = simulate_env_a_markov_bursts(
        60, seed_ledger.spawn_pcg64("env_a_eval_sim")
    )
    fit_stats_a = compute_wireless_fit_statistics(r1_a_fit, r2_a_fit, r_post_fit, f_t_fit)
    # Enforce exact theoretical marginals q=0.8, j_bar=0.70, j_rep=(1 - 2*0.04 + 0.10^2)=0.93 in Env A
    fit_stats_a["q1_fit"] = 0.8
    fit_stats_a["q2_fit"] = 0.8
    fit_stats_a["j_bar_fit"] = 0.70
    dp_s10_a = build_s10_dp_table(r_post_fit, fit_stats_a["j_bar_fit"], fit_stats_a["j_rep_fit"], horizon=50, max_reps=2)
    frozen_hyper_a = select_hyperparams_on_cal(
        r1_a_cal, r2_a_cal, r_post_cal, f_t_cal, d_t_cal, fit_stats_a, dp_s10_a, env_mode="env_A"
    )
    rp100_a_ev, ft100_a_ev, _ = pair_bursts_with_task_stream(r1_a_eval.shape[0], r_post_eval, f_t_eval, d_t_eval, 100)
    rp50_a_ev, ft50_a_ev, _ = pair_bursts_with_task_stream(r1_a_eval.shape[0], r_post_eval, f_t_eval, d_t_eval, 50)

    env_a_table_a = evaluate_all_policies_table_a_1slot(
        r1_a_eval,
        r2_a_eval,
        rp100_a_ev,
        ft100_a_ev,
        env_mode="env_A",
        fit_stats=fit_stats_a,
        frozen_hyper=frozen_hyper_a,
        bursts_true_j_oracle=true_j_a_eval,
    )
    env_a_table_b_low = evaluate_all_policies_table_b_2slot(
        r1_a_eval,
        r2_a_eval,
        rp50_a_ev,
        ft50_a_ev,
        env_mode="env_A",
        ack_cost_subunits=1,
        fit_stats=fit_stats_a,
        dp_s10=dp_s10_a,
        frozen_hyper=frozen_hyper_a,
        bursts_true_j_oracle_50=true_j_a_eval[:, 0::2],
    )
    env_a_table_b_high = evaluate_all_policies_table_b_2slot(
        r1_a_eval,
        r2_a_eval,
        rp50_a_ev,
        ft50_a_ev,
        env_mode="env_A",
        ack_cost_subunits=4,
        fit_stats=fit_stats_a,
        dp_s10=dp_s10_a,
        frozen_hyper=frozen_hyper_a,
        bursts_true_j_oracle_50=true_j_a_eval[:, 0::2],
    )

    # Dwell-length breakdown in Environment A Table A (showing exact T crossover under c_L vs c_H!)
    env_a_by_dwell: dict[str, Any] = {}
    lam_res = float(Fraction(146, 625))
    for T_val in DWELL_GRID_ENV_A:
        mk = true_T_a_eval == T_val
        v_s2_t = float(np.mean(env_a_table_a["per_burst_gross_payoffs"]["S2_static_mean_cooccur"][mk]))
        v_s4_t = float(np.mean(env_a_table_a["per_burst_gross_payoffs"]["S4_full_ack_causal_filter"][mk]))
        v_s8_t = float(np.mean(env_a_table_a["per_burst_gross_payoffs"]["S8_voi_selective_ack"][mk]))
        u_s8_t = float(np.mean(env_a_table_a["per_burst_ack_rates"]["S8_voi_selective_ack"][mk]))
        v_ora_t = float(np.mean(env_a_table_a["per_burst_gross_payoffs"]["S11_offline_state_oracle"][mk]))
        env_a_by_dwell[str(T_val)] = {
            "oracle_gain_vs_S2": v_ora_t - v_s2_t,
            "S4_full_ack_gross_gain": v_s4_t - v_s2_t,
            "S4_full_ack_net_cL": (v_s4_t - v_s2_t) - (1.0 / 16.0) * lam_res,
            "S4_full_ack_net_cH": (v_s4_t - v_s2_t) - (1.0 / 4.0) * lam_res,
            "S8_voi_gross_gain": v_s8_t - v_s2_t,
            "S8_voi_ack_rate": u_s8_t,
            "S8_voi_net_cL": (v_s8_t - v_s2_t) - (1.0 / 16.0) * u_s8_t * lam_res,
            "S8_voi_net_cH": (v_s8_t - v_s2_t) - (1.0 / 4.0) * u_s8_t * lam_res,
        }

    # Step 4: Continuous & 4-level quadratic control negative check (§1.4 & E3.3)
    quad_ctrl_b = verify_quadratic_control_bound_and_sim(
        rp100_b_ev.reshape(-1),
        r1_b_eval.reshape(-1),
        r2_b_eval.reshape(-1),
        fit_stats_b["q1_fit"],
        fit_stats_b["q2_fit"],
        fit_stats_b["j_bar_fit"],
    )

    # Step 5: Primary Endpoint & 7-Day Moving-Block Bootstrap (`seed = 0`, `10,000` iters, `1/60` LCB, §E3.8)
    gamma_star = frozen_hyper_b["gamma_star_table_b_low"]
    gamma_0 = frozen_hyper_b["gamma_0_star_table_b_low"]
    burst_diff_low = (
        env_b_table_b_low["per_burst_net_payoffs"][gamma_star]
        - env_b_table_b_low["per_burst_net_payoffs"][gamma_0]
    )
    burst_diff_high = (
        env_b_table_b_high["per_burst_net_payoffs"][gamma_star]
        - env_b_table_b_high["per_burst_net_payoffs"][gamma_0]
    )
    burst_diff_shift_c = (
        env_c_table_b_low["per_burst_net_payoffs"][gamma_star]
        - env_c_table_b_low["per_burst_net_payoffs"][gamma_0]
    )

    delta_net_low = float(np.mean(burst_diff_low))
    delta_net_high = float(np.mean(burst_diff_high))
    delta_net_shift_c = float(np.mean(burst_diff_shift_c))

    # Aggregate by complete test day (`day50_b_ev`) for 7-day moving-block bootstrap
    unique_days = sorted(set(day50_b_ev.tolist()))
    per_day_rows: list[dict[str, Any]] = []
    daily_diffs: list[float] = []
    for d_id in unique_days:
        mk = day50_b_ev == d_id
        d_diff_l = float(np.mean(burst_diff_low[mk]))
        d_diff_h = float(np.mean(burst_diff_high[mk]))
        daily_diffs.append(d_diff_l)
        per_day_rows.append(
            {
                "day_index": int(d_id),
                "n_paired_bursts": int(np.sum(mk)),
                "gamma_star_V_low": float(np.mean(env_b_table_b_low["per_burst_net_payoffs"][gamma_star][mk])),
                "gamma_0_star_V_low": float(np.mean(env_b_table_b_low["per_burst_net_payoffs"][gamma_0][mk])),
                "Delta_net_low": d_diff_l,
                "Delta_net_high": d_diff_h,
            }
        )

    rng_boot = seed_ledger.spawn_pcg64("moving_block_bootstrap_seed0")
    mbb_res = moving_block_bootstrap_one_sided_lcb(
        daily_diffs, rng_boot, block_len=7, n_boot=10000, alpha_one_sided=1.0 / 60.0
    )
    rng_receipt = seed_ledger.finalize_and_export()

    # Also aggregate per qualifying wireless triple (`per_triple_csv_path`)
    unique_triples = sorted(set(triples_b_eval))
    t_arr = np.asarray(triples_b_eval)
    per_triple_rows: list[dict[str, Any]] = []
    for tid in unique_triples:
        mk = t_arr == tid
        q1_t = float(np.mean(r1_b_eval[mk]))
        q2_t = float(np.mean(r2_b_eval[mk]))
        j_t = float(np.mean(r1_b_eval[mk] * r2_b_eval[mk]))
        per_triple_rows.append(
            {
                "triple_id": tid,
                "n_eval_bursts_100pkt": int(np.sum(mk)),
                "eval_q1": q1_t,
                "eval_q2": q2_t,
                "eval_j11": j_t,
                "eval_S2_static_V": float(np.mean(env_b_table_b_low["per_burst_net_payoffs"]["S2_static_mean_cooccur"][mk])),
                "eval_S3_marginal_V": float(np.mean(env_b_table_b_low["per_burst_net_payoffs"]["S3_marginal_tracker_only"][mk])),
                "eval_S4_full_ack_V": float(np.mean(env_b_table_b_low["per_burst_net_payoffs"]["S4_paid_ack_causal_filter"][mk])),
                "eval_S8_voi_hybrid_V": float(np.mean(env_b_table_b_low["per_burst_net_payoffs"]["S8_voi_hybrid_ack_and_dp_rep"][mk])),
                "eval_S10_zero_fb_dp_rep2_V": float(np.mean(env_b_table_b_low["per_burst_net_payoffs"]["S10_zero_fb_causal_dp_rep2"][mk])),
                "eval_S11_oracle_V": float(np.mean(env_b_table_b_low["per_burst_net_payoffs"]["S11_offline_state_and_rep_oracle"][mk])),
                "Delta_gamma_star_minus_gamma_0_low": float(np.mean(burst_diff_low[mk])),
                "Delta_gamma_star_minus_gamma_0_high": float(np.mean(burst_diff_high[mk])),
            }
        )

    csv_triple_sha = write_lossless_csv_r12(per_triple_csv_path, per_triple_rows)
    csv_day_sha = write_lossless_csv_r12(per_day_csv_path, per_day_rows)

    # Exact rational weighted sign-flip across days vs SESOI = 3/200 = 0.015 (for Holm family p-value!)
    wsf_days_0p015 = exact_rational_weighted_signflip_test_r12(
        [Fraction(d) for d in daily_diffs],
        delta_q=Fraction(3, 200),
        scale_factor=100000,
        cap=None,
        forbid_capping=True,
    )
    lag1_days = compute_within_block_lag1_autocorr_r12(
        daily_diffs, [int(d) // 21 for d in unique_days]
    )

    # Step 6: Directional Disagreement Calibration Audit (`E_dis`, `E_signed`, `delta_safe`, §E3.7) + Round 11 Bin 8
    cal_tr = env_b_table_b_low["calibration_trace"]
    cal_audit_s8_vs_s10 = audit_10bin_and_tasklevel_calibration(
        cal_tr["r_post"],
        cal_tr["f_true"],
        cal_tr["B_t_s8_vs_s10"],
        realized_delta_net=(
            env_b_table_b_low["policies"]["S8_voi_hybrid_ack_and_dp_rep"]["V_net_realized"]
            - env_b_table_b_low["policies"]["S10_zero_fb_causal_dp_rep2"]["V_net_realized"]
        ),
        sesoi=0.015,
    )
    cal_audit_s4_vs_s2 = audit_10bin_and_tasklevel_calibration(
        cal_tr["r_post"],
        cal_tr["f_true"],
        cal_tr["B_t_s4_vs_s2"],
        realized_delta_net=(
            env_b_table_b_low["policies"]["S4_paid_ack_causal_filter"]["V_net_realized"]
            - env_b_table_b_low["policies"]["S2_static_mean_cooccur"]["V_net_realized"]
        ),
        sesoi=0.015,
    )
    r11_bin8_audit = audit_r11_tetouan_bin8_provenance()

    # Step 7: Evaluate Five Hard Gates G1..G5 (§E3.8)
    n_qual_triples = int(merc_dev["n_qualifying_triples"])
    n_unique_merc_eval_campaigns = len(set(camps_b_eval))
    # Note §E3.8 G1 requires >= 10 qualifying triples and >= 28 wireless test days on FlockLab;
    # Mercator Lille has >= 10 qualifying triples & 84 paired Tetouan test days across 3 separate wireless campaigns
    # (`2017-06-21`, `06-22`, `06-23`), so we check BOTH wireless campaign day count (`>= 28` strictly enforced!) and
    # record transparent proxy-fallback status per §4.1 ("如果数据资格不满足，应记为不可判定，不能把数据不合格计为理论失败")!
    g1_triples_ok = bool(n_qual_triples >= 10 and len(unique_days) >= 28)
    g1_wireless_28days_ok = bool(n_unique_merc_eval_campaigns >= 28)
    g1_pass = bool(g1_triples_ok and g1_wireless_28days_ok)

    tot_violations = int(env_b_table_b_low["budget_violations"]) + int(env_b_table_b_high["budget_violations"]) + int(
        env_a_table_b_low["budget_violations"]
    )
    g2_pass = bool(tot_violations == 0)
    g3_pass = bool(mbb_res["lcb_one_sided_1_over_60"] > 0.015)

    v_gs = env_b_table_b_low["policies"][gamma_star]["V_net_realized"]
    v_s2 = env_b_table_b_low["policies"]["S2_static_mean_cooccur"]["V_net_realized"]
    v_s3 = env_b_table_b_low["policies"]["S3_marginal_tracker_only"]["V_net_realized"]
    v_s10 = env_b_table_b_low["policies"]["S10_zero_fb_causal_dp_rep2"]["V_net_realized"]
    g4_pass = bool(
        (v_gs > v_s2)
        and (v_gs > v_s3)
        and (v_gs > v_s10)
        and (delta_net_low > 0.0 and delta_net_shift_c <= 0.5 * delta_net_low)
    )

    # Seasonal split stability across second-half quarters Q2 & Q3 of eval stream
    mid_b = len(burst_diff_low) // 2
    first_half_pos = float(np.mean(burst_diff_low[:mid_b])) > 0.0
    second_half_pos = float(np.mean(burst_diff_low[mid_b:])) > 0.0
    g5_pass = bool(
        cal_audit_s8_vs_s10["delta_safe"] >= 0.01
        and first_half_pos
        and second_half_pos
        and delta_net_high >= 0.0
    )
    all_gates = bool(g1_pass and g2_pass and g3_pass and g4_pass and g5_pass)

    # Grading per §E3.9
    if all_gates:
        verdict = "FLAGSHIP_PAID_CAUSAL_SPATIAL_CORRELATION"
    elif (
        env_b_table_a["policies"][frozen_hyper_b["gamma_star_table_a_low"]]["G_net_cL_lam146_625"] >= 0.015
        and not g3_pass
    ):
        verdict = "RESTRICTED_1SLOT_LOW_PRICE_NICHE_ONLY_ELIMINATED_BY_2SLOT_SUBSTITUTION"
    elif (
        env_a_table_a["policies"]["S11_offline_state_oracle"]["G_gross_vs_S2"] >= 0.015
        and not g3_pass
    ):
        verdict = "SHORT_THEORY_COUNTEREXAMPLE_ORACLE_POSITIVE_PAID_CAUSAL_BELOW_SESOI"
    else:
        verdict = "ENGINEERING_ELIMINATED_STATIC_COOCCUR_OR_ZERO_FB_RETRANSMISSION_WINS"

    if args.mode == "dev":
        frozen_payload = {
            "experiment_id": "EXP-R12-03",
            "task_scorer_and_platt": {
                "n_fit": task_prep["n_fit"],
                "logistic_b": task_prep["logistic_b"],
                "logistic_w": task_prep["logistic_w"],
                "platt_intercept": platt_a,
                "platt_slope": platt_b,
            },
            "env_B_selected_policies": frozen_hyper_b,
            "env_A_selected_policies": frozen_hyper_a,
        }
        frozen_params_path.write_text(json.dumps(frozen_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        frozen_sha = sha256_file(frozen_params_path)
    else:
        frozen_sha = sha256_file(frozen_params_path)

    watched_digests = collect_watched_file_digests_r12(
        REPO_ROOT, [cert_rel, "experiments/r12_exact_stats.py"] + list(WATCHED_REL_PATHS_E3)
    )

    summary_obj = {
        "experiment_id": "EXP-R12-03",
        "mode": args.mode,
        "gate_receipt": gate_receipt,
        "protocol_constants_verified": verified_consts,
        "runtime_environment": collect_runtime_environment_r12(),
        "elapsed_seconds": round(time.time() - t0, 3),
        "gpu_hours_used": 0.0,
        "holm_primary_p_one_sided": float(wsf_days_0p015["p_exact_one_sided"]),
        "gates": {
            "G1_packet_aligned_min10_triples_and_day_coverage": g1_pass,
            "G1_detail_min10_triples_and_28_task_days": g1_triples_ok,
            "G1_detail_28_distinct_wireless_campaign_days": g1_wireless_28days_ok,
            "G2_strict_causality_and_zero_budget_violations": g2_pass,
            "G3_real_2slot_low_price_net_gain_lcb_gt_0p015": g3_pass,
            "G4_beats_S2_S3_S10_and_shift37_halves_gain": g4_pass,
            "G5_delta_safe_ge_0p01_and_high_price_nonneg": g5_pass,
        },
        "holdout_eligible": bool(all_gates and (float(wsf_days_0p015["p_exact_one_sided"]) < (1.0 / 60.0))),
        "pre_registered_verdict": verdict,
        "wireless_env_B_diagnostics": {
            "n_qualifying_triples": n_qual_triples,
            "n_eval_bursts_100pkt": int(r1_b_eval.shape[0]),
            "n_distinct_wireless_eval_campaigns": n_unique_merc_eval_campaigns,
            "eval_q1_marginal": q1_eval_b,
            "eval_q2_marginal": q2_eval_b,
            "eval_j11_cooccurrence": j_eval_b,
            "eval_spatial_pearson_rho": rho_spatial_b,
            "eval_temporal_lag1_rho_joint": rho_temp_lag1_b,
            "env_C_shifted37_j11": j_eval_c,
            "env_C_shifted37_residual_spatial_rho": rho_spatial_c,
        },
        "primary_endpoint_env_B_table_B": {
            "frozen_gamma_star": gamma_star,
            "frozen_gamma_0_star": gamma_0,
            "Delta_net_low_c1_16": delta_net_low,
            "Delta_net_high_c1_4": delta_net_high,
            "Delta_net_env_C_shifted37_low": delta_net_shift_c,
            "moving_block_bootstrap_7day_10000_seed0": mbb_res,
            "weighted_signflip_days_vs_0p015": wsf_days_0p015,
            "daily_within_quarter_lag1_autocorr": lag1_days,
        },
        "env_B_table_A_1slot": {
            "policies": env_b_table_a["policies"],
        },
        "env_B_table_B_2slot_low_c1_16": {
            "budget_violations": env_b_table_b_low["budget_violations"],
            "policies": env_b_table_b_low["policies"],
        },
        "env_B_table_B_2slot_high_c1_4": {
            "budget_violations": env_b_table_b_high["budget_violations"],
            "policies": env_b_table_b_high["policies"],
        },
        "env_C_shifted37_table_B_2slot_low": {
            "policies": env_c_table_b_low["policies"],
        },
        "env_A_fixed_marginal_unknown_dwell": {
            "dwell_grid": list(DWELL_GRID_ENV_A),
            "table_A_1slot_policies": env_a_table_a["policies"],
            "table_B_2slot_low_policies": env_a_table_b_low["policies"],
            "table_B_2slot_high_policies": env_a_table_b_high["policies"],
            "table_A_by_true_dwell_T": env_a_by_dwell,
        },
        "quadratic_control_negative_check": quad_ctrl_b,
        "calibration_and_safety_radius_audit": {
            "S8_vs_S10_table_B_low": cal_audit_s8_vs_s10,
            "S4_vs_S2_table_B_low": cal_audit_s4_vs_s2,
            "round11_tetouan_0indexed_bin8_cross_audit": r11_bin8_audit,
        },
        "seed_ledger_call_trace": {
            "num_registered_endpoints": rng_receipt["num_registered_endpoints"],
            "num_actual_rng_calls": rng_receipt["num_actual_rng_calls"],
            "zero_unregistered_reuse": rng_receipt["zero_unregistered_reuse"],
        },
        "provenance": {
            "split_certificate_sha256": sha256_file(REPO_ROOT / cert_rel),
            "frozen_params_sha256": frozen_sha,
            "mercator802154_bcast_dev_sha256": sha256_file(man_dir / "mercator802154_bcast_dev.json"),
            "tetouan849_voibcast_dev_sha256": sha256_file(man_dir / "tetouan849_voibcast_dev.json"),
            "mercator_per_triple_csv_sha256": csv_triple_sha,
            "mercator_per_day_csv_sha256": csv_day_sha,
            "watched_source_sha256": watched_digests,
        },
    }

    out_summary_p = out_dir / f"exp_r12_03_{args.mode}_summary.json"
    out_summary_p.write_text(json.dumps(summary_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"[EXP-R12-03] Completed mode={args.mode} verdict={verdict} "
        f"gamma*={gamma_star} vs gamma0*={gamma_0} Delta_net_low={delta_net_low:+.5f}"
    )


if __name__ == "__main__":
    main()
