#!/usr/bin/env python3
"""Stage 4 & Locked Stage 5 Runner for Round 11 EXP-R11-02:
Equal-Marginal Broadcast Reliability (`p = 0.80`) Under Hard Single-Slot Deadlines:
Spatial Erasure Correlation (`rho = 0` vs `rho = 0.75`) Creates Positive Team Decision Value
Over Every Calibrated Posterior LUT, Collapsing Under Two-Slot Repeated Broadcast.

Strictly implements `rounds/round11/protocols/R11_S4_PREREGISTERED_PROTOCOL.md` Section 4
with zero post-hoc degrees of freedom and full `experiments/r11_exact_stats.py` verification.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.exp_r11_02_spatial_corr_broadcast.bcast_exact_core import (
    evaluate_bcast_policies_exact,
    exact_broadcast_regime_params,
    fit_10bin_posterior_calibrator,
    fit_all_bcast_policies_on_cal,
)
from experiments.r11_exact_stats import (
    enforce_r11_pre_holdout_gate,
    exact_weighted_signflip_test_r11,
    sha256_file,
    validate_frozen_schema_r11,
    verify_manifest_descriptor_r11,
    verify_seed_ledger_r11,
    write_lossless_csv_r11,
)

EXPERIMENT_ID = "EXP-R11-02"
EXPECTED_HOLM_FAMILY = ("EXP-R11-01", "EXP-R11-02")
CERT_REL_PATH = "rounds/round11/audits/R11_split_verification_report.json"
WATCHED_REL_PATHS = [
    "rounds/round11/protocols/R11_S4_PREREGISTERED_PROTOCOL.md",
    "scripts/prepare_and_verify_r11_datasets.py",
    "experiments/exp_r11_01_zero_cr_fact_forgetting/rdp_exact_core.py",
    "experiments/exp_r11_01_zero_cr_fact_forgetting/run_exp_r11_01.py",
    "experiments/exp_r11_02_spatial_corr_broadcast/bcast_exact_core.py",
    "experiments/exp_r11_02_spatial_corr_broadcast/run_exp_r11_02.py",
]

P_MARGINAL_Q = Fraction(4, 5)
RHO_L_Q = Fraction(0, 1)
RHO_H_Q = Fraction(3, 4)
PI_L_Q = Fraction(1, 2)
B_GAIN_Q = Fraction(1, 1)
C_FA_Q = Fraction(1, 2)
C_MIS_MAIN_Q = Fraction(5, 2)
C_MIS_INTERIOR_Q = Fraction(3, 2)

EXPECTED_TETOUAN_DEV_DESC = {
    "dataset_id": "DS-EXT-UCI-TETOUAN-POWER-849",
    "manifest_role": "dev",
    "min_bidirectional_guard_hours": 168,
    "n_fit": 2012,
    "n_cal": 1340,
    "n_val": 2012,
    "n_val_day_clusters": 84,
    "n_val_week_clusters": 12,
}
EXPECTED_TETOUAN_HOLD_DESC = {
    "dataset_id": "DS-EXT-UCI-TETOUAN-POWER-849",
    "manifest_role": "confirm_holdout",
    "min_bidirectional_guard_hours": 168,
    "n_confirm_holdout": 668,
    "n_confirm_holdout_day_clusters": 28,
}
EXPECTED_MHEALTH_DEV_DESC = {
    "dataset_id": "DS-EXT-UCI-MHEALTH-319",
    "manifest_role": "dev",
    "min_intra_bout_purged_samples": 100,
    "n_dev_subjects": 7,
    "n_fit": 1472,
    "n_cal": 1241,
    "n_val": 1462,
}
EXPECTED_MHEALTH_HOLD_DESC = {
    "dataset_id": "DS-EXT-UCI-MHEALTH-319",
    "manifest_role": "confirm_holdout",
    "n_confirm_holdout_subjects": 3,
    "n_confirm_holdout": 1975,
}

REGISTERED_SEEDS_DEV = {
    "tetouan_cal_shuf_dev": 110201,
    "tetouan_eval_shuf_dev": 110202,
    "tetouan_boot_dev": 110203,
    "mhealth_cal_shuf_dev": 110204,
    "mhealth_eval_shuf_dev": 110205,
    "mhealth_boot_dev": 110206,
    "tetouan_cmis15_shuf_dev": 110207,
}
REGISTERED_SEEDS_HOLDOUT = {
    "tetouan_eval_shuf_holdout": 110208,
    "tetouan_boot_holdout": 110209,
    "mhealth_eval_shuf_holdout": 110210,
    "mhealth_boot_holdout": 110211,
}

POLICY_SUBSCHEMA: dict[str, Any] = {
    "type": "dict",
    "required": {
        "tau_L_float": {"type": "number", "min_val": 0.0, "max_val": 5.0},
        "tau_H_float": {"type": "number", "min_val": 0.0, "max_val": 5.0},
        "tau_mix_float": {"type": "number", "min_val": 0.0, "max_val": 5.0},
        "b3_blind_posterior_lut": {"type": "array", "shape": (10,), "dtype": "int", "int_range": (0, 1)},
        "b4_csi_only_actions": {"type": "array", "shape": (2,), "dtype": "int", "int_range": (0, 1)},
        "b5_csi_gate_flags": {"type": "array", "shape": (2,), "dtype": "int", "int_range": (0, 1)},
        "b5_min_bin_threshold": {"type": "int", "int_range": (0, 10)},
        "b7_shuffled_recal_lut_pseudo0": {"type": "array", "shape": (10,), "dtype": "int", "int_range": (0, 1)},
        "b7_shuffled_recal_lut_pseudo1": {"type": "array", "shape": (10,), "dtype": "int", "int_range": (0, 1)},
        "m2_full_cal_lut_L": {"type": "array", "shape": (10,), "dtype": "int", "int_range": (0, 1)},
        "m2_full_cal_lut_H": {"type": "array", "shape": (10,), "dtype": "int", "int_range": (0, 1)},
        "tau_or_L_float": {"type": "number", "min_val": 0.0, "max_val": 5.0},
        "tau_or_H_float": {"type": "number", "min_val": 0.0, "max_val": 5.0},
        "tau_or_mix_float": {"type": "number", "min_val": 0.0, "max_val": 5.0},
        "two_slot_or_blind_lut": {"type": "array", "shape": (10,), "dtype": "int", "int_range": (0, 1)},
    },
}

DATASET_FROZEN_SUBSCHEMA_02: dict[str, Any] = {
    "type": "dict",
    "required": {
        "mu1_fit": {"type": "number"},
        "std1_fit": {"type": "number", "min_val": 1e-12},
        "mu2_fit": {"type": "number"},
        "std2_fit": {"type": "number", "min_val": 1e-12},
        "theta_80_next_sum_fit": {"type": "number"},
        "calibrator_10bin": {
            "type": "dict",
            "required": {
                "n_bins": {"type": "int", "int_range": (10, 10)},
                "edges_float": {"type": "array", "shape": (9,)},
                "cal_bin_counts": {"type": "array", "shape": (10,), "dtype": "int", "int_range": (0, 100000)},
                "cal_bin_pos_counts": {"type": "array", "shape": (10,), "dtype": "int", "int_range": (0, 100000)},
                "cal_bin_posteriors": {"type": "array", "shape": (10,), "min_val": 0.0, "max_val": 1.0},
                "cal_global_event_rate": {"type": "number", "min_val": 0.01, "max_val": 0.99},
            },
        },
        "policies_cmis2p5": POLICY_SUBSCHEMA,
    },
}

FROZEN_SCHEMA_R11_02: dict[str, Any] = {
    "type": "dict",
    "required": {
        "experiment_id": {"type": "string", "allowed": [EXPERIMENT_ID]},
        "tetouan849_bcast": DATASET_FROZEN_SUBSCHEMA_02,
        "tetouan849_cmis1p5_policies": POLICY_SUBSCHEMA,
        "mhealth319_bcast": DATASET_FROZEN_SUBSCHEMA_02,
    },
}


def _cross_validate_frozen_r11_02(obj: Any) -> None:
    for ds_k, exp_ncal in (("tetouan849_bcast", 1340), ("mhealth319_bcast", 1241)):
        cal = obj[ds_k]["calibrator_10bin"]
        cnts = [int(x) for x in cal["cal_bin_counts"]]
        pos = [int(x) for x in cal["cal_bin_pos_counts"]]
        if sum(cnts) != exp_ncal:
            raise RuntimeError(f"Frozen cross-check failed on {ds_k}: sum(cal_bin_counts)={sum(cnts)} != {exp_ncal}")
        if any(p > c for p, c in zip(pos, cnts)):
            raise RuntimeError(f"Frozen cross-check failed on {ds_k}: pos_count > bin_count")


def _extract_scores_and_labels(
    records: Sequence[Mapping[str, Any]],
    c1_k: str,
    c2_k: str,
    n1_k: str,
    n2_k: str,
    mu1: float,
    sd1: float,
    mu2: float,
    sd2: float,
    theta80: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    v_c1 = np.array([float(r[c1_k]) for r in records], dtype=np.float64)
    v_c2 = np.array([float(r[c2_k]) for r in records], dtype=np.float64)
    v_n1 = np.array([float(r[n1_k]) for r in records], dtype=np.float64)
    v_n2 = np.array([float(r[n2_k]) for r in records], dtype=np.float64)
    s_curr = (v_c1 - mu1) / sd1 + (v_c2 - mu2) / sd2
    s_next = (v_n1 - mu1) / sd1 + (v_n2 - mu2) / sd2
    y_bin = (s_next > theta80).astype(np.int64)
    return s_curr, s_next, y_bin


def fit_dataset_pipeline(
    fit_records: Sequence[Mapping[str, Any]],
    cal_records: Sequence[Mapping[str, Any]],
    c1_k: str,
    c2_k: str,
    n1_k: str,
    n2_k: str,
    reg_L_main: Mapping[str, Any],
    reg_H_main: Mapping[str, Any],
    cal_shuf_seed: int,
) -> dict[str, Any]:
    f_c1 = np.array([float(r[c1_k]) for r in fit_records], dtype=np.float64)
    f_c2 = np.array([float(r[c2_k]) for r in fit_records], dtype=np.float64)
    mu1, sd1 = float(np.mean(f_c1)), float(np.std(f_c1))
    mu2, sd2 = float(np.mean(f_c2)), float(np.std(f_c2))
    if sd1 <= 1e-12 or sd2 <= 1e-12:
        raise RuntimeError("Degenerate zero-variance sensor on fit")

    f_n1 = np.array([float(r[n1_k]) for r in fit_records], dtype=np.float64)
    f_n2 = np.array([float(r[n2_k]) for r in fit_records], dtype=np.float64)
    s_curr_fit = (f_c1 - mu1) / sd1 + (f_c2 - mu2) / sd2
    s_next_fit = (f_n1 - mu1) / sd1 + (f_n2 - mu2) / sd2
    theta80 = float(np.quantile(s_next_fit, 0.80))

    s_curr_cal, _, y_cal = _extract_scores_and_labels(
        cal_records, c1_k, c2_k, n1_k, n2_k, mu1, sd1, mu2, sd2, theta80
    )
    cal_obj = fit_10bin_posterior_calibrator(s_curr_fit, s_curr_cal, y_cal, n_bins=10)
    edges = np.asarray(cal_obj["edges_float"], dtype=np.float64)
    cal_bins = np.searchsorted(edges, s_curr_cal, side="right").astype(np.int64)
    policies_main = fit_all_bcast_policies_on_cal(
        cal_bins, y_cal, cal_obj["cal_bin_posteriors"], reg_L_main, reg_H_main, pi_L_q=PI_L_Q, shuffle_seed=cal_shuf_seed
    )
    return {
        "mu1_fit": mu1,
        "std1_fit": sd1,
        "mu2_fit": mu2,
        "std2_fit": sd2,
        "theta_80_next_sum_fit": theta80,
        "calibrator_10bin": cal_obj,
        "policies_cmis2p5": policies_main,
    }


def evaluate_bcast_dataset(
    *,
    dataset_name: str,
    eval_records: Sequence[Mapping[str, Any]],
    c1_k: str,
    c2_k: str,
    n1_k: str,
    n2_k: str,
    id_k: str,
    primary_cluster_k: str,
    secondary_cluster_k: str | None,
    frozen_ds: Mapping[str, Any],
    policies_override: Mapping[str, Any] | None,
    reg_L: Mapping[str, Any],
    reg_H: Mapping[str, Any],
    eval_shuf_seed: int,
    boot_seed: int,
    n_boot: int = 2000,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    mu1, sd1 = float(frozen_ds["mu1_fit"]), float(frozen_ds["std1_fit"])
    mu2, sd2 = float(frozen_ds["mu2_fit"]), float(frozen_ds["std2_fit"])
    theta80 = float(frozen_ds["theta_80_next_sum_fit"])
    cal_obj = frozen_ds["calibrator_10bin"]
    edges = np.asarray(cal_obj["edges_float"], dtype=np.float64)
    post_10 = [float(x) for x in cal_obj["cal_bin_posteriors"]]
    pol = policies_override if policies_override is not None else frozen_ds["policies_cmis2p5"]

    s_curr, s_next, y_eval = _extract_scores_and_labels(
        eval_records, c1_k, c2_k, n1_k, n2_k, mu1, sd1, mu2, sd2, theta80
    )
    eval_bins = np.searchsorted(edges, s_curr, side="right").astype(np.int64)
    ev = evaluate_bcast_policies_exact(
        eval_bins, y_eval, post_10, pol, reg_L, reg_H, pi_L=0.5, eval_shuffle_seed=eval_shuf_seed
    )

    v_m1 = ev["v_M1_adaptive_analytical"]
    v_m2 = ev["v_M2_adaptive_full_lut"]
    v_b0 = ev["v_B0_silent"]
    v_b1 = ev["v_B1_always_bcast"]
    v_b2 = ev["v_B2_mixed_threshold"]
    v_b3 = ev["v_B3_blind_posterior_lut"]
    v_b4 = ev["v_B4_csi_only"]
    v_b5 = ev["v_B5_csi_gate_single_thresh"]
    v_b6 = ev["v_B6_shuffled_frozen_realized"]
    v_b7 = ev["v_B7_shuffled_recal_lut"]

    means = {
        "M1_adaptive_analytical": float(np.mean(v_m1)),
        "M2_adaptive_full_cal_lut": float(np.mean(v_m2)),
        "B0_always_silent": float(np.mean(v_b0)),
        "B1_always_broadcast": float(np.mean(v_b1)),
        "B2_analytical_mixed_threshold": float(np.mean(v_b2)),
        "B3_calibrated_posterior_lut": float(np.mean(v_b3)),
        "B4_csi_only_no_semantics": float(np.mean(v_b4)),
        "B5_csi_gate_single_thresh": float(np.mean(v_b5)),
        "B6_shuffled_csi_frozen_realized": float(np.mean(v_b6)),
        "B6_shuffled_csi_frozen_analytic": float(np.mean(ev["v_B6_shuffled_frozen_analytic"])),
        "B7_shuffled_csi_recalibrated_lut": float(np.mean(v_b7)),
        "TwoSlot_OR_adaptive": float(np.mean(ev["v_2slot_OR_csi"])),
        "TwoSlot_OR_blind_lut": float(np.mean(ev["v_2slot_OR_blind"])),
        "TwoSlot_2PC_adaptive": float(np.mean(ev["v_2slot_2PC_csi"])),
    }
    best_blind_val = max(
        means["B0_always_silent"],
        means["B1_always_broadcast"],
        means["B2_analytical_mixed_threshold"],
        means["B3_calibrated_posterior_lut"],
    )
    delta_vs_best_blind = means["M1_adaptive_analytical"] - best_blind_val
    delta_vs_b3 = means["M1_adaptive_analytical"] - means["B3_calibrated_posterior_lut"]
    delta_vs_b7 = means["M1_adaptive_analytical"] - means["B7_shuffled_csi_recalibrated_lut"]
    delta_2slot_or = means["TwoSlot_OR_adaptive"] - means["TwoSlot_OR_blind_lut"]
    model_jensen_mean = float(np.mean(ev["g_model_jensen_vec"]))

    diff_vec = ev["delta_M1_minus_B3_vec"]

    def cluster_stats(ckey: str) -> tuple[np.ndarray, list[str]]:
        cids = sorted({str(r[ckey]) for r in eval_records})
        cmap = {c: idx for idx, c in enumerate(cids)}
        c_sums = np.zeros(len(cids), dtype=np.float64)
        c_cnts = np.zeros(len(cids), dtype=np.float64)
        for idx_s, r in enumerate(eval_records):
            ci = cmap[str(r[ckey])]
            c_sums[ci] += float(diff_vec[idx_s])
            c_cnts[ci] += 1.0
        return c_sums / c_cnts, cids

    prim_c_means, prim_cids = cluster_stats(primary_cluster_k)
    sf_prim_005 = exact_weighted_signflip_test_r11(
        prim_c_means, delta=0.005, scale_factor=100000, cap=None, forbid_capping=True
    )
    sf_prim_000 = exact_weighted_signflip_test_r11(
        prim_c_means, delta=0.0, scale_factor=100000, cap=None, forbid_capping=True
    )

    sec_sf_000: dict[str, Any] | None = None
    if secondary_cluster_k is not None:
        sec_c_means, _ = cluster_stats(secondary_cluster_k)
        sec_sf_000 = exact_weighted_signflip_test_r11(
            sec_c_means, delta=0.0, scale_factor=100000, cap=None, forbid_capping=True
        )

    # Cluster bootstrap over primary clusters (weighting by cluster sample sizes for exact ratio estimator)
    cmap_p = {c: idx for idx, c in enumerate(prim_cids)}
    c_sums_p = np.zeros(len(prim_cids), dtype=np.float64)
    c_cnts_p = np.zeros(len(prim_cids), dtype=np.float64)
    for idx_s, r in enumerate(eval_records):
        ci = cmap_p[str(r[primary_cluster_k])]
        c_sums_p[ci] += float(diff_vec[idx_s])
        c_cnts_p[ci] += 1.0

    rng_boot = np.random.Generator(np.random.PCG64(int(boot_seed)))
    boot_vals = np.empty(n_boot, dtype=np.float64)
    n_cp = len(prim_cids)
    for b_i in range(n_boot):
        draw = rng_boot.integers(0, n_cp, size=n_cp)
        boot_vals[b_i] = float(c_sums_p[draw].sum() / c_cnts_p[draw].sum())

    csv_rows: list[dict[str, Any]] = []
    for idx_s, r in enumerate(eval_records):
        csv_rows.append(
            {
                "dataset": dataset_name,
                "sample_id": str(r[id_k]),
                "primary_cluster_id": str(r[primary_cluster_k]),
                "secondary_cluster_id": str(r[secondary_cluster_k]) if secondary_cluster_k else str(r[primary_cluster_k]),
                "score_curr_zsum": float(s_curr[idx_s]),
                "score_next_zsum": float(s_next[idx_s]),
                "y_true_event": int(y_eval[idx_s]),
                "posterior_bin": int(eval_bins[idx_s]),
                "r_calibrated": float(ev["r_posterior_vec"][idx_s]),
                "v_M1_adaptive": float(v_m1[idx_s]),
                "v_M2_full_lut": float(v_m2[idx_s]),
                "v_B2_mixed_thresh": float(v_b2[idx_s]),
                "v_B3_blind_lut": float(v_b3[idx_s]),
                "v_B6_shuffled_frozen": float(v_b6[idx_s]),
                "v_B7_shuffled_recal": float(v_b7[idx_s]),
                "delta_M1_minus_B3": float(diff_vec[idx_s]),
                "v_2slot_OR_adaptive": float(ev["v_2slot_OR_csi"][idx_s]),
                "v_2slot_OR_blind": float(ev["v_2slot_OR_blind"][idx_s]),
                "delta_2slot_OR": float(ev["delta_2slot_OR_csi_minus_blind_vec"][idx_s]),
                "v_2slot_2PC_adaptive": float(ev["v_2slot_2PC_csi"][idx_s]),
                "g_model_jensen": float(ev["g_model_jensen_vec"][idx_s]),
            }
        )

    summary = {
        "n_eval_samples": int(y_eval.shape[0]),
        "n_primary_clusters": len(prim_cids),
        "eval_event_rate": float(np.mean(y_eval)),
        "prop_r_ge_0p65": float(ev["prop_r_ge_0p65"]),
        "policy_means": means,
        "best_blind_1slot_mean": best_blind_val,
        "delta_M1_vs_best_blind": delta_vs_best_blind,
        "delta_M1_vs_B3_blind_lut": delta_vs_b3,
        "delta_M1_vs_B7_shuffled_recal": delta_vs_b7,
        "abs_diff_M1_vs_M2_ceiling": abs(means["M1_adaptive_analytical"] - means["M2_adaptive_full_cal_lut"]),
        "abs_diff_B7_vs_B3": abs(means["B7_shuffled_csi_recalibrated_lut"] - means["B3_calibrated_posterior_lut"]),
        "delta_2slot_OR_csi_vs_blind": delta_2slot_or,
        "model_predicted_jensen_gap": model_jensen_mean,
        "realized_minus_model_calibration_gap": delta_vs_b3 - model_jensen_mean,
        "cluster_bootstrap_2000_M1_minus_B3_ci95": [
            float(np.quantile(boot_vals, 0.025)),
            float(np.quantile(boot_vals, 0.975)),
        ],
        "signflip_primary_cluster_delta_0p005": sf_prim_005,
        "signflip_primary_cluster_delta_0p000": sf_prim_000,
        "signflip_secondary_cluster_delta_0p000": sec_sf_000,
    }
    return summary, csv_rows


def run_analytical_dominance_and_jensen_check() -> dict[str, Any]:
    # 1. Reliability dominance reversal: Channel I (p=0.8, rho=0 => p11=0.64) vs Channel II (p=0.6, rho=1 => p11=0.60)
    ch1 = exact_broadcast_regime_params(Fraction(4, 5), Fraction(0, 1), Fraction(1, 1), Fraction(0, 1), Fraction(4, 1))
    ch2 = exact_broadcast_regime_params(Fraction(3, 5), Fraction(1, 1), Fraction(1, 1), Fraction(0, 1), Fraction(4, 1))
    # 2. Equal-marginal p=0.80 main setup
    rL = exact_broadcast_regime_params(P_MARGINAL_Q, RHO_L_Q, B_GAIN_Q, C_FA_Q, C_MIS_MAIN_Q)
    rH = exact_broadcast_regime_params(P_MARGINAL_Q, RHO_H_Q, B_GAIN_Q, C_FA_Q, C_MIS_MAIN_Q)
    # Exact piecewise analytical integral over r ~ U[0, 1] in Q!
    # 1-slot: V_CSI = 0.5 * A_H * (1 - tau_H)^2 / 2; V_static = 0.5*(A_L+A_H)*(1 - tau_0)^2 / 2
    tau0_1 = (Fraction(1, 2) * rL["A_slope_q"] * rL["tau_1slot_q"] + Fraction(1, 2) * rH["A_slope_q"] * rH["tau_1slot_q"]) / (
        Fraction(1, 2) * (rL["A_slope_q"] + rH["A_slope_q"])
    )
    v_csi_1 = Fraction(1, 4) * rH["A_slope_q"] * (Fraction(1, 1) - rH["tau_1slot_q"]) ** 2
    v_st_1 = Fraction(1, 4) * (rL["A_slope_q"] + rH["A_slope_q"]) * (Fraction(1, 1) - tau0_1) ** 2
    dv_1_q = v_csi_1 - v_st_1

    # 2-slot OR: both tau_or_L and tau_or_H < 1!
    tau0_or = (Fraction(1, 2) * rL["A_or_q"] * rL["tau_or_q"] + Fraction(1, 2) * rH["A_or_q"] * rH["tau_or_q"]) / (
        Fraction(1, 2) * (rL["A_or_q"] + rH["A_or_q"])
    )
    v_csi_or = Fraction(1, 4) * rL["A_or_q"] * (Fraction(1, 1) - rL["tau_or_q"]) ** 2 + Fraction(1, 4) * rH["A_or_q"] * (
        Fraction(1, 1) - rH["tau_or_q"]
    ) ** 2
    v_st_or = Fraction(1, 4) * (rL["A_or_q"] + rH["A_or_q"]) * (Fraction(1, 1) - tau0_or) ** 2
    dv_or_q = v_csi_or - v_st_or

    passed = bool(
        ch1["a_11_q"] > ch2["a_11_q"]
        and ch1["u_1slot_y1_float"] < 0.0 < ch2["u_1slot_y1_float"]
        and rL["tau_1slot_q"] == Fraction(7, 6)
        and rH["tau_1slot_q"] == Fraction(29, 57)
        and tau0_1 == Fraction(17, 21)
        and abs(float(dv_1_q) - 0.04972431077694235) < 1e-12
        and float(dv_or_q) < 0.005
    )
    return {
        "passed": passed,
        "ch1_p0p8_rho0_forced_utility": ch1["u_1slot_y1_float"],
        "ch2_p0p6_rho1_forced_utility": ch2["u_1slot_y1_float"],
        "tau_L_exact_str": f"{rL['tau_1slot_q'].numerator}/{rL['tau_1slot_q'].denominator}",
        "tau_H_exact_str": f"{rH['tau_1slot_q'].numerator}/{rH['tau_1slot_q'].denominator}",
        "tau_mix_exact_str": f"{tau0_1.numerator}/{tau0_1.denominator}",
        "uniform_posterior_1slot_delta_V": float(dv_1_q),
        "uniform_posterior_2slot_OR_delta_V": float(dv_or_q),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Round 11 EXP-R11-02 (dev or locked confirm_holdout)")
    parser.add_argument("--mode", choices=["dev", "confirm_holdout"], required=True)
    parser.add_argument("--expected-git-commit", default=None)
    parser.add_argument("--expected-frozen-sha256", default=None)
    parser.add_argument("--expected-tetouan-holdout-sha256", default=None)
    parser.add_argument("--expected-mhealth-holdout-sha256", default=None)
    args = parser.parse_args()

    t0 = time.time()
    out_dir = REPO_ROOT / "rounds" / "round11" / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    frozen_path = out_dir / "exp_r11_02_frozen_params_dev.json"
    dev_summary_path = out_dir / "exp_r11_02_dev_summary.json"
    sib_summary_path = out_dir / "exp_r11_01_dev_summary.json"
    tet_dev_path = REPO_ROOT / "rounds" / "round11" / "manifests" / "tetouan849_bcast_dev.json"
    mh_dev_path = REPO_ROOT / "rounds" / "round11" / "manifests" / "mhealth319_bcast_dev.json"

    reg_L_main = exact_broadcast_regime_params(P_MARGINAL_Q, RHO_L_Q, B_GAIN_Q, C_FA_Q, C_MIS_MAIN_Q)
    reg_H_main = exact_broadcast_regime_params(P_MARGINAL_Q, RHO_H_Q, B_GAIN_Q, C_FA_Q, C_MIS_MAIN_Q)
    reg_L_int = exact_broadcast_regime_params(P_MARGINAL_Q, RHO_L_Q, B_GAIN_Q, C_FA_Q, C_MIS_INTERIOR_Q)
    reg_H_int = exact_broadcast_regime_params(P_MARGINAL_Q, RHO_H_Q, B_GAIN_Q, C_FA_Q, C_MIS_INTERIOR_Q)

    if args.mode == "dev":
        used_seeds = {
            "tetouan_cal_shuf_dev": 110201,
            "tetouan_eval_shuf_dev": 110202,
            "tetouan_boot_dev": 110203,
            "mhealth_cal_shuf_dev": 110204,
            "mhealth_eval_shuf_dev": 110205,
            "mhealth_boot_dev": 110206,
            "tetouan_cmis15_shuf_dev": 110207,
        }
        verified_seeds = verify_seed_ledger_r11(REGISTERED_SEEDS_DEV, used_seeds)

        tet_dev = json.loads(tet_dev_path.read_text(encoding="utf-8"))
        mh_dev = json.loads(mh_dev_path.read_text(encoding="utf-8"))
        verify_manifest_descriptor_r11(
            tet_dev,
            EXPECTED_TETOUAN_DEV_DESC,
            dataset_label="tetouan849_bcast_dev",
            split_list_count_keys={"fit": "n_fit", "cal": "n_cal", "val": "n_val"},
        )
        verify_manifest_descriptor_r11(
            mh_dev,
            EXPECTED_MHEALTH_DEV_DESC,
            dataset_label="mhealth319_bcast_dev",
            split_list_count_keys={"fit": "n_fit", "cal": "n_cal", "val": "n_val"},
        )

        tet_frozen = fit_dataset_pipeline(
            tet_dev["fit"],
            tet_dev["cal"],
            "z1_curr_kw",
            "z2_curr_kw",
            "z1_next_kw",
            "z2_next_kw",
            reg_L_main,
            reg_H_main,
            cal_shuf_seed=verified_seeds["tetouan_cal_shuf_dev"],
        )
        # Also freeze interior-penalty c_mis = 1.5 policy table on Tetouan `cal`
        s_cal_tet, _, y_cal_tet = _extract_scores_and_labels(
            tet_dev["cal"],
            "z1_curr_kw",
            "z2_curr_kw",
            "z1_next_kw",
            "z2_next_kw",
            tet_frozen["mu1_fit"],
            tet_frozen["std1_fit"],
            tet_frozen["mu2_fit"],
            tet_frozen["std2_fit"],
            tet_frozen["theta_80_next_sum_fit"],
        )
        cal_bins_tet = np.searchsorted(
            np.asarray(tet_frozen["calibrator_10bin"]["edges_float"], dtype=np.float64), s_cal_tet, side="right"
        ).astype(np.int64)
        pol_tet_cmis15 = fit_all_bcast_policies_on_cal(
            cal_bins_tet,
            y_cal_tet,
            tet_frozen["calibrator_10bin"]["cal_bin_posteriors"],
            reg_L_int,
            reg_H_int,
            pi_L_q=PI_L_Q,
            shuffle_seed=verified_seeds["tetouan_cmis15_shuf_dev"],
        )

        mh_frozen = fit_dataset_pipeline(
            mh_dev["fit"],
            mh_dev["cal"],
            "ankle_curr_rms",
            "wrist_curr_rms",
            "ankle_next_rms",
            "wrist_next_rms",
            reg_L_main,
            reg_H_main,
            cal_shuf_seed=verified_seeds["mhealth_cal_shuf_dev"],
        )

        frozen_obj = {
            "experiment_id": EXPERIMENT_ID,
            "tetouan849_bcast": tet_frozen,
            "tetouan849_cmis1p5_policies": pol_tet_cmis15,
            "mhealth319_bcast": mh_frozen,
        }
        validate_frozen_schema_r11(frozen_obj, FROZEN_SCHEMA_R11_02, cross_validator=_cross_validate_frozen_r11_02)
        frozen_path.write_text(json.dumps(frozen_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        frozen_sha = sha256_file(frozen_path)

        ana_check = run_analytical_dominance_and_jensen_check()
        tet_res, tet_rows = evaluate_bcast_dataset(
            dataset_name="tetouan849_bcast",
            eval_records=tet_dev["val"],
            c1_k="z1_curr_kw",
            c2_k="z2_curr_kw",
            n1_k="z1_next_kw",
            n2_k="z2_next_kw",
            id_k="slot_id",
            primary_cluster_k="day_cluster_id",
            secondary_cluster_k="week_cluster_id",
            frozen_ds=tet_frozen,
            policies_override=None,
            reg_L=reg_L_main,
            reg_H=reg_H_main,
            eval_shuf_seed=verified_seeds["tetouan_eval_shuf_dev"],
            boot_seed=verified_seeds["tetouan_boot_dev"],
        )
        # Interior penalty c_mis = 1.5 check on Tetouan `val`
        tet_int_res, _ = evaluate_bcast_dataset(
            dataset_name="tetouan849_bcast_cmis1p5",
            eval_records=tet_dev["val"],
            c1_k="z1_curr_kw",
            c2_k="z2_curr_kw",
            n1_k="z1_next_kw",
            n2_k="z2_next_kw",
            id_k="slot_id",
            primary_cluster_k="day_cluster_id",
            secondary_cluster_k="week_cluster_id",
            frozen_ds=tet_frozen,
            policies_override=pol_tet_cmis15,
            reg_L=reg_L_int,
            reg_H=reg_H_int,
            eval_shuf_seed=verified_seeds["tetouan_cmis15_shuf_dev"],
            boot_seed=verified_seeds["tetouan_boot_dev"],
        )
        mh_res, mh_rows = evaluate_bcast_dataset(
            dataset_name="mhealth319_bcast",
            eval_records=mh_dev["val"],
            c1_k="ankle_curr_rms",
            c2_k="wrist_curr_rms",
            n1_k="ankle_next_rms",
            n2_k="wrist_next_rms",
            id_k="window_id",
            primary_cluster_k="subject_id",
            secondary_cluster_k=None,
            frozen_ds=mh_frozen,
            policies_override=None,
            reg_L=reg_L_main,
            reg_H=reg_H_main,
            eval_shuf_seed=verified_seeds["mhealth_eval_shuf_dev"],
            boot_seed=verified_seeds["mhealth_boot_dev"],
        )

        tet_csv_sha = write_lossless_csv_r11(out_dir / "exp_r11_02_tetouan_dev_per_sample.csv", tet_rows)
        mh_csv_sha = write_lossless_csv_r11(out_dir / "exp_r11_02_mhealth_dev_per_sample.csv", mh_rows)

        primary_p = float(tet_res["signflip_primary_cluster_delta_0p005"]["p_exact_one_sided"])
        week_p = float(tet_res["signflip_secondary_cluster_delta_0p000"]["p_exact_one_sided"])
        mh_p = float(mh_res["signflip_primary_cluster_delta_0p005"]["p_exact_one_sided"])

        g1 = bool(ana_check["passed"])
        g2 = bool(
            float(tet_res["delta_M1_vs_best_blind"]) >= 0.015
            and float(tet_res["abs_diff_M1_vs_M2_ceiling"]) <= 0.010
        )
        g3 = bool(primary_p < 0.025 and week_p < 0.025)
        g4 = bool(
            float(tet_res["abs_diff_B7_vs_B3"]) <= 0.005
            and float(tet_res["delta_M1_vs_B7_shuffled_recal"]) >= 0.015
            and float(tet_res["delta_2slot_OR_csi_vs_blind"]) < 0.005
        )
        g5 = bool(
            float(mh_res["delta_M1_vs_best_blind"]) >= 0.015
            and mh_p < 0.025
            and float(tet_int_res["delta_M1_vs_best_blind"]) > 0.005
        )

        gates = {
            "G1_exact_analytical_dominance_and_jensen_verify": g1,
            "G2_primary_tetouan_gain_over_deadliest_blind_lut": g2,
            "G3_primary_cluster_significance_both_day_and_week": g3,
            "G4_shuffled_recalibrated_null_and_twoslot_collapse": g4,
            "G5_companion_mhealth_and_interior_penalty_survival": g5,
        }
        holdout_eligible = all(gates.values())

        summary_payload = {
            "experiment_id": EXPERIMENT_ID,
            "mode": "dev",
            "elapsed_seconds": round(time.time() - t0, 3),
            "gpu_hours_used": 0.0,
            "holm_primary_p_one_sided": primary_p,
            "holdout_eligible": holdout_eligible,
            "gates": gates,
            "seed_ledger_verified": verified_seeds,
            "provenance": {
                "split_certificate_sha256": sha256_file(REPO_ROOT / CERT_REL_PATH),
                "tetouan849_bcast_dev_sha256": sha256_file(tet_dev_path),
                "mhealth319_bcast_dev_sha256": sha256_file(mh_dev_path),
                "frozen_params_sha256": frozen_sha,
                "tetouan_dev_per_sample_csv_sha256": tet_csv_sha,
                "mhealth_dev_per_sample_csv_sha256": mh_csv_sha,
            },
            "analytical_dominance_and_jensen_check": ana_check,
            "tetouan849_bcast_val": tet_res,
            "tetouan849_bcast_interior_cmis1p5_val": {
                "tau_L_float": float(pol_tet_cmis15["tau_L_float"]),
                "tau_H_float": float(pol_tet_cmis15["tau_H_float"]),
                "tau_mix_float": float(pol_tet_cmis15["tau_mix_float"]),
                "delta_M1_vs_best_blind": tet_int_res["delta_M1_vs_best_blind"],
                "policy_means": tet_int_res["policy_means"],
            },
            "mhealth319_bcast_val": mh_res,
        }
        dev_summary_path.write_text(json.dumps(summary_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"[EXP-R11-02 dev] holdout_eligible={holdout_eligible} gates={gates} p={primary_p:.6g}")

    else:
        used_seeds = {
            "tetouan_eval_shuf_holdout": 110208,
            "tetouan_boot_holdout": 110209,
            "mhealth_eval_shuf_holdout": 110210,
            "mhealth_boot_holdout": 110211,
        }
        verified_seeds = verify_seed_ledger_r11(REGISTERED_SEEDS_HOLDOUT, used_seeds)
        tet_hold_path = REPO_ROOT / "rounds" / "round11" / "manifests" / "tetouan849_bcast_confirm_holdout.json"
        mh_hold_path = REPO_ROOT / "rounds" / "round11" / "manifests" / "mhealth319_bcast_confirm_holdout.json"
        req_gates = [
            "G1_exact_analytical_dominance_and_jensen_verify",
            "G2_primary_tetouan_gain_over_deadliest_blind_lut",
            "G3_primary_cluster_significance_both_day_and_week",
            "G4_shuffled_recalibrated_null_and_twoslot_collapse",
            "G5_companion_mhealth_and_interior_penalty_survival",
        ]
        dev_prov = {
            "tetouan849_bcast_dev_sha256": tet_dev_path,
            "mhealth319_bcast_dev_sha256": mh_dev_path,
            "tetouan_dev_per_sample_csv_sha256": out_dir / "exp_r11_02_tetouan_dev_per_sample.csv",
            "mhealth_dev_per_sample_csv_sha256": out_dir / "exp_r11_02_mhealth_dev_per_sample.csv",
        }
        dev_cert_keys = {
            "tetouan849_bcast_dev_sha256": "tetouan849_bcast_dev",
            "mhealth319_bcast_dev_sha256": "mhealth319_bcast_dev",
        }

        gate_tet = enforce_r11_pre_holdout_gate(
            repo_root=REPO_ROOT,
            split="confirm_holdout",
            experiment_id=EXPERIMENT_ID,
            expected_family_experiment_ids=EXPECTED_HOLM_FAMILY,
            family_dev_summary_paths={"EXP-R11-01": sib_summary_path, "EXP-R11-02": dev_summary_path},
            cert_rel_path=CERT_REL_PATH,
            dev_summary_path=dev_summary_path,
            required_gate_keys=req_gates,
            frozen_params_path=frozen_path,
            frozen_schema=FROZEN_SCHEMA_R11_02,
            frozen_cross_validator=_cross_validate_frozen_r11_02,
            dev_provenance_files=dev_prov,
            dev_manifest_cert_keys=dev_cert_keys,
            consumption_lock_path=out_dir / "exp_r11_02_tetouan_holdout.lock",
            shared_dataset_lock_path=out_dir / "dataset_tetouan849_bcast_holdout.lock",
            holdout_manifest_path=tet_hold_path,
            anchor_key_in_cert="tetouan849_bcast_confirm_holdout",
            watched_rel_paths=WATCHED_REL_PATHS,
            expected_git_commit=args.expected_git_commit,
            expected_frozen_sha256=args.expected_frozen_sha256,
            expected_holdout_manifest_sha256=args.expected_tetouan_holdout_sha256,
            family_p_extractor=lambda s: float(s["holm_primary_p_one_sided"]),
        )
        gate_mh = enforce_r11_pre_holdout_gate(
            repo_root=REPO_ROOT,
            split="confirm_holdout",
            experiment_id=EXPERIMENT_ID,
            expected_family_experiment_ids=EXPECTED_HOLM_FAMILY,
            family_dev_summary_paths={"EXP-R11-01": sib_summary_path, "EXP-R11-02": dev_summary_path},
            cert_rel_path=CERT_REL_PATH,
            dev_summary_path=dev_summary_path,
            required_gate_keys=req_gates,
            frozen_params_path=frozen_path,
            frozen_schema=FROZEN_SCHEMA_R11_02,
            frozen_cross_validator=_cross_validate_frozen_r11_02,
            dev_provenance_files=dev_prov,
            dev_manifest_cert_keys=dev_cert_keys,
            consumption_lock_path=out_dir / "exp_r11_02_mhealth_holdout.lock",
            shared_dataset_lock_path=out_dir / "dataset_mhealth319_bcast_holdout.lock",
            holdout_manifest_path=mh_hold_path,
            anchor_key_in_cert="mhealth319_bcast_confirm_holdout",
            watched_rel_paths=WATCHED_REL_PATHS,
            expected_git_commit=args.expected_git_commit,
            expected_frozen_sha256=args.expected_frozen_sha256,
            expected_holdout_manifest_sha256=args.expected_mhealth_holdout_sha256,
            family_p_extractor=lambda s: float(s["holm_primary_p_one_sided"]),
        )

        frozen_obj = json.loads(frozen_path.read_text(encoding="utf-8"))
        tet_hold = json.loads(tet_hold_path.read_text(encoding="utf-8"))
        mh_hold = json.loads(mh_hold_path.read_text(encoding="utf-8"))
        verify_manifest_descriptor_r11(
            tet_hold,
            EXPECTED_TETOUAN_HOLD_DESC,
            dataset_label="tetouan849_bcast_confirm_holdout",
            split_list_count_keys={"confirm_holdout": "n_confirm_holdout"},
        )
        verify_manifest_descriptor_r11(
            mh_hold,
            EXPECTED_MHEALTH_HOLD_DESC,
            dataset_label="mhealth319_bcast_confirm_holdout",
            split_list_count_keys={"confirm_holdout": "n_confirm_holdout"},
        )

        tet_res, tet_rows = evaluate_bcast_dataset(
            dataset_name="tetouan849_bcast",
            eval_records=tet_hold["confirm_holdout"],
            c1_k="z1_curr_kw",
            c2_k="z2_curr_kw",
            n1_k="z1_next_kw",
            n2_k="z2_next_kw",
            id_k="slot_id",
            primary_cluster_k="day_cluster_id",
            secondary_cluster_k="week_cluster_id",
            frozen_ds=frozen_obj["tetouan849_bcast"],
            policies_override=None,
            reg_L=reg_L_main,
            reg_H=reg_H_main,
            eval_shuf_seed=verified_seeds["tetouan_eval_shuf_holdout"],
            boot_seed=verified_seeds["tetouan_boot_holdout"],
        )
        mh_res, mh_rows = evaluate_bcast_dataset(
            dataset_name="mhealth319_bcast",
            eval_records=mh_hold["confirm_holdout"],
            c1_k="ankle_curr_rms",
            c2_k="wrist_curr_rms",
            n1_k="ankle_next_rms",
            n2_k="wrist_next_rms",
            id_k="window_id",
            primary_cluster_k="subject_id",
            secondary_cluster_k=None,
            frozen_ds=frozen_obj["mhealth319_bcast"],
            policies_override=None,
            reg_L=reg_L_main,
            reg_H=reg_H_main,
            eval_shuf_seed=verified_seeds["mhealth_eval_shuf_holdout"],
            boot_seed=verified_seeds["mhealth_boot_holdout"],
        )
        tet_csv_sha = write_lossless_csv_r11(out_dir / "exp_r11_02_tetouan_holdout_per_sample.csv", tet_rows)
        mh_csv_sha = write_lossless_csv_r11(out_dir / "exp_r11_02_mhealth_holdout_per_sample.csv", mh_rows)

        hold_summary = {
            "experiment_id": EXPERIMENT_ID,
            "mode": "confirm_holdout",
            "elapsed_seconds": round(time.time() - t0, 3),
            "gate_receipts": {"tetouan": gate_tet, "mhealth": gate_mh},
            "seed_ledger_verified": verified_seeds,
            "provenance": {
                "tetouan_holdout_per_sample_csv_sha256": tet_csv_sha,
                "mhealth_holdout_per_sample_csv_sha256": mh_csv_sha,
            },
            "tetouan849_bcast_confirm_holdout": tet_res,
            "mhealth319_bcast_confirm_holdout": mh_res,
        }
        (out_dir / "exp_r11_02_confirm_holdout_summary.json").write_text(
            json.dumps(hold_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print("[EXP-R11-02 confirm_holdout] completed one-shot evaluation.")


if __name__ == "__main__":
    main()
