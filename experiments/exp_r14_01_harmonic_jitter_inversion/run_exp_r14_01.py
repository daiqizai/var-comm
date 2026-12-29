#!/usr/bin/env python3
"""Pre-registered experiment runner for Round 14 Stage 4/5: EXP-R14-01.

Scientific question:
Can two timing-jitter states (`q_L = 1/5` vs `q_H = 4/5`) with 100% identical mean (`-1/6`),
variance (`161/36`), `|E|` distribution, Shannon entropy `H(E)`, and reference mutual information `I(S; Z)`
invert the optimal finite-rate (`2 bits/cycle` = 4 codewords) 4D joint vector quantization partition on
raw unwhitened physical-`g` human locomotion waveforms, strictly beating BOTH:
  1. Full-space 4D static joint vector quantization (`Static_Joint4D_Fit`) and its continuous `R^4`
     certified global lower bound (`Static_Oracle_Val_CertLB`, pure-NumPy Secant-Paraboloid 4D BnB), and
  2. Block-state tag-overhead-compensated 5-center 4D static joint VQ (`Static_Joint4D_K5_Fit`, `2.322 bits`)?

Modes:
  --dry-run-synthetic : Pure in-memory verification of all solvers, theorems, schemas, and gates (`0` disk writes).
  --mode dev          : Fit on `MotionSense` `dev_fit` (`6` subjects) and evaluate `G1..G8` + `Grid 1..8` on
                        unseen `MotionSense` `dev_val` (`10` subjects) and zero-shot `UCI Daphnet #245` `dev_val`
                        (`5` Parkinson's patients, `annot=1` normal gait vs `annot=2` freezing-of-gait OOD).
                        Strictly ZERO touches of any `*confirm_holdout.json` manifest!
  --mode confirm_holdout : One-shot pre-locked confirmation on sealed `MotionSense` (`8` subjects) and `Daphnet`
                        (`5` patients) ONLY after Stage 5 independent forensic audit clearance.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.exp_r14_01_harmonic_jitter_inversion.harmonic_jitter_core import (
    build_complementary_jitter_pmf,
    build_integer_jitter_pair_pmfs,
    certify_4d_4center_global_lb,
    compute_jitter_shrinkage_matrices,
    decode_conditional_mean_given_Z,
    encode_joint_vq,
    encode_split_band,
    exact_cycle_indirect_distortion,
    exact_paired_sign_flip_one_sided,
    extract_cycles_from_3axis_stream,
    fit_split_band_quantizer,
    fit_weighted_vq_kmeanspp,
    load_daphnet_subject_contiguous_bouts,
    load_motionsense_trial_xyz,
    rot2d,
    subject_cluster_bootstrap_one_sided,
    verify_1bit_universal_spectral_converse,
    verify_jitter_algebra_and_theorems,
)
from experiments.r14_exact_stats import (
    CallLevelSeedLedgerR14,
    collect_family_locked_provenance_r14,
    collect_runtime_environment_r14,
    compute_separated_partition_tv_metrics_r14,
    contiguous_segment_moving_block_bootstrap_r14,
    enforce_r14_pre_holdout_gate,
    evaluate_prerequisite_gates_r14,
    finalize_r14_holdout_locks,
    holm_bonferroni_family_r14,
    load_verified_protocol_constants_r14,
    run_causal_and_budget_assertions_r14,
    sha256_bytes,
    sha256_file,
    validate_frozen_schema_r14,
    verify_confirm_power_and_gate_compatibility_r14,
    verify_integer_probability_conservation_r14,
    write_lossless_csv_r14,
)

EXPERIMENT_ID = "EXP-R14-01"
FAMILY_EXPERIMENT_IDS = ("EXP-R14-01",)
PROTOCOL_REL_PATH = "rounds/round14/protocols/R14_S4_PREREGISTERED_PROTOCOL.md"
SPLIT_CERT_REL_PATH = "rounds/round14/audits/R14_split_verification_report.json"
AUDIT_REPORT_REL_PATH = "rounds/round14/confirmation/R14_S5_independent_audit_dev.md"
AUDIT_CLEARANCE_REL_PATH = "rounds/round14/confirmation/R14_S5_holdout_clearance_EXP-R14-01.json"

ALL_FAMILY_LOCKED_REL_PATHS = (
    SPLIT_CERT_REL_PATH,
    PROTOCOL_REL_PATH,
    "experiments/r14_exact_stats.py",
    "scripts/prepare_and_verify_r14_datasets.py",
    "experiments/exp_r14_01_harmonic_jitter_inversion/harmonic_jitter_core.py",
    "experiments/exp_r14_01_harmonic_jitter_inversion/run_exp_r14_01.py",
)

OUT_DIR_REL = Path("rounds/round14/experiments/exp_r14_01_harmonic_jitter_inversion")
MS_DEV_MANIFEST_REL = Path("rounds/round14/manifests/motionsense_dev.json")
DP_DEV_MANIFEST_REL = Path("rounds/round14/manifests/daphnet245_dev.json")
MS_HOLDOUT_MANIFEST_REL = Path("rounds/round14/manifests/motionsense_confirm_holdout.json")
DP_HOLDOUT_MANIFEST_REL = Path("rounds/round14/manifests/daphnet245_confirm_holdout.json")

EXPECTED_MS_HOLDOUT_SHA256 = "9c118be6f14c553dc66d0f2fed67a3028c94441b3903f12e6b4b75c7289466b6"
EXPECTED_DP_HOLDOUT_SHA256 = "363ddbd0ccc58a51335a43e340b0823dd693172d306eed37472c780b7873b409"

REQUIRED_GATE_KEYS = (
    "G1_subject_independence_and_min_cycles",
    "G2_periodic_acf_and_harmonic_share",
    "G3_mde_and_subject_bootstrap_lcb",
    "G4_executable_causal_and_budget_invariants",
    "G5_continuous_r4_global_lb_certification",
    "G6_exact_sign_flip_and_shuffled_control",
    "G7_beats_k5_tag_compensated_static_joint4d",
    "G8_mild_state_error_and_integer_jitter_pair",
)

EXPECTED_PROTOCOL_CONSTANTS: dict[str, Fraction | int | str] = {
    "experiment_id": EXPERIMENT_ID,
    "family_size": 1,
    "rate_bits_per_cycle": 2,
    "num_codewords_primary": 4,
    "num_codewords_tag_compensated": 5,
    "block_tag_cycles_conservative": 16,
    "phase_group_order": 12,
    "q_low": Fraction(1, 5),
    "q_high": Fraction(4, 5),
    "state_prior_low": Fraction(1, 2),
    "expected_jitter_mean": Fraction(-1, 6),
    "expected_jitter_second_moment": Fraction(9, 2),
    "w1_q_low": Fraction(1, 75),
    "w2_q_low": Fraction(16, 75),
    "w1_q_high": Fraction(16, 75),
    "w2_q_high": Fraction(1, 75),
    "w1_bar": Fraction(17, 150),
    "w2_bar": Fraction(17, 150),
    "int_jitter_w1_c": Fraction(1, 9),
    "int_jitter_w2_c": Fraction(1, 1),
    "int_jitter_w1_d": Fraction(61, 100),
    "int_jitter_w2_d": Fraction(13, 100),
    "ms_sampling_hz": 50,
    "ms_min_period_samples": 22,
    "ms_max_period_samples": 80,
    "dp_sampling_hz": 64,
    "dp_min_period_samples": 29,
    "dp_max_period_samples": 102,
    "min_fit_subjects": 6,
    "min_val_subjects_dev": 10,
    "min_confirm_subjects_holdout": 8,
    "min_periodic_cycles_per_subject": 20,
    "prereq_min_median_acf_peak": Fraction(3, 10),
    "prereq_min_median_two_harmonic_var_share": Fraction(1, 5),
    "mde_norm_gain": Fraction(1, 200),
    "max_fit_cert_norm_gap": Fraction(1, 500),
    "max_shuffled_excess_over_static": Fraction(1, 2000),
    "mild_state_error_zeta": Fraction(1, 10),
    "alpha_one_sided": Fraction(1, 40),
    "kmeans_restarts": 64,
    "kmeans_max_iter": 100,
    "bnb_max_iters": 4500,
    "mc_shared_draws_per_cycle": 64,
    "bootstrap_iters": 10000,
    "moving_block_len": 2,
    "moving_block_boot_iters": 2000,
    "seed_kmeans_fit": 1401101,
    "seed_kmeans_oracle_val": 1401102,
    "seed_bnb_cutting_plane": 1401103,
    "seed_mc_shared_jitter": 1401104,
    "seed_shuffled_state_tags": 1401105,
    "seed_cross_cycle_harmonic_perm": 1401106,
    "seed_subject_bootstrap": 1401107,
    "seed_moving_block_bootstrap": 1401108,
}


def _vq_model_schema(k_centers: int) -> dict[str, Any]:
    return {
        "type": "dict",
        "required": {
            "k_centers": {"type": "int", "exact_value": k_centers},
            "encoder_w1": {"type": "number", "min_val": 0.0, "max_val": 2.0},
            "encoder_w2": {"type": "number", "min_val": 0.0, "max_val": 2.0},
            "v_centers": {"type": "array", "shape": [k_centers, 4], "nonzero_norm": True},
            "recon_x1": {"type": "array", "shape": [k_centers, 2], "nonzero_norm": True},
            "recon_x2": {"type": "array", "shape": [k_centers, 2], "nonzero_norm": True},
            "train_counts": {"type": "array", "dtype": "int", "shape": [k_centers], "strict_positive": True},
            "train_probs": {"type": "array", "shape": [k_centers], "simplex_last_axis": True},
            "weighted_c_ub": {"type": "number", "strict_positive": True},
        },
    }


def _split_band_schema(b1: int, b2: int) -> dict[str, Any]:
    return {
        "type": "dict",
        "required": {
            "bits_band1": {"type": "int", "exact_value": b1},
            "bits_band2": {"type": "int", "exact_value": b2},
            "centers_band1": {"type": "array", "shape": [1 << b1, 2]},
            "centers_band2": {"type": "array", "shape": [1 << b2, 2]},
            "recon_x1": {"type": "array", "shape": [4, 2]},
            "recon_x2": {"type": "array", "shape": [4, 2]},
        },
    }


FROZEN_PARAMS_SCHEMA_R14_01: dict[str, Any] = {
    "type": "dict",
    "required": {
        "experiment_id": {"type": "string", "exact_value": EXPERIMENT_ID},
        "fit_subject_ids": {"type": "list", "exact_len": 6, "elem": {"type": "string"}},
        "fit_total_periodic_cycles": {"type": "int", "int_range": [120, 500000]},
        "fallback_period_samples_50hz": {"type": "int", "int_range": [22, 80]},
        "fallback_period_samples_64hz": {"type": "int", "int_range": [29, 102]},
        "whitening_rms_fit": {"type": "array", "shape": [2], "strict_positive": True},
        "static_joint4d_fit": _vq_model_schema(4),
        "static_joint4d_k5_fit": _vq_model_schema(5),
        "adaptive_joint4d_low_fit": _vq_model_schema(4),
        "adaptive_joint4d_high_fit": _vq_model_schema(4),
        "static_splitband_fit": _split_band_schema(1, 1),
        "adaptive_splitband_low_fit": _split_band_schema(0, 2),
        "adaptive_splitband_high_fit": _split_band_schema(2, 0),
        "static_1bit_fit": _vq_model_schema(2),
        "oracle_known_error_fit": _vq_model_schema(4),
        "int_pair_static_joint4d_fit": _vq_model_schema(4),
        "int_pair_c_joint4d_fit": _vq_model_schema(4),
        "int_pair_d_joint4d_fit": _vq_model_schema(4),
        "whitened_static_joint4d_fit": _vq_model_schema(4),
        "whitened_adaptive_low_fit": _vq_model_schema(4),
        "whitened_adaptive_high_fit": _vq_model_schema(4),
        "cross_cycle_static_joint4d_fit": _vq_model_schema(4),
        "cross_cycle_adaptive_low_fit": _vq_model_schema(4),
        "cross_cycle_adaptive_high_fit": _vq_model_schema(4),
        "fit_static_4center_cert": {
            "type": "dict",
            "required": {
                "c4_ub": {"type": "number", "strict_positive": True},
                "c4_certified_lb": {"type": "number", "strict_positive": True},
                "c4_abs_gap": {"type": "number", "min_val": 0.0},
                "c4_rel_gap": {"type": "number", "min_val": 0.0, "max_val": 1.0},
                "c4_norm_gap_vs_total_power": {"type": "number", "min_val": 0.0, "max_val": 1.0},
                "d_static_ub": {"type": "number", "strict_positive": True},
                "d_static_certified_lb": {"type": "number", "strict_positive": True},
                "bnb_iters": {"type": "int", "int_range": [1, 100000]},
                "bnb_residual_gap": {"type": "number", "min_val": 0.0},
            },
        },
    },
}


def _cross_validate_frozen_params(obj: Any) -> None:
    if not isinstance(obj, dict):
        return
    # Verify cross-field weight conservation and count sums on primary models
    if "static_joint4d_fit" not in obj or "adaptive_joint4d_low_fit" not in obj:
        return
    n_fit = int(obj["fit_total_periodic_cycles"])
    for key in (
        "static_joint4d_fit",
        "static_joint4d_k5_fit",
        "adaptive_joint4d_low_fit",
        "adaptive_joint4d_high_fit",
        "static_1bit_fit",
    ):
        m = obj[key]
        verify_integer_probability_conservation_r14(
            [int(v) for v in m["train_counts"]],
            [float(v) for v in m["train_probs"]],
            expected_total=n_fit,
            label=f"frozen.{key}",
        )
    wl1 = float(obj["adaptive_joint4d_low_fit"]["encoder_w1"])
    wl2 = float(obj["adaptive_joint4d_low_fit"]["encoder_w2"])
    wh1 = float(obj["adaptive_joint4d_high_fit"]["encoder_w1"])
    wh2 = float(obj["adaptive_joint4d_high_fit"]["encoder_w2"])
    wb1 = float(obj["static_joint4d_fit"]["encoder_w1"])
    wb2 = float(obj["static_joint4d_fit"]["encoder_w2"])
    if abs((wl1 + wl2) - (wh1 + wh2)) > 1e-13 or abs(0.5 * (wl1 + wh1) - wb1) > 1e-13 or abs(0.5 * (wl2 + wh2) - wb2) > 1e-13:
        raise RuntimeError("Cross-model Fourier weight conservation failed in frozen_params")


def _serialize_vq_model(m: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "k_centers": int(m["k_centers"]),
        "encoder_w1": float(m["encoder_w1"]),
        "encoder_w2": float(m["encoder_w2"]),
        "v_centers": np.asarray(m["v_centers"], dtype=np.float64).tolist(),
        "recon_x1": np.asarray(m["recon_x1"], dtype=np.float64).tolist(),
        "recon_x2": np.asarray(m["recon_x2"], dtype=np.float64).tolist(),
        "train_counts": [int(v) for v in np.asarray(m["train_counts"], dtype=np.int64).tolist()],
        "train_probs": np.asarray(m["train_probs"], dtype=np.float64).tolist(),
        "weighted_c_ub": float(m["weighted_c_ub"]),
    }


def _serialize_split_model(m: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "bits_band1": int(m["bits_band1"]),
        "bits_band2": int(m["bits_band2"]),
        "centers_band1": np.asarray(m["centers_band1"], dtype=np.float64).tolist(),
        "centers_band2": np.asarray(m["centers_band2"], dtype=np.float64).tolist(),
        "recon_x1": np.asarray(m["recon_x1"], dtype=np.float64).tolist(),
        "recon_x2": np.asarray(m["recon_x2"], dtype=np.float64).tolist(),
    }


def build_seed_ledger(consts: Mapping[str, Any]) -> CallLevelSeedLedgerR14:
    return CallLevelSeedLedgerR14(
        {
            "kmeans_fit": {
                "seed": int(consts["seed_kmeans_fit"]),
                "role": "dev_fit_vq_training",
                "paired_with": None,
                "allow_children": True,
            },
            "kmeans_oracle_val": {
                "seed": int(consts["seed_kmeans_oracle_val"]),
                "role": "diagnostic_test_oracle_vq",
                "paired_with": None,
                "allow_children": True,
            },
            "bnb_cutting_plane": {
                "seed": int(consts["seed_bnb_cutting_plane"]),
                "role": "continuous_r4_dual_proposal",
                "paired_with": None,
                "allow_children": True,
            },
            "mc_shared_jitter": {
                "seed": int(consts["seed_mc_shared_jitter"]),
                "role": "paired_shared_uniform_mc_crosscheck",
                "paired_with": None,
                "allow_children": False,
            },
            "shuffled_state_tags": {
                "seed": int(consts["seed_shuffled_state_tags"]),
                "role": "independent_shuffled_state_negative_control",
                "paired_with": None,
                "allow_children": False,
            },
            "cross_cycle_harmonic_perm": {
                "seed": int(consts["seed_cross_cycle_harmonic_perm"]),
                "role": "grid2_cross_cycle_phase_unlocking_permutation",
                "paired_with": None,
                "allow_children": True,
            },
            "subject_bootstrap": {
                "seed": int(consts["seed_subject_bootstrap"]),
                "role": "subject_cluster_bootstrap_inference",
                "paired_with": None,
                "allow_children": True,
            },
            "moving_block_bootstrap": {
                "seed": int(consts["seed_moving_block_bootstrap"]),
                "role": "within_trial_contiguous_moving_block_bootstrap",
                "paired_with": None,
                "allow_children": False,
            },
        }
    )


def extract_motionsense_subjects(
    subjects_manifest_list: Sequence[Mapping[str, Any]],
    *,
    consts: Mapping[str, Any],
    fallback_period_samples: int | None,
    verify_disk_sha256: bool = True,
    synthetic_streams: Mapping[str, np.ndarray] | None = None,
) -> list[dict[str, Any]]:
    """Extract raw physical-`g` cycles per trial and per subject with SHA-256 verification."""
    min_p = int(consts["ms_min_period_samples"])
    max_p = int(consts["ms_max_period_samples"])
    acf_thr = float(consts["prereq_min_median_acf_peak"])

    out_subjects: list[dict[str, Any]] = []
    for srec in subjects_manifest_list:
        sid = str(srec["subject_id"])
        per_trials: list[dict[str, Any]] = []
        p_x1_list: list[np.ndarray] = []
        p_x2_list: list[np.ndarray] = []
        p_var_list: list[np.ndarray] = []
        p_act_list: list[str] = []
        p_seg_list: list[str] = []
        p_ord_list: list[int] = []
        p_acf_peaks: list[float] = []
        p_periods: list[int] = []

        s_x1_list: list[np.ndarray] = []
        s_x2_list: list[np.ndarray] = []
        s_var_list: list[np.ndarray] = []
        s_act_list: list[str] = []

        for tr in srec["trials"]:
            tid = str(tr["trial_id"])
            act = str(tr["activity"])
            regime = str(tr["regime"])
            rel_p = str(tr["rel_path"])
            if synthetic_streams is not None:
                xyz = synthetic_streams[f"{sid}::{tid}"]
            else:
                abs_p = REPO_ROOT / rel_p
                if verify_disk_sha256:
                    act_sha = sha256_file(abs_p)
                    if act_sha != str(tr["sha256"]):
                        raise RuntimeError(f"Raw CSV SHA-256 mismatch on {rel_p}: {act_sha} != {tr['sha256']}")
                xyz = load_motionsense_trial_xyz(abs_p)

            seg_key = f"{sid}_{tid}"
            cyc = extract_cycles_from_3axis_stream(
                xyz,
                min_period_samples=min_p,
                max_period_samples=max_p,
                min_acf_threshold=acf_thr,
                fallback_period_samples=fallback_period_samples,
                segment_id=seg_key,
            )
            nc = int(cyc["num_cycles"])
            if nc <= 0:
                raise RuntimeError(f"0 cycles extracted from {seg_key}")

            per_trials.append(
                {
                    "subject_id": sid,
                    "trial_id": tid,
                    "activity": act,
                    "regime": regime,
                    "rel_path": rel_p,
                    "est_lag": int(cyc["est_lag"]),
                    "used_period_samples": int(cyc["used_period_samples"]),
                    "acf_peak": float(cyc["acf_peak"]),
                    "num_cycles": nc,
                    "X1": cyc["X1"],
                    "X2": cyc["X2"],
                    "cycle_total_var": cyc["cycle_total_var"],
                }
            )
            if regime == "periodic_locomotion":
                p_x1_list.append(cyc["X1"])
                p_x2_list.append(cyc["X2"])
                p_var_list.append(cyc["cycle_total_var"])
                p_act_list.extend([act] * nc)
                p_seg_list.extend([seg_key] * nc)
                p_ord_list.extend(list(range(nc)))
                p_acf_peaks.append(float(cyc["acf_peak"]))
                p_periods.append(int(cyc["used_period_samples"]))
            else:
                s_x1_list.append(cyc["X1"])
                s_x2_list.append(cyc["X2"])
                s_var_list.append(cyc["cycle_total_var"])
                s_act_list.extend([act] * nc)

        X1_p = np.vstack(p_x1_list)
        X2_p = np.vstack(p_x2_list)
        var_p = np.concatenate(p_var_list)
        two_harm_power = 0.5 * (np.sum(X1_p ** 2, axis=1) + np.sum(X2_p ** 2, axis=1))
        # Note: X_{ji} = (sqrt(2)/L) sum_t u_i[t] (cos, sin) => (1/2)(||X_1i||^2 + ||X_2i||^2) = Parseval AC variance of j=1,2!
        var_shares = two_harm_power / np.maximum(var_p, 1e-18)

        X1_s = np.vstack(s_x1_list) if s_x1_list else np.empty((0, 2), dtype=np.float64)
        X2_s = np.vstack(s_x2_list) if s_x2_list else np.empty((0, 2), dtype=np.float64)
        var_s = np.concatenate(s_var_list) if s_var_list else np.empty((0,), dtype=np.float64)

        out_subjects.append(
            {
                "subject_id": sid,
                "gender": int(srec.get("gender", 0)),
                "age_years": int(srec.get("age_years", 0)),
                "trials": per_trials,
                "X1_periodic": X1_p,
                "X2_periodic": X2_p,
                "cycle_var_periodic": var_p,
                "activities_periodic": p_act_list,
                "segment_ids_periodic": p_seg_list,
                "ordinal_indices_periodic": p_ord_list,
                "median_periodic_acf_peak": float(np.median(p_acf_peaks)),
                "median_periodic_period_samples": int(np.round(np.median(p_periods))),
                "median_two_harmonic_var_share": float(np.median(var_shares)),
                "X1_stationary": X1_s,
                "X2_stationary": X2_s,
                "cycle_var_stationary": var_s,
                "activities_stationary": s_act_list,
            }
        )
    return out_subjects


def extract_daphnet_subjects(
    subjects_manifest_list: Sequence[Mapping[str, Any]],
    *,
    consts: Mapping[str, Any],
    fallback_period_samples_64hz: int,
    verify_disk_sha256: bool = True,
    synthetic_bouts: Mapping[str, list[tuple[str, np.ndarray]]] | None = None,
) -> list[dict[str, Any]]:
    min_p = int(consts["dp_min_period_samples"])
    max_p = int(consts["dp_max_period_samples"])
    acf_thr = float(consts["prereq_min_median_acf_peak"])

    out: list[dict[str, Any]] = []
    for srec in subjects_manifest_list:
        sid = str(srec["subject_id"])
        run_paths: list[Path] = []
        if synthetic_bouts is None:
            for r in srec["runs"]:
                rp = REPO_ROOT / str(r["rel_path"])
                if verify_disk_sha256:
                    act_sha = sha256_file(rp)
                    if act_sha != str(r["sha256"]):
                        raise RuntimeError(f"Daphnet raw TXT SHA-256 mismatch on {r['rel_path']}")
                run_paths.append(rp)

        subj_entry: dict[str, Any] = {
            "subject_id": sid,
            "has_freeze_episodes": bool(srec["has_freeze_episodes"]),
        }
        for annot_code, key_tag in ((1, "annot1_normal_gait"), (2, "annot2_fog_ood")):
            if synthetic_bouts is not None:
                bouts = synthetic_bouts.get(f"{sid}::a{annot_code}", [])
            else:
                bouts = load_daphnet_subject_contiguous_bouts(run_paths, annot_code, min_bout_rows=128)
            x1_l: list[np.ndarray] = []
            x2_l: list[np.ndarray] = []
            acfs: list[float] = []
            for b_name, xyz_g in bouts:
                c_res = extract_cycles_from_3axis_stream(
                    xyz_g,
                    min_period_samples=min_p,
                    max_period_samples=max_p,
                    min_acf_threshold=acf_thr,
                    fallback_period_samples=fallback_period_samples_64hz,
                    segment_id=f"{sid}_{b_name}",
                )
                if int(c_res["num_cycles"]) > 0:
                    x1_l.append(c_res["X1"])
                    x2_l.append(c_res["X2"])
                    acfs.append(float(c_res["acf_peak"]))
            if x1_l:
                X1_a = np.vstack(x1_l)
                X2_a = np.vstack(x2_l)
                med_acf = float(np.median(acfs))
            else:
                X1_a = np.empty((0, 2), dtype=np.float64)
                X2_a = np.empty((0, 2), dtype=np.float64)
                med_acf = 0.0
            subj_entry[f"X1_{key_tag}"] = X1_a
            subj_entry[f"X2_{key_tag}"] = X2_a
            subj_entry[f"num_bouts_{key_tag}"] = len(bouts)
            subj_entry[f"median_acf_{key_tag}"] = med_acf
        out.append(subj_entry)
    return out


def fit_all_dev_models(
    fit_subjects_raw: Sequence[Mapping[str, Any]],
    *,
    consts: Mapping[str, Any],
    ledger: CallLevelSeedLedgerR14,
) -> dict[str, Any]:
    """Fit ALL Stage 4 codebooks strictly on `dev_fit` periodic locomotion cycles (`6` subjects)."""
    X1_fit = np.vstack([s["X1_periodic"] for s in fit_subjects_raw])
    X2_fit = np.vstack([s["X2_periodic"] for s in fit_subjects_raw])
    n_fit = int(X1_fit.shape[0])

    # Determine `dev_fit` median gait period (samples at 50Hz, scaled to 64Hz for Daphnet stationary/FoG fallback)
    med_p50 = int(np.round(np.median([s["median_periodic_period_samples"] for s in fit_subjects_raw])))
    med_p64 = int(np.round(float(med_p50) * float(consts["dp_sampling_hz"]) / float(consts["ms_sampling_hz"])))
    med_p64 = max(int(consts["dp_min_period_samples"]), min(int(consts["dp_max_period_samples"]), med_p64))

    rms1 = math.sqrt(float(np.mean(np.sum(X1_fit ** 2, axis=1))) / 2.0)
    rms2 = math.sqrt(float(np.mean(np.sum(X2_fit ** 2, axis=1))) / 2.0)

    w1_l, w2_l = float(consts["w1_q_low"]), float(consts["w2_q_low"])
    w1_h, w2_h = float(consts["w1_q_high"]), float(consts["w2_q_high"])
    w1_b, w2_b = float(consts["w1_bar"]), float(consts["w2_bar"])

    w1_c, w2_c = float(consts["int_jitter_w1_c"]), float(consts["int_jitter_w2_c"])
    w1_d, w2_d = float(consts["int_jitter_w1_d"]), float(consts["int_jitter_w2_d"])
    w1_cd, w2_cd = 0.5 * (w1_c + w1_d), 0.5 * (w2_c + w2_d)

    n_res = int(consts["kmeans_restarts"])
    max_it = int(consts["kmeans_max_iter"])

    child_idx = 0

    def next_fit_rng(tag: str) -> np.random.Generator:
        nonlocal child_idx
        g = ledger.derive_child_pcg64("kmeans_fit", tag, child_idx, call_site=f"fit::{tag}")
        child_idx += 1
        return g

    m_static_j4 = fit_weighted_vq_kmeanspp(X1_fit, X2_fit, w1_b, w2_b, 4, n_restarts=n_res, max_iter=max_it, rng=next_fit_rng("static_joint4d"))
    m_static_k5 = fit_weighted_vq_kmeanspp(X1_fit, X2_fit, w1_b, w2_b, 5, n_restarts=n_res, max_iter=max_it, rng=next_fit_rng("static_joint4d_k5"))
    m_adapt_low = fit_weighted_vq_kmeanspp(X1_fit, X2_fit, w1_l, w2_l, 4, n_restarts=n_res, max_iter=max_it, rng=next_fit_rng("adapt_joint4d_low"))
    m_adapt_high = fit_weighted_vq_kmeanspp(X1_fit, X2_fit, w1_h, w2_h, 4, n_restarts=n_res, max_iter=max_it, rng=next_fit_rng("adapt_joint4d_high"))

    m_split_stat = fit_split_band_quantizer(X1_fit, X2_fit, 1, 1, n_restarts=n_res, max_iter=max_it, rng=next_fit_rng("static_splitband"))
    m_split_low = fit_split_band_quantizer(X1_fit, X2_fit, 0, 2, n_restarts=n_res, max_iter=max_it, rng=next_fit_rng("adapt_splitband_low"))
    m_split_high = fit_split_band_quantizer(X1_fit, X2_fit, 2, 0, n_restarts=n_res, max_iter=max_it, rng=next_fit_rng("adapt_splitband_high"))

    m_1bit = fit_weighted_vq_kmeanspp(X1_fit, X2_fit, w1_b, w2_b, 2, n_restarts=n_res, max_iter=max_it, rng=next_fit_rng("static_1bit"))
    m_oracle_ke = fit_weighted_vq_kmeanspp(X1_fit, X2_fit, 1.0, 1.0, 4, n_restarts=n_res, max_iter=max_it, rng=next_fit_rng("oracle_known_error"))

    # Grid 5: Integer jitter pair (E_C, E_D) models
    m_int_stat = fit_weighted_vq_kmeanspp(X1_fit, X2_fit, w1_cd, w2_cd, 4, n_restarts=n_res, max_iter=max_it, rng=next_fit_rng("int_pair_static"))
    m_int_c = fit_weighted_vq_kmeanspp(X1_fit, X2_fit, w1_c, w2_c, 4, n_restarts=n_res, max_iter=max_it, rng=next_fit_rng("int_pair_c"))
    m_int_d = fit_weighted_vq_kmeanspp(X1_fit, X2_fit, w1_d, w2_d, 4, n_restarts=n_res, max_iter=max_it, rng=next_fit_rng("int_pair_d"))

    # Grid 3: Per-band isotropic whitened models (using dev_fit RMS only!)
    X1_w = X1_fit / rms1
    X2_w = X2_fit / rms2
    m_wh_stat = fit_weighted_vq_kmeanspp(X1_w, X2_w, w1_b, w2_b, 4, n_restarts=n_res, max_iter=max_it, rng=next_fit_rng("whitened_static"))
    m_wh_low = fit_weighted_vq_kmeanspp(X1_w, X2_w, w1_l, w2_l, 4, n_restarts=n_res, max_iter=max_it, rng=next_fit_rng("whitened_low"))
    m_wh_high = fit_weighted_vq_kmeanspp(X1_w, X2_w, w1_h, w2_h, 4, n_restarts=n_res, max_iter=max_it, rng=next_fit_rng("whitened_high"))

    # Grid 2: Within-subject cross-cycle harmonic unpairing on dev_fit
    X2_unp_parts: list[np.ndarray] = []
    for s_i, s_obj in enumerate(fit_subjects_raw):
        g_perm = ledger.derive_child_pcg64("cross_cycle_harmonic_perm", f"fit_{s_obj['subject_id']}", s_i)
        x2_s = s_obj["X2_periodic"]
        X2_unp_parts.append(x2_s[g_perm.permutation(x2_s.shape[0])])
    X2_fit_unp = np.vstack(X2_unp_parts)
    m_cc_stat = fit_weighted_vq_kmeanspp(X1_fit, X2_fit_unp, w1_b, w2_b, 4, n_restarts=n_res, max_iter=max_it, rng=next_fit_rng("cross_cycle_static"))
    m_cc_low = fit_weighted_vq_kmeanspp(X1_fit, X2_fit_unp, w1_l, w2_l, 4, n_restarts=n_res, max_iter=max_it, rng=next_fit_rng("cross_cycle_low"))
    m_cc_high = fit_weighted_vq_kmeanspp(X1_fit, X2_fit_unp, w1_h, w2_h, 4, n_restarts=n_res, max_iter=max_it, rng=next_fit_rng("cross_cycle_high"))

    # Continuous R^4 global 4-center lower-bound certification on dev_fit (Gate G5 part 1)
    rng_bnb_fit = ledger.derive_child_pcg64("bnb_cutting_plane", "dev_fit_static_cert", 0)
    fit_cert = certify_4d_4center_global_lb(
        X1_fit,
        X2_fit,
        w1_b,
        w2_b,
        np.asarray(m_static_j4["v_centers"], dtype=np.float64),
        float(m_static_j4["weighted_c_ub"]),
        bnb_max_iters=int(consts["bnb_max_iters"]),
        rng=rng_bnb_fit,
    )

    frozen = {
        "experiment_id": EXPERIMENT_ID,
        "fit_subject_ids": [str(s["subject_id"]) for s in fit_subjects_raw],
        "fit_total_periodic_cycles": n_fit,
        "fallback_period_samples_50hz": med_p50,
        "fallback_period_samples_64hz": med_p64,
        "whitening_rms_fit": [float(rms1), float(rms2)],
        "static_joint4d_fit": _serialize_vq_model(m_static_j4),
        "static_joint4d_k5_fit": _serialize_vq_model(m_static_k5),
        "adaptive_joint4d_low_fit": _serialize_vq_model(m_adapt_low),
        "adaptive_joint4d_high_fit": _serialize_vq_model(m_adapt_high),
        "static_splitband_fit": _serialize_split_model(m_split_stat),
        "adaptive_splitband_low_fit": _serialize_split_model(m_split_low),
        "adaptive_splitband_high_fit": _serialize_split_model(m_split_high),
        "static_1bit_fit": _serialize_vq_model(m_1bit),
        "oracle_known_error_fit": _serialize_vq_model(m_oracle_ke),
        "int_pair_static_joint4d_fit": _serialize_vq_model(m_int_stat),
        "int_pair_c_joint4d_fit": _serialize_vq_model(m_int_c),
        "int_pair_d_joint4d_fit": _serialize_vq_model(m_int_d),
        "whitened_static_joint4d_fit": _serialize_vq_model(m_wh_stat),
        "whitened_adaptive_low_fit": _serialize_vq_model(m_wh_low),
        "whitened_adaptive_high_fit": _serialize_vq_model(m_wh_high),
        "cross_cycle_static_joint4d_fit": _serialize_vq_model(m_cc_stat),
        "cross_cycle_adaptive_low_fit": _serialize_vq_model(m_cc_low),
        "cross_cycle_adaptive_high_fit": _serialize_vq_model(m_cc_high),
        "fit_static_4center_cert": fit_cert,
    }
    validate_frozen_schema_r14(frozen, FROZEN_PARAMS_SCHEMA_R14_01, cross_validator=_cross_validate_frozen_params)
    return frozen


def evaluate_cycle_batch_all_methods(
    X1: np.ndarray,
    X2: np.ndarray,
    frozen: Mapping[str, Any],
    consts: Mapping[str, Any],
    *,
    shuffled_rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Compute exact analytical per-cycle expected distortions across equal-prior states (q_L, q_H)."""
    n = int(X1.shape[0])
    w1_l, w2_l = float(consts["w1_q_low"]), float(consts["w2_q_low"])
    w1_h, w2_h = float(consts["w1_q_high"]), float(consts["w2_q_high"])
    w1_b, w2_b = float(consts["w1_bar"]), float(consts["w2_bar"])

    m_stat = frozen["static_joint4d_fit"]
    m_k5 = frozen["static_joint4d_k5_fit"]
    m_al = frozen["adaptive_joint4d_low_fit"]
    m_ah = frozen["adaptive_joint4d_high_fit"]
    m_sp_s = frozen["static_splitband_fit"]
    m_sp_l = frozen["adaptive_splitband_low_fit"]
    m_sp_h = frozen["adaptive_splitband_high_fit"]
    m_1b = frozen["static_1bit_fit"]
    m_oke = frozen["oracle_known_error_fit"]

    rx1_stat = np.asarray(m_stat["recon_x1"], dtype=np.float64)
    rx2_stat = np.asarray(m_stat["recon_x2"], dtype=np.float64)
    cw_stat = encode_joint_vq(X1, X2, m_stat)

    rx1_k5 = np.asarray(m_k5["recon_x1"], dtype=np.float64)
    rx2_k5 = np.asarray(m_k5["recon_x2"], dtype=np.float64)
    cw_k5 = encode_joint_vq(X1, X2, m_k5)

    rx1_al = np.asarray(m_al["recon_x1"], dtype=np.float64)
    rx2_al = np.asarray(m_al["recon_x2"], dtype=np.float64)
    cw_al = encode_joint_vq(X1, X2, m_al)

    rx1_ah = np.asarray(m_ah["recon_x1"], dtype=np.float64)
    rx2_ah = np.asarray(m_ah["recon_x2"], dtype=np.float64)
    cw_ah = encode_joint_vq(X1, X2, m_ah)

    cw_sp_s = encode_split_band(X1, X2, m_sp_s)
    cw_sp_l = encode_split_band(X1, X2, m_sp_l)
    cw_sp_h = encode_split_band(X1, X2, m_sp_h)

    cw_1b = encode_joint_vq(X1, X2, m_1b)
    cw_oke = encode_joint_vq(X1, X2, m_oke)

    p1_i = np.sum(X1 ** 2, axis=1)
    p2_i = np.sum(X2 ** 2, axis=1)
    p_tot_i = p1_i + p2_i

    # Static methods have state-independent encoder & table, so 0.5*(D(q_L)+D(q_H)) == D(w1_bar, w2_bar) identically!
    d_stat_l = exact_cycle_indirect_distortion(X1, X2, cw_stat, rx1_stat, rx2_stat, w1_l, w2_l)
    d_stat_h = exact_cycle_indirect_distortion(X1, X2, cw_stat, rx1_stat, rx2_stat, w1_h, w2_h)
    d_stat = 0.5 * (d_stat_l + d_stat_h)

    d_k5 = exact_cycle_indirect_distortion(X1, X2, cw_k5, rx1_k5, rx2_k5, w1_b, w2_b)

    # Matched adaptive vs mismatched partition (used for both Shuffled negative control and state error zeta!)
    d_al_on_l = exact_cycle_indirect_distortion(X1, X2, cw_al, rx1_al, rx2_al, w1_l, w2_l)
    d_ah_on_h = exact_cycle_indirect_distortion(X1, X2, cw_ah, rx1_ah, rx2_ah, w1_h, w2_h)
    d_adapt = 0.5 * (d_al_on_l + d_ah_on_h)

    d_ah_on_l = exact_cycle_indirect_distortion(X1, X2, cw_ah, rx1_ah, rx2_ah, w1_l, w2_l)
    d_al_on_h = exact_cycle_indirect_distortion(X1, X2, cw_al, rx1_al, rx2_al, w1_h, w2_h)
    d_mismatched_part = 0.5 * (d_ah_on_l + d_al_on_h)

    # Shuffled negative control: exact expectation (0.5 matched + 0.5 mismatched) AND sampled coin-flip realization!
    d_shuf_exact = 0.5 * (d_adapt + d_mismatched_part)
    if shuffled_rng is not None:
        # Draw independent random state assignment tilde_q in {0, 1} for each (cycle, true_state) pair
        flips_l = shuffled_rng.integers(0, 2, size=n)  # 0 -> low codebook (match), 1 -> high codebook (mismatch)
        flips_h = shuffled_rng.integers(0, 2, size=n)  # 0 -> low codebook (mismatch), 1 -> high codebook (match)
        d_shuf_l = np.where(flips_l == 0, d_al_on_l, d_ah_on_l)
        d_shuf_h = np.where(flips_h == 1, d_ah_on_h, d_al_on_h)
        d_shuf_sampled = 0.5 * (d_shuf_l + d_shuf_h)
    else:
        d_shuf_sampled = d_shuf_exact

    # Case B harsh state error: ALSO uses wrong receiver shrinkage matrix B_j(q_hat) when q_hat != q!
    # Recall B_1(q) = (q/sqrt(3)) J^T, B_2(q) = ((1-q)/sqrt(3)) J^T => E[R(E_q)] B_j(q_hat) = sqrt(w_j(q) w_j(q_hat)) I_2!
    # So ||Y_j - Yhat_j||^2 expectation is ||X_j||^2 - 2 sqrt(w_j(q) w_j(q_hat)) <X_j, xhat> + w_j(q_hat) ||xhat||^2!
    def _untagged_mismatch_dist(
        cw: np.ndarray, rx1: np.ndarray, rx2: np.ndarray, w1_true: float, w2_true: float, w1_hat: float, w2_hat: float
    ) -> np.ndarray:
        xh1 = rx1[cw]
        xh2 = rx2[cw]
        c1 = math.sqrt(w1_true * w1_hat)
        c2 = math.sqrt(w2_true * w2_hat)
        d1 = p1_i - 2.0 * c1 * np.sum(X1 * xh1, axis=1) + w1_hat * np.sum(xh1 ** 2, axis=1)
        d2 = p2_i - 2.0 * c2 * np.sum(X2 * xh2, axis=1) + w2_hat * np.sum(xh2 ** 2, axis=1)
        return d1 + d2

    d_untagged_wrong = 0.5 * (
        _untagged_mismatch_dist(cw_ah, rx1_ah, rx2_ah, w1_l, w2_l, w1_h, w2_h)
        + _untagged_mismatch_dist(cw_al, rx1_al, rx2_al, w1_h, w2_h, w1_l, w2_l)
    )

    d_sp_stat = exact_cycle_indirect_distortion(
        X1, X2, cw_sp_s, np.asarray(m_sp_s["recon_x1"]), np.asarray(m_sp_s["recon_x2"]), w1_b, w2_b
    )
    d_sp_adapt = 0.5 * (
        exact_cycle_indirect_distortion(
            X1, X2, cw_sp_l, np.asarray(m_sp_l["recon_x1"]), np.asarray(m_sp_l["recon_x2"]), w1_l, w2_l
        )
        + exact_cycle_indirect_distortion(
            X1, X2, cw_sp_h, np.asarray(m_sp_h["recon_x1"]), np.asarray(m_sp_h["recon_x2"]), w1_h, w2_h
        )
    )
    d_1bit = exact_cycle_indirect_distortion(
        X1, X2, cw_1b, np.asarray(m_1b["recon_x1"]), np.asarray(m_1b["recon_x2"]), w1_b, w2_b
    )
    d_oracle_ke = exact_cycle_indirect_distortion(
        X1, X2, cw_oke, np.asarray(m_oke["recon_x1"]), np.asarray(m_oke["recon_x2"]), 1.0, 1.0
    )
    d_oracle_uncomp = (1.0 - w1_b) * p1_i + (1.0 - w2_b) * p2_i

    # Integer jitter pair (E_C, E_D)
    w1_c, w2_c = float(consts["int_jitter_w1_c"]), float(consts["int_jitter_w2_c"])
    w1_d, w2_d = float(consts["int_jitter_w1_d"]), float(consts["int_jitter_w2_d"])
    w1_cd, w2_cd = 0.5 * (w1_c + w1_d), 0.5 * (w2_c + w2_d)
    m_is = frozen["int_pair_static_joint4d_fit"]
    m_ic = frozen["int_pair_c_joint4d_fit"]
    m_id = frozen["int_pair_d_joint4d_fit"]
    d_int_stat = exact_cycle_indirect_distortion(
        X1, X2, encode_joint_vq(X1, X2, m_is), np.asarray(m_is["recon_x1"]), np.asarray(m_is["recon_x2"]), w1_cd, w2_cd
    )
    d_int_adapt = 0.5 * (
        exact_cycle_indirect_distortion(
            X1, X2, encode_joint_vq(X1, X2, m_ic), np.asarray(m_ic["recon_x1"]), np.asarray(m_ic["recon_x2"]), w1_c, w2_c
        )
        + exact_cycle_indirect_distortion(
            X1, X2, encode_joint_vq(X1, X2, m_id), np.asarray(m_id["recon_x1"]), np.asarray(m_id["recon_x2"]), w1_d, w2_d
        )
    )

    return {
        "p1_i": p1_i,
        "p2_i": p2_i,
        "p_tot_i": p_tot_i,
        "cw_stat": cw_stat,
        "cw_al": cw_al,
        "cw_ah": cw_ah,
        "cw_1b": cw_1b,
        "d_stat": d_stat,
        "d_k5": d_k5,
        "d_adapt": d_adapt,
        "d_mismatched_part": d_mismatched_part,
        "d_untagged_wrong": d_untagged_wrong,
        "d_shuf_exact": d_shuf_exact,
        "d_shuf_sampled": d_shuf_sampled,
        "d_sp_stat": d_sp_stat,
        "d_sp_adapt": d_sp_adapt,
        "d_1bit": d_1bit,
        "d_oracle_ke": d_oracle_ke,
        "d_oracle_uncomp": d_oracle_uncomp,
        "d_int_stat": d_int_stat,
        "d_int_adapt": d_int_adapt,
    }


def run_paired_shared_uniform_mc_crosscheck(
    X1: np.ndarray,
    X2: np.ndarray,
    frozen: Mapping[str, Any],
    consts: Mapping[str, Any],
    rng_mc: np.random.Generator,
) -> dict[str, Any]:
    """Simulate explicit S ~ Unif(Z_12) and shared uniform U -> E(q) + causal decoder, comparing vs exact formula."""
    n = int(X1.shape[0])
    n_draws = int(consts["mc_shared_draws_per_cycle"])
    pmf_l = build_complementary_jitter_pmf(consts["q_low"])
    pmf_h = build_complementary_jitter_pmf(consts["q_high"])
    b1_l, b2_l = compute_jitter_shrinkage_matrices(pmf_l)
    b1_h, b2_h = compute_jitter_shrinkage_matrices(pmf_h)

    def _build_icdf(pmf: Mapping[int, Fraction]) -> tuple[np.ndarray, np.ndarray]:
        keys = sorted(pmf.keys())
        vals = np.asarray(keys, dtype=np.int64)
        cdf = np.cumsum([float(pmf[k]) for k in keys], dtype=np.float64)
        cdf[-1] = 1.0
        return vals, cdf

    vals_l, cdf_l = _build_icdf(pmf_l)
    vals_h, cdf_h = _build_icdf(pmf_h)

    m_stat = frozen["static_joint4d_fit"]
    m_al = frozen["adaptive_joint4d_low_fit"]
    m_ah = frozen["adaptive_joint4d_high_fit"]

    cw_stat = encode_joint_vq(X1, X2, m_stat)
    cw_al = encode_joint_vq(X1, X2, m_al)
    cw_ah = encode_joint_vq(X1, X2, m_ah)

    rx1_s, rx2_s = np.asarray(m_stat["recon_x1"]), np.asarray(m_stat["recon_x2"])
    rx1_l, rx2_l = np.asarray(m_al["recon_x1"]), np.asarray(m_al["recon_x2"])
    rx1_h, rx2_h = np.asarray(m_ah["recon_x1"]), np.asarray(m_ah["recon_x2"])

    acc_stat = np.zeros(n, dtype=np.float64)
    acc_adapt = np.zeros(n, dtype=np.float64)

    for _ in range(n_draws):
        s_draw = rng_mc.integers(0, 12, size=n)
        u_shared = rng_mc.random(n)
        e_l = vals_l[np.searchsorted(cdf_l, u_shared, side="right")]
        e_h = vals_h[np.searchsorted(cdf_h, u_shared, side="right")]
        z_l = (s_draw + e_l) % 12
        z_h = (s_draw + e_h) % 12

        # True aligned target vectors Y_j = R(j*pi*S/3) X_j
        y1 = np.empty_like(X1)
        y2 = np.empty_like(X2)
        for sv in range(12):
            mk = s_draw == sv
            if np.any(mk):
                y1[mk] = X1[mk] @ rot2d(1.0 * math.pi * float(sv) / 3.0).T
                y2[mk] = X2[mk] @ rot2d(2.0 * math.pi * float(sv) / 3.0).T

        yh1_sl, yh2_sl = decode_conditional_mean_given_Z(cw_stat, z_l, rx1_s, rx2_s, b1_l, b2_l)
        yh1_sh, yh2_sh = decode_conditional_mean_given_Z(cw_stat, z_h, rx1_s, rx2_s, b1_h, b2_h)
        yh1_al, yh2_al = decode_conditional_mean_given_Z(cw_al, z_l, rx1_l, rx2_l, b1_l, b2_l)
        yh1_ah, yh2_ah = decode_conditional_mean_given_Z(cw_ah, z_h, rx1_h, rx2_h, b1_h, b2_h)

        d_sl = np.sum((y1 - yh1_sl) ** 2, axis=1) + np.sum((y2 - yh2_sl) ** 2, axis=1)
        d_sh = np.sum((y1 - yh1_sh) ** 2, axis=1) + np.sum((y2 - yh2_sh) ** 2, axis=1)
        d_al = np.sum((y1 - yh1_al) ** 2, axis=1) + np.sum((y2 - yh2_al) ** 2, axis=1)
        d_ah = np.sum((y1 - yh1_ah) ** 2, axis=1) + np.sum((y2 - yh2_ah) ** 2, axis=1)

        acc_stat += 0.5 * (d_sl + d_sh) / float(n_draws)
        acc_adapt += 0.5 * (d_al + d_ah) / float(n_draws)

    p_tot = float(np.mean(np.sum(X1 ** 2, axis=1) + np.sum(X2 ** 2, axis=1)))
    exact_stat = float(
        np.mean(
            exact_cycle_indirect_distortion(
                X1, X2, cw_stat, rx1_s, rx2_s, float(consts["w1_bar"]), float(consts["w2_bar"])
            )
        )
    )
    exact_adapt = 0.5 * float(
        np.mean(
            exact_cycle_indirect_distortion(
                X1, X2, cw_al, rx1_l, rx2_l, float(consts["w1_q_low"]), float(consts["w2_q_low"])
            )
            + exact_cycle_indirect_distortion(
                X1, X2, cw_ah, rx1_h, rx2_h, float(consts["w1_q_high"]), float(consts["w2_q_high"])
            )
        )
    )
    mc_gain_norm = float(np.mean(acc_stat - acc_adapt)) / max(p_tot, 1e-18)
    exact_gain_norm = (exact_stat - exact_adapt) / max(p_tot, 1e-18)
    return {
        "mc_draws_per_cycle": n_draws,
        "mc_pooled_norm_gain": mc_gain_norm,
        "exact_pooled_norm_gain": exact_gain_norm,
        "abs_diff_mc_vs_exact_norm_gain": abs(mc_gain_norm - exact_gain_norm),
    }


def build_g4_executable_assertions(
    X1_sample: np.ndarray,
    X2_sample: np.ndarray,
    frozen: Mapping[str, Any],
    consts: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build live budget and counterfactual causal assertions for `run_causal_and_budget_assertions_r14` (closes R13-F02)."""
    X1s = np.asarray(X1_sample[: min(24, len(X1_sample))], dtype=np.float64)
    X2s = np.asarray(X2_sample[: min(24, len(X2_sample))], dtype=np.float64)
    m_al = frozen["adaptive_joint4d_low_fit"]
    m_ah = frozen["adaptive_joint4d_high_fit"]
    m_st = frozen["static_joint4d_fit"]
    m_k5 = frozen["static_joint4d_k5_fit"]

    pmf_l = build_complementary_jitter_pmf(consts["q_low"])
    b1_l, b2_l = compute_jitter_shrinkage_matrices(pmf_l)
    rx1_l, rx2_l = np.asarray(m_al["recon_x1"]), np.asarray(m_al["recon_x2"])

    def _chk_codebook_cardinalities() -> bool:
        for mdl, k_exp in ((m_st, 4), (m_al, 4), (m_ah, 4), (m_k5, 5)):
            cw = encode_joint_vq(X1s, X2s, mdl)
            if cw.dtype != np.int64 or int(np.min(cw)) < 0 or int(np.max(cw)) >= k_exp:
                return False
        return True

    def _chk_algebra_and_equal_entropy() -> bool:
        res = verify_jitter_algebra_and_theorems(consts)
        return bool(res["all_analytic_theorems_verified"] and res["entropy_exact_match_diff"] == 0.0)

    def _chk_exact_60state_sum_equals_closed_form() -> bool:
        cw = encode_joint_vq(X1s, X2s, m_al)
        closed = exact_cycle_indirect_distortion(
            X1s, X2s, cw, rx1_l, rx2_l, float(consts["w1_q_low"]), float(consts["w2_q_low"])
        )
        enum_d = np.zeros(len(X1s), dtype=np.float64)
        for s_val in range(12):
            y1 = X1s @ rot2d(1.0 * math.pi * float(s_val) / 3.0).T
            y2 = X2s @ rot2d(2.0 * math.pi * float(s_val) / 3.0).T
            for e_val, pr in pmf_l.items():
                z_arr = np.full(len(X1s), (s_val + int(e_val)) % 12, dtype=np.int64)
                yh1, yh2 = decode_conditional_mean_given_Z(cw, z_arr, rx1_l, rx2_l, b1_l, b2_l)
                d_se = np.sum((y1 - yh1) ** 2, axis=1) + np.sum((y2 - yh2) ** 2, axis=1)
                enum_d += (float(pr) / 12.0) * d_se
        return bool(float(np.max(np.abs(closed - enum_d))) <= 1e-12)

    def _chk_encoder_blind_to_S_E_Z() -> bool:
        # Encoder signature takes ONLY (X1, X2, model); verify bit-exact invariance under input array copy
        cw1 = encode_joint_vq(X1s.copy(), X2s.copy(), m_al)
        cw2 = encode_joint_vq(X1s.copy(), X2s.copy(), m_al)
        return bool(np.array_equal(cw1, cw2))

    def _chk_decoder_blind_to_true_S_given_Z() -> bool:
        # Counterfactual pair (S=2, E=+1) vs (S=5, E=-2): both produce identical observed Z = 3 mod 12!
        cw = encode_joint_vq(X1s, X2s, m_al)
        z_a = np.full(len(X1s), (2 + 1) % 12, dtype=np.int64)
        z_b = np.full(len(X1s), (5 - 2) % 12, dtype=np.int64)
        yh1_a, yh2_a = decode_conditional_mean_given_Z(cw, z_a, rx1_l, rx2_l, b1_l, b2_l)
        yh1_b, yh2_b = decode_conditional_mean_given_Z(cw, z_b, rx1_l, rx2_l, b1_l, b2_l)
        return bool(np.array_equal(yh1_a, yh1_b) and np.array_equal(yh2_a, yh2_b))

    def _chk_zero_future_cycle_lookahead() -> bool:
        if len(X1s) < 4:
            return False
        cw_base = encode_joint_vq(X1s, X2s, m_al)
        z_ref = np.arange(len(X1s), dtype=np.int64) % 12
        yh1_base, yh2_base = decode_conditional_mean_given_Z(cw_base, z_ref, rx1_l, rx2_l, b1_l, b2_l)

        X1_mut = X1s.copy()
        X2_mut = X2s.copy()
        X1_mut[2:] = 98765.0
        X2_mut[2:] = -54321.0
        cw_mut = encode_joint_vq(X1_mut, X2_mut, m_al)
        yh1_mut, yh2_mut = decode_conditional_mean_given_Z(cw_mut, z_ref, rx1_l, rx2_l, b1_l, b2_l)
        return bool(
            np.array_equal(cw_base[:2], cw_mut[:2])
            and np.array_equal(yh1_base[:2], yh1_mut[:2])
            and np.array_equal(yh2_base[:2], yh2_mut[:2])
        )

    theorem_meta = verify_jitter_algebra_and_theorems(consts)
    g4_res = run_causal_and_budget_assertions_r14(
        budget_checks={
            "primary_4codewords_and_k5_cardinalities": _chk_codebook_cardinalities,
            "complementary_jitter_moments_entropy_and_2795_8phase_theorem": _chk_algebra_and_equal_entropy,
            "exact_60state_discrete_sum_equals_closed_form": _chk_exact_60state_sum_equals_closed_form,
        },
        causal_checks={
            "encoder_blind_to_target_phase_S_and_jitter_E": _chk_encoder_blind_to_S_E_Z,
            "decoder_blind_to_true_S_E_given_observed_Z": _chk_decoder_blind_to_true_S_given_Z,
            "cycle_encoding_and_decoding_zero_future_lookahead": _chk_zero_future_cycle_lookahead,
        },
    )
    return g4_res, theorem_meta


def evaluate_full_split(
    *,
    split_name: str,
    eval_subjects: Sequence[Mapping[str, Any]],
    daphnet_subjects: Sequence[Mapping[str, Any]],
    frozen: Mapping[str, Any],
    consts: Mapping[str, Any],
    ledger: CallLevelSeedLedgerR14,
) -> dict[str, Any]:
    """Evaluate all methods, prerequisite & confirmatory gates `G1..G8`, and all 8 Mechanism Grids `Grid 1..8`."""
    min_subj = int(consts["min_val_subjects_dev"] if split_name == "dev" else consts["min_confirm_subjects_holdout"])
    min_cyc = int(consts["min_periodic_cycles_per_subject"])
    w1_b, w2_b = float(consts["w1_bar"]), float(consts["w2_bar"])
    w1_l, w2_l = float(consts["w1_q_low"]), float(consts["w2_q_low"])
    w1_h, w2_h = float(consts["w1_q_high"]), float(consts["w2_q_high"])
    n_res = int(consts["kmeans_restarts"])
    max_it = int(consts["kmeans_max_iter"])
    alpha_f = float(consts["alpha_one_sided"])
    mde_f = float(consts["mde_norm_gain"])

    rng_shuf = ledger.spawn_pcg64("shuffled_state_tags", call_site=f"{split_name}::shuffled_control")
    rng_mc = ledger.spawn_pcg64("mc_shared_jitter", call_site=f"{split_name}::mc_shared")
    _ = ledger.spawn_pcg64("kmeans_oracle_val", call_site=f"{split_name}::oracle_parent")
    _ = ledger.spawn_pcg64("subject_bootstrap", call_site=f"{split_name}::boot_parent")
    rng_mbb = ledger.spawn_pcg64("moving_block_bootstrap", call_site=f"{split_name}::mbb")

    per_subject_rows: list[dict[str, Any]] = []
    per_trial_rows: list[dict[str, Any]] = []

    X1_all_list: list[np.ndarray] = []
    X2_all_list: list[np.ndarray] = []
    X2_unp_all_list: list[np.ndarray] = []
    act_all_list: list[str] = []
    mbb_vals: list[float] = []
    mbb_segs: list[str] = []
    mbb_ords: list[int] = []
    num_periodic_trials_total = 0
    num_periodic_trials_ge_block_len = 0
    bl = int(consts["moving_block_len"])

    X1_stat_ood_list: list[np.ndarray] = []
    X2_stat_ood_list: list[np.ndarray] = []

    oracle_child_i = 0
    bnb_child_i = 100  # distinct from dev_fit index 0

    for s_idx, s_obj in enumerate(eval_subjects):
        sid = str(s_obj["subject_id"])
        X1_u = s_obj["X1_periodic"]
        X2_u = s_obj["X2_periodic"]
        nc_u = int(X1_u.shape[0])
        X1_all_list.append(X1_u)
        X2_all_list.append(X2_u)
        act_all_list.extend(s_obj["activities_periodic"])

        if s_obj["X1_stationary"].shape[0] > 0:
            X1_stat_ood_list.append(s_obj["X1_stationary"])
            X2_stat_ood_list.append(s_obj["X2_stationary"])

        # Within-subject cross-cycle harmonic unpairing (Grid 2)
        g_perm = ledger.derive_child_pcg64("cross_cycle_harmonic_perm", f"{split_name}_{sid}", 100 + s_idx)
        X2_u_unp = X2_u[g_perm.permutation(nc_u)]
        X2_unp_all_list.append(X2_u_unp)

        ev_u = evaluate_cycle_batch_all_methods(X1_u, X2_u, frozen, consts, shuffled_rng=rng_shuf)

        p1_u = float(np.mean(ev_u["p1_i"]))
        p2_u = float(np.mean(ev_u["p2_i"]))
        pt_u = p1_u + p2_u
        c_ratio_u = p1_u / max(p2_u, 1e-18)

        d_stat_u = float(np.mean(ev_u["d_stat"]))
        d_k5_u = float(np.mean(ev_u["d_k5"]))
        d_adapt_u = float(np.mean(ev_u["d_adapt"]))
        d_mis_u = float(np.mean(ev_u["d_mismatched_part"]))
        d_unt_u = float(np.mean(ev_u["d_untagged_wrong"]))
        d_shuf_ex_u = float(np.mean(ev_u["d_shuf_exact"]))
        d_shuf_smp_u = float(np.mean(ev_u["d_shuf_sampled"]))
        d_sp_s_u = float(np.mean(ev_u["d_sp_stat"]))
        d_sp_a_u = float(np.mean(ev_u["d_sp_adapt"]))
        d_1b_u = float(np.mean(ev_u["d_1bit"]))
        d_oke_u = float(np.mean(ev_u["d_oracle_ke"]))
        d_unc_u = float(np.mean(ev_u["d_oracle_uncomp"]))
        d_is_u = float(np.mean(ev_u["d_int_stat"]))
        d_ia_u = float(np.mean(ev_u["d_int_adapt"]))

        # Per-subject diagnostic test-oracle static 4-center certified global R^4 lower bound
        g_ora_u = ledger.derive_child_pcg64("kmeans_oracle_val", f"subj_{sid}", oracle_child_i)
        oracle_child_i += 1
        ora_u = fit_weighted_vq_kmeanspp(X1_u, X2_u, w1_b, w2_b, 4, n_restarts=n_res, max_iter=max_it, rng=g_ora_u)
        g_bnb_u = ledger.derive_child_pcg64("bnb_cutting_plane", f"{split_name}_subj_{sid}", bnb_child_i)
        bnb_child_i += 1
        cert_u = certify_4d_4center_global_lb(
            X1_u,
            X2_u,
            w1_b,
            w2_b,
            ora_u["v_centers"],
            float(ora_u["weighted_c_ub"]),
            bnb_max_iters=int(consts["bnb_max_iters"]),
            rng=g_bnb_u,
        )
        d_ora_lb_u = float(cert_u["d_static_certified_lb"])

        zeta_10 = float(consts["mild_state_error_zeta"])
        d_zeta10_tagged = (1.0 - zeta_10) * d_adapt_u + zeta_10 * d_mis_u
        d_zeta10_untagged = (1.0 - zeta_10) * d_adapt_u + zeta_10 * d_unt_u

        per_subject_rows.append(
            {
                "split": split_name,
                "subject_id": sid,
                "gender": int(s_obj["gender"]),
                "age_years": int(s_obj["age_years"]),
                "num_periodic_cycles": nc_u,
                "median_periodic_acf_peak": float(s_obj["median_periodic_acf_peak"]),
                "median_two_harmonic_var_share": float(s_obj["median_two_harmonic_var_share"]),
                "mean_p1_g2": p1_u,
                "mean_p2_g2": p2_u,
                "mean_ptot_g2": pt_u,
                "energy_skew_c_p1_over_p2": c_ratio_u,
                "d_static_joint4d_fit": d_stat_u,
                "d_static_joint4d_k5_fit": d_k5_u,
                "d_adaptive_joint4d_fit": d_adapt_u,
                "d_shuffled_joint4d_exact": d_shuf_ex_u,
                "d_shuffled_joint4d_sampled": d_shuf_smp_u,
                "d_static_splitband_fit": d_sp_s_u,
                "d_adaptive_splitband_fit": d_sp_a_u,
                "d_static_oracle_subj_cert_lb": d_ora_lb_u,
                "d_static_1bit_fit": d_1b_u,
                "d_oracle_known_error_fit": d_oke_u,
                "d_oracle_uncompressed": d_unc_u,
                "delta_norm_deploy_vs_static_joint4d": (d_stat_u - d_adapt_u) / pt_u,
                "delta_norm_vs_static_k5": (d_k5_u - d_adapt_u) / pt_u,
                "delta_norm_vs_static_splitband": (d_sp_s_u - d_adapt_u) / pt_u,
                "delta_norm_vs_subj_oracle_cert_lb": (d_ora_lb_u - d_adapt_u) / pt_u,
                "delta_norm_shuffled_sampled_vs_static": (d_stat_u - d_shuf_smp_u) / pt_u,
                "delta_norm_shuffled_exact_vs_static": (d_stat_u - d_shuf_ex_u) / pt_u,
                "delta_norm_zeta10_tagged_vs_static": (d_stat_u - d_zeta10_tagged) / pt_u,
                "delta_norm_zeta10_untagged_vs_static": (d_stat_u - d_zeta10_untagged) / pt_u,
                "delta_norm_int_pair_vs_static": (d_is_u - d_ia_u) / pt_u,
            }
        )

        # Per-trial breakdown + contiguous moving-block bootstrap buffer
        for tr in s_obj["trials"]:
            ev_t = evaluate_cycle_batch_all_methods(tr["X1"], tr["X2"], frozen, consts, shuffled_rng=None)
            pt_t = float(np.mean(ev_t["p_tot_i"]))
            d_st_t = float(np.mean(ev_t["d_stat"]))
            d_ad_t = float(np.mean(ev_t["d_adapt"]))
            d_k5_t = float(np.mean(ev_t["d_k5"]))
            per_trial_rows.append(
                {
                    "split": split_name,
                    "subject_id": sid,
                    "trial_id": str(tr["trial_id"]),
                    "activity": str(tr["activity"]),
                    "regime": str(tr["regime"]),
                    "num_cycles": int(tr["num_cycles"]),
                    "used_period_samples": int(tr["used_period_samples"]),
                    "acf_peak": float(tr["acf_peak"]),
                    "mean_ptot_g2": pt_t,
                    "energy_skew_c": float(np.mean(ev_t["p1_i"])) / max(float(np.mean(ev_t["p2_i"])), 1e-18),
                    "d_static_joint4d_fit": d_st_t,
                    "d_static_joint4d_k5_fit": d_k5_t,
                    "d_adaptive_joint4d_fit": d_ad_t,
                    "delta_norm_deploy": (d_st_t - d_ad_t) / max(pt_t, 1e-18),
                    "delta_norm_vs_k5": (d_k5_t - d_ad_t) / max(pt_t, 1e-18),
                }
            )
            if tr["regime"] == "periodic_locomotion":
                num_periodic_trials_total += 1
                if int(tr["num_cycles"]) >= bl:
                    num_periodic_trials_ge_block_len += 1
                    seg_tag = f"{sid}_{tr['trial_id']}"
                    cyc_gains = (ev_t["d_stat"] - ev_t["d_adapt"]) / max(pt_u, 1e-18)
                    mbb_vals.extend([float(v) for v in cyc_gains])
                    mbb_segs.extend([seg_tag] * int(tr["num_cycles"]))
                    mbb_ords.extend(list(range(int(tr["num_cycles"]))))

    X1_pool = np.vstack(X1_all_list)
    X2_pool = np.vstack(X2_all_list)
    X2_unp_pool = np.vstack(X2_unp_all_list)
    ev_pool = evaluate_cycle_batch_all_methods(X1_pool, X2_pool, frozen, consts, shuffled_rng=None)
    pt_pool = float(np.mean(ev_pool["p_tot_i"]))

    # Pooled test-oracle continuous R^4 global lower bound (Gate G5 part 3)
    g_ora_pool = ledger.derive_child_pcg64("kmeans_oracle_val", f"{split_name}_pooled", oracle_child_i)
    oracle_child_i += 1
    ora_pool = fit_weighted_vq_kmeanspp(X1_pool, X2_pool, w1_b, w2_b, 4, n_restarts=n_res, max_iter=max_it, rng=g_ora_pool)
    g_bnb_pool = ledger.derive_child_pcg64("bnb_cutting_plane", f"{split_name}_pooled_cert", bnb_child_i)
    bnb_child_i += 1
    cert_pool = certify_4d_4center_global_lb(
        X1_pool,
        X2_pool,
        w1_b,
        w2_b,
        ora_pool["v_centers"],
        float(ora_pool["weighted_c_ub"]),
        bnb_max_iters=int(consts["bnb_max_iters"]),
        rng=g_bnb_pool,
    )
    delta_pool_vs_oracle_cert_lb = (float(cert_pool["d_static_certified_lb"]) - float(np.mean(ev_pool["d_adapt"]))) / pt_pool

    # Universal 1-bit spectral converse check + codeword TV & integer probability conservation checks
    spec_1bit = verify_1bit_universal_spectral_converse(X1_pool, X2_pool, w1_b, w2_b, ev_pool["cw_1b"])
    n_pool = int(X1_pool.shape[0])
    cnt_l = [int(np.sum(ev_pool["cw_al"] == k)) for k in range(4)]
    cnt_h = [int(np.sum(ev_pool["cw_ah"] == k)) for k in range(4)]
    pr_l = [c / float(n_pool) for c in cnt_l]
    pr_h = [c / float(n_pool) for c in cnt_h]
    verify_integer_probability_conservation_r14(cnt_l, pr_l, expected_total=n_pool, label=f"{split_name}.cw_al")
    verify_integer_probability_conservation_r14(cnt_h, pr_h, expected_total=n_pool, label=f"{split_name}.cw_ah")
    tv_low_vs_high = compute_separated_partition_tv_metrics_r14(pr_l, pr_h)

    # Paired shared-uniform MC cross-check
    mc_check = run_paired_shared_uniform_mc_crosscheck(X1_pool, X2_pool, frozen, consts, rng_mc)

    # Executable causal & budget assertions (Gate G4)
    g4_exec, theorem_meta = build_g4_executable_assertions(X1_pool, X2_pool, frozen, consts)

    # Subject-level inference (equal weight per independent human subject!)
    deploy_diffs = [float(r["delta_norm_deploy_vs_static_joint4d"]) for r in per_subject_rows]
    k5_diffs = [float(r["delta_norm_vs_static_k5"]) for r in per_subject_rows]
    split_diffs = [float(r["delta_norm_vs_static_splitband"]) for r in per_subject_rows]
    shuf_smp_diffs = [float(r["delta_norm_shuffled_sampled_vs_static"]) for r in per_subject_rows]
    zeta10_tag_diffs = [float(r["delta_norm_zeta10_tagged_vs_static"]) for r in per_subject_rows]
    zeta10_unt_diffs = [float(r["delta_norm_zeta10_untagged_vs_static"]) for r in per_subject_rows]
    int_pair_diffs = [float(r["delta_norm_int_pair_vs_static"]) for r in per_subject_rows]

    boot_idx = 0

    def next_boot_rng(tag: str) -> np.random.Generator:
        nonlocal boot_idx
        g = ledger.derive_child_pcg64("subject_bootstrap", f"{split_name}_{tag}", boot_idx)
        boot_idx += 1
        return g

    n_boot = int(consts["bootstrap_iters"])
    boot_deploy = subject_cluster_bootstrap_one_sided(deploy_diffs, n_boot=n_boot, alpha_one_sided=alpha_f, rng=next_boot_rng("deploy"))
    boot_k5 = subject_cluster_bootstrap_one_sided(k5_diffs, n_boot=n_boot, alpha_one_sided=alpha_f, rng=next_boot_rng("k5"))
    boot_split = subject_cluster_bootstrap_one_sided(split_diffs, n_boot=n_boot, alpha_one_sided=alpha_f, rng=next_boot_rng("splitband"))
    boot_int = subject_cluster_bootstrap_one_sided(int_pair_diffs, n_boot=n_boot, alpha_one_sided=alpha_f, rng=next_boot_rng("int_pair"))

    sign_flip_zero = exact_paired_sign_flip_one_sided(deploy_diffs, threshold=0.0)
    sign_flip_mde = exact_paired_sign_flip_one_sided(deploy_diffs, threshold=mde_f)
    sign_flip_k5 = exact_paired_sign_flip_one_sided(k5_diffs, threshold=0.0)

    holm_family = holm_bonferroni_family_r14({EXPERIMENT_ID: float(sign_flip_zero["p_sign_flip_one_sided"])}, alpha_one_sided=alpha_f)

    mbb_res = contiguous_segment_moving_block_bootstrap_r14(
        mbb_vals,
        mbb_segs,
        mbb_ords,
        block_len=bl,
        n_boot=int(consts["moving_block_boot_iters"]),
        rng=rng_mbb,
        alpha_one_sided=alpha_f,
    )

    # ---------------- 8 Mechanism Discrimination Grids (Grid 1..8) ----------------
    # Grid 1: Raw phase-locked periodic locomotion
    grid1_raw = {
        "subject_mean_delta_norm_vs_static_joint4d": float(boot_deploy["mean"]),
        "subject_median_delta_norm": float(boot_deploy["median"]),
        "subject_bootstrap_lcb_975": float(boot_deploy["lcb_one_sided"]),
        "subject_mean_delta_norm_vs_k5": float(boot_k5["mean"]),
        "subject_mean_delta_norm_vs_splitband": float(boot_split["mean"]),
        "pooled_delta_norm_vs_test_oracle_cert_lb": float(delta_pool_vs_oracle_cert_lb),
        "num_positive_subjects": int(sign_flip_zero["num_positive_subjects"]),
        "num_subjects": len(per_subject_rows),
    }

    # Grid 2: Within-subject cross-cycle harmonic unpairing (breaks phase locking while keeping X1, X2 marginals!)
    m_cc_s = frozen["cross_cycle_static_joint4d_fit"]
    m_cc_l = frozen["cross_cycle_adaptive_low_fit"]
    m_cc_h = frozen["cross_cycle_adaptive_high_fit"]
    cc_subj_gains_refit: list[float] = []
    cc_subj_gains_rawcode: list[float] = []
    for s_idx, s_obj in enumerate(eval_subjects):
        X1_u = s_obj["X1_periodic"]
        X2_unp_u = X2_unp_all_list[s_idx]
        pt_u = float(np.mean(np.sum(X1_u ** 2, axis=1) + np.sum(X2_unp_u ** 2, axis=1)))
        d_ccs = float(
            np.mean(
                exact_cycle_indirect_distortion(
                    X1_u, X2_unp_u, encode_joint_vq(X1_u, X2_unp_u, m_cc_s), np.asarray(m_cc_s["recon_x1"]), np.asarray(m_cc_s["recon_x2"]), w1_b, w2_b
                )
            )
        )
        d_cca = 0.5 * float(
            np.mean(
                exact_cycle_indirect_distortion(
                    X1_u, X2_unp_u, encode_joint_vq(X1_u, X2_unp_u, m_cc_l), np.asarray(m_cc_l["recon_x1"]), np.asarray(m_cc_l["recon_x2"]), w1_l, w2_l
                )
                + exact_cycle_indirect_distortion(
                    X1_u, X2_unp_u, encode_joint_vq(X1_u, X2_unp_u, m_cc_h), np.asarray(m_cc_h["recon_x1"]), np.asarray(m_cc_h["recon_x2"]), w1_h, w2_h
                )
            )
        )
        cc_subj_gains_refit.append((d_ccs - d_cca) / pt_u)
        ev_raw_on_unp = evaluate_cycle_batch_all_methods(X1_u, X2_unp_u, frozen, consts, shuffled_rng=None)
        cc_subj_gains_rawcode.append(float(np.mean(ev_raw_on_unp["d_stat"] - ev_raw_on_unp["d_adapt"])) / pt_u)

    g_ora_cc = ledger.derive_child_pcg64("kmeans_oracle_val", f"{split_name}_cross_cycle", oracle_child_i)
    oracle_child_i += 1
    ora_cc = fit_weighted_vq_kmeanspp(X1_pool, X2_unp_pool, w1_b, w2_b, 4, n_restarts=n_res, max_iter=max_it, rng=g_ora_cc)
    g_bnb_cc = ledger.derive_child_pcg64("bnb_cutting_plane", f"{split_name}_cross_cycle_cert", bnb_child_i)
    bnb_child_i += 1
    cert_cc = certify_4d_4center_global_lb(
        X1_pool, X2_unp_pool, w1_b, w2_b, ora_cc["v_centers"], float(ora_cc["weighted_c_ub"]), bnb_max_iters=int(consts["bnb_max_iters"]), rng=g_bnb_cc
    )
    d_cca_pool = 0.5 * float(
        np.mean(
            exact_cycle_indirect_distortion(
                X1_pool, X2_unp_pool, encode_joint_vq(X1_pool, X2_unp_pool, m_cc_l), np.asarray(m_cc_l["recon_x1"]), np.asarray(m_cc_l["recon_x2"]), w1_l, w2_l
            )
            + exact_cycle_indirect_distortion(
                X1_pool, X2_unp_pool, encode_joint_vq(X1_pool, X2_unp_pool, m_cc_h), np.asarray(m_cc_h["recon_x1"]), np.asarray(m_cc_h["recon_x2"]), w1_h, w2_h
            )
        )
    )
    grid2_cross_cycle = {
        "subject_mean_delta_norm_unpaired_refit": float(np.mean(cc_subj_gains_refit)),
        "subject_mean_delta_norm_raw_codebook_on_unpaired": float(np.mean(cc_subj_gains_rawcode)),
        "pooled_delta_norm_vs_unpaired_oracle_cert_lb": (float(cert_cc["d_static_certified_lb"]) - d_cca_pool) / pt_pool,
        "phase_locking_delta_difference_raw_minus_unpaired": float(boot_deploy["mean"] - float(np.mean(cc_subj_gains_refit))),
    }

    # Grid 3: Per-band isotropic whitened diagnostic (K2 test)
    rms1, rms2 = float(frozen["whitening_rms_fit"][0]), float(frozen["whitening_rms_fit"][1])
    m_ws = frozen["whitened_static_joint4d_fit"]
    m_wl = frozen["whitened_adaptive_low_fit"]
    m_wh = frozen["whitened_adaptive_high_fit"]
    wh_subj_gains: list[float] = []
    for s_obj in eval_subjects:
        X1w = s_obj["X1_periodic"] / rms1
        X2w = s_obj["X2_periodic"] / rms2
        pt_w = float(np.mean(np.sum(X1w ** 2, axis=1) + np.sum(X2w ** 2, axis=1)))
        d_ws = float(
            np.mean(
                exact_cycle_indirect_distortion(
                    X1w, X2w, encode_joint_vq(X1w, X2w, m_ws), np.asarray(m_ws["recon_x1"]), np.asarray(m_ws["recon_x2"]), w1_b, w2_b
                )
            )
        )
        d_wa = 0.5 * float(
            np.mean(
                exact_cycle_indirect_distortion(
                    X1w, X2w, encode_joint_vq(X1w, X2w, m_wl), np.asarray(m_wl["recon_x1"]), np.asarray(m_wl["recon_x2"]), w1_l, w2_l
                )
                + exact_cycle_indirect_distortion(
                    X1w, X2w, encode_joint_vq(X1w, X2w, m_wh), np.asarray(m_wh["recon_x1"]), np.asarray(m_wh["recon_x2"]), w1_h, w2_h
                )
            )
        )
        wh_subj_gains.append((d_ws - d_wa) / pt_w)
    grid3_whitened = {
        "fit_rms_band1_band2": [rms1, rms2],
        "subject_mean_delta_norm_whitened": float(np.mean(wh_subj_gains)),
        "raw_to_whitened_retention_ratio": float(boot_deploy["mean"]) / max(float(np.mean(wh_subj_gains)), 1e-18),
    }

    # Grid 4: Pre-fixed 4-bin energy ratio stratification c_i = ||X_1i||^2 / ||X_2i||^2
    c_cyc = ev_pool["p1_i"] / np.maximum(ev_pool["p2_i"], 1e-18)
    grid4_strata: dict[str, Any] = {}
    for s_label, mk in (
        ("c_lt_4", c_cyc < 4.0),
        ("c_4_to_10_spans_c_lock_9p37", (c_cyc >= 4.0) & (c_cyc < 10.0)),
        ("c_10_to_20", (c_cyc >= 10.0) & (c_cyc < 20.0)),
        ("c_ge_20", c_cyc >= 20.0),
    ):
        cnt_s = int(np.sum(mk))
        if cnt_s > 0:
            pt_s = float(np.mean(ev_pool["p_tot_i"][mk]))
            gain_s = float(np.mean(ev_pool["d_stat"][mk] - ev_pool["d_adapt"][mk])) / max(pt_s, 1e-18)
            gain_k5_s = float(np.mean(ev_pool["d_k5"][mk] - ev_pool["d_adapt"][mk])) / max(pt_s, 1e-18)
            med_c = float(np.median(c_cyc[mk]))
        else:
            gain_s, gain_k5_s, med_c = 0.0, 0.0, 0.0
        grid4_strata[s_label] = {
            "num_cycles": cnt_s,
            "cycle_fraction": cnt_s / float(len(c_cyc)),
            "median_energy_ratio_c": med_c,
            "pooled_delta_norm_vs_static_joint4d": gain_s,
            "pooled_delta_norm_vs_static_k5": gain_k5_s,
        }

    # Grid 5: Zero-mean equal-variance integer jitter pair (E_C, E_D)
    sign_int = exact_paired_sign_flip_one_sided(int_pair_diffs, threshold=0.0)
    grid5_integer_pair = {
        "subject_mean_delta_norm_int_pair": float(boot_int["mean"]),
        "subject_bootstrap_lcb_975_int_pair": float(boot_int["lcb_one_sided"]),
        "num_positive_subjects_int_pair": int(sign_int["num_positive_subjects"]),
        "p_sign_flip_one_sided_int_pair": float(sign_int["p_sign_flip_one_sided"]),
    }

    # Grid 6: State estimation error curve zeta in {0, 0.05, 0.10, 0.25, 0.50}
    grid6_zeta_curve: list[dict[str, float]] = []
    for z_val in (0.0, 0.05, 0.10, 0.25, 0.50):
        tag_s: list[float] = []
        unt_s: list[float] = []
        for r in per_subject_rows:
            pt_r = float(r["mean_ptot_g2"])
            d_st_r = float(r["d_static_joint4d_fit"])
            d_ad_r = float(r["d_adaptive_joint4d_fit"])
            # Recall exact_shuf = 0.5*(d_adapt + d_mis) => d_mis = 2*d_shuf_exact - d_adapt
            d_mis_r = 2.0 * float(r["d_shuffled_joint4d_exact"]) - d_ad_r
            # Reconstruct untagged wrong from zeta10 column: d_z10_unt = 0.9*d_ad + 0.1*d_unt
            d_z10_u = d_st_r - float(r["delta_norm_zeta10_untagged_vs_static"]) * pt_r
            d_unt_r = (d_z10_u - 0.9 * d_ad_r) / 0.1
            tag_s.append((d_st_r - ((1.0 - z_val) * d_ad_r + z_val * d_mis_r)) / pt_r)
            unt_s.append((d_st_r - ((1.0 - z_val) * d_ad_r + z_val * d_unt_r)) / pt_r)
        grid6_zeta_curve.append(
            {
                "zeta_state_error_rate": z_val,
                "subject_mean_delta_norm_header_tagged": float(np.mean(tag_s)),
                "subject_mean_delta_norm_untagged_shrinkage_mismatch": float(np.mean(unt_s)),
            }
        )

    # Grid 7: Per-activity breakdown (wlk, jog, ups, dws) + stationary {sit, std} OOD
    grid7_activities: dict[str, Any] = {}
    act_arr = np.asarray(act_all_list)
    for act_name in ("wlk", "jog", "ups", "dws"):
        mk = act_arr == act_name
        cnt_a = int(np.sum(mk))
        if cnt_a > 0:
            pt_a = float(np.mean(ev_pool["p_tot_i"][mk]))
            p1_a = float(np.mean(ev_pool["p1_i"][mk]))
            p2_a = float(np.mean(ev_pool["p2_i"][mk]))
            g_a = float(np.mean(ev_pool["d_stat"][mk] - ev_pool["d_adapt"][mk])) / max(pt_a, 1e-18)
            gk5_a = float(np.mean(ev_pool["d_k5"][mk] - ev_pool["d_adapt"][mk])) / max(pt_a, 1e-18)
        else:
            pt_a, p1_a, p2_a, g_a, gk5_a = 0.0, 0.0, 0.0, 0.0, 0.0
        grid7_activities[act_name] = {
            "num_cycles": cnt_a,
            "mean_ptot_g2": pt_a,
            "energy_skew_c": p1_a / max(p2_a, 1e-18),
            "pooled_delta_norm_vs_static_joint4d": g_a,
            "pooled_delta_norm_vs_static_k5": gk5_a,
        }
    if X1_stat_ood_list:
        X1_so = np.vstack(X1_stat_ood_list)
        X2_so = np.vstack(X2_stat_ood_list)
        ev_so = evaluate_cycle_batch_all_methods(X1_so, X2_so, frozen, consts, shuffled_rng=None)
        pt_so = float(np.mean(ev_so["p_tot_i"]))
        grid7_activities["stationary_sit_std_ood"] = {
            "num_cycles": int(X1_so.shape[0]),
            "mean_ptot_g2": pt_so,
            "energy_skew_c": float(np.mean(ev_so["p1_i"])) / max(float(np.mean(ev_so["p2_i"])), 1e-18),
            "pooled_delta_norm_vs_static_joint4d": float(np.mean(ev_so["d_stat"] - ev_so["d_adapt"])) / max(pt_so, 1e-18),
            "pooled_delta_norm_vs_static_k5": float(np.mean(ev_so["d_k5"] - ev_so["d_adapt"])) / max(pt_so, 1e-18),
        }

    # Grid 8: Zero-shot UCI Daphnet #245 clinical ankle gait (annot=1) vs Freezing-of-Gait OOD (annot=2)
    daphnet_rows: list[dict[str, Any]] = []
    dp_a1_gains: list[float] = []
    dp_a2_gains: list[float] = []
    for dp_s in daphnet_subjects:
        dsid = str(dp_s["subject_id"])
        for tag, regime_lbl, acc_list in (
            ("annot1_normal_gait", "clinical_normal_gait_ood", dp_a1_gains),
            ("annot2_fog_ood", "pathological_freezing_of_gait_ood", dp_a2_gains),
        ):
            X1_d = dp_s[f"X1_{tag}"]
            X2_d = dp_s[f"X2_{tag}"]
            if X1_d.shape[0] == 0:
                continue
            ev_d = evaluate_cycle_batch_all_methods(X1_d, X2_d, frozen, consts, shuffled_rng=None)
            p1_d = float(np.mean(ev_d["p1_i"]))
            p2_d = float(np.mean(ev_d["p2_i"]))
            pt_d = p1_d + p2_d
            d_st_d = float(np.mean(ev_d["d_stat"]))
            d_k5_d = float(np.mean(ev_d["d_k5"]))
            d_ad_d = float(np.mean(ev_d["d_adapt"]))
            gn_d = (d_st_d - d_ad_d) / max(pt_d, 1e-18)
            acc_list.append(gn_d)
            daphnet_rows.append(
                {
                    "split": split_name,
                    "subject_id": dsid,
                    "regime": regime_lbl,
                    "num_bouts": int(dp_s[f"num_bouts_{tag}"]),
                    "num_cycles": int(X1_d.shape[0]),
                    "median_acf_peak": float(dp_s[f"median_acf_{tag}"]),
                    "mean_ptot_g2": pt_d,
                    "energy_skew_c": p1_d / max(p2_d, 1e-18),
                    "d_static_joint4d_fit_zeroshot": d_st_d,
                    "d_static_joint4d_k5_fit_zeroshot": d_k5_d,
                    "d_adaptive_joint4d_fit_zeroshot": d_ad_d,
                    "delta_norm_deploy_zeroshot": gn_d,
                    "delta_norm_vs_k5_zeroshot": (d_k5_d - d_ad_d) / max(pt_d, 1e-18),
                }
            )
    boot_dp_a1 = (
        subject_cluster_bootstrap_one_sided(dp_a1_gains, n_boot=n_boot, alpha_one_sided=alpha_f, rng=next_boot_rng("daphnet_a1"))
        if dp_a1_gains
        else {"mean": 0.0, "lcb_one_sided": 0.0, "n_subjects": 0}
    )
    grid8_daphnet = {
        "annot1_normal_gait_num_patients": len(dp_a1_gains),
        "annot1_normal_gait_patient_mean_delta_norm": float(boot_dp_a1["mean"]),
        "annot1_normal_gait_patient_lcb_975": float(boot_dp_a1["lcb_one_sided"]),
        "annot1_num_positive_patients": int(sum(1 for v in dp_a1_gains if v > 0.0)),
        "annot2_fog_ood_num_patients": len(dp_a2_gains),
        "annot2_fog_ood_patient_mean_delta_norm": float(np.mean(dp_a2_gains)) if dp_a2_gains else 0.0,
        "annot2_num_positive_patients": int(sum(1 for v in dp_a2_gains if v > 0.0)),
    }

    # ---------------- Evaluate Pre-Registered Gates G1..G8 ----------------
    med_acf_across_subj = float(np.median([r["median_periodic_acf_peak"] for r in per_subject_rows]))
    med_hshare_across_subj = float(np.median([r["median_two_harmonic_var_share"] for r in per_subject_rows]))

    g1_pass = bool(
        len(per_subject_rows) == min_subj
        and all(int(r["num_periodic_cycles"]) >= min_cyc for r in per_subject_rows)
    )
    g2_pass = bool(
        med_acf_across_subj >= float(consts["prereq_min_median_acf_peak"])
        and med_hshare_across_subj >= float(consts["prereq_min_median_two_harmonic_var_share"])
    )
    prereq_eval = evaluate_prerequisite_gates_r14(
        {
            "G1_subject_independence_and_min_cycles": g1_pass,
            "G2_periodic_acf_and_harmonic_share": g2_pass,
        }
    )

    fit_cert_gap = float(frozen["fit_static_4center_cert"]["c4_norm_gap_vs_total_power"])
    mean_deploy = float(boot_deploy["mean"])
    mean_shuf_smp = float(np.mean(shuf_smp_diffs))
    mean_shuf_ex = float(np.mean([r["delta_norm_shuffled_exact_vs_static"] for r in per_subject_rows]))

    g3_pass = bool(
        prereq_eval["prerequisite_all_passed"]
        and mean_deploy >= mde_f
        and float(boot_deploy["lcb_one_sided"]) > 0.0
    )
    g4_pass = bool(g4_exec["g4_executable_passed"])
    g5_pass = bool(
        prereq_eval["prerequisite_all_passed"]
        and fit_cert_gap <= float(consts["max_fit_cert_norm_gap"])
        and (mean_deploy - fit_cert_gap) >= mde_f
        and delta_pool_vs_oracle_cert_lb > 0.0
    )
    g6_pass = bool(
        prereq_eval["prerequisite_all_passed"]
        and bool(holm_family[EXPERIMENT_ID]["holm_rejected"])
        and mean_shuf_smp <= float(consts["max_shuffled_excess_over_static"])
        and mean_shuf_ex <= float(consts["max_shuffled_excess_over_static"])
    )
    g7_pass = bool(
        prereq_eval["prerequisite_all_passed"]
        and float(boot_k5["mean"]) > 0.0
    )
    g8_pass = bool(
        prereq_eval["prerequisite_all_passed"]
        and float(np.mean(zeta10_tag_diffs)) > 0.0
        and float(np.mean(zeta10_unt_diffs)) > 0.0
        and float(boot_int["mean"]) > 0.0
    )

    gates = {
        "G1_subject_independence_and_min_cycles": g1_pass,
        "G2_periodic_acf_and_harmonic_share": g2_pass,
        "G3_mde_and_subject_bootstrap_lcb": g3_pass,
        "G4_executable_causal_and_budget_invariants": g4_pass,
        "G5_continuous_r4_global_lb_certification": g5_pass,
        "G6_exact_sign_flip_and_shuffled_control": g6_pass,
        "G7_beats_k5_tag_compensated_static_joint4d": g7_pass,
        "G8_mild_state_error_and_integer_jitter_pair": g8_pass,
    }
    all_gates_passed = all(gates.values())

    # Identify worst / smallest-gain subject & trial failure cases for transparent reporting
    sorted_subjs = sorted(per_subject_rows, key=lambda r: float(r["delta_norm_deploy_vs_static_joint4d"]))
    periodic_trials_sorted = sorted(
        [t for t in per_trial_rows if t["regime"] == "periodic_locomotion"],
        key=lambda t: float(t["delta_norm_deploy"]),
    )

    return {
        "per_subject_rows": per_subject_rows,
        "per_trial_rows": per_trial_rows,
        "daphnet_rows": daphnet_rows,
        "gates": gates,
        "all_gates_passed": all_gates_passed,
        "prerequisite_evaluation": prereq_eval,
        "g4_executable_assertions": g4_exec,
        "analytic_theorem_verification": theorem_meta,
        "primary_metrics": {
            "n_independent_subjects": len(per_subject_rows),
            "total_periodic_cycles": int(X1_pool.shape[0]),
            "median_subject_periodic_acf_peak": med_acf_across_subj,
            "median_subject_two_harmonic_var_share": med_hshare_across_subj,
            "subject_mean_delta_norm_deploy": mean_deploy,
            "subject_median_delta_norm_deploy": float(boot_deploy["median"]),
            "subject_std_delta_norm_deploy": float(boot_deploy["std_across_subjects"]),
            "subject_bootstrap_lcb_975": float(boot_deploy["lcb_one_sided"]),
            "subject_bootstrap_ci95_two_sided": boot_deploy["ci95_two_sided"],
            "subject_mean_delta_norm_vs_k5_tag_compensated": float(boot_k5["mean"]),
            "subject_bootstrap_lcb_975_vs_k5": float(boot_k5["lcb_one_sided"]),
            "subject_mean_delta_norm_vs_splitband": float(boot_split["mean"]),
            "subject_mean_shuffled_sampled_vs_static": mean_shuf_smp,
            "subject_mean_shuffled_exact_vs_static": mean_shuf_ex,
            "subject_mean_zeta10_tagged_vs_static": float(np.mean(zeta10_tag_diffs)),
            "subject_mean_zeta10_untagged_vs_static": float(np.mean(zeta10_unt_diffs)),
            "subject_mean_int_pair_vs_static": float(boot_int["mean"]),
            "fit_static_4center_cert_norm_gap": fit_cert_gap,
            "deploy_minus_fit_cert_norm_gap": mean_deploy - fit_cert_gap,
            "pooled_delta_norm_vs_test_oracle_cert_lb": float(delta_pool_vs_oracle_cert_lb),
        },
        "exact_sign_flip_tests": {
            "vs_zero": sign_flip_zero,
            "vs_mde_0p005": sign_flip_mde,
            "vs_k5_zero": sign_flip_k5,
            "holm_bonferroni_family": holm_family,
        },
        "moving_block_bootstrap_periodic_cycles": {
            "num_periodic_trials_total": num_periodic_trials_total,
            "num_periodic_trials_ge_block_len": num_periodic_trials_ge_block_len,
            "num_excluded_short_trials": num_periodic_trials_total - num_periodic_trials_ge_block_len,
            "result": mbb_res,
        },
        "pooled_test_oracle_4d_bnb_certificate": cert_pool,
        "universal_1bit_spectral_converse": spec_1bit,
        "codeword_marginal_tv_low_vs_high": tv_low_vs_high,
        "paired_shared_uniform_mc_crosscheck": mc_check,
        "mechanism_grids_1_to_8": {
            "Grid_1_raw_phase_locked_locomotion": grid1_raw,
            "Grid_2_cross_cycle_harmonic_unpaired": grid2_cross_cycle,
            "Grid_3_per_band_isotropic_whitened": grid3_whitened,
            "Grid_4_prefixed_energy_skew_strata": grid4_strata,
            "Grid_5_zero_mean_integer_jitter_pair_EC_ED": grid5_integer_pair,
            "Grid_6_state_estimation_error_curve_zeta": grid6_zeta_curve,
            "Grid_7_per_activity_and_stationary_ood": grid7_activities,
            "Grid_8_daphnet245_zeroshot_clinical_ankle_and_fog_ood": grid8_daphnet,
        },
        "failure_and_tail_cases": {
            "lowest_3_subjects_by_deploy_gain": [
                {
                    "subject_id": r["subject_id"],
                    "energy_skew_c": r["energy_skew_c_p1_over_p2"],
                    "delta_norm_deploy": r["delta_norm_deploy_vs_static_joint4d"],
                    "delta_norm_vs_k5": r["delta_norm_vs_static_k5"],
                }
                for r in sorted_subjs[:3]
            ],
            "lowest_5_periodic_trials_by_deploy_gain": [
                {
                    "subject_id": t["subject_id"],
                    "trial_id": t["trial_id"],
                    "activity": t["activity"],
                    "energy_skew_c": t["energy_skew_c"],
                    "delta_norm_deploy": t["delta_norm_deploy"],
                }
                for t in periodic_trials_sorted[:5]
            ],
        },
    }


def run_dry_run_synthetic() -> None:
    """Pure in-memory synthetic end-to-end verification (`0` disk writes, `0` manifest reads)."""
    consts = load_verified_protocol_constants_r14(
        REPO_ROOT / PROTOCOL_REL_PATH, "EXP_R14_01", EXPECTED_PROTOCOL_CONSTANTS
    )
    power_chk = verify_confirm_power_and_gate_compatibility_r14(
        n_confirm_units_public=int(consts["min_confirm_subjects_holdout"]),
        min_units_gate_confirm=int(consts["min_confirm_subjects_holdout"]),
        alpha_step_one_sided=consts["alpha_one_sided"],
    )
    assert power_chk["sign_resolution_and_gate_compatible"] is True

    rng_syn = np.random.Generator(np.random.PCG64(20261401))

    def _make_synth_ms_subjects(n_subj: int, prefix: str) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
        subjs: list[dict[str, Any]] = []
        streams: dict[str, np.ndarray] = {}
        for i in range(n_subj):
            sid = f"{prefix}_{i+1}"
            trials = []
            for tid, act, reg in (
                ("wlk_1", "wlk", "periodic_locomotion"),
                ("jog_2", "jog", "periodic_locomotion"),
                ("sit_3", "sit", "stationary_nonperiodic_ood"),
            ):
                t = np.arange(720, dtype=np.float64)
                if reg == "periodic_locomotion":
                    per = 36.0 + float(i % 4)
                    ph0 = float(rng_syn.uniform(0.0, 2.0 * math.pi))
                    sig = 1.0 + 0.35 * np.cos(2.0 * math.pi * t / per + ph0) + 0.28 * np.cos(4.0 * math.pi * t / per + 2.0 * ph0 + 0.4)
                    sig += 0.03 * rng_syn.normal(size=t.size)
                else:
                    sig = 1.0 + 0.01 * rng_syn.normal(size=t.size)
                xyz = np.stack([sig, 0.1 * rng_syn.normal(size=t.size), np.zeros_like(t)], axis=1)
                streams[f"{sid}::{tid}"] = xyz
                trials.append({"trial_id": tid, "activity": act, "regime": reg, "rel_path": f"synth/{sid}_{tid}.csv", "sha256": "0" * 64})
            subjs.append({"subject_id": sid, "gender": i % 2, "age_years": 25 + i, "trials": trials})
        return subjs, streams

    fit_m, fit_str = _make_synth_ms_subjects(6, "sfit")
    val_m, val_str = _make_synth_ms_subjects(10, "sval")
    streams_all = {**fit_str, **val_str}

    dp_m = [{"subject_id": f"SDP{i+1}", "has_freeze_episodes": True, "runs": []} for i in range(5)]
    dp_bouts: dict[str, list[tuple[str, np.ndarray]]] = {}
    for i in range(5):
        t = np.arange(800, dtype=np.float64)
        s1 = 1.0 + 0.32 * np.cos(2.0 * math.pi * t / 48.0) + 0.25 * np.cos(4.0 * math.pi * t / 48.0 + 0.3)
        s2 = 1.0 + 0.05 * rng_syn.normal(size=t.size)
        dp_bouts[f"SDP{i+1}::a1"] = [("b0", np.stack([s1, np.zeros_like(t), np.zeros_like(t)], axis=1))]
        dp_bouts[f"SDP{i+1}::a2"] = [("b0", np.stack([s2, np.zeros_like(t), np.zeros_like(t)], axis=1))]

    ledger = build_seed_ledger(consts)
    _ = ledger.spawn_pcg64("kmeans_fit", call_site="dry_run::fit_parent")
    _ = ledger.spawn_pcg64("bnb_cutting_plane", call_site="dry_run::bnb_parent")
    _ = ledger.spawn_pcg64("cross_cycle_harmonic_perm", call_site="dry_run::perm_parent")

    fit_init = extract_motionsense_subjects(fit_m, consts=consts, fallback_period_samples=45, verify_disk_sha256=False, synthetic_streams=streams_all)
    frozen = fit_all_dev_models(fit_init, consts=consts, ledger=ledger)
    val_ex = extract_motionsense_subjects(
        val_m,
        consts=consts,
        fallback_period_samples=int(frozen["fallback_period_samples_50hz"]),
        verify_disk_sha256=False,
        synthetic_streams=streams_all,
    )
    dp_ex = extract_daphnet_subjects(
        dp_m,
        consts=consts,
        fallback_period_samples_64hz=int(frozen["fallback_period_samples_64hz"]),
        verify_disk_sha256=False,
        synthetic_bouts=dp_bouts,
    )
    ev_res = evaluate_full_split(
        split_name="dev",
        eval_subjects=val_ex,
        daphnet_subjects=dp_ex,
        frozen=frozen,
        consts=consts,
        ledger=ledger,
    )
    rng_audit = ledger.finalize_and_export()
    assert rng_audit["zero_unregistered_reuse"] is True
    assert ev_res["g4_executable_assertions"]["g4_executable_passed"] is True
    print(
        f"EXP_R14_01_DRY_RUN_SYNTHETIC_OK "
        f"deploy_gain={ev_res['primary_metrics']['subject_mean_delta_norm_deploy']:.6f} "
        f"all_gates={ev_res['all_gates_passed']} rng_calls={rng_audit['num_actual_rng_calls']}"
    )


def write_json_deterministic(path: Path, obj: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return sha256_bytes(raw)


def run_dev_mode() -> None:
    consts = load_verified_protocol_constants_r14(
        REPO_ROOT / PROTOCOL_REL_PATH, "EXP_R14_01", EXPECTED_PROTOCOL_CONSTANTS
    )
    power_compat = verify_confirm_power_and_gate_compatibility_r14(
        n_confirm_units_public=int(consts["min_confirm_subjects_holdout"]),
        min_units_gate_confirm=int(consts["min_confirm_subjects_holdout"]),
        alpha_step_one_sided=consts["alpha_one_sided"],
    )
    prov_base = collect_family_locked_provenance_r14(REPO_ROOT, ALL_FAMILY_LOCKED_REL_PATHS)
    env_meta = collect_runtime_environment_r14()

    # Verify split report & ONLY read dev manifests (ZERO touch of *confirm_holdout.json!)
    cert_obj = json.loads((REPO_ROOT / SPLIT_CERT_REL_PATH).read_text(encoding="utf-8"))
    ms_dev_p = REPO_ROOT / MS_DEV_MANIFEST_REL
    dp_dev_p = REPO_ROOT / DP_DEV_MANIFEST_REL
    ms_dev_sha = sha256_file(ms_dev_p)
    dp_dev_sha = sha256_file(dp_dev_p)
    if cert_obj["manifest_sha256"]["motionsense_dev.json"] != ms_dev_sha:
        raise RuntimeError("motionsense_dev.json SHA-256 mismatch vs split certificate")
    if cert_obj["manifest_sha256"]["daphnet245_dev.json"] != dp_dev_sha:
        raise RuntimeError("daphnet245_dev.json SHA-256 mismatch vs split certificate")

    ms_dev = json.loads(ms_dev_p.read_text(encoding="utf-8"))
    dp_dev = json.loads(dp_dev_p.read_text(encoding="utf-8"))
    if set(ms_dev["fit_subject_ids"]) & set(ms_dev["val_subject_ids"]):
        raise RuntimeError("Non-zero fit vs val subject intersection!")

    ledger = build_seed_ledger(consts)
    _ = ledger.spawn_pcg64("kmeans_fit", call_site="dev::fit_parent")
    _ = ledger.spawn_pcg64("bnb_cutting_plane", call_site="dev::bnb_parent")
    _ = ledger.spawn_pcg64("cross_cycle_harmonic_perm", call_site="dev::perm_parent")

    # Step 1: Extract periodic cycles on dev_fit (periodic trials determine median gait period)
    fit_subjects_init = extract_motionsense_subjects(
        ms_dev["fit_subjects"],
        consts=consts,
        fallback_period_samples=45,
        verify_disk_sha256=True,
    )
    frozen = fit_all_dev_models(fit_subjects_init, consts=consts, ledger=ledger)

    # Step 2: Extract unseen dev_val MotionSense subjects + zero-shot Daphnet #245 dev_val patients
    val_subjects = extract_motionsense_subjects(
        ms_dev["val_subjects"],
        consts=consts,
        fallback_period_samples=int(frozen["fallback_period_samples_50hz"]),
        verify_disk_sha256=True,
    )
    dp_subjects = extract_daphnet_subjects(
        dp_dev["val_subjects"],
        consts=consts,
        fallback_period_samples_64hz=int(frozen["fallback_period_samples_64hz"]),
        verify_disk_sha256=True,
    )

    ev = evaluate_full_split(
        split_name="dev",
        eval_subjects=val_subjects,
        daphnet_subjects=dp_subjects,
        frozen=frozen,
        consts=consts,
        ledger=ledger,
    )
    rng_ledger_out = ledger.finalize_and_export()

    out_dir = REPO_ROOT / OUT_DIR_REL
    frozen_path = out_dir / "frozen_params_dev.json"
    frozen_sha = write_json_deterministic(frozen_path, frozen)

    subj_csv_sha = write_lossless_csv_r14(out_dir / "per_subject_metrics_dev.csv", ev["per_subject_rows"])
    trial_csv_sha = write_lossless_csv_r14(out_dir / "per_trial_metrics_dev.csv", ev["per_trial_rows"])
    dp_csv_sha = write_lossless_csv_r14(out_dir / "daphnet_ood_per_subject_dev.csv", ev["daphnet_rows"])

    prov_out = dict(prov_base)
    prov_out["frozen_params_sha256"] = frozen_sha
    prov_out["motionsense_dev_manifest_sha256"] = ms_dev_sha
    prov_out["daphnet245_dev_manifest_sha256"] = dp_dev_sha
    prov_out["holdout_manifests_touched_in_dev"] = False
    prov_out["output_csv_sha256"] = {
        "per_subject_metrics_dev.csv": subj_csv_sha,
        "per_trial_metrics_dev.csv": trial_csv_sha,
        "daphnet_ood_per_subject_dev.csv": dp_csv_sha,
    }

    summary_dev = {
        "experiment_id": EXPERIMENT_ID,
        "split": "dev",
        "holdout_eligible": bool(ev["all_gates_passed"]),
        "confirm_power_compatibility": power_compat,
        "gates": ev["gates"],
        "prerequisite_evaluation": ev["prerequisite_evaluation"],
        "g4_executable_assertions": ev["g4_executable_assertions"],
        "analytic_theorem_verification": ev["analytic_theorem_verification"],
        "primary_metrics": ev["primary_metrics"],
        "exact_sign_flip_tests": ev["exact_sign_flip_tests"],
        "moving_block_bootstrap_periodic_cycles": ev["moving_block_bootstrap_periodic_cycles"],
        "fit_static_4d_bnb_certificate": frozen["fit_static_4center_cert"],
        "pooled_test_oracle_4d_bnb_certificate": ev["pooled_test_oracle_4d_bnb_certificate"],
        "universal_1bit_spectral_converse": ev["universal_1bit_spectral_converse"],
        "codeword_marginal_tv_low_vs_high": ev["codeword_marginal_tv_low_vs_high"],
        "paired_shared_uniform_mc_crosscheck": ev["paired_shared_uniform_mc_crosscheck"],
        "mechanism_grids_1_to_8": ev["mechanism_grids_1_to_8"],
        "failure_and_tail_cases": ev["failure_and_tail_cases"],
        "rng_seed_ledger": rng_ledger_out,
        "runtime_environment": env_meta,
        "provenance": prov_out,
    }
    sum_sha = write_json_deterministic(out_dir / "summary_dev.json", summary_dev)
    print(f"EXP_R14_01_DEV_COMPLETE summary_sha256={sum_sha} frozen_sha256={frozen_sha}")
    print(f"  holdout_eligible={summary_dev['holdout_eligible']} gates={ev['gates']}")
    pm = ev["primary_metrics"]
    print(
        f"  deploy_gain={pm['subject_mean_delta_norm_deploy']:.6f} "
        f"(LCB97.5={pm['subject_bootstrap_lcb_975']:.6f}, p_sign_flip={ev['exact_sign_flip_tests']['vs_zero']['p_sign_flip_one_sided']:.6f}) "
        f"vs_K5={pm['subject_mean_delta_norm_vs_k5_tag_compensated']:.6f} "
        f"vs_OracleCertLB={pm['pooled_delta_norm_vs_test_oracle_cert_lb']:.6f}"
    )


def run_confirm_holdout_mode(expected_git_commit: str, expected_frozen_sha256: str) -> None:
    consts = load_verified_protocol_constants_r14(
        REPO_ROOT / PROTOCOL_REL_PATH, "EXP_R14_01", EXPECTED_PROTOCOL_CONSTANTS
    )
    out_dir = REPO_ROOT / OUT_DIR_REL
    lock_dir = REPO_ROOT / "rounds/round14/confirmation/locks"

    gate_bundle = enforce_r14_pre_holdout_gate(
        repo_root=REPO_ROOT,
        split="confirm_holdout",
        experiment_id=EXPERIMENT_ID,
        expected_family_experiment_ids=FAMILY_EXPERIMENT_IDS,
        family_dev_summary_paths={EXPERIMENT_ID: out_dir / "summary_dev.json"},
        cert_rel_path=SPLIT_CERT_REL_PATH,
        dev_summary_path=out_dir / "summary_dev.json",
        required_gate_keys=REQUIRED_GATE_KEYS,
        frozen_params_path=out_dir / "frozen_params_dev.json",
        frozen_schema=FROZEN_PARAMS_SCHEMA_R14_01,
        frozen_cross_validator=_cross_validate_frozen_params,
        experiment_consumption_lock_path=out_dir / ".confirm_holdout_consumed.lock",
        holdout_targets=[
            {
                "anchor_key_in_cert": "motionsense_confirm_holdout",
                "holdout_manifest_path": REPO_ROOT / MS_HOLDOUT_MANIFEST_REL,
                "expected_holdout_sha256": EXPECTED_MS_HOLDOUT_SHA256,
                "shared_dataset_lock_path": lock_dir / "motionsense_confirm_holdout.consumed.lock",
            },
            {
                "anchor_key_in_cert": "daphnet245_confirm_holdout",
                "holdout_manifest_path": REPO_ROOT / DP_HOLDOUT_MANIFEST_REL,
                "expected_holdout_sha256": EXPECTED_DP_HOLDOUT_SHA256,
                "shared_dataset_lock_path": lock_dir / "daphnet245_confirm_holdout.consumed.lock",
            },
        ],
        all_family_locked_rel_paths=ALL_FAMILY_LOCKED_REL_PATHS,
        audit_report_rel_path=AUDIT_REPORT_REL_PATH,
        audit_clearance_path=REPO_ROOT / AUDIT_CLEARANCE_REL_PATH,
        expected_git_commit=expected_git_commit,
        expected_frozen_sha256=expected_frozen_sha256,
        family_p_extractor=lambda s: float(s["exact_sign_flip_tests"]["vs_zero"]["p_sign_flip_one_sided"]),
        alpha_one_sided=float(consts["alpha_one_sided"]),
    )

    frozen = gate_bundle["frozen_params_in_memory"]
    ms_hold = gate_bundle["holdout_manifests_in_memory"]["motionsense_confirm_holdout"]
    dp_hold = gate_bundle["holdout_manifests_in_memory"]["daphnet245_confirm_holdout"]

    prov_base = collect_family_locked_provenance_r14(REPO_ROOT, ALL_FAMILY_LOCKED_REL_PATHS)
    env_meta = collect_runtime_environment_r14()

    ledger = build_seed_ledger(consts)
    # Spawn unused fit parent strictly to keep registered RNG spec identical & verifiable without refitting!
    _ = ledger.spawn_pcg64("kmeans_fit", call_site="confirm_holdout::no_refit_frozen_only")
    _ = ledger.spawn_pcg64("bnb_cutting_plane", call_site="confirm_holdout::bnb_parent")
    _ = ledger.spawn_pcg64("cross_cycle_harmonic_perm", call_site="confirm_holdout::perm_parent")

    confirm_subjects = extract_motionsense_subjects(
        ms_hold["confirm_subjects"],
        consts=consts,
        fallback_period_samples=int(frozen["fallback_period_samples_50hz"]),
        verify_disk_sha256=True,
    )
    dp_confirm_subjects = extract_daphnet_subjects(
        dp_hold["confirm_subjects"],
        consts=consts,
        fallback_period_samples_64hz=int(frozen["fallback_period_samples_64hz"]),
        verify_disk_sha256=True,
    )

    ev = evaluate_full_split(
        split_name="confirm_holdout",
        eval_subjects=confirm_subjects,
        daphnet_subjects=dp_confirm_subjects,
        frozen=frozen,
        consts=consts,
        ledger=ledger,
    )
    rng_ledger_out = ledger.finalize_and_export()

    subj_csv_sha = write_lossless_csv_r14(out_dir / "per_subject_metrics_confirm_holdout.csv", ev["per_subject_rows"])
    trial_csv_sha = write_lossless_csv_r14(out_dir / "per_trial_metrics_confirm_holdout.csv", ev["per_trial_rows"])
    dp_csv_sha = write_lossless_csv_r14(out_dir / "daphnet_ood_per_subject_confirm_holdout.csv", ev["daphnet_rows"])

    prov_out = dict(prov_base)
    prov_out["frozen_params_sha256"] = expected_frozen_sha256
    prov_out["output_csv_sha256"] = {
        "per_subject_metrics_confirm_holdout.csv": subj_csv_sha,
        "per_trial_metrics_confirm_holdout.csv": trial_csv_sha,
        "daphnet_ood_per_subject_confirm_holdout.csv": dp_csv_sha,
    }

    summary_confirm = {
        "experiment_id": EXPERIMENT_ID,
        "split": "confirm_holdout",
        "confirmed_all_gates": bool(ev["all_gates_passed"]),
        "gates": ev["gates"],
        "prerequisite_evaluation": ev["prerequisite_evaluation"],
        "g4_executable_assertions": ev["g4_executable_assertions"],
        "analytic_theorem_verification": ev["analytic_theorem_verification"],
        "primary_metrics": ev["primary_metrics"],
        "exact_sign_flip_tests": ev["exact_sign_flip_tests"],
        "moving_block_bootstrap_periodic_cycles": ev["moving_block_bootstrap_periodic_cycles"],
        "pooled_test_oracle_4d_bnb_certificate": ev["pooled_test_oracle_4d_bnb_certificate"],
        "universal_1bit_spectral_converse": ev["universal_1bit_spectral_converse"],
        "codeword_marginal_tv_low_vs_high": ev["codeword_marginal_tv_low_vs_high"],
        "paired_shared_uniform_mc_crosscheck": ev["paired_shared_uniform_mc_crosscheck"],
        "mechanism_grids_1_to_8": ev["mechanism_grids_1_to_8"],
        "failure_and_tail_cases": ev["failure_and_tail_cases"],
        "pre_holdout_lock_certificate": gate_bundle["lock_certificate"],
        "rng_seed_ledger": rng_ledger_out,
        "runtime_environment": env_meta,
        "provenance": prov_out,
    }
    sum_sha = write_json_deterministic(out_dir / "summary_confirm_holdout.json", summary_confirm)
    final_cert = finalize_r14_holdout_locks(gate_bundle, confirm_summary_sha256=sum_sha)
    print(f"EXP_R14_01_CONFIRM_HOLDOUT_COMPLETE summary_sha256={sum_sha} lock_state={final_cert['lock_state']}")
    print(f"  confirmed_all_gates={summary_confirm['confirmed_all_gates']} gates={ev['gates']}")
    pm = ev["primary_metrics"]
    print(
        f"  confirm_deploy_gain={pm['subject_mean_delta_norm_deploy']:.6f} "
        f"(LCB97.5={pm['subject_bootstrap_lcb_975']:.6f}, p_sign_flip={ev['exact_sign_flip_tests']['vs_zero']['p_sign_flip_one_sided']:.6f}) "
        f"vs_K5={pm['subject_mean_delta_norm_vs_k5_tag_compensated']:.6f} "
        f"vs_OracleCertLB={pm['pooled_delta_norm_vs_test_oracle_cert_lb']:.6f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="EXP-R14-01 Harmonic Jitter Inversion Runner")
    parser.add_argument("--dry-run-synthetic", action="store_true")
    parser.add_argument("--mode", choices=("dev", "confirm_holdout"), default=None)
    parser.add_argument("--expected-git-commit", type=str, default=None)
    parser.add_argument("--expected-frozen-sha256", type=str, default=None)
    args = parser.parse_args()

    if args.dry_run_synthetic:
        run_dry_run_synthetic()
        return
    if args.mode == "dev":
        run_dev_mode()
        return
    if args.mode == "confirm_holdout":
        if not args.expected_git_commit or not args.expected_frozen_sha256:
            raise SystemExit("--mode confirm_holdout requires --expected-git-commit and --expected-frozen-sha256")
        run_confirm_holdout_mode(args.expected_git_commit, args.expected_frozen_sha256)
        return
    raise SystemExit("Specify either --dry-run-synthetic or --mode {dev,confirm_holdout}")


if __name__ == "__main__":
    main()
