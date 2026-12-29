#!/usr/bin/env python3
"""Stage 4 & Stage 5 runner for Round 12 EXP-R12-01 (E1: Continuous Semantic Fact Forgetting & Nested VQ Repair).

Pre-registered zero-DOF evaluation of continuous semantic fact forgetting (`K=2 -> K=4 -> K=8`)
across Regime I (unsupervised standardized continuous representation) and Regime II (task-weighted
continuous representation with frozen `fit`-only L2 logistic scorer `lambda_reg = 1/200` and fact
weight `6/5`), comparing all 7 same-budget methods (`A..G`) across `alpha in {0, 1/2, 1}` on:
  - Primary dataset: `har240_cont` (`UCI HAR #240`, `fit = 6` subjects, `val = 18` subjects,
    `confirm_holdout = 6` completely unseen subjects `100% SEALED_NOT_RUN`);
  - Cross-domain zero-overlap physical-sensor companion: `gasdrift224_cont` (`UCI Gas Sensor Array
    Drift #224`, 128-dim continuous 16-sensor vectors across 36-month chronological batches,
    `fit = batches 1..2`, `val = batches 3..8`, `confirm_holdout = batches 9..10` `SEALED_NOT_RUN`).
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

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.r12_exact_stats import (
    CallLevelSeedLedgerR12,
    collect_runtime_environment_r12,
    collect_watched_file_digests_r12,
    enforce_r12_pre_holdout_gate,
    exact_rational_weighted_signflip_test_r12,
    fraction_to_str,
    sha256_file,
    verify_manifest_descriptor_r12,
    verify_protocol_rational_constants_r12,
    write_lossless_csv_r12,
)
from experiments.exp_r12_01_continuous_fact_forgetting.cont_vq_core import (
    assign_nearest_centroid,
    build_bucket_decoder_bank,
    evaluate_subject_exact,
    exact_one_sided_binomial_sign_test,
    fit_1d_optimal_quantizer,
    fit_multistart_vq,
    fit_standardizer_and_logistic_scorer,
    transform_representations,
)

EXPECTED_CONSTANTS_E1: dict[str, Fraction | int | str] = {
    "fact_weight_lambda": Fraction(6, 5),
    "logistic_l2_reg": Fraction(1, 200),
    "near_optimal_rel_tol": Fraction(1, 100),
    "sesoi_delta_J": Fraction(1, 10),
    "worst_near_opt_min_median_drop": Fraction(1, 20),
    "min_median_J2_gate": Fraction(1, 4),
    "min_pos_retention_drop_gate": Fraction(1, 20),
    "min_nested_distortion_cost_gate": Fraction(1, 20),
    "alpha_bonferroni_one_sided": Fraction(1, 60),
    "vq_num_restarts": 32,
    "vq_max_iter": 300,
    "min_qualifying_subjects_g1": 18,
}

WATCHED_REL_PATHS_E1: tuple[str, ...] = (
    "rounds/round12/protocols/R12_S4_PREREGISTERED_PROTOCOL.md",
    "scripts/prepare_and_verify_r12_datasets.py",
    "experiments/exp_r12_01_continuous_fact_forgetting/cont_vq_core.py",
    "experiments/exp_r12_01_continuous_fact_forgetting/run_exp_r12_01.py",
)

FROZEN_SCHEMA_E1: dict[str, Any] = {
    "type": "dict",
    "required": {
        "experiment_id": {"type": "string", "allowed": ["EXP-R12-01"]},
        "har240_prep": {"type": "dict", "allow_extra_keys": True},
        "gas224_prep": {"type": "dict", "allow_extra_keys": True},
        "har240_models": {"type": "dict", "allow_extra_keys": True},
        "gas224_models": {"type": "dict", "allow_extra_keys": True},
    },
}


def build_seed_spec_e1() -> dict[str, dict[str, Any]]:
    """Register literal PCG64 seeds 0..31 on primary Regime II A_K4 restarts and explicit paired streams (§4.1 & R11-F03)."""
    spec: dict[str, dict[str, Any]] = {}
    for r in range(32):
        prim = f"har_regII_A_K4_r{r:02d}"
        spec[prim] = {
            "seed": r,
            "role": f"primary_har_regimeII_free_vq_K4_restart_{r:02d}",
            "paired_with": None,
        }
        for tag in (
            "har_regII_A_K2",
            "har_regII_A_K8",
            "har_regI_A_K2",
            "har_regI_A_K4",
            "har_regI_A_K8",
            "har_regII_B_split",
            "har_regII_C_res_K4",
            "har_regII_C_res_K8",
            "har_regII_D_low_K4",
            "har_regII_D_high_K4",
            "har_regII_D_low_K8",
            "har_regII_D_high_K8",
            "har_regII_F_perm_K2",
            "har_regII_F_perm_K4",
            "har_regII_F_perm_K8",
            "gas_regII_A_K2",
            "gas_regII_A_K4",
            "gas_regII_A_K8",
            "gas_regII_B_split",
        ):
            spec[f"{tag}_r{r:02d}"] = {
                "seed": r,
                "role": f"matched_pcg64_restart_{r:02d}_for_{tag}",
                "paired_with": prim,
            }
    spec["har_within_subject_label_perm"] = {
        "seed": 120199,
        "role": "within_fit_subject_fact_permutation_control_F",
        "paired_with": None,
    }
    return spec


def load_har240_arrays_from_manifest(manifest_obj: dict[str, Any], split_keys: tuple[str, ...]) -> dict[str, Any]:
    har_dir = REPO_ROOT / "datasets" / "external" / "uci_har_240" / "UCI HAR Dataset"
    x_tr_p = har_dir / "train" / "X_train.txt"
    x_te_p = har_dir / "test" / "X_test.txt"
    if sha256_file(x_tr_p) != manifest_obj["raw_X_train_sha256"]:
        raise RuntimeError("HAR X_train.txt SHA-256 mismatch")
    if sha256_file(x_te_p) != manifest_obj["raw_X_test_sha256"]:
        raise RuntimeError("HAR X_test.txt SHA-256 mismatch")

    x_train_all = np.loadtxt(x_tr_p, dtype=np.float64)
    x_test_all = np.loadtxt(x_te_p, dtype=np.float64)

    out: dict[str, Any] = {}
    for sk in split_keys:
        recs = manifest_obj[sk]
        n = len(recs)
        x_arr = np.empty((n, 561), dtype=np.float64)
        f_arr = np.empty(n, dtype=np.int64)
        subj_arr = np.empty(n, dtype=np.int64)
        r2_flag = np.empty(n, dtype=np.int64)
        for i, r in enumerate(recs):
            src = r["source_partition"]
            ridx = int(r["row_index_0based"])
            x_arr[i] = x_train_all[ridx] if src == "train" else x_test_all[ridx]
            f_arr[i] = int(r["fact_f"])
            subj_arr[i] = int(r["subject_id"])
            r2_flag[i] = int(r["in_r2_hapt_uninfluenced_dev"])
        out[sk] = {"X": x_arr, "F": f_arr, "subject": subj_arr, "r2_flag": r2_flag}
    return out


def load_gas224_arrays_from_manifest(manifest_obj: dict[str, Any], split_keys: tuple[str, ...]) -> dict[str, Any]:
    gas_dir = REPO_ROOT / "datasets" / "external" / "uci_gas_drift_224" / "Dataset"
    batch_cache: dict[int, np.ndarray] = {}
    for b_str, exp_sha in manifest_obj["raw_batch_sha256"].items():
        b_id = int(b_str)
        bp = gas_dir / f"batch{b_id}.dat"
        if sha256_file(bp) != exp_sha:
            raise RuntimeError(f"Gas Drift batch{b_id}.dat SHA-256 mismatch")
        lines = [ln.strip() for ln in bp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        mat = np.zeros((len(lines), 128), dtype=np.float64)
        for idx, ln in enumerate(lines):
            parts = ln.split()
            for tok in parts[1:]:
                f_idx_str, val_str = tok.split(":")
                mat[idx, int(f_idx_str) - 1] = float(val_str)
        batch_cache[b_id] = mat

    out: dict[str, Any] = {}
    for sk in split_keys:
        recs = manifest_obj[sk]
        n = len(recs)
        x_arr = np.empty((n, 128), dtype=np.float64)
        f_arr = np.empty(n, dtype=np.int64)
        unit_arr = np.empty(n, dtype=np.int64)
        for i, r in enumerate(recs):
            b_id = int(r["batch_id"])
            ridx = int(r["row_index_0based"])
            x_arr[i] = batch_cache[b_id][ridx]
            f_arr[i] = int(r["fact_f"])
            unit_arr[i] = b_id
        out[sk] = {"X": x_arr, "F": f_arr, "unit": unit_arr}
    return out


def fit_nested_tree_vq(
    phi_fit: np.ndarray,
    parent_labels_k2: np.ndarray,
    rng_pool_32: list[np.random.Generator],
    max_iter: int = 300,
) -> dict[str, Any]:
    """Method B: Strictly nested binary-split tree VQ (`K=2 -> K=4 -> K=8`), guaranteeing M_2K refines M_K."""
    # Level K=2 -> K=4: split parent bucket 0 into {0, 1} and parent bucket 1 into {2, 3}
    sub_centers_k4: dict[int, np.ndarray] = {}
    labels_k4 = np.empty_like(parent_labels_k2)
    for p_b in (0, 1):
        idx = np.flatnonzero(parent_labels_k2 == p_b)
        if idx.size >= 2:
            # Split using deterministic sub-generators derived from the 32 registered streams
            sub_rngs = [np.random.Generator(np.random.PCG64(int(g.integers(1, 1 << 30)))) for g in rng_pool_32]
            res_sub = fit_multistart_vq(phi_fit[idx], 2, sub_rngs, max_iter=max_iter)
            c2 = res_sub["best"]["centers"]
            sub_l = assign_nearest_centroid(phi_fit[idx], c2)
        else:
            c2 = np.repeat(phi_fit[idx[:1]], 2, axis=0)
            sub_l = np.zeros(idx.size, dtype=np.int64)
        sub_centers_k4[p_b] = c2
        labels_k4[idx] = 2 * p_b + sub_l

    # Level K=4 -> K=8: split each bucket q in 0..3 into {2q, 2q+1}
    sub_centers_k8: dict[int, np.ndarray] = {}
    labels_k8 = np.empty_like(labels_k4)
    for q_b in range(4):
        idx = np.flatnonzero(labels_k4 == q_b)
        if idx.size >= 2:
            sub_rngs = [np.random.Generator(np.random.PCG64(int(g.integers(1, 1 << 30)))) for g in rng_pool_32]
            res_sub = fit_multistart_vq(phi_fit[idx], 2, sub_rngs, max_iter=max_iter)
            c2 = res_sub["best"]["centers"]
            sub_l = assign_nearest_centroid(phi_fit[idx], c2)
        else:
            c2 = np.repeat(phi_fit[idx[:1]], 2, axis=0) if idx.size == 1 else np.zeros((2, phi_fit.shape[1]))
            sub_l = np.zeros(idx.size, dtype=np.int64)
        sub_centers_k8[q_b] = c2
        labels_k8[idx] = 2 * q_b + sub_l

    return {
        "sub_centers_k4": sub_centers_k4,
        "sub_centers_k8": sub_centers_k8,
        "fit_labels_k4": labels_k4,
        "fit_labels_k8": labels_k8,
    }


def encode_nested_tree_vq(
    phi_pts: np.ndarray,
    parent_centers_k2: np.ndarray,
    nested_model: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    m2 = assign_nearest_centroid(phi_pts, parent_centers_k2)
    m4 = np.empty_like(m2)
    for p_b in (0, 1):
        idx = np.flatnonzero(m2 == p_b)
        if idx.size > 0:
            sub_l = assign_nearest_centroid(phi_pts[idx], nested_model["sub_centers_k4"][p_b])
            m4[idx] = 2 * p_b + sub_l
    m8 = np.empty_like(m4)
    for q_b in range(4):
        idx = np.flatnonzero(m4 == q_b)
        if idx.size > 0:
            sub_l = assign_nearest_centroid(phi_pts[idx], nested_model["sub_centers_k8"][q_b])
            m8[idx] = 2 * q_b + sub_l
    return m2, m4, m8


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["dev", "confirm_holdout"], required=True)
    parser.add_argument("--expected-git-commit", default=None)
    parser.add_argument("--expected-frozen-sha256", default=None)
    args = parser.parse_args()

    t0 = time.time()
    protocol_path = REPO_ROOT / "rounds" / "round12" / "protocols" / "R12_S4_PREREGISTERED_PROTOCOL.md"
    verified_consts = verify_protocol_rational_constants_r12(protocol_path, "EXP_R12_01", EXPECTED_CONSTANTS_E1)

    cert_rel = "rounds/round12/audits/R12_split_verification_report.json"
    cert = json.loads((REPO_ROOT / cert_rel).read_text(encoding="utf-8"))
    man_dir = REPO_ROOT / "rounds" / "round12" / "manifests"
    out_dir = REPO_ROOT / "rounds" / "round12" / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)

    dev_summary_path = out_dir / "exp_r12_01_dev_summary.json"
    frozen_params_path = out_dir / "exp_r12_01_frozen_params_dev.json"
    per_subj_csv_path = out_dir / f"exp_r12_01_har240_{args.mode}_per_subject.csv"
    per_gas_csv_path = out_dir / f"exp_r12_01_gas224_{args.mode}_per_batch.csv"

    gate_receipt = enforce_r12_pre_holdout_gate(
        repo_root=REPO_ROOT,
        split=args.mode,
        experiment_id="EXP-R12-01",
        expected_family_experiment_ids=("EXP-R12-01", "EXP-R12-02", "EXP-R12-03"),
        family_dev_summary_paths={
            "EXP-R12-01": out_dir / "exp_r12_01_dev_summary.json",
            "EXP-R12-02": out_dir / "exp_r12_02_dev_summary.json",
            "EXP-R12-03": out_dir / "exp_r12_03_dev_summary.json",
        },
        cert_rel_path=cert_rel,
        dev_summary_path=dev_summary_path,
        required_gate_keys=(
            "G1_min18_subjects_and_median_J2_ge_0p25",
            "G2_strict_nested_monotonicity_and_label_free_test_encoder",
            "G3_exact_sign_test_delta_0p10_bonf_1_over_60",
            "G4_worst_near_opt_ge_0p05_and_perm_null",
            "G5_pos_retention_drop_ge_0p05_and_repair_cost_gt_5pct",
        ),
        frozen_params_path=frozen_params_path,
        frozen_schema=FROZEN_SCHEMA_E1,
        frozen_cross_validator=None,
        dev_provenance_files={
            "har240_cont_dev_sha256": man_dir / "har240_cont_dev.json",
            "gasdrift224_cont_dev_sha256": man_dir / "gasdrift224_cont_dev.json",
            "har240_per_subject_csv_sha256": out_dir / "exp_r12_01_har240_dev_per_subject.csv",
            "gas224_per_batch_csv_sha256": out_dir / "exp_r12_01_gas224_dev_per_batch.csv",
        },
        dev_manifest_cert_keys={
            "har240_cont_dev_sha256": "har240_cont_dev",
            "gasdrift224_cont_dev_sha256": "gasdrift224_cont_dev",
        },
        experiment_consumption_lock_path=out_dir / "exp_r12_01_confirm_holdout.lock",
        holdout_targets=(
            {
                "anchor_key_in_cert": "har240_cont_confirm_holdout",
                "expected_holdout_sha256": cert["pre_anchored_confirm_holdout_sha256"]["har240_cont_confirm_holdout"],
                "shared_dataset_lock_path": out_dir / "shared_dataset_har240_cont_confirm_holdout.lock",
                "holdout_manifest_path": man_dir / "har240_cont_confirm_holdout.json",
            },
            {
                "anchor_key_in_cert": "gasdrift224_cont_confirm_holdout",
                "expected_holdout_sha256": cert["pre_anchored_confirm_holdout_sha256"]["gasdrift224_cont_confirm_holdout"],
                "shared_dataset_lock_path": out_dir / "shared_dataset_gasdrift224_cont_confirm_holdout.lock",
                "holdout_manifest_path": man_dir / "gasdrift224_cont_confirm_holdout.json",
            },
        ),
        watched_rel_paths=WATCHED_REL_PATHS_E1,
        audit_clearance_path=REPO_ROOT / "rounds" / "round12" / "confirmation" / "R12_S5_holdout_clearance_EXP_R12_01.json",
        expected_git_commit=args.expected_git_commit,
        expected_frozen_sha256=args.expected_frozen_sha256,
        family_p_extractor=lambda obj: float(obj["holm_primary_p_one_sided"]),
        alpha_one_sided=0.05 / 1.0,  # Note family threshold at rank 1 of m=3 is 0.05/3 = 1/60!
    )

    har_dev_man = json.loads((man_dir / "har240_cont_dev.json").read_text(encoding="utf-8"))
    gas_dev_man = json.loads((man_dir / "gasdrift224_cont_dev.json").read_text(encoding="utf-8"))
    verify_manifest_descriptor_r12(
        har_dev_man,
        {
            "dataset_id": "DS-EXT-UCI-HAR-240",
            "manifest_role": "dev",
            "n_fit_subjects": 6,
            "n_val_subjects": 18,
            "n_fit": int(cert["datasets"]["har240_cont"]["n_fit"]),
            "n_val": int(cert["datasets"]["har240_cont"]["n_val"]),
        },
        dataset_label="har240_cont_dev",
        split_list_count_keys={"fit": "n_fit", "val": "n_val"},
    )
    verify_manifest_descriptor_r12(
        gas_dev_man,
        {
            "dataset_id": "DS-EXT-UCI-GAS-DRIFT-224",
            "manifest_role": "dev",
            "n_fit_batches": 2,
            "n_val_batches": 6,
            "n_fit": int(cert["datasets"]["gasdrift224_cont"]["n_fit"]),
            "n_val": int(cert["datasets"]["gasdrift224_cont"]["n_val"]),
        },
        dataset_label="gasdrift224_cont_dev",
        split_list_count_keys={"fit": "n_fit", "val": "n_val"},
    )

    if args.mode == "dev":
        har_data = load_har240_arrays_from_manifest(har_dev_man, ("fit", "val"))
        gas_data = load_gas224_arrays_from_manifest(gas_dev_man, ("fit", "val"))
        eval_key = "val"
    else:
        har_fit = load_har240_arrays_from_manifest(har_dev_man, ("fit",))["fit"]
        har_hold_man = json.loads((man_dir / "har240_cont_confirm_holdout.json").read_text(encoding="utf-8"))
        har_hold = load_har240_arrays_from_manifest(har_hold_man, ("confirm_holdout",))["confirm_holdout"]
        har_data = {"fit": har_fit, "confirm_holdout": har_hold}

        gas_fit = load_gas224_arrays_from_manifest(gas_dev_man, ("fit",))["fit"]
        gas_hold_man = json.loads((man_dir / "gasdrift224_cont_confirm_holdout.json").read_text(encoding="utf-8"))
        gas_hold = load_gas224_arrays_from_manifest(gas_hold_man, ("confirm_holdout",))["confirm_holdout"]
        gas_data = {"fit": gas_fit, "confirm_holdout": gas_hold}
        eval_key = "confirm_holdout"

    seed_ledger = CallLevelSeedLedgerR12(build_seed_spec_e1())

    def spawn_32(prefix: str) -> list[np.random.Generator]:
        return [seed_ledger.spawn_pcg64(f"{prefix}_r{r:02d}") for r in range(32)]

    # Fit standardizer + logistic scorer strictly on `fit`
    har_prep = fit_standardizer_and_logistic_scorer(
        har_data["fit"]["X"], har_data["fit"]["F"], lambda_reg_q=Fraction(1, 200)
    )
    har_tr_fit = transform_representations(har_data["fit"]["X"], har_prep, fact_weight_q=Fraction(6, 5))
    har_tr_eval = transform_representations(har_data[eval_key]["X"], har_prep, fact_weight_q=Fraction(6, 5))

    # Regime I VQ (A: K=2, 4, 8)
    reg1_k2 = fit_multistart_vq(har_tr_fit["phi_I"], 2, spawn_32("har_regI_A_K2"), max_iter=300, near_opt_tol=0.01)
    reg1_k4 = fit_multistart_vq(har_tr_fit["phi_I"], 4, spawn_32("har_regI_A_K4"), max_iter=300, near_opt_tol=0.01)
    reg1_k8 = fit_multistart_vq(har_tr_fit["phi_I"], 8, spawn_32("har_regI_A_K8"), max_iter=300, near_opt_tol=0.01)

    # Regime II VQ:
    # Method A (Free Euclidean VQ, K=2, 4, 8)
    reg2_a_k2 = fit_multistart_vq(har_tr_fit["phi_II"], 2, spawn_32("har_regII_A_K2"), max_iter=300, near_opt_tol=0.01)
    reg2_a_k4 = fit_multistart_vq(har_tr_fit["phi_II"], 4, spawn_32("har_regII_A_K4"), max_iter=300, near_opt_tol=0.01)
    reg2_a_k8 = fit_multistart_vq(har_tr_fit["phi_II"], 8, spawn_32("har_regII_A_K8"), max_iter=300, near_opt_tol=0.01)

    # Method B (Tree-structured top-down nested VQ from optimal K=2 parent)
    reg2_b_nested = fit_nested_tree_vq(
        har_tr_fit["phi_II"],
        reg2_a_k2["best"]["fit_labels"],
        spawn_32("har_regII_B_split"),
        max_iter=300,
    )

    # Method C (Retain K=2 parent bit, quantize residual phi_II - mu_{M2} with K/2 centroids)
    c_parent_centers = reg2_a_k2["best"]["centers"]
    c_parent_fit_m2 = reg2_a_k2["best"]["fit_labels"]
    res_fit_phi = har_tr_fit["phi_II"] - c_parent_centers[c_parent_fit_m2]
    reg2_c_res2 = fit_multistart_vq(res_fit_phi, 2, spawn_32("har_regII_C_res_K4"), max_iter=300)
    reg2_c_res4 = fit_multistart_vq(res_fit_phi, 4, spawn_32("har_regII_C_res_K8"), max_iter=300)

    # Method D (Partition first by frozen semantic score s(X) >= 1/2, then K/2 centroids in each half)
    s_fit = har_tr_fit["scores"]
    low_idx = np.flatnonzero(s_fit < 0.5)
    high_idx = np.flatnonzero(s_fit >= 0.5)
    if low_idx.size < 4 or high_idx.size < 4:
        raise RuntimeError(f"Insufficient samples in score<0.5 ({low_idx.size}) or >=0.5 ({high_idx.size})")
    d_low_k4 = fit_multistart_vq(har_tr_fit["phi_II"][low_idx], 2, spawn_32("har_regII_D_low_K4"), max_iter=300)
    d_high_k4 = fit_multistart_vq(har_tr_fit["phi_II"][high_idx], 2, spawn_32("har_regII_D_high_K4"), max_iter=300)
    d_low_k8 = fit_multistart_vq(har_tr_fit["phi_II"][low_idx], 4, spawn_32("har_regII_D_low_K8"), max_iter=300)
    d_high_k8 = fit_multistart_vq(har_tr_fit["phi_II"][high_idx], 4, spawn_32("har_regII_D_high_K8"), max_iter=300)

    # Method E (1D K-level optimal scalar quantization on frozen semantic score s(X) alone)
    e_1d_c2 = fit_1d_optimal_quantizer(s_fit, 2)
    e_1d_c4 = fit_1d_optimal_quantizer(s_fit, 4)
    e_1d_c8 = fit_1d_optimal_quantizer(s_fit, 8)

    # Method F (Within-fit-subject permuted fact label control)
    rng_perm = seed_ledger.spawn_pcg64("har_within_subject_label_perm")
    f_fit_perm = har_data["fit"]["F"].copy()
    for s_id in sorted(set(har_data["fit"]["subject"].tolist())):
        s_mask = np.flatnonzero(har_data["fit"]["subject"] == s_id)
        f_fit_perm[s_mask] = f_fit_perm[s_mask][rng_perm.permutation(s_mask.size)]
    har_prep_perm = fit_standardizer_and_logistic_scorer(
        har_data["fit"]["X"], f_fit_perm, lambda_reg_q=Fraction(1, 200)
    )
    har_tr_fit_perm = transform_representations(har_data["fit"]["X"], har_prep_perm, fact_weight_q=Fraction(6, 5))
    har_tr_eval_perm = transform_representations(har_data[eval_key]["X"], har_prep_perm, fact_weight_q=Fraction(6, 5))
    f_perm_k2 = fit_multistart_vq(har_tr_fit_perm["phi_II"], 2, spawn_32("har_regII_F_perm_K2"), max_iter=300)
    f_perm_k4 = fit_multistart_vq(har_tr_fit_perm["phi_II"], 4, spawn_32("har_regII_F_perm_K4"), max_iter=300)
    f_perm_k8 = fit_multistart_vq(har_tr_fit_perm["phi_II"], 8, spawn_32("har_regII_F_perm_K8"), max_iter=300)

    # Companion Gas Sensor Array Drift #224 (`E1` cross-domain continuous sensor check!)
    gas_prep = fit_standardizer_and_logistic_scorer(
        gas_data["fit"]["X"], gas_data["fit"]["F"], lambda_reg_q=Fraction(1, 200)
    )
    gas_tr_fit = transform_representations(gas_data["fit"]["X"], gas_prep, fact_weight_q=Fraction(6, 5))
    gas_tr_eval = transform_representations(gas_data[eval_key]["X"], gas_prep, fact_weight_q=Fraction(6, 5))
    gas_a_k2 = fit_multistart_vq(gas_tr_fit["phi_II"], 2, spawn_32("gas_regII_A_K2"), max_iter=300, near_opt_tol=0.01)
    gas_a_k4 = fit_multistart_vq(gas_tr_fit["phi_II"], 4, spawn_32("gas_regII_A_K4"), max_iter=300, near_opt_tol=0.01)
    gas_a_k8 = fit_multistart_vq(gas_tr_fit["phi_II"], 8, spawn_32("gas_regII_A_K8"), max_iter=300, near_opt_tol=0.01)
    gas_b_nested = fit_nested_tree_vq(
        gas_tr_fit["phi_II"],
        gas_a_k2["best"]["fit_labels"],
        spawn_32("gas_regII_B_split"),
        max_iter=300,
    )

    rng_receipt = seed_ledger.finalize_and_export()

    # Build encoder + decoder-bank dictionary for all HAR methods & Ks
    log_b = float(har_prep["logistic_b"])
    log_w = np.asarray(har_prep["logistic_w"], dtype=np.float64)
    phi2_fit = har_tr_fit["phi_II"]
    xstd_fit = har_tr_fit["x_std"]
    ffit = har_data["fit"]["F"]

    phi2_eval = har_tr_eval["phi_II"]
    s_eval = har_tr_eval["scores"]
    feval = har_data[eval_key]["F"]
    seval = har_data[eval_key]["subject"]
    r2_eval_flag = har_data[eval_key]["r2_flag"]

    # Helper to encode D (score split at 1/2)
    def enc_d_k2(sc: np.ndarray) -> np.ndarray:
        return (sc >= 0.5).astype(np.int64)

    def enc_d_sub(phi_p: np.ndarray, sc: np.ndarray, low_c: np.ndarray, high_c: np.ndarray, half_k: int) -> np.ndarray:
        out = np.empty(phi_p.shape[0], dtype=np.int64)
        ml = sc < 0.5
        mh = ~ml
        if np.any(ml):
            out[ml] = assign_nearest_centroid(phi_p[ml], low_c)
        if np.any(mh):
            out[mh] = half_k + assign_nearest_centroid(phi_p[mh], high_c)
        return out

    # Encode all methods on HAR fit & eval
    b_eval_m2, b_eval_m4, b_eval_m8 = encode_nested_tree_vq(phi2_eval, c_parent_centers, reg2_b_nested)

    c_eval_m2 = assign_nearest_centroid(phi2_eval, c_parent_centers)
    res_eval_phi = phi2_eval - c_parent_centers[c_eval_m2]
    c_eval_m4 = 2 * c_eval_m2 + assign_nearest_centroid(res_eval_phi, reg2_c_res2["best"]["centers"])
    c_fit_m4 = 2 * c_parent_fit_m2 + reg2_c_res2["best"]["fit_labels"]
    c_eval_m8 = 4 * c_eval_m2 + assign_nearest_centroid(res_eval_phi, reg2_c_res4["best"]["centers"])
    c_fit_m8 = 4 * c_parent_fit_m2 + reg2_c_res4["best"]["fit_labels"]

    d_fit_m2 = enc_d_k2(s_fit)
    d_eval_m2 = enc_d_k2(s_eval)
    d_fit_m4 = enc_d_sub(phi2_fit, s_fit, d_low_k4["best"]["centers"], d_high_k4["best"]["centers"], 2)
    d_eval_m4 = enc_d_sub(phi2_eval, s_eval, d_low_k4["best"]["centers"], d_high_k4["best"]["centers"], 2)
    d_fit_m8 = enc_d_sub(phi2_fit, s_fit, d_low_k8["best"]["centers"], d_high_k8["best"]["centers"], 4)
    d_eval_m8 = enc_d_sub(phi2_eval, s_eval, d_low_k8["best"]["centers"], d_high_k8["best"]["centers"], 4)

    e_fit_m2 = assign_nearest_centroid(s_fit[:, None], e_1d_c2[:, None])
    e_eval_m2 = assign_nearest_centroid(s_eval[:, None], e_1d_c2[:, None])
    e_fit_m4 = assign_nearest_centroid(s_fit[:, None], e_1d_c4[:, None])
    e_eval_m4 = assign_nearest_centroid(s_eval[:, None], e_1d_c4[:, None])
    e_fit_m8 = assign_nearest_centroid(s_fit[:, None], e_1d_c8[:, None])
    e_eval_m8 = assign_nearest_centroid(s_eval[:, None], e_1d_c8[:, None])

    method_specs: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, int, float, np.ndarray]] = {
        "RegI_A_K2": (har_tr_fit["phi_I"], har_tr_eval["phi_I"], reg1_k2["best"]["fit_labels"], 2, log_b, log_w),
        "RegI_A_K4": (har_tr_fit["phi_I"], har_tr_eval["phi_I"], reg1_k4["best"]["fit_labels"], 4, log_b, log_w),
        "RegI_A_K8": (har_tr_fit["phi_I"], har_tr_eval["phi_I"], reg1_k8["best"]["fit_labels"], 8, log_b, log_w),
        "A_free_K2": (phi2_fit, phi2_eval, reg2_a_k2["best"]["fit_labels"], 2, log_b, log_w),
        "A_free_K4": (phi2_fit, phi2_eval, reg2_a_k4["best"]["fit_labels"], 4, log_b, log_w),
        "A_free_K8": (phi2_fit, phi2_eval, reg2_a_k8["best"]["fit_labels"], 8, log_b, log_w),
        "B_nested_K2": (phi2_fit, phi2_eval, reg2_a_k2["best"]["fit_labels"], 2, log_b, log_w),
        "B_nested_K4": (phi2_fit, phi2_eval, reg2_b_nested["fit_labels_k4"], 4, log_b, log_w),
        "B_nested_K8": (phi2_fit, phi2_eval, reg2_b_nested["fit_labels_k8"], 8, log_b, log_w),
        "C_res_K4": (phi2_fit, phi2_eval, c_fit_m4, 4, log_b, log_w),
        "C_res_K8": (phi2_fit, phi2_eval, c_fit_m8, 8, log_b, log_w),
        "D_split_K2": (phi2_fit, phi2_eval, d_fit_m2, 2, log_b, log_w),
        "D_split_K4": (phi2_fit, phi2_eval, d_fit_m4, 4, log_b, log_w),
        "D_split_K8": (phi2_fit, phi2_eval, d_fit_m8, 8, log_b, log_w),
        "E_1d_K2": (phi2_fit, phi2_eval, e_fit_m2, 2, log_b, log_w),
        "E_1d_K4": (phi2_fit, phi2_eval, e_fit_m4, 4, log_b, log_w),
        "E_1d_K8": (phi2_fit, phi2_eval, e_fit_m8, 8, log_b, log_w),
        "F_perm_K2": (
            har_tr_fit_perm["phi_II"],
            har_tr_eval_perm["phi_II"],
            f_perm_k2["best"]["fit_labels"],
            2,
            float(har_prep_perm["logistic_b"]),
            np.asarray(har_prep_perm["logistic_w"], dtype=np.float64),
        ),
        "F_perm_K4": (
            har_tr_fit_perm["phi_II"],
            har_tr_eval_perm["phi_II"],
            f_perm_k4["best"]["fit_labels"],
            4,
            float(har_prep_perm["logistic_b"]),
            np.asarray(har_prep_perm["logistic_w"], dtype=np.float64),
        ),
        "F_perm_K8": (
            har_tr_fit_perm["phi_II"],
            har_tr_eval_perm["phi_II"],
            f_perm_k8["best"]["fit_labels"],
            8,
            float(har_prep_perm["logistic_b"]),
            np.asarray(har_prep_perm["logistic_w"], dtype=np.float64),
        ),
        "G_drop_K4": (phi2_fit, phi2_eval, reg2_a_k2["best"]["fit_labels"], 2, log_b, log_w),
        "G_drop_K8": (phi2_fit, phi2_eval, reg2_a_k2["best"]["fit_labels"], 2, log_b, log_w),
    }

    eval_labels_map: dict[str, np.ndarray] = {
        "RegI_A_K2": assign_nearest_centroid(har_tr_eval["phi_I"], reg1_k2["best"]["centers"]),
        "RegI_A_K4": assign_nearest_centroid(har_tr_eval["phi_I"], reg1_k4["best"]["centers"]),
        "RegI_A_K8": assign_nearest_centroid(har_tr_eval["phi_I"], reg1_k8["best"]["centers"]),
        "A_free_K2": assign_nearest_centroid(phi2_eval, reg2_a_k2["best"]["centers"]),
        "A_free_K4": assign_nearest_centroid(phi2_eval, reg2_a_k4["best"]["centers"]),
        "A_free_K8": assign_nearest_centroid(phi2_eval, reg2_a_k8["best"]["centers"]),
        "B_nested_K2": b_eval_m2,
        "B_nested_K4": b_eval_m4,
        "B_nested_K8": b_eval_m8,
        "C_res_K4": c_eval_m4,
        "C_res_K8": c_eval_m8,
        "D_split_K2": d_eval_m2,
        "D_split_K4": d_eval_m4,
        "D_split_K8": d_eval_m8,
        "E_1d_K2": e_eval_m2,
        "E_1d_K4": e_eval_m4,
        "E_1d_K8": e_eval_m8,
        "F_perm_K2": assign_nearest_centroid(har_tr_eval_perm["phi_II"], f_perm_k2["best"]["centers"]),
        "F_perm_K4": assign_nearest_centroid(har_tr_eval_perm["phi_II"], f_perm_k4["best"]["centers"]),
        "F_perm_K8": assign_nearest_centroid(har_tr_eval_perm["phi_II"], f_perm_k8["best"]["centers"]),
        "G_drop_K4": assign_nearest_centroid(phi2_eval, reg2_a_k2["best"]["centers"]),
        "G_drop_K8": assign_nearest_centroid(phi2_eval, reg2_a_k2["best"]["centers"]),
    }

    banks: dict[str, dict[str, Any]] = {}
    for m_key, (p_fit, _, m_fit_lbl, kb, lb_b, lw_w) in method_specs.items():
        x_f = har_tr_fit_perm["x_std"] if m_key.startswith("F_perm") else xstd_fit
        f_f = f_fit_perm if m_key.startswith("F_perm") else ffit
        banks[m_key] = build_bucket_decoder_bank(p_fit, x_f, f_f, m_fit_lbl, kb, lb_b, lw_w)

    eval_subjects = sorted(set(seval.tolist()))
    per_subj_rows: list[dict[str, Any]] = []
    subj_results_by_method: dict[str, list[dict[str, Any]]] = {k: [] for k in method_specs}

    delta_q_list: list[Fraction] = []
    delta_r2_unseen_q: list[Fraction] = []
    j2_reg2_list: list[float] = []
    gamma_k4_list: list[float] = []
    cost_b_k4_alpha0: list[float] = []
    cost_b_k4_alpha1: list[float] = []
    cost_c_k4_alpha1: list[float] = []
    cost_d_k4_alpha1: list[float] = []
    cost_e_k4_alpha1: list[float] = []
    cost_g_k4_alpha1: list[float] = []
    pos_keep_drop_alpha1: list[float] = []
    pos_keep_drop_alpha0: list[float] = []
    perm_delta_list: list[float] = []
    nested_mono_violations = 0

    for s_id in eval_subjects:
        s_idx = np.flatnonzero(seval == s_id)
        r2_seen = int(r2_eval_flag[s_idx[0]])
        s_eval_dict: dict[str, dict[str, Any]] = {}
        for m_key, (_, p_ev, _, _, _, _) in method_specs.items():
            res_s = evaluate_subject_exact(p_ev[s_idx], feval[s_idx], eval_labels_map[m_key][s_idx], banks[m_key])
            s_eval_dict[m_key] = res_s
            subj_results_by_method[m_key].append(res_s)

        j2_q = s_eval_dict["A_free_K2"]["J_exact_q"]
        j4_q = s_eval_dict["A_free_K4"]["J_exact_q"]
        j8_q = s_eval_dict["A_free_K8"]["J_exact_q"]
        del_q = j2_q - j4_q
        delta_q_list.append(del_q)
        if r2_seen == 0:
            delta_r2_unseen_q.append(del_q)

        j2_reg2_list.append(float(j2_q))
        jb2 = s_eval_dict["B_nested_K2"]["J_float"]
        jb4 = s_eval_dict["B_nested_K4"]["J_float"]
        jb8 = s_eval_dict["B_nested_K8"]["J_float"]
        if jb4 < jb2 - 1e-8 or jb8 < jb4 - 1e-8:
            nested_mono_violations += 1

        gamma_i = jb4 - float(j4_q)
        gamma_k4_list.append(gamma_i)

        d4_free_a0 = s_eval_dict["A_free_K4"]["distortion_by_alpha"]["0"]
        d4_nest_a0 = s_eval_dict["B_nested_K4"]["distortion_by_alpha"]["0"]
        d4_free_a1 = s_eval_dict["A_free_K4"]["distortion_by_alpha"]["1"]
        d4_nest_a1 = s_eval_dict["B_nested_K4"]["distortion_by_alpha"]["1"]

        cost_b_a0 = (d4_nest_a0 - d4_free_a0) / d4_free_a0
        cost_b_a1 = (d4_nest_a1 - d4_free_a1) / d4_free_a1
        cost_c_a1 = (s_eval_dict["C_res_K4"]["distortion_by_alpha"]["1"] - d4_free_a1) / d4_free_a1
        cost_d_a1 = (s_eval_dict["D_split_K4"]["distortion_by_alpha"]["1"] - d4_free_a1) / d4_free_a1
        cost_e_a1 = (s_eval_dict["E_1d_K4"]["distortion_by_alpha"]["1"] - d4_free_a1) / d4_free_a1
        cost_g_a1 = (s_eval_dict["G_drop_K4"]["distortion_by_alpha"]["1"] - d4_free_a1) / d4_free_a1

        cost_b_k4_alpha0.append(cost_b_a0)
        cost_b_k4_alpha1.append(cost_b_a1)
        cost_c_k4_alpha1.append(cost_c_a1)
        cost_d_k4_alpha1.append(cost_d_a1)
        cost_e_k4_alpha1.append(cost_e_a1)
        cost_g_k4_alpha1.append(cost_g_a1)

        pk_drop_a1 = (
            s_eval_dict["A_free_K2"]["scorer_positive_retention_by_alpha"]["1"]
            - s_eval_dict["A_free_K4"]["scorer_positive_retention_by_alpha"]["1"]
        )
        pk_drop_a0 = (
            s_eval_dict["A_free_K2"]["scorer_positive_retention_by_alpha"]["0"]
            - s_eval_dict["A_free_K4"]["scorer_positive_retention_by_alpha"]["0"]
        )
        pos_keep_drop_alpha1.append(pk_drop_a1)
        pos_keep_drop_alpha0.append(pk_drop_a0)

        perm_del = float(s_eval_dict["F_perm_K2"]["J_exact_q"] - s_eval_dict["F_perm_K4"]["J_exact_q"])
        perm_delta_list.append(perm_del)

        per_subj_rows.append(
            {
                "subject_id": int(s_id),
                "in_r2_hapt_uninfluenced_dev": r2_seen,
                "n_windows": int(s_eval_dict["A_free_K2"]["n_windows"]),
                "n_pos_downstairs": int(s_eval_dict["A_free_K2"]["n_pos"]),
                "pi_exact_str": s_eval_dict["A_free_K2"]["pi_exact_str"],
                "pi_float": s_eval_dict["A_free_K2"]["pi_float"],
                "RegI_J2": s_eval_dict["RegI_A_K2"]["J_float"],
                "RegI_J4": s_eval_dict["RegI_A_K4"]["J_float"],
                "RegI_J8": s_eval_dict["RegI_A_K8"]["J_float"],
                "RegII_A_J2_exact_str": s_eval_dict["A_free_K2"]["J_exact_str"],
                "RegII_A_J4_exact_str": s_eval_dict["A_free_K4"]["J_exact_str"],
                "RegII_A_J8_exact_str": s_eval_dict["A_free_K8"]["J_exact_str"],
                "RegII_A_J2": float(j2_q),
                "RegII_A_J4": float(j4_q),
                "RegII_A_J8": float(j8_q),
                "Delta_J2_minus_J4_exact_str": fraction_to_str(del_q),
                "Delta_J2_minus_J4": float(del_q),
                "B_nested_J4": jb4,
                "B_nested_J8": jb8,
                "Gamma_nested_minus_free_K4": gamma_i,
                "C_res_J4": s_eval_dict["C_res_K4"]["J_float"],
                "D_split_J4": s_eval_dict["D_split_K4"]["J_float"],
                "E_1d_J4": s_eval_dict["E_1d_K4"]["J_float"],
                "F_perm_Delta_J2_minus_J4": perm_del,
                "D_A_K2_alpha1": s_eval_dict["A_free_K2"]["distortion_by_alpha"]["1"],
                "D_A_K4_alpha1": d4_free_a1,
                "D_A_K8_alpha1": s_eval_dict["A_free_K8"]["distortion_by_alpha"]["1"],
                "D_B_nested_K4_alpha1": d4_nest_a1,
                "Cost_B_nested_K4_alpha0": cost_b_a0,
                "Cost_B_nested_K4_alpha1": cost_b_a1,
                "Cost_C_res_K4_alpha1": cost_c_a1,
                "Cost_D_split_K4_alpha1": cost_d_a1,
                "Cost_E_1d_K4_alpha1": cost_e_a1,
                "Cost_G_drop_K4_alpha1": cost_g_a1,
                "pos_keep_A_K2_alpha1": s_eval_dict["A_free_K2"]["scorer_positive_retention_by_alpha"]["1"],
                "pos_keep_A_K4_alpha1": s_eval_dict["A_free_K4"]["scorer_positive_retention_by_alpha"]["1"],
                "pos_keep_drop_alpha1": pk_drop_a1,
                "fnr_A_K2_alpha1": s_eval_dict["A_free_K2"]["scorer_false_negative_rate_by_alpha"]["1"],
                "fnr_A_K4_alpha1": s_eval_dict["A_free_K4"]["scorer_false_negative_rate_by_alpha"]["1"],
                "paired_label_keep_A_K2": s_eval_dict["A_free_K2"]["paired_bucket_label_retention"],
                "paired_label_keep_A_K4": s_eval_dict["A_free_K4"]["paired_bucket_label_retention"],
                "bucket_cal_bias_A_K2": s_eval_dict["A_free_K2"]["train_test_bucket_posterior_bias"],
                "bucket_cal_bias_A_K4": s_eval_dict["A_free_K4"]["train_test_bucket_posterior_bias"],
            }
        )

    # Worst-case near-optimal combination across A_2 x A_4 (`E1.3 & G4`)
    near_k2_j: list[np.ndarray] = []
    for run2 in reg2_a_k2["near_optimal_runs"]:
        b2 = build_bucket_decoder_bank(phi2_fit, xstd_fit, ffit, run2["fit_labels"], 2, log_b, log_w)
        m2_ev = assign_nearest_centroid(phi2_eval, run2["centers"])
        near_k2_j.append(
            np.array(
                [
                    evaluate_subject_exact(phi2_eval[seval == sid], feval[seval == sid], m2_ev[seval == sid], b2)["J_float"]
                    for sid in eval_subjects
                ],
                dtype=np.float64,
            )
        )
    near_k4_j: list[np.ndarray] = []
    for run4 in reg2_a_k4["near_optimal_runs"]:
        b4 = build_bucket_decoder_bank(phi2_fit, xstd_fit, ffit, run4["fit_labels"], 4, log_b, log_w)
        m4_ev = assign_nearest_centroid(phi2_eval, run4["centers"])
        near_k4_j.append(
            np.array(
                [
                    evaluate_subject_exact(phi2_eval[seval == sid], feval[seval == sid], m4_ev[seval == sid], b4)["J_float"]
                    for sid in eval_subjects
                ],
                dtype=np.float64,
            )
        )

    worst_near_opt_median = float("inf")
    for j2_vec in near_k2_j:
        for j4_vec in near_k4_j:
            med_pair = float(np.median(j2_vec - j4_vec))
            if med_pair < worst_near_opt_median:
                worst_near_opt_median = med_pair

    # Evaluate companion Gas Drift #224 per chronological batch
    g_log_b = float(gas_prep["logistic_b"])
    g_log_w = np.asarray(gas_prep["logistic_w"], dtype=np.float64)
    g_bank_a2 = build_bucket_decoder_bank(
        gas_tr_fit["phi_II"], gas_tr_fit["x_std"], gas_data["fit"]["F"], gas_a_k2["best"]["fit_labels"], 2, g_log_b, g_log_w
    )
    g_bank_a4 = build_bucket_decoder_bank(
        gas_tr_fit["phi_II"], gas_tr_fit["x_std"], gas_data["fit"]["F"], gas_a_k4["best"]["fit_labels"], 4, g_log_b, g_log_w
    )
    g_bank_a8 = build_bucket_decoder_bank(
        gas_tr_fit["phi_II"], gas_tr_fit["x_std"], gas_data["fit"]["F"], gas_a_k8["best"]["fit_labels"], 8, g_log_b, g_log_w
    )
    g_bank_b4 = build_bucket_decoder_bank(
        gas_tr_fit["phi_II"], gas_tr_fit["x_std"], gas_data["fit"]["F"], gas_b_nested["fit_labels_k4"], 4, g_log_b, g_log_w
    )
    gm2_ev = assign_nearest_centroid(gas_tr_eval["phi_II"], gas_a_k2["best"]["centers"])
    gm4_ev = assign_nearest_centroid(gas_tr_eval["phi_II"], gas_a_k4["best"]["centers"])
    gm8_ev = assign_nearest_centroid(gas_tr_eval["phi_II"], gas_a_k8["best"]["centers"])
    _, gb4_ev, _ = encode_nested_tree_vq(gas_tr_eval["phi_II"], gas_a_k2["best"]["centers"], gas_b_nested)

    gas_rows: list[dict[str, Any]] = []
    for b_id in sorted(set(gas_data[eval_key]["unit"].tolist())):
        b_idx = np.flatnonzero(gas_data[eval_key]["unit"] == b_id)
        r_a2 = evaluate_subject_exact(gas_tr_eval["phi_II"][b_idx], gas_data[eval_key]["F"][b_idx], gm2_ev[b_idx], g_bank_a2)
        r_a4 = evaluate_subject_exact(gas_tr_eval["phi_II"][b_idx], gas_data[eval_key]["F"][b_idx], gm4_ev[b_idx], g_bank_a4)
        r_a8 = evaluate_subject_exact(gas_tr_eval["phi_II"][b_idx], gas_data[eval_key]["F"][b_idx], gm8_ev[b_idx], g_bank_a8)
        r_b4 = evaluate_subject_exact(gas_tr_eval["phi_II"][b_idx], gas_data[eval_key]["F"][b_idx], gb4_ev[b_idx], g_bank_b4)
        gas_rows.append(
            {
                "batch_id": int(b_id),
                "n_samples": int(r_a2["n_windows"]),
                "n_pos_ammonia": int(r_a2["n_pos"]),
                "pi_float": r_a2["pi_float"],
                "RegII_A_J2": r_a2["J_float"],
                "RegII_A_J4": r_a4["J_float"],
                "RegII_A_J8": r_a8["J_float"],
                "Delta_J2_minus_J4": float(r_a2["J_exact_q"] - r_a4["J_exact_q"]),
                "B_nested_J4": r_b4["J_float"],
                "Cost_B_nested_K4_alpha1": (
                    r_b4["distortion_by_alpha"]["1"] - r_a4["distortion_by_alpha"]["1"]
                ) / r_a4["distortion_by_alpha"]["1"],
            }
        )

    csv_har_sha = write_lossless_csv_r12(per_subj_csv_path, per_subj_rows)
    csv_gas_sha = write_lossless_csv_r12(per_gas_csv_path, gas_rows)

    # Exact primary statistical tests (`E1.5 G3`: exact one-sided sign test on Delta_i - 1/10 <= 1/60,
    # PLUS exact rational weighted sign-flip test for completeness)
    sign_test_0p10 = exact_one_sided_binomial_sign_test(delta_q_list, Fraction(1, 10))
    sign_test_0p00 = exact_one_sided_binomial_sign_test(delta_q_list, Fraction(0, 1))
    weighted_sf_0p10 = exact_rational_weighted_signflip_test_r12(
        delta_q_list, delta_q=Fraction(1, 10), scale_factor=10000, cap=None, forbid_capping=True
    )

    delta_floats = [float(q) for q in delta_q_list]
    median_j2 = float(np.median(j2_reg2_list))
    median_delta = float(np.median(delta_floats))
    median_perm_delta = float(np.median(perm_delta_list))
    median_pos_drop_a1 = float(np.median(pos_keep_drop_alpha1))

    # Best non-forgetting same-budget repair at K=4 (among B_nested, C_res, D_split, E_1d, G_drop whose median J4 >= median J2 - 0.05)
    candidate_repairs = {
        "B_nested_K4": (
            float(np.median([r["B_nested_J4"] for r in per_subj_rows])),
            float(np.median(cost_b_k4_alpha1)),
        ),
        "C_res_K4": (
            float(np.median([r["C_res_J4"] for r in per_subj_rows])),
            float(np.median(cost_c_k4_alpha1)),
        ),
        "D_split_K4": (
            float(np.median([r["D_split_J4"] for r in per_subj_rows])),
            float(np.median(cost_d_k4_alpha1)),
        ),
        "E_1d_K4": (
            float(np.median([r["E_1d_J4"] for r in per_subj_rows])),
            float(np.median(cost_e_k4_alpha1)),
        ),
        "G_drop_K4": (
            median_j2,
            float(np.median(cost_g_k4_alpha1)),
        ),
    }
    non_forgetting_repairs = {
        k: v for k, v in candidate_repairs.items() if v[0] >= median_j2 - 1e-8
    }
    best_repair_name, (_, best_repair_median_cost) = min(
        non_forgetting_repairs.items(), key=lambda kv: kv[1][1]
    )

    g1_pass = bool(len(eval_subjects) >= 18 and median_j2 >= 0.25)
    g2_pass = bool(nested_mono_violations == 0)
    g3_pass = bool(
        Fraction(
            int(sign_test_0p10["p_sign_exact_str"].split("/")[0]),
            int(sign_test_0p10["p_sign_exact_str"].split("/")[1]),
        )
        <= Fraction(1, 60)
        and median_delta >= 0.10
    )
    g4_pass = bool(worst_near_opt_median >= 0.05 and abs(median_perm_delta) < 0.05)
    g5_pass = bool(median_pos_drop_a1 >= 0.05 and best_repair_median_cost > 0.05)
    all_gates = bool(g1_pass and g2_pass and g3_pass and g4_pass and g5_pass)

    if not g1_pass and median_j2 < 0.25:
        verdict = "UNDETERMINED_K2_DID_NOT_CAPTURE_FACT"
    elif all_gates:
        verdict = "FLAGSHIP_CONTINUOUS_FORGETTING_WITH_NONTRIVIAL_REPAIR_PRICE"
    elif g1_pass and g2_pass and g3_pass and g4_pass and best_repair_median_cost <= 0.05:
        verdict = "SHORT_THEORY_MECHANISM_CHEAP_NESTED_REPAIR"
    else:
        verdict = "STOP_CONTINUOUS_FORGETTING_MAINLINE"

    if args.mode == "dev":
        frozen_payload = {
            "experiment_id": "EXP-R12-01",
            "har240_prep": har_prep,
            "gas224_prep": gas_prep,
            "har240_models": {
                "reg2_A_K2_best_mse": reg2_a_k2["best_fit_mse"],
                "reg2_A_K4_best_mse": reg2_a_k4["best_fit_mse"],
                "reg2_A_K8_best_mse": reg2_a_k8["best_fit_mse"],
                "num_near_opt_K2": reg2_a_k2["num_near_optimal"],
                "num_near_opt_K4": reg2_a_k4["num_near_optimal"],
                "num_near_opt_K8": reg2_a_k8["num_near_optimal"],
            },
            "gas224_models": {
                "reg2_A_K2_best_mse": gas_a_k2["best_fit_mse"],
                "reg2_A_K4_best_mse": gas_a_k4["best_fit_mse"],
                "reg2_A_K8_best_mse": gas_a_k8["best_fit_mse"],
            },
        }
        frozen_params_path.write_text(json.dumps(frozen_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        frozen_sha = sha256_file(frozen_params_path)
    else:
        frozen_sha = sha256_file(frozen_params_path)

    watched_digests = collect_watched_file_digests_r12(
        REPO_ROOT, [cert_rel, "experiments/r12_exact_stats.py"] + list(WATCHED_REL_PATHS_E1)
    )

    summary_obj = {
        "experiment_id": "EXP-R12-01",
        "mode": args.mode,
        "gate_receipt": gate_receipt,
        "protocol_constants_verified": verified_consts,
        "runtime_environment": collect_runtime_environment_r12(),
        "elapsed_seconds": round(time.time() - t0, 3),
        "gpu_hours_used": 0.0,
        "holm_primary_p_one_sided": float(sign_test_0p10["p_sign_one_sided_float"]),
        "gates": {
            "G1_min18_subjects_and_median_J2_ge_0p25": g1_pass,
            "G2_strict_nested_monotonicity_and_label_free_test_encoder": g2_pass,
            "G3_exact_sign_test_delta_0p10_bonf_1_over_60": g3_pass,
            "G4_worst_near_opt_ge_0p05_and_perm_null": g4_pass,
            "G5_pos_retention_drop_ge_0p05_and_repair_cost_gt_5pct": g5_pass,
        },
        "holdout_eligible": bool(all_gates and (float(sign_test_0p10["p_sign_one_sided_float"]) < (1.0 / 60.0))),
        "pre_registered_verdict": verdict,
        "har240_primary_eval": {
            "n_eval_subjects": len(eval_subjects),
            "fit_overall_prevalence": float(np.mean(ffit)),
            "eval_overall_prevalence": float(np.mean(feval)),
            "regime_I_unsupervised_medians": {
                "median_J2": float(np.median([r["RegI_J2"] for r in per_subj_rows])),
                "median_J4": float(np.median([r["RegI_J4"] for r in per_subj_rows])),
                "median_J8": float(np.median([r["RegI_J8"] for r in per_subj_rows])),
                "median_Delta_J2_minus_J4": float(
                    np.median([r["RegI_J2"] - r["RegI_J4"] for r in per_subj_rows])
                ),
            },
            "regime_II_task_weighted_medians": {
                "median_A_J2": median_j2,
                "median_A_J4": float(np.median([r["RegII_A_J4"] for r in per_subj_rows])),
                "median_A_J8": float(np.median([r["RegII_A_J8"] for r in per_subj_rows])),
                "median_Delta_J2_minus_J4": median_delta,
                "mean_Delta_J2_minus_J4": float(np.mean(delta_floats)),
                "iqr25_Delta": float(np.quantile(delta_floats, 0.25)),
                "iqr75_Delta": float(np.quantile(delta_floats, 0.75)),
                "r2_completely_unseen_9subjects_median_Delta": (
                    float(np.median([float(q) for q in delta_r2_unseen_q])) if delta_r2_unseen_q else None
                ),
                "median_Gamma_nested_minus_free_K4": float(np.median(gamma_k4_list)),
                "worst_near_optimal_A2xA4_median_Delta": worst_near_opt_median,
                "num_near_optimal_A_K2_of_32": reg2_a_k2["num_near_optimal"],
                "num_near_optimal_A_K4_of_32": reg2_a_k4["num_near_optimal"],
                "num_near_optimal_A_K8_of_32": reg2_a_k8["num_near_optimal"],
                "permuted_label_control_F_median_Delta": median_perm_delta,
                "median_scorer_pos_retention_A_K2_alpha1": float(
                    np.median([r["pos_keep_A_K2_alpha1"] for r in per_subj_rows])
                ),
                "median_scorer_pos_retention_A_K4_alpha1": float(
                    np.median([r["pos_keep_A_K4_alpha1"] for r in per_subj_rows])
                ),
                "median_pos_retention_drop_alpha1": median_pos_drop_a1,
                "median_pos_retention_drop_alpha0": float(np.median(pos_keep_drop_alpha0)),
                "nested_monotonicity_violations": nested_mono_violations,
            },
            "same_budget_repairs_K4_summary": {
                k: {"median_J4": v[0], "median_rel_distortion_cost_alpha1": v[1]}
                for k, v in candidate_repairs.items()
            },
            "best_non_forgetting_repair_K4": {
                "method": best_repair_name,
                "median_rel_distortion_cost_alpha1": best_repair_median_cost,
                "B_nested_median_rel_distortion_cost_alpha0": float(np.median(cost_b_k4_alpha0)),
                "B_nested_median_rel_distortion_cost_alpha1": float(np.median(cost_b_k4_alpha1)),
            },
            "exact_sign_test_vs_sesoi_0p10": sign_test_0p10,
            "exact_sign_test_vs_zero": sign_test_0p00,
            "exact_weighted_signflip_vs_sesoi_0p10": weighted_sf_0p10,
        },
        "gasdrift224_companion_eval": {
            "n_eval_batches": len(gas_rows),
            "median_A_J2": float(np.median([r["RegII_A_J2"] for r in gas_rows])),
            "median_A_J4": float(np.median([r["RegII_A_J4"] for r in gas_rows])),
            "median_A_J8": float(np.median([r["RegII_A_J8"] for r in gas_rows])),
            "median_Delta_J2_minus_J4": float(np.median([r["Delta_J2_minus_J4"] for r in gas_rows])),
            "median_B_nested_J4": float(np.median([r["B_nested_J4"] for r in gas_rows])),
            "median_Cost_B_nested_K4_alpha1": float(np.median([r["Cost_B_nested_K4_alpha1"] for r in gas_rows])),
        },
        "seed_ledger_call_trace": {
            "num_registered_endpoints": rng_receipt["num_registered_endpoints"],
            "num_actual_rng_calls": rng_receipt["num_actual_rng_calls"],
            "zero_unregistered_reuse": rng_receipt["zero_unregistered_reuse"],
        },
        "provenance": {
            "split_certificate_sha256": sha256_file(REPO_ROOT / cert_rel),
            "frozen_params_sha256": frozen_sha,
            "har240_cont_dev_sha256": sha256_file(man_dir / "har240_cont_dev.json"),
            "gasdrift224_cont_dev_sha256": sha256_file(man_dir / "gasdrift224_cont_dev.json"),
            "har240_per_subject_csv_sha256": csv_har_sha,
            "gas224_per_batch_csv_sha256": csv_gas_sha,
            "watched_source_sha256": watched_digests,
        },
    }

    out_summary_p = out_dir / f"exp_r12_01_{args.mode}_summary.json"
    out_summary_p.write_text(json.dumps(summary_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[EXP-R12-01] Completed mode={args.mode} verdict={verdict} median_Delta={median_delta:.4f}")


if __name__ == "__main__":
    main()
