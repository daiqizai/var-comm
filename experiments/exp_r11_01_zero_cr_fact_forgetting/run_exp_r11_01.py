#!/usr/bin/env python3
"""Stage 4 & Locked Stage 5 Runner for Round 11 EXP-R11-01:
Finite-Bucket Zero-Common-Randomness Output Distribution Preservation (`0-TV`) Induces
Critical-Fact Fidelity Collapse (`1 -> 2` Bits), Cured by Shared Randomness or Shannon Coupling.

Strictly implements `rounds/round11/protocols/R11_S4_PREREGISTERED_PROTOCOL.md` Section 3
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

from experiments.exp_r11_01_zero_cr_fact_forgetting.rdp_exact_core import (
    atom_sf,
    deploy_frozen_zero_cr_partition,
    solve_exact_oneshot_shared_randomness_lp,
    solve_exact_shannon_rdp_coupling,
    solve_exact_unconstrained_no_perception,
    solve_exact_zero_cr_partitions,
)
from experiments.r11_exact_stats import (
    enforce_r11_pre_holdout_gate,
    exact_rational_argmin_r11,
    exact_weighted_signflip_test_r11,
    sha256_file,
    validate_frozen_schema_r11,
    verify_manifest_descriptor_r11,
    verify_seed_ledger_r11,
    write_lossless_csv_r11,
)

EXPERIMENT_ID = "EXP-R11-01"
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

LAMBDA_Q = Fraction(6, 5)
NEAR_OPT_TOL_Q = Fraction(5, 1000)
TARGET_EXCEEDANCE_Q = Fraction(15, 100)

EXPECTED_ARABIC_DEV_DESC = {
    "dataset_id": "DS-EXT-UCI-SPOKEN-ARABIC-195",
    "manifest_role": "dev",
    "split_seed": 1101195,
    "detail_digits_fixed": [0, 1, 2, 3],
    "n_fit_cal_speakers": 32,
    "n_val_speakers": 34,
    "n_fit_cal": 1280,
    "n_val": 1360,
}
EXPECTED_ARABIC_HOLD_DESC = {
    "dataset_id": "DS-EXT-UCI-SPOKEN-ARABIC-195",
    "manifest_role": "confirm_holdout",
    "detail_digits_fixed": [0, 1, 2, 3],
    "n_confirm_holdout_speakers": 22,
    "n_confirm_holdout": 880,
}
EXPECTED_BIKE_DEV_DESC = {
    "dataset_id": "DS-EXT-UCI-BIKE-SHARING-275",
    "manifest_role": "dev",
    "guard_band_min_calendar_days": 8,
    "guard_band_min_hours": 192,
    "n_fit_cal_days": 248,
    "n_val_days": 201,
    "n_fit_cal": 992,
    "n_val": 804,
}
EXPECTED_BIKE_HOLD_DESC = {
    "dataset_id": "DS-EXT-UCI-BIKE-SHARING-275",
    "manifest_role": "confirm_holdout",
    "guard_band_min_calendar_days": 8,
    "n_confirm_holdout_days": 54,
    "n_confirm_holdout": 216,
}

REGISTERED_SEEDS_DEV = {
    "arabic_boot_dev": 110101,
    "arabic_mc_dev": 110102,
    "bike_boot_dev": 110103,
    "bike_mc_dev": 110104,
}
REGISTERED_SEEDS_HOLDOUT = {
    "arabic_boot_holdout": 110105,
    "arabic_mc_holdout": 110106,
    "bike_boot_holdout": 110107,
    "bike_mc_holdout": 110108,
}

DATASET_FROZEN_SUBSCHEMA: dict[str, Any] = {
    "type": "dict",
    "required": {
        "threshold_85_int": {"type": "int", "int_range": (1, 1000000)},
        "fit_cal_exceedance_rate": {"type": "number", "min_val": 0.01, "max_val": 0.49},
        "fit_cal_counts_8": {"type": "array", "shape": (8,), "dtype": "int", "int_range": (0, 100000)},
        "fit_cal_probs_8": {"type": "array", "shape": (8,), "row_simplex": True},
        "frozen_K2_partition": {"type": "list", "min_len": 1, "elem": {"type": "array", "dtype": "int", "int_range": (0, 7)}},
        "frozen_K4_partition": {"type": "list", "min_len": 1, "elem": {"type": "array", "dtype": "int", "int_range": (0, 7)}},
        "frozen_K4_lock_partition": {"type": "list", "min_len": 1, "elem": {"type": "array", "dtype": "int", "int_range": (0, 7)}},
    },
}

FROZEN_SCHEMA_R11_01: dict[str, Any] = {
    "type": "dict",
    "required": {
        "experiment_id": {"type": "string", "allowed": [EXPERIMENT_ID]},
        "lambda_num": {"type": "int", "int_range": (6, 6)},
        "lambda_den": {"type": "int", "int_range": (5, 5)},
        "spoken_arabic195_rdp": DATASET_FROZEN_SUBSCHEMA,
        "bikesharing275_rdp": DATASET_FROZEN_SUBSCHEMA,
    },
}


def _cross_validate_frozen_r11_01(obj: Any) -> None:
    for ds_key, exp_n in (("spoken_arabic195_rdp", 1280), ("bikesharing275_rdp", 992)):
        sub = obj[ds_key]
        cnts = [int(x) for x in sub["fit_cal_counts_8"]]
        if sum(cnts) != exp_n:
            raise RuntimeError(f"Frozen cross-check failed on {ds_key}: sum(counts_8)={sum(cnts)} != {exp_n}")
        for pk in ("frozen_K2_partition", "frozen_K4_partition", "frozen_K4_lock_partition"):
            flat = [int(u) for b in sub[pk] for u in b]
            if sorted(flat) != list(range(8)):
                raise RuntimeError(f"Frozen partition {ds_key}.{pk} is not a valid partition of 0..7: {flat}")


def select_exact_85th_threshold(values: Sequence[int]) -> tuple[int, Fraction]:
    """Deterministically select unique integer threshold `u` on `fit_cal` minimizing `(|Pr(v > u) - 0.15|, u)`."""
    n = len(values)
    if n <= 0:
        raise ValueError("Empty fit_cal values")
    uniq = sorted(set(int(v) for v in values))
    best_u, _ = exact_rational_argmin_r11(
        uniq,
        lambda u: abs(Fraction(sum(1 for v in values if int(v) > u), n) - TARGET_EXCEEDANCE_Q),
        lambda u: (u,),
    )
    rate_q = Fraction(sum(1 for v in values if int(v) > best_u), n)
    return int(best_u), rate_q


def build_counts_8(records: Sequence[Mapping[str, Any]], val_key: str, f_key: str, thresh_int: int) -> list[int]:
    counts = [0] * 8
    for r in records:
        s_bit = 1 if int(r[val_key]) > int(thresh_int) else 0
        f_val = int(r[f_key])
        if not (0 <= f_val < 4):
            raise ValueError(f"Invalid detail state {f_val}")
        counts[s_bit * 4 + f_val] += 1
    return counts


def evaluate_dataset_track(
    *,
    dataset_name: str,
    eval_records: Sequence[Mapping[str, Any]],
    val_key: str,
    f_key: str,
    cluster_key: str,
    frozen_ds: Mapping[str, Any],
    boot_seed: int,
    mc_seed: int,
    n_boot: int = 2000,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    thresh = int(frozen_ds["threshold_85_int"])
    fit_counts_8 = [int(c) for c in frozen_ds["fit_cal_counts_8"]]
    eval_counts_8 = build_counts_8(eval_records, val_key, f_key, thresh)
    n_eval = sum(eval_counts_8)
    eval_pos = sum(eval_counts_8[4:8])

    # Track A: Finite-Population Exact Mechanism Test on unshuffled `eval_counts_8`
    exact_unshuf = solve_exact_zero_cr_partitions(eval_counts_8, LAMBDA_Q, NEAR_OPT_TOL_Q)
    sr2 = solve_exact_oneshot_shared_randomness_lp(eval_counts_8, LAMBDA_Q, 2)
    sr4 = solve_exact_oneshot_shared_randomness_lp(eval_counts_8, LAMBDA_Q, 4)
    nop2 = solve_exact_unconstrained_no_perception(eval_counts_8, LAMBDA_Q, 2)
    nop4 = solve_exact_unconstrained_no_perception(eval_counts_8, LAMBDA_Q, 4)
    sh1 = solve_exact_shannon_rdp_coupling(eval_counts_8, LAMBDA_Q, 1.0)
    sh2 = solve_exact_shannon_rdp_coupling(eval_counts_8, LAMBDA_Q, 2.0)

    # Diagnostic-only independent marginal product counts (scaled by n_eval -> exact integer `n_s * n_f`, zero rounding!)
    # Note: evaluating `counts_indep_scaled[s*4+f] = n_S[s] * n_F[f]` (sum = n_eval^2) preserves exact product probabilities in Q!
    n_s = [sum(eval_counts_8[0:4]), sum(eval_counts_8[4:8])]
    n_f = [eval_counts_8[f] + eval_counts_8[4 + f] for f in range(4)]
    indep_scaled_counts = [n_s[s] * n_f[f] for s in range(2) for f in range(4)]
    diag_indep = solve_exact_zero_cr_partitions(indep_scaled_counts, LAMBDA_Q, NEAR_OPT_TOL_Q)

    # Group eval records by cluster (`speaker_id` or `week_cluster_id`)
    clusters_sorted = sorted({str(r[cluster_key]) for r in eval_records})
    cluster_counts_map: dict[str, list[int]] = {cid: [0] * 8 for cid in clusters_sorted}
    for r in eval_records:
        cid = str(r[cluster_key])
        sb = 1 if int(r[val_key]) > thresh else 0
        fv = int(r[f_key])
        cluster_counts_map[cid][sb * 4 + fv] += 1
    cluster_mat = np.array([cluster_counts_map[cid] for cid in clusters_sorted], dtype=np.int64)
    n_clusters = len(clusters_sorted)

    # Leave-one-cluster-out sensitivity on Track A `T_fact_pp`
    loco_tfact_pp: list[float] = []
    tot_vec = cluster_mat.sum(axis=0)
    for c_idx in range(n_clusters):
        rem_counts = [int(x) for x in (tot_vec - cluster_mat[c_idx]).tolist()]
        loco_res = solve_exact_zero_cr_partitions(rem_counts, LAMBDA_Q, NEAR_OPT_TOL_Q)
        loco_tfact_pp.append(float(loco_res["summary_metrics"]["T_fact_pp"]))

    # Cluster-level bootstrap (B = 2,000, re-running full 2,795 exact rational partition search each draw!)
    rng_boot = np.random.Generator(np.random.PCG64(int(boot_seed)))
    boot_tfact_pp = np.empty(n_boot, dtype=np.float64)
    boot_deploy_diff_pp = np.empty(n_boot, dtype=np.float64)

    part_k2 = [[int(u) for u in b] for b in frozen_ds["frozen_K2_partition"]]
    part_k4 = [[int(u) for u in b] for b in frozen_ds["frozen_K4_partition"]]
    part_k4_lock = [[int(u) for u in b] for b in frozen_ds["frozen_K4_lock_partition"]]

    dep_k2 = deploy_frozen_zero_cr_partition(part_k2, fit_counts_8, eval_counts_8, LAMBDA_Q)
    dep_k4 = deploy_frozen_zero_cr_partition(part_k4, fit_counts_8, eval_counts_8, LAMBDA_Q)
    dep_k4_lock = deploy_frozen_zero_cr_partition(part_k4_lock, fit_counts_8, eval_counts_8, LAMBDA_Q)

    atom_es_k2 = np.asarray(dep_k2["per_atom_es_float"], dtype=np.float64)
    atom_es_k4 = np.asarray(dep_k4["per_atom_es_float"], dtype=np.float64)
    atom_dt_k2 = np.asarray(dep_k2["per_atom_dtot_float"], dtype=np.float64)
    atom_dt_k4 = np.asarray(dep_k4["per_atom_dtot_float"], dtype=np.float64)
    atom_es_diff = atom_es_k4 - atom_es_k2

    # Per-cluster exact conditional-expectation deployed fact-error degradation
    cluster_sizes = cluster_mat.sum(axis=1).astype(np.float64)
    cluster_deploy_diff = (cluster_mat @ atom_es_diff) / cluster_sizes

    for b_idx in range(n_boot):
        idx_draw = rng_boot.integers(0, n_clusters, size=n_clusters)
        b_counts = [int(x) for x in cluster_mat[idx_draw].sum(axis=0).tolist()]
        b_res = solve_exact_zero_cr_partitions(b_counts, LAMBDA_Q, NEAR_OPT_TOL_Q)
        boot_tfact_pp[b_idx] = float(b_res["summary_metrics"]["T_fact_pp"])
        b_tot = float(sum(b_counts))
        boot_deploy_diff_pp[b_idx] = 100.0 * float(np.dot(b_counts, atom_es_diff) / b_tot)

    # Uncapped exact weighted sign-flip test on independent clusters (`delta = 0.05` = +5.0 pp margin, plus `delta = 0.0`)
    sf_delta05 = exact_weighted_signflip_test_r11(
        cluster_deploy_diff, delta=0.05, scale_factor=10000, cap=None, forbid_capping=True
    )
    sf_delta00 = exact_weighted_signflip_test_r11(
        cluster_deploy_diff, delta=0.0, scale_factor=10000, cap=None, forbid_capping=True
    )

    # Build lossless per-sample CSV rows (including both exact analytic conditional loss and deterministic private-seed draw!)
    rng_mc = np.random.Generator(np.random.PCG64(int(mc_seed)))

    def build_bucket_cdf(part: Sequence[Sequence[int]]) -> tuple[dict[int, int], list[tuple[list[int], np.ndarray]]]:
        a2b: dict[int, int] = {}
        b_info: list[tuple[list[int], np.ndarray]] = []
        for bi, blk in enumerate(part):
            bl = [int(u) for u in blk]
            for u in bl:
                a2b[u] = bi
            fc = np.array([float(fit_counts_8[u]) for u in bl], dtype=np.float64)
            probs = (fc / fc.sum()) if fc.sum() > 0 else np.full(len(bl), 1.0 / len(bl))
            b_info.append((bl, np.cumsum(probs)))
        return a2b, b_info

    a2b_k2, binfo_k2 = build_bucket_cdf(part_k2)
    a2b_k4, binfo_k4 = build_bucket_cdf(part_k4)
    csv_rows: list[dict[str, Any]] = []
    id_key = "utterance_id" if "utterance_id" in eval_records[0] else "record_id"

    for rec in eval_records:
        raw_v = int(rec[val_key])
        s_true = 1 if raw_v > thresh else 0
        f_true = int(rec[f_key])
        atom = s_true * 4 + f_true

        u2 = float(rng_mc.random())
        bl2, cdf2 = binfo_k2[a2b_k2[atom]]
        hat2 = bl2[min(len(bl2) - 1, int(np.searchsorted(cdf2, u2, side="right")))]
        s_hat2, f_hat2 = atom_sf(hat2)

        u4 = float(rng_mc.random())
        bl4, cdf4 = binfo_k4[a2b_k4[atom]]
        hat4 = bl4[min(len(bl4) - 1, int(np.searchsorted(cdf4, u4, side="right")))]
        s_hat4, f_hat4 = atom_sf(hat4)

        csv_rows.append(
            {
                "dataset": dataset_name,
                "sample_id": str(rec[id_key]),
                "cluster_id": str(rec[cluster_key]),
                "raw_physical_value": raw_v,
                "threshold_85_frozen": thresh,
                "s_true": s_true,
                "f_true": f_true,
                "atom_index": atom,
                "exact_deploy_es_K2": float(atom_es_k2[atom]),
                "exact_deploy_es_K4": float(atom_es_k4[atom]),
                "exact_deploy_es_diff_K4_minus_K2": float(atom_es_diff[atom]),
                "exact_deploy_dtot_K2": float(atom_dt_k2[atom]),
                "exact_deploy_dtot_K4": float(atom_dt_k4[atom]),
                "mc_s_hat_K2": int(s_hat2),
                "mc_f_hat_K2": int(f_hat2),
                "mc_s_hat_K4": int(s_hat4),
                "mc_f_hat_K4": int(f_hat4),
                "mc_fact_err_K2": int(s_hat2 != s_true),
                "mc_fact_err_K4": int(s_hat4 != s_true),
            }
        )

    sr_deg_pp = 100.0 * (float(sr4["e_s_max_opt_float"]) - float(sr2["e_s_min_opt_float"]))
    nop_deg_pp = 100.0 * (float(nop4["e_s_float"]) - float(nop2["e_s_float"]))
    shannon_deg_pp = 100.0 * (float(sh2["e_s_float"]) - float(sh1["e_s_float"]))

    # Measure empirical S-F correlation strength max_f |P(S=1 | F=f) - P(S=1)|
    p_s1 = float(eval_pos) / float(n_eval)
    max_cond_dev = 0.0
    for fv in range(4):
        nf_v = eval_counts_8[fv] + eval_counts_8[4 + fv]
        if nf_v > 0:
            p_s1_given_f = float(eval_counts_8[4 + fv]) / float(nf_v)
            max_cond_dev = max(max_cond_dev, abs(p_s1_given_f - p_s1))

    summary = {
        "n_eval_samples": n_eval,
        "n_eval_clusters": n_clusters,
        "eval_counts_8": eval_counts_8,
        "eval_exceedance_rate": p_s1,
        "max_conditional_fact_prob_deviation_d": max_cond_dev,
        "track_A_finite_population_unshuffled": {
            "K2": {k: v for k, v in exact_unshuf["K2"].items() if not k.endswith("_q")},
            "K4": {k: v for k, v in exact_unshuf["K4"].items() if not k.endswith("_q")},
            "summary_metrics": exact_unshuf["summary_metrics"],
            "loco_min_T_fact_pp": float(min(loco_tfact_pp)),
            "loco_max_T_fact_pp": float(max(loco_tfact_pp)),
            "cluster_bootstrap_2000": {
                "T_fact_p05_one_sided_lcb_pp": float(np.quantile(boot_tfact_pp, 0.05)),
                "T_fact_ci95_pp": [
                    float(np.quantile(boot_tfact_pp, 0.025)),
                    float(np.quantile(boot_tfact_pp, 0.975)),
                ],
                "prop_boot_T_fact_gt_0": float(np.mean(boot_tfact_pp > 0.0)),
            },
        },
        "track_A_ablations": {
            "C5_oneshot_shared_randomness_K2": sr2,
            "C5_oneshot_shared_randomness_K4": sr4,
            "C5_shared_randomness_fact_deg_pp": sr_deg_pp,
            "C6_unconstrained_no_perception_K2": nop2,
            "C6_unconstrained_no_perception_K4": nop4,
            "C6_no_perception_fact_deg_pp": nop_deg_pp,
            "C7_shannon_rdp_R1": sh1,
            "C7_shannon_rdp_R2": sh2,
            "C7_shannon_fact_deg_pp": shannon_deg_pp,
            "diagnostic_only_marginal_product_T_fact_pp": float(diag_indep["summary_metrics"]["T_fact_pp"]),
            "diagnostic_only_marginal_product_T_lock": float(diag_indep["summary_metrics"]["T_lock"]),
        },
        "track_B_deployable_frozen_generalization": {
            "K2_deployed": dep_k2,
            "K4_deployed": dep_k4,
            "K4_fact_locked_deployed": dep_k4_lock,
            "deploy_fact_err_increase_pp": 100.0 * (float(dep_k4["e_s_float"]) - float(dep_k2["e_s_float"])),
            "deploy_recall_drop_pp": 100.0 * (float(dep_k2["recall_float"]) - float(dep_k4["recall_float"])),
            "deploy_total_distortion_change": float(dep_k4["d_tot_float"]) - float(dep_k2["d_tot_float"]),
            "mc_realized_fact_err_K2": float(np.mean([r["mc_fact_err_K2"] for r in csv_rows])),
            "mc_realized_fact_err_K4": float(np.mean([r["mc_fact_err_K4"] for r in csv_rows])),
            "cluster_bootstrap_2000_deploy_diff_ci95_pp": [
                float(np.quantile(boot_deploy_diff_pp, 0.025)),
                float(np.quantile(boot_deploy_diff_pp, 0.975)),
            ],
            "signflip_cluster_delta_0p05": sf_delta05,
            "signflip_cluster_delta_0p00": sf_delta00,
        },
    }
    return summary, csv_rows


def run_theoretical_three_regime_benchmark() -> dict[str, Any]:
    counts = [85, 85, 85, 85, 15, 15, 15, 15]
    zcr = solve_exact_zero_cr_partitions(counts, LAMBDA_Q, NEAR_OPT_TOL_Q)
    sr2 = solve_exact_oneshot_shared_randomness_lp(counts, LAMBDA_Q, 2)
    sr4 = solve_exact_oneshot_shared_randomness_lp(counts, LAMBDA_Q, 4)
    sh1 = solve_exact_shannon_rdp_coupling(counts, LAMBDA_Q, 1.0)
    sh2 = solve_exact_shannon_rdp_coupling(counts, LAMBDA_Q, 2.0)
    sr_jump = abs(float(sr4["e_s_max_opt_float"]) - float(sr2["e_s_min_opt_float"]))
    passed = bool(
        abs(zcr["summary_metrics"]["T_fact_pp"] - 25.5) < 1e-12
        and abs(zcr["summary_metrics"]["T_recall_drop_pp"] - 85.0) < 1e-12
        and abs(zcr["summary_metrics"]["T_lock"] - 0.019) < 1e-12
        and sr_jump <= 1e-9
        and float(sh2["e_s_float"]) < float(sh1["e_s_float"])
    )
    return {
        "passed": passed,
        "zero_cr_T_fact_pp": zcr["summary_metrics"]["T_fact_pp"],
        "zero_cr_T_recall_drop_pp": zcr["summary_metrics"]["T_recall_drop_pp"],
        "zero_cr_T_lock": zcr["summary_metrics"]["T_lock"],
        "shared_randomness_K2_es": sr2["e_s_min_opt_float"],
        "shared_randomness_K4_es": sr4["e_s_max_opt_float"],
        "shared_randomness_abs_jump": sr_jump,
        "shannon_R1_es": sh1["e_s_float"],
        "shannon_R2_es": sh2["e_s_float"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Round 11 EXP-R11-01 (dev or locked confirm_holdout)")
    parser.add_argument("--mode", choices=["dev", "confirm_holdout"], required=True)
    parser.add_argument("--expected-git-commit", default=None)
    parser.add_argument("--expected-frozen-sha256", default=None)
    parser.add_argument("--expected-arabic-holdout-sha256", default=None)
    parser.add_argument("--expected-bike-holdout-sha256", default=None)
    args = parser.parse_args()

    t0 = time.time()
    out_dir = REPO_ROOT / "rounds" / "round11" / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    frozen_path = out_dir / "exp_r11_01_frozen_params_dev.json"
    dev_summary_path = out_dir / "exp_r11_01_dev_summary.json"
    sib_summary_path = out_dir / "exp_r11_02_dev_summary.json"
    arabic_dev_path = REPO_ROOT / "rounds" / "round11" / "manifests" / "spoken_arabic195_rdp_dev.json"
    bike_dev_path = REPO_ROOT / "rounds" / "round11" / "manifests" / "bikesharing275_rdp_dev.json"

    if args.mode == "dev":
        used_seeds = {
            "arabic_boot_dev": 110101,
            "arabic_mc_dev": 110102,
            "bike_boot_dev": 110103,
            "bike_mc_dev": 110104,
        }
        verified_seeds = verify_seed_ledger_r11(REGISTERED_SEEDS_DEV, used_seeds)

        arabic_dev = json.loads(arabic_dev_path.read_text(encoding="utf-8"))
        bike_dev = json.loads(bike_dev_path.read_text(encoding="utf-8"))
        verify_manifest_descriptor_r11(
            arabic_dev,
            EXPECTED_ARABIC_DEV_DESC,
            dataset_label="spoken_arabic195_rdp_dev",
            split_list_count_keys={"fit_cal": "n_fit_cal", "val": "n_val"},
        )
        verify_manifest_descriptor_r11(
            bike_dev,
            EXPECTED_BIKE_DEV_DESC,
            dataset_label="bikesharing275_rdp_dev",
            split_list_count_keys={"fit_cal": "n_fit_cal", "val": "n_val"},
        )

        # Freeze thresholds & canonical optimal codebooks strictly on `fit_cal`
        th_ar, rate_ar_q = select_exact_85th_threshold([int(r["frame_length"]) for r in arabic_dev["fit_cal"]])
        fc_ar_8 = build_counts_8(arabic_dev["fit_cal"], "frame_length", "digit_f", th_ar)
        opt_fc_ar = solve_exact_zero_cr_partitions(fc_ar_8, LAMBDA_Q, NEAR_OPT_TOL_Q)

        th_bk, rate_bk_q = select_exact_85th_threshold([int(r["demand_6h_cnt"]) for r in bike_dev["fit_cal"]])
        fc_bk_8 = build_counts_8(bike_dev["fit_cal"], "demand_6h_cnt", "diurnal_slot_f", th_bk)
        opt_fc_bk = solve_exact_zero_cr_partitions(fc_bk_8, LAMBDA_Q, NEAR_OPT_TOL_Q)

        frozen_obj = {
            "experiment_id": EXPERIMENT_ID,
            "lambda_num": 6,
            "lambda_den": 5,
            "spoken_arabic195_rdp": {
                "threshold_85_int": th_ar,
                "fit_cal_exceedance_rate": float(rate_ar_q),
                "fit_cal_counts_8": fc_ar_8,
                "fit_cal_probs_8": [float(c) / float(sum(fc_ar_8)) for c in fc_ar_8],
                "frozen_K2_partition": opt_fc_ar["K2"]["canonical_opt_partition"],
                "frozen_K4_partition": opt_fc_ar["K4"]["canonical_opt_partition"],
                "frozen_K4_lock_partition": opt_fc_ar["K4"]["lock_opt_partition"],
            },
            "bikesharing275_rdp": {
                "threshold_85_int": th_bk,
                "fit_cal_exceedance_rate": float(rate_bk_q),
                "fit_cal_counts_8": fc_bk_8,
                "fit_cal_probs_8": [float(c) / float(sum(fc_bk_8)) for c in fc_bk_8],
                "frozen_K2_partition": opt_fc_bk["K2"]["canonical_opt_partition"],
                "frozen_K4_partition": opt_fc_bk["K4"]["canonical_opt_partition"],
                "frozen_K4_lock_partition": opt_fc_bk["K4"]["lock_opt_partition"],
            },
        }
        validate_frozen_schema_r11(frozen_obj, FROZEN_SCHEMA_R11_01, cross_validator=_cross_validate_frozen_r11_01)
        frozen_path.write_text(json.dumps(frozen_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        frozen_sha = sha256_file(frozen_path)

        theo_bench = run_theoretical_three_regime_benchmark()
        ar_res, ar_rows = evaluate_dataset_track(
            dataset_name="spoken_arabic195_rdp",
            eval_records=arabic_dev["val"],
            val_key="frame_length",
            f_key="digit_f",
            cluster_key="speaker_id",
            frozen_ds=frozen_obj["spoken_arabic195_rdp"],
            boot_seed=verified_seeds["arabic_boot_dev"],
            mc_seed=verified_seeds["arabic_mc_dev"],
        )
        bk_res, bk_rows = evaluate_dataset_track(
            dataset_name="bikesharing275_rdp",
            eval_records=bike_dev["val"],
            val_key="demand_6h_cnt",
            f_key="diurnal_slot_f",
            cluster_key="week_cluster_id",
            frozen_ds=frozen_obj["bikesharing275_rdp"],
            boot_seed=verified_seeds["bike_boot_dev"],
            mc_seed=verified_seeds["bike_mc_dev"],
        )

        ar_csv_p = out_dir / "exp_r11_01_arabic_dev_per_sample.csv"
        bk_csv_p = out_dir / "exp_r11_01_bike_dev_per_sample.csv"
        ar_csv_sha = write_lossless_csv_r11(ar_csv_p, ar_rows)
        bk_csv_sha = write_lossless_csv_r11(bk_csv_p, bk_rows)

        ar_m = ar_res["track_A_finite_population_unshuffled"]["summary_metrics"]
        ar_boot_lcb = ar_res["track_A_finite_population_unshuffled"]["cluster_bootstrap_2000"]["T_fact_p05_one_sided_lcb_pp"]
        ar_dep = ar_res["track_B_deployable_frozen_generalization"]
        ar_abl = ar_res["track_A_ablations"]
        bk_m = bk_res["track_A_finite_population_unshuffled"]["summary_metrics"]
        bk_boot_lcb = bk_res["track_A_finite_population_unshuffled"]["cluster_bootstrap_2000"]["T_fact_p05_one_sided_lcb_pp"]

        g1 = bool(theo_bench["passed"])
        g2 = bool(
            float(ar_m["T_fact_pp"]) >= 10.0
            and float(ar_m["T_recall_drop_pp"]) >= 30.0
            and float(ar_m["T_lock"]) >= 0.010
            and float(ar_m["T_near_0p005_fact_pp"]) >= 5.0
            and float(ar_boot_lcb) > 0.0
        )
        primary_p = float(ar_dep["signflip_cluster_delta_0p05"]["p_exact_one_sided"])
        g3 = bool(
            float(ar_dep["deploy_fact_err_increase_pp"]) >= 10.0
            and float(ar_dep["deploy_total_distortion_change"]) < 0.0
            and primary_p < 0.025
        )
        base_deg = max(1e-9, float(ar_m["T_fact_pp"]))
        g4 = bool(
            float(ar_m["T_fact_pp"]) > 0.0
            and float(ar_abl["C5_shared_randomness_fact_deg_pp"]) <= 0.5 * base_deg
            and float(ar_abl["C6_no_perception_fact_deg_pp"]) <= 0.5 * base_deg
        )
        g5 = bool(float(bk_m["T_fact_pp"]) >= 5.0 and float(bk_boot_lcb) > 0.0)

        gates = {
            "G1_theoretical_three_regime_benchmark": g1,
            "G2_primary_finite_pop_unshuffled_reversal": g2,
            "G3_primary_deployable_frozen_generalization": g3,
            "G4_shared_randomness_and_noperception_ablation": g4,
            "G5_cross_domain_companion_consistency": g5,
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
                "spoken_arabic195_rdp_dev_sha256": sha256_file(arabic_dev_path),
                "bikesharing275_rdp_dev_sha256": sha256_file(bike_dev_path),
                "frozen_params_sha256": frozen_sha,
                "arabic_dev_per_sample_csv_sha256": ar_csv_sha,
                "bike_dev_per_sample_csv_sha256": bk_csv_sha,
            },
            "theoretical_three_regime_benchmark": theo_bench,
            "fit_cal_frozen_summary": {
                "spoken_arabic195_rdp": opt_fc_ar["summary_metrics"],
                "bikesharing275_rdp": opt_fc_bk["summary_metrics"],
            },
            "spoken_arabic195_rdp_val": ar_res,
            "bikesharing275_rdp_val": bk_res,
        }
        dev_summary_path.write_text(json.dumps(summary_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"[EXP-R11-01 dev] holdout_eligible={holdout_eligible} gates={gates} p={primary_p:.6g}")

    else:
        used_seeds = {
            "arabic_boot_holdout": 110105,
            "arabic_mc_holdout": 110106,
            "bike_boot_holdout": 110107,
            "bike_mc_holdout": 110108,
        }
        verified_seeds = verify_seed_ledger_r11(REGISTERED_SEEDS_HOLDOUT, used_seeds)
        arabic_hold_path = REPO_ROOT / "rounds" / "round11" / "manifests" / "spoken_arabic195_rdp_confirm_holdout.json"
        bike_hold_path = REPO_ROOT / "rounds" / "round11" / "manifests" / "bikesharing275_rdp_confirm_holdout.json"
        req_gates = [
            "G1_theoretical_three_regime_benchmark",
            "G2_primary_finite_pop_unshuffled_reversal",
            "G3_primary_deployable_frozen_generalization",
            "G4_shared_randomness_and_noperception_ablation",
            "G5_cross_domain_companion_consistency",
        ]
        dev_prov = {
            "spoken_arabic195_rdp_dev_sha256": arabic_dev_path,
            "bikesharing275_rdp_dev_sha256": bike_dev_path,
            "arabic_dev_per_sample_csv_sha256": out_dir / "exp_r11_01_arabic_dev_per_sample.csv",
            "bike_dev_per_sample_csv_sha256": out_dir / "exp_r11_01_bike_dev_per_sample.csv",
        }
        dev_cert_keys = {
            "spoken_arabic195_rdp_dev_sha256": "spoken_arabic195_rdp_dev",
            "bikesharing275_rdp_dev_sha256": "bikesharing275_rdp_dev",
        }

        gate_ar = enforce_r11_pre_holdout_gate(
            repo_root=REPO_ROOT,
            split="confirm_holdout",
            experiment_id=EXPERIMENT_ID,
            expected_family_experiment_ids=EXPECTED_HOLM_FAMILY,
            family_dev_summary_paths={"EXP-R11-01": dev_summary_path, "EXP-R11-02": sib_summary_path},
            cert_rel_path=CERT_REL_PATH,
            dev_summary_path=dev_summary_path,
            required_gate_keys=req_gates,
            frozen_params_path=frozen_path,
            frozen_schema=FROZEN_SCHEMA_R11_01,
            frozen_cross_validator=_cross_validate_frozen_r11_01,
            dev_provenance_files=dev_prov,
            dev_manifest_cert_keys=dev_cert_keys,
            consumption_lock_path=out_dir / "exp_r11_01_arabic_holdout.lock",
            shared_dataset_lock_path=out_dir / "dataset_spoken_arabic195_rdp_holdout.lock",
            holdout_manifest_path=arabic_hold_path,
            anchor_key_in_cert="spoken_arabic195_rdp_confirm_holdout",
            watched_rel_paths=WATCHED_REL_PATHS,
            expected_git_commit=args.expected_git_commit,
            expected_frozen_sha256=args.expected_frozen_sha256,
            expected_holdout_manifest_sha256=args.expected_arabic_holdout_sha256,
            family_p_extractor=lambda s: float(s["holm_primary_p_one_sided"]),
        )
        gate_bk = enforce_r11_pre_holdout_gate(
            repo_root=REPO_ROOT,
            split="confirm_holdout",
            experiment_id=EXPERIMENT_ID,
            expected_family_experiment_ids=EXPECTED_HOLM_FAMILY,
            family_dev_summary_paths={"EXP-R11-01": dev_summary_path, "EXP-R11-02": sib_summary_path},
            cert_rel_path=CERT_REL_PATH,
            dev_summary_path=dev_summary_path,
            required_gate_keys=req_gates,
            frozen_params_path=frozen_path,
            frozen_schema=FROZEN_SCHEMA_R11_01,
            frozen_cross_validator=_cross_validate_frozen_r11_01,
            dev_provenance_files=dev_prov,
            dev_manifest_cert_keys=dev_cert_keys,
            consumption_lock_path=out_dir / "exp_r11_01_bike_holdout.lock",
            shared_dataset_lock_path=out_dir / "dataset_bikesharing275_rdp_holdout.lock",
            holdout_manifest_path=bike_hold_path,
            anchor_key_in_cert="bikesharing275_rdp_confirm_holdout",
            watched_rel_paths=WATCHED_REL_PATHS,
            expected_git_commit=args.expected_git_commit,
            expected_frozen_sha256=args.expected_frozen_sha256,
            expected_holdout_manifest_sha256=args.expected_bike_holdout_sha256,
            family_p_extractor=lambda s: float(s["holm_primary_p_one_sided"]),
        )

        frozen_obj = json.loads(frozen_path.read_text(encoding="utf-8"))
        arabic_hold = json.loads(arabic_hold_path.read_text(encoding="utf-8"))
        bike_hold = json.loads(bike_hold_path.read_text(encoding="utf-8"))
        verify_manifest_descriptor_r11(
            arabic_hold,
            EXPECTED_ARABIC_HOLD_DESC,
            dataset_label="spoken_arabic195_rdp_confirm_holdout",
            split_list_count_keys={"confirm_holdout": "n_confirm_holdout"},
        )
        verify_manifest_descriptor_r11(
            bike_hold,
            EXPECTED_BIKE_HOLD_DESC,
            dataset_label="bikesharing275_rdp_confirm_holdout",
            split_list_count_keys={"confirm_holdout": "n_confirm_holdout"},
        )

        ar_res, ar_rows = evaluate_dataset_track(
            dataset_name="spoken_arabic195_rdp",
            eval_records=arabic_hold["confirm_holdout"],
            val_key="frame_length",
            f_key="digit_f",
            cluster_key="speaker_id",
            frozen_ds=frozen_obj["spoken_arabic195_rdp"],
            boot_seed=verified_seeds["arabic_boot_holdout"],
            mc_seed=verified_seeds["arabic_mc_holdout"],
        )
        bk_res, bk_rows = evaluate_dataset_track(
            dataset_name="bikesharing275_rdp",
            eval_records=bike_hold["confirm_holdout"],
            val_key="demand_6h_cnt",
            f_key="diurnal_slot_f",
            cluster_key="week_cluster_id",
            frozen_ds=frozen_obj["bikesharing275_rdp"],
            boot_seed=verified_seeds["bike_boot_holdout"],
            mc_seed=verified_seeds["bike_mc_holdout"],
        )
        ar_csv_sha = write_lossless_csv_r11(out_dir / "exp_r11_01_arabic_holdout_per_sample.csv", ar_rows)
        bk_csv_sha = write_lossless_csv_r11(out_dir / "exp_r11_01_bike_holdout_per_sample.csv", bk_rows)

        hold_summary = {
            "experiment_id": EXPERIMENT_ID,
            "mode": "confirm_holdout",
            "elapsed_seconds": round(time.time() - t0, 3),
            "gate_receipts": {"arabic": gate_ar, "bike": gate_bk},
            "seed_ledger_verified": verified_seeds,
            "provenance": {
                "arabic_holdout_per_sample_csv_sha256": ar_csv_sha,
                "bike_holdout_per_sample_csv_sha256": bk_csv_sha,
            },
            "spoken_arabic195_rdp_confirm_holdout": ar_res,
            "bikesharing275_rdp_confirm_holdout": bk_res,
        }
        (out_dir / "exp_r11_01_confirm_holdout_summary.json").write_text(
            json.dumps(hold_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print("[EXP-R11-01 confirm_holdout] completed one-shot evaluation.")


if __name__ == "__main__":
    main()
