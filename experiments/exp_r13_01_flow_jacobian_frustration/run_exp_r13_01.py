#!/usr/bin/env python3
"""EXP-R13-01: Primary Spoken-Digit 4-Step Neural Flow Jacobian Sign Frustration & Mode-Aware Repair.

Executes Stage 3 blind adversarial review §3.1-3.12 on Google Speech Commands Full v0.02 (10 digits `zero..nine`,
strictly speaker-disjoint `fit = 1,039`, `design = 414`, `val = 414`, sealed `confirm_holdout = 207` speakers):
  - Enforces bidirectional rational-constant protocol verification (`verify_protocol_rational_constants_r13`, R12-F18).
  - Enforces full parent-child RNG tracking (`CallLevelSeedLedgerR13`, R12-F16).
  - Exports complete serialized model, PCA, design probability table, 24-permutation Boolean tables, and VQ8 centroids
    to `frozen_params_dev.json` (`validate_frozen_schema_r13`, zero refitting in `confirm_holdout`, R12-F11).
  - Enforces two-state pre-holdout hash & Stage 5 clearance gate (`enforce_r13_pre_holdout_gate`, R12-F15).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.exp_r13_01_flow_jacobian_frustration.flow_frustration_core import (  # noqa: E402
    build_frozen_params_schema,
    compute_flow_endpoints_and_frustration,
    cross_validate_frozen_params,
    design_all_schemes_on_design_split,
    encode_features_to_cz,
    evaluate_frozen_schemes_on_units,
    extract_sc10_400d_feature,
    fit_pca7_and_4step_neural_ode,
    serialize_frozen_params,
)
from experiments.r13_exact_stats import (  # noqa: E402
    CallLevelSeedLedgerR13,
    collect_runtime_environment_r13,
    collect_watched_file_digests_r13,
    enforce_r13_pre_holdout_gate,
    sha256_file,
    verify_protocol_rational_constants_r13,
    write_lossless_csv_r13,
)

EXPERIMENT_ID = "EXP-R13-01"
FAMILY_EXPERIMENT_IDS = ("EXP-R13-01", "EXP-R13-02")
PROTOCOL_REL = "rounds/round13/protocols/R13_S4_PREREGISTERED_PROTOCOL.md"
CERT_REL = "rounds/round13/audits/R13_split_verification_report.json"
WATCHED_REL_PATHS = (
    PROTOCOL_REL,
    CERT_REL,
    "scripts/prepare_and_verify_r13_datasets.py",
    "experiments/r13_exact_stats.py",
    "experiments/exp_r13_01_flow_jacobian_frustration/flow_frustration_core.py",
    "experiments/exp_r13_01_flow_jacobian_frustration/run_exp_r13_01.py",
)

EXPECTED_CONSTANTS: dict[str, Fraction | int | str] = {
    "dataset_id": "DS-EXT-GOOGLE-SPEECH-COMMANDS-FULL-V002",
    "num_classes": 4,
    "feature_dim": 400,
    "pca_total_bits": 7,
    "public_base_bits_C": 3,
    "systematic_control_bits_Z": 4,
    "reliable_repair_bits_R": 1,
    "mode_persistence_groups": 64,
    "static_compensation_factor": "63/64",
    "design_pseudocount": "1/2",
    "ode_hidden_dim": 16,
    "ode_steps": 4,
    "ode_adam_lr": "1/100",
    "ode_adam_updates": 600,
    "ode_init_std": "1/10",
    "ode_init_seed": 1306,
    "vq8_design_seed": 130602,
    "cluster_bootstrap_seed": 1306001,
    "cluster_bootstrap_iters": 19999,
    "min_independent_units_gate": 200,
    "min_clean_acc_gate": "1/2",
    "sesoi_H1_net_gain": "1/100",
    "sesoi_H2_shuffled_diff": "1/100",
    "sesoi_H3_cert_ring_loss": "1/200",
    "ni_H4_brier_increment": "1/200",
    "alpha_bonferroni_step": "1/80",
    "alpha_family_holm_one_sided": "1/40",
}


def _extract_sc10_worker(args_tuple: tuple[str, str]) -> np.ndarray:
    wav_str, exp_sha = args_tuple
    return extract_sc10_400d_feature(Path(wav_str), exp_sha)


def _extract_records_parallel(sc_root: Path, records: list[dict[str, Any]], max_workers: int = 16) -> np.ndarray:
    tasks = [(str(sc_root / str(r["rel_wav_path"])), str(r["wav_sha256"])) for r in records]
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        feats = list(ex.map(_extract_sc10_worker, tasks, chunksize=64))
    return np.asarray(feats, dtype=np.float64)


def main() -> None:
    parser = argparse.ArgumentParser(description=EXPERIMENT_ID)
    parser.add_argument("--mode", choices=("dev", "confirm_holdout"), required=True)
    parser.add_argument("--expected-git-commit", default=None)
    parser.add_argument("--expected-frozen-sha256", default=None)
    args = parser.parse_args()

    t0 = time.time()
    verified_consts = verify_protocol_rational_constants_r13(
        REPO_ROOT / PROTOCOL_REL, "EXP_R13_01", EXPECTED_CONSTANTS
    )

    cert = json.loads((REPO_ROOT / CERT_REL).read_text(encoding="utf-8"))
    out_dir = REPO_ROOT / "rounds" / "round13" / "experiments" / EXPERIMENT_ID
    out_dir.mkdir(parents=True, exist_ok=True)
    frozen_path = out_dir / "frozen_params_dev.json"
    dev_summary_path = out_dir / "summary_dev.json"

    sc_root = REPO_ROOT / "datasets" / "external" / "speech_commands_full_v002"
    manifest_dir = REPO_ROOT / "rounds" / "round13" / "manifests"

    if args.mode == "dev":
        dev_manifest_path = manifest_dir / "sc10_flow_dev.json"
        act_dev_sha = sha256_file(dev_manifest_path)
        if act_dev_sha != cert["pre_anchored_dev_sha256"]["sc10_flow_dev"]:
            raise RuntimeError("sc10_flow_dev.json SHA-256 mismatch against pre-anchored certificate")
        dev_m = json.loads(dev_manifest_path.read_text(encoding="utf-8"))

        ledger = CallLevelSeedLedgerR13(
            {
                "ode_init": {"seed": 1306, "role": "4step_neural_ode_gaussian_init", "paired_with": None},
                "vq8_design": {"seed": 130602, "role": "joint_recode_vq8_kmeanspp_design", "paired_with": None},
                "cluster_bootstrap": {"seed": 1306001, "role": "speaker_cluster_bootstrap_19999", "paired_with": None},
            }
        )

        x_fit = _extract_records_parallel(sc_root, dev_m["fit"])
        y_fit = np.asarray([int(r["class_id"]) for r in dev_m["fit"]], dtype=np.int64)
        x_design = _extract_records_parallel(sc_root, dev_m["design"])
        x_val = _extract_records_parallel(sc_root, dev_m["val"])

        fit_res = fit_pca7_and_4step_neural_ode(
            x_fit,
            y_fit,
            num_classes=4,
            hidden_dim=16,
            adam_lr=float(Fraction(1, 100)),
            adam_steps=600,
            init_std=float(Fraction(1, 10)),
            ledger=ledger,
        )
        flow_info = compute_flow_endpoints_and_frustration(fit_res["ode_params"])

        c_des, z_des = encode_features_to_cz(
            x_design, fit_res["mean_fit"], fit_res["std_fit"], fit_res["vt_top7"], fit_res["medians_top7"]
        )
        design_counts = np.zeros((8, 16), dtype=np.int64)
        for cv, zv in zip(c_des, z_des):
            design_counts[int(cv), int(zv)] += 1

        design_res = design_all_schemes_on_design_split(flow_info["y_grid"], design_counts, ledger)
        frozen_obj = serialize_frozen_params(
            experiment_id=EXPERIMENT_ID,
            dataset_id="DS-EXT-GOOGLE-SPEECH-COMMANDS-FULL-V002",
            num_classes=4,
            hidden_dim=16,
            fit_res=fit_res,
            design_res=design_res,
        )
        frozen_bytes = (json.dumps(frozen_obj, indent=2, sort_keys=True) + "\n").encode("utf-8")
        frozen_path.write_bytes(frozen_bytes)
        frozen_sha = hashlib.sha256(frozen_bytes).hexdigest()

        eval_summary, csv_rows = evaluate_frozen_schemes_on_units(
            frozen_obj=frozen_obj,
            eval_records=dev_m["val"],
            eval_feats=x_val,
            unit_key="speaker_id",
            exposure_key="exposed_in_unrelated_r2_r4_r6_r10_dev",
            boot_iters=19999,
            alpha_step=Fraction(1, 80),
            sesoi_h1=Fraction(1, 100),
            sesoi_h2=Fraction(1, 100),
            sesoi_h3=Fraction(1, 200),
            ni_h4=Fraction(1, 200),
            min_units_gate=200,
            min_clean_acc_gate=Fraction(1, 2),
            ledger=ledger,
        )

        csv_path = out_dir / "per_speaker_metrics_dev.csv"
        csv_sha = write_lossless_csv_r13(csv_path, csv_rows)
        rng_export = ledger.finalize_and_export()

        summary_obj = {
            "experiment_id": EXPERIMENT_ID,
            "round": 13,
            "cycle": 4,
            "split": "dev",
            "dataset_id": "DS-EXT-GOOGLE-SPEECH-COMMANDS-FULL-V002",
            "unit_of_independence": "speaker_id",
            "holdout_touched": False,
            "holdout_eligible": bool(eval_summary["all_gates_passed"]),
            "gates": eval_summary["gates"],
            "fit_diagnostics": {
                "n_fit_speakers": int(dev_m["n_fit_speakers"]),
                "n_fit_records": int(dev_m["n_fit_records"]),
                "n_design_speakers": int(dev_m["n_design_speakers"]),
                "n_design_records": int(dev_m["n_design_records"]),
                "fit_initial_ce_loss": fit_res["fit_initial_ce_loss"],
                "fit_final_ce_loss": fit_res["fit_final_ce_loss"],
                "max_backprop_fd_error": fit_res["max_backprop_fd_error"],
                "max_jacobian_fd_error": flow_info["max_jacobian_fd_error"],
                "n_fit_nonempty_states_128": fit_res["n_fit_nonempty_states_128"],
                "pca_top7_singular_values": fit_res["pca_top7_singular_values"].tolist(),
            },
            "evaluation": eval_summary,
            "verified_protocol_constants": verified_consts,
            "rng_seed_ledger": rng_export,
            "provenance": {
                "runtime_seconds": round(time.time() - t0, 3),
                "gpu_hours": 0.0,
                "environment": collect_runtime_environment_r13(),
                "dev_manifest_sha256": act_dev_sha,
                "frozen_params_sha256": frozen_sha,
                "per_unit_csv_sha256": csv_sha,
                "watched_source_sha256": collect_watched_file_digests_r13(REPO_ROOT, WATCHED_REL_PATHS),
            },
        }
        dev_summary_path.write_text(json.dumps(summary_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(
            f"[{EXPERIMENT_ID} dev] DONE in {summary_obj['provenance']['runtime_seconds']}s | "
            f"clean_acc={eval_summary['clean_flow_balanced_unit_acc']:.4f} | "
            f"I_sign={eval_summary['frustration_rates']['i_sign_unit_mean']:.4f} | "
            f"H1={eval_summary['confirmatory_hypotheses_bonferroni_0p0125']['H1_net_gain_vs_all_static_and_perm24']['observed']:.5f} "
            f"(LCB={eval_summary['confirmatory_hypotheses_bonferroni_0p0125']['H1_net_gain_vs_all_static_and_perm24']['lcb_9875_conservative']:.5f}) | "
            f"H3={eval_summary['confirmatory_hypotheses_bonferroni_0p0125']['H3_certified_ring_loss_ratio']['observed']:.5f} | "
            f"all_gates={eval_summary['all_gates_passed']}"
        )
        return

    # --- One-shot sealed confirm_holdout execution path (zero refitting, R12-F11 & R12-F15) ---
    family_summaries = {
        "EXP-R13-01": REPO_ROOT / "rounds/round13/experiments/EXP-R13-01/summary_dev.json",
        "EXP-R13-02": REPO_ROOT / "rounds/round13/experiments/EXP-R13-02/summary_dev.json",
    }
    hold_manifest_path = manifest_dir / "sc10_flow_confirm_holdout.json"
    lock_payload = enforce_r13_pre_holdout_gate(
        repo_root=REPO_ROOT,
        split="confirm_holdout",
        experiment_id=EXPERIMENT_ID,
        expected_family_experiment_ids=FAMILY_EXPERIMENT_IDS,
        family_dev_summary_paths=family_summaries,
        cert_rel_path=CERT_REL,
        dev_summary_path=dev_summary_path,
        required_gate_keys=(
            "G1_min_200_independent_units",
            "G2_clean_model_acc_gt_20pct",
            "G3_analytic_pos_neg_controls_exact",
            "G4_causal_visibility_and_budget_verified",
            "G5_H1_net_gain_gt_1pct",
            "G6_H2_shuffled_diff_gt_1pct",
            "G7_H3_certified_ring_loss_gt_0p5pct",
            "G8_H4_brier_noninferior_lt_0p5pct",
        ),
        frozen_params_path=frozen_path,
        frozen_schema=build_frozen_params_schema(4, 16),
        frozen_cross_validator=cross_validate_frozen_params,
        experiment_consumption_lock_path=out_dir / ".confirm_holdout_consumed.lock",
        holdout_targets=[
            {
                "anchor_key_in_cert": "sc10_flow_confirm_holdout",
                "expected_holdout_sha256": cert["pre_anchored_confirm_holdout_sha256"]["sc10_flow_confirm_holdout"],
                "shared_dataset_lock_path": manifest_dir / ".sc10_flow_confirm_holdout.consumed.lock",
                "holdout_manifest_path": hold_manifest_path,
            }
        ],
        watched_rel_paths=WATCHED_REL_PATHS,
        audit_clearance_path=REPO_ROOT / "rounds/round13/confirmation/R13_S5_holdout_clearance_EXP-R13-01.json",
        expected_git_commit=args.expected_git_commit,
        expected_frozen_sha256=args.expected_frozen_sha256,
        family_p_extractor=lambda obj: float(
            obj["evaluation"]["confirmatory_hypotheses_bonferroni_0p0125"]["max_p_across_H1_to_H4"]
        ),
        alpha_one_sided=float(Fraction(1, 40)),
    )

    hold_m = json.loads(hold_manifest_path.read_text(encoding="utf-8"))
    frozen_obj = json.loads(frozen_path.read_text(encoding="utf-8"))
    ledger_c = CallLevelSeedLedgerR13(
        {
            "cluster_bootstrap": {
                "seed": 1306001,
                "role": "confirm_speaker_cluster_bootstrap_19999",
                "paired_with": None,
            }
        }
    )
    x_hold = _extract_records_parallel(sc_root, hold_m["confirm_holdout"])
    eval_c, csv_rows_c = evaluate_frozen_schemes_on_units(
        frozen_obj=frozen_obj,
        eval_records=hold_m["confirm_holdout"],
        eval_feats=x_hold,
        unit_key="speaker_id",
        exposure_key="exposed_in_unrelated_r2_r4_r6_r10_dev",
        boot_iters=19999,
        alpha_step=Fraction(1, 80),
        sesoi_h1=Fraction(1, 100),
        sesoi_h2=Fraction(1, 100),
        sesoi_h3=Fraction(1, 200),
        ni_h4=Fraction(1, 200),
        min_units_gate=200,
        min_clean_acc_gate=Fraction(1, 2),
        ledger=ledger_c,
    )
    csv_c_path = out_dir / "per_speaker_metrics_confirm_holdout.csv"
    csv_c_sha = write_lossless_csv_r13(csv_c_path, csv_rows_c)
    sum_c = {
        "experiment_id": EXPERIMENT_ID,
        "round": 13,
        "cycle": 4,
        "split": "confirm_holdout",
        "dataset_id": "DS-EXT-GOOGLE-SPEECH-COMMANDS-FULL-V002",
        "holdout_lock_certificate": lock_payload,
        "gates": eval_c["gates"],
        "confirmed": bool(eval_c["all_gates_passed"]),
        "evaluation": eval_c,
        "rng_seed_ledger": ledger_c.finalize_and_export(),
        "provenance": {
            "runtime_seconds": round(time.time() - t0, 3),
            "gpu_hours": 0.0,
            "environment": collect_runtime_environment_r13(),
            "per_unit_csv_sha256": csv_c_sha,
        },
    }
    (out_dir / "summary_confirm_holdout.json").write_text(
        json.dumps(sum_c, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"[{EXPERIMENT_ID} confirm_holdout] DONE | confirmed={sum_c['confirmed']}")


if __name__ == "__main__":
    main()
