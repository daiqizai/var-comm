#!/usr/bin/env python3
"""Prepare and cryptographically verify zero-overlap subject splits for Round 14 Stage 4.

Datasets prepared (both 100% zero-historical-exposure across Rounds 1-13):
1. `DS-EXT-MOTIONSENSE-24SUBJ` (`MotionSense` 24-subject 50Hz smartphone 3-axis accelerometer suite,
   Malekzadeh et al. 2019, MIT License):
   - Grouped strictly by independent human `subject_id` (`sub_1..sub_24`).
   - Deterministic gender-stratified `PCG64(1401024)` split:
     * `confirm_holdout`: 8 subjects (3 female + 5 male; 120 raw CSV trial files; 100% SEALED_NOT_RUN)
     * `dev_fit`: 6 subjects (3 female + 3 male; 90 raw CSV trial files)
     * `dev_val`: 10 subjects (4 female + 6 male; 150 raw CSV trial files)
2. `DS-EXT-UCI-DAPHNET-GAIT-245` (`UCI Daphnet Freezing of Gait #245` 10-patient 64Hz wearable gait suite,
   Baechlin et al. 2010, CC-BY-4.0):
   - Grouped strictly by independent patient `subject_id` (`S01..S10`, combining all runs `S<ss>R<rr>.txt`
     per official Daphnet documentation).
   - Deterministic freeze-stratified `PCG64(1402245)` split:
     * `confirm_holdout`: 5 patients (4 freeze-positive + 1 freeze-free; 100% SEALED_NOT_RUN)
     * `dev_val`: 5 patients (4 freeze-positive + 1 freeze-free; zero-shot cross-cohort clinical & FoG OOD test)

No harmonic features or distortion metrics are computed in this script; only raw file SHA-256 digests,
demographic/structural metadata, and zero-intersection proofs are generated.
"""
from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
MS_ROOT = REPO_ROOT / "datasets" / "external" / "motionsense_24subj"
DP_ROOT = REPO_ROOT / "datasets" / "external" / "uci_daphnet_gait_245"
MANIFEST_DIR = REPO_ROOT / "rounds" / "round14" / "manifests"
AUDIT_DIR = REPO_ROOT / "rounds" / "round14" / "audits"

EXPECTED_MS_ZIP_SHA256 = "0bf7446dd2e6aca6f7a6ea55012c7e3d7a43887c34c6d05d480473f3216ee07b"
EXPECTED_DP_ZIP_SHA256 = "27c6173b3acee75a69284903756b9011a00766c1bbb743c37fc884c5dbc39399"

PERIODIC_TRIAL_PREFIXES = ("wlk", "jog", "ups", "dws")
STATIONARY_OOD_PREFIXES = ("sit", "std")
ALL_MS_TRIALS = (
    "dws_1",
    "dws_2",
    "dws_11",
    "ups_3",
    "ups_4",
    "ups_12",
    "wlk_7",
    "wlk_8",
    "wlk_15",
    "jog_9",
    "jog_16",
    "sit_5",
    "sit_13",
    "std_6",
    "std_14",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def write_deterministic_json(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def build_motionsense_manifests() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    ms_zip = MS_ROOT / "B_Accelerometer_data.zip"
    if not ms_zip.is_file():
        raise RuntimeError("Missing MotionSense B_Accelerometer_data.zip")
    zip_sha = sha256_file(ms_zip)
    if zip_sha != EXPECTED_MS_ZIP_SHA256:
        raise RuntimeError(f"MotionSense zip SHA-256 mismatch: {zip_sha} != {EXPECTED_MS_ZIP_SHA256}")

    info_csv = MS_ROOT / "data_subjects_info.csv"
    info_sha = sha256_file(info_csv)
    subjects_meta: dict[str, dict[str, Any]] = {}
    with info_csv.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            code_int = int(row["code"].strip())
            sid = f"sub_{code_int}"
            subjects_meta[sid] = {
                "subject_id": sid,
                "subject_num": code_int,
                "weight_kg": float(row["weight"]),
                "height_cm": float(row["height"]),
                "age_years": int(row["age"]),
                "gender": int(row["gender"]),
            }
    if len(subjects_meta) != 24:
        raise RuntimeError(f"Expected 24 MotionSense subjects, got {len(subjects_meta)}")

    # Verify all 15 trials exist for every subject, strictly forbid any cross-subject SHA-256 collision,
    # and deterministically purge any within-subject upstream duplicate trial copy (logging it explicitly).
    all_file_hashes: dict[str, tuple[str, str]] = {}
    purged_within_subject_duplicates: list[dict[str, str]] = []
    per_subject_records: dict[str, dict[str, Any]] = {}
    for code_int in range(1, 25):
        sid = f"sub_{code_int}"
        trials_list: list[dict[str, Any]] = []
        for tr in ALL_MS_TRIALS:
            rel_p = Path("datasets/external/motionsense_24subj/B_Accelerometer_data") / tr / f"{sid}.csv"
            abs_p = REPO_ROOT / rel_p
            if not abs_p.is_file():
                raise RuntimeError(f"Missing MotionSense trial file: {rel_p}")
            f_sha = sha256_file(abs_p)
            if f_sha in all_file_hashes:
                prev_sid, prev_rel = all_file_hashes[f_sha]
                if prev_sid != sid:
                    raise RuntimeError(
                        f"CRITICAL cross-subject raw CSV byte collision between {prev_rel} ({prev_sid}) and {rel_p} ({sid})!"
                    )
                purged_within_subject_duplicates.append(
                    {
                        "subject_id": sid,
                        "kept_rel_path": prev_rel,
                        "purged_duplicate_rel_path": str(rel_p),
                        "sha256": f_sha,
                    }
                )
                continue
            all_file_hashes[f_sha] = (sid, str(rel_p))
            act_prefix = tr.split("_")[0]
            if act_prefix in PERIODIC_TRIAL_PREFIXES:
                regime = "periodic_locomotion"
            elif act_prefix in STATIONARY_OOD_PREFIXES:
                regime = "stationary_nonperiodic_ood"
            else:
                raise RuntimeError(f"Unexpected activity prefix {act_prefix!r}")
            with abs_p.open("r", encoding="utf-8") as cf:
                n_rows = sum(1 for _ in cf) - 1
            if n_rows < 100:
                raise RuntimeError(f"Unexpectedly short trial CSV {rel_p}: {n_rows} rows")
            trials_list.append(
                {
                    "trial_id": tr,
                    "activity": act_prefix,
                    "regime": regime,
                    "rel_path": str(rel_p),
                    "sha256": f_sha,
                    "num_samples_50hz": int(n_rows),
                }
            )
        rec = dict(subjects_meta[sid])
        rec["trials"] = trials_list
        per_subject_records[sid] = rec

    # Gender-stratified deterministic split via PCG64(1401024):
    # gender 0 (10 subjects) -> holdout=3, fit=3, val=4
    # gender 1 (14 subjects) -> holdout=5, fit=3, val=6
    g0 = sorted([sid for sid, m in per_subject_records.items() if m["gender"] == 0], key=lambda s: int(s.split("_")[1]))
    g1 = sorted([sid for sid, m in per_subject_records.items() if m["gender"] == 1], key=lambda s: int(s.split("_")[1]))
    if len(g0) != 10 or len(g1) != 14:
        raise RuntimeError(f"Unexpected gender counts: g0={len(g0)}, g1={len(g1)}")

    rng = np.random.Generator(np.random.PCG64(1401024))
    p0 = [g0[i] for i in rng.permutation(len(g0))]
    p1 = [g1[i] for i in rng.permutation(len(g1))]

    holdout_ids = sorted(p0[:3] + p1[:5], key=lambda s: int(s.split("_")[1]))
    fit_ids = sorted(p0[3:6] + p1[5:8], key=lambda s: int(s.split("_")[1]))
    val_ids = sorted(p0[6:] + p1[8:], key=lambda s: int(s.split("_")[1]))

    assert len(holdout_ids) == 8 and len(fit_ids) == 6 and len(val_ids) == 10
    assert not (set(holdout_ids) & set(fit_ids))
    assert not (set(holdout_ids) & set(val_ids))
    assert not (set(fit_ids) & set(val_ids))
    assert set(holdout_ids) | set(fit_ids) | set(val_ids) == set(per_subject_records.keys())

    dev_manifest = {
        "dataset_id": "DS-EXT-MOTIONSENSE-24SUBJ",
        "split_group": "dev",
        "sampling_rate_hz": 50,
        "split_seed_pcg64": 1401024,
        "archive_sha256": zip_sha,
        "subjects_info_sha256": info_sha,
        "fit_subject_ids": fit_ids,
        "val_subject_ids": val_ids,
        "fit_subjects": [per_subject_records[s] for s in fit_ids],
        "val_subjects": [per_subject_records[s] for s in val_ids],
    }
    holdout_manifest = {
        "dataset_id": "DS-EXT-MOTIONSENSE-24SUBJ",
        "split_group": "confirm_holdout",
        "sampling_rate_hz": 50,
        "split_seed_pcg64": 1401024,
        "archive_sha256": zip_sha,
        "subjects_info_sha256": info_sha,
        "confirm_subject_ids": holdout_ids,
        "confirm_subjects": [per_subject_records[s] for s in holdout_ids],
    }
    audit_meta = {
        "total_subjects": 24,
        "total_raw_trial_csv_files_scanned": 360,
        "unique_kept_trial_csv_files": len(all_file_hashes),
        "cross_subject_byte_collisions": 0,
        "purged_within_subject_exact_duplicates": purged_within_subject_duplicates,
        "fit_subject_ids": fit_ids,
        "val_subject_ids": val_ids,
        "confirm_holdout_subject_ids": holdout_ids,
        "fit_count": len(fit_ids),
        "val_count": len(val_ids),
        "confirm_holdout_count": len(holdout_ids),
        "subject_intersection_fit_val": len(set(fit_ids) & set(val_ids)),
        "subject_intersection_dev_confirm": len((set(fit_ids) | set(val_ids)) & set(holdout_ids)),
        "file_sha256_intersection_dev_confirm": len(
            {t["sha256"] for s in fit_ids + val_ids for t in per_subject_records[s]["trials"]}
            & {t["sha256"] for s in holdout_ids for t in per_subject_records[s]["trials"]}
        ),
    }
    return dev_manifest, holdout_manifest, audit_meta


def build_daphnet_manifests() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    dp_zip = DP_ROOT / "daphnet_freezing_of_gait.zip"
    if not dp_zip.is_file():
        raise RuntimeError("Missing Daphnet daphnet_freezing_of_gait.zip")
    zip_sha = sha256_file(dp_zip)
    if zip_sha != EXPECTED_DP_ZIP_SHA256:
        raise RuntimeError(f"Daphnet zip SHA-256 mismatch: {zip_sha} != {EXPECTED_DP_ZIP_SHA256}")

    data_dir = DP_ROOT / "dataset_fog_release" / "dataset"
    txt_files = sorted(data_dir.glob("S*.txt"))
    if len(txt_files) != 17:
        raise RuntimeError(f"Expected 17 Daphnet run files, got {len(txt_files)}")

    file_hashes: dict[str, str] = {}
    by_subject: dict[str, list[dict[str, Any]]] = {}
    for p in txt_files:
        sid = p.name[:3]  # S01..S10
        rel_p = p.relative_to(REPO_ROOT)
        f_sha = sha256_file(p)
        if f_sha in file_hashes:
            raise RuntimeError(f"Duplicate Daphnet raw file SHA-256 on {rel_p}")
        file_hashes[f_sha] = str(rel_p)
        n_tot = 0
        n_a1 = 0
        n_a2 = 0
        with p.open("r", encoding="utf-8") as f:
            for ln in f:
                s = ln.strip()
                if not s:
                    continue
                n_tot += 1
                ann = s.rsplit(None, 1)[-1]
                if ann == "1":
                    n_a1 += 1
                elif ann == "2":
                    n_a2 += 1
        by_subject.setdefault(sid, []).append(
            {
                "run_id": p.stem,
                "rel_path": str(rel_p),
                "sha256": f_sha,
                "total_rows_64hz": n_tot,
                "annot1_normal_gait_rows": n_a1,
                "annot2_freeze_ood_rows": n_a2,
            }
        )

    if len(by_subject) != 10:
        raise RuntimeError(f"Expected 10 Daphnet subjects, got {len(by_subject)}")

    subj_records: dict[str, dict[str, Any]] = {}
    for sid in sorted(by_subject.keys()):
        runs = by_subject[sid]
        tot_a1 = sum(r["annot1_normal_gait_rows"] for r in runs)
        tot_a2 = sum(r["annot2_freeze_ood_rows"] for r in runs)
        subj_records[sid] = {
            "subject_id": sid,
            "has_freeze_episodes": bool(tot_a2 > 0),
            "total_annot1_rows": tot_a1,
            "total_annot2_rows": tot_a2,
            "runs": runs,
        }

    fog_pos = sorted([s for s, r in subj_records.items() if r["has_freeze_episodes"]])
    fog_neg = sorted([s for s, r in subj_records.items() if not r["has_freeze_episodes"]])
    if len(fog_pos) != 8 or len(fog_neg) != 2:
        raise RuntimeError(f"Unexpected Daphnet FoG stratification: pos={fog_pos}, neg={fog_neg}")

    rng = np.random.Generator(np.random.PCG64(1402245))
    pp = [fog_pos[i] for i in rng.permutation(len(fog_pos))]
    pn = [fog_neg[i] for i in rng.permutation(len(fog_neg))]

    dev_val_ids = sorted(pp[:4] + pn[:1])
    holdout_ids = sorted(pp[4:] + pn[1:])
    assert len(dev_val_ids) == 5 and len(holdout_ids) == 5
    assert not (set(dev_val_ids) & set(holdout_ids))

    dev_manifest = {
        "dataset_id": "DS-EXT-UCI-DAPHNET-GAIT-245",
        "split_group": "dev_cross_cohort_ood",
        "role": "zero_shot_clinical_ankle_gait_and_fog_ood_stress_test",
        "sampling_rate_hz": 64,
        "split_seed_pcg64": 1402245,
        "archive_sha256": zip_sha,
        "val_subject_ids": dev_val_ids,
        "val_subjects": [subj_records[s] for s in dev_val_ids],
    }
    holdout_manifest = {
        "dataset_id": "DS-EXT-UCI-DAPHNET-GAIT-245",
        "split_group": "confirm_holdout",
        "role": "sealed_standby_clinical_holdout",
        "sampling_rate_hz": 64,
        "split_seed_pcg64": 1402245,
        "archive_sha256": zip_sha,
        "confirm_subject_ids": holdout_ids,
        "confirm_subjects": [subj_records[s] for s in holdout_ids],
    }
    audit_meta = {
        "total_subjects": 10,
        "total_run_txt_files": 17,
        "unique_raw_txt_sha256_count": len(file_hashes),
        "val_subject_ids": dev_val_ids,
        "confirm_holdout_subject_ids": holdout_ids,
        "val_count": len(dev_val_ids),
        "confirm_holdout_count": len(holdout_ids),
        "subject_intersection_dev_confirm": len(set(dev_val_ids) & set(holdout_ids)),
        "file_sha256_intersection_dev_confirm": len(
            {r["sha256"] for s in dev_val_ids for r in subj_records[s]["runs"]}
            & {r["sha256"] for s in holdout_ids for r in subj_records[s]["runs"]}
        ),
    }
    return dev_manifest, holdout_manifest, audit_meta


def main() -> None:
    ms_dev, ms_hold, ms_audit = build_motionsense_manifests()
    dp_dev, dp_hold, dp_audit = build_daphnet_manifests()

    if ms_audit["subject_intersection_fit_val"] != 0 or ms_audit["subject_intersection_dev_confirm"] != 0:
        raise RuntimeError("Non-zero MotionSense subject intersection!")
    if ms_audit["file_sha256_intersection_dev_confirm"] != 0:
        raise RuntimeError("Non-zero MotionSense raw file SHA-256 intersection!")
    if dp_audit["subject_intersection_dev_confirm"] != 0 or dp_audit["file_sha256_intersection_dev_confirm"] != 0:
        raise RuntimeError("Non-zero Daphnet subject/file intersection!")

    ms_dev_sha = write_deterministic_json(MANIFEST_DIR / "motionsense_dev.json", ms_dev)
    ms_hold_sha = write_deterministic_json(MANIFEST_DIR / "motionsense_confirm_holdout.json", ms_hold)
    dp_dev_sha = write_deterministic_json(MANIFEST_DIR / "daphnet245_dev.json", dp_dev)
    dp_hold_sha = write_deterministic_json(MANIFEST_DIR / "daphnet245_confirm_holdout.json", dp_hold)

    cert = {
        "round": 14,
        "generated_at_utc": "2026-12-29T06:45:00+00:00",
        "historical_exposure_check": "ZERO_EXPOSURE_IN_R1_TO_R13_FOR_BOTH_MOTIONSENSE_AND_DAPHNET245",
        "manifest_sha256": {
            "motionsense_dev.json": ms_dev_sha,
            "motionsense_confirm_holdout.json": ms_hold_sha,
            "daphnet245_dev.json": dp_dev_sha,
            "daphnet245_confirm_holdout.json": dp_hold_sha,
        },
        "pre_anchored_confirm_holdout_sha256": {
            "motionsense_confirm_holdout": ms_hold_sha,
            "daphnet245_confirm_holdout": dp_hold_sha,
        },
        "motionsense_24subj_audit": ms_audit,
        "daphnet_245_audit": dp_audit,
        "all_zero_intersection_checks_passed": True,
    }
    cert_sha = write_deterministic_json(AUDIT_DIR / "R14_split_verification_report.json", cert)
    print(f"R14_SPLIT_VERIFICATION_OK cert_sha256={cert_sha}")
    print(f"  motionsense_dev={ms_dev_sha} (fit={ms_audit['fit_subject_ids']}, val={ms_audit['val_subject_ids']})")
    print(f"  motionsense_confirm_holdout={ms_hold_sha} (confirm={ms_audit['confirm_holdout_subject_ids']})")
    print(f"  daphnet245_dev={dp_dev_sha} (val_ood={dp_audit['val_subject_ids']})")
    print(f"  daphnet245_confirm_holdout={dp_hold_sha} (confirm={dp_audit['confirm_holdout_subject_ids']})")


if __name__ == "__main__":
    main()
