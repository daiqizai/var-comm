#!/usr/bin/env python3
"""Prepare and verify zero-overlap Round 19 external public dataset splits & audit certificate.

Enforces all Round 17–18 Stage 5 audit safeguards (`R18-F03, F04, F12, F27, F29, F31..F35, F43`):
- Wraps Phase 1 build under `HoldoutZeroAccessMonitorR19` blocking all historical `R1..R18` manifests, and
  Phase 2 verification under global `HoldoutZeroAccessMonitorR19(forbidden_substrings=("confirm_holdout",))`,
  calling `export_audit_record(require_exited=True)` strictly AFTER exiting each monitor context (`R18-F04`).
- `DS-EXT-UCI-DRUG-373` (1,877 strictly unique 12-feature human respondents after official `Semer == CL0`
  fictitious-drug validity purge; 12 balanced binary substance questions `Q` unknown to sender at first packet):
    `fit = 557`, `cal = 360`, `val = 600` unique respondents, `confirm_holdout = 360` (`100% SEALED_NOT_RUN`),
    `0` respondent or 12D feature-vector SHA-256 overlap across all 4 splits.
- `DS-EXT-UCI-STEEL-FAULTS-198` (1,941 strictly unique 27-feature physical steel plates; 8 binary defect &
  triage inspection questions `Q` unknown to sender at first packet):
    `fit = 601`, `cal = 360`, `val = 620` unique physical plates, `confirm_holdout = 360` (`100% SEALED_NOT_RUN`),
    `0` plate or 27D feature-vector SHA-256 overlap across all 4 splits.
- `DS-EXT-UCI-HARTH-779-EXT31` (31 unique healthy adult participants wearing synchronized 50Hz right-thigh
  [Sender `X`] + lower-back [Receiver `S_rx`] Axivity AX3 accelerometers, video-annotated):
    Git-LFS 64-hex SHA-256 verified across all 31 per-participant Parquet files; strictly participant-disjoint
    `fit = 7`, `cal = 4`, `val = 14` unseen participants (`p_min = 2^-14`), `confirm_holdout = 6` unseen
    participants (`100% SEALED_NOT_RUN` — zero floating-point accelerometer samples parsed!), with 2.0s
    (100-sample) pure-label windows separated by an 8.0s (400-sample, `stride = 500`) purged guard moat.
- `DS-EXT-UCI-HAR70PLUS-780` (18 unique older-adult participants aged 70–95 wearing the identical synchronized
  50Hz right-thigh + lower-back Axivity AX3 accelerometers in free-living conditions, CC-BY-4.0):
    Git-LFS 64-hex SHA-256 verified across all 18 per-participant Parquet files; strictly participant-disjoint
    `fit = 4`, `cal = 2`, `val = 8` unseen older-adult participants (`p_min = 2^-8`), `confirm_holdout = 4`
    unseen older-adult participants (`100% SEALED_NOT_RUN` — zero floating-point accelerometer samples parsed!),
    with 2.0s (100-sample) pure-label windows separated by a 4.0s (200-sample, `stride = 300`) purged guard moat.
"""
from __future__ import annotations

import json
import math
import sys
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.r19_exact_stats import HoldoutZeroAccessMonitorR19, sha256_bytes, sha256_file  # noqa: E402

MANIFEST_DIR = REPO_ROOT / "rounds" / "round19" / "manifests"
AUDIT_DIR = REPO_ROOT / "rounds" / "round19" / "audits"

STAGE_AB_ANCHOR_COMMIT = "3c146b8eb817f79b768dcf7ad19b8c27eef1232e"

DRUG_COL_MAP = {
    "Alcohol": 13,
    "Amphet": 14,
    "Amyl": 15,
    "Benzos": 16,
    "Caff": 17,
    "Cannabis": 18,
    "Choc": 19,
    "Coke": 20,
    "Crack": 21,
    "Ecstasy": 22,
    "Heroin": 23,
    "Ketamine": 24,
    "Legalh": 25,
    "LSD": 26,
    "Meth": 27,
    "Mushrooms": 28,
    "Nicotine": 29,
    "Semer": 30,
    "VSA": 31,
}

DRUG_QUESTIONS_12 = (
    "Amphet",
    "Amyl",
    "Benzos",
    "Cannabis",
    "Coke",
    "Ecstasy",
    "Ketamine",
    "Legalh",
    "LSD",
    "Meth",
    "Mushrooms",
    "Nicotine",
)

STEEL_BASE_FAULTS_7 = (
    "Pastry",
    "Z_Scratch",
    "K_Scatch",
    "Stains",
    "Dirtiness",
    "Bumps",
    "Other_Faults",
)

UPRIGHT_POS_LABELS = frozenset({"stand", "walk", "run", "stairs", "shuffle"})
SEATED_RECUMBENT_NEG_LABELS = frozenset({"sit", "lie", "bicycle"})


def _write_json(path: Path, obj: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return sha256_bytes(raw)


def _stratified_partition(
    records: list[dict[str, Any]],
    strata_key: str,
    target_sizes: list[tuple[str, int]],
    rng: np.random.Generator,
) -> dict[str, list[dict[str, Any]]]:
    n_total = len(records)
    assert sum(sz for _, sz in target_sizes) == n_total
    by_stratum: dict[Any, list[dict[str, Any]]] = {}
    for r in records:
        by_stratum.setdefault(r[strata_key], []).append(r)

    buckets: dict[str, list[dict[str, Any]]] = {k: [] for k, _ in target_sizes}
    rem_pool: list[dict[str, Any]] = []
    for st in sorted(by_stratum.keys()):
        lst = by_stratum[st]
        perm = rng.permutation(len(lst))
        shuf = [lst[int(i)] for i in perm]
        m_s = len(shuf)
        allocs = [int(math.floor(m_s * sz / n_total)) for _, sz in target_sizes]
        ptr = 0
        for (sp_k, _), cnt in zip(target_sizes, allocs):
            if cnt > 0:
                buckets[sp_k].extend(shuf[ptr : ptr + cnt])
                ptr += cnt
        rem_pool.extend(shuf[ptr:])

    rem_perm = rng.permutation(len(rem_pool))
    rem_shuf = [rem_pool[int(i)] for i in rem_perm]
    ptr = 0
    for sp_k, tgt in target_sizes:
        need = tgt - len(buckets[sp_k])
        assert need >= 0
        if need > 0:
            buckets[sp_k].extend(rem_shuf[ptr : ptr + need])
            ptr += need
    assert ptr == len(rem_shuf)

    for sp_k, tgt in target_sizes:
        p = rng.permutation(len(buckets[sp_k]))
        buckets[sp_k] = [buckets[sp_k][int(i)] for i in p]
        assert len(buckets[sp_k]) == tgt
    return buckets


def prepare_drug_373() -> dict[str, Any]:
    zp = REPO_ROOT / "datasets" / "external" / "uci_drug_consumption_373" / "drug_consumption_373.zip"
    zip_sha = sha256_file(zp)
    with zipfile.ZipFile(zp) as zf:
        raw_lines = [ln.strip() for ln in zf.read("drug_consumption.data").decode("utf-8").splitlines() if ln.strip()]

    purged_semer_overclaimers = 0
    seen_fsha: set[str] = set()
    records: list[dict[str, Any]] = []
    for ln in raw_lines:
        parts = [x.strip() for x in ln.split(",")]
        assert len(parts) == 32
        if parts[DRUG_COL_MAP["Semer"]] != "CL0":
            purged_semer_overclaimers += 1
            continue
        raw_id = int(parts[0])
        feats_str = parts[1:13]
        feats_12 = [float(v) for v in feats_str]
        f_sha = sha256_bytes((",".join(feats_str)).encode("utf-8"))
        assert f_sha not in seen_fsha, f"Duplicate 12D respondent vector detected at ID {raw_id}"
        seen_fsha.add(f_sha)
        q_dict = {
            q_name: (0 if parts[DRUG_COL_MAP[q_name]] in ("CL0", "CL1") else 1)
            for q_name in DRUG_QUESTIONS_12
        }
        pos_cnt = sum(q_dict.values())
        stratum = min(3, pos_cnt // 3)
        records.append(
            {
                "respondent_uid": f"DRUG373_R_{raw_id:04d}",
                "features_12": feats_12,
                "feature_vec_sha256": f_sha,
                "questions": q_dict,
                "_stratum": stratum,
            }
        )

    assert len(records) == 1877 and purged_semer_overclaimers == 8
    rng = np.random.Generator(np.random.PCG64(1901373))
    splits = _stratified_partition(
        records,
        "_stratum",
        [("confirm", 360), ("val", 600), ("cal", 360), ("fit", 557)],
        rng,
    )
    for bucket in splits.values():
        for r in bucket:
            r.pop("_stratum", None)

    sha_sets = [{r["feature_vec_sha256"] for r in splits[k]} for k in ("fit", "cal", "val", "confirm")]
    uid_sets = [{r["respondent_uid"] for r in splits[k]} for k in ("fit", "cal", "val", "confirm")]
    for i in range(4):
        for j in range(i + 1, 4):
            assert len(sha_sets[i] & sha_sets[j]) == 0
            assert len(uid_sets[i] & uid_sets[j]) == 0

    dev_p = MANIFEST_DIR / "drug373_r19_dev.json"
    conf_p = MANIFEST_DIR / "drug373_r19_confirm_holdout.json"
    dev_sha = _write_json(
        dev_p,
        {
            "dataset_id": "DS-EXT-UCI-DRUG-373",
            "archive_sha256": zip_sha,
            "split_seed": 1901373,
            "question_names": list(DRUG_QUESTIONS_12),
            "splits": {"fit": splits["fit"], "cal": splits["cal"], "val": splits["val"]},
        },
    )
    conf_sha = _write_json(
        conf_p,
        {
            "dataset_id": "DS-EXT-UCI-DRUG-373",
            "archive_sha256": zip_sha,
            "split_seed": 1901373,
            "status": "SEALED_NOT_RUN",
            "question_names": list(DRUG_QUESTIONS_12),
            "confirm_holdout": splits["confirm"],
        },
    )
    return {
        "dataset_id": "DS-EXT-UCI-DRUG-373",
        "archive_rel_path": "datasets/external/uci_drug_consumption_373/drug_consumption_373.zip",
        "archive_sha256": zip_sha,
        "purged_fictitious_semer_overclaimers": purged_semer_overclaimers,
        "total_clean_unique_respondents": len(records),
        "num_questions": len(DRUG_QUESTIONS_12),
        "fit_respondents": len(splits["fit"]),
        "cal_respondents": len(splits["cal"]),
        "val_respondents": len(splits["val"]),
        "confirm_holdout_respondents": len(splits["confirm"]),
        "zero_respondent_uid_overlap": True,
        "zero_feature_sha256_overlap": True,
        "dev_manifest_rel": str(dev_p.relative_to(REPO_ROOT)),
        "dev_manifest_sha256": dev_sha,
        "confirm_manifest_rel": str(conf_p.relative_to(REPO_ROOT)),
        "confirm_manifest_sha256": conf_sha,
        "confirm_holdout_status": "SEALED_NOT_RUN",
    }


def prepare_steel_198() -> dict[str, Any]:
    zp = REPO_ROOT / "datasets" / "external" / "uci_steel_faults_198" / "steel_plates_faults_198.zip"
    zip_sha = sha256_file(zp)
    with zipfile.ZipFile(zp) as zf:
        raw_lines = [ln.strip() for ln in zf.read("Faults.NNA").decode("utf-8").splitlines() if ln.strip()]

    seen_fsha: set[str] = set()
    records: list[dict[str, Any]] = []
    for idx, ln in enumerate(raw_lines):
        parts = ln.split()
        assert len(parts) == 34
        feats_str = parts[:27]
        feats_27 = [float(v) for v in feats_str]
        f_sha = sha256_bytes((",".join(feats_str)).encode("utf-8"))
        assert f_sha not in seen_fsha, f"Duplicate 27D plate vector at row {idx}"
        seen_fsha.add(f_sha)
        fault_bits = {STEEL_BASE_FAULTS_7[j]: int(parts[27 + j]) for j in range(7)}
        primary_cls = next((j for j in range(7) if int(parts[27 + j]) == 1), 6)
        q_dict = {
            "Pastry": fault_bits["Pastry"],
            "Z_Scratch": fault_bits["Z_Scratch"],
            "K_Scatch": fault_bits["K_Scatch"],
            "Bumps": fault_bits["Bumps"],
            "Other_Faults": fault_bits["Other_Faults"],
            "Any_Scratch": int(fault_bits["Z_Scratch"] == 1 or fault_bits["K_Scatch"] == 1),
            "Surface_Contam_Or_Pastry": int(
                fault_bits["Pastry"] == 1 or fault_bits["Stains"] == 1 or fault_bits["Dirtiness"] == 1
            ),
            "Major_Structural_Fault": int(
                fault_bits["K_Scatch"] == 1 or fault_bits["Bumps"] == 1 or fault_bits["Pastry"] == 1
            ),
        }
        records.append(
            {
                "plate_uid": f"STEEL198_P_{idx:04d}",
                "features_27": feats_27,
                "feature_vec_sha256": f_sha,
                "questions": q_dict,
                "_stratum": primary_cls,
            }
        )

    assert len(records) == 1941
    rng = np.random.Generator(np.random.PCG64(1901198))
    splits = _stratified_partition(
        records,
        "_stratum",
        [("confirm", 360), ("val", 620), ("cal", 360), ("fit", 601)],
        rng,
    )
    for bucket in splits.values():
        for r in bucket:
            r.pop("_stratum", None)

    sha_sets = [{r["feature_vec_sha256"] for r in splits[k]} for k in ("fit", "cal", "val", "confirm")]
    uid_sets = [{r["plate_uid"] for r in splits[k]} for k in ("fit", "cal", "val", "confirm")]
    for i in range(4):
        for j in range(i + 1, 4):
            assert len(sha_sets[i] & sha_sets[j]) == 0
            assert len(uid_sets[i] & uid_sets[j]) == 0

    q_names = [
        "Pastry",
        "Z_Scratch",
        "K_Scatch",
        "Bumps",
        "Other_Faults",
        "Any_Scratch",
        "Surface_Contam_Or_Pastry",
        "Major_Structural_Fault",
    ]
    dev_p = MANIFEST_DIR / "steel198_r19_dev.json"
    conf_p = MANIFEST_DIR / "steel198_r19_confirm_holdout.json"
    dev_sha = _write_json(
        dev_p,
        {
            "dataset_id": "DS-EXT-UCI-STEEL-FAULTS-198",
            "archive_sha256": zip_sha,
            "split_seed": 1901198,
            "question_names": q_names,
            "splits": {"fit": splits["fit"], "cal": splits["cal"], "val": splits["val"]},
        },
    )
    conf_sha = _write_json(
        conf_p,
        {
            "dataset_id": "DS-EXT-UCI-STEEL-FAULTS-198",
            "archive_sha256": zip_sha,
            "split_seed": 1901198,
            "status": "SEALED_NOT_RUN",
            "question_names": q_names,
            "confirm_holdout": splits["confirm"],
        },
    )
    return {
        "dataset_id": "DS-EXT-UCI-STEEL-FAULTS-198",
        "archive_rel_path": "datasets/external/uci_steel_faults_198/steel_plates_faults_198.zip",
        "archive_sha256": zip_sha,
        "total_clean_unique_plates": len(records),
        "num_questions": len(q_names),
        "fit_plates": len(splits["fit"]),
        "cal_plates": len(splits["cal"]),
        "val_plates": len(splits["val"]),
        "confirm_holdout_plates": len(splits["confirm"]),
        "zero_plate_uid_overlap": True,
        "zero_feature_sha256_overlap": True,
        "dev_manifest_rel": str(dev_p.relative_to(REPO_ROOT)),
        "dev_manifest_sha256": dev_sha,
        "confirm_manifest_rel": str(conf_p.relative_to(REPO_ROOT)),
        "confirm_manifest_sha256": conf_sha,
        "confirm_holdout_status": "SEALED_NOT_RUN",
    }


def _extract_12d_triaxial_window_features(acc_100x3: np.ndarray) -> list[float]:
    """Deterministic 12D time + frequency feature extraction on a 2.0s (100-sample @ 50Hz) 3-axis window:
      0..2: mean(x, y, z) — gravity / anatomical segment orientation
      3..5: std(x, y, z) — dynamic oscillation amplitude
      6..7: mean(||a||), std(||a||) — orientation-invariant acceleration norm
      8..10: rms_jerk(dx, dy, dz) — 50Hz first-difference cadence / impact sharpness
      11: high_freq_power_ratio (>2.5 Hz gait/impact band vs total AC FFT energy across 3 axes)
    """
    assert acc_100x3.shape == (100, 3)
    mu = np.mean(acc_100x3, axis=0)
    sd = np.std(acc_100x3, axis=0)
    mag = np.linalg.norm(acc_100x3, axis=1)
    mag_mu = float(np.mean(mag))
    mag_sd = float(np.std(mag))
    diff = np.diff(acc_100x3, axis=0)
    jerk_rms = np.sqrt(np.mean(diff ** 2, axis=0))

    centered = acc_100x3 - mu[None, :]
    spec_pow = np.sum(np.abs(np.fft.rfft(centered, axis=0)) ** 2, axis=1)  # bins 0..50, df = 0.5 Hz
    ac_tot = float(np.sum(spec_pow[1:]))
    # Bins >= 5 correspond to >= 2.5 Hz at 50 Hz / 100-sample FFT
    hf_ratio = float(np.sum(spec_pow[5:])) / ac_tot if ac_tot > 1e-12 else 0.0
    feats = [
        float(mu[0]),
        float(mu[1]),
        float(mu[2]),
        float(sd[0]),
        float(sd[1]),
        float(sd[2]),
        mag_mu,
        mag_sd,
        float(jerk_rms[0]),
        float(jerk_rms[1]),
        float(jerk_rms[2]),
        hf_ratio,
    ]
    return [round(v, 10) for v in feats]


def _verify_and_partition_dual_sensor_parquet_suite(
    *,
    dataset_id: str,
    repo_rel_dir: str,
    manifest_prefix: str,
    split_seed: int,
    split_counts: dict[str, int],  # fit, cal, val, confirm
    window_len: int,
    guard_moat_samples: int,
) -> dict[str, Any]:
    root = REPO_ROOT / repo_rel_dir
    tree_manifest = json.loads((root / "hf_tree_manifest.json").read_text(encoding="utf-8"))
    verified_files: list[dict[str, Any]] = []
    for item in sorted(tree_manifest, key=lambda x: x["path"]):
        rel = item["path"]
        fp = root / rel
        assert fp.is_file(), f"Missing Parquet file: {fp}"
        expected_size = int(item["size"])
        expected_sha = item["lfs"]["oid"]
        actual_size = fp.stat().st_size
        actual_sha = sha256_file(fp)
        assert actual_size == expected_size, f"Size mismatch on {fp}: {actual_size} != {expected_size}"
        assert actual_sha == expected_sha, f"LFS SHA-256 mismatch on {fp}: {actual_sha} != {expected_sha}"
        subj_alias = Path(rel).stem
        verified_files.append(
            {
                "subject_id": subj_alias,
                "rel_parquet": rel,
                "byte_size": actual_size,
                "lfs_sha256": actual_sha,
                # Coarse file-size stratum (<8MB Session-2 / shorter vs >=8MB Session-1 / longer) without reading confirm floats!
                "_size_stratum": 1 if actual_size >= 8_000_000 else 0,
            }
        )

    n_subj = len(verified_files)
    assert sum(split_counts.values()) == n_subj
    rng = np.random.Generator(np.random.PCG64(split_seed))
    subj_buckets = _stratified_partition(
        verified_files,
        "_size_stratum",
        [
            ("confirm", split_counts["confirm"]),
            ("val", split_counts["val"]),
            ("cal", split_counts["cal"]),
            ("fit", split_counts["fit"]),
        ],
        rng,
    )

    # Confirm holdout subjects: ZERO float accelerometer rows parsed! Only seal subject IDs and LFS SHA-256 digests!
    sealed_confirm_subjects = [
        {
            "subject_id": s["subject_id"],
            "rel_parquet": s["rel_parquet"],
            "byte_size": s["byte_size"],
            "lfs_sha256": s["lfs_sha256"],
        }
        for s in sorted(subj_buckets["confirm"], key=lambda x: x["subject_id"])
    ]
    sealed_root_sha = sha256_bytes(json.dumps(sealed_confirm_subjects, sort_keys=True).encode("utf-8"))

    # Parse ONLY dev (`fit`, `cal`, `val`) subjects with strict `guard_moat_samples` between 2.0s pure-label windows
    stride = window_len + guard_moat_samples
    dev_splits: dict[str, list[dict[str, Any]]] = {"fit": [], "cal": [], "val": []}
    per_subject_window_counts: dict[str, dict[str, int]] = {}

    for sp_name in ("fit", "cal", "val"):
        for s_meta in sorted(subj_buckets[sp_name], key=lambda x: x["subject_id"]):
            sid = s_meta["subject_id"]
            fp = root / s_meta["rel_parquet"]
            tbl = pq.read_table(
                fp,
                columns=[
                    "subject",
                    "thigh_acc_x",
                    "thigh_acc_y",
                    "thigh_acc_z",
                    "back_acc_x",
                    "back_acc_y",
                    "back_acc_z",
                    "label",
                ],
            )
            col_subj = tbl["subject"].unique().to_pylist()
            assert col_subj == [sid], f"Subject column mismatch in {fp}: {col_subj} != {[sid]}"
            labels = tbl["label"].to_pylist()
            thigh_np = np.column_stack(
                [
                    tbl["thigh_acc_x"].to_numpy(zero_copy_only=False),
                    tbl["thigh_acc_y"].to_numpy(zero_copy_only=False),
                    tbl["thigh_acc_z"].to_numpy(zero_copy_only=False),
                ]
            ).astype(np.float64)
            back_np = np.column_stack(
                [
                    tbl["back_acc_x"].to_numpy(zero_copy_only=False),
                    tbl["back_acc_y"].to_numpy(zero_copy_only=False),
                    tbl["back_acc_z"].to_numpy(zero_copy_only=False),
                ]
            ).astype(np.float64)

            n_rows = len(labels)
            pos_w = 0
            neg_w = 0
            idx = 0
            s_win_idx = 0
            while idx + window_len <= n_rows:
                w_lbls = labels[idx : idx + window_len]
                first_lbl = w_lbls[0]
                if (
                    first_lbl is not None
                    and (first_lbl in UPRIGHT_POS_LABELS or first_lbl in SEATED_RECUMBENT_NEG_LABELS)
                    and all(x == first_lbl for x in w_lbls)
                ):
                    tw = thigh_np[idx : idx + window_len]
                    bw = back_np[idx : idx + window_len]
                    if np.all(np.isfinite(tw)) and np.all(np.isfinite(bw)):
                        t_feat = _extract_12d_triaxial_window_features(tw)
                        b_feat = _extract_12d_triaxial_window_features(bw)
                        y_bin = 1 if first_lbl in UPRIGHT_POS_LABELS else 0
                        pos_w += int(y_bin == 1)
                        neg_w += int(y_bin == 0)
                        dev_splits[sp_name].append(
                            {
                                "window_uid": f"{manifest_prefix.upper()}_{sid}_W{s_win_idx:04d}",
                                "subject_id": sid,
                                "start_sample_idx": idx,
                                "end_sample_idx_excl": idx + window_len,
                                "activity_label": str(first_lbl),
                                "y_upright": y_bin,
                                "thigh_12": t_feat,
                                "back_12": b_feat,
                            }
                        )
                        s_win_idx += 1
                        idx += stride  # Enforce mandatory `guard_moat_samples` empty samples before next window!
                        continue
                idx += window_len // 2
            assert pos_w >= 5 and neg_w >= 5, f"Subject {sid} in {sp_name} degenerate: pos={pos_w}, neg={neg_w}"
            per_subject_window_counts[sid] = {"split": sp_name, "pos_windows": pos_w, "neg_windows": neg_w}

    # Verify zero subject overlap across all 4 splits AND intra-subject moat invariant
    subj_sets = [
        {r["subject_id"] for r in dev_splits["fit"]},
        {r["subject_id"] for r in dev_splits["cal"]},
        {r["subject_id"] for r in dev_splits["val"]},
        {s["subject_id"] for s in sealed_confirm_subjects},
    ]
    for i in range(4):
        for j in range(i + 1, 4):
            assert len(subj_sets[i] & subj_sets[j]) == 0

    min_observed_gap = 10**9
    for sp_name in ("fit", "cal", "val"):
        by_s: dict[str, list[dict[str, Any]]] = {}
        for w in dev_splits[sp_name]:
            by_s.setdefault(w["subject_id"], []).append(w)
        for sid, ws in by_s.items():
            ws_sorted = sorted(ws, key=lambda x: x["start_sample_idx"])
            for a, b in zip(ws_sorted, ws_sorted[1:]):
                gap = int(b["start_sample_idx"]) - int(a["end_sample_idx_excl"])
                assert gap >= guard_moat_samples, f"Guard moat violated in {sid}: {gap} < {guard_moat_samples}"
                min_observed_gap = min(min_observed_gap, gap)

    dev_p = MANIFEST_DIR / f"{manifest_prefix}_r19_dev.json"
    conf_p = MANIFEST_DIR / f"{manifest_prefix}_r19_confirm_holdout.json"
    dev_sha = _write_json(
        dev_p,
        {
            "dataset_id": dataset_id,
            "split_seed": split_seed,
            "sampling_hz": 50,
            "window_samples": window_len,
            "purged_guard_moat_samples": guard_moat_samples,
            "min_observed_intra_subject_gap_samples": min_observed_gap,
            "splits": dev_splits,
        },
    )
    conf_sha = _write_json(
        conf_p,
        {
            "dataset_id": dataset_id,
            "split_seed": split_seed,
            "status": "SEALED_NOT_RUN",
            "zero_float_rows_parsed_in_dev": True,
            "sealed_confirm_subjects": sealed_confirm_subjects,
            "sealed_confirm_digest_root": sealed_root_sha,
        },
    )
    return {
        "dataset_id": dataset_id,
        "repo_rel_dir": repo_rel_dir,
        "total_verified_parquet_subjects": n_subj,
        "all_git_lfs_sha256_verified": True,
        "window_samples_50hz": window_len,
        "purged_guard_moat_samples_50hz": guard_moat_samples,
        "min_observed_intra_subject_gap_samples": min_observed_gap,
        "fit_subjects": sorted(list(subj_sets[0])),
        "cal_subjects": sorted(list(subj_sets[1])),
        "val_subjects": sorted(list(subj_sets[2])),
        "confirm_holdout_subjects": sorted(list(subj_sets[3])),
        "fit_windows": len(dev_splits["fit"]),
        "cal_windows": len(dev_splits["cal"]),
        "val_windows": len(dev_splits["val"]),
        "confirm_holdout_subjects_count": len(sealed_confirm_subjects),
        "confirm_holdout_float_rows_parsed": 0,
        "zero_subject_overlap": True,
        "dev_manifest_rel": str(dev_p.relative_to(REPO_ROOT)),
        "dev_manifest_sha256": dev_sha,
        "confirm_manifest_rel": str(conf_p.relative_to(REPO_ROOT)),
        "confirm_manifest_sha256": conf_sha,
        "confirm_holdout_status": "SEALED_NOT_RUN",
    }


def main() -> None:
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    # Phase 1: Block all historical R1..R18 manifest directories during R19 manifest build
    hist_manifest_dirs = tuple(f"round{r}/manifests" for r in range(1, 19))
    with HoldoutZeroAccessMonitorR19(forbidden_substrings=hist_manifest_dirs) as build_mon:
        drug_cert = prepare_drug_373()
        steel_cert = prepare_steel_198()
        harth_cert = _verify_and_partition_dual_sensor_parquet_suite(
            dataset_id="DS-EXT-UCI-HARTH-779-EXT31",
            repo_rel_dir="datasets/external/uci_harth_779_hf",
            manifest_prefix="harth779",
            split_seed=1902779,
            split_counts={"fit": 7, "cal": 4, "val": 14, "confirm": 6},
            window_len=100,
            guard_moat_samples=400,
        )
        har70_cert = _verify_and_partition_dual_sensor_parquet_suite(
            dataset_id="DS-EXT-UCI-HAR70PLUS-780",
            repo_rel_dir="datasets/external/uci_har70plus_780_hf",
            manifest_prefix="har70plus780",
            split_seed=1902780,
            split_counts={"fit": 4, "cal": 2, "val": 8, "confirm": 4},
            window_len=100,
            guard_moat_samples=200,
        )
    build_audit = build_mon.export_audit_record(require_exited=True)
    assert build_audit["zero_holdout_access_verified"] is True

    # Verify zero subject alias overlap between HARTH (31 healthy adults) and HAR70+ (18 older adults)
    harth_all_subjs = set(
        harth_cert["fit_subjects"]
        + harth_cert["cal_subjects"]
        + harth_cert["val_subjects"]
        + harth_cert["confirm_holdout_subjects"]
    )
    har70_all_subjs = set(
        har70_cert["fit_subjects"]
        + har70_cert["cal_subjects"]
        + har70_cert["val_subjects"]
        + har70_cert["confirm_holdout_subjects"]
    )
    assert len(harth_all_subjs) == 31 and len(har70_all_subjs) == 18
    assert len(harth_all_subjs & har70_all_subjs) == 0

    # Phase 2: Post-seal read-only verification of all 4 `dev` manifests under GLOBAL `"confirm_holdout"` hard-block!
    with HoldoutZeroAccessMonitorR19(forbidden_substrings=("confirm_holdout",)) as post_mon:
        for cert in (drug_cert, steel_cert, harth_cert, har70_cert):
            dev_p = REPO_ROOT / cert["dev_manifest_rel"]
            assert sha256_file(dev_p) == cert["dev_manifest_sha256"]
            loaded = json.loads(dev_p.read_text(encoding="utf-8"))
            assert set(loaded["splits"].keys()) == {"fit", "cal", "val"}
    post_audit = post_mon.export_audit_record(require_exited=True)
    assert post_audit["zero_holdout_access_verified"] is True

    report = {
        "round": "round19",
        "stage_ab_blind_anchor_commit": STAGE_AB_ANCHOR_COMMIT,
        "global_zero_overlap_verified": True,
        "cross_cohort_harth_vs_har70plus_subject_intersections": 0,
        "all_historical_r1_to_r18_manifests_unopened_during_build": build_audit,
        "post_seal_global_confirm_holdout_guard_verification": post_audit,
        "datasets": {
            "DS-EXT-UCI-DRUG-373": drug_cert,
            "DS-EXT-UCI-STEEL-FAULTS-198": steel_cert,
            "DS-EXT-UCI-HARTH-779-EXT31": harth_cert,
            "DS-EXT-UCI-HAR70PLUS-780": har70_cert,
        },
    }
    cert_path = AUDIT_DIR / "R19_split_verification_report.json"
    cert_sha = _write_json(cert_path, report)
    print("R19_SPLIT_VERIFICATION_REPORT_SHA256:", cert_sha)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
