#!/usr/bin/env python3
"""Prepare physically isolated, zero-overlap Dev/Calibration/Holdout splits and public certificates for Round R006."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import struct
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy.io as sio
from PIL import Image


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def hash_key(salt: str, entity_id: str) -> str:
    return hashlib.sha256(f"{salt}|{entity_id}".encode("utf-8")).hexdigest()


def prepare_exp1_qsm(raw_dir: Path, dev_dir: Path, ho_dir: Path, wt_r006: Path) -> dict:
    """Zenodo 6981485 3D LiDAR Tree QSMs grouped strictly by unique physical stem/tree ID."""
    qsm_zip = raw_dir / "qsm_zenodo6981485" / "QSMs.zip"
    assert qsm_zip.exists(), f"Missing {qsm_zip}"

    stem_groups: dict[str, list[dict]] = defaultdict(list)
    with zipfile.ZipFile(qsm_zip) as zf:
        names = sorted([n for n in zf.namelist() if n.endswith(".mat")])
        for name in names:
            raw = zf.read(name)
            file_sha = sha256_bytes(raw)
            base = Path(name).stem  # e.g. ALBLAC_1082
            parts = base.split("_")
            species = parts[0]
            stem_tag = parts[-1]
            mat = sio.loadmat(io.BytesIO(raw), simplify_cells=True)
            cyl = mat["cylinder"]
            n_cyl = int(len(cyl["radius"]))
            parents = np.asarray(cyl["parent"], dtype=np.int64).reshape(-1)
            # Count leaves in cylinder tree (1-indexed parent in TreeQSM, 0 = root)
            has_child = set(int(p) for p in parents if int(p) > 0)
            n_leaves = sum(1 for idx in range(1, n_cyl + 1) if idx not in has_child)
            stem_groups[stem_tag].append(
                {
                    "zip_entry": name,
                    "tree_name": base,
                    "species": species,
                    "stem_tag": stem_tag,
                    "n_cylinders": n_cyl,
                    "n_leaves": n_leaves,
                    "admissible_ge_1024": bool(n_cyl >= 1024),
                    "file_sha256": file_sha,
                }
            )

    # Ensure strictly 1 physical tree entity per stem_tag (if duplicate stem_tag exists, keep primary largest-cylinder fit and group together)
    entities = []
    merged_duplicate_tags = 0
    for stem_tag, items in sorted(stem_groups.items()):
        if len(items) > 1:
            merged_duplicate_tags += len(items) - 1
        items_sorted = sorted(items, key=lambda x: (-x["n_cylinders"], x["tree_name"]))
        primary = dict(items_sorted[0])
        primary["physical_tree_id"] = f"STEM_{stem_tag}"
        primary["grouped_entries"] = [x["zip_entry"] for x in items_sorted]
        entities.append(primary)

    # Stratify admissible (>=1024 cylinders) and small (<1024) deterministically: 45% dev_train, 20% dev_cal, 35% holdout
    admissible = sorted([e for e in entities if e["admissible_ge_1024"]], key=lambda e: hash_key("R006-EXP1", e["physical_tree_id"]))
    smaller = sorted([e for e in entities if not e["admissible_ge_1024"]], key=lambda e: hash_key("R006-EXP1", e["physical_tree_id"]))

    dev_items, ho_items = [], []
    for cohort in (admissible, smaller):
        n = len(cohort)
        n_train = int(round(0.45 * n))
        n_cal = int(round(0.20 * n))
        for i, item in enumerate(cohort):
            rec = dict(item)
            if i < n_train:
                rec["role"] = "dev_train"
                dev_items.append(rec)
            elif i < n_train + n_cal:
                rec["role"] = "dev_cal"
                dev_items.append(rec)
            else:
                rec["role"] = "holdout"
                ho_items.append(rec)

    dev_ids = {x["physical_tree_id"] for x in dev_items}
    ho_ids = {x["physical_tree_id"] for x in ho_items}
    dev_shas = {x["file_sha256"] for x in dev_items}
    ho_shas = {x["file_sha256"] for x in ho_items}
    assert len(dev_ids & ho_ids) == 0
    assert len(dev_shas & ho_shas) == 0

    dev_path = dev_dir / "exp1_qsm_dev_manifest.json"
    ho_path = ho_dir / "exp1_qsm_holdout_manifest.json"
    dev_path.write_text(json.dumps({"split": "dev_only", "archive_rel": "qsm_zenodo6981485/QSMs.zip", "trees": dev_items}, indent=2) + "\n")
    ho_path.write_text(json.dumps({"split": "holdout_locked", "archive_rel": "qsm_zenodo6981485/QSMs.zip", "trees": ho_items}, indent=2) + "\n")

    cert = {
        "experiment": "R006-EXP1",
        "dataset": "Zenodo-6981485-3D-LiDAR-TreeQSM",
        "official_url": "https://zenodo.org/records/6981485",
        "license": "CC-BY-4.0",
        "independent_unit": "physical_tree_id (STEM_<tag>)",
        "raw_mat_files": sum(len(v) for v in stem_groups.values()),
        "merged_duplicate_stem_tags": merged_duplicate_tags,
        "unique_physical_trees": len(entities),
        "admissible_ge_1024_trees_total": len(admissible),
        "dev_train_trees": sum(1 for x in dev_items if x["role"] == "dev_train"),
        "dev_cal_trees": sum(1 for x in dev_items if x["role"] == "dev_cal"),
        "holdout_locked_trees": len(ho_items),
        "admissible_dev_train": sum(1 for x in dev_items if x["role"] == "dev_train" and x["admissible_ge_1024"]),
        "admissible_dev_cal": sum(1 for x in dev_items if x["role"] == "dev_cal" and x["admissible_ge_1024"]),
        "admissible_holdout": sum(1 for x in ho_items if x["admissible_ge_1024"]),
        "physical_tree_overlap": len(dev_ids & ho_ids),
        "file_sha256_overlap": len(dev_shas & ho_shas),
        "dev_manifest_sha256": sha256_bytes(dev_path.read_bytes()),
        "holdout_manifest_sha256": sha256_bytes(ho_path.read_bytes()),
    }
    (wt_r006 / "splits_exp1_cert.json").write_text(json.dumps(cert, indent=2) + "\n")
    return cert


def inspect_edf_header(edf_path: Path) -> dict:
    with open(edf_path, "rb") as f:
        hdr = f.read(256)
        nrec = int(hdr[236:244].decode("ascii").strip())
        dur = float(hdr[244:252].decode("ascii").strip())
        nsig = int(hdr[252:256].decode("ascii").strip())
        labels = [f.read(16).decode("ascii", errors="ignore").strip() for _ in range(nsig)]
        f.seek(256 + nsig * (16 + 80 + 8 + 8 + 8 + 8 + 8 + 80))
        samps = [int(f.read(8).decode("ascii").strip()) for _ in range(nsig)]
    eeg_idx = [i for i, lb in enumerate(labels) if "annotation" not in lb.lower()]
    fs_set = {int(round(samps[i] / dur)) for i in eeg_idx}
    return {
        "nrec": nrec,
        "record_duration_s": dur,
        "total_duration_s": nrec * dur,
        "n_eeg_channels": len(eeg_idx),
        "fs_hz": sorted(fs_set)[0] if len(fs_set) == 1 else -1,
    }


def prepare_exp2_eeg(raw_dir: Path, dev_dir: Path, ho_dir: Path, wt_r006: Path) -> dict:
    """PhysioNet EEGMMIDB v1.0.0 109 subjects grouped strictly by human subject ID."""
    eeg_root = raw_dir / "eegmmidb"
    valid_subjects = []
    excluded_protocol_mismatch = []

    for s in range(1, 110):
        sid = f"S{s:03d}"
        edf_p = eeg_root / sid / f"{sid}R04.edf"
        assert edf_p.exists(), f"Missing {edf_p}"
        meta = inspect_edf_header(edf_p)
        fsha = sha256_bytes(edf_p.read_bytes())
        # Pre-fixed uniform sampling gate: 64 EEG channels, 160 Hz, total_duration >= 120 s
        if meta["n_eeg_channels"] == 64 and meta["fs_hz"] == 160 and meta["total_duration_s"] >= 120.0:
            # 6 deterministic non-overlapping 4s segments at [8, 28, 48, 68, 88, 108] seconds
            valid_subjects.append(
                {
                    "subject_id": sid,
                    "edf_rel": f"eegmmidb/{sid}/{sid}R04.edf",
                    "fs_hz": 160,
                    "n_eeg_channels": 64,
                    "total_duration_s": meta["total_duration_s"],
                    "segment_starts_s": [8.0, 28.0, 48.0, 68.0, 88.0, 108.0],
                    "segment_len_s": 4.0,
                    "file_sha256": fsha,
                }
            )
        else:
            excluded_protocol_mismatch.append({"subject_id": sid, **meta})

    valid_subjects.sort(key=lambda x: hash_key("R006-EXP2", x["subject_id"]))
    n = len(valid_subjects)
    n_train = int(round(0.50 * n))
    n_cal = int(round(0.20 * n))

    dev_items, ho_items = [], []
    for i, item in enumerate(valid_subjects):
        rec = dict(item)
        if i < n_train:
            rec["role"] = "dev_train"
            dev_items.append(rec)
        elif i < n_train + n_cal:
            rec["role"] = "dev_cal"
            dev_items.append(rec)
        else:
            rec["role"] = "holdout"
            ho_items.append(rec)

    dev_sids = {x["subject_id"] for x in dev_items}
    ho_sids = {x["subject_id"] for x in ho_items}
    dev_shas = {x["file_sha256"] for x in dev_items}
    ho_shas = {x["file_sha256"] for x in ho_items}
    assert len(dev_sids & ho_sids) == 0
    assert len(dev_shas & ho_shas) == 0

    dev_path = dev_dir / "exp2_eeg_dev_manifest.json"
    ho_path = ho_dir / "exp2_eeg_holdout_manifest.json"
    dev_path.write_text(json.dumps({"split": "dev_only", "subjects": dev_items}, indent=2) + "\n")
    ho_path.write_text(json.dumps({"split": "holdout_locked", "subjects": ho_items}, indent=2) + "\n")

    cert = {
        "experiment": "R006-EXP2",
        "dataset": "PhysioNet-EEGMMIDB-v1.0.0",
        "official_url": "https://physionet.org/content/eegmmidb/1.0.0/",
        "license": "ODC-By-1.0",
        "independent_unit": "human_subject_id (S001..S109)",
        "total_official_subjects_checked": 109,
        "excluded_non160hz_or_short_subjects": [x["subject_id"] for x in excluded_protocol_mismatch],
        "valid_160hz_64ch_subjects": n,
        "dev_train_subjects": sum(1 for x in dev_items if x["role"] == "dev_train"),
        "dev_cal_subjects": sum(1 for x in dev_items if x["role"] == "dev_cal"),
        "holdout_locked_subjects": len(ho_items),
        "segments_per_subject": 6,
        "subject_overlap": len(dev_sids & ho_sids),
        "file_sha256_overlap": len(dev_shas & ho_shas),
        "dev_manifest_sha256": sha256_bytes(dev_path.read_bytes()),
        "holdout_manifest_sha256": sha256_bytes(ho_path.read_bytes()),
    }
    (wt_r006 / "splits_exp2_cert.json").write_text(json.dumps(cert, indent=2) + "\n")
    return cert


def prepare_exp3_cadwalk(raw_dir: Path, dev_dir: Path, ho_dir: Path, wt_r006: Path) -> dict:
    """Zenodo 1265420 CAD WALK 55 participants grouped strictly by human participant ID."""
    cw_zip = raw_dir / "cadwalk_zenodo1265420" / "CAD_WALK_Healthy_Controls_Dataset.zip"
    assert cw_zip.exists(), f"Missing {cw_zip}"

    subj_files: dict[str, list[str]] = defaultdict(list)
    with zipfile.ZipFile(cw_zip) as zf:
        for name in sorted(zf.namelist()):
            if name.endswith(".nii"):
                parts = name.split("/")
                sid = parts[1]  # C01..C55
                subj_files[sid].append(name)

        participants = []
        for sid, files in sorted(subj_files.items()):
            # Pre-fixed 4 canonical trials per participant (left_01, left_02, right_01, right_02)
            canonical = [
                f"HealthyControls/{sid}/left_foot_trial_01.nii",
                f"HealthyControls/{sid}/left_foot_trial_02.nii",
                f"HealthyControls/{sid}/right_foot_trial_01.nii",
                f"HealthyControls/{sid}/right_foot_trial_02.nii",
            ]
            canonical = [c for c in canonical if c in files]
            assert len(canonical) == 4, f"Missing canonical trials for {sid}"
            shas = []
            shapes = []
            for c in canonical:
                buf = zf.read(c)
                shas.append(sha256_bytes(buf))
                dims = struct.unpack("<8h", buf[40:56])
                shapes.append([int(dims[1]), int(dims[2]), int(dims[3])])
            participants.append(
                {
                    "participant_id": sid,
                    "total_available_trials": len(files),
                    "canonical_trials": canonical,
                    "canonical_shapes": shapes,
                    "canonical_sha256s": shas,
                }
            )

    assert len(participants) == 55, f"Expected 55 participants, got {len(participants)}"
    participants.sort(key=lambda x: hash_key("R006-EXP3", x["participant_id"]))

    # Exact Stage 3 split: 22 dev_train, 11 dev_cal, 22 holdout_locked
    dev_items, ho_items = [], []
    for i, item in enumerate(participants):
        rec = dict(item)
        if i < 22:
            rec["role"] = "dev_train"
            dev_items.append(rec)
        elif i < 33:
            rec["role"] = "dev_cal"
            dev_items.append(rec)
        else:
            rec["role"] = "holdout"
            ho_items.append(rec)

    dev_pids = {x["participant_id"] for x in dev_items}
    ho_pids = {x["participant_id"] for x in ho_items}
    dev_shas = {s for x in dev_items for s in x["canonical_sha256s"]}
    ho_shas = {s for x in ho_items for s in x["canonical_sha256s"]}
    assert len(dev_pids & ho_pids) == 0
    assert len(dev_shas & ho_shas) == 0

    dev_path = dev_dir / "exp3_cadwalk_dev_manifest.json"
    ho_path = ho_dir / "exp3_cadwalk_holdout_manifest.json"
    dev_path.write_text(
        json.dumps(
            {
                "split": "dev_only",
                "archive_rel": "cadwalk_zenodo1265420/CAD_WALK_Healthy_Controls_Dataset.zip",
                "participants": dev_items,
            },
            indent=2,
        )
        + "\n"
    )
    ho_path.write_text(
        json.dumps(
            {
                "split": "holdout_locked",
                "archive_rel": "cadwalk_zenodo1265420/CAD_WALK_Healthy_Controls_Dataset.zip",
                "participants": ho_items,
            },
            indent=2,
        )
        + "\n"
    )

    cert = {
        "experiment": "R006-EXP3",
        "dataset": "Zenodo-1265420-CAD-WALK-Healthy-Controls-v1.0",
        "official_url": "https://zenodo.org/records/1265420",
        "license": "CC-BY-4.0",
        "independent_unit": "human_participant_id (C01..C55, bilateral & multi-trial clustered)",
        "total_participants": 55,
        "dev_train_participants": 22,
        "dev_cal_participants": 11,
        "holdout_locked_participants": 22,
        "canonical_trials_per_participant": 4,
        "participant_overlap": len(dev_pids & ho_pids),
        "trial_sha256_overlap": len(dev_shas & ho_shas),
        "dev_manifest_sha256": sha256_bytes(dev_path.read_bytes()),
        "holdout_manifest_sha256": sha256_bytes(ho_path.read_bytes()),
    }
    (wt_r006 / "splits_exp3_cert.json").write_text(json.dumps(cert, indent=2) + "\n")
    return cert


def prepare_exp4_gtsrb(raw_dir: Path, dev_dir: Path, ho_dir: Path, wt_r006: Path) -> dict:
    """GTSRB official physical traffic-sign tracklets (1 canonical frame per physical tracklet, 48x48x3 ROI)."""
    gt_root = raw_dir / "gtsrb" / "tracklets_extracted"
    roi_cache = raw_dir / "gtsrb" / "rois_48x48"
    roi_cache.mkdir(parents=True, exist_ok=True)

    by_class: dict[int, list[dict]] = defaultdict(list)
    seen_roi_shas: set[str] = set()
    purged_exact_roi_dups = 0

    for c in range(43):
        cid = f"{c:05d}"
        cdir = gt_root / cid
        csv_p = cdir / f"GT-{cid}.csv"
        assert csv_p.exists(), f"Missing {csv_p}"
        gt_rows = {}
        with open(csv_p, "r", encoding="utf-8") as f:
            rdr = csv.DictReader(f, delimiter=";")
            for row in rdr:
                gt_rows[row["Filename"]] = row

        ppms = sorted(cdir.glob("*.ppm"))
        for ppm in ppms:
            fn = ppm.name
            trk, fidx = ppm.stem.split("_")
            row = gt_rows[fn]
            x1, y1 = int(row["Roi.X1"]), int(row["Roi.Y1"])
            x2, y2 = int(row["Roi.X2"]), int(row["Roi.Y2"])
            cls_id = int(row["ClassId"])
            assert cls_id == c
            with Image.open(ppm) as im:
                im_rgb = im.convert("RGB")
                # Official GTSRB ROI coordinates are inclusive [x1..x2, y1..y2]
                crop = im_rgb.crop((x1, y1, x2 + 1, y2 + 1)).resize((48, 48), Image.Resampling.BILINEAR)
                arr = np.asarray(crop, dtype=np.uint8)
            roi_sha = sha256_bytes(arr.tobytes())
            if roi_sha in seen_roi_shas:
                purged_exact_roi_dups += 1
                continue
            seen_roi_shas.add(roi_sha)
            physical_track_id = f"C{c:02d}_T{trk}"
            npy_rel = f"gtsrb/rois_48x48/{physical_track_id}.npy"
            np.save(raw_dir / npy_rel, arr)
            by_class[c].append(
                {
                    "physical_track_id": physical_track_id,
                    "class_id": c,
                    "track_num": trk,
                    "frame_idx": int(fidx),
                    "orig_filename": f"{cid}/{fn}",
                    "roi_box": [x1, y1, x2, y2],
                    "roi_npy_rel": npy_rel,
                    "roi_sha256": roi_sha,
                }
            )

    # Class-stratified deterministic SHA-256 split: 35% dev_train, 15% dev_select, 25% dev_ltt_cal, 25% holdout
    dev_items, ho_items = [], []
    for c in range(43):
        items = sorted(by_class[c], key=lambda x: hash_key("R006-EXP4", x["physical_track_id"]))
        n = len(items)
        n_tr = max(1, int(round(0.35 * n)))
        n_sel = max(1, int(round(0.15 * n)))
        n_cal = max(1, int(round(0.25 * n)))
        # Ensure at least 1 holdout per class
        while n_tr + n_sel + n_cal >= n and n >= 4:
            if n_tr > n_cal:
                n_tr -= 1
            else:
                n_cal -= 1
        for i, item in enumerate(items):
            rec = dict(item)
            if i < n_tr:
                rec["role"] = "dev_train"
                dev_items.append(rec)
            elif i < n_tr + n_sel:
                rec["role"] = "dev_select"
                dev_items.append(rec)
            elif i < n_tr + n_sel + n_cal:
                rec["role"] = "dev_ltt_cal"
                dev_items.append(rec)
            else:
                rec["role"] = "holdout"
                ho_items.append(rec)

    dev_tids = {x["physical_track_id"] for x in dev_items}
    ho_tids = {x["physical_track_id"] for x in ho_items}
    dev_shas = {x["roi_sha256"] for x in dev_items}
    ho_shas = {x["roi_sha256"] for x in ho_items}
    assert len(dev_tids & ho_tids) == 0
    assert len(dev_shas & ho_shas) == 0

    dev_path = dev_dir / "exp4_gtsrb_dev_manifest.json"
    ho_path = ho_dir / "exp4_gtsrb_holdout_manifest.json"
    dev_path.write_text(json.dumps({"split": "dev_only", "tracklets": dev_items}, indent=2) + "\n")
    ho_path.write_text(json.dumps({"split": "holdout_locked", "tracklets": ho_items}, indent=2) + "\n")

    cert = {
        "experiment": "R006-EXP4",
        "dataset": "GTSRB-Official-Physical-TrafficSign-Tracklets",
        "official_url": "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html",
        "independent_unit": "physical_traffic_sign_tracklet (C<class>_T<track>, 1 canonical frame per tracklet)",
        "classes": len(by_class),
        "total_unique_physical_tracklets": len(dev_items) + len(ho_items),
        "purged_exact_roi_dups": purged_exact_roi_dups,
        "dev_train_tracklets": sum(1 for x in dev_items if x["role"] == "dev_train"),
        "dev_select_tracklets": sum(1 for x in dev_items if x["role"] == "dev_select"),
        "dev_ltt_cal_tracklets": sum(1 for x in dev_items if x["role"] == "dev_ltt_cal"),
        "holdout_locked_tracklets": len(ho_items),
        "physical_track_overlap": len(dev_tids & ho_tids),
        "roi_sha256_overlap": len(dev_shas & ho_shas),
        "dev_manifest_sha256": sha256_bytes(dev_path.read_bytes()),
        "holdout_manifest_sha256": sha256_bytes(ho_path.read_bytes()),
    }
    (wt_r006 / "splits_exp4_cert.json").write_text(json.dumps(cert, indent=2) + "\n")
    return cert


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-dir", required=True)
    ap.add_argument("--worktree", required=True)
    args = ap.parse_args()

    local_dir = Path(args.local_dir).resolve()
    wt = Path(args.worktree).resolve()
    raw_dir = local_dir / "datasets" / "r006_raw"
    dev_dir = local_dir / "splits" / "R006" / "dev_only"
    ho_dir = local_dir / "splits" / "R006" / "holdout_locked"
    wt_r006 = wt / "rounds" / "R006"

    dev_dir.mkdir(parents=True, exist_ok=True)
    ho_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(ho_dir, 0o700)
    (wt_r006 / "scripts").mkdir(parents=True, exist_ok=True)

    c1 = prepare_exp1_qsm(raw_dir, dev_dir, ho_dir, wt_r006)
    print("EXP1 CERT:", json.dumps(c1, indent=2))
    c2 = prepare_exp2_eeg(raw_dir, dev_dir, ho_dir, wt_r006)
    print("EXP2 CERT:", json.dumps(c2, indent=2))
    c3 = prepare_exp3_cadwalk(raw_dir, dev_dir, ho_dir, wt_r006)
    print("EXP3 CERT:", json.dumps(c3, indent=2))
    c4 = prepare_exp4_gtsrb(raw_dir, dev_dir, ho_dir, wt_r006)
    print("EXP4 CERT:", json.dumps(c4, indent=2))


if __name__ == "__main__":
    main()
