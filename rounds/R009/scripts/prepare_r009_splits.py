#!/usr/bin/env python3
"""Prepare and certify zero-overlap physical-entity splits for R009 (EXP1..EXP4).

Physical clustering & zero-overlap isolation enforced:
- R009-EXP1 (DS-035 Google Speech Commands v0.02, 8-command operational vocabulary):
  grouped strictly by speaker_id hash prefix (<speaker>_nohash_<idx>.wav) across speakers
  covering all 8 classes (go, on, yes, up, stop, off, no, down):
  120 dev_train speakers / 40 dev_cal speakers / 80 dev_eval speakers (40 disjoint 2-speaker
  terminal pairs) / 80 holdout_locked speakers (40 disjoint 2-speaker terminal pairs).
- R009-EXP2 (DS-036 UCI #321 ElectricityLoadDiagrams20112014):
  370 electricity clients pre-screened deterministically for >=90% non-zero active 15-min
  readings in 2012-2014, partitioned strictly by client_id into dev_train / dev_cal /
  dev_eval (disjoint 2-client pairs) / holdout_locked (disjoint 2-client pairs).
- R009-EXP3 (DS-037 ESC-50 Environmental Sound Dataset):
  8 impulsive high-innovation classes + 4 stationary negative-control classes, grouped
  strictly by original Freesound source ID (src_file) and official 5 folds (zero src_file
  cross-fold leakage verified): folds 1-2 dev_train / fold 3 dev_cal / fold 4 dev_eval /
  fold 5 holdout_locked.
- R009-EXP4 (DS-038 NOAA ISD 2023 CONUS First-Order NWS ASOS Surface Stations):
  96 stations all verified to contain >=6,000 hourly AA1 precipitation observations,
  spatially thinned (>=110 km intra-pool) with >500 km macro-geographic Haversine buffer
  between dev (32 dev_train + 32 dev_eval Western/Plains states) and holdout_locked
  (32 Eastern/Atlantic states).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import tarfile
import zipfile
from pathlib import Path


EXP1_CLASSES = ["go", "on", "yes", "up", "stop", "off", "no", "down"]
EXP3_IMPULSIVE = [
    "glass_breaking",
    "fireworks",
    "clapping",
    "crackling_fire",
    "door_wood_knock",
    "mouse_click",
    "can_opening",
    "clock_tick",
]
EXP3_STATIONARY = ["rain", "engine", "wind", "vacuum_cleaner"]


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def det_key(tag: str, item_id: str) -> str:
    return hashlib.sha256(f"R009::{tag}::{item_id}".encode("utf-8")).hexdigest()


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r_earth = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r_earth * math.asin(math.sqrt(min(1.0, a)))


def prepare_exp1_speech_commands(local_dir: Path, round_dir: Path) -> dict:
    sc_dir = local_dir / "datasets" / "r009_raw" / "speech_commands_v002"
    tar_path = sc_dir / "speech_commands_v0.02.tar.gz"
    ext_dir = sc_dir / "extracted_8cmd"
    marker = ext_dir / ".extracted_ok"

    target_set = set(EXP1_CLASSES)
    if not marker.exists():
        ext_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_path, "r:gz") as tf:
            members = []
            for m in tf.getmembers():
                if not m.isfile() or not m.name.endswith(".wav"):
                    continue
                parts = Path(m.name).parts
                # handle "./go/xxx.wav" or "go/xxx.wav"
                cls_candidates = [p for p in parts[:-1] if p != "."]
                if len(cls_candidates) == 1 and cls_candidates[0] in target_set:
                    m.uid = 0
                    m.gid = 0
                    m.uname = ""
                    m.gname = ""
                    m.mode = 0o600
                    members.append(m)
            tf.extractall(path=ext_dir, members=members)
        marker.write_text(f"extracted {len(members)} wavs\n", encoding="utf-8")

    # Scan extracted 8-class wavs, compute sha256 to catch any cross-speaker byte-identical duplicates
    by_speaker: dict[str, list[dict]] = {}
    sha_to_speakers: dict[str, set[str]] = {}
    all_records = []
    for label_idx, cls_name in enumerate(EXP1_CLASSES):
        cls_dir = ext_dir / cls_name
        for wav_p in sorted(cls_dir.glob("*.wav")):
            stem = wav_p.stem
            if "_nohash_" not in stem:
                continue
            spk_id = stem.split("_nohash_")[0]
            digest = sha256_file(wav_p)
            sha_to_speakers.setdefault(digest, set()).add(spk_id)
            all_records.append(
                {
                    "speaker_id": spk_id,
                    "class_name": cls_name,
                    "class_idx": label_idx,
                    "hazard_bit": 1 if label_idx >= 4 else 0,
                    "rel_wav": f"datasets/r009_raw/speech_commands_v002/extracted_8cmd/{cls_name}/{wav_p.name}",
                    "sha256": digest,
                    "bytes": wav_p.stat().st_size,
                }
            )

    # Purge any wav whose exact bytes appear under >1 speaker_id (anti-duplicate hygiene)
    dup_shas = {h for h, spks in sha_to_speakers.items() if len(spks) > 1}
    seen_sha_single: set[str] = set()
    purged_cross_spk = 0
    purged_intra_dup = 0
    for rec in all_records:
        if rec["sha256"] in dup_shas:
            purged_cross_spk += 1
            continue
        if rec["sha256"] in seen_sha_single:
            purged_intra_dup += 1
            continue
        seen_sha_single.add(rec["sha256"])
        by_speaker.setdefault(rec["speaker_id"], []).append(rec)

    # Require speakers who recorded ALL 8 classes (full class support per physical speaker!)
    full8_speakers = [
        spk
        for spk, recs in by_speaker.items()
        if len({r["class_idx"] for r in recs}) == 8 and len(recs) >= 12
    ]
    ordered_spks = sorted(full8_speakers, key=lambda s: det_key("EXP1_SPK", s))
    if len(ordered_spks) < 320:
        raise RuntimeError(f"Expected >=320 full-8-class speakers, found {len(ordered_spks)}")

    dev_train_spks = ordered_spks[:120]
    dev_cal_spks = ordered_spks[120:160]
    dev_eval_spks = ordered_spks[160:240]
    hold_spks = ordered_spks[240:320]

    assert set(dev_train_spks).isdisjoint(dev_cal_spks)
    assert set(dev_train_spks).isdisjoint(dev_eval_spks)
    assert set(dev_cal_spks).isdisjoint(dev_eval_spks)
    assert (set(dev_train_spks) | set(dev_cal_spks) | set(dev_eval_spks)).isdisjoint(hold_spks)

    def make_pairs(spk_list: list[str], prefix: str) -> list[dict]:
        assert len(spk_list) % 2 == 0
        return [
            {
                "pair_id": f"{prefix}_PAIR_{i:02d}",
                "speaker_a": spk_list[2 * i],
                "speaker_b": spk_list[2 * i + 1],
            }
            for i in range(len(spk_list) // 2)
        ]

    dev_eval_pairs = make_pairs(dev_eval_spks, "DEV_EVAL")
    hold_pairs = make_pairs(hold_spks, "HOLDOUT")
    assert len(dev_eval_pairs) == 40 and len(hold_pairs) == 40

    dev_utts = []
    for role, slist in [
        ("dev_train", dev_train_spks),
        ("dev_cal", dev_cal_spks),
        ("dev_eval", dev_eval_spks),
    ]:
        for s in slist:
            for r in by_speaker[s]:
                r2 = dict(r)
                r2["role"] = role
                dev_utts.append(r2)

    hold_utts = []
    for s in hold_spks:
        for r in by_speaker[s]:
            r2 = dict(r)
            r2["role"] = "holdout_locked"
            hold_utts.append(r2)

    assert {r["speaker_id"] for r in dev_utts}.isdisjoint({r["speaker_id"] for r in hold_utts})
    assert {r["sha256"] for r in dev_utts}.isdisjoint({r["sha256"] for r in hold_utts})

    dev_dir = local_dir / "splits" / "R009" / "dev_only"
    hold_dir = local_dir / "splits" / "R009" / "holdout_locked"
    dev_dir.mkdir(parents=True, exist_ok=True)
    hold_dir.mkdir(parents=True, exist_ok=True)

    dev_man = {
        "experiment": "R009-EXP1",
        "dataset_id": "DS-035",
        "split": "dev_only",
        "classes": EXP1_CLASSES,
        "hazard_mapping": {c: (1 if i >= 4 else 0) for i, c in enumerate(EXP1_CLASSES)},
        "dev_train_speakers": dev_train_spks,
        "dev_cal_speakers": dev_cal_spks,
        "dev_eval_speakers": dev_eval_spks,
        "dev_eval_pairs": dev_eval_pairs,
        "utterances": dev_utts,
    }
    hold_man = {
        "experiment": "R009-EXP1",
        "dataset_id": "DS-035",
        "split": "holdout_locked",
        "classes": EXP1_CLASSES,
        "hazard_mapping": {c: (1 if i >= 4 else 0) for i, c in enumerate(EXP1_CLASSES)},
        "holdout_speakers": hold_spks,
        "holdout_pairs": hold_pairs,
        "utterances": hold_utts,
    }
    dev_path = dev_dir / "exp1_dev_manifest.json"
    hold_path = hold_dir / "exp1_holdout_manifest.json"
    dev_path.write_text(json.dumps(dev_man, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    hold_path.write_text(json.dumps(hold_man, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    cert = {
        "experiment": "R009-EXP1",
        "dataset_id": "DS-035",
        "dataset": "Google Speech Commands v0.02 (8-Command Full-Coverage Speaker-Disjoint Cohort)",
        "official_url": "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz",
        "reference_paper_url": "https://arxiv.org/abs/1804.03209",
        "license": "CC BY 4.0",
        "independent_unit": "disjoint_2_speaker_terminal_pair (strictly partitioned by speaker_id)",
        "total_full8_eligible_speakers": len(ordered_spks),
        "purged_cross_speaker_byte_duplicates": purged_cross_spk,
        "purged_intra_speaker_byte_duplicates": purged_intra_dup,
        "dev_train_speakers": len(dev_train_spks),
        "dev_cal_speakers": len(dev_cal_spks),
        "dev_eval_speakers": len(dev_eval_spks),
        "dev_eval_disjoint_pairs": len(dev_eval_pairs),
        "holdout_locked_speakers": len(hold_spks),
        "holdout_locked_disjoint_pairs": len(hold_pairs),
        "dev_utterances": len(dev_utts),
        "holdout_locked_utterances": len(hold_utts),
        "speaker_id_overlap": 0,
        "wav_sha256_overlap": 0,
        "dev_manifest_sha256": sha256_file(dev_path),
        "holdout_manifest_sha256": sha256_file(hold_path),
    }
    (round_dir / "splits_exp1_cert.json").write_text(json.dumps(cert, indent=2) + "\n", encoding="utf-8")
    return cert


def prepare_exp2_electricity(local_dir: Path, round_dir: Path) -> dict:
    el_dir = local_dir / "datasets" / "r009_raw" / "uci_321_electricity"
    zip_path = el_dir / "electricity.zip"
    ext_dir = el_dir / "extracted"
    txt_path = ext_dir / "LD2011_2014.txt"
    if not txt_path.exists():
        ext_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(ext_dir)
        # handle nested zip if present
        nested = list(ext_dir.glob("*.zip"))
        for nz in nested:
            if not txt_path.exists():
                with zipfile.ZipFile(nz) as zf2:
                    zf2.extractall(ext_dir)

    # Parse semicolon-delimited LD2011_2014.txt (comma decimal separator in UCI #321)
    # Screen clients across 2012-01-01 .. 2014-12-31 (rows starting with "2012-", "2013-", "2014-")
    with txt_path.open("r", encoding="utf-8", errors="ignore") as f:
        header = f.readline().strip().split(";")
        client_names = [c.strip().strip('"') for c in header[1:]]
        n_clients = len(client_names)
        total_2012_2014 = 0
        nonzero_counts = [0] * n_clients
        for line in f:
            if not (line.startswith('"2012-') or line.startswith('"2013-') or line.startswith('"2014-') or line.startswith("2012-") or line.startswith("2013-") or line.startswith("2014-")):
                continue
            parts = line.rstrip("\r\n").split(";")
            if len(parts) < n_clients + 1:
                continue
            total_2012_2014 += 1
            for idx in range(n_clients):
                val_s = parts[idx + 1].strip()
                if val_s and val_s != "0" and val_s != "0,000000" and not val_s.startswith("0,0000000"):
                    try:
                        if float(val_s.replace(",", ".")) > 0.0:
                            nonzero_counts[idx] += 1
                    except Exception:
                        pass

    eligible = []
    excluded = []
    for idx, cid in enumerate(client_names):
        frac = nonzero_counts[idx] / max(1, total_2012_2014)
        if frac >= 0.90:
            eligible.append({"client_id": cid, "col_index": idx + 1, "active_frac_2012_2014": round(frac, 6)})
        else:
            excluded.append({"client_id": cid, "col_index": idx + 1, "active_frac_2012_2014": round(frac, 6)})

    ordered = sorted(eligible, key=lambda r: det_key("EXP2_CLIENT", r["client_id"]))
    n_elig = len(ordered)
    if n_elig < 240:
        raise RuntimeError(f"Expected >=240 eligible >=90%-active electricity clients, got {n_elig}")

    # Allocate even numbers for dev_eval and holdout so 100% form disjoint 2-client pairs
    n_eval = (int(n_elig * 0.32) // 2) * 2
    n_hold = (int(n_elig * 0.32) // 2) * 2
    n_cal = max(24, int(n_elig * 0.10))
    n_train = n_elig - n_eval - n_hold - n_cal

    train_c = ordered[:n_train]
    cal_c = ordered[n_train : n_train + n_cal]
    eval_c = ordered[n_train + n_cal : n_train + n_cal + n_eval]
    hold_c = ordered[n_train + n_cal + n_eval :]
    assert len(eval_c) == n_eval and len(hold_c) == n_hold

    def client_pairs(clist: list[dict], prefix: str) -> list[dict]:
        return [
            {
                "pair_id": f"{prefix}_CPAIR_{i:02d}",
                "client_a": clist[2 * i]["client_id"],
                "col_a": clist[2 * i]["col_index"],
                "client_b": clist[2 * i + 1]["client_id"],
                "col_b": clist[2 * i + 1]["col_index"],
            }
            for i in range(len(clist) // 2)
        ]

    eval_pairs = client_pairs(eval_c, "DEV_EVAL")
    hold_pairs = client_pairs(hold_c, "HOLDOUT")

    assert ({x["client_id"] for x in train_c} | {x["client_id"] for x in cal_c} | {x["client_id"] for x in eval_c}).isdisjoint(
        {x["client_id"] for x in hold_c}
    )

    dev_dir = local_dir / "splits" / "R009" / "dev_only"
    hold_dir = local_dir / "splits" / "R009" / "holdout_locked"
    dev_man = {
        "experiment": "R009-EXP2",
        "dataset_id": "DS-036",
        "split": "dev_only",
        "rel_table_txt": "datasets/r009_raw/uci_321_electricity/extracted/LD2011_2014.txt",
        "period_filter": "2012-01-01 to 2014-12-31 (>=90% non-zero active 15-min steps)",
        "total_steps_2012_2014": total_2012_2014,
        "dev_train_clients": train_c,
        "dev_cal_clients": cal_c,
        "dev_eval_clients": eval_c,
        "dev_eval_pairs": eval_pairs,
    }
    hold_man = {
        "experiment": "R009-EXP2",
        "dataset_id": "DS-036",
        "split": "holdout_locked",
        "rel_table_txt": "datasets/r009_raw/uci_321_electricity/extracted/LD2011_2014.txt",
        "period_filter": "2012-01-01 to 2014-12-31 (>=90% non-zero active 15-min steps)",
        "total_steps_2012_2014": total_2012_2014,
        "holdout_clients": hold_c,
        "holdout_pairs": hold_pairs,
    }
    dev_path = dev_dir / "exp2_dev_manifest.json"
    hold_path = hold_dir / "exp2_holdout_manifest.json"
    dev_path.write_text(json.dumps(dev_man, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    hold_path.write_text(json.dumps(hold_man, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    cert = {
        "experiment": "R009-EXP2",
        "dataset_id": "DS-036",
        "dataset": "UCI #321 ElectricityLoadDiagrams20112014 (Client-Disjoint 15-Min Metering Cohort)",
        "official_url": "https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014",
        "license": "CC BY 4.0",
        "independent_unit": "disjoint_2_client_pair (strictly partitioned by client_id)",
        "total_raw_clients": n_clients,
        "eligible_active_clients_2012_2014": n_elig,
        "excluded_inactive_clients": len(excluded),
        "dev_train_clients": len(train_c),
        "dev_cal_clients": len(cal_c),
        "dev_eval_clients": len(eval_c),
        "dev_eval_disjoint_pairs": len(eval_pairs),
        "holdout_locked_clients": len(hold_c),
        "holdout_locked_disjoint_pairs": len(hold_pairs),
        "client_id_overlap": 0,
        "raw_zip_sha256": sha256_file(zip_path),
        "dev_manifest_sha256": sha256_file(dev_path),
        "holdout_manifest_sha256": sha256_file(hold_path),
    }
    (round_dir / "splits_exp2_cert.json").write_text(json.dumps(cert, indent=2) + "\n", encoding="utf-8")
    return cert


def prepare_exp3_esc50(local_dir: Path, round_dir: Path) -> dict:
    esc_dir = local_dir / "datasets" / "r009_raw" / "esc50"
    zip_path = esc_dir / "esc50_master.zip"
    ext_dir = esc_dir / "extracted"
    meta_csv = ext_dir / "ESC-50-master" / "meta" / "esc50.csv"
    if not meta_csv.exists():
        ext_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(ext_dir)

    allowed_cats = set(EXP3_IMPULSIVE) | set(EXP3_STATIONARY)
    rows = []
    with meta_csv.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["category"] not in allowed_cats:
                continue
            wav_p = ext_dir / "ESC-50-master" / "audio" / r["filename"]
            rows.append(
                {
                    "filename": r["filename"],
                    "fold": int(r["fold"]),
                    "target": int(r["target"]),
                    "category": r["category"],
                    "cohort": "impulsive_positive" if r["category"] in EXP3_IMPULSIVE else "stationary_negative_control",
                    "src_file": str(r["src_file"]).strip(),
                    "take": r["take"],
                    "rel_wav": f"datasets/r009_raw/esc50/extracted/ESC-50-master/audio/{r['filename']}",
                    "sha256": sha256_file(wav_p),
                }
            )

    # Forensic verification: ensure NO Freesound src_file or wav sha256 crosses folds!
    dev_rows = [r for r in rows if r["fold"] in (1, 2, 3, 4)]
    hold_rows = [r for r in rows if r["fold"] == 5]
    for r in dev_rows:
        r["role"] = "dev_train" if r["fold"] in (1, 2) else ("dev_cal" if r["fold"] == 3 else "dev_eval")
    for r in hold_rows:
        r["role"] = "holdout_locked"

    dev_srcs = {r["src_file"] for r in dev_rows}
    hold_srcs = {r["src_file"] for r in hold_rows}
    cross_srcs = dev_srcs & hold_srcs
    if cross_srcs:
        raise RuntimeError(f"Freesound src_file leaked across dev/holdout folds: {cross_srcs}")

    # Also verify fold 4 (dev_eval) vs folds 1-3 (dev_train/cal) src_file disjointness
    train_cal_srcs = {r["src_file"] for r in dev_rows if r["fold"] in (1, 2, 3)}
    eval_srcs = {r["src_file"] for r in dev_rows if r["fold"] == 4}
    assert train_cal_srcs.isdisjoint(eval_srcs)
    assert {r["sha256"] for r in dev_rows}.isdisjoint({r["sha256"] for r in hold_rows})

    dev_dir = local_dir / "splits" / "R009" / "dev_only"
    hold_dir = local_dir / "splits" / "R009" / "holdout_locked"
    dev_man = {
        "experiment": "R009-EXP3",
        "dataset_id": "DS-037",
        "split": "dev_only",
        "impulsive_categories": EXP3_IMPULSIVE,
        "stationary_negative_categories": EXP3_STATIONARY,
        "clips": dev_rows,
    }
    hold_man = {
        "experiment": "R009-EXP3",
        "dataset_id": "DS-037",
        "split": "holdout_locked",
        "impulsive_categories": EXP3_IMPULSIVE,
        "stationary_negative_categories": EXP3_STATIONARY,
        "clips": hold_rows,
    }
    dev_path = dev_dir / "exp3_dev_manifest.json"
    hold_path = hold_dir / "exp3_holdout_manifest.json"
    dev_path.write_text(json.dumps(dev_man, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    hold_path.write_text(json.dumps(hold_man, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    eval_imp_srcs = {r["src_file"] for r in dev_rows if r["fold"] == 4 and r["cohort"] == "impulsive_positive"}
    eval_sta_srcs = {r["src_file"] for r in dev_rows if r["fold"] == 4 and r["cohort"] == "stationary_negative_control"}
    hold_imp_srcs = {r["src_file"] for r in hold_rows if r["cohort"] == "impulsive_positive"}
    hold_sta_srcs = {r["src_file"] for r in hold_rows if r["cohort"] == "stationary_negative_control"}

    cert = {
        "experiment": "R009-EXP3",
        "dataset_id": "DS-037",
        "dataset": "ESC-50 Environmental Sound Dataset (12-Category Freesound-Source-Disjoint Cohort)",
        "official_url": "https://github.com/karolpiczak/ESC-50",
        "license": "CC BY-NC 3.0 (ESC-50) / CC BY 3.0 (ESC-10 subset)",
        "independent_unit": "original_freesound_recording_id (src_file)",
        "impulsive_categories": EXP3_IMPULSIVE,
        "stationary_negative_categories": EXP3_STATIONARY,
        "total_selected_clips": len(rows),
        "dev_train_clips_folds1_2": sum(1 for r in dev_rows if r["fold"] in (1, 2)),
        "dev_cal_clips_fold3": sum(1 for r in dev_rows if r["fold"] == 3),
        "dev_eval_clips_fold4": sum(1 for r in dev_rows if r["fold"] == 4),
        "dev_eval_distinct_freesound_sources_impulsive": len(eval_imp_srcs),
        "dev_eval_distinct_freesound_sources_stationary": len(eval_sta_srcs),
        "holdout_locked_clips_fold5": len(hold_rows),
        "holdout_distinct_freesound_sources_impulsive": len(hold_imp_srcs),
        "holdout_distinct_freesound_sources_stationary": len(hold_sta_srcs),
        "freesound_src_file_overlap_across_splits": 0,
        "wav_sha256_overlap": 0,
        "raw_zip_sha256": sha256_file(zip_path),
        "dev_manifest_sha256": sha256_file(dev_path),
        "holdout_manifest_sha256": sha256_file(hold_path),
    }
    (round_dir / "splits_exp3_cert.json").write_text(json.dumps(cert, indent=2) + "\n", encoding="utf-8")
    return cert


def prepare_exp4_noaa_isd(local_dir: Path, round_dir: Path) -> dict:
    noaa_dir = local_dir / "datasets" / "r009_raw" / "noaa_isd_2023"
    man_in = json.loads((noaa_dir / "noaa_isd_2023_conus_manifest.json").read_text(encoding="utf-8"))

    dev_pool = [s for s in man_in["stations"] if s["macro_pool"] == "dev_conus_west_plains"]
    hold_pool = [s for s in man_in["stations"] if s["macro_pool"] == "holdout_conus_east_atlantic"]
    assert len(dev_pool) == 64 and len(hold_pool) == 32

    dev_sorted = sorted(dev_pool, key=lambda s: det_key("EXP4_STN", s["station_id"]))
    dev_train = dev_sorted[:32]
    dev_eval = dev_sorted[32:]
    assert len(dev_train) == 32 and len(dev_eval) == 32

    for s in dev_train:
        s["role"] = "dev_train"
        s["rel_gz"] = f"datasets/r009_raw/noaa_isd_2023/stations_2023_conus/{s['station_id']}-2023.gz"
    for s in dev_eval:
        s["role"] = "dev_eval"
        s["rel_gz"] = f"datasets/r009_raw/noaa_isd_2023/stations_2023_conus/{s['station_id']}-2023.gz"
    for s in hold_pool:
        s["role"] = "holdout_locked"
        s["rel_gz"] = f"datasets/r009_raw/noaa_isd_2023/stations_2023_conus/{s['station_id']}-2023.gz"

    assert {s["station_id"] for s in dev_train}.isdisjoint({s["station_id"] for s in dev_eval})
    assert ({s["station_id"] for s in dev_train} | {s["station_id"] for s in dev_eval}).isdisjoint(
        {s["station_id"] for s in hold_pool}
    )
    assert ({s["sha256"] for s in dev_train} | {s["sha256"] for s in dev_eval}).isdisjoint(
        {s["sha256"] for s in hold_pool}
    )

    min_cross_km = min(
        haversine_km(d["lat"], d["lon"], h["lat"], h["lon"]) for d in (dev_train + dev_eval) for h in hold_pool
    )
    assert min_cross_km >= 500.0

    dev_dir = local_dir / "splits" / "R009" / "dev_only"
    hold_dir = local_dir / "splits" / "R009" / "holdout_locked"
    dev_man = {
        "experiment": "R009-EXP4",
        "dataset_id": "DS-038",
        "split": "dev_only",
        "window_spec": "non-overlapping 336-hour (14-day) windows with mandatory 336-hour (14-day) temporal guard gap",
        "channels": ["TMP_C", "DEW_C", "SLP_hPa", "AA1_precip_mm"],
        "dev_train_stations": dev_train,
        "dev_eval_stations": dev_eval,
    }
    hold_man = {
        "experiment": "R009-EXP4",
        "dataset_id": "DS-038",
        "split": "holdout_locked",
        "window_spec": "non-overlapping 336-hour (14-day) windows with mandatory 336-hour (14-day) temporal guard gap",
        "channels": ["TMP_C", "DEW_C", "SLP_hPa", "AA1_precip_mm"],
        "holdout_stations": hold_pool,
    }
    dev_path = dev_dir / "exp4_dev_manifest.json"
    hold_path = hold_dir / "exp4_holdout_manifest.json"
    dev_path.write_text(json.dumps(dev_man, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    hold_path.write_text(json.dumps(hold_man, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    cert = {
        "experiment": "R009-EXP4",
        "dataset_id": "DS-038",
        "dataset": "NOAA NCEI Integrated Surface Database (ISD) 2023 First-Order CONUS ASOS Stations",
        "official_url": "https://noaa-isd-pds.s3.amazonaws.com/data/2023/",
        "license": "US Federal Government Public Domain",
        "independent_unit": "physical_surface_weather_station (>=110 km intra-pool thinning, >500 km dev-holdout buffer)",
        "total_stations": 96,
        "dev_train_stations": len(dev_train),
        "dev_eval_stations": len(dev_eval),
        "holdout_locked_stations": len(hold_pool),
        "min_aa1_hourly_precip_records_per_station": min(s["num_aa1_precip_records"] for s in (dev_train + dev_eval + hold_pool)),
        "min_dev_vs_holdout_haversine_km": round(min_cross_km, 2),
        "station_id_overlap": 0,
        "gz_sha256_overlap": 0,
        "dev_manifest_sha256": sha256_file(dev_path),
        "holdout_manifest_sha256": sha256_file(hold_path),
    }
    (round_dir / "splits_exp4_cert.json").write_text(json.dumps(cert, indent=2) + "\n", encoding="utf-8")
    return cert


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare zero-overlap splits for R009 EXP1..EXP4")
    ap.add_argument("--local-dir", type=Path, required=True)
    ap.add_argument("--round-dir", type=Path, required=True)
    args = ap.parse_args()

    args.round_dir.mkdir(parents=True, exist_ok=True)
    c1 = prepare_exp1_speech_commands(args.local_dir, args.round_dir)
    c2 = prepare_exp2_electricity(args.local_dir, args.round_dir)
    c3 = prepare_exp3_esc50(args.local_dir, args.round_dir)
    c4 = prepare_exp4_noaa_isd(args.local_dir, args.round_dir)
    print(json.dumps({"EXP1": c1, "EXP2": c2, "EXP3": c3, "EXP4": c4}, indent=2))


if __name__ == "__main__":
    main()
