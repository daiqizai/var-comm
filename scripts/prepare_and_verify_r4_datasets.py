#!/usr/bin/env python3
"""
Build strictly zero-intersection, 1-row=1-natural-source-unit dev vs confirm_holdout manifests for Round 4 external datasets:
  1) UCI Pen-Based Recognition of Handwritten Digits #81 (CC-BY-4.0, Alpaydin & Alimoglu):
     10,992 online dynamic WACOM stylus (x_t, y_t) pen trajectories across 44 human writers, with EXACT 1-to-1 per-sample
     writer IDs recovered from the official UNIPEN pendigits-orig.{tra,tes}.Z headers (.COMMENT <class> <writer_id> <seq>).
     Strictly preserves the OFFICIAL writer-independent split AND per-row writer IDs:
       - dev: 30 human writers (tra_w01 .. tra_w30), hash-deduplicated within dev
       - confirm_holdout: 14 COMPLETELY DISJOINT human writers (tes_w01 .. tes_w14), removing any exact feature hash collision
     Enables true writer-grouped 5-fold CV (6 writers/fold) and writer-cluster-robust bootstrap on dev!
  2) UCI Cardiotocography #193 (CC-BY-4.0, Ayres-de-Campos et al., University of Porto SisPorto 2.0):
     Forensic Raw-Data Audit Discovery: Sheet 3 ('Raw Data') reveals that the 2,126 rows in CTG.xls are overlapping
     time segments [b, e] extracted from only 352 distinct clinical mother/fetal CTG recording files ('FileName').
     To prevent cross-split patient/recording leakage and enforce 1 row = 1 independent physical clinical recording,
     we group strictly by 'FileName', select 1 canonical longest segment (max e - b) per recording (N = 352 independent
     recordings), extract ONLY the 21 physiological FHR/UC measurement features (strictly excluding expert target columns
     A..SUSP, CLASS, NSP!), and perform a stratified 50/50 recording-disjoint split (176 dev vs 176 confirm_holdout).

Outputs rounds/round4/audits/R4_split_verification_report.json so Round 4 --split dev NEVER opens *_confirm_holdout.json!
"""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

WT_ROOT = Path(__file__).resolve().parents[1]
EXT_DIR = WT_ROOT / "datasets" / "external"
MAN_DIR = WT_ROOT / "datasets" / "manifests"
AUD_DIR = WT_ROOT / "rounds" / "round4" / "audits"
MAN_DIR.mkdir(parents=True, exist_ok=True)
AUD_DIR.mkdir(parents=True, exist_ok=True)

CTG_21_PHYSIO_FEATURES = [
    "LB", "AC", "FM", "UC", "ASTV", "MSTV", "ALTV", "MLTV",
    "DL", "DS", "DP", "Width", "Min", "Max", "Nmax", "Nzeros",
    "Mode", "Mean", "Median", "Variance", "Tendency",
]


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _parse_unipen_writer_ids(z_path: Path) -> list[tuple[int, int, int]]:
    txt = subprocess.check_output(["gzip", "-dc", str(z_path)]).decode("latin1")
    meta = []
    for line in txt.splitlines():
        if line.startswith(".COMMENT"):
            parts = line.split()
            meta.append((int(parts[1]), int(parts[2]), int(parts[3])))
    return meta


def prepare_pendigits_81() -> dict:
    base = EXT_DIR / "uci_pendigits_81"
    tra_arr = np.loadtxt(base / "pendigits.tra", delimiter=",", dtype=np.int32)
    tes_arr = np.loadtxt(base / "pendigits.tes", delimiter=",", dtype=np.int32)
    tra_meta = _parse_unipen_writer_ids(base / "pendigits-orig.tra.Z")
    tes_meta = _parse_unipen_writer_ids(base / "pendigits-orig.tes.Z")
    assert len(tra_arr) == len(tra_meta) == 7494
    assert len(tes_arr) == len(tes_meta) == 3498

    dev_seen: set[str] = set()
    dev_list = []
    dup_dev = 0
    for idx, (row, (cls_u, w_num, seq_u)) in enumerate(zip(tra_arr, tra_meta)):
        feat16 = row[:16].tolist()
        cls = int(row[16])
        assert cls == cls_u, f"Class mismatch at tra {idx}: {cls} vs {cls_u}"
        h = sha256_str(",".join(map(str, feat16)))
        if h in dev_seen:
            dup_dev += 1
            continue
        dev_seen.add(h)
        dev_list.append({
            "pendigit_id": f"pen_tra_w{w_num:02d}_{idx:04d}",
            "writer_id": f"tra_writer_{w_num:02d}",
            "writer_seq": int(seq_u),
            "digit_class": cls,
            "traj_16d": feat16,
            "sha256": h,
        })

    conf_seen: set[str] = set()
    conf_list = []
    cross_collisions_removed = 0
    dup_conf = 0
    for idx, (row, (cls_u, w_num, seq_u)) in enumerate(zip(tes_arr, tes_meta)):
        feat16 = row[:16].tolist()
        cls = int(row[16])
        assert cls == cls_u, f"Class mismatch at tes {idx}: {cls} vs {cls_u}"
        h = sha256_str(",".join(map(str, feat16)))
        if h in dev_seen:
            cross_collisions_removed += 1
            continue
        if h in conf_seen:
            dup_conf += 1
            continue
        conf_seen.add(h)
        conf_list.append({
            "pendigit_id": f"pen_tes_w{w_num:02d}_{idx:04d}",
            "writer_id": f"tes_writer_{w_num:02d}",
            "writer_seq": int(seq_u),
            "digit_class": cls,
            "traj_16d": feat16,
            "sha256": h,
        })

    dev_writers = {r["writer_id"] for r in dev_list}
    conf_writers = {r["writer_id"] for r in conf_list}
    assert len(dev_writers) == 30 and len(conf_writers) == 14
    assert len(dev_writers & conf_writers) == 0
    assert len({r["pendigit_id"] for r in dev_list} & {r["pendigit_id"] for r in conf_list}) == 0
    assert len({r["sha256"] for r in dev_list} & {r["sha256"] for r in conf_list}) == 0

    (MAN_DIR / "uci_pendigits81_dev.json").write_text(json.dumps(dev_list))
    (MAN_DIR / "uci_pendigits81_confirm_holdout.json").write_text(json.dumps(conf_list))
    return {
        "dataset": "UCI-Pen-Based-Handwritten-Digits-81",
        "official_url": "https://archive.ics.uci.edu/dataset/81/pen+based+recognition+of+handwritten+digits",
        "license": "CC-BY-4.0",
        "unit_of_independence": "writer_tagged_single_dynamic_pen_trajectory",
        "dev_writers_count": len(dev_writers),
        "confirm_holdout_writers_count": len(conf_writers),
        "writer_intersection": 0,
        "dev_duplicates_removed": dup_dev,
        "confirm_duplicates_removed": dup_conf,
        "cross_split_hash_collisions_removed": cross_collisions_removed,
        "dev_count": len(dev_list),
        "confirm_holdout_count": len(conf_list),
        "id_intersection": 0,
        "sha256_intersection": 0,
    }


def prepare_ctg_193() -> dict:
    csv_p = EXT_DIR / "uci_ctg_193" / "ctg_raw_sheet3.csv"
    with open(csv_p) as f:
        raw_rows = list(csv.DictReader(f))

    # Group strictly by clinical recording FileName; pick canonical longest segment (e - b, tie-break smallest SegFile)
    by_recording: dict[str, tuple[float, str, dict]] = {}
    for r in raw_rows:
        fn = r["FileName"].strip()
        seg = r["SegFile"].strip()
        dur = float(r["e"]) - float(r["b"])
        key_cand = (-dur, seg)
        if fn not in by_recording or key_cand < (-by_recording[fn][0], by_recording[fn][1]):
            by_recording[fn] = (dur, seg, r)

    seen_hashes: set[str] = set()
    by_strata: dict[int, list[dict]] = {0: [], 1: [], 2: [], 3: []}
    dup_feat_removed = 0
    for fn in sorted(by_recording.keys()):
        _, seg, r = by_recording[fn]
        feats = [float(r[col]) for col in CTG_21_PHYSIO_FEATURES]
        canon = json.dumps([round(x, 6) for x in feats], separators=(",", ":"))
        h = sha256_str(canon)
        if h in seen_hashes:
            dup_feat_removed += 1
            continue
        seen_hashes.add(h)
        nsp = int(round(float(r["NSP"])))      # 1=Normal, 2=Suspect, 3=Pathologic
        cls10 = int(round(float(r["CLASS"])))  # 1..10 official FHR morphological pattern
        attr_A = int(nsp >= 2)                 # Urgent clinical fetal distress alert (Suspect/Pathologic)
        attr_B = int(cls10 >= 5)               # Decelerative/abnormal morphological FHR pattern (E/AD/DE/LD/FS/SUSP)
        s_code = (attr_A << 1) | attr_B
        by_strata[s_code].append({
            "recording_id": f"ctg_{fn.replace('.txt', '')}_{seg.replace('.txt', '')}",
            "clinical_filename": fn,
            "exam_date": r["Date"].strip(),
            "segment_b_e": [int(round(float(r["b"]))), int(round(float(r["e"])))],
            "nsp_3class": nsp,
            "morph_10class": cls10,
            "attr_A_distress": attr_A,
            "attr_B_abnormal_morph": attr_B,
            "physio_21d": feats,
            "feature_names": CTG_21_PHYSIO_FEATURES,
            "sha256": h,
        })

    rng = np.random.default_rng(2026122804)
    dev_list, conf_list = [], []
    for s_code in (0, 1, 2, 3):
        pool = by_strata[s_code]
        perm = rng.permutation(len(pool))
        mid = len(pool) // 2
        for i in perm[:mid]:
            dev_list.append(pool[int(i)])
        for i in perm[mid:]:
            conf_list.append(pool[int(i)])

    dev_list.sort(key=lambda r: r["recording_id"])
    conf_list.sort(key=lambda r: r["recording_id"])
    assert len({r["recording_id"] for r in dev_list} & {r["recording_id"] for r in conf_list}) == 0
    assert len({r["clinical_filename"] for r in dev_list} & {r["clinical_filename"] for r in conf_list}) == 0
    assert len({r["sha256"] for r in dev_list} & {r["sha256"] for r in conf_list}) == 0

    (MAN_DIR / "uci_ctg193_dev.json").write_text(json.dumps(dev_list))
    (MAN_DIR / "uci_ctg193_confirm_holdout.json").write_text(json.dumps(conf_list))
    return {
        "dataset": "UCI-Cardiotocography-193-Recording-Disjoint",
        "official_url": "https://archive.ics.uci.edu/dataset/193/cardiotocography",
        "license": "CC-BY-4.0",
        "unit_of_independence": "unique_clinical_ctg_recording_filename",
        "raw_overlapping_segments_total": len(raw_rows),
        "unique_recordings_before_hash_dedup": len(by_recording),
        "duplicate_feature_recordings_removed": dup_feat_removed,
        "dev_count": len(dev_list),
        "confirm_holdout_count": len(conf_list),
        "recording_filename_intersection": 0,
        "id_intersection": 0,
        "sha256_intersection": 0,
        "natural_attribute_correlation_counts_dev": {
            f"AB={(s>>1)&1}{s&1}": sum(1 for r in dev_list if ((r["attr_A_distress"] << 1) | r["attr_B_abnormal_morph"]) == s)
            for s in range(4)
        },
    }


def main() -> None:
    rep_pen = prepare_pendigits_81()
    rep_ctg = prepare_ctg_193()
    report = {
        "round": 4,
        "audit_rule": "1_row_equals_1_natural_independent_physical_source_unit_with_zero_writer_or_recording_overlap",
        "datasets": [rep_pen, rep_ctg],
    }
    out_p = AUD_DIR / "R4_split_verification_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
