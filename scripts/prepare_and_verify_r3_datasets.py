#!/usr/bin/env python3
"""
Build strictly zero-intersection, 1-row=1-natural-source-unit dev vs confirm_holdout manifests for Round 3 external datasets:
  1) UCI Multiple Features #72 (CC-BY-4.0): 2,000 handwritten digits (0..9) from Dutch utility maps, each single physical
     digit represented across 6 genuinely distinct heterogeneous views (fou, fac, kar, pix[15x16], zer, mor).
     Deduplicated by full 649-dim vector SHA-256 first, then stratified 50/50 split into dev vs confirm_holdout.
  2) UCI Optical Recognition of Handwritten Digits #80 (CC-BY-4.0): 5,620 real 8x8 grayscale digit bitmaps from 43 human writers.
     Strictly preserves the OFFICIAL NIST writer-independent split: optdigits.tra (30 human writers -> dev) vs
     optdigits.tes (13 COMPLETELY DISJOINT human writers -> confirm_holdout), removing any exact bitmap hash collision if present.
  3) UCI Statlog German Credit #144 (CC-BY-4.0): 1,000 real loan applicants with OFFICIAL 5:1 asymmetric misclassification
     cost matrix and natural hierarchical context attributes (checking status, credit purpose, credit history).
     Deduplicated by record SHA-256, then stratified 50/50 split into dev vs confirm_holdout.
  4) UCI Spambase #94 (CC-BY-4.0): 4,601 emails (57 features + official spam/ham ground truth).
     Deduplicated by 57-feature SHA-256 first (eliminating duplicate email templates!), then stratified 50/50 split.

Outputs rounds/round3/audits/R3_split_verification_report.json so Stage 4 --split dev NEVER opens *_confirm_holdout.json!
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

WT_ROOT = Path(__file__).resolve().parents[1]
EXT_DIR = WT_ROOT / "datasets" / "external"
MAN_DIR = WT_ROOT / "datasets" / "manifests"
AUD_DIR = WT_ROOT / "rounds" / "round3" / "audits"
MAN_DIR.mkdir(parents=True, exist_ok=True)
AUD_DIR.mkdir(parents=True, exist_ok=True)


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def prepare_mfeat_72() -> dict:
    base = EXT_DIR / "uci_mfeat_72" / "extracted"
    view_names = ["fou", "fac", "kar", "pix", "zer", "mor"]
    views = {}
    for vn in view_names:
        p = base / f"mfeat-{vn}"
        if not p.exists():
            p = base / "mfeat" / f"mfeat-{vn}"
        arr = np.loadtxt(p, dtype=np.float64)
        assert arr.shape[0] == 2000, f"Unexpected shape {arr.shape} for {vn}"
        views[vn] = arr

    # Deduplicate by exact concatenated 649-feature canonical representation
    seen_hashes: set[str] = set()
    items_by_cls: dict[int, list[dict]] = {c: [] for c in range(10)}
    dup_removed = 0
    for idx in range(2000):
        cls = idx // 200
        vec_parts = {vn: views[vn][idx].tolist() for vn in view_names}
        canon = json.dumps([np.round(views[vn][idx], 8).tolist() for vn in view_names], separators=(",", ":"))
        h = sha256_str(canon)
        if h in seen_hashes:
            dup_removed += 1
            continue
        seen_hashes.add(h)
        items_by_cls[cls].append({
            "digit_id": f"mfeat_{idx:04d}",
            "digit_class": int(cls),
            "sha256": h,
            "views": vec_parts,
        })

    rng = np.random.default_rng(2026122801)
    dev_list, conf_list = [], []
    for cls in range(10):
        pool = items_by_cls[cls]
        perm = rng.permutation(len(pool))
        mid = len(pool) // 2
        for i in perm[:mid]:
            dev_list.append(pool[int(i)])
        for i in perm[mid:]:
            conf_list.append(pool[int(i)])

    dev_list.sort(key=lambda r: r["digit_id"])
    conf_list.sort(key=lambda r: r["digit_id"])
    assert len({r["digit_id"] for r in dev_list} & {r["digit_id"] for r in conf_list}) == 0
    assert len({r["sha256"] for r in dev_list} & {r["sha256"] for r in conf_list}) == 0

    (MAN_DIR / "uci_mfeat72_dev.json").write_text(json.dumps(dev_list))
    (MAN_DIR / "uci_mfeat72_confirm_holdout.json").write_text(json.dumps(conf_list))
    return {
        "dataset": "UCI-Multiple-Features-72",
        "official_url": "https://archive.ics.uci.edu/dataset/72/multiple+features",
        "license": "CC-BY-4.0",
        "unit_of_independence": "single_physical_handwritten_numeral_6views",
        "duplicates_removed": dup_removed,
        "dev_count": len(dev_list),
        "confirm_holdout_count": len(conf_list),
        "id_intersection": 0,
        "sha256_intersection": 0,
    }


def prepare_optdigits_80() -> dict:
    base = EXT_DIR / "uci_optdigits_80" / "extracted"
    tra = np.loadtxt(base / "optdigits.tra", delimiter=",", dtype=np.int32)
    tes = np.loadtxt(base / "optdigits.tes", delimiter=",", dtype=np.int32)

    dev_seen: set[str] = set()
    dev_list = []
    for idx, row in enumerate(tra):
        pix = row[:64].tolist()
        cls = int(row[64])
        h = sha256_str(",".join(map(str, pix)))
        if h in dev_seen:
            continue
        dev_seen.add(h)
        dev_list.append({
            "optdigit_id": f"opt_tra30w_{idx:04d}",
            "writer_pool": "NIST_30_train_writers",
            "digit_class": cls,
            "bitmap_8x8": pix,
            "sha256": h,
        })

    conf_seen: set[str] = set()
    conf_list = []
    cross_collisions_dropped = 0
    for idx, row in enumerate(tes):
        pix = row[:64].tolist()
        cls = int(row[64])
        h = sha256_str(",".join(map(str, pix)))
        if h in dev_seen:
            cross_collisions_dropped += 1
            continue
        if h in conf_seen:
            continue
        conf_seen.add(h)
        conf_list.append({
            "optdigit_id": f"opt_tes13w_{idx:04d}",
            "writer_pool": "NIST_13_disjoint_test_writers",
            "digit_class": cls,
            "bitmap_8x8": pix,
            "sha256": h,
        })

    assert len({r["optdigit_id"] for r in dev_list} & {r["optdigit_id"] for r in conf_list}) == 0
    assert len({r["sha256"] for r in dev_list} & {r["sha256"] for r in conf_list}) == 0

    (MAN_DIR / "uci_optdigits80_dev.json").write_text(json.dumps(dev_list))
    (MAN_DIR / "uci_optdigits80_confirm_holdout.json").write_text(json.dumps(conf_list))
    return {
        "dataset": "UCI-Optical-Recognition-Handwritten-Digits-80",
        "official_url": "https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits",
        "license": "CC-BY-4.0",
        "unit_of_independence": "single_digit_bitmap_writer_disjoint_30_vs_13_writers",
        "cross_split_exact_bitmap_collisions_removed": cross_collisions_dropped,
        "dev_count": len(dev_list),
        "confirm_holdout_count": len(conf_list),
        "writer_group_intersection": 0,
        "id_intersection": 0,
        "sha256_intersection": 0,
    }


def prepare_german_credit_144() -> dict:
    base = EXT_DIR / "uci_german_credit_144" / "extracted"
    lines_sym = (base / "german.data").read_text().splitlines()
    arr_num = np.loadtxt(base / "german.data-numeric", dtype=np.float64)
    assert len(lines_sym) == 1000 and arr_num.shape[0] == 1000

    seen_hashes: set[str] = set()
    by_label: dict[int, list[dict]] = {0: [], 1: []}
    dup_removed = 0
    for idx, line in enumerate(lines_sym):
        parts = line.strip().split()
        if len(parts) != 21:
            continue
        raw_feats = parts[:20]
        # Official label: 1 = Good (0), 2 = Bad / High-Cost Default Risk (1, misclassifying Bad as Good costs 5!)
        is_bad_default = 1 if int(parts[20]) == 2 else 0
        h = sha256_str(" ".join(raw_feats))
        if h in seen_hashes:
            dup_removed += 1
            continue
        seen_hashes.add(h)
        by_label[is_bad_default].append({
            "applicant_id": f"german_{idx:04d}",
            "is_bad_risk": is_bad_default,
            "official_fn_cost_bad_as_good": 5.0,
            "official_fp_cost_good_as_bad": 1.0,
            "checking_status": raw_feats[0],
            "credit_history": raw_feats[2],
            "purpose": raw_feats[3],
            "savings_status": raw_feats[5],
            "symbolic_attrs_20": raw_feats,
            "numeric_feats_24": arr_num[idx, :24].tolist(),
            "sha256": h,
        })

    rng = np.random.default_rng(2026122803)
    dev_list, conf_list = [], []
    for lab in (0, 1):
        pool = by_label[lab]
        perm = rng.permutation(len(pool))
        mid = len(pool) // 2
        for i in perm[:mid]:
            dev_list.append(pool[int(i)])
        for i in perm[mid:]:
            conf_list.append(pool[int(i)])

    dev_list.sort(key=lambda r: r["applicant_id"])
    conf_list.sort(key=lambda r: r["applicant_id"])
    assert len({r["applicant_id"] for r in dev_list} & {r["applicant_id"] for r in conf_list}) == 0
    assert len({r["sha256"] for r in dev_list} & {r["sha256"] for r in conf_list}) == 0

    (MAN_DIR / "uci_german144_dev.json").write_text(json.dumps(dev_list))
    (MAN_DIR / "uci_german144_confirm_holdout.json").write_text(json.dumps(conf_list))
    return {
        "dataset": "UCI-Statlog-German-Credit-144",
        "official_url": "https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data",
        "license": "CC-BY-4.0",
        "unit_of_independence": "individual_loan_applicant_record",
        "duplicates_removed": dup_removed,
        "dev_count": len(dev_list),
        "confirm_holdout_count": len(conf_list),
        "id_intersection": 0,
        "sha256_intersection": 0,
    }


def prepare_spambase_94() -> dict:
    base = EXT_DIR / "uci_spambase_94" / "extracted" / "spambase.data"
    arr = np.loadtxt(base, delimiter=",", dtype=np.float64)
    seen_hashes: set[str] = set()
    by_label: dict[int, list[dict]] = {0: [], 1: []}
    dup_removed = 0
    for idx, row in enumerate(arr):
        feats = np.round(row[:57], 6).tolist()
        lab = int(round(row[57]))
        h = sha256_str(json.dumps(feats, separators=(",", ":")))
        if h in seen_hashes:
            dup_removed += 1
            continue
        seen_hashes.add(h)
        by_label[lab].append({
            "email_id": f"spam_{idx:04d}",
            "is_spam": lab,
            "feats_57": feats,
            "sha256": h,
        })

    rng = np.random.default_rng(2026122804)
    dev_list, conf_list = [], []
    for lab in (0, 1):
        pool = by_label[lab]
        perm = rng.permutation(len(pool))
        mid = len(pool) // 2
        for i in perm[:mid]:
            dev_list.append(pool[int(i)])
        for i in perm[mid:]:
            conf_list.append(pool[int(i)])

    dev_list.sort(key=lambda r: r["email_id"])
    conf_list.sort(key=lambda r: r["email_id"])
    assert len({r["email_id"] for r in dev_list} & {r["email_id"] for r in conf_list}) == 0
    assert len({r["sha256"] for r in dev_list} & {r["sha256"] for r in conf_list}) == 0

    (MAN_DIR / "uci_spambase94_dev.json").write_text(json.dumps(dev_list))
    (MAN_DIR / "uci_spambase94_confirm_holdout.json").write_text(json.dumps(conf_list))
    return {
        "dataset": "UCI-Spambase-94-Deduplicated",
        "official_url": "https://archive.ics.uci.edu/dataset/94/spambase",
        "license": "CC-BY-4.0",
        "unit_of_independence": "deduplicated_unique_email_feature_record",
        "duplicates_removed": dup_removed,
        "dev_count": len(dev_list),
        "confirm_holdout_count": len(conf_list),
        "id_intersection": 0,
        "sha256_intersection": 0,
    }


def main() -> None:
    rep = {
        "uci_mfeat_72": prepare_mfeat_72(),
        "uci_optdigits_80": prepare_optdigits_80(),
        "uci_german_credit_144": prepare_german_credit_144(),
        "uci_spambase_94": prepare_spambase_94(),
    }
    out_p = AUD_DIR / "R3_split_verification_report.json"
    out_p.write_text(json.dumps(rep, indent=2))
    print("=== ROUND 3 SPLITS VERIFIED ZERO-INTERSECTION ===", flush=True)
    print(json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
