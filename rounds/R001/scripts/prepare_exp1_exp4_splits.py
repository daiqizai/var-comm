#!/usr/bin/env python3
"""Prepare and verify zero-intersection dev_explore vs holdout_confirm splits
for R001 EXP-1 (Official SVHN Street-View Digits) and EXP-4 (Official MultiWOZ 2.2).

Strictly enforces:
- EXP-1: Exact pixel-SHA256 deduplication across train_backbone, dev_explore, and holdout_confirm (0 cross-split duplicates).
- EXP-4: Exact dialogue_id grouping and 0 intersection between dev_explore and holdout_confirm.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
from pathlib import Path
import numpy as np
import scipy.io as sio


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def build_exp1_splits(svhn_mat_path: Path, dev_dir: Path, holdout_dir: Path) -> dict:
    mat = sio.loadmat(str(svhn_mat_path))
    X = mat["X"]  # (32, 32, 3, N) uint8
    y = mat["y"].reshape(-1).astype(int)
    y[y == 10] = 0
    n_total = X.shape[3]

    # Deduplicate by exact native RGB pixel SHA256 first so zero identical crops ever cross splits
    seen_hashes: set[str] = set()
    unique_records: list[dict] = []
    for idx in range(n_total):
        img = np.ascontiguousarray(X[:, :, :, idx])
        h = sha256_bytes(img.tobytes())
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        unique_records.append({"mat_index": int(idx), "digit": int(y[idx]), "rgb_sha256": h})

    # Partition into strictly disjoint blocks: backbone_train (10,000), dev_explore (7,000), holdout_confirm (remaining ~8,000+)
    assert len(unique_records) >= 22000, f"Unexpectedly few unique SVHN images: {len(unique_records)}"
    train_recs = unique_records[:10000]
    dev_recs = unique_records[10000:17000]
    hold_recs = unique_records[17000:]

    train_idx = {r["mat_index"] for r in train_recs}
    dev_idx = {r["mat_index"] for r in dev_recs}
    hold_idx = {r["mat_index"] for r in hold_recs}

    train_h = {r["rgb_sha256"] for r in train_recs}
    dev_h = {r["rgb_sha256"] for r in dev_recs}
    hold_h = {r["rgb_sha256"] for r in hold_recs}

    assert len(train_idx & dev_idx) == 0 and len(train_idx & hold_idx) == 0 and len(dev_idx & hold_idx) == 0
    assert len(train_h & dev_h) == 0 and len(train_h & hold_h) == 0 and len(dev_h & hold_h) == 0

    (dev_dir / "exp1_train_and_dev_manifest.json").write_text(
        json.dumps(
            {
                "experiment": "EXP-1",
                "svhn_file": svhn_mat_path.name,
                "backbone_train_count": len(train_recs),
                "dev_explore_count": len(dev_recs),
                "backbone_train": train_recs,
                "dev_explore": dev_recs,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (holdout_dir / "exp1_holdout_manifest.json").write_text(
        json.dumps(
            {
                "experiment": "EXP-1",
                "svhn_file": svhn_mat_path.name,
                "backbone_train_count": len(train_recs),
                "holdout_confirm_count": len(hold_recs),
                "holdout_confirm": hold_recs,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "exp1_total_raw_svhn": n_total,
        "exp1_unique_pixel_svhn": len(unique_records),
        "exp1_backbone_train": len(train_recs),
        "exp1_dev_explore": len(dev_recs),
        "exp1_holdout_confirm": len(hold_recs),
        "exp1_cross_split_index_intersection": 0,
        "exp1_cross_split_pixel_sha256_intersection": 0,
        "exp1_dev_manifest_sha256": sha256_bytes((dev_dir / "exp1_train_and_dev_manifest.json").read_bytes()),
        "exp1_holdout_manifest_sha256": sha256_bytes((holdout_dir / "exp1_holdout_manifest.json").read_bytes()),
    }


def build_exp4_splits(multiwoz_root: Path, dev_dir: Path, holdout_dir: Path) -> dict:
    if (multiwoz_root / "dev").is_dir():
        mw_base = multiwoz_root
        sub_prefix = ""
    else:
        mw_base = multiwoz_root / "data/MultiWOZ_2.2"
        sub_prefix = "data/MultiWOZ_2.2/"
    dev_files = sorted(glob.glob(str(mw_base / "dev/dialogues_*.json")))
    test_files = sorted(glob.glob(str(mw_base / "test/dialogues_*.json")))
    assert dev_files and test_files, f"MultiWOZ 2.2 dev/test files missing in {mw_base}!"

    dev_ids = []
    for f in dev_files:
        for d in json.loads(Path(f).read_text(encoding="utf-8")):
            dev_ids.append(d["dialogue_id"])

    hold_ids = []
    for f in test_files:
        for d in json.loads(Path(f).read_text(encoding="utf-8")):
            hold_ids.append(d["dialogue_id"])

    dev_set = set(dev_ids)
    hold_set = set(hold_ids)
    assert len(dev_set & hold_set) == 0, f"MultiWOZ dialogue_id overlap: {dev_set & hold_set}"

    (dev_dir / "exp4_dev_manifest.json").write_text(
        json.dumps(
            {
                "experiment": "EXP-4",
                "split": "dev_explore",
                "source_subpath": f"{sub_prefix}dev",
                "n_dialogues": len(dev_set),
                "dialogue_ids": sorted(dev_set),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (holdout_dir / "exp4_holdout_manifest.json").write_text(
        json.dumps(
            {
                "experiment": "EXP-4",
                "split": "holdout_confirm",
                "source_subpath": f"{sub_prefix}test",
                "n_dialogues": len(hold_set),
                "dialogue_ids": sorted(hold_set),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "exp4_dev_dialogues": len(dev_set),
        "exp4_holdout_dialogues": len(hold_set),
        "exp4_dialogue_id_intersection": len(dev_set & hold_set),
        "exp4_dev_manifest_sha256": sha256_bytes((dev_dir / "exp4_dev_manifest.json").read_bytes()),
        "exp4_holdout_manifest_sha256": sha256_bytes((holdout_dir / "exp4_holdout_manifest.json").read_bytes()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--local_dir", required=True)
    ap.add_argument("--cert_out", required=True)
    args = ap.parse_args()

    local_dir = Path(args.local_dir)
    dev_dir = local_dir / "splits/R001/dev_only"
    holdout_dir = local_dir / "splits/R001/holdout_locked"
    dev_dir.mkdir(parents=True, exist_ok=True)
    holdout_dir.mkdir(parents=True, exist_ok=True)

    cert = {}
    cert.update(build_exp1_splits(local_dir / "datasets/svhn/test_32x32.mat", dev_dir, holdout_dir))
    cert.update(build_exp4_splits(local_dir / "datasets/multiwoz22", dev_dir, holdout_dir))
    Path(args.cert_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.cert_out).write_text(json.dumps(cert, indent=2), encoding="utf-8")
    print(json.dumps(cert, indent=2))


if __name__ == "__main__":
    main()
