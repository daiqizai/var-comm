#!/usr/bin/env python3
"""Prepare and verify zero-intersection dev_explore vs holdout_confirm splits
for R001 EXP-2 (Counterfactual Dual-Object Scenes for SD1.5) and EXP-3 (ChartQA).

Strictly enforces:
- Independent source unit grouping (scene_group_id for EXP-2; table_sha256 for EXP-3).
- Exact 0 intersection between dev_explore and holdout_confirm on both unit IDs and hashes.
- Holdout manifests written ONLY to a separate locked directory not passed to Stage 4 runners.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def build_exp2_splits(dev_dir: Path, holdout_dir: Path) -> dict:
    shapes = ["circle", "square", "triangle", "diamond"]
    shape_pairs = [(shapes[i], shapes[j]) for i in range(len(shapes)) for j in range(len(shapes)) if i != j]
    color_pairs = [
        ("red", [225, 35, 35], "blue", [35, 85, 230]),
        ("green", [35, 195, 60], "magenta", [215, 40, 195]),
        ("orange", [240, 140, 25], "purple", [135, 45, 215]),
        ("yellow", [235, 215, 35], "cyan", [30, 195, 215]),
    ]
    quad_pairs = [(0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2)]

    rng = random.Random(2026122702)
    all_groups = []
    for idx in range(160):
        split = "dev_explore" if idx < 80 else "holdout_confirm"
        gid = f"{'dev' if idx < 80 else 'hold'}_{idx % 80:03d}"
        s1, s2 = shape_pairs[idx % len(shape_pairs)]
        cname_a, rgb_a, cname_b, rgb_b = color_pairs[(idx // len(shape_pairs)) % len(color_pairs)]
        q1, q2 = quad_pairs[idx % len(quad_pairs)]
        # Distinct jitter & background texture seed per group so no two groups share geometry/pixels
        bg_seed = 100000 + idx * 997 + rng.randint(1, 500)
        jx1, jy1 = rng.randint(-14, 14), rng.randint(-14, 14)
        jx2, jy2 = rng.randint(-14, 14), rng.randint(-14, 14)
        radius1 = rng.randint(46, 58)
        radius2 = rng.randint(46, 58)
        # Which of the two object quadrants gets high SNR (+10 dB) vs deep fade (-6 dB)
        reliable_obj_slot = idx % 2  # 0 -> q1 is +10dB, q2 is -6dB; 1 -> q2 is +10dB, q1 is -6dB
        other_quads = [q for q in range(4) if q not in (q1, q2)]
        rng.shuffle(other_quads)
        quad_snr_db = [0.0, 0.0, 0.0, 0.0]
        if reliable_obj_slot == 0:
            quad_snr_db[q1] = 10.0
            quad_snr_db[q2] = -6.0
        else:
            quad_snr_db[q2] = 10.0
            quad_snr_db[q1] = -6.0
        quad_snr_db[other_quads[0]] = 8.0
        quad_snr_db[other_quads[1]] = -6.0

        spec = {
            "scene_group_id": gid,
            "split": split,
            "img_size": 512,
            "obj1": {"quadrant": q1, "shape": s1, "jitter": [jx1, jy1], "radius": radius1},
            "obj2": {"quadrant": q2, "shape": s2, "jitter": [jx2, jy2], "radius": radius2},
            "color_a": {"name": cname_a, "rgb": rgb_a},
            "color_b": {"name": cname_b, "rgb": rgb_b},
            "bg_seed": bg_seed,
            "base_snr_db": 8.0,
            "quad_snr_db": quad_snr_db,
            "channel_seed": 700000 + idx * 31,
            "prompt": f"two geometric objects, one {cname_a} and one {cname_b}, on a neutral textured surface",
        }
        spec["spec_sha256"] = sha256_bytes(json.dumps(spec, sort_keys=True).encode("utf-8"))
        all_groups.append(spec)

    dev_items = [g for g in all_groups if g["split"] == "dev_explore"]
    hold_items = [g for g in all_groups if g["split"] == "holdout_confirm"]

    dev_ids = {g["scene_group_id"] for g in dev_items}
    hold_ids = {g["scene_group_id"] for g in hold_items}
    dev_hashes = {g["spec_sha256"] for g in dev_items}
    hold_hashes = {g["spec_sha256"] for g in hold_items}
    dev_bg = {g["bg_seed"] for g in dev_items}
    hold_bg = {g["bg_seed"] for g in hold_items}

    assert len(dev_ids & hold_ids) == 0, "EXP-2 ID overlap!"
    assert len(dev_hashes & hold_hashes) == 0, "EXP-2 spec hash overlap!"
    assert len(dev_bg & hold_bg) == 0, "EXP-2 bg_seed overlap!"

    (dev_dir / "exp2_dev_manifest.json").write_text(
        json.dumps({"experiment": "EXP-2", "split": "dev_explore", "n_groups": len(dev_items), "groups": dev_items}, indent=2),
        encoding="utf-8",
    )
    (holdout_dir / "exp2_holdout_manifest.json").write_text(
        json.dumps({"experiment": "EXP-2", "split": "holdout_confirm", "n_groups": len(hold_items), "groups": hold_items}, indent=2),
        encoding="utf-8",
    )
    return {
        "exp2_dev_groups": len(dev_items),
        "exp2_holdout_groups": len(hold_items),
        "exp2_id_intersection": len(dev_ids & hold_ids),
        "exp2_hash_intersection": len(dev_hashes & hold_hashes),
        "exp2_dev_manifest_sha256": sha256_bytes((dev_dir / "exp2_dev_manifest.json").read_bytes()),
        "exp2_holdout_manifest_sha256": sha256_bytes((holdout_dir / "exp2_holdout_manifest.json").read_bytes()),
    }


def build_exp3_splits(chartqa_root: Path, dev_dir: Path, holdout_dir: Path) -> dict:
    ds_root = chartqa_root / "ChartQA Dataset"
    records_by_table_hash: dict[str, list[dict]] = {}

    for orig_split in ("val", "test"):
        qa_path = ds_root / orig_split / f"{orig_split}_human.json"
        tables_dir = ds_root / orig_split / "tables"
        qa_list = json.loads(qa_path.read_text(encoding="utf-8"))
        for idx, item in enumerate(qa_list):
            imgname = item["imgname"]
            stem = Path(imgname).stem
            csv_path = tables_dir / f"{stem}.csv"
            if not csv_path.is_file():
                continue
            raw_csv = csv_path.read_bytes()
            thash = sha256_bytes(raw_csv)
            rec = {
                "qa_id": f"{orig_split}_{idx:04d}",
                "orig_split": orig_split,
                "table_stem": stem,
                "table_sha256": thash,
                "table_relpath": f"ChartQA Dataset/{orig_split}/tables/{stem}.csv",
                "query": item["query"],
                "label": str(item["label"]).strip(),
            }
            records_by_table_hash.setdefault(thash, []).append(rec)

    sorted_hashes = sorted(records_by_table_hash.keys())
    rng = random.Random(2026122703)
    rng.shuffle(sorted_hashes)
    mid = len(sorted_hashes) // 2
    dev_hashes = set(sorted_hashes[:mid])
    hold_hashes = set(sorted_hashes[mid:])

    assert len(dev_hashes & hold_hashes) == 0, "EXP-3 table SHA256 overlap!"

    dev_qas = [r for h in sorted_hashes[:mid] for r in records_by_table_hash[h]]
    hold_qas = [r for h in sorted_hashes[mid:] for r in records_by_table_hash[h]]

    dev_stems = {r["table_stem"] for r in dev_qas}
    hold_stems = {r["table_stem"] for r in hold_qas}
    # If two stems ever had different hashes, still enforce stem disjointness by dropping any stem collision from holdout
    stem_overlap = dev_stems & hold_stems
    if stem_overlap:
        hold_qas = [r for r in hold_qas if r["table_stem"] not in stem_overlap]
        hold_hashes = {r["table_sha256"] for r in hold_qas}
        hold_stems = {r["table_stem"] for r in hold_qas}

    assert len(dev_stems & hold_stems) == 0, "EXP-3 table stem overlap!"
    assert len(dev_hashes & hold_hashes) == 0, "EXP-3 table hash overlap!"

    (dev_dir / "exp3_dev_manifest.json").write_text(
        json.dumps(
            {
                "experiment": "EXP-3",
                "split": "dev_explore",
                "n_unique_tables": len(dev_hashes),
                "n_questions": len(dev_qas),
                "items": dev_qas,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (holdout_dir / "exp3_holdout_manifest.json").write_text(
        json.dumps(
            {
                "experiment": "EXP-3",
                "split": "holdout_confirm",
                "n_unique_tables": len(hold_hashes),
                "n_questions": len(hold_qas),
                "items": hold_qas,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return {
        "exp3_dev_unique_tables": len(dev_hashes),
        "exp3_dev_questions": len(dev_qas),
        "exp3_holdout_unique_tables": len(hold_hashes),
        "exp3_holdout_questions": len(hold_qas),
        "exp3_table_hash_intersection": len(dev_hashes & hold_hashes),
        "exp3_table_stem_intersection": len(dev_stems & hold_stems),
        "exp3_dev_manifest_sha256": sha256_bytes((dev_dir / "exp3_dev_manifest.json").read_bytes()),
        "exp3_holdout_manifest_sha256": sha256_bytes((holdout_dir / "exp3_holdout_manifest.json").read_bytes()),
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
    cert.update(build_exp2_splits(dev_dir, holdout_dir))
    cert.update(build_exp3_splits(local_dir / "datasets/chartqa_repo", dev_dir, holdout_dir))
    Path(args.cert_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.cert_out).write_text(json.dumps(cert, indent=2), encoding="utf-8")
    print(json.dumps(cert, indent=2))


if __name__ == "__main__":
    main()
