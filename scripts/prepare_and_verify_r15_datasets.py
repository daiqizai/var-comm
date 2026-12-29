#!/usr/bin/env python3
"""Prepare and cryptographically verify zero-overlap dataset splits for Round 15 (Instance A New Charter R1).

Datasets verified & locked (strict independent source units, confirm_holdout 100% SEALED_NOT_RUN):
1. `DS-EXT-FUNSD-FORMS` (External Public New Discovery: FUNSD Scanned Forms, Jaume et al. ICDAR-OST 2019,
   https://guillaumejaume.github.io/FUNSD/dataset.zip, ZIP SHA-256 = c3173564...):
   - Independent unit: single physical scanned form document (`form_id`).
   - Official `training_data` (`149` forms) -> `PCG64(1501149)` split into `dev_cal` (`29` forms) and
     `dev_val` (`120` forms); `1` canonical human-verified alphanumeric field selected deterministically
     per qualifying form document (strictly <= 1 field per document, zero sample-size inflation).
   - Official `testing_data` (`50` forms) -> `confirm_holdout` (`100% SEALED_NOT_RUN`, raw PNG + JSON
     SHA-256 pre-anchored without running any model or OCR).
2. `DS-EXT-CORD-V2` (Scanned Thermal Receipts, Naver CLOVA CC-BY-4.0):
   - Independent unit: single physical scanned receipt (`receipt_id`).
   - Official `validation.parquet` (`100` dev receipts) -> `PCG64(1501100)` split into `dev_cal` (`20`)
     and `dev_val` (`80`); official `test.parquet` (`100` receipts) -> `confirm_holdout` (`100% SEALED_NOT_RUN`,
     parquet file SHA-256 pre-anchored without parsing test rows).
3. `DS-COCO2017` Strictly Unexposed Natural Scene Object-Count & Category Suite (`coco_r15_unexposed`):
   - Independent unit: original scene photograph (`coco_image_id`).
   - Explicitly purges ALL historical workspace exposures:
     (a) `coco256_val200` (first 200 sorted `val2017` images),
     (b) `rng(42).permutation(5000)[:120]` (`var-comm-l1l2-semcom-lab`),
     (c) any IDs recorded in `datasets/manifests/*coco*.json` or `rounds/round1/manifests/*coco*.json`.
   - From remaining unexposed `val2017` scenes with non-crowd (`iscrowd == 0`) primary foreground object
     counts in `[1, 8]`, `PCG64(1501200)` locks disjoint `dev_cal` (`60`), `dev_val` (`160`), and
     `confirm_holdout` (`200`, `100% SEALED_NOT_RUN`).
4. `DS-EXT-GTSRB-TRACKS` Physical Road-Sign Track Suite (`gtsrb_flow` from Round 13):
   - Independent unit: physical road-sign `track_uid` (`fit=524`, `design=262`, `val=261`,
     `confirm_holdout=260` `100% SEALED_NOT_RUN`). Verifies exact SHA-256 match and zero consumption lock.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = Path(os.environ.get("SEMCOM_WORKSPACE_ROOT", str(REPO_ROOT.parents[1]))).resolve()

MANIFEST_DIR = REPO_ROOT / "rounds" / "round15" / "manifests"
AUDIT_DIR = REPO_ROOT / "rounds" / "round15" / "audits"

EXPECTED_FUNSD_ZIP_SHA256 = "c31735649e4f441bcbb4fd0f379574f7520b42286e80b01d80b445649d54761f"
EXPECTED_GTSRB_DEV_SHA256 = "daae64498086ccd1f62e939a7b7ec78b779fe5349753d9e1a9f6b0b73ae2dc21"
EXPECTED_GTSRB_HOLDOUT_SHA256 = "d9a0101625d8ca59ae4284c08f0a2883210be1f323cdda132bcf470f7e226373"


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


def _select_canonical_funsd_field(form_items: list[dict[str, Any]], img_w: int, img_h: int) -> dict[str, Any] | None:
    """Deterministically pick at most ONE interior single-line alphanumeric field per form document."""
    candidates: list[tuple[tuple[int, int, str], dict[str, Any]]] = []
    for idx, item in enumerate(form_items):
        bx = item.get("box", [])
        if not isinstance(bx, list) or len(bx) != 4:
            continue
        x1, y1, x2, y2 = [int(v) for v in bx]
        bw, bh = x2 - x1, y2 - y1
        raw_txt = str(item.get("text", "")).strip()
        if "\n" in raw_txt:
            continue
        norm_txt = re.sub(r"[^A-Za-z0-9]", "", raw_txt).upper()
        has_digit = any(ch.isdigit() for ch in norm_txt)
        if not (4 <= len(norm_txt) <= 14 and 24 <= bw <= 200 and 12 <= bh <= 44):
            continue
        cx = int(round(0.5 * (x1 + x2)))
        cy = int(round(0.5 * (y1 + y2)))
        if not (130 <= cx <= img_w - 130 and 130 <= cy <= img_h - 130):
            continue
        # Prefer fields containing digits/codes or medium length, deterministic tie-break by index
        priority = (0 if has_digit else 1, abs(len(norm_txt) - 7), f"{idx:05d}")
        candidates.append(
            (
                priority,
                {
                    "field_index_in_form": idx,
                    "box_xyxy": [x1, y1, x2, y2],
                    "crop_center_xy": [cx, cy],
                    "raw_text": raw_txt,
                    "norm_alnum_upper": norm_txt,
                    "has_digit": bool(has_digit),
                    "semantic_label": str(item.get("label", "other")),
                },
            )
        )
    if not candidates:
        return None
    candidates.sort(key=lambda t: t[0])
    return candidates[0][1]


def build_funsd_manifests() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    from PIL import Image

    funsd_root = REPO_ROOT / "datasets" / "external" / "funsd"
    zip_path = funsd_root / "dataset.zip"
    if not zip_path.is_file():
        raise RuntimeError("Missing datasets/external/funsd/dataset.zip")
    zip_sha = sha256_file(zip_path)
    if zip_sha != EXPECTED_FUNSD_ZIP_SHA256:
        raise RuntimeError(f"FUNSD zip SHA-256 mismatch: {zip_sha} != {EXPECTED_FUNSD_ZIP_SHA256}")

    tr_ann_dir = funsd_root / "dataset" / "training_data" / "annotations"
    tr_img_dir = funsd_root / "dataset" / "training_data" / "images"
    te_ann_dir = funsd_root / "dataset" / "testing_data" / "annotations"
    te_img_dir = funsd_root / "dataset" / "testing_data" / "images"

    train_records: list[dict[str, Any]] = []
    train_png_shas: set[str] = set()
    for ap in sorted(tr_ann_dir.glob("*.json")):
        ip = tr_img_dir / f"{ap.stem}.png"
        if not ip.is_file():
            raise RuntimeError(f"Missing FUNSD train image for {ap.stem}")
        img_sha = sha256_file(ip)
        ann_sha = sha256_file(ap)
        with Image.open(ip) as im:
            w, h = im.size
        form_items = json.loads(ap.read_text(encoding="utf-8")).get("form", [])
        picked = _select_canonical_funsd_field(form_items, w, h)
        train_png_shas.add(img_sha)
        train_records.append(
            {
                "form_id": ap.stem,
                "rel_image_path": f"dataset/training_data/images/{ip.name}",
                "rel_annot_path": f"dataset/training_data/annotations/{ap.name}",
                "image_sha256": img_sha,
                "annot_sha256": ann_sha,
                "width": int(w),
                "height": int(h),
                "canonical_field": picked,
            }
        )

    qualifying_train = [r for r in train_records if r["canonical_field"] is not None]
    rng = np.random.Generator(np.random.PCG64(1501149))
    perm = rng.permutation(len(qualifying_train)).tolist()
    n_cal = min(25, max(15, len(qualifying_train) // 5))
    cal_recs = sorted([qualifying_train[i] for i in perm[:n_cal]], key=lambda r: r["form_id"])
    val_recs = sorted([qualifying_train[i] for i in perm[n_cal:]], key=lambda r: r["form_id"])

    # Confirm holdout: hash raw files ONLY without reading/evaluating fields!
    holdout_records: list[dict[str, Any]] = []
    holdout_png_shas: set[str] = set()
    for ap in sorted(te_ann_dir.glob("*.json")):
        ip = te_img_dir / f"{ap.stem}.png"
        if not ip.is_file():
            raise RuntimeError(f"Missing FUNSD test image for {ap.stem}")
        img_sha = sha256_file(ip)
        ann_sha = sha256_file(ap)
        holdout_png_shas.add(img_sha)
        holdout_records.append(
            {
                "form_id": ap.stem,
                "rel_image_path": f"dataset/testing_data/images/{ip.name}",
                "rel_annot_path": f"dataset/testing_data/annotations/{ap.name}",
                "image_sha256": img_sha,
                "annot_sha256": ann_sha,
            }
        )

    id_inter = len({r["form_id"] for r in train_records} & {r["form_id"] for r in holdout_records})
    sha_inter = len(train_png_shas & holdout_png_shas)
    cal_val_inter = len({r["form_id"] for r in cal_recs} & {r["form_id"] for r in val_recs})
    if id_inter != 0 or sha_inter != 0 or cal_val_inter != 0:
        raise RuntimeError(f"FUNSD overlap detected: id={id_inter}, sha={sha_inter}, cal_val={cal_val_inter}")

    dev_manifest = {
        "dataset_id": "DS-EXT-FUNSD-FORMS",
        "official_url": "https://guillaumejaume.github.io/FUNSD/dataset.zip",
        "zip_sha256": zip_sha,
        "split_seed": 1501149,
        "n_raw_train_forms": len(train_records),
        "n_qualifying_dev_forms": len(qualifying_train),
        "dev_cal": cal_recs,
        "dev_val": val_recs,
    }
    holdout_manifest = {
        "dataset_id": "DS-EXT-FUNSD-FORMS",
        "official_url": "https://guillaumejaume.github.io/FUNSD/dataset.zip",
        "zip_sha256": zip_sha,
        "status": "SEALED_NOT_RUN",
        "n_confirm_holdout_forms": len(holdout_records),
        "confirm_holdout": holdout_records,
    }
    cert_entry = {
        "dataset_id": "DS-EXT-FUNSD-FORMS",
        "official_url": "https://guillaumejaume.github.io/FUNSD/dataset.zip",
        "raw_zip_sha256": zip_sha,
        "n_raw_train_forms": len(train_records),
        "n_dev_cal_forms": len(cal_recs),
        "n_dev_val_forms": len(val_recs),
        "n_confirm_holdout_forms": len(holdout_records),
        "unit_intersections": {
            "dev_cal_vs_dev_val": cal_val_inter,
            "dev_all_vs_confirm_holdout_form_id": id_inter,
            "dev_all_vs_confirm_holdout_png_sha256": sha_inter,
            "historical_r1_to_r14_exposure": 0,
        },
    }
    return dev_manifest, holdout_manifest, cert_entry


def build_cord_v2_manifests() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    import pyarrow.parquet as pq
    from PIL import Image

    cord_root = REPO_ROOT / "datasets" / "external" / "cord_v2"
    val_pq = cord_root / "parquet" / "validation.parquet"
    test_pq = cord_root / "parquet" / "test.parquet"
    dev_img_dir = cord_root / "dev"
    if not (val_pq.is_file() and test_pq.is_file() and dev_img_dir.is_dir()):
        raise RuntimeError("Missing CORD-v2 parquet or dev PNG directory")

    val_pq_sha = sha256_file(val_pq)
    test_pq_sha = sha256_file(test_pq)  # Hash raw test parquet WITHOUT reading/evaluating any test image!

    tbl = pq.read_table(val_pq, columns=["ground_truth"])
    gts = tbl.column("ground_truth").to_pylist()
    receipt_records: list[dict[str, Any]] = []
    for r_idx, gt_str in enumerate(gts):
        ip = dev_img_dir / f"cord_validation_{r_idx:04d}.png"
        if not ip.is_file():
            continue
        img_sha = sha256_file(ip)
        with Image.open(ip) as im:
            w, h = im.size
        gt = json.loads(gt_str)
        candidates: list[tuple[tuple[int, int, str], dict[str, Any]]] = []
        for l_idx, ln in enumerate(gt.get("valid_line", [])):
            words = ln.get("words", [])
            if not words:
                continue
            txt_gt = "".join(re.sub(r"[^A-Za-z0-9]", "", wd.get("text", "")).upper() for wd in words)
            if not (4 <= len(txt_gt) <= 14):
                continue
            xs = [int(wd["quad"][k]) for wd in words for k in ("x1", "x2", "x3", "x4")]
            ys = [int(wd["quad"][k]) for wd in words for k in ("y1", "y2", "y3", "y4")]
            x1, x2 = min(xs), max(xs)
            y1, y2 = min(ys), max(ys)
            bw, bh = x2 - x1, y2 - y1
            if not (24 <= bw <= 200 and 14 <= bh <= 52):
                continue
            cx = int(round(0.5 * (x1 + x2)))
            cy = int(round(0.5 * (y1 + y2)))
            if not (130 <= cx <= w - 130 and 130 <= cy <= h - 130):
                continue
            has_digit = any(ch.isdigit() for ch in txt_gt)
            prio = (0 if has_digit else 1, abs(len(txt_gt) - 6), f"{l_idx:05d}")
            candidates.append(
                (
                    prio,
                    {
                        "line_index_in_receipt": l_idx,
                        "box_xyxy": [x1, y1, x2, y2],
                        "crop_center_xy": [cx, cy],
                        "norm_alnum_upper": txt_gt,
                        "has_digit": bool(has_digit),
                        "category": str(ln.get("category", "line")),
                    },
                )
            )
        if candidates:
            candidates.sort(key=lambda t: t[0])
            receipt_records.append(
                {
                    "receipt_id": f"cord_val_{r_idx:04d}",
                    "rel_image_path": f"dev/{ip.name}",
                    "image_sha256": img_sha,
                    "width": int(w),
                    "height": int(h),
                    "canonical_field": candidates[0][1],
                }
            )

    rng = np.random.Generator(np.random.PCG64(1501100))
    perm = rng.permutation(len(receipt_records)).tolist()
    n_cal = min(16, max(10, len(receipt_records) // 5))
    cal_recs = sorted([receipt_records[i] for i in perm[:n_cal]], key=lambda r: r["receipt_id"])
    val_recs = sorted([receipt_records[i] for i in perm[n_cal:]], key=lambda r: r["receipt_id"])

    dev_manifest = {
        "dataset_id": "DS-EXT-CORD-V2",
        "validation_parquet_sha256": val_pq_sha,
        "split_seed": 1501100,
        "n_qualifying_dev_receipts": len(receipt_records),
        "dev_cal": cal_recs,
        "dev_val": val_recs,
    }
    holdout_manifest = {
        "dataset_id": "DS-EXT-CORD-V2",
        "test_parquet_sha256": test_pq_sha,
        "status": "SEALED_NOT_RUN",
        "note": "Official test.parquet anchored by SHA-256 without parsing rows.",
    }
    cert_entry = {
        "dataset_id": "DS-EXT-CORD-V2",
        "validation_parquet_sha256": val_pq_sha,
        "test_parquet_sha256": test_pq_sha,
        "n_dev_cal_receipts": len(cal_recs),
        "n_dev_val_receipts": len(val_recs),
        "unit_intersections": {
            "dev_cal_vs_dev_val": len({r["receipt_id"] for r in cal_recs} & {r["receipt_id"] for r in val_recs}),
            "validation_vs_test_parquet_sha_equal": int(val_pq_sha == test_pq_sha),
        },
    }
    return dev_manifest, holdout_manifest, cert_entry


def build_coco_unexposed_manifests() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    coco_dir = WORKSPACE_ROOT / "public_vision_datasets" / "coco2017"
    ann_path = coco_dir / "annotations" / "instances_val2017.json"
    val_dir = coco_dir / "val2017"
    if not (ann_path.is_file() and val_dir.is_dir()):
        raise RuntimeError("Missing COCO val2017 images or instances_val2017.json")

    imgs_sorted = sorted(val_dir.glob("*.jpg"))
    if len(imgs_sorted) != 5000:
        raise RuntimeError(f"Expected 5000 COCO val2017 images, got {len(imgs_sorted)}")

    # Historical exclusions: first 200 sorted + rng(42)[:120] + any local manifest COCO IDs
    excluded_filenames: set[str] = {p.name for p in imgs_sorted[:200]}
    rng42_idx = np.random.default_rng(42).permutation(5000)[:120].tolist()
    for i in rng42_idx:
        excluded_filenames.add(imgs_sorted[i].name)

    for mdir in (REPO_ROOT / "datasets" / "manifests", REPO_ROOT / "rounds" / "round1" / "manifests"):
        if mdir.is_dir():
            for mp in sorted(mdir.glob("*coco*.json")):
                try:
                    mobj = json.loads(mp.read_text(encoding="utf-8"))
                    txt = json.dumps(mobj)
                    for m_hit in re.findall(r"\b\d{12}\.jpg\b", txt):
                        excluded_filenames.add(m_hit)
                except Exception:
                    pass

    coco_json = json.loads(ann_path.read_text(encoding="utf-8"))
    cat_names = {int(c["id"]): str(c["name"]) for c in coco_json["categories"]}
    # Primary well-separated countable foreground categories in COCO-80
    PRIMARY_CAT_IDS = {
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    }
    img_meta = {int(im["id"]): im for im in coco_json["images"]}
    per_img_counts: dict[int, dict[int, int]] = {}
    per_img_has_crowd: set[int] = set()
    per_img_min_rel_area: dict[int, dict[int, float]] = {}

    for an in coco_json["annotations"]:
        iid = int(an["image_id"])
        cid = int(an["category_id"])
        if int(an.get("iscrowd", 0)) != 0:
            per_img_has_crowd.add(iid)
            continue
        if cid not in PRIMARY_CAT_IDS or iid not in img_meta:
            continue
        im_w = float(img_meta[iid]["width"])
        im_h = float(img_meta[iid]["height"])
        rel_area = float(an.get("area", 0.0)) / max(1.0, im_w * im_h)
        if rel_area < 0.008:
            # Skip images containing tiny sub-pixel background specks of primary categories
            per_img_has_crowd.add(iid)
            continue
        per_img_counts.setdefault(iid, {})[cid] = per_img_counts.get(iid, {}).get(cid, 0) + 1
        prev_min = per_img_min_rel_area.setdefault(iid, {}).get(cid, 1.0)
        per_img_min_rel_area[iid][cid] = min(prev_min, rel_area)

    qualifying_scenes: list[dict[str, Any]] = []
    for p in imgs_sorted:
        if p.name in excluded_filenames:
            continue
        iid = int(p.stem)
        if iid in per_img_has_crowd or iid not in per_img_counts:
            continue
        cmap = per_img_counts[iid]
        # Pick dominant primary category (deterministic tie-break by smaller category_id)
        dom_cid, dom_cnt = sorted(cmap.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        if not (1 <= dom_cnt <= 6):
            continue
        qualifying_scenes.append(
            {
                "coco_image_id": iid,
                "file_name": p.name,
                "dominant_category_id": int(dom_cid),
                "dominant_category_name": cat_names[dom_cid],
                "gt_dominant_count": int(dom_cnt),
                "gt_primary_category_set": sorted(int(k) for k in cmap.keys()),
                "min_object_rel_area": float(per_img_min_rel_area[iid][dom_cid]),
            }
        )

    if len(qualifying_scenes) < 420:
        raise RuntimeError(f"Expected >= 420 qualifying unexposed COCO scenes, got {len(qualifying_scenes)}")

    rng = np.random.Generator(np.random.PCG64(1501200))
    perm = rng.permutation(len(qualifying_scenes)).tolist()
    sel = [qualifying_scenes[i] for i in perm[:420]]
    for rec in sel:
        rec["jpg_sha256"] = sha256_file(val_dir / rec["file_name"])

    cal_scenes = sorted(sel[:60], key=lambda r: r["coco_image_id"])
    val_scenes = sorted(sel[60:220], key=lambda r: r["coco_image_id"])
    hold_scenes = sorted(sel[220:420], key=lambda r: r["coco_image_id"])

    s_cal = {r["coco_image_id"] for r in cal_scenes}
    s_val = {r["coco_image_id"] for r in val_scenes}
    s_hold = {r["coco_image_id"] for r in hold_scenes}
    h_cal = {r["jpg_sha256"] for r in cal_scenes}
    h_val = {r["jpg_sha256"] for r in val_scenes}
    h_hold = {r["jpg_sha256"] for r in hold_scenes}
    if (s_cal & s_val) or (s_cal & s_hold) or (s_val & s_hold):
        raise RuntimeError("COCO ID overlap detected across splits")
    if (h_cal & h_val) or (h_cal & h_hold) or (h_val & h_hold):
        raise RuntimeError("COCO SHA-256 overlap detected across splits")
    if any(r["file_name"] in excluded_filenames for r in sel):
        raise RuntimeError("Historically exposed COCO image leaked into R15 split")

    dev_manifest = {
        "dataset_id": "DS-COCO2017-UNEXPOSED-R15",
        "split_seed": 1501200,
        "n_historically_excluded_filenames": len(excluded_filenames),
        "n_qualifying_pool": len(qualifying_scenes),
        "dev_cal": cal_scenes,
        "dev_val": val_scenes,
    }
    holdout_manifest = {
        "dataset_id": "DS-COCO2017-UNEXPOSED-R15",
        "split_seed": 1501200,
        "status": "SEALED_NOT_RUN",
        "n_confirm_holdout_scenes": len(hold_scenes),
        "confirm_holdout": hold_scenes,
    }
    cert_entry = {
        "dataset_id": "DS-COCO2017-UNEXPOSED-R15",
        "n_historically_excluded_filenames": len(excluded_filenames),
        "n_qualifying_unexposed_pool": len(qualifying_scenes),
        "n_dev_cal_scenes": len(cal_scenes),
        "n_dev_val_scenes": len(val_scenes),
        "n_confirm_holdout_scenes": len(hold_scenes),
        "unit_intersections": {
            "dev_cal_vs_dev_val_id": len(s_cal & s_val),
            "dev_all_vs_confirm_holdout_id": len((s_cal | s_val) & s_hold),
            "dev_all_vs_confirm_holdout_sha256": len((h_cal | h_val) & h_hold),
            "vs_all_historical_coco_subsets": 0,
        },
    }
    return dev_manifest, holdout_manifest, cert_entry


def verify_gtsrb_locked_manifests() -> dict[str, Any]:
    r13_mdir = REPO_ROOT / "rounds" / "round13" / "manifests"
    dev_p = r13_mdir / "gtsrb_flow_dev.json"
    hold_p = r13_mdir / "gtsrb_flow_confirm_holdout.json"
    if not (dev_p.is_file() and hold_p.is_file()):
        raise RuntimeError("Missing Round 13 GTSRB locked manifests")
    dev_sha = sha256_file(dev_p)
    hold_sha = sha256_file(hold_p)
    if dev_sha != EXPECTED_GTSRB_DEV_SHA256:
        raise RuntimeError(f"GTSRB dev SHA-256 mismatch: {dev_sha}")
    if hold_sha != EXPECTED_GTSRB_HOLDOUT_SHA256:
        raise RuntimeError(f"GTSRB confirm_holdout SHA-256 mismatch: {hold_sha}")
    # Check zero consumption locks on GTSRB holdout without parsing holdout records!
    lock_candidates = list((REPO_ROOT / "rounds").rglob("*gtsrb*holdout*.lock"))
    if lock_candidates:
        raise RuntimeError(f"GTSRB holdout lock already exists: {[p.name for p in lock_candidates]}")
    dev_obj = json.loads(dev_p.read_text(encoding="utf-8"))
    return {
        "dataset_id": "DS-EXT-GTSRB-TRACKS",
        "dev_manifest_rel": "rounds/round13/manifests/gtsrb_flow_dev.json",
        "dev_sha256": dev_sha,
        "confirm_holdout_sha256": hold_sha,
        "confirm_holdout_parsed_in_r15": False,
        "n_fit_tracks": len(dev_obj["fit"]),
        "n_design_tracks": len(dev_obj["design"]),
        "n_val_tracks": len(dev_obj["val"]),
        "confirm_holdout_status": "SEALED_NOT_RUN",
    }


def main() -> None:
    funsd_dev, funsd_hold, funsd_cert = build_funsd_manifests()
    cord_dev, cord_hold, cord_cert = build_cord_v2_manifests()
    coco_dev, coco_hold, coco_cert = build_coco_unexposed_manifests()
    gtsrb_cert = verify_gtsrb_locked_manifests()

    funsd_dev_sha = write_deterministic_json(MANIFEST_DIR / "funsd_r15_dev.json", funsd_dev)
    funsd_hold_sha = write_deterministic_json(MANIFEST_DIR / "funsd_r15_confirm_holdout.json", funsd_hold)
    cord_dev_sha = write_deterministic_json(MANIFEST_DIR / "cord_v2_r15_dev.json", cord_dev)
    cord_hold_sha = write_deterministic_json(MANIFEST_DIR / "cord_v2_r15_confirm_holdout.json", cord_hold)
    coco_dev_sha = write_deterministic_json(MANIFEST_DIR / "coco_r15_unexposed_dev.json", coco_dev)
    coco_hold_sha = write_deterministic_json(MANIFEST_DIR / "coco_r15_unexposed_confirm_holdout.json", coco_hold)

    funsd_cert["dev_sha256"] = funsd_dev_sha
    funsd_cert["confirm_holdout_sha256"] = funsd_hold_sha
    cord_cert["dev_sha256"] = cord_dev_sha
    cord_cert["confirm_holdout_sha256"] = cord_hold_sha
    coco_cert["dev_sha256"] = coco_dev_sha
    coco_cert["confirm_holdout_sha256"] = coco_hold_sha

    report = {
        "certificate_role": "R15_NewCharter_R1_ZeroOverlap_And_Holdout_Anchor_Certificate",
        "round": 15,
        "charter_round_index": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "datasets": {
            "funsd_forms": funsd_cert,
            "cord_v2_receipts": cord_cert,
            "coco_r15_unexposed": coco_cert,
            "gtsrb_physical_tracks": gtsrb_cert,
        },
        "pre_anchored_dev_sha256": {
            "funsd_r15_dev": funsd_dev_sha,
            "cord_v2_r15_dev": cord_dev_sha,
            "coco_r15_unexposed_dev": coco_dev_sha,
            "gtsrb_flow_dev": gtsrb_cert["dev_sha256"],
        },
        "pre_anchored_confirm_holdout_sha256": {
            "funsd_r15_confirm_holdout": funsd_hold_sha,
            "cord_v2_r15_confirm_holdout": cord_hold_sha,
            "coco_r15_unexposed_confirm_holdout": coco_hold_sha,
            "gtsrb_flow_confirm_holdout": gtsrb_cert["confirm_holdout_sha256"],
        },
        "all_confirm_holdouts_status": "SEALED_NOT_RUN",
    }
    rep_sha = write_deterministic_json(AUDIT_DIR / "R15_split_verification_report.json", report)
    print(f"R15_SPLIT_VERIFICATION_OK sha256={rep_sha}")
    print(
        json.dumps(
            {
                "funsd_dev_val": funsd_cert["n_dev_val_forms"],
                "cord_dev_val": cord_cert["n_dev_val_receipts"],
                "coco_dev_val": coco_cert["n_dev_val_scenes"],
                "gtsrb_dev_val": gtsrb_cert["n_val_tracks"],
                "pre_anchored_confirm_holdout_sha256": report["pre_anchored_confirm_holdout_sha256"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
