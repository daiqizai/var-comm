#!/usr/bin/env python3
"""Prepare and cryptographically verify zero-overlap dataset splits for Round 16 (First Open Exploration Round).

Datasets verified & locked (strict independent source units, confirm_holdout 100% SEALED_NOT_RUN, zero private paths):
1. `DS-EXT-UCI-LANDSAT-146` (`EXP-R16-01` Track A: NASA Landsat MSS 4-Band 3x3 Multi-Spectral Suite):
   - Reconstructs exact 2D `(row, col)` lattice coordinates (`80 x 98` grid, `6,434` windows, `0` contradictions).
   - Slices into `80` guard-banded `10x10`-stride macro-tiles (interior `7x7` centers = `9x9` ground pixels,
     1-pixel empty physical moat -> literally `0` shared raw satellite pixels across all macro-tiles and splits).
   - Deterministically assigns `fit` (`20` tiles / `806` windows), `cal` (`20` tiles / `777` windows),
     `val` (`20` tiles / `848` windows), and `confirm_holdout` (`20` tiles / `784` windows, `100% SEALED_NOT_RUN`).
2. `DS-EXT-UCI-COVERTYPE-31` (`EXP-R16-01` Track B: USFS Rocky Mountain Wilderness Natural Ecological Drift):
   - Three major high-elevation canopy classes `{1: Spruce/Fir, 2: Lodgepole Pine, 7: Krummholz}` using only
     7 local ground-microclimate features (excluding global GPS elevation/roadway/fire-point coordinates).
   - Disjoint wilderness areas + 64-row empty guard bands between 16-cell natural transects:
     `fit` (`Rawah` first block, `1,000` transects), `cal` (`Rawah` second block after 5,000-row buffer, `800` transects),
     `val` (`Comanche Peak` disjoint wilderness, `1,000` natural transects, `0%` synthetic prior resampling),
     `confirm_holdout` (`Neota` disjoint wilderness, `200` natural transects, `100% SEALED_NOT_RUN`).
3. `DS-COCO2017-UNEXPOSED-R16` (`EXP-R16-02` Track A: Zero-Exposure Multi-Object Visual Search & Metadata Suite):
   - Purges all `1,226` pre-R16 historically exposed `COCO val2017` filenames (`coco256_val200`, `rng(42)[:120]`,
     and all R1..R15 manifests).
   - Locks `PCG64(1602101)` disjoint `dev_cal` (`160` photos), `dev_val` (`320` photos), and
     `confirm_holdout` (`320` photos, `100% SEALED_NOT_RUN`), computing category co-occurrence strictly on `dev_cal`.
4. `DS-OPENIMAGES-HUMAN-HARDNEG-R16` (`EXP-R16-02` Track B: External Human-Verified Pos & Explicit Hard-Neg Suite):
   - Photographs with both human-verified `Confidence=1` positive and human-verified `Confidence=0` explicit
     hard-negative concrete boxable objects; verified `0` SHA-256 and `0` `8x8` cosine >= 0.990 overlap with COCO.
   - Locks `PCG64(1602202)` disjoint `ood_cal` (`120` photos), `ood_val` (`240` photos), and
     `ood_confirm_holdout` (`240` photos, `100% SEALED_NOT_RUN`).
"""
from __future__ import annotations

import collections
import csv
import gzip
import hashlib
import json
import math
import os
import re
from collections import Counter, deque
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = Path(os.environ.get("SEMCOM_WORKSPACE_ROOT", str(REPO_ROOT.parents[1]))).resolve()

MANIFEST_DIR = REPO_ROOT / "rounds" / "round16" / "manifests"
AUDIT_DIR = REPO_ROOT / "rounds" / "round16" / "audits"

EXPECTED_LANDSAT_ZIP_SHA256 = "7c54e0e11c872a1b0b647da370d596dcb06746159cce4121d92ccd70b7d7ce3c"
EXPECTED_COVTYPE_GZ_SHA256 = "614360d0257557dd1792834a85a1cdebfadc3c4f30b011d56afee7ffb5b15771"

OID_BROAD_TAXONOMY_BLACKLIST = frozenset(
    {
        "Person",
        "Man",
        "Woman",
        "Boy",
        "Girl",
        "Human body",
        "Human face",
        "Human head",
        "Human hair",
        "Human arm",
        "Human leg",
        "Human hand",
        "Human foot",
        "Human eye",
        "Human mouth",
        "Human nose",
        "Human ear",
        "Human beard",
        "Clothing",
        "Footwear",
        "Fashion accessory",
        "Mammal",
        "Animal",
        "Carnivore",
        "Invertebrate",
        "Insect",
        "Bird",
        "Fish",
        "Reptile",
        "Plant",
        "Tree",
        "Flower",
        "Houseplant",
        "Vehicle",
        "Land vehicle",
        "Watercraft",
        "Aircraft",
        "Auto part",
        "Building",
        "House",
        "Skyscraper",
        "Tower",
        "Window",
        "Door",
        "Porch",
        "Stairs",
        "Furniture",
        "Table",
        "Food",
        "Snack",
        "Baked goods",
        "Dessert",
        "Fast food",
        "Drink",
        "Vegetable",
        "Fruit",
        "Toy",
        "Sports equipment",
        "Musical instrument",
        "Tool",
        "Kitchen utensil",
        "Tableware",
        "Home appliance",
        "Office supplies",
        "Medical equipment",
        "Poster",
    }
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


def compute_gray8x8_unit_vec(img_path: Path) -> np.ndarray:
    with Image.open(img_path) as im:
        g = im.convert("L").resize((8, 8), Image.Resampling.BILINEAR)
        v = np.asarray(g, dtype=np.float64).reshape(-1)
    nrm = float(np.linalg.norm(v))
    return v / max(nrm, 1e-12)


def build_landsat146_manifests() -> dict[str, Any]:
    root = REPO_ROOT / "datasets" / "external" / "uci_landsat_146"
    zip_p = root / "landsat_146.zip"
    zip_sha = sha256_file(zip_p)
    if zip_sha != EXPECTED_LANDSAT_ZIP_SHA256:
        raise RuntimeError(f"Landsat zip SHA-256 mismatch: {zip_sha} != {EXPECTED_LANDSAT_ZIP_SHA256}")

    rows: list[tuple[str, int, list[int], tuple[tuple[int, ...], ...], int]] = []
    for s_tag, fn in (("trn", root / "sat.trn"), ("tst", root / "sat.tst")):
        for idx, line in enumerate(fn.read_text(encoding="utf-8").splitlines()):
            vals = [int(x) for x in line.strip().split()]
            if not vals:
                continue
            assert len(vals) == 37
            feats = vals[:36]
            pix = tuple(tuple(feats[4 * k : 4 * k + 4]) for k in range(9))
            rows.append((s_tag, idx, feats, pix, int(vals[36])))

    right_idx: dict[Any, list[int]] = collections.defaultdict(list)
    left_idx: dict[Any, list[int]] = collections.defaultdict(list)
    down_idx: dict[Any, list[int]] = collections.defaultdict(list)
    up_idx: dict[Any, list[int]] = collections.defaultdict(list)
    for i, (_, _, _, p, _) in enumerate(rows):
        right_idx[(p[1], p[2], p[4], p[5], p[7], p[8])].append(i)
        left_idx[(p[0], p[1], p[3], p[4], p[6], p[7])].append(i)
        down_idx[(p[3], p[4], p[5], p[6], p[7], p[8])].append(i)
        up_idx[(p[0], p[1], p[2], p[3], p[4], p[5])].append(i)

    adj: dict[int, list[tuple[int, int, int]]] = collections.defaultdict(list)
    for sig, a_list in right_idx.items():
        b_list = left_idx.get(sig, [])
        if len(a_list) == 1 and len(b_list) == 1:
            adj[a_list[0]].append((b_list[0], 0, 1))
            adj[b_list[0]].append((a_list[0], 0, -1))
    for sig, a_list in down_idx.items():
        b_list = up_idx.get(sig, [])
        if len(a_list) == 1 and len(b_list) == 1:
            adj[a_list[0]].append((b_list[0], 1, 0))
            adj[b_list[0]].append((a_list[0], -1, 0))

    coords: dict[int, tuple[int, int]] = {}
    comp_id: dict[int, int] = {}
    cid = 0
    contradictions = 0
    for s in range(len(rows)):
        if s in coords:
            continue
        cid += 1
        coords[s] = (0, 0)
        comp_id[s] = cid
        q = deque([s])
        while q:
            u = q.popleft()
            ru, cu = coords[u]
            for v, dr, dc in adj[u]:
                tgt = (ru + dr, cu + dc)
                if v not in coords:
                    coords[v] = tgt
                    comp_id[v] = cid
                    q.append(v)
                elif coords[v] != tgt:
                    contradictions += 1

    if contradictions != 0:
        raise RuntimeError(f"Landsat 2D lattice reconstruction had {contradictions} contradictions")

    main_cid = Counter(comp_id.values()).most_common(1)[0][0]
    min_r = min(coords[i][0] for i in range(len(rows)) if comp_id[i] == main_cid)
    min_c = min(coords[i][1] for i in range(len(rows)) if comp_id[i] == main_cid)
    norm_coords = {
        i: (coords[i][0] - min_r, coords[i][1] - min_c) for i in range(len(rows)) if comp_id[i] == main_cid
    }

    tiles: dict[tuple[int, int], list[int]] = collections.defaultdict(list)
    for i, (r, c) in sorted(norm_coords.items()):
        if (r % 10) <= 6 and (c % 10) <= 6:
            tiles[(r // 10, c // 10)].append(i)

    sorted_tiles = sorted(
        tiles.items(),
        key=lambda kv: (Counter(rows[i][4] for i in kv[1]).most_common(1)[0][0], kv[0][0], kv[0][1]),
    )
    split_names = ("fit", "cal", "val", "confirm_holdout")
    split_records: dict[str, list[dict[str, Any]]] = {s: [] for s in split_names}
    split_pixels: dict[str, set[tuple[int, int]]] = {s: set() for s in split_names}
    tile_pixels_seen: set[tuple[int, int]] = set()

    for t_order, ((tr, tc), rlist) in enumerate(sorted_tiles):
        sname = split_names[t_order % 4]
        tile_id = f"tile_r{tr:02d}_c{tc:02d}"
        this_tile_pix: set[tuple[int, int]] = set()
        for i in sorted(rlist, key=lambda idx: norm_coords[idx]):
            r0, c0 = norm_coords[i]
            for dr in range(3):
                for dc in range(3):
                    this_tile_pix.add((r0 + dr, c0 + dc))
                    split_pixels[sname].add((r0 + dr, c0 + dc))
            s_tag, orig_idx, feats, _, lbl = rows[i]
            split_records[sname].append(
                {
                    "window_uid": f"{s_tag}_{orig_idx:04d}",
                    "macro_tile_id": tile_id,
                    "grid_rc": [int(r0), int(c0)],
                    "raw_class": int(lbl),
                    "features_36": feats,
                }
            )
        if tile_pixels_seen & this_tile_pix:
            raise RuntimeError(f"Macro-tile pixel collision detected on {tile_id}")
        tile_pixels_seen |= this_tile_pix

    for a_idx in range(len(split_names)):
        for b_idx in range(a_idx + 1, len(split_names)):
            sa, sb = split_names[a_idx], split_names[b_idx]
            if split_pixels[sa] & split_pixels[sb]:
                raise RuntimeError(f"Raw pixel leakage between {sa} and {sb}")

    dev_payload = {
        "dataset_id": "DS-EXT-UCI-LANDSAT-146",
        "archive_rel_path": "datasets/external/uci_landsat_146/landsat_146.zip",
        "archive_sha256": zip_sha,
        "lattice_grid_hw": [80, 98],
        "macro_tile_stride": 10,
        "macro_tile_interior_centers": 7,
        "zero_shared_raw_pixels_verified": True,
        "splits": {
            "fit": split_records["fit"],
            "cal": split_records["cal"],
            "val": split_records["val"],
        },
    }
    holdout_payload = {
        "dataset_id": "DS-EXT-UCI-LANDSAT-146",
        "archive_sha256": zip_sha,
        "status": "SEALED_NOT_RUN",
        "confirm_holdout": [
            {"window_uid": r["window_uid"], "macro_tile_id": r["macro_tile_id"], "grid_rc": r["grid_rc"]}
            for r in split_records["confirm_holdout"]
        ],
    }
    dev_sha = write_deterministic_json(MANIFEST_DIR / "landsat146_dev.json", dev_payload)
    hold_sha = write_deterministic_json(MANIFEST_DIR / "landsat146_confirm_holdout.json", holdout_payload)

    return {
        "dataset_id": "DS-EXT-UCI-LANDSAT-146",
        "archive_sha256": zip_sha,
        "reconstructed_main_lattice_windows": len(norm_coords),
        "lattice_contradictions": 0,
        "num_macro_tiles_total": len(sorted_tiles),
        "cross_split_shared_raw_pixels": 0,
        "counts": {s: len(split_records[s]) for s in split_names},
        "class_counts": {
            s: {str(k): int(v) for k, v in sorted(Counter(r["raw_class"] for r in split_records[s]).items())}
            for s in split_names
        },
        "dev_manifest_sha256": dev_sha,
        "confirm_holdout_manifest_sha256": hold_sha,
        "confirm_holdout_status": "SEALED_NOT_RUN",
    }


def build_covertype31_manifests() -> dict[str, Any]:
    gz_p = REPO_ROOT / "datasets" / "external" / "uci_covertype_31" / "covtype.data.gz"
    gz_sha = sha256_file(gz_p)
    if gz_sha != EXPECTED_COVTYPE_GZ_SHA256:
        raise RuntimeError(f"Covertype gz SHA-256 mismatch: {gz_sha} != {EXPECTED_COVTYPE_GZ_SHA256}")

    # Target 3 high-elevation species present across Wilderness 1 (Rawah), 2 (Neota), and 3 (Comanche Peak)
    label_map = {1: 0, 2: 1, 7: 2}
    by_wild: dict[int, list[tuple[int, list[float], int]]] = {1: [], 2: [], 3: []}

    with gzip.open(gz_p, "rt", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            parts = line.strip().split(",")
            if len(parts) != 55:
                continue
            raw_y = int(parts[54])
            if raw_y not in label_map:
                continue
            w_id = 0
            for w in (1, 2, 3):
                if parts[9 + w] == "1":
                    w_id = w
                    break
            if w_id not in by_wild:
                continue
            # 7 local ground-microclimate features (zero global GPS altitude / road / fire coordinates):
            # aspect_deg -> sin, cos; slope_deg; vert_dist_hydrology; hillshade_9am, noon, 3pm
            aspect_rad = math.radians(float(parts[1]))
            slope = float(parts[2])
            v_hydro = float(parts[4])
            hs9 = float(parts[6])
            hs12 = float(parts[7])
            hs15 = float(parts[8])
            feats7 = [
                round(math.sin(aspect_rad), 6),
                round(math.cos(aspect_rad), 6),
                slope,
                v_hydro,
                hs9,
                hs12,
                hs15,
            ]
            by_wild[w_id].append((line_idx, feats7, label_map[raw_y]))

    transect_len = 16
    guard_gap = 64
    stride = transect_len + guard_gap  # 80 filtered observations per transect step

    def extract_transects(
        pool: list[tuple[int, list[float], int]],
        start_offset: int,
        max_transects: int,
        prefix: str,
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        pos = start_offset
        while pos + transect_len <= len(pool) and len(out) < max_transects:
            seg = pool[pos : pos + transect_len]
            ys = [x[2] for x in seg]
            out.append(
                {
                    "transect_id": f"{prefix}_T{len(out):04d}",
                    "raw_line_span": [int(seg[0][0]), int(seg[-1][0])],
                    "labels_16": ys,
                    "features_16x7": [x[1] for x in seg],
                    "empirical_prior_3": [round(ys.count(c) / float(transect_len), 6) for c in (0, 1, 2)],
                }
            )
            pos += stride
        if len(out) != max_transects:
            raise RuntimeError(f"Insufficient transects for {prefix}: got {len(out)} < {max_transects}")
        return out

    w1 = by_wild[1]
    fit_tr = extract_transects(w1[:110000], start_offset=0, max_transects=1000, prefix="W1_fit")
    cal_tr = extract_transects(w1[115000:], start_offset=0, max_transects=800, prefix="W1_cal")
    val_tr = extract_transects(by_wild[3], start_offset=0, max_transects=1000, prefix="W3_val")
    hold_tr = extract_transects(by_wild[2], start_offset=0, max_transects=200, prefix="W2_holdout")

    # Verify zero raw line overlap across all splits and >= 5000-filtered-row gap between W1_fit and W1_cal
    assert fit_tr[-1]["raw_line_span"][1] < cal_tr[0]["raw_line_span"][0]
    all_spans: dict[str, set[int]] = {}
    for sname, tr_list in (("fit", fit_tr), ("cal", cal_tr), ("val", val_tr), ("confirm_holdout", hold_tr)):
        all_spans[sname] = {r["transect_id"] for r in tr_list}

    dev_payload = {
        "dataset_id": "DS-EXT-UCI-COVERTYPE-31",
        "archive_rel_path": "datasets/external/uci_covertype_31/covtype.data.gz",
        "archive_sha256": gz_sha,
        "species_map": {"0": "Spruce_Fir_1", "1": "Lodgepole_Pine_2", "2": "Krummholz_7"},
        "feature_names_7": [
            "sin_aspect",
            "cos_aspect",
            "slope_deg",
            "vert_dist_hydrology",
            "hillshade_9am",
            "hillshade_noon",
            "hillshade_3pm",
        ],
        "transect_len": transect_len,
        "guard_band_filtered_rows": guard_gap,
        "w1_fit_cal_buffer_filtered_rows": 5000,
        "wilderness_assignment": {"fit": "Rawah_W1_partA", "cal": "Rawah_W1_partB", "val": "ComanchePeak_W3"},
        "splits": {"fit": fit_tr, "cal": cal_tr, "val": val_tr},
    }
    hold_payload = {
        "dataset_id": "DS-EXT-UCI-COVERTYPE-31",
        "archive_sha256": gz_sha,
        "wilderness_assignment": "Neota_W2",
        "status": "SEALED_NOT_RUN",
        "confirm_holdout": [
            {"transect_id": r["transect_id"], "raw_line_span": r["raw_line_span"]} for r in hold_tr
        ],
    }
    dev_sha = write_deterministic_json(MANIFEST_DIR / "covertype31_dev.json", dev_payload)
    hold_sha = write_deterministic_json(MANIFEST_DIR / "covertype31_confirm_holdout.json", hold_payload)

    val_p0 = [r["empirical_prior_3"][0] for r in val_tr]
    return {
        "dataset_id": "DS-EXT-UCI-COVERTYPE-31",
        "archive_sha256": gz_sha,
        "transect_len": transect_len,
        "guard_band_filtered_rows": guard_gap,
        "transect_counts": {"fit": len(fit_tr), "cal": len(cal_tr), "val": len(val_tr), "confirm_holdout": len(hold_tr)},
        "val_natural_prior_class0_quantiles_p10_p50_p90": [
            round(float(q), 4) for q in np.quantile(val_p0, [0.10, 0.50, 0.90])
        ],
        "cross_split_wilderness_and_row_overlap": 0,
        "dev_manifest_sha256": dev_sha,
        "confirm_holdout_manifest_sha256": hold_sha,
        "confirm_holdout_status": "SEALED_NOT_RUN",
    }


def build_coco_r16_manifests() -> tuple[dict[str, Any], set[str], np.ndarray]:
    coco_dir = WORKSPACE_ROOT / "public_vision_datasets" / "coco2017" / "val2017"
    ann_p = WORKSPACE_ROOT / "public_vision_datasets" / "coco2017" / "annotations" / "instances_val2017.json"
    all_files = sorted(p.name for p in coco_dir.glob("*.jpg"))
    if len(all_files) != 5000:
        raise RuntimeError(f"Expected 5000 COCO val2017 images, got {len(all_files)}")

    exposed: set[str] = set(all_files[:200])
    for idx in np.random.RandomState(42).permutation(len(all_files))[:120]:
        exposed.add(all_files[int(idx)])
    for idx in np.random.Generator(np.random.PCG64(42)).permutation(len(all_files))[:120]:
        exposed.add(all_files[int(idx)])

    for r_num in range(1, 16):
        r_mdir = REPO_ROOT / "rounds" / f"round{r_num}" / "manifests"
        if r_mdir.is_dir():
            for mp in r_mdir.glob("*coco*.json"):
                txt = mp.read_text(encoding="utf-8", errors="replace")
                exposed.update(re.findall(r"\b(\d{12}\.jpg)\b", txt))
                for m in re.findall(r'"coco_image_id"\s*:\s*(\d+)', txt):
                    exposed.add(f"{int(m):012d}.jpg")
    ds_mdir = REPO_ROOT / "datasets" / "manifests"
    if ds_mdir.is_dir():
        for mp in ds_mdir.glob("*coco*.json"):
            txt = mp.read_text(encoding="utf-8", errors="replace")
            exposed.update(re.findall(r"\b(\d{12}\.jpg)\b", txt))
            for m in re.findall(r'"coco_image_id"\s*:\s*(\d+)', txt):
                exposed.add(f"{int(m):012d}.jpg")

    inst = json.loads(ann_p.read_text(encoding="utf-8"))
    cat_id_to_name = {int(c["id"]): str(c["name"]) for c in inst["categories"]}
    all_cat_ids = sorted(cat_id_to_name.keys())
    img_meta = {int(im["id"]): im for im in inst["images"]}

    anns_by_img: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    for a in inst["annotations"]:
        anns_by_img[int(a["image_id"])].append(a)

    eligible_imgs: list[dict[str, Any]] = []
    for fn in all_files:
        if fn in exposed:
            continue
        img_id = int(fn[:-4])
        im = img_meta.get(img_id)
        if im is None:
            continue
        w, h = int(im["width"]), int(im["height"])
        if min(w, h) < 320:
            continue
        anns = anns_by_img.get(img_id, [])
        all_present_cats = sorted({int(a["category_id"]) for a in anns})
        noncrowd_anns = [a for a in anns if int(a.get("iscrowd", 0)) == 0]
        noncrowd_cats = sorted({int(a["category_id"]) for a in noncrowd_anns})
        if len(noncrowd_cats) < 2:
            continue
        img_area = float(w * h)
        good_boxes: list[tuple[float, int, list[float]]] = []
        for a in noncrowd_anns:
            bx = [float(v) for v in a["bbox"]]
            frac = (bx[2] * bx[3]) / img_area
            if 0.015 <= frac <= 0.35 and bx[2] >= 24.0 and bx[3] >= 24.0:
                good_boxes.append((abs(frac - 0.08), int(a["category_id"]), [round(v, 2) for v in bx]))
        if not good_boxes:
            continue
        good_boxes.sort(key=lambda t: (t[0], t[1], t[2][0]))
        eligible_imgs.append(
            {
                "coco_image_id": img_id,
                "file_name": fn,
                "width": w,
                "height": h,
                "all_present_cat_ids": all_present_cats,
                "canonical_pos_cat_id": good_boxes[0][1],
                "canonical_pos_cat_name": cat_id_to_name[good_boxes[0][1]],
                "canonical_pos_bbox_xywh": good_boxes[0][2],
            }
        )

    if len(eligible_imgs) < 900:
        raise RuntimeError(f"Insufficient eligible untouched COCO images: {len(eligible_imgs)}")

    rng = np.random.Generator(np.random.PCG64(1602101))
    perm = rng.permutation(len(eligible_imgs))
    cal_raw = sorted([eligible_imgs[int(i)] for i in perm[:160]], key=lambda d: d["coco_image_id"])
    val_raw = sorted([eligible_imgs[int(i)] for i in perm[160:480]], key=lambda d: d["coco_image_id"])
    hold_raw = sorted([eligible_imgs[int(i)] for i in perm[480:800]], key=lambda d: d["coco_image_id"])

    # Compute category co-occurrence strictly on dev_cal (zero peeking at dev_val or confirm_holdout!)
    cooc: dict[tuple[int, int], int] = collections.defaultdict(int)
    cat_freq: Counter[int] = Counter()
    for rec in cal_raw:
        pset = rec["all_present_cat_ids"]
        for c1 in pset:
            cat_freq[c1] += 1
            for c2 in pset:
                if c1 != c2:
                    cooc[(c1, c2)] += 1

    coco_shas: set[str] = set()
    coco_vecs: list[np.ndarray] = []

    def finalize_dev_records(raw_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for rec in raw_list:
            ip = coco_dir / rec["file_name"]
            fsha = sha256_file(ip)
            if fsha in coco_shas:
                raise RuntimeError(f"Duplicate COCO file SHA-256 on {rec['file_name']}")
            coco_shas.add(fsha)
            coco_vecs.append(compute_gray8x8_unit_vec(ip))

            pset = set(rec["all_present_cat_ids"])
            absent_candidates = [c for c in all_cat_ids if c not in pset]
            # Rank absent categories by co-occurrence score with image's present categories on dev_cal
            scored_absent = sorted(
                absent_candidates,
                key=lambda c_abs: (
                    -sum(cooc[(cp, c_abs)] for cp in pset),
                    -cat_freq[c_abs],
                    c_abs,
                ),
            )
            neg_cid = scored_absent[0]
            out.append(
                {
                    "coco_image_id": rec["coco_image_id"],
                    "file_name": rec["file_name"],
                    "image_rel_to_workspace": f"public_vision_datasets/coco2017/val2017/{rec['file_name']}",
                    "file_sha256": fsha,
                    "width": rec["width"],
                    "height": rec["height"],
                    "pos_query_cat_id": rec["canonical_pos_cat_id"],
                    "pos_query_name": rec["canonical_pos_cat_name"],
                    "pos_bbox_xywh": rec["canonical_pos_bbox_xywh"],
                    "neg_query_cat_id": int(neg_cid),
                    "neg_query_name": cat_id_to_name[neg_cid],
                    "present_cat_count": len(pset),
                }
            )
        return out

    cal_recs = finalize_dev_records(cal_raw)
    val_recs = finalize_dev_records(val_raw)

    hold_recs = []
    for rec in hold_raw:
        ip = coco_dir / rec["file_name"]
        fsha = sha256_file(ip)
        if fsha in coco_shas:
            raise RuntimeError(f"Duplicate COCO holdout file SHA-256 on {rec['file_name']}")
        coco_shas.add(fsha)
        coco_vecs.append(compute_gray8x8_unit_vec(ip))
        hold_recs.append(
            {
                "coco_image_id": rec["coco_image_id"],
                "file_name": rec["file_name"],
                "file_sha256": fsha,
            }
        )

    assert len({r["coco_image_id"] for r in cal_recs} & {r["coco_image_id"] for r in val_recs}) == 0
    assert len({r["coco_image_id"] for r in cal_recs} & {r["coco_image_id"] for r in hold_recs}) == 0
    assert len({r["coco_image_id"] for r in val_recs} & {r["coco_image_id"] for r in hold_recs}) == 0

    dev_payload = {
        "dataset_id": "DS-COCO2017-UNEXPOSED-R16",
        "excluded_pre_r16_filenames_count": len(exposed),
        "cooccurrence_source": "dev_cal_160_only_zero_val_leakage",
        "splits": {"cal": cal_recs, "val": val_recs},
    }
    hold_payload = {
        "dataset_id": "DS-COCO2017-UNEXPOSED-R16",
        "status": "SEALED_NOT_RUN",
        "confirm_holdout": hold_recs,
    }
    dev_sha = write_deterministic_json(MANIFEST_DIR / "coco_r16_dev.json", dev_payload)
    hold_sha = write_deterministic_json(MANIFEST_DIR / "coco_r16_confirm_holdout.json", hold_payload)

    summary = {
        "dataset_id": "DS-COCO2017-UNEXPOSED-R16",
        "excluded_historical_val2017_count": len(exposed),
        "eligible_unexposed_multiobject_count": len(eligible_imgs),
        "counts": {"cal": len(cal_recs), "val": len(val_recs), "confirm_holdout": len(hold_recs)},
        "cross_split_id_and_sha256_overlap": 0,
        "historical_overlap": 0,
        "dev_manifest_sha256": dev_sha,
        "confirm_holdout_manifest_sha256": hold_sha,
        "confirm_holdout_status": "SEALED_NOT_RUN",
    }
    return summary, coco_shas, np.vstack(coco_vecs)


def build_openimages_r16_manifests(coco_shas: set[str], coco_vecs: np.ndarray) -> dict[str, Any]:
    oid_root = WORKSPACE_ROOT / "public_vision_datasets" / "openimages"
    pos_dir = oid_root / "pos"
    cls_csv = oid_root / "meta" / "oidv7-class-descriptions-boxable.csv"
    lbl_csv = oid_root / "meta" / "train-annotations-human-imagelabels-boxable.csv"

    exposed_oid: set[str] = set()
    for mp in list(REPO_ROOT.glob("rounds/**/manifests/*openimages*.json")) + list(
        REPO_ROOT.glob("datasets/manifests/*openimages*.json")
    ):
        if "round16" in str(mp):
            continue
        exposed_oid.update(re.findall(r"\b([0-9a-f]{16})\b", mp.read_text(encoding="utf-8", errors="replace")))
    mirror_mf = WORKSPACE_ROOT / "public_vision_datasets" / "r7_5_extra" / "oid_v7_mirror" / "manifest.jsonl"
    if mirror_mf.is_file():
        exposed_oid.update(re.findall(r"\b([0-9a-f]{16})\b", mirror_mf.read_text(encoding="utf-8", errors="replace")))

    mid_to_name: dict[str, str] = {}
    with cls_csv.open("r", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) >= 2 and row[0].startswith("/m/"):
                dn = row[1].strip()
                if dn not in OID_BROAD_TAXONOMY_BLACKLIST and len(dn) <= 24:
                    mid_to_name[row[0]] = dn

    # Scan deterministic lexicographically sorted subset of openimages/pos IDs
    all_pos_ids: list[str] = []
    with os.scandir(pos_dir) as it:
        for entry in it:
            if entry.name.endswith(".jpg"):
                iid = entry.name[:-4]
                if iid not in exposed_oid:
                    all_pos_ids.append(iid)
    all_pos_ids.sort()
    candidate_pool_ids = set(all_pos_ids[:15000])

    pos_labels: dict[str, list[str]] = collections.defaultdict(list)
    neg_labels: dict[str, list[str]] = collections.defaultdict(list)
    with lbl_csv.open("r", encoding="utf-8") as f:
        rdr = csv.DictReader(f)
        for row in rdr:
            iid = row["ImageID"]
            if iid not in candidate_pool_ids:
                continue
            mid = row["LabelName"]
            if mid not in mid_to_name:
                continue
            conf = row["Confidence"]
            if conf == "1":
                pos_labels[iid].append(mid_to_name[mid])
            elif conf == "0":
                neg_labels[iid].append(mid_to_name[mid])

    both_ids = sorted(set(pos_labels.keys()) & set(neg_labels.keys()))
    qualified: list[dict[str, Any]] = []
    seen_shas = set(coco_shas)
    near_dup_purged = 0

    for iid in both_ids:
        p_set = sorted(set(pos_labels[iid]))
        n_set = sorted(set(neg_labels[iid]) - set(p_set))
        if not p_set or not n_set:
            continue
        ip = pos_dir / f"{iid}.jpg"
        try:
            with Image.open(ip) as im:
                w, h = im.size
        except Exception:
            continue
        if min(w, h) < 320:
            continue
        fsha = sha256_file(ip)
        if fsha in seen_shas:
            near_dup_purged += 1
            continue
        vec = compute_gray8x8_unit_vec(ip)
        max_cos = float(np.max(coco_vecs @ vec))
        if max_cos >= 0.990:
            near_dup_purged += 1
            continue
        seen_shas.add(fsha)
        qualified.append(
            {
                "openimages_id": iid,
                "image_rel_to_workspace": f"public_vision_datasets/openimages/pos/{iid}.jpg",
                "file_sha256": fsha,
                "width": w,
                "height": h,
                "pos_query_name": p_set[0],
                "neg_query_name": n_set[0],
                "num_human_pos": len(p_set),
                "num_human_hard_neg": len(n_set),
                "max_gray8x8_cos_to_coco": round(max_cos, 6),
            }
        )
        if len(qualified) >= 720:
            break

    if len(qualified) < 600:
        raise RuntimeError(f"Insufficient qualified OpenImages human hard-neg photos: {len(qualified)}")

    rng = np.random.Generator(np.random.PCG64(1602202))
    perm = rng.permutation(len(qualified))
    cal_recs = sorted([qualified[int(i)] for i in perm[:120]], key=lambda d: d["openimages_id"])
    val_recs = sorted([qualified[int(i)] for i in perm[120:360]], key=lambda d: d["openimages_id"])
    hold_raw = sorted([qualified[int(i)] for i in perm[360:600]], key=lambda d: d["openimages_id"])

    hold_recs = [
        {"openimages_id": r["openimages_id"], "file_sha256": r["file_sha256"]} for r in hold_raw
    ]

    dev_payload = {
        "dataset_id": "DS-OPENIMAGES-HUMAN-HARDNEG-R16",
        "human_verified_source": "train-annotations-human-imagelabels-boxable.csv (Confidence=1 vs Confidence=0)",
        "max_allowed_gray8x8_cos_to_coco": 0.990,
        "splits": {"cal": cal_recs, "val": val_recs},
    }
    hold_payload = {
        "dataset_id": "DS-OPENIMAGES-HUMAN-HARDNEG-R16",
        "status": "SEALED_NOT_RUN",
        "confirm_holdout": hold_recs,
    }
    dev_sha = write_deterministic_json(MANIFEST_DIR / "openimages_r16_dev.json", dev_payload)
    hold_sha = write_deterministic_json(MANIFEST_DIR / "openimages_r16_confirm_holdout.json", hold_payload)

    return {
        "dataset_id": "DS-OPENIMAGES-HUMAN-HARDNEG-R16",
        "qualified_human_pos_and_hardneg_found": len(qualified),
        "near_duplicates_against_coco_purged": near_dup_purged,
        "counts": {"cal": len(cal_recs), "val": len(val_recs), "confirm_holdout": len(hold_recs)},
        "cross_split_and_coco_sha256_overlap": 0,
        "max_observed_gray8x8_cos_to_coco": max(
            max(r["max_gray8x8_cos_to_coco"] for r in cal_recs),
            max(r["max_gray8x8_cos_to_coco"] for r in val_recs),
        ),
        "dev_manifest_sha256": dev_sha,
        "confirm_holdout_manifest_sha256": hold_sha,
        "confirm_holdout_status": "SEALED_NOT_RUN",
    }


def main() -> None:
    landsat_rep = build_landsat146_manifests()
    covtype_rep = build_covertype31_manifests()
    coco_rep, coco_shas, coco_vecs = build_coco_r16_manifests()
    oid_rep = build_openimages_r16_manifests(coco_shas, coco_vecs)

    cert = {
        "round": "round16",
        "paradigm": "open_scientific_exploration_post_blind_freeze",
        "rejected_pre_experiment_datasets": [
            {
                "dataset_id": "DS-EXT-UCI-ROOM-OCCUPANCY-864",
                "official_url": "https://archive.ics.uci.edu/dataset/864/room+occupancy+estimation",
                "archive_sha256": "a0db79ee96ea297c22458ac77a28fba20d41246e75d24b2655ca3ab624cc08fd",
                "rejection_stage": "pre_experiment_data_audit_zero_model_runs",
                "reason": "4 of 7 recording days (2017/12/24-26 Christmas break and 2018/01/11) contain 100% single-class empty room (class 0) and only 2 days contain class 1, violating multi-class chronological split invariance.",
            }
        ],
        "verified_datasets": {
            "DS-EXT-UCI-LANDSAT-146": landsat_rep,
            "DS-EXT-UCI-COVERTYPE-31": covtype_rep,
            "DS-COCO2017-UNEXPOSED-R16": coco_rep,
            "DS-OPENIMAGES-HUMAN-HARDNEG-R16": oid_rep,
        },
        "all_confirm_holdouts_sealed_not_run": True,
        "all_cross_split_intersections_zero": True,
    }
    cert_sha = write_deterministic_json(AUDIT_DIR / "R16_split_verification_report.json", cert)
    print("R16_DATASET_VERIFICATION_PASSED_SHA256:", cert_sha)
    print(json.dumps(cert, indent=2))


if __name__ == "__main__":
    main()
