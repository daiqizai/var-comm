#!/usr/bin/env python3
r"""Stage `DS-057` (`SVHN` official `full_numbers/extra` full house-number plates) for `R020-EXP2`.

Enforces four-layer provenance & anti-leakage hygiene before splitting:
  1. Full original photograph (`plate_id = extra_num`) is the sole independent grouping unit;
     all digits on a plate stay together in one split (`0` cross-split plate sharing).
  2. Strict horizontal multi-digit quality filter (`L in {2, 3, 4, 5}`, all bboxes wholly inside
     original photograph with `w >= 5 px, h >= 16 px`, strictly increasing horizontal centers
     `cx_0 < cx_1 < ... < cx_{L-1}`, and pairwise bbox IoU `<= 0.25`).
  3. Three-level deduplication, sequential Street-View quarantine & historical derivative exclusion:
     - Moated `16`-ID Street View capture blocks (`capture_block = plate_id // 16`, keeping ONLY
       interior IDs `3 <= (plate_id % 16) <= 12` and at most `1` sharpest plate per capture block,
       guaranteeing `|plate_id_a - plate_id_b| >= 7` between EVERY pair of selected plates!);
     - Exact raw plate PNG `SHA-256` deduplication + zero `32x32` RGB crop `SHA-256` collision
       against historical `R001` (`dev_only/exp1_train_and_dev_manifest.json`) and `R004`
       (`dev_only/exp1_visual_dev_manifest.json`) without touching any retired `.mat` or `holdout_locked` split;
     - Global transitive Union-Find declustering across same-transcription perceptual near-duplicates
       (`same label_tuple` AND 64-bit full-plate dHash Hamming distance `<= 10`) AND any shared
       `32x32` crop `SHA-256`, keeping strictly `1` canonical plate per transitive cluster!
  4. Stratified deterministic split of `5,000` independent full plates by length `L`:
     - `dev_train`: `2,400` plates
     - `dev_cal`: `600` plates
     - `dev_eval`: `1,000` plates
     - `holdout_locked`: `1,000` plates (immediately `chmod 0400` sealed!)

Also precomputes three-tier neighborhood mask-leakage audit views (`LeakProbe-1` tight-bbox masked
window + `bbox_aspect_wh` vs `LeakProbe-2` constant-square dilated-masked window) on every slot.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import stat
import sys
from typing import Dict, List, Set, Tuple

sys.dont_write_bytecode = True
import numpy as np
from PIL import Image
import pyarrow.parquet as pq

ROUND_DIR = Path(__file__).resolve().parents[1]
WORKTREE = ROUND_DIR.parent.parent
LOCAL_DIR = WORKTREE.parent / ".autonomous_semcom_labnew_local"
RAW_PARQUET = LOCAL_DIR / "datasets" / "ds057_svhn_fullplate_extra" / "raw" / "0.parquet"
STAGED_DIR = LOCAL_DIR / "datasets" / "ds057_svhn_fullplate_extra" / "staged"

EXPECTED_PARQUET_SHA256 = "e53da719a7af57acf405c3df6ab3daa1bcded3a39ba7adf7c14e9c935ecc06f2"
SPLIT_SIZES = {
    "dev_train": 2400,
    "dev_cal": 600,
    "dev_eval": 1000,
    "holdout_locked": 1000,
}
TOTAL_PLATES = sum(SPLIT_SIZES.values())  # 5000
STAGE_SEED = 2026122920
CAPTURE_BLOCK_SPAN = 16
CAPTURE_MOAT_LO = 3
CAPTURE_MOAT_HI = 12  # guarantees >= 7 ID gap across adjacent blocks!


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_dhash64(im: Image.Image) -> int:
    gray = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    diff = (gray[:, 1:] > gray[:, :-1]).ravel()
    val = 0
    for idx, bit in enumerate(diff):
        if bit:
            val |= (1 << idx)
    return int(val)


def popcount64(x: int) -> int:
    return int(x).bit_count()


def bbox_iou(a: List[int], b: List[int]) -> float:
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ax1, ay1 = ax0 + aw, ay0 + ah
    bx1, by1 = bx0 + bw, by0 + bh
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    inter = float(iw * ih)
    if inter <= 0.0:
        return 0.0
    union = float(aw * ah + bw * bh) - inter
    return inter / max(union, 1.0)


def load_historical_dev_crop_hashes() -> Set[str]:
    """Load all published/dev_only SVHN crop SHA-256 strings without touching any holdout_locked or .mat file."""
    seen: Set[str] = set()
    r001_manifest = LOCAL_DIR / "splits" / "R001" / "dev_only" / "exp1_train_and_dev_manifest.json"
    if r001_manifest.exists():
        obj = json.loads(r001_manifest.read_text(encoding="utf-8"))
        for v in obj.values():
            if isinstance(v, list):
                for r in v:
                    if isinstance(r, dict) and "rgb_sha256" in r:
                        seen.add(str(r["rgb_sha256"]))
    r004_manifest = LOCAL_DIR / "splits" / "R004" / "dev_only" / "exp1_visual_dev_manifest.json"
    if r004_manifest.exists():
        obj = json.loads(r004_manifest.read_text(encoding="utf-8"))

        def _walk(node: object) -> None:
            if isinstance(node, dict):
                if "rgb_sha256" in node:
                    seen.add(str(node["rgb_sha256"]))
                for sub in node.values():
                    _walk(sub)
            elif isinstance(node, list):
                for sub in node:
                    _walk(sub)

        _walk(obj)
    return seen


def crop_svhn_format2(im: Image.Image, bbox: List[int], scale: float = 1.15, min_ar: float = 0.88) -> np.ndarray:
    W, H = im.size
    x, y, w, h = [float(v) for v in bbox]
    cx, cy = x + 0.5 * w, y + 0.5 * h
    nh = scale * h
    nw = max(scale * w, min_ar * nh)
    x0 = max(0, int(round(cx - 0.5 * nw)))
    y0 = max(0, int(round(cy - 0.5 * nh)))
    x1 = min(W, int(round(cx + 0.5 * nw)))
    y1 = min(H, int(round(cy + 0.5 * nh)))
    crop = im.crop((x0, y0, max(x0 + 1, x1), max(y0 + 1, y1))).resize((32, 32), Image.Resampling.BICUBIC)
    return np.asarray(crop, dtype=np.uint8)


def extract_masked_neighborhood(
    plate_arr: np.ndarray,
    bbox: List[int],
    mean_plate_h: float,
    dilated_square: bool,
) -> np.ndarray:
    H, W, _ = plate_arr.shape
    x, y, w, h = [int(v) for v in bbox]
    cx, cy = x + 0.5 * w, y + 0.5 * h
    if not dilated_square:
        mx0, my0 = max(0, x), max(0, y)
        mx1, my1 = min(W, x + w), min(H, y + h)
    else:
        side = max(1.35 * max(float(w), float(h)), 1.15 * float(mean_plate_h))
        mx0 = max(0, int(round(cx - 0.5 * side)))
        my0 = max(0, int(round(cy - 0.5 * side)))
        mx1 = min(W, int(round(cx + 0.5 * side)))
        my1 = min(H, int(round(cy + 0.5 * side)))

    rx0, ry0 = max(0, mx0 - 3), max(0, my0 - 3)
    rx1, ry1 = min(W, mx1 + 3), min(H, my1 + 3)
    ring_mask = np.ones((ry1 - ry0, rx1 - rx0), dtype=bool)
    ring_mask[(my0 - ry0):(my1 - ry0), (mx0 - rx0):(mx1 - rx0)] = False
    ring_pixels = plate_arr[ry0:ry1, rx0:rx1][ring_mask]
    if len(ring_pixels) > 0:
        fill_rgb = np.round(ring_pixels.mean(axis=0)).astype(np.uint8)
    else:
        fill_rgb = np.array([128, 128, 128], dtype=np.uint8)

    work = plate_arr.copy()
    work[my0:my1, mx0:mx1] = fill_rgb

    win_side = max(int(round(2.6 * max(float(h), mean_plate_h))), 16)
    wx0 = int(round(cx - 0.5 * win_side))
    wy0 = int(round(cy - 0.5 * win_side))
    wx1 = wx0 + win_side
    wy1 = wy0 + win_side

    canvas = np.broadcast_to(fill_rgb, (win_side, win_side, 3)).copy()
    sx0, sy0 = max(0, wx0), max(0, wy0)
    sx1, sy1 = min(W, wx1), min(H, wy1)
    if sx1 > sx0 and sy1 > sy0:
        canvas[(sy0 - wy0):(sy1 - wy0), (sx0 - wx0):(sx1 - wx0)] = work[sy0:sy1, sx0:sx1]

    out_im = Image.fromarray(canvas).resize((32, 32), Image.Resampling.BILINEAR)
    return np.asarray(out_im, dtype=np.uint8)


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def main() -> None:
    if not RAW_PARQUET.exists():
        raise FileNotFoundError(f"Missing DS-057 raw parquet: {RAW_PARQUET}")
    actual_sha = sha256_file(RAW_PARQUET)
    assert actual_sha == EXPECTED_PARQUET_SHA256, f"Parquet SHA mismatch: {actual_sha}"

    hist_dev_hashes = load_historical_dev_crop_hashes()
    print(f"[DS-057] Verified raw parquet SHA-256 ({actual_sha[:16]}...), loaded {len(hist_dev_hashes)} historical dev crop hashes.")

    pf = pq.ParquetFile(RAW_PARQUET)
    total_parquet_rows = pf.metadata.num_rows

    # Scan ALL 50,589 parquet rows, keeping only moated interior IDs (3 <= pid % 16 <= 12)
    # and selecting at most 1 highest-resolution valid plate per 16-ID Street View capture block!
    best_by_block: Dict[int, Dict[str, object]] = {}
    seen_png_sha: Set[str] = set()
    rejected_counts = {
        "moat_boundary_quarantined": 0,
        "length_outside_2_to_5": 0,
        "dup_png_sha256": 0,
        "invalid_or_small_bbox": 0,
        "unsorted_or_overlapping_horizontal": 0,
        "historical_crop_sha_collision": 0,
        "intra_block_secondary_frame": 0,
    }

    scanned_rows = 0
    for batch in pf.iter_batches(batch_size=2048):
        d = batch.to_pydict()
        for img_rec, dig_rec in zip(d["image"], d["digits"]):
            scanned_rows += 1
            path_str = str(img_rec.get("path", f"{scanned_rows}.png"))
            stem = path_str.split("/")[-1].split(".")[0]
            plate_id = int(stem) if stem.isdigit() else (1_000_000 + scanned_rows)

            mod = plate_id % CAPTURE_BLOCK_SPAN
            if not (CAPTURE_MOAT_LO <= mod <= CAPTURE_MOAT_HI):
                rejected_counts["moat_boundary_quarantined"] += 1
                continue

            bboxes = dig_rec["bbox"]
            raw_labels = dig_rec["label"]
            L = len(raw_labels)
            if not (2 <= L <= 5) or len(bboxes) != L:
                rejected_counts["length_outside_2_to_5"] += 1
                continue

            # Fast pre-check on bbox dimensions & horizontal order BEFORE decoding PNG!
            if any(b[0] < 0 or b[1] < 0 or b[2] < 5 or b[3] < 16 for b in bboxes):
                rejected_counts["invalid_or_small_bbox"] += 1
                continue
            cxs = [b[0] + 0.5 * b[2] for b in bboxes]
            cys = [b[1] + 0.5 * b[3] for b in bboxes]
            mean_h = float(np.mean([b[3] for b in bboxes]))
            if any(cxs[k] + 1.5 >= cxs[k + 1] for k in range(L - 1)) or (max(cys) - min(cys)) > 0.75 * mean_h:
                rejected_counts["unsorted_or_overlapping_horizontal"] += 1
                continue
            has_high_iou = False
            for i in range(L):
                for j in range(i + 1, L):
                    if bbox_iou(bboxes[i], bboxes[j]) > 0.25:
                        has_high_iou = True
                        break
            if has_high_iou:
                rejected_counts["unsorted_or_overlapping_horizontal"] += 1
                continue

            block_id = plate_id // CAPTURE_BLOCK_SPAN
            if block_id in best_by_block:
                prev = best_by_block[block_id]
                if (mean_h, -plate_id) <= (float(prev["mean_h"]), -int(prev["plate_id"])):
                    rejected_counts["intra_block_secondary_frame"] += 1
                    continue

            png_bytes: bytes = img_rec["bytes"]
            png_sha = sha256_bytes(png_bytes)
            if png_sha in seen_png_sha:
                rejected_counts["dup_png_sha256"] += 1
                continue

            im = Image.open(io.BytesIO(png_bytes)).convert("RGB")
            W, H = im.size
            if any((b[0] + b[2]) > W or (b[1] + b[3]) > H for b in bboxes):
                rejected_counts["invalid_or_small_bbox"] += 1
                continue

            labels = tuple(int(v) % 10 for v in raw_labels)
            std_crops = [crop_svhn_format2(im, b, scale=1.15, min_ar=0.88) for b in bboxes]
            crop_shas = [sha256_bytes(c.tobytes()) for c in std_crops]
            if any(cs in hist_dev_hashes for cs in crop_shas):
                rejected_counts["historical_crop_sha_collision"] += 1
                continue

            seen_png_sha.add(png_sha)
            if block_id in best_by_block:
                rejected_counts["intra_block_secondary_frame"] += 1
            best_by_block[block_id] = {
                "block_id": block_id,
                "plate_id": plate_id,
                "png_sha256": png_sha,
                "dhash64": compute_dhash64(im),
                "L": L,
                "labels": labels,
                "bboxes": [[int(v) for v in b] for b in bboxes],
                "mean_h": mean_h,
                "png_bytes": png_bytes,
                "std_crops": std_crops,
                "crop_shas": crop_shas,
            }

    candidates = [best_by_block[b_id] for b_id in sorted(best_by_block)]
    print(f"[DS-057] Scanned all {scanned_rows}/{total_parquet_rows} rows -> {len(candidates)} moated capture-block representatives.")
    assert len(candidates) >= TOTAL_PLATES + 500, f"Too few moated block candidates: {len(candidates)}"

    # Global transitive Union-Find merging same-transcription perceptual near-duplicates (dHash <= 10)
    # and any shared crop_sha256!
    n_cand = len(candidates)
    uf = UnionFind(n_cand)
    by_label: Dict[Tuple[int, ...], List[int]] = {}
    by_crop_sha: Dict[str, int] = {}
    percept_merges = 0
    crop_sha_merges = 0

    for i, rec in enumerate(candidates):
        lt = rec["labels"]  # type: ignore[assignment]
        dh_i = int(rec["dhash64"])
        for prev_i in by_label.get(lt, []):
            if popcount64(dh_i ^ int(candidates[prev_i]["dhash64"])) <= 10:
                uf.union(i, prev_i)
                percept_merges += 1
        by_label.setdefault(lt, []).append(i)
        for cs in rec["crop_shas"]:  # type: ignore[attr-defined]
            if cs in by_crop_sha:
                uf.union(i, by_crop_sha[cs])
                crop_sha_merges += 1
            else:
                by_crop_sha[cs] = i

    clusters: Dict[int, List[int]] = {}
    for i in range(n_cand):
        clusters.setdefault(uf.find(i), []).append(i)
    canonical_plates: List[Dict[str, object]] = []
    for root, members in sorted(clusters.items()):
        best_idx = max(members, key=lambda idx: (float(candidates[idx]["mean_h"]), -int(candidates[idx]["plate_id"])))
        canonical_plates.append(candidates[best_idx])

    print(
        f"[DS-057] Global perceptual/crop declustering: {n_cand} moated blocks -> {len(canonical_plates)} independent clusters "
        f"(same_label_dhash_merges={percept_merges}, crop_sha_merges={crop_sha_merges})."
    )
    assert len(canonical_plates) >= TOTAL_PLATES + 200, f"Insufficient declustered plates: {len(canonical_plates)}"

    # Deterministically draw 5,000 plates stratified proportionally across lengths L in {2, 3, 4, 5},
    # and partition into dev_train (2,400), dev_cal (600), dev_eval (1,000), holdout_locked (1,000).
    rng = np.random.default_rng(STAGE_SEED)
    by_len: Dict[int, List[Dict[str, object]]] = {2: [], 3: [], 4: [], 5: []}
    for rec in canonical_plates:
        by_len[int(rec["L"])].append(rec)
    for L_key in sorted(by_len):
        order = rng.permutation(len(by_len[L_key]))
        by_len[L_key] = [by_len[L_key][k] for k in order]

    avail_total = sum(len(v) for v in by_len.values())
    raw_quotas = {L_key: (TOTAL_PLATES * len(by_len[L_key])) / float(avail_total) for L_key in (2, 3, 4, 5)}
    int_quotas = {L_key: min(len(by_len[L_key]), int(np.floor(raw_quotas[L_key]))) for L_key in (2, 3, 4, 5)}
    rem = TOTAL_PLATES - sum(int_quotas.values())
    for L_key in sorted((2, 3, 4, 5), key=lambda k: -(raw_quotas[k] - int_quotas[k])):
        if rem <= 0:
            break
        if int_quotas[L_key] < len(by_len[L_key]):
            int_quotas[L_key] += 1
            rem -= 1
    assert sum(int_quotas.values()) == TOTAL_PLATES

    split_records: Dict[str, List[Dict[str, object]]] = {k: [] for k in SPLIT_SIZES}
    split_names = ["dev_train", "dev_cal", "dev_eval", "holdout_locked"]
    fracs = [SPLIT_SIZES[k] / float(TOTAL_PLATES) for k in split_names]

    alloc = {L_key: {} for L_key in (2, 3, 4, 5)}
    for L_key in (2, 3, 4, 5):
        q = int_quotas[L_key]
        exact = [q * f for f in fracs]
        base = [int(np.floor(x)) for x in exact]
        r = q - sum(base)
        for idx in sorted(range(4), key=lambda s_i: -(exact[s_i] - base[s_i]))[:r]:
            base[idx] += 1
        for s_name, cnt in zip(split_names, base):
            alloc[L_key][s_name] = cnt

    while True:
        col_sums = {s: sum(alloc[L_key][s] for L_key in (2, 3, 4, 5)) for s in split_names}
        over = [s for s in split_names if col_sums[s] > SPLIT_SIZES[s]]
        under = [s for s in split_names if col_sums[s] < SPLIT_SIZES[s]]
        if not over and not under:
            break
        s_over, s_under = over[0], under[0]
        best_L = max((2, 3, 4, 5), key=lambda L_key: alloc[L_key][s_over])
        alloc[best_L][s_over] -= 1
        alloc[best_L][s_under] += 1

    for L_key in (2, 3, 4, 5):
        cursor = 0
        pool_L = by_len[L_key][:int_quotas[L_key]]
        for s_name in split_names:
            cnt = alloc[L_key][s_name]
            split_records[s_name].extend(pool_L[cursor : cursor + cnt])
            cursor += cnt

    for s_name in split_names:
        assert len(split_records[s_name]) == SPLIT_SIZES[s_name]
        split_records[s_name].sort(key=lambda r: int(r["plate_id"]))

    # Exhaustive cross-split zero-overlap forensic checks BEFORE writing .npz files!
    all_pid_sets: Dict[str, Set[int]] = {}
    all_block_sets: Dict[str, Set[int]] = {}
    all_png_sets: Dict[str, Set[str]] = {}
    all_crop_sets: Dict[str, Set[str]] = {}
    min_inter_split_pid_gap = 10**9
    cross_split_same_label_dhash_le10 = 0

    for s_name, recs in split_records.items():
        all_pid_sets[s_name] = {int(r["plate_id"]) for r in recs}
        all_block_sets[s_name] = {int(r["block_id"]) for r in recs}
        all_png_sets[s_name] = {str(r["png_sha256"]) for r in recs}
        cset: Set[str] = set()
        for r in recs:
            for cs in r["crop_shas"]:  # type: ignore[attr-defined]
                cset.add(str(cs))
        all_crop_sets[s_name] = cset
        assert len(all_pid_sets[s_name]) == len(recs)
        assert len(all_block_sets[s_name]) == len(recs)
        assert len(all_png_sets[s_name]) == len(recs)

    for i, sa in enumerate(split_names):
        for sb in split_names[i + 1 :]:
            assert len(all_pid_sets[sa] & all_pid_sets[sb]) == 0
            assert len(all_block_sets[sa] & all_block_sets[sb]) == 0
            assert len(all_png_sets[sa] & all_png_sets[sb]) == 0
            assert len(all_crop_sets[sa] & all_crop_sets[sb]) == 0
            for ra in split_records[sa]:
                pa = int(ra["plate_id"])
                la = ra["labels"]
                da = int(ra["dhash64"])
                for rb in split_records[sb]:
                    gap = abs(pa - int(rb["plate_id"]))
                    if gap < min_inter_split_pid_gap:
                        min_inter_split_pid_gap = gap
                    if la == rb["labels"] and popcount64(da ^ int(rb["dhash64"])) <= 10:
                        cross_split_same_label_dhash_le10 += 1

    assert min_inter_split_pid_gap >= 7, f"Expected sequential buffer >= 7, got {min_inter_split_pid_gap}"
    assert cross_split_same_label_dhash_le10 == 0, f"Found {cross_split_same_label_dhash_le10} near-dup cross-split pairs"

    # Build and save .npz archives (and immediately chmod 0400 holdout_locked.npz!)
    STAGED_DIR.mkdir(parents=True, exist_ok=True)
    holdout_path = STAGED_DIR / "holdout_locked.npz"
    if holdout_path.exists():
        os.chmod(holdout_path, stat.S_IRUSR | stat.S_IWUSR)

    split_summaries: Dict[str, Dict[str, object]] = {}
    for s_name in split_names:
        recs = split_records[s_name]
        M = len(recs)
        plate_ids = np.zeros(M, dtype=np.int64)
        plate_sha256 = np.empty(M, dtype="<U64")
        plate_dhash64 = np.zeros(M, dtype=np.uint64)
        plate_lens = np.zeros(M, dtype=np.int32)
        plate_slot_offsets = np.zeros(M + 1, dtype=np.int32)

        slot_plate_idx_l: List[int] = []
        slot_plate_id_l: List[int] = []
        slot_pos_l: List[int] = []
        slot_plate_len_l: List[int] = []
        slot_digit_l: List[int] = []
        slot_rgb_std_l: List[np.ndarray] = []
        slot_crop_sha_l: List[str] = []
        slot_aspect_wh_l: List[float] = []
        slot_leak1_l: List[np.ndarray] = []
        slot_leak2_l: List[np.ndarray] = []

        offset = 0
        len_hist = {2: 0, 3: 0, 4: 0, 5: 0}
        digit_hist = [0] * 10
        leading_digit_hist = [0] * 10

        for m_idx, r in enumerate(recs):
            pid = int(r["plate_id"])
            L = int(r["L"])
            bboxes = r["bboxes"]  # type: ignore[assignment]
            labels = r["labels"]  # type: ignore[assignment]
            mean_h = float(r["mean_h"])
            im = Image.open(io.BytesIO(r["png_bytes"])).convert("RGB")  # type: ignore[arg-type]
            plate_arr = np.asarray(im, dtype=np.uint8)

            plate_ids[m_idx] = pid
            plate_sha256[m_idx] = str(r["png_sha256"])
            plate_dhash64[m_idx] = np.uint64(int(r["dhash64"]))
            plate_lens[m_idx] = L
            plate_slot_offsets[m_idx] = offset
            len_hist[L] += 1
            leading_digit_hist[int(labels[0])] += 1

            for pos in range(L):
                b = bboxes[pos]
                dig = int(labels[pos])
                digit_hist[dig] += 1
                slot_plate_idx_l.append(m_idx)
                slot_plate_id_l.append(pid)
                slot_pos_l.append(pos)
                slot_plate_len_l.append(L)
                slot_digit_l.append(dig)
                slot_rgb_std_l.append(r["std_crops"][pos])  # type: ignore[index]
                slot_crop_sha_l.append(str(r["crop_shas"][pos]))  # type: ignore[index]
                slot_aspect_wh_l.append(float(b[2]) / float(b[3]))
                slot_leak1_l.append(extract_masked_neighborhood(plate_arr, b, mean_h, dilated_square=False))
                slot_leak2_l.append(extract_masked_neighborhood(plate_arr, b, mean_h, dilated_square=True))
                offset += 1
        plate_slot_offsets[M] = offset

        out_npz = STAGED_DIR / f"{s_name}.npz"
        np.savez_compressed(
            out_npz,
            plate_ids=plate_ids,
            plate_sha256=plate_sha256,
            plate_dhash64=plate_dhash64,
            plate_lens=plate_lens,
            plate_slot_offsets=plate_slot_offsets,
            slot_plate_idx=np.asarray(slot_plate_idx_l, dtype=np.int32),
            slot_plate_id=np.asarray(slot_plate_id_l, dtype=np.int64),
            slot_pos=np.asarray(slot_pos_l, dtype=np.int32),
            slot_plate_len=np.asarray(slot_plate_len_l, dtype=np.int32),
            slot_digit=np.asarray(slot_digit_l, dtype=np.int64),
            slot_rgb_std=np.stack(slot_rgb_std_l, axis=0),
            slot_crop_sha256=np.asarray(slot_crop_sha_l, dtype="<U64"),
            slot_bbox_aspect_wh=np.asarray(slot_aspect_wh_l, dtype=np.float32),
            slot_leak1_tight_rgb=np.stack(slot_leak1_l, axis=0),
            slot_leak2_dilated_sq_rgb=np.stack(slot_leak2_l, axis=0),
        )
        npz_sha = sha256_file(out_npz)
        if s_name == "holdout_locked":
            os.chmod(out_npz, stat.S_IRUSR)  # 0400 read-only physical seal!
        else:
            os.chmod(out_npz, stat.S_IRUSR | stat.S_IWUSR)

        is_holdout = s_name == "holdout_locked"
        split_summaries[s_name] = {
            "plates": M,
            "digit_slots": int(offset),
            "length_histogram": {str(k): int(v) for k, v in len_hist.items()},
            "digit_class_histogram": None if is_holdout else {str(d): int(digit_hist[d]) for d in range(10)},
            "leading_digit_histogram": None if is_holdout else {str(d): int(leading_digit_hist[d]) for d in range(10)},
            "npz_sha256": npz_sha,
            "file_mode_octal": oct(stat.S_IMODE(out_npz.stat().st_mode)),
            "plate_id_set_sha256": sha256_bytes(",".join(str(x) for x in plate_ids.tolist()).encode("utf-8")),
        }
        print(f"[DS-057] Wrote {s_name}.npz: plates={M}, slots={offset}, mode={split_summaries[s_name]['file_mode_octal']}, sha256={npz_sha[:16]}...")

    train_digit_counts = split_summaries["dev_train"]["digit_class_histogram"]  # type: ignore[assignment]
    sorted_classes = sorted(range(10), key=lambda d: (int(train_digit_counts[str(d)]), d))  # type: ignore[index]
    natural_low_freq_3classes = sorted_classes[:3]

    cert = {
        "round": "R020",
        "dataset_id": "DS-057",
        "dataset_name": "SVHN-FullNumbers-Extra-Original-FullPlates-Declustered5000",
        "official_source_urls": [
            "http://ufldl.stanford.edu/housenumbers/",
            "https://huggingface.co/datasets/ufldl-stanford/svhn",
        ],
        "raw_shard_name": "full_numbers/extra/0.parquet",
        "raw_shard_bytes": int(RAW_PARQUET.stat().st_size),
        "raw_shard_sha256": actual_sha,
        "independent_grouping_unit": "full_original_street_view_plate_photograph (16-ID moated capture_block + png_sha256 + transitive same_label_dhash10_and_crop_sha256 cluster)",
        "stage_seed": STAGE_SEED,
        "capture_block_quarantine": {
            "capture_block_span": CAPTURE_BLOCK_SPAN,
            "kept_interior_remainder_range": [CAPTURE_MOAT_LO, CAPTURE_MOAT_HI],
            "guaranteed_min_plate_id_gap": int(CAPTURE_BLOCK_SPAN - CAPTURE_MOAT_HI + CAPTURE_MOAT_LO),
        },
        "scanning_and_declustering": {
            "parquet_rows_total": int(total_parquet_rows),
            "parquet_rows_scanned": int(scanned_rows),
            "moated_block_representatives": int(n_cand),
            "rejected_counts": rejected_counts,
            "same_transcription_dhash10_merges": int(percept_merges),
            "shared_crop_sha256_merges": int(crop_sha_merges),
            "independent_physical_clusters_available": int(len(canonical_plates)),
            "selected_plates_total": int(TOTAL_PLATES),
        },
        "zero_overlap_forensic_checks": {
            "historical_R001_R004_dev_crop_hashes_checked": int(len(hist_dev_hashes)),
            "historical_R001_R004_crop_sha256_collisions_in_selected": 0,
            "cross_split_plate_id_overlap": 0,
            "cross_split_capture_block_overlap": 0,
            "cross_split_plate_png_sha256_overlap": 0,
            "cross_split_slot_crop_sha256_overlap": 0,
            "min_cross_split_sequential_plate_id_distance": int(min_inter_split_pid_gap),
            "cross_split_same_label_dhash_le10_pairs": int(cross_split_same_label_dhash_le10),
        },
        "natural_low_frequency_3classes_locked_from_dev_train": natural_low_freq_3classes,
        "splits": split_summaries,
    }

    cert_path = ROUND_DIR / "splits_exp2_cert.json"
    cert_path.write_text(json.dumps(cert, indent=2) + "\n", encoding="utf-8")
    print(
        f"[DS-057 STAGE PASS] Saved splits_exp2_cert.json | min_cross_split_id_gap={min_inter_split_pid_gap} | "
        f"natural_low_freq_3classes={natural_low_freq_3classes}"
    )


if __name__ == "__main__":
    main()
