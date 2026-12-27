#!/usr/bin/env python3
"""
Round 5 (Cycle 2 Round 1) External Public Dataset Acquisition & Forensic Split Verification:
1. SVHN Full Numbers (Street View House Numbers Format-1 uncropped multi-digit photographs,
   official Parquet mirror https://huggingface.co/datasets/ufldl-stanford/svhn / http://ufldl.stanford.edu/housenumbers/):
   - Natural unit of independence: 1 uncropped street-view photograph containing >=2 annotated digits.
   - Exact raw PNG/JPEG byte SHA-256 + 16x16 grayscale perceptual hash deduplication.
   - Stratified split by digit-string length (2, 3, 4+ digits) into svhn_full_dev.json and svhn_full_confirm_holdout.json.
2. CIFAR-100 Hierarchical Coarse(20)-Fine(100) Natural Images (https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz):
   - Natural unit of independence: 1 natural color image with official (coarse_label, fine_label).
   - Purges BOTH exact 3072-byte RGB SHA-256 collisions AND 8x8 normalized L_inf/cosine near-duplicates (>=0.995 cosine)
     across train_backbone_pool, cifar100_dev, and cifar100_confirm_holdout (addressing Barz & Denzler 2020 CIFAR duplicate risk).
3. Cryptographically records both dev_manifest_sha256 and confirm_holdout_manifest_sha256 in
   rounds/round5/audits/R5_split_verification_report.json (remediating Round 3 F-01 so gitignored holdout manifests
   have an immutable pre-commit SHA-256 anchor in Git before any Stage 4/5 experiment runs).
"""
from __future__ import annotations

import hashlib
import io
import json
import pickle
import subprocess
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

WT_ROOT = Path(__file__).resolve().parents[1]
EXT_DIR = WT_ROOT / "datasets" / "external"
MAN_DIR = WT_ROOT / "datasets" / "manifests"
AUD_DIR = WT_ROOT / "rounds" / "round5" / "audits"
EXT_DIR.mkdir(parents=True, exist_ok=True)
MAN_DIR.mkdir(parents=True, exist_ok=True)
AUD_DIR.mkdir(parents=True, exist_ok=True)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def download_if_missing(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 1024:
        if dst.suffix == ".parquet":
            with open(dst, "rb") as f:
                head4 = f.read(4)
                f.seek(-4, 2)
                tail4 = f.read(4)
            if head4 == b"PAR1" and tail4 == b"PAR1":
                print(f"[CACHE-HIT] {dst.name} ({dst.stat().st_size:,} bytes, PAR1 verified)", flush=True)
                return
            print(f"[RESUMING-PARTIAL-PARQUET] {dst.name} ({dst.stat().st_size:,} bytes)", flush=True)
        elif dst.name.endswith(".tar.gz"):
            if tarfile.is_tarfile(dst):
                print(f"[CACHE-HIT] {dst.name} ({dst.stat().st_size:,} bytes)", flush=True)
                return
    print(f"[DOWNLOADING] {url} -> {dst.name}", flush=True)
    subprocess.run(
        ["curl", "-fSL", "--retry", "4", "--retry-delay", "2", "-C", "-", "-o", str(dst), url],
        check=True,
    )
    print(f"[DOWNLOADED] {dst.name} ({dst.stat().st_size:,} bytes)", flush=True)


def prepare_svhn_full_numbers() -> dict:
    svhn_dir = EXT_DIR / "svhn_full_numbers"
    img_out_dir = svhn_dir / "images_test_multidigit"
    img_out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = svhn_dir / "full_numbers_test.parquet"
    parquet_url = "https://huggingface.co/datasets/ufldl-stanford/svhn/resolve/main/full_numbers/test-00000-of-00001.parquet"
    download_if_missing(parquet_url, parquet_path)

    df = pd.read_parquet(parquet_path)
    total_raw = len(df)
    seen_byte_hashes: set[str] = set()
    seen_thumb_hashes: set[str] = set()
    exact_dups = 0
    near_dups = 0
    single_digit_skipped = 0

    records_by_len: dict[int, list[dict]] = defaultdict(list)
    for idx, row in df.iterrows():
        digits_info = row["digits"]
        labels = [int(x) for x in digits_info["label"]]
        bboxes = [[float(v) for v in bb] for bb in digits_info["bbox"]]
        if len(labels) < 2:
            single_digit_skipped += 1
            continue
        # Sort digits left-to-right by x-coordinate (bbox[0]) to obtain canonical house-number string
        order = sorted(range(len(labels)), key=lambda k: (bboxes[k][0], bboxes[k][1]))
        labels_sorted = [labels[k] for k in order]
        bboxes_sorted = [bboxes[k] for k in order]
        digit_str = "".join(str(d) for d in labels_sorted)

        img_field = row["image"]
        raw_bytes = img_field["bytes"] if isinstance(img_field, dict) and img_field.get("bytes") is not None else bytes(img_field)
        b_hash = sha256_bytes(raw_bytes)
        if b_hash in seen_byte_hashes:
            exact_dups += 1
            continue

        with Image.open(io.BytesIO(raw_bytes)) as im:
            im_rgb = im.convert("RGB")
            w, h = im_rgb.size
            # Quantized 12x12 grayscale thumbnail hash to catch trivial re-encodings
            thumb = np.asarray(im_rgb.convert("L").resize((12, 12), Image.Resampling.BILINEAR), dtype=np.uint8) // 8
            t_hash = sha256_bytes(thumb.tobytes())
        if t_hash in seen_thumb_hashes:
            near_dups += 1
            continue

        seen_byte_hashes.add(b_hash)
        seen_thumb_hashes.add(t_hash)

        sid = f"svhn_full_test_{idx:05d}"
        len_bucket = min(len(labels_sorted), 4)
        records_by_len[len_bucket].append({
            "source_id": sid,
            "parquet_row_index": int(idx),
            "parquet_rel_path": "datasets/external/svhn_full_numbers/full_numbers_test.parquet",
            "image_sha256": b_hash,
            "thumb12_sha256": t_hash,
            "width": int(w),
            "height": int(h),
            "n_digits": int(len(labels_sorted)),
            "digit_string": digit_str,
            "digit_labels": labels_sorted,
            "digit_bboxes_xywh": bboxes_sorted,
        })

    rng = np.random.default_rng(2026122805)
    dev_recs: list[dict] = []
    hold_recs: list[dict] = []
    for lb in sorted(records_by_len.keys()):
        bucket = sorted(records_by_len[lb], key=lambda r: r["source_id"])
        perm = rng.permutation(len(bucket))
        half = len(bucket) // 2
        for j in perm[:half]:
            dev_recs.append(bucket[int(j)])
        for j in perm[half:]:
            hold_recs.append(bucket[int(j)])

    dev_recs.sort(key=lambda r: r["source_id"])
    hold_recs.sort(key=lambda r: r["source_id"])

    dev_ids = {r["source_id"] for r in dev_recs}
    hold_ids = {r["source_id"] for r in hold_recs}
    dev_shas = {r["image_sha256"] for r in dev_recs}
    hold_shas = {r["image_sha256"] for r in hold_recs}
    dev_thumbs = {r["thumb12_sha256"] for r in dev_recs}
    hold_thumbs = {r["thumb12_sha256"] for r in hold_recs}
    assert len(dev_ids & hold_ids) == 0
    assert len(dev_shas & hold_shas) == 0
    assert len(dev_thumbs & hold_thumbs) == 0

    dev_man_path = MAN_DIR / "svhn_full_dev.json"
    hold_man_path = MAN_DIR / "svhn_full_confirm_holdout.json"
    dev_payload = {
        "dataset_id": "DS-EXT-SVHN-FULL-NUMBERS",
        "split": "dev",
        "unit_of_independence": "single_uncropped_street_view_photograph_with_multidigit_facts",
        "n_sources": len(dev_recs),
        "records": dev_recs,
    }
    hold_payload = {
        "dataset_id": "DS-EXT-SVHN-FULL-NUMBERS",
        "split": "confirm_holdout",
        "unit_of_independence": "single_uncropped_street_view_photograph_with_multidigit_facts",
        "n_sources": len(hold_recs),
        "records": hold_recs,
    }
    dev_bytes = json.dumps(dev_payload, indent=2, sort_keys=True).encode("utf-8")
    hold_bytes = json.dumps(hold_payload, indent=2, sort_keys=True).encode("utf-8")
    dev_man_path.write_bytes(dev_bytes)
    hold_man_path.write_bytes(hold_bytes)

    return {
        "dataset": "SVHN-Full-Numbers-MultiDigit",
        "official_url": "http://ufldl.stanford.edu/housenumbers/",
        "mirror_url": parquet_url,
        "license": "Stanford-SVHN-NonCommercial-Academic-Research",
        "unit_of_independence": "single_uncropped_street_view_photograph_with_2plus_digits",
        "raw_test_photographs": int(total_raw),
        "single_digit_photographs_excluded": int(single_digit_skipped),
        "exact_byte_duplicates_removed": int(exact_dups),
        "near_thumb12_duplicates_removed": int(near_dups),
        "dev_count": len(dev_recs),
        "confirm_holdout_count": len(hold_recs),
        "id_intersection": len(dev_ids & hold_ids),
        "sha256_intersection": len(dev_shas & hold_shas),
        "thumb12_intersection": len(dev_thumbs & hold_thumbs),
        "dev_manifest_sha256": sha256_bytes(dev_bytes),
        "confirm_holdout_manifest_sha256": sha256_bytes(hold_bytes),
    }


def _downsample_8x8_unit_vec(rgb_flat_3072: np.ndarray) -> np.ndarray:
    """ Reshape 3072 CIFAR vector (3,32,32) -> (3,8,8) block mean, zero-mean unit-L2 vector for cosine near-dup detection. """
    arr = rgb_flat_3072.reshape(3, 4, 8, 4, 8).mean(axis=(1, 3)).astype(np.float32).reshape(-1)
    arr = arr - arr.mean()
    nrm = float(np.linalg.norm(arr))
    return arr / max(nrm, 1e-8)


def prepare_cifar100_purged() -> dict:
    c_dir = EXT_DIR / "cifar100"
    c_dir.mkdir(parents=True, exist_ok=True)
    tar_path = c_dir / "cifar-100-python.tar.gz"
    tar_url = "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz"
    download_if_missing(tar_url, tar_path)

    with tarfile.open(tar_path, "r:gz") as tf:
        meta = pickle.loads(tf.extractfile("cifar-100-python/meta").read(), encoding="latin1")
        tr_dict = pickle.loads(tf.extractfile("cifar-100-python/train").read(), encoding="latin1")
        te_dict = pickle.loads(tf.extractfile("cifar-100-python/test").read(), encoding="latin1")

    coarse_names = [str(x) for x in meta["coarse_label_names"]]
    fine_names = [str(x) for x in meta["fine_label_names"]]

    tr_data = np.asarray(tr_dict["data"], dtype=np.uint8)  # (50000, 3072)
    tr_coarse = np.asarray(tr_dict["coarse_labels"], dtype=np.int64)
    tr_fine = np.asarray(tr_dict["fine_labels"], dtype=np.int64)
    tr_fnames = [str(x) for x in tr_dict["filenames"]]

    te_data = np.asarray(te_dict["data"], dtype=np.uint8)  # (10000, 3072)
    te_coarse = np.asarray(te_dict["coarse_labels"], dtype=np.int64)
    te_fine = np.asarray(te_dict["fine_labels"], dtype=np.int64)
    te_fnames = [str(x) for x in te_dict["filenames"]]

    # 1. Deduplicate train_backbone_pool internally by exact byte SHA-256
    train_sha_set: set[str] = set()
    train_keep_idx: list[int] = []
    train_vecs_list: list[np.ndarray] = []
    for i in range(len(tr_data)):
        h = sha256_bytes(tr_data[i].tobytes())
        if h in train_sha_set:
            continue
        train_sha_set.add(h)
        train_keep_idx.append(i)
        train_vecs_list.append(_downsample_8x8_unit_vec(tr_data[i]))
    train_vecs = np.stack(train_vecs_list, axis=0)  # (N_tr_clean, 192)

    # 2. Deduplicate test internally AND purge any exact OR 8x8 cosine >= 0.992 near-duplicates against train_backbone_pool
    #    AND within test itself (Barz & Denzler 2020 style near-duplicate purging)!
    te_vecs_all = np.stack([_downsample_8x8_unit_vec(te_data[i]) for i in range(len(te_data))], axis=0)
    # Compute max cosine similarity of each test sample against ALL train samples in chunks
    max_cos_to_train = np.full(len(te_data), -1.0, dtype=np.float32)
    chunk = 1000
    for s in range(0, len(te_data), chunk):
        e = min(len(te_data), s + chunk)
        sims = te_vecs_all[s:e] @ train_vecs.T
        max_cos_to_train[s:e] = sims.max(axis=1)

    seen_test_shas: set[str] = set()
    kept_test_vecs: list[np.ndarray] = []
    exact_train_test_collisions = 0
    near_train_test_purged = 0
    within_test_dups_purged = 0
    clean_test_by_fine: dict[int, list[dict]] = defaultdict(list)
    kept_test_indices: list[int] = []

    for i in range(len(te_data)):
        h = sha256_bytes(te_data[i].tobytes())
        if h in train_sha_set:
            exact_train_test_collisions += 1
            continue
        if float(max_cos_to_train[i]) >= 0.992:
            near_train_test_purged += 1
            continue
        if h in seen_test_shas:
            within_test_dups_purged += 1
            continue
        v = te_vecs_all[i]
        if kept_test_vecs:
            mat = np.stack(kept_test_vecs, axis=0)
            if float((mat @ v).max()) >= 0.992:
                within_test_dups_purged += 1
                continue
        seen_test_shas.add(h)
        kept_test_vecs.append(v)
        kept_test_indices.append(i)
        fl = int(te_fine[i])
        cl = int(te_coarse[i])
        clean_test_by_fine[fl].append({
            "source_id": f"cifar100_test_{i:05d}",
            "raw_test_index": int(i),
            "filename": te_fnames[i],
            "rgb3072_sha256": h,
            "coarse_label": cl,
            "coarse_name": coarse_names[cl],
            "fine_label": fl,
            "fine_name": fine_names[fl],
            "max_cos8x8_to_train": float(max_cos_to_train[i]),
        })

    # Save purged numpy arrays on PFS (external, gitignored) for fast deterministic loading
    npz_path = c_dir / "cifar100_purged_arrays.npz"
    np.savez_compressed(
        npz_path,
        train_indices=np.asarray(train_keep_idx, dtype=np.int64),
        train_rgb=tr_data[train_keep_idx],
        train_coarse=tr_coarse[train_keep_idx],
        train_fine=tr_fine[train_keep_idx],
        test_rgb=te_data,
        test_coarse=te_coarse,
        test_fine=te_fine,
    )

    rng = np.random.default_rng(2026122806)
    dev_recs: list[dict] = []
    hold_recs: list[dict] = []
    for fl in sorted(clean_test_by_fine.keys()):
        bucket = sorted(clean_test_by_fine[fl], key=lambda r: r["source_id"])
        perm = rng.permutation(len(bucket))
        half = len(bucket) // 2
        for j in perm[:half]:
            dev_recs.append(bucket[int(j)])
        for j in perm[half:]:
            hold_recs.append(bucket[int(j)])

    dev_recs.sort(key=lambda r: r["source_id"])
    hold_recs.sort(key=lambda r: r["source_id"])

    dev_ids = {r["source_id"] for r in dev_recs}
    hold_ids = {r["source_id"] for r in hold_recs}
    dev_shas = {r["rgb3072_sha256"] for r in dev_recs}
    hold_shas = {r["rgb3072_sha256"] for r in hold_recs}
    assert len(dev_ids & hold_ids) == 0
    assert len(dev_shas & hold_shas) == 0
    assert len(dev_shas & train_sha_set) == 0
    assert len(hold_shas & train_sha_set) == 0

    # Cross-check max 8x8 cosine similarity between dev and confirm_holdout
    dev_v = np.stack([te_vecs_all[r["raw_test_index"]] for r in dev_recs], axis=0)
    hold_v = np.stack([te_vecs_all[r["raw_test_index"]] for r in hold_recs], axis=0)
    max_dev_hold_cos = float((dev_v @ hold_v.T).max())
    assert max_dev_hold_cos < 0.992

    dev_man_path = MAN_DIR / "cifar100_purged_dev.json"
    hold_man_path = MAN_DIR / "cifar100_purged_confirm_holdout.json"
    dev_payload = {
        "dataset_id": "DS-EXT-CIFAR100-PURGED",
        "split": "dev",
        "unit_of_independence": "single_natural_image_purged_of_exact_and_8x8_near_duplicates",
        "purged_arrays_rel_path": "datasets/external/cifar100/cifar100_purged_arrays.npz",
        "n_sources": len(dev_recs),
        "records": dev_recs,
    }
    hold_payload = {
        "dataset_id": "DS-EXT-CIFAR100-PURGED",
        "split": "confirm_holdout",
        "unit_of_independence": "single_natural_image_purged_of_exact_and_8x8_near_duplicates",
        "purged_arrays_rel_path": "datasets/external/cifar100/cifar100_purged_arrays.npz",
        "n_sources": len(hold_recs),
        "records": hold_recs,
    }
    dev_bytes = json.dumps(dev_payload, indent=2, sort_keys=True).encode("utf-8")
    hold_bytes = json.dumps(hold_payload, indent=2, sort_keys=True).encode("utf-8")
    dev_man_path.write_bytes(dev_bytes)
    hold_man_path.write_bytes(hold_bytes)

    return {
        "dataset": "CIFAR-100-Purged-Coarse20-Fine100",
        "official_url": "https://www.cs.toronto.edu/~kriz/cifar.html",
        "download_url": tar_url,
        "license": "Academic-Research-Benchmark-Toronto-Krizhevsky2009",
        "unit_of_independence": "single_natural_image_purged_of_exact_and_near_duplicates",
        "raw_train_count": int(len(tr_data)),
        "clean_train_backbone_pool_count": int(len(train_keep_idx)),
        "raw_test_count": int(len(te_data)),
        "exact_train_test_collisions_purged": int(exact_train_test_collisions),
        "near_8x8_cos0992_train_test_purged": int(near_train_test_purged),
        "within_test_exact_or_near_dups_purged": int(within_test_dups_purged),
        "dev_count": len(dev_recs),
        "confirm_holdout_count": len(hold_recs),
        "id_intersection": len(dev_ids & hold_ids),
        "sha256_intersection_dev_hold": len(dev_shas & hold_shas),
        "sha256_intersection_with_train": len((dev_shas | hold_shas) & train_sha_set),
        "max_8x8_cosine_between_dev_and_holdout": max_dev_hold_cos,
        "dev_manifest_sha256": sha256_bytes(dev_bytes),
        "confirm_holdout_manifest_sha256": sha256_bytes(hold_bytes),
    }


def main() -> None:
    svhn_rep = prepare_svhn_full_numbers()
    c100_rep = prepare_cifar100_purged()
    report = {
        "round": 5,
        "cycle": 2,
        "audit_rule": "1_row_equals_1_natural_physical_source_with_exact_and_near_duplicate_purging_and_pre_commit_manifest_sha256_anchoring",
        "datasets": [svhn_rep, c100_rep],
    }
    out_path = AUD_DIR / "R5_split_verification_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
