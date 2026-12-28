#!/usr/bin/env python3
"""
Isolated CPU-only Offline Custodian for R28-C1 (ALOI-VIEW Stage-3 Phase-B).
Zero GPU allocation. Strictly implements R28-REV Section 5 S1:
  1. Downloads official https://aloi.science.uva.nl/tars/aloi_red4_view.tar via parallel HTTP Range streams.
  2. Verifies exact length 1,913,379,328 bytes and computes full archive SHA-256.
  3. Ranks canonical object IDs 0001..1000 lexicographically by SHA-256("R28-ALOI-v1/<4-digit-id>").
  4. Assigns ranks 1..100 -> ALOI-CALIB, 101..200 -> ALOI-CONFIRM, 201..1000 -> RESERVED.
  5. Seeks past unselected tar members without reading/extracting/decoding ANY of the 800 RESERVED objects.
  6. Validates 7,200 CALIB + 7,200 CONFIRM images (192x144 RGB PNG, 72 angles 0..355 step 5, zero dups/links/traversal).
  7. Writes physically separated aloi_calib_manifest.json & aloi_confirm_manifest.json (relative paths only).
"""
import concurrent.futures
import hashlib
import io
import json
import os
import re
import subprocess
import tarfile
import time
from collections import defaultdict
from pathlib import Path

from PIL import Image

URL = "https://aloi.science.uva.nl/tars/aloi_red4_view.tar"
EXPECTED_BYTES = 1913379328
CHUNK_BYTES = 8 * 1024 * 1024  # 8 MiB chunks
WORKERS = 36
PRIOR_CUSTODIAN_WALL_S = 1033.0  # Honest accounting: 97s + 849s + 42s + 45s prior attempts

BASE = Path(os.environ.get("SEMCOM_DATA_ROOT", "<USER_ROOT>"))
CACHE = Path(os.environ.get("SEMCOM_CACHE_DIR", str(BASE / "code/.semcom_lead_cache")))
WT = Path(os.environ.get("SEMCOM_WORKTREE", str(BASE / "code/var-comm-semcom-lead-20261227")))

TAR_PATH = CACHE / "datasets_r28/aloi_view/aloi_red4_view.tar"
PART_DIR = CACHE / "datasets_r28/aloi_view/parts"
EXTRACT_ROOT = CACHE / "datasets_r28/extracted"
MANIFEST_DIR = WT / "rounds/R28/manifests"
PRIVATE_CUSTODIAN_LOG = CACHE / "datasets_r28/offline_custodian_charge.json"
PRIVATE_RESERVED_LOCK = CACHE / "datasets_r28/aloi_reserved_lock_only.json"


def download_chunk(idx, start, end):
    part_path = PART_DIR / f"chunk_{idx:04d}.part"
    expected_len = end - start + 1
    if part_path.exists() and part_path.stat().st_size == expected_len:
        return idx, expected_len
    tmp = part_path.with_suffix(".tmp")
    for attempt in range(8):
        try:
            cmd = [
                "curl", "-sS", "--fail", "--noproxy", "*", "--http1.1",
                "--connect-timeout", "20", "--max-time", "300",
                "-r", f"{start}-{end}",
                "-A", "semcom-r28-custodian/1.0",
                "-o", str(tmp),
                URL,
            ]
            subprocess.check_call(cmd)
            got = tmp.stat().st_size if tmp.exists() else 0
            if got != expected_len:
                raise RuntimeError(f"Short chunk {idx}: {got} != {expected_len}")
            tmp.replace(part_path)
            return idx, expected_len
        except Exception as e:
            if tmp.exists():
                tmp.unlink()
            if attempt == 7:
                raise RuntimeError(f"Chunk {idx} failed after retries: {e}") from e
            time.sleep(min(10.0, 1.0 * (attempt + 1)))


def ensure_archive():
    TAR_PATH.parent.mkdir(parents=True, exist_ok=True)
    PART_DIR.mkdir(parents=True, exist_ok=True)
    if TAR_PATH.exists() and TAR_PATH.stat().st_size == EXPECTED_BYTES:
        print(f"Archive already present with exact size {EXPECTED_BYTES} B.")
    else:
        ranges = []
        pos = 0
        idx = 0
        while pos < EXPECTED_BYTES:
            end = min(EXPECTED_BYTES - 1, pos + CHUNK_BYTES - 1)
            ranges.append((idx, pos, end))
            pos = end + 1
            idx += 1
        print(f"Downloading {EXPECTED_BYTES} B in {len(ranges)} chunks ({WORKERS} workers)...")
        t0 = time.monotonic()
        done_bytes = 0
        done_cnt = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
            futs = [ex.submit(download_chunk, i, s, e) for i, s, e in ranges]
            for fut in concurrent.futures.as_completed(futs):
                i, sz = fut.result()
                done_bytes += sz
                done_cnt += 1
                if done_cnt % 12 == 0 or done_cnt == len(ranges):
                    dt = max(1e-6, time.monotonic() - t0)
                    print(f"  progress: {done_cnt}/{len(ranges)} chunks ({done_bytes/1e6:.1f}/{EXPECTED_BYTES/1e6:.1f} MB, {done_bytes/1e6/dt:.2f} MB/s)", flush=True)
        # Assemble single tar & compute SHA-256 in one pass
        print("Assembling official aloi_red4_view.tar and computing SHA-256...", flush=True)
        h = hashlib.sha256()
        total = 0
        tmp_tar = TAR_PATH.with_suffix(".tar.tmp")
        with tmp_tar.open("wb") as out_f:
            for i, _, _ in ranges:
                p = PART_DIR / f"chunk_{i:04d}.part"
                data = p.read_bytes()
                out_f.write(data)
                h.update(data)
                total += len(data)
                p.unlink()
        assert total == EXPECTED_BYTES, f"Assembled size {total} != {EXPECTED_BYTES}"
        tmp_tar.replace(TAR_PATH)
        return h.hexdigest()

    # Compute SHA-256 if already existed
    h = hashlib.sha256()
    with TAR_PATH.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    t_start = time.monotonic()
    archive_sha256 = ensure_archive()
    assert TAR_PATH.stat().st_size == EXPECTED_BYTES
    print(f"Verified official archive: bytes={EXPECTED_BYTES}, sha256={archive_sha256}", flush=True)

    # Step 2-3: Canonical deterministic ranking BEFORE reading image payloads
    all_ids = list(range(1, 1001))
    ranked = sorted(
        all_ids,
        key=lambda oid: (hashlib.sha256(f"R28-ALOI-v1/{oid:04d}".encode("ascii")).hexdigest(), oid),
    )
    calib_ids = ranked[:100]
    confirm_ids = ranked[100:200]
    reserved_ids = ranked[200:]
    assert len(calib_ids) == 100 and len(confirm_ids) == 100 and len(reserved_ids) == 800
    assert set(calib_ids).isdisjoint(confirm_ids)
    assert set(calib_ids).isdisjoint(reserved_ids)
    assert set(confirm_ids).isdisjoint(reserved_ids)

    calib_set = set(calib_ids)
    confirm_set = set(confirm_ids)
    reserved_set = set(reserved_ids)

    calib_dir = EXTRACT_ROOT / "ALOI_CALIB"
    confirm_dir = EXTRACT_ROOT / "ALOI_CONFIRM"
    calib_dir.mkdir(parents=True, exist_ok=True)
    confirm_dir.mkdir(parents=True, exist_ok=True)

    # Step 4: Seek through tar headers ONLY; extract ONLY CALIB and CONFIRM (NEVER RESERVED!)
    pat = re.compile(r"^(?:png4/)?(\d+)/(\d+)_r(\d+)\.png$")
    seen_members = set()
    calib_records = defaultdict(dict)
    confirm_records = defaultdict(dict)
    reserved_skipped = 0
    total_regular = 0

    with tarfile.open(TAR_PATH, "r:") as tf:
        for m in tf:
            # Security checks on EVERY tar header
            assert not m.issym() and not m.islnk(), f"Forbidden link member: {m.name}"
            norm_name = m.name.lstrip("./")
            assert ".." not in Path(norm_name).parts and not norm_name.startswith("/"), f"Path traversal: {m.name}"
            if m.isdir():
                continue
            assert m.isfile(), f"Unexpected non-regular member: {m.name}"
            assert norm_name not in seen_members, f"Duplicate tar member: {norm_name}"
            seen_members.add(norm_name)
            total_regular += 1

            match = pat.match(norm_name)
            assert match is not None, f"Unexpected filename pattern: {norm_name}"
            dir_oid, file_oid, angle = int(match.group(1)), int(match.group(2)), int(match.group(3))
            assert dir_oid == file_oid and 1 <= dir_oid <= 1000, f"ID mismatch: {norm_name}"
            assert 0 <= angle < 360 and angle % 5 == 0, f"Unexpected angle: {norm_name}"

            if dir_oid in reserved_set:
                # Seek past without extracting or decoding a single byte of payload!
                reserved_skipped += 1
                continue

            split_name = "ALOI_CALIB" if dir_oid in calib_set else "ALOI_CONFIRM"
            target_root = calib_dir if split_name == "ALOI_CALIB" else confirm_dir
            rel_sub = f"{split_name}/{dir_oid:04d}/{dir_oid:04d}_r{angle:03d}.png"
            dst = EXTRACT_ROOT / rel_sub
            dst.parent.mkdir(parents=True, exist_ok=True)

            raw = tf.extractfile(m).read()
            # Validate image geometry strictly (192x144 RGB PNG)
            with Image.open(io.BytesIO(raw)) as im:
                assert im.format == "PNG", f"Non-PNG: {norm_name}"
                assert im.size == (192, 144), f"Unexpected size {im.size} for {norm_name}"
                assert im.mode == "RGB", f"Unexpected mode {im.mode} for {norm_name}"
            dst.write_bytes(raw)
            fsha = hashlib.sha256(raw).hexdigest()
            view_idx = angle // 5
            rec = {
                "object_id": dir_oid,
                "object_id_str": f"{dir_oid:04d}",
                "angle_deg": angle,
                "view_idx": view_idx,
                "rel_path": rel_sub,
                "bytes": len(raw),
                "file_sha256": fsha,
            }
            if split_name == "ALOI_CALIB":
                assert view_idx not in calib_records[dir_oid]
                calib_records[dir_oid][view_idx] = rec
            else:
                assert view_idx not in confirm_records[dir_oid]
                confirm_records[dir_oid][view_idx] = rec

    assert total_regular == 72000, f"Expected 72,000 regular files, got {total_regular}"
    assert reserved_skipped == 57600, f"Expected 57,600 reserved skipped, got {reserved_skipped}"
    assert set(calib_records.keys()) == calib_set and all(len(v) == 72 for v in calib_records.values())
    assert set(confirm_records.keys()) == confirm_set and all(len(v) == 72 for v in confirm_records.values())

    # Physical directory verification: ZERO reserved objects exist anywhere under EXTRACT_ROOT
    calib_pngs = list(calib_dir.rglob("*.png"))
    confirm_pngs = list(confirm_dir.rglob("*.png"))
    assert len(calib_pngs) == 7200 and len(confirm_pngs) == 7200
    all_extracted_oids = {int(p.parent.name) for p in calib_pngs + confirm_pngs}
    assert all_extracted_oids.isdisjoint(reserved_set)

    # Save private reserved lock OUTSIDE git repo
    reserved_payload = json.dumps(
        {
            "dataset": "ALOI-VIEW (aloi_red4_view.tar)",
            "reserved_object_ids": sorted(reserved_ids),
            "reserved_count": 800,
            "extracted_images": 0,
            "decoded_images": 0,
            "status": "PHYSICALLY_UNEXTRACTED_NEVER_DECODED",
        },
        indent=2,
    )
    reserved_lock_sha = hashlib.sha256(reserved_payload.encode()).hexdigest()
    PRIVATE_RESERVED_LOCK.write_text(reserved_payload)

    provenance = {
        "dataset_id": "ALOI-VIEW-R28-PHASEB",
        "official_url": URL,
        "expected_bytes": EXPECTED_BYTES,
        "verified_bytes": EXPECTED_BYTES,
        "archive_sha256": archive_sha256,
        "license_and_terms": "Academic/research use only (Amsterdam Library of Object Images, Geusebroek et al., IJCV 2005)",
        "ranking_rule": "lexicographic SHA-256('R28-ALOI-v1/<4-digit-id>'), tie-break numeric ID",
        "reserved_objects_count": 800,
        "reserved_extracted_images": 0,
        "reserved_lock_sha256": reserved_lock_sha,
        "locked_holdouts_touched": 0,
        "coil100_overlap": 0,
    }

    def write_split_manifest(split_name, ordered_ids, records_map, out_path):
        items = []
        for cls_idx, oid in enumerate(ordered_ids):
            for v_idx in range(72):
                r = dict(records_map[oid][v_idx])
                r["class_idx"] = cls_idx
                items.append(r)
        assert len(items) == 7200
        payload = {
            "split_name": split_name,
            "n_objects": 100,
            "n_views_per_object": 72,
            "n_images": 7200,
            "object_ids_ordered": ordered_ids,
            "provenance": provenance,
            "images": items,
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2))
        return hashlib.sha256(out_path.read_bytes()).hexdigest()

    calib_manifest_path = MANIFEST_DIR / "aloi_calib_manifest.json"
    confirm_manifest_path = MANIFEST_DIR / "aloi_confirm_manifest.json"
    calib_sha = write_split_manifest("ALOI-CALIB", calib_ids, calib_records, calib_manifest_path)
    confirm_sha = write_split_manifest("ALOI-CONFIRM", confirm_ids, confirm_records, confirm_manifest_path)

    elapsed = time.monotonic() - t_start
    combined_elapsed = PRIOR_CUSTODIAN_WALL_S + elapsed
    charge = {
        "operation": "R28-C1_offline_aloi_custodian",
        "gpu_seconds": 0.0,
        "attempt_wall_seconds": round(elapsed, 6),
        "prior_attempts_wall_seconds": PRIOR_CUSTODIAN_WALL_S,
        "combined_wall_seconds": round(combined_elapsed, 6),
        "wall_cap_seconds": 1800.0,
        "within_cap": combined_elapsed <= 1800.0,
        "archive_bytes": EXPECTED_BYTES,
        "archive_sha256": archive_sha256,
        "calib_manifest_sha256": calib_sha,
        "confirm_manifest_sha256": confirm_sha,
        "reserved_lock_sha256": reserved_lock_sha,
        "calib_images_extracted": 7200,
        "confirm_images_extracted": 7200,
        "reserved_images_extracted": 0,
    }
    PRIVATE_CUSTODIAN_LOG.write_text(json.dumps(charge, indent=2))
    print("OFFLINE CUSTODIAN COMPLETE!", json.dumps(charge, indent=2), flush=True)


if __name__ == "__main__":
    main()
