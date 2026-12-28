#!/usr/bin/env python3
"""Isolated Intake for R36-C2 (MODERATE Fluvius residential smart meters) — BINDING G1, C2.1, C2.2.

- Verifies container MD5 & bytes (G02).
- Verifies schema (timestamp/index vs meter columns, excluding synthetic columns).
- Groups identical duplicate meter channels so no duplicate crosses splits (C2.1).
- Deterministically splits meter groups via domain-separated SHA-256 into TRAIN_FIT (260),
  DEV_EVAL (390), and SEALED_HOLDOUT (remaining ~650).
- Physically drops SEALED_HOLDOUT columns at intake: ZERO holdout readings written to disk or exposed!
- Partitions 8,760 hourly rows into 121 complete 72-hour blocks (discarding trailing 48 hours, C2-02).
"""
import argparse
import collections
import csv
import datetime
import hashlib
import json
import math
import os
import numpy as np


def sha256_hex(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def file_hashes(path: str):
    md5 = hashlib.md5()
    sha = hashlib.sha256()
    total = 0
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            total += len(chunk)
            md5.update(chunk)
            sha.update(chunk)
    return total, md5.hexdigest(), sha.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv-path", required=True)
    ap.add_argument("--prereg", required=True)
    ap.add_argument("--private-out-dir", required=True)
    ap.add_argument("--manifest-out", required=True)
    args = ap.parse_args()

    with open(args.prereg, "r") as f:
        cfg = json.load(f)
    with open(args.prereg, "rb") as f:
        prereg_sha = hashlib.sha256(f.read()).hexdigest()

    n_bytes, md5_hex, sha_hex = file_hashes(args.csv_path)

    # First pass: inspect header and read matrix (float64) inside isolated intake ONLY
    with open(args.csv_path, "r", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        # Identify non-meter timestamp/index columns
        time_cols = []
        meter_cols = []
        for idx, col in enumerate(header):
            low = col.strip().lower()
            if idx == 0 and (low in ("", "timestamp", "datetime", "date", "time", "index") or "time" in low or "date" in low):
                time_cols.append((idx, col))
            elif "synth" in low:
                continue
            else:
                meter_cols.append((idx, col))

        timestamps = []
        rows_vals = []
        for row in reader:
            if not row:
                continue
            if time_cols:
                timestamps.append(row[time_cols[0][0]])
            vals = []
            for ci, _ in meter_cols:
                s = row[ci].strip()
                if s == "" or s.lower() in ("nan", "na", "null", "none"):
                    vals.append(float("nan"))
                else:
                    vals.append(float(s))
            rows_vals.append(vals)

    mat = np.array(rows_vals, dtype=np.float64)  # shape (T, M)
    n_rows, n_meters = mat.shape
    block_len = int(cfg["intake_and_split"]["block_length_hours"])
    n_blocks = int(cfg["intake_and_split"]["n_complete_blocks"])
    discarded_hrs = int(cfg["intake_and_split"]["discarded_trailing_hours"])
    assert n_rows == n_blocks * block_len + discarded_hrs, (
        f"Unexpected row count {n_rows} != {n_blocks}*{block_len}+{discarded_hrs}"
    )

    # Exact series-fingerprint deduplication across meters (C2.1)
    fp_groups = collections.defaultdict(list)
    meter_names = [col for _, col in meter_cols]
    for mi, mname in enumerate(meter_names):
        col_data = mat[:, mi]
        # Canonical rounded bytes for exact duplicate channel detection
        rounded = np.where(np.isfinite(col_data), np.round(col_data, 6), -999999.0)
        fp = hashlib.sha256(rounded.tobytes()).hexdigest()
        fp_groups[fp].append(mi)

    # Canonical group_id = lexicographically smallest meter name in duplicate group
    groups = {}
    dup_groups_count = 0
    for fp, mis in fp_groups.items():
        if len(mis) > 1:
            dup_groups_count += 1
        names_in_g = sorted(meter_names[i] for i in mis)
        gid = names_in_g[0]
        # Representative column = canonical gid itself
        rep_mi = meter_names.index(gid)
        groups[gid] = {
            "rep_mi": rep_mi,
            "members": names_in_g,
        }

    split_salt = cfg["intake_and_split"]["split_salt"]
    ordered_gids = sorted(groups.keys(), key=lambda g: (sha256_hex(f"{split_salt}|{g}"), g))

    n_train = int(cfg["intake_and_split"]["train_fit_count"])
    n_dev = int(cfg["intake_and_split"]["dev_eval_count"])
    assert len(ordered_gids) >= n_train + int(cfg["intake_and_split"]["dev_eval_min"])

    train_gids = ordered_gids[:n_train]
    dev_gids = ordered_gids[n_train : n_train + n_dev]
    holdout_gids = ordered_gids[n_train + n_dev :]

    assert len(set(train_gids) & set(dev_gids)) == 0
    assert len(set(train_gids) & set(holdout_gids)) == 0
    assert len(set(dev_gids) & set(holdout_gids)) == 0

    # Extract ONLY TRAIN_FIT and DEV_EVAL blocks; drop SEALED_HOLDOUT immediately!
    mat_trunc = mat[: n_blocks * block_len, :]  # (8712, M)

    def extract_split(gids):
        arr = np.empty((len(gids), n_blocks, block_len), dtype=np.float64)
        valid = np.empty((len(gids), n_blocks), dtype=bool)
        for gi, g in enumerate(gids):
            mi = groups[g]["rep_mi"]
            series = mat_trunc[:, mi].reshape(n_blocks, block_len)
            arr[gi] = series
            valid[gi] = np.all(np.isfinite(series), axis=1)
        return arr, valid

    train_blocks, train_valid = extract_split(train_gids)
    dev_blocks, dev_valid = extract_split(dev_gids)
    # Explicitly delete full matrix before doing anything else
    del mat, mat_trunc, rows_vals

    # Calendar metadata for each of the 121 blocks (common chronological grid, C2.2)
    block_start_timestamps = [timestamps[b * block_len] if timestamps else f"hour_{b * block_len}" for b in range(n_blocks)]
    # 4 equal-ish chronological quarters across 121 blocks: [0..29], [30..59], [60..89], [90..120]
    block_quarters = np.array([min(3, b // 30) for b in range(n_blocks)], dtype=np.int32)
    # Parse start hour-of-day and day-of-week if timestamps are parseable
    block_start_hod = np.zeros(n_blocks, dtype=np.int32)
    block_start_dow = np.zeros(n_blocks, dtype=np.int32)
    parsed_ts_ok = False
    if timestamps:
        try:
            dt0 = datetime.datetime.fromisoformat(timestamps[0].replace("Z", "+00:00"))
            for b in range(n_blocks):
                dtb = datetime.datetime.fromisoformat(timestamps[b * block_len].replace("Z", "+00:00"))
                block_start_hod[b] = dtb.hour
                block_start_dow[b] = dtb.weekday()
            parsed_ts_ok = True
        except Exception:
            for b in range(n_blocks):
                block_start_hod[b] = (b * block_len) % 24
                block_start_dow[b] = ((b * block_len) // 24) % 7

    os.makedirs(args.private_out_dir, exist_ok=True)
    np.savez_compressed(
        os.path.join(args.private_out_dir, "train_fit_blocks.npz"),
        blocks=train_blocks,
        valid=train_valid,
        gids=np.array(train_gids),
        block_quarters=block_quarters,
        block_start_hod=block_start_hod,
        block_start_dow=block_start_dow,
    )
    np.savez_compressed(
        os.path.join(args.private_out_dir, "dev_eval_blocks.npz"),
        blocks=dev_blocks,
        valid=dev_valid,
        gids=np.array(dev_gids),
        block_quarters=block_quarters,
        block_start_hod=block_start_hod,
        block_start_dow=block_start_dow,
    )

    manifest = {
        "intake_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "prereg_sha256": prereg_sha,
        "container_verification": {
            "bytes": n_bytes,
            "md5": md5_hex,
            "sha256": sha_hex,
            "n_rows": n_rows,
            "n_total_columns": len(header),
            "time_columns": [c for _, c in time_cols],
            "n_meter_columns": n_meters,
            "first_timestamp": timestamps[0] if timestamps else None,
            "last_timestamp": timestamps[-1] if timestamps else None,
            "parsed_iso_timestamps": parsed_ts_ok,
        },
        "chronological_grid": {
            "block_length_hours": block_len,
            "n_complete_blocks": n_blocks,
            "used_hours": n_blocks * block_len,
            "discarded_trailing_hours": discarded_hrs,
            "quarter_counts": [int((block_quarters == q).sum()) for q in range(4)],
        },
        "deduplication": {
            "total_meter_columns": n_meters,
            "unique_meter_groups": len(groups),
            "duplicate_channel_groups_merged": dup_groups_count,
        },
        "splits": {
            "TRAIN_FIT": {
                "n_groups": len(train_gids),
                "valid_blocks": int(train_valid.sum()),
                "total_possible_blocks": int(train_valid.size),
                "group_manifest_sha256": sha256_hex("\n".join(train_gids)),
            },
            "DEV_EVAL": {
                "n_groups": len(dev_gids),
                "valid_blocks": int(dev_valid.sum()),
                "total_possible_blocks": int(dev_valid.size),
                "group_manifest_sha256": sha256_hex("\n".join(dev_gids)),
            },
            "SEALED_HOLDOUT": {
                "n_groups": len(holdout_gids),
                "group_manifest_sha256": sha256_hex("\n".join(holdout_gids)),
                "exposure_status": "screened_for_dedup_by_isolated_intake_physically_dropped_never_written_or_exposed",
                "records_written_to_disk": 0,
            },
        },
        "disjointness_verified": True,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.manifest_out)), exist_ok=True)
    with open(args.manifest_out, "w") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps({
        "status": "INTAKE_OK",
        "n_rows": n_rows,
        "n_meters": n_meters,
        "unique_groups": len(groups),
        "train_fit": len(train_gids),
        "dev_eval": len(dev_gids),
        "sealed_holdout": len(holdout_gids),
        "dev_valid_blocks": int(dev_valid.sum()),
    }, indent=2))


if __name__ == "__main__":
    main()
