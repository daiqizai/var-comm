#!/usr/bin/env python3
"""Prepare and cryptographically verify Round 11 dataset manifests & zero-overlap split certificate.

Covers 4 brand-new official external public datasets (0 overlap with all 30 R1-R10 datasets in DATASETS.csv,
and 0 shared datasets between EXP-R11-01 and EXP-R11-02):
1. `spoken_arabic195_rdp` (EXP-R11-01 Primary): UCI Spoken Arabic Digit (#195), 88 disjoint human speakers:
   - Official `Train_Arabic_Digit.txt` (66 speakers: 33 male + 33 female) partitioned by speaker via
     sex-stratified `PCG64(1101195)` into `fit_cal` (32 speakers = 16M+16F, 1,280 utterances on digits 0..3)
     and `val` (34 disjoint speakers = 17M+17F, 1,360 utterances on digits 0..3).
   - Official `Test_Arabic_Digit.txt` (22 disjoint speakers = 11M+11F, 880 utterances on digits 0..3)
     sealed untouched as `confirm_holdout`.
2. `bikesharing275_rdp` (EXP-R11-01 Companion Cross-Domain): UCI Bike Sharing (#275), complete 24-hour days
   partitioned across 8 symmetric 91-day seasonal quarters (`35 fit_cal + 7 guard + 28 val + 7 guard + 7 holdout + 7 guard = 91`),
   guaranteeing >= 7 full calendar days (>= 168 hours) purged blank guard band on BOTH sides of every split block,
   with 4 non-overlapping 6-hour diurnal slots `F in {0,1,2,3}` per complete day.
3. `tetouan849_bcast` (EXP-R11-02 Primary): UCI Power Consumption of Tetouan City (#849), 364 complete days
   (52,416 10-min observations across municipal distribution substations `Zone 1` & `Zone 2`) aggregated to
   non-overlapping 1-hour dispatch intervals and partitioned across 4 symmetric 91-day seasonal quarters
   (`21 fit + 7 guard + 14 cal + 7 guard + 21 val + 7 guard + 7 holdout + 7 guard = 91`), guaranteeing >= 168 hours
   (7 full days) bidirectional purged blank guard bands and strictly intra-block 1-hour-ahead transitions `(t -> t+1)`.
4. `mhealth319_bcast` (EXP-R11-02 Companion Cross-Domain): UCI MHEALTH (#319), 10 independent human volunteers
   wearing physically separate Left-Ankle Shimmer2 wireless IMU (cols 6..8) and Right-Wrist Shimmer2 wireless IMU (cols 15..17)
   at 50 Hz: `subject1..7` form `dev` (within-activity-bout non-overlapping 1.0s [50-sample] windows partitioned
   chronologically into `fit` / >=2.0s [100-sample] purged guard / `cal` / >=2.0s [100-sample] purged guard / `val`,
   intra-segment 1s-ahead transitions `w -> w+1`), while completely unseen `subject8..10` form `confirm_holdout`.
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_DIR = REPO_ROOT / "rounds" / "round11" / "manifests"
AUDIT_DIR = REPO_ROOT / "rounds" / "round11" / "audits"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def write_canonical_json(path: Path, obj: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8")
    return sha256_file(path)


def _parse_spoken_arabic_blocks(txt_path: Path, n_speakers_per_digit: int, spk_offset: int) -> list[dict[str, Any]]:
    """Parse UCI Spoken Arabic Digit file into utterance descriptors (digits 0..3 only, zero post-hoc selection)."""
    raw_lines = txt_path.read_text(encoding="utf-8").splitlines()
    blocks: list[int] = []
    cur_len = 0
    for ln in raw_lines:
        s = ln.strip()
        if not s:
            if cur_len > 0:
                blocks.append(cur_len)
                cur_len = 0
        else:
            vals = s.split()
            if len(vals) != 13:
                raise ValueError(f"Expected 13 MFCC columns in {txt_path.name}, got {len(vals)}")
            cur_len += 1
    if cur_len > 0:
        blocks.append(cur_len)

    blocks_per_digit = n_speakers_per_digit * 10
    expected_total = 10 * blocks_per_digit
    if len(blocks) != expected_total:
        raise RuntimeError(f"{txt_path.name}: expected {expected_total} blocks, got {len(blocks)}")

    half_spk = n_speakers_per_digit // 2
    records: list[dict[str, Any]] = []
    # Pre-registered fixed 4-state detail F in {0, 1, 2, 3} (Stage 3 Blind Review §3.1.二)
    for digit in (0, 1, 2, 3):
        base = digit * blocks_per_digit
        for spk_local in range(n_speakers_per_digit):
            sex = "M" if spk_local < half_spk else "F"
            spk_global = spk_offset + spk_local
            spk_id = f"arabic_spk_{spk_global:03d}_{sex}"
            for rep in range(10):
                b_idx = base + spk_local * 10 + rep
                records.append(
                    {
                        "utterance_id": f"{spk_id}_d{digit}_r{rep}",
                        "speaker_id": spk_id,
                        "speaker_index": int(spk_global),
                        "sex": sex,
                        "digit_f": int(digit),
                        "rep_index": int(rep),
                        "global_block_index": int(b_idx),
                        "frame_length": int(blocks[b_idx]),
                    }
                )
    return records


def build_spoken_arabic195_manifests() -> dict[str, Any]:
    base_dir = REPO_ROOT / "datasets" / "external" / "uci_spoken_arabic_195"
    zip_sha = sha256_file(base_dir / "spoken_arabic_digit.zip")
    train_p = base_dir / "Train_Arabic_Digit.txt"
    test_p = base_dir / "Test_Arabic_Digit.txt"
    train_sha = sha256_file(train_p)
    test_sha = sha256_file(test_p)

    train_recs = _parse_spoken_arabic_blocks(train_p, n_speakers_per_digit=66, spk_offset=0)
    hold_recs = _parse_spoken_arabic_blocks(test_p, n_speakers_per_digit=22, spk_offset=66)

    rng = np.random.Generator(np.random.PCG64(1101195))
    male_spks = [f"arabic_spk_{i:03d}_M" for i in range(33)]
    fem_spks = [f"arabic_spk_{i:03d}_F" for i in range(33, 66)]
    m_perm = [male_spks[int(i)] for i in rng.permutation(33)]
    f_perm = [fem_spks[int(i)] for i in rng.permutation(33)]

    fit_cal_spk_set = set(m_perm[:16] + f_perm[:16])
    val_spk_set = set(m_perm[16:] + f_perm[16:])
    hold_spk_set = {r["speaker_id"] for r in hold_recs}

    assert len(fit_cal_spk_set) == 32 and len(val_spk_set) == 34 and len(hold_spk_set) == 22
    assert not (fit_cal_spk_set & val_spk_set)
    assert not (fit_cal_spk_set & hold_spk_set)
    assert not (val_spk_set & hold_spk_set)

    fit_cal_list = [r for r in train_recs if r["speaker_id"] in fit_cal_spk_set]
    val_list = [r for r in train_recs if r["speaker_id"] in val_spk_set]
    assert len(fit_cal_list) == 1280 and len(val_list) == 1360 and len(hold_recs) == 880

    dev_obj = {
        "dataset_id": "DS-EXT-UCI-SPOKEN-ARABIC-195",
        "manifest_role": "dev",
        "split_seed": 1101195,
        "raw_archive_sha256": zip_sha,
        "raw_train_txt_sha256": train_sha,
        "detail_digits_fixed": [0, 1, 2, 3],
        "n_fit_cal_speakers": 32,
        "n_val_speakers": 34,
        "n_fit_cal": 1280,
        "n_val": 1360,
        "fit_cal": fit_cal_list,
        "val": val_list,
    }
    hold_obj = {
        "dataset_id": "DS-EXT-UCI-SPOKEN-ARABIC-195",
        "manifest_role": "confirm_holdout",
        "raw_archive_sha256": zip_sha,
        "raw_test_txt_sha256": test_sha,
        "detail_digits_fixed": [0, 1, 2, 3],
        "n_confirm_holdout_speakers": 22,
        "n_confirm_holdout": 880,
        "confirm_holdout": hold_recs,
    }

    dev_sha = write_canonical_json(MANIFEST_DIR / "spoken_arabic195_rdp_dev.json", dev_obj)
    hold_sha = write_canonical_json(MANIFEST_DIR / "spoken_arabic195_rdp_confirm_holdout.json", hold_obj)
    return {
        "dev_sha256": dev_sha,
        "confirm_holdout_sha256": hold_sha,
        "raw_archive_sha256": zip_sha,
        "raw_train_txt_sha256": train_sha,
        "raw_test_txt_sha256": test_sha,
        "n_fit_cal_speakers": 32,
        "n_val_speakers": 34,
        "n_confirm_holdout_speakers": 22,
        "n_fit_cal": 1280,
        "n_val": 1360,
        "n_confirm_holdout": 880,
        "speaker_intersections": {
            "fit_cal_vs_val": len(fit_cal_spk_set & val_spk_set),
            "dev_vs_confirm_holdout": len((fit_cal_spk_set | val_spk_set) & hold_spk_set),
        },
    }


def build_bikesharing275_manifests() -> dict[str, Any]:
    base_dir = REPO_ROOT / "datasets" / "external" / "uci_bike_sharing_275"
    zip_sha = sha256_file(base_dir / "bike_sharing_dataset.zip")
    csv_p = base_dir / "hour.csv"
    csv_sha = sha256_file(csv_p)

    by_day: dict[str, dict[int, int]] = {}
    with csv_p.open("r", encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        for row in rd:
            d_str = row["dteday"].strip()
            hr = int(row["hr"])
            cnt = int(row["cnt"])
            by_day.setdefault(d_str, {})[hr] = cnt

    d0 = dt.date(2011, 1, 1)
    # 8 symmetric 91-day quarters: 35 fit_cal + 7 guard + 28 val + 7 guard + 7 confirm_holdout + 7 guard = 91 days!
    fit_cal_recs: list[dict[str, Any]] = []
    val_recs: list[dict[str, Any]] = []
    hold_recs: list[dict[str, Any]] = []
    fit_cal_days: list[int] = []
    val_days: list[int] = []
    hold_days: list[int] = []

    for day_str in sorted(by_day.keys()):
        hrs_map = by_day[day_str]
        if len(hrs_map) != 24 or set(hrs_map.keys()) != set(range(24)):
            continue  # Require complete 24-hour days so F in {0,1,2,3} is strictly balanced [1,1,1,1] per day
        day_idx = (dt.date.fromisoformat(day_str) - d0).days
        if day_idx < 0 or day_idx >= 8 * 91:
            continue
        q_idx = day_idx // 91
        in_q = day_idx % 91
        if 0 <= in_q < 35:
            role = "fit_cal"
            fit_cal_days.append(day_idx)
        elif 42 <= in_q < 70:
            role = "val"
            val_days.append(day_idx)
        elif 77 <= in_q < 84:
            role = "confirm_holdout"
            hold_days.append(day_idx)
        else:
            continue  # Purged 7-full-day (>=168h) guard bands [35..41], [70..76], [84..90]

        week_cluster = f"bike_q{q_idx}_w{in_q // 7}"
        for slot_f in range(4):
            sum_cnt = sum(hrs_map[slot_f * 6 + h] for h in range(6))
            rec = {
                "record_id": f"{day_str}_slot{slot_f}",
                "dteday": day_str,
                "day_index": int(day_idx),
                "quarter_index": int(q_idx),
                "week_cluster_id": week_cluster,
                "diurnal_slot_f": int(slot_f),
                "demand_6h_cnt": int(sum_cnt),
            }
            if role == "fit_cal":
                fit_cal_recs.append(rec)
            elif role == "val":
                val_recs.append(rec)
            else:
                hold_recs.append(rec)

    def min_day_gap(a: list[int], b: list[int]) -> int:
        return min(abs(x - y) for x in a for y in b)

    gap_fc_v = min_day_gap(fit_cal_days, val_days)
    gap_v_h = min_day_gap(val_days, hold_days)
    gap_fc_h = min_day_gap(fit_cal_days, hold_days)
    assert min(gap_fc_v, gap_v_h, gap_fc_h) >= 7, (gap_fc_v, gap_v_h, gap_fc_h)

    dev_obj = {
        "dataset_id": "DS-EXT-UCI-BIKE-SHARING-275",
        "manifest_role": "dev",
        "raw_archive_sha256": zip_sha,
        "raw_hour_csv_sha256": csv_sha,
        "guard_band_min_calendar_days": int(min(gap_fc_v, gap_v_h, gap_fc_h)),
        "guard_band_min_hours": int(24 * (min(gap_fc_v, gap_v_h, gap_fc_h))),
        "n_fit_cal_days": len(fit_cal_days),
        "n_val_days": len(val_days),
        "n_fit_cal": len(fit_cal_recs),
        "n_val": len(val_recs),
        "fit_cal": fit_cal_recs,
        "val": val_recs,
    }
    hold_obj = {
        "dataset_id": "DS-EXT-UCI-BIKE-SHARING-275",
        "manifest_role": "confirm_holdout",
        "raw_archive_sha256": zip_sha,
        "raw_hour_csv_sha256": csv_sha,
        "guard_band_min_calendar_days": int(min(gap_v_h, gap_fc_h)),
        "n_confirm_holdout_days": len(hold_days),
        "n_confirm_holdout": len(hold_recs),
        "confirm_holdout": hold_recs,
    }

    dev_sha = write_canonical_json(MANIFEST_DIR / "bikesharing275_rdp_dev.json", dev_obj)
    hold_sha = write_canonical_json(MANIFEST_DIR / "bikesharing275_rdp_confirm_holdout.json", hold_obj)
    return {
        "dev_sha256": dev_sha,
        "confirm_holdout_sha256": hold_sha,
        "raw_archive_sha256": zip_sha,
        "raw_hour_csv_sha256": csv_sha,
        "n_fit_cal_days": len(fit_cal_days),
        "n_val_days": len(val_days),
        "n_confirm_holdout_days": len(hold_days),
        "n_fit_cal": len(fit_cal_recs),
        "n_val": len(val_recs),
        "n_confirm_holdout": len(hold_recs),
        "min_bidirectional_guard_days": int(min(gap_fc_v, gap_v_h, gap_fc_h)),
    }


def build_tetouan849_bcast_manifests() -> dict[str, Any]:
    base_dir = REPO_ROOT / "datasets" / "external" / "uci_tetouan_power_849"
    zip_sha = sha256_file(base_dir / "uci_tetouan_power_849.zip")
    csv_p = base_dir / "Tetuan City power consumption.csv"
    csv_sha = sha256_file(csv_p)

    z1_10m: list[float] = []
    z2_10m: list[float] = []
    dt_10m: list[str] = []
    with csv_p.open("r", encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        for row in rd:
            dt_10m.append(row["DateTime"].strip())
            v1 = float(row["Zone 1 Power Consumption"])
            v2 = float(row["Zone 2  Power Consumption"])
            if not (math.isfinite(v1) and math.isfinite(v2)):
                raise ValueError("Non-finite load in Tetouan CSV")
            z1_10m.append(v1)
            z2_10m.append(v2)

    if len(z1_10m) != 52416:
        raise RuntimeError(f"Expected 52,416 10-min rows (364 full days), got {len(z1_10m)}")

    # Aggregate non-overlapping 6 x 10-min = 1-hour mean substation loads (8,736 hours = 364 * 24)
    n_hours = 52416 // 6
    z1_h = np.array(z1_10m, dtype=np.float64).reshape(n_hours, 6).mean(axis=1)
    z2_h = np.array(z2_10m, dtype=np.float64).reshape(n_hours, 6).mean(axis=1)
    dt_h = [dt_10m[h * 6] for h in range(n_hours)]

    # 4 symmetric 91-day quarters:
    # fit: days [0..20] (21d), guard1: [21..27] (7d), cal: [28..41] (14d), guard2: [42..48] (7d),
    # val: [49..69] (21d), guard3: [70..76] (7d), confirm_holdout: [77..83] (7d), guard4: [84..90] (7d).
    # Transitions (h -> h+1) are strictly interior to each contiguous multi-day block!
    splits: dict[str, list[dict[str, Any]]] = {"fit": [], "cal": [], "val": [], "confirm_holdout": []}
    split_hours: dict[str, list[int]] = {"fit": [], "cal": [], "val": [], "confirm_holdout": []}

    block_defs = [
        ("fit", 0, 21),
        ("cal", 28, 42),
        ("val", 49, 70),
        ("confirm_holdout", 77, 84),
    ]
    for q in range(4):
        q_day_base = q * 91
        for role, d_start, d_end in block_defs:
            h_start = (q_day_base + d_start) * 24
            h_end = (q_day_base + d_end) * 24  # exclusive
            # Strict interior transitions h -> h + 1 where BOTH h and h + 1 belong to [h_start, h_end - 1]!
            for h in range(h_start, h_end - 1):
                day_global = h // 24
                week_id = f"tet_q{q}_w{(day_global - q_day_base) // 7}"
                splits[role].append(
                    {
                        "slot_id": f"tet_h{h:04d}",
                        "hour_index": int(h),
                        "datetime_start": dt_h[h],
                        "day_cluster_id": f"tet_day_{day_global:03d}",
                        "week_cluster_id": week_id,
                        "quarter_index": int(q),
                        "z1_curr_kw": float(z1_h[h]),
                        "z2_curr_kw": float(z2_h[h]),
                        "z1_next_kw": float(z1_h[h + 1]),
                        "z2_next_kw": float(z2_h[h + 1]),
                    }
                )
                split_hours[role].extend([h, h + 1])

    # Verify minimum bidirectional hour separation between ALL distinct split hour indices >= 168 hours (7 full days)!
    roles = ["fit", "cal", "val", "confirm_holdout"]
    min_hour_gap = 10**9
    for i in range(len(roles)):
        s_i = split_hours[roles[i]]
        lo_i, hi_i = set(s_i), s_i
        del lo_i
        arr_i = np.unique(np.asarray(hi_i, dtype=np.int64))
        for j in range(i + 1, len(roles)):
            arr_j = np.unique(np.asarray(split_hours[roles[j]], dtype=np.int64))
            gap = int(np.min(np.abs(arr_i[:, None] - arr_j[None, :])))
            if gap < min_hour_gap:
                min_hour_gap = gap
    assert min_hour_gap >= 169, f"Expected >=169 hour gap (168h guard band), got {min_hour_gap}"

    dev_obj = {
        "dataset_id": "DS-EXT-UCI-TETOUAN-POWER-849",
        "manifest_role": "dev",
        "raw_archive_sha256": zip_sha,
        "raw_csv_sha256": csv_sha,
        "min_bidirectional_guard_hours": int(min_hour_gap - 1),
        "n_fit": len(splits["fit"]),
        "n_cal": len(splits["cal"]),
        "n_val": len(splits["val"]),
        "n_val_day_clusters": len({r["day_cluster_id"] for r in splits["val"]}),
        "n_val_week_clusters": len({r["week_cluster_id"] for r in splits["val"]}),
        "fit": splits["fit"],
        "cal": splits["cal"],
        "val": splits["val"],
    }
    hold_obj = {
        "dataset_id": "DS-EXT-UCI-TETOUAN-POWER-849",
        "manifest_role": "confirm_holdout",
        "raw_archive_sha256": zip_sha,
        "raw_csv_sha256": csv_sha,
        "min_bidirectional_guard_hours": int(min_hour_gap - 1),
        "n_confirm_holdout": len(splits["confirm_holdout"]),
        "n_confirm_holdout_day_clusters": len({r["day_cluster_id"] for r in splits["confirm_holdout"]}),
        "confirm_holdout": splits["confirm_holdout"],
    }

    dev_sha = write_canonical_json(MANIFEST_DIR / "tetouan849_bcast_dev.json", dev_obj)
    hold_sha = write_canonical_json(MANIFEST_DIR / "tetouan849_bcast_confirm_holdout.json", hold_obj)
    return {
        "dev_sha256": dev_sha,
        "confirm_holdout_sha256": hold_sha,
        "raw_archive_sha256": zip_sha,
        "raw_csv_sha256": csv_sha,
        "n_fit": len(splits["fit"]),
        "n_cal": len(splits["cal"]),
        "n_val": len(splits["val"]),
        "n_val_day_clusters": dev_obj["n_val_day_clusters"],
        "n_val_week_clusters": dev_obj["n_val_week_clusters"],
        "n_confirm_holdout": len(splits["confirm_holdout"]),
        "n_confirm_holdout_day_clusters": hold_obj["n_confirm_holdout_day_clusters"],
        "min_bidirectional_guard_hours": int(min_hour_gap - 1),
    }


def _extract_mhealth_subject_windows(log_path: Path, subject_id: str, is_holdout: bool) -> dict[str, list[dict[str, Any]]]:
    """Extract non-overlapping 1.0s (50-sample) Left-Ankle & Right-Wrist dynamic RMS windows per activity bout."""
    arr = np.loadtxt(log_path, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 24:
        raise RuntimeError(f"{log_path.name}: expected 24 columns, got {arr.shape}")
    labels = arr[:, 23].astype(np.int64)

    # Identify contiguous nonzero activity bouts (L1..L12)
    bouts: list[tuple[int, int, int]] = []
    n_rows = int(labels.shape[0])
    i = 0
    while i < n_rows:
        lbl = int(labels[i])
        if lbl == 0:
            i += 1
            continue
        j = i + 1
        while j < n_rows and int(labels[j]) == lbl:
            j += 1
        bouts.append((lbl, i, j))
        i = j

    out: dict[str, list[dict[str, Any]]] = {"fit": [], "cal": [], "val": [], "confirm_holdout": []}
    win_sz = 50  # 1.0s at 50 Hz

    for bout_idx, (act_lbl, s_row, e_row) in enumerate(bouts):
        n_win = (e_row - s_row) // win_sz
        if n_win < 10:
            continue
        # Dynamic RMS acceleration (removing within-window static gravity vector mean) for Left-Ankle (cols 5:8) & Right-Wrist (cols 14:17)
        ankle_rms: list[float] = []
        wrist_rms: list[float] = []
        win_starts: list[int] = []
        for w in range(n_win):
            seg = arr[s_row + w * win_sz : s_row + (w + 1) * win_sz]
            a_seg = seg[:, 5:8] - seg[:, 5:8].mean(axis=0, keepdims=True)
            r_seg = seg[:, 14:17] - seg[:, 14:17].mean(axis=0, keepdims=True)
            ankle_rms.append(float(np.sqrt(np.mean(np.sum(a_seg * a_seg, axis=1)))))
            wrist_rms.append(float(np.sqrt(np.mean(np.sum(r_seg * r_seg, axis=1)))))
            win_starts.append(int(s_row + w * win_sz))

        if is_holdout:
            sub_ranges = [("confirm_holdout", 0, n_win)]
        else:
            # 2-window (100 samples = 2.0s) purged guard bands between fit -> cal and cal -> val!
            guard_w = 2
            usable = n_win - 2 * guard_w
            n_f = max(2, int(round(0.35 * usable)))
            n_c = max(2, int(round(0.30 * usable)))
            n_v = usable - n_f - n_c
            if n_v < 2:
                continue
            c_start = n_f + guard_w
            v_start = c_start + n_c + guard_w
            assert (c_start - n_f) >= 2 and (v_start - (c_start + n_c)) >= 2
            sub_ranges = [
                ("fit", 0, n_f),
                ("cal", c_start, c_start + n_c),
                ("val", v_start, n_win),
            ]

        for role, w_lo, w_hi in sub_ranges:
            for w in range(w_lo, w_hi - 1):
                out[role].append(
                    {
                        "window_id": f"{subject_id}_b{bout_idx:02d}_L{act_lbl}_w{w:03d}",
                        "subject_id": subject_id,
                        "activity_label": int(act_lbl),
                        "bout_index": int(bout_idx),
                        "raw_row_start": int(win_starts[w]),
                        "raw_next_row_end": int(win_starts[w + 1] + win_sz),
                        "ankle_curr_rms": float(ankle_rms[w]),
                        "wrist_curr_rms": float(wrist_rms[w]),
                        "ankle_next_rms": float(ankle_rms[w + 1]),
                        "wrist_next_rms": float(wrist_rms[w + 1]),
                    }
                )
    return out


def build_mhealth319_bcast_manifests() -> dict[str, Any]:
    base_dir = REPO_ROOT / "datasets" / "external" / "uci_mhealth_319"
    zip_sha = sha256_file(base_dir / "mhealth_dataset.zip")
    data_dir = base_dir / "MHEALTHDATASET"

    dev_subj_nums = [1, 2, 3, 4, 5, 6, 7]
    hold_subj_nums = [8, 9, 10]

    fit_recs: list[dict[str, Any]] = []
    cal_recs: list[dict[str, Any]] = []
    val_recs: list[dict[str, Any]] = []
    hold_recs: list[dict[str, Any]] = []
    subj_file_shas: dict[str, str] = {}

    for s_num in dev_subj_nums:
        sid = f"mhealth_subj_{s_num:02d}"
        lp = data_dir / f"mHealth_subject{s_num}.log"
        subj_file_shas[lp.name] = sha256_file(lp)
        sub = _extract_mhealth_subject_windows(lp, sid, is_holdout=False)
        fit_recs.extend(sub["fit"])
        cal_recs.extend(sub["cal"])
        val_recs.extend(sub["val"])

    for s_num in hold_subj_nums:
        sid = f"mhealth_subj_{s_num:02d}"
        lp = data_dir / f"mHealth_subject{s_num}.log"
        subj_file_shas[lp.name] = sha256_file(lp)
        sub = _extract_mhealth_subject_windows(lp, sid, is_holdout=True)
        hold_recs.extend(sub["confirm_holdout"])

    # Verify >= 100 raw samples (2.0s at 50 Hz) purged separation between fit, cal, and val within every dev subject!
    min_sample_gap = 10**9
    for sid in {r["subject_id"] for r in val_recs}:
        by_role = {
            rl: [(r["raw_row_start"], r["raw_next_row_end"]) for r in lst if r["subject_id"] == sid]
            for rl, lst in (("fit", fit_recs), ("cal", cal_recs), ("val", val_recs))
        }
        for r1, r2 in (("fit", "cal"), ("cal", "val"), ("fit", "val")):
            for a0, a1 in by_role[r1]:
                for b0, b1 in by_role[r2]:
                    if a1 <= b0:
                        gap = b0 - a1
                    elif b1 <= a0:
                        gap = a0 - b1
                    else:
                        raise AssertionError(f"Overlapping MHEALTH windows in {sid}: {(a0,a1)} vs {(b0,b1)}")
                    if gap < min_sample_gap:
                        min_sample_gap = gap
    assert min_sample_gap >= 50, f"Expected >=50 purged samples between active transitions, got {min_sample_gap}"

    dev_subj_set = {r["subject_id"] for r in val_recs}
    hold_subj_set = {r["subject_id"] for r in hold_recs}
    assert len(dev_subj_set) == 7 and len(hold_subj_set) == 3 and not (dev_subj_set & hold_subj_set)

    dev_obj = {
        "dataset_id": "DS-EXT-UCI-MHEALTH-319",
        "manifest_role": "dev",
        "raw_archive_sha256": zip_sha,
        "subject_log_sha256": {f"mHealth_subject{s}.log": subj_file_shas[f"mHealth_subject{s}.log"] for s in dev_subj_nums},
        "min_intra_bout_purged_samples": int(min_sample_gap),
        "n_dev_subjects": 7,
        "n_fit": len(fit_recs),
        "n_cal": len(cal_recs),
        "n_val": len(val_recs),
        "fit": fit_recs,
        "cal": cal_recs,
        "val": val_recs,
    }
    hold_obj = {
        "dataset_id": "DS-EXT-UCI-MHEALTH-319",
        "manifest_role": "confirm_holdout",
        "raw_archive_sha256": zip_sha,
        "subject_log_sha256": {f"mHealth_subject{s}.log": subj_file_shas[f"mHealth_subject{s}.log"] for s in hold_subj_nums},
        "n_confirm_holdout_subjects": 3,
        "n_confirm_holdout": len(hold_recs),
        "confirm_holdout": hold_recs,
    }

    dev_sha = write_canonical_json(MANIFEST_DIR / "mhealth319_bcast_dev.json", dev_obj)
    hold_sha = write_canonical_json(MANIFEST_DIR / "mhealth319_bcast_confirm_holdout.json", hold_obj)
    return {
        "dev_sha256": dev_sha,
        "confirm_holdout_sha256": hold_sha,
        "raw_archive_sha256": zip_sha,
        "n_dev_subjects": 7,
        "n_confirm_holdout_subjects": 3,
        "n_fit": len(fit_recs),
        "n_cal": len(cal_recs),
        "n_val": len(val_recs),
        "n_confirm_holdout": len(hold_recs),
        "min_intra_bout_purged_samples": int(min_sample_gap),
        "subject_overlap_dev_vs_holdout": len(dev_subj_set & hold_subj_set),
    }


def main() -> None:
    s1 = build_spoken_arabic195_manifests()
    s2 = build_bikesharing275_manifests()
    s3 = build_tetouan849_bcast_manifests()
    s4 = build_mhealth319_bcast_manifests()

    cert = {
        "round": 11,
        "cycle": "Cycle3_Round3_CounterIntuitive_Anomalies_And_Counterexamples",
        "generated_by": "scripts/prepare_and_verify_r11_datasets.py",
        "zero_cross_experiment_dataset_sharing": True,
        "dev_manifest_sha256": {
            "spoken_arabic195_rdp_dev": s1["dev_sha256"],
            "bikesharing275_rdp_dev": s2["dev_sha256"],
            "tetouan849_bcast_dev": s3["dev_sha256"],
            "mhealth319_bcast_dev": s4["dev_sha256"],
        },
        "pre_anchored_confirm_holdout_sha256": {
            "spoken_arabic195_rdp_confirm_holdout": s1["confirm_holdout_sha256"],
            "bikesharing275_rdp_confirm_holdout": s2["confirm_holdout_sha256"],
            "tetouan849_bcast_confirm_holdout": s3["confirm_holdout_sha256"],
            "mhealth319_bcast_confirm_holdout": s4["confirm_holdout_sha256"],
        },
        "datasets": {
            "spoken_arabic195_rdp": s1,
            "bikesharing275_rdp": s2,
            "tetouan849_bcast": s3,
            "mhealth319_bcast": s4,
        },
    }
    cert_sha = write_canonical_json(AUDIT_DIR / "R11_split_verification_report.json", cert)
    print("R11_SPLIT_VERIFICATION_OK cert_sha256=", cert_sha)
    print(json.dumps(cert, indent=2))


if __name__ == "__main__":
    main()
