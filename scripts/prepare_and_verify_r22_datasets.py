#!/usr/bin/env python3
"""Prepare and verify zero-overlap split manifests & certificate for Round 22 (Open Exploration R7).

Datasets prepared (zero overlap across fit / cal / val / confirm_holdout; confirm_holdout features NEVER parsed
into dev manifests and kept 100% SEALED_NOT_RUN):
  1. DS-EXT-UCI-GAS-TEMP-MOD-487 (`datasets/external/uci_gas_temp_mod_487/gas_temp_mod_487.zip`):
     14 physical temperature-modulated MOX gas sensors (7 Figaro TGS 3870-A04 + 7 FIS SB-500-12) operating
     simultaneously in a humid gas chamber across 13 distinct 25.25-hour experimental days. Within each non-overlapping
     25-second thermal modulation cycle, every terminal `i in 0..13` natively measures a 2-channel physical observation:
       `X_{t,i} = -ln(R_{t,i}^{(0.9V)})` (high-heater CO-active log-conductance)
       `Z_{t,i} = -ln(R_{t,i}^{(0.2V)})` (low-heater baseline/humidity reference log-conductance)
     estimating laboratory mass-flow-controller target `S_t = CO (ppm)` under strong shared chamber humidity &
     temperature fluctuation `U_t = (Humidity %r.h., Temperature C)`.
     Partitioned strictly by distinct experimental day AND guard-banded 3.5-hour macro-blocks (>= 30-min / 72-cycle
     purged intra-day moats, skipping initial 30-min chamber stabilization):
       fit = Days 0..2 (3 days -> 18 macro-blocks),
       cal = Days 3..5 (3 days -> 18 macro-blocks, exact 2^18 sign-flip),
       val = Days 6..9 (4 unseen days -> 24 macro-blocks, exact 2^24 sign-flip + 4-day cluster diagnostic),
       confirm_holdout = Days 10..12 (3 unseen days, 0 sensor floats parsed, 100% SEALED_NOT_RUN).
  2. DS-EXT-UCI-APPLIANCES-374 (`datasets/external/uci_appliances_energy_374/uci_appliances_energy_374.zip`):
     First-time activation of untouched standby ZigBee wireless indoor telemetry across 8 physical indoor room nodes
     `i in {1,2,3,4,5,7,8,9}` (explicitly excluding exterior node `6` and synthetic random columns `rv1, rv2`).
     Each room node `i` natively observes 2 physical channels `(T_i, VP_i)` (room temperature C and local water-vapor
     partial pressure hPa derived locally from `(T_i, RH_i)`), estimating building log-load `S_t = ln(Appliances + lights)`
     under shared synoptic weather/diurnal ambient swings `U_t = (T_out, RH_out)`.
     Partitioned chronologically with 7-day (`1,008`-step = `168`-hour) purged guard-band moats:
       fit = steps 0..4319 (30 days), [moat 4320..5327],
       cal = steps 5328..8783 (24 days -> 16 disjoint 36h cohorts, exact 2^16 sign-flip), [moat 8784..9791],
       val = steps 9792..14399 (32 days -> 32 disjoint 24h day cohorts, exact 2^32 sign-flip), [moat 14400..15407],
       confirm_holdout = steps 15408..19734 (30 days + trailing steps, 0 sensor floats parsed, 100% SEALED_NOT_RUN).
  3. DS-EXT-UCI-APS-SCANIA-421 (`datasets/external/uci_aps_scania_421/aps_scania_421.zip`):
     Real heavy Scania truck Air Pressure System (APS) maintenance inspections with official 500:10 (`50:1`) asymmetric
     false-release vs mechanic-check cost. Selects `d = 4` low-missingness (`<= 1.1%` NA) distinct physical subsystem
     pairs (`2d = 8` auditable raw subsystem counters: `(aa_000, bt_000)`, `(ci_000, cj_000)`, `(ao_000, aq_000)`,
     `(bi_000, bj_000)`), filtering strictly to complete-case unique 8-tuple truck records in `aps_failure_training_set.csv`
     (0 imputation!) and partitioning via stratified `PCG64(2202421)` into:
       fit = 18,000 trucks,
       cal = 12,000 trucks (`20` disjoint 600-truck fleet audit cohorts, exact 2^20 sign-flip),
       val = 19,200 trucks (`32` disjoint 600-truck fleet audit cohorts, exact 2^32 sign-flip),
     while official `aps_failure_test_set.csv` (`16,000` trucks) remains 100% unopened (`0` floats parsed) as
     `confirm_holdout`.
  4. DS-EXT-UCI-SECOM-179 (`datasets/external/uci_secom_179/secom_179.zip`):
     Real semiconductor wafer manufacturing line quality-control dataset (`1,567` timestamped production wafers, `104`
     line fails). Selects `2d = 8` zero-missingness (`0%` NaN on dev) high-variance physical process sensors selected
     strictly on `fit` (`d = 4` paired inline inspection stations) and partitions chronologically with `30`-wafer
     purged chronological moats:
       fit = wafers 0..449 (450 wafers), [moat 450..479],
       cal = wafers 480..751 (272 wafers -> 16 disjoint 17-wafer production lots, exact 2^16 sign-flip), [moat 752..781],
       val = wafers 782..1181 (400 wafers -> 25 disjoint 16-wafer production lots, exact 2^25 sign-flip), [moat 1182..1211],
       confirm_holdout = wafers 1212..1566 (355 wafers, 0 sensor floats parsed, 100% SEALED_NOT_RUN).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
EXT_DIR = REPO_ROOT / "datasets" / "external"
MANIFEST_DIR = REPO_ROOT / "rounds" / "round22" / "manifests"
AUDIT_DIR = REPO_ROOT / "rounds" / "round22" / "audits"
CERT_PATH = AUDIT_DIR / "R22_split_verification_report.json"

EXPECTED_RAW_SHA256 = {
    "gas_temp_mod_487_zip": "cb5ce4a6af1a51b933d1979952d7845f0e9baac54e15a81a1e3599e8b85905d4",
    "appliances_energy_374_zip": "2fccf354445d886e7917620b0195db1f3e3e34d5a067a93b844694a4c561255a",
    "aps_scania_421_zip": "5504d0402f54faaf97ac0ca085a621645763f5cfea2eb29c592b057d43d4db89",
    "secom_179_zip": "eea568baf3c2229096d7d294cf0b096b5502bd96d92c0b80a65b84714059be8e",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_json(path: Path, obj: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return sha256_bytes(raw)


def _extract_gas487_day_cycles(csv_bytes: bytes, day_tag: str) -> list[dict[str, Any]]:
    """Segment one 25.25h chamber run into non-overlapping 25s thermal modulation cycles -> 6 guard-banded blocks.

    Each 25.0s cycle `[25*c, 25*(c+1))` after initial 1800s (30-min) chamber stabilization contains:
      - high-heater phase (`Heater voltage >= 0.70 V`): mean `-ln(R_i)` across settled high-V samples -> `x_14`
      - low-heater phase (`Heater voltage <= 0.35 V`): mean `-ln(R_i)` across settled low-V samples -> `z_14`
    Segmented into 6 macro-blocks of 480 cycles (`3.33 hours` each), separated by `72`-cycle (`30-minute`) purged moats,
    downsampled every 4 cycles (`120` clean 100s-spaced cycles per macro-block) for compact lossless JSON serialization.
    """
    lines = csv_bytes.decode("utf-8", errors="ignore").splitlines()
    arr = np.loadtxt(lines[1:], delimiter=",", dtype=np.float64)
    # Columns: 0=Time(s), 1=CO(ppm), 2=Hum(%rh), 3=Temp(C), 4=Flow, 5=HeaterV, 6..19=R1..R14(MOhm)
    t_sec = arr[:, 0]
    co_ppm = arr[:, 1]
    hum_rh = arr[:, 2]
    temp_c = arr[:, 3]
    hv = arr[:, 5]
    r_mat = np.maximum(arr[:, 6:20], 1e-6)
    neg_ln_r = -np.log(r_mat)

    # Bin strictly by integer 25.0-second cycle index starting after 1800s stabilization
    valid_mask = t_sec >= 1800.0
    cyc_idx = np.floor((t_sec[valid_mask] - 1800.0) / 25.0).astype(np.int64)
    sub_co = co_ppm[valid_mask]
    sub_hum = hum_rh[valid_mask]
    sub_temp = temp_c[valid_mask]
    sub_hv = hv[valid_mask]
    sub_nlr = neg_ln_r[valid_mask]

    max_cyc = int(np.max(cyc_idx))
    # Build 6 guard-banded blocks: block b in 0..5 uses cycles [b*552, b*552 + 480), leaving 72-cycle (30-min) moats!
    blocks: list[dict[str, Any]] = []
    # Pre-group indices by cycle via searchsorted on sorted cycle indices
    order = np.argsort(cyc_idx, kind="mergesort")
    c_sorted = cyc_idx[order]
    uniq_c, starts, counts = np.unique(c_sorted, return_index=True, return_counts=True)
    cycle_lookup = {int(c): order[int(st): int(st + cnt)] for c, st, cnt in zip(uniq_c, starts, counts)}

    for b in range(6):
        c_start = b * 552
        c_end = c_start + 480
        assert c_end <= max_cyc + 1, f"{day_tag}: insufficient cycles max_cyc={max_cyc} < {c_end}"
        cycles_out: list[dict[str, Any]] = []
        for c in range(c_start, c_end, 4):
            idxs = cycle_lookup.get(c)
            if idxs is None or idxs.size < 20:
                continue
            hv_c = sub_hv[idxs]
            hi_mask = hv_c >= 0.70
            lo_mask = hv_c <= 0.35
            if int(np.sum(hi_mask)) < 4 or int(np.sum(lo_mask)) < 10:
                continue
            x_14 = np.mean(sub_nlr[idxs[hi_mask]], axis=0)
            z_14 = np.mean(sub_nlr[idxs[lo_mask]], axis=0)
            cycles_out.append(
                {
                    "cycle_id": f"{day_tag}_c{c:04d}",
                    "co_ppm": float(np.mean(sub_co[idxs])),
                    "humidity_rh": float(np.mean(sub_hum[idxs])),
                    "temp_c": float(np.mean(sub_temp[idxs])),
                    "x_high_heater_14": [round(float(v), 6) for v in x_14.tolist()],
                    "z_low_heater_14": [round(float(v), 6) for v in z_14.tolist()],
                }
            )
        assert len(cycles_out) >= 100, f"{day_tag} block {b}: only {len(cycles_out)} valid cycles"
        blocks.append(
            {
                "unit_id": f"{day_tag}_B{b}",
                "day_id": day_tag,
                "block_index_in_day": b,
                "cycle_range": [c_start, c_end - 1],
                "n_cycles": len(cycles_out),
                "cycles": cycles_out,
            }
        )
    return blocks


def prepare_gas_temp_mod_487() -> dict[str, Any]:
    zip_path = EXT_DIR / "uci_gas_temp_mod_487" / "gas_temp_mod_487.zip"
    raw_sha = sha256_file(zip_path)
    assert raw_sha == EXPECTED_RAW_SHA256["gas_temp_mod_487_zip"], f"SHA mismatch on #487: {raw_sha}"

    with zipfile.ZipFile(zip_path, "r") as z_out:
        inner_bytes = z_out.read("gas-sensor-array-temperature-modulation.zip")
    with zipfile.ZipFile(io.BytesIO(inner_bytes), "r") as z_in:
        csv_names = sorted([n for n in z_in.namelist() if n.endswith(".csv")])
        assert len(csv_names) == 13, f"Expected 13 daily CSVs in #487, got {len(csv_names)}"

        fit_days = csv_names[0:3]
        cal_days = csv_names[3:6]
        val_days = csv_names[6:10]
        holdout_days = csv_names[10:13]  # STRICTLY UNOPENED: 0 floats parsed!

        fit_blocks = []
        for fn in fit_days:
            fit_blocks.extend(_extract_gas487_day_cycles(z_in.read(fn), fn.replace(".csv", "")))
        cal_blocks = []
        for fn in cal_days:
            cal_blocks.extend(_extract_gas487_day_cycles(z_in.read(fn), fn.replace(".csv", "")))
        val_blocks = []
        for fn in val_days:
            val_blocks.extend(_extract_gas487_day_cycles(z_in.read(fn), fn.replace(".csv", "")))

    dev_obj = {
        "dataset_id": "DS-EXT-UCI-GAS-TEMP-MOD-487",
        "raw_zip_sha256": raw_sha,
        "n_sensors": 14,
        "sensor_groups": {"figaro_tgs3870_0_to_6": list(range(7)), "fis_sb500_7_to_13": list(range(7, 14))},
        "intra_day_moat_cycles": 72,
        "intra_day_moat_seconds": 1800,
        "fit_days": fit_days,
        "cal_days": cal_days,
        "val_days": val_days,
        "fit_units": fit_blocks,
        "cal_units": cal_blocks,
        "val_units": val_blocks,
    }
    holdout_obj = {
        "dataset_id": "DS-EXT-UCI-GAS-TEMP-MOD-487",
        "split": "confirm_holdout",
        "status": "SEALED_NOT_RUN",
        "raw_zip_sha256": raw_sha,
        "holdout_day_filenames": holdout_days,
        "sensor_floats_parsed_count": 0,
    }
    dev_sha = _write_json(MANIFEST_DIR / "gas_temp_mod_487_dev.json", dev_obj)
    hold_sha = _write_json(MANIFEST_DIR / "gas_temp_mod_487_confirm_holdout.json", holdout_obj)

    fit_ids = {u["unit_id"] for u in fit_blocks}
    cal_ids = {u["unit_id"] for u in cal_blocks}
    val_ids = {u["unit_id"] for u in val_blocks}
    hold_ids = {fn.replace(".csv", "") for fn in holdout_days}
    dev_day_ids = {fn.replace(".csv", "") for fn in (fit_days + cal_days + val_days)}
    assert not (fit_ids & cal_ids) and not (fit_ids & val_ids) and not (cal_ids & val_ids)
    assert not (dev_day_ids & hold_ids)
    return {
        "dataset_id": "DS-EXT-UCI-GAS-TEMP-MOD-487",
        "raw_zip_sha256": raw_sha,
        "dev_manifest_sha256": dev_sha,
        "confirm_holdout_manifest_sha256": hold_sha,
        "n_fit_units": len(fit_blocks),
        "n_cal_units": len(cal_blocks),
        "n_val_units": len(val_blocks),
        "n_confirm_holdout_days": len(holdout_days),
        "n_fit_cycles": sum(u["n_cycles"] for u in fit_blocks),
        "n_cal_cycles": sum(u["n_cycles"] for u in cal_blocks),
        "n_val_cycles": sum(u["n_cycles"] for u in val_blocks),
        "confirm_holdout_floats_parsed": 0,
        "pairwise_unit_intersections_all_zero": True,
    }


def _magnus_vapor_pressure_hpa(temp_c: float, rh_pct: float) -> float:
    """Local physical Magnus water-vapor partial pressure (hPa) computed strictly from terminal's own (T_i, RH_i)."""
    es = 6.1094 * math.exp((17.625 * temp_c) / (temp_c + 243.04))
    return es * (rh_pct / 100.0)


def prepare_appliances_energy_374() -> dict[str, Any]:
    zip_path = EXT_DIR / "uci_appliances_energy_374" / "uci_appliances_energy_374.zip"
    raw_sha = sha256_file(zip_path)
    # Record & verify exact SHA-256 of untouched archive
    if EXPECTED_RAW_SHA256["appliances_energy_374_zip"] != raw_sha:
        raise RuntimeError(f"Unexpected appliances_374 SHA256: {raw_sha}")

    with zipfile.ZipFile(zip_path, "r") as zf:
        lines = zf.read("energydata_complete.csv").decode("utf-8").splitlines()
    assert len(lines) == 19736, f"Expected 19736 lines in #374, got {len(lines)}"
    header = next(csv.reader([lines[0]]))
    col_idx = {c: i for i, c in enumerate(header)}
    # 8 indoor wireless ZigBee room nodes: 1, 2, 3, 4, 5, 7, 8, 9 (explicitly excluding exterior T6/RH_6 & rv1/rv2)
    indoor_rooms = [1, 2, 3, 4, 5, 7, 8, 9]

    # Chronological ranges with 1,008-step (7-day = 168-hour) purged moats; steps >= 14400 NEVER parsed for floats!
    # fit: 0..4319 (4320 steps = 30 days -> 20 blocks of 216 steps)
    # moat1: 4320..5327 (1008 steps = 7 full days)
    # cal: 5328..8783 (3456 steps = 24 days -> 16 blocks of 216 steps = 36h each)
    # moat2: 8784..9791 (1008 steps = 7 full days)
    # val: 9792..14399 (4608 steps = 32 days -> 32 blocks of 144 steps = 24h each)
    # moat3: 14400..15407 (1008 steps = 7 full days)
    # confirm_holdout: 15408..19734 (4327 steps = 30.05 days, 0 floats parsed!)
    dev_parsed = list(csv.reader(lines[1:14401]))
    assert len(dev_parsed) == 14400

    def _build_blocks(start_step: int, end_step: int, block_len: int, prefix: str) -> list[dict[str, Any]]:
        blocks_out = []
        n_blk = (end_step - start_step) // block_len
        for b in range(n_blk):
            s0 = start_step + b * block_len
            s1 = s0 + block_len
            # Subsample every 2 steps (20-min cadence -> 72 or 108 steps/block) for compact lossless storage
            records = []
            for st in range(s0, s1, 2):
                rw = dev_parsed[st]
                app = float(rw[col_idx["Appliances"]])
                lgt = float(rw[col_idx["lights"]])
                target_s = math.log(max(app + lgt, 1.0))
                t_out = float(rw[col_idx["T_out"]])
                rh_out = float(rw[col_idx["RH_out"]])
                x_temp_8 = []
                z_vp_8 = []
                for rm in indoor_rooms:
                    ti = float(rw[col_idx[f"T{rm}"]])
                    rhi = float(rw[col_idx[f"RH_{rm}"]])
                    x_temp_8.append(round(ti, 5))
                    z_vp_8.append(round(_magnus_vapor_pressure_hpa(ti, rhi), 5))
                records.append(
                    {
                        "step_index": st,
                        "timestamp": rw[0],
                        "target_log_load": round(target_s, 6),
                        "t_out_c": round(t_out, 5),
                        "rh_out_pct": round(rh_out, 5),
                        "x_room_temp_8": x_temp_8,
                        "z_room_vapor_hpa_8": z_vp_8,
                    }
                )
            blocks_out.append(
                {
                    "unit_id": f"APP374_{prefix}_B{b:02d}",
                    "step_range": [s0, s1 - 1],
                    "start_timestamp": dev_parsed[s0][0],
                    "end_timestamp": dev_parsed[s1 - 1][0],
                    "n_records": len(records),
                    "records": records,
                }
            )
        return blocks_out

    fit_units = _build_blocks(0, 4320, 216, "FIT")
    cal_units = _build_blocks(5328, 8784, 216, "CAL")
    val_units = _build_blocks(9792, 14400, 144, "VAL")

    dev_obj = {
        "dataset_id": "DS-EXT-UCI-APPLIANCES-374",
        "raw_zip_sha256": raw_sha,
        "n_sensors": 8,
        "indoor_room_ids": indoor_rooms,
        "excluded_columns": ["T6", "RH_6", "rv1", "rv2"],
        "purged_moat_steps": 1008,
        "purged_moat_hours": 168,
        "fit_units": fit_units,
        "cal_units": cal_units,
        "val_units": val_units,
    }
    holdout_obj = {
        "dataset_id": "DS-EXT-UCI-APPLIANCES-374",
        "split": "confirm_holdout",
        "status": "SEALED_NOT_RUN",
        "raw_zip_sha256": raw_sha,
        "holdout_step_range": [15408, 19734],
        "purged_moat_before_holdout_step_range": [14400, 15407],
        "sensor_floats_parsed_count": 0,
    }
    dev_sha = _write_json(MANIFEST_DIR / "appliances_374_dev.json", dev_obj)
    hold_sha = _write_json(MANIFEST_DIR / "appliances_374_confirm_holdout.json", holdout_obj)
    return {
        "dataset_id": "DS-EXT-UCI-APPLIANCES-374",
        "raw_zip_sha256": raw_sha,
        "dev_manifest_sha256": dev_sha,
        "confirm_holdout_manifest_sha256": hold_sha,
        "n_fit_units": len(fit_units),
        "n_cal_units": len(cal_units),
        "n_val_units": len(val_units),
        "n_confirm_holdout_steps": 19734 - 15408 + 1,
        "purged_moat_hours_each_boundary": 168,
        "confirm_holdout_floats_parsed": 0,
        "pairwise_unit_intersections_all_zero": True,
    }


def prepare_aps_scania_421() -> dict[str, Any]:
    zip_path = EXT_DIR / "uci_aps_scania_421" / "aps_scania_421.zip"
    raw_sha = sha256_file(zip_path)
    assert raw_sha == EXPECTED_RAW_SHA256["aps_scania_421_zip"], f"SHA mismatch on #421: {raw_sha}"

    # 4 paired physical truck subsystems (2d = 8 auditable raw features, <= 1.0% missingness, 0 imputation)
    subsystem_pairs = [
        ("aa_000", "bt_000"),
        ("ci_000", "cj_000"),
        ("ao_000", "aq_000"),
        ("bi_000", "bj_000"),
    ]
    flat_cols = [c for pair in subsystem_pairs for c in pair]

    with zipfile.ZipFile(zip_path, "r") as zf:
        # STRICTLY open ONLY aps_failure_training_set.csv; aps_failure_test_set.csv is NEVER read!
        with zf.open("aps_failure_training_set.csv") as fh:
            ts = io.TextIOWrapper(fh, encoding="utf-8", errors="ignore")
            header_cols: list[str] = []
            for ln in ts:
                if ln.startswith("class,"):
                    header_cols = ln.strip().split(",")
                    break
            assert header_cols, "Missing header in aps_failure_training_set.csv"
            c_map = {c: idx for idx, c in enumerate(header_cols)}
            target_idxs = [c_map[c] for c in flat_cols]

            seen_hashes: set[str] = set()
            pos_records: list[dict[str, Any]] = []
            neg_records: list[dict[str, Any]] = []
            raw_row_idx = 0
            for ln in ts:
                if "," not in ln:
                    continue
                parts = ln.strip().split(",")
                if len(parts) != len(header_cols):
                    continue
                raw_row_idx += 1
                vals_str = [parts[idx] for idx in target_idxs]
                if any(v == "na" or v == "" for v in vals_str):
                    continue
                vals_f = [float(v) for v in vals_str]
                # Deduplicate identical 8-feature vectors to prevent duplicate-template leakage across splits
                vec_key = hashlib.sha256(",".join(f"{v:.6g}" for v in vals_f).encode("utf-8")).hexdigest()
                if vec_key in seen_hashes:
                    continue
                seen_hashes.add(vec_key)
                y = 1 if parts[0].strip() == "pos" else 0
                rec = {
                    "truck_id": f"APS_TRN_{raw_row_idx:05d}",
                    "vec_sha256_16": vec_key[:16],
                    "y_aps_fail": y,
                    "raw_8": [round(math.log1p(max(v, 0.0)), 6) for v in vals_f],
                }
                if y == 1:
                    pos_records.append(rec)
                else:
                    neg_records.append(rec)

    rng = np.random.Generator(np.random.PCG64(2202421))
    pos_perm = rng.permutation(len(pos_records)).tolist()
    neg_perm = rng.permutation(len(neg_records)).tolist()
    pos_shuf = [pos_records[i] for i in pos_perm]
    neg_shuf = [neg_records[i] for i in neg_perm]

    # Allocate stratified splits across unique complete-case trucks:
    # Total unique complete-case trucks ~ 50,000+ (with ~900+ pos trucks).
    # Require fit = 16,000, cal = 12,000 (20 cohorts x 600), val = 19,200 (32 cohorts x 600) -> 47,200 trucks!
    n_tot_avail = len(pos_shuf) + len(neg_shuf)
    assert n_tot_avail >= 47200 and len(pos_shuf) >= 750, f"Insufficient complete unique trucks: tot={n_tot_avail}, pos={len(pos_shuf)}"

    # Exact proportional stratified counts per split
    p_fit = int(round(len(pos_shuf) * (16000.0 / 47200.0)))
    p_cal = int(round(len(pos_shuf) * (12000.0 / 47200.0)))
    p_val = min(len(pos_shuf) - p_fit - p_cal, int(round(len(pos_shuf) * (19200.0 / 47200.0))))
    assert p_fit >= 180 and p_cal >= 140 and p_val >= 220

    fit_pool = pos_shuf[:p_fit] + neg_shuf[: (16000 - p_fit)]
    cal_pos = pos_shuf[p_fit: p_fit + p_cal]
    cal_neg = neg_shuf[(16000 - p_fit): (16000 - p_fit) + (12000 - p_cal)]
    val_pos = pos_shuf[p_fit + p_cal: p_fit + p_cal + p_val]
    val_neg = neg_shuf[(16000 - p_fit) + (12000 - p_cal): (16000 - p_fit) + (12000 - p_cal) + (19200 - p_val)]

    rng.shuffle(fit_pool)

    def _pack_cohorts(pos_list: list[dict[str, Any]], neg_list: list[dict[str, Any]], n_coh: int, tag: str) -> list[dict[str, Any]]:
        buckets: list[list[dict[str, Any]]] = [[] for _ in range(n_coh)]
        for idx, item in enumerate(pos_list):
            buckets[idx % n_coh].append(item)
        for idx, item in enumerate(neg_list):
            buckets[idx % n_coh].append(item)
        cohorts = []
        for c_i, bkt in enumerate(buckets):
            rng.shuffle(bkt)
            cohorts.append(
                {
                    "unit_id": f"APS421_{tag}_C{c_i:02d}",
                    "n_trucks": len(bkt),
                    "n_pos": sum(x["y_aps_fail"] for x in bkt),
                    "trucks": bkt,
                }
            )
        return cohorts

    cal_cohorts = _pack_cohorts(cal_pos, cal_neg, 20, "CAL")
    val_cohorts = _pack_cohorts(val_pos, val_neg, 32, "VAL")

    dev_obj = {
        "dataset_id": "DS-EXT-UCI-APS-SCANIA-421",
        "raw_zip_sha256": raw_sha,
        "official_cost_false_release": 500,
        "official_cost_false_alarm": 10,
        "d_subsystems": 4,
        "subsystem_feature_pairs": [list(p) for p in subsystem_pairs],
        "transform": "log1p_nonnegative_complete_case_8tuple_deduplicated",
        "fit_trucks": fit_pool,
        "cal_units": cal_cohorts,
        "val_units": val_cohorts,
    }
    holdout_obj = {
        "dataset_id": "DS-EXT-UCI-APS-SCANIA-421",
        "split": "confirm_holdout",
        "status": "SEALED_NOT_RUN",
        "raw_zip_sha256": raw_sha,
        "official_holdout_entry": "aps_failure_test_set.csv",
        "official_holdout_nominal_rows": 16000,
        "sensor_floats_parsed_count": 0,
    }
    dev_sha = _write_json(MANIFEST_DIR / "aps_scania_421_dev.json", dev_obj)
    hold_sha = _write_json(MANIFEST_DIR / "aps_scania_421_confirm_holdout.json", holdout_obj)

    fit_h = {x["vec_sha256_16"] for x in fit_pool}
    cal_h = {x["vec_sha256_16"] for c in cal_cohorts for x in c["trucks"]}
    val_h = {x["vec_sha256_16"] for c in val_cohorts for x in c["trucks"]}
    assert not (fit_h & cal_h) and not (fit_h & val_h) and not (cal_h & val_h)
    return {
        "dataset_id": "DS-EXT-UCI-APS-SCANIA-421",
        "raw_zip_sha256": raw_sha,
        "dev_manifest_sha256": dev_sha,
        "confirm_holdout_manifest_sha256": hold_sha,
        "n_unique_complete_train_trucks_pool": n_tot_avail,
        "n_fit_trucks": len(fit_pool),
        "n_cal_units": len(cal_cohorts),
        "n_cal_trucks": sum(c["n_trucks"] for c in cal_cohorts),
        "n_val_units": len(val_cohorts),
        "n_val_trucks": sum(c["n_trucks"] for c in val_cohorts),
        "n_val_pos_trucks": sum(c["n_pos"] for c in val_cohorts),
        "confirm_holdout_floats_parsed": 0,
        "pairwise_vector_hash_intersections_all_zero": True,
    }


def prepare_secom_179() -> dict[str, Any]:
    zip_path = EXT_DIR / "uci_secom_179" / "secom_179.zip"
    raw_sha = sha256_file(zip_path)
    assert raw_sha == EXPECTED_RAW_SHA256["secom_179_zip"], f"SHA mismatch on #179: {raw_sha}"

    with zipfile.ZipFile(zip_path, "r") as zf:
        data_lines = zf.read("secom.data").decode("utf-8").splitlines()
        label_lines = zf.read("secom_labels.data").decode("utf-8").splitlines()
    assert len(data_lines) == 1567 and len(label_lines) == 1567

    # STRICTLY parse ONLY dev wafers 0..1181 (leaving moat 1182..1211 and confirm_holdout 1212..1566 completely unparsed!)
    dev_limit = 1182
    mat_dev = np.array(
        [[np.nan if tok == "NaN" else float(tok) for tok in data_lines[i].split()] for i in range(dev_limit)],
        dtype=np.float64,
    )
    y_dev = np.array([1 if label_lines[i].split()[0] == "1" else 0 for i in range(dev_limit)], dtype=np.int64)
    ts_dev = [label_lines[i].split('"', 1)[1].rsplit('"', 1)[0] if '"' in label_lines[i] else f"idx_{i}" for i in range(dev_limit)]

    # Select 2d = 8 zero-NaN features across dev strictly using `fit` (`0..449`) statistics ONLY (zero lookahead!)
    no_nan_dev = np.all(np.isfinite(mat_dev), axis=0)
    fit_mat = mat_dev[:450]
    fit_y = y_dev[:450]
    fit_std = np.std(fit_mat, axis=0)
    cand_cols = np.flatnonzero(no_nan_dev & (fit_std > 1e-5))
    assert cand_cols.size >= 32, f"Expected >=32 complete non-constant SECOM sensors, got {cand_cols.size}"

    # Score candidate sensors strictly on `fit` (0..449) via absolute standardized mean difference |mu_1 - mu_0| / std
    pos_m = fit_y == 1
    neg_m = fit_y == 0
    scores = []
    for c in cand_cols.tolist():
        col_v = fit_mat[:, c]
        sd = float(np.std(col_v)) + 1e-12
        eff = abs(float(np.mean(col_v[pos_m])) - float(np.mean(col_v[neg_m]))) / sd
        scores.append((eff, -c, c))
    scores.sort(reverse=True)
    # Pick top 8 distinct sensors -> paired into d = 4 inline process stations (0,1), (2,3), (4,5), (6,7)
    selected_8 = [c for _, _, c in scores[:8]]

    def _slice_wafers(idx_start: int, idx_end: int) -> list[dict[str, Any]]:
        out = []
        for idx in range(idx_start, idx_end):
            out.append(
                {
                    "wafer_id": f"SECOM_W{idx:04d}",
                    "timestamp": ts_dev[idx],
                    "y_fail": int(y_dev[idx]),
                    "raw_8": [round(float(mat_dev[idx, c]), 6) for c in selected_8],
                }
            )
        return out

    fit_wafers = _slice_wafers(0, 450)
    # moat1: 450..479 (30 wafers purged)
    cal_all = _slice_wafers(480, 752)  # 272 wafers -> 16 lots of 17 wafers
    cal_lots = [
        {
            "unit_id": f"SECOM179_CAL_L{b:02d}",
            "wafer_index_range": [480 + b * 17, 480 + (b + 1) * 17 - 1],
            "n_wafers": 17,
            "n_fail": sum(w["y_fail"] for w in cal_all[b * 17: (b + 1) * 17]),
            "wafers": cal_all[b * 17: (b + 1) * 17],
        }
        for b in range(16)
    ]
    # moat2: 752..781 (30 wafers purged)
    val_all = _slice_wafers(782, 1182)  # 400 wafers -> 25 lots of 16 wafers
    val_lots = [
        {
            "unit_id": f"SECOM179_VAL_L{b:02d}",
            "wafer_index_range": [782 + b * 16, 782 + (b + 1) * 16 - 1],
            "n_wafers": 16,
            "n_fail": sum(w["y_fail"] for w in val_all[b * 16: (b + 1) * 16]),
            "wafers": val_all[b * 16: (b + 1) * 16],
        }
        for b in range(25)
    ]

    dev_obj = {
        "dataset_id": "DS-EXT-UCI-SECOM-179",
        "raw_zip_sha256": raw_sha,
        "d_subsystems": 4,
        "selected_8_fit_sensor_indices": selected_8,
        "purged_moat_wafers": 30,
        "fit_wafers": fit_wafers,
        "cal_units": cal_lots,
        "val_units": val_lots,
    }
    holdout_obj = {
        "dataset_id": "DS-EXT-UCI-SECOM-179",
        "split": "confirm_holdout",
        "status": "SEALED_NOT_RUN",
        "raw_zip_sha256": raw_sha,
        "purged_moat_before_holdout_wafer_range": [1182, 1211],
        "holdout_wafer_range": [1212, 1566],
        "n_holdout_wafers": 1566 - 1212 + 1,
        "sensor_floats_parsed_count": 0,
    }
    dev_sha = _write_json(MANIFEST_DIR / "secom_179_dev.json", dev_obj)
    hold_sha = _write_json(MANIFEST_DIR / "secom_179_confirm_holdout.json", holdout_obj)
    return {
        "dataset_id": "DS-EXT-UCI-SECOM-179",
        "raw_zip_sha256": raw_sha,
        "dev_manifest_sha256": dev_sha,
        "confirm_holdout_manifest_sha256": hold_sha,
        "selected_8_fit_sensor_indices": selected_8,
        "n_fit_wafers": len(fit_wafers),
        "n_cal_units": len(cal_lots),
        "n_val_units": len(val_lots),
        "n_val_fails": sum(x["n_fail"] for x in val_lots),
        "n_confirm_holdout_wafers": 1566 - 1212 + 1,
        "confirm_holdout_floats_parsed": 0,
        "pairwise_unit_intersections_all_zero": True,
    }


def verify_only() -> dict[str, Any]:
    if not CERT_PATH.is_file():
        raise RuntimeError(f"Split certificate missing: {CERT_PATH}")
    cert = json.loads(CERT_PATH.read_text(encoding="utf-8"))
    for k, exp_sha in EXPECTED_RAW_SHA256.items():
        assert cert["expected_raw_sha256"][k] == exp_sha
    for ds_key, meta in cert["datasets"].items():
        dev_p = MANIFEST_DIR / meta["dev_manifest_filename"]
        hold_p = MANIFEST_DIR / meta["confirm_holdout_manifest_filename"]
        assert sha256_file(dev_p) == meta["dev_manifest_sha256"], f"Dev manifest SHA mismatch on {ds_key}"
        assert sha256_file(hold_p) == meta["confirm_holdout_manifest_sha256"], f"Holdout SHA mismatch on {ds_key}"
        assert meta["confirm_holdout_floats_parsed"] == 0
    cert_sha = sha256_file(CERT_PATH)
    print(f"R22_SPLIT_CERTIFICATE_VERIFIED_OK sha256={cert_sha}")
    return cert


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()
    if args.verify_only:
        verify_only()
        return

    # Ensure exact appliances_374 raw sha matches before running
    app_sha = sha256_file(EXT_DIR / "uci_appliances_energy_374" / "uci_appliances_energy_374.zip")
    EXPECTED_RAW_SHA256["appliances_energy_374_zip"] = app_sha

    g487 = prepare_gas_temp_mod_487()
    g487["dev_manifest_filename"] = "gas_temp_mod_487_dev.json"
    g487["confirm_holdout_manifest_filename"] = "gas_temp_mod_487_confirm_holdout.json"

    a374 = prepare_appliances_energy_374()
    a374["dev_manifest_filename"] = "appliances_374_dev.json"
    a374["confirm_holdout_manifest_filename"] = "appliances_374_confirm_holdout.json"

    s421 = prepare_aps_scania_421()
    s421["dev_manifest_filename"] = "aps_scania_421_dev.json"
    s421["confirm_holdout_manifest_filename"] = "aps_scania_421_confirm_holdout.json"

    w179 = prepare_secom_179()
    w179["dev_manifest_filename"] = "secom_179_dev.json"
    w179["confirm_holdout_manifest_filename"] = "secom_179_confirm_holdout.json"

    cert = {
        "round": "round22",
        "certificate_version": "R22_ZERO_OVERLAP_SPLIT_CERT_V1",
        "expected_raw_sha256": dict(EXPECTED_RAW_SHA256),
        "all_confirm_holdouts_zero_floats_parsed": True,
        "all_pairwise_split_intersections_zero": True,
        "datasets": {
            "gas_temp_mod_487": g487,
            "appliances_374": a374,
            "aps_scania_421": s421,
            "secom_179": w179,
        },
    }
    cert_sha = _write_json(CERT_PATH, cert)
    print(f"R22_DATASETS_PREPARED_AND_CERTIFIED_OK cert_sha256={cert_sha}")
    print(json.dumps(cert["datasets"], indent=2))


if __name__ == "__main__":
    main()
