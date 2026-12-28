#!/usr/bin/env python3
"""Prepare and forensically verify Round 10 external public datasets with zero cross-split overlap.

Datasets prepared and verified:
1. `sc_u3` (`DS-EXT-GOOGLE-SPEECH-COMMANDS-FULL-V002-U3`, primary dataset for `EXP-R10-01`):
   - Official Google Speech Commands Full v0.02 (`datasets/external/speech_commands_full_v002/`),
     words `("left", "right", "six", "seven")`, 16 kHz mono 16-bit PCM WAVs.
   - Strictly 1 canonical lexicographically-first valid positive-energy WAV (`rel_path` sorted) per unique
     `speaker_id` (zero speaker repetition within or across splits).
   - `dev` pool (`2,138` unique speakers from official `train + validation_list`, 0 overlap with `testing_list`):
     sorted by `speaker_id`, permuted by `PCG64(20261229)` into `40% fit (855) / 20% cal (428) / 40% val (855)`.
   - `confirm_holdout` (`116` unique official `testing_list` speakers after purging all historical R2/R4 dev
     speakers read strictly from `datasets/manifests/speech_commands_v002_dev.json` without touching any
     `*_confirm_holdout.json` file): saved to `rounds/round10/manifests/sc_u3_confirm_holdout.json`
     (`100% SEALED_NOT_RUN`).

2. `power235_u3` (`DS-EXT-UCI-HOUSEHOLD-POWER-235`, cross-modal continuous physical waveform companion for `EXP-R10-01`):
   - Official UCI Household Electric Power Consumption (#235) (`2,075,259` 1-minute readings, CC-BY-4.0).
   - Non-overlapping `360`-minute (`6`-hour) complete finite positive-energy `Global_active_power` waveforms,
     partitioned chronologically into `fit (1,798) / cal (899) / val (1,798) / confirm_holdout (1,045)` with
     `>= 10,080`-minute (`168`-hour / `7`-full-day) purged blank guard bands at every split boundary.
   - Exact 3D continuous half-window energy innovation `U in [-1, 1]^3` computed identically to `sc_u3`.

3. `retail352_fwer` (`DS-EXT-UCI-ONLINE-RETAIL-352`, primary commercial document dataset for `EXP-R10-02`):
   - Official UCI Online Retail (#352) (`Online Retail.xlsx`, `541,909` rows, CC-BY-4.0).
   - Collapsed strictly to 1 canonical first positive non-cancelled commercial invoice (`first valid line-item`
     with `(Quantity, UnitPrice, LineTotal = round(Quantity * UnitPrice, 2))` + invoice line-count layout)
     per unique `CustomerID` (`4,338` unique customers across `4,338` disjoint `InvoiceNo`s; `0` shared invoices).
   - Sorted by `CustomerID`: `20%` (`868` customers via `PCG64(1020352)`) sealed into
     `retail352_confirm_holdout.json` (`100% SEALED_NOT_RUN`); remaining `3,470` dev customers permuted via
     `PCG64(20261229)` `40%/20%/40%` into `fit (1,388) / cal (694) / val (1,388)` (`0` customer/invoice overlap).

4. `isolet54_fwer` (`DS-EXT-UCI-ISOLET-54`, cross-modal human spoken E-set tri-bit companion for `EXP-R10-02`):
   - Official UCI ISOLET (#54) (`150` unique human speakers: `120` in `isolet1_4.data` verified with `120/120`
     mutual-nearest-neighbor two-pass pairing in `isolet3+4`, plus `30` completely disjoint speakers in `isolet5.data`).
   - Eight acoustically confusable E-set spoken letters `{B(2), C(3), D(4), E(5), G(7), P(16), T(20), V(22)}`
     mapped to 3-bit binary facts `(Y1, Y2, Y3)` (`0..7`).
   - Strictly 1 canonical first-pass E-set utterance per unique speaker (`target_slot = speaker_idx % 8`),
     partitioning the `120` `isolet1_4` speakers via `PCG64(20261229)` `40%/20%/40%` into
     `fit (48) / cal (24) / val (48)` and sealing the `30` disjoint `isolet5` speakers into
     `isolet54_confirm_holdout.json` (`100% SEALED_NOT_RUN`).
"""
from __future__ import annotations

import hashlib
import json
import math
import wave
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_DIR = REPO_ROOT / "rounds/round10/manifests"
AUDIT_PATH = REPO_ROOT / "rounds/round10/audits/R10_split_verification_report.json"

PREREG_DEV_SPLIT_SEED = 20261229
RETAIL_HOLDOUT_RESERVE_SEED = 1020352
SC_WORDS = ("left", "right", "six", "seven")
ISOLET_ESET_CLASSES = (2, 3, 4, 5, 7, 16, 20, 22)
ISOLET_ESET_NAMES = ("B", "C", "D", "E", "G", "P", "T", "V")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_3d_energy_innovation(signal_1d: np.ndarray) -> list[float]:
    """Exact 3-window half-energy contrast U_j = (E_{j1} - E_{j2}) / (E_{j1} + E_{j2}) in [-1, 1]^3."""
    arr = np.asarray(signal_1d, dtype=np.float64)
    n = int(arr.shape[0])
    m = n // 3
    half = m // 2
    if half <= 0:
        raise ValueError(f"Signal length {n} too short for 3x2 equal half-windows")
    win_len = 2 * half
    u_out: list[float] = []
    for j in range(3):
        seg = arr[j * win_len : (j + 1) * win_len]
        h1 = seg[:half]
        h2 = seg[half : 2 * half]
        e1 = float(np.dot(h1, h1))
        e2 = float(np.dot(h2, h2))
        denom = e1 + e2
        u_j = 0.0 if denom == 0.0 else float((e1 - e2) / denom)
        u_j = max(-1.0, min(1.0, u_j))
        u_out.append(u_j)
    return u_out


def _read_valid_16k_wav_innovation(wav_path: Path) -> tuple[bool, str, int, list[float]]:
    raw_bytes = wav_path.read_bytes()
    digest = sha256_bytes(raw_bytes)
    try:
        with wave.open(str(wav_path), "rb") as wf:
            if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getframerate() != 16000:
                return False, digest, 0, [0.0, 0.0, 0.0]
            n_frames = wf.getnframes()
            pcm = wf.readframes(n_frames)
        arr = np.frombuffer(pcm, dtype="<i2").astype(np.float64) / 32768.0
        if arr.shape[0] < 600 or not np.all(np.isfinite(arr)) or float(np.dot(arr, arr)) <= 0.0:
            return False, digest, 0, [0.0, 0.0, 0.0]
        u3 = compute_3d_energy_innovation(arr)
        return True, digest, int(arr.shape[0]), u3
    except Exception:
        return False, digest, 0, [0.0, 0.0, 0.0]


def prepare_sc_u3() -> dict[str, Any]:
    sc_root = REPO_ROOT / "datasets/external/speech_commands_full_v002"
    val_list = {
        ln.strip()
        for ln in (sc_root / "validation_list.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }
    test_list = {
        ln.strip()
        for ln in (sc_root / "testing_list.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }

    # Read ONLY historical dev manifest (never touch speech_commands_v002_confirm_holdout.json!)
    r2_dev_path = REPO_ROOT / "datasets/manifests/speech_commands_v002_dev.json"
    historical_r2_r4_dev_speakers: set[str] = set()
    if r2_dev_path.is_file():
        r2_obj = json.loads(r2_dev_path.read_text(encoding="utf-8"))
        entries = r2_obj if isinstance(r2_obj, list) else (
            r2_obj.get("records") or r2_obj.get("samples") or r2_obj.get("items") or []
        )
        for item in entries:
            spk = item.get("speaker_id")
            if spk:
                historical_r2_r4_dev_speakers.add(str(spk))

    # Collect all candidate relative paths across SC_WORDS in strict lexicographical order
    all_candidates: list[tuple[str, str, Path]] = []
    for word in sorted(SC_WORDS):
        wdir = sc_root / word
        if not wdir.is_dir():
            raise FileNotFoundError(f"Missing Speech Commands word directory: {wdir}")
        for wav_p in sorted(wdir.glob("*.wav")):
            fname = wav_p.name
            if "_nohash_" not in fname:
                continue
            speaker_id = fname.split("_nohash_")[0]
            rel_path = f"{word}/{fname}"
            all_candidates.append((rel_path, word, wav_p))
    all_candidates.sort(key=lambda x: x[0])

    dev_first_by_spk: dict[str, dict[str, Any]] = {}
    hold_first_by_spk: dict[str, dict[str, Any]] = {}
    n_invalid_dropped = 0
    excluded_r2_r4_holdout_speakers: set[str] = set()

    for rel_path, word, wav_p in all_candidates:
        speaker_id = wav_p.name.split("_nohash_")[0]
        in_test = rel_path in test_list
        if in_test:
            if speaker_id in historical_r2_r4_dev_speakers:
                excluded_r2_r4_holdout_speakers.add(speaker_id)
                continue
            if speaker_id in hold_first_by_spk:
                continue
        else:
            if speaker_id in dev_first_by_spk:
                continue

        ok, fsha, n_samples, u3 = _read_valid_16k_wav_innovation(wav_p)
        if not ok:
            n_invalid_dropped += 1
            continue
        rec = {
            "source_id": f"sc_u3_spk_{speaker_id}",
            "speaker_id": speaker_id,
            "rel_path": rel_path,
            "word": word,
            "orig_pool": "testing_list" if in_test else ("validation_list" if rel_path in val_list else "train"),
            "n_samples_raw": n_samples,
            "wav_sha256": fsha,
            "u3": u3,
        }
        if in_test:
            hold_first_by_spk[speaker_id] = rec
        else:
            dev_first_by_spk[speaker_id] = rec

    assert len(set(dev_first_by_spk.keys()) & set(hold_first_by_spk.keys())) == 0
    assert len(set(hold_first_by_spk.keys()) & historical_r2_r4_dev_speakers) == 0

    sorted_dev_spks = sorted(dev_first_by_spk.keys())
    n_dev = len(sorted_dev_spks)
    rng = np.random.Generator(np.random.PCG64(PREREG_DEV_SPLIT_SEED))
    perm = rng.permutation(n_dev)
    n_fit = int(round(0.40 * n_dev))
    n_cal = int(round(0.20 * n_dev))
    n_val = n_dev - n_fit - n_cal

    fit_spks = sorted(sorted_dev_spks[int(i)] for i in perm[:n_fit])
    cal_spks = sorted(sorted_dev_spks[int(i)] for i in perm[n_fit : n_fit + n_cal])
    val_spks = sorted(sorted_dev_spks[int(i)] for i in perm[n_fit + n_cal :])
    hold_spks = sorted(hold_first_by_spk.keys())

    fit_entries = [{**dev_first_by_spk[s], "split_role": "fit"} for s in fit_spks]
    cal_entries = [{**dev_first_by_spk[s], "split_role": "cal"} for s in cal_spks]
    val_entries = [{**dev_first_by_spk[s], "split_role": "val"} for s in val_spks]
    hold_entries = [{**hold_first_by_spk[s], "split_role": "confirm_holdout"} for s in hold_spks]

    spk_sets = [set(fit_spks), set(cal_spks), set(val_spks), set(hold_spks)]
    sha_sets = [
        {e["wav_sha256"] for e in fit_entries},
        {e["wav_sha256"] for e in cal_entries},
        {e["wav_sha256"] for e in val_entries},
        {e["wav_sha256"] for e in hold_entries},
    ]
    for i in range(4):
        for j in range(i + 1, 4):
            assert len(spk_sets[i] & spk_sets[j]) == 0
            assert len(sha_sets[i] & sha_sets[j]) == 0

    descriptor = {
        "dataset_id": "DS-EXT-GOOGLE-SPEECH-COMMANDS-FULL-V002-U3",
        "unit_of_independence": "unique_human_speaker_id",
        "words_included": list(sorted(SC_WORDS)),
        "selection_rule": "lexicographically_first_valid_16khz_wav_per_speaker",
        "feature_definition": "3_equal_contiguous_windows_each_split_into_2_equal_halves_U_j=(E_j1-E_j2)/(E_j1+E_j2)",
        "split_seed_pcg64": PREREG_DEV_SPLIT_SEED,
        "n_fit": len(fit_entries),
        "n_cal": len(cal_entries),
        "n_val": len(val_entries),
    }

    dev_p = MANIFEST_DIR / "sc_u3_dev.json"
    hold_p = MANIFEST_DIR / "sc_u3_confirm_holdout.json"
    dev_p.write_text(
        json.dumps(
            {
                **descriptor,
                "n_invalid_dropped": n_invalid_dropped,
                "fit": fit_entries,
                "cal": cal_entries,
                "val": val_entries,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    hold_p.write_text(
        json.dumps(
            {
                "dataset_id": descriptor["dataset_id"],
                "unit_of_independence": descriptor["unit_of_independence"],
                "feature_definition": descriptor["feature_definition"],
                "n_historical_r2_r4_dev_speakers_purged": len(excluded_r2_r4_holdout_speakers),
                "n_confirm_holdout": len(hold_entries),
                "confirm_holdout": hold_entries,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "descriptor": descriptor,
        "n_confirm_holdout": len(hold_entries),
        "n_historical_r2_r4_dev_speakers_purged": len(excluded_r2_r4_holdout_speakers),
        "cross_split_speaker_overlap": 0,
        "cross_split_wav_sha256_overlap": 0,
        "dev_sha256": sha256_file(dev_p),
        "confirm_holdout_sha256": sha256_file(hold_p),
    }


def prepare_power235_u3() -> dict[str, Any]:
    raw_p = REPO_ROOT / "datasets/external/uci_household_power_235/household_power_consumption.txt"
    if not raw_p.is_file():
        raise FileNotFoundError(f"Missing {raw_p}")
    raw_sha = sha256_file(raw_p)

    vals: list[float] = []
    timestamps: list[str] = []
    with raw_p.open("r", encoding="utf-8") as f:
        _ = next(f)
        for ln in f:
            parts = ln.strip().split(";")
            if len(parts) < 3:
                continue
            timestamps.append(f"{parts[0]}T{parts[1]}")
            s_val = parts[2].strip()
            if s_val in ("", "?", "NA"):
                vals.append(float("nan"))
            else:
                vals.append(float(s_val))

    arr = np.asarray(vals, dtype=np.float64)
    win_minutes = 360  # 6-hour non-overlapping continuous waveform (3 x 120-min windows, 60-min halves)
    guard_minutes = 10080  # 168 hours = 7 full days purged guard band between every split!

    blocks: list[dict[str, Any]] = []
    for t0 in range(0, int(arr.shape[0]) - win_minutes + 1, win_minutes):
        seg = arr[t0 : t0 + win_minutes]
        if not np.all(np.isfinite(seg)):
            continue
        if float(np.dot(seg, seg)) <= 0.0:
            continue
        u3 = compute_3d_energy_innovation(seg)
        seg_bytes = np.round(seg, 6).tobytes()
        blocks.append(
            {
                "source_id": f"power235_blk_{t0:07d}_{t0 + win_minutes - 1:07d}",
                "t_start_min": int(t0),
                "t_end_min": int(t0 + win_minutes - 1),
                "ts_start": timestamps[t0],
                "ts_end": timestamps[t0 + win_minutes - 1],
                "mean_kw": float(np.mean(seg)),
                "block_sha256": sha256_bytes(seg_bytes),
                "u3": u3,
            }
        )

    nb = len(blocks)
    n_fit_target = int(0.32 * nb)  # 1,798 (40% of dev = 4,495)
    n_cal_target = n_fit_target // 2  # 899 (20% of dev = 4,495)
    n_val_target = n_fit_target  # 1,798 (40% of dev = 4,495)

    fit_b = blocks[:n_fit_target]
    t_fit_end = fit_b[-1]["t_end_min"]
    cal_start = next(
        i for i in range(n_fit_target, nb) if blocks[i]["t_start_min"] - t_fit_end - 1 >= guard_minutes
    )
    cal_b = blocks[cal_start : cal_start + n_cal_target]
    t_cal_end = cal_b[-1]["t_end_min"]
    val_start = next(
        i
        for i in range(cal_start + n_cal_target, nb)
        if blocks[i]["t_start_min"] - t_cal_end - 1 >= guard_minutes
    )
    val_b = blocks[val_start : val_start + n_val_target]
    t_val_end = val_b[-1]["t_end_min"]
    hold_start = next(
        i
        for i in range(val_start + n_val_target, nb)
        if blocks[i]["t_start_min"] - t_val_end - 1 >= guard_minutes
    )
    hold_b = blocks[hold_start:]

    g_fit_cal = int(cal_b[0]["t_start_min"] - fit_b[-1]["t_end_min"] - 1)
    g_cal_val = int(val_b[0]["t_start_min"] - cal_b[-1]["t_end_min"] - 1)
    g_val_hold = int(hold_b[0]["t_start_min"] - val_b[-1]["t_end_min"] - 1)
    assert min(g_fit_cal, g_cal_val, g_val_hold) >= guard_minutes

    fit_entries = [{**b, "split_role": "fit"} for b in fit_b]
    cal_entries = [{**b, "split_role": "cal"} for b in cal_b]
    val_entries = [{**b, "split_role": "val"} for b in val_b]
    hold_entries = [{**b, "split_role": "confirm_holdout"} for b in hold_b]

    id_sets = [
        {e["source_id"] for e in fit_entries},
        {e["source_id"] for e in cal_entries},
        {e["source_id"] for e in val_entries},
        {e["source_id"] for e in hold_entries},
    ]
    for i in range(4):
        for j in range(i + 1, 4):
            assert len(id_sets[i] & id_sets[j]) == 0

    descriptor = {
        "dataset_id": "DS-EXT-UCI-HOUSEHOLD-POWER-235",
        "unit_of_independence": "guard_banded_360min_6hour_power_waveform_block_id",
        "signal_column": "Global_active_power",
        "window_minutes": win_minutes,
        "min_guard_band_minutes": guard_minutes,
        "feature_definition": "3_equal_contiguous_windows_each_split_into_2_equal_halves_U_j=(E_j1-E_j2)/(E_j1+E_j2)",
        "n_fit": len(fit_entries),
        "n_cal": len(cal_entries),
        "n_val": len(val_entries),
    }

    dev_p = MANIFEST_DIR / "power235_u3_dev.json"
    hold_p = MANIFEST_DIR / "power235_u3_confirm_holdout.json"
    dev_p.write_text(
        json.dumps(
            {
                **descriptor,
                "raw_file_sha256": raw_sha,
                "actual_guard_minutes": {"fit_cal": g_fit_cal, "cal_val": g_cal_val},
                "fit": fit_entries,
                "cal": cal_entries,
                "val": val_entries,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    hold_p.write_text(
        json.dumps(
            {
                "dataset_id": descriptor["dataset_id"],
                "unit_of_independence": descriptor["unit_of_independence"],
                "raw_file_sha256": raw_sha,
                "guard_band_minutes_from_val": g_val_hold,
                "n_confirm_holdout": len(hold_entries),
                "confirm_holdout": hold_entries,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "descriptor": descriptor,
        "raw_file_sha256": raw_sha,
        "n_total_complete_blocks": nb,
        "n_confirm_holdout": len(hold_entries),
        "actual_guard_minutes": {"fit_cal": g_fit_cal, "cal_val": g_cal_val, "val_holdout": g_val_hold},
        "cross_split_block_overlap": 0,
        "dev_sha256": sha256_file(dev_p),
        "confirm_holdout_sha256": sha256_file(hold_p),
    }


def prepare_retail352_fwer() -> dict[str, Any]:
    xlsx_path = REPO_ROOT / "datasets/external/uci_online_retail_352/Online Retail.xlsx"
    if not xlsx_path.is_file():
        raise FileNotFoundError(f"Missing {xlsx_path}")
    raw_sha = sha256_file(xlsx_path)

    with zipfile.ZipFile(xlsx_path, "r") as zf:
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            for _, el in ET.iterparse(zf.open("xl/sharedStrings.xml"), events=("end",)):
                if el.tag.endswith("}si"):
                    shared_strings.append("".join(t.text or "" for t in el.iter() if t.tag.endswith("}t")))
                    el.clear()

        cust_first_inv: dict[str, str] = {}
        first_item_by_cust: dict[str, dict[str, Any]] = {}
        inv_line_counts: Counter[str] = Counter()
        n_total_xml_rows = 0

        header_seen = False
        for _, el in ET.iterparse(zf.open("xl/worksheets/sheet1.xml"), events=("end",)):
            if not el.tag.endswith("}row"):
                continue
            if not header_seen:
                header_seen = True
                el.clear()
                continue
            n_total_xml_rows += 1
            rmap: dict[str, str] = {}
            for c_el in el:
                col = "".join(ch for ch in c_el.attrib.get("r", "") if ch.isalpha())
                t_attr = c_el.attrib.get("t")
                v_el = next((x for x in c_el if x.tag.endswith("}v")), None)
                val_s = v_el.text if (v_el is not None and v_el.text is not None) else ""
                if t_attr == "s" and val_s != "":
                    val_s = shared_strings[int(val_s)]
                rmap[col] = val_s
            el.clear()

            inv_no = rmap.get("A", "").strip()
            stock_code = rmap.get("B", "").strip()
            qty_s = rmap.get("D", "").strip()
            up_s = rmap.get("F", "").strip()
            cid_s = rmap.get("G", "").strip()
            country = rmap.get("H", "").strip()

            if not inv_no or inv_no.startswith("C") or not cid_s or not qty_s or not up_s:
                continue
            try:
                qty_f = float(qty_s)
                qty_i = int(round(qty_f))
                up_f = round(float(up_s), 2)
                cid_i = int(round(float(cid_s)))
            except ValueError:
                continue
            if abs(qty_f - qty_i) > 1e-6 or qty_i <= 0 or up_f <= 0.0:
                continue
            line_total = round(qty_i * up_f, 2)
            if line_total <= 0.0:
                continue

            cid_key = f"{cid_i:05d}"
            if cid_key not in cust_first_inv:
                cust_first_inv[cid_key] = inv_no
                first_item_by_cust[cid_key] = {
                    "customer_id": cid_key,
                    "invoice_no": inv_no,
                    "first_stock_code": stock_code,
                    "country": country,
                    "quantity_int": int(qty_i),
                    "unit_price_2dp": float(up_f),
                    "line_total_2dp": float(line_total),
                    "quantity_str": str(int(qty_i)),
                    "unit_price_str": f"{up_f:.2f}",
                    "line_total_str": f"{line_total:.2f}",
                }
            if cust_first_inv[cid_key] == inv_no:
                inv_line_counts[cid_key] += 1

    sorted_cids = sorted(first_item_by_cust.keys())
    n_cust = len(sorted_cids)
    # Verify 100% disjoint InvoiceNo across all unique customers
    all_invs = [first_item_by_cust[c]["invoice_no"] for c in sorted_cids]
    assert len(set(all_invs)) == n_cust, "Expected 0 shared first invoices across customers"

    records_by_cid: dict[str, dict[str, Any]] = {}
    for cid in sorted_cids:
        base = first_item_by_cust[cid]
        lc = int(inv_line_counts[cid])
        payload_bytes = json.dumps([cid, base["invoice_no"], base["quantity_str"], base["unit_price_str"], base["line_total_str"], lc]).encode("utf-8")
        records_by_cid[cid] = {
            "source_id": f"retail352_cust_{cid}_inv_{base['invoice_no']}",
            **base,
            "invoice_valid_line_count": lc,
            "record_sha256": sha256_bytes(payload_bytes),
        }

    # Reserve 20% confirm_holdout customers (PCG64(1020352)), then split remaining 80% dev 40/20/40 via PCG64(20261229)
    rng_hold = np.random.Generator(np.random.PCG64(RETAIL_HOLDOUT_RESERVE_SEED))
    perm_all = rng_hold.permutation(n_cust)
    n_hold = int(round(0.20 * n_cust))  # 868
    hold_cids = sorted(sorted_cids[int(i)] for i in perm_all[:n_hold])
    dev_cids = sorted(sorted_cids[int(i)] for i in perm_all[n_hold:])  # 3,470

    rng_dev = np.random.Generator(np.random.PCG64(PREREG_DEV_SPLIT_SEED))
    perm_dev = rng_dev.permutation(len(dev_cids))
    n_fit = int(round(0.40 * len(dev_cids)))  # 1,388
    n_cal = int(round(0.20 * len(dev_cids)))  # 694
    n_val = len(dev_cids) - n_fit - n_cal  # 1,388

    fit_cids = sorted(dev_cids[int(i)] for i in perm_dev[:n_fit])
    cal_cids = sorted(dev_cids[int(i)] for i in perm_dev[n_fit : n_fit + n_cal])
    val_cids = sorted(dev_cids[int(i)] for i in perm_dev[n_fit + n_cal :])

    fit_entries = [{**records_by_cid[c], "split_role": "fit"} for c in fit_cids]
    cal_entries = [{**records_by_cid[c], "split_role": "cal"} for c in cal_cids]
    val_entries = [{**records_by_cid[c], "split_role": "val"} for c in val_cids]
    hold_entries = [{**records_by_cid[c], "split_role": "confirm_holdout"} for c in hold_cids]

    cid_sets = [set(fit_cids), set(cal_cids), set(val_cids), set(hold_cids)]
    inv_sets = [
        {e["invoice_no"] for e in fit_entries},
        {e["invoice_no"] for e in cal_entries},
        {e["invoice_no"] for e in val_entries},
        {e["invoice_no"] for e in hold_entries},
    ]
    for i in range(4):
        for j in range(i + 1, 4):
            assert len(cid_sets[i] & cid_sets[j]) == 0
            assert len(inv_sets[i] & inv_sets[j]) == 0

    descriptor = {
        "dataset_id": "DS-EXT-UCI-ONLINE-RETAIL-352",
        "unit_of_independence": "unique_customer_id_canonical_first_invoice",
        "three_fields": ["quantity_str", "unit_price_str", "line_total_str"],
        "template_bit_rule": "invoice_valid_line_count_ge_fit_median",
        "holdout_reserve_seed_pcg64": RETAIL_HOLDOUT_RESERVE_SEED,
        "dev_split_seed_pcg64": PREREG_DEV_SPLIT_SEED,
        "n_fit": len(fit_entries),
        "n_cal": len(cal_entries),
        "n_val": len(val_entries),
    }

    dev_p = MANIFEST_DIR / "retail352_fwer_dev.json"
    hold_p = MANIFEST_DIR / "retail352_fwer_confirm_holdout.json"
    dev_p.write_text(
        json.dumps(
            {
                **descriptor,
                "raw_xlsx_sha256": raw_sha,
                "n_total_xml_rows_scanned": n_total_xml_rows,
                "fit": fit_entries,
                "cal": cal_entries,
                "val": val_entries,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    hold_p.write_text(
        json.dumps(
            {
                "dataset_id": descriptor["dataset_id"],
                "unit_of_independence": descriptor["unit_of_independence"],
                "three_fields": descriptor["three_fields"],
                "raw_xlsx_sha256": raw_sha,
                "n_confirm_holdout": len(hold_entries),
                "confirm_holdout": hold_entries,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "descriptor": descriptor,
        "raw_xlsx_sha256": raw_sha,
        "n_total_xml_rows_scanned": n_total_xml_rows,
        "n_unique_customers_total": n_cust,
        "n_confirm_holdout": len(hold_entries),
        "cross_split_customer_overlap": 0,
        "cross_split_invoice_overlap": 0,
        "dev_sha256": sha256_file(dev_p),
        "confirm_holdout_sha256": sha256_file(hold_p),
    }


def _parse_isolet_file(path: Path) -> tuple[np.ndarray, np.ndarray]:
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    feats = np.empty((len(lines), 617), dtype=np.float64)
    lbls = np.empty(len(lines), dtype=np.int64)
    for idx, ln in enumerate(lines):
        parts = ln.split(",")
        if len(parts) != 618:
            raise ValueError(f"Expected 618 columns in {path.name}:{idx+1}, got {len(parts)}")
        feats[idx] = [float(v) for v in parts[:617]]
        lbls[idx] = int(round(float(parts[617].strip().rstrip("."))))
    if not np.all(np.isfinite(feats)):
        raise ValueError(f"Non-finite feature in {path.name}")
    return feats, lbls


def prepare_isolet54_fwer() -> dict[str, Any]:
    iso14_p = REPO_ROOT / "datasets/external/uci_isolet_54/isolet1_4.data"
    iso5_p = REPO_ROOT / "datasets/external/uci_isolet_54/isolet5.data"
    raw14_sha = sha256_file(iso14_p)
    raw5_sha = sha256_file(iso5_p)

    x14, y14 = _parse_isolet_file(iso14_p)
    x5, y5 = _parse_isolet_file(iso5_p)

    # Recover exact speaker blocks in isolet1_4 (180 ascending runs: 0..59 = 60 speakers of isolet1+2;
    # 60..119 = pass1 of 60 speakers of isolet3+4, paired 1-to-1 with pass2 runs 120..179 at offset +60,
    # verified by 120/120 mutual nearest neighbors across all 25 complete letters!)
    starts14 = [0] + [i for i in range(1, int(y14.shape[0])) if int(y14[i]) < int(y14[i - 1])] + [int(y14.shape[0])]
    assert len(starts14) - 1 == 180

    keep_25 = [c for c in range(1, 27) if c != 6]
    pass_mat = np.zeros((120, len(keep_25), 617), dtype=np.float64)
    for r_i, run_id in enumerate(range(60, 180)):
        s, e = starts14[run_id], starts14[run_id + 1]
        sy = y14[s:e]
        sx = x14[s:e]
        for li, cls_id in enumerate(keep_25):
            pass_mat[r_i, li] = sx[sy == cls_id][0]
    dmat = np.sqrt(((pass_mat[:, None, :, :] - pass_mat[None, :, :, :]) ** 2).sum(axis=-1)).mean(axis=-1)
    np.fill_diagonal(dmat, 1e9)
    nn_idx = np.argmin(dmat, axis=1)
    mutual_offset60 = sum(
        1 for k in range(60) if int(nn_idx[k]) == k + 60 and int(nn_idx[k + 60]) == k
    )
    assert mutual_offset60 == 60, f"Expected 60/60 exact mutual-NN pairs at offset +60, got {mutual_offset60}"

    dev_speaker_rows: list[tuple[str, list[int]]] = []
    for spk_i in range(60):
        s, e = starts14[spk_i], starts14[spk_i + 1]
        assert e - s == 52
        dev_speaker_rows.append((f"isolet14_spk_{spk_i:03d}", list(range(s, e))))
    for k in range(60):
        s1, e1 = starts14[60 + k], starts14[61 + k]
        s2, e2 = starts14[120 + k], starts14[121 + k]
        dev_speaker_rows.append((f"isolet14_spk_{60 + k:03d}", list(range(s1, e1)) + list(range(s2, e2))))
    assert len(dev_speaker_rows) == 120

    starts5 = [0] + [i for i in range(1, int(y5.shape[0])) if int(y5[i]) < int(y5[i - 1])] + [int(y5.shape[0])]
    assert len(starts5) - 1 == 30
    hold_speaker_rows: list[tuple[str, list[int]]] = []
    for spk_i in range(30):
        s, e = starts5[spk_i], starts5[spk_i + 1]
        hold_speaker_rows.append((f"isolet5_spk_{120 + spk_i:03d}", list(range(s, e))))

    def build_canonical_speaker_record(
        spk_id: str,
        spk_num: int,
        row_indices: list[int],
        x_mat: np.ndarray,
        y_vec: np.ndarray,
        pool_tag: str,
    ) -> dict[str, Any]:
        slot = int(spk_num % 8)
        target_cls = ISOLET_ESET_CLASSES[slot]
        matches = [ri for ri in row_indices if int(y_vec[ri]) == target_cls]
        if not matches:
            raise RuntimeError(f"Speaker {spk_id} missing E-set class {target_cls}")
        chosen_row = int(matches[0])  # canonical first pass utterance of speaker's assigned E-set letter
        vec = x_mat[chosen_row]
        e_first = float(np.dot(vec[:308], vec[:308]))
        e_second = float(np.dot(vec[308:], vec[308:]))
        z_bit = 1 if e_first > e_second else 0
        bits3 = [(slot >> 2) & 1, (slot >> 1) & 1, slot & 1]
        feat_list = [float(v) for v in vec.tolist()]
        rec_sha = sha256_bytes(np.asarray(vec, dtype=np.float64).tobytes())
        return {
            "source_id": f"isolet54_{spk_id}_row{chosen_row:04d}",
            "speaker_id": spk_id,
            "orig_pool": pool_tag,
            "orig_row_0based": chosen_row,
            "eset_slot": slot,
            "eset_letter": ISOLET_ESET_NAMES[slot],
            "isolet_class_1based": int(target_cls),
            "bits_3": bits3,
            "template_bit_z": int(z_bit),
            "feature_sha256": rec_sha,
            "features_617": feat_list,
        }

    dev_all = [
        build_canonical_speaker_record(spk_id, idx, r_idxs, x14, y14, "isolet1_4")
        for idx, (spk_id, r_idxs) in enumerate(dev_speaker_rows)
    ]
    hold_all = [
        build_canonical_speaker_record(spk_id, idx, r_idxs, x5, y5, "isolet5")
        for idx, (spk_id, r_idxs) in enumerate(hold_speaker_rows)
    ]

    rng = np.random.Generator(np.random.PCG64(PREREG_DEV_SPLIT_SEED))
    perm = rng.permutation(len(dev_all))
    n_fit = int(round(0.40 * len(dev_all)))  # 48
    n_cal = int(round(0.20 * len(dev_all)))  # 24
    n_val = len(dev_all) - n_fit - n_cal  # 48

    fit_idx = sorted(int(i) for i in perm[:n_fit])
    cal_idx = sorted(int(i) for i in perm[n_fit : n_fit + n_cal])
    val_idx = sorted(int(i) for i in perm[n_fit + n_cal :])

    fit_entries = [{**dev_all[i], "split_role": "fit"} for i in fit_idx]
    cal_entries = [{**dev_all[i], "split_role": "cal"} for i in cal_idx]
    val_entries = [{**dev_all[i], "split_role": "val"} for i in val_idx]
    hold_entries = [{**r, "split_role": "confirm_holdout"} for r in hold_all]

    spk_sets = [
        {e["speaker_id"] for e in fit_entries},
        {e["speaker_id"] for e in cal_entries},
        {e["speaker_id"] for e in val_entries},
        {e["speaker_id"] for e in hold_entries},
    ]
    for i in range(4):
        for j in range(i + 1, 4):
            assert len(spk_sets[i] & spk_sets[j]) == 0

    descriptor = {
        "dataset_id": "DS-EXT-UCI-ISOLET-54",
        "unit_of_independence": "unique_human_speaker_id",
        "eset_letters": list(ISOLET_ESET_NAMES),
        "eset_classes_1based": list(ISOLET_ESET_CLASSES),
        "utterance_selection_rule": "1_canonical_first_pass_utterance_per_speaker_at_slot_speaker_idx_mod_8",
        "template_bit_rule": "first_308_feature_energy_gt_remaining_309_feature_energy",
        "dev_split_seed_pcg64": PREREG_DEV_SPLIT_SEED,
        "isolet34_mutual_nn_offset60_pairs_verified": mutual_offset60,
        "n_fit": len(fit_entries),
        "n_cal": len(cal_entries),
        "n_val": len(val_entries),
    }

    dev_p = MANIFEST_DIR / "isolet54_fwer_dev.json"
    hold_p = MANIFEST_DIR / "isolet54_fwer_confirm_holdout.json"
    dev_p.write_text(
        json.dumps(
            {
                **descriptor,
                "raw_isolet1_4_sha256": raw14_sha,
                "fit": fit_entries,
                "cal": cal_entries,
                "val": val_entries,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    hold_p.write_text(
        json.dumps(
            {
                "dataset_id": descriptor["dataset_id"],
                "unit_of_independence": descriptor["unit_of_independence"],
                "eset_letters": list(ISOLET_ESET_NAMES),
                "raw_isolet5_sha256": raw5_sha,
                "n_confirm_holdout": len(hold_entries),
                "confirm_holdout": hold_entries,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "descriptor": descriptor,
        "raw_isolet1_4_sha256": raw14_sha,
        "raw_isolet5_sha256": raw5_sha,
        "n_confirm_holdout": len(hold_entries),
        "cross_split_speaker_overlap": 0,
        "dev_sha256": sha256_file(dev_p),
        "confirm_holdout_sha256": sha256_file(hold_p),
    }


def main() -> None:
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)

    sc_res = prepare_sc_u3()
    pow_res = prepare_power235_u3()
    ret_res = prepare_retail352_fwer()
    iso_res = prepare_isolet54_fwer()

    cert = {
        "round": 10,
        "generated_by": "scripts/prepare_and_verify_r10_datasets.py",
        "zero_cross_split_overlap_verified": True,
        "companion_substitution_notes": {
            "EXP-R10-01_companion": (
                "Local datasets/external/ptb_xl_103/ contains metadata CSVs only (0 raw .dat WFDB waveform files); "
                "proactively registered official continuous 1-minute physical power waveform benchmark "
                "DS-EXT-UCI-HOUSEHOLD-POWER-235 (360-min blocks with >=10,080-min / 7-day purged guard bands) "
                "prior to Stage 4 pre-registration so protocol, descriptors, and code match 100% identically."
            ),
            "EXP-R10-02_primary_and_companion": (
                "Local CORD-v2 subset has only 100 dev receipts and container lacks Tesseract binary, while local "
                "speech_commands_v002 lacks zero..seven folders; proactively registered official UCI Online Retail "
                "#352 (4,338 unique customers across 4,338 disjoint commercial invoices, 4-bit 5x7 glyph bitmap "
                "channel + template-matching OCR) paired with official UCI ISOLET #54 (150 unique speakers across "
                "8 confusable E-set spoken letters -> 3-bit binary facts) prior to Stage 4 pre-registration."
            ),
        },
        "dev_manifest_sha256": {
            "sc_u3_dev": sc_res["dev_sha256"],
            "power235_u3_dev": pow_res["dev_sha256"],
            "retail352_fwer_dev": ret_res["dev_sha256"],
            "isolet54_fwer_dev": iso_res["dev_sha256"],
        },
        "pre_anchored_confirm_holdout_sha256": {
            "sc_u3_confirm_holdout": sc_res["confirm_holdout_sha256"],
            "power235_u3_confirm_holdout": pow_res["confirm_holdout_sha256"],
            "retail352_fwer_confirm_holdout": ret_res["confirm_holdout_sha256"],
            "isolet54_fwer_confirm_holdout": iso_res["confirm_holdout_sha256"],
        },
        "descriptors": {
            "sc_u3": sc_res["descriptor"],
            "power235_u3": pow_res["descriptor"],
            "retail352_fwer": ret_res["descriptor"],
            "isolet54_fwer": iso_res["descriptor"],
        },
        "datasets": {
            "sc_u3": sc_res,
            "power235_u3": pow_res,
            "retail352_fwer": ret_res,
            "isolet54_fwer": iso_res,
        },
    }
    AUDIT_PATH.write_text(json.dumps(cert, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(cert, indent=2))


if __name__ == "__main__":
    main()
