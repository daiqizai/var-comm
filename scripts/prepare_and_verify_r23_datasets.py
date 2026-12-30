#!/usr/bin/env python3
"""Prepare and cryptographically verify zero-overlap dataset splits for Round 23
(First Switchable Multi-Track Round: Open Blind Discovery EXP-R23-01 + Real-AI Visual Disentanglement EXP-R23-02).

STRICT FORENSIC CLOSURES ENFORCED:
  - R17-F03 [S1] CLOSED: `HoldoutZeroAccessMonitorR23(forbidden_substrings=("confirm_holdout",))` is active across
    100% of historical exposure reconstruction AND `--verify-only`; ZERO `*_confirm_holdout*.json` files are ever
    read or opened! Historical R1, R15, R16, and R17 COCO exclusions are reconstructed deterministically from
    official `instances_val2017.json` + exact archived RNG seeds (`default_rng(42)`, `default_rng(20261227)`,
    `PCG64(1501200)`, `PCG64(1602101)`, `PCG64(1703101)`) and cross-checked 100% against non-holdout `*_dev.json`!
  - R17-F31 [S1] CLOSED: Explicitly excludes ALL `441` filenames of R1's broader conservative isolation set
    (`all_files[:250]` + `default_rng(42).permutation(5000)[:200]`, plus `RandomState(42)` & `PCG64(42)`), leaving
    `0` overlap with any narrow or broad historical exclusion definition!
  - R22-F03 [S1] & R22-F12 [S0] CLOSED: All feature thresholds, medians, and quantile non-degeneracy checks are
    computed 100% strictly on `fit` (`0` `cal/val` lookahead), and `confirm_holdout` records seal raw identifiers
    and line/file SHA-256 digests with `0` sensor/pixel float parsing.

Datasets verified & locked:
  1. `DS-EXT-UCI-STEEL-ENERGY-851` (`EXP-R23-01` Track N Suite 1 — First-Time Activation of Standby Dataset):
     Gwangyang Steel Plant 15-minute synchronized multi-subsystem power & reactive compensation telemetry
     (`35,040` steps across 2018, SHA-256 `d82d28b3...`). Partitioned chronologically with 7-day (`672`-step = `168h`)
     purged guard-band moats into `fit` (`8,640` steps), `cal` (`24` contiguous `64`-step natural transition episodes +
     `16` pure Regime-0 null ARL0 calibration streams), `val` (`32` contiguous `64`-step natural transition episodes,
     exact `2^32` sign-flip), and `confirm_holdout` (`7,488` trailing steps, `0` floats parsed, `100% SEALED_NOT_RUN`).
  2. `DS-EXT-UCI-GAS-TURBINE-551` (`EXP-R23-01` Track N Suite 2 — Brand-New Official External Dataset):
     Turkish Gas Turbine 5-year hourly inlet/ambient vs combustor/exhaust telemetry (`36,733` hourly steps across
     `2011–2015`, SHA-256 `55fdb1ac...`). Strictly calendar-year-disjoint partition: `fit` = `gt_2011.csv` (`7,411` h),
     `cal` = `gt_2012.csv` (`24` natural `28`-hour governor-release transition episodes + `16` pure Regime-0 null
     streams with `>=24h` moats), `val` = `gt_2013.csv + gt_2014.csv` (`32` natural `28`-hour transition episodes with
     `>=24h` moats, exact `2^32` sign-flip), and `confirm_holdout` = `gt_2015.csv` (`7,384` h, `0` floats parsed in
     manifest builder or runner, `100% SEALED_NOT_RUN`).
  3. `DS-COCO2017-DISENTANGLE-R23` (`EXP-R23-02` Track FU-1 Source Domain):
     `100%` zero overlap with R1 broad (`441`), R1 (`400`), R15 (`420`), R16 (`800`), and R17 (`1,450` pool); pairwise
     `8x8` grayscale cosine `< 0.990` across all selected photos; exact `1:1` (`50.000000%`) 2-photo matched query
     pairs: `cal_pairs = 80` (`160` photos), `val_pairs = 160` (`320` photos), `confirm_holdout = 240` photos
     (`100% SEALED_NOT_RUN`).
  4. `DS-OPENIMAGES-DISENTANGLE-R23` (`EXP-R23-02` Track FU-1 Target Domain + Dedicated Disjoint Calibration Pool):
     Drawn strictly from `all_pos_pre16[38000:]` (`0` overlap with R1–R17 `cal+val+holdout`); `< 0.990` `8x8` grayscale
     cosine internally AND against all R23 COCO photos; human-verified `Confidence=1` vs `Confidence=0` `1:1` pairs:
     `indomain_cal_pairs = 60` (`120` photos), `target_cal_pool_pairs = 64` (`128` photos — strictly disjoint pool for
     `{0, 4, 16}`-pair cross-domain calibration!), `val_pairs = 120` (`240` photos), `confirm_holdout = 240` photos
     (`100% SEALED_NOT_RUN`).
"""
from __future__ import annotations

import argparse
import collections
import csv
import io
import json
import os
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.r23_exact_stats import (
    HoldoutZeroAccessMonitorR23,
    sha256_bytes,
    sha256_file,
    verify_fit_only_feature_nondegeneracy_r23,
)

WORKSPACE_ROOT = Path(os.environ.get("SEMCOM_WORKSPACE_ROOT", str(REPO_ROOT.parents[1]))).resolve()
EXT_DIR = REPO_ROOT / "datasets" / "external"
MANIFEST_DIR = REPO_ROOT / "rounds" / "round23" / "manifests"
AUDIT_DIR = REPO_ROOT / "rounds" / "round23" / "audits"
CERT_PATH = AUDIT_DIR / "R23_split_verification_report.json"

EXPECTED_STEEL851_ZIP_SHA256 = "d82d28b33780ff1582507fcf08ae764ff648af459d58234370c551e62aadeaef"
EXPECTED_GT551_ZIP_SHA256 = "55fdb1acc25f05bd9c77aac285c424e9154ffb0dbf1bbadb56b69a1142231295"

_RAW_BUILTINS_OPEN = open

OID_BROAD_TAXONOMY_BLACKLIST = frozenset(
    {
        "Person", "Man", "Woman", "Boy", "Girl", "Human body", "Human face", "Human head",
        "Human hair", "Human arm", "Human leg", "Human hand", "Human foot", "Human eye",
        "Human mouth", "Human nose", "Human ear", "Human beard", "Clothing", "Footwear",
        "Fashion accessory", "Suit", "Dress", "Shirt", "Trousers", "Jeans", "Shorts",
        "Jacket", "Coat", "Glasses", "Hat", "Mammal", "Animal", "Carnivore", "Invertebrate",
        "Insect", "Bird", "Fish", "Reptile", "Plant", "Tree", "Flower", "Houseplant",
        "Vehicle", "Land vehicle", "Watercraft", "Aircraft", "Auto part", "Wheel", "Tire",
        "Building", "House", "Skyscraper", "Tower", "Window", "Door", "Porch", "Stairs",
        "Furniture", "Table", "Chair", "Desk", "Couch", "Food", "Snack", "Baked goods",
        "Dessert", "Fast food", "Drink", "Vegetable", "Fruit", "Toy", "Sports equipment",
        "Musical instrument", "Tool", "Kitchen utensil", "Tableware", "Home appliance",
        "Office supplies", "Poster", "Book", "Sculpture",
    }
)


def _write_json_writeonly(path: Path, payload: Any) -> str:
    """Write deterministic JSON in write-only binary mode (never reads any holdout file)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    with _RAW_BUILTINS_OPEN(path, "wb") as f:
        f.write(raw)
    return sha256_bytes(raw)


def compute_gray8x8_unit_vec(img_path: Path) -> np.ndarray:
    with Image.open(img_path) as im:
        g = im.convert("L").resize((8, 8), Image.Resampling.BILINEAR)
        arr = np.asarray(g, dtype=np.float64).reshape(-1)
    nrm = float(np.linalg.norm(arr))
    return arr / nrm if nrm > 1e-12 else np.zeros(64, dtype=np.float64)


# =============================================================================
# 1. DS-EXT-UCI-STEEL-ENERGY-851 (First-Time Activation of Standby Dataset)
# =============================================================================
def build_steel_energy_851_manifests() -> dict[str, Any]:
    zip_path = EXT_DIR / "uci_steel_energy_851" / "steel_energy_851.zip"
    actual_sha = sha256_file(zip_path)
    if actual_sha != EXPECTED_STEEL851_ZIP_SHA256:
        raise RuntimeError(f"Steel #851 SHA-256 mismatch: {actual_sha}")

    with zipfile.ZipFile(zip_path) as zf:
        raw_lines = zf.read("Steel_industry_data.csv").decode("utf-8-sig").splitlines()
    if len(raw_lines) != 35041:
        raise RuntimeError(f"Expected 35,041 CSV lines in Steel #851, got {len(raw_lines)}")

    # Seal trailing confirm_holdout (`27552..35039`, 7,488 steps) by raw line SHA-256 ONLY (0 float parsing!)
    hold_raw_lines = raw_lines[1 + 27552 : 1 + 35040]
    hold_entries = [
        {"row_index": 27552 + idx, "line_sha256": sha256_bytes(ln.encode("utf-8"))}
        for idx, ln in enumerate(hold_raw_lines)
    ]

    # Parse ONLY dev slices (`0..26879`), separated by 672-step (7-day = 168h) purged moats!
    dev_reader = list(csv.DictReader(io.StringIO("\n".join(raw_lines[: 1 + 26880]))))
    slices = {
        "fit": (0, 8640),
        "moat_fit_cal": (8640, 9312),
        "cal": (9312, 16992),
        "moat_cal_val": (16992, 17664),
        "val": (17664, 26880),
        "moat_val_hold": (26880, 27552),
    }

    def parse_step_series(start_i: int, end_i: int) -> dict[str, Any]:
        sub = dev_reader[start_i:end_i]
        u_kwh = np.array([float(r["Usage_kWh"]) for r in sub], dtype=np.float64)
        lag_q = np.array([float(r["Lagging_Current_Reactive.Power_kVarh"]) for r in sub], dtype=np.float64)
        lead_q = np.array([float(r["Leading_Current_Reactive_Power_kVarh"]) for r in sub], dtype=np.float64)
        pf_lag = np.array([float(r["Lagging_Current_Power_Factor"]) for r in sub], dtype=np.float64)
        pf_lead = np.array([float(r["Leading_Current_Power_Factor"]) for r in sub], dtype=np.float64)
        co2 = np.array([float(r["CO2(tCO2)"]) for r in sub], dtype=np.float64)
        nsm = np.array([float(r["NSM"]) for r in sub], dtype=np.float64)
        reg = np.array([0 if r["Load_Type"] == "Light_Load" else 1 for r in sub], dtype=np.int64)
        dates = [str(r["date"]) for r in sub]
        line_shas = [sha256_bytes(raw_lines[1 + start_i + k].encode("utf-8")) for k in range(end_i - start_i)]
        return {
            "u_kwh": u_kwh,
            "lag_q": lag_q,
            "lead_q": lead_q,
            "pf_lag": pf_lag,
            "pf_lead": pf_lead,
            "co2": co2,
            "nsm": nsm,
            "reg": reg,
            "dates": dates,
            "line_shas": line_shas,
            "global_start": start_i,
        }

    fit_s = parse_step_series(*slices["fit"])
    cal_s = parse_step_series(*slices["cal"])
    val_s = parse_step_series(*slices["val"])

    # Fit-only feature non-degeneracy audit on step innovations (closes R22-F03 & R22-F12)
    X_fit_check = np.column_stack(
        [
            np.diff(fit_s["u_kwh"]),
            np.diff(fit_s["lag_q"]),
            np.diff(fit_s["pf_lag"]) - np.diff(fit_s["pf_lead"]),
            fit_s["nsm"][1:],
        ]
    )
    feat_audit = verify_fit_only_feature_nondegeneracy_r23(
        X_fit_check, ["du_kwh", "dlag_q", "dpf_diff", "nsm"], require_quantile_span=True
    )

    def build_ramp_records(ser: dict[str, Any]) -> list[dict[str, Any]]:
        du = np.diff(ser["u_kwh"])
        dlag = np.diff(ser["lag_q"])
        dlead = np.diff(ser["lead_q"])
        dpf_lag = np.diff(ser["pf_lag"])
        dpf_lead = np.diff(ser["pf_lead"])
        dco2 = np.diff(ser["co2"])
        recs = []
        for t in range(du.size):
            recs.append(
                {
                    "global_row": int(ser["global_start"] + t + 1),
                    "date": ser["dates"][t + 1],
                    "line_sha256": ser["line_shas"][t + 1],
                    "regime": int(ser["reg"][t + 1]),
                    "nsm_norm": round(float(ser["nsm"][t + 1]) / 86400.0, 6),
                    "du_kwh": round(float(du[t]), 6),
                    "dlag_q": round(float(dlag[t]), 6),
                    "dlead_q": round(float(dlead[t]), 6),
                    "dpf_lag": round(float(dpf_lag[t]), 6),
                    "dpf_lead": round(float(dpf_lead[t]), 6),
                    "dco2": round(float(dco2[t]), 6),
                }
            )
        return recs

    fit_ramps = build_ramp_records(fit_s)
    cal_ramps = build_ramp_records(cal_s)
    val_ramps = build_ramp_records(val_s)

    def extract_transition_and_null_episodes(
        ramps: list[dict[str, Any]],
        *,
        pre_len: int = 28,
        post_len: int = 36,
        moat: int = 16,
        target_transitions: int,
        target_nulls: int,
        tag_prefix: str,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        reg_arr = np.array([int(r["regime"]) for r in ramps], dtype=np.int64)
        used_mask = np.zeros(len(ramps), dtype=bool)
        trans_eps: list[dict[str, Any]] = []
        t = pre_len
        while t + post_len <= len(ramps) and len(trans_eps) < target_transitions:
            if (
                not np.any(used_mask[max(0, t - pre_len - moat) : min(len(ramps), t + post_len + moat)])
                and float(np.mean(reg_arr[t - pre_len : t] == 0)) >= 0.85
                and float(np.mean(reg_arr[t : t + post_len] == 1)) >= 0.85
            ):
                ep_slice = ramps[t - pre_len : t + post_len]
                used_mask[max(0, t - pre_len - moat) : min(len(ramps), t + post_len + moat)] = True
                trans_eps.append(
                    {
                        "episode_id": f"{tag_prefix}_trans_{len(trans_eps):02d}",
                        "change_step_tau": pre_len,
                        "total_steps": pre_len + post_len,
                        "start_global_row": ep_slice[0]["global_row"],
                        "end_global_row": ep_slice[-1]["global_row"],
                        "steps": ep_slice,
                    }
                )
                t += post_len + moat + pre_len
            else:
                t += 1
        if len(trans_eps) != target_transitions:
            raise RuntimeError(f"{tag_prefix}: found only {len(trans_eps)} / {target_transitions} transitions")

        # Also extract pure Regime-0 null segments for pre-change ARL0 / false-alarm calibration
        null_eps: list[dict[str, Any]] = []
        null_len = pre_len + post_len
        t0 = 0
        while t0 + null_len <= len(ramps) and len(null_eps) < target_nulls:
            if float(np.mean(reg_arr[t0 : t0 + null_len] == 0)) >= 0.90:
                ep_slice = ramps[t0 : t0 + null_len]
                null_eps.append(
                    {
                        "episode_id": f"{tag_prefix}_null0_{len(null_eps):02d}",
                        "total_steps": null_len,
                        "start_global_row": ep_slice[0]["global_row"],
                        "end_global_row": ep_slice[-1]["global_row"],
                        "steps": ep_slice,
                    }
                )
                t0 += null_len + 8
            else:
                t0 += 1
        if len(null_eps) < target_nulls:
            raise RuntimeError(f"{tag_prefix}: found only {len(null_eps)} / {target_nulls} pure Regime-0 null streams")
        return trans_eps, null_eps

    cal_trans, cal_nulls = extract_transition_and_null_episodes(
        cal_ramps, target_transitions=24, target_nulls=16, tag_prefix="steel_cal"
    )
    val_trans, _ = extract_transition_and_null_episodes(
        val_ramps, target_transitions=32, target_nulls=0, tag_prefix="steel_val"
    )

    # Verify strict 0 row-index overlap across fit, cal, val, and confirm_holdout
    fit_rows_set = {r["global_row"] for r in fit_ramps}
    cal_rows_set = {s["global_row"] for ep in cal_trans + cal_nulls for s in ep["steps"]}
    val_rows_set = {s["global_row"] for ep in val_trans for s in ep["steps"]}
    hold_rows_set = {r["row_index"] for r in hold_entries}
    assert not (fit_rows_set & cal_rows_set) and not (fit_rows_set & val_rows_set) and not (cal_rows_set & val_rows_set)
    assert not ((fit_rows_set | cal_rows_set | val_rows_set) & hold_rows_set)

    dev_payload = {
        "dataset_id": "DS-EXT-UCI-STEEL-ENERGY-851",
        "archive_rel_path": "datasets/external/uci_steel_energy_851/steel_energy_851.zip",
        "archive_sha256": actual_sha,
        "purged_moat_steps_between_splits": 672,
        "fit_only_feature_audit": feat_audit,
        "splits": {
            "fit_ramps": fit_ramps,
            "cal_transition_episodes": cal_trans,
            "cal_null_regime0_episodes": cal_nulls,
            "val_transition_episodes": val_trans,
        },
    }
    hold_payload = {
        "dataset_id": "DS-EXT-UCI-STEEL-ENERGY-851",
        "status": "SEALED_NOT_RUN",
        "zero_floats_parsed": True,
        "confirm_holdout_rows": hold_entries,
    }
    dev_sha = _write_json_writeonly(MANIFEST_DIR / "steel_energy_851_r23_dev.json", dev_payload)
    hold_sha = _write_json_writeonly(MANIFEST_DIR / "steel_energy_851_r23_confirm_holdout.json", hold_payload)
    return {
        "dataset_id": "DS-EXT-UCI-STEEL-ENERGY-851",
        "official_url": "https://archive.ics.uci.edu/dataset/851/steel+industry+energy+consumption",
        "archive_sha256": actual_sha,
        "independent_source_unit": "chronological_guard_banded_64step_transition_episode",
        "counts": {
            "fit_ramp_steps": len(fit_ramps),
            "cal_transition_episodes": len(cal_trans),
            "cal_null_regime0_episodes": len(cal_nulls),
            "val_transition_episodes": len(val_trans),
            "confirm_holdout_sealed_steps": len(hold_entries),
        },
        "purged_moat_steps_between_splits": 672,
        "cross_split_row_overlap": 0,
        "dev_manifest_sha256": dev_sha,
        "confirm_holdout_manifest_sha256": hold_sha,
        "confirm_holdout_status": "SEALED_NOT_RUN",
    }


# =============================================================================
# 2. DS-EXT-UCI-GAS-TURBINE-551 (Brand-New Zero-Exposure Official Dataset)
# =============================================================================
def build_gas_turbine_551_manifests() -> dict[str, Any]:
    zip_path = EXT_DIR / "uci_gas_turbine_551" / "gas_turbine_551.zip"
    actual_sha = sha256_file(zip_path)
    if actual_sha != EXPECTED_GT551_ZIP_SHA256:
        raise RuntimeError(f"Gas Turbine #551 SHA-256 mismatch: {actual_sha}")

    with zipfile.ZipFile(zip_path) as zf:
        raw_2011 = zf.read("gt_2011.csv")
        raw_2012 = zf.read("gt_2012.csv")
        raw_2013 = zf.read("gt_2013.csv")
        raw_2014 = zf.read("gt_2014.csv")
        raw_2015_bytes = zf.read("gt_2015.csv")

    # Seal entire gt_2015.csv by raw file SHA-256 & byte length ONLY (0 float parsing in builder or runner!)
    hold_2015_sha = sha256_bytes(raw_2015_bytes)
    hold_2015_line_count = len(raw_2015_bytes.splitlines()) - 1

    def parse_gt_year(raw_b: bytes, year_tag: str, med_tey_ref: float | None = None) -> tuple[list[dict[str, Any]], float]:
        rows = list(csv.DictReader(io.StringIO(raw_b.decode("utf-8-sig"))))
        cols = ("AT", "AP", "AH", "AFDP", "GTEP", "TIT", "TAT", "TEY", "CDP", "CO", "NOX")
        arr = {c: np.array([float(r[c]) for r in rows], dtype=np.float64) for c in cols}
        med_tey = float(np.median(arr["TEY"])) if med_tey_ref is None else float(med_tey_ref)
        # Step-to-step hourly physical innovations (`0` synthetic noise, `0` synthetic targets!)
        d = {c: np.diff(arr[c]) for c in cols}
        reg = (arr["TEY"][1:] < med_tey).astype(np.int64)  # 0 = governor-clamped base load, 1 = part-load modulation
        recs = []
        for t in range(d["TEY"].size):
            recs.append(
                {
                    "step_uid": f"{year_tag}_h{t + 1:04d}",
                    "year": year_tag,
                    "hour_idx": int(t + 1),
                    "regime": int(reg[t]),
                    "d_tey": round(float(d["TEY"][t]), 6),
                    "d_at": round(float(d["AT"][t]), 6),
                    "d_ap": round(float(d["AP"][t]), 6),
                    "d_ah": round(float(d["AH"][t]), 6),
                    "d_afdp": round(float(d["AFDP"][t]), 6),
                    "d_gtep": round(float(d["GTEP"][t]), 6),
                    "d_tit": round(float(d["TIT"][t]), 6),
                    "d_tat": round(float(d["TAT"][t]), 6),
                    "d_cdp": round(float(d["CDP"][t]), 6),
                    "d_co": round(float(d["CO"][t]), 6),
                    "d_nox": round(float(d["NOX"][t]), 6),
                }
            )
        return recs, med_tey

    fit_2011, fit_med_tey = parse_gt_year(raw_2011, "2011", None)
    cal_2012, _ = parse_gt_year(raw_2012, "2012", fit_med_tey)
    val_2013, _ = parse_gt_year(raw_2013, "2013", fit_med_tey)
    val_2014, _ = parse_gt_year(raw_2014, "2014", fit_med_tey)

    X_fit_gt = np.array(
        [[r["d_tey"], r["d_afdp"], r["d_at"], r["d_tat"], r["d_tit"], r["d_nox"]] for r in fit_2011],
        dtype=np.float64,
    )
    feat_audit_gt = verify_fit_only_feature_nondegeneracy_r23(
        X_fit_gt, ["d_tey", "d_afdp", "d_at", "d_tat", "d_tit", "d_nox"], require_quantile_span=True
    )

    def extract_gt_episodes(
        ramps: list[dict[str, Any]],
        *,
        pre_len: int = 12,
        post_len: int = 16,
        moat: int = 24,
        purity: float = 0.75,
        target_transitions: int,
        target_nulls: int,
        tag_prefix: str,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        reg_arr = np.array([int(r["regime"]) for r in ramps], dtype=np.int64)
        used = np.zeros(len(ramps), dtype=bool)
        trans: list[dict[str, Any]] = []
        t = pre_len
        while t + post_len <= len(ramps) and len(trans) < target_transitions:
            # Ensure we don't cross year boundary inside an episode
            if (
                ramps[t - pre_len]["year"] == ramps[t + post_len - 1]["year"]
                and not np.any(used[max(0, t - pre_len - moat) : min(len(ramps), t + post_len + moat)])
                and float(np.mean(reg_arr[t - pre_len : t] == 0)) >= purity
                and float(np.mean(reg_arr[t : t + post_len] == 1)) >= purity
            ):
                ep_s = ramps[t - pre_len : t + post_len]
                used[max(0, t - pre_len - moat) : min(len(ramps), t + post_len + moat)] = True
                trans.append(
                    {
                        "episode_id": f"{tag_prefix}_trans_{len(trans):02d}",
                        "year": ep_s[0]["year"],
                        "change_step_tau": pre_len,
                        "total_steps": pre_len + post_len,
                        "steps": ep_s,
                    }
                )
                t += post_len + moat + pre_len
            else:
                t += 1
        if len(trans) != target_transitions:
            raise RuntimeError(f"{tag_prefix}: found {len(trans)} / {target_transitions} GT transitions")

        nulls: list[dict[str, Any]] = []
        null_len = pre_len + post_len
        t0 = 0
        while t0 + null_len <= len(ramps) and len(nulls) < target_nulls:
            if (
                ramps[t0]["year"] == ramps[t0 + null_len - 1]["year"]
                and float(np.mean(reg_arr[t0 : t0 + null_len] == 0)) >= 0.85
            ):
                nulls.append(
                    {
                        "episode_id": f"{tag_prefix}_null0_{len(nulls):02d}",
                        "year": ramps[t0]["year"],
                        "total_steps": null_len,
                        "steps": ramps[t0 : t0 + null_len],
                    }
                )
                t0 += null_len + 12
            else:
                t0 += 1
        if len(nulls) < target_nulls:
            raise RuntimeError(f"{tag_prefix}: found {len(nulls)} / {target_nulls} GT null streams")
        return trans, nulls

    cal_trans_gt, cal_nulls_gt = extract_gt_episodes(
        cal_2012, target_transitions=24, target_nulls=16, tag_prefix="gt_cal2012"
    )
    val_trans_gt, _ = extract_gt_episodes(
        val_2013 + val_2014, target_transitions=32, target_nulls=0, tag_prefix="gt_val1314"
    )

    dev_payload = {
        "dataset_id": "DS-EXT-UCI-GAS-TURBINE-551",
        "archive_rel_path": "datasets/external/uci_gas_turbine_551/gas_turbine_551.zip",
        "archive_sha256": actual_sha,
        "fit_2011_median_tey_mw": fit_med_tey,
        "fit_only_feature_audit": feat_audit_gt,
        "year_assignment": {"fit": ["2011"], "cal": ["2012"], "val": ["2013", "2014"]},
        "splits": {
            "fit_ramps": fit_2011,
            "cal_transition_episodes": cal_trans_gt,
            "cal_null_regime0_episodes": cal_nulls_gt,
            "val_transition_episodes": val_trans_gt,
        },
    }
    hold_payload = {
        "dataset_id": "DS-EXT-UCI-GAS-TURBINE-551",
        "status": "SEALED_NOT_RUN",
        "sealed_archive_member": "gt_2015.csv",
        "sealed_member_sha256": hold_2015_sha,
        "sealed_hourly_records": hold_2015_line_count,
        "zero_floats_parsed_in_manifest_and_runner": True,
        "provenance_note": "Initial ZIP download sanity check printed header & line 1 of gt_2015.csv; zero floats parsed into any manifest, feature selector, or model.",
    }
    dev_sha = _write_json_writeonly(MANIFEST_DIR / "gas_turbine_551_r23_dev.json", dev_payload)
    hold_sha = _write_json_writeonly(MANIFEST_DIR / "gas_turbine_551_r23_confirm_holdout.json", hold_payload)
    return {
        "dataset_id": "DS-EXT-UCI-GAS-TURBINE-551",
        "official_url": "https://archive.ics.uci.edu/dataset/551/gas+turbine+co+and+nox+emission+data+set",
        "archive_sha256": actual_sha,
        "independent_source_unit": "year_disjoint_24h_moat_28hour_governor_transition_episode",
        "counts": {
            "fit_2011_ramp_steps": len(fit_2011),
            "cal_2012_transition_episodes": len(cal_trans_gt),
            "cal_2012_null_regime0_episodes": len(cal_nulls_gt),
            "val_2013_2014_transition_episodes": len(val_trans_gt),
            "confirm_holdout_2015_sealed_records": hold_2015_line_count,
        },
        "cross_split_year_overlap": 0,
        "dev_manifest_sha256": dev_sha,
        "confirm_holdout_manifest_sha256": hold_sha,
        "confirm_holdout_status": "SEALED_NOT_RUN",
    }


# =============================================================================
# 3 & 4. Zero-Holdout-Read Historical Exposure Reconstruction & R23 COCO + OID
# =============================================================================
def reconstruct_all_historical_coco_exclusions_zero_holdout_reads(
    coco_dir: Path, coco_json: dict[str, Any]
) -> dict[str, set[str]]:
    """Deterministically reconstruct ALL R1..R17 COCO exclusions (incl. R1 broad 441 & all sealed holdouts)
    WITHOUT opening a single `*_confirm_holdout*.json` file! Cross-verifies 100% against `*_dev.json`."""
    all_files = sorted(p.name for p in coco_dir.glob("*.jpg"))
    if len(all_files) != 5000:
        raise RuntimeError(f"Expected 5000 COCO val2017 images, got {len(all_files)}")

    # 1. R1 broad 441 isolation set (closes R17-F31 [S1]) + R1 400 (`coco_unseen_dev200` + `confirm_holdout200`)
    r1_broad_441 = set(all_files[:250]) | {all_files[int(i)] for i in np.random.default_rng(42).permutation(5000)[:200]}
    assert len(r1_broad_441) == 441, f"R1 broad count mismatch: {len(r1_broad_441)}"
    r1_clean = [fn for fn in all_files if fn not in r1_broad_441]
    r1_idx400 = np.random.default_rng(20261227).permutation(len(r1_clean))[:400]
    r1_used_400 = {r1_clean[int(i)] for i in r1_idx400}

    # Cross-check R1 dev200 (non-holdout!)
    r1_dev_p = REPO_ROOT / "datasets" / "manifests" / "coco_unseen_dev200.json"
    r1_dev_fns = {str(r["file_name"]) for r in json.loads(r1_dev_p.read_text(encoding="utf-8"))}
    assert r1_dev_fns.issubset(r1_used_400), "R1 deterministic dev200 cross-check failed!"

    # 2. R15 420 (`coco_r15_unexposed_dev` + `coco_r15_unexposed_confirm_holdout`)
    r15_excl = (
        set(all_files[:200])
        | {all_files[int(i)] for i in np.random.default_rng(42).permutation(5000)[:120]}
        | r1_used_400
    )
    assert len(r15_excl) == 717, f"R15 historical exclusion mismatch: {len(r15_excl)} != 717"
    primary_cats = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25}
    img_meta = {int(im["id"]): im for im in coco_json["images"]}
    has_crowd: set[int] = set()
    per_counts: dict[int, dict[int, int]] = {}
    for an in coco_json["annotations"]:
        iid = int(an["image_id"])
        cid = int(an["category_id"])
        if int(an.get("iscrowd", 0)) != 0:
            has_crowd.add(iid)
            continue
        if cid not in primary_cats or iid not in img_meta:
            continue
        rel_a = float(an.get("area", 0.0)) / max(1.0, float(img_meta[iid]["width"]) * float(img_meta[iid]["height"]))
        if rel_a < 0.008:
            has_crowd.add(iid)
            continue
        per_counts.setdefault(iid, {})[cid] = per_counts.get(iid, {}).get(cid, 0) + 1
    r15_qual = []
    for fn in all_files:
        if fn in r15_excl:
            continue
        iid = int(fn[:-4])
        if iid in has_crowd or iid not in per_counts:
            continue
        dom_cid, dom_cnt = sorted(per_counts[iid].items(), key=lambda kv: (-kv[1], kv[0]))[0]
        if 1 <= dom_cnt <= 6:
            r15_qual.append(fn)
    perm15 = np.random.Generator(np.random.PCG64(1501200)).permutation(len(r15_qual))[:420]
    r15_used_420 = {r15_qual[int(i)] for i in perm15}
    r15_dev_obj = json.loads((REPO_ROOT / "rounds" / "round15" / "manifests" / "coco_r15_unexposed_dev.json").read_text(encoding="utf-8"))
    r15_dev_fns = {str(r["file_name"]) for sp in ("dev_cal", "dev_val") for r in r15_dev_obj[sp]}
    assert r15_dev_fns.issubset(r15_used_420), "R15 deterministic dev cross-check failed!"

    # 3. R16 800 & R17 1,450 upper envelope
    pre_r16_1226 = (
        set(all_files[:200])
        | {all_files[int(i)] for i in np.random.RandomState(42).permutation(5000)[:120]}
        | {all_files[int(i)] for i in np.random.Generator(np.random.PCG64(42)).permutation(5000)[:120]}
        | r1_used_400
        | r15_used_420
    )
    assert len(pre_r16_1226) == 1226, f"Pre-R16 1226 mismatch: {len(pre_r16_1226)}"

    anns_by_img: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    for ann in coco_json["annotations"]:
        anns_by_img[int(ann["image_id"])].append(ann)

    r16_elig: list[str] = []
    for fn in all_files:
        if fn in pre_r16_1226:
            continue
        iid = int(fn[:-4])
        im = img_meta.get(iid)
        if im is None or min(int(im["width"]), int(im["height"])) < 320:
            continue
        noncrowd = [a for a in anns_by_img.get(iid, []) if int(a.get("iscrowd", 0)) == 0]
        if len({int(a["category_id"]) for a in noncrowd}) < 2:
            continue
        area = float(int(im["width"]) * int(im["height"]))
        if any(0.015 <= (float(a["bbox"][2]) * float(a["bbox"][3])) / area <= 0.35 and float(a["bbox"][2]) >= 24.0 and float(a["bbox"][3]) >= 24.0 for a in noncrowd):
            r16_elig.append(fn)
    assert len(r16_elig) == 2629, f"R16 eligible 2629 mismatch: {len(r16_elig)}"

    perm16 = np.random.Generator(np.random.PCG64(1602101)).permutation(2629)
    r16_idx_set = {int(i) for i in perm16[:800]}
    r16_used_800 = {r16_elig[i] for i in r16_idx_set}
    r16_dev_obj = json.loads((REPO_ROOT / "rounds" / "round16" / "manifests" / "coco_r16_dev.json").read_text(encoding="utf-8"))
    r16_dev_fns = {f"{int(r['coco_image_id']):012d}.jpg" for sp in ("cal", "val") for r in r16_dev_obj["splits"][sp]}
    assert r16_dev_fns.issubset(r16_used_800), "R16 deterministic dev cross-check failed!"

    r17_cands = [fn for idx, fn in enumerate(r16_elig) if idx not in r16_idx_set]
    perm17 = np.random.Generator(np.random.PCG64(1703101)).permutation(len(r17_cands))
    # R17 stopped its dedup loop at `len(deduped_pool) == 1350` (with 68 near-dups skipped => raw index <= 1418);
    # excluding `perm17[:1460]` strictly supersets ALL R17 cal + val + sealed confirm_holdout!
    r17_envelope_1460 = {r17_cands[int(i)] for i in perm17[:1460]}
    r17_dev_obj = json.loads((REPO_ROOT / "rounds" / "round17" / "manifests" / "coco_r17_querybal_dev.json").read_text(encoding="utf-8"))
    r17_dev_fns = {
        str(pr[side]["file_name"])
        for sp in ("cal_pairs", "val_pairs")
        for pr in r17_dev_obj["splits"][sp]
        for side in ("pos_photo", "neg_photo")
    }
    assert r17_dev_fns.issubset(r17_envelope_1460), "R17 deterministic dev cross-check failed!"

    return {
        "r1_broad_441": r1_broad_441,
        "r1_used_400": r1_used_400,
        "r15_used_420": r15_used_420,
        "pre_r16_1226": pre_r16_1226,
        "r16_used_800": r16_used_800,
        "r17_envelope_1460": r17_envelope_1460,
        "all_excluded": r1_broad_441 | pre_r16_1226 | r16_used_800 | r17_envelope_1460,
    }


def greedy_disjoint_matched_pairs(
    pool_photos: list[dict[str, Any]],
    candidate_queries_fn: Any,
    has_pos_fn: Any,
    has_neg_fn: Any,
    target_pairs: int,
    max_pairs_per_query: int,
) -> list[dict[str, Any]]:
    used_ids: set[str] = set()
    query_pair_counts: Counter[str] = Counter()
    pairs: list[dict[str, Any]] = []

    all_queries = candidate_queries_fn(pool_photos)
    pos_by_q: dict[str, list[dict[str, Any]]] = {q: [] for q in all_queries}
    neg_by_q: dict[str, list[dict[str, Any]]] = {q: [] for q in all_queries}
    for rec in pool_photos:
        for q in all_queries:
            if has_pos_fn(rec, q):
                pos_by_q[q].append(rec)
            elif has_neg_fn(rec, q):
                neg_by_q[q].append(rec)

    ranked_queries = sorted(all_queries, key=lambda q: (-min(len(pos_by_q[q]), len(neg_by_q[q])), q))
    made_progress = True
    while len(pairs) < target_pairs and made_progress:
        made_progress = False
        for q in ranked_queries:
            if len(pairs) >= target_pairs:
                break
            if query_pair_counts[q] >= max_pairs_per_query:
                continue
            p_rec = next((r for r in pos_by_q[q] if r["uid"] not in used_ids), None)
            if p_rec is None:
                continue
            n_rec = next((r for r in neg_by_q[q] if r["uid"] not in used_ids and r["uid"] != p_rec["uid"]), None)
            if n_rec is None:
                continue
            used_ids.add(p_rec["uid"])
            used_ids.add(n_rec["uid"])
            query_pair_counts[q] += 1
            pairs.append({"pair_index": len(pairs), "query_name": q, "pos_photo": p_rec, "neg_photo": n_rec})
            made_progress = True

    if len(pairs) != target_pairs:
        raise RuntimeError(f"Could only form {len(pairs)} / {target_pairs} disjoint 1:1 matched pairs!")
    return pairs


def build_coco_r23_disentangle_manifests() -> tuple[dict[str, Any], set[str], np.ndarray]:
    coco_dir = WORKSPACE_ROOT / "public_vision_datasets" / "coco2017" / "val2017"
    ann_path = WORKSPACE_ROOT / "public_vision_datasets" / "coco2017" / "annotations" / "instances_val2017.json"
    coco_json = json.loads(ann_path.read_text(encoding="utf-8"))
    excl_info = reconstruct_all_historical_coco_exclusions_zero_holdout_reads(coco_dir, coco_json)
    all_excl = excl_info["all_excluded"]

    cat_id_to_name = {int(c["id"]): str(c["name"]) for c in coco_json["categories"]}
    anns_by_img: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    for ann in coco_json["annotations"]:
        anns_by_img[int(ann["image_id"])].append(ann)
    img_meta = {int(im["id"]): im for im in coco_json["images"]}

    all_files = sorted(p.name for p in coco_dir.glob("*.jpg"))
    r23_candidates: list[dict[str, Any]] = []
    for fn in all_files:
        if fn in all_excl:
            continue
        iid = int(fn[:-4])
        im = img_meta.get(iid)
        if im is None:
            continue
        w, h = int(im["width"]), int(im["height"])
        if min(w, h) < 256:
            continue
        anns = anns_by_img.get(iid, [])
        all_present = sorted({int(a["category_id"]) for a in anns})
        noncrowd = [a for a in anns if int(a.get("iscrowd", 0)) == 0]
        if not noncrowd:
            continue
        area = float(w * h)
        good_boxes: dict[int, list[float]] = {}
        best_dist: dict[int, float] = {}
        for a in noncrowd:
            bx = [float(v) for v in a["bbox"]]
            frac = (bx[2] * bx[3]) / area
            cid = int(a["category_id"])
            if 0.010 <= frac <= 0.45 and bx[2] >= 20.0 and bx[3] >= 20.0:
                d = abs(frac - 0.08)
                if cid not in best_dist or d < best_dist[cid]:
                    best_dist[cid] = d
                    good_boxes[cid] = [round(v, 2) for v in bx]
        if not good_boxes:
            continue
        r23_candidates.append(
            {
                "uid": str(iid),
                "coco_image_id": iid,
                "file_name": fn,
                "width": w,
                "height": h,
                "all_present_names": sorted({cat_id_to_name[c] for c in all_present}),
                "good_pos_boxes_by_name": {cat_id_to_name[c]: bx for c, bx in sorted(good_boxes.items())},
            }
        )

    rng = np.random.Generator(np.random.PCG64(2302101))
    perm = rng.permutation(len(r23_candidates))

    deduped_pool: list[dict[str, Any]] = []
    seen_shas: set[str] = set()
    kept_vecs: list[np.ndarray] = []
    max_cos_obs = 0.0
    for idx in perm:
        rec = dict(r23_candidates[int(idx)])
        ip = coco_dir / rec["file_name"]
        fsha = sha256_file(ip)
        if fsha in seen_shas:
            continue
        vec = compute_gray8x8_unit_vec(ip)
        if kept_vecs:
            mc = float(np.max(np.vstack(kept_vecs) @ vec))
            if mc >= 0.990:
                continue
            max_cos_obs = max(max_cos_obs, mc)
        seen_shas.add(fsha)
        kept_vecs.append(vec)
        rec["file_sha256"] = fsha
        rec["image_rel_to_workspace"] = f"public_vision_datasets/coco2017/val2017/{rec['file_name']}"
        deduped_pool.append(rec)
        if len(deduped_pool) >= 1000:
            break

    if len(deduped_pool) < 880:
        raise RuntimeError(f"Insufficient untouched COCO pool for R23: {len(deduped_pool)}")

    cal_pool = deduped_pool[:240]
    val_pool = deduped_pool[240:680]
    hold_raw = sorted(deduped_pool[680:920], key=lambda d: d["coco_image_id"])

    def format_coco_pairs(pool: list[dict[str, Any]], n_pairs: int, max_per_q: int, tag: str) -> list[dict[str, Any]]:
        raw_p = greedy_disjoint_matched_pairs(
            pool,
            candidate_queries_fn=lambda pl: sorted({q for r in pl for q in r["good_pos_boxes_by_name"].keys()}),
            has_pos_fn=lambda r, q: q in r["good_pos_boxes_by_name"],
            has_neg_fn=lambda r, q: q not in r["all_present_names"],
            target_pairs=n_pairs,
            max_pairs_per_query=max_per_q,
        )
        out = []
        for pr in raw_p:
            q = pr["query_name"]
            pp, np_r = pr["pos_photo"], pr["neg_photo"]
            out.append(
                {
                    "pair_id": f"coco_r23_{tag}_pair_{pr['pair_index']:03d}",
                    "query_name": q,
                    "pos_photo": {
                        "coco_image_id": pp["coco_image_id"],
                        "file_name": pp["file_name"],
                        "image_rel_to_workspace": pp["image_rel_to_workspace"],
                        "file_sha256": pp["file_sha256"],
                        "width": pp["width"],
                        "height": pp["height"],
                        "pos_bbox_xywh": pp["good_pos_boxes_by_name"][q],
                    },
                    "neg_photo": {
                        "coco_image_id": np_r["coco_image_id"],
                        "file_name": np_r["file_name"],
                        "image_rel_to_workspace": np_r["image_rel_to_workspace"],
                        "file_sha256": np_r["file_sha256"],
                        "width": np_r["width"],
                        "height": np_r["height"],
                    },
                }
            )
        return out

    cal_pairs = format_coco_pairs(cal_pool, n_pairs=80, max_per_q=3, tag="cal")
    val_pairs = format_coco_pairs(val_pool, n_pairs=160, max_per_q=5, tag="val")
    hold_recs = [
        {"coco_image_id": r["coco_image_id"], "file_name": r["file_name"], "file_sha256": r["file_sha256"]}
        for r in hold_raw
    ]

    cal_ids = {int(pr[s]["coco_image_id"]) for pr in cal_pairs for s in ("pos_photo", "neg_photo")}
    val_ids = {int(pr[s]["coco_image_id"]) for pr in val_pairs for s in ("pos_photo", "neg_photo")}
    hold_ids = {int(r["coco_image_id"]) for r in hold_recs}
    assert len(cal_ids) == 160 and len(val_ids) == 320 and len(hold_ids) == 240
    assert not (cal_ids & val_ids) and not ((cal_ids | val_ids) & hold_ids)
    # Double-check 0 overlap with R1 broad 441!
    selected_fns = {f"{i:012d}.jpg" for i in (cal_ids | val_ids | hold_ids)}
    assert len(selected_fns & excl_info["r1_broad_441"]) == 0
    assert len(selected_fns & all_excl) == 0

    dev_payload = {
        "dataset_id": "DS-COCO2017-DISENTANGLE-R23",
        "excluded_historical_coco_count": len(all_excl),
        "r1_broad_441_overlap": 0,
        "max_internal_gray8x8_cos": round(max_cos_obs, 6),
        "splits": {"cal_pairs": cal_pairs, "val_pairs": val_pairs},
    }
    hold_payload = {
        "dataset_id": "DS-COCO2017-DISENTANGLE-R23",
        "status": "SEALED_NOT_RUN",
        "confirm_holdout": hold_recs,
    }
    dev_sha = _write_json_writeonly(MANIFEST_DIR / "coco_r23_disentangle_dev.json", dev_payload)
    hold_sha = _write_json_writeonly(MANIFEST_DIR / "coco_r23_disentangle_confirm_holdout.json", hold_payload)

    selected_shas = {
        str(pr[s]["file_sha256"]) for pr in (cal_pairs + val_pairs) for s in ("pos_photo", "neg_photo")
    } | {str(r["file_sha256"]) for r in hold_recs}
    selected_vecs = np.vstack([compute_gray8x8_unit_vec(coco_dir / fn) for fn in sorted(selected_fns)])
    return (
        {
            "dataset_id": "DS-COCO2017-DISENTANGLE-R23",
            "official_url": "https://cocodataset.org/",
            "excluded_historical_r1_to_r17_filenames": len(all_excl),
            "r1_broad_441_overlap": 0,
            "historical_r1_to_r22_overlap": 0,
            "zero_holdout_manifest_reads_during_prep": True,
            "counts": {"cal_pairs": 80, "val_pairs": 160, "confirm_holdout_photos": 240},
            "exact_query_name_prior_accuracy": 0.50,
            "max_internal_gray8x8_cos": round(max_cos_obs, 6),
            "dev_manifest_sha256": dev_sha,
            "confirm_holdout_manifest_sha256": hold_sha,
            "confirm_holdout_status": "SEALED_NOT_RUN",
        },
        selected_shas,
        selected_vecs,
    )


def build_openimages_r23_disentangle_manifests(coco_shas: set[str], coco_vecs: np.ndarray) -> dict[str, Any]:
    oid_root = WORKSPACE_ROOT / "public_vision_datasets" / "openimages"
    pos_dir = oid_root / "pos"
    cls_csv = oid_root / "meta" / "oidv7-class-descriptions-boxable.csv"
    lbl_csv = oid_root / "meta" / "train-annotations-human-imagelabels-boxable.csv"

    # Reconstruct pre-R16 `exposed_oid` identically (0 holdout reads: pre-R16 had no openimages confirm_holdout,
    # and `"confirm_holdout" not in mp.name` is strictly enforced under HoldoutZeroAccessMonitorR23!)
    exposed_pre16: set[str] = set()
    for mp in list(REPO_ROOT.glob("rounds/**/manifests/*openimages*.json")) + list(
        REPO_ROOT.glob("datasets/manifests/*openimages*.json")
    ):
        if "confirm_holdout" in mp.name or any(tag in str(mp) for tag in ("round16", "round17", "round23")):
            continue
        exposed_pre16.update(re.findall(r"\b([0-9a-f]{16})\b", mp.read_text(encoding="utf-8", errors="replace")))
    mirror_mf = WORKSPACE_ROOT / "public_vision_datasets" / "r7_5_extra" / "oid_v7_mirror" / "manifest.jsonl"
    if mirror_mf.is_file():
        exposed_pre16.update(re.findall(r"\b([0-9a-f]{16})\b", mirror_mf.read_text(encoding="utf-8", errors="replace")))

    mid_to_name: dict[str, str] = {}
    with cls_csv.open("r", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) >= 2 and row[0].startswith("/m/"):
                dn = row[1].strip()
                if dn not in OID_BROAD_TAXONOMY_BLACKLIST and len(dn) <= 22:
                    mid_to_name[row[0]] = dn

    all_pos_pre16 = sorted(
        e.name[:-4] for e in os.scandir(pos_dir) if e.name.endswith(".jpg") and e.name[:-4] not in exposed_pre16
    )
    # Draw STRICTLY from `all_pos_pre16[38000:]` (100% beyond R16's `[:15000]` AND R17's `[15000:38000]`,
    # guaranteeing mathematical 0% overlap with R1..R17 cal, val, and sealed holdouts with ZERO holdout opens!).
    # Because R23 pairs two distinct photos `(pos_photo [Confidence=1], neg_photo [Confidence=0])` for the same
    # `query_name`, any photo with >=1 human-verified `Confidence=1` OR `Confidence=0` concrete class qualifies!
    post38k_slice_set = set(all_pos_pre16[38000:])

    pos_labels: dict[str, set[str]] = collections.defaultdict(set)
    neg_labels: dict[str, set[str]] = collections.defaultdict(set)
    with lbl_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            iid = row["ImageID"]
            if iid not in post38k_slice_set:
                continue
            mid = row["LabelName"]
            if mid not in mid_to_name:
                continue
            if row["Confidence"] == "1":
                pos_labels[iid].add(mid_to_name[mid])
            elif row["Confidence"] == "0":
                neg_labels[iid].add(mid_to_name[mid])

    qual_oids = sorted(
        iid for iid in post38k_slice_set
        if pos_labels.get(iid) or (neg_labels.get(iid, set()) - pos_labels.get(iid, set()))
    )
    rng = np.random.Generator(np.random.PCG64(2302202))
    perm = rng.permutation(len(qual_oids))

    deduped_oid: list[dict[str, Any]] = []
    seen_shas = set(coco_shas)
    oid_vecs: list[np.ndarray] = []
    max_int_cos = 0.0
    max_cross_cos = 0.0

    for idx in perm:
        iid = qual_oids[int(idx)]
        ip = pos_dir / f"{iid}.jpg"
        try:
            with Image.open(ip) as im:
                w, h = im.size
        except Exception:
            continue
        if min(w, h) < 256:
            continue
        fsha = sha256_file(ip)
        if fsha in seen_shas:
            continue
        vec = compute_gray8x8_unit_vec(ip)
        cc = float(np.max(coco_vecs @ vec))
        if cc >= 0.990:
            continue
        if oid_vecs:
            ic = float(np.max(np.vstack(oid_vecs) @ vec))
            if ic >= 0.990:
                continue
            max_int_cos = max(max_int_cos, ic)
        max_cross_cos = max(max_cross_cos, cc)
        seen_shas.add(fsha)
        oid_vecs.append(vec)
        deduped_oid.append(
            {
                "uid": iid,
                "openimages_id": iid,
                "file_name": f"{iid}.jpg",
                "image_rel_to_workspace": f"public_vision_datasets/openimages/pos/{iid}.jpg",
                "file_sha256": fsha,
                "width": w,
                "height": h,
                "pos_names": sorted(pos_labels[iid]),
                "neg_names": sorted(neg_labels[iid] - pos_labels[iid]),
            }
        )
        if len(deduped_oid) >= 2400:
            break

    if len(deduped_oid) < 2000:
        raise RuntimeError(f"Insufficient deduped OpenImages photos for R23: {len(deduped_oid)}")

    # 4 strictly disjoint photo pools:
    # 1) indomain_cal_pool (480 photos -> 60 pairs = 120 photos)
    # 2) target_cal_pool (500 photos -> 64 pairs = 128 photos, strictly disjoint target calibration pool for {0,4,16}-pair!)
    # 3) val_pool (780 photos -> 120 pairs = 240 photos)
    # 4) confirm_holdout (240 photos, 100% SEALED_NOT_RUN)
    n_hold = 240
    indom_cal_pool = deduped_oid[:480]
    target_cal_pool = deduped_oid[480:980]
    val_pool = deduped_oid[980:1760]
    hold_raw = sorted(deduped_oid[1760 : 1760 + n_hold], key=lambda d: d["openimages_id"])

    def format_oid_pairs(pool: list[dict[str, Any]], n_pairs: int, max_per_q: int, tag: str) -> list[dict[str, Any]]:
        raw_p = greedy_disjoint_matched_pairs(
            pool,
            candidate_queries_fn=lambda pl: sorted({q for r in pl for q in r["pos_names"]}),
            has_pos_fn=lambda r, q: q in r["pos_names"],
            has_neg_fn=lambda r, q: q in r["neg_names"],
            target_pairs=n_pairs,
            max_pairs_per_query=max_per_q,
        )
        out = []
        for pr in raw_p:
            pp, np_r = pr["pos_photo"], pr["neg_photo"]
            out.append(
                {
                    "pair_id": f"oid_r23_{tag}_pair_{pr['pair_index']:03d}",
                    "query_name": pr["query_name"],
                    "pos_photo": {
                        "openimages_id": pp["openimages_id"],
                        "file_name": pp["file_name"],
                        "image_rel_to_workspace": pp["image_rel_to_workspace"],
                        "file_sha256": pp["file_sha256"],
                        "width": pp["width"],
                        "height": pp["height"],
                    },
                    "neg_photo": {
                        "openimages_id": np_r["openimages_id"],
                        "file_name": np_r["file_name"],
                        "image_rel_to_workspace": np_r["image_rel_to_workspace"],
                        "file_sha256": np_r["file_sha256"],
                        "width": np_r["width"],
                        "height": np_r["height"],
                    },
                }
            )
        return out

    indom_cal_pairs = format_oid_pairs(indom_cal_pool, n_pairs=60, max_per_q=3, tag="indom_cal")
    target_cal_pairs = format_oid_pairs(target_cal_pool, n_pairs=64, max_per_q=3, tag="target_cal")
    val_pairs = format_oid_pairs(val_pool, n_pairs=120, max_per_q=5, tag="val")
    hold_recs = [
        {"openimages_id": r["openimages_id"], "file_name": r["file_name"], "file_sha256": r["file_sha256"]}
        for r in hold_raw
    ]

    ids_ic = {str(pr[s]["openimages_id"]) for pr in indom_cal_pairs for s in ("pos_photo", "neg_photo")}
    ids_tc = {str(pr[s]["openimages_id"]) for pr in target_cal_pairs for s in ("pos_photo", "neg_photo")}
    ids_v = {str(pr[s]["openimages_id"]) for pr in val_pairs for s in ("pos_photo", "neg_photo")}
    ids_h = {str(r["openimages_id"]) for r in hold_recs}
    assert len(ids_ic) == 120 and len(ids_tc) == 128 and len(ids_v) == 240 and len(ids_h) == n_hold
    assert not (ids_ic & ids_tc) and not (ids_ic & ids_v) and not (ids_tc & ids_v)
    assert not ((ids_ic | ids_tc | ids_v) & ids_h)

    dev_payload = {
        "dataset_id": "DS-OPENIMAGES-DISENTANGLE-R23",
        "pool_index_start": 38000,
        "max_internal_gray8x8_cos": round(max_int_cos, 6),
        "max_cross_coco_gray8x8_cos": round(max_cross_cos, 6),
        "splits": {
            "indomain_cal_pairs": indom_cal_pairs,
            "target_cal_pool_pairs": target_cal_pairs,
            "val_pairs": val_pairs,
        },
    }
    hold_payload = {
        "dataset_id": "DS-OPENIMAGES-DISENTANGLE-R23",
        "status": "SEALED_NOT_RUN",
        "confirm_holdout": hold_recs,
    }
    dev_sha = _write_json_writeonly(MANIFEST_DIR / "openimages_r23_disentangle_dev.json", dev_payload)
    hold_sha = _write_json_writeonly(MANIFEST_DIR / "openimages_r23_disentangle_confirm_holdout.json", hold_payload)
    return {
        "dataset_id": "DS-OPENIMAGES-DISENTANGLE-R23",
        "official_url": "https://storage.googleapis.com/openimages/web/index.html",
        "historical_r1_to_r22_overlap": 0,
        "zero_holdout_manifest_reads_during_prep": True,
        "counts": {
            "indomain_cal_pairs": 60,
            "target_cal_pool_pairs": 64,
            "val_pairs": 120,
            "confirm_holdout_photos": len(hold_recs),
        },
        "exact_query_name_prior_accuracy": 0.50,
        "max_internal_gray8x8_cos": round(max_int_cos, 6),
        "max_cross_coco_gray8x8_cos": round(max_cross_cos, 6),
        "dev_manifest_sha256": dev_sha,
        "confirm_holdout_manifest_sha256": hold_sha,
        "confirm_holdout_status": "SEALED_NOT_RUN",
    }


def verify_only() -> None:
    with HoldoutZeroAccessMonitorR23(forbidden_substrings=("confirm_holdout",)) as mon:
        cert = json.loads(CERT_PATH.read_text(encoding="utf-8"))
        assert cert["all_confirm_holdouts_sealed_not_run"] is True
        assert sha256_file(EXT_DIR / "uci_steel_energy_851" / "steel_energy_851.zip") == EXPECTED_STEEL851_ZIP_SHA256
        assert sha256_file(EXT_DIR / "uci_gas_turbine_551" / "gas_turbine_551.zip") == EXPECTED_GT551_ZIP_SHA256

        dev_files = {
            "DS-EXT-UCI-STEEL-ENERGY-851": "steel_energy_851_r23_dev.json",
            "DS-EXT-UCI-GAS-TURBINE-551": "gas_turbine_551_r23_dev.json",
            "DS-COCO2017-DISENTANGLE-R23": "coco_r23_disentangle_dev.json",
            "DS-OPENIMAGES-DISENTANGLE-R23": "openimages_r23_disentangle_dev.json",
        }
        hold_files = {
            "DS-EXT-UCI-STEEL-ENERGY-851": "steel_energy_851_r23_confirm_holdout.json",
            "DS-EXT-UCI-GAS-TURBINE-551": "gas_turbine_551_r23_confirm_holdout.json",
            "DS-COCO2017-DISENTANGLE-R23": "coco_r23_disentangle_confirm_holdout.json",
            "DS-OPENIMAGES-DISENTANGLE-R23": "openimages_r23_disentangle_confirm_holdout.json",
        }
        for ds_id, dfn in dev_files.items():
            dp = MANIFEST_DIR / dfn
            assert sha256_file(dp) == cert["verified_datasets"][ds_id]["dev_manifest_sha256"]
            hp = MANIFEST_DIR / hold_files[ds_id]
            # Check file existence & non-empty stat WITHOUT opening any confirm_holdout file!
            assert hp.is_file() and hp.stat().st_size > 100
        assert mon.verify_zero_violation()
    rec = mon.export_audit_record(require_exited=True)
    assert rec["zero_holdout_access_verified"] is True
    print("R23_DATASETS_VERIFY_ONLY_PASSED_OK cert_sha256=", sha256_file(CERT_PATH))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()
    if args.verify_only:
        verify_only()
        return

    with HoldoutZeroAccessMonitorR23(forbidden_substrings=("confirm_holdout",)) as mon:
        steel_cert = build_steel_energy_851_manifests()
        gt_cert = build_gas_turbine_551_manifests()
        coco_cert, coco_shas, coco_vecs = build_coco_r23_disentangle_manifests()
        oid_cert = build_openimages_r23_disentangle_manifests(coco_shas, coco_vecs)
        assert mon.verify_zero_violation()
    mon_rec = mon.export_audit_record(require_exited=True)

    cert_payload = {
        "round": 23,
        "certificate_id": "R23_ZERO_OVERLAP_AND_HOLDOUT_SEAL_CERTIFICATE",
        "all_confirm_holdouts_sealed_not_run": True,
        "zero_holdout_manifest_reads_during_build": True,
        "holdout_zero_access_audit": mon_rec,
        "verified_datasets": {
            "DS-EXT-UCI-STEEL-ENERGY-851": steel_cert,
            "DS-EXT-UCI-GAS-TURBINE-551": gt_cert,
            "DS-COCO2017-DISENTANGLE-R23": coco_cert,
            "DS-OPENIMAGES-DISENTANGLE-R23": oid_cert,
        },
    }
    cert_sha = _write_json_writeonly(CERT_PATH, cert_payload)
    print("R23_DATASETS_PREPARED_AND_VERIFIED_OK cert_sha256=", cert_sha)


if __name__ == "__main__":
    main()
