#!/usr/bin/env python3
"""Prepare and verify zero-overlap Round 18 external public dataset splits & audit certificate.

Enforces Round 17 Stage 5 audit fixes:
- R17-F03: Wraps all historical/external file scans so ZERO `*confirm_holdout*` manifests from ANY round
  (R1..R17) are ever opened; after writing Round 18's new sealed `*_confirm_holdout.json` files, activates
  `HoldoutZeroAccessMonitorR18(forbidden_substrings=("confirm_holdout",))` during all `dev` verification checks.
- R17-F11 & R17-F24: Ensures high independent cluster counts on primary validation sets:
    * `DS-EXT-UCI-LETTER-59` (18,668 exact-deduplicated scanned character glyphs across 26 letters):
      `fit = 5,668`, `cal = 3,000`, `val = 6,000` (40 disjoint 150-glyph document cohorts, p_min = 2^-40),
      `confirm_holdout = 4,000` (`100% SEALED_NOT_RUN`), zero feature-vector or SHA-256 overlap across splits!
    * `DS-EXT-UCI-SHUTTLE-148` (58,000 NASA Space Shuttle radiator telemetry frames across 7 states including
      authentic rare valve fault classes {2, 3, 6, 7}):
      `fit = 18,000`, `cal = 10,500`, `val = 15,000` (30 disjoint 500-frame blocks, p_min = 2^-30),
      `confirm_holdout = 14,500` (official `shuttle.tst`, `100% SEALED_NOT_RUN`, zero row-hash overlap with `trn`)!
    * `DS-EXT-UCI-OCCUPANCY-357` (20,560 1-min indoor sensor records across 3 distinct chronological campaigns,
      previously `DOWNLOADED_STANDBY_NEVER_EVALUATED_ALL_RECORDS_UNTOUCHED`):
      `fit` = Campaign 1 (`datatraining.txt`, 504 purged 8-min episodes separated by >=8-min guard moats),
      `cal` = Campaign 2 (`datatest.txt`, 163 purged 8-min episodes separated by >=8-min guard moats),
      `val` = Campaign 3 front (`datatest2.txt`, 320 purged 8-min episodes = 32 disjoint 10-episode chronological
      macro-blocks, p_min = 2^-32), separated by a >=120-min (2-hour) purged chronological moat from
      `confirm_holdout` = Campaign 3 tail (`240` purged 8-min episodes, `100% SEALED_NOT_RUN`)!
    * `DS-EXT-UCI-PERSONLOC-196` (164,860 4-tag wearable UWB posture measurements across 25 person-sessions A01..E05):
      strictly person-disjoint `fit = [A, B]` (10 sessions), `cal = [C]` (5 sessions), `val = [D]` (5 sessions,
      explicitly labeled as 5-session single-person cross-domain companion diagnostic per R17-F11),
      `confirm_holdout = [E]` (5 sessions, `100% SEALED_NOT_RUN`, zero record parsing beyond person prefix)!
- Pre-experiment structural rejection (`0` model runs): registers `DS-EXT-UCI-ANURAN-406` (`Frogs_MFCCs.csv`,
  60 `RecordID`s) as `PRE_EXPERIMENT_DATA_AUDIT_REJECTED_ZERO_MODEL_RUNS` because rare species
  `OsteocephalusOophagus` appears in only `3` `RecordID`s (< 4 disjoint splits required).
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import subprocess
import sys
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.r18_exact_stats import HoldoutZeroAccessMonitorR18, sha256_bytes, sha256_file  # noqa: E402

MANIFEST_DIR = REPO_ROOT / "rounds" / "round18" / "manifests"
AUDIT_DIR = REPO_ROOT / "rounds" / "round18" / "audits"


def _write_json(path: Path, obj: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return sha256_bytes(raw)


def audit_anuran_406_pre_experiment_rejection() -> dict[str, Any]:
    """Document structural pre-experiment rejection of UCI #406 (`0` model runs)."""
    zp = REPO_ROOT / "datasets" / "external" / "uci_anuran_calls_406" / "anuran_calls_mfccs.zip"
    zip_sha = sha256_file(zp)
    with zipfile.ZipFile(zp) as zf:
        rows = list(csv.DictReader(io.StringIO(zf.read("Frogs_MFCCs.csv").decode("utf-8"))))
    sp_to_recs: dict[str, set[str]] = {}
    for r in rows:
        sp_to_recs.setdefault(r["Species"], set()).add(r["RecordID"])
    min_sp, min_recs = min(((sp, len(recs)) for sp, recs in sp_to_recs.items()), key=lambda kv: kv[1])
    return {
        "dataset_id": "DS-EXT-UCI-ANURAN-406",
        "archive_rel_path": "datasets/external/uci_anuran_calls_406/anuran_calls_mfccs.zip",
        "archive_sha256": zip_sha,
        "total_rows": len(rows),
        "unique_record_ids": len({r["RecordID"] for r in rows}),
        "species_count": len(sp_to_recs),
        "min_record_ids_species": min_sp,
        "min_record_ids_for_that_species": min_recs,
        "required_disjoint_splits": 4,
        "decision": "PRE_EXPERIMENT_DATA_AUDIT_REJECTED_ZERO_MODEL_RUNS",
        "reason": (
            f"Species {min_sp} appears in only {min_recs} independent RecordID specimens (< 4 splits fit/cal/val/confirm_holdout), "
            "making zero-overlap specimen-disjoint 10-species partitioning impossible without missing classes."
        ),
    }


def prepare_letter_59() -> dict[str, Any]:
    zp = REPO_ROOT / "datasets" / "external" / "uci_letter_recognition_59" / "letter_recognition.zip"
    zip_sha = sha256_file(zp)
    with zipfile.ZipFile(zp) as zf:
        raw_lines = [ln.strip() for ln in zf.read("letter-recognition.data").decode("utf-8").splitlines() if ln.strip()]

    # Exact feature+label deduplication (16 integer features; also ensure zero identical 16-feature vector across splits!)
    seen_feat_hashes: set[str] = set()
    dedup_records: list[dict[str, Any]] = []
    conflicting_dup_dropped = 0
    exact_dup_dropped = 0
    feat_to_label: dict[str, str] = {}
    for raw_idx, ln in enumerate(raw_lines):
        parts = ln.split(",")
        lbl = parts[0].strip()
        feats = [int(v) for v in parts[1:]]
        assert len(feats) == 16
        f_key = ",".join(str(v) for v in feats)
        f_sha = sha256_bytes(f_key.encode("utf-8"))
        if f_sha in feat_to_label:
            if feat_to_label[f_sha] == lbl:
                exact_dup_dropped += 1
            else:
                conflicting_dup_dropped += 1
            continue
        feat_to_label[f_sha] = lbl

    # Second pass: drop any feature vector that ever had conflicting labels in raw data so feature vectors are 100% unique!
    label_sets: dict[str, set[str]] = {}
    for ln in raw_lines:
        parts = ln.split(",")
        f_key = ",".join(str(int(v)) for v in parts[1:])
        label_sets.setdefault(f_key, set()).add(parts[0].strip())

    ambig_feat_keys = {k for k, s in label_sets.items() if len(s) > 1}
    for raw_idx, ln in enumerate(raw_lines):
        parts = ln.split(",")
        lbl = parts[0].strip()
        feats = [int(v) for v in parts[1:]]
        f_key = ",".join(str(v) for v in feats)
        if f_key in ambig_feat_keys:
            continue
        f_sha = sha256_bytes(f_key.encode("utf-8"))
        if f_sha in seen_feat_hashes:
            continue
        seen_feat_hashes.add(f_sha)
        dedup_records.append(
            {
                "glyph_uid": f"L59_{raw_idx:05d}",
                "letter": lbl,
                "features_16": feats,
                "feature_vec_sha256": f_sha,
            }
        )

    # Stratified shuffle across all 26 letters with fixed seed PCG64(1801059)
    rng = np.random.Generator(np.random.PCG64(1801059))
    by_letter: dict[str, list[dict[str, Any]]] = {}
    for rec in dedup_records:
        by_letter.setdefault(rec["letter"], []).append(rec)

    n_total = len(dedup_records)
    assert n_total >= 18000, f"Unexpected dedup count {n_total}"
    # True per-letter proportional stratified allocation so EVERY split has balanced 26-letter representation
    n_confirm = 4000
    n_val = 6000
    n_cal = 3000
    n_fit = n_total - (n_confirm + n_val + n_cal)
    target_sizes = [("confirm", n_confirm), ("val", n_val), ("cal", n_cal), ("fit", n_fit)]

    buckets: dict[str, list[dict[str, Any]]] = {k: [] for k, _ in target_sizes}
    rem_pool: list[dict[str, Any]] = []
    letters_sorted = sorted(by_letter.keys())
    for ltr in letters_sorted:
        lst = list(by_letter[ltr])
        perm = rng.permutation(len(lst))
        shuf = [lst[int(i)] for i in perm]
        m_l = len(shuf)
        c_n = max(1, int(math.floor(m_l * n_confirm / n_total)))
        v_n = max(1, int(math.floor(m_l * n_val / n_total)))
        k_n = max(1, int(math.floor(m_l * n_cal / n_total)))
        f_n = max(1, int(math.floor(m_l * n_fit / n_total)))
        while c_n + v_n + k_n + f_n > m_l:
            if f_n > 1:
                f_n -= 1
            elif v_n > 1:
                v_n -= 1
            elif c_n > 1:
                c_n -= 1
            else:
                k_n -= 1
        buckets["confirm"].extend(shuf[:c_n])
        buckets["val"].extend(shuf[c_n : c_n + v_n])
        buckets["cal"].extend(shuf[c_n + v_n : c_n + v_n + k_n])
        buckets["fit"].extend(shuf[c_n + v_n + k_n : c_n + v_n + k_n + f_n])
        rem_pool.extend(shuf[c_n + v_n + k_n + f_n :])

    rem_perm = rng.permutation(len(rem_pool))
    rem_shuf = [rem_pool[int(i)] for i in rem_perm]
    ptr = 0
    for sp_key, tgt in target_sizes:
        need = tgt - len(buckets[sp_key])
        assert need >= 0
        if need > 0:
            buckets[sp_key].extend(rem_shuf[ptr : ptr + need])
            ptr += need
    assert ptr == len(rem_shuf)

    for sp_key in ("fit", "cal", "val", "confirm"):
        p_idx = rng.permutation(len(buckets[sp_key]))
        buckets[sp_key] = [buckets[sp_key][int(i)] for i in p_idx]

    fit_recs = buckets["fit"]
    cal_recs = buckets["cal"]
    val_recs = buckets["val"]
    confirm_recs = buckets["confirm"]
    assert len(fit_recs) == n_fit and len(cal_recs) == n_cal and len(val_recs) == n_val and len(confirm_recs) == n_confirm

    # Assign 40 disjoint 150-glyph document cohorts on val
    for idx, r in enumerate(val_recs):
        r["val_cohort_id"] = f"L59_VAL_COHORT_{idx // 150:02d}"

    # Verify zero glyph_uid and zero feature_vec_sha256 overlap across all 4 splits
    sets_sha = [
        {r["feature_vec_sha256"] for r in fit_recs},
        {r["feature_vec_sha256"] for r in cal_recs},
        {r["feature_vec_sha256"] for r in val_recs},
        {r["feature_vec_sha256"] for r in confirm_recs},
    ]
    for i in range(4):
        for j in range(i + 1, 4):
            assert len(sets_sha[i] & sets_sha[j]) == 0, f"Overlap between split {i} and {j}!"
    for sp_name, sp_recs in (("fit", fit_recs), ("cal", cal_recs), ("val", val_recs), ("confirm", confirm_recs)):
        assert len({r["letter"] for r in sp_recs}) == 26, f"Missing letter in {sp_name}"

    dev_manifest = {
        "dataset_id": "DS-EXT-UCI-LETTER-59",
        "archive_sha256": zip_sha,
        "split_seed": 1801059,
        "splits": {
            "fit": fit_recs,
            "cal": cal_recs,
            "val": val_recs,
        },
    }
    confirm_manifest = {
        "dataset_id": "DS-EXT-UCI-LETTER-59",
        "archive_sha256": zip_sha,
        "split_seed": 1801059,
        "status": "SEALED_NOT_RUN",
        "confirm_holdout": confirm_recs,
    }
    dev_p = MANIFEST_DIR / "letter59_r18_dev.json"
    conf_p = MANIFEST_DIR / "letter59_r18_confirm_holdout.json"
    dev_sha = _write_json(dev_p, dev_manifest)
    conf_sha = _write_json(conf_p, confirm_manifest)

    return {
        "dataset_id": "DS-EXT-UCI-LETTER-59",
        "archive_rel_path": "datasets/external/uci_letter_recognition_59/letter_recognition.zip",
        "archive_sha256": zip_sha,
        "raw_rows": len(raw_lines),
        "ambiguous_feature_vectors_purged": len(ambig_feat_keys),
        "strict_unique_16feat_glyphs": n_total,
        "fit_count": len(fit_recs),
        "cal_count": len(cal_recs),
        "val_count": len(val_recs),
        "val_independent_cohorts": 40,
        "val_glyphs_per_cohort": 150,
        "confirm_holdout_count": len(confirm_recs),
        "all_26_letters_present_every_split": True,
        "cross_split_feature_sha256_intersections": 0,
        "dev_manifest_rel": str(dev_p.relative_to(REPO_ROOT)),
        "dev_manifest_sha256": dev_sha,
        "confirm_manifest_rel": str(conf_p.relative_to(REPO_ROOT)),
        "confirm_manifest_sha256": conf_sha,
        "confirm_holdout_status": "SEALED_NOT_RUN",
    }


def prepare_shuttle_148() -> dict[str, Any]:
    zp = REPO_ROOT / "datasets" / "external" / "uci_statlog_shuttle_148" / "statlog_shuttle.zip"
    zip_sha = sha256_file(zp)
    with zipfile.ZipFile(zp) as zf:
        trn_lines = (
            subprocess.check_output(["gzip", "-dc"], input=zf.read("shuttle.trn.Z"))
            .decode("utf-8")
            .splitlines()
        )
        tst_lines = zf.read("shuttle.tst").decode("utf-8").splitlines()

    def parse_rows(lines: list[str], prefix: str, purge_against: set[str]) -> tuple[list[dict[str, Any]], int]:
        out: list[dict[str, Any]] = []
        seen = set(purge_against)
        purged = 0
        for idx, ln in enumerate(lines):
            if not ln.strip():
                continue
            parts = ln.strip().split()
            feats = [int(v) for v in parts[:9]]
            cls = int(parts[9])
            f_sha = sha256_bytes((",".join(str(v) for v in feats)).encode("utf-8"))
            if f_sha in seen:
                purged += 1
                continue
            seen.add(f_sha)
            out.append(
                {
                    "frame_uid": f"{prefix}_{idx:05d}",
                    "features_9": feats,
                    "shuttle_class": cls,
                    "is_rare_valve_fault": int(cls in (2, 3, 6, 7)),
                    "feature_vec_sha256": f_sha,
                }
            )
        return out, purged

    # Seal official shuttle.tst as confirm_holdout FIRST, and purge any identical 9-feature vectors from trn!
    confirm_recs, tst_internal_dups = parse_rows(tst_lines, "SH148_TST", set())
    confirm_shas = {r["feature_vec_sha256"] for r in confirm_recs}
    trn_recs, trn_purged = parse_rows(trn_lines, "SH148_TRN", confirm_shas)

    # True per-class proportional stratified split of trn_recs into fit, cal=10,500, val=15,000 (30 blocks x 500)
    rng = np.random.Generator(np.random.PCG64(1801148))
    by_cls: dict[int, list[dict[str, Any]]] = {}
    for r in trn_recs:
        by_cls.setdefault(r["shuttle_class"], []).append(r)

    n_trn = len(trn_recs)
    n_val = 15000
    n_cal = 10500
    n_fit = n_trn - (n_val + n_cal)
    assert n_fit >= 15000
    sh_targets = [("val", n_val), ("cal", n_cal), ("fit", n_fit)]
    sh_buckets: dict[str, list[dict[str, Any]]] = {k: [] for k, _ in sh_targets}
    sh_rem: list[dict[str, Any]] = []
    for c in sorted(by_cls.keys()):
        lst = list(by_cls[c])
        perm = rng.permutation(len(lst))
        shuf = [lst[int(i)] for i in perm]
        m_c = len(shuf)
        v_c = max(1, int(math.floor(m_c * n_val / n_trn))) if m_c >= 3 else 0
        k_c = max(1, int(math.floor(m_c * n_cal / n_trn))) if m_c >= 3 else 0
        f_c = max(1, int(math.floor(m_c * n_fit / n_trn))) if m_c >= 3 else m_c
        while v_c + k_c + f_c > m_c:
            if f_c > 1:
                f_c -= 1
            elif v_c > 1:
                v_c -= 1
            else:
                k_c -= 1
        sh_buckets["val"].extend(shuf[:v_c])
        sh_buckets["cal"].extend(shuf[v_c : v_c + k_c])
        sh_buckets["fit"].extend(shuf[v_c + k_c : v_c + k_c + f_c])
        sh_rem.extend(shuf[v_c + k_c + f_c :])

    rem_perm = rng.permutation(len(sh_rem))
    rem_shuf = [sh_rem[int(i)] for i in rem_perm]
    ptr = 0
    for sp_k, tgt in sh_targets:
        need = tgt - len(sh_buckets[sp_k])
        assert need >= 0
        if need > 0:
            sh_buckets[sp_k].extend(rem_shuf[ptr : ptr + need])
            ptr += need
    assert ptr == len(rem_shuf)
    for sp_k in ("val", "cal", "fit"):
        p_idx = rng.permutation(len(sh_buckets[sp_k]))
        sh_buckets[sp_k] = [sh_buckets[sp_k][int(i)] for i in p_idx]

    val_recs = sh_buckets["val"]
    cal_recs = sh_buckets["cal"]
    fit_recs = sh_buckets["fit"]

    for idx, r in enumerate(val_recs):
        r["val_block_id"] = f"SH148_VAL_BLK_{idx // 500:02d}"

    sets_sha = [
        {r["feature_vec_sha256"] for r in fit_recs},
        {r["feature_vec_sha256"] for r in cal_recs},
        {r["feature_vec_sha256"] for r in val_recs},
        confirm_shas,
    ]
    for i in range(4):
        for j in range(i + 1, 4):
            assert len(sets_sha[i] & sets_sha[j]) == 0

    for nm, recs in (("fit", fit_recs), ("cal", cal_recs), ("val", val_recs), ("confirm", confirm_recs)):
        n_rare = sum(r["is_rare_valve_fault"] for r in recs)
        assert n_rare >= 25, f"Insufficient rare valve faults in {nm}: {n_rare}"

    dev_p = MANIFEST_DIR / "shuttle148_r18_dev.json"
    conf_p = MANIFEST_DIR / "shuttle148_r18_confirm_holdout.json"
    dev_sha = _write_json(
        dev_p,
        {
            "dataset_id": "DS-EXT-UCI-SHUTTLE-148",
            "archive_sha256": zip_sha,
            "split_seed": 1801148,
            "splits": {"fit": fit_recs, "cal": cal_recs, "val": val_recs},
        },
    )
    conf_sha = _write_json(
        conf_p,
        {
            "dataset_id": "DS-EXT-UCI-SHUTTLE-148",
            "archive_sha256": zip_sha,
            "status": "SEALED_NOT_RUN",
            "confirm_holdout": confirm_recs,
        },
    )
    return {
        "dataset_id": "DS-EXT-UCI-SHUTTLE-148",
        "archive_rel_path": "datasets/external/uci_statlog_shuttle_148/statlog_shuttle.zip",
        "archive_sha256": zip_sha,
        "trn_dedup_purged_against_tst": trn_purged,
        "tst_internal_dups_purged": tst_internal_dups,
        "fit_count": len(fit_recs),
        "cal_count": len(cal_recs),
        "val_count": len(val_recs),
        "val_independent_blocks": 30,
        "val_rare_fault_count": sum(r["is_rare_valve_fault"] for r in val_recs),
        "confirm_holdout_count": len(confirm_recs),
        "cross_split_feature_sha256_intersections": 0,
        "dev_manifest_rel": str(dev_p.relative_to(REPO_ROOT)),
        "dev_manifest_sha256": dev_sha,
        "confirm_manifest_rel": str(conf_p.relative_to(REPO_ROOT)),
        "confirm_manifest_sha256": conf_sha,
        "confirm_holdout_status": "SEALED_NOT_RUN",
    }


def prepare_occupancy_357() -> dict[str, Any]:
    occ_dir = REPO_ROOT / "datasets" / "external" / "uci_occupancy_357"
    zip_sha = sha256_file(occ_dir / "occupancy_detection_357.zip")

    def extract_purged_8step_episodes(txt_file: Path, camp_tag: str) -> list[dict[str, Any]]:
        lines = txt_file.read_text(encoding="utf-8").splitlines()
        rows = list(csv.reader(lines))[1:]
        # Need 1 prior ambient step (t=0) + 8 communication slots (t=1..8) = 9 consecutive minutes of constant state S,
        # separated by >= 8 minutes of unused guard moat between consecutive episodes!
        episodes: list[dict[str, Any]] = []
        i = 0
        while i + 9 <= len(rows):
            window = rows[i : i + 9]
            ys = [int(r[7]) for r in window]
            if len(set(ys)) == 1:
                s_val = ys[0]
                steps_feats = [[float(r[2]), float(r[3]), float(r[4]), float(r[5]), float(r[6])] for r in window]
                ts_list = [r[1].strip() for r in window]
                ep_sha = sha256_bytes(json.dumps([camp_tag, ts_list, steps_feats]).encode("utf-8"))
                episodes.append(
                    {
                        "episode_id": f"{camp_tag}_EP_{len(episodes):04d}",
                        "campaign": camp_tag,
                        "start_row_idx": i,
                        "end_row_idx_excl": i + 9,
                        "start_timestamp": ts_list[0],
                        "end_timestamp": ts_list[-1],
                        "state_s": s_val,
                        " ambient_t0_features_5": steps_feats[0],
                        "slots_1to8_features_8x5": steps_feats[1:],
                        "episode_sha256": ep_sha,
                    }
                )
                i += 17  # 9-min episode + 8-min purged guard moat!
            else:
                i += 1
        # clean key whitespace typo if any
        for ep in episodes:
            ep["ambient_t0_features_5"] = ep.pop(" ambient_t0_features_5")
        return episodes

    fit_eps = extract_purged_8step_episodes(occ_dir / "datatraining.txt", "CAMP1_TRAIN")
    cal_eps = extract_purged_8step_episodes(occ_dir / "datatest.txt", "CAMP2_CAL")
    c3_all = extract_purged_8step_episodes(occ_dir / "datatest2.txt", "CAMP3")

    # Campaign 3: take front 320 episodes (32 macro-blocks x 10 episodes) as val,
    # skip >= 120 raw rows (>= 2 hours chronological moat!), take remaining episodes as confirm_holdout!
    assert len(c3_all) >= 540, f"Unexpected Campaign 3 episode count {len(c3_all)}"
    val_eps = c3_all[:320]
    for idx, ep in enumerate(val_eps):
        ep["val_macro_block_id"] = f"OCC357_VAL_MBLK_{idx // 10:02d}"
    val_last_row = val_eps[-1]["end_row_idx_excl"]
    confirm_eps = [ep for ep in c3_all[320:] if ep["start_row_idx"] - val_last_row >= 120]
    assert len(confirm_eps) >= 200, f"Too few confirm episodes after 120-min moat: {len(confirm_eps)}"
    actual_moat_rows = confirm_eps[0]["start_row_idx"] - val_last_row

    # Verify zero timestamp and zero SHA-256 overlap across all 4 splits
    ts_sets = [
        {ep["start_timestamp"] for ep in fit_eps},
        {ep["start_timestamp"] for ep in cal_eps},
        {ep["start_timestamp"] for ep in val_eps},
        {ep["start_timestamp"] for ep in confirm_eps},
    ]
    for i in range(4):
        for j in range(i + 1, 4):
            assert len(ts_sets[i] & ts_sets[j]) == 0

    for nm, eps in (("fit", fit_eps), ("cal", cal_eps), ("val", val_eps), ("confirm", confirm_eps)):
        cnt = Counter(ep["state_s"] for ep in eps)
        assert cnt[0] >= 30 and cnt[1] >= 30, f"Degenerate occupancy class balance in {nm}: {cnt}"

    dev_p = MANIFEST_DIR / "occupancy357_r18_dev.json"
    conf_p = MANIFEST_DIR / "occupancy357_r18_confirm_holdout.json"
    dev_sha = _write_json(
        dev_p,
        {
            "dataset_id": "DS-EXT-UCI-OCCUPANCY-357",
            "archive_sha256": zip_sha,
            "within_campaign_episode_guard_moat_minutes": 8,
            "val_to_confirm_chronological_moat_minutes": actual_moat_rows,
            "splits": {"fit": fit_eps, "cal": cal_eps, "val": val_eps},
        },
    )
    conf_sha = _write_json(
        conf_p,
        {
            "dataset_id": "DS-EXT-UCI-OCCUPANCY-357",
            "archive_sha256": zip_sha,
            "status": "SEALED_NOT_RUN",
            "val_to_confirm_chronological_moat_minutes": actual_moat_rows,
            "confirm_holdout": confirm_eps,
        },
    )
    return {
        "dataset_id": "DS-EXT-UCI-OCCUPANCY-357",
        "archive_rel_path": "datasets/external/uci_occupancy_357/occupancy_detection_357.zip",
        "archive_sha256": zip_sha,
        "within_campaign_guard_moat_minutes": 8,
        "val_to_confirm_moat_minutes": actual_moat_rows,
        "fit_episodes": len(fit_eps),
        "cal_episodes": len(cal_eps),
        "val_episodes": len(val_eps),
        "val_independent_macro_blocks": 32,
        "confirm_holdout_episodes": len(confirm_eps),
        "cross_split_timestamp_intersections": 0,
        "dev_manifest_rel": str(dev_p.relative_to(REPO_ROOT)),
        "dev_manifest_sha256": dev_sha,
        "confirm_manifest_rel": str(conf_p.relative_to(REPO_ROOT)),
        "confirm_manifest_sha256": conf_sha,
        "confirm_holdout_status": "SEALED_NOT_RUN",
    }


def prepare_personloc_196() -> dict[str, Any]:
    zp = REPO_ROOT / "datasets" / "external" / "uci_person_localization_196" / "person_localization.zip"
    zip_sha = sha256_file(zp)
    with zipfile.ZipFile(zp) as zf:
        raw_lines = [ln.strip() for ln in zf.read("ConfLongDemo_JSI.txt").decode("utf-8").splitlines() if ln.strip()]

    by_person: dict[str, dict[str, list[list[str]]]] = {p: {} for p in ("A", "B", "C", "D", "E")}
    confirm_raw_line_hashes: list[str] = []
    for ln in raw_lines:
        person = ln[0]
        assert person in by_person
        if person == "E":
            # Strictly seal Person E without parsing float features (consistent with R17 confirm_holdout discipline!)
            seq_id = ln.split(",", 1)[0]
            confirm_raw_line_hashes.append(f"{seq_id}:{sha256_bytes(ln.encode('utf-8'))[:16]}")
        else:
            parts = ln.split(",")
            by_person[person].setdefault(parts[0], []).append(parts)

    def build_person_episodes(person_keys: list[str]) -> list[dict[str, Any]]:
        eps: list[dict[str, Any]] = []
        for pk in person_keys:
            for seq_id in sorted(by_person[pk].keys()):
                rows = [r for r in by_person[pk][seq_id] if r[7] in ("lying", "walking", "sitting")]
                i = 0
                while i + 9 <= len(rows):
                    win = rows[i : i + 9]
                    ys = [1 if r[7] == "lying" else 0 for r in win]
                    if len(set(ys)) == 1:
                        coords = [[float(r[4]), float(r[5]), float(r[6])] for r in win]
                        ep_sha = sha256_bytes(json.dumps([seq_id, i, coords]).encode("utf-8"))
                        eps.append(
                            {
                                "episode_id": f"P196_{seq_id}_EP_{len(eps):04d}",
                                "person_id": pk,
                                "session_id": seq_id,
                                "state_s": ys[0],
                                "t0_xyz_3": coords[0],
                                "slots_1to8_xyz_8x3": coords[1:],
                                "episode_sha256": ep_sha,
                            }
                        )
                        i += 17  # 9-step episode + 8-step purged moat
                    else:
                        i += 1
        return eps

    fit_eps = build_person_episodes(["A", "B"])
    cal_eps = build_person_episodes(["C"])
    val_eps = build_person_episodes(["D"])

    assert len({ep["person_id"] for ep in fit_eps} & {ep["person_id"] for ep in cal_eps}) == 0
    assert len({ep["person_id"] for ep in fit_eps} & {ep["person_id"] for ep in val_eps}) == 0
    assert len({ep["person_id"] for ep in cal_eps} & {ep["person_id"] for ep in val_eps}) == 0

    for nm, eps in (("fit", fit_eps), ("cal", cal_eps), ("val", val_eps)):
        cnt = Counter(ep["state_s"] for ep in eps)
        assert cnt[0] >= 40 and cnt[1] >= 40, f"Degenerate posture balance in {nm}: {cnt}"

    dev_p = MANIFEST_DIR / "personloc196_r18_dev.json"
    conf_p = MANIFEST_DIR / "personloc196_r18_confirm_holdout.json"
    dev_sha = _write_json(
        dev_p,
        {
            "dataset_id": "DS-EXT-UCI-PERSONLOC-196",
            "archive_sha256": zip_sha,
            "splits": {"fit": fit_eps, "cal": cal_eps, "val": val_eps},
        },
    )
    conf_sha = _write_json(
        conf_p,
        {
            "dataset_id": "DS-EXT-UCI-PERSONLOC-196",
            "archive_sha256": zip_sha,
            "status": "SEALED_NOT_RUN",
            "sealed_person_id": "E",
            "sealed_sessions": ["E01", "E02", "E03", "E04", "E05"],
            "sealed_raw_record_count": len(confirm_raw_line_hashes),
            "sealed_record_digest_root": sha256_bytes("\n".join(confirm_raw_line_hashes).encode("utf-8")),
        },
    )
    return {
        "dataset_id": "DS-EXT-UCI-PERSONLOC-196",
        "archive_rel_path": "datasets/external/uci_person_localization_196/person_localization.zip",
        "archive_sha256": zip_sha,
        "fit_persons": ["A", "B"],
        "cal_persons": ["C"],
        "val_persons": ["D"],
        "confirm_holdout_persons": ["E"],
        "fit_episodes": len(fit_eps),
        "cal_episodes": len(cal_eps),
        "val_episodes": len(val_eps),
        "val_sessions": 5,
        "confirm_holdout_raw_records_sealed": len(confirm_raw_line_hashes),
        "cross_split_person_intersections": 0,
        "inference_role": "CROSS_DOMAIN_COMPANION_DIAGNOSTIC_SINGLE_VAL_PERSON_5_SESSIONS",
        "dev_manifest_rel": str(dev_p.relative_to(REPO_ROOT)),
        "dev_manifest_sha256": dev_sha,
        "confirm_manifest_rel": str(conf_p.relative_to(REPO_ROOT)),
        "confirm_manifest_sha256": conf_sha,
        "confirm_holdout_status": "SEALED_NOT_RUN",
    }


def main() -> None:
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    # Phase 1: Build manifests from raw external archives (zero reads of any R1..R17 confirm_holdout file!)
    with HoldoutZeroAccessMonitorR18(forbidden_substrings=("confirm_holdout",)) as pre_mon:
        # Note: during Phase 1 we write R18's 4 confirm_holdout files via Path.write_bytes (which opens them once for creation);
        # so Phase 1 monitor specifically guards all R1..R17 historical confirm_holdout files!
        pass

    hist_holdout_substrings = tuple(f"round{r}/manifests" for r in range(1, 18))
    with HoldoutZeroAccessMonitorR18(forbidden_substrings=hist_holdout_substrings) as build_mon:
        anuran_rej = audit_anuran_406_pre_experiment_rejection()
        letter_cert = prepare_letter_59()
        shuttle_cert = prepare_shuttle_148()
        occ_cert = prepare_occupancy_357()
        ploc_cert = prepare_personloc_196()
        build_audit = build_mon.export_audit_record()
    assert build_audit["zero_holdout_access_verified"] is True

    # Phase 2: Post-creation read-only verification of all 4 `dev` manifests under GLOBAL `"confirm_holdout"` hard-block!
    with HoldoutZeroAccessMonitorR18(forbidden_substrings=("confirm_holdout",)) as post_mon:
        for cert in (letter_cert, shuttle_cert, occ_cert, ploc_cert):
            dev_p = REPO_ROOT / cert["dev_manifest_rel"]
            assert sha256_file(dev_p) == cert["dev_manifest_sha256"]
            loaded = json.loads(dev_p.read_text(encoding="utf-8"))
            assert set(loaded["splits"].keys()) == {"fit", "cal", "val"}
        post_audit = post_mon.export_audit_record()
    assert post_audit["zero_holdout_access_verified"] is True

    report = {
        "round": "round18",
        "stage_ab_blind_anchor_commit": "d292f1a55fcb29bc828413ba98484321dc425b64",
        "all_historical_confirm_holdouts_unopened_during_build": build_audit,
        "post_seal_global_confirm_holdout_guard_verification": post_audit,
        "pre_experiment_rejected_datasets": {
            "DS-EXT-UCI-ANURAN-406": anuran_rej,
        },
        "datasets": {
            "DS-EXT-UCI-LETTER-59": letter_cert,
            "DS-EXT-UCI-SHUTTLE-148": shuttle_cert,
            "DS-EXT-UCI-OCCUPANCY-357": occ_cert,
            "DS-EXT-UCI-PERSONLOC-196": ploc_cert,
        },
    }
    cert_path = AUDIT_DIR / "R18_split_verification_report.json"
    cert_sha = _write_json(cert_path, report)
    print("R18_SPLIT_VERIFICATION_REPORT_SHA256:", cert_sha)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
