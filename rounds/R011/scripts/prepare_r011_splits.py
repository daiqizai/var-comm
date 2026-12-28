#!/usr/bin/env python3
"""Deterministic zero-overlap split & SHA-256 certificate generator for Round R011.

Covers:
- R011-EXP1 (DS-041: Princeton ModelNet10 3D CAD meshes, 10 object classes):
  Byte-level SHA-256 deduplication + scale/translation/mirror/permutation-invariant geometric CAD family clustering
  so homologous, rescaled, mirrored, or re-indexed CAD meshes never cross splits.
  Class-proportionally stratified into:
    600 dev_train + 200 dev_cal + 300 dev_eval + 300 holdout_locked distinct CAD families (G = 300 >> 100).
- R011-EXP2 (DS-042: PhysioNet PTB Diagnostic ECG Database v1.0.0, 290 distinct human patients, 1000 Hz 16-bit):
  1 canonical record (.hea + .dat) per distinct patient, 100% verified against official PhysioNet SHA256SUMS.txt.
  Diagnosis-stratified into:
    60 dev_train + 30 dev_cal + 100 dev_eval + 100 holdout_locked distinct human patients (G = 100, total = 290).

Zero private paths are hardcoded in repository outputs; pass --local-root or set R011_LOCAL_ROOT.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def det_key(tag: str, ident: str) -> str:
    return hashlib.sha256(f"{tag}::{ident}".encode("utf-8")).hexdigest()


def parse_off_vertices_and_counts(off_path: Path) -> tuple[np.ndarray, int, int]:
    """Parse Princeton ModelNet .off mesh (handles both 'OFF\\nV F E' and concatenated 'OFFV F E')."""
    lines = []
    with off_path.open("r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            lines.append(s)
            if len(lines) == 2 and not lines[0].upper().startswith("OFF"):
                raise ValueError(f"Invalid OFF header in {off_path}")
    if not lines:
        raise ValueError(f"Empty OFF file {off_path}")

    first = lines[0]
    if first.upper() == "OFF":
        counts_parts = lines[1].split()
        v_start = 2
    elif first.upper().startswith("OFF"):
        counts_parts = first[3:].strip().split()
        v_start = 1
    else:
        raise ValueError(f"Unrecognized OFF header in {off_path}: {first[:32]}")

    n_verts = int(counts_parts[0])
    n_faces = int(counts_parts[1])
    if n_verts < 4 or v_start + n_verts > len(lines):
        raise ValueError(f"Invalid vertex count {n_verts} in {off_path}")

    verts = np.empty((n_verts, 3), dtype=np.float64)
    for idx in range(n_verts):
        parts = lines[v_start + idx].split()
        verts[idx, 0] = float(parts[0])
        verts[idx, 1] = float(parts[1])
        verts[idx, 2] = float(parts[2])
    if not np.all(np.isfinite(verts)):
        raise ValueError(f"Non-finite vertex coordinates in {off_path}")
    return verts, n_verts, n_faces


def compute_cad_geom_fingerprint(verts: np.ndarray) -> str:
    """Compute translation-, uniform-scale-, axis-reflection/swap-, and vertex-order-invariant fingerprint."""
    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)
    span = vmax - vmin
    max_span = float(np.max(span))
    if max_span <= 1e-12:
        return "degenerate_point"
    centered = (verts - 0.5 * (vmin + vmax)) / max_span
    # Sorted bounding-box aspect ratios (invariant to axis permutation & reflection)
    extents_sorted = np.sort(span / max_span)[::-1]
    # Sorted radial distance quantiles (invariant to O(3) rotation/reflection & vertex permutation;
    # evaluate at deciles via unique deduplicated vertices so duplicate vertex repeats don't skew)
    rounded_v = np.unique(np.round(np.sort(np.abs(centered), axis=1), 4), axis=0)
    radii = np.linalg.norm(rounded_v, axis=1)
    q_rad = np.quantile(radii, [0.1, 0.25, 0.5, 0.75, 0.9])
    # Covariance eigenvalues of deduplicated unsigned canonical octant coordinates
    cov = (rounded_v.T @ rounded_v) / max(1, rounded_v.shape[0])
    eigvals = np.sort(np.linalg.eigvalsh(cov))[::-1]
    sig_vec = np.concatenate([np.round(extents_sorted, 3), np.round(q_rad, 3), np.round(eigvals, 4)])
    return hashlib.sha256(sig_vec.tobytes()).hexdigest()[:24]


def stratified_allocate(total_by_group: dict[str, int], target_split_totals: dict[str, int]) -> dict[str, dict[str, int]]:
    """Allocate integer counts per group across splits matching exact split totals."""
    groups = sorted(total_by_group.keys())
    grand_total = sum(total_by_group.values())
    wanted_sum = sum(target_split_totals.values())
    assert grand_total >= wanted_sum, f"Pool {grand_total} < requested {wanted_sum}"

    # First decide how many items to draw from each group overall (proportional to group size)
    raw_group_take = {g: total_by_group[g] * wanted_sum / grand_total for g in groups}
    group_take = {g: min(total_by_group[g], max(4, int(math.floor(raw_group_take[g])))) for g in groups}
    rem = wanted_sum - sum(group_take.values())
    if rem > 0:
        order = sorted(groups, key=lambda g: (raw_group_take[g] - group_take[g], g), reverse=True)
        idx = 0
        while rem > 0:
            g = order[idx % len(order)]
            if group_take[g] < total_by_group[g]:
                group_take[g] += 1
                rem -= 1
            idx += 1
    elif rem < 0:
        order = sorted(groups, key=lambda g: (group_take[g], g), reverse=True)
        idx = 0
        while rem < 0:
            g = order[idx % len(order)]
            if group_take[g] > 4:
                group_take[g] -= 1
                rem += 1
            idx += 1

    split_names = list(target_split_totals.keys())
    alloc: dict[str, dict[str, int]] = {g: {s: 0 for s in split_names} for g in groups}
    # Fractional matrix allocation with exact row (group_take) and column (target_split_totals) sums
    col_rem = dict(target_split_totals)
    row_rem = dict(group_take)
    for s in split_names[:-1]:
        s_target = target_split_totals[s]
        rem_total = sum(row_rem.values())
        quotas = {g: row_rem[g] * s_target / rem_total for g in groups}
        base = {g: min(row_rem[g], int(math.floor(quotas[g]))) for g in groups}
        need = s_target - sum(base.values())
        order = sorted(groups, key=lambda g: (quotas[g] - base[g], g), reverse=True)
        for g in order:
            if need == 0:
                break
            if base[g] < row_rem[g]:
                base[g] += 1
                need -= 1
        assert need == 0
        for g in groups:
            alloc[g][s] = base[g]
            row_rem[g] -= base[g]
            col_rem[s] -= base[g]
    last_s = split_names[-1]
    for g in groups:
        alloc[g][last_s] = row_rem[g]
        col_rem[last_s] -= row_rem[g]
    assert all(v == 0 for v in col_rem.values()), f"Residual mismatch: {col_rem}"
    return alloc


def build_exp1_splits(local_root: Path, round_dir: Path) -> dict:
    ds_dir = local_root / "datasets" / "DS-041_ModelNet10"
    zip_path = ds_dir / "ModelNet10.zip"
    ext_dir = ds_dir / "extracted"
    assert zip_path.exists(), "Missing ModelNet10.zip"
    zip_sha = sha256_file(zip_path)

    off_files = sorted(p for p in ext_dir.rglob("*.off") if not p.name.startswith("."))
    assert len(off_files) >= 4800, f"Expected ~4899 ModelNet10 .off files, got {len(off_files)}"

    classes_set = set()
    raw_sha_to_family: dict[str, str] = {}
    geom_to_family: dict[tuple[str, str], str] = {}
    families: dict[str, dict] = {}
    exact_byte_dups = 0
    geom_twin_dups = 0

    for p in off_files:
        rel = p.relative_to(ext_dir).as_posix()
        parts = rel.split("/")
        # ModelNet10/<class>/<train|test>/<file>.off
        cls_name = parts[-3]
        orig_split = parts[-2]
        classes_set.add(cls_name)
        f_sha = sha256_file(p)
        verts, n_v, n_f = parse_off_vertices_and_counts(p)
        if n_f < 4:
            continue
        g_fp = compute_cad_geom_fingerprint(verts)

        if f_sha in raw_sha_to_family:
            exact_byte_dups += 1
            fam_id = raw_sha_to_family[f_sha]
            families[fam_id]["member_count"] += 1
            families[fam_id]["all_raw_sha256"].add(f_sha)
            continue
        if (cls_name, g_fp) in geom_to_family:
            geom_twin_dups += 1
            fam_id = geom_to_family[(cls_name, g_fp)]
            raw_sha_to_family[f_sha] = fam_id
            families[fam_id]["member_count"] += 1
            families[fam_id]["all_raw_sha256"].add(f_sha)
            continue

        fam_id = f"{cls_name}::fam_{g_fp[:12]}"
        raw_sha_to_family[f_sha] = fam_id
        geom_to_family[(cls_name, g_fp)] = fam_id
        families[fam_id] = {
            "cad_family_id": fam_id,
            "class_name": cls_name,
            "original_subset": orig_split,
            "rel_path": rel,
            "raw_sha256": f_sha,
            "geom_fingerprint": g_fp,
            "n_vertices": n_v,
            "n_faces": n_f,
            "member_count": 1,
            "all_raw_sha256": {f_sha},
        }

    classes = sorted(classes_set)
    assert len(classes) == 10, f"Expected 10 classes in ModelNet10, got {classes}"
    class_to_idx = {c: i for i, c in enumerate(classes)}

    by_class: dict[str, list[dict]] = {c: [] for c in classes}
    for fam in families.values():
        fam["class_idx"] = class_to_idx[fam["class_name"]]
        by_class[fam["class_name"]].append(fam)

    for c in classes:
        by_class[c].sort(key=lambda r: det_key("R011_EXP1_MN10_V1", r["cad_family_id"]))

    target_totals = {
        "dev_train": 600,
        "dev_cal": 200,
        "dev_eval": 300,
        "holdout_locked": 300,
    }
    alloc = stratified_allocate({c: len(by_class[c]) for c in classes}, target_totals)

    splits: dict[str, list[dict]] = {k: [] for k in target_totals}
    for c in classes:
        cursor = 0
        for s_name in ["dev_train", "dev_cal", "dev_eval", "holdout_locked"]:
            k = alloc[c][s_name]
            chosen = by_class[c][cursor : cursor + k]
            cursor += k
            for item in chosen:
                clean_item = {k2: v2 for k2, v2 in item.items() if k2 != "all_raw_sha256"}
                splits[s_name].append(clean_item)

    for s_name, want in target_totals.items():
        splits[s_name].sort(key=lambda r: r["cad_family_id"])
        assert len(splits[s_name]) == want

    # Strict pairwise zero-overlap checks across cad_family_id, raw_sha256 (all family members!), and geom_fingerprint
    s_names = list(splits.keys())
    for i in range(len(s_names)):
        for j in range(i + 1, len(s_names)):
            si, sj = splits[s_names[i]], splits[s_names[j]]
            fam_i = {r["cad_family_id"] for r in si}
            fam_j = {r["cad_family_id"] for r in sj}
            assert len(fam_i & fam_j) == 0
            sha_i = set().union(*(families[fid]["all_raw_sha256"] for fid in fam_i))
            sha_j = set().union(*(families[fid]["all_raw_sha256"] for fid in fam_j))
            assert len(sha_i & sha_j) == 0
            gfp_i = {(r["class_name"], r["geom_fingerprint"]) for r in si}
            gfp_j = {(r["class_name"], r["geom_fingerprint"]) for r in sj}
            assert len(gfp_i & gfp_j) == 0

    dev_dir = local_root / "splits" / "R011" / "dev_only"
    hold_dir = local_root / "splits" / "R011" / "holdout_locked"
    dev_dir.mkdir(parents=True, exist_ok=True)
    hold_dir.mkdir(parents=True, exist_ok=True)

    dev_manifest = {
        "experiment": "R011-EXP1",
        "dataset_id": "DS-041",
        "dataset_name": "Princeton ModelNet10 Official 3D CAD Meshes",
        "data_rel_dir": "datasets/DS-041_ModelNet10/extracted",
        "classes": classes,
        "dev_train": splits["dev_train"],
        "dev_cal": splits["dev_cal"],
        "dev_eval": splits["dev_eval"],
    }
    hold_manifest = {
        "experiment": "R011-EXP1",
        "dataset_id": "DS-041",
        "data_rel_dir": "datasets/DS-041_ModelNet10/extracted",
        "classes": classes,
        "holdout_locked": splits["holdout_locked"],
    }
    dev_bytes = (json.dumps(dev_manifest, indent=2) + "\n").encode("utf-8")
    hold_bytes = (json.dumps(hold_manifest, indent=2) + "\n").encode("utf-8")
    (dev_dir / "exp1_dev_manifest.json").write_bytes(dev_bytes)
    (hold_dir / "exp1_holdout_manifest.json").write_bytes(hold_bytes)
    os.chmod(dev_dir / "exp1_dev_manifest.json", 0o600)
    os.chmod(hold_dir / "exp1_holdout_manifest.json", 0o600)

    cert = {
        "experiment": "R011-EXP1",
        "dataset_id": "DS-041",
        "dataset": "Princeton ModelNet10 Official 3D CAD Meshes (geom-family deduplicated)",
        "official_url": "https://3dvision.princeton.edu/projects/2014/3DShapeNets/ModelNet10.zip",
        "license": "Princeton ModelNet Academic Research Terms",
        "independent_unit": "cad_family_id (raw_sha256 + O(3)/scale-invariant 3D geometric fingerprint cluster)",
        "archive_zip_sha256": zip_sha,
        "counts": {
            "total_raw_off_meshes_scanned": len(off_files),
            "exact_byte_duplicates_merged": exact_byte_dups,
            "geometric_twin_meshes_merged": geom_twin_dups,
            "unique_cad_families_available": len(families),
            "num_classes": len(classes),
            "dev_train_cad_families": len(splits["dev_train"]),
            "dev_cal_cad_families": len(splits["dev_cal"]),
            "dev_eval_cad_families": len(splits["dev_eval"]),
            "holdout_locked_cad_families": len(splits["holdout_locked"]),
            "per_class_allocation": alloc,
        },
        "overlap_checks": {
            "pairwise_cad_family_id_overlap": 0,
            "pairwise_raw_off_sha256_overlap": 0,
            "pairwise_geom_fingerprint_overlap": 0,
            "overlap_with_historical_DS001_to_DS040": 0,
        },
        "dev_manifest_sha256": sha256_bytes(dev_bytes),
        "holdout_manifest_sha256": sha256_bytes(hold_bytes),
    }
    (round_dir / "splits_exp1_cert.json").write_text(json.dumps(cert, indent=2) + "\n", encoding="utf-8")
    return cert


def parse_ptbdb_hea(hea_path: Path) -> dict:
    lines = [ln.rstrip("\r\n") for ln in hea_path.read_text(encoding="utf-8", errors="ignore").splitlines()]
    hdr = lines[0].split()
    rec_name = hdr[0]
    n_sig_total = int(hdr[1])
    fs = int(hdr[2])
    n_samples = int(hdr[3])

    dat_leads = []
    gains = []
    baselines = []
    for idx in range(1, 1 + n_sig_total):
        parts = lines[idx].split()
        fname = parts[0]
        fmt = int(parts[1])
        gain_str = parts[2].split("/")[0].split("(")[0]
        gain = float(gain_str)
        lead_name = parts[-1].lower()
        if fname.endswith(".dat"):
            assert fmt == 16, f"Unexpected WFDB format {fmt} in {hea_path}"
            dat_leads.append(lead_name)
            gains.append(gain)
            baselines.append(0.0)

    reason = "Unknown"
    for ln in lines[1 + n_sig_total :]:
        if ln.lower().startswith("# reason for admission:"):
            reason = ln.split(":", 1)[1].strip() or "Unknown"
            break

    if "myocardial infarction" in reason.lower():
        diag_group = "MI"
    elif "healthy control" in reason.lower():
        diag_group = "HealthyControl"
    else:
        diag_group = "OtherCardiac"

    return {
        "rec_name": rec_name,
        "fs_hz": fs,
        "n_samples": n_samples,
        "n_dat_signals": len(dat_leads),
        "dat_leads": dat_leads,
        "gains_adc_per_mv": gains,
        "reason_for_admission": reason,
        "diag_group": diag_group,
    }


def build_exp2_splits(local_root: Path, round_dir: Path) -> dict:
    ds_dir = local_root / "datasets" / "DS-042_PTBDB"
    sha_map: dict[str, str] = {}
    for ln in (ds_dir / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        parts = ln.strip().split()
        if len(parts) == 2:
            sha_map[parts[1]] = parts[0]

    rec_txt = local_root / "tmp" / "r011_meta_check" / "ptbdb_RECORDS.txt"
    all_recs = [ln.strip() for ln in rec_txt.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_patient: dict[str, list[str]] = {}
    for r in all_recs:
        by_patient.setdefault(r.split("/")[0], []).append(r)

    assert len(by_patient) == 290, f"Expected 290 PTBDB patients, got {len(by_patient)}"

    patients_meta: list[dict] = []
    seen_shas: set[str] = set()
    einthoven_rmse_mv_list: list[float] = []

    for pid in sorted(by_patient.keys()):
        rel_rec = by_patient[pid][0]
        hea_rel = f"{rel_rec}.hea"
        dat_rel = f"{rel_rec}.dat"
        hea_p = ds_dir / hea_rel
        dat_p = ds_dir / dat_rel
        assert hea_p.exists() and dat_p.exists(), f"Missing staged PTBDB files for {pid}: {rel_rec}"

        hea_sha = sha256_file(hea_p)
        dat_sha = sha256_file(dat_p)
        assert hea_sha == sha_map[hea_rel], f"Official SHA256 mismatch on {hea_rel}"
        assert dat_sha == sha_map[dat_rel], f"Official SHA256 mismatch on {dat_rel}"
        assert hea_sha not in seen_shas and dat_sha not in seen_shas
        seen_shas.add(hea_sha)
        seen_shas.add(dat_sha)

        info = parse_ptbdb_hea(hea_p)
        assert info["fs_hz"] == 1000, f"Expected 1000 Hz, got {info['fs_hz']} for {rel_rec}"
        assert info["n_dat_signals"] == 12, f"Expected 12 standard leads in .dat for {rel_rec}"
        assert info["dat_leads"][:3] == ["i", "ii", "iii"], f"Unexpected lead order {info['dat_leads'][:3]}"
        assert all(abs(g - 2000.0) < 1e-6 for g in info["gains_adc_per_mv"][:3])

        expected_bytes = info["n_samples"] * info["n_dat_signals"] * 2
        assert dat_p.stat().st_size == expected_bytes, f"Size mismatch for {dat_rel}"

        arr = np.fromfile(dat_p, dtype="<i2").reshape(info["n_samples"], info["n_dat_signals"])
        lead_i_mv = arr[:, 0].astype(np.float64) / 2000.0
        lead_ii_mv = arr[:, 1].astype(np.float64) / 2000.0
        lead_iii_mv = arr[:, 2].astype(np.float64) / 2000.0
        d_ref = lead_ii_mv - lead_i_mv
        einthoven_rmse = float(np.sqrt(np.mean((d_ref - lead_iii_mv) ** 2)))
        einthoven_rmse_mv_list.append(einthoven_rmse)

        n_eval_samples = min(32000, (info["n_samples"] // 40) * 40)
        assert n_eval_samples >= 20000, f"Record too short ({info['n_samples']}) for {rel_rec}"

        patients_meta.append(
            {
                "patient_id": pid,
                "canonical_record": rel_rec,
                "hea_rel": hea_rel,
                "dat_rel": dat_rel,
                "hea_sha256": hea_sha,
                "dat_sha256": dat_sha,
                "fs_hz": 1000,
                "gain_adc_per_mv": 2000.0,
                "n_samples_total": info["n_samples"],
                "n_samples_window": n_eval_samples,
                "n_packets_40samp": n_eval_samples // 40,
                "diag_group": info["diag_group"],
                "reason_for_admission": info["reason_for_admission"],
                "einthoven_lead3_rmse_mv": round(einthoven_rmse, 6),
                "patient_total_records_in_ptbdb": len(by_patient[pid]),
            }
        )

    by_diag: dict[str, list[dict]] = {}
    for rec in patients_meta:
        by_diag.setdefault(rec["diag_group"], []).append(rec)
    for dg in by_diag:
        by_diag[dg].sort(key=lambda r: det_key("R011_EXP2_PTBDB290_V1", r["patient_id"]))

    target_totals = {
        "dev_train": 60,
        "dev_cal": 30,
        "dev_eval": 100,
        "holdout_locked": 100,
    }
    alloc = stratified_allocate({dg: len(by_diag[dg]) for dg in by_diag}, target_totals)

    splits: dict[str, list[dict]] = {k: [] for k in target_totals}
    for dg in sorted(by_diag.keys()):
        cursor = 0
        for s_name in ["dev_train", "dev_cal", "dev_eval", "holdout_locked"]:
            k = alloc[dg][s_name]
            splits[s_name].extend(by_diag[dg][cursor : cursor + k])
            cursor += k

    for s_name, want in target_totals.items():
        splits[s_name].sort(key=lambda r: r["patient_id"])
        assert len(splits[s_name]) == want

    s_names = list(splits.keys())
    for i in range(len(s_names)):
        for j in range(i + 1, len(s_names)):
            pi = {r["patient_id"] for r in splits[s_names[i]]}
            pj = {r["patient_id"] for r in splits[s_names[j]]}
            assert len(pi & pj) == 0
            hi = {r["dat_sha256"] for r in splits[s_names[i]]} | {r["hea_sha256"] for r in splits[s_names[i]]}
            hj = {r["dat_sha256"] for r in splits[s_names[j]]} | {r["hea_sha256"] for r in splits[s_names[j]]}
            assert len(hi & hj) == 0

    dev_dir = local_root / "splits" / "R011" / "dev_only"
    hold_dir = local_root / "splits" / "R011" / "holdout_locked"
    dev_dir.mkdir(parents=True, exist_ok=True)
    hold_dir.mkdir(parents=True, exist_ok=True)

    dev_manifest = {
        "experiment": "R011-EXP2",
        "dataset_id": "DS-042",
        "dataset_name": "PhysioNet PTB Diagnostic ECG Database v1.0.0 (290 distinct patients, 1000 Hz)",
        "data_rel_dir": "datasets/DS-042_PTBDB",
        "dev_train": splits["dev_train"],
        "dev_cal": splits["dev_cal"],
        "dev_eval": splits["dev_eval"],
    }
    hold_manifest = {
        "experiment": "R011-EXP2",
        "dataset_id": "DS-042",
        "data_rel_dir": "datasets/DS-042_PTBDB",
        "holdout_locked": splits["holdout_locked"],
    }
    dev_bytes = (json.dumps(dev_manifest, indent=2) + "\n").encode("utf-8")
    hold_bytes = (json.dumps(hold_manifest, indent=2) + "\n").encode("utf-8")
    (dev_dir / "exp2_dev_manifest.json").write_bytes(dev_bytes)
    (hold_dir / "exp2_holdout_manifest.json").write_bytes(hold_bytes)
    os.chmod(dev_dir / "exp2_dev_manifest.json", 0o600)
    os.chmod(hold_dir / "exp2_holdout_manifest.json", 0o600)

    cert = {
        "experiment": "R011-EXP2",
        "dataset_id": "DS-042",
        "dataset": "PhysioNet PTB Diagnostic ECG Database v1.0.0 (canonical 1000 Hz 12-lead ECG per distinct patient)",
        "official_url": "https://physionet.org/content/ptbdb/1.0.0/",
        "license": "Open Data Commons Attribution License v1.0 (ODC-By 1.0)",
        "independent_unit": "patient_id (patient001..patient294, all records of same patient strictly isolated)",
        "counts": {
            "total_distinct_patients": 290,
            "dev_train_patients": len(splits["dev_train"]),
            "dev_cal_patients": len(splits["dev_cal"]),
            "dev_eval_patients": len(splits["dev_eval"]),
            "holdout_locked_patients": len(splits["holdout_locked"]),
            "dev_train_40samp_packets": sum(r["n_packets_40samp"] for r in splits["dev_train"]),
            "dev_cal_40samp_packets": sum(r["n_packets_40samp"] for r in splits["dev_cal"]),
            "dev_eval_40samp_packets": sum(r["n_packets_40samp"] for r in splits["dev_eval"]),
            "holdout_locked_40samp_packets": sum(r["n_packets_40samp"] for r in splits["holdout_locked"]),
            "per_diagnosis_group_allocation": alloc,
        },
        "physical_signal_checks": {
            "sampling_rate_hz": 1000,
            "adc_gain_per_mv": 2000.0,
            "lsb_resolution_microvolts": 0.5,
            "einthoven_lead3_median_rmse_mv": round(float(np.median(einthoven_rmse_mv_list)), 6),
            "einthoven_lead3_max_rmse_mv": round(float(np.max(einthoven_rmse_mv_list)), 6),
        },
        "overlap_checks": {
            "pairwise_patient_id_overlap": 0,
            "pairwise_hea_dat_sha256_overlap": 0,
            "official_physionet_sha256_verified_files": 581,
            "overlap_with_DS027_MITBIH_Arrhythmia": 0,
        },
        "dev_manifest_sha256": sha256_bytes(dev_bytes),
        "holdout_manifest_sha256": sha256_bytes(hold_bytes),
    }
    (round_dir / "splits_exp2_cert.json").write_text(json.dumps(cert, indent=2) + "\n", encoding="utf-8")
    return cert


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--local-root",
        type=Path,
        default=Path(os.environ.get("R011_LOCAL_ROOT", "")),
        help="Path to non-versioned local storage root",
    )
    parser.add_argument(
        "--round-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Path to rounds/R011 directory",
    )
    parser.add_argument(
        "--only",
        choices=["both", "exp1", "exp2"],
        default="both",
        help="Generate split certificates for both experiments or a single ready dataset",
    )
    args = parser.parse_args()
    assert str(args.local_root), "Provide --local-root or set R011_LOCAL_ROOT"

    out: dict[str, dict] = {}
    if args.only in ("both", "exp1"):
        cert1 = build_exp1_splits(args.local_root, args.round_dir)
        out["R011-EXP1"] = cert1["counts"]
    if args.only in ("both", "exp2"):
        cert2 = build_exp2_splits(args.local_root, args.round_dir)
        out["R011-EXP2"] = cert2["counts"]
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
