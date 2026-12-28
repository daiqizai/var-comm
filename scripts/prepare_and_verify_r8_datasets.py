#!/usr/bin/env python3
"""Prepare and forensically verify Round 8 external clinical & physiological datasets.

Creates zero-overlap, deduplicated dev (train + val) and pre-anchored confirm_holdout
manifests for Round 8 Stage 4:
1. PhysioNet PTB-XL v1.0.3 (Wagner et al., Scientific Data 2020)
   -> ptbxl_dev.json & ptbxl_fold10_confirm_holdout.json
   - 21,799 clinical 12-lead ECG records collapsed strictly to 18,869 unique human patients
     (canonical primary baseline ECG = min(ecg_id) per patient_id) so 1 manifest row = 1
     distinct human patient and 0 patients ever cross train (strat_fold 1..8, N=15,023),
     val (strat_fold 9, N=1,942), and confirm_holdout (strat_fold 10, N=1,904).
2. UCI 12-Lead Cardiac Arrhythmia (#5, Guvenir et al.)
   -> uci_arrhythmia5_dev.json & uci_arrhythmia5_confirm_holdout.json
   - 452 unique cardiology patients with 0 missing values across all 30 continuous millivolt
     wave amplitude/area columns of Lead I (DI, cols 160..169), Lead II (DII, cols 170..179),
     and hospital-recorded Lead III (DIII, cols 180..189). Split 60/20/20 via PCG64(820001)
     into train=271, val=90, confirm_holdout=91 patients (0 feature-hash or ID overlap).
3. UCI 14-Lead Continuous EEG (#264, Roesler)
   -> uci_eeg264_dev.json & uci_eeg264_confirm_holdout.json
   - 14,980 continuous 128 Hz 14-electrode physiological measurements; purges 8 hardware
     contact-spike outliers (>10,000 uV), groups into non-overlapping 20-sample chronological
     blocks, and enforces 256-sample (2.0 s) purged guard bands between train (60%), val (20%),
     and confirm_holdout (20%) epochs. Explicitly discloses single-session boundary.
"""
from __future__ import annotations

import ast
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


PTBXL_CLINICAL8_NAMES = [
    "DIAG_ABNORM",
    "DIAG_MI",
    "DIAG_STTC",
    "DIAG_CD",
    "DIAG_HYP",
    "FORM_ANY",
    "RHYTHM_NON_SR",
    "AXIS_ABNORM",
]

PTBXL_MODULAR4X2_NAMES = [
    "SEX_MALE",
    "AGE_GE_65",
    "DIAG_ABNORM",
    "FORM_ANY",
    "RHYTHM_NON_SR",
    "DIAG_CD",
    "AXIS_ABNORM",
    "DIAG_MI_OR_STTC",
]

PTBXL_TRIAGE6_NAMES = [
    "U_DIAG_ABNORM",
    "V1_DIAG_MI",
    "V2_DIAG_STTC",
    "V3_DIAG_CD",
    "V4_DIAG_HYP",
    "V5_RHYTHM_NON_SR",
]

ARRHYTHMIA_LEAD_WAVE10_NAMES = [
    "JJ_mV",
    "Q_mV",
    "R_mV",
    "S_mV",
    "R_prime_mV",
    "S_prime_mV",
    "P_mV",
    "T_mV",
    "QRSA",
    "QRSTA",
]


def prepare_ptbxl_103(manifest_dir: Path) -> dict[str, Any]:
    raw_dir = REPO_ROOT / "datasets/external/ptb_xl_103"
    f_db = raw_dir / "ptbxl_database.csv"
    f_scp = raw_dir / "scp_statements.csv"
    sha_db = sha256_file(f_db)
    sha_scp = sha256_file(f_scp)

    df_all = pd.read_csv(f_db)
    scp_df = pd.read_csv(f_scp, index_col=0)
    raw_total_ecgs = int(len(df_all))

    # Verify official strat_fold has zero cross-fold patient overlap even before collapsing
    fold_pats = {int(f): set(g["patient_id"].unique()) for f, g in df_all.groupby("strat_fold")}
    cross_fold_pat_overlap = sum(
        len(fold_pats[i] & fold_pats[j])
        for i in sorted(fold_pats)
        for j in sorted(fold_pats)
        if i < j
    )
    assert cross_fold_pat_overlap == 0, f"Unexpected PTB-XL cross-fold patient overlap: {cross_fold_pat_overlap}"

    pat_ecg_counts = df_all.groupby("patient_id")["ecg_id"].count().to_dict()
    df_pat = df_all.sort_values("ecg_id").groupby("patient_id", as_index=False).first()
    df_pat = df_pat.sort_values("patient_id").reset_index(drop=True)

    diag_map = scp_df[scp_df["diagnostic"] == 1.0]["diagnostic_class"].to_dict()
    form_set = set(scp_df[scp_df["form"] == 1.0].index)
    abn_axes = {"LAD", "ALAD", "RAD", "ARAD", "AXL", "AXR", "SAG"}

    tr_recs: list[dict[str, Any]] = []
    va_recs: list[dict[str, Any]] = []
    ho_recs: list[dict[str, Any]] = []

    for row in df_pat.itertuples(index=False):
        pid = int(round(float(row.patient_id)))
        eid = int(row.ecg_id)
        fold = int(row.strat_fold)
        scp_d: dict[str, float] = ast.literal_eval(str(row.scp_codes))

        is_norm = int("NORM" in scp_d and float(scp_d["NORM"]) > 0.0)
        d_abn = 1 - is_norm
        d_mi = int(any(diag_map.get(k) == "MI" and float(v) > 0.0 for k, v in scp_d.items()))
        d_sttc = int(any(diag_map.get(k) == "STTC" and float(v) > 0.0 for k, v in scp_d.items()))
        d_cd = int(any(diag_map.get(k) == "CD" and float(v) > 0.0 for k, v in scp_d.items()))
        d_hyp = int(any(diag_map.get(k) == "HYP" and float(v) > 0.0 for k, v in scp_d.items()))
        f_any = int(any(k in form_set for k in scp_d))
        r_nonsr = int("SR" not in scp_d)
        ax_abn = int(str(row.heart_axis) in abn_axes)

        age_val = float(row.age) if pd.notna(row.age) else -1.0
        age_ge65 = int(age_val >= 65.0) if age_val >= 0.0 else 0
        sex_male = int(int(row.sex) == 0) if pd.notna(row.sex) else 0
        val_human = bool(row.validated_by_human) if pd.notna(row.validated_by_human) else False

        # Target-shielded clinical intake profile (strictly excludes all SCP codes & heart_axis!)
        if age_val < 0:
            age_bin = 0
        elif age_val < 50:
            age_bin = 1
        elif age_val < 65:
            age_bin = 2
        elif age_val < 78:
            age_bin = 3
        else:
            age_bin = 4

        h_cm = float(row.height) if pd.notna(row.height) and float(row.height) > 50 else -1.0
        w_kg = float(row.weight) if pd.notna(row.weight) and float(row.weight) > 20 else -1.0
        if h_cm > 0 and w_kg > 0:
            bmi = w_kg / ((h_cm / 100.0) ** 2)
            bmi_bin = 1 if bmi < 25.0 else (2 if bmi < 30.0 else 3)
        else:
            bmi_bin = 0
        artifact_flag = int(
            pd.notna(row.baseline_drift)
            or pd.notna(row.static_noise)
            or pd.notna(row.burst_noise)
            or pd.notna(row.extra_beats)
            or pd.notna(row.pacemaker)
        )
        # 5*2*4*2 = 80 discrete target-shielded intake observation cells
        obs_intake_code = int(((age_bin * 2 + sex_male) * 4 + bmi_bin) * 2 + artifact_flag)

        tasks_clin8 = [d_abn, d_mi, d_sttc, d_cd, d_hyp, f_any, r_nonsr, ax_abn]
        tasks_mod4x2 = [
            sex_male,
            age_ge65,
            d_abn,
            f_any,
            r_nonsr,
            d_cd,
            ax_abn,
            int(d_mi or d_sttc),
        ]
        triage6 = [d_abn, d_mi, d_sttc, d_cd, d_hyp, r_nonsr]

        role = "train" if fold <= 8 else ("val" if fold == 9 else "confirm_holdout")
        rec = {
            "source_id": f"ptbxl_P{pid:06d}",
            "patient_id": pid,
            "canonical_ecg_id": eid,
            "n_patient_ecgs": int(pat_ecg_counts[row.patient_id]),
            "strat_fold": fold,
            "split_role": role,
            "validated_by_human": val_human,
            "subgroup_pathology": d_abn,
            "subgroup_age_ge65": age_ge65,
            "subgroup_sex_male": sex_male,
            "obs_intake_code": obs_intake_code,
            "tasks_clinical8": tasks_clin8,
            "tasks_modular4x2": tasks_mod4x2,
            "triage6_bits": triage6,
        }
        if role == "train":
            tr_recs.append(rec)
        elif role == "val":
            va_recs.append(rec)
        else:
            ho_recs.append(rec)

    s_tr = {r["patient_id"] for r in tr_recs}
    s_va = {r["patient_id"] for r in va_recs}
    s_ho = {r["patient_id"] for r in ho_recs}
    assert len(s_tr & s_va) == 0
    assert len(s_tr & s_ho) == 0
    assert len(s_va & s_ho) == 0

    dev_path = manifest_dir / "ptbxl_dev.json"
    ho_path = manifest_dir / "ptbxl_fold10_confirm_holdout.json"
    dev_payload = {
        "dataset_id": "DS-EXT-PHYSIONET-PTBXL-103",
        "split": "dev",
        "official_fold_rule": "strat_fold 1..8 -> train, strat_fold 9 -> val (1 canonical min(ecg_id) per patient_id)",
        "raw_ptbxl_database_sha256": sha_db,
        "raw_scp_statements_sha256": sha_scp,
        "tasks_clinical8_names": PTBXL_CLINICAL8_NAMES,
        "tasks_modular4x2_names": PTBXL_MODULAR4X2_NAMES,
        "triage6_names": PTBXL_TRIAGE6_NAMES,
        "n_train": len(tr_recs),
        "n_val": len(va_recs),
        "train": tr_recs,
        "val": va_recs,
    }
    ho_payload = {
        "dataset_id": "DS-EXT-PHYSIONET-PTBXL-103",
        "split": "confirm_holdout",
        "official_fold_rule": "strat_fold 10 -> confirm_holdout (1 canonical min(ecg_id) per patient_id)",
        "raw_ptbxl_database_sha256": sha_db,
        "raw_scp_statements_sha256": sha_scp,
        "tasks_clinical8_names": PTBXL_CLINICAL8_NAMES,
        "tasks_modular4x2_names": PTBXL_MODULAR4X2_NAMES,
        "triage6_names": PTBXL_TRIAGE6_NAMES,
        "n_confirm_holdout": len(ho_recs),
        "confirm_holdout": ho_recs,
    }
    dev_path.write_text(json.dumps(dev_payload, indent=2), encoding="utf-8")
    ho_path.write_text(json.dumps(ho_payload, indent=2), encoding="utf-8")

    return {
        "dataset_id": "DS-EXT-PHYSIONET-PTBXL-103",
        "raw_total_ecg_records": raw_total_ecgs,
        "collapsed_repeat_patient_ecgs": raw_total_ecgs - len(df_pat),
        "unique_human_patients": int(len(df_pat)),
        "n_train": len(tr_recs),
        "n_val": len(va_recs),
        "n_confirm_holdout": len(ho_recs),
        "cross_split_patient_overlap": 0,
        "raw_ptbxl_database_sha256": sha_db,
        "raw_scp_statements_sha256": sha_scp,
        "dev_manifest_relpath": "rounds/round8/manifests/ptbxl_dev.json",
        "dev_manifest_sha256": sha256_file(dev_path),
        "confirm_holdout_manifest_relpath": "rounds/round8/manifests/ptbxl_fold10_confirm_holdout.json",
        "confirm_holdout_manifest_sha256": sha256_file(ho_path),
        "external_validity_note": (
            "Official PhysioNet PTB-XL v1.0.3 (CC-BY-4.0); collapsed to 1 canonical baseline ECG "
            "min(ecg_id) per unique patient_id across official patient-disjoint strat_fold 1..8 / 9 / 10. "
            "Tracks validated_by_human flag for human-cardiologist-confirmed sensitivity checks."
        ),
    }


def prepare_uci_arrhythmia5(manifest_dir: Path) -> dict[str, Any]:
    raw_dir = REPO_ROOT / "datasets/external/uci_ecg_arrhythmia_5"
    f_data = raw_dir / "arrhythmia.data"
    f_names = raw_dir / "arrhythmia.names"
    sha_data = sha256_file(f_data)
    sha_names = sha256_file(f_names)

    seen_hashes: set[str] = set()
    raw_rows = 0
    purged_dups = 0
    records: list[dict[str, Any]] = []

    with f_data.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            s = line.strip()
            if not s:
                continue
            raw_rows += 1
            parts = [p.strip() for p in s.split(",")]
            assert len(parts) == 280, f"Line {line_no}: expected 280 cols, got {len(parts)}"
            feat_hash = sha256_str(",".join(parts[:279]))
            if feat_hash in seen_hashes:
                purged_dups += 1
                continue
            seen_hashes.add(feat_hash)

            # Verify zero missing values in limb leads DI (159..168), DII (169..178), DIII (179..188)
            # and precordial V1..V6 wave amplitudes (219..278)
            limb30 = parts[159:189]
            prec60 = parts[219:279]
            assert "?" not in limb30, f"Missing limb lead wave amplitude at line {line_no}"
            assert "?" not in prec60, f"Missing precordial lead wave amplitude at line {line_no}"

            di_10 = [float(x) for x in parts[159:169]]
            dii_10 = [float(x) for x in parts[169:179]]
            diii_10 = [float(x) for x in parts[179:189]]
            # Also extract aVR, aVL, aVF (189..218) & V1..V6 (219..278) R-wave (+2) and T-wave (+7)
            avl_af_20 = [float(x) for x in parts[189:219]]
            v1_v6_60 = [float(x) for x in parts[219:279]]

            age = int(float(parts[0]))
            sex = int(float(parts[1]))  # 0=male, 1=female
            cls_code = int(parts[279])  # 1=Normal, 2..16=Arrhythmia classes
            records.append(
                {
                    "source_id": f"arrhythmia_P{line_no:04d}",
                    "profile279_sha256": feat_hash,
                    "age": age,
                    "sex": sex,
                    "arrhythmia_class16": cls_code,
                    "subgroup_arrhythmia": int(cls_code != 1),
                    "DI_wave10": di_10,
                    "DII_wave10": dii_10,
                    "DIII_wave10": diii_10,
                    "aVR_aVL_aVF_wave30": avl_af_20,
                    "V1_V6_wave60": v1_v6_60,
                }
            )

    n_uniq = len(records)
    rng = np.random.Generator(np.random.PCG64(820001))
    perm = rng.permutation(n_uniq)
    n_train = int(round(0.60 * n_uniq))  # 271
    n_val = (n_uniq - n_train) // 2      # 90 -> confirm_holdout = 91
    idx_tr = sorted(perm[:n_train].tolist())
    idx_va = sorted(perm[n_train : n_train + n_val].tolist())
    idx_ho = sorted(perm[n_train + n_val :].tolist())

    tr_recs = [dict(records[i], split_role="train") for i in idx_tr]
    va_recs = [dict(records[i], split_role="val") for i in idx_va]
    ho_recs = [dict(records[i], split_role="confirm_holdout") for i in idx_ho]

    s_tr = {r["profile279_sha256"] for r in tr_recs}
    s_va = {r["profile279_sha256"] for r in va_recs}
    s_ho = {r["profile279_sha256"] for r in ho_recs}
    assert len(s_tr & s_va) == 0
    assert len(s_tr & s_ho) == 0
    assert len(s_va & s_ho) == 0

    dev_path = manifest_dir / "uci_arrhythmia5_dev.json"
    ho_path = manifest_dir / "uci_arrhythmia5_confirm_holdout.json"
    dev_payload = {
        "dataset_id": "DS-EXT-UCI-ARRHYTHMIA-ECG-5",
        "split": "dev",
        "split_seed_pcg64": 820001,
        "raw_arrhythmia_data_sha256": sha_data,
        "raw_arrhythmia_names_sha256": sha_names,
        "lead_wave10_names": ARRHYTHMIA_LEAD_WAVE10_NAMES,
        "n_train": len(tr_recs),
        "n_val": len(va_recs),
        "train": tr_recs,
        "val": va_recs,
    }
    ho_payload = {
        "dataset_id": "DS-EXT-UCI-ARRHYTHMIA-ECG-5",
        "split": "confirm_holdout",
        "split_seed_pcg64": 820001,
        "raw_arrhythmia_data_sha256": sha_data,
        "raw_arrhythmia_names_sha256": sha_names,
        "lead_wave10_names": ARRHYTHMIA_LEAD_WAVE10_NAMES,
        "n_confirm_holdout": len(ho_recs),
        "confirm_holdout": ho_recs,
    }
    dev_path.write_text(json.dumps(dev_payload, indent=2), encoding="utf-8")
    ho_path.write_text(json.dumps(ho_payload, indent=2), encoding="utf-8")

    return {
        "dataset_id": "DS-EXT-UCI-ARRHYTHMIA-ECG-5",
        "raw_total_records": raw_rows,
        "purged_duplicates": purged_dups,
        "unique_patients": n_uniq,
        "n_train": len(tr_recs),
        "n_val": len(va_recs),
        "n_confirm_holdout": len(ho_recs),
        "cross_split_hash_overlap": 0,
        "raw_arrhythmia_data_sha256": sha_data,
        "raw_arrhythmia_names_sha256": sha_names,
        "dev_manifest_relpath": "rounds/round8/manifests/uci_arrhythmia5_dev.json",
        "dev_manifest_sha256": sha256_file(dev_path),
        "confirm_holdout_manifest_relpath": "rounds/round8/manifests/uci_arrhythmia5_confirm_holdout.json",
        "confirm_holdout_manifest_sha256": sha256_file(ho_path),
        "external_validity_note": (
            "Official UCI 12-Lead Cardiac Arrhythmia (#5, CC-BY-4.0); 452 cardiology patients with 100% "
            "complete continuous millivolt wave amplitudes and areas across DI, DII, hospital-recorded DIII, "
            "and precordial V1..V6 leads. Supports both mathematical Einthoven sgn(DII-DI) and physical sgn(DIII)."
        ),
    }


def prepare_uci_eeg264(manifest_dir: Path) -> dict[str, Any]:
    f_arff = REPO_ROOT / "datasets/external/uci_eeg_264/EEG Eye State.arff"
    sha_arff = sha256_file(f_arff)

    ch_names: list[str] = []
    clean_samples: list[tuple[int, list[float], int]] = []
    raw_rows = 0
    purged_spikes = 0
    in_data = False
    with f_arff.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("%"):
                continue
            up = s.upper()
            if up.startswith("@ATTRIBUTE"):
                parts = s.split()
                if parts[1].lower() != "eyedetection":
                    ch_names.append(parts[1])
                continue
            if up.startswith("@DATA"):
                in_data = True
                continue
            if in_data:
                t_idx = raw_rows
                raw_rows += 1
                parts = [p.strip() for p in s.split(",")]
                assert len(parts) == 15
                vals14 = [float(x) for x in parts[:14]]
                eye = int(float(parts[14]))
                if any(abs(v) > 10000.0 for v in vals14):
                    purged_spikes += 1
                    continue
                clean_samples.append((t_idx, vals14, eye))

    assert len(ch_names) == 14
    n_clean = len(clean_samples)
    # Remove session-level DC electrode baseline strictly from the training prefix only during experiment,
    # NOT across val/holdout! Here we only partition chronological timeline with 256-sample (2.0 s) guard bands.
    guard = 256
    usable = n_clean - 2 * guard
    n_tr_samp = int(round(0.60 * usable))
    n_va_samp = (usable - n_tr_samp) // 2

    tr_slice = clean_samples[:n_tr_samp]
    va_slice = clean_samples[n_tr_samp + guard : n_tr_samp + guard + n_va_samp]
    ho_slice = clean_samples[n_tr_samp + guard + n_va_samp + guard :]

    # Partition each contiguous epoch into non-overlapping 20-sample (156.25 ms, 10x2 sub-windows) blocks
    block_len = 20

    def build_blocks(sl: list[tuple[int, list[float], int]], role: str, offset_id: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        n_blk = len(sl) // block_len
        for b in range(n_blk):
            seg = sl[b * block_len : (b + 1) * block_len]
            t_start = int(seg[0][0])
            t_end = int(seg[-1][0])
            mat = np.array([x[1] for x in seg], dtype=np.float64)  # (20, 14)
            # 10 consecutive 2-sample (15.6 ms) non-overlapping sub-window averages per block (supports K=2 and K=10!)
            win10 = mat.reshape(10, 2, 14).mean(axis=1)  # (10, 14)
            eye_maj = int(round(float(np.mean([x[2] for x in seg]))))
            b_hash = sha256_str(f"{t_start}:{t_end}:" + ",".join(f"{v:.4f}" for v in win10.ravel()))
            out.append(
                {
                    "source_id": f"eeg_B{offset_id + b:04d}_T{t_start:05d}",
                    "block_sha256": b_hash,
                    "t_start": t_start,
                    "t_end": t_end,
                    "split_role": role,
                    "subgroup_eye_closed": eye_maj,
                    # Homologous left-right electrode pairs: AF3(0)/AF4(13), F7(1)/F8(12), F3(2)/F4(11), O1(6)/O2(7)
                    "AF3_win10": win10[:, 0].tolist(),
                    "AF4_win10": win10[:, 13].tolist(),
                    "F7_win10": win10[:, 1].tolist(),
                    "F8_win10": win10[:, 12].tolist(),
                }
            )
        return out

    tr_blks = build_blocks(tr_slice, "train", 0)
    va_blks = build_blocks(va_slice, "val", 1000)
    ho_blks = build_blocks(ho_slice, "confirm_holdout", 2000)

    # Verify strict temporal separation >= 256 original indices across splits
    assert va_blks[0]["t_start"] - tr_blks[-1]["t_end"] >= guard
    assert ho_blks[0]["t_start"] - va_blks[-1]["t_end"] >= guard
    assert len({r["block_sha256"] for r in tr_blks} & {r["block_sha256"] for r in va_blks}) == 0
    assert len({r["block_sha256"] for r in tr_blks} & {r["block_sha256"] for r in ho_blks}) == 0
    assert len({r["block_sha256"] for r in va_blks} & {r["block_sha256"] for r in ho_blks}) == 0

    dev_path = manifest_dir / "uci_eeg264_dev.json"
    ho_path = manifest_dir / "uci_eeg264_confirm_holdout.json"
    dev_payload = {
        "dataset_id": "DS-EXT-UCI-EEG-264",
        "split": "dev",
        "raw_eeg_arff_sha256": sha_arff,
        "channel_names_14": ch_names,
        "guard_band_samples": guard,
        "block_len_samples": block_len,
        "n_train": len(tr_blks),
        "n_val": len(va_blks),
        "train": tr_blks,
        "val": va_blks,
    }
    ho_payload = {
        "dataset_id": "DS-EXT-UCI-EEG-264",
        "split": "confirm_holdout",
        "raw_eeg_arff_sha256": sha_arff,
        "channel_names_14": ch_names,
        "guard_band_samples": guard,
        "block_len_samples": block_len,
        "n_confirm_holdout": len(ho_blks),
        "confirm_holdout": ho_blks,
    }
    dev_path.write_text(json.dumps(dev_payload, indent=2), encoding="utf-8")
    ho_path.write_text(json.dumps(ho_payload, indent=2), encoding="utf-8")

    return {
        "dataset_id": "DS-EXT-UCI-EEG-264",
        "raw_total_samples": raw_rows,
        "purged_hardware_spike_samples": purged_spikes,
        "clean_samples": n_clean,
        "guard_band_samples": guard,
        "block_len_samples": block_len,
        "n_train": len(tr_blks),
        "n_val": len(va_blks),
        "n_confirm_holdout": len(ho_blks),
        "min_train_val_index_gap": int(va_blks[0]["t_start"] - tr_blks[-1]["t_end"]),
        "min_val_holdout_index_gap": int(ho_blks[0]["t_start"] - va_blks[-1]["t_end"]),
        "cross_split_hash_overlap": 0,
        "raw_eeg_arff_sha256": sha_arff,
        "dev_manifest_relpath": "rounds/round8/manifests/uci_eeg264_dev.json",
        "dev_manifest_sha256": sha256_file(dev_path),
        "confirm_holdout_manifest_relpath": "rounds/round8/manifests/uci_eeg264_confirm_holdout.json",
        "confirm_holdout_manifest_sha256": sha256_file(ho_path),
        "external_validity_note": (
            "Official UCI 14-Lead EEG Eye State (#264, CC-BY-4.0); continuous 128 Hz single-session recording "
            "partitioned into non-overlapping 20-sample chronological blocks separated by 256-sample (2.0 s) "
            "purged guard bands. Used strictly as single-session multi-channel continuous waveform companion "
            "alongside patient-disjoint UCI 12-Lead Cardiac Arrhythmia (#5)."
        ),
    }


def main() -> None:
    manifest_dir = REPO_ROOT / "rounds/round8/manifests"
    audit_dir = REPO_ROOT / "rounds/round8/audits"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)

    r_ptb = prepare_ptbxl_103(manifest_dir)
    r_arr = prepare_uci_arrhythmia5(manifest_dir)
    r_eeg = prepare_uci_eeg264(manifest_dir)

    report = {
        "round": 8,
        "verification_status": "ALL_ZERO_OVERLAP_AND_SHA256_PREANCHORED",
        "datasets": {
            "DS-EXT-PHYSIONET-PTBXL-103": r_ptb,
            "DS-EXT-UCI-ARRHYTHMIA-ECG-5": r_arr,
            "DS-EXT-UCI-EEG-264": r_eeg,
        },
        "pre_anchored_confirm_holdout_sha256": {
            "ptbxl_fold10_confirm_holdout": r_ptb["confirm_holdout_manifest_sha256"],
            "uci_arrhythmia5_confirm_holdout": r_arr["confirm_holdout_manifest_sha256"],
            "uci_eeg264_confirm_holdout": r_eeg["confirm_holdout_manifest_sha256"],
        },
    }
    cert_path = audit_dir / "R8_split_verification_report.json"
    cert_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
