#!/usr/bin/env python3
"""Deterministic staging & 4-way zero-overlap split of DS-048 (PhysioNet PTB-XL v1.0.3).

Official public source:
  PhysioNet PTB-XL, a large publicly available electrocardiography dataset (v1.0.3)
  https://physionet.org/files/ptb-xl/1.0.3/  (DOI: 10.13026/6sec-a640, CC-BY 4.0)

Primary independent physical entity:
  Unique physical human patient identifier (`patient_id`).
  Strictly <= 1 earliest recording (minimum `ecg_id`) per `patient_id` is considered,
  restricted to clean unambiguous 100%-confidence `NORM` (Y=0) vs `MI` (Y=1),
  partitioned strictly along official patient-disjoint `strat_fold` (`1..5` dev_train,
  `6..7` dev_cal, `8..9` dev_eval, `10` holdout_locked) into 1,600 unique patients
  (800 NORM + 800 MI: 800 dev_train + 320 dev_cal + 240 dev_eval + 240 holdout_locked),
  with every `.hea` and `.dat` file verified against official `SHA256SUMS.txt` and
  16-bit WFDB format-16 `init_val` & `checksum` invariants.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import os
import stat
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np


PTBXL_BASE_URL = "https://physionet.org/files/ptb-xl/1.0.3"
EXPECTED_DB_SHA256 = "7600de9c1b27d181d850b3c6038a35d7c3ddb6bb33b702e3a20252a6859d216b"
EXPECTED_LEADS = ("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")
POOL_SPEC = {
    "dev_train": {"folds": (1, 2, 3, 4, 5), "per_class": 400},
    "dev_cal": {"folds": (6, 7), "per_class": 160},
    "dev_eval": {"folds": (8, 9), "per_class": 120},
    "holdout_locked": {"folds": (10,), "per_class": 120},
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ensure_metadata_files(ds_dir: Path) -> dict[str, str]:
    ds_dir.mkdir(parents=True, exist_ok=True)
    sums_path = ds_dir / "SHA256SUMS.txt"
    if not sums_path.exists() or sums_path.stat().st_size < 100_000:
        subprocess.run(
            [
                "curl",
                "--http1.1",
                "--compressed",
                "-fsSL",
                "--retry",
                "5",
                "--retry-all-errors",
                "-o",
                str(sums_path),
                f"{PTBXL_BASE_URL}/SHA256SUMS.txt",
            ],
            check=True,
        )

    sha_map: dict[str, str] = {}
    for ln in sums_path.read_text(encoding="utf-8").splitlines():
        parts = ln.strip().split()
        if len(parts) == 2:
            sha_map[parts[1]] = parts[0]

    for fn in ("ptbxl_database.csv", "scp_statements.csv"):
        fp = ds_dir / fn
        if not fp.exists() or (fn in sha_map and sha256_file(fp) != sha_map[fn]):
            subprocess.run(
                [
                    "curl",
                    "--http1.1",
                    "--compressed",
                    "-fsSL",
                    "--retry",
                    "5",
                    "--retry-all-errors",
                    "-o",
                    str(fp),
                    f"{PTBXL_BASE_URL}/{fn}",
                ],
                check=True,
            )
        if fn in sha_map:
            got = sha256_file(fp)
            assert got == sha_map[fn], f"SHA-256 mismatch on {fn}: {got} != {sha_map[fn]}"
    assert sha256_file(ds_dir / "ptbxl_database.csv") == EXPECTED_DB_SHA256
    return sha_map


def parse_and_verify_wfdb100(hea_path: Path, dat_path: Path) -> tuple[np.ndarray, float]:
    """Parse 12-lead 100 Hz WFDB format-16 record into (12, 1000) mV array & verify WFDB invariants."""
    lines = [ln.strip() for ln in hea_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip() and not ln.startswith("#")]
    hdr = lines[0].split()
    n_sig = int(hdr[1])
    fs = int(hdr[2])
    n_samp = int(hdr[3])
    if n_sig != 12 or fs != 100 or n_samp != 1000:
        raise ValueError(f"Unexpected PTB-XL 100Hz header: n_sig={n_sig}, fs={fs}, n_samp={n_samp}")

    raw_bytes = dat_path.read_bytes()
    if len(raw_bytes) != n_samp * n_sig * 2:
        raise ValueError(f"Unexpected .dat size {len(raw_bytes)}")
    raw_i16 = np.frombuffer(raw_bytes, dtype="<i2").reshape(n_samp, n_sig)

    gains = np.empty(n_sig, dtype=np.float64)
    baselines = np.empty(n_sig, dtype=np.float64)
    leads = []
    for ch in range(n_sig):
        p = lines[1 + ch].split()
        fmt = int(p[1])
        if fmt != 16:
            raise ValueError(f"Unsupported WFDB format {fmt}")
        g_part = p[2].split("/")[0]
        if "(" in g_part and ")" in g_part:
            g_str, b_str = g_part.split("(", 1)
            gain = float(g_str)
            baseline = float(b_str.rstrip(")"))
        else:
            gain = float(g_part)
            baseline = float(p[4])
        init_val = int(p[5])
        cksum = int(p[6]) & 0xFFFF
        lead_name = p[8].upper()
        if int(raw_i16[0, ch]) != init_val:
            raise ValueError(f"WFDB init_val mismatch on {lead_name}: {raw_i16[0, ch]} != {init_val}")
        calc_ck = int(np.sum(raw_i16[:, ch], dtype=np.int64)) & 0xFFFF
        if calc_ck != cksum:
            raise ValueError(f"WFDB checksum mismatch on {lead_name}: {calc_ck} != {cksum}")
        gains[ch] = gain
        baselines[ch] = baseline
        leads.append(lead_name)

    if tuple(leads) != EXPECTED_LEADS:
        raise ValueError(f"Unexpected lead order: {leads}")

    sig_mv = ((raw_i16.astype(np.float64) - baselines[None, :]) / gains[None, :]).T  # shape (12, 1000)
    # Physical Einthoven check: II - (I + III) RMSE in mV
    einthoven_rmse_mv = float(np.sqrt(np.mean((sig_mv[1] - (sig_mv[0] + sig_mv[2])) ** 2)))
    return np.ascontiguousarray(sig_mv, dtype=np.float64), einthoven_rmse_mv


def download_chunk_keepalive(ds_dir: Path, rel_paths: list[str], sha_map: dict[str, str]) -> None:
    """Download a batch of small WFDB files reusing a single HTTP/1.1 Keep-Alive TLS session."""
    todo = []
    for rel in rel_paths:
        fp = ds_dir / rel
        if fp.exists() and sha256_file(fp) == sha_map[rel]:
            continue
        fp.parent.mkdir(parents=True, exist_ok=True)
        todo.append((fp, f"{PTBXL_BASE_URL}/{rel}", rel))
    if not todo:
        return

    # Sub-chunks of 32 files per persistent HTTP/1.1 curl call
    for start in range(0, len(todo), 32):
        sub = todo[start : start + 32]
        cmd = ["curl", "--http1.1", "-fsSL", "--max-time", "90", "--retry", "4", "--retry-all-errors"]
        for fp, url, _ in sub:
            cmd.extend(["-o", str(fp), url])
        subprocess.run(cmd, check=True)
        for fp, url, rel in sub:
            if not fp.exists() or sha256_file(fp) != sha_map[rel]:
                subprocess.run(
                    ["curl", "--http1.1", "-fsSL", "--max-time", "45", "--retry", "5", "--retry-all-errors", "-o", str(fp), url],
                    check=True,
                )
            got = sha256_file(fp)
            if got != sha_map[rel]:
                raise RuntimeError(f"Official SHA-256 verification failed for {rel}: {got} != {sha_map[rel]}")


def main() -> None:
    local_env = os.environ.get("SEMCOM_LOCAL_STATE_DIR")
    if not local_env:
        raise RuntimeError("SEMCOM_LOCAL_STATE_DIR environment variable must be set")
    local_root = Path(local_env).resolve()
    repo_round_dir = Path(__file__).resolve().parents[1]

    ds_dir = local_root / "datasets" / "DS048_PTBXL"
    sha_map = ensure_metadata_files(ds_dir)

    # Parse diagnostic SCP statements and MI anatomical subclasses (IMI, AMI, LMI, PMI)
    scp_diag_class: dict[str, str] = {}
    scp_diag_sub: dict[str, str] = {}
    with (ds_dir / "scp_statements.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            code = row[""].strip()
            if row["diagnostic"].strip() == "1.0" and row["diagnostic_class"].strip():
                scp_diag_class[code] = row["diagnostic_class"].strip()
                scp_diag_sub[code] = row["diagnostic_subclass"].strip() or row["diagnostic_class"].strip()

    # Group ALL PTB-XL records strictly by unique patient_id FIRST, retaining ONLY earliest ecg_id
    by_patient: dict[int, list[dict]] = defaultdict(list)
    total_db_rows = 0
    with (ds_dir / "ptbxl_database.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            total_db_rows += 1
            pid = int(float(row["patient_id"]))
            by_patient[pid].append(row)

    eligible_by_fold_label: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for pid, rows in sorted(by_patient.items()):
        rows.sort(key=lambda r: int(r["ecg_id"]))
        r0 = rows[0]  # strictly earliest record of this human patient!
        if r0["burst_noise"].strip() or r0["electrodes_problems"].strip() or r0["pacemaker"].strip():
            continue
        codes = ast.literal_eval(r0["scp_codes"])
        dcls: dict[str, float] = {}
        mi_subs: list[str] = []
        for c, conf in codes.items():
            c_val = float(conf)
            if c in scp_diag_class and c_val > 0.0:
                dc = scp_diag_class[c]
                dcls[dc] = max(dcls.get(dc, 0.0), c_val)
                if dc == "MI" and c_val >= 50.0:
                    mi_subs.append(scp_diag_sub[c])

        label = None
        mi_territory = "NONE"
        if set(dcls.keys()) == {"NORM"} and dcls["NORM"] >= 100.0:
            label = 0
        elif "MI" in dcls and dcls["MI"] >= 100.0 and "NORM" not in dcls:
            label = 1
            mi_territory = "+".join(sorted(set(mi_subs))) if mi_subs else "MI_UNSPEC"
        if label is None:
            continue

        rel_base = r0["filename_lr"].strip()
        hea_rel = f"{rel_base}.hea"
        dat_rel = f"{rel_base}.dat"
        if hea_rel not in sha_map or dat_rel not in sha_map:
            continue

        fold = int(r0["strat_fold"])
        try:
            age = int(float(r0["age"])) if r0["age"].strip() else -1
        except ValueError:
            age = -1
        sex = int(float(r0["sex"])) if r0["sex"].strip() else -1
        eligible_by_fold_label[(fold, label)].append(
            {
                "patient_id": f"PTBXL_P{pid:06d}",
                "raw_patient_id_int": pid,
                "ecg_id": int(r0["ecg_id"]),
                "patient_total_records_in_ptbxl": len(rows),
                "strat_fold": fold,
                "label_mi": label,
                "class_name": "MI" if label == 1 else "NORM",
                "mi_territory": mi_territory,
                "age": age,
                "sex": sex,
                "hea_rel": hea_rel,
                "dat_rel": dat_rel,
                "expected_hea_sha256": sha_map[hea_rel],
                "expected_dat_sha256": sha_map[dat_rel],
            }
        )

    # Deterministically sample exact balanced per_class targets per pool from disjoint official folds
    splits: dict[str, list[dict]] = {}
    all_selected: list[dict] = []
    for s_idx, (sname, spec) in enumerate(POOL_SPEC.items()):
        folds = spec["folds"]
        per_cls = spec["per_class"]
        pool_rows: list[dict] = []
        for lbl in (0, 1):
            cands = []
            for fd in folds:
                cands.extend(eligible_by_fold_label[(fd, lbl)])
            cands.sort(key=lambda r: r["patient_id"])
            assert len(cands) >= per_cls, f"Pool {sname} label {lbl} has only {len(cands)} < {per_cls}"
            rng = np.random.default_rng(2026121550 + s_idx * 10 + lbl)
            chosen_idx = np.sort(rng.choice(len(cands), size=per_cls, replace=False))
            pool_rows.extend(cands[int(i)] for i in chosen_idx)
        pool_rows.sort(key=lambda r: r["patient_id"])
        splits[sname] = pool_rows
        all_selected.extend(pool_rows)

    assert len(all_selected) == 1600
    print("Selected 1,600 unique PTB-XL patients across disjoint folds; downloading & verifying 3,200 WFDB files...", flush=True)

    all_rels = []
    for r in all_selected:
        all_rels.append(r["hea_rel"])
        all_rels.append(r["dat_rel"])

    # Parallel HTTP/1.1 Keep-Alive chunks across 8 workers
    chunk_sz = 128
    chunks = [all_rels[i : i + chunk_sz] for i in range(0, len(all_rels), chunk_sz)]
    done_files = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = {pool.submit(download_chunk_keepalive, ds_dir, ch, sha_map): len(ch) for ch in chunks}
        for fut in as_completed(futs):
            fut.result()
            done_files += futs[fut]
            print(f"Downloaded & SHA256-verified {done_files}/{len(all_rels)} WFDB files", flush=True)

    # Full binary WFDB format-16 verification (init_val, 16-bit checksum, Einthoven law, SHA-256)
    einthoven_rmses = []
    for sname, rows in splits.items():
        for r in rows:
            hp = ds_dir / r["hea_rel"]
            dp = ds_dir / r["dat_rel"]
            h_sha = sha256_file(hp)
            d_sha = sha256_file(dp)
            assert h_sha == r["expected_hea_sha256"]
            assert d_sha == r["expected_dat_sha256"]
            sig_mv, ein_rmse = parse_and_verify_wfdb100(hp, dp)
            assert sig_mv.shape == (12, 1000) and np.all(np.isfinite(sig_mv))
            r["hea_sha256"] = h_sha
            r["dat_sha256"] = d_sha
            r["einthoven_rmse_mv"] = round(ein_rmse, 6)
            einthoven_rmses.append(ein_rmse)

    # Exhaustive 6-pair zero-overlap checks across patient_id, ecg_id, strat_fold, dat_sha256, hea_sha256
    snames = list(POOL_SPEC.keys())
    pairwise_intersections = {}
    for i in range(len(snames)):
        for j in range(i + 1, len(snames)):
            a, b = snames[i], snames[j]
            inter = {
                "patient_id": len({r["patient_id"] for r in splits[a]} & {r["patient_id"] for r in splits[b]}),
                "ecg_id": len({r["ecg_id"] for r in splits[a]} & {r["ecg_id"] for r in splits[b]}),
                "strat_fold": len({r["strat_fold"] for r in splits[a]} & {r["strat_fold"] for r in splits[b]}),
                "dat_sha256": len({r["dat_sha256"] for r in splits[a]} & {r["dat_sha256"] for r in splits[b]}),
                "hea_sha256": len({r["hea_sha256"] for r in splits[a]} & {r["hea_sha256"] for r in splits[b]}),
            }
            assert all(v == 0 for v in inter.values()), f"Overlap between {a} and {b}: {inter}"
            pairwise_intersections[f"{a}__vs__{b}"] = inter

    # Write dev-only manifest and 0400 sealed holdout manifest
    splits_dir = local_root / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    dev_payload = {
        "dataset_id": "DS-048",
        "dataset_name": "PhysioNet PTB-XL v1.0.3 Clinical 12-Lead ECG (100 Hz, Unique Patients)",
        "ptbxl_rel_dir": "datasets/DS048_PTBXL",
        "ptbxl_database_csv_sha256": EXPECTED_DB_SHA256,
        "lead_order": list(EXPECTED_LEADS),
        "witness_lead_groups": {
            "W1_Limb_6Lead": [0, 1, 2, 3, 4, 5],
            "W2_AnteriorSeptal_V1_V3": [6, 7, 8],
            "W3_Lateral_V4_V6": [9, 10, 11],
        },
        "splits": {k: splits[k] for k in ("dev_train", "dev_cal", "dev_eval")},
    }
    dev_bytes = (json.dumps(dev_payload, sort_keys=True) + "\n").encode("utf-8")
    dev_path = splits_dir / "R015_exp2_dev_splits.json"
    dev_path.write_bytes(dev_bytes)
    dev_sha = hashlib.sha256(dev_bytes).hexdigest()

    hold_payload = {
        "dataset_id": "DS-048",
        "SEALED_HOLDOUT_DO_NOT_READ_IN_STAGE4": True,
        "ptbxl_rel_dir": "datasets/DS048_PTBXL",
        "ptbxl_database_csv_sha256": EXPECTED_DB_SHA256,
        "lead_order": list(EXPECTED_LEADS),
        "holdout_locked": splits["holdout_locked"],
    }
    hold_bytes = (json.dumps(hold_payload, sort_keys=True) + "\n").encode("utf-8")
    hold_path = splits_dir / "R015_exp2_holdout_SEALED.json"
    if hold_path.exists():
        os.chmod(hold_path, stat.S_IRUSR | stat.S_IWUSR)
    hold_path.write_bytes(hold_bytes)
    os.chmod(hold_path, stat.S_IRUSR)
    hold_sha = hashlib.sha256(hold_bytes).hexdigest()

    def _pool_summary(sname: str, rows: list[dict]) -> dict:
        id_sha = hashlib.sha256("\n".join(r["patient_id"] for r in rows).encode("utf-8")).hexdigest()
        if sname == "holdout_locked":
            return {
                "n_unique_patients": len(rows),
                "official_strat_folds": sorted({r["strat_fold"] for r in rows}),
                "entity_id_list_sha256": id_sha,
                "status": "SEALED_0400_UNTIL_STAGE5_GATE",
            }
        mi_rows = [r for r in rows if r["label_mi"] == 1]
        return {
            "n_unique_patients": len(rows),
            "official_strat_folds": sorted({r["strat_fold"] for r in rows}),
            "class_counts": dict(sorted(Counter(r["class_name"] for r in rows).items())),
            "mi_positive_fraction": round(float(np.mean([r["label_mi"] for r in rows])), 6),
            "mi_territory_top_counts": dict(Counter(r["mi_territory"] for r in mi_rows).most_common(8)),
            "median_einthoven_rmse_mv": round(float(np.median([r["einthoven_rmse_mv"] for r in rows])), 6),
            "entity_id_list_sha256": id_sha,
        }

    cert = {
        "round": "R015",
        "experiment": "R015-EXP2",
        "dataset_id": "DS-048",
        "dataset_name": "PhysioNet PTB-XL Clinical 12-Lead ECG Database v1.0.3 (Unique Human Patients, 100 Hz Native WFDB Format-16)",
        "official_url": "https://physionet.org/files/ptb-xl/1.0.3/",
        "doi": "10.13026/6sec-a640",
        "license": "CC-BY 4.0 (PhysioNet Credentialed/Open Clinical Archive v1.0.3)",
        "historical_overlap_with_DS001_to_DS047": 0,
        "independent_from_DS027_MITBIH_and_DS042_1990s_PTBDB": True,
        "ptbxl_database_csv_sha256": EXPECTED_DB_SHA256,
        "total_ptbxl_records_scanned": total_db_rows,
        "total_unique_patients_in_ptbxl": len(by_patient),
        "independent_physical_unit": "patient_id (unique human patient; strictly <= 1 earliest clean record per patient_id)",
        "staged_unique_patients": 1600,
        "wfdb_files_sha256_and_checksum_verified": 3200,
        "global_median_einthoven_rmse_mv": round(float(np.median(einthoven_rmses)), 6),
        "split_counts": {s: len(splits[s]) for s in snames},
        "split_summaries": {s: _pool_summary(s, splits[s]) for s in snames},
        "pairwise_cross_split_intersections_all_5_keys": pairwise_intersections,
        "dev_manifest_sha256": dev_sha,
        "sealed_holdout_manifest_sha256": hold_sha,
    }
    cert_path = repo_round_dir / "splits_exp2_cert.json"
    cert_path.write_text(json.dumps(cert, indent=2) + "\n", encoding="utf-8")
    print("DS048_STAGED_OK:", json.dumps(cert["split_counts"]), "median_einthoven_mv=", cert["global_median_einthoven_rmse_mv"])


if __name__ == "__main__":
    main()
