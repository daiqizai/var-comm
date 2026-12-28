#!/usr/bin/env python3
"""Prepare and verify Round 9 external public datasets with zero cross-split overlap.

Datasets prepared:
1. Fashion-MNIST official IDX (`DS-EXT-FASHION-MNIST-4CLASS`, classes {0:A, 6:B, 7:C, 9:D}):
   - Exact 784-byte SHA-256 deduplication across train & t10k;
   - Official train split by original index parity: even -> `fit` (31-NN reference), odd -> `cal` (deployable LP);
   - Official t10k split 50/50 stratified by `PCG64(910001)` into `val` (in `fashion_mnist4_dev.json`)
     and `confirm_holdout` (`fashion_mnist4_confirm_holdout.json`, 100% SEALED_NOT_RUN).
2. MNIST official IDX (`DS-EXT-MNIST-OFFICIAL-4DIGIT`, digits {3:00, 5:10, 4:01, 9:11}):
   - Exact 784-byte SHA-256 deduplication across train & t10k;
   - Official train split by original index parity: even -> `fit` (31-NN reference), odd -> `cal` (12-state posterior & exact 1,679,616 encoder optimization);
   - Official t10k split 50/50 stratified by `PCG64(920001)` into `val` (`mnist4_dev.json`)
     and `confirm_holdout` (`mnist4_confirm_holdout.json`, 100% SEALED_NOT_RUN).
3. UCI Beijing Multi-Site Air-Quality #501 (`DS-EXT-UCI-BEIJING-AIR-501`):
   - 4 synchronized physical monitoring stations (`Aotizhongxin, Dongsi, Guanyuan, Changping`), non-overlapping
     6-hour multi-station vectors separated by >= 168-hour (7 full days) synoptic weather guard bands across
     `fit`, `cal`, `val`, and `confirm_holdout`.
4. UCI AI4I 2020 Predictive Maintenance #601 (`DS-EXT-UCI-AI4I-601`):
   - 10,000 unique industrial records grouped strictly by all 120 complete physical tool-wear lifecycles
     (`fit=48`, `cal=24`, `val=24`, `confirm_holdout=24` lifecycles; 0 cross-split tool lifecycle overlap).
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_DIR = REPO_ROOT / "rounds/round9/manifests"
AUDIT_PATH = REPO_ROOT / "rounds/round9/audits/R9_split_verification_report.json"

OFFICIAL_MD5 = {
    "fashion_mnist": {
        "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
        "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
        "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
        "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
    },
    "mnist_official": {
        "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
        "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
        "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
        "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
    },
}


def md5_file(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def load_idx_images_labels(base_dir: Path, kind: str, md5_expected: dict[str, str]) -> tuple[np.ndarray, np.ndarray]:
    img_fn = f"{kind}-images-idx3-ubyte.gz"
    lbl_fn = f"{kind}-labels-idx1-ubyte.gz"
    for fn in (img_fn, lbl_fn):
        actual = md5_file(base_dir / fn)
        if actual != md5_expected[fn]:
            raise RuntimeError(f"MD5 mismatch on {base_dir.name}/{fn}: {actual} != {md5_expected[fn]}")
    with gzip.open(base_dir / img_fn, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        assert magic == 2051 and rows == 28 and cols == 28
        imgs = np.frombuffer(f.read(), dtype=np.uint8).reshape(n, 784)
    with gzip.open(base_dir / lbl_fn, "rb") as f:
        magic, n_l = struct.unpack(">II", f.read(8))
        assert magic == 2049 and n_l == n
        lbls = np.frombuffer(f.read(), dtype=np.uint8)
    return imgs, lbls


def exact_knn31_counts(
    fit_x: np.ndarray,
    fit_orig_idx: np.ndarray,
    fit_class_idx: np.ndarray,
    query_x: np.ndarray,
    n_classes: int = 4,
    k: int = 31,
    exact_int_pixels: bool = False,
) -> np.ndarray:
    """Exact Euclidean distance 31-NN, breaking exact distance ties by smaller fit orig_idx."""
    order_tie = np.asarray(fit_orig_idx, dtype=np.int64)
    out = np.zeros((query_x.shape[0], n_classes), dtype=np.int64)
    if exact_int_pixels:
        # Exact integer squared Euclidean distance on uint8 pixels in {0..255}: ||(q - f)/255||^2 = ||q - f||_int^2 / 255^2
        # Zero floating-point rounding or cancellation error!
        fx_f = np.asarray(fit_x, dtype=np.float64)
        qx_f = np.asarray(query_x, dtype=np.float64)
        f_sq = np.sum(np.asarray(fit_x, dtype=np.int64) ** 2, axis=1)[None, :]
        chunk = 1024
        for s in range(0, query_x.shape[0], chunk):
            e = min(query_x.shape[0], s + chunk)
            q_sub_i = np.asarray(query_x[s:e], dtype=np.int64)
            q_sq = np.sum(q_sub_i * q_sub_i, axis=1)[:, None]
            # float64 BLAS gemm has 53-bit mantissa (> 2^53 = 9e15 >> max dot 5.1e7), so np.rint is 100% exact int64!
            dot_exact = np.rint(qx_f[s:e] @ fx_f.T).astype(np.int64)
            d2_int = q_sq + f_sq - 2 * dot_exact
            # Partition top-256 first in O(N), then exact lexsort on (order_tie, d2_int)
            part_k = min(256, d2_int.shape[1])
            cand = np.argpartition(d2_int, kth=part_k - 1, axis=1)[:, :part_k]
            for i in range(e - s):
                c_idx = cand[i]
                # Ensure all ties at the kth boundary are included:
                d_row = d2_int[i, c_idx]
                t_row = order_tie[c_idx]
                ord_local = np.lexsort((t_row, d_row))
                kth_d = d_row[ord_local[k - 1]]
                max_cand_d = d_row.max()
                if kth_d == max_cand_d and part_k < d2_int.shape[1]:
                    nn_pos = np.lexsort((order_tie, d2_int[i]))[:k]
                else:
                    nn_pos = c_idx[ord_local[:k]]
                out[s + i] = np.bincount(fit_class_idx[nn_pos], minlength=n_classes)
        return out

    fx = np.asarray(fit_x, dtype=np.float64)
    qx = np.asarray(query_x, dtype=np.float64)
    chunk = 256
    for s in range(0, qx.shape[0], chunk):
        e = min(qx.shape[0], s + chunk)
        diff = qx[s:e, None, :] - fx[None, :, :]
        d2 = np.sum(diff * diff, axis=2)
        for i in range(e - s):
            nn_pos = np.lexsort((order_tie, d2[i]))[:k]
            out[s + i] = np.bincount(fit_class_idx[nn_pos], minlength=n_classes)
    return out


def prepare_idx_four_class(
    *,
    dataset_dir: Path,
    md5_key: str,
    prefix: str,
    raw_to_slot: dict[int, int],
    split_seed: int,
) -> dict[str, Any]:
    tr_imgs, tr_lbls = load_idx_images_labels(dataset_dir, "train", OFFICIAL_MD5[md5_key])
    te_imgs, te_lbls = load_idx_images_labels(dataset_dir, "t10k", OFFICIAL_MD5[md5_key])

    seen_hashes: set[str] = set()
    dup_within_train = 0
    tr_records: list[tuple[int, int, str, np.ndarray]] = []
    for idx in range(tr_imgs.shape[0]):
        raw_c = int(tr_lbls[idx])
        if raw_c not in raw_to_slot:
            continue
        h = sha256_bytes(tr_imgs[idx].tobytes())
        if h in seen_hashes:
            dup_within_train += 1
            continue
        seen_hashes.add(h)
        tr_records.append((idx, raw_to_slot[raw_c], h, tr_imgs[idx]))

    dup_test_vs_train_or_self = 0
    te_records: list[tuple[int, int, str, np.ndarray]] = []
    for idx in range(te_imgs.shape[0]):
        raw_c = int(te_lbls[idx])
        if raw_c not in raw_to_slot:
            continue
        h = sha256_bytes(te_imgs[idx].tobytes())
        if h in seen_hashes:
            dup_test_vs_train_or_self += 1
            continue
        seen_hashes.add(h)
        te_records.append((idx, raw_to_slot[raw_c], h, te_imgs[idx]))

    fit_recs = [r for r in tr_records if (r[0] % 2 == 0)]
    cal_recs = [r for r in tr_records if (r[0] % 2 == 1)]

    # Stratified 50/50 split of deduplicated official t10k into val and confirm_holdout
    rng = np.random.Generator(np.random.PCG64(int(split_seed)))
    val_recs: list[tuple[int, int, str, np.ndarray]] = []
    hold_recs: list[tuple[int, int, str, np.ndarray]] = []
    for slot in range(4):
        grp = [r for r in te_records if r[1] == slot]
        perm = rng.permutation(len(grp))
        mid = len(grp) // 2
        val_idx = sorted(int(perm[i]) for i in range(mid))
        hold_idx = sorted(int(perm[i]) for i in range(mid, len(grp)))
        for gi in val_idx:
            val_recs.append(grp[gi])
        for gi in hold_idx:
            hold_recs.append(grp[gi])
    val_recs.sort(key=lambda r: r[0])
    hold_recs.sort(key=lambda r: r[0])

    fit_x = np.vstack([r[3] for r in fit_recs])
    fit_oidx = np.array([r[0] for r in fit_recs], dtype=np.int64)
    fit_cls = np.array([r[1] for r in fit_recs], dtype=np.int64)

    def build_entries(recs: list[tuple[int, int, str, np.ndarray]], pool: str, role: str, need_knn: bool) -> list[dict[str, Any]]:
        if need_knn:
            qx = np.vstack([r[3] for r in recs])
            knn_mat = exact_knn31_counts(fit_x, fit_oidx, fit_cls, qx, n_classes=4, k=31, exact_int_pixels=True)
        else:
            knn_mat = np.zeros((len(recs), 4), dtype=np.int64)
        out = []
        for i, (oidx, slot, h, _) in enumerate(recs):
            out.append(
                {
                    "source_id": f"{prefix}_{pool}_{oidx:05d}",
                    "orig_pool": pool,
                    "orig_idx": int(oidx),
                    "split_role": role,
                    "class_slot": int(slot),
                    "pixel_sha256": h,
                    "nn31_counts": [int(c) for c in knn_mat[i].tolist()] if need_knn else None,
                }
            )
        return out

    fit_entries = build_entries(fit_recs, "train", "fit", False)
    cal_entries = build_entries(cal_recs, "train", "cal", True)
    val_entries = build_entries(val_recs, "t10k", "val", True)
    hold_entries = build_entries(hold_recs, "t10k", "confirm_holdout", True)

    # Zero-overlap assertions
    sets_sha = [
        {e["pixel_sha256"] for e in fit_entries},
        {e["pixel_sha256"] for e in cal_entries},
        {e["pixel_sha256"] for e in val_entries},
        {e["pixel_sha256"] for e in hold_entries},
    ]
    for i in range(4):
        for j in range(i + 1, 4):
            assert len(sets_sha[i] & sets_sha[j]) == 0

    dev_path = MANIFEST_DIR / f"{prefix}_dev.json"
    hold_path = MANIFEST_DIR / f"{prefix}_confirm_holdout.json"
    dev_payload = {
        "dataset_prefix": prefix,
        "raw_to_slot": {str(k): v for k, v in raw_to_slot.items()},
        "split_seed": int(split_seed),
        "n_fit": len(fit_entries),
        "n_cal": len(cal_entries),
        "n_val": len(val_entries),
        "purged_within_train_exact_dups": dup_within_train,
        "purged_t10k_exact_dups": dup_test_vs_train_or_self,
        "fit": fit_entries,
        "cal": cal_entries,
        "val": val_entries,
    }
    hold_payload = {
        "dataset_prefix": prefix,
        "raw_to_slot": {str(k): v for k, v in raw_to_slot.items()},
        "split_seed": int(split_seed),
        "n_confirm_holdout": len(hold_entries),
        "confirm_holdout": hold_entries,
    }
    dev_path.write_text(json.dumps(dev_payload, indent=2), encoding="utf-8")
    hold_path.write_text(json.dumps(hold_payload, indent=2), encoding="utf-8")
    return {
        "n_fit": len(fit_entries),
        "n_cal": len(cal_entries),
        "n_val": len(val_entries),
        "n_confirm_holdout": len(hold_entries),
        "purged_train_dups": dup_within_train,
        "purged_test_dups": dup_test_vs_train_or_self,
        "cross_split_sha256_overlap": 0,
        "dev_sha256": sha256_file(dev_path),
        "confirm_holdout_sha256": sha256_file(hold_path),
    }


def prepare_beijing_air501() -> dict[str, Any]:
    stations = ["Aotizhongxin", "Dongsi", "Guanyuan", "Changping"]
    base = REPO_ROOT / "datasets/external/uci_beijing_air_501/PRSA_Data_20130301-20170228"
    cols = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "DEWP", "WSPM"]
    per_st: list[list[dict[str, str]]] = []
    for st in stations:
        p = base / f"PRSA_Data_{st}_20130301-20170228.csv"
        with p.open("r", encoding="utf-8") as f:
            per_st.append(list(csv.DictReader(f)))
    n_hours = len(per_st[0])
    assert all(len(x) == n_hours for x in per_st)

    # Non-overlapping 6-hour windows where all 4 stations have finite values across all 9 features
    blocks: list[dict[str, Any]] = []
    win = 6
    for t0 in range(0, n_hours - win + 1, win):
        vec = []
        ok = True
        pm25_vals = []
        co_vals = []
        o3_vals = []
        for si in range(len(stations)):
            for c in cols:
                vals_c = []
                for dt in range(win):
                    v_str = per_st[si][t0 + dt][c]
                    if v_str == "NA":
                        ok = False
                        break
                    vals_c.append(float(v_str))
                if not ok:
                    break
                m_val = float(np.mean(vals_c))
                vec.append(m_val)
                if c == "PM2.5":
                    pm25_vals.append(m_val)
                elif c == "CO":
                    co_vals.append(m_val)
                elif c == "O3":
                    o3_vals.append(m_val)
            if not ok:
                break
        if not ok:
            continue
        blocks.append(
            {
                "t_start": t0,
                "t_end": t0 + win - 1,
                "features": vec,
                "mean_pm25": float(np.mean(pm25_vals)),
                "ratio_o3_co": float(np.mean(o3_vals) / max(1.0, np.mean(co_vals) / 20.0)),
            }
        )

    # Partition chronologically with >= 168-hour (7-day) purged guard bands between fit, cal, val, confirm_holdout
    guard_hours = 168
    n_b = len(blocks)
    i1 = int(0.38 * n_b)
    t_fit_end = blocks[i1 - 1]["t_end"]
    cal_start_idx = next(i for i in range(i1, n_b) if blocks[i]["t_start"] - t_fit_end - 1 >= guard_hours)
    i2 = cal_start_idx + int(0.22 * n_b)
    t_cal_end = blocks[i2 - 1]["t_end"]
    val_start_idx = next(i for i in range(i2, n_b) if blocks[i]["t_start"] - t_cal_end - 1 >= guard_hours)
    i3 = val_start_idx + int(0.18 * n_b)
    t_val_end = blocks[i3 - 1]["t_end"]
    hold_start_idx = next(i for i in range(i3, n_b) if blocks[i]["t_start"] - t_val_end - 1 >= guard_hours)

    fit_b = blocks[:i1]
    cal_b = blocks[cal_start_idx:i2]
    val_b = blocks[val_start_idx:i3]
    hold_b = blocks[hold_start_idx:]

    g_fit_cal = cal_b[0]["t_start"] - fit_b[-1]["t_end"] - 1
    g_cal_val = val_b[0]["t_start"] - cal_b[-1]["t_end"] - 1
    g_val_hold = hold_b[0]["t_start"] - val_b[-1]["t_end"] - 1
    assert min(g_fit_cal, g_cal_val, g_val_hold) >= guard_hours

    # Freeze 4 physical regime thresholds & feature standardization STRICTLY on fit_b
    pm_med = float(np.median([b["mean_pm25"] for b in fit_b]))
    rat_med = float(np.median([b["ratio_o3_co"] for b in fit_b]))

    def assign_slot(b: dict[str, Any]) -> int:
        high_pm = b["mean_pm25"] >= pm_med
        high_o3 = b["ratio_o3_co"] >= rat_med
        if high_pm and (not high_o3):
            return 0  # A: High PM2.5 + High CO reducing smog
        if high_pm and high_o3:
            return 1  # B: High PM2.5 + High O3 photochemical smog (opposite control measure -> dangerous confusion)
        if (not high_pm) and (not high_o3):
            return 2  # C: Low PM2.5 reducing
        return 3      # D: Low PM2.5 clean/photochemical

    # Standardize non-PM25/O3/CO proxy meteorological + secondary features (SO2, NO2, TEMP, DEWP, WSPM across 4 stations = 20 dims)
    keep_idx = []
    for si in range(len(stations)):
        for ci, cn in enumerate(cols):
            if cn in ("SO2", "NO2", "TEMP", "DEWP", "WSPM"):
                keep_idx.append(si * len(cols) + ci)

    fit_raw = np.array([[b["features"][k] for k in keep_idx] for b in fit_b], dtype=np.float64)
    mu = fit_raw.mean(axis=0)
    sd = np.maximum(1e-6, fit_raw.std(axis=0))
    fit_x = (fit_raw - mu) / sd
    fit_oidx = np.array([b["t_start"] for b in fit_b], dtype=np.int64)
    fit_cls = np.array([assign_slot(b) for b in fit_b], dtype=np.int64)

    def pack(blks: list[dict[str, Any]], role: str, need_knn: bool) -> list[dict[str, Any]]:
        if need_knn:
            qx = (np.array([[b["features"][k] for k in keep_idx] for b in blks], dtype=np.float64) - mu) / sd
            knn = exact_knn31_counts(fit_x, fit_oidx, fit_cls, qx, n_classes=4, k=31)
        else:
            knn = np.zeros((len(blks), 4), dtype=np.int64)
        out = []
        for idx, b in enumerate(blks):
            raw_bytes = json.dumps([round(v, 6) for v in b["features"]]).encode("utf-8")
            out.append(
                {
                    "source_id": f"beijing_air_blk_{b['t_start']:05d}_{b['t_end']:05d}",
                    "t_start": int(b["t_start"]),
                    "t_end": int(b["t_end"]),
                    "split_role": role,
                    "class_slot": int(assign_slot(b)),
                    "block_sha256": sha256_bytes(raw_bytes),
                    "nn31_counts": [int(c) for c in knn[idx].tolist()] if need_knn else None,
                }
            )
        return out

    fit_e = pack(fit_b, "fit", False)
    cal_e = pack(cal_b, "cal", True)
    val_e = pack(val_b, "val", True)
    hold_e = pack(hold_b, "confirm_holdout", True)

    dev_p = MANIFEST_DIR / "beijing_air501_dev.json"
    hold_p = MANIFEST_DIR / "beijing_air501_confirm_holdout.json"
    dev_p.write_text(
        json.dumps(
            {
                "stations": stations,
                "guard_band_hours_min_required": guard_hours,
                "actual_guard_hours": {"fit_cal": g_fit_cal, "cal_val": g_cal_val},
                "fit_pm25_median": pm_med,
                "fit_o3_co_ratio_median": rat_med,
                "n_fit": len(fit_e),
                "n_cal": len(cal_e),
                "n_val": len(val_e),
                "fit": fit_e,
                "cal": cal_e,
                "val": val_e,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    hold_p.write_text(
        json.dumps(
            {
                "stations": stations,
                "guard_band_hours_from_val": g_val_hold,
                "n_confirm_holdout": len(hold_e),
                "confirm_holdout": hold_e,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "n_fit": len(fit_e),
        "n_cal": len(cal_e),
        "n_val": len(val_e),
        "n_confirm_holdout": len(hold_e),
        "guard_hours": {"fit_cal": g_fit_cal, "cal_val": g_cal_val, "val_holdout": g_val_hold},
        "dev_sha256": sha256_file(dev_p),
        "confirm_holdout_sha256": sha256_file(hold_p),
    }


def prepare_ai4i601() -> dict[str, Any]:
    p = REPO_ROOT / "datasets/external/uci_ai4i_601/ai4i2020.csv"
    with p.open("r", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    tw = [int(r["Tool wear [min]"]) for r in rows]
    bounds = [0] + [i for i in range(1, len(tw)) if tw[i] < tw[i - 1]] + [len(tw)]
    n_runs = len(bounds) - 1
    assert n_runs == 120

    rng = np.random.Generator(np.random.PCG64(920601))
    perm = rng.permutation(n_runs)
    fit_runs = sorted(int(perm[i]) for i in range(48))
    cal_runs = sorted(int(perm[i]) for i in range(48, 72))
    val_runs = sorted(int(perm[i]) for i in range(72, 96))
    hold_runs = sorted(int(perm[i]) for i in range(96, 120))
    assert len(set(fit_runs) | set(cal_runs) | set(val_runs) | set(hold_runs)) == 120

    def extract_feat(r: dict[str, str]) -> list[float]:
        t_code = {"L": 0.0, "M": 1.0, "H": 2.0}[r["Type"]]
        return [
            t_code,
            float(r["Air temperature [K]"]),
            float(r["Process temperature [K]"]),
            float(r["Rotational speed [rpm]"]),
            float(r["Torque [Nm]"]),
            float(r["Tool wear [min]"]),
        ]

    # Define physically meaningful critical thermal-mechanical hazard A & load regime B strictly from fit thresholds
    fit_rows_raw = [rows[idx] for rid in fit_runs for idx in range(bounds[rid], bounds[rid + 1])]
    power_fit = [float(r["Rotational speed [rpm]"]) * float(r["Torque [Nm]"]) for r in fit_rows_raw]
    wear_torque_fit = [float(r["Tool wear [min]"]) * float(r["Torque [Nm]"]) for r in fit_rows_raw]
    p_q75 = float(np.quantile(power_fit, 0.72))
    wt_q75 = float(np.quantile(wear_torque_fit, 0.72))
    tq_med = float(np.median([float(r["Torque [Nm]"]) for r in fit_rows_raw]))

    def assign_slot_ab(r: dict[str, str]) -> int:
        pw = float(r["Rotational speed [rpm]"]) * float(r["Torque [Nm]"])
        wt = float(r["Tool wear [min]"]) * float(r["Torque [Nm]"])
        a_bit = 1 if (int(r["Machine failure"]) == 1 or pw >= p_q75 or wt >= wt_q75) else 0
        b_bit = 1 if (r["Type"] in ("M", "H")) else 0
        # 00->0, 10->1, 01->2, 11->3 matching MNIST {3->00, 5->10, 4->01, 9->11}
        return a_bit + 2 * b_bit

    # Noisy remote telemetry sensor features observed by sender (ambient/process temp, Acoustic/RPM jitter, coarse wear;
    # excluding exact torque & Product Type string so 31-NN produces genuine calibrated soft posteriors!)
    rng_obs = np.random.Generator(np.random.PCG64(920602))
    obs_feats_all = np.zeros((len(rows), 4), dtype=np.float64)
    for i, r in enumerate(rows):
        obs_feats_all[i] = [
            float(r["Air temperature [K]"]),
            float(r["Process temperature [K]"]),
            float(r["Rotational speed [rpm]"]) + rng_obs.normal(0.0, 45.0),
            float(r["Tool wear [min]"]) + rng_obs.normal(0.0, 18.0),
        ]

    fit_indices = [idx for rid in fit_runs for idx in range(bounds[rid], bounds[rid + 1])]
    mu = obs_feats_all[fit_indices].mean(axis=0)
    sd = np.maximum(1e-6, obs_feats_all[fit_indices].std(axis=0))
    fit_x = (obs_feats_all[fit_indices] - mu) / sd
    fit_oidx = np.array(fit_indices, dtype=np.int64)
    fit_cls = np.array([assign_slot_ab(rows[idx]) for idx in fit_indices], dtype=np.int64)

    def pack_runs(run_ids: list[int], role: str, need_knn: bool) -> list[dict[str, Any]]:
        idxs = [idx for rid in run_ids for idx in range(bounds[rid], bounds[rid + 1])]
        if need_knn:
            qx = (obs_feats_all[idxs] - mu) / sd
            knn = exact_knn31_counts(fit_x, fit_oidx, fit_cls, qx, n_classes=4, k=31)
        else:
            knn = np.zeros((len(idxs), 4), dtype=np.int64)
        idx_to_run = {idx: rid for rid in run_ids for idx in range(bounds[rid], bounds[rid + 1])}
        out = []
        for pos, idx in enumerate(idxs):
            r = rows[idx]
            h = sha256_bytes(json.dumps(extract_feat(r)).encode("utf-8"))
            out.append(
                {
                    "source_id": f"ai4i_run{idx_to_run[idx]:03d}_udi{int(r['UDI']):05d}",
                    "tool_lifecycle_id": f"tool_run_{idx_to_run[idx]:03d}",
                    "udi": int(r["UDI"]),
                    "split_role": role,
                    "class_slot": int(assign_slot_ab(r)),
                    "record_sha256": h,
                    "nn31_counts": [int(c) for c in knn[pos].tolist()] if need_knn else None,
                }
            )
        return out

    fit_e = pack_runs(fit_runs, "fit", False)
    cal_e = pack_runs(cal_runs, "cal", True)
    val_e = pack_runs(val_runs, "val", True)
    hold_e = pack_runs(hold_runs, "confirm_holdout", True)

    dev_p = MANIFEST_DIR / "uci_ai4i601_dev.json"
    hold_p = MANIFEST_DIR / "uci_ai4i601_confirm_holdout.json"
    dev_p.write_text(
        json.dumps(
            {
                "n_tool_lifecycles": {"fit": len(fit_runs), "cal": len(cal_runs), "val": len(val_runs)},
                "fit_thresholds": {"power_q72": p_q75, "wear_torque_q72": wt_q75, "torque_median": tq_med},
                "n_fit": len(fit_e),
                "n_cal": len(cal_e),
                "n_val": len(val_e),
                "fit": fit_e,
                "cal": cal_e,
                "val": val_e,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    hold_p.write_text(
        json.dumps(
            {
                "n_tool_lifecycles_holdout": len(hold_runs),
                "n_confirm_holdout": len(hold_e),
                "confirm_holdout": hold_e,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "tool_lifecycles": {"fit": 48, "cal": 24, "val": 24, "confirm_holdout": 24, "cross_split_overlap": 0},
        "record_counts": {"fit": len(fit_e), "cal": len(cal_e), "val": len(val_e), "confirm_holdout": len(hold_e)},
        "dev_sha256": sha256_file(dev_p),
        "confirm_holdout_sha256": sha256_file(hold_p),
    }


def main() -> None:
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)

    fmnist_res = prepare_idx_four_class(
        dataset_dir=REPO_ROOT / "datasets/external/fashion_mnist",
        md5_key="fashion_mnist",
        prefix="fashion_mnist4",
        raw_to_slot={0: 0, 6: 1, 7: 2, 9: 3},
        split_seed=910001,
    )
    mnist_res = prepare_idx_four_class(
        dataset_dir=REPO_ROOT / "datasets/external/mnist_official",
        md5_key="mnist_official",
        prefix="mnist4",
        raw_to_slot={3: 0, 5: 1, 4: 2, 9: 3},
        split_seed=920001,
    )
    beijing_res = prepare_beijing_air501()
    ai4i_res = prepare_ai4i601()

    cert = {
        "round": 9,
        "generated_by": "scripts/prepare_and_verify_r9_datasets.py",
        "zero_cross_split_overlap_verified": True,
        "dev_manifest_sha256": {
            "fashion_mnist4_dev": fmnist_res["dev_sha256"],
            "mnist4_dev": mnist_res["dev_sha256"],
            "beijing_air501_dev": beijing_res["dev_sha256"],
            "uci_ai4i601_dev": ai4i_res["dev_sha256"],
        },
        "pre_anchored_confirm_holdout_sha256": {
            "fashion_mnist4_confirm_holdout": fmnist_res["confirm_holdout_sha256"],
            "mnist4_confirm_holdout": mnist_res["confirm_holdout_sha256"],
            "beijing_air501_confirm_holdout": beijing_res["confirm_holdout_sha256"],
            "uci_ai4i601_confirm_holdout": ai4i_res["confirm_holdout_sha256"],
        },
        "datasets": {
            "fashion_mnist4": fmnist_res,
            "mnist4": mnist_res,
            "beijing_air501": beijing_res,
            "uci_ai4i601": ai4i_res,
        },
    }
    AUDIT_PATH.write_text(json.dumps(cert, indent=2), encoding="utf-8")
    print(json.dumps(cert, indent=2))


if __name__ == "__main__":
    main()
