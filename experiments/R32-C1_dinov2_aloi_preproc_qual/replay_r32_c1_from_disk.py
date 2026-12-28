#!/usr/bin/env python3
"""Independent S4 CPU Diagnostic Replay for R32-C1.

Strictly independent of run_r32_c1.py (imports zero runner code, runs CPU-only).
Reads ONLY serialized vectors (s2_cls_vectors.npz), s2_per_image.csv, summary JSONs,
and external_open_audit.log from disk; independently recomputes:
- All pairwise cosines in float64 from normalized CLS vectors
- Min, median, 5th percentile (linear), failure counts, and exact discrete qualifications
- All 20,000 paired object-cluster bootstrap CIs (PCG64 seed=3201, linear 2.5th & 97.5th pct)
- Exact finite checks & max_abs_diff <= 1e-12
- Custody open-audit check (0 forbidden or CONFIRM opens)
"""
import csv
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
BOOT_DRAWS = 20000
BOOT_SEED = 3201
TOL = 1e-12


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cos_vec64(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    u64 = np.asarray(u, dtype=np.float64)
    v64 = np.asarray(v, dtype=np.float64)
    assert np.all(np.isfinite(u64)) and np.all(np.isfinite(v64)), "Non-finite CLS vectors!"
    # Verify unit normalization from runner & compute dot product in float64
    un = np.linalg.norm(u64, axis=-1)
    vn = np.linalg.norm(v64, axis=-1)
    assert np.max(np.abs(un - 1.0)) < 1e-5 and np.max(np.abs(vn - 1.0)) < 1e-5, "CLS vectors not unit-normalized"
    return np.sum(u64 * v64, axis=-1)


def summarize_pair(cos_arr: np.ndarray, thresh: float, obj_idx: np.ndarray, boot_idx: np.ndarray):
    assert cos_arr.shape == (64,) and np.all(np.isfinite(cos_arr))
    gap = 1.0 - cos_arr
    # Object-level mean over 4 views per object (16 objects)
    obj_cos = np.array([np.mean(cos_arr[obj_idx == o]) for o in range(16)], dtype=np.float64)
    obj_gap = 1.0 - obj_cos
    b_cos = np.mean(obj_cos[boot_idx], axis=1)
    b_gap = np.mean(obj_gap[boot_idx], axis=1)
    return {
        "min_cos": float(np.min(cos_arr)),
        "p05_cos": float(np.percentile(cos_arr, 5.0, method="linear")),
        "median_cos": float(np.median(cos_arr)),
        "mean_cos": float(np.mean(cos_arr)),
        "mean_cos_ci95_low": float(np.percentile(b_cos, 2.5, method="linear")),
        "mean_cos_ci95_high": float(np.percentile(b_cos, 97.5, method="linear")),
        "mean_gap": float(np.mean(gap)),
        "mean_gap_ci95_low": float(np.percentile(b_gap, 2.5, method="linear")),
        "mean_gap_ci95_high": float(np.percentile(b_gap, 97.5, method="linear")),
        "fail_count": int(np.sum(cos_arr < thresh)),
        "qualified": bool(float(np.min(cos_arr)) >= thresh),
        "threshold": float(thresh),
    }


def main():
    t0 = time.monotonic()
    s2_json_path = os.path.join(EXP_DIR, "s2_factorial_summary.json")
    s3_json_path = os.path.join(EXP_DIR, "s3_throughput_summary.json")
    npz_path = os.path.join(EXP_DIR, "s2_cls_vectors.npz")
    csv_path = os.path.join(EXP_DIR, "s2_per_image.csv")
    open_log_path = os.path.join(EXP_DIR, "external_open_audit.log")

    for req in (s2_json_path, npz_path, csv_path, open_log_path):
        if not os.path.exists(req):
            raise FileNotFoundError(f"Missing required S4 replay artifact: {req}")

    s2_orig = json.load(open(s2_json_path, "r", encoding="utf-8"))
    npz = np.load(npz_path)
    rows = list(csv.DictReader(open(csv_path, "r", encoding="utf-8")))
    assert len(rows) == 64, f"Expected 64 S2 rows, got {len(rows)}"

    # Verify exact ordering: views [2, 20, 38, 56], ranks 0..15 within each view
    expected_pairs = [(v, r) for v in (2, 20, 38, 56) for r in range(16)]
    actual_pairs = [(int(row["view_idx"]), int(row["rank_idx"])) for row in rows]
    assert actual_pairs == expected_pairs, "S2 row ordering mismatch!"
    obj_idx = np.array([int(row["rank_idx"]) for row in rows], dtype=np.int64)

    # Identical PCG64(3201) paired object-cluster bootstrap indices (20000 x 16)
    rng = np.random.default_rng(np.random.PCG64(BOOT_SEED))
    boot_idx = rng.integers(0, 16, size=(BOOT_DRAWS, 16), dtype=np.int32)

    # Recompute all registered pairs from serialized vectors ONLY
    pair_specs = [
        ("clean_A_vs_B", "clean_A", "clean_B", 0.995),
        ("clean_A_vs_C", "clean_A", "clean_C", 0.995),
        ("clean_A_vs_D", "clean_A", "clean_D", 0.995),
        ("clean_B_vs_C", "clean_B", "clean_C", 0.995),
        ("clean_B_vs_D", "clean_B", "clean_D", 0.995),
        ("clean_C_vs_D", "clean_C", "clean_D", 0.995),
        ("clean_A_vs_D_gpu128", "clean_A", "clean_D_gpu128", 0.995),
        ("clean_D_vs_D_gpu128", "clean_D", "clean_D_gpu128", 0.998),
        ("clean_A_vs_C_gpu128", "clean_A", "clean_C_gpu128", 0.995),
        ("clean_C_vs_C_gpu128", "clean_C", "clean_C_gpu128", 0.998),
        ("m1_Af32_vs_Bf32", "m1_A_f32", "m1_B_f32", 0.995),
        ("m1_Af32_vs_C", "m1_A_f32", "m1_C", 0.995),
        ("m1_Af32_vs_D", "m1_A_f32", "m1_D", 0.995),
        ("m1_Apil_vs_Bpil", "m1_A_pil", "m1_B_pil", 0.995),
        ("m1_Apil_vs_C", "m1_A_pil", "m1_C", 0.995),
        ("m1_Apil_vs_D", "m1_A_pil", "m1_D", 0.995),
        ("m1_Af32_vs_Apil", "m1_A_f32", "m1_A_pil", 0.995),
        ("m1_C_vs_D", "m1_C", "m1_D", 0.995),
    ]

    max_diff = 0.0
    discrete_mismatches = []
    recomputed_pairs = {}
    cos_cache = {}
    for name, k1, k2, thr in pair_specs:
        c = cos_vec64(npz[k1], npz[k2])
        cos_cache[name] = c
        # Verify CSV per-image cosines
        csv_col = f"cos_{name}"
        if csv_col in rows[0]:
            csv_vals = np.array([float(r[csv_col]) for r in rows], dtype=np.float64)
            assert np.all(np.isfinite(csv_vals))
            d_csv = float(np.max(np.abs(c - csv_vals)))
            max_diff = max(max_diff, d_csv)

        st = summarize_pair(c, thr, obj_idx, boot_idx)
        recomputed_pairs[name] = st
        orig = s2_orig["pairs"][name]
        for fk in ("min_cos", "p05_cos", "median_cos", "mean_cos", "mean_cos_ci95_low", "mean_cos_ci95_high", "mean_gap", "mean_gap_ci95_low", "mean_gap_ci95_high"):
            v_re, v_or = st[fk], orig[fk]
            assert math.isfinite(v_re) and math.isfinite(v_or), f"Non-finite in {name}.{fk}"
            max_diff = max(max_diff, abs(v_re - v_or))
        if st["fail_count"] != orig["fail_count"] or st["qualified"] != orig["qualified"]:
            discrete_mismatches.append((name, st["fail_count"], orig["fail_count"], st["qualified"], orig["qualified"]))

    # Recompute precision-by-processor interaction contrast: (1 - cos(A,B)) - (1 - cos(C,D))
    for regime_tag, ab_k, cd_k in [("clean", "clean_A_vs_B", "clean_C_vs_D"), ("m1_f32", "m1_Af32_vs_Bf32", "m1_C_vs_D"), ("m1_pil", "m1_Apil_vs_Bpil", "m1_C_vs_D")]:
        inter = (1.0 - cos_cache[ab_k]) - (1.0 - cos_cache[cd_k])
        obj_inter = np.array([np.mean(inter[obj_idx == o]) for o in range(16)], dtype=np.float64)
        b_inter = np.mean(obj_inter[boot_idx], axis=1)
        orig_i = s2_orig["interactions"][regime_tag]
        for fk, val in [
            ("mean", float(np.mean(inter))),
            ("ci95_low", float(np.percentile(b_inter, 2.5, method="linear"))),
            ("ci95_high", float(np.percentile(b_inter, 97.5, method="linear"))),
        ]:
            assert math.isfinite(val) and math.isfinite(orig_i[fk])
            max_diff = max(max_diff, abs(val - orig_i[fk]))

    # Recompute first-8 stratum (view_idx=2, ranks 0..7) exact R28 reproduction check
    first8_ad = float(np.min(cos_cache["clean_A_vs_D"][:8]))
    max_diff = max(max_diff, abs(first8_ad - s2_orig["first8_r28_stratum"]["clean_A_vs_D_min_cos"]))

    # Audit external_open_audit.log for ZERO forbidden or CONFIRM opens
    open_lines = [ln.strip() for ln in open(open_log_path, "r", encoding="utf-8", errors="replace") if ln.strip()]
    blocked_lines = [ln for ln in open_lines if "\tBLOCKED_EACCES\t" in ln]
    confirm_lines = [ln for ln in open_lines if ("CONFIRM" in ln or "confirm" in ln or "aloi_red4_view.tar" in ln or "COIL" in ln or "coil-100" in ln)]
    allowed_calib_opens = sum(1 for ln in open_lines if ("\tALLOWED\t" in ln and "ALOI_CALIB" in ln))

    s3_present = os.path.exists(s3_json_path)
    s3_data = json.load(open(s3_json_path, "r", encoding="utf-8")) if s3_present else None

    replay_pass = (
        max_diff <= TOL
        and len(discrete_mismatches) == 0
        and len(blocked_lines) == 0
        and len(confirm_lines) == 0
    )

    replay_report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "replay_pass": replay_pass,
        "max_abs_diff": max_diff,
        "tolerance": TOL,
        "discrete_mismatches": discrete_mismatches,
        "pairs_checked": len(pair_specs),
        "rows_checked": len(rows),
        "boot_draws": BOOT_DRAWS,
        "boot_seed": BOOT_SEED,
        "open_audit_total_lines": len(open_lines),
        "open_audit_blocked_count": len(blocked_lines),
        "open_audit_forbidden_pattern_count": len(confirm_lines),
        "open_audit_allowed_calib_opens": allowed_calib_opens,
        "s3_present": s3_present,
        "s3_status": s3_data.get("status") if s3_data else None,
        "replay_wall_s": round(time.monotonic() - t0, 4),
    }
    out_path = os.path.join(EXP_DIR, "s4_replay_report.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(replay_report, f, indent=2)

    print(f"=== R32-C1 S4 REPLAY | PASS={replay_pass} | max_abs_diff={max_diff:.3e} | blocked={len(blocked_lines)} | forbidden={len(confirm_lines)} | wall={replay_report['replay_wall_s']}s ===")
    sys.exit(0 if replay_pass else 2)


if __name__ == "__main__":
    main()
