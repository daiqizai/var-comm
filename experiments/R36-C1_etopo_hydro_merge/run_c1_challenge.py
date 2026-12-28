#!/usr/bin/env python3
"""R36-C1 Full Real-Data Challenge on NOAA ETOPO 2022 (4,096 / 8,192 bits + Exact z'=c Knockout).

Implements ALL binding clauses C1.1–C1.8 and C1-01..C1-14:
- Exact 4-neighbor minimax hydrology with V(S, h) == A(S, h) + D(S, h) verified on EVERY query (C1-05).
- 128 paired primary queries per DEV tile (32 each for |S| in {1, 4, 16, 32}; h ~ U[q_0.10, q_0.95]),
  PLUS separate near-saddle stratum (h_merge +/- 0.5 m) (C1-04).
- Exact fixed-length 512-byte (4,096-bit) and 1,024-byte (8,192-bit) serialized competitors:
  C1-PROP, C1-COMP-FIXED (exact 4,081/8,048b core + 15b grid), C1-COMP-EVENT (BINDING C1.7),
  C1-COMP-ADAPT, C1-DEM-DCT, C1-DEM-HAAR, and C1-ACT-ONLY (sees ONLY c_x!).
- Independent separate-process decoder verification via decode_verify_c1.py (BINDING G3, G06).
- Exact knockout terrain z'_x = c_x verifying EXACT 0.0 difference across ALL 64 x |X| minimax
  distances, preserving IDENTICAL queries (S, h) and original denominators W_g (C1-09, C1-10)!
- 10,000 paired tile-cluster bootstrap replicates (G04, G08) + secondary all-positive & geographic-block
  sensitivity analyses!
"""
import argparse
import csv
import datetime
import hashlib
import json
import math
import multiprocessing as mp
import os
import subprocess
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import codecs_c1 as c1
from decode_verify_c1 import decode_and_query

CODECS_C1 = [
    "C1-PROP",
    "C1-COMP-FIXED",
    "C1-COMP-EVENT",
    "C1-COMP-ADAPT",
    "C1-DEM-DCT",
    "C1-DEM-HAAR",
    "C1-ACT-ONLY",
]
ENVELOPE_B = ["C1-COMP-FIXED", "C1-COMP-EVENT", "C1-COMP-ADAPT", "C1-DEM-DCT", "C1-DEM-HAAR"]
BUDGETS = [4096, 8192]


def seed_u64(s: str) -> int:
    return int.from_bytes(hashlib.sha256(s.encode("utf-8")).digest()[:8], "little")


def encode_codec_c1(cname: str, truth: dict, z: np.ndarray, active_mask: np.ndarray, truth_ko: dict, z_ko: np.ndarray, budget: int) -> bytes:
    if cname == "C1-PROP":
        return c1.encode_prop_subsurface(truth, z, active_mask, budget)
    if cname == "C1-COMP-FIXED":
        return c1.encode_comp_fixed(truth, z, active_mask, budget)
    if cname == "C1-COMP-EVENT":
        return c1.encode_comp_event(truth, z, active_mask, budget)
    if cname == "C1-COMP-ADAPT":
        return c1.encode_comp_adapt(truth, z, active_mask, budget)
    if cname == "C1-DEM-DCT":
        return c1.encode_dem_dct(z, budget)
    if cname == "C1-DEM-HAAR":
        return c1.encode_dem_haar(z, budget)
    if cname == "C1-ACT-ONLY":
        # Strictly sees ONLY c_x (z_ko, truth_ko) — NEVER sees z_x or D! (BINDING C1.4)
        return c1.encode_prop_subsurface(truth_ko, z_ko, active_mask, budget)
    raise ValueError(cname)


def eval_tile_worker(task):
    ti, tid, z, active_mask, area_km2, lat_c, lon_c, all_pos, query_salt, dump_for_verify = task

    # 1. Exact original hydrology + exact knockout hydrology (z'_x = c_x)
    truth = c1.compute_full_hydro_truth(z, active_mask, area_km2)
    z_ko = np.where(active_mask, truth["c_x"], z)
    truth_ko = c1.compute_full_hydro_truth(z_ko, active_mask, area_km2)

    # Verify EXACT 64 x |X| minimax distance invariance d'(i, x) == d(i, x) (BINDING C1.2, C1-09)!
    # Since d(i, x) = max(c_x, D_term[i, s_x]), check exact equality across ALL 64 x |X| pairs!
    act_flat = active_mask.ravel()
    c_orig = truth["c_x"].ravel()[act_flat]
    s_orig = truth["s_x"].ravel()[act_flat]
    c_ko = truth_ko["c_x"].ravel()[act_flat]
    s_ko = truth_ko["s_x"].ravel()[act_flat]
    d_orig_64 = np.maximum(c_orig[None, :], truth["D_term"][:, s_orig])
    d_ko_64 = np.maximum(c_ko[None, :], truth_ko["D_term"][:, s_ko])
    max_ko_dist_diff = float(np.max(np.abs(d_orig_64 - d_ko_64)))
    assert max_ko_dist_diff == 0.0, f"Knockout distance invariance violated on {tid}: {max_ko_dist_diff}"

    # Also verify exact match against direct BFS flood-fill on 4 spot queries!
    z_act = z[active_mask]
    q10 = float(np.quantile(z_act, 0.10, method="linear"))
    q95 = float(np.quantile(z_act, 0.95, method="linear"))

    # 2. Generate 128 frozen primary queries (32 each for |S| in {1, 4, 16, 32}, C1-04)
    rng = np.random.default_rng(seed_u64(f"{query_salt}|{tid}"))
    queries = []
    for k_sz in (1, 4, 16, 32):
        for _ in range(32):
            S = sorted(rng.choice(c1.N_INLETS, size=k_sz, replace=False).tolist())
            h = float(rng.uniform(q10, q95))
            queries.append((S, h))
    assert len(queries) == 128

    # Ground-truth V, A, D on original and V', A', D' on knockout (IDENTICAL queries, C1-10!)
    V_true = np.empty(128, dtype=np.float64)
    A_true = np.empty(128, dtype=np.float64)
    D_true = np.empty(128, dtype=np.float64)
    V_ko = np.empty(128, dtype=np.float64)
    max_vad_err = 0.0
    max_ko_d_err = 0.0
    for qi, (S, h) in enumerate(queries):
        v, a, d = c1.eval_exact_query(truth, S, h)
        vk, ak, dk = c1.eval_exact_query(truth_ko, S, h)
        max_vad_err = max(max_vad_err, abs(v - (a + d)))
        max_ko_d_err = max(max_ko_d_err, abs(dk), abs(vk - a))
        V_true[qi] = v
        A_true[qi] = a
        D_true[qi] = d
        V_ko[qi] = vk
        if qi < 4:
            v_bfs = c1.eval_exact_query_direct_dijkstra(z, active_mask, area_km2, S, h)
            assert abs(v - v_bfs) <= 1e-6 * max(1.0, v), f"BFS mismatch on {tid}: {v} vs {v_bfs}"

    assert max_ko_d_err <= 1e-6 * max(1.0, float(V_true.max()))

    # Separate near-saddle stress stratum (h_merge +/- 0.5 m on distinct finite merge levels, C1.5)
    distinct_merges = sorted(set(round(float(w), 4) for _, _, w in truth["mst_edges"] if q10 <= w <= q95))
    rng_sad = np.random.default_rng(seed_u64(f"{query_salt}|near_saddle|{tid}"))
    saddle_queries = []
    if distinct_merges:
        picks = distinct_merges[:16] if len(distinct_merges) <= 16 else sorted(
            rng_sad.choice(distinct_merges, size=16, replace=False).tolist()
        )
        for hm in picks:
            S = sorted(rng_sad.choice(c1.N_INLETS, size=4, replace=False).tolist())
            saddle_queries.append((S, hm - 0.5))
            saddle_queries.append((S, hm + 0.5))
    V_sad = np.array([c1.eval_exact_query(truth, S, h)[0] for S, h in saddle_queries], dtype=np.float64) if saddle_queries else np.zeros(0)

    W_g = float(V_true.sum())
    D_g = float(D_true.sum())
    H_g = (D_g / W_g) if W_g > 0.0 else 0.0
    tot_a = truth["total_active_area"]

    # 3. Encode & decode ALL 7 codecs on ORIGINAL and KNOCKOUT at BOTH 4,096 and 8,192 bits!
    orig_nmae = {}
    ko_nmae = {}
    saddle_nmae = {}
    dumped_packets = []

    for B in BUDGETS:
        orig_nmae[B] = {}
        ko_nmae[B] = {}
        saddle_nmae[B] = {}
        for cname in CODECS_C1:
            # Original terrain
            fr_o = encode_codec_c1(cname, truth, z, active_mask, truth_ko, z_ko, B)
            assert len(fr_o) == B // 8
            preds_o = decode_and_query(cname, fr_o, area_km2, tot_a, queries)
            abs_err_o = float(np.sum(np.abs(np.array(preds_o) - V_true)))
            orig_nmae[B][cname] = (abs_err_o / W_g) if W_g > 0.0 else abs_err_o

            if saddle_queries and float(V_sad.sum()) > 0.0:
                preds_sad = decode_and_query(cname, fr_o, area_km2, tot_a, saddle_queries)
                saddle_nmae[B][cname] = float(np.sum(np.abs(np.array(preds_sad) - V_sad)) / float(V_sad.sum()))
            else:
                saddle_nmae[B][cname] = float("nan")

            # Knockout terrain z'_x = c_x (independent re-encoding, IDENTICAL queries, ORIGINAL W_g denominator!)
            fr_k = encode_codec_c1(cname, truth_ko, z_ko, active_mask, truth_ko, z_ko, B)
            assert len(fr_k) == B // 8
            preds_k = decode_and_query(cname, fr_k, area_km2, tot_a, queries)
            abs_err_k = float(np.sum(np.abs(np.array(preds_k) - V_ko)))
            ko_nmae[B][cname] = (abs_err_k / W_g) if W_g > 0.0 else abs_err_k

            if dump_for_verify:
                dumped_packets.append({
                    "tile_id": tid,
                    "budget_bits": B,
                    "codec": cname,
                    "frame_hex": fr_o.hex(),
                    "row_areas_km2": area_km2[:, 0].tolist(),
                    "total_active_area": tot_a,
                    "queries": [{"S": S, "h": h} for S, h in queries[:16]],
                    "expected_preds": preds_o[:16],
                })

    return {
        "ti": ti,
        "tile_id": tid,
        "lat_center": float(lat_c),
        "lon_center": float(lon_c),
        "all_positive": bool(all_pos),
        "W_g": W_g,
        "D_g": D_g,
        "H_g": H_g,
        "max_vad_err": max_vad_err,
        "max_ko_dist_diff": max_ko_dist_diff,
        "orig_nmae": orig_nmae,
        "ko_nmae": ko_nmae,
        "saddle_nmae": saddle_nmae,
        "dumped_packets": dumped_packets,
    }


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--prereg", required=True)
    ap.add_argument("--private-in-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    with open(args.prereg, "r") as f:
        cfg = json.load(f)
    npz = np.load(os.path.join(args.private_in_dir, "dev_tiles.npz"), allow_pickle=False)
    Z = npz["z"]
    M = npz["active_mask"]
    A = npz["area_km2"]
    TIDS = npz["tile_ids"].tolist()
    LATS = npz["lat_center"]
    LONS = npz["lon_center"]
    ALLP = npz["all_positive"]
    n_tiles = len(TIDS)

    os.makedirs(args.out_dir, exist_ok=True)
    q_salt = cfg["physics_and_workload"]["query_seed_salt"]
    tasks = [
        (i, TIDS[i], Z[i], M[i], A[i], LATS[i], LONS[i], ALLP[i], q_salt, i < 10)
        for i in range(n_tiles)
    ]
    print(f"[R36-C1] Evaluating {n_tiles} buffered DEV tiles x 2 budgets x {len(CODECS_C1)} codecs + z'=c knockout...", flush=True)
    with mp.Pool(processes=min(args.workers, 16)) as pool:
        tile_res = pool.map(eval_tile_worker, tasks)
    tile_res.sort(key=lambda r: r["ti"])

    # Separate-process independent decoder verification (BINDING G3, G06)
    all_pkts = []
    for r in tile_res:
        all_pkts.extend(r["dumped_packets"])
    tmp_pkt = os.path.join(args.private_in_dir, "c1_verify_packets.json")
    ver_out = os.path.join(args.out_dir, "independent_decoder_verify.json")
    with open(tmp_pkt, "w") as f:
        json.dump(all_pkts, f)
    dec_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "decode_verify_c1.py")
    subprocess.run([sys.executable, dec_script, "--packets-json", tmp_pkt, "--out-json", ver_out], check=True)
    with open(ver_out, "r") as f:
        dec_verify = json.load(f)
    assert dec_verify["status"] == "PASS" and dec_verify["mismatches"] == 0

    # Filter informative tiles (W_g > 0) identically across all codecs (C1.8)
    wet_res = [r for r in tile_res if r["W_g"] > 0.0]
    dry_res = [r for r in tile_res if r["W_g"] <= 0.0]
    n_wet = len(wet_res)
    assert n_wet >= int(cfg["spatial_sampling_and_eligibility"]["min_informative_dev_tiles"])

    W_arr = np.array([r["W_g"] for r in wet_res], dtype=np.float64)
    D_arr = np.array([r["D_g"] for r in wet_res], dtype=np.float64)
    H_arr = np.array([r["H_g"] for r in wet_res], dtype=np.float64)
    mean_H = float(H_arr.mean())
    pooled_H = float(D_arr.sum() / W_arr.sum())

    # Paired 10,000-replicate tile-cluster bootstrap (G04, C1.8)
    n_boot = int(cfg["bootstrap"]["n_replicates"])
    lcb_idx = int(cfg["bootstrap"]["lcb_one_based_index"])
    rng_b = np.random.default_rng(seed_u64(cfg["bootstrap"]["seed_salt"]))
    b_idx = rng_b.integers(0, n_wet, size=(n_boot, n_wet))

    budget_summary = {}
    for B in BUDGETS:
        # Matrix (n_wet, n_codecs)
        E_orig = np.array([[r["orig_nmae"][B][c] for c in CODECS_C1] for r in wet_res], dtype=np.float64)
        E_ko = np.array([[r["ko_nmae"][B][c] for c in CODECS_C1] for r in wet_res], dtype=np.float64)
        E_sad = np.array([[r["saddle_nmae"][B][c] for c in CODECS_C1] for r in wet_res], dtype=np.float64)

        means_orig = {c: float(E_orig[:, ci].mean()) for ci, c in enumerate(CODECS_C1)}
        means_ko = {c: float(E_ko[:, ci].mean()) for ci, c in enumerate(CODECS_C1)}
        means_sad = {c: float(np.nanmean(E_sad[:, ci])) for ci, c in enumerate(CODECS_C1)}

        prop_ci = CODECS_C1.index("C1-PROP")
        act_ci = CODECS_C1.index("C1-ACT-ONLY")
        env_cis = [CODECS_C1.index(c) for c in ENVELOPE_B]

        best_env_c = min(ENVELOPE_B, key=lambda c: means_orig[c])
        best_env_ci = CODECS_C1.index(best_env_c)
        P_B = means_orig["C1-PROP"]
        C_B = means_orig[best_env_c]
        G_B = 1.0 - (P_B / C_B) if C_B > 0.0 else 0.0

        # Bootstrap G_B recomputing competitive envelope min_{m in B} mean_g E_{m,g} inside each replicate!
        boot_means = E_orig[b_idx].mean(axis=1)  # (n_boot, n_codecs)
        boot_P = boot_means[:, prop_ci]
        boot_C = boot_means[:, env_cis].min(axis=1)
        boot_G = np.sort(1.0 - boot_P / np.maximum(boot_C, 1e-12))
        lcb_G = float(boot_G[lcb_idx - 1])

        # Knockout paired mechanism test (fixed original winning baseline m_B^* & original W_g, BINDING C1.8)
        I_B = means_orig[best_env_c] - means_orig["C1-PROP"]
        I_B_ko = means_ko[best_env_c] - means_ko["C1-PROP"]
        ko_removal_frac = (1.0 - max(0.0, I_B_ko) / I_B) if I_B > 0.0 else None

        # Also knockout vs activation-only ablation
        I_act = means_orig["C1-ACT-ONLY"] - means_orig["C1-PROP"]
        I_act_ko = means_ko["C1-ACT-ONLY"] - means_ko["C1-PROP"]

        # Secondary all-positive-tiles stratum (C1.4)
        ap_mask = np.array([r["all_positive"] for r in wet_res], dtype=bool)
        ap_means = {c: float(E_orig[ap_mask, ci].mean()) for ci, c in enumerate(CODECS_C1)} if ap_mask.any() else {}

        budget_summary[str(B)] = {
            "mean_nmae_orig": means_orig,
            "mean_nmae_knockout": means_ko,
            "mean_nmae_near_saddle": means_sad,
            "mean_nmae_all_positive_stratum": ap_means,
            "best_envelope_baseline": best_env_c,
            "P_B": P_B,
            "C_B": C_B,
            "relative_gain_G_B": G_B,
            "relative_gain_95_lcb": lcb_G,
            "I_B_vs_best_env_orig": I_B,
            "I_B_vs_best_env_ko": I_B_ko,
            "knockout_gain_removal_frac": ko_removal_frac,
            "prop_beats_act_only": bool(P_B < means_orig["C1-ACT-ONLY"]),
            "I_vs_act_only_orig": I_act,
            "I_vs_act_only_ko": I_act_ko,
        }

    # Binding Decision Table (BINDING C1.8)
    s1_pass = (mean_H >= 0.10) and (pooled_H >= 0.10)
    s2_gain_pass = all(budget_summary[str(B)]["relative_gain_G_B"] >= 0.15 for B in BUDGETS)
    s2_lcb_pass = all(budget_summary[str(B)]["relative_gain_95_lcb"] > 0.05 for B in BUDGETS)
    act_pass = all(budget_summary[str(B)]["prop_beats_act_only"] for B in BUDGETS)
    s3_ko_pass = all(
        (budget_summary[str(B)]["knockout_gain_removal_frac"] is not None)
        and (budget_summary[str(B)]["knockout_gain_removal_frac"] >= 0.70)
        for B in BUDGETS
    )

    if not s1_pass:
        verdict = "KILL_INSUFFICIENT_HIDDEN_STORAGE"
    elif not s2_gain_pass:
        verdict = "KILL_COMPETITIVE_GAIN"
    elif not s2_lcb_pass:
        verdict = "KILL_UNCERTAIN_GAIN"
    elif not act_pass:
        verdict = "KILL_ACTIVATION_EXPLANATION"
    elif not s3_ko_pass:
        verdict = "KILL_KNOCKOUT_FAILURE"
    else:
        verdict = "PASS_ALL_R36_C1_GATES"

    # Save raw per-tile CSV for R36-AUDIT recomputation (G09)
    csv_path = os.path.join(args.out_dir, "per_tile_metrics.csv")
    fnames = ["tile_id", "lat_center", "lon_center", "all_positive", "W_g", "D_g", "H_g", "max_ko_dist_diff"]
    for B in BUDGETS:
        for c in CODECS_C1:
            fnames.extend([f"orig_{B}_{c}", f"ko_{B}_{c}", f"saddle_{B}_{c}"])
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fnames)
        w.writeheader()
        for r in tile_res:
            row = {
                "tile_id": r["tile_id"],
                "lat_center": r["lat_center"],
                "lon_center": r["lon_center"],
                "all_positive": r["all_positive"],
                "W_g": round(r["W_g"], 6),
                "D_g": round(r["D_g"], 6),
                "H_g": round(r["H_g"], 8),
                "max_ko_dist_diff": r["max_ko_dist_diff"],
            }
            for B in BUDGETS:
                for c in CODECS_C1:
                    row[f"orig_{B}_{c}"] = round(r["orig_nmae"][B][c], 8)
                    row[f"ko_{B}_{c}"] = round(r["ko_nmae"][B][c], 8)
                    sv = r["saddle_nmae"][B][c]
                    row[f"saddle_{B}_{c}"] = "" if math.isnan(sv) else round(sv, 8)
            w.writerow(row)

    results = {
        "experiment_id": "R36-C1",
        "completed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "wall_seconds": round(time.time() - t0, 2),
        "n_dev_tiles_total": n_tiles,
        "n_informative_wet_tiles": n_wet,
        "n_dry_tiles_excluded": len(dry_res),
        "invariants": {
            "max_V_minus_A_plus_D_err": float(max(r["max_vad_err"] for r in tile_res)),
            "max_knockout_64xX_distance_diff": float(max(r["max_ko_dist_diff"] for r in tile_res)),
            "exact_knockout_invariance_verified": all(r["max_ko_dist_diff"] == 0.0 for r in tile_res),
        },
        "independent_decoder_verify": dec_verify,
        "stage1_hidden_storage": {
            "mean_H_g": mean_H,
            "pooled_sumD_over_sumV": pooled_H,
            "H_g_quantiles_10_50_90": [float(np.quantile(H_arr, q)) for q in (0.1, 0.5, 0.9)],
            "stage1_pass": s1_pass,
        },
        "budgets": budget_summary,
        "gates": {
            "stage1_hidden_ge_10pct_both": s1_pass,
            "stage2_rel_gain_ge_15pct_both": s2_gain_pass,
            "stage2_lcb_gt_5pct_both": s2_lcb_pass,
            "mechanism_prop_beats_act_only_both": act_pass,
            "stage3_knockout_ge_70pct_both": s3_ko_pass,
        },
        "verdict": verdict,
    }
    with open(os.path.join(args.out_dir, "results_summary.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(json.dumps({
        "verdict": verdict,
        "wall_seconds": results["wall_seconds"],
        "stage1_hidden_storage": results["stage1_hidden_storage"],
        "invariants": results["invariants"],
        "4096": {
            "means": {k: round(v, 5) for k, v in budget_summary["4096"]["mean_nmae_orig"].items()},
            "ko_means": {k: round(v, 5) for k, v in budget_summary["4096"]["mean_nmae_knockout"].items()},
            "best_env": budget_summary["4096"]["best_envelope_baseline"],
            "G_B": round(budget_summary["4096"]["relative_gain_G_B"], 5),
            "lcb_G": round(budget_summary["4096"]["relative_gain_95_lcb"], 5),
        },
        "8192": {
            "means": {k: round(v, 5) for k, v in budget_summary["8192"]["mean_nmae_orig"].items()},
            "ko_means": {k: round(v, 5) for k, v in budget_summary["8192"]["mean_nmae_knockout"].items()},
            "best_env": budget_summary["8192"]["best_envelope_baseline"],
            "G_B": round(budget_summary["8192"]["relative_gain_G_B"], 5),
            "lcb_G": round(budget_summary["8192"]["relative_gain_95_lcb"], 5),
        },
    }, indent=2))


if __name__ == "__main__":
    main()
