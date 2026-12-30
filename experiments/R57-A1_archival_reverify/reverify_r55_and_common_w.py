#!/usr/bin/env python3
"""
reverify_r55_and_common_w.py — R57-A1 Independent Archival Recomputation &
Common-Weight / Cross-Backbone Concordance / Recognition-Gap Diagnostic (0.0 GPU-min).

STRICT DATA BOUNDARY:
  - Reads ONLY archived, published derived outputs from R54, R55, R53 v2, R52, and R44.
  - NEVER touches raw ALOI-BIFURC-CONFIRM images, NEVER re-infers, NEVER accesses sealed
    legacy ALOI-CONFIRM (ranks 101..200) or sealed COCO confirm (128).
  - Produces:
      * experiments/R57-A1_archival_reverify/r57_archival_reverify_summary.json
      * experiments/R57-A1_archival_reverify/r57_common_weight_la_minus_qg.csv
      * experiments/R57-A1_archival_reverify/r57_recognition_gap_table.csv
      * experiments/R57-A1_archival_reverify/r57_cross_backbone_concordance.csv
      * experiments/R57-A1_archival_reverify/fig_R57_weight_regime_policy_map.{png,pdf}
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[2]
R54 = ROOT / "experiments/R54-LOCK_bifurc_confirm_protocol"
R55 = ROOT / "experiments/R55-CONFIRM_aloi_bifurc_blind"
OUT = Path(__file__).resolve().parent
OUT.mkdir(parents=True, exist_ok=True)

if str(R54) not in sys.path:
    sys.path.insert(0, str(R54))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import bifurc_core as bc

PALETTE = {
    "blue_main": "#0F4D92",
    "teal": "#2B8A8E",
    "red_strong": "#B64342",
    "red_soft": "#D98880",
    "amber": "#C47D0E",
    "violet": "#7D3C98",
    "gray_dark": "#3F3F3F",
    "gray_mid": "#767676",
}

plt.rcParams.update({
    "font.family": ["DejaVu Sans", "sans-serif"],
    "font.size": 10.2,
    "axes.titlesize": 11.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.2,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 1.4,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})


def load_csv(p: Path) -> list[dict]:
    with p.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def paired_boot_ci(diff: np.ndarray, bw: np.ndarray) -> dict:
    """Exact paired object-level bootstrap (20,000 draws, matching R54/R55 seed 20261255)."""
    res = bc.paired_object_inference(diff, bw, perm_seed=20261254, n_perm=100_000, direction="greater")
    return res


def main():
    summ55 = json.loads((R55 / "summary.json").read_text(encoding="utf-8"))
    man54 = json.loads((R54 / "frozen_bundle_public_manifest_v2.json").read_text(encoding="utf-8"))
    npz55 = np.load(R55 / "per_object_utilities.npz", allow_pickle=False)
    tab_a = load_csv(R55 / "table_a_common_weight.csv")
    tab_b = load_csv(R55 / "table_b_dev_midpoint.csv")
    grid_csv = load_csv(R55 / "common_weight_grid.csv")
    dev_npz = np.load(R54 / "r54_dev_calib_utilities.npz", allow_pickle=False)

    # Confirm exact shared N=100 object IDs
    obj_ids = npz55["object_ids"].tolist()
    assert len(obj_ids) == 100 and len(set(obj_ids)) == 100
    bw = bc.build_bootstrap_weights(100, 20_000, seed=20261255)

    # 1. Recompute Primary Endpoints (H=16, pair=110, receiver-specific DEV midpoints)
    #    Step 1: same-receiver Full - Six; Step 2: LA - QG (log-utility diff in nat, NOT accuracy pp!)
    primary_reverify = {}
    per_obj_f6_diff = {}
    for bkey, bname, mme in (
        ("E1_VGGT_L", "VGGT-DINOv2-L", 0.00100),
        ("E2_DINOv2_B", "DINOv2-B", 0.00050),
    ):
        kp = bname.replace("-", "_")
        la_f6 = npz55[f"{kp}_LearnedAttn_COIL__wmid_full"] - npz55[f"{kp}_LearnedAttn_COIL__wmid_six"]
        qg_f6 = npz55[f"{kp}_QualityGate_COIL__wmid_full"] - npz55[f"{kp}_QualityGate_COIL__wmid_six"]
        delta = la_f6 - qg_f6
        per_obj_f6_diff[bname] = dict(delta=delta, la_f6=la_f6, qg_f6=qg_f6,
                                      la_u3=npz55[f"{kp}_LearnedAttn_COIL__u_eval_obj_8"][:, 7],
                                      qg_u3=npz55[f"{kp}_QualityGate_COIL__u_eval_obj_8"][:, 7])
        inf = paired_boot_ci(delta, bw)
        archived = summ55["primary_endpoints_holm2"][bkey]
        assert abs(inf["mean"] - archived["mean"]) <= 1e-15, (inf["mean"], archived["mean"])
        assert abs(inf["ci95"][0] - archived["ci95"][0]) <= 1e-15
        assert abs(inf["ci95"][1] - archived["ci95"][1]) <= 1e-15
        assert abs(inf["ci975"][0] - archived["ci975"][0]) <= 1e-15
        assert abs(inf["ci975"][1] - archived["ci975"][1]) <= 1e-15
        primary_reverify[bkey] = dict(
            backbone=bname,
            unit="nat (log-likelihood utility difference; NOT accuracy percentage points)",
            n_shared_objects=100,
            mean_nat=inf["mean"],
            mean_mnat=inf["mean"] * 1e3,
            ci95_nat=inf["ci95"],
            ci975_bonf_nat=inf["ci975"],
            p_perm_1s_raw=inf["p_1s"],
            p_holm2_1s_archived=archived["p_holm2_1s"],
            mme_nat=mme,
            n_pos=inf["n_pos_obj"],
            n_neg=inf["n_neg_obj"],
            adjudication=archived["adjudication"],
            max_abs_diff_vs_r55=max(
                abs(inf["mean"] - archived["mean"]),
                abs(inf["ci95"][0] - archived["ci95"][0]),
                abs(inf["ci95"][1] - archived["ci95"][1]),
            ),
        )

    # 2. Cross-Backbone Concordance on the SAME 100 Physical Objects (NOT 200 independent samples!)
    d_vg = per_obj_f6_diff["VGGT-DINOv2-L"]["delta"]
    d_dn = per_obj_f6_diff["DINOv2-B"]["delta"]
    both_pos = int(np.sum((d_vg > 0) & (d_dn > 0)))
    vg_pos_dn_neg = int(np.sum((d_vg > 0) & (d_dn <= 0)))
    vg_neg_dn_pos = int(np.sum((d_vg <= 0) & (d_dn > 0)))
    both_neg = int(np.sum((d_vg <= 0) & (d_dn <= 0)))
    assert both_pos + vg_pos_dn_neg + vg_neg_dn_pos + both_neg == 100
    r_pearson = float(np.corrcoef(d_vg, d_dn)[0, 1])
    # Rank correlation (Spearman)
    r_vg = np.argsort(np.argsort(d_vg)).astype(np.float64)
    r_dn = np.argsort(np.argsort(d_dn)).astype(np.float64)
    r_spearman = float(np.corrcoef(r_vg, r_dn)[0, 1])

    concordance = dict(
        n_shared_physical_objects=100,
        note="Both backbones evaluate the EXACT SAME 100 physical objects (paired cross-backbone cohort, NOT 200 independent samples).",
        both_positive_pp=both_pos,
        opposite_vggt_pos_dino_nonpos=vg_pos_dn_neg,
        opposite_vggt_nonpos_dino_pos=vg_neg_dn_pos,
        total_opposite_sign=vg_pos_dn_neg + vg_neg_dn_pos,
        both_nonpositive_mm=both_neg,
        pearson_r=r_pearson,
        spearman_rho=r_spearman,
        vggt_quantiles_mnat={k: float(np.quantile(d_vg * 1e3, q)) for k, q in (("min", 0.0), ("p05", 0.05), ("p10", 0.10), ("p25", 0.25), ("median", 0.50), ("p75", 0.75), ("p90", 0.90), ("max", 1.0))},
        dino_quantiles_mnat={k: float(np.quantile(d_dn * 1e3, q)) for k, q in (("min", 0.0), ("p05", 0.05), ("p10", 0.10), ("p25", 0.25), ("median", 0.50), ("p75", 0.75), ("p90", 0.90), ("max", 1.0))},
        both_neg_object_ids=[int(obj_ids[i]) for i in range(100) if d_vg[i] <= 0 and d_dn[i] <= 0],
    )
    with (OUT / "r57_cross_backbone_concordance.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["object_id", "vggt_delta_f6_mnat", "dino_delta_f6_mnat", "vggt_la_f6_mnat", "vggt_qg_f6_mnat", "dino_la_f6_mnat", "dino_qg_f6_mnat", "concordance_quadrant"])
        for i, oid in enumerate(obj_ids):
            q = "BOTH_POS" if (d_vg[i] > 0 and d_dn[i] > 0) else (
                "BOTH_NEG" if (d_vg[i] <= 0 and d_dn[i] <= 0) else (
                    "VGGT_POS_DINO_NEG" if d_vg[i] > 0 else "VGGT_NEG_DINO_POS"
                )
            )
            w.writerow([
                oid, f"{d_vg[i]*1e3:.6f}", f"{d_dn[i]*1e3:.6f}",
                f"{per_obj_f6_diff['VGGT-DINOv2-L']['la_f6'][i]*1e3:.6f}",
                f"{per_obj_f6_diff['VGGT-DINOv2-L']['qg_f6'][i]*1e3:.6f}",
                f"{per_obj_f6_diff['DINOv2-B']['la_f6'][i]*1e3:.6f}",
                f"{per_obj_f6_diff['DINOv2-B']['qg_f6'][i]*1e3:.6f}",
                q,
            ])

    # 3. Common-Weight Diagnostic Across ALL 9 Frozen Grid Weights (w in {0.10..0.40}, explicitly highlighting w=0.20 & w=0.34!)
    #    Reconstruct exact per-object utilities on the frozen common-weight grid directly from R55 archived `u_eval_obj_8`
    #    + frozen DEV bitmaps (via local locked bundle, strictly read-only, ZERO image access!).
    ap = argparse.ArgumentParser(description="R57-A1 Archival R55 Reverification & Common-Weight Diagnostic")
    ap.add_argument(
        "--bundle-path",
        type=Path,
        default=Path(os.environ.get("R54_FROZEN_BUNDLE_PATH", "frozen_decision_bundle.json")),
        help="Path to local frozen R54 decision bundle JSON (kept outside public repo; pass --bundle-path or set R54_FROZEN_BUNDLE_PATH).",
    )
    args = ap.parse_args()
    bundle_path = args.bundle_path.resolve()
    assert bundle_path.exists(), f"Missing local frozen bundle: {bundle_path} (set --bundle-path or R54_FROZEN_BUNDLE_PATH)"
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    tbl16 = bc.build_exact_horizon_table(16)

    w_keys = ["w_0.10", "w_0.15", "w_0.18", "w_0.20", "w_0.22", "w_0.25", "w_0.30", "w_0.34", "w_0.40"]
    grid_lookup = {(r["receiver"], r["weight_key"]): r for r in grid_csv}

    common_w_rows = []
    common_w_summary = {}
    for bname in ("VGGT-DINOv2-L", "DINOv2-B"):
        kp = bname.replace("-", "_")
        la_rx = f"{bname}_LearnedAttn_COIL"
        qg_rx = f"{bname}_QualityGate_COIL"
        fa_rx = f"{bname}_Frozen_FA"
        la_u8 = npz55[f"{kp}_LearnedAttn_COIL__u_eval_obj_8"]
        qg_u8 = npz55[f"{kp}_QualityGate_COIL__u_eval_obj_8"]
        fa_u8 = npz55[f"{kp}_Frozen_FA__u_eval_obj_8"]

        common_w_summary[bname] = {}
        for wk in w_keys:
            pol_la = bc.consume_frozen_policy_entry(tbl16, bundle["payload"]["receivers"][la_rx]["policies"][wk])
            pol_qg = bc.consume_frozen_policy_entry(tbl16, bundle["payload"]["receivers"][qg_rx]["policies"][wk])
            pol_fa = bc.consume_frozen_policy_entry(tbl16, bundle["payload"]["receivers"][fa_rx]["policies"][wk])

            u_la = bc.eval_consumed_policy_per_object(la_u8, pol_la)
            u_qg = bc.eval_consumed_policy_per_object(qg_u8, pol_qg)
            u_fa = bc.eval_consumed_policy_per_object(fa_u8, pol_fa)

            # Verify bit-exact parity against archived R55 common_weight_grid.csv!
            for rname, u_d in ((la_rx, u_la), (qg_rx, u_qg), (fa_rx, u_fa)):
                g_row = grid_lookup[(rname, wk)]
                assert abs(float(np.mean(u_d["full"] - u_d["six"])) - float(g_row["full_minus_six"])) <= 1e-15
                assert abs(float(np.mean(u_d["full"] - u_d["static"])) - float(g_row["full_minus_static"])) <= 1e-15

            la_f6 = u_la["full"] - u_la["six"]
            qg_f6 = u_qg["full"] - u_qg["six"]
            fa_f6 = u_fa["full"] - u_fa["six"]
            la_fst = u_la["full"] - u_la["static"]
            qg_fst = u_qg["full"] - u_qg["static"]
            la_d6 = u_la["d"] - u_la["six"]
            qg_d6 = u_qg["d"] - u_qg["six"]
            la_dst = u_la["d"] - u_la["static"]
            qg_dst = u_qg["d"] - u_qg["static"]

            diff_f6 = la_f6 - qg_f6
            diff_fst = la_fst - qg_fst
            diff_u_full = u_la["full"] - u_qg["full"]

            inf_f6 = bc.paired_object_inference(diff_f6, bw, perm_seed=20261254, n_perm=100_000, direction="greater")
            inf_fst = bc.paired_object_inference(diff_fst, bw, perm_seed=20261254, n_perm=100_000, direction="greater")
            inf_uf = bc.paired_object_inference(diff_u_full, bw, perm_seed=20261254, n_perm=100_000, direction="greater")
            inf_la_f6 = bc.paired_object_inference(la_f6, bw, perm_seed=20261254, n_perm=100_000, direction="greater")
            inf_qg_f6 = bc.paired_object_inference(qg_f6, bw, perm_seed=20261254, n_perm=100_000, direction="greater")
            inf_fa_f6 = bc.paired_object_inference(fa_f6, bw, perm_seed=20261254, n_perm=100_000, direction="greater")

            wf = float(grid_lookup[(la_rx, wk)]["w_float"])
            row = dict(
                backbone=bname,
                weight_key=wk,
                w_float=wf,
                la_f6_mnat=inf_la_f6["mean"] * 1e3,
                la_f6_ci_lo=inf_la_f6["ci95"][0] * 1e3,
                la_f6_ci_hi=inf_la_f6["ci95"][1] * 1e3,
                qg_f6_mnat=inf_qg_f6["mean"] * 1e3,
                qg_f6_ci_lo=inf_qg_f6["ci95"][0] * 1e3,
                qg_f6_ci_hi=inf_qg_f6["ci95"][1] * 1e3,
                fa_f6_mnat=inf_fa_f6["mean"] * 1e3,
                fa_f6_ci_lo=inf_fa_f6["ci95"][0] * 1e3,
                fa_f6_ci_hi=inf_fa_f6["ci95"][1] * 1e3,
                delta_la_minus_qg_f6_mnat=inf_f6["mean"] * 1e3,
                delta_f6_ci_lo=inf_f6["ci95"][0] * 1e3,
                delta_f6_ci_hi=inf_f6["ci95"][1] * 1e3,
                delta_f6_p2s=inf_f6["p_2s"],
                delta_f6_n_pos=inf_f6["n_pos_obj"],
                delta_f6_n_neg=inf_f6["n_neg_obj"],
                delta_la_minus_qg_fst_mnat=inf_fst["mean"] * 1e3,
                delta_fst_ci_lo=inf_fst["ci95"][0] * 1e3,
                delta_fst_ci_hi=inf_fst["ci95"][1] * 1e3,
                delta_la_minus_qg_d_st_mnat=float(np.mean(la_dst - qg_dst)) * 1e3,
                delta_la_minus_qg_u_full_nat=inf_uf["mean"],
                delta_u_full_ci_lo=inf_uf["ci95"][0],
                delta_u_full_ci_hi=inf_uf["ci95"][1],
                la_static_dev=grid_lookup[(la_rx, wk)]["static_dev_action"],
                qg_static_dev=grid_lookup[(qg_rx, wk)]["static_dev_action"],
                la_adapts=int(np.any(np.abs(la_f6) > 0)),
                qg_adapts=int(np.any(np.abs(qg_f6) > 0)),
            )
            common_w_rows.append(row)
            common_w_summary[bname][wk] = row

    with (OUT / "r57_common_weight_la_minus_qg.csv").open("w", encoding="utf-8", newline="") as f:
        dw = csv.DictWriter(f, fieldnames=list(common_w_rows[0].keys()))
        dw.writeheader()
        dw.writerows(common_w_rows)

    # 4. Recognition-Capability Gap Table (DEV ALOI-CALIB vs Blind Confirm ALOI-BIFURC-CONFIRM)
    #    Reports Acc1, Acc3, u1, u3 and paired LA - QG & QG - FA differences with 95% CIs!
    rec_rows = []
    rec_summary = {}
    for split_name, arr_npz in (("DEV_ALOI_CALIB", dev_npz), ("CONFIRM_ALOI_BIFURC", npz55)):
        rec_summary[split_name] = {}
        for bname in ("VGGT-DINOv2-L", "DINOv2-B"):
            kp = bname.replace("-", "_")
            rec_summary[split_name][bname] = {}
            for rx_short in ("LearnedAttn_COIL", "QualityGate_COIL", "Frozen_FA"):
                u8 = arr_npz[f"{kp}_{rx_short}__u_eval_obj_8"]
                a8 = arr_npz[f"{kp}_{rx_short}__acc_eval_obj_8"]
                u1 = u8[:, [1, 2, 4]].mean(axis=1)
                u2 = u8[:, [3, 5, 6]].mean(axis=1)
                u3 = u8[:, 7]
                a1 = a8[:, [1, 2, 4]].mean(axis=1) * 100.0
                a2 = a8[:, [3, 5, 6]].mean(axis=1) * 100.0
                a3 = a8[:, 7] * 100.0
                rec_summary[split_name][bname][rx_short] = dict(
                    acc1_pp=bc.paired_object_inference(a1, bw, perm_seed=20261254, n_perm=10_000, direction="greater"),
                    acc3_pp=bc.paired_object_inference(a3, bw, perm_seed=20261254, n_perm=10_000, direction="greater"),
                    u1_nat=bc.paired_object_inference(u1, bw, perm_seed=20261254, n_perm=10_000, direction="greater"),
                    u3_nat=bc.paired_object_inference(u3, bw, perm_seed=20261254, n_perm=10_000, direction="greater"),
                )
            # Paired contrasts: LA - QG and QG - FA
            for cname, r1, r2 in (("LA_minus_QG", "LearnedAttn_COIL", "QualityGate_COIL"),
                                  ("QG_minus_FA", "QualityGate_COIL", "Frozen_FA")):
                u8_1, a8_1 = arr_npz[f"{kp}_{r1}__u_eval_obj_8"], arr_npz[f"{kp}_{r1}__acc_eval_obj_8"]
                u8_2, a8_2 = arr_npz[f"{kp}_{r2}__u_eval_obj_8"], arr_npz[f"{kp}_{r2}__acc_eval_obj_8"]
                da1 = (a8_1[:, [1, 2, 4]].mean(axis=1) - a8_2[:, [1, 2, 4]].mean(axis=1)) * 100.0
                da3 = (a8_1[:, 7] - a8_2[:, 7]) * 100.0
                du1 = u8_1[:, [1, 2, 4]].mean(axis=1) - u8_2[:, [1, 2, 4]].mean(axis=1)
                du3 = u8_1[:, 7] - u8_2[:, 7]
                ia1 = bc.paired_object_inference(da1, bw, perm_seed=20261254, n_perm=100_000, direction="greater")
                ia3 = bc.paired_object_inference(da3, bw, perm_seed=20261254, n_perm=100_000, direction="greater")
                iu1 = bc.paired_object_inference(du1, bw, perm_seed=20261254, n_perm=100_000, direction="greater")
                iu3 = bc.paired_object_inference(du3, bw, perm_seed=20261254, n_perm=100_000, direction="greater")
                rec_summary[split_name][bname][cname] = dict(
                    d_acc1_pp=ia1, d_acc3_pp=ia3, d_u1_nat=iu1, d_u3_nat=iu3
                )
                rec_rows.append(dict(
                    split=split_name, backbone=bname, contrast=cname,
                    d_acc1_pp=ia1["mean"], d_acc1_lo=ia1["ci95"][0], d_acc1_hi=ia1["ci95"][1], d_acc1_p2s=ia1["p_2s"],
                    d_acc3_pp=ia3["mean"], d_acc3_lo=ia3["ci95"][0], d_acc3_hi=ia3["ci95"][1], d_acc3_p2s=ia3["p_2s"],
                    d_u1_nat=iu1["mean"], d_u1_lo=iu1["ci95"][0], d_u1_hi=iu1["ci95"][1], d_u1_p2s=iu1["p_2s"],
                    d_u3_nat=iu3["mean"], d_u3_lo=iu3["ci95"][0], d_u3_hi=iu3["ci95"][1], d_u3_p2s=iu3["p_2s"],
                ))

    with (OUT / "r57_recognition_gap_table.csv").open("w", encoding="utf-8", newline="") as f:
        dw = csv.DictWriter(f, fieldnames=list(rec_rows[0].keys()))
        dw.writeheader()
        dw.writerows(rec_rows)

    # 5. Core Figure: How Operating Weight w Changes the Recommended Policy & Contrast (R55 Archived Grid)
    #    Explicitly marks: pre-registered DEV midpoints, common weights w=0.20 & w=0.34, zero line, 95% CIs,
    #    and the reversal at w=0.34!
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.6))
    axA, axB, axC, axD = axes.flat

    ws = np.array([float(wk.split("_")[1]) for wk in w_keys])
    for ax_top, ax_bot, bname, col_la, col_qg, ep_key in (
        (axA, axC, "VGGT-DINOv2-L", PALETTE["blue_main"], PALETTE["red_strong"], "E1_VGGT_L"),
        (axB, axD, "DINOv2-B", PALETTE["teal"], PALETTE["red_strong"], "E2_DINOv2_B"),
    ):
        rows_b = [common_w_summary[bname][wk] for wk in w_keys]
        la_m = np.array([r["la_f6_mnat"] for r in rows_b])
        la_lo = np.array([r["la_f6_ci_lo"] for r in rows_b])
        la_hi = np.array([r["la_f6_ci_hi"] for r in rows_b])
        qg_m = np.array([r["qg_f6_mnat"] for r in rows_b])
        qg_lo = np.array([r["qg_f6_ci_lo"] for r in rows_b])
        qg_hi = np.array([r["qg_f6_ci_hi"] for r in rows_b])
        fa_m = np.array([r["fa_f6_mnat"] for r in rows_b])

        dr_la = man54["receivers"][f"{bname}_LearnedAttn_COIL"]["dev_roots"]
        dr_qg = man54["receivers"][f"{bname}_QualityGate_COIL"]["dev_roots"]
        er_la = summ55["receiver_geometry"][f"{bname}_LearnedAttn_COIL"]["eval_roots"]
        er_qg = summ55["receiver_geometry"][f"{bname}_QualityGate_COIL"]["eval_roots"]

        # Shaded DEV switching bands (where frozen policy adapts)
        ax_top.axvspan(dr_la["w_lo"], dr_la["w_hi"], color=col_la, alpha=0.10, label="LA DEV switching band")
        ax_top.axvspan(dr_qg["w_lo"], dr_qg["w_hi"], color=col_qg, alpha=0.10, label="QG DEV switching band")
        ax_top.axhline(0.0, color="#222222", lw=1.0)
        ax_top.axvline(0.20, color=col_la, lw=1.0, ls="--", alpha=0.7)
        ax_top.axvline(0.34, color=col_qg, lw=1.0, ls="--", alpha=0.7)
        ax_top.axvline(dr_la["w_mid"], color=col_la, lw=1.5, ls=":", alpha=0.95)
        ax_top.axvline(dr_qg["w_mid"], color=col_qg, lw=1.5, ls=":", alpha=0.95)

        ax_top.errorbar(ws - 0.0025, la_m, yerr=[la_m - la_lo, la_hi - la_m], fmt="o-", color=col_la, lw=2.0, capsize=3.5, label="LearnedAttn_COIL (Full−Six)")
        ax_top.errorbar(ws + 0.0025, qg_m, yerr=[qg_m - qg_lo, qg_hi - qg_m], fmt="s-", color=col_qg, lw=2.0, capsize=3.5, label="QualityGate_COIL (Full−Six)")
        ax_top.plot(ws, fa_m, "^:", color=PALETTE["gray_mid"], lw=1.4, markersize=4.5, label="Frozen_FA (Full−Six)")

        # Mark pre-registered DEV-midpoint primary point values
        tb_la = [r for r in tab_b if r["receiver"] == f"{bname}_LearnedAttn_COIL"][0]
        tb_qg = [r for r in tab_b if r["receiver"] == f"{bname}_QualityGate_COIL"][0]
        ax_top.scatter([dr_la["w_mid"]], [float(tb_la["full_minus_six"]) * 1e3], marker="*", s=150, color=col_la, edgecolor="#111111", zorder=8, label="Pre-reg w_mid_dev (LA / QG)")
        ax_top.scatter([dr_qg["w_mid"]], [float(tb_qg["full_minus_six"]) * 1e3], marker="*", s=150, color=col_qg, edgecolor="#111111", zorder=8)

        ax_top.set_xlim(0.085, 0.425)
        ax_top.set_ylim(-2.1, 5.95)
        ax_top.text(0.20, 5.75, "w=0.20", ha="center", va="top", fontsize=8.3, color=col_la, fontweight="bold")
        ax_top.text(0.34, 5.75, "w=0.34", ha="center", va="top", fontsize=8.3, color=col_qg, fontweight="bold")
        ax_top.set_ylabel("Same-Receiver Full − Six\n(mnat, Exploratory Pointwise 95% CI)", fontsize=9.6)
        ax_top.set_title(f"{'(a)' if bname=='VGGT-DINOv2-L' else '(b)'} {bname}: Operating-Weight Regimes & Bands")
        ax_top.legend(loc="upper left", fontsize=7.5)

        # Bottom panel: Paired LA - QG contrast across common w, PLUS pre-reg matched-midpoint point
        dm = np.array([r["delta_la_minus_qg_f6_mnat"] for r in rows_b])
        dlo = np.array([r["delta_f6_ci_lo"] for r in rows_b])
        dhi = np.array([r["delta_f6_ci_hi"] for r in rows_b])
        ax_bot.axhline(0.0, color="#222222", lw=1.2)
        ax_bot.axvline(0.20, color=col_la, lw=1.0, ls="--", alpha=0.65)
        ax_bot.axvline(0.34, color=col_qg, lw=1.0, ls="--", alpha=0.65)

        colors_pts = [col_la if v > 0 else (col_qg if v < 0 else PALETTE["gray_mid"]) for v in dm]
        ax_bot.plot(ws, dm, color="#555555", lw=1.4, ls="-", zorder=2)
        for xi, yi, ylo, yhi, ci in zip(ws, dm, dlo, dhi, colors_pts):
            ax_bot.errorbar([xi], [yi], yerr=[[yi - ylo], [yhi - yi]], fmt="o", color=ci, markersize=6.2, elinewidth=2.0, capsize=4, zorder=5)

        # Annotate key points: w=0.20, w=0.34 (reversal!), and pre-reg midpoint horizontal reference
        ep = primary_reverify[ep_key]
        ax_bot.axhspan(ep["ci95_nat"][0] * 1e3, ep["ci95_nat"][1] * 1e3, color=PALETTE["amber"], alpha=0.14)
        ax_bot.axhline(ep["mean_mnat"], color=PALETTE["amber"], lw=1.7, ls="-.",
                       label=f"Pre-reg w_mid_dev contrast: +{ep['mean_mnat']:.2f} mnat (Holm-2 PASS)")

        r20 = common_w_summary[bname]["w_0.20"]
        r34 = common_w_summary[bname]["w_0.34"]
        ax_bot.annotate(
            f"w=0.20: {r20['delta_la_minus_qg_f6_mnat']:+.2f} mnat\n[{r20['delta_f6_ci_lo']:+.2f}, {r20['delta_f6_ci_hi']:+.2f}]",
            xy=(0.20, r20["delta_la_minus_qg_f6_mnat"]), xytext=(0.245, 3.65),
            fontsize=8.2, fontweight="bold", color=col_la,
            arrowprops=dict(arrowstyle="->", color=col_la, lw=1.2),
        )
        ax_bot.annotate(
            f"w=0.34 REVERSAL: {r34['delta_la_minus_qg_f6_mnat']:+.2f} mnat\n[{r34['delta_f6_ci_lo']:+.2f}, {r34['delta_f6_ci_hi']:+.2f}]",
            xy=(0.34, r34["delta_la_minus_qg_f6_mnat"]), xytext=(0.220, -3.05),
            fontsize=8.2, fontweight="bold", color=col_qg,
            arrowprops=dict(arrowstyle="->", color=col_qg, lw=1.2),
        )

        ax_bot.set_xlim(0.085, 0.425)
        ax_bot.set_ylim(-3.7, 5.5)
        ax_bot.set_xlabel("Common Auxiliary-Task Operating Weight w (Frozen DEV Bitmaps)")
        ax_bot.set_ylabel("Paired Δ(Full − Six) = LA − QG\n(mnat, Exploratory Pointwise 95% CI)", fontsize=9.6)
        ax_bot.set_title(f"{'(c)' if bname=='VGGT-DINOv2-L' else '(d)'} {bname}: Common-Weight Reversal vs Pre-Reg Midpoint")
        ax_bot.legend(loc="upper right", fontsize=8.0)

    fig.suptitle(
        "How Operating Weight w Changes Policy & Reverses Receiver Ordering (R55 Archived Grid, Exploratory Pointwise 95% CIs, N=100 Shared Objects)",
        fontsize=12.6, fontweight="bold", y=0.992,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.968], pad=1.6)
    out_png = OUT / "fig_R57_weight_regime_policy_map.png"
    out_pdf = OUT / "fig_R57_weight_regime_policy_map.pdf"
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf)
    plt.close(fig)

    out_json = dict(
        step="R57-A1_ARCHIVAL_REVERIFY",
        gpu_minutes=0.0,
        data_boundary="STRICTLY READ-ONLY ON ARCHIVED R54/R55 DERIVED OUTPUTS; ZERO RAW CONFIRM IMAGES ACCESSED",
        primary_endpoints_reverified=primary_reverify,
        cross_backbone_concordance=concordance,
        common_weight_la_minus_qg=common_w_summary,
        recognition_capability_gaps=rec_summary,
        figure_paths=[str(out_png.relative_to(ROOT)), str(out_pdf.relative_to(ROOT))],
    )
    (OUT / "r57_archival_reverify_summary.json").write_text(json.dumps(out_json, indent=2) + "\n", encoding="utf-8")

    # Concise diagnostic printout
    print("=== PRIMARY REVERIFY (max_abs_diff == 0.0) ===")
    for k, v in primary_reverify.items():
        print(f"  {k}: {v['mean_mnat']:+.4f} mnat CI95=[{v['ci95_nat'][0]*1e3:+.4f}, {v['ci95_nat'][1]*1e3:+.4f}] p_Holm2={v['p_holm2_1s_archived']:.2e} max_diff={v['max_abs_diff_vs_r55']:.2e}")
    print("=== CROSS-BACKBONE CONCORDANCE (N=100 SHARED OBJECTS) ===")
    print(f"  ++={both_pos}, VGGT+/DINO-={vg_pos_dn_neg}, VGGT-/DINO+={vg_neg_dn_pos}, --={both_neg} | Pearson r={r_pearson:.4f}, Spearman={r_spearman:.4f}")
    print("=== COMMON WEIGHT w=0.20 & w=0.34 (Exploratory Pointwise Diagnostic, LA - QG, Full - Six, mnat) ===")
    for bname in ("VGGT-DINOv2-L", "DINOv2-B"):
        for wk in ("w_0.20", "w_0.34"):
            r = common_w_summary[bname][wk]
            print(f"  [exploratory pointwise] {bname:13s} {wk}: LA-QG Δ(F-6)={r['delta_la_minus_qg_f6_mnat']:+.4f} pointwise_CI95=[{r['delta_f6_ci_lo']:+.4f}, {r['delta_f6_ci_hi']:+.4f}] (pointwise_p2s={r['delta_f6_p2s']:.4g}) | Δ(F-St)={r['delta_la_minus_qg_fst_mnat']:+.4f} | ΔU_full={r['delta_la_minus_qg_u_full_nat']:+.4f} [{r['delta_u_full_ci_lo']:+.4f}, {r['delta_u_full_ci_hi']:+.4f}] nat")
    print("=== RECOGNITION GAPS (LA - QG, CONFIRM) ===")
    for bname in ("VGGT-DINOv2-L", "DINOv2-B"):
        g = rec_summary["CONFIRM_ALOI_BIFURC"][bname]["LA_minus_QG"]
        print(f"  {bname:13s}: ΔAcc1={g['d_acc1_pp']['mean']:+.2f} [{g['d_acc1_pp']['ci95'][0]:+.2f}, {g['d_acc1_pp']['ci95'][1]:+.2f}] pp | ΔAcc3={g['d_acc3_pp']['mean']:+.2f} [{g['d_acc3_pp']['ci95'][0]:+.2f}, {g['d_acc3_pp']['ci95'][1]:+.2f}] pp | Δu1={g['d_u1_nat']['mean']:+.4f} | Δu3={g['d_u3_nat']['mean']:+.4f} [{g['d_u3_nat']['ci95'][0]:+.4f}, {g['d_u3_nat']['ci95'][1]:+.4f}]")


if __name__ == "__main__":
    main()
