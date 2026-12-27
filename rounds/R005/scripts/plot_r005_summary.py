#!/usr/bin/env python3
"""Render Round R005 4-panel publication diagnostic figure directly from public dev_summary.json files."""

from __future__ import annotations

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_1": "#DDF3DE",
    "green_2": "#AADCA9",
    "green_3": "#8BCF8B",
    "red_1": "#F6CFCB",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral": "#CFCECE",
    "highlight": "#FFD700",
    "teal": "#42949E",
    "violet": "#9A4D8E",
}


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial", "sans-serif"],
        "font.size": 10.5,
        "axes.titlesize": 11.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.3,
        "axes.linewidth": 1.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.width": 1.5,
        "ytick.major.width": 1.5,
        "legend.frameon": False,
        "legend.fontsize": 8.4,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def main() -> None:
    apply_style()
    r005_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    s1 = json.load(open(os.path.join(r005_dir, "exp1_schema_kleene_partial_eval", "dev_summary.json")))
    s2 = json.load(open(os.path.join(r005_dir, "exp2_usgs_primal_dual_witness", "dev_summary.json")))
    s3 = json.load(open(os.path.join(r005_dir, "exp3_motion_burst_causal_refresh", "dev_summary.json")))
    s4 = json.load(open(os.path.join(r005_dir, "exp4_correlated_subchannel_table_queries", "dev_summary.json")))

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.8))
    fig.subplots_adjust(hspace=0.37, wspace=0.26, left=0.07, right=0.97, top=0.91, bottom=0.08)
    fig.suptitle(
        "Round R005 Structural Proof & Causal Channel Tests: Manifest Tax, 2D Quadtree, Velocity Byte & Answer-Vector Ceilings",
        fontsize=13.5,
        fontweight="bold",
        y=0.968,
    )

    # ------------------------------------------------------------------
    # Panel A: R005-EXP1 SchemaStore Zero-Error Partial Eval vs ByteDiff+RS
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    c_all = s1["cohorts"]["All-Behavioral-Updates"]["results"]["16_pooled"]["changed"]
    c_lrg = s1["cohorts"]["Large-Real-Updates"]["results"]["16_pooled"]["changed"]
    arms_a = [
        ("Full_Snapshot_Zstd_RS", "Full\nSnapshot"),
        ("JSON_Patch_RFC6902_Zstd_RS", "JSON-Patch\n+Zstd+RS"),
        ("ByteDiff_VCDIFF_Like_Zstd_RS", "ByteDiff\n+Zstd+RS"),
        ("Subtree_Independent_UEP_Abstain", "AST UEP\n(Abstain)"),
        ("Subtree_Kleene_3Valued", "Kleene\n3-Valued"),
        ("Subtree_Interval_Boolean", "Interval\nBoolean"),
    ]
    v_all = [100.0 * c_all[k]["point"] for k, _ in arms_a]
    v_lrg = [100.0 * c_lrg[k]["point"] for k, _ in arms_a]

    xa = np.arange(len(arms_a))
    wa = 0.36
    ba1 = ax.bar(xa - wa / 2, v_all, width=wa, color=PALETTE["blue_main"], label="All Behavioral Updates (n=64)")
    ba2 = ax.bar(xa + wa / 2, v_lrg, width=wa, color=PALETTE["teal"], label="Large Real Updates D>540 B (n=28)")

    for bar in ba1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=PALETTE["blue_main"])
    for bar in ba2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=7.6, color="#1F636B")

    med_m = s1["cohorts"]["All-Behavioral-Updates"]["manifest"]["median"]
    med_d = s1["cohorts"]["All-Behavioral-Updates"]["D"]["median"]
    ax.text(
        0.02,
        0.97,
        f"0 / 5,790,196 False Certifications (Holdout Sealed):\n"
        f"Same-Byte Kleene vs Abstain = +1.66 pp (Interval Boolean = 100% match)\n"
        f"Manifest Tax (median {med_m:.0f} B vs ByteDiff {med_d:.0f} B) -> Δ = -19.82 pp!",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.26", fc="#FFF9E6", ec=PALETTE["red_strong"], lw=1.0),
    )
    ax.set_xticks(xa)
    ax.set_xticklabels([lbl for _, lbl in arms_a], fontsize=8.4)
    ax.set_ylabel("Zero-Error Changed-Case Coverage (%)")
    ax.set_ylim(0.0, 68.0)
    ax.set_title("A. EXP1: Paid Change-Manifest Tax Defeats Kleene Partial Eval")
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.62), fontsize=8.0)

    # ------------------------------------------------------------------
    # Panel B: R005-EXP2 USGS 3DEP DEM 1D Percolation Witness vs 2D Min-Max Tree
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    g_iid = s2["groups"]["B_128_2048_IID"]["methods"]
    g_ge4 = s2["groups"]["B_128_2048_GE4"]["methods"]
    arms_b = [
        ("png", "Nested PNG\nMasks+RS"),
        ("planes", "Bit-Plane\nProg+RS"),
        ("scatter", "Matched\nScatter+RS"),
        ("witness", "1D Primal-Dual\nWitness+RS"),
        ("prior", "Query-Prior\nQuadtree+RS"),
        ("tree", "2D Min-Max\nQuadtree+RS"),
    ]
    yb_iid = [100.0 * g_iid[k]["point"] for k, _ in arms_b]
    yb_ge4 = [100.0 * g_ge4[k]["point"] for k, _ in arms_b]

    xb = np.arange(len(arms_b))
    wb = 0.36
    bb1 = ax.bar(xb - wb / 2, yb_iid, width=wb, color=PALETTE["blue_secondary"], label="Protocol B 2,048 B (20% IID)")
    bb2 = ax.bar(xb + wb / 2, yb_ge4, width=wb, color=PALETTE["red_strong"], label="Protocol B 2,048 B (20% Burst GE4)")

    for bar in bb1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.6, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=PALETTE["blue_main"])
    for bar in bb2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.6, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5, color=PALETTE["red_strong"])

    g2_pt = 100.0 * s2["groups"]["B_128_2048_IID"]["G2"]["point"]
    ax.text(
        0.02,
        0.97,
        f"0 / 31.3M False Certs (12 Regions, ≥582 km):\n"
        f"1D Witness > Scatter (+1.86 pp; 28.8% reuse),\n"
        f"but 2D Quadtree wins (98.8% vs 94.3%, {g2_pt:+.2f} pp)!",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.25", fc="#F4F8FC", ec=PALETTE["blue_main"], lw=1.0),
    )
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, lbl in arms_b], fontsize=8.3)
    ax.set_ylabel("Zero-Error Certified Query Coverage (%)")
    ax.set_ylim(48.0, 126.0)
    ax.set_title("B. EXP2: 2D Min-Max Quadtree Dominates 1D Percolation Witnesses")
    ax.legend(loc="upper right", fontsize=7.6)

    # ------------------------------------------------------------------
    # Panel C: R005-EXP3 Burst-Erasure Causal Refresh Reversal vs 2B Velocity Byte
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    L_vals = s3["design"]["L"]
    uji_g3 = [100.0 * s3["UJI"]["stats"][str(L)]["G3"]["point"] for L in L_vals]
    uji_lo = [100.0 * (s3["UJI"]["stats"][str(L)]["G3"]["point"] - s3["UJI"]["stats"][str(L)]["G3"]["ci95"][0]) for L in L_vals]
    uji_hi = [100.0 * (s3["UJI"]["stats"][str(L)]["G3"]["ci95"][1] - s3["UJI"]["stats"][str(L)]["G3"]["point"]) for L in L_vals]

    culm_g3 = [100.0 * s3["CULM"]["stats"][str(L)]["G3"]["point"] for L in L_vals]
    culm_lo = [100.0 * (s3["CULM"]["stats"][str(L)]["G3"]["point"] - s3["CULM"]["stats"][str(L)]["G3"]["ci95"][0]) for L in L_vals]
    culm_hi = [100.0 * (s3["CULM"]["stats"][str(L)]["G3"]["ci95"][1] - s3["CULM"]["stats"][str(L)]["G3"]["point"]) for L in L_vals]

    xc = np.arange(len(L_vals))
    ax.errorbar(xc - 0.06, uji_g3, yerr=[uji_lo, uji_hi], fmt="-o", lw=2.3, ms=6.2, capsize=4, color=PALETTE["blue_main"], label="UJI Pen v2 (30 Writers, 1,440 Pairs)")
    ax.errorbar(xc + 0.06, culm_g3, yerr=[culm_lo, culm_hi], fmt="-s", lw=2.2, ms=6.0, capsize=4, color=PALETTE["teal"], label="PhysioNet CULM 3D (6 Subjects, 73 Pairs)")
    ax.axhline(5.0, ls=":", lw=1.6, color=PALETTE["red_strong"], label="Pre-registered Promotion Gate (+5.0%)")
    ax.axhline(0.0, ls="-", lw=1.1, color="#555555")

    ax.text(
        0.16,
        0.67,
        "2 B Quantized Velocity in 12 B Frame + IMM-KF Absorbs Drift:\n"
        f"L=16 Adaptive Gain G3: UJI {uji_g3[-1]:+.3f}% (LCB98.75 = -0.032%)\n"
        f"CULM {culm_g3[-1]:+.3f}% (LCB98.75 = -0.142%) << +5.0% Gate;\n"
        "16 B Recovery Slot: Zero-Feedback State Reset beats Variable-Lag Retx!",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFF9E6", ec=PALETTE["teal"], lw=1.0),
    )
    ax.set_xticks(xc)
    ax.set_xticklabels([f"L={L}\n({'IID' if L==1.25 else 'Burst'})" for L in L_vals], fontsize=8.8)
    ax.set_xlabel("Gilbert-Elliott Mean Burst Length L (Fixed Mean Erasure 20%)")
    ax.set_ylabel("Cumulative Trajectory MSE Reduction G3 (%)")
    ax.set_ylim(-3.8, 7.6)
    ax.set_title("C. EXP3: 2 B Velocity Companion Frame Eliminates Refresh Reversal")
    ax.legend(loc="upper right", fontsize=7.8)

    # ------------------------------------------------------------------
    # Panel D: R005-EXP4 Correlated-Subchannel Reversal vs Direct Answer Vector
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    rhos = s4["rhos"]
    r_k4 = s4["results"]["BTS_day_K4"]
    sem_curve = [100.0 * x["value"] for x in r_k4["header_2B"]["curves"]["StateAware_SemanticExtraction"]]
    trad_curve = [100.0 * x["value"] for x in r_k4["header_2B"]["curves"]["StateAware_Traditional_2Desc_UEP"]]
    fix_short = [100.0 * x for x in r_k4["Fixed_Repeat_ShortFacts"]["curve"]]
    fix_comp = [100.0 * x for x in r_k4["Fixed_Complementary_Disjoint"]["curve"]]
    fix_ans = [100.0 * x for x in r_k4["Fixed_DirectAnswerVector_Packed"]["curve"]]

    ax.plot(rhos, fix_ans, "-D", lw=2.5, ms=6.2, color=PALETTE["red_strong"], label="Fixed Direct-Answer Vector (24 B, Repeated)")
    ax.plot(rhos, fix_comp, "--", lw=1.9, color=PALETTE["teal"], label="Fixed Complementary Disjoint Rotations")
    ax.plot(rhos, sem_curve, "-o", lw=2.4, ms=6.2, color=PALETTE["blue_main"], label="State-Aware Semantic Extraction (2 B Header)")
    ax.plot(rhos, fix_short, ":", lw=1.8, color="#666666", label="Fixed Repeat Short Facts")

    ax.text(
        0.03,
        0.31,
        "476,928 Wire Packets Verified (Holdout 717 Aircraft Sealed):\n"
        "Semantic Extraction flips at rho>=0.4 (38.5% -> 49.6%),\n"
        "but Full Query-Answer Vector has H2=34.7b (K=4) / 58.7b (K=8)\n"
        "-> fits in 1 Packet (24-51 B <= 64 B), winning by +28.53 pp at rho=0.8!",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFF9E6", ec=PALETTE["red_strong"], lw=1.0),
    )
    ax.set_xticks(rhos)
    ax.set_xlabel("Subchannel Spatial Correlation Magnitude rho (Equal 50% Marginal Loss)")
    ax.set_ylabel("Post-Transmission Query Exact-Answer Rate (%)")
    ax.set_ylim(-1.0, 106.0)
    ax.set_title("D. EXP4: Sub-64 B Query-Answer Vector Crushes Subchannel Reversal")
    ax.legend(loc="upper left", ncol=1, fontsize=7.8)

    out_png = os.path.join(r005_dir, "figures", "fig_r005_diagnostic.png")
    out_pdf = os.path.join(r005_dir, "figures", "fig_r005_diagnostic.pdf")
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"SAVED_FIGURES: {out_png} and {out_pdf}")


if __name__ == "__main__":
    main()
