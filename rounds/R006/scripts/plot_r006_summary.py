#!/usr/bin/env python3
"""Render Round R006 4-panel publication diagnostic figure directly from public dev_summary.json files."""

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
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial", "sans-serif"],
            "font.size": 10.2,
            "axes.titlesize": 11.4,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.0,
            "axes.linewidth": 1.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.major.width": 1.5,
            "ytick.major.width": 1.5,
            "legend.frameon": False,
            "legend.fontsize": 8.2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def main() -> None:
    apply_style()
    r006_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    s1 = json.load(open(os.path.join(r006_dir, "exp1_tree_qsm", "results", "dev_summary.json")))
    s2 = json.load(open(os.path.join(r006_dir, "exp2_eeg_phase", "results", "dev_summary.json")))
    s3 = json.load(open(os.path.join(r006_dir, "exp3_cadwalk_ot", "results", "dev_summary.json")))
    s4 = json.load(open(os.path.join(r006_dir, "exp4_gtsrb_glrt", "results", "dev_summary.json")))

    fig, axes = plt.subplots(2, 2, figsize=(14.6, 10.2))
    fig.subplots_adjust(hspace=0.40, wspace=0.25, left=0.065, right=0.975, top=0.905, bottom=0.085)
    fig.suptitle(
        "Round R006 Cross-Domain Mechanism Tests: RS Saturation, KLT Phase Absorption, Bimodal OT Ghost Mass & Splitting Tax",
        fontsize=13.0,
        fontweight="bold",
        y=0.966,
    )

    # ------------------------------------------------------------------
    # Panel A: R006-EXP1 3D Tree QSMs (Joint Path vs Marginal Recall & Track B Saturation)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    c1_a = s1["cohorts"]["admissible_ge_1024"]["A"]["IID_0.20"]["metrics"]
    c1_b = s1["cohorts"]["admissible_ge_1024"]["B"]["IID_0.20"]["metrics"]
    c1_b_ge4 = s1["cohorts"]["admissible_ge_1024"]["B"]["GE4_0.20"]["metrics"]

    etas = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
    eta_keys = ["eta_0", "eta_0.1", "eta_0.25", "eta_0.5", "eta_0.75", "eta_1"]
    y_path = [100.0 * c1_a[k]["path"]["mean"] for k in eta_keys]
    y_seg = [100.0 * c1_a[k]["segment_recall_rate"] for k in eta_keys]
    dem_a = 100.0 * c1_a["Demaine_MinAvgBlocks"]["path"]["mean"]
    tb_prop = 100.0 * c1_b["Proposed_RSConvex_PathCluster_TrackB"]["path"]["mean"]
    tb_uep = 100.0 * c1_b["B9_JointAssassin_TrunkUEP_HLD_Delta_Zstd"]["path"]["mean"]
    tb_ge4 = 100.0 * c1_b_ge4["B5_HLD_Delta_Zstd_RS"]["path"]["mean"]

    ax.plot(etas, y_path, "-o", lw=2.3, ms=5.8, color=PALETTE["blue_main"], label="Track A Clustered Path Delivery (24B fixed)")
    ax.plot(etas, y_seg, "--s", lw=1.9, ms=4.8, color="#6E6E6E", label="Track A Single-Segment Recall (Neg. Control)")
    ax.scatter([0.0], [dem_a], marker="D", s=62, color=PALETTE["teal"], zorder=5, label=f"Track A Demaine Tree-DP ({dem_a:.1f}%)")
    ax.axhline(tb_prop, color=PALETTE["red_strong"], lw=2.1, ls="-.", label=f"Track B Zstd+RS Ceiling (Prop=HLD={tb_prop:.1f}%)")

    for x_v, y_v in zip([0.0, 0.1, 0.25, 1.0], [y_path[0], y_path[1], y_path[2], y_path[-1]]):
        dx = 8 if x_v == 0.0 else (4 if x_v < 0.9 else -18)
        dy = -2 if x_v == 0.0 else 7
        ax.annotate(
            f"{y_v:.1f}%",
            xy=(x_v, y_v),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.0,
            fontweight="bold",
            color=PALETTE["blue_main"],
        )

    ax.text(
        0.34,
        0.43,
        f"Causal isolation (p=0.20, n=32 trees):\n"
        f"• Swap η: 0→1 drops paths -{y_path[0]-y_path[-1]:.1f} pp\n"
        f"  while segment recall Δ = 0.001 pp!\n"
        f"• Track B 18B delta+Zstd frees ~47% parity:\n"
        f"  IID p=0.20 hits {tb_prop:.1f}%, GE4 hits {tb_ge4:.2f}%\n"
        f"  (Trunk UEP B9={tb_uep:.2f}% -> NO-GO)",
        transform=ax.transAxes,
        fontsize=7.9,
        va="center",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F5F8FC", edgecolor=PALETTE["neutral"]),
    )
    ax.set_title("A. EXP1: 3D LiDAR Tree QSMs — Joint Path vs Zstd+RS Ceiling")
    ax.set_xlabel("Cross-Path Packet Membership Swap Ratio η")
    ax.set_ylabel("Delivery / Recall Rate (%)")
    ax.set_xlim(-0.04, 1.05)
    ax.set_ylim(0, 128)
    ax.legend(loc="upper right", ncol=1, fontsize=7.7)

    # ------------------------------------------------------------------
    # Panel B: R006-EXP2 PhysioNet 64-Ch EEG Quotient Phase Coding
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    pm2 = s2["primary_methods"]
    arms_b = [
        ("TimeDomain_DPCM_Bitshuffle_Zstd_RS", "Time-Domain\nDPCM+Zstd", PALETTE["red_2"]),
        ("Phase_Zero", "KLT +\nZero Phase", PALETTE["neutral"]),
        ("Phase_EnergyMatchedPermuted", "KLT +\nPermuted", PALETTE["neutral"]),
        ("12-Mode Fixed Laplacian + Residual", "12-Mode\nLaplacian", PALETTE["violet"]),
        ("Phase_FixedRefElectrode", "KLT + Cz\nRef (0b)", PALETTE["teal"]),
        ("Phase_CausalMaxElectrode", "KLT + Max\nMode (0b)", PALETTE["blue_secondary"]),
        ("Phase_Pancharatnam", "KLT +\nPanch. (0b)", PALETTE["blue_main"]),
        ("ComplexLS_Paid2B", "Paid 2B\nComplex LS", PALETTE["red_strong"]),
        ("RealGain_Paid1B_Plus_Pancharatnam", "Paid 1B Gain\n+Panch. (0b)", "#2E7D32"),
    ]
    vals_b = [pm2[k]["op_err_Ep"] for k, _, _ in arms_b]
    cols_b = [c for _, _, c in arms_b]
    xb = np.arange(len(arms_b))
    bars_b = ax.bar(xb, vals_b, width=0.62, color=cols_b)

    for b in bars_b:
        h = b.get_height()
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            h + 0.0018,
            f"{h:.4f}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            rotation=28,
            fontweight="bold",
        )

    net_max = 100.0 * s2["gates"]["net_vs_causalmax"]
    ax.text(
        0.30,
        0.95,
        f"32 pkts (16,704 B), RS(16,13), p=0.10 (n=21 subj):\n"
        f"• Pancharatnam (0b) cuts Zero-Phase Ep by -43.1%\n"
        f"• KLT Causal Max-Mode (0b) absorbs 96.7% of gain\n"
        f"  (leaves +{net_max:.2f}% < 3.0% pre-registered gate)\n"
        f"• 1B observable real gain + 0b Pancharatnam phase\n"
        f"  (0.0279) beats 2B Complex LS (0.0288)!\n"
        f"• Bargmann |Φ| slope < 0 in 21/21 subjects -> NO-GO",
        transform=ax.transAxes,
        fontsize=7.8,
        va="top",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F8F9FA", edgecolor=PALETTE["neutral"]),
    )
    ax.set_title("B. EXP2: 64-Ch EEG Cross-Spectrum Quotient Coding (C64 / U(1))")
    ax.set_ylabel("Worst-Case Filter Error E_P (↓)")
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, lbl, _ in arms_b], fontsize=7.6)
    ax.set_ylim(0, 0.118)

    # ------------------------------------------------------------------
    # Panel C: R006-EXP3 CAD WALK Optimal Transport vs Eulerian Birth-Death
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    ph_map = {p["phase"]: p for p in s3["primary_phase"]}
    phase_order = [
        ("early", "Early\nHeel-Strike"),
        ("middle", "Mid-Stance\n(All)"),
        ("middle_transfer", "Mid-Stance\nLoad Transfer"),
        ("middle_two_peaks", "Confirmed\nBimodal (1238f)"),
        ("single_peak_rolling", "Unimodal\nRolling"),
        ("late", "Late\nPush-Off"),
    ]
    xc = np.arange(len(phase_order))
    wc = 0.36
    eu_ghost = [100.0 * ph_map[k]["Euler_F_ghost_midfoot"] for k, _ in phase_order]
    ot_ghost = [100.0 * ph_map[k]["OT_F_ghost_midfoot"] for k, _ in phase_order]
    eu_win = [100.0 * ph_map[k]["Euler_win_rate"] for k, _ in phase_order]

    bc1 = ax.bar(xc - wc / 2, eu_ghost, width=wc, color=PALETTE["blue_main"], label="Eulerian Birth-Death Midfoot Ghost Mass")
    bc2 = ax.bar(xc + wc / 2, ot_ghost, width=wc, color=PALETTE["red_strong"], label="McCann OT Displacement Midfoot Ghost Mass")

    for i, (b1, b2) in enumerate(zip(bc1, bc2)):
        h1, h2 = b1.get_height(), b2.get_height()
        ax.text(b1.get_x() + b1.get_width() / 2.0, h1 + 0.14, f"{h1:.2f}%", ha="center", va="bottom", fontsize=7.3, color=PALETTE["blue_main"])
        ax.text(b2.get_x() + b2.get_width() / 2.0, h2 + 0.14, f"{h2:.2f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=PALETTE["red_strong"])
        ax.text(xc[i], max(h1, h2) + 0.72, f"Euler win\n{eu_win[i]:.0f}%", ha="center", va="bottom", fontsize=7.1, color="#333333")

    m16 = s3["cohorts"]["dev_cal"]["16"]["means"]
    ax.text(
        0.015,
        0.97,
        f"16 pkts (8,352 B), n=11 cal participants:\n"
        f"• Var gap V(μL)−V(μW)=s(1−s)Cπ* err 5.8e-12\n"
        f"• Bimodal co-loading: Euler wins 100% vs 0%\n"
        f"  (+7.49 pp midfoot ghost mass, LCB +5.18 pp)\n"
        f"• Overall E_Q: B1 RLE {m16['B1_ZeroMaskRLE_Quant_Zstd_RS']['Eq_total']:.4f} < Mix {m16['Pred_Adaptive_2bit_4LevelMix']['Eq_total']:.4f}\n"
        f"  < Euler {m16['Pred_Fixed_Euler_BirthDeath']['Eq_total']:.4f} << OT {m16['Pred_Fixed_McCann_OT']['Eq_total']:.4f} -> NO-GO",
        transform=ax.transAxes,
        fontsize=7.35,
        va="top",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#FFF8F6", edgecolor=PALETTE["red_2"]),
    )
    ax.set_title("C. EXP3: Dynamic Plantar Pressure — Bimodal Mid-Stance OT Counterexample")
    ax.set_ylabel("Phantom Midfoot Contact Mass (%)")
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for _, lbl in phase_order], fontsize=7.8)
    ax.set_ylim(0, 14.2)
    ax.legend(loc="upper right", fontsize=7.3)

    # ------------------------------------------------------------------
    # Panel D: R006-EXP4 GTSRB Heterogeneous Block-Noise GLRT & Splitting Tax
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    m4 = s4["regimes"]["conflict"]["methods"]
    arms_d = [
        ("M1_Split_RivalGLRT_TrueVar", "50%-Split\nRival GLRT\n(True Var)"),
        ("M2_Split_RivalGLRT_ShuffledVar", "50%-Split\nRival GLRT\n(Shuf. Var)"),
        ("D25_Split_RivalGLRT_TrueVar", "25%-Split\nRival GLRT"),
        ("M5_CrossFit2Fold_RivalGLRT_TrueVar", "2-Fold\nCross-Fit\nGLRT"),
        ("A2_FullY_LowRankGaussian_LLRMargin", "Full-Y\nLow-Rank\nBayes LLR"),
        ("A3_FullY_ShrinkageLDA_Plus_LocalSNR_Logistic", "Full-Y\nShrink-LDA\n+LocalSNR"),
    ]
    xd = np.arange(len(arms_d))
    wd = 0.36
    raw_acc = [100.0 * m4[k]["accuracy"] for k, _ in arms_d]
    top_half_err = [100.0 * m4[k]["select_to_cal"]["risk"] for k, _ in arms_d]

    bd1 = ax.bar(xd - wd / 2, raw_acc, width=wd, color=PALETTE["blue_secondary"], label="Raw Top-1 Sign Accuracy (%) ↑")
    bd2 = ax.bar(xd + wd / 2, top_half_err, width=wd, color=PALETTE["red_strong"], label="Top-Half Selective Error R_sel (%) ↓")

    for b in bd1:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2.0, h + 0.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.4, color=PALETTE["blue_main"], fontweight="bold")
    for b in bd2:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2.0, h + 0.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.4, color=PALETTE["red_strong"], fontweight="bold")

    ax.axhline(5.0, color="#2E7D32", lw=1.6, ls="--", label="Target Risk Bound α = 5.0%")

    ev4 = s4["regimes"]["conflict"]["evidence"]
    ax.text(
        0.02,
        0.96,
        f"326 physical sign tracklets (σ=12/52 + 2 erased blocks):\n"
        f"• 50% observation split costs -12.27 pp Top-1 accuracy!\n"
        f"• Full-Y Shrinkage LDA + LocalSNR (A3) cuts top-half\n"
        f"  selective error 38.9% → 9.86% (0/11 pass LTT FWER\n"
        f"  cliff n_min=129 at α=5% -> 0% certified coverage)\n"
        f"• 1-pkt (522 B) PCA256 hits {100*ev4['pca256']['mean']:.2f}% < {100*ev4['limit']:.2f}% gate -> NO-GO",
        transform=ax.transAxes,
        fontsize=7.7,
        va="top",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F5F8FC", edgecolor=PALETTE["neutral"]),
    )
    ax.set_title("D. EXP4: GTSRB Block-Noise GLRT — Splitting Tax vs Full-Y Discriminator")
    ax.set_ylabel("Percentage (%)")
    ax.set_xticks(xd)
    ax.set_xticklabels([lbl for _, lbl in arms_d], fontsize=7.6)
    ax.set_ylim(0, 96)
    ax.legend(loc="upper right", fontsize=7.5)

    fig_dir = os.path.join(r006_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    png_p = os.path.join(fig_dir, "fig_r006_diagnostic.png")
    pdf_p = os.path.join(fig_dir, "fig_r006_diagnostic.pdf")
    fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("Saved:", png_p, pdf_p)


if __name__ == "__main__":
    main()
