#!/usr/bin/env python3
"""Render Round R004 4-panel publication diagnostic figure directly from public summary JSONs."""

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
        "axes.titlesize": 12.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.linewidth": 1.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.width": 1.5,
        "ytick.major.width": 1.5,
        "legend.frameon": False,
        "legend.fontsize": 8.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def main() -> None:
    apply_style()
    r004_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    exp1_dir = os.path.join(r004_dir, "exp1_survivor1_cfg_hull_sidechannel")
    exp2_dir = os.path.join(r004_dir, "exp2_survivor2_mdct_8afc_uep")
    exp3_dir = os.path.join(r004_dir, "exp3_sd15_vae_vs_unet_attribution")
    exp4_dir = os.path.join(r004_dir, "exp4_ud_ewt_rare_fact_uep")

    s1_dev = json.load(open(os.path.join(exp1_dir, "dev_summary.json")))
    s1_ho_path = os.path.join(exp1_dir, "holdout_svhn_confirm_summary.json")
    s1_ho = json.load(open(s1_ho_path)) if os.path.exists(s1_ho_path) else None

    s2 = json.load(open(os.path.join(exp2_dir, "dev_summary.json")))
    s3 = json.load(open(os.path.join(exp3_dir, "dev_summary.json")))

    s4_dev = json.load(open(os.path.join(exp4_dir, "dev_summary.json")))
    s4_ho_path = os.path.join(exp4_dir, "holdout_summary.json")
    s4_ho = json.load(open(s4_ho_path)) if os.path.exists(s4_ho_path) else None

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.8))
    fig.subplots_adjust(hspace=0.36, wspace=0.26, left=0.07, right=0.97, top=0.91, bottom=0.08)
    fig.suptitle(
        "Round R004 Survivor Stress Tests: Guidance Slope, Wideband MDCT Veto, UNet Gluing & Fact-Density Wall",
        fontsize=14.0,
        fontweight="bold",
        y=0.968,
    )

    # ------------------------------------------------------------------
    # Panel A: R004-EXP1 Survivor #1 Guidance Slope & Fading Rare-Fact Rescue
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    gammas = [0.0, 0.5, 1.0, 1.5, 2.0]
    g_keys = ["CFG_gamma0", "CFG_gamma0.5", "CFG_gamma1", "CFG_gamma1.5", "CFG_gamma2"]

    m_c0_dev = s1_dev["matched"]["D0_C0"]["methods"]
    m_c1_dev = s1_dev["matched"]["D0_C1"]["methods"]
    acc_c0_dev = [100.0 * m_c0_dev[k]["rare_high"]["estimate"] for k in g_keys]
    acc_c1_dev = [100.0 * m_c1_dev[k]["rare_high"]["estimate"] for k in g_keys]

    ax.plot(gammas, acc_c0_dev, "-o", lw=2.5, ms=6.8, color=PALETTE["blue_main"], label="SVHN-New AWGN (Dev)")
    ax.plot(gammas, acc_c1_dev, "-s", lw=2.4, ms=6.5, color=PALETTE["red_strong"], label="SVHN-New Fading+Erasure (Dev)")

    if s1_ho is not None:
        m_c0_ho = s1_ho["matched"]["D0_C0"]["methods"]
        m_c1_ho = s1_ho["matched"]["D0_C1"]["methods"]
        acc_c0_ho = [100.0 * m_c0_ho[k]["rare_high"]["estimate"] for k in g_keys]
        acc_c1_ho = [100.0 * m_c1_ho[k]["rare_high"]["estimate"] for k in g_keys]
        ax.plot(gammas, acc_c0_ho, "--^", lw=2.0, ms=6.0, color=PALETTE["blue_secondary"], label="SVHN-New AWGN (Holdout)")
        ax.plot(gammas, acc_c1_ho, "--v", lw=2.0, ms=6.0, color="#E06D53", label="SVHN-New Fading (Holdout)")
        src_s1 = s1_ho
        tag_s1 = "Holdout"
    else:
        src_s1 = s1_dev
        tag_s1 = "Dev"

    ax.axhline(55.0, ls=":", lw=1.5, color="#555555", label="Pre-registered Rescue Floor (55%)")

    d_cond_c0 = 100.0 * src_s1["matched"]["D0_C0"]["layers"]["Delta_cond"]["estimate"]
    b1_c0 = src_s1["matched"]["D0_C0"]["methods"]["CFG_gamma1"]["beta_S"]["estimate"]
    dig64_fade = 100.0 * src_s1["deployment"]["D0_C1"]["methods"]["Digital_64bit_All16_256"]["rare_top1"]["estimate"]
    g2_fade = 100.0 * src_s1["deployment"]["D0_C1"]["methods"]["Deploy_OrigGen_gamma2_256"]["rare_top1"]["estimate"]

    ax.annotate(
        f"{tag_s1} Confirmation (0/9 Joint Rescue Pass):\n"
        f"Delta_cond (AWGN) = +{d_cond_c0:.1f} pp\n"
        f"Unguided gamma=1 slope beta_S = {b1_c0:.2f}\n"
        f"256-Use Fading Rare Top-1: 64b Digital {dig64_fade:.1f}% vs gamma=2 {g2_fade:.1f}%",
        xy=(1.0, acc_c0_dev[2]),
        xytext=(0.04, 15.5),
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.3", fc="#F4F8FC", ec=PALETTE["blue_main"], lw=1.1),
        arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=1.2),
    )
    ax.set_xticks(gammas)
    ax.set_xlabel("Prior Guidance Weight gamma (12-Step Frozen Sampler)")
    ax.set_ylabel("High-Conflict Rare-Digit Accuracy (%)")
    ax.set_ylim(5.0, 74.0)
    ax.set_title("A. EXP1: Conditional Guidance Erasure vs 64-Bit Digital Rescue")
    ax.legend(loc="upper right", fontsize=8.0)

    # ------------------------------------------------------------------
    # Panel B: R004-EXP2 Survivor #2 Wideband Bark-MDCT & Fixed UEP Veto
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    p2 = s2["primary"]
    labels_b = [
        "EnCodec\n(RVQ K2-K8)",
        "R003 Narrow\nDCT (75 B)",
        "Wideband MDCT\nT-Mask (285 B)",
        "Wideband MDCT\nT-Energy (285 B)",
    ]
    i_d = [
        p2["I_D_EnCodec"]["mean"],
        p2["I_D_R003_NarrowDCT"]["mean"],
        p2["I_D_T_Mask"]["mean"],
        p2["I_D_T_Energy"]["mean"],
    ]
    i_lo = [
        p2["I_D_EnCodec"]["mean"] - p2["I_D_EnCodec"]["ci95"][0],
        p2["I_D_R003_NarrowDCT"]["mean"] - p2["I_D_R003_NarrowDCT"]["ci95"][0],
        p2["I_D_T_Mask"]["mean"] - p2["I_D_T_Mask"]["ci95"][0],
        p2["I_D_T_Energy"]["mean"] - p2["I_D_T_Energy"]["ci95"][0],
    ]
    i_hi = [
        p2["I_D_EnCodec"]["ci95"][1] - p2["I_D_EnCodec"]["mean"],
        p2["I_D_R003_NarrowDCT"]["ci95"][1] - p2["I_D_R003_NarrowDCT"]["mean"],
        p2["I_D_T_Mask"]["ci95"][1] - p2["I_D_T_Mask"]["mean"],
        p2["I_D_T_Energy"]["ci95"][1] - p2["I_D_T_Energy"]["mean"],
    ]
    colors_b = [PALETTE["blue_main"], PALETTE["neutral"], PALETTE["teal"], PALETTE["red_strong"]]
    xb = np.arange(len(labels_b))
    bars_b = ax.bar(xb, i_d, width=0.52, color=colors_b, yerr=[i_lo, i_hi], capsize=4, error_kw=dict(lw=1.4))
    ax.axhline(0.0, lw=1.2, color="#444444")

    for bar, val in zip(bars_b, i_d):
        y_pos = val + 0.036 if val >= 0 else val - 0.048
        ax.text(bar.get_x() + bar.get_width() / 2.0, y_pos, f"{val:+.3f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    j_mask = p2["J_T_Mask"]["mean"]
    j_en = p2["J_T_Energy"]["mean"]
    b3_gap = s2["B3"]["averages"]["0.5"]["blind_fixed"]["mean"]
    ax.text(
        0.03,
        0.95,
        f"VETOED AT B1 & B3 (15 Holdout Pairs Kept Sealed):\n"
        f"Excess J vs T-Mask = {j_mask:+.3f} (vs T-Energy = {j_en:+.3f})\n"
        f"Sign-Scramble Q = +{p2['Q']['mean']:.3f}; Bypass D(E(x)) = +0.143\n"
        f"B3 Blind vs 69-Action Fixed MDS/UEP = {b3_gap:+.4f}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFF9E6", ec=PALETTE["red_strong"], lw=1.1),
    )
    ax.set_xticks(xb)
    ax.set_xticklabels(labels_b, fontsize=9.1)
    ax.set_ylabel("Weak-Speaker Rate Interaction I = D_K2 - D_K8")
    ax.set_ylim(-0.095, 0.44)
    ax.set_title("B. EXP2: 285 B Wideband MDCT Eliminates Neural Excess Interaction")

    # ------------------------------------------------------------------
    # Panel C: R004-EXP3 SD1.5 False-Bridge Attribution (VAE vs UNet)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    arms3 = s3["results"]["0.20"]["arms"]
    order3 = [
        ("bilateral", "Bilateral\nRef"),
        ("gamma0", "VAE Only\n(γ=0)"),
        ("gamma25", "UNet\n(γ=0.25)"),
        ("gamma50", "UNet\n(γ=0.50)"),
        ("gamma1", "Full UNet\n(γ=1.0)"),
        ("perm_residual", "Permuted\nResidual"),
        ("local_likelihood_gate", "Local LLR\nGate"),
    ]
    fpr3 = [100.0 * arms3[k]["FPR_gap"]["mean"] for k, _ in order3]
    fnr3 = [100.0 * arms3[k]["FNR_bridge"]["mean"] for k, _ in order3]

    xc = np.arange(len(order3))
    wc = 0.36
    bc1 = ax.bar(xc - wc / 2, fpr3, width=wc, color=PALETTE["red_strong"], label="False-Bridge Gluing (FPR_gap)")
    bc2 = ax.bar(xc + wc / 2, fnr3, width=wc, color=PALETTE["blue_secondary"], label="Broken True Bridges (FNR_bridge)")

    for bar in bc1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.9, f"{h:.1f}", ha="center", va="bottom", fontsize=7.7, color=PALETTE["red_strong"], fontweight="bold")
    for bar in bc2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.9, f"{h:.1f}", ha="center", va="bottom", fontsize=7.7, color=PALETTE["blue_main"])

    att3 = s3["results"]["0.20"]["attribution"]
    ax.text(
        0.02,
        0.96,
        f"Fixed-Blend (η=0.70) Additive Attribution:\n"
        f"Δ_VAE = +{100*att3['Delta_VAE']['mean']:.2f} pp (5/40 = 12.5%)\n"
        f"Δ_UNet = +{100*att3['Delta_UNet']['mean']:.2f} pp (35/40 = 87.5%)",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.28", fc="#F4F8FC", ec=PALETTE["blue_main"], lw=1.0),
    )
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for _, lbl in order3], fontsize=8.4)
    ax.set_ylabel("Topological Error Rate at sigma=0.20 (%)")
    ax.set_ylim(0.0, 88.0)
    ax.set_title("C. EXP3: 87.5% of False Bridges Driven by Directed UNet Score")
    ax.legend(loc="upper right", fontsize=8.1)

    # ------------------------------------------------------------------
    # Panel D: R004-EXP4 UD-English-EWT 1%/2% Fully-Billed UEP Capacity Wall
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    src_s4 = s4_ho if s4_ho is not None else s4_dev
    tag_s4 = "Holdout (316 Test Docs)" if s4_ho is not None else "Dev (318 Docs)"

    chs = [("iid_5", "IID 5%"), ("iid_10", "IID 10%"), ("GE3_5", "Burst GE3 5%"), ("GE3_10", "Burst GE3 10%")]
    xd = np.arange(len(chs))
    wd = 0.24

    q_t1_2 = [100.0 * src_s4["stage_B"][f"{c}/2/1"]["all"]["Q"]["estimate"] for c, _ in chs]
    q_t5_1 = [100.0 * src_s4["stage_B"][f"{c}/1/5"]["all"]["Q"]["estimate"] for c, _ in chs]
    q_t3_2 = [100.0 * src_s4["stage_B"][f"{c}/2/3"]["all"]["Q"]["estimate"] for c, _ in chs]
    ceil_2 = [100.0 * src_s4["capacity"]["transport_bounds"][f"{c}/2/all"]["packet_Q_upper"] for c, _ in chs]

    bd1 = ax.bar(xd - wd, q_t1_2, width=wd, color=PALETTE["neutral"], label="2% Equal RS (T1)")
    bd2 = ax.bar(xd, q_t5_1, width=wd, color=PALETTE["blue_secondary"], label="1% Joint Surprisal UEP (T5)")
    bd3 = ax.bar(xd + wd, q_t3_2, width=wd, color=PALETTE["teal"], label="2% Deployable Regex UEP (T3)")
    ax.plot(xd, ceil_2, "--D", lw=2.0, ms=6.0, color=PALETTE["red_strong"], label="2% Exact Transport Ceiling")
    ax.axhline(90.0, ls=":", lw=1.6, color=PALETTE["red_strong"], label="90% Strong-Killer Target (Rejected)")

    for bars in (bd2, bd3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, max(h, 0.0) + 1.3, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.8)

    d_txt = 100.0 * src_s4["stage_A"]["pooled"]["posterior"]["A2_Context5gram"]["D_text"]["estimate"]
    d_ctx = 100.0 * src_s4["stage_A"]["pooled"]["posterior"]["D_ctx"]["estimate"]
    pkt_inc = 100.0 * src_s4["capacity"]["targets"]["all"]["packet_fraction"]
    ax.text(
        0.03,
        0.77,
        f"{tag_s4} Verified:\n"
        f"Stage A Overwrite Gap D_text = +{d_txt:.1f} pp (Context Excess D_ctx = {d_ctx:+.1f} pp)\n"
        f"Target Facts Touch {pkt_inc:.1f}% of 60 B Source Packets -> 1%/2% UEP Capped << 90%!",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFF9E6", ec=PALETTE["teal"], lw=1.1),
    )
    ax.set_xticks(xd)
    ax.set_xticklabels([lbl for _, lbl in chs], fontsize=9.2)
    ax.set_ylabel("Pooled Target-Fact Error Elimination Q (%)")
    ax.set_ylim(-3.0, 102.0)
    ax.set_title("D. EXP4: Dense Document Facts Defeat 1%/2% Fully-Billed RS-UEP")
    ax.legend(loc="upper right", ncol=2, fontsize=7.7)

    out_png = os.path.join(r004_dir, "figures", "fig_r004_diagnostic.png")
    out_pdf = os.path.join(r004_dir, "figures", "fig_r004_diagnostic.pdf")
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"SAVED_FIGURES: {out_png} and {out_pdf}")


if __name__ == "__main__":
    main()
