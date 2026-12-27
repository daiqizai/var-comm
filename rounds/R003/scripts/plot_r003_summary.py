#!/usr/bin/env python3
"""Render Round R003 4-panel publication diagnostic figure directly from dev_summary.json files."""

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
        "font.size": 11,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.linewidth": 1.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.width": 1.5,
        "ytick.major.width": 1.5,
        "legend.frameon": False,
        "legend.fontsize": 9.3,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def main() -> None:
    apply_style()
    r003_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    with open(os.path.join(r003_dir, "exp1_encodec_weak_source_swallowing", "dev_summary.json"), "r") as f:
        s1 = json.load(f)
    with open(os.path.join(r003_dir, "exp2_bsds_snr_review_quota", "dev_summary.json"), "r") as f:
        s2 = json.load(f)
    with open(os.path.join(r003_dir, "exp3_bsds_burst_sla_envelope", "dev_summary.json"), "r") as f:
        s3 = json.load(f)
    with open(os.path.join(r003_dir, "exp4_sd15_topological_catastrophe", "dev_summary.json"), "r") as f:
        s4 = json.load(f)

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.6))
    fig.subplots_adjust(hspace=0.36, wspace=0.27, left=0.07, right=0.97, top=0.91, bottom=0.08)
    fig.suptitle(
        "Round R003 Counter-Intuitive Anomalies & Killer-Baseline Stress Tests (Zero Holdout Leakage)",
        fontsize=14.5,
        fontweight="bold",
        y=0.968,
    )

    # ------------------------------------------------------------------
    # Panel A: R003-EXP1 Frozen EnCodec Role-Swap Weak-Source Swallowing
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    sirs = [-6, -12, -18, -24]
    gm1 = s1["overall"]["grid_means"]
    d_n2 = [gm1[str(s)]["neural_2"]["D"] for s in sirs]
    d_n8 = [gm1[str(s)]["neural_8"]["D"] for s in sirs]
    d_c2 = [gm1[str(s)]["deadzone_2"]["D"] for s in sirs]
    d_c8 = [gm1[str(s)]["deadzone_8"]["D"] for s in sirs]
    d_awgn = [gm1[str(s)]["awgn_2"]["D"] for s in sirs]

    x_idx = np.arange(len(sirs))
    ax.plot(x_idx, d_n2, "-o", lw=2.5, ms=7, color=PALETTE["red_strong"], label="EnCodec K=2 (1.5 kbps, 375 B)")
    ax.plot(x_idx, d_n8, "-s", lw=2.4, ms=6.5, color=PALETTE["blue_main"], label="EnCodec K=8 (6.0 kbps, 1500 B)")
    ax.plot(x_idx, d_c8, "--^", lw=2.0, ms=6, color=PALETTE["teal"], label="Block DCT-IV High (1500 B)")
    ax.plot(x_idx, d_c2, ":v", lw=2.0, ms=6, color=PALETTE["violet"], label="Block DCT-IV Low (375 B)")
    ax.plot(x_idx, d_awgn, "-.", lw=1.6, color="#666666", label="Matched-MSE AWGN Null")

    i7_mean = s1["overall"]["primary"]["I_7"]["mean"]
    i7_ci = s1["overall"]["primary"]["I_7"]["ci95"]
    d2_18 = s1["overall"]["primary"]["D_2_neural"]["mean"]
    ax.annotate(
        f"-18 dB Primary Test:\n"
        f"D2 = +{d2_18:.3f}\n"
        f"I7 = +{i7_mean:.3f} [{i7_ci[0]:.3f}, {i7_ci[1]:.3f}]\n"
        f"(Mechanism PASS; 2/4 sub-gates miss)",
        xy=(2, d_n2[2]),
        xytext=(1.32, 0.075),
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFF9E6", ec=PALETTE["red_strong"], lw=1.1),
        arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=1.3),
    )
    ax.set_xticks(x_idx)
    ax.set_xticklabels([f"{s} dB" for s in sirs])
    ax.set_xlabel("Weak-to-Strong Speaker SIR (alpha_dB)")
    ax.set_ylabel("Role-Swap Gain Gap D = G_strong - G_weak")
    ax.set_ylim(-0.04, 0.56)
    ax.set_title("A. EXP1: Neural RVQ Nonlinear Weak-Speaker Swallowing")
    ax.legend(loc="upper left", ncol=1, fontsize=8.4)

    # ------------------------------------------------------------------
    # Panel B: R003-EXP2 BSDS300 Multi-Human Ambiguity & Review Quota
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    snrs_2 = [-18, -12, -6, 0, 6, 12, 18]
    chow = s2["chow"]
    abstain_pct = [100.0 * chow[str(k)]["abstention_rate"] for k in snrs_2]
    var_in = [100.0 * chow[str(k)]["cal_variance_inside"] for k in snrs_2]
    var_out = [100.0 * chow[str(k)]["cal_variance_outside"] for k in snrs_2]

    ax.plot(snrs_2, abstain_pct, "-o", lw=2.5, ms=6.5, color=PALETTE["blue_main"], label="Chow Abstention Rate (c=0.20)")
    ax.plot(snrs_2, var_in, "--s", lw=2.1, ms=5.8, color=PALETTE["red_strong"], label="Human Label Variance (Abstained ×100)")
    ax.plot(snrs_2, var_out, ":^", lw=1.9, ms=5.5, color=PALETTE["teal"], label="Human Label Variance (Answered ×100)")

    rev_real = s2["review"].get("real_0.05", None)
    if rev_real is None:
        # fallback lookup
        for k_rev, v_rev in s2["review"].items():
            if "real" in k_rev and "0.05" in k_rev:
                rev_real = v_rev
                break
    dm_est = 100.0 * rev_real["delta_mono"]["estimate"]
    dm_lcb = 100.0 * rev_real["delta_mono"]["lcb95"]
    sh_est = 100.0 * rev_real["share_H"]["estimate"]

    ax.annotate(
        f"5% Scarce Real-Human Review:\n"
        f"+12 dB Quota Share = {sh_est:.1f}%\n"
        f"Risk Gain = +{dm_est:.3f} pp (LCB +{dm_lcb:.3f} pp)\n"
        f"Fails > +0.200 pp MMI (37.4% human-disagreement loss)",
        xy=(-6, abstain_pct[2]),
        xytext=(-17.2, 9.2),
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.3", fc="#F4F8FC", ec=PALETTE["blue_main"], lw=1.1),
        arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=1.2),
    )
    ax.set_xticks(snrs_2)
    ax.set_xlabel("Feature Subchannel Physical SNR (dB)")
    ax.set_ylabel("Percentage / Scaled Variance (%)")
    ax.set_ylim(0.0, 26.5)
    ax.set_title("B. EXP2: Ambiguity Discovery vs Imperfect Human Review")
    ax.legend(loc="upper right", fontsize=8.5)

    # ------------------------------------------------------------------
    # Panel C: R003-EXP3 3x3 Dual-PSNR SLA Burst-vs-Independent Envelope
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    # Extract 3x3 matrix of D_5 and sim LCB from s3
    coarse_grid = [26, 28, 30]
    fine_grid = [32, 34, 36]
    d5_mat = np.zeros((3, 3))
    lcb_mat = np.zeros((3, 3))

    cells_obj = s3["psnr"]
    for i, c_db in enumerate(coarse_grid):
        for j, f_db in enumerate(fine_grid):
            cell = cells_obj[f"{c_db}/{f_db}"]
            d5_mat[i, j] = float(cell["D_5"]["mean"])
            lcb_mat[i, j] = float(cell["lcb95_sim"])

    im = ax.imshow(d5_mat, cmap="Blues", vmin=-0.01, vmax=0.105, aspect="auto")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Envelope Utility Gain D5 (Burst - Ind)")

    for i in range(3):
        for j in range(3):
            val = d5_mat[i, j]
            lcb_v = lcb_mat[i, j]
            txt_color = "white" if val > 0.062 else "#1A1A1A"
            sub = f"\n(simLCB {lcb_v:+.3f})" if not np.isnan(lcb_v) else ""
            ax.text(j, i, f"D5={val:+.3f}{sub}", ha="center", va="center", color=txt_color, fontsize=9.0, fontweight="bold")

    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["32 dB", "34 dB", "36 dB"])
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(["26 dB", "28 dB", "30 dB"])
    ax.set_xlabel("Fine-Precision PSNR Target (weight 0.80)")
    ax.set_ylabel("Coarse-Precision PSNR Target (weight 0.20)")
    ax.set_title("C. EXP3: Burst vs Ind Envelope (0/4 2×2 Blocks Pass >0.05)")

    # ------------------------------------------------------------------
    # Panel D: R003-EXP4 SD1.5 Prior vs Classical Filters Topology Flip
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    arms4 = s4["results"]["0.20"]["topology"]["1.0"]

    arm_order = [
        ("Noisy", "Noisy\n(14.8 dB)"),
        ("Killer-Matched-Gaussian", "Matched\nGaussian"),
        ("Killer-Matched-Bilateral", "Matched\nBilateral"),
        ("Learned-SD15-Prior", "Frozen\nSD1.5 Prior"),
        ("Receiver-Bottleneck-SafeStep", "Receiver\nSafeStep"),
    ]
    fnrs = [100.0 * arms4[k]["FNR_conn"]["mean"] for k, _ in arm_order]
    fprs = [100.0 * arms4[k]["FPR_conn"]["mean"] for k, _ in arm_order]
    ltops = [100.0 * arms4[k]["L_top"]["mean"] for k, _ in arm_order]

    x4 = np.arange(len(arm_order))
    w = 0.26
    b1 = ax.bar(x4 - w, fnrs, width=w, color=PALETTE["blue_secondary"], label="Broken Bridges (FNR_conn)")
    b2 = ax.bar(x4, fprs, width=w, color=PALETTE["red_strong"], label="False Bridges (FPR_conn)")
    b3 = ax.bar(x4 + w, ltops, width=w, color=PALETTE["teal"], label="Balanced Error (L_top)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.7, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8)

    ax.set_xticks(x4)
    ax.set_xticklabels([lbl for _, lbl in arm_order], fontsize=9.3)
    ax.set_ylabel("Topological Error Rate (%)")
    ax.set_ylim(0, 61.0)
    ax.set_title("D. EXP4: SD1.5 Reconnects Bridges (-11.7 pp) Yet Doubles False Gluing")
    ax.legend(loc="upper right", fontsize=8.5)

    out_png = os.path.join(r003_dir, "figures", "fig_r003_diagnostic.png")
    out_pdf = os.path.join(r003_dir, "figures", "fig_r003_diagnostic.pdf")
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"SAVED_FIGURES: {out_png} and {out_pdf}")


if __name__ == "__main__":
    main()
