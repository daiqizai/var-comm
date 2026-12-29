#!/usr/bin/env python3
"""Generate publication-ready 3-panel summary figure for Round 39 (R39-REV + R39-P1 + R39-AUDIT)."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


OUT_DIR = Path(__file__).resolve().parent

# House palette from figures4papers skill
PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_2": "#AADCA9",
    "green_3": "#8BCF8B",
    "red_1": "#F6CFCB",
    "red_strong": "#B64342",
    "neutral": "#CFCECE",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "dark": "#222222",
    "gray_text": "#555555",
}


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.linewidth": 1.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 9.3,
            "ytick.labelsize": 9.3,
            "legend.frameon": False,
            "legend.fontsize": 8.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def main() -> None:
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.4), gridspec_kw={"width_ratios": [1.05, 1.25, 1.15]})
    fig.subplots_adjust(left=0.055, right=0.985, top=0.83, bottom=0.17, wspace=0.29)

    fig.suptitle(
        "Round 39 (Cycle 10 R3): High-Dim Real-AI Pivot (1/7 ADVANCE) & Audited Falsification of R39-P1 (1/8 Gates Passed)",
        fontsize=13.0,
        fontweight="bold",
        color=PALETTE["dark"],
        y=0.96,
    )
    fig.text(
        0.5,
        0.905,
        "Frozen Marigold v1.1 (8,738 UNet evals, 9.95 A800 GPU-min) on iBims-1 (16 scenes, 2,048 facts, 0.32 bpp)  |  Strict-vote C=0.5455 (>0.50)  |  Audit: INVALID_BUG_FOUND -> ARCHIVE",
        ha="center",
        fontsize=9.4,
        color=PALETTE["gray_text"],
    )

    # ------------------------------------------------------------------
    # Panel A: R39-REV Scorecard (7 Real-AI Candidates)
    # ------------------------------------------------------------------
    ax = axes[0]
    cands = [
        "Blind-2: Marigold\n(R39-B3, ADV)",
        "Blind-3: DINOv2\n(R39-A2, DEF)",
        "Blind-1: VAR-d16\n(R39-B2, DEF)",
        "Blind-4: SAM HMM\n(R39-C1, DEF)",
        "Blind-6: LightGlue\n(R39-C3, DEF)",
        "Blind-7: AV-HuBERT\n(R39-D1, KILL)",
        "Blind-5: XFeat/5G\n(R39-C2, KILL)",
    ]
    scores = [30, 25, 24, 23, 23, 20, 17]
    colors_a = [
        PALETTE["blue_main"],
        PALETTE["teal"],
        PALETTE["teal"],
        PALETTE["teal"],
        PALETTE["teal"],
        PALETTE["red_strong"],
        PALETTE["red_strong"],
    ]
    y_pos = np.arange(len(cands))
    bars = ax.barh(y_pos, scores, color=colors_a, height=0.62, edgecolor="none")
    ax.axvline(28, color=PALETTE["dark"], linestyle="--", linewidth=1.3, zorder=4)
    ax.text(28.5, 6.0, "Gate 28/40", fontsize=8.8, fontweight="bold", color=PALETTE["dark"], va="center")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(cands, fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlim(0, 38.0)
    ax.set_xlabel("Blind Hostile Review Score (/40)")
    ax.set_title("A. R39-REV (xhigh) Real-AI Blind Triage")
    for b, sc in zip(bars, scores):
        tag = "ADV" if sc >= 28 else ("DEF" if sc >= 23 else "KILL")
        ax.text(sc + 0.55, b.get_y() + b.get_height() / 2, f"{sc} ({tag})", va="center", fontsize=8.5, color=PALETTE["dark"])

    # ------------------------------------------------------------------
    # Panel B: Lethal Margin-Calibration Collapse at 80% Coverage (R_0.80)
    # ------------------------------------------------------------------
    ax = axes[1]
    methods = [
        "Fixed Raw",
        "Fixed\nCal-Iso",
        "Mixed Latin\n(R39-P1)",
        "Rand Shift\nTTA",
        "Flip TTA\n(raw)",
        "Fixed\nCal-Margin",
        "2-Step\nCal-Margin",
        "DAV2-Small\n(4.7× fast)",
    ]
    r80_vals = [0.954, 0.954, 0.855, 0.862, 0.855, 0.053, 0.000, 0.000]
    full_vals = [1.544, 1.544, 1.492, 1.532, 1.709, 1.544, 1.660, 1.563]
    cols_b = [
        PALETTE["neutral"],
        PALETTE["neutral"],
        PALETTE["red_strong"],
        "#D88A88",
        "#D88A88",
        PALETTE["blue_main"],
        PALETTE["teal"],
        PALETTE["violet"],
    ]
    x = np.arange(len(methods))
    b_r80 = ax.bar(x, r80_vals, width=0.58, color=cols_b, label="80%-coverage error R_0.80 (%)")
    ax.plot(x, full_vals, color=PALETTE["dark"], marker="o", markersize=4.8, linewidth=1.4, linestyle=":", label="Full-coverage error (%)")

    for xi, rv in zip(x, r80_vals):
        ax.text(xi, rv + 0.045, f"{rv:.2f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=PALETTE["dark"])

    # Annotate P5 collapse cleanly in open whitespace above the 3 near-zero bars
    ax.annotate(
        "P5 FAIL: -0.80 pp\n(Mixed 0.85% vs\nCal-Margin 0.05%)",
        xy=(5.0, 0.21),
        xytext=(5.85, 0.86),
        fontsize=8.2,
        fontweight="bold",
        color=PALETTE["blue_main"],
        ha="center",
        arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=1.25),
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#EEF4FB", edgecolor=PALETTE["blue_secondary"], lw=0.85),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=8.1, rotation=28, ha="right")
    ax.set_ylim(0, 2.15)
    ax.set_ylabel("Ordering Error on Eval16 JPEG (%)")
    ax.set_title("B. Lethal Baseline Collapse: Margin Beats Phase Mixing")
    ax.legend(loc="upper right", fontsize=8.3)

    # ------------------------------------------------------------------
    # Panel C: Codec-Origin Interaction S_c (P7) vs VAE Layer Profile
    # ------------------------------------------------------------------
    ax = axes[2]
    # Split visual cleanly: plot S_c (in 10^-3 units) with 95% bootstrap CIs AND inset note of VAE_S & r=0.010
    arms_c = ["JPEG\n(0.32 bpp)", "JPEG2000\n(0.32 bpp)", "Original RGB\n(Diagnostic)"]
    s_obs = np.array([0.4158, 0.2785, -0.0706])  # x 10^-3
    s_l95 = np.array([0.1221, 0.0534, -0.1965])
    s_u95 = np.array([0.7362, 0.5150, 0.0420])
    yerr_lo = s_obs - s_l95
    yerr_hi = s_u95 - s_obs

    xc = np.arange(len(arms_c))
    cols_c = [PALETTE["blue_main"], PALETTE["teal"], PALETTE["neutral"]]
    ax.axhline(0.0, color=PALETTE["gray_text"], linewidth=0.9, linestyle="-")
    bars_c = ax.bar(xc, s_obs, width=0.52, color=cols_c, zorder=3)
    ax.errorbar(
        xc,
        s_obs,
        yerr=[yerr_lo, yerr_hi],
        fmt="none",
        ecolor=PALETTE["dark"],
        elinewidth=1.4,
        capsize=4.5,
        zorder=4,
    )

    for xi, sv, uh in zip(xc, s_obs, s_u95):
        ypos = max(sv, uh) + 0.06 if sv >= 0 else min(sv, s_l95[xi]) - 0.14
        ax.text(xi, ypos, f"{sv:+.3f}", ha="center", va="bottom" if sv >= 0 else "top", fontsize=8.7, fontweight="bold", color=PALETTE["dark"])

    # Show scale reference to P7 threshold (10.0 x 10^-3) without crushing bars
    ax.text(
        0.50,
        0.93,
        "P7 Gate requires S_JPEG >= +10.0 (×10⁻³)\nObserved = +0.416 (4.2% of gate; 24× shortfall)\nJPEG - JP2 L95 = -0.179 < 0 (NOT JPEG-specific)",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=8.2,
        color=PALETTE["red_strong"],
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#FDF2F2", edgecolor=PALETTE["red_strong"], lw=0.85),
    )

    # Bottom inset box showing VAE reconstruction sensitivity vs zero downstream mediation
    ax.text(
        0.50,
        0.04,
        "Frozen VAE L1 round-trip S_VAE: JPEG +1.76 | JP2 +0.85 | RGB 0.00\nFact-level corr(VAE_S, Depth_S) = 0.010 (JPEG) / 0.001 (JP2)\n-> Real pixel/VAE shift sensitivity, no causal ordering mediation",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=7.8,
        color=PALETTE["dark"],
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F4F8FB", edgecolor=PALETTE["blue_secondary"], lw=0.8),
    )

    ax.set_xticks(xc)
    ax.set_xticklabels(arms_c, fontsize=9.0)
    ax.set_ylim(-0.92, 1.58)
    ax.set_ylabel("Codec-Origin Replication S_c = E[d₀·d₈]  (×10⁻³)")
    ax.set_title("C. P7 Codec-Origin Test & VAE Decoupling")

    for ext in ("png", "pdf"):
        out = OUT_DIR / f"fig_R39_most_explanatory.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved {OUT_DIR / 'fig_R39_most_explanatory.png'} and .pdf")


if __name__ == "__main__":
    main()
