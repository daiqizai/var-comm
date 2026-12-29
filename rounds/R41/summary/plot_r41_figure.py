#!/usr/bin/env python3
"""Generate publication-ready 2x2 summary figure for Round 41 (R41-REV ZERO_ADVANCE)."""

from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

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
    "neutral_dark": "#6E6E6E",
    "highlight": "#FFD700",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "amber": "#D9822B",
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
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.frameon": False,
            "legend.fontsize": 8.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def main() -> None:
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.4))
    plt.subplots_adjust(left=0.09, right=0.97, top=0.90, bottom=0.09, wspace=0.28, hspace=0.38)

    fig.suptitle(
        "Round 41 Blind Review (R41-REV, gpt-6.3-astra xhigh): 0/7 Advance & Analytical Collapse Laws",
        fontsize=13.5,
        fontweight="bold",
        y=0.965,
    )

    # ------------------------------------------------------------------
    # Panel (a): R41-REV Stacked Rubric Scorecard (/40)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    labels = [
        "Blind-3 (ASR IPF, L1)",
        "Blind-7 (SLAM Eig, L2)",
        "Blind-1 (BioCLIP2, L1)",
        "Blind-6 (FLAIR Disp, L2)",
        "Blind-2 (HELVIPAD, L1)",
        "Blind-5 (Seismic, L1)",
        "Blind-4 (OFF VLM, L1)",
    ]
    verdicts = ["DEFER", "DEFER", "DEFER", "KILL", "KILL", "KILL", "KILL"]
    math_s = np.array([9, 8, 7, 9, 8, 7, 7])
    nontriv_s = np.array([7, 5, 6, 4, 3, 4, 3])
    headroom_s = np.array([4, 4, 4, 2, 3, 4, 3])
    falsif_s = np.array([7, 7, 5, 7, 7, 6, 5])
    totals = math_s + nontriv_s + headroom_s + falsif_s

    y = np.arange(len(labels))[::-1]
    h = 0.60
    ax.barh(y, math_s, height=h, color=PALETTE["blue_main"], label="Math (/10)")
    ax.barh(y, nontriv_s, left=math_s, height=h, color=PALETTE["teal"], label="NonTriv (/10)")
    ax.barh(
        y,
        headroom_s,
        left=math_s + nontriv_s,
        height=h,
        color=PALETTE["amber"],
        label="Headroom (/10)",
    )
    ax.barh(
        y,
        falsif_s,
        left=math_s + nontriv_s + headroom_s,
        height=h,
        color=PALETTE["green_3"],
        label="Falsif (/10)",
    )

    ax.axvline(28, color=PALETTE["red_strong"], linestyle="--", linewidth=1.8, zorder=1)
    ax.text(
        28.4,
        6.45,
        "Advance gate (28/40)",
        color=PALETTE["red_strong"],
        fontsize=8.6,
        fontweight="bold",
        va="center",
        zorder=5,
    )

    for yi, tot, v in zip(y, totals, verdicts):
        v_col = PALETTE["blue_main"] if v == "DEFER" else PALETTE["red_strong"]
        ax.text(
            tot + 0.5,
            yi,
            f"{tot}/40 ({v})",
            va="center",
            ha="left",
            fontsize=8.6,
            fontweight="bold",
            color=v_col,
            zorder=5,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.85),
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.0)
    ax.set_xlim(0, 44.5)
    ax.set_ylim(-0.65, 6.90)
    ax.set_xlabel("Blind Review Score (/40)")
    ax.set_title("(a) R41 Scorecard: Headroom (2-4/10) Blocks All 7")
    ax.grid(axis="x", linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", ncol=1, fontsize=8.4, handlelength=1.2, borderaxespad=0.3)

    # ------------------------------------------------------------------
    # Panel (b): Blind-6 (FLAIR-HUB) Exact DP Attribution Collapse
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    b6_names = [
        "Shuffled\nAdaptive",
        "Fixed Eq.\n(k=52)",
        "Fixed Int.\n(Exact Eq.)",
        "Fixed Rel.\n(1431B)",
        "Adapt.\nSingle-k",
        "Fixed k=52\n+Cyclic Sys.",
        "Arm B:\nUniv.+RS",
        "Arm D:\nRepr.+RS",
    ]
    b6_vals = np.array([49.559, 59.094, 59.283, 59.592, 64.639, 66.409, 68.189, 68.189])
    b6_cols = [
        PALETTE["red_2"],
        PALETTE["neutral"],
        PALETTE["neutral"],
        PALETTE["neutral_dark"],
        PALETTE["green_2"],
        PALETTE["teal"],
        PALETTE["blue_secondary"],
        PALETTE["blue_main"],
    ]
    x = np.arange(len(b6_names))
    bars = ax.bar(x, b6_vals, width=0.64, color=b6_cols, edgecolor="#222222", linewidth=0.7)

    for bar, val in zip(bars, b6_vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.65,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=8.1,
            fontweight="bold",
        )

    # Highlight Arm D - Arm B = 0.00 pp bracket
    ax.plot([6, 6, 7, 7], [71.3, 72.5, 72.5, 71.3], color=PALETTE["red_strong"], linewidth=1.6)
    ax.text(
        6.5,
        73.1,
        "D - B = 0.00 pp\n(exact identity)",
        ha="center",
        va="bottom",
        fontsize=8.5,
        fontweight="bold",
        color=PALETTE["red_strong"],
    )

    # Annotate Fixed Cyclic Sys shrinks gap to 1.78 pp
    ax.annotate(
        "Cyclic shift cuts\ngap to 1.78 pp",
        xy=(5, 66.4),
        xytext=(2.3, 71.2),
        fontsize=8.3,
        color=PALETTE["teal"],
        fontweight="bold",
        ha="center",
        arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=1.3),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(b6_names, fontsize=7.8)
    ax.set_ylim(42.0, 77.5)
    ax.set_ylabel("Expected Proxy Utility (%)")
    ax.set_title("(b) Blind-6: Universal Stream (Arm B) Captures 100% Gain")
    ax.grid(axis="y", linestyle=":", alpha=0.45)

    # ------------------------------------------------------------------
    # Panel (c): Blind-2 Counterexample Reversing Corruption Advantage
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    cats = [
        "Standard Decoder\n(Clean -> Catastrophic)",
        "Standard Decoder\n(All Corrupted Catast.)",
        "6-Symbol Flip-Marg.\nDecoder (Clean -> Cat.)",
    ]
    sa_rates = np.array([96 / 96 * 100.0, 96 / 96 * 100.0, 0 / 96 * 100.0])
    sb_rates = np.array([20 / 96 * 100.0, 26 / 96 * 100.0, 0 / 96 * 100.0])
    sa_cnt = ["96/96", "96/96", "0/96"]
    sb_cnt = ["20/96", "26/96", "0/96"]

    cx = np.arange(len(cats))
    w = 0.34
    b1 = ax.bar(
        cx - w / 2,
        sa_rates,
        width=w,
        color=PALETTE["red_strong"],
        edgecolor="#222222",
        linewidth=0.8,
        label="High-G S_A = {7,19,43,86,139,203} (G=0.854, J=10.57)",
    )
    b2 = ax.bar(
        cx + w / 2,
        sb_rates,
        width=w,
        color=PALETTE["blue_main"],
        edgecolor="#222222",
        linewidth=0.8,
        label="Low-G  S_B = {245..255 odd} (G=0.022, J=56.48)",
    )

    for bar, pct, cnt in zip(b1, sa_rates, sa_cnt):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            pct + 2.2,
            f"{pct:.1f}%\n({cnt})",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color=PALETTE["red_strong"],
        )
    for bar, pct, cnt in zip(b2, sb_rates, sb_cnt):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            pct + 2.2,
            f"{pct:.1f}%\n({cnt})",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color=PALETTE["blue_main"],
        )

    ax.annotate(
        "Reverses predicted\nhigh-G advantage!",
        xy=(0.0, 93.0),
        xytext=(0.33, 66.0),
        fontsize=8.2,
        fontweight="bold",
        color=PALETTE["red_strong"],
        ha="center",
        va="center",
        bbox=dict(facecolor="white", edgecolor="none", pad=1.2, alpha=0.92),
        arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=1.3),
    )

    ax.set_xticks(cx)
    ax.set_xticklabels(cats, fontsize=8.6)
    ax.set_ylim(0, 128.0)
    ax.set_ylabel("Catastrophic Failure Rate (%)")
    ax.set_title("(c) Blind-2: 6-Freq Sign-Flip Counterexample (96 Residues)")
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="upper right", fontsize=8.0)

    # ------------------------------------------------------------------
    # Panel (d): Blind-7 Balanced-Packet Counterexample & Pinsker Ceiling
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    p_E = 0.3530999656944  # Exact 2-round actionable probability
    c_grid = np.linspace(1.00001, 1.10, 400)
    # Per fixed action |dP| <= 0.5*sqrt(6*(c - 1 - ln c)); max planning regret <= 2*|dP|
    cond_regret_pp = np.sqrt(6.0 * (c_grid - 1.0 - np.log(c_grid))) * 100.0
    uncond_regret_pp = p_E * cond_regret_pp

    # Exact bisection for critical c* where uncond_regret_pp == 3.00 pp
    lo, hi = 1.0001, 1.10
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if p_E * np.sqrt(6.0 * (mid - 1.0 - np.log(mid))) * 100.0 < 3.0:
            lo = mid
        else:
            hi = mid
    c_star = 0.5 * (lo + hi)
    val_104 = float(p_E * np.sqrt(6.0 * (1.04 - 1.0 - np.log(1.04))) * 100.0)
    print(f"Verified Blind-7 Pinsker bound: at c=1.04 -> {val_104:.4f} pp; c* (3.00 pp) = {c_star:.5f}")

    ax.fill_between(
        c_grid[c_grid <= c_star],
        0,
        uncond_regret_pp[c_grid <= c_star],
        color=PALETTE["red_1"],
        alpha=0.55,
        label="Infeasible (< 3.00 pp gate under Gaussian planning)",
    )
    ax.plot(
        c_grid,
        uncond_regret_pp,
        color=PALETTE["blue_main"],
        linewidth=2.4,
        label=r"Pinsker Ceiling $P(E)\sqrt{6(c-1-\ln c)}$",
    )
    ax.axhline(3.0, color=PALETTE["red_strong"], linestyle="--", linewidth=1.6, label="Target Gate (3.00 pp)")

    # Key points: c=1.00, c=1.04, c*=1.04986
    ax.scatter([1.0, 1.04, c_star], [0.0, val_104, 3.0], color=[PALETTE["teal"], PALETTE["amber"], PALETTE["red_strong"]], s=55, zorder=5)
    ax.annotate(
        "Balanced packets\n(c=1.00): 0.00 pp",
        xy=(1.0, 0.0),
        xytext=(1.022, 0.50),
        fontsize=8.2,
        fontweight="bold",
        color=PALETTE["teal"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=1.2),
    )
    ax.annotate(
        f"c=1.04: {val_104:.2f} pp\n(cond. 6.84 pp)",
        xy=(1.04, val_104),
        xytext=(1.057, 1.55),
        fontsize=8.2,
        fontweight="bold",
        color=PALETTE["amber"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["amber"], lw=1.2),
    )
    ax.annotate(
        f"Critical c* = {c_star:.5f}\n(3.00 pp / cond. 8.50 pp)",
        xy=(c_star, 3.0),
        xytext=(1.003, 3.65),
        fontsize=8.2,
        fontweight="bold",
        color=PALETTE["red_strong"],
        ha="left",
        arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=1.2),
    )

    ax.set_xlim(0.997, 1.102)
    ax.set_ylim(-0.25, 6.2)
    ax.set_xlabel(r"Spectral Imbalance Factor $c$ ($c^{-1}F_A \preceq \widetilde{F}_A \preceq c F_A$)")
    ax.set_ylabel("Max Unconditional Regret Bound (pp)")
    ax.set_title("(d) Blind-7: Exact Balanced Collapse & Pinsker Ceiling")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="upper left", fontsize=8.0)

    out_dir = Path(__file__).resolve().parent
    png_path = out_dir / "fig_R41_most_explanatory.png"
    pdf_path = out_dir / "fig_R41_most_explanatory.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"Saved: {png_path} and {pdf_path}")


if __name__ == "__main__":
    main()
