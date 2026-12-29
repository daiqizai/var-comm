#!/usr/bin/env python3
"""
Generate publication-grade 2x2 explanatory figure for Round 43 (R43-C1):
  Panel A: M1 subset_beta — Triangle oracle ceiling & H=16 Full-Static vs w (higher K, -86% gain at w=0.23)
  Panel B: L3 subset_beta — Same FFFFCFC mask amplifies w=0.23 gain (+9.70 -> +13.11 mnat)
  Panel C: Cal-predicted vs Dev-realized switching intervals [w_L, w_H] across L1..M1 (224/224 = 100% match)
  Panel D: Tiered operating-point H=16 Full-Static (mnat) & 95% object-clustered CIs (FP32 vs INT8, 110 vs 101)
"""

import os
import csv
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_3": "#4E9F50",
    "red_strong": "#B64342",
    "teal": "#2B8A93",
    "violet": "#8A4B8C",
    "neutral": "#7F8C8D",
    "light_gray": "#E6EAEF",
    "dark": "#1F2933",
    "amber": "#C97A16",
}

WT = Path(__file__).resolve().parents[3]
EXP_DIR = WT / "experiments/R43-C1_dinov2_strong_rx_k_theory"
OUT_DIR = WT / "rounds/R43/summary"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_csv(path):
    with Path(path).open("r", newline="") as f:
        return list(csv.DictReader(f))


def main():
    main_rows = load_csv(EXP_DIR / "r43_strong_rx_main.csv")
    sweep_rows = load_csv(EXP_DIR / "r43_w_sweep_profiles.csv")

    idx_m = {
        (r["codec"], r["level"], r["cal_mode"], r["receiver"], r["pair_mode"], r["w_regime"]): r
        for r in main_rows
    }

    def get_curve(codec, level, cal_mode, rx, pair_mode):
        pts = [
            r for r in sweep_rows
            if r["codec"] == codec
            and r["level"] == level
            and r["cal_mode"] == cal_mode
            and r["receiver"] == rx
            and r["pair_mode"] == pair_mode
        ]
        pts.sort(key=lambda r: float(r["w"]))
        ws = np.array([float(r["w"]) for r in pts])
        orc = np.array([float(r["Oracle_ceiling_nat"]) * 1000.0 for r in pts])
        fl = np.array([float(r["Full_minus_Static_nat"]) * 1000.0 for r in pts])
        return ws, orc, fl

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.linewidth": 1.3,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.frameon": False,
        "legend.fontsize": 8.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.6), dpi=300)
    plt.subplots_adjust(left=0.07, right=0.98, top=0.90, bottom=0.08, wspace=0.25, hspace=0.34)

    fig.suptitle(
        "R43-C1: Two-Axis Geometric Law — Third-Order Interaction K Sets Width, Fusion & View-Pair Shift Location",
        fontsize=13.5,
        fontweight="bold",
        color=PALETTE["dark"],
        y=0.965,
    )
    fig.text(
        0.5,
        0.928,
        "Unlocked COIL-100 Dev (N = 100 physical objects, 5 seeds pooled, 10,000-draw PCG64 paired CIs; 0/18 holdouts opened, ALOI-CONFIRM sealed)",
        ha="center",
        fontsize=9.6,
        color="#4B5563",
    )

    def clean_ax(ax):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle=":", alpha=0.45, color="#9AA5B1", zorder=0)
        ax.set_axisbelow(True)

    # ------------------------------------------------------------------
    # Panel A: M1 subset_beta — Higher K, -86% gain at w=0.23
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    clean_ax(ax)
    curves_a = [
        ("feature_avg", "adj_110", PALETTE["red_strong"], "feature_avg (110, K=0.664)"),
        ("strong_rx_fa_cp", "adj_110", PALETTE["blue_main"], "strong_rx FFFFCFC (110, K=0.725)"),
        ("strong_rx_fa_cp", "opt_pair_cal", PALETTE["teal"], "strong_rx FFFFCFC (opt 101, K=0.725)"),
    ]
    for rx, pm, col, lbl in curves_a:
        ws, orc, fl = get_curve("uncoded_fp32", "M1", "subset_beta", rx, pm)
        mask = (ws >= 0.14) & (ws <= 0.35)
        ax.plot(ws[mask], orc[mask], linestyle="--", linewidth=1.5, color=col, alpha=0.55, zorder=2)
        ax.plot(ws[mask], fl[mask], linestyle="-", linewidth=2.3, color=col, label=lbl, zorder=3)

    ax.axvline(0.23, color=PALETTE["dark"], linestyle=":", linewidth=1.4, zorder=1)
    ax.axvline(0.20, color=PALETTE["amber"], linestyle="-.", linewidth=1.2, alpha=0.85, zorder=1)
    ax.text(0.228, 14.3, "w=0.23", fontsize=8.6, fontweight="bold", color=PALETTE["dark"], ha="right", va="top")
    ax.text(0.198, 14.3, "ext w=0.20", fontsize=8.2, color=PALETTE["amber"], ha="right", va="top")

    # Point callouts at w=0.23 (placed in completely clean left white space)
    ax.scatter([0.23, 0.23, 0.23], [7.729, 1.053, 2.558],
               color=[PALETTE["red_strong"], PALETTE["blue_main"], PALETTE["teal"]],
               s=44, zorder=5, edgecolors="white", linewidth=0.8)
    ax.annotate("FA: +7.73 mnat", xy=(0.23, 7.73), xytext=(0.143, 9.6),
                fontsize=8.5, fontweight="bold", color=PALETTE["red_strong"],
                arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=1.0))
    ax.annotate("opt 101: +2.56", xy=(0.23, 2.56), xytext=(0.143, 5.2),
                fontsize=8.4, fontweight="bold", color=PALETTE["teal"],
                arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=1.0))
    ax.annotate("strong_rx (110):\n+1.05 (higher K,\nshifted right)", xy=(0.23, 1.05), xytext=(0.141, 0.9),
                fontsize=7.9, fontweight="bold", color=PALETTE["blue_main"],
                arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=1.0))

    ax.set_xlim(0.138, 0.352)
    ax.set_ylim(-0.3, 14.8)
    ax.set_xlabel("Auxiliary-packet value weight w")
    ax.set_ylabel("Adaptive gain over Static (mnat = 10⁻³ nat)")
    ax.set_title("A. M1 (subset_beta): Higher K (+9.2%) Still Collapses w=0.23")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.99), fontsize=8.0)

    # ------------------------------------------------------------------
    # Panel B: L3 subset_beta — Same FFFFCFC mask amplifies w=0.23
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    clean_ax(ax)
    curves_b = [
        ("feature_avg", "adj_110", PALETTE["red_strong"], "feature_avg (110, K=1.379)"),
        ("common_pose", "adj_110", PALETTE["violet"], "common_pose (110, K=0.832)"),
        ("strong_rx_fa_cp", "adj_110", PALETTE["blue_main"], "strong_rx FFFFCFC (110, K=1.402)"),
        ("strong_rx_fa_cp", "opt_pair_cal", PALETTE["teal"], "strong_rx FFFFCFC (opt 101, K=1.402)"),
    ]
    for rx, pm, col, lbl in curves_b:
        ws, orc, fl = get_curve("uncoded_fp32", "L3", "subset_beta", rx, pm)
        mask = (ws >= 0.14) & (ws <= 0.33)
        ax.plot(ws[mask], orc[mask], linestyle="--", linewidth=1.4, color=col, alpha=0.50, zorder=2)
        ax.plot(ws[mask], fl[mask], linestyle="-", linewidth=2.2, color=col, label=lbl, zorder=3)

    ax.axvline(0.23, color=PALETTE["dark"], linestyle=":", linewidth=1.4, zorder=1)
    ax.axvline(0.20, color=PALETTE["amber"], linestyle="-.", linewidth=1.2, alpha=0.85, zorder=1)
    ax.text(0.228, 29.8, "w=0.23", fontsize=8.6, fontweight="bold", color=PALETTE["dark"], ha="right", va="top")
    ax.text(0.198, 29.8, "ext w=0.20", fontsize=8.2, color=PALETTE["amber"], ha="right", va="top")

    ax.scatter([0.23, 0.23, 0.23, 0.23], [9.704, 0.0, 13.109, 10.739],
               color=[PALETTE["red_strong"], PALETTE["violet"], PALETTE["blue_main"], PALETTE["teal"]],
               s=44, zorder=5, edgecolors="white", linewidth=0.8)
    ax.annotate("strong_rx (110): +13.11\n(vs FA +9.70, +35%)", xy=(0.23, 13.11), xytext=(0.142, 22.8),
                fontsize=8.2, fontweight="bold", color=PALETTE["blue_main"],
                arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=1.0, connectionstyle="arc3,rad=-0.12"))
    ax.annotate("opt 101: +10.74\nCI [+3.53, +18.05]", xy=(0.23, 10.74), xytext=(0.142, 14.5),
                fontsize=8.1, fontweight="bold", color=PALETTE["teal"],
                arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=1.0, connectionstyle="arc3,rad=-0.08"))
    ax.annotate("CP: 0.00", xy=(0.23, 0.0), xytext=(0.142, 3.2),
                fontsize=8.2, fontweight="bold", color=PALETTE["violet"],
                arrowprops=dict(arrowstyle="->", color=PALETTE["violet"], lw=1.0))

    ax.set_xlim(0.138, 0.332)
    ax.set_ylim(-0.6, 30.8)
    ax.set_xlabel("Auxiliary-packet value weight w  (dashed = Oracle ceiling, solid = H=16 Full)")
    ax.set_ylabel("Adaptive gain over Static (mnat = 10⁻³ nat)")
    ax.set_title("B. L3 (subset_beta): Same Mask Moves w=0.23 Into Peak")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.99), fontsize=7.8)

    # ------------------------------------------------------------------
    # Panel C: Switching intervals [w_L, w_H] across L1..M1 (cal vs dev)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    clean_ax(ax)
    levels = ["L1", "L2", "L3", "M1"]
    series_c = [
        ("feature_avg", "adj_110", PALETTE["red_strong"], -0.25, "feature_avg (110)"),
        ("strong_rx_fa_cp", "adj_110", PALETTE["blue_main"], 0.0, "strong_rx (110)"),
        ("strong_rx_fa_cp", "opt_pair_cal", PALETTE["teal"], 0.25, "strong_rx (opt 101)"),
    ]
    y_centers = np.arange(len(levels))

    for rx, pm, col, dy, lbl in series_c:
        for yi, lvl in enumerate(levels):
            r = idx_m[("uncoded_fp32", lvl, "subset_beta", rx, pm, "global_w023")]
            y = yi + dy
            wld, whd = float(r["w_lo_dev"]), float(r["w_hi_dev"])
            wlc, whc = float(r["w_lo_cal"]), float(r["w_hi_cal"])
            ax.plot([wld, whd], [y, y], color=col, linewidth=5.0, solid_capstyle="round", alpha=0.82,
                    label=lbl if yi == 0 else None, zorder=3)
            ax.scatter([wlc, whc], [y, y], facecolors="white", edgecolors=PALETTE["dark"],
                       s=28, linewidths=1.1, zorder=4)
            # Midpoint dot
            ax.scatter([0.5 * (wld + whd)], [y], color="white", s=12, zorder=5)

    ax.axvline(0.16, color=PALETTE["green_3"], linestyle="--", linewidth=1.3, zorder=1)
    ax.axvline(0.20, color=PALETTE["amber"], linestyle="-.", linewidth=1.3, zorder=1)
    ax.axvline(0.23, color=PALETTE["dark"], linestyle=":", linewidth=1.4, zorder=1)
    ax.text(0.157, 3.56, "w=0.16\n(L1/L2)", ha="right", va="bottom", fontsize=8.0, color=PALETTE["green_3"], fontweight="bold")
    ax.text(0.200, 3.88, "ext w=0.20 (5:1)", ha="center", va="bottom", fontsize=8.0, color=PALETTE["amber"], fontweight="bold",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.2))
    ax.text(0.233, 3.56, "w=0.23\n(L3/M1)", ha="left", va="bottom", fontsize=8.0, color=PALETTE["dark"], fontweight="bold")

    ax.set_yticks(y_centers)
    ax.set_yticklabels(["L1\n(Acc1≈71%)", "L2\n(Acc1≈60%)", "L3\n(Acc1≈34%)", "M1\n(Acc1≈16%)"])
    ax.set_xlim(0.08, 0.345)
    ax.set_ylim(-0.55, 4.22)
    ax.set_xlabel("Switching interval [w_L, w_H]  (solid bar = dev, open circles = cal prediction)")
    ax.set_title("C. Exact Cal-to-Dev Switching Intervals (224/224 = 100% Match)")
    handles_c = [
        Line2D([0], [0], color=PALETTE["red_strong"], lw=5, label="feature_avg (110)"),
        Line2D([0], [0], color=PALETTE["blue_main"], lw=5, label="strong_rx (110)"),
        Line2D([0], [0], color=PALETTE["teal"], lw=5, label="strong_rx (opt 101)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=PALETTE["dark"],
               markersize=5.5, label="Cal-only endpoints"),
    ]
    ax.legend(handles=handles_c, loc="lower right", fontsize=8.0)

    # ------------------------------------------------------------------
    # Panel D: Grouped bars with 95% CIs at tiered operating weights (FP32 vs INT8)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    clean_ax(ax)
    bar_specs = [
        ("uncoded_fp32", "feature_avg", "adj_110", PALETTE["red_strong"], "FA FP32 (110)"),
        ("uncoded_fp32", "strong_rx_fa_cp", "adj_110", PALETTE["blue_main"], "strong_rx FP32 (110)"),
        ("uncoded_fp32", "strong_rx_fa_cp", "opt_pair_cal", PALETTE["teal"], "strong_rx FP32 (101)"),
        ("uncoded_full768_int8", "strong_rx_fa_cp", "opt_pair_cal", PALETTE["green_3"], "strong_rx INT8 (101)"),
    ]
    x = np.arange(len(levels))
    width = 0.19
    offsets = np.array([-1.5, -0.5, 0.5, 1.5]) * width

    for bi, (codec, rx, pm, col, lbl) in enumerate(bar_specs):
        vals, lo_e, hi_e = [], [], []
        for lvl in levels:
            r = idx_m[(codec, lvl, "subset_beta", rx, pm, "tiered_w016_023")]
            v = float(r["Full_minus_Static_nat"]) * 1000.0
            lo = float(r["Full_minus_Static_nat_ci95_lo"]) * 1000.0
            hi = float(r["Full_minus_Static_nat_ci95_hi"]) * 1000.0
            vals.append(v)
            lo_e.append(max(0.0, v - lo))
            hi_e.append(max(0.0, hi - v))
        bars = ax.bar(
            x + offsets[bi], vals, width=width * 0.92, color=col, alpha=0.90,
            label=lbl, edgecolor="white", linewidth=0.6, zorder=3,
        )
        ax.errorbar(
            x + offsets[bi], vals, yerr=[lo_e, hi_e], fmt="none",
            ecolor=PALETTE["dark"], elinewidth=1.15, capsize=2.8, capthick=1.0, zorder=4,
        )

    ax.axhline(0.0, color=PALETTE["dark"], linewidth=1.0, zorder=2)
    # Honest annotation for M1 CI crossing zero (placed cleanly in open space above M1)
    ax.annotate("M1 strong_rx 95% CIs\ncross 0 (evidence insuff.)",
                xy=(3 + offsets[1], 8.2), xytext=(2.88, 22.8),
                fontsize=8.1, color=PALETTE["red_strong"], fontweight="bold", ha="center",
                arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=1.0, connectionstyle="arc3,rad=-0.12"))

    ax.set_xticks(x)
    ax.set_xticklabels(["L1\n(w=0.16)", "L2\n(w=0.16)", "L3\n(w=0.23)", "M1\n(w=0.23)"])
    ax.set_ylim(-8.0, 46.5)
    ax.set_ylabel("H=16 Full − Static (mnat, 95% object CI)")
    ax.set_title("D. Tiered Operating Gain: FP32 vs Serialized INT8 (4× Comp.)")
    ax.legend(loc="upper right", fontsize=8.0, ncol=1)

    png_path = OUT_DIR / "fig_R43_most_explanatory.png"
    pdf_path = OUT_DIR / "fig_R43_most_explanatory.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"Saved: {png_path} ({png_path.stat().st_size} B)")
    print(f"Saved: {pdf_path} ({pdf_path.stat().st_size} B)")


if __name__ == "__main__":
    main()
