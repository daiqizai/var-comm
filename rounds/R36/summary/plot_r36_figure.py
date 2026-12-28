#!/usr/bin/env python3
"""Generate publication-ready Figure for Round 36 (Cycle 9 R4: Real-Data Challenge 0/3 + Audit Findings).

Three panels following figures4papers house style (PALETTE, clean spines, 300 DPI PNG + vector PDF):
  (A) R36-C3 (MassBank 2026.03, 600 DEV groups, 0.02 Da): Log-scale exact relaxed-gap upper bound
      Delta_max (0.000146..0.000970) with audit shared-resample 95% UCB (<=0.001608) vs 0.010 gate
      (6x-42x below threshold; 6/6 KILL_BY_RELAXED_BOUND).
  (B) R36-C2 (MODERATE Fluvius, 390 DEV meters x 121 blocks = 47,190 blocks, 152-bit frame):
      Pairwise error (e2), Q1 range error (e1 vs 5% gate), and exact Real Single-Hole Q2 error
      showing the dramatic metric reversal (4BAND: 10.6% pair -> 74.6% real Q2; CT-ADAPT: 0.0% Q1
      & 6.4% real Q2; TOPHEAVY infeasible e1=13.8% > 5%, yet wins block-max-excluded hard Q2 18.0% vs 20.4%).
  (C) R36-C1 (NOAA ETOPO 2022, audit-verified 38 All-Positive Tiles where active area is 100% public):
      Mean tile NMAE (%) at 4,096b and 8,192b showing original PROP killed (mean H_g=1.83% << 10%)
      while exploratory COMP-EVENT outperforms evaluated DCT/Haar replays by 30.5%-77.2%.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_dark": "#2D7A4F",
    "red_strong": "#B64342",
    "amber": "#D9822B",
    "violet": "#9A4D8E",
    "teal": "#42949E",
    "neutral": "#94A3B8",
}

WT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT_DIR = os.path.join(WT, "rounds", "R36", "summary")
os.makedirs(OUT_DIR, exist_ok=True)


def main():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 9.1,
        "axes.titlesize": 9.7,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.9,
        "axes.linewidth": 1.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.1,
        "legend.frameon": False,
        "legend.fontsize": 7.2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(17.2, 5.45), gridspec_kw={"width_ratios": [0.96, 1.15, 1.12]}
    )
    fig.subplots_adjust(left=0.052, right=0.985, bottom=0.17, top=0.79, wspace=0.33)

    # ---- Panel A: R36-C3 MassBank 0.02 Da (6/6 Killed by Relaxed Upper Bound, Log Scale) ----
    ks_lbl = ["k=8\n(256b*)", "k=18\n(512b*)", "k=38\n(1024b*)"]
    x_a = np.arange(len(ks_lbl))
    w_a = 0.34
    u_mean = np.array([0.0001456, 0.0003202, 0.0004596])
    u_ucb = np.array([0.0002390, 0.0005613, 0.0007547])  # audit shared-resample UCB95
    r_mean = np.array([0.0004249, 0.0007087, 0.0009703])
    r_ucb = np.array([0.0007732, 0.0011772, 0.0016080])

    b_u = ax1.bar(x_a - w_a / 2 - 0.02, u_mean, width=w_a, color=PALETTE["blue_main"], label="Uniform (64 refs)", zorder=3)
    b_r = ax1.bar(x_a + w_a / 2 + 0.02, r_mean, width=w_a, color=PALETTE["amber"], label="Retrieval (20 nearest)", zorder=3)

    # Plot one-sided 95% UCB whiskers upward from mean
    ax1.errorbar(
        x_a - w_a / 2 - 0.02, u_mean, yerr=[np.zeros(3), u_ucb - u_mean],
        fmt="none", ecolor="#0A2E5C", elinewidth=1.4, capsize=3.5, zorder=4,
    )
    ax1.errorbar(
        x_a + w_a / 2 + 0.02, r_mean, yerr=[np.zeros(3), r_ucb - r_mean],
        fmt="none", ecolor="#874C0E", elinewidth=1.4, capsize=3.5, zorder=4,
    )

    for xi, ym, yu in zip(x_a - w_a / 2 - 0.02, u_mean, u_ucb):
        ax1.text(xi, yu * 1.18, f"{ym*1e3:.2f}e-3", ha="center", va="bottom", fontsize=6.6, color=PALETTE["blue_main"], fontweight="bold")
    for xi, ym, yu in zip(x_a + w_a / 2 + 0.02, r_mean, r_ucb):
        ax1.text(xi, yu * 1.18, f"{ym*1e3:.2f}e-3", ha="center", va="bottom", fontsize=6.6, color="#9A5B13", fontweight="bold")

    ax1.axhline(0.010, color=PALETTE["red_strong"], lw=1.5, ls="--", zorder=2)
    ax1.text(0.02, 0.0118, "Reopen Gate: 0.010 (6/6 KILL)", color=PALETTE["red_strong"], fontsize=7.5, fontweight="bold", ha="left", va="bottom")

    ax1.set_yscale("log")
    ax1.set_ylim(5e-5, 0.042)
    ax1.set_xticks(x_a)
    ax1.set_xticklabels(ks_lbl, fontsize=8.0)
    ax1.set_ylabel("Relaxed Upper Bound Δmax (Log Scale)")
    ax1.set_title("A. R36-C3 MassBank (600 DEV, 0.02 Da)\n6/6 Killed: 6x–42x Below Gate", pad=9)
    ax1.grid(axis="y", which="major", color="#E2E8F0", lw=0.6, zorder=0)
    ax1.legend(loc="upper right", bbox_to_anchor=(0.99, 0.77), fontsize=7.1)

    ax1.text(
        0.03, 0.77,
        "Shared-boot max UCB95:\n• Δmax ≤ 0.00161\n• M≥3 = 0.98%–2.34% (<5%)\n• 91.6%–97.6% isolated M1",
        transform=ax1.transAxes, ha="left", va="top", fontsize=6.6,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.8),
        zorder=6,
    )

    # ---- Panel B: R36-C2 Fluvius 152-bit Metric Reversal (Pairwise vs Q1 vs Real Single-Hole Q2) ----
    c2_names = ["CT-ADAPT\n(Exact Q1)", "CT-PRUNE5\n(110+24b)", "TOPHEAVY\n7-Band*", "4BAND\n(16,16,16,24)", "REPLAY\nPCA"]
    x_b = np.arange(len(c2_names))
    w_b = 0.25
    e2_vals = [17.78, 21.20, 12.94, 10.63, 33.63]
    e1_vals = [0.00, 1.18, 13.76, 67.37, 45.49]
    q2_vals = [6.42, 7.63, 11.39, 74.56, 45.05]

    b1 = ax2.bar(x_b - w_b - 0.015, e2_vals, width=w_b, color=PALETTE["blue_main"], label="e2: All-Pairs Error (%)", zorder=3)
    b2 = ax2.bar(x_b, e1_vals, width=w_b, color=PALETTE["amber"], label="e1: Q1 Contiguous Error (%)", zorder=3)
    b3 = ax2.bar(x_b + w_b + 0.015, q2_vals, width=w_b, color=PALETTE["teal"], label="Real Q2 Single-Hole Error (%)", zorder=3)

    for bars, col in [(b1, PALETTE["blue_main"]), (b2, "#9A5B13"), (b3, "#1E666E")]:
        for rect in bars:
            v = rect.get_height()
            ax2.text(
                rect.get_x() + rect.get_width() / 2,
                v + 1.1,
                f"{v + 1e-9:.1f}",
                ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=col,
            )

    ax2.axhline(5.0, color=PALETTE["red_strong"], lw=1.25, ls="--", zorder=2)
    ax2.text(4.46, 5.0, "Q1≤5%\ngate", color=PALETTE["red_strong"], fontsize=6.8, fontweight="bold", ha="left", va="center",
             bbox=dict(facecolor="white", edgecolor="none", pad=0.20, alpha=0.9))

    ax2.set_xticks(x_b)
    ax2.set_xticklabels(c2_names, fontsize=7.5)
    ax2.set_xlim(-0.55, 5.05)
    ax2.set_ylim(0, 88.5)
    ax2.set_ylabel("Mean Error Across 390 DEV Meters (%)")
    ax2.set_title("B. R36-C2 Fluvius (47,190 Blocks, 152b)\nPairwise vs Real Single-Hole Reversal", pad=9)
    ax2.grid(axis="y", color="#E2E8F0", lw=0.6, zorder=0)
    ax2.legend(loc="upper left", fontsize=7.0)

    ax2.text(
        0.025, 0.72,
        "*Primary challenger KILLED:\n e1=13.76% > 5% (2/390 pass)\nExploratory Hard Q2 (max excl.):\n TOPHEAVY 18.0% vs ADAPT 20.4%",
        transform=ax2.transAxes, ha="left", va="top", fontsize=6.55,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#FFFBEB", edgecolor="#FCD34D", lw=0.8),
        zorder=6,
    )

    # ---- Panel C: R36-C1 ETOPO 2022 (38 All-Positive Tiles, Audit-Clean Active Area) ----
    c1_names = ["COMP-\nEVENT", "COMP-\nADAPT", "DEM-\nDCT", "DEM-\nHAAR", "PROP\n(Killed)", "COMP-\nFIXED"]
    x_c = np.arange(len(c1_names))
    w_c = 0.35
    # Audit-verified 38 all-positive tiles NMAE (%) where active_area == public full-tile area!
    n4k = [1.758, 2.092, 2.529, 3.212, 5.836, 12.115]
    n8k = [0.461, 0.731, 2.017, 1.770, 0.753, 4.281]

    c4 = ax3.bar(x_c - w_c / 2 - 0.025, n4k, width=w_c, color=PALETTE["blue_secondary"], label="4,096 bits (0.25 bpp)", zorder=3)
    c8 = ax3.bar(x_c + w_c / 2 + 0.025, n8k, width=w_c, color=PALETTE["green_dark"], label="8,192 bits (0.50 bpp)", zorder=3)

    for rect, v in zip(c4, n4k):
        ax3.text(rect.get_x() + rect.get_width() / 2, v + 0.22, f"{v:.2f}%", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=PALETTE["blue_main"])
    for rect, v in zip(c8, n8k):
        ax3.text(rect.get_x() + rect.get_width() / 2, v + 0.22, f"{v:.2f}%", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=PALETTE["green_dark"])

    ax3.set_xticks(x_c)
    ax3.set_xticklabels(c1_names, fontsize=7.6)
    ax3.set_ylim(0, 14.3)
    ax3.set_ylabel("Mean Tile NMAE (%) — 38 All-Positive Tiles")
    ax3.set_title("C. R36-C1 ETOPO 2022 (Audit-Clean Stratum)\nPROP Killed (H_g=1.83%), EVENT Leads Replay", pad=9)
    ax3.grid(axis="y", color="#E2E8F0", lw=0.6, zorder=0)
    ax3.legend(loc="upper left", fontsize=7.2)

    ax3.text(
        0.025, 0.80,
        "Stage-1 KILL (40 tiles):\n• Mean H_g = 1.83% (0/40 ≥ 10%)\n• Pooled D/V = 1.28%\nExploratory (38 all-pos, audit LCB):\n• EVENT vs DCT: −30.5% / −77.2%\n• Note: 2 mixed tiles had uncharged area",
        transform=ax3.transAxes, ha="left", va="top", fontsize=6.55,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.8),
        zorder=6,
    )

    fig.suptitle(
        "Round 36 Real-Data Challenge & Independent Audit (0/3 Advanced, 0.0 GPU-min): Three Decisive DEV Kills & Two Exploratory Discoveries",
        fontsize=10.4, fontweight="bold", y=0.96,
    )

    out_base = os.path.join(OUT_DIR, "fig_R36_most_explanatory")
    fig.savefig(out_base + ".png", dpi=300)
    fig.savefig(out_base + ".pdf")
    plt.close(fig)
    print(f"Saved {out_base}.png and {out_base}.pdf")


if __name__ == "__main__":
    main()
