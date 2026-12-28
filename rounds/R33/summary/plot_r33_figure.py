#!/usr/bin/env python3
"""Generate publication-ready Figure for Round 33 (Cycle 9 R1: 0/7 Blind Gate Closure).

Three panels following figures4papers house style (PALETTE, clean spines, 300 DPI PNG + vector PDF):
  (A) Blind-4 (StatsBomb WC 2018, 16 real matches, 382,824 2-player exclusion queries):
      Aligned lossy bit-budget curves (256 / 512 / 1,024 bits/match) showing Proposed Minimal Covers
      (3.984%) trailing Direct Witnesses (2.919%) and Simple 1/2-Player Lossy Bitmap Approx (2.893%).
  (B) Blind-1 (Identical-Sum Cyclic Latency D1+D2 ~ U{3,4,5}): Exact waiting value V_wait(r_s, b)
      vs speculative accuracy b, isolating the narrow switching window 0.50 < b < 0.82 where a
      2-entry deterministic lookup reproduces 100% of the +3.67 pp gain (0.7700 vs 0.7333).
  (C) R33-REV Blind Review Scorecard (0/7 Advances vs 28/40 Admission Gate) grouped by the three
      recurring lethal failure modes diagnosed across all 7 fresh candidates.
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
OUT_DIR = os.path.join(WT, "rounds", "R33", "summary")
os.makedirs(OUT_DIR, exist_ok=True)


def main():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 9.4,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.3,
        "axes.linewidth": 1.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.6,
        "legend.frameon": False,
        "legend.fontsize": 7.9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.2, 5.1), gridspec_kw={"width_ratios": [1.08, 1.04, 1.15]})
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.145, top=0.80, wspace=0.34)

    # ---- Panel A: Blind-4 Real StatsBomb 16-Match Bit-Budget Curves ----
    budgets = np.array([256, 512, 1024])
    x_idx = np.arange(len(budgets))
    series_a = [
        ("Direct answer bitmap", [16.731, 8.493, 7.793], PALETTE["neutral"], "s", "--", 1.8),
        ("Proposed minimal covers", [16.731, 7.797, 3.984], PALETTE["red_strong"], "^", "-", 2.2),
        ("Direct witnesses", [16.731, 7.656, 2.919], PALETTE["blue_secondary"], "o", "-", 2.0),
        ("1/2-player lossy bitmap", [16.731, 7.638, 2.893], PALETTE["green_dark"], "D", "-", 2.3),
    ]
    for label, vals, col, mk, ls, lw in series_a:
        ax1.plot(x_idx, vals, label=label, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=6.0, zorder=4)

    ax1.set_xticks(x_idx)
    ax1.set_xticklabels(["256 b", "512 b", "1,024 b"])
    ax1.set_xlim(-0.18, 2.48)
    ax1.set_ylim(1.2, 18.4)
    ax1.set_xlabel("Aligned Match Budget (bits / match)")
    ax1.set_ylabel("2-Player Exclusion Query Error (%)")
    ax1.set_title("A. Blind-4 Real StatsBomb Audit\n(16 WC-2018 Matches, 382,824 Queries)", pad=9)
    ax1.grid(axis="y", color="#E2E8F0", lw=0.6, zorder=0)
    ax1.legend(loc="upper right", bbox_to_anchor=(0.99, 0.99))

    # Direct endpoint annotations at 1,024 bits (non-overlapping vertical offsets)
    ax1.text(2.07, 7.79, "7.79%", color="#64748B", fontsize=7.9, va="center", ha="left")
    ax1.text(2.07, 4.15, "3.98% (15,250)", color=PALETTE["red_strong"], fontsize=7.9, fontweight="bold", va="center", ha="left")
    ax1.text(2.07, 3.15, "2.92% (11,173)", color=PALETTE["blue_secondary"], fontsize=7.8, va="center", ha="left")
    ax1.text(2.07, 2.15, "2.89% (11,077)", color=PALETTE["green_dark"], fontsize=7.9, fontweight="bold", va="center", ha="left")

    ax1.text(
        0.04, 0.05,
        "42.2% rows multi-witness (955/2,263)\nCover wins 64.4% multi-witness,\nbut loses overall (+439 b lossless)\n& loses to lossy bitmap at 1,024 b",
        transform=ax1.transAxes, ha="left", va="bottom", fontsize=7.25,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.85),
    )

    # ---- Panel B: Blind-1 Cyclic Latency Switching Window & Lookup Collapse ----
    b = np.linspace(0.0, 1.0, 401)
    v_spec = b
    v_wait_H = 0.5 * ((1.0 - 0.82) + np.maximum(b, 0.82))
    v_wait_L = 0.5 * ((1.0 - 0.18) + np.maximum(b, 0.18))
    v_wait_blind = 0.5 * (0.50 + np.maximum(b, 0.50))

    ax2.axvspan(0.50, 0.82, color="#FEF3C7", alpha=0.65, zorder=1, label="Switch window (0.50 < b < 0.82)")
    ax2.plot(b, v_wait_L, color=PALETTE["green_dark"], lw=2.2, label="Wait given s=0 (r=0.18)", zorder=4)
    ax2.plot(b, v_wait_H, color=PALETTE["red_strong"], lw=2.2, label="Wait given s=1 (r=0.82)", zorder=4)
    ax2.plot(b, v_wait_blind, color=PALETTE["neutral"], lw=1.6, ls=":", label="Wait blind (r=0.50)", zorder=3)
    ax2.plot(b, v_spec, color=PALETTE["blue_main"], lw=2.0, ls="--", label="Speculate at t=1 (value = b)", zorder=4)

    # Mark exact witness point b = 0.60
    ax2.scatter([0.60, 0.60, 0.60], [0.71, 0.60, 0.50], color=[PALETTE["green_dark"], PALETTE["blue_main"], PALETTE["red_strong"]], s=34, zorder=5)
    ax2.annotate("b=0.60:\nWait(s=0)=0.71\nSpec=0.60\nWait(s=1)=0.50", xy=(0.60, 0.71), xytext=(0.14, 0.78),
                 fontsize=7.3, arrowprops=dict(arrowstyle="->", color="#334155", lw=0.9),
                 bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#CBD5E1", lw=0.8), zorder=6)

    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(0.18, 1.03)
    ax2.set_xlabel("Speculative Bridge-Query Accuracy (b)")
    ax2.set_ylabel("Conditional Success at t=1 (doc 1 absent)")
    ax2.set_title("B. Blind-1 Equal-Sum Cyclic Latency\n(2-Entry Lookup Reproduces +3.67 pp)", pad=9)
    ax2.grid(True, color="#E2E8F0", lw=0.6, zorder=0)
    ax2.legend(loc="lower right", fontsize=7.25)

    # ---- Panel C: R33-REV Scorecard & 3 Recurring Failure Modes ----
    cands = [
        ("Blind-4: StatsBomb\nprovenance (DEFER)", 24, PALETTE["amber"], "Answer-bitmap"),
        ("Blind-1: Cyclic-delay\nretrieval (DEFER)", 19, PALETTE["blue_secondary"], "Channel lookup"),
        ("Blind-2: CAD closure\neditability (DEFER)", 18, PALETTE["violet"], "Bayes opt."),
        ("Blind-6: Code-repair\ncertificates (KILL)", 18, PALETTE["violet"], "Bayes opt."),
        ("Blind-3: Non-commuting\nswap code (KILL)", 16, PALETTE["violet"], "Bayes opt."),
        ("Blind-7: 3rd-order\nMARL parity (DEFER)", 15, PALETTE["blue_secondary"], "Channel lookup"),
        ("Blind-5: Point-track\nhorizon (KILL)", 14, PALETTE["blue_secondary"], "Channel lookup"),
    ]
    y_c = np.arange(len(cands))[::-1]
    scores = [c[1] for c in cands]
    cols_c = [c[2] for c in cands]
    lbls_c = [c[0] for c in cands]
    modes_c = [c[3] for c in cands]

    ax3.axvline(28.0, color=PALETTE["red_strong"], lw=1.4, ls="--", zorder=2)
    ax3.barh(y_c, scores, height=0.62, color=cols_c, edgecolor="white", lw=0.6, zorder=3)
    ax3.set_yticks(y_c)
    ax3.set_yticklabels(lbls_c, fontsize=7.9)
    ax3.set_xlim(0, 36.5)
    ax3.set_ylim(-0.65, len(cands) - 0.15)
    ax3.set_xlabel("R33-REV Independent Blind Score (/40)")
    ax3.set_title("C. R33-REV Gate Closure (0/7 Advanced)\n& Three Lethal Failure Modes", pad=9)
    ax3.text(28.4, len(cands) - 0.35, "Gate\n28/40", color=PALETTE["red_strong"], fontsize=7.7, fontweight="bold", ha="left", va="top")
    ax3.grid(axis="x", color="#E2E8F0", lw=0.6, zorder=0)

    for yp, sc, md in zip(y_c, scores, modes_c):
        ax3.text(sc + 0.55, yp, f"{sc} ({md})", va="center", ha="left", fontsize=7.55, color="#1E293B", zorder=5,
                 bbox=dict(facecolor="white", edgecolor="none", pad=0.35, alpha=0.85))

    fig.suptitle(
        "Round 33 Blind Review (0/7 Advanced, 0.0 GPU-min): Real StatsBomb Bitmap Reversal, Lookup Collapse & Finite-Opt Equivalence",
        fontsize=10.8, fontweight="bold", y=0.96,
    )

    out_base = os.path.join(OUT_DIR, "fig_R33_most_explanatory")
    fig.savefig(out_base + ".png", dpi=300)
    fig.savefig(out_base + ".pdf")
    plt.close(fig)
    print(f"Saved {out_base}.png and {out_base}.pdf")


if __name__ == "__main__":
    main()
