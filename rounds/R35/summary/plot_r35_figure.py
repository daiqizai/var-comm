#!/usr/bin/env python3
"""Generate publication-ready Figure for Round 35 (Cycle 9 R3: Overturning Intuitions 0/7 Gate Closure).

Three panels following figures4papers house style (PALETTE, clean spines, 300 DPI PNG + vector PDF):
  (A) Blind-1 Verified Finite-Frame Minimax Separation at n=72 (134-bit payload):
      Exact Cartesian tree Q1 (0% Q1 err) forces >=29.03% worst-case pair error vs 133-bit 4-band
      (16,16,16,24) at 12.44% (-16.59 pp) and R35-REV optimal (15,17,19,21) at 12.17% (-16.86 pp),
      contrasted with Catalan uniform E[P(T)]=882.8 vs random permutation 421.7 (real-data gap).
  (B) Blind-4 Jitter Reversal & Passive 1-Slot Buffer Flip (plus Blind-2 & Blind-7 Tight-Bound Box):
      Without buffer, high-jitter J beats stable S (0.2709 vs 0.2723, beating all 4 additive rules
      0.2724); adding a passive 1-slot buffer flips stable S ahead by 0.79 pp (0.2515 vs 0.2594) and
      restores an exact additive selector.
  (C) R35-REV Independent Blind Scorecard (0/7 Advances vs 28/40 Gate), highlighting Blind-1 (26/40)
      as the #1 Cycle-9 R36 real-data challenge target alongside R34's Blind-2 (26/40).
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
OUT_DIR = os.path.join(WT, "rounds", "R35", "summary")
os.makedirs(OUT_DIR, exist_ok=True)


def main():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 9.3,
        "axes.titlesize": 9.9,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "axes.linewidth": 1.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.3,
        "legend.frameon": False,
        "legend.fontsize": 7.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(16.9, 5.25), gridspec_kw={"width_ratios": [1.02, 1.08, 1.18]}
    )
    fig.subplots_adjust(left=0.052, right=0.985, bottom=0.16, top=0.80, wspace=0.40)

    # ---- Panel A: Blind-1 Verified 16.59 pp Minimax Separation (n=72, <=134b payload) ----
    methods_a = [
        "Exact Q1\nCartesian Tree\n(134b, 0% Q1)",
        "4-Band Rank\n(16,16,16,24)\n(133b)",
        "REV Optimal\n(15,17,19,21)\n(134b)",
    ]
    errs_a = [29.0289, 12.4413, 12.1674]
    cols_a = [PALETTE["red_strong"], PALETTE["blue_main"], PALETTE["green_dark"]]
    x_a = np.arange(len(methods_a))
    bars_a = ax1.bar(x_a, errs_a, width=0.52, color=cols_a, edgecolor="white", lw=0.7, zorder=3)

    for rect, val in zip(bars_a, errs_a):
        ax1.text(
            rect.get_x() + rect.get_width() / 2,
            val + 0.75,
            f"{val:.2f}%",
            ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#1E293B",
        )

    # Horizontal reference line from Bar 0 top & clean gap arrow between Bar 0 and Bar 1
    ax1.plot([0.26, 1.05], [29.0289, 29.0289], color=PALETTE["red_strong"], lw=1.0, ls=":", alpha=0.75, zorder=2)
    ax1.plot([0.46, 0.74], [12.4413, 12.4413], color=PALETTE["blue_main"], lw=1.0, ls=":", alpha=0.75, zorder=2)
    ax1.annotate(
        "",
        xy=(0.52, 29.03), xytext=(0.52, 12.44),
        arrowprops=dict(arrowstyle="<->", color=PALETTE["amber"], lw=1.7),
        zorder=4,
    )
    ax1.text(
        0.60, 21.0,
        "Verified Minimax\nGap: −16.59 pp\n(−16.86 pp opt.)",
        fontsize=7.55, fontweight="bold", color="#9A5B13", ha="left", va="center",
        bbox=dict(facecolor="white", edgecolor="#F1D0A5", boxstyle="round,pad=0.25", lw=0.8),
        zorder=5,
    )

    ax1.set_xticks(x_a)
    ax1.set_xticklabels(methods_a, fontsize=7.9)
    ax1.set_ylim(0, 36.5)
    ax1.set_ylabel("Worst-Case Pairwise Ranking Error (%)")
    ax1.set_title("A. Blind-1 Minimax Separation (n=72)\n& Catalan-to-Real Translation Gap", pad=9)
    ax1.grid(axis="y", color="#E2E8F0", lw=0.6, zorder=0)

    ax1.text(
        0.97, 0.96,
        "Real-data gap (R36 target):\nCatalan E[P(T)] = 882.8\nRand. perm. = 421.7\nFluvius 1,300 meters: TBD",
        transform=ax1.transAxes, ha="right", va="top", fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.8),
        zorder=6,
    )

    # ---- Panel B: Blind-4 Jitter Reversal vs Passive 1-Slot Buffer Flip ----
    groups_b = ["No Buffer\n(Proposal)", "Passive 1-Slot\nBuffer (REV Killer)"]
    x_b = np.arange(len(groups_b))
    w_b = 0.24

    s_vals = [0.27225, 0.25150]
    j_vals = [0.270875, 0.259375]
    add_vals = [0.272375, 0.2554375]  # with buffer, exact additive equals joint avg (0.2515+0.259375)/2 = 0.2554375

    b_s = ax2.bar(x_b - w_b - 0.02, s_vals, width=w_b, color=PALETTE["blue_main"], label="Stable Ch. S (Var=0.60)", zorder=3)
    b_j = ax2.bar(x_b, j_vals, width=w_b, color=PALETTE["amber"], label="Jittered Ch. J (Var=0.90)", zorder=3)
    b_a = ax2.bar(x_b + w_b + 0.02, add_vals, width=w_b, color=PALETTE["teal"], label="Best 4-Act. Additive Avg", zorder=3)

    for bars, col in [(b_s, PALETTE["blue_main"]), (b_j, "#9A5B13"), (b_a, "#1E666E")]:
        for rect in bars:
            v = rect.get_height()
            ax2.text(
                rect.get_x() + rect.get_width() / 2,
                v + 0.0007,
                f"{v + 1e-9:.4f}",
                ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=col,
            )

    # Winner callout badges above each regime
    ax2.text(
        0.0, 0.2768,
        "J wins (−0.14 pp)\nAdditive loses +0.08 pp",
        ha="center", va="bottom", fontsize=7.1, color="#9A5B13", fontweight="bold",
        bbox=dict(facecolor="#FFFBEB", edgecolor="#FCD34D", boxstyle="round,pad=0.22", lw=0.8),
        zorder=5,
    )
    ax2.text(
        1.0, 0.2634,
        "S FLIPS ahead (−0.79 pp!)\nAdditive ties joint exact!",
        ha="center", va="bottom", fontsize=7.1, color=PALETTE["blue_main"], fontweight="bold",
        bbox=dict(facecolor="#EFF6FF", edgecolor="#93C5FD", boxstyle="round,pad=0.22", lw=0.8),
        zorder=5,
    )

    ax2.set_xticks(x_b)
    ax2.set_xticklabels(groups_b, fontsize=8.3)
    ax2.set_ylim(0.244, 0.292)
    ax2.set_ylabel("Expected Decision Loss (Lower is Better)")
    ax2.set_title("B. L2 Fragility: Buffer Reverses Jitter\n(Blind-4) & Exact Tightness (Blind-2/7)", pad=9)
    ax2.grid(axis="y", color="#E2E8F0", lw=0.6, zorder=0)
    ax2.legend(loc="upper right", fontsize=7.0)

    ax2.text(
        0.975, 0.62,
        "Tight L2 Killers:\n• Blind-2: 1[H∈X] ties .2500\n  (L_add,1296 = .2552 tight)\n• Blind-7: P(Z|W) coupling\n  ties 5-data L_ch = 1/8",
        transform=ax2.transAxes, ha="right", va="bottom", fontsize=6.65,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.8),
        zorder=6,
    )

    # ---- Panel C: R35-REV Scorecard (0/7 vs 28/40 Gate) ----
    cands = [
        ("Blind-1: Cartesian tree\nvs Q2 (DEFER — 2 pts!)", 26, PALETTE["green_dark"], "+16.59 pp"),
        ("Blind-2: 1,296-act cycle\n(DEFER — tight lemma)", 20, PALETTE["teal"], "1[H∈X]"),
        ("Blind-3: SO(3) gyro bias\n(KILL — Math 10/10)", 19, PALETTE["red_strong"], "Forster Jac."),
        ("Blind-4: Jitter stopping\n(DEFER — buffer flip)", 19, PALETTE["amber"], "1-slot buf"),
        ("Blind-7: Correlated banks\n(DEFER — coupling)", 16, PALETTE["amber"], "P(Z|W) flaw"),
        ("Blind-5: First-to-pass\nrace (KILL — prior art)", 15, PALETTE["red_strong"], "Alamoudi '24"),
        ("Blind-6: O(3) handedness\n(KILL — Procrustes)", 13, PALETTE["red_strong"], "Moakher '02"),
    ]
    y_c = np.arange(len(cands))[::-1]
    scores = [c[1] for c in cands]
    cols_c = [c[2] for c in cands]
    lbls_c = [c[0] for c in cands]
    tags_c = [c[3] for c in cands]

    ax3.axvline(28.0, color=PALETTE["red_strong"], lw=1.4, ls="--", zorder=2)
    ax3.barh(y_c, scores, height=0.62, color=cols_c, edgecolor="white", lw=0.6, zorder=3)
    ax3.set_yticks(y_c)
    ax3.set_yticklabels(lbls_c, fontsize=7.7)
    ax3.set_xlim(0, 39.5)
    ax3.set_ylim(-0.65, len(cands) - 0.15)
    ax3.set_xlabel("R35-REV Independent Blind Score (/40)")
    ax3.set_title("C. R35-REV Gate Closure (0/7 Advanced)\n& Top Counterexample Assets Retained", pad=9)
    ax3.text(
        28.5, len(cands) - 0.28, "Gate\n28/40",
        color=PALETTE["red_strong"], fontsize=7.6, fontweight="bold", ha="left", va="top",
    )
    ax3.grid(axis="x", color="#E2E8F0", lw=0.6, zorder=0)

    for yp, sc, tg in zip(y_c, scores, tags_c):
        ax3.text(
            sc + 0.55, yp, f"{sc} ({tg})",
            va="center", ha="left", fontsize=7.35, color="#1E293B", zorder=5,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.30, alpha=0.88),
        )

    fig.suptitle(
        "Round 35 Intuition-Overturning Review (0/7 Advanced, 0.0 GPU-min): 16.59 pp Cartesian-Tree Gap, Tight L2 Lemmas & Structural Killers",
        fontsize=10.3, fontweight="bold", y=0.96,
    )

    out_base = os.path.join(OUT_DIR, "fig_R35_most_explanatory")
    fig.savefig(out_base + ".png", dpi=300)
    fig.savefig(out_base + ".pdf")
    plt.close(fig)
    print(f"Saved {out_base}.png and {out_base}.pdf")


if __name__ == "__main__":
    main()
