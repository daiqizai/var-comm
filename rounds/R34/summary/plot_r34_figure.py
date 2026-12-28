#!/usr/bin/env python3
"""Generate publication-ready Figure for Round 34 (Cycle 9 R2: Cross-Domain Transfer 0/7 Gate Closure).

Three panels following figures4papers house style (PALETTE, clean spines, 300 DPI PNG + vector PDF):
  (A) The 3-Action Additive Collapse Discovery (Blind-1 & Blind-4): Expanding from 2 restricted labels
      to 3 ordinary actions lets a strictly additive selector achieve 100% of the exact joint optimum
      (Blind-1: 0.018125 = 0.018125; Blind-4: +0.0100 = +0.0100 gain below 0.180 fixed error).
  (B) Exact Rate-Matched Baseline Power (Blind-7 MIT-BIH Sparse Support B(K,q) vs 256/512/1,024-bit
      budgets + Blind-2 Prüfer-MST Component-Volume Table): showing 23/53/124 active bins fit directly
      at 4 bits/val with exact O(n) receiver DP.
  (C) R34-REV Blind Review Scorecard (0/7 Advances vs 28/40 Gate), separating the 3 top redesign
      candidates (Blind-2: 26/40, Blind-7: 22/40, Blind-5: 20/40) from the 4 refuted/killed items.
"""
import math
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
OUT_DIR = os.path.join(WT, "rounds", "R34", "summary")
os.makedirs(OUT_DIR, exist_ok=True)


def exact_sparse_bits(k, q, n=900):
    if k == 0:
        return 10
    comb = math.comb(n, k)
    return 10 + math.ceil(math.log2(comb)) + k * q


def main():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 9.3,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.1,
        "axes.linewidth": 1.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "legend.frameon": False,
        "legend.fontsize": 7.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.8, 5.2), gridspec_kw={"width_ratios": [1.06, 1.04, 1.18]})
    fig.subplots_adjust(left=0.052, right=0.985, bottom=0.15, top=0.80, wspace=0.41)

    # ---- Panel A: 3-Action Additive Collapse (Blind-1 & Blind-4, % of Joint Optimum Captured) ----
    pols = ["Source-\nonly", "Channel-\nonly", "2-Action\nAdditive", "3-Action\nAdditive\n(REV)", "Joint\nOptimum"]
    # Express both as % of joint optimum gain over naive fixed/commit so both sit on clean 0-100% scale!
    # Blind-1 gains: 0.0025, 0.0100, 0.015625, 0.018125, 0.018125
    b1_raw = [0.0025, 0.0100, 0.015625, 0.018125, 0.018125]
    b1_pct = [100.0 * v / b1_raw[-1] for v in b1_raw]
    # Blind-4 error reduction below 0.180 fixed: 0.0, 0.0, 0.005, 0.010, 0.010
    b4_raw = [0.000, 0.000, 0.005, 0.010, 0.010]
    b4_pct = [100.0 * v / b4_raw[-1] for v in b4_raw]

    x = np.arange(len(pols))
    w = 0.34
    bars1 = ax1.bar(x - w / 2 - 0.02, b1_pct, width=w, color=PALETTE["blue_main"], label="Blind-1 (Opt. Stopping, max .0181)", zorder=3)
    bars2 = ax1.bar(x + w / 2 + 0.02, b4_pct, width=w, color=PALETTE["amber"], label="Blind-4 (Info Design, max .0100)", zorder=3)
    ax1.axhline(100.0, color=PALETTE["red_strong"], lw=1.1, ls="--", alpha=0.8, zorder=2)

    for rect, pct in zip(bars1, b1_pct):
        ax1.text(rect.get_x() + rect.get_width() / 2, pct + 2.0, f"{pct:.0f}%", ha="center", va="bottom", fontsize=6.9,
                 fontweight="bold" if pct >= 99.9 else "normal", color=PALETTE["blue_main"])
    for rect, pct in zip(bars2, b4_pct):
        ax1.text(rect.get_x() + rect.get_width() / 2, pct + 2.0, f"{pct:.0f}%", ha="center", va="bottom", fontsize=6.9,
                 fontweight="bold" if pct >= 99.9 else "normal", color="#9A5B13")

    ax1.set_xticks(x)
    ax1.set_xticklabels(pols, fontsize=7.9)
    ax1.set_ylim(0, 122)
    ax1.set_ylabel("Share of Joint-Optimum Gain Captured (%)")
    ax1.set_title("A. 3-Action Additive Collapse\n(Refutes Blind-1 & Blind-4 Separation)", pad=9)
    ax1.grid(axis="y", color="#E2E8F0", lw=0.6, zorder=0)
    ax1.legend(loc="upper left", fontsize=7.4)

    # ---- Panel B: Exact Sparse Support Bit Cost (Blind-7) + Blind-2 Component Table ----
    ks = np.arange(1, 141)
    for q, col, ls in [(4, PALETTE["green_dark"], "-"), (5, PALETTE["blue_secondary"], "--"), (6, PALETTE["violet"], ":")]:
        bits = [exact_sparse_bits(int(k), q) for k in ks]
        ax2.plot(ks, bits, color=col, lw=2.0, ls=ls, label=f"q={q} b/val (max err ≤ {0.95/(2*(2**q-1)):.3f})", zorder=4)

    for bud, max_k, tx, ty, ha in [
        (256, 23, 27, 200, "left"),
        (512, 53, 57, 456, "left"),
        (1024, 124, 118, 945, "right"),
    ]:
        ax2.axhline(bud, color=PALETTE["red_strong"], lw=1.0, ls="--", alpha=0.75, zorder=2)
        ax2.scatter([max_k], [exact_sparse_bits(max_k, 4)], color=PALETTE["green_dark"], s=28, zorder=5)
        ax2.text(tx, ty, f"{bud}b: K≤{max_k}", fontsize=7.35, color=PALETTE["red_strong"], fontweight="bold", ha=ha,
                 bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.85), zorder=6)

    ax2.set_xlim(0, 145)
    ax2.set_ylim(0, 1320)
    ax2.set_xlabel("Active ECG Bins K (p_i > 0.05 out of n=900)")
    ax2.set_ylabel("Exact Serialized Bits B(K, q)")
    ax2.set_title("B. Lethal Rate-Matched Baseline Power\n(Blind-7 Sparse DP & Blind-2 MST Table)", pad=9)
    ax2.grid(True, color="#E2E8F0", lw=0.6, zorder=0)
    ax2.legend(loc="upper left", fontsize=7.25)

    ax2.text(
        0.975, 0.04,
        "Blind-2 (64-inlet Prüfer MST):\n4,096b → K=4 stages (4,081b)\n8,192b → K=8 stages (8,048b)\n16,384b → K=16 stages (16,367b)",
        transform=ax2.transAxes, ha="right", va="bottom", fontsize=7.05, zorder=6,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.85),
    )

    # ---- Panel C: R34-REV Scorecard (0/7 vs 28/40 Gate) ----
    cands = [
        ("Blind-2: Hydro merge tree\n(DEFER — 2 pts short!)", 26, PALETTE["green_dark"], "Math 10/10"),
        ("Blind-7: ECG displacement\nscheduling (DEFER)", 22, PALETTE["teal"], "Sparse DP"),
        ("Blind-5: MassBank 3-way\nmatching (DEFER)", 20, PALETTE["blue_secondary"], "Gap bound"),
        ("Blind-1: Latency variance\nstopping (KILL)", 18, PALETTE["amber"], "3-timeout"),
        ("Blind-3: Max-plus 2-hop\nworkflow (KILL)", 15, PALETTE["red_strong"], "Star DAG"),
        ("Blind-4: Info design\npooling (KILL)", 11, PALETTE["red_strong"], "3-act add."),
        ("Blind-6: Boxoban reach-\navoid (KILL)", 10, PALETTE["red_strong"], "Verifier opt."),
    ]
    y_c = np.arange(len(cands))[::-1]
    scores = [c[1] for c in cands]
    cols_c = [c[2] for c in cands]
    lbls_c = [c[0] for c in cands]
    tags_c = [c[3] for c in cands]

    ax3.axvline(28.0, color=PALETTE["red_strong"], lw=1.4, ls="--", zorder=2)
    ax3.barh(y_c, scores, height=0.62, color=cols_c, edgecolor="white", lw=0.6, zorder=3)
    ax3.set_yticks(y_c)
    ax3.set_yticklabels(lbls_c, fontsize=7.75)
    ax3.set_xlim(0, 38.5)
    ax3.set_ylim(-0.65, len(cands) - 0.15)
    ax3.set_xlabel("R34-REV Independent Blind Score (/40)")
    ax3.set_title("C. R34-REV Gate Closure (0/7 Advanced)\n& Top Cycle-9 Redesign Candidates", pad=9)
    ax3.text(28.5, len(cands) - 0.28, "Gate\n28/40", color=PALETTE["red_strong"], fontsize=7.6, fontweight="bold", ha="left", va="top")
    ax3.grid(axis="x", color="#E2E8F0", lw=0.6, zorder=0)

    for yp, sc, tg in zip(y_c, scores, tags_c):
        ax3.text(sc + 0.55, yp, f"{sc} ({tg})", va="center", ha="left", fontsize=7.45, color="#1E293B", zorder=5,
                 bbox=dict(facecolor="white", edgecolor="none", pad=0.32, alpha=0.88))

    fig.suptitle(
        "Round 34 Cross-Domain Transfer Review (0/7 Advanced, 0.0 GPU-min): 3-Action Additive Collapse, Exact Rate Bounds & Hydro Merge-Tree Lead",
        fontsize=10.5, fontweight="bold", y=0.96,
    )

    out_base = os.path.join(OUT_DIR, "fig_R34_most_explanatory")
    fig.savefig(out_base + ".png", dpi=300)
    fig.savefig(out_base + ".pdf")
    plt.close(fig)
    print(f"Saved {out_base}.png and {out_base}.pdf")


if __name__ == "__main__":
    main()
