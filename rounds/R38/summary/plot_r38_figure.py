#!/usr/bin/env python3
"""Generate publication-ready Figure for Round 38 (Cycle 10 R2: Cross-Domain Transfer 0/7 Gate Closure).

Three panels following figures4papers house style (PALETTE, clean spines, 300 DPI PNG + vector PDF):
  (A) Blind-1 (Math 10/10, 817,602 Closure Families) Exact Accuracy Ladder vs. REV Packed-OR Killers:
      Distributive/3-OR (83.51%) -> Partition-Factored (85.50%) -> REV 4-Test Packed OR (86.76%,
      within 0.27 pp!) -> Proposed Non-Distributive & REV 5-Test Packed OR (87.03%) vs Centralized
      3b VQ (92.79%), plus independent-edge fragility box.
  (B) Layer-2 Additive-Separation Collapse (Blind-2, Blind-4, Blind-6):
      Grouped bars contrasting reported 2-buffer Joint-vs-Additive gains (6.08, 3.08, 3.05 pp) against
      residual over elementary non-additive competitors (0.00, 0.00, 0.00 pp: 4-term circuit, scalar
      shortage sign, separable link index), plus L1 elementary-extension killer box (Blind-3/5/7).
  (C) R38-REV 4-Axis Stacked Blind Scorecard (0/7 vs 28/40 Gate), highlighting the extreme scissor
      between near-perfect Math (8-10/10, mean 9.0) and collapsed Real-Data Headroom (1-3/10, mean 2.0).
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
OUT_DIR = os.path.join(WT, "rounds", "R38", "summary")
os.makedirs(OUT_DIR, exist_ok=True)


def main():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 9.0,
        "axes.titlesize": 9.7,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.8,
        "axes.linewidth": 1.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 8.1,
        "legend.frameon": False,
        "legend.fontsize": 7.1,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(18.4, 5.60), gridspec_kw={"width_ratios": [1.05, 1.02, 1.15]}
    )
    fig.subplots_adjust(left=0.044, right=0.985, bottom=0.16, top=0.80, wspace=0.52)

    # ---- Panel A: Blind-1 Exact Closure Ladder vs REV Packed-OR Killers ----
    labels_a = [
        "Distributive /\n3 OR Reg.\n(927/1110)",
        "Partition-\nFactored\n(949/1110)",
        "REV 4-Test\nPacked OR\n(963/1110)",
        "Non-Dist. /\n5-Test OR\n(966/1110)",
        "Centralized\n3b VQ\n(1030/1110)",
    ]
    vals_a = [927 / 11.10, 949 / 11.10, 963 / 11.10, 966 / 11.10, 1030 / 11.10]
    cols_a = [PALETTE["neutral"], PALETTE["blue_secondary"], PALETTE["amber"], PALETTE["blue_main"], PALETTE["teal"]]
    x_a = np.arange(len(labels_a))
    bars_a = ax1.bar(x_a, vals_a, width=0.58, color=cols_a, edgecolor="white", lw=0.7, zorder=3)

    for rect, v in zip(bars_a, vals_a):
        ax1.text(
            rect.get_x() + rect.get_width() / 2,
            v + 0.35,
            f"{v:.2f}%",
            ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1E293B",
        )

    ax1.annotate(
        "Only −0.27 pp\n(kills 0.5 pp gate;\n5-test ties exact!)",
        xy=(2.0, 88.2), xytext=(1.35, 94.3),
        fontsize=6.9, fontweight="bold", color="#9A5B13", ha="center",
        arrowprops=dict(arrowstyle="->", color=PALETTE["amber"], lw=1.15),
        bbox=dict(facecolor="#FFFBEB", edgecolor="#FCD34D", boxstyle="round,pad=0.22", lw=0.75),
        zorder=6,
    )

    ax1.text(
        0.025, 0.04,
        "Blind-1 Distributional Fragility (REV):\n"
        "• Indep. edge p∈[0.01,0.50]: peak 1.39 pp (<1.5)\n"
        "• +15 empty-graph mass: part. gap -> 0.17 pp\n"
        "• Hypertext 2009: ~27 disjoint 4-user groups",
        transform=ax1.transAxes, ha="left", va="bottom", multialignment="left", fontsize=6.55,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.8),
        zorder=6,
    )

    ax1.set_xticks(x_a)
    ax1.set_xticklabels(labels_a, fontsize=7.0)
    ax1.set_ylim(74.0, 99.5)
    ax1.set_ylabel("Pairwise Connectivity Accuracy (%)")
    ax1.set_title("A. Blind-1 (Math 10/10, 817k Families)\nvs. REV Packed-OR & Centralized Killers", pad=9)
    ax1.grid(axis="y", color="#E2E8F0", lw=0.6, zorder=0)

    # ---- Panel B: L2 Additive-Gap Collapse & L1 Elementary Extensions ----
    cands_b = ["Blind-2\n(Maneuver)", "Blind-4\n(Matching)", "Blind-6\n(Pose Graph)"]
    x_b = np.arange(len(cands_b))
    w_b = 0.25

    add_gap = [6.077, 3.082, 3.051]
    elem_res = [0.0, 0.0, 0.0]
    weak_res = [1.129, 0.652, 0.211]  # Blind-2: 4-expert res; Blind-4: frac-served add gap; Blind-6: link-only regret

    b1 = ax2.bar(x_b - w_b, add_gap, width=w_b, color=PALETTE["blue_main"], label="Reported 2-Buf Additive Gap", zorder=3)
    b2 = ax2.bar(x_b, weak_res, width=w_b, color=PALETTE["amber"], label="Simple Metric / 4-Exp / Link-Only", zorder=3)
    b3 = ax2.bar(x_b + w_b, elem_res, width=w_b, color=PALETTE["red_strong"], label="Residual vs Elementary Rule (=0!)", zorder=3)

    for rect, v in zip(b1, add_gap):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 0.14, f"{v:.2f}",
                 ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=PALETTE["blue_main"])
    weak_tags = ["1.13\n(4-exp)", "0.65\n(frac.)", "0.21\n(1-link)"]
    for rect, v, tg in zip(b2, weak_res, weak_tags):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 0.14, tg,
                 ha="center", va="bottom", fontsize=6.55, fontweight="bold", color="#9A5B13")
    for rect in b3:
        ax2.text(rect.get_x() + rect.get_width() / 2, 0.14, "0.00",
                 ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=PALETTE["red_strong"])

    ax2.text(
        0.50, 0.965,
        "L1 Elementary-Extension Killers (Blind-3 / 5 / 7):\n"
        "• Blind-3: 6-motif integer threshold (|w|≤3) hits exact 726\n"
        "• Blind-5: utility (0,102,203,300) -> 0.00 pp lottery headroom\n"
        "• Blind-7: (S0,S4,S8) 0.1791 & Lloyd 0.1670 << 0.1978",
        transform=ax2.transAxes, ha="center", va="top", multialignment="left", fontsize=6.55,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=0.8),
        zorder=6,
    )

    ax2.set_xticks(x_b)
    ax2.set_xticklabels(cands_b, fontsize=8.0)
    ax2.set_ylim(0, 9.8)
    ax2.set_ylabel("Advantage / Residual (Percentage Points)")
    ax2.set_title("B. Why Additive Separation Fails L2\n& Elementary Extensions Kill L1", pad=9)
    ax2.grid(axis="y", color="#E2E8F0", lw=0.6, zorder=0)
    ax2.legend(loc="center right", bbox_to_anchor=(0.99, 0.61), fontsize=6.65)

    # ---- Panel C: R38-REV 4-Axis Stacked Blind Scorecard (0/7 vs 28/40 Gate) ----
    rows_c = [
        ("Blind-1: CRDT algebra (DEFER)",  10, 6, 3, 7, "26"),
        ("Blind-5: IC lottery (DEFER)",     9, 5, 2, 6, "22"),
        ("Blind-7: Ising wall (KILL)",      9, 3, 3, 7, "22"),
        ("Blind-3: DFA compiler (KILL)",    9, 3, 2, 7, "21"),
        ("Blind-6: Pose graph (KILL)",      9, 2, 2, 5, "18"),
        ("Blind-4: Reserve match (KILL)",   9, 2, 1, 5, "17"),
        ("Blind-2: Maneuver plan (KILL)",   8, 2, 1, 4, "15"),
    ]
    y_c = np.arange(len(rows_c))[::-1]
    lbls_c = [r[0] for r in rows_c]
    s_math = np.array([r[1] for r in rows_c])
    s_nont = np.array([r[2] for r in rows_c])
    s_head = np.array([r[3] for r in rows_c])
    s_fals = np.array([r[4] for r in rows_c])
    tags_c = [r[5] for r in rows_c]

    h = 0.60
    ax3.barh(y_c, s_math, height=h, color=PALETTE["blue_main"], edgecolor="white", lw=0.5, label="Math (8-10)", zorder=3)
    ax3.barh(y_c, s_nont, left=s_math, height=h, color=PALETTE["red_strong"], edgecolor="white", lw=0.5, label="NonTriv (2-6)", zorder=3)
    ax3.barh(y_c, s_head, left=s_math + s_nont, height=h, color=PALETTE["amber"], edgecolor="white", lw=0.5, label="Headroom (1-3)", zorder=3)
    ax3.barh(y_c, s_fals, left=s_math + s_nont + s_head, height=h, color=PALETTE["teal"], edgecolor="white", lw=0.5, label="Falsif (4-7)", zorder=3)

    for idx, yp in enumerate(y_c):
        vals = [s_math[idx], s_nont[idx], s_head[idx], s_fals[idx]]
        lefts = [0, vals[0], vals[0] + vals[1], vals[0] + vals[1] + vals[2]]
        for v, lf in zip(vals, lefts):
            fs = 7.1 if v >= 2 else 6.4
            ax3.text(lf + v / 2.0, yp, str(v), ha="center", va="center",
                     fontsize=fs, fontweight="bold", color="white", zorder=5)
        tot = sum(vals)
        is_defer = "DEFER" in lbls_c[idx]
        tcol = PALETTE["green_dark"] if tot == 26 else (PALETTE["blue_main"] if is_defer else PALETTE["red_strong"])
        ax3.text(tot + 0.45, yp, tags_c[idx], va="center", ha="left",
                 fontsize=8.0, fontweight="bold", color=tcol, zorder=5)

    ax3.axvline(28.0, color=PALETTE["red_strong"], lw=1.45, ls="--", zorder=4)
    ax3.text(28.55, len(rows_c) - 0.12, "Gate\n28/40",
             color=PALETTE["red_strong"], fontsize=7.6, fontweight="bold", ha="left", va="top")

    ax3.set_yticks(y_c)
    ax3.set_yticklabels(lbls_c, fontsize=7.7)
    ax3.set_xlim(0, 34.5)
    ax3.set_ylim(-0.65, len(rows_c) + 0.55)
    ax3.set_xlabel("R38-REV Independent Blind Score (/40 = 4 × 10 Axes)")
    ax3.set_title("C. R38-REV Stacked Scorecard (0/7 Advanced)\n9.0/10 Math vs. 2.0/10 Real-Data Headroom", pad=9)
    ax3.grid(axis="x", color="#E2E8F0", lw=0.6, zorder=0)
    ax3.legend(loc="upper center", ncol=2, fontsize=6.9, columnspacing=0.9, handletextpad=0.4)

    fig.suptitle(
        "Round 38 Cross-Domain Transfer Review (0/7 Advanced, 0.0 GPU-min): 817k-Family Algebra, Additive-Separation Collapse & Pivot Beyond Toy Witnesses",
        fontsize=10.2, fontweight="bold", y=0.96,
    )

    out_base = os.path.join(OUT_DIR, "fig_R38_most_explanatory")
    fig.savefig(out_base + ".png", dpi=300)
    fig.savefig(out_base + ".pdf")
    plt.close(fig)
    print(f"Saved {out_base}.png and {out_base}.pdf")


if __name__ == "__main__":
    main()
