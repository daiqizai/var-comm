#!/usr/bin/env python3
"""Generate publication-ready Figure for Round 37 (Cycle 10 R1: Fresh-Object Broad Exploration 0/7 Gate Closure).

Three panels following figures4papers house style (PALETTE, clean spines, 300 DPI PNG + vector PDF):
  (A) L2 Endpoint-vs-Grid Collapse (Blind-1 across 136 exact gap laws + Blind-2 bounded-score & 6-call box):
      Plots exact V_T(F_4) = 0.5 + 1.6 F_4 vs V_P = 5.0 across the 136-law grid, highlighting that
      Transient wins on 124/136 laws (only 12/136 flip to Persistent; uniform grid gain = 0.306%),
      while observing 3 nine-slot gaps at Dispersed flips the posterior back to Transient (2.82 vs 2.60).
  (B) L1 Exact Witnesses vs. Zero-Learning & 1-Bit Killers (Blind-5 exhaustive 2,627,625-partition
      audit + structured summary of REV elementary killers for Blind-4, Blind-6, Blind-3, Blind-7).
  (C) R37-REV 4-Axis Stacked Blind Scorecard (0/7 vs 28/40 Gate), visually separating strong
      Mathematical Soundness (7-9/10) & Falsifiability (6-9/10) from collapsed Non-Triviality (1-4/10)
      and Real-Data Headroom (1-5/10).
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
    "green_3": "#8BCF8B",
    "red_strong": "#B64342",
    "amber": "#D9822B",
    "violet": "#9A4D8E",
    "teal": "#42949E",
    "neutral": "#94A3B8",
}

WT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT_DIR = os.path.join(WT, "rounds", "R37", "summary")
os.makedirs(OUT_DIR, exist_ok=True)


def main():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 9.1,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.9,
        "axes.linewidth": 1.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 8.1,
        "ytick.labelsize": 8.2,
        "legend.frameon": False,
        "legend.fontsize": 7.3,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(18.2, 5.55), gridspec_kw={"width_ratios": [1.05, 0.98, 1.15]}
    )
    fig.subplots_adjust(left=0.045, right=0.985, bottom=0.145, top=0.80, wspace=0.52)

    # ---- Panel A: Blind-1 136-Law Grid (V_T vs V_P) & ACK-Posterior Flip ----
    f4_vals = []
    vt_vals = []
    for i in range(16):
        for j in range(16 - i):
            p = i / 15.0
            q = j / 15.0
            f4 = 4.0 - (3.0 * p + q) / 2.0
            vt = 0.5 + 1.6 * f4
            f4_vals.append(f4)
            vt_vals.append(vt)
    f4_arr = np.array(f4_vals)
    vt_arr = np.array(vt_vals)
    mask_p = vt_arr < 5.0
    mask_t = ~mask_p

    # Shaded regions
    f4_crit = (5.0 - 0.5) / 1.6  # 2.8125
    ax1.axvspan(2.42, f4_crit, color="#FEF2F2", alpha=0.85, zorder=0)
    ax1.axvspan(f4_crit, 4.08, color="#EFF6FF", alpha=0.65, zorder=0)
    ax1.axvline(f4_crit, color=PALETTE["amber"], ls=":", lw=1.2, zorder=2)

    # Lines & grid points
    f4_line = np.linspace(2.45, 4.05, 100)
    ax1.plot(f4_line, 0.5 + 1.6 * f4_line, color=PALETTE["blue_main"], lw=1.8, label=r"$V_T = 0.5 + 1.6 F_4$", zorder=3)
    ax1.axhline(5.0, color=PALETTE["red_strong"], lw=1.6, ls="--", label=r"$V_P = 5.0$ (Persistent)", zorder=3)

    # Scatter unique F4 bins weighted visually
    ax1.scatter(f4_arr[mask_t], vt_arr[mask_t], s=26, color=PALETTE["blue_secondary"], alpha=0.75,
                edgecolor="white", lw=0.35, label="Transient wins (124/136)", zorder=4)
    ax1.scatter(f4_arr[mask_p], vt_arr[mask_p], s=32, color=PALETTE["red_strong"], alpha=0.90,
                edgecolor="white", lw=0.4, label="Persistent wins (12/136)", zorder=5)

    # Endpoints callouts
    ax1.annotate(
        "Dispersed\n(4.50 vs 5.00)",
        xy=(2.50, 4.50), xytext=(2.52, 3.35),
        fontsize=7.3, fontweight="bold", color=PALETTE["red_strong"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=1.1),
        bbox=dict(facecolor="white", edgecolor="#FCA5A5", boxstyle="round,pad=0.22", lw=0.7),
        zorder=6,
    )
    ax1.annotate(
        "Regular\n(6.90 vs 5.00)",
        xy=(4.00, 6.90), xytext=(3.42, 7.12),
        fontsize=7.3, fontweight="bold", color=PALETTE["blue_main"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=1.1),
        bbox=dict(facecolor="white", edgecolor="#93C5FD", boxstyle="round,pad=0.22", lw=0.7),
        zorder=6,
    )

    ax1.text(
        0.975, 0.045,
        "L2 Grid & Channel Audit:\n"
        "• Blind-1 uniform grid gain: 0.306%\n"
        "• After 3 nine-slot gaps at Dispersed:\n"
        "  ACK posterior flips T ahead (2.82>2.60)\n"
        "• Blind-2 bounded-score gain: 0.53 / 0.09 pp;\n"
        "  6-call law underdetermined (0 vs 64/256)",
        transform=ax1.transAxes, ha="right", va="bottom", multialignment="left", fontsize=6.7,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.8),
        zorder=6,
    )

    ax1.set_xlim(2.42, 4.08)
    ax1.set_ylim(2.90, 7.65)
    ax1.set_xlabel(r"Truncated Gap Moment $F_4(H) = \mathbb{E}_H[\min(G, 4)]$")
    ax1.set_ylabel("Expected Priority Benefit (Witness Units)")
    ax1.set_title("A. L2 Endpoint vs. Grid-Average Collapse\n(Blind-1 136-Law Grid & Blind-2 Audit)", pad=9)
    ax1.grid(axis="y", color="#E2E8F0", lw=0.6, zorder=1)
    ax1.legend(loc="upper left", fontsize=6.85)

    # ---- Panel B: L1 Exact Witnesses vs. Zero-Learning & 1-Bit Killers ----
    methods_b = [
        "Pairwise\n(Supplied)",
        "Task VQ\n(Supplied)",
        "REV Parity\n(Zero-Learn)",
        "Union\nCeiling",
    ]
    vals_b = [20.1849, 23.3008, 24.7408, 25.5042]
    cols_b = [PALETTE["neutral"], PALETTE["blue_main"], PALETTE["green_dark"], PALETTE["amber"]]
    x_b = np.arange(len(methods_b))
    bars_b = ax2.bar(x_b, vals_b, width=0.56, color=cols_b, edgecolor="white", lw=0.7, zorder=3)

    for rect, v in zip(bars_b, vals_b):
        ax2.text(
            rect.get_x() + rect.get_width() / 2,
            v + 0.30,
            f"{v:.2f}%",
            ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1E293B",
        )

    ax2.annotate(
        "+3.12 pp\n(metric swap)",
        xy=(1.0, 25.0), xytext=(0.25, 29.0),
        fontsize=7.0, fontweight="bold", color=PALETTE["blue_main"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=1.0),
        ha="center", zorder=5,
    )
    ax2.annotate(
        "+1.44 pp over\nproposed!",
        xy=(2.0, 26.4), xytext=(2.10, 29.8),
        fontsize=7.1, fontweight="bold", color=PALETTE["green_dark"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["green_dark"], lw=1.1),
        ha="center", zorder=5,
    )

    ax2.text(
        0.50, 0.035,
        "L1 Elementary Killers Across All 5 Candidates:\n"
        "• Blind-4: 1 bit 1[last range > 2] reproduces MSE 0.25\n"
        "• Blind-6: 1 bit 1[y > x] hits 0.75; arXiv:2610.08884\n"
        "• Blind-3: 153b ternary sends all 96 events losslessly\n"
        "• Blind-7: 48-byte buffer + cold restart -> 0 pp gap",
        transform=ax2.transAxes, ha="center", va="bottom", multialignment="left", fontsize=6.6,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#FFFBEB", edgecolor="#FCD34D", lw=0.8),
        zorder=6,
    )

    ax2.set_xticks(x_b)
    ax2.set_xticklabels(methods_b, fontsize=7.6)
    ax2.set_ylim(0, 33.5)
    ax2.set_ylabel("Exact Complete-Lookup Accuracy (%)")
    ax2.set_title("B. Blind-5 Exhaustive 2.63M-Partition Audit\n& Elementary L1 Collapse Remedies", pad=9)
    ax2.grid(axis="y", color="#E2E8F0", lw=0.6, zorder=0)

    # ---- Panel C: R37-REV 4-Axis Stacked Blind Scorecard (0/7 vs 28/40 Gate) ----
    # (label, Math, NonTriv, Headroom, Falsif, verdict)
    rows_c = [
        ("Blind-4: Rainflow (DEFER)",     9, 4, 5, 8, "26"),
        ("Blind-5: Bibliog. VQ (KILL)",   9, 2, 3, 9, "23"),
        ("Blind-1: Gap tracking (DEFER)", 7, 4, 4, 7, "22"),
        ("Blind-2: Multi-hop (DEFER)",    7, 4, 4, 6, "21"),
        ("Blind-6: Stopping (KILL)",      9, 1, 3, 8, "21"),
        ("Blind-3: Sel. OR flip (KILL)",  8, 2, 1, 9, "20"),
        ("Blind-7: Warm diff. (KILL)",    8, 2, 3, 7, "20"),
    ]
    y_c = np.arange(len(rows_c))[::-1]
    lbls_c = [r[0] for r in rows_c]
    s_math = np.array([r[1] for r in rows_c])
    s_nont = np.array([r[2] for r in rows_c])
    s_head = np.array([r[3] for r in rows_c])
    s_fals = np.array([r[4] for r in rows_c])
    tags_c = [r[5] for r in rows_c]

    h = 0.60
    ax3.barh(y_c, s_math, height=h, color=PALETTE["blue_main"], edgecolor="white", lw=0.5, label="Math (7-9)", zorder=3)
    ax3.barh(y_c, s_nont, left=s_math, height=h, color=PALETTE["red_strong"], edgecolor="white", lw=0.5, label="NonTriv (1-4)", zorder=3)
    ax3.barh(y_c, s_head, left=s_math + s_nont, height=h, color=PALETTE["amber"], edgecolor="white", lw=0.5, label="Headroom (1-5)", zorder=3)
    ax3.barh(y_c, s_fals, left=s_math + s_nont + s_head, height=h, color=PALETTE["teal"], edgecolor="white", lw=0.5, label="Falsif (6-9)", zorder=3)

    # Numeric segment labels inside bars where wide enough
    for idx, yp in enumerate(y_c):
        vals = [s_math[idx], s_nont[idx], s_head[idx], s_fals[idx]]
        lefts = [0, vals[0], vals[0] + vals[1], vals[0] + vals[1] + vals[2]]
        for v, lf in zip(vals, lefts):
            if v >= 2:
                ax3.text(lf + v / 2.0, yp, str(v), ha="center", va="center",
                         fontsize=7.2, fontweight="bold", color="white", zorder=5)
            else:
                ax3.text(lf + v / 2.0, yp, str(v), ha="center", va="center",
                         fontsize=6.5, fontweight="bold", color="white", zorder=5)
        tot = sum(vals)
        is_defer = "DEFER" in lbls_c[idx]
        tcol = PALETTE["green_dark"] if tot == 26 else (PALETTE["blue_main"] if is_defer else PALETTE["red_strong"])
        ax3.text(
            tot + 0.40, yp, tags_c[idx],
            va="center", ha="left", fontsize=8.0, fontweight="bold", color=tcol, zorder=5,
        )

    ax3.axvline(28.0, color=PALETTE["red_strong"], lw=1.45, ls="--", zorder=4)
    ax3.text(
        28.55, len(rows_c) - 0.12, "Gate\n28/40",
        color=PALETTE["red_strong"], fontsize=7.6, fontweight="bold", ha="left", va="top",
    )

    ax3.set_yticks(y_c)
    ax3.set_yticklabels(lbls_c, fontsize=7.8)
    ax3.set_xlim(0, 34.5)
    ax3.set_ylim(-0.65, len(rows_c) + 0.55)
    ax3.set_xlabel("R37-REV Independent Blind Score (/40 = 4 × 10 Axes)")
    ax3.set_title("C. R37-REV Stacked Scorecard (0/7 Advanced)\nStrong Math vs. Collapsed Non-Triviality", pad=9)
    ax3.grid(axis="x", color="#E2E8F0", lw=0.6, zorder=0)
    ax3.legend(loc="upper center", ncol=2, fontsize=6.9, columnspacing=0.9, handletextpad=0.4)

    fig.suptitle(
        "Round 37 Fresh-Object Review (0/7 Advanced, 0.0 GPU-min): Valid Mathematical Witnesses vs. Elementary 1-Bit, Grid-Average & Prior-Art Killers",
        fontsize=10.3, fontweight="bold", y=0.96,
    )

    out_base = os.path.join(OUT_DIR, "fig_R37_most_explanatory")
    fig.savefig(out_base + ".png", dpi=300)
    fig.savefig(out_base + ".pdf")
    plt.close(fig)
    print(f"Saved {out_base}.png and {out_base}.pdf")


if __name__ == "__main__":
    main()
