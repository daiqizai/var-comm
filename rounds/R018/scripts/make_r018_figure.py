#!/usr/bin/env python3
"""Render publication-grade 4-panel R018 diagnostic figure (300 DPI PNG + vector PDF)
following figures4papers conventions (PALETTE, top/right spines off, frameless legends, zero overlap).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROUND_DIR = Path(__file__).resolve().parents[1]
FIG_DIR = ROUND_DIR / "figures"

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_2": "#AADCA9",
    "green_3": "#56B870",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral": "#8E8E8E",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "amber": "#D9822B",
}


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "font.size": 10.0,
            "axes.titlesize": 10.7,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.9,
            "axes.linewidth": 1.35,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 8.9,
            "ytick.labelsize": 8.9,
            "xtick.major.width": 1.15,
            "ytick.major.width": 1.15,
            "legend.frameon": False,
            "legend.fontsize": 8.1,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def main() -> None:
    apply_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    exp1 = json.loads(
        (
            ROUND_DIR
            / "exp1_citibike_monotone_semigroup_feedback"
            / "results"
            / "dev_summary.json"
        ).read_text(encoding="utf-8")
    )
    exp2 = json.loads(
        (
            ROUND_DIR
            / "exp2_hpc2n_antichain_interval_coloring"
            / "results"
            / "dev_summary.json"
        ).read_text(encoding="utf-8")
    )

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 10.0))
    fig.subplots_adjust(left=0.075, right=0.98, top=0.93, bottom=0.09, wspace=0.23, hspace=0.36)

    # -----------------------------------------------------------------------
    # Panel (a): R018-EXP1 (DS-053 Citi Bike, 6h Primary, 360 Windows / 90 Days)
    # -----------------------------------------------------------------------
    ax = axes[0, 0]
    m_bytes = exp1["dev_eval_summary"]["mean_closed_bytes"]
    p95_bytes = exp1["dev_eval_summary"]["p95_closed_bytes"]
    items_a = [
        ("bytes_W2_BitmapCoalescence", "W2 Bitmap\nCoalesce", PALETTE["neutral"]),
        ("bytes_W1_Universal", "W1 Univ\n10448^32", PALETTE["neutral"]),
        ("bytes_W3_EnumerativeSubset", "W3 Enum\nSubset", PALETTE["amber"]),
        ("bytes_I1_UnivFallback_q05", "I1 Fdbk\n(q=5%)", PALETTE["red_strong"]),
        ("bytes_I2_CompState_SmartFallback_q05", "I2 Comp\nFdbk", PALETTE["red_2"]),
        ("bytes_W4a_TrainHuffman", "W4a Train\nHuffman", PALETTE["blue_secondary"]),
        ("bytes_W5_AdaptiveMultiMode", "W5 Multi\n1-Way", PALETTE["teal"]),
        ("bytes_W4b_TrainDyadicArith", "W4b Arith\n1-Way", PALETTE["blue_main"]),
        ("bytes_C0_FeasibleMod32", "C0 NoClip\nMod32*", PALETTE["green_3"]),
    ]
    xs_a = np.arange(len(items_a))
    ys_a = [m_bytes[k] for k, _, _ in items_a]
    cols_a = [c for _, _, c in items_a]
    bars = ax.bar(xs_a, ys_a, width=0.58, color=cols_a, edgecolor="#222222", linewidth=0.7)

    # Plot P95 markers
    p95_vals = [p95_bytes[k] for k, _, _ in items_a]
    ax.scatter(
        xs_a,
        p95_vals,
        color="#222222",
        marker="_",
        s=90,
        linewidths=1.8,
        zorder=5,
        label="95th Percentile Closed Bytes",
    )
    ax.axhline(
        m_bytes["bytes_I1_UnivFallback_q05"],
        color=PALETTE["red_strong"],
        linestyle="--",
        linewidth=1.3,
        alpha=0.85,
        label="I1 Feedback Baseline (57.70 B at $q_{\\mathrm{fb}}=5\\%$)",
    )
    for idx_b, (bar_item, yv, p95v) in enumerate(zip(bars, ys_a, p95_vals)):
        top_anchor = max(yv, p95v) if idx_b < 5 else yv
        offset_y = 1.1 if abs(p95v - yv) > 2.5 else (max(yv, p95v) - yv + 1.0)
        ax.text(
            bar_item.get_x() + bar_item.get_width() / 2.0,
            yv + offset_y,
            f"{yv:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.9,
            fontweight="bold",
        )

    w4b_val = m_bytes["bytes_W4b_TrainDyadicArith"]
    i1_val = m_bytes["bytes_I1_UnivFallback_q05"]
    w3_val = m_bytes["bytes_W3_EnumerativeSubset"]
    ax.set_xticks(xs_a)
    ax.set_xticklabels([lbl for _, lbl, _ in items_a], fontsize=7.6)
    ax.set_ylabel("Closed-Frame Cost (Bytes, 0 State Errors)")
    ax.set_ylim(0, 84.0)
    ax.set_title(f"(a) R018-EXP1 (DS-053 Citi Bike 6h): Dyadic Arith Beats Feedback by {i1_val - w4b_val:.2f} B")
    ax.legend(loc="upper left", fontsize=7.6)
    ax.annotate(
        f"Coalescence loses ({w3_val:.2f} > {i1_val:.2f} B)\nyet W4b Arith wins at {w4b_val:.2f} B (K07/K08)!\n*C0 (28 B): 0 no-clip err, 26.6% all-$s_0$ err",
        xy=(7.0, w4b_val + 1.5),
        xytext=(4.35, 65.5),
        fontsize=7.7,
        fontweight="bold",
        color=PALETTE["blue_main"],
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": PALETTE["blue_main"], "lw": 0.8, "alpha": 0.95},
        arrowprops={"arrowstyle": "->", "color": PALETTE["blue_main"], "lw": 1.15},
    )

    # -----------------------------------------------------------------------
    # Panel (b): R018-EXP1 Horizon Sweep (2h, 6h, 12h, 24h) Opposing Monotonicity
    # -----------------------------------------------------------------------
    ax = axes[0, 1]
    sw = exp1["horizon_sweep_dev_eval"]
    hs = [2, 6, 12, 24]
    x_pos = np.arange(len(hs))
    y_w2 = [sw[f"{h}h"]["mean_bytes_W2_BitmapCoalescence"] for h in hs]
    y_w3 = [sw[f"{h}h"]["mean_bytes_W3_EnumerativeSubset"] for h in hs]
    y_w5 = [sw[f"{h}h"]["mean_bytes_W5_AdaptiveMultiMode"] for h in hs]
    y_w4b = [sw[f"{h}h"]["mean_bytes_W4b_TrainDyadicArith"] for h in hs]
    k_nc = [sw[f"{h}h"]["mean_non_coalesced_k"] for h in hs]

    ax.plot(x_pos, y_w2, marker="s", color=PALETTE["neutral"], linestyle=":", linewidth=1.6, label="W2 Bitmap Coalescence 1-Way")
    ax.plot(x_pos, y_w3, marker="^", color=PALETTE["amber"], linestyle="--", linewidth=1.9, label="W3 Enumerative Coalescence Subset")
    ax.axhline(57.70, color=PALETTE["red_strong"], linestyle="-.", linewidth=1.9, label="I1 Billed Feedback ($q_{\\mathrm{fb}}=5\\%$, 57.70 B)")
    ax.axhline(56.00, color=PALETTE["red_2"], linestyle=":", linewidth=1.5, label="I1 Noiseless Feedback ($q_{\\mathrm{fb}}=0$, 56.00 B)")
    ax.plot(x_pos, y_w5, marker="D", color=PALETTE["teal"], linestyle="--", linewidth=1.8, label="W5 Multi-Mode 1-Way (+1B mode)")
    ax.plot(x_pos, y_w4b, marker="o", color=PALETTE["blue_main"], linestyle="-", linewidth=2.4, label="W4b Train Dyadic Arithmetic 1-Way")

    for xi, yv, kv in zip(x_pos, y_w4b, k_nc):
        ax.text(
            xi,
            yv - 2.3,
            f"{yv:.1f} B\n($\\bar{{k}}={kv:.1f}$)",
            ha="center",
            va="top",
            fontsize=7.9,
            color=PALETTE["blue_main"],
            fontweight="bold",
        )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(["2 h\n(1,080 win)", "6 h Primary\n(360 win)", "12 h\n(180 win)", "24 h\n(90 win)"])
    ax.set_xlabel("Event Accumulation Horizon $\\Delta T$")
    ax.set_ylabel("Mean Closed-Frame Cost (Bytes)")
    ax.set_ylim(31.0, 71.5)
    ax.set_title("(b) Horizon Mechanism: Distributional Concentration vs State Forgetting")
    ax.legend(loc="lower right", fontsize=7.6)

    # -----------------------------------------------------------------------
    # Panel (c): R018-EXP2 (DS-054 HPC2N, 2x26B=52B, FP=0) Recall Across Erasure p_e
    # -----------------------------------------------------------------------
    ax = axes[1, 0]
    rec_pe = exp2["dev_eval_summary"]["mean_affirmative_recall_by_pe"]
    pe_vals = np.array([0.10, 0.25, 0.50])
    pe_tags = ["pe10", "pe25", "pe50"]
    series_c = [
        ("G0_Raw17b_Top8_SequentialSplit", "G0 Raw-8 Sequential (FP=0)", PALETTE["neutral"], "v", ":"),
        ("G1_Raw17b_Top8_AltColor", "G1 Raw-8 Alternating 2-Color", PALETTE["amber"], "s", "--"),
        ("G3_Enumerative_SequentialSplit", "G3 Ballot Enum Sequential", PALETTE["violet"], "^", "-."),
        ("G5_FirstHit_DP_Plus_RoundRobin", "G5 1-Hit DP + Round-Robin", PALETTE["teal"], "D", "--"),
        ("G2_Enumerative_Full_Duplication", "G2 Ballot Enum Full Duplication", PALETTE["green_3"], "P", "-."),
        ("G6_Joint2Hit_DP_Enumerative_AltColor", "G6 Joint 2-Hit DP + AltColor", PALETTE["blue_main"], "o", "-"),
        ("G4_ResidualWeighted_Greedy_TwoPacket", "G4 Residual Multi-Grid Greedy (Best)", PALETTE["red_strong"], "*", "-"),
    ]
    for key, lbl, col, mk, ls in series_c:
        ys = [100.0 * rec_pe[t][key] for t in pe_tags]
        lw = 2.3 if key in ("G6_Joint2Hit_DP_Enumerative_AltColor", "G4_ResidualWeighted_Greedy_TwoPacket") else 1.55
        ms = 7.5 if mk == "*" else 5.6
        ax.plot(pe_vals, ys, label=lbl, color=col, marker=mk, markersize=ms, linewidth=lw, linestyle=ls)

    ax.set_xticks([0.10, 0.25, 0.50])
    ax.set_xticklabels(["$p_e = 0.10$", "$p_e = 0.25$\n(Primary)", "$p_e = 0.50$"])
    ax.set_xlabel("Independent Packet Erasure Probability $p_e$ (2 x 26 B = 52 B)")
    ax.set_ylabel("Affirmative Query Recall (%, Strict FP = 0)")
    ax.set_ylim(45.0, 99.0)
    ax.set_title("(c) R018-EXP2 (DS-054 HPC2N): Multi-Grid Greedy G4 (85.81%) Edges G6 (85.71%)")
    ax.legend(loc="lower left", fontsize=7.5)
    ax.annotate(
        "At $p_e=0.25$ (206 epochs, 0/51,370 FP):\nG6 (+13.07 pp vs G1; +1.22 pp vs G2;\n+1.49 pp vs G5), yet G4 wins (85.81%, K10)!",
        xy=(0.25, 100.0 * rec_pe["pe25"]["G4_ResidualWeighted_Greedy_TwoPacket"]),
        xytext=(0.285, 84.5),
        fontsize=7.8,
        fontweight="bold",
        color=PALETTE["red_strong"],
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": PALETTE["red_strong"], "lw": 0.8, "alpha": 0.94},
        arrowprops={"arrowstyle": "->", "color": PALETTE["red_strong"], "lw": 1.15},
    )

    # -----------------------------------------------------------------------
    # Panel (d): R018-EXP2 Multi-Scale Query Length Recall Breakdown at p_e = 0.25
    # -----------------------------------------------------------------------
    ax = axes[1, 1]
    ql_map = exp2["dev_eval_summary"]["per_query_length_recall_pe25"]
    q_lens = [64, 256, 1024, 4096, 8192, 16384, 32768, 65536]
    qx = np.arange(len(q_lens))
    series_d = [
        ("G1_Raw17b_Top8_AltColor", "G1 Raw-8 AltColor ($G=2^{17}$)", PALETTE["amber"], "s", "--"),
        ("G3_Enumerative_SequentialSplit", "G3 Enum Sequential Split", PALETTE["violet"], "^", ":"),
        ("G2_Enumerative_Full_Duplication", "G2 Enum Full Duplication", PALETTE["green_3"], "P", "-."),
        ("G5_FirstHit_DP_Plus_RoundRobin", "G5 1-Hit DP + Round-Robin", PALETTE["teal"], "D", "--"),
        ("G6_Joint2Hit_DP_Enumerative_AltColor", "G6 Joint 2-Hit DP (Single Grid)", PALETTE["blue_main"], "o", "-"),
        ("G4_ResidualWeighted_Greedy_TwoPacket", "G4 Residual Greedy (Hetero Grids)", PALETTE["red_strong"], "*", "-"),
    ]
    for key, lbl, col, mk, ls in series_d:
        ys = [100.0 * ql_map[key][str(ql)] for ql in q_lens]
        lw = 2.25 if key in ("G6_Joint2Hit_DP_Enumerative_AltColor", "G4_ResidualWeighted_Greedy_TwoPacket") else 1.55
        ms = 7.5 if mk == "*" else 5.4
        ax.plot(qx, ys, label=lbl, color=col, marker=mk, markersize=ms, linewidth=lw, linestyle=ls)

    ax.axhline(93.75, color="#444444", linestyle=":", linewidth=1.1, label="2-Packet Erasure Ceiling $1 - p_e^2 = 93.75\\%$")
    ax.set_xticks(qx)
    ax.set_xticklabels(["64s", "256s", "1024s", "4096s", "8192s", "16.4ks", "32.8ks", "65.5ks"])
    ax.set_xlabel("Post-Transmission Query Window Length $L$ (seconds)")
    ax.set_ylabel("Recall at $p_e = 0.25$ (%)")
    ax.set_ylim(-3.0, 101.0)
    ax.set_title("(d) Multi-Scale Resolution Trade-off: Coarse Outward Grid vs Fine Residual")
    ax.legend(loc="lower right", fontsize=7.5)
    ax.annotate(
        "Outward-rounding step $\\Delta$\nsacrifices ultra-short 64-256s\nto pack 17-31 witnesses & jump\n+30 to +46 pp on 4096-16384s!",
        xy=(3.0, 100.0 * ql_map["G4_ResidualWeighted_Greedy_TwoPacket"]["4096"]),
        xytext=(0.15, 62.0),
        fontsize=7.8,
        fontweight="bold",
        color=PALETTE["blue_main"],
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": PALETTE["blue_main"], "lw": 0.8, "alpha": 0.94},
        arrowprops={"arrowstyle": "->", "color": PALETTE["blue_main"], "lw": 1.15},
    )

    out_png = FIG_DIR / "fig_r018_diagnostic.png"
    out_pdf = FIG_DIR / "fig_r018_diagnostic.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"[OK] Saved {out_png} ({out_png.stat().st_size} B) and {out_pdf} ({out_pdf.stat().st_size} B)")


if __name__ == "__main__":
    main()
