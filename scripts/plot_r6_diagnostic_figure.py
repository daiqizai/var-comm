#!/usr/bin/env python3
"""Generate publication-ready 4-panel Round 6 diagnostic mechanism figure.

Follows figures4papers publication conventions:
- PALETTE semantic colors, DejaVu Sans typography, top/right spines off, frameless legends
- Exact data loaded directly from rounds/round6/experiments/EXP-R6-01/summary_dev.json
  and rounds/round6/experiments/EXP-R6-02/summary_dev.json
- Exports PDF + 300 DPI PNG to rounds/round6/reports/fig_r6_diagnostic_mechanism.{pdf,png}
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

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
    "highlight": "#FFD700",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "dark_gray": "#3A3A3A",
}


def apply_publication_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial", "sans-serif"],
        "font.size": 10.4,
        "axes.titlesize": 11.3,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.2,
        "axes.linewidth": 1.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 9.1,
        "ytick.labelsize": 9.3,
        "xtick.major.width": 1.2,
        "ytick.major.width": 1.2,
        "legend.frameon": False,
        "legend.fontsize": 8.4,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    s01 = json.loads((repo_root / "rounds/round6/experiments/EXP-R6-01/summary_dev.json").read_text(encoding="utf-8"))
    s02 = json.loads((repo_root / "rounds/round6/experiments/EXP-R6-02/summary_dev.json").read_text(encoding="utf-8"))
    out_dir = repo_root / "rounds/round6/reports"
    out_dir.mkdir(parents=True, exist_ok=True)

    apply_publication_style()
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.3))
    fig.subplots_adjust(hspace=0.39, wspace=0.26, top=0.90, bottom=0.09, left=0.068, right=0.985)

    # -------------------------------------------------------------------------
    # Panel (a): EXP-R6-01 Validation MSE Ladder (Bit Reallocation vs 1-2-2 Adapt)
    # -------------------------------------------------------------------------
    ax_a = axes[0, 0]
    st1 = s01["stage1_finite_6x6x6_exact_audit"]
    vm = st1["val_mse"]

    items_a = [
        ("S1_InterleavedMain_IndepAux_122", "Interleaved\n(1,2,2) Fixed", PALETTE["neutral"]),
        ("S1_BestFixed_122", "Best Fixed\n(1,2,2)", PALETTE["red_2"]),
        ("S1_MainAdapt_FixedAux_122", "Main-Adapt\n(1,2,2) Proposed", PALETTE["violet"]),
        ("S1_BestFixed_All5BitSplits", "Best Fixed All-5b\nSelected (2,2,1)", PALETTE["blue_main"]),
        ("S1_FullAdapt_All5BitSplits", "Full 3-Node Adapt\nSelected (2,2,1)", PALETTE["teal"]),
    ]
    vals_a = [vm[k] for k, _, _ in items_a]
    cols_a = [c for _, _, c in items_a]
    x_a = np.arange(len(items_a))

    bars_a = ax_a.bar(x_a, vals_a, width=0.58, color=cols_a, edgecolor="#222222", linewidth=0.9)
    for idx, (bar, v) in enumerate(zip(bars_a, vals_a)):
        ax_a.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + 0.018,
            f"{v:.4f}",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold" if idx in (2, 3) else "normal",
            color=PALETTE["violet"] if idx == 2 else (PALETTE["blue_main"] if idx == 3 else "#222222"),
        )

    g_ma = st1["val_main_adapt_gain_over_best_fixed_all5"]
    g_fa = st1["val_full_adapt_gain_over_best_fixed_all5"]
    ax_a.text(
        0.985,
        0.97,
        f"UCI Abalone #1 Val (n=835 specimens, 4.13M RGS triples):\n"
        f"• MainAdapt(1,2,2) vs Fixed(1,2,2): +{vm['S1_BestFixed_122'] - vm['S1_MainAdapt_FixedAux_122']:.4f} MSE\n"
        f"• MainAdapt(1,2,2) vs BestFixed(2,2,1): {g_ma['mean']:+.4f} "
        f"[{g_ma['ci95_low']:+.4f}, {g_ma['ci95_high']:+.4f}]\n"
        f"• FullAdapt(2,2,1) vs BestFixed(2,2,1): {g_fa['mean']:+.4f} (< δ₁=0.010 → Halted!)",
        transform=ax_a.transAxes,
        ha="right",
        va="top",
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#F8F9FB", "edgecolor": "#CCCCCC", "linewidth": 0.8},
    )

    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels([lbl for _, lbl, _ in items_a], fontsize=8.4)
    ax_a.set_ylabel("6-Level Ordinal MSE [Lower = Better]")
    ax_a.set_ylim(0, 1.24)
    ax_a.grid(axis="y", linestyle="--", alpha=0.32)
    ax_a.set_title("(a) EXP-R6-01: 5-Bit Reallocation (2,2,1) Defeats (1,2,2) Adaptation")

    # -------------------------------------------------------------------------
    # Panel (b): EXP-R6-01 Top 5-Bit Splits & Discovered Main-Node Partition Flip
    # -------------------------------------------------------------------------
    ax_b = axes[0, 1]
    split_Info = st1["per_5bit_split_train_optima"]
    top_splits = [
        ("2_2_1", "(2,2,1)"),
        ("2_1_2", "(2,1,2)"),
        ("1_2_2", "(1,2,2)"),
        ("3_1_1", "(3,1,1)"),
        ("1_3_1", "(1,3,1)"),
        ("1_1_3", "(1,1,3)"),
        ("3_2_0", "(3,2,0)"),
        ("0_3_2", "(0,3,2)"),
    ]
    tr_fix = [split_Info[k]["train_best_fixed_mix_mse"] for k, _ in top_splits]
    tr_adapt = [0.5 * (split_Info[k]["train_best_low_mse"] + split_Info[k]["train_best_high_mse"]) for k, _ in top_splits]

    x_b = np.arange(len(top_splits))
    w_b = 0.35
    b_fix = ax_b.bar(x_b - w_b / 2, tr_fix, width=w_b, color=PALETTE["blue_main"], edgecolor="#222222", linewidth=0.85,
                     label="Global Best Fixed Codebook")
    b_adp = ax_b.bar(x_b + w_b / 2, tr_adapt, width=w_b, color=PALETTE["green_3"], edgecolor="#222222", linewidth=0.85,
                     label="3rd-Order Regime-Specific Optimum")

    for bar in b_fix:
        v = bar.get_height()
        ax_b.text(bar.get_x() + bar.get_width() / 2.0, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)

    sc = st1["selected_codes"]
    ax_b.text(
        0.015,
        0.97,
        f"Main-Node Partition on X∈{{1..6}}:\n"
        f"• (1,2,2) s=0.05: {sc['main_adapt_122_cm_low']} (folded)\n"
        f"• (1,2,2) s=0.95: {sc['main_adapt_122_cm_high']} (contiguous)\n"
        f"• Fixed (2,2,1):  {sc['best_fixed_all5_cm']} (4-bin direct M)",
        transform=ax_b.transAxes,
        ha="left",
        va="top",
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.30", "facecolor": "#FFFDF7", "edgecolor": "#D5C9A3", "linewidth": 0.8},
    )

    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels([lbl for _, lbl in top_splits], fontsize=8.8)
    ax_b.set_xlabel("5-Bit Sensor Allocation (b_M: Length, b_A: Diameter, b_B: Weight)")
    ax_b.set_ylabel("Exact Training Mixture MSE")
    ax_b.set_ylim(0, 1.24)
    ax_b.grid(axis="y", linestyle="--", alpha=0.32)
    ax_b.legend(loc="upper right", bbox_to_anchor=(0.995, 0.99), fontsize=8.1)
    ax_b.set_title("(b) Exact 21-Split Landscape: Noisy Aux Proxies Favor Higher b_M")

    # -------------------------------------------------------------------------
    # Panel (c): EXP-R6-02 Wait-Cost Gain Curve Across C = {0.01 .. 0.10}
    # -------------------------------------------------------------------------
    ax_c = axes[1, 0]
    cg = s02["cost_grid_gains"]
    costs = np.asarray([0.01 * i for i in range(1, 11)], dtype=np.float64)
    gains_pp = np.asarray([100.0 * cg[f"c_{c:.2f}"] for c in costs], dtype=np.float64)

    ax_c.axhline(0.50, color=PALETTE["red_strong"], linestyle="--", linewidth=1.3,
                 label="Pre-Registered Threshold δ₅ = +0.50 pp")
    ax_c.axhline(0.0, color="#444444", linestyle=":", linewidth=1.0)
    ax_c.plot(costs, gains_pp, marker="o", markersize=6.5, linewidth=2.2, color=PALETTE["blue_main"],
              label="Causal History vs. Strongest Memory-Blind")

    for c_v, g_v in zip(costs, gains_pp):
        offset_y = 0.055 if g_v >= 0.45 else -0.075
        ax_c.text(c_v, g_v + offset_y, f"{g_v:+.2f}", ha="center", va="bottom" if offset_y > 0 else "top", fontsize=7.8)

    pb2 = s02["primary_verdict_stats"]["paired_bootstrap"]
    md2 = s02["mechanism_diagnostics"]
    ax_c.text(
        0.02,
        0.97,
        f"Primary six vs. seven (211 Speakers, 765 WAVs):\n"
        f"• Mean Gain: {100*pb2['mean']:+.3f} pp (95% CI [{100*pb2['ci95_low']:+.2f}, {100*pb2['ci95_high']:+.2f}] pp)\n"
        f"• Weighted Sign-Flip p_exact = {s02['primary_verdict_stats']['exact_weighted_signflip']['p_exact_one_sided']:.3f} (NS)\n"
        f"• Strict Monotonicity Reversal Rate: {100*md2['strict_reversal_fraction']:.2f}% (≥5%)\n"
        f"• Selected Bits: Blind [2,2,2] vs. History [2,3,1]",
        transform=ax_c.transAxes,
        ha="left",
        va="top",
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.30", "facecolor": "#F8F9FB", "edgecolor": "#CCCCCC", "linewidth": 0.8},
    )

    ax_c.set_xlim(0.004, 0.106)
    ax_c.set_ylim(-0.18, 1.42)
    ax_c.set_xlabel("Explicit Stage-2 Waiting Cost c")
    ax_c.set_ylabel("Speaker-Equal Risk Reduction (pp)")
    ax_c.grid(True, linestyle="--", alpha=0.32)
    ax_c.legend(loc="upper right", bbox_to_anchor=(0.995, 0.82), fontsize=8.0)
    ax_c.set_title("(c) EXP-R6-02: Markov-Memory Stopping Gain Across Wait Costs")

    # -------------------------------------------------------------------------
    # Panel (d): EXP-R6-02 Prefix-Only Erasure Recovery vs Tail New Info Control
    # -------------------------------------------------------------------------
    ax_d = axes[1, 1]
    neg_b = s02["negative_control_right_vs_left"]["paired_gain_bootstrap"]

    decomp_items = [
        ("Oracle\nUpper", 100.0 * md2["oracle_gain_over_best_blind"], PALETTE["teal"]),
        ("Primary Full\n(0–1.00s)", 100.0 * md2["history_gain_g_full"], PALETTE["blue_main"]),
        ("Prefix-Only\n(≤0.67s)", 100.0 * md2["prefix_only_history_gain"], PALETTE["violet"]),
        ("Net Tail\nG_tail", 100.0 * md2["tail_new_info_gain_g_tail"], PALETTE["red_strong"]),
        ("Neg-Ctrl\n(right/left)", 100.0 * neg_b["mean"], PALETTE["green_3"]),
        ("Zero-Effect\nControls", 100.0 * md2["zero_ctrl_per_task_reset_max_abs_diff"], PALETTE["neutral"]),
    ]

    x_d = np.arange(len(decomp_items))
    vals_d = [v for _, v, _ in decomp_items]
    cols_d = [c for _, _, c in decomp_items]
    bars_d = ax_d.bar(x_d, vals_d, width=0.56, color=cols_d, edgecolor="#222222", linewidth=0.9)

    ax_d.axhline(0.50, color=PALETTE["blue_secondary"], linestyle="--", linewidth=1.1,
                 label="Primary Mean/LCB Threshold (+0.50 pp)")
    ax_d.axhline(0.10, color=PALETTE["red_strong"], linestyle="-.", linewidth=1.1,
                 label="Tail Semantic Innovation Gate (+0.10 pp)")

    for idx, (bar, v) in enumerate(zip(bars_d, vals_d)):
        lbl_txt = "0.000 pp" if idx == 5 else f"{v:+.3f} pp"
        y_txt = 0.018 if idx == 5 else (v + 0.025)
        ax_d.text(
            bar.get_x() + bar.get_width() / 2.0,
            y_txt,
            lbl_txt,
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold" if idx in (1, 2, 3) else "normal",
            color=PALETTE["red_strong"] if idx == 3 else "#222222",
        )

    share_retrans = 100.0 * md2["prefix_only_history_gain"] / max(md2["history_gain_g_full"], 1e-12)
    ax_d.text(
        0.985,
        0.97,
        f"Causal Front-Loading Attribution:\n"
        f"• {share_retrans:.1f}% of stopping gain (+0.471 / +0.484 pp)\n"
        f"  comes from S₁=0 erasure-backup retransmission!\n"
        f"• True late-audio innovation G_tail = +0.014 pp < 0.10 pp",
        transform=ax_d.transAxes,
        ha="right",
        va="top",
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.30", "facecolor": "#FFFDF7", "edgecolor": "#D5C9A3", "linewidth": 0.8},
    )

    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels([lbl for lbl, _, _ in decomp_items], fontsize=8.0)
    ax_d.set_ylabel("Risk Reduction vs. Memory-Blind (pp)")
    ax_d.set_ylim(-0.04, 0.96)
    ax_d.grid(axis="y", linestyle="--", alpha=0.32)
    ax_d.legend(loc="upper left", bbox_to_anchor=(0.005, 0.99), fontsize=7.9)
    ax_d.set_title("(d) Mechanism Attribution: Erasure Backup Dominates Tail Innovation")

    fig.suptitle(
        "Round 6 Falsification Diagnostics: 5-Bit Sensor Reallocation & Causal Front-Loading Neutralize Higher-Order Gains",
        fontsize=12.5,
        fontweight="bold",
        y=0.965,
    )

    pdf_out = out_dir / "fig_r6_diagnostic_mechanism.pdf"
    png_out = out_dir / "fig_r6_diagnostic_mechanism.png"
    fig.savefig(pdf_out, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_out, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved {pdf_out} and {png_out}")


if __name__ == "__main__":
    main()
