#!/usr/bin/env python3
"""Generate Round 19 (Open Scientific Exploration Round 4) four-panel diagnostic figure.

Follows `scientific-figure-making` house style (`PALETTE`, top/right spines off, frameless legends,
vector PDF + 300-DPI PNG export, zero label/title/legend overlap) directly from Stage 4 artifacts
and overlays Stage 5's exact in-memory counterfactual audit diagnosis (`R19-F01/F02 [S0]`):
  - Panel A: EXP-R19-01 Track A — Continuous strict conflict interval (7/16 < q < 1/2) between standalone
             first-packet optimality and selective refinement (b = 3/8), plus q = 0.50 tie separation.
  - Panel B: EXP-R19-01 Track B — Exhaustive 2,450-prefix natural multi-question curves across refinement
             budget b in [0, 1] on `UCI Steel #198` (N=620 plates) & `UCI Drug #373` (N=600 respondents),
             showing early CLIC saturation to the full K=8 ceiling (P1 == B0 == KB1).
  - Panel C: EXP-R19-02 Track A — Piecewise compatibility path A_V(p) (D_min = 20%) and Blind Reviewer's
             World-3 Unprotectable Theorem (A_V^(3)(p) == 55% < 58% for all p in [0,1]) vs KB1 (63/63/58.25%).
  - Panel D: EXP-R19-02 Track B — Dual-sensor human wearable upgrades (`HARTH #779`, N=14 unseen adults;
             `HAR70+ #780`, N=8 unseen older adults) showing BOTH archived locked outputs AND Stage 5's
             `R19-F01/F02 [S0]` pure-negative-bucket counterfactual fix (collapsing 31.0/32.4 pp to 1.61 pp!).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_3": "#5AAE61",
    "red_strong": "#B64342",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "neutral": "#8C8C8C",
    "gold": "#D99B26",
}


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.1,
            "axes.linewidth": 1.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "legend.fontsize": 7.5,
            "xtick.labelsize": 8.3,
            "ytick.labelsize": 8.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _read_csv_rows(p: Path) -> list[dict[str, str]]:
    with p.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_figure(repo_root: Path, out_dir: Path) -> None:
    apply_style()
    r19_exp = repo_root / "rounds" / "round19" / "experiments"
    e1_dir = r19_exp / "exp_r19_01_selective_refinement_prefix_paradox"
    e2_dir = r19_exp / "exp_r19_02_receiver_upgrade_indifferent_grouping"

    s1 = json.loads((e1_dir / "summary_dev.json").read_text(encoding="utf-8"))
    s2 = json.loads((e2_dir / "summary_dev.json").read_text(encoding="utf-8"))
    c1_rows = _read_csv_rows(e1_dir / "track_a_exact_prefix_paradox_dev.csv")
    c2_rows = _read_csv_rows(e2_dir / "track_a_three_world_unprotectable_frontier_dev.csv")

    fig, axes = plt.subplots(2, 2, figsize=(15.6, 10.5))
    plt.subplots_adjust(wspace=0.31, hspace=0.39)

    # -------------------------------------------------------------------------
    # Panel A: EXP-R19-01 Track A Continuous Conflict Interval (7/16 < q < 1/2)
    # -------------------------------------------------------------------------
    ax = axes[0, 0]
    q_rows = [r for r in c1_rows if r["sweep_type"] == "q_conflict_interval"]
    qs = [float(r["q_float"]) for r in q_rows]
    a_ad = [100.0 * float(r["code_a_adaptive_acc"]) for r in q_rows]
    fo_ub = [100.0 * float(r["best_adaptive_among_first_opt"]) for r in q_rows]
    b_ad = [100.0 * float(r["code_b_adaptive_acc"]) for r in q_rows]
    a_f = [100.0 * float(r["code_a_first_acc"]) for r in q_rows]
    max_f = [100.0 * float(r["max_first_packet_acc"]) for r in q_rows]

    ax.axvspan(7.0 / 16.0, 0.50, color="#E8F1FA", alpha=0.75, label="Strict conflict interval (7/16 < q < 1/2)")
    ax.plot(qs, a_ad, marker="o", linewidth=2.4, color=PALETTE["blue_main"], label="Code A adaptive (b=3/8)")
    ax.plot(
        qs,
        fo_ub,
        marker="s",
        linestyle="--",
        linewidth=2.0,
        color=PALETTE["red_strong"],
        label="Best first-packet-opt adaptive UB",
    )
    ax.plot(qs, b_ad, marker="^", linestyle=":", linewidth=1.8, color=PALETTE["gold"], label="Code B adaptive (b=3/8)")
    ax.plot(qs, max_f, linestyle="-.", linewidth=1.5, color=PALETTE["neutral"], label="Max first-packet acc (b=0)")
    ax.plot(qs, a_f, linestyle=":", linewidth=1.4, color=PALETTE["teal"], label="Code A first-packet acc (b=0)")

    ax.annotate(
        "q=0.46: Code A sacrifices 2.0 pp at b=0\nto beat ALL first-opt prefixes (+1.125 pp)",
        xy=(0.46, 86.50),
        xytext=(0.408, 88.45),
        fontsize=7.7,
        fontweight="bold",
        color=PALETTE["blue_main"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["blue_main"], "lw": 1.15},
    )
    ax.annotate(
        "q=0.50 tie: +5.00 pp\n(87.5% vs 82.5%)",
        xy=(0.50, 87.50),
        xytext=(0.474, 80.5),
        fontsize=7.6,
        color=PALETTE["gold"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["gold"], "lw": 1.1},
    )

    ax.set_title("A. EXP-R19-01 Track A: Strict Prefix Conflict Interval")
    ax.set_xlabel("Ambiguous-State Positive Probability q (Boundary q* = 7/16 = 0.4375)")
    ax.set_ylabel("Task Accuracy (%)")
    ax.set_xlim(0.402, 0.505)
    ax.set_ylim(64.8, 92.2)
    ax.legend(loc="lower left", fontsize=7.0, ncol=2, columnspacing=1.0)

    # -------------------------------------------------------------------------
    # Panel B: EXP-R19-01 Track B Exhaustive 2,450-Prefix Natural Budget Curves
    # -------------------------------------------------------------------------
    ax = axes[0, 1]
    sw_st = s1["track_b2_steel198_multi_fault_refinement"]["val_budget_sweep"]
    sw_dr = s1["track_b1_drug373_multi_question_refinement"]["val_budget_sweep"]
    bs = [float(r["budget_b_float"]) for r in sw_st]

    st_p1 = [100.0 * float(r["P1_AdaptiveGainPrefix_CLIC_exact_b_acc"]) for r in sw_st]
    st_kb2 = [100.0 * float(r["KB2_ExplicitCorrectabilityBit_CLIC_exact_b_acc"]) for r in sw_st]
    st_rnd = [100.0 * float(r["B0_FirstPacketOpt_Random_exact_b_acc"]) for r in sw_st]

    dr_p1 = [100.0 * float(r["P1_AdaptiveGainPrefix_CLIC_exact_b_acc"]) for r in sw_dr]
    dr_kb2 = [100.0 * float(r["KB2_ExplicitCorrectabilityBit_CLIC_exact_b_acc"]) for r in sw_dr]

    st_base = st_p1[0]
    dr_base = dr_p1[0]
    ax.axhline(0.0, color=PALETTE["neutral"], linestyle=":", linewidth=1.0)
    ax.axvline(0.375, color="#CCCCCC", linestyle="--", linewidth=1.1)

    ax.plot(
        bs,
        [v - st_base for v in st_p1],
        marker="o",
        linewidth=2.4,
        color=PALETTE["blue_main"],
        label="Steel #198: P1 = B0 = KB1 + CLIC (saturates K=8)",
    )
    ax.plot(
        bs,
        [v - st_base for v in st_kb2],
        marker="s",
        linestyle="--",
        linewidth=1.9,
        color=PALETTE["green_3"],
        label="Steel #198: KB2 Explicit 1b Correctability + CLIC",
    )
    ax.plot(
        bs,
        [v - st_base for v in st_rnd],
        marker="^",
        linestyle=":",
        linewidth=1.6,
        color=PALETTE["red_strong"],
        label="Steel #198: B0 + Random Refinement",
    )
    ax.plot(
        bs,
        [v - dr_base for v in dr_p1],
        marker="D",
        linewidth=2.0,
        color=PALETTE["teal"],
        label="Drug #373: P1 = B0 = KB1 + CLIC (0/600 diff)",
    )
    ax.plot(
        bs,
        [v - dr_base for v in dr_kb2],
        marker="v",
        linestyle="-.",
        linewidth=1.6,
        color=PALETTE["violet"],
        label="Drug #373: KB2 Explicit 1b Correctability + CLIC",
    )

    ax.annotate(
        "b=3/8 (3.75b): P1, B0 & KB1 select\nIDENTICAL global-opt prefix;\nCLIC already hits 100% of K=8 ceiling!",
        xy=(0.375, st_p1[3] - st_base),
        xytext=(0.43, -1.35),
        fontsize=7.6,
        fontweight="bold",
        color=PALETTE["blue_main"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["blue_main"], "lw": 1.15},
    )

    ax.set_title("B. EXP-R19-01 Track B: 2,450-Prefix Natural Saturation")
    ax.set_xlabel("Selective Refinement Fraction b (Forward Bits = 2 + 2b)")
    ax.set_ylabel("Accuracy Delta vs B0 First Packet at b=0 (pp)")
    ax.set_xticks([0.0, 0.125, 0.25, 0.375, 0.50, 0.625, 0.75, 1.0])
    ax.set_xticklabels(["0", "1/8", "2/8", "3/8", "4/8", "5/8", "6/8", "1"])
    ax.set_ylim(-2.08, 2.48)
    ax.legend(loc="upper left", fontsize=7.1)

    # -------------------------------------------------------------------------
    # Panel C: EXP-R19-02 Track A Three-World Unprotectable Frontier vs KB1
    # -------------------------------------------------------------------------
    ax = axes[1, 0]
    path_rows = [r for r in c2_rows if r["code_family"] == "strict_compatible_path_z_p"]
    kb1_row = next(r for r in c2_rows if r["code_family"].startswith("KB1"))
    ps = [float(r["p_float"]) for r in path_rows]
    old_c = [100.0 * float(r["old_acc"]) for r in path_rows]
    w1_c = [100.0 * float(r["world1_acc"]) for r in path_rows]
    w2_c = [100.0 * float(r["world2_acc"]) for r in path_rows]
    w3_c = [100.0 * float(r["world3_acc"]) for r in path_rows]

    ax.plot(ps, w1_c, marker="o", linewidth=2.3, color=PALETTE["blue_main"], label="World 1 (D_min=20% at p=0.4)")
    ax.plot(ps, w2_c, marker="s", linestyle="--", linewidth=1.9, color=PALETTE["teal"], label="World 2 (middle rows swapped)")
    ax.plot(
        ps,
        w3_c,
        marker="v",
        linewidth=2.5,
        color=PALETTE["red_strong"],
        label="World 3 (Blind Review: ALL p stuck at 55%!)",
    )
    ax.plot(ps, old_c, linestyle=":", linewidth=1.7, color=PALETTE["neutral"], label="Old version U (constant 58.0%)")

    ax.axhline(100.0 * float(kb1_row["world1_acc"]), color=PALETTE["green_3"], linestyle="-.", linewidth=1.7, label="KB1 Old Posterior: W1/W2 = 63.0%")
    ax.axhline(100.0 * float(kb1_row["world3_acc"]), color=PALETTE["gold"], linestyle="-.", linewidth=1.7, label="KB1 Old Posterior: W3 = 58.25% (>58%)")

    ax.annotate(
        "Unprotectable under strict P(Y,M,U)\ncompatibility: A_V^(3)(p) = 55% for all p",
        xy=(0.55, 55.0),
        xytext=(0.18, 51.3),
        fontsize=7.6,
        fontweight="bold",
        color=PALETTE["red_strong"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["red_strong"], "lw": 1.15},
    )

    ax.set_title("C. EXP-R19-02 Track A: 3-World Unprotectable Frontier")
    ax.set_xlabel("Indifferent-Pair Randomization p (Recode Rate vs A = p/2)")
    ax.set_ylabel("Bayes Optimal Receiver Accuracy (%)")
    ax.set_ylim(50.2, 74.8)
    ax.legend(loc="upper left", fontsize=7.1, ncol=2)

    # -------------------------------------------------------------------------
    # Panel D: EXP-R19-02 Track B Real Dual-Sensor Human Wearable Upgrades
    #          + Stage 5 `R19-F01/F02 [S0]` Counterfactual Pure-Bucket Fix
    # -------------------------------------------------------------------------
    ax = axes[1, 1]
    h_sum = s2["track_b1_harth779_dual_sensor_upgrades"]["val_subject_mean_summary"]
    o_sum = s2["track_b2_har70plus780_older_adult_upgrades"]["val_subject_mean_summary"]

    methods = [
        ("B0_OldTaskOpt_Frozen", "B0 OldOpt\n(1-bit)"),
        ("KB1_OldPosteriorQuantizer", "KB1 Post.\n(1-bit)"),
        ("P3_Indifferent_OrthoRegroup", "P3 Indiff.\n(1-bit)"),
        ("C1_EqualRate_UniformRandom", "C1 Rand.\n(1-bit)"),
        ("Rate2Bit_PosteriorQuartile", "2-Bit\nQuartile"),
    ]
    cats_d = [lbl for _, lbl in methods]
    h_worst = [float(h_sum[k]["worst_upgrade_delta_compression_pp"]) for k, _ in methods]
    o_worst = [float(o_sum[k]["worst_upgrade_delta_compression_pp"]) for k, _ in methods]
    # Exact Stage 5 Section 10.5 & 10.6 counterfactual-corrected HAR70+ worst-upgrade compression loss (pp):
    o_s5_fixed = [1.605703, 1.605703, 3.299836, 1.068132, 7.201975]

    x_d = np.arange(len(cats_d))
    w_d = 0.35
    b_h = ax.bar(
        x_d - w_d / 2,
        h_worst,
        width=w_d,
        color=PALETTE["blue_main"],
        label="HARTH #779 (N=14 unseen adults)",
    )
    b_o = ax.bar(
        x_d + w_d / 2,
        o_worst,
        width=w_d,
        color=PALETTE["red_strong"],
        alpha=0.35,
        edgecolor=PALETTE["red_strong"],
        hatch="//",
        label="HAR70+ archived (R19-F01 [S0] bug)",
    )
    ax.scatter(
        x_d + w_d / 2,
        o_s5_fixed,
        marker="D",
        s=52,
        color=PALETTE["green_3"],
        edgecolor="#1B4D20",
        linewidth=1.1,
        zorder=6,
        label="HAR70+ after S5 pure-neg fix (1.61 pp!)",
    )

    for rect in b_h:
        v = float(rect.get_height())
        ax.text(
            rect.get_x() + rect.get_width() / 2.0,
            v + 0.65,
            f"{v:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.4,
            color=PALETTE["blue_main"],
            fontweight="bold",
        )
    for idx_b, rect in enumerate(b_o):
        v = float(rect.get_height())
        vf = o_s5_fixed[idx_b]
        if v >= 10.0:
            ax.text(
                rect.get_x() + rect.get_width() / 2.0,
                v + 0.65,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.4,
                color=PALETTE["red_strong"],
            )
            ax.text(
                rect.get_x() + rect.get_width() / 2.0 + 0.04,
                vf + 1.05,
                f"{vf:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                color="#1B4D20",
                fontweight="bold",
            )
        else:
            y_lbl = max(v, vf) + 1.35
            txt_lbl = f"{vf:.2f}" if abs(v - vf) < 1e-3 else f"{v:.2f}->{vf:.2f}"
            ax.text(
                rect.get_x() + rect.get_width() / 2.0,
                y_lbl,
                txt_lbl,
                ha="center",
                va="bottom",
                fontsize=7.1,
                color="#1B4D20" if abs(v - vf) > 1e-3 else PALETTE["red_strong"],
                fontweight="bold",
            )

    ax.annotate(
        "R19-F01 [S0] audit fix:\npure-neg bucket maj=0 restores\nB0 & KB1 to 1.61 pp < P3 3.30 pp!",
        xy=(1.0 + w_d / 2, o_s5_fixed[1] + 0.8),
        xytext=(1.78, 27.2),
        fontsize=7.5,
        fontweight="bold",
        color="#1B4D20",
        arrowprops={"arrowstyle": "->", "color": "#1B4D20", "lw": 1.15, "connectionstyle": "arc3,rad=0.14"},
    )
    ax.annotate(
        "HARTH (N=14): B0 (1.00) & KB1 (1.01)\nbeat P3 (1.51 pp; old acc -4.19 pp)",
        xy=(0.0 - w_d / 2, h_worst[0] + 2.1),
        xytext=(1.78, 12.6),
        fontsize=7.4,
        fontweight="bold",
        color=PALETTE["blue_main"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["blue_main"], "lw": 1.1, "connectionstyle": "arc3,rad=0.10"},
    )

    ax.set_title("D. EXP-R19-02 Track B: Wearable Loss & S5 Forensic Fix")
    ax.set_xlabel("Frozen Sender Interface Strategy (Thigh X -> Upgraded Back V_1..V_6)")
    ax.set_ylabel("Worst-Upgrade Compression Loss (pp; Lower is Better)")
    ax.set_xticks(x_d)
    ax.set_xticklabels(cats_d)
    ax.set_ylim(0.0, 39.5)
    ax.legend(loc="upper right", fontsize=7.2)

    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / "fig_r19_diagnostic_mechanism.pdf"
    png_path = out_dir / "fig_r19_diagnostic_mechanism.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("R19_DIAGNOSTIC_FIGURE_SAVED:", pdf_path, png_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Round 19 4-panel diagnostic figure")
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    repo_root = args.repo_root.resolve() if args.repo_root is not None else Path(__file__).resolve().parents[1]
    out_dir = args.out_dir if args.out_dir is not None else (repo_root / "rounds" / "round19" / "reports")
    build_figure(repo_root, out_dir)


if __name__ == "__main__":
    main()
