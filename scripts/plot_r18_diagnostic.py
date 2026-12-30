#!/usr/bin/env python3
"""Generate Round 18 (Open Scientific Exploration Round 3) four-panel diagnostic figure.

Follows `scientific-figure-making` house style (`PALETTE`, top/right spines off, frameless legends,
vector PDF + 300-DPI PNG export, zero label overlap) directly from Stage 4 `summary_dev.json` artifacts:
  - Panel A: EXP-R18-01 (Blind P-1) Untouched Group-A Rare Exception Recovery (%) across Group-B
             Context Upgrade Coverage q in {0, 0.25, 0.50, 0.75, 1.0}: Track A idealized 10-meaning
             tree collapse (100% -> 0% at q* = 0.50) vs Real OCR (`UCI Letter #59`, N=40 cohorts,
             245 'Q' glyphs) EXACT SIGN REVERSAL (44.49% -> 91.84%, +47.29 pp cohort mean) & Shuttle #148.
  - Panel B: EXP-R18-01 Real OCR (`UCI Letter #59`) Weighted Task Risk Crossover explaining WHY real
             noisy coarse priors invert the switch (Ask 1b+Ans 2b wins at q<=0.75; Direct 3b wins at q=1.0).
  - Panel C: EXP-R18-02 (Blind P-3) Track A Exhaustive 256 Shared-Writeback Rules vs Blind Reviewer's
             4,096 Source-Aware Rules: Complementarity C and Early-Arrival Penalty (J_101 - J_011).
  - Panel D: EXP-R18-02 Real Zero-Synthetic-Noise d_h=4 Recurrent Neural Receivers on Campaign-Disjoint
             `UCI Occupancy #357` (N=32 macro-blocks) & Person-Disjoint `UCI PersonLoc #196`.
"""
from __future__ import annotations

import argparse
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
            "font.size": 9.6,
            "axes.titlesize": 10.4,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.3,
            "axes.linewidth": 1.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "legend.fontsize": 7.8,
            "xtick.labelsize": 8.4,
            "ytick.labelsize": 8.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def build_figure(repo_root: Path, out_dir: Path) -> None:
    apply_style()
    r18_exp = repo_root / "rounds" / "round18" / "experiments"
    s1 = json.loads((r18_exp / "exp_r18_01_bidirectional_rare_loss" / "summary_dev.json").read_text(encoding="utf-8"))
    s2 = json.loads((r18_exp / "exp_r18_02_writeback_refresh_complementarity" / "summary_dev.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(15.6, 10.4))
    plt.subplots_adjust(wspace=0.31, hspace=0.38)

    qs = [0.00, 0.25, 0.50, 0.75, 1.00]
    q_tags = [f"q_{q:.2f}" for q in qs]

    # -------------------------------------------------------------------------
    # Panel A: EXP-R18-01 Rare Exception Recovery Sign Reversal (Toy vs Real OCR & Shuttle)
    # -------------------------------------------------------------------------
    ax = axes[0, 0]
    sw_l = s1["track_b1_letter59_real_ocr_disambiguation"]["sweep_summary"]
    sw_s = s1["track_b2_shuttle148_natural_rare_valve_faults"]["sweep_summary"]

    # Track A exact curve at c=3 across q in {0, 0.25, 0.50, 0.75, 1.0}: 100%, 100%, 50%(tie), 0%, 0%
    toy_rec = [100.0, 100.0, 50.0, 0.0, 0.0]
    real_p1_rec = [100.0 * float(sw_l[t]["val_rare_exception_Q_recovery"]["P1_JointRelearned_3Bit"]) for t in q_tags]
    real_kb2_rec = [100.0 * float(sw_l[t]["val_rare_exception_Q_recovery"]["KB2_RareProtected_3Bit"]) for t in q_tags]
    real_c1_rec = [100.0 * float(sw_l[t]["val_rare_exception_Q_recovery"]["C1_Frozen_q0_Protocol_3Bit"]) for t in q_tags]
    shuttle_p1_rec = [100.0 * float(sw_s[t]["val_p1_rare_fault_exact_recovery"]) for t in q_tags]
    mid_q1_rec = 100.0 * float(sw_l["q_1.00_mid_matched"]["val_rare_exception_Q_recovery"]["P1_JointRelearned_3Bit"])

    ax.plot(
        qs,
        toy_rec,
        marker="v",
        linestyle="--",
        linewidth=1.9,
        color=PALETTE["red_strong"],
        label="Track A toy tree (c=3: Direct->Ask)",
    )
    ax.plot(
        qs,
        real_p1_rec,
        marker="o",
        linewidth=2.4,
        color=PALETTE["blue_main"],
        label="Real OCR P1 Joint-3b (Ask->Direct, +47.3 pp)",
    )
    ax.plot(
        qs,
        real_kb2_rec,
        marker="s",
        linestyle="-.",
        linewidth=1.8,
        color=PALETTE["green_3"],
        label="Real OCR KB2 Protected / C2 Direct (91.8%)",
    )
    ax.plot(
        qs,
        shuttle_p1_rec,
        marker="^",
        linewidth=1.9,
        color=PALETTE["teal"],
        label="Shuttle #148 P1 Joint-2b (71.9% flat)",
    )
    ax.plot(
        qs,
        real_c1_rec,
        marker="x",
        linestyle=":",
        linewidth=1.6,
        color=PALETTE["neutral"],
        label="Real OCR C1 Frozen q=0 (44.5%)",
    )
    ax.scatter(
        [1.0],
        [mid_q1_rec],
        marker="D",
        s=62,
        color=PALETTE["gold"],
        zorder=6,
        label="Real OCR Mid-Clue at q=1.0 (44.5%)",
    )

    ax.annotate(
        "Real OCR sign reversal: q=1 abandons 1b query (+47.3 pp, p=1.5e-11)",
        xy=(1.0, 92.5),
        xytext=(0.35, 106.5),
        fontsize=7.9,
        fontweight="bold",
        color=PALETTE["blue_main"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["blue_main"], "lw": 1.2},
    )

    ax.set_title("A. EXP-R18-01: Rare-Exception Recovery Reverses Sign on Real OCR")
    ax.set_xlabel("Disjoint Group-B Receiver Upgrade Coverage q (Group-A L1 drift = 0)")
    ax.set_ylabel("Untouched Rare Exception Exact Recovery (%)")
    ax.set_xticks(qs)
    ax.set_ylim(-8.0, 118.0)
    ax.legend(loc="lower left", ncol=1, fontsize=7.3)

    # -------------------------------------------------------------------------
    # Panel B: EXP-R18-01 Why Real OCR Reverses — Weighted Risk Crossover Across 3-Bit Protocols
    # -------------------------------------------------------------------------
    ax = axes[0, 1]
    rk_ask = [float(sw_l[t]["val_weighted_risk"]["Force_Ask1_Ans2_3Bit"]) for t in q_tags]
    rk_dir = [float(sw_l[t]["val_weighted_risk"]["C2_NoQuery_Direct_3Bit"]) for t in q_tags]
    rk_p1 = [float(sw_l[t]["val_weighted_risk"]["P1_JointRelearned_3Bit"]) for t in q_tags]
    rk_kb1 = [float(sw_l[t]["val_weighted_risk"]["KB1_Static4_NoQuery_2Bit"]) for t in q_tags]
    gb_acc = [100.0 * float(sw_l[t]["group_b_rx_initial_top1_acc"]) for t in q_tags]

    ax.plot(
        qs,
        rk_dir,
        marker="s",
        linestyle="--",
        linewidth=2.0,
        color=PALETTE["green_3"],
        label="C2 / KB2: Non-Interactive Direct 3b (115,929 optimum)",
    )
    ax.plot(
        qs,
        rk_ask,
        marker="^",
        linestyle="--",
        linewidth=2.0,
        color=PALETTE["red_strong"],
        label="Bidirectional Ask 1b + Ans 2b (sacrifices rare 'Q')",
    )
    ax.plot(
        qs,
        rk_p1,
        marker="o",
        linewidth=2.5,
        color=PALETTE["blue_main"],
        label="P1: Cal-Selected Optimal 3b Protocol",
    )
    ax.plot(
        qs,
        rk_kb1,
        marker="d",
        linestyle=":",
        linewidth=1.7,
        color=PALETTE["neutral"],
        label="KB1: Static 4-Codeword No-Query (2b forward)",
    )

    for q_x, r_y, acc_v in zip(qs, rk_p1, gb_acc):
        dx = -0.035 if abs(q_x - 0.75) < 1e-9 else 0.0
        offset_y = -0.0038 if q_x < 1.0 else -0.0035
        ax.text(
            q_x + dx,
            r_y + offset_y,
            f"GB {acc_v:.0f}%",
            ha="center",
            va="top",
            fontsize=7.6,
            color=PALETTE["blue_main"],
        )

    ax.annotate(
        "Diffuse coarse box prior (GB 20%):\n1b query beats Direct 3b at q<=0.75",
        xy=(0.0, rk_ask[0]),
        xytext=(0.04, 0.0525),
        fontsize=7.9,
        color=PALETTE["red_strong"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["red_strong"], "lw": 1.1},
    )
    ax.annotate(
        "Strong GB prior (88%):\nDirect 3b wins at q=1.0\n(-0.0225 risk, p=1e-4)",
        xy=(1.0, rk_dir[-1]),
        xytext=(0.54, 0.0485),
        fontsize=7.9,
        fontweight="bold",
        color=PALETTE["green_3"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["green_3"], "lw": 1.2},
    )

    ax.set_title("B. EXP-R18-01: Real OCR 3-Bit Protocol Risk Crossover Across q")
    ax.set_xlabel("Group-B Receiver Upgrade Coverage q (Annotated with Group-B Prior Top-1 Acc)")
    ax.set_ylabel("Validation Weighted Task Risk (Lower is Better)")
    ax.set_xticks(qs)
    ax.set_ylim(0.040, 0.105)
    ax.legend(loc="upper right", fontsize=7.5)

    # -------------------------------------------------------------------------
    # Panel C: EXP-R18-02 Track A Exhaustive 256 Shared vs 4,096 Source-Aware Rules
    # -------------------------------------------------------------------------
    ax = axes[1, 0]
    ta2 = s2["track_a_exhaustive_256_vs_4096_finite_memory"]
    m_a = ta2["models"]
    cats_c = [
        "Exact\nBayes C*",
        "Shared-256\nGrouped",
        "Shared-256\nGrp + t=2 Cut",
        "Shared-256\nDispersed",
        "SourceAware\n4,096 (KB1)",
    ]
    c_bits = [
        float(ta2["exact_bayes_cumulative_substitutes_C_star_bits"]),
        float(m_a["Shared256_GroupedTrain"]["complementarity_C_bits"]),
        float(m_a["Shared256_GroupedTrain_SingleCut_t2"]["complementarity_C_bits"]),
        float(m_a["Shared256_DispersedTrain"]["complementarity_C_bits"]),
        float(m_a["SourceAware4096_BothTrain"]["complementarity_C_bits"]),
    ]
    early_bits = [
        -0.200532,
        float(m_a["Shared256_GroupedTrain"]["early_minus_consecutive_101_minus_011_bits"]),
        float(m_a["Shared256_GroupedTrain_SingleCut_t2"]["early_minus_consecutive_101_minus_011_bits"]),
        float(m_a["Shared256_DispersedTrain"]["early_minus_consecutive_101_minus_011_bits"]),
        float(m_a["SourceAware4096_BothTrain"]["early_minus_consecutive_101_minus_011_bits"]),
    ]

    x_c = np.arange(len(cats_c))
    w_c = 0.35
    ax.axhline(0.0, color=PALETTE["neutral"], linestyle="--", linewidth=1.0)
    b1 = ax.bar(
        x_c - w_c / 2,
        c_bits,
        width=w_c,
        color=PALETTE["blue_main"],
        label="Complementarity C = J10 + J01 - J00 - J11 (bits)",
    )
    b2 = ax.bar(
        x_c + w_c / 2,
        early_bits,
        width=w_c,
        color=PALETTE["gold"],
        label="Early-arrival penalty J(101) - J(011) (bits)",
    )

    for bars in (b1, b2):
        for rect in bars:
            v = float(rect.get_height())
            va = "bottom" if v >= 0 else "top"
            dy = 0.04 if v >= 0 else -0.05
            ax.text(
                rect.get_x() + rect.get_width() / 2.0,
                v + dy,
                f"{v:+.2f}",
                ha="center",
                va=va,
                fontsize=7.5,
            )

    ax.set_title("C. EXP-R18-02 Track A: 256 Shared vs 4,096 Source-Aware Rules")
    ax.set_ylabel("Interaction / Early-Arrival Penalty (bits)")
    ax.set_xticks(x_c)
    ax.set_xticklabels(cats_c)
    ax.set_ylim(-1.15, 2.22)
    ax.legend(loc="upper right", fontsize=7.6)

    # -------------------------------------------------------------------------
    # Panel D: EXP-R18-02 Real Zero-Synthetic-Noise Neural Receivers (d_h = 4)
    # -------------------------------------------------------------------------
    ax = axes[1, 1]
    occ_m = s2["track_b1_occupancy357_real_environmental_streams"]["models"]
    ploc_m = s2["track_b2_personloc196_cross_person_uwb_companion"]["models"]
    ci_inf = s2["confirmatory_paired_inference"]

    cats_d = [
        "Occ #357\nBayes C0",
        "Occ #357\nShared Grp",
        "Occ #357\nShared Disp",
        "Occ #357\nFull Cut",
        "Occ #357\nKB1 GRU-D",
        "PersonLoc\nShared Grp",
        "PersonLoc\nShared Disp",
    ]
    vals_d = [
        float(s2["track_b1_occupancy357_real_environmental_streams"]["c0_exact_empirical_bayes"]["mean_complementarity_C_nats"]),
        float(occ_m["shared_writeback__grouped"]["interventions"]["normal"]["mean_complementarity_C_nats"]),
        float(occ_m["shared_writeback__dispersed"]["interventions"]["normal"]["mean_complementarity_C_nats"]),
        float(occ_m["shared_writeback__grouped"]["interventions"]["full_cut"]["mean_complementarity_C_nats"]),
        float(occ_m["source_aware_kb1__grouped"]["interventions"]["normal"]["mean_complementarity_C_nats"]),
        float(ploc_m["shared_writeback__grouped"]["interventions"]["normal"]["mean_complementarity_C_nats"]),
        float(ploc_m["shared_writeback__dispersed"]["interventions"]["normal"]["mean_complementarity_C_nats"]),
    ]
    cols_d = [
        PALETTE["neutral"],
        PALETTE["blue_main"],
        PALETTE["blue_secondary"],
        PALETTE["teal"],
        PALETTE["red_strong"],
        PALETTE["violet"],
        PALETTE["green_3"],
    ]

    x_d = np.arange(len(cats_d))
    ax.axhline(0.0, color=PALETTE["neutral"], linestyle="--", linewidth=1.0)
    bars_d = ax.bar(x_d, vals_d, width=0.56, color=cols_d)

    # Plot 95% cluster-bootstrap CIs on the two primary tested Occupancy neural bars (Shared Grp & KB1 Grp)
    for idx_b, key_ci in ((1, "shared_writeback_C_grp"), (4, "kb1_source_aware_C_grp")):
        lo_ci, hi_ci = ci_inf[key_ci]["bootstrap"]["ci95_two_sided"]
        mu_ci = vals_d[idx_b]
        ax.errorbar(
            [x_d[idx_b]],
            [mu_ci],
            yerr=[[mu_ci - lo_ci], [hi_ci - mu_ci]],
            fmt="none",
            ecolor="#222222",
            elinewidth=1.3,
            capsize=3.5,
            zorder=5,
        )

    for idx_r, rect in enumerate(bars_d):
        v = float(rect.get_height())
        # Place label outside errorbar if present, else right outside bar
        if idx_r == 1:
            y_txt = ci_inf["shared_writeback_C_grp"]["bootstrap"]["ci95_two_sided"][1] + 0.06
            va = "bottom"
        elif idx_r == 4:
            y_txt = ci_inf["kb1_source_aware_C_grp"]["bootstrap"]["ci95_two_sided"][0] - 0.06
            va = "top"
        else:
            y_txt = v + (0.06 if v >= 0 else -0.06)
            va = "bottom" if v >= 0 else "top"
        ax.text(
            rect.get_x() + rect.get_width() / 2.0,
            y_txt,
            f"{v:+.2f}",
            ha="center",
            va=va,
            fontsize=7.6,
            fontweight="bold" if idx_r in (1, 4, 5, 6) else "normal",
        )

    ax.annotate(
        "KB1 zero-bit missing flag\nrestores C < 0 (27/32 blocks,\nsign p=1.1e-4)",
        xy=(4.0, vals_d[4]),
        xytext=(2.55, 0.98),
        fontsize=7.8,
        fontweight="bold",
        color=PALETTE["red_strong"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["red_strong"], "lw": 1.15},
    )

    ax.set_title("D. EXP-R18-02 Real Streams: Continuous GRU vs Source-Aware GRU-D")
    ax.set_ylabel("Complementarity C (nats; >0 Complements, <0 Substitutes)")
    ax.set_xticks(x_d)
    ax.set_xticklabels(cats_d, fontsize=7.9)
    ax.set_ylim(-1.85, 1.82)

    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / "fig_r18_diagnostic_mechanism.pdf"
    png_path = out_dir / "fig_r18_diagnostic_mechanism.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("R18_DIAGNOSTIC_FIGURE_SAVED:", pdf_path, png_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Round 18 4-panel diagnostic figure")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional override output directory (defaults to rounds/round18/reports)",
    )
    args = parser.parse_args()
    # Resolve repo_root whether invoked from scripts/ or runtime/tmp/plot_r18_preview/
    here = Path(__file__).resolve()
    if (here.parents[1] / "rounds" / "round18").exists():
        repo_root = here.parents[1]
    else:
        repo_root = here.parents[3]
    out_dir = args.out_dir if args.out_dir is not None else (repo_root / "rounds" / "round18" / "reports")
    build_figure(repo_root, out_dir)


if __name__ == "__main__":
    main()
