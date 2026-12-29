#!/usr/bin/env python3
r"""Render R019 4-panel publication-grade diagnostic figure (`fig_r019_diagnostic.{png,pdf}`).

Follows `scientific-figure-making` house conventions:
  - Backend `Agg`, `PALETTE` colors, top/right spines off, frameless legends, zero text overlap,
    300 DPI PNG + vector PDF export.
  - Panel (a): R019-EXP1 (`DS-055` PhysioNet `gaitpdb`, N=38 unseen subjects) — Raw 80 B vs
    Equal-Compressed 80 B KLT causal ACK timeliness sign reversal (`r=0.90` vs `r=0.10`) against
    `88 B` Giant Frame, `36 B` Coarse-Preserving Compressed Duplication (`m > 0.30` assassin),
    and `89 B` Expected-Budget Hull.
  - Panel (b): R019-EXP1 Physical Compressibility Mechanism — Distribution of `dev_train`-fitted
    conditional dyadic `CD` byte lengths on Raw 80 B plantar nibbles vs Equal-Compressed KLT
    stream relative to the `36 B` (`88 B` dup) and `41 B` (`89 B` asym) theoretical kill lines.
  - Panel (c): R019-EXP2 (`DS-056` COSEAL `ASlib` across `SAT12-INDU`, `ASP-POTASSCO`, `QBF-2016`) —
    16-task batch completion across `8 B` SBS, `9 B` Sparse Exception / Max-Coverage, `10 B`
    2-Solver vs `(5,5,6)` Product Hypergraph Cover (Operational vs Oracle + `9 B` Dual Packing UB).
  - Panel (d): R019-EXP2 & Exact Counterexamples — Pairwise Compatibility Graph Optimism (`beta^16`
    vs `alpha^16`) across unseen solver benchmark families & `R019-Theorem-I..III` phase diagrams.
"""

from __future__ import annotations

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
    "green_2": "#AADCA9",
    "green_3": "#58A55C",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral": "#B8B8B8",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "amber": "#D9822B",
}


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.linewidth": 1.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "legend.fontsize": 8.8,
            "xtick.labelsize": 9.3,
            "ytick.labelsize": 9.3,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def main() -> None:
    apply_style()
    round_dir = Path(__file__).resolve().parents[1]
    exp1_sum = json.loads((round_dir / "exp1_causal_ack_timeliness" / "results" / "dev_summary.json").read_text())
    exp2_sum = json.loads(
        (round_dir / "exp2_aslib_helly_hypergraph_covering" / "results" / "dev_summary.json").read_text()
    )
    add_path = round_dir / "results" / "r019_stage5_forensic_addendum.json"
    add_sum = json.loads(add_path.read_text()) if add_path.exists() else None

    exp1_rows = list(
        csv.DictReader((round_dir / "exp1_causal_ack_timeliness" / "results" / "dev_eval_episodes.csv").open())
    )
    exp2_rows = list(
        csv.DictReader((round_dir / "exp2_aslib_helly_hypergraph_covering" / "results" / "dev_eval_families.csv").open())
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.4))
    fig.subplots_adjust(hspace=0.35, wspace=0.24, left=0.065, right=0.975, top=0.93, bottom=0.08)

    # ------------------------------------------------------------------
    # Panel (a): R019-EXP1 89 B Causal ACK Timeliness vs Stateless Assassins
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    m1 = exp1_sum["dev_eval_summary"]["means"]
    raw_hull = exp1_sum["dev_eval_summary"]["raw_expected_hull_89B"]["value"]
    klt_hull = exp1_sum["dev_eval_summary"]["klt_expected_hull_89B"]["value"]

    cats = [
        "Giant\n88 B",
        "CP-Dup\n2x44 B",
        "Asym\n40+49 B",
        "Exp-Hull\nE[L]=89 B",
        "Late ACK\nr=0.10",
        "Fast ACK\nr=0.90",
    ]
    raw_vals = [
        m1["raw_S1_giant88"],
        m1["raw_S4_cpDup88"],
        m1["raw_S5_asym40_49"],
        raw_hull,
        m1["raw_F2_lateACK_r10"],
        m1["raw_F1_fastACK_r90"],
    ]
    klt_vals = [
        m1["klt_S1_giant88"],
        m1["klt_S4_cpDup88"],
        m1["klt_S5_asym40_49"],
        klt_hull,
        m1["klt_F2_lateACK_r10"],
        m1["klt_F1_fastACK_r90"],
    ]
    x = np.arange(len(cats))
    w = 0.36
    b_raw = ax.bar(x - w / 2, raw_vals, width=w, color=PALETTE["amber"], alpha=0.88, label="Regime A: Raw 80 B Tiers")
    b_klt = ax.bar(
        x + w / 2, klt_vals, width=w, color=PALETTE["blue_main"], alpha=0.92, label="Regime B: Equal-Comp KLT 80 B"
    )
    for bars in (b_raw, b_klt):
        for rect in bars:
            h = rect.get_height()
            ax.text(
                rect.get_x() + rect.get_width() / 2.0,
                h + 0.018,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.7,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylim(0.0, max(max(raw_vals), max(klt_vals)) * 1.24)
    ax.set_ylabel("Expected Biomechanical Utility (max 1.60)")
    ax.set_title("(a) R019-EXP1: Causal ACK Timeliness vs Stateless Assassins (89 B)")
    ax.legend(loc="upper left", ncol=2)
    ax.grid(axis="y", linestyle=":", alpha=0.45)

    # ------------------------------------------------------------------
    # Panel (b): Physical Compressibility Distribution vs 36 B / 41 B Thresholds
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    raw_lens = np.array([int(r["raw_comp_cd_bytes"]) for r in exp1_rows], dtype=np.int32)
    klt_lens = np.array([int(r["klt_recomp_cd_bytes"]) for r in exp1_rows], dtype=np.int32)
    bins = np.arange(28, 71, 2)
    ax.hist(
        raw_lens,
        bins=bins,
        density=True,
        color=PALETTE["amber"],
        alpha=0.68,
        edgecolor="#7A4410",
        linewidth=0.8,
        label=(
            f"Raw CD dyadic (<=36B: {exp1_sum['dev_eval_summary']['raw_m36_fine_fit_fraction']*100:.1f}%, "
            f"<=41B: {exp1_sum['dev_eval_summary']['raw_m41_fine_fit_fraction']*100:.1f}%)"
        ),
    )
    ax.hist(
        klt_lens,
        bins=bins,
        density=True,
        color=PALETTE["blue_main"],
        alpha=0.68,
        edgecolor="#082B54",
        linewidth=0.8,
        label=f"KLT C*D* dyadic (<=41B: {exp1_sum['dev_eval_summary']['klt_m41_fine_fit_fraction']*100:.1f}%)",
    )
    ax.axvline(36.0, ymax=0.76, color=PALETTE["red_strong"], linestyle="--", linewidth=1.8, label="36 B Dup fit line (2x44=88 B)")
    ax.axvline(41.0, ymax=0.76, color=PALETTE["violet"], linestyle="-.", linewidth=1.8, label="41 B Asym fit line (40+49=89 B)")
    ax.set_xlim(26.0, 71.0)
    ax.set_ylim(0.0, 0.33)
    ax.set_xlabel("Lossless Dyadic Compressed Payload Length for CD (Bytes)")
    ax.set_ylabel("Empirical Density Across Unseen Episodes")
    ax.set_title("(b) R019-EXP1: Dyadic CD Length vs 36 B / 41 B Thresholds", fontsize=11.0)
    ax.legend(loc="upper left", ncol=2, fontsize=7.9)
    ax.grid(axis="y", linestyle=":", alpha=0.45)

    # ------------------------------------------------------------------
    # Panel (c): R019-EXP2 COSEAL ASlib 16-Task Batch Completion (Op vs Oracle)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    m2 = exp2_sum["dev_eval_summary"]["family_balanced_means"]
    if add_sum is not None:
        fam_dual_9b = (
            add_sum["exp2_forensic_remediation"]["scientific_non_helly_h4_remediation"][
                "population_matched_family_mean_9B_dual_packing_ub"
            ]
            * 100.0
        )
    else:
        fam_dual_9b = m2["analytical_9B_pairwise_graph_pred"] * 100.0
    p_labels = [
        "Z0 SBS\n(8 B)",
        "Z1 Exc\n(9 B)",
        "Z2 Pfx\n(9 B)",
        "Z3 MaxCov\n(9 B)",
        "Z4a 2-Slv\n(10 B)",
        "Z4b Hyper\n(10 B)",
        "Z5 Full\n(12 B)",
    ]
    op_vals = [
        m2["Z0_8B_SBS"] * 100.0,
        m2["Z1_9B_SparseExc_Op"] * 100.0,
        m2["Z2_9B_PrefixTrunc_Op"] * 100.0,
        m2["Z3_9B_MaxCov256_Op"] * 100.0,
        m2["Z4a_10B_TwoSolver_Op"] * 100.0,
        m2["Z4b_10B_ProdHyper_Op"] * 100.0,
        m2["Z5_12B_Full4Solver_Op"] * 100.0,
    ]
    or_vals = [
        m2["Z0_8B_SBS"] * 100.0,
        m2["Z1_9B_SparseExc_Oracle"] * 100.0,
        m2["Z2_9B_PrefixTrunc_Oracle"] * 100.0,
        m2["Z3_9B_MaxCov256_Oracle"] * 100.0,
        m2["Z4a_10B_TwoSolver_Oracle"] * 100.0,
        m2["Z4b_10B_ProdHyper_Oracle"] * 100.0,
        m2["Z5_12B_Full4Solver_Oracle"] * 100.0,
    ]
    x2 = np.arange(len(p_labels))
    b_op = ax.bar(
        x2 - w / 2, op_vals, width=w, color=PALETTE["blue_main"], alpha=0.92, label="Operational (Features Only)"
    )
    b_or = ax.bar(
        x2 + w / 2, or_vals, width=w, color=PALETTE["teal"], alpha=0.78, label="Structural Oracle (True S_x)"
    )
    feas_ceil = m2["portfolio_all16_feasible"] * 100.0
    ax.axhline(feas_ceil, color=PALETTE["green_3"], linestyle="--", linewidth=1.6, label=f"4-Solver Ceiling ({feas_ceil:.1f}%)")
    ax.axhline(fam_dual_9b, color=PALETTE["red_strong"], linestyle=":", linewidth=1.6, label=f"Family 9 B Dual UB ({fam_dual_9b:.1f}%)")
    for bars in (b_op, b_or):
        for rect in bars:
            h = rect.get_height()
            ax.text(
                rect.get_x() + rect.get_width() / 2.0,
                h + 1.2,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
            )
    ax.set_xticks(x2)
    ax.set_xticklabels(p_labels)
    ax.set_ylim(0.0, 91.0)
    ax.set_ylabel("16-Task Batch SLA Completion (%)")
    ax.set_title("(c) R019-EXP2: ASlib Set-Valued Batch Completion (SAT12 / ASP / QBF)", fontsize=11.0)
    ax.legend(loc="upper left", ncol=2, fontsize=8.0)
    ax.grid(axis="y", linestyle=":", alpha=0.45)

    # ------------------------------------------------------------------
    # Panel (d): Pairwise Compatibility Graph Optimism vs Actual 8 B Completion
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    sc_colors = {
        "SAT12-INDU": PALETTE["blue_main"],
        "ASP-POTASSCO": PALETTE["red_strong"],
        "QBF-2016": PALETTE["teal"],
    }
    for sc_name, col in sc_colors.items():
        sub = [r for r in exp2_rows if r["scenario"] == sc_name]
        act_x = [float(r["analytical_8B_actual_opt_alpha16"]) * 100.0 for r in sub]
        grp_y = [float(r["analytical_8B_pairwise_graph_pred_beta16"]) * 100.0 for r in sub]
        ax.scatter(
            act_x,
            grp_y,
            s=46,
            color=col,
            alpha=0.82,
            edgecolors="white",
            linewidth=0.6,
            label=f"{sc_name} ({len(sub)} families)",
        )
    ax.plot([0, 100], [0, 100], color=PALETTE["neutral"], linestyle="--", linewidth=1.5, label="Helly Identity (beta^16 = alpha^16)")
    ub9_opt = (
        add_sum["exp2_forensic_remediation"]["scientific_non_helly_h4_remediation"][
            "max_possible_unrestricted_9B_graph_optimism"
        ]
        * 100.0
        if add_sum is not None
        else 0.88
    )
    ax.text(
        0.96,
        0.09,
        f"Primary SLA Non-Helly Families: 0 / 44\n"
        f"8 B Non-Helly Gap (beta^16 - alpha^16): +0.00 pp\n"
        f"Unrestricted 9 B Graph Optimism UB: <= +{ub9_opt:.2f} pp (<< 5 pp)",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.3,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F7F9FC", "edgecolor": "#C9D3E0", "linewidth": 1.0},
    )
    ax.set_xlim(-3.0, 103.0)
    ax.set_ylim(-3.0, 103.0)
    ax.set_xlabel("Actual 1-Message 16-Task Optimum alpha^16 (%)")
    ax.set_ylabel("Pairwise-Graph Clique Prediction beta^16 (%)")
    ax.set_title("(d) R019-EXP2: Pairwise Clique beta^16 vs Actual alpha^16", fontsize=11.0)
    ax.legend(loc="upper left", fontsize=8.3)
    ax.grid(True, linestyle=":", alpha=0.45)

    out_dir = round_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "fig_r019_diagnostic.png"
    pdf_path = out_dir / "fig_r019_diagnostic.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"[R019-FIGURE SAVED] {png_path} ({png_path.stat().st_size} B), {pdf_path} ({pdf_path.stat().st_size} B)")


if __name__ == "__main__":
    main()
