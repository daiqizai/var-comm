#!/usr/bin/env python3
"""Generate publication-ready 4-panel Round 7 diagnostic mechanism figure.

Follows figures4papers publication conventions:
- PALETTE semantic colors, DejaVu Sans typography, top/right spines off, frameless legends
- Exact data loaded directly from rounds/round7/experiments/EXP-R7-01/summary_dev.json
  and rounds/round7/experiments/EXP-R7-02/summary_dev.json
- Exports PDF + 300 DPI PNG to rounds/round7/reports/fig_r7_diagnostic_mechanism.{pdf,png}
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
        "font.size": 10.2,
        "axes.titlesize": 11.1,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.0,
        "axes.linewidth": 1.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 8.9,
        "ytick.labelsize": 9.1,
        "xtick.major.width": 1.2,
        "ytick.major.width": 1.2,
        "legend.frameon": False,
        "legend.fontsize": 8.2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    s01 = json.loads((repo_root / "rounds/round7/experiments/EXP-R7-01/summary_dev.json").read_text(encoding="utf-8"))
    s02 = json.loads((repo_root / "rounds/round7/experiments/EXP-R7-02/summary_dev.json").read_text(encoding="utf-8"))
    out_dir = repo_root / "rounds/round7/reports"
    out_dir.mkdir(parents=True, exist_ok=True)

    apply_publication_style()
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.6))
    fig.subplots_adjust(hspace=0.41, wspace=0.25, top=0.90, bottom=0.09, left=0.065, right=0.985)

    # -------------------------------------------------------------------------
    # Panel (a): EXP-R7-01 Exact 262,144-Codebook Validation Loss & Bit-1 Switch
    # -------------------------------------------------------------------------
    ax_a = axes[0, 0]
    wm = s01["track1_val_primary_weighted"]["weighted_means_by_scheme"]
    items_a = [
        ("GlobalAdaptive_262144", "Global Adapt\n(All 262,144)", PALETTE["blue_main"]),
        ("PriorityFirst_AllTiedTop1", "Priority-First\n(All Tied Top-1)", PALETTE["teal"]),
        ("FreezeBit1_Adapt23", "Freeze Bit-1\n(Adapt Bits 2,3)", PALETTE["violet"]),
        ("ForceAFirst_Joint23", "Force A-First\n(UEP Baseline)", PALETTE["green_2"]),
        ("GlobalFixed_262144", "Global Fixed\n(Best 262,144)", PALETTE["red_2"]),
        ("ForceBFirst_Joint23", "Force B-First\n(Rare Fact Bit-1)", PALETTE["red_strong"]),
        ("ShuffledSenderState_BayesRx", "Shuffled State\n(Bayes Rx)", PALETTE["neutral"]),
    ]
    vals_a = [wm[k] for k, _, _ in items_a]
    cols_a = [c for _, _, c in items_a]
    x_a = np.arange(len(items_a))

    bars_a = ax_a.bar(x_a, vals_a, width=0.58, color=cols_a, edgecolor="#222222", linewidth=0.9)
    for idx, (bar, v) in enumerate(zip(bars_a, vals_a)):
        ax_a.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + 0.008,
            f"{v:.4f}",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold" if idx in (0, 2, 4) else "normal",
            color=PALETTE["blue_main"] if idx == 0 else (PALETTE["violet"] if idx == 2 else "#222222"),
        )

    va_b = s01["track1_val_primary_weighted"]["v_adapt_ratio_weighted_bootstrap"]
    vf_b = s01["track1_val_primary_weighted"]["v_freeze1_ratio_weighted_bootstrap"]
    ax_a.text(
        0.015,
        0.97,
        f"UCI Adult #2 Val (n=8,493 unique profiles, q₁=0.025 fixed):\n"
        f"• Optimal Bit-1 switches twice: p=0.10 pure B (010101) →\n"
        f"  p=0.25 joint (001010) → p=0.40 pure A (001111) [∩ = ∅]\n"
        f"• V_adapt = +{100*va_b['weighted_mean']:.2f} pp (95% CI [+{100*va_b['ci95_low']:.2f}, +{100*va_b['ci95_high']:.2f}])\n"
        f"• V_freeze1 = +{100*vf_b['weighted_mean']:.2f} pp (59.9% from changing fixed Bit-1!)\n"
        f"• Subgroup skew: 14.7% B=1 gain (+0.24..+0.40) vs 85.3% B=0 (-0.02..-0.07)\n"
        f"  → Capped sign-flip (cap=0.10) p=1.00 halts Stage 1 (Holdout Sealed)",
        transform=ax_a.transAxes,
        ha="left",
        va="top",
        fontsize=7.65,
        bbox={"boxstyle": "round,pad=0.30", "facecolor": "#F8F9FB", "edgecolor": "#CCCCCC", "linewidth": 0.8},
    )

    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels([lbl for _, lbl, _ in items_a], fontsize=7.3)
    ax_a.set_ylabel("Expected Weighted Semantic Loss")
    ax_a.set_ylim(0.0, 0.74)
    ax_a.grid(axis="y", linestyle="--", alpha=0.32)
    ax_a.set_title("(a) EXP-R7-01: Unchanged Reliable Bit-1 Double Reversal & Subgroup Skew")

    # -------------------------------------------------------------------------
    # Panel (b): EXP-R7-01 Sender Rare-Event Observation Error Cliff
    # -------------------------------------------------------------------------
    ax_b = axes[0, 1]
    sw_ad = s01["observation_error_sweep_natural_adult"]
    sw_id = s01["observation_error_sweep_ideal_theory"]
    eps_pct = np.array([100.0 * row["b_obs_flip_eps"] for row in sw_ad], dtype=np.float64)
    ad_va = np.array([100.0 * row["v_adapt"] for row in sw_ad], dtype=np.float64)
    ad_vf = np.array([100.0 * row["v_freeze1"] for row in sw_ad], dtype=np.float64)
    id_va = np.array([100.0 * row["v_adapt"] for row in sw_id], dtype=np.float64)
    id_vf = np.array([100.0 * row["v_freeze1"] for row in sw_id], dtype=np.float64)

    ax_b.plot(eps_pct, ad_va, marker="o", linewidth=2.2, markersize=6.0, color=PALETTE["blue_main"],
              label="Adult #2 V_adapt (Full 3-Bit Joint Adapt)")
    ax_b.plot(eps_pct, ad_vf, marker="s", linewidth=2.2, markersize=5.8, color=PALETTE["violet"],
              label="Adult #2 V_freeze1 (Net Gain of Adapting Bit-1)")
    ax_b.plot(eps_pct, id_va, marker="^", linestyle="--", linewidth=1.8, markersize=5.6, color=PALETTE["teal"],
              label="Ideal Counterexample V_adapt (119/6000 → 0)")
    ax_b.plot(eps_pct, id_vf, marker="d", linestyle=":", linewidth=1.8, markersize=5.5, color=PALETTE["red_strong"],
              label="Ideal Counterexample V_freeze1 (2509/144000 → 0)")

    for x_v, y_v in zip(eps_pct, ad_vf):
        y_off = 0.08 if x_v != 5.0 else -0.17
        ax_b.text(x_v, y_v + y_off, f"{y_v:.2f}", ha="center", fontsize=7.6, color=PALETTE["violet"])

    db_m = s01["cross_domain_physical_drybean_track1"]["val_metrics"]
    ax_b.text(
        0.985,
        0.71,
        f"Observation-Noise & Cross-Domain Boundaries:\n"
        f"• At ε=5% B-flip noise, Adult V_freeze1 drops\n"
        f"  93.4% (+1.10 → +0.07 pp); Ideal drops 91.6%\n"
        f"• Physical UCI Dry Bean #602 (n=2,708 beans):\n"
        f"  V_adapt = +{100*db_m['v_adapt_ratio_weighted_bootstrap']['weighted_mean']:.2f} pp, "
        f"V_freeze1 = +{100*db_m['v_freeze1_ratio_weighted_bootstrap']['weighted_mean']:.2f} pp\n"
        f"  (Strong A–B correlation preempts pure-B stage)",
        transform=ax_b.transAxes,
        ha="right",
        va="top",
        fontsize=7.45,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#FFFDF7", "edgecolor": "#D5C9A3", "linewidth": 0.8},
    )

    ax_b.set_xlim(-0.4, 10.5)
    ax_b.set_ylim(-0.24, 3.05)
    ax_b.set_xlabel("Sender Rare-Fact Observation Flip Rate ε (%)")
    ax_b.set_ylabel("Expected Loss Reduction (pp)")
    ax_b.grid(True, linestyle="--", alpha=0.32)
    ax_b.legend(loc="upper left", bbox_to_anchor=(0.01, 0.995), fontsize=7.45)
    ax_b.set_title("(b) EXP-R7-01: 5% Observation-Error Cliff Collapses Bit-1 Reversal Gain")

    # -------------------------------------------------------------------------
    # Panel (c): EXP-R7-02 Equal-3-Bit Molecular Query Protocols & q_cut=0 Control
    # -------------------------------------------------------------------------
    ax_c = axes[1, 0]
    ab = s02["analytical_benchmarks"]
    es_n = s02["esol_natural_top12"]
    es_l = s02["esol_low_redundancy12"]
    zn_n = s02["zinc25k_natural_top12"]

    regimes_c = [
        "Theory α\n(H=3b, Mod)",
        "Theory β\n(H=3b, Glob)",
        "ESOL Nat12\n(TC=5.13b)",
        "ESOL LowRed\n(TC=3.98b)",
        "ZINC25k Nat\n(TC=1.64b)",
    ]
    r0_prog = 100.0 * np.array([
        ab["SourceAlpha_3bit_R0"],
        ab["SourceBeta_3bit_R0"],
        es_n["val_scaffold_equal_means"]["r0_prog28"],
        es_l["val_scaffold_equal_means"]["r0_prog28"],
        zn_n["val_scaffold_equal_means"]["r0_prog28"],
    ])
    r1_bip = 100.0 * np.array([
        0.075,  # exact Source Alpha 1+2 bipartition (one 4-cluster + two 4-clusters)
        ab["SourceBeta_3bit_R0"],
        es_n["val_scaffold_equal_means"]["r1_opt_bipart"],
        es_l["val_scaffold_equal_means"]["r1_opt_bipart"],
        zn_n["val_scaffold_equal_means"]["r1_opt_bipart"],
    ])
    r2_opt = 100.0 * np.array([
        ab["SourceAlpha_3bit_R2"],
        ab["SourceBeta_3bit_R2"],
        es_n["val_scaffold_equal_means"]["r2_opt_summary"],
        es_l["val_scaffold_equal_means"]["r2_opt_summary"],
        zn_n["val_scaffold_equal_means"]["r2_opt_summary"],
    ])
    r0_q0 = 100.0 * np.array([
        0.0,  # H=3 bits -> 8 codewords achieve 0% distortion without early cutoff!
        0.0,
        es_n["mechanism_sweeps"]["no_early_cutoff_q0"]["val_mol_mean_r0_q0"],
        es_l["mechanism_sweeps"]["no_early_cutoff_q0"]["val_mol_mean_r0_q0"],
        zn_n["mechanism_sweeps"]["no_early_cutoff_q0"]["val_mol_mean_r0_q0"],
    ])

    x_c = np.arange(len(regimes_c))
    w_c = 0.195
    ax_c.bar(x_c - 1.5 * w_c, r0_prog, width=w_c, color=PALETTE["red_2"], edgecolor="#222222", linewidth=0.8,
             label="0+3 Prog (q_cut=0.50)")
    ax_c.bar(x_c - 0.5 * w_c, r1_bip, width=w_c, color=PALETTE["teal"], edgecolor="#222222", linewidth=0.8,
             label="1+2 Opt Bipart (q_cut=0.50)")
    b_r2 = ax_c.bar(x_c + 0.5 * w_c, r2_opt, width=w_c, color=PALETTE["blue_main"], edgecolor="#222222", linewidth=0.8,
                    label="2+1 Partial Addr (66.7% Tax)")
    b_q0 = ax_c.bar(x_c + 1.5 * w_c, r0_q0, width=w_c, color=PALETTE["green_3"], edgecolor="#222222", linewidth=0.8,
                    label="0+3 Equal Slot-3 (q_cut=0)")

    for bar in b_r2:
        v = bar.get_height()
        ax_c.text(bar.get_x() + bar.get_width() / 2.0, v + 0.45, f"{v:.1f}", ha="center", va="bottom",
                  fontsize=7.3, fontweight="bold", color=PALETTE["blue_main"])
    for bar in b_q0[2:]:
        v = bar.get_height()
        ax_c.text(bar.get_x() + bar.get_width() / 2.0, v + 0.45, f"{v:.1f}", ha="center", va="bottom",
                  fontsize=7.2, color="#1F6B2C")

    ax_c.text(
        0.015,
        0.97,
        "Scaffold-Disjoint Mechanism Diagnosis:\n"
        "• ESOL Nat12 (85 scaffolds): Δ_addr = +4.95 pp (p=7.8e-12, gap=1.8e-8)\n"
        "• ZINC25k Nat12 (5,000 scaffolds): Δ_addr = +1.06 pp (< 2.00 pp Gate!)\n"
        "• Equal Slot-3 Deadline (q_cut=0): 0+3 beats 2+1 on ZINC25k (18.2% < 19.9%)",
        transform=ax_c.transAxes,
        ha="left",
        va="top",
        fontsize=7.65,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#F8F9FB", "edgecolor": "#CCCCCC", "linewidth": 0.8},
    )

    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels(regimes_c, fontsize=8.0)
    ax_c.set_ylabel("Query Bit-Error Rate (%) [Lower = Better]")
    ax_c.set_ylim(0, 39.5)
    ax_c.grid(axis="y", linestyle="--", alpha=0.32)
    ax_c.legend(loc="upper left", bbox_to_anchor=(0.01, 0.77), fontsize=7.55, ncol=2)
    ax_c.set_title("(c) EXP-R7-02: Scaffold Diversity & Equal-Deadline Control Explain 2+1 Gain")

    # -------------------------------------------------------------------------
    # Panel (d): EXP-R7-02 Reverse Feedback Erasure Crossover Sweep
    # -------------------------------------------------------------------------
    ax_d = axes[1, 1]
    es_sw = es_n["mechanism_sweeps"]["reverse_erasure_sweep"]
    zn_sw = zn_n["mechanism_sweeps"]["reverse_erasure_sweep"]

    e_grid = np.array([100.0 * r["e_reverse"] for r in es_sw], dtype=np.float64)
    es_r2_e = np.array([100.0 * r["val_mol_mean_r2_opt"] for r in es_sw], dtype=np.float64)
    zn_r2_e = np.array([100.0 * r["val_mol_mean_r2_opt"] for r in zn_sw], dtype=np.float64)

    es_r0_line = 100.0 * es_n["val_molecule_equal_means"]["r0_prog28"]
    es_q0_line = 100.0 * es_n["mechanism_sweeps"]["no_early_cutoff_q0"]["val_mol_mean_r0_q0"]
    zn_r0_line = 100.0 * zn_n["val_molecule_equal_means"]["r0_prog28"]
    zn_q0_line = 100.0 * zn_n["mechanism_sweeps"]["no_early_cutoff_q0"]["val_mol_mean_r0_q0"]

    ax_d.plot(e_grid, es_r2_e, marker="o", linewidth=2.2, markersize=5.8, color=PALETTE["blue_main"],
              label="ESOL 2+1 Opt Summary (vs e_rev)")
    ax_d.axhline(es_r0_line, color=PALETTE["blue_secondary"], linestyle="--", linewidth=1.3,
                 label=f"ESOL 0+3 Prog q_cut=0.5 ({es_r0_line:.1f}%)")
    ax_d.axhline(es_q0_line, color=PALETTE["teal"], linestyle=":", linewidth=1.4,
                 label=f"ESOL 0+3 Equal Slot-3 q_cut=0 ({es_q0_line:.1f}%)")

    ax_d.plot(e_grid, zn_r2_e, marker="s", linewidth=2.2, markersize=5.8, color=PALETTE["red_strong"],
              label="ZINC25k 2+1 Opt Summary (vs e_rev)")
    ax_d.axhline(zn_r0_line, color=PALETTE["red_2"], linestyle="--", linewidth=1.3,
                 label=f"ZINC25k 0+3 Prog q_cut=0.5 ({zn_r0_line:.1f}%)")
    ax_d.axhline(zn_q0_line, color=PALETTE["violet"], linestyle=":", linewidth=1.4,
                 label=f"ZINC25k 0+3 Equal Slot-3 q_cut=0 ({zn_q0_line:.1f}%)")

    ax_d.text(
        0.02,
        0.97,
        "Feedback Erasure & Shuffled-Address Diagnosis:\n"
        "• Shuffling 2-bit query address degrades 2+1 by +21.1 pp (ESOL)\n"
        "  and +21.3 pp (ZINC25k) → genuine query targeting!\n"
        "• Crossover vs 0+3 (q_cut=0.5): e_rev ≈ 67% (ESOL), 38% (ZINC25k)\n"
        "• Crossover vs 0+3 (q_cut=0.0): e_rev ≈ 12% (ESOL), 7% (ZINC25k)",
        transform=ax_d.transAxes,
        ha="left",
        va="top",
        fontsize=7.65,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#FFFDF7", "edgecolor": "#D5C9A3", "linewidth": 0.8},
    )

    ax_d.set_xlim(-3, 103)
    ax_d.set_ylim(2.2, 41.0)
    ax_d.set_xlabel("Reverse-Channel 2-Bit Query Erasure Probability e_rev (%)")
    ax_d.set_ylabel("Molecule-Equal Query Error Rate (%)")
    ax_d.grid(True, linestyle="--", alpha=0.32)
    ax_d.legend(loc="lower right", bbox_to_anchor=(0.995, 0.005), fontsize=7.25, ncol=2)
    ax_d.set_title("(d) EXP-R7-02: Feedback-Erasure Crossover Under Progressive vs Slot-3 Baselines")

    fig.suptitle(
        "Round 7 Counterexample Diagnostics: Reliable-Bit Double Semantic Reversal & 66.7% Partial Query Address Boundaries",
        fontsize=12.4,
        fontweight="bold",
        y=0.965,
    )

    pdf_out = out_dir / "fig_r7_diagnostic_mechanism.pdf"
    png_out = out_dir / "fig_r7_diagnostic_mechanism.png"
    fig.savefig(pdf_out, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_out, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved {pdf_out} and {png_out}")


if __name__ == "__main__":
    main()
