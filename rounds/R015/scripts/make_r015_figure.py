#!/usr/bin/env python3
"""Render publication-grade 4-panel diagnostic figure for Round R015 (figures4papers style)."""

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
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "dark": "#222222",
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
            "xtick.major.width": 1.4,
            "ytick.major.width": 1.4,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def main() -> None:
    apply_style()
    round_dir = Path(__file__).resolve().parents[1]
    exp1 = json.loads((round_dir / "exp1_earthscope_pwave_polarization/results/dev_summary.json").read_text(encoding="utf-8"))
    exp2 = json.loads((round_dir / "exp2_ptbxl_multiview_unanimity/results/dev_summary.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.8))
    plt.subplots_adjust(left=0.07, right=0.98, top=0.92, bottom=0.08, wspace=0.24, hspace=0.33)
    fig.suptitle(
        "R015 Diagnostic Summary: Closed-Frame P-Wave Rotation Codebooks vs Clinical Multi-View Fréchet Bounds",
        fontsize=13.5,
        fontweight="bold",
        y=0.975,
    )

    # ------------------------------------------------------------------
    # Panel (A): EXP1 Rate-Distortion across 20 B / 28 B / 44 B
    # ------------------------------------------------------------------
    ax_a = axes[0, 0]
    budgets = [20, 28, 44]
    b_keys = ["20B", "28B", "44B"]

    def _get_nmse(m: str) -> list[float]:
        return [exp1["budget_results"][bk]["methods"][m]["mean_nmse"] for bk in b_keys]

    series_a = [
        ("K4 Vertical-Only KLT (0B dir)", _get_nmse("K4_VerticalOnly_Time_KLT"), "#888888", "--", "v", 1.8),
        ("R1 2B Axis Pure Rank-1", _get_nmse("R1_2BAxis_PureRank1"), PALETTE["red_2"], ":", "d", 2.1),
        ("K1 Joint 192D Mixed-Bit KLT", _get_nmse("K1_Joint192_MixedBit_KLT"), PALETTE["red_strong"], "-", "s", 2.2),
        ("K2 Kronecker 3x64 KLT", _get_nmse("K2_Kronecker_SpaceTime_KLT"), PALETTE["violet"], "-.", "^", 2.1),
        ("R2 2B Canonical Multi-Comp", _get_nmse("R2_2BAxis_CanonicalFrame_MultiComp"), PALETTE["blue_secondary"], "-", "o", 2.3),
        ("K8 1B Closed-Loop SO(3) Codebook", _get_nmse("K8_LearnedRotCodebook_1B_KLT"), PALETTE["blue_main"], "-", "P", 2.8),
        ("Oracle 0B Open-Loop SVD", _get_nmse("Diag_OracleFreeRot"), PALETTE["teal"], "--", "*", 2.1),
    ]
    for lbl, vals, col, ls, mk, lw in series_a:
        ax_a.plot(budgets, vals, label=lbl, color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=6.5)

    r1_floor = exp1["physical_polarization_diagnostics"]["dev_eval_mean_1_minus_rho1_pure_rank1_floor"]
    ax_a.axhline(r1_floor, color=PALETTE["red_strong"], linestyle=":", linewidth=1.3, alpha=0.75)
    ax_a.text(33.2, r1_floor * 0.86, f"Rank-1 floor $1-\\bar{{\\rho}}_1 = {r1_floor:.4f}$", fontsize=8.8, color=PALETTE["red_strong"], va="top")

    ax_a.set_yscale("log")
    ax_a.set_ylim(0.011, 0.98)
    ax_a.set_xticks(budgets)
    ax_a.set_xticklabels(["20 B\n(160 bit)", "28 B\n(224 bit)", "44 B\n(352 bit)"])
    ax_a.set_ylabel("Mean 3-Component Waveform NMSE (log)")
    ax_a.set_xlabel("Closed Packet Budget (incl. 8 B Header + CRC-16)")
    ax_a.set_title("(A) DS-047 Global P-Waves (G=176): Closed-Loop 1B Codebook Wins", loc="left")
    ax_a.grid(True, which="major", axis="y", linestyle=":", alpha=0.45)
    ax_a.legend(loc="upper right", fontsize=8.2, ncol=2, columnspacing=0.9, handlelength=2.0)

    # ------------------------------------------------------------------
    # Panel (B): EXP1 28 B Moment-Matched Mechanism Intervention
    # ------------------------------------------------------------------
    ax_b = axes[0, 1]
    mech = exp1["mechanism_intervention_28B_rademacher_moment_matched"]
    b28_m = exp1["budget_results"]["28B"]["methods"]
    regimes = [
        "Natural Surface P-Wave\n(76.9% Vertical Z)",
        "Arm C: Shared Haar SO(3)\n(Isotropic, Shared Axis)",
        "Arm I: Modewise Haar SO(3)\n(Same 192x192 Cov, Indep)",
    ]
    k1_vals = [
        b28_m["K1_Joint192_MixedBit_KLT"]["mean_nmse"],
        mech["shared_haar_arm_K1_mean_nmse"],
        mech["modewise_indep_haar_arm_K1_mean_nmse"],
    ]
    r2_vals = [
        b28_m["R2_2BAxis_CanonicalFrame_MultiComp"]["mean_nmse"],
        mech["shared_haar_arm_Proposed_mean_nmse"],
        mech["modewise_indep_haar_arm_Proposed_mean_nmse"],
    ]
    x_pos = np.arange(len(regimes))
    width = 0.28
    bars_k1 = ax_b.bar(x_pos - width * 0.55, k1_vals, width=width, color=PALETTE["red_strong"], label="K1 Joint 192D KLT (0B dir)")
    bars_r2 = ax_b.bar(x_pos + width * 0.55, r2_vals, width=width, color=PALETTE["blue_secondary"], label="R2 Instance Axis Frame (2B dir)")
    # Plot K8 marker on natural regime
    k8_nat = b28_m["K8_LearnedRotCodebook_1B_KLT"]["mean_nmse"]
    ax_b.scatter([0], [k8_nat], color=PALETTE["blue_main"], marker="P", s=95, zorder=5, label=f"K8 1B SO(3) Codebook ({k8_nat:.4f})")

    for bar in list(bars_k1) + list(bars_r2):
        h = bar.get_height()
        ax_b.text(bar.get_x() + bar.get_width() * 0.5, h + 0.0016, f"{h:.4f}", ha="center", va="bottom", fontsize=8.5)

    dm = mech["delta_mech_paired_bootstrap"]
    ax_b.annotate(
        f"$\\Delta_{{\\mathrm{{mech}}}} = +{dm['mean_diff']:.4f}$\n98.75% CI $[+{dm['ci9875_low']:.4f}, +{dm['ci9875_high']:.4f}]$\n(H2 PASS; Energy err $< 10^{{-22}}$)",
        xy=(1.28, 0.0465),
        xytext=(1.02, 0.088),
        fontsize=8.6,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": PALETTE["green_1"], "edgecolor": PALETTE["teal"], "lw": 1.1},
        arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 1.3},
    )
    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels(regimes, fontsize=9.0)
    ax_b.set_ylim(0.0, 0.114)
    ax_b.set_ylabel("28 B Mean Waveform NMSE")
    ax_b.set_title("(B) Exact 2nd-Moment-Matched Intervention vs Anisotropy", loc="left")
    ax_b.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax_b.legend(loc="upper left", fontsize=8.5)

    # ------------------------------------------------------------------
    # Panel (C): EXP2 Frechet Feasibility Wall vs Reversal Threshold t_rev
    # ------------------------------------------------------------------
    ax_c = axes[1, 0]
    anat = exp2["natural_clinical_third_order_error_anatomy"]["dev_eval"]
    u_prob = anat["U_unanimity_prob"]
    s2_val = anat["s2"]
    t_min = anat["frechet_t_min"]
    t_max = anat["frechet_t_max"]
    t_rev = anat["t_rev_threshold"]
    t_emp = anat["t_emp_observed"]

    t_axis = np.linspace(0.0, 0.042, 300)
    ru_curve = t_axis / u_prob
    rs_curve = np.maximum(0.0, (s2_val - 3.0 * t_axis) / (1.0 - u_prob))

    ax_c.axvspan(t_min, t_max, color=PALETTE["green_1"], alpha=0.65, label=f"Fréchet Feasible $[0, {t_max:.4f}]$")
    ax_c.axvspan(t_max, 0.042, color=PALETTE["red_1"], alpha=0.55, label=f"Infeasible ($t > t_{{\\max}} = {t_max:.4f}$)")
    ax_c.plot(t_axis, rs_curve, color=PALETTE["red_strong"], linewidth=2.4, label="2:1 Split Error $r_S(t)$")
    ax_c.plot(t_axis, ru_curve, color=PALETTE["blue_main"], linewidth=2.4, label="3:0 Unanimity Error $r_U(t)$")

    ax_c.axvline(t_rev, color=PALETTE["violet"], linestyle="--", linewidth=1.8)
    ax_c.text(t_rev - 0.0005, 0.27, f"$t_{{\\mathrm{{rev}}}} = {t_rev:.4f}$\n(Infeasible!)", fontsize=8.6, color=PALETTE["violet"], fontweight="bold", ha="right")

    ax_c.scatter([t_emp], [anat["r_U_unanimity_error_rate"]], color=PALETTE["blue_main"], s=85, zorder=6)
    ax_c.scatter([t_emp], [anat["r_S_split_error_rate"]], color=PALETTE["red_strong"], s=85, zorder=6)
    ax_c.axvline(t_emp, color=PALETTE["dark"], linestyle=":", linewidth=1.5)
    ax_c.annotate(
        f"Natural PTB-XL (G=240)\n$t_{{\\mathrm{{emp}}}} = {t_emp:.4f}$\n$r_U = 2.56\\% \\ll r_S = 28.89\\%$",
        xy=(t_emp, anat["r_S_split_error_rate"]),
        xytext=(0.0035, 0.36),
        fontsize=8.6,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "edgecolor": PALETTE["dark"], "lw": 1.0},
        arrowprops={"arrowstyle": "->", "color": PALETTE["dark"], "lw": 1.2},
    )

    ax_c.set_xlim(0.0, 0.042)
    ax_c.set_ylim(0.0, 0.66)
    ax_c.set_xlabel("Third-Order Joint Witness Error Rate $t = \\Pr(E_1=E_2=E_3=1)$")
    ax_c.set_ylabel("Conditional Majority Error Rate")
    ax_c.set_title("(C) DS-048 Clinical ECG: Fréchet Bound Falsifies Hard Reversal", loc="left")
    ax_c.grid(True, linestyle=":", alpha=0.45)
    ax_c.legend(loc="upper right", fontsize=8.2)

    # ------------------------------------------------------------------
    # Panel (D): EXP2 Closed 27 B (3 x 9 B) Selective Risk Across Rules
    # ------------------------------------------------------------------
    ax_d = axes[1, 1]
    c065 = exp2["cost_sweep_results"]["c_0.065"]["methods"]
    c030 = exp2["cost_sweep_results"]["c_0.030"]["methods"]
    rule_keys = [
        ("M1_BestSingleWitness_Chow", "M1 Single\nWitness"),
        ("M2_FixedPair_Minimax", "M2 Fixed\n2-Pair"),
        ("M5_Hard_NaiveBayes_Indep", "M5 1-bit\nNaiveBayes"),
        ("M4_Hard_Majority_UnanimityFirst", "M4 Unan-\nFirst"),
        ("M6_Hard_PairwiseMaxEnt", "M6 Pairwise\nMaxEnt"),
        ("M7_Hard_8State_EmpBayes", "M7 8-State\nEmpBayes"),
        ("M8_Soft8bit_LogOdds_Fusion", "M8 8-bit\nLog-Odds"),
        ("Diag_Centralized12Lead_Soft8bit_9B", "Central\n12-Lead 9B"),
    ]
    r_labels = [lbl for _, lbl in rule_keys]
    vals_065 = [c065[k]["selective_risk_Lc"] for k, _ in rule_keys]
    vals_030 = [c030[k]["selective_risk_Lc"] for k, _ in rule_keys]

    xd = np.arange(len(rule_keys))
    wd = 0.36
    b1 = ax_d.bar(xd - wd * 0.52, vals_065, width=wd, color=PALETTE["blue_secondary"], label="Primary $c = 0.065$ (27 B)")
    b2 = ax_d.bar(xd + wd * 0.52, vals_030, width=wd, color=PALETTE["teal"], alpha=0.88, label="Strict $c = 0.030$ (27 B)")
    # Highlight M8 bars in primary deep blue
    b1[6].set_color(PALETTE["blue_main"])
    b2[6].set_color("#1B6F7A")
    b1[7].set_color(PALETTE["neutral"])
    b2[7].set_color("#A9A9A9")

    for idx_b, bar in enumerate(b1):
        h = bar.get_height()
        ax_d.text(bar.get_x() + bar.get_width() * 0.5, h + 0.0012, f"{h:.3f}", ha="center", va="bottom", fontsize=7.8, rotation=0)

    ax_d.annotate(
        "M4 = M6 = M7 (0.0330):\n0.0000 3rd-order gain!\nM8 Soft 8-bit: 0.0238 (-28.0%)\n(1.09% accepted MI error)",
        xy=(6 - wd * 0.52, vals_065[6] + 0.0048),
        xytext=(2.65, 0.054),
        fontsize=8.4,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": PALETTE["green_1"], "edgecolor": PALETTE["blue_main"], "lw": 1.1},
        arrowprops={"arrowstyle": "->", "color": PALETTE["blue_main"], "lw": 1.2},
    )

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(r_labels, fontsize=8.3)
    ax_d.set_ylim(0.0, 0.076)
    ax_d.set_ylabel("Selective Clinical Risk $L_c$ (Lower Better)")
    ax_d.set_title("(D) Closed 27 B (3x9 B) Fusion: Soft 8-bit Crushes 1-bit Rules", loc="left")
    ax_d.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax_d.legend(loc="upper right", fontsize=8.5)

    out_dir = round_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "fig_r015_diagnostic.png"
    pdf_path = out_dir / "fig_r015_diagnostic.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"FIGURE_SAVED: {png_path} ({png_path.stat().st_size} B), {pdf_path} ({pdf_path.stat().st_size} B)")


if __name__ == "__main__":
    main()
