#!/usr/bin/env python3
"""Publication-ready 4-panel diagnostic figure for Round R011.

Follows scientific-figure-making conventions (PALETTE, top/right spines off, frameless
legends, 300-DPI PNG + vector PDF export via Agg backend). Reads strictly from
repository-relative JSON artifacts with zero hardcoded private paths.
"""

from __future__ import annotations

from fractions import Fraction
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
    "neutral": "#9E9E9E",
    "teal": "#2F8590",
    "violet": "#8B4583",
    "amber": "#C97A10",
}


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "font.size": 9.8,
            "axes.titlesize": 10.4,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.8,
            "axes.linewidth": 1.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 8.9,
            "ytick.labelsize": 8.9,
            "legend.frameon": False,
            "legend.fontsize": 8.1,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def main() -> None:
    apply_style()
    round_dir = Path(__file__).resolve().parents[1]
    exp1_res = round_dir / "exp1_third_order_mdc_3d" / "results"
    exp2_res = round_dir / "exp2_non_nested_ecg_microdiff" / "results"
    out_dir = round_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    t1 = json.loads((exp1_res / "theory_certificate.json").read_text(encoding="utf-8"))
    s1 = json.loads((exp1_res / "dev_summary.json").read_text(encoding="utf-8"))
    t2 = json.loads((exp2_res / "theory_certificate.json").read_text(encoding="utf-8"))
    s2 = json.loads((exp2_res / "dev_summary.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(14.8, 10.0))
    fig.subplots_adjust(left=0.062, right=0.985, top=0.902, bottom=0.080, wspace=0.23, hspace=0.35)
    fig.suptitle(
        "R011 Counter-Intuitive Theorems vs Physical Boundaries: 3rd-Order Erasure MDC (DS-041) & Non-Nested RD Paradox (DS-042)",
        fontsize=12.0,
        fontweight="bold",
        y=0.968,
    )

    # =========================================================================
    # Panel (A): R011-EXP1 Equal-1st/2nd-Moment 3rd-Order Sweep (Theory vs 3D)
    # =========================================================================
    ax = axes[0, 0]
    gaps_pct = []
    m_adv_3d_pp = []
    klt_vs_m_3d_pp = []
    for item_t, item_s in zip(t1["mirror_sweep"], s1["mirror_sweep"]):
        # Collect Z+ point and Z- point across the 9-point mirror sweep
        g_plus = float(Fraction(item_t["plus"]["gap"])) * 100.0
        g_minus = float(Fraction(item_t["minus"]["gap"])) * 100.0
        # P_minus_M > 0 means M has lower classification error than P!
        pm_plus = float(item_s["primary"]["P_minus_M_plus"][0]) * 100.0
        pm_minus = float(item_s["primary"]["P_minus_M_minus"][0]) * 100.0
        # KLT_PET_128 advantage over Spatial M: L_M - L_KLT_PET
        m_plus_err = float(item_s["all_state_means"]["Fixed_M_Spatial"][0][0])
        m_minus_err = float(item_s["all_state_means"]["Fixed_M_Spatial"][1][0])
        klt_plus_err = float(item_s["fixed"]["Z+"]["cls_err"])
        klt_minus_err = float(item_s["fixed"]["Z-"]["cls_err"])
        gaps_pct.extend([g_minus, g_plus])
        m_adv_3d_pp.extend([pm_minus, pm_plus])
        klt_vs_m_3d_pp.extend([(m_minus_err - klt_minus_err) * 100.0, (m_plus_err - klt_plus_err) * 100.0])

    order = np.argsort(gaps_pct)
    x_gap = np.array(gaps_pct)[order]
    y_mp = np.array(m_adv_3d_pp)[order]
    y_klt = np.array(klt_vs_m_3d_pp)[order]
    # Deduplicate exact zero point
    uniq_x, uniq_idx = np.unique(np.round(x_gap, 6), return_index=True)
    x_gap = x_gap[uniq_idx]
    y_mp = y_mp[uniq_idx]
    y_klt = y_klt[uniq_idx]

    ax.axhline(0.0, color="#555555", lw=1.1, linestyle="--")
    ax.axvline(0.0, color="#888888", lw=0.9, linestyle=":")
    ax.plot(
        x_gap,
        x_gap,
        "--o",
        color=PALETTE["blue_secondary"],
        lw=2.0,
        ms=4.5,
        label="Exact F2 Theory: U_M - U_P = beta - alpha (%)",
    )
    ax.plot(
        x_gap,
        y_mp,
        "-s",
        color=PALETTE["red_strong"],
        lw=2.2,
        ms=5.0,
        label="3D ModelNet10: Err(Cyclic P) - Err(Spatial M) (pp)",
    )
    ax.plot(
        x_gap,
        -y_klt,
        "-^",
        color=PALETTE["green_3"],
        lw=2.0,
        ms=5.0,
        label="3D ModelNet10: Err(KLT-PET 128) - Err(Spatial M) (pp)",
    )

    # Also mark the artificial parity E state contrast at beta-alpha = +25% scaled reference box
    eo = s1["parity_E_O"]["E_O_in_plus_minus_slots"]
    eo_e_diff = (eo["Fixed_P_Spatial_Cyclic"]["Z+"]["cls_err"] - eo["Fixed_M_Spatial"]["Z+"]["cls_err"]) * 100.0
    eo_o_diff = (eo["Fixed_P_Spatial_Cyclic"]["Z-"]["cls_err"] - eo["Fixed_M_Spatial"]["Z-"]["cls_err"]) * 100.0

    ax.set_title("(A) R011-EXP1: Equal-1st/2nd-Moment 3rd-Order Sweep (DS-041, G=300)", loc="left", pad=8)
    ax.set_xlabel("3rd-Order Erasure Asymmetry (beta - alpha = -m1 + 3m2 - 2m3, %)")
    ax.set_ylabel("Advantage of Parity Code M Over Competitor (% / pp)")
    ax.set_xlim(-6.8, 6.8)
    ax.set_ylim(-8.5, 7.6)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="upper left")
    ax.text(
        0.98,
        0.04,
        f"Full-support Z+/Z-: slope +4.25 pp, but P beats M everywhere\n"
        f"(-5.85 pp at Z- to -1.60 pp at Z+; 001 blind-spot penalty).\n"
        f"Parity E/O (alpha_E=0): E = +{eo_e_diff:.2f} pp vs O = {eo_o_diff:.2f} pp",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F6F8FA", "edgecolor": "#CCCCCC"},
    )

    # =========================================================================
    # Panel (B): R011-EXP1 312 B / 320 B 10-Class Error Across Z+, Z-, Equal
    # =========================================================================
    ax = axes[0, 1]
    policies = [
        ("Spatial M\n(312 B)", s1["risks"]["Fixed_M_Spatial"], PALETTE["neutral"]),
        ("Spatial P\nCyclic (312 B)", s1["risks"]["Fixed_P_Spatial_Cyclic"], PALETTE["amber"]),
        ("Spatial PET\nRho67 (312 B)", s1["risks"]["Fixed_PET_Spatial_Rho67"], PALETTE["teal"]),
        ("Adaptive M/P\n(312 B)", s1["Adaptive_3rdMoment_312B"], PALETTE["red_strong"]),
        ("KLT-PET 128\nFixed (312 B)", s1["risks"]["KLT_PET_128"], PALETTE["blue_main"]),
        ("KLT-PET 128\nFixed (320 B)", s1["risks"]["KLT_PET_128_320B"], PALETTE["green_3"]),
    ]
    x_idx = np.arange(len(policies))
    w = 0.25
    err_zp = [p[1]["Z+"]["cls_err"] * 100.0 for p in policies]
    err_zm = [p[1]["Z-"]["cls_err"] * 100.0 for p in policies]
    err_eq = [p[1]["equal"]["cls_err"] * 100.0 for p in policies]

    b1 = ax.bar(x_idx - w, err_zp, width=w, color=PALETTE["blue_secondary"], alpha=0.88, label="State Z+ (beta=3/32 > alpha=1/32)")
    b2 = ax.bar(x_idx, err_zm, width=w, color=PALETTE["teal"], alpha=0.88, label="State Z- (alpha=3/32 > beta=1/32)")
    b3 = ax.bar(x_idx + w, err_eq, width=w, color=PALETTE["red_strong"], alpha=0.90, label="Equal-Prior Mean (0.5 Z+ + 0.5 Z-)")

    for rect in b3:
        h = rect.get_height()
        ax.text(
            rect.get_x() + rect.get_width() / 2.0,
            h + 0.35,
            f"{h:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.7,
            fontweight="bold",
        )

    ax.set_title("(B) R011-EXP1: KLT-PET Compresses 3D Entropy & Dominates Both States", loc="left", pad=8)
    ax.set_ylabel("10-Class 3D Recognition Error Rate (%, Lower Better)")
    ax.set_xticks(x_idx)
    ax.set_xticklabels([p[0] for p in policies], fontsize=8.3)
    ax.set_ylim(26.0, 45.2)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="upper right", fontsize=7.9)
    ax.text(
        0.015,
        0.965,
        "Clean 64-pt eval acc: 88.0%\n"
        "Fixed KLT-PET 128 beats Adaptive\n"
        "by +2.34 pp (LCB98.75 = -3.57 pp)\n"
        "& Chamfer +6.11% better",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.8,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#F6F8FA", "edgecolor": "#CCCCCC"},
    )

    # =========================================================================
    # Panel (C): R011-EXP2 Phase I Exact Bayes MI Collapse & MMSE Degradation
    # =========================================================================
    ax = axes[1, 0]
    deltas = np.array([row["delta"] for row in t2["sweep"]])
    r33 = np.array([row["q33"]["risk"] * 100.0 for row in t2["sweep"]])
    r34 = np.array([row["q34"]["risk"] * 100.0 for row in t2["sweep"]])
    r_nest = np.array([row["nested"]["risk"] * 100.0 for row in t2["sweep"]])

    mmse_deg_pct = np.array([(row["q34"]["mmse"] / row["q33"]["mmse"] - 1.0) * 100.0 for row in t2["sweep"]])

    ax.axvspan(0.0, 1.0 / 12.0, color=PALETTE["red_2"], alpha=0.24, label="Exact MI=0 Dead Zone (0 < delta <= 1/12)")
    ax.axvline(1.0 / 12.0, color=PALETTE["red_strong"], lw=1.2, linestyle="--")
    ax.plot(
        deltas,
        r34,
        "-o",
        color=PALETTE["red_strong"],
        lw=2.2,
        ms=3.6,
        label="Unilat Non-Nested (3,4) [X2 MSE -43.75%]",
    )
    ax.plot(
        deltas,
        r_nest,
        "-",
        color=PALETTE["green_3"],
        lw=2.4,
        label="Nested Boundary-Preserving (3,4) [X2 MSE -25.00%]",
    )
    ax.plot(
        deltas[::2],
        r33[::2],
        "s",
        color=PALETTE["blue_main"],
        mfc="none",
        mew=1.5,
        ms=5.2,
        label="Symmetric (3,3) [32 B, Coincides w/ Nested R*]",
    )

    ax.set_title("(C) R011-EXP2 Phase I: Exact Bayes Identifiability Collapse Theorem", loc="left", pad=8)
    ax.set_xlabel("Micro-Differential Magnitude delta (Threshold Gap = 1/12 = 0.0833)")
    ax.set_ylabel("Exact Bayes Error Rate R*(delta) (%, Lower Better)")
    ax.set_xlim(0.0, 0.203)
    ax.set_ylim(27.5, 53.5)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="lower left", fontsize=7.6, bbox_to_anchor=(0.005, 0.01))
    idx_005 = int(np.argmin(np.abs(deltas - 0.05)))
    ax.text(
        0.98,
        0.96,
        f"For all 0 < delta <= 1/12:\n"
        f"I(H; Q3(X1), Q4(X2)) = 0 bits exact (R*_34 = 50.0%)\n"
        f"At delta=0.05: D*_34 exceeds D*_33 by +{mmse_deg_pct[idx_005]:.2f}%",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.9,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F6F8FA", "edgecolor": "#CCCCCC"},
    )

    # =========================================================================
    # Panel (D): R011-EXP2 Real PTBDB 1000 Hz ECG (G=100 Patients, 32 B vs 34 B)
    # =========================================================================
    ax = axes[1, 1]
    lm_means = s2["experiments"]["raw_LloydMax"]["means"]
    rx = "Rx_TemporalContext_Markov3"
    base = lm_means["Sym_LloydMax_3_3_32B"][rx]

    schemes = [
        ("Unilat LM\n(3,4) 34 B", lm_means["Unilat_NonNested_LloydMax_3_4_34B"][rx]),
        ("Nested LM\n(3,4) 34 B", lm_means["Nested_BoundaryPreserving_3_4_34B"][rx]),
        ("JointOpt BER\n(3,4) 34 B", lm_means["JointTaskOpt_NonUniform_3_4_34B_BER"][rx]),
        ("Fixed-Pos Aux\n(3,3+2B) 34 B", lm_means["AuxBoundaryRefine_3_3_Plus2B_34B"][rx]),
    ]

    rel_node2 = [(sc[1]["node2_mse_mv2"] / base["node2_mse_mv2"] - 1.0) * 100.0 for sc in schemes]
    rel_diff_mse = [(sc[1]["diff_mse_mv2"] / base["diff_mse_mv2"] - 1.0) * 100.0 for sc in schemes]
    ber_q50_pp = [(sc[1]["microdiff_ber"] - base["microdiff_ber"]) * 100.0 for sc in schemes]
    ber_q75_pp = [(sc[1]["ber_q75"] - base["ber_q75"]) * 100.0 for sc in schemes]

    xg = np.arange(len(schemes))
    bw = 0.19
    ax.axhline(0.0, color="#444444", lw=1.1)
    c1 = ax.bar(xg - 1.5 * bw, rel_node2, width=bw, color=PALETTE["blue_main"], label="Lead II Single-Ch MSE (%)")
    c2 = ax.bar(xg - 0.5 * bw, rel_diff_mse, width=bw, color=PALETTE["teal"], label="Global Diff D_ref MSE (%)")
    c3 = ax.bar(xg + 0.5 * bw, ber_q50_pp, width=bw, color=PALETTE["amber"], label="BER @ d0=0.318 mV (pp)")
    c4 = ax.bar(xg + 1.5 * bw, ber_q75_pp, width=bw, color=PALETTE["red_strong"], label="BER @ q75=0.737 mV (pp)")

    for bars in (c1, c2, c3, c4):
        for rect in bars:
            val = rect.get_height()
            y_pos = val + 0.7 if val >= 0 else val - 0.9
            va = "bottom" if val >= 0 else "top"
            ax.text(
                rect.get_x() + rect.get_width() / 2.0,
                y_pos,
                f"{val:+.1f}",
                ha="center",
                va=va,
                fontsize=7.2,
                fontweight="bold",
            )

    ax.set_title("(D) R011-EXP2 Phase II: PTBDB 1000 Hz ECG (G=100, Markov-3)", loc="left", pad=8)
    ax.set_ylabel("Change vs 32 B Symmetric (3,3) (< 0 Better, > 0 Worse)")
    ax.set_xticks(xg)
    ax.set_xticklabels([sc[0] for sc in schemes], fontsize=8.4)
    ax.set_ylim(-43.0, 29.5)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="upper right", ncol=2, fontsize=7.6, columnspacing=0.9)
    ax.text(
        0.46,
        0.035,
        "Heavy-tailed R-waves fork global L2 diff MSE (-16.4%)\n"
        "from boundary BER (+2.4 pp @ d0; +13.8 pp @ q75,\n"
        "100% recovered by Nested 3,4)",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=7.7,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#F6F8FA", "edgecolor": "#CCCCCC"},
    )

    png_path = out_dir / "fig_r011_diagnostic.png"
    pdf_path = out_dir / "fig_r011_diagnostic.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"Saved {png_path} ({png_path.stat().st_size} B) and {pdf_path} ({pdf_path.stat().st_size} B)")


if __name__ == "__main__":
    main()
