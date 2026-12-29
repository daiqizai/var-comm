#!/usr/bin/env python3
"""Presentation-only 4-panel diagnostic figure generator for Round 13 (Cycle 4 Round 1).

Strictly read-only consumer of locked Round 13 `summary_dev.json` files; follows `scientific-figure-making`
(`PALETTE`, top/right spines off, frameless legends, PDF + 300 DPI PNG) and aligns every plotted bar and
uncertainty interval directly with the exact pre-registered statistical unit and `19,999`-iteration cluster
bootstrap `[1.25%, 98.75%]` bounds (`PCG64(1306001)`, closing `R11-F16` & `R13-F20`).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = REPO_ROOT / "rounds" / "round13" / "experiments"
REPORT_DIR = REPO_ROOT / "rounds" / "round13" / "reports"

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_2": "#AADCA9",
    "green_3": "#5AA469",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral": "#8C8C8C",
    "neutral_light": "#D9D9D9",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "amber": "#D9822B",
}


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10.2,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.2,
            "axes.linewidth": 1.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.major.width": 1.3,
            "ytick.major.width": 1.3,
            "legend.frameon": False,
            "legend.fontsize": 8.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def main() -> None:
    apply_style()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    s1 = json.loads((EXP_DIR / "EXP-R13-01" / "summary_dev.json").read_text(encoding="utf-8"))
    s2 = json.loads((EXP_DIR / "EXP-R13-02" / "summary_dev.json").read_text(encoding="utf-8"))
    e1 = s1["evaluation"]
    e2 = s2["evaluation"]

    fig, axes = plt.subplots(2, 2, figsize=(15.8, 10.4))
    plt.subplots_adjust(hspace=0.42, wspace=0.28)

    # ---------------- Panel A: Exact 65,536 Boolean Theorem & Joint-Recoding Boundary ----------------
    ax = axes[0, 0]
    frust = e1["analytic_controls"]["frustrated_v4_135deg"]
    unfrust = e1["analytic_controls"]["unfrustrated_v4_45deg"]

    labels_a = [
        "Frustrated (135°)\nBest Static (65,536)",
        "Frustrated (135°)\nMode-Aware (W0/W1)",
        "Frustrated (135°)\nJoint Recode VQ8",
        "Unfrustrated (45°)\nStatic == Mode-Aware",
    ]
    mse_a = [
        float(frust["d_static_star"]),
        float(frust["d_aware_star"]),
        float(frust["explicit_joint_recode_vq8_mse"]),
        float(unfrust["d_static_star"]),
    ]
    colors_a = [PALETTE["red_strong"], PALETTE["blue_main"], PALETTE["green_3"], PALETTE["teal"]]
    x_a = np.arange(len(labels_a), dtype=np.float64)
    bars_a = ax.bar(x_a, mse_a, width=0.56, color=colors_a, alpha=0.90, edgecolor="#222222", linewidth=0.8)
    for rect, val in zip(bars_a, mse_a):
        ax.text(
            rect.get_x() + rect.get_width() / 2.0,
            val + 0.025,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )
    ax.axhline(1.0, color=PALETTE["red_strong"], ls=":", lw=1.2, label="Exact Static Ceiling $D=1.0000$ ($G^\\star=1$)")
    ax.axhline(
        float(frust["d_aware_star"]),
        color=PALETTE["blue_main"],
        ls="--",
        lw=1.2,
        label="Systematic Aware $D=2-(2+\\sqrt{2})/3 \\approx 0.8619$",
    )
    ax.axhline(
        float(frust["explicit_joint_recode_vq8_mse"]),
        color=PALETTE["green_3"],
        ls="-.",
        lw=1.2,
        label="Non-Systematic Joint VQ8 $D=2-\\sqrt{2} \\approx 0.5858$",
    )
    ax.set_xticks(x_a)
    ax.set_xticklabels(labels_a, fontsize=8.5)
    ax.set_ylim(0.0, 1.34)
    ax.set_ylabel("Exact Endpoint MSE Distortion $D$ ($D_0 = 2.0$)")
    ax.set_title("A. Exact 65,536-Function Theorem & Interface Boundary", pad=8)
    ax.legend(loc="upper right", fontsize=8.1)

    # ---------------- Panel B: Normalized MSE Ladder (D / D_0) Across Speech & Road Signs ----------------
    ax = axes[0, 1]
    r1 = e1["risks_mse"]
    r2 = e2["risks_mse"]
    d0_1 = float(r1["D_0_no_repair"])
    d0_2 = float(r2["D_0_no_repair"])

    schemes_b = [
        ("Best\nCoord", float(r1["D_best_coord"]) / d0_1, float(r2["D_best_coord"]) / d0_2),
        ("Mode\nShuffled", float(r1["D_mode_shuffled"]) / d0_1, float(r2["D_mode_shuffled"]) / d0_2),
        ("Parity-15\nLinear", float(r1["D_best_parity_15"]) / d0_1, float(r2["D_best_parity_15"]) / d0_2),
        ("Static 65k\n(Fixed Ord.)", float(r1["D_static_bool_fixed_order"]) / d0_1, float(r2["D_static_bool_fixed_order"]) / d0_2),
        ("Static+Perm\n(63/64 Comp.)", float(r1["D_S_compensated_63_64"]) / d0_1, float(r2["D_S_compensated_63_64"]) / d0_2),
        ("Mode-Aware\nSystematic", float(r1["D_A_mode_aware"]) / d0_1, float(r2["D_A_mode_aware"]) / d0_2),
        ("Joint VQ8\n(Non-Syst.)", float(r1["D_joint_recode_nonsystematic_vq8"]) / d0_1, float(r2["D_joint_recode_nonsystematic_vq8"]) / d0_2),
    ]
    x_b = np.arange(len(schemes_b), dtype=np.float64)
    w_b = 0.36
    v1_b = [it[1] for it in schemes_b]
    v2_b = [it[2] for it in schemes_b]
    b1 = ax.bar(x_b - w_b / 2, v1_b, width=w_b, color=PALETTE["blue_main"], alpha=0.90, edgecolor="#222222", linewidth=0.7, label="EXP-R13-01 Speech (N=472 Speakers)")
    b2 = ax.bar(x_b + w_b / 2, v2_b, width=w_b, color=PALETTE["amber"], alpha=0.88, edgecolor="#222222", linewidth=0.7, label="EXP-R13-02 GTSRB (N=261 TrackIDs)")
    for rect, val in zip(b1, v1_b):
        ax.text(rect.get_x() + rect.get_width() / 2.0, val + 0.015, f"{val:.2f}", ha="center", va="bottom", fontsize=7.5, color=PALETTE["blue_main"], fontweight="bold")
    for rect, val in zip(b2, v2_b):
        ax.text(rect.get_x() + rect.get_width() / 2.0, val + 0.015, f"{val:.2f}", ha="center", va="bottom", fontsize=7.5, color="#8A4B08", fontweight="bold")
    ax.set_xticks(x_b)
    ax.set_xticklabels([it[0] for it in schemes_b], fontsize=8.3)
    ax.set_ylim(0.0, 0.92)
    ax.set_ylabel("Normalized Endpoint MSE ($D / D_0$, Unit-Equal)")
    ax.set_title("B. Real 4-Step Neural Flow Risk Ladder (Interleaving & VQ8)", pad=8)
    ax.legend(loc="upper right", fontsize=8.3)

    # ---------------- Panel C: Pre-Registered Hypotheses H1 (Fixed vs Perm24), H2, H3 (98.75% LCB) ----------------
    ax = axes[1, 0]
    c1 = e1["confirmatory_hypotheses_bonferroni_0p0125"]
    c2 = e2["confirmatory_hypotheses_bonferroni_0p0125"]

    items_c = [
        ("SC4 H1\n(Fixed Ord.)", c1["H1_diagnostic_fixed_slot_order_only"], PALETTE["blue_secondary"]),
        ("SC4 H1\n(All Perm24)", c1["H1_net_gain_vs_all_static_and_perm24"], PALETTE["blue_main"]),
        ("SC4 H2\n(Shuffled)", c1["H2_mode_shuffled_vs_aware"], PALETTE["teal"]),
        ("SC4 H3\n(L_cert/D0)", c1["H3_certified_ring_loss_ratio"], PALETTE["red_strong"]),
        ("GTSRB H1\n(All Perm24)", c2["H1_net_gain_vs_all_static_and_perm24"], PALETTE["amber"]),
        ("GTSRB H2\n(Shuffled)", c2["H2_mode_shuffled_vs_aware"], PALETTE["violet"]),
        ("GTSRB H3\n(L_cert/D0)", c2["H3_certified_ring_loss_ratio"], PALETTE["red_strong"]),
    ]
    x_c = np.arange(len(items_c), dtype=np.float64)
    obs_c = [100.0 * float(it[1]["observed"]) for it in items_c]
    lcb_c = [100.0 * float(it[1]["lcb_9875_conservative"]) for it in items_c]
    yerr_lo = [max(0.0, ob - lc) for ob, lc in zip(obs_c, lcb_c)]
    yerr_hi = [0.0 for _ in items_c]  # One-sided 98.75% conservative LCB explicitly plotted downward!

    for idx, (lbl, dct, clr) in enumerate(items_c):
        ax.bar(idx, obs_c[idx], width=0.54, color=clr, alpha=0.85, edgecolor="#222222", linewidth=0.8)
        ax.errorbar(
            [idx],
            [obs_c[idx]],
            yerr=[[yerr_lo[idx]], [yerr_hi[idx]]],
            fmt="none",
            ecolor="#111111",
            elinewidth=1.8,
            capsize=4.5,
        )
        y_txt = max(obs_c[idx], 1.15) + 0.55
        ax.text(idx, y_txt, f"{obs_c[idx]:+.2f}%\n(LCB {lcb_c[idx]:+.2f}%)", ha="center", va="bottom", fontsize=7.2, fontweight="bold")

    ax.axhline(1.0, color=PALETTE["blue_main"], ls="--", lw=1.3, label="H1 / H2 SESOI (+1.00% of $D_0$, $\\alpha=1/80$)")
    ax.axhline(0.5, color=PALETTE["red_strong"], ls=":", lw=1.3, label="H3 Ring Certificate SESOI (+0.50% of $D_0$)")
    ax.axhline(0.0, color=PALETTE["neutral"], ls="-", lw=1.0)
    ax.set_xticks(x_c)
    ax.set_xticklabels([it[0] for it in items_c], fontsize=8.2)
    ax.set_ylim(-3.8, 17.6)
    ax.set_ylabel("Normalized Effect (% of $D_0$, Downward Bar = 98.75% LCB)")
    ax.set_title("C. Interleaving Absorbs 71.7% of SC4 H1; Ring Certificate Collapses", pad=8)
    ax.legend(loc="upper right", fontsize=8.1)

    # ---------------- Panel D: Stage 5 Forensic Anatomy of Ring Certificate Collapse ----------------
    ax = axes[1, 1]
    stages_d = [
        "Unit Sign-Frust.\n$I_{\\mathrm{sign}}$ (%)",
        "Unit Strong-Frust.\n$I_{\\mathrm{strong}}$ (%)",
        "Neg-Sign Loops\n(of 128, %)",
        "Loops w/ $\\min \\omega_F > 0$\n(of 128, %)",
        "Certified Loops\n$L_{\\mathrm{cert}} > 0$ (%)",
    ]
    # Exact Stage 5 audited counts (Section 6.3 & 11.2):
    # SC4: I_sign=16.4018%, I_strong=0%, neg_loops=44/128=34.375%, pos_min_omega=0/128=0%, L_cert>0=0%
    # GTSRB: I_sign=27.5862%, I_strong=0%, neg_loops=66/128=51.5625%, pos_min_omega=2/128=1.5625%, L_cert>0=0%
    sc_d = [100.0 * float(e1["frustration_rates"]["i_sign_unit_mean"]), 0.0, 100.0 * 44.0 / 128.0, 0.0, 0.0]
    gt_d = [100.0 * float(e2["frustration_rates"]["i_sign_unit_mean"]), 0.0, 100.0 * 66.0 / 128.0, 100.0 * 2.0 / 128.0, 0.0]

    x_d = np.arange(len(stages_d), dtype=np.float64)
    w_d = 0.36
    bd1 = ax.bar(x_d - w_d / 2, sc_d, width=w_d, color=PALETTE["blue_main"], alpha=0.90, edgecolor="#222222", linewidth=0.7, label="EXP-R13-01 Speech (128 Loops)")
    bd2 = ax.bar(x_d + w_d / 2, gt_d, width=w_d, color=PALETTE["amber"], alpha=0.88, edgecolor="#222222", linewidth=0.7, label="EXP-R13-02 GTSRB (128 Loops)")
    for rect, val in zip(bd1, sc_d):
        ax.text(rect.get_x() + rect.get_width() / 2.0, val + 1.1, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.0, color=PALETTE["blue_main"], fontweight="bold")
    for rect, val in zip(bd2, gt_d):
        ax.text(rect.get_x() + rect.get_width() / 2.0, val + 1.1, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.0, color="#8A4B08", fontweight="bold")

    ax.text(
        2.52,
        22.0,
        "Stage 5 Audited Collapse Causes:\n"
        "1. Norm anisotropy ($\\|v_4\\|/\\|v_2\\|=11.6\\% \\Rightarrow I_{\\mathrm{strong}}=0$)\n"
        "2. Corner ODE nonlinearity ($c=7,e=41 \\Rightarrow \\omega_F=0$)\n"
        "3. Mass shift & $(D_A - D_{\\mathrm{free}}) = 1663\\times L_{\\mathrm{ring}}$",
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F7F9FC", "edgecolor": PALETTE["neutral_light"]},
    )
    ax.set_xticks(x_d)
    ax.set_xticklabels(stages_d, fontsize=8.0)
    ax.set_ylim(0.0, 64.0)
    ax.set_ylabel("Percentage of Units or Primary-Cycle Loops (%)")
    ax.set_title("D. Why Local Sign Frustration ($I_{\\mathrm{sign}}>0$) Fails to Certify Gain", pad=8)
    ax.legend(loc="upper right", fontsize=8.3)

    pdf_path = REPORT_DIR / "fig_r13_diagnostic_mechanism.pdf"
    png_path = REPORT_DIR / "fig_r13_diagnostic_mechanism.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("SAVED_R13_DIAGNOSTIC_FIGURE_OK", pdf_path.name, png_path.name)


if __name__ == "__main__":
    main()
