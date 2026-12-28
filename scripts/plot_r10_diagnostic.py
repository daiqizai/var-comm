#!/usr/bin/env python3
"""Publication-grade 4-panel diagnostic figure for Round 10 (Cycle 3 Round 2):
- Panel (a): EXP-R10-01 Whitened 8-State Hamming Distortion vs Joint TV Realism (sc_u3 & power235_u3 val).
- Panel (b): EXP-R10-01 Raw 3D Continuous Energy Innovation MSE Across D1..D7 & Martingale 5% LCB.
- Panel (c): EXP-R10-02 Commercial Invoice (UCI Online Retail #352) Cal Clopper-Pearson UCB & Val Empirical FWER (F1..F7).
- Panel (d): EXP-R10-02 Paired FWER Reduction of F7 Over All Baselines (F1..F5) & Companion Spoken Tri-Bit (ISOLET #54).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
R10_01_SUM = REPO_ROOT / "rounds/round10/experiments/exp_r10_01_channel_noise_generative_kernel/summary_dev.json"
R10_02_SUM = REPO_ROOT / "rounds/round10/experiments/exp_r10_02_fwer_selective_field_display/summary_dev.json"
OUT_BASE = REPO_ROOT / "rounds/round10/reports/fig_r10_diagnostic_mechanism"

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_3": "#56B870",
    "red_strong": "#B64342",
    "red_2": "#E07A75",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "neutral": "#A9A9A9",
}


def apply_house_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.linewidth": 1.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "legend.fontsize": 9.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def main() -> None:
    apply_house_style()
    s1 = json.loads(R10_01_SUM.read_text(encoding="utf-8"))
    s2 = json.loads(R10_02_SUM.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.6))
    fig.subplots_adjust(hspace=0.36, wspace=0.26)

    # Panel (a): EXP-R10-01 Hamming distortion (sc_u3 val vs power235_u3 val) across D1, D2, D5, D6, D7 + Converse LCB
    ax_a = axes[0, 0]
    m_keys_a = [
        ("D1_Direct_BSC_Generative_Kernel", "D1 Direct\nBSC Kernel"),
        ("D2_Digital_1Bit_Hamming_PosteriorSampling", "D2 Digital\n1-bit PS"),
        ("D5_Raw3D_Global2Means_PosteriorResampling", "D5 Raw3D\n2-Means PS"),
        ("D7_Static_NoCSI_ContentProtection_Baseline", "D7 Static\nNo-CSI"),
        ("D6_Independent_Prior_Regeneration_0Bit", "D6 Prior\n0-bit"),
    ]
    sc_m = s1["sc_u3_val_primary"]["methods"]
    pw_m = s1["power235_u3_val_companion"]["methods"]
    x_a = np.arange(len(m_keys_a))
    w = 0.36
    sc_ham = [sc_m[k]["hamming_distortion"] * 100.0 for k, _ in m_keys_a]
    pw_ham = [pw_m[k]["hamming_distortion"] * 100.0 for k, _ in m_keys_a]

    b1 = ax_a.bar(x_a - w / 2, sc_ham, width=w, color=PALETTE["blue_main"], label="Speech Commands Val (N=855)")
    b2 = ax_a.bar(x_a + w / 2, pw_ham, width=w, color=PALETTE["teal"], label="UCI Power #235 Val (N=1,798)")
    conv_lcb = (
        s1["sc_u3_val_primary"]["distribution_and_generalized_converse_certificate"][
            "generalized_converse_d_index_lcb975"
        ]
        * 100.0
    )
    ax_a.axhline(
        conv_lcb,
        color=PALETTE["red_strong"],
        linestyle="--",
        linewidth=1.6,
        label=f"Digital Converse 97.5% LCB ({conv_lcb:.1f}%)",
    )
    for bars in (b1, b2):
        for rect in bars:
            h = rect.get_height()
            ax_a.text(
                rect.get_x() + rect.get_width() / 2.0,
                h + 0.6,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
            )
    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels([lbl for _, lbl in m_keys_a])
    ax_a.set_ylabel("Whitened 3-Bit Hamming Error (%)")
    ax_a.set_ylim(0.0, max(max(sc_ham), max(pw_ham)) * 1.32)
    ax_a.set_title("(a) EXP-R10-01: Measure-Preserving Kernel vs Digital Converse")
    ax_a.legend(loc="upper left")

    # Panel (b): EXP-R10-01 Raw 3D Continuous MSE vs Joint 8-State TV trade-off (sc_u3 val, D1..D7)
    ax_b = axes[0, 1]
    all_d = [
        ("D1_Direct_BSC_Generative_Kernel", "D1 Direct BSC", PALETTE["blue_main"], "o"),
        ("D2_Digital_1Bit_Hamming_PosteriorSampling", "D2 1-bit Hamming PS", PALETTE["red_strong"], "s"),
        ("D5_Raw3D_Global2Means_PosteriorResampling", "D5 Raw3D 2-Means PS", PALETTE["violet"], "^"),
        ("D3_Digital_1Bit_Deterministic_CondMean", "D3 1-bit Det. Mean", PALETTE["neutral"], "D"),
        ("D4_Raw3D_Global2Means_Deterministic", "D4 Raw3D Det. 2-Means", "#666666", "v"),
        ("D7_Static_NoCSI_ContentProtection_Baseline", "D7 Static No-CSI", PALETTE["teal"], "P"),
        ("D6_Independent_Prior_Regeneration_0Bit", "D6 0-bit Prior", PALETTE["red_2"], "X"),
    ]
    ax_b.axvspan(0.0, 0.10, color=PALETTE["green_3"], alpha=0.14, label="Certified Joint TV <= 0.10 Zone")
    ax_b.axvline(0.10, color=PALETTE["green_3"], linestyle="--", linewidth=1.5)
    label_offsets_b = {
        "D1_Direct_BSC_Generative_Kernel": (0.055, -0.048),
        "D2_Digital_1Bit_Hamming_PosteriorSampling": (0.032, 0.015),
        "D5_Raw3D_Global2Means_PosteriorResampling": (0.055, 0.025),
        "D3_Digital_1Bit_Deterministic_CondMean": (-0.060, 0.032),
        "D4_Raw3D_Global2Means_Deterministic": (-0.075, 0.026),
        "D7_Static_NoCSI_ContentProtection_Baseline": (0.055, -0.092),
        "D6_Independent_Prior_Regeneration_0Bit": (0.028, -0.010),
    }
    for k, lbl, col, mk in all_d:
        tv = sc_m[k]["joint_8state_tv_empirical"]
        mse = sc_m[k]["raw3d_mse_per_dim"]
        ax_b.scatter([tv], [mse], color=col, marker=mk, s=95, zorder=4, label=lbl)
        dx, dy = label_offsets_b[k]
        ax_b.annotate(
            lbl.split()[0],
            (tv, mse),
            xytext=(tv + dx, mse + dy),
            fontsize=8.8,
            fontweight="bold" if k.startswith("D1") else "normal",
            color=col,
            arrowprops={"arrowstyle": "-", "color": col, "lw": 0.8, "alpha": 0.65} if abs(dx) >= 0.05 else None,
        )
    tv_ucb_d1 = s1["sc_u3_val_primary"]["distribution_and_generalized_converse_certificate"][
        "d1_joint_tv_simultaneous_ucb975"
    ]
    d1_mse = sc_m["D1_Direct_BSC_Generative_Kernel"]["raw3d_mse_per_dim"]
    ax_b.plot(
        [sc_m["D1_Direct_BSC_Generative_Kernel"]["joint_8state_tv_empirical"], tv_ucb_d1],
        [d1_mse, d1_mse],
        color=PALETTE["blue_main"],
        linewidth=2.0,
    )
    ax_b.set_xlabel("Joint 8-State Total Variation Distance TV(P, Q)")
    ax_b.set_ylabel("Raw 3D Innovation MSE (per dim)")
    all_mse = [sc_m[k]["raw3d_mse_per_dim"] for k, _, _, _ in all_d]
    ax_b.set_xlim(-0.02, 0.88)
    ax_b.set_ylim(min(all_mse) * 0.72, max(all_mse) * 1.30)
    ax_b.set_title("(b) EXP-R10-01: Continuous 3D Distortion-Perception Frontier")
    ax_b.legend(loc="upper right", fontsize=8.2, ncol=1)

    # Panel (c): EXP-R10-02 Retail #352 Cal Clopper-Pearson UCB vs Val Empirical FWER across F1..F7
    ax_c = axes[1, 0]
    f_keys = [
        ("F1_Global_Marginal_Top2", "F1 Global\nMarg."),
        ("F2_Template_Conditional_Marginal_Top2", "F2 Tpl.\nMarg."),
        ("F3_Sample_Calibrated_Marginal_Top2", "F3 Sample\nCal. Marg."),
        ("F4_Sample_Conditional_Independence_Top2", "F4 Cond.\nIndep."),
        ("F5_Best_Fixed_Field_Pair", "F5 Fixed\nPair"),
        ("F6_Template_Joint_Error_Lookup_Table", "F6 Tpl.\nJoint Tab."),
        ("F7_Joint_Error_Logistic_Regression", "F7 Joint\nLogReg"),
    ]
    cal_p = s2["retail352_cal_certification"]["policies"]
    val_p = s2["retail352_val_primary"]["policies"]
    x_c = np.arange(len(f_keys))
    val_fwer = [val_p[k]["empirical_fwer"] * 100.0 for k, _ in f_keys]
    cal_ucb = [cal_p[k]["clopper_pearson_ucb_bonferroni_7policies"] * 100.0 for k, _ in f_keys]

    b_val = ax_c.bar(x_c - w / 2, val_fwer, width=w, color=PALETTE["blue_secondary"], label="Val Empirical FWER (N=1,388)")
    b_ucb = ax_c.bar(x_c + w / 2, cal_ucb, width=w, color=PALETTE["red_2"], label="Cal Bonferroni CP UCB (N=694)")
    ax_c.axhline(12.0, color=PALETTE["red_strong"], linestyle="--", linewidth=1.6, label="12.0% FWER Certification Cap")
    for rect in b_val:
        h = rect.get_height()
        ax_c.text(rect.get_x() + rect.get_width() / 2.0, h + 0.35, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8)
    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels([lbl for _, lbl in f_keys])
    ax_c.set_ylabel("2-Field Display FWER (%)")
    ax_c.set_ylim(0.0, max(max(val_fwer), max(cal_ucb), 13.0) * 1.30)
    ax_c.set_title("(c) EXP-R10-02: Commercial Invoice FWER & CP Certification")
    ax_c.legend(loc="upper right", fontsize=8.8)

    # Panel (d): EXP-R10-02 Paired FWER Gain of F7 vs F1..F5 (with 95% CI & Simultaneous Trinomial LCB) + ISOLET
    ax_d = axes[1, 1]
    base_keys = [
        ("F1_Global_Marginal_Top2", "vs F1\nGlobal"),
        ("F2_Template_Conditional_Marginal_Top2", "vs F2\nTpl.Marg"),
        ("F3_Sample_Calibrated_Marginal_Top2", "vs F3\nCal.Marg"),
        ("F4_Sample_Conditional_Independence_Top2", "vs F4\nCond.Ind"),
        ("F5_Best_Fixed_Field_Pair", "vs F5\nFixedPair"),
    ]
    comp = s2["retail352_val_primary"]["f7_vs_baselines"]
    iso_comp = s2["isolet54_val_companion"]["f7_vs_baselines"]
    x_d = np.arange(len(base_keys))
    gains = [comp[k]["paired_fwer_reduction_pp"] for k, _ in base_keys]
    sim_lcbs = [comp[k]["trinomial_simultaneous_5baseline_lcb_0005"] * 100.0 for k, _ in base_keys]
    iso_gains = [iso_comp[k]["paired_fwer_reduction_pp"] for k, _ in base_keys]

    b_ret = ax_d.bar(x_d - w / 2, gains, width=w, color=PALETTE["blue_main"], label="Retail #352 Val Paired Gain (pp)")
    ax_d.bar(x_d + w / 2, iso_gains, width=w, color=PALETTE["violet"], alpha=0.85, label="ISOLET #54 Val Companion (pp)")
    ax_d.scatter(
        x_d - w / 2,
        sim_lcbs,
        color=PALETTE["red_strong"],
        marker="_",
        s=180,
        linewidths=2.4,
        zorder=5,
        label="Trinomial Simultaneous LCB",
    )
    ax_d.axhline(1.0, color=PALETTE["red_strong"], linestyle="--", linewidth=1.5, label="+1.00 pp Pre-Locked MESI")
    ax_d.axhline(0.0, color="#444444", linewidth=1.0)
    for rect in b_ret:
        h = rect.get_height()
        va = "bottom"
        off = 0.25 if h >= 0 else 0.18
        y_pos = h + off if h >= 0 else 0.18
        ax_d.text(rect.get_x() + rect.get_width() / 2.0, y_pos, f"{h:+.2f}", ha="center", va=va, fontsize=8.0)

    all_y_d = gains + sim_lcbs + iso_gains + [1.5, -0.5]
    ymin_d = min(all_y_d)
    ymax_d = max(all_y_d)
    span_d = max(2.0, ymax_d - ymin_d)
    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels([lbl for _, lbl in base_keys])
    ax_d.set_ylabel("Paired FWER Reduction by F7 (pp)")
    ax_d.set_ylim(ymin_d - 0.20 * span_d, ymax_d + 0.36 * span_d)
    ax_d.set_title("(d) EXP-R10-02: Co-Occurrence Gain vs Calibrated Marginals")
    ax_d.legend(loc="upper right", fontsize=8.5, ncol=2)

    OUT_BASE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{OUT_BASE}.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(f"{OUT_BASE}.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"SAVED_DIAGNOSTIC_FIGURE: {OUT_BASE}.pdf and {OUT_BASE}.png")


if __name__ == "__main__":
    main()
