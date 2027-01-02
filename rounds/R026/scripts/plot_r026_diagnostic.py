#!/usr/bin/env python3
"""Publication-grade 4-panel diagnostic figure for Round R026 (`plot_r026_diagnostic.py`).

Zero hardcoded result numbers: every plotted bar, curve, CI, and annotation is loaded dynamically
from `rounds/R026/exp1_source_ambiguity_and_prior_conflict/results/dev_summary.json` and
`rounds/R026/exp2_selective_risk_and_split_conformal/results/dev_summary.json`.
Exports deterministic 300 DPI PNG + vector PDF (`metadata={"CreationDate": None}`).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROUND_DIR = Path(__file__).resolve().parents[1]
FIG_DIR = ROUND_DIR / "figures"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.8,
    "axes.titlesize": 10.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.8,
    "axes.linewidth": 1.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLUE_DARK = "#0F4D92"
C_BLUE_MID = "#3775BA"
C_GREEN_DARK = "#2B7A4B"
C_GREEN_LIGHT = "#8BCF8B"
C_RED_DARK = "#B64342"
C_RED_LIGHT = "#E9A6A1"
C_GOLD = "#C88A00"
C_ORANGE = "#D97224"
C_GRAY_DARK = "#4D4D4D"
C_GRAY_LIGHT = "#CFCECE"


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    exp1 = json.loads((ROUND_DIR / "exp1_source_ambiguity_and_prior_conflict" / "results" / "dev_summary.json").read_text(encoding="utf-8"))
    exp2 = json.loads((ROUND_DIR / "exp2_selective_risk_and_split_conformal" / "results" / "dev_summary.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(17.6, 11.4))
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    # -----------------------------------------------------------------------
    # Panel (a): EXP1 Natural Camera (d=0) 10-Arm Exact B=E=24.0 Comparison (DS-060 & DS-057)
    # -----------------------------------------------------------------------
    t60 = exp1["ds060_cordv2"]["natural_camera_10arms_marginal_prior_table"]
    t57 = exp1["ds057_svhn"]["natural_camera_10arms_marginal_prior_table"]
    arms_a = [
        ("R0_Mismatched_3RS_24p0", "R0\nMis3RS"),
        ("R1_Mismatched_2RS_Vis_16p8", "R1\nMis16+8"),
        ("R2_DirectRandomCode_24p0", "R2\nDirRnd"),
        ("R3_PureVisual_0p24", "R3\nVis24"),
        ("A1a_Marginalized_3RS_24p0", "A1a\nMrg3RS"),
        ("A1b_Marginalized_2RS_Vis_16p8", "A1b\nMrg16+8"),
        ("A2_InferCom_ConfBypass_24", "A2\nInfCom"),
        ("A3_SoftSyndrome_Expectation_16p8", "A3\nSoftSyn"),
        ("A4_BilledModeSwitch_2H_24", "A4\n2H-Mode"),
        ("P1_Top2SoftQuotient_LocalVis_24", "P1\nTop2+Loc"),
    ]
    xa = np.arange(len(arms_a))
    wa = 0.25
    em60_all = [float(t60[k]["overall_em_pct"]) for k, _ in arms_a]
    em60_cnf = [float(t60[k]["conflict_em_pct"]) for k, _ in arms_a]
    em57_all = [float(t57[k]["overall_em_pct"]) for k, _ in arms_a]

    ax_a.bar(xa - wa, em60_all, width=wa, color=C_BLUE_DARK, edgecolor="black", linewidth=0.85, label="DS-060 (CORD-v2, 99.9k) Overall EM")
    ax_a.bar(xa, em60_cnf, width=wa, color=C_RED_DARK, edgecolor="black", linewidth=0.85, hatch="//", alpha=0.90, label="DS-060 Tax/Non-Round Conflict EM")
    ax_a.bar(xa + wa, em57_all, width=wa, color=C_GREEN_DARK, edgecolor="black", linewidth=0.85, alpha=0.90, label="DS-057 (SVHN, 11.1k) Overall EM")

    ass60 = str(exp1["ds060_cordv2"]["locked_primary_stage3_assassin"])
    h1a_60 = exp1["ds060_cordv2"]["hypothesis_tests"]["H1a"]["conflict_gain_vs_locked_assassin"]
    src60 = exp1["ds060_cordv2"]["dev_eval_shortcut_and_source_census"]
    ax_a.text(
        0.02, 0.78,
        f"Exact Budget B=E=24.0000 | DS-060 Clean Source Top-1={float(src60['natural_source_recognizer_top1_em_pct']):.1f}% (Top-5={float(src60['natural_source_recognizer_top5_coverage_pct']):.1f}%)\n"
        f"Locked Stage-3 Assassin: {ass60.split('_')[0]} | P1 - {ass60.split('_')[0]} (DS-060 Conflict): {float(h1a_60['delta_P_minus_A']):+.2f} pp "
        f"[{h1a_60['ci95'][0]:+.2f}, {h1a_60['ci95'][1]:+.2f}]\n"
        f"Visual-Free Probes (DS-060): P0={float(src60['P0_marginal_prior_em_pct']):.2f}%, Aspect-P2={float(src60['P2_aspect_ratio_only_em_pct']):.2f}%, Blank={float(src60['neg_ctrl_blank_canvas_em_pct']):.2f}%",
        transform=ax_a.transAxes, fontsize=7.9,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F7F9FC", "edgecolor": "#CCCCCC"},
    )
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([lbl for _, lbl in arms_a], fontsize=8.0)
    ax_a.set_ylabel("Exact-Match Accuracy (%) [5 dB Rayleigh + 6-Sym Burst]")
    ax_a.set_ylim(0.0, max(em60_all + em57_all + em60_cnf) + 22.0)
    ax_a.set_title("(a) EXP1 Natural Camera (d=0) 10-Arm Exact B=E=24.0000 Comparison")
    ax_a.grid(True, axis="y", linestyle=":", alpha=0.35)
    ax_a.legend(loc="upper right", fontsize=7.7)

    # -----------------------------------------------------------------------
    # Panel (b): EXP1 Graded Source Degradation Trajectory & CRR_new / Lock_0.99 Pathology (DS-060)
    # -----------------------------------------------------------------------
    deg60 = exp1["ds060_cordv2"]["controlled_graded_degradation_sweep"]
    d_order = [
        ("nat_d0", "Nat\n(d=0)"),
        ("occ_0p10", "Occ\n0.10"),
        ("occ_0p20", "Occ\n0.20"),
        ("occ_0p30", "Occ\n0.30"),
        ("blur_0p05", "Blur\n0.05"),
        ("blur_0p10", "Blur\n0.10"),
        ("blur_0p20", "Blur\n0.20"),
        ("mixed_occ0p20_blur0p08", "Mixed\n0.20+0.08"),
    ]
    xb = np.arange(len(d_order))
    series_b = [
        ("R0_Mismatched_3RS_24p0", "R0 3-RS 24+0 (K0)", "#7B4F9D", "--", "p"),
        ("R1_Mismatched_2RS_Vis_16p8", "R1 Mismatched 16+8 (K0)", C_GRAY_DARK, "--", "v"),
        ("A1b_Marginalized_2RS_Vis_16p8", "A1b Marginalized 16+8 (0-bit K2)", C_RED_DARK, "-", "o"),
        ("A2_InferCom_ConfBypass_24", "A2 InferCom Conf-Bypass", C_GOLD, "-.", "s"),
        ("A3_SoftSyndrome_Expectation_16p8", "A3 Soft-Syndrome Exp. 16+8", C_GREEN_DARK, "-", "D"),
        ("P1_Top2SoftQuotient_LocalVis_24", "P1 Top-2 Soft Quotient + LocalVis", C_BLUE_DARK, "-", "^"),
    ]
    all_by = []
    for ak, albl, col, ls, mk in series_b:
        yv = [float(deg60[dk]["arms"][ak]["overall_em_pct"]) for dk, _ in d_order]
        all_by.extend(yv)
        ax_b.plot(xb, yv, color=col, linestyle=ls, marker=mk, linewidth=2.0, markersize=6.0, label=albl)

    src_top1 = [float(deg60[dk]["source_top1_em_pct"]) for dk, _ in d_order]
    ax_b.plot(xb, src_top1, color=C_ORANGE, linestyle=":", marker="x", linewidth=1.7, label="Noiseless Source Top-1 Ceiling")

    lk_r0 = float(t60["R0_Mismatched_3RS_24p0"]["Lock_0p99_given_tx_err_pct"])
    lk_r1 = float(t60["R1_Mismatched_2RS_Vis_16p8"]["Lock_0p99_given_tx_err_pct"])
    lk_a1b = float(t60["A1b_Marginalized_2RS_Vis_16p8"]["Lock_0p99_given_tx_err_pct"])
    lk_p1 = float(t60["P1_Top2SoftQuotient_LocalVis_24"]["Lock_0p99_given_tx_err_pct"])
    cn_r1 = float(t60["R1_Mismatched_2RS_Vis_16p8"]["CRR_new_G500_pct"])
    cn_a1b = float(t60["A1b_Marginalized_2RS_Vis_16p8"]["CRR_new_G500_pct"])
    cn_p1 = float(t60["P1_Top2SoftQuotient_LocalVis_24"]["CRR_new_G500_pct"])
    i_int = exp1["ds060_cordv2"]["hypothesis_tests"]["H1c"]["degradation_x_prior_coupling_I_int"]

    ax_b.text(
        0.02, 0.04,
        f"DS-060 Nat Lock_0.99 | tx_err: R0={lk_r0:.1f}%, R1={lk_r1:.1f}% -> A1b={lk_a1b:.1f}%, P1={lk_p1:.1f}%\n"
        f"DS-060 Nat Receiver New Rounding CRR_new(G500): R1={cn_r1:.2f}%, A1b={cn_a1b:.2f}%, P1={cn_p1:.2f}%\n"
        f"2x2 Degradation x Prior Coupling I_int = {float(i_int['point_pp']):+.2f} pp (95% CI [{i_int['ci95_pp'][0]:+.2f}, {i_int['ci95_pp'][1]:+.2f}])",
        transform=ax_b.transAxes, fontsize=7.9,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FFFDF7", "edgecolor": "#CCCCCC"},
    )
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([lbl for _, lbl in d_order], fontsize=8.2)
    ax_b.set_ylabel("DS-060 Decoded Exact-Match Accuracy (%)")
    ax_b.set_ylim(max(0.0, min(all_by) - 14.0), max(src_top1) + 12.0)
    ax_b.set_title("(b) EXP1 Source Degradation Trajectory, Lock_0.99 Collapse & CRR_new Audit")
    ax_b.grid(True, linestyle=":", alpha=0.35)
    ax_b.legend(loc="upper right", fontsize=7.5)

    # -----------------------------------------------------------------------
    # Panel (c): EXP2 Track-2 Billed End-to-End Selective Risk Curves R(c) on DS-060 & DS-057
    # -----------------------------------------------------------------------
    covs = [0.40, 0.60, 0.80, 0.90, 1.00]
    t2_60 = exp2["ds060_cordv2"]["natural_camera_d0"]["track2_end_to_end_billed_systems"]
    t2_57 = exp2["ds057_svhn"]["natural_camera_d0"]["track2_end_to_end_billed_systems"]
    sp60 = str(exp2["ds060_cordv2"]["locked_paid_summary_spec"])
    sp57 = str(exp2["ds057_svhn"]["locked_paid_summary_spec"])

    curves_c = [
        (t2_60["Sys0_Full16p8_S_naive"], "DS-060 Full 16+8 S_naive (K0)", C_GRAY_DARK, "--", "v"),
        (t2_60["Sys1_Full16p8_S_marg"], "DS-060 Full 16+8 S_marg (0-bit)", C_ORANGE, "-.", "s"),
        (t2_60["Sys2_Full16p8_S_VS_0bit"], "DS-060 Full 16+8 S_VS_0bit (0-bit D_VS)", C_RED_DARK, "-", "o"),
        (t2_60[f"SysPaidLocked_{sp60}"], f"DS-060 Paid {sp60}", C_BLUE_DARK, "-", "^"),
        (t2_57["Sys2_Full16p8_S_VS_0bit"], "DS-057 Full 16+8 S_VS_0bit (0-bit D_VS)", C_GREEN_DARK, "-", "D"),
        (t2_57[f"SysPaidLocked_{sp57}"], f"DS-057 Paid {sp57}", C_BLUE_MID, "--", "P"),
    ]
    all_cy = []
    for c_dict, clbl, col, ls, mk in curves_c:
        yv = [float(c_dict[f"R_at_{c:.2f}_pct"]) for c in covs]
        all_cy.extend(yv)
        ax_c.plot([100.0 * c for c in covs], yv, color=col, linestyle=ls, marker=mk, linewidth=2.0, markersize=6.0, label=f"{clbl} (AURC={float(c_dict['aurc_0p4_1p0_abs']):.4f})")

    c2_60 = exp2["ds060_cordv2"]["natural_camera_d0"]["track2_contrasts"]
    d_paid_vs0_60 = c2_60["paid_locked_vs_full16p8_S_VS_0bit_aurc_abs"]
    d_vs0_naive_60 = c2_60["zero_bit_S_VS_0bit_vs_S_naive_aurc_abs"]
    t1_c60 = exp2["ds060_cordv2"]["natural_camera_d0"]["track1_contrasts"]["paid_vs_zero_bit_S_VS_red"]

    ax_c.text(
        0.02, 0.04,
        f"DS-060 Zero-Bit S_VS_0bit vs S_naive: dAURC = {float(d_vs0_naive_60['delta_AURC_A_minus_P_reduction']):+.4f} "
        f"[{d_vs0_naive_60['ci95_reduction'][0]:+.4f}, {d_vs0_naive_60['ci95_reduction'][1]:+.4f}]\n"
        f"Track-1 Fixed-Pred Paid vs S_VS_red (0 mismatch): dAURC = {float(t1_c60['delta_AURC_A_minus_P_reduction']):+.4f} "
        f"[{t1_c60['ci95_reduction'][0]:+.4f}, {t1_c60['ci95_reduction'][1]:+.4f}]\n"
        f"Track-2 Billed Paid vs Full 16+8 S_VS_0bit: dAURC = {float(d_paid_vs0_60['delta_AURC_A_minus_P_reduction']):+.4f} "
        f"[{d_paid_vs0_60['ci95_reduction'][0]:+.4f}, {d_paid_vs0_60['ci95_reduction'][1]:+.4f}]",
        transform=ax_c.transAxes, fontsize=7.8,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F7F9FC", "edgecolor": "#CCCCCC"},
    )
    ax_c.set_xlabel("Accepted Coverage c (%) [Interval [40%, 100%]]")
    ax_c.set_ylabel("Expected Tie-Block Selective Factual Error R(c) (%)")
    ax_c.set_xlim(37.0, 103.0)
    ax_c.set_ylim(max(0.0, min(all_cy) - 10.0), 116.0)
    ax_c.set_title("(c) EXP2 Two-Track Selective Risk R(c): Paid Summary vs Zero-Bit D_VS")
    ax_c.grid(True, linestyle=":", alpha=0.35)
    ax_c.legend(loc="upper left", fontsize=7.3)

    # -----------------------------------------------------------------------
    # Panel (d): EXP2 90% Cluster-Exchangeable Full-Vocabulary Split-Conformal Coverage & Set Size
    # -----------------------------------------------------------------------
    cf60 = exp2["ds060_cordv2"]["split_conformal_90pct_full_vocab"]
    cf57 = exp2["ds057_svhn"]["split_conformal_90pct_full_vocab"]
    groups_d = [
        ("DS-060\nS_marg (0b)", cf60["S_marg_full16p8"], C_ORANGE),
        ("DS-060\nS_VS_0bit (0b)", cf60["S_VS_0bit_full16p8"], C_RED_DARK),
        ("DS-060\nS_paid", cf60["S_paid_locked"], C_BLUE_DARK),
        ("DS-057\nS_marg (0b)", cf57["S_marg_full16p8"], C_GOLD),
        ("DS-057\nS_VS_0bit (0b)", cf57["S_VS_0bit_full16p8"], C_GREEN_DARK),
        ("DS-057\nS_paid", cf57["S_paid_locked"], C_BLUE_MID),
    ]
    xd = np.arange(len(groups_d))
    wd = 0.28
    cov_1p = [float(g[1]["eval_1_per_cluster_coverage_pct"]) for g in groups_d]
    cov_t5 = [float(g[1]["top5_truncated_illegal_diagnostic_coverage_pct"]) for g in groups_d]
    mean_sz = [float(g[1]["mean_set_size_1_per_cluster"]) for g in groups_d]

    ax_d.bar(xd - 0.5 * wd, cov_1p, width=wd, color=[g[2] for g in groups_d], edgecolor="black", linewidth=0.9, label="Full-Vocab 1-per-Cluster Coverage (%)")
    ax_d.bar(xd + 0.5 * wd, cov_t5, width=wd, color=C_GRAY_LIGHT, edgecolor="black", linewidth=0.9, hatch="//", label="Illegal Top-5 Truncated Conformal (%)")
    ax_d.axhline(90.0, color=C_RED_DARK, linestyle="--", linewidth=1.4, label="90.0% Nominal Target Coverage")

    ax_d2 = ax_d.twinx()
    ax_d2.spines["top"].set_visible(False)
    ax_d2.plot(xd, mean_sz, color="black", marker="D", linewidth=2.0, markersize=6.5, label="Mean Prediction Set Size E|Gamma|")
    ax_d2.set_ylabel("Mean Conformal Set Size E|Gamma(Y)| (Strings)")
    ax_d2.set_ylim(0.0, max(mean_sz) * 1.48 + 1.0)

    szc60 = cf60["set_size_contrast_paid_vs_0bit"]
    szc57 = cf57["set_size_contrast_paid_vs_0bit"]
    ax_d.text(
        0.02, 0.78,
        f"DS-060 (99,900 Vocab, 81 Clusters): E|Gamma| S_VS_0bit={float(szc60['mean_size_0bit']):.1f} vs S_paid={float(szc60['mean_size_paid']):.1f} "
        f"(Rel.Red.={100.0*float(szc60['relative_reduction_fraction']):+.1f}%)\n"
        f"DS-057 (11,100 Vocab, 1,000 Plates): E|Gamma| S_VS_0bit={float(szc57['mean_size_0bit']):.1f} vs S_paid={float(szc57['mean_size_paid']):.1f} "
        f"(Rel.Red.={100.0*float(szc57['relative_reduction_fraction']):+.1f}%)",
        transform=ax_d.transAxes, fontsize=7.7,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FFFDF7", "edgecolor": "#CCCCCC"},
    )
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([g[0] for g in groups_d], fontsize=8.0)
    ax_d.set_ylabel("Out-of-Sample Empirical Coverage (%)")
    ax_d.set_ylim(0.0, 128.0)
    ax_d.set_title("(d) EXP2 90% Cluster-Exchangeable Full-Vocabulary Split-Conformal Sets")
    ax_d.grid(True, axis="y", linestyle=":", alpha=0.35)
    hd1, ld1 = ax_d.get_legend_handles_labels()
    hd2, ld2 = ax_d2.get_legend_handles_labels()
    ax_d.legend(hd1 + hd2, ld1 + ld2, loc="upper right", fontsize=7.2, ncol=2)

    fig.suptitle(
        "Round R026 (Instance B Spec. Round 7): Source Recognition Ambiguity vs Economic Prior Conflict & Zero-Bit D_VS Selective/Conformal Calibration",
        fontsize=11.8, fontweight="bold", y=0.992,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.974])

    png_p = FIG_DIR / "fig_r026_diagnostic.png"
    pdf_p = FIG_DIR / "fig_r026_diagnostic.pdf"
    fig.savefig(png_p, dpi=300)
    fig.savefig(pdf_p, metadata={"CreationDate": None})
    plt.close(fig)
    print(f"[R026 FIGURE EXPORTED] {png_p} ({png_p.stat().st_size} B) | {pdf_p} ({pdf_p.stat().st_size} B)")


if __name__ == "__main__":
    main()
