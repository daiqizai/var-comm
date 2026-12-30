#!/usr/bin/env python3
r"""Publication-grade 4-panel diagnostic figure for Round R025 (`plot_r025_diagnostic.py`).

Zero hardcoded result numbers: every plotted coordinate, bar height, error bar, and text callout is loaded
dynamically from `rounds/R025/exp1_compositing_vs_frozen_overlay_and_fusion/results/dev_summary.json` and
`rounds/R025/exp2_billed_harq_syndrome_vs_hash_and_static/results/dev_summary.json`.
Exports deterministic 300 DPI PNG + vector PDF (`metadata={"CreationDate": None}` for live-clock byte identity).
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
C_GREEN_LIGHT = "#7CC68D"
C_RED_DARK = "#B64342"
C_RED_LIGHT = "#E5989B"
C_GOLD = "#C88A00"
C_ORANGE = "#D97224"
C_PURPLE = "#7B4F9D"
C_GRAY_DARK = "#4D4D4D"
C_GRAY_LIGHT = "#BDBDBD"


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    exp1 = json.loads((ROUND_DIR / "exp1_compositing_vs_frozen_overlay_and_fusion" / "results" / "dev_summary.json").read_text(encoding="utf-8"))
    exp2 = json.loads((ROUND_DIR / "exp2_billed_harq_syndrome_vs_hash_and_static" / "results" / "dev_summary.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(17.2, 11.2))
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    # -----------------------------------------------------------------------
    # Panel (a): EXP1 Readability (W_c) vs Whole-Plate Pooled PSNR Pareto Frontier on DS-057 (C1)
    # -----------------------------------------------------------------------
    t57 = exp1["ds057_c1_primary_table"]
    sweep_keys = sorted([k for k in t57.keys() if k.startswith("I6_Sweep_")], key=lambda s: float(t57[s]["distortion_4region"]["psnr_pool_whole_db"]))
    sw_x = [float(t57[k]["distortion_4region"]["psnr_pool_whole_db"]) for k in ["I0_Joint_THardMBR"] + sweep_keys]
    sw_y = [float(t57[k]["primary_judge_5cell"]["W_c_pct"]) for k in ["I0_Joint_THardMBR"] + sweep_keys]
    ord_sw = np.argsort(sw_x)
    ax_a.plot(
        [sw_x[i] for i in ord_sw],
        [sw_y[i] for i in ord_sw],
        color=C_PURPLE, linestyle="--", linewidth=1.8, marker="s", markersize=5.5, alpha=0.85,
        label="I-6 Joint Loss-Weight Sweep Frontier",
    )

    pts_a = [
        ("I0_Joint_THardMBR", "I-0 Joint\nT_HardMBR", C_GRAY_DARK, "o", 95),
        ("I1_DirectTemplate_AP", "I-1 Direct\nTemplate A-P", C_ORANGE, "^", 105),
        ("I2_Frozen_HardPaste", "I-2 Frozen\nHard Paste", C_RED_LIGHT, "v", 85),
        ("I3_Frozen_4ParamShrinkageRGB", "I-3 Frozen\n4-Param OLS", C_GOLD, "D", 88),
        ("I4_Frozen_1ParamHighFreqResidual", "I-4 Frozen\n1-Param HF", C_GRAY_LIGHT, "P", 88),
        ("I5_Frozen_CalibratedContrastOverlay", "I-5 Frozen\nContrast Ov.", C_RED_DARK, "X", 115),
        ("I5b_Frozen_MorphRingInpaintOverlay", "I-5b Frozen\nMorphInpaint", C_BLUE_MID, "h", 115),
        ("I7_Joint_TextBoostAttnFusion", "I-7 Joint\nTextBoost", C_PURPLE, "p", 100),
        ("I8_DedicatedBg_PlainAlpha", "I-8 Ded.Bg\nPlain Alpha", C_GREEN_LIGHT, "d", 95),
        ("I9_DedicatedBg_ContrastCompositor", "I-9 Ded.Bg\nCompositor", C_GREEN_DARK, "*", 190),
    ]
    offset_map_a = {
        "I1_DirectTemplate_AP": (8, -3),
        "I2_Frozen_HardPaste": (7, -10),
        "I5b_Frozen_MorphRingInpaintOverlay": (8, 3),
        "I5_Frozen_CalibratedContrastOverlay": (8, 3),
        "I9_DedicatedBg_ContrastCompositor": (-56, -11),
        "I0_Joint_THardMBR": (-48, 6),
        "I7_Joint_TextBoostAttnFusion": (-22, -14),
        "I8_DedicatedBg_PlainAlpha": (-54, -5),
        "I3_Frozen_4ParamShrinkageRGB": (8, 2),
        "I4_Frozen_1ParamHighFreqResidual": (-54, -4),
    }
    all_ax, all_ay = list(sw_x), list(sw_y)
    for k, lbl, col, mk, sz in pts_a:
        xv = float(t57[k]["distortion_4region"]["psnr_pool_whole_db"])
        yv = float(t57[k]["primary_judge_5cell"]["W_c_pct"])
        yv_sec = float(t57[k]["secondary_bigru_judge_5cell"]["W_c_pct"])
        all_ax.append(xv)
        all_ay.append(yv)
        ax_a.scatter([xv], [yv], color=col, marker=mk, s=sz, edgecolors="black", linewidths=0.95, zorder=5, label=f"{lbl.replace(chr(10), ' ')} (BiGRU={yv_sec:.1f}%)")
        ox, oy = offset_map_a.get(k, (6, 4))
        ax_a.annotate(lbl.split("\n")[0], (xv, yv), xytext=(ox, oy), textcoords="offset points", fontsize=8.0, fontweight="bold")

    psnr_i0 = float(t57["I0_Joint_THardMBR"]["distortion_4region"]["psnr_pool_whole_db"])
    wc_i1 = float(t57["I1_DirectTemplate_AP"]["primary_judge_5cell"]["W_c_pct"])
    ax_a.axvline(psnr_i0 - 0.20, color=C_GRAY_DARK, linestyle=":", linewidth=1.3, label="H1a PSNR Floor (-0.20 dB vs I-0)")
    ax_a.axhline(wc_i1 - 2.00, color=C_ORANGE, linestyle=":", linewidth=1.3, label="H1a W_c Floor (-2.00 pp vs I-1)")

    g57_b = exp1["confirmatory_gates"]["ds057_c1"]["H1b"]["primary_Wc_I9_vs_locked_assassin"]
    ax_a.text(
        0.02, 0.04,
        f"I-9 vs Locked Frozen Assassin ({exp1['confirmatory_gates']['ds057_c1']['locked_frozen_assassin'].split('_')[0]}):\n"
        f"dW_c = {float(g57_b['delta_P_minus_A']):+.2f} pp (95% CI [{g57_b['delta_P_minus_A_ci95'][0]:+.2f}, {g57_b['delta_P_minus_A_ci95'][1]:+.2f}])\n"
        f"Assassin Absorption = {100.0 * float(g57_b['assassin_absorption_fraction']):.1f}% (C80 = {float(g57_b['C80_point']):+.2f} pp)",
        transform=ax_a.transAxes, fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F7F9FC", "edgecolor": "#CCCCCC"},
    )
    ax_a.set_xlabel("Whole-Plate Pooled-MSE PSNR (dB) [DS-057, B=24 C3 C1]")
    ax_a.set_ylabel("Primary Blind Judge Correct-Decode Writing W_c (%)")
    ax_a.set_xlim(min(all_ax) - 0.35, max(all_ax) + 0.45)
    ax_a.set_ylim(min(all_ay) - 5.0, min(103.5, max(all_ay) + 6.0))
    ax_a.set_title("(a) EXP1 Whole-Plate Readability vs Pooled-MSE PSNR Frontier (DS-057, C1)")
    ax_a.grid(True, linestyle=":", alpha=0.35)
    ax_a.legend(loc="center left", fontsize=7.2, ncol=1)

    # -----------------------------------------------------------------------
    # Panel (b): Cross-Source DS-058 Native Key Arms & Gate I-4 Translation Jitter Interaction
    # -----------------------------------------------------------------------
    t58 = exp1["ds058_native_c1_primary_table"]
    key_b_arms = [
        ("I0_Joint_THardMBR", "I-0\nJoint", C_GRAY_DARK),
        ("I1_DirectTemplate_AP", "I-1\nA-P", C_ORANGE),
        ("I3_Frozen_4ParamShrinkageRGB", "I-3\n4P-OLS", C_GOLD),
        ("I5_Frozen_CalibratedContrastOverlay", "I-5\nFrozOv", C_RED_DARK),
        ("I5b_Frozen_MorphRingInpaintOverlay", "I-5b\nInpaint", C_BLUE_MID),
        ("I7_Joint_TextBoostAttnFusion", "I-7\nTxtBst", C_PURPLE),
        ("I9_DedicatedBg_ContrastCompositor", "I-9\nDedBg", C_GREEN_DARK),
    ]
    xb = np.arange(len(key_b_arms))
    wb_bar = 0.27
    wc58_p = [float(t58[k]["primary_judge_5cell"]["W_c_pct"]) for k, _, _ in key_b_arms]
    wc58_s = [float(t58[k]["secondary_bigru_judge_5cell"]["W_c_pct"]) for k, _, _ in key_b_arms]
    psnr58_bnd = [float(t58[k]["distortion_4region"]["psnr_pool_boundary_2px_db"]) for k, _, _ in key_b_arms]
    psnr58_wh = [float(t58[k]["distortion_4region"]["psnr_pool_whole_db"]) for k, _, _ in key_b_arms]

    ax_b.bar(xb - wb_bar, wc58_p, width=wb_bar, color=[c for _, _, c in key_b_arms], edgecolor="black", linewidth=0.9, label="DS-058 Native Primary W_c (%)")
    ax_b.bar(xb, wc58_s, width=wb_bar, color=[c for _, _, c in key_b_arms], edgecolor="black", linewidth=0.9, hatch="//", alpha=0.88, label="DS-058 Native Secondary BiGRU W_c (%)")

    ax_b2 = ax_b.twinx()
    ax_b2.spines["top"].set_visible(False)
    ax_b2.plot(xb + 0.5 * wb_bar, psnr58_wh, color=C_BLUE_DARK, marker="o", linewidth=1.9, label="Whole Pooled PSNR (dB)")
    ax_b2.plot(xb + 0.5 * wb_bar, psnr58_bnd, color=C_RED_DARK, marker="D", linestyle="--", linewidth=1.7, label="2-px Boundary PSNR (dB)")
    ax_b2.set_ylabel("DS-058 Native Pooled PSNR (dB)")
    ax_b2.set_ylim(min(psnr58_bnd + psnr58_wh) - 1.5, max(psnr58_bnd + psnr58_wh) + 2.5)

    jit = exp1["gate_I4_controlled_translation_uncertainty_sweep"]
    j_inter = float(jit["interaction_test"]["interaction_g1p0_minus_g0p0_pp"])
    j_sig0 = float(jit["per_sigma"]["0.0"]["delta_Wc_comp_minus_joint_pp"])
    j_sig1 = float(jit["per_sigma"]["1.0"]["delta_Wc_comp_minus_joint_pp"])
    j_sig2 = float(jit["per_sigma"]["2.0"]["delta_Wc_comp_minus_joint_pp"])
    ax_b.text(
        0.02, 0.04,
        f"Gate I-4 Translation Jitter dW_c (Comp - Joint):\n"
        f"sigma=0px: {j_sig0:+.2f} pp | 1px: {j_sig1:+.2f} pp | 2px: {j_sig2:+.2f} pp\n"
        f"Interaction g(1.0)-g(0.0) = {j_inter:+.2f} pp (95% CI [{jit['interaction_test']['interaction_ci95_pp'][0]:+.2f}, {jit['interaction_test']['interaction_ci95_pp'][1]:+.2f}])",
        transform=ax_b.transAxes, fontsize=8.1,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FFFDF7", "edgecolor": "#CCCCCC"},
    )
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([lbl for _, lbl, _ in key_b_arms], fontsize=8.3)
    ax_b.set_ylabel("DS-058 Native Writing Fidelity W_c (%)")
    ax_b.set_ylim(0.0, 108.0)
    ax_b.set_title("(b) EXP1 Cross-Source Receipt Native W_c, 2-px Boundary PSNR & Jitter Mechanism")
    ax_b.grid(True, axis="y", linestyle=":", alpha=0.35)
    h1, l1 = ax_b.get_legend_handles_labels()
    h2, l2 = ax_b2.get_legend_handles_labels()
    ax_b.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.5, ncol=2)

    # -----------------------------------------------------------------------
    # Panel (c): EXP2 Equal-Budget (B_bar <= 24.0000) Noisy-Feedback HARQ Across DS-058 & DS-057
    # -----------------------------------------------------------------------
    d58_f = exp2["ds058_sroie_l3to4_9900"]["fast_fading_16arms"]
    d58_s = exp2["ds058_sroie_l3to4_9900"]["slow_quasistatic_16arms"]
    d57_f = exp2["ds057_svhn_l2to4_11100"]["fast_fading_16arms"]

    c_arms = [
        ("II0_Static_C3_16p8", "II-0\nStat16+8"),
        ("II1_Static_BestPhaseA_24sym", "II-1\nBestStat"),
        ("II2_Static_3RS_24p0_PriorVis", "II-2\nStat24+0"),
        ("II3_Static_3RS_BPSK4_20p4", "II-3\nStat20+4"),
        ("II4_Static_TwoSlot_NoFeedback_16p8", "II-4\n2SlotNoFB"),
        ("II6_Packet1_Base_16p3_19sym", "II-6\nPkt1(19)"),
        ("II8_HARQ_CSIOnlyTrigger_3rdRS", "II-8\nCSI+RS3"),
        ("II10_HARQ_DiscTrigger_GenSemLatentMRC", "II-10\nCompPCA11"),
        ("II11_HARQ_DiscTrigger_ChaseSyndromeRep", "II-11\nChaseRep"),
        ("II12_HARQ_DiscTrigger_4BitRandomHash", "II-12\n4bHash"),
        ("II13_HARQ_DiscTrigger_3rdRS", "II-13\nDisc+RS3"),
        ("II14_HARQ_PosteriorVoITrigger_3rdRS", "II-14\nVoI+RS3"),
    ]
    xc = np.arange(len(c_arms))
    wc_c = 0.27
    em58_f = [float(d58_f[k]["overall_em_pct"]) for k, _ in c_arms]
    em58_s = [float(d58_s[k]["overall_em_pct"]) for k, _ in c_arms]
    em57_f = [float(d57_f[k]["overall_em_pct"]) for k, _ in c_arms]

    ax_c.bar(xc - wc_c, em58_f, width=wc_c, color=C_BLUE_DARK, edgecolor="black", linewidth=0.85, label="DS-058 (9.9k) Fast Block Fading")
    ax_c.bar(xc, em58_s, width=wc_c, color=C_RED_LIGHT, edgecolor="black", linewidth=0.85, hatch="//", label="DS-058 (9.9k) Slow Quasi-Static (H2=H1)")
    ax_c.bar(xc + wc_c, em57_f, width=wc_c, color=C_GREEN_DARK, edgecolor="black", linewidth=0.85, alpha=0.90, label="DS-057 (11.1k) Fast Block Fading")

    b_voi_58 = float(d58_f["II14_HARQ_PosteriorVoITrigger_3rdRS"]["expenditure_audit"]["empirical_B_bar_symbols"])
    b_voi_57 = float(d57_f["II14_HARQ_PosteriorVoITrigger_3rdRS"]["expenditure_audit"]["empirical_B_bar_symbols"])
    h58 = exp2["ds058_sroie_l3to4_9900"]["hypothesis_tests_pooled"]
    best_st58 = str(h58["strongest_eval_static_arm"])
    d_vs_st58 = float(h58["H2a_vs_all_statics"][best_st58]["delta_P_minus_A_pp"])
    ax_c.text(
        0.02, 0.79,
        f"Billed Budget Gate II-0: B_bar(II-14) = {b_voi_58:.2f} (DS-058) / {b_voi_57:.2f} (DS-057) <= 24.0000\n"
        f"DS-058 VoI+RS3 vs Best 0-FB Static ({best_st58.split('_')[0]}): {d_vs_st58:+.2f} pp\n"
        f"Fast-minus-Slow Fading Interaction (DS-058): {float(h58['H2b_trigger_and_fading']['fading_interaction_fast_minus_slow_pp']):+.2f} pp",
        transform=ax_c.transAxes, fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F7F9FC", "edgecolor": "#CCCCCC"},
    )
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([lbl for _, lbl in c_arms], fontsize=7.8)
    ax_c.set_ylabel("Decoded Exact-Match Accuracy (%) [B_bar <= 24.0]")
    ax_c.set_ylim(0.0, max(em58_f + em57_f) + 16.0)
    ax_c.set_title("(c) EXP2 Equal-Budget Noisy-Feedback HARQ vs Static, Comp-Latent & Hash Assassins")
    ax_c.grid(True, axis="y", linestyle=":", alpha=0.35)
    ax_c.legend(loc="upper right", fontsize=7.8)

    # -----------------------------------------------------------------------
    # Panel (d): Distance-3 Collision Mass M_3(Y_1) Stratification & 99,900-String DS-059 Scaling
    # -----------------------------------------------------------------------
    d59_f = exp2["ds059_sroie_l3to5_99900"]["fast_fading_16arms"]
    strata_groups = [
        ("DS-058\nHigh-M3", d58_f, "high_M3_collision_em_pct"),
        ("DS-058\nLow-M3", d58_f, "low_M3_collision_em_pct"),
        ("DS-057\nHigh-M3", d57_f, "high_M3_collision_em_pct"),
        ("DS-057\nLow-M3", d57_f, "low_M3_collision_em_pct"),
        ("DS-059 (99.9k)\nOverall", d59_f, "overall_em_pct"),
        ("DS-059 (99.9k)\nHigh-M3", d59_f, "high_M3_collision_em_pct"),
    ]
    xd = np.arange(len(strata_groups))
    wd = 0.165
    s_arms = [
        ("II0_Static_C3_16p8", "II-0 Static [16+8]", C_GRAY_DARK, ""),
        ("II2_Static_3RS_24p0_PriorVis", "II-2 Static 3-RS [24+0]", C_ORANGE, ""),
        ("II12_HARQ_DiscTrigger_4BitRandomHash", "II-12 Disc + 4-Bit Random Hash", C_GOLD, "//"),
        ("II13_HARQ_DiscTrigger_3rdRS", "II-13 Disc + 3rd RS (MDS)", C_BLUE_MID, ""),
        ("II14_HARQ_PosteriorVoITrigger_3rdRS", "II-14 VoI + 3rd RS (MDS)", C_GREEN_DARK, ""),
    ]
    all_d_vals = []
    for ai, (ak, albl, col, ht) in enumerate(s_arms):
        vals = [float(tbl[ak][mkey]) for _, tbl, mkey in strata_groups]
        all_d_vals.extend(vals)
        ax_d.bar(xd + (ai - 2.0) * wd, vals, width=wd, color=col, edgecolor="black", linewidth=0.82, hatch=ht, label=albl)

    fb_sens = exp2["ds058_sroie_l3to4_9900"]["reverse_feedback_sensitivity"]
    p_flip_pct = float(fb_sens["primary_sigma0p62_empirical_flip_rate_pct"])
    s_flip_pct = float(fb_sens["severe_sigma0p85_empirical_flip_rate_pct"])
    p_em14 = float(fb_sens["primary_noisy_sigma0p62_II14_em_pct"])
    s_em14 = float(fb_sens["severe_noisy_sigma0p85_II14_em_pct"])
    h58_c = h58["H2c_payload_and_m3_collision"]["rs3_vs_II12_4bit_random_hash"]
    h59_c = exp2["ds059_sroie_l3to5_99900"]["hypothesis_tests"]["H2c_payload_and_m3_collision"]["rs3_vs_II12_4bit_random_hash"]
    ax_d.text(
        0.02, 0.78,
        f"3rd RS minus 4-Bit Random Hash (Same Trigger): DS-058 {float(h58_c['delta_P_minus_A_pp']):+.2f} pp (Hash Abs.={100.0*float(h58_c['assassin_absorption_fraction']):.1f}%),\n"
        f"DS-059 (99.9k, 24.4 str/bin): {float(h59_c['delta_P_minus_A_pp']):+.2f} pp (Hash Abs.={100.0*float(h59_c['assassin_absorption_fraction']):.1f}%)\n"
        f"Reverse-Link Empirical Flip on DS-058 II-14: 0.0%={float(fb_sens['noiseless_0pct_II14_em_pct']):.2f}%, {p_flip_pct:.1f}%={p_em14:.2f}%, {s_flip_pct:.1f}%={s_em14:.2f}%",
        transform=ax_d.transAxes, fontsize=7.9,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FFFDF7", "edgecolor": "#CCCCCC"},
    )
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([g[0] for g in strata_groups], fontsize=8.3)
    ax_d.set_ylabel("Decoded Exact-Match Accuracy (%)")
    ax_d.set_ylim(0.0, max(all_d_vals) + 18.0)
    ax_d.set_title("(d) EXP2 Distance-3 Collision Mass Stratification & 99,900-String Pigeonhole Scaling")
    ax_d.grid(True, axis="y", linestyle=":", alpha=0.35)
    ax_d.legend(loc="upper right", fontsize=7.8, ncol=2)

    fig.suptitle(
        "Round R025 (Instance B Spec. Round 6): Foreground/Background Alpha Compositing vs Zero-Retraining Overlays & Billed Noisy-Feedback HARQ",
        fontsize=12.0, fontweight="bold", y=0.992,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.975])

    png_p = FIG_DIR / "fig_r025_diagnostic.png"
    pdf_p = FIG_DIR / "fig_r025_diagnostic.pdf"
    fig.savefig(png_p, dpi=300)
    fig.savefig(pdf_p, metadata={"CreationDate": None})
    plt.close(fig)
    print(f"[R025 FIGURE EXPORTED] {png_p} ({png_p.stat().st_size} B) | {pdf_p} ({pdf_p.stat().st_size} B)")


if __name__ == "__main__":
    main()
