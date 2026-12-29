#!/usr/bin/env python3
"""Generate Round 15 four-panel publication-grade mechanism diagnostic figure.

Follows `scientific-figure-making` house style (`PALETTE`, top/right spines off, frameless legends,
vector PDF + 300-DPI PNG export) directly from machine-readable Stage 4 outputs:
  - Panel A: EXP-R15-01 Perceptual Improvement (Delta PSNR > 0, Delta LPIPS < 0) vs Visual Fact
             Right->Wrong (`对变错`) & Wrong->Right (`错变对`) across Frozen VAR 10-Scale VQ-VAE and
             SwinJSCC SA&RA (Shared-Prefix Nested vs Independent Re-Encoding, Track A Docs & Track B Scenes).
  - Panel B: EXP-R15-01 Mechanism Attribution & Zero-Bit / 1-Bit Baselines (Quantized Q10 vs
             Unquantized Continuous Residual C10 vs Damped Residual D10 vs Keep-Old / Confidence /
             Dual-Reader Consensus / 1-Bit Sender Flag).
  - Panel C: EXP-R15-02 Inter-Model Compression-Error Tolerance Across 4 Frozen Vision Backbones
             (`CLIP ViT-L/14`, `DINOv2-wReg-B/14`, `SigLIP2-B/16`, `ResNet-18`) Across BER={0, 0.05, 0.15}
             & Calibrated Low-Pass / Stats-Realignment Baselines.
  - Panel D: EXP-R15-02 Patch-Grid Phase Aliasing Test (`0 px` Aligned vs `+7 px` Half-Patch Anti-Aligned
             vs `+14 px` Full-Patch Period Recovery, Preserving Exact Bitstream & 2D FFT Magnitude).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_3": "#5AAE61",
    "red_strong": "#B64342",
    "red_soft": "#E9A6A1",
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
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.0,
            "axes.linewidth": 1.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "legend.fontsize": 8.8,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def main() -> None:
    apply_style()
    s1_path = REPO_ROOT / "rounds" / "round15" / "experiments" / "exp_r15_01_shared_prefix_fact_loss" / "summary_dev.json"
    s2_path = REPO_ROOT / "rounds" / "round15" / "experiments" / "exp_r15_02_patch_phase_tolerance" / "summary_dev.json"
    s1 = json.loads(s1_path.read_text(encoding="utf-8"))
    s2 = json.loads(s2_path.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.2))
    plt.subplots_adjust(wspace=0.26, hspace=0.36)

    # -------------------------------------------------------------------------
    # Panel A: EXP-R15-01 Right->Wrong vs Wrong->Right across VAR & SwinJSCC
    # -------------------------------------------------------------------------
    ax = axes[0, 0]
    pair_keys = [
        "var_p8_to_q10",
        "var_p9_to_q10",
        "swin_p32_to_nested96_awgn8",
        "swin_p32_to_indep96_awgn8",
    ]
    pair_labels = [
        "VAR\nP8->Q10",
        "VAR\nP9->Q10",
        "Swin 8dB\nNested96",
        "Swin 8dB\nIndep96",
    ]
    x = np.arange(len(pair_keys))
    w = 0.20

    doc_r2w = [100.0 * s1["track_a_documents"][k]["transition_ledger"]["rate_right_to_wrong_full"] for k in pair_keys]
    doc_w2r = [100.0 * s1["track_a_documents"][k]["transition_ledger"]["rate_wrong_to_right_full"] for k in pair_keys]
    scn_r2w = [100.0 * s1["track_b_coco_scenes"][k]["transition_ledger"]["rate_right_to_wrong_full"] for k in pair_keys]
    scn_w2r = [100.0 * s1["track_b_coco_scenes"][k]["transition_ledger"]["rate_wrong_to_right_full"] for k in pair_keys]

    b1 = ax.bar(x - 1.5 * w, doc_r2w, width=w, color=PALETTE["red_strong"], label="Docs Right->Wrong")
    b2 = ax.bar(x - 0.5 * w, doc_w2r, width=w, color=PALETTE["green_3"], label="Docs Wrong->Right")
    b3 = ax.bar(x + 0.5 * w, scn_r2w, width=w, color=PALETTE["red_soft"], edgecolor=PALETTE["red_strong"], linewidth=0.9, label="Scenes Right->Wrong")
    b4 = ax.bar(x + 1.5 * w, scn_w2r, width=w, color=PALETTE["teal"], label="Scenes Wrong->Right")

    ymax_a = max(max(doc_r2w + doc_w2r + scn_r2w + scn_w2r), 5.0) * 1.30
    ax.set_ylim(0, ymax_a)
    ax.set_xticks(x)
    ax.set_xticklabels(pair_labels)
    ax.set_ylabel("Full-Set Transition Rate (% of N)")
    ax.set_title("A. Shared-Prefix Refinement vs Re-Encoding Flips")
    ax.axhline(2.0, color=PALETTE["neutral"], linestyle="--", linewidth=1.0)
    for bars in (b1, b3):
        for bar in bars:
            hv = bar.get_height()
            if hv > 0.05:
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    hv + 0.015 * ymax_a,
                    f"{hv:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                )
    ax.legend(loc="upper right", ncol=2)

    # -------------------------------------------------------------------------
    # Panel B: Continuous / Damped Residual Attribution & Zero-Bit / 1-Bit Rules
    # -------------------------------------------------------------------------
    ax = axes[0, 1]
    # Compare full-set accuracy across prefix, refined, continuous C10, damped D10, and decision rules on primary VAR P8->Q10
    attr_doc = s1["var_continuous_and_damped_attribution"]["doc_p8_to_q10"]
    attr_scn = s1["var_continuous_and_damped_attribution"]["scene_p8_to_q10"]
    d_p8q10 = s1["track_a_documents"]["var_p8_to_q10"]
    s_p8q10 = s1["track_b_coco_scenes"]["var_p8_to_q10"]

    rule_labels = [
        "Prefix\n(KeepOld)",
        "Quant\nQ10",
        "Damped\nD10 (0b)",
        "ConfSel\n(0b)",
        "DualCons\n(0b)",
        "Cont C10\n(Diag)",
        "Sender\n1-Bit",
    ]
    doc_accs = [
        100.0 * d_p8q10["decision_rules"]["keep_old"]["acc"],
        100.0 * d_p8q10["decision_rules"]["always_new"]["acc"],
        100.0 * attr_doc["damped_branch_transition"]["acc_new"],
        100.0 * d_p8q10["decision_rules"]["conf_select"]["acc"],
        100.0 * d_p8q10["decision_rules"]["dual_consensus"]["acc"],
        100.0 * attr_doc["continuous_branch_transition"]["acc_new"],
        100.0 * d_p8q10["decision_rules"]["sender_1bit"]["acc"],
    ]
    scn_accs = [
        100.0 * s_p8q10["decision_rules"]["keep_old"]["acc"],
        100.0 * s_p8q10["decision_rules"]["always_new"]["acc"],
        100.0 * attr_scn["damped_branch_transition"]["acc_new"],
        100.0 * s_p8q10["decision_rules"]["conf_select"]["acc"],
        100.0 * s_p8q10["decision_rules"]["dual_consensus"]["acc"],
        100.0 * attr_scn["continuous_branch_transition"]["acc_new"],
        100.0 * s_p8q10["decision_rules"]["sender_1bit"]["acc"],
    ]
    xb = np.arange(len(rule_labels))
    wb = 0.34
    b_doc = ax.bar(xb - wb / 2, doc_accs, width=wb, color=PALETTE["blue_main"], label="Track A Scanned Docs (N=100)")
    b_scn = ax.bar(xb + wb / 2, scn_accs, width=wb, color=PALETTE["teal"], label="Track B COCO Scenes (N=48)")
    ax.set_xticks(xb)
    ax.set_xticklabels(rule_labels, fontsize=8.3)
    ax.set_ylim(0.0, 99.0)
    for bars in (b_doc, b_scn):
        for bar in bars:
            hv = bar.get_height()
            if hv > 0.5:
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    hv + 1.1,
                    f"{hv:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.1,
                )
    ax.set_ylabel("Exact Fact Accuracy (%)")
    ax.set_title("B. VAR P8->Q10 Attribution & Simple Receiver Rules")
    ax.legend(loc="upper left", ncol=2)

    # -------------------------------------------------------------------------
    # Panel C: EXP-R15-02 4-Backbone Degradation Across BER & Zero-Bit Baselines
    # -------------------------------------------------------------------------
    ax = axes[1, 0]
    bks = [
        ("clip_vitl14", "CLIP ViT-L/14 (p14)", PALETTE["red_strong"], "o-"),
        ("dinov2_vitb14", "DINOv2-wReg-B/14 (p14)", PALETTE["blue_main"], "s-"),
        ("siglip2_vitb16", "SigLIP2-B/16 (p16)", PALETTE["violet"], "^--"),
        ("resnet18_cnn", "ResNet-18 (CNN)", PALETTE["teal"], "d:"),
    ]
    cond_x = np.arange(6)
    cond_lbls = ["Clean", "VQ\nBER=0", "VQ\nBER=0.05", "VQ\nBER=0.15", "BER=0.15\n+LowPass", "BER=0.15\n+StatsAlign"]
    for bk_key, bk_lbl, col, sty in bks:
        ba = s2["backbone_analysis"][bk_key]
        ys = [
            100.0 * ba["clean_acc_s0"],
            100.0 * ba["ber000"]["acc_s0"],
            100.0 * ba["ber001"]["acc_s0"],
            100.0 * ba["ber003"]["acc_s0"],
            100.0 * ba["ber003_kb1_lowpass_s0"]["acc"],
            100.0 * ba["ber003_kb2_realign_s0"]["acc"],
        ]
        ax.plot(cond_x, ys, sty, color=col, linewidth=2.0, markersize=5.8, label=bk_lbl)

    ax.set_ylim(47.0, 100.0)
    ax.set_xticks(cond_x)
    ax.set_xticklabels(cond_lbls, fontsize=8.4)
    ax.set_ylabel("Top-1 Prototype Accuracy (%)")
    ax.set_title("C. Backbone Tolerance Under Shared 10-Scale VQ & Errors")
    ax.legend(loc="lower left", ncol=2, columnspacing=1.0, fontsize=8.1)

    # -------------------------------------------------------------------------
    # Panel D: EXP-R15-02 Patch-Grid Phase Shift (0 px vs +7 px vs +14 px)
    # -------------------------------------------------------------------------
    ax = axes[1, 1]
    px_shifts = np.array([0, 7, 14])
    for bk_key, bk_lbl, col, sty in bks:
        ba = s2["backbone_analysis"][bk_key]["ber003"]
        losses = [
            100.0 * ba["total_loss_s0"],
            100.0 * ba["total_loss_s7"],
            100.0 * ba["total_loss_s14"],
        ]
        ax.plot(px_shifts, losses, sty, color=col, linewidth=2.1, markersize=6.5, label=bk_lbl)

    comp = s2["clip_vs_dinov2_ber003_comparison"]
    gap_txt = (
        f"CLIP - DINO loss gap:\n"
        f"0px: {100*comp['gap_loss_clip_minus_dino_s0']:+.1f} pp | "
        f"+7px: {100*comp['gap_loss_clip_minus_dino_s7']:+.1f} pp | "
        f"+14px: {100*comp['gap_loss_clip_minus_dino_s14']:+.1f} pp"
    )
    ax.set_xticks(px_shifts)
    ax.set_xticklabels(["0 px\n(Aligned)", "+7 px\n(Half-Patch)", "+14 px\n(Full-Period)"])
    ax.set_ylabel("Accuracy Drop vs Clean (%-pts, BER=0.15)")
    ax.set_title("D. Cyclic Patch-Phase Shift (Exact Same Bitstream & FFT)")
    all_l = [
        100.0 * s2["backbone_analysis"][bk]["ber003"][k]
        for bk, _, _, _ in bks
        for k in ("total_loss_s0", "total_loss_s7", "total_loss_s14")
    ]
    ylo = min(0.0, min(all_l) - 4.0)
    yhi = max(all_l) + 14.0
    ax.set_ylim(ylo, yhi)
    ax.text(
        0.03,
        0.95,
        gap_txt,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.6,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F7F9FC", "edgecolor": "#D0D7DE", "linewidth": 0.9},
    )

    out_dir = REPO_ROOT / "rounds" / "round15" / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_p = out_dir / "fig_r15_diagnostic_mechanism.pdf"
    png_p = out_dir / "fig_r15_diagnostic_mechanism.png"
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"SAVED_R15_DIAGNOSTIC_FIGURE: {pdf_p.name}, {png_p.name}")


if __name__ == "__main__":
    main()
