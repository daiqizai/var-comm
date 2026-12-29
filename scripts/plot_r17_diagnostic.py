#!/usr/bin/env python3
"""Generate Round 17 (Open Scientific Exploration Round 2) four-panel diagnostic figure.

Follows `scientific-figure-making` house style (`PALETTE`, top/right spines off, frameless legends,
vector PDF + 300-DPI PNG export, zero label overlap) directly from Stage 4 `summary_dev.json` artifacts:
  - Panel A: EXP-R17-01 (Blind P-1) Real 5-IMU Wearable Future-Interpreter Batch-Size Curve
             across n in {2, 4, 8, 16, 32, 64, 128} on unseen human subjects (p5, p6):
             unreplaced-record cross-sample diffusion vs whole-batch trade-off vs Blind Reviewer's
             RandomProj + Statistical Alignment + Budget Search killer baseline & Shuffled control.
  - Panel B: EXP-R17-02 (Blind P-4) Real Post-July-16 ScionPathML 4-Path Routing Feedback De-Confounding
             vs Blind Reviewer's 1-Bit / 2-Bit Causal Sender-Memory Encoders across arrival rate s.
  - Panel C: EXP-R17-03 (Explicit R16 Follow-Up) Exact 50.00% Query-Balanced 2x2 Orthogonal Factorial
             Ablation of 4-Bit Sender Statistics (Isolated vs Full-Image Context x Post-JPEG vs Pre-JPEG
             + Competitive Margin vs Extra JPEG q=75 Visual Bits).
  - Panel D: EXP-R17-03 AUROC & Zero-Shot Cross-Dataset Transfer (COCO cal -> OpenImages val) across
             50.0% Text-Only Prior, Pure 4-Bit Zero-Image Packets, Standard Visual JPEG, and Vis + 4-Bit.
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
            "font.size": 9.8,
            "axes.titlesize": 10.6,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.linewidth": 1.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "legend.fontsize": 7.9,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def main() -> None:
    apply_style()
    r17_exp = REPO_ROOT / "rounds" / "round17" / "experiments"
    s1 = json.loads((r17_exp / "exp_r17_01_future_interpreter_anchor" / "summary_dev.json").read_text(encoding="utf-8"))
    s2 = json.loads((r17_exp / "exp_r17_02_feedback_contraction_memory" / "summary_dev.json").read_text(encoding="utf-8"))
    s3 = json.loads((r17_exp / "exp_r17_03_precrop_2x2_query_balanced" / "summary_dev.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.0))
    plt.subplots_adjust(wspace=0.27, hspace=0.38)

    # -------------------------------------------------------------------------
    # Panel A: EXP-R17-01 (Blind P-1) Real 5-IMU Batch-Size Curve
    # -------------------------------------------------------------------------
    ax = axes[0, 0]
    sw1 = s1["track_b_uci256_5imu_future_receiver"]["val_batch_sweep"]
    ns = [2, 4, 8, 16, 32, 64, 128]
    x_a = np.arange(len(ns))

    g_unrep = [100.0 * float(sw1[f"n_{n}"]["gain_k1_vs_b0_unreplaced"]) for n in ns]
    g_k1_whole = [100.0 * float(sw1[f"n_{n}"]["gain_k1_vs_b0_whole"]) for n in ns]
    g_p1_cal = [100.0 * float(sw1[f"n_{n}"]["gain_p1_vs_b0_whole"]) for n in ns]
    g_kb1_cal = [
        100.0 * float(sw1[f"n_{n}"]["whole_acc_kb1_randproj_cal_selected"] - sw1[f"n_{n}"]["whole_acc_b0_alltask"])
        for n in ns
    ]
    g_shuf_whole = [
        100.0 * float(sw1[f"n_{n}"]["whole_acc_k1_shuffled"] - sw1[f"n_{n}"]["whole_acc_b0_alltask"])
        for n in ns
    ]

    ax.axhline(0.0, color=PALETTE["neutral"], linestyle="--", linewidth=1.0)
    ax.plot(
        x_a,
        g_unrep,
        marker="^",
        linestyle="--",
        linewidth=1.9,
        color=PALETTE["green_3"],
        label="Unreplaced records (i > 1, k=1 structured)",
    )
    ax.plot(
        x_a,
        g_k1_whole,
        marker="o",
        linewidth=2.2,
        color=PALETTE["blue_main"],
        label="Whole-batch 1-Anchor (k=1 structured, 5n bits)",
    )
    ax.plot(
        x_a,
        g_p1_cal,
        marker="s",
        linewidth=1.9,
        color=PALETTE["teal"],
        label="Cal-prepredicted k*(n) structured (5n bits)",
    )
    ax.plot(
        x_a,
        g_kb1_cal,
        marker="D",
        linewidth=1.8,
        color=PALETTE["red_strong"],
        label="KB1: RandomProj + StatAlign + CalSearch",
    )
    ax.plot(
        x_a,
        g_shuf_whole,
        marker="x",
        linestyle=":",
        linewidth=1.5,
        color=PALETTE["neutral"],
        label="Shuffled correspondence falsifier (k=1)",
    )

    y_all_a = g_unrep + g_k1_whole + g_p1_cal + g_kb1_cal + g_shuf_whole
    ylo_a, yhi_a = min(y_all_a), max(y_all_a)
    span_a = max(4.0, yhi_a - ylo_a)
    ax.set_ylim(ylo_a - 0.14 * span_a, yhi_a + 0.18 * span_a)
    ax.set_xticks(x_a)
    ax.set_xticklabels([str(n) for n in ns])
    ax.set_xlabel("Disjoint Wearable Batch Size n (Unseen Subjects p5, p6; Budget = 5n bits)")
    ax.set_ylabel("Accuracy Gain vs B0_AllTask (pp)")
    ax.set_title("A. Future-Interpreter Anchor Phase Curve on 5-IMU Array (Blind P-1)")
    ax.legend(loc="lower right", ncol=1)

    # -------------------------------------------------------------------------
    # Panel B: EXP-R17-02 (Blind P-4) ScionPathML Feedback vs Sender Memory
    # -------------------------------------------------------------------------
    ax = axes[0, 1]
    sw2 = s2["track_b_real_scionpathml_k4_multipath"]["val_arrival_rate_sweep"]
    s_keys = ["0.25", "0.50", "0.75", "1.00"]
    x_b = np.arange(len(s_keys))

    y_p4 = [float(sw2[f"s_{sk}"]["saving_ms_P4_over_B0"]) for sk in s_keys]
    y_kb1 = [float(sw2[f"s_{sk}"]["saving_ms_KB1_mem_over_B0"]) for sk in s_keys]
    y_kb2 = [
        float(sw2[f"s_{sk}"]["mean_cost_ms_B0_StaticContraction_NoMem"] - sw2[f"s_{sk}"]["mean_cost_ms_KB2_Causal_2Bit_AdaptiveMemory"])
        for sk in s_keys
    ]
    y_uncon = [
        float(sw2[f"s_{sk}"]["mean_cost_ms_B0_StaticContraction_NoMem"] - sw2[f"s_{sk}"]["mean_cost_ms_C2_Unconstrained_4Bit"])
        for sk in s_keys
    ]

    ax.axhline(0.0, color=PALETTE["neutral"], linestyle="--", linewidth=1.0)
    ax.plot(
        x_b,
        y_p4,
        marker="o",
        linewidth=2.2,
        color=PALETTE["blue_main"],
        label="P4: Memoryless 1b-Path + 1b-Shock (2b/step)",
    )
    ax.plot(
        x_b,
        y_kb1,
        marker="D",
        linewidth=2.0,
        color=PALETTE["red_strong"],
        label="KB1: Causal 1-Bit Sender Memory (2b/step)",
    )
    ax.plot(
        x_b,
        y_kb2,
        marker="s",
        linewidth=1.9,
        color=PALETTE["violet"],
        label="KB2: Adaptive 2-Bit Sender Memory (2b/step)",
    )
    ax.plot(
        x_b,
        y_uncon,
        marker="^",
        linestyle="--",
        linewidth=1.8,
        color=PALETTE["green_3"],
        label="C2: Unconstrained 4-Bit (No Rate Limit)",
    )

    y_all_b = y_p4 + y_kb1 + y_kb2 + y_uncon + [0.0]
    ylo_b, yhi_b = min(y_all_b), max(y_all_b)
    span_b = max(0.5, yhi_b - ylo_b)
    ax.set_ylim(ylo_b - 0.18 * span_b, yhi_b + 0.36 * span_b)
    ax.set_xticks(x_b)
    ax.set_xticklabels([f"s = {sk}" for sk in s_keys])
    ax.set_xlabel("Next-Round Control Packet Arrival Probability s (ScionPathML K=4 Paths)")
    ax.set_ylabel("Congestion Cost Saving vs Static Contraction B0 (ms)")
    ax.set_title("B. Feedback De-Confounding vs Sender Memory on SCIONLab (Blind P-4)")
    ax.legend(loc="upper left")

    # -------------------------------------------------------------------------
    # Panel C: EXP-R17-03 (R16 Follow-Up) 2x2 Orthogonal Ablation at 50% Query Prior
    # -------------------------------------------------------------------------
    ax = axes[1, 0]
    suites_c = [
        ("coco_clip_indomain", "COCO\nCLIP"),
        ("coco_siglip2_indomain", "COCO\nSigLIP2"),
        ("oid_clip_indomain", "OpenImages\nCLIP"),
        ("oid_siglip2_indomain", "OpenImages\nSigLIP2"),
    ]
    x_c = np.arange(len(suites_c))
    w_c = 0.14

    bars_spec = [
        ("gain_cell00_iso_post_over_b1", "Cell 00: Iso+PostJPEG (+4b)", PALETTE["neutral"], -2.5),
        ("gain_cell01_iso_pre_over_b1", "Cell 01: Iso+PreJPEG (+4b, No Ctx)", PALETTE["gold"], -1.5),
        ("gain_cell10_full_post_over_b1", "Cell 10: Full+PostJPEG (+4b)", PALETTE["teal"], -0.5),
        ("total_gain_cell11_full_pre_over_b1", "Cell 11: Full+PreJPEG (+4b)", PALETTE["blue_main"], +0.5),
        ("gain_margin_full_pre_over_b1", "Full Competitive Margin (+4b)", PALETTE["green_3"], +1.5),
        ("gain_kb_extra_jpeg_q75_over_b1", "KB: Extra JPEG q=75 (+~5kb)", PALETTE["red_strong"], +2.5),
    ]

    all_vals_c = [0.0]
    for fkey, lbl, col, offset in bars_spec:
        vals = [
            float(s3["suites"][sn]["factorial_2x2_decomposition_nats"][fkey])
            for sn, _ in suites_c
        ]
        all_vals_c.extend(vals)
        ax.bar(x_c + offset * w_c, vals, width=w_c, color=col, label=lbl)

    ax.axhline(0.0, color=PALETTE["neutral"], linestyle="--", linewidth=1.0)
    ylo_c, yhi_c = min(all_vals_c), max(all_vals_c)
    span_c = max(0.04, yhi_c - ylo_c)
    ax.set_ylim(ylo_c - 0.15 * span_c, yhi_c + 0.42 * span_c)
    ax.set_xticks(x_c)
    ax.set_xticklabels([lbl for _, lbl in suites_c])
    ax.set_ylabel("Log-Loss Gain over B1_VisualOnly (nats, >0 better)")
    ax.set_title("C. 50%-Query-Balanced 2x2 Pre-Crop vs Pre-JPEG Ablation (R16 Follow-Up)")
    ax.legend(loc="upper right", ncol=2, fontsize=7.4)

    # -------------------------------------------------------------------------
    # Panel D: EXP-R17-03 AUROC Frontier & Cross-Dataset Zero-Shot Transfer
    # -------------------------------------------------------------------------
    ax = axes[1, 1]
    suites_d = [
        ("coco_clip_indomain", "COCO\nCLIP"),
        ("oid_clip_indomain", "OpenImages\nCLIP"),
        ("cross_coco_to_oid_clip", "Zero-Shot\nCOCO->OID CLIP"),
        ("cross_coco_to_oid_siglip2", "Zero-Shot\nCOCO->OID SigLIP2"),
    ]
    x_d = np.arange(len(suites_d))
    w_d = 0.16

    auroc_spec = [
        ("b0_text_prior_0bit", "B0: Text Query Prior (0b, 50% exact)", PALETTE["neutral"], -2.0),
        ("pure4b_cell11_full_pre", "Pure 4-Bit Cell 11 (4b, 0 img bytes!)", PALETTE["teal"], -1.0),
        ("b1_visual_only_0bit", "B1: Visual JPEG q=55 (~25 kb)", PALETTE["red_strong"], 0.0),
        ("vis_plus_cell01_iso_pre_4b", "Vis + Cell 01 Iso-PreJPEG (+4b)", PALETTE["gold"], +1.0),
        ("vis_plus_cell11_full_pre_4b", "Vis + Cell 11 Full-PreJPEG (+4b)", PALETTE["blue_main"], +2.0),
    ]

    for akey, lbl, col, offset in auroc_spec:
        vals = [100.0 * float(s3["suites"][sn]["auroc_table"][akey]) for sn, _ in suites_d]
        ax.bar(x_d + offset * w_d, vals, width=w_d, color=col, label=lbl)

    ax.axhline(50.0, color=PALETTE["neutral"], linestyle="--", linewidth=1.0)
    ax.set_ylim(42.0, 103.0)
    ax.set_xticks(x_d)
    ax.set_xticklabels([lbl for _, lbl in suites_d])
    ax.set_ylabel("Exact Binary AUROC (%)")
    ax.set_title("D. Zero-Prior-Confound AUROC & Cross-Dataset Zero-Shot Transfer")
    ax.legend(loc="upper right", ncol=1, fontsize=7.6)

    out_dir = REPO_ROOT / "rounds" / "round17" / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_p = out_dir / "fig_r17_diagnostic_mechanism.pdf"
    png_p = out_dir / "fig_r17_diagnostic_mechanism.png"
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print("SAVED_R17_DIAGNOSTIC_FIGURE:", pdf_p, png_p)


if __name__ == "__main__":
    main()
