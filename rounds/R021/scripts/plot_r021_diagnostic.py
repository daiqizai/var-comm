#!/usr/bin/env python3
r"""Render R021 4-Panel Publication Diagnostic Figure (`fig_r021_diagnostic.{png,pdf}`).

Reads strictly from machine-readable `R021` JSON summaries (`allow_nan=False` verified):
  - `rounds/R021/exp1_whole_plate_joint_confusion_syndrome/results/dev_summary.json`
  - `rounds/R021/exp2_degraded_source_soft_confusion_quotient/results/dev_summary.json`
  - `rounds/R021/results/r021_theory_and_codebooks.json`
Follows `figures4papers` house style (clean top/right spine removal, high-contrast semantic palette,
`300 DPI` PNG + vector PDF, non-overlapping annotations).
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
EXP1_JSON = ROUND_DIR / "exp1_whole_plate_joint_confusion_syndrome" / "results" / "dev_summary.json"
EXP2_JSON = ROUND_DIR / "exp2_degraded_source_soft_confusion_quotient" / "results" / "dev_summary.json"
FIG_DIR = ROUND_DIR / "figures"


def main() -> None:
    s1 = json.loads(EXP1_JSON.read_text(encoding="utf-8"))
    s2 = json.loads(EXP2_JSON.read_text(encoding="utf-8"))
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.linewidth": 1.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 9.3,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 8.8,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "svg.fonttype": "none",
    })

    BLUE_MAIN = "#0F4D92"
    BLUE_SEC = "#3775BA"
    TEAL = "#2B8C96"
    GREEN_STRONG = "#3C8D40"
    RED_STRONG = "#B64342"
    ORANGE = "#D97724"
    VIOLET = "#7B4F9D"
    GRAY_DARK = "#4D4D4D"
    GRAY_LIGHT = "#9E9E9E"

    fig, axes = plt.subplots(2, 2, figsize=(15.6, 10.8))
    fig.subplots_adjust(hspace=0.34, wspace=0.25, left=0.06, right=0.98, top=0.92, bottom=0.09)
    fig.suptitle(
        "R021 (Instance B Round 2): Whole-Plate Ultra-Low-Budget Syndromes vs Joint Codes & Degraded-Source Uncertainty Coding",
        fontsize=13.2,
        fontweight="bold",
        y=0.972,
    )

    # -----------------------------------------------------------------------
    # Panel (a): EXP1 Whole-Plate B_plate=16 Exact-Match (%) across C0 & C1
    # -----------------------------------------------------------------------
    ax = axes[0, 0]
    exp1_order = [
        ("W0_PureAnalog_WholePlate_Gen", "W0\nAnalog"),
        ("W1a_Truncated_Pos0_4Bit", "W1a\nPos0"),
        ("W1b_Truncated_Pos1_4Bit", "W1b\nPos1"),
        ("W2_TwoDigits_Independent84", "W2\n2x[8,4]"),
        ("W4a_Arithmetic_Mod16_PolyHash", "W4a\nMod16"),
        ("W4b_GF16_FixedChecksum", "W4b\nGF(16)"),
        ("P1a_GF16_MaxMin_PostChannelSyndrome", "P1a\nGF-Opt"),
        ("P1b_PosMaxCut_QuotientSyndrome", "P1b\nPosPerm"),
        ("W5_Hamming127_LengthAware", "W5\n[12,7]"),
        ("W6_NordstromRobinson16_LengthAware", "W6\nNR256"),
    ]
    x = np.arange(len(exp1_order))
    w = 0.37
    b16_c0 = s1["budgets"]["B16"]["C0_AWGN"]["arms"]
    b16_c1 = s1["budgets"]["B16"]["C1_Fading_BurstErasure"]["arms"]

    c0_em = [b16_c0[k]["exact_match_pct"] for k, _ in exp1_order]
    c0_lo = [b16_c0[k]["exact_match_pct"] - b16_c0[k]["exact_match_ci95_lo"] for k, _ in exp1_order]
    c0_hi = [b16_c0[k]["exact_match_ci95_hi"] - b16_c0[k]["exact_match_pct"] for k, _ in exp1_order]

    c1_em = [b16_c1[k]["exact_match_pct"] for k, _ in exp1_order]
    c1_lo = [b16_c1[k]["exact_match_pct"] - b16_c1[k]["exact_match_ci95_lo"] for k, _ in exp1_order]
    c1_hi = [b16_c1[k]["exact_match_ci95_hi"] - b16_c1[k]["exact_match_pct"] for k, _ in exp1_order]

    ax.bar(x - w / 2, c0_em, width=w, color=BLUE_SEC, edgecolor="black", linewidth=0.9, label="C0 AWGN (B=16 uses)")
    ax.errorbar(x - w / 2, c0_em, yerr=[c0_lo, c0_hi], fmt="none", ecolor="black", elinewidth=1.0, capsize=2.2)
    ax.bar(x + w / 2, c1_em, width=w, color=RED_STRONG, edgecolor="black", linewidth=0.9, label="C1 Fading + 25% Burst (B=16)")
    ax.errorbar(x + w / 2, c1_em, yerr=[c1_lo, c1_hi], fmt="none", ecolor="black", elinewidth=1.0, capsize=2.2)

    top16_c1 = s1["budgets"]["B16"]["C1_Fading_BurstErasure"]["analog_top16_string_coverage_diagnostics"]["8pHalf_vis_branch_top16_posterior_mass_pct"]
    ax.axhline(top16_c1, color=GRAY_DARK, linestyle="--", linewidth=1.2, label=f"C1 8D-Vis Top-16 String Mass ({top16_c1:.1f}%)")

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in exp1_order], fontsize=8.5)
    ax.set_ylabel("Full-Plate Exact-Match (%)")
    ax.set_title("(a) EXP1 Whole-Plate B=16 (Zero-BBox, Unknown Length L)")
    ymax_a = max(max(c0_em), top16_c1) + 12.0
    ax.set_ylim(0.0, min(100.0, ymax_a))
    ax.grid(axis="y", linestyle=":", alpha=0.35)
    ax.legend(loc="upper left", ncol=1)

    # -----------------------------------------------------------------------
    # Panel (b): EXP1 Side-Information Crossover Across B_plate in {12, 16, 24}
    # -----------------------------------------------------------------------
    ax = axes[0, 1]
    curve_specs = [
        ("W0_PureAnalog_WholePlate_Gen", "W0 PureAnalog (0+B)", GRAY_DARK, "o", "-"),
        ("W1b_Truncated_Pos1_4Bit", "W1b Pos-1 4Bit (8+(B-8))", ORANGE, "^", "--"),
        ("W4b_GF16_FixedChecksum", "W4b GF(16) Checksum (8+(B-8))", TEAL, "s", "--"),
        ("P1a_GF16_MaxMin_PostChannelSyndrome", "P1a Post-Ch GF(16) (8+(B-8))", BLUE_MAIN, "D", "-"),
        ("W5_Hamming127_LengthAware", "W5 [12,7,4] LenAware (12+(B-12))", GREEN_STRONG, "P", "-"),
        ("W6_NordstromRobinson16_LengthAware", "W6 Nordstrom-Robinson (16+(B-16))", VIOLET, "X", "-."),
    ]
    for arm_k, label, col, mk, ls in curve_specs:
        bs_used, ys_c0, ys_c1 = [], [], []
        for b_val in (12, 16, 24):
            a_c0 = s1["budgets"][f"B{b_val}"]["C0_AWGN"]["arms"]
            a_c1 = s1["budgets"][f"B{b_val}"]["C1_Fading_BurstErasure"]["arms"]
            if arm_k in a_c0:
                bs_used.append(b_val)
                ys_c0.append(a_c0[arm_k]["exact_match_pct"])
                ys_c1.append(a_c1[arm_k]["exact_match_pct"])
        ax.plot(bs_used, ys_c0, color=col, marker=mk, linestyle=ls, linewidth=2.1, markersize=6.8, label=f"{label} [C0]")
        if arm_k in ("P1a_GF16_MaxMin_PostChannelSyndrome", "W6_NordstromRobinson16_LengthAware", "W0_PureAnalog_WholePlate_Gen"):
            ax.plot(bs_used, ys_c1, color=col, marker=mk, linestyle=":", linewidth=1.5, markersize=5.5, markerfacecolor="white", alpha=0.85)

    w7_c0 = s1["budgets"]["B24"]["C0_AWGN"]["arms"]["W7_FullString_24_14_d5"]["exact_match_pct"]
    w7_c1 = s1["budgets"]["B24"]["C1_Fading_BurstErasure"]["arms"]["W7_FullString_24_14_d5"]["exact_match_pct"]
    ax.scatter([24], [w7_c0], color=RED_STRONG, marker="*", s=145, zorder=5, label=f"W7 [24,14,5] All-Digital (C0={w7_c0:.1f}%, C1={w7_c1:.1f}%)")
    ax.scatter([24], [w7_c1], color=RED_STRONG, marker="*", s=115, facecolor="white", linewidth=1.5, zorder=5)

    ax.set_xticks([12, 16, 24])
    ax.set_xticklabels(["B = 12 uses\n(4D vis in 8+4)", "B = 16 uses\n(8D vis in 8+8)", "B = 24 uses\n(16D vis in 8+16)"])
    ax.set_xlim(10.8, 25.4)
    ax.set_ylim(4.0, 58.0)
    ax.set_ylabel("Full-Plate Exact-Match (%)")
    ax.set_title("(b) EXP1 Side-Info Crossover Across Plate Budget (Solid=C0, Open-Dot=C1)")
    ax.grid(True, linestyle=":", alpha=0.35)
    ax.legend(loc="upper left", fontsize=7.8)

    # -----------------------------------------------------------------------
    # Panel (c): EXP2 Degraded Blurred Source High-Ambiguity Accuracy (%)
    # -----------------------------------------------------------------------
    ax = axes[1, 0]
    exp2_order = [
        ("D0_PureAnalog16_CSIMAP", "D0\nAnalog16"),
        ("D1_Hard4Bit_FairMAP_8p8", "D1\nHard 4b"),
        ("D2a_SoftProbabilityPCA_8p8", "D2a\nProbPCA"),
        ("D2c_SoftHammingSuperposition_8p8", "D2c\nSoftHam"),
        ("D3a_Hamming11_AmbiguityFlag_8p8", "D3a\n1-Flag"),
        ("D3b_Hamming16_ConfidenceSplit_8p8", "D3b\nConfSplit"),
        ("D3c_Hamming16_PosteriorVQ_8p8", "D3c\n16-KLVQ"),
        ("P2_Hamming16_SingletonPlus6Pairs_8p8", "P2\n10+6Pairs"),
    ]
    x2 = np.arange(len(exp2_order))
    e2_c0 = s2["channels"]["C0_AWGN"]["arms"]
    e2_c1 = s2["channels"]["C1_Fading_BurstErasure"]["arms"]

    a0 = [e2_c0[k]["high_src_ambiguity_top1_pct"] for k, _ in exp2_order]
    a0_lo = [e2_c0[k]["high_src_ambiguity_top1_pct"] - e2_c0[k]["high_src_ambiguity_ci95_lo"] for k, _ in exp2_order]
    a0_hi = [e2_c0[k]["high_src_ambiguity_ci95_hi"] - e2_c0[k]["high_src_ambiguity_top1_pct"] for k, _ in exp2_order]

    a1 = [e2_c1[k]["high_src_ambiguity_top1_pct"] for k, _ in exp2_order]
    a1_lo = [e2_c1[k]["high_src_ambiguity_top1_pct"] - e2_c1[k]["high_src_ambiguity_ci95_lo"] for k, _ in exp2_order]
    a1_hi = [e2_c1[k]["high_src_ambiguity_ci95_hi"] - e2_c1[k]["high_src_ambiguity_top1_pct"] for k, _ in exp2_order]

    ax.bar(x2 - w / 2, a0, width=w, color=BLUE_SEC, edgecolor="black", linewidth=0.9, label="C0 AWGN (Ambiguous Src Slots)")
    ax.errorbar(x2 - w / 2, a0, yerr=[a0_lo, a0_hi], fmt="none", ecolor="black", elinewidth=1.0, capsize=2.2)
    ax.bar(x2 + w / 2, a1, width=w, color=RED_STRONG, edgecolor="black", linewidth=0.9, label="C1 Fading + Burst (Ambiguous Src)")
    ax.errorbar(x2 + w / 2, a1, yerr=[a1_lo, a1_hi], fmt="none", ecolor="black", elinewidth=1.0, capsize=2.2)

    blur_src_acc = s2["degraded_source_calibration_and_health"]["dev_eval_blurred_Reader_R001_top1_pct"]
    ax.set_xticks(x2)
    ax.set_xticklabels([lbl for _, lbl in exp2_order], fontsize=8.8)
    ax.set_ylabel("10-Class Top-1 on High-Ambiguity Slots (%)")
    ax.set_title(f"(c) EXP2 Degraded Blurred Source (A_src={blur_src_acc:.1f}%, Zero Clean Bypass)")
    ymin_c = max(0.0, min(min(a0), min(a1)) - 10.0)
    ymax_c = min(100.0, max(max(a0), max(a1)) + 11.0)
    ax.set_ylim(ymin_c, ymax_c)
    ax.grid(axis="y", linestyle=":", alpha=0.35)
    ax.legend(loc="upper left")

    # -----------------------------------------------------------------------
    # Panel (d): EXP2 Pixel Hallucination R_halluc(0.85) vs Confident Correct Coverage
    # -----------------------------------------------------------------------
    ax = axes[1, 1]
    pts_spec = [
        ("D0_PureAnalog16_CSIMAP", "D0 Analog16", GRAY_LIGHT, "o"),
        ("D1_Hard4Bit_FairMAP_8p8", "D1 Hard 4-Bit", ORANGE, "s"),
        ("D2a_SoftProbabilityPCA_8p8", "D2a SoftProb PCA", GREEN_STRONG, "^"),
        ("D2c_SoftHammingSuperposition_8p8", "D2c SoftHamming", TEAL, "v"),
        ("D3a_Hamming11_AmbiguityFlag_8p8", "D3a 1-Flag (11w)", "#C23B78", "h"),
        ("D3b_Hamming16_ConfidenceSplit_8p8", "D3b ConfSplit (Ordered)", VIOLET, "P"),
        ("D3c_Hamming16_PosteriorVQ_8p8", "D3c 16-Word KL-VQ", RED_STRONG, "X"),
        ("P2_Hamming16_SingletonPlus6Pairs_8p8", "P2 10+6 Pairs (Unordered)", BLUE_MAIN, "D"),
    ]
    offsets_lbl = {
        "D0_PureAnalog16_CSIMAP": (-22, 8),
        "D1_Hard4Bit_FairMAP_8p8": (6, 4),
        "D2a_SoftProbabilityPCA_8p8": (6, 4),
        "D2c_SoftHammingSuperposition_8p8": (-26, 4),
        "D3a_Hamming11_AmbiguityFlag_8p8": (-24, 6),
        "D3b_Hamming16_ConfidenceSplit_8p8": (-26, 4),
        "D3c_Hamming16_PosteriorVQ_8p8": (7, -6),
        "P2_Hamming16_SingletonPlus6Pairs_8p8": (-22, -11),
    }
    for arm_k, label, col, mk in pts_spec:
        r_c0 = e2_c0[arm_k]
        r_c1 = e2_c1[arm_k]
        hx0, cy0 = r_c0["halluc_tau85_ambig_pct"], r_c0["confident_correct_tau85_ambig_pct"]
        hx1, cy1 = r_c1["halluc_tau85_ambig_pct"], r_c1["confident_correct_tau85_ambig_pct"]
        ax.scatter([hx0], [cy0], color=col, marker=mk, s=78, edgecolor="black", linewidth=0.8, label=f"{label}")
        ax.scatter([hx1], [cy1], color=col, marker=mk, s=78, facecolor="none", linewidth=1.6)
        ax.plot([hx0, hx1], [cy0, cy1], color=col, linestyle=":", linewidth=1.1, alpha=0.75)
        dx, dy = offsets_lbl[arm_k]
        ax.annotate(arm_k.split("_")[0], (hx0, cy0), textcoords="offset points", xytext=(dx, dy), fontsize=8.2, color=col, fontweight="bold")

    ax.set_xlim(34.2, 49.6)
    ax.set_ylim(8.0, 20.4)
    ax.set_xlabel("High-Conf. Wrong Pixel Hallucination R_halluc(0.85) on Ambig. Slots (%) [Lower=Safer]", fontsize=9.6)
    ax.set_ylabel("Confident Correct Pixel Coverage R_conf_ok(0.85) (%)")
    ax.set_title("(d) EXP2 Pixel Hallucination vs Legible Truth (Filled=C0, Open=C1)")
    ax.grid(True, linestyle=":", alpha=0.35)
    ax.legend(loc="upper right", fontsize=7.9, ncol=2)

    png_p = FIG_DIR / "fig_r021_diagnostic.png"
    pdf_p = FIG_DIR / "fig_r021_diagnostic.pdf"
    fig.savefig(png_p, dpi=300)
    fig.savefig(pdf_p)
    plt.close(fig)
    print(f"[R021 FIGURE PASS] Saved {png_p} and {pdf_p}")


if __name__ == "__main__":
    main()
