#!/usr/bin/env python3
r"""Publication-grade 4-panel diagnostic figure for Round R022 (`plot_r022_diagnostic.py`).

Follows `scientific-figure-making` (`figures4papers`) house style:
  - Minimalist high-contrast layout (`axes.spines.top = False`, `axes.spines.right = False`, `axes.linewidth = 1.8`)
  - Semantic palette (`#0F4D92` primary blue, `#3775BA` secondary blue, `#2E8B57`/`#8BCF8B` green positives,
    `#B64342`/`#E9A6A1` red comparators, `#6E6E6E` neutral baselines)
  - Exports both `300 DPI` PNG and editable vector PDF (`pdf.fonttype = 42`).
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
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.linewidth": 1.6,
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
C_RED_LIGHT = "#E5989B"
C_GOLD = "#C88A00"
C_PURPLE = "#7B4F9D"
C_GRAY_DARK = "#4D4D4D"
C_GRAY_LIGHT = "#BDBDBD"


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    exp1 = json.loads((ROUND_DIR / "exp1_whole_plate_hybrid_and_mbr" / "results" / "dev_summary.json").read_text(encoding="utf-8"))
    exp2 = json.loads((ROUND_DIR / "exp2_wyner_ziv_and_entropy_gated_diffusion" / "results" / "dev_summary.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(16.2, 10.6))
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    # -----------------------------------------------------------------------
    # Panel (a): EXP1 Exact-Match vs Slot Top-1 Frontier & Zero-Bit MBR Shift
    # -----------------------------------------------------------------------
    b24_c0 = exp1["budgets"]["B24"]["C0_AWGN"]["arms"]
    b16_c1 = exp1["budgets"]["B16"]["C1_Fading_BurstErasure"]["arms"]

    pts_spec = [
        ("W0_PureAnalog_WholePlate_Gen", "W0 Analog", C_GRAY_LIGHT, "o"),
        ("W1b_Pos1_4Bit_8D", "W1b Pos1", C_GRAY_DARK, "s"),
        ("W2_R021_TwoDigits_Independent84_16D", "W2 2x[8,4]", "#8C6D46", "^"),
        ("W5_Hamming127_PurePrefix_12D", "W5 [12,7] Pref", C_GOLD, "v"),
        ("W6_NR16_PurePrefix_16D", "W6 NR16 Pref", C_PURPLE, "D"),
        ("W4b_GF16_Coset_8D", "W4b GF(16)", C_RED_DARK, "P"),
        ("H2_Hybrid127_Anchor4_GF8Parity3_12D", "H2 [12,7] 4+3", C_BLUE_MID, "X"),
        ("H3_HybridNR16_Anchor4_GF16Parity4_16D", "H3 NR16 4+4 (dLev>=2)", C_BLUE_DARK, "*"),
        ("C3_ControlNR16_DoubleGF16_MDS_16D", "C3 NR16 RS2 (dPad>=3)", C_GREEN_DARK, "h"),
    ]

    for ak, lbl, col, mk in pts_spec:
        r24 = b24_c0[ak]
        r16 = b16_c1[ak]
        sz = 125 if mk == "*" else 78
        ax_a.scatter(r24["mbr_slot_top1_pct"], r24["mbr_exact_match_pct"], color=col, marker=mk, s=sz, edgecolor="black", linewidth=0.7, zorder=4, label=lbl)
        ax_a.scatter(r16["mbr_slot_top1_pct"], r16["mbr_exact_match_pct"], color=col, marker=mk, s=sz * 0.78, edgecolor="black", linewidth=0.6, alpha=0.72, zorder=3)

        # Draw MAP -> MBR decision shift arrow on coset/hybrid codes where shift >= 0.8 pp
        for r_cur, lw_a in ((r24, 1.4), (r16, 1.1)):
            dx = r_cur["mbr_slot_top1_pct"] - r_cur["map_slot_top1_pct"]
            dy = r_cur["mbr_exact_match_pct"] - r_cur["map_exact_match_pct"]
            if abs(dx) >= 0.8 or abs(dy) >= 0.8:
                ax_a.scatter(r_cur["map_slot_top1_pct"], r_cur["map_exact_match_pct"], facecolors="none", edgecolors=col, marker=mk, s=46, linewidth=1.0, zorder=2)
                ax_a.annotate(
                    "",
                    xy=(r_cur["mbr_slot_top1_pct"], r_cur["mbr_exact_match_pct"]),
                    xytext=(r_cur["map_slot_top1_pct"], r_cur["map_exact_match_pct"]),
                    arrowprops=dict(arrowstyle="->", color=col, lw=lw_a, ls="--"),
                )

    # Also plot B=24 pure-digital 24+0 full-string reference W7 at B=24 C0!
    if "W7_Poly24_14_FullString_24D" in b24_c0:
        rw7 = b24_c0["W7_Poly24_14_FullString_24D"]
        ax_a.scatter(
            rw7["mbr_slot_top1_pct"], rw7["mbr_exact_match_pct"],
            color="#222222", marker="p", s=86, edgecolor="black", linewidth=0.8, zorder=4, label="W7 [24,14] (24+0)",
        )

    ax_a.set_xlabel("Deployable Slot Top-1 Accuracy (%) [Hollow -> Filled = MAP -> MBR]")
    ax_a.set_ylabel("Whole-Plate Exact-Match Accuracy (%)")
    ax_a.set_title("(a) EXP1 Whole-Plate Accuracy Trade-off (Upper: B=24 C0; Lower: B=16 C1)")
    ax_a.grid(True, linestyle=":", alpha=0.35)
    ax_a.legend(loc="upper left", fontsize=8.4, ncol=2)

    # -----------------------------------------------------------------------
    # Panel (b): EXP1 Process-Isolated Blind Pixel Slot Top-1 (B=16 & B=24, C1)
    # -----------------------------------------------------------------------
    bar_arms = [
        ("W0_PureAnalog_WholePlate_Gen", "W0\nAnalog", C_GRAY_LIGHT),
        ("W2_R021_TwoDigits_Independent84_16D", "W2\n2x[8,4]", "#D4B483"),
        ("W4b_GF16_Coset_8D", "W4b\nGF(16)", C_RED_LIGHT),
        ("W5_Hamming127_PurePrefix_12D", "W5\n[12,7]", "#F2D08A"),
        ("W6_NR16_PurePrefix_16D", "W6\nNR Pref", "#C9B3DC"),
        ("H1_Hybrid84_Anchor2_GF4Tail2_8D", "H1\n[8,4]2+2", "#9EC5E8"),
        ("H2_Hybrid127_Anchor4_GF8Parity3_12D", "H2\n[12,7]4+3", C_BLUE_MID),
        ("H3_HybridNR16_Anchor4_GF16Parity4_16D", "H3\nNR 4+4", C_BLUE_DARK),
        ("C3_ControlNR16_DoubleGF16_MDS_16D", "C3\nNR RS2", C_GREEN_LIGHT),
        ("H4a_Switched84_NormEntropy_1BitBilled_8D", "H4a\n1b-Sw", C_GREEN_DARK),
    ]
    x_pos = np.arange(len(bar_arms))
    w_bar = 0.36
    b16_c0_arms = exp1["budgets"]["B16"]["C0_AWGN"]["arms"]
    b24_c1_arms = exp1["budgets"]["B24"]["C1_Fading_BurstErasure"]["arms"]

    vals_16 = [b16_c0_arms[k]["isolated_blind_pixel_slot_top1_pct"] for k, _, _ in bar_arms]
    err16_lo = [vals_16[i] - b16_c0_arms[bar_arms[i][0]]["isolated_blind_pixel_slot_ci95_lo"] for i in range(len(bar_arms))]
    err16_hi = [b16_c0_arms[bar_arms[i][0]]["isolated_blind_pixel_slot_ci95_hi"] - vals_16[i] for i in range(len(bar_arms))]

    vals_24 = [b24_c1_arms[k]["isolated_blind_pixel_slot_top1_pct"] for k, _, _ in bar_arms]
    err24_lo = [vals_24[i] - b24_c1_arms[bar_arms[i][0]]["isolated_blind_pixel_slot_ci95_lo"] for i in range(len(bar_arms))]
    err24_hi = [b24_c1_arms[bar_arms[i][0]]["isolated_blind_pixel_slot_ci95_hi"] - vals_24[i] for i in range(len(bar_arms))]

    ax_b.bar(x_pos - w_bar / 2, vals_16, width=w_bar, color=[c for _, _, c in bar_arms], edgecolor="black", linewidth=1.0, alpha=0.65, yerr=[err16_lo, err16_hi], capsize=2.2, label="B=16 C0_AWGN")
    ax_b.bar(x_pos + w_bar / 2, vals_24, width=w_bar, color=[c for _, _, c in bar_arms], edgecolor="black", linewidth=1.0, hatch="//", yerr=[err24_lo, err24_hi], capsize=2.2, label="B=24 C1_Fading+Burst")
    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels([l for _, l, _ in bar_arms], fontsize=8.6)
    ax_b.set_ylabel("Process-Isolated Blind Pixel Slot Top-1 (%)")
    ax_b.set_ylim(max(0.0, min(vals_16 + vals_24) - 8.0), max(vals_16 + vals_24) + 7.5)
    ax_b.set_title("(b) EXP1 Uncoupled Process-Isolated Blind Pixel Legibility (95% CI)")
    ax_b.legend(loc="upper left", fontsize=9.2)
    ax_b.grid(True, axis="y", linestyle=":", alpha=0.35)

    # -----------------------------------------------------------------------
    # Panel (c): EXP2 Wyner-Ziv High-Ambiguity (678 Slots) Crossover (C1)
    # -----------------------------------------------------------------------
    wz_order = ["WZ0_None", "WZ1_WeakOrthoVert", "WZ2_MatchedOrthoVert"]
    wz_x = np.array([0, 1, 2], dtype=np.float64)
    wz_cls = exp2["wz_classification_results"]

    series_c = [
        ("D1_Hard4Bit_CalibratedJoint_8p8", "D1 Hard4b JointWZ (8+8)", C_RED_DARK, "s", "-"),
        ("D1_NR16_FullDigital_Hard10_16p0", "D1 NR16 Hard10 (16+0)", C_GRAY_DARK, "^", "--"),
        ("P2_Hamming16_UnorderedPair_8p8", "P2 Unordered Pair (8+8)", C_GOLD, "D", "-."),
        ("D3b_Hamming16_ConfSplit_8p8", "D3b Ordered ConfSplit (8+8)", C_BLUE_MID, "o", "-"),
        ("D2c_SoftHammingSuperpos_8p8", "D2c Soft Hamming (8+8)", C_GREEN_DARK, "v", "-"),
        ("Q8_NR16_FullDigital_OrderedPairConf190_16p0", "Q8 NR16 OrdPair+Conf (16+0)", C_BLUE_DARK, "*", "-"),
    ]
    for ak, lbl, col, mk, ls in series_c:
        ys = [wz_cls[w]["C1_Fading_BurstErasure"]["arms"][ak]["high_src_ambiguity_top1_pct"] for w in wz_order]
        ax_c.plot(wz_x, ys, color=col, marker=mk, linestyle=ls, linewidth=2.1, markersize=8.5 if mk == "*" else 6.8, label=lbl)
        # Plot matched-accuracy SAME-AXIS horizontal control at x = 2.28 as open marker!
        y_same = wz_cls["WZ2_MatchedSameAxisHoriz"]["C1_Fading_BurstErasure"]["arms"][ak]["high_src_ambiguity_top1_pct"]
        ax_c.scatter([2.30], [y_same], facecolors="none", edgecolors=col, marker=mk, s=75, linewidth=1.6, zorder=5)

    ax_c.axvline(2.15, color="#999999", linestyle=":", linewidth=1.1)
    ax_c.set_xticks([0.0, 1.0, 2.0, 2.30])
    ax_c.set_xticklabels(["WZ0\n(No WZ)", "WZ1\n(Weak Ortho\n~55%)", "WZ2_Ortho\n(Matched\n~72%)", "WZ2_Same\n(Collinear\nControl)"], fontsize=8.8)
    ax_c.set_ylabel("High-Ambiguity (678 Slots) Top-1 Acc (%) [C1]")
    ax_c.set_title("(c) EXP2 Degraded-Source WZ Crossover (C1; Open = Same-Axis Control)")
    ax_c.grid(True, linestyle=":", alpha=0.35)
    ax_c.legend(loc="upper left", fontsize=8.4)

    # -----------------------------------------------------------------------
    # Panel (d): EXP2 C1 High-Ambiguity Hallucination vs Confident-Correct (G0..G6)
    # -----------------------------------------------------------------------
    u_star = exp2["dev_cal_selected_8p8_uncertainty_representative"]["selected_arm"]
    u_short = u_star.split("_")[0]
    rend_wz2_c1 = exp2["generative_rendering_results"]["WZ2_MatchedOrthoVert"]["C1_Fading_BurstErasure"]
    u_pols = rend_wz2_c1[u_star]
    d1_pols = rend_wz2_c1["D1_Hard4Bit_CalibratedJoint_8p8"]

    pol_list = [
        ("G0_StaticGamma1", "G0 Static(1.0)", C_RED_DARK, "s"),
        ("G1_TunedConstantGamma", "G1 Const*", C_GOLD, "^"),
        ("G2_CSIGated_Gamma", "G2 CSI-Gate", C_GRAY_DARK, "v"),
        ("G3_EntropyGated_Gamma", "G3 Entropy-Gate", C_BLUE_DARK, "*"),
        ("G4_MaxProbGated_Gamma", "G4 MaxProb-Gate", C_BLUE_MID, "o"),
        ("G5_MarginGated_Gamma", "G5 Margin-Gate", C_PURPLE, "D"),
        ("G6_ConvexLatentBlend", "G6 Latent-Blend", C_GREEN_DARK, "P"),
    ]

    for pk, plbl, col, mk in pol_list:
        ru = u_pols[pk]
        rd = d1_pols[pk]
        sz = 140 if mk == "*" else 82
        ax_d.scatter(ru["halluc_tau85_ambig_pct"], ru["conf_ok_tau85_ambig_pct"], color=col, marker=mk, s=sz, edgecolor="black", linewidth=0.8, zorder=4, label=f"{u_short}+{plbl}")
        ax_d.scatter(rd["halluc_tau85_ambig_pct"], rd["conf_ok_tau85_ambig_pct"], facecolors="none", edgecolors=col, marker=mk, s=sz * 0.72, linewidth=1.5, zorder=3)

    ax_d.set_xlabel("Confident-Wrong Pixel Hallucination R_halluc(0.85) (%) [Lower = Safer]")
    ax_d.set_ylabel("Confident-Correct Pixel Coverage R_conf_ok(0.85) (%) [Higher = Better]")
    ax_d.set_title(f"(d) EXP2 C1 WZ2_Ortho Pixel Safety Trade-off (Filled={u_short}, Open=D1)")
    ax_d.grid(True, linestyle=":", alpha=0.35)
    ax_d.legend(loc="best", fontsize=8.3, ncol=2)

    fig.tight_layout(pad=1.6)
    png_p = FIG_DIR / "fig_r022_diagnostic.png"
    pdf_p = FIG_DIR / "fig_r022_diagnostic.pdf"
    fig.savefig(png_p, dpi=300, facecolor="white")
    fig.savefig(pdf_p, facecolor="white")
    plt.close(fig)
    print(f"[R022 FIGURE SAVED] {png_p} ({png_p.stat().st_size} B) & {pdf_p} ({pdf_p.stat().st_size} B)")


if __name__ == "__main__":
    main()
