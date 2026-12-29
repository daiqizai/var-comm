#!/usr/bin/env python3
r"""Generate publication-grade 4-panel diagnostic figure for `R020` (Instance B Round 1):
`rounds/R020/figures/fig_r020_diagnostic.{png,pdf}` following `scientific-figure-making` conventions,
with zero title/legend/marker overlap verified by visual inspection.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROUND_DIR = Path(__file__).resolve().parents[1]

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_2": "#AADCA9",
    "green_3": "#58A758",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral": "#B8B8B8",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "amber": "#D9822B",
}


@dataclass(frozen=True)
class FigureStyle:
    font_size: int = 10
    axes_linewidth: float = 1.5
    font_family: tuple[str, ...] = ("DejaVu Sans", "Helvetica", "Arial", "sans-serif")


def apply_publication_style(style: FigureStyle) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": list(style.font_family),
        "font.size": style.font_size,
        "axes.titlesize": style.font_size + 1.0,
        "axes.titleweight": "bold",
        "axes.labelsize": style.font_size + 0.5,
        "axes.linewidth": style.axes_linewidth,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": style.font_size - 0.5,
        "ytick.labelsize": style.font_size - 0.5,
        "legend.frameon": False,
        "legend.fontsize": style.font_size - 1.3,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def main() -> None:
    apply_publication_style(FigureStyle())

    reaudit = json.loads(
        (ROUND_DIR / "exp1_legacy_svhn_forensic_reaudit" / "results" / "reaudit_summary.json").read_text(encoding="utf-8")
    )
    exp2 = json.loads(
        (ROUND_DIR / "exp2_natural_multidigit_conflict_and_bipartition" / "results" / "dev_summary.json").read_text(encoding="utf-8")
    )

    fig, axes = plt.subplots(2, 2, figsize=(14.8, 10.2))
    fig.subplots_adjust(hspace=0.34, wspace=0.26, left=0.06, right=0.94, top=0.91, bottom=0.08)

    # ------------------------------------------------------------------
    # Panel (a): Legacy R004 Holdout C1 Forensic Slot Ledger & Reversal
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    hc1 = reaudit["exact_fading_erasure_and_awgn_slot_ledgers"]["holdout_svhn_confirm_C1_fading_erasure"]
    g2 = hc1["OrigGen_gamma2"]
    d64 = hc1["Digital_64bit"]
    cats_a = ["Conflict (X=+1)\n[n=360, 55.8% S=0]", "Normal (X=-1)\n[n=1,432]", "10-Class Top-1\n[n=1,792]", "2-Choice Binary\n[n=1,792]"]
    vals_g2 = [
        g2["acc_10way_conflict_pct"],
        g2["acc_10way_normal_pct"],
        g2["acc_10way_total_pct"],
        g2["acc_2way_total_pct"],
    ]
    vals_d64 = [
        d64["acc_10way_conflict_pct"],
        d64["acc_10way_normal_pct"],
        d64["acc_10way_total_pct"],
        d64["acc_2way_total_pct"],
    ]
    deltas_slots = [
        d64["correct_10way_conflict"] - g2["correct_10way_conflict"],
        d64["correct_10way_normal"] - g2["correct_10way_normal"],
        d64["correct_10way_total"] - g2["correct_10way_total"],
        d64["correct_2way_total"] - g2["correct_2way_total"],
    ]

    x_a = np.arange(len(cats_a))
    w = 0.34
    ax.bar(x_a - w / 2, vals_g2, width=w, color=PALETTE["red_strong"], alpha=0.88, label="OrigGen CFG (gamma=2, oracle 2-hot ctx)")
    ax.bar(x_a + w / 2, vals_d64, width=w, color=PALETTE["blue_main"], alpha=0.90, label="Digital 64-bit (no ctx in 10-way; pair in 2-way)")
    ax.axhline(
        hc1["context_favored_zero_channel_top1_pct"],
        color=PALETTE["amber"],
        ls="--",
        lw=1.6,
        label=f"0-Symbol Context-Only 10-Way ({hc1['context_favored_zero_channel_top1_pct']:.1f}%)",
    )
    for idx in range(len(cats_a)):
        top_y = max(vals_g2[idx], vals_d64[idx])
        ds = deltas_slots[idx]
        col = PALETTE["green_3"] if ds > 0 else PALETTE["red_strong"]
        ax.text(x_a[idx], top_y + 1.8, f"{ds:+d} slots", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=col)
    ax.set_xticks(x_a)
    ax.set_xticklabels(cats_a)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("(a) R004 C1 Re-Audit: +67/-342 Ledger & Ranking Reversal")
    ax.legend(loc="upper left", fontsize=8.4)
    ax.grid(axis="y", alpha=0.22, lw=0.8)

    # ------------------------------------------------------------------
    # Panel (b): DS-057 3-Tier Leakage Audit & Paired Context Interventions (C0)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    leak = exp2["part_A_mask_and_metadata_leakage_audit"]
    c0_ctx = {
        r["context_mode"]: r
        for r in exp2["channels"]["C0_AWGN"]["context_interventions"]
        if r["generator"] == "Score_Nat10_CFG2"
    }
    modes_b = [
        ("Ctx_Neutral_Uniform10", "Neutral\n(Uniform 1/10)"),
        ("Ctx_Natural_Billed_RX", "Natural Billed\n(RX Neighbors)"),
        ("Ctx_Shuffled_CrossPlate", "Shuffled\n(Cross-Plate)"),
        ("Ctx_Misleading_Controlled", "Misleading\n(Rival Swapped)"),
    ]
    x_b = np.arange(len(modes_b))
    ov_b = [c0_ctx[k]["overall_top1_pct"] for k, _ in modes_b]
    cc_b = [c0_ctx[k]["cal_conflict_top1_pct"] for k, _ in modes_b]
    tc_b = [c0_ctx[k]["true_conflict_diag_top1_pct"] for k, _ in modes_b]
    net_tc = [c0_ctx[k]["true_conflict_diag_vs_gamma0_net_pp"] for k, _ in modes_b]
    net_cc = [c0_ctx[k]["cal_conflict_vs_gamma0_net_pp"] for k, _ in modes_b]

    w3 = 0.25
    ax.bar(x_b - w3, ov_b, width=w3, color=PALETTE["teal"], label="Overall Top-1 (n=2,718)")
    ax.bar(x_b, cc_b, width=w3, color=PALETTE["blue_secondary"], label="Cal-Frozen Conflict (n=529, no GT)")
    ax.bar(x_b + w3, tc_b, width=w3, color=PALETTE["red_strong"], label="True Conflict Diag (n=1,302, GT!=prior)")
    for idx in range(len(modes_b)):
        ax.text(x_b[idx], cc_b[idx] + 1.0, f"{net_cc[idx]:+.1f}", ha="center", va="bottom", fontsize=8.0, color=PALETTE["blue_main"], fontweight="bold")
        ax.text(x_b[idx] + w3, tc_b[idx] + 1.0, f"{net_tc[idx]:+.1f}", ha="center", va="bottom", fontsize=8.0, color=PALETTE["red_strong"], fontweight="bold")

    leak_txt = (
        f"3-Tier Target-Leakage Audit (0 target symbols):\n"
        f"• Pos/Len only: {leak['LeakProbe_0_PosLen_Only']['top1_acc_pct']:.1f}% ('1' recall {leak['LeakProbe_0_PosLen_Only']['digit_1_recall_pct']:.1f}%)\n"
        f"• BBox w/h leak: {leak['LeakProbe_1a_BBox_WH_Metadata']['top1_acc_pct']:.1f}% ('1' recall {leak['LeakProbe_1a_BBox_WH_Metadata']['digit_1_recall_pct']:.1f}%!)\n"
        f"• DilatedSq (0 w/h): {leak['LeakProbe_2_DilatedSquareMask_NoWH']['top1_acc_pct']:.1f}% | "
        f"Billed RX Grammar: {leak['LeakProbe_3a_Billed_RX_Neighbor_C0']['top1_acc_pct']:.1f}%"
    )
    ax.text(
        0.02, 0.97, leak_txt, transform=ax.transAxes, va="top", ha="left", fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F6F8FA", edgecolor=PALETTE["neutral"], lw=0.9),
    )
    ax.set_xticks(x_b)
    ax.set_xticklabels([lbl for _, lbl in modes_b])
    ax.set_ylim(0, 76)
    ax.set_ylabel("10-Class Accuracy (%) [bars annotated w/ net pp vs g=0]")
    ax.set_title("(b) DS-057 Leakage Audit & Context Interventions (C0, Nat10 g=2)")
    ax.legend(loc="upper right", fontsize=8.0)
    ax.grid(axis="y", alpha=0.22, lw=0.8)

    # ------------------------------------------------------------------
    # Panel (c): Equal-16-Use / 16.0-Energy Protection Tradeoff (C1 Fading+Burst)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    c1_arms = exp2["channels"]["C1_Fading_BurstErasure"]["arms"]
    lp_c1 = exp2["channels"]["C1_Fading_BurstErasure"]["empirical_TX0_16state_LP_impossibility_bound"]

    pts = [
        ("RX2d_Gen_Nat10_Unc0_TX0", "Unc g=0 (0b)", PALETTE["neutral"], "s", 68),
        ("RX6_Deployable_PriorGating_TX0", "RX6 PriorGate (0b)", PALETTE["amber"], "D", 72),
        ("RX2b_Gen_Nat10_CFG2_TX0", "CFG g=2 (0b)", PALETTE["red_strong"], "v", 80),
        ("RX4_CSICal_MAP_Fusion_TX0", "RX4 CSI-MAP (0b)", PALETTE["teal"], "o", 95),
        ("TX2_PlateAdaptive_Power_16L", "TX2 PlatePower (0b+hdr)", PALETTE["violet"], "^", 78),
        ("TX3_1Bit_PartB_PriorFreq_4p12", "TX3-B 1b PriorFreq", "#9BB8CD", "X", 80),
        ("TX3_1Bit_PartA_Parity_4p12", "TX3-A 1b Parity", "#7BAFD4", "P", 80),
        ("TX3_1Bit_PartC_MaxCut2_4p12", "TX3-C 1b MaxCut", PALETTE["blue_secondary"], "*", 155),
        ("TX4_2Bit_PartA_Mod4_6p10", "TX4-A 2b Mod4", PALETTE["green_2"], "p", 88),
        ("TX4_2Bit_PartC_MaxCut4_6p10", "TX4-C 2b MaxCut", PALETTE["blue_main"], "*", 175),
        ("TX1_Legacy_Uninterleaved_NoCtx_8p8", "TX1 Legacy R004 (4b)", "#8C564B", "x", 80),
        ("TX1_4Bit_FullLabel_FairMAP_8p8", "TX1 FairMAP (4b, 8+8)", PALETTE["green_3"], "h", 105),
    ]
    frontier_keys = [
        "RX4_CSICal_MAP_Fusion_TX0",
        "TX3_1Bit_PartC_MaxCut2_4p12",
        "TX4_2Bit_PartC_MaxCut4_6p10",
        "TX1_4Bit_FullLabel_FairMAP_8p8",
    ]
    fx = [c1_arms[k]["cal_conflict_top1_pct"] for k in frontier_keys]
    fy = [c1_arms[k]["overall_top1_pct"] for k in frontier_keys]
    ax.plot(fx, fy, color=PALETTE["blue_main"], lw=1.8, ls="-", alpha=0.65, zorder=2)

    for key, lbl, col, mk, sz in pts:
        r = c1_arms[key]
        xv, yv = r["cal_conflict_top1_pct"], r["overall_top1_pct"]
        ax.scatter(
            xv, yv, c=col, marker=mk, s=sz, zorder=4,
            edgecolors="black" if mk != "x" else None,
            linewidths=0.55,
            label=f"{lbl} [F={r['feature_distance_F']:.2f}]",
        )

    lp_x = lp_c1["cal_fitted_16state_LP_eval_conflict_acc_pct"]
    ax.axvline(lp_x, color=PALETTE["teal"], ls=":", lw=1.6, label=f"TX0 Cal-LP Bound ({lp_x:.1f}%)")
    ax.set_xlim(17, 74)
    ax.set_ylim(24, 86)
    ax.set_xlabel("Deployable Cal-Frozen Conflict 10-Class Top-1 (%)")
    ax.set_ylabel("Overall 10-Class Top-1 (%)")
    ax.set_title("(c) Equal-Budget (16 Uses, 16.0 Energy) Frontier on C1 Fading+Burst")
    ax.legend(loc="upper left", fontsize=7.4, ncol=2, columnspacing=0.8)
    ax.grid(True, alpha=0.22, lw=0.8)

    # ------------------------------------------------------------------
    # Panel (d): Message Readout vs Blind Generated Pixel Fidelity & Feature Dist F
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    show_arms = [
        ("RX2b_Gen_Nat10_CFG2_TX0", "CFG g=2\n(0b)"),
        ("RX4_CSICal_MAP_Fusion_TX0", "RX4 MAP\n(0b)"),
        ("RX6_Deployable_PriorGating_TX0", "RX6 Gate\n(0b)"),
        ("TX3_1Bit_PartB_PriorFreq_4p12", "1b Freq\n(4+12)"),
        ("TX3_1Bit_PartC_MaxCut2_4p12", "1b MaxCut\n(4+12)"),
        ("TX4_2Bit_PartC_MaxCut4_6p10", "2b MaxCut\n(6+10)"),
        ("TX1_4Bit_FullLabel_FairMAP_8p8", "4b FairMAP\n(8+8)"),
        ("TX1_Legacy_Uninterleaved_NoCtx_8p8", "4b Legacy\n(8+8)"),
    ]
    x_d = np.arange(len(show_arms))
    c0_arms = exp2["channels"]["C0_AWGN"]["arms"]
    msg_c1 = [c1_arms[k]["cal_conflict_top1_pct"] for k, _ in show_arms]
    pix_c1 = [c1_arms[k]["blind_pixel_cal_conflict_top1_pct"] for k, _ in show_arms]
    lf_c1 = [c1_arms[k]["natural_lowfreq_class_top1_pct"] for k, _ in show_arms]
    f_c1 = [c1_arms[k]["feature_distance_F"] for k, _ in show_arms]

    wd = 0.25
    ax.bar(x_d - wd, msg_c1, width=wd, color=PALETTE["blue_main"], label="C1 Msg Conflict Top-1 (%)")
    ax.bar(x_d, pix_c1, width=wd, color=PALETTE["blue_secondary"], alpha=0.88, label="C1 Blind Pixel Conflict Top-1 (%)")
    ax.bar(x_d + wd, lf_c1, width=wd, color=PALETTE["green_3"], alpha=0.86, label="C1 Natural Low-Freq {6,8,9} Top-1 (%)")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(x_d, f_c1, color=PALETTE["red_strong"], marker="o", lw=1.9, label="C1 Feature Dist F (right axis, lower=better)")
    ax2.set_ylabel("Perceptual Feature Distance F (C1)", color=PALETTE["red_strong"])
    ax2.tick_params(axis="y", labelcolor=PALETTE["red_strong"])
    ax2.set_ylim(0.0, 0.85)

    ax.set_xticks(x_d)
    ax.set_xticklabels([lbl for _, lbl in show_arms], fontsize=8.4)
    ax.set_ylim(0, 106)
    ax.set_ylabel("10-Class Accuracy (%)")
    ax.set_title("(d) C1 Message vs Blind Pixel Readout, Low-Freq {6,8,9} & Quality F")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.6, ncol=2, columnspacing=0.8)
    ax.grid(axis="y", alpha=0.22, lw=0.8)

    fig.suptitle(
        "R020 (Instance B · Round 1): Legacy SVHN Re-Audit, Natural House-Plate Conflict Wall & Ambiguity Protection Frontier",
        fontsize=12.4,
        fontweight="bold",
        y=0.97,
    )

    out_dir = ROUND_DIR / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "fig_r020_diagnostic.png"
    pdf_path = out_dir / "fig_r020_diagnostic.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"[R020 FIGURE PASS] Saved {png_path} and {pdf_path}")


if __name__ == "__main__":
    main()
