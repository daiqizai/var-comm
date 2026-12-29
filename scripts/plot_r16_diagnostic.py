#!/usr/bin/env python3
"""Generate Round 16 (First Open Scientific Exploration Round) four-panel diagnostic figure.

Follows `scientific-figure-making` house style (`PALETTE`, top/right spines off, frameless legends,
vector PDF + 300-DPI PNG export) directly from machine-readable Stage 4 outputs:
  - Panel A: EXP-R16-01 (Proposal P-1) Prior-Estimation MSE vs Step-4 Decision Accuracy Reversal
             across Zero-Pixel-Overlap Landsat Macro-Tiles (N=14), Population Exact LogReg, 21-Point
             Simplex, and 2-Bit FullUpload (0.00 pp memory gain when 1-bit bottleneck is removed).
  - Panel B: EXP-R16-01 Persistence Horizon Sweep T in {1, 2, 4, 8, 16} (3,000 paired episodes/T):
             Online BoundaryVoI crushes Online MinPriorMSE by +10.28 pp at T=16 (0.00 pp at T=1),
             yet pays immediate exploration opportunity cost (-1.47 to -2.49 pp) vs BestFixed 1-Bit.
  - Panel C: EXP-R16-02 (Proposal P-3) Act 1: Sender Search-Pool Winner's Curse on True Negatives
             (Rand-1 vs M=4 vs Correlated Dup 4x16 vs Independent M=64) across Homogeneous CLIP->CLIP,
             Cross-Family CLIP->SigLIP2, and Human-Verified OpenImages Hard Negatives.
  - Panel D: EXP-R16-02 Act 2: Mixed-Traffic Process Metadata vs Pre-Crop Sender EV Score Baselines:
             1-Bit Search-Pool Tag P3_True_M yields ~0 CMI (1.95e-5 nats), whereas 4-Bit Pre-Crop
             Sender EV Score (KB3a pure 4b / KB3b vis+4b) slashes Matched-Recall FPR & boosts AUROC.
"""
from __future__ import annotations

import csv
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
            "font.size": 10.0,
            "axes.titlesize": 10.9,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.8,
            "axes.linewidth": 1.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "legend.fontsize": 8.3,
            "xtick.labelsize": 8.6,
            "ytick.labelsize": 9.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def main() -> None:
    apply_style()
    e1_dir = REPO_ROOT / "rounds" / "round16" / "experiments" / "exp_r16_01_prior_vs_decision_ambiguity"
    e2_dir = REPO_ROOT / "rounds" / "round16" / "experiments" / "exp_r16_02_search_pool_winner_curse"

    s1 = json.loads((e1_dir / "summary_dev.json").read_text(encoding="utf-8"))
    s2 = json.loads((e2_dir / "summary_dev.json").read_text(encoding="utf-8"))

    with (e1_dir / "per_tile_landsat_metrics_dev.csv").open("r", encoding="utf-8") as fh:
        tile_rows = list(csv.DictReader(fh))

    fig, axes = plt.subplots(2, 2, figsize=(14.6, 9.8))
    plt.subplots_adjust(wspace=0.28, hspace=0.40)

    # -------------------------------------------------------------------------
    # Panel A: EXP-R16-01 Prior-MSE vs Step-4 Accuracy Reversal (Landsat)
    # -------------------------------------------------------------------------
    ax = axes[0, 0]
    ta = s1["track_a_landsat146"]
    pe = ta["population_exact_logreg"]

    regimes = [
        "Macro-Tiles\n(N=14, Q4)",
        "Pop. Exact\n(Uniform, Q4)",
        "Pop. Exact\n(Simplex-21)",
        "2-Bit Upload\n(No Bottleneck)",
    ]
    acc_gains_pp = [
        float(ta["macro_tile_bootstrap_step4_reversal_pp"]["mean"]),
        float(pe["matched_q4_step4_acc_gain_pp_dec_over_mse"]),
        float(pe["simplex21_step4_acc_gain_pp_dec_over_mse"]),
        float(pe["full_upload_memory_gain_pp"]),
    ]
    mse_worsening_x100 = [
        100.0 * float(ta["macro_tile_mean_prior_mse_diff_dec_minus_mse"]),
        100.0 * float(pe["matched_q4_prior_mse_diff_dec_minus_mse"]),
        100.0 * float(pe["simplex21_prior_mse_diff_dec_minus_mse"]),
        0.0,
    ]

    xa = np.arange(len(regimes))
    wa = 0.34
    b_acc = ax.bar(
        xa - 0.5 * wa,
        acc_gains_pp,
        width=wa,
        color=PALETTE["blue_main"],
        label="Step-4 Acc Gain: Dec - MinMSE (pp, >0 better)",
    )
    b_mse = ax.bar(
        xa + 0.5 * wa,
        mse_worsening_x100,
        width=wa,
        color=PALETTE["red_strong"],
        label="Step-3 Prior MSE Diff x100: Dec - MinMSE (>0 worse MSE!)",
    )
    ci_lo, ci_hi = ta["macro_tile_bootstrap_step4_reversal_pp"]["ci95_two_sided"]
    mean_mt = acc_gains_pp[0]
    ax.errorbar(
        [xa[0] - 0.5 * wa],
        [mean_mt],
        yerr=[[mean_mt - ci_lo], [ci_hi - mean_mt]],
        fmt="none",
        ecolor="#1A1A1A",
        elinewidth=1.4,
        capsize=4,
    )

    ax.axhline(0.0, color=PALETTE["neutral"], linewidth=1.0, linestyle="--")
    ax.set_ylim(-0.6, 9.8)
    ax.set_xticks(xa)
    ax.set_xticklabels(regimes)
    ax.set_ylabel("Paired Difference (pp or Prior MSE x100)")
    ax.set_title("A. Prior-MSE Worsens Yet Step-4 Accuracy Rises (P-1)")

    for idx_b, bar in enumerate(b_acc):
        hv = bar.get_height()
        if idx_b == 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                ci_hi + 0.22,
                f"+{hv:.2f}pp\n(13/14>0)",
                ha="center",
                va="bottom",
                fontsize=7.9,
                fontweight="bold",
                color=PALETTE["blue_main"],
            )
        else:
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                hv + 0.20,
                f"{hv:+.2f}pp",
                ha="center",
                va="bottom",
                fontsize=8.0,
                color=PALETTE["blue_main"],
            )
    for bar in b_mse:
        hv = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            hv + 0.20,
            f"+{hv:.2f}" if hv > 0 else "0.00",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color=PALETTE["red_strong"],
        )
    n_q1 = sum(
        1
        for r in tile_rows
        if float(r["prior_mse3_diff_dec_minus_mse"]) > 0.0 and float(r["step4_reversal_gain_pp"]) > 0.0
    )
    ax.text(
        0.73,
        0.37,
        f"Exact sign-flip\np = 0.00012\n({n_q1}/14 MSE up & Acc up)",
        transform=ax.transAxes,
        fontsize=7.8,
        color="#333333",
    )
    ax.legend(loc="upper left", fontsize=8.0)

    # -------------------------------------------------------------------------
    # Panel B: EXP-R16-01 Horizon Sweep T in {1, 2, 4, 8, 16} & Opportunity Cost
    # -------------------------------------------------------------------------
    ax = axes[0, 1]
    hs = ta["horizon_sweep_summary"]
    t_vals = [int(r["horizon_T"]) for r in hs]
    tx = np.arange(len(t_vals))

    y_full2b = [100.0 * float(r["acc_full_upload_2bit"]) for r in hs]
    y_fixed1b = [100.0 * float(r["acc_no_memory_fixed"]) for r in hs]
    y_voi = [100.0 * float(r["acc_online_boundary_voi"]) for r in hs]
    y_rr = [100.0 * float(r["acc_round_robin_bayes"]) for r in hs]
    y_mse = [100.0 * float(r["acc_online_min_prior_mse"]) for r in hs]

    ax.plot(tx, y_full2b, marker="^", linewidth=1.8, linestyle="--", color=PALETTE["neutral"], label="2-Bit FullUpload (Upper Bound)")
    ax.plot(tx, y_fixed1b, marker="s", linewidth=2.1, color=PALETTE["gold"], label="1-Bit BestFixed (No Exploration Tax)")
    ax.plot(tx, y_voi, marker="o", linewidth=2.4, color=PALETTE["blue_main"], label="1-Bit Online BoundaryVoI")
    ax.plot(tx, y_rr, marker="d", linewidth=1.8, linestyle="-.", color=PALETTE["teal"], label="1-Bit RoundRobin (0-FB)")
    ax.plot(tx, y_mse, marker="v", linewidth=2.3, color=PALETTE["red_strong"], label="1-Bit Online MinPriorMSE")

    ax.fill_between(tx, y_mse, y_voi, color=PALETTE["blue_secondary"], alpha=0.13)
    ax.set_xticks(tx)
    ax.set_xticklabels([f"T={t}" for t in t_vals])
    ax.set_ylim(52.0, 86.0)
    ax.set_xlabel("Environment Persistence Horizon T (3,000 Paired Episodes / T)")
    ax.set_ylabel("Cumulative Classification Accuracy (%)")
    ax.set_title("B. VoI Crushes MinPriorMSE (+10.3pp) Yet Pays Exploration Tax")

    ax.annotate(
        "T=1: Exact 0.00pp tie\n(memory severed)",
        xy=(0, y_voi[0]),
        xytext=(0.15, 70.0),
        arrowprops={"arrowstyle": "->", "color": "#444444", "lw": 1.0},
        fontsize=8.0,
    )
    ax.annotate(
        "+10.28 pp (T=16)\nVoI vs MinPriorMSE",
        xy=(4, 0.5 * (y_voi[4] + y_mse[4])),
        xytext=(1.35, 54.0),
        arrowprops={"arrowstyle": "->", "color": PALETTE["blue_main"], "lw": 1.2},
        fontsize=8.2,
        fontweight="bold",
        color=PALETTE["blue_main"],
    )
    ax.text(
        1.85,
        68.4,
        "Immediate exploration tax vs BestFixed:\n-1.47 to -2.49 pp (G7 falsified)",
        fontsize=7.9,
        color="#7A5200",
    )
    ax.legend(loc="upper left", ncol=2, fontsize=7.6)

    # -------------------------------------------------------------------------
    # Panel C: EXP-R16-02 Act 1 - Sender Search-Pool Winner's Curse on True Negatives
    # -------------------------------------------------------------------------
    ax = axes[1, 0]
    suites_c = [
        ("COCO (N=320)\nCLIP -> CLIP", s2["track_a_coco_unexposed"]["homogeneous_clip_to_clip"]["pool_expansion_winner_curse"]),
        ("COCO (N=320)\nCLIP -> SigLIP2", s2["track_a_coco_unexposed"]["heterogeneous_clip_to_siglip2"]["pool_expansion_winner_curse"]),
        ("OID HardNeg (240)\nInDom SigLIP2", s2["track_b_openimages_human_hardneg"]["in_domain_calibrated_clip_to_siglip2"]["pool_expansion_winner_curse"]),
        ("OID HardNeg (240)\n0-Shot CLIP", s2["track_b_openimages_human_hardneg"]["zeroshot_coco_calibrated_clip_to_clip"]["pool_expansion_winner_curse"]),
    ]
    xc = np.arange(len(suites_c))
    wc = 0.19

    fpr_rand = [100.0 * d["neg_fpr_rand1"] for _, d in suites_c]
    fpr_m4 = [100.0 * d["neg_fpr_m4"] for _, d in suites_c]
    fpr_dup = [100.0 * d["neg_fpr_dup4x16"] for _, d in suites_c]
    fpr_m64 = [100.0 * d["neg_fpr_m64"] for _, d in suites_c]

    ax.bar(xc - 1.5 * wc, fpr_rand, width=wc, color=PALETTE["neutral"], label="Random-1 (No Max)")
    ax.bar(xc - 0.5 * wc, fpr_m4, width=wc, color=PALETTE["teal"], label="Pool M = 4")
    ax.bar(xc + 0.5 * wc, fpr_dup, width=wc, color=PALETTE["gold"], label="Correlated Dup 4x16")
    ax.bar(xc + 1.5 * wc, fpr_m64, width=wc, color=PALETTE["red_strong"], label="Independent Pool M = 64")

    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for lbl, _ in suites_c])
    ax.set_ylim(0, 92.0)
    ax.set_ylabel("False-Positive Rate on True Negatives (%)")
    ax.set_title("C. Search-Pool Winner's Curse Survives Dup4x16 & Cross-VLM")

    for i, (_, d) in enumerate(suites_c):
        inf_pp = 100.0 * float(d["fpr_inflation_m64_minus_m4"])
        dup_pp = 100.0 * float(d["fpr_excess_m64_minus_dup4x16"])
        top_y = fpr_m64[i]
        ax.text(
            xc[i] + 0.85 * wc,
            top_y + 1.6,
            f"+{inf_pp:.1f}pp vs M=4\n(+{dup_pp:.1f}pp vs Dup)",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            color=PALETTE["red_strong"],
        )
    ax.legend(loc="upper left", ncol=2, fontsize=8.0)

    # -------------------------------------------------------------------------
    # Panel D: EXP-R16-02 Act 2 - 1-Bit Metadata (~0 CMI) vs 4-Bit Pre-Crop Sender EV
    # -------------------------------------------------------------------------
    ax = axes[1, 1]
    mx_coco_c = s2["track_a_coco_unexposed"]["homogeneous_clip_to_clip"]["mixed_traffic_metadata_vs_baselines"]
    mx_oid_0c = s2["track_b_openimages_human_hardneg"]["zeroshot_coco_calibrated_clip_to_clip"]["mixed_traffic_metadata_vs_baselines"]

    methods_d = [
        "B1 Hidden-M\n(+0b, 25.2kb)",
        "P3 True-M\n(+1b Meta)",
        "KB1 Infer-M\n(+0b From Z)",
        "KB2 ExtraVis\n(+5.7kb JPEG)",
        "KB3b Vis+EV\n(+4b PreCrop)",
    ]
    xd = np.arange(len(methods_d))
    wd = 0.27

    fpr_cc = [
        100.0 * mx_coco_c["matched_recall_fpr_b1_hidden_m"],
        100.0 * mx_coco_c["matched_recall_fpr_p3_true_m"],
        100.0 * mx_coco_c["matched_recall_fpr_kb1_inferred_m"],
        100.0 * mx_coco_c["matched_recall_fpr_kb2_extra_visual"],
        100.0 * mx_coco_c["matched_recall_fpr_kb3b_vis_plus_ev"],
    ]
    fpr_oid = [
        100.0 * mx_oid_0c["matched_recall_fpr_b1_hidden_m"],
        100.0 * mx_oid_0c["matched_recall_fpr_p3_true_m"],
        100.0 * mx_oid_0c["matched_recall_fpr_kb1_inferred_m"],
        100.0 * mx_oid_0c["matched_recall_fpr_kb2_extra_visual"],
        100.0 * mx_oid_0c["matched_recall_fpr_kb3b_vis_plus_ev"],
    ]

    bars_cc = ax.bar(
        xd - 0.5 * wd,
        fpr_cc,
        width=wd,
        color=PALETTE["teal"],
        edgecolor="#222222",
        linewidth=0.7,
        label="COCO Matched-Recall FPR (%, lower better)",
    )
    bars_oid = ax.bar(
        xd + 0.5 * wd,
        fpr_oid,
        width=wd,
        color=PALETTE["blue_main"],
        edgecolor="#222222",
        linewidth=0.7,
        label="OID 0-Shot Matched-Recall FPR (%, lower better)",
    )
    # Highlight KB3b bars in green to mark the winning pre-crop EV summary baseline
    bars_cc[-1].set_facecolor(PALETTE["green_3"])
    bars_oid[-1].set_facecolor(PALETTE["blue_secondary"])

    ax.set_xticks(xd)
    ax.set_xticklabels(methods_d)
    ax.set_ylim(0, 64.0)
    ax.set_ylabel("Val Matched-Recall FPR (%)")
    ax.set_title("D. 1-Bit M Gives ~0 Gain; 4-Bit Pre-Crop Score Cuts FPR -10 to -13pp")

    for bar in bars_cc:
        hv = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, hv + 0.8, f"{hv:.1f}", ha="center", va="bottom", fontsize=7.6)
    for bar in bars_oid:
        hv = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, hv + 0.8, f"{hv:.1f}", ha="center", va="bottom", fontsize=7.6)

    cmi_cc = mx_coco_c["cmi_gain_p3_over_b1_nats"]
    kb3_gain = s2["killer_baseline_absorption"]["kb3b_sender_ev_gain_over_b1_nats_coco_clip"]
    pure4b_auroc = 100.0 * mx_coco_c["auroc_kb3a_pure_4bit_sender_ev"]
    b1_auroc = 100.0 * mx_coco_c["auroc_b1_hidden_m"]
    ax.text(
        0.02,
        0.72,
        f"COCO Log-Loss Gain: P3 (+1b M) = {cmi_cc:.5f} nats (p=0.49)\n"
        f"vs KB3b (+4b Pre-Crop EV) = +{kb3_gain:.4f} nats (4,001x!)\n"
        f"Pure 4-Bit KB3a (0 image bytes!): AUROC {pure4b_auroc:.1f}% > 25.2kb JPEG {b1_auroc:.1f}%",
        transform=ax.transAxes,
        fontsize=7.8,
        color="#1F2937",
    )
    ax.legend(loc="upper left", fontsize=8.0)

    out_pdf = REPO_ROOT / "rounds" / "round16" / "reports" / "fig_r16_diagnostic_mechanism.pdf"
    out_png = REPO_ROOT / "rounds" / "round16" / "reports" / "fig_r16_diagnostic_mechanism.png"
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"SAVED_R16_FIGURE: {out_pdf} & {out_png}")


if __name__ == "__main__":
    main()
