#!/usr/bin/env python3
"""Generate R001 publication-ready 4-panel diagnostic summary figure.

Reads only sanitized repository-relative JSON summaries under rounds/R001/ and
exports vector PDF + 300 DPI PNG under rounds/R001/figures/.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_2": "#AADCA9",
    "green_3": "#8BCF8B",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral": "#CFCECE",
    "highlight": "#FFD700",
    "teal": "#42949E",
    "violet": "#9A4D8E",
}


def apply_publication_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 12,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 12,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "legend.fontsize": 9.5,
        "legend.frameon": False,
        "axes.linewidth": 1.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def main() -> None:
    apply_publication_style()
    r001_dir = Path(__file__).resolve().parents[1]
    out_dir = r001_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    exp1_dev = json.loads((r001_dir / "exp1_matched_posterior_surprisal" / "dev_summary.json").read_text())
    exp1_hold = json.loads((r001_dir / "exp1_matched_posterior_surprisal" / "holdout_confirm_summary.json").read_text())
    exp2_dev = json.loads((r001_dir / "exp2_sd15_progressive_hysteresis" / "dev_summary.json").read_text())
    exp3_dev = json.loads((r001_dir / "exp3_chartqa_packet_voi" / "dev_summary.json").read_text())
    exp4_dev = json.loads((r001_dir / "exp4_multiwoz_atomic_census" / "dev_summary.json").read_text())

    fig, axes = plt.subplots(2, 2, figsize=(16.8, 11.4))
    fig.subplots_adjust(hspace=0.38, wspace=0.25, top=0.92, bottom=0.08, left=0.065, right=0.985)

    # ------------------------------------------------------------------
    # Panel A: EXP-1 Dev vs Locked Holdout Tail Recall & Excess Surprisal
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    exp1_arms = [
        ("Exact-Bayes-MAP", "Exact\nBayes"),
        ("Fidelity-ML", "Analytic\nML (Y)"),
        ("Uncalibrated-GenRx", "Raw\nGenRx"),
        ("Killer-Global-2Weight", "Killer\n2-Weight"),
        ("Adaptive-True-CSI", "Adaptive\nTrue-CSI"),
        ("Adaptive-Shuffled-CSI", "Shuffled\nCSI"),
    ]
    x = np.arange(len(exp1_arms))
    w = 0.36

    dev_vals, dev_lo, dev_hi = [], [], []
    hold_vals, hold_lo, hold_hi = [], [], []
    for key, _ in exp1_arms:
        d_item = exp1_dev["results"]["pooled"]["arms"][key]["tail_recall_at_5pct_fpr"]
        h_item = exp1_hold["results"]["pooled"]["arms"][key]["tail_recall_at_5pct_fpr"]
        dv = d_item["estimate"] * 100.0
        hv = h_item["estimate"] * 100.0
        dev_vals.append(dv)
        dev_lo.append(max(0.0, dv - d_item["ci95"][0] * 100.0))
        dev_hi.append(max(0.0, d_item["ci95"][1] * 100.0 - dv))
        hold_vals.append(hv)
        hold_lo.append(max(0.0, hv - h_item["ci95"][0] * 100.0))
        hold_hi.append(max(0.0, h_item["ci95"][1] * 100.0 - hv))

    b1 = ax.bar(
        x - w / 2, dev_vals, width=w, label="Dev (765 pairs / 1,530 imgs)",
        color=PALETTE["blue_secondary"], edgecolor="black", linewidth=1.3,
        yerr=[dev_lo, dev_hi], capsize=3, error_kw={"lw": 1.2}
    )
    b2 = ax.bar(
        x + w / 2, hold_vals, width=w, label="Locked Holdout (765 pairs / 9,032 pool)",
        color=PALETTE["blue_main"], edgecolor="black", linewidth=1.3, hatch="//",
        yerr=[hold_lo, hold_hi], capsize=3, error_kw={"lw": 1.2}
    )
    for bars, highs in ((b1, dev_hi), (b2, hold_hi)):
        for rect, err_up in zip(bars, highs):
            h = rect.get_height()
            ax.text(
                rect.get_x() + rect.get_width() / 2.0, h + err_up + 0.55,
                f"{h:.1f}", ha="center", va="bottom", fontsize=8.8
            )

    beta_dev = exp1_dev["results"]["pooled"]["arms"]["Uncalibrated-GenRx"]["beta_S"]["estimate"]
    beta_hold = exp1_hold["results"]["pooled"]["arms"]["Uncalibrated-GenRx"]["beta_S"]["estimate"]
    psnr_ml = exp1_hold["results"]["pooled"]["arms"]["Fidelity-ML"]["psnr"]["estimate"]
    psnr_gen = exp1_hold["results"]["pooled"]["arms"]["Uncalibrated-GenRx"]["psnr"]["estimate"]
    ax.text(
        0.98, 0.96,
        f"Matched-posterior slope β_S:\n"
        f"  Dev = {beta_dev:.3f}, Holdout = {beta_hold:.3f}\n"
        f"Holdout visual rare-fact acc (L*=2, S=3.6):\n"
        f"  Direct pixel decode 60.2% -> Fixed GenRx 12.7%\n"
        f"  (Adaptive CSI 27.6%; PSNR {psnr_ml:.2f}->{psnr_gen:.2f} dB)",
        transform=ax.transAxes, ha="right", va="top", fontsize=9.0,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F7F9FC", "edgecolor": "#B0BEC5", "lw": 1.0}
    )
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in exp1_arms])
    ax.set_ylabel("Rare-Fact TailRecall @ 5% FPR (%)")
    ax.set_ylim(0, 35.5)
    ax.set_title("(A) EXP-1 (SVHN): Excess Surprisal & Visual Rare-Fact Erasure")
    ax.legend(loc="upper left")

    # ------------------------------------------------------------------
    # Panel B: EXP-2 Frozen SD1.5 Progressive Reception Quality Tradeoff
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    exp2_items = [
        ("Wait-Then-Diff", "Wait-Then-Diff (0 pre)", PALETTE["green_3"], "o"),
        ("Killer-Fixed-Reset", "Killer-Fixed-Reset", PALETTE["red_strong"], "s"),
        ("Placebo-LowSNR-Reset", "Placebo-LowSNR", PALETTE["teal"], "D"),
        ("Naive-Inherit-Shallow", "Shallow-Inherit (2 pre)", PALETTE["blue_secondary"], "^"),
        ("Killer-Direct-Overwrite", "Killer-Direct-Overwrite", PALETTE["violet"], "v"),
        ("Naive-Inherit-Deep", "Deep-Inherit (10 pre)", PALETTE["neutral"], "P"),
        ("Fidelity-Wiener", "Fidelity-Wiener (0 UNet)", "#7F8C8D", "X"),
        ("Adaptive-True-CSI-Reset", "Adaptive-True-CSI-Reset", PALETTE["blue_main"], "*"),
    ]
    offsets = {
        "Wait-Then-Diff": (0.008, -0.04),
        "Killer-Fixed-Reset": (0.008, 0.14),
        "Placebo-LowSNR-Reset": (0.008, -0.18),
        "Naive-Inherit-Shallow": (-0.008, 0.25),
        "Killer-Direct-Overwrite": (-0.014, -0.22),
        "Naive-Inherit-Deep": (-0.005, 0.28),
        "Fidelity-Wiener": (-0.005, 0.28),
        "Adaptive-True-CSI-Reset": (0.010, -0.06),
    }
    aligns = {
        "Naive-Inherit-Shallow": "right",
        "Killer-Direct-Overwrite": "right",
        "Naive-Inherit-Deep": "center",
        "Fidelity-Wiener": "center",
    }
    for key, label, color, marker in exp2_items:
        arm = exp2_dev["arms"][key]
        lp = arm["lpips"]["mean"]
        ps = arm["psnr"]["mean"]
        lp_err = [[lp - arm["lpips"]["ci95"][0]], [arm["lpips"]["ci95"][1] - lp]]
        ps_err = [[ps - arm["psnr"]["ci95"][0]], [arm["psnr"]["ci95"][1] - ps]]
        ms = 12 if marker == "*" else 8.5
        ax.errorbar(
            lp, ps, xerr=lp_err, yerr=ps_err, fmt=marker, markersize=ms,
            color=color, markeredgecolor="black", markeredgewidth=1.1,
            ecolor=color, elinewidth=1.3, capsize=2.5
        )
        dx, dy = offsets[key]
        ax.text(lp + dx, ps + dy, label, fontsize=9.1, va="center", ha=aligns.get(key, "left"))

    ax.annotate(
        "Spatial CSI re-noising breaks\n2D UNet noise isotropy (-3.00 dB vs Fixed)",
        xy=(exp2_dev["arms"]["Adaptive-True-CSI-Reset"]["lpips"]["mean"] + 0.004,
            exp2_dev["arms"]["Adaptive-True-CSI-Reset"]["psnr"]["mean"] + 0.08),
        xytext=(0.565, 21.50),
        arrowprops={"arrowstyle": "->", "lw": 1.3, "color": PALETTE["red_strong"]},
        fontsize=9.1, color=PALETTE["red_strong"], fontweight="bold"
    )
    ax.text(
        0.98, 0.96,
        "Binding hysteresis D = 0.0% across\nall 8 true-CSI arms (80 scene pairs;\nShuffled-CSI control: D = 12.5%)",
        transform=ax.transAxes, ha="right", va="top", fontsize=9.0,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FFF8F6", "edgecolor": "#E0B4B2", "lw": 1.0}
    )
    ax.set_xlabel("Perceptual Distortion LPIPS (lower is better)")
    ax.set_ylabel("Reconstruction PSNR (dB, higher is better)")
    ax.set_xlim(0.39, 0.755)
    ax.set_ylim(19.55, 24.15)
    ax.set_title("(B) EXP-2 (Frozen SD1.5): Uniform Reset Beats Spatial CSI Reset")

    # ------------------------------------------------------------------
    # Panel C: EXP-3 ChartQA Selective Risk Curve & Header Bit Overhead
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    costs = [0.02, 0.05, 0.08, 0.12, 0.16]
    cost_keys = ["0.02", "0.05", "0.08", "0.12", "0.16"]
    exp3_series = [
        ("Best-Fixed", "Best-Fixed", PALETTE["neutral"], "--", "o"),
        ("Adaptive-Shuffled-Link", "Adaptive-Shuffled-Link", PALETTE["violet"], "-.", "v"),
        ("Scalar-p_e0", "Scalar p·e0", PALETTE["teal"], "-", "^"),
        ("Killer-Interval-Dependency", "Killer-Interval-Dependency", PALETTE["red_strong"], "-", "s"),
        ("Adaptive-True-VoI", "Adaptive-True-VoI", PALETTE["blue_main"], "-", "o"),
        ("Oracle-PostHoc", "Oracle-PostHoc (bound)", PALETTE["green_3"], ":", "D"),
    ]
    for key, label, color, ls, mk in exp3_series:
        ys = [exp3_dev["sweep"][ck]["policies"][key]["risk"]["mean"] for ck in cost_keys]
        ax.plot(
            costs, ys, label=label, color=color, linestyle=ls, marker=mk,
            linewidth=2.2, markersize=6.5, markeredgecolor="black", markeredgewidth=0.9
        )

    ax.axvline(0.08, color="#90A4AE", linestyle="--", linewidth=1.2)
    z_prot = exp3_dev["bit_budget"]["means"]["bits_Z_crc_fec"]
    ex_prot = exp3_dev["bit_budget"]["means"]["lossless_fec_bits"]
    ax.text(
        0.022, 0.258,
        f"Primary c_w = 0.08: True-VoI vs Killer-Interval = -6.21% (95% CI [-2.11%, +14.19%], crosses 0)\n"
        f"Wire check (259 tables): Protected Base Z ({z_prot:.0f} b) > Lossless zlib+CRC+FEC ({ex_prot:.0f} b, +13.4%)",
        fontsize=8.7, va="top",
        bbox={"boxstyle": "round,pad=0.30", "facecolor": "#F7F9FC", "edgecolor": "#B0BEC5", "lw": 1.0}
    )
    ax.set_xlabel("Waiting Cost per Question (c_w)")
    ax.set_ylabel("Composite Selective Decision Risk (lower is better)")
    ax.set_xlim(0.015, 0.168)
    ax.set_ylim(0.028, 0.272)
    ax.set_title("(C) EXP-3 (ChartQA, 259 Tables): VoI Gain vs Interval & Header Reality")
    ax.legend(loc="lower right", ncol=2, columnspacing=1.0, handlelength=1.8, fontsize=8.7)

    # ------------------------------------------------------------------
    # Panel D: EXP-4 MultiWOZ 2.2 Killer Atomic-Commit vs Slot Splitting
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    probs = ["0.5", "0.7", "0.85"]
    prob_labels = ["p = 0.50\n(heavy erasure)", "p = 0.70\n(primary)", "p = 0.85\n(mild erasure)"]
    exp4_arms = [
        ("Atomic-Commit (Forced Split)", "Forced-Split", PALETTE["neutral"], ""),
        ("Adaptive-Shuffled-BlockMap", "Shuffled-Map", PALETTE["violet"], ""),
        ("Best-Fixed-Map", "Best-Fixed-Map", PALETTE["teal"], ""),
        ("Adaptive-True-BlockMap", "Adaptive-True-Map", PALETTE["blue_main"], ""),
        ("Killer-Atomic-Commit", "Killer-Atomic (Repeat)", PALETTE["red_strong"], "//"),
    ]
    x4 = np.arange(len(probs))
    w4 = 0.152
    for idx, (key, label, color, hatch) in enumerate(exp4_arms):
        offset = (idx - 2.0) * w4
        vals, lo, hi = [], [], []
        for pk in probs:
            entry = exp4_dev["turn"]["evaluation"]["sweep"][pk][key]
            v = entry["mean"]["set_f1"] * 100.0
            vals.append(v)
            lo.append(max(0.0, v - entry["ci95"]["set_f1"][0] * 100.0))
            hi.append(max(0.0, entry["ci95"]["set_f1"][1] * 100.0 - v))
        bars = ax.bar(
            x4 + offset, vals, width=w4, label=label, color=color,
            edgecolor="black", linewidth=1.1, hatch=hatch,
            yerr=[lo, hi], capsize=2.2, error_kw={"lw": 1.0}
        )
        if key in ("Adaptive-True-BlockMap", "Killer-Atomic-Commit"):
            for rect, err_up in zip(bars, hi):
                h = rect.get_height()
                ax.text(
                    rect.get_x() + rect.get_width() / 2.0, h + err_up + 0.8,
                    f"{h:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold"
                )

    p_pos = exp4_dev["turn"]["census"]["all"]["p_positive"] * 100.0
    p_neg = exp4_dev["turn"]["census"]["all"]["p_negative"] * 100.0
    med_bits = exp4_dev["turn"]["payload"]["all"]["bits"]["median"]
    ax.text(
        0.02, 0.97,
        f"DB Census (2,437 pairs): Δ>0.01: {p_pos:.1f}%, Δ<-0.01: {p_neg:.1f}%\n"
        f"Compact payload: 99.65% < 128 b (median {med_bits:.0f} b)\n"
        f"=> Single-block atomic repeat wins by +17.51 pp!",
        transform=ax.transAxes, ha="left", va="top", fontsize=8.9,
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#FFF8F6", "edgecolor": "#E0B4B2", "lw": 1.0}
    )
    ax.set_xticks(x4)
    ax.set_xticklabels(prob_labels)
    ax.set_ylabel("Database Query Set-F1 (%)")
    ax.set_ylim(30.0, 126.0)
    ax.set_title("(D) EXP-4 (MultiWOZ 2.2): Compact Atomic Repeat Kills Slot Splitting")
    ax.legend(loc="upper right", ncol=2, columnspacing=0.8, handletextpad=0.4, fontsize=8.5)

    fig.suptitle(
        "Round R001 Empirical Diagnostic Summary: Generative Prior Erasure & Killer Digital Baselines",
        fontsize=15, fontweight="bold", y=0.975
    )

    pdf_path = out_dir / "fig_r001_diagnostic.pdf"
    png_path = out_dir / "fig_r001_diagnostic.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved: {pdf_path.name} and {png_path.name}")


if __name__ == "__main__":
    main()
