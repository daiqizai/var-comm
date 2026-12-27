#!/usr/bin/env python3
"""Generate R002 publication-ready 4-panel diagnostic summary figure.

Reads only sanitized repository-relative JSON summaries under rounds/R002/ and
exports vector PDF + 300 DPI PNG under rounds/R002/figures/.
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
        "font.size": 11.5,
        "axes.titlesize": 12.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 11.5,
        "xtick.labelsize": 10.0,
        "ytick.labelsize": 10.0,
        "legend.fontsize": 9.3,
        "legend.frameon": False,
        "axes.linewidth": 1.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def main() -> None:
    apply_publication_style()
    r002_dir = Path(__file__).resolve().parents[1]
    out_dir = r002_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    exp1 = json.loads((r002_dir / "exp1_encodec_rvq_geometry" / "dev_summary.json").read_text())
    exp2 = json.loads((r002_dir / "exp2_middlebury_active_stereo" / "dev_summary.json").read_text())
    exp3 = json.loads((r002_dir / "exp3_chartqa_foveated_aoi" / "dev_summary.json").read_text())

    fig, axes = plt.subplots(2, 2, figsize=(16.8, 11.4))
    fig.subplots_adjust(hspace=0.38, wspace=0.25, top=0.92, bottom=0.08, left=0.065, right=0.985)

    # ------------------------------------------------------------------
    # Panel A: R002-EXP1 EnCodec 24kHz RVQ Coarse-Erasure SI-SDR
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    exp1_arms = [
        ("Interp-DropFine", "Interp\nDropFine", PALETTE["neutral"], ""),
        ("Prefix-Truncate", "Prefix\nTruncate", "#95A5A6", ""),
        ("Adaptive-Directional-Gate", "Directional\nGate (Cand-2)", PALETTE["blue_main"], ""),
        ("Shuffled-Direction-InBin", "Shuffled\nIn-Bin", PALETTE["violet"], ""),
        ("Zero-Fill-KeepAll", "ZeroFill\nKeepAll", PALETTE["teal"], ""),
        ("Killer-Binned-Wiener", "Killer Wiener\n(All α=1)", PALETTE["red_strong"], "//"),
        ("Oracle-Waveform-Alpha", "Oracle α\n(5-pt Grid)", PALETTE["green_3"], ""),
    ]
    x1 = np.arange(len(exp1_arms))
    vals1, lo1, hi1 = [], [], []
    for key, _, _, _ in exp1_arms:
        item = exp1["stats"]["full"][key]["SI_SDR_dB"]
        v = item["point"]
        vals1.append(v)
        lo1.append(max(0.0, v - item["ci95"][0]))
        hi1.append(max(0.0, item["ci95"][1] - v))

    for i, (key, _, color, hatch) in enumerate(exp1_arms):
        rect = ax.bar(
            x1[i], vals1[i], width=0.58, color=color, edgecolor="black",
            linewidth=1.2, hatch=hatch,
            yerr=[[lo1[i]], [hi1[i]]], capsize=3, error_kw={"lw": 1.2}
        )[0]
        va = "bottom" if vals1[i] >= 0 else "top"
        y_pos = vals1[i] + hi1[i] + 0.25 if vals1[i] >= 0 else vals1[i] - lo1[i] - 0.30
        ax.text(
            rect.get_x() + rect.get_width() / 2.0, y_pos,
            f"{vals1[i]:.2f}", ha="center", va=va, fontsize=9.2, fontweight="bold"
        )

    ax.axhline(0.0, color="#607D8B", linewidth=1.0, linestyle="--")
    harm_pct = exp1["stats"]["full"]["diagnostics"]["harmful_fraction"]["point"] * 100.0
    harm_h = exp1["stats"]["full"]["diagnostics"]["harmful_fraction_H"]["point"] * 100.0
    ax.text(
        0.02, 0.96,
        f"1,221 active speech erasures (10 speakers):\n"
        f"• 27/27 Wiener bins pick α = 1.0 (KeepAll)\n"
        f"• Truly harmful fine layers: only {harm_pct:.2f}%\n"
        f"  (Directional predicted set H: {harm_h:.2f}% true)\n"
        f"• Fine RVQ energy ||u||² dominates <e,u> in 99.0%",
        transform=ax.transAxes, ha="left", va="top", fontsize=9.0,
        bbox={"boxstyle": "round,pad=0.33", "facecolor": "#FFF8F6", "edgecolor": "#E0B4B2", "lw": 1.0}
    )
    ax.set_xticks(x1)
    ax.set_xticklabels([lbl for _, lbl, _, _ in exp1_arms])
    ax.set_ylabel("Erased-Segment SI-SDR (dB, higher is better)")
    ax.set_ylim(-2.5, 11.2)
    ax.set_title("(A) EXP-1 (LibriSpeech + EnCodec 24kHz): Fine RVQ Layers Help in 99% of Losses")

    # ------------------------------------------------------------------
    # Panel B: R002-EXP2 Middlebury Stereo Bad2 vs Erasure Correlation q
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    qs = np.array(exp2["config"]["q"])
    roi_arms = exp2["tables"]["dev_eval"]["metrics"]["roi_Bad2"]["arms"]
    exp2_series = [
        ("Fixed-Dispersed (D)", "Fixed-Dispersed (D, Γ_D = 0.0 pp)", PALETTE["neutral"], "--", "o"),
        ("Fixed-Complementary-Stereo (P)", "Fixed-Stereo-Foveation (P, Γ_P = +18.5 pp)", PALETTE["blue_secondary"], "-", "^"),
        ("Killer-Stereo-MultiDescription", "Killer-Stereo-MD (0.60–0.67× 2-view/pkt)", PALETTE["red_strong"], "-", "s"),
        ("Adaptive-True-q", "Adaptive-True-q (picks MD 40/40)", PALETTE["blue_main"], ":", "*"),
    ]
    for key, label, color, ls, mk in exp2_series:
        means = np.array(roi_arms[key]["by_q"]["mean"])
        lo = np.array(roi_arms[key]["by_q"]["ci95_low"])
        hi = np.array(roi_arms[key]["by_q"]["ci95_high"])
        ms = 9.5 if mk == "*" else 6.8
        ax.plot(
            qs, means, label=label, color=color, linestyle=ls, marker=mk,
            linewidth=2.3, markersize=ms, markeredgecolor="black", markeredgewidth=0.9
        )
        if key in ("Fixed-Complementary-Stereo (P)", "Killer-Stereo-MultiDescription"):
            ax.fill_between(qs, lo, hi, color=color, alpha=0.11)

    gp = exp2["tables"]["dev_eval"]["metrics"]["roi_Bad2"]["interactions"]["Gamma_P"]["mean"]
    ist = gp - exp2["tables"]["dev_eval"]["metrics"]["roi_Bad2"]["interactions"]["Gamma_P_indep"]["mean"]
    ax.text(
        0.03, 0.43,
        f"Stereo supermodularity confirmed on P vs D:\n"
        f"  Γ_P = +{gp:.2f} pp, I_stereo = +{ist:.2f} pp\n"
        f"YET equal-byte (8,192 B/pkt) Stereo-MD packs\n"
        f"both views per packet (Γ_MD = -45.34 pp),\n"
        f"dominating 8/8 scenes across all q ∈ [0, 0.5]\n"
        f"=> Value of knowing q collapses to 0.00 pp!",
        transform=ax.transAxes, ha="left", va="center", fontsize=8.9,
        bbox={"boxstyle": "round,pad=0.33", "facecolor": "#F7F9FC", "edgecolor": "#B0BEC5", "lw": 1.0}
    )
    ax.set_xlabel("Joint Two-Packet Survival Probability q (at fixed marginal p = 0.50)")
    ax.set_ylabel("Target-ROI Disparity Bad2 Error (%, lower is better)")
    ax.set_xlim(-0.02, 0.52)
    ax.set_ylim(10.0, 86.0)
    ax.set_title("(B) EXP-2 (Middlebury Stereo): Self-Contained Stereo-MD Kills View Splitting")
    ax.legend(loc="upper left", fontsize=8.8)

    # ------------------------------------------------------------------
    # Panel C: R002-EXP3 ChartQA Raw PNG Strict-EM Across Timeliness rho
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    rhos = [0.0, 0.25, 0.5, 0.75, 1.0]
    rho_strs = ["0", "0.25", "0.5", "0.75", "1"]
    res_read = exp3["results"]["dev_eval_readable"]
    exp3_series = [
        ("K", "Killer-Digital-OCR-Layout (~314 B zlib + ROI)", PALETTE["red_strong"], "-", "s"),
        ("TrueR", "Adaptive-True-ρ (selects Killer K50)", PALETTE["blue_main"], ":", "*"),
        ("X", "Exploit-HighPrior-ROI (X)", PALETTE["teal"], "-", "^"),
        ("U", "Uniform-Full-WebP (2,688 B)", PALETTE["neutral"], "--", "o"),
        ("Blind", "Blind-Feedback-Ablation", PALETTE["violet"], "-.", "v"),
        ("E", "Explore-Foveated-Overview (E)", PALETTE["blue_secondary"], "-", "D"),
    ]
    for code, label, color, ls, mk in exp3_series:
        ys = [res_read[f"{code}/strict/{rs}"][0] * 100.0 for rs in rho_strs]
        ms = 9.5 if mk == "*" else 6.5
        ax.plot(
            rhos, ys, label=label, color=color, linestyle=ls, marker=mk,
            linewidth=2.2, markersize=ms, markeredgecolor="black", markeredgewidth=0.9
        )

    hit_e = res_read["E/hit"][0] * 100.0
    hit_b = res_read["Blind/hit"][0] * 100.0
    ax.text(
        0.03, 0.56,
        f"Raw PNG charts (zero CSV access, 1,400 B/slot):\n"
        f"• 1,400 B WebP overview blurs axis/legend text:\n"
        f"  Feedback tile hit: {hit_b:.1f}% (blind) -> {hit_e:.1f}% (+{hit_e - hit_b:.1f} pp)\n"
        f"• Sender RapidOCR + zlib layout uses 314.4 B\n"
        f"  (<23% of Slot 1), achieving 97.6% vs 9.8% (+87.8 pp)!",
        transform=ax.transAxes, ha="left", va="center", fontsize=8.9,
        bbox={"boxstyle": "round,pad=0.33", "facecolor": "#FFF8F6", "edgecolor": "#E0B4B2", "lw": 1.0}
    )
    ax.set_xlabel("4-Bit Feedback Timeliness Probability ρ (arrives before Slot 2)")
    ax.set_ylabel("Readable-Subset Strict-EM (%, higher is better)")
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(0.0, 108.0)
    ax.set_title("(C) EXP-3 (ChartQA Raw PNGs): 314-Byte OCR Layout Crushes Pixel Foveation")
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.30), fontsize=8.6)

    # ------------------------------------------------------------------
    # Panel D: R002-EXP3 Unfiltered 806-Question Reality & Non-OCR Boundary
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    res_all = exp3["results"]["dev_eval"]
    d_arms = [
        ("E", "Explore\nOverview (E)", PALETTE["blue_secondary"], ""),
        ("Blind", "Blind\nFeedback", PALETTE["violet"], ""),
        ("U", "Uniform\nFull-WebP", PALETTE["neutral"], ""),
        ("X", "Exploit\nROI (X)", PALETTE["teal"], ""),
        ("K", "Killer Digital\nOCR-Layout", PALETTE["red_strong"], "//"),
    ]
    x4 = np.arange(len(d_arms))
    w4 = 0.36
    strict_all, s_lo, s_hi = [], [], []
    relax_all, r_lo, r_hi = [], [], []
    for code, _, _, _ in d_arms:
        st = res_all[f"{code}/strict/mean"]
        rl = res_all[f"{code}/relaxed/mean"]
        sv, rv = st[0] * 100.0, rl[0] * 100.0
        strict_all.append(sv)
        s_lo.append(max(0.0, sv - st[1] * 100.0))
        s_hi.append(max(0.0, st[2] * 100.0 - sv))
        relax_all.append(rv)
        r_lo.append(max(0.0, rv - rl[1] * 100.0))
        r_hi.append(max(0.0, rl[2] * 100.0 - rv))

    b_s = ax.bar(
        x4 - w4 / 2, strict_all, width=w4, label="Unfiltered Strict-EM (all 806 eval Qs)",
        color=PALETTE["blue_main"], edgecolor="black", linewidth=1.2,
        yerr=[s_lo, s_hi], capsize=2.8, error_kw={"lw": 1.1}
    )
    b_r = ax.bar(
        x4 + w4 / 2, relax_all, width=w4, label="Unfiltered Relaxed-5% Acc (all 806 eval Qs)",
        color=PALETTE["green_3"], edgecolor="black", linewidth=1.2, hatch="//",
        yerr=[r_lo, r_hi], capsize=2.8, error_kw={"lw": 1.1}
    )
    for bars, highs in ((b_s, s_hi), (b_r, r_hi)):
        for rect, up in zip(bars, highs):
            h = rect.get_height()
            ax.text(
                rect.get_x() + rect.get_width() / 2.0, h + up + 0.45,
                f"{h:.1f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold"
            )

    ratio_k = strict_all[-1] / max(strict_all[0], 1e-9)
    ax.text(
        0.02, 0.74,
        f"Even on ALL 806 unfiltered questions (403 charts),\n"
        f"Killer OCR-Layout ({strict_all[-1]:.1f}% EM / {relax_all[-1]:.1f}% Relaxed) beats\n"
        f"pixel foveation ({strict_all[0]:.1f}% EM) by {ratio_k:.2f}× at ~2,675 B.\n"
        f"Key R003 takeaway: ~{100.0 - relax_all[-1]:.0f}% of questions require\n"
        f"non-OCR visual geometry or multi-item reasoning!",
        transform=ax.transAxes, ha="left", va="top", fontsize=8.9,
        bbox={"boxstyle": "round,pad=0.33", "facecolor": "#F7F9FC", "edgecolor": "#B0BEC5", "lw": 1.0}
    )
    ax.set_xticks(x4)
    ax.set_xticklabels([lbl for _, lbl, _, _ in d_arms])
    ax.set_ylabel("Unfiltered Accuracy on 806 Questions (%)")
    ax.set_ylim(0.0, 26.0)
    ax.set_title("(D) EXP-3 Unfiltered Check: 7.3× OCR Win & The 84% Non-Text Gap")
    ax.legend(loc="upper left", fontsize=9.0)

    fig.suptitle(
        "Round R002 Empirical Summary: All 3 Cross-Domain Hypotheses Falsified by Self-Contained Killer Baselines",
        fontsize=14.8, fontweight="bold", y=0.975
    )

    pdf_path = out_dir / "fig_r002_diagnostic.pdf"
    png_path = out_dir / "fig_r002_diagnostic.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved: {pdf_path.name} and {png_path.name}")


if __name__ == "__main__":
    main()
