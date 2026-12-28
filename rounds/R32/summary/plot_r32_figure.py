#!/usr/bin/env python3
"""Generate publication-ready Figure for Round 32 (Cycle 8 R4 Survivor Challenge).

Two panels following figures4papers style conventions (PALETTE, clean spines, 300 DPI PNG + vector PDF):
  (A) R32-C1 (Resource-Uncertified Diagnostic, INVALID_OR_KILL_STOP): 2x2 factorial cosine discrepancy
      (1 - cos) x 10^3 with 20,000-draw PCG64(3201) object-cluster 95% CIs + failure counts across
      clean & M1 contrasts on 64 ALOI-CALIB images, separating downstream preprocessing (A-C: 15/64 FAIL)
      from matched-path BF16 precision (A-B: 0/64 PASS) while flagging cross-ref M1 BF16 1/64 fail.
  (B) R32-C3 (VALID_WITH_MINOR_NOTES -> CLOSED_FEVER_MOTIF_RARE): Official FEVER train.jsonl
      (145,449 claims, 0 quarantined) finite-population structural funnel & prevalence vs thresholds
      showing only 2 identical-graph I_2=T claims (0.0101% of A vs 1.00% gate; 0.0018% of V vs 0.10% gate;
      0 outside giant component 83,815/109,810).
"""
import json
import math
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_dark": "#2D7A4F",
    "red_strong": "#B64342",
    "amber": "#D9822B",
    "violet": "#9A4D8E",
    "teal": "#42949E",
    "neutral": "#94A3B8",
}

WT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
C1_DIR = os.path.join(WT, "experiments", "R32-C1_dinov2_aloi_preproc_qual")
C3_DIR = os.path.join(WT, "experiments", "R32-C3_fever_proof_census")
OUT_DIR = os.path.join(WT, "rounds", "R32", "summary")
os.makedirs(OUT_DIR, exist_ok=True)


def main():
    s2 = json.load(open(os.path.join(C1_DIR, "s2_factorial_summary.json"), "r", encoding="utf-8"))
    c3 = json.load(open(os.path.join(C3_DIR, "summary.json"), "r", encoding="utf-8"))

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 9.8,
        "axes.titlesize": 10.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.8,
        "axes.linewidth": 1.35,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 8.9,
        "ytick.labelsize": 8.9,
        "legend.frameon": False,
        "legend.fontsize": 8.3,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.5), gridspec_kw={"width_ratios": [1.14, 1.06]})
    fig.subplots_adjust(left=0.165, right=0.98, bottom=0.135, top=0.81, wspace=0.38)

    # ---- Panel A: R32-C1 2x2 Factorial Cosine Gap (x10^-3) ----
    P = s2["pairs"]
    rows_a = [
        ("Clean A–B (HF: FP32 vs BF16)", P["clean_A_vs_B"], PALETTE["green_dark"], "0/64 (min 0.9966)"),
        ("Clean C–D (Torch: FP32 vs BF16)", P["clean_C_vs_D"], PALETTE["green_dark"], "0/64 (min 0.9983)"),
        ("Clean A–C (FP32: HF vs Torch)", P["clean_A_vs_C"], PALETTE["red_strong"], "15/64 FAIL (0.9744)"),
        ("Clean A–D (Combined R28 cand.)", P["clean_A_vs_D"], PALETTE["red_strong"], "15/64 FAIL (0.9746)"),
        ("Clean A–D_gpu128 (GPU 192→128)", P["clean_A_vs_D_gpu128"], PALETTE["amber"], "31/64 FAIL (0.9503)"),
        ("M1 Af32–Bf32 (matched BF16)", P["m1_Af32_vs_Bf32"], PALETTE["teal"], "0/64 (cross-ref: 1/64)"),
        ("M1 Af32–D (M1 float vs Torch)", P["m1_Af32_vs_D"], PALETTE["blue_secondary"], "0/64 (min 0.9971)"),
        ("M1 Af32–Apil (float vs uint8 HF)", P["m1_Af32_vs_Apil"], PALETTE["violet"], "0/64 (min 0.9950)"),
    ]

    y_pos = np.arange(len(rows_a))[::-1]
    means = np.array([r[1]["mean_gap"] * 1e3 for r in rows_a])
    lo_e = np.array([(r[1]["mean_gap"] - r[1]["mean_gap_ci95_low"]) * 1e3 for r in rows_a])
    hi_e = np.array([(r[1]["mean_gap_ci95_high"] - r[1]["mean_gap"]) * 1e3 for r in rows_a])
    cols = [r[2] for r in rows_a]
    lbls = [r[0] for r in rows_a]
    annots = [r[3] for r in rows_a]

    ax1.axvline(5.0, color=PALETTE["red_strong"], lw=1.2, ls="--", alpha=0.8, zorder=2)
    ax1.barh(y_pos, means, height=0.62, color=cols, edgecolor="white", lw=0.6, zorder=3)
    ax1.errorbar(means, y_pos, xerr=[lo_e, hi_e], fmt="none", ecolor="#222222", elinewidth=1.1, capsize=2.5, zorder=4)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(lbls, fontsize=8.4)
    ax1.set_xlim(0.0, 17.8)
    ax1.set_ylim(-0.7, len(rows_a) + 0.35)
    ax1.set_xlabel(r"Mean Cosine Discrepancy $(1 - \cos) \times 10^{3}$  [95% Object-Cluster CI]")
    ax1.set_title("A. R32-C1 (64 ALOI-CALIB, Resource-Uncertified Diagnostic)", pad=10)
    ax1.text(5.2, len(rows_a) - 0.12, "0.995 cutoff (gap = 5.0)", color=PALETTE["red_strong"], fontsize=8.0, fontweight="bold", ha="left", va="center")
    ax1.axhline(2.5, color="#CBD5E1", lw=0.9, ls="-.", zorder=1)
    ax1.grid(axis="x", color="#E2E8F0", lw=0.6, zorder=0)

    for yp, m, hi, txt, col in zip(y_pos, means, hi_e, annots, cols):
        weight = "bold" if "FAIL" in txt else "normal"
        tcol = PALETTE["red_strong"] if "FAIL" in txt else "#222222"
        ax1.text(
            m + hi + 0.28, yp, f"{m:.2f} | {txt}", va="center", ha="left",
            fontsize=7.65, fontweight=weight, color=tcol, zorder=5,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.85),
        )

    # ---- Panel B: R32-C3 FEVER Train Structural Funnel (Log10 Scale) ----
    S1 = c3["S1"]
    S2 = c3["S2"]
    S4 = c3["S4"]
    cats_b = [
        "All FEVER train\n(unique IDs)",
        "Verifiable V\n(SUP+REF, Q=0)",
        "Giant component\n(76.3% of V)",
        "Multi-proof A\n(|P| ≥ 2)",
        "Multi-pair B\n(≥2 proofs, |P|≥2)",
        "I2 = T threshold\n(1% of A = 198)",
        "Observed I2 = T\n(all FEVER train)",
        "Outside giant\ncomp. (LOO I2)",
    ]
    vals_b = [
        S1["total_claims"],
        S2["V"],
        S4["component_size_stats"]["largest_comp_V"],
        S2["A"],
        S2["B"],
        math.ceil(S2["A"] / 100.0),
        S2["I_2_multistar"],
        0,
    ]
    # Use log10(count + 1) or symlog-like visual via log scale on positive + clean 0 marker
    y_b = np.arange(len(cats_b))[::-1]
    colors_b = [
        PALETTE["neutral"],
        PALETTE["blue_secondary"],
        PALETTE["blue_secondary"],
        PALETTE["blue_main"],
        PALETTE["teal"],
        PALETTE["amber"],
        PALETTE["red_strong"],
        PALETTE["red_strong"],
    ]
    plot_vals = [max(v, 0.45) for v in vals_b]  # 0 shown as thin stub labeled "0 (0.000%)"
    ax2.barh(y_b, plot_vals, height=0.62, color=colors_b, edgecolor="white", lw=0.6, zorder=3)
    ax2.set_xscale("log")
    ax2.set_xlim(0.3, 6.0e7)
    ax2.set_ylim(-0.7, len(cats_b) - 0.1)
    ax2.set_yticks(y_b)
    ax2.set_yticklabels(cats_b, fontsize=8.4)
    ax2.set_xlabel("Official FEVER Training Claim Count (log scale)")
    ax2.set_title("B. R32-C3 (VALID): FEVER Incompatible Multi-Star Census", pad=10)
    ax2.grid(axis="x", color="#E2E8F0", lw=0.6, zorder=0)

    b_labels = [
        "145,449",
        "109,810 (75.5%)",
        "83,815 (76.3%, 1/777)",
        "19,776 (18.0% of V)",
        "3,273 (3.0% of V)",
        "198 (S2 gate: ≥1% A)",
        "2 (0.010% A, 99× below)",
        "0 (0.000% LOO)",
    ]
    for yp, pv, bl, v in zip(y_b, plot_vals, b_labels, vals_b):
        weight = "bold" if v <= 2 else "normal"
        tcol = PALETTE["red_strong"] if v <= 2 else ("#9A5B13" if "gate" in bl else "#222222")
        x_txt = pv * 1.28 if v > 0 else 0.72
        ax2.text(x_txt, yp, bl, va="center", ha="left", fontsize=7.8, fontweight=weight, color=tcol, zorder=5)

    # Clean bottom-right verdict box on Panel B (strictly beside rows y=0,1 in empty x > 3e3 space)
    box_txt = (
        "Audit: VALID_WITH_MINOR_NOTES\n"
        "CLOSED_FEVER_MOTIF_RARE\n"
        "I2/A: 0.0101% [0%, 0.0115%]\n"
        "2 identical graphs (#168808, #168815)"
    )
    ax2.text(
        0.985, 0.025, box_txt, transform=ax2.transAxes,
        ha="right", va="bottom", fontsize=7.15, zorder=6,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.9),
    )

    fig.suptitle(
        "Round 32 Survivor Challenge: ALOI Preprocessing Root Cause (C1, Monitor INVALID) & FEVER Multi-Star Rarity Closure (C3, VALID)",
        fontsize=11.0, fontweight="bold", y=0.955,
    )

    out_base = os.path.join(OUT_DIR, "fig_R32_most_explanatory")
    fig.savefig(out_base + ".png", dpi=300)
    fig.savefig(out_base + ".pdf")
    plt.close(fig)
    print(f"Saved {out_base}.png and {out_base}.pdf")


if __name__ == "__main__":
    main()
