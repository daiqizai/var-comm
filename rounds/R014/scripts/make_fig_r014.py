#!/usr/bin/env python3
"""Generate publication-grade 4-panel R014 diagnostic figure (PNG 300 DPI + vector PDF).

Follows scientific-figure-making (figures4papers) house conventions:
- Non-interactive Agg backend
- Semantic PALETTE, top/right spines off, frameless legends, zero overlapping labels
- Reads exact verified outputs from R014-EXP1 dev_summary.json and r014_theorems_certificate.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_2": "#AADCA9",
    "green_3": "#4E9F50",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral": "#B8B8B8",
    "dark_gray": "#4A4A4A",
    "teal": "#2B8CBE",
    "violet": "#8C489F",
    "amber": "#D9822B",
}


def apply_house_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial", "sans-serif"],
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.linewidth": 1.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 9.3,
        "ytick.labelsize": 9.3,
        "xtick.major.width": 1.4,
        "ytick.major.width": 1.4,
        "legend.frameon": False,
        "legend.fontsize": 8.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def norm_cdf(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def main() -> None:
    apply_house_style()
    round_dir = Path(__file__).resolve().parents[1]
    dev_path = round_dir / "exp1_argo_thermodynamic_cabbeling" / "results" / "dev_summary.json"
    thm_path = round_dir / "results" / "r014_theorems_certificate.json"
    i2_forensic_path = round_dir / "results" / "r014_forensic_i2_spectrum.json"
    out_dir = round_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    dev = json.loads(dev_path.read_text())
    thm = json.loads(thm_path.read_text())
    i2f = json.loads(i2_forensic_path.read_text())

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.6))
    fig.subplots_adjust(left=0.068, right=0.985, top=0.925, bottom=0.085, wspace=0.23, hspace=0.33)
    fig.suptitle(
        "R014: Seawater Thermodynamic Quotient Refinement (DS-046 Argo, G=177) & Three Exact Finite-Blocklength Theorems",
        fontsize=13.0,
        fontweight="bold",
        y=0.975,
    )

    # ------------------------------------------------------------------
    # Panel (A): Layer-1 Closed-Byte Thermodynamic Risk Ladder (64 B vs 32 B)
    # ------------------------------------------------------------------
    ax_a = axes[0, 0]
    method_order = [
        ("B00_ZeroByte_Prior", "B00\nPrior"),
        ("B02_DensityOnly_EOF_Int8", "B02\nDensEOF"),
        ("B04_Bivar_UniformGrid_PCHIP", "B04\nGridPCHIP"),
        ("B03_DemeanedTemp_DCT_QuadAssassin", "B03\nTempDCT"),
        ("B10_AdaptiveBreakpoint_Spline_Indexed", "B10\nIdxSpline"),
        ("B07_Joint_TS_Unweighted_EOF", "B07\nUnw(S,θ)"),
        ("B08_Joint_RhoSpice_Unweighted_EOF", "B08\nUnw(r,π)"),
        ("B09_TaskJacobian_Weighted_KLT", "B09\nJacKLT*"),
        ("Proposed_ThermoRegime_CurvatureKLT", "Proposed\nRegKLT"),
    ]
    x_pos = np.arange(len(method_order))
    vals_32 = np.array([dev["methods"]["32"][m]["L"] for m, _ in method_order], dtype=float)
    vals_64 = np.array([dev["methods"]["64"][m]["L"] for m, _ in method_order], dtype=float)

    width = 0.37
    bars32 = ax_a.bar(
        x_pos - width / 2,
        vals_32,
        width=width,
        color=PALETTE["red_2"],
        edgecolor=PALETTE["red_strong"],
        linewidth=1.0,
        label="32 B tight frame (8B hdr + 24B)",
    )
    bars64 = ax_a.bar(
        x_pos + width / 2,
        vals_64,
        width=width,
        color=PALETTE["blue_secondary"],
        edgecolor=PALETTE["blue_main"],
        linewidth=1.0,
        label="64 B primary frame (8B hdr + 56B)",
    )
    # Highlight B09 winning assassin & Proposed
    bars64[-2].set_color(PALETTE["green_3"])
    bars64[-2].set_edgecolor("#2C6E2E")
    bars32[-2].set_color(PALETTE["green_2"])
    bars32[-2].set_edgecolor("#2C6E2E")
    bars64[-1].set_color(PALETTE["blue_main"])

    ax_a.set_yscale("log")
    ax_a.set_ylim(0.06, 14000.0)
    ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels([lbl for _, lbl in method_order], fontsize=8.4)
    ax_a.set_ylabel("Joint Thermodynamic Risk L (log scale, lower better)")
    ax_a.set_title("(A) Layer-1 Quotient Refinement & Zero-Index-Tax Jacobian KLT")
    ax_a.grid(axis="y", linestyle=":", alpha=0.45)
    ax_a.legend(loc="upper right", ncol=1)

    for idx_b in (1, 5, 7, 8):
        v64 = vals_64[idx_b]
        txt_v = f"{v64:.1f}" if v64 >= 10 else f"{v64:.3f}"
        ax_a.text(
            x_pos[idx_b] + width / 2,
            v64 * 1.28,
            txt_v,
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color=PALETTE["dark_gray"],
        )

    ax_a.annotate(
        "C1 PASS: -99.93% vs pure density B02 (p=5.0e-15)\n"
        "C2 PASS: -87.50% vs Unw(S,θ)/TempDCT (p=5.2e-42)\n"
        "C3 FAIL (K12/K13): Proposed +1.93% @64B (<5%),\n"
        "  loses -20.6% @32B to B09 (2B header tax!)",
        xy=(7.18, 0.155),
        xytext=(2.55, 230.0),
        fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F8FAFC", edgecolor=PALETTE["blue_main"], lw=1.0),
        arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=1.2, connectionstyle="arc3,rad=-0.16"),
    )

    # ------------------------------------------------------------------
    # Panel (B): I2 99-Mode Isopycnal Spectrum (Forensic F-01) & Layer-2 CSI Billing Collapse
    # ------------------------------------------------------------------
    ax_b = axes[0, 1]
    med_snr = np.array(i2f["median_snr_all177"], dtype=float)
    q25_snr = np.array(i2f["q25_snr_all177"], dtype=float)
    q75_snr = np.array(i2f["q75_snr_all177"], dtype=float)
    full_snr = np.array(i2f["mean_snr_fullrank161"], dtype=float)
    raw_snr = np.array(i2f["mean_snr_raw177_grid_whitened"], dtype=float)
    modes = np.arange(1, len(med_snr) + 1)

    ax_b.fill_between(
        modes,
        q25_snr,
        q75_snr,
        color=PALETTE["blue_secondary"],
        alpha=0.20,
        label="I2 IQR band (Q25–Q75, all 177 floats)",
    )
    ax_b.plot(
        modes,
        med_snr,
        color=PALETTE["blue_main"],
        linewidth=2.5,
        label="Median whitened SNR (all 177: 4,315 -> 11.5)",
    )
    ax_b.plot(
        modes,
        full_snr,
        "-.",
        color=PALETTE["teal"],
        linewidth=1.9,
        label="Full-rank mean SNR (161/177, rank=200)",
    )
    ax_b.plot(
        modes,
        raw_snr,
        "--",
        color=PALETTE["amber"],
        linewidth=1.6,
        alpha=0.88,
        label="Raw 177 mean (F-01: 16 floats <100 lvls)",
    )
    ax_b.axhline(
        1.0,
        color=PALETTE["red_strong"],
        linestyle=":",
        linewidth=1.6,
        label="Argo instrument noise floor (SNR = 1)",
    )
    ax_b.set_yscale("log")
    ax_b.set_xlim(1, 99)
    ax_b.set_ylim(0.0008, 2.2e10)
    ax_b.set_yticks([1e-2, 1e0, 1e2, 1e4, 1e6, 1e8, 1e10])
    ax_b.set_xlabel("Orthogonal Density-Invisible Spiciness Mode Index k (1..99)")
    ax_b.set_ylabel("Instrument-Noise-Whitened Mode SNR (log)")
    ax_b.set_title("(B) Smooth 99-Mode Isopycnal Spectrum (F-01) & CSI Fee Collapse")
    ax_b.grid(True, linestyle=":", alpha=0.45)
    ax_b.legend(loc="lower left", bbox_to_anchor=(0.01, -0.01), fontsize=7.35, labelspacing=0.24)

    ax_b.annotate(
        "Forensic F-01: raw mean k<=47 jump\nis PCHIP grid rank<200 on 16 floats;\ntrue full-rank/median decay is smooth\nwith all 99 modes >= 11.5x > SNR=1!",
        xy=(46, raw_snr[45]),
        xytext=(3.5, 4.0e4),
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFFDF7", edgecolor=PALETTE["amber"], lw=1.0),
        arrowprops=dict(arrowstyle="->", color=PALETTE["amber"], lw=1.15, connectionstyle="arc3,rad=0.14"),
    )

    # Embedded bar comparison for Layer-2 Free CSI vs Fair +9B Rebated CSI
    inset = ax_b.inset_axes([0.585, 0.50, 0.39, 0.41])
    l2_labels = ["Free CSI\n(128B)", "Fair +9B\n(137B)", "Shuffled\nN3"]
    l2_vals = [
        100.0 * float(dev["channel"]["free_G_rel"]),
        100.0 * float(dev["hypotheses"]["C4"]["relative"]),
        100.0 * float(dev["N3"]["expected_G_rel"]),
    ]
    l2_colors = [PALETTE["green_3"], PALETTE["blue_main"], PALETTE["red_strong"]]
    inset.bar(np.arange(3), l2_vals, color=l2_colors, width=0.52)
    inset.axhline(5.0, color=PALETTE["amber"], linestyle="--", lw=1.1)
    inset.axhline(0.0, color=PALETTE["dark_gray"], lw=1.0)
    inset.set_xticks(np.arange(3))
    inset.set_xticklabels(l2_labels, fontsize=7.3)
    inset.set_ylim(-19.5, 13.0)
    inset.set_ylabel("G_rel (%)", fontsize=7.8, labelpad=1.5)
    inset.set_title("Layer-2 Equal-Marginal Gain", fontsize=8.0, fontweight="bold")
    inset.spines["top"].set_visible(False)
    inset.spines["right"].set_visible(False)
    for idx_i, val_i in enumerate(l2_vals):
        va_i = "bottom" if val_i >= 0 else "top"
        dy_i = 0.7 if val_i >= 0 else -0.9
        inset.text(idx_i, val_i + dy_i, f"{val_i:+.2f}%", ha="center", va=va_i, fontsize=7.2, fontweight="bold")

    # ------------------------------------------------------------------
    # Panel (C): R014-Theorem-II Partial-ID Coupling & Slepian-Wolf Refutation
    # ------------------------------------------------------------------
    ax_c = axes[1, 0]
    t_grid = np.linspace(0.0, 0.10, 201)
    lam = 0.03
    r_oracle_ab = (
        0.5 * np.minimum(np.minimum(0.9 - t_grid, t_grid), lam * (0.9))
        + 2.0 * 0.5 * np.minimum(np.minimum(t_grid, 0.1 - t_grid), lam * 0.1)
        + 0.5 * np.minimum(np.minimum(0.1 - t_grid, 0.8 + t_grid), lam * 0.9)
    )
    r_rob_ab = np.full_like(t_grid, 0.0300)
    r_rob_ac = np.full_like(t_grid, 0.0278)
    r_fb = np.full_like(t_grid, 0.02355)
    r_sw = np.full_like(t_grid, thm["R014_Theorem_II_PartialID_SlepianWolf_and_MutuallyExclusiveGate"]["slepian_wolf_syndrome_refutation"]["R_SW_fair_1049B"])
    r_rob_abc = np.full_like(t_grid, 0.0193)

    ax_c.plot(t_grid, r_rob_ab, "--", color=PALETTE["neutral"], lw=1.7, label="Minimax R_rob*(A,B)=0.0300")
    ax_c.plot(t_grid, r_rob_ac, "-.", color=PALETTE["amber"], lw=1.9, label="Weak indep. R_rob*(A,C)=0.0278")
    ax_c.plot(t_grid, r_oracle_ab, ":", color=PALETTE["violet"], lw=2.0, label="Point-ID Oracle R_t*(A,B)")
    ax_c.plot(t_grid, r_fb, "-", color=PALETTE["red_strong"], lw=2.2, label="2-Slot 9B-FB R_fb=0.02355")
    ax_c.plot(t_grid, r_sw, "-", color=PALETTE["blue_main"], lw=2.6, label="Non-FB Syndrome R_SW=0.02255")
    ax_c.plot(t_grid, r_rob_abc, "--", color=PALETTE["green_3"], lw=1.9, label="3-Modal R_rob*(A,B,C)=0.0193")

    ax_c.fill_between(t_grid, r_sw, r_fb, color=PALETTE["green_2"], alpha=0.38)
    ax_c.set_xlim(0.0, 0.10)
    ax_c.set_ylim(0.0122, 0.0368)
    ax_c.set_xlabel("Unidentified False-Positive Coupling t = Pr(A=1, B=1 | Y=0)")
    ax_c.set_ylabel("Selective Classification Risk (λ = 0.03)")
    ax_c.set_title("(C) Theorem II: Side-Info Syndrome Beats 9B Feedback @ 1049 B")
    ax_c.grid(True, linestyle=":", alpha=0.45)
    ax_c.legend(loc="upper center", ncol=2, fontsize=7.6, columnspacing=1.0)

    ax_c.annotate(
        "Open-encoding refutation @ 1,049 B:\n2,560b HB syndrome (Pe<=2.2e-21) + 1,608b raw C\nbeats 9B feedback by -0.00100 without feedback!",
        xy=(0.048, 0.02255),
        xytext=(0.022, 0.0133),
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F4F8FD", edgecolor=PALETTE["blue_main"], lw=1.0),
        arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=1.2),
    )

    # ------------------------------------------------------------------
    # Panel (D): R014-Theorem-III Continuous Gaussian 3rd-Order Harsanyi Synergy
    # ------------------------------------------------------------------
    ax_d = axes[1, 1]
    gammas = np.linspace(0.0, 4.0, 240)
    d3_g = (
        norm_cdf(np.sqrt(3.0) * gammas)
        - 3.0 * norm_cdf(np.sqrt(2.0) * gammas)
        + 3.0 * norm_cdf(gammas)
        - 0.5
    )
    sym_gain_pp = 100.0 * d3_g / 16.0  # theta = 0.5 => (theta/8)*D3 = D3/16
    tol_delta_pp = 100.0 * (0.5 / 8.0) * (2.0 * d3_g)  # |delta| < (theta/8)*|2*D3| = D3/8

    ax_d.plot(gammas, 100.0 * d3_g / 10.0, "--", color=PALETTE["violet"], lw=1.8, label="Scaled Harsanyi 0.1 × D3(γ) (%)")
    ax_d.plot(gammas, tol_delta_pp, "-.", color=PALETTE["teal"], lw=2.0, label="Max tolerable asymmetry |δ|_crit (pp, θ=0.5)")
    ax_d.plot(gammas, sym_gain_pp, "-", color=PALETTE["blue_main"], lw=2.6, label="Symmetric 3-of-4 gating gain D3(γ)/16 (pp)")

    # Plot hard-voting witness & asymmetric gamma=(1,1,1,0) collapse point
    ax_d.scatter([1.0], [2.1484], color=PALETTE["green_3"], s=55, zorder=5, label="Hard-vote witness 11/512 = 2.15 pp")
    ax_d.scatter([1.0], [0.0], color=PALETTE["red_strong"], marker="X", s=75, zorder=6, label="Asymmetric γ=(1,1,1,0): |δ|=6.73pp => J=0")

    ax_d.axhline(3.125, color=PALETTE["neutral"], linestyle=":", lw=1.4)
    ax_d.set_xlim(0.0, 4.0)
    ax_d.set_ylim(-0.35, 7.2)
    ax_d.set_xlabel("Per-Branch Continuous Gaussian SNR Parameter γ = |μ| / σ")
    ax_d.set_ylabel("Accuracy Gain / Asymmetry Threshold (pp)")
    ax_d.set_title("(D) Theorem III: Pairwise-Indep. 3rd-Order Harsanyi Synergy")
    ax_d.grid(True, linestyle=":", alpha=0.45)
    ax_d.legend(loc="upper left", fontsize=8.0)

    ax_d.annotate(
        "D3'(γ) > 0 ∀γ>0 (disc. 18-12√3 < 0)\nlim D3(γ) = 0.50 => sup gain = 3.125 pp\n(driven by 12.5 pp all-erasure shift;\n swamped when |δ| >= θ|D3_123+D3_124|/8)",
        xy=(2.6, 2.98),
        xytext=(1.42, 0.55),
        fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFF9F8", edgecolor=PALETTE["red_strong"], lw=1.0),
        arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=1.2),
    )

    png_path = out_dir / "fig_r014_diagnostic.png"
    pdf_path = out_dir / "fig_r014_diagnostic.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved: {png_path} ({png_path.stat().st_size} B) and {pdf_path} ({pdf_path.stat().st_size} B)")


if __name__ == "__main__":
    main()
