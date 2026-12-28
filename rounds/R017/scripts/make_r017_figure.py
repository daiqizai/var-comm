#!/usr/bin/env python3
"""Render publication-grade 4-panel R017 diagnostic figure (300 DPI PNG + vector PDF)
following figures4papers conventions (PALETTE, top/right spines off, frameless legends, zero overlap).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROUND_DIR = Path(__file__).resolve().parents[1]
FIG_DIR = ROUND_DIR / "figures"

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_2": "#AADCA9",
    "green_3": "#56B870",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral": "#8E8E8E",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "amber": "#D9822B",
}


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "font.size": 10.2,
            "axes.titlesize": 10.9,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.0,
            "axes.linewidth": 1.35,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 9.1,
            "ytick.labelsize": 9.1,
            "xtick.major.width": 1.15,
            "ytick.major.width": 1.15,
            "legend.frameon": False,
            "legend.fontsize": 8.3,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def main() -> None:
    apply_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    exp1 = json.loads(
        (ROUND_DIR / "exp1_intermagnet_incoherent_complement_switch" / "results" / "dev_summary.json").read_text(encoding="utf-8")
    )
    exp2 = json.loads(
        (ROUND_DIR / "exp2_sdss_lanczos_quadrature_spectra" / "results" / "dev_summary.json").read_text(encoding="utf-8")
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.8))
    fig.subplots_adjust(left=0.075, right=0.98, top=0.93, bottom=0.085, wspace=0.24, hspace=0.35)

    # -----------------------------------------------------------------------
    # Panel (a): R017-EXP1 (DS-051 INTERMAGNET 32 Unseen Observatories) Rate-Distortion
    # -----------------------------------------------------------------------
    ax = axes[0, 0]
    budgets1 = np.array([28, 44, 76], dtype=np.float64)
    series_a = [
        ("M1_Global_DCT_DynamicScale", "M1 Global DCT + 1B Scale (0B idx)", PALETTE["red_strong"], "s", "-"),
        ("M2_Global_ExpectedSens_KLT_DynamicScale", "M2 Global ExpSens KLT + 1B Scale", PALETTE["amber"], "^", "--"),
        ("M3_Direct_4B_TaskStats_Plus_DCT_Residual", "M3 Direct 4B Task Stats + DCT", PALETTE["neutral"], "v", ":"),
        ("M5_Switched1B_SplitScale_UnmixedKLT", "M5 Switched 1B + Split Scale (K=8)", PALETTE["violet"], "D", "-."),
        ("M6_Switched1B_SplitScale_PhysIncoherentHybrid", "M6 Switched 1B + Phys-Incoh (K=8)", PALETTE["blue_main"], "o", "-"),
    ]
    for key, lbl, col, mk, ls in series_a:
        ys = [exp1["dev_eval"]["table"][f"{int(b)}B"][key]["d_total_mean"] for b in budgets1]
        lw = 2.25 if key in ("M1_Global_DCT_DynamicScale", "M6_Switched1B_SplitScale_PhysIncoherentHybrid") else 1.55
        ax.plot(budgets1, ys, label=lbl, color=col, marker=mk, markersize=5.8, linewidth=lw, linestyle=ls)

    k1_44 = exp1["dev_eval"]["prescreen_complexity_curve_44B_M6"]["K_1"]["d_total_mean"]
    k256_44 = exp1["dev_eval"]["prescreen_complexity_curve_44B_M6"]["K_256"]["d_total_mean"]
    ax.scatter([44.0], [k1_44], color=PALETTE["blue_secondary"], marker="x", s=55, linewidths=1.8, zorder=5, label="M6 44B K=1 Open-Loop (0.54 ms)")
    ax.scatter([44.0], [k256_44], color=PALETTE["green_3"], marker="*", s=95, zorder=5, label="M6 44B K=256 Exhaustive (118 ms)")

    ax.set_yscale("log")
    ax.set_xticks([28, 44, 76])
    ax.set_xticklabels(["28 B\n(3.3 b/dim)", "44 B Primary\n(6.0 b/dim)", "76 B High-Rate\n(10.8 b/dim)"])
    ax.set_ylabel("Composite Distortion $D_{\\mathrm{total}}$ (log)")
    ax.set_ylim(8e-8, 1.2e0)
    ax.set_title("(a) R017-EXP1 (DS-051 Geomag): 0B DCT+Scale Beats K=8; H1/H2 Falsified")
    ax.legend(loc="lower left", fontsize=7.7)
    ax.annotate(
        "76B Tail p95: M6 cuts M5 by -48.5%\nyet 0B DCT+1B Scale still wins 2.2x!",
        xy=(76, exp1["dev_eval"]["table"]["76B"]["M6_Switched1B_SplitScale_PhysIncoherentHybrid"]["d_total_mean"]),
        xytext=(48.5, 1.8e-4),
        fontsize=8.0,
        fontweight="bold",
        color=PALETTE["blue_main"],
        bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "none", "alpha": 0.9},
        arrowprops={"arrowstyle": "->", "color": PALETTE["blue_main"], "lw": 1.1},
    )

    # -----------------------------------------------------------------------
    # Panel (b): Frozen-Bank Impulse Width x Protected Ratio Intervention (76 B)
    # -----------------------------------------------------------------------
    ax = axes[0, 1]
    widths_w = np.array([1, 2, 4, 8, 16], dtype=np.float64)
    grid_imp = exp1["frozen_impulse_intervention_76B"]["grid"]
    m5_r0 = [grid_imp[f"w{int(w)}_rho0.00"]["m5_d_wave_mean"] for w in widths_w]
    m6_r0 = [grid_imp[f"w{int(w)}_rho0.00"]["m6_d_wave_mean"] for w in widths_w]
    m5_r5 = [grid_imp[f"w{int(w)}_rho0.50"]["m5_d_wave_mean"] for w in widths_w]
    m6_r5 = [grid_imp[f"w{int(w)}_rho0.50"]["m6_d_wave_mean"] for w in widths_w]
    m5_r1 = [grid_imp[f"w{int(w)}_rho1.00"]["m5_d_wave_mean"] for w in widths_w]
    m6_r1 = [grid_imp[f"w{int(w)}_rho1.00"]["m6_d_wave_mean"] for w in widths_w]

    ax.plot(widths_w, m5_r0, color=PALETTE["red_strong"], marker="s", linewidth=2.1, linestyle="-", label="M5 Unmixed ($\\rho=0$ Complement Spike)")
    ax.plot(widths_w, m5_r5, color=PALETTE["amber"], marker="^", linewidth=1.6, linestyle="--", label="M5 Unmixed ($\\rho=0.50$)")
    ax.plot(widths_w, m6_r0, color=PALETTE["blue_main"], marker="o", linewidth=2.2, linestyle="-", label="M6 Phys-Incoherent ($\\rho=0$)")
    ax.plot(widths_w, m6_r5, color=PALETTE["teal"], marker="D", linewidth=1.6, linestyle="--", label="M6 Phys-Incoherent ($\\rho=0.50$)")
    ax.plot(widths_w, m6_r1, color=PALETTE["green_3"], marker="P", linewidth=1.5, linestyle=":", label="M6 Pure Protected ($\\rho=1.0$)")

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([1, 2, 4, 8, 16])
    ax.set_xticklabels(["1 min", "2 min", "4 min", "8 min", "16 min"])
    ax.set_xlabel("Injected Transient Impulse Width $w$")
    ax.set_ylabel("76 B Waveform Distortion $D_{\\mathrm{wave}}$ (log)")
    ax.set_ylim(1.5e-7, 1.2)
    ax.set_title("(b) Frozen-Mode Impulse Mechanism: -99.994% Crest Rescue at $w=1,\\rho=0$")
    ax.legend(loc="upper right", fontsize=7.9)
    ax.annotate(
        "$\\mu_{\\mathrm{phys}}: 3.74 \\to 1.43$\n-99.994% MSE at $w=1$",
        xy=(1.0, m6_r0[0]),
        xytext=(1.7, 3.5e-5),
        fontsize=8.2,
        fontweight="bold",
        color=PALETTE["blue_main"],
        bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "none", "alpha": 0.9},
        arrowprops={"arrowstyle": "->", "color": PALETTE["blue_main"], "lw": 1.1},
    )

    # -----------------------------------------------------------------------
    # Panel (c): Layer-2 Lossy Reverse 9 B Query Crossover (Epsilon) & Convex ACK Collapse
    # -----------------------------------------------------------------------
    ax = axes[1, 0]
    eps_q = exp1["layer2_epsilon_and_zeta"]["epsilon_lossy_reverse_9B_query_44B"]["four_interval_12D_query"]
    q_grid = np.array([0.0, 0.15, 0.30, 0.45, 0.60], dtype=np.float64)
    g_means = np.array([1e3 * eps_q["q_fb_sweep"][f"q_fb_{q:.2f}"]["net_gain_ds_minus_dadapt"] for q in q_grid])
    g_lo = np.array([1e3 * eps_q["q_fb_sweep"][f"q_fb_{q:.2f}"]["ci9875_low"] for q in q_grid])
    g_hi = np.array([1e3 * eps_q["q_fb_sweep"][f"q_fb_{q:.2f}"]["ci9875_high"] for q in q_grid])

    ax.axhline(0.0, color="#333333", linewidth=1.1, linestyle="--")
    ax.fill_between(q_grid * 100.0, g_lo, g_hi, color=PALETTE["blue_secondary"], alpha=0.18, label="98.75% Observatory-Cluster CI")
    ax.plot(
        q_grid * 100.0,
        g_means,
        color=PALETTE["blue_main"],
        marker="o",
        markersize=6.0,
        linewidth=2.2,
        label="4-Subblock Query Net Gain (35B+9B vs 44B)",
    )

    q_th_pct = 100.0 * eps_q["q_star_3point_theory"]
    q_mc_pct = 100.0 * eps_q["q_star_empirical_mc_zero_crossing"]
    ax.axvline(q_th_pct, color=PALETTE["red_strong"], linewidth=1.5, linestyle=":", label=f"3-Point Theory $q^* = {q_th_pct:.2f}\\%$ (MC {q_mc_pct:.2f}%)")

    # Overlay Zeta equal-marginal 81 B net gain across r scaled onto secondary x-info note
    zeta_r25 = 1e3 * exp1["layer2_epsilon_and_zeta"]["zeta_equal_marginal_correlated_erasure_81B"]["q_ack_0.00"]["r_0.250"]["net_gain_over_stateless_envelope"]
    ax.set_xlabel("Reverse 9 B Query Packet Erasure Rate $q_{\\mathrm{fb}}$ (%)")
    ax.set_ylabel("Net Gain vs 44 B Stateless Refund ($\\times 10^{-3}$)")
    ax.set_xlim(-2.0, 62.0)
    ax.set_ylim(-5.0, 1.55)
    ax.set_title("(c) Layer-2 Lossy Feedback: Exact 3-Point $q^*=11.9\\%$ & Convex Collapse")
    ax.legend(loc="lower left", fontsize=8.0)
    ax.annotate(
        f"$q_{{\\mathrm{{fb}}}}=0$: 32/32 obs win (-99.9999%)\n$q_{{\\mathrm{{fb}}}}=15\\%$: net LOSS (-39.4%, 8.4x convex $D_F$)\n81B Equal-Marginal ACK ($r=0.25$): {zeta_r25:.2f}e-3 < 0",
        xy=(15.0, g_means[1]),
        xytext=(19.5, -1.75),
        fontsize=8.0,
        color="#222222",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F8F9FA", "edgecolor": "#CCCCCC", "alpha": 0.94},
        arrowprops={"arrowstyle": "->", "color": PALETTE["red_strong"], "lw": 1.15},
    )

    # -----------------------------------------------------------------------
    # Panel (d): R017-EXP2 (DS-052 SDSS DR17 Optical Spectra, 42 B m=8) Aliasing Cliff
    # -----------------------------------------------------------------------
    ax = axes[1, 1]
    sigmas = np.array([0.005, 0.010, 0.020, 0.040, 0.080, 0.125, 0.250], dtype=np.float64)
    sig_keys = [f"{s:.3f}" for s in sigmas]
    t42 = exp2["dev_eval"]["table"]["42B"]

    series_d = [
        ("S5_QueryWeighted_Empirical_KLT", "S5 Query-Weighted KLT (Winner)", PALETTE["blue_main"], "o", "-"),
        ("S1_EqualWidth_PositiveBins", "S1 Equal-Width 32 Positive Bins", PALETTE["green_3"], "s", "--"),
        ("S2_Direct_Chebyshev_Moments_Jackson", "S2 Direct 16 Chebyshev Moments", PALETTE["teal"], "^", "-."),
        ("S4_Empirical_Spectrum_KLT", "S4 Unweighted Empirical KLT", PALETTE["amber"], "v", ":"),
        ("S7_Lanczos_GaussianQuadrature_Packet", "S7 Lanczos Quadrature (m=8 Dirac)", PALETTE["red_strong"], "D", "-"),
        ("S3_FeasibleMomentProj_ReceiverQuadrature", "S3 Moment-Cone Proj + Rx Lanczos", PALETTE["violet"], "x", "--"),
    ]
    for key, lbl, col, mk, ls in series_d:
        ys = [t42[key]["by_sigma_pos_mse"][sk] for sk in sig_keys]
        lw = 2.25 if key in ("S5_QueryWeighted_Empirical_KLT", "S7_Lanczos_GaussianQuadrature_Packet") else 1.55
        ax.plot(sigmas, ys, label=lbl, color=col, marker=mk, markersize=5.6, linewidth=lw, linestyle=ls)

    ax.axvline(0.125, color="#555555", linewidth=1.0, linestyle=":")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(sigmas)
    ax.set_xticklabels(["0.005", "0.01", "0.02", "0.04", "0.08", "0.125", "0.25"])
    ax.set_xlabel("Post-Hoc Photometric Filter Bandwidth $\\sigma$ (normalized $\\lambda \\in [-1,1]$)")
    ax.set_ylabel("42 B Normalized Photometric MSE (log)")
    ax.set_ylim(2e-9, 45.0)
    ax.set_title("(d) R017-EXP2 (DS-052 SDSS 42B): Dirac-Comb Aliasing Falsifies H3 (K09)")
    ax.legend(loc="lower left", fontsize=7.6, ncol=1)
    ax.annotate(
        "Dirac-comb aliasing ($\\sigma < \\Delta x/2$):\nS7 = S3 (0.0018% gap), crushed\n7,537x by S5 Query-Weighted KLT!",
        xy=(0.020, t42["S7_Lanczos_GaussianQuadrature_Packet"]["by_sigma_pos_mse"]["0.020"]),
        xytext=(0.023, 0.30),
        fontsize=8.0,
        fontweight="bold",
        color=PALETTE["red_strong"],
        bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "none", "alpha": 0.9},
        arrowprops={"arrowstyle": "->", "color": PALETTE["red_strong"], "lw": 1.15},
    )

    out_png = FIG_DIR / "fig_r017_diagnostic.png"
    out_pdf = FIG_DIR / "fig_r017_diagnostic.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"R017_FIGURE_SAVED_OK: png={out_png.stat().st_size}B pdf={out_pdf.stat().st_size}B")


if __name__ == "__main__":
    main()
