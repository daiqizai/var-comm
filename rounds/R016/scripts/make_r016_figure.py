#!/usr/bin/env python3
"""Render publication-grade 4-panel R016 diagnostic figure (300 DPI PNG + vector PDF)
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
    "neutral": "#9E9E9E",
    "neutral_light": "#D5D5D5",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "amber": "#D9822B",
}


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "font.size": 10.5,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.2,
            "axes.linewidth": 1.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 9.3,
            "ytick.labelsize": 9.3,
            "xtick.major.width": 1.2,
            "ytick.major.width": 1.2,
            "legend.frameon": False,
            "legend.fontsize": 8.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def main() -> None:
    apply_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    exp1 = json.loads((ROUND_DIR / "exp1_fermi_trajectory_vs_2d_haar" / "results" / "dev_summary.json").read_text(encoding="utf-8"))
    exp2 = json.loads((ROUND_DIR / "exp2_ndbc_stationary_quadratic_wave" / "results" / "dev_summary.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.6))
    fig.subplots_adjust(left=0.075, right=0.98, top=0.93, bottom=0.085, wspace=0.25, hspace=0.34)

    # -----------------------------------------------------------------------
    # Panel (a): R016-EXP1 (DS-049, G=166 2014-2019 Fermi GRBs, 48 B & 96 B)
    # -----------------------------------------------------------------------
    ax = axes[0, 0]
    m_keys = [
        ("G1_StaticGlobal_SpectralTilt", "G1 Static\nTilt"),
        ("G3_Dynamic1D_HaarTilt_Rank1", "G3 1D\nRank-1"),
        ("G4_Dynamic_Rank2_LogInteraction", "G4 1D\nRank-2"),
        ("G6_2D_Haar_Interaction", "G6 2D Haar\n(R013)"),
        ("G5_Learned_2Template_PositiveMixture", "G5 2-Tmpl\nLearned"),
        ("G7_Hybrid_Rank1_Plus_Sparse2D", "G7 Hybrid\n1D+2D"),
        ("G2_BgPlusFixedSource_2Template", "G2 Bg+Src\nNull (1D)"),
    ]
    x = np.arange(len(m_keys))
    w = 0.27
    s_xdet_48 = [1e3 * exp1["results_by_budget"]["48B"][k]["S_xdet_mean"] for k, _ in m_keys]
    s_thin_48 = [1e3 * exp1["results_by_budget"]["48B"][k]["S_thin_mean"] for k, _ in m_keys]
    s_xdet_96 = [1e3 * exp1["results_by_budget"]["96B"][k]["S_xdet_mean"] for k, _ in m_keys]
    s_fit_96 = [1e3 * exp1["results_by_budget"]["96B"][k]["S_same_tx_fit_mean"] for k, _ in m_keys]

    ax.bar(x - w, s_xdet_48, width=w, color=PALETTE["blue_main"], label="48 B Cross-Det $S_{\\mathrm{xdet}}$")
    ax.bar(x, s_thin_48, width=w, color=PALETTE["teal"], label="48 B 50/50 Thinning $S_{\\mathrm{thin}}$")
    ax.bar(x + w, s_xdet_96, width=w, color=PALETTE["blue_secondary"], alpha=0.82, label="96 B Cross-Det $S_{\\mathrm{xdet}}$")
    ax.plot(
        x + w,
        s_fit_96,
        color=PALETTE["red_strong"],
        marker="o",
        markersize=5.5,
        linewidth=1.6,
        linestyle="--",
        label="96 B In-Table Fit $S_{\\mathrm{tx}}$ (shot noise)",
    )

    ax.axhline(0.0, color="#444444", linewidth=0.9, linestyle=":")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in m_keys], fontsize=8.4)
    ax.set_ylabel("Interaction Gain ($10^{-3}$ bits / photon)")
    ax.set_ylim(-0.35, 5.75)
    ax.set_title("(a) R016-EXP1 (DS-049 GRBs): 1D Bg+Src Mixture Null Beats 2D Haar")
    ax.legend(loc="upper left", ncol=1)
    ax.annotate(
        "G2 Bg+Src Null: +45% vs 2D Haar (48B)\n+62% (96B), 0 intrinsic evolution!",
        xy=(6 - w, s_xdet_48[6] + 0.08),
        xytext=(2.55, 4.75),
        fontsize=8.3,
        fontweight="bold",
        color=PALETTE["blue_main"],
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "none", "alpha": 0.92},
        arrowprops={"arrowstyle": "->", "color": PALETTE["blue_main"], "lw": 1.2},
    )

    # -----------------------------------------------------------------------
    # Panel (b): R016-EXP2 (DS-050, 32 Unseen NDBC Buoys) Rate-Distortion
    # -----------------------------------------------------------------------
    ax = axes[0, 1]
    budgets = np.array([24, 40, 64], dtype=np.float64)
    series_b = [
        ("W6_Fixed_47Bin_DCT", "W6 47-Bin DCT (0 B)", PALETTE["neutral"], "s", "--"),
        ("W1_Global_Variance_EOF", "W1 Global EOF (0 B)", PALETTE["teal"], "^", "-."),
        ("W2_Nominal_TaskJacobian_KLT", "W2 Nominal Jac KLT (0 B, R014)", PALETTE["amber"], "v", "-"),
        ("W3_Expected_Sensitivity_KLT", "W3 Expected Sens KLT (0 B)", PALETTE["red_strong"], "D", ":"),
        ("W4_Direct_TaskStats_Plus_CondResidual", "W4 Direct 4B Stats + Residual (0 B)", PALETTE["violet"], "P", "-"),
        ("W5_ClosedLoop_1B_SwitchedShrinkage_KLT", "W5 Closed-Loop 1B Switched KLT", PALETTE["blue_main"], "o", "-"),
    ]
    for key, lbl, col, mk, ls in series_b:
        ys = [exp2["results_by_budget"][f"{int(b)}B"][key]["D_total_mean"] for b in budgets]
        lw = 2.4 if key.startswith("W5") else 1.65
        ax.plot(budgets, ys, label=lbl, color=col, marker=mk, markersize=6.0, linewidth=lw, linestyle=ls)

    # Plot W5 K=1 open-loop failure point at 40 B
    k1_40 = exp2["compute_cost_ledger"]["W5_40B_prescreen_compute_cap_curve"]["K_1"]["D_total_40B_mean"]
    k16_40 = exp2["compute_cost_ledger"]["W5_40B_prescreen_compute_cap_curve"]["K_16"]["D_total_40B_mean"]
    ax.scatter([40.0], [k1_40], color=PALETTE["red_strong"], marker="X", s=65, zorder=6, label="W5 Open-Loop K=1 (40 B)")
    ax.scatter([40.0], [k16_40], color=PALETTE["green_3"], marker="*", s=85, zorder=6, label="W5 Pre-Screen K=16 (7.4 ms)")

    ax.set_yscale("log")
    ax.set_xticks([24, 40, 64])
    ax.set_xticklabels(["24 B\n(112 b net)", "40 B (Primary)\n(240 b net)", "64 B\n(432 b net)"])
    ax.set_ylabel("Normalized Composite Distortion $D_{\\mathrm{total}}$ (log)")
    ax.set_ylim(8e-6, 0.14)
    ax.set_title("(b) R016-EXP2 (DS-050 Wave Buoys): 1B Switched KLT vs 0B Assassins")
    ax.legend(loc="lower left", fontsize=7.8, ncol=1)
    ax.annotate(
        "W5 (40 B): -77.0% vs W4 (32/32 buoys!)\nCluster 98.75% CI > 0 (H3 Pass, H2 Fail)",
        xy=(40.0, exp2["results_by_budget"]["40B"]["W5_ClosedLoop_1B_SwitchedShrinkage_KLT"]["D_total_mean"]),
        xytext=(39.5, 1.45e-2),
        fontsize=8.3,
        fontweight="bold",
        color=PALETTE["blue_main"],
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "none", "alpha": 0.92},
        arrowprops={"arrowstyle": "->", "color": PALETTE["blue_main"], "lw": 1.2},
    )

    # -----------------------------------------------------------------------
    # Panel (c): Mechanism Intervention — Fixed G_bar Regime Sparsity Sweep
    # -----------------------------------------------------------------------
    ax = axes[1, 0]
    sweep = exp2["mechanism_intervention_fixed_G_bar"]["fixed_G_bar_sparsity_sweep"]
    pis = np.array([row["pi_sparsity"] for row in sweep])
    mse_glob = np.array([row["global_0B_36bit_mse"] for row in sweep])
    mse_sw = np.array([row["switched_1B_28bit_mse"] for row in sweep])
    gains_pct = np.array([row["relative_gain_switched_vs_global_pct"] for row in sweep])

    ax.plot(pis, mse_glob, color=PALETTE["red_strong"], marker="s", markersize=6.2, linewidth=2.0, label="0 B Global Expected-Sens KLT (36 b)")
    ax.plot(pis, mse_sw, color=PALETTE["blue_main"], marker="o", markersize=6.5, linewidth=2.3, label="1 B Switched Local KLT (8 b idx + 28 b)")
    ax.fill_between(pis, mse_sw, mse_glob, color=PALETTE["blue_secondary"], alpha=0.13)

    for px, yg, ys, gp in zip(pis, mse_glob, mse_sw, gains_pct):
        y_txt = max(ys - 1.35, 0.55) if px < 1.0 else ys + 0.9
        ax.text(px, y_txt, f"-{gp:.1f}%", ha="center", fontsize=8.4, fontweight="bold", color=PALETTE["blue_main"])

    ax.set_xticks(pis)
    ax.set_xlabel("Per-Regime Jacobian Sparsity Concentration $\\pi$ (at Invariant $\\Sigma=I,\\ \\bar{G}$)")
    ax.set_ylabel("Quadratic Operator MSE (with 2nd-Moment Corr.)")
    ax.set_ylim(-0.6, 18.2)
    ax.set_title("(c) Mechanism Intervention: Why Global $\\bar{G}$ Fails & 1B Switch Wins")
    ax.legend(loc="upper right")
    ax.text(
        0.02,
        2.1,
        "Exact Invariance Verified:\n$\\max_\\pi \\|\\bar{G}(\\pi) - \\bar{G}(0)\\|_\\infty = 2.2\\times 10^{-16}$\nGlobal $\\bar{G}$ averages regime-shifted\nJacobians; 1 B index isolates active band.",
        fontsize=8.3,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F5F7FA", "edgecolor": "#C8D1DC"},
    )

    # -----------------------------------------------------------------------
    # Panel (d): Layer-2 Billed 9 B Feedback Opportunity-Cost Crossover (Theorem III)
    # -----------------------------------------------------------------------
    ax = axes[1, 1]
    # Normalize each case by its unrefunded baseline scale (relative % improvement over unrefunded / stateless!)
    # Express G_info, G_refund, G_net as % of stateless refund envelope scale so all 4 cases compare cleanly!
    l2_e1_r0 = exp1["layer2_96B_erasure_and_billed_9B_feedback"]["correlated_erasure_and_billed_9B_feedback"]["rho_0.0"]
    l2_e1_r9 = exp1["layer2_96B_erasure_and_billed_9B_feedback"]["correlated_erasure_and_billed_9B_feedback"]["rho_0.9"]
    l2_ca = exp2["layer2_40B_private_query_billed_9B_feedback"]["case_A_scalar_4functional_query_k2B_outside_TheoremIII_window"]
    l2_cb = exp2["layer2_40B_private_query_billed_9B_feedback"]["case_B_4subband_vector_query_k21B_inside_TheoremIII_window"]

    # Convert to standardized z-effect or relative % net gain vs stateless refund envelope:
    # For EXP1 (higher score better, ref = S_xdet scale 0.0015 bits/photon -> express in mBits/photon for EXP1? Better:
    # plot paired t / effect % or normalized gain G / |G_refund| so G_refund == +1.0 unit of +9 B opportunity cost!)
    # Wait: normalizing by G_refund > 0 makes the Theorem-III threshold G_info / G_refund == 1.0 a UNIVERSAL HORIZONTAL LINE!
    cases = [
        "EXP1 96B ARQ\n($\\rho=0.0$ Erasure)\nConcave $V_0$",
        "EXP1 96B ARQ\n($\\rho=0.9$ Burst)\nConcave $V_0$",
        "EXP2 40B Query\n4 Scalars ($k=2$B)\n$4k=8 < 9$B",
        "EXP2 40B Query\n4 Subbands ($k=21$B)\n$21 \\leq B < 75$B",
    ]
    g_refs = np.array(
        [
            l2_e1_r0["G_refund_bits_per_photon"],
            l2_e1_r9["G_refund_bits_per_photon"],
            l2_ca["G_refund"],
            l2_cb["G_refund"],
        ],
        dtype=np.float64,
    )
    g_infos = np.array(
        [
            l2_e1_r0["G_info_bits_per_photon"],
            l2_e1_r9["G_info_bits_per_photon"],
            l2_ca["G_info"],
            l2_cb["G_info"],
        ],
        dtype=np.float64,
    )
    g_nets = np.array(
        [
            l2_e1_r0["G_net_feedback_minus_stateless_envelope"]["mean"],
            l2_e1_r9["G_net_feedback_minus_stateless_envelope"]["mean"],
            l2_ca["G_net_refund_minus_feedback_loss_ci"]["mean"],
            l2_cb["G_net_refund_minus_feedback_loss_ci"]["mean"],
        ],
        dtype=np.float64,
    )
    ci_los = np.array(
        [
            l2_e1_r0["G_net_feedback_minus_stateless_envelope"]["ci_9875_low"],
            l2_e1_r9["G_net_feedback_minus_stateless_envelope"]["ci_9875_low"],
            l2_ca["G_net_refund_minus_feedback_loss_ci"]["ci_9875_low"],
            l2_cb["G_net_refund_minus_feedback_loss_ci"]["ci_9875_low"],
        ],
        dtype=np.float64,
    )
    ci_his = np.array(
        [
            l2_e1_r0["G_net_feedback_minus_stateless_envelope"]["ci_9875_high"],
            l2_e1_r9["G_net_feedback_minus_stateless_envelope"]["ci_9875_high"],
            l2_ca["G_net_refund_minus_feedback_loss_ci"]["ci_9875_high"],
            l2_cb["G_net_refund_minus_feedback_loss_ci"]["ci_9875_high"],
        ],
        dtype=np.float64,
    )

    ratio_info = g_infos / g_refs
    ratio_net = g_nets / g_refs
    err_lo = (g_nets - ci_los) / g_refs
    err_hi = (ci_his - g_nets) / g_refs

    xd = np.arange(len(cases))
    wd = 0.34
    ax.bar(xd - wd / 2, ratio_info, width=wd, color=PALETTE["blue_secondary"], alpha=0.85, label="Gross Info Gain $G_{\\mathrm{info}} / G_{\\mathrm{refund}}$")
    net_colors = [PALETTE["red_strong"] if v <= 0.0 else PALETTE["green_3"] for v in ratio_net]
    ax.bar(
        xd + wd / 2,
        ratio_net,
        width=wd,
        color=net_colors,
        yerr=np.vstack([np.maximum(err_lo, 0.0), np.maximum(err_hi, 0.0)]),
        capsize=3.5,
        error_kw={"elinewidth": 1.3, "ecolor": "#222222"},
        label="Net Billed Gain $G_{\\mathrm{net}} / G_{\\mathrm{refund}}$ (98.75% CI)",
    )
    ax.axhline(1.0, color=PALETTE["amber"], linewidth=1.4, linestyle="--", label="+9 B Refund Break-Even ($G_{\\mathrm{info}} = G_{\\mathrm{refund}}$)")
    ax.axhline(0.0, color="#333333", linewidth=1.0)

    ax.set_xticks(xd)
    ax.set_xticklabels(cases, fontsize=8.3)
    ax.set_ylabel("Normalized Gain (Units of $+9\\,\\mathrm{B}$ Stateless Refund)")
    ax.set_ylim(-1.82, 1.92)
    ax.set_title("(d) R016-Theorem-III Verified: +9B Stateless Refund Crossover Law")
    ax.legend(loc="upper left", fontsize=7.8)
    ax.annotate(
        "Inside Thm-III Window:\n-42.2% vs 40B Stateless\n(31/32 unseen buoys!)",
        xy=(3 + wd / 2, ratio_net[3] + err_hi[3] + 0.03),
        xytext=(1.95, 1.28),
        fontsize=8.2,
        fontweight="bold",
        color="#1E7A3A",
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "white", "edgecolor": "none", "alpha": 0.92},
        arrowprops={"arrowstyle": "->", "color": "#1E7A3A", "lw": 1.2},
    )

    fig.suptitle(
        "R016 Cycle-4 Adversarial Finale: Physical Mixture Null (DS-049), 1B Switched KLT (DS-050), and Billed Conditioning Law",
        fontsize=12.4,
        fontweight="bold",
        y=0.98,
    )

    png_path = FIG_DIR / "fig_r016_diagnostic.png"
    pdf_path = FIG_DIR / "fig_r016_diagnostic.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved {png_path} ({png_path.stat().st_size} B) and {pdf_path} ({pdf_path.stat().st_size} B)")


if __name__ == "__main__":
    main()
