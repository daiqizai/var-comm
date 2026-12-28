#!/usr/bin/env python3
"""Render Round 9 publication-grade 4-panel diagnostic figure following scientific-figure-making."""
from __future__ import annotations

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
    "green_3": "#58A55C",
    "red_strong": "#B64342",
    "neutral": "#8E8E8E",
    "teal": "#42949E",
    "violet": "#9A4D8E",
}


def apply_house_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial", "sans-serif"],
            "font.size": 10.3,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.2,
            "axes.linewidth": 1.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
            "legend.frameon": False,
            "legend.fontsize": 8.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def main() -> None:
    apply_house_style()
    s1 = json.loads((REPO_ROOT / "rounds/round9/experiments/EXP-R9-01/summary_dev.json").read_text(encoding="utf-8"))
    s2 = json.loads((REPO_ROOT / "rounds/round9/experiments/EXP-R9-02/summary_dev.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 8.8))
    fig.subplots_adjust(hspace=0.38, wspace=0.28, left=0.07, right=0.98, top=0.91, bottom=0.09)

    # Panel A: EXP-R9-01 Posterior Sampling Non-Monotonicity vs Optimal Distribution-Preserving Coupling
    ax = axes[0, 0]
    f_dep0 = s1["fashion_mnist4_primary"]["layer2_deployable_frozen_cal"]["sweep_by_eps"]["0.00"]
    b_dep0 = s1["companion_beijing_air501"]["layer2_deployable_frozen_cal"]["sweep_by_eps"]["0.00"]
    cats = ["Fashion-MNIST\nVal (N={})".format(s1["fashion_mnist4_primary"]["n_sources"]),
            "Beijing 4-Station\nAir Val (N={})".format(s1["companion_beijing_air501"]["n_sources"])]
    ps0 = [f_dep0["r_ps_coarse_mean"] * 100.0, b_dep0["r_ps_coarse_mean"] * 100.0]
    ps1 = [f_dep0["r_ps_fine_mean"] * 100.0, b_dep0["r_ps_fine_mean"] * 100.0]
    ot1 = [f_dep0["r_ot_fine_mean"] * 100.0, b_dep0["r_ot_fine_mean"] * 100.0]
    x = np.arange(len(cats))
    w = 0.25
    ax.bar(x - w, ps0, width=w, color=PALETTE["neutral"], label="Coarse 0-Bit (PS / Marginal)")
    ax.bar(x, ps1, width=w, color=PALETTE["red_strong"], label="Fine 1-Bit Posterior Sampling")
    ax.bar(x + w, ot1, width=w, color=PALETTE["blue_main"], label="Fine 1-Bit Dist-Preserving OT")
    ymax_a = max(max(ps0), max(ps1), max(ot1)) * 1.34
    ax.set_ylim(0, ymax_a)
    for i in range(len(cats)):
        a_pp = ps1[i] - ps0[i]
        b_pp = ps1[i] - ot1[i]
        ax.text(x[i], max(ps0[i], ps1[i], ot1[i]) + ymax_a * 0.022,
                f"PS deg: {a_pp:+.2f} pp\nOT gain: {b_pp:+.2f} pp",
                ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Normalized semantic risk (%)")
    ax.set_title("(a) EXP-R9-01: +1 Bit Hurts Posterior Sampling, OT Fixes It")
    ax.legend(loc="upper right")

    # Panel B: EXP-R9-01 BSC(eps) Quadratic Attenuation (1 - 2*eps)^2 across Noise Levels
    ax = axes[0, 1]
    eps_list = [0.00, 0.05, 0.10, 0.20]
    f_mech_sw = s1["fashion_mnist4_primary"]["layer1_oracle_mechanism"]["sweep_by_eps"]
    f_dep_sw = s1["fashion_mnist4_primary"]["layer2_deployable_frozen_cal"]["sweep_by_eps"]
    a_mech_curve = [f_mech_sw[f"{ep:.2f}"]["A_mech_pp"] for ep in eps_list]
    b_dep_curve = [f_dep_sw[f"{ep:.2f}"]["B_deploy_ps_minus_ot_pp"] for ep in eps_list]
    theory_a = [a_mech_curve[0] * ((1.0 - 2.0 * ep) ** 2) for ep in eps_list]

    ax.axhline(1.0, color=PALETTE["green_3"], linestyle=":", linewidth=1.2, label="MESI (+1.0 pp)")
    ax.plot(eps_list, b_dep_curve, marker="s", linewidth=2.3, color=PALETTE["blue_main"], label="Deployable OT vs PS gain B (pp)")
    ax.plot(eps_list, a_mech_curve, marker="o", linewidth=2.2, color=PALETTE["red_strong"], label="Empirical PS 1-bit harm A (pp)")
    ax.plot(eps_list, theory_a, linestyle="--", linewidth=1.8, color=PALETTE["teal"], label=r"Exact $(1-2\epsilon)^2 A(0)$ prediction")
    ax.set_xlabel(r"Physical bit-flip crossover probability $\epsilon$")
    ax.set_ylabel("Normalized risk difference (pp)")
    ax.set_title(r"(b) EXP-R9-01: Quadratic Attenuation $(1-2\epsilon)^2 v^\top D v$")
    ax.legend(loc="upper right")

    # Panel C: EXP-R9-02 Critical-Fact Error E_A(p) Regression Cliff Across BSC(p) Sweep
    ax = axes[1, 0]
    m_sw = s2["mnist4_primary"]["p_sweep_curve"]
    a_sw = s2["companion_uci_ai4i601_tool_disjoint"]["p_sweep_curve"]
    ps_sorted = sorted(m_sw.keys(), key=lambda k: m_sw[k]["p"])
    p_grid = [m_sw[k]["p"] for k in ps_sorted]
    m_ea = [m_sw[k]["ea"] * 100.0 for k in ps_sorted]
    a_ea = [a_sw[k]["ea"] * 100.0 for k in ps_sorted]

    ax.axvline(0.0243754, color=PALETTE["neutral"], linestyle="-.", linewidth=1.2, label=r"Toy cliff $p_c \approx 0.0244$")
    ax.plot(p_grid, m_ea, marker="o", linewidth=2.3, color=PALETTE["red_strong"], label="MNIST Val Soft-Opt E_A(p) (%)")
    ax.plot(p_grid, a_ea, marker="^", linewidth=2.1, color=PALETTE["blue_secondary"], label="AI4I Tool-Disjoint Val E_A(p) (%)")
    ax.set_xlabel("Physical BSC bit error rate p (left = better channel)")
    ax.set_ylabel("Critical-fact false assertion rate E_A (%)")
    ax.set_title("(c) EXP-R9-02: Critical-Fact Error Jumps as Channel Improves")
    ax.legend(loc="best")

    # Panel D: EXP-R9-02 Exact 1,679,616 Fixed Soft vs Adaptive Soft vs Monotonic-Safe LP (MNIST & AI4I)
    ax = axes[1, 1]
    m_pr = s2["mnist4_primary"]["protocol_weighted_losses"]
    a_pr = s2["companion_uci_ai4i601_tool_disjoint"]["protocol_weighted_losses"]
    d_cats = [
        f"MNIST Val (N={s2['mnist4_primary']['n_sources']})\n[J = +0.0000, cliff shifted < 0.02]",
        f"AI4I Tool-Disjoint Val (N={s2['companion_uci_ai4i601_tool_disjoint']['n_sources']})\n[J = +0.0292, mono tax = +0.0290]",
    ]
    v_hard = [m_pr["Best_Fixed_Hard_256"], a_pr["Best_Fixed_Hard_256"]]
    v_soft = [m_pr["Best_Fixed_Soft_1679616"], a_pr["Best_Fixed_Soft_1679616"]]
    v_adap = [m_pr["Adaptive_Soft_Exact1296"], a_pr["Adaptive_Soft_Exact1296"]]
    v_mono = [m_pr["MonotonicSafe_Randomized_LP"], a_pr["MonotonicSafe_Randomized_LP"]]
    xd = np.arange(len(d_cats))
    wd = 0.19
    ax.bar(xd - 1.5 * wd, v_hard, width=wd, color=PALETTE["neutral"], label="Best Fixed Hard (256)")
    ax.bar(xd - 0.5 * wd, v_soft, width=wd, color=PALETTE["red_strong"], label="Best Fixed Soft (1.68M)")
    ax.bar(xd + 0.5 * wd, v_adap, width=wd, color=PALETTE["blue_main"], label="Adaptive Soft (Exact 1296)")
    ax.bar(xd + 1.5 * wd, v_mono, width=wd, color=PALETTE["green_3"], label="Monotonic-Safe LP")
    ymax_d = max(v_hard) * 1.28
    ax.set_ylim(0, ymax_d)
    for gi in range(len(d_cats)):
        for off, arr in [(-1.5 * wd, v_hard), (-0.5 * wd, v_soft), (0.5 * wd, v_adap), (1.5 * wd, v_mono)]:
            ax.text(xd[gi] + off, arr[gi] + ymax_d * 0.015, f"{arr[gi]:.3f}",
                    ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(xd)
    ax.set_xticklabels(d_cats, fontsize=8.6)
    ax.set_ylabel("Equal-prior total Bayes risk (unnorm.)")
    ax.set_title("(d) EXP-R9-02: Exact 1.68M Soft Baseline & Safety Tax")
    ax.legend(loc="upper left")

    fig.suptitle("Round 9 Generative RDP Geometry & Single-Shot Protection Withdrawal Diagnostics", fontsize=13, fontweight="bold", y=0.975)
    out_dir = REPO_ROOT / "rounds/round9/reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig_r9_diagnostic_mechanism.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(out_dir / "fig_r9_diagnostic_mechanism.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("Saved Round 9 diagnostic figure to rounds/round9/reports/fig_r9_diagnostic_mechanism.{pdf,png}")


if __name__ == "__main__":
    main()
