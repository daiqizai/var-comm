#!/usr/bin/env python3
"""Generate publication-ready 4-panel diagnostic figure for Round R013:
  Panel (A): Closed-budget rate-distortion across 48 / 96 / 192 B on DS-045
             NASA Fermi GBM (G=174 physical GRB clusters).
  Panel (B): 96 B pre-registered hypothesis tests (C1-C4 with 98.75% CIs) and
             causal intervention / negative-control decomposition (I0/I1/I2/N1/N2).
  Panel (C): R013-Theorem-I exact finite-blocklength phase transition (q* = 2/7)
             between local zero-FP facts and Hamming syndromes (144 B ledger).
  Panel (D): R013-Theorem-III non-monotone decentralized team coordination phase
             diagram and 400 B majority CR victory (2.265625 > 2.25).
"""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_2": "#AADCA9",
    "green_3": "#3B8C4F",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral": "#7F7F7F",
    "neutral_light": "#CFCECE",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "amber": "#C97B1E",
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
        "xtick.major.width": 1.4,
        "ytick.major.width": 1.4,
        "legend.frameon": False,
        "legend.fontsize": 8.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def main() -> None:
    apply_house_style()
    round_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    summary_path = os.path.join(
        round_dir, "exp1_fermi_gbm_conditional_interaction", "results", "dev_summary.json"
    )
    fig_dir = os.path.join(round_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    with open(summary_path, "r", encoding="utf-8") as f:
        s = json.load(f)

    # Locate main metric block per budget in dev_summary.json
    # Structure check: let's pull budgets dict cleanly
    budgets_data = s.get("budgets") or s.get("results") or s.get("metrics")
    if budgets_data is None:
        # Locate key holding "48", "96", "192"
        for k, v in s.items():
            if isinstance(v, dict) and "48" in v and "96" in v and "192" in v:
                budgets_data = v
                break
    if budgets_data is None:
        raise RuntimeError("Could not find budgets dictionary in dev_summary.json")

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.6))
    plt.subplots_adjust(wspace=0.25, hspace=0.34, left=0.07, right=0.97, top=0.93, bottom=0.08)

    # =========================================================================
    # Panel (A): Closed-Budget Rate-Distortion on DS-045 (48 / 96 / 192 B)
    # =========================================================================
    ax_a = axes[0, 0]
    b_vals = np.array([48, 96, 192], dtype=float)
    series_cfg = [
        ("B02_Marginal_IndepProduct", "B02 Marginal Indep-Product (gen. null)", PALETTE["red_strong"], "s--", 1.8),
        ("B00_ZeroByte_Prior", "B00 Zero-Byte Prior (0 B payload)", PALETTE["neutral"], ":o", 1.7),
        ("B01_Marginal_DirectBayes", "B01 Marginal Direct Bayes", PALETTE["amber"], "^-.", 1.9),
        ("B04_GlobalTilt_Q16", "B04 Global Spectral Tilt Q16 (2 B)", PALETTE["violet"], "d--", 1.9),
        ("B07_MultiBasis_Legendre_LogLinear", "B07 6-DOF Legendre Tilt (12 B)", PALETTE["teal"], "v-", 2.0),
        ("B12_KLT_PCA_TaskPredictor", "B12 Empirical KLT/PCA", PALETTE["blue_secondary"], "P--", 2.0),
        ("Proposed_OrthoMultiscale_Interaction", "Proposed Ortho-Multiscale", PALETTE["green_3"], "D-", 2.3),
        ("B08_2D_Haar_RateDistortion", "B08 2D Haar Assassin (0 B marg. tax)", PALETTE["blue_main"], "o-", 2.7),
    ]
    for m_key, label, col, style, lw in series_cfg:
        ys = [float(budgets_data[str(int(b))][m_key]["mean"]) for b in b_vals]
        ax_a.plot(b_vals, ys, style, color=col, linewidth=lw, markersize=5.8, label=label)

    ax_a.axvline(96, color=PALETTE["neutral_light"], linestyle="--", linewidth=1.2, zorder=0)
    ax_a.text(98.5, 0.0975, "Locked 96 B\nprimary budget", fontsize=8.3, color="#444444", va="top")
    ax_a.annotate(
        "2D Haar: 0.0830\n(-23.4% vs B01,\nbeats Proposed)",
        xy=(96, float(budgets_data["96"]["B08_2D_Haar_RateDistortion"]["mean"])),
        xytext=(114, 0.0745),
        fontsize=8.3,
        color=PALETTE["blue_main"],
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=1.2),
    )
    ax_a.set_xticks([48, 96, 192])
    ax_a.set_xticklabels(["48 B\n(30 B net)", "96 B\n(78 B net)", "192 B\n(174 B net)"])
    ax_a.set_ylim(0.072, 0.159)
    ax_a.set_ylabel("Cross-detector mid-rank MSE $L_g$ (lower better)")
    ax_a.set_xlabel("Closed wire frame size $B_{\\mathrm{tot}}$ (incl. 18 B header+meta)")
    ax_a.set_title("(A) DS-045 Fermi GBM Rate-Distortion (G = 174 GRBs)", loc="left")
    ax_a.legend(loc="upper center", ncol=2, fontsize=7.2, handlelength=1.8, columnspacing=0.9, labelspacing=0.26)
    ax_a.grid(axis="y", color="#EAEAEA", linewidth=0.8)

    # =========================================================================
    # Panel (B): 96 B Hypothesis Tests (C1-C4) & Causal Interventions (I1/I2/N2)
    # =========================================================================
    ax_b = axes[0, 1]
    tests = s["tests"]
    ctrls = s["controls"]
    items_b = [
        ("C1: B01 Marg. - 2D Haar\n(PASS, -23.41%)", float(tests["C1"]["mean_difference"]),
         tests["C1"]["bootstrap_ci_98_75"], PALETTE["blue_main"]),
        ("C2: B07 6-DOF - 2D Haar\n(PASS, -18.25%)", float(tests["C2"]["mean_difference"]),
         tests["C2"]["bootstrap_ci_98_75"], PALETTE["blue_secondary"]),
        ("C3: 2D Haar - Proposed\n(FAIL: K11/K12, -1.55%)", float(tests["C3"]["mean_difference"]),
         tests["C3"]["bootstrap_ci_98_75"], PALETTE["red_strong"]),
        ("C4: Proposed (I2 - I0)\n(FAIL: 105/216 rank, h_i inv.)", float(tests["C4"]["mean_difference"]),
         tests["C4"]["bootstrap_ci_98_75"], PALETTE["amber"]),
        ("I1 - I0 on Proposed\n(Full (r,c)-shuffle collapse)", float(ctrls["I1"]["loss_change_from_I0"]["Proposed_OrthoMultiscale_Interaction"]),
         None, PALETTE["teal"]),
        ("N2 Bg: B01 - 2D Haar\n(K15 bg leak: +0.00230)", float(ctrls["N2"]["gain"]["C1"]),
         [-0.001906, 0.007285], PALETTE["violet"]),
    ]
    y_pos = np.arange(len(items_b))[::-1]
    for yp, (lbl, val, ci, col) in zip(y_pos, items_b):
        ax_b.barh(yp, val, height=0.56, color=col, alpha=0.88, edgecolor="none")
        if ci is not None:
            lo, hi = float(ci[0]), float(ci[1])
            ax_b.errorbar(val, yp, xerr=[[max(0.0, val - lo)], [max(0.0, hi - val)]],
                          fmt="none", ecolor="#222222", elinewidth=1.5, capsize=3.5)
            txt_x = hi + 0.0012 if val >= 0 else hi + 0.0012
        else:
            txt_x = val + 0.0010
        ax_b.text(max(txt_x, 0.0015), yp, f"{val:+.4f}", va="center", ha="left", fontsize=8.5, fontweight="bold", color="#222222")

    ax_b.axvline(0.0, color="#333333", linewidth=1.2)
    ax_b.axvline(0.002, color=PALETTE["red_strong"], linestyle="--", linewidth=1.2)
    ax_b.text(0.0026, 2.72, "MES = +0.002", color=PALETTE["red_strong"], fontsize=8.1, va="center")
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([x[0] for x in items_b], fontsize=8.5)
    ax_b.set_xlim(-0.0075, 0.0545)
    ax_b.set_xlabel("Paired risk difference $\\Delta L_g$ at 96 B (98.75% Bootstrap CI)")
    ax_b.set_title("(B) Pre-Registered Gates & F-01 Null-Orbit Diagnosis", loc="left")
    ax_b.grid(axis="x", color="#EAEAEA", linewidth=0.8)

    # =========================================================================
    # Panel (C): R013-Theorem-I Exact Phase Transition q* = 2/7 (144 B Ledger)
    # =========================================================================
    ax_c = axes[1, 0]
    qs = np.linspace(0.0, 0.5, 301)
    u_r = 4.0 - 2.0 * qs
    u_s = 12.0 * qs
    # Hybrid 2Sys+2Parity: Kx=Ky=2, u11 = (12*(3/16) + 2*(13/16)) = (36+26)/16 = 31/8 = 3.875
    u_hyb = (0.5 - qs) * 4.0 + qs * (31.0 / 8.0)
    # Nonlinear UnequalFiber from certificate: U(0)=76045/32768, U(1/2)=2161767/1048576 => linear in q
    u0_nl = 76045.0 / 32768.0
    uh_nl = 2161767.0 / 1048576.0
    u_nl = u0_nl + 2.0 * (uh_nl - u0_nl) * qs
    u_env = np.maximum(u_r, u_s)

    ax_c.fill_between(qs, u_env, 6.3, color="#F5F5F5", alpha=0.9, label="Infeasible (tight fiber converse)")
    ax_c.plot(qs, u_r, "--", color=PALETTE["amber"], linewidth=2.3, label="Local Facts $R$: $U_R(q)=4-2q$")
    ax_c.plot(qs, u_s, "-.", color=PALETTE["teal"], linewidth=2.3, label="Hamming Syndromes $S$: $U_S(q)=12q$")
    ax_c.plot(qs, u_env, "-", color=PALETTE["blue_main"], linewidth=2.6, alpha=0.45, label="Exact nonlinear envelope $U^*(q)$")
    ax_c.plot(qs, u_nl, ":", color=PALETTE["violet"], linewidth=1.9, label="Nonlinear unequal-fiber 4-bit")
    ax_c.plot(qs, u_hyb, ":", color=PALETTE["red_strong"], linewidth=1.9, label="Hybrid 2-sys + 2-parity 4-bit")

    q_star = 2.0 / 7.0
    u_star = 24.0 / 7.0
    q_ent = 0.300714
    ax_c.scatter([q_star], [u_star], color=PALETTE["blue_main"], s=55, zorder=5)
    ax_c.axvline(q_star, color=PALETTE["blue_main"], linestyle="--", linewidth=1.2)
    ax_c.axvline(q_ent, color=PALETTE["neutral"], linestyle=":", linewidth=1.2)
    ax_c.annotate(
        "Exact per-block switch\n$q^* = 2/7 \\approx 0.2857$\n$U^* = 24/7 \\approx 3.429$",
        xy=(q_star, u_star),
        xytext=(0.325, 2.34),
        fontsize=8.2,
        color=PALETTE["blue_main"],
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=1.2),
    )
    ax_c.annotate(
        "Multi-block entropy\nsuff. bound 0.3007",
        xy=(q_ent, 1.25),
        xytext=(0.335, 0.55),
        fontsize=8.0,
        color="#444444",
        arrowprops=dict(arrowstyle="->", color=PALETTE["neutral"], lw=1.1),
    )
    ax_c.set_xlim(0.0, 0.5)
    ax_c.set_ylim(0.0, 6.45)
    ax_c.set_xlabel("Joint two-link arrival prob. $q = P_{11}$ (marginals fixed at $1/2$)")
    ax_c.set_ylabel("Zero-FP decision utility per block $U(q)$")
    ax_c.set_title("(C) Theorem I: Local Facts vs Unintelligible Syndromes", loc="left")
    ax_c.legend(loc="upper left", fontsize=7.9, labelspacing=0.25)
    ax_c.grid(color="#EAEAEA", linewidth=0.8)

    # =========================================================================
    # Panel (D): R013-Theorem-III Non-Monotone Team Coordination Phase Diagram
    # =========================================================================
    ax_d = axes[1, 1]
    th = np.linspace(0.0, 0.5, 401)

    def u_inf(rho: float, theta: np.ndarray) -> np.ndarray:
        c1 = 1.0 + 2.0 * rho
        c2 = 2.0 + rho - 4.0 * (1.0 - rho) * theta
        c3 = 2.0 - 0.5 * rho + 2.0 * rho * theta
        return np.maximum(c1, np.maximum(c2, c3))

    def u_maj_400b(rho: float, theta: np.ndarray) -> np.ndarray:
        t = 2.0 * rho - 1.0
        eta = (1.0 / 16.0) * t + (15.0 / 16.0) * (3.0 * t + t ** 3) / 4.0
        return 2.0 + (17.0 / 32.0) * rho - 2.0 * theta * (1.0 - eta)

    ax_d.plot(th, u_inf(2.0 / 3.0, th), "-.", color=PALETTE["teal"], linewidth=2.0,
              label="$U_\\infty^*(\\rho=2/3, \\theta)$ (plateau 7/3)")
    ax_d.plot(th, u_inf(0.60, th), "--", color=PALETTE["blue_secondary"], linewidth=2.1,
              label="$U_\\infty^*(\\rho=0.60, \\theta)$, $\\theta_c=5/12$")
    ax_d.plot(th, u_inf(0.50, th), "-", color=PALETTE["blue_main"], linewidth=2.6,
              label="$U_\\infty^*(\\rho=0.50, \\theta)$ (4,096-policy opt.)")
    ax_d.plot(th, u_maj_400b(0.50, th), "-", color=PALETTE["red_strong"], linewidth=2.4,
              label="400 B Majority CR ($\\rho=0.50$, 0.375 b/blk)")
    ax_d.axhline(2.25, color=PALETTE["neutral"], linestyle=":", linewidth=1.3,
                 label="$\\theta=1/2$ $\\infty$-BW ceiling $9/4 = 2.25$")

    ax_d.scatter([0.0, 0.25, 0.5], [2.5, 2.0, 2.25], color=PALETTE["blue_main"], s=42, zorder=5)
    ax_d.scatter([0.0], [145.0 / 64.0], color=PALETTE["red_strong"], s=56, zorder=6)
    ax_d.annotate(
        "400 B compressed @ $\\theta=0$:\n$145/64 = 2.2656 > 2.25$\n(beats $\\infty$-BW @ $\\theta=1/2$!)",
        xy=(0.0, 145.0 / 64.0),
        xytext=(0.025, 1.62),
        fontsize=8.1,
        color=PALETTE["red_strong"],
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=1.2),
    )
    ax_d.annotate(
        "Non-monotone valley\n$\\theta=1/4,\\ U_\\infty^*=2.00$",
        xy=(0.25, 2.00),
        xytext=(0.295, 1.78),
        fontsize=8.1,
        color=PALETTE["blue_main"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=1.1),
    )
    ax_d.set_xlim(-0.01, 0.51)
    ax_d.set_ylim(1.55, 2.74)
    ax_d.set_xlabel("Cross-direction joint delivery $\\theta = P(E_A=1, E_B=1)$ (marginals $1/2$)")
    ax_d.set_ylabel("Expected team retention utility per block")
    ax_d.set_title("(D) Theorem III: Non-Monotone Team Phase Diagram", loc="left")
    ax_d.legend(loc="upper right", fontsize=7.8, labelspacing=0.24)
    ax_d.grid(color="#EAEAEA", linewidth=0.8)

    png_path = os.path.join(fig_dir, "fig_r013_diagnostic.png")
    pdf_path = os.path.join(fig_dir, "fig_r013_diagnostic.pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("SAVED_FIGURES:", png_path, os.path.getsize(png_path), pdf_path, os.path.getsize(pdf_path))


if __name__ == "__main__":
    main()
