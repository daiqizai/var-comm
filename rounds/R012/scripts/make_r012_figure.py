#!/usr/bin/env python3
"""Generate publication-grade 4-panel diagnostic figure for Round R012 (figures4papers style)."""
from __future__ import annotations

import json
import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_3": "#5AAE61",
    "red_strong": "#B64342",
    "red_2": "#E9A6A1",
    "neutral": "#CFCECE",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "amber": "#D9822B",
}


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.linewidth": 1.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.frameon": False,
        "legend.fontsize": 8.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def main() -> None:
    apply_style()
    rdir = pathlib.Path(__file__).resolve().parents[1]
    out_dir = rdir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    exp1 = json.loads((rdir / "exp1_msms_latebound_random_access" / "results" / "dev_summary.json").read_text())
    exp2 = json.loads((rdir / "exp2_seismic_conditional_acquisition" / "results" / "dev_summary.json").read_text())
    th2 = json.loads((rdir / "exp2_seismic_conditional_acquisition" / "results" / "theory_certificate.json").read_text())

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.2))
    plt.subplots_adjust(wspace=0.25, hspace=0.34, left=0.07, right=0.98, top=0.92, bottom=0.08)

    # ---------------- Panel (A): EXP1 Interaction Gain Delta(q1) ----------------
    ax = axes[0, 0]
    q_grid = np.array(exp1["q1"], dtype=float)
    t_cf = exp1["tracks"]["Track_CtxFree"]
    t_pp = exp1["tracks"]["Track_PublicPrecursor"]
    d_cf = np.array([t_cf["q1_curve"][str(q)]["delta"] * 100.0 for q in q_grid])
    d_pp = np.array([t_pp["q1_curve"][str(q)]["delta"] * 100.0 for q in q_grid])

    ax.axhspan(-0.5, 0.5, color=PALETTE["neutral"], alpha=0.28, label="Pre-registered MES dead zone (±0.50 pp)")
    ax.axhline(0.0, color="#555555", lw=1.0, ls=":")
    ax.axhline(0.5, color=PALETTE["green_3"], lw=1.0, ls="--")
    ax.axhline(-0.5, color=PALETTE["red_strong"], lw=1.0, ls="--")

    # Synthetic 32-peak positive control at q1=0.25 and q1=0.80
    syn_curve = t_cf["controls"]["Ctrl1_SyntheticUniform32Peak"]["curve"]
    syn_q = np.array([0.25, 0.80])
    syn_d = np.array([syn_curve["0.25"]["delta"] * 100.0, syn_curve["0.8"]["delta"] * 100.0])
    ax.plot(syn_q, syn_d, "s--", color=PALETTE["violet"], lw=1.9, ms=7.0,
            label="Ctrl1 Synthetic Uniform 32-Peak (+1.51 / -1.55 pp)")

    ax.plot(q_grid, d_cf, "o-", color=PALETTE["blue_main"], lw=2.3, ms=5.5,
            label="Real MS/MS Context-Free (q1=0.25: +0.045 pp)")
    ax.plot(q_grid, d_pp, "^-", color=PALETTE["teal"], lw=2.0, ms=5.5,
            label="Real MS/MS Public Precursor (q1=0.25: +0.001 pp)")

    # Plot 98.75% CI bars at q1=0.25 and 0.80 for primary track
    for q_pt, q_key in [(0.25, "0.25"), (0.80, "0.8")]:
        binfo = t_cf["bootstrap"][q_key]
        pt = binfo["delta"] * 100.0
        lo = binfo["lcb_9875"] * 100.0
        hi = binfo["ucb_9875"] * 100.0
        ax.errorbar([q_pt], [pt], yerr=[[pt - lo], [hi - pt]], fmt="none",
                    ecolor=PALETTE["blue_main"], elinewidth=1.8, capsize=4.5, zorder=5)

    ax.annotate("Max gain even at $q_1 = 0$:\n+0.469 pp < +0.50 pp MES",
                xy=(0.0, d_cf[0]), xytext=(0.02, 1.16),
                arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=1.1),
                fontsize=8.6, color=PALETTE["blue_main"])

    ax.set_title("(A) EXP1: 19 B MS/MS Query Gain vs 88-bit One-Way (G = 1,750)")
    ax.set_xlabel("Query packet erasure probability $q_1$ (forward $p = q_2 = 0.10$)")
    ax.set_ylabel("Interaction gain $\\Delta(q_1) = R_{\\mathrm{OW}} - R_{\\mathrm{INT}}$ (pp)")
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-1.90, 1.90)
    ax.legend(loc="lower left", ncol=1)

    # ---------------- Panel (B): EXP1 Peak-Sparsity Stratification ----------------
    ax = axes[0, 1]
    q25_methods = t_cf["q1_curve"]["0.25"]["methods"]
    strata_keys = ["K_le_13", "K_14_20", "K_21_32", "K_gt_32"]
    strata_labels = [
        "$K \\leq 13$\n(78.2%, n=1368)",
        "$14 \\leq K \\leq 20$\n(9.5%, n=167)",
        "$21 \\leq K \\leq 32$\n(6.9%, n=120)",
        "$K > 32$\n(5.4%, n=95)",
    ]
    ow_gap = [q25_methods["OW_DiffGolombRice_OverflowSafe_19B"]["by_K"][k]["D"] * 100.0 for k in strata_keys]
    ow_comb = [q25_methods["OW_Combinadic13_ExactTrunc_19B"]["by_K"][k]["D"] * 100.0 for k in strata_keys]
    int_lat = [q25_methods["INT_BestCal_19B"]["by_K"][k]["D"] * 100.0 for k in strata_keys]

    x = np.arange(len(strata_keys))
    w = 0.26
    b1 = ax.bar(x - w, ow_comb, width=w, color=PALETTE["neutral"], edgecolor="#555555", lw=0.8,
                label="OW Combinadic13 (19 B)")
    b2 = ax.bar(x, ow_gap, width=w, color=PALETTE["red_strong"], alpha=0.90,
                label="OW DiffGolombRice BestCal (19 B)")
    b3 = ax.bar(x + w, int_lat, width=w, color=PALETTE["blue_main"], alpha=0.92,
                label="INT Latent-MAP BestCal (19 B, q1=0.25)")

    for bars in (b1, b2, b3):
        for rect in bars:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2.0, h + 0.15, f"{h:.2f}",
                    ha="center", va="bottom", fontsize=7.5)

    ax.annotate("82.7% of delivered spectra\nreconstructed with 0 bit errors!",
                xy=(0.0, ow_gap[0] + 0.35), xytext=(0.18, 5.6),
                arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=1.1),
                fontsize=8.6, color=PALETTE["red_strong"])
    ax.set_title("(B) EXP1: Sparsity Kills Global Gain; Only K > 32 Tail Wins")
    ax.set_xticks(x)
    ax.set_xticklabels(strata_labels)
    ax.set_ylabel("Target-panel Hamming risk $D_g$ (%)")
    ax.set_ylim(0.0, 10.8)
    ax.legend(loc="upper left")

    # ---------------- Panel (C): EXP2 Phase I Silence-Inference Theorem ----------------
    ax = axes[1, 0]
    ts = th2["three_state"]
    b_th = np.array([row["b"] for row in ts["sweep"]], dtype=float)
    r_e = ts["r_e"]
    r_star = np.array([row["R_star"] for row in ts["sweep"]], dtype=float)
    r_pure_wait = r_e + np.array([row["pure_difference"] for row in ts["sweep"]], dtype=float)
    r_bound = ts["bound"]

    ax.axhline(r_e, color=PALETTE["red_strong"], lw=2.0, ls="--",
               label=f"Pure Always-Replicate F+U ($r_e = {r_e:.3f}$)")
    ax.plot(b_th, r_pure_wait, "s-", color=PALETTE["amber"], lw=2.0, ms=5.0,
            label="Pure Always-Wait F+L (No Silence Update)")
    ax.axhline(r_bound, color=PALETTE["teal"], lw=1.7, ls=":",
               label=f"Stage 3 Dominance Ceiling $r_e - 0.375(r_e - r_l) = {r_bound:.4f}$")
    ax.plot(b_th, r_star, "o-", color=PALETTE["blue_main"], lw=2.4, ms=5.5,
            label="Optimal Conditioned + Silence Inference $R^*(b)$")

    ax.axvline(ts["b_star"], color=PALETTE["amber"], lw=1.1, ls="-.", alpha=0.8)
    ax.annotate(f"Suboptimal pure crossover\n$b^\\star = {ts['b_star']:.3f}$",
                xy=(ts["b_star"], r_e), xytext=(0.148, 0.268),
                arrowprops=dict(arrowstyle="->", color=PALETTE["amber"], lw=1.1),
                fontsize=8.5, color="#9A5518")
    ax.annotate("Strict dominance across all $b \\in [0, 0.25]$\n($E_{\\max} = 5.55 \\times 10^{-17}$)",
                xy=(0.175, r_star[7]), xytext=(0.070, 0.203),
                arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=1.1),
                fontsize=8.5, color=PALETTE["blue_main"])

    ax.set_title("(C) EXP2 Phase I Theorem: Silence Inference Kills Pure Reversal")
    ax.set_xlabel("First-late joint erasure probability $b = \\Pr(F^c \\cap L^c)$")
    ax.set_ylabel("Expected Bayes hazard loss (20:1 miss:FA)")
    ax.set_xlim(-0.008, 0.258)
    ax.set_ylim(0.195, 0.382)
    ax.legend(loc="upper left", fontsize=8.3)

    # ---------------- Panel (D): EXP2 Phase II Real INGV Strong-Motion ----------------
    ax = axes[1, 1]
    b_emp = np.array(exp2["b_grid"], dtype=float)
    by_m: dict[str, dict[float, float]] = {}
    for row in exp2["sweep"]:
        by_m.setdefault(row["method"], {})[float(row["b"])] = float(row["risk"])

    def series(mname: str) -> np.ndarray:
        return np.array([by_m[mname][float(b)] for b in b_emp])

    ax.plot(b_emp, series("Optimal_SilenceAware_Matched_18B"), "o-", color=PALETTE["blue_main"], lw=2.3, ms=5.2,
            label="Matched Conditioned Routing (18 B)")
    ax.plot(b_emp, series("Optimal_SilenceAware_CommonFixed_18B"), "^--", color=PALETTE["teal"], lw=2.1, ms=5.2,
            label="Common Fixed Routing (18 B)")
    ax.plot(b_emp, series("Pure_AlwaysReplicate_FU_18B"), "s:", color=PALETTE["red_strong"], lw=1.9, ms=4.6,
            label="Pure Always-Replicate F+U (18 B: 0.948)")
    ax.plot(b_emp, series("Pure_AlwaysWait_FL_OptSilence_18B"), "d-", color=PALETTE["green_3"], lw=2.0, ms=5.0,
            label="Pure Always-Wait F+L (18 B: 0.875 -> 0.830)")
    ax.axhline(exp2["empirical_reference"]["prior_default_risk"], color=PALETTE["violet"], lw=1.6, ls="-.",
               label=f"0-Packet Always-Alert Prior Floor ({exp2['empirical_reference']['prior_default_risk']:.3f})")

    ax.text(0.01, 0.783,
            f"Out-of-sample $V_b = {exp2['V_b']:+.4f}$ < +0.005 MES\n"
            f"98.75% CI $[{exp2['bootstrap']['lcb_9875']:+.4f},\\ {exp2['bootstrap']['ucb_9875']:+.4f}]$, "
            f"$\\rho_{{\\mathrm{{switch}}}} = {exp2['rho_switch']*100:.2f}\\%$, $G_{{\\mathrm{{req}}}} = {exp2['G_req']} > 194$",
            fontsize=8.4, color="#222222",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#F7F7F7", edgecolor="#CCCCCC", lw=0.8))

    ax.set_title("(D) EXP2 Phase II: Real INGV Strong-Motion Waveforms (G = 194)")
    ax.set_xlabel("First-late joint erasure probability $b = \\Pr(F^c \\cap L^c)$")
    ax.set_ylabel("Empirical weighted decision loss (20:1)")
    ax.set_xlim(-0.008, 0.258)
    ax.set_ylim(0.750, 1.045)
    ax.legend(loc="upper right", fontsize=8.1)

    fig.suptitle("Round R012: Late-Bound MS/MS Sparsity Wall & Seismic Silence-Inference / Tail-Calibration Boundary",
                 fontsize=13.0, fontweight="bold", y=0.975)

    png_path = out_dir / "fig_r012_diagnostic.png"
    pdf_path = out_dir / "fig_r012_diagnostic.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("SAVED_FIGURES:", png_path.name, pdf_path.name)


if __name__ == "__main__":
    main()
