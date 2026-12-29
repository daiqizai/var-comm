#!/usr/bin/env python3
"""
Generate publication-grade 2x2 explanatory figure for Round 44 (R44-C1):
  Panel A: State-ID accuracy vs history length H (Six non-monotone peak & CLT ceiling vs 1D D=N1-N2 & Full LLR)
  Panel B: Markov switching drift & feedback staleness on L3 (w=0.23, opt 101): blind turns negative, aware/HMM protect
  Panel C: Noisy reverse channel BSC(eps_fb) on L3 (w=0.23): 5-bit Rep-5 beats 6-bit uncoded D across all eps > 0
  Panel D: Deployment niche vs 1-block Full (1-bit FB): 3-block interleaving (with exact rho*), 3-cam RS(3,1), 2-cam RS(3,2)
"""

import os
import csv
import json
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_3": "#4E9F50",
    "red_strong": "#B64342",
    "teal": "#2B8A93",
    "violet": "#8A4B8C",
    "neutral": "#7F8C8D",
    "light_gray": "#E6EAEF",
    "dark": "#1F2933",
    "amber": "#C97A16",
}

WT = Path(__file__).resolve().parents[3]
EXP_DIR = WT / "experiments/R44-C1_finite_history_real_protocol"
OUT_DIR = WT / "rounds/R44/summary"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_csv(path):
    with Path(path).open("r", newline="") as f:
        return list(csv.DictReader(f))


def main():
    scaling_rows = load_csv(EXP_DIR / "r44_state_id_scaling.csv")
    drift_rows = load_csv(EXP_DIR / "r44_drift_staleness.csv")
    bsc_rows = load_csv(EXP_DIR / "r44_noisy_feedback.csv")
    eq_rows = load_csv(EXP_DIR / "r44_equal_budget_protection.csv")
    summary = json.loads((EXP_DIR / "r44_summary.json").read_text())

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.2,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.2,
        "axes.linewidth": 1.3,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "legend.frameon": False,
        "legend.fontsize": 8.2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.8), dpi=300)
    plt.subplots_adjust(left=0.068, right=0.982, top=0.895, bottom=0.085, wspace=0.24, hspace=0.35)

    fig.suptitle(
        "R44-C1: Finite-History Protocol — 1D D=N₁−N₂ & 1-Bit Coded Feedback vs Six Ceiling, Drift, and Interleaving/FEC Niche",
        fontsize=12.8,
        fontweight="bold",
        color=PALETTE["dark"],
        y=0.965,
    )
    fig.text(
        0.5,
        0.928,
        "Unlocked COIL-100 Dev (N = 100 objects, 5 seeds pooled, strong_rx_fa_cp + opt 101; exact DP/BSC + 10,000-draw CIs; ALOI-CONFIRM sealed)",
        ha="center",
        fontsize=9.4,
        color="#4B5563",
    )

    def clean_ax(ax):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle=":", alpha=0.45, color="#9AA5B1", zorder=0)
        ax.set_axisbelow(True)

    # ------------------------------------------------------------------
    # Panel A: State-ID Accuracy vs H (Six exact H=1..16 + H=32 audit + CLT ceiling)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    clean_ax(ax)
    H_grid = [1, 2, 4, 8, 9, 12, 16, 32]
    x_map = {h: i for i, h in enumerate(H_grid)}
    x_inf = len(H_grid)  # slot for H -> inf

    def get_scaling(pol):
        pts = [(int(r["H"]), float(r["state_id_acc"]) * 100.0)
               for r in scaling_rows if r["policy"] == pol and int(r["H"]) in x_map]
        pts.sort(key=lambda t: t[0])
        return [x_map[h] for h, _ in pts], [v for _, v in pts]

    specs_a = [
        ("Full_LLR", PALETTE["blue_main"], "-o", 2.3, "Full LLR (exact 2D, 9b@H=16)"),
        ("D_N1_minus_N2", PALETTE["teal"], "-s", 2.2, "D = N₁ − N₂ (1D, 6b@H=16)"),
        ("Six", PALETTE["red_strong"], "-^", 2.3, "Six low-order counts (18b enum)"),
        ("E_N3_minus_N0", PALETTE["neutral"], "--d", 1.8, "E = N₃ − N₀ (5.5× weaker)"),
    ]
    for pol, col, fmt, lw, lbl in specs_a:
        xs, ys = get_scaling(pol)
        if pol == "Six":
            # Include exact H=32 audited value (76.8938%, 8,656,417 classes) with open marker
            ax.plot(xs, ys, fmt, color=col, linewidth=lw, markersize=5.4, label=lbl, zorder=3)
            ax.plot([x_map[16], x_map[32]], [ys[-1], 76.8938], linestyle="--", color=col, linewidth=1.8, zorder=3)
            ax.scatter([x_map[32]], [76.8938], facecolors="white", edgecolors=col, marker="^", s=46, linewidths=1.4, zorder=5)
        else:
            ax.plot(xs, ys, fmt, color=col, linewidth=lw, markersize=5.4, label=lbl, zorder=3)

    # Deterministic CLT horizontal ceiling + dashed continuation for Six
    clt_acc = summary["six_clt_asymptotic"]["clt_bayes_acc_H_inf_exact"] * 100.0
    ax.axhline(clt_acc, color=PALETTE["red_strong"], linestyle=":", linewidth=1.3, alpha=0.8, zorder=2)
    ax.plot([x_map[32], x_inf], [76.8938, clt_acc], linestyle=":", color=PALETTE["red_strong"], linewidth=1.8, zorder=3)
    ax.scatter([x_inf], [clt_acc], color=PALETTE["red_strong"], marker="^", s=55, zorder=5, edgecolors="white", lw=0.7)
    # Full and D converge to 100%
    ax.plot([x_map[32], x_inf], [96.952, 100.0], linestyle=":", color=PALETTE["blue_main"], linewidth=1.4, alpha=0.7)
    ax.plot([x_map[32], x_inf], [96.429, 100.0], linestyle=":", color=PALETTE["teal"], linewidth=1.4, alpha=0.7)
    ax.scatter([x_inf], [100.0], color=PALETTE["blue_main"], marker="o", s=42, zorder=5)

    ax.axvline(x_map[16], color=PALETTE["dark"], linestyle="--", linewidth=1.0, alpha=0.45, zorder=1)
    ax.annotate("True peak H=9 (78.76%)\n→ H=32 (76.89%) → CLT 75.75%",
                xy=(x_map[9], 78.759), xytext=(x_map[4] - 0.1, 65.8),
                fontsize=7.8, fontweight="bold", color=PALETTE["red_strong"],
                arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=1.0, connectionstyle="arc3,rad=-0.12"))
    ax.annotate("H=16: D=89.71% vs Full=90.73%\n(96.7–98.3% of Full utility gain)",
                xy=(x_map[16], 89.71), xytext=(x_map[2] - 0.25, 92.8),
                fontsize=7.9, fontweight="bold", color=PALETTE["teal"],
                arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=1.0, connectionstyle="arc3,rad=-0.10"))

    ax.set_xticks(list(range(len(H_grid))) + [x_inf])
    ax.set_xticklabels([str(h) for h in H_grid] + ["∞\n(CLT)"])
    ax.set_xlim(-0.3, x_inf + 0.45)
    ax.set_ylim(50.0, 103.5)
    ax.set_xlabel("History window length H (blocks)")
    ax.set_ylabel("Environment state-ID accuracy (%)")
    ax.set_title("A. State-ID Scaling: Six Peaks at H=9, Hits CLT Ceiling (75.75%)", fontsize=10.6)
    ax.legend(loc="lower right", fontsize=7.8)

    # ------------------------------------------------------------------
    # Panel B: Markov Drift & Staleness on L3 (w=0.23, opt 101)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    clean_ax(ax)
    p_grid = [0.0, 0.01, 0.02, 0.05, 0.10, 0.20]
    xp_map = {p: i for i, p in enumerate(p_grid)}
    coh_lbls = ["0.00\n(∞)", "0.01\n(100)", "0.02\n(50)", "0.05\n(20)", "0.10\n(10)", "0.20\n(5)"]

    def get_drift(pol, delay_val):
        pts = [
            (float(r["p_sw"]), float(r["gain_over_static_nat"]) * 1000.0)
            for r in drift_rows
            if r["level"] == "L3" and r["policy"] == pol and int(r["delay"]) == delay_val
            and float(r["p_sw"]) in xp_map
        ]
        pts.sort(key=lambda t: t[0])
        return [xp_map[p] for p, _ in pts], [v for _, v in pts]

    ax.axhspan(-5.6, 0.0, color=PALETTE["red_strong"], alpha=0.07, zorder=0)
    ax.axhline(0.0, color=PALETTE["dark"], linewidth=1.1, zorder=2)

    drift_specs = [
        ("Causal_HMM_opt", 0, PALETTE["violet"], "-o", 2.2, "Causal HMM opt (d=0)"),
        ("Full_H16_aware", 0, PALETTE["blue_main"], "-s", 2.2, "Full H=16 drift-aware (d=0)"),
        ("D_H16_aware", 0, PALETTE["teal"], "--^", 2.0, "D=N₁−N₂ H=16 aware (d=0)"),
        ("Full_H16_blind", 0, PALETTE["red_strong"], "-x", 2.2, "Full H=16 blind (d=0)"),
        ("Full_H16_blind", 4, PALETTE["amber"], ":d", 1.9, "Full H=16 blind (stale d=4)"),
    ]
    for pol, dval, col, fmt, lw, lbl in drift_specs:
        xs, ys = get_drift(pol, dval)
        ax.plot(xs, ys, fmt, color=col, linewidth=lw, markersize=5.4, label=lbl, zorder=3)

    ax.annotate("HMM beats fixed H=16\n+56% (p=0.05), 4.9× (p=0.10)",
                xy=(xp_map[0.05], 3.692), xytext=(xp_map[0.05] - 0.55, 7.2),
                fontsize=7.9, fontweight="bold", color=PALETTE["violet"],
                arrowprops=dict(arrowstyle="->", color=PALETTE["violet"], lw=1.0))
    ax.annotate("Blind turns NEGATIVE\n(-1.92 to -4.55 mnat)",
                xy=(xp_map[0.10], -1.924), xytext=(xp_map[0.02] - 0.25, -4.3),
                fontsize=8.0, fontweight="bold", color=PALETTE["red_strong"],
                arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=1.0))

    ax.set_xticks(range(len(p_grid)))
    ax.set_xticklabels(coh_lbls)
    ax.set_xlim(-0.25, len(p_grid) - 0.75)
    ax.set_ylim(-5.3, 15.6)
    ax.set_xlabel("Markov switch prob p_sw  (mean coherence blocks)")
    ax.set_ylabel("Gain over Static on L3 w=0.23 (mnat)")
    ax.set_title("B. Markov Drift & Staleness: Blind Goes Negative, Aware/HMM Protect", fontsize=10.6)
    ax.legend(loc="upper right", fontsize=7.8)

    # ------------------------------------------------------------------
    # Panel C: Noisy Reverse Channel BSC(eps_fb) on L3 (w=0.23)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    clean_ax(ax)

    def get_bsc(scheme):
        pts = [
            (
                float(r["eps_fb"]),
                float(r["gain_over_static_nat"]) * 1000.0,
                float(r["ci95_lo"]) * 1000.0,
                float(r["ci95_hi"]) * 1000.0,
            )
            for r in bsc_rows
            if r["level"] == "L3" and r["scheme"] == scheme
        ]
        pts.sort(key=lambda t: t[0])
        return (
            np.array([p[0] for p in pts]),
            np.array([p[1] for p in pts]),
            np.array([p[2] for p in pts]),
            np.array([p[3] for p in pts]),
        )

    ax.axhline(0.0, color=PALETTE["dark"], linewidth=1.1, zorder=2)

    bsc_specs = [
        ("1bit_rep5_aware", PALETTE["blue_main"], "-o", 2.4, "1-bit Rep-5 aware (5b)"),
        ("1bit_rep3_aware", PALETTE["teal"], "-s", 2.0, "1-bit Rep-3 aware (3b)"),
        ("D_6bit_uncoded_aware", PALETTE["amber"], "--^", 2.1, "D=N₁−N₂ uncoded aware (6b)"),
        ("1bit_uncoded_aware", PALETTE["red_strong"], ":x", 2.1, "1-bit uncoded aware (1b)"),
    ]
    for sch, col, fmt, lw, lbl in bsc_specs:
        es, ys, lo, hi = get_bsc(sch)
        ax.plot(es, ys, fmt, color=col, linewidth=lw, markersize=5.4, label=lbl, zorder=3)
        if sch == "1bit_rep5_aware":
            ax.fill_between(es, lo, hi, color=col, alpha=0.14, zorder=1)
        elif sch == "D_6bit_uncoded_aware":
            ax.fill_between(es, lo, hi, color=col, alpha=0.09, zorder=1)

    ax.annotate("5b Rep-5 beats 6b uncoded D\nat EVERY ε>0 (CI > 0 at ε=20%:\n+8.63 [+1.34, +16.05] mnat)",
                xy=(0.20, 8.631), xytext=(0.065, 13.8),
                fontsize=7.9, fontweight="bold", color=PALETTE["blue_main"],
                arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=1.0, connectionstyle="arc3,rad=-0.12"))
    ax.annotate("1b uncoded CI crosses 0\nby ε=10% (zero at ε=30%)",
                xy=(0.20, 3.461), xytext=(0.012, -3.7),
                fontsize=7.8, fontweight="bold", color=PALETTE["red_strong"],
                arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=1.0, connectionstyle="arc3,rad=0.10"))

    ax.set_xlim(-0.01, 0.31)
    ax.set_ylim(-5.6, 19.5)
    ax.set_xlabel("Reverse-channel bit-flip probability ε_fb  (exact BSC)")
    ax.set_ylabel("Gain over Static on L3 w=0.23 (mnat, 95% CI)")
    ax.set_title("C. Noisy Feedback: Coded 1-Bit Action Dominates Uncoded 6-Bit D", fontsize=10.6)
    leg_c = ax.legend(loc="lower left", bbox_to_anchor=(0.01, 0.24), fontsize=7.8,
                      frameon=True, facecolor="white", framealpha=0.88, edgecolor="none")

    # ------------------------------------------------------------------
    # Panel D: Equal-Budget Protection & 3-Block Interleaving Niche
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    clean_ax(ax)
    levels = ["L1", "L2", "L3", "M1"]
    idx_eq = {(r["level"], r["scheme"]): r for r in eq_rows}

    bar_specs = [
        ("Uncoded_FP32_Interleave_rho0", PALETTE["green_3"], "3-blk Interleave (ρ=0, +2 blk, 0 coop)"),
        ("rs31_pca256_fp32", PALETTE["blue_main"], "3-cam RS(3,1) PCA256 (1 blk, 790 KB)"),
        ("Uncoded_FP32_Static", PALETTE["neutral"], "1-blk Uncoded Static (0 FB, 0 coop)"),
        ("RS32_FP32_wide101", PALETTE["red_strong"], "2-cam RS(3,2) Wide101 (1 blk)"),
    ]
    x = np.arange(len(levels))
    width = 0.195
    offsets = np.array([-1.5, -0.5, 0.5, 1.5]) * width

    for bi, (sch, col, lbl) in enumerate(bar_specs):
        vals, lo_e, hi_e = [], [], []
        for lvl in levels:
            r = idx_eq[(lvl, sch)]
            v = float(r["diff_vs_uncoded_Full_nat"])
            vals.append(v)
            if r["diff_ci95_lo"] != "" and r["diff_ci95_hi"] != "":
                lo = float(r["diff_ci95_lo"])
                hi = float(r["diff_ci95_hi"])
                lo_e.append(max(0.0, v - lo))
                hi_e.append(max(0.0, hi - v))
            else:
                lo_e.append(0.0)
                hi_e.append(0.0)
        ax.bar(
            x + offsets[bi], vals, width=width * 0.90, color=col, alpha=0.90,
            label=lbl, edgecolor="white", linewidth=0.6, zorder=3,
        )
        if any(e > 0 for e in lo_e) or any(e > 0 for e in hi_e):
            ax.errorbar(
                x + offsets[bi], vals, yerr=[lo_e, hi_e], fmt="none",
                ecolor=PALETTE["dark"], elinewidth=1.1, capsize=2.5, capthick=0.95, zorder=4,
            )

    ax.axhline(0.0, color=PALETTE["dark"], linewidth=1.1, zorder=2)

    # Annotate exact break-even persistence rho* cleanly above each Interleave bar
    rho_star = summary["interleave_breakeven_rho"]
    for li, lvl in enumerate(levels):
        v_int = float(idx_eq[(lvl, "Uncoded_FP32_Interleave_rho0")]["diff_vs_uncoded_Full_nat"])
        hi_int = float(idx_eq[(lvl, "Uncoded_FP32_Interleave_rho0")]["diff_ci95_hi"])
        ax.text(
            x[li] + offsets[0], hi_int + 0.025,
            f"ρ*={rho_star[lvl]:.3f}",
            ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=PALETTE["green_3"],
        )

    ax.text(
        2.10, -0.305,
        "Empirical gross-utility niche (tested configs):\n• Non-coop cameras  &  (1-blk latency OR ρ ≥ ρ*)",
        fontsize=7.7, fontweight="bold", color=PALETTE["dark"], ha="center", va="top",
        bbox=dict(facecolor="#F8FAFC", edgecolor="#CBD5E1", boxstyle="round,pad=0.30"),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(["L1\n(w=0.16)", "L2\n(w=0.16)", "L3\n(w=0.23)", "M1\n(w=0.23)"])
    ax.set_ylim(-0.44, 0.74)
    ax.set_ylabel("ΔU vs 1-block Uncoded Full (1-bit FB) [nat]")
    ax.set_title("D. Deployment Niche: Interleaving (ρ < ρ*) & RS(3,1) Dominate", fontsize=10.6)
    ax.legend(loc="upper right", fontsize=7.8)

    png_path = OUT_DIR / "fig_R44_most_explanatory.png"
    pdf_path = OUT_DIR / "fig_R44_most_explanatory.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"Saved: {png_path} ({png_path.stat().st_size} B)")
    print(f"Saved: {pdf_path} ({pdf_path.stat().st_size} B)")


if __name__ == "__main__":
    main()
