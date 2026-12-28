#!/usr/bin/env python3
"""Generate publication-ready Figure for Round 30 (R30-P1: PDEBench 1D Burgers).

Follows figures4papers style conventions (PALETTE, clean spines, 300 DPI PNG + vector PDF).
"""
import json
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
    "neutral": "#CFCECE",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "amber": "#D9822B",
}

WT = "<WORKTREE_ROOT>"
EXP_DIR = os.path.join(WT, "experiments", "R30-P1_pde_signed_cancellation")
OUT_DIR = os.path.join(WT, "rounds", "R30", "summary")
os.makedirs(OUT_DIR, exist_ok=True)


def main():
    summ = json.load(open(os.path.join(EXP_DIR, "summary.json"), "r", encoding="utf-8"))
    npz = np.load(os.path.join(EXP_DIR, "raw_metrics.npz"))

    R_p = npz["R_aM_121_0p001"]
    S_p = npz["S_aM_121_0p001"]
    eval_idx = npz["eval_indices_0p001"]

    R_tilde = (R_p - R_p.mean(axis=1, keepdims=True)) * 1e4
    S_tilde = (S_p - S_p.mean(axis=1, keepdims=True)) * 1e4
    idx_189 = int(np.where(eval_idx == 189)[0][0])

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 10.0,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.0,
        "axes.linewidth": 1.35,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "legend.frameon": False,
        "legend.fontsize": 8.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.5), gridspec_kw={"width_ratios": [1.0, 1.15]})
    fig.subplots_adjust(left=0.062, right=0.985, bottom=0.13, top=0.83, wspace=0.52)

    # ---- Panel A: Centered S_tilde vs R_tilde ----
    mask_other = np.ones(len(eval_idx), dtype=bool)
    mask_other[idx_189] = False

    ax1.scatter(
        S_tilde[mask_other].ravel(),
        R_tilde[mask_other].ravel(),
        s=8, alpha=0.22, color=PALETTE["blue_secondary"], edgecolors="none",
        rasterized=True, label="191 eval trajectories (20,055 pairings)",
    )
    ax1.scatter(
        S_tilde[idx_189],
        R_tilde[idx_189],
        s=22, alpha=0.90, color=PALETTE["red_strong"], marker="o", edgecolors="white", linewidths=0.35,
        zorder=4, label="Traj 189 nonlinear outlier (42.3% of Q residual)",
    )

    lim_x_lo, lim_x_hi = -1.8, 4.8
    lim_y_lo, lim_y_hi = -3.7, 4.2
    xs = np.linspace(lim_x_lo, lim_x_hi, 200)
    ax1.plot(xs, xs, color="#111111", lw=1.55, ls="--", zorder=5, label=r"Fixed unit-slope law ($\widetilde{R} = \widetilde{S}$)")
    ax1.axhline(0.0, color=PALETTE["neutral"], lw=0.8, zorder=1)
    ax1.axvline(0.0, color=PALETTE["neutral"], lw=0.8, zorder=1)

    ax1.set_xlim(lim_x_lo, lim_x_hi)
    ax1.set_ylim(lim_y_lo, lim_y_hi)
    ax1.set_xlabel(r"Centered Signed Cross-Term $\widetilde{S}_{aM}$ ($\times 10^{-4}$)")
    ax1.set_ylabel(r"Centered True Forecast MSE $\widetilde{R}_{aM}$ ($\times 10^{-4}$)")
    ax1.set_title(r"A. Signed Cancellation at Invariant Input MSE ($\nu=0.001$)", pad=10)

    # Compact summary box strictly in empty lower-right quadrant (S > 1.3, R < -0.5)
    info_txt = (
        "Primary ($\\nu=0.001$, $N=192$):\n"
        " $Q=+0.739$ [$0.536, 0.866$]\n"
        " $r=+0.866$, LOO $[0.731, 0.838]$\n"
        " $\\Delta I_{\\max}=4.16\\times 10^{-17}$\n"
        "Secondary ($\\nu=0.1$, $N=192$):\n"
        " $Q=+0.952$ (w/o #200: $0.998$)"
    )
    ax1.text(
        0.975, 0.04, info_txt, transform=ax1.transAxes,
        ha="right", va="bottom", fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.9),
    )
    ax1.legend(loc="upper left", handletextpad=0.4, borderaxespad=0.3)

    # ---- Panel B: Equal-384-Bit Mechanism vs Lethal Parity Comparators ----
    G = summ["regimes"]["0.001"]["metrics"]["G_by_arm"]
    ora_rnd = summ["regimes"]["0.001"]["metrics"]["oracle_vs_random"]

    rows = [
        ("Opposite-sign ctrl (121+7b)", G["opposite_sign_121"], PALETTE["teal"]),
        ("Forecast-energy bal. (121+7b)", G["fcst_energy_121"], PALETTE["blue_secondary"]),
        ("Source-energy bal. (121+7b)", G["src_energy_121"], PALETTE["blue_secondary"]),
        ("Random / Neg. ctrl (121+7b)", G["random_121"], PALETTE["blue_main"]),
        ("Sign-blinded |dot| (121+7b, S3)", G["sign_blinded_121"], PALETTE["blue_main"]),
        ("Best fixed pairing (128+0b)", G["best_fixed_128"], PALETTE["violet"]),
        ("Direct nonlinear (121+7b, F(x))", G["direct_nonlinear_121"], PALETTE["violet"]),
        ("Oracle pairing (121b, vs Rand)", ora_rnd, PALETTE["amber"]),
        ("Fixed omission+XOR (128+0b)", G["fixed_parity_128"], PALETTE["violet"]),
        ("Adaptive omission+XOR (123+5b)", G["adaptive_parity_123"], PALETTE["red_strong"]),
    ]

    y_pos = np.arange(len(rows))[::-1]
    pts = np.array([r[1]["point"] * 100.0 for r in rows])
    lo_err = np.array([(r[1]["point"] - r[1]["ci95_low"]) * 100.0 for r in rows])
    hi_err = np.array([(r[1]["ci95_high"] - r[1]["point"]) * 100.0 for r in rows])
    colors = [r[2] for r in rows]
    labels = [r[0] for r in rows]

    ax2.axvline(0.0, color="#222222", lw=1.1, zorder=2)
    ax2.axvline(5.0, color=PALETTE["green_dark"], lw=1.25, ls=":", zorder=2)
    ax2.axvline(-1.0, color=PALETTE["red_strong"], lw=1.1, ls="--", alpha=0.75, zorder=2)

    ax2.barh(y_pos, pts, height=0.64, color=colors, edgecolor="white", linewidth=0.6, zorder=3)
    ax2.errorbar(
        pts, y_pos, xerr=[lo_err, hi_err],
        fmt="none", ecolor="#222222", elinewidth=1.1, capsize=2.6, zorder=4,
    )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=8.6)
    ax2.set_xlim(-29.0, 13.0)
    ax2.set_ylim(-0.7, len(rows) + 0.35)
    ax2.set_xlabel(r"Relative MSE Improvement of Signed vs Comparator $G_b$ (%) [95% Cluster CI]")
    ax2.set_title("B. Real Mechanism (+0.5–1.7%) vs Headroom & XOR Parity Collapse", pad=10)

    # Gate headers cleanly ABOVE all bars (y = 9.75..10.2) with zero bar overlap
    ax2.text(5.25, len(rows) - 0.15, "S2/S3 gate (+5.0%)", color=PALETTE["green_dark"], fontsize=8.2, ha="left", va="center", fontweight="bold")
    ax2.text(-1.45, len(rows) - 0.15, "S4 (-1%)", color=PALETTE["red_strong"], fontsize=8.1, ha="right", va="center", fontweight="bold")

    # Clean non-overlapping value labels
    for yp, pt, lo, hi, row in zip(y_pos, pts, lo_err, hi_err, rows):
        name = row[0]
        if "Adaptive omission" in name:
            # Place crisp white bold label cleanly inside wide red bar right of CI cap (-15.14)
            ax2.text(-7.4, yp, f"{pt:+.2f}% (S4 STOP)", va="center", ha="center", fontsize=8.3, fontweight="bold", color="white", zorder=5)
        elif "Oracle" in name:
            ax2.text(pt + hi + 0.35, yp, f"+{pt:.2f}%", va="center", ha="left", fontsize=8.0, fontweight="bold", color="#9A5B13")
            ax2.text(5.4, yp, "S2 STOP (<5%)", va="center", ha="left", fontsize=8.0, fontweight="bold", color="#9A5B13")
        elif "Fixed omission" in name:
            ax2.text(5.4, yp, f"{pt:+.2f}%", va="center", ha="left", fontsize=8.1, color="#222222")
        elif pt < 0:
            ax2.text(pt - lo - 0.4, yp, f"{pt:+.2f}%", va="center", ha="right", fontsize=8.0, color="#222222")
        else:
            ax2.text(pt + hi + 0.32, yp, f"{pt:+.2f}%", va="center", ha="left", fontsize=8.0, color="#222222")

    ax2.axhline(1.5, color="#CBD5E1", lw=0.9, ls="-.", zorder=1)
    ax2.grid(axis="x", color="#E2E8F0", lw=0.6, zorder=0)

    fig.suptitle(
        r"R30-P1 (PDEBench 1D Burgers, 384 bits): Signed Cancellation Explains Variation ($Q=0.74/0.95$) but Loses to Adaptive XOR Parity ($-20.6\%$)",
        fontsize=11.0, fontweight="bold", y=0.955,
    )

    out_base = os.path.join(OUT_DIR, "fig_R30_most_explanatory")
    fig.savefig(out_base + ".png", dpi=300)
    fig.savefig(out_base + ".pdf")
    plt.close(fig)
    print(f"Saved refined {out_base}.png and {out_base}.pdf")


if __name__ == "__main__":
    main()
