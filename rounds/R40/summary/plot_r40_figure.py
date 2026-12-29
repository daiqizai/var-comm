#!/usr/bin/env python3
"""Generate publication-ready 3-panel summary figure for Round 40 & Cycle 10 (R37-R40)."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


OUT_DIR = Path(__file__).resolve().parent

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_3": "#8BCF8B",
    "red_strong": "#B64342",
    "red_soft": "#E9A6A1",
    "neutral": "#B8B8B8",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "dark": "#222222",
    "gray_text": "#555555",
}


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "font.size": 10.2,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.0,
            "axes.linewidth": 1.35,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 8.9,
            "ytick.labelsize": 8.9,
            "legend.frameon": False,
            "legend.fontsize": 8.4,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def main() -> None:
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.4), gridspec_kw={"width_ratios": [1.08, 1.18, 1.14]})
    fig.subplots_adjust(left=0.055, right=0.985, top=0.83, bottom=0.16, wspace=0.28)

    fig.suptitle(
        "Round 40 (Cycle 10 R4): Exact Analytical Closure (0/3 Advance, 0.0 GPU-min) & Cycle-10 Triage Ledger",
        fontsize=13.0,
        fontweight="bold",
        color=PALETTE["dark"],
        y=0.96,
    )
    fig.text(
        0.5,
        0.905,
        "R40-REV (gpt-6.3-astra xhigh) closed C3 analytically via TV upper bound (<0.77 pp) and caught fatal baselines in C1 (Copy-ML & 22.2% unif-MSE) and C2 (d=0 & RS ceiling)",
        ha="center",
        fontsize=9.3,
        color=PALETTE["gray_text"],
    )

    # ------------------------------------------------------------------
    # Panel A: R40-REV Blind-C1 Exact Analytical Receivers (Uniform & Spike Priors)
    # ------------------------------------------------------------------
    ax = axes[0]
    w_vals = np.array([0.20, 0.50, 0.51, 0.90, 0.99])
    x_pos = np.arange(len(w_vals))
    hard_rec = np.array([41.36, 40.16, 40.11, 35.52, 29.85])
    map_rec = np.array([50.01, 50.01, 0.00, 0.00, 0.00])
    copy_rec = np.array([50.01, 50.01, 50.01, 50.01, 50.01])

    w_bar = 0.26
    ax.bar(x_pos - w_bar, copy_rec, width=w_bar, color=PALETTE["blue_main"], label="Copy-ML (Y): always 50.01%")
    ax.bar(x_pos, map_rec, width=w_bar, color=PALETTE["teal"], label="Token-MAP (cuts off q_z < q_m/4097)")
    ax.bar(x_pos + w_bar, hard_rec, width=w_bar, color=PALETTE["red_strong"], label="Matched-MI Hard Erasure (r <= 50%)")

    ax.axvline(1.5, color=PALETTE["dark"], linestyle="--", linewidth=1.2)
    ax.text(1.58, 57.5, "Exact MAP cliff:\nq_z < q_m / 4097", fontsize=8.1, fontweight="bold", color=PALETTE["dark"], va="top")

    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"w={w:.2f}" for w in w_vals], fontsize=8.8)
    ax.set_ylim(0, 74)
    ax.set_xlabel("Dominant-Mode Weight w (4,095 Nonmodal Tokens)")
    ax.set_ylabel("Nonmodal Exact Recovery (%)")
    ax.set_title("A. Blind-C1 (26/40 DEFER): Copy-ML Beats Hard Always")
    ax.legend(loc="upper left", fontsize=7.8, facecolor="white", framealpha=0.95, frameon=True, edgecolor="#DDDDDD")

    # ------------------------------------------------------------------
    # Panel B: Blind-C2 Exact RS(32,k) Direct Pair Advantage vs Nonlinear Ceiling
    # ------------------------------------------------------------------
    ax = axes[1]
    ks = np.array([32, 30, 28, 26, 24, 22, 20])
    delta_pair = np.array([2.0000, 1.9604, 1.5950, 0.8215, 0.2314, 0.0346, 0.0028])
    both_fail = np.array([99.997, 99.392, 91.008, 62.804, 7.409, 1.003, 0.076])  # % both fail full decode

    ax.plot(ks, delta_pair, marker="o", linewidth=2.2, markersize=6, color=PALETTE["blue_main"], label="Direct pair gain Δ_pair (pp)")
    ax.axhline(1.0, color=PALETTE["red_strong"], linestyle="--", linewidth=1.2, label="Pre-reg C2-P1 gate (1.00 pp)")

    # Plot nonlinear bounded-utility ceiling on secondary right y-axis ONLY where <=10% (k<=24) or annotate cleanly
    ax.scatter([24, 22, 20], [7.409, 1.003, 0.076], marker="s", s=46, color=PALETTE["violet"], zorder=5, label="Nonlinear ceiling P(N_X<k, N_Y<k) (pp)")
    ax.plot([24, 22, 20], [7.409, 1.003, 0.076], linestyle=":", linewidth=1.5, color=PALETTE["violet"])

    ax.annotate(
        "Rate-opt k=24:\nΔ_pair = 0.23 pp\nCeiling = 7.41 pp",
        xy=(24, 0.30),
        xytext=(27.8, 4.15),
        fontsize=8.0,
        color=PALETTE["dark"],
        ha="center",
        arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=1.15),
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F4F8FB", edgecolor=PALETTE["blue_secondary"], lw=0.8),
    )
    ax.annotate(
        "k=22: ceiling 1.00 pp\nk=20: ceiling 0.08 pp",
        xy=(22, 1.08),
        xytext=(20.8, 3.15),
        fontsize=7.8,
        color=PALETTE["violet"],
        ha="center",
        arrowprops=dict(arrowstyle="->", color=PALETTE["violet"], lw=1.1),
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FAF5FA", edgecolor=PALETTE["violet"], lw=0.75),
    )

    ax.set_xticks(ks)
    ax.set_xlim(33.2, 18.6)
    ax.set_ylim(-0.3, 8.8)
    ax.set_xlabel("Systematic Information Packets k in RS(32, k)  (decreasing rate →)")
    ax.set_ylabel("Advantage / Bound (percentage points)")
    ax.set_title("B. Blind-C2 (20/40 DEFER): Exact RS(32,k) Attenuation")
    ax.legend(loc="upper left", fontsize=7.9)

    # ------------------------------------------------------------------
    # Panel C: Blind-C3 Exact Information-Relaxed TV Upper Bound (ANALYTICAL KILL)
    # ------------------------------------------------------------------
    ax = axes[2]
    codes = ["RS(16,10)", "RS(16,12)", "RS(16,14)", "RS(16,16)"]
    ub_h8 = np.array([0.1317, 0.6693, 0.7680, 0.1002])
    ub_h16 = np.array([0.1100, 0.5605, 0.6427, 0.0836])
    xc = np.arange(len(codes))
    wb = 0.34

    b1 = ax.bar(xc - wb / 2, ub_h8, width=wb, color=PALETTE["blue_main"], label="Exact TV Upper Bound (H = 8)")
    b2 = ax.bar(xc + wb / 2, ub_h16, width=wb, color=PALETTE["teal"], label="Exact TV Upper Bound (H = 16)")
    ax.axhline(1.00, color=PALETTE["red_strong"], linestyle="--", linewidth=1.6, label="Required C3-P3 Gate (1.00 pp)")
    ax.axhspan(1.00, 1.56, color="#FCEAEA", alpha=0.65, zorder=0)
    ax.text(1.5, 1.06, "UNREACHABLE BY ANY 4-GROUP UTILITY (0 <= U <= 1)", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=PALETTE["red_strong"])

    for b, val in zip(b1, ub_h8):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.025, f"{val:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=PALETTE["blue_main"])
    for b, val in zip(b2, ub_h16):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.025, f"{val:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=PALETTE["teal"])

    ax.text(
        0.98,
        0.96,
        "Actual causal Joint − Marginal:\nRS(16,12) = 0.00027 pp (H=8)\nMax all rates = 0.00063 pp",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.6,
        color=PALETTE["dark"],
        bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor="#CCCCCC", lw=0.8),
    )

    ax.set_xticks(xc)
    ax.set_xticklabels(codes, fontsize=8.9)
    ax.set_ylim(0, 1.54)
    ax.set_xlabel("Deadline-Feasible Stride-4 Interleaved Code (T = 64)")
    ax.set_ylabel("Max Adaptive − Fixed Gain (pp)")
    ax.set_title("C. Blind-C3 (15/40 KILL): Exact TV Impossibility Bound")
    ax.legend(loc="upper left", fontsize=7.5, facecolor="white", framealpha=0.92, frameon=True, edgecolor="#DDDDDD")

    for ext in ("png", "pdf"):
        out = OUT_DIR / f"fig_R40_most_explanatory.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved {OUT_DIR / 'fig_R40_most_explanatory.png'} and .pdf")


if __name__ == "__main__":
    main()
