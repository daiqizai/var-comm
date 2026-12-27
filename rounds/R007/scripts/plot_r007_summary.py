#!/usr/bin/env python3
"""Render publication-ready 4-panel R007 diagnostic summary figure (PNG 300 DPI + PDF)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_2": "#AADCA9",
    "green_3": "#56A856",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral": "#CFCECE",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "dark": "#222222",
}


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial", "sans-serif"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.linewidth": 1.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.6,
        "legend.frameon": False,
        "legend.fontsize": 8.1,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def main() -> None:
    apply_style()
    rdir = Path(__file__).resolve().parents[1]
    out_dir = rdir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8))
    plt.subplots_adjust(wspace=0.25, hspace=0.34)

    # ---------------- Panel A: R007-EXP1 MIT-BIH ECG ----------------
    ax = axes[0, 0]
    exp1_sum = json.loads((rdir / "exp1_ecg_posterior_nonmonotonicity/results/dev_summary.json").read_text())
    cond_a = exp1_sum["mechanism"]["A"]["4"]["conditional"]
    cond_b = exp1_sum["mechanism"]["B"]["4"]["conditional"]

    # Read full-window DPCM from channel_rate_curve.csv (track B, Trad_DirectDPCM_Zstd, wire 44496, s=1)
    dpcm_a_r4, dpcm_b_r4 = 0.0, 0.0
    with (rdir / "exp1_ecg_posterior_nonmonotonicity/results/channel_rate_curve.csv").open() as f:
        for row in csv.DictReader(f):
            if row["method"] == "Trad_DirectDPCM_Zstd" and row["wire_bytes"] == "44496" and float(row["s"]) == 1.0:
                if row["track"] == "B":
                    dpcm_b_r4 = 100.0 * float(row["r4"])
                elif row["track"] == "A":
                    dpcm_a_r4 = 100.0 * float(row["r4"])

    cats = ["PS_Base\n(No W)", "PS_Enh\n(+1b W)", "SafetyGate\n(G<=0)", "OT-Coupled\n(Exact Marg.)", "DPCM+Zstd\n(Same Bytes)"]
    vals_a = [
        100.0 * cond_a["PS_Base"]["r4"]["mean"],
        100.0 * cond_a["PS_Enh"]["r4"]["mean"],
        100.0 * cond_a["PS_SafetyGate"]["r4"]["mean"],
        100.0 * cond_a["PS_OTCoupled"]["r4"]["mean"],
        dpcm_a_r4,
    ]
    vals_b = [
        100.0 * cond_b["PS_Base"]["r4"]["mean"],
        100.0 * cond_b["PS_Enh"]["r4"]["mean"],
        100.0 * cond_b["PS_SafetyGate"]["r4"]["mean"],
        100.0 * cond_b["PS_OTCoupled"]["r4"]["mean"],
        dpcm_b_r4,
    ]
    x = np.arange(len(cats))
    w = 0.36
    b1 = ax.bar(x - w / 2, vals_a, width=w, color=PALETTE["blue_main"], label="Track A: 5-State Clipped Model (G4>0)")
    b2 = ax.bar(x + w / 2, vals_b, width=w, color=PALETTE["red_strong"], label="Track B: Unclipped Raw 12-bit ADC (G4>0)")
    for bars in (b1, b2):
        for rect in bars:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 0.45, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.6)

    ax.annotate(
        "+7.72 pp (15/15)\nExact paradox!",
        xy=(1 - w / 2, vals_a[1] + 1.8),
        xytext=(0.10, 29.2),
        fontsize=7.6,
        color=PALETTE["blue_main"],
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=1.1),
    )
    ax.annotate(
        "Raw QRS tails flip sign:\n-0.77 pp (5/15)",
        xy=(1 + w / 2, vals_b[1] + 1.8),
        xytext=(2.55, 27.6),
        fontsize=7.6,
        color=PALETTE["red_strong"],
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=1.1),
    )
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.1)
    ax.set_ylabel("Severe Excursion Rate |e| > 4 ADC (%)")
    ax.set_ylim(0, 38.5)
    ax.set_title("A. MIT-BIH ECG: Posterior Non-Monotonicity vs Raw Tail Flip")
    ax.legend(loc="upper right", fontsize=7.7)

    # ---------------- Panel B: R007-EXP2 MovieLens 1M Condorcet ----------------
    ax = axes[0, 1]
    r_th, unif_th, cyc_th = [], [], []
    with (rdir / "exp2_condorcet_hodge_preference/results/theory_exact_curves.csv").open() as f:
        for row in csv.DictReader(f):
            r_th.append(float(row["r"]))
            unif_th.append(100.0 * float(row["unif_exact" if "unif_exact" in row else "unif_closed"]))
            cyc_th.append(100.0 * float(row["cyc_closed"]))

    r_emp_s, d_emp_s, r_emp_a, d_emp_a = [], [], [], []
    with (rdir / "exp2_condorcet_hodge_preference/results/erasure_curve_summary.csv").open() as f:
        for row in csv.DictReader(f):
            if row["prior"] == "empirical" and row["estimator"] == "exact":
                if row["query"] == "strict":
                    r_emp_s.append(float(row["r"]))
                    d_emp_s.append(100.0 * float(row["delta_real_mean"]))
                elif row["query"] == "all_corated":
                    r_emp_a.append(float(row["r"]))
                    d_emp_a.append(100.0 * float(row["delta_real_mean"]))

    ax.plot(r_th, unif_th, "--", color=PALETTE["teal"], lw=2.0, label="Theory Uniform Prior: r^3 / 54 (1.85 pp)")
    ax.plot(r_emp_s, d_emp_s, "o-", color=PALETTE["blue_main"], lw=2.2, ms=5.5,
            label="MovieLens Strict Triples (5.23% cycles, +1.54 pp)")
    ax.plot(r_emp_a, d_emp_a, "s-", color=PALETTE["red_strong"], lw=2.0, ms=5.0,
            label="MovieLens All Co-Rated (99.24% ties -> 0.01 pp)")
    ax.axhline(0.0, color=PALETTE["neutral"], lw=1.0, zorder=0)
    ax.set_xlabel("Ballot Packet Arrival Probability r")
    ax.set_ylabel("Transitivity Excess Hamming Cost (pp)")
    ax.set_ylim(-0.32, 2.58)
    ax.set_xlim(-0.03, 1.03)
    ax.set_title("B. MovieLens 1M: Condorcet Penalty vs 5-Star Tie Attrition")
    ax.legend(loc="upper left", fontsize=7.55)

    # Inset for Cyclic-Prior interior minimum r_min = 0.52 & 256B Hodge/Raw veto
    ins = ax.inset_axes([0.08, 0.34, 0.36, 0.31])
    ins.plot(r_th, cyc_th, "-", color=PALETTE["violet"], lw=1.8)
    idx_min = int(np.argmin(cyc_th))
    ins.scatter([r_th[idx_min]], [cyc_th[idx_min]], color=PALETTE["red_strong"], s=24, zorder=5)
    ins.set_title("Cyclic Prior Min (r*=0.52)", fontsize=7.1, pad=2)
    ins.tick_params(labelsize=6.7)
    ins.spines["top"].set_visible(False)
    ins.spines["right"].set_visible(False)
    ins.set_ylim(4.5, 17.0)
    ax.text(
        0.48, 1.08,
        "256 B Wire Shootout:\nRaw 3-bit Pack & Hodge\nGrad+Curl hit 0.00% err\n(4/4 micro-budgets vetoed)",
        fontsize=7.3,
        color=PALETTE["dark"],
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F5F7FA", edgecolor=PALETTE["neutral"], lw=0.8),
    )

    # ---------------- Panel C: R007-EXP3 Middlebury 2014 3D Disparity ----------------
    ax = axes[1, 0]
    by_k_fam: dict[int, dict[str, list[float]]] = {}
    with (rdir / "exp3_disparity_burst_reversal/results/rate_utility_concavity.csv").open() as f:
        for row in csv.DictReader(f):
            if row["split"] == "dev_eval":
                k = int(row["k"])
                fam = row["family"]
                by_k_fam.setdefault(k, {}).setdefault(fam, []).append(100.0 * float(row["V_U_edge"]))
    ks = sorted(by_k_fam.keys())
    v_curve = [float(np.mean([np.mean(vs) for vs in by_k_fam[k].values()])) for k in ks]
    v_map = dict(zip(ks, v_curve))

    ax.plot(ks, v_curve, "o-", color=PALETTE["blue_main"], lw=2.2, ms=5.2,
            label="2D MED / Wavelet + Zstd Frontier V(k)")
    # Jensen chord from k=32 to k=64
    ax.plot([32, 64], [v_map[32], v_map[64]], "--", color=PALETTE["red_strong"], lw=1.9,
            label=f"Bursty 32/64 Chord (Mid={0.5*(v_map[32]+v_map[64]):.2f}%)")
    ax.scatter([48], [v_map[48]], color=PALETTE["green_3"], s=65, zorder=6,
               label=f"Smooth RS(64,48): {v_map[48]:.2f}% (12/12 families)")
    ax.scatter([47.25], [98.9023], marker="D", color=PALETTE["violet"], s=52, zorder=6,
               label="Paid-CSI Bursty (-1024 B): 98.90% (-1.10 pp)")

    ax.annotate(
        "Strictly concave (J_raw = -0.79 pp):\nMED step <= 0.457 px saturates\n<=0.5 px edge hits by k=40!",
        xy=(48, v_map[48]),
        xytext=(21, 56),
        fontsize=7.7,
        color=PALETTE["dark"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["green_3"], lw=1.2),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F5FAF5", edgecolor=PALETTE["green_3"], lw=0.8),
    )
    ax.set_xlabel("Delivered Payload Packets k (1,008 B net / 1,024 B wire each)")
    ax.set_ylabel("Depth-Edge Subpixel Hit Rate U_edge (%)")
    ax.set_xlim(6, 66)
    ax.set_ylim(15, 105.5)
    ax.set_title("C. Middlebury 2014 3D Disparity: Concavity Kills Burst Reversal")
    ax.legend(loc="lower right", fontsize=7.6)

    # ---------------- Panel D: R007-EXP4 Mini-LibriSpeech Billed Feedback ----------------
    ax = axes[1, 1]
    rho_curves: dict[str, list[tuple[float, float]]] = {}
    target_methods = [
        "NF_AlwaysNew_PLC",
        "ACK_Periodic_4",
        "ACK_Every1",
        "Oracle_FreeACK",
        "NF_LBRR_BestAlpha_PLC",
    ]
    with (rdir / "exp4_speech_billed_feedback/results/rho_sweep_summary.csv").open() as f:
        for row in csv.DictReader(f):
            if row["wire_B"] == "512" and row["fee_B"] == "16" and row["method"] in target_methods:
                rho_curves.setdefault(row["method"], []).append((float(row["rho"]), float(row["D_sp"])))

    styles = {
        "NF_AlwaysNew_PLC": ("^--", PALETTE["neutral"], "No-Feedback Send-New + PLC"),
        "ACK_Periodic_4": ("o-", PALETTE["blue_secondary"], "Periodic Billed ACK (k=4, 4 B/slot)"),
        "ACK_Every1": ("s-", PALETTE["red_strong"], "Every-Slot Billed ACK (k=1, 16 B/slot)"),
        "Oracle_FreeACK": ("d:", PALETTE["violet"], "Oracle Free ACK (0 B fee, Y_t PLC floor)"),
        "NF_LBRR_BestAlpha_PLC": ("*-", PALETTE["green_3"], "Zero-ACK 50/50 LBRR + PLC (0.0716!)"),
    }
    x_idx = np.arange(6)
    rho_labels = ["0.0", "0.50", "0.90", "0.95", "0.98", "0.995"]
    for m in target_methods:
        pts = sorted(rho_curves[m], key=lambda t: t[0])
        ys = [p[1] for p in pts]
        mk, col, lbl = styles[m]
        ax.plot(x_idx, ys, mk, color=col, lw=2.1 if "LBRR" in m or "Periodic" in m else 1.8, ms=6.2 if "*" in mk else 5.0, label=lbl)

    ax.annotate(
        "Convex D(R) gap: binary ACK\nleaves new Y_t on 0-rate PLC,\nwhile 50/50 LBRR cuts D_sp 4.0x!",
        xy=(4, 0.0716),
        xytext=(0.55, 0.145),
        fontsize=7.6,
        color=PALETTE["dark"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["green_3"], lw=1.2),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F5FAF5", edgecolor=PALETTE["green_3"], lw=0.8),
    )
    ax.set_xticks(x_idx)
    ax.set_xticklabels(rho_labels)
    ax.set_xlabel("Markov Burst-Erasure Correlation rho (512 B / 16 B ACK fee, 32 kbps)")
    ax.set_ylabel("Weighted Causal Waveform Distortion D_sp")
    ax.set_ylim(0.0, 0.62)
    ax.set_title("D. LibriSpeech Streaming: Convex D(R) & LBRR Beat All-or-Nothing ACK")
    ax.legend(loc="upper right", fontsize=7.45)

    out_png = out_dir / "fig_r007_diagnostic.png"
    out_pdf = out_dir / "fig_r007_diagnostic.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved {out_png} ({out_png.stat().st_size} B) and {out_pdf} ({out_pdf.stat().st_size} B)")


if __name__ == "__main__":
    main()
