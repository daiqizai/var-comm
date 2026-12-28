#!/usr/bin/env python3
"""Generate publication-ready Figure R14 (figures4papers style) from audited R14-P1, R14-P2, and R14-P3 data."""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_2": "#AADCA9",
    "green_3": "#8BCF8B",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral": "#CFCECE",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "dark": "#222222",
}

WT = "$SEMCOM_WORKTREE"
p1_json = json.load(open(os.path.join(WT, "experiments/R14-P1_preisach_hysteresis/summary_metrics.json")))
p2_json = json.load(open(os.path.join(WT, "experiments/R14-P2_xor_channel_deferral/summary_metrics.json")))
p3_json = json.load(open(os.path.join(WT, "experiments/R14-P3_procrustes_telemetry/summary_metrics.json")))

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 10.5,
    "axes.linewidth": 1.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 1.3,
    "ytick.major.width": 1.3,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

fig = plt.figure(figsize=(17.2, 5.2))
gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.0, 1.15], left=0.048, right=0.985, top=0.81, bottom=0.22, wspace=0.35)
axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])]

# --- Panel (a): R14-P1 WISDM 2,048-bit Execution Disagreement & Audited Causal Decomposition ---
ax = axes[0]
# Audited exact numbers from R14_audit_P1.md (max_abs_diff 2.78e-17)
labels_a = [
    "Direct\nRank-AC",
    "VQ\nWaveform",
    "VQ\nLocal",
    "Zero-Look.\nStateful*",
    "2-Block\nW=2*",
    "Matched\nPerm.",
    "VQ-\nPreisach",
    "Stratum\nMean*",
]
vals_a = [14.11661, 11.72198, 11.34419, 8.67531, 8.46783, 8.46713, 8.45917, 8.43938]
cols_a = [
    PALETTE["neutral"],
    PALETTE["neutral"],
    PALETTE["red_2"],
    PALETTE["teal"],
    PALETTE["blue_secondary"],
    PALETTE["violet"],
    PALETTE["blue_main"],
    PALETTE["green_3"],
]
xa = np.arange(len(labels_a))
bars = ax.bar(xa, vals_a, width=0.64, color=cols_a, edgecolor="#333333", linewidth=0.9, zorder=3)
ax.axhline(8.45917, color=PALETTE["blue_main"], linestyle="--", linewidth=1.1, alpha=0.75, zorder=2)
ax.set_ylim(0, 17.5)
ax.set_xticks(xa)
ax.set_xticklabels(labels_a, fontsize=8.0)
ax.set_ylabel("Relay Execution Disagreement (%)", fontsize=10.2, fontweight="bold")
ax.set_title("(a) R14-P1 WISDM (2,048 b): Stateful Causal VQ\nCaptures 92.5% of Gain; Perm Retains 99.7%", fontsize=10.4, fontweight="bold", pad=10)
ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)
for b, v in zip(bars, vals_a):
    ax.text(b.get_x() + b.get_width() / 2.0, v + 0.30, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=PALETTE["dark"])
ax.annotate(
    "Zero-lookahead causal\nstateful VQ: -23.5% rel\n(92.5% of Preisach gain!)",
    xy=(3.15, 9.85),
    xytext=(4.95, 14.5),
    fontsize=8.0,
    fontweight="bold",
    color=PALETTE["teal"],
    ha="center",
    arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=1.2),
    bbox=dict(boxstyle="round,pad=0.28", facecolor="#F0FAF9", edgecolor=PALETTE["teal"], lw=0.9),
)
ax.text(0.01, -0.25, "*Audited read-only decomposition on frozen codebooks (18 DEV subjects, 18.28M outputs).", transform=ax.transAxes, fontsize=7.5, color="#555555")

# --- Panel (b): R14-P2 CLINC150 3-Way XOR Higher-Order Dependence Saving & Gate Margin ---
ax = axes[1]
costs_b = ["c = 0.08", "c = 0.10\n(Primary)", "c = 0.12"]
# From audited R14-P2 summary: saving vs Blind-at-A with intent-cluster 95% CI
sav_b = [0.004349, 0.004474, 0.004267]
ci_lo = [-0.000024, 0.000068, -0.000471]
ci_hi = [0.009062, 0.009194, 0.009337]
# Also plot vs Fully Blind DP on right or as secondary bars -> keep clean: primary saving vs Blind-at-A + CI vs 0.005 gate!
xb = np.arange(len(costs_b))
yerr_lo = [s - lo for s, lo in zip(sav_b, ci_lo)]
yerr_hi = [hi - s for s, hi in zip(sav_b, ci_hi)]
bars_b = ax.bar(xb, [s * 1000 for s in sav_b], width=0.48, color=[PALETTE["blue_secondary"], PALETTE["blue_main"], PALETTE["blue_secondary"]], edgecolor="#333333", linewidth=1.0, zorder=3)
ax.errorbar(xb, [s * 1000 for s in sav_b], yerr=[[e * 1000 for e in yerr_lo], [e * 1000 for e in yerr_hi]], fmt="none", ecolor=PALETTE["dark"], elinewidth=1.5, capsize=5, zorder=4)
ax.axhline(5.0, color=PALETTE["red_strong"], linestyle="--", linewidth=1.4, label="Preregistered G4 gate (5.0e-3)", zorder=2)
ax.axhline(0.0, color="#666666", linestyle="-", linewidth=0.9, zorder=2)
ax.set_ylim(-1.6, 15.2)
ax.set_xticks(xb)
ax.set_xticklabels(costs_b, fontsize=9.2)
ax.set_ylabel("Episode Cost Saving vs Blind-at-A (x 10^-3)", fontsize=10.2, fontweight="bold")
ax.set_title("(b) R14-P2 CLINC150: 3-Way XOR Dependence\n(7/8 PASS: CI > 0, Misses G4 by 0.53e-3)", fontsize=10.4, fontweight="bold", pad=10)
ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)
for b, s, hi in zip(bars_b, sav_b, ci_hi):
    ax.text(b.get_x() + b.get_width() / 2.0, hi * 1000 + 0.35, f"+{s*1000:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=PALETTE["blue_main"])
ax.text(
    0.50, 0.97,
    "Reversal = 15.53% (466/3,000) | 0.5 s Null = 0/3,000\nvs Fully Blind DP = +16.24e-3",
    transform=ax.transAxes, ha="center", va="top", fontsize=7.9,
    bbox=dict(boxstyle="round,pad=0.30", facecolor="#F2F6FA", edgecolor=PALETTE["blue_secondary"], lw=0.9),
)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), frameon=False, fontsize=8.4)

# --- Panel (c): R14-P3 UCI-HAR Procrustes Descriptor Opportunity Cost (10.44x Worse Than RS83) ---
ax = axes[2]
arms_c = ["DescFree\nRS83", "DescFree\nUEP", "Classical\nMMSE", "POCS\n(0-learn)", "DescFree\nRS86", "SOFT\nProj.", "IN\n(Proposed)", "OUT-\neffic."]
prim_mse = [0.039526, 0.147934, 0.205328, 0.280194, 0.353398, 0.402895, 0.412658, 0.475871]
diff_mse = [0.028261, 0.049241, 0.066203, 0.077296, 0.054219, 0.273980, 0.302043, 0.237213]
xc = np.arange(len(arms_c))
w = 0.38
from matplotlib.patches import Patch
b1 = ax.bar(xc - w / 2, prim_mse, width=w, color=PALETTE["blue_main"], edgecolor="#333333", linewidth=0.8, zorder=3)
b2 = ax.bar(xc + w / 2, diff_mse, width=w, color=PALETTE["red_strong"], edgecolor="#333333", linewidth=0.8, zorder=3)
b1[0].set_facecolor(PALETTE["green_3"])
ax.set_ylim(0, 0.59)
ax.set_xticks(xc)
ax.set_xticklabels(arms_c, fontsize=7.8)
ax.set_ylabel("Normalized MSE (3-5 Packet Losses)", fontsize=10.2, fontweight="bold")
ax.set_title("(c) R14-P3 UCI-HAR (4,096 b): Descriptor Cost\n(RS83 Beats IN 10.44x; +27.3% Temporal Loss)", fontsize=10.4, fontweight="bold", pad=10)
ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)
ax.annotate(
    "10.44x lower MSE!\n(0.0395 vs 0.4127,\n6/6 subjects)",
    xy=(0 - w / 2, 0.045),
    xytext=(1.75, 0.46),
    fontsize=8.1,
    fontweight="bold",
    color="#1F6F3D",
    ha="center",
    arrowprops=dict(arrowstyle="->", color="#1F6F3D", lw=1.2),
    bbox=dict(boxstyle="round,pad=0.28", facecolor="#EDF8F0", edgecolor=PALETTE["green_3"], lw=0.9),
)
handles_c = [
    Patch(facecolor=PALETTE["blue_main"], edgecolor="#333333", label="Primary Waveform MSE"),
    Patch(facecolor=PALETTE["green_3"], edgecolor="#333333", label="Winning RS83 MSE"),
    Patch(facecolor=PALETTE["red_strong"], edgecolor="#333333", label="Primary 1st-Diff MSE"),
]
ax.legend(handles=handles_c, loc="upper center", bbox_to_anchor=(0.48, -0.19), ncol=2, frameon=False, fontsize=8.0)
ax.text(0.99, 0.96, "Hard coeff clamp\nincompatible w/ C_tilde\non 353/384 full windows", transform=ax.transAxes, ha="right", va="top", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFF5F5", edgecolor=PALETTE["red_2"], lw=0.9))

fig.suptitle(
    "Round 14 Audited Real-System Screening (13.5 GPU-min, 0/16 Holdouts): Stateful VQ Discovery, XOR Margin & Descriptor Cost",
    fontsize=12.6, fontweight="bold", y=0.96, color=PALETTE["dark"]
)

out_dir = os.path.join(WT, "rounds/R14/summary")
os.makedirs(out_dir, exist_ok=True)
for ext in ("pdf", "png"):
    p = os.path.join(out_dir, f"fig_R14_most_explanatory.{ext}")
    fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.08)
    print("Saved:", p)
plt.close(fig)
