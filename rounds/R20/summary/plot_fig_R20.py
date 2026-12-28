#!/usr/bin/env python3
"""Render fig_R20_most_explanatory.{pdf,png} (figures4papers publication style)."""
import os
os.environ.setdefault("MPLCONFIGDIR", "$SEMCOM_CACHE_DIR/mpl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_2": "#AADCA9",
    "green_3": "#4E9A51",
    "red_1": "#F6CFCB",
    "red_strong": "#B64342",
    "neutral": "#8C8C8C",
    "neutral_light": "#E6E6E6",
    "teal": "#2B7A83",
    "violet": "#8A4A8A",
    "amber": "#C97A16",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial", "sans-serif"],
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.linewidth": 1.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.frameon": False,
    "legend.fontsize": 9.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.9), gridspec_kw={"width_ratios": [1.08, 1.05, 1.02]})
fig.subplots_adjust(left=0.055, right=0.985, top=0.84, bottom=0.16, wspace=0.31)

# -------------------------------------------------------------------------
# Panel (a): Depth-by-Depth SI-SDR Gain (dB) vs Greedy G across k=1, k=2, K=4
#            with exact 95% speaker-cluster bootstrap CIs (N=16 speakers)
# -------------------------------------------------------------------------
ax = axes[0]
depths = ["k = 1\n(0.75 kbps\ndiagnostic)", "k = 2\n(1.5 kbps\nofficial prefix)", "K = 4\n(3.0 kbps\nfull depth)"]
x = np.arange(len(depths))
w = 0.33

j_val = np.array([-0.63045, +0.09847, +0.45827])
j_lo = j_val - np.array([-0.78789, -0.00292, +0.40805])
j_hi = np.array([-0.47425, +0.19107, +0.51998]) - j_val

p_val = np.array([-0.54307, +0.39150, +0.37869])
p_lo = p_val - np.array([-0.68769, +0.31515, +0.32494])
p_hi = np.array([-0.38436, +0.46928, +0.43324]) - p_val

b1 = ax.bar(x - w/2, j_val, width=w, color=PALETTE["red_strong"], alpha=0.9,
            label="Joint Beam J (B=16)", edgecolor="#222222", linewidth=0.8)
b2 = ax.bar(x + w/2, p_val, width=w, color=PALETTE["blue_main"], alpha=0.92,
            label="Prefix-Aware P (B=16, α=0.5)", edgecolor="#222222", linewidth=0.8)

ax.errorbar(x - w/2, j_val, yerr=[j_lo, j_hi], fmt="none", ecolor="#222222", elinewidth=1.2, capsize=3.5)
ax.errorbar(x + w/2, p_val, yerr=[p_lo, p_hi], fmt="none", ecolor="#222222", elinewidth=1.2, capsize=3.5)

ax.axhline(0.0, color="#333333", linewidth=1.0)
# Preregistered S3 prefix-damage threshold at k=2 (-0.30 dB)
ax.plot([0.55, 1.45], [-0.30, -0.30], linestyle="--", color=PALETTE["amber"], linewidth=1.5)
ax.text(1.0, -0.34, "S3 kill gate: ≤ -0.30 dB", ha="center", va="top", fontsize=8.3,
        color=PALETTE["amber"], fontweight="bold")

# Value annotations carefully positioned outside error bars
j_lbl_y = [-0.82, +0.22, +0.55]
p_lbl_y = [-0.72, +0.50, +0.465]
j_va = ["top", "bottom", "bottom"]
p_va = ["top", "bottom", "bottom"]
for i in range(3):
    ax.text(x[i] - w/2, j_lbl_y[i], f"{j_val[i]:+.2f}", ha="center", va=j_va[i],
            fontsize=8.6, fontweight="bold", color=PALETTE["red_strong"])
    ax.text(x[i] + w/2, p_lbl_y[i], f"{p_val[i]:+.2f}", ha="center", va=p_va[i],
            fontsize=8.6, fontweight="bold", color=PALETTE["blue_main"])

# Compact WER & MSE callout box in upper-left
ax.text(0.03, 0.96,
        "S2 Latent H (k=2): +1.62% < 2.0% (FAIL)\n"
        "Whisper WER Δ (J−G):\n"
        "  k=1: +49.6 pp (15/16) | k=2: +1.58 pp (CI×0)\n"
        "  K=4: −1.26 pp (CI < 0, 12/16 better)",
        transform=ax.transAxes, va="top", ha="left", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8F9FA", edgecolor="#CCCCCC", linewidth=0.9))

ax.set_xticks(x)
ax.set_xticklabels(depths)
ax.set_ylabel("Decoded 24 kHz SI-SDR Δ vs Greedy G (dB)")
ax.set_ylim(-1.02, 0.98)
ax.set_title("(a) EnCodec-24kHz Depth Reversal (N=16 Speakers)")
ax.legend(loc="lower right", fontsize=8.4)
ax.grid(axis="y", linestyle=":", alpha=0.45)

# -------------------------------------------------------------------------
# Panel (b): Zero-Extra-Bit Search Pareto Frontier (Official 1.5 vs 3.0 kbps)
# -------------------------------------------------------------------------
ax = axes[1]
# Exact audited 24 kHz SI-SDR deltas vs Greedy G (G = 0.16494 at 1.5k, 3.38988 at 3.0k)
arms = {
    "G (Greedy, 1×)": (0.00000, 0.00000, PALETTE["neutral"], "s", 78, (0.016, -0.026), "left"),
    "L (Lock k=2, 12.25×)": (0.00000, 3.47710 - 3.38988, PALETTE["violet"], "D", 78, (0.016, 0.006), "left"),
    "E (Beam k=2, 12.25×)": (0.55250 - 0.16494, 3.53080 - 3.38988, PALETTE["teal"], "^", 92, (-0.014, 0.036), "right"),
    "J (Joint K=4, 12.25×)": (0.26341 - 0.16494, 3.84815 - 3.38988, PALETTE["red_strong"], "o", 92, (0.018, 0.038), "left"),
    "P (Prefix α=0.5, 12.25×)": (0.55644 - 0.16494, 3.76857 - 3.38988, PALETTE["blue_main"], "*", 210, (-0.020, 0.095), "center"),
}

# Shade Pareto-improving quadrant relative to G
ax.axvspan(0.0, 0.50, ymin=0.11, ymax=1.0, color="#EEF6EE", alpha=0.55, zorder=0)
ax.axhline(0.0, color="#555555", linestyle="--", linewidth=0.9)
ax.axvline(0.0, color="#555555", linestyle="--", linewidth=0.9)

# Connect Pareto front E -> P -> J
px = [0.55250 - 0.16494, 0.55644 - 0.16494, 0.26341 - 0.16494]
py = [3.53080 - 3.38988, 3.76857 - 3.38988, 3.84815 - 3.38988]
ax.plot(px, py, linestyle="-", color="#777777", linewidth=1.2, alpha=0.65, zorder=1)

# Plot error bars for J and P
ax.errorbar(0.09847, 0.45827,
            xerr=[[0.09847 - (-0.00292)], [0.19107 - 0.09847]],
            yerr=[[0.45827 - 0.40805], [0.51998 - 0.45827]],
            fmt="none", ecolor=PALETTE["red_strong"], elinewidth=1.2, capsize=3, zorder=2)
ax.errorbar(0.39150, 0.37869,
            xerr=[[0.39150 - 0.31515], [0.46928 - 0.39150]],
            yerr=[[0.37869 - 0.32494], [0.43324 - 0.37869]],
            fmt="none", ecolor=PALETTE["blue_main"], elinewidth=1.3, capsize=3, zorder=2)

for name, (dx, dy, col, mk, sz, (ox, oy), ha) in arms.items():
    ax.scatter([dx], [dy], color=col, marker=mk, s=sz, edgecolor="#111111", linewidth=0.8, zorder=4)
    ax.text(dx + ox, dy + oy, name, fontsize=8.4, fontweight="bold" if "P (" in name or "J (" in name else "normal",
            color=col if col != PALETTE["neutral"] else "#333333", ha=ha, va="center")

ax.annotate("16/16 speakers win\nat BOTH bitrates\n(0 extra bits!)",
            xy=(0.375, 0.365), xytext=(0.175, 0.255),
            fontsize=8.2, fontweight="bold", color=PALETTE["blue_main"], ha="center",
            arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=1.25),
            bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor=PALETTE["blue_main"], lw=0.9))

ax.set_xlabel("Official Prefix 1.5 kbps (k=2) SI-SDR Δ vs G (dB)")
ax.set_ylabel("Full-Depth 3.0 kbps (K=4) SI-SDR Δ vs G (dB)")
ax.set_xlim(-0.07, 0.50)
ax.set_ylim(-0.07, 0.57)
ax.set_title("(b) Equal-Codebook Search Frontier (0 Extra Bits)")
ax.grid(True, linestyle=":", alpha=0.45)

# -------------------------------------------------------------------------
# Panel (c): 512-Frame Beam-Width Trajectory (Best D2 vs Final D2 vs D4)
# -------------------------------------------------------------------------
ax = axes[2]
widths = ["B=1\n(Greedy)", "B=4", "B=16\n(Joint J)", "B=64"]
wx = np.arange(len(widths))

best_d2 = np.array([0.701476, 0.685294, 0.678528, 0.678218])
final_d2 = np.array([0.701476, 0.698188, 0.709816, 0.728099])
d2_star = 0.678218

ax.plot(wx, final_d2, "-o", color=PALETTE["red_strong"], linewidth=2.0, markersize=6.5,
        label="Final k=2 MSE (after K=4 opt)")
ax.plot(wx, best_d2, "-s", color=PALETTE["teal"], linewidth=2.0, markersize=6.0,
        label="Stage-2 Best k=2 MSE")
ax.axhline(d2_star, color="#222222", linestyle="--", linewidth=1.2, label="Exact 2-Stage Opt D₂* = 0.6782")

for i, (f2, b2) in enumerate(zip(final_d2, best_d2)):
    if i == 0:
        ax.text(wx[i] + 0.08, f2 + 0.0045, f"{f2:.4f}", fontsize=8.2, color="#333333", ha="left")
    elif i == 1:
        ax.text(wx[i], f2 + 0.0045, f"{f2:.4f}", fontsize=8.2, color=PALETTE["red_strong"], ha="center", fontweight="bold")
        ax.text(wx[i] + 0.08, b2 + 0.0038, f"{b2:.4f}", fontsize=8.1, color=PALETTE["teal"], ha="left")
    else:
        ax.text(wx[i], f2 + 0.0045, f"{f2:.4f}", fontsize=8.2, color=PALETTE["red_strong"], ha="center", fontweight="bold")
        ax.text(wx[i], b2 - 0.0062, f"{b2:.4f}", fontsize=8.1, color=PALETTE["teal"], ha="center")

ax.text(0.03, 0.96,
        "Active Voronoi Geometry (37,688 frames):\n"
        "• Mean ||c₂||/||c₁|| = 0.085, yet 46.2% Q₁ flip!\n"
        "• Median Q₁ margin m = 0.33 vs proj 2tᵀ(a−b) = 47.3\n"
        "• B=64 hits 512/512 exact D₂*, D₄ drops 0.443→0.426",
        transform=ax.transAxes, va="top", ha="left", fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8F9FA", edgecolor="#CCCCCC", linewidth=0.9))

ax.set_xticks(wx)
ax.set_xticklabels(widths)
ax.set_ylabel("Per-Coord k=2 Latent MSE (512-Frame Audit)")
ax.set_ylim(0.648, 0.770)
ax.set_title("(c) Why Prefix Flips Don't Break 1.5 kbps")
ax.legend(loc="lower left", fontsize=8.1)
ax.grid(axis="y", linestyle=":", alpha=0.45)

fig.suptitle("Round 20 (Law 20): Real Frozen EnCodec-24kHz RVQ Beam Search — Official 1.5 kbps Refutes Paradox & Exposes 0-Bit Pareto Frontier",
             fontsize=12.8, fontweight="bold", y=0.955)

out_base = "$SEMCOM_WORKTREE/rounds/R20/summary/fig_R20_most_explanatory"
os.makedirs(os.path.dirname(out_base), exist_ok=True)
fig.savefig(out_base + ".pdf", bbox_inches="tight", pad_inches=0.06)
fig.savefig(out_base + ".png", dpi=300, bbox_inches="tight", pad_inches=0.06)
plt.close(fig)
print("Saved", out_base + ".pdf and .png")
