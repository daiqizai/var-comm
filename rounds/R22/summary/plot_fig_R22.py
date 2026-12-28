#!/usr/bin/env python3
"""Render fig_R22_most_explanatory.{pdf,png} (figures4papers publication style)."""
import os
os.environ.setdefault("MPLCONFIGDIR", "$SEMCOM_CACHE_DIR/mpl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_3": "#4E9A51",
    "red_strong": "#B64342",
    "neutral": "#6E6E6E",
    "teal": "#2B7A83",
    "violet": "#8A4A8A",
    "amber": "#C97A16",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial", "sans-serif"],
    "font.size": 10.0,
    "axes.titlesize": 11.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.0,
    "axes.linewidth": 1.35,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "legend.frameon": False,
    "legend.fontsize": 8.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.1), gridspec_kw={"width_ratios": [1.12, 1.04, 1.02]})
fig.subplots_adjust(left=0.052, right=0.985, top=0.83, bottom=0.17, wspace=0.36)

# -------------------------------------------------------------------------
# Panel (a): Complementarity-Redundancy Antagonism across COIL-100 Stress Regimes
#            Exact audited numbers from R22_independent_audit.md Sec. 9 & 10 (60 deg)
# -------------------------------------------------------------------------
ax = axes[0]
labels = ["Clean\n(99.96%)", "σ=0.50\n(97.9%)", "G4*\n(85.0%)", "σ=0.75\n(88.8%)", "σ=1.00\n(70.5%)", "σ=1.85†\n(24.5%)", "σ=2.00†\n(20.5%)"]
x = np.arange(len(labels))

k3_common = np.array([0.99871, 0.97706, 0.81571, 0.86788, 0.62911, -0.05324, -0.08847])
k3_late   = np.array([0.99991, 0.99324, 0.88724, 0.95637, 0.87889,  0.65316,  0.62694])
k3_dup    = np.ones_like(k3_common)

v_common  = np.array([0.68782, 0.69374, 0.73601, 0.72456, 0.79999, 1.18904, 1.24493])

ax.axhline(1.0, color=PALETTE["neutral"], ls="--", lw=1.2, alpha=0.85, label="Exact 0° Repeat (κ₃ ≡ 1.0)")
ax.axhline(0.224, color=PALETTE["amber"], ls=":", lw=1.35, alpha=0.95, label="S3 3-Weight Barrier (|κ₃|=0.224)")
ax.axhline(0.0, color="#333333", ls="-", lw=0.9, alpha=0.65)

ax.plot(x, k3_late, "-s", color=PALETTE["teal"], lw=2.1, ms=5.5, label="Late-Prob Fusion 60° (κ₃)")
ax.plot(x, k3_common, "-o", color=PALETTE["blue_main"], lw=2.3, ms=6.2, label="Common-Pose Fusion 60° (κ₃)")

# Exploratory negative kappa3 bootstrap 95% CI bars on sigma=1.85, 2.00
ax.errorbar([5, 6], [-0.05324, -0.08847],
            yerr=[[0.05338, 0.05538], [0.05615, 0.05187]],
            fmt="none", ecolor=PALETTE["blue_main"], elinewidth=1.3, capsize=3.5, zorder=4)

ax.annotate("Exploratory sign flip\nκ₃ = −0.088 [−0.144, −0.037]",
            xy=(6, -0.095), xytext=(3.65, -0.25),
            ha="center", va="center", fontsize=7.8, fontweight="bold", color=PALETTE["red_strong"],
            arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=1.2))

ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=8.2)
ax.set_ylim(-0.36, 1.18)
ax.set_ylabel("3rd-Order Interaction κ₃ = 1 − 2g₂ + g₃")
ax.set_xlabel("COIL-100 Regime (1-View Top-1 Acc; *Clean Sparse; †Exploratory)")
ax.set_title("(a) Stronger Multiview Complementarity Shrinks κ₃")
ax.legend(loc="center left", fontsize=7.55, bbox_to_anchor=(0.01, 0.56))
ax.grid(True, axis="y", ls=":", alpha=0.45)

# -------------------------------------------------------------------------
# Panel (b): Exact Multinomial History Advantage (Full vs Lethal 6-Count)
#            & Exact Linear Scaling Law G_full-six = 0.003926 * |kappa_3|
# -------------------------------------------------------------------------
ax = axes[1]
# Scatter/curve of exact measured max H=16 Full-Six (x1e-3) vs |kappa_3| across audited regimes
pts_k3 = np.array([1.00000, 0.99871, 0.97706, 0.86788, 0.83780, 0.81571, 0.62911, 0.05324, 0.08847])
pts_g  = np.array([3.8757,  3.8734,  3.8276,  3.3853,  3.2444,  3.1937,  2.4573,  0.0000,  0.4677])
pts_l_k3 = np.array([0.99991, 0.99324, 0.95637, 0.88724, 0.87889, 0.65316, 0.62694])
pts_l_g  = np.array([3.8758,  3.8686,  3.7239,  3.4419,  3.4366,  2.5813,  2.5092])

kk = np.linspace(0.0, 1.05, 100)
ax.plot(kk, 3.92578 * kk, "--", color="#444444", lw=1.5, label="Exact Midpoint Law: 3.926·|κ₃|")
ax.scatter(pts_l_k3, pts_l_g, marker="s", s=48, color=PALETTE["teal"], edgecolor="#222222", lw=0.7, zorder=4, label="Late-Prob 60° (H=16 Max)")
ax.scatter(pts_k3[1:], pts_g[1:], marker="o", s=54, color=PALETTE["blue_main"], edgecolor="#222222", lw=0.7, zorder=5, label="Common-Pose 60° (H=16 Max)")
ax.scatter([1.0], [3.8757], marker="*", s=130, color=PALETTE["red_strong"], edgecolor="#222222", lw=0.7, zorder=6, label="0° Exact Repeat (Upper Anchor)")

ax.axhline(1.0, color=PALETTE["amber"], ls=":", lw=1.35, alpha=0.95)
ax.text(0.03, 1.08, "S4 Gate: Full − Six ≥ 1.0 ×10⁻³", fontsize=7.8, color=PALETTE["amber"], fontweight="bold")

# Inset box showing exact H=4,8,16 regime classification accuracy
ax.text(0.97, 0.05,
        "Exact Multinomial Regime Acc:\n"
        "  H=4:  6-cnt 74.0% | Full 74.4%\n"
        "  H=8:  6-cnt 78.4% | Full 82.5%\n"
        "  H=16: 6-cnt 78.2% | Full 90.7%\n"
        "  Pop. 1st+2nd moments: 50.0%\n"
        "  H=16 gap ΔA = +12.56 pp",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7.55,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F8F9FA", edgecolor="#CCCCCC", lw=0.9))

ax.set_xlim(-0.03, 1.06)
ax.set_ylim(-0.20, 4.45)
ax.set_xlabel("Absolute 3rd-Order Interaction |κ₃|")
ax.set_ylabel("H=16 Incremental Gain: Full − Six Bayes (×10⁻³)")
ax.set_title("(b) Causal Gain Scales Linearly with |κ₃|")
ax.legend(loc="upper left", fontsize=7.55)
ax.grid(True, ls=":", alpha=0.45)

# -------------------------------------------------------------------------
# Panel (c): The Antagonism Trade-Off at Non-Saturated Noise (σ=1.00, 60°)
#            Total AAA Utility (Perception) vs Higher-Order Gain (Adaptation)
# -------------------------------------------------------------------------
ax = axes[2]
arms = ["0° Exact\nRepeat", "0° Indep.\nRecapture", "60° Late\nProb.", "60° Common\nPose"]
xx = np.arange(len(arms))
w2 = 0.36

v_aaa_100 = [0.6875, 0.7912, 0.7269, 0.8000]
g_fs_100  = [3.8757, 2.6006, 3.4366, 2.4573]
acc3_100  = ["70.5%", "95.5%", "92.0%", "98.0%"]

ax_r = ax.twinx()
ax_r.spines["top"].set_visible(False)

b1 = ax.bar(xx - w2/2, v_aaa_100, width=w2, color=PALETTE["blue_main"], alpha=0.90, edgecolor="#222222", lw=0.75, label="Total AAA Utility (left)")
b2 = ax_r.bar(xx + w2/2, g_fs_100, width=w2, color=PALETTE["red_strong"], alpha=0.86, edgecolor="#222222", lw=0.75, label="H=16 Full − Six ×10⁻³ (right)")

for i in range(4):
    ax.text(xx[i] - w2*0.56, v_aaa_100[i] + 0.015, f"{v_aaa_100[i]:.3f}\n({acc3_100[i]})",
            ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=PALETTE["blue_main"])
    ax_r.text(xx[i] + w2*0.56, g_fs_100[i] + 0.09, f"{g_fs_100[i]:.2f}",
              ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=PALETTE["red_strong"])

ax.set_xticks(xx)
ax.set_xticklabels(arms, fontsize=8.4)
ax.set_ylim(0.0, 1.08)
ax_r.set_ylim(0.0, 5.15)
ax.set_ylabel("Equal-Prior AAA Normalized Utility (3-View Acc)", color=PALETTE["blue_main"])
ax_r.set_ylabel("H=16 Max Full − Six Gain (×10⁻³)", color=PALETTE["red_strong"])
ax.set_title("(c) Non-Saturated σ=1.00: Better Fusion Cuts Gain")

l1, lb1 = ax.get_legend_handles_labels()
l2, lb2 = ax_r.get_legend_handles_labels()
ax.legend(l1 + l2, lb1 + lb2, loc="upper center", bbox_to_anchor=(0.50, 1.00),
          ncol=2, fontsize=7.4, columnspacing=0.8, handletextpad=0.35)
ax.grid(axis="y", ls=":", alpha=0.45)

fig.suptitle("Round 22 (Law 22): Higher-Order Outage Adaptation on COIL-100 — Complementarity–Redundancy Antagonism (κ₃ = 1 − 2g₂ + g₃)",
             fontsize=12.2, fontweight="bold", y=0.955)

out_base = "$SEMCOM_WORKTREE/rounds/R22/summary/fig_R22_most_explanatory"
os.makedirs(os.path.dirname(out_base), exist_ok=True)
fig.savefig(out_base + ".pdf", bbox_inches="tight", pad_inches=0.06)
fig.savefig(out_base + ".png", dpi=300, bbox_inches="tight", pad_inches=0.06)
plt.close(fig)
print("Saved", out_base + ".pdf and .png")
