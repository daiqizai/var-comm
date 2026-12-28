#!/usr/bin/env python3
"""Render publication-grade Round 25 most explanatory 3-panel figure (collision-free)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
from pathlib import Path

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_3": "#3A8D4C",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral": "#7A8189",
    "teal": "#1F7A82",
    "amber": "#C97A16",
    "violet": "#7A3E78",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.0,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.0,
    "axes.linewidth": 1.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 9.1,
    "ytick.labelsize": 9.1,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#CCCCCC",
    "legend.framealpha": 0.92,
    "legend.fontsize": 8.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

fig = plt.figure(figsize=(17.6, 5.2), dpi=300)
gs = GridSpec(1, 3, figure=fig, width_ratios=[1.05, 1.08, 1.05], wspace=0.33,
              left=0.05, right=0.985, top=0.83, bottom=0.16)
ax_a = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[0, 1])
ax_c = fig.add_subplot(gs[0, 2])

# ------------------------------------------------------------------
# Panel (a): R25-P1 VAR-d16 S2 Trajectory vs Source-Relative Dissociation
# ------------------------------------------------------------------
subs = ["Top2-VAR", "Cosine-NN", "1Bit-Flip"]
x = np.arange(len(subs))
w = 0.25

# Exact Codex-audited T=0 means (N=64)
free_vs_car = [0.1606, 0.1599, 0.1681]
rend_vs_car = [0.0001, 0.0000, 0.0001]
gt_delta    = [0.0011, -0.0002, 0.0015]  # Full GT LPIPS (Free - Clean-AR)
gt_lo       = [-0.0015, -0.0025, -0.0016]
gt_hi       = [0.0037, 0.0021, 0.0046]

b1 = ax_a.bar(x - w, free_vs_car, width=w, color=PALETTE["red_strong"], edgecolor="#222222",
              linewidth=0.85, label=r"$B_{\mathrm{unt}}$ LPIPS: Free vs Clean-AR", zorder=3)
b2 = ax_a.bar(x, rend_vs_car, width=w, color=PALETTE["neutral"], edgecolor="#222222",
              linewidth=0.85, label=r"$B_{\mathrm{unt}}$ LPIPS: Render-Only ($f_{\mathrm{hat}}$)", zorder=3)
b3 = ax_a.bar(x + w, gt_delta, width=w, color=PALETTE["blue_main"], edgecolor="#222222",
              linewidth=0.85, label=r"Full GT LPIPS $\Delta$ (Free $-$ Clean-AR)", zorder=3)
ax_a.errorbar(x + w, gt_delta,
              yerr=[[v - lo for v, lo in zip(gt_delta, gt_lo)],
                    [hi - v for v, hi in zip(gt_delta, gt_hi)]],
              fmt="none", ecolor="#222222", elinewidth=1.1, capsize=3, zorder=4)
ax_a.axhline(0.0, color="#333333", linewidth=0.9, zorder=2)

for xi, fv in zip(x, free_vs_car):
    ax_a.text(xi - w, fv + 0.005, f"+{fv:.3f}", ha="center", va="bottom",
              fontsize=8.1, fontweight="bold", color=PALETTE["red_strong"])
for xi, gv in zip(x, gt_delta):
    ax_a.text(xi + w, max(gv, 0) + 0.009, f"{gv:+.4f}", ha="center", va="bottom",
              fontsize=7.6, fontweight="bold", color=PALETTE["blue_main"])

ax_a.set_xticks(x)
ax_a.set_xticklabels(subs, fontsize=9.2)
ax_a.set_ylim(-0.018, 0.295)
ax_a.set_ylabel("LPIPS Divergence / Delta (T=0, N=64)")
ax_a.set_title("(a) VAR-d16 S2: Trajectory vs GT Dissociation", pad=10)
ax_a.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)
ax_a.legend(loc="upper right", fontsize=7.2)
ax_a.text(0.02, 0.96,
          "Distant s7 KL: 0.0007–0.0013\n"
          "||Δf_AR||² = 175–365× ||Δf_k||²\n"
          "Render-Only: 0.0000–0.0001\n"
          "Qwen: 79.7% -> 78.1–89.1%",
          transform=ax_a.transAxes, va="top", fontsize=6.9, color="#222222",
          bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF6E5", edgecolor=PALETTE["amber"], alpha=0.95))

# ------------------------------------------------------------------
# Panel (b): R25-P1 S4/S5 432-Bit BPSK-AWGN Receiver Showdown
# ------------------------------------------------------------------
snrs = [4.02, 4.89, 5.83]
series_b = [
    ("Joint-Bayes-MMSE (0 extra b)", [0.3724, 0.3689, 0.3677], PALETTE["blue_main"], "o", "-", 2.3),
    ("Hard-Channel (uncoded)",       [0.3788, 0.3726, 0.3698], PALETTE["teal"], "s", "--", 1.8),
    ("RS(36,32) + SoftFallback",     [0.3775, 0.3739, 0.3726], PALETTE["amber"], "D", "-", 1.9),
    ("Equal-Bit CRC-4 (27×16b)",     [0.3934, 0.3888, 0.3850], PALETTE["violet"], "^", ":", 1.8),
    ("Equal-Bit RS(36,30) (hard)",   [0.4339, 0.3947, 0.3772], PALETTE["red_2"], "v", "-.", 1.9),
    ("Equal-Bit RS(36,32) (hard)",   [0.4424, 0.4125, 0.3806], PALETTE["red_strong"], "X", "-", 2.1),
]
for lbl, vals, col, mk, ls, lw in series_b:
    ax_b.plot(snrs, vals, label=lbl, color=col, marker=mk, markersize=6.0,
              linestyle=ls, linewidth=lw, zorder=4)

ax_b.annotate("Hard RS cliff:\nwhole-scale discard\n(RS ok = 12.5%)",
              xy=(4.02, 0.4424), xytext=(4.42, 0.435),
              fontsize=7.7, color=PALETTE["red_strong"], fontweight="bold",
              arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=1.1))
ax_b.annotate("MMSE beats Hard-Ch\n(+0.0021..+0.0064)\n& RS-SoftFB (+0.005)",
              xy=(4.89, 0.3689), xytext=(4.55, 0.352),
              fontsize=7.6, color=PALETTE["blue_main"], fontweight="bold",
              arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=1.1))

ax_b.set_xticks(snrs)
ax_b.set_xticklabels(["4.02 dB\n(~4.8 err)", "4.89 dB\n(~2.6 err)", "5.83 dB\n(~1.1 err)"], fontsize=8.8)
ax_b.set_xlim(3.85, 6.00)
ax_b.set_ylim(0.346, 0.456)
ax_b.set_ylabel("Full-Image LPIPS vs Clean-GT (lower is better)")
ax_b.set_title("(b) VAR-d16 S5 (432 b): Soft Prior vs Hard RS", pad=10)
ax_b.grid(True, linestyle=":", alpha=0.45, zorder=0)
ax_b.legend(loc="upper right", fontsize=7.4)

# ------------------------------------------------------------------
# Panel (c): R25-C1-S3A DINOv2 Ladder & Ordered Mechanism Attribution
# ------------------------------------------------------------------
lvls = ["L1\n(71%)", "L2\n(60%)", "L3\n(34%)", "M1\n(15%)"]
xl = np.arange(len(lvls))
k3_indep_fix  = [0.8933, 0.8434, 0.7423, 0.7480]
k3_wrong_fix  = [0.9048, 0.8461, 0.6690, 0.5776]
k3_comm_fix   = [0.8835, 0.8083, 0.5695, 0.3765]
k3_comm_sub   = [0.8765, 0.7882, 0.4830, 0.1569]
k3_favg_sub   = [0.8862, 0.8351, 0.7229, 0.6895]

ax_c.plot(xl, k3_indep_fix, marker="o", lw=2.0, color=PALETTE["blue_secondary"], label="indep_pose (fixed " + r"$\beta_1$)")
ax_c.plot(xl, k3_favg_sub,  marker="s", lw=2.0, ls="--", color=PALETTE["teal"], label="feature_avg (subset " + r"$\beta$)")
ax_c.plot(xl, k3_wrong_fix, marker="^", lw=2.0, color=PALETTE["amber"], label="wrong_pose (fixed " + r"$\beta_1$)")
ax_c.plot(xl, k3_comm_fix,  marker="D", lw=2.1, color=PALETTE["violet"], label="common_pose (fixed " + r"$\beta_1$)")
ax_c.plot(xl, k3_comm_sub,  marker="X", lw=2.2, color=PALETTE["red_strong"], label="common_pose (subset " + r"$\beta$)")
ax_c.axhline(0.224, color=PALETTE["red_strong"], linestyle=":", linewidth=1.3, zorder=1)
ax_c.text(0.05, 0.242, r"Barrier $|\kappa_3|=0.224$", fontsize=8.0, color=PALETTE["red_strong"], fontweight="bold")

# Ordered decomposition callout at M1 (x=3)
ax_c.annotate("", xy=(3.05, 0.5776), xytext=(3.05, 0.7480),
              arrowprops=dict(arrowstyle="<->", color=PALETTE["amber"], lw=1.3))
ax_c.annotate("", xy=(3.05, 0.3765), xytext=(3.05, 0.5776),
              arrowprops=dict(arrowstyle="<->", color=PALETTE["violet"], lw=1.3))
ax_c.annotate("", xy=(3.05, 0.1569), xytext=(3.05, 0.3765),
              arrowprops=dict(arrowstyle="<->", color=PALETTE["red_strong"], lw=1.3))

ax_c.text(0.03, 0.04,
          "M1 Ordered Δκ₃ (-0.591):\n"
          "• Rigid shared-phase: 28.8%\n"
          "• True 3D angle align: 34.0%\n"
          "• Subset-β recalib.: 37.2%\n"
          "(Rev. order: 95.1% RX / 4.9% cal)",
          transform=ax_c.transAxes, fontsize=7.4, color="#222222",
          bbox=dict(boxstyle="round,pad=0.28", facecolor="#EDF7F6", edgecolor=PALETTE["teal"], alpha=0.95))

ax_c.set_xticks(xl)
ax_c.set_xticklabels(lvls, fontsize=8.9)
ax_c.set_xlim(-0.2, 3.32)
ax_c.set_ylim(0.00, 1.02)
ax_c.set_ylabel(r"3rd-Order Interaction $\kappa_3$ (5-Seed, 60°)")
ax_c.set_title("(c) DINOv2 S3A: 30–70% Bridge & M1 Split", pad=10)
ax_c.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)
ax_c.legend(loc="lower left", bbox_to_anchor=(0.01, 0.35), fontsize=7.4)

fig.suptitle(
    "Round 25 Audited Synthesis: Frozen VAR-d16 Trajectory Bifurcation & Soft-Prior Reception (a–b) + DINOv2 Phase-A Factorial (c)",
    fontsize=12.4, fontweight="bold", y=0.955
)

out_dir = Path("$SEMCOM_WORKTREE/rounds/R25/summary")
out_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(out_dir / "fig_R25_most_explanatory.pdf", bbox_inches="tight", pad_inches=0.08)
fig.savefig(out_dir / "fig_R25_most_explanatory.png", dpi=300, bbox_inches="tight", pad_inches=0.08)
plt.close(fig)
print("Saved fig_R25_most_explanatory.{pdf,png}")
