#!/usr/bin/env python3
"""Render publication-grade Round 24 most explanatory 3-panel figure (collision-free)."""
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
    "neutral": "#8E9399",
    "teal": "#1F7A82",
    "amber": "#C97A16",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.2,
    "axes.titlesize": 11.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.2,
    "axes.linewidth": 1.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 9.3,
    "ytick.labelsize": 9.3,
    "legend.frameon": False,
    "legend.fontsize": 8.4,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

fig = plt.figure(figsize=(17.6, 5.2), dpi=300)
gs = GridSpec(1, 3, figure=fig, width_ratios=[1.08, 1.06, 1.04], wspace=0.48,
              left=0.05, right=0.955, top=0.83, bottom=0.16)
ax_a = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[0, 1])
ax_c = fig.add_subplot(gs[0, 2])

# ------------------------------------------------------------------
# Panel (a): R24-C1 DINOv2-wReg-B M1 Receiver-Architecture Split
# ------------------------------------------------------------------
receivers = ["Log-Pool", "Feature-Avg", "Late-Prob", "Common-Pose"]
x = np.arange(len(receivers))
k3_vals = [0.7480, 0.6895, 0.6749, 0.1569]
k3_lo = [0.6504, 0.6577, 0.5425, -0.0643]
k3_hi = [0.8040, 0.7181, 0.7470, 0.2982]
yerr_lo = [v - lo for v, lo in zip(k3_vals, k3_lo)]
yerr_hi = [hi - v for v, hi in zip(k3_vals, k3_hi)]
v_aaa = [0.7784, 0.8109, 0.8200, 1.0183]
pass_lbl = ["5/5 pass", "5/5 pass", "5/5 pass", "0/5 pass"]
bar_cols = [PALETTE["blue_secondary"], PALETTE["blue_main"], PALETTE["teal"], PALETTE["red_strong"]]

ax_a.bar(x, k3_vals, width=0.50, color=bar_cols, edgecolor="#222222", linewidth=0.9, zorder=3)
ax_a.errorbar(
    x, k3_vals, yerr=[yerr_lo, yerr_hi], fmt="none",
    ecolor="#222222", elinewidth=1.2, capsize=4, zorder=4
)
l_bar = ax_a.axhline(0.224, color=PALETTE["red_strong"], linestyle="--", linewidth=1.35,
                     label=r"Barrier $|\kappa_3| = 0.224$", zorder=2)
ax_a.axhline(0.0, color="#666666", linestyle=":", linewidth=0.9, zorder=1)

for xi, v, hi, lbl in zip(x, k3_vals, k3_hi, pass_lbl):
    txt_y = max(hi, v) + 0.045
    col = PALETTE["red_strong"] if "0/5" in lbl else PALETTE["blue_main"]
    ax_a.text(xi, txt_y, f"{v:+.2f}\n({lbl})", ha="center", va="bottom",
              fontsize=8.4, fontweight="bold", color=col, linespacing=1.08)

ax_a2 = ax_a.twinx()
ax_a2.spines["top"].set_visible(False)
ax_a2.spines["right"].set_visible(True)
ax_a2.spines["right"].set_color(PALETTE["amber"])
l_vaaa, = ax_a2.plot(x, v_aaa, color=PALETTE["amber"], marker="D", markersize=6.4,
                     markeredgecolor="#222222", markeredgewidth=0.7,
                     linewidth=2.1, linestyle="-", zorder=6, label=r"$V_{\mathrm{AAA}}$ (60°)")
ax_a2.set_ylabel(r"Normalized $V_{\mathrm{AAA}}$ (60°)", color=PALETTE["amber"], fontsize=9.8, labelpad=6)
ax_a2.tick_params(axis="y", colors=PALETTE["amber"], labelsize=9.0)
ax_a2.set_ylim(0.45, 1.15)
ax_a2.set_yticks([0.5, 0.7, 0.9, 1.1])

ax_a.set_xticks(x)
ax_a.set_xticklabels(receivers, fontsize=9.1)
ax_a.set_ylim(-0.18, 1.12)
ax_a.set_ylabel(r"3rd-Order Interaction $\kappa_3$ (5-Seed, 95% CI)")
ax_a.set_title("(a) DINOv2-wReg-B M1: Receiver Split", pad=10)
ax_a.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)

# Combined legend cleanly in upper right above Common-Pose
ax_a.legend([l_bar, l_vaaa], [r"Barrier $|\kappa_3|=0.224$", r"$V_{\mathrm{AAA}}$ (60°)"],
            loc="upper right", fontsize=8.1, frameon=True, facecolor="white",
            edgecolor="#CCCCCC", framealpha=0.92)
ax_a.text(0.03, 0.03, "Common-Pose: 80.5% angular share\n(stronger fusion kills 3rd-order gain)",
          transform=ax_a.transAxes, fontsize=7.9, color="#222222",
          bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFF6E5", edgecolor=PALETTE["amber"], alpha=0.95))

# ------------------------------------------------------------------
# Panel (b): R24-C1 Exact Protocol-Cost & Bypass Comparison (DINOv2 M1)
# ------------------------------------------------------------------
methods = [
    "Sensor-Shared\nRS(3,2) Sys.",
    "H=16 Causal\nFull - Six",
    "1/3-Rate Shared\nRS(3,1) 2-bit",
    "1/3-Rate Shared\nRS(3,1) INT8",
    "+1-Blk Interl.\n(0-lat gain)",
]
y_pos = np.arange(len(methods))
h = 0.35
vals_fa = [-0.0880, 0.00268, 0.0470, 0.0591, 0.1148]
vals_cp = [-0.1292, 0.00055, 0.1499, 0.1645, 0.0983]

ax_b.barh(y_pos + h/2, vals_fa, height=h, color=PALETTE["blue_main"],
          edgecolor="#222222", linewidth=0.8, label="Feature-Avg (Law 22 PASS)", zorder=3)
ax_b.barh(y_pos - h/2, vals_cp, height=h, color=PALETTE["red_2"],
          edgecolor="#222222", linewidth=0.8, label="Common-Pose (Barrier FAIL)", zorder=3)
ax_b.axvline(0.0, color="#222222", linewidth=1.1, zorder=4)

for yi, vf, vc in zip(y_pos, vals_fa, vals_cp):
    fmt_f = f"{vf:+.3f}" if abs(vf) >= 0.01 else f"{vf:+.4f}"
    fmt_c = f"{vc:+.3f}" if abs(vc) >= 0.01 else f"{vc:+.4f}"
    ax_b.text(vf + (0.005 if vf >= 0 else -0.005), yi + h/2, fmt_f,
              va="center", ha=("left" if vf >= 0 else "right"),
              fontsize=8.0, color=PALETTE["blue_main"], fontweight="bold")
    ax_b.text(vc + (0.005 if vc >= 0 else -0.005), yi - h/2, fmt_c,
              va="center", ha=("left" if vc >= 0 else "right"),
              fontsize=8.0, color=PALETTE["red_strong"], fontweight="bold")

ax_b.set_yticks(y_pos)
ax_b.set_yticklabels(methods, fontsize=8.6)
ax_b.set_xlim(-0.195, 0.245)
ax_b.set_xlabel(r"Normalized Utility Delta vs Uncoded AAA ($\Delta\tilde{U}$)")
ax_b.set_title("(b) Law 22 Protocol Phase Boundary (M1)", pad=10)
ax_b.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)
ax_b.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white",
            edgecolor="#CCCCCC", framealpha=0.92)

# ------------------------------------------------------------------
# Panel (c): R24-C2 3D Warframe Failure Decomposition & IoU Inversion
# ------------------------------------------------------------------
sels = ["H1\n(114.8 blk)", "H0\n(167.8 blk)", "H_greedy\n(153.2 blk)"]
xc = np.arange(len(sels))
ep_fail = np.array([443, 327, 259]) / 24.0
other_fail = np.array([9, 7, 7]) / 24.0
occ_iou = [0.4129, 0.4634, 0.4464]
nav_pct = [81.17, 86.08, 88.92]

w = 0.50
p1 = ax_c.bar(xc, ep_fail, width=w, color=PALETTE["red_strong"], edgecolor="#222222",
              linewidth=0.9, label="Endpoint unavailable (%)", zorder=3)
p2 = ax_c.bar(xc, other_fail, bottom=ep_fail, width=w, color=PALETTE["neutral"], edgecolor="#222222",
              linewidth=0.9, label="Disconn. + stretch (<=0.4%)", zorder=3)

# Place crisp white text INSIDE the solid red bars so the upper area is 100% open!
for xi, ep, ot, nv in zip(xc, ep_fail, other_fail, nav_pct):
    ax_c.text(xi, ep * 0.50, f"Fail {ep+ot:.1f}%\nNav {nv:.1f}%",
              ha="center", va="center", fontsize=7.9, fontweight="bold",
              color="white", linespacing=1.18, zorder=5)

ax_c2 = ax_c.twinx()
ax_c2.spines["top"].set_visible(False)
ax_c2.spines["right"].set_visible(True)
ax_c2.spines["right"].set_color(PALETTE["teal"])
l_iou, = ax_c2.plot(xc, occ_iou, color=PALETTE["teal"], marker="s", markersize=6.6,
                    markeredgecolor="#222222", markeredgewidth=0.7,
                    linewidth=2.1, linestyle="-", zorder=6, label="Occupancy IoU")
for xi, iou in zip(xc, occ_iou):
    ax_c2.text(xi, iou + 0.011, f"IoU {iou:.3f}", ha="center", va="bottom",
               fontsize=8.1, color=PALETTE["teal"], fontweight="bold")
ax_c2.set_ylabel("Voxel Occupancy IoU", color=PALETTE["teal"], fontsize=9.8, labelpad=6)
ax_c2.tick_params(axis="y", colors=PALETTE["teal"], labelsize=9.0)
ax_c2.set_ylim(0.14, 0.58)
ax_c2.set_yticks([0.20, 0.30, 0.40, 0.50])

ax_c.set_xticks(xc)
ax_c.set_xticklabels(sels, fontsize=9.0)
ax_c.set_ylim(0, 31.5)
ax_c.set_yticks([0, 5, 10, 15, 20, 25, 30])
ax_c.set_ylabel("3D A* Failure Rate (%) over 2,400 Queries")
ax_c.set_title("(c) Warframe 3D (B_mid): Failure Audit", pad=10)
ax_c.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)

ax_c.legend([p1, p2, l_iou],
            ["Endpoint unavail. (%)", "Disconn.+stretch (<=0.4%)", "Occupancy IoU"],
            loc="upper left", fontsize=7.8, frameon=True, facecolor="white",
            edgecolor="#CCCCCC", framealpha=0.92)
ax_c.text(0.98, 0.96, "100% (68/68) of Greedy\ngain over H0 = endpoint\npreservation (0 disconn.)",
          transform=ax_c.transAxes, ha="right", va="top", fontsize=7.8, color="#222222",
          bbox=dict(boxstyle="round,pad=0.28", facecolor="#EDF7F6", edgecolor=PALETTE["teal"], alpha=0.95))

fig.suptitle(
    "Round 24 Audited Synthesis: DINOv2 Law 22 Receiver Split & Protocol Boundary (a–b) vs 3D Warframe Endpoint-Preservation Audit (c)",
    fontsize=12.6, fontweight="bold", y=0.955
)

out_dir = Path("$SEMCOM_WORKTREE/rounds/R24/summary")
out_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(out_dir / "fig_R24_most_explanatory.pdf", bbox_inches="tight", pad_inches=0.10)
fig.savefig(out_dir / "fig_R24_most_explanatory.png", dpi=300, bbox_inches="tight", pad_inches=0.10)
plt.close(fig)
print("Re-saved polished fig_R24_most_explanatory.{pdf,png}")
