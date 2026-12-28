import os
os.environ.setdefault("MPLCONFIGDIR", "$SEMCOM_CACHE_DIR/mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from pathlib import Path

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_2": "#AADCA9",
    "green_dark": "#2D7A4F",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral": "#9EA3A8",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "amber": "#C97A16",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial", "sans-serif"],
    "font.size": 10.2,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.2,
    "axes.linewidth": 1.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 8.7,
    "ytick.labelsize": 9.2,
    "legend.frameon": False,
    "legend.fontsize": 8.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.25), gridspec_kw={"width_ratios": [1.22, 1.05, 0.98]})
plt.subplots_adjust(left=0.052, right=0.985, top=0.83, bottom=0.19, wspace=0.29)

# ------------------------------------------------------------------
# Panel (a): Exact Accuracy vs Prefix-Echo Rate Across Registered 2x & Exploratory 4x
# ------------------------------------------------------------------
ax = axes[0]
conds = [
    "Arm A\n(2× Hid)",
    "Arm B\n(2× Rev)",
    "Arm F\n(Crop)",
    "B_clean\n(2× Full)",
    "Clean_4x\n(4× Nbhd)",
    "Arm A_4x\n(4× Hid)",
    "Arm B_4x\n(4× Rev)",
    "Arm N\n(Intact)",
]
acc_vals    = [9.375, 8.594, 10.156, 17.969, 20.313, 12.500, 11.719, 30.469]
prefix_echo = [97.656, 96.094, 83.594, 89.063, 85.938, 89.844, 89.844, 75.000]

x = np.arange(len(conds))
w = 0.37
b_acc = ax.bar(x - w/2, acc_vals, width=w, color=PALETTE["blue_main"], edgecolor="white", linewidth=0.7, label="Exact Final-Digit Accuracy (%) ↑")
b_pre = ax.bar(x + w/2, prefix_echo, width=w, color=PALETTE["red_2"], edgecolor=PALETTE["red_strong"], linewidth=0.8, label="Predicted Digit in Prompt Prefix (%)")
b_acc[2].set_color(PALETTE["green_dark"])
b_acc[4].set_color(PALETTE["teal"])
b_acc[7].set_color(PALETTE["teal"])

ax.axhline(10.0, color="#444444", linestyle=":", linewidth=1.2, label="Random 10-Digit Chance (10%)")

for i, (av, pv) in enumerate(zip(acc_vals, prefix_echo)):
    ax.text(x[i] - w/2, av + 1.5, f"{av:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold",
            color=PALETTE["green_dark"] if i == 2 else "#111111")
    ax.text(x[i] + w/2, pv + 1.5, f"{pv:.0f}%", ha="center", va="bottom", fontsize=7.4, color=PALETTE["red_strong"])

ax.annotate("Non-prefix targets (n=106):\nonly 1/106 (0.9%) correct!",
            xy=(0 - w/2, 9.5), xytext=(0.15, 52.0),
            fontsize=7.9, fontweight="bold", color=PALETTE["red_strong"],
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF5F5", edgecolor=PALETTE["red_strong"], linewidth=0.85),
            arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=1.15))

ax.set_xticks(x)
ax.set_xticklabels(conds, fontsize=8.0)
ax.set_ylabel("Rate Across 128 Discordant PMCs (%)")
ax.set_ylim(0, 130)
ax.set_title("(a) Law 19: Prefix-Anchoring Collapse Even When Undamaged")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.00), ncol=2, fontsize=7.2, handletextpad=0.35, columnspacing=0.8, labelspacing=0.22)
ax.grid(axis="y", linestyle="--", alpha=0.28)

# ------------------------------------------------------------------
# Panel (b): Real Continuous Donor Shift (T_i, p=0.0001) vs Discrete Collapse
# ------------------------------------------------------------------
ax = axes[1]
metrics_b = [
    "Donor Log-Odds\nShift T (2×)",
    "Donor Log-Odds\nShift T (4×)",
    "Entropy Shift\n−10×ΔH (2×)",
    "Entropy Shift\n−10×ΔH (4×)",
]
# Plot Panel (b) as two clean visual groups: Donor Identity T_i (top) & Discrete Gaps vs Gates (bottom)?
# Better: clean horizontal dot+95%CI plot of ALL standardized discrete pp effects vs preregistered gates!
labels_b = [
    "2× ΔAccuracy\n(Gate ≤ −5 pp)",
    "4× ΔAccuracy\n(Gate ≤ −5 pp)",
    "2× ΔDonor Copy\n(Gate ≥ +8 pp)",
    "4× ΔDonor Copy\n(Gate ≥ +8 pp)",
    "2× ΔConf Error\n(Gate ≥ +3 pp)",
    "4× ΔConf Error\n(Gate ≥ +3 pp)",
]
est_b = [-0.781, -0.781, 0.000, 1.563, -0.781, 0.000]
lo_b  = [-2.344, -2.344, 0.000, 0.000, -2.344, 0.000]
hi_b  = [ 0.000,  0.000, 0.000, 3.906,  0.000, 0.000]
gates_b = [-5.0, -5.0, 8.0, 8.0, 3.0, 3.0]
cols_b = [PALETTE["blue_main"], PALETTE["blue_secondary"], PALETTE["amber"], PALETTE["amber"], PALETTE["violet"], PALETTE["violet"]]

y_b = np.arange(len(labels_b))
ax.axvline(0.0, color="#222222", linewidth=1.1)

# Plot gate markers as distinct red triangles/diamonds
for idx in range(len(labels_b)):
    ax.errorbar(est_b[idx], y_b[idx],
                xerr=[[est_b[idx] - lo_b[idx]], [hi_b[idx] - est_b[idx]]],
                fmt="o", markersize=6.8, color=cols_b[idx], ecolor=cols_b[idx], elinewidth=2.0, capsize=3.5, zorder=5)
    ax.scatter([gates_b[idx]], [y_b[idx]], marker="X", s=65, color=PALETTE["red_strong"], zorder=6)
    txt_x = hi_b[idx] + 0.35 if est_b[idx] >= 0 else lo_b[idx] - 0.35
    ha = "left" if est_b[idx] >= 0 else "right"
    if idx in (2, 5):
        txt_x = 0.35; ha = "left"
    ax.text(txt_x, y_b[idx], f"{est_b[idx]:+.2f} pp", va="center", ha=ha, fontsize=8.0, fontweight="bold", color=cols_b[idx])

ax.text(3.2, 0.55,
        "Continuous Arm-E Shift IS Real:\n• 2× T = +0.138 [0.10, 0.18] (p=1e-4)\n• 4× T = +0.184 [0.14, 0.24] (p=1e-4)\nYet 35.1 pp top-2 margin\nprevents discrete label flips!",
        fontsize=7.5, color="#1F2937", va="center",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F3F7FC", edgecolor=PALETTE["blue_main"], linewidth=0.85))

ax.set_yticks(y_b)
ax.set_yticklabels(labels_b, fontsize=8.2)
ax.invert_yaxis()
ax.set_xlim(-6.2, 9.6)
ax.set_xlabel("Paired Discordant Effect with 95% PMC-Bootstrap CI (pp)")
ax.set_title("(b) Significant T (+0.18) Fails to Trigger Discrete Flips")
legend_b = [
    plt.Line2D([0], [0], marker="o", color=PALETTE["blue_main"], lw=2, markersize=6, label="Observed (95% CI)"),
    plt.Line2D([0], [0], marker="X", color="w", markerfacecolor=PALETTE["red_strong"], markersize=8, label="Preregistered Gate"),
]
ax.legend(handles=legend_b, loc="lower right", fontsize=7.6)
ax.grid(axis="x", linestyle="--", alpha=0.28)

# ------------------------------------------------------------------
# Panel (c): S6 Receiver Bypass — Compute Cost vs True-Label NLL & Accuracy
# ------------------------------------------------------------------
ax = axes[2]
# Compare Arm F (Target-Only Crop), Arm A, Arm B, mit_self, mit_oracle on GPU-seconds (192 tables) vs True-Label NLL
pts_c = [
    ("Arm F\n(Target Crop)", 2.384, 2.5358, 10.16, PALETTE["green_dark"], "D", (4.0, 2.55)),
    ("Arm A\n(Neighbor Hid)", 7.622, 2.9569, 9.38, PALETTE["blue_secondary"], "s", (6.5, 2.83)),
    ("Arm B\n(Neighbor Rev)", 7.622, 2.9829, 8.59, PALETTE["red_strong"], "o", (8.8, 3.03)),
    ("VLM Mitigated\n(A+B+N, 7.3× cost)", 17.512, 2.9403, 8.59, PALETTE["violet"], "^", (9.2, 2.71)),
]
for name, gx, nll_y, acc_pct, col, mk, xy_t in pts_c:
    ax.scatter([gx], [nll_y], s=85, color=col, marker=mk, edgecolor="#111111", linewidth=0.9, zorder=6)
    ax.annotate(f"{name}\nAcc={acc_pct:.2f}%, NLL={nll_y:.2f}",
                xy=(gx, nll_y), xytext=xy_t, fontsize=7.6, fontweight="bold", color=col,
                bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor=col, linewidth=0.75, alpha=0.92),
                arrowprops=dict(arrowstyle="->", color=col, lw=1.1))

ax.annotate("S6 Bypass: 7.3× faster,\n−0.405 NLL, +1.56 pp Acc,\n0% confident errors",
            xy=(2.5, 2.51), xytext=(3.8, 2.37),
            fontsize=7.6, fontweight="bold", color=PALETTE["green_dark"],
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#F4FBF5", edgecolor=PALETTE["green_dark"], linewidth=0.85))

ax.set_xlim(0.5, 19.8)
ax.set_ylim(2.30, 3.12)
ax.set_xlabel("Measured Receiver GPU Time for 192 Tables (s) ↓")
ax.set_ylabel("Discordant True-Label NLL (nats) ↓")
ax.set_title("(c) S6 Receiver Bypass: Target Crop Dominates 3-Pass VLM")
ax.grid(True, linestyle="--", alpha=0.28)

fig.suptitle(
    "Round 19 (R19-P1 · Qwen2-VL-2B on 192 PMC PubTabNet Tables): Real Donor Log-Odds Shift (+0.18, p=1e-4) "
    "Cannot Overcome 97.7% Prefix-Anchoring Collapse or 7.3× Cheaper Target-Crop Bypass",
    fontsize=11.4, fontweight="bold", y=0.965, color="#111111"
)

out_dir = Path("$SEMCOM_WORKTREE/rounds/R19/summary")
out_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(out_dir / "fig_R19_most_explanatory.pdf", dpi=300, bbox_inches="tight", pad_inches=0.08)
fig.savefig(out_dir / "fig_R19_most_explanatory.png", dpi=300, bbox_inches="tight", pad_inches=0.08)
plt.close(fig)
print("Saved fig_R19_most_explanatory.{pdf,png}")
