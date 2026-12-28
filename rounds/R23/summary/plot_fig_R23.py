#!/usr/bin/env python3
"""Render fig_R23_most_explanatory.{pdf,png} (figures4papers publication style)."""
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
    "axes.titlesize": 10.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.8,
    "axes.linewidth": 1.35,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 8.9,
    "ytick.labelsize": 8.9,
    "legend.frameon": False,
    "legend.fontsize": 7.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.15), gridspec_kw={"width_ratios": [1.14, 1.00, 1.05]})
fig.subplots_adjust(left=0.050, right=0.985, top=0.83, bottom=0.17, wspace=0.33)

# -------------------------------------------------------------------------
# Panel (a): Positive-Correlation Feasibility Phase Diagram (d0 vs d1 in pp)
#            Exact audited numbers from R23_independent_audit.md Sec. 2, 6, 12
# -------------------------------------------------------------------------
ax = axes[0]
d0_grid = np.linspace(0.0, 29.0, 300)
# Required feasible wedge: d0 > d1 > 0 AND 0.10*d0 - 0.20*d1 >= 0.5 pp => d1 <= 0.5*d0 - 2.5
d1_feas = np.maximum(0.0, 0.5 * d0_grid - 2.5)
d1_zero = 0.5 * d0_grid

ax.fill_between(d0_grid, 0.0, d1_feas, where=(d0_grid >= 5.0),
                color=PALETTE["green_3"], alpha=0.18, label="Feasible ≥0.5 pp Reversal (0.10d₀−0.20d₁≥0.5)")
ax.plot(d0_grid, d1_feas, "-", color=PALETTE["green_3"], lw=1.7)
ax.plot(d0_grid, d1_zero, "--", color=PALETTE["amber"], lw=1.4, label="Sign-Reversal Limit (d₁ = 0.5 d₀)")
ax.plot(d0_grid, d0_grid, ":", color="#555555", lw=1.2, label="Redundancy/Synergy Line (d₁ = d₀)")

# Discovery -> Dev shift for frozen order (hand -> ankle -> chest)
ax.scatter([13.050], [4.467], s=95, marker="D", color=PALETTE["teal"], edgecolor="#222222", lw=0.9, zorder=6, label="Disc. LOSO (H/A/C: d₁/d₀=0.34)")
ax.scatter([6.657], [8.240], s=110, marker="X", color=PALETTE["red_strong"], edgecolor="#222222", lw=0.9, zorder=7, label="Dev Eval (H/A/C: d₁/d₀=1.24)")
ax.annotate("", xy=(6.85, 8.05), xytext=(12.75, 4.65),
            arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=2.0, ls="-"))
ax.annotate("Cross-subject flip\nto synergy (Δ>0 ∀q)", xy=(6.55, 8.24), xytext=(3.8, 10.6),
            ha="center", va="center", fontsize=7.6, fontweight="bold", color=PALETTE["red_strong"],
            arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=1.1))

# 8-fold full LOSO ordered pairs across MLP, LogReg, RF (0/18 qualify!)
loso_d0 = [9.836, 3.258, 13.094, 9.345]
loso_d1 = [3.969, 0.326, 4.296, 4.799]
ax.scatter(loso_d0, loso_d1, s=52, marker="o", color=PALETTE["blue_main"], edgecolor="#222222", lw=0.75, zorder=5,
           label="8-Fold LOSO Ordered (0/18 pass)")
ax.annotate("Closest: MLP C/A/H\n(+0.45 pp < 0.50)", xy=(13.094, 4.296), xytext=(20.6, 2.8),
            ha="center", va="center", fontsize=7.6, color=PALETTE["blue_main"], fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=1.1))

# Individual eligible dev subjects (106, 107, 108 in quadrant; 105 off-left at d0=-23.6)
ax.scatter([11.448, 27.137, 11.655], [10.612, 10.909, 7.607], s=42, marker="^",
           color=PALETTE["violet"], alpha=0.85, edgecolor="#222222", lw=0.6, zorder=5, label="Dev Subj 106/107/108 (105: d₀=−23.6)")
ax.text(27.0, 12.1, "S107", fontsize=7.6, color=PALETTE["violet"], ha="center", fontweight="bold")
ax.text(12.2, 10.7, "S106", fontsize=7.4, color=PALETTE["violet"], ha="left", fontweight="bold")
ax.text(12.3, 7.4, "S108", fontsize=7.4, color=PALETTE["violet"], ha="left", fontweight="bold")

ax.set_xlim(0.0, 29.0)
ax.set_ylim(-0.5, 20.5)
ax.set_xlabel("Standalone Advantage d₀ = U(A) − U(B) (pp)")
ax.set_ylabel("Conditional Advantage d₁ = U(A,C) − U(B,C) (pp)")
ax.set_title("(a) 0/18 Full-LOSO Pairs Clear Positive-Corr Boundary")
ax.legend(loc="upper left", fontsize=7.25)
ax.grid(True, ls=":", alpha=0.45)

# -------------------------------------------------------------------------
# Panel (b): Subject Heterogeneity — Why Redundancy Flips Across Humans
#            Exact audited per-subject d0 & d1 (universal_MLP, H/A/C, Sec. 5 & 7.4)
# -------------------------------------------------------------------------
ax = axes[1]
subjs = ["S101\n(Disc)", "S102\n(Disc)", "S103\n(Disc)", "S104\n(Disc)", "S105\n(Dev)", "S106\n(Dev)", "S107\n(Dev)", "S108\n(Dev)"]
xs = np.arange(len(subjs))
w = 0.36

d0_s = [9.63, 18.66, 3.09, 20.82, -23.61, 11.45, 27.14, 11.66]
d1_s = [-1.08, 3.31, -0.85, 16.49, 3.83, 10.61, 10.91, 7.61]

ax.axhline(0.0, color="#222222", lw=0.95)
ax.axvline(3.5, color="#666666", ls="--", lw=1.2)
ax.text(1.5, 28.5, "Discovery (101–104)", ha="center", va="top", fontsize=8.0, color="#444444", fontweight="bold")
ax.text(5.5, 28.5, "Dev Eval (105–108)", ha="center", va="top", fontsize=8.0, color="#444444", fontweight="bold")

ax.bar(xs - w/2, d0_s, width=w, color=PALETTE["blue_main"], alpha=0.9, edgecolor="#222222", lw=0.7, label="Standalone d₀")
ax.bar(xs + w/2, d1_s, width=w, color=PALETTE["amber"], alpha=0.9, edgecolor="#222222", lw=0.7, label="Conditional d₁")

ax.annotate("S105: Chest rescues\nHand (Lying 0→44/47)", xy=(4 - w/2, -23.2), xytext=(1.65, -14.5),
            ha="center", va="center", fontsize=7.5, fontweight="bold", color=PALETTE["red_strong"],
            arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=1.15))
ax.annotate("Only 1/4\ncrossover", xy=(6, 27.14), xytext=(6.70, 21.5),
            ha="center", va="center", fontsize=7.4, fontweight="bold", color=PALETTE["teal"],
            arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=1.0))

ax.set_xticks(xs)
ax.set_xticklabels(subjs, fontsize=8.0)
ax.set_ylim(-28.0, 31.0)
ax.set_ylabel("Hand vs Ankle Balanced-Acc Advantage (pp)")
ax.set_title("(b) Human Sensor Shift Flips Redundancy to Synergy")
ax.legend(loc="lower right", fontsize=7.5, bbox_to_anchor=(1.00, 0.02))
ax.grid(axis="y", ls=":", alpha=0.45)

# -------------------------------------------------------------------------
# Panel (c): Causal Routing Harm vs Lethal Static & Redundancy Controls (W=64)
#            Exact audited values from R23_independent_audit.md Sec. 8.3 & 9.2
# -------------------------------------------------------------------------
ax = axes[2]
policies = [
    "Weaker Fixed\n(B-A-C)",
    "Causal W=64\n(Disc Util)",
    "Marginal / AB\nOracle (A-B-C)",
    "Dup9 Aware\n(A-C-C in Y+)",
    "Whole27 Static\n(A-C-B)",
]
vals = [66.110, 66.612, 66.926, 67.246, 67.701]
colors = [PALETTE["neutral"], PALETTE["red_strong"], PALETTE["blue_main"], PALETTE["teal"], PALETTE["green_3"]]
yp = np.arange(len(policies))

bars = ax.barh(yp, vals, height=0.58, color=colors, alpha=0.90, edgecolor="#222222", lw=0.8)
ax.axvline(66.926, color=PALETTE["blue_main"], ls="--", lw=1.15, alpha=0.8)

deltas = ["−0.816 pp", "−0.314 pp", "0.000 (ref)", "+0.320 pp", "+0.776 pp"]
for i, (v, dl) in enumerate(zip(vals, deltas)):
    ax.text(v + 0.04, yp[i], f"{v:.2f}% ({dl})", va="center", ha="left",
            fontsize=7.8, fontweight="bold", color=colors[i] if i != 0 else "#444444")

ax.text(0.98, 0.03,
        "Paired 100-Trace Causal Harm:\n"
        "• W=16: −0.326 | W=64: −0.315 | W=128: −0.310 pp\n"
        "• All 4 LOESO folds: −0.31 to −0.58 pp\n"
        "• Half-split AB-AB-CC collapses: 53.55%",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7.25,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F8F9FA", edgecolor="#CCCCCC", lw=0.9))

ax.set_yticks(yp)
ax.set_yticklabels(policies, fontsize=8.3)
ax.set_ylim(-1.45, 4.55)
ax.set_xlim(65.5, 69.4)
ax.set_xlabel("Exact Expected Balanced Accuracy on Dev Eval (%)")
ax.set_title("(c) Mismatched Utilities Cause −0.31 pp Causal Harm")
ax.grid(axis="x", ls=":", alpha=0.45)

fig.suptitle("Round 23 (Law 23): PAMAP2 Weaker-Expert Routing — Nonnegative-Correlation Boundary Fails Cross-Subject (0/18 Full-LOSO)",
             fontsize=12.1, fontweight="bold", y=0.955)

out_base = "$SEMCOM_WORKTREE/rounds/R23/summary/fig_R23_most_explanatory"
os.makedirs(os.path.dirname(out_base), exist_ok=True)
fig.savefig(out_base + ".pdf", bbox_inches="tight", pad_inches=0.06)
fig.savefig(out_base + ".png", dpi=300, bbox_inches="tight", pad_inches=0.06)
plt.close(fig)
print("Saved", out_base + ".pdf and .png")
