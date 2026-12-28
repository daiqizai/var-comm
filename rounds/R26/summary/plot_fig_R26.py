import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# House style from figures4papers PALETTE
PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_2": "#AADCA9",
    "green_3": "#8BCF8B",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral": "#8E8E93",
    "neutral_light": "#CFCECE",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "amber": "#D97706",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 10.2,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.2,
    "axes.linewidth": 1.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "legend.fontsize": 8.6,
    "xtick.major.width": 1.3,
    "ytick.major.width": 1.3,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

fig, axes = plt.subplots(1, 3, figsize=(16.8, 6.0), gridspec_kw={"width_ratios": [1.05, 1.18, 1.15]})
plt.subplots_adjust(left=0.052, right=0.985, top=0.715, bottom=0.145, wspace=0.27)

fig.suptitle(
    "Round 26 (Audited Law 26): Nonlinear Specialist Assignment Phase Boundary & Static-Hybrid Reversal",
    fontsize=13.5, fontweight="bold", y=0.968, color="#1A1A1A",
)
fig.text(
    0.5, 0.916,
    "Independent cross-model audit upholds S2 KILL (Protocol U 0/4) & narrows wins: homogeneous gains hold at M20K/60K, while static Hybrid-ABGG proxy wins 20/24 H=16 cells",
    ha="center", va="center", fontsize=9.6, color="#4A4A4A", style="italic",
)

# ==============================================================================
# Panel (a): S2 Capacity & Protocol Phase Boundary (Audited 3-seed means + 95% CI)
# ==============================================================================
ax = axes[0]
tiers = ["20K", "60K", "180K", "540K"]
x = np.arange(len(tiers))

m_mean = np.array([2.8163, 3.5207, 1.5067, -0.6533])
m_lo   = np.array([2.0610, 2.7953, 0.7683, -1.3500])
m_hi   = np.array([3.5721, 4.2407, 2.2634,  0.0377])
m_seeds = ["3/3", "3/3", "1/3*", "0/3"]

u_mean = np.array([-2.2174, -2.6843, -3.6691, -3.9921])
u_lo   = np.array([-2.9332, -3.4495, -4.3778, -4.6767])
u_hi   = np.array([-1.4788, -1.9164, -2.9427, -3.2884])

ax.axhspan(1.5, 5.8, color="#EBF5EE", alpha=0.72, zorder=0)
ax.axhspan(-5.6, 0.0, color="#FDECEC", alpha=0.52, zorder=0)
ax.axhline(0.0, color="#333333", lw=1.2, ls="-", zorder=1)
ax.axhline(1.5, color=PALETTE["teal"], lw=1.2, ls="--", zorder=1)
ax.text(3.40, 1.66, "M gate (+1.5 pp)", ha="right", va="bottom", fontsize=8.4, color=PALETTE["teal"], fontweight="bold")

ax.errorbar(
    x - 0.06, m_mean, yerr=[m_mean - m_lo, m_hi - m_mean],
    fmt="-o", color=PALETTE["blue_main"], lw=2.2, ms=6.2, capsize=4, capthick=1.5,
    label="Protocol M (known dual-task)", zorder=4,
)
ax.errorbar(
    x + 0.06, u_mean, yerr=[u_mean - u_lo, u_hi - u_mean],
    fmt="-s", color=PALETTE["red_strong"], lw=2.2, ms=5.8, capsize=4, capthick=1.5,
    label="Protocol U (unknown 51-way OOD)", zorder=4,
)

for i in range(len(tiers)):
    ax.text(
        x[i] - 0.06, m_hi[i] + 0.14, f"{m_mean[i]:+.2f}\n({m_seeds[i]})",
        ha="center", va="bottom", fontsize=8.0, color=PALETTE["blue_main"], fontweight="bold", linespacing=1.05,
    )
    ax.text(
        x[i] + 0.06, u_lo[i] - 0.16, f"{u_mean[i]:+.2f}",
        ha="center", va="top", fontsize=8.0, color=PALETTE["red_strong"], fontweight="bold",
    )

ax.text(
    0.03, 0.44,
    "Linear-MDS Null (S1):\n0.0000 pp gap\n(err = 8.33e-17)",
    transform=ax.transAxes, fontsize=8.0, color="#333333",
    bbox=dict(boxstyle="round,pad=0.30", fc="white", ec=PALETTE["neutral_light"], lw=1.0, alpha=0.96),
)

ax.set_xticks(x)
ax.set_xticklabels(tiers)
ax.set_xlabel("Worker Compute Tier (Params/MACs matched ≤1.75%)")
ax.set_ylabel("Margin vs Strongest Gen: Δ_spec−gen − Δ_crit (pp)")
ax.set_ylim(-5.6, 5.8)
ax.set_xlim(-0.45, 3.48)
ax.set_title("(a) S2 Phase Split: Protocol M vs Protocol U", pad=42)
ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.015), ncol=1, fontsize=8.4, handlelength=2.0)
ax.grid(axis="y", ls=":", alpha=0.4)

# ==============================================================================
# Panel (b): S3 H=16 Protocol M 60K Showdown (Homogeneous vs Static Hybrid Proxy)
# ==============================================================================
ax = axes[1]
methods = [
    "Causal Bayes\n(H=16)",
    "Static Hybrid\nABGG (proxy)",
    "Strongest\nGen (split)",
    "Best Fixed\nSpecialist",
    "Shuffled\nPlacebo",
    "ParM (6ch\nparity)",
]
ch1_60k = np.array([50.36, 50.07, 47.11, 46.34, 46.52, 36.22])
ch2_60k = np.array([50.70, 50.02, 47.11, 44.93, 44.47, 37.32])

y = np.arange(len(methods))
h = 0.36

b1 = ax.barh(y - h/2, ch1_60k, height=h, color=PALETTE["blue_main"], label="CH1 Contention (2-of-4)", edgecolor="white", lw=0.6)
b2 = ax.barh(y + h/2, ch2_60k, height=h, color=PALETTE["teal"], label="CH2 Pos-Beam 3 (0.8/0.1/0.1)", edgecolor="white", lw=0.6)

ax.axhspan(1 - 0.45, 1 + 0.45, color="#FFF7ED", alpha=0.88, zorder=0)

for bars, vals, col in [(b1, ch1_60k, PALETTE["blue_main"]), (b2, ch2_60k, "#2B6E76")]:
    for bar, v in zip(bars, vals):
        ax.text(v + 0.35, bar.get_y() + bar.get_height()/2, f"{v:.2f}%", va="center", ha="left", fontsize=8.2, color=col, fontweight="bold")

# Place callout box strictly in bottom-right empty space (below y=4.4, right of 37.32% + label = 42.5)
ax.text(
    0.985, 0.025,
    "M60K H=16 Audited Gaps:\n"
    "• vs Fixed: +4.02 / +5.77 pp\n"
    "• vs Gen:   +3.25 / +3.59 pp\n"
    "• vs Shuf:  95.6% / 108% rem.\n"
    "• vs ABGG:  +0.29 / +0.68 pp",
    transform=ax.transAxes, ha="right", va="bottom", fontsize=7.9, color="#222222", linespacing=1.18,
    bbox=dict(boxstyle="round,pad=0.32", fc="white", ec=PALETTE["amber"], lw=1.1, alpha=0.97),
)

ax.set_yticks(y)
ax.set_yticklabels(methods, fontsize=9.0)
ax.invert_yaxis()
ax.set_ylim(5.85, -0.55)
ax.set_xlabel("3-Seed Mean Accuracy on CIFAR-100 DEV-EVAL (%)")
ax.set_xlim(30.0, 58.2)
ax.set_title("(b) S3 Diagnostic (M60K, H=16): Homogeneous vs Hybrid", pad=42)
ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.045), ncol=2, fontsize=8.2, columnspacing=1.0, handletextpad=0.5)
ax.grid(axis="x", ls=":", alpha=0.4)

# ==============================================================================
# Panel (c): Audited Reversal — Causal Bayes minus Static Hybrid-ABGG Proxy (20/24 losses)
# ==============================================================================
ax = axes[2]
x2 = np.arange(len(tiers))

ch2_m = np.array([0.4519, 0.6781, -0.6415, -1.9149])
ch1_m = np.array([0.0416, 0.2880, -1.0817, -2.2184])
ch3_m = np.array([-1.2359, -1.5740, -2.6879, -3.3405])
ch1_u = np.array([-2.2443, -2.8536, -3.4349, -3.6040])

ax.axhspan(-5.6, 0.0, color="#FDECEC", alpha=0.50, zorder=0)
ax.axhspan(0.0, 1.65, color="#EBF5EE", alpha=0.55, zorder=0)
ax.axhline(0.0, color="#222222", lw=1.3, ls="-", zorder=1)

ax.plot(x2, ch2_m, "-o", color=PALETTE["teal"], lw=2.2, ms=6.0, label="CH2 Pos-Beam · M")
ax.plot(x2, ch1_m, "-D", color=PALETTE["blue_main"], lw=2.2, ms=5.6, label="CH1 Contention · M")
ax.plot(x2, ch3_m, "--^", color=PALETTE["violet"], lw=1.9, ms=5.6, label="CH3 Copula · M")
ax.plot(x2, ch1_u, ":s", color=PALETTE["red_strong"], lw=2.0, ms=5.4, label="CH1 Contention · U")

ax.annotate("+0.68 pp\n(max win)", xy=(1, 0.6781), xytext=(1.22, 1.02),
            fontsize=8.1, fontweight="bold", color="#2B6E76",
            arrowprops=dict(arrowstyle="->", color="#2B6E76", lw=1.0))
ax.annotate("+0.29 pp\n(int. CI crosses 0)", xy=(1, 0.2880), xytext=(1.62, 0.24),
            fontsize=7.8, color=PALETTE["blue_main"],
            arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=0.9))

ax.text(3.06, -1.86, "-1.91", ha="left", va="center", fontsize=8.0, color="#2B6E76", fontweight="bold")
ax.text(3.06, -2.32, "-2.22", ha="left", va="center", fontsize=8.0, color=PALETTE["blue_main"], fontweight="bold")
ax.text(3.06, -3.26, "-3.34", ha="left", va="center", fontsize=8.0, color=PALETTE["violet"], fontweight="bold")
ax.text(3.06, -3.72, "-3.60", ha="left", va="center", fontsize=8.0, color=PALETTE["red_strong"], fontweight="bold")

# Place summary box strictly below -3.72 (in y ∈ [-5.5, -4.1])
ax.text(
    0.03, 0.025,
    "Static ABGG Proxy wins 20/24 H=16 cells\n"
    "• S4 Soft vs Strongest Gen: 21/24 (0/24 ≥+1 pp)\n"
    "• S5 DINOv2 packed: +4.2/+6.3 pp vs ABGG (oracle;\n"
    "  cross-object attention mechanism unidentified)",
    transform=ax.transAxes, ha="left", va="bottom", fontsize=7.6, color="#222222", linespacing=1.18,
    bbox=dict(boxstyle="round,pad=0.30", fc="white", ec=PALETTE["neutral_light"], lw=1.0, alpha=0.97),
)

ax.set_xticks(x2)
ax.set_xticklabels(tiers)
ax.set_xlabel("Worker Compute Tier")
ax.set_ylabel("Causal Bayes − Static Hybrid-ABGG Proxy (pp)")
ax.set_ylim(-5.65, 1.65)
ax.set_xlim(-0.35, 3.55)
ax.set_title("(c) Audited Ceiling: Static Hybrid Reversal (20/24)", pad=42)
ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.015), ncol=2, fontsize=8.0, columnspacing=0.9, handletextpad=0.45)
ax.grid(axis="y", ls=":", alpha=0.4)

# Footer footnote
fig.text(
    0.052, 0.022,
    "Data: CIFAR-100 DEV-EVAL (2,500 M pairs / 5,000 U images; 0/18 locked holdouts & 0/5,000 reserved images evaluated by any model). *M180K audited 1/3 seeds >+1.5 pp. All S3–S5 panels are POST_KILL_DIAGNOSTIC_ONLY.",
    fontsize=8.2, color="#555555",
)

out_dir = Path("$SEMCOM_WORKTREE/rounds/R26/summary")
out_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(out_dir / "fig_R26_most_explanatory.png", dpi=300)
fig.savefig(out_dir / "fig_R26_most_explanatory.pdf")
plt.close(fig)
print("Re-saved fig_R26_most_explanatory.{png,pdf} cleanly.")
