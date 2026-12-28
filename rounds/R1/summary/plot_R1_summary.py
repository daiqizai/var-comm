#!/usr/bin/env python3
"""Generate Round 1 Most Explanatory 4-Panel Synthesis Figure (figures4papers style)."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WT = "$SEMCOM_WORKTREE"
OUT_BASE = os.path.join(WT, "rounds/R1/summary/fig_R1_most_explanatory")

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_3": "#2E8B57",
    "red_strong": "#B64342",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "neutral": "#6E6E6E",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 10.2,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.2,
    "axes.linewidth": 1.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "legend.fontsize": 8.4,
    "xtick.major.width": 1.2,
    "ytick.major.width": 1.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8), dpi=300)
fig.subplots_adjust(hspace=0.38, wspace=0.28, top=0.90, bottom=0.09, left=0.065, right=0.94)
fig.suptitle(
    "Round 1 Audited Mechanism Falsification & Boundary Map (0/4 Passed Gates; 2.95 GPU-min Total)",
    fontsize=13.2, fontweight="bold", y=0.965
)

# ---------------------------------------------------------
# Panel (a): R1-P4 Semantic Co-Survival vs Equal-Rate MDS
# ---------------------------------------------------------
ax = axes[0, 0]
df_p4 = pd.read_csv(os.path.join(WT, "experiments/R1-P4_cosurvival/per_doc_results.csv"))
sub4 = df_p4[(df_p4["benchmark"] == "FUNSD-layout") & (df_p4["orientation"] == "Horizontal")]
doc_means = sub4.groupby(["method", "rate", "doc"])["recovery"].mean().reset_index()

plot_specs = [
    ("MDS-(4,2)-HalfRate", "MDS-(4,2) Half-Rate (Lethal Baseline)", PALETTE["red_strong"], "s", "-", 2.3),
    ("Diagonal-Duplication", "Diagonal Duplication", PALETTE["teal"], "^", "--", 1.8),
    ("CoSurvival-Adaptive", "CoSurvival-Adaptive (Proposed)", PALETTE["blue_main"], "o", "-", 2.3),
    ("Fixed-Best-Dev", "Fixed-Best-Dev / Shuffled-q", PALETTE["neutral"], "d", ":", 1.8),
]
rates = sorted(doc_means["rate"].unique())
for m, lbl, col, mk, ls, lw in plot_specs:
    d = doc_means[doc_means["method"] == m].groupby("rate")["recovery"]
    ys = np.array([d.get_group(x).mean() * 100.0 for x in rates])
    ci = np.array([d.get_group(x).std(ddof=1) / np.sqrt(len(d.get_group(x))) * 100.0 * 1.96 for x in rates])
    ax.plot(rates, ys, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=5.5)
    ax.fill_between(rates, ys - ci, ys + ci, color=col, alpha=0.11)

ax.set_title("(a) R1-P4 (L2): Equal-Rate MDS Beats Co-Survival (FUNSD+Layout)")
ax.set_xlabel("Per-Packet Bit Budget R (Total TX = 4R, RX = 2R bits)")
ax.set_ylabel("Pairwise Recovery Accuracy (%)")
ax.set_xticks(rates)
ax.set_ylim(51, 80)
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.annotate("MDS +12.91 pp\n(73.7% vs 60.8%)", xy=(64, 73.71), xytext=(42, 66.2),
            arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=1.3),
            fontsize=8.8, fontweight="bold", color=PALETTE["red_strong"])
ax.legend(loc="upper left")

# ---------------------------------------------------------
# Panel (b): R1-P1 Realism Collapse Ladder + Equal-Variance Law
# ---------------------------------------------------------
ax = axes[0, 1]
ladder_labels = ["Global\nMarginal", "Coarse\nContext", "Fine\nContext", "Joint\nContext", "Soft Noise\n(V=0.1068)", "Erasure\n(V=0.1068)"]
r8_gains = [9.72, 16.19, 10.74, 0.18]
r16_gains = [8.23, 17.72, 13.06, 1.30]

x_real = np.arange(4)
w = 0.34
b1 = ax.bar(x_real - w/2, r8_gains, width=w, label="CORD+FUNSD (R=8 bits)", color=PALETTE["blue_secondary"], edgecolor="white")
b2 = ax.bar(x_real + w/2, r16_gains, width=w, label="CORD+FUNSD (R=16 bits)", color=PALETTE["blue_main"], edgecolor="white")

ax.axvline(3.65, color="#888888", linestyle="--", linewidth=1.2)
x_th = np.array([4.35, 5.20])
ax.bar(x_th[0], 47.37, width=0.52, color=PALETTE["green_3"], label="Exact Law: Soft Noise (d=0.9)")
ax.bar(x_th[1], 0.35, width=0.52, color=PALETTE["red_strong"], label="Exact Law: Erasure (0.00%)")

ax.axhline(20.0, color=PALETTE["green_3"], linestyle=":", linewidth=1.3, label="Survival Gate (20%)")
ax.axhline(5.0, color=PALETTE["red_strong"], linestyle="-.", linewidth=1.1, alpha=0.8, label="Collapse Threshold (5%)")

for bar, val in zip(list(b1) + list(b2), r8_gains + r16_gains):
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.8, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.6)
ax.text(x_th[0], 48.2, "47.4%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=PALETTE["green_3"])
ax.text(x_th[1], 1.2, "0.0%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=PALETTE["red_strong"])

ax.set_xticks(list(x_real) + list(x_th))
ax.set_xticklabels(ladder_labels, fontsize=8.5)
ax.set_ylabel("Factual Error Reduction vs Posterior Sampling (%)")
ax.set_title("(b) R1-P1 (L1): Context Collapse & Equal-Variance Erasure Law")
ax.set_ylim(0, 62)
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.text(5.12, 26.5, "Identical V=0.1068\nG = (A−V)/(H−V)", ha="center", fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F4F8F4", edgecolor=PALETTE["green_3"], lw=0.9))
ax.legend(loc="upper left", fontsize=7.6)

# ---------------------------------------------------------
# Panel (c): R1-P6 Active Verification vs Equal-Bit Forward FEC
# ---------------------------------------------------------
ax = axes[1, 0]
df_p6 = pd.read_csv(os.path.join(WT, "experiments/R1-P6_active_verif/per_receipt_results.csv"))
sub6 = df_p6[(df_p6["model"] == "soft") & (df_p6["arm"] == "real")]
g6 = sub6.groupby("e")
es = sorted(g6.groups.keys())

for col_name, lbl, color, mk, ls, lw in [
    ("No-Verification", "No Verification (0 extra bits)", PALETTE["neutral"], None, ":", 1.6),
    ("Shuffled-Channel-e", "Shuffled Channel e", PALETTE["violet"], "^", "--", 1.5),
    ("Fixed-Channel-Indep-VoI", "Fixed Channel-Indep VoI (e=0 query)", PALETTE["teal"], "s", "--", 2.1),
    ("Channel-Aware-VoI", "Channel-Aware VoI (Proposed)", PALETTE["blue_main"], "o", "-", 2.2),
    ("Equal-Bit-Forward-FEC", "Equal-Bit Forward FEC (Lethal Baseline)", PALETTE["red_strong"], "D", "-", 2.3),
]:
    ys = [g6.get_group(e)[col_name].mean() for e in es]
    ax.plot(es, ys, label=lbl, color=color, marker=mk, linestyle=ls, linewidth=lw, markersize=4.8)

ax.set_title("(c) R1-P6 (L2): Forward FEC Beats Active Query on CORD-v2 (n=97)")
ax.set_xlabel("Refinement-Channel BSC Crossover Error e")
ax.set_ylabel("Expected Residual Field Errors / Receipt (↓)")
ax.set_xlim(-0.008, 0.308)
ax.set_ylim(0.10, 0.69)
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.annotate("Aware vs Fixed:\n0.248% gain (4/97 tied)\n+5.35% counterfactual harm", xy=(0.16, 0.504), xytext=(0.115, 0.31),
            arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=1.2),
            fontsize=8.2, color=PALETTE["blue_main"], fontweight="bold")
ax.annotate("Forward FEC wins\nat EVERY e", xy=(0.05, 0.309), xytext=(0.055, 0.165),
            arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=1.3),
            fontsize=8.5, color=PALETTE["red_strong"], fontweight="bold")
ax.legend(loc="lower right", fontsize=7.8)

# ---------------------------------------------------------
# Panel (d): R1-P3 Scoring-Rule Inversion (0-1 Accuracy vs Log-Loss)
# ---------------------------------------------------------
ax = axes[1, 1]
prior_bins = np.arange(5)
bin_labels = ["0\n(Neutral)", "Q1", "Q2", "Q3", "Q4\n(Strong)"]
mlp_acc_high = [0.0, 9.17, 15.00, 3.33, 3.33]
mlp_acc_mid = [0.0, 2.92, 10.42, -0.42, -1.25]
sd_acc_high = [0.0, -2.08, -1.25, -3.33, 0.0]
mlp_ll_high = [0.0, 0.131, 0.230, 0.263, 0.424]

ax.axhline(0.0, color="#666666", linestyle=":", linewidth=1.0)
l1, = ax.plot(prior_bins, mlp_acc_high, color=PALETTE["blue_main"], marker="o", linewidth=2.3, label="MLP 0–1 Acc Gain (High SNR, pp)")
l2, = ax.plot(prior_bins, mlp_acc_mid, color=PALETTE["blue_secondary"], marker="s", linestyle="--", linewidth=1.8, label="MLP 0–1 Acc Gain (Mid SNR, pp)")
l3, = ax.plot(prior_bins, sd_acc_high, color=PALETTE["neutral"], marker="x", linestyle=":", linewidth=1.8, label="Frozen SD1.5 ELBO (High SNR, pp)")
ax.set_ylabel("Sender Benefit: Send A over B (0–1 Acc, pp)", color=PALETTE["blue_main"])
ax.tick_params(axis="y", labelcolor=PALETTE["blue_main"])
ax.set_ylim(-6.5, 22)
ax.set_xticks(prior_bins)
ax.set_xticklabels(bin_labels)
ax.set_xlabel("Receiver Conflicting-Prior Strength Quartile")
ax.grid(axis="y", linestyle="--", alpha=0.30)

ax2 = ax.twinx()
ax2.spines["top"].set_visible(False)
l4, = ax2.plot(prior_bins, mlp_ll_high, color=PALETTE["red_strong"], marker="D", linewidth=2.3, label="MLP Log-Loss Reduction (High SNR, nats)")
ax2.set_ylabel("Log-Loss Reduction (nats, monotone ↑)", color=PALETTE["red_strong"])
ax2.tick_params(axis="y", labelcolor=PALETTE["red_strong"])
ax2.set_ylim(-0.08, 0.56)

ax.set_title("(d) R1-P3 (L1): Inverted-U Is a 0–1 Rule Effect; SD1.5 Blind")
lines = [l1, l2, l3, l4]
ax.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=7.8)

os.makedirs(os.path.dirname(OUT_BASE), exist_ok=True)
fig.savefig(OUT_BASE + ".png", dpi=300)
fig.savefig(OUT_BASE + ".pdf")
plt.close(fig)
print("Saved figure to:", OUT_BASE + ".png and .pdf")
