#!/usr/bin/env python3
"""Generate publication-ready 3-panel Round 11 most-explanatory figure."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_3": "#3B8C4F",
    "red_strong": "#B64342",
    "red_soft": "#E9A6A1",
    "neutral": "#7F7F7F",
    "teal": "#2F7F87",
    "gold": "#C98A1A",
}

ROOT = "$SEMCOM_WORKTREE"
EXP = os.path.join(ROOT, "experiments/R11-REV_counterexamples")
OUT = os.path.join(ROOT, "rounds/R11/summary/fig_R11_most_explanatory")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 10.5,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.2,
    "axes.linewidth": 1.6,
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.2,
    "legend.frameon": False,
    "legend.fontsize": 8.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

df_b1_blk = pd.read_csv(os.path.join(EXP, "blind1_block_code.csv"), keep_default_na=False)
df_b5 = pd.read_csv(os.path.join(EXP, "blind5_reveal_schedules.csv"), keep_default_na=False)
df_b7 = pd.read_csv(os.path.join(EXP, "blind7_cross_note_spread.csv"), keep_default_na=False)

fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.2), constrained_layout=True)
fig.get_layout_engine().set(w_pad=0.12, h_pad=0.12)

# ---------------------------------------------------------------------------
# Panel A: Blind-1 (R11-A1) Single-Vector VQ Frontier vs Block Source Code
# ---------------------------------------------------------------------------
ax = axes[0]
d_grid = np.linspace(2.5, 25.0 / 6.0, 100)
r_front = (25.0 / 6.0 - d_grid) * 3.0 / 20.0
ax.plot(d_grid, r_front, "-", color=PALETTE["red_strong"], linewidth=2.2,
        label="1-vector 8-entry frontier\nD + (20/3)R = 25/6")
ax.fill_between(d_grid, 0.0, r_front, color=PALETTE["red_soft"], alpha=0.25,
                label="Forbidden for 1-vector VQ")
ax.axvspan(2.5, 2.75, color=PALETTE["neutral"], alpha=0.14, label="+10% distortion allowance\n(D ≤ 2.75)")

# Key points
ax.scatter([2.5], [0.25], s=95, color=PALETTE["red_strong"], zorder=5, edgecolor="black")
ax.annotate("Unconstrained K=8 VQ\n(D=2.50, Brier=0.25)", xy=(2.5, 0.25), xytext=(2.82, 0.235),
            fontsize=8.3, fontweight="bold", color=PALETTE["red_strong"],
            arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=1.0))

ax.scatter([25.0 / 6.0], [0.0], s=95, color=PALETTE["gold"], marker="s", zorder=5, edgecolor="black")
ax.annotate("Nested 1-vector VQ\n(D=4.17, Brier=0)", xy=(25.0 / 6.0, 0.004), xytext=(3.60, 0.105),
            fontsize=8.3, fontweight="bold", color=PALETTE["gold"],
            arrowprops=dict(arrowstyle="->", color=PALETTE["gold"], lw=1.1))

d_blk = float(df_b1_blk["distortion"].iloc[0])
ax.scatter([d_blk], [0.0], s=180, color=PALETTE["green_3"], marker="*", zorder=6, edgecolor="black")
ax.annotate(f"Classical block code (2.99b)\n(D={d_blk:.2f} ≤ 2.75, Brier=0)",
            xy=(d_blk + 0.03, 0.005), xytext=(2.85, 0.032),
            fontsize=8.2, fontweight="bold", color=PALETTE["green_3"],
            arrowprops=dict(arrowstyle="->", color=PALETTE["green_3"], lw=1.2))

ax.set_xlim(2.35, 4.42)
ax.set_ylim(-0.022, 0.295)
ax.set_xlabel("Euclidean reconstruction distortion D (↓)")
ax.set_ylabel("Optimal posterior winner Brier R (↓)")
ax.set_title("A. Blind-1 (R11-A1): Classical Block Code\nPierces 1-Vector VQ Frontier Inside +10% D")
ax.legend(loc="upper right", fontsize=8.0)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(True, linestyle=":", alpha=0.45)

# ---------------------------------------------------------------------------
# Panel B: Blind-5 (R11-D2) All 6 Two-Token Reveal Schedules (ε = 0.20)
# ---------------------------------------------------------------------------
ax = axes[1]
sched = df_b5[df_b5["first_pass"] != "Exact Joint MAP"].copy()
map_tup = float(df_b5[df_b5["first_pass"] == "Exact Joint MAP"]["tuple_err"].iloc[0])

bar_labels = sched["first_pass"].tolist()
tup_vals = sched["tuple_err"].astype(float).values * 100.0
cnt_vals = sched["count_mse"].astype(float).values

x = np.arange(len(bar_labels))
colors_b = []
for lbl in bar_labels:
    if lbl == "AB":
        colors_b.append(PALETTE["red_strong"])
    elif lbl == "CD":
        colors_b.append(PALETTE["gold"])
    elif lbl == "AD":
        colors_b.append(PALETTE["green_3"])
    else:
        colors_b.append(PALETTE["neutral"])

bars = ax.bar(x, tup_vals, width=0.58, color=colors_b, edgecolor="black", linewidth=0.8)
ax.axhline(map_tup * 100.0, color=PALETTE["blue_main"], linestyle="--", linewidth=1.6,
           label=f"Exact Joint MAP ceiling ({map_tup*100:.2f}%)")

for idx_b, (b, tv, cv) in enumerate(zip(bars, tup_vals, cnt_vals)):
    tag = f"{tv:.1f}%\n(cnt {cv:.2f})"
    ax.text(b.get_x() + b.get_width() / 2, tv + 0.7, tag, ha="center", va="bottom",
            fontsize=7.6, fontweight="bold" if bar_labels[idx_b] in ("AB", "AD", "CD") else "normal")

ax.annotate("Mixed-confidence AD:\nhits Joint MAP, best count\nMSE & beats AB/CD Brier",
            xy=(2, tup_vals[2] - 0.5), xytext=(2.48, 64.5),
            fontsize=8.0, fontweight="bold", color=PALETTE["green_3"],
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=PALETTE["green_3"], alpha=0.96, lw=1.0),
            arrowprops=dict(arrowstyle="->", color=PALETTE["green_3"], lw=1.2))

ax.set_xticks(x)
ax.set_xticklabels(["AB\n(conf)", "AC", "AD\n(mixed)", "BC", "BD", "CD\n(anti)"], fontsize=8.7)
ax.set_ylabel("Exact 4-token tuple error (%)  (↓)")
ax.set_ylim(60, 112)
ax.set_title("B. Blind-5 (R11-D2): Fixed Mixed Schedule AD\nEliminates Confidence vs Anti-Confidence Flip")
ax.legend(loc="upper right", fontsize=8.3)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="y", linestyle=":", alpha=0.45)

# ---------------------------------------------------------------------------
# Panel C: Blind-7 (R11-A3) Cross-Note Spread Packed-Repetition Crossover
# ---------------------------------------------------------------------------
ax = axes[2]
L = df_b7["notes_L"].values
sp_r = df_b7["spread_packed_rep_risk"].values
burst_1 = float(df_b7["orig_burst_1note_risk"].iloc[0])
spread_lb_1 = 0.40891015625

ax.plot(L, sp_r, "o-", color=PALETTE["blue_main"], linewidth=2.2, markersize=6.0,
        label="Spread cross-note packed repetition\n(same 6 bits/note, 0 headers)")
ax.axhline(spread_lb_1, color=PALETTE["neutral"], linestyle=":", linewidth=1.6,
           label=f"1-note spread universal LB ({spread_lb_1:.4f})")
ax.axhline(burst_1, color=PALETTE["red_strong"], linestyle="--", linewidth=1.8,
           label=f"Proposed 1-note burst code ({burst_1:.4f})")
ax.fill_between(L, 0.295, burst_1, color=PALETTE["green_3"], alpha=0.10)

ax.annotate("L=3 crossover:\n0.3433 < 0.3444", xy=(3, sp_r[2]), xytext=(3.6, 0.378),
            fontsize=8.2, fontweight="bold", color=PALETTE["blue_main"],
            arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=1.0))
ax.annotate("L=5 & 10: 0.3128\n(-9.16% vs burst)", xy=(5, sp_r[4]), xytext=(5.5, 0.301),
            fontsize=8.2, fontweight="bold", color=PALETTE["green_3"],
            arrowprops=dict(arrowstyle="->", color=PALETTE["green_3"], lw=1.1))

ax.set_xticks(L)
ax.set_xlabel("Coding block length L (notes, matched 6 bits/note)")
ax.set_ylabel("Graded pitch-identification risk  (↓)")
ax.set_ylim(0.295, 0.475)
ax.set_title("C. Blind-7 (R11-A3): 3-Note Cross-Note Packing\nReverses the 1-Note Bursty Advantage")
ax.legend(loc="upper right", fontsize=8.0)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(True, linestyle=":", alpha=0.45)

fig.suptitle(
    "Round 11 Blind Hostile Review (0/7 Advanced): How Short-Block & Restricted-Policy Counterexamples Collapse",
    fontsize=12.4, fontweight="bold"
)

fig.savefig(OUT + ".pdf", bbox_inches="tight", pad_inches=0.08)
fig.savefig(OUT + ".png", dpi=300, bbox_inches="tight", pad_inches=0.08)
print("Saved:", OUT + ".pdf", "and", OUT + ".png")
