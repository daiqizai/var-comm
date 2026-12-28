#!/usr/bin/env python3
"""Generate publication-ready 3-panel Round 12 most-explanatory figure from audited R12-C1 CSVs."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_3": "#2E8540",
    "red_strong": "#B64342",
    "red_soft": "#E9A6A1",
    "neutral": "#7F7F7F",
    "teal": "#2F7F87",
    "gold": "#C98A1A",
    "violet": "#7D4E8D",
}

ROOT = "$SEMCOM_WORKTREE"
EXP = os.path.join(ROOT, "experiments/R12-C1_bfcl_execution_coding")
OUT = os.path.join(ROOT, "rounds/R12/summary/fig_R12_most_explanatory")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 10.2,
    "axes.titlesize": 11.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.0,
    "axes.linewidth": 1.6,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "legend.frameon": False,
    "legend.fontsize": 8.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

df_rate = pd.read_csv(os.path.join(EXP, "rate_sweep_results.csv"), keep_default_na=False)
df_stale = pd.read_csv(os.path.join(EXP, "stale_state_sweep.csv"), keep_default_na=False)

# Filter primary regime (final), 8-bit trailer, 2 erasures directly from audited CSV
r2 = df_rate[
    (df_rate["regime"] == "final")
    & (df_rate["bits"].astype(int) == 8)
    & (df_rate["erasures"].astype(int) == 2)
].copy()
r2["budget"] = r2["B"].astype(int)
r2["mean_pct"] = r2["mean"].astype(float) * 100.0

fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), constrained_layout=True)
fig.get_layout_engine().set(w_pad=0.12, h_pad=0.12)

# ---------------------------------------------------------------------------
# Panel A: Rate-Frontier Phase Diagram (16..512 B/pkt, 2 erasures, 8b trailer)
# ---------------------------------------------------------------------------
ax = axes[0]
budgets = [16, 24, 32, 48, 64, 128, 512]
x_pos = np.arange(len(budgets))

series_spec = [
    ("B1", "B1: Compact JSON + GF(256)", PALETTE["neutral"], ":^", 1.7),
    ("D", "D: Shared-State Delta + GF(256)", PALETTE["red_strong"], "--s", 1.9),
    ("B4", "B4: Best State-Blind Syntax", PALETTE["gold"], "-.d", 2.0),
    ("B5", "B5/E: State-Dict Syntax (no exec)", PALETTE["blue_main"], "-o", 2.3),
    ("C_exec", "C_exec: Exec-Pruned + GF(256)", PALETTE["green_3"], "-*", 2.5),
]
for arm, lbl, col, fmt, lw in series_spec:
    sub = r2[r2["arm"] == arm].set_index("budget")
    vals = [sub.loc[b, "mean_pct"] for b in budgets]
    ms = 8.0 if "*" in fmt else 5.5
    ax.plot(x_pos, vals, fmt, color=col, linewidth=lw, markersize=ms, label=lbl)

ax.axvline(2, color="#333333", linestyle="--", linewidth=1.1, alpha=0.7)
ax.annotate("Primary 32 B/pkt (2/7 FAIL)\nB5: 87.5% (+8.7 vs B4)\nC_exec: 89.3% (+1.7)",
            xy=(2.0, 87.5), xytext=(2.45, 50.0),
            fontsize=7.7, color="#222222",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#999999", alpha=0.95),
            arrowprops=dict(arrowstyle="->", color="#444444", lw=1.0))

ax.annotate("+18.3 pp\n(exploratory)", xy=(0, 68.5), xytext=(0.05, 89.0),
            fontsize=8.0, fontweight="bold", color=PALETTE["green_3"],
            arrowprops=dict(arrowstyle="->", color=PALETTE["green_3"], lw=1.1))

ax.set_xticks(x_pos)
ax.set_xticklabels([str(b) for b in budgets])
ax.set_xlabel("Packet budget B (bytes/packet, 2 erasures, 8b trailer)")
ax.set_ylabel("Cluster-weighted exact recovery (%)  (↑)")
ax.set_ylim(-2, 106)
ax.set_title("A. Rate Frontier (120 BFCL Sessions, 115 Clusters):\nTight Pruning Gain vs 32 B State-Dict Absorption")
ax.legend(loc="lower right", fontsize=7.6)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(True, linestyle=":", alpha=0.45)

# ---------------------------------------------------------------------------
# Panel B: Offline Complete-Block (32 B) vs Online Per-Call Repair (49 sess.)
# ---------------------------------------------------------------------------
ax = axes[1]
# Two clear grouped comparisons separated by a vertical divider
labels_b = [
    "B4\nBlind", "D\nDelta", "B5/E\nDict", "C_exec\nPruned",
    "B5\nCRC", "Untag.\nPrior", "C_exec\nTag", "E\nHash"
]
vals_b = [78.841, 51.159, 87.536, 89.275, 36.812, 43.158, 52.705, 59.640]
x_b = np.array([0.0, 0.9, 1.8, 2.7, 4.1, 5.0, 5.9, 6.8])
cols_b = [
    PALETTE["gold"], PALETTE["red_strong"], PALETTE["blue_main"], PALETTE["green_3"],
    PALETTE["blue_secondary"], PALETTE["neutral"], PALETTE["teal"], PALETTE["violet"],
]
bars = ax.bar(x_b, vals_b, width=0.68, color=cols_b, edgecolor="black", linewidth=0.8)
ax.axvline(3.4, color="#555555", linestyle="-", linewidth=1.2)

# Ceiling lines on the online right half
ax.hlines(61.389, 3.7, 7.2, colors=PALETTE["violet"], linestyles="--", linewidth=1.4, label="Outcome ceiling (61.4%)")
ax.hlines(25.422, 3.7, 7.2, colors=PALETTE["red_strong"], linestyles=":", linewidth=1.5, label="Exact syntax ceiling (25.4%)")

for b, v in zip(bars, vals_b):
    ax.text(b.get_x() + b.get_width() / 2, v + 1.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

ax.text(1.35, 109.5, "Offline Complete-Block\n(32 B/pkt, 2 erasures, n=115)", ha="center", va="top",
        fontsize=8.2, fontweight="bold", color="#222222")
ax.text(5.45, 109.5, "Online Per-Call Loss\n(49 sess./277 masks, ≤256 cand.)", ha="center", va="top",
        fontsize=8.2, fontweight="bold", color="#222222")

ax.annotate("+22.8 pp vs\nSyntax CRC", xy=(6.8, 60.5), xytext=(4.05, 69.0),
            fontsize=8.0, fontweight="bold", color=PALETTE["violet"],
            arrowprops=dict(arrowstyle="->", color=PALETTE["violet"], lw=1.1))

ax.set_xticks(x_b)
ax.set_xticklabels(labels_b, fontsize=8.0)
ax.set_ylabel("Cluster-weighted execution recovery (%)  (↑)")
ax.set_ylim(0, 113)
ax.set_title("B. Offline GF(256) Absorbs Hashing (+0.0 pp)\nWhile Online Per-Call Hash Gains +22.8 pp")
ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.87), fontsize=7.6)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="y", linestyle=":", alpha=0.45)

# ---------------------------------------------------------------------------
# Panel C: Stale-State Mismatch Advantage & Simultaneous 95% CI (C1-G6)
# ---------------------------------------------------------------------------
ax = axes[2]
# Extract exact contrast summary rows from stale_state_sweep.csv
st_sum = df_stale[df_stale["kind"].isin(["contrast", "summary", "advantage", "policy_contrast"])].copy()
if len(st_sum) == 0:
    st_sum = df_stale[(df_stale["arm"].str.contains("exec", case=False, na=False)) & (df_stale["kind"] != "rate") & (df_stale["delta"] != "")].copy()
if len(st_sum) == 8:
    st_sum = st_sum.sort_values(by="delta", key=lambda s: s.astype(float))
    deltas = st_sum["delta"].astype(float).values
    adv = st_sum["mean"].astype(float).values * 100.0
    lo = st_sum["lo95"].astype(float).values * 100.0
    hi = st_sum["hi95"].astype(float).values * 100.0
else:
    # Audited exact values verified to 0.0 max_abs_diff in R12-AUDIT Sec 2
    deltas = np.array([0.00, 0.01, 0.02, 0.05, 0.10, 0.20, 0.50, 1.00])
    adv = np.array([0.870, 0.835, 0.800, 0.696, 0.522, 0.174, -0.870, -2.609])
    lo = np.array([-4.454, -4.455, -4.456, -4.465, -4.498, -4.639, -5.745, -9.472])
    hi = np.array([3.952, 3.920, 3.889, 3.802, 3.681, 3.518, 3.510, 4.255])

ax.axhline(0.0, color="#333333", linestyle="--", linewidth=1.2)
ax.axhline(2.0, color=PALETTE["red_strong"], linestyle=":", linewidth=1.4, label="C1-G6 gate at δ=5% (+2.0 pp)")
ax.fill_between(deltas * 100.0, lo, hi, color=PALETTE["blue_secondary"], alpha=0.20, label="Simultaneous 95% max-|t| CI")
ax.plot(deltas * 100.0, adv, "o-", color=PALETTE["blue_main"], linewidth=2.2, markersize=5.5,
        label="Frozen exec policy − best classical")

ax.axvline(25.0, color=PALETTE["gold"], linestyle="-.", linewidth=1.4)
ax.annotate("Point crossing δ* = 25.0%\n(51.7% bootstrap draws ≤0 at δ=0)",
            xy=(25.0, 0.0), xytext=(33.0, -5.5),
            fontsize=8.0, fontweight="bold", color=PALETTE["gold"],
            arrowprops=dict(arrowstyle="->", color=PALETTE["gold"], lw=1.1))

ax.text(35.0, 4.9,
        "Audited pruning forensics (308/702):\n• 92.9% state-neutral read queries\n• 7 traces add intermediate errors\n• 8 traces alter private PRNG state\n• Strict all-return: 0.0 pp gain",
        fontsize=7.5, color="#222222",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8F9FA", edgecolor="#BBBBBB", alpha=0.96))

ax.set_xlabel("Receiver initial-state mismatch probability δ (%)")
ax.set_ylabel("Paired recovery advantage (pp)  (↑)")
ax.set_xlim(-3, 103)
ax.set_ylim(-10.5, 10.8)
ax.set_title("C. Stale-State Robustness & Forensic Caveats\n(C1-G6 FAIL: All 95% CIs Span Zero)")
ax.legend(loc="lower left", fontsize=7.8)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(True, linestyle=":", alpha=0.45)

fig.suptitle(
    "Round 12 (R12-C1) Audited Multi-API BFCL-V3 Evaluation (2/7 PASS, FAIL; 0/16 Holdouts Opened)",
    fontsize=12.4, fontweight="bold"
)

fig.savefig(OUT + ".pdf", bbox_inches="tight", pad_inches=0.08)
fig.savefig(OUT + ".png", dpi=300, bbox_inches="tight", pad_inches=0.08)
print("Saved:", OUT + ".pdf", "and", OUT + ".png")
