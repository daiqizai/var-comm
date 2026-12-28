#!/usr/bin/env python3
"""Generate Round 9 most explanatory 4-panel publication figure (figures4papers style)."""
import json
import os
from pathlib import Path

os.environ["MPLCONFIGDIR"] = "$SEMCOM_CACHE_DIR/mpl"
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_3": "#4E9A51",
    "red_strong": "#B64342",
    "red_2": "#DE8580",
    "teal": "#2F8892",
    "violet": "#8A4A82",
    "neutral": "#7A7A7A",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 10.0,
    "axes.titlesize": 10.7,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.7,
    "axes.linewidth": 1.35,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "legend.frameon": False,
    "legend.fontsize": 7.7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

WT = Path("$SEMCOM_WORKTREE")
p1_iv = pd.read_csv(WT / "experiments/R9-P1_executable_redundancy/results/stage_b_intervals.csv")
p1_bfcl = json.loads((WT / "experiments/R9-P1_executable_redundancy/results/stage_c_bfcl_summary.json").read_text())
p2_sw = pd.read_csv(WT / "experiments/R9-P2_diffusion_order_reversal/results/stage_b_sweep.csv")

fig, axes = plt.subplots(2, 2, figsize=(14.6, 9.6))
plt.subplots_adjust(left=0.070, right=0.960, top=0.905, bottom=0.078, wspace=0.28, hspace=0.38)

fig.suptitle(
    "Round 9 Audited Mechanisms: Sub-MDS Execution-Equivalence Hierarchy (R9-P1) & Diffusion Evidence-Unit Confound (R9-P2)",
    fontsize=12.1, fontweight="bold", y=0.968
)

# ================= Panel A: R9-P1 Stage B Sparse Sub-MDS Cliff =================
ax = axes[0, 0]
bits = [2, 4, 8, 12]
xb = np.arange(len(bits))
sp = p1_iv[(p1_iv["regime"] == "Sparse") & (p1_iv["metric"] == "acc")]
def get_p1(c):
    s = sp[sp["contrast"] == c].set_index("b")
    return [float(s.loc[b, "estimate"]) for b in bits]

ax.axvspan(-0.35, 1.45, color="#EAF4EC", alpha=0.72, label="Sub-MDS regime (b < 8b: GF(16) fails)")
ax.plot(xb, get_p1("C"), marker="s", lw=2.5, ms=6.2, color=PALETTE["green_3"], label="C: Active-Rank Exec Syndrome (96.6% @ 4b)")
ax.plot(xb, get_p1("E"), marker="o", lw=2.4, ms=6.0, color=PALETTE["blue_main"], label="E: Random Outcome Hash (93.1% @ 4b)")
ax.plot(xb, get_p1("P"), marker="^", lw=2.1, ms=5.8, ls="--", color=PALETTE["red_strong"], label="P: GF(16) Systematic Parity (63.5% @ 4b, 100% @ 8b)")
ax.plot(xb, get_p1("S"), marker="D", lw=1.9, ms=5.0, ls=":", color=PALETTE["neutral"], label="S: Canonicalized Syntax Hash (64.0% @ 4b)")

ax.annotate(
    "4-bit Sub-MDS Cliff (Sparse, 4,096 DEV):\n"
    "Exec-aware C (96.6%) & E (93.1%) CRUSH\n"
    "state-blind codes (P=63.5%, best=65.2%)!\n"
    "Structured C beats random E by +3.52 pp",
    xy=(1.02, get_p1("E")[1]), xytext=(1.68, 63.0),
    fontsize=7.3, color="#1A3B22",
    bbox=dict(boxstyle="round,pad=0.26", fc="#F7FBF8", ec="#A5CFAF", lw=0.9),
    arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=1.15)
)

ax.set_xticks(xb)
ax.set_xticklabels(["2 b\n(34 tot)", "4 b\n(36 tot)", "8 b\n(40 tot)", "12 b\n(44 tot)"])
ax.set_ylabel("Exact Observable Outcome Accuracy  [%]  (↑ better)")
ax.set_ylim(38.0, 105.0)
ax.set_xlim(-0.35, 3.35)
ax.set_title("A. R9-P1 Stage B (Sparse Ring): 3-Tier Sub-MDS Coding Hierarchy", loc="left", pad=8)
ax.legend(loc="lower left", fontsize=7.2)

# ================= Panel B: R9-P1 Stage C Real BFCL v3 GorillaFileSystem =================
ax = axes[0, 1]
groups = [
    ("1", 2, "1-Err\n2b"), ("1", 4, "1-Err\n4b"), ("1", 8, "1-Err\n8b"),
    ("2", 2, "2-Err\n2b"), ("2", 4, "2-Err\n4b"), ("2", 8, "2-Err\n8b"),
]
e_vals = [p1_bfcl["by_erasure"][er][f"E{b}"] * 100.0 for er, b, _ in groups]
s_vals = [p1_bfcl["by_erasure"][er][f"S{b}"] * 100.0 for er, b, _ in groups]
p_vals = [p1_bfcl["by_erasure"][er][f"P{b}"] * 100.0 for er, b, _ in groups]

xg = np.arange(len(groups))
w = 0.26
ax.bar(xg - w, s_vals, width=w, color=PALETTE["neutral"], edgecolor="#222222", lw=0.6, label="S: Canonical Call Syntax Hash")
ax.bar(xg, p_vals, width=w, color=PALETTE["red_2"], edgecolor="#222222", lw=0.6, label="P: Slot-XOR CRC-8 Parity")
ax.bar(xg + w, e_vals, width=w, color=PALETTE["blue_main"], edgecolor="#222222", lw=0.6, label="E: Filesystem Outcome Hash")

for i, (ev, pv) in enumerate(zip(e_vals, p_vals)):
    diff = ev - pv
    ax.text(xg[i] + w, ev + 1.4, f"+{diff:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=PALETTE["blue_main"])

ax.axvline(2.5, color="#AAAAAA", ls=":", lw=1.1)
ax.text(
    2.66, 95.5,
    "Real BFCL-V3-MT-BASE-DEV120:\n"
    "27 clusters · 524 masks · 623,192 repairs\n"
    "Multi-repair true outcome: 47.0% (1-Err), 57.2% (2-Err)\n"
    "Numbers above blue bars = E−P gain [pp]",
    fontsize=7.2, color="#102C52", va="bottom", ha="left",
    bbox=dict(boxstyle="round,pad=0.26", fc="#F5F9FF", ec="#B8C7DC", lw=0.9),
)

ax.set_xticks(xg)
ax.set_xticklabels([lbl for _, _, lbl in groups], fontsize=8.4)
ax.set_ylabel("Exact Filesystem Outcome Recovery  [%]  (↑ better)")
ax.set_ylim(0.0, 121.0)
ax.set_title("B. R9-P1 Stage C: Real BFCL v3 Multi-Turn Filesystem Traces", loc="left", pad=8)
ax.legend(loc="upper left", fontsize=7.5)

# ================= Panel C: R9-P2 Calibrated Primacy vs Raw Evidence-Unit Confound =================
ax = axes[1, 0]
def get_p2(cond, col):
    s = p2_sw[p2_sw["condition"] == cond].sort_values("d")
    return s["d"].values, s[col].values * 100.0

d_grid, cal_c = get_p2("cal", "D")
_, cal_d = get_p2("dec_cal", "D")
_, raw_c = get_p2("raw", "D")
_, raw_d = get_p2("dec_raw", "D")

ax.axhline(0.0, color="#333333", lw=1.1)
ax.axhspan(-108.0, -3.0, color="#FCECEB", alpha=0.40)
ax.plot(d_grid, cal_c, marker="o", lw=2.5, ms=5.8, color=PALETTE["blue_main"], label="Coupled · Calibrated Log-Odds (0/16,384 flips)")
ax.plot(d_grid, cal_d, marker="s", lw=2.0, ms=4.8, ls="--", color=PALETTE["teal"], label="Decoupled · Calibrated Log-Odds (0/16,384 flips)")
ax.plot(d_grid, raw_c, marker="^", lw=2.2, ms=5.5, color=PALETTE["red_strong"], label="Coupled · Raw State Displacement (417 flips)")
ax.plot(d_grid, raw_d, marker="D", lw=1.9, ms=4.8, ls=":", color=PALETTE["violet"], label="Decoupled · Raw State Displacement (1,079 RK45 flips)")

ax.annotate(
    "Calibrated equal evidence:\n"
    "Reverse flow amplifies early log-odds ≥ 2.5×!\n"
    "Primacy grows +7.3 → +47.5 → +61.3 pp (0 flips)",
    xy=(3.0, cal_c[5] - 2.0), xytext=(2.02, -19.5),
    fontsize=7.3, color="#0F3566",
    bbox=dict(boxstyle="round,pad=0.25", fc="#F5F9FF", ec="#B8C7DC", lw=0.9),
    arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=1.15)
)
ax.annotate(
    "Raw state confound:\nLate Δx at σ=0.4 injects\n6.25× larger log-odds!",
    xy=(2.95, raw_c[5]), xytext=(0.24, -95.0),
    fontsize=7.3, color="#6A1B1A",
    bbox=dict(boxstyle="round,pad=0.25", fc="#FFF7F7", ec="#DDA8A6", lw=0.9),
    arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=1.15)
)

ax.set_xlabel("Opposing Pulse Amplitude  d  [(+d, −d) vs (−d, +d) at σ = 1.0, 0.4]")
ax.set_ylabel("Order Contrast  D(d) = P(PM) − P(MP)  [pp]")
ax.set_xlim(0.15, 4.18)
ax.set_ylim(-108.0, 114.0)
ax.set_title("C. R9-P2 (16,384 DEV): Calibration Kills Fake Recency Reversal", loc="left", pad=8)
ax.legend(loc="upper left", fontsize=7.2)

# ================= Panel D: R9-P2 Nonseparable Interaction J(d) & Rare-Fact FNR =================
ax = axes[1, 1]
_, j_c = get_p2("cal", "J")
_, j_d = get_p2("dec_cal", "J")
_, fnr_pm = get_p2("cal", "FNR_pm")
_, fnr_mp = get_p2("cal", "FNR_mp")

ax_r = ax.twinx()
ax_r.spines["top"].set_visible(False)
ax_r.spines["right"].set_visible(True)
ax_r.spines["right"].set_color(PALETTE["red_strong"])
ax_r.spines["right"].set_linewidth(1.2)

l1, = ax.plot(d_grid, -j_c, marker="o", lw=2.4, ms=5.8, color=PALETTE["blue_main"], label="Coupled |J(d)| = D_sep − D [pp] (left)")
l2, = ax.plot(d_grid, -j_d, marker="s", lw=2.0, ms=4.8, ls="--", color=PALETTE["teal"], label="Decoupled |J(d)| [pp] (left)")
l3, = ax_r.plot(d_grid, fnr_mp, marker="^", lw=2.1, ms=5.2, color=PALETTE["red_strong"], label="Rare-Fact FNR (−d,+d) [%] (right)")
l4, = ax_r.plot(d_grid, fnr_pm, marker="v", lw=2.1, ms=5.2, ls=":", color=PALETTE["green_3"], label="Rare-Fact FNR (+d,−d) [%] (right)")

ax.annotate(
    "2D coupling passes B4.4:\nJ(0.5)−J(3) = +5.47 pp\n(vs +0.96 pp decoupled;\nRK45 = +5.475 pp)",
    xy=(2.0, -j_c[4]), xytext=(0.24, 11.4),
    fontsize=7.3, color="#0F3566",
    bbox=dict(boxstyle="round,pad=0.25", fc="#F5F9FF", ec="#B8C7DC", lw=0.9),
    arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=1.1)
)
ax_r.annotate(
    "At d=3 (zero net Bayes):\nFNR swings −70.2 pp\n(12.6% vs 82.9%)!",
    xy=(3.0, fnr_pm[5]), xytext=(2.42, 33.0),
    fontsize=7.3, color="#1A4A24",
    bbox=dict(boxstyle="round,pad=0.25", fc="#F5FBF6", ec="#A5CFAF", lw=0.9),
    arrowprops=dict(arrowstyle="->", color=PALETTE["green_3"], lw=1.1)
)

ax.set_xlabel("Calibrated Equal-Log-Odds Amplitude  d")
ax.set_ylabel("Nonseparable Interaction  D_sep − D  [pp]", color=PALETTE["blue_main"])
ax_r.set_ylabel("Rare-Fact False Negative Rate  [%]", color=PALETTE["red_strong"])
ax.set_xlim(0.15, 4.18)
ax.set_ylim(-0.5, 16.0)
ax_r.set_ylim(0.0, 128.0)
ax.set_title("D. R9-P2: Nonseparable Interaction & 70-pp Rare-Fact FNR Swing", loc="left", pad=8)
ax.legend(handles=[l1, l2, l3, l4], loc="upper right", fontsize=7.1)

out_dir = WT / "rounds/R9/summary"
out_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(out_dir / "fig_R9_most_explanatory.pdf", bbox_inches="tight", pad_inches=0.06)
fig.savefig(out_dir / "fig_R9_most_explanatory.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
plt.close(fig)
print("Re-rendered clean fig_R9_most_explanatory.{pdf,png}!")
