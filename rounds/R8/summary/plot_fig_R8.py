#!/usr/bin/env python3
"""Generate Round 8 most explanatory 4-panel publication figure (figures4papers style)."""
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
    "axes.titlesize": 10.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.8,
    "axes.linewidth": 1.35,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "legend.frameon": False,
    "legend.fontsize": 7.9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

WT = Path("$SEMCOM_WORKTREE")
# CRITICAL: keep_default_na=False so codec code "NA" (Neural ACK) is NOT parsed as NaN!
c1_pp = pd.read_csv(
    WT / "experiments/R8-C1_free_ack_continuous_nonrefinability/results/stage_b_per_participant.csv",
    keep_default_na=False,
)
c3_rc = pd.read_csv(WT / "experiments/R8-C3_ordinary_noncnd_refinement/results/stage_bc_rate_curve.csv")
c3_iv = pd.read_csv(WT / "experiments/R8-C3_ordinary_noncnd_refinement/results/stage_bc_intervals.csv")

fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.4))
plt.subplots_adjust(left=0.070, right=0.970, top=0.905, bottom=0.080, wspace=0.33, hspace=0.39)

fig.suptitle(
    "Round 8 Audited Challenge: All Three Cycle-2 Fronts Fail Hardened Real-Data & Classical Gates (0/15 Holdouts Opened)",
    fontsize=12.4, fontweight="bold", y=0.968
)

# ================= Panel A: R8-C1 UCIHAR-DEV21 (Classical Nested vs Neural ACK) =================
ax = axes[0, 0]
eq = c1_pp[c1_pp["task"] == "equal"]
codecs_c1 = [
    ("CF", "Classical\nFixed DP", PALETTE["red_strong"]),
    ("CA", "Classical\nACK DP", PALETTE["red_2"]),
    ("CO", "Classical\nEndpt Pair", "#D6A8A6"),
    ("NF", "Neural\nFixed", PALETTE["blue_secondary"]),
    ("NA", "Neural\nACK", PALETTE["blue_main"]),
    ("NO", "Neural\nEndpt Pair", PALETTE["teal"]),
]
low_means = [float(eq[(eq["Rs"] == 128) & (eq["codec"] == k)]["loss"].mean()) for k, _, _ in codecs_c1]
high_means = [float(eq[(eq["Rs"] == 256) & (eq["codec"] == k)]["loss"].mean()) for k, _, _ in codecs_c1]

x = np.arange(len(codecs_c1))
w = 0.36
b1 = ax.bar(x - w/2, low_means, width=w, color=[c for _, _, c in codecs_c1], edgecolor="#222222", lw=0.7, label="128/256 bits (E[R] = 204.8)")
b2 = ax.bar(x + w/2, high_means, width=w, color=[c for _, _, c in codecs_c1], alpha=0.48, hatch="//", edgecolor="#222222", lw=0.7, label="256/512 bits (E[R] = 409.6)")

for bar in b1:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 0.004, f"{h:.3f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
for bar in b2:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 0.004, f"{h:.3f}", ha="center", va="bottom", fontsize=7.0)

ax.set_xticks(x)
ax.set_xticklabels([lbl for _, lbl, _ in codecs_c1], fontsize=8.0)
ax.set_ylabel("Equal-Participant Expected Loss  (↓ better)")
ax.set_ylim(0.0, 0.345)
ax.set_title("A. R8-C1 (UCIHAR-DEV21): 504/504 Classical DPs Nest; ACK Gain ≈ 0%", loc="left", pad=8)
ax.legend(loc="upper left", fontsize=7.9)
ax.annotate(
    "Stage A: Gaussian 1:1 = 0.00% | 6-pt Non-Gauss = +13.66%\n"
    "Stage B: Classical ACK gain = 0.000% (504/504 nested!)\n"
    "Neural ACK = −0.04% / +0.06% (loses −48%/−109% vs DP)",
    xy=(4 - w/2, low_means[4] + 0.012), xytext=(1.55, 0.272),
    fontsize=7.4, color="#222222",
    bbox=dict(boxstyle="round,pad=0.28", fc="#F7F9FC", ec="#B8C7DC", lw=0.9),
    arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=1.1)
)

# ================= Panel B: R8-C2 (R8-REV Pre-Compute Kill on 300 real TUM episodes) =================
ax = axes[0, 1]
xb = np.arange(3)
pfov_src = [4.6376, 4.6776, 4.5788]
pfov_vsrc = [5.2878, 4.8254, 4.4427]
pfov_vcov = [5.9106, 5.0286, 4.3831]
rand_src = [4.0338, 3.7318, 3.5478]
rand_vsrc = [4.4411, 3.7838, 3.3446]

ax.plot(xb, pfov_src, marker="o", lw=2.3, ms=5.8, color=PALETTE["blue_main"], label="ZeroFB-SourceOpt (Partial FOV 37.5%)")
ax.plot(xb, pfov_vsrc, marker="s", lw=2.1, ms=5.5, color=PALETTE["red_strong"], label="Free Exact Visibility-Source (Partial FOV)")
ax.plot(xb, pfov_vcov, marker="^", lw=2.1, ms=5.8, ls="--", color=PALETTE["violet"], label="Free Exact Visibility-Cov (Partial FOV)")
ax.plot(xb, rand_src, marker="o", lw=1.7, ms=4.8, ls=":", color=PALETTE["blue_secondary"], alpha=0.9, label="ZeroFB-SourceOpt (Random 40% Erasure)")
ax.plot(xb, rand_vsrc, marker="s", lw=1.7, ms=4.8, ls=":", color=PALETTE["red_2"], alpha=0.95, label="Free Exact Visibility-Source (Random)")

ax.annotate(
    "256b Partial-FOV Paradox (R8-REV):\n"
    "Free exact visibility cuts ICP fail\n"
    "20.8% → 7.2%, YET worsens RMSE\n"
    "4.64 → 5.29 cm (−14.0%, Cov −27.5%)!",
    xy=(0.03, pfov_vsrc[0] + 0.03), xytext=(0.62, 5.48),
    fontsize=7.5, color="#641918",
    bbox=dict(boxstyle="round,pad=0.28", fc="#FFF7F7", ec="#DDA8A6", lw=0.9),
    arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=1.2)
)
ax.set_xticks(xb)
ax.set_xticklabels(["256 bits", "512 bits", "1,024 bits"], fontsize=9.0)
ax.set_ylabel("3D Pose Translation RMSE  [cm]  (↓ better)")
ax.set_ylim(2.40, 6.50)
ax.set_xlim(-0.18, 2.22)
ax.set_title("B. R8-C2 Killed Pre-Compute (300 Real TUM-RGBD Episodes)", loc="left", pad=8)
ax.legend(loc="lower left", fontsize=7.3, ncol=1)

# ================= Panel C: R8-C3 Rate Curves on OI-R6-DEV128 =================
ax = axes[1, 0]
rates = [2, 4, 6, 8]
def get_rc(codec, dec):
    sub = c3_rc[(c3_rc["dataset"] == "dev") & (c3_rc["codec"] == codec) & (c3_rc["decoder"] == dec)].sort_values("rate")
    return sub["axis"].values

ax.plot(rates, get_rc("Deliberately-Folded", "empirical"), marker="D", lw=2.3, ms=5.5, color=PALETTE["red_strong"], label="Deliberately Folded Control (+12.3%, 128/128 ↑)")
ax.plot(rates, get_rc("Ordinary-Wavelet-BitPlane", "empirical"), marker="^", lw=2.0, ms=5.3, ls="--", color=PALETTE["neutral"], label="Ordinary Haar Bit-Plane (−7.3%, 0/128 ↑)")
ax.plot(rates, get_rc("Ordinary-Energy-PCA", "empirical"), marker="o", lw=2.4, ms=5.8, color=PALETTE["blue_main"], label="Ordinary Energy PCA — Empirical (−23.8%, 0/128 ↑)")
ax.plot(rates, get_rc("Ordinary-Energy-PCA", "fit128"), marker="o", lw=1.8, ms=4.8, ls=":", color=PALETTE["teal"], label="Ordinary Energy PCA — FIT-Only (−24.0%, 0/128 ↑)")
ax.plot(rates, get_rc("Classical-StructOpt-Ordering", "empirical"), marker="s", lw=2.2, ms=5.2, color=PALETTE["green_3"], label="Classical StructOpt = Proposed CND-Aware (0% extra)")

ax.annotate(
    "Positive control proves detector works:\n+12.25% reversal on IDENTICAL patches!",
    xy=(6, get_rc("Deliberately-Folded", "empirical")[2]), xytext=(2.05, 0.775),
    fontsize=7.5, color="#6A1B1A",
    bbox=dict(boxstyle="round,pad=0.25", fc="#FFF7F7", ec="#DDA8A6", lw=0.9),
    arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=1.1)
)
ax.annotate(
    "All 128/128 natural images drop\nmonotonically (Q⁺ = 0 at all depths)",
    xy=(6, get_rc("Ordinary-Energy-PCA", "empirical")[2]), xytext=(5.05, 0.735),
    fontsize=7.5, color="#0F3566",
    bbox=dict(boxstyle="round,pad=0.25", fc="#F5F9FF", ec="#B8C7DC", lw=0.9),
    arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=1.1)
)

ax.set_xticks(rates)
ax.set_xticklabels(["2 b", "4 b", "6 b", "8 b"])
ax.set_xlabel("Actual Strictly-Nested Payload Rate per Retained 16×16 Patch")
ax.set_ylabel("Exact Posterior Axis Distortion  2−2|cos Δ|  (↓ better)")
ax.set_ylim(0.18, 1.07)
ax.set_xlim(1.75, 8.25)
ax.set_title("C. R8-C3 (OI-R6-DEV128): Ordinary Coding Monotonically Improves", loc="left", pad=8)
ax.legend(loc="lower left", fontsize=7.3)

# ================= Panel D: R8-C3 Cross-Corpus 2->6 Axis Change Forest Plot =================
ax = axes[1, 1]
rows_d = [
    ("dev", "Ordinary-Energy-PCA", "empirical", "DEV128 · PCA (Emp)", PALETTE["blue_main"]),
    ("dev", "Ordinary-Energy-PCA", "fit128", "DEV128 · PCA (FIT-only)", PALETTE["teal"]),
    ("dev", "Ordinary-Wavelet-BitPlane", "empirical", "DEV128 · Haar (Emp)", PALETTE["neutral"]),
    ("dev", "Classical-StructOpt-Ordering", "empirical", "DEV128 · StructOpt = Prop", PALETTE["green_3"]),
    ("usc", "Ordinary-Energy-PCA", "empirical", "USC-SIPI32 · PCA (Emp)", PALETTE["blue_secondary"]),
    ("usc", "Ordinary-Energy-PCA", "fit128", "USC-SIPI32 · PCA (FIT-only)", "#5AAAB4"),
    ("usc", "Ordinary-Wavelet-BitPlane", "empirical", "USC-SIPI32 · Haar (Emp)", "#9A9A9A"),
    ("dev", "Deliberately-Folded", "empirical", "DEV128 · Folded Control", PALETTE["red_strong"]),
    ("usc", "Deliberately-Folded", "empirical", "USC-SIPI32 · Folded Control", PALETTE["violet"]),
]

pts, los, his, labels_d, cols_d = [], [], [], [], []
for ds, cd, dec, lbl, col in rows_d:
    r = c3_iv[(c3_iv["dataset"] == ds) & (c3_iv["codec"] == cd) & (c3_iv["decoder"] == dec) &
              (c3_iv["short"] == 2) & (c3_iv["long"] == 6) & (c3_iv["metric"] == "GA")].iloc[0]
    pts.append(float(r["point"]) * 100.0)
    los.append(float(r["lo"]) * 100.0)
    his.append(float(r["hi"]) * 100.0)
    labels_d.append(lbl)
    cols_d.append(col)

y_pos = np.arange(len(rows_d))[::-1]
ax.axvline(0.0, color="#333333", lw=1.1, ls="-")
ax.axvline(10.0, color=PALETTE["red_strong"], lw=1.35, ls="--", label="C3-G1 Gate (+10% sim LB)")
ax.axvspan(10.0, 22.0, color="#FCECEB", alpha=0.55)

for y, p, lo, hi, col in zip(y_pos, pts, los, his, cols_d):
    ax.errorbar(p, y, xerr=[[p - lo], [hi - p]], fmt="o", color=col, ecolor=col, elinewidth=2.0, capsize=3.5, ms=5.8)
    if p >= 0:
        ax.text(hi + 1.0, y, f"{p:+.1f}%", va="center", ha="left", fontsize=7.7, fontweight="bold", color=col)
    elif lo < -31.0:
        ax.text(hi + 1.0, y, f"{p:+.1f}%", va="center", ha="left", fontsize=7.7, fontweight="bold", color=col)
    else:
        ax.text(lo - 1.0, y, f"{p:+.1f}%", va="center", ha="right", fontsize=7.7, fontweight="bold", color=col)

ax.set_yticks(y_pos)
ax.set_yticklabels(labels_d, fontsize=8.3)
ax.set_xlabel("2→6-Bit Axis Risk Change  G_A [%]  with Simultaneous 95% CI  (+ = Reversal)")
ax.set_xlim(-42.5, 22.0)
ax.set_ylim(-0.7, len(rows_d) - 0.3)
ax.set_title("D. R8-C3 Cross-Corpus Simultaneous 95% CIs (DEV128 + USC-SIPI32)", loc="left", pad=8)
ax.legend(loc="lower left", fontsize=7.8)

out_dir = WT / "rounds/R8/summary"
out_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(out_dir / "fig_R8_most_explanatory.pdf", bbox_inches="tight", pad_inches=0.06)
fig.savefig(out_dir / "fig_R8_most_explanatory.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
plt.close(fig)
print("Re-rendered clean fig_R8_most_explanatory.{pdf,png}!")
