#!/usr/bin/env python3
"""Generate Round 6 most explanatory 4-panel publication figure (figures4papers style)."""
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
    "green_3": "#5EA65E",
    "red_strong": "#B64342",
    "red_2": "#E08B86",
    "teal": "#2F8892",
    "violet": "#8A4A82",
    "neutral": "#8E8E8E",
    "light_gray": "#EBEBEB",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 10.5,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.2,
    "axes.linewidth": 1.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.frameon": False,
    "legend.fontsize": 8.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

WT = Path("$SEMCOM_WORKTREE")
dk_df = pd.read_csv(WT / "experiments/R6-P1_stereo_phase_coherence/results/stage_a_dk_table.csv")
sc_df = pd.read_csv(WT / "experiments/R6-P1_stereo_phase_coherence/results/stage_c_per_scene.csv")

# --- Panel A data: Held-out double-centered ZNCC residual vs relative phase (d - k) mod 8 ---
def rel_phase_curve(df, codec, a_val=0):
    sub = df[(df["codec"] == codec) & (df["a"] == a_val) & (df["split"] == "test")].copy()
    piv = sub.pivot(index="d", columns="k", values="zncc")
    mat = piv.values
    # Double-center by test row/col main effects to visualize pure (d-k) mod 8 interaction
    res = mat - mat.mean(axis=1, keepdims=True) - mat.mean(axis=0, keepdims=True) + mat.mean()
    d_vals = piv.index.values.astype(int)
    k_vals = piv.columns.values.astype(int)
    buckets = {r: [] for r in range(8)}
    for i, dv in enumerate(d_vals):
        for j, kv in enumerate(k_vals):
            buckets[(dv - kv) % 8].append(res[i, j])
    means = np.array([np.mean(buckets[r]) for r in range(8)])
    stds = np.array([np.std(buckets[r]) for r in range(8)])
    return means, stds

vae_m, vae_s = rel_phase_curve(dk_df, "VAE", 0)
aa_m, aa_s = rel_phase_curve(dk_df, "aa", 0)
id_m, id_s = rel_phase_curve(dk_df, "identity", 0)
phases = np.arange(8)

# --- Panel B data: Middlebury DEV8 equal-bit non-occluded disparity MSE (equal scene mean) ---
rates = [256, 512, 1024]
def scene_mean(codec, decoder, col):
    vals = []
    for r in rates:
        s = sc_df[(sc_df["rate"] == r) & (sc_df["codec"] == codec) & (sc_df["decoder"] == decoder)]
        vals.append(float(s[col].mean()))
    return vals

p_best = [
    float(sc_df[(sc_df["rate"] == 256) & (sc_df["codec"] == "Indep-PhaseAware-Deployable") & (sc_df["decoder"] == "raft")]["nocc_raw_mse"].mean()),
    float(sc_df[(sc_df["rate"] == 512) & (sc_df["codec"] == "Indep-PhaseAware-Deployable") & (sc_df["decoder"] == "direct")]["nocc_cal_mse"].mean()),
    float(sc_df[(sc_df["rate"] == 1024) & (sc_df["codec"] == "Indep-PhaseAware-Deployable") & (sc_df["decoder"] == "direct")]["nocc_cal_mse"].mean()),
]
j_raft = scene_mean("Joint-Stereo-PVQ", "raft", "nocc_cal_mse")
d_raft = scene_mean("DispComp-Pred-PVQ", "raft", "nocc_raw_mse")
d_field = scene_mean("DispComp-Pred-PVQ", "field", "nocc_raw_mse")

# --- Panel C data: R6-P2 Stage A (linearized) vs Stage B (real TUM ICP) relative gain vs ZeroFB-SourceOpt ---
# Exact R6-AUDIT verified numbers (Sec 4.2, 4.3, 5.2):
# Stage A: SourceOpt = [4.1475, 3.4962, 2.9346], Oracle = [3.6188, 3.1143, 2.6745],
#          Policy12 = [3.7202, 3.1716, 2.7063], U12 = [3.8490, 3.2554, 2.7514]
sa_src = np.array([4.1475, 3.4962, 2.9346])
sa_ora = 100.0 * (1.0 - np.array([3.6188, 3.1143, 2.6745]) / sa_src)
sa_u12 = 100.0 * (1.0 - np.array([3.8490, 3.2554, 2.7514]) / sa_src)
# Stage B Real TUM ICP gains vs best pooled ZeroFB (and matched-layout Oracle vs SourceOpt from R6-AUDIT Sec 5.2):
sb_ora_matched = np.array([-19.094, -15.116, 1.128])
sb_u12 = np.array([-5.773, -9.182, -8.866])

# --- Panel D data: R6-AUDIT Sec 5.4 Oracle vs SourceOpt Mechanism Forensics ---
# At 256, 512, 1024 bits:
# Predicted linearized posterior trace reduction (Oracle vs SourceOpt): (1 - ora/src)*100
pred_trace_gain = 100.0 * (1.0 - np.array([0.2756, 0.1837, 0.1229]) / np.array([0.3123, 0.2087, 0.1260]))
# GT-aligned missing-map rate (%) Oracle vs SourceOpt (R6-AUDIT Sec 5.4):
gt_miss_ora = np.array([8.07, 6.56, 5.33])
gt_miss_src = np.array([4.50, 5.06, 5.23])
# ICP failure rate (%) Oracle vs SourceOpt (R6-AUDIT Sec 4.3):
fail_ora = np.array([9.67, 4.33, 2.00])
fail_src = np.array([4.33, 2.67, 2.33])

fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6))
plt.subplots_adjust(left=0.075, right=0.97, top=0.90, bottom=0.09, wspace=0.25, hspace=0.38)

fig.suptitle(
    "Round 6 Audited Diagnosis: Real Geometric Mechanisms vs Strong Classical Baselines & Nonlinear ICP Breakdown",
    fontsize=13.0, fontweight="bold", y=0.968
)

# ================= Panel A =================
ax = axes[0, 0]
ax.axhline(0, color="#AAAAAA", lw=1.0, ls=":")
ax.plot(phases, vae_m, marker="o", lw=2.3, ms=5.5, color=PALETTE["blue_main"], label="Frozen SD1.5 VAE (mod 140.5%, R²=0.645)")
ax.fill_between(phases, vae_m - vae_s, vae_m + vae_s, color=PALETTE["blue_main"], alpha=0.14)
ax.plot(phases, aa_m, marker="s", lw=2.1, ms=5.0, ls="--", color=PALETTE["red_strong"], label="Anti-Aliased s=8 Control (48.8% amp > 25%)")
ax.plot(phases, id_m, marker="^", lw=1.6, ms=4.5, ls=":", color=PALETTE["neutral"], label="Identity Codec (0.0% amp)")
ax.set_xticks(phases)
ax.set_xlabel("Relative Sub-Stride Phase  (d − k) mod 8  [px]")
ax.set_ylabel("Double-Centered ZNCC MSE Residual [px²]")
ax.set_title("A. R6-P1 Stage A: Phase Wave Is Real, Not VAE-Specific", loc="left", pad=8)
ax.set_ylim(-29.5, 29.5)
ax.legend(loc="upper center", ncol=1, fontsize=8.4)
ax.annotate(
    "Phase alignment k = d mod 8\nminimizes error on 32/32 bins\n(flat LPIPS 0.0615–0.0619),\nbut AA s=8 retains 48.8% (ZNCC)\n& 149.7% (RAFT) amplitude!",
    xy=(0, vae_m[0]), xytext=(1.95, -27.2),
    fontsize=8.1, color="#222222",
    bbox=dict(boxstyle="round,pad=0.32", fc="#F7F9FC", ec="#B8C7DC", lw=0.9),
    arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=1.2)
)

# ================= Panel B =================
ax = axes[0, 1]
x = np.arange(len(rates))
w = 0.19
b1 = ax.bar(x - 1.5*w, p_best, width=w, color=PALETTE["blue_main"], label="Phase-Aware P (3b charged)")
b2 = ax.bar(x - 0.5*w, j_raft, width=w, color=PALETTE["teal"], label="Joint Stereo PVQ (J / RAFT-cal)")
b3 = ax.bar(x + 0.5*w, d_raft, width=w, color=PALETTE["red_2"], label="DispComp-Pred (D / RAFT-raw)")
b4 = ax.bar(x + 1.5*w, d_field, width=w, color=PALETTE["red_strong"], label="DispComp-Pred (D / 6b field)")

for bars in (b1, b2, b3, b4):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 4.5, f"{h:.0f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels(["256 bits", "512 bits", "1,024 bits"])
ax.set_ylabel("Non-Occluded Disparity MSE [px²] (↓ better)")
ax.set_title("B. R6-P1 Stage C: Real Middlebury DEV8 (8 Scenes)", loc="left", pad=8)
ax.set_ylim(0, 385)
ax.legend(loc="upper center", ncol=2, fontsize=8.0, columnspacing=1.0, handletextpad=0.5)
ax.text(
    0.50, 0.80,
    "P loses all 3 rates (−183% / −199% / −143% vs D; 0–1/8 scenes won)\nD also improves right-view RGB MSE by 33–42% & LPIPS by 0.05–0.08",
    transform=ax.transAxes, ha="center", va="top", fontsize=7.9, color="#6A1B1A",
    bbox=dict(boxstyle="round,pad=0.28", fc="#FDF3F2", ec="#E4B4B2", lw=0.9)
)

# ================= Panel C =================
ax = axes[1, 0]
ax.axhline(0, color="#333333", lw=1.2)
ax.axhline(10.0, color=PALETTE["green_3"], lw=1.1, ls="--", alpha=0.85)
ax.text(2.44, 11.0, "G3 Gate (+10%)", color=PALETTE["green_3"], fontsize=8.0, ha="right", fontweight="bold")
w2 = 0.19
c1 = ax.bar(x - 1.5*w2, sa_ora, width=w2, color=PALETTE["green_3"], alpha=0.90, label="Stage A Lin. Oracle")
c2 = ax.bar(x - 0.5*w2, sa_u12, width=w2, color=PALETTE["teal"], alpha=0.85, label="Stage A Lin. U12 (12b)")
c3 = ax.bar(x + 0.5*w2, sb_ora_matched, width=w2, color=PALETTE["red_strong"], label="Stage B Real Oracle (Matched)")
c4 = ax.bar(x + 1.5*w2, sb_u12, width=w2, color=PALETTE["blue_main"], label="Stage B Real U12 (all 18 < 0)")

for bars in (c1, c2, c3, c4):
    for bar in bars:
        h = bar.get_height()
        va = "bottom" if h >= 0 else "top"
        off = 0.8 if h >= 0 else -1.0
        ax.text(bar.get_x() + bar.get_width()/2, h + off, f"{h:+.1f}%", ha="center", va=va, fontsize=7.6, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels(["256 bits", "512 bits", "1,024 bits"])
ax.set_ylabel("Translation RMSE Gain vs ZeroFB [%] (↑ better)")
ax.set_title("C. R6-P2: Linearized Theory vs Real TUM ICP Sign Flip", loc="left", pad=8)
ax.set_ylim(-25.5, 27.5)
ax.legend(loc="upper center", ncol=2, fontsize=8.0, columnspacing=1.0, handletextpad=0.5)

# ================= Panel D =================
ax = axes[1, 1]
w3 = 0.25
d1 = ax.bar(x - w3, pred_trace_gain, width=w3, color=PALETTE["teal"], label="Linearized Predicted Trace Reduction [%]")
d2 = ax.bar(x, gt_miss_ora - gt_miss_src, width=w3, color=PALETTE["red_strong"], label="Excess GT-Aligned Map Miss >18 cm [pp]")
d3 = ax.bar(x + w3, fail_ora - fail_src, width=w3, color=PALETTE["violet"], label="Excess Real ICP Failure Rate [pp]")

ax.axhline(0, color="#333333", lw=1.1)
for bars in (d1, d2, d3):
    for bar in bars:
        h = bar.get_height()
        va = "bottom" if h >= 0 else "top"
        off = 0.35 if h >= 0 else -0.45
        ax.text(bar.get_x() + bar.get_width()/2, h + off, f"{h:+.1f}", ha="center", va=va, fontsize=8.0, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels(["256 bits", "512 bits", "1,024 bits"])
ax.set_ylabel("Oracle − SourceOpt Shift (% or pp)")
ax.set_title("D. R6-AUDIT Forensics: Why Linearized Oracle Fails Real ICP", loc="left", pad=8)
ax.set_ylim(-2.5, 19.2)
ax.legend(loc="upper right", fontsize=8.0)
ax.annotate(
    "High-leverage linearized picks\ncut predicted trace (−11.8% at 256b)\nbut nearly DOUBLE GT map misses\n(8.07% vs 4.50%) & ICP failures\n(9.67% vs 4.33%); persists even\nwith all erased tiles restored!",
    xy=(0.0, 3.57), xytext=(1.12, 4.9),
    fontsize=7.9, color="#222222",
    bbox=dict(boxstyle="round,pad=0.3", fc="#FAF6FA", ec="#C8B2CC", lw=0.9),
    arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=1.2)
)

out_dir = WT / "rounds/R6/summary"
out_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(out_dir / "fig_R6_most_explanatory.pdf", bbox_inches="tight", pad_inches=0.06)
fig.savefig(out_dir / "fig_R6_most_explanatory.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
plt.close(fig)
print("Saved fig_R6_most_explanatory.{pdf,png} cleanly!")
