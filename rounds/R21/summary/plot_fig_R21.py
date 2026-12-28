#!/usr/bin/env python3
"""Render fig_R21_most_explanatory.{pdf,png} (figures4papers publication style)."""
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
    "neutral": "#7A7A7A",
    "teal": "#2B7A83",
    "violet": "#8A4A8A",
    "amber": "#C97A16",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial", "sans-serif"],
    "font.size": 10.2,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.2,
    "axes.linewidth": 1.35,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 9.3,
    "ytick.labelsize": 9.3,
    "legend.frameon": False,
    "legend.fontsize": 8.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.95), gridspec_kw={"width_ratios": [1.08, 1.05, 1.02]})
fig.subplots_adjust(left=0.055, right=0.985, top=0.84, bottom=0.16, wspace=0.33)

# -------------------------------------------------------------------------
# Panel (a): Stratified Late Recovery Curve (Frames 7..14 = 93..200 ms, Arm A)
#            Exact audited numbers from R21_independent_audit.md Sec. 8.3
# -------------------------------------------------------------------------
ax = axes[0]
frames = np.arange(7, 15)
ms_centers = (frames + 0.5) * (1000.0 / 75.0)

all64 = np.array([0.2690, 0.2580, 0.2658, 0.2610, 0.2584, 0.2482, 0.2429, 0.2647])
pitch48 = np.array([0.03708, 0.03108, 0.02537, 0.02240, 0.02017, 0.01615, 0.01403, 0.01238])
vu8 = np.array([1.9229, 1.8728, 1.9698, 1.9503, 1.9434, 1.8860, 1.8564, 2.0415])
uv8 = np.array([0.00685, 0.00497, 0.00461, 0.00344, 0.00284, 0.00241, 0.00232, 0.00189])

ax.plot(ms_centers, vu8, "-o", color=PALETTE["red_strong"], lw=2.2, ms=5.8, label="Voiced→Unvoiced (8, 93.3% of late L)")
ax.plot(ms_centers, all64, "-s", color=PALETTE["amber"], lw=2.0, ms=5.2, label="All 64 Pooled (flat illusion)")
ax.plot(ms_centers, pitch48, "-^", color=PALETTE["blue_main"], lw=2.2, ms=6.0, label="Pitch-Switch (48, decays −67%)")
ax.plot(ms_centers, uv8, "-d", color=PALETTE["teal"], lw=1.9, ms=5.2, label="Unvoiced→Voiced (8, ≈0.002)")

ax.axhline(2.0, color="#666666", linestyle="--", lw=1.0, alpha=0.7)
ax.text(199, 2.09, "Uncorrelated noise limit L = 2(1−ρ) = 2.0", ha="right", va="bottom",
        fontsize=8.0, color="#444444", style="italic")

# Annotate exact start/end values cleanly
ax.text(102, 1.32, "VU8: 1.92 → 2.04\n(0 ms old pitch!)", ha="left", va="top",
        fontsize=8.1, color=PALETTE["red_strong"], fontweight="bold")
ax.text(152, 0.36, "Pooled: ~0.26", fontsize=8.2, color=PALETTE["amber"], fontweight="bold")
ax.text(146, 0.055, "Pitch48: 0.037 → 0.012", fontsize=8.1, color=PALETTE["blue_main"], fontweight="bold")

ax.set_yscale("log")
ax.set_ylim(0.00018, 3.8)
ax.set_xlim(96, 202)
ax.set_xlabel("Post-Recovery Time Outside Conv RF (ms)")
ax.set_ylabel("Arm A Per-Frame Normalized Error Lₖ (log)")
ax.set_title("(a) 93–200 ms Plateau Is 93.3% VU Noise")
ax.legend(loc="lower left", fontsize=7.8)
ax.grid(True, which="major", linestyle=":", alpha=0.45)

# -------------------------------------------------------------------------
# Panel (b): VU Noise Waveform Decorrelation vs Broad Spectral Preservation
#            Exact audited numbers from R21_independent_audit.md Sec. 8.4
# -------------------------------------------------------------------------
ax = axes[1]
metrics = ["Raw\nWave L", "1 − ρ\n(zero-lag)", "Time-Avg\n|STFT| Err", "16-Band\nEnvelope"]
x = np.arange(len(metrics))
w = 0.25

a_vals = [1.9284, 1.0 - 0.0104, 0.1482, 0.0444]
c_vals = [2.3546, 1.0 - (-0.0625), 0.2208, 0.1317]
d_vals = [0.1343, 1.0 - 0.9311, 0.0260, 0.0154]

ax.bar(x - w, a_vals, width=w, color=PALETTE["red_strong"], alpha=0.92, edgecolor="#222222", lw=0.75, label="Arm A (Concealed LSTM)")
ax.bar(x,     c_vals, width=w, color=PALETTE["amber"], alpha=0.92, edgecolor="#222222", lw=0.75, label="Arm C (Zero-Reset LSTM)")
ax.bar(x + w, d_vals, width=w, color=PALETTE["blue_main"], alpha=0.92, edgecolor="#222222", lw=0.75, label="Arm D (Clean Oracle Donor)")

for i in range(len(metrics)):
    ax.text(x[i] - w, a_vals[i] + 0.045, f"{a_vals[i]:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=PALETTE["red_strong"])
    ax.text(x[i],     c_vals[i] + 0.045, f"{c_vals[i]:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=PALETTE["amber"])
    ax.text(x[i] + w, d_vals[i] + 0.045, f"{d_vals[i]:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=PALETTE["blue_main"])

ax.text(0.97, 0.72,
        "S3 Pitch Gate (N=48): FAIL\n"
        "• Median excess old pitch = 0 ms\n"
        "  (95% CI [0, 5] ms; 4/48 ≥ 20 ms)\n"
        "• VU broad spectrum preserved\n"
        "  (4.4% 16-band err), but noise\n"
        "  waveform decorrelates (15/16)!",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8F9FA", edgecolor="#CCCCCC", lw=0.9))

ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.set_ylabel("Late VU (93–200 ms) Discrepancy vs Clean")
ax.set_ylim(0.0, 2.75)
ax.set_title("(b) Waveform Decorrelation ≠ Phantom Pitch")
ax.legend(loc="upper right", fontsize=8.0)
ax.grid(axis="y", linestyle=":", alpha=0.45)

# -------------------------------------------------------------------------
# Panel (c): Real LibriSpeech (N=32 Unlocked Speakers) — Late 93–200 ms Error
#            Shows Zero-Reset C Harms Late Speech & D Ties C (16/32) Overall
# -------------------------------------------------------------------------
ax = axes[2]
arms_lbl = ["Arm A\n(Concealed)", "Arm B\n(Pre-Gap)", "Arm C\n(Zero-Reset)", "Arm D\n(Clean Donor)"]
ax_x = np.arange(len(arms_lbl))
w2 = 0.36

late_L = [0.05264, 0.14680, 0.24397, 0.04704]
late_db = [3.056, 3.400, 6.690, 2.014]

ax_r = ax.twinx()
ax_r.spines["top"].set_visible(False)

b_l = ax.bar(ax_x - w2/2, late_L, width=w2, color=PALETTE["blue_main"], alpha=0.9, edgecolor="#222222", lw=0.75, label="Late Normalized L (left)")
b_db = ax_r.bar(ax_x + w2/2, late_db, width=w2, color=PALETTE["teal"], alpha=0.85, edgecolor="#222222", lw=0.75, label="Log-Spectral Dist dB (right)")

for i in range(4):
    ax.text(ax_x[i] - w2/2, late_L[i] + 0.008, f"{late_L[i]:.3f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=PALETTE["blue_main"])
    ax_r.text(ax_x[i] + w2/2, late_db[i] + 0.18, f"{late_db[i]:.2f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=PALETTE["teal"])

ax.text(0.02, 0.86,
        "Full 200 ms Speech (N=32 spks):\n"
        "• Med L: A 0.107 | C 0.104 | D 0.095\n"
        "• D vs C wins: 16/32 (50/50 tie)\n"
        "• Spk 5456 = 62.7% of mean A L\n"
        "  (quiet denom 2.5e-4)",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#F8F9FA", edgecolor="#CCCCCC", lw=0.9))

ax.set_xticks(ax_x)
ax.set_xticklabels(arms_lbl)
ax.set_ylabel("Speech 93–200 ms Raw L", color=PALETTE["blue_main"])
ax_r.set_ylabel("Speech 93–200 ms Log-Spectral Dist (dB)", color=PALETTE["teal"])
ax.set_ylim(0.0, 0.43)
ax_r.set_ylim(0.0, 11.4)
ax.set_title("(c) Real Speech: Zero-Reset Hurts Late Tail")

lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax_r.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, loc="upper center",
          bbox_to_anchor=(0.50, 1.00), ncol=2, fontsize=7.5,
          columnspacing=0.8, handletextpad=0.35)
ax.grid(axis="y", linestyle=":", alpha=0.45)

fig.suptitle("Round 21 (Law 21): Frozen EnCodec-24kHz Causal LSTM — 0 ms Phantom Pitch; Late Tail Is Unvoiced Noise Decorrelation",
             fontsize=12.6, fontweight="bold", y=0.955)

out_base = "$SEMCOM_WORKTREE/rounds/R21/summary/fig_R21_most_explanatory"
os.makedirs(os.path.dirname(out_base), exist_ok=True)
fig.savefig(out_base + ".pdf", bbox_inches="tight", pad_inches=0.06)
fig.savefig(out_base + ".png", dpi=300, bbox_inches="tight", pad_inches=0.06)
plt.close(fig)
print("Saved", out_base + ".pdf and .png")
