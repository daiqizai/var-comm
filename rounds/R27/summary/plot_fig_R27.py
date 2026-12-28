import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_3": "#2E7D32",
    "red_strong": "#B64342",
    "neutral": "#6E6E73",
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
    "legend.fontsize": 8.4,
    "xtick.major.width": 1.3,
    "ytick.major.width": 1.3,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

fig, axes = plt.subplots(1, 3, figsize=(16.8, 6.0), gridspec_kw={"width_ratios": [1.15, 1.05, 1.10]})
plt.subplots_adjust(left=0.052, right=0.985, top=0.72, bottom=0.15, wspace=0.27)

fig.suptitle(
    "Round 27 (Audited Law 27): Classical Interleaving Vindicated on EnCodec 24 kHz + Whisper-small.en",
    fontsize=13.4, fontweight="bold", y=0.968, color="#1A1A1A",
)
fig.text(
    0.5, 0.916,
    "Codex (--effort xhigh) audit upholds KILL_STOP-S2 (max_abs_diff = 0.0 across 1,949 checks): dispersion beats bursts 19–20/20 & refutes Free-Packet Harm 20/20",
    ha="center", va="center", fontsize=9.5, color="#4A4A4A", style="italic",
)

# ==============================================================================
# Panel (a): Monotonic WER vs Burst Length (Periodic & Markov, EVAL_OTHER 20 spk)
# ==============================================================================
ax = axes[0]
x = np.arange(4)
per_labels = ["P-1 / M-1.5\n(13–20 ms)", "P-3 / M-3\n(40 ms)", "P-9 / M-9\n(120 ms)", "P-30 / M-30\n(400 ms)"]

wer_per = np.array([11.0665, 12.4833, 12.7733, 14.0116])
wer_mkv = np.array([12.1709, 12.4833, 13.7662, 13.9335])

ax.axhline(17.3360, color=PALETTE["red_strong"], lw=1.4, ls="--", label="Base-2cb (1.5 kbps): 17.34%")
ax.axhline(9.0696, color=PALETTE["green_3"], lw=1.4, ls="-.", label="Const-4cb (3.0 kbps): 9.07%")
ax.axhline(6.9612, color=PALETTE["neutral"], lw=1.1, ls=":", label="Const-8cb (6.0 kbps): 6.96%")

ax.plot(x, wer_per, "-o", color=PALETTE["blue_main"], lw=2.3, ms=6.8, label="Arm N Periodic (exact p=1/3)", zorder=4)
ax.plot(x, wer_mkv, "--s", color=PALETTE["teal"], lw=2.2, ms=6.2, label="Arm N Markov (aperiodic)", zorder=4)

# Direct value labels without overlap
per_dy = [-0.85, 0.45, -0.95, 0.45]
mkv_dy = [0.48, -0.85, 0.45, -0.88]
for i in range(4):
    ax.text(x[i], wer_per[i] + per_dy[i], f"{wer_per[i]:.2f}%", ha="center", va="center",
            fontsize=8.3, fontweight="bold", color=PALETTE["blue_main"])
    if i != 1:  # P-3 and M-3 are both 12.48%; avoid duplicate overlap!
        ax.text(x[i], wer_mkv[i] + mkv_dy[i], f"{wer_mkv[i]:.2f}%", ha="center", va="center",
                fontsize=8.2, fontweight="bold", color="#2B6E76")
    else:
        ax.text(x[i], wer_mkv[i] - 0.85, "M-3: 12.48%", ha="center", va="center",
                fontsize=7.9, fontweight="bold", color="#2B6E76")

ax.annotate("Dispersed beats bursty\n(−2.95 pp, 20/20 spk!)",
            xy=(0.05, 11.07), xytext=(0.45, 9.75),
            fontsize=8.0, fontweight="bold", color=PALETTE["blue_main"],
            arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=1.0))

ax.set_xticks(x)
ax.set_xticklabels(per_labels, fontsize=8.8)
ax.set_xlabel("Mean Enhancement ON Run Length (p = 1/3, 3.0 kbps)")
ax.set_ylabel("Corpus WER on LibriSpeech EVAL_OTHER (%)")
ax.set_ylim(6.0, 18.6)
ax.set_xlim(-0.35, 3.45)
ax.set_title("(a) S2 Sign Reversal: Dispersion Monotonically Wins", pad=44)
ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=2, fontsize=7.6, columnspacing=0.8, handlelength=1.8)
ax.grid(axis="y", ls=":", alpha=0.4)

# ==============================================================================
# Panel (b): Speaker-Clustered Paired Contrasts + Exhaustive Leave-Out Robustness
# ==============================================================================
ax = axes[1]
contrasts = [
    "P-1 − P-30\n(20/20 better)",
    "P-3 − P-30\n(19/20 better)",
    "M-1.5 − M-30\n(16/20 better)",
    "M-3 − M-30\n(16/20 better)",
    "P-1 − Base2\n(20/20 helped)",
    "M-1.5 − Base2\n(20/20 helped)",
]
pts = np.array([-2.9451, -1.5283, -1.7626, -1.4502, -6.2695, -5.1651])
lo  = np.array([-3.7962, -2.2458, -2.4465, -2.1419, -8.8503, -7.3258])
hi  = np.array([-2.1870, -0.9550, -1.0510, -0.7675, -4.3629, -3.4200])
cols = [PALETTE["blue_main"], PALETTE["blue_secondary"], PALETTE["teal"], PALETTE["teal"], PALETTE["green_3"], PALETTE["green_3"]]

y = np.arange(len(contrasts))
ax.axvspan(1.5, 2.6, color="#FDECEC", alpha=0.65, zorder=0)
ax.axvline(0.0, color="#222222", lw=1.2, ls="-", zorder=1)
ax.axvline(1.5, color=PALETTE["red_strong"], lw=1.2, ls="--", zorder=1)
ax.text(1.62, 4.75, "S2 gate\n(≥+1.5/2.0)", ha="left", va="center", fontsize=7.6, color=PALETTE["red_strong"], fontweight="bold")

for i in range(len(contrasts)):
    ax.barh(y[i], pts[i], height=0.56, color=cols[i], alpha=0.88, edgecolor="white", lw=0.6, zorder=3)
    ax.errorbar(pts[i], y[i], xerr=[[pts[i] - lo[i]], [hi[i] - pts[i]]],
                fmt="none", ecolor="#1A1A1A", elinewidth=1.4, capsize=3.2, zorder=4)
    ax.text(lo[i] - 0.16, y[i], f"{pts[i]:+.2f}", ha="right", va="center", fontsize=8.1, fontweight="bold", color=cols[i])

ax.text(
    0.02, 0.025,
    "Audited Robustness (0/4,464 max-len):\n"
    "• All 190 leave-2-spk & 7,140 leave-2-utt\n"
    "  exclusions remain strictly < 0 pp\n"
    "• Matched-rate Markov subset stays < 0",
    transform=ax.transAxes, ha="left", va="bottom", fontsize=7.5, color="#222222", linespacing=1.16,
    bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=PALETTE["neutral_light"], lw=1.0, alpha=0.97),
)

ax.set_yticks(y)
ax.set_yticklabels(contrasts, fontsize=8.4)
ax.invert_yaxis()
ax.set_ylim(7.55, -0.55)
ax.set_xlim(-10.5, 2.95)
ax.set_xlabel("Paired Δ Corpus WER (pp; < 0 favors dispersion)")
ax.set_title("(b) Paired 95% CIs & Exhaustive Leave-Out Checks", pad=44)
ax.grid(axis="x", ls=":", alpha=0.4)

# ==============================================================================
# Panel (c): Post-Kill S3 Diagnostics — Real Edge Transients vs Arm N/W WER
# ==============================================================================
ax = axes[2]
cats = ["P-1\n(13.3/26.7 ms)", "P-30\n(400/800 ms)"]
xc = np.arange(2)
w = 0.34
arm_n = np.array([11.0665, 14.0116])
arm_w = np.array([11.3119, 13.4315])

bn = ax.bar(xc - w/2, arm_n, width=w, color=PALETTE["blue_main"], label="Arm N (Native EnCodec latent)", edgecolor="white", lw=0.7)
bw = ax.bar(xc + w/2, arm_w, width=w, color=PALETTE["amber"], label="Arm W (5 ms Hann dual-stream)", edgecolor="white", lw=0.7)

ax.axhline(13.8777, color=PALETTE["violet"], lw=1.3, ls=":", label="Quasi-static mix: ⅔(2cb)+⅓(8cb)=13.88%")

for bars, vals, col in [(bn, arm_n, PALETTE["blue_main"]), (bw, arm_w, "#B45309")]:
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.18, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=col)

ax.text(0, 9.55, "N − W: −0.25 pp\nCI [−1.17, +0.56]", ha="center", va="center", fontsize=7.9, color="#333333",
        bbox=dict(boxstyle="round,pad=0.24", fc="white", ec=PALETTE["neutral_light"], lw=0.9))
ax.text(1, 9.55, "N − W: +0.58 pp\nCI [−0.13, +1.16]", ha="center", va="center", fontsize=7.9, color="#333333",
        bbox=dict(boxstyle="round,pad=0.24", fc="white", ec=PALETTE["neutral_light"], lw=0.9))

ax.text(
    0.50, 0.03,
    "POST_KILL_DIAGNOSTIC_ONLY (Audited):\n"
    "• Edge [0–40 ms] vs steady [100–300 ms] (20/20):\n"
    "  LSD +1.650 dB [+1.58, +1.72], RMS +70.6%\n"
    "• Arm W still favors P-1 (−2.12 pp, 19/20)\n"
    "• Corpus DiD −0.83 pp [−1.60, −0.03] (macro CI crosses 0;\n"
    "  Arm M & S4 NOT_RUN → mechanism causal claims withheld)",
    transform=ax.transAxes, ha="center", va="bottom", fontsize=7.4, color="#222222", linespacing=1.18,
    bbox=dict(boxstyle="round,pad=0.28", fc="#FFFBF0", ec=PALETTE["amber"], lw=1.0, alpha=0.96),
)

ax.set_xticks(xc)
ax.set_xticklabels(cats, fontsize=9.0)
ax.set_ylabel("Corpus WER on EVAL_OTHER (%)")
ax.set_ylim(5.4, 15.6)
ax.set_xlim(-0.55, 1.55)
ax.set_title("(c) Post-Kill S3: Edge Transients vs Dual-Stream W", pad=44)
ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=1, fontsize=7.8)
ax.grid(axis="y", ls=":", alpha=0.4)

fig.text(
    0.052, 0.020,
    "Data: LibriSpeech EVAL_OTHER (20 spk / 120 utt; 4,464 full-precision float64 rows; 0/18 locked holdouts & 0 reserved dev-other bytes downloaded). Total charge 697.54/720 s (stage/reserved-VRAM breaches disclosed in R27 audit).",
    fontsize=8.0, color="#555555",
)

out_dir = Path(__file__).resolve().parent
out_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(out_dir / "fig_R27_most_explanatory.png", dpi=300)
fig.savefig(out_dir / "fig_R27_most_explanatory.pdf")
plt.close(fig)
print("Saved fig_R27_most_explanatory.{png,pdf} cleanly.")
