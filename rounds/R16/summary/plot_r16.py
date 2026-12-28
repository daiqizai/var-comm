import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_3": "#2E8B57",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral": "#7F8487",
    "neutral_light": "#CFCECE",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "amber": "#D97706",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 10.0,
    "axes.linewidth": 1.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 1.2,
    "ytick.major.width": 1.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.55), dpi=300)
plt.subplots_adjust(left=0.050, right=0.985, top=0.835, bottom=0.165, wspace=0.30)

# =============================================================================
# Panel (a): R16-C1 — Hysteresis Relays: In-Domain Win vs 50 Hz HAR OOD Collapse
# =============================================================================
ax = axes[0]
domains = ["WISDM 20 Hz\n(In-Domain, n=18)", "HAR Total 50 Hz\n(OOD, n=21)", "HAR Body 50 Hz\n(OOD, n=21)"]
vq_local    = [11.344, 3.462, 9.738]
vq_stateful = [8.675,  2.421, 3.982]
sc_4bit     = [12.161, 0.650, 0.993]
rank5_zoh   = [20.700, 1.425, 1.608]

x = np.arange(len(domains))
w = 0.19
b1 = ax.bar(x - 1.5*w, vq_local,    width=w, label="VQ-ThresholdLocal (state-blind, 7d)", color=PALETTE["neutral_light"], edgecolor="#1F2937", lw=0.8)
b2 = ax.bar(x - 0.5*w, vq_stateful, width=w, label="VQ-Stateful-ZeroSuffix (7d, 4.8ms)",  color=PALETTE["blue_main"],     edgecolor="#1F2937", lw=0.8)
b3 = ax.bar(x + 0.5*w, sc_4bit,     width=w, label="SC-4bit-Stride4-SQ (3d, classical)",  color=PALETTE["teal"],          edgecolor="#1F2937", lw=0.8)
b4 = ax.bar(x + 1.5*w, rank5_zoh,   width=w, label="Boundary5-ZOH (0d, 0.02ms)",          color=PALETTE["amber"],         edgecolor="#1F2937", lw=0.8)

for bars, col in [(b2, PALETTE["blue_main"]), (b3, "#0F766E")]:
    for rect in bars:
        v = rect.get_height()
        ax.text(rect.get_x() + rect.get_width()/2, v + 0.35, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=col)

ax.annotate("In-domain G3 PASS:\nVQ beats all (−23.5% local,\n−28.7% SC-4b, 18/18)",
            xy=(0 - 0.5*w, 10.1), xytext=(0.08, 23.0),
            ha="center", va="center", fontsize=7.5, color=PALETTE["blue_main"], fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.26", facecolor="#EEF4FB", edgecolor=PALETTE["blue_main"], lw=0.85),
            arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=1.1, connectionstyle="arc3,rad=0.14"))

ax.annotate("OOD G5/G7 KILL:\nSC-4bit crushes VQ\n3.7× (total) & 4.0× (body)",
            xy=(1.0 + 0.5*w, 1.85), xytext=(1.55, 13.8),
            ha="center", va="center", fontsize=7.6, color=PALETTE["red_strong"], fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.26", facecolor="#FDF2F2", edgecolor=PALETTE["red_strong"], lw=0.85),
            arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=1.1, connectionstyle="arc3,rad=-0.12"))

ax.set_xticks(x)
ax.set_xticklabels(domains, fontsize=8.3)
ax.set_ylabel("496-Relay Execution Disagreement (%)  [lower = better]", fontsize=9.5)
ax.set_title("(a) R16-C1 (KILL 3/7): Hysteresis VQ vs Classical OOD", fontsize=11.0, fontweight="bold", pad=10)
ax.set_ylim(0, 26.8)
ax.grid(axis="y", linestyle=":", alpha=0.45)
ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#E5E7EB", fontsize=7.3)

# =============================================================================
# Panel (b): R16-C2 — Gowalla PROSP96 (full [0,32]) & Auditor Stronger Tree
# =============================================================================
ax = axes[1]
methods_b = [
    "RVQ B=1\n(greedy)",
    "RVQ-Unw.\n(B=16)",
    "Reg. Tree\n(0.38 ms)",
    "RVQ B=16\n(0.64 ms)",
    "RVQ B=256\n(9.45 ms*)",
    "Audit Tree†\n(0.46 ms)"
]
vals_b = [6.313, 9.659, 2.877, 2.857, 2.645, 2.578]
cols_b = [PALETTE["neutral_light"], PALETTE["red_2"], PALETTE["teal"], PALETTE["blue_main"], PALETTE["blue_secondary"], PALETTE["green_3"]]

xb = np.arange(len(methods_b))
bars_b = ax.bar(xb, vals_b, width=0.62, color=cols_b, edgecolor="#1F2937", lw=0.85, zorder=3)
bars_b[4].set_hatch("//")

for rect, v in zip(bars_b, vals_b):
    ax.text(rect.get_x() + rect.get_width()/2, v + 0.18, f"{v:.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#111827")

ax.annotate("Internal G5 PASS:\nB=16 beats greedy (−54.7%)\n& unweighted (−70.4%)",
            xy=(1.35, 9.45), xytext=(3.65, 10.55),
            ha="center", va="center", fontsize=7.6, color="#374151", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.26", facecolor="#F9FAFB", edgecolor="#9CA3AF", lw=0.85),
            arrowprops=dict(arrowstyle="->", color="#6B7280", lw=1.0))

ax.annotate("G3 KILL: +0.67% n.s.\nvs Reg. Tree (CI crosses 0)\nAudit Tree† flips ALL & B=256\n(−10.8% / −2.6%, 20.6× faster)",
            xy=(5.0, 3.15), xytext=(3.65, 6.75),
            ha="center", va="center", fontsize=7.6, color=PALETTE["green_3"], fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.26", facecolor="#ECFDF5", edgecolor=PALETTE["green_3"], lw=0.9),
            arrowprops=dict(arrowstyle="->", color=PALETTE["green_3"], lw=1.15, connectionstyle="arc3,rad=-0.12"))

ax.set_xticks(xb)
ax.set_xticklabels(methods_b, fontsize=7.8)
ax.set_ylabel("PROSP96 SQLite Error  D × 10³  (full [0,32])", fontsize=9.5)
ax.set_title("(b) R16-C2 (KILL 3/7): Range-Aligned PROSP96 (n=96)", fontsize=11.0, fontweight="bold", pad=10)
ax.set_ylim(0, 12.1)
ax.grid(axis="y", linestyle=":", alpha=0.45)

# =============================================================================
# Panel (c): Cross-Domain Generalization Contrast (Log-Scale OOD Ratio) + R16-C3
# =============================================================================
ax = axes[2]
labels_c = [
    "C1: WISDM\n(In-Domain)",
    "C1: HAR Total\n(50 Hz OOD)",
    "C1: HAR Body\n(50 Hz OOD)",
    "C2: PROSP96\n(Audit Tree†)",
    "C2: WISDM\nAccel (OOD)",
    "C2: WISDM\nGap (OOD)"
]
ratios = [
    8.675 / 12.161,
    2.421 / 0.650,
    3.982 / 0.993,
    2.857 / 2.578,
    13.748 / 1.295,
    25.959 / 1.216,
]
cols_c = [PALETTE["blue_main"], PALETTE["red_strong"], PALETTE["red_strong"], PALETTE["green_3"], PALETTE["red_strong"], PALETTE["red_strong"]]

yc = np.arange(len(labels_c))
ax.barh(yc, ratios, height=0.56, color=cols_c, edgecolor="#1F2937", lw=0.85, zorder=3)
ax.axvline(1.0, color="#111827", linestyle="--", linewidth=1.3, zorder=4)
ax.set_xscale("log")
ax.set_xlim(0.42, 85.0)

for y_i, r in zip(yc, ratios):
    txt = f"{r:.2f}× (VQ wins)" if r < 1.0 else f"{r:.2f}× worse"
    ax.text(r * 1.14, y_i, txt, va="center", ha="left", fontsize=7.9, fontweight="bold",
            color=PALETTE["blue_main"] if r < 1.0 else "#991B1B")

ax.text(1.0, -0.58, "← VQ/RVQ better  |  Classical better →", ha="center", va="center", fontsize=7.7, color="#374151", style="italic")

ax.text(24.0, 0.85,
        "R16-C3 (KILL_NOW, 0 s):\nInfo-ordering proof:\nΔ_seq ≤ Δ_oracle\n= 0.00447 < 0.005",
        ha="center", va="center", fontsize=7.4, color="#374151",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F3F4F6", edgecolor="#6B7280", lw=0.85))

ax.set_yticks(yc)
ax.set_yticklabels(labels_c, fontsize=8.1)
ax.set_ylim(-0.85, 5.55)
ax.invert_yaxis()
ax.set_xlabel("Error Ratio: Learned VQ/RVQ ÷ Best Structural Classical (log scale)", fontsize=9.1)
ax.set_title("(c) Cycle-4 Grand Law: Learned Codebook OOD Fragility", fontsize=11.0, fontweight="bold", pad=10)
ax.grid(axis="x", linestyle=":", alpha=0.45)

fig.suptitle(
    "Round 16 (Cycle 4 Concentrated Challenge · 0 GPU-min · 0/17 Holdouts): All 3 Audited KILL — Structural Classical Coders Crush Frozen VQ/RVQ Out-of-Domain",
    fontsize=11.6, fontweight="bold", y=0.965, color="#111827"
)
fig.text(
    0.5, 0.02,
    "R16-C1 (38.2 CPU-s) & R16-C2 (59.3 CPU-s) independently audited (max diff ≤ 3.55e-15; 48.15M SQLite checks 0 errors). *B=256 exceeds 0.856 ms ceiling (11×). †Exploratory auditor parent-conditioned tree.",
    ha="center", fontsize=8.2, color="#4B5563"
)

WT = "$SEMCOM_WORKTREE"
out_base = os.path.join(WT, "rounds/R16/summary/fig_R16_most_explanatory")
fig.savefig(out_base + ".pdf", bbox_inches="tight", pad_inches=0.08)
fig.savefig(out_base + ".png", dpi=300, bbox_inches="tight", pad_inches=0.08)
plt.close(fig)
print("FIG_R16_REVISED_OK")
