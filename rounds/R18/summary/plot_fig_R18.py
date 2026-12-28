import os
os.environ.setdefault("MPLCONFIGDIR", "$SEMCOM_CACHE_DIR/mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from pathlib import Path

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_1": "#DDF3DE",
    "green_2": "#AADCA9",
    "green_dark": "#2D7A4F",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral": "#9EA3A8",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "amber": "#C97A16",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial", "sans-serif"],
    "font.size": 10.2,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.2,
    "axes.linewidth": 1.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.2,
    "legend.frameon": False,
    "legend.fontsize": 8.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.3), gridspec_kw={"width_ratios": [1.15, 1.22, 0.96]})
plt.subplots_adjust(left=0.055, right=0.985, top=0.83, bottom=0.18, wspace=0.28)

# ------------------------------------------------------------------
# Panel (a): Aggregate Equal-Tile Bottleneck MAE (Protected vs Unrestricted + Oracle Floor)
# ------------------------------------------------------------------
ax = axes[0]
arms = [
    "DCT-2D\n(Adaptive)",
    "Topo-\nHeuristic",
    "Topo-CF\n(Proposed)",
    "SSE-\nRank",
    "Matched-\nPerm (32)",
    "Base-\nOnly",
    "Haar-2D",
    "Direct-MST\nTree",
]
prot_vals = [0.8811, 2.6041, 2.6488, 2.6618, 2.6695, 2.6737, 2.6799, 5.2972]
unr_vals  = [0.8811, 2.2732, 2.6287, 2.3334, 2.5515, 2.6737, 2.6799, 5.2972]

y = np.arange(len(arms))
h = 0.36
prot_cols = [PALETTE["green_dark"], PALETTE["teal"], PALETTE["blue_main"], PALETTE["blue_secondary"],
             PALETTE["neutral"], PALETTE["neutral"], PALETTE["violet"], PALETTE["red_strong"]]
unr_cols  = [PALETTE["green_2"], "#8DC6CE", "#6C9BD1", "#98BCE3",
             "#D0D3D6", "#D0D3D6", "#C89FC2", PALETTE["red_2"]]

ax.barh(y - h/2, prot_vals, height=h, color=prot_cols, edgecolor="white", linewidth=0.7)
ax.barh(y + h/2, unr_vals,  height=h, color=unr_cols,  edgecolor="white", linewidth=0.7, hatch="//")

oracle_floor = 2.4835
ax.axvline(oracle_floor, color=PALETTE["amber"], linestyle="--", linewidth=1.8, zorder=5)
ax.annotate("Exact 896-Block\nOracle Floor\n2.483 m\n(92.9% irreducible)",
            xy=(oracle_floor + 0.03, 0.55), xytext=(3.88, 0.85),
            fontsize=7.8, fontweight="bold", color=PALETTE["amber"], va="center",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF9EE", edgecolor=PALETTE["amber"], linewidth=0.85),
            arrowprops=dict(arrowstyle="->", color=PALETTE["amber"], lw=1.2))

for idx, (pv, uv) in enumerate(zip(prot_vals, unr_vals)):
    if idx == 0:
        ax.text(pv + 0.08, y[idx], "0.881 m\n(3.01× better)", va="center", fontsize=8.0, fontweight="bold", color=PALETTE["green_dark"])
    elif idx == 7:
        ax.text(pv - 0.14, y[idx], "5.30 m", va="center", ha="right", fontsize=8.2, fontweight="bold", color="white")
    elif idx in (1, 2, 3):
        ax.text(max(pv, uv) + 0.08, y[idx] - 0.02, f"{pv:.2f} / {uv:.2f} m", va="center", fontsize=7.9,
                fontweight="bold" if idx == 2 else "normal",
                color=PALETTE["blue_main"] if idx == 2 else "#222222")
    else:
        ax.text(max(pv, uv) + 0.08, y[idx], f"{pv:.2f} m", va="center", fontsize=7.9, color="#444444")

ax.set_yticks(y)
ax.set_yticklabels(arms, fontsize=8.4)
ax.invert_yaxis()
ax.set_xlim(0, 6.05)
ax.set_xlabel("Equal-Tile Mean Bottleneck MAE (m) ↓")
ax.set_title("(a) Equal-Wire 10,320 B: DCT-2D Beats Unlimited Oracle")
legend_a = [
    Patch(facecolor=PALETTE["blue_main"], label="Protected (solid)"),
    Patch(facecolor="#6C9BD1", hatch="//", edgecolor="white", label="Unrestricted (hatched)"),
    Patch(facecolor=PALETTE["green_dark"], label="DCT-2D winner (6/6)"),
]
ax.legend(handles=legend_a, loc="center right", bbox_to_anchor=(0.99, 0.44), fontsize=7.7, handletextpad=0.45, labelspacing=0.28)
ax.grid(axis="x", linestyle="--", alpha=0.28)

# ------------------------------------------------------------------
# Panel (b): Per-Tile Breakdown Across 6 Geographically Disjoint DEV Tiles
# ------------------------------------------------------------------
ax = axes[1]
tiles = [
    "N39W106\nCO Rockies",
    "N38W107\nSan Juan",
    "N44W111\nMT Rockies",
    "N46E008\nSwiss Alps",
    "N36W112*\nGrand Cyn",
    "N35E139*\nMt. Fuji",
]
base_t   = [2.7579, 2.6073, 1.0181, 7.3148, 0.7455, 1.5984]
cf_t     = [2.7244, 2.6073, 1.0043, 7.2135, 0.7455, 1.5981]
oracle_t = [2.7160, 2.5261, 0.9881, 6.4161, 0.7306, 1.5239]
dct_t    = [0.7777, 0.7289, 0.4343, 2.2671, 0.3180, 0.7607]

x = np.arange(len(tiles))
w = 0.20
ax.bar(x - 1.5*w, base_t,   width=w, color=PALETTE["neutral"],    edgecolor="white", linewidth=0.6, label="Base-Only")
ax.bar(x - 0.5*w, cf_t,     width=w, color=PALETTE["blue_main"],  edgecolor="white", linewidth=0.6, label="Topo-CF (45 blks)")
ax.bar(x + 0.5*w, oracle_t, width=w, color=PALETTE["amber"],      edgecolor="white", linewidth=0.6, label="896-Blk Exact Oracle")
ax.bar(x + 1.5*w, dct_t,    width=w, color=PALETTE["green_dark"], edgecolor="white", linewidth=0.6, label="DCT-2D (1.00 bpp)")

# Vertical separator between Ordinary (4) and Transfer Stratum (2)
ax.axvline(3.5, color="#555555", linestyle=":", linewidth=1.3)
ax.text(1.75, 8.62, "Ordinary Mountain Stratum (4)", ha="center", va="top", fontsize=8.2, fontweight="bold", color="#333333")
ax.text(4.55, 8.62, "Transfer (*)\nStratum (2)", ha="center", va="top", fontsize=8.2, fontweight="bold", color=PALETTE["teal"])

# Annotate Swiss Alps (biggest relief) and DCT values cleanly
for i, dv in enumerate(dct_t):
    ax.text(x[i] + 1.5*w, dv + 0.14, f"{dv:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=PALETTE["green_dark"])
ax.text(x[3] - 0.5*w, cf_t[3] + 0.15, "7.21", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=PALETTE["blue_main"])
ax.text(x[3] + 0.5*w, oracle_t[3] + 0.15, "6.42", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=PALETTE["amber"])

ax.set_xticks(x)
ax.set_xticklabels(tiles, fontsize=8.1)
ax.set_ylabel("Protected Bottleneck MAE (m) ↓")
ax.set_ylim(0, 8.95)
ax.set_title("(b) 6/6 Disjoint Tiles: DCT-2D Crushes Oracle & Topo-CF")
ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.90), fontsize=7.6, handletextpad=0.4, labelspacing=0.24)
ax.grid(axis="y", linestyle="--", alpha=0.28)

# ------------------------------------------------------------------
# Panel (c): Rate Scaling (0.50 vs 1.00 bpp) & Sparse-Probe Collapse
# ------------------------------------------------------------------
ax = axes[2]
rates = np.array([0.50, 1.00])
base_r = np.array([6.1027, 2.6737])
heur_r = np.array([5.9392, 2.6041])
dct_r  = np.array([1.3137, 0.8811])

ax.plot(rates, base_r, marker="s", markersize=7, linewidth=2.0, linestyle="--", color=PALETTE["neutral"], label="Base-Only (32² / 64²)")
ax.plot(rates, heur_r, marker="^", markersize=7, linewidth=2.2, color=PALETTE["teal"], label="Topo-Heuristic (41 / 45 blks)")
ax.plot(rates, dct_r,  marker="o", markersize=7.5, linewidth=2.6, color=PALETTE["green_dark"], label="DCT-2D (LZMA)")

ax.scatter([1.00], [2.6488], marker="D", s=58, color=PALETTE["blue_main"], edgecolor="#111111", linewidth=0.8, zorder=6, label="Topo-CF (1.00 bpp)")
ax.scatter([1.00], [2.4835], marker="*", s=110, color=PALETTE["amber"], edgecolor="#111111", linewidth=0.7, zorder=7, label="896-Blk Oracle (1.00 bpp)")

ax.annotate("4.52× lower at 0.50 bpp\n(1.31 vs 5.94 m)",
            xy=(0.505, 1.38), xytext=(0.59, 1.90),
            fontsize=7.9, fontweight="bold", color=PALETTE["green_dark"],
            bbox=dict(boxstyle="round,pad=0.24", facecolor="#F4FBF5", edgecolor=PALETTE["green_dark"], linewidth=0.85),
            arrowprops=dict(arrowstyle="->", color=PALETTE["green_dark"], lw=1.2, connectionstyle="arc3,rad=-0.12"))

ax.text(0.515, 6.26, "6.10 m", fontsize=8.0, color="#555555", fontweight="bold")
ax.text(0.495, 5.42, "5.94 m", fontsize=8.0, color=PALETTE["teal"], fontweight="bold")
ax.text(0.985, 0.35, "0.88 m", fontsize=8.2, color=PALETTE["green_dark"], fontweight="bold", ha="right")

# Compact forensic box in completely open mid-left space below the slope and above green callout
ax.text(0.445, 3.65,
        "Forensic Audit Facts:\n• 95.2% blocks: 0 CF score\n• N35E139 Greedy: −41.5%\n  sender → 0/26,364 recv Δ\n• $|h_X-h_{\\hat X}| \\leq \\|X-\\hat X\\|_\\infty$",
        fontsize=7.3, color="#222222", va="center",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#F6F8FB", edgecolor=PALETTE["blue_secondary"], linewidth=0.8))

ax.set_xticks([0.50, 1.00])
ax.set_xticklabels(["0.50 bpp\n(4,096 B)", "1.00 bpp\n(8,192 B)"], fontsize=8.8)
ax.set_xlim(0.42, 1.08)
ax.set_ylim(0.0, 7.10)
ax.set_xlabel("Source Bitrate")
ax.set_ylabel("Equal-Tile Bottleneck MAE (m) ↓")
ax.set_title("(c) Half-Rate Dominance & Probe Sparsity")
ax.legend(loc="upper right", fontsize=7.4, handlelength=1.7, labelspacing=0.22)
ax.grid(True, linestyle="--", alpha=0.28)

fig.suptitle(
    "Round 18 (R18-P1 · AWS SRTM1 DEV6): Smooth-Field DCT-2D (0.881 m) Crushes Both Topological Block Selection (2.649 m) "
    "and the Infinite-Budget 896-Block Oracle (2.483 m) by 2.82×–3.01×",
    fontsize=11.6, fontweight="bold", y=0.965, color="#111111"
)

out_dir = Path("$SEMCOM_WORKTREE/rounds/R18/summary")
out_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(out_dir / "fig_R18_most_explanatory.pdf", dpi=300, bbox_inches="tight", pad_inches=0.08)
fig.savefig(out_dir / "fig_R18_most_explanatory.png", dpi=300, bbox_inches="tight", pad_inches=0.08)
plt.close(fig)
print("Saved fig_R18_most_explanatory.{pdf,png}")
