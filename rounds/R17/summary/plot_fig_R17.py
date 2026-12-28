import os
os.environ.setdefault("MPLCONFIGDIR", "$SEMCOM_CACHE_DIR/mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import numpy as np
from pathlib import Path

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_1": "#DDF3DE",
    "green_2": "#AADCA9",
    "green_3": "#8BCF8B",
    "green_dark": "#2D7A4F",
    "red_1": "#F6CFCB",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral": "#CFCECE",
    "dark_gray": "#4A4A4A",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "amber": "#C97A16",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial", "sans-serif"],
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.linewidth": 1.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 9.3,
    "ytick.labelsize": 9.5,
    "legend.frameon": False,
    "legend.fontsize": 8.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.2), gridspec_kw={"width_ratios": [1.18, 1.0, 1.15]})
plt.subplots_adjust(left=0.055, right=0.985, top=0.84, bottom=0.19, wspace=0.29)

# ------------------------------------------------------------------
# Panel (a): 5th-View E_geo at Equal 16,572 B (Submitted 25% vs Dense 1% Max-Overlap)
# ------------------------------------------------------------------
ax = axes[0]
methods = [
    "PaidAdaptive6\nRS(5,3)",
    "Joint\n8b RS(5,4)",
    "Masked-\nPartner",
    "No-Parity\nOwnVis",
    "Hybrid7\n(3+4b)",
    "Global6\nRS(5,3)",
]
# Audited values (exact from R17-AUDIT & pilot_summary.json)
sub_clean = [8.9509, 9.5284, 9.5284, 9.5284, 16.5544, 23.4841]
sub_forced = [8.9509, 10.0350, 10.0217, 11.9586, 16.6560, 23.4841]

x = np.arange(len(methods))
w = 0.36
clean_colors = [PALETTE["green_2"], PALETTE["blue_secondary"], PALETTE["blue_secondary"], PALETTE["blue_secondary"], PALETTE["blue_secondary"], PALETTE["red_2"]]
forced_colors = [PALETTE["green_dark"], PALETTE["blue_main"], PALETTE["blue_main"], PALETTE["blue_main"], PALETTE["blue_main"], PALETTE["red_strong"]]
b1 = ax.bar(x - w/2, sub_clean, width=w, color=clean_colors, edgecolor="white", linewidth=0.8)
b2 = ax.bar(x + w/2, sub_forced, width=w, color=forced_colors, edgecolor="white", linewidth=0.8)

# Overlay Dense 1% Max-Overlap (91.2% multi-source coverage) exact markers for PaidAdaptive6 & Joint & Masked
dense_x = [0, 1, 2]
dense_clean = [5.5361, 6.1668, 6.1668]
dense_forced = [5.5361, 6.4087, 6.4335]
ax.scatter(np.array(dense_x) - w/2, dense_clean, marker="D", s=40, color="#111111", zorder=5)
ax.scatter(np.array(dense_x) + w/2, dense_forced, marker="o", s=46, facecolor=PALETTE["amber"], edgecolor="#111111", linewidth=0.9, zorder=6)

# Annotate key forced bars cleanly
for idx, val in enumerate(sub_forced):
    ax.text(x[idx] + w/2, val + 0.45, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold" if idx in (0, 1, 5) else "normal",
            color=PALETTE["green_dark"] if idx == 0 else (PALETTE["red_strong"] if idx == 5 else "#222222"))

# Annotate dense forced contrast cleanly in open white space above bars 0-2
ax.annotate("Dense 1% Max-Overlap:\n5.54% vs 6.41% (−0.87 pp)",
            xy=(0 + w/2, 5.95), xytext=(0.05, 14.3),
            fontsize=8.0, fontweight="bold", color=PALETTE["green_dark"],
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#F4FBF5", edgecolor=PALETTE["green_dark"], linewidth=0.9),
            arrowprops=dict(arrowstyle="->", color=PALETTE["green_dark"], lw=1.2, connectionstyle="arc3,rad=0.14"))

ax.set_xticks(x)
ax.set_xticklabels(methods, fontsize=8.4)
ax.set_ylabel("5th-View Geometry Error $E_{\\mathrm{geo}}$ (%) ↓")
ax.set_ylim(0, 27.8)
ax.set_title("(a) Equal-Wire 16,572 B: Adaptive 6b RS(5,3) Wins Both")
legend_handles_a = [
    Patch(facecolor=PALETTE["blue_secondary"], label="Submitted (25%): Clean (light)"),
    Patch(facecolor=PALETTE["blue_main"], label="Submitted (25%): Forced 2-Loss (dark)"),
    Patch(facecolor=PALETTE["green_dark"], label="PaidAdaptive6-RS(5,3) (Wins Both)"),
    Line2D([0], [0], marker="D", color="w", markerfacecolor="#111111", markersize=6.5, label="Dense 1% Max-Overlap: Clean"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor=PALETTE["amber"], markeredgecolor="#111111", markersize=6.8, label="Dense 1% Max-Overlap: Forced"),
]
ax.legend(handles=legend_handles_a, loc="upper left", ncol=1, fontsize=7.6, handletextpad=0.45, labelspacing=0.25)
ax.grid(axis="y", linestyle="--", alpha=0.28)

# ------------------------------------------------------------------
# Panel (b): Mechanism Forensics — S4 Zero-Support Gain & Tie-Break Audit
# ------------------------------------------------------------------
ax = axes[1]
cats = [
    "Submitted (25%)\nRaw Exact",
    "Submitted (25%)\nTie-Corrected",
    "Dense 1% Max\nRaw Exact",
    "Dense 1% Max\nTie-Corrected",
    "Dense 1% Max\nValid ≤3% (Tie-Fix)",
]
vals = [-0.8953, -0.0037, 0.4472, 0.4259, 0.5579]
colors_b = [PALETTE["red_strong"], PALETTE["neutral"], PALETTE["blue_secondary"], PALETTE["blue_main"], PALETTE["teal"]]
y_pos = np.arange(len(cats))

bars_b = ax.barh(y_pos, vals, height=0.54, color=colors_b, edgecolor="white", linewidth=0.8)
ax.axvline(0.0, color="#222222", linewidth=1.1)
ax.axvline(5.0, color=PALETTE["red_strong"], linestyle="--", linewidth=1.6, label="Preregistered S4 Gate (+5.0 pp)")

for idx, v in enumerate(vals):
    if v < -0.1:
        ax.text(v - 0.12, y_pos[idx], f"{v:+.3f} pp", ha="right", va="center", fontsize=8.4, fontweight="bold", color=PALETTE["red_strong"])
    else:
        ax.text(max(v, 0.0) + 0.14, y_pos[idx], f"{v:+.3f} pp", ha="left", va="center", fontsize=8.4, fontweight="bold",
                color="#222222" if idx != 4 else PALETTE["teal"])

ax.annotate("241/245 (98.4%) of −0.90 pp\nwas Masked-B tie-break artifact",
            xy=(-0.45, 0.0), xytext=(0.60, 0.10),
            fontsize=7.9, color=PALETTE["red_strong"],
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF5F5", edgecolor=PALETTE["red_strong"], linewidth=0.8),
            arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=1.1))

ax.annotate("Real positive coupling exists,\nbut 11.7× below S4 gate",
            xy=(1.55, 3.0), xytext=(2.15, 2.30),
            fontsize=7.9, color=PALETTE["blue_main"],
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#F2F6FC", edgecolor=PALETTE["blue_main"], linewidth=0.8),
            arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=1.1, connectionstyle="arc3,rad=-0.12"))

ax.set_yticks(y_pos)
ax.set_yticklabels(cats, fontsize=8.5)
ax.invert_yaxis()
ax.set_xlabel("Joint − Masked Zero-Support Gain (pp) ↑")
ax.set_xlim(-2.60, 5.75)
ax.set_title("(b) S4 Forensics: Tie-Break Defect & 11.7× Shortfall")
ax.legend(loc="lower right", fontsize=8.0)
ax.grid(axis="x", linestyle="--", alpha=0.28)

# ------------------------------------------------------------------
# Panel (c): Exact Analytical Phase Boundary R_crit = 1.03^124 = 39.07
# ------------------------------------------------------------------
ax = axes[2]
R = np.geomspace(1.5, 320.0, 400)
err6 = (R ** (1.0 / (2 * 62)) - 1.0) * 100.0
err7 = (R ** (1.0 / (2 * 126)) - 1.0) * 100.0
err8 = (R ** (1.0 / (2 * 254)) - 1.0) * 100.0
R_crit = 1.03 ** 124  # 39.0675218

ax.axvspan(1.5, R_crit, color=PALETTE["green_1"], alpha=0.55, label="Adaptive 6b RS(5,3) <3% Regime ($R < 39.07$)")
ax.plot(R, err6, color=PALETTE["green_dark"], linewidth=2.4, label="6-bit Adaptive + RS(5,3) ($R^{1/124}-1$)")
ax.plot(R, err7, color=PALETTE["violet"], linewidth=1.8, linestyle="-.", label="7-bit Hybrid ($R^{1/252}-1$)")
ax.plot(R, err8, color=PALETTE["blue_main"], linewidth=1.8, linestyle=":", label="8-bit + RS(5,4) ($R^{1/508}-1$)")

ax.axhline(3.0, color=PALETTE["red_strong"], linestyle="--", linewidth=1.4, label="3% Geometry Error Threshold")
ax.axvline(R_crit, color=PALETTE["green_dark"], linestyle="--", linewidth=1.3)

pts = [
    (2.8216, 0.8400, "pipes Max-Overlap\n(R=2.82, 0.84%)", (1.65, 1.55), PALETTE["green_dark"]),
    (4.7917, 1.2716, "pipes Submitted\n(R=4.79, 1.27%)", (2.30, 2.38), PALETTE["blue_main"]),
    (28.1246, 2.7274, "pipes All-14 Raw\n(R=28.12, 2.73%)", (5.8, 3.55), PALETTE["amber"]),
    (256.0, 4.5734, "Global 0.25–64m\n(R=256, 4.57%)", (66.0, 5.00), PALETTE["red_strong"]),
]
for rx, ey, txt, xy_txt, col in pts:
    ax.scatter([rx], [ey], s=55, color=col, edgecolor="#111111", linewidth=0.9, zorder=6)
    ax.annotate(txt, xy=(rx, ey), xytext=xy_txt, fontsize=7.7, fontweight="bold", color=col,
                bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="none", alpha=0.82),
                arrowprops=dict(arrowstyle="->", color=col, lw=1.0))

ax.text(44.5, 2.25, "$R_{\\mathrm{crit}} = 1.03^{124} = 39.07$", fontsize=8.2, fontweight="bold", color=PALETTE["green_dark"],
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F4FBF5", edgecolor=PALETTE["green_dark"], linewidth=0.8))

ax.set_xscale("log")
ax.set_xlim(1.5, 340.0)
ax.set_ylim(0.0, 5.80)
ax.set_xlabel("Source Scene Depth Ratio $R = d_{\\max}/d_{\\min}$ (log scale)")
ax.set_ylabel("Worst-Case Quantization Error $\\epsilon_{\\max}$ (%) ↓")
ax.set_title("(c) Law 17 Phase Boundary: Why Paid Adaptive 6b Dominates")
ax.legend(loc="upper left", fontsize=7.4, handlelength=1.7, labelspacing=0.22)
ax.grid(True, which="major", linestyle="--", alpha=0.28)

fig.suptitle(
    "Round 17 (R17-P1 · ETH3D pipes): Visibility-Parity Coupling Exists Under Dense Overlap (+0.43 pp), "
    "Yet Paid Range-Adaptive 6-bit RS(5,3) Dominates Whenever $d_{\\max}/d_{\\min} < 39.07$",
    fontsize=12.0, fontweight="bold", y=0.965, color="#111111"
)

out_dir = Path("$SEMCOM_WORKTREE/rounds/R17/summary")
out_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(out_dir / "fig_R17_most_explanatory.pdf", dpi=300, bbox_inches="tight", pad_inches=0.08)
fig.savefig(out_dir / "fig_R17_most_explanatory.png", dpi=300, bbox_inches="tight", pad_inches=0.08)
plt.close(fig)
print("Saved fig_R17_most_explanatory.{pdf,png}")
