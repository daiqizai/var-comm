import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_1": "#DDF3DE", "green_2": "#AADCA9", "green_3": "#8BCF8B",
    "red_1": "#F6CFCB", "red_2": "#E9A6A1", "red_strong": "#B64342",
    "neutral": "#7F8487", "neutral_light": "#CFCECE",
    "teal": "#42949E", "violet": "#9A4D8E", "amber": "#D97706",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 10.2,
    "axes.linewidth": 1.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 1.2,
    "ytick.major.width": 1.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

WT = "$SEMCOM_WORKTREE"
S = json.load(open(os.path.join(WT, "experiments/R15-P1_sql_session_coding/summary.json")))
M = S["means"]

JOINT_RVQ_D = 0.002303065514
JOINT_RVQ_E = 0.418455912

fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.35), dpi=300)
plt.subplots_adjust(left=0.055, right=0.985, top=0.835, bottom=0.16, wspace=0.31)

# =============================================================================
# Panel (a): Reconstruction vs SQLite Execution Pareto Inversion (96 DEV users)
# =============================================================================
ax = axes[0]
pts = [
    ("SQ4-ReconOpt",       M["SQ4-ReconOpt"]["E_u"],      M["SQ4-ReconOpt"]["D_u"]*1e3,      PALETTE["red_strong"],     "o", (9, -3)),
    ("GapMAE-240",         M["GapMAE-240"]["E_u"],        M["GapMAE-240"]["D_u"]*1e3,        PALETTE["red_2"],          "o", (9, -3)),
    ("MagWeight-SQ",       M["MagWeight-SQ"]["E_u"],      M["MagWeight-SQ"]["D_u"]*1e3,      PALETTE["neutral"],        "s", (9, -4)),
    ("SQ4-MaxOpt",         M["SQ4-MaxOpt"]["E_u"],        M["SQ4-MaxOpt"]["D_u"]*1e3,        PALETTE["neutral"],        "s", (-28, 10)),
    ("RiceDPCM-64",        M["RiceDPCM-64"]["E_u"],       M["RiceDPCM-64"]["D_u"]*1e3,       PALETTE["neutral"],        "^", (9, -3)),
    ("CausalRVQ (greedy)", M["CausalRVQ-64"]["E_u"],      M["CausalRVQ-64"]["D_u"]*1e3,      PALETTE["violet"],         "D", (10, 4)),
    ("Local-240",          M["Local-240"]["E_u"],         M["Local-240"]["D_u"]*1e3,         PALETTE["blue_secondary"], "^", (11, -3)),
    ("C₀ (causal hist)",   M["C_0"]["E_u"],               M["C_0"]["D_u"]*1e3,               PALETTE["blue_main"],      "o", (10, -8)),
    ("CartesianTree-64",   M["CartesianTree-64"]["E_u"],  M["CartesianTree-64"]["D_u"]*1e3,  PALETTE["teal"],           "P", (-88, 11)),
    ("Joint-Search RVQ*",  JOINT_RVQ_E,                   JOINT_RVQ_D*1e3,                   PALETTE["amber"],          "*", (11, -4)),
]

# G5 inversion arrow: GapMAE-240 -> C_0
ax.annotate(
    "", xy=(M["C_0"]["E_u"] - 0.02, M["C_0"]["D_u"]*1e3 + 0.55),
    xytext=(M["GapMAE-240"]["E_u"] - 0.02, M["GapMAE-240"]["D_u"]*1e3 - 0.45),
    arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=1.6, ls="--", connectionstyle="arc3,rad=0.22")
)
ax.text(0.56, 12.6, "Same 240 candidates\nG5 PASS: 94/96 joint\nE +23.6%, D −65.2%",
        fontsize=8.2, color=PALETTE["blue_main"], fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#EEF4FB", edgecolor=PALETTE["blue_main"], lw=0.85))

for name, ex, dy, col, mk, (dx, dyo) in pts:
    sz = 160 if mk == "*" else (78 if name in ("C₀ (causal hist)", "CartesianTree-64", "SQ4-ReconOpt") else 50)
    ec = "#1F2937" if mk in ("*", "P", "o", "D") else "white"
    ax.scatter(ex, dy, s=sz, color=col, marker=mk, edgecolors=ec, linewidth=0.9, zorder=5)
    fw = "bold" if name in ("C₀ (causal hist)", "CartesianTree-64", "Joint-Search RVQ*", "SQ4-ReconOpt") else "normal"
    if name == "Local-240":
        ax.annotate(name, (ex, dy), xytext=(0.76, 4.75), textcoords="data",
                    fontsize=8.0, color="#1F2937",
                    arrowprops=dict(arrowstyle="-", color="#9CA3AF", lw=0.8), zorder=6)
    elif name == "CausalRVQ (greedy)":
        ax.annotate(name, (ex, dy), xytext=(0.64, 5.95), textcoords="data",
                    fontsize=8.0, color="#1F2937",
                    arrowprops=dict(arrowstyle="-", color="#9CA3AF", lw=0.8), zorder=6)
    else:
        ax.annotate(name, (ex, dy), xytext=(dx, dyo), textcoords="offset points",
                    fontsize=8.1, color="#111827", fontweight=fw, zorder=6)

ax.set_xlabel("Gap Reconstruction MAE  E (log₂ s)  [lower = better recon]", fontsize=9.8)
ax.set_ylabel("SQLite Session Query Error  D × 10³  [lower = better]", fontsize=9.8)
ax.set_title("(a) Recon-vs-Execution Inversion (64 bits/block)", fontsize=11.3, fontweight="bold", pad=10)
ax.set_xlim(0.14, 1.66)
ax.set_ylim(0.9, 17.8)
ax.grid(axis="both", linestyle=":", alpha=0.45)

# =============================================================================
# Panel (b): G3 & G4 Causal History Failure Decomposition
# =============================================================================
ax = axes[1]
g4f = S["G4"]["frozen"]
cats = ["Local-240\n(no hist.)", "Placebo\n(CAL donor)", "C₀\n(actual)", "CalExp-Cbar\n(CAL exp.)", "C₀\n(actual)"]
vals = [
    g4f["local"]*1e3,
    g4f["placebo"]*1e3,
    g4f["actual"]*1e3,
    M["CalExp-Cbar"]["D_u"]*1e3,
    M["C_0"]["D_u"]*1e3,
]
xs = [0.0, 1.0, 2.0, 3.35, 4.35]
cols = [PALETTE["neutral"], PALETTE["red_2"], PALETTE["blue_main"], PALETTE["violet"], PALETTE["blue_main"]]
ax.bar(xs, vals, width=0.68, color=cols, edgecolor="#1F2937", linewidth=0.9, zorder=3)

for x, v in zip(xs, vals):
    ax.text(x, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#111827")

ax.axvline(2.68, color="#9CA3AF", linestyle="--", linewidth=1.15)
ax.text(1.00, 5.56, "G4: Frozen Cross-Block", ha="center", fontsize=9.0, fontweight="bold", color="#374151")
ax.text(3.85, 5.56, "G3: Full Workload", ha="center", fontsize=9.0, fontweight="bold", color="#374151")

ax.annotate(
    "Placebo retains 70.2%\nof gain (gate ≤25%)\nActual drop 8.3% (<10%)",
    xy=(1.00, g4f["placebo"]*1e3 + 0.34), xytext=(1.00, 4.65),
    ha="center", fontsize=7.9, color=PALETTE["red_strong"], fontweight="bold",
    bbox=dict(boxstyle="round,pad=0.26", facecolor="#FDF2F2", edgecolor=PALETTE["red_strong"], lw=0.85),
    arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=1.1)
)
ax.annotate(
    "Δ = 0.230×10⁻³ (+5.5%)\n95% CI > 0, yet\n< 0.50×10⁻³ G3 gate",
    xy=(3.85, 4.28), xytext=(3.85, 4.65),
    ha="center", fontsize=7.9, color=PALETTE["violet"], fontweight="bold",
    bbox=dict(boxstyle="round,pad=0.26", facecolor="#F8F0FA", edgecolor=PALETTE["violet"], lw=0.85),
    arrowprops=dict(arrowstyle="->", color=PALETTE["violet"], lw=1.1)
)

ax.set_xticks(xs)
ax.set_xticklabels(cats, fontsize=8.2)
ax.set_ylabel("Normalized Query Error  D × 10³  [lower = better]", fontsize=9.8)
ax.set_title("(b) Causal History Fails G3 & G4 Placebo", fontsize=11.3, fontweight="bold", pad=10)
ax.set_ylim(0, 5.95)
ax.set_xlim(-0.55, 4.90)
ax.grid(axis="y", linestyle=":", alpha=0.45)

# =============================================================================
# Panel (c): Strata & Auditor Joint-Search RVQ Discovery
# =============================================================================
ax = axes[2]
strata_labels = ["Short\n(1–16)", "Medium\n(17–64)", "Long\n(65–128)", "Overall\n(8,256)"]
c0_vals   = [M["C_0"]["D_short"]*1e3, M["C_0"]["D_med"]*1e3, M["C_0"]["D_long"]*1e3, M["C_0"]["D_u"]*1e3]
tree_vals = [M["CartesianTree-64"]["D_short"]*1e3, M["CartesianTree-64"]["D_med"]*1e3, M["CartesianTree-64"]["D_long"]*1e3, M["CartesianTree-64"]["D_u"]*1e3]
c1_vals   = [M["Lookahead-C1"]["D_short"]*1e3, M["Lookahead-C1"]["D_med"]*1e3, M["Lookahead-C1"]["D_long"]*1e3, M["Lookahead-C1"]["D_u"]*1e3]

x_pos = np.arange(len(strata_labels))
w = 0.25
b1 = ax.bar(x_pos - w, c0_vals, width=w, label="C₀ (causal history)", color=PALETTE["blue_main"], edgecolor="#1F2937", lw=0.8)
b2 = ax.bar(x_pos,     tree_vals, width=w, label="CartesianTree-64 (memoryless)", color=PALETTE["teal"], edgecolor="#1F2937", lw=0.8)
b3 = ax.bar(x_pos + w, c1_vals, width=w, label="Lookahead-C1 (noncausal diag.)", color=PALETTE["neutral_light"], edgecolor="#1F2937", lw=0.8, hatch="//")

ax.axhline(JOINT_RVQ_D*1e3, color=PALETTE["amber"], linestyle="-.", linewidth=2.0, zorder=4)
ax.annotate(
    "Exploratory Joint-Search RVQ*\noverall = 2.30×10⁻³\n(−42.2% vs C₀, 72/96 users)",
    xy=(1.42, JOINT_RVQ_D*1e3 + 0.05), xytext=(1.55, 6.45),
    ha="center", va="center", fontsize=7.9, color="#B45309", fontweight="bold",
    bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFFBEB", edgecolor=PALETTE["amber"], lw=0.9),
    arrowprops=dict(arrowstyle="->", color=PALETTE["amber"], lw=1.35, connectionstyle="arc3,rad=0.10"),
    zorder=6
)

for rect, val in zip(b1, c0_vals):
    ax.text(rect.get_x() + rect.get_width()/2, val + 0.14, f"{val:.2f}", ha="center", va="bottom", fontsize=7.6, color=PALETTE["blue_main"], fontweight="bold")
for rect, val in zip(b2, tree_vals):
    y_off = 0.22 if val < 2.2 else 0.14
    ax.text(rect.get_x() + rect.get_width()/2, val + y_off, f"{val:.2f}", ha="center", va="bottom", fontsize=7.6, color="#0F766E", fontweight="bold")

ax.set_xticks(x_pos)
ax.set_xticklabels(strata_labels, fontsize=8.8)
ax.set_ylabel("Normalized Query Error  D × 10³  [lower = better]", fontsize=9.8)
ax.set_title("(c) Strata & Auditor Joint-Search RVQ Discovery", fontsize=11.3, fontweight="bold", pad=10)
ax.set_ylim(0, 10.7)
ax.grid(axis="y", linestyle=":", alpha=0.45)
ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#E5E7EB", fontsize=8.0)

fig.suptitle(
    "Round 15 (R15-P1, SNAP Gowalla SQLite · 96 DEV Users · 792,576 Intervals): KILL Upheld (3/7 Gates) — Execution-Aware Coding Crushes Recon, Not Causal History",
    fontsize=11.8, fontweight="bold", y=0.965, color="#111827"
)
fig.text(
    0.5, 0.02,
    "All causal codecs verified bit-exact at 64 payload bits / 128 wire bits per 16-gap block (0/50.7M SQLite mismatches; 0/17 locked holdouts opened). *Joint-Search RVQ is an exploratory auditor finding (same frozen CAL32 codebooks).",
    ha="center", fontsize=8.3, color="#4B5563"
)

out_base = os.path.join(WT, "rounds/R15/summary/fig_R15_most_explanatory")
fig.savefig(out_base + ".pdf", bbox_inches="tight", pad_inches=0.08)
fig.savefig(out_base + ".png", dpi=300, bbox_inches="tight", pad_inches=0.08)
plt.close(fig)
print("FIG_R15_REVISED_OK")
