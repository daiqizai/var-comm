#!/usr/bin/env python3
"""Generate publication-ready Figure R13 (figures4papers style) from verified R13-REV data."""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_1": "#DDF3DE",
    "green_2": "#AADCA9",
    "green_3": "#8BCF8B",
    "red_1": "#F6CFCB",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral": "#CFCECE",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "dark": "#222222",
}

WORKTREE = "$SEMCOM_WORKTREE"
SUMMARY_JSON = os.path.join(WORKTREE, "experiments/R13-REV_counterexamples/r13_counterexamples_summary.json")
OUT_DIR = os.path.join(WORKTREE, "rounds/R13/summary")

with open(SUMMARY_JSON) as f:
    data = json.load(f)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 11,
    "axes.linewidth": 1.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 1.3,
    "ytick.major.width": 1.3,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

fig = plt.figure(figsize=(17.0, 5.1))
gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 0.98, 1.12], left=0.048, right=0.985, top=0.82, bottom=0.20, wspace=0.46)
axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])]

# --- Panel (a): Blind-3 (R13-A1 SQL) 9-byte Classical Code Dominance on Exact Mixed DB ---
ax = axes[0]
b3 = data["blind3_sql"]
labels_a = [
    "Unshifted\nPrefix 3x",
    "Exact\nSyntax Cap",
    "Proposed\nAny-2",
    "Attack A\n2x4B (8B)",
    "Attack C\nBijective\nAny-2",
    "Attack B\nShifted\nQuant 3x",
]
vals_a = [
    77.84,
    b3["p_syntax_cap"] * 100.0,
    b3["proposed_exact_mixed"] * 100.0,
    b3["attack_a_2x4B"] * 100.0,
    b3["attack_c_any2_bijective_mixed"] * 100.0,
    b3["attack_b_shifted_quant_mixed"] * 100.0,
]
colors_a = [
    PALETTE["neutral"],
    PALETTE["neutral"],
    PALETTE["blue_secondary"],
    PALETTE["teal"],
    PALETTE["red_2"],
    PALETTE["red_strong"],
]
x_a = np.arange(len(labels_a))
bars = ax.bar(x_a, vals_a, width=0.62, color=colors_a, edgecolor="#333333", linewidth=1.0, zorder=3)
ax.axhline(vals_a[2], color=PALETTE["blue_main"], linestyle="--", linewidth=1.2, alpha=0.8, zorder=2)
ax.set_ylim(68, 104.5)
ax.set_xticks(x_a)
ax.set_xticklabels(labels_a, fontsize=8.8)
ax.set_ylabel("Certified Exact SQL Return (%)", fontsize=10.5, fontweight="bold")
ax.set_title("(a) Blind-3 SQL: Classical 9B Dominance\n(Exact Mixed DB: q8=0.60, q16=0.80, p=0.30)", fontsize=10.8, fontweight="bold", pad=10)
ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)
for bar, v in zip(bars, vals_a):
    ax.text(bar.get_x() + bar.get_width() / 2.0, v + 0.8, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=PALETTE["dark"])
ax.annotate(
    "+6.30 pp\n(same 3x3B!)",
    xy=(5, 97.30),
    xytext=(3.25, 100.8),
    fontsize=8.5,
    fontweight="bold",
    color=PALETTE["red_strong"],
    ha="center",
    arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=1.2),
)

# --- Panel (b): Blind-7 Null 8-Offset Flip Inflation + Blind-4 Compact SVD Defect ---
ax = axes[1]
es = np.linspace(0.0, 0.06, 200)
p_flip = (1.0 - (1.0 - es) ** 8 - es ** 8) * 100.0
ax.plot(es * 100.0, p_flip, color=PALETTE["blue_main"], linewidth=2.4, label="Independent null: $1-(1-e)^8-e^8$", zorder=3)
ax.axhline(10.0, color=PALETTE["red_strong"], linestyle="--", linewidth=1.4, label="Blind-7 proposed gate (10%)", zorder=2)
e_mark = 1.5
pf_mark = data["blind1_6_7"]["blind7"]["p_flip_at_e015"] * 100.0
ax.scatter([e_mark], [pf_mark], color=PALETTE["red_strong"], s=65, zorder=5, edgecolor="white", linewidth=1.0)
ax.annotate(
    f"e = 1.5% -> {pf_mark:.2f}%\n(breaches 10% gate\nwith zero RVQ drift)",
    xy=(e_mark, pf_mark),
    xytext=(2.90, 13.2),
    fontsize=8.4,
    fontweight="bold",
    color=PALETTE["red_strong"],
    arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=1.2),
    bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF5F5", edgecolor=PALETTE["red_2"], lw=0.9),
)
ax.set_xlim(0, 6.0)
ax.set_ylim(0, 42.0)
ax.set_xlabel("Per-Offset Independent Error Rate e (%)", fontsize=10.5, fontweight="bold")
ax.set_ylabel("8-Offset Flip Rate P_flip (%)", fontsize=10.5, fontweight="bold")
ax.set_title("(b) Blind-7 Audio RVQ: Null Flip Inflation\n(+ 6-bit Word Label Fits 1,406 <= 1,408 b)", fontsize=10.8, fontweight="bold", pad=10)
ax.grid(True, linestyle=":", alpha=0.45, zorder=0)
ax.legend(loc="upper left", frameon=False, fontsize=8.5)

# Small clean text badge inside lower-right for Blind-4 verified SVD theorem catch
ax.text(
    5.82, 2.2,
    "Blind-4 Procrustes SVD Check:\n"
    f"Compact rank-1 err = {data['blind4_procrustes']['compact_svd_rank1_frob_err']:.3f}\n"
    f"Completed thin SVD = {data['blind4_procrustes']['thin_svd_rank1_frob_err']:.3f}",
    ha="right", va="bottom", fontsize=8.0,
    bbox=dict(boxstyle="round,pad=0.35", facecolor="#F2F6FA", edgecolor=PALETTE["blue_secondary"], lw=0.9),
)

# --- Panel (c): R13-REV Blind Review 7-Candidate Diagnostic Decomposition (0 Advance / 4 Defer / 3 Kill) ---
ax = axes[2]
cands = [
    ("Blind-5 (VAR Coupling)", 9, 5, 6, 7, "DEFER"),
    ("Blind-4 (Procrustes)", 9, 6, 7, 3, "DEFER"),
    ("Blind-1 (RGB-D Spec.)", 9, 5, 5, 4, "DEFER"),
    ("Blind-6 (Speech Dual)", 8, 6, 5, 3, "DEFER"),
    ("Blind-3 (Online SQL)", 9, 3, 1, 9, "KILL"),
    ("Blind-2 (Diff. Copy)", 8, 5, 4, 2, "KILL"),
    ("Blind-7 (Audio RVQ)", 8, 4, 3, 3, "KILL"),
]
cands_rev = cands[::-1]
y_c = np.arange(len(cands_rev))
cl = np.array([c[1] for c in cands_rev])
nv = np.array([c[2] for c in cands_rev])
ci = np.array([c[3] for c in cands_rev])
fe = np.array([c[4] for c in cands_rev])
tot = cl + nv + ci + fe

ax.barh(y_c, cl, height=0.60, color=PALETTE["blue_main"], label="Clarity /10", zorder=3)
ax.barh(y_c, nv, left=cl, height=0.60, color=PALETTE["teal"], label="Novelty /10", zorder=3)
ax.barh(y_c, ci, left=cl + nv, height=0.60, color=PALETTE["violet"], label="Causal ID /10", zorder=3)
ax.barh(y_c, fe, left=cl + nv + ci, height=0.60, color=PALETTE["green_3"], label="Feasibility /10", zorder=3)
ax.axvline(30, color=PALETTE["red_strong"], linestyle="--", linewidth=1.3, alpha=0.85, zorder=4)
ax.text(30.4, 0.08, "Advance\nbar (~30)", fontsize=8.0, color=PALETTE["red_strong"], fontweight="bold", va="bottom")

ax.set_yticks(y_c)
ax.set_yticklabels([c[0] for c in cands_rev], fontsize=8.8)
ax.set_xlim(0, 39.5)
ax.set_xlabel("Blind Hostile Review Score (out of 40)", fontsize=10.5, fontweight="bold")
ax.set_title("(c) R13-REV Scorecard: 0 Advance, 4 Defer, 3 Kill\n(Feasibility & Side-Channel Bottlenecks)", fontsize=10.8, fontweight="bold", pad=10)
ax.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)
for idx, (c, t) in enumerate(zip(cands_rev, tot)):
    vcol = PALETTE["blue_main"] if c[5] == "DEFER" else PALETTE["red_strong"]
    ax.text(t + 0.55, idx, f"{t} [{c[5]}]", va="center", ha="left", fontsize=8.3, fontweight="bold", color=vcol)
ax.legend(loc="lower center", bbox_to_anchor=(0.48, -0.33), ncol=2, frameon=False, fontsize=8.4)

fig.suptitle(
    "Round 13 Real-System Blind Audit: Classical Code Dominance, Side-Channel Traps & R14 Redesign Targets",
    fontsize=13.0, fontweight="bold", y=0.96, color=PALETTE["dark"]
)

for ext in ("pdf", "png"):
    out_p = os.path.join(OUT_DIR, f"fig_R13_most_explanatory.{ext}")
    fig.savefig(out_p, dpi=300, bbox_inches="tight", pad_inches=0.08)
    print("Saved:", out_p)
plt.close(fig)
