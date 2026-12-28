#!/usr/bin/env python3
"""Generate Round 7 most explanatory 4-panel publication figure (figures4papers style)."""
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
    "neutral": "#7F7F7F",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 10.2,
    "axes.titlesize": 11.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.0,
    "axes.linewidth": 1.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 9.3,
    "ytick.labelsize": 9.3,
    "legend.frameon": False,
    "legend.fontsize": 8.4,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

WT = Path("$SEMCOM_WORKTREE")
rho_df = pd.read_csv(WT / "experiments/R7-P1_correlated_factorization/results/stage_a_rho_phase_diagram.csv")
q_df = pd.read_csv(WT / "experiments/R7-P1_correlated_factorization/results/stage_b_q_sweep.csv")
ang_df = pd.read_csv(WT / "experiments/R7-P2_conditional_age/results/stage_a_sweep.csv")
p_df = pd.read_csv(WT / "experiments/R7-P2_conditional_age/results/stage_c_p_sweep.csv")

fig, axes = plt.subplots(2, 2, figsize=(13.4, 8.8))
plt.subplots_adjust(left=0.075, right=0.96, top=0.90, bottom=0.085, wspace=0.27, hspace=0.39)

fig.suptitle(
    "Round 7 Audited Phase Boundaries: Why Exact Information-Theoretic Reversals Collapse on Real Data",
    fontsize=12.8, fontweight="bold", y=0.968
)

# ================= Panel A: R7-P1 Correlated-Gaussian Phase Boundary =================
ax = axes[0, 0]
sub_rho = rho_df[rho_df["rho"] <= 0.40].copy()
r_vals = sub_rho["rho"].values
r2_pct = sub_rho["R2"].values * 100.0
q_star = np.clip(sub_rho["q_star_raw"].values, -0.04, 0.03)

ax.axvspan(0.0, 0.111, color="#E4F4E5", alpha=0.85, label="U→X reversal exists (ρ < 0.111, R² < 2.44%)")
ax.axvspan(0.111, 0.40, color="#FCECEB", alpha=0.65, label="X dominates all q ∈ [0,0.5] (no reversal)")
ax.axvline(0.111, color=PALETTE["red_strong"], ls="--", lw=1.4)
ax.axvline(0.3333, color=PALETTE["neutral"], ls=":", lw=1.2)
ax.plot(r_vals, r2_pct, color=PALETTE["blue_main"], lw=2.4, label="Single-view R²(ρ) = 2ρ²/(1+ρ²) [%]")

# Mark real stereo single-view R² band (14.29%–16.29% -> equivalent rho ~ 0.278–0.298)
ax.axhspan(14.29, 16.29, color=PALETTE["violet"], alpha=0.22)
ax.scatter([0.298], [16.29], color=PALETTE["violet"], s=55, zorder=5)
ax.annotate(
    "Real stereo DEV14 leakage\n(14.3–16.3%, sim UB 27.5%)\n≈ 6× above critical 2.44%!",
    xy=(0.298, 16.29), xytext=(0.012, 18.6),
    fontsize=7.9, color="#4A1A47",
    bbox=dict(boxstyle="round,pad=0.28", fc="#FAF5FA", ec="#C9A8C6", lw=0.9),
    arrowprops=dict(arrowstyle="->", color=PALETTE["violet"], lw=1.2)
)
ax.annotate(
    "Critical ρ* = 0.111\n(R² = 2.44% only;\nq* drops below 0!)",
    xy=(0.111, 2.44), xytext=(0.165, 2.5),
    fontsize=7.9, color="#6A1B1A",
    bbox=dict(boxstyle="round,pad=0.26", fc="#FFF9F9", ec="#DDA8A6", lw=0.9),
    arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=1.2)
)
ax.text(0.338, 1.0, "G1 20% cap\n(ρ=1/3)", fontsize=7.6, color="#555555", ha="left", va="bottom")

ax.set_xlim(0.0, 0.40)
ax.set_ylim(0.0, 36.0)
ax.set_xlabel("Cross-Terminal Source Correlation  ρ = Corr(X₁, X₂)")
ax.set_ylabel("Single-View Leakage  R² [%]")
ax.set_title("A. R7-P1 Stage A: Tiny Correlation Kills Low-q Reversal", loc="left", pad=8)
ax.legend(loc="upper left", fontsize=7.8)

# ================= Panel B: R7-P1 Stage B 14-Scene Real Stereo q-Sweep =================
ax = axes[0, 1]
qs = [0.001, 0.05, 0.15, 0.25, 0.35, 0.48]
def get_q(m):
    s = q_df[q_df["method"] == m].set_index("q")
    return [float(s.loc[v, "closs"]) for v in qs]

ax.plot(qs, get_q("CU"), marker="o", lw=2.1, ms=5.2, ls="--", color=PALETTE["neutral"], label="Unary-Biased (C_U, 43.8% X)")
ax.plot(qs, get_q("Fixed"), marker="s", lw=2.3, ms=5.5, color=PALETTE["blue_main"], label="Interaction-Biased = Best Fixed (93.5% X)")
ax.plot(qs, get_q("Adaptive"), marker="^", lw=1.9, ms=5.2, ls=":", color=PALETTE["teal"], label="Adaptive Branch (86.8→93.8% X, −0.06% gain)")
ax.plot(qs, get_q("DPVQ"), marker="D", lw=2.2, ms=5.0, color=PALETTE["red_strong"], label="Classical Corr-Aware DPVQ (best overall)")

ax.annotate(
    "At q = 0.001 (99.8% single-packet):\nC_X already beats C_U (−0.80% L₀)!\nR7-AUDIT: 98.3% of gain comes from\nsingle-receipt states (10/01)!",
    xy=(0.001, get_q("Fixed")[0]), xytext=(0.055, 0.785),
    fontsize=8.0, color="#222222",
    bbox=dict(boxstyle="round,pad=0.30", fc="#F6F9FC", ec="#B8C7DC", lw=0.9),
    arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=1.2)
)
ax.set_xlabel("Joint Delivery Probability  q = P(S₁ = S₂ = 1)  [marginal = 0.5]")
ax.set_ylabel("Equal-Scene Total Loss  D(q)  (↓ better)")
ax.set_title("B. R7-P1 Stage B: 14 Real Stereo Scenes (No Low-q Flip)", loc="left", pad=8)
ax.set_xlim(-0.02, 0.50)
ax.set_ylim(0.745, 0.995)
ax.legend(loc="upper right", fontsize=7.9)

# ================= Panel C: R7-P2 Stage A Alignment-Cone Collapse =================
ax = axes[1, 0]
sub_ang = ang_df[np.isclose(ang_df["p"], 0.995)].sort_values("psi_degrees")
deg = sub_ang["psi_degrees"].values
g_f = sub_ang["sign_F"].values
g_o = sub_ang["sign_O"].values

ax.axvspan(0, 16.5, color="#E4F4E5", alpha=0.85, label="Old beats Fresh (only ψ ≤ 15° cone!)")
ax.axvspan(16.5, 90, color="#FCECEB", alpha=0.55, label="Fresh dominates (ψ ≥ 20°)")
ax.axvline(16.5, color=PALETTE["red_strong"], ls="--", lw=1.3)
ax.plot(deg, g_f, marker="o", lw=2.3, ms=4.5, color=PALETTE["blue_main"], label="Fresh 1-bit Sign Gain (at p = 0.995)")
ax.plot(deg, g_o, marker="s", lw=2.3, ms=4.5, color=PALETTE["green_3"], label="5-Step-Old 1-bit Sign Gain")
ax.scatter([22.5], [0.1801], marker="*", s=110, color=PALETTE["red_strong"], zorder=6)
ax.annotate(
    "Literal e₁ sensor (22.5°):\nexact Fresh gain = 0.180\n(3.64× above Old!)",
    xy=(22.5, 0.1801), xytext=(37, 0.14),
    fontsize=8.0, color="#6A1B1A",
    bbox=dict(boxstyle="round,pad=0.28", fc="#FFF7F7", ec="#DDA8A6", lw=0.9),
    arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=1.2)
)
ax.set_xlim(0, 90)
ax.set_ylim(-0.01, 0.44)
ax.set_xlabel("Local Sensor Misalignment Angle  ψ  from Prediction Direction v_F [deg]")
ax.set_ylabel("Incremental Explained Variance per Mode (↑ better)")
ax.set_title("C. R7-P2 Stage A: Old Wins Only in ≤15° Alignment Cone", loc="left", pad=8)
ax.legend(loc="upper left", fontsize=7.8)

# ================= Panel D: R7-P2 Stage C 21-Participant UCIHAR-DEV21 =================
ax = axes[1, 1]
loc_af = p_df[(p_df["scope"] == "locomotion") & (p_df["weighting"] == "participant") & (p_df["sensor"] == "AF")]
methods = [
    ("Remote-Fresh-Only", "Fresh\n(32b)", PALETTE["blue_secondary"]),
    ("Remote-Old-Only", "Old\n(32b)", PALETTE["green_3"]),
    ("Adaptive-Lag-Coder", "Adaptive\n(32b)", PALETTE["blue_main"]),
    ("Privileged-Uncompressed-Fresh", "Uncomp.\nFresh (∞)", PALETTE["violet"]),
    ("Classical-CondGauss-RemoteRD", "Classical\n25-Lag (32b)", PALETTE["red_strong"]),
]
mean_vals = []
p995_vals = []
for m, _, _ in methods:
    s = loc_af[loc_af["method"] == m]
    mean_vals.append(float(s["normalized"].mean()))
    p995_vals.append(float(s[np.isclose(s["p"], 0.995)]["normalized"].iloc[0]))

x = np.arange(len(methods))
w = 0.34
b_mean = ax.bar(x - w/2, mean_vals, width=w, color=[c for _, _, c in methods], alpha=0.92, label="Integrated 7-pt Mean D/L₀")
b_high = ax.bar(x + w/2, p995_vals, width=w, color=[c for _, _, c in methods], alpha=0.45, hatch="//", edgecolor="#333333", lw=0.7, label="High Reliability p = 0.995 D/L₀")

for bar in b_mean:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=7.7, fontweight="bold")
for bar in b_high:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)

ax.set_xticks(x)
ax.set_xticklabels([lbl for _, lbl, _ in methods], fontsize=8.6)
ax.set_ylabel("Normalized Target MSE  D / L₀  (↓ better)")
ax.set_title("D. R7-P2 Stage C: 21-Participant UCIHAR-DEV21 (7-Fold LOPO)", loc="left", pad=8)
ax.set_ylim(0, 0.445)
ax.legend(loc="upper right", fontsize=8.0)
ax.annotate(
    "At p=0.995: Fresh (0.0251) ≈ Old (0.0251)\nUncompressed Fresh beats Old on 21/21 people!\nClassical 25-lag RD beats Adaptive by 90.3%!",
    xy=(3 + w/2, p995_vals[3]), xytext=(1.55, 0.255),
    fontsize=7.9, color="#222222",
    bbox=dict(boxstyle="round,pad=0.30", fc="#FAF6FA", ec="#C8B2CC", lw=0.9),
    arrowprops=dict(arrowstyle="->", color=PALETTE["violet"], lw=1.2)
)

out_dir = WT / "rounds/R7/summary"
out_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(out_dir / "fig_R7_most_explanatory.pdf", bbox_inches="tight", pad_inches=0.06)
fig.savefig(out_dir / "fig_R7_most_explanatory.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
plt.close(fig)
print("Saved fig_R7_most_explanatory.{pdf,png} cleanly!")
