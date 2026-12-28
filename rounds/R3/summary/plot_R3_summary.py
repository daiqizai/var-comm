import os
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WT = "$SEMCOM_WORKTREE"
OUT_DIR = os.path.join(WT, "rounds/R3/summary")
os.makedirs(OUT_DIR, exist_ok=True)

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_3": "#4E9A51",
    "red_strong": "#B64342",
    "teal": "#2B8A96",
    "violet": "#8A4F88",
    "amber": "#C97A16",
    "neutral": "#7F8C8D",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 10.0,
    "axes.titlesize": 11.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.0,
    "axes.linewidth": 1.35,
    "xtick.labelsize": 9.1,
    "ytick.labelsize": 9.1,
    "legend.fontsize": 8.0,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

prov_df = pd.read_csv(os.path.join(WT, "experiments/R3-P1_posterior_blackwell/provenance_curve.csv"))
print("provenance_curve cols:", list(prov_df.columns))

fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=180)
plt.subplots_adjust(left=0.052, right=0.985, top=0.84, bottom=0.145, wspace=0.25)

# ------------------------------------------------------------------
# Panel (a): R3-P1 — Exact Minimum Partial Provenance Rate Law
# ------------------------------------------------------------------
ax = axes[0]
# Filter both_tagged cleanly via `comparison`
bt = prov_df[prov_df["comparison"] == "both_tagged"]
p_col = "p"
l_col = "metric"
r_col = "rate_bits"

p_grid = np.linspace(0.40, 0.99, 200)
h2_full = -(p_grid * np.log2(p_grid) + (1 - p_grid) * np.log2(1 - p_grid))
ax.plot(p_grid, h2_full, linestyle="--", lw=1.6, color=PALETTE["neutral"], label=r"Full provenance $h_2(p)$")

style_map = {
    "brier": (PALETTE["blue_main"], "-", 2.3, "Min prov. (Brier, $p>0.600$)"),
    "log": (PALETTE["red_strong"], "-.", 2.1, "Min prov. (Log-loss, $p>0.606$)"),
    "error": (PALETTE["teal"], ":", 2.2, "Min prov. (0-1 Error, $p>0.429$)"),
}
for loss_name, (col, ls, lw, lbl) in style_map.items():
    sub = bt[(bt[l_col] == loss_name) & (bt[p_col] >= 0.40)].sort_values(p_col)
    if len(sub):
        ax.plot(sub[p_col], sub[r_col], color=col, linestyle=ls, lw=lw, label=lbl)

ax.axvline(0.75, color="#444444", linestyle=":", lw=1.0, alpha=0.6)
ax.scatter([0.75, 0.75], [0.811278, 0.123018], color=[PALETTE["neutral"], PALETTE["blue_main"]], s=36, zorder=5)
ax.annotate("Only 0.123 bits needed\nvs 0.811 full prov. (p=0.75)",
            xy=(0.75, 0.135), xytext=(0.43, 0.34), fontsize=8.0, color=PALETTE["blue_main"], fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="#EEF6FF", ec=PALETTE["blue_main"], lw=0.8),
            arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=1.1))
ax.text(0.98, 0.96, "Real CLINC150 audit:\n0/36 Holm-passing\n(32/36 pos. aligned)",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.28", fc="#FFF5F5", ec=PALETTE["red_strong"], lw=0.8))

ax.set_xlim(0.40, 1.00)
ax.set_ylim(-0.02, 1.05)
ax.set_xlabel(r"Dominant-view probability $p$")
ax.set_ylabel("Provenance Rate (bits / sample)")
ax.set_title("(a) R3-P1: Posterior Sampling Inversion & Min Provenance")
ax.legend(loc="lower left", bbox_to_anchor=(0.01, 0.50), fontsize=7.5)
ax.grid(axis="y", alpha=0.22)

# ------------------------------------------------------------------
# Panel (b): R3-P2 — Real CLINC150 Verification Hump & H1 Collapse
# ------------------------------------------------------------------
ax = axes[1]
ps = [0.48, 0.44, 0.38, 0.30, 0.20, 0.10, 0.02]
xp = np.arange(len(ps))
# Exact verified values from R3-P2 REPORT.md (real imperfect verifier V=98.57%)
v3_bal = [5.754, 27.100, 38.807, 31.994, 14.870, 6.653, 0.598]
v5_bal = [9.959, 28.791, 36.273, 25.365, 7.931, 1.996, 0.039]
v3_mask = [100.000, 97.335, 83.970, 56.461, 21.850, 0.000, 0.000]

ax.plot(xp, v3_bal, marker="o", lw=2.3, ms=6, color=PALETTE["blue_main"], label="CLINC150 Balanced (3-bit, real V)")
ax.plot(xp, v5_bal, marker="s", lw=2.1, ms=5.5, linestyle="-.", color=PALETTE["teal"], label="CLINC150 Balanced (5-bit, real V)")
ax.plot(xp, v3_mask, marker="^", lw=2.0, ms=5.5, linestyle="--", color=PALETTE["red_strong"], label="H1 Control: Weak Local L (56.4%, 3-bit)")

ax.annotate("Peak +33.1 pp above p=.48\n& +38.2 pp above p=.02;\n0.000 pp imm. acc gain,\n+2.30 pp risk drop (3-bit)",
            xy=(2.05, 39.2), xytext=(3.55, 50.0), fontsize=7.6, color=PALETTE["blue_main"], fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.26", fc="#EEF6FF", ec=PALETTE["blue_main"], lw=0.85),
            arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=1.1, connectionstyle="arc3,rad=0.10"))
ax.annotate("Weak local collapses\nhump → monotonic",
            xy=(1.2, 95.0), xytext=(3.1, 95.5), fontsize=7.8, color=PALETTE["red_strong"],
            arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=1.0))

ax.set_xticks(xp)
ax.set_xticklabels([f"{p:.2f}" for p in ps])
ax.set_xlabel("Channel Crossover $p$ (Worse → Cleaner)")
ax.set_ylabel("Optimal Verification Rate (%)")
ax.set_ylim(-5, 126)
ax.set_yticks([0, 20, 40, 60, 80, 100])
ax.set_title("(b) R3-P2: Credible Disagreement Hump (CLINC150)")
ax.legend(loc="upper right", bbox_to_anchor=(1.00, 1.00), fontsize=7.3)
ax.grid(axis="y", alpha=0.22)

# ------------------------------------------------------------------
# Panel (c): R3-P2 — Channel-Aware vs Lethal State-Blind Risk Gains
# ------------------------------------------------------------------
ax = axes[2]
cats = ["CLINC\n3-bit", "CLINC\n5-bit", "FSDD\n3-bit", "FSDD\n5-bit"]
x4 = np.arange(len(cats))
w = 0.34
# Exact verified 7-state mixture risk reduction (in pp) of Channel-Aware over State-Blind and Blind-Matched (real imperfect verifier)
vs_blind = [0.5007, 0.5172, 1.3475, 0.9380]
vs_blind_lo = [0.3220, 0.3052, 1.0410, 0.6466]
vs_blind_hi = [0.6794, 0.7251, 1.6532, 1.2227]

vs_match = [1.1231, 0.8680, 1.1306, 1.3116]
vs_match_lo = [0.8045, 0.7510, 0.8963, 1.0247]
vs_match_hi = [1.4439, 0.9879, 1.3687, 1.5934]

err_b = [[v - lo for v, lo in zip(vs_blind, vs_blind_lo)], [hi - v for v, hi in zip(vs_blind, vs_blind_hi)]]
err_m = [[v - lo for v, lo in zip(vs_match, vs_match_lo)], [hi - v for v, hi in zip(vs_match, vs_match_hi)]]

b1 = ax.bar(x4 - w/2, vs_blind, w, yerr=err_b, capsize=3.5, color=PALETTE["blue_main"], label="vs State-Blind (equal cost c)")
b2 = ax.bar(x4 + w/2, vs_match, w, yerr=err_m, capsize=3.5, color=PALETTE["green_3"], label="vs Blind-Matched (same verify rate)")
ax.axhline(0.5, color=PALETTE["amber"], linestyle="--", lw=1.2, label="Pre-registered G4 gate (+0.50 pp)")

for bar, val, hi in zip(b1, vs_blind, vs_blind_hi):
    ax.text(bar.get_x() + bar.get_width()/2, hi + 0.04, f"+{val:.2f}", ha="center", va="bottom", fontsize=7.7, color=PALETTE["blue_main"], fontweight="bold")
for bar, val, hi in zip(b2, vs_match, vs_match_hi):
    ax.text(bar.get_x() + bar.get_width()/2, hi + 0.04, f"+{val:.2f}", ha="center", va="bottom", fontsize=7.7, color=PALETTE["green_3"], fontweight="bold")

ax.text(0.99, 0.98, "CLINC verify calls halved:\nBlind 32.4% → Aware 18.0%",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.24", fc="#F2FBF2", ec=PALETTE["green_3"], lw=0.8))

ax.set_xticks(x4)
ax.set_xticklabels(cats, fontsize=9.0)
ax.set_ylabel("Mixture Risk Reduction vs Baseline (pp) ↑")
ax.set_ylim(0, 2.55)
ax.set_title("(c) R3-P2: Beats Lethal State-Blind Across Modalities")
ax.legend(loc="upper left", bbox_to_anchor=(0.00, 1.00), fontsize=7.2)
ax.grid(axis="y", alpha=0.22)

fig.suptitle("Round 3 Counterexample Audit: Exact Posterior-Sampling Boundary vs Real-Data Credible Disagreement Breakthrough",
             fontsize=12.6, fontweight="bold", y=0.96)

for ext in ["pdf", "png"]:
    out_p = os.path.join(OUT_DIR, f"fig_R3_most_explanatory.{ext}")
    fig.savefig(out_p, dpi=300 if ext == "png" else None, bbox_inches="tight", pad_inches=0.06)
    print("Saved:", out_p)
plt.close(fig)
