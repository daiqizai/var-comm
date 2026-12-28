import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WT = "$SEMCOM_WORKTREE"
OUT_DIR = os.path.join(WT, "rounds/R2/summary")
os.makedirs(OUT_DIR, exist_ok=True)

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_3": "#4E9A51",
    "red_strong": "#B64342",
    "red_2": "#E07A75",
    "neutral": "#7F8C8D",
    "neutral_light": "#BDBDBD",
    "teal": "#2B8A96",
    "violet": "#8A4F88",
    "amber": "#C97A16",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 10.2,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.2,
    "axes.linewidth": 1.35,
    "xtick.labelsize": 9.3,
    "ytick.labelsize": 9.3,
    "legend.fontsize": 8.2,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

p1_df = pd.read_csv(os.path.join(WT, "experiments/R2-P1_interface_phase/results_sweep.csv"))
p4_df = pd.read_csv(os.path.join(WT, "experiments/R2-P4_sketch_overfit/per_unit_results.csv"))

fig, axes = plt.subplots(2, 2, figsize=(14.0, 10.0), dpi=180)
plt.subplots_adjust(left=0.068, right=0.985, top=0.915, bottom=0.07, wspace=0.25, hspace=0.36)

# ------------------------------------------------------------------
# Panel (a): R2-P1 — Actual-MI-Matched Hard vs Soft Phase Boundary
# ------------------------------------------------------------------
ax = axes[0, 0]
deltas_grid = [0.0, 0.02, 0.05, 0.08, 0.10, 0.15, 0.25, 1.0]
x_pos = np.arange(len(deltas_grid))

eps_mi_02 = 0.480214655
d_h_1 = [2 * eps_mi_02 * 0.2 * 0.8 - 0.6 * min(d, eps_mi_02 * 0.2) for d in deltas_grid]
d_s_1 = [16.0 / 145.0 - (5.0 / 29.0) * min(d, 0.06) for d in deltas_grid]
diff_1 = [(h - s) * 100.0 for h, s in zip(d_h_1, d_s_1)]

sub_c = p1_df[(p1_df["part"] == "C") & (p1_df["matching_mode"] == "actual_MI") &
              (p1_df["scheme"] == "optimized") &
              (np.isclose(p1_df["p"], 0.15)) & (np.isclose(p1_df["rho"], 0.4))].sort_values("delta")
diff_c = sub_c["diff_H_minus_S"].values * 100.0

sub_cord = p1_df[(p1_df["part"] == "D") & (p1_df["dataset"] == "CORD-V2-VAL100") &
                 (p1_df["matching_mode"] == "actual_MI") & (p1_df["scheme"] == "optimized")].sort_values("delta")
diff_cord = sub_cord["diff_H_minus_S"].values * 100.0

sub_funsd = p1_df[(p1_df["part"] == "D") & (p1_df["dataset"] == "FUNSD-TR149") &
                  (p1_df["matching_mode"] == "actual_MI") & (p1_df["scheme"] == "optimized")].sort_values("delta")
diff_funsd = sub_funsd["diff_H_minus_S"].values * 100.0

ax.axhline(0.0, color="#333333", linestyle="--", linewidth=1.1, zorder=1)
ax.axhspan(-3.0, 0.0, color=PALETTE["red_2"], alpha=0.10, zorder=0)
ax.axhspan(0.0, 5.8, color=PALETTE["blue_secondary"], alpha=0.06, zorder=0)

ax.plot(x_pos, diff_1, marker="o", lw=2.1, ms=5.5, color=PALETTE["blue_main"], label=r"$n=1$ exact ($p=0.20,\ \delta^*=0.0894$)")
ax.plot(x_pos, diff_c, marker="s", lw=2.1, ms=5.2, color=PALETTE["teal"], label=r"$n=4$ synth ($p=0.15,\rho=0.4$, opt)")
ax.plot(x_pos, diff_cord, marker="^", lw=2.0, ms=5.5, linestyle="-.", color=PALETTE["red_strong"], label="CORD-V2-VAL100 ($n=4$, opt)")
ax.plot(x_pos, diff_funsd, marker="d", lw=1.7, ms=4.8, linestyle=":", color=PALETTE["violet"], label="FUNSD-TR149 ($n=4$, opt)")

# CORD 95% doc-bootstrap CI bars at delta=0 and delta=1
ax.errorbar([0, 7], [diff_cord[0], diff_cord[-1]],
            yerr=[[diff_cord[0] - 1.8773, diff_cord[-1] - (-0.9120)],
                  [3.5585 - diff_cord[0], 0.7545 - diff_cord[-1]]],
            fmt="none", ecolor=PALETTE["red_strong"], elinewidth=1.7, capsize=4, zorder=5)

ax.text(0.15, -2.55, "Hard wins ($D_H < D_S$)", ha="left", va="bottom", fontsize=8.6, color=PALETTE["red_strong"], fontweight="bold")
ax.text(0.15, 5.25, "Soft wins ($D_H > D_S$)", ha="left", va="top", fontsize=8.6, color=PALETTE["blue_main"], fontweight="bold")
ax.annotate("CORD 95% CI spans 0\n(Gate 4 FAIL)", xy=(6.92, -0.45), xytext=(3.95, -2.58),
            fontsize=8.0, color=PALETTE["red_strong"],
            bbox=dict(boxstyle="round,pad=0.25", fc="#FFF5F5", ec=PALETTE["red_strong"], lw=0.8),
            arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=1.1))

ax.set_xticks(x_pos)
ax.set_xticklabels(["0", ".02", ".05", ".08", ".10", ".15", ".25", "1.0"])
ax.set_xlabel(r"Joint-TV realism tolerance $\delta$")
ax.set_ylabel(r"Equal-MI error gap $D_H - D_S$ (pp)")
ax.set_ylim(-2.9, 5.6)
ax.set_title("(a) R2-P1: Equal-MI Hard vs Soft Phase Boundary")
ax.legend(loc="upper right", fontsize=7.9)
ax.grid(axis="y", alpha=0.22)

# ------------------------------------------------------------------
# Panel (b): R2-P2 — FSDD 4-Fold LOSO Speech Ambiguity (Genie, 6 bits)
# ------------------------------------------------------------------
ax = axes[0, 1]
methods_p2 = ["MDS\nRand", "MDS\nOpt", "SemCode\nUnr-I", "SemCode\nDupl", "UEP\nMarg", "Geom\nPerm"]
reg1_vals = [8.4919, 4.3994, 4.2357, 2.8852, 12.9118, 13.7497]
reg2_vals = [25.0000, 25.0000, 25.9669, 25.9362, 30.0798, 30.3560]

x2 = np.arange(len(methods_p2))
w = 0.36
b1 = ax.bar(x2 - w/2, reg1_vals, w, color=PALETTE["blue_main"], label="Regime I (1-or-2 of 3, 50% mean)")
b2 = ax.bar(x2 + w/2, reg2_vals, w, color=PALETTE["red_strong"], alpha=0.84, label="Regime II (0-or-2 of 3, 50% mean)")

for bar in b1:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 0.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.8, color=PALETTE["blue_main"], fontweight="bold")
for bar in b2:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 0.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.8, color=PALETTE["red_strong"])

ax.annotate("MDS-Opt already halves ambiguity\n(-4.1 pp); Unr-I only +0.16 pp (CI spans 0)",
            xy=(1.82, 4.8), xytext=(0.45, 17.5), fontsize=7.9, color="#222222",
            bbox=dict(boxstyle="round,pad=0.3", fc="#FFF8E7", ec=PALETTE["amber"], lw=0.9),
            arrowprops=dict(arrowstyle="->", color=PALETTE["amber"], lw=1.1))

ax.set_xticks(x2)
ax.set_xticklabels(methods_p2, fontsize=8.8)
ax.set_ylabel("Top-2 Ambiguity Rate (%) ↓")
ax.set_ylim(0, 38.0)
ax.set_title("(b) R2-P2: FSDD Speech (4-Fold LOSO, 6 bits)")
ax.legend(loc="upper left", fontsize=8.1)
ax.grid(axis="y", alpha=0.22)

# ------------------------------------------------------------------
# Panel (c): R2-P3 — Real A800 SD1.5: Concave DINO vs Step Completion
# ------------------------------------------------------------------
ax = axes[1, 0]
policies_p3 = ["Wait", "Null\nPrecomp", "Single-Path\nCorrect", "Deep\nFixed", "Wide\nFixed", "Static\nAnytime", "Adaptive\nDP (q=.85)"]
late_dino = [51.61, 53.18, 65.39, 72.93, 95.52, 97.26, 97.15]
pooled_dino = [72.64, 66.19, 80.33, 84.11, 97.67, 98.61, 98.56]
colors_c = [PALETTE["neutral"], PALETTE["neutral_light"], PALETTE["red_strong"], PALETTE["amber"],
            PALETTE["teal"], PALETTE["blue_secondary"], PALETTE["blue_main"]]

x3 = np.arange(len(policies_p3))
bars_ld = ax.bar(x3 - 0.19, late_dino, 0.36, color=colors_c, edgecolor="#222222", linewidth=0.6, label="Late-Arrival DINOv2 (%)")
bars_pd = ax.bar(x3 + 0.19, pooled_dino, 0.36, color=colors_c, alpha=0.42, hatch="//", edgecolor="#222222", linewidth=0.6, label="Pooled DINOv2 (%)")

for bar in bars_ld:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 1.3, f"{h:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

ax.annotate("Deep trails Wide by -22.6 pp\non Late DINO (concave step curve!)",
            xy=(3 - 0.19, 77.5), xytext=(0.05, 104.5), fontsize=7.9, color=PALETTE["red_strong"],
            bbox=dict(boxstyle="round,pad=0.28", fc="#FFF4F4", ec=PALETTE["red_strong"], lw=0.9),
            arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=1.1, connectionstyle="arc3,rad=-0.12"))

# Put contrast box cleanly at top-right ABOVE the 98% bars with zero legend contact
ax.text(4.85, 131.0,
        "Contrast: All-or-Nothing Completion DP\n(same A800 B=4 ratio 2.42x): Static 50.0%\n→ Adapt q=.85: 58.8% (+8.8 pp) | q=1: 62.5%",
        fontsize=7.6, va="top", ha="center",
        bbox=dict(boxstyle="round,pad=0.3", fc="#EEF6FF", ec=PALETTE["blue_main"], lw=0.9))

ax.set_xticks(x3)
ax.set_xticklabels(policies_p3, fontsize=8.3)
ax.set_ylabel("DINOv2 Fidelity vs Full 8-Step Ref (%) ↑")
ax.set_ylim(0, 136)
ax.set_yticks([0, 20, 40, 60, 80, 100])
ax.set_title("(c) R2-P3: A800 SD1.5 Trees (Measured B=1..4 Batching)")
ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.00), fontsize=7.9, ncol=1)
ax.grid(axis="y", alpha=0.22)

# ------------------------------------------------------------------
# Panel (d): R2-P4 — FUNSD DINOv2 Sketches vs Equal-Bit Direct PCA-VQ
# ------------------------------------------------------------------
ax = axes[1, 1]
Ks = [1, 4, 16, 64, 256]
xk = np.arange(len(Ks))

dist_col = [c for c in p4_df.columns if "dist" in c.lower() and not c.startswith("shuffled")][0]
bit_col = [c for c in p4_df.columns if c.lower() in ("bits", "rate_bits", "b", "total_bits")][0]
k_col = [c for c in p4_df.columns if c.lower() in ("k", "pool_size")][0]
m_col = [c for c in p4_df.columns if "method" in c.lower()][0]

def get_c(method, bits=None):
    sub = p4_df[p4_df[m_col] == method]
    if bits is not None:
        sub = sub[sub[bit_col] == bits]
    return [sub[sub[k_col] == k][dist_col].mean() for k in Ks]

oracle_c = get_c("Oracle", None)
vq32_c = get_c("Direct-PCA-VQ", 32)
vq256_c = get_c("Direct-PCA-VQ", 256)
sk32_c = get_c("Sketch-Naive", 32)
sk256_c = get_c("Sketch-Naive", 256)
sp32_c = get_c("Sketch-SplitVal", 32)

ax.plot(xk, sp32_c, marker="x", lw=1.8, linestyle=":", color=PALETTE["violet"], label="Sketch-SplitVal (32 b)")
ax.plot(xk, sk32_c, marker="v", lw=2.2, color=PALETTE["red_strong"], label="Sketch-Naive (32 b)")
ax.plot(xk, sk256_c, marker="d", lw=2.0, linestyle="-.", color=PALETTE["amber"], label="Sketch-Naive (256 b)")
ax.plot(xk, vq32_c, marker="^", lw=2.2, color=PALETTE["blue_main"], label="Direct-PCA-VQ (32 b)")
ax.plot(xk, vq256_c, marker="s", lw=2.1, color=PALETTE["green_3"], label="Direct-PCA-VQ (256 b)")
ax.plot(xk, oracle_c, marker="o", lw=1.9, linestyle="--", color="#222222", label="Oracle (upper bound)")

# Double-headed gap arrow between Direct-PCA-VQ (32b) and Sketch-Naive (32b) at K=256!
ax.annotate("", xy=(4.0, sk32_c[-1]), xytext=(4.0, vq32_c[-1]),
            arrowprops=dict(arrowstyle="<->", color=PALETTE["red_strong"], lw=1.5))
ax.text(3.86, 0.312, "+58.6% worse\nthan 32-bit VQ", ha="right", va="center",
        fontsize=8.0, color=PALETTE["red_strong"], fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFF5F5", ec=PALETTE["red_strong"], lw=0.8))

ax.annotate("No U-turn: Naive D falls -26.5%\n(K*=256 at every bit rate)",
            xy=(2.0, sk32_c[2]), xytext=(0.05, 0.215), fontsize=7.9, color="#222222",
            bbox=dict(boxstyle="round,pad=0.28", fc="#FFF8E7", ec=PALETTE["amber"], lw=0.9),
            arrowprops=dict(arrowstyle="->", color=PALETTE["amber"], lw=1.1))

ax.set_xticks(xk)
ax.set_xticklabels([str(k) for k in Ks])
ax.set_xlabel("Candidate Repair Pool Size $K$ (Receiver-Ranked)")
ax.set_ylabel(r"Normalized DINOv2 Feature Distortion $D$ ↓")
ax.set_ylim(0.17, 0.62)
ax.set_title("(d) R2-P4: FUNSD Sketches vs Equal-Bit Direct PCA-VQ")
ax.legend(loc="upper center", bbox_to_anchor=(0.50, 1.00), fontsize=7.7, ncol=2)
ax.grid(axis="y", alpha=0.22)

fig.suptitle("Round 2 Mechanism Audit: Four Cross-Domain Hypotheses Confronted by Lethal Equal-Resource Baselines",
             fontsize=13.0, fontweight="bold", y=0.968)

for ext in ["pdf", "png"]:
    out_p = os.path.join(OUT_DIR, f"fig_R2_most_explanatory.{ext}")
    fig.savefig(out_p, dpi=300 if ext == "png" else None, bbox_inches="tight", pad_inches=0.06)
    print("Saved:", out_p)
plt.close(fig)
