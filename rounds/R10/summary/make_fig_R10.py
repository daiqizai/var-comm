#!/usr/bin/env python3
"""Generate publication-ready 3-panel Round 10 most-explanatory figure.

Follows figures4papers house style: PALETTE, clean top/right spines off,
vector PDF + 300-DPI PNG, zero overlapping labels.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_3": "#3B8C4F",
    "red_strong": "#B64342",
    "red_soft": "#E9A6A1",
    "neutral": "#8C8C8C",
    "teal": "#2F7F87",
    "violet": "#8A4A82",
    "gold": "#C98A1A",
}

ROOT = "$SEMCOM_WORKTREE"
EXP = os.path.join(ROOT, "experiments/R10-REV_counterexamples")
OUT = os.path.join(ROOT, "rounds/R10/summary/fig_R10_most_explanatory")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.linewidth": 1.6,
    "xtick.labelsize": 9.3,
    "ytick.labelsize": 9.3,
    "legend.frameon": False,
    "legend.fontsize": 9.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

df_b2 = pd.read_csv(os.path.join(EXP, "blind2_coding_table.csv"), keep_default_na=False)
df_b5 = pd.read_csv(os.path.join(EXP, "blind5_dp_horizons.csv"), keep_default_na=False)
df_b4 = pd.read_csv(os.path.join(EXP, "blind4_mbo_table.csv"), keep_default_na=False)

fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.3), constrained_layout=True)
fig.get_layout_engine().set(w_pad=0.12, h_pad=0.12)

# ---------------------------------------------------------------------------
# Panel A: Blind-2 (R10-D1) Equal-Rate Causal Coding Dominance
# ---------------------------------------------------------------------------
ax = axes[0]
order = [
    ("Passive uncoded (256)", "Passive\nuncoded"),
    ("Optimal fixed pilots (k=44)", "Optimal\npilots (k=44)"),
    ("Proposed 2-bit kernel (S1, S1^S2)", "Proposed\n2b kernel"),
    ("4-bit strictly causal differential", "4b causal\ndifferential"),
    ("8-bit Polar transform", "8b Polar\ntransform"),
    ("4-bit nonlinear bijection", "4b nonlinear\nbijection"),
]
sub = df_b2.set_index("method")
labels_a = [lbl for _, lbl in order]
tot_vals = [sub.loc[k, "total_err_pct"] for k, _ in order]
suf_vals = [sub.loc[k, "suffix_err_pct"] for k, _ in order]

x = np.arange(len(order))
w = 0.36
bar_colors_tot = [
    PALETTE["neutral"], PALETTE["red_soft"], PALETTE["red_strong"],
    PALETTE["blue_main"], PALETTE["teal"], PALETTE["green_3"],
]
bars_tot = ax.bar(x - w / 2, tot_vals, width=w, color=bar_colors_tot, edgecolor="black", linewidth=0.7, label="Total 256-use error")
bars_suf = ax.bar(x + w / 2, suf_vals, width=w, color="white", edgecolor=bar_colors_tot, linewidth=1.4, hatch="///", label="Unchanged 128b suffix")
ax.axhline(2.0, color="#444444", linestyle="--", linewidth=1.2, label="Uncoded env-known oracle (2.00%)")

for idx, (b, val) in enumerate(zip(bars_tot, tot_vals)):
    if idx == 5:  # 1.67% sits cleanly inside green bar to avoid dashed 2.00% line
        ax.text(b.get_x() + b.get_width() / 2, val - 0.35, f"{val:.2f}%", ha="center", va="top",
                fontsize=7.8, fontweight="bold", color="white")
    else:
        ax.text(b.get_x() + b.get_width() / 2 - 0.03, val + 0.14, f"{val:.2f}%", ha="center", va="bottom",
                fontsize=7.6, fontweight="bold")
for b, val in zip(bars_suf, suf_vals):
    if val < 7.0:
        ax.text(b.get_x() + b.get_width() / 2 + 0.05, val + 0.14, f"{val:.2f}", ha="center", va="bottom",
                fontsize=7.2, color="#333333")

ax.set_xticks(x)
ax.set_xticklabels(labels_a, fontsize=8.3)
ax.set_ylabel("Bayesian per-fact error (%)")
ax.set_ylim(0, 8.6)
ax.set_title("A. Blind-2 (R10-D1): Causal Rate-1 Coding\nDominates Proposed Prefix on Total & Suffix")
ax.legend(loc="upper right", fontsize=8.2)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="y", linestyle=":", alpha=0.45)

# ---------------------------------------------------------------------------
# Panel B: Blind-5 (R10-A2) Uniform ACK-Myopic Contraction & Bellman DP
# ---------------------------------------------------------------------------
ax = axes[1]
T = df_b5["horizon_T"].values
ax.semilogy(T, df_b5["static_naive"].values, "o-", color=PALETTE["red_strong"], linewidth=2.1, markersize=5.5, label="Static naive (Fast→A burst)")
ax.semilogy(T, df_b5["static_reversed"].values, "s-", color=PALETTE["gold"], linewidth=2.1, markersize=5.5, label="Static reversed (Fast→B i.i.d.)")
ax.semilogy(T, df_b5["myopic_ack"].values, "^-", color=PALETTE["blue_main"], linewidth=2.2, markersize=6.0, label="1-step ACK myopic (uniform ≤0.934)")
ax.semilogy(T, df_b5["optimal_dp"].values, "D--", color=PALETTE["green_3"], linewidth=1.8, markersize=4.8, label="Exact Bellman DP (same 2 ACK bits)")

ax.annotate("4.17e7\n(explodes)", xy=(64, df_b5["static_naive"].values[-1]), xytext=(42, 1.5e6),
            fontsize=8.3, color=PALETTE["red_strong"], fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=1.0))
ax.annotate("5.60e-5", xy=(64, df_b5["static_reversed"].values[-1]), xytext=(47, 5e-3),
            fontsize=8.3, color=PALETTE["gold"], fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=PALETTE["gold"], lw=1.0))
ax.annotate("1.60e-12 vs 1.44e-12\n(~3.5×10⁷× lower than static rev.)", xy=(64, df_b5["myopic_ack"].values[-1]), xytext=(14, 1.2e-11),
            fontsize=8.1, color=PALETTE["blue_main"], fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=1.0))

ax.set_xlabel("Control horizon T (steps, q = 0.80)")
ax.set_ylabel("Terminal expected MSE  E[F_T + S_T]  (log)")
ax.set_xticks(T)
ax.set_ylim(1e-13, 3e8)
ax.set_title("B. Blind-5 (R10-A2): Same-ACK Myopic\nRule Crushes Static Assignment Uniformly")
ax.legend(loc="upper left", fontsize=8.0)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(True, which="major", linestyle=":", alpha=0.45)

# ---------------------------------------------------------------------------
# Panel C: Blind-4 (R10-D2) Classical Gaussian MBO Reproduces Euler Law
# ---------------------------------------------------------------------------
ax = axes[2]
r = df_b4["radius_r"].values
ratio = df_b4["gap_div_neg4pi"].values
err = df_b4["rel_err_pct"].values

ax.plot(r, ratio, "o-", color=PALETTE["blue_main"], linewidth=2.3, markersize=6.5, label="Classical Gaussian MBO\n(exact noncentral-χ²)")
ax.axhline(1.0, color=PALETTE["red_strong"], linestyle="--", linewidth=1.7, label="Allen–Cahn Euler law  −4πD\n(two-disks χ=2 vs annulus χ=0)")
ax.fill_between(r, 0.99, 1.01, color=PALETTE["red_soft"], alpha=0.22, label="±1% band around exact law")

for ri, rat, ei in zip(r, ratio, err):
    if ri == 4:
        ax.annotate(f"{rat:.4f}\n({ei:.2f}%)", xy=(ri, rat), xytext=(8, 4), textcoords="offset points",
                    ha="left", va="bottom", fontsize=8.0, color="#1a1a1a")
    elif ri == 8:
        ax.annotate(f"{rat:.4f}\n({ei:.2f}%)", xy=(ri, rat), xytext=(7, 5), textcoords="offset points",
                    ha="left", va="bottom", fontsize=8.0, color="#1a1a1a")
    elif ri == 64:
        ax.annotate(f"{rat:.4f}\n({ei:.3f}%)", xy=(ri, rat), xytext=(-4, 8), textcoords="offset points",
                    ha="right", va="bottom", fontsize=8.0, color="#1a1a1a")
    else:
        ax.annotate(f"{rat:.4f}\n({ei:.2f}%)", xy=(ri, rat), xytext=(0, 8), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8.0, color="#1a1a1a")

ax.set_xscale("log", base=2)
ax.set_xticks(r)
ax.set_xticklabels([str(int(v)) for v in r])
ax.set_xlabel("Matched-area / matched-perimeter radius r")
ax.set_ylabel("Normalized gap  (ΔA_disks − ΔA_annulus) / (−4πD)")
ax.set_ylim(0.975, 1.138)
ax.set_title("C. Blind-4 (R10-D2): Classical MBO Reproduces\nDefining Curvature Signature to 0.023%")
ax.legend(loc="upper right", fontsize=8.1)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(True, linestyle=":", alpha=0.45)

fig.suptitle(
    "Round 10 Blind Hostile Review (0/7 Advanced, 2 Deferred, 5 Killed): Three Inexpensive Classical Counterexamples",
    fontsize=12.4, fontweight="bold"
)

fig.savefig(OUT + ".pdf", bbox_inches="tight", pad_inches=0.08)
fig.savefig(OUT + ".png", dpi=300, bbox_inches="tight", pad_inches=0.08)
print("Saved:", OUT + ".pdf", "and", OUT + ".png")
