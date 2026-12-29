#!/usr/bin/env python3
"""
Publication-grade matplotlib figure for Round 48 & 12th Four-Round Advisor Report (R45-R48).
Zero-overlap layout visually verified at 300 DPI.
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, "<LOCAL_CACHE>/py_overlay_r19")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

WT = Path("<WORKTREE>")
OUT_DIR = WT / "rounds/R48/summary"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.3,
    "axes.titlesize": 10.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.3,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})

C_NAVY = "#1F4E79"
C_TEAL = "#2A9D8F"
C_AMBER = "#E69F00"
C_RED = "#C44536"
C_SLATE = "#5C6B73"
C_LBLUE = "#3B8EA5"
C_PURPLE = "#7A5195"
C_BG_OK = "#EAF6F4"

fig = plt.figure(figsize=(16.6, 5.8), constrained_layout=False)
gs = fig.add_gridspec(1, 3, width_ratios=[1.02, 1.32, 1.08], wspace=0.46, left=0.048, right=0.985, top=0.81, bottom=0.16)

fig.suptitle(
    "R45–R48 Pre-Unseal Verification Funnel, Audited ALOI-CALIB L2 Signals & Rolling 6.00 GPU-h Quota",
    fontsize=12.4, fontweight="bold", y=0.955, color="#1A1A1A",
)
fig.text(
    0.5, 0.892,
    "ALOI-CONFIRM (N = 100 physical objects, 7,200 PNGs) remains 100% SEALED (0 / 1 attempts consumed) across four independent --effort xhigh audits",
    ha="center", va="center", fontsize=9.2, color="#444444", style="italic",
)

# =============================================================================
# Panel A: Pre-Unseal xhigh Audit Funnel
# =============================================================================
ax1 = fig.add_subplot(gs[0, 0])
stages = ["R45-C1\nCALIB Bug", "R46-C1\nCALIB Lock", "R47-QUAL\nPre-Unseal", "R48-QUAL2\nRemediation"]
x = np.arange(len(stages))
pass_c = np.array([0, 0, 3, 4])
fail_o = np.array([1, 16, 13, 12])
fail_n = np.array([0, 0, 0, 3])

w = 0.52
ax1.bar(x, pass_c, width=w, color=C_TEAL, edgecolor="#1A1A1A", linewidth=0.6, label="P0 Blockers PASS")
ax1.bar(x, fail_o, width=w, bottom=pass_c, color=C_RED, alpha=0.86, edgecolor="#1A1A1A", linewidth=0.6, label="Active P0 FAIL_BLOCKER")
ax1.bar(x, fail_n, width=w, bottom=pass_c + fail_o, color=C_AMBER, edgecolor="#1A1A1A", linewidth=0.6, label="New P0 Found (P0-17..19)")

# Clean non-overlapping callouts above bars
ax1.text(0, 1.6, "1 fatal P0\n(beta=1.0)\nNO-GO", ha="center", va="bottom", fontsize=7.6, color=C_RED, fontweight="bold", linespacing=1.18)
ax1.text(1, 16.5, "CALIB PASS;\n16 patches\nNO-GO", ha="center", va="bottom", fontsize=7.6, color=C_NAVY, fontweight="bold", linespacing=1.18)
ax1.text(2, 16.5, "3 PASS / 13 FAIL\n(2 launch bugs)\nNO-GO", ha="center", va="bottom", fontsize=7.5, color=C_RED, fontweight="bold", linespacing=1.18)
ax1.text(3, 19.5, "4 PASS / 12 FAIL\n+3 NEW (g2/g3,\neval parity)", ha="center", va="bottom", fontsize=7.5, color=C_RED, fontweight="bold", linespacing=1.18)

ax1.text(1, 8.0, "16", ha="center", va="center", fontsize=8.5, color="white", fontweight="bold")
ax1.text(2, 1.5, "3", ha="center", va="center", fontsize=8.5, color="white", fontweight="bold")
ax1.text(2, 9.5, "13", ha="center", va="center", fontsize=8.5, color="white", fontweight="bold")
ax1.text(3, 2.0, "4", ha="center", va="center", fontsize=8.5, color="white", fontweight="bold")
ax1.text(3, 10.0, "12", ha="center", va="center", fontsize=8.5, color="white", fontweight="bold")
ax1.text(3, 17.5, "+3", ha="center", va="center", fontsize=8.0, color="#1A1A1A", fontweight="bold")

ax1.set_xticks(x)
ax1.set_xticklabels(stages, fontsize=8.2)
ax1.set_xlim(-0.58, 3.62)
ax1.set_ylim(0, 28.0)
ax1.set_ylabel("Release-Blocker Count (xhigh Audit)")
ax1.set_title("A. Pre-Unseal xhigh Audit Funnel")
ax1.grid(axis="y", linestyle="--", alpha=0.35)
ax1.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#CCCCCC", fontsize=7.6)

# =============================================================================
# Panel B: Audited ALOI-CALIB L2 Signals & Sensitivity (100% Exact Disk CSV)
# =============================================================================
ax2 = fig.add_subplot(gs[0, 1])

# Load exact audited numbers directly from R46-C1 CSVs & JSON!
import json
gc = json.loads((WT / "experiments/R46-C1_aloi_calib_remediation_lock/r46_gate_a_b_c.json").read_text())
pts = [0.0] * 6
los = [0.0] * 6
his = [0.0] * 6

with (WT / "experiments/R46-C1_aloi_calib_remediation_lock/r46_aloi_calib_twoaxis.csv").open() as f:
    for r in csv.DictReader(f):
        if r["level"] == "L2" and r["cal_mode"] == "subset_beta" and r["receiver"] == "strong_rx_fa_cp" and r["pair_chosen"] == "110" and abs(float(r["w"]) - 0.20) < 1e-9:
            pts[1] = float(r["Full_minus_Six_nat"]) * 1000.0
            los[1] = float(r["Full_minus_Six_ci95_lo"]) * 1000.0
            his[1] = float(r["Full_minus_Six_ci95_hi"]) * 1000.0
            pts[3] = float(r["D_minus_Static_nat"]) * 1000.0
            pts[4] = float(r["Full_minus_Static_nat"]) * 1000.0
            los[4] = float(r["Full_ci95_lo"]) * 1000.0
            his[4] = float(r["Full_ci95_hi"]) * 1000.0
            ni_lo = float(r["D_ni95_ci95_lo"]) * 1000.0
            d_ratio = float(r["D_over_Full"]) * 100.0

# INT8 strong_rx w=0.20 (FP32-u1 normalized units) from r46_gate_a_b_c.json
i8 = gc["gate_c"]["strong_rx_w020"]
pts[2] = float(i8["INT8_Full_minus_Six"]) * 1000.0
los[2] = float(i8["INT8_Full_minus_Six_ci95"][0]) * 1000.0
his[2] = float(i8["INT8_Full_minus_Six_ci95"][1]) * 1000.0

with (WT / "experiments/R46-C1_aloi_calib_remediation_lock/r46_aloi_calib_50_50_sensitivity.csv").open() as f:
    for r in csv.DictReader(f):
        if r.get("partition") == "last50_to_first50" and r.get("pair") == "101" and r.get("route_mode") == "refit_beta_fixed_FFCFFCC" and abs(float(r["w"]) - 0.20) < 1e-9:
            pts[5] = float(r["Full_minus_Static_nat"]) * 1000.0
            los[5] = float(r["Full_ci95_lo"]) * 1000.0
            his[5] = float(r["Full_ci95_hi"]) * 1000.0

labels = [
    "R28 FA (110)\nw=0.23 F-Six",
    "SR FFCFFCC (110)\nw=0.20 F-Six",
    "SR INT8 (110, u/u1)\nw=0.20 F-Six",
    "SR FFCFFCC (110)\nw=0.20 D-Static",
    "SR FFCFFCC (110)\nw=0.20 F-Static",
    "50/50 SR (101)\nlast50->first50",
]
cols = [C_SLATE, C_TEAL, C_LBLUE, C_NAVY, C_NAVY, C_RED]
y = np.arange(len(labels))

ax2.axvline(0.0, color="#333333", linestyle="--", linewidth=0.9, zorder=1)
for i in range(len(labels)):
    if i == 0:
        ax2.scatter(pts[i], y[i], color=cols[i], s=50, zorder=4, marker="X")
        ax2.text(0.9, y[i], "0.00 (w_hi = 0.2286 < 0.23)", va="center", ha="left", fontsize=7.8, color=C_SLATE, fontweight="bold")
    elif i == 3:
        ax2.scatter(pts[i], y[i], color=cols[i], s=54, zorder=4, marker="D", edgecolor="#1A1A1A", linewidth=0.6)
        ax2.text(pts[i] + 0.9, y[i], f"+{pts[i]:.2f} ({d_ratio:.1f}% Full; NI L95=+{ni_lo:.2f})", va="center", ha="left", fontsize=7.7, color=C_NAVY, fontweight="bold")
    elif i == 5:
        ax2.errorbar(
            pts[i], y[i], xerr=[[pts[i] - los[i]], [his[i] - pts[i]]],
            fmt="o", color=cols[i], ecolor=cols[i], elinewidth=1.8, capsize=3.5, markersize=6.0,
            markeredgecolor="#1A1A1A", markeredgewidth=0.5, zorder=4,
        )
        ax2.text(pts[i], y[i] - 0.34, f"+{pts[i]:.2f} [{los[i]:.2f}, +{his[i]:.2f}] (CI crosses 0)", va="bottom", ha="center", fontsize=7.6, color=C_RED, fontweight="bold")
    else:
        ax2.errorbar(
            pts[i], y[i], xerr=[[pts[i] - los[i]], [his[i] - pts[i]]],
            fmt="o", color=cols[i], ecolor=cols[i], elinewidth=1.8, capsize=3.5, markersize=6.0,
            markeredgecolor="#1A1A1A", markeredgewidth=0.5, zorder=4,
        )
        suf = " (norm)" if i == 2 else ""
        ax2.text(his[i] + 0.75, y[i], f"+{pts[i]:.2f} [+{los[i]:.2f}, +{his[i]:.2f}]{suf}", va="center", ha="left", fontsize=7.6, color=cols[i], fontweight="bold")

ax2.set_yticks(y)
ax2.set_yticklabels(labels, fontsize=8.0)
ax2.set_ylim(6.65, -0.65)
ax2.set_xlim(-6.2, 31.5)
ax2.set_xlabel("Audited ALOI-CALIB L2 Gain (mnat = 10⁻³ nat; 95% Object CI)")
ax2.set_title("B. Audited ALOI-CALIB L2 Signals & Sensitivity")
ax2.grid(axis="x", linestyle="--", alpha=0.35)

# Clean non-overlapping callout strictly below row 5 (y in [5.75, 6.55])
ax2.text(
    0.50, 0.035,
    "External Boundary: +1-blk Reversible Interleaver lambda* = +85.19 mnat (~26× Full-Six)",
    transform=ax2.transAxes, ha="center", va="bottom", fontsize=7.5, fontweight="bold",
    bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFF8E7", edgecolor=C_AMBER, linewidth=0.85),
    color="#5A3E00",
)

# =============================================================================
# Panel C: Rolling 6.00 A800 GPU-Hour Accounting
# =============================================================================
ax3 = fig.add_subplot(gs[0, 2])
cats = [
    "R1–R44 Prior\n(R43–44 = 0 m)",
    "R45 CALIB+VAR\n(incl. bug/fail)",
    "R46 CALIB Fix\n(Att0 + Att1)",
    "R47–R48 Qual\n(CUDA Probe)",
    "Reserved Max\nR49 Confirm",
    "Unallocated\nFree Quota",
]
mins = np.array([117.9812, 31.4015, 29.8632, 0.4500, 25.0000, 155.3041])
bar_cols = [C_SLATE, C_AMBER, C_NAVY, C_TEAL, C_PURPLE, "#D9E4EC"]
hatches = ["", "", "", "", "//", ""]

y3 = np.arange(len(cats))
bars = ax3.barh(y3, mins, height=0.56, color=bar_cols, edgecolor="#1A1A1A", linewidth=0.6)
for bar, h in zip(bars, hatches):
    if h:
        bar.set_hatch(h)

for i, m in enumerate(mins):
    pct = 100.0 * m / 360.0
    ax3.text(m + 3.5, y3[i], f"{m:.2f} m ({pct:.1f}%)", va="center", ha="left", fontsize=7.9,
             fontweight="bold" if i in (3, 4, 5) else "normal", color="#1A1A1A")

ax3.set_yticks(y3)
ax3.set_yticklabels(cats, fontsize=8.0)
ax3.invert_yaxis()
ax3.set_xlim(0, 255)
ax3.set_xlabel("A800 GPU Minutes (Rolling 360.0-m / 6.00-h Cap)")
ax3.set_title("C. Rolling 6.00 GPU-h Quota (R1–R48)")
ax3.grid(axis="x", linestyle="--", alpha=0.35)

# Put summary box strictly in the wide-open middle-right empty space (rows 1..4)!
ax3.text(
    0.97, 0.52,
    "Used: 179.70 m (49.9%)\nFree: 180.30 m (50.1%)\nPost-Confirm >= 155.3 m",
    transform=ax3.transAxes, ha="right", va="center", fontsize=7.7, fontweight="bold",
    bbox=dict(boxstyle="round,pad=0.36", facecolor=C_BG_OK, edgecolor=C_TEAL, linewidth=0.85),
    color="#154F47",
)

png_path = OUT_DIR / "fig_R48_most_explanatory.png"
pdf_path = OUT_DIR / "fig_R48_most_explanatory.pdf"
fig.savefig(png_path, dpi=300)
fig.savefig(pdf_path)
plt.close(fig)
print(f"PANEL_B_EXACT: Full-Six={pts[1]:.4f} [{los[1]:.4f}, {his[1]:.4f}] | INT8={pts[2]:.4f} [{los[2]:.4f}, {his[2]:.4f}] | D={pts[3]:.4f} ({d_ratio:.2f}%, NI_lo={ni_lo:.4f}) | Full-St={pts[4]:.4f} [{los[4]:.4f}, {his[4]:.4f}] | 101_worst={pts[5]:.4f} [{los[5]:.4f}, {his[5]:.4f}]")
print(f"SAVED: {png_path} ({png_path.stat().st_size} B)")
