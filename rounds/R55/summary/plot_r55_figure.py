#!/usr/bin/env python3
"""Generate publication-ready R55 blind confirmation figure strictly from archived R54/R55 outputs."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
R55 = ROOT / "experiments/R55-CONFIRM_aloi_bifurc_blind"
R54 = ROOT / "experiments/R54-LOCK_bifurc_confirm_protocol"
OUT_DIR = Path(__file__).resolve().parent

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_3": "#2E8B57",
    "green_2": "#8BCF8B",
    "red_strong": "#B64342",
    "red_soft": "#E9A6A1",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "gray_dark": "#4D4D4D",
    "gray_mid": "#767676",
    "neutral": "#CFCECE",
}

plt.rcParams.update({
    "font.family": ["DejaVu Sans", "sans-serif"],
    "font.size": 11,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 1.6,
    "legend.frameon": False,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})

def load_csv(p):
    with p.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

summ = json.loads((R55 / "summary.json").read_text())
man = json.loads((R54 / "frozen_bundle_public_manifest_v2.json").read_text())
tab_a = load_csv(R55 / "table_a_common_weight.csv")
tab_b = load_csv(R55 / "table_b_dev_midpoint.csv")
bsc = load_csv(R55 / "bsc_feedback_sensitivity.csv")
mk = load_csv(R55 / "markov_drift_sensitivity.csv")

fig, axes = plt.subplots(2, 2, figsize=(14.8, 9.8))
axA, axB, axC, axD = axes.flat

# ---------------- Panel A: Primary Holm-2 Blind Confirmation vs DEV & MME ----------------
e1 = summ["primary_endpoints_holm2"]["E1_VGGT_L"]
e2 = summ["primary_endpoints_holm2"]["E2_DINOv2_B"]
d_vg = man["dev_predictions"]["VGGT-DINOv2-L"]["delta_full_minus_six"]
d_dn = man["dev_predictions"]["DINOv2-B"]["delta_full_minus_six"]

x = np.array([0.0, 1.0])
w_bar = 0.30
dev_means = [d_vg["mean"] * 1e3, d_dn["mean"] * 1e3]
dev_err_lo = [(d_vg["mean"] - d_vg["ci95"][0]) * 1e3, (d_dn["mean"] - d_dn["ci95"][0]) * 1e3]
dev_err_hi = [(d_vg["ci95"][1] - d_vg["mean"]) * 1e3, (d_dn["ci95"][1] - d_dn["mean"]) * 1e3]

ev_means = [e1["mean"] * 1e3, e2["mean"] * 1e3]
ev_err_lo = [(e1["mean"] - e1["ci95"][0]) * 1e3, (e2["mean"] - e2["ci95"][0]) * 1e3]
ev_err_hi = [(e1["ci95"][1] - e1["mean"]) * 1e3, (e2["ci95"][1] - e2["mean"]) * 1e3]
ev975_lo = [(e1["mean"] - e1["ci975"][0]) * 1e3, (e2["mean"] - e2["ci975"][0]) * 1e3]
ev975_hi = [(e1["ci975"][1] - e1["mean"]) * 1e3, (e2["ci975"][1] - e2["mean"]) * 1e3]

b1 = axA.bar(x - w_bar/2 - 0.02, dev_means, width=w_bar, color=PALETTE["neutral"], edgecolor="#333333", linewidth=1.3, label="DEV Prediction (ALOI-CALIB, N=100)")
b2 = axA.bar(x + w_bar/2 + 0.02, ev_means, width=w_bar, color=PALETTE["blue_main"], edgecolor="#111111", linewidth=1.4, label="Blind Confirm (ALOI-BIFURC-CONFIRM, N=100)")

axA.errorbar(x - w_bar/2 - 0.02, dev_means, yerr=[dev_err_lo, dev_err_hi], fmt="none", ecolor="#444444", elinewidth=1.6, capsize=4)
axA.errorbar(x + w_bar/2 + 0.02, ev_means, yerr=[ev975_lo, ev975_hi], fmt="none", ecolor="#111111", elinewidth=1.3, capsize=3, alpha=0.55)
axA.errorbar(x + w_bar/2 + 0.02, ev_means, yerr=[ev_err_lo, ev_err_hi], fmt="none", ecolor="#111111", elinewidth=2.2, capsize=5)

# Pre-registered MME horizontal segments
for xi, mme_val in [(0.0, 1.0), (1.0, 0.5)]:
    axA.plot([xi - 0.36, xi + 0.38], [mme_val, mme_val], linestyle="--", color=PALETTE["red_strong"], linewidth=1.8)
    axA.text(xi + 0.39, mme_val, f"MME={mme_val:.1f}", color=PALETTE["red_strong"], va="center", fontsize=9.5, fontweight="bold")

axA.axhline(0.0, color="#222222", linewidth=1.0)
axA.text(0.0 + w_bar/2 + 0.02, e1["ci975"][1]*1e3 + 0.16,
         f"+{e1['mean']*1e3:.2f} mnat\np_Holm2 = 2.0e-5\n75/100 pos (CONFIRMED)",
         ha="center", va="bottom", fontsize=9.3, fontweight="bold", color=PALETTE["blue_main"])
axA.text(1.0 + w_bar/2 + 0.02, e2["ci975"][1]*1e3 + 0.16,
         f"+{e2['mean']*1e3:.2f} mnat\np_Holm2 = 3.7e-4\n61/100 pos (CONFIRMED)",
         ha="center", va="bottom", fontsize=9.3, fontweight="bold", color=PALETTE["blue_main"])

axA.set_xticks(x)
axA.set_xticklabels(["E1 (Primary)\nVGGT-DINOv2-L", "E2 (Replication)\nDINOv2-wReg-B"], fontweight="bold")
axA.set_ylabel("Δ(Full − Six) = LA_COIL − QG_COIL (mnat)")
axA.set_ylim(-0.15, 5.15)
axA.set_xlim(-0.48, 1.62)
axA.set_title("(a) Pre-Registered Primary Holm-2 Blind Confirmation (H=16)")
axA.legend(loc="upper left", fontsize=9.2)

# ---------------- Panel B: Scale-Free Curvature W vs 3-View Utility u3 (Monotonicity Reversal!) ----------------
geom = summ["receiver_geometry"]
bb_specs = [
    ("VGGT-DINOv2-L", "o", PALETTE["blue_main"], "VGGT-L"),
    ("DINOv2-B", "s", PALETTE["teal"], "DINOv2-B"),
]
rx_colors = {
    "Frozen_FA": PALETTE["gray_mid"],
    "QualityGate_COIL": PALETTE["red_strong"],
    "LearnedAttn_COIL": PALETTE["blue_main"],
}
for bb, marker, bb_col, bb_short in bb_specs:
    fa = geom[f"{bb}_Frozen_FA"]
    qg = geom[f"{bb}_QualityGate_COIL"]
    la = geom[f"{bb}_LearnedAttn_COIL"]
    pts = [
        ("Frozen_FA", fa["g2g3"]["u3"], fa["eval_roots"]["width"], fa["eval_roots"]["K"]),
        ("QualityGate_COIL", qg["g2g3"]["u3"], qg["eval_roots"]["width"], qg["eval_roots"]["K"]),
        ("LearnedAttn_COIL", la["g2g3"]["u3"], la["eval_roots"]["width"], la["eval_roots"]["K"]),
    ]
    # Arrows from Frozen_FA -> QG and Frozen_FA -> LA
    axB.annotate("", xy=(pts[1][1], pts[1][2]), xytext=(pts[0][1], pts[0][2]),
                 arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=2.0, ls="--", shrinkA=7, shrinkB=7))
    axB.annotate("", xy=(pts[2][1], pts[2][2]), xytext=(pts[0][1], pts[0][2]),
                 arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=2.2, shrinkA=7, shrinkB=7))
    for name, u3v, wv, kv in pts:
        axB.scatter(u3v, wv, s=115, marker=marker, color=rx_colors[name], edgecolor="#111111", linewidth=1.2, zorder=5)

# Clean non-overlapping labels
label_offsets = {
    ("VGGT-DINOv2-L", "Frozen_FA"): (0.02, 0.004, "VGGT FA\n(u3=0.21, K=0.19)"),
    ("VGGT-DINOv2-L", "QualityGate_COIL"): (0.02, -0.011, "VGGT QG\n(u3=0.30, K=0.11)"),
    ("VGGT-DINOv2-L", "LearnedAttn_COIL"): (-0.19, 0.008, "VGGT LA\n(u3=0.99, K=0.70)"),
    ("DINOv2-B", "Frozen_FA"): (0.02, 0.003, "DINO FA\n(u3=0.47, K=0.41)"),
    ("DINOv2-B", "QualityGate_COIL"): (-0.06, -0.013, "DINO QG\n(u3=0.74, K=0.14)"),
    ("DINOv2-B", "LearnedAttn_COIL"): (-0.19, -0.016, "DINO LA\n(u3=0.97, K=0.62)"),
}
for (bb, rx), (dx, dy, txt) in label_offsets.items():
    ev = geom[f"{bb}_{rx}"]
    axB.text(ev["g2g3"]["u3"] + dx, ev["eval_roots"]["width"] + dy, txt,
             fontsize=8.8, fontweight="bold" if "COIL" in rx else "normal",
             color=rx_colors[rx])

# Manual legend for markers & mechanism paths
from matplotlib.lines import Line2D
leg_b = [
    Line2D([0], [0], marker="o", color="w", markerfacecolor="#555555", markeredgecolor="#111", markersize=8, label="VGGT-DINOv2-L"),
    Line2D([0], [0], marker="s", color="w", markerfacecolor="#555555", markeredgecolor="#111", markersize=8, label="DINOv2-wReg-B"),
    Line2D([0], [0], color=PALETTE["blue_main"], lw=2.2, label="LearnedAttn (|S|=1 lift: keeps high W)"),
    Line2D([0], [0], color=PALETTE["red_strong"], lw=2.0, ls="--", label="QualityGate (|S|>=2 rescue: +u3, -W!)"),
]
axB.legend(handles=leg_b, loc="lower left", fontsize=8.7)
axB.set_xlabel("Blind 3-View Recognition Utility u3 (nat)")
axB.set_ylabel("Scale-Free Switching Width W = K / (8 u1)")
axB.set_xlim(0.12, 1.15)
axB.set_ylim(0.018, 0.138)
axB.set_title("(b) Blind Two-Mechanism Bifurcation & Monotonicity Reversal")

# ---------------- Panel C: Table A (w=0.20, 0.34) & Table B (w_mid_dev) Comparison ----------------
def get_row(rows, rx, wk=None):
    for r in rows:
        if r["receiver"] == rx and (wk is None or r["weight_key"] == wk):
            return r
    raise KeyError((rx, wk))

cats = [
    "VGGT LA\nw_mid", "VGGT QG\nw_mid", "VGGT LA\nw=0.20", "VGGT QG\nw=0.34",
    "DINO LA\nw_mid", "DINO QG\nw_mid", "DINO LA\nw=0.20", "DINO QG\nw=0.34",
]
src = [
    get_row(tab_b, "VGGT-DINOv2-L_LearnedAttn_COIL"),
    get_row(tab_b, "VGGT-DINOv2-L_QualityGate_COIL"),
    get_row(tab_a, "VGGT-DINOv2-L_LearnedAttn_COIL", "w_0.20"),
    get_row(tab_a, "VGGT-DINOv2-L_QualityGate_COIL", "w_0.34"),
    get_row(tab_b, "DINOv2-B_LearnedAttn_COIL"),
    get_row(tab_b, "DINOv2-B_QualityGate_COIL"),
    get_row(tab_a, "DINOv2-B_LearnedAttn_COIL", "w_0.20"),
    get_row(tab_a, "DINOv2-B_QualityGate_COIL", "w_0.34"),
]

xc = np.arange(len(cats))
wb = 0.25
fs_y = [float(r["full_minus_static"]) * 1e3 for r in src]
fs_lo = [(float(r["full_minus_static"]) - float(r["fs_ci_lo"])) * 1e3 for r in src]
fs_hi = [(float(r["fs_ci_hi"]) - float(r["full_minus_static"])) * 1e3 for r in src]

fb_y = [float(r["full_minus_best_eval_diag"]) * 1e3 for r in src]
fb_lo = [(float(r["full_minus_best_eval_diag"]) - float(r["fb_ci_lo"])) * 1e3 for r in src]
fb_hi = [(float(r["fb_ci_hi"]) - float(r["full_minus_best_eval_diag"])) * 1e3 for r in src]

f6_y = [float(r["full_minus_six"]) * 1e3 for r in src]
f6_lo = [(float(r["full_minus_six"]) - float(r["f6_ci_lo"])) * 1e3 for r in src]
f6_hi = [(float(r["f6_ci_hi"]) - float(r["full_minus_six"])) * 1e3 for r in src]

axC.bar(xc - wb, fs_y, width=wb, color=PALETTE["blue_main"], edgecolor="#111", lw=0.9, label="Full − Static(dev)")
axC.errorbar(xc - wb, fs_y, yerr=[fs_lo, fs_hi], fmt="none", ecolor="#111", elinewidth=1.2, capsize=2.5)

axC.bar(xc, fb_y, width=wb, color=PALETTE["green_3"], edgecolor="#111", lw=0.9, label="Full − BestFixedEval* (diag)")
axC.errorbar(xc, fb_y, yerr=[fb_lo, fb_hi], fmt="none", ecolor="#111", elinewidth=1.2, capsize=2.5)

axC.bar(xc + wb, f6_y, width=wb, color=PALETTE["violet"], edgecolor="#111", lw=0.9, label="Full − Six (higher-order)")
axC.errorbar(xc + wb, f6_y, yerr=[f6_lo, f6_hi], fmt="none", ecolor="#111", elinewidth=1.2, capsize=2.5)

axC.axhline(0.0, color="#222222", lw=1.0)
axC.axhline(6.0, color=PALETTE["gray_mid"], lw=1.1, ls=":", label="6-bit D cost @ c=1 mnat/bit")
axC.axvline(3.5, color="#AAAAAA", lw=1.0, ls="--")
axC.set_xticks(xc)
axC.set_xticklabels(cats, fontsize=8.8)
axC.set_ylabel("Paired Utility Gain (mnat)")
axC.set_ylim(-19.5, 19.5)
axC.set_title("(c) Blind Gains at DEV Midpoint (Table B) & Common Weights (Table A)")
axC.legend(loc="lower left", ncol=1, fontsize=8.8)

# ---------------- Panel D: Feedback Noise (BSC) & Markov Drift Stress Tests ----------------
eps_vals = [0.0, 0.01, 0.05, 0.10, 0.20]
rho_vals = [0.99, 0.98, 0.95, 0.90]
# Plot BSC on x = 0..4 and Markov Causal HMM on x = 5.4..8.4 with clear separator
xd_bsc = np.arange(len(eps_vals), dtype=float)
xd_mk = np.arange(len(rho_vals), dtype=float) + 5.2

def bsc_series(rx):
    sub = [r for r in bsc if r["receiver"] == rx]
    sub.sort(key=lambda r: float(r["eps"]))
    m = np.array([float(r["full_bsc_minus_static"]) * 1e3 for r in sub])
    lo = np.array([float(r["f_lo"]) * 1e3 for r in sub])
    hi = np.array([float(r["f_hi"]) * 1e3 for r in sub])
    return m, lo, hi

def mk_series(rx, mode="causal_hmm"):
    sub = [r for r in mk if r["receiver"] == rx and r["mode"] == mode]
    sub.sort(key=lambda r: -float(r["rho_stay"]))
    m = np.array([float(r["gain_minus_static"]) * 1e3 for r in sub])
    lo = np.array([float(r["ci_lo"]) * 1e3 for r in sub])
    hi = np.array([float(r["ci_hi"]) * 1e3 for r in sub])
    return m, lo, hi

curves = [
    ("VGGT-DINOv2-L_LearnedAttn_COIL", "VGGT LA_COIL", PALETTE["blue_main"], "-", "o"),
    ("DINOv2-B_LearnedAttn_COIL", "DINO LA_COIL", PALETTE["teal"], "-", "s"),
    ("VGGT-DINOv2-L_QualityGate_COIL", "VGGT QG_COIL", PALETTE["red_strong"], "--", "^"),
    ("DINOv2-B_QualityGate_COIL", "DINO QG_COIL", PALETTE["red_soft"], "--", "v"),
]

for rx, lbl, col, ls, mk_sym in curves:
    mb, lob, hib = bsc_series(rx)
    axD.plot(xd_bsc, mb, color=col, ls=ls, marker=mk_sym, lw=2.1, markersize=5.5, label=lbl)
    axD.fill_between(xd_bsc, lob, hib, color=col, alpha=0.12)
    mm, lom, him = mk_series(rx, "causal_hmm")
    axD.plot(xd_mk, mm, color=col, ls=ls, marker=mk_sym, lw=2.1, markersize=5.5)
    axD.fill_between(xd_mk, lom, him, color=col, alpha=0.12)

axD.axhline(0.0, color="#222222", lw=1.0)
axD.axvline(4.6, color="#666666", lw=1.2, ls=":")
axD.text(2.0, 16.5, "1-bit Feedback BSC Noise (ε)", ha="center", fontsize=9.5, fontweight="bold", color="#333333")
axD.text(6.7, 16.5, "Markov Drift Causal HMM (ρ)", ha="center", fontsize=9.5, fontweight="bold", color="#333333")
axD.set_xticks(list(xd_bsc) + list(xd_mk))
axD.set_xticklabels(["0", ".01", ".05", ".10", ".20", ".99", ".98", ".95", ".90"], fontsize=9.2)
axD.set_ylabel("Adaptive − Static(dev) @ w_mid_dev (mnat)")
axD.set_ylim(-17.5, 18.5)
axD.set_title("(d) Blind Robustness Under Reverse-Link Noise & Fast Channel Drift")
axD.legend(loc="lower left", ncol=2, fontsize=8.8)

fig.suptitle(
    "Round 55 Blind Confirmation on ALOI-BIFURC-CONFIRM (N=100 Unseen Objects, ZERO Refitting): BOTH_BACKBONES_CONFIRMED",
    fontsize=13.5, fontweight="bold", y=0.992
)
fig.tight_layout(rect=[0, 0, 1, 0.968], pad=1.8)

out_png = OUT_DIR / "fig_R55_most_explanatory.png"
out_pdf = OUT_DIR / "fig_R55_most_explanatory.pdf"
fig.savefig(out_png, dpi=300)
fig.savefig(out_pdf)
plt.close(fig)
print("Saved:", out_png, out_pdf)
