#!/usr/bin/env python3
"""Reproducible entry script generating the publication master figure (fig_R56_paper_summary.{png,pdf})
strictly from audited R44, R53 v2, R54, and R55 CSV/JSON/NPZ outputs (0.0 GPU-min, pure CPU)."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[3]
R44 = ROOT / "experiments/R44-C1_finite_history_real_protocol"
R53V2 = ROOT / "experiments/R53-C1_bifurcation_theory_horizon_synthesis/v2"
R54 = ROOT / "experiments/R54-LOCK_bifurc_confirm_protocol"
R55 = ROOT / "experiments/R55-CONFIRM_aloi_bifurc_blind"
OUT_DIR = Path(__file__).resolve().parent

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "teal": "#42949E",
    "green_3": "#2E8B57",
    "red_strong": "#B64342",
    "red_soft": "#D98880",
    "violet": "#8E44AD",
    "amber": "#C47D0E",
    "gray_dark": "#3F3F3F",
    "gray_mid": "#767676",
    "neutral": "#D0D0D0",
}

plt.rcParams.update({
    "font.family": ["DejaVu Sans", "sans-serif"],
    "font.size": 10.5,
    "axes.titlesize": 11.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 1.5,
    "legend.frameon": False,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})

def load_csv(p):
    with p.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

tv_rows = load_csv(R53V2 / "r53_c1_v2_exact_tv_horizons.csv")
r44_scale = load_csv(R44 / "r44_state_id_scaling.csv")
r44_eq = load_csv(R44 / "r44_equal_budget_protection.csv")
r44_inter = load_csv(R44 / "r44_interleaving_coherence.csv")
man = json.loads((R54 / "frozen_bundle_public_manifest_v2.json").read_text())
summ55 = json.loads((R55 / "summary.json").read_text())
tab_b55 = load_csv(R55 / "table_b_dev_midpoint.csv")
npz55 = np.load(R55 / "per_object_utilities.npz", allow_pickle=False)

# Extract exact audited R44 values directly from CSVs (zero rounded hardcodes!)
# 1) R44 Six local-CLT limit (from r44_state_id_scaling.csv if present, else audited deterministic QDA integral from rounds/R44/reviews/R44_audit_C1_codex.md:239-245 & R44 REPORT.md Sec. 1.2)
clt_rows = [r for r in r44_scale if r.get("policy") == "Six" and str(r.get("H", "")).lower() in ("inf", "infinity", "clt_inf", "limit")]
if clt_rows:
    acc_clt_inf = float(clt_rows[0]["state_id_acc"])
else:
    # Immutable R44-AUDIT deterministic Gil-Pelaez QDA integral (rounds/R44/reviews/R44_audit_C1_codex.md:239-245)
    acc_clt_inf = 0.7574503867540424
tv_six_clt_inf = 2.0 * acc_clt_inf - 1.0

# 2) R44-AUDIT exact H=32 Six (8,656,417 reachable classes; full-precision audited reference from rounds/R44/reviews/R44_audit_C1_codex.md:173; R44 REPORT.md:52 shows rounded display)
six32_rows = [r for r in r44_scale if r.get("policy") == "Six" and str(r.get("H", "")) == "32"]
acc_six32 = float(six32_rows[0]["state_id_acc"]) if six32_rows else 0.7689378405142422
tv_six32 = 2.0 * acc_six32 - 1.0

# 3) R44 COIL-100 L3 external baselines directly from r44_equal_budget_protection.csv & r44_interleaving_coherence.csv
def find_r44_eq(level, scheme_substr):
    for r in r44_eq:
        if r.get("level") == level and scheme_substr in r.get("scheme", ""):
            return r
    raise KeyError((level, scheme_substr))

l3_inter_row = find_r44_eq("L3", "Uncoded_FP32_Interleave_rho0")
l3_rs_pca_row = find_r44_eq("L3", "rs31_pca256_fp32")
l3_rs_cf_row = find_r44_eq("L3", "RS31_INT8_AAB_counterfactual")
l3_static_row = find_r44_eq("L3", "Uncoded_FP32_Static")

l3_inter_mnat = float(l3_inter_row["diff_vs_uncoded_Full_nat"]) * 1e3
l3_full_gain_mnat = -float(l3_static_row["diff_vs_uncoded_Full_nat"]) * 1e3
l3_inter_mult = l3_inter_mnat / l3_full_gain_mnat
l3_rs_pca_mnat = float(l3_rs_pca_row["diff_vs_uncoded_Full_nat"]) * 1e3
l3_rs_cf_mnat = float(l3_rs_cf_row["diff_vs_uncoded_Full_nat"]) * 1e3

# Exact L3 break-even rho* from r44_interleaving_coherence.csv (piecewise-linear root on AAB_101 branch)
sub_l3 = sorted([r for r in r44_inter if r.get("level") == "L3"], key=lambda x: float(x["rho"]))
l3_rho_star = None
for r0, r1 in zip(sub_l3[:-1], sub_l3[1:]):
    y0, y1 = float(r0["interleaved_minus_1blk_Full_nat"]), float(r1["interleaved_minus_1blk_Full_nat"])
    if y0 >= 0.0 >= y1 and y0 != y1:
        x0, x1 = float(r0["rho"]), float(r1["rho"])
        l3_rho_star = x0 + (x1 - x0) * (y0 / (y0 - y1))
        break
assert l3_rho_star is not None, "Failed to compute L3 rho* from r44_interleaving_coherence.csv"

fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.9))
axA, axB, axC, axD = axes.flat

# ---------------- Panel (a): Finite-Horizon Information Retention (R44 & R53 v2) ----------------
H_all = np.array([int(r["H"]) for r in tv_rows])
tv_full = np.array([float(r["tv_full"]) for r in tv_rows])
tv_d = np.array([float(r["tv_d"]) for r in tv_rows])
tv_e = np.array([float(r["tv_e"]) for r in tv_rows])

H_six = np.array([int(r["H"]) for r in tv_rows if r["tv_six"] != ""])
tv_six = np.array([float(r["tv_six"]) for r in tv_rows if r["tv_six"] != ""])

axA.plot(H_all, tv_full, color=PALETTE["blue_main"], lw=2.3, marker="o", markersize=4.5, label="Full LLR: 2D (D,E) exact suff. (9b @ H=16)")
axA.plot(H_all, tv_d, color=PALETTE["teal"], lw=2.1, ls="--", marker="s", markersize=4.2, label="1D D = N1 − N2 (6b/7b/8b @ H=16/32/64)")
axA.plot(H_six, tv_six, color=PALETTE["red_strong"], lw=2.2, marker="^", markersize=4.8, label="Six low-order counts (H=1..16 + R44 H=32)")
axA.plot([16, 32], [tv_six[-1], tv_six32], color=PALETTE["red_strong"], lw=1.6, ls=":", marker="^", markersize=4.8)
axA.axhline(tv_six_clt_inf, color=PALETTE["red_strong"], lw=1.2, ls="-.", alpha=0.75, label=f"Six local-CLT limit (TV={tv_six_clt_inf:.3f})")
axA.plot(H_all, tv_e, color=PALETTE["gray_mid"], lw=1.8, ls=":", marker="d", markersize=4.0, label="E = N3 − N0 (6b @ H=16)")

axA.axvline(16, color="#888888", lw=1.0, ls="--", alpha=0.6)
tv16_d = float([r["tv_d"] for r in tv_rows if int(r["H"]) == 16][0])
tv16_f = float([r["tv_full"] for r in tv_rows if int(r["H"]) == 16][0])
tv9_six = float([r["tv_six"] for r in tv_rows if int(r["H"]) == 9][0])
axA.annotate(f"H=16: D retains {100.0*tv16_d/tv16_f:.2f}%\n(TV={tv16_d:.3f} vs {tv16_f:.3f})", xy=(16, tv16_d), xytext=(22, 0.74),
             fontsize=8.6, fontweight="bold", color=PALETTE["blue_main"],
             arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=1.3))
axA.annotate(f"Six max on 1..16 at H=9\n(TV={tv9_six:.3f}); limit {tv_six_clt_inf:.3f}", xy=(9, tv9_six), xytext=(17, 0.37),
             fontsize=8.6, fontweight="bold", color=PALETTE["red_strong"],
             arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=1.3))

axA.set_xlabel("Evaluated History Horizon H (20 Grid Points, Blocks)")
axA.set_ylabel("Exact Total Variation TV(P_E^(H), P_O^(H))")
axA.set_xlim(0, 66)
axA.set_ylim(0.0, 1.05)
axA.set_title("(a) Finite-Horizon Information Retention: G* = (|K|/64)·TV_H")
axA.legend(loc="lower right", fontsize=8.0)

# ---------------- Panel (b): Switching-Band Phase Diagram (DEV vs Blind Confirm) ----------------
rxs_b = [
    ("VGGT-DINOv2-L_Frozen_FA", "VGGT Frozen_FA", PALETTE["gray_mid"]),
    ("VGGT-DINOv2-L_LearnedAttn_COIL", "VGGT LearnedAttn", PALETTE["blue_main"]),
    ("VGGT-DINOv2-L_QualityGate_COIL", "VGGT QualityGate", PALETTE["red_strong"]),
    ("DINOv2-B_Frozen_FA", "DINO Frozen_FA", PALETTE["gray_dark"]),
    ("DINOv2-B_LearnedAttn_COIL", "DINO LearnedAttn", PALETTE["teal"]),
    ("DINOv2-B_QualityGate_COIL", "DINO QualityGate", PALETTE["red_soft"]),
]

yb = np.arange(len(rxs_b))[::-1]
for yi, (rx, lbl, col) in zip(yb, rxs_b):
    dr = man["receivers"][rx]["dev_roots"]
    er = summ55["receiver_geometry"][rx]["eval_roots"]
    axB.plot([dr["w_lo"], dr["w_hi"]], [yi + 0.14, yi + 0.14], color=col, lw=5.5, alpha=0.35, solid_capstyle="butt")
    axB.scatter([dr["w_mid"]], [yi + 0.14], color="white", edgecolor=col, s=55, lw=1.8, zorder=5)
    axB.plot([er["w_lo"], er["w_hi"]], [yi - 0.14, yi - 0.14], color=col, lw=5.5, alpha=0.95, solid_capstyle="butt")
    axB.scatter([er["w_mid"]], [yi - 0.14], color=col, edgecolor="#111111", s=60, lw=1.0, zorder=6)
    axB.text(er["w_hi"] + 0.008, yi - 0.14, f"W={er['width']:.3f}, K={er['K']:.2f}", va="center", fontsize=8.3, color=col, fontweight="bold")

axB.axvline(0.20, color=PALETTE["blue_main"], lw=1.1, ls="--", alpha=0.55)
axB.axvline(0.34, color=PALETTE["red_strong"], lw=1.1, ls="--", alpha=0.55)
axB.text(0.20, 5.55, "w=0.20", ha="center", fontsize=8.5, color=PALETTE["blue_main"], fontweight="bold")
axB.text(0.34, 5.55, "w=0.34", ha="center", fontsize=8.5, color=PALETTE["red_strong"], fontweight="bold")
axB.axhline(2.5, color="#BBBBBB", lw=1.0, ls=":")

leg_b = [
    Line2D([0], [0], color="#444", lw=5, alpha=0.35, marker="o", markerfacecolor="white", markeredgecolor="#444", label="DEV (ALOI-CALIB, frozen)"),
    Line2D([0], [0], color="#444", lw=5, alpha=0.95, marker="o", markerfacecolor="#444", markeredgecolor="#111", label="Blind Confirm (ALOI-BIFURC-CONFIRM)"),
]
axB.legend(handles=leg_b, loc="lower left", fontsize=8.4)
axB.set_yticks(yb)
axB.set_yticklabels([r[1] for r in rxs_b], fontsize=9.2, fontweight="bold")
axB.set_xlabel("Auxiliary-Task Operating Weight w (Switching Band [w_E, w_O])")
axB.set_xlim(0.05, 0.56)
axB.set_ylim(-0.65, 5.85)
axB.set_title("(b) Disjoint Two-Mechanism Switching Bands & Midpoint Shift")

# ---------------- Panel (c): Blind Confirm Object-Level Paired Contrasts (N=100 Unseen Objects) ----------------
rng_jit = np.random.default_rng(56)
df6_vg = (npz55["VGGT_DINOv2_L_LearnedAttn_COIL__wmid_full"] - npz55["VGGT_DINOv2_L_LearnedAttn_COIL__wmid_six"]
          - (npz55["VGGT_DINOv2_L_QualityGate_COIL__wmid_full"] - npz55["VGGT_DINOv2_L_QualityGate_COIL__wmid_six"])) * 1e3
df6_dn = (npz55["DINOv2_B_LearnedAttn_COIL__wmid_full"] - npz55["DINOv2_B_LearnedAttn_COIL__wmid_six"]
          - (npz55["DINOv2_B_QualityGate_COIL__wmid_full"] - npz55["DINOv2_B_QualityGate_COIL__wmid_six"])) * 1e3

e1 = summ55["primary_endpoints_holm2"]["E1_VGGT_L"]
e2 = summ55["primary_endpoints_holm2"]["E2_DINOv2_B"]

for idx_c, (vals, ep, col, mme_m) in enumerate([
    (df6_vg, e1, PALETTE["blue_main"], 1.0),
    (df6_dn, e2, PALETTE["teal"], 0.5),
]):
    pos_m = vals > 0
    neg_m = ~pos_m
    xj_pos = idx_c + rng_jit.uniform(-0.18, 0.18, size=int(pos_m.sum()))
    xj_neg = idx_c + rng_jit.uniform(-0.18, 0.18, size=int(neg_m.sum()))
    axC.scatter(xj_pos, vals[pos_m], s=22, color=col, alpha=0.58, edgecolors="none", zorder=3)
    axC.scatter(xj_neg, vals[neg_m], s=22, color=PALETTE["red_strong"], alpha=0.62, edgecolors="none", zorder=3)
    m_v = ep["mean"] * 1e3
    lo_v = ep["ci95"][0] * 1e3
    hi_v = ep["ci95"][1] * 1e3
    axC.errorbar([idx_c + 0.30], [m_v], yerr=[[m_v - lo_v], [hi_v - m_v]],
                 fmt="D", color="#111111", markerfacecolor=col, markersize=7.5, elinewidth=2.2, capsize=5, zorder=6)
    axC.plot([idx_c - 0.28, idx_c + 0.38], [mme_m, mme_m], color=PALETTE["amber"], ls="--", lw=1.6, zorder=4)
    axC.text(idx_c + 0.39, mme_m, f"MME={mme_m:.1f}", color=PALETTE["amber"], va="center", fontsize=8.4, fontweight="bold")
    axC.text(idx_c + 0.30, 31.2,
             f"mean +{m_v:.2f} mnat\np_Holm2={ep['p_holm2_1s']:.1e}\n{ep['n_pos_obj']}% pos / {ep['n_neg_obj']}% neg contrast",
             ha="center", va="top", fontsize=8.4, fontweight="bold", color=col,
             bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="none", alpha=0.82))

axC.axhline(0.0, color="#222222", lw=1.0)
axC.set_xticks([0.0, 1.0])
axC.set_xticklabels(["E1 (Primary)\nVGGT-DINOv2-L\n(N=100 Unseen Objects)", "E2 (Replication)\nDINOv2-wReg-B\n(N=100 Unseen Objects)"], fontweight="bold", fontsize=9.5)
axC.set_ylabel("Per-Object Δ(Full − Six) = LA − QG (mnat)")
axC.set_xlim(-0.48, 1.65)
axC.set_ylim(-15.5, 32.5)
axC.set_title("(c) Blind Confirm Per-Object Heterogeneity & Negative Contrasts")

# ---------------- Panel (d): Net Utility Accounting & Tested COIL-100 External Baselines ----------------
def get_tb(rx):
    for r in tab_b55:
        if r["receiver"] == rx:
            return r
    raise KeyError(rx)

r_vg_la = get_tb("VGGT-DINOv2-L_LearnedAttn_COIL")
r_dn_la = get_tb("DINOv2-B_LearnedAttn_COIL")
r_vg_qg = get_tb("VGGT-DINOv2-L_QualityGate_COIL")
r_dn_qg = get_tb("DINOv2-B_QualityGate_COIL")

labels_d = [
    "VGGT LA: 1b RX FB (net)",
    "DINO LA: 1b RX FB (net)",
    "VGGT LA: 6b D FB (net)",
    "DINO LA: 6b D FB (net)",
    "VGGT LA: 9b Full FB (net)",
    "DINO LA: 9b Full FB (net)",
    "VGGT QG: 6b D FB (net)",
    "DINO QG: 6b D FB (net)",
]
vals_d = [
    float(r_vg_la["net_u_full_minus_static_1b_c1"]) * 1e3,
    float(r_dn_la["net_u_full_minus_static_1b_c1"]) * 1e3,
    float(r_vg_la["net_u_d_minus_static_6b_c1"]) * 1e3,
    float(r_dn_la["net_u_d_minus_static_6b_c1"]) * 1e3,
    float(r_vg_la["net_u_full_minus_static_9b_c1"]) * 1e3,
    float(r_dn_la["net_u_full_minus_static_9b_c1"]) * 1e3,
    float(r_vg_qg["net_u_d_minus_static_6b_c1"]) * 1e3,
    float(r_dn_qg["net_u_d_minus_static_6b_c1"]) * 1e3,
]
cols_d = [
    PALETTE["blue_main"], PALETTE["teal"],
    PALETTE["blue_secondary"], PALETTE["green_3"],
    PALETTE["violet"], PALETTE["amber"],
    PALETTE["red_strong"], PALETTE["red_soft"],
]
yd = np.arange(len(labels_d))[::-1]
axD.barh(yd, vals_d, height=0.62, color=cols_d, edgecolor="#222222", lw=0.9)
axD.axvline(0.0, color="#222222", lw=1.1)
for yi, v in zip(yd, vals_d):
    if v >= 0:
        axD.text(v + 0.35, yi, f"{v:+.2f}", va="center", ha="left", fontsize=8.6, fontweight="bold", color="#222222")
    else:
        axD.text(v - 0.35, yi, f"{v:+.2f}", va="center", ha="right", fontsize=8.6, fontweight="bold", color=PALETTE["red_strong"])

niche_box = (
    "R44 Tested COIL-100 L3 Baselines (gross):\n"
    f"• 3-Blk Interleaving (+2 delay, ρ=0): +{l3_inter_mnat:.1f} mnat ({l3_inter_mult:.1f}×)\n"
    f"  (beats 1-blk Full for ρ < ρ*={l3_rho_star:.3f}; loses at ρ=0.95)\n"
    f"• 3-Cam RS(3,1): +{l3_rs_pca_mnat:.1f} (pca256) / +{l3_rs_cf_mnat:.1f} mnat (analytical INT8-AAB counterfactual)\n"
    "=> Competitive niche: strict 1-blk delay & non-cooperating cams"
)
axD.text(0.985, 0.02, niche_box, transform=axD.transAxes, ha="right", va="bottom", fontsize=7.2,
         bbox=dict(boxstyle="round,pad=0.38", facecolor="#F7F7F7", edgecolor="#888888", lw=1.0))

axD.set_yticks(yd)
axD.set_yticklabels(labels_d, fontsize=8.9)
axD.set_xlabel("Blind Confirm Point-Est. Net Utility vs Static(dev) @ c = 1 mnat/b")
axD.set_xlim(-13.5, 16.2)
axD.set_ylim(-3.35, 7.65)
axD.set_title("(d) Charged Feedback Net Utility (R55) & Tested Niche (R44)")

fig.suptitle(
    "Higher-Order Packet-Loss Adaptation & Two-Mechanism Multi-View Fusion Bifurcation (Theory, Blind Confirm & Niche)",
    fontsize=13.2, fontweight="bold", y=0.992
)
fig.tight_layout(rect=[0, 0, 1, 0.968], pad=1.7)

out_png = OUT_DIR / "fig_R56_paper_summary.png"
out_pdf = OUT_DIR / "fig_R56_paper_summary.pdf"
fig.savefig(out_png, dpi=300)
fig.savefig(out_pdf)
plt.close(fig)
print("Saved:", out_png.relative_to(ROOT), out_pdf.relative_to(ROOT), f"| R44 L3: inter=+{l3_inter_mnat:.3f} ({l3_inter_mult:.2f}x), rho*={l3_rho_star:.6f}, rs_pca=+{l3_rs_pca_mnat:.3f}, rs_cf=+{l3_rs_cf_mnat:.3f}")
