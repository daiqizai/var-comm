#!/usr/bin/env python3
"""
Generate Round 4 & 4-Round Cumulative publication-quality 2x2 diagnostic synthesis figure
directly from Stage 4 & Stage 5 audited JSONs (EXP-R4-01, EXP-R4-02, EXP-R4-03, EXP-R4-04, plus confirmed holdouts if authorized),
following figures4papers house conventions (PALETTE, frameless legends, top/right spines off, PDF + 300-DPI PNG).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

WT_ROOT = Path(__file__).resolve().parents[1]
EXP_ROOT = WT_ROOT / "rounds" / "round4" / "experiments"
OUT_DIR = WT_ROOT / "rounds" / "round4" / "reports"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_3": "#5AAE61",
    "red_strong": "#B64342",
    "red_soft": "#E9A6A1",
    "neutral": "#8C8C8C",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "gold": "#D99B26",
}


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 10.4,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.1,
        "axes.linewidth": 1.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.width": 1.4,
        "ytick.major.width": 1.4,
        "legend.frameon": False,
        "legend.fontsize": 8.2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def main() -> None:
    apply_style()

    s1 = json.loads((EXP_ROOT / "EXP-R4-01" / "summary_dev.json").read_text())
    s2 = json.loads((EXP_ROOT / "EXP-R4-02" / "summary_dev.json").read_text())
    s3 = json.loads((EXP_ROOT / "EXP-R4-03" / "summary_dev.json").read_text())
    s4 = json.loads((EXP_ROOT / "EXP-R4-04" / "summary_dev.json").read_text())

    fig, axes = plt.subplots(2, 2, figsize=(15.8, 10.2))
    plt.subplots_adjust(wspace=0.33, hspace=0.43)

    # =========================================================================
    # Panel (a): E1 Cross-Person Real Frontend Reproduction (Speech & Pendigits)
    # =========================================================================
    ax = axes[0, 0]
    sp_g = s1["speech_commands_core10_primary"]["adaptation_gains_person_cluster_10000_pp"]
    sp4_g = s1["speech_commands_dir4_sensitivity"]["adaptation_gains_person_cluster_10000_pp"]
    pen_g = s1["uci_pendigits81_kinematic_primary"]["adaptation_gains_person_cluster_10000_pp"]

    cats_a = [
        "Speech-10\nV_deploy",
        "Speech-10\nvs K<=3 Gate",
        "Speech-Dir4\nV_deploy",
        "Pendigits-81\nV_deploy",
        "Pendigits-81\nvs K<=3 Gate",
    ]
    objs_a = [
        sp_g["V_deploy_cont65536_primary_pp"],
        sp_g["V_deploy_cont_vs_K3_gate_pp"],
        sp4_g["V_deploy_cont65536_primary_pp"],
        pen_g["V_deploy_cont65536_primary_pp"],
        pen_g["V_deploy_cont_vs_K3_gate_pp"],
    ]
    ma = [o["person_equal_mean"] for o in objs_a]
    loa = [max(0.0, o["person_equal_mean"] - o["ci95_low"]) for o in objs_a]
    hia = [max(0.0, o["ci95_high"] - o["person_equal_mean"]) for o in objs_a]
    cols_a = [PALETTE["blue_main"], PALETTE["blue_secondary"], PALETTE["teal"], PALETTE["green_3"], "#3D8B40"]

    xa = np.arange(len(cats_a))
    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.axhline(1.00, color=PALETTE["blue_main"], linestyle="--", linewidth=1.0, label="Strong Repro Floor (+1.00 pp)")
    ax.axhline(0.30, color=PALETTE["red_strong"], linestyle=":", linewidth=1.0, label="Weak Repro / Falsify Line (+0.30 pp)")
    ba = ax.bar(xa, ma, yerr=[loa, hia], capsize=3.2, width=0.48, color=cols_a, edgecolor="black", linewidth=0.7)
    for b, m, hi in zip(ba, ma, hia):
        yp = max(m + hi, 0.0) + 0.08
        ax.text(b.get_x() + b.get_width() / 2, yp, f"{m:+.2f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold")

    ax.set_xticks(xa)
    ax.set_xticklabels(cats_a, fontsize=8.3)
    ymin_a = min(-0.35, min(o["ci95_low"] for o in objs_a) - 0.22)
    ymax_a = max(2.65, max(o["ci95_high"] for o in objs_a) + 0.48)
    ax.set_ylim(ymin_a, ymax_a)
    ax.set_ylabel("Person-Equal Adaptation Gain (pp)")
    ax.set_title("(a) E1: Cross-Speaker (119) & Cross-Writer (30) Transfer", pad=8)
    ax.legend(loc="upper left", fontsize=7.8)

    # =========================================================================
    # Panel (b): E2 Exact Global Alphabet Compatibility (2,2)->(3,2)->(3,3)->(4,2)->(4,4)
    # =========================================================================
    ax = axes[0, 1]
    alphas = ["M2x2", "M3x2", "M3x3", "M4x2", "M4x4"]
    al_labels = ["(2,2)\n[1,1] bit", "(3,2)\nlog2(3),1b", "(3,3)\nComp. 3-Sym", "(4,2)\n[2,1] bit", "(4,4)\n[2,2] bit"]
    sp_a = [s2["speech_commands_core10_primary"]["by_alphabet"][k]["V_deploy_pp"] for k in alphas]
    pe_a = [s2["uci_pendigits81_kinematic_replication"]["by_alphabet"][k]["V_deploy_pp"] for k in alphas]

    xb = np.arange(len(alphas))
    wb = 0.34
    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.axhline(0.20, color=PALETTE["red_strong"], linestyle=":", linewidth=1.1, label="E2 Collapse U95 Target (+0.20 pp)")

    sm_b = [o["person_equal_mean"] for o in sp_a]
    slo_b = [max(0.0, o["person_equal_mean"] - o["ci95_low"]) for o in sp_a]
    shi_b = [max(0.0, o["ci95_high"] - o["person_equal_mean"]) for o in sp_a]
    pm_b = [o["person_equal_mean"] for o in pe_a]
    plo_b = [max(0.0, o["person_equal_mean"] - o["ci95_low"]) for o in pe_a]
    phi_b = [max(0.0, o["ci95_high"] - o["person_equal_mean"]) for o in pe_a]

    b_s = ax.bar(xb - wb / 2, sm_b, yerr=[slo_b, shi_b], capsize=2.8, width=wb, color=PALETTE["blue_main"], edgecolor="black", linewidth=0.7, label="Speech-10 (Exact Global 0-Gap)")
    b_p = ax.bar(xb + wb / 2, pm_b, yerr=[plo_b, phi_b], capsize=2.8, width=wb, color=PALETTE["teal"], edgecolor="black", linewidth=0.7, label="Pendigits-81 (Exact Global 0-Gap)")
    for b, m, hi in zip(b_s, sm_b, shi_b):
        top = max(m + hi, 0.0)
        yp = 0.25 if top < 0.22 else top + 0.06
        ax.text(b.get_x() + b.get_width() / 2, yp, f"{m:+.2f}", ha="center", va="bottom", fontsize=7.4, color=PALETTE["blue_main"], fontweight="bold")
    for b, m, hi in zip(b_p, pm_b, phi_b):
        top = max(m + hi, 0.0)
        yp = 0.25 if top < 0.22 else top + 0.06
        ax.text(b.get_x() + b.get_width() / 2, yp, f"{m:+.2f}", ha="center", va="bottom", fontsize=7.4, color=PALETTE["teal"], fontweight="bold")

    ax.set_xticks(xb)
    ax.set_xticklabels(al_labels, fontsize=8.3)
    ax.set_ylim(-0.28, max(max(sm_b), max(pm_b)) + 0.85)
    ax.set_ylabel("Adaptation Value V_deploy (pp)")
    ax.set_title("(b) E2: Complementary (3,3) Collapses Adaptation (log2 3 < 2b)", pad=8)
    ax.legend(loc="upper right", fontsize=7.8)

    # =========================================================================
    # Panel (c): E3 Causal 1-Bit Feedback Net Gain vs Block Length B_blk (m=5, L=50)
    # =========================================================================
    ax = axes[1, 0]
    b_keys = ["1", "2", "3", "4", "6", "8", "12", "16", "24", "32"]
    b_nums = [int(k) for k in b_keys]
    sp_bcurve = [s3["speech_commands_core10"]["block_B_curve_at_m5_L50_pp"][k] for k in b_keys]
    pe_bcurve = [s3["uci_pendigits81_kinematic"]["block_B_curve_at_m5_L50_pp"][k] for k in b_keys]

    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.axhline(0.30, color=PALETTE["red_strong"], linestyle=":", linewidth=1.1, label="E3 Practical Net Floor (+0.30 pp)")
    ax.axvline(8, color=PALETTE["gold"], linestyle="--", linewidth=1.1, label="Pre-Reg Primary B_blk = 8")
    ax.plot(b_nums, sp_bcurve, marker="o", linewidth=2.2, color=PALETTE["blue_main"], label="Speech-10 Causal V_net (m=5, L=50)")
    ax.plot(b_nums, pe_bcurve, marker="s", linewidth=2.2, color=PALETTE["teal"], label="Pendigits-81 Causal V_net (m=5, L=50)")

    sp_area = s3["speech_commands_core10"]["phase_diagram_profitable_area_m5_B1to32_logUniformL2to256"]["A_plus_Vnet_gt_0_pct"]
    pe_area = s3["uci_pendigits81_kinematic"]["phase_diagram_profitable_area_m5_B1to32_logUniformL2to256"]["A_plus_Vnet_gt_0_pct"]
    ax.text(
        0.36, 0.44,
        f"2D Phase Profitable Area A+(V_net>0):\n"
        f"  Speech-10: {sp_area:.1f}%  |  Pendigits-81: {pe_area:.1f}%\n"
        f"Deducts 1-bit/block [2,1] F2 opportunity cost!",
        transform=ax.transAxes,
        fontsize=7.7,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#FFF8E7", edgecolor=PALETTE["gold"], linewidth=1.0),
    )
    ax.set_xlabel("Feedback Block Length B_blk (Samples per 1-Bit Reverse Mode Flag)")
    ax.set_ylabel("Net Gain Over Equal-Bit F2 Baseline (pp)")
    ax.set_ylim(min(min(sp_bcurve), min(pe_bcurve)) - 0.35, max(max(sp_bcurve), max(pe_bcurve)) + 0.38)
    ax.set_title("(c) E3: Causal Feedback Net Gain & Opportunity-Cost Cliff", pad=8)
    ax.legend(loc="lower right", fontsize=7.6)

    # =========================================================================
    # Panel (d): E4 Natural Clinical CTG #193 & Controlled q-Sweep Decay Law
    # =========================================================================
    ax = axes[1, 1]
    q_dict = s4["pendigits_controlled_correlation_reweighting_curve"]
    qs = [0.50, 0.30, 0.20, 0.10, 0.05]
    q_emp = [q_dict[f"q_{qv:.2f}"]["reweighted_V_deploy_pp"]["person_equal_mean"] for qv in qs]
    q_thy = [q_dict[f"q_{qv:.2f}"]["analytic_truth_prediction_q_div_24_pp"] for qv in qs]

    ctg_v = s4["ctg_adaptation_and_conflict_tail_verdict"]["V_deploy_cont65536_pp"]["mean"]
    ctg_b = s4["ctg_joint_distribution_and_bounds"]["revised_noisy_frontend_upper_bound_pp"]
    ctg_harm = s4["ctg_adaptation_and_conflict_tail_verdict"]["conflict_subgroup_C_audit"]["Delta_C_on_G_B_err_increase_pp"]["mean"]

    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.axhline(0.30, color=PALETTE["red_strong"], linestyle=":", linewidth=1.1, label="E4 Attenuation Line (+0.30 pp)")
    ax.plot(qs, q_thy, linestyle="--", marker="^", linewidth=1.8, color=PALETTE["neutral"], label="Ideal Truth Law q/24 (pp)")
    ax.plot(qs, q_emp, linestyle="-", marker="o", linewidth=2.2, color=PALETTE["blue_main"], label="Pendigits Reweighted V_deploy (pp)")
    ax.scatter([0.183], [ctg_v], s=95, marker="D", color=PALETTE["red_strong"], zorder=5, label=f"Clinical CTG-193 OOF (N=175): {ctg_v:+.2f} pp")
    ax.scatter([0.183], [ctg_b], s=85, marker="P", color=PALETTE["violet"], zorder=5, label=f"CTG In-Sample Bound: {ctg_b:+.2f} pp")
    ax.text(
        0.31, 0.11,
        f"CTG Conflict (AB=01, n=32): G Harm {ctg_harm:+.1f} pp\n"
        f"Fixed-65536 overfits +0.43pp; vs 2-Sym = +0.62pp (=Bound)!",
        transform=ax.transAxes,
        fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#FCEEEF", edgecolor=PALETTE["red_strong"], linewidth=1.0),
    )

    ax.set_xlabel("Attribute Conflict Probability q = P(A != B)")
    ax.set_ylabel("Adaptation Value V_deploy (pp)")
    ax.set_ylim(-0.28, max(max(q_thy), max(q_emp), ctg_b) + 0.72)
    ax.set_title("(d) E4: Conflict-Rate Decay Law & Clinical CTG-193 Harm", pad=8)
    ax.legend(loc="upper left", fontsize=7.5)

    out_pdf = OUT_DIR / "fig_r4_diagnostic_mechanism.pdf"
    out_png = OUT_DIR / "fig_r4_diagnostic_mechanism.png"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"[FIG-R4-OK] Saved {out_pdf} and {out_png}", flush=True)


if __name__ == "__main__":
    main()
