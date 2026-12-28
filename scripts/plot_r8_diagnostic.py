#!/usr/bin/env python3
"""Render Round 8 publication-grade 4-panel diagnostic figure following scientific-figure-making."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_3": "#58A55C",
    "red_strong": "#B64342",
    "neutral": "#8E8E8E",
    "teal": "#42949E",
    "violet": "#9A4D8E",
}


def apply_house_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial", "sans-serif"],
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.linewidth": 1.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.frameon": False,
            "legend.fontsize": 8.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def main() -> None:
    apply_house_style()
    s1 = json.loads((REPO_ROOT / "rounds/round8/experiments/EXP-R8-01/summary_dev.json").read_text(encoding="utf-8"))
    s2 = json.loads((REPO_ROOT / "rounds/round8/experiments/EXP-R8-02/summary_dev.json").read_text(encoding="utf-8"))
    s3 = json.loads((REPO_ROOT / "rounds/round8/experiments/EXP-R8-03/summary_dev.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8))
    fig.subplots_adjust(hspace=0.38, wspace=0.28, left=0.07, right=0.98, top=0.92, bottom=0.09)

    # Panel A: EXP-R8-01 Hazard-Rate Phase Transition (Toy F_block vs Real PTB-XL Clinical8 & Modular4x2)
    ax = axes[0, 0]
    hs = [0.00, 0.10, 0.20, 0.25, 0.279241, 0.35, 0.50]
    toy_blk_delta = []
    for h in hs:
        a, b, c = h, h * (1 - h), (1 - h) ** 2
        d03 = (5 * a + 3 * b + 2 * c) / 16.0
        d12 = (8 * a + min(4 * b, 3 * b + 2 * c)) / 16.0
        toy_blk_delta.append((d03 - d12) * 100.0)
    sw = s1["deadline_and_hazard_phase_diagram"]
    clin_delta = [sw[f"Geom_h_{h:.4f}"]["clinical8"]["val_delta_q_pp"] for h in hs]
    mod_delta = [sw[f"Geom_h_{h:.4f}"]["modular4x2"]["val_delta_q_pp"] for h in hs]

    ax.axhline(0.0, color="#444444", linestyle="--", linewidth=1.1)
    ax.axhline(1.0, color=PALETTE["green_3"], linestyle=":", linewidth=1.2, label="MESI (+1.0 pp)")
    ax.axvline(0.279241, color=PALETTE["neutral"], linestyle="-.", linewidth=1.1)
    ax.plot(hs, toy_blk_delta, marker="o", linewidth=2.1, color=PALETTE["teal"], label="Modular Toy (exact)")
    ax.plot(hs, mod_delta, marker="s", linewidth=2.2, color=PALETTE["blue_secondary"], label="PTB-XL Modular4x2 (val)")
    ax.plot(hs, clin_delta, marker="^", linewidth=2.3, color=PALETTE["red_strong"], label="PTB-XL Clinical8 (val)")
    ax.set_title("(a) EXP-R8-01: Query Gain vs. Cutoff Hazard h")
    ax.set_xlabel("Per-slot cutoff hazard rate h")
    ax.set_ylabel(r"Query gain $\Delta_Q = D_{0+3}^\star - D_{\mathrm{query}}^\star$ (pp)")
    ax.legend(loc="best", ncol=1)

    # Panel B: EXP-R8-02 Exact 65,535-Cell Heegard-Berger vs 2+1 Arrival Feedback (Toy vs Real ECG & EEG)
    ax = axes[0, 1]
    cats = ["Toy Exact\n(K=2)", "ECG Einthoven\nMath (val=90)", "ECG Lead III\nPhys (val=90)", "EEG AF4-AF3\nK=2 (val=144)", "EEG Long\nK=10 (val=144)"]
    st_vals = [
        s2["toy_exact_verification"]["curve_0_to_4_bits"]["3"] * 100.0,
        s2["arrhythmia_val_primary_math_einthoven"]["competitor_means"][s2["arrhythmia_val_primary_math_einthoven"]["best_static_competitor"]] * 100.0,
        s2["arrhythmia_val_physical_recorded_lead3"]["competitor_means"][s2["arrhythmia_val_physical_recorded_lead3"]["best_static_competitor"]] * 100.0,
        s2["companion_eeg264_k2_and_k10"]["competitor_means"][s2["companion_eeg264_k2_and_k10"]["best_static_competitor"]] * 100.0,
        s2["companion_eeg264_k2_and_k10"]["k10_adjacent_windows_stress"]["val_static_best_vq_risk"] * 100.0,
    ]
    fb_vals = [
        s2["toy_exact_verification"]["fb_2plus1_exact"] * 100.0,
        s2["arrhythmia_val_primary_math_einthoven"]["feedback_2plus1_mean"] * 100.0,
        s2["arrhythmia_val_physical_recorded_lead3"]["feedback_2plus1_mean"] * 100.0,
        s2["companion_eeg264_k2_and_k10"]["feedback_2plus1_mean"] * 100.0,
        s2["companion_eeg264_k2_and_k10"]["k10_adjacent_windows_stress"]["val_fb_best_vq_risk"] * 100.0,
    ]
    x = np.arange(len(cats))
    w = 0.36
    b1 = ax.bar(x - w / 2, st_vals, width=w, color=PALETTE["red_strong"], label="Best Static HB / Joint VQ")
    b2 = ax.bar(x + w / 2, fb_vals, width=w, color=PALETTE["blue_main"], label="1-Bit Arrival FB + Cond. Code")
    ymax_b = max(max(st_vals), max(fb_vals)) * 1.25
    ax.set_ylim(0, ymax_b)
    for xi, sv, fv in zip(x, st_vals, fb_vals):
        d_pp = sv - fv
        ax.text(xi, max(sv, fv) + ymax_b * 0.025, f"{d_pp:+.2f} pp", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.7)
    ax.set_ylabel("Polarity fact error rate (%)")
    ax.set_title("(b) EXP-R8-02: 65,535-Cell HB Static vs. 1-Bit Arrival Feedback")
    ax.legend(loc="upper left")

    # Panel C: EXP-R8-03 Uniform-64 Mirage vs Real Skewed PTB-XL 6-Bit Static Bit-Splitting Absorption
    ax = axes[1, 0]
    c3_labels = ["Static\n(0,6)", "Static\n(1,5)", "Static\n(2,4)", "Static\n(3,3)", "Zero-Header\nAdapt (1,5)"]
    uni_u = [
        s3["uniform64_theory_verification"]["alloc_upper_bounds"]["(0,6)"]["utility_ub"] * 100.0,
        s3["uniform64_theory_verification"]["alloc_upper_bounds"]["(1,5)"]["utility_ub"] * 100.0,
        s3["uniform64_theory_verification"]["alloc_upper_bounds"]["(2,4)"]["utility_ub"] * 100.0,
        s3["uniform64_theory_verification"]["alloc_upper_bounds"]["(3,3)"]["utility_ub"] * 100.0,
        s3["uniform64_theory_verification"]["zero_header_eta010_utility"] * 100.0,
    ]
    sens_tr = s3["primary_calibrated_sensor_track_eps005"]
    real_u = [
        (1.0 - sens_tr["val_competitor_risk_means"]["Static_(0,6)"]) * 100.0,
        (1.0 - sens_tr["val_competitor_risk_means"]["Static_(1,5)"]) * 100.0,
        (1.0 - sens_tr["val_competitor_risk_means"]["Static_(2,4)"]) * 100.0,
        (1.0 - sens_tr["val_competitor_risk_means"]["Static_(3,3)"]) * 100.0,
        (1.0 - sens_tr["val_zero_header_risk_mean"]) * 100.0,
    ]
    x3 = np.arange(len(c3_labels))
    ax.plot(x3, uni_u, marker="o", linestyle="--", linewidth=2.0, color=PALETTE["violet"], label="Uniform-64 Toy (+3.72 pp)")
    ax.plot(x3, real_u, marker="s", linestyle="-", linewidth=2.3, color=PALETTE["blue_main"], label="PTB-XL Val (N=1,942, -0.07 pp)")
    ax.set_xticks(x3)
    ax.set_xticklabels(c3_labels, fontsize=8.8)
    ax.set_ylim(82.5, 96.5)
    ax.set_ylabel("Hierarchical clinical utility (%)")
    ax.set_title("(c) EXP-R8-03: Balanced Static Bit-Split Absorbs Zero-Header CSI")
    ax.legend(loc="lower right")

    # Panel D: Unified (#3) Subgroup Non-Inferiority & Exact Mixture-CVaR_0.90 Safety Audit Across EXP-R8-01..03
    ax = axes[1, 1]
    e_names = ["EXP-R8-01\n(Query vs 0+3)", "EXP-R8-02\n(FB vs HB-3b)", "EXP-R8-03\n(ZH vs Static 2,4)"]
    uncon = [
        s1["ptbxl_clinical8_primary"]["val_delta_q_pp"],
        s2["arrhythmia_val_primary_math_einthoven"]["protocol_delta_pp"],
        s3["primary_calibrated_sensor_track_eps005"]["val_delta_csi_pp"],
    ]
    safe_cvar = [
        s1["subgroup_and_cvar90_safety_audit"]["mixture_lp_safety_frontier"]["full_subgroups_and_cvar90_safe"]["delta_safe_gain"] * 100.0,
        s2["subgroup_and_cvar90_safety_audit"]["mixture_lp_safety_frontier"]["full_subgroups_and_cvar90_safe"]["delta_safe_gain"] * 100.0,
        s3["subgroup_and_cvar90_safety_audit"]["mixture_lp_safety_frontier"]["full_subgroups_and_cvar90_safe"]["delta_safe_gain"] * 100.0,
    ]
    maj_harm = [
        s1["subgroup_and_cvar90_safety_audit"]["proposed_vs_reference_deltas"]["majority_risk_change_pos_is_harm"] * 100.0,
        s2["subgroup_and_cvar90_safety_audit"]["proposed_vs_reference_deltas"]["majority_risk_change_pos_is_harm"] * 100.0,
        s3["subgroup_and_cvar90_safety_audit"]["proposed_vs_reference_deltas"]["majority_risk_change_pos_is_harm"] * 100.0,
    ]
    x4 = np.arange(len(e_names))
    w4 = 0.26
    ax.axhline(0.0, color="#444444", linestyle="--", linewidth=1.1)
    ax.axhline(1.0, color=PALETTE["green_3"], linestyle=":", linewidth=1.2, label="MESI (+1.0 pp)")
    ax.bar(x4 - w4, uncon, width=w4, color=PALETTE["blue_secondary"], label="Unconstrained net gain (pp)")
    ax.bar(x4, safe_cvar, width=w4, color=PALETTE["green_3"], label="Subgroup + CVaR90 safe LP gain")
    ax.bar(x4 + w4, maj_harm, width=w4, color=PALETTE["red_strong"], label="Majority subgroup harm (+ is worse)")
    ax.set_xticks(x4)
    ax.set_xticklabels(e_names, fontsize=8.8)
    ax.set_ylabel("Risk difference (pp)")
    ax.set_title("(d) Unified (#3) Subgroup & Mixture-CVaR90 Safety Frontier")
    ax.legend(loc="best", fontsize=8.2)

    fig.suptitle("Round 8 Adversarial Stress-Test Diagnostics: Exact Finite-Block Static Baselines & Safety Frontiers", fontsize=13, fontweight="bold", y=0.975)
    out_dir = REPO_ROOT / "rounds/round8/reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig_r8_diagnostic_mechanism.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(out_dir / "fig_r8_diagnostic_mechanism.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("Saved Round 8 diagnostic figure to rounds/round8/reports/fig_r8_diagnostic_mechanism.{pdf,png}")


if __name__ == "__main__":
    main()
