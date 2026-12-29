#!/usr/bin/env python3
"""Presentation-only publication 4-panel diagnostic figure for Round 11 (Cycle 3 Round 3):
- Panel (a): EXP-R11-01 Three-Regime Fact-Error Comparison (1 bit -> 2 bits) across Zero-CR 0-TV (C1),
             Frozen Deployed (Track B), One-Shot Shared Randomness (C5), Asymptotic Shannon-RDP (C7),
             and Unconstrained VQ (C6) on Spoken Arabic Digit #195 Val (34 speakers, N=1,360).
- Panel (b): EXP-R11-01 Fact-Degradation Jump with 95% Cluster-Bootstrap Intervals, Exposing Both
             Strong Frozen-Codec Collapse (p=5.8e-11 / 2.3e-10) and Finite-Pop Phase-Cliff Straddling.
- Panel (c): EXP-R11-02 Single-Slot Realized Team Coordination Utility Across Policies (M1, M2, B3, B2, B7, B6)
             on Tetouan City Multi-Substation Grid #849 (N=2,012h) & Wearable Dual-IMU MHEALTH #319 (N=1,462w).
- Panel (d): EXP-R11-02 Net Decision Gain & Two-Slot Deadline Collapse (with 95% Cluster-Bootstrap Intervals).

Note: Presentation-only script explicitly excluded from Stage 4 solver byte-lock per R11 Protocol §1 (closes R10-F01).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
R11_01_SUM = REPO_ROOT / "rounds/round11/experiments/exp_r11_01_dev_summary.json"
R11_02_SUM = REPO_ROOT / "rounds/round11/experiments/exp_r11_02_dev_summary.json"
OUT_BASE = REPO_ROOT / "rounds/round11/reports/fig_r11_diagnostic_mechanism"

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_3": "#8BCF8B",
    "red_strong": "#B64342",
    "red_2": "#E9A6A1",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "neutral": "#CFCECE",
}


def apply_publication_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "font.size": 10.0,
            "axes.titlesize": 11.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.2,
            "axes.linewidth": 1.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "legend.fontsize": 8.8,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 9.2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def annotate_bars(
    ax: plt.Axes,
    bars: matplotlib.container.BarContainer,
    fmt: str = "{:.1f}",
    dy: float = 2.5,
    dx: float = 0.0,
    fontsize: float = 8.0,
) -> None:
    for b in bars:
        h = float(b.get_height())
        va = "bottom" if h >= 0 else "top"
        off = dy if h >= 0 else -dy - 5.0
        ax.annotate(
            fmt.format(h),
            xy=(b.get_x() + b.get_width() / 2.0, h),
            xytext=(dx, off),
            textcoords="offset points",
            ha="center",
            va=va,
            fontsize=fontsize,
            color="#222222",
        )


def main() -> None:
    apply_publication_style()
    s1 = json.loads(R11_01_SUM.read_text(encoding="utf-8"))
    s2 = json.loads(R11_02_SUM.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.2))
    fig.subplots_adjust(hspace=0.40, wspace=0.28)

    # ---------------- Panel (a): EXP-R11-01 Spoken Arabic Digit #195 1-bit vs 2-bit Fact Error ----------------
    ax_a = axes[0, 0]
    ar = s1["spoken_arabic195_rdp_val"]
    ar_fp = ar["track_A_finite_population_unshuffled"]
    ar_ab = ar["track_A_ablations"]
    ar_dp = ar["track_B_deployable_frozen_generalization"]

    cats_a = [
        "C1: 0-TV\nZero-CR\n(Unshuf.)",
        "Track B:\nFrozen\nDeploy",
        "C5: 0-TV\nShared-Seed\n(R_c > 0)",
        "C7: 0-TV\nShannon-RDP\n(R_c = inf)",
        "C6: No-TV\nStandard VQ\n(Unconstr.)",
    ]
    es_1bit = [
        100.0 * float(ar_fp["K2"]["e_s_max_opt_float"]),
        100.0 * float(ar_dp["K2_deployed"]["e_s_float"]),
        100.0 * float(ar_ab["C5_oneshot_shared_randomness_K2"]["e_s_min_opt_float"]),
        100.0 * float(ar_ab["C7_shannon_rdp_R1"]["e_s_float"]),
        100.0 * float(ar_ab["C6_unconstrained_no_perception_K2"]["e_s_float"]),
    ]
    es_2bit = [
        100.0 * float(ar_fp["K4"]["e_s_min_opt_float"]),
        100.0 * float(ar_dp["K4_deployed"]["e_s_float"]),
        100.0 * float(ar_ab["C5_oneshot_shared_randomness_K4"]["e_s_max_opt_float"]),
        100.0 * float(ar_ab["C7_shannon_rdp_R2"]["e_s_float"]),
        100.0 * float(ar_ab["C6_unconstrained_no_perception_K4"]["e_s_float"]),
    ]
    x_a = np.arange(len(cats_a)) * 1.15
    w_a = 0.40
    ba1 = ax_a.bar(x_a - w_a / 2 - 0.02, es_1bit, width=w_a, color=PALETTE["blue_main"], label="R = 1 bit (K = 2)")
    ba2 = ax_a.bar(x_a + w_a / 2 + 0.02, es_2bit, width=w_a, color=PALETTE["red_strong"], label="R = 2 bits (K = 4)")
    annotate_bars(ax_a, ba1, fmt="{:.1f}%", dy=2.5, dx=-2.0, fontsize=7.8)
    annotate_bars(ax_a, ba2, fmt="{:.1f}%", dy=2.5, dx=2.0, fontsize=7.8)
    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels(cats_a)
    ax_a.set_ylabel("Critical Fact Error Rate e_S (%)")
    ax_a.set_ylim(0, 29.0)
    ax_a.set_title("(a) EXP-R11-01: 1->2 Bit Fact Forgetting (Spoken Arabic #195)")
    ax_a.legend(loc="upper right")

    # ---------------- Panel (b): EXP-R11-01 Fact Jump & Bootstrap Phase-Cliff Audit ----------------
    ax_b = axes[0, 1]
    bk = s1["bikesharing275_rdp_val"]
    bk_fp = bk["track_A_finite_population_unshuffled"]
    bk_dp = bk["track_B_deployable_frozen_generalization"]
    tb = s1["theoretical_three_regime_benchmark"]

    cats_b = [
        "Theory\nBenchmark\n(d=0.00)",
        "Arabic\nRe-Opt\n(Track A)",
        "Arabic\nFrozen\n(Track B)",
        "Bike\nRe-Opt\n(Track A)",
        "Bike\nFrozen\n(Track B)",
    ]
    jumps_b = [
        float(tb["zero_cr_T_fact_pp"]),
        float(ar_fp["summary_metrics"]["T_fact_pp"]),
        float(ar_dp["deploy_fact_err_increase_pp"]),
        float(bk_fp["summary_metrics"]["T_fact_pp"]),
        float(bk_dp["deploy_fact_err_increase_pp"]),
    ]
    ci_b = [
        (float(tb["zero_cr_T_fact_pp"]), float(tb["zero_cr_T_fact_pp"])),
        tuple(ar_fp["cluster_bootstrap_2000"]["T_fact_ci95_pp"]),
        tuple(ar_dp["cluster_bootstrap_2000_deploy_diff_ci95_pp"]),
        tuple(bk_fp["cluster_bootstrap_2000"]["T_fact_ci95_pp"]),
        tuple(bk_dp["cluster_bootstrap_2000_deploy_diff_ci95_pp"]),
    ]
    yerr_lo = [max(0.0, v - lo) for v, (lo, _) in zip(jumps_b, ci_b)]
    yerr_hi = [max(0.0, hi - v) for v, (_, hi) in zip(jumps_b, ci_b)]

    cols_b = [
        PALETTE["violet"],
        PALETTE["red_2"],
        PALETTE["red_strong"],
        PALETTE["neutral"],
        PALETTE["teal"],
    ]
    x_b = np.arange(len(cats_b))
    bb = ax_b.bar(x_b, jumps_b, width=0.50, color=cols_b, yerr=[yerr_lo, yerr_hi], capsize=4, error_kw={"elinewidth": 1.3, "ecolor": "#333333"})
    for idx_i, (b_rect, (_, hi_v)) in enumerate(zip(bb, ci_b)):
        top_y = max(float(b_rect.get_height()), float(hi_v))
        ax_b.annotate(
            f"{jumps_b[idx_i]:+.1f}",
            xy=(b_rect.get_x() + b_rect.get_width() / 2.0, top_y),
            xytext=(0.0, 3.5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.2,
            color="#222222",
        )
    ax_b.axhline(10.0, color=PALETTE["red_strong"], linestyle="--", linewidth=1.3, label="Primary Gate (+10.0 pp)")
    ax_b.axhline(5.0, color=PALETTE["teal"], linestyle=":", linewidth=1.3, label="Companion Gate (+5.0 pp)")
    ax_b.axhline(0.0, color="#444444", linewidth=1.0)
    ax_b.set_ylim(-3.0, 33.5)
    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels(cats_b)
    ax_b.set_ylabel("2-Bit Minus 1-Bit Fact Error (pp)")
    ax_b.set_title("(b) EXP-R11-01: Frozen Deploy (p<3e-10) vs Re-Opt Phase Cliff")
    ax_b.legend(loc="upper right")

    # ---------------- Panel (c): EXP-R11-02 Single-Slot Realized Team Utility Across Policies ----------------
    ax_c = axes[1, 0]
    tet = s2["tetouan849_bcast_val"]
    mh = s2["mhealth319_bcast_val"]
    pol_keys = [
        ("M1_adaptive_analytical", "M1: CSI\nAdaptive\n(Ours)"),
        ("M2_adaptive_full_cal_lut", "M2: Full\n(Bin,rho)\nCeiling"),
        ("B3_calibrated_posterior_lut", "B3: Blind\nPosterior\nLUT"),
        ("B2_analytical_mixed_threshold", "B2: Static\nMixed\nThresh"),
        ("B7_shuffled_csi_recalibrated_lut", "B7: Shuf\nRecalib.\nLUT"),
        ("B6_shuffled_csi_frozen_realized", "B6: Shuf\nFrozen\nPolicy"),
    ]
    tet_v = [float(tet["policy_means"][k]) for k, _ in pol_keys]
    mh_v = [float(mh["policy_means"][k]) for k, _ in pol_keys]
    x_c = np.arange(len(pol_keys)) * 1.15
    w_c = 0.40
    bc1 = ax_c.bar(x_c - w_c / 2 - 0.02, tet_v, width=w_c, color=PALETTE["blue_main"], label="Tetouan Grid #849 (N=2,012h)")
    bc2 = ax_c.bar(x_c + w_c / 2 + 0.02, mh_v, width=w_c, color=PALETTE["teal"], label="MHEALTH 2-IMU #319 (N=1,462w)")
    annotate_bars(ax_c, bc1, fmt="{:.3f}", dy=2.5, dx=-2.0, fontsize=7.6)
    annotate_bars(ax_c, bc2, fmt="{:.3f}", dy=2.5, dx=2.0, fontsize=7.6)
    ax_c.axhline(0.0, color="#444444", linewidth=1.0)
    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels([lbl for _, lbl in pol_keys])
    ax_c.set_ylabel("Realized Coordination Utility per Slot")
    ax_c.set_ylim(-0.012, 0.075)
    ax_c.set_title("(c) EXP-R11-02: Equal-Marginal (p=0.80) Broadcast Utility")
    ax_c.legend(loc="upper right")

    # ---------------- Panel (d): EXP-R11-02 Net Decision Gain & Two-Slot Deadline Collapse ----------------
    ax_d = axes[1, 1]
    tet_int = s2["tetouan849_bcast_interior_cmis1p5_val"]
    cats_d = [
        "Tetouan\n1-Slot\nvs Blind",
        "Tetouan\n1-Slot\nvs Shuf",
        "MHEALTH\n1-Slot\nvs Blind",
        "Tetouan\nInterior\nc_mis=1.5",
        "Tetouan\n2-Slot\nOR Repeat",
        "MHEALTH\n2-Slot\nOR Repeat",
    ]
    gains_d = [
        float(tet["delta_M1_vs_best_blind"]),
        float(tet["delta_M1_vs_B7_shuffled_recal"]),
        float(mh["delta_M1_vs_best_blind"]),
        float(tet_int["delta_M1_vs_best_blind"]),
        float(tet["delta_2slot_OR_csi_vs_blind"]),
        float(mh["delta_2slot_OR_csi_vs_blind"]),
    ]
    tet_ci = tet["cluster_bootstrap_2000_M1_minus_B3_ci95"]
    mh_ci = mh["cluster_bootstrap_2000_M1_minus_B3_ci95"]
    ci_d = [
        (float(tet_ci[0]), float(tet_ci[1])),
        (float(tet_ci[0]), float(tet_ci[1])),
        (float(mh_ci[0]), float(mh_ci[1])),
        (float(gains_d[3]), float(gains_d[3])),
        (0.0, 0.0),
        (0.0, 0.0),
    ]
    d_err_lo = [max(0.0, g - lo) for g, (lo, _) in zip(gains_d, ci_d)]
    d_err_hi = [max(0.0, hi - g) for g, (_, hi) in zip(gains_d, ci_d)]
    cols_d = [
        PALETTE["blue_main"],
        PALETTE["blue_secondary"],
        PALETTE["teal"],
        PALETTE["violet"],
        PALETTE["red_2"],
        PALETTE["neutral"],
    ]
    x_d = np.arange(len(cats_d))
    bd = ax_d.bar(x_d, gains_d, width=0.50, color=cols_d, yerr=[d_err_lo, d_err_hi], capsize=4, error_kw={"elinewidth": 1.3, "ecolor": "#333333"})
    for idx_i, (b_rect, (_, hi_v)) in enumerate(zip(bd, ci_d)):
        top_y = max(float(b_rect.get_height()), float(hi_v))
        ax_d.annotate(
            f"{gains_d[idx_i]:+.4f}",
            xy=(b_rect.get_x() + b_rect.get_width() / 2.0, top_y),
            xytext=(0.0, 3.5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color="#222222",
        )
    ax_d.axhline(0.015, color=PALETTE["blue_main"], linestyle="--", linewidth=1.3, label="1-Slot SESOI (+0.015)")
    ax_d.axhline(0.005, color=PALETTE["red_strong"], linestyle=":", linewidth=1.3, label="2-Slot Collapse (<0.005)")
    ax_d.axhline(0.0, color="#444444", linewidth=1.0)
    ax_d.set_ylim(-0.003, 0.026)
    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels(cats_d)
    ax_d.set_ylabel("Spatial-Correlation Net Value Delta V")
    ax_d.set_title("(d) EXP-R11-02: Single-Slot Value vs Two-Slot Collapse")
    ax_d.legend(loc="upper right")

    OUT_BASE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(OUT_BASE) + ".pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(str(OUT_BASE) + ".png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("SAVED_R11_DIAGNOSTIC_FIGURE_V2_OK")


if __name__ == "__main__":
    main()
