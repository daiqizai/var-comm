#!/usr/bin/env python3
"""Presentation-only 4-panel diagnostic figure generator for Round 12 & Cycle 3 Supervisor Report.

Strictly read-only consumer of locked Round 12 JSON/CSV outputs; adheres to `scientific-figure-making`
(`PALETTE`, top/right spines off, frameless legends, PDF + 300 DPI PNG) and binds every uncertainty
bar directly to the exact pre-registered statistical unit (`18` human subjects IQR for E1/E2; `7`-day
moving-block bootstrap `[1/60, 59/60]` interval for E3, closing `R11-F16`).
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = REPO_ROOT / "rounds" / "round12" / "experiments"
REPORT_DIR = REPO_ROOT / "rounds" / "round12" / "reports"

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_2": "#AADCA9",
    "green_3": "#5AA469",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral": "#8C8C8C",
    "neutral_light": "#D9D9D9",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "amber": "#D9822B",
}


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.linewidth": 1.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.major.width": 1.4,
            "ytick.major.width": 1.4,
            "legend.frameon": False,
            "legend.fontsize": 8.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_csv_floats(path: Path, col: str) -> np.ndarray:
    with path.open("r", encoding="utf-8") as f:
        return np.array([float(rw[col]) for rw in csv.DictReader(f)], dtype=np.float64)


def med_iqr(arr: np.ndarray) -> tuple[float, float, float]:
    m = float(np.median(arr))
    q25 = float(np.quantile(arr, 0.25))
    q75 = float(np.quantile(arr, 0.75))
    return m, max(0.0, m - q25), max(0.0, q75 - m)


def main() -> None:
    apply_style()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    s1 = json.loads((EXP_DIR / "exp_r12_01_dev_summary.json").read_text(encoding="utf-8"))
    s2 = json.loads((EXP_DIR / "exp_r12_02_dev_summary.json").read_text(encoding="utf-8"))
    s3 = json.loads((EXP_DIR / "exp_r12_03_dev_summary.json").read_text(encoding="utf-8"))

    c1_p = EXP_DIR / "exp_r12_01_har240_dev_per_subject.csv"
    c2_p = EXP_DIR / "exp_r12_02_har240_dev_per_subject.csv"

    fig, axes = plt.subplots(2, 2, figsize=(15.6, 10.2))
    plt.subplots_adjust(hspace=0.40, wspace=0.30)

    # ---------------- Panel A: EXP-R12-01 Continuous Fact Retention vs Discrete Forgetting ----------------
    ax = axes[0, 0]
    ks = np.array([1, 2, 3], dtype=np.float64)  # log2(K) = 1, 2, 3 bits (K=2, 4, 8)
    series_a = [
        ("Regime II Free VQ (A)", ["RegII_A_J2", "RegII_A_J4", "RegII_A_J8"], PALETTE["blue_main"], "o-", -0.04),
        (
            "Nested Tree VQ (B, +1.56% cost)",
            ["RegII_A_J2", "B_nested_J4", "B_nested_J8"],
            PALETTE["green_3"],
            "s--",
            0.04,
        ),
        ("Regime I Unsupervised VQ", ["RegI_J2", "RegI_J4", "RegI_J8"], PALETTE["teal"], "^-", 0.0),
    ]
    for label, cols, color, fmt, x_off in series_a:
        meds, lo_e, hi_e = [], [], []
        for col in cols:
            m, lo, hi = med_iqr(load_csv_floats(c1_p, col))
            meds.append(m)
            lo_e.append(lo)
            hi_e.append(hi)
        ax.errorbar(
            ks + x_off,
            meds,
            yerr=[lo_e, hi_e],
            fmt=fmt,
            color=color,
            lw=2.2,
             markersize=6.5,
            capsize=3.5,
            label=label,
        )

    # Plot discrete 8-atom R11 reference cliff (0-TV discrete table: K=2 J=1.0 -> K=4 J=0.0!)
    ax.plot(
        [1.0, 2.0],
        [1.0, 0.0],
        "d:",
        color=PALETTE["red_strong"],
        lw=1.9,
        markersize=6.0,
        label="Discrete 8-Atom 0-TV Cliff (tau=0)",
    )
    p_e1 = float(s1["har240_primary_eval"]["exact_sign_test_vs_sesoi_0p10"]["p_sign_one_sided_float"])
    med_d_e1 = float(s1["har240_primary_eval"]["regime_II_task_weighted_medians"]["median_Delta_J2_minus_J4"])
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["1 bit (K=2)", "2 bits (K=4)", "3 bits (K=8)"])
    ax.set_ylim(-0.08, 1.14)
    ax.set_ylabel("Normalized Fact Info $J_{K,i}$ (Median, Q1–Q3)")
    ax.set_title("A. E1 (S3): Tested Continuous Regimes Show Zero Median Drop", pad=8)
    ax.text(
        1.02,
        0.41,
        f"HAR #240 (18 fit-disjoint, 9 R2-unseen):\nMedian $\\Delta = J_2 - J_4 = {med_d_e1:.4f}$ ($p={p_e1:.4f}$)\nFinite-state TV collapse: $\\tau_c = 43/11400$",
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F7F9FC", "edgecolor": PALETTE["neutral_light"]},
    )
    ax.legend(loc="lower right", bbox_to_anchor=(0.99, 0.02), fontsize=8.3)

    # ---------------- Panel B: EXP-R12-02 Physical Noise Kernel vs Strong Digital Baselines ----------------
    ax = axes[0, 1]
    methods_b = [
        ("D3 Raw\n16-VQ", "lvlA_D3_raw_kmeans16", PALETTE["green_3"]),
        ("D4/D5 Odd\n[3,1^5]", "lvlA_D5_opt_odd_rep", PALETTE["teal"]),
        ("P1 PCA\nKernel", "lvlA_P1_pca", PALETTE["blue_secondary"]),
        ("D7 RM(1,3)\n+ OT", "lvlA_D7_rm844_ot", PALETTE["violet"]),
        ("P2 Hadamard\nKernel", "lvlA_P2_hadamard", PALETTE["blue_main"]),
        ("P3 Parity-7\nControl", "lvlA_P3_parity7", PALETTE["red_strong"]),
    ]
    x_pos = np.arange(len(methods_b), dtype=np.float64)
    meds_b, lo_b, hi_b, cols_b = [], [], [], []
    for _, col, clr in methods_b:
        m, lo, hi = med_iqr(load_csv_floats(c2_p, col))
        meds_b.append(m)
        lo_b.append(lo)
        hi_b.append(hi)
        cols_b.append(clr)

    bars = ax.bar(x_pos, meds_b, yerr=[lo_b, hi_b], capsize=4, color=cols_b, width=0.62, alpha=0.90, edgecolor="#222222", linewidth=0.8)
    for rect, val in zip(bars, meds_b):
        ax.text(rect.get_x() + rect.get_width() / 2.0, val + 0.05, f"{val:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Overlay exact sub-Gaussian (sigma_SG^2 = 1, X = sqrt(12/13)*S*A) theoretical separation lines (§3.2-3.3)
    r0_val = float(s2["theoretical_certificates_verified"]["r0_float"])
    g_phy = 2.0 * (1.0 - (12.0 / 13.0) * r0_val)  # 0.560103
    g_lb = 2.0 * (1.0 - math.log(2.0))  # 0.613706
    ax.axhline(g_phy, color=PALETTE["blue_main"], ls="--", lw=1.3, label=f"Bimodal Sub-G P2 ({g_phy:.3f})")
    ax.axhline(g_lb, color=PALETTE["amber"], ls="-.", lw=1.3, label=f"Bimodal Sub-G 4b LB ({g_lb:.3f})")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([m[0] for m in methods_b], fontsize=8.8)
    ax.set_ylim(0.0, 1.72)
    ax.set_ylabel("Normalized Distortion $D / V$ (Median, Q1–Q3)")
    ax.set_title("B. E2 (S2): Theory Holds, Anisotropic Geometry Reverses", pad=8)
    ax.legend(loc="upper left")

    # ---------------- Panel C: EXP-R12-03 Env A Paid Causal Filter Across Dwell Length T ----------------
    ax = axes[1, 0]
    dwell_dict = s3["env_A_fixed_marginal_unknown_dwell"]["table_A_by_true_dwell_T"]
    t_vals = [int(k) for k in sorted(dwell_dict.keys(), key=lambda z: int(z))]
    x_t = np.arange(len(t_vals), dtype=np.float64)
    ora_g = [float(dwell_dict[str(t)]["oracle_gain_vs_S2"]) for t in t_vals]
    s8_cL = [float(dwell_dict[str(t)]["S8_voi_net_cL"]) for t in t_vals]
    s4_cL = [float(dwell_dict[str(t)]["S4_full_ack_net_cL"]) for t in t_vals]
    s4_cH = [float(dwell_dict[str(t)]["S4_full_ack_net_cH"]) for t in t_vals]

    ax.plot(x_t, ora_g, "d--", color=PALETTE["violet"], lw=2.0, markersize=6, label="S11 Offline State Ref. (Finite-Sample)")
    ax.plot(x_t, s8_cL, "o-", color=PALETTE["blue_main"], lw=2.2, markersize=6, label="S8 VoI Selective ACK (Low Cost $c_L=1/16$)")
    ax.plot(x_t, s4_cL, "s-", color=PALETTE["teal"], lw=1.9, markersize=5.5, label="S4 Every-Slot ACK ($c_L=1/16$)")
    ax.plot(x_t, s4_cH, "v:", color=PALETTE["red_strong"], lw=1.9, markersize=5.5, label="S4 Every-Slot ACK (High Cost $c_H=1/4$)")
    ax.axhline(0.015, color=PALETTE["amber"], ls="--", lw=1.4, label="Pre-Registered SESOI (+0.015)")
    ax.axhline(0.0, color=PALETTE["neutral"], ls="-", lw=1.0)
    ax.set_ylim(-0.068, 0.022)
    ax.set_xticks(x_t)
    ax.set_xticklabels([str(t) for t in t_vals])
    ax.set_xlabel("Hidden Markov State Dwell Length $T$ (Slots, Unknown to Filter)")
    ax.set_ylabel("1-Slot Net Utility Gain vs Static $S_2$")
    ax.set_title("C. E3 (S4 Env A): Paid Information Cost Erodes Causal Gain", pad=8)
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.44), fontsize=8.2)

    # ---------------- Panel D: EXP-R12-03 Env B Real IEEE 802.15.4 2-Slot Resource Substitution ----------------
    ax = axes[1, 1]
    tb_low = s3["env_B_table_B_2slot_low_c1_16"]["policies"]
    tb_high = s3["env_B_table_B_2slot_high_c1_4"]["policies"]
    v_s2_ref = float(tb_low["S2_static_mean_cooccur"]["V_net_realized"])

    items_d = [
        ("S1 Static\nq1*q2", float(tb_low["S1_static_indep_q1q2"]["V_net_realized"]) - v_s2_ref, PALETTE["neutral"]),
        ("S3 Marg.\nTracker", float(tb_low["S3_marginal_tracker_only"]["V_net_realized"]) - v_s2_ref, PALETTE["teal"]),
        ("S4 Paid\nACK (c_L)", float(tb_low["S4_paid_ack_causal_filter"]["V_net_realized"]) - v_s2_ref, PALETTE["blue_secondary"]),
        ("S12 Shift37\nOffline Ctrl", float(tb_low["S12_shifted37_paid_ack_ctrl"]["V_net_realized"]) - v_s2_ref, PALETTE["red_2"]),
        ("S8 VoI+DP\n(0 ACK=S10)", float(tb_low["S8_voi_hybrid_ack_and_dp_rep"]["V_net_realized"]) - v_s2_ref, PALETTE["blue_main"]),
        ("S10 0-FB\nDP Rep-2", float(tb_low["S10_zero_fb_causal_dp_rep2"]["V_net_realized"]) - v_s2_ref, PALETTE["green_3"]),
        ("S11 Offline\nRef.", float(tb_low["S11_offline_state_and_rep_oracle"]["V_net_realized"]) - v_s2_ref, PALETTE["violet"]),
    ]
    xd = np.arange(len(items_d), dtype=np.float64)
    yd = [it[1] for it in items_d]
    cd = [it[2] for it in items_d]
    bars_d = ax.bar(xd, yd, color=cd, width=0.60, alpha=0.90, edgecolor="#222222", linewidth=0.8)

    y_min_d = min(-0.01, min(yd) - 0.015)
    y_max_d = max(0.03, max(yd) + 0.022)
    ax.set_ylim(y_min_d, y_max_d)
    for rect, val in zip(bars_d, yd):
        y_txt = val + (0.002 if val >= 0 else -0.008)
        ax.text(rect.get_x() + rect.get_width() / 2.0, y_txt, f"{val:+.4f}", ha="center", va="bottom", fontsize=8.1, fontweight="bold")

    mbb = s3["primary_endpoint_env_B_table_B"]["moving_block_bootstrap_7day_10000_seed0"]
    gs_nm = s3["primary_endpoint_env_B_table_B"]["frozen_gamma_star"].split("_")[0]
    g0_nm = s3["primary_endpoint_env_B_table_B"]["frozen_gamma_0_star"].split("_")[0]
    ax.axhline(0.0, color=PALETTE["neutral"], ls="-", lw=1.0)
    ax.axhline(
        float(tb_low["S10_zero_fb_causal_dp_rep2"]["V_net_realized"]) - v_s2_ref + 0.015,
        color=PALETTE["amber"],
        ls="--",
        lw=1.3,
        label="S10 Zero-FB Rep-2 + 0.015 SESOI",
    )
    ax.set_xticks(xd)
    ax.set_xticklabels([it[0] for it in items_d], fontsize=8.4)
    ax.set_ylabel("2-Slot Net Utility Gain vs Static $S_2$ ($B_{\\mathrm{extra}}=2$)")
    ax.set_title("D. E3 (S4 Env B): Mercator 50-Node 802.15.4 Replay", pad=8)
    ax.text(
        0.03,
        0.84,
        f"509 triples (420 phy bursts), 10,689x100-pkt:\n$S_8$ buys 0 ACKs ($S_8\\equiv S_{{10}}$, $\\Delta_{{\\mathrm{{net}}}}={mbb['obs_mean']:+.4f}$)\n7-day MBB 1/60 LCB = {mbb['lcb_one_sided_1_over_60']:+.4f}",
        transform=ax.transAxes,
        fontsize=8.1,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F7F9FC", "edgecolor": PALETTE["neutral_light"]},
    )
    ax.legend(loc="upper right", fontsize=8.1)

    out_pdf = REPORT_DIR / "fig_r12_diagnostic_mechanism.pdf"
    out_png = REPORT_DIR / "fig_r12_diagnostic_mechanism.png"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"SAVED_R12_DIAGNOSTIC_FIGURE: {out_pdf} & {out_png}")


if __name__ == "__main__":
    main()
