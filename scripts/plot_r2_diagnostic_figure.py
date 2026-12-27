#!/usr/bin/env python3
"""
Generate Round 2 publication-quality 2x2 diagnostic figure directly from Stage 4 & Stage 5 audited data,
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
EXP_ROOT = WT_ROOT / "rounds" / "round2" / "experiments"
OUT_DIR = WT_ROOT / "rounds" / "round2" / "reports"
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
        "font.size": 10.8,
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
    })


def main() -> None:
    apply_style()

    s1 = json.loads((EXP_ROOT / "EXP-R2-01" / "summary_dev.json").read_text())
    s2 = json.loads((EXP_ROOT / "EXP-R2-02" / "summary_dev.json").read_text())

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 9.8))
    plt.subplots_adjust(wspace=0.34, hspace=0.42)

    # --- Panel (a): EXP-R2-01 48-bit Bit-Allocation Curves on C_A vs C_B ---
    ax = axes[0, 0]
    schemes = ["B8_0_Hold", "B8_0_AgeAR4", "Split_7_1", "Split_6_2", "Split_5_3", "Split_4_4"]
    x_labels = [
        "Hold\n(48+0b)",
        "AgeAR4*\n(48+0b)",
        "Split 7+1\n(42+6b)",
        "Split 6+2\n(36+12b)",
        "Split 5+3\n(30+18b)",
        "Split 4+4\n(24+24b)",
    ]
    ca_means = [s1["normalized_mse_lower_is_better"][f"C_A_{k}"]["mean"] for k in schemes]
    cb_means = [s1["normalized_mse_lower_is_better"][f"C_B_{k}"]["mean"] for k in schemes]
    x = np.arange(len(schemes))
    w = 0.35
    b_ca = ax.bar(x - w / 2, ca_means, width=w, color=PALETTE["blue_main"], edgecolor="black", linewidth=0.7, label=r"$C_A$: $L \in \{0, 2\}$ (50% loss)")
    b_cb = ax.bar(x + w / 2, cb_means, width=w, color=PALETTE["red_strong"], edgecolor="black", linewidth=0.7, label=r"$C_B$: $L \in \{0, 1, 3\}$ (50% loss)")
    for b, v in zip(b_ca, ca_means):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8, color=PALETTE["blue_main"], fontweight="bold")
    for b, v in zip(b_cb, cb_means):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8, color=PALETTE["red_strong"], fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=8.6)
    ax.set_ylim(0.22, 0.505)
    ax.set_ylabel("Normalized 6-Axis IMU MSE (Lower = Better)")
    ax.set_title("(a) EXP-R2-01: Uniform Dominance Yields V_adapt = 0%", pad=8)
    inter = s1["mechanism_and_kill_criteria_checks"]["realized_interaction_CA_minus_CB"]
    ax.text(
        0.02, 0.72,
        f"Interaction (Delta_A - Delta_B) = +{inter['mean']:.4f}\n"
        f"95% CI [+{inter['ci95_low']:.4f}, +{inter['ci95_high']:.4f}] (P>0 = 100%)\n"
        f"Yet Split 5+3 wins BOTH C_A & C_B -> V_adapt = 0%",
        transform=ax.transAxes,
        fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#FFF8E7", edgecolor=PALETTE["gold"], linewidth=1.0),
    )
    ax.legend(loc="upper right", fontsize=8.1)

    # --- Panel (b): EXP-R2-01 Forensic Breakdown of Multi-Lag Receiver History ---
    ax = axes[0, 1]
    hist_cats = [
        "4-Pkt Consec\n(Full AR4)",
        "Gap=1\n(Non-Consec)",
        "Gap=2\n(AR2)",
        "Gap=3\n(AR2)",
        "Gap=4\n(AR2)",
    ]
    assumed_mix = [50.0, 0.0, 0.0, 50.0, 0.0]
    emp_ca_mix = [12.60, 37.38, 0.0, 50.02, 0.0]
    emp_cb_mix = [12.57, 37.49, 24.99, 0.0, 24.95]
    xh = np.arange(len(hist_cats))
    wh = 0.26
    ax.bar(xh - wh, assumed_mix, width=wh, color=PALETTE["neutral"], edgecolor="black", linewidth=0.7, label="Static Age-Curve Assumption")
    ax.bar(xh, emp_ca_mix, width=wh, color=PALETTE["blue_main"], edgecolor="black", linewidth=0.7, label=r"Realized $C_A$ RX History (5.43M drops)")
    ax.bar(xh + wh, emp_cb_mix, width=wh, color=PALETTE["red_strong"], edgecolor="black", linewidth=0.7, label=r"Realized $C_B$ RX History (5.43M drops)")
    ax.set_xticks(xh)
    ax.set_xticklabels(hist_cats, fontsize=8.6)
    ax.set_ylim(0, 86)
    ax.set_ylabel("Fraction of Dropped Slots (%)")
    ax.set_title("(b) EXP-R2-01: Multi-Lag RX Filter Breaks Renewal Plug-In", pad=8)
    pred_v = s1["mechanism_and_kill_criteria_checks"]["theoretical_age_curve_predicted_CA_minus_CB"]
    real_v = inter["mean"]
    ax.text(
        0.02, 0.66,
        f"Static Renewal Pred: {pred_v:+.5f} (Wrong Sign!)\n"
        f"Realized Traj. Diff: {real_v:+.5f} (143.5% Err)\n"
        r"Cause: $(1/2)^3 = 12.5\%$ full AR4, not 50%",
        transform=ax.transAxes,
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#FDEDEC", edgecolor=PALETTE["red_strong"], linewidth=1.0),
    )
    ax.legend(loc="upper right", fontsize=7.8)

    # --- Panel (c): EXP-R2-02 Risk Curves vs Link Correlation q on UCI Sentiment-331 & Speech ---
    ax = axes[1, 0]
    qs = [0.05, 0.15, 0.25, 0.35, 0.45]
    q_keys = [f"q={q:.2f}" for q in qs]
    tx_q = s2["uci_sentiment_331"]["q_curve_error_pct_lower_is_better"]
    sp_q = s2["speech_commands_v002"]["q_curve_error_pct_lower_is_better"]

    ax.plot(qs, [tx_q[k]["rep_maj"] for k in q_keys], marker="^", linestyle=":", linewidth=1.8, color=PALETTE["neutral"], label="Text: Repeated Majority (M, M)")
    ax.plot(qs, [tx_q[k]["orth_maj_counterexampleA"] for k in q_keys], marker="D", linestyle="--", linewidth=1.9, color=PALETTE["gold"], label="Text: Orth-Majority (Counterex. A)")
    ax.plot(qs, [tx_q[k]["hard65536_adaptive"] for k in q_keys], marker="s", linestyle="--", linewidth=2.0, color=PALETTE["red_strong"], label="Text: Adaptive Hard-65536 (Gate 1 Fail)")
    ax.plot(qs, [tx_q[k]["cont4choice_adaptive"] for k in q_keys], marker="o", linestyle="-", linewidth=2.4, color=PALETTE["blue_main"], label="Text: Adaptive Cont-4Choice VQ")
    ax.plot(qs, [sp_q[k]["sym_774_counterexampleB"] for k in q_keys], marker="v", linestyle="-.", linewidth=1.8, color=PALETTE["violet"], label="Speech: Sym-(7,7,4) (Counterex. B)")
    ax.plot(qs, [sp_q[k]["hard65536_adaptive"] for k in q_keys], marker="x", linestyle=":", linewidth=1.9, color=PALETTE["teal"], label="Speech: Adaptive Hard-65536 (Gate 1 Fail)")

    ax.set_xticks(qs)
    ax.set_xticklabels([f"q={q:.2f}" for q in qs])
    ax.set_ylim(38.0, 48.6)
    ax.set_xlabel("Simultaneous 2-Link Delivery Probability q (Marginals Fixed at 0.5)")
    ax.set_ylabel("3-Task Mean Error Rate (%, Lower = Better)")
    ax.set_title("(c) EXP-R2-02: Algebraic Counterexamples Beat Naive Encoders", pad=8)
    ax.legend(loc="upper left", fontsize=7.7, ncol=2, columnspacing=0.9)

    # --- Panel (d): EXP-R2-02 Gate 1/2 Mean Gain vs Worst-10% Tail Degradation (CVaR10) ---
    ax = axes[1, 1]
    sp_g1 = s2["speech_commands_v002"]["gate1_hard65536_checks"]["V_adapt_hard_05_45_pp"]
    sp_g2_v = s2["speech_commands_v002"]["gate2_continuous_posterior_checks"]["V_adapt_cont_05_45_pp"]
    sp_g2_ch = s2["speech_commands_v002"]["gate2_continuous_posterior_checks"]["cont_saved_over_hard65536_adapt_pp"]
    tx_g1 = s2["uci_sentiment_331"]["gate1_hard65536_checks"]["V_adapt_hard_05_45_pp"]
    tx_g2_v = s2["uci_sentiment_331"]["gate2_continuous_posterior_checks"]["V_adapt_cont_05_45_pp"]
    tx_g2_ch = s2["uci_sentiment_331"]["gate2_continuous_posterior_checks"]["cont_saved_over_hard65536_adapt_pp"]

    metric_labels = [
        "Speech\nV_H (Hard)",
        "Speech\nV_C (Cont)",
        "Speech\nCont - Hard",
        "Text\nV_H (Hard)",
        "Text\nV_C (Cont)",
        "Text\nCont - Hard",
    ]
    objs = [sp_g1, sp_g2_v, sp_g2_ch, tx_g1, tx_g2_v, tx_g2_ch]
    means_d = [o["mean"] for o in objs]
    ci_lo_d = [o["mean"] - o["ci95_low"] for o in objs]
    ci_hi_d = [o["ci95_high"] - o["mean"] for o in objs]
    cvar_tail = [o["cvar10_low"] for o in objs]

    xd = np.arange(len(metric_labels))
    wd = 0.36
    ax.axhline(0.0, color="black", linestyle="-", linewidth=1.1)
    ax.axhline(0.50, color=PALETTE["red_strong"], linestyle=":", linewidth=1.1, label="Gate-1 Threshold (+0.50 pp)")
    b_m = ax.bar(xd - wd / 2, means_d, yerr=[ci_lo_d, ci_hi_d], capsize=3.0, width=wd, color=PALETTE["blue_main"], edgecolor="black", linewidth=0.7, label="Mean Error Reduction (pp, +/- 95% CI)")
    b_t = ax.bar(xd + wd / 2, cvar_tail, width=wd, color=PALETTE["red_soft"], edgecolor="black", linewidth=0.7, label="Worst-10% Tail CVaR10 (pp)")
    for b, m in zip(b_m, means_d):
        ypos = m + 1.9 if m >= 0 else m - 2.6
        ax.text(b.get_x() + b.get_width() / 2, ypos, f"{m:+.2f}", ha="center", va="bottom", fontsize=7.8, color=PALETTE["blue_main"], fontweight="bold")
    for b, tv in zip(b_t, cvar_tail):
        ax.text(b.get_x() + b.get_width() / 2, tv - 0.6, f"{tv:.1f}", ha="center", va="top", fontsize=7.6, color=PALETTE["red_strong"], fontweight="bold")

    ax.set_xticks(xd)
    ax.set_xticklabels(metric_labels, fontsize=8.3)
    ax.set_ylim(-29.0, 8.5)
    ax.set_ylabel("Error Reduction (pp; Higher = Better)")
    ax.set_title("(d) EXP-R2-02: Gate-1 CI Crosses Zero & Heavy Tail Risk", pad=8)
    ax.legend(loc="lower left", fontsize=8.1)

    out_pdf = OUT_DIR / "fig_r2_diagnostic_mechanism.pdf"
    out_png = OUT_DIR / "fig_r2_diagnostic_mechanism.png"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"[FIG-R2-OK] Saved {out_pdf} and {out_png}", flush=True)


if __name__ == "__main__":
    main()
