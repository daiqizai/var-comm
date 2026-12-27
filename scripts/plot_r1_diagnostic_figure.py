#!/usr/bin/env python3
"""
Generate Round 1 publication-quality 2x2 diagnostic figure directly from Stage 4 raw summaries & per-source CSVs,
following figures4papers house conventions (PALETTE, frameless legends, top/right spines off, PDF + 300-DPI PNG).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

WT_ROOT = Path(__file__).resolve().parents[1]
EXP_ROOT = WT_ROOT / "rounds" / "round1" / "experiments"
OUT_DIR = WT_ROOT / "rounds" / "round1" / "reports"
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
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.linewidth": 1.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.width": 1.4,
        "ytick.major.width": 1.4,
        "legend.frameon": False,
        "legend.fontsize": 9.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def bootstrap_ci_cols(df: pd.DataFrame, cols: list[str], seed: int = 20261227) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    arr = df[cols].to_numpy(dtype=np.float64)
    n = arr.shape[0]
    idx = rng.integers(0, n, size=(4000, n))
    boot_means = arr[idx].mean(axis=1)  # [4000, C]
    means = arr.mean(axis=0)
    lo = np.quantile(boot_means, 0.025, axis=0)
    hi = np.quantile(boot_means, 0.975, axis=0)
    return means, means - lo, hi - means


def main() -> None:
    apply_style()

    s1 = json.loads((EXP_ROOT / "EXP-R1-01" / "summary_dev.json").read_text())
    df1 = pd.read_csv(EXP_ROOT / "EXP-R1-01" / "per_source_metrics_dev.csv")
    s2 = json.loads((EXP_ROOT / "EXP-R1-02" / "summary_dev.json").read_text())
    s3 = json.loads((EXP_ROOT / "EXP-R1-03" / "summary_dev.json").read_text())
    s4 = json.loads((EXP_ROOT / "EXP-R1-04" / "summary_dev.json").read_text())

    fig, axes = plt.subplots(2, 2, figsize=(15.2, 9.5))
    plt.subplots_adjust(wspace=0.38, hspace=0.40)

    # --- Panel (a): EXP-R1-03 Concavity defeats 1-shot causal stopping ---
    ax = axes[0, 0]
    keys3 = ["cheap_nogen", "fixed_causal", "channel_causal", "oracle_1shot", "equal_split_strict", "equal_split_generous"]
    labels3 = [
        "No-Gen\n(0 tok)",
        "Fixed Stop\n(625 tok)",
        "Ch-Stop\n(625 tok)",
        "1-Shot Ora.\n(625 tok)",
        "Eq-Split*\n(2x200)",
        "Eq-Split+\n(2x369)",
    ]
    colors3 = [PALETTE["neutral"], PALETTE["blue_secondary"], PALETTE["blue_main"], PALETTE["violet"], PALETTE["red_strong"], PALETTE["green_3"]]
    means3 = [s3["window_loss_4frame_lower_is_better"][k]["mean"] for k in keys3]
    err_lo3 = [means3[i] - s3["window_loss_4frame_lower_is_better"][k]["ci95_low"] for i, k in enumerate(keys3)]
    err_hi3 = [s3["window_loss_4frame_lower_is_better"][k]["ci95_high"] - means3[i] for i, k in enumerate(keys3)]
    x3 = np.arange(len(keys3))
    bars = ax.bar(x3, means3, yerr=[err_lo3, err_hi3], capsize=3.5, color=colors3, width=0.58, edgecolor="black", linewidth=0.7)
    for b, m in zip(bars, means3):
        ax.text(b.get_x() + b.get_width() / 2, m + 0.068, f"{m:.3f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax.set_xticks(x3)
    ax.set_xticklabels(labels3, fontsize=8.8)
    ax.set_ylim(0.95, 1.90)
    ax.set_ylabel("4-Frame Window Loss (Lower = Better)")
    ax.set_title("(a) EXP-R1-03: Concave Gain Defeats 1-Shot Stop", fontsize=11.2, pad=8)
    ax.axhline(means3[4], color=PALETTE["red_strong"], linestyle="--", linewidth=1.1, alpha=0.7)

    # --- Panel (b): EXP-R1-01 Impulse response g_1..g_6 on human multi-instance masks ---
    ax = axes[0, 1]
    g_cols = [f"g{k}" for k in range(1, 7)]
    g_means, g_lo, g_hi = bootstrap_ci_cols(df1, g_cols)
    lags = np.arange(1, 7)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.2)
    ax.fill_between(lags, g_means - g_lo, g_means + g_hi, color=PALETTE["red_soft"], alpha=0.45, label="95% Source Bootstrap CI (N=30 videos)")
    ax.plot(lags, g_means, marker="o", markersize=6.5, linewidth=2.4, color=PALETTE["red_strong"], label="Write vs Freeze IoU Impulse $g_k$")
    for k_lag, gm in zip(lags, g_means):
        ax.text(k_lag, gm - 0.55, f"{gm:.2f}", ha="center", va="top", fontsize=8.8, color=PALETTE["red_strong"], fontweight="bold")
    ax.set_xticks(lags)
    ax.set_xticklabels([f"Lag k={k}" for k in lags])
    ax.set_ylim(-10.5, 2.7)
    ax.set_ylabel("Multi-Object Mask IoU Diff (pp)")
    ax.set_title("(b) EXP-R1-01: Immediate Drift on Human Masks", fontsize=11.2, pad=8)
    ax.text(
        1.08, 1.15,
        f"Short-term S = {s1['partA_impulse_response']['S_short_12_pp_frame']['mean']:.2f} pp (Hypothesized > 0)\n"
        f"V(C_A) = {s1['partA_impulse_response']['V_CA_D4_pp_frame']['mean']:.2f}, "
        f"V(C_B) = {s1['partA_impulse_response']['V_CB_D17_pp_frame']['mean']:.2f} (No Sign Flip)",
        fontsize=8.8, bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF8E7", edgecolor=PALETTE["gold"], linewidth=1.0),
    )
    ax.legend(loc="lower right")

    # --- Panel (c): EXP-R1-02 Symbolic Bridge-Entity vs Black-Box Counterfactual Probing ---
    ax = axes[1, 0]
    methods2 = ["Random /\nCoin-Flip", "Neural Probe\n(Proposed)", "Bridge-Entity\n(Killer*)", "True-Sign\nOracle"]
    bal_accs = [
        50.0,
        100.0 * s2["sign_prediction"]["proposed_counterfactual_probe"]["balanced_acc"],
        100.0 * s2["sign_prediction"]["deadliest_bridge_entity_heuristic"]["balanced_acc"],
        100.0,
    ]
    f1_scores = [
        s2["main_table_f1"]["rand_2blk"]["mean"],
        s2["main_table_f1"]["proposed_probe_2blk"]["mean"],
        s2["main_table_f1"]["deadliest_bridge_heur_2blk"]["mean"],
        s2["main_table_f1"]["oracle_2blk"]["mean"],
    ]
    x2 = np.arange(len(methods2))
    w2 = 0.34
    b_acc = ax.bar(x2 - w2 / 2, bal_accs, width=w2, color=PALETTE["blue_main"], edgecolor="black", linewidth=0.7, label="Synergy Sign Balanced Acc (%)")
    ax2_r = ax.twinx()
    ax2_r.spines["top"].set_visible(False)
    b_f1 = ax2_r.bar(x2 + w2 / 2, f1_scores, width=w2, color=PALETTE["teal"], edgecolor="black", linewidth=0.7, label="2-Block Erasure QA F1 (pp)")
    for b, v in zip(b_acc, bal_accs):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, color=PALETTE["blue_main"], fontweight="bold")
    for b, v in zip(b_f1, f1_scores):
        ax2_r.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, color=PALETTE["teal"], fontweight="bold")
    ax.set_xticks(x2)
    ax.set_xticklabels(methods2, fontsize=8.8)
    ax.set_ylim(0, 116)
    ax2_r.set_ylim(0, 17.5)
    ax.set_ylabel("Synergy Sign Balanced Acc (%)")
    ax2_r.set_ylabel("2-Block Wireless QA F1 (pp)")
    ax.set_title("(c) EXP-R1-02: Bridge Entity Beats Neural Probe", fontsize=11.2, pad=8)
    lines1, labs1 = ax.get_legend_handles_labels()
    lines2, labs2 = ax2_r.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labs1 + labs2, loc="upper left", fontsize=8.5)

    # --- Panel (d): EXP-R1-04 CORD-v2 Calibration Eliminates Candidate-Expansion Crash ---
    ax = axes[1, 1]
    ks = [1, 2, 4, 8, 16]
    g4 = s4["subexp_4A_candidate_search_vs_killer_baselines"]["grid"]
    naive_b4 = [g4["b=4"][f"K={k}"]["naive_first_pass_utility"] for k in ks]
    bayes_b4 = [g4["b=4"][f"K={k}"]["killerA_bayes_calibrated_utility"] for k in ks]
    naive_b6 = [g4["b=6"][f"K={k}"]["naive_first_pass_utility"] for k in ks]
    bayes_b6 = [g4["b=6"][f"K={k}"]["killerA_bayes_calibrated_utility"] for k in ks]

    xk = np.arange(len(ks))
    ax.axhline(0.0, color="black", linestyle=":", linewidth=1.0)
    ax.plot(xk, naive_b4, marker="s", linestyle="--", linewidth=2.0, color=PALETTE["red_strong"], label="Naive First-Pass Hash (b=4 bits)")
    ax.plot(xk, bayes_b4, marker="o", linestyle="-", linewidth=2.4, color=PALETTE["blue_main"], label="Bayes Selective Accept* (b=4 bits)")
    ax.plot(xk, naive_b6, marker="^", linestyle="--", linewidth=1.8, color=PALETTE["gold"], label="Naive First-Pass Hash (b=6 bits)")
    ax.plot(xk, bayes_b6, marker="D", linestyle="-", linewidth=2.2, color=PALETTE["green_3"], label="Bayes Selective Accept* (b=6 bits)")
    ax.set_xticks(xk)
    ax.set_xticklabels([f"K={k}" for k in ks])
    ax.set_ylim(-1.05, 0.82)
    ax.set_xlabel("OCR Candidate Pool Size K (CORD-v2 Scanned Receipts, N=100)")
    ax.set_ylabel("Expected Decision Utility (+1 / 0 / -10)")
    ax.set_title("(d) EXP-R1-04: Bayes Calibration Halts K-Crash", fontsize=11.2, pad=8)
    ax.legend(loc="lower left", fontsize=8.4)

    out_pdf = OUT_DIR / "fig_r1_diagnostic_mechanism.pdf"
    out_png = OUT_DIR / "fig_r1_diagnostic_mechanism.png"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"[FIG-OK] Saved {out_pdf} and {out_png}", flush=True)


if __name__ == "__main__":
    main()
