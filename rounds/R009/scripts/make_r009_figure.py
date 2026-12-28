#!/usr/bin/env python3
"""Render publication-grade 4-panel R009 diagnostic figure (fig_r009_diagnostic.{png,pdf}).

Follows repository scientific-figure-making conventions:
- Headless Agg backend, vector PDF + 300-DPI PNG export.
- PALETTE colors (#0F4D92, #3775BA, #8BCF8B, #B64342, #42949E, #9A4D8E, #CFCECE).
- Top and right spines disabled, frameless legends, generous margins for zero overlap.
- Zero hardcoded private paths (resolves relative to rounds/R009/).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_3": "#56A868",
    "red_strong": "#B64342",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "amber": "#D48817",
    "neutral": "#8E8E8E",
    "light_fill": "#EAEFF7",
}


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial", "sans-serif"],
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.linewidth": 1.6,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 8.7,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle=":", linewidth=0.7, alpha=0.45, color="#B8B8B8")
    ax.set_axisbelow(True)


def h2(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    return -p * np.log2(p) - (1.0 - p) * np.log2(1.0 - p)


def main() -> None:
    apply_style()
    round_dir = Path(__file__).resolve().parents[1]
    out_dir = round_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(14.6, 10.4))
    plt.subplots_adjust(left=0.065, right=0.98, top=0.892, bottom=0.075, wspace=0.23, hspace=0.33)
    fig.suptitle(
        "R009 Diagnostic Synthesis: Distributed Noise Walls, Non-Nested CSI Gain vs Zero-Header Switch,\n"
        "Log-Loss vs Physical NMSE Dissociation, and Hierarchical Burst-Gap Fragmentation",
        fontsize=12.8,
        fontweight="bold",
        y=0.972,
    )

    # ------------------------------------------------------------------
    # Panel A: R009-EXP1 Distributed Speech Commands Noise Explosion vs Syndrome Ceiling
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    style_ax(ax)
    exp1_csv = round_dir / "exp1_distributed_quotient_reconciliation" / "results" / "rate_snr_sweep.csv"
    with exp1_csv.open("r", encoding="utf-8") as f:
        r1 = [
            r
            for r in csv.DictReader(f)
            if r["arm"] == "Original" and r["rate"] == "0.421875" and r["p_erase"] == "0.1"
        ]

    snrs = ["clean", "10dB", "5dB", "0dB"]
    x_idx = np.arange(len(snrs))

    def get_exp1_series(method_name: str, field_fn):
        by_s = {r["snr"]: r for r in r1 if r["method"] == method_name}
        return np.array([field_fn(by_s[s]) for s in snrs], dtype=float)

    h_pobs_marg = get_exp1_series("QuotientFiber_Marginal_LDPC", lambda r: float(h2(float(r["p_obs"]))))
    h_pobs_hard = get_exp1_series("FineMAP_HardProj_LDPC", lambda r: float(h2(float(r["p_obs"]))))
    h_pobs_bin = get_exp1_series("DirectBinary_Classifier_LDPC", lambda r: float(h2(float(r["p_obs"]))))

    e_loc_marg = get_exp1_series(
        "QuotientFiber_Marginal_LDPC", lambda r: 50.0 * (float(r["e_A"]) + float(r["e_B"]))
    )
    e_loc_bin = get_exp1_series(
        "DirectBinary_Classifier_LDPC", lambda r: 50.0 * (float(r["e_A"]) + float(r["e_B"]))
    )

    ax.plot(
        x_idx,
        h_pobs_marg,
        "-o",
        color=PALETTE["blue_main"],
        linewidth=2.3,
        markersize=6.5,
        label=r"Quotient Marginal $h_2(p_{\mathrm{obs}})$ (12.5%–27.1% local $e$)",
    )
    ax.plot(
        x_idx,
        h_pobs_hard,
        "--s",
        color=PALETTE["teal"],
        linewidth=1.9,
        markersize=5.5,
        label=r"Fine-MAP Project $h_2(p_{\mathrm{obs}})$ (12.5%–27.4% local $e$)",
    )
    ax.plot(
        x_idx,
        h_pobs_bin,
        "-.^",
        color=PALETTE["red_strong"],
        linewidth=2.0,
        markersize=6.0,
        label=r"Direct Binary $h_2(p_{\mathrm{obs}})$ (14.8%–29.4% local $e$)",
    )

    ax.axhline(
        0.421875,
        color="#222222",
        linestyle="-",
        linewidth=1.8,
        label="Weak-link syndrome ceiling $m/N = 0.4219$ ($e^\\star \\approx 0.84\\%$)",
    )
    ax.axhline(
        float(h2(1.0 / 14.0)),
        color=PALETTE["green_3"],
        linestyle=":",
        linewidth=1.8,
        label=r"True noiseless hazard entropy $h_2(1/14) = 0.3712$",
    )
    ax.fill_between([-0.2, 3.2], 0.30, 0.421875, color="#DDF3DE", alpha=0.42)

    ax.annotate(
        f"local e: {e_loc_marg[0]:.1f}% vs {e_loc_bin[0]:.1f}%\n(BP conv = 0%)",
        xy=(x_idx[0], h_pobs_marg[0]),
        xytext=(0.06, 0.705),
        fontsize=8.2,
        color=PALETTE["blue_main"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["blue_main"], "lw": 1.0},
    )
    ax.annotate(
        f"local e: {e_loc_marg[2]:.1f}% vs {e_loc_bin[2]:.1f}%\n(BP conv = 0%)",
        xy=(x_idx[2], h_pobs_marg[2]),
        xytext=(1.42, 1.015),
        fontsize=8.2,
        color=PALETTE["blue_main"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["blue_main"], "lw": 1.0},
    )

    ax.set_xticks(x_idx)
    ax.set_xticklabels(["Clean", "10 dB", "5 dB (Main)", "0 dB"])
    ax.set_xlim(-0.2, 3.2)
    ax.set_ylim(0.30, 1.13)
    ax.set_xlabel("Unseen-Speaker Acoustic Condition (40 Disjoint Pairs, DS-035)")
    ax.set_ylabel("Effective Difference Entropy $h_2(p_{\\mathrm{obs}})$ (bit/slot)")
    ax.set_title("(A) EXP1: Dual-Terminal Noise Wall Above Syndrome Capacity")
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.43), ncol=1, fontsize=8.1)

    # ------------------------------------------------------------------
    # Panel B: R009-EXP2 800B Non-Nested Future Exclusivity vs Zero-Header HardSwitch
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    style_ax(ax)
    exp2_csv = round_dir / "exp2_non_nested_common_preallocation" / "results" / "misprediction_sweep.csv"
    with exp2_csv.open("r", encoding="utf-8") as f:
        r2 = [r for r in csv.DictReader(f) if r["track"] == "offset"]

    e_grid = ["0", "0.05", "0.1", "0.15", "0.2", "0.3", "0.5"]
    e_vals = np.array([float(x) * 100.0 for x in e_grid])

    def get_exp2_curve(mname: str) -> np.ndarray:
        mp = {r["condition"]: float(r["D_sum"]) for r in r2 if r["method"] == mname}
        return np.array([mp[c] for c in e_grid], dtype=float)

    c_fix = get_exp2_curve("Fixed_ConvexHull_LP")
    c_hard = get_exp2_curve("Classical_Adaptive_HardSwitch")
    c_dp = get_exp2_curve("Classical_Adaptive_ExactDP")
    c_vq = get_exp2_curve("Learned_ProductVQ_Adaptive")

    e_top10_vq = next(
        float(r["D_sum"])
        for r in r2
        if r["method"] == "Learned_ProductVQ_Adaptive" and r["condition"] == "energy_top10"
    )
    e_top10_hard = next(
        float(r["D_sum"])
        for r in r2
        if r["method"] == "Classical_Adaptive_HardSwitch" and r["condition"] == "energy_top10"
    )

    ax.plot(
        e_vals,
        c_fix,
        "--",
        color=PALETTE["neutral"],
        linewidth=2.2,
        label="Fixed Convex Hull LP (No CSI: 0.2083)",
    )
    ax.plot(
        e_vals,
        c_hard,
        "-^",
        color=PALETTE["green_3"],
        linewidth=2.3,
        markersize=6.0,
        label="Classical HardSwitch (0 B tier hdr: 0.0868 @ 10%)",
    )
    ax.plot(
        e_vals,
        c_vq,
        "-o",
        color=PALETTE["blue_main"],
        linewidth=2.3,
        markersize=6.0,
        label="Learned Product-VQ (12 B tier hdr: 0.0939 @ 10%)",
    )
    ax.plot(
        e_vals,
        c_dp,
        ":s",
        color=PALETTE["violet"],
        linewidth=2.0,
        markersize=5.2,
        label="Classical ExactDP (12 B tier hdr: 0.0971 @ 10%)",
    )
    ax.scatter(
        [10.0],
        [0.0],
        marker="*",
        s=120,
        color=PALETTE["teal"],
        zorder=5,
        label="Free Stage-2 Sharing Intervention (D = 0.0000)",
    )
    ax.scatter(
        [10.0, 10.0],
        [e_top10_vq, e_top10_hard],
        marker="D",
        s=48,
        color=PALETTE["red_strong"],
        zorder=5,
        label=f"Top-10% Energy-Correlated Error ({e_top10_vq:.3f} / {e_top10_hard:.3f})",
    )
    ax.axvline(10.0, color="#444444", linestyle=":", linewidth=1.3)
    ax.annotate(
        "Gate 1 PASS (+55.0% vs Fixed)\nGate 2 FAIL (-0.0071 vs 0B HardSwitch)",
        xy=(10.0, 0.0939),
        xytext=(15.5, 0.032),
        fontsize=8.4,
        color=PALETTE["blue_main"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["blue_main"], "lw": 1.0},
    )

    ax.set_xlim(-1.5, 51.5)
    ax.set_ylim(-0.02, 0.47)
    ax.set_xlabel("Future-Link Prediction Error Rate $e$ (%) (50 Client Pairs, DS-036)")
    ax.set_ylabel("Summed 2-Receiver Distortion $D_\\Sigma$")
    ax.set_title("(B) EXP2: 800 B Non-Nested Pre-Allocation & Header Tax")
    ax.legend(loc="upper left", ncol=1)

    # ------------------------------------------------------------------
    # Panel C: R009-EXP3 Log-Loss Win vs Physical NMSE Dissociation (ESC-50)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    style_ax(ax)
    exp3_json = json.loads(
        (round_dir / "exp3_graceful_tunable_core_mdc" / "results" / "dev_summary.json").read_text(encoding="utf-8")
    )
    imp_means = exp3_json["cohorts"]["impulsive_positive"]["primary_means"]

    methods_c = [
        ("Fixed_ConvexHull_LP", "Fixed Convex\nHull LP", PALETTE["neutral"]),
        ("Shuffled_CSI_Control", "Shuffled CSI\nControl", PALETTE["amber"]),
        ("Classical_Adaptive_CoreSwitch_CausalEnvelope", "CSI-Matched\nClassical Switch", PALETTE["teal"]),
        ("Learned_GracefulMDC", "Learned\nGraceful MDC", PALETTE["blue_main"]),
    ]

    x_c = np.arange(3)
    width = 0.19
    # Normalize Log-Loss by 200 B so all 3 metrics fit cleanly on [0, 1.15] with exact raw value annotations!
    for i, (mkey, mlabel, col) in enumerate(methods_c):
        d = imp_means[mkey]
        vals = np.array([d["loss_B"] / 200.0, d["wave_nmse"], d["envelope_nmse"]], dtype=float)
        raw_strs = [f"{d['loss_B']:.1f}B", f"{d['wave_nmse']:.2f}", f"{d['envelope_nmse']:.2f}"]
        bars = ax.bar(
            x_c + (i - 1.5) * width,
            vals,
            width=width * 0.93,
            color=col,
            edgecolor="#222222",
            linewidth=0.7,
            label=mlabel.replace("\n", " "),
        )
        for b, s_txt in zip(bars, raw_strs):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                b.get_height() + 0.018,
                s_txt,
                ha="center",
                va="bottom",
                fontsize=7.7,
                rotation=0,
            )

    ax.annotate(
        "Discrete Log-Loss: 53/53 wins\n(LCB99.375 = +53.6 B vs LP,\n +0.67 B vs Classical Switch)",
        xy=(0 + 1.5 * width, imp_means["Learned_GracefulMDC"]["loss_B"] / 200.0),
        xytext=(-0.38, 1.03),
        fontsize=8.1,
        color=PALETTE["blue_main"],
    )
    ax.annotate(
        "Physical NMSE: 45/53 losses!\nFixed MDCT/MDSQ beats discrete\ninnovation pulse ceiling (0.92)",
        xy=(1 - 1.5 * width, imp_means["Fixed_ConvexHull_LP"]["wave_nmse"]),
        xytext=(0.98, 1.04),
        fontsize=8.1,
        color=PALETTE["red_strong"],
    )

    ax.set_xticks(x_c)
    ax.set_xticklabels(
        [
            "Weighted Log-Loss\n(scaled / 200 B, lower better)",
            "Physical Waveform\nNMSE (lower better)",
            "1-ms Envelope\nNMSE (lower better)",
        ]
    )
    ax.set_ylim(0.0, 1.39)
    ax.set_ylabel("Normalized Loss / Physical NMSE (e = 10%, 512 B)")
    ax.set_title("(C) EXP3: Log-Loss Win vs Physical NMSE Dissociation (53 Sources)")
    ax.legend(loc="upper right", ncol=2, fontsize=8.0)

    # ------------------------------------------------------------------
    # Panel D: R009-EXP4 Two-Level Fragmentation & 9.14 B Explicit Summary Assassin
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    style_ax(ax)
    exp4_csv = round_dir / "exp4_burst_posterior_concentration_audit" / "results" / "budget_sweep.csv"
    with exp4_csv.open("r", encoding="utf-8") as f:
        r4 = [r for r in csv.DictReader(f) if r["channel"] == "GE"]

    budgets = [256, 384, 512, 768]

    def get_exp4_f1(mname: str) -> np.ndarray:
        mp = {int(r["budget"]): float(r["F1_exact"]) * 100.0 for r in r4 if r["method"] == mname}
        return np.array([mp[b] for b in budgets], dtype=float)

    f1_exp = get_exp4_f1("Explicit_EventSummaryHeader_3xRS")
    f1_joint = get_exp4_f1("Explicit_JointSummary_RS")
    f1_wit = get_exp4_f1("HSMM_List_LinearWitness_K1")
    f1_map = get_exp4_f1("Base_DeltaZstd_RS_MAP")
    f1_mmse = get_exp4_f1("Base_DeltaZstd_RS_MMSE")

    ax.plot(
        budgets,
        f1_exp,
        "-^",
        color=PALETTE["red_strong"],
        linewidth=2.4,
        markersize=6.5,
        label="Explicit 3xRS Event Header (9.14 B avg: 98.3% @ 512 B)",
    )
    ax.plot(
        budgets,
        f1_joint,
        "--d",
        color=PALETTE["amber"],
        linewidth=2.0,
        markersize=5.8,
        label="Explicit Joint Rain+Front Header (47.5 B avg: 96.4% @ 512 B)",
    )
    ax.plot(
        budgets,
        f1_wit,
        "-o",
        color=PALETTE["blue_main"],
        linewidth=2.3,
        markersize=6.0,
        label="HSMM List + 16b Linear Witness K=1/K=5 (11.5% @ 512 B)",
    )
    ax.plot(
        budgets,
        f1_map,
        ":s",
        color=PALETTE["teal"],
        linewidth=1.9,
        markersize=5.2,
        label="Base 4-Ch Delta+Zstd+RS Viterbi MAP (9.6% @ 512 B)",
    )
    ax.plot(
        budgets,
        f1_mmse,
        "-.",
        color=PALETTE["neutral"],
        linewidth=1.7,
        label="Base 4-Ch Delta+Zstd+RS MMSE (0.8% @ 512 B)",
    )

    ax.axvline(512, color="#444444", linestyle=":", linewidth=1.3)
    ax.annotate(
        "32/32 stations won by Explicit 3xRS\n(LCB99.375 = -89.87 pp for Witness!)\n\n"
        "Mechanism audit (92 GE gaps, pi > 0.5):\n"
        "• Marginal onset MAP matches 1/(1+q_inf) (0 err)\n"
        "• Viterbi deletes 78/92 (39 outside 1/(1+q_inf)\n"
        "  due to 2nd-stage duration fragmentation!)",
        xy=(512, 11.47),
        xytext=(395, 34.0),
        fontsize=8.1,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8F9FB", "edgecolor": "#CCCCCC"},
        arrowprops={"arrowstyle": "->", "color": PALETTE["blue_main"], "lw": 1.0},
    )

    ax.set_xticks(budgets)
    ax.set_xlim(230, 795)
    ax.set_ylim(-3.0, 108.0)
    ax.set_xlabel("Total Billed Wire Budget per 336-h 4-Ch Window (Bytes, GE Burst p=0.20)")
    ax.set_ylabel("Exact Precipitation Event Recovery $F_1$ (%)")
    ax.set_title("(D) EXP4: 9.14 B Explicit Summary Assassin & Viterbi Deletion")
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.72), fontsize=8.0)

    png_path = out_dir / "fig_r009_diagnostic.png"
    pdf_path = out_dir / "fig_r009_diagnostic.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"Saved {png_path} ({png_path.stat().st_size} B) and {pdf_path} ({pdf_path.stat().st_size} B)")


if __name__ == "__main__":
    main()
