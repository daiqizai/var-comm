#!/usr/bin/env python3
"""Generate publication-ready 4-panel diagnostic mechanism figure for Round 26
(`rounds/round26/reports/fig_r26_diagnostic_mechanism.{pdf,png}`).

Calibrated against Stage 5 forensic audit findings `R26-F51..F53`:
- Panel (b): removes incomparable synthetic-lambda vs tournament-curl shading band,
  annotating natural human tournament curl share and pure-gradient counterfactual directly.
- Panel (c): labels `Best No-d1-Stale Periodic 1-Bit` and `Global Joint-Optimal 1-Bit (d1 Stale for q < 4/9)` accurately.
- Panel (d): explicitly tags `[Dev Exploratory]`, `Gait UB +3.0pp / DiD +30.5pp (norm. 101-pt cycle)`,
  and `AirQual G2 seasonal drift (M_mix=0.073b)`.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
R26_DIR = REPO_ROOT / "rounds" / "round26"
RES01 = R26_DIR / "experiments" / "exp_r26_01_hodge_curl_distributed_preference" / "results"
RES02 = R26_DIR / "experiments" / "exp_r26_02_compression_induced_aoi_reversal" / "results"
OUT_PDF = R26_DIR / "reports" / "fig_r26_diagnostic_mechanism.pdf"
OUT_PNG = R26_DIR / "reports" / "fig_r26_diagnostic_mechanism.png"

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_sec": "#3775BA",
    "green": "#4C9F50",
    "red_strong": "#B64342",
    "teal": "#42949E",
    "neutral_dark": "#4D4D4D",
    "neutral_light": "#CFCECE",
}


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 11.5,
            "axes.titlesize": 12.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 11.5,
            "axes.linewidth": 2.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "legend.fontsize": 9.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    s01 = json.loads((RES01 / "summary_dev.json").read_text(encoding="utf-8"))
    s02 = json.loads((RES02 / "summary_dev.json").read_text(encoding="utf-8"))
    tcurve01 = _load_csv(RES01 / "track_a_finite_sample_t_curve_dev.csv")
    swapped02 = _load_csv(RES02 / "track_a_swapped_markov_joint_256_dev.csv")

    fig, axes = plt.subplots(2, 2, figsize=(15.6, 10.6))
    (ax_a, ax_b), (ax_c, ax_d) = axes

    # Panel A: EXP-R26-01 Track A2 Curl Reconstruction MSE across T
    T_vals = [int(r["T_rounds"]) for r in tcurve01]
    c_b1 = [float(r["mse_curl_B1_TimeVarSym1b"]) for r in tcurve01]
    c_kb1 = [float(r["mse_curl_KB1_RandSign1b"]) for r in tcurve01]
    c_p1 = [float(r["mse_curl_P1_AsymStag1b"]) for r in tcurve01]
    c_b2 = [float(r["mse_curl_B2_Sym3Level"]) for r in tcurve01]

    ax_a.plot(T_vals, c_b1, marker="s", lw=2.5, color=PALETTE["red_strong"], label="B1 Time-Var Sym 1-Bit (Exact 0 Curl Rank)")
    ax_a.plot(T_vals, c_kb1, marker="^", lw=2.3, ls="--", color=PALETTE["neutral_dark"], label="KB1 Indep. Random-Sign 1-Bit")
    ax_a.plot(T_vals, c_p1, marker="o", lw=2.6, color=PALETTE["blue_main"], label="P1 Asymmetric Staggered 1-Bit")
    ax_a.plot(T_vals, c_b2, marker="D", lw=2.2, color=PALETTE["green"], label="B2 Sym 3-Level (K=3 Full Rank; 45-Perm Sched.)")
    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.set_xticks(T_vals)
    ax_a.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax_a.set_xlabel("Distributed Learning Rounds T (n = 6, 50% Curl)")
    ax_a.set_ylabel("Hodge Curl Operator MSE (log scale)")
    ax_a.set_title("(a) EXP-R26-01: Sym 1-Bit Curl Nullspace vs Finite-T Variance")
    ax_a.legend(loc="upper right", fontsize=8.8)

    # Panel B: EXP-R26-01 Track B Pretrained ALBERT Controlled Curl Sweep + Natural Audit Callout
    lam_vals = [0.0, 0.25, 0.50, 0.75, 1.00]
    lam_tags = ["lam000", "lam025", "lam050", "lam075", "lam100"]
    tb01 = s01["track_b_suite_summaries"]
    y_b1_sw = [100.0 * tb01[f"HelpSteer2_CurlSweep_{t}_albert_base_v2"]["means"]["acc_B1_TimeVarSym1b_deploy"] for t in lam_tags]
    y_kb1_sw = [100.0 * tb01[f"HelpSteer2_CurlSweep_{t}_albert_base_v2"]["means"]["acc_KB1_RandSign1b_deploy"] for t in lam_tags]
    y_p1_sw = [100.0 * tb01[f"HelpSteer2_CurlSweep_{t}_albert_base_v2"]["means"]["acc_P1_AsymStag1b_deploy"] for t in lam_tags]
    y_ub_sw = [100.0 * tb01[f"HelpSteer2_CurlSweep_{t}_albert_base_v2"]["means"]["acc_UB_FullPrecision"] for t in lam_tags]

    ax_b.plot(lam_vals, y_ub_sw, marker="D", lw=2.1, ls=":", color=PALETTE["green"], label="UB Full-Precision (No Comm Limit)")
    ax_b.plot(lam_vals, y_p1_sw, marker="o", lw=2.6, color=PALETTE["blue_main"], label="P1 Asymmetric Staggered (1b/term)")
    ax_b.plot(lam_vals, y_b1_sw, marker="s", lw=2.5, color=PALETTE["red_strong"], label="B1 Time-Var Symmetric (1b/term)")
    ax_b.plot(lam_vals, y_kb1_sw, marker="^", lw=2.2, ls="--", color=PALETTE["neutral_dark"], label="KB1 Random-Sign Sketch (1b/term)")

    callout_b = (
        "Natural Human Audits [Dev Exploratory]:\n"
        "- MT-Bench (4.5% curl): P1-B1 = +3.8pp\n"
        "  (100% pure Borda tie-break; 0.0pp curl)\n"
        "- Sushi3a (4.8% curl): P1-B1 = -12.5pp\n"
        "  (36-D curl var + left-winner bias; sym fix -8.5pp)\n"
        "- TinyRoBERTa lam=1: P1-B1 = -0.2pp (G7 fail)"
    )
    ax_b.text(
        0.02,
        0.79,
        callout_b,
        transform=ax_b.transAxes,
        va="top",
        ha="left",
        fontsize=8.4,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F7F7F7", "edgecolor": "#BFBFBF", "lw": 1.0},
    )
    ax_b.set_xlabel("Controlled Bilinear Curl Weight lambda_curl (HelpSteer2 ALBERT)")
    ax_b.set_ylabel("Deployment Pairwise Routing Accuracy (%)")
    ax_b.set_ylim(47.0, 96.5)
    ax_b.set_title("(b) EXP-R26-01: Controlled Curl Sweep vs Natural Transitivity [Dev]")
    ax_b.legend(loc="upper right", fontsize=8.7)

    # Panel C: EXP-R26-02 Track A1 Exact 4,096-Policy Swapped-Markov Joint Global Optimality (q* = 4/9)
    q_vals = [float(r["q_d1_float"]) for r in swapped02]
    e_jopt = [100.0 * float(r["global_joint_optimal_err"]) for r in swapped02]
    e_nostale = [100.0 * float(r["best_without_stale_d1_err"]) for r in swapped02]
    e_fr_ti = [100.0 * float(r["best_fresh_only_time_inv_err"]) for r in swapped02]
    e_uncomp = [
        100.0 * (float(r["q_d1_float"]) * float(r["uncompressed_fresh_d1_err"]) + (1.0 - float(r["q_d1_float"])) * 0.18)
        for r in swapped02
    ]

    ax_c.plot(q_vals, e_fr_ti, marker="s", lw=2.3, color=PALETTE["red_strong"], label="Best Fresh-Only Time-Inv 1-Bit")
    ax_c.plot(q_vals, e_nostale, marker="^", lw=2.3, ls="--", color=PALETTE["neutral_dark"], label="Best No-d1-Stale Periodic 1-Bit")
    ax_c.plot(q_vals, e_jopt, marker="o", lw=2.7, color=PALETTE["blue_main"], label="Global Joint-Optimal 1-Bit (d1 Stale, q<4/9)")
    ax_c.plot(q_vals, e_uncomp, marker="D", lw=2.0, ls=":", color=PALETTE["green"], label="UB Uncompressed 2-Bit Fresh")
    ax_c.axvline(4.0 / 9.0, color=PALETTE["teal"], ls="-.", lw=1.9, label="Exact Phase Boundary q* = 4/9")
    ax_c.set_xlabel("Short-Horizon Query Probability q = P(d_t = 1)")
    ax_c.set_ylabel("Exact Mixed Prediction Error (%)")
    ax_c.set_ylim(10.0, 36.0)
    ax_c.set_title("(c) EXP-R26-02: Exact 4,096-System Optimality of d1 Stale Selection")
    ax_c.legend(loc="upper left", fontsize=8.9)

    # Panel D: EXP-R26-02 Track B Real Dynamical AoI Reversal Without vs With Free 0-Bit Receiver Wall-Clock (KB0)
    suites = ["MultivariateGait_760", "SML2010_274", "AirQuality_360", "WallRobot_194"]
    labels = [
        "Gait #760*\n(Auto. Oscill.)",
        "SML2010 #274\n(Diurnal IoT)",
        "AirQual #360**\n(Diurnal Drift)",
        "WallRobot #194\n(Overdamped)",
    ]
    tb02 = s02["track_b_suite_summaries"]
    rev_noclock = [float(tb02[k]["noclock_1bit_reversal_d1_pp"]) for k in suites]
    rev_withclock = [float(tb02[k]["withclock_1bit_reversal_d1_pp"]) for k in suites]

    x = np.arange(len(suites))
    w = 0.34
    bars1 = ax_d.bar(
        x - w / 2,
        rev_noclock,
        width=w,
        color=PALETTE["blue_sec"],
        edgecolor="black",
        lw=1.5,
        label="No Receiver Wall-Clock (Raw 1-Bit Packet)",
    )
    bars2 = ax_d.bar(
        x + w / 2,
        rev_withclock,
        width=w,
        color=PALETTE["red_strong"],
        edgecolor="black",
        lw=1.5,
        hatch="//",
        label="With Free 0-Bit Receiver Wall-Clock (KB0)",
    )
    ax_d.axhline(0.0, color="#272727", lw=1.5)
    for b in list(bars1) + list(bars2):
        hv = float(b.get_height())
        va = "bottom" if hv >= 0.0 else "top"
        y_off = hv + (0.9 if hv >= 0.0 else -1.2)
        ax_d.text(b.get_x() + b.get_width() / 2.0, y_off, f"{hv:+.1f}", ha="center", va=va, fontsize=9.3, fontweight="bold")

    note_d = (
        "*Gait: UB +3.0pp (DiD +30.5pp; norm. 101-pt cycle; 3 val subj)\n"
        "**AirQual: G2 seasonal drift (M_mix=0.073b < 0.20b)"
    )
    ax_d.text(
        0.98,
        0.64,
        note_d,
        transform=ax_d.transAxes,
        va="top",
        ha="right",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#F7F7F7", "edgecolor": "#BFBFBF", "lw": 1.0},
    )
    ax_d.set_xticks(x)
    ax_d.set_xticklabels(labels)
    ax_d.set_ylabel("1-Bit Stale - Fresh Accuracy at d1 (pp)")
    ax_d.set_ylim(min(rev_withclock) - 6.5, max(rev_noclock) + 7.5)
    ax_d.set_title("(d) EXP-R26-02: Compression AoI Reversal vs 0-Bit Clock [Dev]")
    ax_d.legend(loc="upper right", fontsize=9.0)

    fig.tight_layout(pad=1.8)
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("R26_DIAGNOSTIC_FIGURE_RENDERED_OK")


if __name__ == "__main__":
    main()
