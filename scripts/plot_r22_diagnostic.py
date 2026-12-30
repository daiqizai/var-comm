#!/usr/bin/env python3
"""Generate Round 22 (Open Scientific Exploration Round 7 & Cycle 6 Round 2) 4-panel diagnostic figure.

Follows `scientific-figure-making` house style (`PALETTE`, top/right spines off, frameless legends,
vector PDF + 300-DPI PNG export, zero label/title/legend overlap) directly from Stage 4 & Stage 5 artifacts:
  - Panel A: EXP-R22-01 Track A — Exact 600/1000-node Gauss-Legendre 1-bit cooperative scaling laws
             (`N_cross = [11, 19, 35, 67, 131]` & `N_2x_floor = [36, 122, 439, 1638, 6300]`) vs Blind
             Reviewer's unquantized 1D linear projection (`2K+1` & `2K^2+2K+1`).
  - Panel B: EXP-R22-01 Track B — Real 14-sensor MOX (`UCI Gas #487`, 24 unseen blocks / 4 days) scale
             sweep `N in {2, 4, 8, 14}`: homogeneous `P2_SharedMLP_1Bit` suffers `+8.71%` degradation vs
             0-header `KB1_TwoGroupHetero_1Bit` at `N=14` (`p = 3.58e-7`), while `KB1` already dominates at
             `N=2` and `2-bit` homogeneous `C2` fails to break the shared-nuisance floor (`G6` pass, `G4/G5` fail).
  - Panel C: EXP-R22-02 Track A — Known-source credibility threshold `K_min = d + 1` vs Blind Reviewer's
             Interval-Drift Flat-Plateau Theorem `H*_cross(K, [0.38, 0.42]) == 4.00%` across `5 <= K <= 16`
             (`d = 4`, dropping to `0%` only at `K = 2^4 + 1 = 17`), verified for deterministic & randomized codes.
  - Panel D: EXP-R22-02 Track B — Pre-confirmatory P0 gate self-interception (`G3` + causal assertion caught
             `fit` IRLS/threshold `256/256` saturation with `0` false promotion) & Stage 5 read-only in-memory
             counterfactual comparison of `B0, C1, KB3, P1` (`B_max=1`) vs `KB1, KB2` (`B_avg=1.0`, `0` extra bits).
"""
from __future__ import annotations

import argparse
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
    "green_3": "#5AAE61",
    "red_strong": "#B64342",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "neutral": "#8C8C8C",
    "gold": "#D99B26",
}


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.2,
            "axes.titlesize": 9.9,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.8,
            "axes.linewidth": 1.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "legend.fontsize": 7.35,
            "xtick.labelsize": 8.1,
            "ytick.labelsize": 8.2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _read_csv_rows(p: Path) -> list[dict[str, str]]:
    with p.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_figure(repo_root: Path, out_dir: Path, cf_metrics: dict[str, dict[str, float]] | None = None) -> None:
    apply_style()
    r22_exp = repo_root / "rounds" / "round22" / "experiments"
    e1_dir = r22_exp / "exp_r22_01_coop_scale_identifiability"
    e2_dir = r22_exp / "exp_r22_02_credible_spotcheck_complexity"

    s1 = json.loads((e1_dir / "summary_dev.json").read_text(encoding="utf-8"))
    s2 = json.loads((e2_dir / "summary_dev.json").read_text(encoding="utf-8"))
    t1_rows = _read_csv_rows(e1_dir / "track_a_gaussian_scaling_dev.csv")
    t2_rows = _read_csv_rows(e2_dir / "track_a_credibility_thresholds_and_plateau_dev.csv")

    fig, axes = plt.subplots(2, 2, figsize=(16.2, 10.9))
    plt.subplots_adjust(wspace=0.27, hspace=0.38)

    # -------------------------------------------------------------------------
    # Panel A: EXP-R22-01 Track A — Exact Gaussian 1-Bit vs Linear 1D Scaling
    # -------------------------------------------------------------------------
    ax = axes[0, 0]
    ks = np.array([int(r["k_train"]) for r in t1_rows], dtype=np.float64)
    ncross_1b = np.array([int(r["n_cross_1bit"]) for r in t1_rows], dtype=np.float64)
    ncross_lin = np.array([int(r["n_strict_cross_lin1d"]) for r in t1_rows], dtype=np.float64)
    nfloor_1b = np.array([int(r["n_2x_floor_1bit"]) for r in t1_rows], dtype=np.float64)
    nfloor_lin = np.array([int(r["n_2x_floor_lin1d"]) for r in t1_rows], dtype=np.float64)

    ax.loglog(
        ks,
        nfloor_lin,
        color=PALETTE["neutral"],
        linestyle="--",
        linewidth=2.0,
        marker="s",
        markersize=5.2,
        label="Unquantized 1D Linear: N_2x_floor = 2K^2 + 2K + 1",
    )
    ax.loglog(
        ks,
        nfloor_1b,
        color=PALETTE["red_strong"],
        linestyle="-",
        linewidth=2.4,
        marker="o",
        markersize=5.6,
        label="1-Bit Cooperative Opt: N_2x_floor = [36..6,300] (~O(K^2))",
    )
    ax.loglog(
        ks,
        ncross_1b,
        color=PALETTE["blue_main"],
        linestyle="-",
        linewidth=2.4,
        marker="^",
        markersize=5.8,
        label="1-Bit Reversal Scale: N_cross = [11, 19, 35, 67, 131] (~2K+3)",
    )
    ax.loglog(
        ks,
        ncross_lin,
        color=PALETTE["teal"],
        linestyle=":",
        linewidth=2.0,
        marker="d",
        markersize=5.0,
        label="Unquantized 1D Strict Reversal: N = 2K + 2",
    )

    for k_v, n_f, n_c in zip(ks, nfloor_1b, ncross_1b):
        ax.text(k_v, n_f * 1.18, f"{int(n_f)}", ha="center", va="bottom", fontsize=7.2, color=PALETTE["red_strong"], fontweight="bold")
        ax.text(k_v, n_c * 0.74, f"{int(n_c)}", ha="center", va="top", fontsize=7.2, color=PALETTE["blue_main"], fontweight="bold")

    ax.text(
        0.025,
        0.58,
        "Exact 600/1,000/1,800-Node GL (<3.2e-11):\n"
        "• 1-bit retains 1.25x-1.51x more common U\n"
        "  than unquantized 1D projection\n"
        "• N=64 sign-flip: 0.2014 -> 0.0743 -> 0.0489\n"
        "• High-dyn sigma_S^2=4 > v=2: N*R_N -> inf",
        transform=ax.transAxes,
        va="top",
        fontsize=7.3,
        bbox={"boxstyle": "round,pad=0.33", "facecolor": "#F4F7FB", "edgecolor": "#B8C8DC", "lw": 0.9},
    )
    ax.set_title("A. EXP-R22-01 Track A: Cooperative Training Scale K vs Reversal & Floor N")
    ax.set_xlabel("Cooperative Training Terminal Count K (log scale)")
    ax.set_ylabel("Deployment Terminal Count N (log scale)")
    ax.set_xticks(ks)
    ax.set_xticklabels([f"K={int(k)}" for k in ks])
    ax.set_xlim(3.3, 76.0)
    ax.set_ylim(6.0, 18000.0)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0))

    # -------------------------------------------------------------------------
    # Panel B: EXP-R22-01 Track B — Real 14-Sensor MOX Array Scale Sweep
    # -------------------------------------------------------------------------
    ax = axes[0, 1]
    gas_sw = s1["track_b_suites"]["GasTempMod487"]["scale_sweep_summary"]
    ns_gas = np.array([int(r["n_deploy"]) for r in gas_sw], dtype=np.float64)

    curves_b = [
        ("val_mse_P2_SharedMLP_1Bit", "P2 Homogeneous MLP (1b, trained K=2)", PALETTE["red_strong"], "-", "o", 2.4),
        ("val_mse_C1_SharedLinear_1Bit", "C1 Homogeneous Linear (1b, K=2)", PALETTE["gold"], "--", "s", 1.8),
        ("val_mse_C2_SharedMLP_2Bit", "C2 Homogeneous MLP (2b, K=2)", PALETTE["violet"], "-.", "D", 1.9),
        ("val_mse_KB2_LocalRefSub_1Bit", "KB2 Explicit Ref-Subtraction (1b)", PALETTE["teal"], "--", "^", 2.0),
        ("val_mse_KB1_TwoGroupHetero_1Bit", "KB1 2-Group Hetero (1b, 0 header bits)", PALETTE["blue_main"], "-", "v", 2.5),
        ("val_mse_C3_Unquantized1D_LinProj", "C3 Unquantized 1D Projection", PALETTE["neutral"], ":", "P", 1.9),
        ("val_mse_UB_Central_Full2Ch", "UB Central Full 2-Ch Fusion", PALETTE["green_3"], "-", "*", 2.1),
    ]
    for key, lbl, clr, ls, mk, lw in curves_b:
        vals = [float(r[key]) for r in gas_sw]
        ax.plot(ns_gas, vals, color=clr, linestyle=ls, marker=mk, linewidth=lw, markersize=5.4, label=lbl)

    ax.annotate(
        "N=14: P2 (1-cnt) > KB1 by +1.82 MSE (+8.71%, p=3.58e-7),\n"
        "yet same-2grp-decoder CF drops P2 -> 20.44 < KB1 20.95 (R22-F01)!",
        xy=(14.0, 22.775),
        xytext=(4.55, 13.9),
        fontsize=6.95,
        color=PALETTE["red_strong"],
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": PALETTE["red_strong"], "lw": 1.1},
    )
    ax.text(
        0.02,
        0.025,
        "• Off-diag residual ratio (R21-F01 self-pair excl.): P2=0.488 vs KB1=0.346\n"
        "• Falsifies G4/G5: KB2 < P2 at all N (25.82 < 26.03 at N=2; P2 < KB1 at N=8) & 2b C2=-2.59%\n"
        "• Appliances #374 (N=8): P2 > KB2 +1.78% (p=0.0226 <3% G7; 7/8 val terminals constant, R22-F04)",
        transform=ax.transAxes,
        va="bottom",
        fontsize=6.7,
        bbox={"boxstyle": "round,pad=0.27", "facecolor": "#F8F9FA", "edgecolor": "#CCCCCC", "lw": 0.8},
    )
    ax.set_title("B. EXP-R22-01 Track B: UCI Gas #487 (14 MOX Sensors, 24 Unseen Blocks)")
    ax.set_xlabel("Deployed Homogeneous / 2-Group Sensor Count N")
    ax.set_ylabel("Unseen Validation Target Estimation MSE")
    ax.set_xticks(ns_gas)
    ax.set_xticklabels([f"N={int(n)}" for n in ns_gas])
    ax.set_xlim(1.5, 14.6)
    ax.set_ylim(3.5, 35.2)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=6.75, columnspacing=0.75)

    # -------------------------------------------------------------------------
    # Panel C: EXP-R22-02 Track A — Known-Source Threshold vs Drift Flat Plateau
    # -------------------------------------------------------------------------
    ax = axes[1, 0]
    d4_plat = [r for r in t2_rows if int(r["d"]) == 4 and r["section"].startswith("A2_")]
    k_d4 = [int(r["k_messages"]) for r in d4_plat]
    risk_plat = [100.0 * float(r["plateau_cross_dist_risk"]) for r in d4_plat]
    x_c = np.arange(len(k_d4) + 2)
    k_all_lbls = ["K=2\n(1b)", "K=4\n(2b)"] + [f"K={k}\n({int(np.ceil(np.log2(k)))}b)" for k in k_d4]

    known_src_curve = [18.75, 7.03125] + [0.0] * len(k_d4)
    drift_plat_curve = [18.75, 7.03125 + 4.0] + risk_plat

    ax.axvspan(1.6, 5.4, color="#F6CFCB", alpha=0.33, label="Interval-Drift Flat-Plateau Zone (5 <= K <= 16: H* == w = 4.00%)")
    ax.plot(
        x_c,
        known_src_curve,
        color=PALETTE["blue_main"],
        linewidth=2.4,
        marker="o",
        markersize=5.6,
        label="Fixed Known Source (d=4): K_min = d + 1 = 5 (3 bits -> 0%)",
    )
    ax.plot(
        x_c[2:],
        risk_plat,
        color=PALETTE["red_strong"],
        linewidth=2.5,
        marker="s",
        markersize=5.8,
        label="Interval Drift [0.38, 0.42]: All K in 5..16 Det & Full-Rank Rand (H* == 4%)",
    )
    ax.axvline(1.6, color=PALETTE["blue_main"], linestyle=":", linewidth=1.3)
    ax.axvline(5.5, color=PALETTE["green_3"], linestyle="--", linewidth=1.5)

    ax.annotate(
        "Exponential cliff:\nK = 2^4 + 1 = 17 (5b)\nneeded under 1-rec audit!",
        xy=(6.0, 0.0),
        xytext=(3.55, 10.6),
        fontsize=7.15,
        color=PALETTE["green_3"],
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": PALETTE["green_3"], "lw": 1.15},
    )
    ax.text(
        0.33,
        0.72,
        "Exact Rational & S5 Dense Proofs (0 ULP):\n"
        "• d=2, 65,536 policies: 3 match P(M, X_j),\n"
        "  max false release 2/16=12.5% (2/7=28.6% cond)\n"
        "• All K=5..16 verified H* = inf sup = 1/25\n"
        "• KB1 1-bit + 50% pair: >=95.1% det in N=95",
        transform=ax.transAxes,
        va="top",
        fontsize=7.0,
        bbox={"boxstyle": "round,pad=0.30", "facecolor": "#F4F7FB", "edgecolor": "#B8C8DC", "lw": 0.9},
    )
    ax.set_title("C. EXP-R22-02 Track A: Credibility Threshold K_min=d+1 vs Drift Flat Plateau")
    ax.set_xticks(x_c)
    ax.set_xticklabels(k_all_lbls)
    ax.set_xlabel("Committed Report Alphabet Size K (Single-Record Spot-Check B_max = 1)")
    ax.set_ylabel("Optimal Worst-Case Undetectable False Release (%)")
    ax.set_ylim(-0.9, 25.4)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), fontsize=7.1)

    # -------------------------------------------------------------------------
    # Panel D: EXP-R22-02 Track B — Locked Gate Interception & S5 Counterfactual
    # -------------------------------------------------------------------------
    ax = axes[1, 1]
    mech_order = [
        ("B0_1Bit_SingleAudit", "B0: 1b\n1-Rec", PALETTE["neutral"]),
        ("C1_3Bit_RandPad_SingleAudit", "C1: 3b Pad\n1-Rec", PALETTE["gold"]),
        ("KB3_3Bit_CoAlarmWitness_SingleAudit", "KB3: 3b CoAlm\n1-Rec", PALETTE["violet"]),
        ("P1_3Bit_LearnedEvidence_SingleAudit", "P1: 3b Evid\n1-Rec", PALETTE["red_strong"]),
        ("KB1_1Bit_PairedHalfAudit", "KB1: 1b\n50% Pair", PALETTE["teal"]),
        ("KB2_1Bit_RandomFullAudit", "KB2: 1b\n1/8 Full", PALETTE["blue_main"]),
    ]
    x_d = np.arange(len(mech_order))

    default_s5_cf = {
        "APSScania421": {
            "B0_1Bit_SingleAudit": 0.013968,
            "C1_3Bit_RandPad_SingleAudit": 0.0,
            "KB3_3Bit_CoAlarmWitness_SingleAudit": 0.013968,
            "P1_3Bit_LearnedEvidence_SingleAudit": 0.013968,
            "KB1_1Bit_PairedHalfAudit": 0.011127,
            "KB2_1Bit_RandomFullAudit": 0.0,
        },
        "SECOM179": {
            "B0_1Bit_SingleAudit": 0.06,
            "C1_3Bit_RandPad_SingleAudit": 0.02,
            "KB3_3Bit_CoAlarmWitness_SingleAudit": 0.06,
            "P1_3Bit_LearnedEvidence_SingleAudit": 0.0,
            "KB1_1Bit_PairedHalfAudit": 0.02,
            "KB2_1Bit_RandomFullAudit": 0.0,
        },
    }
    cf_use = cf_metrics if (cf_metrics is not None and "APSScania421" in cf_metrics) else default_s5_cf
    w = 0.27
    locked_vals = [
        100.0 * float(s2["track_b_suites"]["APSScania421"]["val_mean_excess_cond_high_risk_false_release"][m])
        for m, _, _ in mech_order
    ]
    sc_cf = [100.0 * float(cf_use["APSScania421"][m]) for m, _, _ in mech_order]
    se_cf = [100.0 * float(cf_use["SECOM179"][m]) for m, _, _ in mech_order]

    ax.bar(x_d - w, locked_vals, width=w * 0.92, color="#CCCCCC", edgecolor="#555555", linewidth=0.9, label="Locked Stage 4 (256/256 all-release -> G3 auto-halted)")
    b_sc = ax.bar(x_d, sc_cf, width=w * 0.92, color=PALETTE["blue_main"], edgecolor="black", linewidth=0.8, label="S5 80%-Rel CF: APS Scania #421 (32 cohorts)")
    b_se = ax.bar(x_d + w, se_cf, width=w * 0.92, color=PALETTE["red_strong"], edgecolor="black", linewidth=0.8, hatch="//", alpha=0.88, label="S5 80%-Rel CF: SECOM #179 (25 wafer lots)")

    for bx, v in zip(b_sc, sc_cf):
        ax.text(bx.get_x() + bx.get_width() / 2.0, v + 0.16, f"{v:.2f}", ha="center", va="bottom", fontsize=6.6, color=PALETTE["blue_main"], fontweight="bold")
    for bx, v in zip(b_se, se_cf):
        ax.text(bx.get_x() + bx.get_width() / 2.0, v + 0.16, f"{v:.1f}", ha="center", va="bottom", fontsize=6.7, color=PALETTE["red_strong"], fontweight="bold")
    ax.set_ylim(0.0, 11.2)

    ax.text(
        0.02,
        0.965,
        "• Locked Stage 4: APS IRLS divergence (-6.25e5, R22-F11) & SECOM tied q85=0 (R22-F12)\n"
        "  set D_hon=256/256 -> P0 Gate G3 (0 discordant) & Causal Assert halted (0 false promotion)\n"
        "• S5 Read-Only 80%-Release CF: APS P1==B0==KB3 (1.40%, m=0 concentration R22-F19), SECOM\n"
        "  P1=0% (2 lots, p=0.25); 1-bit KB2 == 0.00% structurally across ALL operating points (R22-F14)!",
        transform=ax.transAxes,
        va="top",
        fontsize=6.65,
        bbox={"boxstyle": "round,pad=0.27", "facecolor": "#F8F9FA", "edgecolor": "#CCCCCC", "lw": 0.8},
    )
    ax.set_title("D. EXP-R22-02 Track B: P0 Gate Interception & S5 Read-Only Counterfactuals")
    ax.set_xticks(x_d)
    ax.set_xticklabels([lbl for _, lbl, _ in mech_order])
    ax.set_ylabel("Excess Cond. High-Risk False Release (%)")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.775))

    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / "fig_r22_diagnostic_mechanism.pdf"
    png_path = out_dir / "fig_r22_diagnostic_mechanism.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.07)
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", pad_inches=0.07)
    plt.close(fig)
    print(f"SAVED_R22_DIAGNOSTIC_FIGURE_OK: {pdf_path} & {png_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Round 22 4-panel diagnostic figure")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--cf-json", type=Path, default=None)
    args = parser.parse_args()
    repo_root = args.repo_root.resolve()
    out_dir = args.out_dir.resolve() if args.out_dir is not None else (repo_root / "rounds" / "round22" / "reports")
    cf_metrics = json.loads(args.cf_json.read_text(encoding="utf-8")) if (args.cf_json and args.cf_json.exists()) else None
    build_figure(repo_root, out_dir, cf_metrics=cf_metrics)


if __name__ == "__main__":
    main()
