#!/usr/bin/env python3
"""Generate Round 20 (Open Scientific Exploration Round 5 & Cycle 5 Finale) 4-panel diagnostic figure.

Follows `scientific-figure-making` house style (`PALETTE`, top/right spines off, frameless legends,
vector PDF + 300-DPI PNG export, zero label/title/legend overlap) directly from Stage 4 artifacts:
  - Panel A: EXP-R20-01 Track A — Log-traceability variance law on bit-identical 2-bit messages over
             Blind Reviewer's non-degenerate repaired family `(R_0', F_1')` (Full V=q(1-q) vs Coarse V=q^2
             vs Mean-Only V=0 exact KL==0 floor) + Bipartite Cycle-Space DOFs `k^2 - 3k + 1`.
  - Panel B: EXP-R20-01 Track B — Real RCT proximal causal ATE error across `Hillstrom` (N=32 cohorts,
             16,000 val customers) & `ACTG 175` (N=20 cohorts, 800 val patients), showing B0 collapse,
             same-bits log hierarchy (`Full < Coarse < Mean-Only`), and zero-header `KB1` 85% recovery.
  - Panel C: EXP-R20-02 Track A — Exact 4,096-tree progressive gap `G(theta, 1/2)` & Blind Reviewer's
             HiGHS LP stochastic-degradation residual across `theta in [0, 1]` under identical single-stage R(D).
  - Panel D: EXP-R20-02 Track B — Prospective calibration conditional entropy `H_cal(A* | B)` vs unseen `val`
             structural progressive gap `G_struct` across 12 human (`CIFAR-10H` dual-ballot) & 5-DNN
             (`ImageNet-16H`) suites (Spearman rho = +0.580, p = 0.048; `KB2` matches `P2` on human votes).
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
            "font.size": 9.4,
            "axes.titlesize": 10.1,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.0,
            "axes.linewidth": 1.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "legend.fontsize": 7.3,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.4,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _read_csv_rows(p: Path) -> list[dict[str, str]]:
    with p.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_figure(repo_root: Path, out_dir: Path) -> None:
    apply_style()
    r20_exp = repo_root / "rounds" / "round20" / "experiments"
    e1_dir = r20_exp / "exp_r20_01_prediction_pairing_causal_unidentifiability"
    e2_dir = r20_exp / "exp_r20_02_matched_rd_successive_refinement_gap"

    s1 = json.loads((e1_dir / "summary_dev.json").read_text(encoding="utf-8"))
    s2 = json.loads((e2_dir / "summary_dev.json").read_text(encoding="utf-8"))
    log_sim_rows = _read_csv_rows(e1_dir / "track_a_log_variance_scaling_dev.csv")
    enum_rows = _read_csv_rows(e2_dir / "track_a_4096_tree_and_shannon_curve_dev.csv")
    lp_rows = _read_csv_rows(e2_dir / "track_a_interior_degradation_lp_theorem_dev.csv")
    suite12_rows = _read_csv_rows(e2_dir / "twelve_suite_progressive_decomposition_dev.csv")

    fig, axes = plt.subplots(2, 2, figsize=(15.8, 10.6))
    plt.subplots_adjust(wspace=0.31, hspace=0.39)

    # -------------------------------------------------------------------------
    # Panel A: EXP-R20-01 Track A Bit-Identical Log-Traceability Variance Law
    # -------------------------------------------------------------------------
    ax = axes[0, 0]
    q20 = [r for r in log_sim_rows if abs(float(r["q_float"]) - 0.20) < 1e-6]
    q10 = [r for r in log_sim_rows if abs(float(r["q_float"]) - 0.10) < 1e-6]
    ns = [int(r["n_slots"]) for r in q20]
    x_pos = np.arange(len(ns))

    ax.plot(
        x_pos,
        [100.0 * float(r["sign_err_mean_only_log"]) for r in q20],
        marker="s",
        linewidth=2.3,
        linestyle="--",
        color=PALETTE["red_strong"],
        label="Mean-Only Log (V=0, exact KL=0: 50% floor)",
    )
    ax.plot(
        x_pos,
        [100.0 * float(r["sign_err_coarse_log"]) for r in q10],
        marker="^",
        linewidth=2.0,
        linestyle=":",
        color=PALETTE["gold"],
        label="Coarse 2-Group Log (q=0.10, V=q^2=0.01)",
    )
    ax.plot(
        x_pos,
        [100.0 * float(r["sign_err_coarse_log"]) for r in q20],
        marker="D",
        linewidth=2.0,
        linestyle="-.",
        color=PALETTE["violet"],
        label="Coarse 2-Group Log (q=0.20, V=q^2=0.04)",
    )
    ax.plot(
        x_pos,
        [100.0 * float(r["sign_err_full_log"]) for r in q10],
        marker="o",
        linewidth=2.1,
        color=PALETTE["teal"],
        label="Full Per-Slot Log (q=0.10, V=q(1-q)=0.09)",
    )
    ax.plot(
        x_pos,
        [100.0 * float(r["sign_err_full_log"]) for r in q20],
        marker="o",
        linewidth=2.5,
        color=PALETTE["blue_main"],
        label="Full Per-Slot Log (q=0.20, V=q(1-q)=0.16)",
    )

    ax.annotate(
        "Same transmitted 2-bit payloads:\nMean-only log stays at 50% coin-flip\n(cycle DOFs k^2-3k+1 = 1, 5, 41, 209)",
        xy=(0.65, 50.0),
        xytext=(0.02, 58.5),
        fontsize=7.3,
        fontweight="bold",
        color=PALETTE["red_strong"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["red_strong"], "lw": 1.15},
    )
    ax.annotate(
        "Full log decays ~ exp(-C * n * q(1-q))",
        xy=(2.0, 100.0 * float(q20[2]["sign_err_full_log"])),
        xytext=(1.06, 20.5),
        fontsize=7.4,
        fontweight="bold",
        color=PALETTE["blue_main"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["blue_main"], "lw": 1.15, "connectionstyle": "arc3,rad=-0.12"},
    )

    ax.set_title("A. EXP-R20-01 Track A: Bit-Identical Log Variance Law")
    ax.set_xlabel("Number of 2-Bit Distributed Observation Slots n (Repaired Family)")
    ax.set_ylabel("Causal Sign Error Rate (%)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["4,000", "16,000", "64,000"])
    ax.set_ylim(-1.0, 76.5)
    ax.legend(loc="upper right", fontsize=6.8)

    # -------------------------------------------------------------------------
    # Panel B: EXP-R20-01 Track B Real RCT Proximal Causal Error (Hillstrom & ACTG175)
    # -------------------------------------------------------------------------
    ax = axes[0, 1]
    h_m = s1["track_b2_hillstrom_64k_rct"]["val_cohort_mean_summary"]
    a_m = s1["track_b1_actg175_clinical_rct"]["val_cohort_mean_summary"]

    proto_Order = [
        ("mean_err_b0_predopt", "B0 PredOpt\n(2b, 0 hdr)"),
        ("mean_err_c1_mean_log", "C1 SameBits\nMeanLog (V=0)"),
        ("mean_err_c2_coarse_log", "C2 SameBits\nCoarse (V=q^2)"),
        ("mean_err_kb1_det_sparse", "KB1 Periodic\n(2b, 0 hdr)"),
        ("mean_err_p1_full_log", "P1 DynCross\nFullLog"),
        ("mean_err_ub_3x3", "UB Full 3x3\n(3.17b)"),
    ]
    cats_b = [lbl for _, lbl in proto_Order]
    h_vals = [100.0 * float(h_m[k]) for k, _ in proto_Order]
    a_vals = [100.0 * float(a_m[k]) for k, _ in proto_Order]

    x_b = np.arange(len(cats_b))
    w_b = 0.36
    bars_h = ax.bar(
        x_b - w_b / 2,
        h_vals,
        width=w_b,
        color=PALETTE["blue_main"],
        label="Hillstrom 64k RCT (N=32 cohorts, 16k val)",
    )
    bars_a = ax.bar(
        x_b + w_b / 2,
        a_vals,
        width=w_b,
        color=PALETTE["teal"],
        alpha=0.85,
        label="ACTG 175 HIV RCT (N=20 cohorts, 800 val)",
    )

    for rect in bars_h:
        v = float(rect.get_height())
        ax.text(
            rect.get_x() + rect.get_width() / 2.0,
            v + 0.14,
            f"{v:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.1,
            color=PALETTE["blue_main"],
            fontweight="bold",
        )
    for rect in bars_a:
        v = float(rect.get_height())
        ax.text(
            rect.get_x() + rect.get_width() / 2.0,
            v + 0.14,
            f"{v:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.0,
            color="#1F5F66",
        )

    ax.annotate(
        "Hillstrom (N=32): P1 cuts ATE error\n5.98->2.57 pp (p=6.9e-5 vs B0,\np=8.0e-5 vs C1); KB1 (0-hdr) hits 3.07 pp!",
        xy=(4.0 - w_b / 2, h_vals[4] + 0.45),
        xytext=(2.32, 5.85),
        fontsize=7.25,
        fontweight="bold",
        color=PALETTE["blue_main"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["blue_main"], "lw": 1.15, "connectionstyle": "arc3,rad=-0.12"},
    )
    ax.annotate(
        "ACTG fit=539 noise picks\noff-diag [0,2,1] (no collapse)",
        xy=(0.0 + w_b / 2, a_vals[0] + 0.42),
        xytext=(0.05, 6.65),
        fontsize=7.1,
        fontweight="bold",
        color="#1F5F66",
        arrowprops={"arrowstyle": "->", "color": "#1F5F66", "lw": 1.1, "connectionstyle": "arc3,rad=0.14"},
    )

    ax.set_title("B. EXP-R20-01 Track B: Dual-RCT Proximal ATE Error")
    ax.set_xlabel("2-Bit Distributed Query Pairing & Protocol-Log Granularity")
    ax.set_ylabel("Mean Absolute ATE Error |tau_hat - tau| (pp; Lower Better)")
    ax.set_xticks(x_b)
    ax.set_xticklabels(cats_b, fontsize=7.5)
    ax.set_ylim(0.0, 8.25)
    ax.legend(loc="upper right", fontsize=7.1)

    # -------------------------------------------------------------------------
    # Panel C: EXP-R20-02 Track A 4,096-Tree Gap & Interior LP Theorem
    # -------------------------------------------------------------------------
    ax = axes[1, 0]
    lam05 = [r for r in enum_rows if abs(float(r["lambda_stop"]) - 0.50) < 1e-6]
    ths = [float(r["theta"]) for r in lam05]
    gap_pp = [float(r["gap_enumerated_pp"]) for r in lam05]
    dr_bits_scaled = [100.0 * float(r["shannon_delta_r_bits"]) for r in lam05]

    lp_pair1 = [r for r in lp_rows if abs(float(r["t1_coarse"]) - 1.5) < 1e-6 and abs(float(r["t2_fine"]) - 4.0) < 1e-6]
    lp_pair2 = [r for r in lp_rows if abs(float(r["t1_coarse"]) - 2.0) < 1e-6 and abs(float(r["t2_fine"]) - 6.0) < 1e-6]

    ax.plot(
        ths,
        gap_pp,
        marker="o",
        markersize=4.5,
        linewidth=2.4,
        color=PALETTE["blue_main"],
        label="Exact 4,096-tree gap G(theta, 1/2) (pp)",
    )
    ax.plot(
        ths,
        dr_bits_scaled,
        linestyle="--",
        linewidth=2.0,
        color=PALETTE["violet"],
        label="100 x Shannon rate overhead Delta R(theta)",
    )
    ax.plot(
        [float(r["theta"]) for r in lp_pair1],
        [20.0 * float(r["min_l1_degradation_residual"]) for r in lp_pair1],
        marker="s",
        linewidth=1.9,
        color=PALETTE["red_strong"],
        label="20 x LP degradation residual (t1=1.5, t2=4.0)",
    )
    ax.plot(
        [float(r["theta"]) for r in lp_pair2],
        [20.0 * float(r["min_l1_degradation_residual"]) for r in lp_pair2],
        marker="^",
        linestyle=":",
        linewidth=1.8,
        color=PALETTE["gold"],
        label="20 x LP degradation residual (t1=2.0, t2=6.0)",
    )

    ax.annotate(
        "Identical single-stage A_K* & R(D)!\nPeak 1b->2b loss = 1/24 = 4.17 pp;\nLP residual > 0 for ALL 0 < theta < 1",
        xy=(0.50, 100.0 / 24.0),
        xytext=(0.01, 6.25),
        fontsize=7.25,
        fontweight="bold",
        color=PALETTE["blue_main"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["blue_main"], "lw": 1.15, "connectionstyle": "arc3,rad=-0.12"},
    )

    ax.set_title("C. EXP-R20-02 Track A: Matched R(D) Non-Refinability")
    ax.set_xlabel("Runner-Up Crossing Parameter theta (Boundary {0, 1} Exactly Refinable)")
    ax.set_ylabel("Progressive Penalty (pp) / Scaled Residual")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.25, 8.45)
    ax.legend(loc="upper right", fontsize=6.85)

    # -------------------------------------------------------------------------
    # Panel D: EXP-R20-02 Track B 12-Suite Human & 5-DNN Decomposition
    # -------------------------------------------------------------------------
    ax = axes[1, 1]
    ax.axhline(0.0, color=PALETTE["neutral"], linestyle=":", linewidth=1.0)
    ax.axhline(0.50, color=PALETTE["red_strong"], linestyle="--", linewidth=1.1, label="Pre-registered G_struct SESOI (0.50 pp)")

    xs_all, ys_all = [], []
    for rw in suite12_rows:
        sid = rw["suite_id"]
        xv = float(rw["cal_cond_entropy_A_given_B_bits"])
        yv = float(rw["g_struct_pp"])
        xs_all.append(xv)
        ys_all.append(yv)
        if sid.startswith("cifar10h_"):
            ax.scatter(
                [xv],
                [yv],
                s=92,
                marker="*",
                color=PALETTE["green_3"],
                edgecolor="#1B4D20",
                linewidth=1.1,
                zorder=6,
            )
        elif "animal4" in sid:
            ax.scatter([xv], [yv], s=54, marker="o", color=PALETTE["blue_main"], alpha=0.9, zorder=5)
        else:
            ax.scatter([xv], [yv], s=54, marker="D", color=PALETTE["teal"], alpha=0.9, zorder=5)

    # Dummy scatter handles for clean legend
    ax.scatter([], [], s=92, marker="*", color=PALETTE["green_3"], edgecolor="#1B4D20", label="CIFAR-10H Human Dual-Ballot (N=1,200x2)")
    ax.scatter([], [], s=54, marker="o", color=PALETTE["blue_main"], label="ImageNet-16H 5-DNN animal4 (N=90 base)")
    ax.scatter([], [], s=54, marker="D", color=PALETTE["teal"], label="ImageNet-16H 5-DNN vehicle4 (N=90 base)")

    # Least-squares guide line for visual clarity alongside Spearman rho
    coef = np.polyfit(np.asarray(xs_all), np.asarray(ys_all), 1)
    xg = np.linspace(min(xs_all) - 0.02, max(xs_all) + 0.02, 50)
    ax.plot(
        xg,
        coef[0] * xg + coef[1],
        color=PALETTE["neutral"],
        linestyle="-.",
        linewidth=1.3,
        label=f"12-suite trend (Spearman rho = +{s2['cross_12_suite_spearman']['rho']:.3f}, p = 0.048)",
    )

    c10_m = next(r for r in suite12_rows if r["suite_id"] == "cifar10h_mammal4_primary")
    ax.annotate(
        "CIFAR-10H Dual-Ballot Human Votes:\nG_struct = +0.071 / +0.109 pp (<0.50 pp),\nKB2 Top-1 (24 perms) == P2 Global-4096!\n(92% of neural gap is G_learn = +0.83 pp)",
        xy=(float(c10_m["cal_cond_entropy_A_given_B_bits"]), float(c10_m["g_struct_pp"])),
        xytext=(0.255, 1.85),
        fontsize=7.3,
        fontweight="bold",
        color="#1B4D20",
        arrowprops={"arrowstyle": "->", "color": "#1B4D20", "lw": 1.15, "connectionstyle": "arc3,rad=-0.12"},
    )
    alx_a = next(r for r in suite12_rows if r["suite_id"] == "imagenet16h_animal4_alexnet")
    ax.annotate(
        "AlexNet animal4\n(+3.33 pp)",
        xy=(float(alx_a["cal_cond_entropy_A_given_B_bits"]), float(alx_a["g_struct_pp"])),
        xytext=(0.535, 3.05),
        fontsize=7.3,
        fontweight="bold",
        color=PALETTE["blue_main"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["blue_main"], "lw": 1.05},
    )
    res_a = next(r for r in suite12_rows if r["suite_id"] == "imagenet16h_animal4_resnet152")
    ax.annotate(
        "ResNet-152 animal4 (+0.97 pp)",
        xy=(float(res_a["cal_cond_entropy_A_given_B_bits"]), float(res_a["g_struct_pp"])),
        xytext=(0.30, -0.78),
        fontsize=7.2,
        color=PALETTE["blue_main"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["blue_main"], "lw": 1.0},
    )

    ax.set_title("D. EXP-R20-02 Track B: 12-Suite Human & 5-DNN Gap")
    ax.set_xlabel("Prospective Cal Diagnostic H_cal(A* | Top-1 B) (bits)")
    ax.set_ylabel("Unseen Val Structural Gap G_struct = U_sep - U_P2 (pp)")
    ax.set_xlim(0.23, 0.675)
    ax.set_ylim(-1.35, 4.05)
    ax.legend(loc="upper left", fontsize=6.85)

    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / "fig_r20_diagnostic_mechanism.pdf"
    png_path = out_dir / "fig_r20_diagnostic_mechanism.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("R20_DIAGNOSTIC_FIGURE_SAVED:", pdf_path, png_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Round 20 4-panel diagnostic figure")
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    repo_root = args.repo_root.resolve() if args.repo_root is not None else Path(__file__).resolve().parents[1]
    out_dir = args.out_dir if args.out_dir is not None else (repo_root / "rounds" / "round20" / "reports")
    build_figure(repo_root, out_dir)


if __name__ == "__main__":
    main()
