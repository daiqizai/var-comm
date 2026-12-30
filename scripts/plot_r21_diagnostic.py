#!/usr/bin/env python3
"""Generate Round 21 (Open Scientific Exploration Round 6 & Cycle 6 Start) 4-panel diagnostic figure.

Follows `scientific-figure-making` house style (`PALETTE`, top/right spines off, frameless legends,
vector PDF + 300-DPI PNG export, zero label/title/legend overlap) directly from Stage 4 artifacts:
  - Panel A: EXP-R21-01 Track A — Exact rational 1-bit classification gain under double-zero prediction gain
             (`U _|_ (Y,T)` & `I(Y;U|T,Z)=0`) and the wide Cross-Entropy surrogate-deletion interval
             `s in (0.50, s_CE = 0.857466)` + World A/B equal-marginal bifurcation.
  - Panel B: EXP-R21-01 Track B — Real paired dual-subsystem accuracy across `UCI Hydraulic #447` (exact
             hardware `I(Y;U)=0`) and `51`-subject `WISDM #507` smartwatch `accel -> gyro` streams (`KB1 == B0`
             predicted by `0` pre-test action-sufficiency violation; `KB1` beats `C2` marginal & `C1` CE).
  - Panel C: EXP-R21-02 Track A1/A2 — `N=6,000` global vs in-arc synchronization phase transition across
             `eps in {0.005..0.035}` against fixed global target `55.0%`, annotated with the exact `65,536`-table
             rational proof (`5,568` superlinear tables, `0/65,536` corner-convexity violations).
  - Panel D: EXP-R21-02 Track B — Paired future-day accuracy differences (`mean` + 95% cluster bootstrap CI
             over `32` unseen cohorts each) on `963`-sensor `PEMS-SF #204` (`p=0.0033..4.3e-6`, `< 3.0 pp` SESOI,
             `KB1` matches/beats `P4`) and `329`-meter `ELD #321` (`eps=28.3%` impossible phase).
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
            "font.size": 9.3,
            "axes.titlesize": 10.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.9,
            "axes.linewidth": 1.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "legend.fontsize": 7.4,
            "xtick.labelsize": 8.1,
            "ytick.labelsize": 8.3,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _read_csv_rows(p: Path) -> list[dict[str, str]]:
    with p.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_figure(repo_root: Path, out_dir: Path) -> None:
    apply_style()
    r21_exp = repo_root / "rounds" / "round21" / "experiments"
    e1_dir = r21_exp / "exp_r21_01_sideinfo_zero_gain_sufficiency"
    e2_dir = r21_exp / "exp_r21_02_vertex_coding_semantic_sync"

    s1 = json.loads((e1_dir / "summary_dev.json").read_text(encoding="utf-8"))
    s2 = json.loads((e2_dir / "summary_dev.json").read_text(encoding="utf-8"))
    e1_curve = _read_csv_rows(e1_dir / "track_a_world12_and_ce_threshold_dev.csv")
    e1_ov = _read_csv_rows(e1_dir / "four_suite_sufficiency_overview_dev.csv")
    e2_a2 = _read_csv_rows(e2_dir / "track_a2_spatial_arc_vs_global_phase_dev.csv")

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.8))
    plt.subplots_adjust(wspace=0.28, hspace=0.38)

    # -------------------------------------------------------------------------
    # Panel A: EXP-R21-01 Track A — Exact 1-Bit Gain & CE Deletion Interval
    # -------------------------------------------------------------------------
    ax = axes[0, 0]
    s_vals = np.array([float(r["s_float"]) for r in e1_curve])
    gain_01_w1 = np.array([float(r["w1_gain_1bit_01_pp"]) for r in e1_curve])
    # Effective 0-1 gain of CE-selected encoder over U-dropping B0:
    gain_ce_w1 = np.array(
        [100.0 * (float(r["w1_risk_1bit_drop_u"]) - float(r["w1_risk_1bit_ce_selected"])) for r in e1_curve]
    )
    gain_w2 = np.array([float(r["w2_gain_1bit_01_pp"]) for r in e1_curve])
    s_ce = float(s1["track_a_exact_theorems"]["s_ce_critical_threshold_float"])

    ax.axvspan(0.50, s_ce, color="#F6CFCB", alpha=0.36, label="CE Surrogate-Deletion Zone (0.50, 0.8575)")
    ax.axvline(s_ce, color=PALETTE["red_strong"], linestyle=":", linewidth=1.5)

    s_dense = np.linspace(0.40, 1.00, 600)
    ce_analytic_dense = np.where(s_dense <= s_ce, 0.0, 100.0 * np.maximum(0.0, 2.0 * s_dense - 1.0) / 60.0)

    ax.plot(
        s_vals,
        gain_01_w1,
        color=PALETTE["blue_main"],
        linewidth=2.4,
        marker="o",
        markersize=3.8,
        label="World I (AB vs AC): 0-1 Optimal Keep-U ((2s-1)+/60)",
    )
    ax.plot(
        s_dense,
        ce_analytic_dense,
        color=PALETTE["red_strong"],
        linewidth=2.2,
        linestyle="--",
        label="World I: Global Optimal Cross-Entropy Encoder C1",
    )
    ax.scatter(
        s_vals,
        gain_ce_w1,
        color=PALETTE["red_strong"],
        s=15,
        zorder=4,
    )
    ax.plot(
        s_vals,
        gain_w2,
        color=PALETTE["neutral"],
        linewidth=1.9,
        linestyle="-.",
        label="World II (AB vs CD) / No-Z 1b / Lossless 2b (Exact 0)",
    )

    ax.annotate(
        f"s_CE = {s_ce:.6f}\n(85-digit verified root)",
        xy=(s_ce, 1.191),
        xytext=(0.625, 1.37),
        fontsize=7.7,
        color=PALETTE["red_strong"],
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": PALETTE["red_strong"], "lw": 1.1},
    )
    ax.text(
        0.41,
        1.03,
        "Exact Rational Theorems (0 ULP):\n"
        "• U _|_ (Y, T) & I(Y; U | T, Z) = 0\n"
        "• Action-Sufficiency iff Gain == 0\n"
        "• Equal-Marginal World A vs B:\n"
        "  TV=0 -> +0.05 pp vs 0.00 pp",
        fontsize=7.5,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F4F7FB", "edgecolor": "#B8C8DC", "lw": 0.9},
    )
    ax.set_title("A. EXP-R21-01 Track A: Zero-Gain Cue 1-Bit Value & CE Deletion")
    ax.set_xlabel("Ambiguity-Regime Correlation Parameter s")
    ax.set_ylabel("1-Bit Accuracy Gain over Drop-U (pp)")
    ax.set_xlim(0.39, 1.015)
    ax.set_ylim(-0.08, 1.92)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0))

    # -------------------------------------------------------------------------
    # Panel B: EXP-R21-01 Track B — 4 Real Physical Dual-Subsystem Suites
    # -------------------------------------------------------------------------
    ax = axes[0, 1]
    suite_labels = [
        "Hydraulic\nCooler\n(I(Y;U)=0)",
        "Hydraulic\nAccum\n(I(Y;U)=0)",
        "WISDM\nWrist4\n(16 Subj)",
        "WISDM\nAction4\n(16 Subj)",
    ]
    ov_map = {r["suite_id"]: r for r in e1_ov}
    s_order = ["hydraulic_cooler", "hydraulic_accum", "wisdm_wrist4_gravity", "wisdm_action4_bout"]

    m_specs = [
        ("acc_0bit_rx_only", "0-Bit Rx Only", PALETTE["neutral"]),
        ("acc_C2_MarginalIndep01_1Bit", "C2 Marginal-Indep (1b)", PALETTE["gold"]),
        ("acc_C1_JointTU_CEOpt_1Bit", "C1 Joint-CE Table (1b)", PALETTE["violet"]),
        ("acc_P1_Smooth01_LBFGS_1Bit", "P1 Smooth-01 L-BFGS (1b)", PALETTE["red_strong"]),
        ("acc_KB1_JointTU_Empirical01_1Bit", "KB1 == B0 0-1 Table (1b)", PALETTE["blue_main"]),
        ("acc_UB_2Bit_LosslessT", "UB Lossless T (2b)", PALETTE["green_3"]),
    ]

    x_b = np.arange(len(s_order))
    width = 0.132
    offsets = (np.arange(len(m_specs)) - (len(m_specs) - 1) / 2.0) * width
    for idx, (col, lbl, clr) in enumerate(m_specs):
        vals = [100.0 * float(ov_map[sk][col]) for sk in s_order]
        bars = ax.bar(x_b + offsets[idx], vals, width=width * 0.93, color=clr, label=lbl, edgecolor="white", linewidth=0.5)
        if col == "acc_KB1_JointTU_Empirical01_1Bit":
            for bx, v in zip(bars, vals):
                ax.text(
                    bx.get_x() + bx.get_width() / 2.0,
                    v + 0.7,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.1,
                    fontweight="bold",
                    color=PALETTE["blue_main"],
                )

    ax.text(
        0.015,
        0.985,
        "Fit KB1 == B0 on all 4 suites (0.00 pp; post-hoc val Wrist4 joint gain +2.25 pp, R21-F07)\n"
        "• KB1 > C1 CE (+1.95 pp Wrist4, LCB +0.10 pp) & > C2 (+3.33 pp Hyd; smoothing/tie effect R21-F10)\n"
        "• Smooth-01 L-BFGS P1 converged (||g||_inf < 1e-7) yet collapsed to constant bit on 3/4 suites (R21-F11)",
        transform=ax.transAxes,
        va="top",
        fontsize=6.95,
        bbox={"boxstyle": "round,pad=0.30", "facecolor": "#F8F9FA", "edgecolor": "#CCCCCC", "lw": 0.8},
    )
    ax.set_title("B. EXP-R21-01 Track B: Real Dual-Subsystem Sensors (Zero Semi-Synthetic)")
    ax.set_xticks(x_b)
    ax.set_xticklabels(suite_labels)
    ax.set_ylabel("Unseen Validation Classification Accuracy (%)")
    ax.set_ylim(58.0, 104.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 0.815), ncol=3, columnspacing=0.75, handletextpad=0.4)

    # -------------------------------------------------------------------------
    # Panel C: EXP-R21-02 Track A — 65,536 Corner Bound & N=6,000 Phase Transition
    # -------------------------------------------------------------------------
    ax = axes[1, 0]
    eps_x = np.arange(len(e2_a2))
    eps_lbls = [f"eps={float(r['eps']):.3f}\n(D={float(r['local_distortion_D']):.2f})" for r in e2_a2]

    ax.axhline(55.0, color=PALETTE["red_strong"], linestyle="--", linewidth=1.4, label="Fixed Global Target 55.0% (0.5 + eta)")
    ax.plot(
        eps_x,
        [100.0 * float(r["global_acc_KB1_SharedEventID"]) for r in e2_a2],
        marker="o",
        linewidth=2.4,
        color=PALETTE["blue_main"],
        label="KB1 Shared Event-ID Hash (Global, 2b)",
    )
    ax.plot(
        eps_x,
        [100.0 * float(r["global_acc_CE2_ChordInArc"]) for r in e2_a2],
        marker="D",
        linewidth=1.9,
        linestyle="-.",
        color=PALETTE["violet"],
        label="CE2 Chord-Both-in-Arc (Global, 2b)",
    )
    ax.plot(
        eps_x,
        [100.0 * float(r["local_in_arc_acc_CE1"]) for r in e2_a2],
        marker="^",
        linewidth=1.9,
        linestyle=":",
        color=PALETTE["gold"],
        label="CE1 Spatial Contiguous Arc (Local In-Arc)",
    )
    ax.plot(
        eps_x,
        [100.0 * float(r["global_acc_CE1_SpatialArc"]) for r in e2_a2],
        marker="v",
        linewidth=1.9,
        linestyle="--",
        color=PALETTE["teal"],
        label="CE1 Spatial Contiguous Arc (Global, 2b)",
    )
    ax.plot(
        eps_x,
        [100.0 * float(r["global_acc_B0_UniformIID"]) for r in e2_a2],
        marker="s",
        linewidth=2.0,
        color=PALETTE["neutral"],
        label="B0 Uniform i.i.d. Choice (Global, 2b)",
    )

    ax.text(
        0.98,
        0.96,
        "Exhaustive 4^8 = 65,536 Rational Proof:\n"
        "• Superlinear 2-bit tables: 5,568 / 65,536\n"
        "  (max excess Delta = 1/12 = 0.0833)\n"
        "• Corner-convexity violations: 0 / 65,536\n"
        "  sum (v_ab - 2D)+ <= 1 - 2D (0 slack)",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.35,
        bbox={"boxstyle": "round,pad=0.34", "facecolor": "#F4F7FB", "edgecolor": "#B8C8DC", "lw": 0.9},
    )
    ax.set_title("C. EXP-R21-02 Track A: 65,536 Corner Proof & N=6,000 Scaling")
    ax.set_xticks(eps_x)
    ax.set_xticklabels(eps_lbls)
    ax.set_xlabel("Edge Disagreement Rate eps & Matched Vertex Distortion D")
    ax.set_ylabel("Pairwise Orientation Recovery Accuracy (%)")
    ax.set_ylim(49.2, 73.5)
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.56))

    # -------------------------------------------------------------------------
    # Panel D: EXP-R21-02 Track B — Real 963-Sensor Freeway & 329-Meter Grid
    # -------------------------------------------------------------------------
    ax = axes[1, 1]
    contrasts = [
        ("diff_KB1_minus_B0", "KB1 - B0\n(vs i.i.d.)"),
        ("diff_KB1_minus_CE1", "KB1 - CE1\n(vs Spatial Arc)"),
        ("diff_KB1_minus_BrokenChord", "KB1 - C1\n(vs Broken Chord)"),
        ("diff_KB1_minus_Paid1BitFlag", "KB1 - C2\n(vs Paid 1b Flag)"),
        ("diff_P4Coin_minus_KB1Hash", "P4 Coin - KB1\n(Coin vs 0b Hash)"),
    ]
    x_d = np.arange(len(contrasts))
    pems_inf = s2["datasets"]["pems_sf_963"]["val_paired_inference"]
    eld_inf = s2["datasets"]["eld_grid_329"]["val_paired_inference"]

    ax.axhline(0.0, color="#444444", linewidth=1.1, linestyle="-")
    ax.axhline(1.0, color=PALETTE["violet"], linewidth=1.1, linestyle=":", label="G6 Coin-vs-KB1 SESOI (+1.00 pp)")

    for offset, ds_inf, lbl, clr, mkr in (
        (-0.14, pems_inf, "PEMS-SF 963 Freeway Sensors (32 cohorts, eps=12.2%)", PALETTE["blue_main"], "o"),
        (+0.14, eld_inf, "ELD 329 Smart-Grid Meters (32 cohorts, eps=28.3%)", PALETTE["red_strong"], "s"),
    ):
        means = [100.0 * float(ds_inf[ck]["bootstrap"]["mean"]) for ck, _ in contrasts]
        lo_err = [
            100.0 * (float(ds_inf[ck]["bootstrap"]["mean"]) - float(ds_inf[ck]["bootstrap"]["ci95_two_sided"][0]))
            for ck, _ in contrasts
        ]
        hi_err = [
            100.0 * (float(ds_inf[ck]["bootstrap"]["ci95_two_sided"][1]) - float(ds_inf[ck]["bootstrap"]["mean"]))
            for ck, _ in contrasts
        ]
        ax.errorbar(
            x_d + offset,
            means,
            yerr=[lo_err, hi_err],
            fmt=mkr,
            color=clr,
            ecolor=clr,
            elinewidth=1.8,
            capsize=3.8,
            markersize=5.8,
            label=lbl,
        )

    # Annotate exact 2^32 sign-flip p-values on PEMS-SF positive contrasts cleanly above upper whiskers
    pems_pvals = [
        float(pems_inf[ck]["sign_flip_zero"]["p_sign_flip_one_sided"]) for ck, _ in contrasts
    ]
    for i in range(4):
        hi_y = 100.0 * float(pems_inf[contrasts[i][0]]["bootstrap"]["ci95_two_sided"][1])
        ptxt = f"p={pems_pvals[i]:.4f}" if pems_pvals[i] >= 1e-4 else f"p={pems_pvals[i]:.1e}"
        y_lbl = hi_y + 0.045 if i < 3 else hi_y + 0.075
        ax.text(x_d[i] - 0.14, y_lbl, ptxt, ha="center", va="bottom", fontsize=7.0, color=PALETTE["blue_main"], fontweight="bold")

    ax.text(
        0.015,
        0.03,
        "• PEMS-SF: KB1 > B0/CE1/C1/C2 (exact 2^32 p <= 0.0033), UB_3Bit = 65.41%,\n"
        "  but +0.48 pp < +3.00 pp G4 SESOI (and below non-BP local-XA ref 50.97%, R21-F22)\n"
        "• 0-overhead KB1 >= P4 Coin (-0.23 pp); ELD rho=0.37 enters BP contraction (R21-F04/F27)",
        transform=ax.transAxes,
        va="bottom",
        fontsize=6.85,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#F8F9FA", "edgecolor": "#CCCCCC", "lw": 0.8},
    )
    ax.set_title("D. EXP-R21-02 Track B: Future-Day Paired Cohort Gains (Mean & 95% CI)")
    ax.set_xticks(x_d)
    ax.set_xticklabels([lbl for _, lbl in contrasts])
    ax.set_ylabel("Paired Accuracy Difference on Future Days (pp)")
    ax.set_ylim(-0.92, 1.56)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0))

    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / "fig_r21_diagnostic_mechanism.pdf"
    png_path = out_dir / "fig_r21_diagnostic_mechanism.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.07)
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", pad_inches=0.07)
    plt.close(fig)
    print(f"SAVED_R21_DIAGNOSTIC_FIGURE_OK: {pdf_path} & {png_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Round 21 4-panel diagnostic figure")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    repo_root = args.repo_root.resolve()
    out_dir = args.out_dir.resolve() if args.out_dir is not None else (repo_root / "rounds" / "round21" / "reports")
    build_figure(repo_root, out_dir)


if __name__ == "__main__":
    main()
