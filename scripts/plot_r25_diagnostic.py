#!/usr/bin/env python3
"""Render Round 25 publication-grade 4-panel diagnostic mechanism figure
(`rounds/round25/reports/fig_r25_diagnostic_mechanism.{pdf,png}`) following `scientific-figure-making`
conventions (PALETTE, top/right spines off, frameless legends, zero overlap, vector PDF + 300-DPI PNG).

Panels:
  (a) Track N-1 (`EXP-R25-01` Track A): Power-law boundary exponent `alpha = 1` phase transition
      (`J_unflagged / J_timed` across `alpha in {0.4, 0.5, 0.75, 1.0, 1.5, 2.0}`) & Smooth-Logit
      Universal Critical Ratio `Lambda_0 = 2 f_R(0+) mu / (1 - mu^2)` + `2x2` Fisher rank-1 drift collapse.
  (b) Track N-1 (`EXP-R25-01` Track B): Real zero-exposure `1:1` balanced multi-view streaming accuracy across
      `Rice #545` (`Lambda_0 > 1`), `Spambase #94` (`Lambda_0 < 1`), `HTRU2 #372` (`Lambda_0 < 1`), and
      `MAGIC #159` (`Lambda_0 > 1`), plus unknown baseline-drift (`u = 0.08`) `KB1` vs `P1` stabilization.
  (c) Track N-2 (`EXP-R25-02` Regime C): Matched `Context-Consistent` vs `Context-Violating` critical-slot
      command pairs (`DS-SYNTH-PAIRED-SLOT-ARQ-R25`, `n=240` pairs x `2` backbones `ALBERT-base-v2` &
      `ELECTRA-small-generator`), demonstrating massive priority inversion (`P1_ShapleyJumpFirst` vs
      `B1_LowMLMConfFirst`) when commands violate dominant language priors.
  (d) Track N-2 (`EXP-R25-02` Regime N): Zero-exposure natural human command 2-span packet drops on
      `CLINC150` (`n=1,200`) & `Banking77` (`n=900`) across `ALBERT-base-v2` & `ELECTRA-small-generator` —
      comparing `B0_GapMCVoI`, `B1_LowMLMConfFirst`, `P1_ShapleyJumpFirst`, `KB1_CalibratedNetVoI_NoJump`,
      and `KB1_Plus_ShapleyJump` (`1` retransmitted span out of `2` dropped spans).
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

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_2": "#AADCA9",
    "green_3": "#5AA469",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral": "#CFCECE",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "amber": "#D9822B",
}


def apply_publication_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial", "sans-serif"],
            "font.size": 10.0,
            "axes.titlesize": 10.6,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.6,
            "axes.linewidth": 1.45,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 8.7,
            "ytick.labelsize": 8.7,
            "xtick.major.width": 1.2,
            "ytick.major.width": 1.2,
            "legend.frameon": False,
            "legend.fontsize": 8.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def main() -> None:
    apply_publication_style()

    r01_dir = REPO_ROOT / "rounds/round25/experiments/exp_r25_01_margin_exponent_probing_phase_transition/results"
    r02_dir = REPO_ROOT / "rounds/round25/experiments/exp_r25_02_generative_infill_retransmission_inversion/results"
    s01 = json.loads((r01_dir / "summary_dev.json").read_text(encoding="utf-8"))
    s02 = json.loads((r02_dir / "summary_dev.json").read_text(encoding="utf-8"))

    a1_rows = []
    with (r01_dir / "track_a_phase_and_smooth_lambda0_dev.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["row_kind"] == "power_law_alpha_phase_transition":
                a1_rows.append(row)

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.8))
    fig.subplots_adjust(hspace=0.38, wspace=0.25, left=0.065, right=0.98, top=0.915, bottom=0.09)
    fig.suptitle(
        "Round 25 Diagnostic Mechanisms: 1-Bit Dormant-Cue Boundary Law (EXP-R25-01) & Generative Span-Infill ARQ Inversion (EXP-R25-02)",
        fontsize=12.0,
        fontweight="bold",
        y=0.972,
    )

    # -------------------------------------------------------------------------
    # Panel (a): EXP-R25-01 Track A — Power-Law Phase Transition & Smooth Lambda_0
    # -------------------------------------------------------------------------
    ax_a = axes[0, 0]
    alpha_styles = [
        (0.5, PALETTE["blue_main"], "o", "-"),
        (0.75, PALETTE["teal"], "s", "-"),
        (1.0, PALETTE["amber"], "D", "--"),
        (1.5, PALETTE["red_2"], "^", "-"),
        (2.0, PALETTE["red_strong"], "v", "-"),
    ]
    max_y_a = 1.0
    for alp, col, mk, ls in alpha_styles:
        sub = sorted(
            [r for r in a1_rows if abs(float(r["alpha_or_sigma"]) - alp) < 1e-6],
            key=lambda x: float(x["eta_budget"]),
        )
        etas = np.array([100.0 * float(r["eta_budget"]) for r in sub])
        ratios = np.array([float(r["ratio_boundary_over_timed"]) for r in sub])
        max_y_a = max(max_y_a, float(np.max(ratios)))
        ax_a.plot(
            etas,
            ratios,
            marker=mk,
            ls=ls,
            lw=2.1,
            ms=5.6,
            color=col,
            label=f"$\\alpha={alp:.2g}$ ($J_b/J_t \\propto \\delta^{{{(alp-1)/(alp+1):+.2f}}}$)",
        )
    ax_a.axhline(1.0, color="#555555", ls=":", lw=1.3, label="Parity threshold $J_{\\mathrm{boundary}}/J_{\\mathrm{timed}} = 1$")
    ax_a.set_yscale("log")
    ax_a.set_ylim(0.08, max_y_a * 4.2)
    ax_a.set_xlabel("Normalized Pre-Shift Sacrifice Budget $\\eta$ (%)")
    ax_a.set_ylabel("Fisher Ratio $J_{\\mathrm{boundary}} / J_{\\mathrm{timed}}$ (log scale)")
    ax_a.set_title("(a) EXP-R25-01 Track A: $\\alpha=1$ Divide & Smooth-Logit $\\Lambda_0$ Law")
    ax_a.legend(loc="upper right", ncol=2, columnspacing=0.9)

    # -------------------------------------------------------------------------
    # Panel (b): EXP-R25-01 Track B — Real Balanced Streaming & Drift Resilience
    # -------------------------------------------------------------------------
    ax_b = axes[0, 1]
    b_suites = [
        ("DS-EXT-UCI-RICE-545", "Rice #545\n(Real, $\\widehat{\\Lambda}_0>1$)"),
        ("DS-EXT-UCI-SPAMBASE-94", "Spambase #94\n(Real, $\\widehat{\\Lambda}_0<1$)"),
        ("DS-EXT-UCI-HTRU2-372", "HTRU2 #372\n(Real, $\\widehat{\\Lambda}_0<1$)"),
        ("DS-EXT-UCI-MAGIC-159", "MAGIC #159\n(MC, $\\widehat{\\Lambda}_0>1$)"),
    ]
    x_b = np.arange(len(b_suites))
    w_b = 0.18
    methods_b = [
        ("B0_PassiveOldBit", "B0 Passive Log", PALETTE["neutral"], "dual_acc"),
        ("B1_PublicTimed", "B1 Public Timed", PALETTE["teal"], "dual_acc"),
        ("P1_UnflaggedBoundary", "P1 Unflagged Bound.", PALETTE["blue_secondary"], "dual_acc"),
        ("KB1_TwoRegime_ConcaveHull", "KB1 Concave Hull", PALETTE["blue_main"], "dual_acc"),
        ("P1_UnflaggedBoundary", "P1 under Drift u=0.08", PALETTE["red_strong"], "drift_dual_acc"),
    ]
    all_vals_b = []
    for mi, (m_key, m_lbl, col, metric_k) in enumerate(methods_b):
        vals = [
            100.0 * float(s01["track_b_suites"][sid]["means_canonical"][m_key][metric_k])
            for sid, _ in b_suites
        ]
        all_vals_b.extend(vals)
        ax_b.bar(x_b + (mi - 2.0) * w_b, vals, width=w_b * 0.92, color=col, label=m_lbl, edgecolor="white", lw=0.6)
    ymin_b = max(45.0, min(all_vals_b) - 5.5)
    ymax_b = min(104.0, max(all_vals_b) + 9.0)
    ax_b.set_ylim(ymin_b, ymax_b)
    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels([lbl for _, lbl in b_suites])
    ax_b.set_ylabel("Dual-World Sequential Accuracy (%)")
    ax_b.set_title("(b) EXP-R25-01 Track B: 1:1 Balanced Multi-View & Drift Stress")
    ax_b.legend(loc="upper right", ncol=2, columnspacing=0.8)

    # -------------------------------------------------------------------------
    # Panel (c): EXP-R25-02 Regime C — Counterfactual Critical-Slot Inversion
    # -------------------------------------------------------------------------
    ax_c = axes[1, 0]
    reg_rows = []
    with (r02_dir / "regime_separated_arq_summary_dev.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            reg_rows.append(row)

    c_groups = [
        ("DS-SYNTH-PAIRED-SLOT-ARQ-R25__albert_base_v2__context_consistent", "ALBERT\nConsistent"),
        ("DS-SYNTH-PAIRED-SLOT-ARQ-R25__albert_base_v2__context_violating", "ALBERT\nViolating"),
        ("DS-SYNTH-PAIRED-SLOT-ARQ-R25__electra_small_gen__context_consistent", "ELECTRA\nConsistent"),
        ("DS-SYNTH-PAIRED-SLOT-ARQ-R25__electra_small_gen__context_violating", "ELECTRA\nViolating"),
    ]
    reg_by_key = {r["suite_key"]: r for r in reg_rows}
    x_c = np.arange(len(c_groups))
    w_c = 0.19
    arq_bars = [
        ("B1_GenInfill_LowMLMConfFirst_misexec_pct", "B1 Low MLM Conf.", PALETTE["red_strong"]),
        ("B0_NoInfill_GapMCVoI_misexec_pct", "B0 Gap MC-VoI", PALETTE["teal"]),
        ("P1_GenInfill_ShapleyJumpFirst_misexec_pct", "P1 Shapley Conf-Jump", PALETTE["blue_main"]),
        ("KB1_CalibratedNetVoI_NoJump_misexec_pct", "KB1 Net-VoI (No Jump)", PALETTE["green_3"]),
    ]
    max_c = 5.0
    for bi, (col_k, lbl_c, col_c) in enumerate(arq_bars):
        vals_c = [float(reg_by_key[gk][col_k]) for gk, _ in c_groups]
        max_c = max(max_c, max(vals_c))
        ax_c.bar(x_c + (bi - 1.5) * w_c, vals_c, width=w_c * 0.92, color=col_c, label=lbl_c, edgecolor="white", lw=0.6)
    ax_c.set_ylim(0.0, max_c * 1.30)
    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels([lbl for _, lbl in c_groups])
    ax_c.set_ylabel("Post-1-Span-ARQ Mis-Execution Rate (%) [Lower=Better]")
    ax_c.set_title("(c) EXP-R25-02 Regime C: Paired Context-Consistent vs Violating Slots")
    ax_c.legend(loc="upper left", ncol=2, columnspacing=0.8)

    # -------------------------------------------------------------------------
    # Panel (d): EXP-R25-02 Regime N — Natural 2-Span Drops on CLINC150 & Banking77
    # -------------------------------------------------------------------------
    ax_d = axes[1, 1]
    n_groups = [
        ("DS-EXT-CLINC150-COMMANDS__albert_base_v2", f"CLINC150\nALBERT (n={s02['suites']['DS-EXT-CLINC150-COMMANDS__albert_base_v2']['n_val_evaluated']})"),
        ("DS-EXT-BANKING77-COMMANDS__albert_base_v2", f"Banking77\nALBERT (n={s02['suites']['DS-EXT-BANKING77-COMMANDS__albert_base_v2']['n_val_evaluated']})"),
        ("DS-EXT-CLINC150-COMMANDS__electra_small_gen", f"CLINC150\nELECTRA (n={s02['suites']['DS-EXT-CLINC150-COMMANDS__electra_small_gen']['n_val_evaluated']})"),
        ("DS-EXT-BANKING77-COMMANDS__electra_small_gen", f"Banking77\nELECTRA (n={s02['suites']['DS-EXT-BANKING77-COMMANDS__electra_small_gen']['n_val_evaluated']})"),
    ]
    x_d = np.arange(len(n_groups))
    w_d = 0.16
    arq_bars_n = [
        ("B1_GenInfill_LowMLMConfFirst_misexec_pct", "B1 Low MLM Conf.", PALETTE["red_strong"]),
        ("P1_GenInfill_ShapleyJumpFirst_misexec_pct", "P1 Shapley Jump", PALETTE["amber"]),
        ("B0_NoInfill_GapMCVoI_misexec_pct", "B0 Gap MC-VoI", PALETTE["teal"]),
        ("KB1_CalibratedNetVoI_NoJump_misexec_pct", "KB1 Net-VoI (No Jump)", PALETTE["green_3"]),
        ("KB1_Plus_ShapleyJump_misexec_pct", "KB1 + Shapley Jump", PALETTE["blue_main"]),
    ]
    max_d = 5.0
    for bi, (col_k, lbl_d, col_d) in enumerate(arq_bars_n):
        vals_d = [float(reg_by_key[gk][col_k]) for gk, _ in n_groups]
        max_d = max(max_d, max(vals_d))
        ax_d.bar(x_d + (bi - 2.0) * w_d, vals_d, width=w_d * 0.92, color=col_d, label=lbl_d, edgecolor="white", lw=0.6)
    ax_d.set_ylim(0.0, max_d * 1.32)
    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels([lbl for _, lbl in n_groups])
    ax_d.set_ylabel("Natural 2-Span Mis-Execution Rate (%) [Lower=Better]")
    ax_d.set_title("(d) EXP-R25-02 Regime N: Real Spoken/Banking Commands vs KB1")
    ax_d.legend(loc="upper left", ncol=2, columnspacing=0.8)

    out_pdf = REPO_ROOT / "rounds/round25/reports/fig_r25_diagnostic_mechanism.pdf"
    out_png = REPO_ROOT / "rounds/round25/reports/fig_r25_diagnostic_mechanism.png"
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, format="pdf")
    fig.savefig(out_png, format="png", dpi=300)
    plt.close(fig)
    print(f"R25_DIAGNOSTIC_FIGURE_SAVED_OK pdf={out_pdf.stat().st_size} png={out_png.stat().st_size}")


if __name__ == "__main__":
    main()
