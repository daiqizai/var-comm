#!/usr/bin/env python3
"""Render Round 23 publication-grade 4-panel diagnostic mechanism figure
(`rounds/round23/reports/fig_r23_diagnostic_mechanism.{pdf,png}`) following `scientific-figure-making`
conventions (PALETTE, top/right spines off, frameless legends, vector PDF + 300-DPI PNG).

Panels:
  (a) Track N (`EXP-R23-01` Track A): Exact 256-rule memoryless KL-vs-loss envelope (`60/60` zero-KL at 70%)
      vs 1-bit aligned encoder memory (`0.1979 bits/step` at `0.00 pp` pre-change loss, `5.81 pp` crossover)
      & noisy ARL0-matched CUSUM delay.
  (b) Track N (`EXP-R23-01` Track B): Real two-subsystem industrial streaming bifurcation (`Steel #851`
      zero-pre-loss `4.16`-step delay reduction `p=1.07e-6` vs `Gas Turbine #551` non-redundant `C_t` boundary).
  (c) Track FU-1 (`EXP-R23-02` Modules 2 & 3): Real VLM (`CLIP ViT-L/14` & `SigLIP2-B/16`) 4-factor orthogonal
      disentanglement (Visible vs Masked Surround vs IsoCrop CLS, Independent Selector, Matched-Bit JPEG,
      Direct-Answer 4-bit posterior, and Post-Upload Unknown-Query 16-bit PCA).
  (d) Track FU-1 (`EXP-R23-02` Module 4) & Track FU-2 (`R23_FU2`): Disjoint target-domain `{0, 4, 16}`-pair
      calibration (`COCO -> OpenImages` log-loss & ECE) + `fit/cal`-only 16-class cross-coarse ambiguity qualification.
"""
from __future__ import annotations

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
            "font.size": 10.5,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.2,
            "axes.linewidth": 1.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
            "xtick.major.width": 1.3,
            "ytick.major.width": 1.3,
            "legend.frameon": False,
            "legend.fontsize": 8.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def main() -> None:
    apply_publication_style()

    s01 = json.loads(
        (REPO_ROOT / "rounds/round23/experiments/exp_r23_01_encoder_memory_change_detectability/summary_dev.json").read_text(
            encoding="utf-8"
        )
    )
    s02 = json.loads(
        (REPO_ROOT / "rounds/round23/experiments/exp_r23_02_precrop_disentangle_and_target_cal/summary_dev.json").read_text(
            encoding="utf-8"
        )
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.4))
    fig.subplots_adjust(hspace=0.36, wspace=0.26, left=0.07, right=0.98, top=0.92, bottom=0.09)
    fig.suptitle(
        "Round 23 Diagnostic Mechanisms: Encoder Memory Change Detectability (Track N) & Pre-Crop Context Disentanglement (Track FU-1)",
        fontsize=12.6,
        fontweight="bold",
        y=0.975,
    )

    # -------------------------------------------------------------------------
    # Panel (a): EXP-R23-01 Track A — 256-Rule KL-Loss Envelope vs 1-Bit Memory
    # -------------------------------------------------------------------------
    ax_a = axes[0, 0]
    ta = s01["track_a_theory"]
    loss_pts = np.array([0.0, 5.0, 20.0])  # immediate pre-change loss delta in pp (70% - acc)
    kl_env = np.array(
        [
            0.0,
            float(ta["max_kl_at_65pct_bits_per_step"]),
            float(ta["max_kl_at_50pct_bits_per_step"]),
        ]
    )
    ax_a.plot(
        loss_pts,
        kl_env,
        marker="o",
        lw=2.4,
        ms=6.5,
        color=PALETTE["red_strong"],
        label="Memoryless 256-rule concave upper envelope",
    )
    ax_a.fill_between(loss_pts, 0.0, kl_env, color=PALETTE["red_2"], alpha=0.22)

    p4_kl = float(ta["p4_1bit_memory_zero_loss_kl_bits_per_step"])
    cross_lb_pp = float(ta["memoryless_equal_kl_required_loss_sacrifice_pp"])
    kl_65 = float(ta["max_kl_at_65pct_bits_per_step"])
    kl_50 = float(ta["max_kl_at_50pct_bits_per_step"])
    cross_att_pp = 5.0 + 15.0 * (p4_kl - kl_65) / (kl_50 - kl_65)  # 8.839599 pp true concave-envelope crossover (R23-F06)
    ax_a.scatter(
        [0.0],
        [p4_kl],
        s=115,
        marker="*",
        zorder=6,
        color=PALETTE["blue_main"],
        label=f"P4 1-bit stale replay (0.00 pp loss, KL={p4_kl:.3f})",
    )
    ax_a.axhline(p4_kl, ls="--", lw=1.4, color=PALETTE["blue_secondary"], alpha=0.85)
    ax_a.axvline(cross_lb_pp, ls=":", lw=1.2, color=PALETTE["amber"], alpha=0.9, label=f"Slope lower bound {cross_lb_pp:.2f} pp")
    ax_a.axvline(cross_att_pp, ls="-.", lw=1.4, color=PALETTE["teal"], alpha=0.95, label=f"Attainable crossover {cross_att_pp:.2f} pp")
    ax_a.annotate(
        "60/60 optimal 70% rules\nhave exact KL = 0",
        xy=(0.0, 0.0),
        xytext=(1.6, 0.032),
        fontsize=8.3,
        color=PALETTE["red_strong"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["red_strong"], "lw": 1.2},
    )
    ax_a.annotate(
        f"Discrete envelope crossover\n$\\delta_{{\\mathrm{{att}}}} = {cross_att_pp:.2f}$ pp (LB {cross_lb_pp:.2f})",
        xy=(cross_att_pp, p4_kl),
        xytext=(cross_att_pp + 1.2, p4_kl + 0.045),
        fontsize=8.2,
        color=PALETTE["blue_main"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["blue_main"], "lw": 1.2},
    )
    ax_a.set_xlabel("Immediate Pre-Change Accuracy Sacrifice $\\delta$ (pp)")
    ax_a.set_ylabel("Change-Detection KL Rate (bits / step)")
    ax_a.set_title("(a) Track N Theory: 256-Rule Memoryless Blindness vs 1-Bit Memory")
    ax_a.set_xlim(-0.8, 21.0)
    ax_a.set_ylim(-0.015, 0.315)
    ax_a.legend(loc="lower right")

    # -------------------------------------------------------------------------
    # Panel (b): EXP-R23-01 Track B — Steel #851 vs Gas Turbine #551 Delay
    # -------------------------------------------------------------------------
    ax_b = axes[0, 1]
    st_m = s01["track_b_suites"]["steel_energy_851"]["means"]
    gt_m = s01["track_b_suites"]["gas_turbine_551"]["means"]
    schemes = [
        ("B0_0Mem", "delay_b0_steps", PALETTE["red_strong"]),
        ("KB1_Probe", "delay_kb1_probe_steps", PALETTE["amber"]),
        ("C1_LagMisalign", "delay_c1_misaligned_steps", PALETTE["violet"]),
        ("P4_1BitAligned", "delay_p4_aligned_steps", PALETTE["blue_main"]),
        ("UB_Full3Bit", "delay_ub_3bit_steps", PALETTE["teal"]),
    ]
    x_suites = np.arange(2)
    width = 0.15
    for idx, (lbl, key, col) in enumerate(schemes):
        vals = [float(st_m[key]), float(gt_m[key])]
        offs = x_suites + (idx - 2.0) * width
        bars = ax_b.bar(offs, vals, width=width * 0.92, color=col, label=lbl, edgecolor="white", linewidth=0.7)
        for b_rect, v in zip(bars, vals):
            ax_b.text(
                b_rect.get_x() + 0.5 * b_rect.get_width(),
                v + 0.35,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.0,
            )

    ax_b.set_xticks(x_suites)
    ax_b.set_xticklabels(
        [
            "UCI Steel #851 (val=32, Lorden reset)\n[>=90% null: +4.16s; 100%-pure CF: -0.78s]",
            "UCI Gas Turbine #551 (val=32, Lorden reset)\n[Non-redundant C_t: pre-loss -3.13 pp, G4 Fail]",
        ],
        fontsize=8.4,
    )
    ax_b.set_ylabel("Post-Change Detection Delay (steps, lower is better)")
    ax_b.set_title("(b) Track N Real Streams: Locked Delay & Null-Purity Sensitivity")
    ax_b.set_ylim(0, 24.8)
    ax_b.legend(loc="upper right", ncol=2)

    # -------------------------------------------------------------------------
    # Panel (c): EXP-R23-02 Modules 2 & 3 — Orthogonal Disentanglement & DA
    # -------------------------------------------------------------------------
    ax_c = axes[1, 0]
    cc_tbl = s02["indomain_suites"]["r23_coco_clip"]["method_table"]
    oc_tbl = s02["indomain_suites"]["r23_oid_clip"]["method_table"]
    c_methods = [
        ("B1 PureVis\n(q=55)", "B1_Pure_Visual_q55", PALETTE["red_strong"]),
        ("Vis+Extra\n+0.6/0.4b", "Vis_MatchedExtra32Bit_CropJPEG", PALETTE["amber"]),
        ("Vis+IsoCrop\nCLS 4b", "Vis_Plus_IsoCropCLS_4Bit", PALETTE["neutral"]),
        ("Vis+Masked\nSurround 4b", "Vis_Plus_MaskedSurround_SameReadout_4Bit", PALETTE["violet"]),
        ("Vis+Full\nSurround 4b", "Vis_Plus_FullSurround_SameReadout_4Bit", PALETTE["blue_main"]),
        ("IndepSigSel\nVis+Full 4b", "IndepSigLIP2Sel_Vis_Plus_FullSurround_4Bit", PALETTE["teal"]),
        ("DirectAns\n4b Pure", "DA_4Bit_Posterior_Pure", PALETTE["green_3"]),
        ("PureFull\n4b Only", "Pure_FullSurround_4Bit", PALETTE["green_2"]),
    ]
    xm = np.arange(len(c_methods))
    w_c = 0.36
    coco_ll = [float(cc_tbl[m_key]["logloss_nats"]) for _, m_key, _ in c_methods]
    oid_ll = [float(oc_tbl[m_key]["logloss_nats"]) for _, m_key, _ in c_methods]
    b1_c = ax_c.bar(xm - 0.5 * w_c, coco_ll, width=w_c * 0.94, color=PALETTE["blue_main"], label="R23 COCO val (160 pairs, CLIP)")
    b2_c = ax_c.bar(xm + 0.5 * w_c, oid_ll, width=w_c * 0.94, color=PALETTE["teal"], label="R23 OpenImages val (120 pairs, CLIP)")
    for rects in (b1_c, b2_c):
        for r in rects:
            h = r.get_height()
            ax_c.text(r.get_x() + 0.5 * r.get_width(), h + 0.008, f"{h:.2f}", ha="center", va="bottom", fontsize=7.3)

    ax_c.set_xticks(xm)
    ax_c.set_xticklabels([lbl for lbl, _, _ in c_methods], fontsize=8.0)
    ax_c.set_ylabel("In-Domain Binary Log-Loss (nats, lower is better)")
    ax_c.set_title("(c) Track FU-1: 4-Factor Surround Disentanglement & Direct-Answer Baseline")
    ax_c.set_ylim(0, max(max(coco_ll), max(oid_ll)) * 1.18)
    ax_c.legend(loc="upper right")

    # -------------------------------------------------------------------------
    # Panel (d): EXP-R23-02 Module 4 — Disjoint Target Calibration {0, 4, 16}-Pair
    # -------------------------------------------------------------------------
    ax_d = axes[1, 1]
    xcal_tbl = s02["cross_domain_target_calibration"]["cross_coco_to_oid_clip"]["table"]
    budgets = ["0_shot", "4_pair_temp_bias", "16_pair_temp_bias"]
    b_labels = ["0-Shot\n(Source Cal)", "4 Target Pairs\n(8 Disjoint Photos)", "16 Target Pairs\n(32 Disjoint Photos)"]
    xb = np.arange(len(budgets))

    series_d = [
        ("B1 Pure Visual (q=55)", "B1_Pure_Visual", PALETTE["red_strong"], "o", "-"),
        ("Vis + MaskedSurround 4b", "Vis_Plus_MaskedSurround_4Bit", PALETTE["violet"], "s", "--"),
        ("Vis + FullSurround 4b", "Vis_Plus_FullSurround_4Bit", PALETTE["blue_main"], "^", "-"),
        ("IndepSigSel Vis + Full 4b", "IndepSigLIP2Sel_Vis_Plus_FullSurround_4Bit", PALETTE["teal"], "D", "-."),
        ("Sender DirectAns 4b Pure", "DA_4Bit_Posterior_Pure", PALETTE["green_3"], "P", ":"),
    ]
    for lbl, mk, col, mrk, ls in series_d:
        ys = [float(xcal_tbl[f"{b}::{mk}"]["mean_logloss_nats"]) for b in budgets]
        ax_d.plot(xb, ys, marker=mrk, ls=ls, lw=2.2, ms=6.5, color=col, label=lbl)
        for xi, yi in zip(xb, ys):
            if mk == "B1_Pure_Visual":
                dx, dy, ha_m = (0.06, -0.004, "left") if xi == 0 else (0.0, 0.016, "center")
                ax_d.text(xi + dx, yi + dy, f"{yi:.3f}", ha=ha_m, va="center", fontsize=8.0, color=col, fontweight="bold")
            elif mk == "Vis_Plus_FullSurround_4Bit":
                dx, dy, ha_m = (0.06, 0.004, "left") if xi == 0 else (0.0, -0.022, "center")
                ax_d.text(xi + dx, yi + dy, f"{yi:.3f}", ha=ha_m, va="center", fontsize=8.0, color=col, fontweight="bold")

    ax_d.set_xticks(xb)
    ax_d.set_xticklabels(b_labels)
    ax_d.set_ylabel("Cross-Domain COCO -> OID Log-Loss (nats)")
    ax_d.set_title("(d) Track FU-1: Target Cal Beats B1 (Strict G6 False: Masked cat_LCB=-.0025)", fontsize=10.3)
    all_d_vals = [float(xcal_tbl[f"{b}::{mk}"]["mean_logloss_nats"]) for b in budgets for _, mk, _, _, _ in series_d]
    ax_d.set_ylim(max(0.18, min(all_d_vals) - 0.06), max(all_d_vals) + 0.08)
    ax_d.legend(loc="upper right", fontsize=8.1)

    out_pdf = REPO_ROOT / "rounds/round23/reports/fig_r23_diagnostic_mechanism.pdf"
    out_png = REPO_ROOT / "rounds/round23/reports/fig_r23_diagnostic_mechanism.png"
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(out_png, format="png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("R23_DIAGNOSTIC_FIGURE_RENDERED_OK", out_pdf.stat().st_size, out_png.stat().st_size)


if __name__ == "__main__":
    main()
