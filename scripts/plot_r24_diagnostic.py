#!/usr/bin/env python3
"""Render Round 24 publication-grade 4-panel diagnostic mechanism figure
(`rounds/round24/reports/fig_r24_diagnostic_mechanism.{pdf,png}`) following `scientific-figure-making`
conventions (PALETTE, top/right spines off, frameless legends, vector PDF + 300-DPI PNG).

Panels:
  (a) Track N (`EXP-R24-01` Track A): Exact 16-code information-regret boundary (`3*r0 + r1 >= 3/8`,
      minimax zero-error regret `3/8 = 0.375`, `P1_ZeroRegret_XORProbe` `r0 = eps/2`) & natural cross-view
      correlation passive KL leakage curve `I_passive(rho)` vs active `XOR` KL divergence.
  (b) Track N (`EXP-R24-01` Track B): Real zero-exposure multi-view streaming verification on gene-locus-disjoint
      `UCI Splice #69` (`val=32` episodes, `B0 79.7% -> P1 95.3%` upgrade ID, net `+0.28 pp`) vs patient-disjoint
      `UCI Parkinsons #189` (`val=28` episodes / `14` patients, `rho=-0.304`, net `-2.20 pp`).
  (c) Track FU-2 (`EXP-R24-02`): Matched-budget (`2-bit` prefix -> `4-bit` total, `lambda=0.5`) progressive
      head-to-head (`UB_Sep_Exact1820` vs `P2_RunnerUpTree` vs `KB2_Top1Perm_ExactMILP` [0 gap] vs `C2_GO_OAE_WCIB`)
      and 4-way error decomposition across zero-exposure `20 Newsgroups` & `TREC-50` (`CLIP` & `SigLIP2`).
  (d) Track FU-2 (`EXP-R24-02`): Calibration-only cross-coarse runner-up mass `A_cross(cal)` predicting unseen
      `val` prefix structural loss `G_struct` across all 12 zero-exposure suites + `K=38` HiGHS LP bound &
      pre-parse whitelisted `ImageNet-16H` dual-ballot evaluation-bias diagnostic.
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
            "font.size": 10.2,
            "axes.titlesize": 10.9,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.9,
            "axes.linewidth": 1.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 8.9,
            "ytick.labelsize": 8.9,
            "xtick.major.width": 1.25,
            "ytick.major.width": 1.25,
            "legend.frameon": False,
            "legend.fontsize": 8.2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def main() -> None:
    apply_publication_style()

    s01_dir = REPO_ROOT / "rounds/round24/experiments/exp_r24_01_upgrade_switch_identifiability"
    s02_dir = REPO_ROOT / "rounds/round24/experiments/exp_r24_02_progressive_runnerup_decomposition"
    s01 = json.loads((s01_dir / "summary_dev.json").read_text(encoding="utf-8"))
    s02 = json.loads((s02_dir / "summary_dev.json").read_text(encoding="utf-8"))

    # Read EXP-R24-01 Track A correlation leakage CSV
    corr_rows = []
    with (s01_dir / "track_a_sprt_and_corr_leakage_dev.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["row_kind"] == "CORRELATION_LEAKAGE_CURVE":
                corr_rows.append(row)
    corr_rows.sort(key=lambda r: float(r["feature_corr_rho"]))

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.6))
    fig.subplots_adjust(hspace=0.37, wspace=0.25, left=0.065, right=0.98, top=0.915, bottom=0.09)
    fig.suptitle(
        "Round 24 Diagnostic Mechanisms: Upgrade Switch Identifiability (Track N) & Progressive Runner-Up Decomposition (Track FU-2)",
        fontsize=12.3,
        fontweight="bold",
        y=0.972,
    )

    # -------------------------------------------------------------------------
    # Panel (a): EXP-R24-01 Track A — Correlation Leakage vs Parity Probe Info
    # -------------------------------------------------------------------------
    ax_a = axes[0, 0]
    rhos = np.array([float(r["feature_corr_rho"]) for r in corr_rows])
    kl_pass = np.array([float(r["passive_kl01_nats"]) for r in corr_rows])
    kl_xor = np.array([float(r["active_xor_kl01_nats"]) for r in corr_rows])

    ax_a.plot(
        rhos,
        kl_pass,
        marker="o",
        lw=2.4,
        ms=6.2,
        color=PALETTE["red_strong"],
        label="Passive old log $f_{\\mathrm{old}}=A$ KL ($0.000$ at $\\rho=0$)",
    )
    ax_a.fill_between(rhos, 0.0, kl_pass, color=PALETTE["red_2"], alpha=0.22)
    ax_a.plot(
        rhos,
        kl_xor,
        marker="^",
        ls="--",
        lw=2.2,
        ms=6.2,
        color=PALETTE["blue_main"],
        label="Active parity probe $f_{\\oplus}=A\\oplus B$ KL ($r_0=\\varepsilon/2=0.025$)",
    )

    sp_rho = abs(float(s01["track_b_datasets"]["UCI_Splice_69"]["natural_cross_view_corr_q1_q2_fit"]))
    pk_rho = abs(float(s01["track_b_datasets"]["UCI_Parkinsons_189"]["natural_cross_view_corr_q1_q2_fit"]))
    ax_a.axvline(sp_rho, ls=":", lw=1.5, color=PALETTE["teal"], label=f"Splice #69 $|\\hat{{\\rho}}|\\!={sp_rho:.3f}$ (EI window + cond. shift)")
    ax_a.axvline(pk_rho, ls="-.", lw=1.5, color=PALETTE["amber"], label=f"Parkinsons #189 $|\\hat{{\\rho}}|\\!={pk_rho:.3f}$ (Jitter-Shimmer)")

    ax_a.annotate(
        "Exact TV = 0 blindness at $\\rho=0$\nMinimax 0-err regret $3/8 = 0.375$",
        xy=(0.0, 0.0),
        xytext=(0.10, 0.14),
        fontsize=8.1,
        color=PALETTE["red_strong"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["red_strong"], "lw": 1.15},
    )
    ax_a.set_xlabel("Cross-View Binary Cue Correlation Magnitude $|\\rho|$ ($\\varepsilon=0.05$)")
    ax_a.set_ylabel("Per-Step Upgrade Discrimination KL (nats)")
    ax_a.set_title("(a) Track N Theory: Zero-Regret Parity Probe vs Correlation Leakage")
    ax_a.set_xlim(-0.025, 0.73)
    ax_a.set_ylim(-0.02, max(float(np.max(kl_xor)), 0.42) * 1.44)
    ax_a.legend(loc="upper left", fontsize=7.8)

    # -------------------------------------------------------------------------
    # Panel (b): EXP-R24-01 Track B — Splice #69 vs Parkinsons #189 Streams
    # -------------------------------------------------------------------------
    ax_b = axes[0, 1]
    sp_m = s01["track_b_datasets"]["UCI_Splice_69"]["val_means"]
    pk_m = s01["track_b_datasets"]["UCI_Parkinsons_189"]["val_means"]
    b_schemes = [
        ("Static\nKeepOld", "acc_dual_static_keep_old_pct", None, PALETTE["neutral"]),
        ("B0 Passive\nLogLLR", "acc_dual_b0_passive_llr_pct", "ident_acc_b0_passive_pct", PALETTE["red_strong"]),
        ("C1 Naive\nAltProbe", "acc_dual_c1_naive_alt_pct", None, PALETTE["amber"]),
        ("P1 Parity\nXORProbe", "acc_dual_p1_xor_probe_pct", "ident_acc_p1_xor_probe_pct", PALETTE["blue_main"]),
        ("KB1 Minimax\nMixProbe", "acc_dual_kb1_minimax_mix_pct", "ident_acc_kb1_minimax_mix_pct", PALETTE["teal"]),
        ("UB Full\n2-Bit", "acc_dual_ub_full2bit_pct", None, PALETTE["green_3"]),
    ]
    xb = np.arange(len(b_schemes))
    w_b = 0.36
    sp_vals = [float(sp_m[k]) for _, k, _, _ in b_schemes]
    pk_vals = [float(pk_m[k]) for _, k, _, _ in b_schemes]
    rects_sp = ax_b.bar(
        xb - 0.5 * w_b,
        sp_vals,
        width=w_b * 0.93,
        color=PALETTE["blue_main"],
        label="UCI Splice #69 (32 locus-disjoint eps: P1-B0=+0.28 pp, ID 79.7->95.3%)",
    )
    rects_pk = ax_b.bar(
        xb + 0.5 * w_b,
        pk_vals,
        width=w_b * 0.93,
        color=PALETTE["amber"],
        label="UCI Parkinsons #189 (28 eps / 14 pts: P1-B0=-2.20 pp, ID 62.5->75.0%)",
    )
    for r, (_, _, id_k, _) in zip(rects_sp, b_schemes):
        h = r.get_height()
        lbl_txt = f"{h:.1f}" if id_k is None else f"{h:.1f}\n({float(sp_m[id_k]):.0f}%)"
        ax_b.text(r.get_x() + 0.5 * r.get_width(), h + 0.45, lbl_txt, ha="center", va="bottom", fontsize=7.1, color=PALETTE["blue_main"])
    for r, (_, _, id_k, _) in zip(rects_pk, b_schemes):
        h = r.get_height()
        lbl_txt = f"{h:.1f}" if id_k is None else f"{h:.1f}\n({float(pk_m[id_k]):.0f}%)"
        ax_b.text(r.get_x() + 0.5 * r.get_width(), h + 0.45, lbl_txt, ha="center", va="bottom", fontsize=7.1, color="#8C4A08")

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([lbl for lbl, _, _, _ in b_schemes], fontsize=8.1)
    ax_b.set_ylabel("Dual-World Task Accuracy % (top: Upgrade ID %)")
    ax_b.set_title("(b) Track N Real Streams: Label-Conditioned & Feature Leakage Boundary")
    ax_b.set_ylim(45.0, max(max(sp_vals), max(pk_vals)) + 11.5)
    ax_b.legend(loc="upper left", fontsize=7.7)

    # -------------------------------------------------------------------------
    # Panel (c): EXP-R24-02 — Matched-Budget Progressive Head-to-Head (Zero-Exp)
    # -------------------------------------------------------------------------
    ax_c = axes[1, 0]
    ze = s02["zero_exposure_16class_suites"]
    c_suites = [
        (f"20NG HighAmbig\n(CLIP, n={int(ze['20NG_HighAmbig16_CLIP']['n_val_samples'])})", "20NG_HighAmbig16_CLIP"),
        (f"20NG LowAmbig\n(CLIP, n={int(ze['20NG_LowAmbig16_CLIP']['n_val_samples'])})", "20NG_LowAmbig16_CLIP"),
        (f"TREC Hier16\n(CLIP, n={int(ze['TREC_Hier16_CLIP']['n_val_samples'])})", "TREC_Hier16_CLIP"),
        (f"20NG HighAmbig\n(SigLIP2, n={int(ze['20NG_HighAmbig16_SigLIP2']['n_val_samples'])})", "20NG_HighAmbig16_SigLIP2"),
        (f"TREC Hier16\n(SigLIP2, n={int(ze['TREC_Hier16_SigLIP2']['n_val_samples'])})", "TREC_Hier16_SigLIP2"),
    ]
    c_methods = [
        ("UB_Sep (Exact 1820)", "u_ub_sep_pct", PALETTE["green_3"]),
        ("P2_RunnerUpTree", "u_p2_runnerup_tree_pct", PALETTE["blue_main"]),
        ("KB2_Top1ExactMILP", "u_kb2_exact_milp_pct", PALETTE["red_strong"]),
        ("C2_GO_OAE_WCIB", "u_c2_go_oae_wcib_pct", PALETTE["violet"]),
    ]
    xc = np.arange(len(c_suites))
    w_c = 0.19
    all_c_vals = []
    for idx_m, (m_lbl, m_key, m_col) in enumerate(c_methods):
        vals = [float(ze[s_key]["val_means"].get(m_key, ze[s_key]["val_means"][m_key])) for _, s_key in c_suites]
        all_c_vals.extend(vals)
        offs = xc + (idx_m - 1.5) * w_c
        bars = ax_c.bar(offs, vals, width=w_c * 0.92, color=m_col, label=m_lbl, edgecolor="white", linewidth=0.6)
        for br, v in zip(bars, vals):
            ax_c.text(br.get_x() + 0.5 * br.get_width(), v + 0.4, f"{v:.1f}", ha="center", va="bottom", fontsize=6.9, rotation=90)

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([lbl for lbl, _ in c_suites], fontsize=7.9)
    ax_c.set_ylabel("True-Label Progressive Utility % ($2\\to 4$ bit, $\\lambda=0.5$)")
    ax_c.set_title("(c) Track FU-2: Zero-Exposure Progressive Utility & Exact MILP Baseline")
    ax_c.set_ylim(max(0.0, min(all_c_vals) - 8.0), min(104.0, max(all_c_vals) + 11.5))
    ax_c.legend(loc="upper right", ncol=2, fontsize=7.7)

    # -------------------------------------------------------------------------
    # Panel (d): EXP-R24-02 — Cal Cross-Coarse Ambiguity vs Val Structural Gap
    # -------------------------------------------------------------------------
    ax_d = axes[1, 1]
    pts_20ng_x, pts_20ng_y, pts_20ng_lbl = [], [], []
    pts_trec_x, pts_trec_y = [], []
    pts_sens_x, pts_sens_y = [], []
    for sid_k, sv in ze.items():
        cm = 100.0 * float(sv["cal_ambiguity_diagnostics"]["cal_cross_coarse_runnerup_mass"])
        gs = float(sv["val_means"]["g_struct_pp"])
        if sid_k.startswith("20NG_"):
            pts_20ng_x.append(cm)
            pts_20ng_y.append(gs)
            pts_20ng_lbl.append(sid_k.replace("20NG_", "").replace("16_", " "))
        elif sid_k.startswith("TREC_Hier16"):
            pts_trec_x.append(cm)
            pts_trec_y.append(gs)
        else:
            pts_sens_x.append(cm)
            pts_sens_y.append(gs)

    ax_d.scatter(pts_20ng_x, pts_20ng_y, s=68, marker="o", color=PALETTE["blue_main"], label="20 Newsgroups High/Low (CLIP & SigLIP2)")
    ax_d.scatter(pts_trec_x, pts_trec_y, s=72, marker="^", color=PALETTE["red_strong"], label="TREC-50 Primary Hier16 (CLIP & SigLIP2)")
    ax_d.scatter(pts_sens_x, pts_sens_y, s=48, marker="s", color=PALETTE["teal"], alpha=0.85, label="TREC-50 6 Fit-Locked 16-Class Subsets")

    all_x = np.array(pts_20ng_x + pts_trec_x + pts_sens_x)
    all_y = np.array(pts_20ng_y + pts_trec_y + pts_sens_y)
    if all_x.size >= 3 and np.std(all_x) > 1e-9:
        coef = np.polyfit(all_x, all_y, 1)
        xs_line = np.linspace(float(np.min(all_x)) * 0.92, float(np.max(all_x)) * 1.05, 50)
        ax_d.plot(xs_line, coef[0] * xs_line + coef[1], ls="--", lw=1.5, color=PALETTE["violet"], alpha=0.8)

    for xi, yi, lb in zip(pts_20ng_x, pts_20ng_y, pts_20ng_lbl):
        ax_d.annotate(lb, (xi, yi), textcoords="offset points", xytext=(4, 4), fontsize=7.2, color=PALETTE["blue_main"])

    from scipy.stats import spearmanr

    cal_cm_all = [float(sv["cal_ambiguity_diagnostics"]["cal_cross_coarse_runnerup_mass"]) for sv in ze.values()]
    val_gs_all = [float(sv["val_means"]["g_struct_pp"]) for sv in ze.values()]
    rho_res = spearmanr(cal_cm_all, val_gs_all)
    rho_s = float(s02["confirmatory_statistical_contrasts"].get("G4_cal_to_val_spearman_rho", rho_res.statistic))
    p_s = float(s02["confirmatory_statistical_contrasts"].get("G4_cal_to_val_spearman_p", rho_res.pvalue))
    lp38 = s02["trec_large_alphabet_k38_lp_certified"]
    in16_h110 = s02["quarantined_imagenet16h_dev_diagnostic"]["human_dual_ballot"]["human_dual_ballot_110deg"]
    box_txt = (
        f"12 Zero-Exp Suites Spearman $\\rho_s = {rho_s:.3f}$ ($p = {p_s:.3g}$)\n"
        f"TREC $K=38$ ($3\\to 6$b): HiGHS LP gap $= {float(lp38['fitcal_stage1_certified_duality_gap_pp']):.3f}$ pp,\n"
        f"  val $G_{{\\mathrm{{struct}}}} = {float(lp38['val_g_struct_pp']):.2f}$ pp, $P2-KB2 = {float(lp38['val_g_runnerup_over_kb2_pp']):+.2f}$ pp\n"
        f"Quarantined ImageNet-16H $110^\\circ$ Dual-Ballot ($n=211$):\n"
        f"  Self $P2-KB2 = {float(in16_h110['self_runnerup_over_kb2_pp']):+.2f}$ pp vs Ballot-B ${float(in16_h110['g_runnerup_over_kb2_indep_pp']):+.2f}$ pp"
    )
    ax_d.text(
        0.03,
        0.96,
        box_txt,
        transform=ax_d.transAxes,
        va="top",
        ha="left",
        fontsize=7.55,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F7F9FC", "edgecolor": "#C7D2E0", "alpha": 0.94},
    )

    ax_d.set_xlabel("Calibration Cross-Coarse Runner-Up Mass $\\mathcal{A}_{\\mathrm{cross}}(\\mathrm{cal})$ (%)")
    ax_d.set_ylabel("Unseen Validation Prefix Structural Loss $G_{\\mathrm{struct}}$ (pp)")
    ax_d.set_title("(d) Track FU-2: Cal-to-Val Structural Loss Prediction & K=38 LP Bound")
    y_span = max(0.5, float(np.max(all_y) - np.min(all_y)))
    ax_d.set_ylim(min(-0.2, float(np.min(all_y)) - 0.15 * y_span), float(np.max(all_y)) + 0.62 * y_span)
    ax_d.legend(loc="lower right", fontsize=7.6)

    out_pdf = REPO_ROOT / "rounds/round24/reports/fig_r24_diagnostic_mechanism.pdf"
    out_png = REPO_ROOT / "rounds/round24/reports/fig_r24_diagnostic_mechanism.png"
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(out_png, format="png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("R24_DIAGNOSTIC_FIGURE_RENDERED_OK", out_pdf.stat().st_size, out_png.stat().st_size)


if __name__ == "__main__":
    main()
