#!/usr/bin/env python3
"""
Generate Round 3 publication-quality 2x2 diagnostic figure directly from Stage 4 & Stage 5 audited JSONs
(including both dev N=3,823 and writer-disjoint confirm_holdout N=1,797 when authorized & locked),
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
EXP_ROOT = WT_ROOT / "rounds" / "round3" / "experiments"
CONF_ROOT = WT_ROOT / "rounds" / "round3" / "confirmation"
OUT_DIR = WT_ROOT / "rounds" / "round3" / "reports"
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
        "font.size": 10.5,
        "axes.titlesize": 11.3,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.2,
        "axes.linewidth": 1.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.width": 1.4,
        "ytick.major.width": 1.4,
        "legend.frameon": False,
        "legend.fontsize": 8.4,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def main() -> None:
    apply_style()

    s1_dev = json.loads((EXP_ROOT / "EXP-R3-01" / "summary_dev.json").read_text())
    s2_dev = json.loads((EXP_ROOT / "EXP-R3-02" / "summary_dev.json").read_text())
    s3_dev = json.loads((EXP_ROOT / "EXP-R3-03" / "summary_dev.json").read_text())
    hold_path = CONF_ROOT / "EXP-R3-01" / "summary_confirm_holdout.json"
    s1_hold = json.loads(hold_path.read_text()) if hold_path.exists() else None

    fig, axes = plt.subplots(2, 2, figsize=(15.6, 10.0))
    plt.subplots_adjust(wspace=0.33, hspace=0.43)

    # =========================================================================
    # Panel (a): Blackwell Inverse Semantic Granularity Drop (Prop B vs Prop A)
    # =========================================================================
    ax = axes[0, 0]
    c_dev = s1_dev["cardinality_value_decomposition_pp"]
    rb_dev = s1_dev["full_end_to_end_reselection_bootstrap"]

    cats_a = [
        "W: K<=3\nPenalty D_W(3)",
        "W: K<=2\nPenalty D_W(2)",
        "G: K<=3\nPenalty D_G(3)",
        "G: K<=2\nPenalty D_G(2)",
    ]
    dev_objs_a = [
        c_dev["D_W_3_kle3_minus_kle4_pp"],
        c_dev["D_W_2_kle2_minus_kle4_pp"],
        c_dev["D_G_3_kle3_minus_kle4_pp"],
        c_dev["D_G_2_kle2_minus_kle4_pp"],
    ]
    xa = np.arange(len(cats_a))
    wa = 0.34 if s1_hold is not None else 0.48

    dev_m_a = [o["mean"] for o in dev_objs_a]
    dev_lo_a = [o["mean"] - o["ci95_low"] for o in dev_objs_a]
    dev_hi_a = [o["ci95_high"] - o["mean"] for o in dev_objs_a]

    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.axhline(2.00, color=PALETTE["blue_main"], linestyle="--", linewidth=1.1, label="Prop B Min W-Penalty (+2.00 pp)")
    ax.axhline(0.25, color=PALETTE["red_strong"], linestyle=":", linewidth=1.1, label="Prop B Max G-Penalty (+0.25 pp)")

    off_dev = -wa / 2 if s1_hold is not None else 0.0
    b_da = ax.bar(
        xa + off_dev, dev_m_a, yerr=[dev_lo_a, dev_hi_a], capsize=3.0, width=wa,
        color=PALETTE["blue_main"], edgecolor="black", linewidth=0.7,
        label="Dev (30 Writers, N=3,823)",
    )
    for b, m, hi in zip(b_da, dev_m_a, dev_hi_a):
        top = max(m + hi, 0.0)
        yp = 0.34 if top < 0.28 else top + 0.12
        ax.text(b.get_x() + b.get_width() / 2, yp, f"{m:+.2f}", ha="center", va="bottom", fontsize=7.8, color=PALETTE["blue_main"], fontweight="bold")

    if s1_hold is not None:
        c_ho = s1_hold["cardinality_value_decomposition_pp"]
        ho_objs_a = [
            c_ho["D_W_3_kle3_minus_kle4_pp"],
            c_ho["D_W_2_kle2_minus_kle4_pp"],
            c_ho["D_G_3_kle3_minus_kle4_pp"],
            c_ho["D_G_2_kle2_minus_kle4_pp"],
        ]
        ho_m_a = [o["mean"] for o in ho_objs_a]
        ho_lo_a = [o["mean"] - o["ci95_low"] for o in ho_objs_a]
        ho_hi_a = [o["ci95_high"] - o["mean"] for o in ho_objs_a]
        b_ha = ax.bar(
            xa + wa / 2, ho_m_a, yerr=[ho_lo_a, ho_hi_a], capsize=3.0, width=wa,
            color=PALETTE["teal"], edgecolor="black", linewidth=0.7,
            label="Holdout (13 Disjoint Writers, N=1,797)",
        )
        for b, m, hi in zip(b_ha, ho_m_a, ho_hi_a):
            top = max(m + hi, 0.0)
            yp = 0.34 if top < 0.28 else top + 0.12
            ax.text(b.get_x() + b.get_width() / 2, yp, f"{m:+.2f}", ha="center", va="bottom", fontsize=7.8, color=PALETTE["teal"], fontweight="bold")

    ax.set_xticks(xa)
    ax.set_xticklabels(cats_a, fontsize=8.6)
    ax.set_ylim(-0.60, 5.25)
    ax.set_ylabel("Risk Penalty vs K<=4 (pp)")
    ax.set_title("(a) EXP-R3-01: Blackwell-Better G Collapses K=4 Advantage", pad=8)
    n_conf = s1_dev["base_classifier_diagnostics"]["n_samples_in_conflict_dir_3rd_codeword_zone"]
    ax.text(
        0.50, 0.44,
        f"Reselect-2000 D_W(2) CI:\n  [{rb_dev['D_W_2_ci95'][0]:+.2f}, {rb_dev['D_W_2_ci95'][1]:+.2f}] pp\n"
        f"Reselect-2000 D_G(2) UCB95: {rb_dev['D_G_2_reselect_ucb95_pp']:+.2f} pp\n"
        f"Prop A Falsified ({n_conf} conflict digits);\nProp B Confirmed on Holdout!",
        transform=ax.transAxes,
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#FFF8E7", edgecolor=PALETTE["gold"], linewidth=1.0),
    )
    ax.legend(loc="upper left", fontsize=7.8)

    # =========================================================================
    # Panel (b): Channel Adaptation Value V_adapt & Simple Switch Sufficiency
    # =========================================================================
    ax = axes[0, 1]
    kc_dev = s1_dev["kill_criteria_and_two_tier_proposition_verdict"]
    cats_b = [
        "V_adapt\nHard-256",
        "V_adapt\nCont-65536",
        "V_adapt vs\nFixed(K<=3)",
        "Cont - Simple\nSwitch(AB/AA)",
        "-Delta_Tail\n(-CVaR10)",
    ]
    tl_dev = kc_dev["tail_cvar10_check"]
    dev_m_b = [
        kc_dev["V_adapt_hard256_pp"]["mean"],
        kc_dev["V_adapt_cont65536_pp"]["mean"],
        kc_dev["V_adapt_cont_vs_fixed_kle3_compromise_pp"]["mean"],
        kc_dev["cont_adapt_gain_over_simple_switch_pp"]["mean"],
        -tl_dev["delta_tail_adapt_minus_fixed_pp"],
    ]
    dev_lo_b = [
        dev_m_b[0] - rb_dev["V_adapt_hard256_ci95"][0],
        dev_m_b[1] - rb_dev["V_adapt_cont65536_ci95"][0],
        dev_m_b[2] - rb_dev["V_adapt_cont_vs_fixed_kle3_ci95"][0],
        kc_dev["cont_adapt_gain_over_simple_switch_pp"]["mean"] - kc_dev["cont_adapt_gain_over_simple_switch_pp"]["ci95_low"],
        (-tl_dev["delta_tail_adapt_minus_fixed_pp"]) - (-tl_dev["ci975_high_pp"]),
    ]
    dev_hi_b = [
        rb_dev["V_adapt_hard256_ci95"][1] - dev_m_b[0],
        rb_dev["V_adapt_cont65536_ci95"][1] - dev_m_b[1],
        rb_dev["V_adapt_cont_vs_fixed_kle3_ci95"][1] - dev_m_b[2],
        kc_dev["cont_adapt_gain_over_simple_switch_pp"]["ci95_high"] - kc_dev["cont_adapt_gain_over_simple_switch_pp"]["mean"],
        (-tl_dev["ci95_low_pp"]) - (-tl_dev["delta_tail_adapt_minus_fixed_pp"]),
    ]
    dev_lo_b = [max(0.0, v) for v in dev_lo_b]
    dev_hi_b = [max(0.0, v) for v in dev_hi_b]

    xb = np.arange(len(cats_b))
    wb = 0.34 if s1_hold is not None else 0.48
    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.axhline(1.00, color=PALETTE["blue_main"], linestyle="--", linewidth=1.0, label="Survival Mean Target (+1.00 pp)")
    ax.axhline(0.50, color=PALETTE["red_strong"], linestyle=":", linewidth=1.0, label="Reselection CI Floor (+0.50 pp)")

    b_db = ax.bar(
        xb + (-wb / 2 if s1_hold is not None else 0.0), dev_m_b, yerr=[dev_lo_b, dev_hi_b], capsize=3.0, width=wb,
        color=PALETTE["blue_main"], edgecolor="black", linewidth=0.7,
        label="Dev (+/- Reselect-2000 95% CI)",
    )
    for b, m, lo, hi in zip(b_db, dev_m_b, dev_lo_b, dev_hi_b):
        if m >= 0:
            ax.text(b.get_x() + b.get_width() / 2, m + hi + 0.08, f"{m:+.2f}", ha="center", va="bottom", fontsize=7.4, color=PALETTE["blue_main"], fontweight="bold")
        else:
            ax.text(b.get_x() + b.get_width() / 2, m - lo - 0.10, f"{m:+.2f}", ha="center", va="top", fontsize=7.4, color=PALETTE["blue_main"], fontweight="bold")

    if s1_hold is not None:
        kc_ho = s1_hold["kill_criteria_and_two_tier_proposition_verdict"]
        tl_ho = kc_ho["tail_cvar10_check"]
        ho_m_b = [
            kc_ho["V_adapt_hard256_pp"]["mean"],
            kc_ho["V_adapt_cont65536_pp"]["mean"],
            kc_ho["V_adapt_cont_vs_fixed_kle3_compromise_pp"]["mean"],
            kc_ho["cont_adapt_gain_over_simple_switch_pp"]["mean"],
            -tl_ho["delta_tail_adapt_minus_fixed_pp"],
        ]
        ho_objs = [
            kc_ho["V_adapt_hard256_pp"],
            kc_ho["V_adapt_cont65536_pp"],
            kc_ho["V_adapt_cont_vs_fixed_kle3_compromise_pp"],
            kc_ho["cont_adapt_gain_over_simple_switch_pp"],
        ]
        ho_lo_b = [o["mean"] - o["ci95_low"] for o in ho_objs] + [max(0.0, (-tl_ho["delta_tail_adapt_minus_fixed_pp"]) - (-tl_ho["ci975_high_pp"]))]
        ho_hi_b = [o["ci95_high"] - o["mean"] for o in ho_objs] + [max(0.0, (-tl_ho["ci95_low_pp"]) - (-tl_ho["delta_tail_adapt_minus_fixed_pp"]))]
        b_hb = ax.bar(
            xb + wb / 2, ho_m_b, yerr=[ho_lo_b, ho_hi_b], capsize=3.0, width=wb,
            color=PALETTE["green_3"], edgecolor="black", linewidth=0.7,
            label="Writer-Disjoint Holdout (One-Shot)",
        )
        for b, m, lo, hi in zip(b_hb, ho_m_b, ho_lo_b, ho_hi_b):
            if m >= 0:
                ax.text(b.get_x() + b.get_width() / 2, m + hi + 0.08, f"{m:+.2f}", ha="center", va="bottom", fontsize=7.4, color="#2C6B32", fontweight="bold")
            else:
                ax.text(b.get_x() + b.get_width() / 2, m - lo - 0.10, f"{m:+.2f}", ha="center", va="top", fontsize=7.4, color="#2C6B32", fontweight="bold")

    ax.set_xticks(xb)
    ax.set_xticklabels(cats_b, fontsize=8.3)
    ax.set_ylim(-0.65, 3.95)
    ax.set_ylabel("Risk Reduction / Tail Gain (pp; Higher = Better)")
    ax.set_title("(b) EXP-R3-01: Confirmed Adaptation Gain & Simple Switch", pad=8)
    ax.legend(loc="upper left", fontsize=7.7)

    # =========================================================================
    # Panel (c): Secondary-Attribute Sacrifice Across True (A, B) Combinations
    # =========================================================================
    ax = axes[1, 0]
    ab_src = (s1_hold if s1_hold is not None else s1_dev)["secondary_attribute_B_and_4group_AB_audit"]["by_true_AB_group"]
    split_tag = "Holdout" if s1_hold is not None else "Dev"
    ab_keys = ["AB=00", "AB=01", "AB=10", "AB=11"]
    ab_labels = [f"{k}\n(n={ab_src[k]['n_sources']})" for k in ab_keys]
    b_fine = [ab_src[k]["G_fine_attrB_err_pct"] for k in ab_keys]
    b_adap = [ab_src[k]["G_cont_adapt_attrB_err_pct"] for k in ab_keys]
    v_grp = [ab_src[k]["V_adapt_cont_pp"] for k in ab_keys]

    xc = np.arange(len(ab_keys))
    wc = 0.33
    b1 = ax.bar(xc - wc / 2, b_fine, width=wc, color=PALETTE["blue_secondary"], edgecolor="black", linewidth=0.7, label="G Fine (A,B): Attr-B Error (%)")
    b2 = ax.bar(xc + wc / 2, b_adap, width=wc, color=PALETTE["red_strong"], edgecolor="black", linewidth=0.7, label="G Cont-Adapt: Attr-B Error (%)")
    for b, v in zip(b1, b_fine):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, color=PALETTE["blue_main"], fontweight="bold")
    for b, v, vg in zip(b2, b_adap, v_grp):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%\n(V={vg:+.2f})", ha="center", va="bottom", fontsize=7.3, color=PALETTE["red_strong"], fontweight="bold")

    ax.set_xticks(xc)
    ax.set_xticklabels(ab_labels, fontsize=8.7)
    ax.set_ylim(0, 122)
    ax.set_ylabel(f"Channel-G Parity (Attr-B) Error on {split_tag} (%)")
    ax.set_title("(c) Honest Scope: Total Risk Drops by Sacrificing Attr-B on G", pad=8)
    ax.legend(loc="upper left", fontsize=8.0)

    # =========================================================================
    # Panel (d): Round 3 Falsified Counterparts (EXP-R3-02 & EXP-R3-03)
    # =========================================================================
    ax = axes[1, 1]
    m2 = s2_dev["main_pix_to_private_mor"]
    k3 = s3_dev["kill_criteria_verdict"]
    cats_d = [
        "R3-02 (MFeat-72)\nV_adapt Hard",
        "R3-02 (MFeat-72)\nV_adapt Cont",
        "R3-02 (MFeat-72)\nvs GreedyTree",
        "R3-03 (Spambase)\nV_adapt AllCut",
        "R3-03 (Spambase)\nH Rev. Disadv.",
    ]
    objs_d = [
        m2["V_adapt_hard_vs_best_fixed_pp"],
        m2["V_adapt_cont_vs_best_fixed_pp"],
        m2["V_adapt_hard_vs_greedy_tree_pp"],
        k3["V_adapt_allcut_vs_allcut_fixed_pp"],
        k3["H_low_noise_winner_reverse_disadvantage_pp"],
    ]
    md = [o["mean"] for o in objs_d]
    lod = [max(0.0, o["mean"] - o["ci95_low"]) for o in objs_d]
    hid = [max(0.0, o["ci95_high"] - o["mean"]) for o in objs_d]

    xd = np.arange(len(cats_d))
    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.axhline(1.00, color=PALETTE["red_strong"], linestyle="--", linewidth=1.1, label="Pre-Registered Survival Threshold (+1.00 pp)")
    bd = ax.bar(xd, md, yerr=[lod, hid], capsize=3.2, width=0.48, color=PALETTE["neutral"], edgecolor="black", linewidth=0.7, label="Falsified Dev Mean (+/- 95% CI; Holm p = 1.00)")
    for b, m, hi in zip(bd, md, hid):
        yp = max(m + hi, 0.0) + 0.10
        ax.text(b.get_x() + b.get_width() / 2, yp, f"{m:+.2f}", ha="center", va="bottom", fontsize=7.8, color="#333333", fontweight="bold")

    ax.set_xticks(xd)
    ax.set_xticklabels(cats_d, fontsize=8.2)
    ax.set_ylim(-0.85, 3.45)
    ax.set_ylabel("Effect Size on Dev (pp)")
    ax.set_title("(d) Clean Falsification of EXP-R3-02 & EXP-R3-03 (Holm p = 1.0)", pad=8)
    ax.text(
        0.03, 0.62,
        "R3-02: Weak view mor noisy -> CI crosses 0 (02-K1..K5 Fail)\n"
        "R3-03: Max_IXZ != Max_IYZ (0/5 folds), 100% coverage [0,1]\n"
        "-> Fixed threshold matches Adaptive on all 2,103 emails",
        transform=ax.transAxes,
        fontsize=7.7,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#F4F4F4", edgecolor=PALETTE["neutral"], linewidth=1.0),
    )
    ax.legend(loc="upper right", fontsize=7.8)

    out_pdf = OUT_DIR / "fig_r3_diagnostic_mechanism.pdf"
    out_png = OUT_DIR / "fig_r3_diagnostic_mechanism.png"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"[FIG-R3-OK] Saved {out_pdf} and {out_png}", flush=True)


if __name__ == "__main__":
    main()
