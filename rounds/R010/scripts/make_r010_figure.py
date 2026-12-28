#!/usr/bin/env python3
"""Publication-ready 4-panel diagnostic figure for Round R010.

Follows scientific-figure-making conventions (PALETTE, top/right spines off, frameless
legends, high-DPI PNG + vector PDF export via Agg backend). Reads strictly from
repository-relative CSV/JSON artifacts with zero private paths.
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
    "green_2": "#AADCA9",
    "green_3": "#58A55C",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral": "#B8B8B8",
    "teal": "#2F8590",
    "violet": "#8B4583",
    "amber": "#C97A10",
}


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "font.size": 10.2,
            "axes.titlesize": 10.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.2,
            "axes.linewidth": 1.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 9.3,
            "ytick.labelsize": 9.3,
            "legend.frameon": False,
            "legend.fontsize": 8.3,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    apply_style()
    round_dir = Path(__file__).resolve().parents[1]
    exp1_res = round_dir / "exp1_renewal_survival_sleep_memory" / "results"
    exp2_res = round_dir / "exp2_anonymous_auditory_binding_quotient" / "results"
    out_dir = round_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    age_rows = load_csv(exp1_res / "age_decay_curves.csv")
    exp1_sum = json.loads((exp1_res / "dev_summary.json").read_text(encoding="utf-8"))
    sig_rows = load_csv(exp2_res / "signature_rate_curve.csv")
    exp2_sum = json.loads((exp2_res / "dev_summary.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.8))
    fig.subplots_adjust(left=0.062, right=0.985, top=0.905, bottom=0.075, wspace=0.22, hspace=0.33)
    fig.suptitle(
        "R010 Cross-Domain Mechanism Falsification: Positive-Cone Sleep Persistence (DS-039) & Zero-Byte Auditory Binding (DS-040)",
        fontsize=12.4,
        fontweight="bold",
        y=0.968,
    )

    # ---------------- Panel (A): R010-EXP1 Outage-Age Brier Decay (64 B, Mixture) ----------------
    ax = axes[0, 0]
    ages = np.arange(8)

    def get_age_series(method: str, budget: str = "64", channel: str = "Mixture", col: str = "Brier") -> np.ndarray:
        vals = [
            float(r[col])
            for r in sorted(
                (r for r in age_rows if r["budget_B"] == budget and r["channel"] == channel and r["method"] == method),
                key=lambda x: int(x["age"]),
            )
        ]
        return np.array(vals)

    bs_fast = get_age_series("PureFast_F")
    bs_slow = get_age_series("PureSlow_L")
    bs_marg = get_age_series("Quantized_Marginal_HorizonTable")
    bs_klt = get_age_series("Fixed_Continuous_KLT_AR")
    bs_learn = get_age_series("CSIAware_Learned_JointPath")
    bs_hsmm = get_age_series("Classical_HSMM_CSIAware")

    ax.fill_between(
        ages,
        bs_fast,
        bs_slow,
        color=PALETTE["green_2"],
        alpha=0.38,
        label="Fast dominance gap d(h) > 0 (all h)",
    )
    ax.plot(ages, bs_fast, "-o", color=PALETTE["teal"], lw=2.1, ms=5, label="PureFast_F (LP hull winner, 64 B)")
    ax.plot(ages, bs_slow, "--s", color=PALETTE["amber"], lw=1.9, ms=4.8, label="PureSlow_L (no crossover)")
    ax.plot(ages, bs_marg, "-^", color=PALETTE["green_3"], lw=1.9, ms=5, label="Quantized_Marginal_Table")
    ax.plot(ages, bs_klt, "-d", color=PALETTE["violet"], lw=1.8, ms=4.8, label="Fixed_Continuous_KLT_AR")
    ax.plot(ages, bs_learn, "-P", color=PALETTE["blue_main"], lw=2.2, ms=5.5, label="CSIAware_Learned_JointPath")
    ax.plot(ages, bs_hsmm, ":X", color=PALETTE["red_strong"], lw=1.9, ms=5, label="Classical_HSMM_CSIAware")

    ax.set_title("(A) R010-EXP1: Outage-Age Brier Decay (DS-039, n=30 Subjects, 64 B)", loc="left", pad=8)
    ax.set_xlabel("Outage Age h Since Last EEG Refresh (30 s Epochs; 0 to 3.5 min)")
    ax.set_ylabel("5-Class Sleep Stage Brier Score (Lower Better)")
    ax.set_xticks(ages)
    ax.set_ylim(0.435, 0.620)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="upper left", ncol=2, columnspacing=0.8, handletextpad=0.45)
    ax.text(
        0.98,
        0.04,
        "D_R = +0.0143 > 0, D_J = +0.0147 > 0\nNo fast/slow sign reversal under E[T]=4",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F6F8FA", "edgecolor": "#CCCCCC"},
    )

    # ---------------- Panel (B): R010-EXP1 Stage Brier vs Continuous EEG NMSE & EOG Control ----------------
    ax = axes[0, 1]
    b64_main = exp1_sum["budgets"]["64"]["main"]["Mixture"]
    b24_main = exp1_sum["budgets"]["24"]["main"]["Mixture"]
    cats = [
        "Hull LP\n(64 B)",
        "KLT+AR\n(64 B)",
        "Marginal\n(64 B)",
        "HSMM\n(64 B)",
        "Learned\n(64 B)",
        "Mis-EOG\n(64 B)",
        "KLT+AR\n(24 B)",
        "Learned\n(24 B)",
    ]
    briers = [
        b64_main["Fixed_ConvexHull_LP"]["Brier"],
        b64_main["Fixed_Continuous_KLT_AR"]["Brier"],
        b64_main["Quantized_Marginal_HorizonTable"]["Brier"],
        b64_main["Classical_HSMM_CSIAware"]["Brier"],
        b64_main["CSIAware_Learned_JointPath"]["Brier"],
        b64_main["Misaligned_EOG_Control"]["Brier"],
        b24_main["Fixed_Continuous_KLT_AR"]["Brier"],
        b24_main["CSIAware_Learned_JointPath"]["Brier"],
    ]
    nmses = [
        b64_main["Fixed_ConvexHull_LP"]["EEG_NMSE"],
        b64_main["Fixed_Continuous_KLT_AR"]["EEG_NMSE"],
        b64_main["Quantized_Marginal_HorizonTable"]["EEG_NMSE"],
        b64_main["Classical_HSMM_CSIAware"]["EEG_NMSE"],
        b64_main["CSIAware_Learned_JointPath"]["EEG_NMSE"],
        b64_main["Misaligned_EOG_Control"]["EEG_NMSE"],
        b24_main["Fixed_Continuous_KLT_AR"]["EEG_NMSE"],
        b24_main["CSIAware_Learned_JointPath"]["EEG_NMSE"],
    ]
    x = np.arange(len(cats))
    w = 0.36
    bars1 = ax.bar(x - w / 2, briers, width=w, color=PALETTE["blue_main"], label="5-Class Stage Brier")
    bars2 = ax.bar(x + w / 2, nmses, width=w, color=PALETTE["red_strong"], alpha=0.88, label="10-Band Continuous EEG NMSE")
    for b in bars1:
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.010,
            f"{b.get_height():.2f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color=PALETTE["blue_main"],
        )
    for b in bars2:
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.010,
            f"{b.get_height():.2f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color=PALETTE["red_strong"],
        )
    ax.set_title("(B) R010-EXP1: Stage Brier vs Continuous EEG NMSE & EOG Control", loc="left", pad=8)
    ax.set_ylabel("Error / Distortion (Lower Better)")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.7)
    ax.set_ylim(0.0, 0.85)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="upper left", ncol=1)
    ax.text(
        0.98,
        0.97,
        "Learned vs Hull LP (64 B): -0.0118 Brier\nContinuous EEG NMSE: +30.2% (>2% gate)\n24 B winner: Fixed KLT+AR (0.462 Brier)",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.3,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#FFF6F5", "edgecolor": "#E0B4B2"},
    )

    # ---------------- Panel (C): R010-EXP2 Same-Gender Cross-Terminal Binding Error ----------------
    ax = axes[1, 0]
    dev_sig = [r for r in sig_rows if r["split"] == "dev_eval"]
    by_m = {r["method"]: r for r in dev_sig}

    ks_all = np.array([0, 2, 4, 8, 16, 32])
    learn_err = np.array([100.0 * float(by_m[f"Learned_ContrastiveBinding_{k}B"]["binding_error"]) for k in ks_all])
    ks_lda = np.array([2, 4, 8, 16, 32])
    lda_err = np.array([100.0 * float(by_m[f"Classical_PCALDA_{k}B"]["binding_error"]) for k in ks_lda])

    ax.axhline(
        100.0 * float(exp2_sum["TimbreContent_Decouple_Swap"]["methods"]["Learned_ContrastiveBinding_0B"]["binding_error"]),
        color=PALETTE["neutral"],
        ls="--",
        lw=1.5,
        label="Timbre-Content Swap Control (54.04%)",
    )
    ax.scatter([0], [100.0 * float(by_m["CanonicalOrder_VTL_0B"]["binding_error"])], s=70, marker="v", color=PALETTE["amber"], zorder=4, label="CanonicalOrder_VTL_0B (19.67%)")
    ax.scatter([0], [100.0 * float(by_m["CanonicalOrder_F0_0B"]["binding_error"])], s=70, marker="s", color=PALETTE["red_strong"], zorder=4, label="CanonicalOrder_F0_0B (16.54%)")
    ax.scatter([0], [100.0 * float(by_m["CanonicalOrder_LearnedScalar_0B"]["binding_error"])], s=75, marker="D", color=PALETTE["violet"], zorder=4, label="CanonicalOrder_LearnedScalar_0B (11.95%)")
    ax.scatter([2], [100.0 * float(by_m["Classical_CalOptSplit_144B"]["binding_error"])], s=95, marker="*", color=PALETTE["teal"], zorder=5, label="Classical_CalOptSplit (a=0, k=2 B: 3.31%)")
    ax.plot(ks_lda, lda_err, "--^", color=PALETTE["blue_secondary"], lw=1.9, ms=5.5, label="Classical_PCALDA_kB (a=32 B)")
    ax.plot(ks_all, learn_err, "-o", color=PALETTE["blue_main"], lw=2.2, ms=5.5, label="Learned_ContrastiveBinding_kB (a=32 B)")
    ax.scatter([0], [100.0 * float(by_m["AcousticSummary_DirectMatch_0B"]["binding_error"])], s=130, marker="P", facecolor="none", edgecolor=PALETTE["green_3"], lw=2.4, zorder=6, label="AcousticSummary_DirectMatch_0B (0.00%!)")

    ax.set_title("(C) R010-EXP2: Same-Gender Binding Error (DS-040, n=34 Pairs)", loc="left", pad=8)
    ax.set_xlabel("Explicit Binding Signature Budget k (Bytes out of Fixed 144 B/Terminal)")
    ax.set_ylabel("Cross-Terminal Binding Error Rate (%)")
    ax.set_xticks(ks_all)
    ax.set_ylim(-2.2, 60.0)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="center right", fontsize=8.0)

    # ---------------- Panel (D): R010-EXP2 Byte Crowding on Attributed Word Recall ----------------
    ax = axes[1, 1]
    learn_rec = np.array([100.0 * float(by_m[f"Learned_ContrastiveBinding_{k}B"]["attributed_word_recall"]) for k in ks_all])
    lda_rec = np.array([100.0 * float(by_m[f"Classical_PCALDA_{k}B"]["attributed_word_recall"]) for k in ks_lda])
    direct_rec = 100.0 * float(by_m["AcousticSummary_DirectMatch_0B"]["attributed_word_recall"])
    calopt_rec = 100.0 * float(by_m["Classical_CalOptSplit_144B"]["attributed_word_recall"])
    f0_rec = 100.0 * float(by_m["CanonicalOrder_F0_0B"]["attributed_word_recall"])
    lsc_rec = 100.0 * float(by_m["CanonicalOrder_LearnedScalar_0B"]["attributed_word_recall"])

    ax.plot(ks_all, learn_rec, "-o", color=PALETTE["blue_main"], lw=2.2, ms=5.5, label="Learned_ContrastiveBinding_kB (a=32 B)")
    ax.plot(ks_lda, lda_rec, "--^", color=PALETTE["blue_secondary"], lw=1.9, ms=5.5, label="Classical_PCALDA_kB (a=32 B)")
    ax.scatter([0], [direct_rec], s=130, marker="P", facecolor="none", edgecolor=PALETTE["green_3"], lw=2.4, zorder=6, label=f"AcousticSummary_DirectMatch_0B ({direct_rec:.2f}%)")
    ax.scatter([2], [calopt_rec], s=115, marker="*", color=PALETTE["teal"], zorder=6, label=f"Classical_CalOptSplit (a=0, k=2 B: {calopt_rec:.2f}%)")
    ax.scatter([0], [lsc_rec], s=70, marker="D", color=PALETTE["violet"], zorder=4, label=f"CanonicalOrder_LearnedScalar_0B ({lsc_rec:.2f}%)")
    ax.scatter([0], [f0_rec], s=70, marker="s", color=PALETTE["red_strong"], zorder=4, label=f"CanonicalOrder_F0_0B ({f0_rec:.2f}%)")

    ax.annotate(
        "CalOpt drops 32 B Mel -> +30 B words\nRecall jumps to 89.24% (+6.70 pp)",
        xy=(2.0, calopt_rec),
        xytext=(3.8, 86.2),
        fontsize=8.2,
        arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 1.3},
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#F2FBFB", "edgecolor": PALETTE["teal"]},
    )
    ax.annotate(
        "Closed 144 B crowding:\n0 B -> 32 B costs -18.43 pp",
        xy=(32.0, learn_rec[-1]),
        xytext=(15.5, 63.0),
        fontsize=8.2,
        arrowprops={"arrowstyle": "->", "color": PALETTE["blue_main"], "lw": 1.3},
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#F6F8FA", "edgecolor": "#CCCCCC"},
    )

    ax.set_title("(D) R010-EXP2: Closed 144 B Crowding vs Attributed Word Recall", loc="left", pad=8)
    ax.set_xlabel("Explicit Binding Signature Budget k (Bytes; Content Budget = 134 - a - k B)")
    ax.set_ylabel("Speaker-Attributed Word Recall (%)")
    ax.set_xticks(ks_all)
    ax.set_ylim(60.5, 97.0)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="upper right", fontsize=7.9)

    fig.savefig(out_dir / "fig_r010_diagnostic.png", dpi=300)
    fig.savefig(out_dir / "fig_r010_diagnostic.pdf")
    plt.close(fig)
    print("Saved:", out_dir / "fig_r010_diagnostic.png", out_dir / "fig_r010_diagnostic.pdf")


if __name__ == "__main__":
    main()
