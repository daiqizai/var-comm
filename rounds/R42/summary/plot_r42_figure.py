#!/usr/bin/env python3
"""Generate publication-ready 2x2 summary figure for Round 42 (R42-REV + R42-P1 + R42-AUDIT)."""

from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_1": "#DDF3DE",
    "green_2": "#AADCA9",
    "green_3": "#8BCF8B",
    "red_1": "#F6CFCB",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral": "#CFCECE",
    "neutral_dark": "#6E6E6E",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "amber": "#D9822B",
}


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "font.size": 10.2,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.2,
            "axes.linewidth": 1.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 8.9,
            "ytick.labelsize": 9.0,
            "legend.frameon": False,
            "legend.fontsize": 8.3,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def main() -> None:
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(14.6, 9.5))
    plt.subplots_adjust(left=0.085, right=0.975, top=0.90, bottom=0.09, wspace=0.27, hspace=0.40)

    fig.suptitle(
        "Round 42 (R42-REV 1/7 Advance -> R42-P1 MSNBC Pilot -> R42-AUDIT: KILL / Optimization Confound)",
        fontsize=13.0,
        fontweight="bold",
        y=0.965,
    )

    # ------------------------------------------------------------------
    # Panel (a): R42-REV Blind Review Scorecard (/40)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    labels = [
        "Blind-7 (MSNBC Hash, L2)",
        "Blind-5 (Corr. Fail., L2)",
        "Blind-1 (Holonomy, L1)",
        "Blind-4 (Comp. Risks, L1)",
        "Blind-3 (3-Way LogLin, L1)",
        "Blind-6 (Bayes Design, L2)",
        "Blind-2 (Hall Match., L1)",
    ]
    verdicts = ["ADVANCE", "DEFER", "DEFER", "KILL", "KILL", "KILL", "KILL"]
    math_s = np.array([10, 10, 7, 9, 9, 10, 4])
    nontriv_s = np.array([8, 8, 7, 4, 3, 3, 5])
    headroom_s = np.array([5, 3, 4, 2, 2, 1, 2])
    falsif_s = np.array([9, 6, 6, 5, 5, 4, 5])
    totals = math_s + nontriv_s + headroom_s + falsif_s

    y = np.arange(len(labels))[::-1]
    h = 0.60
    ax.barh(y, math_s, height=h, color=PALETTE["blue_main"], label="Math (/10)")
    ax.barh(y, nontriv_s, left=math_s, height=h, color=PALETTE["teal"], label="NonTriv (/10)")
    ax.barh(y, headroom_s, left=math_s + nontriv_s, height=h, color=PALETTE["amber"], label="Headroom (/10)")
    ax.barh(y, falsif_s, left=math_s + nontriv_s + headroom_s, height=h, color=PALETTE["green_3"], label="Falsif (/10)")

    ax.axvline(28, color=PALETTE["red_strong"], linestyle="--", linewidth=1.8, zorder=1)
    ax.text(28.4, 5.45, "Advance gate (28)", color=PALETTE["red_strong"], fontsize=8.4, fontweight="bold", va="center", zorder=5)

    for yi, tot, v in zip(y, totals, verdicts):
        v_col = PALETTE["teal"] if v == "ADVANCE" else (PALETTE["blue_main"] if v == "DEFER" else PALETTE["red_strong"])
        ax.text(
            tot + 0.5,
            yi,
            f"{tot}/40 ({v})",
            va="center",
            ha="left",
            fontsize=8.3,
            fontweight="bold",
            color=v_col,
            zorder=5,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.7, alpha=0.88),
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.7)
    ax.set_xlim(0, 46.5)
    ax.set_ylim(-0.65, 6.80)
    ax.set_xlabel("Blind Review Score (/40)")
    ax.set_title("(a) R42-REV Blind Review: Blind-7 Sole Advance (32/40)")
    ax.grid(axis="x", linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", ncol=1, fontsize=8.1, handlelength=1.15)

    # ------------------------------------------------------------------
    # Panel (b): Registered Holdout vs Post-Hoc Audit Stress Tests (N=12,000)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    names = [
        "Reg.\nB6 (5b)",
        "Reg.\nB2/B3",
        "Reg.\nRef-XOR",
        "Reg.\nP",
        "Reg.\nT",
        "Stress\nB3 (dist)",
        "Stress\nB3 (id)",
        "Stress\nT (sym)",
        "Stress\nB6 (5b)",
    ]
    vals = np.array([87.833, 88.008, 88.775, 90.483, 90.700, 91.558, 91.742, 91.850, 94.833])
    cols = [
        PALETTE["neutral"],
        PALETTE["neutral_dark"],
        PALETTE["teal"],
        PALETTE["blue_secondary"],
        PALETTE["blue_main"],
        PALETTE["amber"],
        PALETTE["amber"],
        PALETTE["violet"],
        PALETTE["red_strong"],
    ]
    x = np.arange(len(names))
    bars = ax.bar(x, vals, width=0.66, color=cols, edgecolor="#222222", linewidth=0.75)

    ax.axvline(4.5, color="#333333", linestyle="--", linewidth=1.3)
    ax.text(2.0, 97.2, "Registered Runs (P4 PASS)", ha="center", va="center", fontsize=8.5, fontweight="bold", color=PALETTE["blue_main"])
    ax.text(6.8, 97.2, "Post-Hoc Train-Init Stress", ha="center", va="center", fontsize=8.5, fontweight="bold", color=PALETTE["red_strong"])

    for bar, val in zip(bars, vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.30,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
        )

    ax.annotate(
        "Reverses P4:\n+4.35 pp over Reg. P\n(+2.98 pp over Stress T)",
        xy=(7.68, 94.83),
        xytext=(5.85, 94.75),
        fontsize=7.6,
        fontweight="bold",
        color=PALETTE["red_strong"],
        ha="center",
        va="center",
        bbox=dict(facecolor="white", edgecolor=PALETTE["red_strong"], lw=0.8, pad=1.8, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=1.3),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=7.8)
    ax.set_ylim(84.5, 98.4)
    ax.set_ylabel("MSNBC Holdout Accuracy (%, N=12,000)")
    ax.set_title("(b) R42-AUDIT Confound: Stronger B6 Reaches 94.83%")
    ax.grid(axis="y", linestyle=":", alpha=0.45)

    # ------------------------------------------------------------------
    # Panel (c): Forced-Separation Intervention & Counterfactual Split
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    pols = ["Ref-XOR\n(vs Ref-XOR-)", "P (Perm.)\n(vs P-)", "T (Unrestricted)\n(vs T-)"]
    erasure_dep = np.array([568, 573, 503])
    erased_persist = np.array([0, 0, 77])
    delivered_omit = np.array([0, 0, 81])
    totals_w = erasure_dep + erased_persist + delivered_omit

    cx = np.arange(len(pols))
    w = 0.50
    ax.bar(cx, erasure_dep, width=w, color=PALETTE["blue_main"], edgecolor="#222222", lw=0.8, label="Erasure-dependent delib. JR wins (disappear on P7)")
    ax.bar(cx, erased_persist, bottom=erasure_dep, width=w, color=PALETTE["amber"], edgecolor="#222222", lw=0.8, label="Erased wins persisting on P7 (row omission, n=77)")
    ax.bar(cx, delivered_omit, bottom=erasure_dep + erased_persist, width=w, color=PALETTE["red_strong"], edgecolor="#222222", lw=0.8, label="Delivered-FB wins from row omission (n=81)")

    notes = [
        "568 W / 0 L\n(+4.73 pp)\nP7: 0/0 exact",
        "573 W / 0 L\n(+4.78 pp)\nP7: 0/0 exact",
        "661 W / 0 L (+5.51 pp)\n= 503 erasure + 158 omission\nP7: 158/0 -> KILL",
    ]
    for xi, tot, nt in zip(cx, totals_w, notes):
        ax.text(xi, tot + 18, nt, ha="center", va="bottom", fontsize=8.0, fontweight="bold",
                color=PALETTE["red_strong"] if xi == 2 else PALETTE["blue_main"])

    ax.set_xticks(cx)
    ax.set_xticklabels(pols, fontsize=9.0)
    ax.set_ylim(0, 880)
    ax.set_ylabel("Paired Wins Over Forced Separation (N=12,000)")
    ax.set_title("(c) P5-P7 Counterfactual Decomposition (All Losses = 0)")
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="upper left", fontsize=7.8)

    # ------------------------------------------------------------------
    # Panel (d): MSNBC Skew Concentration & Optimization Gap
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    s_names = [
        "M_8\n(top 8/64)",
        "M_16\n(top 16/64)",
        "M_32\n(top 32/64)",
        "5b Genie\nCeiling",
        "Inter. Genie\nCeiling",
        "Reg. B6\n(random)",
        "Stress B6\n(cov. init)",
    ]
    s_vals = np.array([83.442, 94.683, 99.183, 99.592, 98.665, 87.833, 94.833])
    s_cols = [
        PALETTE["green_2"],
        PALETTE["green_3"],
        PALETTE["teal"],
        PALETTE["neutral_dark"],
        PALETTE["blue_secondary"],
        PALETTE["neutral"],
        PALETTE["red_strong"],
    ]
    sx = np.arange(len(s_names))
    sbars = ax.bar(sx, s_vals, width=0.62, color=s_cols, edgecolor="#222222", lw=0.75)
    for bar, val in zip(sbars, s_vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.45,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
        )

    ax.annotate(
        "+7.00 pp init gap\nfrom MSNBC skew",
        xy=(5.90, 95.8),
        xytext=(5.35, 101.6),
        fontsize=8.0,
        fontweight="bold",
        color=PALETTE["red_strong"],
        ha="center",
        va="center",
        bbox=dict(facecolor="white", edgecolor=PALETTE["red_strong"], lw=0.8, pad=1.8, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=1.3),
    )

    ax.set_xticks(sx)
    ax.set_xticklabels(s_names, fontsize=8.0)
    ax.set_ylim(75.0, 104.5)
    ax.set_ylabel("Holdout Mass / Accuracy (%)")
    ax.set_title("(d) MSNBC Skew (M_32 = 99.18%) Explains B6 Recovery")
    ax.grid(axis="y", linestyle=":", alpha=0.45)

    out_dir = Path(__file__).resolve().parent
    png_path = out_dir / "fig_R42_most_explanatory.png"
    pdf_path = out_dir / "fig_R42_most_explanatory.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"Saved: {png_path} and {pdf_path}")


if __name__ == "__main__":
    main()
