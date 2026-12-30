#!/usr/bin/env python3
"""
plot_r61_objectron_blind_figure.py — Pure-CPU (0.0 GPU-min) IEEE Publication Figure 3
Synthesizing Completed One-Shot Blind Non-Turntable Evaluation on Google Objectron
(OBJECTRON-BLIND-EVAL, N=100 unseen official test objects, 1/1 COMPLETED, R61-AUDIT-BLIND verified).

Reads strictly from committed public artifacts (ZERO private files required):
  - experiments/R59-BLIND_objectron_joint_eval/summary.json
  - experiments/R59-BLIND_objectron_joint_eval/per_object_utilities.npz
Writes:
  - experiments/R59-BLIND_objectron_joint_eval/fig_R61_objectron_blind_transfer_and_matching.{png,pdf}
  - paper/figures/fig_R61_objectron_blind_transfer_and_matching.pdf
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BLIND_DIR = ROOT / "experiments/R59-BLIND_objectron_joint_eval"
SUMM_PATH = BLIND_DIR / "summary.json"
OUT_PNG = BLIND_DIR / "fig_R61_objectron_blind_transfer_and_matching.png"
OUT_PDF = BLIND_DIR / "fig_R61_objectron_blind_transfer_and_matching.pdf"
PAPER_PDF = ROOT / "paper/figures/fig_R61_objectron_blind_transfer_and_matching.pdf"

# Repository figures4papers publication house style
plt.rcParams.update({
    "font.family": ["DejaVu Sans", "sans-serif"],
    "font.size": 10.0,
    "axes.titlesize": 10.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.6,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 1.3,
    "legend.frameon": False,
    "legend.fontsize": 8.1,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

PAL = {
    "blue_main": "#0F4D92",
    "blue_sec": "#3775BA",
    "teal": "#2B7A78",
    "green_3": "#4A9E5C",
    "green_1": "#DDF3DE",
    "red_strong": "#B64342",
    "red_soft": "#E9A6A1",
    "gray_dark": "#3A3A3A",
    "gray_mid": "#767676",
    "gray_light": "#E5E5E5",
    "gold": "#D49B00",
}


def main() -> None:
    s = json.loads(SUMM_PATH.read_text(encoding="utf-8"))
    vggt_l2 = s["backbones"]["VGGT-DINOv2-L"]["l2"]
    dino_l2 = s["backbones"]["DINOv2-B"]["l2"]
    r2a_bal = s["r2a_balance_diagnostics"]
    r2b = s["r2b_iso1v"]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.0), dpi=300)
    fig.patch.set_facecolor("white")

    # =========================================================================
    # Panel (a): Blind Objectron-L2 Primary O1-O4 & Zero-Shot ZS1/ZS2 Contrasts
    # =========================================================================
    ax = axes[0, 0]
    cats = [
        "Zero-Shot (ZS1/ZS2)\n(LA_COIL - QG_COIL)",
        "In-Domain R1 (O1/O2)\n(LA_OBJ - QG_OBJ)",
        "Matched-Param R2A (O3/O4)\n(AllView - MVOnly)",
    ]
    ckeys = ["R1_ZeroShot_LA_minus_QG", "R1_NewDomain_LA_minus_QG", "R2A_AllViewMatched_minus_MVOnly"]
    v_means, v_lo, v_hi = [], [], []
    d_means, d_lo, d_hi = [], [], []
    for ck in ckeys:
        cv = vggt_l2["contrasts"][ck]["d_f6_mnat"]
        cd = dino_l2["contrasts"][ck]["d_f6_mnat"]
        v_means.append(cv["mean"])
        v_lo.append(cv["mean"] - cv["ci95"][0])
        v_hi.append(cv["ci95"][1] - cv["mean"])
        d_means.append(cd["mean"])
        d_lo.append(cd["mean"] - cd["ci95"][0])
        d_hi.append(cd["ci95"][1] - cd["mean"])

    x = np.arange(len(cats))
    w = 0.34
    colors_v = [PAL["red_strong"], PAL["teal"], PAL["blue_main"]]
    colors_d = [PAL["red_soft"], "#88C9BF", PAL["blue_sec"]]

    ax.bar(x - w / 2, v_means, w, color=colors_v, edgecolor="black", linewidth=1.0)
    ax.bar(x + w / 2, d_means, w, color=colors_d, edgecolor="black", linewidth=1.0, hatch="///")
    ax.errorbar(x - w / 2, v_means, yerr=[v_lo, v_hi], fmt="none", ecolor="black", elinewidth=1.2, capsize=3.2, zorder=5)
    ax.errorbar(x + w / 2, d_means, yerr=[d_lo, d_hi], fmt="none", ecolor="black", elinewidth=1.2, capsize=3.2, zorder=5)
    ax.axhline(0.0, color="black", linewidth=1.0, linestyle="--")

    v_tags = ["-2.35*", "+3.66*", "+5.49*"]
    d_tags = ["+0.54 (n.s.)", "+3.65*", "+11.35*"]
    for xi, ym, yh, yl, tg in zip(x - w / 2, v_means, v_hi, v_lo, v_tags):
        if ym >= 0:
            ax.text(xi, ym + yh + 0.45, tg, ha="center", va="bottom", fontsize=8.1, fontweight="bold", color="#111111")
        else:
            ax.text(xi, ym - yl - 0.45, tg, ha="center", va="top", fontsize=8.1, fontweight="bold", color=PAL["red_strong"])
    for xi, ym, yh, yl, tg in zip(x + w / 2, d_means, d_hi, d_lo, d_tags):
        if ym >= 0:
            ax.text(xi, ym + yh + 0.45, tg, ha="center", va="bottom", fontsize=8.0, color="#222222")
        else:
            ax.text(xi, ym - yl - 0.45, tg, ha="center", va="top", fontsize=8.0, color=PAL["red_strong"])

    ax.annotate("48.45% from MVOnly\npolarity flip (-5.50)",
                xy=(2 + w / 2, 11.35), xytext=(1.42, 14.3),
                arrowprops=dict(arrowstyle="->", color=PAL["red_strong"], lw=1.05),
                fontsize=7.6, color=PAL["red_strong"], fontweight="bold", ha="center")

    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.2)
    ax.set_ylabel(r"Blind $\Delta(\mathrm{Full}-\mathrm{Six})$ at $w_{\mathrm{mid}}^{\mathrm{dev}}$ (mnat)")
    ax.set_ylim(-6.2, 18.8)
    ax.set_title("(a) Blind Objectron-L2: Zero-Shot vs. R1 (O1/O2) & R2A (O3/O4)", loc="left", pad=8)
    leg_h = [
        mpatches.Patch(facecolor=PAL["blue_main"], edgecolor="black", label="VGGT-DINOv2-L (solid)"),
        mpatches.Patch(facecolor=PAL["blue_sec"], edgecolor="black", hatch="///", label="DINOv2-B (hatched)"),
    ]
    ax.legend(handles=leg_h, loc="upper left", handlelength=1.7)
    ax.text(0.98, 0.04, "BLIND TEST (N=100, 1/1 DONE)\nO1-O4: 4/4 CONFIRMED (Holm-4)", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7.6, color="#174E24", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.30", facecolor=PAL["green_1"], edgecolor=PAL["green_3"], linewidth=0.95))

    # =========================================================================
    # Panel (b): Blind Switching-Band Geometry & Out-of-Sample Negative-K
    # =========================================================================
    ax = axes[0, 1]
    arm_specs = [
        ("VGGT-DINOv2-L", "Frozen_FA", "VGGT: Frozen_FA", PAL["gray_mid"]),
        ("VGGT-DINOv2-L", "QualityGate_OBJ", "VGGT: QG_OBJ", PAL["teal"]),
        ("VGGT-DINOv2-L", "LearnedAttn_OBJ", "VGGT: LA_OBJ", PAL["green_3"]),
        ("VGGT-DINOv2-L", "R2A_MVOnly", "VGGT: R2A_MVOnly (K<0)", PAL["red_strong"]),
        ("VGGT-DINOv2-L", "R2A_AllView_Matched", "VGGT: R2A_AllView", PAL["blue_main"]),
        ("DINOv2-B", "QualityGate_OBJ", "DINO: QG_OBJ", PAL["teal"]),
        ("DINOv2-B", "LearnedAttn_OBJ", "DINO: LA_OBJ", PAL["green_3"]),
        ("DINOv2-B", "R2A_MVOnly", "DINO: R2A_MVOnly (K<0*)", PAL["red_strong"]),
        ("DINOv2-B", "R2A_AllView_Matched", "DINO: R2A_AllView", PAL["blue_sec"]),
    ]
    y_pos = np.arange(len(arm_specs))[::-1]
    for yi, (bn, an, lbl, col) in zip(y_pos, arm_specs):
        arm_d = s["backbones"][bn]["l2"]["arms"][an]
        er = arm_d["eval_roots"]
        wE, wO, wm, K = er["w_E"], er["w_O"], er["w_mid"], er["K"]
        wdev = arm_d["dev_w_mid"]
        lo_w, hi_w = min(wE, wO), max(wE, wO)
        lw = 5.2 if an.startswith("R2A") else 3.8
        ax.plot([lo_w, hi_w], [yi, yi], color=col, linewidth=lw, solid_capstyle="round", zorder=2)
        ax.scatter([wE], [yi], color="white", edgecolor="black", s=34, zorder=4, marker="o", linewidth=1.1)
        ax.scatter([wO], [yi], color="black", s=34, zorder=4, marker="D")
        ax.scatter([wm], [yi], color=PAL["gold"], edgecolor="black", s=56, zorder=5, marker="*", linewidth=0.7)
        ax.scatter([wdev], [yi], color=PAL["gray_dark"], s=48, zorder=6, marker="|", linewidth=1.8)
        txt_col = PAL["red_strong"] if K < 0 else PAL["gray_dark"]
        k_str = f"K={K:+.2f}*" if (bn == "DINOv2-B" and an == "R2A_MVOnly") else f"K={K:+.2f}"
        ax.text(hi_w + 0.011, yi, k_str, va="center", ha="left", fontsize=7.9,
                fontweight="bold" if K < 0 else "normal", color=txt_col)

    ax.axhline(3.5, color=PAL["gray_light"], linewidth=1.2, linestyle="-")
    ax.axvline(0.18, color=PAL["blue_main"], linewidth=0.9, linestyle=":", alpha=0.6)
    ax.axvline(0.30, color=PAL["red_strong"], linewidth=0.9, linestyle=":", alpha=0.6)
    ax.text(0.18, 8.70, "w=0.18", ha="center", va="bottom", fontsize=7.5, color=PAL["blue_main"])
    ax.text(0.30, 8.70, "w=0.30", ha="center", va="bottom", fontsize=7.5, color=PAL["red_strong"])

    ax.set_yticks(y_pos)
    ax.set_yticklabels([a[2] for a in arm_specs], fontsize=8.2)
    ax.set_xlabel(r"Auxiliary Operating Weight $w$ (Blind Band $[w_E, w_O]$ vs. $w_{\mathrm{mid}}^{\mathrm{dev}}$)")
    ax.set_xlim(0.085, 0.655)
    ax.set_ylim(-0.6, 9.25)
    ax.set_title("(b) Blind Switching Bands & Out-of-Sample Negative-K", loc="left", pad=8)
    m_handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="black", markersize=5.8, label=r"$w_E$ (even)"),
        plt.Line2D([0], [0], marker="D", color="none", markerfacecolor="black", markersize=5.2, label=r"$w_O$ (odd)"),
        plt.Line2D([0], [0], marker="*", color="none", markerfacecolor=PAL["gold"], markeredgecolor="black", markersize=8.2, label=r"$w_{\mathrm{mid}}^{\mathrm{blind}}$"),
        plt.Line2D([0], [0], marker="|", color="none", markeredgecolor=PAL["gray_dark"], markersize=8.0, markeredgewidth=1.8, label=r"$w_{\mathrm{mid}}^{\mathrm{dev}}$"),
    ]
    ax.legend(handles=m_handles, loc="upper right", ncol=1, handletextpad=0.35, bbox_to_anchor=(1.0, 0.99))

    # =========================================================================
    # Panel (c): Blind Common-Weight Policy Map (Exposing w=0.30 -11.76 Reversal)
    # =========================================================================
    ax = axes[1, 0]
    w_keys = ["w_0.10", "w_0.15", "w_0.18", "w_0.20", "w_0.25", "w_0.30", "w_0.34", "w_0.40"]
    w_vals = np.array([0.10, 0.15, 0.18, 0.20, 0.25, 0.30, 0.34, 0.40])

    series = [
        ("VGGT-DINOv2-L", "R2A_AllViewMatched_minus_MVOnly", "VGGT-L: R2A (AllView - MVOnly)", PAL["blue_main"], "o", "-", 2.1),
        ("DINOv2-B", "R2A_AllViewMatched_minus_MVOnly", "DINOv2-B: R2A (AllView - MVOnly)", PAL["red_strong"], "s", "--", 2.1),
        ("VGGT-DINOv2-L", "R1_NewDomain_LA_minus_QG", "VGGT-L: R1 (LA_OBJ - QG_OBJ)", PAL["teal"], "^", "-", 1.8),
        ("DINOv2-B", "R1_NewDomain_LA_minus_QG", "DINOv2-B: R1 (LA_OBJ - QG_OBJ)", PAL["green_3"], "v", ":", 1.8),
    ]
    for bn, ck, lbl, col, mk, ls, lw in series:
        cw = s["backbones"][bn]["l2"]["common_w"]
        ys = np.array([cw[wk][ck]["delta_f6_mnat"] for wk in w_keys])
        lo = np.array([cw[wk][ck]["ci95_mnat"][0] for wk in w_keys])
        hi = np.array([cw[wk][ck]["ci95_mnat"][1] for wk in w_keys])
        ax.plot(w_vals, ys, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=5.2, label=lbl, zorder=4)
        if ck.startswith("R2A") and bn == "DINOv2-B":
            ax.fill_between(w_vals, lo, hi, color=col, alpha=0.14, zorder=2)

    ax.axhline(0.0, color="black", linewidth=1.0, linestyle="--")
    ax.annotate("DINOv2-B R2A reverses @ w=0.30:\n-11.76 [-19.8, -3.6] mnat*",
                xy=(0.30, -11.76), xytext=(0.205, -16.8),
                arrowprops=dict(arrowstyle="->", color=PAL["red_strong"], lw=1.2),
                fontsize=7.8, color=PAL["red_strong"], fontweight="bold", ha="center")
    ax.annotate("VGGT R2A:\n+7.88 @ w=0.18",
                xy=(0.18, 7.88), xytext=(0.105, 10.6),
                arrowprops=dict(arrowstyle="->", color=PAL["blue_main"], lw=1.05),
                fontsize=7.8, color=PAL["blue_main"], fontweight="bold", ha="left", va="center")
    ax.annotate("VGGT R1: -1.41 @ w=0.20\n(CI crosses 0)",
                xy=(0.20, -1.41), xytext=(0.145, -7.8),
                arrowprops=dict(arrowstyle="->", color=PAL["teal"], lw=1.0),
                fontsize=7.5, color=PAL["gray_dark"], ha="center")

    ax.set_xlabel(r"Common Operating Weight $w$ (Shared Across Both Receivers)")
    ax.set_ylabel(r"Blind Common-$w$ $\Delta(\mathrm{Full}-\mathrm{Six})$ (mnat)")
    ax.set_xlim(0.09, 0.41)
    ax.set_ylim(-21.2, 13.8)
    ax.set_title("(c) Blind Common-Weight Policy Map (Exposing w=0.30 Reversal)", loc="left", pad=8)
    ax.legend(loc="upper right", fontsize=7.5)

    # =========================================================================
    # Panel (d): Blind R2A Recognition-Balance Audit & 2B Exact-Iso-1V Check
    # =========================================================================
    ax = axes[1, 1]
    ax.axvspan(-4.0, 4.0, color=PAL["green_1"], alpha=0.85, zorder=1, label="R57-M2 DEV TOST zone [-4, +4] pp")
    ax.axvline(0.0, color="black", linewidth=1.0, linestyle="--", zorder=2)
    ax.axvline(-4.0, color=PAL["green_3"], linewidth=0.9, linestyle=":", zorder=2)
    ax.axvline(4.0, color=PAL["green_3"], linewidth=0.9, linestyle=":", zorder=2)

    rows = [
        (r"VGGT-L R2A: $\Delta\mathrm{Acc}_3$", r2a_bal["VGGT-DINOv2-L"]["d_acc3_pp"], r2a_bal["VGGT-DINOv2-L"]["d_acc3_ci95"], PAL["blue_main"], "o"),
        (r"DINOv2-B R2A: $\Delta\mathrm{Acc}_3$", r2a_bal["DINOv2-B"]["d_acc3_pp"], r2a_bal["DINOv2-B"]["d_acc3_ci95"], PAL["red_strong"], "s"),
        (r"VGGT-L R2A: $\Delta\mathrm{Acc}_1$", r2a_bal["VGGT-DINOv2-L"]["d_acc1_pp"], r2a_bal["VGGT-DINOv2-L"]["d_acc1_ci95"], PAL["teal"], "^"),
        (r"DINOv2-B R2A: $\Delta\mathrm{Acc}_1$", r2a_bal["DINOv2-B"]["d_acc1_pp"], r2a_bal["DINOv2-B"]["d_acc1_ci95"], PAL["blue_sec"], "v"),
    ]
    ys_d = np.arange(len(rows))[::-1] + 1.75
    for yi, (lbl, pt, ci, col, mk) in zip(ys_d, rows):
        ax.errorbar([pt], [yi], xerr=[[pt - ci[0]], [ci[1] - pt]], fmt=mk, color=col,
                    markersize=6.6, elinewidth=2.0, capsize=3.8, markeredgecolor="black", markeredgewidth=0.7, zorder=4)
        ax.text(ci[1] + 0.7, yi, f"{pt:+.2f} [{ci[0]:+.1f}, {ci[1]:+.1f}]", va="center", ha="left", fontsize=7.9, color="#111111")

    ax.set_yticks(ys_d)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.4)
    ax.set_xlabel("Blind Recognition Difference: AllView - MVOnly (pp)")
    ax.set_xlim(-14.0, 34.5)
    ax.set_ylim(-0.35, 5.55)
    ax.set_title("(d) Blind R2A Balance Audit & 2B Exact-Iso-1V Residuals", loc="left", pad=8)
    ax.legend(loc="upper right", fontsize=7.7)

    max_w_err = max(
        d["delta_W_signed_err"]
        for v in r2b.values()
        for d in v.values()
    )
    max_m_err = max(
        d["delta_wmid_err"]
        for v in r2b.values()
        for d in v.values()
    )
    note = (
        "R2A Ceiling: UNMATCHED_SENSITIVITY_ARM\n"
        "  VGGT: TIGHT_POINT_BAL | DINO: MV_HIGHER (-6.0 pp, -0.26 nat)\n"
        "  Cross-backbone R2A: 56/100 opp. signs (r = -0.388)\n"
        f"2B Blind Exact-Iso-1V: max|dAcc1|=0, max|du1|=0,\n"
        f"  |dK_err|=0, |dW_err|<={max_w_err:.2e}, |dwm_err|<={max_m_err:.2e}"
    )
    ax.text(0.98, 0.04, note, transform=ax.transAxes, ha="right", va="bottom", fontsize=7.3,
            color="#111111", zorder=10,
            bbox=dict(boxstyle="round,pad=0.33", facecolor="#F4F7FB", edgecolor=PAL["blue_main"], linewidth=0.9))

    fig.tight_layout(pad=1.5)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    PAPER_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    fig.savefig(OUT_PDF, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    fig.savefig(PAPER_PDF, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"[FIG3-BLIND] Wrote {OUT_PNG} ({OUT_PNG.stat().st_size} B) and {PAPER_PDF} ({PAPER_PDF.stat().st_size} B)")


if __name__ == "__main__":
    main()
