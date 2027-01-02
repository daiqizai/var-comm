# Academic Figure Skill & AgentFigureGallery Unified Asset Confirmation (TCCN Revision V3.3)
# Fig. 2 (figA1) Core SNR / IBO / Stale-CQI Sweeps -> AgentFigureGallery scaling_zoom + LineTrend -> param inherit
# Fig. 3 (figA2) 3-Step Component Attribution & Gate Activity Across 3 Datasets -> Forest / Lollipop + Progress Bars -> param inherit
# Fig. 4 (figA3) Exp A: Unscrambled Subband ICL 1/2/4-Ring 2D Chu & PA Knee Continuum -> LineTrend + Polar + BCa Forest -> param inherit
# Fig. 5 (figA4) Exp B: Frozen WL-DA Causal Gate Intervention, 10 dB PA x RX-I/Q & 12-36 dB IRR -> Forest + Grouped Dot-Bar + LineTrend -> param inherit
# Fig. 6 (figA5) Single-Carrier & 16-pt OFDM Waveform Invariance (WL-DA & Subband ICL) -> Broken-Floor Replicate Bars -> param inherit
# Fig. 7 (figA6) Billed Pilot Budget, Intra-Block CFO Drift & A800 Latency Scaling -> LineTrend + Speedup Wedge -> param inherit
# Fig. S1-S3     Supplemental Visual Plate, Optional Perceptual LoRA Pareto & Post-Hoc Fisher LDA -> image_plate + manifold_zoom -> param inherit
"""Rebuild the focused IEEE TCCN main figure suite (Fig. 2-7) and Supplemental figures (Fig. S1-S3)."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, ConnectionPatch, FancyBboxPatch, Patch, Rectangle, Wedge
from matplotlib.ticker import MaxNLocator
import numpy as np
from PIL import Image
from scipy.stats import gaussian_kde

from v31_publication_data import (
    D, D32, D33, W, Z, H, R, G, P, L, B, O, C, K, E, CO, LAT,
    ROOT, FIG, CACHE, row, accuracy, constellation, latency,
)

# Academic Figure Skill Nature/Cell/Science Color Palette -- COPY VERBATIM
CATEGORICAL = ["#2166AC", "#B2182B", "#1B7837", "#F1A340", "#762A83", "#666666"]
DIVERGING = ["#2166AC", "#F7F7F7", "#B2182B"]
SEQUENTIAL = ["#F7FBFF", "#6BAED6", "#08306B"]

STEMS = [
    "system_architecture",
    "main_comparison",
    "ci_and_probe_ablation",
    "uncertainty_and_operator_pca",
    "visual_rgb_plate",
    "rdp_and_multicbr",
    "overhead_nfe_latency",
]

SUPP_STEMS = [
    "figS1_visual_rgb_plate",
    "figS2_lora_rdp_and_multicbr",
    "figS3_fisher_operator_lda",
]

INK = "#142232"
SUB = "#4E6174"
SPINE = "#33475B"
BLUE = "#1B5AA3"      # 4-Ring 2D Chu / Gated WL-DA
NAVY = "#0D3B6E"      # WL-DA (EB-Shrink)
TEAL = "#117864"      # 2-Ring 2D Chu / Subband ICL (4-Ring + QPSK)
STEEL = "#2E7D96"     # 1-Ring 2D Chu
PURPLE = "#5B3E96"    # Subband ICL primary accent
VIOLET = "#762A83"    # 1-Ring ZC
GOLD = "#C87A0E"      # Gaussian / Random-Phase
RED = "#B2182B"       # Digital / High-PAPR Ramp / Forced g=1 penalty
GRAY = "#5C6C7D"      # SwinJSCC + LMMSE / Forced g=0
ORANGE = "#C8520A"    # Validation constant g* / Optional LoRA in Supp

CHAN_SHORT = {
    "C1": "AWGN",
    "C2": "Rapp PA",
    "C3": "Impulsive",
    "C4": "I/Q Imbalance",
    "C5": "Stale-CQI Fading",
}

STYLE = {
    W: ("Gated WL-DA (4-Ring + QPSK)", BLUE, "o", "-"),
    "JS": ("WL-DA (EB-Shrink)", NAVY, "o", "-"),
    Z: ("WL-DA (1-Ring ZC + QPSK)", STEEL, "v", "--"),
    H: ("Subband ICL (4-Ring + QPSK)", TEAL, "^", "--"),
    R: ("Subband ICL (1-Ring ZC, Raw)", VIOLET, "D", "-."),
    G: ("Subband ICL (Gaussian, Raw)", GOLD, "s", "--"),
    L: ("SwinJSCC + LMMSE", GRAY, "x", ":"),
    B: ("BPG + 5G NR (EVM-CQI)", RED, "P", "-"),
    P: ("+ Perc. LoRA", ORANGE, "d", "-"),
    O: ("Official SwinJSCC (0% pilot)", INK, "*", "--"),
    "NLG": ("Bayes NL-Genie", INK, "+", ":"),
    "Chu4_Raw": ("ICL (4-Ring 2D Chu, Raw)", BLUE, "o", "-"),
    "Chu2_Raw": ("ICL (2-Ring 2D Chu, Raw)", TEAL, "s", "--"),
    "Chu1_Raw": ("ICL (1-Ring 2D Chu, Raw)", STEEL, "v", "-."),
    "ZC1_Raw": ("ICL (1-Ring ZC, Raw)", VIOLET, "D", ":"),
    "Gauss_Raw": ("ICL (Gaussian, Raw)", GOLD, "^", ":"),
}

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7.0,
    "axes.titlesize": 7.35,
    "axes.titleweight": "bold",
    "axes.titlepad": 4.0,
    "axes.labelsize": 7.0,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": SPINE,
    "axes.linewidth": 0.58,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.58,
    "ytick.major.width": 0.58,
    "xtick.labelsize": 6.35,
    "ytick.labelsize": 6.35,
    "xtick.major.size": 2.2,
    "ytick.major.size": 2.2,
    "xtick.major.pad": 1.8,
    "ytick.major.pad": 1.8,
    "legend.fontsize": 6.35,
    "legend.frameon": False,
    "legend.handlelength": 1.7,
    "legend.columnspacing": 0.95,
    "legend.handletextpad": 0.40,
    "legend.borderaxespad": 0.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "svg.hashsalt": "v33tccn",
    "hatch.linewidth": 0.28,
    "mathtext.fontset": "dejavusans",
    "axes.axisbelow": True,
})

WIDTH = 7.16
PSNR = "PSNR (dB)"
AX = D["sweep_axes"]

CMAP_CONF = LinearSegmentedColormap.from_list(
    "cns_conf", ["#F8FAFC", "#D4E8F9", "#5D9ED4", "#1B5AA3", "#0D3B6E"], N=256
)


def lighten(hex_color: str, factor: float = 0.36) -> tuple[float, float, float]:
    r, g, b = to_rgb(hex_color)
    return (1.0 - (1.0 - r) * factor, 1.0 - (1.0 - g) * factor, 1.0 - (1.0 - b) * factor)


def darken(hex_color: str, factor: float = 0.78) -> tuple[float, float, float]:
    r, g, b = to_rgb(hex_color)
    return (r * factor, g * factor, b * factor)


def canvas(height: float):
    return plt.figure(figsize=(WIDTH, height), facecolor="white")


def cns_letter(f, letter: str, x: float, y: float):
    f.text(x, y, letter, fontsize=9.6, fontweight="bold", color="#0F1B29", ha="left", va="top")


def axis(f, x, y, w, h, title="", xlabel="", ylabel=PSNR, box: bool = False):
    a = f.add_axes([x, y, w, h])
    if title:
        a.set_title(title, loc="left", pad=3.8, fontsize=7.25, fontweight="bold", color=INK)
    a.set_xlabel(xlabel)
    a.set_ylabel(ylabel)
    a.yaxis.set_major_locator(MaxNLocator(5))
    a.grid(False)
    if box:
        for sp in a.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.55)
            sp.set_color("#8B9EB0")
    a.margins(x=0.07, y=0.12)
    return a


def save_stem(f, base: Path):
    f.savefig(base.with_suffix(".pdf"), dpi=600, facecolor="white", metadata={"CreationDate": None})
    f.savefig(base.with_suffix(".svg"), dpi=600, facecolor="white", metadata={"Date": None})
    f.savefig(base.with_suffix(".png"), dpi=600, facecolor="white", metadata={})
    plt.close(f)


def save_cns_figure(f, n: int):
    save_stem(f, FIG / f"figA{n}_{STEMS[n]}")


def style(t):
    label, color, marker, ls = STYLE[t]
    is_hero = t in (W, "JS", "Chu4_Raw")
    is_unfilled = marker in ("x", "+")
    kw = dict(
        color=color,
        marker=marker,
        ls=ls,
        ms=4.2 if t == O else (3.8 if is_hero else 3.1),
        lw=1.65 if is_hero else (1.25 if t in (H, "Chu2_Raw") else 1.0),
        zorder=7 if is_hero else (6 if t in (H, "Chu2_Raw") else 4),
        label=label,
    )
    if not is_unfilled:
        kw.update(
            mfc=color if (is_hero or t == O) else "white",
            mec="white" if is_hero else color,
            mew=0.68 if is_hero else 0.80,
        )
    return kw


def legend(f, tags, x, y, n, **kw):
    handles = [Line2D([], [], **style(t)) for t in tags]
    f.legend(handles=handles, loc="center", bbox_to_anchor=(x, y), ncol=n, **kw)


def trend(a, x, vals, t, ribbon: bool = True):
    xs = np.asarray(x, dtype=float)
    ys = np.asarray([r[0] for r in vals], dtype=float)
    sd = np.asarray([r[1] for r in vals], dtype=float) if len(vals[0]) == 9 else None
    opts = style(t)
    if sd is not None and ribbon and t in (W, "JS", H, "Chu4_Raw", "Chu2_Raw"):
        a.fill_between(xs, ys - sd, ys + sd, color=opts["color"], alpha=0.13 if t in (W, "Chu4_Raw") else 0.08, lw=0, zorder=2)
    a.errorbar(xs, ys, yerr=sd, **opts, capsize=1.2, elinewidth=0.62, ecolor=opts["color"])
    return xs, ys


def shade_advantage(a, xs, y_hero, y_ref, color=BLUE, alpha=0.10):
    xs = np.asarray(xs, dtype=float)
    yh = np.asarray(y_hero, dtype=float)
    yr = np.asarray(y_ref, dtype=float)
    a.fill_between(xs, yr, yh, where=(yh >= yr), interpolate=True, color=color, alpha=alpha, lw=0, zorder=1)


def delta_arrow(a, x_pos: float, y_lo: float, y_hi: float, text: str, color: str = BLUE,
                text_dx: float = 0.0, ha: str = "right", fontsize: float = 5.5):
    a.annotate(
        "", xy=(x_pos, y_hi), xytext=(x_pos, y_lo),
        arrowprops=dict(arrowstyle="<->", color=color, lw=0.90, shrinkA=0.8, shrinkB=0.8, mutation_scale=6.5),
        zorder=8,
    )
    a.text(
        x_pos + text_dx, 0.5 * (y_lo + y_hi), text,
        color=color, fontsize=fontsize, fontweight="bold", ha=ha, va="center",
        bbox=dict(boxstyle="round,pad=0.13", fc="white", ec="none", alpha=0.90),
        zorder=9,
    )


# ===========================================================================
# Fig. 2 (figA1): Compact 4-Panel Operating Sweeps & Digital Outage Boundary
#   (a) AWGN (1-18 dB)  (b) Rapp PA (IBO 0-6 dB)
#   (c) Impulsive Noise + Zoom  (d) Multipath Matched vs. Stale CQI Outage
# ===========================================================================
def main_plot():
    f = canvas(2.74)
    tags = [B, L, G, R, H, W]
    legend(f, [O, *tags], 0.50, 0.940, 4, fontsize=6.00, columnspacing=0.72)

    # (a) AWGN
    cns_letter(f, "a", 0.008, 0.825)
    ax_a = axis(f, 0.062, 0.195, 0.184, 0.565, "AWGN link", "SNR (dB)", PSNR)
    x_awgn = AX["AWGN"]
    curves_a = {t: [row(f"AWGN{v}", t) for v in x_awgn] for t in tags}
    shade_advantage(ax_a, x_awgn, [r[0] for r in curves_a[W]], [r[0] for r in curves_a[B]], color=BLUE, alpha=0.10)
    for t in tags:
        trend(ax_a, x_awgn, curves_a[t], t)
    trend(ax_a, x_awgn, [row(f"AWGN{v}", O) for v in x_awgn], O, ribbon=False)
    ax_a.set_xticks(x_awgn)
    ax_a.text(13.2, 24.15, "Digital leads\npiloted JSCC ≥13 dB", fontsize=4.65, color=RED, fontweight="bold", ha="center",
              bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88))

    # (b) Rapp PA across IBO
    cns_letter(f, "b", 0.264, 0.825)
    ax_b = axis(f, 0.304, 0.195, 0.184, 0.565, "Rapp PA (12 dB)", "IBO (dB)", "")
    x_rapp = AX["Rapp"]
    curves_b = {t: [row(f"Rapp{v}", t) for v in x_rapp] for t in tags}
    shade_advantage(ax_b, x_rapp, [r[0] for r in curves_b[H]], [r[0] for r in curves_b[R]], color=TEAL, alpha=0.13)
    for t in tags:
        trend(ax_b, x_rapp, curves_b[t], t)
    ax_b.set_xticks(x_rapp)
    ax_b.set_ylim(25.72, 28.34)
    ax_b.text(0.04, 0.95, "Pilot-CQI: 100% out\n(IBO ≤ 2 dB)", transform=ax_b.transAxes,
              fontsize=4.8, color=RED, fontweight="bold", ha="left", va="top",
              bbox=dict(boxstyle="round,pad=0.14", fc="#FDF2F4", ec="#E4B4BE", lw=0.45))

    # (c) Middleton-A Impulsive Noise + Zoom
    cns_letter(f, "c", 0.506, 0.825)
    ax_c = axis(f, 0.546, 0.195, 0.184, 0.565, "Impulsive noise", "SNR (dB)", "")
    x_mid = AX["Middleton"]
    curves_c = {t: [row(f"Middleton{v}", t) for v in x_mid] for t in tags}
    shade_advantage(ax_c, x_mid, [r[0] for r in curves_c[W]], [r[0] for r in curves_c[B]], color=BLUE, alpha=0.09)
    for t in tags:
        trend(ax_c, x_mid, curves_c[t], t)
    ax_c.set_xticks(x_mid)
    ax_c.set_ylim(23.85, 29.9)
    delta_arrow(ax_c, 11.7, curves_c[B][-1][0] + 0.12, curves_c[W][-1][0] - 0.12,
                f"+{curves_c[W][-1][0] - curves_c[B][-1][0]:.1f} dB",
                color=BLUE, text_dx=-0.30, ha="right", fontsize=5.2)

    # (d) Multipath Fading under Matched & Stale CQI (Analog top, Digital cliff bottom)
    cns_letter(f, "d", 0.748, 0.825)
    ax_d1 = axis(f, 0.790, 0.465, 0.192, 0.295, "Multipath (4 dB)", "", "")
    x_st = AX["stale"]
    for t in [L, G, H, W]:
        trend(ax_d1, x_st, [row(f"stale{v}", t) for v in x_st], t)
    ax_d1.set_xticks(x_st)
    ax_d1.tick_params(labelbottom=False)
    ax_d1.yaxis.set_major_locator(MaxNLocator(3))
    ax_d1.text(10.0, 25.19, "Flat analog JSCC", fontsize=4.95, color=BLUE, fontweight="bold", ha="center")

    ax_d2 = axis(f, 0.790, 0.195, 0.192, 0.205, "", "Nominal CQI (dB)", "")
    ax_d2.axvspan(6.2, 16.6, color="#FDF2F4", alpha=0.95, zorder=0)
    trend(ax_d2, x_st, [row(f"stale{v}", B) for v in x_st], B)
    ax_d2.set_xlim(3.4, 16.6)
    ax_d2.set_xticks(x_st)
    ax_d2.set_yticks([13, 17, 21])
    ax_d2.text(11.4, 16.8, "100% digital outage\n(stale CQI ≥ 7 dB)", ha="center", va="center",
               fontsize=4.95, color=RED, fontweight="bold")
    save_cns_figure(f, 1)


# ===========================================================================
# Fig. 3 (figA2): 3-Step Component Attribution Across 3 Datasets & Gate Activity
#   Upgraded CNS vector version of tccn_revision/pilot_evidence.pdf:
#   (a) Pilot bank in Unscrambled ICL (Chu-4R - ZC)
#   (b) QPSK Scrambling in Fixed Chu-4R ICL (QPSK - Raw)
#   (c) Matched Receiver (WL-DA - ICL, fixed Chu-4R + QPSK)
#   (d) Kodak24 Frame-Level Positive WL Gate Activation (g_WL > 0, %)
# ===========================================================================
def probes():
    f = canvas(3.08)
    datasets = [(K, "Kodak24", "#006B66", "o"), (E, "ImageNet-Ext200", "#C55113", "s"), (CO, "COCO-Val200", "#1B5AA3", "^")]
    ch_names = ["AWGN\n(10 dB)", "Rapp PA\n(12 dB)", "Impulsive\n(8 dB)", "I/Q Imbal.\n(10 dB)", "Stale CQI\n(4 dB)"]
    y_base = np.arange(len(C))[::-1]

    panels = [
        (0.098, 0.212, "ICL_pilot_given_raw", "a", "Step 1: Pilot bank in ICL", "Chu-4R − ZC (no scrambling)", (-0.06, 0.45)),
        (0.336, 0.212, "ICL_scram_given_chu4", "b", "Step 2: Scrambling in ICL", "QPSK − Raw (fixed Chu-4R)", (-0.06, 0.46)),
        (0.574, 0.194, "Matched_WLDA_minus_ChuICL", "c", "Step 3: Matched receiver", "WL-DA − ICL (Chu-4R + QPSK)", (-0.03, 0.165)),
    ]
    for idx_p, (x0, pw, eff_key, let, title, sub_t, xlim) in enumerate(panels):
        cns_letter(f, let, x0 - 0.088 if idx_p == 0 else x0 - 0.022, 0.930)
        ax = axis(f, x0, 0.180, pw, 0.610, "", "Paired ΔPSNR (dB)", "")
        ax.set_title(title, loc="left", pad=12.5, fontsize=7.15, fontweight="bold", color=INK)
        ax.text(0.0, 1.022, sub_t, transform=ax.transAxes, fontsize=5.75, color=SUB, ha="left", va="bottom")
        ax.axvline(0.0, color=SPINE, lw=0.72, ls="--", zorder=1)
        for ic, c in enumerate(C):
            yp = y_base[ic]
            if ic % 2 == 1:
                ax.axhspan(yp - 0.44, yp + 0.44, color="#F4F7FA", zorder=0)
            for id_s, (ds_k, _, col, mk) in enumerate(datasets):
                d_val, lo, hi, _, _, _, p_holm = D32["n1_factorial_effects"][ds_k][c][eff_key]
                y_off = yp + (1 - id_s) * 0.23
                ax.plot([lo, hi], [y_off, y_off], color=col, lw=1.15, zorder=3)
                ax.plot([lo, lo], [y_off - 0.06, y_off + 0.06], color=col, lw=0.85, zorder=3)
                ax.plot([hi, hi], [y_off - 0.06, y_off + 0.06], color=col, lw=0.85, zorder=3)
                sig = p_holm < 0.05
                ax.scatter([d_val], [y_off], marker=mk, s=21,
                           facecolor=col if sig else "white", edgecolor=col, linewidth=0.90, zorder=5)
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.55, len(C) - 0.45)
        ax.set_yticks(y_base, ch_names if idx_p == 0 else [""] * len(C), fontsize=6.25)

    # (d) Kodak24 Frame-Level WL Gate Activation (g_WL > 0, %)
    cns_letter(f, "d", 0.778, 0.930)
    ax_g = axis(f, 0.798, 0.180, 0.170, 0.610, "", "Frames with g > 0 (%)", "")
    ax_g.set_title("WL-DA gate (Kodak24)", loc="left", pad=12.5, fontsize=7.15, fontweight="bold", color=INK)
    ax_g.text(0.0, 1.022, "Raw vs. QPSK payload", transform=ax_g.transAxes, fontsize=5.75, color=SUB, ha="left", va="bottom")
    for ic, c in enumerate(C):
        yp = y_base[ic]
        if ic % 2 == 1:
            ax_g.axhspan(yp - 0.44, yp + 0.44, color="#F4F7FA", zorder=0)
        g_raw = 100.0 * D32["n1_gate_scrambling_diagnostic"][c]["Chu4_Raw_WLDA"]["active_frac"]
        g_qpsk = 100.0 * D32["n1_gate_scrambling_diagnostic"][c]["Chu4_Scram_WLDA"]["active_frac"]
        ax_g.barh(yp + 0.15, g_raw, height=0.23, color=lighten(GRAY, 0.45), edgecolor=GRAY, lw=0.65, zorder=3)
        ax_g.barh(yp - 0.15, g_qpsk, height=0.23, color=TEAL, edgecolor=darken(TEAL, 0.8), lw=0.65, zorder=4)
        ax_g.text(min(g_raw + 2.5, 97.0) if g_raw < 85 else g_raw - 3.0, yp + 0.15,
                  f"{g_raw:.1f}%" if g_raw < 99.9 else "100%",
                  va="center", ha="left" if g_raw < 85 else "right",
                  fontsize=5.2, color=INK if g_raw < 85 else "white", fontweight="bold", zorder=6)
        ax_g.text(min(g_qpsk + 2.5, 97.0) if g_qpsk < 85 else g_qpsk - 3.0, yp - 0.15,
                  f"{g_qpsk:.2f}%" if g_qpsk < 10 else ("100%" if g_qpsk > 99.9 else f"{g_qpsk:.1f}%"),
                  va="center", ha="left" if g_qpsk < 85 else "right",
                  fontsize=5.2, color=TEAL if g_qpsk < 85 else "white", fontweight="bold", zorder=6)
    ax_g.set_xlim(0, 108)
    ax_g.set_xticks([0, 50, 100])
    ax_g.set_ylim(-0.55, len(C) - 0.45)
    ax_g.set_yticks(y_base, [""] * len(C))

    # Unified legend strip at bottom
    leg_handles = [
        Line2D([], [], ls="-", lw=1.15, color=col, marker=mk, ms=4.5, mfc=col, mec=col, label=lbl)
        for _, lbl, col, mk in datasets
    ] + [
        Line2D([], [], ls="", marker="o", ms=4.5, mfc=INK, mec=INK, label="Holm p < 0.05"),
        Line2D([], [], ls="", marker="o", ms=4.5, mfc="white", mec=INK, mew=0.9, label="Holm p ≥ 0.05"),
        Patch(facecolor=lighten(GRAY, 0.45), edgecolor=GRAY, lw=0.65, label="WL-DA Raw"),
        Patch(facecolor=TEAL, edgecolor=darken(TEAL, 0.8), lw=0.65, label="WL-DA + QPSK"),
    ]
    f.legend(handles=leg_handles, loc="center", bbox_to_anchor=(0.50, 0.036), ncol=7,
             fontsize=5.95, columnspacing=0.80, handletextpad=0.35)
    save_cns_figure(f, 2)


# ===========================================================================
# Fig. 4 (figA3): Experiment A — Unscrambled Subband ICL 1/2/4-Ring 2D Chu &
#                 Proposition 1 PA Knee Sharpness Continuum
#   (a) Analytical Prop. 1 Bussgang Gain MSE + Polar Multi-Ring Knee Schematic
#   (b) Unscrambled Subband ICL PSNR across PA Knee Sharpness + Pure AM/AM Control
#   (c) Paired Multi-Ring Contrasts (4R-1R, 2R-1R, 4R-2R) Across Kodak24 & ImageNet-Ext200
# ===========================================================================
def fisher():
    f = canvas(3.15)
    pa_keys = ["Saleh", "Rapp_p1", "Rapp", "Rapp_p4", "SoftLimiter"]
    pa_ticks = ["Saleh", "Rapp\np=1", "Rapp\np=2", "Rapp\np=4", "Soft\nLimiter"]
    xs = np.arange(len(pa_keys))

    # (a) Prop. 1 Analytical Bussgang Gain MSE (12 dB, IBO = 1 dB) + Polar Inset
    cns_letter(f, "a", 0.008, 0.895)
    ax_a = axis(f, 0.066, 0.210, 0.246, 0.585, "Prop. 1 Bussgang gain MSE", "PA knee sharpness →", "LS gain MSE (12 dB)")
    mse_map = {}
    n0_over_4 = (10.0 ** (-12.0 / 10.0)) / 4.0
    v33_pmode = {"ZC_1Ring": "chu1", "CO_2Ring": "chu2", "Chu_CO_4Ring": "chu4"}
    for pkey, lbl, col, mk, ls in [
        ("ZC_1Ring", "1-Ring (Chu / ZC)", STEEL, "v", "-."),
        ("Gaussian_frame64", "Gaussian (frame)", GOLD, "^", ":"),
        ("CO_2Ring", "2-Ring 2D Chu (2+2)", TEAL, "s", "--"),
        ("Chu_CO_4Ring", "4-Ring 2D Chu", BLUE, "o", "-"),
    ]:
        if pkey in v33_pmode:
            pm = v33_pmode[pkey]
            vals = [D33["pilot_v33_waveforms"][pm]["pa_ibo1_bias_sq"][fam] + n0_over_4 for fam in pa_keys]
        else:
            vals = [D32["n2_pa_theory"][f"{fam}_1"]["pilots"][pkey]["mse_12dB"] for fam in pa_keys]
        mse_map[pkey] = vals
        ax_a.plot(xs, vals, color=col, marker=mk, ls=ls, ms=3.5,
                  mfc=col if pkey == "Chu_CO_4Ring" else "white",
                  mec="white" if pkey == "Chu_CO_4Ring" else col, mew=0.75,
                  lw=1.55 if pkey == "Chu_CO_4Ring" else 1.15, label=lbl, zorder=5 if "Ring" in lbl else 3)
    ax_a.fill_between(xs, mse_map["Chu_CO_4Ring"], mse_map["ZC_1Ring"], color=BLUE, alpha=0.10, lw=0, zorder=1)
    ax_a.axhline(0.0158, color="#64748B", lw=0.65, ls=":", zorder=2)
    ax_a.set_ylim(-0.004, 0.214)
    ax_a.text(2.15, 0.0045, r"Noise floor $N_0/4$", fontsize=5.0, color="#475569", ha="center", va="center")
    delta_arrow(ax_a, 4.0, mse_map["Chu_CO_4Ring"][-1] + 0.006, mse_map["ZC_1Ring"][-1] - 0.006,
                "8.1× lower\ngain MSE", color=BLUE, text_dx=-0.16, ha="right", fontsize=5.1)
    ax_a.set_xticks(xs, pa_ticks, fontsize=5.95)

    # Polar inset inside upper-left open area of (a)
    ins = f.add_axes([0.082, 0.515, 0.108, 0.255], aspect="equal", xlim=(-1.62, 1.62), ylim=(-1.62, 1.72))
    ins.axis("off")
    ins.add_patch(Wedge((0, 0), 1.50, 0, 360, width=0.50, facecolor="#FDE8E8", edgecolor="none", alpha=0.60, zorder=0))
    ins.add_patch(Circle((0, 0), 1.00, facecolor="white", edgecolor="#94A3B8", lw=0.55, ls=":", zorder=1))
    for z, col in zip(constellation(), [RED, GOLD, TEAL, BLUE]):
        ins.add_patch(Circle((0, 0), abs(z), fill=False, ec=col, lw=0.72, alpha=0.88, zorder=3))
        ins.scatter([z.real], [z.imag], s=16, facecolor=col, edgecolor="white", linewidth=0.5, zorder=6)
    ins.text(0.0, 1.60, "Outer zone r > 1", ha="center", va="center", fontsize=4.5, color=RED, fontweight="bold")

    # (b) Exp A: Unscrambled Subband ICL 1/2/4-Ring 2D Chu across PA Laws (Kodak24)
    cns_letter(f, "b", 0.340, 0.895)
    ax_b = axis(f, 0.388, 0.210, 0.268, 0.585, "Unscrambled Subband ICL (Exp. A)", "PA law (12 dB, IBO = 1 dB)", PSNR)
    pa_conds_b = ["PA_Saleh_ibo1", "PA_Rapp_p1_ibo1", "PA_Rapp_ibo1", "PA_Rapp_p4_ibo1", "PA_SoftLimiter_ibo1", "PA_HardClipAM_ibo1"]
    pa_ticks_b = ["Saleh", "Rapp\np=1", "Rapp\np=2", "Rapp\np=4", "Soft\nLim.", "Pure\nAM"]
    xb = np.arange(len(pa_conds_b))
    ea_k = D33["expA_pa_continuum"][K]
    arm_series = [
        ("Chu4_Raw", "Chu4_Raw_ICL"),
        ("Chu2_Raw", "Chu2_Raw_ICL"),
        ("Chu1_Raw", "Chu1_Raw_ICL"),
        ("ZC1_Raw", "ZC1_Raw_ICL"),
        ("Gauss_Raw", "Gauss_Raw_ICL"),
    ]
    y_b_map = {}
    for s_tag, j_key in arm_series:
        vals = [ea_k[c]["arms"][j_key]["psnr"] for c in pa_conds_b]
        y_b_map[s_tag] = [v[0] for v in vals]
        # Connect the 5 AM/PM laws continuously; plot pure AM/AM control at x=5 separated by vertical dashed divider
        trend(ax_b, xb[:5], vals[:5], s_tag)
        opts_pt = style(s_tag)
        opts_pt["ls"] = "none"
        ax_b.errorbar([xb[5]], [vals[5][0]], yerr=[vals[5][1]], **opts_pt, capsize=1.2, elinewidth=0.6)
    shade_advantage(ax_b, xb[:5], y_b_map["Chu4_Raw"][:5], y_b_map["Chu1_Raw"][:5], color=BLUE, alpha=0.12)
    ax_b.axvline(4.52, color="#94A3B8", lw=0.70, ls="--", zorder=2)
    delta_arrow(ax_b, 4.0, y_b_map["Chu1_Raw"][4] + 0.08, y_b_map["Chu4_Raw"][4] - 0.08,
                f"+{y_b_map['Chu4_Raw'][4] - y_b_map['Chu1_Raw'][4]:.2f} dB",
                color=BLUE, text_dx=-0.15, ha="right", fontsize=5.2)
    ax_b.set_xticks(xb, pa_ticks_b, fontsize=5.8)

    # (c) Paired Ring-Count Contrasts (95% BCa CIs, Kodak24 & ImageNet-Ext200)
    cns_letter(f, "c", 0.684, 0.895)
    ax_c = axis(f, 0.785, 0.210, 0.198, 0.585, "Multi-ring vs. 1-Ring Chu", "Paired ΔPSNR (dB)", "")
    ax_c.axvline(0.0, color=SPINE, lw=0.72, ls="--", zorder=1)
    rows_c = [
        ("Saleh (Kodak)", D33["expA_pa_continuum"][K]["PA_Saleh_ibo1"]["primary_contrasts"]),
        ("Saleh (ImgNet)", D33["expA_pa_continuum"][E]["PA_Saleh_ibo1"]["primary_contrasts"]),
        ("Pure AM (ImgNet)", D33["expA_pa_continuum"][E]["PA_HardClipAM_ibo1"]["primary_contrasts"]),
        ("Rapp p=2 (Kodak)", D33["expA_core_unscrambled_icl"][K]["C2"]["primary_contrasts"]),
        ("Rapp p=2 (ImgNet)", D33["expA_core_unscrambled_icl"][E]["C2"]["primary_contrasts"]),
        ("Rapp p=2 (COCO)", D33["expA_core_unscrambled_icl"][CO]["C2"]["primary_contrasts"]),
        ("Rapp p=4 (Kodak)", D33["expA_pa_continuum"][K]["PA_Rapp_p4_ibo1"]["primary_contrasts"]),
        ("SoftLim (Kodak)", D33["expA_pa_continuum"][K]["PA_SoftLimiter_ibo1"]["primary_contrasts"]),
        ("SoftLim (ImgNet)", D33["expA_pa_continuum"][E]["PA_SoftLimiter_ibo1"]["primary_contrasts"]),
    ]
    yc = np.arange(len(rows_c))[::-1]
    for idx_r, (rlbl, cdict) in enumerate(rows_c):
        yp = yc[idx_r]
        if idx_r % 2 == 1:
            ax_c.axhspan(yp - 0.44, yp + 0.44, color="#F4F7FA", zorder=0)
        for dy_o, ckey, col, mk in [(0.14, "Chu4_minus_Chu1", BLUE, "o"), (-0.14, "Chu2_minus_Chu1", TEAL, "s")]:
            ent = cdict[ckey]
            assert "p_holm" in ent, f"Missing p_holm for {rlbl} {ckey}"
            sig = ent["p_holm"] < 0.05
            ax_c.plot([ent["bca_lo"], ent["bca_hi"]], [yp + dy_o, yp + dy_o], color=col, lw=1.1, zorder=3)
            ax_c.scatter([ent["delta"]], [yp + dy_o], marker=mk, s=18,
                         facecolor=col if sig else "white", edgecolor=col, linewidth=0.85, zorder=5)
    ax_c.set_yticks(yc, [r[0] for r in rows_c], fontsize=5.65)
    ax_c.set_xlim(-0.18, 2.32)
    ax_c.set_ylim(-0.55, len(rows_c) - 0.45)

    legend(f, ["Chu4_Raw", "Chu2_Raw", "Chu1_Raw", "ZC1_Raw", "Gauss_Raw"],
           0.50, 0.042, 5, fontsize=5.95, columnspacing=0.80)
    save_cns_figure(f, 3)


# ===========================================================================
# Fig. 5 (figA4): Experiment B — Frozen WL-DA Causal Gate Intervention (g* = 0.21),
#                 10 dB 2x2 PA x RX-I/Q Compound Test, and 12-36 dB IRR Boundary
# ===========================================================================
def plate():
    f = canvas(3.22)
    g_star = D33["validation_g_star"]["g_star"]
    eb_k = D33["expB_gate_intervention"][K]
    eb_e = D33["expB_gate_intervention"][E]

    # (a) Paired Adaptive - Fixed g* (95% BCa) Across Core 5 Links + Worst-Case Loss Callout
    cns_letter(f, "a", 0.008, 0.905)
    ax_a = axis(f, 0.098, 0.215, 0.206, 0.615, f"Adaptive vs. val g*={g_star:.2f}", "Paired ΔPSNR: Adaptive − g* (dB)", "")
    ax_a.axvline(0.0, color=SPINE, lw=0.72, ls="--", zorder=1)
    y5 = np.arange(len(C))[::-1]
    ch5_lbls = ["AWGN", "Rapp PA", "Impulsive", "I/Q Imbal.", "Stale CQI"]
    for ic, c in enumerate(C):
        yp = y5[ic]
        if ic % 2 == 1:
            ax_a.axhspan(yp - 0.44, yp + 0.44, color="#F4F7FA", zorder=0)
        for dy_o, src_d, col, mk, dlbl in [(0.14, eb_k, BLUE, "o", "Kodak24"), (-0.14, eb_e, "#C55113", "s", "ImageNet-Ext200")]:
            ent = src_d[c]["contrasts"]["adaptive_minus_gval"]
            ax_a.plot([ent["bca_lo"], ent["bca_hi"]], [yp + dy_o, yp + dy_o], color=col, lw=1.2, zorder=3)
            ax_a.scatter([ent["delta"]], [yp + dy_o], marker=mk, s=22, facecolor=col, edgecolor="white", linewidth=0.55, zorder=5)
    ax_a.set_yticks(y5, ch5_lbls, fontsize=6.15)
    ax_a.set_xlim(-0.03, 0.41)
    ax_a.set_ylim(-0.55, len(C) - 0.45)
    ax_a.legend(
        handles=[
            Line2D([], [], color=BLUE, marker="o", ms=3.8, lw=1.1, label="Kodak24"),
            Line2D([], [], color="#C55113", marker="s", ms=3.8, lw=1.1, label="ImageNet-Ext200"),
        ],
        loc="lower right",
        fontsize=5.05,
        handlelength=1.1,
    )
    wc_e = D33["expB_mixture_and_worst_case"]["ImageNet_Ext200__Core5_C1_to_C5"]["worst_condition_degradation"]
    ax_a.text(0.97, 0.96,
              f"Worst fixed loss:\n"
              f"g=0: {wc_e['WLDA_g0']['policy_minus_adaptive_dB']:.2f} dB (I/Q)\n"
              f"g=1: {wc_e['WLDA_g1']['policy_minus_adaptive_dB']:.2f} dB (Fade)\n"
              f"g* : {wc_e['WLDA_gval']['policy_minus_adaptive_dB']:.2f} dB (I/Q)",
              transform=ax_a.transAxes, fontsize=4.85, color=INK, ha="right", va="top",
              bbox=dict(boxstyle="round,pad=0.18", fc="#F8FAFC", ec="#CBD5E1", lw=0.55))

    # (b) Same-SNR (10 dB) 2x2 {TX PA} x {RX I/Q} Compound Impairment Test (ImageNet-Ext200)
    cns_letter(f, "b", 0.330, 0.905)
    ax_b = axis(f, 0.376, 0.215, 0.240, 0.615, "10 dB 2×2 compound (ImageNet)", "Impairment state (true = nom = 10 dB)", "ΔPSNR vs. Adaptive (dB)")
    comp_conds = ["Comp10_Clean", "Comp10_PA", "Comp10_IQ", "Comp10_PA_IQ"]
    comp_lbls = ["Clean\nAWGN", "TX PA\nonly", "RX I/Q\nonly", "TX PA +\nRX I/Q"]
    ax_b.axhline(0.0, color=BLUE, lw=1.25, ls="-", zorder=3)
    pol_specs = [
        ("WLDA_g0", "Forced g = 0", GRAY, "v", "--"),
        ("WLDA_gval", f"Val constant g* = {g_star:.2f}", ORANGE, "s", "-."),
        ("WLDA_g1", "Forced g = 1", RED, "D", ":"),
        ("Chu4_Scram_ICL", "Subband ICL (4R + QPSK)", TEAL, "^", "--"),
    ]
    xc = np.arange(len(comp_conds))
    for pkey, plbl, col, mk, ls in pol_specs:
        diffs = [
            eb_e[c]["policies"][pkey]["psnr"][0] - eb_e[c]["policies"]["WLDA_adaptive"]["psnr"][0]
            for c in comp_conds
        ]
        ax_b.plot(xc, diffs, color=col, marker=mk, ls=ls, ms=3.8, mfc="white", mec=col, mew=0.85, lw=1.15, label=plbl, zorder=5)
    ax_b.set_xticks(xc, comp_lbls, fontsize=5.90)
    ax_b.set_ylim(-1.05, 0.10)
    ax_b.annotate(
        "Adaptive g=1.0:\n+0.15 dB vs. g*\n+0.17 dB vs. ICL",
        xy=(2.96, -0.17), xytext=(1.95, -0.58),
        fontsize=4.95, color=BLUE, fontweight="bold", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.16", fc="#EEF5FD", ec="#9BC0E6", lw=0.5),
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.8, mutation_scale=6),
        zorder=8,
    )

    # (c) Practical 12-36 dB IRR Transition + Smoothing-Locked Branch Control + Weights
    cns_letter(f, "c", 0.654, 0.905)
    irr_vals = [12, 16, 20, 24, 28, 32, 36]
    ax_c1 = axis(f, 0.700, 0.465, 0.268, 0.365, "IRR transition & smoothing lock", "", PSNR)
    y_adap = [eb_k[f"IRR{v}"]["policies"]["WLDA_adaptive"]["psnr"][0] for v in irr_vals]
    y_nosm = [eb_k[f"IRR{v}"]["policies"]["WLDA_adaptive_nosmooth"]["psnr"][0] for v in irr_vals]
    y_gval = [eb_k[f"IRR{v}"]["policies"]["WLDA_gval"]["psnr"][0] for v in irr_vals]
    y_js = [D32["n6_irr_sweep"][f"IRR{v}"]["N6_JS_Smooth_Ours"][0] for v in irr_vals]
    y_icl = [D32["n6_irr_sweep"][f"IRR{v}"]["Chu_ICL"][0] for v in irr_vals]

    ax_c1.plot(irr_vals, y_adap, color=BLUE, marker="o", ms=3.4, lw=1.55, label="Adaptive WL-DA", zorder=6)
    ax_c1.plot(irr_vals, y_nosm, color=PURPLE, marker="s", ms=3.1, mfc="white", mew=0.8, ls="--", lw=1.2, label="Adaptive (no-smooth lock)", zorder=5)
    ax_c1.plot(irr_vals, y_gval, color=ORANGE, marker="D", ms=2.9, mfc="white", mew=0.8, ls="-.", lw=1.05, label=f"Fixed g*={g_star:.2f}", zorder=4)
    ax_c1.plot(irr_vals, y_icl, color=TEAL, marker="^", ms=3.0, mfc="white", mew=0.8, ls=":", lw=1.05, label="Subband ICL", zorder=4)
    ax_c1.plot(irr_vals, y_js, color=NAVY, marker="o", ms=2.8, ls="-", lw=1.1, alpha=0.85, label="WL-DA (EB-Shrink)", zorder=5)
    shade_advantage(ax_c1, irr_vals, y_nosm, y_adap, color=PURPLE, alpha=0.13)
    ax_c1.set_xticks(irr_vals)
    ax_c1.tick_params(labelbottom=False)
    ax_c1.set_ylim(27.45, 28.22)

    ax_c2 = axis(f, 0.700, 0.215, 0.268, 0.190, "", "Image rejection ratio IRR (dB)", "Weight")
    g_ad = [eb_k[f"IRR{v}"]["policies"]["WLDA_adaptive"]["gate"]["gate_mean"] for v in irr_vals]
    s_ad = [eb_k[f"IRR{v}"]["policies"]["WLDA_adaptive"]["gate"]["smoothing_mean"] for v in irr_vals]
    s_eb = [D32["n6_irr_gates"][f"IRR{v}"]["N6_JS_Smooth_Ours"]["smoothing_mean"] for v in irr_vals]
    ax_c2.plot(irr_vals, g_ad, color=BLUE, marker="o", ms=2.7, lw=1.25, label=r"$g_{\rm WL}$")
    ax_c2.plot(irr_vals, s_ad, color=RED, marker="x", ms=3.0, ls=":", lw=1.05, label=r"$\lambda$ (fixed)")
    ax_c2.plot(irr_vals, s_eb, color=NAVY, marker="^", ms=2.7, mfc="white", ls="--", lw=1.05, label=r"$\lambda_{\rm EB}$")
    ax_c2.set_xticks(irr_vals)
    ax_c2.set_yticks([0, 0.5, 1])
    ax_c2.set_ylim(-0.08, 1.10)
    ax_c2.legend(loc="center right", fontsize=5.1, handlelength=1.0)

    # Bottom shared policy legend for panels (b)-(c) (dataset encoding is isolated inside panel (a))
    handles_all = [
        Line2D([], [], color=BLUE, marker="o", ms=3.8, lw=1.5, label="Adaptive WL-DA"),
        Line2D([], [], color=GRAY, marker="v", mfc="white", ms=3.6, ls="--", lw=1.1, label="Forced g = 0"),
        Line2D([], [], color=ORANGE, marker="s", mfc="white", ms=3.6, ls="-.", lw=1.1, label=f"Val g* = {g_star:.2f}"),
        Line2D([], [], color=RED, marker="D", mfc="white", ms=3.6, ls=":", lw=1.1, label="Forced g = 1"),
        Line2D([], [], color=PURPLE, marker="s", mfc="white", ms=3.6, ls="--", lw=1.15, label="No-smooth lock"),
        Line2D([], [], color=NAVY, marker="o", ms=3.4, lw=1.1, label="WL-DA (EB-Shrink)"),
        Line2D([], [], color=TEAL, marker="^", mfc="white", ms=3.6, ls="--", lw=1.1, label="Subband ICL"),
    ]
    f.legend(handles=handles_all, loc="center", bbox_to_anchor=(0.64, 0.042), ncol=4,
             fontsize=5.55, columnspacing=0.85, handletextpad=0.30, labelspacing=0.26)
    save_cns_figure(f, 4)


# ===========================================================================
# Fig. 6 (figA5): Single-Carrier & 16-pt OFDM Waveform Invariance Across
#                 Independently Trained WL-DA and Subband ICL Receivers
# ===========================================================================
def control():
    f = canvas(2.96)
    y_floor = 16.0
    seed_dx = (-0.026, 0.0, 0.026)

    # (a) Independently Trained WL-DA Across SC & 16-pt OFDM
    cns_letter(f, "a", 0.008, 0.895)
    ax_a = axis(f, 0.064, 0.235, 0.415, 0.575, "Independently trained WL-DA (SC & 16-pt OFDM)", "", PSNR)
    ofdm_conds = ["C2", "OFDM_Rapp", "OFDM_SoftLimiter", "OFDM_IQ"]
    ofdm_xlabels = ["SC\nRapp PA", "OFDM\nRapp (1 dB)", "OFDM\nSoftLim", "OFDM\nI/Q"]
    wlda_bars = [
        ("Chu4_WLDA", "4-Ring 2D Chu (0 dB PAPR)", BLUE, "", True),
        ("Chu1_WLDA", "1-Ring 2D Chu (0 dB PAPR)", STEEL, "...", False),
        ("Rand4_WLDA", "Rand-Phase 4R (3.1 dB)", GOLD, "\\\\\\", False),
        ("Ramp4_WLDA", "Coherent-Ramp 4R (12.0 dB)", RED, "///", False),
    ]
    w_handles = []
    for j, (okey, blab, col, hch, is_hero) in enumerate(wlda_bars):
        vals = [D32["n4_ofdm_table"][c][okey] for c in ofdm_conds]
        fc = col if is_hero else lighten(col, 0.38)
        ec = darken(col, 0.72) if is_hero else darken(col, 0.90)
        fmt = dict(facecolor=fc, edgecolor=ec, linewidth=0.82 if is_hero else 0.62, hatch=hch)
        xpos = np.arange(len(ofdm_conds)) + 0.195 * (j - 1.5)
        ax_a.bar(xpos, [r[0] - y_floor for r in vals], 0.172, bottom=y_floor, yerr=[r[1] for r in vals],
                 error_kw=dict(capsize=1.2, elinewidth=0.58, capthick=0.52, ecolor=INK),
                 zorder=4 if is_hero else 3, **fmt)
        dx_l, dy_l = [], []
        for ci, rv in enumerate(vals):
            for s_i, sv in enumerate(rv[2:5]):
                dx_l.append(xpos[ci] + seed_dx[s_i])
                dy_l.append(sv)
        ax_a.scatter(dx_l, dy_l, s=4.5, facecolor="white" if is_hero else col,
                     edgecolor=INK if is_hero else darken(col, 0.75), linewidth=0.38, zorder=5)
        w_handles.append(Patch(label=blab, **fmt))
    ax_a.set_xticks(range(len(ofdm_conds)), ofdm_xlabels, fontsize=6.05)
    ax_a.set_ylim(y_floor, 30.2)
    ax_a.set_yticks([16, 20, 24, 28])
    for ci, ckey in [(1, "OFDM_Rapp"), (2, "OFDM_SoftLimiter")]:
        v_c4 = D32["n4_ofdm_table"][ckey]["Chu4_WLDA"][0]
        v_rm = D32["n4_ofdm_table"][ckey]["Ramp4_WLDA"][0]
        ax_a.text(ci - 0.29, v_c4 + 0.48, f"{v_c4:.1f}", ha="center", color=BLUE, fontsize=5.4, weight="bold")
        ax_a.text(ci + 0.29, v_rm + 0.42, f"{v_rm:.1f}", ha="center", color=RED, fontsize=5.4, weight="bold")

    # (b) Section V-C: Zero-Shot 16-pt OFDM on Independently Trained Subband ICL Checkpoints
    cns_letter(f, "b", 0.514, 0.895)
    ax_b = axis(f, 0.558, 0.235, 0.420, 0.575, "Independently trained Subband ICL (16-pt OFDM)", "", "")
    icl_conds = ["OFDM_Rapp", "OFDM_Rapp0", "OFDM_SoftLimiter", "OFDM_IQ"]
    icl_xlabels = ["OFDM Rapp\n(IBO 1 dB)", "OFDM Rapp\n(IBO 0 dB)", "OFDM\nSoftLim", "OFDM\nI/Q"]
    icl_bars = [
        ("Chu4_Scram_ICL", "ICL: 4-Ring Chu + QPSK", BLUE, "", True),
        ("ZC1_Scram_ICL", "ICL: 1-Ring ZC + QPSK", GOLD, "--", False),
        ("Chu4_Raw_ICL", "ICL: 4-Ring Chu (Raw)", TEAL, "", False),
        ("Chu2_Raw_ICL", "ICL: 2-Ring Chu (Raw)", "#2A9D8F", "...", False),
        ("Chu1_Raw_ICL", "ICL: 1-Ring Chu (Raw)", STEEL, "\\\\\\", False),
        ("ZC1_Raw_ICL", "ICL: 1-Ring ZC (Raw)", VIOLET, "///", False),
    ]
    i_handles = []
    p_iofdm = D33["sec5c_icl_ofdm"]
    y_floor_b = 20.5
    for j, (ikey, blab, col, hch, is_hero) in enumerate(icl_bars):
        vals = [p_iofdm[c]["arms"][ikey]["psnr"] for c in icl_conds]
        fc = col if is_hero else lighten(col, 0.40)
        ec = darken(col, 0.72) if is_hero else darken(col, 0.88)
        fmt = dict(facecolor=fc, edgecolor=ec, linewidth=0.80 if is_hero else 0.58, hatch=hch)
        xpos = np.arange(len(icl_conds)) + 0.136 * (j - 2.5)
        ax_b.bar(xpos, [r[0] - y_floor_b for r in vals], 0.122, bottom=y_floor_b, yerr=[r[1] for r in vals],
                 error_kw=dict(capsize=1.0, elinewidth=0.52, capthick=0.48, ecolor=INK),
                 zorder=4 if is_hero else 3, **fmt)
        i_handles.append(Patch(label=blab, **fmt))
    ax_b.set_xticks(range(len(icl_conds)), icl_xlabels, fontsize=6.0)
    ax_b.set_ylim(y_floor_b, 28.8)
    ax_b.set_yticks([21, 23, 25, 27])
    d_sel_icl = p_iofdm["OFDM_SoftLimiter"]["contrasts"]["Raw_Chu4_minus_Chu1"]["delta"]
    ax_b.text(2.0, 27.35, f"Raw 4R−1R:\n+{d_sel_icl:.2f} dB", ha="center", fontsize=5.2, color=TEAL, fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.14", fc="#EEF9F5", ec="#9BD3C4", lw=0.45))

    f.legend(handles=w_handles, loc="center", bbox_to_anchor=(0.27, 0.055), ncol=2,
             fontsize=5.65, handlelength=1.15, columnspacing=0.70)
    f.legend(handles=i_handles, loc="center", bbox_to_anchor=(0.76, 0.055), ncol=3,
             fontsize=5.55, handlelength=1.10, columnspacing=0.60)
    save_cns_figure(f, 5)


# ===========================================================================
# Fig. 7 (figA6): Billed Pilot Budget Sweet Spot, Residual CFO Drift Limitation
#                 & Synchronized A800 Equalizer Latency Scaling
# ===========================================================================
def scaling():
    f = canvas(2.78)
    tags = [L, H, W]
    legend(f, tags, 0.5, 0.945, 3, fontsize=6.4)
    rs = sorted({r for k, r in D["rates"]})

    # (a) Billed Pilot Budget Sweet-Spot Band
    cns_letter(f, "a", 0.012, 0.865)
    a = axis(f, 0.074, 0.248, 0.246, 0.515, "Billed pilot budget", "Pilots per frame (overhead %)", PSNR)
    a.axvspan(1.72, 2.28, color="#EBF3FE", alpha=0.85, zorder=0)
    a.axvline(2, color=BLUE, lw=0.75, ls="--", alpha=0.65, zorder=1)
    p_curves = {}
    for t in tags:
        vals = []
        for r in rs:
            data = np.array([row(c if r == 4 else f"{c}_k32_R{r}", t) for c in ("C2", "C4", "C5")])
            agg = data.mean(0)
            if agg.size == 9:
                agg[1] = agg[2:5].std(ddof=1)
            vals.append(agg)
        p_curves[t] = [v[0] for v in vals]
        trend(a, range(len(rs)), vals, t)
    shade_advantage(a, range(len(rs)), p_curves[W], p_curves[L], color=BLUE, alpha=0.09)
    pct_labels = [f"{16 * r}\n({100.0 * r / 256.0:.2f}%)" for r in rs]
    a.set_xticks(range(len(rs)), pct_labels, fontsize=5.85)
    a.text(2.0, 25.73, "R = 4\nsweet spot", ha="center", va="bottom", fontsize=5.2, color=BLUE, fontweight="bold")

    # (b) Unseen Intra-Block CFO Drift Limitation
    cns_letter(f, "b", 0.352, 0.865)
    b = axis(f, 0.408, 0.248, 0.246, 0.515, "Intra-block phase drift", "Phase drift per 256-sym block (deg)", PSNR)
    x_cfo = AX["drift"]
    b.axvspan(-2.0, 17.5, color="#EEF9F5", alpha=0.75, zorder=0)
    cfo_curves = {t: [row(f"drift{v}", t) for v in x_cfo] for t in tags}
    shade_advantage(b, x_cfo, [r[0] for r in cfo_curves[W]], [r[0] for r in cfo_curves[L]], color=BLUE, alpha=0.11)
    for t in tags:
        trend(b, x_cfo, cfo_curves[t], t)
    b.set_xlim(-2.0, 47.0)
    b.set_xticks(x_cfo)
    b.annotate(
        "Prefix-only limit:\n−1.71 dB at 45°",
        xy=(44.0, 26.53), xytext=(15.5, 26.72),
        ha="center", va="center", fontsize=5.0, color=RED, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.15", fc="#FDF2F4", ec="#E4B4BE", lw=0.45),
        arrowprops=dict(arrowstyle="->", color=RED, lw=0.75, mutation_scale=6),
        zorder=8,
    )

    # (c) Synchronized A800 Latency Scaling Wedge
    cns_letter(f, "c", 0.688, 0.865)
    c = axis(f, 0.742, 0.248, 0.238, 0.515, "A800 equalizer latency", r"Payload length $N_d$", "Latency (ms)")
    lengths = list(map(int, LAT))
    y_icl_g = [latency(n, H, "graph") for n in lengths]
    y_ours_g = [latency(n, W, "graph") for n in lengths]
    c.fill_between(lengths, y_ours_g, y_icl_g, color=BLUE, alpha=0.11, lw=0, zorder=1)
    for t in tags:
        for mode in ["eager", "graph"]:
            opts = style(t)
            is_eager = mode == "eager"
            opts.update(ls="-" if is_eager else "--")
            if opts["marker"] not in ("x", "+"):
                opts.update(
                    mfc=opts["color"] if is_eager else "white",
                    mec="white" if (is_eager and t == W) else opts["color"],
                    mew=0.65 if (is_eager and t == W) else 0.85,
                )
            c.plot(lengths, [latency(n, t, mode) for n in lengths], **opts)
    c.set_yscale("log")
    c.set_xticks(lengths)
    c.set_xlim(205, 1098)
    c.set_ylim(0.068, 7.2)
    c.set_yticks([0.1, 0.2, 0.5, 1, 2, 5], ["0.1", "0.2", "0.5", "1", "2", "5"])
    c.minorticks_off()
    lat_icl, lat_ours = y_icl_g[-1], y_ours_g[-1]
    c.annotate("", xy=(1064, lat_ours * 1.04), xytext=(1064, lat_icl * 0.96),
               arrowprops=dict(arrowstyle="<->", color=BLUE, lw=1.0, mutation_scale=7), zorder=7)
    c.text(1005, 1.40, f"{lat_icl / lat_ours:.1f}× faster\n(Graph)",
           ha="right", va="center", fontsize=5.4, color=BLUE, fontweight="bold",
           bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.90), zorder=8)
    f.legend(
        handles=[
            Line2D([], [], color=INK, ls="-", lw=1.25, label=r"Eager (WL-DA slower at $N_d=252$)"),
            Line2D([], [], color=INK, ls="--", lw=1.25, label="CUDA Graph replay"),
        ],
        loc="center", bbox_to_anchor=(0.70, 0.048), ncol=2, fontsize=6.15,
    )
    save_cns_figure(f, 6)


# ===========================================================================
# Supplemental Figures S1-S3 (Preserving Visual Plate, Perceptual LoRA, and Offline Fisher LDA)
# ===========================================================================
def kde_contours(a, pts_2d: np.ndarray, color: str, xlim: tuple[float, float], ylim: tuple[float, float]):
    mu = pts_2d.mean(axis=0)
    a.scatter([mu[0]], [mu[1]], s=24, facecolor=color, edgecolor="#0F172A", linewidth=0.70, zorder=8)
    if len(pts_2d) >= 16 and float(np.std(pts_2d[:, 0])) > 1e-6 and float(np.std(pts_2d[:, 1])) > 1e-6:
        try:
            kde = gaussian_kde(pts_2d.T)
            gx, gy = np.meshgrid(np.linspace(xlim[0], xlim[1], 56), np.linspace(ylim[0], ylim[1], 56))
            zz = kde(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
            pos = zz[zz > zz.max() * 0.12]
            if len(pos) > 6:
                levels = sorted(set(np.quantile(pos, [0.48, 0.82])))
                if levels:
                    a.contour(gx, gy, zz, levels=levels, colors=[color], linewidths=0.72, alpha=0.88, zorder=4)
        except (ValueError, np.linalg.LinAlgError):
            pass


def supp_visual_plate():
    data = json.loads((CACHE / "plate.json").read_text())
    f = canvas(4.18)
    bg_ax = f.add_axes([0, 0, 1, 1], zorder=-5)
    bg_ax.axis("off")
    bg_ax.set_xlim(0, 1)
    bg_ax.set_ylim(0, 1)
    headings = [
        ("Original", INK, "#F1F5F9"),
        ("BPG + 5G NR\nEVM-CQI", RED, "#FDF2F4"),
        ("Subband ICL\n(Gaussian)", GOLD, "#FEF8EE"),
        ("Subband ICL\n(4-Ring + QPSK)", TEAL, "#EEF9F5"),
        ("Gated WL-DA\n" + r"($\alpha=0$)", BLUE, "#EBF3FE"),
        ("WL-DA + LoRA\n" + r"($\alpha=1$, Supp.)", ORANGE, "#FFF3E8"),
    ]
    for i, (title, col_i, pill_bg) in enumerate(headings):
        left = 0.007 + i * 0.1655
        bg_ax.add_patch(FancyBboxPatch((left, 0.916), 0.158, 0.058, boxstyle="round,pad=0.002,rounding_size=0.010",
                                       fc=pill_bg, ec=lighten(col_i, 0.45), lw=0.65))
        f.text(left + 0.079, 0.945, title, ha="center", va="center", fontsize=6.45, weight="bold", color=col_i)
    for j, (stem, c, x, y) in enumerate([("kodim08", "C2", 548, 220), ("kodim23", "C3", 115, 166)]):
        top = 0.896 - 0.448 * j
        for i, (key, (_, col_i, _)) in enumerate(zip(["src", "bpg", "icl", "chu_icl", "det_a0", "perc_a1"], headings)):
            left = 0.007 + i * 0.1655
            pic = np.asarray(Image.open(CACHE / f"{stem}_{key}.png"))
            y_full = top - 0.184
            a_full = f.add_axes([left, y_full, 0.158, 0.184])
            a_full.axis("off")
            a_full.imshow(pic, interpolation="none")
            a_full.add_patch(Rectangle((x - 0.5, y - 0.5), 156, 104, fill=False, ec="#FFE87B", lw=0.8))
            y_crop = y_full - 0.194
            a_crop = f.add_axes([left, y_crop, 0.158, 0.184])
            a_crop.axis("off")
            a_crop.imshow(pic[y:y + 104, x:x + 156], interpolation="none")
            a_crop.add_patch(Rectangle((0, 0), 155, 103, fill=False, ec=col_i if i in (3, 4, 5) else "#CBD5E1", lw=1.0))
            label = f"{data['images'][stem][key][0]:.2f} / {data['images'][stem][key][1]:.4f}" if i else f"{stem} · {CHAN_SHORT[c]}"
            f.text(left + 0.079, top - 0.412, label, ha="center", va="center", fontsize=6.7,
                   weight="bold" if i in (0, 3, 4) else "normal", color=col_i if i in (3, 4, 5) else INK)
    save_stem(f, FIG / SUPP_STEMS[0])


def supp_lora_and_multicbr():
    f = canvas(2.90)
    tags = [L, G, H, W]
    legend(f, tags, 0.50, 0.94, 4, fontsize=5.95, columnspacing=0.68)
    cns_letter(f, "a", 0.012, 0.90)
    a1 = axis(f, 0.082, 0.22, 0.36, 0.58, r"Optional single-pass LoRA ($\alpha \in [0,1]$)", PSNR, "Held-out LPIPS-VGG ↓")
    for c, color, mark in [("C2", BLUE, "o"), ("C4", RED, "^")]:
        vals = np.array([D["alpha"][c][k] for k in sorted(D["alpha"][c], key=float)])
        a1.errorbar(vals[:, 0, 0], vals[:, 3, 0], xerr=vals[:, 0, 1], yerr=vals[:, 3, 1],
                    marker=mark, color=color, lw=1.4, elinewidth=0.6, ms=3.5, label=CHAN_SHORT[c], capsize=1.1)
    a1.legend(loc="upper right", fontsize=6.0)

    cns_letter(f, "b", 0.515, 0.90)
    a2 = axis(f, 0.575, 0.22, 0.38, 0.58, "Multi-rate Rapp PA scaling (R = 4)", "Nominal CBR", PSNR)
    ks = sorted({k for k, r in D["rates"]})
    x_cbr = np.arange(len(ks))
    for t in tags:
        trend(a2, x_cbr, [row("C2" if k == 32 else f"C2_k{k}_R4", t) for k in ks], t)
    a2.set_xticks(x_cbr, [f"1/{1536 // k} (k={k})" for k in ks])
    save_stem(f, FIG / SUPP_STEMS[1])


def supp_fisher_lda():
    f = canvas(3.15)
    i = 1
    diag = D["fisher"][i]
    with np.load(ROOT / f"cache/v31/projection_{i}.npz") as data:
        xyz = data["xyz"]
    np.testing.assert_allclose(xyz.mean(1), diag["kodak_centroids"], rtol=1e-6)
    cluster_cols = [BLUE, RED, GOLD, TEAL, VIOLET]
    markers = "o^sDP"

    cns_letter(f, "a", 0.012, 0.91)
    ax_ov = axis(f, 0.068, 0.22, 0.26, 0.61, "Post-hoc Fisher LDA (LD1–LD2)", "LD1", "LD2")
    xlim_ov, ylim_ov = (-102.0, 46.0), (-41.0, 74.0)
    handles_c = []
    for j, (c, cloud) in enumerate(zip(C, xyz)):
        pts = cloud[:, :2]
        ax_ov.scatter(pts[:, 0], pts[:, 1], c=cluster_cols[j], marker=markers[j], s=4.0, alpha=0.26, linewidths=0, rasterized=True)
        kde_contours(ax_ov, pts, cluster_cols[j], xlim_ov, ylim_ov)
        handles_c.append(Line2D([], [], ls="", color=cluster_cols[j], marker=markers[j], ms=4.5, label=CHAN_SHORT[c]))
    ax_ov.set_xlim(*xlim_ov)
    ax_ov.set_ylim(*ylim_ov)

    cns_letter(f, "b", 0.365, 0.91)
    ax_z = axis(f, 0.415, 0.22, 0.24, 0.61, "Proper triad zoom (LD2–LD3)", "LD2", "LD3", box=True)
    xlim_z, ylim_z = (-37.5, -14.5), (-33.5, 20.5)
    for j in (0, 2, 4):
        pts = xyz[j][:, 1:]
        ax_z.scatter(pts[:, 0], pts[:, 1], c=cluster_cols[j], marker=markers[j], s=4.5, alpha=0.28, linewidths=0, rasterized=True)
        kde_contours(ax_z, pts, cluster_cols[j], xlim_z, ylim_z)
    ax_z.set_xlim(*xlim_z)
    ax_z.set_ylim(*ylim_z)

    cns_letter(f, "c", 0.695, 0.91)
    ax_cm = f.add_axes([0.745, 0.26, 0.22, 0.54])
    cm_mean = np.mean([np.asarray(d["confusion"], dtype=float) for d in D["fisher"]], axis=0)
    cm_pct = 100.0 * cm_mean / cm_mean.sum(axis=1, keepdims=True)
    ax_cm.imshow(cm_pct, cmap=CMAP_CONF, vmin=0.0, vmax=100.0, aspect="auto")
    short5 = ["AWGN", "PA", "Imp.", "I/Q", "Fade"]
    for r_i in range(5):
        for c_j in range(5):
            v = cm_pct[r_i, c_j]
            txt = "100" if v >= 99.95 else ("0" if v < 0.05 else f"{v:.1f}")
            ax_cm.text(c_j, r_i, txt, ha="center", va="center", fontsize=5.3,
                       color="white" if v > 55 else ("#94A3B8" if v < 0.05 else INK))
    ax_cm.set_xticks(range(5), short5, fontsize=5.4, rotation=30, ha="right")
    ax_cm.set_yticks(range(5), short5, fontsize=5.5)
    for sp in ax_cm.spines.values():
        sp.set_visible(False)
    ax_cm.set_title(f"Post-hoc recall ({accuracy():.1f}%)", loc="left", pad=4.0, fontsize=7.1, fontweight="bold")
    f.legend(handles=handles_c, ncol=5, loc="center", bbox_to_anchor=(0.50, 0.05), fontsize=6.1)
    save_stem(f, FIG / SUPP_STEMS[2])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", type=int, nargs="+", choices=range(7), default=range(7))
    parser.add_argument("--reuse-plate", action="store_true", help="Reuse the CPU render in cache/step3")
    parser.add_argument("--skip-supp", action="store_true")
    parser.add_argument("--copy-to", type=Path)
    args = parser.parse_args()
    if 0 in args.only and not args.reuse_plate and not (CACHE / "plate.json").exists():
        subprocess.run([sys.executable, str(ROOT / "scripts/v31_plate.py")], check=True)
    for n in args.only:
        if n == 0:
            subprocess.run([sys.executable, str(ROOT / "scripts/build_editable_figA0_architecture.py")], check=True)
        else:
            [main_plot, probes, fisher, plate, control, scaling][n - 1]()
        if args.copy_to:
            args.copy_to.mkdir(exist_ok=True, parents=True)
            for ext in ("pdf", "png"):
                shutil.copy2(FIG / f"figA{n}_{STEMS[n]}.{ext}", args.copy_to)
    if not args.skip_supp and (CACHE / "plate.json").exists() and (ROOT / "cache/v31/projection_1.npz").exists():
        supp_visual_plate()
        supp_lora_and_multicbr()
        supp_fisher_lda()


if __name__ == "__main__":
    main()
