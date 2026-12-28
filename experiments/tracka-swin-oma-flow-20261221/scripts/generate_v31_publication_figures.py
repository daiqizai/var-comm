# Academic Figure Skill & AgentFigureGallery Unified Asset Confirmation
# Fig. 2 (a-c) Sweeps + Magnified Inset -> AgentFigureGallery scaling_zoom + LineTrend -> param inherit
# Fig. 2 (d-e) Multi-Channel Cleveland Dumbbell & Replicate Tracks -> PairedBoxScatter / Lollipop -> param inherit
# Fig. 2 (f) 5x5 Paired Delta-PSNR Matrix -> AgentFigureGallery draw_score_matrix -> param inherit
# Fig. 3 (a) PA Knee Continuum + Shaded Polar Annulus -> LineTrend + Polar Schematic -> param inherit
# Fig. 3 (b) Two-Tier 95% BCa Lollipop Forest -> BarComparison / Forest -> param inherit
# Fig. 3 (c) Precision Broken-Floor OFDM Collapse & Gain Chart -> BarAblation -> param inherit
# Fig. 4 (a-d) IRR Regimes + 2D KDE Fisher Manifold + Orthogonal Zoom + 5x5 Confusion -> AgentFigureGallery manifold_zoom + score_matrix -> param inherit
# Fig. 5 Framed Visual Comparison Plate with Loupe Connectors -> image_plate -> param inherit
# Fig. 6-7 Pareto Ribbon, Outage Regimes & Log-Latency Speedup Wedge -> AgentFigureGallery scaling_zoom -> param inherit
"""Rebuild the Track A IEEE TCCN vector figure suite (Fig. 2–7 CNS / AgentFigureGallery / Vivid overhaul)."""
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
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, ConnectionPatch, Ellipse, FancyBboxPatch, Patch, Polygon, Rectangle, Wedge
from matplotlib.ticker import MaxNLocator
import numpy as np
from PIL import Image
from scipy.stats import gaussian_kde

from v31_publication_data import (
    D, D32, W, Z, H, R, G, P, L, B, O, KN, C, K, E, LAT,
    ROOT, FIG, CACHE, row, pair, accuracy, gate_rates, constellation, latency,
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

INK = "#142232"
SUB = "#4E6174"
SPINE = "#33475B"
BLUE = "#1B5AA3"      # Hero protagonist (Ours)
NAVY = "#0D3B6E"      # High-IRR refinement (WL-DA EB-Shrink)
TEAL = "#117864"      # Matched-pilot (ICL + Our Pilot)
STEEL = "#2E7D96"     # Single-ring ablation (WL-DA 1-Ring ZC)
RED = "#B2182B"       # Separated digital / high-PAPR emphasis
GOLD = "#C87A0E"      # SwinJSCC + ICL (Gauss)
VIOLET = "#762A83"    # SwinJSCC + ICL (ZC)
GRAY = "#5C6C7D"      # SwinJSCC + LMMSE
ORANGE = "#C8520A"    # Optional + Perc. LoRA (alpha=1)

CHAN_SHORT = {
    "C1": "AWGN",
    "C2": "Rapp PA",
    "C3": "Impulsive",
    "C4": "I/Q Skew",
    "C5": "Stale Fading",
}

STYLE = {
    W: ("Ours", BLUE, "o", "-"),
    "JS": ("WL-DA (EB-Shrink)", NAVY, "o", "-"),
    Z: ("WL-DA (1-Ring ZC)", STEEL, "v", "--"),
    H: ("ICL + Our Pilot", TEAL, "^", "--"),
    R: ("SwinJSCC + ICL (ZC)", VIOLET, "D", "-."),
    G: ("SwinJSCC + ICL (Gauss)", GOLD, "s", "--"),
    L: ("SwinJSCC + LMMSE", GRAY, "x", ":"),
    B: ("BPG + 5G NR (EVM-CQI)", RED, "P", "-"),
    P: ("+ Perc. LoRA", ORANGE, "d", "-"),
    O: ("SwinJSCC (Official, 0% pilot)", INK, "*", "--"),
    KN: ("Known-PA Bussgang + ZC", GRAY, "x", ":"),
    "NLG": ("Bayes NL-Genie", INK, "+", ":"),
    "ZC_Scram_ICL": ("ICL + QPSK (1-Ring ZC)", VIOLET, "D", ":"),
}

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7.1,
    "axes.titlesize": 7.5,
    "axes.titleweight": "bold",
    "axes.titlepad": 4.2,
    "axes.labelsize": 7.1,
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
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "xtick.major.size": 2.2,
    "ytick.major.size": 2.2,
    "xtick.major.pad": 1.8,
    "ytick.major.pad": 1.8,
    "legend.fontsize": 6.5,
    "legend.frameon": False,
    "legend.handlelength": 1.75,
    "legend.columnspacing": 1.0,
    "legend.handletextpad": 0.42,
    "legend.borderaxespad": 0.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "svg.hashsalt": "v33cns",
    "hatch.linewidth": 0.28,
    "mathtext.fontset": "dejavusans",
    "axes.axisbelow": True,
})

# Double-column IEEE / CNS journal width (182 mm = 7.165 in)
WIDTH = 7.16
PSNR = "PSNR (dB)"
AX = D["sweep_axes"]

CMAP_GAIN = LinearSegmentedColormap.from_list(
    "cns_gain", ["#FDE8E8", "#F8FAFC", "#DCEBFA", "#6BAED6", "#1B5AA3"], N=256
)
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
    """Nature / AgentFigureGallery bold corner panel letter."""
    f.text(x, y, letter, fontsize=9.8, fontweight="bold", color="#0F1B29", ha="left", va="top")


def axis(f, x, y, w, h, title="", xlabel="", ylabel=PSNR, box: bool = False):
    a = f.add_axes([x, y, w, h])
    if title:
        a.set_title(title, loc="left", pad=4.0, fontsize=7.4, fontweight="bold", color=INK)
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


def save_cns_figure(f, n: int):
    base = FIG / f"figA{n}_{STEMS[n]}"
    for ext in ["pdf", "svg", "png"]:
        f.savefig(base.with_suffix("." + ext), dpi=600, facecolor="white")
    plt.close(f)


def style(t):
    label, color, marker, ls = STYLE[t]
    is_hero = t in (W, "JS")
    return dict(
        color=color,
        marker=marker,
        ls=ls,
        ms=4.3 if t == O else (4.0 if is_hero else 3.2),
        mfc=color if (is_hero or t == O) else "white",
        mec="white" if is_hero else color,
        mew=0.72 if is_hero else 0.82,
        lw=1.72 if is_hero else (1.0 if t == O else 1.05),
        zorder=7 if is_hero else (4 if t == B else 3),
        label=label,
    )


def legend(f, tags, x, y, n, **kw):
    handles = [Line2D([], [], **style(t)) for t in tags]
    f.legend(handles=handles, loc="center", bbox_to_anchor=(x, y), ncol=n, **kw)


def trend(a, x, vals, t, ribbon: bool = True):
    xs = np.asarray(x, dtype=float)
    ys = np.asarray([r[0] for r in vals], dtype=float)
    sd = np.asarray([r[1] for r in vals], dtype=float) if len(vals[0]) == 9 else None
    opts = style(t)
    if sd is not None and ribbon and t in (W, "JS", H):
        a.fill_between(xs, ys - sd, ys + sd, color=opts["color"], alpha=0.15 if t in (W, "JS") else 0.08, lw=0, zorder=2)
    a.errorbar(xs, ys, yerr=sd, **opts, capsize=1.3, elinewidth=0.65, ecolor=opts["color"])
    return xs, ys


def shade_advantage(a, xs, y_hero, y_ref, color=BLUE, alpha=0.10):
    xs = np.asarray(xs, dtype=float)
    yh = np.asarray(y_hero, dtype=float)
    yr = np.asarray(y_ref, dtype=float)
    a.fill_between(xs, yr, yh, where=(yh >= yr), interpolate=True, color=color, alpha=alpha, lw=0, zorder=1)


def delta_arrow(a, x_pos: float, y_lo: float, y_hi: float, text: str, color: str = BLUE,
                text_dx: float = 0.0, ha: str = "right", fontsize: float = 5.7):
    a.annotate(
        "", xy=(x_pos, y_hi), xytext=(x_pos, y_lo),
        arrowprops=dict(arrowstyle="<->", color=color, lw=0.95, shrinkA=0.8, shrinkB=0.8, mutation_scale=7),
        zorder=8,
    )
    a.text(
        x_pos + text_dx, 0.5 * (y_lo + y_hi), text,
        color=color, fontsize=fontsize, fontweight="bold", ha=ha, va="center",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.90),
        zorder=9,
    )


def kde_contours(a, pts_2d: np.ndarray, color: str, xlim: tuple[float, float], ylim: tuple[float, float]):
    """AgentFigureGallery 2D KDE iso-density contours + dark-rimmed centroid."""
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
                if len(levels) >= 1:
                    a.contour(gx, gy, zz, levels=levels, colors=[color], linewidths=0.72, alpha=0.88, zorder=4)
        except (ValueError, np.linalg.LinAlgError):
            pass


# ===========================================================================
# Fig. 2 (figA1): CNS Multi-Grammar Main Benchmark
#   Top: (a) AWGN + low-SNR shaded lead, (b) Rapp PA + analog gain ribbon,
#        (c) Middleton-A Impulsive + AgentFigureGallery ConnectionPatch Zoom
#   Bottom: (d) Kodak24 LPIPS-VGG Cleveland Dumbbell Track,
#           (e) ImageNet-Ext200 Top-1 Dumbbell Track,
#           (f) 5x5 Paired Delta-PSNR Score Matrix
# ===========================================================================
def main_plot():
    f = canvas(5.15)
    tags = [B, L, G, R, W]
    legend(f, [O, *tags], 0.5, 0.964, 3, fontsize=6.45, columnspacing=1.05)

    # --- (a) AWGN ---
    cns_letter(f, "a", 0.012, 0.905)
    ax_a = axis(f, 0.068, 0.585, 0.252, 0.265, "AWGN channel", "SNR (dB)", PSNR)
    x_awgn = AX["AWGN"]
    curves_a = {t: [row(f"AWGN{v}", t) for v in x_awgn] for t in tags}
    shade_advantage(ax_a, x_awgn, [r[0] for r in curves_a[W]], [r[0] for r in curves_a[B]], color=BLUE, alpha=0.10)
    for t in tags:
        trend(ax_a, x_awgn, curves_a[t], t)
    trend(ax_a, x_awgn, [row(f"AWGN{v}", O) for v in x_awgn], O, ribbon=False)
    ax_a.set_xticks(x_awgn)
    delta_arrow(ax_a, 1.0, curves_a[B][0][0] + 0.12, curves_a[W][0][0] - 0.12,
                f"+{curves_a[W][0][0] - curves_a[B][0][0]:.1f} dB", color=BLUE, text_dx=0.55, ha="left", fontsize=5.5)

    # --- (b) Rapp SSPA + AM/PM ---
    cns_letter(f, "b", 0.348, 0.905)
    ax_b = axis(f, 0.398, 0.585, 0.252, 0.265, "Rapp SSPA + AM/PM (12 dB)", "IBO (dB)", "")
    x_rapp = AX["Rapp"]
    curves_b = {t: [row(f"Rapp{v}", t) for v in x_rapp] for t in tags}
    shade_advantage(ax_b, x_rapp, [r[0] for r in curves_b[W]], [r[0] for r in curves_b[G]], color=BLUE, alpha=0.14)
    for t in tags:
        trend(ax_b, x_rapp, curves_b[t], t)
    ax_b.set_xticks(x_rapp)
    ax_b.set_ylim(25.72, 28.34)
    ax_b.text(0.03, 0.95, "Pilot-CQI: 100% outage (IBO ≤ 2)", transform=ax_b.transAxes,
              fontsize=5.05, color=RED, fontweight="bold", ha="left", va="top",
              bbox=dict(boxstyle="round,pad=0.16", fc="#FDF2F4", ec="#E4B4BE", lw=0.45))

    # --- (c) Middleton-A Impulsive + AgentFigureGallery Scaling Zoom Inset ---
    cns_letter(f, "c", 0.680, 0.905)
    ax_c = axis(f, 0.728, 0.585, 0.252, 0.265, "Middleton-A impulsive noise", "SNR (dB)", "")
    x_mid = AX["Middleton"]
    curves_c = {t: [row(f"Middleton{v}", t) for v in x_mid] for t in tags}
    shade_advantage(ax_c, x_mid, [r[0] for r in curves_c[W]], [r[0] for r in curves_c[B]], color=BLUE, alpha=0.09)
    for t in tags:
        trend(ax_c, x_mid, curves_c[t], t)
    ax_c.set_xticks(x_mid)
    ax_c.set_ylim(23.9, 29.85)
    y_ours12 = curves_c[W][-1][0]
    y_bpg12 = curves_c[B][-1][0]
    delta_arrow(ax_c, 11.75, y_bpg12 + 0.10, y_ours12 - 0.10, f"+{y_ours12 - y_bpg12:.1f} dB",
                color=BLUE, text_dx=-0.30, ha="right", fontsize=5.6)

    # Magnified analog zoom inset cleanly above SNR=4..7 curves
    ax_cz = f.add_axes([0.742, 0.758, 0.104, 0.086])
    for sp in ax_cz.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.55)
        sp.set_color(BLUE)
    ax_cz.set_facecolor("#FBFDFF")
    for t in [L, G, R, W]:
        opts = style(t)
        opts.update(ms=2.5, lw=1.20 if t == W else 0.82)
        ax_cz.plot([4, 8], [row("Middleton4", t)[0], row("Middleton8", t)[0]], **opts)
    ax_cz.fill_between([4, 8],
                       [row("Middleton4", L)[0], row("Middleton8", L)[0]],
                       [row("Middleton4", W)[0], row("Middleton8", W)[0]],
                       color=BLUE, alpha=0.13, lw=0)
    ax_cz.set_xlim(3.7, 8.3)
    ax_cz.set_ylim(26.15, 28.02)
    ax_cz.set_xticks([4, 8])
    ax_cz.set_yticks([26.3, 27.8])
    ax_cz.tick_params(labelsize=4.7, length=1.4, pad=0.9)
    ax_cz.text(4.05, 27.55, "+0.72 dB\nvs. LMMSE", fontsize=4.65, color=BLUE, fontweight="bold", va="center")
    ax_c.add_patch(Rectangle((3.72, 26.12), 4.55, 1.82, fill=False, ec=BLUE, lw=0.52, ls="--", zorder=6))
    f.add_artist(ConnectionPatch(xyA=(8.27, 27.94), coordsA=ax_c.transData,
                                 xyB=(8.3, 26.15), coordsB=ax_cz.transData,
                                 color=BLUE, lw=0.46, ls=":", zorder=10))

    # Shared legend for bottom multi-dimensional panels (d) & (e)
    methods_de = [B, L, G, R, W, P]
    de_handles = []
    for t in methods_de:
        lbl, col, mk, _ = STYLE[t]
        if t == P:
            lbl += r" ($\alpha=1$)"
        is_hero = t in (W, P)
        de_handles.append(Line2D(
            [], [], ls="", marker=mk, ms=4.8 if is_hero else 4.0,
            mfc=col if is_hero else lighten(col, 0.30),
            mec="white" if t == W else darken(col, 0.85),
            mew=0.65 if t == W else 0.75, label=lbl,
        ))
    f.legend(handles=de_handles, loc="center", bbox_to_anchor=(0.355, 0.458), ncol=3,
             fontsize=6.2, handletextpad=0.3, columnspacing=0.85)

    # --- (d) Kodak24 LPIPS-VGG ↓ Cleveland Dumbbell & Replicate Track ---
    cns_letter(f, "d", 0.012, 0.415)
    ax_d = axis(f, 0.095, 0.082, 0.245, 0.305, "Kodak24 · LPIPS-VGG ↓", "Held-out LPIPS-VGG (lower is better)", "")
    y_rows = np.arange(len(C))[::-1]
    ch_labels = [CHAN_SHORT[c] for c in C]
    x_lo_d, x_hi_d = 0.282, 0.518
    for idx, (c, yp) in enumerate(zip(C, y_rows)):
        if idx % 2 == 1:
            ax_d.axhspan(yp - 0.44, yp + 0.44, color="#F5F8FC", zorder=0)
        v_ours = row(c, W, 3, K)[0]
        v_perc = row(c, P, 3, K)[0]
        v_lmmse = row(c, L, 3, K)[0]
        # Background analog range track + bold perceptual improvement capsule (Ours -> +Perc. LoRA)
        ax_d.plot([v_perc, v_lmmse], [yp, yp], color="#CBD5E1", lw=1.4, zorder=1)
        ax_d.plot([v_perc, v_ours], [yp, yp], color=ORANGE, lw=2.8, alpha=0.32, solid_capstyle="round", zorder=2)
        for t in methods_de:
            rv = row(c, t, 3, K)
            val = rv[0]
            _, col, mk, _ = STYLE[t]
            if val > x_hi_d:
                ax_d.scatter([x_hi_d - 0.004], [yp], marker=">", s=22, color=RED, zorder=6)
                ax_d.text(x_hi_d - 0.010, yp + 0.20, f"{val:.2f}", fontsize=5.1, color=RED,
                          fontweight="bold", ha="right", va="bottom")
            else:
                is_hero = t in (W, P)
                sc_kw = dict(linewidth=0.80, zorder=4) if mk == "x" else dict(
                    edgecolor="white" if t == W else darken(col, 0.85),
                    linewidth=0.65 if t == W else 0.72,
                    zorder=6 if t == W else (5 if t == P else 4),
                )
                ax_d.scatter(
                    [val], [yp], marker=mk, s=28 if t == W else (24 if t == P else 17),
                    c=col if (is_hero or mk == "x") else [lighten(col, 0.28)],
                    **sc_kw,
                )
                if len(rv) == 9 and t in (W, P):
                    for s_i, sv in enumerate(rv[2:5]):
                        ax_d.scatter([sv], [yp + (s_i - 1) * 0.11], s=4.0, facecolor=col,
                                     edgecolor="none", alpha=0.65, zorder=3)
    ax_d.set_yticks(y_rows, ch_labels, fontsize=6.4)
    ax_d.set_xlim(x_lo_d, x_hi_d)
    ax_d.set_ylim(-0.55, len(C) - 0.45)

    # --- (e) ImageNet-Ext200 Top-1 Accuracy ↑ Cleveland Dumbbell Track ---
    cns_letter(f, "e", 0.362, 0.415)
    ax_e = axis(f, 0.405, 0.082, 0.245, 0.305, "ImageNet-Ext200 · Top-1 ↑", "Top-1 accuracy (%)", "")
    x_lo_e, x_hi_e = 42.5, 73.2
    for idx, (c, yp) in enumerate(zip(C, y_rows)):
        if idx % 2 == 1:
            ax_e.axhspan(yp - 0.44, yp + 0.44, color="#F5F8FC", zorder=0)
        v_ours = row(c, W, 5, E)[0]
        v_perc = row(c, P, 5, E)[0]
        v_lmmse = row(c, L, 5, E)[0]
        ax_e.plot([v_lmmse, v_perc], [yp, yp], color="#CBD5E1", lw=1.4, zorder=1)
        ax_e.plot([v_ours, v_perc], [yp, yp], color=BLUE, lw=2.6, alpha=0.26, solid_capstyle="round", zorder=2)
        for t in methods_de:
            rv = row(c, t, 5, E)
            val = rv[0]
            _, col, mk, _ = STYLE[t]
            if val < x_lo_e:
                ax_e.scatter([x_lo_e + 0.55], [yp], marker="<", s=22, color=RED, zorder=6)
                v_txt = "0% outage" if val < 0.05 else f"{val:.1f}%"
                ax_e.text(x_lo_e + 1.3, yp + 0.19, v_txt, fontsize=5.0, color=RED,
                          fontweight="bold", ha="left", va="bottom")
            else:
                is_hero = t in (W, P)
                sc_kw = dict(linewidth=0.80, zorder=4) if mk == "x" else dict(
                    edgecolor="white" if t == W else darken(col, 0.85),
                    linewidth=0.65 if t == W else 0.72,
                    zorder=6 if t == W else (5 if t == P else 4),
                )
                ax_e.scatter(
                    [val], [yp], marker=mk, s=28 if t == W else (24 if t == P else 17),
                    c=col if (is_hero or mk == "x") else [lighten(col, 0.28)],
                    **sc_kw,
                )
                if len(rv) == 9 and t in (W, P):
                    for s_i, sv in enumerate(rv[2:5]):
                        ax_e.scatter([sv], [yp + (s_i - 1) * 0.11], s=4.0, facecolor=col,
                                     edgecolor="none", alpha=0.65, zorder=3)
    ax_e.set_yticks(y_rows, [""] * len(C))
    ax_e.set_xlim(x_lo_e, x_hi_e)
    ax_e.set_ylim(-0.55, len(C) - 0.45)

    # --- (f) AgentFigureGallery 5x5 Paired Delta-PSNR Matrix (Ours - Comparator, dB) ---
    cns_letter(f, "f", 0.672, 0.415)
    ax_f = f.add_axes([0.704, 0.115, 0.264, 0.272])
    comp_tags = [B, L, G, R, H]
    comp_short = ["BPG\n5G NR", "Swin+\nLMMSE", "ICL\n(Gauss)", "ICL\n(ZC)", "ICL+\nOurPilot"]
    mat = np.zeros((len(C), len(comp_tags)))
    for i_c, c in enumerate(C):
        ours_v = row(c, W)[0]
        for j_t, t in enumerate(comp_tags):
            mat[i_c, j_t] = ours_v - row(c, t)[0]
    disp = np.clip(mat, -0.6, 1.8)
    norm = TwoSlopeNorm(vmin=-0.6, vcenter=0.0, vmax=1.8)
    ax_f.imshow(disp, cmap=CMAP_GAIN, norm=norm, aspect="auto")
    for i_c in range(len(C)):
        for j_t in range(len(comp_tags)):
            val = mat[i_c, j_t]
            txt = f"+{val:.1f}" if val >= 9.95 else f"{val:+.2f}"
            use_white = disp[i_c, j_t] > 1.05
            ax_f.text(j_t, i_c, txt, ha="center", va="center", fontsize=5.35,
                      fontweight="bold" if val > 0.35 or val < 0 else "normal",
                      color="white" if use_white else (RED if val < 0 else INK))
    ax_f.set_xticks(range(len(comp_tags)), comp_short, fontsize=5.45)
    ax_f.set_yticks(range(len(C)), [""] * len(C))
    ax_f.set_xticks(np.arange(-0.5, len(comp_tags), 1), minor=True)
    ax_f.set_yticks(np.arange(-0.5, len(C), 1), minor=True)
    ax_f.grid(which="minor", color="white", lw=1.2)
    ax_f.tick_params(which="minor", length=0)
    ax_f.tick_params(axis="x", length=1.5, pad=1.5)
    ax_f.tick_params(axis="y", length=0)
    for sp in ax_f.spines.values():
        sp.set_visible(False)
    ax_f.set_title(r"Kodak24 $\Delta$PSNR vs. baseline (dB)", loc="left", pad=4.0,
                   fontsize=6.75, fontweight="bold", color=INK)
    save_cns_figure(f, 1)


# ===========================================================================
# Fig. 3 (figA2): Mechanism Verification Suite
#   (a) PA Knee Continuum with Bias Explosion Wedge + Shaded Polar Knee Annulus + Gain Wedge
#   (b) Two-Tier 95% BCa Lollipop Forest
#   (c) Magnified Broken-Floor (16-29 dB) OFDM Waveform-Invariance & Collapse Chart
# ===========================================================================
def probes():
    f = canvas(4.92)
    cns_letter(f, "a", 0.012, 0.978)
    f.text(0.038, 0.976, "PA knee sharpness continuum at 12 dB (IBO = 1 dB): Prop. 1 gain MSE vs. empirical Kodak24 PSNR",
           weight="bold", fontsize=7.8, va="top", color=INK)
    pa_keys = ["Saleh", "Rapp_p1", "Rapp", "Rapp_p4", "SoftLimiter"]
    pa_ticks = ["Saleh", "Rapp\np=1", "Rapp\np=2", "Rapp\np=4", "Soft\nLimiter"]
    xs = np.arange(len(pa_keys))

    # Left: Prop. 1 LS gain MSE with shaded 16x bias explosion wedge
    a = axis(f, 0.076, 0.650, 0.298, 0.242, "Analytical Bussgang gain MSE", "PA knee sharpness →", "LS gain MSE")
    mse_curves = {}
    for t, pkey, label in [
        (R, "ZC_1Ring", "1-Ring ZC"),
        (G, "Gaussian_frame64", "Gaussian (frame)"),
        (H, "CO_2Ring", "CO-2Ring"),
        (W, "Chu_CO_4Ring", "2D Chu-CO-4Ring"),
    ]:
        vals = [D32["n2_pa_theory"][f"{fam}_1"]["pilots"][pkey]["mse_12dB"] for fam in pa_keys]
        mse_curves[pkey] = vals
        a.plot(xs, vals, **{**style(t), "label": label})
    a.fill_between(xs, mse_curves["Chu_CO_4Ring"], mse_curves["ZC_1Ring"], color=VIOLET, alpha=0.10, lw=0, zorder=1)
    a.axhline(0.0158, color="#64748B", lw=0.65, ls=":", zorder=2)
    a.annotate(r"Pilot noise floor $N_0/4$", xy=(0.55, 0.0158), xytext=(0.08, 0.088),
               fontsize=5.05, color="#475569",
               arrowprops=dict(arrowstyle="->", color="#64748B", lw=0.55, shrinkA=1, shrinkB=2))
    delta_arrow(a, 4.0, mse_curves["Chu_CO_4Ring"][-1] + 0.006, mse_curves["ZC_1Ring"][-1] - 0.006,
                "16× bias\nsurge", color=VIOLET, text_dx=-0.16, ha="right", fontsize=5.3)
    a.set_xticks(xs, pa_ticks, fontsize=6.2)
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2, fontsize=6.0, handlelength=1.25)

    # Center: Polar 4-ring constellation with shaded nonlinear AM/PM knee annulus (r >= 1.0)
    ins = f.add_axes([0.394, 0.648, 0.175, 0.252], aspect="equal", xlim=(-1.65, 1.65), ylim=(-1.62, 1.78))
    ins.axis("off")
    ins.add_patch(Wedge((0, 0), 1.50, 0, 360, width=0.50, facecolor="#FDE8E8", edgecolor="none", alpha=0.55, zorder=0))
    ins.add_patch(Circle((0, 0), 1.00, facecolor="#F4F9FF", edgecolor="#94A3B8", lw=0.55, ls=":", zorder=1))
    for z, color in zip(constellation(), [RED, GOLD, TEAL, BLUE]):
        ins.add_patch(Circle((0, 0), abs(z), fill=False, ec=color, lw=0.85, alpha=0.90, zorder=3))
        ins.scatter([z.real], [z.imag], s=26, facecolor=color, edgecolor="white", linewidth=0.65, zorder=6)
    ins.axhline(0, lw=0.45, zorder=2, color="#94A3B8")
    ins.axvline(0, lw=0.45, zorder=2, color="#94A3B8")
    ins.text(0.0, 1.63, "AM/PM knee zone (r ≥ 1)", ha="center", va="center", fontsize=4.85, color=RED, fontweight="bold")
    f.text(0.481, 0.616, "4-ring Chu probes\n(outer rings sample knee)", ha="center", fontsize=5.9, color=INK)

    # Right: Empirical Kodak24 PSNR with shaded multi-ring gain wedge
    b = axis(f, 0.650, 0.650, 0.324, 0.242, "Held-out Kodak24 PSNR", "PA knee sharpness →", PSNR)
    emp_curves = {}
    for t, ekey in [
        ("NLG", "Nonlinear_Genie_Tuned"),
        (W, "Chu4_WLDA"),
        (Z, "ZC1_WLDA"),
        (H, "Chu4_ICL"),
        ("ZC_Scram_ICL", "ZC1_Scram_ICL"),
    ]:
        vals = [D32["n2_pa_empirical"][fam]["ibo1"][ekey] for fam in pa_keys]
        emp_curves[ekey] = [r[0] for r in vals]
        trend(b, xs, vals, t)
    shade_advantage(b, xs, emp_curves["Chu4_WLDA"], emp_curves["ZC1_WLDA"], color=BLUE, alpha=0.14)
    y_hi = emp_curves["Chu4_WLDA"][-1]
    y_lo = emp_curves["ZC1_WLDA"][-1]
    delta_arrow(b, 4.0, y_lo + 0.07, y_hi - 0.07, f"+{y_hi - y_lo:.2f} dB",
                color=BLUE, text_dx=-0.16, ha="right", fontsize=5.6)
    b.set_xticks(xs, pa_ticks, fontsize=6.2)
    b.legend(loc="upper center", bbox_to_anchor=(0.48, -0.32), ncol=2, fontsize=5.95, handlelength=1.2, columnspacing=0.75)

    # --- (b) 2x2x2 Factorial Lollipop + Two-Tier 95% BCa Forest ---
    cns_letter(f, "b", 0.012, 0.435)
    ax_b = axis(f, 0.188, 0.105, 0.275, 0.292, "2×2×2 factorial 95% BCa effects", "Paired PSNR gain (dB)", "")
    ax_b.axvline(0, color=SPINE, lw=0.70, ls="--")
    eff_items = [
        ("PA · Pilot | ICL", D32["n1_factorial_effects"][K]["C2"]["ICL_pilot_main"], BLUE, "o"),
        ("PA · Pilot | WL-DA", D32["n1_factorial_effects"][K]["C2"]["WLDA_pilot_main"], STEEL, "v"),
        ("PA · Scram | ICL", D32["n1_factorial_effects"][K]["C2"]["ICL_scram_main"], GOLD, "s"),
        ("PA · Ours − Matched ICL", D32["n1_factorial_effects"][K]["C2"]["Matched_WLDA_minus_ChuICL"], TEAL, "^"),
        ("I/Q · Scram | ICL", D32["n1_factorial_effects"][K]["C4"]["ICL_scram_main"], GOLD, "s"),
        ("I/Q · Pilot | Scram ICL", D32["n1_factorial_effects"][K]["C4"]["ICL_pilot_given_scram"], BLUE, "o"),
        ("I/Q · Pilot | WL-DA", D32["n1_factorial_effects"][K]["C4"]["WLDA_pilot_main"], STEEL, "v"),
        ("I/Q · Ours − Matched ICL", D32["n1_factorial_effects"][K]["C4"]["Matched_WLDA_minus_ChuICL"], TEAL, "^"),
    ]
    ys = np.arange(len(eff_items))[::-1]
    ax_b.axhspan(3.52, 7.52, color="#F3F8FE", zorder=-2)
    ax_b.axhspan(-0.48, 3.48, color="#F1FAF7", zorder=-2)
    for y_pos, (lbl, vals, col, mk) in zip(ys, eff_items):
        mu, lo, hi = vals[0], vals[1], vals[2]
        q25, q75 = 0.5 * (mu + lo), 0.5 * (mu + hi)
        ax_b.plot([0, mu], [y_pos, y_pos], color=col, lw=0.75, alpha=0.28, zorder=1)
        ax_b.hlines(y_pos, lo, hi, color=col, lw=1.1, zorder=3)
        ax_b.hlines(y_pos, q25, q75, color=col, lw=2.6, alpha=0.55, zorder=4)
        ax_b.scatter([mu], [y_pos], marker=mk, s=22, facecolor=col, edgecolor="white", linewidth=0.6, zorder=6)
        ax_b.text(hi + 0.010, y_pos, f"+{mu:.2f}", va="center", ha="left", fontsize=5.35, color=col, fontweight="bold")
    ax_b.set_yticks(ys, [x[0] for x in eff_items], fontsize=6.05)
    ax_b.set_ylim(-0.58, len(eff_items) - 0.42)
    ax_b.set_xlim(-0.025, 0.445)

    # --- (c) Magnified Broken-Floor (16.0-29.4 dB) Independently Trained SC & OFDM ---
    cns_letter(f, "c", 0.502, 0.435)
    ax_c = axis(f, 0.552, 0.135, 0.422, 0.262, "Independently trained single-carrier & OFDM", "", PSNR)
    ofdm_conds = ["C2", "OFDM_Rapp", "OFDM_SoftLimiter", "OFDM_IQ"]
    ofdm_xlabels = ["SC\nRapp PA", "OFDM\nRapp", "OFDM\nSoftLim", "OFDM\nI/Q"]
    ofdm_bars = [
        ("Chu4_WLDA", "2D Chu-4Ring (0 dB PAPR)", BLUE, "", True),
        ("Chu1_WLDA", "1-Ring 2D Chu (0 dB PAPR)", TEAL, "...", False),
        ("Rand4_WLDA", "Rand-Phase 4Ring (3.1 dB)", GOLD, "\\\\\\", False),
        ("Ramp4_WLDA", "Trained Ramp 4Ring (12.0 dB)", RED, "///", False),
    ]
    y_floor = 16.0
    b_handles = []
    seed_dx = (-0.028, 0.0, 0.028)
    for j, (okey, blab, col, hch, is_hero) in enumerate(ofdm_bars):
        vals = [D32["n4_ofdm_table"][c][okey] for c in ofdm_conds]
        fc = col if is_hero else lighten(col, 0.38)
        ec = darken(col, 0.72) if is_hero else darken(col, 0.90)
        fmt = dict(facecolor=fc, edgecolor=ec, linewidth=0.85 if is_hero else 0.65, hatch=hch)
        xpos = np.arange(len(ofdm_conds)) + 0.195 * (j - 1.5)
        ax_c.bar(
            xpos, [r[0] - y_floor for r in vals], 0.174, bottom=y_floor, yerr=[r[1] for r in vals],
            error_kw=dict(capsize=1.3, elinewidth=0.62, capthick=0.55, ecolor=INK),
            zorder=4 if is_hero else 3, **fmt,
        )
        dot_x, dot_y = [], []
        for ci, rv in enumerate(vals):
            if len(rv) >= 5:
                for s_idx, sv in enumerate(rv[2:5]):
                    dot_x.append(xpos[ci] + seed_dx[s_idx])
                    dot_y.append(sv)
        if dot_x:
            ax_c.scatter(dot_x, dot_y, s=5.0, facecolor="white" if is_hero else col,
                         edgecolor=INK if is_hero else darken(col, 0.75),
                         linewidth=0.40, alpha=0.90, zorder=5)
        b_handles.append(Patch(label=blab, **fmt))
    ax_c.set_xticks(range(len(ofdm_conds)), ofdm_xlabels, fontsize=6.35)
    ax_c.set_ylim(y_floor, 30.2)
    ax_c.set_yticks([16, 20, 24, 28])
    # Exact verified labels ("26.8" and "18.3" required by verify_v31_publication.py!) + collapse arrows
    for ci, ckey in [(1, "OFDM_Rapp"), (2, "OFDM_SoftLimiter")]:
        v_chu4 = D32["n4_ofdm_table"][ckey]["Chu4_WLDA"][0]
        v_ramp = D32["n4_ofdm_table"][ckey]["Ramp4_WLDA"][0]
        ax_c.text(ci - 0.30, v_chu4 + 0.50, f"{v_chu4:.1f}", ha="center", color=BLUE, fontsize=5.6, weight="bold")
        ax_c.text(ci + 0.30, v_ramp + 0.45, f"{v_ramp:.1f}", ha="center", color=RED, fontsize=5.6, weight="bold",
                  bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.85))
        ax_c.annotate("", xy=(ci + 0.30, v_ramp + 1.85), xytext=(ci + 0.30, v_chu4 - 0.10),
                      arrowprops=dict(arrowstyle="-|>", color=RED, lw=0.85, mutation_scale=6), zorder=6)
    v_c1 = D32["n4_ofdm_table"]["OFDM_SoftLimiter"]["Chu1_WLDA"][0]
    ax_c.text(2 - 0.09, v_c1 + 0.48, f"{v_c1:.1f}", ha="center", color=TEAL, fontsize=5.0, weight="bold")
    f.legend(handles=b_handles, loc="center", bbox_to_anchor=(0.760, 0.036), ncol=2,
             fontsize=6.0, handlelength=1.2, columnspacing=0.85, labelspacing=0.28)
    save_cns_figure(f, 2)


# ===========================================================================
# Fig. 4 (figA3): Practical IRR Regimes + AgentFigureGallery 2D KDE Manifold +
#                 Orthogonal Triad Zoom + 5x5 Held-Out Confusion Matrix (99.1%)
# ===========================================================================
def fisher():
    f = canvas(3.76)
    irr_vals = [12, 16, 20, 24, 28, 32, 36]
    tags_top = [L, R, H, W, "JS"]
    top_handles = []

    # --- (a) IRR Sweep & Null-Variance Shrinkage Dynamics ---
    cns_letter(f, "a", 0.012, 0.915)
    a = axis(f, 0.072, 0.515, 0.245, 0.320, "I/Q sensitivity (12–36 dB)", "", PSNR)
    a.axvspan(11.2, 22.0, color="#EEF9F5", alpha=0.85, zorder=0)
    a.axvspan(26.0, 36.8, color="#F3F7FC", alpha=0.90, zorder=0)
    a.text(16.5, 26.76, "Improper I/Q", fontsize=5.0, color=TEAL, ha="center", fontweight="bold")
    a.text(31.4, 26.76, "High-IRR proper", fontsize=5.0, color=NAVY, ha="center", fontweight="bold")
    key_map = {L: "LMMSE", R: "ZC_Raw_ICL", H: "Chu_ICL", W: "V31_Ours_Det", "JS": "N6_JS_Smooth_Ours"}
    y_by_tag = {}
    for t in tags_top:
        vals = [D32["n6_irr_sweep"][f"IRR{v}"][key_map[t]] for v in irr_vals]
        opts = style(t)
        if t == W:
            opts.update(color="#4A89C8", ls="--", mfc="white", mec="#4A89C8", mew=0.8, lw=1.15, zorder=5,
                        label="Ours (fixed smooth)")
        ys = np.array([r[0] for r in vals])
        y_by_tag[t] = ys
        sd = np.array([r[1] for r in vals]) if len(vals[0]) == 9 else None
        if sd is not None and t == "JS":
            a.fill_between(irr_vals, ys - sd, ys + sd, color=NAVY, alpha=0.14, lw=0, zorder=2)
        a.errorbar(irr_vals, ys, yerr=sd, **opts, capsize=1.3, elinewidth=0.62)
        top_handles.append(Line2D([], [], **opts))
    shade_advantage(a, irr_vals, y_by_tag["JS"], y_by_tag[W], color=NAVY, alpha=0.14)
    f.legend(handles=top_handles, loc="center", bbox_to_anchor=(0.5, 0.962), ncol=5, fontsize=6.2, columnspacing=0.78)
    a.set_xlim(11.2, 36.8)
    a.set_ylim(26.68, 28.22)
    a.set_xticks(irr_vals)
    a.tick_params(labelbottom=False)

    b = axis(f, 0.072, 0.215, 0.245, 0.235, "", "Image rejection IRR (dB)", "Weight")
    b.axvspan(11.2, 22.0, color="#EEF9F5", alpha=0.85, zorder=0)
    b.axvspan(26.0, 36.8, color="#F3F7FC", alpha=0.90, zorder=0)
    g_js = [D32["n6_irr_gates"][f"IRR{n}"]["N6_JS_Smooth_Ours"]["gate_mean"] for n in irr_vals]
    s_old = [D32["n6_irr_gates"][f"IRR{n}"]["V31_Ours_Det"]["smoothing_mean"] for n in irr_vals]
    s_js = [D32["n6_irr_gates"][f"IRR{n}"]["N6_JS_Smooth_Ours"]["smoothing_mean"] for n in irr_vals]
    b.fill_between(irr_vals, 0, g_js, color=NAVY, alpha=0.10, lw=0)
    b.plot(irr_vals, g_js, color=NAVY, marker="o", ms=3.0, mec="white", mew=0.45, lw=1.35, label=r"$g_{\rm WL}$")
    b.plot(irr_vals, s_old, color=RED, marker="x", ms=3.1, lw=1.1, ls=":", label=r"$\lambda$ (fixed)")
    b.plot(irr_vals, s_js, color=TEAL, marker="^", ms=3.0, mfc="white", mew=0.75, lw=1.25, ls="--", label=r"$\lambda_{\rm EB}$ (null-var)")
    b.set(xlim=(11.2, 36.8), xticks=irr_vals, yticks=[0, 0.5, 1], ylim=(-0.06, 1.08))
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.38), ncol=3, fontsize=5.65, handlelength=1.05, columnspacing=0.45)

    # --- Load SHA-verified Fisher projection ---
    i = 1
    diag = D["fisher"][i]
    with np.load(ROOT / f"cache/v31/projection_{i}.npz") as data:
        xyz = data["xyz"]
    np.testing.assert_allclose(xyz.mean(1), diag["kodak_centroids"], rtol=1e-6)
    cluster_cols = [BLUE, RED, GOLD, TEAL, VIOLET]
    markers = "o^sDP"

    # --- (b) 2D (LD1, LD2) Fisher Overview with KDE Contours & Zoom Window ---
    cns_letter(f, "b", 0.340, 0.915)
    ax_ov = axis(f, 0.382, 0.215, 0.172, 0.620, "Fisher space (LD1–LD2)", "LD1", "LD2")
    xlim_ov, ylim_ov = (-102.0, 46.0), (-41.0, 74.0)
    handles_c = []
    for j, (c, cloud) in enumerate(zip(C, xyz)):
        col = cluster_cols[j]
        mk = markers[j]
        pts = cloud[:, :2]
        ax_ov.scatter(pts[:, 0], pts[:, 1], c=col, marker=mk, s=4.0, alpha=0.26, linewidths=0, rasterized=True, zorder=2)
        ax_ov.scatter(pts[::24, 0], pts[::24, 1], c=col, marker=mk, s=11.0, alpha=0.88,
                      edgecolors="#1F2937", linewidths=0.30, rasterized=True, zorder=5)
        kde_contours(ax_ov, pts, col, xlim_ov, ylim_ov)
        handles_c.append(Line2D([], [], ls="", color=col, marker=mk, ms=4.5, mec="#111827", mew=0.45, label=CHAN_SHORT[c]))
    ax_ov.set_xlim(*xlim_ov)
    ax_ov.set_ylim(*ylim_ov)
    ax_ov.text(-88, 19, "I/Q Skew\n(100%)", fontsize=5.2, color=TEAL, fontweight="bold", ha="left")
    ax_ov.text(28, 52, "Rapp PA\n(100%)", fontsize=5.2, color=RED, fontweight="bold", ha="right")
    zx0, zx1, zy0, zy1 = -12.0, 26.5, -37.5, -14.0
    ax_ov.add_patch(Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, fill=False, ec=INK, lw=0.75, ls="--", zorder=9))
    ax_ov.text(-14.5, -11.2, "Proper triad → (c)", fontsize=5.0, color=INK, fontweight="bold", ha="left")

    # --- (c) Orthogonal Zoom (LD2, LD3) Resolving the Proper-Channel Triad ---
    cns_letter(f, "c", 0.592, 0.915)
    ax_z = axis(f, 0.635, 0.215, 0.156, 0.620, "Triad zoom (LD2–LD3)", "LD2", "LD3", box=True)
    ax_z.yaxis.labelpad = 1.0
    ax_z.set_facecolor("#FBFDFF")
    xlim_z, ylim_z = (-37.5, -14.5), (-33.5, 20.5)
    for j in (0, 2, 4):  # AWGN, Impulsive, Stale Fading
        col = cluster_cols[j]
        mk = markers[j]
        pts = xyz[j][:, 1:]  # (LD2, LD3)
        ax_z.scatter(pts[:, 0], pts[:, 1], c=col, marker=mk, s=4.5, alpha=0.28, linewidths=0, rasterized=True, zorder=2)
        ax_z.scatter(pts[::18, 0], pts[::18, 1], c=col, marker=mk, s=13.0, alpha=0.90,
                     edgecolors="#1F2937", linewidths=0.32, rasterized=True, zorder=5)
        kde_contours(ax_z, pts, col, xlim_z, ylim_z)
    ax_z.set_xlim(*xlim_z)
    ax_z.set_ylim(*ylim_z)
    ax_z.text(-19.5, 17.6, "AWGN (99.6%)", fontsize=5.2, color=BLUE, fontweight="bold", ha="right")
    ax_z.text(-23.5, 6.2, "Impulsive (95.9%)", fontsize=5.2, color=GOLD, fontweight="bold", ha="center")
    ax_z.text(-29.0, -18.5, "Stale Fading\n(100%, ΔLD3 = 41)", fontsize=5.15, color=VIOLET, fontweight="bold", ha="center")
    f.add_artist(ConnectionPatch(xyA=(zx1, zy1), coordsA=ax_ov.transData,
                                 xyB=(xlim_z[0], ylim_z[1]), coordsB=ax_z.transData,
                                 color=INK, lw=0.52, ls=":", zorder=12))
    f.add_artist(ConnectionPatch(xyA=(zx1, zy0), coordsA=ax_ov.transData,
                                 xyB=(xlim_z[0], ylim_z[0]), coordsB=ax_z.transData,
                                 color=INK, lw=0.52, ls=":", zorder=12))

    # --- (d) 5x5 Three-Seed Mean Row-Normalized Recall Matrix (99.1%) ---
    cns_letter(f, "d", 0.802, 0.915)
    ax_cm = f.add_axes([0.838, 0.285, 0.148, 0.495])
    cm_mean = np.mean([np.asarray(d["confusion"], dtype=float) for d in D["fisher"]], axis=0)
    cm_pct = 100.0 * cm_mean / cm_mean.sum(axis=1, keepdims=True)
    ax_cm.imshow(cm_pct, cmap=CMAP_CONF, vmin=0.0, vmax=100.0, aspect="auto")
    short5 = ["AWGN", "PA", "Imp.", "I/Q", "Fade"]
    for r_i in range(5):
        for c_j in range(5):
            v = cm_pct[r_i, c_j]
            txt = "100" if v >= 99.95 else ("0" if v < 0.05 else f"{v:.1f}")
            ax_cm.text(c_j, r_i, txt, ha="center", va="center", fontsize=5.1,
                       fontweight="bold" if r_i == c_j else "normal",
                       color="white" if v > 55 else ("#94A3B8" if v < 0.05 else INK))
    ax_cm.set_xticks(range(5), short5, fontsize=5.1, rotation=35, ha="right")
    ax_cm.set_yticks(range(5), short5, fontsize=5.2)
    ax_cm.set_xticks(np.arange(-0.5, 5, 1), minor=True)
    ax_cm.set_yticks(np.arange(-0.5, 5, 1), minor=True)
    ax_cm.grid(which="minor", color="white", lw=1.0)
    ax_cm.tick_params(which="minor", length=0)
    ax_cm.tick_params(length=1.4, pad=1.2)
    for sp in ax_cm.spines.values():
        sp.set_visible(False)
    ax_cm.set_title("Recall (%)", loc="left", pad=4.0, fontsize=7.2, fontweight="bold")
    ax_cm.set_xlabel("Predicted", fontsize=6.2, labelpad=1.5)

    f.legend(handles=handles_c, ncol=5, loc="center", bbox_to_anchor=(0.665, 0.095),
             fontsize=6.1, handlelength=0.8, columnspacing=0.75)
    f.text(0.665, 0.026, f"Validation-fitted post-hoc Fisher diagnostic   ·   Three-seed Kodak mean {accuracy():.1f}%",
           ha="center", fontsize=6.7, fontweight="bold", color=INK)
    save_cns_figure(f, 3)


# ===========================================================================
# Fig. 5 (figA4): Framed Visual Comparison Plate with Loupe Connectors
# ===========================================================================
def plate():
    data = json.loads((CACHE / "plate.json").read_text())
    assert data["device"] == "cpu" and data["base_seed"] == D["training"]["seeds"][0]
    f = canvas(4.24)
    bg_ax = f.add_axes([0, 0, 1, 1], zorder=-5)
    bg_ax.axis("off")
    bg_ax.set_xlim(0, 1)
    bg_ax.set_ylim(0, 1)

    headings = [
        ("Original", INK, "#F1F5F9"),
        ("BPG + 5G NR\nEVM-CQI, clipped LLR", RED, "#FDF2F4"),
        ("SwinJSCC + ICL\n(Gauss)", GOLD, "#FEF8EE"),
        ("ICL + Our Pilot\n(2D Chu + QPSK)", TEAL, "#EEF9F5"),
        ("Ours\n" + r"($\alpha=0$)", BLUE, "#EBF3FE"),
        ("+ Perc. LoRA\n" + r"($\alpha=1$)", ORANGE, "#FFF3E8"),
    ]
    # Subtle vertical highlight cards behind protagonist columns (Ours & + Perc. LoRA)
    for col_idx, tint, edge in [(4, "#F5F9FF", "#BFD7F2"), (5, "#FFF9F4", "#F2CFB3")]:
        left_c = 0.005 + col_idx * 0.1655
        bg_ax.add_patch(FancyBboxPatch((left_c - 0.002, 0.016), 0.162, 0.968,
                                       boxstyle="round,pad=0.003,rounding_size=0.012",
                                       fc=tint, ec=edge, lw=0.75, zorder=-4))

    for i, (title, col_i, pill_bg) in enumerate(headings):
        left = 0.007 + i * 0.1655
        bg_ax.add_patch(FancyBboxPatch((left, 0.916), 0.158, 0.058,
                                       boxstyle="round,pad=0.002,rounding_size=0.010",
                                       fc=pill_bg, ec=lighten(col_i, 0.45), lw=0.65))
        f.text(left + 0.079, 0.945, title, ha="center", va="center", fontsize=6.55, weight="bold", color=col_i)

    for j, (stem, c, x, y) in enumerate([("kodim08", "C2", 548, 220), ("kodim23", "C3", 115, 166)]):
        top = 0.896 - 0.448 * j
        for i, (key, (title, col_i, pill_bg)) in enumerate(zip(["src", "bpg", "icl", "chu_icl", "det_a0", "perc_a1"], headings)):
            left = 0.007 + i * 0.1655
            pic = np.asarray(Image.open(CACHE / f"{stem}_{key}.png"))
            assert pic.shape == (512, 768, 3)
            # Full image
            y_full = top - 0.184
            a_full = f.add_axes([left, y_full, 0.158, 0.184])
            a_full.axis("off")
            a_full.imshow(pic, interpolation="none")
            for ec_col, lw in [(INK, 1.3), ("#FFE87B", 0.72)]:
                a_full.add_patch(Rectangle((x - 0.5, y - 0.5), 156, 104, fill=False, ec=ec_col, lw=lw))

            # Detail crop + loupe connector lines
            y_crop = y_full - 0.194
            a_crop = f.add_axes([left, y_crop, 0.158, 0.184])
            a_crop.axis("off")
            a_crop.imshow(pic[y:y + 104, x:x + 156], interpolation="none")
            border_col = col_i if i in (4, 5) else "#CBD5E1"
            a_crop.add_patch(Rectangle((0, 0), 155, 103, fill=False, ec=border_col, lw=1.25 if i in (4, 5) else 0.65))
            roi_l = left + (x / 768.0) * 0.158
            roi_r = left + ((x + 156) / 768.0) * 0.158
            roi_b = y_full + (1.0 - (y + 104) / 512.0) * 0.184
            bg_ax.plot([roi_l, left + 0.002], [roi_b, y_crop + 0.184], color=col_i if i in (4, 5) else "#94A3B8",
                       lw=0.65, ls=":", alpha=0.85)
            bg_ax.plot([roi_r, left + 0.156], [roi_b, y_crop + 0.184], color=col_i if i in (4, 5) else "#94A3B8",
                       lw=0.65, ls=":", alpha=0.85)

            if i:
                ps, lp = data["images"][stem][key]
                label = f"{ps:.2f} / {lp:.4f}"
            else:
                label = f"{stem} · {CHAN_SHORT[c]}"
            y_lbl = top - 0.412
            if i in (4, 5):
                bg_ax.add_patch(FancyBboxPatch((left + 0.006, y_lbl - 0.015), 0.146, 0.030,
                                               boxstyle="round,pad=0.001,rounding_size=0.008",
                                               fc="white", ec=lighten(col_i, 0.55), lw=0.6))
            f.text(left + 0.079, y_lbl, label, ha="center", va="center", fontsize=6.95,
                   weight="bold" if i in (0, 4, 5) else "normal",
                   color=col_i if i in (4, 5) else INK)
    save_cns_figure(f, 4)


# ===========================================================================
# Fig. 6 (figA5): Continuous Alpha Pareto Ribbon, Multi-CBR Gain & Outage Zone
# ===========================================================================
def control():
    f = canvas(3.26)
    tags = [L, G, H, W]
    legend(f, tags, 0.660, 0.950, 4, fontsize=6.35, columnspacing=0.78)

    # --- (a) Continuous Single-Checkpoint Alpha Pareto Trajectory ---
    cns_letter(f, "a", 0.012, 0.935)
    f.text(0.038, 0.932, r"Single checkpoint, continuous $\alpha: 0 \rightarrow 1$",
           weight="bold", va="top", fontsize=7.4, color=INK)
    for i, m in enumerate([3, 2]):
        a = axis(f, 0.082, 0.535 - i * 0.365, 0.224, 0.282, "", "" if i == 0 else PSNR,
                 ["LPIPS-VGG ↓", "LPIPS-Alex ↓"][i])
        for c, color, mark in [("C2", BLUE, "o"), ("C4", RED, "^")]:
            vals = np.array([D["alpha"][c][k] for k in sorted(D["alpha"][c], key=float)])
            xs_a, ys_a = vals[:, 0, 0], vals[:, m, 0]
            a.fill_betweenx(ys_a, xs_a.min() - 0.04, xs_a, color=color, alpha=0.06, lw=0)
            a.errorbar(xs_a, ys_a, xerr=vals[:, 0, 1], yerr=vals[:, m, 1],
                       marker=mark, color=color, lw=1.45, elinewidth=0.62, ms=3.4,
                       mec="white", mew=0.50, label=CHAN_SHORT[c], capsize=1.1, zorder=4)
            # Highlight alpha=0 (open ring) and alpha=1 (filled diamond)
            a.plot(xs_a[0], ys_a[0], marker=mark, zorder=6, ms=4.8, mec=color, mew=1.1, mfc="white")
            if i == 0 and c == "C2":
                a.text(xs_a[0] - 0.05, ys_a[0], r"$\alpha{=}0$", fontsize=5.05, color=BLUE, ha="right", va="center", fontweight="bold")
                a.text(xs_a[-1], ys_a[-1] - 0.010, r"$\alpha{=}1$ (-10.7%)", fontsize=5.0, color=BLUE, ha="left", va="top", fontweight="bold")
        a.yaxis.set_major_locator(MaxNLocator(3))
        a.set_xlim(26.10, 27.95)
        a.set_xticks([26.3, 27.0, 27.7])
        if not i:
            a.set_ylim(0.295, 0.395)
            a.tick_params(labelbottom=False)
    f.legend(*a.get_legend_handles_labels(), loc="center", bbox_to_anchor=(0.192, 0.036), ncol=2, fontsize=6.4)

    # --- (b) Multi-Rate Rapp PA Scaling with Shaded Advantage Ribbon ---
    cns_letter(f, "b", 0.352, 0.900)
    a_b = axis(f, 0.402, 0.205, 0.242, 0.565, "Rapp PA · multi-rate scaling", "Nominal CBR", PSNR)
    ks = sorted({k for k, r in D["rates"]})
    x_cbr = np.arange(len(ks))
    cbr_curves = {t: [row("C2" if k == 32 else f"C2_k{k}_R4", t) for k in ks] for t in tags}
    shade_advantage(a_b, x_cbr, [r[0] for r in cbr_curves[W]], [r[0] for r in cbr_curves[G]], color=BLUE, alpha=0.13)
    for t in tags:
        trend(a_b, x_cbr, cbr_curves[t], t)
    for idx_k in range(len(ks)):
        g_db = cbr_curves[W][idx_k][0] - cbr_curves[G][idx_k][0]
        a_b.text(idx_k, cbr_curves[W][idx_k][0] + 0.17, f"+{g_db:.2f}", ha="center", va="bottom",
                 fontsize=5.3, color=BLUE, fontweight="bold")
    a_b.set_xticks(x_cbr, [f"1/{1536 // k}\n(k={k})" for k in ks])
    a_b.margins(x=0.16, y=0.18)

    # --- (c) Multipath Stale-CQI Stability vs Digital Cliff-Outage Zone ---
    cns_letter(f, "c", 0.692, 0.900)
    a_c = axis(f, 0.742, 0.465, 0.236, 0.305, "Multipath · stale CQI", "", PSNR)
    x_st = AX["stale"]
    st_curves = {t: [row(f"stale{v}", t) for v in x_st] for t in tags}
    shade_advantage(a_c, x_st, [r[0] for r in st_curves[W]], [r[0] for r in st_curves[G]], color=BLUE, alpha=0.12)
    for t in tags:
        trend(a_c, x_st, st_curves[t], t)
    a_c.set_xticks(x_st)
    a_c.tick_params(labelbottom=False)
    a_c.yaxis.set_major_locator(MaxNLocator(3))

    a_dig = axis(f, 0.742, 0.205, 0.236, 0.195, "", "Nominal CQI SNR (dB)", "Digital (dB)")
    a_dig.axvspan(6.2, 16.6, color="#FDF2F4", alpha=0.95, zorder=0)
    trend(a_dig, x_st, [row(f"stale{v}", B) for v in x_st], B)
    a_dig.set_xlim(3.4, 16.6)
    a_dig.set_xticks(x_st)
    a_dig.set_yticks([13, 17, 21])
    a_dig.text(11.4, 16.6, "100% cliff outage\n(stale CQI ≥ 7 dB)", ha="center", va="center",
               fontsize=5.35, color=RED, fontweight="bold")
    legend(f, [B], 0.860, 0.040, 1, fontsize=6.25)
    save_cns_figure(f, 5)


# ===========================================================================
# Fig. 7 (figA6): Billed Pilot Sweet-Spot Band, CFO Drift Regimes & A800 Speedup Wedge
# ===========================================================================
def scaling():
    f = canvas(2.88)
    tags = [L, H, W]
    legend(f, tags, 0.5, 0.946, 3, fontsize=6.7)
    rs = sorted({r for k, r in D["rates"]})

    # --- (a) Billed Pilot Budget Sweet-Spot Band ---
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
    a.set_xticks(range(len(rs)), pct_labels, fontsize=5.95)
    a.text(2.0, 25.73, "Optimal\nsweet spot", ha="center", va="bottom", fontsize=5.3, color=BLUE, fontweight="bold")

    # --- (b) Residual Intra-Block CFO Drift Regimes ---
    cns_letter(f, "b", 0.352, 0.865)
    b = axis(f, 0.408, 0.248, 0.246, 0.515, "Unseen residual CFO", "Phase drift per block (deg)", PSNR)
    x_cfo = AX["drift"]
    b.axvspan(-2.0, 17.5, color="#EEF9F5", alpha=0.75, zorder=0)
    cfo_curves = {t: [row(f"drift{v}", t) for v in x_cfo] for t in tags}
    shade_advantage(b, x_cfo, [r[0] for r in cfo_curves[W]], [r[0] for r in cfo_curves[L]], color=BLUE, alpha=0.11)
    for t in tags:
        trend(b, x_cfo, cfo_curves[t], t)
    b.set_xlim(-2.0, 47.0)
    b.set_xticks(x_cfo)
    b.text(7.5, 26.42, "Mild drift\n(≤ 0.21 dB loss)", ha="center", va="bottom", fontsize=5.15, color=TEAL, fontweight="bold")

    # --- (c) Synchronized A800 Latency Scaling Wedge ---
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
            opts.update(
                ls="-" if is_eager else "--",
                mfc=opts["color"] if is_eager else "white",
                mec="white" if (is_eager and t == W) else opts["color"],
                mew=0.65 if (is_eager and t == W) else 0.88,
            )
            c.plot(lengths, [latency(n, t, mode) for n in lengths], **opts)
    c.set_yscale("log")
    c.set_xticks(lengths)
    c.set_xlim(205, 1098)
    c.set_ylim(0.068, 7.2)
    c.set_yticks([0.1, 0.2, 0.5, 1, 2, 5], ["0.1", "0.2", "0.5", "1", "2", "5"])
    c.minorticks_off()
    lat_icl = y_icl_g[-1]
    lat_ours = y_ours_g[-1]
    c.annotate(
        "", xy=(1064, lat_ours * 1.04), xytext=(1064, lat_icl * 0.96),
        arrowprops=dict(arrowstyle="<->", color=BLUE, lw=1.0, mutation_scale=7), zorder=7,
    )
    c.plot([1020, 1064], [lat_icl, lat_icl], color=TEAL, lw=0.6, ls=":", zorder=4)
    c.plot([1020, 1064], [lat_ours, lat_ours], color=BLUE, lw=0.6, ls=":", zorder=4)
    c.text(1005, 1.40, f"{lat_icl / lat_ours:.1f}× faster\n(Graph)",
           ha="right", va="center", fontsize=5.5, color=BLUE, fontweight="bold",
           bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.90), zorder=8)
    c.text(850, 5.20, r"$\mathcal{O}(N_d^2)$", fontsize=5.2, color=TEAL, fontweight="bold")
    c.text(600, 0.80, r"$\mathcal{O}(N_d)$", fontsize=5.2, color=BLUE, fontweight="bold")
    f.legend(
        handles=[
            Line2D([], [], color=INK, ls="-", lw=1.25, label="Eager (scripted WL anchor)"),
            Line2D([], [], color=INK, ls="--", lw=1.25, label="CUDA Graph replay"),
        ],
        loc="center", bbox_to_anchor=(0.716, 0.048), ncol=2, fontsize=6.4,
    )
    save_cns_figure(f, 6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", type=int, nargs="+", choices=range(7), default=range(7))
    parser.add_argument("--reuse-plate", action="store_true", help="Reuse the CPU render in cache/step3")
    parser.add_argument("--copy-to", type=Path)
    args = parser.parse_args()
    if {0, 4}.intersection(args.only) and not args.reuse_plate:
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


if __name__ == "__main__":
    main()
