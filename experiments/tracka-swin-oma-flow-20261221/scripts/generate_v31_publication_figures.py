# Academic Figure Skill Asset Confirmation (verified against assets/figures/ & AgentFigureGallery)
# Fig. 2 (a-c) LineTrend -> assets/figures/LineTrend/plot_sweep.py -> param inherit
# Fig. 2 (d-e) GroupedBarChart -> assets/figures/GroupedBarChart/plot_GroupedBarChartv1.py -> param inherit
# Fig. 3 (a) LineTrend + Polar Constellation -> assets/figures/LineTrend/plot_trend.py -> param inherit
# Fig. 3 (b) Forest BCa CI -> cross-type inherit (BarComparison) -> param inherit
# Fig. 3 (c) BarAblation -> assets/figures/BarAblation/plot_bar_ablation.py -> param inherit
# Fig. 4 (a-c) LineTrend + Manifold Fisher -> assets/figures/PCA/ + AgentFigureGallery plotkit -> param inherit
# Fig. 5 RGB Visual Plate -> image_plate -> param inherit
# Fig. 6-7 LineTrend + Scaling Callout -> AgentFigureGallery scaling_zoom -> param inherit
"""Rebuild the Track A IEEE TCCN vector figure suite on CPU (4-skill unified design)."""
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
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse, Patch, Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np
from PIL import Image

from v31_publication_data import (
    D, D32, W, Z, H, R, G, P, L, B, O, KN, C, K, E, LAT,
    ROOT, FIG, CACHE, row, pair, accuracy, gate_rates, constellation, latency,
)

# Academic Figure Skill + AgentFigureGallery + figures4papers Unified Baseline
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

INK = "#162638"
BLUE = "#1B5AA3"      # Hero protagonist (Ours)
NAVY = "#0D3B6E"      # High-IRR refinement (WL-DA EB-Shrink)
TEAL = "#117864"      # Matched-pilot (ICL + Our Pilot)
STEEL = "#35859B"     # Single-ring ablation (WL-DA 1-Ring ZC)
RED = "#B2182B"       # Separated digital / high-PAPR emphasis
GOLD = "#C97A10"      # SwinJSCC + ICL (Gauss)
VIOLET = "#762A83"    # SwinJSCC + ICL (ZC)
GRAY = "#5E6E7E"      # SwinJSCC + LMMSE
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
    "font.size": 7.4,
    "axes.titlesize": 8.0,
    "axes.titleweight": "bold",
    "axes.titlepad": 5.0,
    "axes.labelsize": 7.5,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#4B5D70",
    "axes.linewidth": 0.6,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.labelsize": 6.9,
    "ytick.labelsize": 6.9,
    "xtick.major.size": 2.3,
    "ytick.major.size": 2.3,
    "legend.fontsize": 6.9,
    "legend.frameon": False,
    "legend.handlelength": 1.85,
    "legend.columnspacing": 1.1,
    "legend.handletextpad": 0.45,
    "legend.borderaxespad": 0.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "svg.hashsalt": "v32",
    "hatch.linewidth": 0.30,
    "mathtext.fontset": "dejavusans",
    "axes.axisbelow": True,
})

# Double-column IEEE / CNS journal width (182 mm = 7.165 in)
WIDTH = 7.16
PSNR = "PSNR (dB)"
AX = D["sweep_axes"]


def lighten(hex_color: str, factor: float = 0.36) -> tuple[float, float, float]:
    """Vivid-Figure-Skill soft-fill helper: mix hex_color toward white by (1 - factor)."""
    r, g, b = to_rgb(hex_color)
    return (1.0 - (1.0 - r) * factor, 1.0 - (1.0 - g) * factor, 1.0 - (1.0 - b) * factor)


def darken(hex_color: str, factor: float = 0.80) -> tuple[float, float, float]:
    r, g, b = to_rgb(hex_color)
    return (r * factor, g * factor, b * factor)


def canvas(height: float):
    return plt.figure(figsize=(WIDTH, height), facecolor="white")


def axis(f, x, y, w, h, title="", xlabel="", ylabel=PSNR):
    a = f.add_axes([x, y, w, h])
    a.set(title=title, xlabel=xlabel, ylabel=ylabel)
    a.yaxis.set_major_locator(MaxNLocator(5))
    a.grid(axis="y", color="#E9EEF3", lw=0.45)
    a.margins(x=0.08, y=0.13)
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
        ms=4.3 if t == O else (3.7 if is_hero else 3.1),
        mfc=color if (is_hero or t == O) else "white",
        mec="white" if is_hero else color,
        mew=0.65 if is_hero else 0.8,
        lw=1.55 if is_hero else (0.95 if t == O else 1.0),
        zorder=6 if is_hero else (4 if t == B else 3),
        label=label,
    )


def legend(f, tags, x, y, n, **kw):
    handles = [Line2D([], [], **style(t)) for t in tags]
    f.legend(handles=handles, loc="center", bbox_to_anchor=(x, y), ncol=n, **kw)


def trend(a, x, vals, t, ribbon: bool = True):
    assert len(x) == len(vals)
    xs = np.asarray(x, dtype=float)
    ys = np.asarray([r[0] for r in vals], dtype=float)
    sd = np.asarray([r[1] for r in vals], dtype=float) if len(vals[0]) == 9 else None
    opts = style(t)
    if sd is not None and ribbon and t in (W, "JS", H):
        a.fill_between(xs, ys - sd, ys + sd, color=opts["color"], alpha=0.13 if t in (W, "JS") else 0.08, lw=0, zorder=1)
    a.errorbar(
        xs, ys, yerr=sd, **opts,
        capsize=1.35, elinewidth=0.68, ecolor=opts["color"],
    )


def sweep(a, group, tags):
    x = AX[group]
    for t in tags:
        trend(a, x, [row(group + str(v), t) for v in x], t)
    a.set_xticks(x)


def delta_arrow(a, x_pos: float, y_lo: float, y_hi: float, text: str, color: str = BLUE,
                text_dx: float = 0.0, ha: str = "right", fontsize: float = 5.8):
    """AgentFigureGallery & Academic-Figure-Skill direct delta callout arrow."""
    a.annotate(
        "", xy=(x_pos, y_hi), xytext=(x_pos, y_lo),
        arrowprops=dict(arrowstyle="<->", color=color, lw=0.95, shrinkA=1.0, shrinkB=1.0),
        zorder=7,
    )
    a.text(
        x_pos + text_dx, 0.5 * (y_lo + y_hi), text,
        color=color, fontsize=fontsize, fontweight="bold", ha=ha, va="center",
        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.86),
        zorder=8,
    )


def draw_cov_ellipse(a, pts_2d: np.ndarray, color: str, n_std: float = 2.35):
    """AgentFigureGallery manifold confidence ellipse + tactile centroid marker."""
    mu = pts_2d.mean(axis=0)
    cov = np.cov(pts_2d.T)
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = np.maximum(vals[order], 1e-6), vecs[:, order]
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    w, h = 2.0 * n_std * np.sqrt(vals)
    a.add_patch(Ellipse(mu, w, h, angle=angle, facecolor=color, alpha=0.10, edgecolor=color, lw=0.75, ls="--", zorder=2))
    a.scatter([mu[0]], [mu[1]], s=18, facecolor=color, edgecolor="#111827", linewidth=0.55, zorder=6)


def bar_visual(t: str, j: int):
    """Vivid-Figure-Skill soft-fill + deep-edge with strong Hero anchor contrast."""
    label, color, *_ = STYLE[t]
    is_hero = t == W
    is_plugin = t == P
    fc = color if is_hero else lighten(color, 0.56 if is_plugin else 0.36)
    ec = darken(color, 0.72) if is_hero else darken(color, 0.92)
    hatch = ["///", "", "...", "xx", "", "\\\\\\"][j]
    return label, color, dict(facecolor=fc, edgecolor=ec, linewidth=0.85 if is_hero else 0.65, hatch=hatch)


def main_plot():
    """Fig. 2: External-baseline sweeps (AWGN, Rapp PA, Impulsive) + Perceptual & Classification bars."""
    f = canvas(4.76)
    tags = [B, L, G, R, W]
    legend(f, [O, *tags], 0.5, 0.954, 3, fontsize=6.55, columnspacing=1.05)
    for i, (group, title) in enumerate(zip(
        ["AWGN", "Rapp", "Middleton"],
        ["(a) AWGN channel", "(b) Rapp SSPA + AM/PM (12 dB)", "(c) Middleton-A impulsive noise"],
    )):
        a = axis(
            f, 0.068 + i * 0.330, 0.576, 0.255, 0.246, title,
            "SNR (dB)" if i in (0, 2) else "IBO (dB)", PSNR if i == 0 else "",
        )
        sweep(a, group, tags)
        if i == 0:
            trend(a, AX["AWGN"], [row(f"AWGN{v}", O) for v in AX["AWGN"]], O, ribbon=False)
        elif i == 2:
            y_ours = row("Middleton12", W)[0]
            y_bpg = row("Middleton12", B)[0]
            delta_arrow(a, 11.72, y_bpg + 0.08, y_ours - 0.08, f"+{y_ours - y_bpg:.1f} dB",
                        color=BLUE, text_dx=-0.25, ha="right", fontsize=5.7)

    bars = [B, L, G, R, W, P]
    cticks = ["AWGN", "Rapp\nPA", "Impul-\nsive", "I/Q\nSkew", "Stale\nFading"]
    seed_dx = (-0.024, 0.0, 0.024)
    for i, (ds, m, title, y, hb, ybounds) in enumerate([
        (K, 3, "(d) Kodak24 · held-out LPIPS-VGG ↓", "LPIPS-VGG", False, (0.26, 0.53)),
        (E, 5, "(e) ImageNet-Ext200 · top-1 accuracy ↑", "Accuracy (%)", True, (42.0, 74.5)),
    ]):
        a = axis(f, 0.074 + i * 0.498, 0.072, 0.411, 0.278, title, "", y)
        y_lo, y_hi = ybounds
        handles = []
        for j, t in enumerate(bars):
            label, raw_col, fmt = bar_visual(t, j)
            label += {P: r" ($\alpha=1$)"}.get(t, "")
            xpos = np.arange(len(C)) + 0.138 * (j - 2.5)
            vals = [row(c, t, m, ds) for c in C]
            heights, bottoms, errs = [], [], []
            dot_x, dot_y = [], []
            for ci, rv in enumerate(vals):
                v0 = rv[0]
                sd = rv[1] if len(rv) == 9 else 0.0
                if hb and v0 < y_lo:
                    stub = y_lo + 0.08 * (y_hi - y_lo)
                    bottoms.append(y_lo)
                    heights.append(stub - y_lo)
                    errs.append(0.0)
                    a.plot(xpos[ci], stub, marker="v", color=RED, ms=3.0, zorder=6)
                    v_str = "0%" if v0 < 0.05 else f"{v0:.1f}%"
                    a.text(xpos[ci], stub + 0.032 * (y_hi - y_lo), v_str, ha="center", va="bottom",
                           fontsize=5.3, color=RED, weight="bold")
                elif (not hb) and v0 > y_hi:
                    cap = y_hi - 0.05 * (y_hi - y_lo)
                    bottoms.append(y_lo)
                    heights.append(cap - y_lo)
                    errs.append(0.0)
                    a.plot(xpos[ci], cap, marker="^", color=RED, ms=3.0, zorder=6)
                    a.text(xpos[ci] - 0.09, cap - 0.01 * (y_hi - y_lo), f"{v0:.2f}", ha="right", va="top",
                           fontsize=5.4, color=RED, weight="bold")
                else:
                    bottoms.append(y_lo)
                    heights.append(v0 - y_lo)
                    errs.append(sd)
                    if len(rv) == 9:
                        for s_idx, sv in enumerate(rv[2:5]):
                            if y_lo <= sv <= y_hi:
                                dot_x.append(xpos[ci] + seed_dx[s_idx])
                                dot_y.append(sv)
            a.bar(
                xpos, heights, 0.126, bottom=bottoms,
                yerr=errs if any(e > 0 for e in errs) else None,
                error_kw=dict(capsize=1.15, elinewidth=0.62, capthick=0.58, ecolor=INK),
                zorder=3 if t != W else 4, **fmt,
            )
            if dot_x:
                a.scatter(
                    dot_x, dot_y, s=4.8,
                    facecolor="white" if t == W else raw_col,
                    edgecolor=INK if t == W else darken(raw_col, 0.75),
                    linewidth=0.38, alpha=0.88, zorder=5,
                )
            handles.append(Patch(label=label, **fmt))
        a.set_ylim(y_lo, y_hi)
        a.set_xticks(range(len(C)), cticks, fontsize=6.45)
        a.set_xlim(-0.54, 4.54)
    f.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, 0.438), ncol=3, fontsize=6.5,
             handlelength=1.25, columnspacing=1.05)
    save_cns_figure(f, 1)


def probes():
    """Fig. 3: (a) Prop. 1 Gain MSE vs Empirical PA Sharpness, (b) 2x2x2 Factorial BCa CIs,
    (c) Independently Trained Single-Carrier & OFDM Pilot Benchmark."""
    f = canvas(4.86)
    f.text(0.025, 0.968, "(a) PA knee sharpness at 12 dB (IBO = 1 dB): Prop. 1 gain MSE vs. Kodak24 PSNR",
           weight="bold", fontsize=8.3)
    pa_keys = ["Saleh", "Rapp_p1", "Rapp", "Rapp_p4", "SoftLimiter"]
    pa_ticks = ["Saleh", "Rapp\np=1", "Rapp\np=2", "Rapp\np=4", "Soft\nLimiter"]
    xs = np.arange(len(pa_keys))

    a = axis(f, 0.082, 0.652, 0.302, 0.232, "", "PA knee sharpness →", "LS gain MSE")
    for t, pkey, label in [
        (R, "ZC_1Ring", "1-Ring ZC"),
        (G, "Gaussian_frame64", "Gaussian (frame)"),
        (H, "CO_2Ring", "CO-2Ring"),
        (W, "Chu_CO_4Ring", "2D Chu-CO-4Ring"),
    ]:
        vals = [D32["n2_pa_theory"][f"{fam}_1"]["pilots"][pkey]["mse_12dB"] for fam in pa_keys]
        a.plot(xs, vals, **{**style(t), "label": label})
    a.set_xticks(xs, pa_ticks, fontsize=6.35)
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.35), ncol=2, fontsize=6.25, handlelength=1.25)

    ins = f.add_axes([0.404, 0.658, 0.165, 0.235], aspect="equal", xlim=(-1.55, 1.55), ylim=(-1.55, 1.55))
    ins.axis("off")
    for z, color in zip(constellation(), [RED, GOLD, TEAL, BLUE]):
        ins.add_patch(Circle((0, 0), abs(z), fill=False, ec=color, lw=0.75, alpha=0.85))
        ins.scatter([z.real], [z.imag], s=22, facecolor=color, edgecolor="white", linewidth=0.55, zorder=5)
    ins.axhline(0, lw=0.45, zorder=-1, color="#94A3B8")
    ins.axvline(0, lw=0.45, zorder=-1, color="#94A3B8")
    f.text(0.486, 0.625, "First subband\n4-ring probes", ha="center", fontsize=6.45)

    b = axis(f, 0.655, 0.652, 0.318, 0.232, "", "PA knee sharpness →", PSNR)
    for t, ekey in [
        ("NLG", "Nonlinear_Genie_Tuned"),
        (W, "Chu4_WLDA"),
        (Z, "ZC1_WLDA"),
        (H, "Chu4_ICL"),
        ("ZC_Scram_ICL", "ZC1_Scram_ICL"),
    ]:
        vals = [D32["n2_pa_empirical"][fam]["ibo1"][ekey] for fam in pa_keys]
        trend(b, xs, vals, t)
    y_hi = D32["n2_pa_empirical"]["SoftLimiter"]["ibo1"]["Chu4_WLDA"][0]
    y_lo = D32["n2_pa_empirical"]["SoftLimiter"]["ibo1"]["ZC1_WLDA"][0]
    delta_arrow(b, 4.0, y_lo + 0.06, y_hi - 0.06, f"+{y_hi - y_lo:.2f} dB",
                color=BLUE, text_dx=-0.16, ha="right", fontsize=5.7)
    b.set_xticks(xs, pa_ticks, fontsize=6.35)
    b.legend(loc="upper center", bbox_to_anchor=(0.48, -0.35), ncol=2, fontsize=6.15, handlelength=1.2, columnspacing=0.8)

    # Panel (b): N1 2x2x2 Factorial decomposition on Rapp PA & I/Q Skew (Kodak24, 95% BCa intervals)
    ax_b = axis(f, 0.185, 0.116, 0.282, 0.272, "(b) 2×2×2 factorial 95% BCa effects", "Paired PSNR effect (dB)", "")
    ax_b.axvline(0, color="#64748B", lw=0.75, ls="--")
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
    ax_b.axhspan(-0.45, 3.48, color="#F2F6FA", zorder=-2)
    for y_pos, (lbl, vals, col, mk) in zip(ys, eff_items):
        mu, lo, hi = vals[0], vals[1], vals[2]
        ax_b.hlines(y_pos, lo, hi, color=col, lw=1.35, zorder=3)
        ax_b.scatter([mu], [y_pos], marker=mk, s=18, facecolor=col, edgecolor="white", linewidth=0.5, zorder=5)
        ax_b.text(hi + 0.010, y_pos, f"+{mu:.2f}", va="center", ha="left", fontsize=5.3, color=col, fontweight="bold")
    ax_b.set_yticks(ys, [x[0] for x in eff_items], fontsize=6.15)
    ax_b.set_ylim(-0.55, len(eff_items) - 0.45)
    ax_b.set_xlim(-0.03, 0.44)
    ax_b.grid(axis="y", visible=False)

    # Panel (c): N4 Confounder-free independently trained OFDM benchmark
    ax_c = axis(f, 0.548, 0.146, 0.425, 0.244, "(c) Independently trained single-carrier & OFDM", "", PSNR)
    ofdm_conds = ["C2", "OFDM_Rapp", "OFDM_SoftLimiter", "OFDM_IQ"]
    ofdm_xlabels = ["SC\nRapp PA", "OFDM\nRapp", "OFDM\nSoftLim", "OFDM\nI/Q"]
    ofdm_bars = [
        ("Chu4_WLDA", "2D Chu-4Ring (0 dB)", BLUE, "", True),
        ("Chu1_WLDA", "1-Ring 2D Chu (0 dB)", TEAL, "...", False),
        ("Rand4_WLDA", "Rand-Phase 4Ring (3.1 dB)", GOLD, "\\\\\\", False),
        ("Ramp4_WLDA", "Trained Ramp 4Ring (12.0 dB)", RED, "///", False),
    ]
    b_handles = []
    seed_dx = (-0.028, 0.0, 0.028)
    for j, (okey, blab, col, hch, is_hero) in enumerate(ofdm_bars):
        vals = [D32["n4_ofdm_table"][c][okey] for c in ofdm_conds]
        fc = col if is_hero else lighten(col, 0.38)
        ec = darken(col, 0.72) if is_hero else darken(col, 0.92)
        fmt = dict(facecolor=fc, edgecolor=ec, linewidth=0.85 if is_hero else 0.65, hatch=hch)
        xpos = np.arange(len(ofdm_conds)) + 0.195 * (j - 1.5)
        ax_c.bar(
            xpos, [r[0] for r in vals], 0.176, yerr=[r[1] for r in vals],
            error_kw=dict(capsize=1.35, elinewidth=0.65, capthick=0.55, ecolor=INK),
            zorder=4 if is_hero else 3, **fmt,
        )
        dot_x, dot_y = [], []
        for ci, rv in enumerate(vals):
            if len(rv) >= 5:
                for s_idx, sv in enumerate(rv[2:5]):
                    dot_x.append(xpos[ci] + seed_dx[s_idx])
                    dot_y.append(sv)
        if dot_x:
            ax_c.scatter(
                dot_x, dot_y, s=4.8,
                facecolor="white" if is_hero else col,
                edgecolor=INK if is_hero else darken(col, 0.75),
                linewidth=0.38, alpha=0.88, zorder=5,
            )
        b_handles.append(Patch(label=blab, **fmt))
    ax_c.set_xticks(range(len(ofdm_conds)), ofdm_xlabels, fontsize=6.45)
    ax_c.set_ylim(0, 32.2)
    ax_c.set_yticks([0, 10, 20, 30])
    for ci, ckey in [(1, "OFDM_Rapp"), (2, "OFDM_SoftLimiter")]:
        v_chu4 = D32["n4_ofdm_table"][ckey]["Chu4_WLDA"][0]
        v_ramp = D32["n4_ofdm_table"][ckey]["Ramp4_WLDA"][0]
        ax_c.text(ci - 0.29, v_chu4 + 1.05, f"{v_chu4:.1f}", ha="center", color=BLUE, fontsize=5.7, weight="bold")
        ax_c.text(ci + 0.29, v_ramp + 1.05, f"{v_ramp:.1f}", ha="center", color=RED, fontsize=5.7, weight="bold")
    f.legend(handles=b_handles, loc="center", bbox_to_anchor=(0.760, 0.036), ncol=2,
             fontsize=6.15, handlelength=1.2, columnspacing=0.85, labelspacing=0.28)
    save_cns_figure(f, 2)


def fisher():
    """Fig. 4: (a) IRR 12..36 dB sweep + null-variance shrinkage, (b)-(c) Fisher operator manifold with 2D ellipses."""
    f = canvas(3.52)
    irr_vals = [12, 16, 20, 24, 28, 32, 36]
    tags_top = [L, R, H, W, "JS"]
    top_handles = []
    a = axis(f, 0.077, 0.502, 0.268, 0.300, "(a) I/Q sensitivity (12–36 dB)")
    key_map = {L: "LMMSE", R: "ZC_Raw_ICL", H: "Chu_ICL", W: "V31_Ours_Det", "JS": "N6_JS_Smooth_Ours"}
    for t in tags_top:
        vals = [D32["n6_irr_sweep"][f"IRR{v}"][key_map[t]] for v in irr_vals]
        opts = style(t)
        if t == W:
            opts.update(color="#4A89C8", ls="--", mfc="white", mec="#4A89C8", mew=0.8, lw=1.15, zorder=5,
                        label="Ours (fixed smooth)")
        ys = np.array([r[0] for r in vals])
        sd = np.array([r[1] for r in vals]) if len(vals[0]) == 9 else None
        if sd is not None and t == "JS":
            a.fill_between(irr_vals, ys - sd, ys + sd, color=NAVY, alpha=0.13, lw=0, zorder=1)
        a.errorbar(irr_vals, ys, yerr=sd, **opts, capsize=1.35, elinewidth=0.65)
        top_handles.append(Line2D([], [], **opts))
    f.legend(handles=top_handles, loc="center", bbox_to_anchor=(0.5, 0.956), ncol=5, fontsize=6.35, columnspacing=0.80)
    a.set_xticks(irr_vals)
    a.tick_params(labelbottom=False)

    b = axis(f, 0.077, 0.214, 0.268, 0.220, "", "Image rejection IRR (dB)", "Weight")
    g_js = [D32["n6_irr_gates"][f"IRR{n}"]["N6_JS_Smooth_Ours"]["gate_mean"] for n in irr_vals]
    s_old = [D32["n6_irr_gates"][f"IRR{n}"]["V31_Ours_Det"]["smoothing_mean"] for n in irr_vals]
    s_js = [D32["n6_irr_gates"][f"IRR{n}"]["N6_JS_Smooth_Ours"]["smoothing_mean"] for n in irr_vals]
    b.plot(irr_vals, g_js, color=NAVY, marker="o", ms=3.0, mec="white", mew=0.45, lw=1.25, label=r"$g_{\rm WL}$")
    b.plot(irr_vals, s_old, color=RED, marker="x", ms=3.0, lw=1.0, ls=":", label=r"$\lambda$ (fixed)")
    b.plot(irr_vals, s_js, color=TEAL, marker="^", ms=2.9, mfc="white", mew=0.75, lw=1.15, ls="--", label=r"$\lambda_{\rm EB}$ (null-var)")
    b.set(xticks=irr_vals, yticks=[0, 0.5, 1], ylim=(-0.08, 1.08))
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.45), ncol=3, fontsize=5.85, handlelength=1.1, columnspacing=0.55)

    i = 1
    diag = D["fisher"][i]
    with np.load(ROOT / f"cache/v31/projection_{i}.npz") as data:
        xyz = data["xyz"]
    np.testing.assert_allclose(xyz.mean(1), diag["kodak_centroids"], rtol=1e-6)
    h = f.add_axes([0.356, 0.210, 0.322, 0.596], projection="3d")
    h.view_init(elev=22, azim=-53)
    h.tick_params(labelsize=6.0, pad=-4)
    h.set(xlabel="LD1", ylabel="LD2", zlabel="LD3", xticks=[-80, -20, 40], yticks=[-30, 10, 60], zticks=[-20, 0, 15])
    for dim in [h.xaxis, h.yaxis, h.zaxis]:
        dim.labelpad = -5
        dim.pane.fill = False
        dim._axinfo["grid"].update(linewidth=0.38, color="#DCE6EE")
    f.text(0.515, 0.830, "(b) Held-out Fisher space", ha="center", weight="bold", fontsize=8.0)
    f.text(0.862, 0.830, "(c) Planar views", ha="center", weight="bold", fontsize=8.0)
    u = axis(f, 0.760, 0.566, 0.215, 0.218, "", "", "LD2")
    v = axis(f, 0.760, 0.182, 0.215, 0.218, "", "", "LD3")
    for ax, xlab in [(u, "LD1"), (v, "LD2")]:
        ax.set_xlabel(xlab, labelpad=0)
        ax.yaxis.set_major_locator(MaxNLocator(3))
        ax.tick_params(labelsize=6.4, pad=1)
    handles = []
    cluster_cols = [BLUE, RED, GOLD, TEAL, VIOLET]
    for j, (c, cloud) in enumerate(zip(C, xyz)):
        col = cluster_cols[j]
        mk = "o^sDP"[j]
        opts = dict(color=col, marker=mk, s=3.5, linewidths=0, alpha=0.38)
        h.scatter(*cloud.T, depthshade=False, **opts)
        mu3 = cloud.mean(axis=0)
        h.scatter([mu3[0]], [mu3[1]], [mu3[2]], color=col, marker=mk, s=24, edgecolors="#111827", linewidths=0.55)
        u.scatter(*cloud[:, :2].T, **opts)
        draw_cov_ellipse(u, cloud[:, :2], col)
        v.scatter(*cloud[:, 1:].T, **opts)
        draw_cov_ellipse(v, cloud[:, 1:], col)
        handles.append(Line2D([], [], ls="", color=col, marker=mk, ms=4.3, mec="#111827", mew=0.45, label=CHAN_SHORT[c]))
    f.legend(handles=handles, ncol=5, loc="center", bbox_to_anchor=(0.535, 0.172), fontsize=6.15, handlelength=0.75, columnspacing=0.6)
    f.text(0.685, 0.032, f"Validation-fitted diagnostic   ·   Three-seed Kodak mean {accuracy():.1f}%", ha="center", fontsize=6.9)
    save_cns_figure(f, 3)


def plate():
    """Fig. 5: Subjective visual reconstructions with PSNR / LPIPS-VGG."""
    data = json.loads((CACHE / "plate.json").read_text())
    assert data["device"] == "cpu" and data["base_seed"] == D["training"]["seeds"][0]
    f = canvas(4.06)
    headings = [
        "Original",
        "BPG + 5G NR\nEVM-CQI, clipped LLR",
        "SwinJSCC + ICL\n(Gauss)",
        "ICL + Our Pilot\n(2D Chu + QPSK)",
        "Ours\n" + r"($\alpha=0$)",
        "+ Perc. LoRA\n" + r"($\alpha=1$)",
    ]
    for j, (stem, c, x, y) in enumerate([("kodim08", "C2", 548, 220), ("kodim23", "C3", 115, 166)]):
        top = 0.885 - 0.439 * j
        for i, (key, title) in enumerate(zip(["src", "bpg", "icl", "chu_icl", "det_a0", "perc_a1"], headings)):
            left = 0.004 + i * 0.166
            col_i = [INK, RED, GOLD, TEAL, BLUE, ORANGE][i]
            if not j:
                f.text(left + 0.08, 0.949, title, ha="center", va="center", fontsize=6.8, weight="bold", color=col_i)
            pic = np.asarray(Image.open(CACHE / f"{stem}_{key}.png"))
            assert pic.shape == (512, 768, 3)
            for k, im in enumerate([pic, pic[y:y + 104, x:x + 156]]):
                a = f.add_axes([left, top - 0.191 - 0.197 * k, 0.16, 0.191])
                a.axis("off")
                a.imshow(im, interpolation="none")
                if k == 0:
                    for ec_col, lw in [(INK, 1.35), ("#FFE87B", 0.72)]:
                        a.add_patch(Rectangle((x - 0.5, y - 0.5), 156, 104, fill=False, ec=ec_col, lw=lw))
                elif i in (4, 5):
                    for sp in a.spines.values():
                        sp.set_visible(True)
                    a.add_patch(Rectangle((0, 0), 155, 103, fill=False, ec=col_i, lw=1.05))
            if i:
                ps, lp = data["images"][stem][key]
                label = f"{ps:.2f} / {lp:.4f}"
            else:
                label = f"{stem} · {CHAN_SHORT[c]}"
            f.text(left + 0.08, top - 0.419, label, ha="center", va="center", fontsize=7.15,
                   weight="bold" if i in (0, 4) else "normal", color=BLUE if i == 4 else INK)
    save_cns_figure(f, 4)


def control():
    """Fig. 6: (a) Continuous alpha RDP trade-off, (b) Multi-rate scaling, (c) Stale-CQI multipath."""
    f = canvas(3.14)
    tags = [L, G, H, W]
    legend(f, tags, 0.655, 0.935, 4, fontsize=6.45, columnspacing=0.78)
    f.text(0.17, 0.950, r"(a) One model, increasing $\alpha$", weight="bold", ha="center", fontsize=7.7)
    f.text(0.17, 0.875, r"$0\,\rightarrow\,0.25\,\rightarrow\,0.5\,\rightarrow\,0.75\,\rightarrow\,1$", ha="center", fontsize=6.9)
    for i, m in enumerate([3, 2]):
        a = axis(f, 0.082, 0.548 - i * 0.355, 0.220, 0.278, "", "" if i == 0 else PSNR,
                 ["LPIPS-VGG", "LPIPS-Alex"][i])
        for c, color, mark in [("C2", BLUE, "o"), ("C4", RED, "^")]:
            vals = np.array([D["alpha"][c][k] for k in sorted(D["alpha"][c], key=float)])
            a.errorbar(vals[:, 0, 0], vals[:, m, 0], xerr=vals[:, 0, 1], yerr=vals[:, m, 1],
                       marker=mark, color=color, lw=1.25, elinewidth=0.65, ms=3.3,
                       mec="white", mew=0.45, label=CHAN_SHORT[c], capsize=1.1)
            a.plot(vals[0, 0, 0], vals[0, m, 0], marker=mark, zorder=6, ms=4.5, mec=color, mew=1.0, mfc="white")
        a.yaxis.set_major_locator(MaxNLocator(3))
        a.set_xticks([26.3, 27.0, 27.7])
        if not i:
            a.tick_params(labelbottom=False)
    f.legend(*a.get_legend_handles_labels(), loc="center", bbox_to_anchor=(0.188, 0.036), ncol=2, fontsize=6.5)

    a = axis(f, 0.404, 0.220, 0.238, 0.524, "(b) Rapp PA · multi-rate", "Nominal CBR")
    ks = sorted({k for k, r in D["rates"]})
    for t in tags:
        trend(a, range(len(ks)), [row("C2" if k == 32 else f"C2_k{k}_R4", t) for k in ks], t)
    a.set_xticks(range(len(ks)), [f"1/{1536 // k}" for k in ks])
    a.margins(x=0.14)

    a = axis(f, 0.742, 0.460, 0.235, 0.284, "(c) Multipath · stale CQI")
    sweep(a, "stale", tags)
    a.tick_params(labelbottom=False)
    a.yaxis.set_major_locator(MaxNLocator(3))

    a_dig = axis(f, 0.742, 0.220, 0.235, 0.185, "", "Nominal SNR (dB)", "Digital PSNR (dB)")
    sweep(a_dig, "stale", [B])
    a_dig.set_yticks([13, 17, 21])
    a_dig.text(11.5, 14.3, "100% cliff outage (≥ 7 dB)", ha="center", fontsize=5.6, color=RED, fontweight="bold")
    legend(f, [B], 0.860, 0.040, 1)
    save_cns_figure(f, 5)


def scaling():
    """Fig. 7: (a) Billed pilot budget sweet spot, (b) Unseen CFO drift, (c) A800 linear latency scaling."""
    f = canvas(2.74)
    tags = [L, H, W]
    legend(f, tags, 0.5, 0.936, 3, fontsize=6.8)
    rs = sorted({r for k, r in D["rates"]})

    a = axis(f, 0.074, 0.256, 0.246, 0.502, "(a) Impaired-link mean", "Pilots per frame")
    a.axvline(2, color=BLUE, lw=0.75, ls="--", alpha=0.55, zorder=1)
    for t in tags:
        vals = []
        for r in rs:
            data = np.array([row(c if r == 4 else f"{c}_k32_R{r}", t) for c in ("C2", "C4", "C5")])
            agg = data.mean(0)
            if agg.size == 9:
                agg[1] = agg[2:5].std(ddof=1)
            vals.append(agg)
        trend(a, range(len(rs)), vals, t)
    a.set_xticks(range(len(rs)), [str(16 * r) for r in rs])
    a.text(2.0, 25.73, "Optimal (1.56%)", ha="center", va="bottom", fontsize=5.6, color=BLUE, fontweight="bold",
           bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88))

    b = axis(f, 0.408, 0.256, 0.246, 0.502, "(b) Residual CFO", "Drift per block (degrees)")
    sweep(b, "drift", tags)

    c = axis(f, 0.742, 0.256, 0.238, 0.502, "(c) A800 equalizer", r"Payload length $N_d$", "Latency (ms)")
    lengths = list(map(int, LAT))
    for t in tags:
        for mode in ["eager", "graph"]:
            opts = style(t)
            is_eager = mode == "eager"
            opts.update(
                ls="-" if is_eager else "--",
                mfc=opts["color"] if is_eager else "white",
                mec="white" if (is_eager and t == W) else opts["color"],
                mew=0.6 if (is_eager and t == W) else 0.85,
            )
            c.plot(lengths, [latency(n, t, mode) for n in lengths], **opts)
    c.set_yscale("log")
    c.set_xticks(lengths)
    c.set_xlim(205, 1095)
    c.set_yticks([0.1, 0.2, 0.5, 1, 2, 5], ["0.1", "0.2", "0.5", "1", "2", "5"])
    c.minorticks_off()
    lat_icl = latency(1020, H, "graph")
    lat_ours = latency(1020, W, "graph")
    c.annotate(
        "", xy=(1062, lat_ours * 1.04), xytext=(1062, lat_icl * 0.96),
        arrowprops=dict(arrowstyle="<->", color=BLUE, lw=0.95), zorder=7,
    )
    c.plot([1020, 1062], [lat_icl, lat_icl], color=TEAL, lw=0.6, ls=":", zorder=4)
    c.plot([1020, 1062], [lat_ours, lat_ours], color=BLUE, lw=0.6, ls=":", zorder=4)
    c.text(
        1005, 1.38, f"{lat_icl / lat_ours:.1f}× faster\n(Graph)",
        ha="right", va="center", fontsize=5.5, color=BLUE, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88), zorder=8,
    )
    f.legend(
        handles=[
            Line2D([], [], color=INK, ls="-", lw=1.2, label="Eager (scripted WL anchor)"),
            Line2D([], [], color=INK, ls="--", lw=1.2, label="CUDA Graph replay"),
        ],
        loc="center", bbox_to_anchor=(0.716, 0.052), ncol=2, fontsize=6.5,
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
