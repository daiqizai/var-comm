"""IEEE Print-Size (7.14-in Double-Column) `figures4papers` Complete 6-Figure Suite for
Track A (`Swin-OMA-Flow` Phase-3 Hardened & Audit-Clean Benchmark).

Generates 600-DPI PNGs in ARTIFACT_DIR + editable vector PDF & SVG in `scratch/trackA/figures_vector/`:
  - `figA1_main_comparison`            : AWGN, 3GPP Rapp IBO sweep, Middleton-A sweep, 5-Channel LPIPS & Top-1%
  - `figA2_ci_and_probe_ablation`      : Dedicated Paired PSNR CIs (dB), 6-Model Mechanism Ablation, 4-Ring Geometry
  - `figA3_uncertainty_and_operator_pca`: Spatial Impulse Tracking & Held-Out Iso-SNR 10 dB Operator PCA
  - `figA4_visual_rgb_plate`           : Full-Res Kodak24 Dual-ROI Plate (unified 24x1008 causal 5G NR LDPC path)
  - `figA5_rdp_and_multicbr`           : Single-Model D-P Trajectory (corrected Better-> axis) & Multi-CBR Curves
  - `figA6_overhead_nfe_latency`       : Probe Overhead Sweep {16..128}, Flow NFE {0..8} & Synchronized Latency
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["SOURCE_DATE_EPOCH"] = "1797292800"
sys.dont_write_bytecode = True

THIS_DIR = Path(__file__).resolve().parent
for _p in (THIS_DIR, THIS_DIR.parent / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import formal_common as fc
import oma_v2_models as om
import run_phase12_train_and_eval as rp

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
import torch

VECTOR_DIR = fc.FORMAL_ROOT / "figures"
VECTOR_DIR.mkdir(parents=True, exist_ok=True)

PALETTE: dict[str, str] = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_1": "#DDF3DE",
    "green_2": "#AADCA9",
    "green_3": "#4C9A4C",
    "red_1": "#F6CFCB",
    "red_2": "#E48883",
    "red_strong": "#B64342",
    "orange": "#D97724",
    "neutral": "#CFCECE",
    "teal": "#3E8E98",
    "violet": "#8E4B86",
    "gray": "#767676",
    "slate": "#4D4D4D",
    "black": "#242424",
    "gold": "#C99200",
    "grid": "#E3E7EB",
}

IEEE_DBL_W = 7.14


@dataclass(frozen=True)
class FigureStyle:
    font_size: float = 7.8
    axes_linewidth: float = 0.88
    font_family: tuple[str, ...] = ("Arial", "Helvetica", "Liberation Sans", "DejaVu Sans", "sans-serif")


def apply_publication_style(style: FigureStyle | None = None) -> None:
    s = style or FigureStyle()
    installed = {f.name for f in font_manager.fontManager.ttflist}
    fam = [f for f in s.font_family if f in installed or f == "sans-serif"]
    plt.rcParams.update({
        "font.family": fam,
        "font.size": s.font_size,
        "text.usetex": False,
        "axes.linewidth": s.axes_linewidth,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelsize": s.font_size,
        "axes.titlesize": s.font_size + 0.3,
        "axes.titleweight": "bold",
        "legend.frameon": False,
        "legend.fontsize": s.font_size - 0.5,
        "xtick.labelsize": s.font_size - 0.45,
        "ytick.labelsize": s.font_size - 0.45,
        "xtick.major.pad": 2.0,
        "ytick.major.pad": 2.0,
        "text.color": PALETTE["black"],
        "axes.edgecolor": PALETTE["black"],
        "axes.labelcolor": PALETTE["black"],
        "xtick.color": PALETTE["black"],
        "ytick.color": PALETTE["black"],
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def style_grid(ax: plt.Axes, axis: str = "y") -> None:
    ax.grid(True, axis=axis, color=PALETTE["grid"], linestyle="--", linewidth=0.55, alpha=0.85, zorder=0)
    ax.set_axisbelow(True)


def save_pub_figure(fig: plt.Figure, stem: str) -> None:
    png_p = fc.ARTIFACT_DIR / f"{stem}.png"
    pdf_p = VECTOR_DIR / f"{stem}.pdf"
    svg_p = VECTOR_DIR / f"{stem}.svg"
    fig.savefig(png_p, dpi=600, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(svg_p, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"  [figures4papers] Exported {png_p.name} (600 DPI) + vector PDF/SVG", flush=True)


# ==============================================================================
# Fig A0: End-to-End System Architecture & 16-Subband 4-Ring Frame Protocol
# ==============================================================================

def render_figA0(res: dict[str, Any]) -> None:
    import build_editable_figA0_architecture as be

    be.build_all_figA0(res, extra_png_paths=[fc.ARTIFACT_DIR / "figA0_system_architecture.png"])
    return


def _legacy_render_figA0_unused(res: dict[str, Any]) -> None:
    fig = plt.figure(figsize=(IEEE_DBL_W, 3.68))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 51.5)
    ax.set_aspect("equal")
    ax.axis("off")

    def _box(
        x: float, y: float, w: float, h: float, title: str, body: str = "",
        *, fc_col: str = "#F7FAFD", ec_col: str = PALETTE["blue_main"],
        lw: float = 0.95, ls: str = "-", title_col: str | None = None,
        title_fs: float = 6.35, body_fs: float = 5.45, r: float = 0.9,
        title_dy: float | None = None,
    ) -> None:
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0.18,rounding_size={r}",
            facecolor=fc_col, edgecolor=ec_col, linewidth=lw, linestyle=ls, zorder=2,
        )
        ax.add_patch(patch)
        t_col = title_col or ec_col
        if body:
            ty = y + h - (title_dy if title_dy is not None else 1.95)
            ax.text(x + w * 0.5, ty, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color=t_col, zorder=4)
            ax.text(x + w * 0.5, y + (ty - y) * 0.47, body, ha="center", va="center", fontsize=body_fs, color=PALETTE["black"], linespacing=1.24, zorder=4)
        else:
            ax.text(x + w * 0.5, y + h * 0.5, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color=t_col, linespacing=1.18, zorder=4)

    def _arr(x0: float, y0: float, x1: float, y1: float, *, col: str = PALETTE["black"], lw: float = 0.95, ls: str = "-", rad: float = 0.0) -> None:
        cs = f"arc3,rad={rad}" if abs(rad) > 1e-4 else "arc3,rad=0.0"
        ap = FancyArrowPatch(
            (x0, y0), (x1, y1),
            arrowstyle="-|>,head_length=3.2,head_width=1.95",
            connectionstyle=cs, color=col, linewidth=lw, linestyle=ls, zorder=5,
        )
        ax.add_patch(ap)

    radii = res.get("learned_probe_geometry", {}).get("radii_per_ring_mean", [0.41, 0.78, 1.11, 1.41])
    r_str = ", ".join(f"{r:.2f}" for r in radii)

    # Tier backgrounds
    _box(0.8, 31.6, 98.4, 19.1, "", fc_col="#F9FBFE", ec_col="#C6D5E8", lw=0.75, r=1.1)
    ax.text(2.0, 49.4, "(a) Transmitter: Multi-CBR Nested Swin Encoding & 16-Subband 4-Ring Pilot Frame Protocol", ha="left", va="center", fontsize=6.9, fontweight="bold", color=PALETTE["blue_main"], zorder=4)

    _box(0.8, 0.7, 98.4, 28.7, "", fc_col="#FAFCFA", ec_col="#C9DEC9", lw=0.75, r=1.1)
    ax.text(2.0, 28.15, "(b) Receiver: Zero-Residual Gated WL-DA Operator Frontend (Stage 1A) & Single-Model α-Controllable Refinement (Stage 1B)", ha="left", va="center", fontsize=6.85, fontweight="bold", color=PALETTE["blue_main"], zorder=4)

    # --- Top Tier (TX -> Frame Protocol -> Physical Channel) ---
    _box(
        2.0, 33.1, 18.0, 14.4,
        "Source & SwinJSCC\nEncoder $E_\\phi$",
        "RGB $\\mathbf{x}\\in[0,1]^{3\\times H\\times W}$\nModNet($\\gamma_{\\mathrm{nom}}, k$)\n$\\to \\mathbf{z}_{\\mathrm{clean}}\\in\\mathbb{R}^{320\\times H_s\\times W_s}$\nFixed Support $\\mathcal{I}_k$ ($k\\in\\{32,64,96\\}$)",
        fc_col="#EDF4FC", ec_col=PALETTE["blue_main"], title_dy=2.7, body_fs=5.2,
    )
    _arr(20.3, 40.3, 22.9, 40.3, col=PALETTE["blue_main"])

    _box(
        23.2, 33.1, 21.6, 14.4,
        "Bijective 16-SB Framer\n& 10-Bit Frame AGC",
        "Cyclic Subband Interleave:\n$b = (r_{\\mathrm{tok}} + \\mathrm{iq})\\ \\mathrm{mod}\\ 16$\nTail Puncturing ($R$ slots/SB)\n10-Bit $\\log_2$ AGC $\\hat{a}_f$\n(or [32,10,12] eBCH In-Band)",
        fc_col="#EDF7F8", ec_col=PALETTE["teal"], title_dy=2.7, body_fs=5.25,
    )
    _arr(45.1, 40.3, 47.7, 40.3, col=PALETTE["teal"])

    # Frame Structure + 4-Ring Constellation Visual Block
    _box(48.0, 33.1, 27.4, 14.4, "", fc_col="#FFFFFF", ec_col=PALETTE["blue_secondary"], lw=0.95)
    ax.text(61.7, 46.15, "4,096-Sym Frame $\\mathbf{X}_f$ ($\\mathbb{E}[|X|^2]=1$)", ha="center", va="center", fontsize=6.25, fontweight="bold", color=PALETTE["blue_main"], zorder=4)

    # Mini 8x10 frame grid on left of block (comfortably above bottom border!)
    gx0, gy0, gw, gh = 48.9, 36.7, 12.4, 7.7
    n_rows, n_cols = 8, 10
    cw, ch_cell = gw / n_cols, gh / n_rows
    ring_c = [PALETTE["teal"], PALETTE["blue_secondary"], PALETTE["gold"], PALETTE["blue_main"]]
    for r_i in range(n_rows):
        for c_i in range(n_cols):
            if c_i < 2:
                fcol = ring_c[(r_i + c_i) % 4]
            elif c_i == 2:
                fcol = "#F7DFA0"
            else:
                fcol = "#DCE9F7" if (r_i + c_i) % 2 == 0 else "#C5DBF2"
            ax.add_patch(Rectangle((gx0 + c_i * cw, gy0 + r_i * ch_cell), cw * 0.90, ch_cell * 0.86, facecolor=fcol, edgecolor="white", linewidth=0.25, zorder=3))
    ax.text(gx0 + 1.0 * cw, 35.15, "4-Ring\n(1.56%)", ha="center", va="center", fontsize=4.65, fontweight="bold", color=PALETTE["blue_main"])
    ax.text(gx0 + 6.3 * cw, 35.15, "Interleaved Payload\n(16×252 Syms)", ha="center", va="center", fontsize=4.65, color=PALETTE["slate"])

    # Mini concentric 4-ring polar target on right of block
    cx_p, cy_p, rad_max = 68.75, 40.6, 3.55
    for idx_r, rv in enumerate([0.32, 0.56, 0.79, 1.0]):
        circ = Circle((cx_p, cy_p), rad_max * rv, fill=False, edgecolor=ring_c[idx_r], linestyle="--", linewidth=0.72, zorder=3)
        ax.add_patch(circ)
        ang = 0.4 + idx_r * 1.45
        ax.scatter([cx_p + rad_max * rv * np.cos(ang)], [cy_p + rad_max * rv * np.sin(ang)], s=10.5, color=ring_c[idx_r], edgecolors=PALETTE["black"], linewidths=0.3, zorder=5)
    ax.text(cx_p, 35.1, f"$r$=[{r_str}]", ha="center", va="center", fontsize=4.45, fontweight="bold", color=PALETTE["black"])

    _arr(75.7, 40.3, 78.2, 40.3, col=PALETTE["red_strong"])

    # Held-Out RF / Wireless Channel Box
    _box(
        78.5, 33.1, 19.5, 14.4,
        "Symbol-Level Baseband\nRF / Wireless Link",
        "• C1: Clean AWGN\n• C2: Rapp SSPA + AM/PM\n• C3: Middleton-A Impulses\n• C4: Widely-Linear I/Q + SB Φ\n• C5: 4-Tap Fading + Stale CQI",
        fc_col="#FDF2F1", ec_col=PALETTE["red_strong"], title_dy=2.7, body_fs=5.25,
    )

    # Vertical Turn Arrow from Channel (Top-Right) down left margin (x=1.35) into Closed-Form Anchors (zero header collision!)
    ax.plot([88.25, 88.25, 1.35, 1.35], [32.9, 30.45, 30.45, 20.0], color=PALETTE["red_strong"], linewidth=0.95, linestyle="-", zorder=4)
    _arr(1.35, 20.0, 2.05, 20.0, col=PALETTE["red_strong"])
    ax.text(50.0, 30.45, "Received Frame $\\mathbf{Y}_f = [\\mathbf{Y}^{(p)}\\ (16\\times R\\ \\mathrm{Probes}),\\ \\mathbf{Y}^{(d)}\\ (16\\times N_d\\ \\mathrm{Payload})]$", ha="center", va="center", fontsize=5.45, fontweight="bold", color=PALETTE["red_strong"], bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.95), zorder=5)

    # --- Bottom Tier (RX Stage-1A & Stage-1B) ---
    # 1. Dual Closed-Form Anchor Box (Top-Left of RX)
    _box(
        2.3, 14.8, 19.0, 10.6,
        "Closed-Form Anchors",
        "1) Unclipped Subband-LMMSE\n    $\\hat{\\mathbf{S}}_{\\mathrm{LMMSE}},\\ \\nu_b,\\ \\hat{\\gamma}_{\\mathrm{lin}}$\n2) $O(N)$ 2×2 WL-Gram + $c_{2,b}$\n    Circularity $\\Delta\\hat{\\mathbf{S}}_{\\mathrm{WL}},\\ \\bar{\\eta}_{\\mathrm{DA}}$",
        fc_col="#EDF7F8", ec_col=PALETTE["teal"], title_dy=1.85, body_fs=5.15,
    )

    # 2. Wideband 4-Ring Operator Transformer (Bottom-Left of RX)
    _box(
        2.3, 3.1, 19.0, 10.3,
        "Wideband Operator\nTransformer (3-L, 192d)",
        "$16R$ Probe + $\\bar{\\eta}_{\\mathrm{DA}}$ Tokens\n$\\to$ 8-Query Pool $\\mathbf{C}_{\\mathrm{op}}, \\mathbf{c}_{\\mathrm{glob}}$\n$\\to$ Blind $\\hat{\\gamma}_{\\mathrm{est}}$ & Frame Gate $g_f$",
        fc_col="#EDF4FC", ec_col=PALETTE["blue_main"], title_dy=2.35, body_fs=5.15,
    )
    _arr(11.8, 14.6, 11.8, 13.6, col=PALETTE["teal"])
    _arr(21.6, 20.1, 24.3, 20.1, col=PALETTE["teal"])
    _arr(21.6, 8.2, 24.3, 16.0, col=PALETTE["blue_main"], rad=-0.12)

    # 3. Zero-Init Gated Symbol Residual Equalizer
    _box(
        24.6, 14.2, 21.8, 11.2,
        "Zero-Residual Gated\nSymbol Equalizer $f_\\theta$",
        "21-d Basis (Odd Radial, $\\hat{\\mathbf{S}}_{\\mathrm{LS}}^*$,\n$\\Delta\\hat{\\mathbf{S}}_{\\mathrm{WL}}$) + Subband Context $\\mathbf{c}_b$\n$\\hat{\\mathbf{S}} = \\hat{\\mathbf{S}}_{\\mathrm{LMMSE}} + g_f g_{\\mathrm{sym}}\\Delta\\mathbf{S}_\\theta$\n(Step-0 Init: $\\Delta\\mathbf{S}_\\theta \\equiv \\mathbf{0}$ Exact!)",
        fc_col="#EDF4FC", ec_col=PALETTE["blue_main"], title_dy=2.35, body_fs=5.1,
    )

    # 4. Stop-Gradient Error-Magnitude Readouts (Dashed Box below Equalizer!)
    _box(
        24.6, 3.3, 21.8, 9.3,
        "Stop-Gradient sg[·] Readouts",
        "$h_{\\mathrm{ch}}(\\mathrm{sg}[\\mathbf{c}_{\\mathrm{glob}}]) \\to \\hat{\\sigma}_{\\mathrm{ch}}$\n$h_{\\mathrm{sym}}(\\mathrm{sg}[\\mathbf{u},\\Delta\\mathbf{S}]) \\to \\hat{\\sigma}_{\\mathrm{sym}}$\n$\\nabla_{\\phi,\\theta}\\mathcal{L}_{\\mathrm{unc}} \\equiv \\mathbf{0}$ (Pure MSE!)",
        fc_col="#FFF9EC", ec_col=PALETTE["orange"], lw=1.0, ls="--", title_fs=5.95, title_dy=1.75, body_fs=5.1,
    )
    _arr(35.5, 14.0, 35.5, 12.8, col=PALETTE["orange"], ls="--")

    _arr(46.7, 19.8, 50.0, 19.8, col=PALETTE["blue_main"])
    _arr(46.7, 7.9, 50.0, 17.2, col=PALETTE["orange"], ls="--", rad=-0.08)

    # 5. Latent Unpack + Stage-1B Operator-Guided 320-ch Refiner
    _box(
        50.3, 14.2, 23.6, 11.2,
        "320-ch Latent Unpack &\nControllable Refiner $v_\\psi$",
        "Unpack $\\mathbf{z}_0, \\Sigma, \\mathbf{M}_k$ ($320\\times H_s\\times W_s$)\n• 1-Pass DirectRefiner (Primary)\n• or 2-Step Velocity Flow\n   Cross-Attn $\\mathrm{Proj}(\\mathbf{C}_{\\mathrm{op}}) + \\mathbf{c}_{\\mathrm{cond}}$",
        fc_col="#F3EFF8", ec_col=PALETTE["violet"], title_dy=2.35, body_fs=5.1,
    )

    # Clean corridor routing for Operator Context C_op (along y=1.55 -> up gap x=48.45 -> into Refiner left edge!)
    ax.plot([21.5, 23.0, 23.0, 48.45, 48.45], [5.4, 5.4, 1.55, 1.55, 15.2], color=PALETTE["violet"], linewidth=0.9, linestyle="-.", zorder=3)
    _arr(48.45, 15.2, 50.1, 15.2, col=PALETTE["violet"])
    ax.text(35.7, 1.62, "Operator Context $\\mathbf{C}_{\\mathrm{op}}$ & Blind $\\hat{\\gamma}_{\\mathrm{est}}$", ha="center", va="center", fontsize=4.85, color=PALETTE["violet"], fontweight="bold", bbox=dict(boxstyle="round,pad=0.10", facecolor="#FAFCFA", edgecolor="none"), zorder=4)

    # 6. Continuous Alpha Switch & Rank-24 LoRA SwinJSCC Decoder
    _box(
        50.3, 3.3, 23.6, 9.3,
        "Single-Model D–P Control ($\\alpha\\in[0,1]$)",
        "$\\mathbf{z}_{\\mathrm{dec}}(\\alpha) = (1 - \\alpha)\\mathbf{z}_0 + \\alpha\\mathbf{z}_{\\mathrm{perc}}$\n$\\alpha = 0$: Exact Bypass to Ours-Det\n$\\alpha \\in (0,1]$: Smooth Fidelity–Perception",
        fc_col="#EEF8EE", ec_col=PALETTE["green_3"], title_fs=5.9, title_dy=1.75, body_fs=5.1,
    )
    _arr(62.1, 14.0, 62.1, 12.8, col=PALETTE["violet"])
    _arr(74.2, 7.9, 76.7, 11.8, col=PALETTE["green_3"], rad=0.08)
    _arr(74.2, 19.8, 76.7, 16.2, col=PALETTE["blue_secondary"], rad=-0.08)

    _box(
        77.0, 5.4, 21.0, 17.6,
        "SwinJSCC Decoder $D_\\psi$\n+ $\\alpha$-Scaled Rank-24 LoRA",
        "Linear Projections:\n$\\mathbf{W}_{\\mathrm{dec}}(\\alpha) = \\mathbf{W}_0 + \\alpha\\,\\mathbf{B}\\mathbf{A}$\nModNet($\\hat{\\gamma}_{\\mathrm{est}}$)\n\nOutput Reconstruction:\n$\\hat{\\mathbf{x}}(\\alpha) \\in [0,1]^{3\\times H\\times W}$",
        fc_col="#EDF4FC", ec_col=PALETTE["blue_main"], title_dy=2.7, body_fs=5.25,
    )

    save_pub_figure(fig, "figA0_system_architecture")


# ==============================================================================
# Fig A1: Main Curves (AWGN, 3GPP Rapp IBO, Middleton-A) + 5-Channel LPIPS & Top-1%
# ==============================================================================

def render_figA1(res: dict[str, Any]) -> None:
    fig = plt.figure(figsize=(IEEE_DBL_W, 5.65))
    outer = GridSpec(3, 1, figure=fig, height_ratios=[0.20, 0.98, 1.08], hspace=0.52)

    ax_leg = fig.add_subplot(outer[0])
    ax_leg.axis("off")

    series_cfg = [
        ("Ours_Full_Swin_OMA_Flow", "Ours: Swin-OMA-Flow (α=1, 2-Step Flow)", PALETTE["blue_main"], "o", "-", 1.90, ""),
        ("Ours_A2_OMA_4Ring_Det", "Ours: Swin-OMA-Det (α=0, Distortion)", PALETTE["blue_secondary"], "p", "--", 1.65, "//"),
        ("Hua_ICL_Perceptual_Flow", "Hua-ICL + Flow/LoRA (Matched Percep.)", PALETTE["orange"], "P", "-.", 1.45, "--"),
        ("Hua_ICL_Gauss_Swin", "Hua-ICL Adaptation (Gaussian Pilots)", PALETTE["red_strong"], "s", "-", 1.38, "\\\\"),
        ("Meta_SwinJSCC_SubbandLMMSE", "Meta-SwinJSCC + Subband-LMMSE", PALETTE["teal"], "^", "--", 1.30, ".."),
        ("Official_SwinJSCC_Std", "Official SwinJSCC (Fixed-Support, 0% Pilot)", PALETTE["violet"], "D", "-.", 1.22, "++"),
        ("BPG_5GNR_PilotLMMSE", "BPG 0.9.8 + 5G NR LDPC", PALETTE["slate"], "v", ":", 1.22, "xx"),
    ]
    handles = [
        Line2D([0], [0], color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=4.2, label=lbl)
        for _, lbl, col, mk, ls, lw, _ in series_cfg
    ]
    ax_leg.legend(handles=handles, loc="center", ncol=3, columnspacing=0.75, handlelength=1.85, handletextpad=0.35, fontsize=6.55)

    gs_top = outer[1].subgridspec(1, 3, wspace=0.37)

    # (a) Clean AWGN
    ax1 = fig.add_subplot(gs_top[0, 0])
    snrs_a1 = [1, 4, 7, 10, 13, 18]
    for key, _, col, mk, ls, lw, _ in series_cfg:
        ys = [res["exp_a1_clean_awgn"]["kodak24"][str(s)][key]["psnr"] for s in snrs_a1]
        ax1.plot(snrs_a1, ys, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=3.7, zorder=5 if "Ours" in key else 3)
    style_grid(ax1, "both")
    ax1.set_xticks(snrs_a1)
    ax1.set_xlabel("Clean AWGN SNR (dB)")
    ax1.set_ylabel("Kodak24 PSNR (dB ↑)")
    ax1.set_title("(a) Clean AWGN (Kodak24)")

    # (b) 3GPP Rapp SSPA IBO Sweep
    ax2 = fig.add_subplot(gs_top[0, 1])
    ibos = [0, 1, 2, 4, 6]
    for key, _, col, mk, ls, lw, _ in series_cfg:
        ys = [res["exp_a2_3gpp_rapp_ibo_sweep"]["kodak24"][f"IBO_{b}dB"][key]["psnr"] for b in ibos]
        ax2.plot(ibos, ys, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=3.8, zorder=5 if "Ours" in key else 3)
    style_grid(ax2, "both")
    ax2.set_xticks(ibos)
    ax2.set_xlabel("PA Input Back-Off IBO (dB)")
    ax2.set_ylabel("Kodak24 PSNR (dB ↑)")
    ax2.set_title("(b) 3GPP Rapp SSPA (12 dB)")

    # (c) Middleton Class-A Sweep
    ax3 = fig.add_subplot(gs_top[0, 2])
    mid_snrs = [4, 8, 12]
    for key, _, col, mk, ls, lw, _ in series_cfg:
        ys = [res["exp_a3_middleton_classA_sweep"]["kodak24"][f"SNR_{s}dB"][key]["psnr"] for s in mid_snrs]
        ax3.plot(mid_snrs, ys, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=4.0, zorder=5 if "Ours" in key else 3)
    style_grid(ax3, "both")
    ax3.set_xticks(mid_snrs)
    ax3.set_xlabel("Middleton Class-A SNR (dB)")
    ax3.set_ylabel("Kodak24 PSNR (dB ↑)")
    ax3.set_title("(c) Middleton Class-A Noise")

    # (d)-(e) Bottom 5-Impairment Bar Panels
    gs_bot = outer[2].subgridspec(1, 2, wspace=0.34)
    ax4 = fig.add_subplot(gs_bot[0, 0])
    ax5 = fig.add_subplot(gs_bot[0, 1])

    conds = [
        ("C1_Clean_AWGN_10dB", "Clean\nAWGN"),
        ("C2_3GPP_Rapp_SSPA_IBO1dB", "Rapp\n1dB"),
        ("C3_Middleton_ClassA_8dB", "Mid-A\n8dB"),
        ("C4_RF_IQImb_PhaseNoise_10dB", "RF I/Q\n+SB Φ"),
        ("C5_3GPP_Multipath_Mismatch_13to4dB", "Fading\nCQI"),
    ]
    x_pos = np.arange(len(conds))
    n_m = len(series_cfg)
    bw = 0.115
    for idx_m, (key, _, col, _, _, _, hatch) in enumerate(series_cfg):
        off = (idx_m - (n_m - 1) / 2.0) * bw
        lp_vals = [res["exp_a4_canonical_5impairment_suite"]["kodak24"][c][key]["lpips"] for c, _ in conds]
        t1_vals = [res["exp_a4_canonical_5impairment_suite"]["imagenet_ext200"][c][key]["top1"] for c, _ in conds]
        ax4.bar(x_pos + off, lp_vals, width=bw * 0.90, color=col, edgecolor=PALETTE["black"], linewidth=0.38, hatch=hatch, zorder=3)
        ax5.bar(x_pos + off, t1_vals, width=bw * 0.90, color=col, edgecolor=PALETTE["black"], linewidth=0.38, hatch=hatch, zorder=3)

    style_grid(ax4, "y")
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels([lbl for _, lbl in conds])
    ax4.set_ylabel("Kodak24 LPIPS-Alex (↓)")
    ax4.set_title("(d) Kodak24 Perceptual LPIPS (↓)")

    style_grid(ax5, "y")
    ax5.set_xticks(x_pos)
    ax5.set_xticklabels([lbl for _, lbl in conds])
    ax5.set_ylabel("ImageNet-Ext200 Top-1 Acc. (% ↑)")
    ax5.set_ylim(0, 90)
    ax5.set_title("(e) ImageNet-Ext200 Top-1 Acc. (% ↑)")

    save_pub_figure(fig, "figA1_main_comparison")


# ==============================================================================
# Fig A2: Dedicated Paired PSNR CIs (dB), 6-Model Mechanism Ablation & 4-Ring Geometry
# ==============================================================================

def render_figA2(res: dict[str, Any]) -> None:
    fig = plt.figure(figsize=(IEEE_DBL_W, 3.30))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.12, 1.24, 0.90], wspace=0.42)

    all_tags = [
        ("C1_Clean_AWGN_10dB", "Clean AWGN"),
        ("C2_3GPP_Rapp_SSPA_IBO1dB", "3GPP Rapp (1dB)"),
        ("C3_Middleton_ClassA_8dB", "Middleton-A (8dB)"),
        ("C4_RF_IQImb_PhaseNoise_10dB", "RF I/Q + SB Φ"),
        ("C5_3GPP_Multipath_Mismatch_13to4dB", "Fading + CQI"),
    ]
    y_base = np.arange(len(all_tags))[::-1]
    ci_k = res["exp_a4_canonical_5impairment_suite"]["kodak24_paired_bootstrap_ci95"]

    # (a) Dedicated Same-Unit Paired Bootstrap 95% PSNR CIs (dB) across ALL 5 Canonical Channels!
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.axvline(0.0, color=PALETTE["gray"], linestyle="--", linewidth=0.85, zorder=1)
    for off, pkey, lbl, col, mk in [
        (+0.16, "OursDet_minus_HuaGauss", "Ours-Det − Hua-ICL (Gauss)", PALETTE["blue_main"], "o"),
        (-0.16, "OursDet4Ring_minus_OursDet1RingZC", "Ours 4-Ring − 1-Ring ZC", PALETTE["teal"], "s"),
    ]:
        means = [ci_k[c][pkey]["psnr"]["mean"] for c, _ in all_tags]
        lows = [ci_k[c][pkey]["psnr"]["ci95_low"] for c, _ in all_tags]
        highs = [ci_k[c][pkey]["psnr"]["ci95_high"] for c, _ in all_tags]
        ax1.errorbar(
            means, y_base + off,
            xerr=[np.maximum(0.0, np.array(means) - np.array(lows)), np.maximum(0.0, np.array(highs) - np.array(means))],
            fmt=mk, color=col, ecolor=col, elinewidth=1.25, capsize=2.5, markersize=4.0, label=lbl, zorder=4,
        )
    style_grid(ax1, "x")
    ax1.set_yticks(y_base)
    ax1.set_yticklabels([lbl for _, lbl in all_tags])
    ax1.set_ylim(-0.60, 5.55)
    ax1.set_xlabel("Paired Kodak24 ΔPSNR (dB, 95% CI)")
    ax1.set_title("(a) Paired PSNR Gain (95% CI)", fontsize=7.7)
    ax1.legend(loc="upper left", fontsize=5.55, labelspacing=0.20, frameon=True, facecolor="white", edgecolor="none", framealpha=0.94)

    # (b) Controlled 6-Variant Mechanism Ablation on Kodak24 LPIPS across Impaired Channels
    imp_tags = all_tags[1:]
    ax2 = fig.add_subplot(gs[0, 1])
    ab_variants = [
        ("Hua_ICL_Gauss_Swin", "Hua-ICL (Gauss, Dist.)", PALETTE["red_strong"], "\\\\"),
        ("Ours_A1_OMA_1RingZC_Det", "Ours-A1 (1-Ring ZC, Dist.)", PALETTE["teal"], ".."),
        ("Ours_A2_OMA_4Ring_Det", "Ours-A2 (4-Ring, Dist. α=0)", PALETTE["blue_secondary"], "//"),
        ("Hua_ICL_Perceptual_Flow", "Hua-ICL + 2-Step Flow/LoRA", PALETTE["orange"], "--"),
        ("Ours_A3_OMA_DirectRefiner", "Ours + Direct Refiner/LoRA", PALETTE["green_3"], ""),
        ("Ours_Full_Swin_OMA_Flow", "Ours-Full (4-Ring + 2-Step Flow)", PALETTE["blue_main"], ""),
    ]
    x_ab = np.arange(len(imp_tags))
    bw = 0.132
    for idx_v, (vkey, vlbl, vcol, vhatch) in enumerate(ab_variants):
        off = (idx_v - 2.5) * bw
        vals = [res["exp_a4_canonical_5impairment_suite"]["kodak24"][c][vkey]["lpips"] for c, _ in imp_tags]
        ax2.bar(x_ab + off, vals, width=bw * 0.90, color=vcol, edgecolor=PALETTE["black"], linewidth=0.38, hatch=vhatch, label=vlbl, zorder=3)
    style_grid(ax2, "y")
    ax2.set_xticks(x_ab)
    ax2.set_xticklabels(["Rapp\n1dB", "Mid-A\n8dB", "I/Q+\nSB Φ", "Fading\nCQI"])
    ax2.set_ylim(0.0, 0.60)
    ax2.set_ylabel("Kodak24 LPIPS-Alex (↓)")
    ax2.set_title("(b) Matched Frontend & Flow Ablation", fontsize=7.7)
    ax2.legend(loc="upper left", fontsize=5.2, ncol=1, labelspacing=0.16)

    # (c) Learned 64-Symbol 4-Ring Neural Probe Geometry
    ax3 = fig.add_subplot(gs[0, 2])
    probes = np.array(res["learned_probe_geometry"]["probes_iq_64"])
    radii = res["learned_probe_geometry"]["radii_per_ring_mean"]
    theta = np.linspace(0, 2 * np.pi, 200)
    for r_val in radii:
        ax3.plot(r_val * np.cos(theta), r_val * np.sin(theta), color=PALETTE["neutral"], linestyle="--", linewidth=0.68, zorder=1)
    ax3.plot(np.cos(theta), np.sin(theta), color=PALETTE["red_strong"], linestyle=":", linewidth=0.85, label="Unit ZC", zorder=2)
    ring_cols = [PALETTE["teal"], PALETTE["blue_secondary"], PALETTE["gold"], PALETTE["blue_main"]]
    for r_i in range(4):
        pts_r = probes[r_i::4]
        ax3.scatter(pts_r[:, 0], pts_r[:, 1], s=19, color=ring_cols[r_i], edgecolors=PALETTE["black"], linewidths=0.36, zorder=4, label=f"R{r_i+1}:{radii[r_i]:.2f}")
    ax3.set_aspect("equal", adjustable="box")
    lim = max(1.85, float(np.abs(probes).max()) + 0.35)
    ax3.set_xlim(-lim, lim)
    ax3.set_ylim(-lim, lim * 1.56)
    ax3.set_xlabel("In-Phase (I)")
    ax3.set_ylabel("Quadrature (Q)")
    ax3.set_title("(c) 4-Ring Probes (E=1.00)", fontsize=7.7)
    ax3.legend(loc="upper center", ncol=2, fontsize=5.05, columnspacing=0.32, handletextpad=0.14)
    style_grid(ax3, "both")

    save_pub_figure(fig, "figA2_ci_and_probe_ablation")


# ==============================================================================
# Fig A3: Blind Impulse Trace + 3D Held-Out Linear Discriminant + LD3-LD4 Slice
# ==============================================================================

def render_figA3(res: dict[str, Any]) -> None:
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    fig = plt.figure(figsize=(IEEE_DBL_W, 2.72))
    gs = GridSpec(1, 4, figure=fig, width_ratios=[1.06, 1.16, 0.13, 0.94], wspace=0.28)

    op_data = res["exp_a9_operator_pca_and_impulse"]
    imp = op_data["impulse_localization"]

    # (a) Symbol-level Middleton-A impulse tracking
    ax1 = fig.add_subplot(gs[0, 0])
    gt_tr = np.array(imp["trace_160_gt_noise_amp"])
    pr_tr = np.array(imp["trace_160_pred_sigma_sym"])
    xs = np.arange(len(gt_tr))
    gt_norm = gt_tr / max(float(gt_tr.max()), 1e-6)
    pr_norm = pr_tr / max(float(pr_tr.max()), 1e-6)
    ax1.fill_between(xs, 0.0, gt_norm, color=PALETTE["green_2"], alpha=0.65, label="True Middleton-A Noise Amp.")
    ax1.plot(xs, gt_norm, color=PALETTE["green_3"], linewidth=0.92)
    ax1.plot(xs, pr_norm, color=PALETTE["red_strong"], linewidth=1.15, label="Predicted Error Mag. $\\hat{\\sigma}_{\\mathrm{sym}}$")
    style_grid(ax1, "both")
    ax1.set_xlim(0, len(gt_tr) - 1)
    ax1.set_ylim(0.0, 1.25)
    ax1.set_xlabel("Payload Symbol Index (160-Sym)")
    ax1.set_ylabel("Normalized Magnitude")
    r_raw = imp["pearson_r_trace_160_raw"]
    r_win = imp["pearson_r_trace_160_clipped"]
    r_all = imp["pearson_r_all_4032_syms_clipped"]
    ax1.set_title(f"(a) Impulse Trace (r={r_raw:.2f}/{r_win:.2f}/{r_all:.2f})", fontsize=7.2)
    ax1.legend(loc="upper right", fontsize=5.45)

    fam_styles = [
        ("Clean AWGN", "Clean AWGN", PALETTE["blue_main"], "o"),
        ("3GPP Rapp SSPA (IBO=1dB)", "Rapp (1dB)", PALETTE["red_strong"], "s"),
        ("Middleton Class-A (A=0.1)", "Middleton-A", PALETTE["gold"], "^"),
        ("RF I/Q Imb. + Phase Noise", "RF I/Q + SB Φ", PALETTE["violet"], "D"),
        ("3GPP 16-SB Multipath", "16-SB Fading", PALETTE["teal"], "P"),
    ]
    lda_dict = op_data["lda_4d_points_heldout"]
    ld_ratio = op_data["lda_discriminant_power_ratio"]
    acc_full = op_data["linear_probe_5class_acc_pct"]
    acc_3d = op_data["lda_3d_nearest_centroid_acc_pct"]

    # (b) 3D Held-Out Regularized Fisher LDA (LD1, LD2, LD3) with floor drop-shadows
    ax2 = fig.add_subplot(gs[0, 1], projection="3d")
    z_floor = -4.6
    for fname, slbl, fcol, fmk in fam_styles:
        pts = np.array(lda_dict[fname])
        ax2.scatter(
            pts[:, 0], pts[:, 1], pts[:, 2],
            s=14.5, color=fcol, marker=fmk, alpha=0.88,
            edgecolors=PALETTE["black"], linewidths=0.25, label=slbl, depthshade=True,
        )
        ax2.scatter(pts[:, 0], pts[:, 1], np.full(len(pts), z_floor), s=4.5, color=fcol, alpha=0.15, linewidths=0)
    ax2.set_xlim(-5.6, 8.8)
    ax2.set_ylim(-5.2, 8.2)
    ax2.set_zlim(z_floor, 5.4)
    ax2.set_xticks([-4, 0, 4, 8])
    ax2.set_yticks([-4, 0, 4, 8])
    ax2.set_zticks([-4, -2, 0, 2, 4])
    ax2.view_init(elev=22, azim=-58)
    ax2.set_box_aspect((1.0, 1.0, 0.84), zoom=0.88)
    ax2.xaxis.pane.set_facecolor((0.97, 0.98, 0.99, 0.75))
    ax2.yaxis.pane.set_facecolor((0.95, 0.96, 0.98, 0.75))
    ax2.zaxis.pane.set_facecolor((0.93, 0.95, 0.97, 0.85))
    ax2.xaxis._axinfo["grid"]["linewidth"] = 0.4
    ax2.yaxis._axinfo["grid"]["linewidth"] = 0.4
    ax2.zaxis._axinfo["grid"]["linewidth"] = 0.4
    ax2.set_xlabel(f"LD1 ({ld_ratio[0]*100:.0f}%)", fontsize=6.2, labelpad=-6)
    ax2.set_ylabel(f"LD2 ({ld_ratio[1]*100:.0f}%)", fontsize=6.2, labelpad=-6)
    ax2.set_zlabel(f"LD3 ({ld_ratio[2]*100:.0f}%)", fontsize=6.2, labelpad=-7)
    ax2.tick_params(labelsize=5.3, pad=-2)
    ax2.set_title(f"(b) 3D Held-Out LDA ({acc_3d:.2f}% / {acc_full:.2f}%)", fontsize=7.2, y=1.02)

    # (c) Orthogonal LD3-LD4 plane separating RF I/Q, Clean AWGN, and Middleton-A cleanly on flat paper
    ax3 = fig.add_subplot(gs[0, 3])
    for fname, slbl, fcol, fmk in fam_styles:
        pts = np.array(lda_dict[fname])
        is_bg = fname in ("3GPP Rapp SSPA (IBO=1dB)", "3GPP 16-SB Multipath")
        ax3.scatter(
            pts[:, 2], pts[:, 3],
            s=11 if is_bg else 18,
            color=fcol, marker=fmk,
            alpha=0.22 if is_bg else 0.88,
            edgecolors="none" if is_bg else PALETTE["black"],
            linewidths=0.30, label=slbl, zorder=2 if is_bg else 4,
        )
    ax3.set_xlabel(f"Held-Out LD3 ({ld_ratio[2]*100:.1f}%, I/Q Axis)")
    ax3.set_ylabel(f"Held-Out LD4 ({ld_ratio[3]*100:.1f}%, Tail Axis)")
    ax3.set_title("(c) Orthogonal LD3–LD4 Slice", fontsize=7.2)
    ax3.legend(loc="lower right", ncol=1, fontsize=5.1, labelspacing=0.18, handletextpad=0.2, frameon=True, facecolor="white", edgecolor="none", framealpha=0.92)
    style_grid(ax3, "both")

    save_pub_figure(fig, "figA3_uncertainty_and_operator_pca")


# ==============================================================================
# Fig A4: Full-Res 768x512 Kodak24 Visual Plate (Unified 24x1008 Causal BPG Path!)
# ==============================================================================

@torch.no_grad()
def render_figA4() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    _, k_u8, k_t = fc.load_kodak24_fullres()
    lpips_fn = fc.build_offline_lpips_loss(device)
    nr_eng = fc.Authentic5GNRLDPCEngine()
    k_lad = nr_eng.get_bpg_ladders(k_u8, "kodak24")

    def _badge(rec_1chw: torch.Tensor, gt_1chw: torch.Tensor) -> str:
        ps = float(fc.batch_psnr(rec_1chw, gt_1chw).item())
        lp = float(lpips_fn(rec_1chw * 2.0 - 1.0, gt_1chw * 2.0 - 1.0).item())
        return f"{ps:.1f}dB | LP {lp:.3f}"

    def _to_hwc(t_1chw: torch.Tensor) -> np.ndarray:
        return t_1chw[0].detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy()

    swin_off = fc.build_official_swinjscc(pretrained=True, device=device).eval()

    hua_gauss = om.build_seeded_codec(20261234, "hua_icl_gauss", use_flow=False, device=device).eval()
    om.load_verified_ckpt(hua_gauss, rp.CKPT_DIR / "hua_icl_gauss_mcbr.pt", device)

    ours_full = om.build_seeded_codec(20261241, "oma", use_flow=True, flow_guidance="full", fixed_zc_probes=False, device=device).eval()
    om.load_verified_ckpt(ours_full, rp.CKPT_DIR / "ours_a2_4ring_det_mcbr.pt", device)
    om.load_verified_ckpt(ours_full, rp.CKPT_DIR / "ours_full_oma_flow_head.pt", device)

    rows_data = []
    for idx_k, cname, snr_v, ibo_v, rlabel, roi1, roi2 in [
        (7, "rapp_sspa", 12.0, 1.0, "3GPP Rapp SSPA\n(IBO=1dB, 12dB)", (270, 190, 96, 96), (485, 240, 96, 96)),
        (22, "middleton_a", 8.0, 2.0, "Middleton-A\n(A=0.1, 8dB)", (125, 160, 96, 96), (435, 165, 96, 96)),
    ]:
        gt = k_t[idx_k].to(device)
        seed_b = 9700 + int(snr_v * 10 + ibo_v + 32 + 4) + idx_k
        rng_b = np.random.default_rng(seed_b)
        gen_b = torch.Generator(device=device).manual_seed(seed_b)
        # Exact same 24 x 1008-symbol causal CSI-RS 5G NR LDPC evaluation function as Tables!
        rec_bpg, st_b = rp.transmit_single_bpg_5gnr_pilot(
            nr_eng, k_lad[idx_k], tuple(k_u8[idx_k].shape), device,
            base_frames=6, rate_k=32, n_probes_per_sb=4,
            condition_name=cname, snr_db=snr_v, ibo_db=ibo_v, margin_db=1.15,
            rng=rng_b, gen=gen_b,
        )
        rec_bpg = rec_bpg.to(device)
        out_b = st_b["outage"] > 0.5

        rec_off = rp.eval_official_swinjscc_mcbr(
            swin_off, gt, cname, rate_k=32, snr_db=snr_v, ibo_db=ibo_v, generator=torch.Generator(device=device).manual_seed(7201),
        )
        rec_hua = hua_gauss.forward_codec(
            gt, lambda f: om.apply_literature_named_channel(f, cname, snr_db=snr_v, ibo_db=ibo_v, generator=torch.Generator(device=device).manual_seed(7201))[0],
            rate_k=32, tx_nominal_snr_db=snr_v, flow_steps=0, alpha=0.0,
        )
        rec_det = ours_full.forward_codec(
            gt, lambda f: om.apply_literature_named_channel(f, cname, snr_db=snr_v, ibo_db=ibo_v, generator=torch.Generator(device=device).manual_seed(7201))[0],
            rate_k=32, tx_nominal_snr_db=snr_v, flow_steps=0, alpha=0.0,
        )
        rec_fl = ours_full.forward_codec(
            gt, lambda f: om.apply_literature_named_channel(f, cname, snr_db=snr_v, ibo_db=ibo_v, generator=torch.Generator(device=device).manual_seed(7201))[0],
            rate_k=32, tx_nominal_snr_db=snr_v, flow_steps=2, alpha=1.0,
        )

        rows_data.append({
            "row_label": rlabel,
            "roi1": roi1,
            "roi2": roi2,
            "columns": [
                {"title": f"GT ({gt.shape[-1]}×{gt.shape[-2]})", "badge": f"kodim{idx_k+1:02d}.png", "img_hwc": _to_hwc(gt)},
                {"title": "BPG + 5G LDPC", "badge": "CRC Outage" if out_b else _badge(rec_bpg, gt), "img_hwc": _to_hwc(rec_bpg)},
                {"title": "Official SwinJSCC", "badge": _badge(rec_off, gt), "img_hwc": _to_hwc(rec_off)},
                {"title": "Hua-ICL (Gauss)", "badge": _badge(rec_hua, gt), "img_hwc": _to_hwc(rec_hua)},
                {"title": "Ours (α=0, Det)", "badge": _badge(rec_det, gt), "img_hwc": _to_hwc(rec_det)},
                {"title": "Ours (α=1, Flow)", "badge": _badge(rec_fl, gt), "img_hwc": _to_hwc(rec_fl), "is_ours": True},
            ],
        })

    n_cols = len(rows_data[0]["columns"])
    fig = plt.figure(figsize=(IEEE_DBL_W, 4.90))
    outer = GridSpec(2, 1, figure=fig, hspace=0.28)
    for r_idx, row in enumerate(rows_data):
        sub = outer[r_idx].subgridspec(2, n_cols, height_ratios=[1.12, 0.88], hspace=0.06, wspace=0.08)
        roi1, roi2 = row["roi1"], row["roi2"]
        for c_idx, col_item in enumerate(row["columns"]):
            img = np.clip(col_item["img_hwc"], 0.0, 1.0)
            ax_top = fig.add_subplot(sub[0, c_idx])
            ax_top.imshow(img)
            ax_top.set_xticks([])
            ax_top.set_yticks([])
            for sp in ax_top.spines.values():
                sp.set_visible(True)
                sp.set_linewidth(1.1 if col_item.get("is_ours") else 0.5)
                sp.set_edgecolor(PALETTE["blue_main"] if col_item.get("is_ours") else PALETTE["gray"])
            for (rx, ry, rw, rh), rcol in [(roi1, PALETTE["red_strong"]), (roi2, PALETTE["gold"])]:
                ax_top.add_patch(Rectangle((rx, ry), rw, rh, fill=False, edgecolor=rcol, linewidth=0.95))
            title_color = PALETTE["blue_main"] if col_item.get("is_ours") else PALETTE["black"]
            ax_top.set_title(
                f"{col_item['title']}\n{col_item['badge']}",
                fontsize=6.25, fontweight="bold" if col_item.get("is_ours") else "normal",
                color=title_color, pad=2.5,
            )
            if c_idx == 0:
                ax_top.set_ylabel(row["row_label"], fontsize=6.9, fontweight="bold", labelpad=3)
            roi_gs = sub[1, c_idx].subgridspec(1, 2, wspace=0.05)
            for z_i, ((rx, ry, rw, rh), rcol) in enumerate([(roi1, PALETTE["red_strong"]), (roi2, PALETTE["gold"])]):
                ax_z = fig.add_subplot(roi_gs[0, z_i])
                ax_z.imshow(img[ry : ry + rh, rx : rx + rw], interpolation="nearest")
                ax_z.set_xticks([])
                ax_z.set_yticks([])
                for sp in ax_z.spines.values():
                    sp.set_visible(True)
                    sp.set_edgecolor(rcol)
                    sp.set_linewidth(1.15)

    save_pub_figure(fig, "figA4_visual_rgb_plate")


# ==============================================================================
# Fig A5: Single-Model Distortion-Perception Trajectory & Multi-CBR Operation
# ==============================================================================

def render_figA5(res: dict[str, Any]) -> None:
    fig = plt.figure(figsize=(IEEE_DBL_W, 3.55))
    outer = GridSpec(2, 1, figure=fig, height_ratios=[0.18, 1.0], hspace=0.35)

    mc_series = [
        ("Ours_Full_Swin_OMA_Flow", "Ours: Swin-OMA-Flow (α=1)", PALETTE["blue_main"], "o", "-", 1.85),
        ("Ours_A2_OMA_4Ring_Det", "Ours: Swin-OMA-Det (α=0)", PALETTE["blue_secondary"], "p", "--", 1.70),
        ("Hua_ICL_Perceptual_Flow", "Hua-ICL + Flow/LoRA", PALETTE["orange"], "P", "-.", 1.45),
        ("Hua_ICL_Gauss_Swin", "Hua-ICL (Gaussian)", PALETTE["red_strong"], "s", "-", 1.38),
        ("Meta_SwinJSCC_SubbandLMMSE", "Meta-Swin + Subband-LMMSE", PALETTE["teal"], "^", "--", 1.30),
        ("Official_SwinJSCC_Std", "Official SwinJSCC", PALETTE["violet"], "D", "-.", 1.22),
    ]
    ax_leg = fig.add_subplot(outer[0])
    ax_leg.axis("off")
    leg_h = [Line2D([0], [0], color=c, marker=m, linestyle=ls, linewidth=lw, markersize=4.1, label=lb) for _, lb, c, m, ls, lw in mc_series]
    ax_leg.legend(handles=leg_h, loc="center", ncol=3, columnspacing=0.82, handlelength=1.85, fontsize=6.65)

    gs = outer[1].subgridspec(1, 3, width_ratios=[1.08, 1.0, 1.0], wspace=0.40)

    # (a) Single-Model Distortion-Perception Trajectory on 3GPP Rapp SSPA (IBO=1 dB, Kodak24)
    ax1 = fig.add_subplot(gs[0, 0])
    c2_rdp = res["exp_a5_rdp_pareto_curve"]["C2_3GPP_Rapp_SSPA_IBO1dB"]["kodak24"]
    c2_base = res["exp_a4_canonical_5impairment_suite"]["kodak24"]["C2_3GPP_Rapp_SSPA_IBO1dB"]
    alphas = [0.0, 0.25, 0.50, 0.75, 1.0]
    lp_curve = [c2_rdp[f"alpha_{a:.2f}"]["lpips"] for a in alphas]
    ps_curve = [c2_rdp[f"alpha_{a:.2f}"]["psnr"] for a in alphas]
    ax1.plot(lp_curve, ps_curve, color=PALETTE["blue_main"], marker="o", linewidth=1.95, markersize=4.5, zorder=5)
    for a_v, lx, py, dy in [(0.0, lp_curve[0], ps_curve[0], 5), (0.25, lp_curve[1], ps_curve[1], 5), (0.5, lp_curve[2], ps_curve[2], 5), (1.0, lp_curve[4], ps_curve[4], -10)]:
        ax1.annotate(f"α={a_v:g}", (lx, py), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=5.7, fontweight="bold", color=PALETTE["blue_main"])

    for bkey, bcol, bmk in [
        ("Hua_ICL_Perceptual_Flow", PALETTE["orange"], "P"),
        ("Hua_ICL_Gauss_Swin", PALETTE["red_strong"], "s"),
        ("Meta_SwinJSCC_SubbandLMMSE", PALETTE["teal"], "^"),
    ]:
        ax1.scatter([c2_base[bkey]["lpips"]], [c2_base[bkey]["psnr"]], color=bcol, marker=bmk, s=40, edgecolors=PALETTE["black"], linewidths=0.5, zorder=4)

    off_ps = c2_base["Official_SwinJSCC_Std"]["psnr"]
    off_lp = c2_base["Official_SwinJSCC_Std"]["lpips"]
    all_lp = lp_curve + [c2_base[k]["lpips"] for k in ("Hua_ICL_Perceptual_Flow", "Hua_ICL_Gauss_Swin", "Meta_SwinJSCC_SubbandLMMSE")]
    all_ps = ps_curve + [c2_base[k]["psnr"] for k in ("Hua_ICL_Perceptual_Flow", "Hua_ICL_Gauss_Swin", "Meta_SwinJSCC_SubbandLMMSE")]
    x_hi = max(all_lp) + 0.025
    x_lo = max(0.08, min(all_lp) - 0.022)
    y_lo = min(all_ps) - 0.16
    y_hi = max(all_ps) + 0.16
    ax1.set_xlim(x_hi, x_lo)  # Reversed: rightward = smaller LPIPS = better perception!
    ax1.set_ylim(y_lo, y_hi)
    ax1.text(x_hi - 0.008, y_lo + 0.03, f"Official Swin: {off_ps:.1f}dB, LP {off_lp:.2f}", fontsize=5.35, color=PALETTE["violet"], fontstyle="italic")
    style_grid(ax1, "both")
    ax1.set_xlabel("Kodak24 LPIPS (Better →)")
    ax1.set_ylabel("Kodak24 PSNR (dB ↑)")
    ax1.set_title("(a) Single-Model D–P Trajectory", fontsize=7.6)

    # (b) Multi-CBR Operation: 3GPP Rapp SSPA (IBO=1 dB) PSNR across CBR in {1/48, 1/24, 1/16}
    ax2 = fig.add_subplot(gs[0, 1])
    cbr_keys = ["CBR_1_48", "CBR_1_24", "CBR_1_16"]
    cbr_lbls = ["1/48\n(k=32)", "1/24\n(k=64)", "1/16\n(k=96)"]
    xs_c = np.arange(3)
    mc_rapp = res["exp_a6_multi_cbr"]["C2_3GPP_Rapp_SSPA_IBO1dB"]["kodak24"]
    for mkey, _, mcol, mmk, mls, mlw in mc_series:
        ys = [mc_rapp[ck][mkey]["psnr"] for ck in cbr_keys]
        ax2.plot(xs_c, ys, color=mcol, marker=mmk, linestyle=mls, linewidth=mlw, markersize=3.9)
    style_grid(ax2, "both")
    ax2.set_xticks(xs_c)
    ax2.set_xticklabels(cbr_lbls)
    ax2.set_xlabel("Bandwidth Ratio (CBR)")
    ax2.set_ylabel("Kodak24 PSNR (dB ↑)")
    ax2.set_title("(b) Multi-CBR PSNR (Rapp)", fontsize=7.6)

    # (c) Multi-CBR Operation: Perceptual LPIPS across CBR in {1/48, 1/24, 1/16} on 3GPP Multipath+CQI
    ax3 = fig.add_subplot(gs[0, 2])
    mc_fade = res["exp_a6_multi_cbr"]["C5_3GPP_Multipath_Mismatch_13to4dB"]["kodak24"]
    for mkey, _, mcol, mmk, mls, mlw in mc_series:
        ys = [mc_fade[ck][mkey]["lpips"] for ck in cbr_keys]
        ax3.plot(xs_c, ys, color=mcol, marker=mmk, linestyle=mls, linewidth=mlw, markersize=3.9)
    style_grid(ax3, "both")
    ax3.set_xticks(xs_c)
    ax3.set_xticklabels(cbr_lbls)
    ax3.set_xlabel("Bandwidth Ratio (CBR)")
    ax3.set_ylabel("Kodak24 LPIPS-Alex (↓)")
    ax3.set_title("(c) Multi-CBR LPIPS (Fading)", fontsize=7.6)

    save_pub_figure(fig, "figA5_rdp_and_multicbr")


# ==============================================================================
# Fig A6: Probe Overhead Sweep, Flow NFE Sweep & Synchronized Latency Breakdown
# ==============================================================================

def render_figA6(res: dict[str, Any]) -> None:
    fig = plt.figure(figsize=(IEEE_DBL_W, 3.10))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.02, 0.96, 1.15], wspace=0.62)

    ax1 = fig.add_subplot(gs[0, 0])
    p_counts = [16, 32, 64, 128]
    p_x = np.arange(len(p_counts))
    p_dict = res["exp_a7_overhead_and_nfe_sweeps"]["probe_overhead_sweep"]
    imp_3 = ("C2_3GPP_Rapp_SSPA_IBO1dB", "C4_RF_IQImb_PhaseNoise_10dB", "C5_3GPP_Multipath_Mismatch_13to4dB")
    for mkey, mlbl, mcol, mmk, mls in [
        ("Ours_A2_OMA_4Ring_Det", "Ours-Det (α=0)", PALETTE["blue_secondary"], "p", "--"),
        ("Ours_Full_Swin_OMA_Flow", "Ours-Flow (α=1)", PALETTE["blue_main"], "o", "-"),
        ("Hua_ICL_Gauss_Swin", "Hua-ICL (Gauss)", PALETTE["red_strong"], "s", "-"),
    ]:
        ys = [float(np.mean([p_dict[c]["kodak24"][f"probes_{pc}"][mkey]["psnr"] for c in imp_3])) for pc in p_counts]
        ax1.plot(p_x, ys, color=mcol, marker=mmk, linestyle=mls, linewidth=1.65, markersize=4.0, label=mlbl)
    ax1.axvline(2, color=PALETTE["gold"], linestyle=":", linewidth=1.1, zorder=2)
    style_grid(ax1, "both")
    ax1.set_xticks(p_x)
    ax1.set_xticklabels(["16\n0.39%", "32\n0.78%", "64*\n1.56%", "128\n3.13%"])
    ax1.set_xlabel("Probes / Frame (Probe Tax)")
    ax1.set_ylabel("Mean Impaired PSNR (dB ↑)")
    ax1.set_title("(a) Probe Budget Trade-Off", fontsize=7.6)
    ax1.legend(loc="lower right", fontsize=5.7)

    ax2 = fig.add_subplot(gs[0, 1])
    nfes = [0, 1, 2, 4, 8]
    nx = np.arange(len(nfes))
    nfe_rapp = res["exp_a7_overhead_and_nfe_sweeps"]["flow_nfe_sweep"]["C2_3GPP_Rapp_SSPA_IBO1dB"]["kodak24"]
    nfe_fade = res["exp_a7_overhead_and_nfe_sweeps"]["flow_nfe_sweep"]["C5_3GPP_Multipath_Mismatch_13to4dB"]["kodak24"]
    lps_r = [nfe_rapp[f"NFE_{n}"]["lpips"] for n in nfes]
    lps_f = [nfe_fade[f"NFE_{n}"]["lpips"] for n in nfes]

    ax2.plot(nx, lps_r, color=PALETTE["blue_main"], marker="o", linewidth=1.8, markersize=4.1, label="3GPP Rapp (1dB)")
    ax2.plot(nx, lps_f, color=PALETTE["teal"], marker="^", linestyle="--", linewidth=1.6, markersize=4.0, label="3GPP Fading+CQI")
    ax2.axvline(2, color=PALETTE["gold"], linestyle=":", linewidth=1.1)
    style_grid(ax2, "both")
    ax2.set_xticks(nx)
    ax2.set_xticklabels([str(n) for n in nfes])
    ax2.set_xlabel("Latent Flow Steps (NFE)")
    ax2.set_ylabel("Kodak24 LPIPS-Alex (↓)")
    ax2.set_title("(b) Latent Flow NFE Sweep", fontsize=7.6)
    ax2.legend(loc="upper right", fontsize=5.7)

    ax3 = fig.add_subplot(gs[0, 2])
    lat = res["exp_a8_complexity_and_latency"]
    lat_items = [
        ("Official_SwinJSCC_Std", "Official Swin"),
        ("Hua_ICL_Gauss_Swin", "Hua-ICL (Gauss)"),
        ("Ours_OMA_Det_Alpha0 (0-Step)", "Ours (α=0, Det)"),
        ("Ours_OMA_DirectRefiner (1-Pass)", "Ours (1-Pass Dir.)"),
        ("Ours_Swin_OMA_Flow_2Step (Default)", "Ours (2-Step Flow)"),
        ("Ref_50Step_SameFlow_Euler", "Same Flow (50)"),
    ]
    y_l = np.arange(len(lat_items))[::-1]
    tx_ms = [lat[k]["img256_tx_ms"] for k, _ in lat_items]
    rx_ms = [lat[k]["img256_rx_ms"] for k, _ in lat_items]
    ax3.barh(y_l, tx_ms, height=0.52, color=PALETTE["teal"], edgecolor=PALETTE["black"], linewidth=0.45, label="TX Encode", zorder=3)
    ax3.barh(y_l, rx_ms, left=tx_ms, height=0.52, color=PALETTE["blue_main"], edgecolor=PALETTE["black"], linewidth=0.45, label="RX Eq.+Flow+Dec.", zorder=3)
    max_tot = max(t + r for t, r in zip(tx_ms, rx_ms))
    for yi, t_v, r_v in zip(y_l, tx_ms, rx_ms):
        ax3.text(t_v + r_v + max_tot * 0.02, yi, f"{t_v+r_v:.1f}ms", va="center", ha="left", fontsize=5.95, fontweight="bold")
    style_grid(ax3, "x")
    ax3.set_yticks(y_l)
    ax3.set_yticklabels([lbl for _, lbl in lat_items])
    ax3.set_xlim(0, max_tot * 1.33)
    ax3.set_xlabel("A800 Latency / 256×256 Img (ms)")
    ax3.set_title("(c) Codec Latency Breakdown", fontsize=7.6)
    ax3.legend(loc="center right", bbox_to_anchor=(1.0, 0.44), fontsize=5.65)

    save_pub_figure(fig, "figA6_overhead_nfe_latency")


def _can_render_figA4_live() -> bool:
    has_ckpts = (
        fc.has_swin_pretrained_ckpt()
        and fc.resolve_ckpt_path("hua_icl_gauss_mcbr.pt", required=False) is not None
        and fc.resolve_ckpt_path("ours_a2_4ring_det_mcbr.pt", required=False) is not None
        and fc.resolve_ckpt_path("ours_full_oma_flow_head.pt", required=False) is not None
        and fc.nr is not None
    )
    if not has_ckpts:
        return False
    try:
        fc.load_kodak24_fullres()
        return True
    except Exception:
        return False


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--skip-figA4-if-no-ckpts",
        action="store_true",
        help="Skip live checkpoint forward pass for Fig. A4 if gitignored model weights are not yet synced locally.",
    )
    args = ap.parse_args()

    apply_publication_style()
    res_p = rp.RES_DIR / "results_trackA_phase3_complete.json"
    res = json.loads(res_p.read_text())
    render_figA0(res)
    render_figA1(res)
    render_figA2(res)
    render_figA3(res)
    render_figA5(res)
    render_figA6(res)
    if args.skip_figA4_if_no_ckpts and not _can_render_figA4_live():
        print("  [figures4papers] Skipped live Fig. A4 forward pass (checkpoints not synced; existing figA4 preserved).", flush=True)
    else:
        render_figA4()
    print("[figures4papers] All Track-A Phase-3 publication figures exported successfully!", flush=True)


if __name__ == "__main__":
    main()
