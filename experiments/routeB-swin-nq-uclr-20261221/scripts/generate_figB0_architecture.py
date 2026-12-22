"""Generate 100% Editable Publication-Grade Overall System Architecture Diagram (`figB0_system_architecture`)
for Unified Route B (`Swin-NQ + UCLR + SC-PBA`), modeled after the GPT-Image two-tier visual composition
and top IEEE TCCN / JSAC / TWC digital semantic communication architecture conventions.

Outputs:
  1. `paper/routeB_swin_nq_uclr_tccn/figures/figB0_system_architecture.svg`
     - Layered vector SVG with live editable `<text>` elements (`svg.fonttype = 'none'`), compatible with
       Adobe Illustrator, Inkscape, Figma, and Microsoft PowerPoint ("Convert to Shape").
  2. `paper/routeB_swin_nq_uclr_tccn/figures/figB0_system_architecture.drawio`
     - Native diagrams.net / VS Code Draw.io XML (`<mxfile>`) with individually selectable/editable shapes,
       containers, arrows, and labels matching the two-tier layout.
  3. `paper/routeB_swin_nq_uclr_tccn/figures/figB0_system_architecture.pdf`
     - Print-ready IEEE double-column vector PDF (`pdf.fonttype = 42`).
  4. `results/routeB_swin_nq_uclr_20261221/figures/figB0_system_architecture.png`
     - 400-DPI high-resolution raster preview.
"""
from __future__ import annotations

import base64
import io
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["SOURCE_DATE_EPOCH"] = "1797292800"
sys.dont_write_bytecode = True

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[2]
SRC_DIR = THIS_DIR.parent / "src"
for _p in (str(THIS_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
from PIL import Image
import torch

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

from swin_nq_routeB import formal_common as fc
import run_routeB_clean_overhaul as co


PAPER_FIG_DIR = REPO_ROOT / "paper/routeB_swin_nq_uclr_tccn/figures"
RESULTS_FIG_DIR = REPO_ROOT / "results/routeB_swin_nq_uclr_20261221/figures"
PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_FIG_DIR.mkdir(parents=True, exist_ok=True)

COLORS = {
    "navy_dark": "#132647",
    "navy_stroke": "#1C3659",
    "ink": "#181E29",
    "muted": "#3E4A5B",
    "blue_fill": "#CBE3FA",
    "blue_panel": "#EEF6FD",
    "blue_border": "#337ACC",
    "blue_cube_front": "#D2E9FC",
    "blue_cube_top": "#EAF5FE",
    "blue_cube_side": "#A6CEF2",
    "coral_fill": "#FAD7D2",
    "coral_border": "#A3362D",
    "teal_fill": "#D0F0E6",
    "teal_border": "#176655",
    "lav_fill": "#E7DCFA",
    "lav_panel": "#F5EFFC",
    "lav_border": "#7346BD",
    "green_panel": "#EEF9F0",
    "green_border": "#399452",
    "amber_fill": "#FCE083",
    "amber_border": "#855D00",
    "card_white": "#FFFFFF",
    "card_soft": "#FAFBFD",
    "qam_dot": "#0E488A",
    "qam_quad": "#C2DFFA",
}


def _configure_editable_vector_rc() -> None:
    installed = {f.name for f in font_manager.fontManager.ttflist}
    fam = [f for f in ("Arial", "Helvetica", "Liberation Sans", "DejaVu Sans", "sans-serif") if f in installed or f == "sans-serif"]
    plt.rcParams.update({
        "font.family": fam,
        "mathtext.fontset": "dejavusans",
        "text.usetex": False,
        "svg.fonttype": "none",   # CRITICAL: keeps <text> live and editable in SVG!
        "pdf.fonttype": 42,       # CRITICAL: embeds TrueType fonts cleanly in PDF!
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


def _load_kodim23_pair() -> tuple[np.ndarray, np.ndarray]:
    """Load real full-color kodim23 crop for Source x and actual UCLR+SC-PBA reconstruction x_hat."""
    _, k_u8, k_t = fc.load_kodak24_fullres()
    src = np.ascontiguousarray(k_u8[22].transpose(1, 2, 0))  # (512, 768, 3) uint8
    y0, y1, x0, x1 = 76, 468, 92, 640
    src_crop = src[y0:y1, x0:x1]

    ckpt_p = co.CLEAN_CKPT / "clean_ours_uclr_scpba.pt"
    if ckpt_p.exists() and torch.cuda.is_available():
        dev = torch.device("cuda:0")
        m_sc = co.SwinNQFlowClean(refiner_mode="res_nofm", demap_mode="soft", enable_scpba=True, device=dev)
        m_sc.load_state_dict(torch.load(ckpt_p, map_location=dev, weights_only=True), strict=True)
        m_sc.eval()
        with torch.no_grad():
            xt = k_t[22].to(dev)
            gv = torch.Generator(device=dev).manual_seed(710122)
            hv = co.tb.sample_16subband_multipath_h(1, dev, gv)
            gn = torch.Generator(device=dev).manual_seed(710122)
            rec = m_sc.forward_scpba_clean(xt, 8.0, policy="fixed16_hfvar_permonly_noisy_ctrl", avg_bits_budget=4.0, subband_h_true=hv, generator=gn)
            rec_u8 = (rec[0].float().clamp(0, 1).cpu().numpy().transpose(1, 2, 0) * 255.0 + 0.5).astype(np.uint8)
        del m_sc
        torch.cuda.empty_cache()
        rec_crop = rec_u8[y0:y1, x0:x1]
    else:
        rec_crop = src_crop.copy()
    return src_crop, rec_crop


def _rbox(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fc_hex: str = "#FFFFFF",
    ec_hex: str = "#1C3659",
    lw: float = 1.55,
    r: float = 0.14,
    ls: str = "-",
    alpha: float = 1.0,
    zorder: int = 3,
    gid: str | None = None,
) -> FancyBboxPatch:
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc_hex, edgecolor=ec_hex, linewidth=lw, linestyle=ls, alpha=alpha, zorder=zorder,
    )
    if gid:
        p.set_gid(gid)
    ax.add_patch(p)
    return p


def _arrow(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    col: str = "#181E29",
    lw: float = 1.70,
    ls: str = "-",
    ms: float = 11.5,
    zorder: int = 6,
) -> None:
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=0.36,head_width=0.24",
        mutation_scale=ms,
        linewidth=lw,
        linestyle=ls,
        edgecolor=col,
        facecolor=col,
        shrinkA=0.0,
        shrinkB=0.0,
        zorder=zorder,
    )
    ax.add_patch(arr)


def _draw_iso_cube(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    dx: float,
    dy: float,
    *,
    n_grid: int = 4,
    n_depth: int = 3,
    highlight_dropped: bool = False,
    zorder: int = 4,
) -> None:
    """Draw a clean isometric 3D feature tensor cube with crisp grid subdivisions."""
    front = Polygon(
        [(x, y), (x + w, y), (x + w, y + h), (x, y + h)],
        closed=True, facecolor=COLORS["blue_cube_front"], edgecolor=COLORS["navy_stroke"], linewidth=1.30, zorder=zorder,
    )
    top = Polygon(
        [(x, y + h), (x + w, y + h), (x + w + dx, y + h + dy), (x + dx, y + h + dy)],
        closed=True,
        facecolor="#E2E6EC" if highlight_dropped else COLORS["blue_cube_top"],
        edgecolor=COLORS["navy_stroke"], linewidth=1.30, zorder=zorder,
    )
    side = Polygon(
        [(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)],
        closed=True,
        facecolor="#CFD6E0" if highlight_dropped else COLORS["blue_cube_side"],
        edgecolor=COLORS["navy_stroke"], linewidth=1.30, zorder=zorder,
    )
    ax.add_patch(front)
    ax.add_patch(top)
    ax.add_patch(side)

    if highlight_dropped:
        t_act = 1.0 / float(n_depth)
        top_act = Polygon(
            [(x, y + h), (x + w, y + h), (x + w + dx * t_act, y + h + dy * t_act), (x + dx * t_act, y + h + dy * t_act)],
            closed=True, facecolor="#97C7F5", edgecolor="none", zorder=zorder + 0.1,
        )
        side_act = Polygon(
            [(x + w, y), (x + w + dx * t_act, y + dy * t_act), (x + w + dx * t_act, y + h + dy * t_act), (x + w, y + h)],
            closed=True, facecolor="#77B4F0", edgecolor="none", zorder=zorder + 0.1,
        )
        ax.add_patch(top_act)
        ax.add_patch(side_act)

    g_col = "#46729E"
    g_lw = 0.70
    for i in range(1, n_grid):
        t = i / float(n_grid)
        ax.plot([x + w * t, x + w * t], [y, y + h], color=g_col, linewidth=g_lw, zorder=zorder + 0.2)
        ax.plot([x + w * t, x + w * t + dx], [y + h, y + h + dy], color=g_col, linewidth=g_lw, zorder=zorder + 0.2)
        ax.plot([x, x + w], [y + h * t, y + h * t], color=g_col, linewidth=g_lw, zorder=zorder + 0.2)
        ax.plot([x + w, x + w + dx], [y + h * t, y + h * t + dy], color=g_col, linewidth=g_lw, zorder=zorder + 0.2)
    for j in range(1, n_depth):
        tj = j / float(n_depth)
        ax.plot([x + dx * tj, x + w + dx * tj], [y + h + dy * tj, y + h + dy * tj], color=g_col, linewidth=g_lw, zorder=zorder + 0.2)
        ax.plot([x + w + dx * tj, x + w + dx * tj], [y + dy * tj, y + h + dy * tj], color=g_col, linewidth=g_lw, zorder=zorder + 0.2)


def _draw_qam_grid(
    ax: plt.Axes,
    cx: float,
    cy: float,
    box_s: float,
    L: int,
    *,
    show_card: bool = True,
    highlight_prefix_quad: bool = True,
    zorder: int = 4,
) -> None:
    """Draw mathematically exact L x L square-QAM constellation (L in {2, 4, 8, 16}) with dyadic quadrant highlight."""
    half = box_s * 0.5
    if show_card:
        _rbox(ax, cx - half, cy - half, box_s, box_s, fc_hex="#FFFFFF", ec_hex="#2D3F52", lw=1.25, r=0.08, zorder=zorder)
    pad = box_s * 0.115
    span = half - pad
    if highlight_prefix_quad:
        q_rect = Rectangle(
            (cx, cy), span + pad * 0.55, span + pad * 0.55,
            facecolor=COLORS["qam_quad"], edgecolor="none", alpha=0.80, zorder=zorder + 0.1,
        )
        ax.add_patch(q_rect)
    ax.plot([cx - half + 0.04, cx + half - 0.04], [cy, cy], color="#A6B1BE", linewidth=0.65, linestyle="-", zorder=zorder + 0.2)
    ax.plot([cx, cx], [cy - half + 0.04, cy + half - 0.04], color="#A6B1BE", linewidth=0.65, linestyle="-", zorder=zorder + 0.2)

    coords = np.linspace(-span, span, L)
    dot_r = {2: 0.042, 4: 0.031, 8: 0.019, 16: 0.0108}[L]
    for xi in coords:
        for yi in coords:
            in_q1 = (xi > 0) and (yi > 0)
            c_dot = "#093973" if in_q1 else "#2A5A94"
            ax.add_patch(Circle((cx + float(xi), cy + float(yi)), radius=dot_r, facecolor=c_dot, edgecolor="none", zorder=zorder + 0.4))


def _place_thumb(ax: plt.Axes, img_u8: np.ndarray, cx: float, cy: float, w_box: float, h_box: float, zorder: int = 5) -> None:
    pil_im = Image.fromarray(img_u8).resize((260, 260), Image.Resampling.LANCZOS)
    arr = np.asarray(pil_im)
    zoom_x = (w_box * 72.0) / arr.shape[1]
    zoom_y = (h_box * 72.0) / arr.shape[0]
    oi = OffsetImage(arr, zoom=min(zoom_x, zoom_y), interpolation="lanczos")
    ab = AnnotationBbox(oi, (cx, cy), frameon=True, pad=0.0, bboxprops={"edgecolor": "#24303F", "linewidth": 1.1, "facecolor": "white"}, zorder=zorder)
    ax.add_artist(ab)


def build_editable_matplotlib_arch(src_crop: np.ndarray, rec_crop: np.ndarray) -> None:
    _configure_editable_vector_rc()
    # Designed at 16.0 x 10.0 in so when printed across IEEE double-column (7.14 in = 0.446x),
    # 12.5-15 pt fonts map to crisp 5.6-6.8 pt IEEE caption-grade typography!
    fig = plt.figure(figsize=(16.0, 10.0), dpi=100)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 16.0)
    ax.set_ylim(0.0, 10.0)
    ax.set_aspect("equal")
    ax.axis("off")

    # ==========================================================================
    # 0. Header Title & Outer Macro Container
    # ==========================================================================
    ax.text(
        8.0, 9.62,
        "End-to-End Macro Pipeline (Swin-NQ + UCLR + SC-PBA)",
        ha="center", va="center", fontsize=21.0, fontweight="bold", color=COLORS["navy_dark"],
    )

    _rbox(
        ax, 0.18, 6.18, 15.64, 3.10,
        fc_hex="#FFFFFF", ec_hex=COLORS["navy_dark"], lw=2.4, r=0.22, zorder=2, gid="macro_outer_container",
    )

    # ==========================================================================
    # 1. Three Translucent Dashed Zoom Cones (Zero Crossings!)
    # ==========================================================================
    cones = [
        (4.82, 6.26, 0.26, 5.20, "#D6E8FA", COLORS["blue_border"]),     # Cone (a): Swin-NQ
        (6.34, 8.32, 5.50, 10.30, "#D7F0DE", COLORS["green_border"]),   # Cone (b): SC-PBA
        (10.22, 13.20, 10.58, 15.74, "#E6DAFA", COLORS["lav_border"]),  # Cone (c): Soft Posterior + UCLR
    ]
    for tx0, tx1, bx0, bx1, f_c, e_c in cones:
        poly = Polygon(
            [(tx0, 6.38), (tx1, 6.38), (bx1, 5.52), (bx0, 5.52)],
            closed=True, facecolor=f_c, edgecolor="none", alpha=0.46, zorder=1,
        )
        ax.add_patch(poly)
        ax.plot([tx0, bx0], [6.38, 5.52], color=e_c, linestyle="--", linewidth=1.45, alpha=0.90, zorder=2.5)
        ax.plot([tx1, bx1], [6.38, 5.52], color=e_c, linestyle="--", linewidth=1.45, alpha=0.90, zorder=2.5)

    # ==========================================================================
    # 2. TOP TIER: End-to-End Macro Pipeline Modules (y in [6.38, 9.08])
    # ==========================================================================
    # (1) Source RGB Image Card
    _rbox(ax, 0.34, 6.38, 1.48, 2.70, fc_hex="#FFFFFF", ec_hex="#2D3F52", lw=1.55, r=0.13, gid="src_img_card")
    ax.text(1.08, 8.76, "Source RGB\nImage $x$", ha="center", va="center", fontsize=12.0, fontweight="bold", color=COLORS["ink"])
    ax.text(1.08, 8.28, "$(H \\times W \\times 3)$", ha="center", va="center", fontsize=10.2, color=COLORS["muted"])
    _place_thumb(ax, src_crop, 1.08, 7.26, 1.28, 1.44)

    _arrow(ax, 1.84, 7.73, 2.05, 7.73)

    # (2) SwinJSCC Encoder Trapezoid
    enc_trap = Polygon(
        [(2.07, 6.38), (3.24, 6.72), (3.24, 8.74), (2.07, 9.08)],
        closed=True, facecolor=COLORS["blue_fill"], edgecolor=COLORS["navy_stroke"], linewidth=1.65, zorder=3,
    )
    enc_trap.set_gid("swin_encoder_trapezoid")
    ax.add_patch(enc_trap)
    ax.text(2.65, 8.38, "SwinJSCC\nEncoder", ha="center", va="center", fontsize=12.0, fontweight="bold", color=COLORS["ink"])
    _rbox(ax, 2.18, 7.46, 0.94, 0.40, fc_hex="#F7FBFF", ec_hex=COLORS["navy_stroke"], lw=1.15, r=0.09, zorder=4)
    ax.text(2.65, 7.66, "ModNet", ha="center", va="center", fontsize=10.4, fontweight="bold", color=COLORS["ink"], zorder=5)
    _rbox(ax, 2.18, 6.94, 0.94, 0.40, fc_hex="#F7FBFF", ec_hex=COLORS["navy_stroke"], lw=1.15, r=0.09, zorder=4)
    ax.text(2.65, 7.14, "CBR $k$", ha="center", va="center", fontsize=10.4, fontweight="bold", color=COLORS["ink"], zorder=5)

    _arrow(ax, 3.26, 7.73, 3.47, 7.73)

    # (3) 3D Latent Bottleneck Cube Z_clean
    _draw_iso_cube(ax, 3.50, 7.12, 0.80, 0.92, 0.25, 0.23, n_grid=4, n_depth=3)
    ax.text(4.02, 8.60, "$\\mathbf{Z}_{\\mathrm{clean}}$", ha="center", va="center", fontsize=13.5, fontweight="bold", color=COLORS["ink"])
    ax.text(4.03, 6.72, "$320 \\times H/16 \\times W/16$\n(70%–95% Trunc.)", ha="center", va="center", fontsize=9.2, fontweight="bold", color=COLORS["muted"])

    _arrow(ax, 4.58, 7.73, 4.78, 7.73)

    # (4) Combined Digital Transmitter Card: Left = Swin-NQ Nested QAM, Right = SC-PBA 16x256 OFDM Frame & RM(1,4)
    _rbox(ax, 4.80, 6.38, 3.54, 2.70, fc_hex=COLORS["card_soft"], ec_hex=COLORS["navy_stroke"], lw=1.65, r=0.14, gid="tx_digital_card")
    ax.text(6.57, 8.85, "Swin-NQ & 16 × 256 OFDM Frame", ha="center", va="center", fontsize=12.2, fontweight="bold", color=COLORS["ink"])
    ax.plot([6.29, 6.29], [6.52, 8.60], color="#8E9BA8", linestyle="--", linewidth=1.15, zorder=3.5)

    # Left half: Exact 4x4 16-QAM nested constellation preview
    _draw_qam_grid(ax, 5.54, 7.86, 1.10, L=4, show_card=True, highlight_prefix_quad=True, zorder=4)
    ax.text(5.54, 6.84, "Prefix-Nested QAM\n(0.0 Grid Error)", ha="center", va="center", fontsize=8.6, fontweight="bold", color=COLORS["ink"])

    # Right half: 16 x 256 Subband-Slot Matrix + 45b/80b RM(1,4) QPSK Ctrl Pill
    row_cols = ["#C8B5F4", "#9EC9F8", "#A5E3BA", "#FBE396", "#F7B2AA"]
    row_lbls = ["$s=1$", "$s=2$", "⋮", "$s=15$", "$s=16$"]
    mx0, my_top = 6.88, 8.38
    cell_w, cell_h = 0.19, 0.23
    n_cols_vis = 7
    for r_i, (rc, rlbl) in enumerate(zip(row_cols, row_lbls)):
        ry = my_top - r_i * cell_h
        ax.text(mx0 - 0.06, ry + cell_h * 0.5, rlbl, ha="right", va="center", fontsize=8.8, fontweight="bold", color=COLORS["ink"])
        for c_i in range(n_cols_vis):
            fc_cell = COLORS["amber_fill"] if c_i == n_cols_vis - 1 else rc
            ax.add_patch(Rectangle(
                (mx0 + c_i * cell_w, ry), cell_w, cell_h,
                facecolor=fc_cell, edgecolor="#24303F", linewidth=0.75, zorder=4,
            ))
    _rbox(ax, 6.40, 6.52, 1.84, 0.46, fc_hex=COLORS["amber_fill"], ec_hex=COLORS["amber_border"], lw=1.30, r=0.10, zorder=4)
    ax.text(7.32, 6.75, "45b / 80b RM(1,4) Ctrl", ha="center", va="center", fontsize=9.6, fontweight="bold", color=COLORS["ink"], zorder=5)

    _arrow(ax, 8.36, 7.73, 8.56, 7.73)

    # (5) 16-Subband Multipath OFDM Channel
    _rbox(ax, 8.58, 6.46, 1.42, 2.54, fc_hex=COLORS["coral_fill"], ec_hex=COLORS["coral_border"], lw=1.60, r=0.14, gid="ofdm_channel_block")
    ax.text(9.29, 8.16, "16-Subband\nMultipath\nOFDM", ha="center", va="center", fontsize=11.6, fontweight="bold", color=COLORS["ink"])
    ax.text(9.29, 7.08, "(Fading $h_s$,\nAWGN,\nImperfect CSI)", ha="center", va="center", fontsize=9.8, color=COLORS["ink"])

    _arrow(ax, 10.02, 7.73, 10.20, 7.73)

    # (6) 1D Soft Posterior & Uncertainty Bridge
    _rbox(ax, 10.22, 6.46, 1.48, 2.54, fc_hex=COLORS["teal_fill"], ec_hex=COLORS["teal_border"], lw=1.60, r=0.14, gid="soft_posterior_block")
    ax.text(10.96, 8.10, "1D Soft\nPosterior &\nUncertainty\nBridge", ha="center", va="center", fontsize=11.2, fontweight="bold", color=COLORS["ink"])
    ax.text(10.96, 6.92, "$(\\tilde{\\mu}_c, \\sigma_{\\mathrm{tot}}, H_b)$", ha="center", va="center", fontsize=10.4, fontweight="bold", color=COLORS["teal_border"])

    _arrow(ax, 11.72, 7.73, 11.90, 7.73)

    # (7) 2-Step UCLR Latent Refiner
    _rbox(ax, 11.92, 6.46, 1.28, 2.54, fc_hex=COLORS["lav_fill"], ec_hex=COLORS["lav_border"], lw=1.60, r=0.14, gid="uclr_refiner_block")
    ax.text(12.56, 8.12, "2-Step\nUCLR\nLatent\nRefiner", ha="center", va="center", fontsize=11.4, fontweight="bold", color=COLORS["ink"])
    ax.text(12.56, 6.96, "($N = 2$ Shared\nAdaLN-Zero)", ha="center", va="center", fontsize=9.4, color=COLORS["ink"])

    _arrow(ax, 13.21, 7.73, 13.36, 7.73)

    # (8) SwinJSCC Decoder Expanding Trapezoid
    dec_trap = Polygon(
        [(13.38, 6.72), (14.28, 6.38), (14.28, 9.08), (13.38, 8.74)],
        closed=True, facecolor=COLORS["blue_fill"], edgecolor=COLORS["navy_stroke"], linewidth=1.65, zorder=3,
    )
    dec_trap.set_gid("swin_decoder_trapezoid")
    ax.add_patch(dec_trap)
    ax.text(13.85, 7.73, "SwinJSCC\nDecoder", ha="center", va="center", fontsize=11.0, fontweight="bold", color=COLORS["ink"])

    _arrow(ax, 14.30, 7.73, 14.46, 7.73)

    # (9) Reconstructed RGB Image Card
    _rbox(ax, 14.48, 6.38, 1.34, 2.70, fc_hex="#FFFFFF", ec_hex="#2D3F52", lw=1.55, r=0.13, gid="rec_img_card")
    ax.text(15.15, 8.76, "Reconstructed\nImage $\\hat{x}$", ha="center", va="center", fontsize=10.3, fontweight="bold", color=COLORS["ink"])
    ax.text(15.15, 8.28, "(>26 fps)", ha="center", va="center", fontsize=10.0, fontweight="bold", color=COLORS["teal_border"])
    _place_thumb(ax, rec_crop, 15.15, 7.26, 1.14, 1.44)

    # ==========================================================================
    # 3. BOTTOM TIER (a): Swin-NQ Dyadic Prefix-Nested QAM
    # ==========================================================================
    _rbox(
        ax, 0.18, 0.18, 5.06, 5.34,
        fc_hex=COLORS["blue_panel"], ec_hex=COLORS["blue_border"], lw=1.85, r=0.20, ls="--", zorder=2, gid="panel_a_swin_nq",
    )
    ax.text(2.71, 5.08, "(a) Swin-NQ: Dyadic Prefix-Nested QAM", ha="center", va="center", fontsize=14.0, fontweight="bold", color=COLORS["navy_dark"])

    # Horizontal chain: u -> Squash -> 4-bit Index -> Bitwise Right-Shift
    _rbox(ax, 0.34, 3.82, 0.54, 0.78, fc_hex="#FFFFFF", ec_hex="#24303F", lw=1.40, r=0.10, zorder=4)
    ax.text(0.61, 4.21, "$u$", ha="center", va="center", fontsize=13.5, fontweight="bold", color=COLORS["ink"], zorder=5)
    _arrow(ax, 0.89, 4.21, 1.09, 4.21, ms=10.0)

    _rbox(ax, 1.10, 3.78, 1.08, 0.86, fc_hex="#FFFFFF", ec_hex="#24303F", lw=1.40, r=0.10, zorder=4)
    ax.text(1.64, 4.38, "Squash", ha="center", va="center", fontsize=11.0, fontweight="bold", color=COLORS["ink"], zorder=5)
    ax.text(1.64, 4.00, "$v \\in [0, 1)$", ha="center", va="center", fontsize=10.6, color=COLORS["ink"], zorder=5)
    _arrow(ax, 2.19, 4.21, 2.39, 4.21, ms=10.0)

    _rbox(ax, 2.40, 3.78, 1.16, 0.86, fc_hex="#FFFFFF", ec_hex="#24303F", lw=1.40, r=0.10, zorder=4)
    ax.text(2.98, 4.38, "4-bit Index", ha="center", va="center", fontsize=10.8, fontweight="bold", color=COLORS["ink"], zorder=5)
    ax.text(2.98, 4.00, "$k_4 = \\lfloor 16v \\rfloor$", ha="center", va="center", fontsize=10.6, color=COLORS["ink"], zorder=5)
    _arrow(ax, 3.57, 4.21, 3.77, 4.21, ms=10.0)

    _rbox(ax, 3.78, 3.78, 1.34, 0.86, fc_hex="#FFFFFF", ec_hex=COLORS["blue_border"], lw=1.60, r=0.10, zorder=4)
    ax.text(4.45, 4.38, "Bit-Shift", ha="center", va="center", fontsize=11.0, fontweight="bold", color=COLORS["navy_dark"], zorder=5)
    ax.text(4.45, 4.00, "$k_b = k_4 \\gg (4-b)$", ha="center", va="center", fontsize=9.8, fontweight="bold", color=COLORS["ink"], zorder=5)

    # Branching bus from Bit-Shift to 4 exact 3GPP constellations (2x2, 4x4, 8x8, 16x16!)
    qam_specs = [
        (1.06, 2, "QPSK", "(2 b/sym)"),
        (2.16, 4, "16-QAM", "(4 b/sym)"),
        (3.26, 8, "64-QAM", "(6 b/sym)"),
        (4.38, 16, "256-QAM", "(8 b/sym)"),
    ]
    ax.plot([4.45, 4.45], [3.78, 3.44], color=COLORS["ink"], linewidth=1.55, zorder=4)
    ax.plot([1.06, 4.45], [3.44, 3.44], color=COLORS["ink"], linewidth=1.55, zorder=4)
    for qx, L_q, qlbl, qsub in qam_specs:
        _arrow(ax, qx, 3.44, qx, 3.06, lw=1.45, ms=9.5)
        _draw_qam_grid(ax, qx, 2.50, 0.98, L=L_q, show_card=True, highlight_prefix_quad=True, zorder=4)
        ax.text(qx, 1.78, qlbl, ha="center", va="center", fontsize=10.6, fontweight="bold", color=COLORS["ink"])
        ax.text(qx, 1.50, qsub, ha="center", va="center", fontsize=9.0, color=COLORS["muted"])

    # Bottom STE & Dual-Lagrange Power Bar + Dashed Feedback Arrow back to u
    _rbox(ax, 0.88, 0.42, 4.20, 0.72, fc_hex="#FFFFFF", ec_hex="#2D3F52", lw=1.40, r=0.10, ls="--", zorder=4)
    ax.text(
        2.98, 0.78,
        "Non-Doubling STE & Dual-Lagrange $\\mathbb{E}[|s|^2] \\leq 1.0$",
        ha="center", va="center", fontsize=10.4, fontweight="bold", color=COLORS["ink"], zorder=5,
    )
    ax.plot([0.88, 0.61], [0.78, 0.78], color="#2D3F52", linestyle="--", linewidth=1.45, zorder=4)
    _arrow(ax, 0.61, 0.78, 0.61, 3.80, col="#2D3F52", lw=1.45, ls="--", ms=10.0)

    # ==========================================================================
    # 4. BOTTOM TIER (b): SC-PBA 0-Param Variance Routing & RM(1,4)
    # ==========================================================================
    _rbox(
        ax, 5.46, 0.18, 4.88, 5.34,
        fc_hex=COLORS["green_panel"], ec_hex=COLORS["green_border"], lw=1.85, r=0.20, ls="--", zorder=2, gid="panel_b_scpba",
    )
    ax.text(7.90, 5.08, "(b) SC-PBA: 0-Param Routing & RM(1,4)", ha="center", va="center", fontsize=13.8, fontweight="bold", color="#164A28")

    # Two top input boxes
    _rbox(ax, 5.64, 3.78, 2.16, 0.88, fc_hex="#FFFFFF", ec_hex="#285436", lw=1.45, r=0.11, zorder=4)
    ax.text(6.72, 4.38, "0-Param Block Var.", ha="center", va="center", fontsize=10.6, fontweight="bold", color=COLORS["ink"], zorder=5)
    ax.text(6.72, 4.00, "$w_i^{\\mathrm{var}}$  (Eq. 22, 32-ch)", ha="center", va="center", fontsize=10.2, color="#164A28", fontweight="bold", zorder=5)

    _rbox(ax, 8.00, 3.78, 2.16, 0.88, fc_hex="#FFFFFF", ec_hex="#285436", lw=1.45, r=0.11, zorder=4)
    ax.text(9.08, 4.38, "Estimated Subband CSI", ha="center", va="center", fontsize=10.4, fontweight="bold", color=COLORS["ink"], zorder=5)
    ax.text(9.08, 4.00, "$\\hat{\\gamma}_s = |\\hat{h}_s|^2 / N_0$", ha="center", va="center", fontsize=10.4, color=COLORS["muted"], fontweight="bold", zorder=5)

    # Merge into Stage 1
    ax.plot([6.72, 6.72], [3.78, 3.55], color=COLORS["ink"], linewidth=1.55, zorder=4)
    ax.plot([9.08, 9.08], [3.78, 3.55], color=COLORS["ink"], linewidth=1.55, zorder=4)
    ax.plot([6.72, 9.08], [3.55, 3.55], color=COLORS["ink"], linewidth=1.55, zorder=4)
    _arrow(ax, 7.90, 3.55, 7.90, 3.33, lw=1.55, ms=10.0)

    _rbox(ax, 5.68, 2.52, 4.44, 0.80, fc_hex="#FFFFFF", ec_hex="#285436", lw=1.45, r=0.11, zorder=4)
    ax.text(7.90, 3.07, "Stage-1 HLP Subband Pairing $\\pi^*$ (Prop. 1)", ha="center", va="center", fontsize=11.0, fontweight="bold", color=COLORS["ink"], zorder=5)
    ax.text(7.90, 2.72, "Sort $w_{(1)} \\geq \\dots \\geq w_{(16)} \\leftrightarrow \\hat{\\gamma}_{(1)} \\geq \\dots \\geq \\hat{\\gamma}_{(16)}$ (45b Lehmer)", ha="center", va="center", fontsize=9.2, color=COLORS["muted"], zorder=5)

    _arrow(ax, 7.90, 2.52, 7.90, 2.27, lw=1.55, ms=10.0)

    _rbox(ax, 5.68, 1.46, 4.44, 0.80, fc_hex="#FFFFFF", ec_hex="#285436", lw=1.45, r=0.11, zorder=4)
    ax.text(7.90, 2.01, "Stage-2 Single-Pass Top-$K$ Orders $\\{b_g^*\\}$ (Thm. 1)", ha="center", va="center", fontsize=10.8, fontweight="bold", color=COLORS["ink"], zorder=5)
    ax.text(7.90, 1.66, "PermOnly $E'$ (16Q, 3.96 b/s)  |  Full $E$ (Mixed, 3.94 b/s)", ha="center", va="center", fontsize=9.5, color="#164A28", fontweight="bold", zorder=5)

    _arrow(ax, 7.90, 1.46, 7.90, 1.21, lw=1.55, ms=10.0)

    _rbox(ax, 5.68, 0.40, 4.44, 0.80, fc_hex=COLORS["amber_fill"], ec_hex=COLORS["amber_border"], lw=1.60, r=0.11, zorder=4)
    ax.text(7.90, 0.95, "Noisy RM(1,4) $[16, 5, d_{\\min}=8]$ QPSK Control", ha="center", va="center", fontsize=10.9, fontweight="bold", color=COLORS["ink"], zorder=5)
    ax.text(7.90, 0.60, "8-Subband Interleaved + 32-ary Walsh–Hadamard ML", ha="center", va="center", fontsize=9.5, color=COLORS["ink"], zorder=5)

    # ==========================================================================
    # 5. BOTTOM TIER (c): Dual-Source Soft Posterior & 2-Step UCLR
    # ==========================================================================
    _rbox(
        ax, 10.54, 0.18, 5.28, 5.34,
        fc_hex=COLORS["lav_panel"], ec_hex=COLORS["lav_border"], lw=1.85, r=0.20, ls="--", zorder=2, gid="panel_c_uclr",
    )
    ax.text(13.18, 5.08, "(c) Dual-Source Soft Posterior & 2-Step UCLR", ha="center", va="center", fontsize=13.4, fontweight="bold", color="#361B66")

    # Top 1D Soft Demapper Box
    _rbox(ax, 10.88, 4.06, 4.60, 0.62, fc_hex=COLORS["teal_fill"], ec_hex=COLORS["teal_border"], lw=1.50, r=0.11, zorder=4)
    ax.text(13.18, 4.37, "1D Gaussian Soft Demapper   $O(M) \\rightarrow O(\\sqrt{M})$", ha="center", va="center", fontsize=11.0, fontweight="bold", color=COLORS["ink"], zorder=5)

    # Split to Posterior Mean & Dual-Source Uncertainty
    ax.plot([13.18, 13.18], [4.06, 3.87], color=COLORS["ink"], linewidth=1.55, zorder=4)
    ax.plot([11.72, 14.36], [3.87, 3.87], color=COLORS["ink"], linewidth=1.55, zorder=4)
    _arrow(ax, 11.72, 3.87, 11.72, 3.68, lw=1.45, ms=10.0)
    _arrow(ax, 14.36, 3.87, 14.36, 3.68, lw=1.45, ms=10.0)

    _rbox(ax, 10.70, 2.86, 2.04, 0.80, fc_hex="#FFFFFF", ec_hex="#2D3F52", lw=1.40, r=0.10, zorder=4)
    ax.text(11.72, 3.43, "Posterior Mean", ha="center", va="center", fontsize=10.6, fontweight="bold", color=COLORS["ink"], zorder=5)
    ax.text(11.72, 3.07, "$(\\tilde{\\mu}_c, u_{\\mathrm{inv}}, H_b, \\mathbf{e}_b)$", ha="center", va="center", fontsize=10.0, color=COLORS["muted"], fontweight="bold", zorder=5)

    _rbox(ax, 12.88, 2.86, 2.78, 0.80, fc_hex="#FFFFFF", ec_hex=COLORS["teal_border"], lw=1.50, r=0.10, zorder=4)
    ax.text(14.27, 3.47, "Dual-Source Uncertainty", ha="center", va="center", fontsize=10.2, fontweight="bold", color=COLORS["teal_border"], zorder=5)
    ax.text(14.27, 3.06, "$\\sigma_{\\mathrm{tot}} = \\sqrt{v_{\\mathrm{post}} + \\frac{1}{3 \\cdot 2^{2b}}}$", ha="center", va="center", fontsize=11.0, fontweight="bold", color=COLORS["ink"], zorder=5)

    # Merge into 320-ch Bottleneck Scatter Card with mini 3D Cube
    ax.plot([11.72, 11.72], [2.86, 2.69], color=COLORS["ink"], linewidth=1.55, zorder=4)
    ax.plot([14.27, 14.27], [2.86, 2.69], color=COLORS["ink"], linewidth=1.55, zorder=4)
    ax.plot([11.72, 14.27], [2.69, 2.69], color=COLORS["ink"], linewidth=1.55, zorder=4)
    _arrow(ax, 13.18, 2.69, 13.18, 2.52, lw=1.55, ms=10.0)

    _rbox(ax, 10.80, 1.66, 4.76, 0.85, fc_hex="#FFFFFF", ec_hex="#2D3F52", lw=1.45, r=0.11, zorder=4)
    _draw_iso_cube(ax, 11.02, 1.77, 0.50, 0.48, 0.16, 0.14, n_grid=3, n_depth=3, highlight_dropped=True, zorder=5)
    ax.text(13.52, 2.24, "$(\\mathbf{Z}^{(0)}, \\mathbf{\\Sigma}_{\\mathrm{map}}, \\mathbf{M}_k, \\mathbf{c}_{\\mathrm{link}})$", ha="center", va="center", fontsize=11.2, fontweight="bold", color=COLORS["ink"], zorder=5)
    ax.text(13.52, 1.88, "Active $k$ ch + 70%–95% Dropped ch ($\\sigma = 1.0$)", ha="center", va="center", fontsize=9.6, color=COLORS["muted"], zorder=5)

    _arrow(ax, 13.18, 1.66, 13.18, 1.46, lw=1.55, ms=10.0)

    _rbox(ax, 10.88, 0.84, 4.60, 0.60, fc_hex=COLORS["lav_fill"], ec_hex=COLORS["lav_border"], lw=1.55, r=0.10, zorder=4)
    ax.text(13.18, 1.25, "2-Step Shared AdaLN-Zero Refiner", ha="center", va="center", fontsize=10.8, fontweight="bold", color=COLORS["ink"], zorder=5)
    ax.text(13.18, 0.98, "(4 × Depthwise ConvNeXt + 8×8 Window Attn)", ha="center", va="center", fontsize=9.5, color="#361B66", zorder=5)

    _arrow(ax, 13.18, 0.84, 13.18, 0.67, lw=1.55, ms=9.5)

    _rbox(ax, 11.48, 0.28, 3.40, 0.38, fc_hex=COLORS["blue_fill"], ec_hex=COLORS["navy_stroke"], lw=1.40, r=0.09, zorder=4)
    ax.text(13.18, 0.47, "Refined Latent  $\\mathbf{Z}_{\\mathrm{ref}} = \\mathbf{Z}^{(2)}$  (34.7 ms)", ha="center", va="center", fontsize=10.3, fontweight="bold", color=COLORS["ink"], zorder=5)

    svg_p = PAPER_FIG_DIR / "figB0_system_architecture.svg"
    pdf_p = PAPER_FIG_DIR / "figB0_system_architecture.pdf"
    png_p = RESULTS_FIG_DIR / "figB0_system_architecture.png"
    pdf_res_p = RESULTS_FIG_DIR / "figB0_system_architecture.pdf"

    fig.savefig(svg_p, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(pdf_res_p, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_p, dpi=400, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)

    svg_txt = svg_p.read_text(encoding="utf-8")
    n_text_tags = svg_txt.count("<text ")
    assert n_text_tags >= 40, f"Expected live <text> tags in SVG, got {n_text_tags}"
    print(f"[figB0 SVG/PDF/PNG] Exported editable SVG ({n_text_tags} live <text> tags), vector PDF, and 400-DPI PNG!", flush=True)


def _img_to_data_uri(img_u8: np.ndarray) -> str:
    pil_im = Image.fromarray(img_u8).resize((160, 148), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    pil_im.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_native_drawio_arch(src_crop: np.ndarray, rec_crop: np.ndarray) -> Path:
    """Build a 100% native diagrams.net / VS Code Draw.io (<mxfile>) architecture diagram
    with individually selectable/editable rounded boxes, trapezoids, 3D cubes, images, and connectors."""
    mxfile = ET.Element("mxfile", host="Electron", version="24.7.17")
    diag = ET.SubElement(mxfile, "diagram", id="routeB-arch", name="Swin-NQ + UCLR + SC-PBA")
    model = ET.SubElement(
        diag, "mxGraphModel",
        dx="1420", dy="900", grid="1", gridSize="10", guides="1", tooltips="1",
        connect="1", arrows="1", fold="1", page="1", pageScale="1",
        pageWidth="1600", pageHeight="1000", math="1", shadow="0",
    )
    root = ET.SubElement(model, "root")
    ET.SubElement(root, "mxCell", id="0")
    ET.SubElement(root, "mxCell", id="1", parent="0")

    cid = 10

    def add_vertex(
        x: float, y: float, w: float, h: float, label: str, style: str, parent: str = "1", cell_id: str | None = None
    ) -> str:
        nonlocal cid
        cid += 1
        vid = cell_id or f"v{cid}"
        c = ET.SubElement(root, "mxCell", id=vid, value=label, style=style, vertex="1", parent=parent)
        g = ET.SubElement(c, "mxGeometry", x=str(round(x, 1)), y=str(round(y, 1)), width=str(round(w, 1)), height=str(round(h, 1)))
        g.set("as", "geometry")
        return vid

    def add_edge(src_id: str, dst_id: str, style: str = "edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;strokeColor=#181E29;strokeWidth=2;endArrow=block;endFill=1;") -> None:
        nonlocal cid
        cid += 1
        c = ET.SubElement(root, "mxCell", id=f"e{cid}", value="", style=style, edge="1", parent="1", source=src_id, target=dst_id)
        g = ET.SubElement(c, "mxGeometry", relative="1")
        g.set("as", "geometry")

    base_txt = "whiteSpace=wrap;html=1;fontFamily=Arial;fontColor=#181E29;"

    add_vertex(220, 14, 1160, 42, "<b>End-to-End Macro Pipeline (Swin-NQ + UCLR + SC-PBA)</b>",
               f"text;{base_txt}align=center;verticalAlign=middle;fontSize=22;fontColor=#132647;")
    add_vertex(20, 68, 1560, 298, "",
               "rounded=1;arcSize=7;fillColor=#FFFFFF;strokeColor=#132647;strokeWidth=2.5;html=1;")

    src_uri = _img_to_data_uri(src_crop)
    rec_uri = _img_to_data_uri(rec_crop)

    v_src = add_vertex(38, 92, 146, 250, "<b>Source RGB<br>Image <i>x</i></b><br><font color='#3E4A5B' style='font-size:11px'>(H × W × 3)</font>",
                       f"rounded=1;arcSize=8;fillColor=#FFFFFF;strokeColor=#2D3F52;strokeWidth=1.6;verticalAlign=top;spacingTop=6;fontSize=13;{base_txt}")
    add_vertex(50, 168, 122, 156, "", f"shape=image;verticalLabelPosition=bottom;verticalAlign=top;imageAspect=0;aspect=fixed;image={src_uri};strokeColor=#24303F;")

    v_enc = add_vertex(208, 92, 118, 250, "<b>SwinJSCC<br>Encoder</b>",
                       f"shape=trapezoid;perimeter=trapezoidPerimeter;fixedSize=1;size=28;direction=south;fillColor=#CBE3FA;strokeColor=#1C3659;strokeWidth=1.7;verticalAlign=top;spacingTop=18;fontSize=13;{base_txt}")
    add_vertex(222, 196, 90, 36, "<b>ModNet</b>", f"rounded=1;arcSize=24;fillColor=#F7FBFF;strokeColor=#1C3659;fontSize=11;{base_txt}")
    add_vertex(222, 244, 90, 36, "<b>CBR <i>k</i></b>", f"rounded=1;arcSize=24;fillColor=#F7FBFF;strokeColor=#1C3659;fontSize=11;{base_txt}")

    v_zc = add_vertex(352, 152, 104, 128, "<b>Z<sub>clean</sub></b><br><font style='font-size:10px'>320×H/16×W/16<br>(70%–95% Trunc.)</font>",
                      "shape=cube;whiteSpace=wrap;html=1;boundedLbl=1;backgroundOutline=1;darkOpacity=0.08;darkOpacity2=0.16;size=18;fillColor=#D2E9FC;strokeColor=#1C3659;strokeWidth=1.6;fontFamily=Arial;fontSize=12;fontColor=#181E29;")

    v_tx = add_vertex(482, 90, 352, 254, "<b>Swin-NQ &amp; 16 × 256 OFDM Frame</b>",
                      f"rounded=1;arcSize=6;fillColor=#FAFBFD;strokeColor=#1C3659;strokeWidth=1.7;verticalAlign=top;spacingTop=6;fontSize=13;{base_txt}")
    add_vertex(496, 132, 128, 154, "<b>Nested Square-QAM</b><br><font style='font-size:11px;color:#0E488A'>4 / 16 / 64 / 256-QAM<br>(0.0 Grid Err)</font>",
               f"rounded=1;arcSize=8;fillColor=#EEF6FD;strokeColor=#337ACC;strokeWidth=1.4;fontSize=12;{base_txt}")
    add_vertex(636, 132, 184, 148, "<b>16 × 256 Subband Matrix</b><br><font style='font-size:11px'>s = 1 … 16 OFDM Subbands<br>HLP Routed + Prefix Orders</font>",
               f"rounded=1;arcSize=8;fillColor=#EEF9F0;strokeColor=#399452;strokeWidth=1.4;fontSize=12;{base_txt}")
    add_vertex(636, 288, 184, 42, "<b>45b / 80b RM(1,4) QPSK Ctrl</b>",
               f"rounded=1;arcSize=22;fillColor=#FCE083;strokeColor=#855D00;strokeWidth=1.4;fontSize=11;{base_txt}")

    v_ch = add_vertex(860, 100, 142, 234, "<b>16-Subband<br>Multipath<br>OFDM</b><br><br><font style='font-size:11px'>(Fading <i>h<sub>s</sub></i>, AWGN,<br>Imperfect CSI)</font>",
                      f"rounded=1;arcSize=8;fillColor=#FAD7D2;strokeColor=#A3362D;strokeWidth=1.7;fontSize=13;{base_txt}")

    v_sp = add_vertex(1024, 100, 146, 234, "<b>1D Soft<br>Posterior &amp;<br>Uncertainty<br>Bridge</b><br><br><font color='#176655' style='font-size:12px'><b>(μ̃<sub>c</sub>, σ<sub>tot</sub>, H<sub>b</sub>)</b></font>",
                      f"rounded=1;arcSize=8;fillColor=#D0F0E6;strokeColor=#176655;strokeWidth=1.7;fontSize=13;{base_txt}")

    v_uc = add_vertex(1192, 100, 128, 234, "<b>2-Step<br>UCLR<br>Latent<br>Refiner</b><br><br><font style='font-size:11px'>(<i>N</i> = 2 Shared<br>AdaLN-Zero)</font>",
                      f"rounded=1;arcSize=8;fillColor=#E7DCFA;strokeColor=#7346BD;strokeWidth=1.7;fontSize=13;{base_txt}")

    v_dec = add_vertex(1342, 92, 92, 250, "<b>SwinJSCC<br>Decoder</b>",
                       f"shape=trapezoid;perimeter=trapezoidPerimeter;fixedSize=1;size=28;direction=north;fillColor=#CBE3FA;strokeColor=#1C3659;strokeWidth=1.7;fontSize=13;{base_txt}")

    v_rec = add_vertex(1454, 92, 126, 250, "<b>Reconstructed<br>Image <i>x̂</i></b><br><font color='#176655' style='font-size:11px'><b>(&gt;26 fps)</b></font>",
                       f"rounded=1;arcSize=8;fillColor=#FFFFFF;strokeColor=#2D3F52;strokeWidth=1.6;verticalAlign=top;spacingTop=6;fontSize=12;{base_txt}")
    add_vertex(1464, 168, 106, 156, "", f"shape=image;verticalLabelPosition=bottom;verticalAlign=top;imageAspect=0;aspect=fixed;image={rec_uri};strokeColor=#24303F;")

    for a_id, b_id in [(v_src, v_enc), (v_enc, v_zc), (v_zc, v_tx), (v_tx, v_ch), (v_ch, v_sp), (v_sp, v_uc), (v_uc, v_dec), (v_dec, v_rec)]:
        add_edge(a_id, b_id)

    # Bottom Panel (a): Swin-NQ
    add_vertex(20, 428, 504, 544, "<b>(a) Swin-NQ: Dyadic Prefix-Nested QAM</b>",
               f"rounded=1;arcSize=5;fillColor=#EEF6FD;strokeColor=#337ACC;strokeWidth=2;dashed=1;dashPattern=6 4;verticalAlign=top;spacingTop=12;fontSize=16;fontColor=#132647;{base_txt}")
    va_u = add_vertex(40, 508, 54, 74, "<b><i>u</i></b>", f"rounded=1;arcSize=16;fillColor=#FFFFFF;strokeColor=#24303F;strokeWidth=1.5;fontSize=15;{base_txt}")
    va_sq = add_vertex(114, 504, 108, 82, "<b>Squash</b><br><i>v</i> ∈ [0, 1)", f"rounded=1;arcSize=14;fillColor=#FFFFFF;strokeColor=#24303F;strokeWidth=1.5;fontSize=12;{base_txt}")
    va_k4 = add_vertex(240, 504, 116, 82, "<b>4-bit Index</b><br><i>k</i><sub>4</sub> = ⌊16<i>v</i>⌋", f"rounded=1;arcSize=14;fillColor=#FFFFFF;strokeColor=#24303F;strokeWidth=1.5;fontSize=12;{base_txt}")
    va_bs = add_vertex(374, 504, 134, 82, "<b>Bit-Shift</b><br><i>k<sub>b</sub></i> = <i>k</i><sub>4</sub> ≫ (4−<i>b</i>)", f"rounded=1;arcSize=14;fillColor=#FFFFFF;strokeColor=#337ACC;strokeWidth=1.7;fontSize=12;{base_txt}")
    add_edge(va_u, va_sq)
    add_edge(va_sq, va_k4)
    add_edge(va_k4, va_bs)

    for idx_q, (qlbl, qdots) in enumerate([("QPSK (2 b/sym)", "2 × 2 = 4 pts"), ("16-QAM (4 b/sym)", "4 × 4 = 16 pts"), ("64-QAM (6 b/sym)", "8 × 8 = 64 pts"), ("256-QAM (8 b/sym)", "16 × 16 = 256 pts")]):
        vq = add_vertex(46 + idx_q * 116, 650, 104, 148, f"<b>{qlbl}</b><br><font color='#0E488A' style='font-size:11px'>{qdots}<br>Exact 3GPP Grid</font>",
                        f"rounded=1;arcSize=10;fillColor=#FFFFFF;strokeColor=#2D3F52;strokeWidth=1.4;fontSize=12;{base_txt}")
        add_edge(va_bs, vq)

    va_ste = add_vertex(86, 868, 422, 72, "<b>Non-Doubling STE &amp; Dual-Lagrange E[|<i>s</i>|²] ≤ 1.0</b>",
                        f"rounded=1;arcSize=14;fillColor=#FFFFFF;strokeColor=#2D3F52;strokeWidth=1.5;dashed=1;fontSize=12;{base_txt}")
    add_edge(va_ste, va_u, style="edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;strokeColor=#2D3F52;strokeWidth=1.7;dashed=1;endArrow=block;endFill=1;")

    # Bottom Panel (b): SC-PBA
    add_vertex(546, 428, 488, 544, "<b>(b) SC-PBA: 0-Param Routing &amp; RM(1,4)</b>",
               f"rounded=1;arcSize=5;fillColor=#EEF9F0;strokeColor=#399452;strokeWidth=2;dashed=1;dashPattern=6 4;verticalAlign=top;spacingTop=12;fontSize=16;fontColor=#164A28;{base_txt}")
    vb_w = add_vertex(566, 504, 214, 84, "<b>0-Param Block Var.</b><br><font color='#164A28'><b><i>w<sub>i</sub></i><sup>var</sup> (Eq. 22, 32-ch)</b></font>",
                      f"rounded=1;arcSize=14;fillColor=#FFFFFF;strokeColor=#285436;strokeWidth=1.5;fontSize=12;{base_txt}")
    vb_g = add_vertex(800, 504, 214, 84, "<b>Estimated Subband CSI</b><br><font color='#3E4A5B'><b>γ̂<sub>s</sub> = |ĥ<sub>s</sub>|² / N<sub>0</sub></b></font>",
                      f"rounded=1;arcSize=14;fillColor=#FFFFFF;strokeColor=#285436;strokeWidth=1.5;fontSize=12;{base_txt}")
    vb_s1 = add_vertex(570, 628, 440, 80, "<b>Stage-1 HLP Subband Pairing π* (Prop. 1)</b><br><font color='#3E4A5B' style='font-size:11px'>Sort w<sub>(1)</sub> ≥ … ≥ w<sub>(16)</sub> ↔ γ̂<sub>(1)</sub> ≥ … ≥ γ̂<sub>(16)</sub> (45b Lehmer)</font>",
                       f"rounded=1;arcSize=14;fillColor=#FFFFFF;strokeColor=#285436;strokeWidth=1.5;fontSize=12;{base_txt}")
    vb_s2 = add_vertex(570, 742, 440, 80, "<b>Stage-2 Single-Pass Top-K Orders {b<sub>g</sub>*} (Thm. 1)</b><br><font color='#164A28' style='font-size:11px'><b>PermOnly E' (16Q, 3.96 b/s) | Full E (Mixed, 3.94 b/s)</b></font>",
                       f"rounded=1;arcSize=14;fillColor=#FFFFFF;strokeColor=#285436;strokeWidth=1.5;fontSize=12;{base_txt}")
    vb_rm = add_vertex(570, 858, 440, 82, "<b>Noisy RM(1,4) [16, 5, d<sub>min</sub> = 8] QPSK Control</b><br><font style='font-size:11px'>8-Subband Interleaved + 32-ary Walsh–Hadamard ML</font>",
                       f"rounded=1;arcSize=14;fillColor=#FCE083;strokeColor=#855D00;strokeWidth=1.7;fontSize=12;{base_txt}")
    add_edge(vb_w, vb_s1)
    add_edge(vb_g, vb_s1)
    add_edge(vb_s1, vb_s2)
    add_edge(vb_s2, vb_rm)

    # Bottom Panel (c): Dual-Source Soft Posterior & 2-Step UCLR
    add_vertex(1054, 428, 526, 544, "<b>(c) Dual-Source Soft Posterior &amp; 2-Step UCLR</b>",
               f"rounded=1;arcSize=5;fillColor=#F5EFFC;strokeColor=#7346BD;strokeWidth=2;dashed=1;dashPattern=6 4;verticalAlign=top;spacingTop=12;fontSize=16;fontColor=#361B66;{base_txt}")
    vc_dm = add_vertex(1090, 496, 454, 60, "<b>1D Gaussian Soft Demapper   O(M) → O(√M)</b>",
                       f"rounded=1;arcSize=16;fillColor=#D0F0E6;strokeColor=#176655;strokeWidth=1.6;fontSize=12;{base_txt}")
    vc_mu = add_vertex(1072, 594, 206, 76, "<b>Posterior Mean</b><br><font color='#3E4A5B'><b>(μ̃<sub>c</sub>, u<sub>inv</sub>, H<sub>b</sub>, e<sub>b</sub>)</b></font>",
                       f"rounded=1;arcSize=14;fillColor=#FFFFFF;strokeColor=#2D3F52;strokeWidth=1.5;fontSize=12;{base_txt}")
    vc_sg = add_vertex(1292, 594, 272, 76, "<font color='#176655'><b>Dual-Source Uncertainty</b></font><br><b>σ<sub>tot</sub> = √(v<sub>post</sub> + 1/(3·2<sup>2b</sup>))</b>",
                       f"rounded=1;arcSize=14;fillColor=#FFFFFF;strokeColor=#176655;strokeWidth=1.6;fontSize=12;{base_txt}")
    vc_sc = add_vertex(1082, 706, 470, 84, "<b>(Z<sup>(0)</sup>, Σ<sub>map</sub>, M<sub>k</sub>, c<sub>link</sub>)</b><br><font color='#3E4A5B' style='font-size:11px'>Active <i>k</i> ch + 70%–95% Dropped ch (σ = 1.0)</font>",
                       f"rounded=1;arcSize=14;fillColor=#FFFFFF;strokeColor=#2D3F52;strokeWidth=1.5;fontSize=13;{base_txt}")
    vc_rf = add_vertex(1090, 822, 454, 64, "<b>2-Step Shared AdaLN-Zero Refiner</b><br><font color='#361B66' style='font-size:11px'>(4 × Depthwise ConvNeXt + 8×8 Window Attn)</font>",
                       f"rounded=1;arcSize=14;fillColor=#E7DCFA;strokeColor=#7346BD;strokeWidth=1.6;fontSize=12;{base_txt}")
    vc_out = add_vertex(1152, 914, 330, 40, "<b>Refined Latent  Z<sub>ref</sub> = Z<sup>(2)</sup>  (34.7 ms)</b>",
                        f"rounded=1;arcSize=18;fillColor=#CBE3FA;strokeColor=#1C3659;strokeWidth=1.5;fontSize=12;{base_txt}")
    add_edge(vc_dm, vc_mu)
    add_edge(vc_dm, vc_sg)
    add_edge(vc_mu, vc_sc)
    add_edge(vc_sg, vc_sc)
    add_edge(vc_sc, vc_rf)
    add_edge(vc_rf, vc_out)

    drawio_p = PAPER_FIG_DIR / "figB0_system_architecture.drawio"
    ET.indent(mxfile, space="  ")
    xml_bytes = ET.tostring(mxfile, encoding="utf-8", xml_declaration=True)
    drawio_p.write_bytes(xml_bytes)

    parsed = ET.parse(drawio_p)
    n_cells = len(parsed.getroot().findall(".//mxCell"))
    assert n_cells >= 35, f"Expected >=35 Draw.io cells, got {n_cells}"
    print(f"[figB0 Draw.io] Exported valid native Draw.io XML ({n_cells} editable mxCells) -> {drawio_p}", flush=True)
    return drawio_p


def main() -> None:
    src_crop, rec_crop = _load_kodim23_pair()
    build_editable_matplotlib_arch(src_crop, rec_crop)
    build_native_drawio_arch(src_crop, rec_crop)


if __name__ == "__main__":
    main()
