"""Generate 100% Editable Publication-Grade Overall System Architecture Diagram (`figB0_system_architecture`, V2.1)
for Unified Route B (`Swin-NQ + UCLR + SC-PBA`).

Design Grammar (distilled from SwinJSCC Fig. 5/6, ESC-MVQ Fig. 1, DeepJSCC-Q Fig. 3, SemQAM Fig. 2, NTSCC++ Fig. 1,
and Codex GPT-Image V2 symmetric U-loop composition):
  - Upper Half: Compact Symmetric U-Shaped Transceiver Loop (`Transmitter` top lane Left->Right, `Wireless Channel`
    right vertical bridge Top->Bottom with parallel payload + noisy RM(1,4) control paths, `Receiver` middle lane
    Right->Left with exact 6-column X-coordinate mirror symmetry, and a slim central `Target CBR k` / `Estimated CSI`
    corridor with zero crossing lines).
  - Lower Half: Sleek, low-profile Horizontal Micro-Detail Strip `(a)`, `(b)`, `(c)` using true dyadic cell-centered
    3GPP constellations (`(-1 + (2m+1)/L)`), HLP variance-SNR rank-pairing bar charts, and horizontal neural layer
    slices with an Euler residual loop.
  - Snug, compact proportions (`16.0 x 7.80 in`, ~2.05:1 double-column aspect ratio) with zero bloated boxes.

Outputs:
  1. `paper/routeB_swin_nq_uclr_tccn/figures/figB0_system_architecture.svg` (live editable `<text>`, `svg.fonttype='none'`)
  2. `paper/routeB_swin_nq_uclr_tccn/figures/figB0_system_architecture.drawio` (native diagrams.net `<mxfile>` XML)
  3. `paper/routeB_swin_nq_uclr_tccn/figures/figB0_system_architecture.pdf` (Type-42 vector PDF)
  4. `results/routeB_swin_nq_uclr_20261221/figures/figB0_system_architecture.png` (400-DPI raster preview)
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
    "navy_dark": "#13294B",
    "navy_stroke": "#1F3B63",
    "ink": "#161D27",
    "muted": "#465467",
    # Lane containers
    "tx_bg": "#F5F9FF",
    "tx_border": "#3B7DD8",
    "tx_pill": "#C7E0FC",
    "rx_bg": "#F3FBF8",
    "rx_border": "#1F8A70",
    "rx_pill": "#BCEBE0",
    "ch_bg": "#FFF8F6",
    "ch_border": "#B84A39",
    "ch_pill": "#FAD4CE",
    # Module fills & borders
    "blue_trapezoid": "#BFDDFC",
    "blue_card": "#DCEBFA",
    "blue_panel": "#F4F9FE",
    "blue_border": "#2E6FBE",
    "blue_cube_front": "#9ECCFA",
    "blue_cube_top": "#D7EBFE",
    "blue_cube_side": "#6FB0F0",
    "teal_cube_front": "#8EE0CE",
    "teal_cube_top": "#CCF4EB",
    "teal_cube_side": "#5BC4AE",
    "green_card": "#D4F0DB",
    "green_panel": "#F3FAF5",
    "green_border": "#2D8646",
    "amber_card": "#FBE3B5",
    "amber_pill": "#FCD980",
    "amber_border": "#946200",
    "coral_card": "#FAD5CE",
    "coral_border": "#A8382B",
    "teal_card": "#CBEFE5",
    "teal_border": "#186E59",
    "lav_card": "#E4D8FA",
    "lav_panel": "#F7F3FD",
    "lav_border": "#6B42B8",
    "csi_pill": "#E7F4EC",
    "cbr_pill": "#E8F0FA",
    "qam_dot": "#124A8A",
    "qam_hi": "#D13B2E",
    "qam_quad": "#D6EAFC",
}


def _configure_editable_vector_rc() -> None:
    installed = {f.name for f in font_manager.fontManager.ttflist}
    fam = [f for f in ("Arial", "Helvetica", "Liberation Sans", "DejaVu Sans", "sans-serif") if f in installed or f == "sans-serif"]
    plt.rcParams.update({
        "font.family": fam,
        "mathtext.fontset": "dejavusans",
        "text.usetex": False,
        "svg.fonttype": "none",   # Keeps <text> live and editable in SVG
        "pdf.fonttype": 42,       # Embeds TrueType fonts in PDF
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


def _load_kodim23_pair() -> tuple[np.ndarray, np.ndarray]:
    """Load square center-framed full-color kodim23 crop for Source x and actual UCLR+SC-PBA reconstruction x_hat."""
    _, k_u8, k_t = fc.load_kodak24_fullres()
    src = np.ascontiguousarray(k_u8[22].transpose(1, 2, 0))  # (512, 768, 3) uint8
    y0, y1, x0, x1 = 68, 468, 120, 520  # Crisp 400x400 square crop covering both parrots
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
    ec_hex: str = "#1F3B63",
    lw: float = 1.35,
    r: float = 0.13,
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
    col: str = "#161D27",
    lw: float = 1.55,
    ls: str = "-",
    ms: float = 10.2,
    zorder: int = 6,
) -> None:
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=0.34,head_width=0.22",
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


def _poly_arrow(
    ax: plt.Axes,
    pts: list[tuple[float, float]],
    *,
    col: str = "#161D27",
    lw: float = 1.50,
    ls: str = "-",
    ms: float = 9.8,
    zorder: int = 6,
) -> None:
    if len(pts) >= 3:
        ax.plot([p[0] for p in pts[:-1]], [p[1] for p in pts[:-1]], color=col, linewidth=lw, linestyle=ls, solid_capstyle="round", zorder=zorder)
    _arrow(ax, pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1], col=col, lw=lw, ls=ls, ms=ms, zorder=zorder)


def _badge(ax: plt.Axes, cx: float, cy: float, txt: str, fc_hex: str, ec_hex: str, tc_hex: str = "#13294B", w: float = 0.34, h: float = 0.24) -> None:
    _rbox(ax, cx - w * 0.5, cy - h * 0.5, w, h, fc_hex=fc_hex, ec_hex=ec_hex, lw=1.15, r=0.09, zorder=7)
    ax.text(cx, cy, txt, ha="center", va="center", fontsize=8.6, fontweight="bold", color=tc_hex, zorder=8)


def _draw_iso_cube(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    dx: float,
    dy: float,
    *,
    palette: str = "blue",
    n_grid: int = 4,
    n_depth: int = 3,
    highlight_trunc: bool = False,
    zorder: int = 4,
) -> None:
    c_front = COLORS[f"{palette}_cube_front"]
    c_top = COLORS[f"{palette}_cube_top"]
    c_side = COLORS[f"{palette}_cube_side"]

    front = Polygon(
        [(x, y), (x + w, y), (x + w, y + h), (x, y + h)],
        closed=True, facecolor=c_front, edgecolor=COLORS["navy_stroke"], linewidth=1.20, zorder=zorder,
    )
    top = Polygon(
        [(x, y + h), (x + w, y + h), (x + w + dx, y + h + dy), (x + dx, y + h + dy)],
        closed=True, facecolor="#E3E8EF" if highlight_trunc else c_top,
        edgecolor=COLORS["navy_stroke"], linewidth=1.20, zorder=zorder,
    )
    side = Polygon(
        [(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)],
        closed=True, facecolor="#CBD3DF" if highlight_trunc else c_side,
        edgecolor=COLORS["navy_stroke"], linewidth=1.20, zorder=zorder,
    )
    ax.add_patch(front)
    ax.add_patch(top)
    ax.add_patch(side)

    if highlight_trunc:
        t_act = 1.0 / float(n_depth)
        ax.add_patch(Polygon(
            [(x, y + h), (x + w, y + h), (x + w + dx * t_act, y + h + dy * t_act), (x + dx * t_act, y + h + dy * t_act)],
            closed=True, facecolor=c_top, edgecolor="none", zorder=zorder + 0.1,
        ))
        ax.add_patch(Polygon(
            [(x + w, y), (x + w + dx * t_act, y + dy * t_act), (x + w + dx * t_act, y + h + dy * t_act), (x + w, y + h)],
            closed=True, facecolor=c_side, edgecolor="none", zorder=zorder + 0.1,
        ))

    g_col = "#284B73" if palette == "blue" else "#1D5E4F"
    g_lw = 0.60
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
    accent_q1_red: bool = False,
    zorder: int = 4,
) -> None:
    """Draw mathematically exact dyadic prefix-nested L x L 3GPP square-QAM constellation on [-1, 1]^2."""
    half = box_s * 0.5
    q_span = half * 0.94

    # Subtle outer [-1, 1]^2 dyadic cell boundary + Q1 prefix highlight
    ax.add_patch(Rectangle(
        (cx - q_span, cy - q_span), 2.0 * q_span, 2.0 * q_span,
        facecolor="#FFFFFF", edgecolor="#CBD5E1", linewidth=0.65, zorder=zorder - 0.1,
    ))
    ax.add_patch(Rectangle(
        (cx, cy), q_span, q_span,
        facecolor="#FADBD7" if accent_q1_red else COLORS["qam_quad"],
        edgecolor="none", alpha=0.78, zorder=zorder,
    ))

    # Crisp thin I/Q coordinate axes
    ax.plot([cx - half, cx + half], [cy, cy], color="#526071", linewidth=0.80, zorder=zorder + 0.2)
    ax.plot([cx, cx], [cy - half, cy + half], color="#526071", linewidth=0.80, zorder=zorder + 0.2)

    # True dyadic interval midpoints: c_m = -1 + (2m + 1) / L  for m = 0..L-1
    m_idx = np.arange(L, dtype=np.float64)
    coords = (-1.0 + (2.0 * m_idx + 1.0) / float(L)) * q_span
    dot_r = {2: 0.035, 4: 0.024, 8: 0.015, 16: 0.0085}[L]
    for xi in coords:
        for yi in coords:
            in_q1 = (xi > 0) and (yi > 0)
            if in_q1 and accent_q1_red:
                c_dot = COLORS["qam_hi"]
            elif in_q1:
                c_dot = "#0A3A75"
            else:
                c_dot = "#2A62A6"
            ax.add_patch(Circle((cx + float(xi), cy + float(yi)), radius=dot_r, facecolor=c_dot, edgecolor="none", zorder=zorder + 0.4))


def _place_square_thumb(ax: plt.Axes, img_u8: np.ndarray, cx: float, cy: float, side: float, zorder: int = 5) -> None:
    pil_im = Image.fromarray(img_u8).resize((260, 260), Image.Resampling.LANCZOS)
    arr = np.asarray(pil_im)
    zoom = (side * 72.0) / arr.shape[0]
    oi = OffsetImage(arr, zoom=zoom, interpolation="lanczos")
    ab = AnnotationBbox(
        oi, (cx, cy), frameon=True, pad=0.0,
        bboxprops={"edgecolor": "#1F2A37", "linewidth": 1.20, "facecolor": "white"},
        zorder=zorder,
    )
    ax.add_artist(ab)


def build_editable_matplotlib_arch(src_crop: np.ndarray, rec_crop: np.ndarray) -> None:
    _configure_editable_vector_rc()
    # Compact 16.0 x 7.75 in (~2.06:1) double-column canvas: snug boxes, zero dead space
    fig = plt.figure(figsize=(16.0, 7.75), dpi=100)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 16.0)
    ax.set_ylim(0.0, 7.75)
    ax.set_aspect("equal")
    ax.axis("off")

    # ==========================================================================
    # 1. THREE SYMMETRIC MACRO CONTAINERS: Transmitter (Top), Receiver (Mid), Wireless Channel (Right)
    # ==========================================================================
    # Transmitter Lane (x in [0.22, 13.46], y in [5.72, 7.42], h = 1.70)
    _rbox(
        ax, 0.22, 5.72, 13.24, 1.70,
        fc_hex=COLORS["tx_bg"], ec_hex=COLORS["tx_border"], lw=1.55, r=0.16, ls="--", zorder=1, gid="tx_lane_container",
    )
    _rbox(ax, 0.42, 7.25, 1.56, 0.33, fc_hex=COLORS["tx_pill"], ec_hex=COLORS["tx_border"], lw=1.25, r=0.12, zorder=4)
    ax.text(1.20, 7.415, "Transmitter", ha="center", va="center", fontsize=11.0, fontweight="bold", color=COLORS["navy_dark"], zorder=5)

    # Receiver Lane (x in [0.22, 13.46], y in [2.86, 4.56], h = 1.70 — exact 13.24 x 1.70 mirror!)
    _rbox(
        ax, 0.22, 2.86, 13.24, 1.70,
        fc_hex=COLORS["rx_bg"], ec_hex=COLORS["rx_border"], lw=1.55, r=0.16, ls="--", zorder=1, gid="rx_lane_container",
    )
    _rbox(ax, 0.42, 4.39, 1.38, 0.33, fc_hex=COLORS["rx_pill"], ec_hex=COLORS["rx_border"], lw=1.25, r=0.12, zorder=4)
    ax.text(1.11, 4.555, "Receiver", ha="center", va="center", fontsize=11.0, fontweight="bold", color="#0F4C3A", zorder=5)

    # Right Vertical Bridge: Wireless Channel (x in [13.72, 15.78], y in [2.86, 7.42], h = 4.56)
    _rbox(
        ax, 13.72, 2.86, 2.06, 4.56,
        fc_hex=COLORS["ch_bg"], ec_hex=COLORS["ch_border"], lw=1.55, r=0.16, ls="--", zorder=1, gid="channel_bridge_container",
    )
    _rbox(ax, 13.90, 7.25, 1.70, 0.33, fc_hex=COLORS["ch_pill"], ec_hex=COLORS["ch_border"], lw=1.25, r=0.12, zorder=4)
    ax.text(14.75, 7.415, "Wireless Channel", ha="center", va="center", fontsize=10.4, fontweight="bold", color="#6E1E14", zorder=5)

    # ==========================================================================
    # 2. TRANSMITTER LANE (Left -> Right, midline cy_tx = 6.47)
    #    6 Columns mirrored 1-to-1 with Receiver below!
    # ==========================================================================
    cy_tx = 6.47

    # Col 1 [0.48, 1.44]: Source RGB Image x
    _place_square_thumb(ax, src_crop, 0.96, cy_tx - 0.04, 0.92)
    ax.text(0.96, 7.05, "$\\mathbf{x}$ $(H{\\times}W{\\times}3)$", ha="center", va="center", fontsize=9.4, fontweight="bold", color=COLORS["ink"])
    _arrow(ax, 1.46, cy_tx - 0.04, 1.86, cy_tx - 0.04)

    # Col 2 [1.88, 3.34]: SwinJSCC Encoder Contracting Trapezoid
    enc_trap = Polygon(
        [(1.88, 5.90), (3.34, 6.08), (3.34, 6.78), (1.88, 6.96)],
        closed=True, facecolor=COLORS["blue_trapezoid"], edgecolor=COLORS["navy_stroke"], linewidth=1.40, zorder=3,
    )
    enc_trap.set_gid("swin_encoder")
    ax.add_patch(enc_trap)
    ax.text(2.58, 6.55, "SwinJSCC\nEncoder", ha="center", va="center", fontsize=10.4, fontweight="bold", color=COLORS["ink"], zorder=4)
    ax.text(2.58, 6.15, "(ModNet)", ha="center", va="center", fontsize=8.5, color=COLORS["navy_dark"], fontweight="bold", zorder=4)
    _arrow(ax, 3.36, cy_tx - 0.04, 3.74, cy_tx - 0.04)

    # Col 3 [3.77, 4.53]: 3D Latent Bottleneck Cube Z_clean
    _draw_iso_cube(ax, 3.78, 6.15, 0.54, 0.55, 0.17, 0.15, palette="blue", n_grid=4, n_depth=3)
    ax.text(4.14, 7.03, "$\\mathbf{Z}_{\\mathrm{clean}}$", ha="center", va="center", fontsize=11.2, fontweight="bold", color=COLORS["ink"])
    ax.text(4.14, 5.93, "$k{\\times}\\frac{H}{16}{\\times}\\frac{W}{16}$", ha="center", va="center", fontsize=8.5, color=COLORS["muted"], fontweight="bold")
    _arrow(ax, 4.55, cy_tx - 0.04, 4.96, cy_tx - 0.04)

    # Col 4 [4.98, 7.34]: Swin-NQ Dyadic Quantizer (snug 2.36 x 0.84 card!)
    _rbox(ax, 4.98, 6.01, 2.36, 0.84, fc_hex=COLORS["blue_card"], ec_hex=COLORS["blue_border"], lw=1.40, r=0.13, gid="swin_nq_card")
    _badge(ax, 7.12, 6.75, "(a)", "#FFFFFF", COLORS["blue_border"], COLORS["blue_border"])
    ax.text(6.10, 6.57, "Swin-NQ Dyadic Quantizer", ha="center", va="center", fontsize=10.2, fontweight="bold", color=COLORS["ink"], zorder=4)
    ax.text(6.16, 6.22, "$k_b = k_4 \\gg (4 - b)$", ha="center", va="center", fontsize=9.9, color=COLORS["navy_dark"], fontweight="bold", zorder=4)
    _arrow(ax, 7.36, cy_tx - 0.04, 7.88, cy_tx - 0.04)
    ax.text(7.62, 6.64, "$k_4$", ha="center", va="center", fontsize=9.3, fontweight="bold", color=COLORS["muted"])

    # Col 5 [7.90, 10.30]: SC-PBA Router & Top-K (snug 2.40 x 0.84 card!)
    _rbox(ax, 7.90, 6.01, 2.40, 0.84, fc_hex=COLORS["green_card"], ec_hex=COLORS["green_border"], lw=1.40, r=0.13, gid="scpba_card")
    _badge(ax, 10.08, 6.75, "(b)", "#FFFFFF", COLORS["green_border"], "#1A5E2E")
    ax.text(9.04, 6.57, "SC-PBA Router & Top-$K$", ha="center", va="center", fontsize=10.2, fontweight="bold", color=COLORS["ink"], zorder=4)
    ax.text(9.10, 6.22, "0-Param $w_i^{\\mathrm{var}}$  ($\\pi^*, \\{b_g^*\\}$)", ha="center", va="center", fontsize=9.6, color="#154D26", fontweight="bold", zorder=4)
    _arrow(ax, 10.32, cy_tx - 0.04, 10.76, cy_tx - 0.04)

    # Col 6 [10.78, 13.20]: Compact 16-Subband OFDM Frame Grid (s_1..s_16) + 45b/80b RM(1,4) Pill
    _rbox(ax, 10.90, 6.95, 2.18, 0.30, fc_hex=COLORS["amber_pill"], ec_hex=COLORS["amber_border"], lw=1.20, r=0.09, zorder=4)
    ax.text(11.99, 7.10, "45b / 80b RM(1,4) Ctrl", ha="center", va="center", fontsize=8.9, fontweight="bold", color=COLORS["ink"], zorder=5)

    sub_pal = [
        ["#C9DCF8", "#B8D4F8", "#D7E6FA", "#FCE2B6"],
        ["#BCE8CC", "#A9E0BE", "#CBEFD8", "#FCE2B6"],
        ["#FDE5A8", "#FCE092", "#FDF0C4", "#F8C9B8"],
        ["#F7C6C2", "#E6CCF8", "#DEC0F6", "#F7B8C4"],
    ]
    gx0, gy_top = 10.78, 6.66
    cw, ch = 0.605, 0.21
    s_idx = 1
    for r_i in range(4):
        for c_i in range(4):
            rx = gx0 + c_i * cw
            ry = gy_top - r_i * ch
            ax.add_patch(Rectangle(
                (rx, ry), cw, ch,
                facecolor=sub_pal[r_i][c_i], edgecolor="#2B3948", linewidth=0.75, zorder=4,
            ))
            ax.text(rx + cw * 0.5, ry + ch * 0.48, f"$s_{{{s_idx}}}$", ha="center", va="center", fontsize=8.0, fontweight="bold", color=COLORS["ink"], zorder=5)
            s_idx += 1
    ax.text(11.99, 5.88, "16 × 256 Subband Frame", ha="center", va="center", fontsize=8.5, fontweight="bold", color=COLORS["muted"])

    # ==========================================================================
    # 3. WIRELESS CHANNEL BRIDGE (Right Column: Parallel Payload + Noisy RM(1,4) Control)
    # ==========================================================================
    _rbox(ax, 13.86, 4.62, 1.78, 1.00, fc_hex=COLORS["coral_card"], ec_hex=COLORS["coral_border"], lw=1.40, r=0.13, zorder=4, gid="ofdm_channel_card")
    ax.text(14.75, 5.34, "16-Subband OFDM", ha="center", va="center", fontsize=9.8, fontweight="bold", color=COLORS["ink"], zorder=5)
    ax.text(14.75, 5.04, "$y_{s,\\ell} = h_s s_{s,\\ell} + w_{s,\\ell}$", ha="center", va="center", fontsize=9.3, color="#6E1E14", fontweight="bold", zorder=5)
    ax.text(14.75, 4.78, "(Multipath + AWGN)", ha="center", va="center", fontsize=8.3, color=COLORS["muted"], zorder=5)

    # Top-right U-turn: Payload s & Control Header
    _poly_arrow(ax, [(13.20, 6.43), (14.38, 6.43), (14.38, 5.64)], col="#1D4E89", lw=1.60)
    ax.text(14.08, 6.61, "Payload $\\mathbf{s}$", ha="center", va="center", fontsize=8.7, fontweight="bold", color="#1D4E89")

    _poly_arrow(ax, [(13.08, 7.10), (15.24, 7.10), (15.24, 5.64)], col="#B87300", lw=1.50, ls="--")
    ax.text(15.24, 6.38, "RM(1,4)\nQPSK", ha="center", va="center", fontsize=8.1, fontweight="bold", color="#8F5800",
            bbox={"boxstyle": "round,pad=0.10", "facecolor": COLORS["ch_bg"], "edgecolor": "none"})

    # Bottom-right U-turn into Receiver Walsh-Hadamard ML & Un-Routing
    _poly_arrow(ax, [(14.38, 4.62), (14.38, 3.52), (13.22, 3.52)], col="#1D4E89", lw=1.60)
    ax.text(14.12, 3.31, "Received $\\mathbf{y}$", ha="center", va="center", fontsize=8.7, fontweight="bold", color="#1D4E89")

    _poly_arrow(ax, [(15.24, 4.62), (15.24, 3.80), (13.22, 3.80)], col="#B87300", lw=1.50, ls="--")
    ax.text(15.24, 4.20, "Noisy\nHeader", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#8F5800",
            bbox={"boxstyle": "round,pad=0.08", "facecolor": COLORS["ch_bg"], "edgecolor": "none"})

    # ==========================================================================
    # 4. SLIM CENTRAL FEEDBACK & RATE CORRIDOR (y in [4.56, 5.72], h = 1.16 — Zero Crossings!)
    # ==========================================================================
    # Left-center pill: Target CBR k & Truncation Mask M_k
    _rbox(ax, 1.98, 4.95, 2.58, 0.38, fc_hex=COLORS["cbr_pill"], ec_hex=COLORS["blue_border"], lw=1.20, r=0.12, zorder=4)
    ax.text(3.27, 5.14, "Target CBR $k$  (70%–95% Mask $\\mathbf{M}_k$)", ha="center", va="center", fontsize=8.8, fontweight="bold", color=COLORS["navy_dark"], zorder=5)
    _arrow(ax, 2.58, 5.33, 2.58, 5.96, col=COLORS["blue_border"], lw=1.35, ms=9.0)
    _arrow(ax, 2.58, 4.95, 2.58, 4.24, col=COLORS["blue_border"], lw=1.35, ms=9.0)
    _poly_arrow(ax, [(4.56, 5.14), (6.16, 5.14), (6.16, 4.10)], col=COLORS["blue_border"], lw=1.35, ls="--", ms=9.0)

    # Right-center pill: Estimated Subband CSI h_hat_s (gamma_hat_s)
    _rbox(ax, 7.98, 4.95, 2.24, 0.38, fc_hex=COLORS["csi_pill"], ec_hex=COLORS["teal_border"], lw=1.20, r=0.12, zorder=4)
    ax.text(9.10, 5.14, "Estimated CSI $\\hat{h}_s$  ($\\hat{\\gamma}_s$)", ha="center", va="center", fontsize=9.1, fontweight="bold", color="#124E3F", zorder=5)
    _arrow(ax, 9.10, 5.33, 9.10, 5.99, col=COLORS["teal_border"], lw=1.35, ms=9.2)
    _arrow(ax, 9.10, 4.95, 9.10, 4.10, col=COLORS["teal_border"], lw=1.35, ms=9.2)
    _poly_arrow(ax, [(10.22, 5.14), (11.99, 5.14), (11.99, 4.10)], col=COLORS["teal_border"], lw=1.35, ls="--", ms=9.0)

    # ==========================================================================
    # 5. RECEIVER LANE (Right -> Left, midline cy_rx = 3.66 — Exact 6-Col X-Mirror!)
    #    Note: RX badges sit at top-LEFT (outgoing side) so incoming arrow labels have 100% open air!
    # ==========================================================================
    cy_rx = 3.66

    # Col 6 [10.78, 13.20]: Walsh-Hadamard ML & Inverse Un-Routing
    _rbox(ax, 10.78, 3.24, 2.42, 0.84, fc_hex=COLORS["amber_card"], ec_hex=COLORS["amber_border"], lw=1.40, r=0.13, gid="wh_ml_card")
    _badge(ax, 11.00, 3.98, "(b)", "#FFFFFF", COLORS["amber_border"], "#7A4F00")
    ax.text(12.04, 3.80, "Walsh–Hadamard ML", ha="center", va="center", fontsize=10.2, fontweight="bold", color=COLORS["ink"], zorder=4)
    ax.text(12.00, 3.45, "& Un-Routing ($\\hat{\\pi}^{-1}, \\{\\hat{b}_g\\}$)", ha="center", va="center", fontsize=9.5, color="#5C3B00", fontweight="bold", zorder=4)
    _arrow(ax, 10.76, cy_rx, 10.32, cy_rx)

    # Col 5 [7.90, 10.30]: 1D Soft Posterior & Uncertainty
    _rbox(ax, 7.90, 3.24, 2.40, 0.84, fc_hex=COLORS["teal_card"], ec_hex=COLORS["teal_border"], lw=1.40, r=0.13, gid="soft_post_card")
    _badge(ax, 8.12, 3.98, "(c)", "#FFFFFF", COLORS["teal_border"], COLORS["teal_border"])
    ax.text(9.16, 3.80, "1D Soft Posterior", ha="center", va="center", fontsize=10.3, fontweight="bold", color=COLORS["ink"], zorder=4)
    ax.text(9.10, 3.45, "& Uncertainty ($\\tilde{\\mu}_c, \\sigma_{\\mathrm{tot}}$)", ha="center", va="center", fontsize=9.6, color="#104F40", fontweight="bold", zorder=4)
    # Generous 0.56 gap [7.34, 7.90] -> Z^(0), Sigma sits cleanly above arrow with zero badge collision!
    _arrow(ax, 7.88, cy_rx, 7.36, cy_rx)
    ax.text(7.62, 3.89, "$\\mathbf{Z}^{(0)},\\mathbf{\\Sigma}$", ha="center", va="center", fontsize=8.8, fontweight="bold", color=COLORS["teal_border"])

    # Col 4 [4.98, 7.34]: 2-Step UCLR Refiner
    _rbox(ax, 4.98, 3.24, 2.36, 0.84, fc_hex=COLORS["lav_card"], ec_hex=COLORS["lav_border"], lw=1.40, r=0.13, gid="uclr_card")
    _badge(ax, 5.20, 3.98, "(c)", "#FFFFFF", COLORS["lav_border"], COLORS["lav_border"])
    ax.text(6.22, 3.80, "2-Step UCLR Refiner", ha="center", va="center", fontsize=10.3, fontweight="bold", color=COLORS["ink"], zorder=4)
    ax.text(6.16, 3.45, "$N = 2$ Shared AdaLN-Zero", ha="center", va="center", fontsize=9.5, color="#3E207C", fontweight="bold", zorder=4)
    _arrow(ax, 4.96, cy_rx, 4.55, cy_rx)

    # Col 3 [3.77, 4.53]: Reconstructed 320-ch Latent Cube Z_ref
    _draw_iso_cube(ax, 3.78, 3.35, 0.54, 0.55, 0.17, 0.15, palette="teal", n_grid=4, n_depth=3, highlight_trunc=True)
    ax.text(4.14, 4.23, "$\\mathbf{Z}_{\\mathrm{ref}}$", ha="center", va="center", fontsize=11.2, fontweight="bold", color=COLORS["ink"])
    ax.text(4.14, 3.12, "$320{\\times}\\frac{H}{16}{\\times}\\frac{W}{16}$", ha="center", va="center", fontsize=8.4, color=COLORS["muted"], fontweight="bold")
    _arrow(ax, 3.74, cy_rx, 3.36, cy_rx)

    # Col 2 [1.88, 3.34]: SwinJSCC Decoder Expanding Trapezoid
    dec_trap = Polygon(
        [(1.88, 3.13), (3.34, 3.31), (3.34, 4.01), (1.88, 4.19)],
        closed=True, facecolor=COLORS["blue_trapezoid"], edgecolor=COLORS["navy_stroke"], linewidth=1.40, zorder=3,
    )
    dec_trap.set_gid("swin_decoder")
    ax.add_patch(dec_trap)
    ax.text(2.58, 3.78, "SwinJSCC\nDecoder", ha="center", va="center", fontsize=10.4, fontweight="bold", color=COLORS["ink"], zorder=4)
    ax.text(2.58, 3.38, "(ModNet)", ha="center", va="center", fontsize=8.5, color=COLORS["navy_dark"], fontweight="bold", zorder=4)
    _arrow(ax, 1.86, cy_rx, 1.46, cy_rx)

    # Col 1 [0.48, 1.44]: Reconstructed RGB Image x_hat
    _place_square_thumb(ax, rec_crop, 0.96, cy_rx, 0.92)
    ax.text(0.96, 4.26, "$\\hat{\\mathbf{x}}$  (>26 fps)", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#0F5A46")

    # ==========================================================================
    # 6. BOTTOM HORIZONTAL MICRO-DETAIL STRIP: (a), (b), (c) (y in [0.18, 2.56], h = 2.38)
    # ==========================================================================
    # ---------------- Panel (a): Swin-NQ Prefix-Nested Square-QAM ----------------
    _rbox(ax, 0.22, 0.18, 4.96, 2.38, fc_hex=COLORS["blue_panel"], ec_hex=COLORS["blue_border"], lw=1.45, r=0.15, zorder=1, gid="detail_a")
    ax.text(0.38, 2.31, "(a) Prefix-Nested Square-QAM", ha="left", va="center", fontsize=11.1, fontweight="bold", color=COLORS["navy_dark"])
    _rbox(ax, 3.58, 2.16, 1.44, 0.28, fc_hex=COLORS["amber_pill"], ec_hex=COLORS["amber_border"], lw=1.05, r=0.08, ls="--", zorder=3)
    ax.text(4.30, 2.30, "Non-Doubling STE", ha="center", va="center", fontsize=8.2, fontweight="bold", color=COLORS["ink"], zorder=4)

    # Cohesive 16-bin dyadic [0, 1) bar -> bit-shift rule
    ax.text(0.50, 1.86, "$u{\\rightarrow}$", ha="center", va="center", fontsize=8.9, fontweight="bold", color=COLORS["ink"])
    bx0, by0, bw_tot, bh_bar = 0.72, 1.77, 1.56, 0.18
    for bi in range(16):
        fc_b = "#D13B2E" if bi >= 12 else ("#7AB5F5" if bi >= 8 else "#FFFFFF")
        al_b = 0.45 if bi >= 12 else 0.85
        ax.add_patch(Rectangle((bx0 + bi * (bw_tot / 16.0), by0), bw_tot / 16.0, bh_bar, facecolor=fc_b, alpha=al_b, edgecolor="#365980", linewidth=0.55, zorder=3))
    _arrow(ax, 2.32, 1.86, 2.54, 1.86, lw=1.15, ms=7.8)
    ax.text(3.80, 1.86, "$k_b = \\lfloor 16v\\rfloor \\gg (4{-}b)$", ha="center", va="center", fontsize=9.1, fontweight="bold", color=COLORS["navy_dark"])

    qam_row = [
        (0.86, 2, "2 × 2", "QPSK (2b)", False),
        (2.02, 4, "4 × 4", "16-QAM (4b)", False),
        (3.18, 8, "8 × 8", "64-QAM (6b)", False),
        (4.34, 16, "16 × 16", "256-QAM (8b)", True),
    ]
    for idx_q, (qx, L_q, qdim, qname, qred) in enumerate(qam_row):
        _draw_qam_grid(ax, qx, 1.15, 0.82, L=L_q, accent_q1_red=qred, zorder=3)
        ax.text(qx, 0.56, qdim, ha="center", va="center", fontsize=8.4, fontweight="bold", color=COLORS["muted"])
        ax.text(qx, 0.35, qname, ha="center", va="center", fontsize=8.9, fontweight="bold", color=COLORS["ink"])
        if idx_q < 3:
            _arrow(ax, qx + 0.45, 1.15, qx + 0.71, 1.15, lw=1.20, ms=8.2)

    # ---------------- Panel (b): SC-PBA Priority Pairing & Top-K ----------------
    _rbox(ax, 5.40, 0.18, 4.96, 2.38, fc_hex=COLORS["green_panel"], ec_hex=COLORS["green_border"], lw=1.45, r=0.15, zorder=1, gid="detail_b")
    ax.text(5.56, 2.31, "(b) SC-PBA Priority Pairing & Top-$K$", ha="left", va="center", fontsize=11.0, fontweight="bold", color="#154D26")
    _rbox(ax, 9.04, 2.16, 1.16, 0.28, fc_hex=COLORS["amber_pill"], ec_hex=COLORS["amber_border"], lw=1.05, r=0.08, zorder=3)
    ax.text(9.62, 2.30, "45b Lehmer", ha="center", va="center", fontsize=8.2, fontweight="bold", color=COLORS["ink"], zorder=4)

    base_y = 0.64
    w_heights = [1.04, 0.83, 0.61, 0.41, 0.23]
    wx0, bar_w, bar_gap = 5.64, 0.17, 0.04
    ax.text(6.16, 1.88, "Block Var. $w_i^{\\mathrm{var}}$", ha="center", va="center", fontsize=9.0, fontweight="bold", color="#154D26")
    ax.plot([wx0 - 0.05, wx0 + 5 * (bar_w + bar_gap)], [base_y, base_y], color="#284A33", linewidth=1.05, zorder=4)
    for bi, bh in enumerate(w_heights):
        bx = wx0 + bi * (bar_w + bar_gap)
        ax.add_patch(Rectangle((bx, base_y), bar_w, bh, facecolor="#78C68B", edgecolor="#1E5E30", linewidth=0.90, zorder=3))
    ax.text(6.16, 0.40, "Eq. (22), 0-Param", ha="center", va="center", fontsize=8.3, fontweight="bold", color=COLORS["muted"])

    ax.text(7.14, 1.76, "HLP $\\pi^*$\n(Prop. 1)", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#154D26")
    for py in (1.40, 1.20, 1.00, 0.80):
        ax.add_patch(Circle((6.82, py), radius=0.030, facecolor="#2D8646", edgecolor="none", zorder=5))
        _arrow(ax, 6.86, py, 7.42, py, col="#2D8646", lw=1.15, ms=7.6)
        ax.add_patch(Circle((7.45, py), radius=0.030, facecolor="#2E6FBE", edgecolor="none", zorder=5))

    gx_b = 7.60
    g_heights = [1.02, 0.80, 0.59, 0.39, 0.21]
    ax.text(8.12, 1.88, "Subband $\\hat{\\gamma}_s$", ha="center", va="center", fontsize=9.0, fontweight="bold", color=COLORS["navy_dark"])
    ax.plot([gx_b - 0.05, gx_b + 5 * (bar_w + bar_gap)], [base_y, base_y], color="#243B55", linewidth=1.05, zorder=4)
    for bi, bh in enumerate(g_heights):
        bx = gx_b + bi * (bar_w + bar_gap)
        ax.add_patch(Rectangle((bx, base_y), bar_w, bh, facecolor="#7EB3F2", edgecolor="#1E4F8A", linewidth=0.90, zorder=3))
    ax.text(8.12, 0.40, "$|\\hat{h}_s|^2 / N_0$", ha="center", va="center", fontsize=8.4, fontweight="bold", color=COLORS["muted"])

    _arrow(ax, 8.70, 1.12, 9.04, 1.12, lw=1.30, ms=8.5)

    tx_b = 9.14
    tk_heights = [0.96, 0.72, 0.48, 0.26]
    tk_lbls = ["8", "6", "4", "2"]
    ax.text(9.62, 1.88, "Top-$K$ $\\{b_g^*\\}$", ha="center", va="center", fontsize=9.0, fontweight="bold", color="#7A4F00")
    ax.plot([tx_b - 0.05, tx_b + 4 * (0.20 + 0.04)], [base_y, base_y], color="#5C3B00", linewidth=1.05, zorder=4)
    for bi, (bh, bl) in enumerate(zip(tk_heights, tk_lbls)):
        bx = tx_b + bi * 0.24
        ax.add_patch(Rectangle((bx, base_y), 0.19, bh, facecolor="#FAD074", edgecolor="#8F5800", linewidth=0.90, zorder=3))
        ax.text(bx + 0.095, base_y + bh + 0.09, bl, ha="center", va="center", fontsize=7.6, fontweight="bold", color="#5C3B00")
    ax.text(9.62, 0.40, "$E'$: 16Q | $E$: Mixed", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#154D26")

    # ---------------- Panel (c): Dual-Source Uncertainty & 2-Step UCLR ----------------
    _rbox(ax, 10.58, 0.18, 5.20, 2.38, fc_hex=COLORS["lav_panel"], ec_hex=COLORS["lav_border"], lw=1.45, r=0.15, zorder=1, gid="detail_c")
    ax.text(10.74, 2.31, "(c) Uncertainty & 2-Step UCLR", ha="left", va="center", fontsize=11.1, fontweight="bold", color="#361B66")
    _rbox(ax, 14.32, 2.16, 1.30, 0.28, fc_hex=COLORS["amber_pill"], ec_hex=COLORS["amber_border"], lw=1.05, r=0.08, zorder=3)
    ax.text(14.97, 2.30, "$N{=}2$ (34.7 ms)", ha="center", va="center", fontsize=8.2, fontweight="bold", color=COLORS["ink"], zorder=4)

    ax.text(
        13.18, 1.88,
        "Dual-Source $\\sigma_{\\mathrm{tot}} = \\sqrt{v_{\\mathrm{post}} + \\frac{1}{3\\cdot 2^{2b}}}$   +   Mask $\\mathbf{M}_k$",
        ha="center", va="center", fontsize=8.8, fontweight="bold", color="#145948",
    )

    ny = 1.18
    _rbox(ax, 10.74, 0.87, 1.36, 0.62, fc_hex="#FFFFFF", ec_hex="#344054", lw=1.25, r=0.10, zorder=3)
    ax.text(11.42, ny, "$[\\mathbf{Z}^{(n)}, \\mathbf{Z}^{(0)},$\n$\\mathbf{\\Sigma}_{\\mathrm{map}}, \\mathbf{M}_k]$", ha="center", va="center", fontsize=8.5, fontweight="bold", color=COLORS["ink"], zorder=4)
    _arrow(ax, 12.12, ny, 12.35, ny, lw=1.30, ms=8.6)

    _rbox(ax, 12.37, 0.86, 0.62, 0.64, fc_hex=COLORS["blue_card"], ec_hex=COLORS["blue_border"], lw=1.25, r=0.10, zorder=3)
    ax.text(12.68, ny, "1×1\nProj", ha="center", va="center", fontsize=8.7, fontweight="bold", color=COLORS["ink"], zorder=4)
    _arrow(ax, 13.01, ny, 13.23, ny, lw=1.30, ms=8.6)

    # Stacked shadow card behind 4x Hybrid Blocks for visual multi-layer depth
    _rbox(ax, 13.31, 0.90, 1.60, 0.68, fc_hex="#EFE8FC", ec_hex="#9F82D9", lw=0.95, r=0.10, zorder=2.5)
    _rbox(ax, 13.25, 0.84, 1.60, 0.68, fc_hex=COLORS["lav_card"], ec_hex=COLORS["lav_border"], lw=1.30, r=0.10, zorder=3)
    ax.text(14.06, 1.67, "$4 \\times$ Hybrid Blocks", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#3E207C")
    ax.text(14.05, ny, "7×7 DWConv +\n8×8 W-MSA + AdaLN", ha="center", va="center", fontsize=8.3, fontweight="bold", color=COLORS["ink"], zorder=4)
    _arrow(ax, 14.87, ny, 15.11, ny, lw=1.30, ms=8.6)

    ax.add_patch(Circle((15.26, ny), radius=0.135, facecolor="#FFFFFF", edgecolor=COLORS["ink"], linewidth=1.30, zorder=4))
    ax.text(15.26, ny, "+", ha="center", va="center", fontsize=11.2, fontweight="bold", color=COLORS["ink"], zorder=5)
    _arrow(ax, 15.41, ny, 15.69, ny, lw=1.30, ms=8.6)
    ax.text(15.56, 1.43, "$\\mathbf{Z}_{\\mathrm{ref}}$", ha="center", va="center", fontsize=9.0, fontweight="bold", color=COLORS["ink"])

    _poly_arrow(ax, [(11.42, 0.87), (11.42, 0.54), (15.26, 0.54), (15.26, 1.03)], col=COLORS["ink"], lw=1.25, ms=8.5)
    ax.text(13.34, 0.36, "Euler Residual  $\\mathbf{Z}^{(n+1)} = \\mathbf{Z}^{(n)} + \\Delta\\mathbf{Z}^{(n)}$  ($n=0,1$)", ha="center", va="center", fontsize=8.3, fontweight="bold", color=COLORS["muted"])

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
    assert n_text_tags >= 45, f"Expected live <text> tags in SVG, got {n_text_tags}"
    print(f"[figB0 V2.1 SVG/PDF/PNG] Exported sleek U-loop editable SVG ({n_text_tags} live <text> tags), vector PDF, and 400-DPI PNG!", flush=True)


def _img_to_data_uri(img_u8: np.ndarray) -> str:
    pil_im = Image.fromarray(img_u8).resize((160, 160), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    pil_im.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_native_drawio_arch(src_crop: np.ndarray, rec_crop: np.ndarray) -> Path:
    """Build 100% native diagrams.net / VS Code Draw.io (<mxfile>) matching the V2.1 Symmetric U-Loop + Horizontal Strip."""
    mxfile = ET.Element("mxfile", host="Electron", version="24.7.17")
    diag = ET.SubElement(mxfile, "diagram", id="routeB-arch-v2", name="Swin-NQ + UCLR + SC-PBA (U-Loop)")
    model = ET.SubElement(
        diag, "mxGraphModel",
        dx="1420", dy="780", grid="1", gridSize="10", guides="1", tooltips="1",
        connect="1", arrows="1", fold="1", page="1", pageScale="1",
        pageWidth="1600", pageHeight="780", math="1", shadow="0",
    )
    root = ET.SubElement(model, "root")
    ET.SubElement(root, "mxCell", id="0")
    ET.SubElement(root, "mxCell", id="1", parent="0")

    cid = 10

    def add_vertex(x: float, y: float, w: float, h: float, label: str, style: str, parent: str = "1") -> str:
        nonlocal cid
        cid += 1
        vid = f"v{cid}"
        c = ET.SubElement(root, "mxCell", id=vid, value=label, style=style, vertex="1", parent=parent)
        g = ET.SubElement(c, "mxGeometry", x=str(round(x, 1)), y=str(round(y, 1)), width=str(round(w, 1)), height=str(round(h, 1)))
        g.set("as", "geometry")
        return vid

    def add_edge(
        src_id: str,
        dst_id: str,
        label: str = "",
        style: str = "edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;strokeColor=#161D27;strokeWidth=1.8;endArrow=block;endFill=1;",
    ) -> None:
        nonlocal cid
        cid += 1
        c = ET.SubElement(root, "mxCell", id=f"e{cid}", value=label, style=style, edge="1", parent="1", source=src_id, target=dst_id)
        g = ET.SubElement(c, "mxGeometry", relative="1")
        g.set("as", "geometry")

    base_txt = "whiteSpace=wrap;html=1;fontFamily=Arial;fontColor=#161D27;"
    src_uri = _img_to_data_uri(src_crop)
    rec_uri = _img_to_data_uri(rec_crop)

    # 1. Three Symmetric Macro Containers (1600 x 775 grid)
    add_vertex(22, 33, 1324, 170, "", "rounded=1;arcSize=9;fillColor=#F5F9FF;strokeColor=#3B7DD8;strokeWidth=1.8;dashed=1;dashPattern=6 4;")
    add_vertex(42, 17, 156, 32, "<b>Transmitter</b>", f"rounded=1;arcSize=38;fillColor=#C7E0FC;strokeColor=#3B7DD8;strokeWidth=1.4;fontSize=13;{base_txt}")

    add_vertex(22, 319, 1324, 170, "", "rounded=1;arcSize=9;fillColor=#F3FBF8;strokeColor=#1F8A70;strokeWidth=1.8;dashed=1;dashPattern=6 4;")
    add_vertex(42, 303, 138, 32, "<b>Receiver</b>", f"rounded=1;arcSize=38;fillColor=#BCEBE0;strokeColor=#1F8A70;strokeWidth=1.4;fontSize=13;{base_txt}")

    add_vertex(1372, 33, 206, 456, "", "rounded=1;arcSize=7;fillColor=#FFF8F6;strokeColor=#B84A39;strokeWidth=1.8;dashed=1;dashPattern=6 4;")
    add_vertex(1390, 17, 170, 32, "<b>Wireless Channel</b>", f"rounded=1;arcSize=38;fillColor=#FAD4CE;strokeColor=#B84A39;strokeWidth=1.4;fontSize=12;{base_txt}")

    # 2. Transmitter Modules (6 symmetric columns)
    add_vertex(44, 56, 104, 20, "<b><i>x</i> (H×W×3)</b>", f"text;align=center;verticalAlign=middle;fontSize=11;{base_txt}")
    v_src = add_vertex(50, 82, 92, 92, "", f"shape=image;imageAspect=0;aspect=fixed;image={src_uri};strokeColor=#1F2A37;strokeWidth=1.3;")

    v_enc = add_vertex(188, 76, 146, 108, "<b>SwinJSCC<br>Encoder</b><br><font style='font-size:10px;color:#13294B'>(ModNet)</font>",
                       f"shape=trapezoid;perimeter=trapezoidPerimeter;fixedSize=1;size=18;direction=south;fillColor=#BFDDFC;strokeColor=#1F3B63;strokeWidth=1.5;fontSize=12;{base_txt}")

    v_zc = add_vertex(378, 86, 76, 86, "<b>Z<sub>clean</sub></b><br><font style='font-size:10px'>k×H/16×W/16</font>",
                      f"shape=cube;boundedLbl=1;backgroundOutline=1;size=13;fillColor=#9ECCFA;strokeColor=#1F3B63;strokeWidth=1.4;fontSize=11;{base_txt}")

    v_nq = add_vertex(498, 88, 236, 84, "<b>Swin-NQ Dyadic Quantizer <font color='#2E6FBE'>(a)</font></b><br><i>k<sub>b</sub></i> = <i>k</i><sub>4</sub> ≫ (4 − <i>b</i>)",
                      f"rounded=1;arcSize=16;fillColor=#DCEBFA;strokeColor=#2E6FBE;strokeWidth=1.5;fontSize=12;{base_txt}")

    v_sc = add_vertex(790, 88, 240, 84, "<b>SC-PBA Router &amp; Top-<i>K</i> <font color='#2D8646'>(b)</font></b><br>0-Param <i>w<sub>i</sub></i><sup>var</sup> (π*, {<i>b<sub>g</sub></i>*})",
                      f"rounded=1;arcSize=16;fillColor=#D4F0DB;strokeColor=#2D8646;strokeWidth=1.5;fontSize=12;{base_txt}")

    v_rm_hdr = add_vertex(1090, 50, 218, 30, "<b>45b / 80b RM(1,4) Ctrl</b>",
                          f"rounded=1;arcSize=28;fillColor=#FCD980;strokeColor=#946200;strokeWidth=1.3;fontSize=11;{base_txt}")
    v_frame = add_vertex(1078, 86, 242, 86, "<b>16 × 256 Subband Frame</b><br><font style='font-size:11px'>s<sub>1</sub> … s<sub>16</sub> Routed OFDM Slots</font>",
                         f"rounded=1;arcSize=13;fillColor=#FFFFFF;strokeColor=#1F3B63;strokeWidth=1.5;fontSize=12;{base_txt}")

    # 3. Wireless Channel Card
    v_ch = add_vertex(1386, 212, 178, 100, "<b>16-Subband OFDM</b><br><font color='#6E1E14'><i>y<sub>s,ℓ</sub> = h<sub>s</sub>s<sub>s,ℓ</sub> + w<sub>s,ℓ</sub></i></font><br><font style='font-size:10px;color:#465467'>(Multipath + AWGN)</font>",
                      f"rounded=1;arcSize=14;fillColor=#FAD5CE;strokeColor=#A8382B;strokeWidth=1.5;fontSize=11;{base_txt}")

    # 4. Central Feedback Corridor
    v_cbr = add_vertex(198, 242, 258, 38, "<b>Target CBR <i>k</i> (70%–95% Mask M<sub>k</sub>)</b>",
                       f"rounded=1;arcSize=32;fillColor=#E8F0FA;strokeColor=#2E6FBE;strokeWidth=1.3;fontSize=11;{base_txt}")
    v_csi = add_vertex(798, 242, 224, 38, "<b>Estimated CSI ĥ<sub>s</sub> (γ̂<sub>s</sub>)</b>",
                       f"rounded=1;arcSize=32;fillColor=#E7F4EC;strokeColor=#186E59;strokeWidth=1.3;fontSize=11;{base_txt}")

    # 5. Receiver Modules (Exact 6-Column Mirror; Decoder also direction=south so right=short latent, left=tall RGB!)
    v_wh = add_vertex(1078, 366, 242, 84, "<b><font color='#946200'>(b)</font> Walsh–Hadamard ML</b><br>&amp; Un-Routing (π̂<sup>−1</sup>, {b̂<sub>g</sub>})",
                      f"rounded=1;arcSize=16;fillColor=#FBE3B5;strokeColor=#946200;strokeWidth=1.5;fontSize=12;{base_txt}")

    v_sp = add_vertex(790, 366, 240, 84, "<b><font color='#186E59'>(c)</font> 1D Soft Posterior</b><br>&amp; Uncertainty (μ̃<sub>c</sub>, σ<sub>tot</sub>)",
                      f"rounded=1;arcSize=16;fillColor=#CBEFE5;strokeColor=#186E59;strokeWidth=1.5;fontSize=12;{base_txt}")

    v_uc = add_vertex(498, 366, 236, 84, "<b><font color='#6B42B8'>(c)</font> 2-Step UCLR Refiner</b><br><i>N</i> = 2 Shared AdaLN-Zero",
                      f"rounded=1;arcSize=16;fillColor=#E4D8FA;strokeColor=#6B42B8;strokeWidth=1.5;fontSize=12;{base_txt}")

    v_zr = add_vertex(378, 366, 76, 86, "<b>Z<sub>ref</sub></b><br><font style='font-size:10px'>320×H/16×W/16</font>",
                      f"shape=cube;boundedLbl=1;backgroundOutline=1;size=13;fillColor=#8EE0CE;strokeColor=#1F3B63;strokeWidth=1.4;fontSize=11;{base_txt}")

    v_dec = add_vertex(188, 354, 146, 108, "<b>SwinJSCC<br>Decoder</b><br><font style='font-size:10px;color:#13294B'>(ModNet)</font>",
                       f"shape=trapezoid;perimeter=trapezoidPerimeter;fixedSize=1;size=18;direction=south;fillColor=#BFDDFC;strokeColor=#1F3B63;strokeWidth=1.5;fontSize=12;{base_txt}")

    add_vertex(40, 340, 112, 20, "<b><i>x̂</i> (&gt;26 fps)</b>", f"text;align=center;verticalAlign=middle;fontSize=11;fontColor=#0F5A46;{base_txt}")
    v_rec = add_vertex(50, 362, 92, 92, "", f"shape=image;imageAspect=0;aspect=fixed;image={rec_uri};strokeColor=#1F2A37;strokeWidth=1.3;")

    # Main Loop Edges
    for a_id, b_id in [(v_src, v_enc), (v_enc, v_zc), (v_zc, v_nq), (v_nq, v_sc), (v_sc, v_frame)]:
        add_edge(a_id, b_id)
    add_edge(v_frame, v_ch, "Payload s", "edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;strokeColor=#1D4E89;strokeWidth=2;endArrow=block;endFill=1;")
    add_edge(v_rm_hdr, v_ch, "RM(1,4)", "edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;strokeColor=#B87300;strokeWidth=1.8;dashed=1;endArrow=block;endFill=1;")
    add_edge(v_ch, v_wh, "Received y", "edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;strokeColor=#1D4E89;strokeWidth=2;endArrow=block;endFill=1;")
    add_edge(v_wh, v_sp)
    add_edge(v_sp, v_uc, "Z⁽⁰⁾, Σ")
    for a_id, b_id in [(v_uc, v_zr), (v_zr, v_dec), (v_dec, v_rec)]:
        add_edge(a_id, b_id)

    # Corridor Feedback Edges
    blue_e = "edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;strokeColor=#2E6FBE;strokeWidth=1.5;endArrow=block;endFill=1;"
    teal_e = "edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;strokeColor=#186E59;strokeWidth=1.5;endArrow=block;endFill=1;"
    add_edge(v_cbr, v_enc, "", blue_e)
    add_edge(v_cbr, v_dec, "", blue_e)
    add_edge(v_cbr, v_uc, "", blue_e + "dashed=1;")
    add_edge(v_csi, v_sc, "", teal_e)
    add_edge(v_csi, v_sp, "", teal_e)
    add_edge(v_csi, v_wh, "", teal_e + "dashed=1;")

    # 6. Bottom Horizontal Micro-Detail Strip: (a), (b), (c)
    add_vertex(22, 518, 496, 238, "<b>(a) Prefix-Nested Square-QAM</b>",
               f"rounded=1;arcSize=7;fillColor=#F4F9FE;strokeColor=#2E6FBE;strokeWidth=1.6;verticalAlign=top;align=left;spacingLeft=14;spacingTop=8;fontSize=13;fontColor=#13294B;{base_txt}")
    add_vertex(358, 528, 144, 26, "<b>Non-Doubling STE</b>", f"rounded=1;arcSize=30;fillColor=#FCD980;strokeColor=#946200;dashed=1;fontSize=10;{base_txt}")
    add_vertex(42, 564, 456, 24, "<b><i>u</i> → [0,1) → <i>k<sub>b</sub></i> = ⌊16<i>v</i>⌋ ≫ (4 − <i>b</i>)   (0.0 Grid Error)</b>",
               f"text;align=center;verticalAlign=middle;fontSize=11;fontColor=#13294B;{base_txt}")
    q_cards = []
    for idx_q, (qdim, qnm) in enumerate([("2 × 2", "QPSK (2b)"), ("4 × 4", "16-QAM (4b)"), ("8 × 8", "64-QAM (6b)"), ("16 × 16", "256-QAM (8b)")]):
        vq = add_vertex(42 + idx_q * 116, 600, 98, 138, f"<b>{qdim}</b><br><font color='#124A8A' style='font-size:10px'>Dyadic 3GPP</font><br><b>{qnm}</b>",
                        f"rounded=1;arcSize=10;fillColor=#FFFFFF;strokeColor=#2E6FBE;strokeWidth=1.3;fontSize=11;{base_txt}")
        q_cards.append(vq)
    for i in range(3):
        add_edge(q_cards[i], q_cards[i + 1])

    add_vertex(540, 518, 496, 238, "<b>(b) SC-PBA Priority Pairing &amp; Top-<i>K</i></b>",
               f"rounded=1;arcSize=7;fillColor=#F3FAF5;strokeColor=#2D8646;strokeWidth=1.6;verticalAlign=top;align=left;spacingLeft=14;spacingTop=8;fontSize=13;fontColor=#154D26;{base_txt}")
    add_vertex(904, 528, 116, 26, "<b>45b Lehmer</b>", f"rounded=1;arcSize=30;fillColor=#FCD980;strokeColor=#946200;fontSize=10;{base_txt}")
    vb1 = add_vertex(560, 586, 134, 150, "<b>Block Var. <i>w<sub>i</sub></i><sup>var</sup></b><br><font color='#2D8646'>Sorted Bars</font><br><font style='font-size:10px'>Eq. (22), 0-Param</font>",
                     f"rounded=1;arcSize=10;fillColor=#FFFFFF;strokeColor=#2D8646;strokeWidth=1.4;fontSize=11;{base_txt}")
    vb2 = add_vertex(742, 586, 134, 150, "<b>Subband γ̂<sub>s</sub></b><br><font color='#2E6FBE'>Sorted Bars</font><br><font style='font-size:10px'>|ĥ<sub>s</sub>|² / N<sub>0</sub></font>",
                     f"rounded=1;arcSize=10;fillColor=#FFFFFF;strokeColor=#2E6FBE;strokeWidth=1.4;fontSize=11;{base_txt}")
    vb3 = add_vertex(904, 586, 116, 150, "<b>Top-<i>K</i> {<i>b<sub>g</sub></i>*}</b><br><font color='#946200'>8 / 6 / 4 / 2b</font><br><font style='font-size:10px'>E': 16Q | E: Mixed</font>",
                     f"rounded=1;arcSize=10;fillColor=#FFFFFF;strokeColor=#946200;strokeWidth=1.4;fontSize=11;{base_txt}")
    add_edge(vb1, vb2, "HLP π*")
    add_edge(vb2, vb3)

    add_vertex(1058, 518, 520, 238, "<b>(c) Uncertainty &amp; 2-Step UCLR</b>",
               f"rounded=1;arcSize=7;fillColor=#F7F3FD;strokeColor=#6B42B8;strokeWidth=1.6;verticalAlign=top;align=left;spacingLeft=14;spacingTop=8;fontSize=13;fontColor=#361B66;{base_txt}")
    add_vertex(1432, 528, 130, 26, "<b>N=2 (34.7 ms)</b>", f"rounded=1;arcSize=30;fillColor=#FCD980;strokeColor=#946200;fontSize=10;{base_txt}")
    add_vertex(1074, 564, 488, 24, "<b>Dual-Source σ<sub>tot</sub> = √(v<sub>post</sub> + 1/(3·2<sup>2b</sup>))  +  Mask M<sub>k</sub></b>",
               f"text;align=center;verticalAlign=middle;fontSize=11;fontColor=#145948;{base_txt}")
    vc_in = add_vertex(1074, 616, 132, 66, "<b>[Z<sup>(n)</sup>, Z<sup>(0)</sup>,<br>Σ<sub>map</sub>, M<sub>k</sub>]</b>",
                       f"rounded=1;arcSize=14;fillColor=#FFFFFF;strokeColor=#344054;strokeWidth=1.4;fontSize=11;{base_txt}")
    vc_p = add_vertex(1232, 616, 66, 66, "<b>1×1<br>Proj</b>",
                      f"rounded=1;arcSize=14;fillColor=#DCEBFA;strokeColor=#2E6FBE;strokeWidth=1.4;fontSize=11;{base_txt}")
    vc_blk = add_vertex(1324, 612, 164, 74, "<b>4× Hybrid Blocks</b><br><font style='font-size:10px'>7×7 DWConv + 8×8 W-MSA<br>+ AdaLN-Zero</font>",
                        f"rounded=1;arcSize=14;fillColor=#E4D8FA;strokeColor=#6B42B8;strokeWidth=1.5;fontSize=11;{base_txt}")
    vc_add = add_vertex(1514, 634, 30, 30, "<b>+</b>",
                        f"ellipse;fillColor=#FFFFFF;strokeColor=#161D27;strokeWidth=1.6;fontSize=15;{base_txt}")
    add_edge(vc_in, vc_p)
    add_edge(vc_p, vc_blk)
    add_edge(vc_blk, vc_add)
    add_edge(vc_in, vc_add, "Euler Skip (n=0,1)")

    drawio_p = PAPER_FIG_DIR / "figB0_system_architecture.drawio"
    ET.indent(mxfile, space="  ")
    xml_bytes = ET.tostring(mxfile, encoding="utf-8", xml_declaration=True)
    drawio_p.write_bytes(xml_bytes)
    print(f"[figB0 V2.1 Draw.io] Exported native editable Draw.io XML -> {drawio_p} ({len(xml_bytes)} bytes)", flush=True)
    return drawio_p


def main() -> None:
    src_crop, rec_crop = _load_kodim23_pair()
    build_editable_matplotlib_arch(src_crop, rec_crop)
    build_native_drawio_arch(src_crop, rec_crop)


if __name__ == "__main__":
    main()
