"""Multi-Format Editable Publication Architecture Diagram Generator for Track A (`Swin-OMA-Flow`).

Grounded in the visual grammar of flagship IEEE TCCN / JSAC / TWC semantic communication papers
(SwinJSCC Fig. 5, RDP-JSCC Fig. 3, Wu et al. DeepJSCC-MIMO Fig. 3, Hua et al. ICL-JSCC Fig. 3)
and our GPT Image visual concept draft (`gpt_image_arch_concept.png`), this script compiles ONE
unified top-down coordinate and circuit specification (`1600 x 936` master canvas) into FIVE
synchronized artifacts:
  1. `figures/figA0_system_architecture.drawio` : Native click-and-drag Draw.io / diagrams.net XML
  2. `figures/figA0_system_architecture.pptx`   : Native editable PowerPoint shapes & text boxes
  3. `figures/figA0_system_architecture.svg`    : Layered vector SVG (`svg.fonttype='none'`, editable text)
  4. `figures/figA0_system_architecture.pdf`    : Crisp Type-42 vector PDF for IEEE `IEEEtran` inclusion
  5. `figures/figA0_system_architecture.png`    : 600-DPI publication raster preview
"""
from __future__ import annotations

import base64
from html import escape as xml_escape
import io
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

from PIL import Image, ImageDraw

THIS_DIR = Path(__file__).resolve().parent
EXP_ROOT = THIS_DIR.parent
FIG_DIR = EXP_ROOT / "figures"
ASSET_DIR = FIG_DIR / "assets"
RES_PATH = EXP_ROOT / "results/results_trackA_phase3_complete.json"

CANVAS_W = 1600.0
CANVAS_H = 936.0


def _ensure_fallback_thumb(path: Path, kind: str) -> bytes:
    if path.exists():
        return path.read_bytes()
    img = Image.new("RGB", (240, 300), (222, 235, 248))
    drw = ImageDraw.Draw(img)
    drw.rectangle([0, 0, 240, 120], fill=(116, 172, 228))
    drw.polygon([(0, 150), (88, 64), (170, 150)], fill=(235, 242, 250))
    drw.polygon([(95, 150), (178, 78), (240, 150)], fill=(210, 224, 238))
    drw.rectangle([0, 150, 240, 300], fill=(196, 178, 156))
    step = 18 if kind != "det" else 24
    for y in range(162, 286, step):
        for x in range(18, 222, step):
            col = (118, 86, 62) if kind != "det" else (148, 126, 108)
            drw.rectangle([x, y, x + 10, y + 12], fill=col)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _load_thumbs(with_array: bool = True) -> dict[str, tuple[bytes, str, Any]]:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    mapping = {
        "src": ASSET_DIR / "kodim08_src.png",
        "det": ASSET_DIR / "kodim08_det_a0.png",
        "perc": ASSET_DIR / "kodim08_perc_a1.png",
    }
    out: dict[str, tuple[bytes, str, Any]] = {}
    for k, p in mapping.items():
        raw = _ensure_fallback_thumb(p, k)
        b64 = base64.b64encode(raw).decode("ascii")
        if with_array:
            import numpy as np
            arr = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))
        else:
            arr = None
        out[k] = (raw, b64, arr)
    return out


def _get_radii(res: dict[str, Any] | None) -> list[float]:
    if res and "learned_probe_geometry" in res:
        vals = res["learned_probe_geometry"].get("radii_per_ring_mean")
        if vals and len(vals) == 4:
            return [float(v) for v in vals]
    return [0.41, 0.78, 1.11, 1.41]


# ==============================================================================
# 1. Master Vector Renderer (`.svg` editable text + `.pdf` Type-42 + `600-DPI .png`)
# ==============================================================================

def render_vector_pdf_svg_png(
    res: dict[str, Any] | None,
    thumbs: dict[str, tuple[bytes, str, Any]],
    svg_path: Path,
    pdf_path: Path,
    png_path: Path,
    extra_png_paths: list[Path] | None = None,
) -> None:
    import numpy as np
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.path import Path as MplPath
    from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, PathPatch, Polygon, Rectangle

    radii = _get_radii(res)
    r_txt = f"$r=[{radii[0]:.2f},\\,{radii[1]:.2f},\\,{radii[2]:.2f},\\,{radii[3]:.2f}]$"

    installed = {f.name for f in font_manager.fontManager.ttflist}
    fam = [f for f in ("Arial", "Helvetica", "Liberation Sans", "DejaVu Sans", "sans-serif") if f in installed or f == "sans-serif"]

    with mpl.rc_context({
        "font.family": fam,
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }):
        # Exact IEEE double-column scaling: 10.0 x 5.85 in (1600 x 936 units -> 160 units/inch; 1 pt = 2.222 units)
        fig = plt.figure(figsize=(10.0, 5.85))
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
        ax.set_xlim(0.0, CANVAS_W)
        ax.set_ylim(0.0, CANVAS_H)
        ax.set_aspect("equal")
        ax.axis("off")

        def Y(yt: float) -> float:
            return CANVAS_H - yt

        def PT(px_size: float) -> float:
            # Convert 1600-px canvas font size to exact physical points on 10.0-in figure (100 px = 0.625 in = 45 pt)
            return px_size * 0.45

        def rbox(
            x: float, yt: float, w: float, h: float,
            *, fill: str = "#FFFFFF", stroke: str = "#173A6A", lw: float = 1.25,
            rx: float = 14.0, ls: str = "-", alpha: float = 1.0, z: int = 3,
            shadow: bool = False,
        ) -> None:
            yb = Y(yt + h)
            if shadow:
                sp = FancyBboxPatch(
                    (x + 1.5, yb - 2.5), w, h,
                    boxstyle=f"round,pad=0.0,rounding_size={rx}",
                    facecolor="#0F294A", edgecolor="none", alpha=0.065, zorder=z - 0.2,
                )
                ax.add_patch(sp)
            p = FancyBboxPatch(
                (x, yb), w, h,
                boxstyle=f"round,pad=0.0,rounding_size={rx}",
                facecolor=fill, edgecolor=stroke, linewidth=lw, linestyle=ls, alpha=alpha, zorder=z,
            )
            ax.add_patch(p)

        def poly(
            pts_top: list[tuple[float, float]],
            *, fill: str = "#D8EAFA", stroke: str = "#1B4F8C", lw: float = 1.25,
            ls: str = "-", alpha: float = 1.0, z: int = 3,
        ) -> None:
            pts = [(px, Y(py)) for px, py in pts_top]
            ec = "none" if stroke == "none" else stroke
            p = Polygon(pts, closed=True, facecolor=fill, edgecolor=ec, linewidth=lw, linestyle=ls, alpha=alpha, joinstyle="round", zorder=z)
            ax.add_patch(p)

        def txt(
            x: float, yt: float, s: str,
            *, size: float = 14.0, weight: str = "normal", col: str = "#1D2733",
            ha: str = "center", va: str = "center", style: str = "normal", z: int = 7,
        ) -> None:
            ax.text(
                x, Y(yt), s,
                fontsize=PT(size), fontweight=weight, fontstyle=style,
                color=col, ha=ha, va=va, zorder=z,
            )

        def seg(
            x1: float, yt1: float, x2: float, yt2: float,
            *, col: str = "#1D2733", lw: float = 1.25, ls: str = "-", z: int = 5,
        ) -> None:
            ax.plot([x1, x2], [Y(yt1), Y(yt2)], color=col, linewidth=lw, linestyle=ls, solid_capstyle="round", zorder=z)

        def route_arrow(
            pts_top: list[tuple[float, float]],
            *, col: str = "#1D2733", lw: float = 1.35, ls: str = "-", arrow: bool = True,
            rad: float = 8.0, z: int = 6,
        ) -> None:
            pts = [(px, Y(py)) for px, py in pts_top]
            if len(pts) == 2 and not arrow:
                ax.plot([pts[0][0], pts[1][0]], [pts[0][1], pts[1][1]], color=col, linewidth=lw, linestyle=ls, zorder=z)
                return
            if len(pts) == 2 and arrow:
                ap = FancyArrowPatch(
                    pts[0], pts[1],
                    arrowstyle="-|>,head_length=4.2,head_width=2.5",
                    color=col, linewidth=lw, linestyle=ls, shrinkA=0.0, shrinkB=0.0, zorder=z,
                )
                ax.add_patch(ap)
                return

            # Build smooth rounded orthogonal path up to near endpoint, then clean arrowhead
            verts: list[tuple[float, float]] = [pts[0]]
            codes: list[int] = [MplPath.MOVETO]
            for i in range(1, len(pts) - 1):
                p0, p1, p2 = pts[i - 1], pts[i], pts[i + 1]
                v1x, v1y = p1[0] - p0[0], p1[1] - p0[1]
                v2x, v2y = p2[0] - p1[0], p2[1] - p1[1]
                l1 = max(math.hypot(v1x, v1y), 1e-6)
                l2 = max(math.hypot(v2x, v2y), 1e-6)
                r = min(rad, l1 * 0.45, l2 * 0.45)
                in_pt = (p1[0] - (v1x / l1) * r, p1[1] - (v1y / l1) * r)
                out_pt = (p1[0] + (v2x / l2) * r, p1[1] + (v2y / l2) * r)
                verts.extend([in_pt, p1, out_pt])
                codes.extend([MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3])

            p_prev, p_end = pts[-2], pts[-1]
            dx_e, dy_e = p_end[0] - p_prev[0], p_end[1] - p_prev[1]
            le = max(math.hypot(dx_e, dy_e), 1e-6)
            trim = 4.0 if arrow else 0.0
            end_line = (p_end[0] - (dx_e / le) * trim, p_end[1] - (dy_e / le) * trim)
            verts.append(end_line)
            codes.append(MplPath.LINETO)

            pp = PathPatch(MplPath(verts, codes), facecolor="none", edgecolor=col, linewidth=lw, linestyle=ls, capstyle="round", zorder=z)
            ax.add_patch(pp)
            if arrow:
                ap = FancyArrowPatch(
                    (p_end[0] - (dx_e / le) * 10.0, p_end[1] - (dy_e / le) * 10.0), p_end,
                    arrowstyle="-|>,head_length=4.2,head_width=2.5",
                    color=col, linewidth=lw, linestyle="-", shrinkA=0.0, shrinkB=0.0, zorder=z + 0.1,
                )
                ax.add_patch(ap)

        def op_node(cx: float, cyt: float, sym: str, *, stroke: str = "#173A6A", fill: str = "#FFFFFF", r: float = 17.5, z: int = 7) -> None:
            c = Circle((cx, Y(cyt)), r, facecolor=fill, edgecolor=stroke, linewidth=1.35, zorder=z)
            ax.add_patch(c)
            txt(cx, cyt, sym, size=19.5, weight="bold", col=stroke, z=z + 1)

        def draw_image_card(x: float, yt: float, w: float, h: float, arr: np.ndarray, *, stroke: str = "#173A6A") -> None:
            rbox(x, yt, w, h, fill="#FFFFFF", stroke=stroke, lw=1.25, rx=3.5, z=3, shadow=True)
            pad = 2.0
            ax.imshow(arr, extent=(x + pad, x + w - pad, Y(yt + h - pad), Y(yt + pad)), aspect="auto", interpolation="lanczos", zorder=4)

        def draw_3d_cube(x: float, yt: float, w: float, h: float, dx: float = 24.0, dy: float = -22.0, *, z: int = 4) -> None:
            mx, my = dx * 0.5, dy * 0.5
            # Rear half: masked (320 - k) latent channels
            poly([(x + mx, yt + my), (x + dx, yt + dy), (x + w + dx, yt + dy), (x + w + mx, yt + my)],
                 fill="#E7ECF2", stroke="#52657A", lw=0.9, z=z)
            poly([(x + w + mx, yt + my), (x + w + dx, yt + dy), (x + w + dx, yt + h + dy), (x + w + mx, yt + h + my)],
                 fill="#CFD8E3", stroke="#52657A", lw=0.9, z=z)
            # Front half: active k transmitted channels
            poly([(x, yt), (x + mx, yt + my), (x + w + mx, yt + my), (x + w, yt)],
                 fill="#B6DCFE", stroke="#1B4F8C", lw=0.95, z=z + 0.1)
            poly([(x + w, yt), (x + w + mx, yt + my), (x + w + mx, yt + h + my), (x + w, yt + h)],
                 fill="#67AAF0", stroke="#1B4F8C", lw=0.95, z=z + 0.1)
            rbox(x, yt, w, h, fill="#8EC5FC", stroke="#1B4F8C", lw=1.1, rx=1.5, z=z + 0.2)
            for frac in (0.333, 0.667):
                gx = x + w * frac
                gy = yt + h * frac
                seg(gx, yt, gx, yt + h, col="#1B4F8C", lw=0.6, z=z + 0.3)
                seg(gx, yt, gx + dx, yt + dy, col="#3B6998", lw=0.55, z=z + 0.3)
                seg(x, gy, x + w, gy, col="#1B4F8C", lw=0.6, z=z + 0.3)
                seg(x + w, gy, x + w + dx, gy + dy, col="#3B6998", lw=0.55, z=z + 0.3)
            for dfrac in (0.25, 0.50, 0.75):
                sx, sy = dx * dfrac, dy * dfrac
                c_sl = "#1B4F8C" if abs(dfrac - 0.50) < 1e-3 else "#4A6B8A"
                lw_sl = 0.9 if abs(dfrac - 0.50) < 1e-3 else 0.55
                seg(x + sx, yt + sy, x + w + sx, yt + sy, col=c_sl, lw=lw_sl, z=z + 0.3)
                seg(x + w + sx, yt + sy, x + w + sx, yt + h + sy, col=c_sl, lw=lw_sl, z=z + 0.3)

        # ======================================================================
        # Layer 1: Top Macro Container & Shaded Zoom-Out Callout Fans
        # ======================================================================
        rbox(18, 42, 1564, 356, fill="#FAFBFD", stroke="#173A6A", lw=1.35, rx=20.0, z=1)

        # Zoom-Out Callout Beams at zorder=2 (cleanly emerging from Frontend & Refiner cards!)
        fan_a = [(1018, 326), (1108, 326), (1092, 404), (780, 454), (28, 454), (994, 404)]
        poly(fan_a, fill="#CBECE6", stroke="none", alpha=0.46, z=2)
        route_arrow([(1018, 326), (994, 404), (28, 454)], col="#18786C", lw=0.95, ls="--", arrow=False, rad=4.0, z=2.2)
        route_arrow([(1108, 326), (1092, 404), (780, 454)], col="#18786C", lw=0.95, ls="--", arrow=False, rad=4.0, z=2.2)

        fan_b = [(1154, 326), (1244, 326), (1264, 404), (1572, 454), (820, 454), (1138, 404)]
        poly(fan_b, fill="#E5D9F8", stroke="none", alpha=0.46, z=2)
        route_arrow([(1154, 326), (1138, 404), (820, 454)], col="#633CA0", lw=0.95, ls="--", arrow=False, rad=4.0, z=2.2)
        route_arrow([(1244, 326), (1264, 404), (1572, 454)], col="#633CA0", lw=0.95, ls="--", arrow=False, rad=4.0, z=2.2)

        # Floating Top Pill Header
        rbox(390, 18, 820, 42, fill="#EDF4FC", stroke="#173A6A", lw=1.35, rx=14.0, z=4, shadow=True)
        txt(800, 39, "End-to-End Swin-OMA-Flow Macro Pipeline (Symbol-Level Multi-Subchannel JSCC)", size=17.0, weight="bold", col="#102C54")

        # ======================================================================
        # Layer 2: Top Macro Pipeline Modules (Left -> Right)
        # ======================================================================
        # 1) Source RGB Image x
        txt(98, 98, "Source RGB", size=14.8, weight="bold")
        txt(98, 120, "Image $\\mathbf{x}$", size=15.0, weight="bold")
        draw_image_card(38, 138, 120, 154, thumbs["src"][2], stroke="#173A6A")
        txt(98, 313, "$3 \\times H \\times W$", size=13.6, col="#2E3B4E")
        route_arrow([(158, 216), (185, 216)], lw=1.45)

        # 2) Contracting Blue Trapezoid: SwinJSCC Encoder E_phi
        poly([(186, 84), (324, 122), (324, 310), (186, 348)], fill="#D8EAFA", stroke="#1B4F8C", lw=1.3, z=3)
        txt(255, 142, "SwinJSCC", size=15.5, weight="bold", col="#102E56")
        txt(255, 165, "Encoder $E_\\phi$", size=15.0, weight="bold", col="#102E56")
        rbox(198, 188, 114, 36, fill="#BDD9F7", stroke="#1B4F8C", lw=0.95, rx=9.5, z=4)
        txt(255, 206, "ModNet($\\gamma_{\\mathrm{nom}}$)", size=12.6, weight="bold", col="#102E56")
        rbox(198, 234, 114, 48, fill="#BDD9F7", stroke="#1B4F8C", lw=0.95, rx=9.5, z=4)
        txt(255, 249, "Nested CBR $\\mathcal{I}_k$", size=12.3, weight="bold", col="#102E56")
        txt(255, 268, "$k \\in \\{32,64,96\\}$", size=11.3, col="#173A6A")
        route_arrow([(324, 216), (351, 216)], lw=1.45)

        # 3) 3D Isometric Cube z_clean
        txt(396, 134, "$\\mathbf{z}_{\\mathrm{clean}}$", size=16.2, weight="bold", col="#102E56")
        draw_3d_cube(354, 180, 62, 76, 24, -22)
        txt(396, 280, "$320 \\times H_s \\times W_s$", size=12.6, col="#2E3B4E")
        txt(396, 299, "(Active $k$ + Masked)", size=11.2, col="#52657A")
        route_arrow([(442, 216), (469, 216)], lw=1.45)

        # 4) White Protocol Card: 16 x 256 Frame X_f
        rbox(470, 74, 336, 298, fill="#FFFFFF", stroke="#173A6A", lw=1.3, rx=16.0, z=3, shadow=True)
        txt(638, 96, "$16 \\times 256$ Frame $\\mathbf{X}_f$  ($\\mathbb{E}[|X|^2]=1$)", size=15.2, weight="bold", col="#102E56")
        seg(486, 113, 790, 113, col="#D4DFEC", lw=0.85, z=4)

        # 4a) Subband-Slot Matrix
        txt(560, 127, "Subband–Slot Matrix", size=12.4, weight="bold")
        txt(560, 142, "(16 subbands $\\times$ 256 slots)", size=11.0, col="#4A5568")
        gx0, gy0, cw, ch = 508.0, 155.0, 14.5, 16.5
        ring_cols = ["#1E8A8A", "#2F72B8", "#E09F00", "#163B6C"]
        payload_row_cols = ["#B8DCFA", "#C4E5F4", "#CEECE4", "#DCEFD0", "#F3EBC4", "#F8D9B8", "#F4C4BA"]
        row_lbls = ["$b{=}1$", "$b{=}2$", "", "$\\vdots$", "", "", "$b{=}16$"]
        for ri in range(7):
            if row_lbls[ri]:
                txt(504, gy0 + ri * ch + ch * 0.5, row_lbls[ri], size=10.0, ha="right", col="#2E3B4E", weight="bold")
            for ci in range(8):
                fc_cell = ring_cols[(ri + ci) % 4] if ci < 2 else (payload_row_cols[ri] if ci < 7 else "#F7D479")
                ax.add_patch(Rectangle((gx0 + ci * cw, Y(gy0 + (ri + 1) * ch - 1.2)), cw - 1.2, ch - 1.2, facecolor=fc_cell, edgecolor="#4A607A", linewidth=0.45, zorder=4))
            txt(gx0 + 8 * cw + 7, gy0 + ri * ch + ch * 0.48, "$\\cdots$", size=10.5, col="#4A5568")
        txt(562, 286, "4-Ring (1.56%) | Payload | Hdr", size=10.5, weight="bold", col="#1B4F8C")

        # 4b) Multi-Ring Polar Constellation Target
        txt(726, 127, "Multi-Ring Pilot Bank", size=12.4, weight="bold")
        txt(726, 142, r_txt, size=10.3, col="#4A5568")
        cx_p, cy_p, rmax = 726.0, 214.0, 51.0
        seg(cx_p - rmax - 6, cy_p, cx_p + rmax + 6, cy_p, col="#94A3B8", lw=0.7, z=4)
        seg(cx_p, cy_p - rmax - 6, cx_p, cy_p + rmax + 6, col="#94A3B8", lw=0.7, z=4)
        norm_r = [rv / max(radii[-1], 1e-6) for rv in radii]
        for idx_r, nr in enumerate(norm_r):
            rr = rmax * nr
            ax.add_patch(Circle((cx_p, Y(cy_p)), rr, fill=False, edgecolor=ring_cols[idx_r], linewidth=0.95, linestyle="--", zorder=4))
            for q_i in range(4):
                ang = 0.32 + idx_r * 0.41 + q_i * (math.pi * 0.5)
                px = cx_p + rr * math.cos(ang)
                py = cy_p + rr * math.sin(ang)
                ax.add_patch(Circle((px, Y(py)), 3.2, facecolor=ring_cols[idx_r], edgecolor="white", linewidth=0.6, zorder=5))
        txt(726, 286, "(or 2-Ring $G_{12,b}\\equiv 0$)", size=10.5, weight="bold", col="#18786C")

        # 4c) Bottom Gold AGC/BCH Pill
        rbox(490, 310, 296, 42, fill="#FCE49C", stroke="#B77D04", lw=1.1, rx=16.0, z=4)
        txt(638, 331, "10-bit $\\log_2$ AGC  |  [32, 10, 12] BCH Header", size=12.6, weight="bold", col="#543800")
        route_arrow([(806, 216), (831, 216)], lw=1.45)

        # 5) Coral Card: Symbol-Level Baseband RF Link
        rbox(832, 92, 150, 252, fill="#FADAD6", stroke="#B64342", lw=1.3, rx=16.0, z=3, shadow=True)
        txt(907, 117, "Symbol-Level", size=14.6, weight="bold", col="#7D201F")
        txt(907, 137, "Baseband RF Link", size=13.8, weight="bold", col="#7D201F")
        seg(846, 153, 968, 153, col="#D99B97", lw=0.85, z=4)
        for idx_c, c_str in enumerate([
            "C1: Clean AWGN",
            "C2: Rapp SSPA",
            "C3: Middleton-A",
            "C4: RF I/Q + SB $\\Phi$",
            "C5: Fading + CQI",
        ]):
            txt(907, 175 + idx_c * 26, c_str, size=12.2, weight="bold", col="#3B1616")
        txt(907, 320, "(Held-Out Test Laws)", size=10.8, style="italic", col="#7D201F")
        route_arrow([(982, 216), (1007, 216)], lw=1.45)

        # 6) Mint-Teal Card: Gated WL-DA Operator Frontend
        rbox(1008, 108, 110, 218, fill="#CBECE6", stroke="#18786C", lw=1.3, rx=16.0, z=3, shadow=True)
        for idx_w, w_str in enumerate(["Gated", "WL-DA", "Operator", "Frontend"]):
            txt(1063, 154 + idx_w * 24, w_str, size=15.2, weight="bold", col="#0D4F47")
        rbox(1022, 262, 82, 30, fill="#A5DFD5", stroke="#18786C", lw=0.9, rx=9.0, z=4)
        txt(1063, 277, "Stage 1A", size=12.0, weight="bold", col="#0D4F47")
        route_arrow([(1118, 216), (1143, 216)], lw=1.45)

        # 7) Soft-Lavender Card: alpha-Controllable Latent Refiner
        rbox(1144, 108, 110, 218, fill="#E4D7F8", stroke="#633CA0", lw=1.3, rx=16.0, z=3, shadow=True)
        for idx_w, w_str in enumerate(["$\\alpha$-Control", "320-ch", "Latent", "Refiner"]):
            txt(1199, 154 + idx_w * 24, w_str, size=15.0, weight="bold", col="#3A1D6E")
        rbox(1158, 262, 82, 30, fill="#CEB9F2", stroke="#633CA0", lw=0.9, rx=9.0, z=4)
        txt(1199, 277, "Stage 1B", size=12.0, weight="bold", col="#3A1D6E")
        route_arrow([(1254, 216), (1279, 216)], lw=1.45)

        # 8) Expanding Blue Trapezoid: SwinJSCC Decoder D_psi + Rank-24 alpha-LoRA
        poly([(1280, 122), (1404, 84), (1404, 348), (1280, 310)], fill="#D8EAFA", stroke="#1B4F8C", lw=1.3, z=3)
        txt(1344, 146, "SwinJSCC", size=14.8, weight="bold", col="#102E56")
        txt(1344, 169, "Decoder $D_\\psi$", size=14.5, weight="bold", col="#102E56")
        txt(1344, 192, "+", size=15.0, weight="bold", col="#102E56")
        txt(1344, 214, "Rank-24", size=14.5, weight="bold", col="#102E56")
        txt(1344, 236, "$\\alpha$-LoRA", size=14.5, weight="bold", col="#102E56")
        rbox(1292, 262, 104, 32, fill="#BDD9F7", stroke="#1B4F8C", lw=0.9, rx=9.0, z=4)
        txt(1344, 278, "ModNet($\\hat{\\gamma}_{\\mathrm{est}}$)", size=11.8, weight="bold", col="#102E56")
        route_arrow([(1404, 216), (1426, 216)], lw=1.45)

        # 9) Dual Reconstructed Output Previews x_hat(alpha)
        txt(1498, 95, "Reconstructed", size=14.5, weight="bold")
        txt(1498, 117, "Image $\\hat{\\mathbf{x}}(\\alpha)$", size=14.8, weight="bold")
        draw_image_card(1427, 134, 67, 136, thumbs["det"][2], stroke="#1B4F8C")
        draw_image_card(1502, 134, 67, 136, thumbs["perc"][2], stroke="#633CA0")

        # Smooth D-P Gradient Bar
        dp_cmap = LinearSegmentedColormap.from_list("dp_bar", ["#6CB8F6", "#9BE2B8", "#FCE08B", "#F29B88"])
        grad_arr = np.linspace(0.0, 1.0, 256)[None, :]
        ax.imshow(grad_arr, cmap=dp_cmap, extent=(1428, 1568, Y(297), Y(282)), aspect="auto", zorder=4)
        rbox(1428, 282, 140, 15, fill="none", stroke="#4A5568", lw=0.85, rx=3.5, z=5)
        txt(1455, 313, "Distortion", size=11.6, weight="bold", col="#1B4F8C")
        txt(1455, 331, "($\\alpha=0$)", size=11.2)
        txt(1498, 321, "$\\leftrightarrow$", size=14.5, weight="bold")
        txt(1541, 313, "Perception", size=11.6, weight="bold", col="#633CA0")
        txt(1541, 331, "($\\alpha=1$)", size=11.2)

        # ======================================================================
        # Layer 3: Bottom-Left Panel (a) — Stage-1A Frontend Micro-Architecture
        # ======================================================================
        rbox(18, 454, 770, 464, fill="#F3FAF8", stroke="#18786C", lw=1.35, rx=18.0, ls="--", z=2.5)
        txt(403, 483, "(a) Stage-1A Dual-Anchor WL-DA & Zero-Residual Gated Operator Frontend", size=16.6, weight="bold", col="#0D4F47")

        # Input Pill (Y_p, Y_d)
        rbox(32, 626, 102, 66, fill="#FFFFFF", stroke="#173A6A", lw=1.25, rx=13.0, z=4, shadow=True)
        txt(83, 648, "$(\\mathbf{Y}^{(p)},\\,\\mathbf{Y}^{(d)})$", size=13.8, weight="bold", col="#102E56")
        txt(83, 673, "$16{\\times}R,\\ 16{\\times}N_d$", size=11.0, col="#4A5568")

        # 3-Way Input Split Bus at x = 150
        seg(134, 659, 150, 659, col="#1D2733", lw=1.35, z=5)
        ax.add_patch(Circle((150, Y(659)), 3.2, facecolor="#1D2733", edgecolor="none", zorder=6))
        route_arrow([(150, 659), (150, 548), (175, 548)], col="#1B4F8C", lw=1.35)
        route_arrow([(150, 659), (175, 659)], col="#18786C", lw=1.35)
        route_arrow([(150, 659), (150, 768), (175, 768)], col="#1B4F8C", lw=1.35)

        # Rail 1 (Top, y=548): Unclipped Subband-LMMSE Anchor
        rbox(170, 516, 314, 64, fill="#D8EAFA", stroke="#1B4F8C", lw=1.2, rx=13.0, z=4, shadow=True)
        txt(327, 536, "Unclipped Subband-LMMSE Anchor", size=13.8, weight="bold", col="#102E56")
        txt(327, 560, "$\\hat{\\mathbf{S}}_{\\mathrm{LMMSE}},\\ \\nu_b,\\ \\hat{\\gamma}_{\\mathrm{lin}}$  (Step-0: $\\Delta\\mathbf{S}_\\theta \\equiv \\mathbf{0}$)", size=11.6, col="#173A6A")
        route_arrow([(484, 548), (687, 548)], col="#1B4F8C", lw=1.45)
        txt(585, 531, "Identity Base Anchor $\\hat{\\mathbf{S}}_{\\mathrm{LMMSE}}$", size=11.8, weight="bold", col="#1B4F8C")

        # Rail 2 (Middle, y=659): 2x2 Pilot WL-Gram + O(N_d) Circularity WL-DA
        rbox(170, 618, 314, 80, fill="#CBECE6", stroke="#18786C", lw=1.2, rx=13.0, z=4, shadow=True)
        txt(327, 638, "$2{\\times}2$ Pilot WL-Gram + $O(N_d)$ Circularity WL-DA", size=12.4, weight="bold", col="#0D4F47")
        txt(327, 660, "Pool $c_{2,b}$  |  Gate $g_{\\mathrm{WL}} = \\mathrm{clip}((|\\eta_0|-0.042)/0.032)$", size=11.0, col="#0D4F47")
        txt(327, 681, "Outputs: $\\bar{\\eta}_{\\mathrm{DA}},\\ d_{\\mathrm{WL}},\\ \\Delta\\hat{\\mathbf{S}}_{\\mathrm{WL}}$", size=11.3, weight="bold", col="#0D4F47")

        # Standalone WL-DA Diagnostic Badge + Soft-Clipped Feature Route to MLP
        rbox(518, 622, 162, 58, fill="#E7F7F4", stroke="#18786C", lw=1.0, rx=11.0, ls="--", z=4)
        txt(599, 640, "Standalone WL-DA", size=12.0, weight="bold", col="#0D4F47")
        txt(599, 661, "$\\hat{\\mathbf{S}}_{\\mathrm{LMMSE}} + d_{\\mathrm{WL}}$ (27.70 dB)", size=10.7, col="#0D4F47")
        route_arrow([(484, 651), (517, 651)], col="#18786C", lw=1.1, ls="--")

        route_arrow([(292, 698), (292, 727)], col="#18786C", lw=1.2)
        txt(270, 712, "$\\bar{\\eta}_{\\mathrm{DA}}$", size=11.4, weight="bold", col="#0D4F47")
        route_arrow([(484, 676), (500, 676), (500, 727)], col="#18786C", lw=1.25, rad=5.0)
        txt(540, 706, "$\\Delta\\hat{\\mathbf{S}}_{\\mathrm{WL}},\\ g_{\\mathrm{WL}}$", size=11.2, weight="bold", col="#0D4F47")

        # Rail 3 (Bottom, y=768): Wideband Operator Transformer -> 21-d Symbol MLP -> (x) -> (+)
        rbox(170, 728, 236, 78, fill="#E2E8FA", stroke="#274488", lw=1.2, rx=13.0, z=4, shadow=True)
        txt(288, 748, "Wideband Operator", size=13.6, weight="bold", col="#182C61")
        txt(288, 767, "Transformer (3-L, 192d)", size=13.0, weight="bold", col="#182C61")
        txt(288, 789, "$16R$ Probes $\\to$ 8-Query Pool $\\mathbf{C}_{\\mathrm{op}}$", size=11.1, col="#274488")

        route_arrow([(406, 768), (447, 768)], col="#274488", lw=1.3)
        txt(426, 749, "$\\mathbf{c}_b,\\ g_f$", size=11.4, weight="bold", col="#182C61")

        rbox(448, 728, 166, 78, fill="#E2E8FA", stroke="#274488", lw=1.2, rx=13.0, z=4, shadow=True)
        txt(531, 747, "21-d Symbol MLP $f_\\theta$", size=13.1, weight="bold", col="#182C61")
        txt(531, 768, "Radial, $\\tilde{\\mathbf{S}}_{\\mathrm{LS}}^*,\\ \\Delta\\hat{\\mathbf{S}}_{\\mathrm{WL}}$", size=11.1, col="#274488")
        txt(531, 789, "(Zero-Init Last Layer)", size=10.8, weight="bold", col="#1B4F8C")

        route_arrow([(614, 768), (641, 768)], col="#274488", lw=1.3)
        op_node(659, 768, "$\\times$", stroke="#173A6A", fill="#FFFFFF", r=17.0)
        txt(659, 801, "$g_f \\cdot g_{\\mathrm{sym}}$", size=11.6, weight="bold", col="#173A6A")

        route_arrow([(676, 768), (706, 768), (706, 567)], col="#1B4F8C", lw=1.45, rad=8.0)
        txt(746, 668, "Gated $\\Delta\\mathbf{S}_\\theta$", size=11.3, weight="bold", col="#1B4F8C")

        op_node(706, 548, "+", stroke="#173A6A", fill="#FFFFFF", r=18.0)
        route_arrow([(724, 548), (756, 548)], col="#1D2733", lw=1.45)
        txt(771, 548, "$\\hat{\\mathbf{S}}$", size=16.2, weight="bold", col="#102E56")

        # Rail 4 (Detached Stop-Gradient Uncertainty Readouts, y=868)
        route_arrow([(250, 806), (250, 868), (319, 868)], col="#B86208", lw=1.15, ls="--", rad=7.0)
        route_arrow([(531, 806), (531, 841)], col="#B86208", lw=1.15, ls="--")
        rbox(320, 843, 148, 48, fill="#FFF3D6", stroke="#B86208", lw=1.1, rx=11.0, ls="--", z=4)
        txt(394, 858, "Stop-Grad sg[$\\cdot$]", size=12.6, weight="bold", col="#8A4600")
        txt(394, 878, "$\\nabla_{\\phi,\\theta}\\mathcal{L}_{\\mathrm{unc}} \\equiv \\mathbf{0}$", size=11.2, col="#8A4600")

        route_arrow([(468, 868), (503, 868)], col="#B86208", lw=1.15, ls="--")
        rbox(504, 842, 264, 50, fill="#FFF3D6", stroke="#B86208", lw=1.1, rx=11.0, ls="--", z=4)
        txt(636, 858, "Detached Error Readouts", size=12.6, weight="bold", col="#8A4600")
        txt(636, 878, "$(\\hat{\\sigma}_{\\mathrm{ch}},\\,\\hat{\\sigma}_{\\mathrm{sym}}) \\to$ Stage-1B & BCH Weight", size=10.9, col="#6E3700")

        # ======================================================================
        # Layer 4: Bottom-Right Panel (b) — Stage-1B Refiner & Rank-24 LoRA
        # ======================================================================
        rbox(812, 454, 770, 464, fill="#F8F5FD", stroke="#633CA0", lw=1.35, rx=18.0, ls="--", z=2.5)
        txt(1197, 483, "(b) Stage-1B Single-Model $\\alpha$-Controllable Latent Refiner & Rank-24 LoRA", size=16.6, weight="bold", col="#3A1D6E")

        # 1) Unpacked 3D Latent Cube (z_0, Sigma, M_k)
        txt(884, 594, "$(\\mathbf{z}_0,\\,\\mathbf{\\Sigma},\\,\\mathbf{M}_k)$", size=14.8, weight="bold", col="#102E56")
        draw_3d_cube(842, 640, 64, 78, 24, -22)
        txt(884, 742, "$320 \\times H_s \\times W_s$", size=12.2, col="#2E3B4E")
        txt(884, 760, "(Frozen Stage-1A)", size=11.0, col="#52657A")

        # Split after cube at x = 944: Top alpha=0 Deterministic Bypass Highway & Middle Refiner Path
        seg(930, 678, 944, 678, col="#1D2733", lw=1.35, z=5)
        ax.add_patch(Circle((944, Y(678)), 3.2, facecolor="#1D2733", edgecolor="none", zorder=6))
        route_arrow([(944, 678), (944, 540), (1241, 540), (1241, 623)], col="#1B4F8C", lw=1.35, rad=8.0)
        txt(1092, 523, "Exact $\\alpha = 0$ Deterministic Bypass:  $(1 - \\alpha)\\,\\mathbf{z}_0$", size=12.4, weight="bold", col="#1B4F8C")

        route_arrow([(944, 678), (963, 678)], col="#633CA0", lw=1.35)

        # 2) Controllable 320-ch Latent Refiner Block
        rbox(964, 598, 180, 160, fill="#E4D7F8", stroke="#633CA0", lw=1.25, rx=14.0, z=4, shadow=True)
        txt(1054, 620, "1-Pass DirectRefiner $v_\\psi$", size=13.2, weight="bold", col="#311761")
        rbox(975, 637, 158, 34, fill="#F5F0FC", stroke="#633CA0", lw=0.85, rx=8.0, z=5)
        txt(1054, 654, "Primary: 4$\\times$ Swin-Latent", size=11.7, weight="bold", col="#3A1D6E")
        rbox(975, 679, 158, 32, fill="#EFE6FC", stroke="#633CA0", lw=0.8, rx=8.0, ls="--", z=5)
        txt(1054, 695, "Alt: $K$-Step Velocity Flow", size=11.2, col="#4D2C87")
        txt(1054, 735, "+ Adapter $g_\\omega(\\mathbf{c}_{\\mathrm{cond}})$", size=11.8, weight="bold", col="#311761")

        # Operator Context Conditioning Pill at bottom of Panel (b)
        rbox(848, 832, 312, 56, fill="#EDE4FA", stroke="#633CA0", lw=1.1, rx=12.0, ls="--", z=4)
        txt(1004, 849, "Stage-1A Operator & Rate Conditioning", size=12.4, weight="bold", col="#3A1D6E")
        txt(1004, 871, "$\\mathrm{Proj}(\\mathbf{C}_{\\mathrm{op}}) + \\mathbf{c}_{\\mathrm{cond}} = [\\hat{\\gamma}_{\\mathrm{est}}/15,\\,\\hat{\\sigma}_{\\mathrm{ch}},\\,\\bar{\\sigma}_k,\\,k/96]$", size=11.0, col="#4D2C87")
        route_arrow([(1054, 832), (1054, 759)], col="#633CA0", lw=1.2, ls="--")

        # Arrow z_perc -> alpha-Mixer Card (42px clean breathing gap!)
        route_arrow([(1144, 678), (1187, 678)], col="#633CA0", lw=1.35)
        txt(1165.5, 656, "$\\mathbf{z}_{\\mathrm{perc}}$", size=11.8, weight="bold", col="#3A1D6E")

        # 3) Single-Model alpha Interpolation Card
        rbox(1188, 624, 106, 108, fill="#E5F6E8", stroke="#256F3A", lw=1.25, rx=13.0, z=4, shadow=True)
        txt(1241, 648, "$\\mathbf{z}_{\\mathrm{dec}}(\\alpha)$", size=14.0, weight="bold", col="#195229")
        txt(1241, 676, "$(1 - \\alpha)\\,\\mathbf{z}_0$", size=12.6, weight="bold")
        txt(1241, 703, "$+\\ \\alpha\\,\\mathbf{z}_{\\mathrm{perc}}$", size=12.6, weight="bold", col="#633CA0")

        # Split into Parallel Frozen Decoder W_0 and Low-Rank Hourglass LoRA alpha * B * A
        seg(1294, 678, 1312, 678, col="#1D2733", lw=1.35, z=5)
        ax.add_patch(Circle((1312, Y(678)), 3.2, facecolor="#1D2733", edgecolor="none", zorder=6))
        route_arrow([(1312, 678), (1312, 586), (1337, 586)], col="#1B4F8C", lw=1.35, rad=7.0)
        route_arrow([(1312, 678), (1312, 774), (1337, 774)], col="#B86208", lw=1.35, rad=7.0)

        # Top Decoder Branch: Frozen Base Swin Decoder W_0
        rbox(1338, 550, 152, 72, fill="#D8EAFA", stroke="#1B4F8C", lw=1.25, rx=13.0, z=4, shadow=True)
        txt(1414, 573, "Frozen Base $\\mathbf{W}_0$", size=13.5, weight="bold", col="#102E56")
        txt(1414, 598, "Swin Decoder $D_\\psi$", size=12.2, col="#173A6A")

        # Bottom Decoder Branch: Low-Rank Hourglass Bowtie Polygon (alpha * B * A, Rank-24 LoRA)
        bowtie = [
            (1338, 718),
            (1414, 744),
            (1490, 718),
            (1490, 830),
            (1414, 804),
            (1338, 830),
        ]
        poly(bowtie, fill="#FCDAA8", stroke="#B86208", lw=1.35, z=4)
        txt(1414, 763, "$\\alpha \\cdot \\mathbf{B} \\cdot \\mathbf{A}$", size=14.6, weight="bold", col="#6E3700")
        txt(1414, 786, "(Rank-24 LoRA)", size=12.0, weight="bold", col="#8A4600")
        txt(1414, 848, "Zero-Init Adapter ($\\alpha{=}0 \\to 0$)", size=11.0, col="#8A4600")

        # Merge at Decoder Adder (+) -> x_hat(alpha)
        route_arrow([(1490, 586), (1522, 586), (1522, 660)], col="#1B4F8C", lw=1.35, rad=7.0)
        route_arrow([(1490, 774), (1522, 774), (1522, 696)], col="#B86208", lw=1.35, rad=7.0)
        op_node(1522, 678, "+", stroke="#173A6A", fill="#FFFFFF", r=17.5)
        route_arrow([(1540, 678), (1566, 678)], col="#1D2733", lw=1.4)
        txt(1558, 646, "$\\hat{\\mathbf{x}}(\\alpha)$", size=15.0, weight="bold", col="#102E56")

        fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.03)
        fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.03)
        fig.savefig(png_path, dpi=600, bbox_inches="tight", pad_inches=0.03)
        for ep in (extra_png_paths or []):
            if ep.resolve() != png_path.resolve():
                shutil.copy2(png_path, ep)
        plt.close(fig)


# ==============================================================================
# 2. Native Editable Draw.io (`.drawio` / `<mxfile>`) Builder
# ==============================================================================

def build_drawio(res: dict[str, Any] | None, thumbs: dict[str, tuple[bytes, str, Any]]) -> str:
    radii = _get_radii(res)
    r_txt = f"r = [{radii[0]:.2f}, {radii[1]:.2f}, {radii[2]:.2f}, {radii[3]:.2f}]"

    cells: list[str] = [
        '<mxCell id="0"/>',
        '<mxCell id="1" parent="0"/>',
    ]
    cid = 10

    def next_id() -> str:
        nonlocal cid
        cid += 1
        return f"c{cid}"

    def add_vertex(
        x: float, y: float, w: float, h: float, label: str, style: str, *, parent: str = "1",
    ) -> str:
        vid = next_id()
        val = xml_escape(label)
        cells.append(
            f'<mxCell id="{vid}" value="{val}" style="html=1;{style}" vertex="1" parent="{parent}">'
            f'<mxGeometry x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" as="geometry"/>'
            f'</mxCell>'
        )
        return vid

    def add_way_edge(pts: list[tuple[float, float]], style: str, label: str = "") -> str:
        eid = next_id()
        val = xml_escape(label)
        p0, p1 = pts[0], pts[-1]
        mid_xml = ""
        if len(pts) > 2:
            arr_pts = "".join(f'<mxPoint x="{px:.1f}" y="{py:.1f}"/>' for px, py in pts[1:-1])
            mid_xml = f'<Array as="points">{arr_pts}</Array>'
        cells.append(
            f'<mxCell id="{eid}" value="{val}" style="html=1;rounded=1;orthogonalLoop=1;jettySize=auto;{style}" edge="1" parent="1">'
            f'<mxGeometry relative="1" as="geometry">'
            f'<mxPoint x="{p0[0]:.1f}" y="{p0[1]:.1f}" as="sourcePoint"/>'
            f'<mxPoint x="{p1[0]:.1f}" y="{p1[1]:.1f}" as="targetPoint"/>'
            f'{mid_xml}</mxGeometry></mxCell>'
        )
        return eid

    # Outer containers & floating header
    add_vertex(18, 42, 1564, 356, "", "rounded=1;arcSize=6;fillColor=#FAFBFD;strokeColor=#173A6A;strokeWidth=2;")
    add_vertex(
        390, 18, 820, 42,
        "<b>End-to-End <code>Swin-OMA-Flow</code> Macro Pipeline (Symbol-Level Multi-Subchannel JSCC)</b>",
        "rounded=1;arcSize=35;fillColor=#EDF4FC;strokeColor=#173A6A;strokeWidth=2;fontSize=15;fontColor=#102C54;",
    )

    # Top Macro Nodes
    add_vertex(38, 88, 120, 42, "<b>Source RGB<br>Image <i>x</i></b>", "text;align=center;verticalAlign=middle;fontSize=14;fontColor=#1D2733;")
    add_vertex(
        38, 138, 120, 154, "",
        f"shape=image;imageAspect=0;aspect=fixed;image=data:image/png,{thumbs['src'][1]};strokeColor=#173A6A;strokeWidth=2;",
    )
    add_vertex(38, 298, 120, 26, "3 × <i>H</i> × <i>W</i>", "text;align=center;verticalAlign=middle;fontSize=13;fontColor=#2E3B4E;")

    add_vertex(
        186, 84, 138, 264,
        "<b>SwinJSCC<br>Encoder <i>E</i><sub>φ</sub></b>",
        "shape=trapezoid;perimeter=trapezoidPerimeter;direction=south;size=0.14;fillColor=#D8EAFA;strokeColor=#1B4F8C;strokeWidth=2;verticalAlign=top;spacingTop=28;fontSize=14;fontColor=#102E56;",
    )
    add_vertex(198, 188, 114, 36, "<b>ModNet(γ<sub>nom</sub>)</b>", "rounded=1;arcSize=30;fillColor=#BDD9F7;strokeColor=#1B4F8C;fontSize=12;fontColor=#102E56;")
    add_vertex(198, 234, 114, 48, "<b>Nested CBR <i>I<sub>k</sub></i></b><br><i>k</i> ∈ {32, 64, 96}", "rounded=1;arcSize=25;fillColor=#BDD9F7;strokeColor=#1B4F8C;fontSize=11;fontColor=#102E56;")

    add_vertex(350, 118, 92, 28, "<b><i>z</i><sub>clean</sub></b>", "text;align=center;verticalAlign=middle;fontSize=15;fontColor=#102E56;")
    add_vertex(354, 158, 86, 98, "", "shape=cube;size=22;direction=south;fillColor=#8EC5FC;strokeColor=#1B4F8C;strokeWidth=2;")
    add_vertex(338, 266, 118, 42, "320 × <i>H<sub>s</sub></i> × <i>W<sub>s</sub></i><br>(Active <i>k</i> + Masked)", "text;align=center;verticalAlign=middle;fontSize=11;fontColor=#2E3B4E;")

    # 16 x 256 Frame Card
    add_vertex(
        470, 74, 336, 298,
        "<b>16 × 256 Frame <i>X<sub>f</sub></i>  (E[|<i>X</i>|<sup>2</sup>] = 1)</b>",
        "rounded=1;arcSize=6;fillColor=#FFFFFF;strokeColor=#173A6A;strokeWidth=2;verticalAlign=top;spacingTop=8;fontSize=14;fontColor=#102E56;",
    )
    add_vertex(
        486, 118, 152, 178,
        "<b>Subband–Slot Matrix</b><br>(16 SBs × 256 slots)<br><br>4-Ring Pilots (1.56%)<br>+ Interleaved Payload<br>(16 × 252 Syms)",
        "rounded=1;arcSize=8;fillColor=#F4F8FD;strokeColor=#8AA8C7;fontSize=11;fontColor=#1D2733;",
    )
    add_vertex(
        648, 118, 144, 178,
        f"<b>Multi-Ring Pilot Bank</b><br>{r_txt}<br><br>(or 2-Ring G<sub>12,b</sub> ≡ 0)",
        "rounded=1;arcSize=8;fillColor=#F3FAF8;strokeColor=#7AB8B0;verticalAlign=top;spacingTop=6;fontSize=11;fontColor=#1D2733;",
    )
    for idx_r, rr in enumerate([16, 28, 40, 52]):
        rc = ["#1E8A8A", "#2F72B8", "#E09F00", "#163B6C"][idx_r]
        add_vertex(720 - rr * 0.72, 224 - rr * 0.72, rr * 1.44, rr * 1.44, "", f"ellipse;fillColor=none;strokeColor={rc};dashed=1;strokeWidth=1.5;")
    add_vertex(
        490, 310, 296, 42,
        "<b>10-bit log<sub>2</sub> AGC  |  [32, 10, 12] BCH Header</b>",
        "rounded=1;arcSize=40;fillColor=#FCE49C;strokeColor=#B77D04;strokeWidth=1.7;fontSize=12;fontColor=#543800;",
    )

    add_vertex(
        832, 92, 150, 252,
        "<b>Symbol-Level<br>Baseband RF Link</b><hr>C1: Clean AWGN<br>C2: Rapp SSPA<br>C3: Middleton-A<br>C4: RF I/Q + SB Φ<br>C5: Fading + CQI<br><i>(Held-Out Test Laws)</i>",
        "rounded=1;arcSize=8;fillColor=#FADAD6;strokeColor=#B64342;strokeWidth=2;fontSize=12;fontColor=#3B1616;",
    )
    add_vertex(
        1008, 108, 110, 218,
        "<b>Gated<br>WL-DA<br>Operator<br>Frontend</b><br><br>[Stage 1A]",
        "rounded=1;arcSize=10;fillColor=#CBECE6;strokeColor=#18786C;strokeWidth=2;fontSize=14;fontColor=#0D4F47;",
    )
    add_vertex(
        1144, 108, 110, 218,
        "<b>α-Control<br>320-ch<br>Latent<br>Refiner</b><br><br>[Stage 1B]",
        "rounded=1;arcSize=10;fillColor=#E4D7F8;strokeColor=#633CA0;strokeWidth=2;fontSize=14;fontColor=#3A1D6E;",
    )
    add_vertex(
        1280, 84, 124, 264,
        "<b>SwinJSCC<br>Decoder <i>D</i><sub>ψ</sub><br>+<br>Rank-24<br>α-LoRA</b><br><br>ModNet(γ̂<sub>est</sub>)",
        "shape=trapezoid;perimeter=trapezoidPerimeter;direction=north;size=0.14;fillColor=#D8EAFA;strokeColor=#1B4F8C;strokeWidth=2;fontSize=13;fontColor=#102E56;",
    )

    add_vertex(1426, 84, 144, 42, "<b>Reconstructed<br>Image <i>x̂</i>(α)</b>", "text;align=center;verticalAlign=middle;fontSize=13;fontColor=#1D2733;")
    add_vertex(1427, 134, 67, 136, "", f"shape=image;imageAspect=0;aspect=fixed;image=data:image/png,{thumbs['det'][1]};strokeColor=#1B4F8C;strokeWidth=2;")
    add_vertex(1502, 134, 67, 136, "", f"shape=image;imageAspect=0;aspect=fixed;image=data:image/png,{thumbs['perc'][1]};strokeColor=#633CA0;strokeWidth=2;")
    add_vertex(1428, 282, 140, 16, "", "rounded=1;fillColor=#6CB8F6;gradientColor=#F29B88;gradientDirection=east;strokeColor=#4A5568;")
    add_vertex(1420, 304, 156, 38, "<b>Distortion</b> (α=0) ↔ <b>Perception</b> (α=1)", "text;align=center;verticalAlign=middle;fontSize=11;fontColor=#1D2733;")

    for x0, x1 in [(158, 186), (324, 354), (440, 470), (806, 832), (982, 1008), (1118, 1144), (1254, 1280), (1404, 1427)]:
        add_way_edge([(x0, 216), (x1, 216)], "strokeColor=#1D2733;strokeWidth=2;endArrow=block;endFill=1;")

    # Dashed Callout Connectors
    add_way_edge([(1018, 326), (994, 404), (28, 454)], "strokeColor=#18786C;strokeWidth=1.5;dashed=1;endArrow=none;")
    add_way_edge([(1108, 326), (1092, 404), (780, 454)], "strokeColor=#18786C;strokeWidth=1.5;dashed=1;endArrow=none;")
    add_way_edge([(1154, 326), (1138, 404), (820, 454)], "strokeColor=#633CA0;strokeWidth=1.5;dashed=1;endArrow=none;")
    add_way_edge([(1244, 326), (1264, 404), (1572, 454)], "strokeColor=#633CA0;strokeWidth=1.5;dashed=1;endArrow=none;")

    # Panel (a)
    add_vertex(
        18, 454, 770, 464,
        "<b>(a) Stage-1A Dual-Anchor WL-DA &amp; Zero-Residual Gated Operator Frontend</b>",
        "rounded=1;arcSize=4;fillColor=#F3FAF8;strokeColor=#18786C;strokeWidth=2;dashed=1;verticalAlign=top;spacingTop=10;fontSize=15;fontColor=#0D4F47;",
    )
    add_vertex(32, 626, 102, 66, "<b>(<i>Y</i><sup>(p)</sup>, <i>Y</i><sup>(d)</sup>)</b><br>16×R, 16×N<sub>d</sub>", "rounded=1;arcSize=20;fillColor=#FFFFFF;strokeColor=#173A6A;strokeWidth=2;fontSize=12;")
    add_vertex(176, 516, 306, 64, "<b>Unclipped Subband-LMMSE Anchor</b><br>Ŝ<sub>LMMSE</sub>, ν<sub>b</sub>, γ̂<sub>lin</sub> (Step-0: ΔS<sub>θ</sub> ≡ 0)", "rounded=1;arcSize=20;fillColor=#D8EAFA;strokeColor=#1B4F8C;strokeWidth=2;fontSize=12;fontColor=#102E56;")
    add_vertex(176, 618, 306, 80, "<b>2×2 Pilot WL-Gram + O(N<sub>d</sub>) Circularity WL-DA</b><br>Pool c<sub>2,b</sub> | Gate g<sub>WL</sub> = clip((|η<sub>0</sub>|−0.042)/0.032)<br><b>Outputs: η̄<sub>DA</sub>, d<sub>WL</sub>, ΔŜ<sub>WL</sub></b>", "rounded=1;arcSize=18;fillColor=#CBECE6;strokeColor=#18786C;strokeWidth=2;fontSize=11;fontColor=#0D4F47;")
    add_vertex(516, 622, 162, 58, "<b>Standalone WL-DA</b><br>Ŝ<sub>LMMSE</sub> + d<sub>WL</sub> (27.70 dB)", "rounded=1;arcSize=20;fillColor=#E7F7F4;strokeColor=#18786C;dashed=1;strokeWidth=1.5;fontSize=11;fontColor=#0D4F47;")
    add_vertex(176, 728, 232, 78, "<b>Wideband Operator<br>Transformer (3-L, 192d)</b><br>16R Probes → 8-Query Pool <b>C</b><sub>op</sub>", "rounded=1;arcSize=16;fillColor=#E2E8FA;strokeColor=#274488;strokeWidth=2;fontSize=12;fontColor=#182C61;")
    add_vertex(448, 728, 166, 78, "<b>21-d Symbol MLP <i>f</i><sub>θ</sub></b><br>Radial, S̃<sub>LS</sub>*, ΔŜ<sub>WL</sub><br>(Zero-Init Last Layer)", "rounded=1;arcSize=16;fillColor=#E2E8FA;strokeColor=#274488;strokeWidth=2;fontSize=11;fontColor=#182C61;")
    add_vertex(642, 751, 34, 34, "<b>×</b>", "ellipse;fillColor=#FFFFFF;strokeColor=#173A6A;strokeWidth=2;fontSize=18;")
    add_vertex(688, 530, 36, 36, "<b>+</b>", "ellipse;fillColor=#FFFFFF;strokeColor=#173A6A;strokeWidth=2;fontSize=18;")
    add_vertex(752, 532, 32, 32, "<b><i>Ŝ</i></b>", "text;align=center;verticalAlign=middle;fontSize=16;fontColor=#102E56;")
    add_vertex(320, 843, 148, 48, "<b>Stop-Grad sg[·]</b><br>∇<sub>φ,θ</sub> L<sub>unc</sub> ≡ 0", "rounded=1;arcSize=22;fillColor=#FFF3D6;strokeColor=#B86208;dashed=1;strokeWidth=1.7;fontSize=11;fontColor=#8A4600;")
    add_vertex(504, 842, 264, 50, "<b>Detached Error Readouts</b><br>(σ̂<sub>ch</sub>, σ̂<sub>sym</sub>) → Stage-1B &amp; BCH Weight", "rounded=1;arcSize=20;fillColor=#FFF3D6;strokeColor=#B86208;dashed=1;strokeWidth=1.7;fontSize=11;fontColor=#6E3700;")

    add_way_edge([(134, 659), (150, 659), (150, 548), (176, 548)], "strokeColor=#1B4F8C;strokeWidth=2;endArrow=block;")
    add_way_edge([(134, 659), (176, 659)], "strokeColor=#18786C;strokeWidth=2;endArrow=block;")
    add_way_edge([(134, 659), (150, 659), (150, 768), (176, 768)], "strokeColor=#1B4F8C;strokeWidth=2;endArrow=block;")
    add_way_edge([(482, 548), (688, 548)], "strokeColor=#1B4F8C;strokeWidth=2.2;endArrow=block;", "Ŝ_LMMSE")
    add_way_edge([(482, 651), (516, 651)], "strokeColor=#18786C;strokeWidth=1.6;dashed=1;endArrow=block;")
    add_way_edge([(292, 698), (292, 728)], "strokeColor=#18786C;strokeWidth=1.8;endArrow=block;", "η̄_DA")
    add_way_edge([(482, 676), (498, 676), (498, 728)], "strokeColor=#18786C;strokeWidth=1.8;endArrow=block;", "ΔŜ_WL")
    add_way_edge([(408, 768), (448, 768)], "strokeColor=#274488;strokeWidth=2;endArrow=block;", "c_b, g_f")
    add_way_edge([(614, 768), (642, 768)], "strokeColor=#274488;strokeWidth=2;endArrow=block;")
    add_way_edge([(676, 768), (706, 768), (706, 566)], "strokeColor=#1B4F8C;strokeWidth=2.2;endArrow=block;", "ΔS_θ")
    add_way_edge([(724, 548), (756, 548)], "strokeColor=#1D2733;strokeWidth=2.2;endArrow=block;")
    add_way_edge([(250, 806), (250, 868), (320, 868)], "strokeColor=#B86208;strokeWidth=1.7;dashed=1;endArrow=block;")
    add_way_edge([(468, 868), (504, 868)], "strokeColor=#B86208;strokeWidth=1.7;dashed=1;endArrow=block;")

    # Panel (b)
    add_vertex(
        812, 454, 770, 464,
        "<b>(b) Stage-1B Single-Model α-Controllable Latent Refiner &amp; Rank-24 LoRA</b>",
        "rounded=1;arcSize=4;fillColor=#F8F5FD;strokeColor=#633CA0;strokeWidth=2;dashed=1;verticalAlign=top;spacingTop=10;fontSize=15;fontColor=#3A1D6E;",
    )
    add_vertex(834, 578, 102, 28, "<b>(<i>z</i><sub>0</sub>, Σ, M<sub>k</sub>)</b>", "text;align=center;verticalAlign=middle;fontSize=14;fontColor=#102E56;")
    add_vertex(842, 618, 86, 100, "", "shape=cube;size=22;direction=south;fillColor=#8EC5FC;strokeColor=#1B4F8C;strokeWidth=2;")
    add_vertex(826, 726, 118, 40, "320 × <i>H<sub>s</sub></i> × <i>W<sub>s</sub></i><br>(Frozen Stage-1A)", "text;align=center;verticalAlign=middle;fontSize=11;fontColor=#2E3B4E;")

    add_vertex(
        972, 598, 182, 160,
        "<b>1-Pass DirectRefiner <i>v</i><sub>ψ</sub></b><br>[Primary: 4× Swin-Latent]<br>[Alt: K-Step Velocity Flow]<br>+ Adapter <i>g</i><sub>ω</sub>(<b>c</b><sub>cond</sub>)",
        "rounded=1;arcSize=10;fillColor=#E4D7F8;strokeColor=#633CA0;strokeWidth=2;fontSize=12;fontColor=#311761;",
    )
    add_vertex(
        848, 832, 312, 56,
        "<b>Stage-1A Operator &amp; Rate Conditioning</b><br>Proj(<b>C</b><sub>op</sub>) + <b>c</b><sub>cond</sub> = [γ̂<sub>est</sub>/15, σ̂<sub>ch</sub>, σ̄<sub>k</sub>, k/96]",
        "rounded=1;arcSize=20;fillColor=#EDE4FA;strokeColor=#633CA0;dashed=1;strokeWidth=1.7;fontSize=11;fontColor=#3A1D6E;",
    )
    add_vertex(
        1182, 624, 110, 108,
        "<b><i>z</i><sub>dec</sub>(α)</b><br>(1 − α) <b>z</b><sub>0</sub><br>+ α <b>z</b><sub>perc</sub>",
        "rounded=1;arcSize=14;fillColor=#E5F6E8;strokeColor=#256F3A;strokeWidth=2;fontSize=13;fontColor=#195229;",
    )
    add_vertex(
        1338, 550, 152, 72,
        "<b>Frozen Base W<sub>0</sub></b><br>Swin Decoder <i>D</i><sub>ψ</sub>",
        "rounded=1;arcSize=18;fillColor=#D8EAFA;strokeColor=#1B4F8C;strokeWidth=2;fontSize=13;fontColor=#102E56;",
    )
    add_vertex(
        1338, 720, 152, 108,
        "<b>α · B · A</b><br>(Rank-24 LoRA)<br><i>Zero-Init Adapter</i>",
        "shape=hexagon;perimeter=hexagonPerimeter2;size=0.22;fillColor=#FAD6A5;strokeColor=#B86208;strokeWidth=2;fontSize=13;fontColor=#6E3700;",
    )
    add_vertex(1504, 660, 36, 36, "<b>+</b>", "ellipse;fillColor=#FFFFFF;strokeColor=#173A6A;strokeWidth=2;fontSize=18;")
    add_vertex(1542, 634, 42, 28, "<b><i>x̂</i>(α)</b>", "text;align=center;verticalAlign=middle;fontSize=14;fontColor=#102E56;")

    add_way_edge([(928, 678), (948, 678), (948, 540), (1237, 540), (1237, 624)], "strokeColor=#1B4F8C;strokeWidth=2;endArrow=block;", "Exact α=0 Bypass: (1−α)z_0")
    add_way_edge([(928, 678), (972, 678)], "strokeColor=#633CA0;strokeWidth=2;endArrow=block;")
    add_way_edge([(1063, 832), (1063, 758)], "strokeColor=#633CA0;strokeWidth=1.8;dashed=1;endArrow=block;")
    add_way_edge([(1154, 678), (1182, 678)], "strokeColor=#633CA0;strokeWidth=2;endArrow=block;", "z_perc")
    add_way_edge([(1292, 678), (1312, 678), (1312, 586), (1338, 586)], "strokeColor=#1B4F8C;strokeWidth=2;endArrow=block;")
    add_way_edge([(1292, 678), (1312, 678), (1312, 774), (1338, 774)], "strokeColor=#B86208;strokeWidth=2;endArrow=block;")
    add_way_edge([(1490, 586), (1522, 586), (1522, 660)], "strokeColor=#1B4F8C;strokeWidth=2;endArrow=block;")
    add_way_edge([(1490, 774), (1522, 774), (1522, 696)], "strokeColor=#B86208;strokeWidth=2;endArrow=block;")
    add_way_edge([(1540, 678), (1568, 678)], "strokeColor=#1D2733;strokeWidth=2.2;endArrow=block;")

    cells_str = "\n        ".join(cells)
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<mxfile host="app.diagrams.net" modified="2026-12-23T01:48:00.000Z" agent="Swin-OMA-Flow Architecture Builder" version="24.7.8" type="device">
  <diagram id="swin-oma-flow-figA0" name="FigA0 Swin-OMA-Flow System Architecture">
    <mxGraphModel dx="1600" dy="936" grid="1" gridSize="8" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="{int(CANVAS_W)}" pageHeight="{int(CANVAS_H)}" math="0" shadow="0">
      <root>
        {cells_str}
      </root>
    </mxGraphModel>
  </diagram>
</mxfile>
"""


# ==============================================================================
# 3. Native Editable PowerPoint (`.pptx`) Builder (`python-pptx`)
# ==============================================================================

def build_pptx(out_pptx: Path, res: dict[str, Any] | None, thumbs: dict[str, tuple[bytes, str, Any]]) -> bool:
    try:
        from pptx import Presentation
        from pptx.dml.color import RGBColor
        from pptx.enum.dml import MSO_LINE_DASH_STYLE
        from pptx.enum.shapes import MSO_SHAPE
        from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
        from pptx.util import Inches, Pt
    except ImportError:
        return False

    radii = _get_radii(res)
    r_txt = f"r = [{radii[0]:.2f}, {radii[1]:.2f}, {radii[2]:.2f}, {radii[3]:.2f}]"

    prs = Presentation()
    prs.slide_width = Inches(16.00)
    prs.slide_height = Inches(9.36)
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    def I(px: float) -> int:
        return Inches(px / 100.0)

    def rgb(hex_s: str) -> RGBColor:
        h = hex_s.lstrip("#")
        return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))

    def style_tf(tf, text: str, *, pt: float = 10.5, bold: bool = False, color: str = "#1D2733", align=PP_ALIGN.CENTER) -> None:
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.margin_left = Inches(0.04)
        tf.margin_right = Inches(0.04)
        tf.margin_top = Inches(0.03)
        tf.margin_bottom = Inches(0.03)
        for idx, ln in enumerate(text.split("\n")):
            p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
            p.text = ln
            p.alignment = align
            p.font.name = "Arial"
            p.font.size = Pt(pt)
            p.font.bold = bold
            p.font.color.rgb = rgb(color)

    def add_box(
        x: float, y: float, w: float, h: float, text: str = "",
        *, fill: str = "#FFFFFF", stroke: str = "#173A6A", lw_pt: float = 1.5,
        dashed: bool = False, pt: float = 10.5, bold: bool = False, tcol: str = "#1D2733",
        rounded: bool = True, adj: float = 0.08, v_top: bool = False,
    ):
        shp_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
        sh = slide.shapes.add_shape(shp_type, I(x), I(y), I(w), I(h))
        if rounded and len(sh.adjustments) > 0:
            sh.adjustments[0] = adj
        sh.fill.solid()
        sh.fill.fore_color.rgb = rgb(fill)
        sh.line.color.rgb = rgb(stroke)
        sh.line.width = Pt(lw_pt)
        if dashed:
            sh.line.dash_style = MSO_LINE_DASH_STYLE.DASH
        if text:
            style_tf(sh.text_frame, text, pt=pt, bold=bold, color=tcol)
            if v_top:
                sh.text_frame.vertical_anchor = MSO_ANCHOR.TOP
                sh.text_frame.margin_top = Inches(0.08)
        return sh

    def add_label(x: float, y: float, w: float, h: float, text: str, *, pt: float = 10.5, bold: bool = False, tcol: str = "#1D2733") -> None:
        tb = slide.shapes.add_textbox(I(x), I(y), I(w), I(h))
        style_tf(tb.text_frame, text, pt=pt, bold=bold, color=tcol)

    def add_poly(pts: list[tuple[float, float]], *, fill: str, stroke: str | None, lw_pt: float = 1.5, text: str = "", pt: float = 11.0, tcol: str = "#102E56"):
        b = slide.shapes.build_freeform(I(pts[0][0]), I(pts[0][1]))
        b.add_line_segments([(I(px), I(py)) for px, py in pts[1:]], close=True)
        sh = b.convert_to_shape()
        sh.fill.solid()
        sh.fill.fore_color.rgb = rgb(fill)
        if stroke:
            sh.line.color.rgb = rgb(stroke)
            sh.line.width = Pt(lw_pt)
        else:
            sh.line.fill.background()
        if text:
            style_tf(sh.text_frame, text, pt=pt, bold=True, color=tcol)
        return sh

    def add_circle(cx: float, cy: float, r: float, text: str = "", *, fill: str | None = "#FFFFFF", stroke: str = "#173A6A", lw_pt: float = 1.6, dashed: bool = False):
        sh = slide.shapes.add_shape(MSO_SHAPE.OVAL, I(cx - r), I(cy - r), I(2 * r), I(2 * r))
        if fill:
            sh.fill.solid()
            sh.fill.fore_color.rgb = rgb(fill)
        else:
            sh.fill.background()
        sh.line.color.rgb = rgb(stroke)
        sh.line.width = Pt(lw_pt)
        if dashed:
            sh.line.dash_style = MSO_LINE_DASH_STYLE.ROUND_DOT
        if text:
            style_tf(sh.text_frame, text, pt=13.0, bold=True, color=stroke)
        return sh

    def add_poly_arrow(pts: list[tuple[float, float]], *, col: str = "#1D2733", lw_pt: float = 1.6, dashed: bool = False, arrow: bool = True) -> None:
        for i in range(len(pts) - 1):
            p0, p1 = pts[i], pts[i + 1]
            conn = slide.shapes.add_connector(1, I(p0[0]), I(p0[1]), I(p1[0]), I(p1[1]))
            conn.line.color.rgb = rgb(col)
            conn.line.width = Pt(lw_pt)
            if dashed:
                conn.line.dash_style = MSO_LINE_DASH_STYLE.DASH
        if arrow and len(pts) >= 2:
            p_prev, p_end = pts[-2], pts[-1]
            ang = math.atan2(p_end[1] - p_prev[1], p_end[0] - p_prev[0])
            hl, hw = 10.0, 5.5
            bx = p_end[0] - hl * math.cos(ang)
            by = p_end[1] - hl * math.sin(ang)
            p_l = (bx + hw * math.sin(ang), by - hw * math.cos(ang))
            p_r = (bx - hw * math.sin(ang), by + hw * math.cos(ang))
            add_poly([p_end, p_l, p_r], fill=col, stroke=col, lw_pt=0.5)

    def add_cube(x: float, y: float, w: float, h: float, dx: float = 24.0, dy: float = -22.0) -> None:
        mx, my = dx * 0.5, dy * 0.5
        add_poly([(x + mx, y + my), (x + dx, y + dy), (x + w + dx, y + dy), (x + w + mx, y + my)], fill="#E7ECF2", stroke="#52657A", lw_pt=1.0)
        add_poly([(x + w + mx, y + my), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w + mx, y + h + my)], fill="#CFD8E3", stroke="#52657A", lw_pt=1.0)
        add_poly([(x, y), (x + mx, y + my), (x + w + mx, y + my), (x + w, y)], fill="#B6DCFE", stroke="#1B4F8C", lw_pt=1.1)
        add_poly([(x + w, y), (x + w + mx, y + my), (x + w + mx, y + h + my), (x + w, y + h)], fill="#67AAF0", stroke="#1B4F8C", lw_pt=1.1)
        add_box(x, y, w, h, "", fill="#8EC5FC", stroke="#1B4F8C", lw_pt=1.3, rounded=False)

    # Top Macro Container, Callout Fans & Header
    add_box(18, 42, 1564, 356, "", fill="#FAFBFD", stroke="#173A6A", lw_pt=1.6, adj=0.04)
    add_poly([(1018, 326), (1108, 326), (1092, 404), (780, 454), (28, 454), (994, 404)], fill="#E0F4F0", stroke=None)
    add_poly([(1154, 326), (1244, 326), (1264, 404), (1572, 454), (820, 454), (1138, 404)], fill="#EFE8FB", stroke=None)
    add_box(390, 18, 820, 42, "End-to-End Swin-OMA-Flow Macro Pipeline (Symbol-Level Multi-Subchannel JSCC)",
            fill="#EDF4FC", stroke="#173A6A", lw_pt=1.6, pt=12.5, bold=True, tcol="#102C54", adj=0.35)

    # 1) Source Image
    add_label(34, 86, 128, 46, "Source RGB\nImage x", pt=11.0, bold=True)
    add_box(38, 138, 120, 154, "", fill="#FFFFFF", stroke="#173A6A", lw_pt=1.5, rounded=False)
    slide.shapes.add_picture(io.BytesIO(thumbs["src"][0]), I(40), I(140), width=I(116), height=I(150))
    add_label(34, 298, 128, 28, "3 × H × W", pt=10.0, tcol="#2E3B4E")
    add_poly_arrow([(158, 216), (185, 216)])

    # 2) Encoder Trapezoid
    add_poly([(186, 84), (324, 122), (324, 310), (186, 348)], fill="#D8EAFA", stroke="#1B4F8C", lw_pt=1.6)
    add_label(190, 126, 130, 52, "SwinJSCC\nEncoder E_φ", pt=11.2, bold=True, tcol="#102E56")
    add_box(198, 188, 114, 36, "ModNet(γ_nom)", fill="#BDD9F7", stroke="#1B4F8C", lw_pt=1.1, pt=9.5, bold=True, tcol="#102E56", adj=0.3)
    add_box(198, 234, 114, 48, "Nested CBR I_k\nk ∈ {32, 64, 96}", fill="#BDD9F7", stroke="#1B4F8C", lw_pt=1.1, pt=9.0, bold=True, tcol="#102E56", adj=0.25)
    add_poly_arrow([(324, 216), (352, 216)])

    # 3) Cube z_clean
    add_label(348, 118, 98, 28, "z_clean", pt=12.0, bold=True, tcol="#102E56")
    add_cube(354, 180, 62, 76)
    add_label(334, 268, 126, 42, "320 × H_s × W_s\n(Active k + Masked)", pt=9.0, tcol="#2E3B4E")
    add_poly_arrow([(442, 216), (469, 216)])

    # 4) 16 x 256 Frame Card
    add_box(470, 74, 336, 298, "16 × 256 Frame X_f  (E[|X|²] = 1)", fill="#FFFFFF", stroke="#173A6A", lw_pt=1.6, pt=11.5, bold=True, tcol="#102E56", adj=0.05, v_top=True)
    add_label(480, 114, 162, 34, "Subband–Slot Matrix\n(16 subbands × 256 slots)", pt=8.8, bold=True)
    ring_cols = ["#1E8A8A", "#2F72B8", "#E09F00", "#163B6C"]
    payload_cols = ["#B8DCFA", "#C4E5F4", "#CEECE4", "#DCEFD0", "#F3EBC4", "#F8D9B8", "#F4C4BA"]
    for ri in range(7):
        for ci in range(8):
            fc_c = ring_cols[(ri + ci) % 4] if ci < 2 else (payload_cols[ri] if ci < 7 else "#F7D479")
            add_box(508 + ci * 14.5, 155 + ri * 16.5, 13.3, 15.3, "", fill=fc_c, stroke="#4A607A", lw_pt=0.45, rounded=False)
    add_label(480, 274, 168, 24, "4-Ring (1.56%) | Payload | Hdr", pt=8.0, bold=True, tcol="#1B4F8C")

    add_label(648, 114, 152, 34, f"Multi-Ring Pilot Bank\n{r_txt}", pt=8.4, bold=True)
    for idx_r, nr in enumerate([rv / max(radii[-1], 1e-6) for rv in radii]):
        add_circle(726, 214, 51.0 * nr, fill=None, stroke=ring_cols[idx_r], lw_pt=1.1, dashed=True)
    add_label(648, 274, 152, 24, "(or 2-Ring G_{12,b} ≡ 0)", pt=8.0, bold=True, tcol="#18786C")
    add_box(490, 310, 296, 42, "10-bit log₂ AGC  |  [32, 10, 12] BCH Header", fill="#FCE49C", stroke="#B77D04", lw_pt=1.3, pt=9.5, bold=True, tcol="#543800", adj=0.38)
    add_poly_arrow([(806, 216), (831, 216)])

    # 5-8) RF Link, Frontend, Refiner, Decoder
    add_box(832, 92, 150, 252, "Symbol-Level\nBaseband RF Link\n───────────\nC1: Clean AWGN\nC2: Rapp SSPA\nC3: Middleton-A\nC4: RF I/Q + SB Φ\nC5: Fading + CQI\n(Held-Out Test Laws)",
            fill="#FADAD6", stroke="#B64342", lw_pt=1.6, pt=9.5, bold=True, tcol="#3B1616", adj=0.08)
    add_poly_arrow([(982, 216), (1007, 216)])
    add_box(1008, 108, 110, 218, "Gated\nWL-DA\nOperator\nFrontend\n\n[Stage 1A]", fill="#CBECE6", stroke="#18786C", lw_pt=1.6, pt=11.0, bold=True, tcol="#0D4F47", adj=0.10)
    add_poly_arrow([(1118, 216), (1143, 216)])
    add_box(1144, 108, 110, 218, "α-Control\n320-ch\nLatent\nRefiner\n\n[Stage 1B]", fill="#E4D7F8", stroke="#633CA0", lw_pt=1.6, pt=11.0, bold=True, tcol="#3A1D6E", adj=0.10)
    add_poly_arrow([(1254, 216), (1279, 216)])
    add_poly([(1280, 122), (1404, 84), (1404, 348), (1280, 310)], fill="#D8EAFA", stroke="#1B4F8C", lw_pt=1.6)
    add_label(1284, 134, 116, 126, "SwinJSCC\nDecoder D_ψ\n+\nRank-24\nα-LoRA", pt=10.8, bold=True, tcol="#102E56")
    add_box(1292, 262, 104, 32, "ModNet(γ̂_est)", fill="#BDD9F7", stroke="#1B4F8C", lw_pt=1.0, pt=8.8, bold=True, tcol="#102E56", adj=0.3)
    add_poly_arrow([(1404, 216), (1426, 216)])

    # 9) Dual Output Thumbnails
    add_label(1424, 82, 148, 46, "Reconstructed\nImage x̂(α)", pt=10.8, bold=True)
    add_box(1427, 134, 67, 136, "", fill="#FFFFFF", stroke="#1B4F8C", lw_pt=1.4, rounded=False)
    slide.shapes.add_picture(io.BytesIO(thumbs["det"][0]), I(1428.5), I(135.5), width=I(64), height=I(133))
    add_box(1502, 134, 67, 136, "", fill="#FFFFFF", stroke="#633CA0", lw_pt=1.4, rounded=False)
    slide.shapes.add_picture(io.BytesIO(thumbs["perc"][0]), I(1503.5), I(135.5), width=I(64), height=I(133))
    for gi, gcol in enumerate(["#6CB8F6", "#86CFA0", "#BEE3A8", "#FCE08B", "#F6B989", "#F29B88"]):
        add_box(1428 + gi * (140.0 / 6.0), 282, 140.0 / 6.0, 15, "", fill=gcol, stroke=gcol, lw_pt=0.2, rounded=False)
    add_label(1418, 302, 160, 38, "Distortion (α=0) ↔ Perception (α=1)", pt=8.8, bold=True)

    # Panel (a)
    add_box(18, 454, 770, 464, "(a) Stage-1A Dual-Anchor WL-DA & Zero-Residual Gated Operator Frontend",
            fill="#F3FAF8", stroke="#18786C", lw_pt=1.6, dashed=True, pt=12.5, bold=True, tcol="#0D4F47", adj=0.04, v_top=True)
    add_box(32, 626, 102, 66, "(Y^(p), Y^(d))\n16×R, 16×N_d", fill="#FFFFFF", stroke="#173A6A", lw_pt=1.5, pt=10.0, bold=True)
    add_box(176, 516, 306, 64, "Unclipped Subband-LMMSE Anchor\nŜ_LMMSE, ν_b, γ̂_lin (Step-0: ΔS_θ ≡ 0)", fill="#D8EAFA", stroke="#1B4F8C", lw_pt=1.5, pt=9.5, bold=True, tcol="#102E56")
    add_box(176, 618, 306, 80, "2×2 Pilot WL-Gram + O(N_d) Circularity WL-DA\nPool c_{2,b} | Gate g_WL = clip((|η₀|−0.042)/0.032)\nOutputs: η̄_DA, d_WL, ΔŜ_WL", fill="#CBECE6", stroke="#18786C", lw_pt=1.5, pt=9.0, bold=True, tcol="#0D4F47")
    add_box(516, 622, 162, 58, "Standalone WL-DA\nŜ_LMMSE + d_WL (27.70 dB)", fill="#E7F7F4", stroke="#18786C", lw_pt=1.2, dashed=True, pt=8.8, bold=True, tcol="#0D4F47")
    add_box(176, 728, 232, 78, "Wideband Operator\nTransformer (3-L, 192d)\n16R Probes → 8-Query Pool C_op", fill="#E2E8FA", stroke="#274488", lw_pt=1.5, pt=9.5, bold=True, tcol="#182C61")
    add_box(448, 728, 166, 78, "21-d Symbol MLP f_θ\nRadial, S̃_LS*, ΔŜ_WL\n(Zero-Init Last Layer)", fill="#E2E8FA", stroke="#274488", lw_pt=1.5, pt=9.0, bold=True, tcol="#182C61")
    add_circle(659, 768, 17, "×")
    add_circle(706, 548, 18, "+")
    add_label(752, 530, 34, 34, "Ŝ", pt=13.0, bold=True, tcol="#102E56")
    add_box(320, 843, 148, 48, "Stop-Grad sg[·]\n∇_{φ,θ} L_unc ≡ 0", fill="#FFF3D6", stroke="#B86208", lw_pt=1.3, dashed=True, pt=9.0, bold=True, tcol="#8A4600")
    add_box(504, 842, 264, 50, "Detached Error Readouts\n(σ̂_ch, σ̂_sym) → Stage-1B & BCH Weight", fill="#FFF3D6", stroke="#B86208", lw_pt=1.3, dashed=True, pt=8.8, bold=True, tcol="#6E3700")

    add_poly_arrow([(134, 659), (150, 659), (150, 548), (176, 548)], col="#1B4F8C")
    add_poly_arrow([(134, 659), (176, 659)], col="#18786C")
    add_poly_arrow([(134, 659), (150, 659), (150, 768), (176, 768)], col="#1B4F8C")
    add_poly_arrow([(482, 548), (688, 548)], col="#1B4F8C")
    add_poly_arrow([(482, 651), (516, 651)], col="#18786C", dashed=True)
    add_poly_arrow([(292, 698), (292, 728)], col="#18786C")
    add_poly_arrow([(482, 676), (498, 676), (498, 728)], col="#18786C")
    add_poly_arrow([(408, 768), (448, 768)], col="#274488")
    add_poly_arrow([(614, 768), (642, 768)], col="#274488")
    add_poly_arrow([(676, 768), (706, 768), (706, 566)], col="#1B4F8C")
    add_poly_arrow([(724, 548), (756, 548)], col="#1D2733")
    add_poly_arrow([(250, 806), (250, 868), (320, 868)], col="#B86208", dashed=True)
    add_poly_arrow([(468, 868), (504, 868)], col="#B86208", dashed=True)

    # Panel (b)
    add_box(812, 454, 770, 464, "(b) Stage-1B Single-Model α-Controllable Latent Refiner & Rank-24 LoRA",
            fill="#F8F5FD", stroke="#633CA0", lw_pt=1.6, dashed=True, pt=12.5, bold=True, tcol="#3A1D6E", adj=0.04, v_top=True)
    add_label(832, 576, 108, 28, "(z₀, Σ, M_k)", pt=11.5, bold=True, tcol="#102E56")
    add_cube(842, 640, 64, 78)
    add_label(824, 728, 124, 40, "320 × H_s × W_s\n(Frozen Stage-1A)", pt=8.8, tcol="#2E3B4E")
    add_label(956, 508, 276, 26, "Exact α = 0 Deterministic Bypass: (1 − α) z₀", pt=9.5, bold=True, tcol="#1B4F8C")
    add_box(972, 598, 182, 160, "1-Pass DirectRefiner v_ψ\n[Primary: 4× Swin-Latent]\n[Alt: K-Step Velocity Flow]\n+ Adapter g_ω(c_cond)", fill="#E4D7F8", stroke="#633CA0", lw_pt=1.5, pt=9.5, bold=True, tcol="#311761", adj=0.08)
    add_box(848, 832, 312, 56, "Stage-1A Operator & Rate Conditioning\nProj(C_op) + c_cond = [γ̂_est/15, σ̂_ch, σ̄_k, k/96]", fill="#EDE4FA", stroke="#633CA0", lw_pt=1.3, dashed=True, pt=8.8, bold=True, tcol="#3A1D6E")
    add_box(1182, 624, 110, 108, "z_dec(α)\n(1 − α) z₀\n+ α z_perc", fill="#E5F6E8", stroke="#256F3A", lw_pt=1.5, pt=10.5, bold=True, tcol="#195229")
    add_box(1338, 550, 152, 72, "Frozen Base W₀\nSwin Decoder D_ψ", fill="#D8EAFA", stroke="#1B4F8C", lw_pt=1.5, pt=10.0, bold=True, tcol="#102E56")
    add_poly([(1338, 718), (1414, 744), (1490, 718), (1490, 830), (1414, 804), (1338, 830)],
             fill="#FAD6A5", stroke="#B86208", lw_pt=1.6, text="α · B · A\n(Rank-24 LoRA)", pt=10.2, tcol="#6E3700")
    add_circle(1522, 678, 17.5, "+")
    add_label(1538, 632, 44, 28, "x̂(α)", pt=11.5, bold=True, tcol="#102E56")

    add_poly_arrow([(930, 678), (948, 678), (948, 540), (1237, 540), (1237, 624)], col="#1B4F8C")
    add_poly_arrow([(930, 678), (972, 678)], col="#633CA0")
    add_poly_arrow([(1063, 832), (1063, 758)], col="#633CA0", dashed=True)
    add_poly_arrow([(1154, 678), (1182, 678)], col="#633CA0")
    add_poly_arrow([(1292, 678), (1312, 678), (1312, 586), (1338, 586)], col="#1B4F8C")
    add_poly_arrow([(1292, 678), (1312, 678), (1312, 774), (1338, 774)], col="#B86208")
    add_poly_arrow([(1490, 586), (1522, 586), (1522, 660)], col="#1B4F8C")
    add_poly_arrow([(1490, 774), (1522, 774), (1522, 696)], col="#B86208")
    add_poly_arrow([(1540, 678), (1564, 678)], col="#1D2733")

    prs.save(str(out_pptx))
    return True


def build_all_figA0(
    res: dict[str, Any] | None = None,
    extra_png_paths: list[Path] | None = None,
) -> dict[str, Path]:
    if res is None and RES_PATH.exists():
        res = json.loads(RES_PATH.read_text())
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    thumbs = _load_thumbs()

    svg_path = FIG_DIR / "figA0_system_architecture.svg"
    drawio_path = FIG_DIR / "figA0_system_architecture.drawio"
    pptx_path = FIG_DIR / "figA0_system_architecture.pptx"
    pdf_path = FIG_DIR / "figA0_system_architecture.pdf"
    png_path = FIG_DIR / "figA0_system_architecture.png"

    render_vector_pdf_svg_png(res, thumbs, svg_path, pdf_path, png_path, extra_png_paths=extra_png_paths)

    drawio_txt = build_drawio(res, thumbs)
    drawio_path.write_text(drawio_txt, encoding="utf-8")

    pptx_ok = build_pptx(pptx_path, res, thumbs)
    if not pptx_ok:
        uv_bin = shutil.which("uv") or str(Path.home() / ".local/bin/uv")
        if Path(uv_bin).exists():
            subprocess.run(
                [uv_bin, "run", "--offline", "--with", "python-pptx", "--with", "pillow", "python3", str(Path(__file__).resolve()), "--pptx-only"],
                check=False,
            )

    print(
        f"[EditableFigA0] Exported SVG ({svg_path.stat().st_size // 1024} KB, editable text), "
        f"Draw.io ({drawio_path.stat().st_size // 1024} KB), "
        f"PPTX ({pptx_path.stat().st_size // 1024 if pptx_path.exists() else 0} KB), "
        f"PDF ({pdf_path.stat().st_size // 1024} KB, Type-42 vector), "
        f"PNG ({png_path.stat().st_size // 1024} KB, 600 DPI)",
        flush=True,
    )
    return {
        "svg": svg_path,
        "drawio": drawio_path,
        "pptx": pptx_path,
        "pdf": pdf_path,
        "png": png_path,
    }


if __name__ == "__main__":
    if "--pptx-only" in sys.argv:
        res_d = json.loads(RES_PATH.read_text()) if RES_PATH.exists() else None
        ok = build_pptx(FIG_DIR / "figA0_system_architecture.pptx", res_d, _load_thumbs(with_array=False))
        sys.exit(0 if ok else 1)
    build_all_figA0()
