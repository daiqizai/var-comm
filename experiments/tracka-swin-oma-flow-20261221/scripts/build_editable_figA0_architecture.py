"""Figure 1 (IEEE TCCN Revision). One unified scene for TikZ, SVG, PDF, PNG, PowerPoint, and diagrams.net.

Depicts the focused TCCN architecture (without perceptual LoRA in Fig. 1):
  - Structured Dual-Domain Pilot Bank (`2D Chu-CO-4Ring`, 1.56% fixed probes, 0 dB column PAPR)
    and complementary Unitary QPSK Payload Rotation (`s_{bd} in {+-1, +-j}`), operating under
    public nominal scalar SNR `gamma_{nom}` and 10-bit frame AGC without impairment labels.
  - Parallel Impairment-Adaptive Receivers observing the identical received subband frame `(Y_p, Y_d)`:
      (I)  Hua-Inspired Subband ICL Equalizer (3-layer 128-D in-context Transformer; primary testbed
           isolating multi-ring pilot and scrambling effects).
      (II) Observable & Intervenable Gated WL-DA Equalizer (continuous circularity gate `g_{WL} in [0,1]`
           with causal intervention hook `g <- {g_{WL}, 0, 1, g*_{val}}`, explicit control arrows to
           `(1 - g)` subband LMMSE smoothing and `g` WL conjugate mirror cancellation, plus 64-probe
           operator residual scaling linearly as `O((BR)^2 + B N_d)`).

Exact 1:1 IEEE double-column width: 1032 * 0.5 bp = 516.0 bp (182.0 mm).
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unicodedata
import xml.etree.ElementTree as ET

os.environ["CUDA_VISIBLE_DEVICES"] = ""
from v31_publication_data import CAL, CACHE, D, FIG, W, constellation

STEM = "figA0_system_architecture"
WIDTH = 1032
HEIGHT = 820

TECTONIC_BIN = Path("/root/.liulu-isolated/home/.local/bin/tectonic")
PYMUPDF_PYTHON = Path("/root/.liulu-isolated/cache/uv/archive-v0/n-TekyK3yW_EXu1r/bin/python3")

# Harmonized low-saturation semantic palette (print- and grayscale-safe)
INK = "162638"
WIRE = "283E56"
SUB = "52657A"
RULE = "B8C8D8"
WHITE = "FFFFFF"

BLUE = "1B5AA3"      # Mechanism 1: Structured Dual-Domain 2D Chu Pilots & Unitary QPSK
PURPLE = "5B3E96"    # Mechanism 2: Receiver I — Hua-Inspired Subband ICL (Primary Testbed)
TEAL = "117864"      # Mechanism 3: Receiver II — Observable & Intervenable Gated WL-DA
AMBER = "B8500B"     # Causal Gate Intervention Switch g <- {0, 1, g*}
CRIMSON = "B2182B"   # Unknown RF Impairments & High-PAPR Clipping Warning

RING_COLORS = ("B2182B", "C97A10", "117864", "1B5AA3")
ROI = (102, 114, 228, 177)
RX_BRANCH_IMAGES = ("kodim08_chu_icl", "kodim08_det_a0", "kodim08_perc_a1")

# Palettes: (top_fill, bottom_fill_or_None, border_stroke)
# NOTE: end != fill is used ONLY on axis-aligned rect items so editable_svg()
# preserves exact 1-to-1 shading replacement (`len(patches) == len(gradients)`).
PLATFORM_BG = ("F9FBFD", "EFF4FA", WIRE)
ICE_BOX = ("FFFFFF", "F1F6FC", "93B0CA")
SKY_BOX = ("F3F8FF", "DCEBFC", "4D88C8")
IRIS_BOX = ("FAF8FF", "EAE2FC", "7C5DC0")
MINT_BOX = ("F2FBF8", "D6F1E8", "429B86")
HONEY_BOX = ("FFFBF5", "FCE6CB", "D4833E")
ROSE_BOX = ("FFF6F7", "FBE4E8", "D699A5")

CARD_SKY = ("F7FBFF", None, "7BA7D7")
CARD_IRIS = ("FAF8FF", None, "8E74C8")
CARD_MINT = ("F5FCF9", None, "6EB5A3")


class Drawing:
    """Ordered vector primitives with semantic group tags for TikZ, SVG, PPTX, and Draw.io."""

    def __init__(self):
        self.items: list[dict] = []
        self.dx = 0.0
        self.dy = 0.0
        self.group = ""

    def origin(self, dx: float = 0.0, dy: float = 0.0):
        self.dx = float(dx)
        self.dy = float(dy)

    def add(self, kind: str, **attrs):
        if "points" in attrs:
            attrs["points"] = [
                [round(x + self.dx, 3), round(y + self.dy, 3)]
                for x, y in attrs["points"]
            ]
        else:
            attrs["x"] = round(attrs["x"] + self.dx, 3)
            attrs["y"] = round(attrs["y"] + self.dy, 3)
            attrs["w"] = round(attrs["w"], 3)
            attrs["h"] = round(attrs["h"], 3)
        self.items.append(dict(kind=kind, group=self.group, **attrs))

    def box(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        palette=ICE_BOX,
        r: float = 5.0,
        lw: float = 1.25,
        shadow: bool = False,
        **kw,
    ):
        fill, end, stroke = palette
        data = dict(x=x, y=y, w=w, h=h, fill=fill, stroke=stroke, radius=r, lw=lw, shadow=shadow, **kw)
        if end and end != fill:
            data["end"] = end
        self.add("rect", **data)

    def solid(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: str | None,
        r: float = 0.0,
        stroke: str | None = None,
        lw: float = 1.0,
        **kw,
    ):
        data = dict(x=x, y=y, w=w, h=h, radius=r, **kw)
        if fill is not None:
            data["fill"] = fill
        if stroke is not None:
            data["stroke"] = stroke
            data["lw"] = lw
        self.add("rect", **data)

    def poly(
        self,
        points,
        fill: str | None = None,
        stroke: str | None = None,
        lw: float = 1.2,
        **kw,
    ):
        data = dict(points=points, **kw)
        if fill is not None:
            data["fill"] = fill
        if stroke is not None:
            data["stroke"] = stroke
            data["lw"] = lw
        self.add("poly", **data)

    def circle(
        self,
        x: float,
        y: float,
        r: float,
        fill: str | None = WHITE,
        stroke: str | None = None,
        lw: float = 1.2,
        **kw,
    ):
        data = dict(x=x - r, y=y - r, w=2 * r, h=2 * r, **kw)
        if fill is not None:
            data["fill"] = fill
        if stroke is not None:
            data["stroke"] = stroke
            data["lw"] = lw
        self.add("ellipse", **data)

    def path(self, *points, color: str = WIRE, lw: float = 1.6, arrow: bool = False, **kw):
        self.add("line", points=points, stroke=color, lw=lw, arrow=arrow, **kw)

    def arrow(self, *points, color: str = WIRE, lw: float = 1.65, **kw):
        self.path(*points, color=color, lw=lw, arrow=True, **kw)

    def label(
        self,
        x: float,
        y: float,
        w: float,
        text: str,
        size: float = 13.0,
        *,
        tex: str | None = None,
        color: str = INK,
        bold: bool = False,
        align: bool | str = "center",
        angle: float = 0.0,
    ):
        h = size * 1.22
        left = x - {"left": 0.0, "center": 0.5, "right": 1.0}[str(align)] * w
        self.add(
            "text",
            x=left,
            y=y - h / 2.0,
            w=w,
            h=h,
            text=text,
            tex=tex,
            size=size,
            color=color,
            bold=bold,
            align=str(align),
            angle=angle,
        )

    def photo(self, x: float, y: float, w: float, filename: str, edge: str):
        h = w * 260.0 / 325.0
        self.solid(x - 2.0, y - 2.0, w + 4.0, h + 4.0, WHITE, r=3.0, stroke=edge, lw=1.35)
        self.add("image", file=filename, x=x, y=y, w=w, h=h)
        return h

    def plus_op(self, x: float, y: float, r: float = 8.5, stroke: str = WIRE, fill: str = WHITE):
        self.circle(x, y, r, fill=fill, stroke=stroke, lw=1.45)
        a = r * 0.52
        self.path((x - a, y), (x + a, y), color=stroke, lw=1.55)
        self.path((x, y - a), (x, y + a), color=stroke, lw=1.55)

    def lock_icon(self, x: float, y: float, scale: float = 0.80, color: str = WIRE):
        s = scale
        shackle = [(x - 4.6 * s, y)]
        for i in range(13):
            ang = math.pi * i / 12.0
            shackle.append((x - 4.6 * s * math.cos(ang), y - s * (3.2 + 4.4 * math.sin(ang))))
        shackle.append((x + 4.6 * s, y))
        self.path(*shackle, color=color, lw=1.7 * s)
        self.solid(x - 7.2 * s, y - 1.2 * s, 14.4 * s, 10.6 * s, color, r=1.8 * s)
        self.circle(x, y + 3.2 * s, 1.5 * s, fill=WHITE)
        self.path((x, y + 3.4 * s), (x, y + 6.3 * s), color=WHITE, lw=1.5 * s)

    def badge(self, x: float, y: float, n: int, color: str, r: float = 10.5):
        self.circle(x, y, r + 1.5, fill=WHITE)
        self.circle(x, y, r, fill=color)
        self.label(x, y, r * 1.8, str(n), size=r * 1.22, color=WHITE, bold=True)


def draw_title_banner(d: Drawing):
    d.group = "Title banner"
    d.path((16, 22), (122, 22), color=RULE, lw=1.4)
    d.circle(128, 22, 2.4, fill=BLUE)
    d.label(
        516,
        22,
        756,
        "Structured Dual-Domain Pilot Probing & Parallel Impairment-Adaptive JSCC",
        size=18.2,
        bold=True,
        color=INK,
    )
    d.circle(904, 22, 2.4, fill=TEAL)
    d.path((910, 22), (1016, 22), color=RULE, lw=1.4)


def draw_tx_inputs(d: Drawing):
    """Left column: RGB Source image + Public Protocol Side Information (no impairment label)."""
    d.group = "TX source and public side information"
    # Card 0: RGB Image Source
    d.box(14, 50, 92, 128, ICE_BOX, r=6, lw=1.3)
    d.solid(14, 50, 92, 21, "E3ECF5", r=5, stroke="93B0CA", lw=1.1)
    d.label(60, 60.5, 86, "Source RGB x", size=12.2, tex=r"Source $\mathbf{x}$", bold=True, color=INK)
    d.photo(21, 80, 78, "kodim08_src.png", "7D99B5")
    d.label(60, 160, 86, "kodim08 RGB", size=11.0, color=SUB)

    # Card 1: Public Side Info (nominal SNR + rate/frame structure + 10-bit gain; NO impairment ID)
    d.box(14, 188, 92, 124, ICE_BOX, r=6, lw=1.3)
    d.solid(14, 188, 92, 21, "E3ECF5", r=5, stroke="93B0CA", lw=1.1)
    d.label(60, 198.5, 86, "Public Side Info", size=11.6, bold=True, color=INK)
    d.solid(20, 215, 80, 90, WHITE, r=4, stroke="BDCDDD", lw=1.0)
    d.label(60, 229, 74, "Nominal γ_{nom}", size=11.2, tex=r"Nominal $\gamma_{\mathrm{nom}}$", bold=True, color=BLUE)
    d.label(60, 248, 74, "Rate k · 10b AGC", size=10.2, tex=r"Rate $k$ $\cdot$ 10b AGC", color=SUB)
    d.solid(24, 263, 72, 35, "FDF1F3", r=3.5, stroke="DDA2AE", lw=0.9)
    d.label(60, 273.5, 68, "No law ID", size=10.6, bold=True, color=CRIMSON)
    d.label(60, 289.5, 68, "0 CSI fb.", size=10.4, bold=True, color=CRIMSON)


def draw_isometric_tensor_cube(d: Drawing, x0: float, y0: float):
    """3D isometric stacked feature tensor slices (k active vs 320-k unsent)."""
    w_face, h_face = 36.0, 54.0
    thick_x, thick_y = 5.0, 3.4
    slabs = [
        (True, "1B5AA3", "5C9CE0", "13437D", "0F3566"),
        (True, "3276C2", "78B2EC", "215899", "164680"),
        (True, "5D9CE0", "9CC8F5", "407BBF", "2962A3"),
        (False, "E2E9F0", "F1F5F9", "CBD5E1", "98AABF"),
        (False, "E2E9F0", "F1F5F9", "CBD5E1", "98AABF"),
        (False, "E2E9F0", "F1F5F9", "CBD5E1", "98AABF"),
        (False, "E2E9F0", "F1F5F9", "CBD5E1", "98AABF"),
    ]
    for idx in range(len(slabs) - 1, -1, -1):
        _, f_col, t_col, s_col, edge = slabs[idx]
        sx = x0 + idx * (thick_x + 1.2)
        sy = y0 - idx * (thick_y + 0.45)
        d.solid(sx, sy, w_face, h_face, f_col, stroke=edge, lw=0.9)
        d.poly(
            [(sx, sy), (sx + thick_x, sy - thick_y), (sx + w_face + thick_x, sy - thick_y), (sx + w_face, sy)],
            fill=t_col,
            stroke=edge,
            lw=0.85,
        )
        d.poly(
            [
                (sx + w_face, sy),
                (sx + w_face + thick_x, sy - thick_y),
                (sx + w_face + thick_x, sy + h_face - thick_y),
                (sx + w_face, sy + h_face),
            ],
            fill=s_col,
            stroke=edge,
            lw=0.85,
        )
    for gx in range(1, 4):
        px = x0 + gx * (w_face / 4.0)
        d.path((px, y0 + 1), (px, y0 + h_face - 1), color="5C9CE0", lw=0.6)
    for gy in range(1, 5):
        py = y0 + gy * (h_face / 5.0)
        d.path((x0 + 1, py), (x0 + w_face - 1, py), color="5C9CE0", lw=0.6)


def draw_transceiver_platform(d: Drawing):
    """Top Tier Framed Platform: TX Probing -> Unknown RF Link -> Parallel ICL & Gated WL-DA -> Decoder."""
    d.group = "Framed parallel-receiver transceiver platform"
    d.box(116, 50, 714, 262, PLATFORM_BG, r=9, lw=2.0, shadow=True)
    d.solid(116, 50, 714, 23, "DCE5F0", r=8, stroke=WIRE, lw=1.35)
    d.solid(117, 64, 712, 9, "DCE5F0")
    d.path((116, 73), (830, 73), color=WIRE, lw=1.15)
    d.label(
        473,
        61.5,
        694,
        "Fixed Dual-Domain Pilot Protocol & Parallel Impairment-Adaptive Receivers",
        size=13.2,
        bold=True,
        color=INK,
    )

    cy = 180.0

    # --- Stage A: Jointly Tuned SwinJSCC Encoder E_phi (x = 126..198) ---
    d.group = "SwinJSCC encoder and rate mask"
    enc_pts = [(126, cy - 44), (198, cy - 31), (198, cy + 31), (126, cy + 44)]
    d.poly(enc_pts, fill="E7EEF6", stroke="6B85A0", lw=1.4)
    d.label(161, cy - 17, 64, "Tuned", size=10.4, color=SUB)
    d.label(161, cy + 1, 66, "SwinJSCC", size=12.2, bold=True, color=INK)
    d.label(161, cy + 19, 66, "Encoder E_{φ}", size=11.4, tex=r"Encoder $E_\phi$", color=INK)

    # Arrows from Source RGB and Nominal CQI into Encoder
    d.arrow((106, 148), (126, 148), color=WIRE, lw=1.6)
    d.arrow((106, 250), (162, 250), (162, cy + 38), color=BLUE, lw=1.45)
    d.solid(123, 259, 78, 19, WHITE, r=4, stroke="B8C9DA", lw=0.9)
    d.label(162, 268.5, 74, "γ_{nom} cond.", size=10.6, tex=r"$\gamma_{\mathrm{nom}}$ cond.", color=SUB)

    # --- Stage B: 3D Isometric Rate-Masked Tensor Cube (x = 210..300) ---
    d.arrow((198, cy), (213, cy), color=WIRE, lw=1.6)
    d.label(256, 94, 92, "k ∈ {32,64,96}", size=11.6, tex=r"$k\in\{32,64,96\}$", bold=True, color=BLUE)
    draw_isometric_tensor_cube(d, x0=216, y0=150)
    d.label(256, 218, 92, "k sent / 320-k", size=10.8, tex=r"$k$ sent / $320{-}k$", bold=True, color=BLUE)
    d.solid(214, 232, 84, 19, "EEF5FD", r=4, stroke="8AB4DE", lw=0.9)
    d.label(256, 241.5, 80, "10-bit AGC", size=10.8, bold=True, color=BLUE)
    d.label(256, 264, 90, "Public support", size=10.4, color=SUB)

    # --- Stage C [Badge 1]: 16x256 Subband Frame (4 Chu Pilots + 252 QPSK Payload) (x = 310..422) ---
    d.group = "16x256 subband-symbol frame matrix"
    d.arrow((297, cy), (310, cy), color=WIRE, lw=1.6)
    d.box(310, 82, 112, 218, SKY_BOX, r=6, lw=1.35)
    d.solid(310, 82, 112, 21, "D4E6FA", r=5, stroke="4D88C8", lw=1.1)
    d.label(366, 92.5, 106, "16×256 Frame", size=12.2, tex=r"$16{\times}256$ Frame", bold=True, color=BLUE)
    d.label(366, 113, 106, "B=16 subbands", size=10.8, tex=r"$B{=}16$ subbands", color=SUB)

    gx0, gy0 = 320.0, 125.0
    cell_w, cell_h = 7.2, 5.3
    d.solid(gx0 - 1.5, gy0 - 1.5, 12 * cell_w + 5.0, 16 * cell_h + 3.0, WHITE, r=2, stroke="7FA8D4", lw=0.9)
    qpsk_tints = ("BFD9F5", "9CC3EC", "D8E8FA", "ADCFF2")
    for row_b in range(16):
        ry = gy0 + row_b * cell_h
        for col_p in range(4):
            d.solid(gx0 + col_p * cell_w, ry, cell_w - 0.7, cell_h - 0.7, RING_COLORS[col_p])
        for col_d in range(8):
            tint = qpsk_tints[(row_b * 3 + col_d * 5) % 4]
            d.solid(gx0 + 2.0 + (4 + col_d) * cell_w, ry, cell_w - 0.7, cell_h - 0.7, tint)
    sep_x = gx0 + 4 * cell_w + 0.6
    d.path((sep_x, gy0 - 1.5), (sep_x, gy0 + 16 * cell_h + 1.5), color=WIRE, lw=1.05)

    d.label(334, 221, 32, "4 Chu", size=10.4, bold=True, color=BLUE)
    d.label(384, 221, 66, "252 QPSK", size=10.4, bold=True, color=INK)
    d.label(366, 242, 106, "1.56% fixed pilots", size=10.8, bold=True, color=BLUE)
    d.label(366, 261, 106, "0 dB col. PAPR", size=10.4, color=SUB)
    d.badge(366, 287, 1, BLUE, r=9.8)

    # --- Stage D: Unknown RF Impairment Link (SC & 16-pt OFDM) (x = 434..574) ---
    d.group = "Unknown RF impairment link"
    d.arrow((422, cy), (434, cy), color=WIRE, lw=1.6)
    d.box(434, 82, 140, 218, ROSE_BOX, r=6, lw=1.35)
    d.solid(434, 82, 140, 21, "F6D2D9", r=5, stroke="D699A5", lw=1.1)
    d.label(504, 92.5, 134, "Unknown RF Link", size=12.2, bold=True, color=CRIMSON)

    d.solid(440, 108, 62, 18, WHITE, r=3.5, stroke="CF8D9A", lw=0.9)
    d.label(471, 117, 58, "Single-Carr.", size=10.2, bold=True, color=INK)
    d.solid(506, 108, 62, 18, WHITE, r=3.5, stroke="6F9FD1", lw=0.9)
    d.label(537, 117, 58, "16-pt OFDM", size=10.2, bold=True, color=BLUE)

    # Mini Rapp PA saturation curve with 4 ring dots
    v_rings = constellation()
    radii = [abs(z) for z in v_rings]
    d.solid(440, 131, 128, 56, WHITE, r=4, stroke="DFB0BA", lw=0.9)
    ax_x0, ax_y0, ax_w, ax_h = 447.0, 180.0, 58.0, 39.0
    d.path((ax_x0, ax_y0 - ax_h), (ax_x0, ax_y0), (ax_x0 + ax_w, ax_y0), color="94A3B8", lw=0.95)
    d.path((ax_x0, ax_y0), (ax_x0 + 39, ax_y0 - 37), color="B0BEC5", lw=0.85, dash=True)
    d.path((ax_x0, ax_y0 - 31), (ax_x0 + ax_w, ax_y0 - 31), color="DDA0AC", lw=0.85, dash=True)
    rapp_pts = []
    for step in range(25):
        u = 2.4 * step / 24.0
        g = u / ((1.0 + u ** 4.0) ** 0.25)
        rapp_pts.append((ax_x0 + (u / 2.4) * (ax_w - 2.0), ax_y0 - g * 31.0))
    d.path(*rapp_pts, color=CRIMSON, lw=1.9)
    for r_val, r_col in zip(radii, RING_COLORS):
        u = r_val * 0.78
        g = u / ((1.0 + u ** 4.0) ** 0.25)
        d.circle(ax_x0 + (u / 2.4) * (ax_w - 2.0), ax_y0 - g * 31.0, 2.0, fill=r_col, stroke=WHITE, lw=0.45)
    d.label(536, 146, 56, "AM/AM", size=10.6, bold=True, color=CRIMSON)
    d.label(536, 162, 56, "PA knee", size=10.4, color=CRIMSON)
    d.label(536, 177, 58, "5 test laws:", size=9.8, color=SUB)

    for bx, by, bw, btxt in [
        (440, 193, 62, "AWGN 10dB"),
        (506, 193, 62, "Rapp PA"),
        (440, 216, 62, "Impulsive"),
        (506, 216, 62, "I/Q Imbal."),
        (440, 239, 128, "Multipath + Stale CQI"),
    ]:
        d.solid(bx, by, bw, 19, WHITE, r=3.5, stroke="D99CA8", lw=0.9)
        d.label(bx + bw / 2.0, by + 9.5, bw - 4, btxt, size=10.0, bold=True, color="872032")
    d.label(504, 272, 132, "Obs. Y = [Y_{p}, Y_{d}]", size=10.6, tex=r"Obs.\ $Y=[Y_p,Y_d]$", bold=True, color=INK)
    d.label(504, 289, 132, "Unlabelled per frame", size=10.0, color=SUB)

    # --- Stage E: Parallel Receiver Branches observing identical Y = [Y_p, Y_d] (x = 594..734) ---
    d.group = "Parallel Subband ICL and Gated WL-DA receivers"
    d.path((574, cy), (584, cy), color=WIRE, lw=1.65)
    d.circle(584, cy, 2.5, fill=WIRE)
    d.arrow((584, cy), (584, 128), (594, 128), color=PURPLE, lw=1.55)
    d.arrow((584, cy), (584, 238), (594, 238), color=TEAL, lw=1.55)

    # Branch I (Upper): Hua-Inspired Subband ICL (x = 594..734, y = 82..172)
    d.box(594, 82, 140, 90, IRIS_BOX, r=6, lw=1.35)
    d.solid(594, 82, 140, 20, "E2D6FA", r=5, stroke="7C5DC0", lw=1.1)
    d.badge(608, 92, 2, PURPLE, r=8.8)
    d.label(673, 92, 108, "I. Subband ICL", size=11.8, bold=True, color=PURPLE)
    d.solid(599, 108, 130, 20, WHITE, r=3.5, stroke="A792DC", lw=0.9)
    d.label(664, 118, 122, "LMMSE + Context [P, Y]", size=9.8, tex=r"LMMSE + Context $[P,Y]$", bold=True, color=INK)
    d.solid(599, 132, 130, 20, "EFE9FC", r=3.5, stroke="7C5DC0", lw=0.95)
    d.label(664, 142, 122, "3-L 128-D TF · QPSK^{-1}", size=9.4, tex=r"3-L 128-D TF $\cdot$ $\text{QPSK}^{-1}$", bold=True, color=PURPLE)
    d.label(664, 162, 128, "Primary pilot testbed", size=10.0, bold=True, color=SUB)

    # Branch II (Lower): Observable & Intervenable Gated WL-DA (x = 594..734, y = 180..300)
    d.box(594, 180, 140, 120, MINT_BOX, r=6, lw=1.35)
    d.solid(594, 180, 140, 20, "CBECE2", r=5, stroke="429B86", lw=1.1)
    d.badge(608, 190, 3, TEAL, r=8.8)
    d.label(673, 190, 108, "II. Gated WL-DA", size=11.8, bold=True, color=TEAL)

    # Gate chip + explicit dual arrows to Smooth and WL Conjugate chips!
    d.solid(614, 205, 100, 19, WHITE, r=3.5, stroke="429B86", lw=1.0)
    d.label(664, 214.5, 94, "Gate g_{WL} ∈ [0,1]", size=10.2, tex=r"Gate $g_{\mathrm{WL}}\in[0,1]$", bold=True, color=TEAL)
    # Two explicit control arrows from Gate into Smooth and WL Corr
    d.arrow((638, 224), (629, 238), color=WIRE, lw=1.3)
    d.arrow((690, 224), (699, 238), color=TEAL, lw=1.35)
    d.solid(600, 238, 62, 22, WHITE, r=3.5, stroke="8AB4C9", lw=0.9)
    d.label(631, 249, 58, "(1-g) Smooth", size=9.4, tex=r"$(1{-}g)$ Smooth", bold=True, color=INK)
    d.solid(666, 238, 62, 22, "DFF5EE", r=3.5, stroke="429B86", lw=0.95)
    d.label(697, 249, 58, "g WL Corr.", size=9.4, tex=r"$g$ WL Corr.", bold=True, color=TEAL)
    # Both feed 64-probe residual + QPSK^-1
    d.path((631, 260), (631, 267), (664, 267), color=TEAL, lw=1.15)
    d.path((697, 260), (697, 267), (664, 267), color=TEAL, lw=1.15)
    d.arrow((664, 267), (664, 273), color=TEAL, lw=1.15)
    d.solid(600, 273, 128, 20, "D6EFE7", r=3.5, stroke="429B86", lw=0.95)
    d.label(664, 283, 122, "64-Probe TF · O(B N_{d})", size=9.8, tex=r"64-Probe TF $\cdot$ $\mathcal{O}(B N_d)$", bold=True, color=TEAL)

    # --- Stage F: Arm-Matched SwinJSCC Decoder D_psi (no LoRA) (x = 750..822) ---
    d.group = "Arm-matched SwinJSCC decoder"
    d.arrow((734, 128), (750, 156), color=PURPLE, lw=1.5)
    d.arrow((734, 244), (750, 204), color=TEAL, lw=1.5)
    dec_pts = [(750, cy - 36), (822, cy - 50), (822, cy + 50), (750, cy + 36)]
    d.poly(dec_pts, fill="E7EEF6", stroke="6B85A0", lw=1.45)
    d.label(786, cy - 17, 68, "Per-Arm", size=10.6, color=SUB)
    d.label(786, cy + 1, 66, "SwinJSCC", size=11.8, bold=True, color=INK)
    d.label(786, cy + 18, 66, "Decoder D_{ψ}", size=11.0, tex=r"Decoder $D_\psi$", color=INK)
    d.solid(746, 245, 78, 42, WHITE, r=4.5, stroke="9DB2C7", lw=0.95)
    d.label(785, 257, 72, "1 ckpt / arm", size=10.0, bold=True, color=INK)
    d.label(785, 274, 72, "No link switch", size=9.8, color=SUB)


def draw_rx_parallel_outputs(d: Drawing):
    """Right column: Parallel Kodak reconstructions & loupes from Branch I (ICL) and Branch II (WL-DA)."""
    d.group = "Parallel ICL and WL-DA reconstructions"
    d.box(838, 50, 180, 262, ICE_BOX, r=8, lw=1.35)
    d.solid(838, 50, 180, 22, "E3ECF5", r=6, stroke="93B0CA", lw=1.1)
    d.label(928, 61, 172, "Parallel Reconstructions x̂", size=12.2, tex=r"Parallel Outputs $\hat{\mathbf{x}}$", bold=True, color=INK)

    d.path((822, 180), (831, 180), color=WIRE, lw=1.65)
    d.circle(831, 180, 2.5, fill=WIRE)

    left_roi, top_roi, right_roi, bot_roi = ROI
    det_x, det_w = 846.0, 68.0
    det_h = det_w * (bot_roi - top_roi) / (right_roi - left_roi)  # 34.0
    img_x, img_w = 924.0, 82.0

    branches = [
        (
            "kodim08_chu_icl",
            "I. Subband ICL x̂_{ICL}",
            r"I.\ Subband ICL $\hat{\mathbf{x}}_{\mathrm{ICL}}$",
            "4-Ring + QPSK (testbed)",
            "4-Ring + QPSK (testbed)",
            PURPLE,
            80.0,
        ),
        (
            "kodim08_det_a0",
            "II. Gated WL-DA x̂_{WL}",
            r"II.\ Gated WL-DA $\hat{\mathbf{x}}_{\mathrm{WL}}$",
            "Graph: 6.6× at N_{d}=1020",
            r"Graph: $6.6{\times}$ at $N_d{=}1020$",
            TEAL,
            192.0,
        ),
    ]
    for stem, plain_t, tex_t, sub_t, sub_tex, col, y_top in branches:
        d.label(928, y_top + 5, 168, plain_t, size=11.8, tex=tex_t, bold=True, color=col)
        d.label(928, y_top + 20, 168, sub_t, size=10.0, tex=sub_tex, color=SUB)

        iy = y_top + 30.0
        dy = iy + 15.0
        d.arrow((831, 180), (831, dy + det_h / 2.0), (det_x, dy + det_h / 2.0), color=col, lw=1.45)

        d.photo(img_x, iy, img_w, f"{stem}.png", col)
        rx0 = img_x + left_roi * img_w / 325.0
        rx1 = img_x + right_roi * img_w / 325.0
        ry0 = iy + top_roi * img_w / 325.0
        ry1 = iy + bot_roi * img_w / 325.0
        d.solid(rx0, ry0, rx1 - rx0, ry1 - ry0, None, stroke=WIRE, lw=2.0)
        d.solid(rx0, ry0, rx1 - rx0, ry1 - ry0, None, stroke="FFF176", lw=1.2)
        for sy_pt, ty_pt in ((ry0, dy), (ry1, dy + det_h)):
            d.path((rx0, sy_pt), (det_x + det_w, ty_pt), color=WHITE, lw=2.2)
            d.path((rx0, sy_pt), (det_x + det_w, ty_pt), color=col, lw=1.15)
        d.add("image", file=f"{stem}_detail.png", x=det_x, y=dy, w=det_w, h=det_h)
        d.solid(det_x, dy, det_w, det_h, None, stroke=col, lw=1.35)


def draw_inter_tier_ribbon(d: Drawing):
    """Calm editorial divider aligning Top-Tier modules 1, 2, 3 with Bottom-Tier Cards 1, 2, 3."""
    d.group = "Mechanism deep-dive index ribbon"
    d.box(14, 322, 1004, 22, ("F4F8FC", "ECF2F9", "BCCCE0"), r=4.5, lw=1.0)
    d.badge(42, 333, 1, BLUE, r=7.8)
    d.label(182, 333, 256, "Dual-Domain Pilots & Unitary QPSK", size=11.0, bold=True, color=BLUE)
    d.path((336, 326), (336, 340), color=RULE, lw=1.1)
    d.badge(362, 333, 2, PURPLE, r=7.8)
    d.label(512, 333, 276, "Receiver I: Subband ICL (Pilot Testbed)", size=11.0, bold=True, color=PURPLE)
    d.path((670, 326), (670, 340), color=RULE, lw=1.1)
    d.badge(696, 333, 3, TEAL, r=7.8)
    d.label(858, 333, 298, "Receiver II: Observable & Intervenable WL-DA", size=11.0, bold=True, color=TEAL)


def draw_card1_pilots_and_qpsk(d: Drawing):
    """Card 1: Structured Dual-Domain 2D Chu-CO-4Ring Pilots & Unitary QPSK Rotation."""
    d.group = "Card 1: Structured dual-domain pilots and QPSK rotation"
    x0, y0, w, h = 14.0, 354.0, 322.0, 424.0
    d.box(x0, y0, w, h, CARD_SKY, r=8, lw=1.4, shadow=True)
    d.solid(x0 + 12, y0, w - 24, 4.5, BLUE, r=2)

    d.solid(x0 + 8, y0 + 8, w - 16, 42, "DFECFB", r=5, stroke="7AA7D8", lw=1.1)
    d.badge(x0 + 26, y0 + 29, 1, BLUE, r=11.2)
    d.label(x0 + 44, y0 + 19, w - 58, "Structured Dual-Domain Pilot Bank", size=13.2, bold=True, color=BLUE, align="left")
    d.label(x0 + 44, y0 + 38, w - 58, "& Complementary Unitary QPSK Rotation", size=11.8, bold=True, color=INK, align="left")

    # Sub-panel 1A: 4-Ring Polar Constellation (with 1/2/4-ring note)
    v_rings = constellation()
    d.solid(24, 412, 130, 158, WHITE, r=5, stroke="B4CCE6", lw=1.05)
    d.label(89, 425, 122, "4-Ring Probe v", size=12.0, tex=r"4-Ring Probe $v$", bold=True, color=BLUE)
    pcx, pcy, pscale = 89.0, 491.0, 31.0
    d.path((pcx - 48, pcy), (pcx + 48, pcy), color="CBD5E1", lw=0.9)
    d.path((pcx, pcy - 48), (pcx, pcy + 48), color="CBD5E1", lw=0.9)
    for z_val, r_col in zip(v_rings, RING_COLORS):
        d.circle(pcx, pcy, abs(z_val) * pscale, fill=None, stroke=r_col, lw=0.95, dash=True)
    for z_val, r_col in zip(v_rings, RING_COLORS):
        px = pcx + z_val.real * pscale
        py = pcy - z_val.imag * pscale
        d.path((pcx, pcy), (px, py), color=r_col, lw=1.5)
        d.circle(px, py, 4.1, fill=r_col, stroke=WHITE, lw=0.95)
    d.label(89, 556, 122, "v^{T} v = 0  (κ = 1)", size=11.2, tex=r"$v^\mathsf{T} v = 0\;\;(\kappa{=}1)$", bold=True, color=BLUE)

    # Sub-panel 1B: Exact 16-pt Unitary IFFT Column Envelope (0.0 dB Chu vs 12.0 dB Ramp column)
    d.solid(162, 412, 164, 158, WHITE, r=5, stroke="B4CCE6", lw=1.05)
    d.label(244, 425, 156, "16-pt IFFT Column Envelope", size=11.5, bold=True, color=INK)
    px0, py_base, pw_plot, ph_plot = 174.0, 534.0, 140.0, 92.0
    y_knee = 483.0
    d.solid(px0, py_base - ph_plot, pw_plot, y_knee - (py_base - ph_plot), "FDECEF")
    d.path((px0, py_base - ph_plot), (px0, py_base), (px0 + pw_plot, py_base), color="7F95AC", lw=1.1)
    d.path((px0, y_knee), (px0 + pw_plot, y_knee), color=CRIMSON, lw=1.1, dash=True)

    # Exact unit-RMS 16-pt unitary IFFT of Ramp column c_b = exp(-j*2*pi*2*b/16) (peak at n=2, 0 at n != 2)
    # vs Chu column c_b = exp(-j*pi*b^2/16) (|IFFT[n]| == 1.0 for all n in 0..15; PAPR = 0.0 dB vs 12.04 dB)
    ramp_discrete = [4.0 if n_s == 2 else 0.0 for n_s in range(16)]
    ramp_pts = [
        (px0 + 4.0 + (n_s / 15.0) * (pw_plot - 8.0), py_base - (amp / 4.3) * ph_plot)
        for n_s, amp in enumerate(ramp_discrete)
    ]
    d.path(*ramp_pts, color=CRIMSON, lw=1.55)
    for rx_p, ry_p in ramp_pts:
        d.circle(rx_p, ry_p, 1.7, fill=CRIMSON)
    peak_x, peak_y = ramp_pts[2]

    y_chu = py_base - (1.00 / 4.3) * ph_plot
    d.path((px0 + 4.0, y_chu), (px0 + pw_plot - 4.0, y_chu), color=BLUE, lw=2.15)
    for n_samp in range(16):
        d.circle(px0 + 4.0 + (n_samp / 15.0) * (pw_plot - 8.0), y_chu, 1.8, fill=BLUE)

    d.path((peak_x + 2, peak_y + 1), (214, 449.5), color=CRIMSON, lw=1.0)
    d.solid(214, 441, 97, 17, WHITE, r=3, stroke="E3A6B2", lw=0.85)
    d.label(262.5, 449.5, 93, "12.0 dB ramp col.", size=10.2, bold=True, color=CRIMSON)
    d.solid(253, 465, 58, 15, WHITE, r=3, stroke="E3A6B2", lw=0.75)
    d.label(282, 472.5, 54, "PA knee", size=9.8, color=CRIMSON)
    d.solid(215, 489, 96, 16, WHITE, r=3, stroke="9BC0E6", lw=0.85)
    d.label(263, 497, 92, f"{D['pilots'][W]['max_column_papr_db']:.1f} dB flat Chu", size=10.4, bold=True, color=BLUE)
    d.label(244, 556, 156, "Exact 16-pt unitary IFFT", size=10.8, color=SUB)

    # Sub-panel 1C: Closed-form Dual-Domain Outer-Product Strip
    radii_str = ", ".join(f"{abs(z):.3f}" for z in v_rings)
    d.solid(24, 578, 302, 86, "EAF3FC", r=5, stroke="88B2DF", lw=1.05)
    d.label(175, 594, 292, "P = c v^{T},   c_{b} = exp(-jπb^{2}/16)", size=12.4, tex=r"$P = c v^\mathsf{T},\quad c_b = \exp(-j\pi b^2/16)$", color=INK)
    d.label(175, 621, 292, f"4-Ring r = [{radii_str}]", size=11.8, tex=rf"4-Ring $r = [{radii_str}]$", bold=True, color=BLUE)
    d.label(175, 648, 292, "1 / 2 / 4-Ring Chu: Σ|p|^{2}=4 · 0 dB col. PAPR · κ=1", size=10.8, tex=r"1/2/4-Ring Chu: $\sum|p|^2{=}4 \cdot 0\text{ dB col.\ PAPR} \cdot \kappa{=}1$", bold=True, color=INK)

    # Sub-panel 1D: Complementary Unitary QPSK Payload Scrambling
    d.solid(24, 672, 302, 96, WHITE, r=5, stroke="B4CCE6", lw=1.05)
    qcx, qcy, qr = 68.0, 720.0, 26.0
    d.path((qcx - 34, qcy), (qcx + 34, qcy), color="CBD5E1", lw=0.9)
    d.path((qcx, qcy - 34), (qcx, qcy + 34), color="CBD5E1", lw=0.9)
    d.circle(qcx, qcy, qr, fill="F5F9FF", stroke="4D88C8", lw=1.3)
    arc_pts = [(qcx + (qr - 8) * math.cos(a), qcy - (qr - 8) * math.sin(a)) for a in (0.18 + 0.12 * k for k in range(11))]
    d.arrow(*arc_pts, color="4D88C8", lw=1.1)
    for k in range(4):
        ang = k * math.pi / 2.0
        d.circle(qcx + qr * math.cos(ang), qcy - qr * math.sin(ang), 4.4, fill=BLUE, stroke=WHITE, lw=0.95)
    d.label(112, 691, 206, "Complementary QPSK Rotation", size=12.2, bold=True, color=BLUE, align="left")
    d.label(112, 718, 206, "s_{bd} ∈ {±1, ±j} sign / I-Q swaps", size=11.6, tex=r"$s_{bd}\in\{\pm 1,\pm j\}$ sign \& I/Q swaps", color=INK, align="left")
    d.label(112, 745, 206, "Suppresses source non-circularity", size=11.2, bold=True, color=SUB, align="left")


def draw_card2_subband_icl(d: Drawing):
    """Card 2: Receiver I — Hua-Inspired Subband ICL (Primary Pilot & Scrambling Testbed)."""
    d.group = "Card 2: Hua-inspired subband ICL primary comparator"
    x0, y0, w, h = 348.0, 354.0, 316.0, 424.0
    d.box(x0, y0, w, h, CARD_IRIS, r=8, lw=1.4, shadow=True)
    d.solid(x0 + 12, y0, w - 24, 4.5, PURPLE, r=2)

    d.solid(x0 + 8, y0 + 8, w - 16, 42, "EAE2FC", r=5, stroke="8E74C8", lw=1.1)
    d.badge(x0 + 26, y0 + 29, 2, PURPLE, r=11.2)
    d.label(x0 + 44, y0 + 19, w - 58, "Receiver I: Hua-Inspired Subband ICL", size=13.0, bold=True, color=PURPLE, align="left")
    d.label(x0 + 44, y0 + 38, w - 58, "Primary Context-Equalization Testbed", size=11.8, bold=True, color=INK, align="left")

    # Sub-panel 2A: Subband LMMSE Preconditioning + Pilot/Payload Context Tokens
    d.solid(358, 412, 296, 118, WHITE, r=5, stroke="C3B4E6", lw=1.05)
    d.label(506, 426, 286, "Subband Context Sequence (per subband b = 1..16)", size=11.6, bold=True, color=INK)

    # Draw 4 colored pilot prompt tokens + 7 payload query tokens + attention arcs
    tx0, ty0 = 370.0, 468.0
    tw, th = 19.5, 24.0
    for m_idx, r_col in enumerate(RING_COLORS):
        cx = tx0 + m_idx * 22.0
        d.solid(cx, ty0, tw, th, WHITE, r=3, stroke=r_col, lw=1.35)
        d.circle(cx + tw / 2.0, ty0 + 8.5, 3.3, fill=r_col)
        d.label(cx + tw / 2.0, ty0 + 18.0, tw, f"p_{m_idx+1}", size=8.8, tex=rf"$p_{m_idx+1}$", bold=True, color=INK)

    d.path((460, ty0 - 4), (460, ty0 + th + 4), color=RULE, lw=1.1, dash=True)

    for d_idx in range(7):
        cx = 468.0 + d_idx * 24.5
        d.solid(cx, ty0, 21.0, th, "F5F1FD", r=3, stroke="8E74C8", lw=1.05)
        lbl = "..." if d_idx == 5 else ("y_N" if d_idx == 6 else f"y_{d_idx+1}")
        tex_l = r"$\cdots$" if d_idx == 5 else (r"$y_{N_d}$" if d_idx == 6 else rf"$y_{d_idx+1}$")
        d.label(cx + 10.5, ty0 + 12.0, 20, lbl, size=9.2, tex=tex_l, bold=True, color=PURPLE)

    # Pilot-to-payload context attention arcs above tokens
    for p_x, q_x, h_arc in [(380, 478, 17), (402, 527, 22), (424, 576, 20), (446, 626, 24)]:
        mid = 0.5 * (p_x + q_x)
        pts = [
            (p_x, ty0 - 1),
            (0.5 * (p_x + mid), ty0 - 0.75 * h_arc),
            (mid, ty0 - h_arc),
            (0.5 * (mid + q_x), ty0 - 0.75 * h_arc),
            (q_x, ty0 - 1),
        ]
        d.arrow(*pts, color=PURPLE, lw=1.05)

    d.label(413, 510, 88, "4 Pilot Prompts", size=10.4, bold=True, color=BLUE)
    d.label(554, 510, 176, "252 LMMSE-Anchored Payload Tokens", size=10.4, bold=True, color=PURPLE)

    # Sub-panel 2B: 3-Layer SISO Subband In-Context Transformer Stack
    d.solid(358, 538, 296, 110, "FAF8FF", r=5, stroke="B8A5E3", lw=1.05)
    # Left visual stack of 3 Transformer layers
    for l_idx in range(3):
        ly = 550 + l_idx * 24
        d.solid(368, ly, 86, 19, "E6DCFA", r=3.5, stroke="7C5DC0", lw=1.0)
        d.label(411, ly + 9.5, 80, f"ICL Block L{l_idx+1}", size=10.0, bold=True, color=PURPLE)
        if l_idx < 2:
            d.arrow((411, ly + 19), (411, ly + 24), color=PURPLE, lw=1.1)
    d.label(411, 632, 90, "4 heads · d=128", size=10.0, tex=r"4 heads $\cdot$ $d{=}128$", bold=True, color=SUB)

    # Right architectural specification & implicit inference role
    d.label(466, 556, 180, "Implicit Context Inference", size=12.0, bold=True, color=PURPLE, align="left")
    d.label(466, 580, 180, "S_{ICL} = S_{LMMSE} + ΔS_{ICL}(P,Y)", size=11.2, tex=r"$\hat{S}_{\mathrm{ICL}} = S_{\mathrm{LMMSE}} + \Delta S_{\mathrm{ICL}}(P,Y)$", bold=True, color=INK, align="left")
    d.label(466, 604, 180, "Jointly predicts (σ_{sym}, γ̂_{SNR})", size=11.0, tex=r"Jointly predicts $(\sigma_{\mathrm{sym}},\hat{\gamma}_{\mathrm{SNR}})$", color=INK, align="left")
    d.label(466, 628, 180, "Cost: O(B(R + N_{d})^{2}) quadratic", size=10.8, tex=r"Cost: $\mathcal{O}(B(R+N_d)^2)$ quadratic", bold=True, color=SUB, align="left")

    # Sub-panel 2C: 3-Step Controlled Component Isolation Ladder
    d.solid(358, 656, 296, 112, WHITE, r=5, stroke="C3B4E6", lw=1.05)
    d.label(506, 670, 284, "Controlled 3-Step Attribution Protocol", size=11.8, bold=True, color=INK)
    steps = [
        ("Step 1 (Pilots):", "Raw ICL: 1 / 2 / 4-Ring Chu vs. ZC", BLUE, 692),
        ("Step 2 (Rotation):", "Fixed 4-Ring ICL: Raw vs. QPSK", PURPLE, 720),
        ("Step 3 (Receiver):", "Matched 4-Ring + QPSK: WL-DA vs. ICL", TEAL, 748),
    ]
    for tag_s, desc_s, col_s, sy in steps:
        d.solid(364, sy - 10, 284, 22, "F8F9FC", r=3.5, stroke="D5DFEC", lw=0.85)
        d.label(370, sy + 1, 88, tag_s, size=9.8, bold=True, color=col_s, align="left")
        d.label(455, sy + 1, 188, desc_s, size=9.7, bold=True, color=INK, align="left")


def draw_card3_intervenable_wlda(d: Drawing):
    """Card 3: Receiver II — Observable & Intervenable Gated WL-DA."""
    d.group = "Card 3: Observable and intervenable gated WL-DA"
    x0, y0, w, h = 676.0, 354.0, 342.0, 424.0
    d.box(x0, y0, w, h, CARD_MINT, r=8, lw=1.4, shadow=True)
    d.solid(x0 + 12, y0, w - 24, 4.5, TEAL, r=2)

    d.solid(x0 + 8, y0 + 8, w - 16, 42, "D9F2E9", r=5, stroke="63B29E", lw=1.1)
    d.badge(x0 + 26, y0 + 29, 3, TEAL, r=11.2)
    d.label(x0 + 44, y0 + 19, w - 58, "Receiver II: Gated WL-DA Equalizer", size=13.2, bold=True, color=TEAL, align="left")
    d.label(x0 + 44, y0 + 38, w - 58, "Observable & Causally Intervenable Decision", size=11.8, bold=True, color=INK, align="left")

    # Sub-panel 3A: Widely-Linear I/Q Mirror Cancellation (Before vs After)
    d.solid(686, 412, 322, 118, WHITE, r=5, stroke="A4D4C7", lw=1.05)
    d.label(847, 425, 310, "Widely-Linear I/Q Observation:   y = μx + νx* + w", size=11.8, tex=r"Widely-Linear I/Q Observation:\quad $y = \mu x + \nu x^* + w$", bold=True, color=INK)

    lcx, lcy = 754.0, 475.0
    ell_pts = []
    for k in range(36):
        th = 2.0 * math.pi * k / 36.0
        u_e, v_e = 28.0 * math.cos(th), 12.5 * math.sin(th)
        rot = 0.42
        ell_pts.append((lcx + u_e * math.cos(rot) - v_e * math.sin(rot), lcy - (u_e * math.sin(rot) + v_e * math.cos(rot))))
    d.poly(ell_pts, fill="FDF1F3", stroke="D699A5", lw=1.1)
    d.path((lcx - 35, lcy), (lcx + 35, lcy), color="CBD5E1", lw=0.85)
    d.path((lcx, lcy - 30), (lcx, lcy + 30), color="CBD5E1", lw=0.85)
    d.arrow((lcx, lcy), (lcx + 20, lcy - 17), color=BLUE, lw=1.7)
    d.arrow((lcx, lcy), (lcx + 15, lcy + 13), color=CRIMSON, lw=1.7)
    d.label(lcx + 9, lcy - 21, 24, "μx", size=9.8, tex=r"$\mu x$", bold=True, color=BLUE)
    d.label(lcx + 27, lcy + 14, 26, "νx*", size=9.8, tex=r"$\nu x^*$", bold=True, color=CRIMSON)
    d.label(754, 518, 128, "Before: νx* mirror skew", size=10.6, tex=r"Before: $\nu x^*$ mirror skew", bold=True, color=CRIMSON)

    d.arrow((814, 475), (866, 475), color=TEAL, lw=1.9)
    d.solid(818, 451, 44, 17, "E6F7F1", r=3.5, stroke="63B29E", lw=0.85)
    d.label(840, 459.5, 40, "g · WL", size=10.0, tex=r"$g\cdot\text{WL}$", bold=True, color=TEAL)

    rcx, rcy = 934.0, 475.0
    d.circle(rcx, rcy, 23.0, fill="EDF9F5", stroke="429B86", lw=1.25)
    d.path((rcx - 35, rcy), (rcx + 35, rcy), color="CBD5E1", lw=0.85)
    d.path((rcx, rcy - 30), (rcx, rcy + 30), color="CBD5E1", lw=0.85)
    d.path((rcx, rcy), (rcx + 15, rcy + 13), color="E2B5BE", lw=1.15, dash=True)
    mx, my = rcx + 11, rcy + 9.5
    d.path((mx - 3.2, my - 3.2), (mx + 3.2, my + 3.2), color=CRIMSON, lw=1.4)
    d.path((mx - 3.2, my + 3.2), (mx + 3.2, my - 3.2), color=CRIMSON, lw=1.4)
    d.arrow((rcx, rcy), (rcx + 19, rcy - 16), color=TEAL, lw=1.9)
    d.circle(rcx + 19, rcy - 16, 3.0, fill=TEAL, stroke=WHITE, lw=0.8)
    d.label(934, 518, 132, "After: proper restored", size=10.6, bold=True, color=TEAL)

    # Sub-panel 3B (FOCAL HEART): Explicit Gate Decision -> Intervention Switch -> Dual Control Arrows!
    d.solid(686, 538, 322, 146, "F7FCFA", r=5, stroke="66B5A1", lw=1.1)

    # Left: Gate calculation box
    d.box(693, 558, 84, 56, MINT_BOX, r=4.5, lw=1.15)
    d.label(735, 571, 78, "Gate g_{WL}", size=11.0, tex=r"Gate $g_{\mathrm{WL}}$", bold=True, color=TEAL)
    d.label(735, 588, 78, "|η_{DA}| ∈ [τ_l,τ_h]", size=9.6, tex=r"$|\eta_{\mathrm{DA}}|$ on", color=INK)
    d.label(735, 603, 80, f"[{CAL['tau_low']:.3f}, {CAL['tau_high']:.3f}]", size=9.4, bold=True, color=SUB)

    # Middle: Causal Intervention Hook Box (after gate computation, before smoothing & WL!)
    d.arrow((777, 586), (788, 586), color=TEAL, lw=1.5)
    d.box(788, 556, 66, 60, HONEY_BOX, r=4.5, lw=1.2, dash=True)
    d.label(821, 569, 62, "Intervene", size=10.0, bold=True, color=AMBER)
    d.label(821, 586, 62, "g ← g_{WL}", size=10.0, tex=r"$g \leftarrow g_{\mathrm{WL}}$", bold=True, color=INK)
    d.label(821, 603, 62, "or {0, 1, g*}", size=9.4, tex=r"or $\{0,1,g^\star\}$", bold=True, color=AMBER)

    # Two explicit labeled control arrows from Switch (x=854) into Smoothing (top) & WL Conjugate (bottom)!
    d.arrow((854, 573), (876, 562), color=WIRE, lw=1.55)
    d.label(863, 554, 34, "1-g", size=9.8, tex=r"$1{-}g$", bold=True, color=INK)
    d.box(876, 545, 115, 35, ICE_BOX, r=4.5, lw=1.15)
    d.label(933.5, 556, 110, "Subband Smoothing", size=10.2, bold=True, color=INK)
    d.label(933.5, 571, 110, "λ = (1-g) smooth(ρ)", size=9.4, tex=r"$\lambda=(1{-}g)\,\mathrm{smooth}(\rho)$", color=SUB)

    d.arrow((854, 599), (876, 610), color=TEAL, lw=1.6)
    d.label(865, 618, 22, "g", size=10.2, tex=r"$g$", bold=True, color=TEAL)
    d.box(876, 592, 115, 35, MINT_BOX, r=4.5, lw=1.15)
    d.label(933.5, 603, 110, "WL Conjugate Corr.", size=10.2, bold=True, color=TEAL)
    d.label(933.5, 618, 110, "g(S_{WL} - S_{LMMSE})", size=9.4, tex=r"$g\,(S_{\mathrm{WL}}-S_{\mathrm{LMMSE}})$", bold=True, color=TEAL)

    # Merge into Direct Anchor strip at bottom of Sub-panel 3B (zero box-crossing!)
    d.arrow((991, 562.5), (1000, 562.5), (1000, 646), color=WIRE, lw=1.3)
    d.arrow((933.5, 627), (933.5, 646), color=TEAL, lw=1.35)
    d.solid(693, 646, 310, 30, "D9F2E9", r=4.5, stroke="3B947E", lw=1.15)
    d.plus_op(710, 661, r=7.0, stroke=TEAL)
    d.label(858, 661, 274, "Direct Anchor:  S_{anchor} = S_{LMMSE}(λ) + g ΔS_{WL}", size=10.6, tex=r"Direct Anchor:\; $S_{\mathrm{anchor}} = S_{\mathrm{LMMSE}}(\lambda) + g\,\Delta S_{\mathrm{WL}}$", bold=True, color=INK)

    # Sub-panel 3C: 64-Probe Operator Transformer & Linear Payload Scaling
    d.solid(686, 692, 322, 76, WHITE, r=5, stroke="A4D4C7", lw=1.05)
    d.solid(694, 699, 60, 62, "F0FAF6", r=4, stroke="7EC2B1", lw=0.95)
    for r_idx, r_col in enumerate(RING_COLORS):
        for c_idx in range(4):
            d.circle(705 + c_idx * 12.5, 707 + r_idx * 5.5, 1.9, fill=r_col)
    d.solid(700, 730, 48, 12, "CBECE2", r=2.5, stroke="429B86", lw=0.8)
    d.label(724, 736, 44, "TF L1", size=9.2, bold=True, color=TEAL)
    d.solid(700, 745, 48, 12, "CBECE2", r=2.5, stroke="429B86", lw=0.8)
    d.label(724, 751, 44, "TF L2", size=9.2, bold=True, color=TEAL)

    d.label(763, 708, 238, "64-Probe Operator Residual + QPSK^{-1}", size=11.6, tex=r"64-Probe Operator Residual + $\text{QPSK}^{-1}$", bold=True, color=TEAL, align="left")
    d.label(763, 730, 238, "2 layers · d=128 · radial poly + gated MLP", size=10.8, tex=r"2 layers $\cdot$ $d{=}128$ $\cdot$ radial poly + gated MLP", color=INK, align="left")
    d.label(763, 751, 238, "O((BR)^{2} + B N_{d}) · Graph: 6.6× at N_{d}=1020", size=10.5, tex=r"$\mathcal{O}((BR)^2 + B N_d)$ $\cdot$ Graph: $6.6{\times}$ at $N_d{=}1020$", bold=True, color=TEAL, align="left")


def draw_protocol_footer(d: Drawing):
    """Bottom protocol boundary & fairness invariant strip."""
    d.group = "Protocol boundary summary strip"
    d.box(14, 786, 1004, 24, ("F4F8FC", "EAF1F8", "B8C9DA"), r=5, lw=1.1)
    d.label(
        268,
        798,
        494,
        "Fixed 1.56% Pilots (4/256) · Public γ_{nom} & 10-bit AGC · No Impairment Label",
        size=11.2,
        tex=r"Fixed 1.56\% Pilots ($4/256$) $\cdot$ Public $\gamma_{\mathrm{nom}}$ \& 10-bit AGC $\cdot$ No Impairment Label",
        bold=True,
        color=INK,
    )
    d.path((524, 790), (524, 806), color="9FB4C8", lw=1.2)
    d.label(
        771,
        798,
        480,
        "Pilot-Matched Training · 0 dB Col. PAPR (SC & OFDM) · Parallel ICL & WL-DA",
        size=11.2,
        bold=True,
        color=TEAL,
    )


def make_scene() -> dict:
    d = Drawing()
    draw_title_banner(d)
    draw_tx_inputs(d)
    draw_transceiver_platform(d)
    draw_rx_parallel_outputs(d)
    draw_inter_tier_ribbon(d)
    draw_card1_pilots_and_qpsk(d)
    draw_card2_subband_icl(d)
    draw_card3_intervenable_wlda(d)
    draw_protocol_footer(d)
    return dict(width=WIDTH, height=HEIGHT, assets=str(FIG / "assets"), items=d.items)


def prepare_images(work: Path):
    from PIL import Image

    work.mkdir(parents=True, exist_ok=True)
    for name in ("kodim08_src", *RX_BRANCH_IMAGES):
        with Image.open(CACHE / f"{name}.png") as photo:
            crop = photo.crop((443, 112, 768, 372))
            crop.save(work / f"{name}.png")
            if name in RX_BRANCH_IMAGES:
                crop.crop(ROI).save(work / f"{name}_detail.png")


def num(x: float) -> str:
    s = f"{x:.3f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def point(x: float, y: float) -> str:
    return f"({num(x)},{num(y)})"


def tikz_item(item: dict) -> str:
    kind = item["kind"]
    if "x" in item:
        x, y, w, h = (item[a] for a in ("x", "y", "w", "h"))
    if kind == "image":
        return (
            rf"\node[anchor=north west] at {point(x, y)} "
            rf"{{\includegraphics[width={num(w / 2)}bp]{{assets/{item['file']}}}}};"
        )
    if kind == "text":
        raw = (
            item["text"]
            .replace("%", r"\%")
            .replace("&", r"\&")
            .replace("–", "--")
            .replace("·", r"$\cdot$")
            .replace("×", r"$\times$")
        )
        text = item.get("tex") or raw
        size = num(item["size"] / 2.0)
        align = item.get("align", "center")
        anchor = {"center": "center", "left": "west", "right": "east"}[align]
        cx = x + w * {"center": 0.5, "left": 0.0, "right": 1.0}[align]
        weight = r"\bfseries " if item.get("bold") else ""
        return (
            rf"\node[anchor={anchor},rotate={-item.get('angle', 0)},text=c{item['color']},"
            rf"font={{\fontsize{{{size}bp}}{{{size}bp}}\selectfont{weight}}}] "
            rf"at {point(cx, y + h / 2.0)} {{{text}}};"
        )

    opts = []
    if item.get("shadow"):
        opts.append("lift")
    fill, end = item.get("fill"), item.get("end")
    if end and end != fill:
        a, b = ("left", "right") if item.get("horizontal") else ("top", "bottom")
        opts += [f"{a} color=c{fill}", f"{b} color=c{end}"]
    elif fill:
        opts.append(f"fill=c{fill}")
    if "opacity" in item:
        opts.append(f"opacity={item['opacity']}")
    if item.get("stroke"):
        opts += ["draw=c" + item["stroke"], f"line width={num(item.get('lw', 1.0) / 2.0)}bp"]
    if item.get("radius"):
        opts.append(f"rounded corners={num(item['radius'] / 2.0)}bp")
    if item.get("dash"):
        opts.append("dash pattern=on 2.3bp off 1.75bp")
    if item.get("arrow"):
        opts.append("-{Latex[length=4.0bp,width=3.2bp]}")
    if kind == "rect":
        geometry = point(x, y) + " rectangle " + point(x + w, y + h)
    elif kind == "ellipse":
        geometry = point(x + w / 2.0, y + h / 2.0) + f" circle[radius={num(w / 4.0)}bp]"
    else:
        geometry = " -- ".join(point(*p) for p in item["points"])
        if kind == "poly":
            geometry += " -- cycle"
    return rf"\path[{','.join(opts)}] {geometry};"


def tikz_source(scene: dict) -> str:
    colors = {
        i[key]
        for i in scene["items"]
        for key in ("fill", "end", "stroke", "color")
        if i.get(key)
    }
    lines = [
        r"""% Auto-generated by scripts/build_editable_figA0_architecture.py (TCCN Parallel ICL & WL-DA Architecture).
% Compile from figures/ with the cropped Kodak images and detail views in assets/.
\documentclass[tikz,border=0pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{tgheros}
\usepackage{newtxmath}
\usepackage{graphicx}
\renewcommand{\familydefault}{\sfdefault}
\usetikzlibrary{arrows.meta,shadings}
\tikzset{lift/.style={
  preaction={draw=black!4,fill=black!4,line width=2.2bp,transform canvas={yshift=-.85bp}},
  preaction={draw=black!7,fill=black!7,line width=1.2bp,transform canvas={yshift=-.65bp}}}}
"""
    ]
    lines.extend(rf"\definecolor{{c{color}}}{{HTML}}{{{color}}}" for color in sorted(colors))
    lines.append(
        r"""
\DeclareSymbolFont{operators}{OT1}{cmr}{m}{n}
\begin{document}
\begin{tikzpicture}[x=.5bp,y=-.5bp,line join=round,line cap=round,
  every node/.style={inner sep=0pt,outer sep=0pt}]
\path[use as bounding box] (0,0) rectangle """
        + point(scene["width"], scene["height"])
        + ";"
    )
    previous = None
    for item in scene["items"]:
        if item["group"] != previous:
            previous = item["group"]
            lines.append("\n% " + (previous or "Connections"))
        lines.append(tikz_item(item))
    return "\n".join(lines) + "\n\\end{tikzpicture}\n\\end{document}\n"


def editable_svg(page, scene: dict) -> str:
    """Preserve PyMuPDF editable <text> nodes and replace rasterized PDF shadings with SVG gradients."""
    import pymupdf

    svg_ns = "http://www.w3.org/2000/svg"
    ET.register_namespace("", svg_ns)
    ET.register_namespace("xlink", "http://www.w3.org/2000/xlink" if False else "http://www.w3.org/1999/xlink")

    page_w, page_h = float(page.rect.width), float(page.rect.height)
    root = ET.fromstring(page.get_svg_image(text_as_path=False))
    defs = root.find("{*}defs")
    patches = [node for node in root.iter(f"{{{svg_ns}}}image") if "x" in node.attrib]
    gradients = [i for i in scene["items"] if i.get("end") and i["end"] != i.get("fill")]
    if len(patches) != len(gradients):
        raise RuntimeError(f"Shading count mismatch: {len(patches)} patches vs {len(gradients)} scene gradients")
    for n, (node, item) in enumerate(zip(patches, gradients)):
        gid = f"shade{n}"
        x2, y2 = ("1", "0") if item.get("horizontal") else ("0", "1")
        grad = ET.SubElement(defs, f"{{{svg_ns}}}linearGradient", id=gid, x2=x2, y2=y2)
        for offset, key in enumerate(("fill", "end")):
            ET.SubElement(grad, f"{{{svg_ns}}}stop", offset=str(offset), attrib={"stop-color": "#" + item[key]})
        node.tag = f"{{{svg_ns}}}rect"
        node.attrib.pop("{http://www.w3.org/1999/xlink}href", None)
        node.set("fill", f"url(#{gid})")

    fonts = {}
    for name, suffix in (("helv", ""), ("hebo", "-Bold")):
        f_path = Path(f"/usr/share/fonts/truetype/dejavu/DejaVuSans{suffix}.ttf")
        if f_path.is_file():
            fonts[name] = pymupdf.Font(fontfile=str(f_path))

    for text in root.findall(".//{*}text"):
        family = text.get("font-family", "")
        if family == "TeXGyreHeros":
            text.set("font-family", "Arial,TeX Gyre Heros,Helvetica,Liberation Sans,DejaVu Sans,sans-serif")
            font = "hebo" if text.get("font-weight") == "bold" else "helv"
            size = float(text.get("font-size"))
            for span in text:
                coords = [float(p) for p in span.get("x", "").split()]
                if not span.text or len(coords) != len(span.text):
                    continue
                chars = []
                end = coords[0]
                for j, (pos, ch_c) in enumerate(zip(coords, span.text)):
                    glyph = unicodedata.normalize("NFKC", ch_c)
                    chars.append(glyph)
                    end = pos + pymupdf.get_text_length(glyph, fontname=font, fontsize=size)
                    if j + 1 < len(coords) and coords[j + 1] - end > 0.16 * size and ch_c != " ":
                        chars.append(" ")
                span.text = "".join(chars)
                width = max(end - coords[0], 0.01)
                length = fonts[font].text_length(span.text, fontsize=size) if font in fonts else width
                length = max(length, 0.01)
                text.set(
                    "transform",
                    text.get("transform", "") + f" translate({num(coords[0])} 0) scale({num(width / length)} 1)",
                )
                span.set("x", "0")
                span.set("textLength", num(length))
                span.set("lengthAdjust", "spacingAndGlyphs")
        else:
            text.set("font-family", "DejaVu Serif,Cambria Math,Times New Roman,serif")
            if family == "LMRomanDemi10":
                text.set("font-weight", "bold")
            if family in ("LMRomanDemi10", "Computer Modern"):
                text.set("font-size", num(0.88 * float(text.get("font-size"))))
            if family == "NewTXMath":
                for span in text:
                    if span.text:
                        span.text = unicodedata.normalize("NFKC", span.text)

    root.set("width", f"{num(page_w)}pt")
    root.set("height", f"{num(page_h)}pt")
    root.set("viewBox", f"0 0 {num(page_w)} {num(page_h)}")
    return ET.tostring(root, encoding="unicode")


def export_pdf(pdf: Path, scene: dict):
    import pymupdf

    with pymupdf.open(pdf) as doc:
        assert len(doc) == 1
        svg = editable_svg(doc[0], scene)
        if "<text " not in svg:
            raise RuntimeError("SVG lost editable <text> labels")
        pdf.with_suffix(".svg").write_text('<?xml version="1.0" encoding="utf-8"?>\n' + svg, encoding="utf-8")
        doc[0].get_pixmap(dpi=600).save(str(pdf.with_suffix(".png")))


def build_all_figA0(extra_png_paths: list[Path] | None = None):
    """Compile all 6 editable publication formats (.tex, .pdf, .png, .svg, .pptx, .drawio)."""
    scene = make_scene()
    paths = {ext: FIG / f"{STEM}.{ext}" for ext in ("tex", "pdf", "png", "svg", "pptx", "drawio")}
    FIG.mkdir(parents=True, exist_ok=True)
    (FIG / "assets").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=FIG) as work:
        td = Path(work)
        prepare_images(td / "assets")
        scene["assets"] = str(td / "assets")
        (td / paths["tex"].name).write_text(tikz_source(scene), encoding="utf-8")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        if os.getenv("TIKZ_SKILL_DIR"):
            checker = Path(os.environ["TIKZ_SKILL_DIR"]) / "scripts/check_tikz_safety.py"
            if checker.is_file():
                subprocess.run([sys.executable, str(checker), str(td / paths["tex"].name)], check=True)
        tectonic = str(TECTONIC_BIN if TECTONIC_BIN.is_file() else "tectonic")
        r_tec = subprocess.run([tectonic, "--only-cached", paths["tex"].name], cwd=td, env=env)
        if r_tec.returncode != 0:
            subprocess.run([tectonic, paths["tex"].name], cwd=td, check=True, env=env)
        desc = td / "scene.json"
        desc.write_text(json.dumps(scene), encoding="utf-8")

        if PYMUPDF_PYTHON.is_file():
            py_qa = str(PYMUPDF_PYTHON)
            subprocess.run([py_qa, str(Path(__file__).resolve()), "--export-pdf", str(td / paths["pdf"].name), str(desc)], check=True, env=env)
            subprocess.run([py_qa, str(Path(__file__).with_name("figA0_native.py")), str(desc), str(td / paths["pptx"].name), str(td / paths["drawio"].name)], check=True, env=env)
        else:
            uv = ["uv", "run", "--offline", "--python", os.getenv("UV_PYTHON", "3.12"), "--with"]
            subprocess.run([*uv, "pymupdf", "python", str(Path(__file__).resolve()), "--export-pdf", str(td / paths["pdf"].name), str(desc)], check=True, env=env)
            subprocess.run([*uv, "python-pptx", "--with", "pillow", "python", str(Path(__file__).with_name("figA0_native.py")), str(desc), str(td / paths["pptx"].name), str(td / paths["drawio"].name)], check=True, env=env)

        for picture in (td / "assets").glob("*.png"):
            picture.replace(FIG / "assets" / picture.name)
        for output in paths.values():
            (td / output.name).replace(output)

    for extra in extra_png_paths or []:
        if extra.resolve() != paths["png"].resolve():
            shutil.copy2(paths["png"], extra)
    print("Built", ", ".join(path.name for path in paths.values()), flush=True)
    return paths


if __name__ == "__main__":
    if sys.argv[1:2] == ["--export-pdf"]:
        export_pdf(Path(sys.argv[2]), json.loads(Path(sys.argv[3]).read_text()))
    else:
        build_all_figA0()
