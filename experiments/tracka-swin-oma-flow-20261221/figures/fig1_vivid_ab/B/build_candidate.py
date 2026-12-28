#!/usr/bin/env python3
"""Candidate B (Path B: Reorganized Composition) for Fig. 1 System Architecture.

Reorganizes primary visual asset VA-003 (architecture.framed-platform) into a
Two-Tier Asymmetric Hero Architecture tailored for IEEE TCCN double-column width
(516 pt = 182 mm; 1 scene unit = 0.5 bp, so WIDTH = 1032 -> exact 516.0 bp PDF):

  - Top Tier: VA-003 Framed End-to-End Physical Signal & Tensor Ribbon flanked by
    TX Source/Scalar CQI inputs on the left and Dual Kodak Reconstructions +
    Magnified Loupes + Continuous alpha in [0,1] Slider on the right.
  - Cross-Tier Callout Corridor: Color-coded numbered badges (1, 2, 3) linking
    the frame matrix, WL-DA equalizer, and alpha-LoRA decoder directly downward.
  - Bottom Tier: Three High-Visual-Density Mechanism Deep-Dive Cards inheriting
    VA-003's header bars, tinted sub-canvases, parallel-engines-to-fusion bar,
    and heterogeneous vector schematics.

Pipeline (Option 1):
  Drawing -> scene.json -> fig.tex -> tectonic --only-cached -> fig.pdf
          -> PyMuPDF editable <text> fig.svg + 600-DPI fig.png + parts/*.svg
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import unicodedata
import xml.etree.ElementTree as ET


HERE = Path(__file__).resolve().parent
ASSETS_DIR = HERE / "assets"
PARTS_DIR = HERE / "parts"

TECTONIC_BIN = Path("/root/.liulu-isolated/home/.local/bin/tectonic")
PYMUPDF_PYTHON = Path("/root/.liulu-isolated/cache/uv/archive-v0/n-TekyK3yW_EXu1r/bin/python3")

# Exact 1:1 IEEE double-column width: 1032 * 0.5 bp = 516.0 bp (182.0 mm).
WIDTH = 1032
HEIGHT = 820

# Semantic Color Palette (Brief Section 3, harmonized across Fig. 1-7)
INK = "162638"
WIRE = "283E56"
SUB = "52657A"
RULE = "B8C8D8"
LIGHT_RULE = "D5E0EB"
WHITE = "FFFFFF"

BLUE = "1B5AA3"      # Mechanism 1: 2D Chu-CO-4Ring & QPSK Scrambling
TEAL = "117864"      # Mechanism 2: Direct-Anchored Gated WL-DA
AMBER = "B8500B"     # Mechanism 3: Continuous alpha-Refinement & LoRA
CRIMSON = "B2182B"   # RF Impairments & High-PAPR Clipping Warning

# 4-Ring Exact Radii & Semantic Colors (pinned from v31_publication_data.constellation)
RING_COLORS = ("B2182B", "C97A10", "117864", "1B5AA3")
CO4_POINTS = (
    (0.4146, 0.0000),    # r1 = 0.415, angle = 0 deg
    (-0.7779, 0.0000),   # r2 = 0.778, angle = 180 deg
    (1.0770, 0.3209),    # r3 = 1.124, angle = 16.6 deg
    (-0.2509, 1.3773),   # r4 = 1.400, angle = 100.3 deg
)
CO4_RADII = (0.415, 0.778, 1.124, 1.400)

# Pinned empirical Pareto trajectory (alpha = 0, 0.25, 0.5, 0.75, 1.0)
# Kodak24 multi-seed curve (v31_publication_data.D["alpha"]["C1"]) for smooth monotonic arc
PARETO_ALPHAS = (0.0, 0.25, 0.50, 0.75, 1.0)
PARETO_PSNR = (28.245, 28.257, 28.163, 27.977, 27.732)
PARETO_LPIPS = (0.3448, 0.3278, 0.3095, 0.2971, 0.2961)
PARETO_COLORS = ("1B5AA3", "3E628E", "6E5D63", "985636", "B8500B")

# Kodak kodim08 ROI matching detail crops in assets/
ROI = (102, 114, 228, 177)

# Palettes: (top_fill, bottom_fill_or_None, border_stroke)
# NOTE: end != fill is ONLY used on axis-aligned rect items so editable_svg()
# preserves exact len(patches) == len(gradients).
PLATFORM_BG = ("F9FBFD", "EFF4FA", WIRE)
SLATE_BOX = ("F6F9FC", "E2EAF3", "7B93AC")
ICE_BOX = ("FFFFFF", "F1F6FC", "93B0CA")
SKY_BOX = ("F3F8FF", "DCEBFC", "4D88C8")
MINT_BOX = ("F2FBF8", "D6F1E8", "429B86")
HONEY_BOX = ("FFFBF5", "FCE6CB", "D4833E")
ROSE_BOX = ("FFF6F7", "FBE4E8", "D699A5")
CARD_SKY = ("F7FBFF", None, "7BA7D7")
CARD_MINT = ("F5FCF9", None, "6EB5A3")
CARD_HONEY = ("FFFCF7", None, "DDA872")


class Drawing:
    """Ordered vector primitives with semantic group tags for scene.json & parts."""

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
            attrs["points"] = [[round(x + self.dx, 3), round(y + self.dy, 3)]
                               for x, y in attrs["points"]]
        else:
            attrs["x"] = round(attrs["x"] + self.dx, 3)
            attrs["y"] = round(attrs["y"] + self.dy, 3)
            attrs["w"] = round(attrs["w"], 3)
            attrs["h"] = round(attrs["h"], 3)
        self.items.append(dict(kind=kind, group=self.group, **attrs))

    def box(self, x: float, y: float, w: float, h: float, palette=ICE_BOX,
            r: float = 5.0, lw: float = 1.25, shadow: bool = False, **kw):
        fill, end, stroke = palette
        data = dict(x=x, y=y, w=w, h=h, fill=fill, stroke=stroke, radius=r, lw=lw,
                    shadow=shadow, **kw)
        if end and end != fill:
            data["end"] = end
        self.add("rect", **data)

    def solid(self, x: float, y: float, w: float, h: float, fill: str | None,
              r: float = 0.0, stroke: str | None = None, lw: float = 1.0, **kw):
        data = dict(x=x, y=y, w=w, h=h, radius=r, **kw)
        if fill is not None:
            data["fill"] = fill
        if stroke is not None:
            data["stroke"] = stroke
            data["lw"] = lw
        self.add("rect", **data)

    def poly(self, points, fill: str | None = None, stroke: str | None = None,
             lw: float = 1.2, **kw):
        # Always solid fill (no end gradient on poly) per editable_svg contract.
        data = dict(points=points, **kw)
        if fill is not None:
            data["fill"] = fill
        if stroke is not None:
            data["stroke"] = stroke
            data["lw"] = lw
        self.add("poly", **data)

    def circle(self, x: float, y: float, r: float, fill: str | None = WHITE,
               stroke: str | None = None, lw: float = 1.2, **kw):
        data = dict(x=x - r, y=y - r, w=2 * r, h=2 * r, **kw)
        if fill is not None:
            data["fill"] = fill
        if stroke is not None:
            data["stroke"] = stroke
            data["lw"] = lw
        self.add("ellipse", **data)

    def path(self, *points, color: str = WIRE, lw: float = 1.6,
             arrow: bool = False, **kw):
        self.add("line", points=points, stroke=color, lw=lw, arrow=arrow, **kw)

    def arrow(self, *points, color: str = WIRE, lw: float = 1.65, **kw):
        self.path(*points, color=color, lw=lw, arrow=True, **kw)

    def label(self, x: float, y: float, w: float, text: str, size: float = 13.5,
              *, tex: str | None = None, color: str = INK, bold: bool = False,
              align: str = "center", angle: float = 0.0):
        h = size * 1.22
        left = x - {"left": 0.0, "center": 0.5, "right": 1.0}[align] * w
        self.add("text", x=left, y=y - h / 2.0, w=w, h=h, text=text, tex=tex,
                 size=size, color=color, bold=bold, align=align, angle=angle)

    def photo(self, x: float, y: float, w: float, filename: str, edge: str):
        h = w * 260.0 / 325.0
        self.solid(x - 2.0, y - 2.0, w + 4.0, h + 4.0, WHITE, r=3.0,
                   stroke=edge, lw=1.35)
        self.add("image", file=filename, x=x, y=y, w=w, h=h)
        return h

    def plus_op(self, x: float, y: float, r: float = 9.5, stroke: str = WIRE,
                fill: str = WHITE):
        self.circle(x, y, r, fill=fill, stroke=stroke, lw=1.5)
        a = r * 0.52
        self.path((x - a, y), (x + a, y), color=stroke, lw=1.65)
        self.path((x, y - a), (x, y + a), color=stroke, lw=1.65)

    def lock_icon(self, x: float, y: float, scale: float = 0.82, color: str = WIRE):
        s = scale
        shackle = [(x - 4.6 * s, y)]
        for i in range(13):
            ang = math.pi * i / 12.0
            shackle.append((x - 4.6 * s * math.cos(ang),
                            y - s * (3.2 + 4.4 * math.sin(ang))))
        shackle.append((x + 4.6 * s, y))
        self.path(*shackle, color=color, lw=1.7 * s)
        self.solid(x - 7.2 * s, y - 1.2 * s, 14.4 * s, 10.6 * s, color, r=1.8 * s)
        self.circle(x, y + 3.2 * s, 1.5 * s, fill=WHITE)
        self.path((x, y + 3.4 * s), (x, y + 6.3 * s), color=WHITE, lw=1.5 * s)

    def badge(self, x: float, y: float, n: int, color: str, r: float = 11.0):
        self.circle(x, y, r + 1.6, fill=WHITE)
        self.circle(x, y, r, fill=color)
        self.label(x, y, r * 1.8, str(n), size=r * 1.22, color=WHITE, bold=True)


def draw_title_banner(d: Drawing):
    d.group = "Title banner"
    d.path((16, 22), (166, 22), color=RULE, lw=1.4)
    d.circle(172, 22, 2.4, fill=BLUE)
    d.label(
        516, 22, 668,
        "Dual-Domain Semantic JSCC & Waveform-Invariant Transceiver",
        size=19.2, bold=True, color=INK,
    )
    d.circle(860, 22, 2.4, fill=AMBER)
    d.path((866, 22), (1016, 22), color=RULE, lw=1.4)


def draw_tx_inputs(d: Drawing):
    """Left VA-003 narrow input column: RGB Source image + Nominal Scalar CQI."""
    d.group = "TX source and nominal CQI inputs"
    # Input Card 0: RGB Image Source
    d.box(14, 52, 92, 130, ICE_BOX, r=6, lw=1.3)
    d.solid(14, 52, 92, 22, "E3ECF5", r=5, stroke="93B0CA", lw=1.1)
    d.label(60, 63, 86, "Source RGB x", size=12.6,
            tex=r"Source $\mathbf{x}$", bold=True, color=INK)
    d.photo(21, 83, 78, "kodim08_src.png", "7D99B5")
    d.label(60, 164, 86, "kodim08 RGB", size=11.4, color=SUB)

    # Input Card 1: Stale / Nominal Scalar SNR Condition
    d.box(14, 194, 92, 118, ICE_BOX, r=6, lw=1.3)
    d.solid(14, 194, 92, 22, "E3ECF5", r=5, stroke="93B0CA", lw=1.1)
    d.label(60, 205, 86, "Scalar CQI", size=12.6, bold=True, color=INK)
    d.solid(21, 223, 78, 81, WHITE, r=4, stroke="BDCDDD", lw=1.0)
    d.label(60, 239, 72, "Scalar γ_{nom}", size=12.0,
            tex=r"Scalar $\gamma_{\mathrm{nom}}$", bold=True, color=BLUE)
    d.label(60, 263, 72, "Nominal / stale", size=10.8, color=SUB)
    d.solid(25, 279, 70, 19, "FDF1F3", r=3.5, stroke="DDA2AE", lw=0.9)
    d.label(60, 288.5, 68, "0 CSI fb.", size=11.2, bold=True, color=CRIMSON)


def draw_isometric_tensor_cube(d: Drawing, x0: float, y0: float):
    """Authentic 3D isometric stacked feature tensor slices (k active vs 320-k unsent)."""
    # 7 isometric slabs progressing from back-right (unsent gray) to front-left (active blue)
    # Front face of each slice is w_face x h_face, extruded by (dx_depth, -dy_depth)
    w_face, h_face = 38.0, 56.0
    thick_x, thick_y = 5.4, 3.6
    # Draw from back (index 6) to front (index 0) for proper painter's occlusion
    slabs = [
        # (is_active, front_fill, top_fill, side_fill, stroke)
        (True,  "1B5AA3", "5C9CE0", "13437D", "0F3566"),  # k=32 core
        (True,  "3276C2", "78B2EC", "215899", "164680"),  # k=64 tier
        (True,  "5D9CE0", "9CC8F5", "407BBF", "2962A3"),  # k=96 tier
        (False, "E2E9F0", "F1F5F9", "CBD5E1", "98AABF"),
        (False, "E2E9F0", "F1F5F9", "CBD5E1", "98AABF"),
        (False, "E2E9F0", "F1F5F9", "CBD5E1", "98AABF"),
        (False, "E2E9F0", "F1F5F9", "CBD5E1", "98AABF"),
    ]
    for idx in range(len(slabs) - 1, -1, -1):
        active, f_col, t_col, s_col, edge = slabs[idx]
        sx = x0 + idx * (thick_x + 1.3)
        sy = y0 - idx * (thick_y + 0.5)
        # Front face
        d.solid(sx, sy, w_face, h_face, f_col, stroke=edge, lw=0.95)
        # Top isometric parallelogram
        d.poly([
            (sx, sy),
            (sx + thick_x, sy - thick_y),
            (sx + w_face + thick_x, sy - thick_y),
            (sx + w_face, sy),
        ], fill=t_col, stroke=edge, lw=0.9)
        # Right isometric side face
        d.poly([
            (sx + w_face, sy),
            (sx + w_face + thick_x, sy - thick_y),
            (sx + w_face + thick_x, sy + h_face - thick_y),
            (sx + w_face, sy + h_face),
        ], fill=s_col, stroke=edge, lw=0.9)

    # Etch spatial latent grid (4 x 5) on the frontmost active blue slice
    for gx in range(1, 4):
        px = x0 + gx * (w_face / 4.0)
        d.path((px, y0 + 1), (px, y0 + h_face - 1), color="5C9CE0", lw=0.65)
    for gy in range(1, 5):
        py = y0 + gy * (h_face / 5.0)
        d.path((x0 + 1, py), (x0 + w_face - 1, py), color="5C9CE0", lw=0.65)


def draw_transceiver_platform(d: Drawing):
    """Central VA-003 Framed Multi-Mechanism Transceiver Platform (Top Tier)."""
    d.group = "Framed transceiver platform"
    # Outer VA-003 Platform Frame
    d.box(118, 52, 710, 260, PLATFORM_BG, r=9, lw=2.1, shadow=True)
    # VA-003 top structural title bar
    d.solid(118, 52, 710, 23, "DCE5F0", r=8, stroke=WIRE, lw=1.4)
    d.solid(119, 66, 708, 9, "DCE5F0")
    d.path((118, 75), (828, 75), color=WIRE, lw=1.2)
    d.label(
        473, 63.5, 690,
        "Waveform-Invariant Dual-Domain JSCC Transceiver Platform",
        size=13.6, bold=True, color=INK,
    )

    cy = 166.0

    # --- Stage A: Frozen SwinJSCC Encoder E_phi (x = 128..210) ---
    d.group = "SwinJSCC encoder and rate mask"
    enc_pts = [(130, cy - 46), (208, cy - 32), (208, cy + 32), (130, cy + 46)]
    d.poly(enc_pts, fill="E7EEF6", stroke="6B85A0", lw=1.45)
    d.lock_icon(197, cy - 28, scale=0.72, color=WIRE)
    d.label(167, cy - 19, 72, "Frozen", size=11.6, color=SUB)
    d.label(167, cy, 74, "SwinJSCC", size=13.2, bold=True, color=INK)
    d.label(167, cy + 20, 74, "Encoder E_{φ}", size=12.4,
            tex=r"Encoder $E_\phi$", color=INK)

    # Arrows from left inputs into Encoder
    d.arrow((106, 134), (130, 134), color=WIRE, lw=1.65)
    d.arrow((106, 253), (169, 253), (169, cy + 39), color=BLUE, lw=1.5)
    d.solid(128, 262, 82, 20, WHITE, r=4, stroke="B8C9DA", lw=0.9)
    d.label(169, 272, 78, "SNR cond. only", size=11.0, color=SUB)

    # --- Stage B: 3D Isometric Stacked Feature Tensor Cube (x = 222..322) ---
    d.arrow((208, cy), (226, cy), color=WIRE, lw=1.65)
    d.label(273, 92, 98, "k ∈ {32,64,96}", size=12.2,
            tex=r"$k\in\{32,64,96\}$", bold=True, color=BLUE)
    draw_isometric_tensor_cube(d, x0=231, y0=136)
    d.label(273, 208, 96, "k active / 320-k", size=11.6,
            tex=r"$k$ sent / $320{-}k$ off", bold=True, color=BLUE)
    d.solid(228, 224, 90, 20, "EEF5FD", r=4, stroke="8AB4DE", lw=0.95)
    d.label(273, 234, 86, "+ 10-bit AGC", size=11.2, bold=True, color=BLUE)
    d.label(273, 258, 96, "Nested rate mask", size=11.0, color=SUB)

    # --- Stage C: 16 x 256 Subband-Symbol Frame Matrix [Mechanism 1] (x = 332..450) ---
    d.group = "16x256 subband-symbol frame matrix"
    d.arrow((318, cy), (334, cy), color=WIRE, lw=1.65)
    d.box(334, 84, 116, 214, SKY_BOX, r=6, lw=1.35)
    d.solid(334, 84, 116, 21, "D4E6FA", r=5, stroke="4D88C8", lw=1.1)
    d.label(392, 94.5, 110, "16×256 Frame", size=12.6,
            tex=r"$16{\times}256$ Frame", bold=True, color=BLUE)
    d.label(392, 115, 110, "B=16 subbands", size=11.2,
            tex=r"$B{=}16$ subbands", color=SUB)

    # True 16-row x 12-col Frame Matrix Mosaic (4 colored Chu-4Ring cols + 8 QPSK payload cols)
    gx0, gy0 = 345.0, 126.0
    cell_w, cell_h = 7.4, 5.4
    d.solid(gx0 - 1.5, gy0 - 1.5, 12 * cell_w + 5.0, 16 * cell_h + 3.0,
            WHITE, r=2, stroke="7FA8D4", lw=0.95)
    qpsk_tints = ("BFD9F5", "9CC3EC", "D8E8FA", "ADCFF2")
    for row_b in range(16):
        ry = gy0 + row_b * cell_h
        # 4 Chu-CO-4Ring pilot columns
        for col_p in range(4):
            cx = gx0 + col_p * cell_w
            d.solid(cx, ry, cell_w - 0.7, cell_h - 0.7, RING_COLORS[col_p])
        # 8 visual QPSK-scrambled payload columns (representing N_d = 252)
        for col_d in range(8):
            cx = gx0 + 2.0 + (4 + col_d) * cell_w
            tint = qpsk_tints[(row_b * 3 + col_d * 5) % 4]
            d.solid(cx, ry, cell_w - 0.7, cell_h - 0.7, tint)
    # Separator line between 4 pilots and 252 payload columns
    sep_x = gx0 + 4 * cell_w + 0.6
    d.path((sep_x, gy0 - 1.5), (sep_x, gy0 + 16 * cell_h + 1.5), color=WIRE, lw=1.1)

    d.label(359, 224, 34, "4 Chu", size=10.8, bold=True, color=BLUE)
    d.label(411, 224, 68, "252 QPSK", size=10.8, bold=True, color=INK)
    d.label(392, 246, 110, "1.56% pilot ovhd.", size=11.4, bold=True, color=BLUE)
    d.label(392, 266, 110, "0 dB PAPR · QPSK", size=11.0, color=SUB)

    # --- Stage D: Dual-Mode SC / 16-pt IFFT OFDM RF Channel Chamber (x = 464..616) ---
    d.group = "Dual-mode RF channel chamber"
    d.arrow((450, cy), (464, cy), color=WIRE, lw=1.65)
    d.box(464, 84, 152, 214, ROSE_BOX, r=6, lw=1.35)
    d.solid(464, 84, 152, 21, "F6D2D9", r=5, stroke="D699A5", lw=1.1)
    d.label(540, 94.5, 146, "Dual-Mode RF Chamber", size=12.6,
            bold=True, color=CRIMSON)

    # Dual-Mode Waveform Pills (Single-Carrier vs 16-pt IFFT OFDM)
    d.solid(470, 110, 67, 18, WHITE, r=3.5, stroke="CF8D9A", lw=0.95)
    d.label(503.5, 119, 64, "Single-Carr.", size=10.8, bold=True, color=INK)
    d.solid(541, 110, 69, 18, WHITE, r=3.5, stroke="6F9FD1", lw=0.95)
    d.label(575.5, 119, 66, "16-pt OFDM", size=10.8, bold=True, color=BLUE)

    # Real Rapp SSPA AM/AM Saturation Knee Curve Mini-Plot (x = 470..610, y = 133..191)
    d.solid(470, 133, 140, 58, WHITE, r=4, stroke="DFB0BA", lw=0.95)
    ax_x0, ax_y0 = 478.0, 183.0
    ax_w, ax_h = 66.0, 42.0
    # Axes
    d.path((ax_x0, ax_y0 - ax_h), (ax_x0, ax_y0), (ax_x0 + ax_w, ax_y0),
           color="94A3B8", lw=1.0)
    # Dashed linear reference & saturation ceiling A_sat
    d.path((ax_x0, ax_y0), (ax_x0 + 44, ax_y0 - 40), color="B0BEC5", lw=0.9, dash=True)
    sat_y = ax_y0 - 33.0
    d.path((ax_x0, sat_y), (ax_x0 + ax_w, sat_y), color="DDA0AC", lw=0.9, dash=True)
    # Exact Rapp SSPA AM/AM curve: g(a) = a / (1 + (a / A_sat)^(2p))^(1/(2p)), p = 2.0
    rapp_pts = []
    for step in range(25):
        u = 2.4 * step / 24.0
        g = u / ((1.0 + (u / 1.0) ** 4.0) ** 0.25)
        rapp_pts.append((ax_x0 + (u / 2.4) * (ax_w - 3.0), ax_y0 - g * 33.0))
    d.path(*rapp_pts, color=CRIMSON, lw=2.0)
    # Mark 4 Chu ring operating points along the Rapp curve
    for r_val, r_col in zip(CO4_RADII, RING_COLORS):
        u = r_val * 0.78
        g = u / ((1.0 + u ** 4.0) ** 0.25)
        d.circle(ax_x0 + (u / 2.4) * (ax_w - 3.0), ax_y0 - g * 33.0,
                 2.1, fill=r_col, stroke=WHITE, lw=0.5)
    # Right side of mini-plot: clear legend labels with zero line overlap
    d.label(577, 147, 60, "AM/AM", size=11.2, bold=True, color=CRIMSON)
    d.label(577, 164, 60, "PA knee", size=11.0, color=CRIMSON)
    d.label(577, 180, 62, "1 of 5 tests:", size=10.6, color=SUB)

    # 5 Alternative Physical RF Impairment Badges (3 rows, crisp spacing)
    badges_rf = [
        (470, 197, 68, "AWGN 10dB"),
        (542, 197, 68, "Rapp+AM/PM"),
        (470, 221, 68, "Middleton-A"),
        (542, 221, 68, "I/Q Imbal."),
        (470, 245, 140, "Multipath + Stale CQI"),
    ]
    for bx, by, bw, btxt in badges_rf:
        d.solid(bx, by, bw, 19.5, WHITE, r=3.5, stroke="D99CA8", lw=0.95)
        d.label(bx + bw / 2.0, by + 9.75, bw - 4, btxt, size=10.5,
                bold=True, color="872032")
    d.label(540, 280, 144, "Alternative RF test links", size=10.8, color=SUB)

    # --- Stage E: Direct-Anchored Gated WL-DA Equalizer [Mechanism 2] (x = 630..718) ---
    d.group = "Gated WL-DA equalizer"
    d.arrow((616, cy), (630, cy), color=WIRE, lw=1.65)
    d.box(630, 84, 88, 214, MINT_BOX, r=6, lw=1.35)
    d.solid(630, 84, 88, 21, "CBECE2", r=5, stroke="429B86", lw=1.1)
    d.label(674, 94.5, 84, "Gated WL-DA", size=12.4, bold=True, color=TEAL)

    # Visual Mini-Circuit inside Stage E
    d.solid(636, 111, 76, 22, WHITE, r=3.5, stroke="75BEA9", lw=0.95)
    d.label(674, 122, 72, "Gate g_{WL}", size=11.2,
            tex=r"Gate $g_{\mathrm{WL}}$", bold=True, color=TEAL)
    # Parallel LMMSE + WL fusion schematic chips
    d.solid(635, 139, 55, 21, WHITE, r=3.5, stroke="8AB4C9", lw=0.9)
    d.label(662.5, 149.5, 51, "LMMSE", size=10.4, bold=True, color=INK)
    d.solid(635, 165, 55, 21, "E0F5EE", r=3.5, stroke="429B86", lw=0.95)
    d.label(662.5, 175.5, 51, "g_{WL} WL", size=10.2,
            tex=r"$g_{\mathrm{WL}}\,\text{WL}$", bold=True, color=TEAL)
    # Summing junction on right of chips -> continuous route into 64-Probe TF
    d.path((690, 149.5), (703, 149.5), (703, 156), color=TEAL, lw=1.3)
    d.path((690, 175.5), (703, 175.5), (703, 169), color=TEAL, lw=1.3)
    d.plus_op(703, 162.5, r=6.3, stroke=TEAL)
    d.arrow((703, 169), (703, 193), (674, 193), (674, 203), color=TEAL, lw=1.3)

    # 64-probe Transformer + QPSK^-1
    d.solid(636, 203, 76, 24, "D6EFE7", r=3.5, stroke="429B86", lw=1.0)
    d.label(674, 215, 72, "64-Probe TF", size=11.0, bold=True, color=TEAL)
    d.solid(636, 233, 76, 22, WHITE, r=3.5, stroke="88AED2", lw=0.95)
    d.label(674, 244, 72, "QPSK^{-1}", size=11.2,
            tex=r"$\text{QPSK}^{-1}$", bold=True, color=BLUE)
    d.label(674, 273, 82, "O(B N_{d})", size=11.4,
            tex=r"$\mathcal{O}(B N_d)$", bold=True, color=SUB)

    # --- Stage F: Rank-24 alpha-LoRA SwinJSCC Decoder D_psi [Mechanism 3] (x = 732..820) ---
    d.group = "Rank-24 alpha-LoRA decoder"
    d.arrow((718, cy), (733, cy), color=WIRE, lw=1.65)
    # Tap latent z_0 into top single-pass alpha-refinement block
    d.circle(724, cy, 2.0, fill=AMBER)
    d.arrow((724, cy), (724, 100), (734, 100), color=AMBER, lw=1.35)

    # Expanding Decoder trapezoid
    dec_pts = [(733, cy - 34), (817, cy - 48), (817, cy + 48), (733, cy + 34)]
    d.poly(dec_pts, fill="FBF4EA", stroke="C9823E", lw=1.45)
    d.lock_icon(806, cy - 34, scale=0.72, color=WIRE)
    d.label(776, cy - 19, 78, "SwinJSCC", size=12.6, bold=True, color=INK)
    d.label(776, cy - 1, 78, "Decoder D_{ψ}", size=11.8,
            tex=r"Decoder $D_\psi$", color=INK)
    d.solid(739, cy + 12, 74, 20, "FDE7CA", r=3.5, stroke="D4833E", lw=1.0)
    d.label(776, cy + 22, 70, "+αBA (r=24)", size=9.8,
            tex=r"$+\alpha\mathbf{B}\mathbf{A}\;(r{=}24)$", bold=True, color=AMBER)

    # Top single-pass alpha-highway pill above decoder trapezoid
    d.solid(734, 86, 83, 27, "FFF6EC", r=4.5, stroke="D4833E", lw=1.05)
    d.label(775.5, 99.5, 79, "1-Pass α-Ref.", size=11.0,
            tex=r"1-Pass $\alpha$-Ref.", bold=True, color=AMBER)
    d.arrow((775.5, 113), (775.5, 125), color=AMBER, lw=1.4)

    # Bottom shared-checkpoint continuous control pill + control arrow into LoRA
    d.box(732, 234, 87, 52, HONEY_BOX, r=5, lw=1.15)
    d.label(775.5, 250, 82, "1 shared ckpt", size=10.8, bold=True, color=INK)
    d.label(775.5, 270, 82, "α ∈ [0, 1]", size=11.8,
            tex=r"$\alpha\in[0,1]$", bold=True, color=AMBER)
    d.arrow((775.5, 234), (775.5, 207), color=AMBER, lw=1.4)


def draw_rx_endpoints(d: Drawing):
    """Right VA-003 output column: Dual Kodak Reconstructions + Loupes + alpha-Slider."""
    d.group = "Dual Kodak reconstructions and alpha slider"
    d.box(838, 52, 180, 260, ICE_BOX, r=8, lw=1.35)
    d.solid(838, 52, 180, 22, "E3ECF5", r=6, stroke="93B0CA", lw=1.1)
    d.label(928, 63, 172, "Dual Reconstructions (α)", size=12.4,
            tex=r"Reconstructions $\hat{\mathbf{x}}(\alpha)$", bold=True, color=INK)

    # Fork from Decoder output (817, 166) into the two endpoint loupes
    d.path((817, 166), (829, 166), color=WIRE, lw=1.7)
    d.circle(829, 166, 2.6, fill=WIRE)

    left_roi, top_roi, right_roi, bot_roi = ROI
    det_x, det_w = 846.0, 66.0
    det_h = det_w * (bot_roi - top_roi) / (right_roi - left_roi)  # 33.0
    img_x, img_w = 921.0, 68.0

    endpoints = [
        (0, "kodim08_det_a0", "Distortion x̂(0)", r"Distortion $\hat{\mathbf{x}}(0)$",
         "22.02 dB · 0.3651 LPIPS", BLUE, 84.0),
        (1, "kodim08_perc_a1", "Perception x̂(1)", r"Perception $\hat{\mathbf{x}}(1)$",
         "21.76 dB · 0.3375 LPIPS", AMBER, 194.0),
    ]
    for idx, stem, plain_t, tex_t, metric_str, col, y_top in endpoints:
        # Title & exact PSNR / LPIPS metric line
        d.label(919, y_top + 6, 150, plain_t, size=12.2, tex=tex_t,
                bold=True, color=col)
        d.label(919, y_top + 23, 152, metric_str, size=10.8, color=INK)

        iy = y_top + 35.0
        dy = iy + 11.0
        # Branch arrow from decoder fork into loupe
        d.arrow((829, 166), (829, dy + det_h / 2.0), (det_x, dy + det_h / 2.0),
                color=col, lw=1.45)

        # Full Kodak reconstruction image
        d.photo(img_x, iy, img_w, f"{stem}.png", col)

        # ROI highlight box on full Kodak image + magnifying loupe rays
        rx0 = img_x + left_roi * img_w / 325.0
        rx1 = img_x + right_roi * img_w / 325.0
        ry0 = iy + top_roi * img_w / 325.0
        ry1 = iy + bot_roi * img_w / 325.0
        d.solid(rx0, ry0, rx1 - rx0, ry1 - ry0, None, stroke=WIRE, lw=2.2)
        d.solid(rx0, ry0, rx1 - rx0, ry1 - ry0, None, stroke="FFF176", lw=1.3)

        for sy_pt, ty_pt in ((ry0, dy), (ry1, dy + det_h)):
            d.path((rx0, sy_pt), (det_x + det_w, ty_pt), color=WHITE, lw=2.4)
            d.path((rx0, sy_pt), (det_x + det_w, ty_pt), color=col, lw=1.2)

        # Magnified detail crop
        d.add("image", file=f"{stem}_detail.png", x=det_x, y=dy, w=det_w, h=det_h)
        d.solid(det_x, dy, det_w, det_h, None, stroke=col, lw=1.4)

    # Continuous alpha in [0, 1] vertical slider along right margin (x = 1003)
    sx = 1002.0
    d.box(sx, 118, 6, 126, ("1B5AA3", "B8500B", "7B8B9C"), r=3, lw=0.75)
    d.label(sx + 3, 104, 18, "0", size=12.0, bold=True, color=BLUE)
    d.circle(sx + 3, 181, 8.8, fill=WHITE, stroke=WIRE, lw=1.5)
    d.label(sx + 3, 181, 16, "α", size=12.4, tex=r"$\alpha$", bold=True, color=INK)
    d.label(sx + 3, 258, 18, "1", size=12.0, bold=True, color=AMBER)

    d.label(923, 299, 164, "Same Rapp PA reception", size=11.0, color=SUB)


def draw_cross_tier_callouts(d: Drawing):
    """Numbered callout badges (1, 2, 3) & orthogonal tracks linking Tier 1 -> Tier 2."""
    d.group = "Cross-tier mechanism callout links"
    # Clean unobstructed corridor between y = 298 and y = 354
    routes = [
        (1, 392.0, 175.0, BLUE),
        (2, 674.0, 516.0, TEAL),
        (3, 775.5, 857.0, AMBER),
    ]
    offsets_y = {1: 325.0, 2: 332.0, 3: 339.0}
    for num_id, x_top, x_bot, col in routes:
        ym = offsets_y[num_id]
        d.path((x_top, 309), (x_top, ym), (x_bot, ym), (x_bot, 354),
               color=col, lw=1.6, dash=True)
        d.circle(x_bot, 354, 3.2, fill=col)
        d.badge(x_top, 299, num_id, col, r=10.5)


def draw_card1_chu_scrambling(d: Drawing):
    """Card 1: Waveform-Invariant 2D Chu-CO-4Ring & Unitary QPSK Scrambling."""
    d.group = "Card 1: 2D Chu-CO-4Ring and QPSK scrambling"
    x0, y0, w, h = 14.0, 354.0, 322.0, 424.0
    d.box(x0, y0, w, h, CARD_SKY, r=8, lw=1.4, shadow=True)
    d.solid(x0 + 12, y0, w - 24, 4.5, BLUE, r=2)

    # VA-003 style mechanism header bar
    d.solid(x0 + 8, y0 + 8, w - 16, 42, "DFECFB", r=5, stroke="7AA7D8", lw=1.1)
    d.badge(x0 + 26, y0 + 29, 1, BLUE, r=11.5)
    d.label(x0 + 44, y0 + 19, w - 58, "Waveform-Invariant 2D Chu-CO-4Ring",
            size=13.4, bold=True, color=BLUE, align="left")
    d.label(x0 + 44, y0 + 38, w - 58, "& Unitary QPSK Payload Scrambling",
            size=12.2, bold=True, color=INK, align="left")

    # --- Sub-panel 1A (Left): Exact 4-Ring Polar Constellation ---
    d.solid(24, 412, 130, 158, WHITE, r=5, stroke="B4CCE6", lw=1.05)
    d.label(89, 425, 122, "4-Ring Probe v", size=12.2,
            tex=r"4-Ring Probe $v$", bold=True, color=BLUE)
    pcx, pcy, pscale = 89.0, 491.0, 31.0
    d.path((pcx - 48, pcy), (pcx + 48, pcy), color="CBD5E1", lw=0.9)
    d.path((pcx, pcy - 48), (pcx, pcy + 48), color="CBD5E1", lw=0.9)
    for r_val, r_col in zip(CO4_RADII, RING_COLORS):
        d.circle(pcx, pcy, r_val * pscale, fill=None, stroke=r_col, lw=0.95, dash=True)
    for (re_v, im_v), r_col in zip(CO4_POINTS, RING_COLORS):
        px = pcx + re_v * pscale
        py = pcy - im_v * pscale
        d.path((pcx, pcy), (px, py), color=r_col, lw=1.5)
        d.circle(px, py, 4.2, fill=r_col, stroke=WHITE, lw=1.0)
    d.label(89, 556, 122, "v^{T} v = 0 (CO)", size=11.4,
            tex=r"$v^\mathsf{T} v = 0$ (CO)", bold=True, color=BLUE)

    # --- Sub-panel 1B (Right): Envelope Plot (0 dB Flat Chu vs 12.0 dB Coherent Ramp) ---
    d.solid(162, 412, 164, 158, WHITE, r=5, stroke="B4CCE6", lw=1.05)
    d.label(244, 425, 156, "16-pt IFFT Envelope", size=12.2, bold=True, color=INK)

    px0, py_base = 174.0, 534.0
    pw_plot, ph_plot = 140.0, 92.0
    y_knee = 483.0
    # Shaded PA clipping region above knee (keep clear of labels)
    d.solid(px0, py_base - ph_plot, pw_plot, y_knee - (py_base - ph_plot),
            "FDECEF", r=0)
    # Axes
    d.path((px0, py_base - ph_plot), (px0, py_base), (px0 + pw_plot, py_base),
           color="7F95AC", lw=1.1)
    # PA Saturation Knee line
    d.path((px0, y_knee), (px0 + pw_plot, y_knee), color=CRIMSON, lw=1.15, dash=True)

    # 12.04 dB Coherent-Ramp spike curve (peaking at n=2.4 so right side is open)
    ramp_pts = []
    peak_x = px0 + 4.0 + (2.4 / 15.0) * (pw_plot - 8.0)
    peak_y = py_base - (4.0 / 4.3) * ph_plot
    for i in range(61):
        t = 15.0 * i / 60.0
        dt = t - 2.4
        if abs(dt) < 1e-4:
            amp = 4.0
        else:
            amp = abs(math.sin(math.pi * dt) / (16.0 * math.sin(math.pi * dt / 16.0))) * 4.0
        ramp_pts.append((px0 + 4.0 + (t / 15.0) * (pw_plot - 8.0),
                         py_base - (amp / 4.3) * ph_plot))
    d.path(*ramp_pts, color=CRIMSON, lw=1.7)

    # Flat 0.0 dB Chu time waveform across all 16 samples (|x| = 1.000 everywhere)
    y_chu = py_base - (1.18 / 4.3) * ph_plot  # ~ 508.7 (flat & safely below PA knee 483!)
    d.path((px0 + 4.0, y_chu), (px0 + pw_plot - 4.0, y_chu), color=BLUE, lw=2.2)
    for n_samp in range(16):
        sx = px0 + 4.0 + (n_samp / 15.0) * (pw_plot - 8.0)
        d.circle(sx, y_chu, 1.85, fill=BLUE)

    # Crisp non-overlapping callout pills inside Sub-panel 1B (drawn above curves!)
    d.path((peak_x + 2, peak_y + 1), (214, 449.5), color=CRIMSON, lw=1.0)
    d.solid(214, 441, 97, 17, WHITE, r=3, stroke="E3A6B2", lw=0.85)
    d.label(262.5, 449.5, 93, "12.0 dB ramp spike", size=10.4, bold=True, color=CRIMSON)

    d.solid(253, 465, 58, 15, WHITE, r=3, stroke="E3A6B2", lw=0.75)
    d.label(282, 472.5, 54, "PA knee", size=10.0, color=CRIMSON)

    d.solid(215, 489, 96, 16, WHITE, r=3, stroke="9BC0E6", lw=0.85)
    d.label(263, 497, 92, "0.0 dB flat Chu", size=10.6, bold=True, color=BLUE)

    d.label(244, 556, 156, "Same PA law (SC & OFDM)", size=11.0, color=SUB)

    # --- Sub-panel 1C (Middle): Exact Outer-Product & Radii Formula Strip ---
    d.solid(24, 578, 302, 86, "EAF3FC", r=5, stroke="88B2DF", lw=1.05)
    d.label(175, 594, 292, "P = c v^{T},   c_{b} = exp(-jπb^{2}/16)",
            size=12.6, tex=r"$P = c v^\mathsf{T},\quad c_b = \exp(-j\pi b^2/16)$",
            color=INK)
    d.label(175, 621, 292, "r = [0.415, 0.778, 1.124, 1.400]",
            size=12.4, tex=r"$r = [0.415,\, 0.778,\, 1.124,\, 1.400]$",
            bold=True, color=BLUE)
    d.label(175, 648, 292, "u_{4} = 1.96 ≤ 2  ·  G_{12} = 0  ·  κ = 1  ·  0 params",
            size=12.0,
            tex=r"$u_4 = 1.96 \le 2 \;\cdot\; G_{12} = 0 \;\cdot\; \kappa = 1 \;\cdot\; \text{0 params}$",
            bold=True, color=INK)

    # --- Sub-panel 1D (Bottom): Unitary QPSK 4-Point Payload Scrambling Ring ---
    d.solid(24, 672, 302, 96, WHITE, r=5, stroke="B4CCE6", lw=1.05)
    qcx, qcy, qr = 70.0, 720.0, 27.0
    d.path((qcx - 35, qcy), (qcx + 35, qcy), color="CBD5E1", lw=0.9)
    d.path((qcx, qcy - 35), (qcx, qcy + 35), color="CBD5E1", lw=0.9)
    d.circle(qcx, qcy, qr, fill="F5F9FF", stroke="4D88C8", lw=1.35)
    # 90-degree phase rotation arc indicator
    arc_pts = [(qcx + (qr - 8) * math.cos(a), qcy - (qr - 8) * math.sin(a))
               for a in (0.18 + 0.12 * k for k in range(11))]
    d.arrow(*arc_pts, color="4D88C8", lw=1.15)
    for k in range(4):
        ang = k * math.pi / 2.0
        d.circle(qcx + qr * math.cos(ang), qcy - qr * math.sin(ang),
                 4.6, fill=BLUE, stroke=WHITE, lw=1.0)

    d.label(116, 691, 202, "Unitary QPSK Scrambling",
            size=12.8, bold=True, color=BLUE, align="left")
    d.label(116, 719, 202, "s_{bd} ∈ {±1, ±j} sign / I-Q swaps",
            size=12.0, tex=r"$s_{bd}\in\{\pm 1,\pm j\}$ sign \& I/Q swaps",
            color=INK, align="left")
    d.label(116, 747, 202, "Circularizes payload · exact inv.",
            size=11.6, bold=True, color=SUB, align="left")


def draw_card2_gated_wlda(d: Drawing):
    """Card 2: Direct-Anchored Gated WL-DA & Conjugate Mirror Cancellation."""
    d.group = "Card 2: Direct-anchored gated WL-DA"
    x0, y0, w, h = 348.0, 354.0, 336.0, 424.0
    d.box(x0, y0, w, h, CARD_MINT, r=8, lw=1.4, shadow=True)
    d.solid(x0 + 12, y0, w - 24, 4.5, TEAL, r=2)

    # VA-003 style mechanism header bar
    d.solid(x0 + 8, y0 + 8, w - 16, 42, "D9F2E9", r=5, stroke="63B29E", lw=1.1)
    d.badge(x0 + 26, y0 + 29, 2, TEAL, r=11.5)
    d.label(x0 + 44, y0 + 19, w - 58, "Direct-Anchored Gated WL-DA",
            size=13.4, bold=True, color=TEAL, align="left")
    d.label(x0 + 44, y0 + 38, w - 58, "& Conjugate Mirror Cancellation",
            size=12.2, bold=True, color=INK, align="left")

    # --- Sub-panel 2A (Top): Visual I/Q Plane Before & After Mirror Cancellation ---
    d.solid(358, 412, 316, 128, WHITE, r=5, stroke="A4D4C7", lw=1.05)
    d.label(516, 426, 304, "Widely-Linear I/Q Model:   y = μx + νx* + w",
            size=12.4, tex=r"Widely-Linear I/Q Model:\quad $y = \mu x + \nu x^* + w$",
            bold=True, color=INK)

    # Left I/Q diagram: Improper skewed ellipse + conjugate mirror vector nu x*
    lcx, lcy = 428.0, 480.0
    ell_pts = []
    for k in range(36):
        th = 2.0 * math.pi * k / 36.0
        u, v = 31.0 * math.cos(th), 14.0 * math.sin(th)
        rot = 0.42
        rx = u * math.cos(rot) - v * math.sin(rot)
        ry = u * math.sin(rot) + v * math.cos(rot)
        ell_pts.append((lcx + rx, lcy - ry))
    d.poly(ell_pts, fill="FDF1F3", stroke="D699A5", lw=1.15)
    d.path((lcx - 38, lcy), (lcx + 38, lcy), color="CBD5E1", lw=0.9)
    d.path((lcx, lcy - 34), (lcx, lcy + 34), color="CBD5E1", lw=0.9)
    # Desired signal vector mu*x (blue, Q1) and conjugate mirror nu*x* (crimson, Q4)
    d.arrow((lcx, lcy), (lcx + 22, lcy - 19), color=BLUE, lw=1.8)
    d.arrow((lcx, lcy), (lcx + 17, lcy + 15), color=CRIMSON, lw=1.8)
    d.arrow((lcx + 22, lcy - 19), (lcx + 33, lcy - 7), color=CRIMSON, lw=1.2, dash=True)
    d.circle(lcx + 33, lcy - 7, 3.0, fill=CRIMSON)
    d.label(lcx + 10, lcy - 23, 24, "μx", size=10.2, tex=r"$\mu x$", bold=True, color=BLUE)
    d.label(lcx + 29, lcy + 16, 26, "νx*", size=10.2, tex=r"$\nu x^*$", bold=True, color=CRIMSON)
    d.label(428, 526, 134, "Before: νx* I/Q skew", size=11.2,
            tex=r"Before: $\nu x^*$ mirror skew", bold=True, color=CRIMSON)

    # Center cancellation arrow
    d.arrow((488, 480), (536, 480), color=TEAL, lw=2.0)
    d.solid(490, 454, 44, 18, "E6F7F1", r=3.5, stroke="63B29E", lw=0.85)
    d.label(512, 463, 40, "WL-DA", size=10.6, bold=True, color=TEAL)

    # Right I/Q diagram: Restored proper circular constellation
    rcx, rcy = 602.0, 480.0
    d.circle(rcx, rcy, 25.0, fill="EDF9F5", stroke="429B86", lw=1.3)
    d.path((rcx - 38, rcy), (rcx + 38, rcy), color="CBD5E1", lw=0.9)
    d.path((rcx, rcy - 34), (rcx, rcy + 34), color="CBD5E1", lw=0.9)
    # Faded cancelled mirror vector with crimson X cross-out
    d.path((rcx, rcy), (rcx + 16, rcy + 14), color="E2B5BE", lw=1.2, dash=True)
    mx, my = rcx + 12, rcy + 10.5
    d.path((mx - 3.5, my - 3.5), (mx + 3.5, my + 3.5), color=CRIMSON, lw=1.5)
    d.path((mx - 3.5, my + 3.5), (mx + 3.5, my - 3.5), color=CRIMSON, lw=1.5)
    # Clean restored signal vector
    d.arrow((rcx, rcy), (rcx + 20, rcy - 17), color=TEAL, lw=2.0)
    d.circle(rcx + 20, rcy - 17, 3.3, fill=TEAL, stroke=WHITE, lw=0.8)
    d.label(rcx + 32, rcy - 19, 20, "x̂", size=10.6, tex=r"$\hat{x}$", bold=True, color=TEAL)
    d.label(602, 526, 134, "After: mirror cancelled", size=11.2,
            bold=True, color=TEAL)

    # --- Sub-panel 2B (Middle): VA-003 Parallel Engines -> Fused Direct Anchor ---
    # Validation Gate Calibration Bar
    d.solid(358, 548, 316, 44, "E5F6F0", r=5, stroke="66B5A1", lw=1.05)
    d.label(516, 560, 306,
            "Gate g_{WL} ∈ [0,1]  ·  R-2 DOF  ·  [0.0248, 0.0497]",
            size=11.8,
            tex=r"Gate $g_{\mathrm{WL}}\in[0,1]$ $\cdot$ $R{-}2$ DOF $\cdot$ $[0.0248, 0.0497]$",
            bold=True, color=TEAL)
    d.label(516, 580, 306,
            "0.00% clean false trigger   ·   100% I/Q-skew activation",
            size=11.4, bold=True, color=INK)

    # Parallel Engine 1: Subband LMMSE
    d.box(358, 600, 186, 33, ICE_BOX, r=4.5, lw=1.15)
    d.label(451, 616.5, 178, "(1 - g_{WL}) Subband LMMSE",
            size=11.8, tex=r"$(1 - g_{\mathrm{WL}})$ Subband LMMSE",
            bold=True, color=INK)

    # Parallel Engine 2: Widely-Linear Correction
    d.box(358, 640, 186, 33, MINT_BOX, r=4.5, lw=1.15)
    d.label(451, 656.5, 178, "g_{WL}(S_{WL} - S_{LMMSE})",
            size=11.8, tex=r"$g_{\mathrm{WL}}(S_{\mathrm{WL}} - S_{\mathrm{LMMSE}})$",
            bold=True, color=TEAL)

    # Arrows into VA-003 Fused Direct Anchor Block
    d.arrow((544, 616.5), (562, 616.5), color=WIRE, lw=1.5)
    d.arrow((544, 656.5), (562, 656.5), color=TEAL, lw=1.5)
    d.solid(562, 600, 112, 73, "D4EFE6", r=5, stroke="2D8A74", lw=1.3)
    d.plus_op(618, 615, r=7.5, stroke=TEAL)
    d.label(618, 639, 106, "Direct Anchor", size=11.6, bold=True, color=TEAL)
    d.label(618, 659, 106, "S_{LMMSE}+ΔS_{WL}", size=11.2,
            tex=r"$S_{\mathrm{LMMSE}}{+}\Delta S_{\mathrm{WL}}$",
            bold=True, color=INK)

    # --- Sub-panel 2C (Bottom): 64-Probe Operator Transformer & Linear Complexity ---
    d.arrow((618, 673), (618, 684), color=TEAL, lw=1.5)
    d.solid(358, 684, 316, 84, WHITE, r=5, stroke="A4D4C7", lw=1.05)

    # Mini 64-probe Operator Transformer visual schematic on left (x = 368..430)
    d.solid(366, 692, 62, 68, "F0FAF6", r=4, stroke="7EC2B1", lw=0.95)
    # 4x3 colored probe tokens feeding 2 stacked transformer layers
    for r_idx, r_col in enumerate(RING_COLORS):
        for c_idx in range(4):
            d.circle(377 + c_idx * 13, 701 + r_idx * 6, 2.0, fill=r_col)
    d.solid(372, 726, 50, 13, "CBECE2", r=2.5, stroke="429B86", lw=0.85)
    d.label(397, 732.5, 46, "TF L1", size=9.8, bold=True, color=TEAL)
    d.solid(372, 742, 50, 13, "CBECE2", r=2.5, stroke="429B86", lw=0.85)
    d.label(397, 748.5, 46, "TF L2", size=9.8, bold=True, color=TEAL)

    # Transformer & complexity specs on right
    d.label(438, 701, 230, "64-Probe Operator Transformer",
            size=12.6, bold=True, color=TEAL, align="left")
    d.label(438, 726, 230, "2 layers · d=128 · radial poly + QPSK^{-1}",
            size=11.6, tex=r"2 layers $\cdot$ $d{=}128$ $\cdot$ radial poly + $\text{QPSK}^{-1}$",
            color=INK, align="left")
    d.label(438, 751, 230, "O((BR)^{2} + B N_{d})  ·  6.6× faster vs ICL",
            size=12.0, tex=r"$\mathcal{O}((BR)^2 + B N_d)$ $\cdot$ $6.6{\times}$ faster vs ICL",
            bold=True, color=TEAL, align="left")


def draw_card3_alpha_lora(d: Drawing):
    """Card 3: Single-Pass Continuous alpha-Refinement & Rank-24 LoRA."""
    d.group = "Card 3: Single-pass continuous alpha-refinement and LoRA"
    x0, y0, w, h = 696.0, 354.0, 322.0, 424.0
    d.box(x0, y0, w, h, CARD_HONEY, r=8, lw=1.4, shadow=True)
    d.solid(x0 + 12, y0, w - 24, 4.5, AMBER, r=2)

    # VA-003 style mechanism header bar
    d.solid(x0 + 8, y0 + 8, w - 16, 42, "FDEBD6", r=5, stroke="D89A5B", lw=1.1)
    d.badge(x0 + 26, y0 + 29, 3, AMBER, r=11.5)
    d.label(x0 + 44, y0 + 19, w - 58, "Single-Pass Continuous α-Refinement",
            size=13.2, tex=r"Single-Pass Continuous $\alpha$-Refinement",
            bold=True, color=AMBER, align="left")
    d.label(x0 + 44, y0 + 38, w - 58, "& Rank-24 Decoder LoRA Adaptation",
            size=12.2, bold=True, color=INK, align="left")

    # --- Sub-panel 3A (Top): Visual Latent Residual Highway ---
    d.solid(706, 412, 302, 110, WHITE, r=5, stroke="E2B88C", lw=1.05)
    # Input zero-filled 320-ch latent z_0
    d.box(713, 444, 54, 46, SLATE_BOX, r=4.5, lw=1.15)
    d.label(740, 457, 50, "320-ch", size=11.0, color=SUB)
    d.label(740, 476, 50, "z_{0}", size=13.2, tex=r"$z_0$", bold=True, color=INK)

    # Fork point at (775, 467)
    d.path((767, 467), (777, 467), color=WIRE, lw=1.6)
    d.circle(777, 467, 2.4, fill=WIRE)

    # Upper Exact Bypass Highway: (1 - alpha) z_0
    d.path((777, 467), (777, 434), (792, 434), color=BLUE, lw=1.6)
    d.solid(792, 420, 134, 28, "EEF5FD", r=4.5, stroke="679DD4", lw=1.05)
    d.label(859, 434, 128, "Bypass: (1 - α) z_{0}",
            size=11.8, tex=r"Bypass: $(1-\alpha)\,z_0$", bold=True, color=BLUE)
    d.arrow((926, 434), (951, 434), (951, 456), color=BLUE, lw=1.55)

    # Lower Single-Pass Refinement Highway: alpha * A(z_0 + Delta z)
    d.path((777, 467), (777, 498), (792, 498), color=AMBER, lw=1.6)
    d.solid(792, 484, 134, 28, "FFF3E4", r=4.5, stroke="D4833E", lw=1.05)
    d.label(859, 498, 128, "1-Pass: α A(z_{0}+Δz)",
            size=11.8, tex=r"1-Pass: $\alpha\mathcal{A}(z_0{+}\Delta z)$",
            bold=True, color=AMBER)
    d.arrow((926, 498), (951, 498), (951, 478), color=AMBER, lw=1.55)

    # Summing operator -> refined latent output
    d.plus_op(951, 467, r=10.0, stroke=WIRE)
    d.arrow((961, 467), (1000, 467), color=WIRE, lw=1.65)
    d.label(983, 446, 38, "z̃(α)", size=12.0, tex=r"$\tilde{z}(\alpha)$",
            bold=True, color=INK)

    # --- Sub-panel 3B (Middle): Locked Weight Matrix W_0 + Low-Rank Hourglass +alpha BA ---
    d.solid(706, 530, 302, 102, "FFFDF9", r=5, stroke="E2B88C", lw=1.05)

    # Locked W_0 matrix grid (x = 716..766, y = 544..616)
    wx, wy, ww, wh = 716.0, 546.0, 48.0, 68.0
    d.solid(wx, wy, ww, wh, "E5EDF5", r=3.5, stroke="667F99", lw=1.3)
    for k in range(1, 4):
        d.path((wx + k * ww / 4.0, wy + 1), (wx + k * ww / 4.0, wy + wh - 1),
               color="C7D5E3", lw=0.7)
        d.path((wx + 1, wy + k * wh / 4.0), (wx + ww - 1, wy + k * wh / 4.0),
               color="C7D5E3", lw=0.7)
    d.lock_icon(wx + ww / 2.0, wy + 22, scale=0.82, color=WIRE)
    d.solid(wx + 9, wy + 40, 30, 20, WHITE, r=3, stroke="9DB2C7", lw=0.8)
    d.label(wx + ww / 2.0, wy + 50, 28, "W_{0}", size=12.4,
            tex=r"$W_0$", bold=True, color=INK)

    # Plus sign between W_0 and Hourglass BA
    d.label(775, 582, 18, "+", size=15.0, bold=True, color=AMBER)

    # Low-rank Hourglass Triangles (+alpha B A, rank-24) (x = 786..848, y = 546..614)
    # Upper matrix B expanding from waist (817, 576) to top (791..843, 548)
    # Wait: horizontal hourglass (left A narrowing to waist -> right B expanding) reads L->R!
    hx0, hy0, hw, hh = 787.0, 550.0, 60.0, 60.0
    waist_h = 14.0
    mid_x = hx0 + hw / 2.0
    mid_y = hy0 + hh / 2.0
    # Left compression factor A
    d.poly([
        (hx0, hy0),
        (mid_x - 2, mid_y - waist_h / 2.0),
        (mid_x - 2, mid_y + waist_h / 2.0),
        (hx0, hy0 + hh),
    ], fill="FAD9B4", stroke="C96E1C", lw=1.25)
    # Right expansion factor B
    d.poly([
        (mid_x + 2, mid_y - waist_h / 2.0),
        (hx0 + hw, hy0),
        (hx0 + hw, hy0 + hh),
        (mid_x + 2, mid_y + waist_h / 2.0),
    ], fill="F6C28B", stroke=AMBER, lw=1.25)
    # Waist rank bottleneck bar
    d.solid(mid_x - 2.2, mid_y - waist_h / 2.0, 4.4, waist_h, AMBER, r=1)
    d.label(hx0 + 9, mid_y, 16, "B", size=11.6, tex=r"$\mathbf{B}$", bold=True, color=INK)
    d.label(hx0 + hw - 9, mid_y, 16, "A", size=11.6, tex=r"$\mathbf{A}$", bold=True, color=INK)
    d.label(mid_x, hy0 - 7, 54, "r = 24", size=11.0, bold=True, color=AMBER)

    # Formula & single-checkpoint specs on right (x = 858..1002)
    d.label(858, 553, 144, "Rank-24 LoRA Weights",
            size=12.4, bold=True, color=AMBER, align="left")
    d.label(858, 581, 144, "W(α) = W_{0} + αBA",
            size=13.0, tex=r"$W(\alpha) = W_0 + \alpha\mathbf{B}\mathbf{A}$",
            bold=True, color=INK, align="left")
    d.label(858, 608, 144, "1 shared checkpoint",
            size=11.6, bold=True, color=SUB, align="left")

    # --- Sub-panel 3C (Bottom): Mini Continuous (PSNR, LPIPS) Pareto Trajectory Arc ---
    d.solid(706, 640, 302, 128, WHITE, r=5, stroke="E2B88C", lw=1.05)
    d.label(857, 654, 292, "Continuous Distortion–Perception Pareto (α : 0 → 1)",
            size=11.8, tex=r"Continuous Distortion--Perception Pareto ($\alpha:0\to 1$)",
            bold=True, color=INK)

    # Mini Pareto Plot Axes (x = 726..852, y = 670..744)
    ax0, ay0 = 732.0, 742.0
    aw, ah = 114.0, 68.0
    d.arrow((ax0, ay0), (ax0 + aw, ay0), color="7F95AC", lw=1.15)
    d.arrow((ax0, ay0), (ax0, ay0 - ah), color="7F95AC", lw=1.15)
    d.label(ax0 + aw / 2.0, 756, 98, "PSNR (dB) →", size=10.4,
            tex=r"PSNR (dB) $\rightarrow$", color=SUB)
    d.label(718, ay0 - ah / 2.0, 64, "LPIPS-VGG", size=10.0,
            color=SUB, angle=90)

    # Map pinned empirical (PSNR, LPIPS) points into plot box:
    # Higher PSNR is right; Lower (better) LPIPS is down toward bottom-right
    p_min, p_max = 27.62, 28.36
    l_min, l_max = 0.288, 0.354
    pareto_xy = []
    for psnr_v, lpips_v in zip(PARETO_PSNR, PARETO_LPIPS):
        px = ax0 + 12.0 + ((psnr_v - p_min) / (p_max - p_min)) * (aw - 24.0)
        py = ay0 - 10.0 - ((lpips_v - l_min) / (l_max - l_min)) * (ah - 20.0)
        pareto_xy.append((px, py))

    d.path(*pareto_xy, color=AMBER, lw=2.1)
    for idx, ((px, py), col) in enumerate(zip(pareto_xy, PARETO_COLORS)):
        rad = 4.2 if idx in (0, 4) else 2.8
        d.circle(px, py, rad, fill=col, stroke=WHITE, lw=0.9)

    # Endpoint tags placed cleanly outside the curve
    x_a0, y_a0 = pareto_xy[0]
    x_a1, y_a1 = pareto_xy[-1]
    d.label(x_a0 - 20, y_a0 - 2, 34, "α=0", size=10.8,
            tex=r"$\alpha{=}0$", bold=True, color=BLUE)
    d.label(x_a1 + 2, y_a1 - 13, 36, "α=1", size=10.8,
            tex=r"$\alpha{=}1$", bold=True, color=AMBER)

    # Right readout card for kodim08 Rapp PA endpoints (x = 858..1000)
    d.solid(856, 668, 144, 90, "FFF9F2", r=4, stroke="E5C39E", lw=0.95)
    d.label(863, 681, 132, "kodim08 (Rapp PA):",
            size=11.0, bold=True, color=SUB, align="left")
    d.label(863, 703, 134, "α=0: 22.02 dB / 0.365",
            size=11.2, tex=r"$\alpha{=}0$: 22.02 dB / 0.365",
            bold=True, color=BLUE, align="left")
    d.label(863, 725, 134, "α=1: 21.76 dB / 0.338",
            size=11.2, tex=r"$\alpha{=}1$: 21.76 dB / 0.338",
            bold=True, color=AMBER, align="left")
    d.label(863, 746, 134, "Exact α=0 bypass",
            size=10.8, tex=r"Exact $\alpha{=}0$ bypass",
            bold=True, color=INK, align="left")


def draw_protocol_footer(d: Drawing):
    """Bottom protocol invariant summary bar."""
    d.group = "Protocol summary strip"
    d.box(14, 786, 1004, 24, ("F4F8FC", "EAF1F8", "B8C9DA"), r=5, lw=1.1)
    d.label(
        270, 798, 495,
        "Zero CSI Feedback  ·  1.56% Pilots  ·  0 dB Pilot PAPR (SC & OFDM)",
        size=11.8, bold=True, color=INK,
    )
    d.path((524, 790), (524, 806), color="9FB4C8", lw=1.2)
    d.label(
        770, 798, 476,
        "0.00% Clean Gate False Trigger  ·  Linear O(B N_{d})  ·  Continuous α ∈ [0,1]",
        size=11.8,
        tex=r"0.00\% Clean False Trigger $\cdot$ Linear $\mathcal{O}(B N_d)$ $\cdot$ Continuous $\alpha\in[0,1]$",
        bold=True, color=TEAL,
    )


def make_scene() -> dict:
    d = Drawing()
    draw_title_banner(d)
    draw_tx_inputs(d)
    draw_transceiver_platform(d)
    draw_rx_endpoints(d)
    draw_cross_tier_callouts(d)
    draw_card1_chu_scrambling(d)
    draw_card2_gated_wlda(d)
    draw_card3_alpha_lora(d)
    draw_protocol_footer(d)
    return dict(
        width=WIDTH,
        height=HEIGHT,
        assets=str(ASSETS_DIR),
        items=d.items,
    )


# ---------------------------------------------------------------------------
# TikZ & Editable Vector SVG / PDF / PNG Compiler (adapted from figA0)
# ---------------------------------------------------------------------------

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
        return (rf"\node[anchor=north west] at {point(x, y)} "
                rf"{{\includegraphics[width={num(w / 2)}bp]{{assets/{item['file']}}}}};")
    if kind == "text":
        raw = (item["text"]
               .replace("%", r"\%")
               .replace("&", r"\&")
               .replace("–", "--")
               .replace("·", r"$\cdot$")
               .replace("×", r"$\times$"))
        text = item.get("tex") or raw
        size = num(item["size"] / 2.0)
        align = item.get("align", "center")
        anchor = {"center": "center", "left": "west", "right": "east"}[align]
        cx = x + w * {"center": 0.5, "left": 0.0, "right": 1.0}[align]
        weight = r"\bfseries " if item.get("bold") else ""
        return (rf"\node[anchor={anchor},rotate={-item.get('angle', 0)},text=c{item['color']},"
                rf"font={{\fontsize{{{size}bp}}{{{size}bp}}\selectfont{weight}}}] "
                rf"at {point(cx, y + h / 2.0)} {{{text}}};")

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
    lines = [r"""% Auto-generated by B/build_candidate.py (Candidate B: Two-Tier Reorganized VA-003).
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
"""]
    lines.extend(rf"\definecolor{{c{color}}}{{HTML}}{{{color}}}" for color in sorted(colors))
    lines.append(r"""
\DeclareSymbolFont{operators}{OT1}{cmr}{m}{n}
\begin{document}
\begin{tikzpicture}[x=.5bp,y=-.5bp,line join=round,line cap=round,
  every node/.style={inner sep=0pt,outer sep=0pt}]
\path[use as bounding box] (0,0) rectangle """ + point(scene["width"], scene["height"]) + ";")
    previous = None
    for item in scene["items"]:
        if item["group"] != previous:
            previous = item["group"]
            lines.append("\n% " + (previous or "Connections"))
        lines.append(tikz_item(item))
    return "\n".join(lines) + "\n\\end{tikzpicture}\n\\end{document}\n"


# ---------------------------------------------------------------------------
# SVG Post-Processing & Semantic Component Parts Exporter
# ---------------------------------------------------------------------------

COMPONENT_SPECS = [
    {
        "id": "title-banner",
        "name": "Title Banner",
        "role": "header",
        "meaning": "Top figure title and framing rules.",
        "scene_box": [10, 4, 1012, 36],
    },
    {
        "id": "tx-inputs",
        "name": "TX Source & Nominal CQI Inputs",
        "role": "object",
        "meaning": "Kodak RGB source image x and nominal/stale scalar SNR CQI (zero CSI feedback).",
        "scene_box": [10, 48, 102, 268],
    },
    {
        "id": "transceiver-platform",
        "name": "Framed Dual-Domain Transceiver Platform",
        "role": "region",
        "meaning": "VA-003 framed end-to-end physical signal and latent tensor pipeline.",
        "scene_box": [114, 48, 718, 268],
    },
    {
        "id": "encoder-tensor-cube",
        "name": "Frozen SwinJSCC Encoder & 3D Tensor Cube",
        "role": "component",
        "meaning": "Pretrained SwinJSCC encoder E_phi and 3D isometric nested rate mask tensor (k vs 320-k).",
        "scene_box": [124, 78, 204, 224],
    },
    {
        "id": "frame-matrix-mech1",
        "name": "16x256 Subband-Symbol Frame Matrix",
        "role": "component",
        "meaning": "4 Chu-CO-4Ring pilot columns + 252 QPSK-scrambled payload columns across 16 subbands.",
        "scene_box": [330, 80, 124, 232],
    },
    {
        "id": "rf-channel-chamber",
        "name": "Dual-Mode SC/OFDM RF Channel Chamber",
        "role": "component",
        "meaning": "Single-carrier / 16-pt IFFT OFDM chamber with Rapp AM/AM saturation knee and 5 RF test families.",
        "scene_box": [460, 80, 160, 222],
    },
    {
        "id": "wlda-equalizer-mech2",
        "name": "Gated WL-DA Equalizer Module",
        "role": "component",
        "meaning": "Validation-gated LMMSE + WL anchor, 64-probe Transformer, and inverse QPSK.",
        "scene_box": [626, 80, 96, 232],
    },
    {
        "id": "lora-decoder-mech3",
        "name": "Rank-24 alpha-LoRA SwinJSCC Decoder",
        "role": "component",
        "meaning": "Locked SwinJSCC decoder D_psi with single-pass alpha refinement and rank-24 +alpha BA LoRA.",
        "scene_box": [728, 80, 96, 232],
    },
    {
        "id": "rx-reconstructions",
        "name": "Dual Kodak Reconstructions & alpha-Slider",
        "role": "object",
        "meaning": "Distortion x_hat(0) and perception x_hat(1) endpoints with magnified loupes and continuous alpha slider.",
        "scene_box": [826, 48, 196, 268],
    },
    {
        "id": "card1-chu-scrambling",
        "name": "Card 1: 2D Chu-CO-4Ring & QPSK Scrambling",
        "role": "region",
        "meaning": "4-ring polar constellation, 0 dB Chu vs 12.0 dB ramp envelope across PA knee, and unitary QPSK ring.",
        "scene_box": [10, 350, 330, 432],
    },
    {
        "id": "card2-gated-wlda",
        "name": "Card 2: Direct-Anchored Gated WL-DA",
        "role": "region",
        "meaning": "I/Q conjugate mirror cancellation, parallel LMMSE + WL fusion anchor, and 64-probe Transformer.",
        "scene_box": [344, 350, 344, 432],
    },
    {
        "id": "card3-alpha-lora",
        "name": "Card 3: Continuous alpha-Refinement & Rank-24 LoRA",
        "role": "region",
        "meaning": "Latent bypass/refinement highway, locked W_0 + rank-24 hourglass BA, and PSNR-LPIPS Pareto arc.",
        "scene_box": [692, 350, 330, 432],
    },
    {
        "id": "protocol-footer",
        "name": "Protocol Invariant Summary Strip",
        "role": "footer",
        "meaning": "Summary of feedback, pilot overhead, PAPR, gate calibration, linear complexity, and continuous alpha.",
        "scene_box": [10, 782, 1012, 32],
    },
]


def _mat_mul(m1, m2):
    a1, b1, c1, d1, e1, f1 = m1
    a2, b2, c2, d2, e2, f2 = m2
    return (
        a1 * a2 + c1 * b2,
        b1 * a2 + d1 * b2,
        a1 * c2 + c1 * d2,
        b1 * c2 + d1 * d2,
        a1 * e2 + c1 * f2 + e1,
        b1 * e2 + d1 * f2 + f1,
    )


def _parse_transform(t_str: str | None):
    m = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    if not t_str:
        return m
    for fn, args_s in re.findall(r"([a-zA-Z]+)\(([^)]*)\)", t_str):
        vals = [float(v) for v in re.split(r"[\s,]+", args_s.strip()) if v]
        if fn == "matrix" and len(vals) == 6:
            cur = tuple(vals)
        elif fn == "translate":
            tx = vals[0] if vals else 0.0
            ty = vals[1] if len(vals) > 1 else 0.0
            cur = (1.0, 0.0, 0.0, 1.0, tx, ty)
        elif fn == "scale":
            sx = vals[0] if vals else 1.0
            sy = vals[1] if len(vals) > 1 else sx
            cur = (sx, 0.0, 0.0, sy, 0.0, 0.0)
        elif fn == "rotate" and vals:
            ang = math.radians(vals[0])
            ca, sa = math.cos(ang), math.sin(ang)
            if len(vals) == 3:
                cx, cy = vals[1], vals[2]
                cur = _mat_mul((1, 0, 0, 1, cx, cy),
                               _mat_mul((ca, sa, -sa, ca, 0, 0), (1, 0, 0, 1, -cx, -cy)))
            else:
                cur = (ca, sa, -sa, ca, 0.0, 0.0)
        else:
            cur = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
        m = _mat_mul(m, cur)
    return m


def _apply_mat(m, pts):
    a, b, c, d, e, f = m
    xs = [a * x + c * y + e for x, y in pts]
    ys = [b * x + d * y + f for x, y in pts]
    return min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)


def _local(tag: str) -> str:
    return tag.split("}")[-1]


def _measure_svg_elements(root: ET.Element) -> dict[str, tuple[float, float, float, float]]:
    """Assign stable data-asset-key attributes and compute exact viewBox bounds."""
    bounds_by_key: dict[str, tuple[float, float, float, float]] = {}
    counter = 0
    primitives = {"path", "rect", "circle", "ellipse", "line", "polyline",
                  "polygon", "text", "image", "use"}

    def walk(node: ET.Element, parent_m, in_defs: bool = False):
        nonlocal counter
        lname = _local(node.tag)
        in_defs = in_defs or lname in {"defs", "clipPath", "marker", "pattern", "symbol", "mask"}
        cur_m = _mat_mul(parent_m, _parse_transform(node.get("transform")))
        if not in_defs and lname in primitives:
            counter += 1
            key = f"e{counter:04d}"
            node.set("data-asset-key", key)
            bbox = None
            if lname == "rect":
                rx = float(node.get("x", "0"))
                ry = float(node.get("y", "0"))
                rw = float(node.get("width", "0"))
                rh = float(node.get("height", "0"))
                bbox = _apply_mat(cur_m, [(rx, ry), (rx + rw, ry),
                                          (rx, ry + rh), (rx + rw, ry + rh)])
            elif lname == "image":
                ix = float(node.get("x", "0"))
                iy = float(node.get("y", "0"))
                iw = float(node.get("width", "1"))
                ih = float(node.get("height", "1"))
                bbox = _apply_mat(cur_m, [(ix, iy), (ix + iw, iy),
                                          (ix, iy + ih), (ix + iw, iy + ih)])
            elif lname == "path":
                d_attr = node.get("d", "")
                tokens = re.findall(r"[A-Za-z]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", d_attr)
                pts = []
                cx_p = cy_p = 0.0
                cmd = "M"
                i = 0
                param_counts = {"M": 2, "L": 2, "T": 2, "S": 4, "Q": 4, "C": 6}
                while i < len(tokens):
                    tok = tokens[i]
                    if tok.isalpha():
                        cmd = tok
                        i += 1
                        if cmd in ("Z", "z"):
                            continue
                    u = cmd.upper()
                    rel = cmd.islower()
                    if u in param_counts and i + param_counts[u] <= len(tokens):
                        cnt = param_counts[u]
                        nums = [float(tokens[i + k]) for k in range(cnt)]
                        for k in range(0, cnt, 2):
                            px = nums[k] + (cx_p if rel else 0.0)
                            py = nums[k + 1] + (cy_p if rel else 0.0)
                            pts.append((px, py))
                        cx_p, cy_p = pts[-1]
                        i += cnt
                        if cmd == "M":
                            cmd = "L"
                        elif cmd == "m":
                            cmd = "l"
                    elif u == "H" and i < len(tokens):
                        cx_p = float(tokens[i]) + (cx_p if rel else 0.0)
                        pts.append((cx_p, cy_p))
                        i += 1
                    elif u == "V" and i < len(tokens):
                        cy_p = float(tokens[i]) + (cy_p if rel else 0.0)
                        pts.append((cx_p, cy_p))
                        i += 1
                    else:
                        i += 1
                if pts:
                    bbox = _apply_mat(cur_m, pts)
            elif lname == "text":
                fsize = float(node.get("font-size", "7"))
                spans = [c for c in node if _local(c.tag) == "tspan"]
                if spans:
                    s0 = spans[0]
                    xs = [float(v) for v in s0.get("x", "0").split()] or [0.0]
                    ys = [float(v) for v in s0.get("y", "0").split()] or [0.0]
                    tlen = float(s0.get("textLength", "0") or 0.0)
                    if tlen <= 0:
                        txt = "".join(node.itertext())
                        tlen = max(fsize * 0.52 * len(txt), max(xs) - min(xs) + fsize * 0.6)
                    tx0, ty0 = min(xs), min(ys) - fsize * 0.85
                    bbox = _apply_mat(cur_m, [(tx0, ty0), (tx0 + tlen, ty0),
                                              (tx0, ty0 + fsize * 1.1), (tx0 + tlen, ty0 + fsize * 1.1)])
                else:
                    bbox = _apply_mat(cur_m, [(0, -fsize), (fsize * 3, 0)])
            if bbox is not None:
                bounds_by_key[key] = bbox
            if lname == "text":
                return
        for child in node:
            walk(child, cur_m, in_defs)

    walk(root, (1.0, 0.0, 0.0, 1.0, 0.0, 0.0), False)
    return bounds_by_key


def editable_svg_and_parts(pdf_path: Path, scene: dict):
    """Export editable <text> fig.svg, 600-DPI fig.png, and component SVGs in parts/."""
    import pymupdf

    svg_ns = "http://www.w3.org/2000/svg"
    ET.register_namespace("", svg_ns)
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")

    with pymupdf.open(pdf_path) as doc:
        assert len(doc) == 1
        page = doc[0]
        page_w, page_h = float(page.rect.width), float(page.rect.height)
        root = ET.fromstring(page.get_svg_image(text_as_path=False))

        # Replace rasterized PDF axial shadings with native SVG <linearGradient>
        defs = root.find("{*}defs")
        patches = [node for node in root.iter(f"{{{svg_ns}}}image") if "x" in node.attrib]
        gradients = [i for i in scene["items"] if i.get("end") and i["end"] != i.get("fill")]
        if len(patches) != len(gradients):
            raise RuntimeError(
                f"Shading count mismatch: {len(patches)} SVG image patches vs {len(gradients)} scene gradients"
            )
        for n, (node, item) in enumerate(zip(patches, gradients)):
            gid = f"shade{n}"
            x2, y2 = ("1", "0") if item.get("horizontal") else ("0", "1")
            grad = ET.SubElement(defs, f"{{{svg_ns}}}linearGradient", id=gid, x2=x2, y2=y2)
            for offset, key in enumerate(("fill", "end")):
                ET.SubElement(grad, f"{{{svg_ns}}}stop", offset=str(offset),
                              attrib={"stop-color": "#" + item[key]})
            node.tag = f"{{{svg_ns}}}rect"
            node.attrib.pop("{http://www.w3.org/1999/xlink}href", None)
            node.set("fill", f"url(#{gid})")

        # Reconstruct word spaces & portable font-family stacks on editable <text>
        fonts = {}
        for name, suffix in (("helv", ""), ("hebo", "-Bold")):
            f_path = Path(f"/usr/share/fonts/truetype/dejavu/DejaVuSans{suffix}.ttf")
            if f_path.is_file():
                fonts[name] = pymupdf.Font(fontfile=str(f_path))

        for text in root.findall(".//{*}text"):
            family = text.get("font-family", "")
            if family == "TeXGyreHeros":
                text.set("font-family",
                         "Arial,TeX Gyre Heros,Helvetica,Liberation Sans,DejaVu Sans,sans-serif")
                font = "hebo" if text.get("font-weight") == "bold" else "helv"
                size = float(text.get("font-size"))
                for span in text:
                    x_attr = span.get("x", "")
                    coords = [float(p) for p in x_attr.split()]
                    if not span.text or len(coords) != len(span.text):
                        continue
                    chars = []
                    end = coords[0]
                    for j, (pos, ch) in enumerate(zip(coords, span.text)):
                        glyph = unicodedata.normalize("NFKC", ch)
                        chars.append(glyph)
                        end = pos + pymupdf.get_text_length(glyph, fontname=font, fontsize=size)
                        if j + 1 < len(coords) and coords[j + 1] - end > 0.16 * size and ch != " ":
                            chars.append(" ")
                    span.text = "".join(chars)
                    width = max(end - coords[0], 0.01)
                    length = fonts[font].text_length(span.text, fontsize=size) if font in fonts else width
                    length = max(length, 0.01)
                    text.set("transform", text.get("transform", "") +
                             f" translate({num(coords[0])} 0) scale({num(width / length)} 1)")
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

        # Explicitly set 516pt display dimensions & Vivid asset metadata
        root.set("width", f"{num(page_w)}pt")
        root.set("height", f"{num(page_h)}pt")
        root.set("viewBox", f"0 0 {num(page_w)} {num(page_h)}")
        root.set("data-vivid-asset", "architecture.framed-platform")

        bounds_by_key = _measure_svg_elements(root)
        svg_str = ET.tostring(root, encoding="unicode")
        if "<text " not in svg_str:
            raise RuntimeError("SVG lost editable <text> elements!")

        svg_path = pdf_path.with_suffix(".svg")
        svg_path.write_text('<?xml version="1.0" encoding="utf-8"?>\n' + svg_str,
                            encoding="utf-8")

        # 600-DPI PNG export
        png_path = pdf_path.with_suffix(".png")
        page.get_pixmap(dpi=600).save(str(png_path))

    # Export semantic vector component SVGs into parts/ + parts/index.json
    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    primitives = {"path", "rect", "circle", "ellipse", "line", "polyline",
                  "polygon", "text", "image", "use"}
    text_keys_all = {
        el.get("data-asset-key")
        for el in root.iter()
        if _local(el.tag) == "text" and el.get("data-asset-key")
    }

    parts_index = []
    for spec in COMPONENT_SPECS:
        sx, sy, sw, sh = spec["scene_box"]
        # Convert scene units (0.5 bp) -> PDF/SVG points (1.0 bp)
        bx, by, bw, bh = sx * 0.5, sy * 0.5, sw * 0.5, sh * 0.5
        tol = 3.0
        member_keys = []
        for k, (ex, ey, ew, eh) in bounds_by_key.items():
            ecx, ecy = ex + ew / 2.0, ey + eh / 2.0
            inside_full = (ex >= bx - tol and ey >= by - tol
                           and ex + ew <= bx + bw + tol and ey + eh <= by + bh + tol)
            inside_center = (bx <= ecx <= bx + bw and by <= ecy <= by + bh
                             and ew <= bw * 1.15 and eh <= bh * 1.15)
            if inside_full or inside_center:
                member_keys.append(k)

        keep = set(member_keys)
        clone = deepcopy(root)

        def prune(el: ET.Element, in_defs: bool = False):
            lname = _local(el.tag)
            in_defs = in_defs or lname in {"defs", "clipPath", "marker", "pattern", "symbol", "mask"}
            for child in list(el):
                cl = _local(child.tag)
                ck = child.get("data-asset-key")
                if not in_defs and cl in primitives and (not ck or ck not in keep):
                    el.remove(child)
                else:
                    prune(child, in_defs)

        prune(clone, False)
        pad = 3.0
        exp_box = [round(bx - pad, 2), round(by - pad, 2),
                   round(bw + 2 * pad, 2), round(bh + 2 * pad, 2)]
        clone.set("viewBox", " ".join(num(v) for v in exp_box))
        clone.set("width", f"{num(exp_box[2])}pt")
        clone.set("height", f"{num(exp_box[3])}pt")
        clone.set("data-component-id", spec["id"])

        part_file = f"{spec['id']}.svg"
        ET.ElementTree(clone).write(PARTS_DIR / part_file, encoding="utf-8",
                                    xml_declaration=True)

        # Verify part SVG loads cleanly in PyMuPDF and contains editable <text>
        part_svg_txt = (PARTS_DIR / part_file).read_text(encoding="utf-8")
        with pymupdf.open(PARTS_DIR / part_file) as pdoc:
            assert len(pdoc) == 1
        t_keys = sorted(k for k in keep if k in text_keys_all)
        if not keep or "<text " not in part_svg_txt:
            raise RuntimeError(f"Component part {spec['id']} exported empty or missing <text>!")

        parts_index.append({
            "id": spec["id"],
            "name": spec["name"],
            "role": spec["role"],
            "meaning": spec["meaning"],
            "box": [round(bx / page_w, 6), round(by / page_h, 6),
                    round(bw / page_w, 6), round(bh / page_h, 6)],
            "bounds": [round(bx, 2), round(by, 2), round(bw, 2), round(bh, 2)],
            "export_bounds": exp_box,
            "element_keys": sorted(keep),
            "text_keys": t_keys,
            "visible_element_keys": sorted(keep),
            "file": part_file,
            "empty": False,
        })

    (PARTS_DIR / "index.json").write_text(
        json.dumps(parts_index, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def build():
    required_imgs = [
        "kodim08_src.png",
        "kodim08_det_a0.png",
        "kodim08_det_a0_detail.png",
        "kodim08_perc_a1.png",
        "kodim08_perc_a1_detail.png",
    ]
    missing = [name for name in required_imgs if not (ASSETS_DIR / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing Kodak assets in {ASSETS_DIR}: {missing}")

    scene = make_scene()
    scene_path = HERE / "scene.json"
    tex_path = HERE / "fig.tex"
    pdf_path = HERE / "fig.pdf"

    scene_path.write_text(json.dumps(scene, indent=2, ensure_ascii=False) + "\n",
                          encoding="utf-8")
    tex_path.write_text(tikz_source(scene), encoding="utf-8")

    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    tectonic = str(TECTONIC_BIN if TECTONIC_BIN.is_file() else "tectonic")
    subprocess.run([tectonic, "--only-cached", tex_path.name],
                   cwd=HERE, check=True, env=env)

    # Clean intermediate LaTeX log files if any; keep fig.tex, fig.pdf, scene.json
    if Path(sys.executable).resolve() == PYMUPDF_PYTHON.resolve():
        editable_svg_and_parts(pdf_path, scene)
    else:
        py_bin = str(PYMUPDF_PYTHON if PYMUPDF_PYTHON.is_file() else sys.executable)
        subprocess.run([py_bin, str(Path(__file__).resolve()), "--postprocess"],
                       cwd=HERE, check=True, env=env)

    print(f"Built Candidate B in {HERE}: fig.pdf, fig.svg, fig.png, scene.json, parts/index.json")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--postprocess"]:
        editable_svg_and_parts(HERE / "fig.pdf",
                               json.loads((HERE / "scene.json").read_text(encoding="utf-8")))
    else:
        build()
