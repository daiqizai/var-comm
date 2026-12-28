#!/usr/bin/env python3
"""Candidate A (Path A: Preserved VA-003 Framed-Platform Composition) for Fig. 1.

Standalone scene-to-TikZ/PDF/SVG/PNG compiler writing all outputs exclusively inside A/:
  - A/assets/*.png       (standalone local copy of Kodak source & endpoint crops)
  - A/scene.json         (compatible with scripts/figA0_native.py for PPTX & Draw.io)
  - A/fig.tex            (standalone TikZ source)
  - A/fig.pdf            (1-page vector PDF at exact 516 pt IEEE double-column width)
  - A/fig.svg            (editable <text> SVG with native linear gradients & semantic metadata)
  - A/fig.png            (600-DPI publication preview PNG)
  - A/parts/index.json   (Vivid semantic component index + 23 object-pruned editable part SVGs)
"""
from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import unicodedata
import xml.etree.ElementTree as ET


os.environ["CUDA_VISIBLE_DEVICES"] = ""

HERE = Path(__file__).resolve().parent
SOURCE_ASSETS = (HERE / "../../assets").resolve()
LOCAL_ASSETS = HERE / "assets"
PARTS_DIR = HERE / "parts"

TECTONIC_BIN = Path("/root/.liulu-isolated/home/.local/bin/tectonic")
PYMUPDF_PYTHON = Path("/root/.liulu-isolated/cache/uv/archive-v0/n-TekyK3yW_EXu1r/bin/python3")

# 1 scene unit = 0.5 bp -> WIDTH = 1032 => exact 516.0 bp (182 mm IEEE 2-column width)
INSET = 0
WIDTH, HEIGHT = 1032, 584

# Semantic palette harmonized with manuscript Fig. 2-7
INK = "162638"
WIRE = "283E56"
SUB = "52657A"
RULE = "BACAD8"
WHITE = "FFFFFF"

BLUE = "1B5AA3"
TEAL = "117864"
AMBER = "B8500B"
CRIMSON = "B2182B"
CRIMSON_DARK = "8C1D32"
GOLD_DARK = "9C4A08"

# 4-ring conjugate-orthogonal probe colors (r1..r4)
RINGS = ("B2182B", "C97A10", "117864", "1B5AA3")
# Pinned exact complex probes from v31_publication_data.constellation() (sum(z^2) == 0)
PROBES_COMPLEX = (
    complex(0.41463506, 0.0),
    complex(-0.77787481, 0.0),
    complex(1.07703097, 0.32092990),
    complex(-0.25086209, 1.37734100),
)

# Gradient palettes: (top_hex, bottom_hex, stroke_hex) — used ONLY on axis-aligned rects
PAPER = ("FFFFFF", "FFFFFF", "283E56")
PLATFORM_BG = ("F9FBFD", "F2F6FA", "283E56")
HEADER_BLUE = ("EAEFF7", "DAE6F5", "283E56")
HEADER_TEAL = ("E6F3EF", "D4EAE3", "283E56")
HEADER_AMBER = ("F9EFE4", "F3E0CA", "283E56")

ICE = ("FFFFFF", "EEF4FA", "7D95AE")
SKY = ("F5F9FF", "E1EEFC", "4D88C8")
MINT = ("F3FCF9", "DCF3EC", "429B86")
FUSION_TEAL = ("E3F5EE", "C7E9DE", "117864")
HONEY = ("FFFAF3", "FCE5C8", "D4833E")
SLATE = ("F5F8FC", "E4ECF5", "7D95AE")

ROI = (102, 114, 228, 177)


class Drawing:
    """Ordered vector primitives with semantic group names for TikZ, SVG, PPTX & Draw.io."""

    def __init__(self):
        self.items: list[dict] = []
        self.dx = 0.0
        self.dy = 0.0
        self.group = ""

    def origin(self, dx: float = 0.0, dy: float = 0.0):
        self.dx, self.dy = dx + INSET, dy + INSET

    def add(self, kind: str, **attrs):
        if "points" in attrs:
            attrs["points"] = [(x + self.dx, y + self.dy) for x, y in attrs["points"]]
        else:
            attrs["x"] += self.dx
            attrs["y"] += self.dy
        self.items.append(dict(kind=kind, group=self.group, **attrs))

    def box(self, x: float, y: float, w: float, h: float, palette=PAPER, r: float = 4,
            lw: float = 1.3, shadow: bool = False, **kw):
        fill, end, stroke = palette
        self.add("rect", x=x, y=y, w=w, h=h, fill=fill, end=end, stroke=stroke,
                 radius=r, lw=lw, shadow=shadow, **kw)

    def solid(self, x: float, y: float, w: float, h: float, fill: str | None,
              r: float = 0, **kw):
        # Strictly solid (end=None) so PyMuPDF SVG shading count stays exact
        self.add("rect", x=x, y=y, w=w, h=h, fill=fill, radius=r, **kw)

    def circle(self, x: float, y: float, r: float, fill: str | None = WHITE, **kw):
        self.add("ellipse", x=x - r, y=y - r, w=2 * r, h=2 * r, fill=fill, **kw)

    def poly(self, points: list[tuple[float, float]], fill: str | None, stroke: str = WIRE,
             lw: float = 1.3, **kw):
        # Strictly end=None on polygons per editable_svg() requirement
        self.add("poly", points=points, fill=fill, stroke=stroke, lw=lw, **kw)

    def path(self, *points: tuple[float, float], color: str = WIRE, lw: float = 1.6,
             arrow: bool = False, **kw):
        self.add("line", points=list(points), stroke=color, lw=lw, arrow=arrow, **kw)

    def arrow(self, *points: tuple[float, float], **kw):
        self.path(*points, arrow=True, **kw)

    def label(self, x: float, y: float, w: float, text: str, size: float = 13.5, *,
              tex: str | None = None, color: str = INK, bold: bool = False,
              align: str = "center", angle: float = 0):
        h = size * 1.22
        left = x - {"left": 0.0, "center": 0.5, "right": 1.0}[align] * w
        self.add("text", x=left, y=y - h / 2, w=w, h=h, text=text, tex=tex,
                 size=size, color=color, bold=bold, align=align, angle=angle)

    def photo(self, x: float, y: float, w: float, filename: str, edge: str):
        h = w * 260.0 / 325.0
        self.solid(x - 2.0, y - 2.0, w + 4.0, h + 4.0, WHITE, r=2.5, stroke=edge, lw=1.3)
        self.add("image", file=filename, x=x, y=y, w=w, h=h)
        return h

    def op(self, x: float, y: float, symbol: str = "+", r: float = 10.0, stroke: str = WIRE):
        self.circle(x, y, r, fill=WHITE, stroke=stroke, lw=1.5)
        a = r * (0.52 if symbol == "+" else 0.38)
        if symbol == "+":
            self.path((x - a, y), (x + a, y), color=stroke, lw=1.7)
            self.path((x, y - a), (x, y + a), color=stroke, lw=1.7)
        else:
            for s in (1, -1):
                self.path((x - a, y + s * a), (x + a, y - s * a), color=stroke, lw=1.7)

    def lock(self, x: float, y: float, scale: float = 0.75, color: str = WIRE):
        s = scale
        arc = [(x - 5 * s * math.cos(i * math.pi / 14), y - s * (3.8 + 5 * math.sin(i * math.pi / 14)))
               for i in range(15)]
        self.path((x - 5 * s, y), *arc, (x + 5 * s, y), color=color, lw=1.8 * s)
        self.solid(x - 7.5 * s, y - 1.5 * s, 15 * s, 11 * s, color, r=2 * s)
        self.circle(x, y + 3.2 * s, 1.6 * s, fill=WHITE)
        self.path((x, y + 3.2 * s), (x, y + 6.2 * s), color=WHITE, lw=1.6 * s)


def badge(d: Drawing, x: float, y: float, n: int, color: str, r: float = 8.2):
    d.circle(x, y, r, fill=color)
    d.label(x, y, r * 1.8, str(n), size=11.8, color=WHITE, bold=True)


def trapezoid(d: Drawing, x: float, cy: float, w: float, full_h: float, narrow_h: float,
              fill: str, stroke: str, expand: bool = False, lw: float = 1.35):
    h_left, h_right = (narrow_h, full_h) if expand else (full_h, narrow_h)
    d.poly([
        (x, cy - h_left / 2),
        (x + w, cy - h_right / 2),
        (x + w, cy + h_right / 2),
        (x, cy + h_left / 2),
    ], fill=fill, stroke=stroke, lw=lw)


def build_title_and_outer_frame(d: Drawing):
    d.group = "Outer VA-003 frame and system title"
    d.solid(0, 0, WIDTH, HEIGHT, WHITE)
    d.solid(5, 5, WIDTH - 10, HEIGHT - 10, WHITE, r=4, stroke=WIRE, lw=1.7)
    d.path((18, 22), (108, 22), color=RULE, lw=1.3)
    d.path((WIDTH - 108, 22), (WIDTH - 18, 22), color=RULE, lw=1.3)
    d.label(
        WIDTH / 2, 22, 810,
        "Dual-Domain 0 dB-PAPR Pilot Protocol & Continuous Distortion-Perception JSCC",
        size=18.2,
        tex=r"Dual-Domain 0\,dB-PAPR Pilot Protocol \& Continuous Distortion--Perception JSCC",
        color=INK, bold=True,
    )
    # Left & Right VA-003 column headers (well below protected title band y <= 44)
    d.label(103, 57, 174, "TX Source & Config", size=15.0,
            tex=r"TX Source \& Config", color=INK, bold=True)
    d.label(927, 57, 180, "RX Outputs", size=15.0, color=INK, bold=True)


def build_left_inputs(d: Drawing):
    # ---------------- Card 1: input-0 (Source & SwinJSCC Encoder) ----------------
    d.group = "input-0: Source & JSCC Encoder card"
    d.solid(14, 72, 178, 248, WHITE, r=4, stroke=WIRE, lw=1.55)
    d.label(103, 87, 166, "Source & JSCC Encoder", size=13.5,
            tex=r"Source \& JSCC Encoder", color=INK, bold=True)

    d.group = "input-object-0: RGB source, frozen encoder & 3D rate mask"
    d.solid(22, 101, 162, 211, "F8FAFC", r=3, stroke="96B3CC", lw=1.1)

    # Embedded Kodak source RGB x + SwinJSCC Encoder E_phi trapezoid
    d.photo(28, 110, 56, "kodim08_src.png", "4D88C8")
    d.label(56, 167, 60, "RGB x", size=12.4, tex=r"RGB $\mathbf{x}$", color=INK, bold=True)
    d.arrow((87, 132), (101, 132), color=WIRE, lw=1.5)

    trapezoid(d, 102, 132, 74, 52, 36, fill="E6EEF7", stroke="5B7898", expand=False, lw=1.35)
    d.label(138, 124, 68, "SwinJSCC", size=11.6, color=WIRE, bold=True)
    d.label(138, 141, 68, "E_{φ}", size=13.2, tex=r"$E_\phi$", color=INK, bold=True)
    d.label(139, 167, 74, "Frozen TX", size=11.4, color=SUB)

    # Downward flow from E_phi into 3D layered tensor & nested rate mask
    d.arrow((139, 175), (139, 189), color=BLUE, lw=1.4)

    d.label(103, 198, 154, "k ∈ {32,64,96} active", size=12.2,
            tex=r"$k\in\{32,64,96\}$ active", color=BLUE, bold=True)

    # 3D isometric layered feature tensor slices (left: 2 muted unsent + 3 active blue slices)
    slice_specs = [
        (29, 212, "E4EBF2", "AEBCCB"),
        (34, 215, "DCE5EE", "9EB0C2"),
        (40, 219, "6BAED6", "2B6CB0"),
        (45, 222, "2B7BBA", "1B5AA3"),
        (50, 225, "0D4A8A", "093563"),
    ]
    for sx, sy, sfill, sstroke in slice_specs:
        d.solid(sx, sy, 23, 27, sfill, r=1.5, stroke=sstroke, lw=0.85)
    # Subtle grid lines on front active tensor slice
    d.path((57.6, 225), (57.6, 252), color="5C97CC", lw=0.65)
    d.path((65.3, 225), (65.3, 252), color="5C97CC", lw=0.65)
    d.path((50, 234), (73, 234), color="5C97CC", lw=0.65)
    d.path((50, 243), (73, 243), color="5C97CC", lw=0.65)

    d.arrow((76, 236), (87, 236), color=BLUE, lw=1.25)

    # 10-bar nested channel selection spectrum (4 active blue vs 6 muted gray 320-k)
    bar_fills = ("0D4A8A", "1B5AA3", "3B82C4", "6BAED6",
                 "E3EAF1", "E3EAF1", "E3EAF1", "E3EAF1", "E3EAF1", "E3EAF1")
    for j, bfill in enumerate(bar_fills):
        bx = 89 + j * 8.7
        bstroke = "1B5AA3" if j < 4 else "AEBCCB"
        d.solid(bx, 215, 6.4, 37, bfill, r=1.0, stroke=bstroke, lw=0.75)

    d.label(103, 266, 154, "320 − k unsent (masked)", size=11.6,
            tex=r"$320{-}k$ unsent (masked)", color=SUB)

    d.solid(28, 279, 150, 25, "EEF5FD", r=3, stroke="8AB4DF", lw=1.0)
    d.label(103, 291.5, 142, "B = 16 subbands · N_{d} = 252", size=11.2,
            tex=r"$B{=}16$ subbands $\cdot$ $N_d{=}252$", color=BLUE, bold=True)

    # ---------------- Card 2: input-1 (Nominal SNR & Unitary QPSK Scrambler) ----------------
    d.group = "input-1: Open-Loop & Scrambler card"
    d.solid(14, 336, 178, 228, WHITE, r=4, stroke=WIRE, lw=1.55)
    d.label(103, 351, 166, "Open-Loop & Scrambler", size=13.5,
            tex=r"Open-Loop \& Scrambler", color=INK, bold=True)

    d.group = "input-object-1: Nominal SNR & QPSK polar scrambler"
    d.solid(22, 365, 162, 191, "F8FAFC", r=3, stroke="96B3CC", lw=1.1)

    # Nominal / stale gamma_nom (0 instantaneous channel feedback)
    d.box(28, 372, 150, 46, ICE, r=4, lw=1.1)
    d.label(103, 385, 144, "Nominal / stale γ_{nom}", size=12.4,
            tex=r"Nominal / stale $\gamma_{\mathrm{nom}}$", color=INK, bold=True)
    d.label(103, 404, 144, "0 feedback · 10-bit AGC", size=11.4,
            tex=r"0 feedback $\cdot$ 10-bit AGC", color=SUB)

    # Unitary QPSK payload scrambler polar ring
    cx, cy, qr = 55.0, 474.0, 19.0
    d.circle(cx, cy, 24.5, fill=WHITE, stroke="B8CCE0", lw=0.9)
    d.path((cx - 22, cy), (cx + 22, cy), color=RULE, lw=0.85)
    d.path((cx, cy - 22), (cx, cy + 22), color=RULE, lw=0.85)
    d.circle(cx, cy, qr, fill=None, stroke=BLUE, lw=1.3)
    # Orthogonal swap chords illustrating unitary sign flip & I/Q swap
    d.path((cx + qr * 0.85, cy - 3), (cx + 3, cy - qr * 0.85), color="6B9FD4", lw=0.95, dash=True)
    d.path((cx - qr * 0.85, cy + 3), (cx - 3, cy + qr * 0.85), color="6B9FD4", lw=0.95, dash=True)
    for k in range(4):
        ang = k * math.pi / 2.0
        px = cx + qr * math.cos(ang)
        py = cy - qr * math.sin(ang)
        d.circle(px, py, 3.4, fill=BLUE, stroke=WHITE, lw=0.75)

    d.label(86, 441, 90, "Unitary QPSK", size=12.4, color=BLUE, bold=True, align="left")
    d.label(86, 461, 92, "s_{bd} ∈ {±1, ±j}", size=12.0,
            tex=r"$s_{bd}\in\{\pm 1,\pm j\}$", color=INK, align="left")
    d.label(86, 481, 90, "Sign & I/Q swap", size=11.4,
            tex=r"Sign \& I/Q swap", color=SUB, align="left")
    d.label(86, 500, 90, "Bit-exact inv.", size=11.6, color=TEAL, bold=True, align="left")

    d.solid(28, 523, 150, 25, "EEF5FD", r=3, stroke="8AB4DF", lw=1.0)
    d.label(103, 535.5, 142, "Suppresses noncircularity", size=11.1, color=BLUE, bold=True)


def build_platform_shell(d: Drawing):
    d.group = "platform: Framed Dual-Domain Transceiver Platform"
    d.box(210, 48, 608, 516, PLATFORM_BG, r=7, lw=2.0)
    # VA-003 signature bottom module role subtitles + overarching bottom platform title
    d.label(312, 519, 184, "Pilot & RF Frontend", size=13.6,
            tex=r"Pilot \& RF Frontend", color=BLUE, bold=True)
    d.label(519, 519, 194, "WL-DA Equalizer Engine", size=13.6, color=TEAL, bold=True)
    d.label(721, 519, 174, "Latent & LoRA Decoder", size=13.6,
            tex=r"Latent \& LoRA Decoder", color=AMBER, bold=True)
    d.label(514, 546, 584, "Dual-Domain Protocol & Analytical-Neural Receiver",
            size=16.6, tex=r"Dual-Domain Protocol \& Analytical-Neural Receiver",
            color=INK, bold=True)


def build_module_1_pilot_and_rf(d: Drawing):
    # Module 1 container: x=218..406 (w=188), y=58..502 (h=444)
    d.group = "module-0: 2D Chu-CO-4Ring Dual-Domain Pilot Bank"
    d.solid(218, 58, 188, 444, WHITE, r=5, stroke="4D88C8", lw=1.55)
    # VA-003 signature framed top header bar
    d.box(226, 66, 172, 28, HEADER_BLUE, r=2, lw=1.2)
    badge(d, 238, 80, 1, BLUE, r=8.2)
    d.label(322, 80, 140, "2D Chu-CO-4Ring", size=13.6, color=INK, bold=True)

    # ---- Sub-block 1A: 4-Ring Polar Constellation & Outer-Product Law ----
    d.group = "module-0-graph: 4-Ring Polar Constellation"
    d.solid(226, 101, 172, 102, "F5F9FF", r=3, stroke="96B8DC", lw=1.05)
    pcx, pcy, pscale = 263.5, 152.0, 22.3
    d.circle(pcx, pcy, 34.2, fill=WHITE, stroke="D0E0F0", lw=0.85)
    d.path((pcx - 32.5, pcy), (pcx + 32.5, pcy), color="C2D1E0", lw=0.8)
    d.path((pcx, pcy - 32.5), (pcx, pcy + 32.5), color="C2D1E0", lw=0.8)
    for z, rcol in zip(PROBES_COMPLEX, RINGS):
        rad = abs(z) * pscale
        d.circle(pcx, pcy, rad, fill=None, stroke=rcol, lw=0.9)
    for z, rcol in zip(PROBES_COMPLEX, RINGS):
        px = pcx + z.real * pscale
        py = pcy - z.imag * pscale
        d.path((pcx, pcy), (px, py), color=rcol, lw=1.25)
        d.circle(px, py, 3.1, fill=rcol, stroke=WHITE, lw=0.7)

    d.label(303, 114, 88, "4-Ring Probes", size=12.0, color=BLUE, bold=True, align="left")
    d.label(303, 133, 88, "P = c v^{T}", size=13.4, tex=r"$P = c v^\mathsf{T}$",
            color=INK, bold=True, align="left")
    d.label(303, 152, 90, "r = [.415, .778,", size=11.1,
            tex=r"$r{=}[.415,\,.778,$", color=INK, align="left")
    d.label(303, 169, 90, "1.124, 1.400]", size=11.1,
            tex=r"$1.124,\,1.400]$", color=INK, align="left")
    d.label(303, 187, 90, "0 learned pilots", size=10.9, color=SUB, bold=True, align="left")

    # ---- Sub-block 1B: Freq -> 16-pt IFFT -> Time 0 dB Flat Pilot Column Envelope ----
    d.group = "module-0-artifact: Freq/Time 16-pt IFFT 0 dB PAPR Envelope"
    d.box(226, 210, 172, 134, SKY, r=3, lw=1.1)
    d.label(312, 223, 162, "Freq / Time: 0 dB Pilot PAPR", size=11.8,
            tex=r"Freq / Time: 0\,dB Pilot PAPR", color=BLUE, bold=True)
    d.label(263, 241, 62, "Freq (B=16)", size=11.0, tex=r"Freq ($B{=}16$)", color=INK, bold=True)
    d.label(361, 241, 62, "Time (SC)", size=11.0, color=INK, bold=True)

    # White mini plot canvases for Freq and Time constant-amplitude pilot envelopes
    d.solid(233, 250, 60, 45, WHITE, r=2, stroke="B8D0E8", lw=0.8)
    d.solid(331, 250, 60, 45, WHITE, r=2, stroke="B8D0E8", lw=0.8)

    # Contrasting high-PAPR spike (strictly inside white canvas y>=252.5) vs flat 0 dB ceiling
    spike_pts = [(334 + k * 3.8, 260.5 - (7.2 if k == 7 else 2.8 if k in (6, 8) else 0.0))
                 for k in range(15)]
    d.path(*spike_pts, color="D699A5", lw=0.95, dash=True)
    d.path((236, 260.5), (290, 260.5), color=BLUE, lw=1.2)
    d.path((334, 260.5), (388, 260.5), color=BLUE, lw=1.2)

    # 4 rings x 8 representative subband/time columns (uniform flat envelope across columns)
    for gx in (238.0, 336.0):
        for row_idx, (z, rcol) in enumerate(zip(PROBES_COMPLEX, RINGS)):
            gy = 266.0 + row_idx * 7.3
            dr = 1.1 + 0.90 * abs(z)
            for col_idx in range(8):
                d.circle(gx + col_idx * 6.9, gy, dr, fill=rcol)

    d.label(312, 263, 34, "16-pt", size=10.4, color=BLUE, bold=True)
    d.arrow((296, 274), (328, 274), color=BLUE, lw=1.45)
    d.label(312, 286, 34, "IFFT", size=10.4, color=BLUE, bold=True)

    d.label(312, 309, 162, "c_{b} = exp(−jπb^{2}/16) · R = 4", size=11.2,
            tex=r"$c_b{=}\exp(-j\pi b^2/16)\;\cdot\;R{=}4$", color=INK)
    d.label(312, 329, 162, "u_{4} = 1.96 ≤ 2,  G_{12} = 0,  κ = 1", size=11.5,
            tex=r"$u_4{=}1.96{\le}2,\; G_{12}{=}0,\; \kappa{=}1$", color=BLUE, bold=True)

    # ---- Sub-block 1C: Physical RF Link & 5 Alternative Impairment Capsules ----
    d.group = "module-0-rf: Physical RF Link & Impairment Families"
    d.arrow((312, 344), (312, 355), color=CRIMSON, lw=1.5)
    d.solid(226, 355, 172, 139, "FDF2F4", r=4, stroke="D699A5", lw=1.15)
    d.label(233, 369, 62, "RF Link", size=12.6, color=CRIMSON_DARK, bold=True, align="left")
    rng = random.Random(128)
    wave = [(286 + i * 2.1, 369 + (8.0 if i == 15 else -7.5 if i == 31 else rng.gauss(0, 2.5)))
            for i in range(50)]
    d.path(*wave, color=CRIMSON, lw=1.35)

    capsules = [
        (232, 383, 88, 25, "AWGN (10 dB)"),
        (324, 383, 68, 25, "Rapp PA"),
        (232, 413, 78, 25, "Impulsive"),
        (314, 413, 78, 25, "I/Q Skew"),
        (232, 443, 160, 25, "Stale Fading (Multipath)"),
    ]
    for cx, cy, cw, ch, ctext in capsules:
        d.solid(cx, cy, cw, ch, WHITE, r=4, stroke="D699A5", lw=1.0)
        d.label(cx + cw / 2, cy + ch / 2, cw - 6, ctext, size=11.3,
                color=CRIMSON_DARK, bold=True)
    d.label(312, 481, 162, "5 alternative SC / OFDM families", size=10.8, color="7A283B")


def build_module_2_wlda_equalizer(d: Drawing):
    # Module 2 container: x=420..618 (w=198), y=58..502 (h=444)
    d.group = "module-1: Direct-Anchored Gated WL-DA Equalizer"
    d.solid(420, 58, 198, 444, WHITE, r=5, stroke="429B86", lw=1.55)
    # VA-003 signature framed top header bar
    d.box(428, 66, 182, 28, HEADER_TEAL, r=2, lw=1.2)
    badge(d, 439, 80, 2, TEAL, r=8.2)
    d.label(529, 80, 152, "Gated WL-DA Equalizer", size=13.2, color=INK, bold=True)

    # ---- VA-003 Signature 3 Parallel Estimators -> Vertical Direct Anchor Fusion Bar ----
    d.group = "engine-0: Subband LMMSE Estimator"
    d.box(426, 102, 142, 58, SKY, r=3, lw=1.3)
    d.label(497, 120, 132, "Subband LMMSE", size=12.6, color=BLUE, bold=True)
    d.label(497, 142, 134, "(1 − g_{WL}) smoothing", size=11.3,
            tex=r"$(1\!-\!g_{\mathrm{WL}})$ smoothing", color=INK)

    d.group = "engine-1: WL Conjugate Mirror Estimator"
    d.box(426, 169, 142, 58, HONEY, r=3, lw=1.3)
    d.label(497, 187, 134, "WL Conjugate Mirror", size=11.9, color=AMBER, bold=True)
    d.label(497, 209, 136, "g_{WL}(S_{WL} − S_{LMMSE})", size=10.6,
            tex=r"$g_{\mathrm{WL}}(S_{\mathrm{WL}}\!-\!S_{\mathrm{LMMSE}})$", color=INK)

    d.group = "engine-2: Circularity & Pilot-Fit Gate"
    d.box(426, 236, 142, 58, MINT, r=3, lw=1.3)
    d.label(497, 254, 132, "Circularity Gate (R−2)", size=12.0,
            tex=r"Circularity Gate ($R\!-\!2$)", color=TEAL, bold=True)
    d.label(497, 276, 134, "[0.0248, 0.0497]", size=11.2,
            tex=r"$[0.0248,\,0.0497]$", color=INK)

    d.group = "fusion: Direct Anchor Vertical Fusion Bar"
    for ey in (131, 198, 265):
        d.arrow((568, ey), (577, ey), color=WIRE, lw=1.5)
    d.box(577, 102, 34, 192, FUSION_TEAL, r=3, lw=1.5)
    d.label(594, 198, 178, "Direct Anchor S_{anchor}", size=12.8,
            tex=r"Direct Anchor $S_{\mathrm{anchor}}$", color=TEAL, bold=True, angle=-90)

    # ---- Sub-block 2B: I/Q Conjugate Ghost x* Cancellation Vector Icon ----
    d.group = "module-1-iq: I/Q Conjugate Ghost Cancellation"
    d.arrow((593, 294), (593, 304), color=TEAL, lw=1.5)
    d.solid(428, 304, 182, 76, "F4FBF8", r=3, stroke="8AC4B5", lw=1.05)

    # Complex-plane vector cancellation icon (top-left)
    d.solid(434, 309, 50, 44, WHITE, r=2, stroke="C5DFD8", lw=0.85)
    ox, oy = 442.0, 331.0
    d.path((437, oy), (480, oy), color="B0C5BF", lw=0.8)
    d.path((ox, 312), (ox, 350), color="B0C5BF", lw=0.8)
    # Desired signal mu * x (solid teal arrow)
    d.arrow((ox, oy), (476, 314), color=TEAL, lw=1.55)
    # Conjugate mirror ghost nu * x* (dashed crimson arrow across I-axis + cancellation X)
    d.arrow((ox, oy), (474, 348), color=CRIMSON, lw=1.3, dash=True)
    cx_x, cy_x = 463.0, 342.0
    d.path((cx_x - 3.2, cy_x - 3.2), (cx_x + 3.2, cy_x + 3.2), color=CRIMSON, lw=1.45)
    d.path((cx_x - 3.2, cy_x + 3.2), (cx_x + 3.2, cy_x - 3.2), color=CRIMSON, lw=1.45)

    d.label(491, 320, 112, "I/Q Ghost x^{*} Cancel", size=11.8,
            tex=r"I/Q Ghost $x^*$ Cancel", color=TEAL, bold=True, align="left")
    d.label(491, 341, 112, "y = μx + νx^{*} mirror", size=11.4,
            tex=r"$y = \mu x + \nu x^*$ mirror", color=CRIMSON_DARK, align="left")
    # Full-width centered Direct Anchor sum equation across bottom of Sub-block 2B
    d.label(519, 366, 174, "S_{anchor} = S_{LMMSE} + ΔS_{WL}", size=11.5,
            tex=r"$S_{\mathrm{anchor}} = S_{\mathrm{LMMSE}} + \Delta S_{\mathrm{WL}}$",
            color=INK, bold=True)

    # ---- Sub-block 2C: Bottom 64-Probe Operator Transformer (VA-003 postprocess) ----
    d.group = "postprocess: 64-Probe Operator Transformer"
    d.arrow((519, 380), (519, 392), color=TEAL, lw=1.55)
    d.box(428, 392, 182, 102, MINT, r=4, lw=1.4)

    # Mini 3x3 neural probe operator attention grid icon
    grid_cols = ("117864", "429B86", "8FD3C1", "429B86", "117864", "429B86", "8FD3C1", "429B86", "117864")
    for idx, gcol in enumerate(grid_cols):
        gr, gc = divmod(idx, 3)
        d.solid(435 + gc * 6.5, 399 + gr * 6.5, 5.2, 5.2, gcol, r=0.8)

    d.label(459, 409, 144, "64-Probe Operator TF", size=12.4, color=TEAL, bold=True, align="left")
    d.label(519, 434, 172, "2 layers, d = 128 · radial poly", size=11.4,
            tex=r"$2$ layers, $d{=}128$ $\cdot$ radial poly", color=INK)
    d.label(519, 455, 172, "Gated residual + Inv. QPSK", size=11.4, color=SUB)
    d.label(519, 477, 172, "O((BR)^{2} + B N_{d})", size=13.0,
            tex=r"$\mathcal{O}((BR)^2 + B N_d)$", color=TEAL, bold=True)


def build_module_3_refinement_and_lora(d: Drawing):
    # Module 3 container: x=632..810 (w=178), y=58..502 (h=444)
    d.group = "module-2: Single-Pass alpha-Refinement & LoRA Decoder"
    d.solid(632, 58, 178, 444, WHITE, r=5, stroke="D4833E", lw=1.55)
    # VA-003 signature framed top header bar
    d.box(640, 66, 162, 28, HEADER_AMBER, r=2, lw=1.2)
    badge(d, 651, 80, 3, AMBER, r=8.2)
    d.label(731, 80, 134, "Single-Pass α-LoRA", size=13.1,
            tex=r"Single-Pass $\alpha$-LoRA", color=INK, bold=True)

    # ---- Sub-block 3A & 3B: Zero-Filled Latent + Dual-Branch Blend ----
    d.group = "module-2-search: Dual-Branch Latent Refinement & Bypass"
    d.box(640, 102, 162, 46, SLATE, r=4, lw=1.2)
    # Mini zero-filled 320-ch bar icon
    for j in range(4):
        bfill = BLUE if j < 2 else WHITE
        bstroke = BLUE if j < 2 else "96ACC2"
        d.solid(646 + j * 5.2, 111, 3.8, 28, bfill, r=0.8, stroke=bstroke, lw=0.75)
    d.label(671, 116, 124, "Zero-filled z_{0}", size=12.6,
            tex=r"Zero-filled $z_0$", color=INK, bold=True, align="left")
    d.label(671, 135, 124, "320-ch public support", size=11.1, color=SUB, align="left")

    # Split arrows into One-Pass Refinement vs Exact Bypass
    d.arrow((684, 148), (684, 168), color=AMBER, lw=1.5)
    d.arrow((769, 148), (769, 168), color=BLUE, lw=1.5)

    # Left branch: One-pass refinement
    d.box(640, 168, 89, 80, HONEY, r=4, lw=1.3)
    d.label(684.5, 186, 81, "1-Pass Refine", size=11.8, color=AMBER, bold=True)
    d.label(684.5, 208, 82, "α·A(z_{0}+Δz)", size=11.6,
            tex=r"$\alpha\!\cdot\!A(z_0\!+\!\Delta z)$", color=INK)
    d.label(684.5, 230, 81, "Residual Δz", size=11.0,
            tex=r"Residual $\Delta z$", color=GOLD_DARK)

    # Right branch: Exact bypass
    d.box(735, 168, 67, 80, ICE, r=4, lw=1.3)
    d.label(768.5, 186, 60, "Exact", size=11.8, color=BLUE, bold=True)
    d.label(768.5, 205, 60, "Bypass", size=11.8, color=BLUE, bold=True)
    d.label(768.5, 229, 60, "(1−α)z_{0}", size=11.6,
            tex=r"$(1\!-\!\alpha)z_0$", color=INK)

    # Merge into summation operator (+)
    d.arrow((684.5, 248), (684.5, 274), (710.5, 274), color=AMBER, lw=1.5)
    d.arrow((768.5, 248), (768.5, 274), (731.5, 274), color=BLUE, lw=1.5)
    d.op(721, 274, "+", r=10.0, stroke=WIRE)
    d.arrow((721, 284), (721, 302), color=WIRE, lw=1.55)

    # ---- Sub-block 3C: Locked SwinJSCC Decoder D_psi + Rank-24 Hourglass LoRA ----
    d.group = "search-rule: Locked SwinJSCC Decoder & Rank-24 LoRA"
    d.solid(640, 302, 162, 192, "FFFAF3", r=4, stroke="D4833E", lw=1.4)
    d.label(721, 317, 150, "Locked D_{ψ} + Rank-24 LoRA", size=11.6,
            tex=r"Locked $D_\psi$ + Rank-24 LoRA", color=AMBER, bold=True)

    # Left: Locked expanding SwinJSCC Decoder D_psi trapezoid + padlock
    trapezoid(d, 648, 366, 66, 58, 40, fill="E6EEF7", stroke="4A6582", expand=True, lw=1.35)
    d.lock(656, 336, scale=0.70, color=WIRE)
    d.label(683, 358, 58, "SwinJSCC", size=10.8, color=WIRE, bold=True)
    d.label(683, 376, 58, "D_{ψ} (W_{0})", size=11.4,
            tex=r"$D_\psi\;(W_0)$", color=INK, bold=True)

    # Plus connector between frozen W_0 and low-rank hourglass alpha*B*A
    d.op(725, 366, "+", r=6.5, stroke=AMBER)

    # Right: Rank-24 Hourglass Matrices B * A
    d.poly([(741, 339), (787, 339), (771, 362), (757, 362)],
           fill="F7C588", stroke=AMBER, lw=1.2)
    d.solid(757, 362, 14, 8, AMBER, r=1)
    d.poly([(757, 370), (771, 370), (787, 393), (741, 393)],
           fill="F7C588", stroke=AMBER, lw=1.2)
    d.label(764, 349, 36, "A", size=11.0, color=INK, bold=True)
    d.label(764, 383, 36, "B", size=11.0, color=INK, bold=True)
    d.label(764, 406, 58, "rank r = 24", size=10.8, tex=r"rank $r{=}24$",
            color=AMBER, bold=True)

    # Weight adaptation formula & shared checkpoint badge
    d.label(721, 428, 150, "W(α) = W_{0} + αBA", size=13.0,
            tex=r"$W(\alpha) = W_0 + \alpha BA$", color=INK, bold=True)
    d.solid(648, 444, 146, 41, "FDE8CC", r=4, stroke="D4833E", lw=1.05)
    d.label(721, 456.5, 138, "1 Shared Checkpoint", size=11.5, color=GOLD_DARK, bold=True)
    d.label(721, 474, 138, "Continuous α ∈ [0, 1]", size=11.5,
            tex=r"Continuous $\alpha\in[0,1]$", color=INK)


def draw_endpoint_card(d: Drawing, part_group: str, y0: float, title_tex: str, title_plain: str,
                       stem: str, accent: str, pill_fill: str, pill_stroke: str,
                       tag_text: str, psnr_lpips: str):
    d.group = part_group
    x0, cw, ch = 836.0, 160.0, 160.0
    d.solid(x0, y0, cw, ch, WHITE, r=4, stroke=WIRE, lw=1.55)
    d.label(x0 + cw / 2, y0 + 15, cw - 10, title_plain, size=13.0,
            tex=title_tex, color=accent, bold=True)

    # Full reconstructed image + ROI highlight
    px, py, pw = 844.0, y0 + 31.0, 68.0
    d.photo(px, py, pw, f"{stem}.png", accent)
    left, top, right, bottom = ROI
    xl, xr = (px + p * pw / 325.0 for p in (left, right))
    yt, yb = (py + p * pw / 325.0 for p in (top, bottom))
    d.solid(xl, yt, xr - xl, yb - yt, None, stroke=WIRE, lw=2.2)
    d.solid(xl, yt, xr - xl, yb - yt, None, stroke="FFF184", lw=1.3)

    # Matched detail loupe on the right
    dx, dy, dw = 922.0, y0 + 35.0, 66.0
    dh = dw * (bottom - top) / (right - left)  # 33.0
    for ay, by in ((yt, dy), (yb, dy + dh)):
        d.path((xr, ay), (dx, by), color=WHITE, lw=2.6)
        d.path((xr, ay), (dx, by), color=accent, lw=1.3)
    d.add("image", x=dx, y=dy, w=dw, h=dh, file=f"{stem}_detail.png")
    d.solid(dx, dy, dw, dh, None, stroke=accent, lw=1.35)
    d.label(dx + dw / 2, dy + dh + 13, dw + 4, tag_text, size=11.0, color=accent, bold=True)

    # Metrics pill (PSNR / LPIPS-VGG)
    d.solid(843, y0 + 105, 146, 46, pill_fill, r=3, stroke=pill_stroke, lw=1.05)
    psnr_part, lpips_part = psnr_lpips.split(" / ")
    d.label(916, y0 + 119, 140, f"{psnr_part}  /  {lpips_part}", size=12.2,
            color=accent, bold=True)
    d.label(916, y0 + 138, 140, "PSNR  /  LPIPS-VGG", size=11.0, color=SUB)


def build_right_outputs(d: Drawing):
    # Card 1: Distortion endpoint x_hat(0)
    draw_endpoint_card(
        d,
        part_group="output-0: Distortion Endpoint Card",
        y0=72.0,
        title_tex=r"Distortion $\hat{\mathbf{x}}(0)$ ($\alpha{=}0$)",
        title_plain="Distortion x̂(0) (α=0)",
        stem="kodim08_det_a0",
        accent=BLUE,
        pill_fill="EEF5FD",
        pill_stroke="8AB4DF",
        tag_text="Exact bypass",
        psnr_lpips="22.02 dB / 0.3651",
    )

    # Card 2: Perception endpoint x_hat(1)
    draw_endpoint_card(
        d,
        part_group="output-1: Perception Endpoint Card",
        y0=244.0,
        title_tex=r"Perception $\hat{\mathbf{x}}(1)$ ($\alpha{=}1$)",
        title_plain="Perception x̂(1) (α=1)",
        stem="kodim08_perc_a1",
        accent=AMBER,
        pill_fill="FFF6EC",
        pill_stroke="E0A970",
        tag_text="Crisp texture",
        psnr_lpips="21.76 dB / 0.3375",
    )

    # Continuous alpha in [0, 1] slider bridging Card 1 and Card 2
    d.group = "alpha-slider: Continuous Distortion-Perception Control"
    d.path((996, 114), (1006, 114), color=BLUE, lw=1.2, dash=True)
    d.path((996, 362), (1006, 362), color=AMBER, lw=1.2, dash=True)
    d.box(1006, 110, 6, 256, (BLUE, AMBER, "7D95AE"), r=3, lw=0.8)
    d.circle(1009, 238, 9.2, fill=WHITE, stroke=WIRE, lw=1.6)
    d.label(1009, 238, 16, "α", size=12.8, tex=r"$\alpha$", color=INK, bold=True)
    d.label(1009, 95, 18, "0", size=12.6, color=BLUE, bold=True)
    d.label(1009, 381, 18, "1", size=12.6, color=AMBER, bold=True)

    # Card 3: Key Metrics Badge Card (VA-003 output-2)
    d.group = "output-2: Protocol Key Metrics Card"
    d.solid(836, 416, 182, 148, WHITE, r=4, stroke=WIRE, lw=1.55)
    d.label(927, 432, 170, "Key System Metrics", size=13.6, color=INK, bold=True)

    badges = [
        (447, "EEF5FD", "4D88C8", BLUE, "1.56% pilots (0 dB PAPR)",
         r"1.56\% pilots (0\,dB PAPR)"),
        (485, "EDF9F5", "429B86", TEAL, "0.00% clean saturation",
         r"0.00\% clean saturation"),
        (523, "FFF6EC", "D4833E", AMBER, "6.6x faster (N_{d}=1020)",
         r"6.6$\times$ faster ($N_d{=}1020$)"),
    ]
    for by, bfill, bstroke, bcol, bplain, btex in badges:
        d.solid(844, by, 166, 31, bfill, r=4, stroke=bstroke, lw=1.1)
        d.solid(844, by, 5.5, 31, bcol, r=2)
        d.label(930, by + 15.5, 152, bplain, size=11.6, tex=btex, color=bcol, bold=True)


def build_cross_boundary_connections(d: Drawing):
    d.group = "Cross-boundary signal and conditioning arrows"
    # Conditioning link from open-loop gamma_nom card up to SwinJSCC Encoder card
    d.arrow((103, 336), (103, 320), color=SUB, lw=1.45, dash=True)
    # VA-003 signature short horizontal input -> platform arrows
    d.arrow((192, 196), (210, 196), color=WIRE, lw=1.9)
    d.arrow((192, 468), (210, 468), color=WIRE, lw=1.9)
    # Explicit inter-module dataflow arrows inside platform
    d.arrow((406, 280), (420, 280), color=CRIMSON, lw=2.0)
    d.arrow((618, 280), (632, 280), color=TEAL, lw=2.0)
    # VA-003 signature short horizontal platform -> 3 output cards arrows
    d.arrow((818, 152), (836, 152), color=BLUE, lw=1.9)
    d.arrow((818, 324), (836, 324), color=AMBER, lw=1.9)
    d.arrow((818, 490), (836, 490), color=WIRE, lw=1.9)


def make_scene() -> dict:
    d = Drawing()
    d.origin(0, 0)
    build_title_and_outer_frame(d)
    build_platform_shell(d)
    build_left_inputs(d)
    build_module_1_pilot_and_rf(d)
    build_module_2_wlda_equalizer(d)
    build_module_3_refinement_and_lora(d)
    build_right_outputs(d)
    build_cross_boundary_connections(d)
    return dict(width=WIDTH, height=HEIGHT, assets=str(LOCAL_ASSETS), items=d.items)


# Semantic component registry for Vivid parts/index.json & standalone component SVGs
# Coordinates in scene units [x, y, w, h] (converted to PDF pt via * 0.5)
SEMANTIC_PARTS = [
    ("input-0", "Source & JSCC Encoder Card", "object", [14, 72, 178, 248],
     "Encodes RGB source image x via frozen SwinJSCC E_phi with nested k in {32,64,96} rate mask."),
    ("input-object-0", "RGB Source, Frozen Encoder & 3D Rate Mask", "object", [22, 101, 162, 211],
     "Embedded kodim08 RGB source, SwinJSCC E_phi trapezoid, and 3D active/masked channel tensor."),
    ("input-1", "Open-Loop SNR & Unitary QPSK Scrambler Card", "object", [14, 336, 178, 228],
     "Supplies nominal/stale scalar SNR (0 feedback) and unitary QPSK payload scrambling."),
    ("input-object-1", "Nominal SNR & QPSK Scrambler Polar Ring", "object", [22, 365, 162, 191],
     "Nominal scalar SNR badge and unitary QPSK polar constellation ring s_bd in {+-1, +-j}."),
    ("platform", "Dual-Domain Protocol & Analytical-Neural Receiver Platform", "region", [210, 48, 608, 516],
     "Central framed 3-module platform housing pilot/RF protocol, WL-DA equalizer, and alpha-LoRA decoder."),
    ("module-0", "2D Chu-CO-4Ring Dual-Domain Pilot Bank", "region", [218, 58, 188, 444],
     "Module 1: 4-ring polar constellation, 16-pt IFFT 0 dB PAPR pilot envelope, and RF link impairments."),
    ("module-0-graph", "4-Ring Conjugate-Orthogonal Polar Constellation", "object", [226, 101, 172, 102],
     "Exact 4-ring polar constellation r=[0.415,0.778,1.124,1.400] with outer-product P = c v^T."),
    ("module-0-artifact", "Freq/Time 16-pt IFFT 0 dB Pilot Envelope", "object", [226, 210, 172, 134],
     "Dual-domain flat 0 dB pilot column PAPR before and after unitary 16-point IFFT."),
    ("module-0-rf", "Physical RF Link & 5 Impairment Families", "object", [226, 355, 172, 139],
     "RF link waveform and 5 physical test families: AWGN, Rapp PA, Impulsive, I/Q Skew, Stale Fading."),
    ("module-1", "Direct-Anchored Gated WL-DA Equalizer", "region", [420, 58, 198, 444],
     "Module 2: VA-003 parallel estimators feeding Direct Anchor bar, I/Q ghost cancel, and 64-probe TF."),
    ("engine-0", "Subband LMMSE Estimator", "component", [426, 102, 142, 58],
     "Proper-channel subband LMMSE smoothing weighted by (1 - g_WL)."),
    ("engine-1", "WL Conjugate Mirror Estimator", "component", [426, 169, 142, 58],
     "Widely-linear conjugate correction weighted by gate g_WL."),
    ("engine-2", "Circularity & Pilot-Fit Gate", "component", [426, 236, 142, 58],
     "Validation-calibrated gate g_WL in [0.0248, 0.0497] with R-2 noise DOF."),
    ("fusion", "Direct Anchor Vertical Fusion Bar", "component", [577, 102, 34, 192],
     "Fuses parallel LMMSE and gated WL paths into direct anchor S_anchor."),
    ("module-1-iq", "I/Q Conjugate Ghost Cancellation Vector Icon", "object", [428, 304, 182, 76],
     "Complex I/Q vector schematic cancelling conjugate ghost nu * x*."),
    ("postprocess", "64-Probe Operator Transformer", "component", [428, 392, 182, 102],
     "2-layer d=128 64-probe Operator Transformer + inverse QPSK with linear O((BR)^2 + B N_d) scaling."),
    ("module-2", "Single-Pass alpha-Refinement & LoRA Decoder", "region", [632, 58, 178, 444],
     "Module 3: Dual-branch latent blend and locked SwinJSCC D_psi with rank-24 hourglass LoRA."),
    ("module-2-search", "Dual-Branch Latent Refinement & Exact Bypass", "object", [640, 102, 162, 184],
     "Zero-filled 320-ch latent z_0 split into 1-pass alpha*A(z_0+dz) refinement and (1-alpha)z_0 bypass."),
    ("search-rule", "Locked SwinJSCC Decoder & Rank-24 Hourglass LoRA", "component", [640, 302, 162, 192],
     "Frozen SwinJSCC D_psi trapezoid plus rank-24 B*A hourglass weights W(alpha) = W_0 + alpha*BA."),
    ("output-0", "Distortion Endpoint Card (alpha = 0)", "object", [836, 72, 160, 160],
     "Exact bypass reconstruction kodim08_det_a0 + detail loupe (22.02 dB / 0.3651 LPIPS-VGG)."),
    ("output-1", "Perception Endpoint Card (alpha = 1)", "object", [836, 244, 160, 160],
     "Perceptual endpoint kodim08_perc_a1 + detail loupe (21.76 dB / 0.3375 LPIPS-VGG)."),
    ("alpha-slider", "Continuous Distortion-Perception alpha Slider", "component", [996, 86, 24, 304],
     "Continuous alpha in [0, 1] control slider bridging distortion and perception endpoints."),
    ("output-2", "Key System Metrics Badge Card", "object", [836, 416, 182, 148],
     "Summary metric badges: 1.56% pilots, 0.00% clean saturation, and 6.6x faster equalizer."),
]


def sync_assets():
    LOCAL_ASSETS.mkdir(parents=True, exist_ok=True)
    required = (
        "kodim08_src.png",
        "kodim08_det_a0.png",
        "kodim08_det_a0_detail.png",
        "kodim08_perc_a1.png",
        "kodim08_perc_a1_detail.png",
    )
    for fname in required:
        dst = LOCAL_ASSETS / fname
        src = SOURCE_ASSETS / fname
        if src.is_file() and (not dst.is_file() or src.stat().st_size != dst.stat().st_size):
            shutil.copy2(src, dst)
        if not dst.is_file():
            raise FileNotFoundError(f"Missing required Kodak asset: {dst}")


def num(x: float) -> str:
    return f"{x:.3f}".rstrip("0").rstrip(".")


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
        raw = item["tex"] or (
            item["text"]
            .replace("&", r"\&")
            .replace("%", r"\%")
            .replace("–", "--")
            .replace("−", "$-$")
            .replace("·", r"$\cdot$")
        )
        size = num(item["size"] / 2)
        align = item["align"]
        anchor = {"center": "center", "left": "west", "right": "east"}[align]
        cx = x + w * {"center": 0.5, "left": 0.0, "right": 1.0}[align]
        weight = r"\bfseries " if item["bold"] else ""
        return (rf"\node[anchor={anchor},rotate={-item['angle']},text=c{item['color']},"
                rf"font={{\fontsize{{{size}bp}}{{{size}bp}}\selectfont{weight}}}] "
                rf"at {point(cx, y + h / 2)} {{{raw}}};")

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
        opts += ["draw=c" + item["stroke"], f"line width={num(item['lw'] / 2)}bp"]
    if item.get("radius"):
        opts.append(f"rounded corners={num(item['radius'] / 2)}bp")
    if item.get("dash"):
        opts.append("dash pattern=on 2.1bp off 1.6bp")
    if item.get("arrow"):
        opts.append("-{Latex[length=3.8bp,width=3.1bp]}")
    if kind == "rect":
        geometry = point(x, y) + " rectangle " + point(x + w, y + h)
    elif kind == "ellipse":
        geometry = point(x + w / 2, y + h / 2) + f" circle[radius={num(w / 4)}bp]"
    else:
        geometry = " -- ".join(point(*p) for p in item["points"])
        if kind == "poly":
            geometry += " -- cycle"
    return rf"\path[{','.join(opts)}] {geometry};"


def tikz_source(scene: dict) -> str:
    colors = {i[key] for i in scene["items"]
              for key in ("fill", "end", "stroke", "color") if i.get(key)}
    lines = [r"""% Auto-generated by figures/fig1_vivid_ab/A/build_candidate.py (Candidate A: Preserved VA-003).
\documentclass[tikz,border=0pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{tgheros}
\usepackage{newtxmath}
\usepackage{graphicx}
\renewcommand{\familydefault}{\sfdefault}
\usetikzlibrary{arrows.meta,shadings}
\tikzset{lift/.style={
  preaction={draw=black!4,fill=black!4,line width=2.2bp,transform canvas={yshift=-.8bp}},
  preaction={draw=black!8,fill=black!8,line width=1.2bp,transform canvas={yshift=-.65bp}}}}
"""]
    lines.extend(rf"\definecolor{{c{color}}}{{HTML}}{{{color}}}" for color in sorted(colors))
    lines.append(r"""
\DeclareSymbolFont{operators}{OT1}{cmr}{m}{n}
\begin{document}
\begin{tikzpicture}[x=.5bp,y=-.5bp,line join=round,line cap=round,
  every node/.style={inner sep=0pt,outer sep=0pt}]
\path[use as bounding box] (0,0) rectangle """ + point(scene["width"], scene["height"]) + ";")
    previous = ""
    for item in scene["items"]:
        if item["group"] != previous:
            previous = item["group"]
            lines.append("\n% " + (previous or "Connections"))
        lines.append(tikz_item(item))
    return "\n".join(lines) + "\n\\end{tikzpicture}\n\\end{document}\n"


def editable_svg(page, scene: dict) -> str:
    """Convert 1-page PDF to editable-<text> SVG with native SVG linearGradients."""
    import pymupdf

    svg_ns = "http://www.w3.org/2000/svg"
    ET.register_namespace("", svg_ns)
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    root = ET.fromstring(page.get_svg_image(text_as_path=False))
    root.set("data-vivid-architecture", "1")
    root.set("data-vivid-asset", "VA-003")
    defs = root.find("{*}defs")
    if defs is None:
        defs = ET.Element(f"{{{svg_ns}}}defs")
        root.insert(0, defs)

    patches = [node for node in root.iter(f"{{{svg_ns}}}image") if "x" in node.attrib]
    gradients = [i for i in scene["items"] if i.get("end") and i["end"] != i["fill"]]
    if len(patches) != len(gradients):
        raise RuntimeError(f"Unexpected SVG shading count: patches={len(patches)} vs gradients={len(gradients)}")
    for n, (node, item) in enumerate(zip(patches, gradients)):
        gid = f"shade{n}"
        x2, y2 = ("1", "0") if item.get("horizontal") else ("0", "1")
        grad = ET.SubElement(defs, "linearGradient", id=gid, x2=x2, y2=y2)
        for offset, key in enumerate(("fill", "end")):
            ET.SubElement(grad, "stop", offset=str(offset), attrib={"stop-color": "#" + item[key]})
        node.tag = "rect"
        node.attrib.pop("{http://www.w3.org/1999/xlink}href", None)
        node.attrib.pop("href", None)
        node.set("fill", f"url(#{gid})")

    fonts = {}
    for name, suffix in (("helv", ""), ("hebo", "-Bold")):
        file = Path(f"/usr/share/fonts/truetype/dejavu/DejaVuSans{suffix}.ttf")
        if file.is_file():
            fonts[name] = pymupdf.Font(fontfile=str(file))
    for text in root.findall(".//{*}text"):
        family = text.get("font-family")
        if family == "TeXGyreHeros":
            text.set("font-family", "TeX Gyre Heros,Helvetica,Arial,Liberation Sans,DejaVu Sans,sans-serif")
            font = "hebo" if text.get("font-weight") == "bold" else "helv"
            size = float(text.get("font-size"))
            for span in text:
                if not span.text or not span.get("x"):
                    continue
                coords = [float(p) for p in span.get("x").split()]
                if len(coords) != len(span.text):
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
                width = max(0.1, end - coords[0])
                length = max(0.1, fonts[font].text_length(span.text, fontsize=size) if font in fonts else width)
                text.set("transform", text.get("transform", "") +
                         f" translate({coords[0]} 0) scale({num(width / length)} 1)")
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

    # Stamp stable data-asset-key on every visible drawable element outside <defs>
    defs_set = set(defs.iter())
    counter = 1
    for elem in root.iter():
        if elem in defs_set:
            continue
        local = elem.tag.split("}")[-1]
        if local in ("path", "rect", "text", "image", "use", "circle", "ellipse", "polygon"):
            elem.set("data-asset-key", f"a{counter:04d}")
            counter += 1

    return ET.tostring(root, encoding="unicode")


_NUM_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_PATH_TOKEN_RE = re.compile(r"[A-Za-z]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _parse_path_bbox(d_str: str, matrix: list[float] | None) -> tuple[float, float, float, float] | None:
    tokens = _PATH_TOKEN_RE.findall(d_str)
    pts: list[tuple[float, float]] = []
    cmd = ""
    cx, cy = 0.0, 0.0
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok.isalpha():
            cmd = tok
            i += 1
            if cmd in ("Z", "z"):
                continue
        if cmd in ("M", "L"):
            cx, cy = float(tokens[i]), float(tokens[i + 1])
            pts.append((cx, cy))
            i += 2
        elif cmd in ("m", "l"):
            cx += float(tokens[i])
            cy += float(tokens[i + 1])
            pts.append((cx, cy))
            i += 2
        elif cmd == "H":
            cx = float(tokens[i])
            pts.append((cx, cy))
            i += 1
        elif cmd == "h":
            cx += float(tokens[i])
            pts.append((cx, cy))
            i += 1
        elif cmd == "V":
            cy = float(tokens[i])
            pts.append((cx, cy))
            i += 1
        elif cmd == "v":
            cy += float(tokens[i])
            pts.append((cx, cy))
            i += 1
        elif cmd == "C":
            for k in range(0, 6, 2):
                pts.append((float(tokens[i + k]), float(tokens[i + k + 1])))
            cx, cy = pts[-1]
            i += 6
        elif cmd == "c":
            p1 = (cx + float(tokens[i]), cy + float(tokens[i + 1]))
            p2 = (cx + float(tokens[i + 2]), cy + float(tokens[i + 3]))
            p3 = (cx + float(tokens[i + 4]), cy + float(tokens[i + 5]))
            pts.extend((p1, p2, p3))
            cx, cy = p3
            i += 6
        else:
            i += 1
    if not pts:
        return None
    if matrix and len(matrix) == 6:
        a, b, c, d, e, f = matrix
        pts = [(a * x + c * y + e, b * x + d * y + f) for x, y in pts]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def _svg_child_bbox(node: ET.Element, clip_boxes: dict[str, tuple[float, float, float, float]]) -> tuple[float, float, float, float] | None:
    local = node.tag.split("}")[-1]
    tf = node.get("transform", "")
    m_match = re.search(r"matrix\(([^)]+)\)", tf)
    mat = [float(v) for v in _NUM_RE.findall(m_match.group(1))] if m_match else None

    if local == "path" and node.get("d"):
        return _parse_path_bbox(node.get("d", ""), mat)

    if local == "text":
        # Apply full 2D affine chain across matrix(...) -> translate(...) -> scale(...)
        a, b, c, d, e, f = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
        for op, arg_s in re.findall(r"(matrix|translate|scale)\(([^)]+)\)", tf):
            vals = [float(v) for v in _NUM_RE.findall(arg_s)]
            if op == "matrix" and len(vals) == 6:
                a2, b2, c2, d2, e2, f2 = vals
            elif op == "translate":
                tx, ty = vals[0], (vals[1] if len(vals) > 1 else 0.0)
                a2, b2, c2, d2, e2, f2 = 1.0, 0.0, 0.0, 1.0, tx, ty
            elif op == "scale":
                sx, sy = vals[0], (vals[1] if len(vals) > 1 else vals[0])
                a2, b2, c2, d2, e2, f2 = sx, 0.0, 0.0, sy, 0.0, 0.0
            else:
                continue
            a, b, c, d, e, f = (
                a * a2 + c * b2,
                b * a2 + d * b2,
                a * c2 + c * d2,
                b * c2 + d * d2,
                a * e2 + c * f2 + e,
                b * e2 + d * f2 + f,
            )
        fs = float(node.get("font-size", "7"))
        spans = list(node)
        x_loc = float((spans[0].get("x", "0").split()[0]) if spans and spans[0].get("x") else "0")
        y_loc = float((spans[0].get("y", "0").split()[0]) if spans and spans[0].get("y") else "0")
        tl = float(spans[0].get("textLength", str(fs * 3))) if spans else fs * 3
        corners = [
            (x_loc, y_loc - fs),
            (x_loc + tl, y_loc - fs),
            (x_loc + tl, y_loc + 0.25 * fs),
            (x_loc, y_loc + 0.25 * fs),
        ]
        tpts = [(a * x + c * y + e, b * x + d * y + f) for x, y in corners]
        return min(p[0] for p in tpts), min(p[1] for p in tpts), max(p[0] for p in tpts), max(p[1] for p in tpts)

    if local == "g":
        cp = node.get("clip-path", "")
        if cp.startswith("url(#") and cp.endswith(")"):
            cid = cp[5:-1]
            if cid in clip_boxes:
                return clip_boxes[cid]
        img = node.find("{*}image")
        if img is not None and mat and len(mat) == 6:
            iw = float(img.get("width", "0"))
            ih = float(img.get("height", "0"))
            a, b, c, d, e, f = mat
            corners = [(0, 0), (iw, 0), (iw, ih), (0, ih)]
            tpts = [(a * x + c * y + e, b * x + d * y + f) for x, y in corners]
            return min(p[0] for p in tpts), min(p[1] for p in tpts), max(p[0] for p in tpts), max(p[1] for p in tpts)
        sub_boxes = [b for ch in node if (b := _svg_child_bbox(ch, clip_boxes)) is not None]
        if sub_boxes:
            return (min(b[0] for b in sub_boxes), min(b[1] for b in sub_boxes),
                    max(b[2] for b in sub_boxes), max(b[3] for b in sub_boxes))
    return None


def export_pruned_parts(full_svg_text: str):
    """Export object-pruned standalone editable component SVGs and parts/index.json."""
    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    svg_ns = "http://www.w3.org/2000/svg"
    ET.register_namespace("", svg_ns)
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")

    base_root = ET.fromstring(full_svg_text)
    defs = base_root.find(f"{{{svg_ns}}}defs")
    clip_boxes: dict[str, tuple[float, float, float, float]] = {}
    if defs is not None:
        for cp in defs.findall(f"{{{svg_ns}}}clipPath"):
            cid = cp.get("id")
            pnode = cp.find(f"{{{svg_ns}}}path")
            if cid and pnode is not None:
                tf = pnode.get("transform", "")
                mm = re.search(r"matrix\(([^)]+)\)", tf)
                mat = [float(v) for v in _NUM_RE.findall(mm.group(1))] if mm else None
                pb = _parse_path_bbox(pnode.get("d", ""), mat)
                if pb:
                    clip_boxes[cid] = pb

    body_nodes = [ch for ch in list(base_root) if ch.tag.split("}")[-1] != "defs"]
    node_bboxes = [(ch, _svg_child_bbox(ch, clip_boxes)) for ch in body_nodes]

    index_records = []
    for pid, pname, prole, sbox, pmeaning in SEMANTIC_PARTS:
        bx, by, bw, bh = [v * 0.5 for v in sbox]
        pad = 2.0
        vbox = [round(bx - pad, 2), round(by - pad, 2), round(bw + 2 * pad, 2), round(bh + 2 * pad, 2)]

        part_root = ET.Element(f"{{{svg_ns}}}svg", attrib={
            "version": "1.1",
            "width": f"{vbox[2]}pt",
            "height": f"{vbox[3]}pt",
            "viewBox": f"{vbox[0]} {vbox[1]} {vbox[2]} {vbox[3]}",
            "data-vivid-architecture": "1",
            "data-vivid-asset": "VA-003",
            "data-component-id": pid,
            "data-component-role": prole,
        })
        part_defs = ET.SubElement(part_root, f"{{{svg_ns}}}defs")
        part_group = ET.SubElement(part_root, f"{{{svg_ns}}}g", attrib={
            "id": pid,
            "data-vivid-part": pid,
            "data-role": prole,
        })

        kept_keys: list[str] = []
        text_count = 0
        used_urls: set[str] = set()

        for ch, cb in node_bboxes:
            if cb is None:
                continue
            x0, y0, x1, y1 = cb
            nw, nh = x1 - x0, y1 - y0
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            # Include only objects belonging to this part (exclude outer containers larger than part)
            if (bx - 2.5 <= cx <= bx + bw + 2.5
                    and by - 2.5 <= cy <= by + bh + 2.5
                    and nw <= bw + 4.0
                    and nh <= bh + 4.0):
                cloned_ch = copy.deepcopy(ch)
                part_group.append(cloned_ch)
                for el in cloned_ch.iter():
                    ak = el.get("data-asset-key")
                    if ak:
                        kept_keys.append(ak)
                    if el.tag.split("}")[-1] == "text":
                        text_count += 1
                    for attr_val in el.attrib.values():
                        for ref_id in re.findall(r"url\(#([^)]+)\)", attr_val):
                            used_urls.add(ref_id)

        # Copy only referenced defs (clipPaths & linearGradients) so part SVGs stay lean & valid
        if defs is not None and used_urls:
            for dch in defs:
                if dch.get("id") in used_urls:
                    part_defs.append(copy.deepcopy(dch))

        part_path = PARTS_DIR / f"{pid}.svg"
        ET.ElementTree(part_root).write(part_path, encoding="utf-8", xml_declaration=True)

        if not kept_keys or text_count == 0:
            raise RuntimeError(f"Exported part {pid} is empty or missing editable text! keys={len(kept_keys)}, texts={text_count}")

        index_records.append({
            "id": pid,
            "name": pname,
            "role": prole,
            "meaning": pmeaning,
            "bounds": [round(bx, 2), round(by, 2), round(bw, 2), round(bh, 2)],
            "export_bounds": vbox,
            "file": f"{pid}.svg",
            "visible_element_keys": kept_keys,
            "editable_text_count": text_count,
            "empty": False,
        })

    (PARTS_DIR / "index.json").write_text(
        json.dumps(index_records, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def export_pdf_to_svg_png_and_parts(pdf_path: Path, scene_path: Path):
    import pymupdf

    scene = json.loads(scene_path.read_text(encoding="utf-8"))
    with pymupdf.open(pdf_path) as doc:
        assert len(doc) == 1, f"Expected 1-page PDF, got {len(doc)}"
        page = doc[0]
        svg_text = editable_svg(page, scene)
        if "<text " not in svg_text:
            raise RuntimeError("SVG lost editable <text> labels!")
        svg_out = pdf_path.with_suffix(".svg")
        svg_out.write_text(svg_text, encoding="utf-8")
        png_out = pdf_path.with_suffix(".png")
        page.get_pixmap(dpi=600).save(str(png_out))
    export_pruned_parts(svg_text)


def build_all():
    sync_assets()
    scene = make_scene()
    scene_file = HERE / "scene.json"
    tex_file = HERE / "fig.tex"
    pdf_file = HERE / "fig.pdf"

    scene_file.write_text(json.dumps(scene, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tex_file.write_text(tikz_source(scene), encoding="utf-8")

    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    tectonic = str(TECTONIC_BIN) if TECTONIC_BIN.is_file() else "tectonic"
    subprocess.run([tectonic, "--only-cached", tex_file.name], cwd=HERE, check=True, env=env)

    py_bin = str(PYMUPDF_PYTHON) if PYMUPDF_PYTHON.is_file() else sys.executable
    subprocess.run(
        [py_bin, str(Path(__file__).resolve()), "--export-pdf", str(pdf_file), str(scene_file)],
        cwd=HERE,
        check=True,
        env=env,
    )
    print(f"Built Candidate A in {HERE}: fig.pdf, fig.svg, fig.png, scene.json, parts/index.json")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--export-pdf"]:
        export_pdf_to_svg_png_and_parts(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        build_all()
