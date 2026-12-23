"""Figure 1. One drawing for TikZ, PowerPoint and diagrams.net.

Coordinates have a top-left origin. Units (including type and stroke sizes)
are half big points. Only the Kodak crops and their detail views are bitmap assets.
Run this script to refresh all six formats. No model or GPU is needed.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
RESULTS = ROOT / "results/results_trackA_phase3_complete.json"
STEM = "figA0_system_architecture"
WIDTH, HEIGHT = 1320, 856

INK, WIRE, SUB = "152840", "273D54", "425973"
RULE, WHITE = "B5C9D8", "FFFFFF"
BLUE, TEAL, PURPLE, GOLD = "185999", "00766F", "5840A4", "92500C"

# Top, bottom and outline colors
ICE = ("FFFFFF", "EFF7FD", "93B3CB")
SKY = ("F2FAFF", "C4E1FD", "5E99CD")
MINT = ("EEFFFA", "C7EEE5", "4AAB94")
IRIS = ("F9F7FF", "DDD5FB", "9476CC")
HONEY = ("FFFBEB", "FFE2AF", "D89433")
SLATE = ("F3F7FC", "D5E0EE", "7A94B0")
PAPER = ("FFFFFF", "F8FCFF", "AAC0D2")


class Drawing:
    """Ordered vector primitives with component names for the selection pane."""

    def __init__(self):
        self.items = []
        self.group = ""

    def add(self, kind, **attrs):
        self.items.append(dict(kind=kind, group=self.group, **attrs))

    def box(self, x, y, w, h, palette=PAPER, r=8, lw=1.25, shadow=False, **kw):
        fill, end, stroke = palette
        self.add("rect", x=x, y=y, w=w, h=h, fill=fill, end=end, stroke=stroke,
                 radius=r, lw=lw, shadow=shadow, **kw)

    def solid(self, x, y, w, h, fill, r=0, **kw):
        self.add("rect", x=x, y=y, w=w, h=h, fill=fill, radius=r, **kw)

    def circle(self, x, y, r, fill=WHITE, **kw):
        self.add("ellipse", x=x-r, y=y-r, w=2*r, h=2*r, fill=fill, **kw)

    def path(self, *points, color=WIRE, lw=1.8, arrow=False, **kw):
        self.add("line", points=points, stroke=color, lw=lw, arrow=arrow, **kw)

    def arrow(self, *points, **kw):
        self.path(*points, arrow=True, **kw)

    def label(self, x, y, w, text, size=17, *, tex=None, color=INK, bold=False,
              align="center", angle=0):
        # x is the alignment point and y the vertical center before rotation.
        h = size * 1.22
        left = x - {"left": 0, "center": 0.5, "right": 1}[align] * w
        self.add("text", x=left, y=y-h/2, w=w, h=h, text=text, tex=tex,
                 size=size, color=color, bold=bold, align=align, angle=angle)

    def photo(self, x, y, w, filename, edge):
        h = w * 260 / 325
        self.box(x-2.5, y-2.5, w+5, h+5, (WHITE, WHITE, edge), r=3.5, shadow=True)
        self.add("image", file=filename, x=x, y=y, w=w, h=h)

    def op(self, x, y, label="+", r=12):
        self.circle(x, y, r, stroke=WIRE, lw=1.65)
        a = r * (0.53 if label == "+" else 0.39)
        if label == "+":
            self.path((x-a, y), (x+a, y), lw=1.9)
            self.path((x, y-a), (x, y+a), lw=1.9)
        else:
            for s in (1, -1):
                self.path((x-a, y+s*a), (x+a, y-s*a), lw=1.9)

    def lock(self, x, y, scale=1.0):
        s = scale
        self.path((x-5*s, y),
                  *((x-5*s*math.cos(i*math.pi/16), y-s*(4+5*math.sin(i*math.pi/16)))
                    for i in range(17)), (x+5*s, y), lw=2*s)
        self.solid(x-8*s, y-2*s, 16*s, 12*s, WIRE, r=2*s)
        self.circle(x, y+3*s, 1.8*s)
        self.path((x, y+3*s), (x, y+6*s), lw=1.8*s, color=WHITE)


# All three formats use identical, unfiltered pixel windows for the detail views.
ROI = (10, 115, 66, 143)
ENDPOINTS = ("kodim08_det_a0", "kodim08_perc_a1")
AMBER = "AA5606"
RINGS = ("C83A69", "DC8219", "038F80", "215FB4")


def badge(d, x, y, n, color, radius=16):
    d.circle(x, y, radius, color)
    d.label(x, y, radius*1.8, str(n), radius*1.34, color=WHITE, bold=True)


def taper(d, x, y, w, full, narrow, palette, expand=False):
    a, b = (narrow, full) if expand else (full, narrow)
    d.add("poly", points=[(x, y-a/2), (x+w, y-b/2), (x+w, y+b/2), (x, y+a/2)],
          fill=palette[0], end=palette[1], stroke=palette[2], lw=1.45)


def overview(d):
    d.group = "Swin-OMA-Flow and notation"
    d.label(5, 19, 356, "(a)   Swin-OMA-Flow", 25,
            tex=r"(a)\quad Swin-OMA-Flow", bold=True, align="left")
    for x, icon, name, w in [(429, "+", "Add", 42), (508, "×", "Gate", 47)]:
        d.op(x, 19, icon, 10)
        d.label(x+17, 19, w, name, 16, align="left")
    d.lock(596, 18.5, .91)
    d.label(612, 19, 67, "Frozen", 16, align="left")
    d.box(693, 10, 26, 18, HONEY, r=4)
    d.label(727, 19, 78, "Trainable", 16, align="left")
    d.arrow((824, 19), (856, 19), lw=2.6, color=TEAL)
    d.label(863, 19, 179, "Receiver context", 16, color=TEAL, align="left")
    d.path((4, 40), (1034, 40), color=RULE, lw=1)
    cy = 102
    d.group = "Pretrained encoder"
    d.photo(5, 71.2, 77, "kodim08_src.png", "8CA7BF")
    d.label(43.5, 56, 84, "RGB x", 16, tex=r"RGB $\mathbf{x}$", bold=True)
    taper(d, 103, cy, 107, 94, 58, SLATE)
    d.label(156, 91, 105, "SwinJSCC", 17, color=SUB, bold=True)
    d.label(156, 113, 103, "Encoder E_{φ}", 16, tex=r"Encoder $E_\phi$", color=SUB)
    d.label(156, 159, 119, "Pretrained", 15.8, color=SUB)
    d.group = "Nested rate mask"
    d.label(270, 65, 109, "k active", 16.5, tex=r"$k$ active", color=BLUE, bold=True)
    for j in range(10):
        fill = ("1B6FA5", "398DC1", "6AB9D6")[j] if j < 3 else "DFE7F1"
        d.solid(230+j*8.1, 81, 6.3, 42, fill, r=1.2, stroke="5F9DBF" if j < 3 else "B8C8D9", lw=.7)
    d.label(270, 140, 111, "320−k unsent", 15.4, tex=r"$320{-}k$ unsent", color=SUB)
    d.label(270, 161, 125, "k ∈ {32,64,96}", 16, tex=r"$k\in\{32,64,96\}$", color=BLUE)
    d.group = "Blind transmitter"
    d.label(172, 198, 329, "TX sees nominal or stale γ_{nom} only", 16.7,
            tex=r"TX sees nominal or stale $\gamma_{\mathrm{nom}}$ only", color=SUB)

    for n, x, width, title, sub, fill, color in [
        (1, 330, 128, "Four rings", "1.56% pilots", SKY, BLUE),
        (2, 581, 148, "Gated WL-DA", "Stage 1A", MINT, TEAL),
        (3, 752, 151, "α-refinement", "Stage 1B", HONEY, AMBER),
    ]:
        d.group = f"{n} {title}"
        d.box(x, 66, width, 78, fill, shadow=True)
        badge(d, x+width/2, 66, n, color)
        d.label(x+width/2, 100, width-4, title, 19, tex=title.replace("α", r"$\alpha$"), bold=True, color=color)
        d.label(x+width/2, 124, width-5, sub, 17)
    d.group = "RF channel"
    d.label(519, 71, 113, "RF link", 17, bold=True)
    rng = random.Random(128)
    d.path(*[(480+i, cy+(19 if i == 28 else -18 if i == 55 else rng.gauss(0, 6)))
             for i in range(79)], color="A44564", lw=1.65)
    d.label(519, 139, 88, "C1–C5", 16.5, color="963451", bold=True)
    d.label(523, 173, 368, "C1 AWGN  ·  C2 PA  ·  C3 Impulses", 16, color=SUB)
    d.label(523, 198, 380, "C4 I/Q skew  ·  C5 Multipath + stale CQI", 16, color=SUB)
    d.path((342, 160), (342, 211), color=RULE, lw=1.15)
    d.path((704, 160), (704, 211), color=RULE, lw=1.15)

    d.group = "Locked decoder and shared control"
    taper(d, 924, cy+2, 108, 109, 65, SLATE, True)
    d.lock(1013, 65, .81)
    d.label(978, 87, 106, "SwinJSCC", 17, color=SUB, bold=True)
    d.label(978, 107, 106, "Decoder D_{ψ}", 16, tex=r"Decoder $D_\psi$", color=SUB)
    d.box(962, 118, 62, 21, HONEY, r=4, lw=1)
    d.label(993, 128.5, 60, "+ αBA", 16, tex=r"$+\alpha\mathbf B\mathbf A$", color=AMBER)
    d.label(872, 173, 294, "One checkpoint", 18, bold=True, color=GOLD)
    d.label(872, 198, 326, "Refiner and LoRA share α ∈ [0,1]", 16.5,
            tex=r"Refiner and LoRA share $\alpha\in[0,1]$", color=SUB)
    d.group = ""
    for a, b in [(85, 103), (210, 230), (310, 330), (458, 478), (561, 581),
                 (729, 752), (903, 924), (1032, 1053)]:
        d.arrow((a, cy), (b, cy))


def endpoints(d):
    left, top, right, bottom = ROI
    w, y = 120, 33
    z = 144
    for j, (name, title, color) in enumerate(zip(ENDPOINTS, ("Distortion", "Perception"), (BLUE, PURPLE))):
        x = 1056+137*j
        d.group = f"{title} endpoint and matched detail"
        d.label(x+w/2, 14, w+12, f"{title} x̂({j})", 16.8, bold=True, color=color,
                tex=title+rf" $\hat{{\mathbf x}}({j})$")
        d.photo(x, y, w, name+".png", color)
        # Outline on the source image and two straight magnifier leaders.
        xl, xr = (x+p*w/325 for p in (left, right))
        yt, yb = (y+p*w/325 for p in (top, bottom))
        for stroke, lw in [(WIRE, 3.2), ("FFF184", 2)]:
            d.solid(xl, yt, xr-xl, yb-yt, None, stroke=stroke, lw=lw)
        for a, b in ((xl, x), (xr, x+w)):
            d.path((a, yb), (b, z), color=WHITE, lw=3.4)
            d.path((a, yb), (b, z), color=color, lw=1.7)
        h = w*(bottom-top)/(right-left)
        d.add("image", x=x, y=z, w=w, h=h, file=name+"_detail.png")
        d.solid(x, z, w, h, None, stroke=color, lw=1.7)
    d.group = "Continuous distortion-perception control"
    d.box(1106, 219, 157, 6, ("4C92D8", "8962BF", "879AC7"), horizontal=True, r=3, lw=.6)
    d.circle(1184.5, 222, 8.5, WHITE, stroke=WIRE, lw=1.9)
    d.label(1054, 222, 54, "α = 0", 16.3, tex=r"$\alpha=0$", align="left", color=BLUE)
    d.label(1316, 222, 54, "α = 1", 16.3, tex=r"$\alpha=1$", align="right", color=PURPLE)


def headings(d):
    """Large repeated indices connect the small pipeline with the three mechanisms."""
    for j, (x, w, title, color) in enumerate([
        (5, 354, "Multi-amplitude probing", BLUE),
        (384, 457, "Dual-anchor equalization", TEAL),
        (866, 449, "One-pass refinement + α-LoRA", AMBER),
    ], 1):
        d.group = f"{j} {title}"
        d.path((x, 240), (x+w, 240), color=color, lw=3.1)
        badge(d, x+22, 274, j, color, 20.5)
        d.label(x+55, 274, w-55, title, 24, tex=title.replace("α", r"$\alpha$"), bold=True, color=color, align="left")
    d.group = "Panel dividers"
    d.path((372, 258), (372, 849), color="C5D3DE", lw=1.1)
    for a, b in ((257, 308), (380, 617), (746, 849)):
        d.path((854, a), (854, b), color="C5D3DE", lw=1.1)


def constellation(d, cx, cy, bank, ours):
    """Use the learned complex symbols and even-length Chu sequence, on identical axes."""
    scale = 40.5
    if ours:
        radii = bank["radii_per_ring_mean"]
        points = bank["probes_iq_64"]
        colors = RINGS
    else:
        radii = (1.,)
        # Coincident phases can be rendered once, as they represent the same point.
        angles = {-7*math.pi*(j*j % 128)/64 for j in range(64)}
        points = [(math.cos(a), math.sin(a)) for a in sorted(angles)]
        colors = (SUB,)
    d.path((cx-66, cy), (cx+66, cy), color=RULE, lw=1.1)
    d.path((cx, cy-65), (cx, cy+65), color=RULE, lw=1.1)
    for radius, color in zip(radii, colors):
        d.circle(cx, cy, radius*scale, None, stroke=color, lw=1.05)
    for i, (re, im) in enumerate(points):
        d.circle(cx+scale*re, cy-scale*im, 2.95, colors[i % len(colors)], stroke=WHITE, lw=.6)


def pa_response(d, cx, radii, colors):
    """Canonical C2 Rapp AM/AM, p=2, IBO=1 dB, before noise and phase rotation."""
    x0, y0 = cx-73, 593
    saturation = 10**(1/20)

    def xy(r):
        amp = r/(1+(r/saturation)**4)**.25
        return x0+98*r, y0-82*amp

    d.path((x0, y0-105), (x0, y0), (x0+150, y0), color="8599AE", lw=1.4)
    d.path((x0, y0), (x0+98*105/82, y0-105), color="99ABBE", lw=1.35, dash=True)
    d.label(x0+42, y0-89, 79, "AM/AM", 15.5, color=SUB)
    d.path(*[xy(j/60) for j in range(92)], color=WIRE, lw=2.8)
    for radius, color in zip(radii, colors):
        x, y = xy(radius)
        d.path((x, y), (x, y0), color=color, lw=1.65, dash=True)
        d.circle(x, y, 5.3, color, stroke=WHITE, lw=1.1)
        d.label(x+9*(radius-1), y0+14, 31, f"{radius:.2f}" if len(radii) > 1 else "1", 14.2,
                color=color)


def probing(d, bank):
    d.group = "Single-radius Zadoff-Chu"
    d.label(88, 317, 167, "ZC  |p| = 1", 18, tex=r"ZC \ $|p|=1$", bold=True, color=SUB)
    constellation(d, 88, 398, bank, False)
    d.group = "Learned four-ring constellation"
    d.label(270, 317, 175, "Ours (4 radii)", 18, bold=True, color=BLUE)
    constellation(d, 270, 398, bank, True)
    d.group = "Response to constant and varying probe amplitudes"
    d.path((181, 310), (181, 454), color="D1DBE8", lw=1)
    d.label(181, 476, 342, "PA output vs. probe radius", 17.5, bold=True)
    pa_response(d, 88, (1.,), (SUB,))
    pa_response(d, 270, bank["radii_per_ring_mean"], RINGS)
    d.label(88, 635, 176, "Knee unresolved", 17, color=SUB, bold=True)
    d.label(270, 635, 179, "Spans the knee", 17, color=BLUE, bold=True)
    d.group = "16 subbands, 256 slots each"
    d.path((5, 657), (357, 657), color=RULE, lw=1.1)
    d.label(9, 678, 320, "16 × 256 frame  X_{f}", 18.8,
            tex=r"$16\times256$ frame $\mathbf X_f$", bold=True, align="left")
    pilot, data = BLUE, "96CEDE"
    # Four pilots per row, with a break in the 252 payload positions.
    for row in range(16):
        for col in (*range(11), 13, 14, 15):
            d.solid(10+9.2*col, 700+5.45*row, 8.25, 4.68, pilot if col < 4 else data, r=.45)
    for j in range(3):
        d.circle(114.5+j*5.3, 743, 1.48, SUB)
    d.solid(174, 703, 13.5, 13.5, pilot, r=1.6)
    d.label(195, 710, 161, "64 probes", 17, align="left", bold=True, color=BLUE)
    d.label(195, 735, 165, "1.56% of slots", 17, align="left", color=BLUE)
    d.solid(174, 762, 13.5, 13.5, data, r=1.6)
    d.label(195, 769, 165, "4032 payload", 17, align="left")
    d.group = "Optional header in place of protected signaling"
    d.box(6, 802, 351, 46, ICE, r=6)
    d.label(181, 825, 347, "Optional 10-bit AGC  ·  BCH [32,10,12]", 16.5, color=SUB)



def gate_icon(d, x, y, active):
    # Schematic of proper vs. improper quadratures. The actual gate uses
    # smoothed payload moments, never the channel family at test time.
    d.path((x-16, y), (x+16, y), color="9BB2C1", lw=1)
    d.path((x, y-16), (x, y+16), color="9BB2C1", lw=1)
    if active:
        d.path(*[(x+12*math.cos(t)+4*math.sin(t), y-11*math.cos(t)+4*math.sin(t))
                 for t in (i*math.pi/20 for i in range(41))], color=TEAL, lw=2.35)
    else:
        d.circle(x, y, 12, None, stroke=SUB, lw=2)


def frontend(d, gate_activity):
    d.group = "Stage 1A input and LMMSE skip"
    d.path((412, 344), (412, 587))
    for y in (344, 452, 587):
        d.arrow((412, y), (427, y))
    d.circle(412, 452, 3.7, WIRE)
    d.label(392, 435, 38, "Y^{(p)}", 16, tex=r"$\mathbf Y^{(p)}$")
    d.label(392, 469, 38, "Y^{(d)}", 16, tex=r"$\mathbf Y^{(d)}$")
    d.box(427, 310, 260, 66, ICE, shadow=True)
    d.label(557, 330, 253, "Unclipped subband LMMSE", 17.5, bold=True)
    d.label(557, 355, 253, "Step 0   Ŝ = Ŝ_{LMMSE}", 17,
            tex=r"Step 0 \ $\hat S=\hat S_{\mathrm{LMMSE}}$", color=BLUE)
    d.arrow((687, 344), (821, 344))
    d.label(752, 324, 93, "Ŝ_{LMMSE}", 16.4, tex=r"$\hat{\mathbf{S}}_{\mathrm{LMMSE}}$", color=BLUE)
    d.op(833, 344)
    d.arrow((845, 344), (876, 344))
    d.label(859, 323, 31, "Ŝ", 18.2, tex=r"$\hat{\mathbf S}$")
    d.group = "Circularity gate and standalone WL-DA estimate"
    d.box(427, 391, 307, 126, ("F6FFFD", "E3F7F2", "57AA97"), r=9)
    d.label(580, 410, 302, "2 × 2 WL-Gram + circularity gate g_{WL}", 16.1,
            tex=r"$2\times 2$ WL-Gram $+$ circularity gate $g_{\mathrm{WL}}$", bold=True, color=TEAL)
    d.label(580, 435, 299, "Pool c_{2,b} in O(N_{d}) per subband", 16.5,
            tex=r"Pool $c_{2,b}$ in $O(N_d)$ per subband")
    d.path((438, 450), (723, 450), lw=1, color="A0D4C8")
    d.path((581, 458), (581, 511), lw=1, color="A0D4C8")
    means = {ch[:2]: vals["mean_g_wl"] for ch, vals in gate_activity.items()}
    proper = [means[ch] for ch in ("C1", "C2", "C3", "C5")]
    for x, tag, value, active in [
        (451, "C1–C3, C5", f"{min(proper):.2f}–{max(proper):.2f}", False),
        (605, "C4 I/Q skew", f"{means['C4']:.2f}", True),
    ]:
        gate_icon(d, x, 483, active)
        d.label(x+73, 464, 109, tag, 15.5, color=SUB)
        d.label(x+73, 484, 109, "On" if active else "Mostly off", 16, bold=True,
                color=TEAL if active else SUB)
        d.label(x+73, 504, 109, value, 15.2, color=TEAL if active else SUB)
    d.arrow((734, 451), (752, 451), color=TEAL, lw=1.5, dash=True)
    d.box(752, 413, 60, 76, (WHITE, WHITE, TEAL), r=5, dash=True)
    for j, s in enumerate(("Closed", "form", "WL-DA")):
        d.label(782, 431+20*j, 57, s, 15, bold=j == 2, color=TEAL)
    d.group = "WL-DA features and gated learned residual"
    for x, tag, tex in [(512, "η̄_{DA}", r"$\bar{\eta}_{\mathrm{DA}}$"),
                        (693, "ΔŜ_{WL}", r"$\Delta\hat{S}_{\mathrm{WL}}$")]:
        d.arrow((x, 517), (x, 550), color=TEAL)
        d.label(x+10, 532, 65, tag, 16.3, tex=tex, align="left", color=TEAL)
    d.box(427, 550, 181, 77, MINT, shadow=True)
    for j, line in enumerate(["Wideband operator", "Transformer", "64 probes"]):
        d.label(517.5, 566+22*j, 176, line, 16.3, bold=j != 2, color=TEAL if j == 2 else INK)
    d.arrow((608, 587), (629, 587))
    d.box(629, 550, 121, 77, IRIS, shadow=True)
    for j, line in enumerate(["21-d MLP", "Zero-init", "ΔS_{θ} = 0"]):
        d.label(689.5, 566+22*j, 118, line, 16.7, bold=j == 0, tex=r"$\Delta S_\theta=0$" if j == 2 else None)
    d.arrow((750, 587), (821, 587))
    d.label(784, 566, 62, "ΔS_{θ}", 15.5, tex=r"$\Delta S_\theta$")
    d.op(833, 587, "×")
    # Return on the outer rail to leave the analytical tap independent.
    d.arrow((833, 575), (833, 356))
    d.arrow((833, 622), (833, 599))
    d.label(818, 640, 95, "g_{frame} g_{sym}", 15.6, tex=r"$g_{\mathrm{frame}}\,g_{\mathrm{sym}}$")
    d.group = "Operator and uncertainty bridge"
    d.arrow((492, 627), (492, 667), color=TEAL, lw=2.3)
    d.arrow((688, 627), (688, 646), (626, 646), (626, 667), color=TEAL, dash=True, radius=3)
    d.label(598, 645, 49, "sg[·]", 16.5, tex=r"$\mathrm{sg}[\cdot]$", color=TEAL)
    d.box(408, 667, 400, 72, ("E7FAF5", "D1F2EC", TEAL), r=9, lw=1.6, shadow=True)
    d.label(608, 686, 390, "Operator and uncertainty context", 19, bold=True, color=TEAL)
    d.label(608, 716, 345, "C_{op}     γ̂_{est}     σ̂_{ch}     σ̂_{sym}", 19,
            tex=r"$\mathbf C_{\mathrm{op}}\qquad \hat\gamma_{\mathrm{est}}\qquad"
                r"\hat\sigma_{\mathrm{ch}}\qquad \hat\sigma_{\mathrm{sym}}$")
    d.group = "Payload cost at fixed pilot count"
    d.path((388, 757), (837, 757), color=RULE, lw=1.2)
    d.label(611, 777, 438, "Payload scaling", 17.5, bold=True)
    d.label(495, 804, 197, "Full-subband ICL", 17, color=SUB)
    d.label(495, 832, 187, "O(BN_{d}^{2})", 20, tex=r"$O(BN_d^2)$", color=SUB)
    d.arrow((588, 818), (632, 818), color=TEAL, lw=2.55)
    d.label(720, 804, 193, "Gated frontend", 17, bold=True, color=TEAL)
    d.label(720, 832, 193, "O(BN_{d})", 20, tex=r"$O(BN_d)$", color=TEAL)


def refiner(d, latency):
    d.group = "Zero-filled latent and exact deterministic bypass"
    d.box(876, 311, 242, 65, ICE, shadow=True)
    d.label(997, 331, 233, "Received latent z_{0}", 18, tex=r"Received latent $\mathbf z_0$", bold=True)
    d.label(997, 355, 235, "320 channels, zero-filled", 16.7, color=SUB)
    d.arrow((1118, 344), (1285, 344), (1285, 510), radius=6)
    d.label(1211, 319, 177, "Exact α = 0 bypass", 17,
            tex=r"Exact $\alpha=0$ bypass", bold=True, color=BLUE)
    d.label(1211, 366, 150, "(1−α) z_{0}", 18, tex=r"$(1-\alpha)\mathbf z_0$", color=BLUE)
    d.arrow((1042, 376), (1042, 434))
    d.label(1058, 404, 225, "No diffusion iterations", 16.5, align="left", color=SUB)
    d.group = "One-pass DirectRefiner or alternative flow head"
    d.box(953, 434, 259, 180, HONEY, shadow=True)
    d.solid(966, 449, 80, 30, AMBER, r=6)
    d.label(1006, 464, 76, "1 pass", 18.4, color=WHITE, bold=True)
    d.label(1127, 464, 152, "DirectRefiner", 19, bold=True, color=GOLD)
    d.label(1083, 500, 247, f"{latency:.0f} ms total at 256^{{2}}", 17.5,
            tex=rf"{latency:.0f} ms total at $256^2$")
    d.path((965, 527), (1200, 527), color="DDA055", lw=1.2)
    d.label(1083, 552, 235, "or 2-step Flow", 18, bold=True, color=GOLD)
    d.label(1083, 584, 248, "Full receiver context + k", 16.8, tex=r"Full receiver context $+\,k$")
    d.arrow((1212, 522), (1273, 522))
    d.label(1243, 499, 59, "α z_{perc}", 16.7, tex=r"$\alpha\mathbf z_{\mathrm{perc}}$", color=GOLD)
    d.op(1285, 522)
    d.group = "Guidance from receiver measurements"
    d.path((808, 703), (887, 703), (887, 475), color=TEAL, lw=3, radius=7)
    for y, text, tex in [(475, "γ̂_{est}, k", r"$\hat\gamma_{\mathrm{est}},k$"),
                         (578, "C_{op}, Σ", r"$\mathbf C_{\mathrm{op}},\Sigma$")]:
        d.arrow((887, y), (953, y), color=TEAL, lw=3)
        d.label(920, y-19, 64, text, 15.8, tex=tex, color=TEAL)
    d.circle(887, 578, 4, TEAL)
    d.group = "ControlNet-style decoder projection"
    d.arrow((1285, 534), (1285, 653), (933, 653), (933, 696), (968, 696), radius=6)
    d.label(1243, 632, 139, "z_{dec}(α)", 18.2, tex=r"$\mathbf z_{\mathrm{dec}}(\alpha)$")
    d.arrow((933, 696), (933, 791), (969, 791), radius=5)
    d.circle(933, 696, 3.7, WIRE)
    d.box(968, 671, 249, 50, SLATE, shadow=True)
    d.lock(994, 696, 1.1)
    d.label(1111, 696, 204, "Locked Swin base W_{0}", 17.3,
            tex=r"Locked Swin base $\mathbf W_0$", bold=True, color=SUB)
    d.arrow((1217, 696), (1252, 696), (1252, 730), radius=5)
    d.arrow((1217, 791), (1252, 791), (1252, 754), radius=5)
    d.op(1252, 742)
    d.arrow((1264, 742), (1311, 742))
    d.label(1287, 721, 62, "x̂(α)", 17, tex=r"$\hat{\mathbf x}(\alpha)$")
    d.group = "Trainable rank-24 LoRA"
    d.box(969, 736, 248, 112, HONEY, shadow=True)
    d.label(1093, 754, 243, "Rank-24 α-LoRA", 18.5, tex=r"Rank-24 $\alpha$-LoRA", bold=True, color=GOLD)
    for x, letter, dim in [(985, "A", "d × 24"), (1138, "B", "24 × d")]:
        taper(d, x, 791, 63, 44, 25, IRIS, letter == "B")
        d.label(x+31, 791, 57, letter, 19, tex=rf"$\mathbf{{{letter}}}$", color=PURPLE)
        d.label(x+31, 830, 73, dim, 16, tex="$"+dim.replace("×", r"\times")+"$")
    d.arrow((1048, 791), (1074, 791))
    d.circle(1093, 791, 19, stroke=WIRE, lw=1.6)
    d.label(1093, 791, 36, "×α", 17.6, tex=r"$\times\alpha$")
    d.arrow((1112, 791), (1138, 791))
    d.label(1093, 830, 73, "B_{0} = 0", 16, tex=r"$\mathbf B_0=0$", color=GOLD)


def make_scene(res):
    d = Drawing()
    overview(d)
    endpoints(d)
    headings(d)
    probing(d, res["learned_probe_geometry"])
    audit = res["exp_a11_mechanism_attribution"]["clean_payload_circularity_and_gate_audit"]
    frontend(d, audit["canonical_channels_kodak24_gate_activity"])
    latency = res["exp_a8_complexity_and_latency"]["Ours_OMA_DirectRefiner (1-Pass)"]
    refiner(d, latency["img256_total_ms"])
    return dict(width=WIDTH, height=HEIGHT, assets=str(FIG / "assets"), items=d.items)


def prepare_images(assets, work):
    """Stage the supplied photographs and cut matching detail crops without resampling."""
    from PIL import Image

    work.mkdir()
    for name in ("kodim08_src", *ENDPOINTS):
        path = assets / (name+".png")
        (work / path.name).symlink_to(path)
        if name in ENDPOINTS:
            with Image.open(path) as photo:
                if photo.size != (325, 260):
                    raise ValueError(f"Update ROI for the new photograph size in {path}")
                photo.crop(ROI).save(work / (name+"_detail.png"))



def num(x):
    return f"{x:.3f}".rstrip("0").rstrip(".")


def point(x, y):
    return f"({num(x)},{num(y)})"


def tikz_item(item):
    kind = item["kind"]
    if "x" in item:
        x, y, w, h = (item[a] for a in ("x", "y", "w", "h"))
    if kind == "image":
        return (rf"\node[anchor=north west] at {point(x,y)} "
                rf"{{\includegraphics[width={num(w/2)}bp]{{assets/{item['file']}}}}};")
    if kind == "text":
        text = item["tex"] or item["text"].replace("%", r"\%").replace("–", "--").replace("·", r"$\cdot$")
        size = num(item["size"]/2)
        align = item["align"]
        anchor = {"center": "center", "left": "west", "right": "east"}[align]
        cx = x + w * {"center": .5, "left": 0, "right": 1}[align]
        weight = r"\bfseries " if item["bold"] else ""
        return (rf"\node[anchor={anchor},rotate={-item['angle']},text=c{item['color']},"
                rf"font={{\fontsize{{{size}bp}}{{{size}bp}}\selectfont{weight}}}] "
                rf"at {point(cx,y+h/2)} {{{text}}};")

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
        opts += ["draw=c"+item["stroke"], f"line width={num(item['lw']/2)}bp"]
    if item.get("radius"):
        opts.append(f"rounded corners={num(item['radius']/2)}bp")
    if item.get("dash"):
        opts.append("dash pattern=on 2.4bp off 1.85bp")
    if item.get("arrow"):
        opts.append("-{Latex[length=4.5bp,width=3.6bp]}")
    if kind == "rect":
        geometry = point(x, y) + " rectangle " + point(x+w, y+h)
    elif kind == "ellipse":
        geometry = point(x+w/2, y+h/2) + f" circle[radius={num(w/4)}bp]"
    else:
        geometry = " -- ".join(point(*p) for p in item["points"])
        if kind == "poly":
            geometry += " -- cycle"
    return rf"\path[{','.join(opts)}] {geometry};"


def tikz_source(scene):
    colors = {i[key] for i in scene["items"] for key in ("fill", "end", "stroke", "color") if i.get(key)}
    lines = [r"""% Auto-generated by scripts/build_editable_figA0_architecture.py.
% Compile from figures/ with the original images and detail views in assets/.
\documentclass[tikz,border=0pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{tgheros}
\usepackage{newtxmath}
\usepackage{graphicx}
\renewcommand{\familydefault}{\sfdefault}
\usetikzlibrary{arrows.meta,shadings}
\tikzset{lift/.style={
  preaction={draw=black!4,fill=black!4,line width=2.45bp,transform canvas={yshift=-.88bp}},
  preaction={draw=black!8,fill=black!8,line width=1.35bp,transform canvas={yshift=-.74bp}}}}
"""]
    lines.extend(rf"\definecolor{{c{color}}}{{HTML}}{{{color}}}" for color in sorted(colors))
    lines.append(r"""
\DeclareSymbolFont{operators}{OT1}{cmr}{m}{n}
\begin{document}
\begin{tikzpicture}[x=.5bp,y=-.5bp,line join=round,line cap=round,
  every node/.style={inner sep=0pt,outer sep=0pt}]
\path[use as bounding box] (0,0) rectangle """ + point(WIDTH, HEIGHT) + ";")
    previous = ""
    for item in scene["items"]:
        if item["group"] != previous:
            previous = item["group"]
            lines.append("\n% " + (previous or "Connections"))
        lines.append(tikz_item(item))
    return "\n".join(lines) + "\n\\end{tikzpicture}\n\\end{document}\n"


def editable_svg(page, scene):
    """Preserve PyMuPDF's glyph positions and replace rasterized PDF shadings.

    Each TikZ axial shading produces an image inside the original vector clip.
    Reuse that clip with a native SVG gradient. The only remaining images are
    the photographs, which use image IDs rather than absolute positions.
    """
    import pymupdf
    import unicodedata
    import xml.etree.ElementTree as ET

    svg_ns = "http://www.w3.org/2000/svg"
    ET.register_namespace("", svg_ns)
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    root = ET.fromstring(page.get_svg_image(text_as_path=False))
    defs = root.find("{*}defs")
    patches = [node for node in root.iter(f"{{{svg_ns}}}image") if "x" in node.attrib]
    gradients = [i for i in scene["items"] if i.get("end") and i["end"] != i["fill"]]
    if len(patches) != len(gradients):
        raise RuntimeError("Unexpected SVG shading count. Check the installed PyMuPDF exporter.")
    for n, (node, item) in enumerate(zip(patches, gradients)):
        gid = f"shade{n}"
        x2, y2 = ("1", "0") if item.get("horizontal") else ("0", "1")
        grad = ET.SubElement(defs, "linearGradient", id=gid, x2=x2, y2=y2)
        for offset, key in enumerate(("fill", "end")):
            ET.SubElement(grad, "stop", offset=str(offset), attrib={"stop-color": "#"+item[key]})
        node.tag = "rect"
        del node.attrib["{http://www.w3.org/1999/xlink}href"]
        node.set("fill", f"url(#{gid})")

    # PDF stores spacing as glyph offsets. Insert real word spaces so that
    # copying an editable label from the SVG also produces readable text.
    # On hosts without Helvetica, avoid forcing wider fallback glyphs into
    # individual PDF character positions. Allow editing as entire words.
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
                coords = [float(p) for p in span.get("x").split()]
                if len(coords) != len(span.text):
                    continue
                chars = []
                for j, (pos, ch) in enumerate(zip(coords, span.text)):
                    glyph = unicodedata.normalize("NFKC", ch)
                    chars.append(glyph)
                    end = pos + pymupdf.get_text_length(glyph, fontname=font, fontsize=size)
                    if j+1 < len(coords) and coords[j+1]-end > 0.16*size and ch != " ":
                        chars.append(" ")
                span.text = "".join(chars)
                # textLength fits browsers, the scale also works in viewers
                # with no SVG textLength support, such as CairoSVG.
                width = end - coords[0]
                length = fonts[font].text_length(span.text, fontsize=size) if font in fonts else width
                text.set("transform", text.get("transform", "") +
                         f" translate({coords[0]} 0) scale({num(width/length)} 1)")
                span.set("x", "0")
                span.set("textLength", num(length))
                span.set("lengthAdjust", "spacingAndGlyphs")
        else:
            text.set("font-family", "DejaVu Serif,Cambria Math,Times New Roman,serif")
            if family == "LMRomanDemi10":
                text.set("font-weight", "bold")
            if family in ("LMRomanDemi10", "Computer Modern"):
                text.set("font-size", num(0.88*float(text.get("font-size"))))
            if family == "NewTXMath":
                for span in text:
                    span.text = unicodedata.normalize("NFKC", span.text)
    return ET.tostring(root, encoding="unicode")


def export_pdf(pdf, scene):
    """Use PyMuPDF's editable text mode, preserving TeX positions and weights."""
    import pymupdf
    with pymupdf.open(pdf) as doc:
        assert len(doc) == 1
        svg = editable_svg(doc[0], scene)
        if "<text " not in svg:
            raise RuntimeError("SVG lost editable labels")
        pdf.with_suffix(".svg").write_text(svg, encoding="utf-8")
        doc[0].get_pixmap(dpi=600).save(str(pdf.with_suffix(".png")))


def build_all_figA0(res: dict[str, Any] | None = None, extra_png_paths: list[Path] | None = None):
    """Publish only once every exporter has succeeded, avoiding stale siblings."""
    scene = make_scene(res if res is not None else json.loads(RESULTS.read_text()))
    paths = {ext: FIG / f"{STEM}.{ext}" for ext in ("tex", "pdf", "png", "svg", "pptx", "drawio")}
    with tempfile.TemporaryDirectory(dir=FIG) as work:
        td = Path(work)
        prepare_images(FIG / "assets", td / "assets")
        scene["assets"] = str(td / "assets")
        (td / paths["tex"].name).write_text(tikz_source(scene), encoding="utf-8")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        subprocess.run(["tectonic", "--only-cached", paths["tex"].name], cwd=td, check=True, env=env)
        desc = td / "scene.json"
        desc.write_text(json.dumps(scene), encoding="utf-8")
        uv = ["uv", "run", "--offline", "--with"]
        subprocess.run([*uv, "pymupdf", "python", str(Path(__file__).resolve()),
                        "--export-pdf", str(td / paths["pdf"].name), str(desc)], check=True, env=env)
        subprocess.run([*uv, "python-pptx", "--with", "pillow", "python",
                        str(Path(__file__).with_name("figA0_native.py")), str(desc),
                        str(td / paths["pptx"].name), str(td / paths["drawio"].name)],
                       check=True, env=env)
        for name in ENDPOINTS:
            detail = name + "_detail.png"
            (td / "assets" / detail).replace(FIG / "assets" / detail)
        for output in paths.values():
            (td / output.name).replace(output)
    for extra in extra_png_paths or []:
        if extra.resolve() != paths["png"].resolve():
            shutil.copy2(paths["png"], extra)
    print("Built", ", ".join(path.name for path in paths.values()))
    return paths


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] == ["--export-pdf"]:
        export_pdf(Path(sys.argv[2]), json.loads(Path(sys.argv[3]).read_text()))
    else:
        build_all_figA0()
