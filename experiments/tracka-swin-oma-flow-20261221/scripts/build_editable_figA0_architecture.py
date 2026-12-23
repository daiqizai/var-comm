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
# Page inset and global baseline of the three mechanism panels, in half-bp.
INSET, PANEL_DY = 20, 54
PROBE_X, FRONTEND_X, REFINER_X = 4, 14, 27
WIDTH, HEIGHT = 1348 + 2*INSET, 864 + PANEL_DY + 2*INSET

INK, WIRE, SUB = "152840", "273D54", "425973"
RULE, WHITE = "B5C9D8", "FFFFFF"
BLUE, TEAL, PURPLE, GOLD = "0B5590", "006B55", "5840A4", "874006"

# Top, bottom and outline colors
ICE = ("FFFFFF", "EFF7FD", "93B3CB")
SKY = ("F2FAFF", "C4E1FD", "5E99CD")
MINT = ("F5FFFC", "D0EFE4", "51A28D")
IRIS = ("F9F7FF", "DDD5FB", "9476CC")
HONEY = ("FFFBF3", "FFE3C5", "D18746")
SLATE = ("F3F7FC", "D5E0EE", "7A94B0")
PAPER = ("FFFFFF", "F8FCFF", "AAC0D2")


class Drawing:
    """Ordered vector primitives with component names for the selection pane."""

    def __init__(self):
        self.items = []
        self.origin(0, 0)
        self.group = ""

    def origin(self, dx, dy):
        """Local coordinates within a panel, shared by all export backends."""
        self.dx, self.dy = dx + INSET, dy + INSET

    def add(self, kind, **attrs):
        if "points" in attrs:
            attrs["points"] = [(x+self.dx, y+self.dy) for x, y in attrs["points"]]
        else:
            attrs["x"] += self.dx
            attrs["y"] += self.dy
        self.items.append(dict(kind=kind, group=self.group, **attrs))

    def box(self, x, y, w, h, palette=PAPER, r=6, lw=1.2, shadow=False, **kw):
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
        self.box(x-2.5, y-2.5, w+5, h+5, (WHITE, WHITE, edge), r=3.5)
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


# Every export uses the same, unfiltered pixel windows for both detail views.
ROI = (10, 115, 66, 143)
ENDPOINTS = ("kodim08_det_a0", "kodim08_perc_a1")
AMBER = "A84709"
RINGS = ("A13A73", "AB5600", "00725A", "085EA2")


def badge(d, x, y, n, color, radius=16):
    d.circle(x, y, radius, color)
    d.label(x, y, radius*1.8, str(n), radius*1.34, color=WHITE, bold=True)


def taper(d, x, y, w, full, narrow, palette, expand=False):
    a, b = (narrow, full) if expand else (full, narrow)
    d.add("poly", points=[(x, y-a/2), (x+w, y-b/2), (x+w, y+b/2), (x, y+a/2)],
          fill=palette[0], end=palette[1], stroke=palette[2], lw=1.45)


def header(d):
    """A protected title line, then one key for the whole drawing."""
    d.group = "System and notation"
    d.label(674, 17, 355, "(a) Swin-OMA-Flow", 26, bold=True)
    for a, b in [(0, 524), (824, 1348)]:
        d.path((a, 17), (b, 17), color=RULE, lw=1)
    d.origin(32, 0)
    y = 56
    for x, sign, label in [(221, "+", "Sum"), (314, "×", "Gate")]:
        d.op(x, y, sign, 10)
        d.label(x+18, y, 60, label, 17, align="left")
    d.lock(414, y-.5, .93)
    d.label(430, y, 85, "Frozen", 17, align="left")
    d.box(520, y-9, 26, 18, HONEY, r=4)
    d.label(555, y, 88, "Trainable", 17, align="left")
    d.arrow((666, y), (704, y), lw=2.6, color=TEAL)
    d.label(713, y, 175, "Receiver context", 17, color=TEAL, align="left")
    d.arrow((897, y), (936, y), lw=1.6, color=TEAL, dash=True)
    d.label(946, y, 188, "Auxiliary readout", 17, color=SUB, align="left")


def overview(d):
    cy = 151
    d.group = "RGB source"
    d.photo(4, cy-32, 80, "kodim08_src.png", "8CA7BF")
    d.label(44, 99, 87, "RGB x", 17, tex=r"RGB $\mathbf{x}$", bold=True)
    d.group = "Pretrained encoder and scalar feedback"
    taper(d, 105, cy, 110, 108, 71, SLATE)
    d.label(160, 129, 108, "Pretrained", 16, color=SUB)
    d.label(160, 151, 108, "SwinJSCC", 17.5, color=SUB, bold=True)
    d.label(160, 173, 108, "Encoder E_{φ}", 16.5, tex=r"Encoder $E_\phi$", color=SUB)
    d.box(46, 221, 188, 44, ICE, r=6)
    d.label(140, 243, 186, "Nominal / stale γ_{nom}", 17,
            tex=r"Nominal / stale $\gamma_{\mathrm{nom}}$", color=SUB)
    # The encoder has no access to the instantaneous RF state.
    d.arrow((140, 221), (140, cy+54-35*18.5/110), color=SUB)
    d.group = "Nested rate mask"
    d.label(275, 114, 108, "k active", 17, tex=r"$k$ active", color=BLUE, bold=True)
    for j in range(10):
        fill = ("085689", "2782BA", "70B1CE")[j] if j < 3 else "E3EAF1"
        d.solid(235+j*8.1, 130, 6.3, 42, fill, r=1, stroke="5F9DBF" if j < 3 else "AFBFCE", lw=.75)
    d.label(275, 190, 122, "320−k unsent", 16, tex=r"$320{-}k$ unsent", color=SUB)
    d.label(275, 91, 147, "k ∈ {32,64,96}", 17, tex=r"$k\in\{32,64,96\}$", color=BLUE)

    for n, x, width, title, sub, fill, color in [
        (1, 335, 128, "Four rings", "1.56% pilots", SKY, BLUE),
        (2, 584, 148, "Gated WL-DA", "Stage 1A", MINT, TEAL),
        (3, 754, 151, "α-refinement", "Stage 1B", HONEY, AMBER),
    ]:
        d.group = f"{n} {title}"
        d.box(x, 110, width, 82, fill, r=6)
        badge(d, x+width/2, 110, n, color)
        d.label(x+width/2, 146, width-4, title, 18.5, tex=title.replace("α", r"$\alpha$"),
                bold=True, color=color)
        d.label(x+width/2, 171, width-5, sub, 17)
    d.group = "RF channel families"
    d.label(523, 112, 98, "RF link", 17, bold=True)
    rng = random.Random(128)
    d.path(*[(483+i, cy+(19 if i == 28 else -18 if i == 55 else rng.gauss(0, 6)))
             for i in range(81)], color="97465E", lw=1.65)
    # This bracket identifies alternatives, not sequential impairments.
    d.path((523, 182), (523, 203), (315, 203), (315, 211), lw=1.25, color=RULE, radius=3)
    d.path((523, 203), (730, 203), (730, 211), lw=1.25, color=RULE, radius=3)
    for x, y, w, text in [(315, 211, 123, "C1  AWGN"), (445, 211, 129, "C2  PA"),
                           (581, 211, 149, "C3  Impulses"), (315, 246, 150, "C4  I/Q skew"),
                           (472, 246, 258, "C5  Multipath + stale CQI")]:
        d.solid(x, y, w, 29, "F8F4F5", r=5, stroke="DAC6CE", lw=1)
        d.label(x+w/2, y+14.5, w-3, text, 16, color="64384B")
    d.group = "Locked decoder and shared control"
    taper(d, 925, cy, 110, 108, 71, SLATE, True)
    d.lock(1016, 112, .79)
    d.label(980, 137, 108, "SwinJSCC", 17.5, color=SUB, bold=True)
    d.label(980, 157, 108, "Decoder D_{ψ}", 16.5, tex=r"Decoder $D_\psi$", color=SUB)
    d.box(960, 168, 67, 21, HONEY, r=4, lw=1)
    d.label(993, 178.5, 62, "+ αBA", 16, tex=r"$+\alpha\mathbf B\mathbf A$", color=AMBER)
    d.box(784, 226, 244, 39, HONEY, r=6)
    d.label(906, 245.5, 241, "One checkpoint  ·  α ∈ [0,1]", 17,
            tex=r"One checkpoint $\cdot$ $\alpha\in[0,1]$", color=GOLD, bold=True)
    d.arrow((830, 226), (830, 192), color=AMBER)
    d.arrow((979, 226), (979, cy+35.5+54*18.5/110), color=AMBER)
    d.group = ""
    for a, b in [(87, 105), (215, 235), (315, 335), (463, 481), (565, 584),
                 (732, 754), (905, 925)]:
        d.arrow((a, cy), (b, cy))


def endpoints(d):
    """Place the detail on the near side of the left-edge ROI for a short loupe."""
    left, top, right, bottom = ROI
    x, w = 1207, 100
    detail_x, detail_w = 1070, 116
    detail_h = detail_w*(bottom-top)/(right-left)
    d.group = "Endpoint selection"
    d.path((1035, 151), (1051, 151))
    d.circle(1051, 151, 3.1, WIRE)
    for j, (name, title, color) in enumerate(zip(ENDPOINTS, ("Distortion", "Perception"), (BLUE, AMBER))):
        y = 87+j*105
        z = y+24
        d.group = f"{title} endpoint and matched detail"
        d.arrow((1051, 151), (1051, z+detail_h/2), (detail_x, z+detail_h/2), radius=4)
        d.label(detail_x+detail_w/2, y+6, 132, f"{title} x̂({j})", 16.5, bold=True, color=color,
                tex=title+rf" $\hat{{\mathbf x}}({j})$")
        d.photo(x, y, w, name+".png", color)
        xl, xr = (x+p*w/325 for p in (left, right))
        yt, yb = (y+p*w/325 for p in (top, bottom))
        for stroke, lw in [(WIRE, 3.2), ("FFF184", 2)]:
            d.solid(xl, yt, xr-xl, yb-yt, None, stroke=stroke, lw=lw)
        for a, b in ((yt, z), (yb, z+detail_h)):
            d.path((xl, a), (detail_x+detail_w, b), color=WHITE, lw=3)
            d.path((xl, a), (detail_x+detail_w, b), color=color, lw=1.45)
        d.add("image", x=detail_x, y=z, w=detail_w, h=detail_h, file=name+"_detail.png")
        d.solid(detail_x, z, detail_w, detail_h, None, stroke=color, lw=1.45)
    d.group = "Continuous distortion-perception control"
    d.box(1330, 111, 6, 137, ("2873B4", "C75015", "8895A2"), r=3, lw=.65)
    d.circle(1333, 179.5, 11, WHITE, stroke=WIRE, lw=1.75)
    d.label(1333, 179.5, 20, "α", 17, tex=r"$\alpha$")
    for j, color in enumerate((BLUE, AMBER)):
        d.label(1333, 93+j*173, 25, str(j), 17, color=color, bold=True)


def zones(d):
    """Tint the three mechanism backgrounds, preserving the gutters as wire routes."""
    for j, (x, w, title, color, fill, edge) in enumerate([
        (0, 370, "Multi-amplitude probing", BLUE, "F3F8FE", "B2CBE0"),
        (382, 485, "Dual-anchor equalization", TEAL, "F2FAF8", "A8CDC4"),
        (879, 469, "One-pass refinement + α-LoRA", AMBER, "FFF9F1", "E8CAAD"),
    ], 1):
        d.group = f"{j} {title}"
        d.solid(x, 240, w, 624, fill, r=9, stroke=edge, lw=1.05)
        badge(d, x+32, 274, j, color, 19)
        d.label(x+62, 274, w-72, title, 23.5, tex=title.replace("α", r"$\alpha$"),
                bold=True, color=color, align="left")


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

    # The dashed unity-gain line meets the horizontal Rapp asymptote at
    # A_sat. The band highlights its vicinity, not a hard clipping threshold.
    knee_x = x0+98*saturation
    ceiling = y0-82*saturation
    d.solid(knee_x-16, y0-105, 32, 105, "FBE5C8", r=1)
    d.path((x0, ceiling), (x0+150, ceiling), color="AE7542", lw=1.35, dash=True)
    d.path((x0, y0-105), (x0, y0), (x0+150, y0), color="8599AE", lw=1.4)
    d.path((x0, y0), (x0+98*105/82, y0-105), color="99ABBE", lw=1.35, dash=True)

    d.label(x0+33, y0-74, 57, "A_{sat}", 16, tex=r"$A_{\mathrm{sat}}$", color=GOLD)
    d.path(*[xy(j/60) for j in range(92)], color=WIRE, lw=2.8)
    for radius, color in zip(radii, colors):
        x, y = xy(radius)
        d.path((x, y), (x, y0), color=color, lw=1.65, dash=True)
        d.circle(x, y, 5.3, color, stroke=WHITE, lw=1.1)
        d.label(x+10*(radius-1), y0+14, 32, f"{radius:.2f}" if len(radii) > 1 else "1", 15.2,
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
    d.label(181, 476, 342, "PA response (AM/AM)", 17.5, bold=True)
    pa_response(d, 88, (1.,), (SUB,))
    pa_response(d, 270, bank["radii_per_ring_mean"], RINGS)
    d.label(88, 635, 176, "Knee unresolved", 17, color=SUB, bold=True)
    d.label(270, 635, 179, "Spans the knee", 17, color=BLUE, bold=True)
    logical_frame(d)


def logical_frame(d):
    """Logical interleaver slots before tensor packing. Compress the interior only."""
    d.group = "16 subbands, 256 logical slots"
    d.path((12, 657), (350, 657), color=RULE, lw=1)
    d.label(181, 678, 345, "16 × 256 logical frame slots", 18.5,
            tex=r"$16\times256$ logical frame slots", bold=True)
    payload, agc, pilot = "A2CEDF", "D67A12", BLUE
    # Slots 0–250 are always payload. Slot 251 is the optional QPSK
    # header in in-band mode and a data symbol with protected control.
    columns = [0, 1, 2, 3, 4, None, None, 247, 248, 249, 250, 251, 252, 253, 254, 255]
    for j, slot in enumerate(columns):
        if slot is None:
            continue
        color = payload if slot < 251 else agc if slot == 251 else pilot
        for b in range(16):
            d.solid(12+10*j, 702+5.6*b, 8.85, 4.65, color, r=.55)
    for j in range(3):
        d.circle(66+5.4*j, 746, 1.55, SUB)
    for y, c, slots, label in [(713, payload, "0–250", "Payload"),
                               (746, agc, "251", "AGC (opt.)"),
                               (779, pilot, "252–255", "Pilots")]:
        d.solid(180, y-7, 13, 14, c, r=1)
        d.label(231, y, 70, slots, 16, color=SUB)
        d.label(274, y, 84, label, 16, bold=c == pilot, color=BLUE if c == pilot else INK,
                align="left")
    d.label(181, 813, 350, "64 pilots  ·  1.56% of slots", 17, color=BLUE, bold=True)
    d.label(181, 838, 352, "10-bit in-band AGC  ·  BCH [32,10,12]", 16.5, color=SUB)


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
    d.label(393, 435, 38, "Y^{(p)}", 16, tex=r"$\mathbf Y^{(p)}$")
    d.label(393, 469, 38, "Y^{(d)}", 16, tex=r"$\mathbf Y^{(d)}$")
    d.box(427, 310, 260, 66, ICE)
    d.label(557, 330, 253, "Unclipped subband LMMSE", 17.5, bold=True)
    d.label(557, 355, 253, "Step 0   Ŝ = Ŝ_{LMMSE}", 17,
            tex=r"Step 0 \ $\hat S=\hat S_{\mathrm{LMMSE}}$", color=BLUE)
    d.arrow((687, 344), (821, 344))
    d.label(752, 324, 93, "Ŝ_{LMMSE}", 16.4, tex=r"$\hat{\mathbf{S}}_{\mathrm{LMMSE}}$", color=BLUE)
    d.op(833, 344)
    d.arrow((845, 344), (876+REFINER_X-FRONTEND_X, 344))
    d.label(877, 323, 21, "Ŝ", 18.2, tex=r"$\hat{\mathbf S}$")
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
    d.box(427, 550, 181, 77, MINT)
    for j, line in enumerate(["Wideband operator", "Transformer", "64 probes"]):
        d.label(517.5, 566+22*j, 176, line, 16.3, bold=j != 2, color=TEAL if j == 2 else INK)
    d.arrow((608, 587), (629, 587))
    d.box(629, 550, 121, 77, IRIS)
    for j, line in enumerate(["21-d MLP", "Zero-init", "ΔS_{θ} = 0"]):
        d.label(689.5, 566+22*j, 118, line, 16.7, bold=j == 0, tex=r"$\Delta S_\theta=0$" if j == 2 else None)
    d.arrow((750, 587), (821, 587))
    d.label(784, 566, 62, "ΔS_{θ}", 15.5, tex=r"$\Delta S_\theta$")
    d.op(833, 587, "×")
    # Return on the outer rail to leave the analytical tap independent.
    d.arrow((833, 575), (833, 356))
    d.solid(753, 628, 94, 28, WHITE, r=5, stroke="9DBCB7", lw=1)
    d.arrow((833, 628), (833, 599))
    d.label(799, 642, 94, "g_{frame} g_{sym}", 15.6, tex=r"$g_{\mathrm{frame}}\,g_{\mathrm{sym}}$")
    d.group = "Operator and uncertainty bridge"
    d.arrow((492, 627), (492, 667), color=TEAL, lw=2.3)
    d.arrow((688, 627), (688, 646), (626, 646), (626, 667), color=TEAL, dash=True, radius=3)
    d.label(598, 645, 49, "sg[·]", 16.5, tex=r"$\mathrm{sg}[\cdot]$", color=TEAL)
    d.box(408, 667, 400, 72, ("E7FAF5", "D1F2EC", TEAL), r=9, lw=1.6)
    d.label(608, 686, 390, "Operator and uncertainty context", 19, bold=True, color=TEAL)
    d.label(608, 716, 345, "C_{op}     γ̂_{est}     σ̂_{ch}     σ̂_{sym}", 19,
            tex=r"$\mathbf C_{\mathrm{op}}\qquad \hat\gamma_{\mathrm{est}}\qquad"
                r"\hat\sigma_{\mathrm{ch}}\qquad \hat\sigma_{\mathrm{sym}}$")
    scaling(d)


def scaling(d):
    """Schematic pairwise attention vs. one local update per payload symbol."""
    d.group = "Payload cost at fixed pilot count"
    d.path((388, 757), (837, 757), color=RULE, lw=1)
    d.label(611, 776, 438, "Payload scaling at fixed pilot count", 17.5, bold=True)
    for x0, dense in [(391, True), (632, False)]:
        d.group = "Full-subband attention" if dense else "Fixed probes and symbol-wise MLP"
        for row in range(8):
            for col in range(8):
                color = "667F99" if dense else TEAL if row == col else "D5E5E3"
                d.solid(x0+7*col, 793+7*row, 5.9, 5.9, color, r=.5)
        if not dense:
            for j in range(8):
                d.solid(x0-10, 793+7*j, 6, 5.9, BLUE, r=.5)
    d.label(514, 806, 132, "Full ICL", 17, color=SUB)
    d.label(514, 834, 132, "O(BN_{d}^{2})", 20, tex=r"$O(B{N_d}^2)$", color=SUB)
    d.arrow((581, 821), (609, 821), color=TEAL, lw=2.2)
    d.label(767, 806, 154, "Gated frontend", 17, bold=True, color=TEAL)
    d.label(767, 834, 154, "O(BN_{d})", 20, tex=r"$O(BN_d)$", color=TEAL)


def refiner(d, latency):
    d.group = "Zero-filled latent and exact deterministic bypass"
    d.box(876, 311, 242, 65, ICE)
    d.label(997, 331, 233, "Received latent z_{0}", 18, tex=r"Received latent $\mathbf z_0$", bold=True)
    d.label(997, 355, 235, "320 channels, zero-filled", 16.7, color=SUB)
    d.arrow((1118, 344), (1285, 344), (1285, 510), radius=6)
    d.label(1211, 319, 177, "Exact α = 0 bypass", 17,
            tex=r"Exact $\alpha=0$ bypass", bold=True, color=BLUE)
    d.label(1211, 366, 150, "(1−α) z_{0}", 18, tex=r"$(1-\alpha)\mathbf z_0$", color=BLUE)
    d.arrow((1042, 376), (1042, 434))
    d.label(1058, 404, 215, "No diffusion iterations", 16.5, align="left", color=SUB)
    d.group = "One-pass DirectRefiner or alternative flow head"
    d.box(953, 434, 259, 180, HONEY)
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
    d.path((808+FRONTEND_X-REFINER_X, 703), (887, 703), (887, 475),
           color=TEAL, lw=3, radius=7)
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
    d.box(968, 671, 249, 50, SLATE)
    d.lock(994, 696, 1.1)
    d.label(1111, 696, 204, "Locked Swin base W_{0}", 17.3,
            tex=r"Locked Swin base $\mathbf W_0$", bold=True, color=SUB)
    d.arrow((1217, 696), (1252, 696), (1252, 730), radius=5)
    d.arrow((1217, 791), (1252, 791), (1252, 754), radius=5)
    d.op(1252, 742)
    d.arrow((1264, 742), (1311, 742))
    d.label(1287, 721, 62, "x̂(α)", 17, tex=r"$\hat{\mathbf x}(\alpha)$")
    d.group = "Trainable rank-24 LoRA"
    d.box(969, 736, 248, 112, HONEY)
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
    header(d)
    d.origin(0, 0)
    overview(d)
    endpoints(d)
    d.origin(0, PANEL_DY)
    zones(d)
    d.origin(PROBE_X, PANEL_DY)
    probing(d, res["learned_probe_geometry"])
    audit = res["exp_a11_mechanism_attribution"]["clean_payload_circularity_and_gate_audit"]
    d.origin(FRONTEND_X, PANEL_DY)
    frontend(d, audit["canonical_channels_kodak24_gate_activity"])
    latency = res["exp_a8_complexity_and_latency"]["Ours_OMA_DirectRefiner (1-Pass)"]
    d.origin(REFINER_X, PANEL_DY)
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
