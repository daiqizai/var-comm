"""Figure 1. One drawing for TikZ, PowerPoint and diagrams.net.

Coordinates have a top-left origin. Units (including type and stroke sizes)
are half big points. Only the three original Kodak crops are bitmap assets.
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
WIDTH, HEIGHT = 1320, 778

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


def key(d):
    d.group = "Pipeline title"
    d.label(6, 18, 468, "(a)   End-to-end Swin-OMA-Flow pipeline", 23,
            tex=r"(a)\quad End-to-end Swin-OMA-Flow pipeline", bold=True, align="left")
    d.group = "Operator and parameter key"
    for x, fill, stroke, text, tex in [
        (490, "59B9CC", "328FA9", "k active", "$k$ active"),
        (591, "CFDCEB", "8297B0", "320−k masked", r"$320{-}k$ masked"),
    ]:
        d.solid(x, 11, 14, 14, fill, r=1.4, stroke=stroke, lw=1)
        d.label(x+21, 18, 80 if x == 490 else 138, text, 16, tex=tex, align="left")
    d.path((750, 7), (750, 29), color=RULE, lw=1)
    for x, sign, name in [(786, "+", "Addition"), (905, "×", "Gating")]:
        d.op(x, 18, sign, 10)
        d.label(x+17, 18, 81, name, 16, align="left")
    d.box(998, 7, 31, 22, SLATE, r=4)
    d.lock(1013.5, 17.5, 0.78)
    d.label(1037, 18, 139, "Locked / frozen", 16, align="left")
    d.box(1184, 7, 31, 22, HONEY, r=4)
    d.label(1223, 18, 92, "Trainable", 16, align="left")


def photos(d):
    d.group = "RGB input"
    d.label(112, 60, 195, "RGB source  x", 19, tex=r"RGB source $\mathbf{x}$", bold=True)
    d.photo(25, 78, 174, "kodim08_src.png", "95ADC3")
    d.group = "Endpoint reconstructions"
    for x, alpha, file, color, name in [
        (8, 0, "kodim08_det_a0.png", BLUE, "Distortion"),
        (119, 1, "kodim08_perc_a1.png", PURPLE, "Perception"),
    ]:
        d.label(x+49, 274, 100, f"x̂(α = {alpha})", 18,
                tex=rf"$\hat{{\mathbf{{x}}}}(\alpha={alpha})$")
        d.photo(x, 294, 98, file, color)
        d.label(x+49, 391, 108, name, 16, color=color, bold=True)
    d.box(15, 409, 194, 7, ("509BE3", "9765C6", "6980BB"), r=3.5, lw=0.6, horizontal=True)
    d.circle(112, 412.5, 8.5, stroke=WIRE, lw=2)
    d.label(112, 435, 162, "α ∈ [0, 1]", 16.5, tex=r"$\alpha\in[0,1]$")


def glass(d, x, y, w, h, masked=False):
    """Draw staggered volumes with three individually editable faces."""
    count = 4 if masked else 3
    depth, step = w * 0.144, w * (0.16 if masked else 0.19)
    face = w - (count-1)*step - depth
    dy, rise = 0.19*h, 0.15*h
    z = h - dy - rise
    for i in reversed(range(count)):
        left = x-w/2 + i*step
        top = y-h/2 + dy + rise
        a, b = (left, top), (left+face, top-dy)
        c, e = (left+face, top-dy+z), (left, top+z)
        f, g, j = ((u+depth, v-rise) for u, v in (a, b, c))
        if masked and i > 0:
            front, side, edge, cap, light = "CED9E5", "9EAFC6", "8297B0", "E3EBF2", "F5F8FC"
        else:
            front, side, edge, cap, light = "73DDE4", "279FB1", "408FA3", "A3E9EE", "E0FAFF"
        d.add("poly", points=[a, b, g, f], fill=WHITE, end=cap, stroke=edge, lw=0.82)
        d.add("poly", points=[b, g, j, c], fill=cap, end=side, stroke=edge, lw=0.82)
        d.add("poly", points=[a, b, c, e], fill=light, end=front, stroke=edge, lw=0.82, opacity=0.83)
        d.path((b[0]+1.25, b[1]-0.2), (c[0]+1.25, c[1]-2.6), color="E1FBFF", lw=0.85)
        if i == 0:
            # A faint grid on the foremost plane conveys spatial resolution.
            for t in (0.25, 0.5, 0.75):
                px, py = left+t*face, top-t*dy
                d.path((px, py+1), (px, py+z-1), lw=0.55, color="E6FFFF")
            for j in range(1, 7):
                py = top+j*z/7
                d.path((left+1, py-0.55), (left+face-1, py-dy+0.55), lw=0.55, color="E6FFFF")


STAGES = [(288, 64, 104), (409, 55, 93), (522, 48, 75), (695, 56, 58)]


def backbone(d, encoder):
    name = "Encoder" if encoder else "Decoder"
    top = 45 if encoder else 255
    cy = top + 98
    d.group = name
    d.box(244, top, 493, 184, ICE, r=11, shadow=True)
    d.path((245, top+36), (736, top+36), color="B8D3E5", lw=1)
    d.solid(256, top+7, 36, 22, BLUE, r=4)
    d.label(274, top+18, 34, "TX" if encoder else "RX", 15, color=WHITE, bold=True)
    d.label(303, top+18, 243, "SwinJSCC encoder  E_{ϕ}" if encoder else "SwinJSCC decoder  D_{ψ}",
            18.5, tex=r"SwinJSCC encoder $E_\phi$" if encoder else r"SwinJSCC decoder $D_\psi$",
            align="left", bold=True)
    if encoder:
        d.label(723, top+18, 172, "k ∈ {32, 64, 96}", 17, tex=r"$k\in\{32,64,96\}$",
                color=BLUE, align="right")
    else:
        d.label(723, top+18, 170, "Rank-24 α-LoRA", 17, tex=r"Rank-24 $\alpha$-LoRA",
                align="right", color=GOLD, bold=True)
    for i, (x, w, h) in enumerate(STAGES):
        d.group = f"{name} S{i+1}"
        glass(d, x, cy, w, h, masked=encoder and i == 3)
        d.label(x, top+168, 49, f"S{i+1}", 16.5, color=BLUE, bold=True)
    if encoder:
        stages = [("Patch merge", IRIS), ("Swin block", SKY)]
        for i, (x, mods) in enumerate([(351, stages), (467, stages),
                                       (606, stages+[("Channel mod.", MINT), ("Rate mod.", ("FFFAEE", "F8DBBD", "C88961"))])]):
            d.group = f"Encoding operators {i+1}"
            n = len(mods)
            for j, (label, palette) in enumerate(mods):
                mid = x + (j - (n-1)/2) * 25.5
                d.box(mid-11.25, cy-52, 22.5, 104, palette, r=5, lw=1.15, horizontal=True)
                d.label(mid, cy, 100, label, 14.4, angle=-90)
        d.group = "Encoder stage order"
        for (x1, _, _), (x2, _, _) in zip(STAGES, STAGES[1:]):
            d.arrow((x1+23, 213), (x2-23, 213), color="6A93B1", lw=1.35)
    else:
        for i, (a, b) in enumerate(zip(STAGES, STAGES[1:])):
            d.group = f"Decoder expansion {i+1}"
            left, right = a[0]+a[1]/2+6, b[0]-b[1]/2-6
            mid = (left+right)/2
            d.arrow((right, cy), (left, cy))
            d.label(mid, cy-17, 59, "2×", 16, tex=r"$2\times$", color=SUB)
        d.label(606, 378, 111, "Patch expand", 15, color=SUB)


def frame(d, bank):
    d.group = "Frame"
    d.box(761, 45, 303, 184, PAPER, r=11, shadow=True)
    d.label(912.5, 63, 289, "16 × 256 multi-ring frame  X_{f}", 18,
            tex=r"$16\times256$ multi-ring frame $\mathbf{X}_f$", bold=True)
    d.path((762, 81), (1063, 81), color=RULE, lw=1)
    d.group = "16 subbands and selected slots"
    # Four pilots per row. The ellipsis suppresses the interior data slots.
    pilot, data = "8A78D3", "66CABC"
    for row in range(16):
        for col in (*range(10), 12, 13):
            fill = pilot if col < 4 else data
            d.solid(774+6.3*col, 93+5*row, 5.6, 4.35, fill, r=0.45)
    for j in range(3):
        d.circle(838.5+3.75*j, 132.5, 1.2, SUB)
    d.solid(773, 182, 12, 12, pilot)
    d.label(790, 188, 106, "Pilots (1.56%)", 14, align="left")
    d.solid(893, 182, 12, 12, data)
    d.label(910, 188, 70, "Payload", 14, align="left")
    d.group = "Learned four-ring pilot constellation"
    cx, cy, scale = 920, 132, 29.4
    rings = ["CA4474", "E18B22", "119583", "2C66BE"]
    d.path((cx-48, cy), (cx+48, cy), color=RULE, lw=1)
    d.path((cx, cy-47), (cx, cy+47), color=RULE, lw=1)
    means = bank["radii_per_ring_mean"]
    for radius, color in zip(means, rings):
        d.circle(cx, cy, radius*scale, None, stroke=color, lw=0.78)
    for i, (real, imag) in enumerate(bank["probes_iq_64"]):
        d.circle(cx+scale*real, cy-scale*imag, 2.12, rings[i % 4], stroke=WHITE, lw=0.52)
    radii = ", ".join(f"{r:.2f}" for r in means)
    d.label(912.5, 212, 295, f"Probe radii  [{radii}]", 15, color=SUB)
    d.group = "Optional in-band AGC"
    d.box(977, 92, 77, 104, ("FFF8FB", "F6DFEB", "C17698"), r=7)
    for j, line in enumerate(("10-bit", "AGC", "BCH", "[32,10,12]", "optional")):
        d.label(1015.5, 105 + 19*j, 75, line, 14 if j >= 3 else 16, bold=j==1,
                color="90375C" if j in (1, 4) else INK)


def channel(d):
    """The RF traces are schematics of four separate symbol-level models."""
    d.group = "Baseband impairments"
    d.box(1088, 45, 225, 394, ("FFFEFE", "FCF9FA", "CCACAD"), r=11, shadow=True)
    d.label(1200.5, 63, 221, "Baseband RF impairments", 16.1, bold=True)
    for y in (81, 132, 280):
        d.path((1089, y), (1312, y), color="DDCED2", lw=1)
    d.path((1200.5, 132), (1200.5, 438), color="DDCED2", lw=1)
    d.group = "C1 AWGN"
    d.label(1139, 106, 94, "C1  AWGN", 16, bold=True)
    rng = random.Random(106)
    d.path(*[(1193+i, 106+5.8*rng.gauss(0, 1)) for i in range(106)], color="5874A0", lw=1.45)
    axis, blue, coral = "8A9DB2", "2263BD", "D84A56"
    for n, cx, cy, title, subtitle in [
        (2, 1144, 185, "PA", "saturation"),
        (3, 1257, 185, "Impulses", "Middleton-A"),
        (4, 1144, 338, "I/Q", "imbalance"),
        (5, 1257, 338, "Multipath", "stale CQI"),
    ]:
        d.group = f"C{n} {title}"
        d.label(cx, cy+53, 112, f"C{n}  {title}", 15.4, bold=True)
        d.label(cx, cy+75, 112, subtitle, 15, color=SUB)
        x, y = cx-40, cy+31
        if n == 4:
            d.path((cx-45, cy), (cx+45, cy), color=axis, lw=1.1)
            d.path((cx, cy-39), (cx, cy+39), color=axis, lw=1.1)
            d.circle(cx, cy, 30, None, stroke=axis, lw=1, dash=True)
            points = [(cx+37*math.cos(t), cy-23*math.cos(t)-15*math.sin(t))
                      for t in [j*math.pi/48 for j in range(97)]]
            d.path(*points, color=blue, lw=2.25)
            for px, py in points[::8]:
                d.circle(px, py, 2.45, blue)
            continue
        base = cy+6 if n == 3 else y
        d.path((x, cy-34), (x, base), (x+85, base), color=axis, lw=1.2)
        if n == 2:
            d.path((x, y), (x+42, y-63), color=axis, lw=1.2, dash=True)
            d.path((x, y-54), (x+84, y-54), color=axis, lw=1, dash=True)
            d.path(*[(x+i, y-54*(i/36)/(1+(i/36)**4)**0.25) for i in range(83)],
                   color=blue, lw=2.7)
        elif n == 3:
            values = [rng.gauss(0, 2.7) for _ in range(82)]
            for i, height in ((14, -18), (32, 29), (52, -41), (69, -13)):
                values[i] = height
            d.path(*[(x+i, base+v) for i, v in enumerate(values)], color=coral, lw=1.75)
        else:
            for i, power in enumerate((0.52, 0.26, 0.14, 0.08)):
                px, py = x+12+19*i, y-118*power
                d.path((px, y), (px, py), color=blue, lw=2.45)
                d.circle(px, py, 3.85, blue)


def receiver(d):
    for x, mark, name, line1, line2, palette, color in [
        (761, "(c)", "Stage 1B", "α-controlled", "latent refiner", HONEY, GOLD),
        (934, "(b)", "Stage 1A", "Gated WL-DA", "frontend", MINT, TEAL),
    ]:
        d.group = name
        mid = x + 65
        d.box(x, 286, 130, 125, palette, r=10, shadow=True)
        d.label(mid, 310, 130, mark+"  "+name, 17.5, bold=True, color=color)
        d.path((x+10, 329), (x+120, 329), color=palette[2], lw=1)
        d.label(mid, 353, 130, line1, 17, tex=r"$\alpha$-controlled" if mark == "(c)" else None)
        d.label(mid, 377, 130, line2, 17)
    d.group = ""
    d.label(912.5, 333, 40, "z_{0}", 18, tex=r"$\mathbf{z}_0$")
    for x1, x2, y in [(202, 244, 143), (737, 761, 143), (1064, 1088, 143),
                      (1088, 1064, 353), (934, 891, 353), (761, 737, 353), (244, 220, 353)]:
        d.arrow((x1, y), (x2, y), lw=2.25)


def frontend(d):
    """The WL path supplies features. Only the neural residual joins the sum."""
    d.group = "Stage 1A title"
    d.label(6, 484, 642, "(b)   Stage 1A    Dual-anchor WL-DA and zero-residual gating",
            21, tex=r"(b)\quad Stage 1A\quad Dual-anchor WL-DA and zero-residual gating",
            color=TEAL, bold=True, align="left")
    d.group = ""
    d.label(54, 620, 99, "(Y⁽ᵖ⁾, Y⁽ᵈ⁾)", 16,
            tex=r"$(\mathbf{Y}^{(p)},\mathbf{Y}^{(d)})$")
    d.arrow((101, 620), (137, 620))
    for y in (540, 705):
        d.arrow((112, 620), (112, y), (137, y), radius=5)
    d.circle(112, 620, 3.6, WIRE)
    d.group = "Linear anchor"
    d.box(137, 515, 211, 50, SKY, shadow=True)
    d.label(242.5, 530, 215, "Unclipped", 16)
    d.label(242.5, 551, 215, "Subband LMMSE", 17.5, bold=True)
    d.label(439, 523, 190, "Ŝ_{LMMSE}", 17, tex=r"$\hat{\mathbf S}_{\mathrm{LMMSE}}$", color=BLUE)
    d.arrow((348, 540), (566, 540))
    d.op(578, 540)
    d.arrow((590, 540), (616, 540))
    d.label(633, 540, 32, "Ŝ", 21, tex=r"$\hat{\mathbf S}$")
    d.group = "Analytical features and independent WL-DA tap"
    d.box(137, 595, 211, 50, MINT, shadow=True)
    d.label(242.5, 610, 207, "2 × 2 WL-Gram", 17,
            tex=r"$2\times2$ WL-Gram", bold=True)
    d.label(242.5, 631, 210, "Circularity gate  g_{WL}", 16,
            tex=r"Circularity gate $g_{\mathrm{WL}}$")
    d.arrow((348, 620), (369, 620), color=TEAL, dash=True)
    d.box(369, 595, 147, 50, ("FCFFFD", "EAF8F4", "459D8B"), dash=True)
    d.label(442.5, 610, 141, "Closed-form", 16, color=TEAL)
    d.label(442.5, 631, 141, "WL-DA", 17, bold=True, color=TEAL)
    d.arrow((226, 645), (226, 675), color=TEAL)
    d.label(254, 659, 48, "η̄_{DA}", 15, tex=r"$\bar\eta_{\mathrm{DA}}$", color=TEAL)
    d.arrow((325, 645), (325, 659), (403, 659), (403, 675), color=TEAL, radius=3)
    d.label(445, 659, 71, "ΔŜ_{WL}", 15, tex=r"$\Delta\hat S_{\mathrm{WL}}$", color=TEAL)
    d.group = "Wideband operator and zero-initialized output"
    d.box(137, 675, 211, 60, IRIS, shadow=True)
    d.label(242.5, 693, 219, "Wideband operator", 17, bold=True)
    d.label(242.5, 717, 219, "Transformer (64 probes)", 16)
    d.arrow((348, 705), (369, 705))
    d.box(369, 675, 147, 60, IRIS, shadow=True)
    d.label(442.5, 693, 147, "21-d MLP", 17.5, bold=True)
    d.label(442.5, 717, 147, "Zero-init output", 16)
    d.arrow((516, 705), (566, 705))
    d.label(541, 685, 53, "ΔS_{θ}", 16, tex=r"$\Delta S_\theta$")
    d.op(578, 705, "×")
    d.arrow((578, 693), (578, 552))
    d.arrow((578, 733), (578, 717))
    d.label(578, 747, 135, "g_{frame} g_{sym}", 16, tex=r"$g_{\mathrm{frame}}\,g_{\mathrm{sym}}$")
    d.group = "Detached uncertainty heads"
    d.path((176, 735), (176, 759), (234, 759), lw=1.5, color=SUB, dash=True, radius=4)
    d.path((443, 735), (443, 745), (234, 745), (234, 759), lw=1.5, color=SUB, dash=True, radius=3)
    d.circle(234, 759, 2.6, SUB)
    d.arrow((234, 759), (265, 759), lw=1.5, color=SUB, dash=True)
    d.label(290, 759, 49, "sg[·]", 17, tex=r"$\mathrm{sg}[\cdot]$")
    d.arrow((315, 759), (345, 759), lw=1.5, color=SUB, dash=True)
    d.label(434, 759, 192, "Uncertainty  σ̂_{ch}, σ̂_{sym}", 15.5,
            tex=r"Uncertainty $\hat\sigma_{\mathrm{ch}},\hat\sigma_{\mathrm{sym}}$", color=SUB)


def refiner(d):
    d.group = "Stage 1B title"
    d.label(680, 484, 634, "(c)   Stage 1B    Controllable refinement and rank-24 α-LoRA",
            21, tex=r"(c)\quad Stage 1B\quad Controllable refinement and rank-24 $\alpha$-LoRA",
            color=GOLD, bold=True, align="left")
    d.group = "Exact distortion bypass"
    d.label(696, 610, 38, "z_{0}", 20, tex=r"$\mathbf z_0$")
    d.path((713, 610), (728, 610))
    d.arrow((728, 610), (728, 544), (938, 544), (938, 598), radius=6)
    d.label(833, 525, 205, "Exact bypass at α = 0", 16.4,
            tex=r"Exact bypass at $\alpha=0$", bold=True)
    d.label(833, 562, 181, "(1−α)z_{0}", 17, tex=r"$(1-\alpha)\mathbf z_0$", color=SUB)
    d.arrow((728, 610), (728, 676), (750, 676), radius=6)
    d.circle(728, 610, 3.6, WIRE)
    d.group = "Perceptual endpoint"
    d.box(750, 632, 168, 88, HONEY, shadow=True)
    d.label(834, 650, 166, "DirectRefiner", 17.5, bold=True)
    d.label(834, 670, 166, "1 pass", 16, color=GOLD)
    d.path((763, 684), (905, 684), color=HONEY[2], lw=1)
    d.label(834, 702, 168, "or 2-step Flow", 16.5)
    d.arrow((834, 743), (834, 720), color=GOLD)
    d.label(834, 759, 296, "Flow inputs   C_{op}, γ̂_{est}, σ̂_{ch}, k", 16.5,
            tex=r"Flow inputs \ $\mathbf C_{\mathrm{op}},\,\hat\gamma_{\mathrm{est}},\,\hat\sigma_{\mathrm{ch}},\,k$",
            color=SUB)
    d.arrow((918, 676), (938, 676), (938, 622), radius=5)
    d.label(922, 609, 110, "α z_{perc}", 17, tex=r"$\alpha\mathbf z_{\mathrm{perc}}$",
            align="right", color=GOLD)
    d.op(938, 610)
    d.group = "Decoder projection"
    d.path((950, 610), (1018, 610))
    d.label(982, 591, 69, "z_{dec}(α)", 16.5, tex=r"$\mathbf z_{\mathrm{dec}}(\alpha)$")
    d.arrow((1018, 610), (1018, 548), (1042, 548), radius=6)
    d.arrow((1018, 610), (1018, 684), (1042, 684), radius=6)
    d.circle(1018, 610, 3.6, WIRE)
    d.arrow((1239, 548), (1262, 548), (1262, 598), radius=6)
    d.arrow((1239, 684), (1262, 684), (1262, 622), radius=6)
    d.op(1262, 610)
    d.arrow((1274, 610), (1304, 610))
    d.label(1292, 587, 53, "x̂(α)", 17.6, tex=r"$\hat{\mathbf x}(\alpha)$")
    d.group = "Frozen Swin projection"
    d.box(1042, 516, 197, 64, SLATE, shadow=True)
    d.lock(1065, 548, 1.25)
    d.label(1156, 538, 156, "Frozen base W_{0}", 17, tex=r"Frozen base $\mathbf W_0$", bold=True)
    d.label(1156, 559, 154, "Swin decoder", 16, color=SUB)
    d.group = "Trainable low-rank update"
    d.box(1042, 616, 197, 136, HONEY, shadow=True)
    d.label(1140.5, 637, 196, "Rank-24 LoRA", 17.5, bold=True, color=GOLD)
    for x, sign, letter, dim in [(1054, 1, "A", "d × 24"), (1227, -1, "B", "24 × d")]:
        pts = [(x, 651), (x+sign*49, 668), (x+sign*49, 700), (x, 717)]
        d.add("poly", points=pts, fill=IRIS[0], end=IRIS[1], stroke=IRIS[2], lw=1.35)
        d.label(x+sign*23, 684, 41, letter, 19, tex=rf"$\mathbf{{{letter}}}$", color=PURPLE)
        d.label(x+sign*26, 733, 68, dim, 15, tex="$"+dim.replace("×", r"\times")+"$")
    d.arrow((1103, 684), (1122.5, 684))
    d.circle(1140.5, 684, 18, stroke=WIRE, lw=1.65)
    d.label(1140.5, 684, 36, "×α", 16, tex=r"$\times\alpha$")
    d.arrow((1158.5, 684), (1178, 684))
    d.label(1140.5, 733, 68, "B_{0} = 0", 15, tex=r"$\mathbf B_0{=}0$", color=GOLD)


def make_scene(res):
    d = Drawing()
    key(d)
    photos(d)
    backbone(d, True)
    backbone(d, False)
    frame(d, res["learned_probe_geometry"])
    channel(d)
    receiver(d)
    d.path((5, 460), (1315, 460), color=RULE, lw=1.5)
    d.path((662, 471), (662, 772), color=RULE, lw=1.25)
    frontend(d)
    refiner(d)
    return dict(width=WIDTH, height=HEIGHT, assets=str(FIG / "assets"), items=d.items)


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
        text = item["tex"] or item["text"].replace("%", r"\%")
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
% Compile from figures/ with the three original images in assets/.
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
    the three photographs, which use image IDs rather than absolute positions.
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
        (td / "assets").symlink_to(FIG / "assets", target_is_directory=True)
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
