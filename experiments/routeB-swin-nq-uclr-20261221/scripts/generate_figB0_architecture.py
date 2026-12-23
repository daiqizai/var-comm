#!/usr/bin/env python3
"""Rebuild the Route B system diagram from the two checked-in Kodak crops.

Run with Python 3.10+ from any directory. Tectonic compiles the standalone
TikZ. The native PowerPoint and diagrams.net writers share the drawing with
TikZ, including the sampled curves and constellation points. All lengths in
the drawing are in tenths of a millimetre, measured from the top left.
"""
from __future__ import annotations

import base64
import cmath
from dataclasses import dataclass
import hashlib
import html
import itertools
import io
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parents[3]
PAPER = ROOT / "paper/routeB_swin_nq_uclr_tccn/figures"
RESULTS = ROOT / "results/routeB_swin_nq_uclr_20261221/figures"
NAME = "figB0_system_architecture"
CROPS = {
    "kodim23_sq_src.png": "b74e469e798a04780b645c0a00ff0bcd74b3c8244099d4fc42741d71e35d5f94",
    "kodim23_sq_rec.png": "4a6b1d3a9501c3e61ac5f76c7730129c4a043de464df6ece0eb7edc0c6944bf8",
}
W, H = 2420, 1120
NAVY, BLUE, RED = "0F4D92", "3775BA", "B64342"
INK, SLATE, MUTED = "19232D", "525E69", "96A6B6"
RULE, PALE, GREY, WHITE = "CBD5E1", "E9EEF3", "F1F5F9", "FFFFFF"
POINT = 25.4 * 10 / 72.27
XY = tuple[float, float]


@dataclass
class Item:
    group: str
    kind: str
    points: list[XY]
    fill: str = ""
    stroke: str = ""
    width: float = 0
    radius: float = 0
    opacity: float = 1
    dashed: bool = False
    arrow: bool = False
    tex: str = ""
    native: str = ""
    size: float = 0
    bold: bool = False
    align: str = "center"


class Drawing:
    def __init__(self):
        self.items = []
        self.group = "Panel dividers"

    def add(self, kind, points, **kwargs):
        self.items.append(Item(self.group, kind, points, **kwargs))

    def label(self, x, y, tex, size=29, color=INK, native=None, align="center", bold=False):
        # Native strings use _{...} and ^{...} for editable sub/superscript runs.
        if native is None:
            native = tex.replace(r"\&", "&").replace("--", "–").replace(r"\%", "%")
            assert "$" not in native and "\\" not in native, tex
        self.add("text", [(x, y)], fill=color, tex=tex, native=native, size=size,
                 align=align, bold=bold)

    def box(self, x, y, w, h, fill="", stroke="", width=1.5, radius=0, opacity=1):
        self.add("rect", [(x, y), (w, h)], fill=fill, stroke=stroke, width=width,
                 radius=radius, opacity=opacity)

    def dot(self, x, y, r, fill, stroke="", width=1.5, opacity=1):
        self.add("dot", [(x, y)], fill=fill, stroke=stroke, width=width,
                 radius=r, opacity=opacity)

    def line(self, points, color=SLATE, width=2, *, dash=False, arrow=False, radius=0):
        self.add("line", points, stroke=color, width=width, dashed=dash,
                 arrow=arrow, radius=radius)

    def arrow(self, x1, y1, x2, y2, color=INK, width=3):
        self.line([(x1, y1), (x2, y2)], color, width, arrow=True)

    def poly(self, points, fill, stroke="", width=1.5, opacity=1):
        self.add("polygon", points, fill=fill, stroke=stroke, width=width, opacity=opacity)

    def heading(self, x, y, text, size=35):
        self.label(x, y, text, size, bold=True, align="left")


def channel_db(s):
    """Illustrative four-tap channel, sampled at zero-based subband s."""
    taps = (.2738-1.0841j, -.9625+.3056j, -.0165-.2215j, .5032+.4490j)
    h = sum(t * cmath.exp(-2j * math.pi * s * i / 16) for i, t in enumerate(taps))
    return 10 * math.log10(abs(h)**2 / sum(abs(t)**2 for t in taps))


GAINS = [channel_db(s) for s in range(16)]
ORDER = sorted(range(16), key=GAINS.__getitem__, reverse=True)


def pam(b):
    levels = 1 << b
    return [(2*m - (levels-1)) / math.sqrt(2*(levels**2-1)/3) for m in range(levels)]


def example_loading():
    """One reproducible illustrative SC-PBA frame, not a benchmark measurement."""
    # Compute the paper's uniform-prior lookup only at the needed grid points.
    # Of the 512 source midpoints, those in bin m have mean c_m and
    # variance (1/L² - 1/512²)/3, so the within-bin average is analytic.
    noise = [(i/10, math.exp(-.5*(i/10)**2)) for i in range(-45, 46)]
    mass = sum(w for _, w in noise)

    def distortion(db, b):
        a = pam(b)
        n0 = 10**(-db/10)
        centers = [(2*i+1)/len(a)-1 for i in range(len(a))]
        total = 0
        for tx, true in zip(a, centers):
            for z, w in noise:
                y = tx + z*math.sqrt(n0/2)
                p = [math.exp(-(y-amp)**2/n0) for amp in a]
                mean = sum(prob*c for prob, c in zip(p, centers))/sum(p)
                total += w*(true-mean)**2
        return total/(len(a)*mass) + (1/len(a)**2-1/512**2)/3

    # Descending relative variances, paired with descending gains (Prop. 1).
    weights = [2, 1.9, 1.8, 1.7, 1.1, 1.05, 1, .95, .9, .85, .8, .75, .45, .35, .25, .15]
    upgrades = []
    for w, s in zip(weights, ORDER):
        db = 8 + GAINS[s]
        lo = math.floor(5*db)/5
        frac = 5*(db-lo)
        costs = [(1-frac)*distortion(lo, b) + frac*distortion(lo+.2, b) for b in range(1, 5)]
        for b in range(3):
            upgrades.append((w*(costs[b]-costs[b+1]), s, b))
    # Four bits/slot, including eight QPSK header slots per subband.
    bits = [2]*16
    k_up = (4096*4 - 32*8 - 32*248)//(2*248)
    for _, s, b in sorted(upgrades, reverse=True)[:k_up]:
        assert bits[s] == 2*(b+1)
        bits[s] += 2
    assert 248*sum(bits) + 32*8 == 16128
    return bits


BITS = example_loading()


def spectrum(d, x, y, w, h, markers=False):
    def pos(s):
        return x + s * w / 15, y + h * (3.8 - channel_db(s)) / 15.9

    curve = [pos(i / 12) for i in range(181)]
    d.poly([(x, y+h)] + curve + [(x+w, y+h)], GREY)
    d.line(curve, SLATE if markers else NAVY, 2.7)
    if markers:
        for s in range(16):
            d.dot(*pos(s), 6, {2: RED, 4: SLATE, 6: NAVY}[BITS[s]], WHITE, 1.8)


def stages(d, cy, tx):
    """Oblique slabs. S4 has 10 depth slices to illustrate k=32 of 320."""
    for stage, (x, w, h, n, dx) in enumerate(
        [(245, 47, 172, 2, 9), (312, 40, 132, 3, 10),
         (385, 34, 95, 4, 10), (463, 30, 64, 10, 6.3)], 1
    ):
        dy = dx * .62
        for j in reversed(range(n)):
            left = x + dx * j
            top = cy - h/2 + (n-1)*dy/2 - dy*j
            masked = tx and stage == 4 and j > 0
            front, edge = ("DCE3EC", "ABBACB") if masked else ("A7C7E8", NAVY)
            if stage == 4 and j == 0:
                front = NAVY
            # A gridded feature plane, with the occluded parts visible through it.
            p = [(left, top), (left+w, top+10), (left+w, top+h+10), (left, top+h)]
            d.poly(p, front, edge, 1.7, .90 if stage == 4 else .62)
            for k in range(1, 5):
                f = k / 5
                d.line([(left, top+h*f), (left+w, top+h*f+10)],
                       "88ABD0" if stage == 4 and not masked else edge, .75)
            if not masked:
                for k in (1/3, 2/3):
                    d.line([(left+w*k, top+10*k), (left+w*k, top+10*k+h)],
                           "88ABD0" if stage == 4 else edge, .75)
        d.label(x+(w+(n-1)*dx)/2, cy + (-121 if tx else 130), f"S{stage}", 26, SLATE)


def mini_router(d, x, y):
    for i, j in enumerate((2, 0, 3, 1)):
        pts = [(x-63+42*i, y-23), (x-63+42*j, y+23)]
        c = (NAVY, BLUE, MUTED, RED)[i]
        d.line(pts, WHITE, 8)
        d.line(pts, c, 3, dash=i == 3)
    for i, j in enumerate((2, 0, 3, 1)):
        c = (NAVY, BLUE, MUTED, RED)[i]
        d.box(x-79+42*i, y-30, 32, 13, c)
        d.dot(x-63+42*j, y+23, 7.5, c, WHITE)


def transceiver(d):
    t = d.label
    d.group = "a · SwinJSCC"
    d.heading(16, 33, "(a) Symmetric Digital Semantic Transceiver (Swin-NQ + UCLR + SC-PBA)", 36)
    for tx, y, title, asset in [(True, 266, "Transmitter", "src"),
                                 (False, 865, "Receiver", "rec")]:
        ty = 103 if tx else 1049
        d.group = "a · " + title
        t(16, ty, title, 32, NAVY, align="left")
        if tx:
            d.arrow(195, ty, 225, ty, NAVY)
        else:
            d.arrow(198, ty, 159, ty, NAVY)
        d.add("image", [(16, y-90), (180, 180)], native=f"kodim23_sq_{asset}.png")
        t(106, 148 if tx else 997, r"$\mathbf{x}$" if tx else r"$\hat{\mathbf{x}}$",
          36, INK, "x" if tx else "x̂")
        t(396, ty, "SwinJSCC " + ("encoder" if tx else "decoder"), 32)
        stages(d, y-4, tx)
        for left, right in [(206, 235), (557, 578), (799, 828), (1049, 1079)]:
            d.arrow(left if tx else right, y, right if tx else left, y)
        for x in [586, 835] + ([] if tx else [1086]):
            d.box(x, y-90, 206 if x != 1086 else 218, 180, GREY, radius=8)
        for cx, name, desc in [
            (689, "Swin-NQ", "Slicer (b)") if tx else (689, "2-step UCLR", "Refiner (d)"),
            (938, "SC-PBA", "Scheduler (c)") if tx else (938, "1D soft posterior", "Bridge (d)"),
            (1195, "OFDM frame", "") if tx else (1195, "Walsh--Hadamard", r"ML \& un-routing"),
        ]:
            t(cx, ty if tx else 1003, name, 27 if not tx and cx != 689 else 31, INK)
            if desc:
                t(cx, 146 if tx else 1050, desc, 26, NAVY)
        my = 486 if tx else 654
        d.box(267, my-20, 136, 40, WHITE, RULE, 1.7, 20)
        t(335, my, "ModNet", 25, SLATE)
        d.arrow(335, 528 if tx else 612, 335, 510 if tx else 630, SLATE, 2.3)
    t(106, 398, r"$3\times H\times W$", 31, INK, "3 × H × W")
    t(389, 397, r"$\mathbf{Z}_{\mathrm{clean}}:\ 320\times\frac{H}{16}\times\frac{W}{16}$",
      30, INK, "Z_{clean}  320 × H/16 × W/16")
    d.box(22, 436, 20, 20, NAVY)
    t(55, 446, r"Active $k$", 26, SLATE, "Active k", align="left")
    d.box(195, 436, 20, 20, "DCE3EC")
    t(227, 446, r"Masked $320-k$ (70--95\%)", 26, SLATE, "Masked 320 − k (70–95%)", align="left")

    d.group = "a · Slicer and scheduler"
    # Quantizer staircase, and four crossed routing links.
    d.line([(619, 247), (757, 191)], RULE, 2, dash=True)
    steps = [(619, 246)]
    for j in range(4):
        steps.append((619+35*(j+1), 246-17*j))
        if j < 3:
            steps.append((619+35*(j+1), 246-17*(j+1)))
    d.line(steps, NAVY, 3.6)
    d.dot(705, 212, 6.5, RED, WHITE, 1.5)
    t(689, 286, r"$v{=}\tfrac12(\tanh u{+}1)$", 27, INK, "v = ½(tanh u + 1)")
    t(689, 329, r"$k_4=\lfloor 16v\rfloor$", 33, INK, "k_{4} = ⌊16v⌋")
    t(685, 398, r"$k_b=k_4\gg(4-b)$", 28, NAVY, "k_{b} = k_{4} ≫ (4 − b)")
    t(689, 447, r"$v\in[0,1)$", 29, SLATE, "v ∈ [0, 1)")
    mini_router(d, 938, 222)
    t(938, 284, "0-param", 28)
    t(938, 328, r"$w_i^{\mathrm{var}}(\mathbf{U})$", 33, INK, "w_{i}^{var}(U)")
    t(894, 398, r"$\pi^\star,\ \{b_g^\star\}$", 31, NAVY, "π^{⋆}, {b_{g}^{⋆}}")

    d.group = "a · Frame and noisy control"
    t(1195, 146, r"$16\times256\ (k{=}32)$", 26, SLATE, "16 × 256  (k = 32)")
    # Last column marks 8 punctured slots per subband. Other columns aggregate
    # payload slots for readability. The three fills repeat panel (c).
    for s, bits in enumerate(BITS):
        for j in range(8):
            d.box(1086+j*25.5, 176+s*11.3, 23.8, 9.5, {6: NAVY, 4: BLUE, 2: PALE}[bits])
        d.box(1291, 176+s*11.3, 13, 9.5, RED)
    d.line([(1116, 365), (1116, 400), (978, 400), (978, 729),
            (1116, 729), (1116, 766)], NAVY, 3.4, arrow=True, radius=17)
    d.line([(1298, 365), (1298, 766)], RED, 3.4, dash=True, arrow=True)
    t(1137, 445, "16-subband multipath", 28)
    t(1137, 483, "OFDM", 28)
    spectrum(d, 1009, 511, 256, 51)
    t(1137, 597, r"$y_{s,\ell}=h_s\,s_{s,\ell}+w_{s,\ell}$", 32, INK,
      "y_{s,ℓ} = h_{s} s_{s,ℓ} + w_{s,ℓ}")
    t(1137, 654, "Noisy RM(1,4) QPSK", 28, RED)
    t(1137, 698, r"$[16,5,d_{\min}=8]$", 29, RED, "[16, 5, d_{min} = 8]")

    d.group = "a · Shared configuration"
    for a, b in [(16, 93), (577, 592), (928, 957)]:
        d.line([(a, 570), (b, 570)], RULE, 2, dash=True)
    d.box(105, 528, 460, 84, GREY, radius=36)
    t(335, 550, r"Target CBR $k/1536$ \quad Mask $\mathbf{M}_k$", 28, NAVY,
      "Target CBR k/1536     Mask M_{k}")
    t(335, 590, r"$k\in\{16,32,64,96\}$", 30, INK, "k ∈ {16, 32, 64, 96}")
    d.box(604, 535, 312, 70, GREY, radius=34)
    t(760, 570, r"Estimated CSI $\hat{h}_s\;(\hat{\gamma}_s)$", 28, NAVY, "Estimated CSI ĥ_{s} (γ̂_{s})")
    d.arrow(860, 527, 860, 432, SLATE, 2.5)
    d.arrow(860, 614, 860, 762, SLATE, 2.5)
    d.line([(492, 619), (492, 654), (661, 654), (661, 695)],
           SLATE, 2.5, arrow=True, radius=9)

    d.group = "a · Demapping and reconstruction"
    t(1195, 815, r"$\hat{\pi}^{-1},\ \{\hat b_g\}$", 34, INK, "π̂^{−1}, {b̂_{g}}")
    # Walsh sign pattern (8 representative columns of the 16-chip code).
    for i in range(4):
        for j in range(8):
            d.box(1113+21*j, 851+20*i, 18, 17, NAVY if (i & j).bit_count() % 2 == 0 else RULE)
    t(938, 814, r"$\tilde{\mu}_c,\ \sigma_{\mathrm{tot}}$", 36, INK, "μ̃_{c}, σ_{tot}")
    t(938, 866, r"$\mathcal{O}(\sqrt{M})$", 31, NAVY, "O(√M)")
    t(938, 919, "per axis", 27, SLATE)
    t(689, 724, r"$(\mathbf{Z}^{(0)},\boldsymbol{\Sigma}_{\mathrm{map}},\mathbf{M}_k)$",
      31, NAVY, "(Z^{(0)}, Σ_{map}, M_{k})")
    t(689, 816, "320 channels", 28)
    t(689, 866, r"$N=2$ shared", 28, INK, "N = 2 shared")
    t(689, 918, "AdaLN-Zero", 28, NAVY)
    t(392, 724, r"$\mathbf{Z}_{\mathrm{ref}}=\mathbf{Z}^{(2)}$", 34, NAVY, "Z_{ref} = Z^{(2)}")
    t(111, 657, "Full system (G)", 25, SLATE)
    t(106, 700, "37.55 ms", 31)
    t(106, 741, r"$>26$ fps", 28, SLATE, ">26 fps")
    t(16, 1092, r"A800, $256\times256$, batch size 1", 24, SLATE, "A800, 256 × 256, batch size 1", align="left")


V = (.68, .34)
K4 = tuple(math.floor(16 * v) for v in V)


def constellation(d, b, cx, cy):
    tx, tq = (k >> (4-b) for k in K4)
    scale = 46.5
    levels = pam(b)
    # Separate affine maps for normalized PAM levels and unit-cube addresses.
    def point(i, q):
        return cx + levels[i]*scale, cy - levels[q]*scale

    sx, sy = point(tx, tq)
    d.line([(cx-64, cy), (cx+64, cy)], MUTED, 1.15, dash=True)
    d.line([(cx, cy-65), (cx, cy+65)], MUTED, 1.15, dash=True)
    d.line([(cx, sy), (sx, sy), (sx, cy)], BLUE, 1.35, dash=True)
    for i in range(2**b):
        for q in range(2**b):
            if (i, q) != (tx, tq):
                d.dot(*point(i, q), (6.9, 5.3, 3.6, 2.04)[b-1], NAVY, opacity=.24)
    rng = random.Random(901+b)
    for _ in range(72):
        d.dot(sx+rng.gauss(0, 9.5), sy+rng.gauss(0, 9.5), 1.85, SLATE, opacity=.41)
    r = (7.0, 5.5, 4.4, 3.1)[b-1]
    d.dot(sx, sy, r+2.6, WHITE, NAVY, 1.75)
    d.dot(sx, sy, r, NAVY)


def nested_qam(d):
    d.group = "b · Dyadic cells"
    t = d.label
    d.heading(1354, 33, "(b) Dyadic Prefix-Nested Square-QAM (Swin-NQ)")
    t(1374, 86, r"$(v_I,v_Q)=(0.68,0.34)\quad k_4=(10,5)$", 28, INK,
      "(v_{I}, v_{Q}) = (0.68, 0.34)     k_{4} = (10, 5)", align="left")
    x, y, side = 1392, 122, 192
    for j in range(1, 16):
        a = side*j/16
        color, width = (MUTED, 1.6) if j == 8 else (RULE, 1)
        d.line([(x+a, y), (x+a, y+side)], color, width)
        d.line([(x, y+a), (x+side, y+a)], color, width)
    d.box(x, y, side, side, stroke=MUTED)
    for b, c in enumerate(("799FC5", BLUE, NAVY, RED), 1):
        u, q = (k >> (4-b) for k in K4)
        w = side / (2**b)
        d.box(x+u*w, y+side-(q+1)*w, w, w, c, c, 2.6, opacity=.11+.075*b)
    d.dot(x+V[0]*side, y+(1-V[1])*side, 4.8, INK, WHITE, 1.5)
    for i, val in enumerate(["−1", "1"]):
        s = "$-1$" if i == 0 else "$1$"
        t(x+side*i, 338, s, 24, SLATE, val)
        t(1367, y+side*(1-i), s, 24, SLATE, val)
    t(x+side/2, 338, "I", 24, SLATE)
    t(1367, y+side/2, "Q", 24, SLATE)
    d.group = "b · Natural binary prefixes"
    for xx, name in [(1622, "b"), (1683, "I"), (1774, "Q")]:
        t(xx, 137, name, 25, SLATE)
    d.line([(1608, 161), (1819, 161)], RULE, 1.7)
    for b in range(1, 5):
        yy = 143+43*b
        t(1622, yy, str(b), 27, INK)
        for cx, k in zip([1683, 1774], K4):
            for j, bit in enumerate(f"{k:04b}"):
                t(cx+(j-1.5)*15.5, yy, bit, 27, NAVY if j < b else "BDC7D1", bold=j < b)
            t(cx+37, yy+8, "2", 17, SLATE)
    for b, name in enumerate(("QPSK", "16-QAM", "64-QAM", "256-QAM"), 1):
        d.group = f"b · {4**b}-point grid and received samples"
        cx = 1900+144*(b-1)
        t(cx, 115, name, 27)
        constellation(d, b, cx, 206)
        t(cx, 300, f"{2*b} bits", 26, SLATE)
    d.group = "b · Constellation legend"
    d.dot(1926, 75, 8, WHITE, NAVY, 1.7)
    d.dot(1926, 75, 4.8, NAVY)
    t(2011, 75, "TX symbol", 24, SLATE)
    for dx, dy in [(0, 0), (-5, 7), (7, 5), (2, -8), (-8, -4)]:
        d.dot(2141+dx, 75+dy, 3.4, SLATE, opacity=.55)
    t(2241, 75, "RX samples", 24, SLATE)
    t(2117, 344, r"Non-doubling STE \quad $\mathbb{E}[|s|^2]\leq1$ \quad $d_{\mathrm{grid}}=0.0$",
      25.5, INK, "Non-doubling STE     𝔼[|s|²] ≤ 1     d_{grid} = 0.0")


def routing(d):
    d.group = "c · Variance ranking and HLP pairing"
    t = d.label
    d.heading(1354, 412, r"(c) Zero-Parameter Variance Routing \& Top-K Loading (SC-PBA)", 33)
    origin, stride = 1577, 53
    xs = [origin + i*stride for i in range(16)]
    widths = [79, 79] + [44]*12 + [79, 79]
    ranks = [1550 + sum(widths[:i]) + w/2 for i, w in enumerate(widths)]
    t(1357, 468, "Block rank", 27, INK, align="left")
    t(1357, 504, r"$w_i^{\mathrm{var}}$  (Eq. 22)", 26, SLATE, "w_{i}^{var}   (Eq. 22)", align="left")
    t(1357, 552, r"HLP pairing $\pi^\star$", 27, NAVY, "HLP pairing π^{⋆}", align="left")
    t(1357, 586, r"Prop. 1, fixed $b$", 24, SLATE, "Prop. 1, fixed b", align="left")
    t(1357, 635, r"$|\hat h_s|^2$ (dB)", 28, INK, "|ĥ_{s}|² (dB)", align="left")
    t(1357, 691, "Bits / symbol", 26, SLATE, align="left")
    # Show representative high/middle/low links, in frequency order at RX.
    # White under-strokes keep the crossings legible at column width.
    spectrum(d, xs[0], 572, xs[-1]-xs[0], 84, markers=True)
    for rank, start, end in [(6, 503, 548), (9, 503, 552), (1, 505, 560), (0, 520, 561),
                             (14, 526, 566), (15, 505, 553)]:
        s = ORDER[rank]
        end_y = 572 + 84*(3.8-GAINS[s])/15.9
        c = NAVY if rank < 2 else RED if rank >= 14 else MUTED
        points = [(ranks[rank], 497), (ranks[rank], start), (xs[s], end), (xs[s], end_y-9)]
        d.line(points, WHITE, 7.7)
        d.line(points, c, 3.1 if c != MUTED else 2.2, dash=c == RED)
    for i, x in enumerate(xs):
        c = NAVY if i < 2 else RED if i >= 14 else PALE
        d.box(ranks[i]-widths[i]/2+2, 461, widths[i]-4, 38, c)
        if c == PALE:
            t(ranks[i], 480, str(i+1), 24, SLATE)
        else:
            t(ranks[i], 480, rf"$w_{{({i+1})}}$", 27, WHITE, f"w_{{({i+1})}}")
        z = {2: RED, 4: PALE, 6: NAVY}[BITS[i]]
        d.box(x-24, 670, 48, 38, z)
        t(x, 689, str(BITS[i]), 27, INK if z == PALE else WHITE)
    t(1357, 744, "PermOnly", 26, INK, align="left")
    t(1506, 744, "45-bit Lehmer", 26, SLATE, align="left")
    t(1715, 744, "Mixed Top-K", 26, INK, align="left")
    t(1888, 744, "80 bits", 26, SLATE, align="left")
    d.box(2004, 731, 10, 26, RED)
    t(2026, 744, "Punctured RM(1,4) QPSK", 26, RED, align="left")


def posterior(d):
    d.group = "d · Soft posterior and uncertainty"
    t = d.label
    d.heading(1354, 810, r"(d) Dual-Source 1D Soft Posterior \& 2-Step UCLR", 34)
    # Uniform prior, b=3. Plot likelihood on the PAM axis, then transform its
    # mean and variance into cell coordinates before labelling the statistics.
    levels = pam(3)
    y_obs, sigma = .22, .47
    scale = math.sqrt(42)/8
    def likelihood(a):
        return math.exp(-((a-y_obs)/sigma)**2)
    masses = [likelihood(a) for a in levels]
    mean = sum(a*scale*p for a, p in zip(levels, masses))/sum(masses)
    std = math.sqrt(sum((a*scale-mean)**2*p for a, p in zip(levels, masses))/sum(masses))
    def px(a):
        return 1529+133*a

    base = 993
    mid = px(mean/scale)
    width = 133*std/scale
    for xx in [mid-width, mid+width]:
        d.line([(xx, 888), (xx, base)], RULE, 1.6, dash=True)
    d.line([(mid-width, 895), (mid+width, 895)], BLUE, 2.2)
    t(mid, 866, r"$\sqrt{v_{\mathrm{post}}}$", 26, NAVY, "√v_{post}")
    samples = [(px(i/100), base-80*likelihood(i/100)) for i in range(-128, 129)]
    d.poly(samples, GREY)
    d.line(samples, NAVY, 3)
    d.line([(1357, base), (1706, base)], SLATE, 1.7)
    for k, a in enumerate(levels):
        xx = px(a)
        height = 80*likelihood(a)
        d.line([(xx, base), (xx, base-height)], BLUE, 3.2)
        d.dot(xx, base-height, 5.2, NAVY, WHITE)
    d.line([(mid, 906), (mid, base+10)], RED, 2, dash=True)
    d.dot(mid, base+1, 4.8, RED)
    t(mid, 1021, r"$\tilde{\mu}_c$", 28, RED, "μ̃_{c}")
    t(1649, 917, r"$\tilde y$", 30, NAVY, "ỹ")
    d.line([(1629, 911), (mid+12, 905)], NAVY, 1.5)
    a, b = (px(v) for v in levels[0:2])
    d.line([(a, 965), (a, 952), (b, 952), (b, 965)], SLATE, 1.8)
    t(1410, 920, "One bin", 25, SLATE)
    t(1661, 1020, "8-PAM", 24, SLATE)
    t(1542, 1073, r"$\sigma_{\mathrm{tot}}=\sqrt{v_{\mathrm{post}}+\frac{1}{3\cdot 2^{2b}}+10^{-6}}$",
      29.5, INK, "σ_{tot} = √(v_{post} + 1/(3·2^{2b}) + 10^{−6})")

    d.group = "d · Shared Euler update"
    t(2064, 864, r"Shared weights \quad $N=2$ \quad Base UCLR 34.7 ms",
      27, SLATE, "Shared weights     N = 2     Base UCLR 34.7 ms")
    d.box(1748, 916, 153, 100, GREY, radius=7)
    t(1825, 944, r"$[\mathbf{Z}^{(n)},\mathbf{Z}^{(0)},$", 29, INK, "[Z^{(n)}, Z^{(0)},")
    t(1825, 986, r"$\boldsymbol{\Sigma}_{\mathrm{map}},\mathbf{M}_k]$", 29, INK,
      "Σ_{map}, M_{k}]")
    d.arrow(1906, 966, 1935, 966)
    d.box(1941, 916, 73, 100, NAVY, radius=6)
    t(1977, 966, r"$1\!\times\!1$", 28, WHITE, "1×1")
    d.arrow(2021, 966, 2051, 966)
    for j in range(3, -1, -1):
        d.box(2057+j*6, 912-j*6, 223, 109, GREY if not j else WHITE, MUTED, 1.4, 6)
    t(2168, 934, r"$4\times$ DWConv7", 26, INK, "4 × DWConv7")
    t(2168, 967, "W-MSA", 25)
    t(2168, 999, "AdaLN-Zero", 25, NAVY)
    d.arrow(2304, 966, 2331, 966)
    d.dot(2356, 966, 20, WHITE, INK, 2.5)
    d.line([(2345, 966), (2367, 966)], INK, 2.6)
    d.line([(2356, 955), (2356, 977)], INK, 2.6)
    d.line([(1824, 1021), (1824, 1044), (2356, 1044), (2356, 991)],
           NAVY, 2.6, arrow=True, radius=5)
    t(2080, 1084, r"Euler update \quad $\mathbf{Z}^{(n+1)}=\mathbf{Z}^{(n)}+\frac{1}{N}\mathcal{F}_\theta$",
      29, INK, "Euler update    Z^{(n+1)} = Z^{(n)} + F_{θ}/N")


def build():
    d = Drawing()
    d.line([(1330, 13), (1330, 1106)], RULE, .55*POINT)
    for y in [375, 775]:
        d.line([(1354, y), (2404, y)], RULE, .55*POINT)
    transceiver(d)
    nested_qam(d)
    routing(d)
    posterior(d)
    return d.items


def tikz(items, path):
    def loc(xy):
        return f"({xy[0]:.5f},{xy[1]:.5f})"

    def pt(n):
        return f"{n/POINT:.4f}pt"

    lines = [r"""% Generated by generate_figB0_architecture.py. Compile next to assets/.
\documentclass[tikz,border=0pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{amsmath,tgheros,newtxmath}
\renewcommand{\familydefault}{\sfdefault}
\usetikzlibrary{arrows.meta}"""]
    for c in sorted({c for a in items for c in [a.fill, a.stroke] if c}):
        lines.append(rf"\definecolor{{C{c}}}{{HTML}}{{{c}}}")
    lines.extend([r"\begin{document}",
                  r"\begin{tikzpicture}[x=.1mm,y=-.1mm,inner sep=0,outer sep=0,line join=round]",
                  rf"\path[use as bounding box,fill=white] (0,0) rectangle ({W},{H});"])
    last = None
    for a in items:
        if a.group != last:
            last = a.group
            lines.append("\n% " + a.group)
        pos = loc(a.points[0])
        if a.kind == "text":
            anchor = {"left": "west", "center": "center", "right": "east"}[a.align]
            font = rf"\fontsize{{{pt(a.size)}}}{{{pt(1.2*a.size)}}}\selectfont"
            if a.bold:
                font += r"\bfseries"
            lines.append(rf"\node[anchor={anchor},text=C{a.fill},font={{{font}}}] at {pos} {{{a.tex}}};")
            continue
        if a.kind == "image":
            w, h = a.points[1]
            lines.append(rf"\node[anchor=north west] at {pos} "
                         rf"{{\includegraphics[width={w/10}mm]{{assets/{a.native}}}}};")
            continue
        style = []
        if a.fill:
            style.append("fill=C"+a.fill)
        if a.opacity != 1:
            style.append(f"fill opacity={a.opacity:.3f}")
        if a.stroke:
            style.extend(["draw=C"+a.stroke, "line width="+pt(a.width)])
        if a.dashed:
            unit = max(4, a.width*3.5)
            style.append(f"dash pattern=on {pt(unit)} off {pt(unit*.75)}")
        if a.radius and a.kind != "dot":
            style.append(f"rounded corners={pt(a.radius)}")
        if a.arrow:
            style.append(r"-{Latex[length=1.35mm,width=1.10mm]}")
        if a.kind == "dot":
            geom = f"{pos} circle[radius={pt(a.radius)}]"
        elif a.kind == "rect":
            geom = f"{pos} rectangle ++{loc(a.points[1])}"
        else:
            geom = " -- ".join(map(loc, a.points))
            if a.kind == "polygon":
                geom += " -- cycle"
        lines.append(r"\path[" + ",".join(style) + "] " + geom + ";")
    lines.extend([r"\end{tikzpicture}", r"\end{document}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def executable(name):
    local = Path.home()/".local/bin"/name
    return str(local) if local.is_file() else shutil.which(name) or name


def compile_pdf(folder):
    env = dict(os.environ, SOURCE_DATE_EPOCH="1797292800")
    for flags in (["-C"], []):
        job = subprocess.run([executable("tectonic"), *flags, "--keep-logs", NAME+".tex"],
                             cwd=folder, env=env, text=True, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT)
        if not job.returncode:
            break
    if job.returncode:
        raise RuntimeError(job.stdout[-2500:])
    log = (folder/(NAME+".log")).read_text(errors="replace")
    errors = [s for s in log.splitlines() if "Missing character:" in s or "Overfull" in s]
    if errors:
        raise RuntimeError(errors)



def webfont(cff_data, family, glyphs):
    """Wrap the PDF's CFF subset in WOFF with its actual Unicode-to-glyph map."""
    from fontTools.cffLib import CFFFontSet
    from fontTools.fontBuilder import FontBuilder
    from fontTools.pens.boundsPen import BoundsPen
    from fontTools.ttLib import newTable
    builder = FontBuilder(1000, isTTF=False)
    font = builder.font
    font.sfntVersion = "OTTO"
    font.recalcTimestamp = False
    font["head"].created = font["head"].modified = 3880828800
    cff = CFFFontSet()
    cff.decompile(io.BytesIO(cff_data), font)
    top = cff[0]
    font["CFF "] = newTable("CFF ")
    font["CFF "].cff = cff
    builder.setupGlyphOrder(top.charset)
    builder.setupCharacterMap({uni: top.charset[gid] for uni, gid in glyphs.items()})
    metrics = {}
    for name in top.charset:
        glyph = top.CharStrings[name]
        pen = BoundsPen(None)
        glyph.draw(pen)
        metrics[name] = round(glyph.width), round(pen.bounds[0]) if pen.bounds else 0
    builder.setupHorizontalMetrics(metrics)
    builder.setupHorizontalHeader(ascent=900, descent=-300)
    builder.setupNameTable(dict(familyName=family, styleName="Regular", psName=family,
                                fullName=family, uniqueFontIdentifier=family))
    builder.setupOS2(sTypoAscender=900, sTypoDescender=-300, usWinAscent=1000, usWinDescent=300)
    builder.setupPost()
    font.flavor = "woff"
    buf = io.BytesIO()
    font.save(buf)
    return base64.b64encode(buf.getvalue()).decode()


def editable_svg(page):
    # PyMuPDF names all three optical sizes of NewTXMI alike. Use the text
    # trace to bind each run to the right subset while retaining live text.
    svg = page.get_svg_image(text_as_path=False)
    trace = page.get_texttrace()
    fonts = {f[3].split("+")[-1]: f[0] for f in page.get_fonts()}
    glyphs = {key: {} for key in fonts}
    for span in trace:
        for code, gid, *_ in span["chars"]:
            glyphs[span["font"]][code] = gid
    styles = []
    for key, xref in fonts.items():
        data = page.parent.extract_font(xref)[-1]
        src = webfont(data, "FigB0-"+key, glyphs[key])
        styles.append("@font-face{font-family:FigB0-"+key+";src:url(data:font/woff;base64,"
                      +src+") format('woff');font-weight:"
                      +("bold" if key.endswith("-Bold") else "normal")+";font-style:"
                      +("italic" if key.startswith("NewTXMI") else "normal")+"}")
    spans = iter(trace)

    def assign(match):
        span = next(spans)
        name = span["font"]
        fallback = "Arial,sans-serif" if name.startswith("TeXGyre") else "serif"
        text = re.sub(r'font-family="([^"]+)"', rf'font-family="FigB0-{name},\1,{fallback}"',
                      match[0])
        if not name.startswith("TeXGyre"):
            return text
        # The PDF positions words individually. Restore literal spaces so
        # headers and prose can also be searched or copied from the SVG.
        chars = iter(span["chars"])

        def spaces(run):
            xs, letters, right = [], [], None
            for x in run[2].split():
                code, _, (left, _), box = next(chars)
                if right is not None and left-right > .18*span["size"]:
                    xs.append(f"{float(x)-(left-right):.6f}")
                    letters.append(" ")
                xs.append(x)
                letters.append(chr(code))
                right = box[2]
            return run[1]+" ".join(xs)+'">'+html.escape("".join(letters))+"</tspan>"

        return re.sub(r'(<tspan [^>]*x=")([^"]+)">[^<]*</tspan>', spaces, text)

    svg, n = re.subn(r"<text [^>]*>.*?</text>", assign, svg, flags=re.S)
    assert len(trace) == n
    svg = re.sub(r'width="[^"]+" height="[^"]+"', 'width="242mm" height="112mm"', svg, count=1)
    svg = svg.replace(">", ">\n<style>"+"".join(styles)+"</style>", 1)
    ET.fromstring(svg)
    return svg


def render(folder):
    import pymupdf as fitz
    with fitz.open(folder/(NAME+".pdf")) as doc:
        assert len(doc) == 1
        p = doc[0]
        assert abs(p.rect.width - W*72/254) < .1 and abs(p.rect.height - H*72/254) < .1
        assert len(p.get_images()) == 2
        pix = p.get_pixmap(dpi=600, alpha=False)
        pix.save(str(folder/(NAME+".png")))
        svg = editable_svg(p)
        (folder/(NAME+".svg")).write_text(svg, encoding="utf-8")
        assert svg.count("<text ") > 90
        print(f"{pix.width} × {pix.height}, 600 dpi, {svg.count('<text ')} SVG text elements")



def runs(text):
    """Split a label into (text, script) runs without rasterizing math."""
    start = 0
    for m in re.finditer(r"([_^])\{([^{}]+)\}", text):
        if m.start() > start:
            yield text[start:m.start()], ""
        yield m[2], "sub" if m[1] == "_" else "sup"
        start = m.end()
    if start < len(text):
        yield text[start:], ""


def label_bounds(a):
    import pymupdf as fitz
    x, y = a.points[0]
    # Leave room for text edits. Shapes stay on the page even at the outer margins.
    size = a.size if "$" not in a.tex else a.size*.92
    length = sum(fitz.get_text_length(s, fontname="hebo" if a.bold else "helv",
                                      fontsize=size*(.73 if script else 1))
                 for s, script in runs(a.native))
    width = min(W-x if a.align == "left" else 2*min(x, W-x), 1.16*length + 16)
    if a.align == "center":
        x -= width/2
    return x, y-size*.67, width, size*1.34, size


def powerpoint(items, folder):
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.dml import MSO_LINE_DASH_STYLE
    from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
    from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
    from pptx.oxml.xmlchemy import OxmlElement
    from pptx.util import Pt

    prs = Presentation()
    prs.slide_width, prs.slide_height = 12192000, 6858000
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    shapes = slide.shapes
    shapes.turbo_add_enabled = True
    scale = prs.slide_width/W
    y0 = (prs.slide_height-H*scale)/2
    def u(v):
        return round(scale*v)

    def xy(point):
        x, y = point
        return u(x), round(y0+scale*y)

    def color(fill, rgb, alpha):
        if not rgb:
            fill.background()
            return
        fill.solid()
        fill.fore_color.rgb = RGBColor.from_string(rgb)
        if alpha < 1:
            elem = OxmlElement("a:alpha")
            elem.set("val", str(round(alpha*100000)))
            fill.fore_color._color._srgbClr.append(elem)

    def textbox(a):
        x, y, w, h, size = label_bounds(a)
        box = shapes.add_textbox(*xy((x, y)), u(w), u(h))
        tf = box.text_frame
        tf.margin_top = tf.margin_bottom = tf.margin_left = tf.margin_right = 0
        tf.word_wrap, tf.auto_size = False, MSO_AUTO_SIZE.NONE
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if a.align == "left" else PP_ALIGN.CENTER
        p.space_before = p.space_after = Pt(0)
        for s, script in runs(a.native):
            run = p.add_run()
            run.text = s
            run.font.name = "Arial"
            run.font.size = u(size)
            run.font.bold = a.bold
            run.font.color.rgb = RGBColor.from_string(a.fill)
            if script:
                run._r.get_or_add_rPr().set("baseline", "-22000" if script == "sub" else "30000")
        return box

    def add(a):
        if a.kind == "text":
            return textbox(a)
        if a.kind == "image":
            return shapes.add_picture(str(folder/"assets"/a.native), *xy(a.points[0]),
                                      *map(u, a.points[1]))
        x, y = a.points[0]
        if a.kind == "dot":
            shape = shapes.add_shape(MSO_SHAPE.OVAL, *xy((x-a.radius, y-a.radius)),
                                     u(2*a.radius), u(2*a.radius))
        elif a.kind == "rect":
            kind = MSO_SHAPE.ROUNDED_RECTANGLE if a.radius else MSO_SHAPE.RECTANGLE
            shape = shapes.add_shape(kind, *xy(a.points[0]), *map(u, a.points[1]))
            if a.radius:
                shape.adjustments[0] = a.radius/min(a.points[1])
        elif a.kind == "line" and len(a.points) == 2:
            shape = shapes.add_connector(MSO_CONNECTOR.STRAIGHT, *xy(a.points[0]), *xy(a.points[1]))
        else:
            builder = shapes.build_freeform(*xy(a.points[0]))
            builder.add_line_segments([xy(p) for p in a.points[1:]], close=a.kind == "polygon")
            shape = builder.convert_to_shape()
        if hasattr(shape, "fill"):
            color(shape.fill, a.fill, a.opacity)
        color(shape.line.fill, a.stroke, 1)
        if a.stroke:
            shape.line.width = u(a.width)
            if a.dashed:
                shape.line.dash_style = MSO_LINE_DASH_STYLE.DASH
            if a.arrow:
                tip = OxmlElement("a:tailEnd")
                tip.set("type", "triangle")
                shape.line._get_or_add_ln().append(tip)
        # Some Impress versions apply default theme shadows even with an empty effect list.
        shape.shadow.inherit = False
        for ref in shape._element.xpath("./p:style/a:effectRef"):
            ref.set("idx", "0")
        return shape

    for group, objects in itertools.groupby(items, key=lambda a: a.group):
        members = [add(a) for a in objects]
        shapes.add_group_shape(members).name = group
    # Normalize the timestamps stored by zipfile, including embedded images.
    temp = folder/"slide.pptx"
    prs.save(temp)
    path = folder/(NAME+".pptx")
    with zipfile.ZipFile(temp) as inp, zipfile.ZipFile(path, "w") as out:
        for info in inp.infolist():
            data = inp.read(info)
            info.date_time = (2026, 12, 23, 0, 0, 0)
            out.writestr(info, data)
    slide = Presentation(path).slides[0]
    assert sum(len(g.shapes) for g in slide.shapes) == len(items)


def polygon_stencil(points):
    """A diagrams.net vector stencil, encoded per mxStencil's inline format."""
    import urllib.parse
    import zlib
    xs, ys = zip(*points)
    x, y = min(xs), min(ys)
    w, h = max(xs)-x, max(ys)-y
    path = "".join(f'<{"line" if i else "move"} x="{a-x:.4f}" y="{b-y:.4f}"/>'
                   for i, (a, b) in enumerate(points))
    xml = (f'<shape w="{w}" h="{h}" aspect="variable" strokewidth="inherit">'
           f'<foreground><path>{path}<close/></path><fillstroke/></foreground></shape>')
    raw = zlib.compress(urllib.parse.quote(xml, safe="~()*!.'-").encode())[2:-4]
    return (x, y, w, h), base64.b64encode(raw).decode()


def drawio(items, folder):
    mx = ET.Element("mxfile", host="app.diagrams.net", compressed="false")
    diagram = ET.SubElement(mx, "diagram", name="Swin-NQ + UCLR + SC-PBA", id="figB0")
    model = ET.SubElement(diagram, "mxGraphModel", grid="0", page="1", pageScale="1",
                          pageWidth=str(W), pageHeight=str(H), background="#FFFFFF")
    root = ET.SubElement(model, "root")
    ET.SubElement(root, "mxCell", id="0")
    layers = {}
    for i, a in enumerate(items):
        if a.group not in layers:
            layer = str(len(layers)+1)
            ET.SubElement(root, "mxCell", id=layer, value=a.group, parent="0")
            layers[a.group] = layer
        cell = ET.SubElement(root, "mxCell", id=f"obj{i}", parent=layers[a.group])
        style = (f"strokeColor={'#'+a.stroke if a.stroke else 'none'};strokeWidth={a.width};"
                 f"fillColor={'#'+a.fill if a.fill else 'none'};fillOpacity={round(a.opacity*100)};")
        geom = ET.SubElement(cell, "mxGeometry", {"as": "geometry"})
        if a.kind == "line":
            cell.set("edge", "1")
            style += (f"edgeStyle=none;rounded={int(bool(a.radius))};dashed={int(a.dashed)};"
                      f"startArrow=none;endArrow={'block' if a.arrow else 'none'};endSize=10;")
            geom.set("relative", "1")
            for which, (x, y) in zip(("sourcePoint", "targetPoint"), (a.points[0], a.points[-1])):
                ET.SubElement(geom, "mxPoint", {"as": which}, x=str(x), y=str(y))
            if len(a.points) > 2:
                pts = ET.SubElement(geom, "Array", {"as": "points"})
                for x, y in a.points[1:-1]:
                    ET.SubElement(pts, "mxPoint", x=str(x), y=str(y))
        else:
            cell.set("vertex", "1")
            x, y = a.points[0]
            if a.kind == "text":
                x, y, w, h, size = label_bounds(a)
                style = (f"text;html=1;whiteSpace=nowrap;align={a.align};verticalAlign=middle;"
                         f"fontFamily=Arial;fontSize={size:.2f};fontColor=#{a.fill};"
                         f"fontStyle={int(a.bold)};spacing=0;strokeColor=none;fillColor=none;")
                cell.set("value", "".join(
                    f"<{sub}>{html.escape(txt)}</{sub}>" if sub else html.escape(txt)
                    for txt, sub in runs(a.native)).replace("  ", "&nbsp;&nbsp;"))
            elif a.kind == "dot":
                style += "shape=ellipse;perimeter=ellipsePerimeter;"
                x, y, w, h = x-a.radius, y-a.radius, 2*a.radius, 2*a.radius
            elif a.kind == "polygon":
                (x, y, w, h), encoded = polygon_stencil(a.points)
                style += f"shape=stencil({encoded});"
            else:
                w, h = a.points[1]
                if a.kind == "image":
                    image = base64.b64encode((folder/"assets"/a.native).read_bytes()).decode()
                    style = f"shape=image;imageAspect=0;image=data:image/png,{image};"
                elif a.radius:
                    style += f"rounded=1;absoluteArcSize=1;arcSize={a.radius*2};"
            for name, value in zip(("x", "y", "width", "height"), (x, y, w, h)):
                geom.set(name, f"{value:.5f}")
        cell.set("style", style)
    path = folder/(NAME+".drawio")
    ET.indent(mx, space="  ")
    ET.ElementTree(mx).write(path, encoding="utf-8", xml_declaration=True)
    assert len(ET.parse(path).findall(".//mxGeometry")) == len(items)


def main():
    items = build()
    if len(sys.argv) > 1 and sys.argv[1] == "--export":
        folder = Path(sys.argv[2])
        render(folder)
        powerpoint(items, folder)
        drawio(items, folder)
        return
    with tempfile.TemporaryDirectory(prefix="figB0-") as tmp:
        folder = Path(tmp)
        (folder/"assets").mkdir()
        for name, digest in CROPS.items():
            path = PAPER/"assets"/name
            assert not path.is_symlink() and hashlib.sha256(path.read_bytes()).hexdigest() == digest
            shutil.copy2(path, folder/"assets"/name)
        tikz(items, folder/(NAME+".tex"))
        compile_pdf(folder)
        subprocess.run([executable("uv"), "run", "--with", "pymupdf==2.3", "--with",
                        "python-pptx==1.0.2", "--with", "fonttools==4.63.0", "python3", str(Path(__file__).resolve()),
                        "--export", str(folder)], check=True, cwd=folder)
        for dest, exts in [(PAPER, ["tex", "pdf", "svg", "drawio", "pptx"]), (RESULTS, ["png", "pdf"])]:
            dest.mkdir(parents=True, exist_ok=True)
            for ext in exts:
                name = NAME+"."+ext
                shutil.copyfile(folder/name, dest/name)
                print((dest/name).relative_to(ROOT))


if __name__ == "__main__":
    main()
