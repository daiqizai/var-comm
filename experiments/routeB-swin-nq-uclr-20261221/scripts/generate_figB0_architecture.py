#!/usr/bin/env python3
"""Rebuild Fig. B0 (V4) from the four Kodak PNG assets in figures/assets.

Run with Python 3.10+, uv and Tectonic from any directory. The standalone
TikZ, native PowerPoint and diagrams.net writers share a scene, including the
sampled curves and constellation points. SVG and PNG come from the TikZ PDF.
Lengths are in tenths of a millimetre, measured from the top left.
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
    "roi_blind_amc.png": "58255adfc867bb907e4e20dee328dfab47119ddecfcef33991fe0fede85b102e",
    "roi_ours_scpba.png": "d93bb463f31fd0170767ce7f0bc76bffcf63ca4aab8cdb54457eb6dd9cdb5116",
}
W, H = 2440, 1220
GHOST = "F8FAFC"
NAVY, BLUE, RED = "0F4D92", "3775BA", "B64342"
INK, SLATE, MUTED = "19232D", "64748B", "94A3B8"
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

    def box(self, x, y, w, h, fill="", stroke="", width=1.5, radius=0, opacity=1, *, dash=False):
        self.add("rect", [(x, y), (w, h)], fill=fill, stroke=stroke, width=width,
                 radius=radius, opacity=opacity, dashed=dash)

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


def badge(d, x, y, text, radius=24):
    """Use vector circles even in the editable formats (no symbol-font dependency)."""
    d.dot(x, y, radius, NAVY)
    d.label(x, y, text, radius*(1.18 if len(text) == 1 else .94), WHITE, bold=True)


def mark(d, x, y, good):
    if good:
        d.line([(x-11, y), (x-3, y+8), (x+12, y-10)], NAVY, 5)
    else:
        for s in (-1, 1):
            d.line([(x-9, y-9*s), (x+9, y+9*s)], RED, 4.8)


def backbone(d, x, y, tx):
    d.box(x, y-65, 290, 130, GHOST, MUTED, 1.8, 10, dash=True)
    for i in (2, 1, 0):
        xx, yy = x+16+10*i, y-29-7*i
        d.poly([(xx, yy), (xx+33, yy+9), (xx+33, yy+72), (xx, yy+63)],
               PALE if not i else WHITE, MUTED, 1.7)
    t = d.label
    t(x+175, y-37, "SwinJSCC", 27, SLATE, bold=True)
    t(x+175, y, "Pretrained " + ("encoder" if tx else "decoder"), 22.5, SLATE)
    if tx:
        t(x+175, y+37, r"70--95\% dropped", 23, SLATE)
    else:
        t(x+175, y+37, "320 channels", 23, SLATE)


def module(d, left, right, y, number, title, size=30):
    d.group = f"a · {number} {title}"
    d.box(left, y-65, right-left, 130, WHITE, NAVY, 2.5, 10)
    badge(d, left+36, y-30, number)
    d.label(left+72, y-30, title, size, NAVY, bold=True, align="left")


def transceiver(d):
    t = d.label
    d.group = "a · System overview and key"
    d.heading(20, 31, "(a) System Overview: Plugging Three Digital Innovations into a Pretrained Semantic Backbone", 28.8)
    d.box(1378, 15, 54, 32, GHOST, MUTED, 1.8, 15, dash=True)
    t(1444, 31, "Pretrained Backbone / Standard OFDM PHY", 22, SLATE, align="left")
    d.box(1906, 10, 125, 42, WHITE, NAVY, 1.7, 8)
    for i in range(3):
        badge(d, 1930+i*38, 31, str(i+1), 15.5)
    t(2043, 31, "Proposed Contributions (This Paper)", 21.3, NAVY, align="left", bold=True)

    # TX and RX share a physical channel. Only decoded orders enter the receiver.
    tx, rx = 131, 329
    for is_tx, cy in [(True, tx), (False, rx)]:
        side = "TX" if is_tx else "RX"
        d.group = "a · " + side + " and pretrained backbone"
        t(41, cy-22, side, 29, INK, bold=True)
        t(41, cy+20, r"$\mathbf{x}$" if is_tx else r"$\hat{\mathbf{x}}$",
          32, INK, "x" if is_tx else "x̂")
        asset = "src" if is_tx else "rec"
        d.add("image", [(79, cy-65), (130, 130)], native=f"kodim23_sq_{asset}.png")
        backbone(d, 254, cy, is_tx)
        gaps = [(209, 254), (544, 608), (2028, 2096)]
        gaps += [(1215, 1302)] if is_tx else [(1040, 1144), (1548, 1626)]
        for a, b in gaps:
            d.arrow(a+7 if is_tx else b-7, cy, b-7 if is_tx else a+7, cy, INK, 3.1)
    for x, cy, tex, name in [
        (576, tx, r"\mathbf{Z}", "Z"), (1258, tx, r"\mathbf{U},k_4", "U, k_{4}"),
        (2062, tx, "s", "s"), (2062, rx, "y", "y"),
        (1587, rx, r"\tilde y,\hat b", "ỹ, b̂"),
        (1092, rx, r"\mathbf{Z}^{(0)},\boldsymbol{\Sigma}", "Z^{(0)}, Σ"),
        (576, rx, r"\mathbf{Z}^{(2)}", "Z^{(2)}")
    ]:
        t(x, cy-26, "$"+tex+"$", 24.5, INK, name)

    module(d, 608, 1215, tx, "1", "Swin-NQ  /  Prefix-nested QAM")
    t(633, tx+10, r"$k_b = \lfloor 16v\rfloor \gg (4-b)$", 27, INK,
      "k_{b} = ⌊16v⌋ ≫ (4 − b)", align="left")
    t(918, tx+10, "0 codebooks", 24.5, NAVY, align="left", bold=True)
    t(633, tx+43, "QPSK, 16-, 64-, 256-QAM", 25, INK, align="left")
    t(939, tx+43, r"$d_{\mathrm{grid}}=0.0$", 26, INK, "d_{grid} = 0.0", align="left")
    # Bind the staircase sample to the I-coordinate used in the nested-cell view.
    sx, sy = 1100, tx+41
    d.line([(sx, sy), (sx+92, sy-75)], RULE, 1.8, dash=True)
    stairs = [(sx+23*i, sy-25*j) for j in range(4) for i in (j, j+1)]
    d.line(stairs, NAVY, 4.2)
    d.dot(sx+92*V[0], sy-25*(K4[0] >> 2), 7.5, RED, WHITE, 2)

    module(d, 1302, 2028, tx, "2a", r"SC-PBA  /  Variance router \& Top-K", 28.5)
    t(1326, tx+10, r"$w_i^{\mathrm{var}}(\mathbf U)\times\hat\gamma_s"
      r"\to\pi^\star,\{b_g^\star\}$", 27, INK,
      "w_{i}^{var}(U) × γ̂_{s} → π^{⋆}, {b_{g}^{⋆}}", align="left")
    t(1677, tx+10, "0 parameters", 24, NAVY, align="left", bold=True)
    t(1326, tx+43, "45b Lehmer / 80b mixed", 24, INK, align="left")
    d.box(1608, tx+31, 8, 24, RED)
    t(1627, tx+43, "RM(1,4) QPSK", 24, RED, align="left")
    # A schematic frame. One thin red stripe denotes reserved control slots.
    for i, bits in enumerate(BITS):
        d.box(1870, tx-47+6*i, 121, 4.7, {2: RULE, 4: "98B8D8", 6: NAVY}[bits])
        d.box(1995, tx-47+6*i, 11, 4.7, RED)

    module(d, 1626, 2028, rx, "2b", "SC-PBA  /  Unrouting", 29)
    t(1827, rx+10, "32-ary Walsh--Hadamard ML", 26, INK)
    t(1827, rx+43, r"$\hat\pi^{-1},\,\{\hat b_g\}$ from noisy control", 25, INK,
      "π̂^{−1}, {b̂_{g}} from noisy control")
    module(d, 1144, 1548, rx, "3a", "1D soft posterior")
    t(1346, rx+6, r"Noise + bin floor $\quad\mathcal O(\sqrt M)$", 25, INK,
      "Noise + bin floor     O(√M)")
    t(1346, rx+41, r"$\tilde\mu_c,\ \sigma_{\mathrm{tot}}=\sqrt{v_{\mathrm{post}}+1/(3\cdot2^{2b})}$",
      24, INK, "μ̃_{c}, σ_{tot} = √(v_{post} + 1/(3·2^{2b}))")
    module(d, 608, 1040, rx, "3b", "2-step shared UCLR")
    t(824, rx+10, "AdaLN-Zero  /  34.7 ms (base)", 25, INK)
    t(824, rx+43, r"Denoise $\cdot$ de-staircase $\cdot$ inpaint", 24.5, INK,
      "Denoise · de-staircase · inpaint")

    d.group = "a · Multipath OFDM"
    d.box(2096, tx-65, 324, rx-tx+130, GHOST, MUTED, 1.8, 10, dash=True)
    cx = 2258
    t(cx, 102, "16-subband OFDM", 28, SLATE, bold=True)
    t(cx, 138, "Multipath channel", 25, SLATE)
    curve = [(2122+i*272/180, 175+66*(3.8-channel_db(i/12))/15.9) for i in range(181)]
    d.poly([(2122, 245)]+curve+[(2394, 245)], PALE)
    d.line(curve, SLATE, 2.8)
    for point in curve[::12]:
        d.dot(*point, 4.6, SLATE, WHITE, 1.5)
    t(cx, 274, r"$y_{s,\ell}=h_s\,s_{s,\ell}+w_{s,\ell}$", 29, INK,
      "y_{s,ℓ} = h_{s} s_{s,ℓ} + w_{s,ℓ}")
    d.line([(2120, 303), (2396, 303)], RULE, .55*POINT)
    t(cx, 332, r"$16\times256$ slots $(k=32)$", 25, SLATE, "16 × 256 slots (k = 32)")
    t(cx, 366, "Data + noisy control", 24, SLATE)

    d.group = "a · Rate mask, TX order selection and CSI"
    # Midline segments are local to each input. There is no free TX-to-RX bus.
    for x, x2, fork, label, native, end in [
        (400, 824, 400, r"Target CBR $k/1536$  $\cdot$  Mask $\mathbf M_k$",
         "Target CBR k/1536  ·  Mask M_{k}", 181),
        (1346, 1827, 1827, r"Estimated CSI $\hat h_s$  $(\hat\gamma_s)$", "Estimated CSI ĥ_{s}  (γ̂_{s})", 132)
    ]:
        mid = (x+x2)/2
        for xx, sign in [(x, -1), (x2, 1)]:
            d.line([(mid+sign*end, 230), (xx, 230), (xx, 257)], SLATE, 2,
                   arrow=True, radius=0 if xx == fork else 6)
        d.arrow(fork, 230, fork, 203, SLATE, 2)
        d.dot(fork, 230, 3.6, SLATE)
        t(mid, 230, label, 24, SLATE, native)
    d.line([(1324, 199), (1324, 230), (1285, 230)], NAVY, 2.3, radius=7)
    d.line([(1121, 230), (1082, 230), (1082, 202)], NAVY, 2.3, arrow=True, radius=7)
    t(1203, 230, r"Orders $\{b_g^\star\}$", 24, NAVY, "Orders {b_{g}^{⋆}}")


V = (.68, .34)
K4 = tuple(math.floor(16 * v) for v in V)
# Equal content widths, with a white gutter on each side of the hairlines.
COL = (20, 834, 1648)
CW = 772
HALF = 379


def pillar(d, index, name, subtitle, prior, ours):
    x = COL[index-1]
    d.group = f"{index} · {name} and comparison"
    badge(d, x+34, 469, str(index), 33)
    d.heading(x+86, 450, name, 39)
    d.label(x+86, 491, subtitle, 30, NAVY, align="left", bold=True)
    for good, title in enumerate((prior, ours)):
        a = x+good*(CW-HALF)
        c = NAVY if good else RED
        d.box(a, 526, HALF, 140, GREY if good else GHOST, radius=7)
        mark(d, a+26, 552, good)
        d.label(a+49, 552, title, 26, c, bold=True, align="left")
    d.line([(x, 1163), (x+CW, 1163)], RULE, .55*POINT)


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
    t = d.label
    pillar(d, 1, "Swin-NQ", "Codebook-free prefix-nested QAM",
           "Prior VQ-QAM", "Ours (no codebook)")
    # Lookup table versus one dyadic address shared by all orders.
    for i in range(6):
        for j in range(4):
            d.box(40+j*15, 582+i*11.5, 13, 9.5, RED if i == 3 else (MUTED if i % 2 else RULE))
    t(115, 588, "SemQAM / ESC-MVQ", 24, INK, align="left")
    t(115, 617, r"Per-order lookup $\mathcal C_M$", 24, INK, "Per-order lookup C_{M}", align="left")
    t(115, 646, r"Index jump $\to$ semantic cliff", 21.5, SLATE,
      "Index jump → semantic cliff", align="left")
    for i in range(4):
        for j in range(4):
            d.box(433+j*16, 583+i*17, 14, 14, NAVY if j <= i else RULE)
    t(514, 586, r"One shared $v\in[0,1)$", 24, INK, "One shared v ∈ [0, 1)", align="left")
    t(514, 616, r"$k_b=k_4\gg(4-b)$", 26, INK, "k_{b} = k_{4} ≫ (4 − b)", align="left")
    t(514, 646, "1 checkpoint, 4 orders", 24, NAVY, align="left")

    d.group = "1 · Nested cells and binary prefixes"
    t(405, 699, r"$(v_I,v_Q)=(0.68,0.34)\qquad\longrightarrow\qquad k_4=(10,5)$", 29,
      INK, "(v_{I}, v_{Q}) = (0.68, 0.34)       →       k_{4} = (10, 5)")
    x, y, side = 78, 732, 176
    for j in range(1, 16):
        a = side*j/16
        color, width = (MUTED, 1.9) if j == 8 else (RULE, 1.15)
        d.line([(x+a, y), (x+a, y+side)], color, width)
        d.line([(x, y+a), (x+side, y+a)], color, width)
    d.box(x, y, side, side, stroke=MUTED)
    for b, c in enumerate(("799FC5", BLUE, NAVY, RED), 1):
        u, q = (k >> (4-b) for k in K4)
        w = side / (2**b)
        d.box(x+u*w, y+side-(q+1)*w, w, w, c, c, 2.7, opacity=.11+.085*b)
    d.dot(x+V[0]*side, y+(1-V[1])*side, 4.5, INK, WHITE, 1.6)
    for i, val in enumerate(["−1", "1"]):
        s = "$-1$" if i == 0 else "$1$"
        t(x+side*i, 930, s, 23, SLATE, val)
        t(x-29, y+side*(1-i), s, 23, SLATE, val)
    t(x+side/2, 930, "I", 23, SLATE)
    t(x-29, y+side/2, "Q", 23, SLATE)
    d.arrow(272, 821, 309, 821, NAVY, 2.7)
    for xx, name in [(350, "b"), (459, "I prefix"), (594, "Q prefix")]:
        t(xx, 746, name, 24, SLATE)
    t(734, 746, r"$k_b$", 26, SLATE, "k_{b}")
    d.line([(329, 767), (788, 767)], RULE, .55*POINT)
    for b in range(1, 5):
        yy = 750+40*b
        t(350, yy, str(b), 26, INK)
        for cx, k in zip([459, 594], K4):
            for j, bit in enumerate(f"{k:04b}"):
                t(cx-7+(j-1.5)*18, yy, bit, 29, NAVY if j < b else "B6C2D0", bold=j < b)
            t(cx+36, yy+7, "2", 18, SLATE)
        u, q = (k >> (4-b) for k in K4)
        t(734, yy, f"({u}, {q})", 25, INK)

    for b, name in enumerate(("QPSK", "16-QAM", "64-QAM", "256-QAM"), 1):
        d.group = f"1 · {4**b}-point grid and received samples"
        cx = 115+194*(b-1)
        t(cx, 967, name, 26, INK, bold=True)
        constellation(d, b, cx, 1049)
    d.group = "1 · Grid, power and matched-order result"
    d.dot(36, 1134, 9, WHITE, NAVY, 1.9)
    d.dot(36, 1134, 5, NAVY)
    t(56, 1134, "TX", 24, SLATE, align="left")
    for dx, dy in [(0, 0), (-5, 7), (7, 5), (2, -8), (-8, -4)]:
        d.dot(119+dx, 1134+dy, 3.4, SLATE, opacity=.6)
    t(139, 1134, "RX", 24, SLATE, align="left")
    t(490, 1134, r"3GPP grid $\cdot$ Non-doubling STE $\cdot$ Dual-Lagrange $\mathbb{E}[|s|^2]\leq1$",
      22, INK, "3GPP grid · Non-doubling STE · Dual-Lagrange 𝔼[|s|²] ≤ 1")
    t(406, 1192, "At 16-QAM, lower LPIPS and DISTS vs. VQ at 7/7 SNRs", 25, NAVY, bold=True)


def routing(d):
    t = d.label
    pillar(d, 2, "SC-PBA", r"0-param variance subband routing \& Top-K",
           "Prior channel-only AMC", "Ours (0 extra params)")
    # The two comparison icons put the same block at a trough and a peak.
    for good, x in enumerate((854, 1247)):
        c = NAVY if good else RED
        a = x+62*good
        d.box(a-1, 582, 24, 18, c)
        curve = [(x+11+62*i/40, 630+17*math.cos(math.pi*i/40)) for i in range(41)]
        d.line(curve, SLATE, 2.7)
        pt = curve[-1] if good else curve[0]
        d.line([(a+11, 600), pt], c, 3.2, dash=not good)
        d.dot(*pt, 6, c, WHITE, 1.8)
    t(953, 587, "A deep fade can", 24, INK, align="left")
    t(953, 617, "erase detail in the", 24, INK, align="left")
    t(953, 646, "foreground.", 24, RED, align="left")
    t(1346, 586, r"Variance $w_i^{\mathrm{var}}$ (Eq. 22)", 23.5, INK,
      "Variance w_{i}^{var} (Eq. 22)", align="left")
    t(1346, 617, "pairs foreground with", 24, INK, align="left")
    t(1346, 646, "strong subbands.", 24, NAVY, align="left")

    d.group = "2 · HLP pairing from block rank to subband gain"
    t(836, 698, "Foreground", 25, NAVY, align="left", bold=True)
    t(1220, 698, r"HLP rank pairing $\pi^\star$", 26, INK, "HLP rank pairing π^{⋆}")
    t(1604, 698, "Background", 25, RED, align="right", bold=True)
    widths = [70, 70] + [38]*12 + [88, 88]
    assert sum(widths) == CW
    ranks = [834+sum(widths[:i])+w/2 for i, w in enumerate(widths)]
    xs = [858+i*724/15 for i in range(16)]

    def point(s):
        return xs[0]+724*s/15, 826+72*(3.8-channel_db(s))/15.9

    curve = [point(i/12) for i in range(181)]
    d.poly([(xs[0], 901)]+curve+[(xs[-1], 901)], GREY)
    d.line(curve, SLATE, 2.9)
    # The high and low pairs, plus two intermediate links, suffice to show
    # the permutation. The reserved control header is billed before Top-K.
    for rank, a, b in [(6, 761, 810), (9, 761, 809), (1, 765, 807),
                       (0, 778, 815), (14, 775, 818), (15, 762, 806)]:
        s = ORDER[rank]
        c = NAVY if rank < 2 else RED if rank >= 14 else MUTED
        pts = [(ranks[rank], 755), (ranks[rank], a), (xs[s], b), (xs[s], point(s)[1]-7)]
        d.line(pts, WHITE, 8.8)
        d.line(pts, c, 3.5 if c != MUTED else 2.2, dash=c == RED)
    for i, x in enumerate(xs):
        c = NAVY if i < 2 else RED if i >= 14 else PALE
        d.box(ranks[i]-widths[i]/2+1.5, 721, widths[i]-3, 37, c)
        if c == PALE:
            t(ranks[i], 739.5, str(i+1), 22, SLATE)
        else:
            t(ranks[i], 739.5, rf"$w_{{({i+1})}}$", 27, WHITE, f"w_{{({i+1})}}")
        z = {2: RED, 4: PALE, 6: NAVY}[BITS[i]]
        d.dot(*point(i), 6.7, SLATE if z == PALE else z, WHITE, 2)
        d.box(x-22, 911, 44, 36, z)
        t(x, 929, str(BITS[i]), 26, INK if z == PALE else WHITE, bold=z != PALE)
    d.box(1148, 868, 7, 23, RED)
    t(1168, 879, "RM(1,4) QPSK in punctured slots", 23, INK, align="left")
    t(838, 970, "QPSK (2 bits)", 24, RED, align="left", bold=True)
    t(1220, 970, r"$|\hat h_s|^2$ (dB)  /  bits per symbol", 24, SLATE, "|ĥ_{s}|² (dB)  /  bits per symbol")
    t(1603, 970, "64-QAM (6 bits)", 24, NAVY, align="right", bold=True)

    d.group = "2 · Measured kodim23 eye ROI, 8 dB multipath"
    # Fig. B8(h,j) at seed 710122. The right crop is mixed E (80 bits),
    # not permutation-only E' (45 bits, 22.7 dB ROI PSNR).
    for good, x, file, name, signal, psnr in [
        (False, 834, "roi_blind_amc.png", "Blind AMC", r"$-2.5$ dB fade", "18.1"),
        (True, 1227, "roi_ours_scpba.png", "SC-PBA", r"$+12.6$ dB peak", "22.9")
    ]:
        c = NAVY if good else RED
        d.add("image", [(x, 1006), (201, 134)], native=file)
        mark(d, x+226, 1025, good)
        t(x+247, 1025, name, 24, c, bold=True, align="left")
        t(x+293, 1061, signal, 23, INK, signal.replace("$", "").replace("-", "−"))
        t(x+293, 1092, "ROI PSNR", 21.5, SLATE)
        t(x+293, 1126, psnr+" dB", 31, c, bold=True)
    t(1220, 1192, "+4.8 dB ROI PSNR on kodim23 at 8 dB (multipath)", 26, NAVY, bold=True)


def pam_plot(d, cx, b, snr):
    """Uniform-prior Gaussian likelihood with discrete masses in c = 2v - 1.

    Heights are normalized by the peak. The shaded QPSK cell is the intra-bin
    uncertainty left after essentially all posterior mass moves to one center.
    """
    t = d.label
    coarse = b == 1
    d.group = "3 · " + ("High-SNR QPSK" if coarse else "Low-SNR 256-QAM")
    levels = 2**b
    base = 837
    half = 167
    obs = .5 if coarse else .09
    n0 = 10**(-snr/10)
    scale = levels/math.sqrt(2*(levels**2-1)/3)

    def xy(c):
        return cx+c*half, base-96*math.exp(-((c-obs)*scale)**2/n0)

    t(cx, 699, "QPSK at +18 dB" if coarse else "256-QAM at "+r"$-2$ dB",
      26, INK, "QPSK at +18 dB" if coarse else "256-QAM at −2 dB", bold=True)
    if coarse:
        d.box(cx, base-105, half, 105, "E2EBF6")
        d.line([(cx, 743), (cx, 729), (cx+half, 729), (cx+half, 743)], NAVY, 2)
        t(cx-81, 763, r"$v_{\mathrm{post}}\simeq0$", 27, RED, "v_{post} ≈ 0")
        t(cx-81, 802, r"Floor $=1/12$", 24, INK, "Floor = 1/12")
    else:
        for j in range(1, levels):
            x = cx-half+2*half*j/levels
            d.line([(x, base-98), (x, base)], RULE, 1.2, dash=True)
    samples = [xy(i/120) for i in range(-120, 121)]
    d.poly([(cx-half, base)]+samples+[(cx+half, base)], "C9DAEF", opacity=.65)
    d.line(samples, NAVY, 3.6)
    d.line([(cx-half, base), (cx+half, base)], SLATE, 1.9)
    for j in range(levels):
        x, y = xy((2*j+1)/levels-1)
        if base-y > .01:
            d.line([(x, base), (x, y)], NAVY, 2.8)
        d.dot(x, y, 5.4, NAVY, WHITE, 1.5)
    if coarse:
        t(cx, 869, "Bin floor dominates", 26, NAVY, bold=True)
        t(cx, 904, r"$-0.34$ dB without bin floor", 24.5, RED, "−0.34 dB without bin floor")
    else:
        t(cx, 869, "Channel noise dominates", 26, NAVY, bold=True)
        t(cx, 904, r"$-1.59$ dB without $v_{\mathrm{post}}$", 24.5, RED, "−1.59 dB without v_{post}")


def posterior(d):
    t = d.label
    pillar(d, 3, "UCLR", r"Dual-source uncertainty \& 2-step refinement",
           "Hard ML / noise only", "Ours (dual source)")
    t(1666, 587, r"Hard ML costs $0.80$ dB", 24, INK, "Hard ML costs 0.80 dB", align="left")
    t(1666, 617, r"at $-2$ dB (QPSK, UCLR-FM).", 24, INK,
      "at −2 dB (QPSK, UCLR-FM).", align="left")
    t(1666, 646, "Noise alone misses bin error.", 24, SLATE, align="left")
    t(2199, 598, r"$\sigma_{\mathrm{tot}}=\sqrt{v_{\mathrm{post}}+\frac{1}{3\cdot2^{2b}}}$",
      29, INK, "σ_{tot} = √(v_{post} + 1/(3·2^{2b}))")
    t(2379, 598, "(17)", 23, SLATE)
    t(2230, 646, r"Masked $\mathbf M_k=0\ \Rightarrow\ \sigma=1$", 25, NAVY,
      "Masked M_{k} = 0  ⇒  σ = 1")
    pam_plot(d, 1838, 4, -2)
    pam_plot(d, 2230, 1, 18)
    d.group = "3 · Shared Euler update"
    d.line([(2034, 689), (2034, 912)], RULE, .55*POINT)
    d.line([(2230, 925), (2230, 935), (1752, 935), (1752, 981)],
           NAVY, 2.4, arrow=True, radius=5)
    d.line([(1838, 925), (1838, 935)], NAVY, 2.4)
    d.dot(1838, 935, 4.3, NAVY)
    t(1803, 961, "Shared UCLR", 25, NAVY, bold=True, align="left")
    t(2417, 957, r"$r_{\mathrm{cube}}=0.984$ at 8 dB", 25, SLATE, "r_{cube} = 0.984 at 8 dB", align="right")
    d.box(1650, 988, 204, 91, GREY, radius=7)
    t(1752, 1011, r"$[\mathbf{Z}^{(n)},\mathbf{Z}^{(0)},$", 29, INK, "[Z^{(n)}, Z^{(0)},")
    t(1752, 1053, r"$\boldsymbol{\Sigma}_{\mathrm{map}},\mathbf{M}_k]$", 29, INK,
      "Σ_{map}, M_{k}]")
    d.arrow(1861, 1033, 1895, 1033)
    d.box(1902, 988, 82, 91, NAVY, radius=7)
    t(1943, 1033, r"$1\!\times\!1$", 30, WHITE, "1×1")
    d.arrow(1991, 1033, 2025, 1033)
    for j in range(3, -1, -1):
        d.box(2032+j*5, 993-j*5, 275, 88, GREY if not j else WHITE, MUTED, 1.6, 6)
    t(2169, 1018, r"$4\times$ (DWConv7", 26, INK, "4 × (DWConv7")
    t(2169, 1053, "+ W-MSA + AdaLN-0)", 25, NAVY)
    d.arrow(2331, 1033, 2363, 1033)
    d.dot(2391, 1033, 22, WHITE, INK, 2.6)
    d.line([(2378, 1033), (2404, 1033)], INK, 3)
    d.line([(2391, 1020), (2391, 1046)], INK, 3)
    d.line([(1752, 1081), (1752, 1100), (2391, 1100), (2391, 1061)],
           NAVY, 2.6, arrow=True, radius=6)
    t(2034, 1134, r"Euler update  $(N=2)\quad\mathbf Z^{(n+1)}=\mathbf Z^{(n)}+\mathcal F_\theta/N$",
      27, INK, "Euler update (N = 2)    Z^{(n+1)} = Z^{(n)} + F_{θ}/N")
    # The full-system timing is policy G, not the parameter-free E in the ROI.
    t(2034, 1192, r"Full system (G)  $\cdot$  37.55 ms  $\cdot$  $>26$ fps at $256^2$ on A800",
      25, NAVY, "Full system (G)  ·  37.55 ms  ·  >26 fps at 256² on A800", bold=True)


def build():
    d = Drawing()
    d.line([(20, 414), (W-20, 414)], RULE, .55*POINT)
    for x in [813, 1627]:
        d.line([(x, 433), (x, 1204)], RULE, .55*POINT)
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
                         rf"{{\includegraphics[width={w/10}mm,height={h/10}mm]{{assets/{a.native}}}}};")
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
    # TeX extension fonts can use different glyphs for the same character
    # (e.g. two sizes of U+221A). Keep each run's glyph IDs without changing
    # its Unicode text or letting the last radical overwrite the first.
    glyphs, families = {}, []
    for span in trace:
        name = span["font"]
        key = name
        variant = 0
        mapping = glyphs.setdefault((name, key), {})
        while any(mapping.get(code, gid) != gid for code, gid, *_ in span["chars"]):
            variant += 1
            key = f"{name}-{variant}"
            mapping = glyphs.setdefault((name, key), {})
        for code, gid, *_ in span["chars"]:
            if mapping.setdefault(code, gid) != gid:
                raise ValueError(f"Conflicting glyphs for U+{code:04X} within one SVG span")
        families.append(key)
    styles = []
    for (name, key), mapping in glyphs.items():
        data = page.parent.extract_font(fonts[name])[-1]
        src = webfont(data, "FigB0-"+key, mapping)
        styles.append("@font-face{font-family:FigB0-"+key+";src:url(data:font/woff;base64,"
                      +src+") format('woff');font-weight:"
                      +("bold" if name.endswith("-Bold") else "normal")+";font-style:"
                      +("italic" if name.startswith("NewTXMI") else "normal")+"}")
    spans = iter(zip(trace, families))

    def assign(match):
        span, key = next(spans)
        name = span["font"]
        fallback = "Arial,sans-serif" if name.startswith("TeXGyre") else "serif"
        text = re.sub(r'font-family="([^"]+)"', rf'font-family="FigB0-{key},\1,{fallback}"',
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
    svg = re.sub(r'width="[^"]+" height="[^"]+"', f'width="{W/10:g}mm" height="{H/10:g}mm"', svg, count=1)
    svg = svg.replace(">", ">\n<style>"+"".join(styles)+"</style>", 1)
    ET.fromstring(svg)
    return svg


def render(folder):
    import pymupdf as fitz
    with fitz.open(folder/(NAME+".pdf")) as doc:
        assert len(doc) == 1
        p = doc[0]
        assert abs(p.rect.width - W*72/254) < .1 and abs(p.rect.height - H*72/254) < .1
        assert len(p.get_images()) == len(CROPS)
        for kind, bounds in p.get_bboxlog():
            if kind == "fill-text" and not p.rect.contains(fitz.Rect(bounds)):
                raise ValueError(f"Text clipped by page at {bounds}")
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
    limit = {"left": W-x, "right": x, "center": 2*min(x, W-x)}
    width = min(limit[a.align], 1.16*length + 16)
    if a.align == "right":
        x -= width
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
    prs.slide_width, prs.slide_height = W*3600, H*3600
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    shapes = slide.shapes
    shapes.turbo_add_enabled = True
    scale = prs.slide_width/W

    def u(v):
        return round(scale*v)

    def xy(point):
        x, y = point
        return u(x), u(y)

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
        p.alignment = getattr(PP_ALIGN, a.align.upper())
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
            if a.dashed:
                style += "dashed=1;"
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
        assert {a.native for a in items if a.kind == "image"} == set(CROPS)
        for name, digest in CROPS.items():
            path = PAPER/"assets"/name
            if path.is_symlink() or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Expected original, regular PNG asset: {path}")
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
