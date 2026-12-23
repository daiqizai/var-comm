#!/usr/bin/env python3
"""Rebuild Fig. B0 (V5) from the four Kodak PNG assets in figures/assets.

Run with Python 3.10+, uv and Tectonic from any directory. The standalone
TikZ, native PowerPoint and diagrams.net writers share a scene, including the
sampled curves and constellation points. SVG and PNG come from the TikZ PDF.
Lengths are in tenths of a millimetre, measured from the top left. The
standalone PDF is 181.4 x 104 mm. The export pass checks actual TeX boxes
and the physical font ladder before replacing any publication assets.
"""
from __future__ import annotations

import base64
import cmath
from dataclasses import dataclass, replace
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
W, H = 1814, 1040
CLEARANCE = 8  # 0.8 mm, measured from the edge of the stroke
GHOST = "F8FAFC"
NAVY, BLUE, RED = "0B4383", "759BC4", "B83E3D"
INK, SLATE, MUTED = "19232D", "52606D", "8896A6"
RULE, PALE, GREY, WHITE = "CBD5E1", "E9EEF3", "F1F5F9", "FFFFFF"
POINT = 25.4 * 10 / 72.27
HEAD, BODY, NOTE = (pt * POINT for pt in (8.5, 7.1, 6.5))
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
    extent: XY | None = None

    @property
    def native_font(self):
        # Use a math-friendly serif face for the linearized radical in Office.
        return "Times New Roman" if self.native.startswith("σ_{tot}=") else "Arial"


class Drawing:
    def __init__(self):
        self.items = []
        self.group = "Panel dividers"

    def add(self, kind, points, **kwargs):
        self.items.append(Item(self.group, kind, points, **kwargs))

    def label(self, x, y, tex, size=BODY, color=INK, native=None, align="center", bold=False):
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


WEIGHTS = [2, 1.9, 1.8, 1.7, 1.1, 1.05, 1, .95, .9, .85, .8, .75, .45, .35, .25, .15]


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
    upgrades = []
    for w, s in zip(WEIGHTS, ORDER):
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


V = (.68, .34)
K4 = tuple(math.floor(16 * v) for v in V)
COL, CW = (14, 618, 1222), 578


def badge(d, x, y, text, large=False):
    # Broad, flat number tabs also fit the two-character RX/TX identifiers.
    w, h = (50, 50) if large else (49, 36)
    d.box(x-w/2, y-h/2, w, h, NAVY, radius=6 if large else 2)
    d.label(x, y, text, HEAD if large else BODY, WHITE, bold=True)


def mark(d, x, y, good):
    if good:
        d.line([(x-9, y), (x-3, y+6), (x+10, y-8)], NAVY, 4)
    else:
        for s in (-1, 1):
            d.line([(x-7, y-7*s), (x+7, y+7*s)], RED, 3.8)


def backbone(d, x, cy, tx):
    d.box(x, cy-58, 276, 116, GHOST, MUTED, 1.9, 7, dash=True)
    # An exploded stack, with the unavailable part of the TX stack ghosted.
    for i in reversed(range(5)):
        a, b = x+10+4*i, cy-14-6*i
        active = i < 2 or not tx
        points = [(a, b), (a+30, b+9), (a+30, b+52), (a, b+43)]
        if active:
            d.poly(points, "D6E7F8" if tx else PALE, BLUE if tx else MUTED, 1.5)
        else:
            d.line(points+[points[0]], MUTED, 1.4, dash=True)
    t = d.label
    t(x+168, cy-30, "SwinJSCC", BODY, SLATE, bold=True)
    t(x+168, cy, "Pretrained " + ("encoder" if tx else "decoder"), NOTE, SLATE)
    if tx:
        t(x+168, cy+31, r"Active $k$ / 320 ch", NOTE, SLATE, "Active k / 320 ch")
    else:
        t(x+168, cy+31, "320 channels", NOTE, SLATE)


def module(d, left, right, cy, number, title):
    d.group = f"a · {number} {title}"
    d.box(left, cy-58, right-left, 116, WHITE, NAVY, 2.2, 7)
    badge(d, left+33, cy-36, number)
    d.label(left+67, cy-35, title, BODY, NAVY, bold=True, align="left")


def dyadic_icon(d, x, y, side):
    d.box(x, y, side, side, GHOST, MUTED)
    for b in range(1, 4):
        u, q = (k >> (4-b) for k in K4)
        step = side / 2**b
        d.box(x+u*step, y+side-(q+1)*step, step, step,
              ("D0E1F5", BLUE, NAVY)[b-1], NAVY, 1.4)
    d.line([(x+side/2, y), (x+side/2, y+side)], NAVY, 1.5)
    d.line([(x, y+side/2), (x+side, y+side/2)], NAVY, 1.5)


def decoding_icon(d, x, y):
    # Bipolar 4 x 6 excerpt of H_16, then the inverse permutation.
    for i, j in itertools.product(range(4), range(6)):
        d.box(x+7*j, y+9*i, 5.5, 7.5, BLUE if (i & j).bit_count() % 2 else NAVY)
    for i, j in enumerate((2, 0, 1)):
        pts = [(x+47, y+2+i*15), (x+68, y+2+j*15), (x+83, y+2+j*15)]
        d.line(pts, WHITE, 5)
        d.line(pts, NAVY, 1.8, arrow=True)


def soft_icon(d, x, y):
    def gaussian(i):
        return x+i, y+35-32*math.exp(-((i-20)/12)**2)
    d.line([gaussian(i) for i in range(41)], NAVY, 2)
    for i in range(2, 40, 6):
        d.line([(x+i, y+35), gaussian(i)], NAVY, 1.6)
        d.dot(*gaussian(i), 2.6, NAVY)
    d.arrow(x+44, y+18, x+63, y+18, SLATE, 1.6)
    for k in range(2):
        for i, j in itertools.product(range(3), repeat=2):
            c = (RULE, BLUE, NAVY)[(i+j*k+k) % 3]
            d.box(x+68+j*7, y-5+k*26+i*7, 6, 6, c)


def steps_icon(d, x, y):
    for a in [x, x+42]:
        d.box(a, y, 23, 24, PALE, NAVY, 1.7, 4)
        d.line([(a+5, y+12), (a+18, y+12)], NAVY, 2)
        d.line([(a+11.5, y+5), (a+11.5, y+19)], NAVY, 2)
    d.arrow(x+24, y+12, x+41, y+12, NAVY, 1.8)
    d.line([(x+11, y), (x+11, y-18), (x+54, y-18), (x+54, y)],
           SLATE, 1.8, arrow=True, radius=6)


def transceiver(d):
    t = d.label
    d.group = "a · System overview and key"
    t(14, 23, "(a) End-to-End Digital Semantic Transceiver", HEAD, bold=True, align="left")
    d.box(945, 10, 45, 26, GHOST, MUTED, 1.8, 5, dash=True)
    t(1004, 23, "Pretrained SwinJSCC / OFDM PHY", NOTE, SLATE, align="left")
    for i in range(3):
        badge(d, 1440+i*53, 23, str(i+1))
    t(1799, 23, "Proposed Modules", BODY, NAVY, align="right")

    tx, rx = 106, 280
    for is_tx, cy in [(True, tx), (False, rx)]:
        side = "TX" if is_tx else "RX"
        d.group = "a · " + side + " and pretrained backbone"
        t(28, cy-16, side, BODY, bold=True)
        t(28, cy+16, r"$\mathbf{x}$" if is_tx else r"$\hat{\mathbf{x}}$",
          BODY, INK, "x" if is_tx else "x̂")
        asset = "src" if is_tx else "rec"
        d.add("image", [(55, cy-55), (110, 110)], native=f"kodim23_sq_{asset}.png")
        backbone(d, 191, cy, is_tx)
        gaps = [(165, 191), (467, 493), (1526, 1558)]
        gaps += [(1001, 1034)] if is_tx else [(816, 842), (1162, 1188)]
        for a, b in gaps:
            d.arrow(a+2 if is_tx else b-2, cy, b-2 if is_tx else a+2, cy, INK, 2.4)

    module(d, 493, 1001, tx, "1", "Swin-NQ")
    t(512, tx+6, "Prefix-nested QAM", BODY, align="left")
    t(512, tx+36, r"0 codebooks $\cdot$ 4 orders", NOTE, SLATE,
      "0 codebooks · 4 orders", align="left")
    # The sample on the four-step staircase is the same I coordinate as below.
    x, y = 785, tx+31
    d.line([(x+22*i, y-21*j) for j in range(4) for i in (j, j+1)], NAVY, 3.1)
    d.dot(x+88*V[0], y-21*(K4[0] >> 2), 6, RED, WHITE, 1.5)
    d.arrow(882, tx, 909, tx, SLATE, 1.9)
    dyadic_icon(d, 919, tx-32, 64)

    module(d, 1034, 1526, tx, "2a", "SC-PBA Router")
    t(1050, tx+6, r"0-param HLP \& Top-K", BODY, align="left")
    t(1050, tx+36, "RM(1,4) QPSK ctrl", NOTE, SLATE, align="left")
    for i, bits in enumerate(BITS):
        c = {2: RULE, 4: BLUE, 6: NAVY}[bits]
        for j in range(8):
            d.box(1330+20*j, tx-40+5*i, 18.5, 4, c)
        d.box(1493, tx-40+5*i, 13, 4, RED)

    module(d, 1188, 1526, rx, "2b", "SC-PBA Unrouter")
    t(1200, rx-1, "Walsh--Hadamard ML", NOTE, align="left")
    t(1203, rx+32, r"Unroute $\hat\pi^{-1},\,\{\hat b_g\}$", NOTE, SLATE,
      "Unroute π̂^{−1}, {b̂_{g}}", align="left")
    decoding_icon(d, 1430, rx-1)
    module(d, 842, 1162, rx, "3a", "1D Soft Posterior")
    t(856, rx+5, r"Exact $\cdot$ $\mathcal O(\sqrt M)$", NOTE, INK, "Exact · O(√M)", align="left")
    t(856, rx+35, r"$(\tilde\mu_c,\,\sigma_{\mathrm{tot}})$",
      NOTE, SLATE, "(μ̃_{c}, σ_{tot})", align="left")
    soft_icon(d, 1046, rx-1)
    module(d, 493, 816, rx, "3b", "2-Step Shared UCLR")
    t(505, rx+3, r"Denoise $\cdot$ inpaint", NOTE, native="Denoise · inpaint", align="left")
    t(505, rx+34, r"AdaLN-Zero $\cdot$ 34.7 ms", NOTE, SLATE, "AdaLN-Zero · 34.7 ms", align="left")
    steps_icon(d, 742, rx+12)

    d.group = "a · Multipath OFDM"
    d.box(1558, 48, 242, 290, GHOST, MUTED, 1.9, 7, dash=True)
    cx = 1679
    t(cx, 80, "16-Subband OFDM", BODY, SLATE, bold=True)
    t(cx, 113, "Multipath channel", NOTE, SLATE)
    curve = [(1577+i*204/180, 141+62*(3.8-channel_db(i/12))/15.9) for i in range(181)]
    d.poly([(1577, 208)]+curve+[(1781, 208)], PALE)
    d.line(curve, SLATE, 2.3)
    for point in curve[::12]:
        d.dot(*point, 3.7, SLATE, WHITE, 1.1)
    t(cx, 235, r"$y_{s,\ell}=h_s s_{s,\ell}+w_{s,\ell}$", BODY, INK,
      "y_{s,ℓ} = h_{s} s_{s,ℓ} + w_{s,ℓ}")
    t(cx, 271, r"$16\times256$ slots", NOTE, SLATE, "16 × 256 slots")
    t(cx, 306, "Data + noisy control", NOTE, SLATE)

    d.group = "a · Local rate mask, order selection and CSI"
    # Each input has its own two stubs. The only TX -> RX path is via OFDM.
    for left, right, fork, half, tex, native in [
        (255, 673, 255, 177, r"Target CBR $k/1536$ $\cdot$ Mask $\mathbf M_k$",
         "Target CBR k/1536 · Mask M_{k}"),
        (1132, 1460, 1460, 133, r"Estimated CSI $\hat h_s$ $(\hat\gamma_s)$",
         "Estimated CSI ĥ_{s} (γ̂_{s})")
    ]:
        mid = (left+right)/2
        for xx, sign in [(left, -1), (right, 1)]:
            d.line([(mid+sign*half, 193), (xx, 193), (xx, 220)], SLATE, 1.9,
                   arrow=True, radius=0 if xx == fork else 5)
        d.arrow(fork, 193, fork, 166, SLATE, 1.9)
        d.dot(fork, 193, 3.2, SLATE)
        t(mid, 193, tex, NOTE, SLATE, native)
    d.line([(1095, 165), (1095, 193), (1064, 193)], NAVY, 2, radius=5)
    d.line([(902, 193), (871, 193), (871, 166)], NAVY, 2, arrow=True, radius=5)
    t(983, 193, r"Orders $\{b_g^\star\}$", NOTE, NAVY, "Orders {b_{g}^{★}}")


def pillar(d, index, name, subtitle, prior, ours):
    x = COL[index-1]
    d.group = f"{index} · {name} and comparison"
    badge(d, x+25, 386, str(index), large=True)
    d.label(x+65, 370, name, HEAD, bold=True, align="left")
    d.label(x+65, 401, subtitle, BODY, NAVY, align="left")
    left = (279, 280, 261)[index-1]
    for good, title in enumerate((prior, ours)):
        a = x+good*(left+12)
        d.box(a, 423, CW-left-12 if good else left, 131, GREY if good else GHOST, radius=6)
        mark(d, a+15, 443, good)
        d.label(a+36, 443, title, BODY, NAVY if good else RED, bold=True, align="left")
    d.line([(x, 991), (x+CW, 991)], RULE, 1.7)


def constellation(d, b, cx, cy):
    tx, tq = (k >> (4-b) for k in K4)
    levels = pam(b)

    def point(i, q):
        return cx + levels[i]*36, cy - levels[q]*36

    sx, sy = point(tx, tq)
    d.line([(cx-50, cy), (cx+50, cy)], MUTED, 1.1, dash=True)
    d.line([(cx, cy-50), (cx, cy+50)], MUTED, 1.1, dash=True)
    d.line([(cx, sy), (sx, sy), (sx, cy)], BLUE, 1.3, dash=True)
    for i, q in itertools.product(range(2**b), repeat=2):
        if (i, q) != (tx, tq):
            d.dot(*point(i, q), (5.5, 4.4, 3, 1.8)[b-1], NAVY, opacity=.32)
    rng = random.Random(901+b)
    for _ in range(72):
        d.dot(sx+rng.gauss(0, 7.35), sy+rng.gauss(0, 7.35), 1.5, SLATE, opacity=.44)
    r = (5.3, 4.3, 3.5, 2.6)[b-1]
    d.dot(sx, sy, r+2.3, WHITE, NAVY, 1.6)
    d.dot(sx, sy, r, NAVY)


def nested_qam(d):
    t = d.label
    pillar(d, 1, "Swin-NQ", "Codebook-free prefix-nested QAM",
           "Prior VQ-QAM", "Ours (0 codebooks)")
    for i, j in itertools.product(range(6), range(4)):
        d.box(25+j*9, 483+i*8, 7.5, 6, RED if i == 3 else (MUTED if i % 2 else RULE))
    t(73, 488, r"Per-order $\mathcal C_M$", NOTE, INK,
      "Per-order C_{M}", align="left")
    t(73, 524, r"Flip $\to$ semantic cliff", NOTE, SLATE, "Flip → semantic cliff", align="left")
    dyadic_icon(d, 314, 485, 32)
    t(356, 488, r"$v\in[0,1)$, MSB shift", NOTE, INK, "v ∈ [0, 1), MSB shift", align="left")
    t(356, 524, r"1 checkpoint$\,{\cdot}\,$4 orders", NOTE, NAVY, "1 checkpoint·4 orders", align="left")

    d.group = "1 · Nested cells and binary prefixes"
    t(303, 577, r"$(v_I,v_Q)=(0.68,0.34)\quad\longrightarrow\quad k_4=(10,5)$",
      BODY, INK, "(v_{I}, v_{Q}) = (0.68, 0.34)    →    k_{4} = (10, 5)")
    x, y, side = 55, 607, 144
    for j in range(1, 16):
        a = side*j/16
        color, width = (MUTED, 1.8) if j == 8 else (RULE, 1)
        d.line([(x+a, y), (x+a, y+side)], color, width)
        d.line([(x, y+a), (x+side, y+a)], color, width)
    d.box(x, y, side, side, stroke=MUTED)
    for b, c in enumerate(("799FC5", BLUE, NAVY, RED), 1):
        u, q = (k >> (4-b) for k in K4)
        w = side / (2**b)
        d.box(x+u*w, y+side-(q+1)*w, w, w, c, c, 2.2, opacity=.11+.085*b)
    d.dot(x+V[0]*side, y+(1-V[1])*side, 3.5, INK, WHITE, 1.4)
    for i, val in enumerate(["−1", "1"]):
        s = "$-1$" if i == 0 else "$1$"
        t(x+side*i, 775, s, NOTE, SLATE, val)
        t(x-29, y+side*(1-i), s, NOTE, SLATE, val)
    t(x+side/2, 775, "I", NOTE, SLATE)
    t(x-29, y+side/2, "Q", NOTE, SLATE)
    d.arrow(211, 679, 238, 679, NAVY, 2.1)
    t(263, 611, "$b$", BODY, SLATE, "b")
    t(339, 611, "I MSBs", NOTE, SLATE)
    t(440, 611, "Q MSBs", NOTE, SLATE)
    t(547, 611, r"$k_b$", BODY, SLATE, "k_{b}")
    d.line([(249, 632), (586, 632)], RULE, 1.5)
    for b in range(1, 5):
        yy = 655+38*(b-1)
        t(263, yy, str(b), NOTE)
        for cx, k in zip([339, 440], K4):
            bits = f"{k:04b}"
            suffix = rf"\textcolor{{C{MUTED}}}{{{bits[b:]}}}" if b < 4 else ""
            tex = rf"\textbf{{{bits[:b]}}}{suffix}$_2$"
            native = f"{bits[:b]}|{bits[b:]}_{{2}}" if b < 4 else f"{bits}_{{2}}"
            t(cx, yy, tex, BODY, NAVY, native)
        u, q = (k >> (4-b) for k in K4)
        t(547, yy, f"({u}, {q})", NOTE)

    for b, name in enumerate(("QPSK", "16-QAM", "64-QAM", "256-QAM"), 1):
        d.group = f"1 · {4**b}-point grid and received samples"
        cx = 14+(b-.5)*CW/4
        t(cx, 808, name, NOTE)
        constellation(d, b, cx, 883)
    d.group = "1 · Grid, power and matched-order result"
    d.dot(25, 963, 8, WHITE, NAVY, 1.8)
    d.dot(25, 963, 4, NAVY)
    t(45, 963, "TX", NOTE, SLATE, align="left")
    for dx, dy in [(0, 0), (-4, 6), (6, 4), (2, -7), (-6, -3)]:
        d.dot(96+dx, 963+dy, 2.7, SLATE, opacity=.7)
    t(116, 963, "RX", NOTE, SLATE, align="left")
    t(377, 963, r"3GPP grid$\,{\cdot}\,$Non-doubling STE$\,{\cdot}\,\mathbb{E}[|s|^2]\!\leq\!1$",
      NOTE, INK, "3GPP grid · Non-doubling STE · 𝔼[|s|²]≤1")
    t(303, 1015, r"16-QAM, LPIPS \& DISTS below VQ at 7/7 SNRs", BODY, NAVY, bold=True)


def routing(d):
    t = d.label
    pillar(d, 2, "SC-PBA", r"0-param variance routing \& Top-K",
           "Channel-only AMC", "Ours (0 parameters)")
    for good, x in enumerate((631, 923)):
        c = NAVY if good else RED
        anchor = x+32*good
        d.box(anchor-6, 479, 13, 12, c)
        curve = [(x+32*i/24, 518+11*math.cos(math.pi*i/24)) for i in range(25)]
        d.line(curve, SLATE, 2)
        pt = curve[-1] if good else curve[0]
        d.line([(anchor, 491), pt], c, 2.5, dash=not good)
        d.dot(*pt, 4, c, WHITE, 1)
    t(675, 488, "Content-blind slots", NOTE, align="left")
    t(675, 524, r"Foreground $-2.5$ dB", NOTE, RED, "Foreground −2.5 dB", align="left")
    t(976, 488, r"$w_i^{\mathrm{var}}\times\hat\gamma_s$ HLP", BODY, INK,
      "w_{i}^{var} × γ̂_{s} HLP", align="left")
    t(969, 524, r"Foreground $+12.6$ dB", NOTE, NAVY, "Foreground +12.6 dB", align="left")

    d.group = "2 · HLP pairing from block rank to subband gain"
    t(618, 575, "Foreground", NOTE, NAVY, align="left")
    t(907, 576, r"HLP rank pairing $\pi^\star$", BODY, INK, "HLP rank pairing π^{⋆}")
    t(1196, 575, "Background", NOTE, RED, align="right")
    widths = [75, 75]+[21]*12+[88, 88]
    ranks = [618+sum(widths[:i])+w/2 for i, w in enumerate(widths)]
    xs = [637+36*i for i in range(16)]

    def point(s):
        return xs[0]+36*s, 710+68*(3.8-channel_db(s))/15.9

    curve = [point(i/12) for i in range(181)]
    d.poly([(xs[0], 779)]+curve+[(xs[-1], 779)], GREY)
    d.line(curve, SLATE, 2.4)
    # Show representative links of the exact rank permutation. The halo
    # separates crossings; only the endpoints represent connections.
    for rank, a, b in [(6, 646, 696), (9, 646, 696), (1, 653, 689),
                       (0, 665, 702), (14, 663, 701), (15, 650, 687)]:
        s = ORDER[rank]
        c = NAVY if rank < 2 else RED if rank >= 14 else MUTED
        pts = [(ranks[rank], 643), (ranks[rank], a), (xs[s], b), (xs[s], point(s)[1]-5)]
        d.line(pts, WHITE, 6.6)
        d.line(pts, c, 2.9 if c != MUTED else 1.8, dash=c == RED)
    for i, x in enumerate(xs):
        c = NAVY if i < 2 else RED if i >= 14 else PALE
        d.box(ranks[i]-widths[i]/2+1.5, 598, widths[i]-3, 43, c)
        if c == PALE:
            height = 43*WEIGHTS[i]/WEIGHTS[0]
            d.box(ranks[i]-widths[i]/2+1.5, 641-height, widths[i]-3, height, MUTED)
        else:
            t(ranks[i], 619.5, rf"$w_{{({i+1})}}$", BODY, WHITE, f"w_{{({i+1})}}")
        z = {2: RED, 4: PALE, 6: NAVY}[BITS[i]]
        d.dot(*point(i), 5.7, SLATE if z == PALE else z, WHITE, 1.6)
        d.box(x-16, 793, 32, 36, z)
        t(x, 811, str(BITS[i]), NOTE, INK if z == PALE else WHITE)
    t(619, 855, r"$|\hat h_s|^2$ (dB) / bits", NOTE, SLATE, "|ĥ_{s}|² (dB) / bits", align="left")
    d.box(830, 845, 6, 20, RED)
    t(850, 855, "RM(1,4) QPSK in punctured slots", NOTE, INK, align="left")

    d.group = "2 · Measured kodim23 eye ROI, 8 dB multipath"
    # Fig. B8(h,j) at seed 710122. The right crop is mixed E (80 bits),
    # not permutation-only E' (45 bits, 22.7 dB ROI PSNR).
    for good, x, mx, lx, tx_col, file, name, psnr, c in [
        (False, 618, 766, 784, 832, "roi_blind_amc.png", "Blind AMC", "18.1", RED),
        (True, 919, 1070, 1091, 1126, "roi_ours_scpba.png", "SC-PBA", "22.9", NAVY)
    ]:
        d.add("image", [(x, 883), (132, 88)], native=file)
        mark(d, mx, 897, good)
        t(lx, 897, name, NOTE, c, bold=True, align="left")
        t(tx_col, 929, "ROI PSNR", NOTE, SLATE)
        t(tx_col, 962, psnr+" dB", BODY, c, bold=True)
    t(907, 1015, r"+4.8 dB ROI PSNR $\cdot$ kodim23 $\cdot$ 8 dB multipath", BODY, NAVY,
      "+4.8 dB ROI PSNR · kodim23 · 8 dB multipath", bold=True)


def pam_plot(d, cx, b, snr):
    """Peak-normalized Gaussian likelihood and discrete posterior stems.

    Both panels use c = 2v - 1. The QPSK half-bin remains uncertain even
    when almost all posterior mass moves to its center.
    """
    t = d.label
    coarse = b == 1
    d.group = "3 · " + ("High-SNR QPSK" if coarse else "Low-SNR 256-QAM")
    levels = 2**b
    base, half = 692, 123
    obs = .5 if coarse else .09
    n0 = 10**(-snr/10)
    scale = levels/math.sqrt(2*(levels**2-1)/3)

    def xy(c):
        return cx+c*half, base-77*math.exp(-((c-obs)*scale)**2/n0)

    t(cx, 575, r"QPSK @ $+18$ dB" if coarse else r"256-QAM @ $-2$ dB",
      BODY, INK, "QPSK @ +18 dB" if coarse else "256-QAM @ −2 dB", bold=True)
    if coarse:
        d.box(cx, 603, half, base-603, "E2EBF6")
        d.line([(cx, 612), (cx, 601), (cx+half, 601), (cx+half, 612)], NAVY, 2)
        t(cx-67, 643, r"$v_{\mathrm{post}}\simeq0$", NOTE, SLATE, "v_{post} ≈ 0")
    else:
        for j in range(1, levels):
            x = cx-half+2*half*j/levels
            d.line([(x, base-85), (x, base)], RULE, 1, dash=True)
    samples = [xy(i/120) for i in range(-120, 121)]
    d.poly([(cx-half, base)]+samples+[(cx+half, base)], "C9DAEF", opacity=.65)
    d.line(samples, NAVY, 2.8)
    d.line([(cx-half, base), (cx+half, base)], SLATE, 1.8)
    for j in range(levels):
        x, y = xy((2*j+1)/levels-1)
        if base-y > .01:
            d.line([(x, base), (x, y)], NAVY, 2)
        d.dot(x, y, 4.4, NAVY, WHITE, 1.3)
    t(cx, 722, "Bin floor 1/12" if coarse else "Noise dominates", BODY, NAVY)
    if coarse:
        t(cx, 757, r"$-0.34$ dB w/o floor", NOTE, RED, "−0.34 dB w/o floor")
    else:
        t(cx, 757, r"$-1.59$ dB w/o $v_{\mathrm{post}}$", NOTE, RED, "−1.59 dB w/o v_{post}")


def posterior(d):
    t = d.label
    pillar(d, 3, "UCLR", r"Dual-source uncertainty \& 2-step refinement",
           "Hard ML (QPSK)", "Ours (dual source)")
    d.line([(1231, 529), (1258, 529)], SLATE, 1.8)
    d.line([(1244, 529), (1244, 483)], RED, 2.7)
    d.dot(1244, 483, 4.5, RED)
    d.line([(1231, 517), (1258, 517)], MUTED, 1.8, dash=True)
    t(1270, 488, r"$-0.80$ dB @ $-2$ dB", NOTE, INK, "−0.80 dB @ −2 dB", align="left")
    t(1270, 524, r"No $1/(3\cdot2^{2b})$ floor", NOTE, SLATE,
      "No 1/(3·2^{2b}) floor", align="left")
    t(1625, 490, r"$\sigma_{\mathrm{tot}}{=}\sqrt{\scriptstyle v_{\mathrm{post}}{+}\frac{1}{3{\cdot}2^{2b}}}$",
      BODY, INK, "σ_{tot}=√(v_{post}+1/(3·2^{2b}))")
    t(1770, 490, "(17)", NOTE, SLATE)
    t(1647, 533, r"Masked $\mathbf M_k=0\Rightarrow\sigma=1$", NOTE, NAVY,
      "Masked M_{k} = 0 ⇒ σ = 1")
    pam_plot(d, 1363, 4, -2)
    pam_plot(d, 1659, 1, 18)

    d.group = "3 · Shared Euler update"
    d.line([(1511, 562), (1511, 771)], RULE, 1.6)
    d.line([(1659, 782), (1659, 790), (1300, 790), (1300, 841)],
           NAVY, 2.1, arrow=True, radius=5)
    d.line([(1363, 782), (1363, 790)], NAVY, 2.1)
    d.dot(1363, 790, 3.5, NAVY)
    t(1320, 817, "Shared UCLR", BODY, NAVY, bold=True, align="left")
    t(1799, 817, r"$r_{\mathrm{cube}}=0.984$ at 8 dB", NOTE, SLATE,
      "r_{cube} = 0.984 at 8 dB", align="right")
    d.box(1223, 844, 154, 84, GREY, radius=3)
    t(1300, 869, r"$[\mathbf{Z}^{(n)},\mathbf{Z}^{(0)},$", BODY, INK, "[Z^{(n)}, Z^{(0)},")
    t(1300, 905, r"$\boldsymbol{\Sigma}_{\mathrm{map}},\mathbf{M}_k]$", BODY, INK, "Σ_{map}, M_{k}]")
    d.arrow(1379, 888, 1398, 888, INK, 2.1)
    d.box(1400, 844, 68, 84, NAVY, radius=6)
    t(1434, 888, r"$1\!\times\!1$", BODY, WHITE, "1×1")
    d.arrow(1470, 888, 1489, 888, INK, 2.1)
    for j in (12, 8, 4):
        d.line([(1491+j, 852), (1491+j, 852-j), (1733+j, 852-j), (1733+j, 928-j),
                (1733, 928-j)], MUTED, 1.4, radius=2)
    d.box(1491, 852, 242, 76, GREY, MUTED, 1.4, 5)
    t(1612, 874, r"$4\times$ (DWConv7", NOTE, INK, "4 × (DWConv7")
    t(1612, 905, "+ W-MSA + AdaLN-0)", NOTE, NAVY)
    d.arrow(1746, 888, 1763, 888, INK, 2.1)
    d.dot(1781, 888, 17, WHITE, INK, 2.4)
    d.line([(1771, 888), (1791, 888)], INK, 2.6)
    d.line([(1781, 878), (1781, 898)], INK, 2.6)
    d.line([(1300, 928), (1300, 941), (1781, 941), (1781, 907)],
           NAVY, 2.1, arrow=True, radius=5)
    t(1511, 966, r"Euler $(N=2)\quad\mathbf Z^{(n+1)}=\mathbf Z^{(n)}+\mathcal F_\theta/N$",
      BODY, INK, "Euler (N = 2)    Z^{(n+1)} = Z^{(n)} + F_{θ}/N")
    # Full-system timing refers to policy G, the ROI to parameter-free E.
    t(1511, 1015, r"Full system (G)$\,{\cdot}\,$37.55 ms$\,{\cdot}\,{>}26$ fps (A800, $256^2$)",
      BODY, NAVY, "Full system (G) · 37.55 ms · >26 fps (A800, 256²)", bold=True)


def build():
    d = Drawing()
    d.line([(14, 348), (W-14, 348)], RULE, 1.8)
    for x in (605, 1209):
        d.line([(x, 361), (x, 1029)], RULE, 1.8)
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
\usetikzlibrary{arrows.meta}
% Keep indices as well as annotations legible at the physical print width.
\DeclareMathSizes{8.5}{8.5}{6.5}{6.5}
\DeclareMathSizes{7.1}{7.1}{6.5}{6.5}
\DeclareMathSizes{6.5}{6.5}{6.5}{6.5}
\newsavebox{\figbox}
\newcommand{\figlabel}[1]{%
  \sbox{\figbox}{#1}%
  \typeout{FigBounds: \the\wd\figbox,\the\ht\figbox,\the\dp\figbox}%
  \usebox{\figbox}}"""]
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
            lines.append(rf"\node[anchor={anchor},text=C{a.fill},font={{{font}}}] at {pos} {{\figlabel{{{a.tex}}}}};")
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
            style.append(r"-{Latex[length=1.05mm,width=.9mm]}")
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
        actual = {round(span["size"], 2) for span in p.get_texttrace()}
        expected = {round(size*72/254, 2) for size in (HEAD, BODY, NOTE)}
        if actual != expected:
            raise ValueError(f"Unexpected PDF point sizes: {actual}, expected {expected}")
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


def native_runs(a):
    """Keep the retained MSBs and discarded suffix visually distinct."""
    match = re.fullmatch(r"([01]+)\|([01]+)_\{2\}", a.native)
    if match:
        yield match[1], "", NAVY, True
        yield match[2], "", MUTED, False
        yield "2", "sub", MUTED, False
    elif re.fullmatch(r"[01]{4}_\{2\}", a.native):
        yield a.native[:4], "", NAVY, True
        yield "2", "sub", NAVY, False
    else:
        for text, script in runs(a.native):
            yield text, script, a.fill, a.bold


def measure_labels(items, folder):
    """Read the actual TeX boxes, including script depths, accents and radicals."""
    log = (folder/(NAME+".log")).read_text(errors="replace")
    boxes = re.findall(r"FigBounds: ([\d.]+)pt,([\d.]+)pt,([\d.]+)pt", log)
    labels = [a for a in items if a.kind == "text"]
    for a, (w, h, depth) in zip(labels, boxes, strict=True):
        a.extent = float(w)*POINT, (float(h)+float(depth))*POINT
    return labels


def label_bounds(a):
    x, y = a.points[0]
    w, h = a.extent
    x -= {"left": 0, "center": w/2, "right": w}[a.align]
    return x, y-h/2, w, h, a.size


def intersects(start, end, bounds, pad):
    """Clip a finite segment to the padded label rectangle on each axis."""
    lo, hi = 0., 1.
    for a, b, left, size in zip(start, end, bounds[:2], bounds[2:4]):
        right = left+size+pad
        left -= pad
        if max(a, b) <= left or min(a, b) >= right:
            return False
        if a != b:
            u, v = (left-a)/(b-a), (right-a)/(b-a)
            lo, hi = max(lo, min(u, v)), min(hi, max(u, v))
            if lo > hi:
                return False
    return True


def arrowhead(points):
    """Triangle enclosing the TikZ tip, also used for native arrowheads."""
    (u, v), (x, y) = points[-2:]
    length = math.hypot(x-u, y-v)
    dx, dy = (x-u)/length, (y-v)/length
    return [(x, y)]+[(x-10.5*dx+sign*4.5*dy, y-10.5*dy-sign*4.5*dx) for sign in (-1, 1)]


def native_items(items):
    # Office and mxGraph scale default arrowheads with stroke width, swallowing
    # short shafts. Split out a true-size, editable tip in the same group.
    for a in items:
        if a.arrow:
            tip = arrowhead(a.points)
            stop = tuple(.2*x+.4*y+.4*z for x, y, z in zip(*tip))
            yield replace(a, points=a.points[:-1]+[stop], arrow=False)
            yield Item(a.group, "polygon", tip, fill=a.stroke)
        else:
            yield a


def near_geometry(a, bounds):
    # Borders of filled label backgrounds count too. Only the uniform interior
    # of a container or badge may sit behind its own text.
    pad = CLEARANCE + (a.width/2 if a.stroke else 0)
    pts = a.points
    x, y = pts[0]
    if a.kind == "dot":
        left, top, w, h, _ = bounds
        return math.hypot(max(0, left-x, x-left-w), max(0, top-y, y-top-h)) < a.radius+pad
    if a.kind in ("rect", "image"):
        w, h = pts[1]
        pts = [(x, y), (x+w, y), (x+w, y+h), (x, y+h), (x, y)]
        left, top, width, height, _ = bounds
        if x <= left <= x+w and y <= top <= y+h:
            if a.kind == "image":
                return True
            if a.radius:
                # Keep even the padded corners inside a rounded container.
                dx = min(left-x, x+w-left-width)-pad
                dy = min(top-y, y+h-top-height)-pad
                if math.hypot(max(0, a.radius-dx), max(0, a.radius-dy)) > a.radius:
                    return True
    elif a.kind == "polygon":
        pts = pts+[pts[0]]
        # A label wholly inside a filled plot would miss every edge.
        left, top = bounds[:2]
        if a.fill and sum((v > top) != (t > top) and
                          left < u+(s-u)*(top-v)/(t-v)
                          for (u, v), (s, t) in itertools.pairwise(pts)) % 2:
            return True
    if a.arrow:
        if any(intersects(p, q, bounds, CLEARANCE) for p, q in itertools.combinations(arrowhead(pts), 2)):
            return True
    return any(intersects(p, q, bounds, pad) for p, q in itertools.pairwise(pts))


def check_geometry(items, folder):
    labels = measure_labels(items, folder)
    geometry = [a for a in items if a.kind != "text"]
    failures = []
    for i, label in enumerate(labels):
        bounds = label_bounds(label)
        x, y, w, h, size = bounds
        if size not in (HEAD, BODY, NOTE) or min(x, y, W-x-w, H-y-h) < CLEARANCE:
            failures.append(f"font or margin: {label.native}")
        for other in labels[:i]:
            u, v, width, height, _ = label_bounds(other)
            if x < u+width and u < x+w and y < v+height and v < y+h:
                failures.append(f"overlap: {other.native} / {label.native}")
        for shape in geometry:
            if near_geometry(shape, bounds):
                failures.append(f"clearance: {label.native} / {shape.kind} {shape.points[:2]}")
    if failures:
        raise ValueError("\n".join(failures))
    print(f"{len(labels)} measured labels, no overlaps, 0.8 mm artwork clearance")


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
        # Office renders baseline-shifted runs at 58% of the declared size.
        # Compensate for that and the extra leading in mixed-size paragraphs.
        y -= 8.5 if "_{" in a.native or "^{" in a.native else 1.4
        box = shapes.add_textbox(*xy((x, y)), u(w), u(h))
        tf = box.text_frame
        tf.margin_top = tf.margin_bottom = tf.margin_left = tf.margin_right = 0
        tf.word_wrap, tf.auto_size = False, MSO_AUTO_SIZE.NONE
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = getattr(PP_ALIGN, a.align.upper())
        p.space_before = p.space_after = Pt(0)
        for s, script, rgb, is_bold in native_runs(a):
            run = p.add_run()
            run.text = s
            run.font.name = a.native_font
            run.font.size = u(NOTE/.58 if script else size)
            run.font.bold = is_bold
            run.font.color.rgb = RGBColor.from_string(rgb)
            if script:
                run._r.get_or_add_rPr().set("baseline", "-10500" if script == "sub" else "16500")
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
                      "startArrow=none;endArrow=none;")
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
                         f"fontFamily={a.native_font};fontSize={size:.2f};fontColor=#{a.fill};"
                         f"fontStyle={int(a.bold)};spacing=0;strokeColor=none;fillColor=none;")
                spans = []
                for txt, sub, rgb, is_bold in native_runs(a):
                    span = html.escape(txt)
                    if is_bold and not a.bold:
                        span = f"<b>{span}</b>"
                    if sub:
                        span = f'<{sub} style="font-size:{NOTE:.2f}px">{span}</{sub}>'
                    if rgb != a.fill:
                        span = f'<span style="color:#{rgb}">{span}</span>'
                    spans.append(span)
                cell.set("value", "".join(spans).replace("  ", "&nbsp;&nbsp;"))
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
        check_geometry(items, folder)
        render(folder)
        native = list(native_items(items))
        powerpoint(native, folder)
        drawio(native, folder)
        return
    with tempfile.TemporaryDirectory(prefix="figB0-") as tmp:
        folder = Path(tmp)
        (folder/"assets").mkdir()
        assert {a.native for a in items if a.kind == "image"} == set(CROPS)
        for name, digest in CROPS.items():
            path = PAPER/"assets"/name
            if path.is_symlink() or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Expected original, regular PNG asset: {path}")
            shutil.copyfile(path, folder/"assets"/name)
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
