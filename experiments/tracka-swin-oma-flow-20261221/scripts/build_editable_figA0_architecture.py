"""Figure 1. One drawing for TikZ, PowerPoint and diagrams.net.

Coordinates have a top-left origin. Units (including type and stroke sizes)
are half big points. Only the Kodak crops and their detail views are bitmap assets.
Run v31_plate.py on CPU before rebuilding all six formats.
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
import sys


os.environ["CUDA_VISIBLE_DEVICES"] = ""
from v31_publication_data import (FIG, CACHE, D, W, H, CAL, latency, gate_rates, constellation)

STEM = "figA0_system_architecture"
INSET = 20
WIDTH, HEIGHT = 1348 + 2*INSET, 977 + 2*INSET

INK, WIRE, SUB = "162638", "283E56", "445B73"
RULE, WHITE = "BACAD8", "FFFFFF"
BLUE, TEAL, PURPLE, GOLD = "1B5AA3", "117864", "6A3D9A", "9C4A08"

# Top, bottom and outline colors (harmonized semantic palette across Fig. 1-7)
ICE = ("FFFFFF", "F2F7FC", "96B3CC")
SKY = ("F4F9FF", "D6E8FC", "4D88C8")
MINT = ("F3FCF9", "CEEEE5", "429B86")
IRIS = ("FAF7FF", "E1D9FA", "9476CC")
HONEY = ("FFFAF3", "FDE3C4", "D4833E")
SLATE = ("F5F8FC", "DAE3F0", "7D95AE")
PAPER = ("FFFFFF", "F9FCFF", "ADC1D3")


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
ROI = (102, 114, 228, 177)
ENDPOINTS = ("kodim08_det_a0", "kodim08_perc_a1")
AMBER = "B8500B"
RINGS = ("B2182B", "C97A10", "117864", "1B5AA3")


def badge(d, x, y, n, color, radius=16):
    d.circle(x, y, radius, color)
    d.label(x, y, radius*1.8, str(n), radius*1.34, color=WHITE, bold=True)


def taper(d, x, y, w, full, narrow, palette, expand=False):
    a, b = (narrow, full) if expand else (full, narrow)
    d.add("poly", points=[(x, y-a/2), (x+w, y-b/2), (x+w, y+b/2), (x, y+a/2)],
          fill=palette[0], end=palette[1], stroke=palette[2], lw=1.45)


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
        (1, 335, 128, "Chu probes", "1.56% pilots", SKY, BLUE),
        (2, 584, 148, "Gated WL-DA", "Direct anchor", MINT, TEAL),
        (3, 754, 151, "α-refinement", "One pass", HONEY, AMBER),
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
    for x, y, w, text in [(315, 211, 123, "AWGN (10 dB)"), (445, 211, 129, "Rapp PA"),
                           (581, 211, 149, "Impulsive noise"), (315, 246, 150, "I/Q imbalance"),
                           (472, 246, 258, "Multipath + stale CQI")]:
        d.solid(x, y, w, 29, "FDF3F5", r=5, stroke="D6A6B2", lw=1.05)
        d.label(x+w/2, y+14.5, w-3, text, 16, color="7A283B")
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
    """Tint the three mechanism backgrounds with crisp header accents, preserving gutters as wire routes."""
    for j, (x, w, title, color, fill, edge) in enumerate([
        (0, 370, "2D Chu-CO-4Ring", BLUE, "F4F9FF", "A9C5E2"),
        (382, 485, "Direct-anchored WL-DA", TEAL, "F2FBF8", "A1CCC1"),
        (879, 469, "Single-pass α-refinement", AMBER, "FFFAF3", "E5C4A3"),
    ], 1):
        d.group = f"{j} {title}"
        d.solid(x, 240, w, 624, fill, r=9, stroke=edge, lw=1.15)
        d.solid(x+14, 240, w-28, 4.5, color, r=2)
        badge(d, x+32, 276, j, color, 19)
        d.label(x+62, 276, w-72, title, 23.5, tex=title.replace("α", r"$\alpha$"),
                bold=True, color=color, align="left")


def probe(d):
    d.group = "Column envelopes before and after the unitary IFFT"
    d.origin(0, -11)
    v = constellation()
    for cx, label in [(92, "Frequency"), (275, "Time")]:
        d.label(cx,331,156,label,18,bold=True)
        for j,(z,color) in enumerate(zip(v,RINGS)):
            y=365+30*j
            for b in range(16):
                size=1.25+2.12*abs(z)
                d.circle(cx+(b-7.5)*9.2,y,size,color)
    d.arrow((169,410),(198,410),color=BLUE)
    d.label(185,487,346,"Chu outer product   ·   16-point IFFT",18,bold=True,color=BLUE)
    d.label(185,521,345,"c_{b} = exp(−jπb²/16)    P = cvᵀ",20,
            tex=r"$c_b=\exp(-j\pi b^2/16)\qquad P=cv^\mathsf{T}$")
    d.label(185,552,350,"r = ["+", ".join(f"{abs(z):.3f}" for z in v)+"]",18)
    d.label(185,582,345,"u₄ = 1.96 ≤ 2    G₁₂ = 0    κ = 1",20,
            tex=r"$u_4=1.96\leq 2\quad G_{12}=0\quad\kappa=1$")
    d.box(15,605,340,76,SKY)
    d.label(185,627,336,f"{D['pilots'][W]['max_column_papr_db']:.0f} dB pilot PAPR per column",18.8,bold=True,color=BLUE)
    d.label(185,657,336,"Same radial PA law in both domains",17.6)
    d.label(185,710,345,"0 learned pilot parameters",18.4,bold=True)
    d.path((17,738),(353,738),color=RULE,lw=1.2)
    d.group = "Unitary payload scrambling"
    for j in range(4):
        theta=math.pi/2*j
        d.circle(64+32*math.cos(theta),799-32*math.sin(theta),5,BLUE)
    d.circle(64,799,32,None,stroke=BLUE,lw=1.2)
    d.path((44,799),(84,799),color=RULE)
    d.path((64,779),(64,819),color=RULE)
    d.label(232,769,254,"Unitary QPSK payload",18.5,color=BLUE,bold=True)
    d.label(232,800,250,"Sign flips and I/Q swaps",17.5)
    d.label(232,831,255,"Bit-exact inverse",18,bold=True)


def frontend(d):
    d.origin(382,-11)
    d.group="Direct analytical anchor"
    d.box(18,316,449,90,MINT)
    d.label(242,339,436,"Pilot fit + payload circularity",19.6,color=TEAL,bold=True)
    d.label(242,377,435,"R − 2 noise DOF   ·   gate [0.0248, 0.0497]",18,
            tex=rf"$R-2$ noise DOF $\cdot$ gate $[{CAL['tau_low']:.4f}, {CAL['tau_high']:.4f}]$")
    for cx in (126,359):
        d.arrow((cx,406),(cx,438))
    d.box(18,438,217,87,ICE)
    d.label(126,461,210,"Subband LMMSE",18.5,bold=True)
    d.label(126,496,214,"(1−g_{WL}) smoothing",18,tex=r"$(1-g_{\rm WL})$ smoothing")
    d.box(251,438,216,87,MINT)
    d.label(359,461,210,"WL correction",18.5,bold=True)
    d.label(359,496,212,"g_{WL}(S_{WL} − S_{LMMSE})",19,tex=r"$g_{\rm WL}(S_{\rm WL}-S_{\rm LMMSE})$")
    for cx in (126,359):
        d.arrow((cx,525),(cx,559),(242+(-14 if cx==126 else 14),559))
    d.op(242,559,r=14)
    d.label(242,599,448,"S_{anchor} = S_{LMMSE} + ΔS_{WL}",21,tex=r"$S_{\rm anchor}=S_{\rm LMMSE}+\Delta S_{\rm WL}$",color=TEAL)
    d.group="Learned residual and context"
    d.arrow((242,619),(242,640))
    d.box(18,640,449,86,MINT)
    d.label(242,663,441,"64-probe Transformer   ·   2 layers   ·   d = 128",18,bold=True,color=TEAL)
    d.label(242,701,438,"Radial polynomial + gated symbol residual",18)
    d.arrow((242,726),(242,748))
    d.box(18,748,449,47,ICE)
    d.label(242,771,436,"Inverse QPSK   ·   operator and uncertainty",18,bold=True)
    d.label(242,830,445,"O((BR)² + B N_{d})",22,tex=r"$O((BR)^2+B N_d)$",color=TEAL)


def refinement(d):
    d.origin(879,-11)
    d.group="Latent refinement and bypass"
    d.box(21,316,426,72,SLATE)
    d.label(234,338,418,"Zero-filled latent z₀",20,tex=r"Zero-filled latent $z_0$",bold=True)
    d.label(234,366,419,"320 channels   ·   public support",17.8)
    d.arrow((155,388),(155,435))
    d.box(21,435,268,94,HONEY)
    d.label(155,462,260,"One refinement pass",19,bold=True,color=AMBER)
    d.label(155,500,259,"α · A(z₀ + Δz)",19,tex=r"$\alpha\cdot A(z_0+\Delta z)$")
    d.arrow((155,529),(155,570),(340,570))
    d.arrow((355,388),(355,417))
    d.box(304,417,138,110,ICE)
    d.arrow((355,527),(355,554))
    d.label(373,455,147,"Bypass",18,bold=True)
    d.label(373,499,143,"(1 − α)z₀",19,tex=r"$(1-\alpha)z_0$")
    d.op(355,570,r=15)
    d.arrow((355,585),(355,625))
    d.group="Decoder adaptation"
    d.box(21,625,426,102,HONEY)
    d.label(234,650,414,"SwinJSCC + rank-24 decoder LoRA",19,bold=True,color=AMBER)
    d.label(234,694,415,"W(α) = W₀ + αBA",21,tex=r"$W(\alpha)=W_0+\alpha BA$")
    d.lock(60,692,1.1)
    d.label(234,769,446,"α = 0    Exact distortion bypass",18.5,
            tex=r"$\alpha=0$\quad Exact distortion bypass",bold=True,color=BLUE)
    d.path((28,799),(442,799),color=RULE,lw=1.2)
    d.label(234,829,442,"α = 1    Perceptual endpoint",18.5,
            tex=r"$\alpha=1$\quad Perceptual endpoint",bold=True,color=AMBER)


def make_scene():
    d=Drawing()
    d.origin(0,-73)
    overview(d)
    endpoints(d)
    d.origin(0,-11)
    zones(d)
    probe(d)
    frontend(d)
    refinement(d)
    d.origin(0,0)
    d.group="Validation gate and equalizer complexity"
    fp,tp=gate_rates()
    d.label(351,889,697,f"Validation-calibrated gate   ·   {fp:.2%} proper saturation   ·   {tp:.0%} I/Q-skew activation",18.0,color=TEAL,bold=True)
    d.label(1020,889,653,"Pilot-only equalizer   ·   linear payload scaling   ·   zero channel feedback",18.0,bold=True)
    # Separate the shared link label from the signal path.
    for item in d.items:
        if "points" in item:
            item["points"]=[(x,y+64) for x,y in item["points"]]
        else:
            item["y"]+=64
    d.group="System overview"
    d.label(674,20,1260,"One pilot bank for single-carrier and OFDM links",27,bold=True)
    d.path((0,20),(302,20),color=RULE,lw=1.3)
    d.path((1046,20),(1348,20),color=RULE,lw=1.3)
    return dict(width=WIDTH,height=HEIGHT,assets=str(FIG/"assets"),items=d.items)


def prepare_images(work):
    from PIL import Image
    work.mkdir()
    for name in ("kodim08_src",*ENDPOINTS):
        with Image.open(CACHE/(name+".png")) as photo:
            crop=photo.crop((443,112,768,372))
            crop.save(work/(name+".png"))
            if name in ENDPOINTS:
                crop.crop(ROI).save(work/(name+"_detail.png"))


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


def build_all_figA0(extra_png_paths: list[Path] | None = None):
    """Publish only once every exporter has succeeded, avoiding stale siblings."""
    scene = make_scene()
    paths = {ext: FIG / f"{STEM}.{ext}" for ext in ("tex", "pdf", "png", "svg", "pptx", "drawio")}
    with tempfile.TemporaryDirectory(dir=FIG) as work:
        td = Path(work)
        prepare_images(td / "assets")
        scene["assets"] = str(td / "assets")
        (td / paths["tex"].name).write_text(tikz_source(scene), encoding="utf-8")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        if os.getenv("TIKZ_SKILL_DIR"):
            checker = Path(os.environ["TIKZ_SKILL_DIR"])/"scripts/check_tikz_safety.py"
            subprocess.run([sys.executable, str(checker), str(td/paths["tex"].name)],check=True)
        subprocess.run(["tectonic", "--only-cached", paths["tex"].name], cwd=td, check=True, env=env)
        desc = td / "scene.json"
        desc.write_text(json.dumps(scene), encoding="utf-8")
        uv = ["uv", "run", "--offline", "--python", os.getenv("UV_PYTHON", "3.12"), "--with"]
        subprocess.run([*uv, "pymupdf", "python", str(Path(__file__).resolve()),
                        "--export-pdf", str(td / paths["pdf"].name), str(desc)], check=True, env=env)
        subprocess.run([*uv, "python-pptx", "--with", "pillow", "python",
                        str(Path(__file__).with_name("figA0_native.py")), str(desc),
                        str(td / paths["pptx"].name), str(td / paths["drawio"].name)],
                       check=True, env=env)
        for picture in (td/"assets").glob("*.png"):
            picture.replace(FIG/"assets"/picture.name)
        for output in paths.values():
            (td / output.name).replace(output)
    for extra in extra_png_paths or []:
        if extra.resolve() != paths["png"].resolve():
            shutil.copy2(paths["png"], extra)
    print("Built", ", ".join(path.name for path in paths.values()))
    return paths


if __name__ == "__main__":
    if sys.argv[1:2] == ["--export-pdf"]:
        export_pdf(Path(sys.argv[2]), json.loads(Path(sys.argv[3]).read_text()))
    else:
        build_all_figA0()
