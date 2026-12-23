"""CVPR / IEEE JSAC / TCCN Publication-Grade Multi-Format Editable Architecture Generator
for Track A (`Swin-OMA-Flow`).

Visual design synthesized from flagship vision & semantic communication architecture figures
(Restormer CVPR 2022 Fig. 2, ControlNet ICCV 2023 Fig. 2, MambaJSCC Fig. 1, SwinJSCC Fig. 5)
and our refined GPT Image reference (`gpt_image_arch_v2_cvpr.png`):
  - Frameless pure-white canvas, ultra-delicate 0.55pt slate hairlines, TeX Gyre Heros
    (Helvetica) regular typography paired with IEEE `newtxmath` symbols.
  - Left 61% (a): Symmetric folded U-turn Transmitter (top, L->R) & Receiver (bottom, R->L)
    pipeline with translucent 3D multi-slice aqua feature pyramids, 16x256 multi-ring frame &
    4-ring polar plot, 4 vector RF impairment mini-curves, and natural 5:4 `kodim08` alpha=0/1
    reconstructions with a sleek D-P slider.
  - Right 39% (b, c, Legend): Stage-1A dual-anchor WL-DA & zero-residual gated micro-circuit,
    Stage-1B ControlNet-style Locked Base (with vector padlock) + contracting/expanding Rank-24
    LoRA (A -> x alpha -> B), and clean 2x2 operator/parameter legend.

Outputs SIX synchronized files in `figures/`:
  1. `figA0_system_architecture.tex`    : Clean standalone editable LaTeX/TikZ vector source
  2. `figA0_system_architecture.pdf`    : Vector PDF (Helvetica + IEEE newtxmath)
  3. `figA0_system_architecture.svg`    : Editable-text vector SVG (`text_as_path=False`)
  4. `figA0_system_architecture.png`    : 600-DPI publication raster preview
  5. `figA0_system_architecture.pptx`   : Native editable PowerPoint slide (`python-pptx`)
  6. `figA0_system_architecture.drawio` : Native click-and-drag Draw.io / diagrams.net XML
"""
from __future__ import annotations

import base64
from html import escape as xml_escape
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any

from PIL import Image, ImageDraw

THIS_DIR = Path(__file__).resolve().parent
EXP_ROOT = THIS_DIR.parent
FIG_DIR = EXP_ROOT / "figures"
ASSET_DIR = FIG_DIR / "assets"
RES_PATH = EXP_ROOT / "results/results_trackA_phase3_complete.json"

# Master coordinate grid: 25.4 cm x 12.0 cm (2.12:1 sleek CVPR double-column aspect)
W_CM = 25.4
H_CM = 12.0


def _ensure_fallback_thumb(path: Path, kind: str) -> bytes:
    if path.exists():
        return path.read_bytes()
    img = Image.new("RGB", (325, 260), (224, 236, 248))
    drw = ImageDraw.Draw(img)
    drw.rectangle([0, 0, 325, 110], fill=(118, 174, 230))
    drw.polygon([(0, 140), (115, 52), (225, 140)], fill=(236, 243, 250))
    drw.polygon([(125, 140), (235, 66), (325, 140)], fill=(212, 226, 240))
    drw.rectangle([0, 140, 325, 260], fill=(198, 180, 158))
    step = 20 if kind != "det" else 28
    for y in range(152, 246, step):
        for x in range(18, 304, step):
            col = (118, 86, 62) if kind != "det" else (148, 126, 108)
            drw.rectangle([x, y, x + 11, y + 13], fill=col)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buf.getvalue())
    return buf.getvalue()


def _load_thumbs() -> dict[str, tuple[Path, bytes, str]]:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    mapping = {
        "src": ASSET_DIR / "kodim08_src.png",
        "det": ASSET_DIR / "kodim08_det_a0.png",
        "perc": ASSET_DIR / "kodim08_perc_a1.png",
    }
    out: dict[str, tuple[Path, bytes, str]] = {}
    for k, p in mapping.items():
        raw = _ensure_fallback_thumb(p, k)
        out[k] = (p, raw, base64.b64encode(raw).decode("ascii"))
    return out


def _get_radii(res: dict[str, Any] | None) -> list[float]:
    if res and "learned_probe_geometry" in res:
        vals = res["learned_probe_geometry"].get("radii_per_ring_mean")
        if vals and len(vals) == 4:
            return [float(v) for v in vals]
    return [0.41, 0.78, 1.11, 1.41]


# ==============================================================================
# 1. Clean Standalone Editable LaTeX/TikZ Source (`figA0_system_architecture.tex`)
# ==============================================================================

def build_tikz_source(res: dict[str, Any] | None, asset_rel_prefix: str = "assets") -> str:
    radii = _get_radii(res)
    r_str = f"{radii[0]:.2f},{radii[1]:.2f},{radii[2]:.2f},{radii[3]:.2f}"
    rmax = max(radii[-1], 1e-6)
    rn = [rv / rmax for rv in radii]

    # Precompute 16 polar probe coordinates around (12.72, 9.14), R_plot = 0.66 cm
    polar_dots: list[str] = []
    ring_cnames = ["cRingA", "cRingB", "cRingC", "cRingD"]
    for idx_r, nr in enumerate(rn):
        rr = 0.66 * nr
        polar_dots.append(f"  \\draw[{ring_cnames[idx_r]}, line width=0.55pt, densely dashed] (12.72, 9.14) circle ({rr:.3f}cm);")
        for q_i in range(4):
            ang_deg = math.degrees(0.32 + idx_r * 0.42 + q_i * (math.pi * 0.5))
            px = 12.72 + rr * math.cos(math.radians(ang_deg))
            py = 9.14 + rr * math.sin(math.radians(ang_deg))
            polar_dots.append(f"  \\filldraw[fill={ring_cnames[idx_r]}, draw=white, line width=0.3pt] ({px:.3f}, {py:.3f}) circle (1.35pt);")
    polar_tikz = "\n".join(polar_dots)

    # Precompute 8x7 fine subband-slot grid at x=10.38..11.44, y=8.42..9.86
    grid_cells: list[str] = []
    gx0, gy0, cw, ch = 10.38, 8.42, 0.152, 0.184
    for ri in range(8):
        for ci in range(7):
            x_c = gx0 + ci * cw
            y_c = gy0 + (7 - ri) * ch
            if ci < 2:
                fc = "cLilacFill!95!cLilacBorder" if (ri + ci) % 2 == 0 else "cBlueFill!95!cBlueBorder"
            elif ci < 6:
                fc = "cMintFill!92!cMintBorder" if (ri + ci) % 2 == 0 else "cAquaSlab!32!white"
            else:
                fc = "cGoldFill"
            grid_cells.append(
                f"  \\filldraw[fill={fc}, draw=cSlateLine!65, line width=0.28pt, rounded corners=0.4pt] "
                f"({x_c:.3f},{y_c:.3f}) rectangle ({x_c + cw - 0.022:.3f},{y_c + ch - 0.025:.3f});"
            )
    grid_tikz = "\n".join(grid_cells)

    return rf"""\documentclass[tikz,border=3pt]{{standalone}}
\usepackage[T1]{{fontenc}}
\usepackage{{tgheros}}
\usepackage{{newtxmath}}
\usepackage{{graphicx}}
\renewcommand{{\familydefault}}{{\sfdefault}}
\usetikzlibrary{{arrows.meta,positioning,calc,shapes.geometric,fit,backgrounds,shadings}}

% --- Modern CVPR / NeurIPS / IEEE JSAC Desaturated Pastel Palette ---
\definecolor{{cInk}}{{HTML}}{{1E293B}}
\definecolor{{cSubInk}}{{HTML}}{{475569}}
\definecolor{{cSlateLine}}{{HTML}}{{94A3B8}}
\definecolor{{cCardBg}}{{HTML}}{{F7FAFC}}
\definecolor{{cCardBorder}}{{HTML}}{{CBD5E1}}

\definecolor{{cAquaSlab}}{{HTML}}{{5BC8D2}}
\definecolor{{cAquaEdge}}{{HTML}}{{24828D}}
\definecolor{{cMaskSlab}}{{HTML}}{{DCE3EC}}
\definecolor{{cMaskEdge}}{{HTML}}{{7C8B9E}}

\definecolor{{cBlueFill}}{{HTML}}{{DFEEFC}}
\definecolor{{cBlueBorder}}{{HTML}}{{6B9FD4}}
\definecolor{{cMintFill}}{{HTML}}{{DEF3EA}}
\definecolor{{cMintBorder}}{{HTML}}{{5DAE8B}}
\definecolor{{cLilacFill}}{{HTML}}{{ECE5FA}}
\definecolor{{cLilacBorder}}{{HTML}}{{8E75CC}}
\definecolor{{cGoldFill}}{{HTML}}{{FDF0D5}}
\definecolor{{cGoldBorder}}{{HTML}}{{D4963B}}
\definecolor{{cCoralFill}}{{HTML}}{{FCF1F0}}
\definecolor{{cCoralBorder}}{{HTML}}{{D9928E}}
\definecolor{{cLockFill}}{{HTML}}{{E9EEF4}}
\definecolor{{cLockBorder}}{{HTML}}{{8595A8}}

\definecolor{{cRingA}}{{HTML}}{{D65F8E}}
\definecolor{{cRingB}}{{HTML}}{{E09132}}
\definecolor{{cRingC}}{{HTML}}{{2E9C95}}
\definecolor{{cRingD}}{{HTML}}{{3875C8}}

% Helper macro: 3D translucent isometric feature-map slab stack (#1=x, #2=y_mid, #3=depth_w, #4=height, #5=count)
\newcommand{{\drawAquaStack}}[5]{{%
  \foreach \i in {{1,...,#5}} {{%
    \pgfmathsetmacro{{\ox}}{{(\i-1)*0.095}}%
    \pgfmathsetmacro{{\oy}}{{(\i-1)*0.065 - (#5-1)*0.0325}}%
    \pgfmathsetmacro{{\yb}}{{#2 - 0.5*#4 + \oy}}%
    \pgfmathsetmacro{{\yt}}{{#2 + 0.5*#4 + \oy}}%
    \filldraw[fill=cAquaSlab, fill opacity=0.38, draw=cAquaEdge, line width=0.45pt, rounded corners=0.6pt]
      (#1+\ox, \yb) -- (#1+\ox+#3, \yb+0.20*#4) -- (#1+\ox+#3, \yt+0.20*#4) -- (#1+\ox, \yt) -- cycle;
  }}%
}}

% Helper macro: Stage-4 nested CBR stack (rear gray masked + front aqua active k channels)
\newcommand{{\drawNestedLatentStack}}[4]{{%
  \foreach \i in {{1,2,3}} {{%
    \pgfmathsetmacro{{\ox}}{{(\i-1)*0.085}}%
    \pgfmathsetmacro{{\oy}}{{(\i-1)*0.055 - 0.11}}%
    \pgfmathsetmacro{{\yb}}{{#2 - 0.5*#4 + \oy}}%
    \pgfmathsetmacro{{\yt}}{{#2 + 0.5*#4 + \oy}}%
    \filldraw[fill=cMaskSlab, fill opacity=0.65, draw=cMaskEdge, line width=0.42pt, rounded corners=0.6pt]
      (#1+\ox, \yb) -- (#1+\ox+#3, \yb+0.20*#4) -- (#1+\ox+#3, \yt+0.20*#4) -- (#1+\ox, \yt) -- cycle;
  }}%
  \foreach \i in {{4,5}} {{%
    \pgfmathsetmacro{{\ox}}{{(\i-1)*0.085}}%
    \pgfmathsetmacro{{\oy}}{{(\i-1)*0.055 - 0.11}}%
    \pgfmathsetmacro{{\yb}}{{#2 - 0.5*#4 + \oy}}%
    \pgfmathsetmacro{{\yt}}{{#2 + 0.5*#4 + \oy}}%
    \filldraw[fill=cAquaSlab, fill opacity=0.52, draw=cAquaEdge, line width=0.48pt, rounded corners=0.6pt]
      (#1+\ox, \yb) -- (#1+\ox+#3, \yb+0.20*#4) -- (#1+\ox+#3, \yt+0.20*#4) -- (#1+\ox, \yt) -- cycle;
  }}%
}}

% Helper macro: Crisp vector padlock icon at (#1=x, #2=y)
\newcommand{{\drawPadlock}}[2]{{%
  \draw[cSubInk, line width=0.65pt] (#1-0.075, #2+0.01) arc[start angle=180, end angle=0, radius=0.075cm];
  \filldraw[fill=white, draw=cSubInk, line width=0.6pt, rounded corners=0.8pt] (#1-0.115, #2-0.145) rectangle (#1+0.115, #2+0.02);
  \fill[cSubInk] (#1, #2-0.06) circle (0.85pt);
}}

\begin{{document}}
\begin{{tikzpicture}}[
  x=1cm, y=1cm,
  >= {{Latex[length=3.6pt, width=2.7pt]}},
  thinArr/.style={{->, draw=cInk!85, line width=0.62pt, rounded corners=2.5pt}},
  dashArr/.style={{->, draw=cSubInk!85, line width=0.55pt, densely dashed, rounded corners=2.5pt}},
  outerZone/.style={{fill=cCardBg, draw=cCardBorder, line width=0.58pt, rounded corners=5.5pt}},
  pillTiny/.style={{draw, line width=0.46pt, rounded corners=2.4pt, inner xsep=2.0pt, inner ysep=1.6pt, align=center, font=\fontsize{{5.1}}{{5.8}}\selectfont, text=cInk}},
  opCirc/.style={{circle, draw=cInk!85, fill=white, line width=0.62pt, minimum size=11.5pt, inner sep=0pt, font=\fontsize{{7.5}}{{8}}\selectfont\bfseries, text=cInk}},
]

% Master pure-white frameless canvas
\fill[white] (0, 0) rectangle ({W_CM:.2f}, {H_CM:.2f});

% Subtle structural dashed dividers (Left (a) vs. Right (b)/(c), and TX vs. RX horizon)
\draw[cSlateLine, line width=0.6pt, dash pattern=on 3.5pt off 2.8pt] (14.82, 0.22) -- (14.82, 11.78);
\draw[cSlateLine, line width=0.55pt, dash pattern=on 3.5pt off 2.8pt] (0.18, 5.76) -- (10.72, 5.76);
\draw[cSlateLine, line width=0.55pt, dash pattern=on 3.5pt off 2.8pt] (15.08, 6.60) -- (25.22, 6.60);

% ==============================================================================
% (a) LEFT PANEL: Symmetric Folded U-Turn Swin-OMA-Flow Transmission Pipeline
% ==============================================================================
\node[anchor=west, font=\fontsize{{9.6}}{{11}}\selectfont, text=cInk] at (0.16, 11.56)
  {{\textbf{{(a)}} Symmetric \textsf{{Swin-OMA-Flow}} Transmission Pipeline}};

% Sleek TX / RX horizon tags
\node[fill=cBlueFill, draw=cBlueBorder, line width=0.5pt, rounded corners=3.5pt, minimum width=1.62cm, minimum height=0.42cm, font=\fontsize{{6.8}}{{8}}\selectfont, text=cInk] at (1.02, 6.26) {{Transmitter}};
\node[fill=cBlueFill, draw=cBlueBorder, line width=0.5pt, rounded corners=3.5pt, minimum width=1.62cm, minimum height=0.42cm, font=\fontsize{{6.8}}{{8}}\selectfont, text=cInk] at (1.02, 5.26) {{Receiver}};

% --- 1. Source Image x (Top-Left, natural 5:4 landscape) ---
\node[font=\fontsize{{7.4}}{{8.5}}\selectfont, text=cInk] at (1.06, 10.12) {{Source $\mathbf{{x}}$}};
\node[inner sep=1.1pt, fill=white, draw=cCardBorder!90!cSubInk, line width=0.55pt, rounded corners=2pt] (imgSrc) at (1.06, 9.05)
  {{\includegraphics[width=1.72cm, height=1.38cm]{{{asset_rel_prefix}/kodim08_src.png}}}};
\node[font=\fontsize{{6.4}}{{7.5}}\selectfont, text=cSubInk] at (1.06, 8.06) {{$3\times H\times W$}};

% --- 2. SwinJSCC Encoder Card (4-Stage Hierarchical 3D Feature Pyramids) ---
\draw[outerZone] (2.16, 7.42) rectangle (10.04, 10.96);
\node[font=\fontsize{{7.4}}{{8.8}}\selectfont, text=cInk] at (6.10, 10.64)
  {{SwinJSCC Encoder $E_\phi$ \textcolor{{cSubInk}}{{(4-Stage Hierarchical, $\gamma_{{\mathrm{{nom}}}}$, $k\in\{{32,64,96\}}$)}}}};

% S1 -> Pills -> S2 -> Pills -> S3 -> Pills -> S4
\node[font=\fontsize{{5.8}}{{6.8}}\selectfont, text=cSubInk, align=center] at (2.58, 10.14) {{S1\\[-1pt]$(C_1,\tfrac{{H}}{{2}})$}};
\drawAquaStack{{2.32}}{{8.74}}{{0.23}}{{1.26}}{{3}}

\node[pillTiny, fill=cLilacFill, draw=cLilacBorder, minimum height=0.74cm] at (3.18, 8.80) {{Patch\\[-1.2pt]Merge}};
\node[pillTiny, fill=cBlueFill, draw=cBlueBorder, minimum height=0.74cm] at (3.74, 8.80) {{Swin\\[-1.2pt]Block}};

\node[font=\fontsize{{5.8}}{{6.8}}\selectfont, text=cSubInk, align=center] at (4.42, 10.14) {{S2\\[-1pt]$(C_2,\tfrac{{H}}{{4}})$}};
\drawAquaStack{{4.18}}{{8.76}}{{0.22}}{{1.02}}{{3}}

\node[pillTiny, fill=cLilacFill, draw=cLilacBorder, minimum height=0.74cm] at (5.02, 8.80) {{Patch\\[-1.2pt]Merge}};
\node[pillTiny, fill=cBlueFill, draw=cBlueBorder, minimum height=0.74cm] at (5.58, 8.80) {{Swin\\[-1.2pt]Block}};

\node[font=\fontsize{{5.8}}{{6.8}}\selectfont, text=cSubInk, align=center] at (6.26, 10.14) {{S3\\[-1pt]$(C_3,\tfrac{{H}}{{8}})$}};
\drawAquaStack{{6.00}}{{8.78}}{{0.20}}{{0.82}}{{4}}

\node[pillTiny, fill=cLilacFill, draw=cLilacBorder, minimum height=0.74cm] at (6.94, 8.80) {{Patch\\[-1.2pt]Merge}};
\node[pillTiny, fill=cBlueFill, draw=cBlueBorder, minimum height=0.74cm] at (7.49, 8.80) {{Swin\\[-1.2pt]Block}};
\node[pillTiny, fill=cMintFill, draw=cMintBorder, minimum height=0.74cm] at (8.04, 8.80) {{Chan.\\[-1.2pt]Mod}};
\node[pillTiny, fill=cGoldFill, draw=cGoldBorder, minimum height=0.74cm] at (8.58, 8.80) {{Rate\\[-1.2pt]Mod}};

\node[font=\fontsize{{5.8}}{{6.8}}\selectfont, text=cSubInk, align=center] at (9.40, 10.14) {{S4 ($\mathcal{{I}}_k$)\\[-1pt]$(320,\tfrac{{H}}{{16}})$}};
\drawNestedLatentStack{{9.08}}{{8.78}}{{0.19}}{{0.64}}
\node[font=\fontsize{{5.3}}{{6.2}}\selectfont, text=cSubInk] at (6.10, 7.68)
  {{Active $k$ channels transmitted $\cdot$ $(320{{ -}}k)$ masked}};

\draw[thinArr] (imgSrc.east) -- (2.28, 9.05);

% --- 3. 16 x 256 Multi-Ring Frame & [32,10,12] BCH AGC Card ---
\draw[outerZone, fill=white] (10.20, 7.42) rectangle (14.58, 10.96);
\node[font=\fontsize{{7.3}}{{8.6}}\selectfont, text=cInk] at (12.39, 10.64)
  {{$16\times 256$ Multi-Ring Frame $\mathbf{{X}}_f$}};

\node[font=\fontsize{{5.7}}{{6.6}}\selectfont, text=cSubInk] at (10.94, 10.16) {{$16\times 256$ Grid}};
{grid_tikz}
\node[font=\fontsize{{5.4}}{{6.2}}\selectfont, text=cSubInk] at (11.58, 9.14) {{$\cdots$}};
% Stacked 2-row mini grid legend (zero overlap with polar r=[...] caption)
\filldraw[fill=cLilacFill!95!cLilacBorder, draw=cSlateLine, line width=0.3pt] (10.38, 7.96) rectangle (10.51, 8.09);
\node[anchor=west, font=\fontsize{{5.0}}{{5.8}}\selectfont, text=cSubInk] at (10.54, 8.03) {{Pilot (1.56\%)}};
\filldraw[fill=cMintFill!92!cMintBorder, draw=cSlateLine, line width=0.3pt] (10.38, 7.64) rectangle (10.51, 7.77);
\node[anchor=west, font=\fontsize{{5.0}}{{5.8}}\selectfont, text=cSubInk] at (10.54, 7.71) {{Payload}};

% 4-Ring Polar Constellation
\node[font=\fontsize{{5.7}}{{6.6}}\selectfont, text=cSubInk] at (12.74, 10.16) {{4-Ring Probes}};
\draw[cSlateLine!80, line width=0.38pt] (12.00, 9.14) -- (13.48, 9.14);
\draw[cSlateLine!80, line width=0.38pt] (12.74, 8.40) -- (12.74, 9.88);
{polar_tikz}
\node[font=\fontsize{{5.0}}{{5.9}}\selectfont, text=cSubInk] at (12.78, 7.71) {{$r=[{r_str}]$}};

% Vertical [32,10,12] BCH AGC Pill
\node[fill=cGoldFill, draw=cGoldBorder, line width=0.52pt, rounded corners=4pt, minimum width=0.80cm, minimum height=2.04cm, align=center, font=\fontsize{{5.7}}{{7.0}}\selectfont, text=cInk] at (14.08, 9.12)
  {{10-bit\\$\log_2$\\[2pt]\textbf{{[32,10,12]}}\\\textbf{{BCH}}\\\textbf{{AGC}}}};

\draw[thinArr] (9.76, 8.95) -- (10.20, 8.95);

% --- 4. Baseband RF Impairments Card (Crossing TX/RX Horizon on Right, 4 Vector Mini-Plots) ---
\draw[outerZone, fill=cCoralFill!55!white, draw=cCoralBorder!85] (10.88, 3.92) rectangle (14.58, 7.06);
\node[font=\fontsize{{7.0}}{{8.2}}\selectfont, text=cInk] at (12.73, 6.78) {{Baseband RF Impairments}};

% Mini-plot 1 (Top-Left): PA Saturation AM/AM S-curve
\draw[cSlateLine, line width=0.42pt] (11.18, 5.74) -- (11.18, 6.46);
\draw[cSlateLine, line width=0.42pt] (11.18, 5.74) -- (12.38, 5.74);
\draw[cSlateLine!80, line width=0.35pt, densely dashed] (11.18, 6.32) -- (12.36, 6.32);
\draw[cRingD, line width=0.85pt] (11.18, 5.74) .. controls (11.54, 5.78) and (11.64, 6.30) .. (12.34, 6.31);
\node[font=\fontsize{{5.3}}{{6.2}}\selectfont, text=cSubInk] at (11.78, 5.52) {{C2: PA saturation}};

% Mini-plot 2 (Top-Right): Middleton-A Impulse Stems
\draw[cSlateLine, line width=0.42pt] (13.06, 5.74) -- (13.06, 6.46);
\draw[cSlateLine, line width=0.42pt] (13.06, 5.74) -- (14.34, 5.74);
\foreach \sx/\sh in {{13.22/0.11, 13.40/0.08, 13.58/0.13, 13.76/0.63, 13.94/0.09, 14.12/0.12}} {{
  \draw[cRingD, line width=0.65pt] (\sx, 5.74) -- (\sx, 5.74+\sh);
  \fill[cRingD] (\sx, 5.74+\sh) circle (1.0pt);
}}
\node[font=\fontsize{{5.3}}{{6.2}}\selectfont, text=cSubInk] at (13.70, 5.52) {{C3: Impulsive}};

% Mini-plot 3 (Bottom-Left): Widely-Linear I/Q Skew Ellipse
\draw[cSlateLine, line width=0.42pt] (11.18, 4.80) -- (12.38, 4.80);
\draw[cSlateLine, line width=0.42pt] (11.78, 4.38) -- (11.78, 5.22);
\draw[cRingD, line width=0.8pt, densely dashed, rotate around={{28:(11.78,4.80)}}] (11.78, 4.80) ellipse (0.46cm and 0.19cm);
\node[font=\fontsize{{5.3}}{{6.2}}\selectfont, text=cSubInk] at (11.78, 4.14) {{C4: Widely-linear I/Q}};

% Mini-plot 4 (Bottom-Right): 4-Tap Multipath + Stale CQI
\draw[cSlateLine, line width=0.42pt] (13.06, 4.38) -- (13.06, 5.20);
\draw[cSlateLine, line width=0.42pt] (13.06, 4.38) -- (14.34, 4.38);
\draw[cRingD, line width=0.82pt] plot[smooth] coordinates {{(13.12,4.90) (13.34,4.54) (13.58,5.04) (13.82,4.48) (14.06,4.86) (14.28,4.64)}};
\node[font=\fontsize{{5.3}}{{6.2}}\selectfont, text=cSubInk] at (13.70, 4.14) {{C5: Fading + CQI}};

\draw[thinArr] (14.08, 7.42) -- (14.08, 7.06);

% --- 5. Receiver Row (Bottom, Right -> Left Symmetric U-Turn!) ---
\node[fill=cMintFill!75!white, draw=cMintBorder, line width=0.55pt, rounded corners=5pt, minimum width=1.58cm, minimum height=2.12cm, align=center, font=\fontsize{{6.6}}{{8.1}}\selectfont, text=cInk] (rxFE) at (13.48, 2.24)
  {{Stage-1A\\Gated\\WL-DA\\Operator\\Frontend\\[2pt]\textcolor{{cSubInk}}{{\fontsize{{5.5}}{{6}}\selectfont [see (b)]}}}};

\draw[thinArr] (14.08, 3.92) |- (rxFE.east);

\node[fill=cLilacFill!75!white, draw=cLilacBorder, line width=0.55pt, rounded corners=5pt, minimum width=1.58cm, minimum height=2.12cm, align=center, font=\fontsize{{6.6}}{{8.1}}\selectfont, text=cInk] (rxRef) at (11.42, 2.24)
  {{Stage-1B\\$\alpha$-Control\\320-ch\\Latent\\Refiner\\[2pt]\textcolor{{cSubInk}}{{\fontsize{{5.5}}{{6}}\selectfont [see (c)]}}}};

\draw[thinArr] (rxFE.west) -- (rxRef.east);

% SwinJSCC Decoder + Rank-24 Alpha-LoRA Card (Expanding 3D Feature Pyramids R -> L)
\draw[outerZone] (3.84, 0.70) rectangle (10.16, 3.84);
\node[font=\fontsize{{7.3}}{{8.6}}\selectfont, text=cInk] at (7.00, 3.53)
  {{SwinJSCC Decoder $D_\psi$ + Rank-24 $\alpha$-LoRA \textcolor{{cSubInk}}{{(4-Stage, $\hat{{\gamma}}_{{\mathrm{{est}}}}$)}}}};

\node[font=\fontsize{{5.7}}{{6.6}}\selectfont, text=cSubInk, align=center] at (9.48, 3.02) {{S4\\[-1pt]$(320,\tfrac{{H}}{{16}})$}};
\drawAquaStack{{9.24}}{{1.82}}{{0.19}}{{0.64}}{{4}}

\node[pillTiny, fill=cGoldFill, draw=cGoldBorder, minimum height=0.72cm] at (8.60, 1.88) {{Mod+\\[-1.2pt]$\alpha$-LoRA}};

\node[font=\fontsize{{5.7}}{{6.6}}\selectfont, text=cSubInk, align=center] at (7.86, 3.02) {{S3\\[-1pt]$(C_3,\tfrac{{H}}{{8}})$}};
\drawAquaStack{{7.62}}{{1.82}}{{0.20}}{{0.82}}{{4}}

\node[pillTiny, fill=cGoldFill, draw=cGoldBorder, minimum height=0.72cm] at (6.96, 1.88) {{Swin+\\[-1.2pt]$\alpha$-LoRA}};

\node[font=\fontsize{{5.7}}{{6.6}}\selectfont, text=cSubInk, align=center] at (6.24, 3.02) {{S2\\[-1pt]$(C_2,\tfrac{{H}}{{4}})$}};
\drawAquaStack{{6.00}}{{1.82}}{{0.22}}{{1.02}}{{3}}

\node[pillTiny, fill=cGoldFill, draw=cGoldBorder, minimum height=0.72cm] at (5.30, 1.88) {{Swin+\\[-1.2pt]$\alpha$-LoRA}};

\node[font=\fontsize{{5.7}}{{6.6}}\selectfont, text=cSubInk, align=center] at (4.48, 3.02) {{S1\\[-1pt]$(C_1,\tfrac{{H}}{{2}})$}};
\drawAquaStack{{4.22}}{{1.80}}{{0.23}}{{1.24}}{{3}}

\draw[thinArr] (rxRef.west) -- (10.16, 2.24);

% --- 6. Dual Natural-Aspect Reconstructed Photos x_hat(alpha=0) & x_hat(alpha=1) + Sleek Slider ---
\node[font=\fontsize{{6.8}}{{8.0}}\selectfont, text=cInk] at (0.94, 3.12) {{$\hat{{\mathbf{{x}}}}\ (\alpha=0)$}};
\node[inner sep=1.0pt, fill=white, draw=cBlueBorder, line width=0.58pt, rounded corners=2pt] (imgDet) at (0.94, 2.18)
  {{\includegraphics[width=1.52cm, height=1.22cm]{{{asset_rel_prefix}/kodim08_det_a0.png}}}};

\node[font=\fontsize{{6.8}}{{8.0}}\selectfont, text=cInk] at (2.70, 3.12) {{$\hat{{\mathbf{{x}}}}\ (\alpha=1)$}};
\node[inner sep=1.0pt, fill=white, draw=cLilacBorder, line width=0.58pt, rounded corners=2pt] (imgPerc) at (2.70, 2.18)
  {{\includegraphics[width=1.52cm, height=1.22cm]{{{asset_rel_prefix}/kodim08_perc_a1.png}}}};

\draw[thinArr] (3.84, 2.18) -- (imgPerc.east);

% Sleek Distortion <-> Perception Slider Track with Knob
\node[font=\fontsize{{5.9}}{{6.8}}\selectfont, text=cSubInk, align=center] at (0.58, 0.82) {{Distortion\\[-1pt]$(\alpha=0)$}};
\shade[left color=cBlueFill!95!cBlueBorder, right color=cCoralBorder!65!cLilacFill, rounded corners=2.4pt]
  (1.16, 0.74) rectangle (2.48, 0.90);
\draw[cSlateLine, line width=0.42pt, rounded corners=2.4pt] (1.16, 0.74) rectangle (2.48, 0.90);
\filldraw[fill=white, draw=cSubInk, line width=0.6pt] (1.82, 0.82) circle (2.6pt);
\node[font=\fontsize{{5.9}}{{6.8}}\selectfont, text=cSubInk, align=center] at (3.06, 0.82) {{Perception\\[-1pt]$(\alpha=1)$}};


% ==============================================================================
% (b) TOP-RIGHT PANEL: Dual-Anchor WL-DA & Zero-Residual Gated Frontend
% ==============================================================================
\node[anchor=west, font=\fontsize{{9.3}}{{11}}\selectfont, text=cInk] at (15.08, 11.56)
  {{\textbf{{(b)}} \textit{{Dual-Anchor WL-DA \& Zero-Residual Gated Frontend}}}};

\node[font=\fontsize{{7.1}}{{8.3}}\selectfont, text=cInk, align=center] (inY) at (15.62, 9.48)
  {{$(\mathbf{{Y}}^{{(p)}},\mathbf{{Y}}^{{(d)}})$\\[-1pt]\textcolor{{cSubInk}}{{\fontsize{{5.5}}{{6.3}}\selectfont $16{{\times}}R,\;16{{\times}}N_d$}}}};

\coordinate (busSplit) at (16.54, 9.48);
\draw[cInk!85, line width=0.62pt] (inY.east) -- (busSplit);
\fill[cInk!85] (busSplit) circle (1.2pt);

% Rail 1: Unclipped Subband-LMMSE Identity Anchor
\node[fill=cBlueFill, draw=cBlueBorder, line width=0.55pt, rounded corners=4pt, minimum width=3.74cm, minimum height=0.74cm, inner xsep=4pt, align=center, font=\fontsize{{6.7}}{{7.9}}\selectfont, text=cInk] (bLMMSE) at (18.83, 10.68)
  {{Unclipped Subband-LMMSE\\[-1pt]\textcolor{{cSubInk}}{{\fontsize{{5.6}}{{6.5}}\selectfont $\hat{{\mathbf{{S}}}}_{{\mathrm{{LMMSE}}}},\;\nu_b,\;\hat{{\gamma}}_{{\mathrm{{lin}}}}$ (Step-0: $\Delta\mathbf{{S}}_\theta\equiv 0$)}}}};

% Rail 2: 2x2 Pilot WL-Gram & O(N_d) Circularity Gate g_WL
\node[fill=cMintFill, draw=cMintBorder, line width=0.55pt, rounded corners=4pt, minimum width=3.74cm, minimum height=0.78cm, inner xsep=4pt, align=center, font=\fontsize{{6.7}}{{7.9}}\selectfont, text=cInk] (bWLDA) at (18.83, 9.48)
  {{$2{{\times}}2$ WL-Gram \& Circularity Gate\\[-1pt]\textcolor{{cSubInk}}{{\fontsize{{5.5}}{{6.4}}\selectfont $O(N_d)$ Pool $c_{{2,b}} \to g_{{\mathrm{{WL}}}},\;\bar{{\eta}}_{{\mathrm{{DA}}}},\;\Delta\hat{{\mathbf{{S}}}}_{{\mathrm{{WL}}}}$}}}};

\node[fill=cMintFill!45!white, draw=cMintBorder, line width=0.48pt, densely dashed, rounded corners=3.5pt, minimum width=2.24cm, minimum height=0.68cm, inner xsep=3.5pt, align=center, font=\fontsize{{5.8}}{{6.8}}\selectfont, text=cInk] (bClosedWL) at (22.58, 9.48)
  {{Closed-Form WL-DA\\[-1pt]\textcolor{{cSubInk}}{{$\hat{{\mathbf{{S}}}}_{{\mathrm{{LMMSE}}}}+d_{{\mathrm{{WL}}}}$ ($27.70$\,dB)}}}};

% Rail 3: Wideband Operator Transformer -> 21-d MLP -> (x) -> (+)
\node[fill=cLilacFill, draw=cLilacBorder, line width=0.55pt, rounded corners=4pt, minimum width=3.14cm, minimum height=0.78cm, inner xsep=3.5pt, align=center, font=\fontsize{{6.7}}{{7.9}}\selectfont, text=cInk] (bOpTr) at (18.53, 8.16)
  {{Wideband Operator Tr.\\[-1pt]\textcolor{{cSubInk}}{{\fontsize{{5.5}}{{6.4}}\selectfont $16R$ Probes $\to \mathbf{{C}}_{{\mathrm{{op}}}},\;\hat{{\gamma}}_{{\mathrm{{est}}}},\;g_f$}}}};

\node[fill=cLilacFill, draw=cLilacBorder, line width=0.55pt, rounded corners=4pt, minimum width=1.72cm, minimum height=0.78cm, inner xsep=3.5pt, align=center, font=\fontsize{{6.5}}{{7.7}}\selectfont, text=cInk] (bMLP) at (21.82, 8.16)
  {{21-d MLP $f_\theta$\\[-1pt]\textcolor{{cSubInk}}{{\fontsize{{5.4}}{{6.3}}\selectfont Zero-Init}}}};

\node[opCirc] (opGate) at (23.46, 8.16) {{$\times$}};
\node[opCirc] (opAddA) at (24.36, 10.68) {{$+$}};
\node[font=\fontsize{{7.8}}{{9}}\selectfont, text=cInk] (outS) at (25.06, 10.68) {{$\hat{{\mathbf{{S}}}}$}};

% Detached Stop-Gradient Uncertainty Tap (strictly left-to-right, zero crossing lines!)
\node[fill=cGoldFill!70!white, draw=cGoldBorder, line width=0.48pt, densely dashed, rounded corners=3pt, minimum width=1.12cm, minimum height=0.46cm, font=\fontsize{{6.0}}{{7.0}}\selectfont, text=cInk] (bSG) at (21.26, 7.08)
  {{$\mathrm{{sg}}[\cdot]$}};
\node[anchor=west, font=\fontsize{{6.0}}{{7.0}}\selectfont, text=cSubInk] (bUnc) at (22.24, 7.08)
  {{Uncertainty $(\hat{{\sigma}}_{{\mathrm{{ch}}}}, \hat{{\sigma}}_{{\mathrm{{sym}}}})$}};

\draw[thinArr] (busSplit) |- (bLMMSE.west);
\draw[thinArr] (busSplit) -- (bWLDA.west);
\draw[thinArr] (busSplit) |- (bOpTr.west);

\draw[thinArr] (bLMMSE.east) -- node[above, font=\fontsize{{5.7}}{{6.5}}\selectfont, text=cSubInk] {{Identity anchor $\hat{{\mathbf{{S}}}}_{{\mathrm{{LMMSE}}}}$}} (opAddA.west);
\draw[dashArr] (bWLDA.east) -- (bClosedWL.west);
\draw[thinArr] (18.53, 9.09) -- node[left, font=\fontsize{{5.5}}{{6.2}}\selectfont, text=cSubInk] {{$\bar{{\eta}}_{{\mathrm{{DA}}}}$}} (bOpTr.north);
\draw[thinArr] (20.42, 9.09) -- (20.42, 8.76) -| node[pos=0.28, above, font=\fontsize{{5.4}}{{6.1}}\selectfont, text=cSubInk] {{$\Delta\hat{{\mathbf{{S}}}}_{{\mathrm{{WL}}}}$}} (21.46, 8.55);

\draw[thinArr] (bOpTr.east) -- node[below, font=\fontsize{{5.5}}{{6.2}}\selectfont, text=cSubInk] {{$\mathbf{{c}}_b$}} (bMLP.west);
\draw[thinArr] (bMLP.east) -- (opGate.west);
\node[font=\fontsize{{5.6}}{{6.4}}\selectfont, text=cSubInk] at (23.46, 7.70) {{$g_f\!\cdot\!g_{{\mathrm{{sym}}}}$}};
\draw[thinArr] (opGate.east) -| node[pos=0.76, right, font=\fontsize{{5.7}}{{6.5}}\selectfont, text=cSubInk] {{$\Delta\mathbf{{S}}_\theta$}} (opAddA.south);
\draw[thinArr] (opAddA.east) -- (outS.west);

\draw[dashArr] (18.53, 7.77) |- (bSG.west);
\draw[dashArr] (21.52, 7.77) -- (21.52, 7.31);
\draw[dashArr] (bSG.east) -- (bUnc.west);


% ==============================================================================
% (c) MIDDLE-RIGHT PANEL: ControlNet-Style Locked Base + Alpha-LoRA Refiner
% ==============================================================================
\node[anchor=west, font=\fontsize{{9.3}}{{11}}\selectfont, text=cInk] at (15.08, 6.24)
  {{\textbf{{(c)}} \textit{{ControlNet-Style Locked Base + $\alpha$-LoRA Refiner}}}};

\node[font=\fontsize{{7.0}}{{8.2}}\selectfont, text=cInk, align=center] (inZ) at (15.66, 4.46)
  {{$(\mathbf{{z}}_0,\mathbf{{\Sigma}},\mathbf{{M}}_k)$\\[-1pt]\textcolor{{cSubInk}}{{\fontsize{{5.5}}{{6.3}}\selectfont $320{{\times}}H_s{{\times}}W_s$}}}};

\coordinate (zSplit) at (16.42, 4.46);
\draw[cInk!85, line width=0.62pt] (inZ.east) -- (zSplit);
\fill[cInk!85] (zSplit) circle (1.2pt);

% Stage-1B Latent Refiner + Alpha-Interpolation Mixer
\node[fill=cGoldFill, draw=cGoldBorder, line width=0.55pt, rounded corners=4pt, minimum width=2.34cm, minimum height=1.18cm, inner xsep=3.5pt, align=center, font=\fontsize{{6.4}}{{7.6}}\selectfont, text=cInk] (bDirRef) at (17.84, 3.66)
  {{1-Pass DirectRefiner\\[-0.5pt]\textcolor{{cSubInk}}{{\fontsize{{5.5}}{{6.4}}\selectfont 4$\times$ Swin-Latent (or Flow)}}\\+ Adapter $g_\omega(\mathbf{{c}}_{{\mathrm{{cond}}}})$}};

\node[fill=cMintFill!70!white, draw=cMintBorder, line width=0.55pt, rounded corners=3.8pt, minimum width=1.68cm, minimum height=0.88cm, inner xsep=3.5pt, align=center, font=\fontsize{{6.2}}{{7.4}}\selectfont, text=cInk] (bMix) at (20.16, 4.46)
  {{$\mathbf{{z}}_{{\mathrm{{dec}}}}(\alpha)$\\[-1pt]\textcolor{{cSubInk}}{{\fontsize{{5.3}}{{6.2}}\selectfont $(1{{-}}\alpha)\mathbf{{z}}_0{{+}}\alpha\mathbf{{z}}_{{\mathrm{{perc}}}}$}}}};

\draw[thinArr] (zSplit) |- node[pos=0.72, above, font=\fontsize{{5.6}}{{6.4}}\selectfont, text=cSubInk] {{Exact $\alpha=0$ bypass: $(1-\alpha)\mathbf{{z}}_0$}} (20.16, 5.42) -- (bMix.north);
\draw[thinArr] (zSplit) |- (bDirRef.west);
\draw[thinArr] (bDirRef.east) -| (19.16, 4.46) -- (bMix.west);
\node[font=\fontsize{{5.5}}{{6.3}}\selectfont, text=cSubInk] at (17.84, 2.74) {{$\uparrow$ $\mathrm{{Proj}}(\mathbf{{C}}_{{\mathrm{{op}}}}), \hat{{\gamma}}_{{\mathrm{{est}}}}, \hat{{\sigma}}_{{\mathrm{{ch}}}}, k/96$}};

\coordinate (decSplit) at (21.22, 4.46);
\draw[cInk!85, line width=0.62pt] (bMix.east) -- (decSplit);
\fill[cInk!85] (decSplit) circle (1.2pt);

% Top Branch: ControlNet-Style Locked / Frozen Base W_0 with Padlock Icon
\draw[fill=cLockFill, draw=cLockBorder, line width=0.55pt, rounded corners=4.5pt] (21.50, 5.00) rectangle (24.30, 5.82);
\drawPadlock{{21.82}}{{5.46}}
\node[font=\fontsize{{6.6}}{{7.7}}\selectfont, text=cInk, align=center] at (23.04, 5.41)
  {{Frozen Base $\mathbf{{W}}_0$\\[-1pt]\textcolor{{cSubInk}}{{\fontsize{{5.4}}{{6.2}}\selectfont (Locked Swin Decoder)}}}};

% Bottom Branch: Trainable Rank-24 LoRA Container (A -> x alpha -> B)
\draw[fill=cGoldFill!85!white, draw=cGoldBorder, line width=0.58pt, rounded corners=5pt] (21.50, 2.60) rectangle (24.30, 4.54);
\node[font=\fontsize{{6.1}}{{7.0}}\selectfont, text=cInk] at (22.90, 4.30) {{Zero-Init Rank-24 LoRA}};

% Contracting trapezoid A (d -> 24)
\filldraw[fill=cLilacFill, draw=cLilacBorder, line width=0.5pt]
  (21.66, 3.12) -- (22.34, 3.30) -- (22.34, 3.82) -- (21.66, 4.00) -- cycle;
\node[font=\fontsize{{5.6}}{{6.3}}\selectfont, text=cInk, align=center] at (21.99, 3.56) {{$\mathbf{{A}}$\\[-1.5pt]\fontsize{{4.9}}{{5.5}}\selectfont $d{{\times}}24$}};

% Scalar x alpha circle
\node[circle, draw=cInk!85, fill=white, line width=0.55pt, minimum size=12.5pt, inner sep=0.4pt, font=\fontsize{{5.4}}{{6.0}}\selectfont] (mulAlpha) at (22.90, 3.56) {{$\times\alpha$}};

% Expanding trapezoid B (24 -> d)
\filldraw[fill=cLilacFill, draw=cLilacBorder, line width=0.5pt]
  (23.46, 3.30) -- (24.14, 3.12) -- (24.14, 4.00) -- (23.46, 3.82) -- cycle;
\node[font=\fontsize{{5.6}}{{6.3}}\selectfont, text=cInk, align=center] at (23.81, 3.56) {{$\mathbf{{B}}$\\[-1.5pt]\fontsize{{4.9}}{{5.5}}\selectfont $24{{\times}}d$}};

\draw[->, draw=cInk!80, line width=0.5pt] (22.34, 3.56) -- (mulAlpha.west);
\draw[->, draw=cInk!80, line width=0.5pt] (mulAlpha.east) -- (23.46, 3.56);
\node[font=\fontsize{{5.5}}{{6.2}}\selectfont, text=cSubInk] at (22.90, 2.84) {{$\alpha\cdot\mathbf{{B}}\cdot\mathbf{{A}}$}};

\node[opCirc] (opAddC) at (24.66, 4.46) {{$+$}};
\node[font=\fontsize{{7.3}}{{8.5}}\selectfont, text=cInk] (outX) at (25.14, 4.46) {{$\hat{{\mathbf{{x}}}}$}};

\draw[thinArr] (decSplit) |- (21.50, 5.41);
\draw[thinArr] (decSplit) |- (21.50, 3.56);
\draw[thinArr] (24.30, 5.41) -| (opAddC.north);
\draw[thinArr] (24.30, 3.56) -| (opAddC.south);
\draw[thinArr] (opAddC.east) -- (outX.west);


% ==============================================================================
% BOTTOM-RIGHT LEGEND CARD (Restormer / ControlNet Style)
% ==============================================================================
\draw[outerZone, fill=cCardBg!70!white] (15.14, 0.42) rectangle (25.14, 2.12);
\node[anchor=west, font=\fontsize{{6.8}}{{8}}\selectfont\bfseries, text=cInk] at (15.36, 1.84) {{Legend:}};

\node[opCirc, minimum size=10pt, font=\fontsize{{6.8}}{{7.5}}\selectfont\bfseries] at (15.62, 1.34) {{$+$}};
\node[anchor=west, font=\fontsize{{6.1}}{{7.2}}\selectfont, text=cSubInk] at (15.88, 1.34) {{: Element-wise addition}};

\node[opCirc, minimum size=10pt, font=\fontsize{{6.8}}{{7.5}}\selectfont\bfseries] at (15.62, 0.78) {{$\times$}};
\node[anchor=west, font=\fontsize{{6.1}}{{7.2}}\selectfont, text=cSubInk] at (15.88, 0.78) {{: Gated / scalar multiplication}};

\filldraw[fill=cLockFill, draw=cLockBorder, line width=0.5pt, rounded corners=2.2pt] (20.12, 1.16) rectangle (20.76, 1.52);
\node[anchor=west, font=\fontsize{{6.0}}{{7.0}}\selectfont, text=cSubInk, align=left] at (20.88, 1.34) {{: Locked / Frozen Stage-1A}};

\filldraw[fill=cGoldFill, draw=cGoldBorder, line width=0.5pt, rounded corners=2.2pt] (20.12, 0.60) rectangle (20.76, 0.96);
\node[anchor=west, font=\fontsize{{6.0}}{{7.0}}\selectfont, text=cSubInk, align=left] at (20.88, 0.78) {{: Trainable Stage-1B / LoRA}};

\end{{tikzpicture}}
\end{{document}}
"""


# ==============================================================================
# 2. Native Editable PowerPoint (`.pptx`) Builder — Exact Same 24.4 x 12.0 Layout
# ==============================================================================

def build_pptx(out_pptx: Path, res: dict[str, Any] | None, thumbs: dict[str, tuple[Path, bytes, str]]) -> bool:
    try:
        from pptx import Presentation
        from pptx.dml.color import RGBColor
        from pptx.enum.dml import MSO_LINE_DASH_STYLE
        from pptx.enum.shapes import MSO_SHAPE
        from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
        from pptx.util import Inches, Pt
    except ImportError:
        return False

    radii = _get_radii(res)
    r_str = f"r = [{radii[0]:.2f}, {radii[1]:.2f}, {radii[2]:.2f}, {radii[3]:.2f}]"

    # Scale 24.4 x 12.0 cm grid -> 16.0 x 7.87 in crisp widescreen slide (1 cm = 0.6557 in)
    SC = 16.0 / W_CM
    prs = Presentation()
    prs.slide_width = Inches(W_CM * SC)
    prs.slide_height = Inches(H_CM * SC)
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    def X(cm_x: float) -> int:
        return Inches(cm_x * SC)

    def YT(cm_y_top: float) -> int:
        return Inches(cm_y_top * SC)

    def YB(cm_y_bot: float) -> float:
        return H_CM - cm_y_bot

    def rgb(hex_s: str) -> RGBColor:
        h = hex_s.lstrip("#")
        return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))

    def style_tf(tf, text: str, *, pt: float = 9.0, bold: bool = False, italic: bool = False, color: str = "#1E293B", align=PP_ALIGN.CENTER) -> None:
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.margin_left = Inches(0.03)
        tf.margin_right = Inches(0.03)
        tf.margin_top = Inches(0.02)
        tf.margin_bottom = Inches(0.02)
        for idx, ln in enumerate(text.split("\n")):
            p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
            p.text = ln
            p.alignment = align
            p.font.name = "Arial"
            p.font.size = Pt(pt)
            p.font.bold = bold
            p.font.italic = italic
            p.font.color.rgb = rgb(color)

    def box_bl(
        x0: float, y0: float, x1: float, y1: float, text: str = "",
        *, fill: str | None = "#F7FAFC", stroke: str = "#CBD5E1", lw_pt: float = 0.85,
        dashed: bool = False, pt: float = 8.5, bold: bool = False, tcol: str = "#1E293B",
        rounded: bool = True, adj: float = 0.08, v_top: bool = False,
    ):
        w, h = x1 - x0, y1 - y0
        yt = YB(y1)
        shp = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
        sh = slide.shapes.add_shape(shp, X(x0), YT(yt), X(w), X(h))
        if rounded and len(sh.adjustments) > 0:
            sh.adjustments[0] = adj
        if fill:
            sh.fill.solid()
            sh.fill.fore_color.rgb = rgb(fill)
        else:
            sh.fill.background()
        sh.line.color.rgb = rgb(stroke)
        sh.line.width = Pt(lw_pt)
        if dashed:
            sh.line.dash_style = MSO_LINE_DASH_STYLE.DASH
        if text:
            style_tf(sh.text_frame, text, pt=pt, bold=bold, color=tcol)
            if v_top:
                sh.text_frame.vertical_anchor = MSO_ANCHOR.TOP
                sh.text_frame.margin_top = Inches(0.05)
        return sh

    def lbl_c(cx: float, cy: float, w: float, h: float, text: str, *, pt: float = 8.5, bold: bool = False, italic: bool = False, tcol: str = "#1E293B", align=PP_ALIGN.CENTER) -> None:
        tb = slide.shapes.add_textbox(X(cx - 0.5 * w), YT(YB(cy + 0.5 * h)), X(w), X(h))
        style_tf(tb.text_frame, text, pt=pt, bold=bold, italic=italic, color=tcol, align=align)

    def poly_bl(pts_bl: list[tuple[float, float]], *, fill: str, stroke: str | None, lw_pt: float = 0.8, text: str = "", pt: float = 7.5):
        pts = [(px, YB(py)) for px, py in pts_bl]
        b = slide.shapes.build_freeform(X(pts[0][0]), YT(pts[0][1]))
        b.add_line_segments([(X(px), YT(py)) for px, py in pts[1:]], close=True)
        sh = b.convert_to_shape()
        sh.fill.solid()
        sh.fill.fore_color.rgb = rgb(fill)
        if stroke:
            sh.line.color.rgb = rgb(stroke)
            sh.line.width = Pt(lw_pt)
        else:
            sh.line.fill.background()
        if text:
            style_tf(sh.text_frame, text, pt=pt, bold=True)
        return sh

    def circ_bl(cx: float, cy: float, r_cm: float, text: str = "", *, fill: str | None = "#FFFFFF", stroke: str = "#1E293B", lw_pt: float = 0.9, dashed: bool = False):
        sh = slide.shapes.add_shape(MSO_SHAPE.OVAL, X(cx - r_cm), YT(YB(cy + r_cm)), X(2 * r_cm), X(2 * r_cm))
        if fill:
            sh.fill.solid()
            sh.fill.fore_color.rgb = rgb(fill)
        else:
            sh.fill.background()
        sh.line.color.rgb = rgb(stroke)
        sh.line.width = Pt(lw_pt)
        if dashed:
            sh.line.dash_style = MSO_LINE_DASH_STYLE.ROUND_DOT
        if text:
            style_tf(sh.text_frame, text, pt=9.5, bold=True, color=stroke)
        return sh

    def arrow_bl(pts_bl: list[tuple[float, float]], *, col: str = "#1E293B", lw_pt: float = 0.9, dashed: bool = False, head: bool = True) -> None:
        pts = [(px, YB(py)) for px, py in pts_bl]
        for i in range(len(pts) - 1):
            conn = slide.shapes.add_connector(1, X(pts[i][0]), YT(pts[i][1]), X(pts[i + 1][0]), YT(pts[i + 1][1]))
            conn.line.color.rgb = rgb(col)
            conn.line.width = Pt(lw_pt)
            if dashed:
                conn.line.dash_style = MSO_LINE_DASH_STYLE.DASH
        if head and len(pts_bl) >= 2:
            p0, p1 = pts_bl[-2], pts_bl[-1]
            ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
            hl, hw = 0.14, 0.075
            bx, by = p1[0] - hl * math.cos(ang), p1[1] - hl * math.sin(ang)
            poly_bl([p1, (bx + hw * math.sin(ang), by - hw * math.cos(ang)), (bx - hw * math.sin(ang), by + hw * math.cos(ang))], fill=col, stroke=col, lw_pt=0.3)

    def aqua_stack_bl(x: float, ym: float, dw: float, h: float, cnt: int) -> None:
        for i in range(cnt):
            ox = i * 0.095
            oy = i * 0.065 - (cnt - 1) * 0.0325
            yb, yt = ym - 0.5 * h + oy, ym + 0.5 * h + oy
            poly_bl([(x + ox, yb), (x + ox + dw, yb + 0.20 * h), (x + ox + dw, yt + 0.20 * h), (x + ox, yt)],
                    fill="#9FE3E9", stroke="#24828D", lw_pt=0.65)

    # Dashed dividers
    arrow_bl([(14.82, 0.22), (14.82, 11.78)], col="#94A3B8", lw_pt=0.85, dashed=True, head=False)
    arrow_bl([(0.18, 5.76), (10.72, 5.76)], col="#94A3B8", lw_pt=0.8, dashed=True, head=False)
    arrow_bl([(15.08, 6.60), (25.22, 6.60)], col="#94A3B8", lw_pt=0.8, dashed=True, head=False)

    # Headers & TX/RX badges
    lbl_c(5.2, 11.56, 10.1, 0.45, "(a) Symmetric Swin-OMA-Flow Transmission Pipeline", pt=12.0, bold=False, align=PP_ALIGN.LEFT)
    box_bl(0.21, 6.05, 1.83, 6.47, "Transmitter", fill="#DFEEFC", stroke="#6B9FD4", pt=8.5, adj=0.35)
    box_bl(0.21, 5.05, 1.83, 5.47, "Receiver", fill="#DFEEFC", stroke="#6B9FD4", pt=8.5, adj=0.35)

    # Source Image
    lbl_c(1.06, 10.12, 1.8, 0.35, "Source x", pt=9.5)
    box_bl(0.18, 8.34, 1.94, 9.76, "", fill="#FFFFFF", stroke="#94A3B8", rounded=False)
    slide.shapes.add_picture(io.BytesIO(thumbs["src"][1]), X(0.20), YT(YB(9.74)), width=X(1.72), height=X(1.38))
    lbl_c(1.06, 8.04, 1.8, 0.3, "3 × H × W", pt=8.0, tcol="#475569")

    # Encoder Card
    box_bl(2.22, 7.42, 10.02, 10.96, "SwinJSCC Encoder E_φ  (4-Stage Hierarchical, γ_nom, k ∈ {32,64,96})",
           fill="#F7FAFC", stroke="#CBD5E1", pt=9.2, adj=0.05, v_top=True)
    for sx, sh, cnt, slbl in [(2.42, 1.32, 3, "S1"), (4.24, 1.06, 3, "S2"), (6.05, 0.84, 4, "S3"), (9.02, 0.66, 5, "S4 (I_k)")]:
        lbl_c(sx + 0.25, 10.04, 0.9, 0.35, slbl, pt=7.5, tcol="#475569")
        aqua_stack_bl(sx, 8.80, 0.22, sh, cnt)
    for px, ptxt, pfc, pec in [
        (3.09, "Patch\nMerge", "#ECE5FA", "#8E75CC"), (3.60, "Swin\nBlock", "#DFEEFC", "#6B9FD4"),
        (4.89, "Patch\nMerge", "#ECE5FA", "#8E75CC"), (5.40, "Swin\nBlock", "#DFEEFC", "#6B9FD4"),
        (6.79, "Patch\nMerge", "#ECE5FA", "#8E75CC"), (7.28, "Swin\nBlock", "#DFEEFC", "#6B9FD4"),
        (7.79, "Chan.\nMod", "#DEF3EA", "#5DAE8B"), (8.30, "Rate\nMod", "#FDF0D5", "#D4963B"),
    ]:
        box_bl(px, 8.46, px + 0.46, 9.24, ptxt, fill=pfc, stroke=pec, pt=6.5, adj=0.2)
    arrow_bl([(1.94, 9.05), (2.36, 9.05)])

    # 16x256 Frame Card
    box_bl(10.22, 7.42, 14.62, 10.96, "16 × 256 Multi-Ring Frame X_f", fill="#FFFFFF", stroke="#CBD5E1", pt=9.2, adj=0.05, v_top=True)
    for ri in range(8):
        for ci in range(7):
            fc = "#D8CBF8" if ci < 2 else ("#C9EFE2" if ci < 6 else "#FDF0D5")
            box_bl(10.38 + ci * 0.155, 8.26 + (7 - ri) * 0.19, 10.38 + ci * 0.155 + 0.13, 8.26 + (7 - ri) * 0.19 + 0.165, "", fill=fc, stroke="#94A3B8", lw_pt=0.35, rounded=False)
    for idx_r, nr in enumerate([rv / max(radii[-1], 1e-6) for rv in radii]):
        rc = ["#D65F8E", "#E09132", "#2E9C95", "#3875C8"][idx_r]
        circ_bl(12.64, 9.02, 0.72 * nr, fill=None, stroke=rc, lw_pt=0.8, dashed=True)
    lbl_c(12.64, 7.75, 1.9, 0.3, r_str, pt=6.5, tcol="#475569")
    box_bl(13.66, 8.03, 14.50, 10.09, "10-bit\nlog₂\n[32,10,12]\nBCH\nAGC", fill="#FDF0D5", stroke="#D4963B", pt=7.2, bold=True, adj=0.18)
    arrow_bl([(9.74, 8.95), (10.22, 8.95)])

    # RF Impairments Card
    box_bl(11.34, 3.86, 14.62, 7.06, "Baseband RF Impairments\n\nC2: PA Saturation   |   C3: Impulsive\n\nC4: Widely-Linear I/Q   |   C5: Fading+CQI",
           fill="#FCF4F3", stroke="#D9928E", pt=7.8, adj=0.06, v_top=True)
    arrow_bl([(14.08, 7.42), (14.08, 7.06)])

    # Receiver Row
    box_bl(12.57, 1.16, 14.19, 3.28, "Stage-1A\nGated WL-DA\nOperator\nFrontend\n[see (b)]", fill="#DEF3EA", stroke="#5DAE8B", pt=8.2, adj=0.10)
    arrow_bl([(14.08, 3.86), (14.08, 2.22), (14.19, 2.22)])
    box_bl(10.53, 1.16, 12.15, 3.28, "Stage-1B\nα-Control\n320-ch Latent\nRefiner\n[see (c)]", fill="#ECE5FA", stroke="#8E75CC", pt=8.2, adj=0.10)
    arrow_bl([(12.57, 2.22), (12.15, 2.22)])

    box_bl(3.86, 0.72, 10.12, 3.72, "SwinJSCC Decoder D_ψ + Rank-24 α-LoRA  (4-Stage, γ̂_est)", fill="#F7FAFC", stroke="#CBD5E1", pt=9.0, adj=0.05, v_top=True)
    for sx, sh, cnt, slbl in [(9.18, 0.64, 4, "S4"), (7.62, 0.84, 4, "S3"), (6.04, 1.06, 3, "S2"), (4.26, 1.30, 3, "S1")]:
        lbl_c(sx + 0.22, 2.92, 0.8, 0.3, slbl, pt=7.5, tcol="#475569")
        aqua_stack_bl(sx, 1.88, 0.21, sh, cnt)
    for px, ptxt in [(8.30, "Mod+\nα-LoRA"), (6.72, "Swin+\nα-LoRA"), (5.12, "Swin+\nα-LoRA")]:
        box_bl(px, 1.54, px + 0.54, 2.28, ptxt, fill="#FDF0D5", stroke="#D4963B", pt=6.5, adj=0.2)
    arrow_bl([(10.53, 2.22), (10.12, 2.22)])

    # Reconstructed Photos & Slider
    lbl_c(0.94, 3.12, 1.5, 0.3, "x̂ (α = 0)", pt=8.8)
    box_bl(0.16, 1.55, 1.72, 2.81, "", fill="#FFFFFF", stroke="#6B9FD4", rounded=False)
    slide.shapes.add_picture(io.BytesIO(thumbs["det"][1]), X(0.18), YT(YB(2.79)), width=X(1.52), height=X(1.22))
    lbl_c(2.70, 3.12, 1.5, 0.3, "x̂ (α = 1)", pt=8.8)
    box_bl(1.92, 1.55, 3.48, 2.81, "", fill="#FFFFFF", stroke="#8E75CC", rounded=False)
    slide.shapes.add_picture(io.BytesIO(thumbs["perc"][1]), X(1.94), YT(YB(2.79)), width=X(1.52), height=X(1.22))
    arrow_bl([(3.86, 2.18), (3.48, 2.18)])
    box_bl(1.16, 0.74, 2.48, 0.90, "", fill="#BFDDF8", stroke="#94A3B8", adj=0.4)
    circ_bl(1.82, 0.82, 0.11, "")
    lbl_c(0.58, 0.82, 1.1, 0.4, "Distortion\n(α=0)", pt=7.2, tcol="#475569")
    lbl_c(3.08, 0.82, 1.1, 0.4, "Perception\n(α=1)", pt=7.2, tcol="#475569")

    # (b) Top-Right Micro-Circuit
    lbl_c(20.1, 11.56, 10.0, 0.45, "(b) Dual-Anchor WL-DA & Zero-Residual Gated Frontend", pt=11.5, italic=True, align=PP_ALIGN.LEFT)
    lbl_c(15.62, 9.48, 1.1, 0.6, "(Y^(p), Y^(d))\n16×R, 16×N_d", pt=8.0)
    box_bl(16.96, 10.31, 20.70, 11.05, "Unclipped Subband-LMMSE\nŜ_LMMSE, ν_b, γ̂_lin (Step-0: ΔS_θ ≡ 0)", fill="#DFEEFC", stroke="#6B9FD4", pt=7.8)
    box_bl(16.96, 9.09, 20.70, 9.87, "2×2 WL-Gram & Circularity Gate\nO(N_d) Pool c_{2,b} → g_WL, η̄_DA, ΔŜ_WL", fill="#DEF3EA", stroke="#5DAE8B", pt=7.8)
    box_bl(21.46, 9.14, 23.70, 9.82, "Closed-Form WL-DA\nŜ_LMMSE + d_WL (27.70 dB)", fill="#EFFAF5", stroke="#5DAE8B", dashed=True, pt=7.2)
    box_bl(16.96, 7.77, 20.10, 8.55, "Wideband Operator Tr.\n16R Probes → C_op, γ̂_est, g_f", fill="#ECE5FA", stroke="#8E75CC", pt=7.8)
    box_bl(20.96, 7.77, 22.68, 8.55, "21-d MLP f_θ\nZero-Init", fill="#ECE5FA", stroke="#8E75CC", pt=7.8)
    circ_bl(23.46, 8.16, 0.22, "×")
    circ_bl(24.36, 10.68, 0.22, "+")
    lbl_c(25.06, 10.68, 0.5, 0.4, "Ŝ", pt=10.0, bold=True)
    box_bl(20.70, 6.85, 21.82, 7.31, "sg[·]", fill="#FDF0D5", stroke="#D4963B", dashed=True, pt=7.8)
    lbl_c(23.7, 7.08, 2.9, 0.4, "Uncertainty (σ̂_ch, σ̂_sym)", pt=7.8, tcol="#475569", align=PP_ALIGN.LEFT)

    arrow_bl([(16.18, 9.48), (16.54, 9.48), (16.54, 10.68), (16.96, 10.68)])
    arrow_bl([(16.18, 9.48), (16.96, 9.48)])
    arrow_bl([(16.18, 9.48), (16.54, 9.48), (16.54, 8.16), (16.96, 8.16)])
    arrow_bl([(20.70, 10.68), (24.14, 10.68)])
    arrow_bl([(20.70, 9.48), (21.46, 9.48)], dashed=True)
    arrow_bl([(18.53, 9.09), (18.53, 8.55)])
    arrow_bl([(20.10, 8.16), (20.96, 8.16)])
    arrow_bl([(22.68, 8.16), (23.24, 8.16)])
    arrow_bl([(23.68, 8.16), (24.36, 8.16), (24.36, 10.46)])
    arrow_bl([(24.58, 10.68), (24.92, 10.68)])

    # (c) Middle-Right ControlNet-Style Locked Base + LoRA
    lbl_c(20.1, 6.24, 10.0, 0.45, "(c) ControlNet-Style Locked Base + α-LoRA Refiner", pt=11.5, italic=True, align=PP_ALIGN.LEFT)
    lbl_c(15.66, 4.46, 1.15, 0.6, "(z₀, Σ, M_k)\n320×H_s×W_s", pt=7.8)
    box_bl(16.67, 3.07, 19.01, 4.25, "1-Pass DirectRefiner\n4× Swin-Latent (or Flow)\n+ Adapter g_ω(c_cond)", fill="#FDF0D5", stroke="#D4963B", pt=7.6)
    box_bl(19.32, 4.02, 21.00, 4.90, "z_dec(α)\n(1−α)z₀+αz_perc", fill="#DEF3EA", stroke="#5DAE8B", pt=7.4)
    box_bl(21.50, 5.00, 24.30, 5.82, "🔒 Frozen Base W₀\n(Locked Swin Decoder)", fill="#E9EEF4", stroke="#8595A8", pt=8.0)
    box_bl(21.50, 2.60, 24.30, 4.54, "Zero-Init Rank-24 LoRA", fill="#FDF4DF", stroke="#D4963B", pt=7.5, v_top=True)
    poly_bl([(21.66, 3.12), (22.34, 3.30), (22.34, 3.82), (21.66, 4.00)], fill="#ECE5FA", stroke="#8E75CC", text="A\nd×24", pt=7.0)
    circ_bl(22.90, 3.56, 0.21, "×α")
    poly_bl([(23.46, 3.30), (24.14, 3.12), (24.14, 4.00), (23.46, 3.82)], fill="#ECE5FA", stroke="#8E75CC", text="B\n24×d", pt=7.0)
    circ_bl(24.66, 4.46, 0.22, "+")
    lbl_c(25.14, 4.46, 0.45, 0.4, "x̂", pt=9.5, bold=True)

    arrow_bl([(16.20, 4.46), (16.42, 4.46), (16.42, 5.42), (20.16, 5.42), (20.16, 4.90)])
    arrow_bl([(16.20, 4.46), (16.42, 4.46), (16.42, 3.66), (16.67, 3.66)])
    arrow_bl([(19.01, 3.66), (19.16, 3.66), (19.16, 4.46), (19.32, 4.46)])
    arrow_bl([(21.00, 4.46), (21.22, 4.46), (21.22, 5.41), (21.50, 5.41)])
    arrow_bl([(21.00, 4.46), (21.22, 4.46), (21.22, 3.56), (21.50, 3.56)])
    arrow_bl([(24.30, 5.41), (24.66, 5.41), (24.66, 4.68)])
    arrow_bl([(24.30, 3.56), (24.66, 3.56), (24.66, 4.24)])
    arrow_bl([(24.88, 4.46), (25.04, 4.46)])

    # Legend Card
    box_bl(15.14, 0.42, 25.14, 2.12, "", fill="#FAFBFD", stroke="#CBD5E1", adj=0.08)
    lbl_c(15.9, 1.84, 1.4, 0.3, "Legend:", pt=8.5, bold=True, align=PP_ALIGN.LEFT)
    circ_bl(15.62, 1.34, 0.17, "+")
    lbl_c(17.6, 1.34, 3.4, 0.3, ": Element-wise addition", pt=7.8, tcol="#475569", align=PP_ALIGN.LEFT)
    circ_bl(15.62, 0.78, 0.17, "×")
    lbl_c(17.6, 0.78, 3.4, 0.3, ": Gated / scalar multiplication", pt=7.8, tcol="#475569", align=PP_ALIGN.LEFT)
    box_bl(20.12, 1.16, 20.76, 1.52, "", fill="#E9EEF4", stroke="#8595A8", adj=0.2)
    lbl_c(22.8, 1.34, 3.9, 0.3, ": Locked / Frozen Stage-1A", pt=7.8, tcol="#475569", align=PP_ALIGN.LEFT)
    box_bl(20.12, 0.60, 20.76, 0.96, "", fill="#FDF0D5", stroke="#D4963B", adj=0.2)
    lbl_c(22.8, 0.78, 3.9, 0.3, ": Trainable Stage-1B / LoRA", pt=7.8, tcol="#475569", align=PP_ALIGN.LEFT)

    prs.save(str(out_pptx))
    return True


# ==============================================================================
# 3. Native Editable Draw.io (`.drawio` / `<mxfile>`) — Exact Same 24.4 x 12.0 Layout
# ==============================================================================

def build_drawio(res: dict[str, Any] | None, thumbs: dict[str, tuple[Path, bytes, str]]) -> str:
    radii = _get_radii(res)
    r_str = f"r=[{radii[0]:.2f}, {radii[1]:.2f}, {radii[2]:.2f}, {radii[3]:.2f}]"
    PX = 68.0  # 1 cm = 68 px -> 1659 x 816 crisp Draw.io canvas
    PW = int(round(W_CM * PX))
    PH = int(round(H_CM * PX))

    cells: list[str] = ['<mxCell id="0"/>', '<mxCell id="1" parent="0"/>']
    cid = 10

    def nid() -> str:
        nonlocal cid
        cid += 1
        return f"n{cid}"

    def v_bl(x0: float, y0: float, x1: float, y1: float, label: str, style: str) -> str:
        vid = nid()
        x_px = x0 * PX
        y_px = (H_CM - y1) * PX
        w_px = (x1 - x0) * PX
        h_px = (y1 - y0) * PX
        cells.append(
            f'<mxCell id="{vid}" value="{xml_escape(label)}" style="html=1;{style}" vertex="1" parent="1">'
            f'<mxGeometry x="{x_px:.1f}" y="{y_px:.1f}" width="{w_px:.1f}" height="{h_px:.1f}" as="geometry"/></mxCell>'
        )
        return vid

    def e_bl(pts_bl: list[tuple[float, float]], style: str, label: str = "") -> str:
        eid = nid()
        pts = [(px * PX, (H_CM - py) * PX) for px, py in pts_bl]
        mid = ""
        if len(pts) > 2:
            mid = "<Array as=\"points\">" + "".join(f'<mxPoint x="{px:.1f}" y="{py:.1f}"/>' for px, py in pts[1:-1]) + "</Array>"
        cells.append(
            f'<mxCell id="{eid}" value="{xml_escape(label)}" style="html=1;rounded=1;{style}" edge="1" parent="1">'
            f'<mxGeometry relative="1" as="geometry">'
            f'<mxPoint x="{pts[0][0]:.1f}" y="{pts[0][1]:.1f}" as="sourcePoint"/>'
            f'<mxPoint x="{pts[-1][0]:.1f}" y="{pts[-1][1]:.1f}" as="targetPoint"/>{mid}</mxGeometry></mxCell>'
        )
        return eid

    # Dividers & Headers
    e_bl([(14.82, 0.22), (14.82, 11.78)], "strokeColor=#94A3B8;dashed=1;endArrow=none;")
    e_bl([(0.18, 5.76), (10.72, 5.76)], "strokeColor=#94A3B8;dashed=1;endArrow=none;")
    e_bl([(15.08, 6.60), (25.22, 6.60)], "strokeColor=#94A3B8;dashed=1;endArrow=none;")

    v_bl(0.16, 11.32, 11.0, 11.80, "<b>(a)</b> Symmetric <code>Swin-OMA-Flow</code> Transmission Pipeline", "text;align=left;verticalAlign=middle;fontSize=15;fontColor=#1E293B;")
    v_bl(0.21, 6.05, 1.83, 6.47, "Transmitter", "rounded=1;arcSize=35;fillColor=#DFEEFC;strokeColor=#6B9FD4;fontSize=11;")
    v_bl(0.21, 5.05, 1.83, 5.47, "Receiver", "rounded=1;arcSize=35;fillColor=#DFEEFC;strokeColor=#6B9FD4;fontSize=11;")

    v_bl(0.20, 8.36, 1.92, 9.74, "", f"shape=image;imageAspect=0;aspect=fixed;image=data:image/png,{thumbs['src'][2]};strokeColor=#94A3B8;")
    v_bl(0.20, 9.80, 1.92, 10.25, "Source <i>x</i>", "text;align=center;fontSize=12;")
    v_bl(2.22, 7.42, 10.02, 10.96, "<b>SwinJSCC Encoder <i>E</i><sub>φ</sub></b> (4-Stage Hierarchical, γ<sub>nom</sub>, k∈{32,64,96})",
         "rounded=1;arcSize=5;fillColor=#F7FAFC;strokeColor=#CBD5E1;verticalAlign=top;spacingTop=6;fontSize=12;")
    for sx, slbl in [(2.40, "S1<br>(C₁, H/2)"), (4.22, "S2<br>(C₂, H/4)"), (6.05, "S3<br>(C₃, H/8)"), (8.98, "S4 (I_k)<br>(320, H/16)")]:
        v_bl(sx, 8.05, sx + 0.62, 9.65, slbl, "shape=cube;size=10;fillColor=#9FE3E9;strokeColor=#24828D;fontSize=10;")
    for px, ptxt, pfc, pec in [
        (3.12, "Patch", "#ECE5FA", "#8E75CC"), (3.60, "Swin", "#DFEEFC", "#6B9FD4"),
        (4.94, "Patch", "#ECE5FA", "#8E75CC"), (5.42, "Swin", "#DFEEFC", "#6B9FD4"),
        (6.82, "Patch", "#ECE5FA", "#8E75CC"), (7.30, "Swin", "#DFEEFC", "#6B9FD4"),
        (7.78, "Chan", "#DEF3EA", "#5DAE8B"), (8.26, "Rate", "#FDF0D5", "#D4963B"),
    ]:
        v_bl(px, 8.42, px + 0.44, 9.28, ptxt, f"rounded=1;fillColor={pfc};strokeColor={pec};fontSize=9;")

    v_bl(10.22, 7.42, 14.62, 10.96, f"<b>16×256 Multi-Ring Frame <i>X<sub>f</sub></i></b><br><br>16×256 Grid + 4-Ring Probes<br>{r_str}",
         "rounded=1;arcSize=5;fillColor=#FFFFFF;strokeColor=#CBD5E1;verticalAlign=top;spacingTop=6;fontSize=11;")
    v_bl(13.66, 8.03, 14.50, 10.09, "10-bit<br><b>[32,10,12]<br>BCH<br>AGC</b>", "rounded=1;fillColor=#FDF0D5;strokeColor=#D4963B;fontSize=10;")
    v_bl(11.34, 3.86, 14.62, 7.06, "<b>Baseband RF Impairments</b><hr>C2: PA Saturation | C3: Impulsive<br>C4: Widely-Linear I/Q | C5: Fading+CQI",
         "rounded=1;arcSize=6;fillColor=#FCF1F0;strokeColor=#D9928E;fontSize=11;")

    v_bl(12.57, 1.16, 14.19, 3.28, "Stage-1A<br><b>Gated WL-DA<br>Frontend</b>", "rounded=1;fillColor=#DEF3EA;strokeColor=#5DAE8B;fontSize=11;")
    v_bl(10.53, 1.16, 12.15, 3.28, "Stage-1B<br><b>α-Controllable<br>Refiner</b>", "rounded=1;fillColor=#ECE5FA;strokeColor=#8E75CC;fontSize=11;")
    v_bl(3.86, 0.72, 10.12, 3.72, "<b>SwinJSCC Decoder <i>D</i><sub>ψ</sub> + Rank-24 α-LoRA</b> (4-Stage, γ̂<sub>est</sub>)",
         "rounded=1;arcSize=5;fillColor=#F7FAFC;strokeColor=#CBD5E1;verticalAlign=top;spacingTop=6;fontSize=12;")
    for sx, slbl in [(9.12, "S4"), (7.58, "S3"), (6.00, "S2"), (4.22, "S1")]:
        v_bl(sx, 1.25, sx + 0.62, 2.75, slbl, "shape=cube;size=10;fillColor=#9FE3E9;strokeColor=#24828D;fontSize=10;")
    v_bl(0.18, 1.57, 1.70, 2.79, "", f"shape=image;imageAspect=0;aspect=fixed;image=data:image/png,{thumbs['det'][2]};strokeColor=#6B9FD4;")
    v_bl(1.94, 1.57, 3.46, 2.79, "", f"shape=image;imageAspect=0;aspect=fixed;image=data:image/png,{thumbs['perc'][2]};strokeColor=#8E75CC;")
    v_bl(0.20, 0.60, 3.46, 1.05, "Distortion (α=0) ───⚪─── Perception (α=1)", "text;align=center;fontSize=10;fontColor=#475569;")

    e_bl([(1.92, 9.05), (2.22, 9.05)], "strokeColor=#1E293B;endArrow=block;")
    e_bl([(10.02, 9.05), (10.22, 9.05)], "strokeColor=#1E293B;endArrow=block;")
    e_bl([(14.08, 7.42), (14.08, 7.06)], "strokeColor=#1E293B;endArrow=block;")
    e_bl([(14.08, 3.86), (14.08, 2.22), (14.19, 2.22)], "strokeColor=#1E293B;endArrow=block;")
    e_bl([(12.57, 2.22), (12.15, 2.22)], "strokeColor=#1E293B;endArrow=block;")
    e_bl([(10.53, 2.22), (10.12, 2.22)], "strokeColor=#1E293B;endArrow=block;")
    e_bl([(3.86, 2.18), (3.46, 2.18)], "strokeColor=#1E293B;endArrow=block;")

    # (b) & (c) & Legend
    v_bl(15.08, 11.32, 25.10, 11.80, "<b>(b)</b> <i>Dual-Anchor WL-DA &amp; Zero-Residual Gated Frontend</i>", "text;align=left;fontSize=14;")
    v_bl(16.96, 10.31, 20.70, 11.05, "<b>Unclipped Subband-LMMSE</b><br>Ŝ<sub>LMMSE</sub>, ν<sub>b</sub>, γ̂<sub>lin</sub> (Step-0: ΔS<sub>θ</sub>≡0)", "rounded=1;fillColor=#DFEEFC;strokeColor=#6B9FD4;fontSize=10;")
    v_bl(16.96, 9.09, 20.70, 9.87, "<b>2×2 WL-Gram &amp; Circularity Gate</b><br>O(N<sub>d</sub>) Pool c<sub>2,b</sub> → g<sub>WL</sub>, η̄<sub>DA</sub>, ΔŜ<sub>WL</sub>", "rounded=1;fillColor=#DEF3EA;strokeColor=#5DAE8B;fontSize=10;")
    v_bl(21.46, 9.14, 23.70, 9.82, "Closed-Form WL-DA<br>27.70 dB (C4)", "rounded=1;dashed=1;fillColor=#EFFAF5;strokeColor=#5DAE8B;fontSize=9;")
    v_bl(16.96, 7.77, 20.10, 8.55, "<b>Wideband Operator Tr.</b><br>16R Probes → C<sub>op</sub>, γ̂<sub>est</sub>, g<sub>f</sub>", "rounded=1;fillColor=#ECE5FA;strokeColor=#8E75CC;fontSize=10;")
    v_bl(20.96, 7.77, 22.68, 8.55, "<b>21-d MLP f<sub>θ</sub></b><br>Zero-Init", "rounded=1;fillColor=#ECE5FA;strokeColor=#8E75CC;fontSize=10;")
    v_bl(23.24, 7.94, 23.68, 8.38, "<b>×</b>", "ellipse;fillColor=#FFFFFF;strokeColor=#1E293B;")
    v_bl(24.14, 10.46, 24.58, 10.90, "<b>+</b>", "ellipse;fillColor=#FFFFFF;strokeColor=#1E293B;")
    v_bl(20.70, 6.85, 21.82, 7.31, "sg[·]", "rounded=1;dashed=1;fillColor=#FDF0D5;strokeColor=#D4963B;fontSize=10;")
    v_bl(22.24, 6.85, 25.10, 7.31, "Uncertainty (σ̂<sub>ch</sub>, σ̂<sub>sym</sub>)", "text;align=left;fontSize=10;fontColor=#475569;")

    v_bl(15.08, 6.00, 25.10, 6.48, "<b>(c)</b> <i>ControlNet-Style Locked Base + α-LoRA Refiner</i>", "text;align=left;fontSize=14;")
    v_bl(16.67, 3.07, 19.01, 4.25, "<b>1-Pass DirectRefiner</b><br>4× Swin-Latent + g<sub>ω</sub>", "rounded=1;fillColor=#FDF0D5;strokeColor=#D4963B;fontSize=10;")
    v_bl(19.32, 4.02, 21.00, 4.90, "<b>z<sub>dec</sub>(α)</b><br>(1−α)z₀+αz<sub>perc</sub>", "rounded=1;fillColor=#DEF3EA;strokeColor=#5DAE8B;fontSize=10;")
    v_bl(21.50, 5.00, 24.30, 5.82, "🔒 <b>Frozen Base W₀</b><br>(Locked Swin Decoder)", "rounded=1;fillColor=#E9EEF4;strokeColor=#8595A8;fontSize=10;")
    v_bl(21.50, 2.60, 24.30, 4.54, "<b>Zero-Init Rank-24 LoRA</b><br>A (d×24) → ×α → B (24×d)", "rounded=1;fillColor=#FDF4DF;strokeColor=#D4963B;fontSize=10;")
    v_bl(24.44, 4.24, 24.88, 4.68, "<b>+</b>", "ellipse;fillColor=#FFFFFF;strokeColor=#1E293B;")
    v_bl(15.14, 0.42, 25.14, 2.12, "<b>Legend:</b>   (+) Element-wise add   |   (×) Gated multiply   |   [Locked Gray] Frozen Stage-1A   |   [Warm Amber] Trainable Stage-1B / LoRA",
         "rounded=1;fillColor=#FAFBFD;strokeColor=#CBD5E1;fontSize=10;fontColor=#475569;")

    cells_xml = "\n        ".join(cells)
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<mxfile host="app.diagrams.net" modified="2026-12-23T13:45:00.000Z" agent="Swin-OMA-Flow CVPR-Style Builder" version="24.7.8" type="device">
  <diagram id="swin-oma-flow-cvpr-v2" name="FigA0 Swin-OMA-Flow Architecture">
    <mxGraphModel dx="{PW}" dy="{PH}" grid="1" gridSize="8" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="{PW}" pageHeight="{PH}" math="0" shadow="0">
      <root>
        {cells_xml}
      </root>
    </mxGraphModel>
  </diagram>
</mxfile>
"""


# ==============================================================================
# 4. Compile TikZ -> PDF -> Editable SVG (`text_as_path=False`) & 600-DPI PNG
# ==============================================================================

def _compile_tikz_and_export(tex_path: Path, pdf_path: Path, svg_path: Path, png_path: Path) -> bool:
    tectonic_bin = shutil.which("tectonic") or str(Path.home() / ".local/bin/tectonic")
    if not Path(tectonic_bin).exists():
        return False

    env = os.environ.copy()
    env.setdefault("http_proxy", "http://127.0.0.1:21946")
    env.setdefault("https_proxy", "http://127.0.0.1:21946")

    with tempfile.TemporaryDirectory() as tdir:
        td = Path(tdir)
        shutil.copy2(tex_path, td / tex_path.name)
        if ASSET_DIR.exists():
            shutil.copytree(ASSET_DIR, td / "assets")
        r = subprocess.run([tectonic_bin, tex_path.name], cwd=str(td), env=env, capture_output=True, text=True)
        if r.returncode != 0:
            print("[EditableFigA0] Tectonic compile stderr:\n", r.stderr, file=sys.stderr)
            return False
        shutil.copy2(td / f"{tex_path.stem}.pdf", pdf_path)

    # Convert PDF -> Editable-text SVG + 600-DPI PNG via PyMuPDF (either in current env or cached uv)
    py_code = (
        "import pymupdf, sys; "
        "doc = pymupdf.open(sys.argv[1]); "
        "open(sys.argv[2], 'w', encoding='utf-8').write(doc[0].get_svg_image(text_as_path=False)); "
        "doc[0].get_pixmap(dpi=600).save(sys.argv[3])"
    )
    try:
        import pymupdf  # type: ignore
        doc = pymupdf.open(str(pdf_path))
        svg_path.write_text(doc[0].get_svg_image(text_as_path=False), encoding="utf-8")
        doc[0].get_pixmap(dpi=600).save(str(png_path))
        return True
    except ImportError:
        uv_bin = shutil.which("uv") or str(Path.home() / ".local/bin/uv")
        if Path(uv_bin).exists():
            r2 = subprocess.run(
                [uv_bin, "run", "--offline", "--with", "pymupdf", "python3", "-c", py_code, str(pdf_path), str(svg_path), str(png_path)],
                capture_output=True, text=True,
            )
            if r2.returncode == 0:
                return True
    return False


def build_all_figA0(
    res: dict[str, Any] | None = None,
    extra_png_paths: list[Path] | None = None,
) -> dict[str, Path]:
    if res is None and RES_PATH.exists():
        res = json.loads(RES_PATH.read_text())
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    thumbs = _load_thumbs()

    tex_path = FIG_DIR / "figA0_system_architecture.tex"
    pdf_path = FIG_DIR / "figA0_system_architecture.pdf"
    svg_path = FIG_DIR / "figA0_system_architecture.svg"
    png_path = FIG_DIR / "figA0_system_architecture.png"
    pptx_path = FIG_DIR / "figA0_system_architecture.pptx"
    drawio_path = FIG_DIR / "figA0_system_architecture.drawio"

    tex_path.write_text(build_tikz_source(res, asset_rel_prefix="assets"), encoding="utf-8")
    drawio_path.write_text(build_drawio(res, thumbs), encoding="utf-8")

    ok_tikz = _compile_tikz_and_export(tex_path, pdf_path, svg_path, png_path)
    if not ok_tikz and not pdf_path.exists():
        raise RuntimeError("TikZ compilation failed and no pre-built figA0 PDF exists.")

    for ep in (extra_png_paths or []):
        if png_path.exists() and ep.resolve() != png_path.resolve():
            shutil.copy2(png_path, ep)

    pptx_ok = build_pptx(pptx_path, res, thumbs)
    if not pptx_ok:
        uv_bin = shutil.which("uv") or str(Path.home() / ".local/bin/uv")
        if Path(uv_bin).exists():
            subprocess.run(
                [uv_bin, "run", "--offline", "--with", "python-pptx", "--with", "pillow", "python3", str(Path(__file__).resolve()), "--pptx-only"],
                check=False,
            )

    print(
        f"[EditableFigA0-CVPR] Exported TikZ ({tex_path.stat().st_size // 1024} KB), "
        f"PDF ({pdf_path.stat().st_size // 1024} KB), "
        f"SVG ({svg_path.stat().st_size // 1024} KB, editable text), "
        f"Draw.io ({drawio_path.stat().st_size // 1024} KB), "
        f"PPTX ({pptx_path.stat().st_size // 1024 if pptx_path.exists() else 0} KB), "
        f"PNG ({png_path.stat().st_size // 1024} KB, 600 DPI)",
        flush=True,
    )
    return {
        "tex": tex_path,
        "pdf": pdf_path,
        "svg": svg_path,
        "drawio": drawio_path,
        "pptx": pptx_path,
        "png": png_path,
    }


if __name__ == "__main__":
    if "--pptx-only" in sys.argv:
        res_d = json.loads(RES_PATH.read_text()) if RES_PATH.exists() else None
        ok = build_pptx(FIG_DIR / "figA0_system_architecture.pptx", res_d, _load_thumbs())
        sys.exit(0 if ok else 1)
    build_all_figA0()
