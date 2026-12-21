"""Formal IEEE Print-Size (7.14-in Double-Column) `figures4papers` Suite for Full-Scale (~33-39M SwinJSCC)
Mainline A (Swin-OMA-Flow) and Mainline B (Swin-NQ-Flow).

Strictly implements the `figures4papers` skill guidelines:
  - Exact PALETTE & house rcParams (top/right spines off, frameless dedicated legend axes, Arial/Helvetica/
    Liberation Sans/DejaVu Sans typography, deterministic SOURCE_DATE_EPOCH vector metadata).
  - Print-safe grayscale-distinguishable bar hatches and distinct marker shapes on line trends.
  - Full-resolution 768x512 Kodak24 Dual-ROI (ROI 1 #B64342, ROI 2 #D49B00) visual inspection plates
    rendered directly from the trained ~33-39M Swin checkpoints on CUDA_VISIBLE_DEVICES=0.
  - Exports 600-DPI PNGs directly to ARTIFACT_DIR for Markdown embedding + editable vector PDF & SVG
    in ARTIFACT_DIR / 'scratch/formal_arena/figures4papers_vector/'.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Sequence

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["SOURCE_DATE_EPOCH"] = "1797292800"
sys.dont_write_bytecode = True

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from swin_nq_routeB import formal_common as fc

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np
import torch

import run_formal_trackA as ta
import run_formal_trackB as tb
import upgrade_ours_nq_flow as up_b

VECTOR_DIR = fc.FORMAL_ROOT / "figures4papers_vector"
VECTOR_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# 1. `figures4papers` House Palette, Typography & Export Helpers
# ==============================================================================

PALETTE: dict[str, str] = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_1": "#DDF3DE",
    "green_2": "#AADCA9",
    "green_3": "#8BCF8B",
    "red_1": "#F6CFCB",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral": "#CFCECE",
    "highlight": "#FFD700",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "gray": "#767676",
    "slate": "#4D4D4D",
    "black": "#272727",
    "gold": "#D49B00",
    "banner_bg": "#EAF2FB",
    "grid": "#E3E7EB",
}

IEEE_DBL_W = 7.14  # inches


@dataclass(frozen=True)
class FigureStyle:
    font_size: float = 8.0
    axes_linewidth: float = 0.88
    font_family: tuple[str, ...] = ("Arial", "Helvetica", "Liberation Sans", "DejaVu Sans", "sans-serif")


def apply_publication_style(style: FigureStyle | None = None) -> None:
    s = style or FigureStyle()
    installed = {f.name for f in font_manager.fontManager.ttflist}
    fam = [f for f in s.font_family if f in installed or f == "sans-serif"]
    plt.rcParams.update({
        "font.family": fam,
        "font.size": s.font_size,
        "text.usetex": False,
        "axes.linewidth": s.axes_linewidth,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelsize": s.font_size,
        "axes.titlesize": s.font_size + 0.4,
        "axes.titleweight": "bold",
        "legend.frameon": False,
        "legend.fontsize": s.font_size - 0.35,
        "xtick.labelsize": s.font_size - 0.45,
        "ytick.labelsize": s.font_size - 0.45,
        "xtick.major.pad": 2.0,
        "ytick.major.pad": 2.0,
        "text.color": PALETTE["black"],
        "axes.edgecolor": PALETTE["black"],
        "axes.labelcolor": PALETTE["black"],
        "xtick.color": PALETTE["black"],
        "ytick.color": PALETTE["black"],
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def style_grid(ax: plt.Axes, axis: str = "y") -> None:
    ax.grid(True, axis=axis, color=PALETTE["grid"], linestyle="--", linewidth=0.55, alpha=0.85, zorder=0)
    ax.set_axisbelow(True)


def save_pub_figure(fig: plt.Figure, stem: str) -> None:
    png_p = fc.ARTIFACT_DIR / f"{stem}.png"
    pdf_p = VECTOR_DIR / f"{stem}.pdf"
    svg_p = VECTOR_DIR / f"{stem}.svg"
    fig.savefig(png_p, dpi=600, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(svg_p, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"  [figures4papers] Exported {png_p.name} (600 DPI) + vector PDF/SVG", flush=True)


# ==============================================================================
# 2. Mainline A (`Swin-OMA-Flow`) Formal Figures (figA1 .. figA4)
# ==============================================================================

