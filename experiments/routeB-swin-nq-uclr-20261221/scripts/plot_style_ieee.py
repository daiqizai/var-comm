"""Self-Contained IEEE Print-Size (7.14-in Double-Column) `figures4papers` Style & Plate Helper
for Route B (`Swin-NQ + UCLR + SC-PBA`).
"""
from __future__ import annotations

from dataclasses import dataclass
import os
import sys
from pathlib import Path
from typing import Any

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["SOURCE_DATE_EPOCH"] = "1797292800"
sys.dont_write_bytecode = True

THIS_DIR = Path(__file__).resolve().parent
SRC_DIR = THIS_DIR.parent / "src"
for _p in (str(THIS_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from swin_nq_routeB import formal_common as fc

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle
import numpy as np

VECTOR_DIR = fc.FORMAL_ROOT / "figures4papers_vector"
VECTOR_DIR.mkdir(parents=True, exist_ok=True)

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
    pdf_repo = fc.ARTIFACT_DIR / f"{stem}.pdf"
    pdf_p = VECTOR_DIR / f"{stem}.pdf"
    svg_p = VECTOR_DIR / f"{stem}.svg"
    fig.savefig(png_p, dpi=600, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(pdf_repo, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(svg_p, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"  [figures4papers] Exported {png_p.name} (600 DPI) + {pdf_repo.name} (vector PDF)", flush=True)


def _draw_visual_plate(
    rows_data: list[dict[str, Any]],
    stem: str,
) -> None:
    """Renders a 2-condition IEEE 7.14-in full-resolution 768x512 Kodak24 visual plate with
    Dual-ROI zoomed detail crops (ROI 1: #B64342 crimson, ROI 2: #D49B00 gold) for every method."""
    n_cols = len(rows_data[0]["columns"])
    fig = plt.figure(figsize=(IEEE_DBL_W, 4.90))
    outer = GridSpec(2, 1, figure=fig, hspace=0.28)

    for r_idx, row in enumerate(rows_data):
        sub = outer[r_idx].subgridspec(2, n_cols, height_ratios=[1.12, 0.88], hspace=0.06, wspace=0.11)
        roi1 = row["roi1"]
        roi2 = row["roi2"]

        for c_idx, col_item in enumerate(row["columns"]):
            img = np.clip(col_item["img_hwc"], 0.0, 1.0)
            ax_top = fig.add_subplot(sub[0, c_idx])
            ax_top.imshow(img)
            ax_top.set_xticks([])
            ax_top.set_yticks([])
            for sp in ax_top.spines.values():
                sp.set_visible(True)
                sp.set_linewidth(1.1 if col_item.get("is_ours") else 0.5)
                sp.set_edgecolor(PALETTE["blue_main"] if col_item.get("is_ours") else PALETTE["gray"])

            for (rx, ry, rw, rh), rcol in [(roi1, PALETTE["red_strong"]), (roi2, PALETTE["gold"])]:
                ax_top.add_patch(Rectangle((rx, ry), rw, rh, fill=False, edgecolor=rcol, linewidth=0.95))

            title_color = PALETTE["blue_main"] if col_item.get("is_ours") else PALETTE["black"]
            ax_top.set_title(
                f"{col_item['title']}\n{col_item['badge']}",
                fontsize=5.85,
                fontweight="bold" if col_item.get("is_ours") else "normal",
                color=title_color,
                pad=2.5,
            )
            if c_idx == 0:
                ax_top.set_ylabel(row["row_label"], fontsize=7.0, fontweight="bold", labelpad=3)

            roi_gs = sub[1, c_idx].subgridspec(1, 2, wspace=0.05)
            for z_i, ((rx, ry, rw, rh), rcol) in enumerate([(roi1, PALETTE["red_strong"]), (roi2, PALETTE["gold"])]):
                ax_z = fig.add_subplot(roi_gs[0, z_i])
                crop = img[ry : ry + rh, rx : rx + rw]
                ax_z.imshow(crop, interpolation="nearest")
                ax_z.set_xticks([])
                ax_z.set_yticks([])
                for sp in ax_z.spines.values():
                    sp.set_visible(True)
                    sp.set_edgecolor(rcol)
                    sp.set_linewidth(1.15)

    save_pub_figure(fig, stem)
