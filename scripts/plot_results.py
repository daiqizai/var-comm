#!/usr/bin/env python3
"""Render Publication Quantitative Panels from `results/benchmark_3datasets_3seeds.json`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

PALETTE = {
    "blue_main": "#0F4D92",
    "teal": "#42949E",
    "red": "#B64342",
    "orange": "#E4872C",
    "violet": "#9A4D8E",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot 5G NR HDA-GenBC multi-user broadcast results.")
    parser.add_argument("--results", type=Path, default=ROOT / "results" / "benchmark_3datasets_3seeds.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "figures")
    args = parser.parse_args()

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "pdf.fonttype": 42,
    })
    data = json.loads(args.results.read_text(encoding="utf-8"))
    fig = plt.figure(figsize=(14.5, 8.5))
    gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.25)

    ax_a = fig.add_subplot(gs[0, 0])
    e2a = data["exp2a_fair_2d_pareto_frontier_3datasets_3seeds"]["Ext100"]["methods"]
    ox = [v["weak_2dB"]["dino"] for k, v in e2a.items() if k.startswith("Orthogonal_5GNR_")]
    oy = [v["strong_18dB"]["psnr"] for k, v in e2a.items() if k.startswith("Orthogonal_5GNR_")]
    ax_a.scatter(ox, oy, s=46, color=PALETTE["teal"], marker="s", label="15 Orthogonal 5G NR HDA $(\\tau,\\rho)$")
    alphas = [0.50, 0.62, 0.72, 0.82, 0.90]
    sx = [e2a[f"Proposed_Superposition_5GNR_a{a:.2f}"]["weak_2dB"]["dino"] for a in alphas]
    sy = [e2a[f"Proposed_Superposition_5GNR_a{a:.2f}"]["strong_18dB"]["psnr"] for a in alphas]
    ax_a.plot(sx, sy, "-o", color=PALETTE["blue_main"], lw=2.5, label="Proposed Superposition HDA-GenBC")
    ax_a.set_xlabel("Weak User (2 dB) DINOv2 $\\uparrow$")
    ax_a.set_ylabel("Strong User (18 dB) PSNR (dB) $\\uparrow$")
    ax_a.legend(loc="lower left", fontsize=8.0)
    ax_a.set_title("(a) 2D Multi-User Broadcast Pareto Frontier")

    ax_b = fig.add_subplot(gs[0, 1])
    e2b = data["exp2b_1waveform_8receivers_profile_3datasets_3seeds"]["Ext100"]
    snrs = [-1.0, 0.5, 2.0, 4.0, 8.0, 12.0, 16.0, 20.0]
    for mk, lbl, col in [
        ("Proposed_CRCGated_Superposition_HDA_GenBC", "Proposed CRC-Gated HDA-GenBC", PALETTE["blue_main"]),
        ("Ungated_Superposition_5GNR_Ablation", "Ungated Superposition", PALETTE["violet"]),
        ("Best_Orthogonal_5GNR_HDA_t0.5_r0.7", "Best Orthogonal 5G NR HDA", PALETTE["teal"]),
        ("Pure_Analog_Broadcast", "Pure Analog", PALETTE["red"]),
        ("Pure_Digital_5GNR_GenVAR", "Pure Digital 5G NR + VAR", PALETTE["orange"]),
    ]:
        ax_b.plot(snrs, [e2b[f"SNR_{s}dB"]["methods"][mk]["psnr"] for s in snrs], "-o", color=col, lw=2.0, label=lbl)
    ax_b.set_xlabel("Receiver SNR (dB)")
    ax_b.set_ylabel("Ext100 PSNR (dB) $\\uparrow$")
    ax_b.legend(loc="upper left", fontsize=7.8)
    ax_b.set_title("(b) 1-Waveform-to-8-Receivers Fidelity Profile")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output_dir / "fig_quantitative_4panel.pdf", bbox_inches="tight")
    fig.savefig(args.output_dir / "fig_quantitative_4panel.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
