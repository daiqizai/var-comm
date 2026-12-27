#!/usr/bin/env python3
"""Standalone publication figure generator for VecFlow-JSCC (paper/vecflow-jscc)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "legend.frameon": True,
    "legend.framealpha": 0.94,
    "legend.edgecolor": "#CCCCCC",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLUE_DARK = "#1B4F72"
C_BLUE_MAIN = "#2874A6"
C_BLUE_LIGHT = "#5DADE2"
C_GREEN = "#1E8449"
C_RED = "#C0392B"
C_ORANGE = "#D35400"
C_GRAY_DARK = "#4D5656"
C_GRAY_LIGHT = "#AAB7B8"


def plot_fig1_vecflow() -> None:
    t1 = json.loads((RES / "track1_vecflow.json").read_text(encoding="utf-8"))
    summ = t1["part1b"]["summary"]
    snrs = [-2, 2, 6, 10]
    p_keys = [f"Rayleigh_{s}dB" for s in snrs]

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.2))

    series = [
        ("VecFlow_MMSE_1Step", "VecFlow 1-Step Mean (NFE=1)", C_BLUE_DARK, "-o", 2.4),
        ("VecFlow_RDP_Knob_eta0.5", "VecFlow RDP Knob (η=0.5)", C_BLUE_MAIN, "-s", 2.4),
        ("VecFlow_Simultaneous_NFE2", "VecFlow Generative (NFE=2)", C_GREEN, "-^", 2.2),
        ("ScalarFlow_Direct_tmean", "ScalarFlow Direct (t_mean, NFE=4)", C_ORANGE, "--D", 1.9),
        ("Linear_MMSE_Wiener", "Linear MMSE Wiener", C_GRAY_DARK, ":v", 1.9),
        ("ScalarFlow_ReNoise_tmax", "ScalarFlow Re-Noised (t_max, NFE=4)", C_RED, "--x", 1.9),
    ]

    ax = axes[0]
    for key, lbl, col, sty, lw in series:
        ys = [summ[pk]["Pooled374"]["means"][key]["psnr"] for pk in p_keys]
        ax.plot(snrs, ys, sty, color=col, linewidth=lw, markersize=6.5, label=lbl)
    ax.set_title("(a) 4-Subband Rayleigh Fading: Fidelity (PSNR ↑)")
    ax.set_xlabel("Average Channel SNR (dB)")
    ax.set_ylabel("PSNR (dB) across 374 Held-Out Images")
    ax.set_xticks(snrs)
    ax.set_ylim(13.2, 21.3)
    ax.legend(fontsize=8.3, loc="lower right")

    ax = axes[1]
    prof_keys = ["Profile-LowFreqClean", "Profile-LowFreqFaded", "Rayleigh_average"]
    prof_labels = ["LF-Clean\n(12,4,0,-6 dB)", "LF-Faded\n(-6,0,4,12 dB)", "Rayleigh Avg\n(-2..10 dB)"]
    bar_methods = [
        ("Linear_MMSE_Wiener", "Linear Wiener", C_GRAY_LIGHT, "//"),
        ("ScalarFlow_ReNoise_tmax", "Scalar ReNoise (t_max)", C_RED, "\\\\"),
        ("ScalarFlow_Direct_tmean", "Scalar Direct (t_mean)", C_ORANGE, ".."),
        ("VecFlow_RDP_Knob_eta0.5", "VecFlow η=0.5 (Proposed)", C_BLUE_MAIN, ""),
        ("VecFlow_Simultaneous_NFE2", "VecFlow NFE=2 (Proposed)", C_GREEN, ""),
    ]
    x = np.arange(len(prof_keys))
    w = 0.155
    for idx, (m_key, lbl, col, hat) in enumerate(bar_methods):
        vals = [summ[pk]["Pooled374"]["means"][m_key]["lpips_alex"] for pk in prof_keys]
        offs = (idx - 2) * w
        bars = ax.bar(
            x + offs, vals, width=w * 0.92, color=col, edgecolor="black",
            linewidth=1.1, hatch=hat, label=lbl,
        )
        for b, v in zip(bars, vals):
            if m_key in ("VecFlow_Simultaneous_NFE2", "ScalarFlow_Direct_tmean"):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.2f}",
                        ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_title("(b) Perceptual Distortion Under Heterogeneous Fading (LPIPS ↓)")
    ax.set_ylabel("LPIPS-Alex (Lower is Better)")
    ax.set_xticks(x)
    ax.set_xticklabels(prof_labels)
    ax.set_ylim(0.22, 0.62)
    ax.legend(fontsize=8.2, loc="upper right")

    ax = axes[2]
    r_avg = summ["Rayleigh_average"]["Pooled374"]["means"]
    etas = [
        ("VecFlow_RDP_Knob_eta0.0", "η=0.0 (1-Step Mean)"),
        ("VecFlow_RDP_Knob_eta0.5", "η=0.5 (DINO Peak)"),
        ("VecFlow_RDP_Knob_eta0.75", "η=0.75 (LPIPS Min)"),
        ("VecFlow_RDP_Knob_eta1.0", "η=1.0 (Full Flow NFE=4)"),
    ]
    rx = [r_avg[k]["lpips_alex"] for k, _ in etas]
    ry = [r_avg[k]["psnr"] for k, _ in etas]
    ax.plot(rx, ry, "-o", color=C_BLUE_DARK, linewidth=2.5, markersize=8, label="VecFlow Zero-Retraining RDP Curve")
    for (k, txt), px, py in zip(etas, rx, ry):
        dx, dy = (0.004, 0.06) if "0.75" not in txt else (0.004, -0.18)
        ax.annotate(txt, (px, py), xytext=(px + dx, py + dy), fontsize=8.3, fontweight="bold", color=C_BLUE_DARK)

    comps = [
        ("VecFlow_Simultaneous_NFE2", "VecFlow NFE=2", C_GREEN, "^", 95),
        ("VecFlow_CleanFirst_NFE16", "VecFlow CleanFirst (NFE=16)", C_BLUE_LIGHT, "P", 80),
        ("VecFlow_NoisyFirst_NFE16", "VecFlow NoisyFirst (NFE=16)", "#7D3C98", "X", 80),
        ("ScalarFlow_Direct_tmean", "Scalar Direct (t_mean)", C_ORANGE, "D", 85),
        ("Linear_MMSE_Wiener", "Linear Wiener", C_GRAY_DARK, "v", 85),
        ("ScalarFlow_ReNoise_tmax", "Scalar ReNoise (t_max)", C_RED, "s", 85),
    ]
    for k, lbl, col, mk, sz in comps:
        ax.scatter(
            [r_avg[k]["lpips_alex"]], [r_avg[k]["psnr"]],
            color=col, marker=mk, s=sz, edgecolors="black", linewidths=0.9, zorder=5, label=lbl,
        )
    ax.set_title("(c) Distortion–Perception Frontier (Rayleigh Avg: Top-Left Ideal)")
    ax.set_xlabel("Perceptual Distortion LPIPS-Alex (↓ Better)")
    ax.set_ylabel("Pixel Fidelity PSNR in dB (↑ Better)")
    ax.set_xlim(0.325, 0.515)
    ax.set_ylim(15.6, 19.05)
    ax.legend(fontsize=7.9, loc="lower left")

    fig.suptitle("VecFlow-JSCC: Anisotropic Vector-Time Fading-Boundary Rectified Flow", fontsize=13.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_vecflow_fading_and_rdp.pdf", bbox_inches="tight")
    fig.savefig(FIG / "fig1_vecflow_fading_and_rdp.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG / 'fig1_vecflow_fading_and_rdp.pdf'} and .png")


if __name__ == "__main__":
    plot_fig1_vecflow()
