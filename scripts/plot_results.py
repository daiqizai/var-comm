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

ROOT = Path(__file__).resolve().parents[1]

PALETTE = {
    "blue_main": "#0F4D92",
    "teal": "#42949E",
    "red": "#B64342",
    "orange": "#E4872C",
    "violet": "#9A4D8E",
    "green": "#54A24B",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Const2D Dual-Path 64-QAM quantitative summary.")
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
    nc = data["exp3a_centered_posterior_norm_collapse_curve"]
    snrs_a = [6, 8, 10, 12, 14, 16, 18, 20]
    for mk, lbl, col in [
        ("const2d_64x64", "Proposed 2D 64x64 Lattice", PALETTE["blue_main"]),
        ("pca_binary_gray", "12-Bit Binary-PCA Gray", PALETTE["teal"]),
        ("native", "Native VQ Index", PALETTE["red"]),
    ]:
        ax_a.plot(snrs_a, [nc[f"SNR_{s}dB"][mk] for s in snrs_a], "-o", color=col, lw=2.2, label=lbl)
    ax_a.set_xlabel("Rayleigh 64-QAM SNR (dB)")
    ax_a.set_ylabel("Centered Norm Ratio $\\eta_{\\mathrm{norm}}$")
    ax_a.legend(loc="lower right", fontsize=8.2)
    ax_a.set_title("(a) Centered VQ Posterior Norm-Collapse Elimination")

    ax_d = fig.add_subplot(gs[0, 1])
    e3c = data["exp3c_3gpp_bg1_ldpc_64qam_waterfall_3datasets_3seeds"]["datasets"]["Ext100"]
    snrs_d = [s for s in (8.0, 9.5, 11.0, 12.5, 14.0, 16.0, 18.0, 20.5, 23.0) if f"SNR_{s}dB" in e3c]
    for mk, lbl, col in [
        ("Proposed_Const2D_BG1_64QAM_SoftAPP_DualPath", "Proposed Const2D + BG1 Soft-APP Dual-Path", PALETTE["blue_main"]),
        ("Native_BG1_64QAM_SoftAPP_DualPath", "Native + BG1 Soft-APP Dual-Path", PALETTE["violet"]),
        ("Const2D_BG1_64QAM_Hard", "Const2D + BG1 Hard", PALETTE["teal"]),
        ("Native_BG1_64QAM_Hard", "Native + BG1 Hard", PALETTE["red"]),
    ]:
        ax_d.plot(snrs_d, [e3c[f"SNR_{s}dB"]["unconditional_methods"][mk]["dino"] for s in snrs_d], "-o", color=col, lw=2.0, label=lbl)
    ax_d.set_xlabel("3GPP BG1 LDPC + 64-QAM SNR (dB)")
    ax_d.set_ylabel("Ext100 DINOv2 $\\uparrow$")
    ax_d.legend(loc="upper left", fontsize=7.8)
    ax_d.set_title("(b) 3GPP TS 38.212 BG1 LDPC + 64-QAM Cliff Elimination")

    ax_c = fig.add_subplot(gs[1, 0])
    e3b = data["exp3b_2x2_ablation_and_16qam_vs_64qam_3datasets_3seeds"]["Ext100"]
    snrs_c = [s for s in (8, 11, 14, 17, 20, 23, 26) if f"SNR_{s}dB" in e3b]
    for mk, lbl, col, ls in [
        ("Proposed_Const2D_2x2_DiscreteKV_SoftDec", "Proposed 64-QAM Dual-Path (182 syms)", PALETTE["blue_main"], "-"),
        ("ProtocolII_MatchedSym_16QAM_182sym_55tok_DualPath", "Matched-Sym 16-QAM Dual-Path (182 syms)", PALETTE["green"], "--"),
        ("ProtocolI_MatchedBit_16QAM_273sym_EqualFrameEnergy", "Matched-Bit 16-QAM Equal Energy (273 syms)", PALETTE["teal"], "-."),
        ("Native_64QAM_182sym_Hard_VAR", "Native 64-QAM Hard (182 syms)", PALETTE["red"], "--"),
    ]:
        ax_c.plot(snrs_c, [e3b[f"SNR_{s}dB"]["methods"][mk]["dino"] for s in snrs_c], linestyle=ls, marker="o", color=col, lw=2.0, label=lbl)
    ax_c.set_xlabel("Rayleigh Fading SNR (dB)")
    ax_c.set_ylabel("Ext100 DINOv2 $\\uparrow$")
    ax_c.legend(loc="upper left", fontsize=7.6)
    ax_c.set_title("(c) 16-QAM vs 64-QAM Link-Adaptation & Energy Accounting")

    ax_b = fig.add_subplot(gs[1, 1])
    snr_b_key = "SNR_20dB" if "SNR_20dB" in e3b else "SNR_14dB"
    m_b = e3b[snr_b_key]["methods"]
    for mk, lbl, col in [
        ("Native_64QAM_182sym_Hard_VAR", "Native Hard", PALETTE["red"]),
        ("Const2D_2x2_SoftKV_SoftDec", "2x2: Soft-KV + Soft-Dec", PALETTE["violet"]),
        ("Const2D_2x2_DiscreteKV_DiscreteDec", "2x2: Discrete-KV + Discrete-Dec", PALETTE["teal"]),
        ("Proposed_Const2D_2x2_DiscreteKV_SoftDec", "Proposed Dual-Path", PALETTE["blue_main"]),
    ]:
        ax_b.scatter([m_b[mk]["psnr"]], [m_b[mk]["dino"]], s=110, color=col, label=lbl)
    ax_b.set_xlabel("Ext100 PSNR (dB) $\\uparrow$")
    ax_b.set_ylabel("Ext100 DINOv2 $\\uparrow$")
    ax_b.legend(loc="lower right", fontsize=7.8)
    ax_b.set_title(f"(d) 2x2 (KV x Decoder) Factorial Ablation ({snr_b_key.replace('SNR_', '')})")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output_dir / "fig_quantitative_4panel.pdf", bbox_inches="tight")
    fig.savefig(args.output_dir / "fig_quantitative_4panel.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
