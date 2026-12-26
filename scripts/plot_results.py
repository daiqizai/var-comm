#!/usr/bin/env python3
"""Render Publication Multi-Panel Figures from `results/benchmark_3datasets_3seeds.json`."""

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
    "blue_sec": "#3775BA",
    "green": "#54A24B",
    "red": "#B64342",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "orange": "#E4872C",
    "gray": "#7F7F7F",
}


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 10.5,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.linewidth": 1.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "legend.fontsize": 8.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def render_quantitative_panels(data: dict, out_dir: Path) -> None:
    setup_style()
    fig = plt.figure(figsize=(14.8, 8.6))
    gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.25)

    ax_a = fig.add_subplot(gs[0, 0])
    e1a = data["exp1a_kurtosis_and_false_alarm_law"]["Ext100"]
    Ls = [1, 4, 16, 64, 256, 1024]
    x_idx = np.arange(len(Ls))
    k_emp = [e1a["cp_ofdm_by_L"][f"L_{L}"]["kurtosis_permuted_hadamard"] for L in Ls]
    k_loc = [e1a["cp_ofdm_by_L"][f"L_{L}"]["kurtosis_local_noperm_hadamard"] for L in Ls]
    k_iid = [e1a["cp_ofdm_by_L"][f"L_{L}"]["iid_reference_kurtosis"] for L in Ls]
    psnr_sc = [e1a["single_carrier_by_L"][f"L_{L}"]["single_carrier_clean_psnr"] for L in Ls]

    ax_a.plot(x_idx, k_emp, "-o", color=PALETTE["blue_main"], lw=2.3, ms=6, label="Permuted Hadamard Kurtosis $\\kappa_L$")
    ax_a.plot(x_idx, k_loc, "--s", color=PALETTE["violet"], lw=1.7, ms=5, label="Local No-Perm Kurtosis")
    ax_a.plot(x_idx, k_iid, ":^", color=PALETTE["gray"], lw=1.6, ms=5, label="Exact i.i.d. Law $3 + (\\kappa_1 - 3)/L$")
    ax_a.axhline(3.0, color="#BBBBBB", lw=1.0, ls="--")
    ax_a.set_xticks(x_idx)
    ax_a.set_xticklabels([str(L) for L in Ls])
    ax_a.set_xlabel("Orthonormal Hadamard Block Size $L$")
    ax_a.set_ylabel("Latent Kurtosis $\\kappa_L$", color=PALETTE["blue_main"])
    ax_a.set_ylim(2.7, max(k_emp) + 0.8)
    ax_a.grid(axis="y", alpha=0.22)

    ax_a2 = ax_a.twinx()
    ax_a2.spines["top"].set_visible(False)
    ax_a2.plot(x_idx, psnr_sc, "-D", color=PALETTE["green"], lw=2.1, ms=5.5, label="0%-Burst Clean PSNR w/ MAD")
    ax_a2.set_ylabel("0%-Burst Clean PSNR (dB)", color=PALETTE["green"])
    ax_a2.set_ylim(min(psnr_sc) - 1.2, max(psnr_sc) + 5.8)
    l1, lb1 = ax_a.get_legend_handles_labels()
    l2, lb2 = ax_a2.get_legend_handles_labels()
    ax_a.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=7.6)
    ax_a.set_title("(a) Latent Kurtosis Scaling & Clean False-Alarm Elimination")

    ax_b = fig.add_subplot(gs[0, 1])
    e1b_ext = data["exp1b_multipath_ofdm_async_burst_3datasets_3seeds"]["Ext100"]
    occs = [0, 10, 20, 30]
    for mkey, lbl, col, ls, mk in [
        ("Genie_Oracle_BurstMask_Hadamard", "Genie Oracle + Hadamard", PALETTE["gray"], "--", "^"),
        ("Proposed_Hadamard_Dispersion_MAD_Bayes", "Proposed Hadamard + MAD-Bayes", PALETTE["blue_main"], "-", "o"),
        ("Proposed_DFT_Dispersion_MAD_Bayes", "Proposed DFT + MAD-Bayes", PALETTE["teal"], "-.", "d"),
        ("TimeDomain_MAD_NoDispersion", "Pre-FFT MAD Only (No Disp.)", PALETTE["violet"], "-", "s"),
        ("TimeDomain_2p5Sigma_Clipping", "Pre-FFT 2.5$\\sigma$ Clipping", PALETTE["orange"], "--", "v"),
        ("Vanilla_OFDM_SwinJSCC", "Vanilla CP-OFDM SwinJSCC", PALETTE["red"], "-", "X"),
        ("Walsh_Hadamard_Only_arXiv2612", "Hadamard Only (arXiv:2612)", "#8C564B", ":", "P"),
    ]:
        ys = [e1b_ext[f"burst_{p}pct"]["methods"][mkey]["psnr"] for p in occs]
        ax_b.plot(occs, ys, linestyle=ls, marker=mk, color=col, lw=2.5 if "Proposed_Hadamard" in mkey else 1.7, ms=5.8, label=lbl)
    ax_b.set_xticks(occs)
    ax_b.set_xticklabels(["0%", "10%", "20%", "30%"])
    ax_b.set_xlabel("Async Time-Domain Burst Occupancy ($\\mathrm{SIR}_{\\mathrm{active}} = -18$ dB)")
    ax_b.set_ylabel("ImageNet-Ext100 PSNR (dB) $\\uparrow$")
    ax_b.set_ylim(7.5, 42.5)
    ax_b.grid(True, alpha=0.22)
    ax_b.legend(loc="upper right", fontsize=7.5, ncol=2)
    ax_b.set_title("(b) 8-Tap Multipath CP-OFDM Async Burst Resilience (3 Seeds)")

    ax_c = fig.add_subplot(gs[1, 0])
    x_c = np.arange(len(occs))
    w_c = 0.15
    for idx, (mkey, lbl, col) in enumerate([
        ("Vanilla_OFDM_SwinJSCC", "Vanilla OFDM", PALETTE["red"]),
        ("Walsh_Hadamard_Only_arXiv2612", "Hadamard Only", "#8C564B"),
        ("TimeDomain_2p5Sigma_Clipping", "2.5$\\sigma$ Clip", PALETTE["orange"]),
        ("TimeDomain_MAD_NoDispersion", "MAD No-Disp", PALETTE["violet"]),
        ("Proposed_Hadamard_Dispersion_MAD_Bayes", "Proposed", PALETTE["blue_main"]),
    ]):
        vals = [100.0 * e1b_ext[f"burst_{p}pct"]["methods"][mkey]["top1"] for p in occs]
        ax_c.bar(x_c + (idx - 2) * w_c, vals, width=w_c, color=col, alpha=0.92, label=lbl)
    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels(["0% Burst", "10% Burst", "20% Burst", "30% Burst"])
    ax_c.set_ylabel("Ext100 ImageNet Top-1 Acc (%) $\\uparrow$")
    ax_c.set_ylim(0, 108)
    ax_c.grid(axis="y", alpha=0.22)
    ax_c.legend(loc="upper left", ncol=3, fontsize=7.7)
    ax_c.set_title("(c) Downstream Semantic Task Preservation")

    ax_d = fig.add_subplot(gs[1, 1])
    sspa = data["exp1c_rapp_sspa_nonlinearity"]
    ibos = [3, 5, 7]
    x_d = np.arange(len(ibos))
    w_d = 0.19
    ax_d.bar(x_d - 1.5 * w_d, [sspa[f"IBO_{i}dB"]["burst_0pct"]["Vanilla_OFDM_SSPA_psnr"] for i in ibos], w_d, color="#E9A6A1", label="Vanilla SSPA (0%)")
    ax_d.bar(x_d - 0.5 * w_d, [sspa[f"IBO_{i}dB"]["burst_0pct"]["Proposed_Hadamard_MAD_SSPA_psnr"] for i in ibos], w_d, color=PALETTE["blue_sec"], label="Proposed SSPA (0%)")
    ax_d.bar(x_d + 0.5 * w_d, [sspa[f"IBO_{i}dB"]["burst_20pct"]["Vanilla_OFDM_SSPA_psnr"] for i in ibos], w_d, color=PALETTE["red"], label="Vanilla SSPA (20%)")
    ax_d.bar(x_d + 1.5 * w_d, [sspa[f"IBO_{i}dB"]["burst_20pct"]["Proposed_Hadamard_MAD_SSPA_psnr"] for i in ibos], w_d, color=PALETTE["blue_main"], label="Proposed SSPA (20%)")
    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels([f"IBO = {i} dB" for i in ibos])
    ax_d.set_ylabel("Kodak24 PSNR (dB) under Rapp SSPA $\\uparrow$")
    ax_d.set_ylim(12.0, 39.5)
    ax_d.grid(axis="y", alpha=0.22)
    ax_d.legend(loc="upper left", ncol=2, fontsize=7.8)
    ax_d.set_title("(d) Rapp SSPA Nonlinearity (p=2) + 20% Burst Resilience")

    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig_quantitative_4panel.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig_quantitative_4panel.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot OFDM Burst-JSCC quantitative summary.")
    parser.add_argument("--results", type=Path, default=ROOT / "results" / "benchmark_3datasets_3seeds.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "figures")
    args = parser.parse_args()
    data = json.loads(args.results.read_text(encoding="utf-8"))
    render_quantitative_panels(data, args.output_dir)


if __name__ == "__main__":
    main()
