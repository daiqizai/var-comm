"""Publication-Grade IEEE 7.14-in Double-Column `figures4papers` Suite for Route B (Swin-NQ-Flow)
Formal Ablations & Inference Complexity (`figB5`, `figB6`, `figB7`).

Polished after visual inspection for zero text/tick/legend collisions:
  - `figB5_hard_vs_soft_posterior.png`: Soft Bayesian Posterior vs. Hard ML Demapping (Dedicated 2.2k-step Retrained & Zero-Retrain)
  - `figB6_flow_nfe_rdp_and_latency.png`: Latent Flow NFE RDP Trajectory (`-2 dB` & `QPSK 10 dB` + `10 dB`), Semantic Saturation & Stage/Method Latency
  - `figB7_uncertainty_and_component_ablation.png`: Complementary `v_noise` vs. `1/(3L^2)` Roles, Retrained Component Gains & `r = 0.977` Exact Bayes Posterior Calibration
"""
from __future__ import annotations

import json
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
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
import numpy as np

from plot_style_ieee import (
    IEEE_DBL_W,
    PALETTE,
    apply_publication_style,
    save_pub_figure,
    style_grid,
)


def render_figB5(ab: dict[str, Any]) -> None:
    """Fig B5: Hard ML Demapping vs. Unified Shared-Cube Bayesian Soft Posterior Bridge."""
    fig = plt.figure(figsize=(IEEE_DBL_W, 3.05))
    outer = GridSpec(2, 1, figure=fig, height_ratios=[0.16, 1.0], hspace=0.38)

    ax_leg = fig.add_subplot(outer[0])
    ax_leg.axis("off")
    leg_items = [
        Line2D([0], [0], color=PALETTE["blue_main"], marker="o", linestyle="-", linewidth=1.9, markersize=4.4, label="Ours: Soft Bayesian Posterior (Full)"),
        Line2D([0], [0], color=PALETTE["red_strong"], marker="s", linestyle="--", linewidth=1.5, markersize=4.1, label="Hard ML Demapping (Dedicated Retrained, 2.2k steps)"),
        Line2D([0], [0], color=PALETTE["gold"], marker="^", linestyle=":", linewidth=1.45, markersize=4.1, label="Hard ML Demapping (Zero-Retrain Slicer)"),
    ]
    ax_leg.legend(handles=leg_items, loc="center", ncol=3, columnspacing=0.9, handlelength=2.0, fontsize=7.0)

    gs = outer[1].subgridspec(1, 3, wspace=0.36)
    b4_kd = ab["exp_b4_hard_vs_soft"]["kodak24"]
    b4_im = ab["exp_b4_hard_vs_soft"]["imagenet_ext200"]
    snrs = [-2, 1, 4, 7, 10, 13, 18]

    # (a) 256-QAM Kodak24 PSNR vs SNR
    ax1 = fig.add_subplot(gs[0, 0])
    for tag, col, mk, ls, lw in [
        ("Soft_Posterior_Full_256QAM", PALETTE["blue_main"], "o", "-", 1.9),
        ("Hard_ML_Retrained_256QAM", PALETTE["red_strong"], "s", "--", 1.5),
        ("Hard_ML_ZeroRetrain_256QAM", PALETTE["gold"], "^", ":", 1.45),
    ]:
        ys = [b4_kd[tag][str(s)]["psnr"] for s in snrs]
        ax1.plot(snrs, ys, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=4.0)
    style_grid(ax1, "both")
    ax1.set_xticks([-2, 4, 10, 18])
    ax1.set_xlabel("AWGN Channel SNR (dB)")
    ax1.set_ylabel("Kodak24 PSNR (dB ↑)")
    ax1.set_title("(a) 256-QAM Soft vs. Hard", fontsize=7.9)

    # (b) Soft Gain over Hard-Retrained across All 4 Orders {QPSK, 16-QAM, 64-QAM, 256-QAM}
    ax2 = fig.add_subplot(gs[0, 1])
    orders = [("QPSK", "QPSK"), ("16QAM", "16Q"), ("64QAM", "64Q"), ("256QAM", "256Q")]
    x_pos = np.arange(len(orders))
    bw = 0.25
    for idx_s, (s_str, s_lbl, col, hatch) in enumerate([
        ("-2", "-2 dB", PALETTE["blue_main"], ""),
        ("4", "4 dB", PALETTE["teal"], "//"),
        ("10", "10 dB", PALETTE["green_2"], ".."),
    ]):
        off = (idx_s - 1.0) * bw
        gains = [
            b4_kd[f"Soft_Posterior_Full_{ok}"][s_str]["psnr"] - b4_kd[f"Hard_ML_Retrained_{ok}"][s_str]["psnr"]
            for ok, _ in orders
        ]
        ax2.bar(x_pos + off, gains, width=bw * 0.90, color=col, edgecolor=PALETTE["black"], linewidth=0.45, hatch=hatch, label=s_lbl, zorder=3)
    ax2.axhline(0.0, color=PALETTE["gray"], linewidth=0.7)
    ax2.set_ylim(0.0, 1.12)
    style_grid(ax2, "y")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([ol for _, ol in orders])
    ax2.set_xlabel("Modulation Order")
    ax2.set_ylabel("Soft − Hard Retr. ΔPSNR (dB ↑)")
    ax2.set_title("(b) Order-Wise Soft Gain", fontsize=7.9)
    ax2.legend(loc="upper right", fontsize=6.4)

    # (c) ImageNet-Ext200 Downstream Top-1 Accuracy (%) under 256-QAM
    ax3 = fig.add_subplot(gs[0, 2])
    im_snrs = [-2, 1, 4, 7, 10, 18]
    for tag, col, mk, ls, lw in [
        ("Soft_Posterior_Full_256QAM", PALETTE["blue_main"], "o", "-", 1.9),
        ("Hard_ML_Retrained_256QAM", PALETTE["red_strong"], "s", "--", 1.5),
        ("Hard_ML_ZeroRetrain_256QAM", PALETTE["gold"], "^", ":", 1.45),
    ]:
        ys = [b4_im[tag][str(s)]["top1"] for s in im_snrs]
        ax3.plot(im_snrs, ys, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=4.0)
    style_grid(ax3, "both")
    ax3.set_xticks([-2, 4, 10, 18])
    ax3.set_xlabel("AWGN Channel SNR (dB)")
    ax3.set_ylabel("ImageNet Top-1 Acc. (% ↑)")
    ax3.set_title("(c) Semantic Top-1 (256-QAM)", fontsize=7.9)

    save_pub_figure(fig, "figB5_hard_vs_soft_posterior")


def render_figB6(ab: dict[str, Any]) -> None:
    """Fig B6: Flow Step NFE RDP Trajectory, Low-SNR/Coarse-Order Step Curve & Inference Latency."""
    fig = plt.figure(figsize=(IEEE_DBL_W, 3.00))
    gs = GridSpec(1, 5, figure=fig, width_ratios=[1.02, 0.34, 0.92, 0.56, 1.06], wspace=0.0)

    b5_kd = ab["exp_b5_flow_nfe_rdp"]["kodak24"]
    b5_im = ab["exp_b5_flow_nfe_rdp"]["imagenet_ext200"]
    b7 = ab["exp_b7_latency_and_overhead"]

    # (a) Low-SNR (-2 dB) Distortion-Perception (RDP) Pareto Trajectory (where Flow moves BOTH PSNR ↑ and LPIPS ↓!)
    ax1 = fig.add_subplot(gs[0, 0])
    nfe_keys = [("Flow_NFE0", "NFE=0"), ("Flow_NFE1", "NFE=1"), ("Flow_NFE2_Default", "NFE=2*"), ("Flow_NFE4", "NFE=4")]
    xs_m2 = [b5_kd[k]["-2"]["psnr"] for k, _ in nfe_keys]
    ys_m2 = [b5_kd[k]["-2"]["lpips"] for k, _ in nfe_keys]
    ax1.plot(xs_m2, ys_m2, color=PALETTE["blue_main"], marker="o", linestyle="-", linewidth=1.8, markersize=4.5, label="Ours Flow (NFE 0→4)", zorder=4)
    ax1.scatter([xs_m2[2]], [ys_m2[2]], s=58, facecolors="none", edgecolors=PALETTE["red_strong"], linewidths=1.4, zorder=6)

    offsets_m2 = {"NFE=0": (5, 4), "NFE=1": (-28, -8), "NFE=2*": (-10, -12), "NFE=4": (4, 6)}
    for (px, py), (_, nlbl) in zip(zip(xs_m2, ys_m2), nfe_keys):
        ax1.annotate(nlbl, (px, py), textcoords="offset points", xytext=offsets_m2[nlbl],
                     fontsize=6.1, fontweight="bold" if "*" in nlbl else "normal",
                     color=PALETTE["blue_main"] if "*" in nlbl else PALETTE["black"])

    p_mse, l_mse = b5_kd["NoFlow_MSE_Retrained"]["-2"]["psnr"], b5_kd["NoFlow_MSE_Retrained"]["-2"]["lpips"]
    p_prc, l_prc = b5_kd["NoFlow_Perceptual_Retrained"]["-2"]["psnr"], b5_kd["NoFlow_Perceptual_Retrained"]["-2"]["lpips"]
    ax1.scatter([p_mse], [l_mse], marker="D", s=32, color=PALETTE["teal"], edgecolor=PALETTE["black"], linewidth=0.5, zorder=5, label="w/o Flow (MSE Retr.)")
    ax1.scatter([p_prc], [l_prc], marker="s", s=32, color=PALETTE["red_strong"], edgecolor=PALETTE["black"], linewidth=0.5, zorder=5, label="w/o Flow (MSE+LP Retr.)")

    ax1.set_xlim(21.65, 23.75)
    ax1.set_ylim(0.230, 0.495)
    style_grid(ax1, "both")
    ax1.set_xlabel("Kodak24 PSNR @ −2 dB (dB ↑)")
    ax1.set_ylabel("Kodak24 LPIPS (↓ better)")
    ax1.set_title("(a) RDP Trajectory (−2 dB)", fontsize=7.9)
    ax1.legend(loc="upper left", fontsize=5.8, handlelength=1.5)

    # (b) Perceptual Sharpness (Kodak24 LPIPS ↓) vs NFE across -2 dB (256-QAM) & 10 dB (QPSK Coarse De-Staircasing)
    ax2 = fig.add_subplot(gs[0, 2])
    nfe_all = [("Flow_NFE0", 0), ("Flow_NFE1", 1), ("Flow_NFE2_Default", 2), ("Flow_NFE4", 4), ("Flow_NFE8", 8)]
    xs_nfe = [n for _, n in nfe_all]
    lp_m2 = [b5_kd[k]["-2"]["lpips"] for k, _ in nfe_all]
    lp_q10 = [ab["exp_b5_flow_nfe_rdp"]["qpsk_10dB_kodak24"][k]["lpips"] for k, _ in nfe_all]
    lp_256_10 = [b5_kd[k]["10"]["lpips"] for k, _ in nfe_all]

    ax2.plot(xs_nfe, lp_m2, color=PALETTE["blue_main"], marker="o", linewidth=1.7, markersize=4.1, label="256Q @ −2 dB")
    ax2.plot(xs_nfe, lp_q10, color=PALETTE["teal"], marker="s", linewidth=1.65, markersize=3.9, label="QPSK @ 10 dB")
    ax2.plot(xs_nfe, lp_256_10, color=PALETTE["violet"], marker="^", linewidth=1.6, markersize=3.9, label="256Q @ 10 dB")
    ax2.axvline(2, color=PALETTE["red_strong"], linestyle="--", linewidth=1.0)
    ax2.set_ylim(0.095, 0.345)
    style_grid(ax2, "both")
    ax2.set_xticks(xs_nfe)
    ax2.set_xlabel("Flow Euler Steps (NFE)")
    ax2.set_ylabel("Kodak24 LPIPS (↓ min at 2)")
    ax2.set_title("(b) NFE=2 Optimal Endpoint", fontsize=7.9)
    ax2.legend(loc="upper right", fontsize=5.8, handlelength=1.5)

    # (c) End-to-End Inference Latency Comparison (256x256 B=1 ms/image on A800)
    ax3 = fig.add_subplot(gs[0, 4])
    lat_256 = b7["img256_b1"]
    bar_items = [
        ("Official_SwinJSCC_Analog", "Swin (Analog)", PALETTE["violet"], ".."),
        ("Ours_NoFlow_NFE0", "Ours (NFE=0)", PALETTE["green_3"], ""),
        ("SwinJSCC_16QAM", "Swin-16QAM", PALETTE["teal"], "//"),
        ("Ours_Swin_NQ_Flow_NFE2", "Ours (NFE=2*)", PALETTE["blue_main"], ""),
        ("SemQAM_Swin_2Step", "SemQAM-Swin", PALETTE["red_2"], "\\\\"),
        ("Ours_Swin_NQ_Flow_NFE4", "Ours (NFE=4)", PALETTE["blue_secondary"], ""),
        ("Latent_Iterative_50Step_Ref", "50-Step Diff.", PALETTE["red_strong"], "xx"),
        ("BPG_5GNR_LDPC", "BPG+5G LDPC", PALETTE["slate"], "//"),
    ]
    y_idx = np.arange(len(bar_items))
    vals = [lat_256[k]["per_img_ms"] for k, _, _, _ in bar_items]
    cols = [c for _, _, c, _ in bar_items]
    hatches = [h for _, _, _, h in bar_items]
    bars = ax3.barh(y_idx, vals, height=0.66, color=cols, edgecolor=PALETTE["black"], linewidth=0.45, zorder=3)
    for b_patch, h_pat in zip(bars, hatches):
        b_patch.set_hatch(h_pat)
    ax3.set_xscale("log")
    style_grid(ax3, "x")
    ax3.set_yticks(y_idx)
    ax3.set_yticklabels([lbl for _, lbl, _, _ in bar_items], fontsize=6.3)
    ax3.invert_yaxis()
    max_v = max(vals)
    ax3.set_xlim(18.0, max_v * 3.6)
    for yi, v in enumerate(vals):
        ax3.text(v * 1.10, yi, f"{v:.1f}ms", va="center", ha="left", fontsize=5.9, color=PALETTE["black"])
    ax3.set_xlabel("Latency @ 256×256 (ms, log ↓)")
    ax3.set_title("(c) Inference Latency (A800)", fontsize=7.9)

    save_pub_figure(fig, "figB6_flow_nfe_rdp_and_latency")


def render_figB7(ab: dict[str, Any]) -> None:
    """Fig B7: Complementary Uncertainty Roles (v_noise vs 1/3L^2), Retrained Ablations & r=0.977 Bayes Calibration."""
    fig = plt.figure(figsize=(IEEE_DBL_W, 2.95))
    gs = GridSpec(1, 3, figure=fig, wspace=0.39)

    b6 = ab["exp_b6_uncertainty_and_ste"]

    # (a) Complementary Diagnostic Roles of v_noise (-2 dB 256-QAM & 4 dB Fading) vs 1/(3L^2) (18 dB QPSK) & Zeroed sigma
    ax1 = fig.add_subplot(gs[0, 0])
    regimes = [
        ("256Q\n−2 dB",
         b6["awgn_kodak24"]["Full_Ours"]["-2"]["psnr"] - b6["awgn_kodak24"]["wo_NoiseVar_Term"]["-2"]["psnr"],
         b6["awgn_kodak24"]["Full_Ours"]["-2"]["psnr"] - b6["awgn_kodak24"]["wo_QuantVar_Term"]["-2"]["psnr"]),
        ("Fading\n4 dB",
         b6["fading16_bitload_kodak24"]["Full_Ours"]["4"]["psnr"] - b6["fading16_bitload_kodak24"]["wo_NoiseVar_Term"]["4"]["psnr"],
         max(0.0, b6["fading16_bitload_kodak24"]["Full_Ours"]["4"]["psnr"] - b6["fading16_bitload_kodak24"]["wo_QuantVar_Term"]["4"]["psnr"])),
        ("QPSK\n18 dB",
         max(0.0, b6["qpsk_18dB_quant_var_check"]["Full_Ours"]["psnr"] - b6["qpsk_18dB_quant_var_check"]["wo_NoiseVar_Term"]["psnr"]),
         b6["qpsk_18dB_quant_var_check"]["Full_Ours"]["psnr"] - b6["qpsk_18dB_quant_var_check"]["wo_QuantVar_Term"]["psnr"]),
    ]
    xp = np.arange(len(regimes))
    bw = 0.34
    g_noise = [r[1] for r in regimes]
    g_quant = [r[2] for r in regimes]
    ax1.bar(xp - bw / 2, g_noise, width=bw * 0.92, color=PALETTE["blue_main"], edgecolor=PALETTE["black"], linewidth=0.45, label="Drop w/o Noise Var v_noise", zorder=3)
    ax1.bar(xp + bw / 2, g_quant, width=bw * 0.92, color=PALETTE["gold"], edgecolor=PALETTE["black"], linewidth=0.45, hatch="//", label="Drop w/o Bin Var 1/(3L²)", zorder=3)
    ax1.set_ylim(0.0, 3.22)
    for xi, (gn, gq) in enumerate(zip(g_noise, g_quant)):
        if gn > 0.05:
            ax1.text(xi - bw / 2, gn + 0.05, f"+{gn:.2f}", ha="center", va="bottom", fontsize=5.9)
        if gq > 0.05:
            ax1.text(xi + bw / 2, gq + 0.05, f"+{gq:.2f}", ha="center", va="bottom", fontsize=5.9)
    style_grid(ax1, "y")
    ax1.set_xticks(xp)
    ax1.set_xticklabels([r[0] for r in regimes], fontsize=6.8)
    ax1.set_ylabel("Kodak24 PSNR Drop if Removed (dB)")
    ax1.set_title("(a) v_noise vs. 1/(3L²) Roles", fontsize=7.9)
    ax1.legend(loc="upper right", fontsize=5.8)

    # (b) Dedicated 2.2k-Step Retrained Ablation Comparison across AWGN (-2 & 18 dB): Full vs w/o Uncertainty vs w/o STE Floor
    ax2 = fig.add_subplot(gs[0, 1])
    snrs_ab = ["-2", "4", "10", "18"]
    xs_s = [-2, 4, 10, 18]
    g_nounc = [(b6["awgn_kodak24"]["Full_Ours"][s]["psnr"] - b6["awgn_kodak24"]["wo_Uncertainty_Retrained"][s]["psnr"]) for s in snrs_ab]
    g_noste = [(b6["awgn_kodak24"]["Full_Ours"][s]["psnr"] - b6["awgn_kodak24"]["wo_STE_Floor_Retrained"][s]["psnr"]) for s in snrs_ab]
    ax2.plot(xs_s, g_noste, color=PALETTE["violet"], marker="s", linestyle="--", linewidth=1.65, markersize=4.1, label="Full − w/o STE Floor (Retr.)")
    ax2.plot(xs_s, g_nounc, color=PALETTE["red_strong"], marker="o", linestyle="-", linewidth=1.75, markersize=4.1, label="Full − w/o Uncertainty (Retr.)")
    ax2.axhline(0.0, color=PALETTE["gray"], linestyle=":", linewidth=0.8)
    ax2.set_ylim(-0.02, 0.28)
    style_grid(ax2, "both")
    ax2.set_xticks(xs_s)
    ax2.set_xlabel("AWGN Channel SNR (dB)")
    ax2.set_ylabel("Kodak24 ΔPSNR over Retrained (dB ↑)")
    ax2.set_title("(b) Retrained Component Gains", fontsize=7.9)
    ax2.legend(loc="upper right", fontsize=5.8)

    # (c) Subband Posterior RMSE Calibration Curve (r = 0.977 Exact Bayes Diagonal Match!)
    ax3 = fig.add_subplot(gs[0, 2])
    cal = b6["uncertainty_calibration"]
    px = np.array(cal["quantile_pred_sigma"])
    py = np.array(cal["quantile_true_cube_rmse"])
    lo_c, hi_c = float(min(px.min(), py.min())) * 0.90, float(max(px.max(), py.max())) * 1.07
    ax3.plot([lo_c, hi_c], [lo_c, hi_c], color=PALETTE["red_strong"], linestyle="--", linewidth=1.25, zorder=3, label="Ideal Bayes y = x")
    ax3.plot(px, py, color=PALETTE["blue_main"], marker="o", linewidth=1.85, markersize=4.3, zorder=4,
             label=f"Empirical (r = {cal['pearson_r_subband_cube']:.3f})")
    ax3.set_xlim(lo_c, hi_c)
    ax3.set_ylim(lo_c, hi_c)
    style_grid(ax3, "both")
    ax3.set_xlabel("Predicted Posterior RMSE σ_tot")
    ax3.set_ylabel("True Empirical RMSE |μ_c − c|")
    ax3.set_title("(c) Posterior Calibration (8 dB)", fontsize=7.9)
    ax3.legend(loc="upper left", fontsize=6.0)

    save_pub_figure(fig, "figB7_uncertainty_and_component_ablation")


def main() -> None:
    apply_publication_style()
    ab_path = fc.REPO_ROOT / "results/routeB_swin_nq_uclr_20261221/results_trackB_ablations.json"
    assert ab_path.exists(), f"Missing ablation JSON: {ab_path}"
    ab = json.loads(ab_path.read_text())
    render_figB5(ab)
    render_figB6(ab)
    render_figB7(ab)
    print("[figures4papers] Polished Route B Ablation & Latency figures exported!", flush=True)


if __name__ == "__main__":
    main()
