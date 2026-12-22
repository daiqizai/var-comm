"""Publication-Grade IEEE 7.14-in Double-Column `figures4papers` Suite for Unified Route B
(`Swin-NQ + UCLR + SC-PBA`), reading 100% programmatically from Clean-V3 `results_routeB_clean_master.json`.

Generates all 8 figures (`figB1`..`figB8`) natively from Clean-V3 checkpoints & JSON (zero legacy V2 dependency):
  - `figB1_awgn_4order_curves` (Unified on `Ours: Swin-NQ + UCLR`, including Strict Iso-Order `16-QAM` & `64-QAM`)
  - `figB2_rayleigh_subband_loading` (Unified `UCLR + SC-PBA` 16-SB Fading w/ Minimal 45-bit Perm-Only `E'`/`D'` & Paired 95% CIs)
  - `figB3_constellation_audit_and_topology` (`N=300` Clean300 Frame Power & I/Q Scatters, 4-Rate Multi-CBR, Strict Iso-Order Paired 95% CIs)
  - `figB4_visual_rgb_plate` (Full-Res `768x512` `Kodak24` Dual-ROI RGB Plate from `clean_ours_res_nofm.pt` (`UCLR`))
  - `figB5_hard_vs_soft_posterior` (Factorized Soft Posterior vs Dedicated Retrained Hard-ML & Zero-Retrain Hard-ML)
  - `figB6_flow_nfe_rdp_and_latency` (Iso-Param `36.65M` `UCLR` vs `UCLR-FM` vs `33.15M` `No-Refiner` + Clean-V3 Latency w/ `50-Step Unrolled Ref.`)
  - `figB7_uncertainty_and_component_ablation` (100% Native Clean-V3 `UCLR`: `v_noise` vs `1/(3L^2)`, `EMA` vs `Uniform` Prior, & Dual Cube/320-ch Swin Calibration)
  - `figB8_scpba_equal_bit_budget` (Unified `UCLR + SC-PBA` Causal Matrix, Imperfect CSI NMSE Sweep, Fair 2D Checkerboard AWGN & `kodim23` Spatial Maps)
"""
from __future__ import annotations

import json
import math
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

import numpy as np
import torch

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from swin_nq_routeB import formal_common as fc
import run_routeB_clean_overhaul as co
from plot_style_ieee import (
    IEEE_DBL_W,
    PALETTE,
    _draw_visual_plate,
    apply_publication_style,
    save_pub_figure,
    style_grid,
)


def render_clean_figB1(m: dict[str, Any]) -> None:
    fig = plt.figure(figsize=(IEEE_DBL_W, 5.45))
    gs = GridSpec(3, 2, figure=fig, height_ratios=[0.21, 1.0, 1.02], hspace=0.45, wspace=0.31)

    ax_leg = fig.add_subplot(gs[0, :])
    ax_leg.axis("off")

    series_b = [
        ("Ours_UCLR_256QAM", "Ours: Swin-NQ + UCLR (256-QAM Mode)", PALETTE["blue_main"], "o", "-", 1.95),
        ("Ours_UCLR_PHY_OrderCapped", "Ours: UCLR (3GPP PHY/MAC Order-Capped)", PALETTE["blue_secondary"], "p", "--", 1.45),
        ("Ours_UCLR_Fixed_16QAM", "Ours: UCLR (Iso-Order 16-QAM, 4 b/s)", PALETTE["green_2"], "h", "-.", 1.50),
        ("Swin_VQ_16QAM_Flow", "Swin-VQ-16QAM-Flow (2D VQ + Flow, 4 b/s)", PALETTE["red_strong"], "s", "-", 1.50),
        ("SwinJSCC_64QAM", "SwinJSCC-64QAM (6 b/s MSE Ref.)", PALETTE["gold"], "<", "-.", 1.40),
        ("SwinJSCC_16QAM", "SwinJSCC-16QAM (4 b/s MSE Ref.)", PALETTE["teal"], "^", "--", 1.35),
        ("BPG_5GNR_LDPC", "BPG 0.9.8 + 5G NR LDPC (AMC)", PALETTE["slate"], "v", ":", 1.35),
        ("Official_SwinJSCC_Analog", "Official SwinJSCC (Analog Upper Ref.)", PALETTE["violet"], "D", "--", 1.20),
    ]
    handles = [
        Line2D([0], [0], color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=4.2, label=lbl)
        for _, lbl, col, mk, ls, lw in series_b
    ]
    ax_leg.legend(handles=handles, loc="center", ncol=3, columnspacing=0.80, handlelength=1.95, handletextpad=0.35, fontsize=6.35)

    snrs = [-2, 1, 4, 7, 10, 13, 18]
    kd = m["exp1_awgn_main"]["kodak24"]
    im = m["exp1_awgn_main"]["imagenet_clean300"]

    ax1 = fig.add_subplot(gs[1, 0])
    for key, _, col, mk, ls, lw in series_b:
        ys = [kd[key][str(s)]["psnr"] for s in snrs]
        ax1.plot(snrs, ys, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=3.8, zorder=5 if "Ours" in key else 3)
    style_grid(ax1, "both")
    ax1.set_xticks(snrs)
    ax1.set_xlabel("AWGN SNR (dB, CBR = 1/48)", labelpad=2.0)
    ax1.set_ylabel("Kodak24 PSNR (dB ↑)")
    ax1.set_title("(a) Full-Res Kodak24 PSNR (↑)", fontsize=8.0, pad=4.0)

    ax2 = fig.add_subplot(gs[1, 1])
    for key, _, col, mk, ls, lw in series_b:
        ys = [kd[key][str(s)]["dists"] for s in snrs]
        ax2.plot(snrs, ys, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=3.8, zorder=5 if "Ours" in key else 3)
    style_grid(ax2, "both")
    ax2.set_xticks(snrs)
    ax2.set_xlabel("AWGN SNR (dB, CBR = 1/48)", labelpad=2.0)
    ax2.set_ylabel("Kodak24 Perceptual DISTS (↓)")
    ax2.set_title("(b) Full-Res Kodak24 DISTS (↓)", fontsize=8.0, pad=4.0)

    ax3 = fig.add_subplot(gs[2, 0])
    for key, _, col, mk, ls, lw in series_b:
        ys = [im[key][str(s)]["top1"] for s in snrs]
        ax3.plot(snrs, ys, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=3.8, zorder=5 if "Ours" in key else 3)
    style_grid(ax3, "both")
    ax3.set_xticks(snrs)
    ax3.set_xlabel("AWGN SNR (dB, CBR = 1/48)", labelpad=2.0)
    ax3.set_ylabel("ImageNet-Clean300 Top-1 (% ↑)")
    ax3.set_title("(c) Disjoint ImageNet-Clean300 Top-1 (% ↑)", fontsize=8.0, pad=4.0)

    ax4 = fig.add_subplot(gs[2, 1])
    mode_cfgs = [
        ("Ours_UCLR_256QAM", "Ours UCLR: 256-QAM (8 b/sym)", PALETTE["blue_main"], "o", "-", 1.85),
        ("Ours_UCLR_Fixed_64QAM", "Ours UCLR: 64-QAM (6 b/sym)", PALETTE["blue_secondary"], "s", "--", 1.45),
        ("Ours_UCLR_Fixed_16QAM", "Ours UCLR: 16-QAM (4 b/sym)", PALETTE["teal"], "^", "-.", 1.40),
        ("Ours_UCLR_Fixed_QPSK", "Ours UCLR: QPSK (2 b/sym)", PALETTE["gold"], "D", ":", 1.35),
        ("Swin_VQ_16QAM_Flow", "Swin-VQ-16QAM-Flow (4 b/sym)", PALETTE["red_strong"], "x", "--", 1.30),
    ]
    for mkey, mlbl, mcol, mmk, mls, mlw in mode_cfgs:
        ys = [kd[mkey][str(s)]["psnr"] for s in snrs]
        ax4.plot(snrs, ys, color=mcol, marker=mmk, linestyle=mls, linewidth=mlw, markersize=3.8, label=mlbl)
    style_grid(ax4, "both")
    ax4.set_xticks(snrs)
    ax4.set_xlabel("AWGN SNR (dB, CBR = 1/48)", labelpad=2.0)
    ax4.set_ylabel("Kodak24 PSNR (dB ↑)")
    ax4.set_title("(d) Single-Checkpoint 4-Order UCLR Modes", fontsize=8.0, pad=4.0)
    ax4.legend(loc="lower right", fontsize=5.8, handlelength=1.8)

    save_pub_figure(fig, "figB1_awgn_4order_curves")


def render_clean_figB2(m: dict[str, Any]) -> None:
    """Unified UCLR + SC-PBA 16-Subband OFDM Fading Equal-4.0-Bit Benchmark (with 45-bit Perm-Only Controls!)."""
    fig = plt.figure(figsize=(IEEE_DBL_W, 3.30))
    outer = GridSpec(2, 1, figure=fig, height_ratios=[0.20, 1.0], hspace=0.33)

    fsnrs = [4, 8, 12, 16]
    u4 = m["exp4_uclr_scpba_causal_matrix"]
    fk = u4["fading16_4bits_kodak24"]
    fi = u4["fading16_4bits_imagenet"]

    f_series = [
        ("G_Joint_SCPBA_Full_NoisyCtrl", "G: Ours UCLR + SC-PBA (Mixed + Route, 3.94b)", PALETTE["blue_main"], "o", "-", 1.90),
        ("Ep_Fixed16_HFVarPermOnly_NoisyCtrl", "E': Fix16 + Zero-Param 45b PermRoute (3.96b)", PALETTE["green_2"], "h", "--", 1.50),
        ("Dp_Fixed16_LearnedPermOnly_NoisyCtrl", "D': Fix16 + Learned 45b PermRoute (3.96b)", PALETTE["blue_secondary"], "p", "-.", 1.40),
        ("B_ChannelOnly_NoisyCtrl", "B: Channel-Only AMC (Noisy RM(1,4), 3.97b)", PALETTE["teal"], "^", "-.", 1.40),
        ("A_Uniform_Fixed_16QAM", "A: Uniform Fixed 16-QAM (Zero Ctrl, 4.00b)", PALETTE["violet"], "v", ":", 1.35),
        ("Swin_VQ_16QAM_Flow", "Swin-VQ-16QAM-Flow (4.00b)", PALETTE["red_strong"], "s", "-", 1.45),
    ]

    ax_leg = fig.add_subplot(outer[0])
    ax_leg.axis("off")
    leg_h = [Line2D([0], [0], color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=4.0, label=lbl) for _, lbl, col, mk, ls, lw in f_series]
    ax_leg.legend(handles=leg_h, loc="center", ncol=3, columnspacing=0.75, handlelength=1.85, fontsize=6.2)

    gs = outer[1].subgridspec(1, 5, width_ratios=[0.90, 0.50, 0.90, 0.68, 1.02], wspace=0.0)

    ax1 = fig.add_subplot(gs[0, 0])
    for key, _, col, mk, ls, lw in f_series:
        ys = [fk[key][str(s)]["lpips"] for s in fsnrs]
        ax1.plot(fsnrs, ys, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=3.8)
    style_grid(ax1, "both")
    ax1.set_xticks(fsnrs)
    ax1.set_xlabel("16-SB OFDM Fading SNR (dB)")
    ax1.set_ylabel("Kodak24 LPIPS (↓)")
    ax1.set_title("(a) Equal-4b Fading LPIPS (↓)", fontsize=7.8)

    ax2 = fig.add_subplot(gs[0, 2])
    for key, _, col, mk, ls, lw in f_series:
        ys = [fi[key][str(s)]["top1"] for s in fsnrs]
        ax2.plot(fsnrs, ys, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=3.8)
    style_grid(ax2, "both")
    ax2.set_xticks(fsnrs)
    ax2.set_xlabel("16-SB OFDM Fading SNR (dB)")
    ax2.set_ylabel("ImageNet-Clean300 Top-1 (% ↑)")
    ax2.set_title("(b) Equal-4b Fading Top-1 (% ↑)", fontsize=7.8)

    ax3 = fig.add_subplot(gs[0, 4])
    ci_f = u4["paired_ci95_kodak24"]
    comps = [
        ("G_Full_minus_A_Uniform16", "G vs Unif. 16Q (A)"),
        ("G_Full_minus_B_ChannelOnly", "G vs Chan-Only (B)"),
        ("Ep_HFVarPermOnly_minus_A_Uniform16", "E' (0-Param) vs A"),
        ("G_Full_minus_Ep_HFVarPermOnly", "G vs Perm45 (E')"),
    ]
    y_pos = np.arange(len(comps))[::-1]
    ax3.axvline(0.0, color=PALETTE["gray"], linestyle="--", linewidth=0.8)
    for off, sk, slbl, col, mk in [(+0.13, "8", "8 dB", PALETTE["blue_main"], "o"), (-0.13, "12", "12 dB", PALETTE["teal"], "s")]:
        ms = [ci_f[sk][ck]["psnr"]["mean"] for ck, _ in comps]
        lo = [ci_f[sk][ck]["psnr"]["ci95_low"] for ck, _ in comps]
        hi = [ci_f[sk][ck]["psnr"]["ci95_high"] for ck, _ in comps]
        ax3.errorbar(
            ms, y_pos + off,
            xerr=[np.maximum(0.0, np.array(ms) - np.array(lo)), np.maximum(0.0, np.array(hi) - np.array(ms))],
            fmt=mk, color=col, ecolor=col, elinewidth=1.3, capsize=2.6, markersize=3.9, label=slbl, zorder=4,
        )
    ax3.set_ylim(-0.55, 3.85)
    style_grid(ax3, "x")
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels([cl for _, cl in comps], fontsize=6.0)
    ax3.set_xlabel("Paired ΔPSNR (dB, 95% CI ↑)")
    ax3.set_title("(c) Routing & SC-PBA 95% CI", fontsize=7.8)
    ax3.legend(loc="lower right", fontsize=5.8)

    save_pub_figure(fig, "figB2_rayleigh_subband_loading")


@torch.no_grad()
def _sample_clean_scatters(device: torch.device) -> dict[int, dict[str, np.ndarray]]:
    mdl = co.SwinNQFlowClean(refiner_mode="res_nofm", demap_mode="soft", enable_scpba=False, device=device)
    mdl.load_state_dict(torch.load(co.CLEAN_CKPT / "clean_ours_res_nofm.pt", map_location=device, weights_only=True), strict=True)
    mdl.eval()
    _, _, k_t = fc.load_kodak24_fullres()
    xt = k_t[22].to(device)
    out: dict[int, dict[str, np.ndarray]] = {}
    for idx, ord_m in enumerate((2, 4, 6, 8)):
        g = torch.Generator(device=device).manual_seed(20261200 + idx)
        snr_vis = 8.0 if ord_m == 2 else (13.0 if ord_m == 4 else (17.0 if ord_m == 6 else 22.0))
        _, aud = mdl.forward_codec(xt, snr_vis, rate_k=32, mode_m=ord_m, flow_steps=0, return_audit=True, generator=g)
        tx = aud["s_tx"].reshape(-1, 2).float().cpu().numpy()[:600]
        rx = aud["y_rx"].reshape(-1, 2).float().cpu().numpy()[:600]
        out[ord_m] = {"tx": tx, "rx": rx}
    del mdl
    torch.cuda.empty_cache()
    return out


def render_clean_figB3(m: dict[str, Any], scatters: dict[int, dict[str, np.ndarray]]) -> None:
    fig = plt.figure(figsize=(IEEE_DBL_W, 4.65))
    outer = GridSpec(2, 1, figure=fig, height_ratios=[1.0, 1.12], hspace=0.47)
    gs_top = outer[0].subgridspec(1, 4, wspace=0.30)
    gs_bot = outer[1].subgridspec(1, 2, wspace=0.36)

    pa = m["power_and_constellation_audit"]
    orders = [
        (2, "Ours_UCLR_QPSK", "QPSK (2 b/sym)"),
        (4, "Ours_UCLR_16QAM", "16-QAM (4 b/sym)"),
        (6, "Ours_UCLR_64QAM", "64-QAM (6 b/sym)"),
        (8, "Ours_UCLR_256QAM", "256-QAM (8 b/sym)"),
    ]
    for idx, (om, pkey, otitle) in enumerate(orders):
        ax = fig.add_subplot(gs_top[0, idx])
        tx = scatters[om]["tx"]
        rx = scatters[om]["rx"]
        ax.scatter(rx[:, 0], rx[:, 1], s=4.5, color=PALETTE["neutral"], alpha=0.55, linewidths=0, zorder=2)
        ax.scatter(tx[:, 0], tx[:, 1], s=11 if idx < 2 else (7 if idx == 2 else 4.5), color=PALETTE["blue_main"], zorder=4)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(-1.48, 1.48)
        ax.set_ylim(-1.48, 1.48)
        ax.set_xticks([-1.0, 0.0, 1.0])
        ax.set_yticks([-1.0, 0.0, 1.0])
        ax.set_xlabel("I")
        if idx == 0:
            ax.set_ylabel("Q")
        ep_m = pa[pkey]["mean_pwr"]
        d_g = pa[pkey]["max_3gpp_grid_dist"]
        ax.set_title(f"({chr(97+idx)}) {otitle}\nE={ep_m:.3f}, d={d_g:.1f}", fontsize=7.2)
        style_grid(ax, "both")

    ax_cbr = fig.add_subplot(gs_bot[0, 0])
    cbr_defs = [
        ("k16_cbr1_96", 1.0 / 96.0, "1/96"),
        ("k32_cbr1_48", 1.0 / 48.0, "1/48"),
        ("k64_cbr1_24", 1.0 / 24.0, "1/24"),
        ("k96_cbr1_16", 1.0 / 16.0, "1/16"),
    ]
    xs_pos = np.arange(len(cbr_defs))
    cbr_d = m["exp2_multicbr_10dB_and_lowrate_1_96"]["kodak24_10dB"]
    for mkey, mlbl, mcol, mmk, mls in [
        ("Ours_ResRefiner_NoFM_36M", "Ours: Swin-NQ + UCLR (Default)", PALETTE["blue_main"], "o", "-"),
        ("Ours_Swin_NQ_Flow", "Ours: UCLR-FM (w/ FM Ablation)", PALETTE["blue_secondary"], "p", "--"),
        ("Swin_VQ_16QAM_Flow", "Swin-VQ-16QAM-Flow", PALETTE["red_strong"], "s", "-"),
        ("SwinJSCC_64QAM", "SwinJSCC-64QAM (MSE)", PALETTE["gold"], "<", "-."),
        ("SwinJSCC_16QAM", "SwinJSCC-16QAM (MSE)", PALETTE["teal"], "^", "--"),
        ("BPG_5GNR_LDPC", "BPG 0.9.8 + 5G NR LDPC", PALETTE["slate"], "v", ":"),
    ]:
        ys = [cbr_d[ck][mkey]["lpips"] for ck, _, _ in cbr_defs]
        ax_cbr.plot(xs_pos, ys, color=mcol, marker=mmk, linestyle=mls, linewidth=1.6, markersize=4.1, label=mlbl)
    ax_cbr.set_ylim(0.045, 0.62)
    style_grid(ax_cbr, "both")
    ax_cbr.set_xticks(xs_pos)
    ax_cbr.set_xticklabels(["1/96\n(k=16)", "1/48\n(k=32)", "1/24\n(k=64)", "1/16\n(k=96)"], fontsize=6.6)
    ax_cbr.set_xlabel("Channel Bandwidth Ratio CBR")
    ax_cbr.set_ylabel("Kodak24 LPIPS @ 10 dB (↓)")
    ax_cbr.set_title("(e) 4-Rate Multi-CBR (1/96 to 1/16)", fontsize=7.9)
    ax_cbr.legend(loc="upper right", fontsize=5.25, handlelength=1.6, labelspacing=0.22)

    # (f) Strict Iso-Order Paired Bootstrap 95% CI Forest Plot (`UCLR-16QAM vs VQ-16QAM-Flow` & `UCLR-64QAM vs SwinJSCC-64QAM`)
    ax_ci = fig.add_subplot(gs_bot[0, 1])
    snr_pts = ["-2", "4", "10", "18"]
    y_idx = np.arange(len(snr_pts))
    ci_kd = m["exp1_awgn_main"]["paired_ci95_kodak24"]
    ax_ci.axvline(0.0, color=PALETTE["gray"], linestyle="--", linewidth=0.8)
    for off, ctag, lbl, col, mk in [
        (+0.16, "UCLR_16QAM_minus_VQ_16QAM_Flow", "Iso-4b: UCLR-16Q vs VQ-16Q (−ΔLP)", PALETTE["blue_main"], "o"),
        (-0.16, "UCLR_64QAM_minus_SwinJSCC_64QAM", "Iso-6b: UCLR-64Q vs Swin-64Q (−ΔLP)", PALETTE["gold"], "s"),
    ]:
        ms = [-ci_kd[s][ctag]["lpips"]["mean"] for s in snr_pts]
        lo = [-ci_kd[s][ctag]["lpips"]["ci95_high"] for s in snr_pts]
        hi = [-ci_kd[s][ctag]["lpips"]["ci95_low"] for s in snr_pts]
        ax_ci.errorbar(
            ms, y_idx + off,
            xerr=[np.maximum(0.0, np.array(ms) - np.array(lo)), np.maximum(0.0, np.array(hi) - np.array(ms))],
            fmt=mk, color=col, ecolor=col, elinewidth=1.35, capsize=2.8, markersize=4.2, label=lbl, zorder=4,
        )
    ax_ci.set_ylim(-0.50, 4.15)
    style_grid(ax_ci, "x")
    ax_ci.set_yticks(y_idx)
    ax_ci.set_yticklabels([f"{s} dB" for s in snr_pts])
    ax_ci.set_xlabel("Iso-Order LPIPS Reduction −ΔLPIPS (95% CI ↑)")
    ax_ci.set_title("(f) Strict Iso-Order Paired 95% CIs", fontsize=7.9)
    ax_ci.legend(loc="upper right", fontsize=5.6)

    save_pub_figure(fig, "figB3_constellation_audit_and_topology")


@torch.no_grad()
def render_clean_figB4(device: torch.device) -> None:
    """Renders Full-Res 768x512 Kodak24 Dual-ROI Visual Plate from Unified `Ours: Swin-NQ + UCLR` (`clean_ours_res_nofm.pt`)."""
    _, k_u8, k_t = fc.load_kodak24_fullres()
    lpips_fn = fc.build_offline_lpips_loss(device)
    nr_eng = fc.Authentic5GNRLDPCEngine()
    k_lad = nr_eng.get_bpg_ladders(k_u8, "kodak24")

    def _badge(rec_1chw: torch.Tensor, gt_1chw: torch.Tensor) -> str:
        ps = float(fc.batch_psnr(rec_1chw, gt_1chw).item())
        lp = float(lpips_fn(rec_1chw * 2.0 - 1.0, gt_1chw * 2.0 - 1.0).item())
        return f"{ps:.1f}dB | LP {lp:.3f}"

    def _to_hwc(t_1chw: torch.Tensor) -> np.ndarray:
        return t_1chw[0].detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy()

    m16 = co.CleanFixedOrVQCodec("fixed_16qam", device=device)
    m16.load_state_dict(torch.load(co.CLEAN_CKPT / "clean_swinjscc_16qam.pt", map_location=device, weights_only=True), strict=True)
    m16.eval()

    m64 = co.CleanFixedOrVQCodec("fixed_64qam", device=device)
    m64.load_state_dict(torch.load(co.CLEAN_CKPT / "clean_swinjscc_64qam.pt", map_location=device, weights_only=True), strict=True)
    m64.eval()

    mvq = co.CleanFixedOrVQCodec("vq_16qam_flow", device=device)
    mvq.load_state_dict(torch.load(co.CLEAN_CKPT / "clean_swin_vq_16qam_flow.pt", map_location=device, weights_only=True), strict=True)
    mvq.eval()

    muclr = co.SwinNQFlowClean(refiner_mode="res_nofm", demap_mode="soft", enable_scpba=False, device=device)
    muclr.load_state_dict(torch.load(co.CLEAN_CKPT / "clean_ours_res_nofm.pt", map_location=device, weights_only=True), strict=True)
    muclr.eval()

    rows_b4 = []
    for idx_k, snr_v, rlabel, roi1, roi2 in [
        (4, -2.0, "Low-SNR Cliff\n(AWGN −2dB, 1/48)", (220, 165, 96, 96), (420, 220, 96, 96)),
        (13, 13.0, "High-SNR Detail\n(AWGN 13dB, 1/48)", (210, 175, 96, 96), (430, 240, 96, 96)),
    ]:
        gt = k_t[idx_k].to(device)
        rng_b = np.random.default_rng(9100 + int(snr_v) + idx_k)
        n0_v = 10.0 ** (-snr_v / 10.0)
        mcs = nr_eng.select_mcs_miesm(1.0 / n0_v, margin_db=0.65)
        cap_b = 24 * nr_eng.codecs[mcs].A
        min_bpg_bits = min(r["bits"] for r in k_lad[idx_k])
        src_over = (min_bpg_bits > cap_b)
        rec_bpg, _, out_b = nr_eng.transmit_image_over_channel(
            k_lad[idx_k], tuple(k_u8[idx_k].shape), 24, 1.0 / n0_v,
            lambda sf: (sf + (rng_b.normal(size=sf.shape) + 1j * rng_b.normal(size=sf.shape)).astype(np.complex64) * math.sqrt(n0_v * 0.5),
                        np.full(sf.shape, n0_v, dtype=np.float32)),
            rng_b, margin_db=0.65,
        )
        rec_bpg = rec_bpg.to(device)
        bpg_badge = ("Src>TB Budget" if src_over else "LDPC CRC Fail") if out_b else _badge(rec_bpg, gt)

        rec_16q = m16.forward_codec(gt, snr_v, rate_k=32, flow_steps=0, generator=torch.Generator(device=device).manual_seed(7101))
        rec_64q = m64.forward_codec(gt, snr_v, rate_k=32, flow_steps=0, generator=torch.Generator(device=device).manual_seed(7101))
        rec_vq = mvq.forward_codec(gt, snr_v, rate_k=32, flow_steps=2, generator=torch.Generator(device=device).manual_seed(7101))
        # At -2 dB show Iso-Order 16-QAM / PHY-adaptive or 256-QAM UCLR; show default UCLR 256-QAM across both SNRs!
        rec_ours = muclr.forward_codec(gt, snr_v, rate_k=32, mode_m=8, flow_steps=2, generator=torch.Generator(device=device).manual_seed(7101))

        rows_b4.append({
            "row_label": rlabel,
            "roi1": roi1,
            "roi2": roi2,
            "columns": [
                {"title": f"GT ({gt.shape[-1]}×{gt.shape[-2]})", "badge": f"kodim{idx_k+1:02d}.png", "img_hwc": _to_hwc(gt)},
                {"title": "BPG + 5G LDPC", "badge": bpg_badge, "img_hwc": _to_hwc(rec_bpg)},
                {"title": "SwinJSCC-16QAM", "badge": _badge(rec_16q, gt), "img_hwc": _to_hwc(rec_16q)},
                {"title": "SwinJSCC-64QAM", "badge": _badge(rec_64q, gt), "img_hwc": _to_hwc(rec_64q)},
                {"title": "VQ-16QAM-Flow", "badge": _badge(rec_vq, gt), "img_hwc": _to_hwc(rec_vq)},
                {"title": "Ours: Swin-NQ+UCLR", "badge": _badge(rec_ours, gt), "img_hwc": _to_hwc(rec_ours), "is_ours": True},
            ],
        })

    _draw_visual_plate(rows_b4, "figB4_visual_rgb_plate")
    del m16, m64, mvq, muclr
    torch.cuda.empty_cache()


def render_clean_figB5(m: dict[str, Any]) -> None:
    """Clean V3 Fig B5: Factorized Soft Posterior vs Hard ML Demapping."""
    fig = plt.figure(figsize=(IEEE_DBL_W, 3.05))
    outer = GridSpec(2, 1, figure=fig, height_ratios=[0.16, 1.0], hspace=0.38)

    ax_leg = fig.add_subplot(outer[0])
    ax_leg.axis("off")
    leg_items = [
        Line2D([0], [0], color=PALETTE["blue_main"], marker="o", linestyle="-", linewidth=1.9, markersize=4.4, label="Ours: Factorized Soft Posterior (Full)"),
        Line2D([0], [0], color=PALETTE["red_strong"], marker="s", linestyle="--", linewidth=1.5, markersize=4.1, label="Hard ML Demapping (Dedicated Retrained, 2.2k steps)"),
        Line2D([0], [0], color=PALETTE["gold"], marker="^", linestyle=":", linewidth=1.45, markersize=4.1, label="Hard ML Demapping (Zero-Retrain Slicer)"),
    ]
    ax_leg.legend(handles=leg_items, loc="center", ncol=3, columnspacing=0.85, handlelength=2.0, fontsize=6.8)

    gs = outer[1].subgridspec(1, 3, wspace=0.36)
    hk = m["exp3_hard_vs_soft_and_flow_vs_res"]["hard_vs_soft_kodak24"]
    hi = m["exp3_hard_vs_soft_and_flow_vs_res"]["hard_vs_soft_imagenet"]
    snrs = [-2, 1, 4, 7, 10, 13, 18]

    ax1 = fig.add_subplot(gs[0, 0])
    for tag, col, mk, ls, lw in [
        ("Soft_Full_256QAM", PALETTE["blue_main"], "o", "-", 1.9),
        ("Hard_Retrained_256QAM", PALETTE["red_strong"], "s", "--", 1.5),
        ("Hard_ZeroRetrain_256QAM", PALETTE["gold"], "^", ":", 1.45),
    ]:
        ys = [hk[tag][str(s)]["psnr"] for s in snrs]
        ax1.plot(snrs, ys, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=4.0)
    style_grid(ax1, "both")
    ax1.set_xticks([-2, 4, 10, 18])
    ax1.set_xlabel("AWGN Channel SNR (dB)")
    ax1.set_ylabel("Kodak24 PSNR (dB ↑)")
    ax1.set_title("(a) 256-QAM Soft vs. Hard", fontsize=7.9)

    ax2 = fig.add_subplot(gs[0, 1])
    orders = [("QPSK", "QPSK"), ("16QAM", "16Q"), ("64QAM", "64Q"), ("256QAM", "256Q")]
    x_pos = np.arange(len(orders))
    bw = 0.25
    all_g = []
    for idx_s, (s_str, s_lbl, col, hatch) in enumerate([
        ("-2", "-2 dB", PALETTE["blue_main"], ""),
        ("4", "4 dB", PALETTE["teal"], "//"),
        ("10", "10 dB", PALETTE["green_2"], ".."),
    ]):
        off = (idx_s - 1.0) * bw
        gains = [hk[f"Soft_Full_{ok}"][s_str]["psnr"] - hk[f"Hard_Retrained_{ok}"][s_str]["psnr"] for ok, _ in orders]
        all_g.extend(gains)
        ax2.bar(x_pos + off, gains, width=bw * 0.90, color=col, edgecolor=PALETTE["black"], linewidth=0.45, hatch=hatch, label=s_lbl, zorder=3)
    ax2.axhline(0.0, color=PALETTE["gray"], linewidth=0.7)
    ax2.set_ylim(min(0.0, min(all_g) - 0.05), max(all_g) * 1.24 + 0.06)
    style_grid(ax2, "y")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([ol for _, ol in orders])
    ax2.set_xlabel("Modulation Order")
    ax2.set_ylabel("Soft − Hard Retr. ΔPSNR (dB ↑)")
    ax2.set_title("(b) Order-Wise Soft Gain", fontsize=7.9)
    ax2.legend(loc="upper right", fontsize=6.3)

    ax3 = fig.add_subplot(gs[0, 2])
    im_snrs = [-2, 1, 4, 10, 18]
    for tag, col, mk, ls, lw in [
        ("Soft_Full_256QAM", PALETTE["blue_main"], "o", "-", 1.9),
        ("Hard_Retrained_256QAM", PALETTE["red_strong"], "s", "--", 1.5),
        ("Hard_ZeroRetrain_256QAM", PALETTE["gold"], "^", ":", 1.45),
    ]:
        ys = [hi[tag][str(s)]["top1"] for s in im_snrs]
        ax3.plot(im_snrs, ys, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=4.0)
    style_grid(ax3, "both")
    ax3.set_xticks([-2, 4, 10, 18])
    ax3.set_xlabel("AWGN Channel SNR (dB)")
    ax3.set_ylabel("ImageNet-Clean300 Top-1 (% ↑)")
    ax3.set_title("(c) Semantic Top-1 (256-QAM)", fontsize=7.9)

    save_pub_figure(fig, "figB5_hard_vs_soft_posterior")


def render_clean_figB6(m: dict[str, Any], prev_ab: dict[str, Any]) -> None:
    """Clean Fig B6: Iso-Parameter 36.65M UCLR (Default w/o FM) vs 36.65M UCLR-FM vs 33.15M w/o UCLR
    at CBR = 1/96 & 1/48, plus Clean-V3 E2E Latency including `50-Step Unrolled Ref.`!"""
    fig = plt.figure(figsize=(IEEE_DBL_W, 3.25))
    outer = GridSpec(2, 1, figure=fig, height_ratios=[0.17, 1.0], hspace=0.38)

    ref_series = [
        ("Ours_ResRefiner_NoFM_36M", "Ours: UCLR Default (w/o FM, 36.65M)", PALETTE["blue_main"], "o", "-", 1.90),
        ("Ours_Flow_FM_36M", "UCLR-FM Ablation (2-Step FM, 36.65M)", PALETTE["red_strong"], "s", "--", 1.50),
        ("Ours_NoFlow_Perc_33M", "w/o UCLR Refiner (MSE+LPIPS, 33.15M)", PALETTE["teal"], "^", ":", 1.40),
    ]
    ax_leg = fig.add_subplot(outer[0])
    ax_leg.axis("off")
    ax_leg.legend(
        handles=[Line2D([0], [0], color=c, marker=mk, linestyle=ls, linewidth=lw, markersize=4.1, label=lb) for _, lb, c, mk, ls, lw in ref_series],
        loc="center", ncol=3, columnspacing=0.85, handlelength=1.95, fontsize=6.6,
    )

    gs = outer[1].subgridspec(1, 5, width_ratios=[0.90, 0.48, 0.90, 0.64, 1.04], wspace=0.0)
    fk16 = m["exp3_hard_vs_soft_and_flow_vs_res"]["flow_vs_res_kodak24"]["cbr1_96_k16"]
    fk32 = m["exp3_hard_vs_soft_and_flow_vs_res"]["flow_vs_res_kodak24"]["cbr1_48_k32"]
    snrs_f = [-2, 4, 10, 18]

    ax1 = fig.add_subplot(gs[0, 0])
    for key, _, col, mk, ls, lw in ref_series:
        ys = [fk16[key][str(s)]["dists"] for s in snrs_f]
        ax1.plot(snrs_f, ys, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=4.0)
    style_grid(ax1, "both")
    ax1.set_xticks(snrs_f)
    ax1.set_xlabel("AWGN SNR @ CBR = 1/96 (dB)")
    ax1.set_ylabel("Kodak24 Perceptual DISTS (↓)")
    ax1.set_title("(a) Iso-Param (CBR = 1/96)", fontsize=7.8)

    ax2 = fig.add_subplot(gs[0, 2])
    for key, _, col, mk, ls, lw in ref_series:
        ys = [fk32[key][str(s)]["lpips"] for s in snrs_f]
        ax2.plot(snrs_f, ys, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=4.0)
    style_grid(ax2, "both")
    ax2.set_xticks(snrs_f)
    ax2.set_xlabel("AWGN SNR @ CBR = 1/48 (dB)")
    ax2.set_ylabel("Kodak24 Perceptual LPIPS (↓)")
    ax2.set_title("(b) Iso-Param (CBR = 1/48)", fontsize=7.8)

    ax3 = fig.add_subplot(gs[0, 4])
    lat_prev = prev_ab["exp_b7_latency_and_overhead"]["img256_b1"]
    lat_clean = m["exp5_scpba_latency_ms"]
    nfe_sw = m["exp3_uclr_diagnostics_clean_v3"]["uclr_vs_fm_steps_10dB_kodak24"]
    bars_cfg = [
        ("Swin (Analog)", lat_prev["Official_SwinJSCC_Analog"]["per_img_ms"], PALETTE["violet"], ".."),
        ("Ours UCLR (2-Step)", lat_clean["Ours_UCLR_Base_NFE2"], PALETTE["blue_main"], ""),
        ("UCLR + Perm45 (E')", lat_clean["Ours_UCLR_PermOnly_Ep_NoisyRM14"], PALETTE["green_2"], ".."),
        ("UCLR + SC-PBA (G)", lat_clean["Ours_UCLR_Full_SCPBA_NoisyRM14"], PALETTE["blue_secondary"], "//"),
        ("VQ-16QAM-Flow", lat_clean["Swin_VQ_16QAM_Flow"], PALETTE["red_2"], "\\\\"),
        ("50-Step Unrolled Ref.", nfe_sw["FM_NFE50_UnrolledRef"]["latency_256_ms"], PALETTE["red_strong"], "xx"),
        ("BPG+LDPC (CPU E2E)", lat_prev["BPG_5GNR_LDPC"]["per_img_ms"], PALETTE["slate"], "//"),
    ]
    y_idx = np.arange(len(bars_cfg))
    vals = [v for _, v, _, _ in bars_cfg]
    bars = ax3.barh(
        y_idx, vals, height=0.66,
        color=[c for _, _, c, _ in bars_cfg],
        edgecolor=PALETTE["black"], linewidth=0.45, zorder=3,
    )
    for bp, (_, _, _, hp) in zip(bars, bars_cfg):
        bp.set_hatch(hp)
    ax3.set_xscale("log")
    style_grid(ax3, "x")
    ax3.set_yticks(y_idx)
    ax3.set_yticklabels([lbl for lbl, _, _, _ in bars_cfg], fontsize=5.85)
    ax3.invert_yaxis()
    ax3.set_xlim(18.0, max(vals) * 4.2)
    for yi, v in enumerate(vals):
        ax3.text(v * 1.10, yi, f"{v:.1f}ms", va="center", ha="left", fontsize=5.7, color=PALETTE["black"])
    ax3.set_xlabel("Latency @ 256×256 (ms, log ↓)")
    ax3.set_title("(c) E2E Latency (A800)", fontsize=7.8)

    save_pub_figure(fig, "figB6_flow_nfe_rdp_and_latency")


def render_clean_figB7(m: dict[str, Any]) -> None:
    """100% Native Clean-V3 Fig B7: UCLR Component Roles (`v_noise` vs `1/(3L^2)`),
    EMA vs Uniform Prior Check & UCLR Gain, and Dual Quantizer-Cube / 320-ch Swin Calibration on Clean300!"""
    fig = plt.figure(figsize=(IEEE_DBL_W, 3.05))
    gs = GridSpec(1, 3, figure=fig, wspace=0.41)

    diag = m["exp3_uclr_diagnostics_clean_v3"]
    comp = diag["component_ablation_kodak24"]
    pri = diag["prior_ema_vs_uniform"]["kodak24"]
    cal = diag["uncertainty_calibration_clean300"]

    # (a) Complementary UCLR Uncertainty & Refiner Component Drops (Comparable Clean-V3 Scale, Zero Label Touch!)
    ax1 = fig.add_subplot(gs[0, 0])
    lo = comp["low_snr_m2dB_256qam"]
    hi = comp["high_snr_18dB_qpsk"]
    hk = m["exp3_hard_vs_soft_and_flow_vs_res"]["hard_vs_soft_kodak24"]
    fk32_a = m["exp3_hard_vs_soft_and_flow_vs_res"]["flow_vs_res_kodak24"]["cbr1_48_k32"]
    bars_a = [
        ("w/o\nv_noise\n(−2dB)", max(0.0, lo["Full_UCLR"]["psnr"] - lo["wo_NoiseVar_v_c"]["psnr"]), PALETTE["blue_main"], ""),
        ("Hard-ML\nRetr.\n(−2dB)", max(0.0, hk["Soft_Full_QPSK"]["-2"]["psnr"] - hk["Hard_Retrained_QPSK"]["-2"]["psnr"]), PALETTE["red_strong"], "//"),
        ("w/o\n1/(3L²)\n(18dB)", max(0.0, hi["Full_UCLR"]["psnr"] - hi["wo_QuantFloor_1_3L2"]["psnr"]), PALETTE["gold"], "\\\\"),
        ("w/o\nUCLR\n(18dB)", max(0.0, fk32_a["Ours_ResRefiner_NoFM_36M"]["18"]["psnr"] - fk32_a["Ours_NoFlow_Perc_33M"]["18"]["psnr"]), PALETTE["teal"], ".."),
    ]
    xp = np.arange(len(bars_a))
    vals_a = [v for _, v, _, _ in bars_a]
    bs = ax1.bar(
        xp, vals_a, width=0.56,
        color=[c for _, _, c, _ in bars_a],
        edgecolor=PALETTE["black"], linewidth=0.45, zorder=3,
    )
    for b_p, (_, _, _, hp) in zip(bs, bars_a):
        b_p.set_hatch(hp)
    ax1.set_ylim(0.0, max(vals_a) * 1.24 + 0.08)
    for xi, va in enumerate(vals_a):
        ax1.text(xi, va + max(vals_a) * 0.03, f"−{va:.2f}", ha="center", va="bottom", fontsize=5.8)
    style_grid(ax1, "y")
    ax1.set_xticks(xp)
    ax1.set_xticklabels([lb for lb, _, _, _ in bars_a], fontsize=5.85)
    ax1.set_ylabel("Kodak24 PSNR Drop (dB)")
    ax1.set_title("(a) Clean-V3 Component Drops", fontsize=7.8)

    # (b) UCLR Refiner Gain (over 33.15M No-Refiner) vs EMA-minus-Uniform Prior Sensitivity
    ax2 = fig.add_subplot(gs[0, 1])
    snrs_s = ["-2", "4", "10", "18"]
    xs_s = [-2, 4, 10, 18]
    fk32 = m["exp3_hard_vs_soft_and_flow_vs_res"]["flow_vs_res_kodak24"]["cbr1_48_k32"]
    fk16 = m["exp3_hard_vs_soft_and_flow_vs_res"]["flow_vs_res_kodak24"]["cbr1_96_k16"]
    g_uclr_32 = [fk32["Ours_ResRefiner_NoFM_36M"][s]["psnr"] - fk32["Ours_NoFlow_Perc_33M"][s]["psnr"] for s in snrs_s]
    g_uclr_16 = [fk16["Ours_ResRefiner_NoFM_36M"][s]["psnr"] - fk16["Ours_NoFlow_Perc_33M"][s]["psnr"] for s in snrs_s]
    g_ema_uni = [pri["256QAM"][s]["delta_psnr"] for s in snrs_s]

    ax2.plot(xs_s, g_uclr_16, color=PALETTE["blue_main"], marker="o", linestyle="-", linewidth=1.8, markersize=4.0, label="UCLR Gain (CBR=1/96)")
    ax2.plot(xs_s, g_uclr_32, color=PALETTE["teal"], marker="s", linestyle="--", linewidth=1.6, markersize=3.9, label="UCLR Gain (CBR=1/48)")
    ax2.plot(xs_s, g_ema_uni, color=PALETTE["gold"], marker="^", linestyle=":", linewidth=1.5, markersize=3.9, label="EMA − Uniform Prior")
    ax2.axhline(0.0, color=PALETTE["gray"], linestyle="--", linewidth=0.75)
    y_hi = max(max(g_uclr_16), max(g_uclr_32)) * 1.38 + 0.05
    y_lo = min(-0.04, min(g_ema_uni) - 0.04)
    ax2.set_ylim(y_lo, y_hi)
    style_grid(ax2, "both")
    ax2.set_xticks(xs_s)
    ax2.set_xlabel("AWGN Channel SNR (dB)")
    ax2.set_ylabel("Kodak24 ΔPSNR (dB ↑)")
    ax2.set_title("(b) UCLR Gain & Prior Check", fontsize=7.8)
    ax2.legend(loc="upper right", fontsize=5.55, handlelength=1.55)

    # (c) Native Clean-V3 Uncertainty Calibration on `ImageNet-Clean300[:64]` (`8 dB` 16-SB Multipath Fading, RMSE vs RMSE)
    ax3 = fig.add_subplot(gs[0, 2])
    bc = cal["bins_quantizer_cube"]
    bl = cal["bins_swin_latent"]
    px_c = np.array([r["pred_sigma"] for r in bc])
    py_c = np.array([r.get("emp_rmse", r["emp_mae"]) for r in bc])
    px_l = np.array([r["pred_sigma"] for r in bl])
    py_l = np.array([r.get("emp_rmse", r["emp_mae"]) for r in bl])

    hi_v = float(max(px_c.max(), py_c.max(), px_l.max(), py_l.max())) * 1.08
    lo_v = float(min(px_c.min(), py_c.min(), px_l.min(), py_l.min())) * 0.85
    ax3.plot([lo_v, hi_v], [lo_v, hi_v], color=PALETTE["gray"], linestyle="--", linewidth=1.1, zorder=2, label="Ideal Bayes y = x")
    r_cb_disp = cal.get("pearson_r_subband_rmse_cube", cal["pearson_r_quantizer_cube"])
    r_lt_disp = cal.get("pearson_r_subband_rmse_swin", cal["pearson_r_swin_latent_320"])
    ax3.plot(px_c, py_c, color=PALETTE["blue_main"], marker="o", linewidth=1.8, markersize=4.0, zorder=4,
             label=f"Cube RMSE (r={r_cb_disp:.3f})")
    ax3.plot(px_l, py_l, color=PALETTE["red_strong"], marker="s", linestyle="-.", linewidth=1.6, markersize=3.8, zorder=4,
             label=f"32c Swin (r={r_lt_disp:.3f})")
    ax3.set_xlim(lo_v, hi_v)
    ax3.set_ylim(lo_v, hi_v)
    style_grid(ax3, "both")
    ax3.set_xlabel(r"Predicted Posterior RMSE ($\sigma_{\mathrm{tot}}$)")
    ax3.set_ylabel("Empirical Conditional RMSE")
    ax3.set_title("(c) Clean-V3 Calibration (8 dB)", fontsize=7.8)
    ax3.legend(loc="upper left", fontsize=5.5, handlelength=1.55)

    save_pub_figure(fig, "figB7_uncertainty_and_component_ablation")


def render_clean_figB8(m: dict[str, Any]) -> None:
    """Unified Fig B8: UCLR + SC-PBA Causal Matrix w/ Short-Block RM(1,4) Control (highlighting 0-Param E & 45-bit E'),
    Imperfect CSI Sweep, Fair 2D Checkerboard AWGN Curve & kodim23 Zero-Param Variance + Subband-SNR/Order Spatial Maps."""
    import matplotlib.patheffects as pe

    fig = plt.figure(figsize=(IEEE_DBL_W, 5.42))
    outer = GridSpec(3, 1, figure=fig, height_ratios=[0.19, 1.0, 1.05], hspace=0.50)

    ax_leg = fig.add_subplot(outer[0])
    ax_leg.axis("off")
    emerald_dark = "#1F8A5B"
    amber_strong = "#C87D00"
    series = [
        ("Ep_Fixed16_HFVarPermOnly_NoisyCtrl", "E': Ours 0-Param 45b Route (Fix16, 3.96 b/s)", emerald_dark, "h", "--", 1.85),
        ("E_HFVar_Heuristic_NoisyCtrl", "E: Ours 0-Param SC-PBA (Mixed+Route, 3.94 b/s)", amber_strong, "D", "-", 1.75),
        ("G_Joint_SCPBA_Full_NoisyCtrl", "G: Learned SemHead SC-PBA (3.94 b/s)", PALETTE["blue_main"], "o", "-", 1.70),
        ("B_ChannelOnly_NoisyCtrl", "B: Channel-Only AMC (Noisy RM(1,4), 3.97 b/s)", PALETTE["teal"], "^", "-.", 1.45),
        ("A_Uniform_Fixed_16QAM", "A: Uniform Fixed 16-QAM (Zero Ctrl, 4.00 b/s)", PALETTE["violet"], "v", ":", 1.40),
        ("Swin_VQ_16QAM_Flow", "Swin-VQ-16QAM-Flow (4.00 b/s)", PALETTE["red_strong"], "s", "-", 1.45),
    ]
    handles = [
        Line2D([0], [0], color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=4.0, label=lbl)
        for _, lbl, col, mk, ls, lw in series
    ]
    ax_leg.legend(handles=handles, loc="center", ncol=3, columnspacing=0.72, handlelength=1.85, handletextpad=0.35, fontsize=6.15)

    gs_top = outer[1].subgridspec(1, 3, wspace=0.43)
    u4 = m["exp4_uclr_scpba_causal_matrix"]
    fk = u4["fading16_4bits_kodak24"]
    f_snrs = [4, 8, 12, 16]

    ax1 = fig.add_subplot(gs_top[0, 0])
    for key, _, col, mk, ls, lw in series:
        ys = [fk[key][str(s)]["psnr"] for s in f_snrs]
        z_ord = 6 if key.startswith("E") else (5 if key.startswith("G_") else 3)
        ax1.plot(f_snrs, ys, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=3.8, zorder=z_ord)
    style_grid(ax1, "both")
    ax1.set_xticks(f_snrs)
    ax1.set_xlabel("16-SB Fading SNR (dB)")
    ax1.set_ylabel("Kodak24 PSNR @ ≤4.0 b/s (dB ↑)")
    ax1.set_title("(a) Causal Matrix (Noisy RM(1,4))", fontsize=7.7)

    ax2 = fig.add_subplot(gs_top[0, 1])
    csi_d = u4["imperfect_csi_8dB_kodak24"]
    csi_keys = [("Perfect", "Perf."), ("NMSE_-25dB", "−25"), ("NMSE_-20dB", "−20"), ("NMSE_-15dB", "−15"), ("NMSE_-10dB", "−10")]
    x_c = np.arange(len(csi_keys))
    for key, _, col, mk, ls, lw in series:
        if key not in csi_d["Perfect"]:
            continue
        ys = [csi_d[ck][key]["psnr"] for ck, _ in csi_keys]
        z_ord = 6 if key.startswith("Ep_") else (5 if key.startswith("G_") else 3)
        ax2.plot(x_c, ys, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=3.8, zorder=z_ord)
    style_grid(ax2, "both")
    ax2.set_xticks(x_c)
    ax2.set_xticklabels([cl for _, cl in csi_keys], fontsize=6.4)
    ax2.set_xlabel("Nominal CSI Error (dB, @ 8 dB)")
    ax2.set_ylabel("Kodak24 PSNR (dB ↑)")
    ax2.set_title("(b) Imperfect CSI Robustness", fontsize=7.7)

    ax3 = fig.add_subplot(gs_top[0, 2])
    aw = u4["awgn_checkerboard_12dB_kodak24"]
    buds = [3.0, 4.0, 5.0, 6.0]
    bkeys = [f"{b:.1f}b" for b in buds]
    ys_sc = [aw[bk]["Ours_UCLR_SCPBA_NoisyCtrl"]["psnr"] for bk in bkeys]
    ys_ch = [aw[bk]["Checkerboard_Uniform"]["psnr"] for bk in bkeys]
    ax3.plot(buds, ys_sc, color=PALETTE["blue_main"], marker="o", linestyle="-", linewidth=1.85, markersize=4.1, label="Ours Prefix Alloc. (F)")
    ax3.plot(buds, ys_ch, color=PALETTE["violet"], marker="s", linestyle="--", linewidth=1.50, markersize=3.9, label="2D Checkerboard Unif.")
    style_grid(ax3, "both")
    ax3.set_xticks(buds)
    ax3.set_xlabel("Bit Budget (bit/sym, 12 dB AWGN)")
    ax3.set_ylabel("Kodak24 PSNR (dB ↑)")
    ax3.set_title("(c) Fair Checkerboard AWGN", fontsize=7.7)
    ax3.legend(loc="lower right", fontsize=5.65, handlelength=1.5)

    gs_bot = outer[2].subgridspec(1, 3, wspace=0.30)
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes
    _, k_u8, k_t = fc.load_kodak24_fullres()
    img23 = np.ascontiguousarray(k_u8[22].transpose(1, 2, 0)).astype(np.float32) / 255.0
    H_img, W_img, _ = img23.shape

    dev = torch.device("cuda:0")
    m_sc = co.SwinNQFlowClean(refiner_mode="res_nofm", demap_mode="soft", enable_scpba=True, device=dev)
    m_sc.load_state_dict(torch.load(co.CLEAN_CKPT / "clean_ours_uclr_scpba.pt", map_location=dev, weights_only=True), strict=True)
    m_sc.eval()
    with torch.no_grad():
        xt_23 = k_t[22].to(dev)
        g_vis = torch.Generator(device=dev).manual_seed(7101 * 100 + 22)
        h_vis = co.tb.sample_16subband_multipath_h(1, dev, g_vis)
        g_n1 = torch.Generator(device=dev).manual_seed(7101 * 100 + 22)
        rec_e, aud_e = m_sc.forward_scpba_clean(xt_23, 8.0, policy="hfvar_heuristic_noisy_ctrl", avg_bits_budget=4.0, subband_h_true=h_vis, return_audit=True, generator=g_n1)
        g_n2 = torch.Generator(device=dev).manual_seed(7101 * 100 + 22)
        rec_ep, _ = m_sc.forward_scpba_clean(xt_23, 8.0, policy="fixed16_hfvar_permonly_noisy_ctrl", avg_bits_budget=4.0, subband_h_true=h_vis, return_audit=True, generator=g_n2)
        g_n3 = torch.Generator(device=dev).manual_seed(7101 * 100 + 22)
        rec_ch, aud_ch = m_sc.forward_scpba_clean(xt_23, 8.0, policy="channel_only_noisy_ctrl", avg_bits_budget=4.0, subband_h_true=h_vis, return_audit=True, generator=g_n3)
        ps_e = float(fc.batch_psnr(rec_e.float(), xt_23).item())
        ps_ep = float(fc.batch_psnr(rec_ep.float(), xt_23).item())
        ps_ch = float(fc.batch_psnr(rec_ch.float(), xt_23).item())
        w_var = aud_e["w_grid"][0].cpu().numpy()
        bits_e = aud_e["bits_spatial"][0].cpu().numpy().astype(np.int32)
        snr_e = aud_e["snr_spatial"][0].cpu().numpy()
        bits_ch = aud_ch["bits_spatial"][0].cpu().numpy().astype(np.int32)
        snr_ch = aud_ch["snr_spatial"][0].cpu().numpy()
    del m_sc
    torch.cuda.empty_cache()

    ax4 = fig.add_subplot(gs_bot[0, 0])
    ax4.imshow(img23)
    sal_up = np.kron(w_var, np.ones((64, 64), dtype=np.float32))[:H_img, :W_img]
    im_hm = ax4.imshow(sal_up, cmap="magma", alpha=0.50, vmin=0.10, vmax=2.80)
    ax4.set_xticks([])
    ax4.set_yticks([])
    ax4.set_title("(d) 0-Param Variance w_var\n(kodim23, Eq. (22) Priority)", fontsize=6.6, pad=3.5)
    ax4.set_xlabel("32-ch intra-block spatial variance", fontsize=5.7, labelpad=2.5)
    cax4 = inset_axes(
        ax4, width="4.4%", height="100%", loc="lower left",
        bbox_to_anchor=(1.025, 0.0, 1.0, 1.0), bbox_transform=ax4.transAxes, borderpad=0,
    )
    cb4 = fig.colorbar(im_hm, cax=cax4)
    cb4.set_ticks([0.2, 1.0, 1.8, 2.6])
    cb4.ax.tick_params(labelsize=5.4, pad=1.4)

    snr_norm = mpl.colors.Normalize(vmin=-8.0, vmax=13.0)
    snr_cmap = mpl.colormaps["RdYlBu"]

    def _draw_snr_and_bit_grid(ax: plt.Axes, snr_grid: np.ndarray, b_grid: np.ndarray, title_str: str, foot_str: str) -> None:
        ax.imshow(img23 * 0.56 + 0.44)
        gh, gw = b_grid.shape
        bh, bw = H_img / gh, W_img / gw
        for ri in range(gh):
            for ci in range(gw):
                bv = int(b_grid[ri, ci])
                sv = float(snr_grid[ri, ci])
                rgba = snr_cmap(snr_norm(sv))
                ax.add_patch(Rectangle(
                    (ci * bw, ri * bh), bw, bh,
                    facecolor=rgba[:3], alpha=0.52, edgecolor="white", linewidth=0.50,
                ))
                txt_col = "#0A2B5C" if bv >= 6 else ("#6E1414" if bv <= 2 else "#1F1F1F")
                ax.text(
                    (ci + 0.5) * bw, (ri + 0.5) * bh, str(bv),
                    ha="center", va="center", fontsize=5.75, fontweight="bold",
                    color=txt_col,
                    path_effects=[pe.withStroke(linewidth=1.35, foreground="white")],
                )
        ax.set_xlim(0, W_img)
        ax.set_ylim(H_img, 0)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title_str, fontsize=6.6, pad=3.5)
        ax.set_xlabel(foot_str, fontsize=5.7, labelpad=2.5)

    ax5 = fig.add_subplot(gs_bot[0, 1])
    _draw_snr_and_bit_grid(
        ax5, snr_ch, bits_ch,
        f"(e) Unrouted AMC (B, 3.97 b/s)\nPSNR = {ps_ch:.2f} dB (8 dB Fading)",
        "Color: Subband SNR | Digits: 2/4/6 bits",
    )

    ax6 = fig.add_subplot(gs_bot[0, 2])
    _draw_snr_and_bit_grid(
        ax6, snr_e, bits_e,
        f"(f) Ours 0-Param SC-PBA (E / E')\nE: {ps_e:.2f} dB ({ps_e - ps_ch:+.2f}) | E': {ps_ep:.2f} dB",
        "Digits: E orders | E' uses 4s on same SNR",
    )
    cax6 = inset_axes(
        ax6, width="4.4%", height="100%", loc="lower left",
        bbox_to_anchor=(1.025, 0.0, 1.0, 1.0), bbox_transform=ax6.transAxes, borderpad=0,
    )
    sm_snr = mpl.cm.ScalarMappable(norm=snr_norm, cmap=snr_cmap)
    sm_snr.set_array([])
    cb6 = fig.colorbar(sm_snr, cax=cax6)
    cb6.set_ticks([-8, -2, 4, 10])
    cb6.set_ticklabels(["−8", "−2", "+4", "+10"])
    cb6.ax.tick_params(labelsize=5.4, pad=1.4)
    cb6.set_label("SB SNR (dB)", fontsize=5.7, labelpad=2.0)

    save_pub_figure(fig, "figB8_scpba_equal_bit_budget")


def main() -> None:
    apply_publication_style()
    master_p = co.RESULTS_REPO_DIR / "results_routeB_clean_master.json"
    assert master_p.exists(), f"Missing master JSON: {master_p}"
    m = json.loads(master_p.read_text())

    prev_ab_p = co.RESULTS_REPO_DIR / "results_trackB_ablations.json"
    prev_ab = json.loads(prev_ab_p.read_text())

    dev = torch.device("cuda:0")
    scatters = _sample_clean_scatters(dev)
    render_clean_figB1(m)
    render_clean_figB2(m)
    render_clean_figB3(m, scatters)
    render_clean_figB4(dev)
    render_clean_figB5(m)
    render_clean_figB6(m, prev_ab)
    render_clean_figB7(m)
    render_clean_figB8(m)
    print("[figures4papers CleanV3-UCLR] Exported all 8 updated figB1..figB8 PNGs + PDFs!", flush=True)


if __name__ == "__main__":
    main()
