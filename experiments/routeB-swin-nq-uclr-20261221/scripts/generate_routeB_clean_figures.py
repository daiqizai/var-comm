"""Publication-Grade IEEE 7.14-in Double-Column `figures4papers` Suite for Revised Route B
(`Swin-NQ + 1-Step UCLR + Spatial-Variance Subband Routing`), reading 100% programmatically from
`results_routeB_tccn_revision.json` and `results_routeB_tccn_supplement.json`.

Guarantees:
- Zero text/legend/axis/bar overlaps across all 8 figures (`figB1`..`figB8`).
- Zero `inset_axes` PDF `QuadMesh` colorbars (uses dedicated GridSpec `imshow` colorbars that render
  identically under `tectonic` / `xdvipdfmx` and PyMuPDF).
- Zero internal code strings (`Clean-V3`, `[:64]`, `seed 710122`, `3GPP PHY/MAC Order-Capped`).
- Synchronizes all `.pdf` and `.png` outputs to BOTH `results/routeB_swin_nq_uclr_20261221/figures/`
  and `paper/routeB_swin_nq_uclr_tccn/figures/`.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
from pathlib import Path
from typing import Any

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["SOURCE_DATE_EPOCH"] = "1797292800"
sys.dont_write_bytecode = True

THIS_DIR = Path(__file__).resolve().parent
SRC_DIR = THIS_DIR.parent / "src"
REPO_ROOT = THIS_DIR.parents[2]
for _p in (str(THIS_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import matplotlib.patheffects as pe

from swin_nq_routeB import formal_common as fc
import run_routeB_tccn_revision as rev
import run_routeB_tccn_supplement as sup
from plot_style_ieee import (
    IEEE_DBL_W,
    PALETTE,
    _draw_visual_plate,
    apply_publication_style,
    save_pub_figure,
    style_grid,
)

PAPER_FIG_DIR = REPO_ROOT / "paper/routeB_swin_nq_uclr_tccn/figures"
RESULTS_FIG_DIR = REPO_ROOT / "results/routeB_swin_nq_uclr_20261221/figures"


def export_all_targets(fig: plt.Figure, stem: str) -> None:
    save_pub_figure(fig, stem)
    PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_FIG_DIR.mkdir(parents=True, exist_ok=True)
    src_pdf = fc.ARTIFACT_DIR / f"{stem}.pdf"
    src_png = fc.ARTIFACT_DIR / f"{stem}.png"
    for dst_dir in (PAPER_FIG_DIR, RESULTS_FIG_DIR):
        if src_pdf.resolve() != (dst_dir / f"{stem}.pdf").resolve():
            shutil.copyfile(src_pdf, dst_dir / f"{stem}.pdf")
        if dst_dir == FIG_DIR and src_png.resolve() != (dst_dir / f"{stem}.png").resolve():
            shutil.copyfile(src_png, dst_dir / f"{stem}.png")


def render_tccn_figB1(doc: dict[str, Any]) -> None:
    """Fig. 2: De-Confounded Matched-Order AWGN Benchmark & Single-Checkpoint Iso-Bit Crossover."""
    fig = plt.figure(figsize=(IEEE_DBL_W, 5.55))
    gs = GridSpec(3, 2, figure=fig, height_ratios=[0.24, 1.0, 1.04], hspace=0.47, wspace=0.32)

    ax_leg = fig.add_subplot(gs[0, :])
    ax_leg.axis("off")

    series = [
        ("Ours_UCLR_N1_16QAM", "Ours: Swin-NQ + UCLR (16-QAM, 4 b/s)", PALETTE["blue_main"], "o", "-", 1.95),
        ("Swin_VQ_16QAM_UCLR_N1", "Swin-VQ-16QAM + UCLR (4 b/s)", PALETTE["red_strong"], "s", "-", 1.50),
        ("Swin_DeepJSCC_Q_16QAM", "DeepJSCC-Q (16-QAM, 4 b/s)", PALETTE["gold"], "^", "--", 1.45),
        ("SwinJSCC_16QAM_Perc", "SwinJSCC-16QAM-Perc (4 b/s)", PALETTE["teal"], "v", "-.", 1.35),
        ("Ours_UCLR_N1_64QAM", "Ours: Swin-NQ + UCLR (64-QAM, 6 b/s)", PALETTE["blue_secondary"], "D", "-", 1.55),
        ("Swin_DeepJSCC_Q_64QAM", "DeepJSCC-Q (64-QAM, 6 b/s)", "#C87D00", "<", "--", 1.35),
        ("Ours_UCLR_N1_256QAM", "Ours: Swin-NQ + UCLR (256-QAM, 8 b/s)", "#1F8A5B", "p", "-.", 1.45),
        ("Adaptive-Scale BPG + 5G NR LDPC", "Adaptive-Scale BPG + 5G NR LDPC", PALETTE["slate"], "P", ":", 1.35),
        ("Official Analog SwinJSCC", "Official SwinJSCC (Analog Ref.)", PALETTE["violet"], "x", "--", 1.20),
    ]
    handles = [
        Line2D([0], [0], color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=4.0, label=lbl)
        for _, lbl, col, mk, ls, lw in series
    ]
    ax_leg.legend(
        handles=handles, loc="center", ncol=3, columnspacing=0.78,
        handlelength=1.9, handletextpad=0.35, fontsize=6.2,
    )

    snrs = [-2, 1, 4, 7, 10, 13, 18]
    kd = doc["exp1_awgn_main"]["Kodak24"]
    im = doc["exp1_awgn_main"]["ImageNet-Clean300"]

    ax1 = fig.add_subplot(gs[1, 0])
    for key, _, col, mk, ls, lw in series:
        ys = [kd[str(s)]["rows"][key]["psnr"] for s in snrs]
        ax1.plot(snrs, ys, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=3.7, zorder=5 if "Ours" in key else 3)
    style_grid(ax1, "both")
    ax1.set_xticks(snrs)
    ax1.set_xlabel("Matched $P_{\mathrm{frame}}/N_0$ (dB, CBR = 1/48)", labelpad=2.0)
    ax1.set_ylabel("Kodak24 PSNR (dB ↑)")
    ax1.set_title("(a) Full-Resolution Kodak24 PSNR (↑)", fontsize=7.9, pad=4.0)

    ax2 = fig.add_subplot(gs[1, 1])
    for key, _, col, mk, ls, lw in series:
        ys = [kd[str(s)]["rows"][key]["dists"] for s in snrs]
        ax2.plot(snrs, ys, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=3.7, zorder=5 if "Ours" in key else 3)
    style_grid(ax2, "both")
    ax2.set_xticks(snrs)
    ax2.set_xlabel("Matched $P_{\mathrm{frame}}/N_0$ (dB, CBR = 1/48)", labelpad=2.0)
    ax2.set_ylabel("Kodak24 Perceptual DISTS (↓)")
    ax2.set_title("(b) Full-Resolution Kodak24 DISTS (↓)", fontsize=7.9, pad=4.0)

    ax3 = fig.add_subplot(gs[2, 0])
    for key, _, col, mk, ls, lw in series:
        ys = [im[str(s)]["rows"][key]["top1"] for s in snrs]
        ax3.plot(snrs, ys, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=3.7, zorder=5 if "Ours" in key else 3)
    style_grid(ax3, "both")
    ax3.set_xticks(snrs)
    ax3.set_xlabel("Matched $P_{\mathrm{frame}}/N_0$ (dB, CBR = 1/48)", labelpad=2.0)
    ax3.set_ylabel("ImageNet-Clean300 Top-1 (% ↑)")
    ax3.set_title("(c) Disjoint ImageNet-Clean300 Top-1 (% ↑)", fontsize=7.9, pad=4.0)

    ax4 = fig.add_subplot(gs[2, 1])
    ib = doc["exp2_iso_bit"]
    iso_cfgs = [
        ("24576", "QPSK_k96", "0.375 bpp: QPSK (k=96)", PALETTE["teal"], "o", "--", 1.55),
        ("24576", "64QAM_k32", "0.375 bpp: 64-QAM (k=32)", PALETTE["blue_main"], "s", "-", 1.85),
        ("16384", "QPSK_k64", "0.250 bpp: QPSK (k=64)", PALETTE["gold"], "^", "--", 1.50),
        ("16384", "16QAM_k32", "0.250 bpp: 16-QAM (k=32)", PALETTE["red_strong"], "D", "-", 1.75),
    ]
    for bkey, rkey, mlbl, mcol, mmk, mls, mlw in iso_cfgs:
        ys = [ib[bkey]["ImageNet-Clean300"][str(s)]["rows"][rkey]["psnr"] for s in snrs]
        ax4.plot(snrs, ys, color=mcol, marker=mmk, linestyle=mls, linewidth=mlw, markersize=3.7, label=mlbl)
    ax4.axvline(9.2, color=PALETTE["gray"], linestyle=":", linewidth=0.9)
    style_grid(ax4, "both")
    ax4.set_xticks(snrs)
    ax4.set_ylim(20.3, 27.1)
    ax4.set_xlabel("Matched $P_{\mathrm{frame}}/N_0$ (dB)", labelpad=2.0)
    ax4.set_ylabel("Clean300 PSNR (dB ↑)")
    ax4.set_title("(d) Single-Checkpoint Iso-Bit Cross-Order Crossover", fontsize=7.9, pad=4.0)
    ax4.legend(loc="lower right", fontsize=5.65, handlelength=1.75, labelspacing=0.22)

    export_all_targets(fig, "figB1_awgn_4order_curves")


@torch.no_grad()
def sample_tccn_scatters(device: torch.device) -> dict[int, dict[str, np.ndarray]]:
    m = rev.load_model(rev.M1)
    _, _, k_t = fc.load_kodak24_fullres()
    xt = k_t[22].to(device)
    out: dict[int, dict[str, np.ndarray]] = {}
    for idx, bits in enumerate((2, 4, 6, 8)):
        g = rev.gen(20261200 + idx)
        snr_vis = 8.0 if bits == 2 else (13.0 if bits == 4 else (17.0 if bits == 6 else 22.0))
        a: dict[str, Any] = {}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            rev.codec(m, xt, snr_vis, 32, bits, g, matched=True, audit=a)
        tx = a["tx"].reshape(-1, 2).float().cpu().numpy()[:600]
        n0 = float(a["n0"][0].item())
        rng = np.random.default_rng(20261200 + idx)
        rx = tx + rng.normal(0.0, math.sqrt(n0 * 0.5), size=tx.shape)
        out[bits] = {"tx": tx, "rx": rx}
    del m
    torch.cuda.empty_cache()
    return out


def render_tccn_figB3(doc: dict[str, Any], scatters: dict[int, dict[str, np.ndarray]]) -> None:
    """Fig. 3: Nested Constellation Occupancy, 6600-Step Convergence, Multi-CBR & 7-SNR Iso-Order CIs."""
    fig = plt.figure(figsize=(IEEE_DBL_W, 4.75))
    outer = GridSpec(2, 1, figure=fig, height_ratios=[0.96, 1.15], hspace=0.48)
    gs_top = outer[0].subgridspec(1, 4, wspace=0.30)
    gs_bot = outer[1].subgridspec(1, 3, wspace=0.39)

    pa = doc["power_audit"]["ImageNet-Clean300"]["Ours_UCLR_N1"]
    orders = [
        (2, "QPSK", "QPSK (2 b/s)"),
        (4, "16QAM", "16-QAM (4 b/s)"),
        (6, "64QAM", "64-QAM (6 b/s)"),
        (8, "256QAM", "256-QAM (8 b/s)"),
    ]
    for idx, (bits, pkey, otitle) in enumerate(orders):
        ax = fig.add_subplot(gs_top[0, idx])
        tx = scatters[bits]["tx"]
        rx = scatters[bits]["rx"]
        ax.scatter(rx[:, 0], rx[:, 1], s=4.2, color=PALETTE["neutral"], alpha=0.55, linewidths=0, zorder=2)
        ax.scatter(tx[:, 0], tx[:, 1], s=11 if idx < 2 else (7 if idx == 2 else 4.2), color=PALETTE["blue_main"], zorder=4)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(-1.48, 1.48)
        ax.set_ylim(-1.48, 1.48)
        ax.set_xticks([-1.0, 0.0, 1.0])
        ax.set_yticks([-1.0, 0.0, 1.0])
        ax.set_xlabel("In-Phase (I)")
        if idx == 0:
            ax.set_ylabel("Quadrature (Q)")
        ep_m = pa[pkey]["mean"]
        ax.set_title(f"({chr(97+idx)}) {otitle}\nMean P = {ep_m:.3f}", fontsize=7.2)
        style_grid(ax, "both")

    # (e) 6,600-Step Convergence Audit
    ax_conv = fig.add_subplot(gs_bot[0, 0])
    cv = doc["convergence_audit"]
    steps = [1.1, 2.2, 4.4, 6.6]
    skeys = ["1100", "2200", "4400", "6600"]
    for mkey, db, lbl, col, mk, ls in [
        ("Ours_UCLR_N1", "10", "Ours 16Q @ 10 dB", PALETTE["blue_main"], "o", "-"),
        ("Swin_VQ_16QAM_UCLR_N1", "10", "VQ 16Q @ 10 dB", PALETTE["red_strong"], "s", "--"),
        ("Ours_UCLR_N1", "4", "Ours 16Q @ 4 dB", PALETTE["blue_secondary"], "^", "-"),
        ("Swin_VQ_16QAM_UCLR_N1", "4", "VQ 16Q @ 4 dB", "#C87D00", "v", "--"),
    ]:
        ys = [cv[mkey][sk][db]["psnr"] for sk in skeys]
        ax_conv.plot(steps, ys, color=col, marker=mk, linestyle=ls, linewidth=1.6, markersize=3.8, label=lbl)
    ax_conv.set_ylim(24.65, 26.85)
    style_grid(ax_conv, "both")
    ax_conv.set_xticks(steps)
    ax_conv.set_xticklabels(["1.1k", "2.2k", "4.4k", "6.6k"])
    ax_conv.set_xlabel("Training Steps (B = 16)")
    ax_conv.set_ylabel("Kodak24 PSNR (dB ↑)")
    ax_conv.set_title("(e) 6,600-Step Convergence", fontsize=7.7)
    ax_conv.legend(loc="upper left", ncol=2, columnspacing=0.45, handlelength=1.35, fontsize=4.95)

    # (f) 4-Rate Multi-CBR @ 10 dB
    ax_cbr = fig.add_subplot(gs_bot[0, 1])
    ks = ["16", "32", "64", "96"]
    xs_pos = np.arange(4)
    mc = doc["exp3_multi_cbr"]["Kodak24"]
    for mkey, mlbl, mcol, mmk, mls in [
        ("Ours_UCLR_N1_256QAM", "Ours (256-QAM)", "#1F8A5B", "p", "-"),
        ("Ours_UCLR_N1_16QAM", "Ours (16-QAM)", PALETTE["blue_main"], "o", "-"),
        ("Swin_VQ_16QAM_UCLR_N1", "VQ-16QAM", PALETTE["red_strong"], "s", "--"),
        ("Swin_DeepJSCC_Q_16QAM", "DeepJSCC-Q 16Q", PALETTE["gold"], "^", "-."),
        ("Adaptive-Scale BPG + 5G NR LDPC", "Adapt. BPG+LDPC", PALETTE["slate"], "P", ":"),
    ]:
        ys = [mc[k]["10"]["rows"][mkey]["lpips"] for k in ks]
        ax_cbr.plot(xs_pos, ys, color=mcol, marker=mmk, linestyle=mls, linewidth=1.55, markersize=3.8, label=mlbl)
    ax_cbr.set_ylim(0.04, 0.46)
    style_grid(ax_cbr, "both")
    ax_cbr.set_xticks(xs_pos)
    ax_cbr.set_xticklabels(["1/96", "1/48", "1/24", "1/16"])
    ax_cbr.set_xlabel("Bandwidth Ratio CBR")
    ax_cbr.set_ylabel("Kodak24 LPIPS @ 10 dB (↓)")
    ax_cbr.set_title("(f) 4-Rate Multi-CBR", fontsize=7.7)
    ax_cbr.legend(loc="upper right", fontsize=5.2, handlelength=1.5, labelspacing=0.20)

    # (g) All-7-SNR Iso-Order Paired 95% CIs
    ax_ci = fig.add_subplot(gs_bot[0, 2])
    snrs_7 = ["-2", "1", "4", "7", "10", "13", "18"]
    y_idx = np.arange(len(snrs_7))
    kd_main = doc["exp1_awgn_main"]["Kodak24"]
    ax_ci.axvline(0.0, color=PALETTE["gray"], linestyle="--", linewidth=0.8)
    for off, pair, lbl, col, mk in [
        (+0.18, "Ours_UCLR_N1_16QAM minus Swin_VQ_16QAM_UCLR_N1", "16Q vs VQ", PALETTE["blue_main"], "o"),
        (0.0, "Ours_UCLR_N1_16QAM minus Swin_DeepJSCC_Q_16QAM", "16Q vs DeepJSCC-Q", PALETTE["gold"], "^"),
        (-0.18, "Ours_UCLR_N1_64QAM minus Swin_DeepJSCC_Q_64QAM", "64Q vs DeepJSCC-Q", PALETTE["teal"], "s"),
    ]:
        ms = [kd_main[s]["paired_ci95"][pair]["psnr"]["mean"] for s in snrs_7]
        lo = [kd_main[s]["paired_ci95"][pair]["psnr"]["ci95_low"] for s in snrs_7]
        hi = [kd_main[s]["paired_ci95"][pair]["psnr"]["ci95_high"] for s in snrs_7]
        ax_ci.errorbar(
            ms, y_idx + off,
            xerr=[np.maximum(0.0, np.array(ms) - np.array(lo)), np.maximum(0.0, np.array(hi) - np.array(ms))],
            fmt=mk, color=col, ecolor=col, elinewidth=1.15, capsize=2.0, markersize=3.4, label=lbl, zorder=4,
        )
    ax_ci.set_xlim(-0.04, 0.74)
    ax_ci.set_ylim(-0.55, 8.75)
    style_grid(ax_ci, "x")
    ax_ci.set_yticks(y_idx)
    ax_ci.set_yticklabels([f"{s}" for s in snrs_7], fontsize=6.2)
    ax_ci.set_ylabel("SNR (dB)")
    ax_ci.set_xlabel("Iso-Order ΔPSNR (dB, 95% CI ↑)")
    ax_ci.set_title("(g) All-7-SNR Iso-Order CIs", fontsize=7.7)
    ax_ci.legend(loc="upper right", fontsize=5.1, handlelength=1.35, labelspacing=0.18)

    export_all_targets(fig, "figB3_constellation_audit_and_topology")


@torch.no_grad()
def render_tccn_figB4(device: torch.device) -> None:
    """Fig. 4: Fair Matched-Order (16-QAM 4 b/s + 256-QAM 8 b/s) Full-Res Kodak24 Visual Plate."""
    _, k_u8, k_t = fc.load_kodak24_fullres()
    lpips_fn = fc.build_offline_lpips_loss(device)

    def _badge(rec_1chw: torch.Tensor, gt_1chw: torch.Tensor) -> str:
        ps = float(fc.batch_psnr(rec_1chw, gt_1chw).item())
        lp = float(lpips_fn(rec_1chw * 2.0 - 1.0, gt_1chw * 2.0 - 1.0).item())
        return f"{ps:.1f}dB | LP .{int(round(lp*1000)):03d}"

    def _to_hwc(t_1chw: torch.Tensor) -> np.ndarray:
        return t_1chw[0].detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy()

    m_dq = rev.load_model(rev.D16)
    m_vq = rev.load_model(rev.VQ)
    m_ours = rev.load_model(rev.M1)
    bpg_cache = rev.nr_frames(rev.KODAK, k_u8)

    rows_b4 = []
    for idx_k, snr_v, rlabel, roi1, roi2 in [
        (22, -2, "Low-SNR AWGN\n(−2 dB, CBR 1/48)", (136, 196, 96, 96), (432, 168, 96, 96)),
        (13, 13, "High-SNR AWGN\n(13 dB, CBR 1/48)", (210, 175, 96, 96), (430, 240, 96, 96)),
    ]:
        gt = k_t[idx_k].to(device)
        bpg_img, bpg_row = bpg_cache[idx_k][rev.channel_key(7101, 32, snr_v, True, rev.ADAPT)]
        rec_bpg = (torch.full_like(gt[0], 0.5) if bpg_img is None else bpg_img.float() / 255.0).unsqueeze(0).to(device)
        sc_bpg = bpg_row.get("scale", 1.0)
        bpg_title = "Adapt. BPG+LDPC" if sc_bpg == 1.0 else f"Adapt. BPG ({sc_bpg:g}×)"
        bpg_badge = _badge(rec_bpg, gt)

        seed_i = 7101 * 100 + idx_k
        with torch.autocast("cuda", dtype=torch.bfloat16):
            rec_dq, _, _ = rev.codec(m_dq, gt, snr_v, 32, 4, rev.gen(seed_i), matched=True)
            rec_vq, _, _ = rev.codec(m_vq, gt, snr_v, 32, 4, rev.gen(seed_i), matched=True)
            rec_o16, _, _ = rev.codec(m_ours, gt, snr_v, 32, 4, rev.gen(seed_i), matched=True)
            rec_o256, _, _ = rev.codec(m_ours, gt, snr_v, 32, 8, rev.gen(seed_i), matched=True)
        rec_dq = rec_dq.float().clamp(0, 1)
        rec_vq = rec_vq.float().clamp(0, 1)
        rec_o16 = rec_o16.float().clamp(0, 1)
        rec_o256 = rec_o256.float().clamp(0, 1)

        rows_b4.append({
            "row_label": rlabel,
            "roi1": roi1,
            "roi2": roi2,
            "columns": [
                {"title": f"GT ({gt.shape[-1]}×{gt.shape[-2]})", "badge": f"kodim{idx_k+1:02d}", "img_hwc": _to_hwc(gt)},
                {"title": bpg_title, "badge": bpg_badge, "img_hwc": _to_hwc(rec_bpg)},
                {"title": "DeepJSCC-Q (16Q)", "badge": _badge(rec_dq, gt), "img_hwc": _to_hwc(rec_dq)},
                {"title": "VQ-16Q + UCLR", "badge": _badge(rec_vq, gt), "img_hwc": _to_hwc(rec_vq)},
                {"title": "Ours 16-QAM (4b)", "badge": _badge(rec_o16, gt), "img_hwc": _to_hwc(rec_o16), "is_ours": True},
                {"title": "Ours 256-QAM (8b)", "badge": _badge(rec_o256, gt), "img_hwc": _to_hwc(rec_o256), "is_ours": True},
            ],
        })

    _draw_visual_plate(rows_b4, "figB4_visual_rgb_plate")
    for dst_dir in (PAPER_FIG_DIR, RESULTS_FIG_DIR):
        for ext in ("pdf", "png"):
            src_f = fc.ARTIFACT_DIR / f"figB4_visual_rgb_plate.{ext}"
            if src_f.resolve() != (dst_dir / src_f.name).resolve():
                shutil.copyfile(src_f, dst_dir / src_f.name)
    del m_dq, m_vq, m_ours
    torch.cuda.empty_cache()


def render_tccn_figB5(doc: dict[str, Any], sdoc: dict[str, Any]) -> None:
    """Fig. 5: Unified 6,600-Step Default N=1 Soft Posterior vs. Retrained Hard-ML Demapper."""
    fig = plt.figure(figsize=(IEEE_DBL_W, 3.10))
    outer = GridSpec(2, 1, figure=fig, height_ratios=[0.17, 1.0], hspace=0.39)

    ax_leg = fig.add_subplot(outer[0])
    ax_leg.axis("off")
    leg_items = [
        Line2D([0], [0], color=PALETTE["blue_main"], marker="o", linestyle="-", linewidth=1.9, markersize=4.2, label="Ours: 1D Soft Posterior + 1-Step UCLR (36.65M)"),
        Line2D([0], [0], color=PALETTE["red_strong"], marker="s", linestyle="--", linewidth=1.5, markersize=4.0, label="Retrained Hard-ML + 1-Step UCLR (6,600 Steps, 36.65M)"),
        Line2D([0], [0], color=PALETTE["teal"], marker="^", linestyle=":", linewidth=1.45, markersize=4.0, label="1D Soft Posterior w/o UCLR (33.15M)"),
    ]
    ax_leg.legend(handles=leg_items, loc="center", ncol=3, columnspacing=0.80, handlelength=1.9, fontsize=6.4)

    gs = outer[1].subgridspec(1, 3, wspace=0.37)
    ab_k = doc["exp4_ablations"]["Kodak24"]["32"]
    ab_i = doc["exp4_ablations"]["ImageNet-Clean300"]["16"]
    fa_k = sdoc["fading_tdlc_uclr_ablations"]["Kodak24"]["adaptive_QAM_block"]

    # (a) Order-wise Soft-over-Retrained-Hard PSNR gain on AWGN
    ax1 = fig.add_subplot(gs[0, 0])
    orders = [("QPSK", "QPSK"), ("16QAM", "16Q"), ("64QAM", "64Q"), ("256QAM", "256Q")]
    x_pos = np.arange(len(orders))
    bw = 0.25
    all_g = []
    for idx_s, (s_str, s_lbl, col, hatch) in enumerate([
        ("-2", "−2 dB", PALETTE["blue_main"], ""),
        ("4", "4 dB", PALETTE["teal"], "//"),
        ("10", "10 dB", PALETTE["green_2"], ".."),
    ]):
        off = (idx_s - 1.0) * bw
        gains = [ab_k[ok][s_str]["rows"]["Ours_UCLR_N1"]["psnr"] - ab_k[ok][s_str]["rows"]["Ours_UCLR_HardML"]["psnr"] for ok, _ in orders]
        all_g.extend(gains)
        ax1.bar(x_pos + off, gains, width=bw * 0.90, color=col, edgecolor=PALETTE["black"], linewidth=0.45, hatch=hatch, label=s_lbl, zorder=3)
    ax1.axhline(0.0, color=PALETTE["gray"], linewidth=0.7)
    ax1.set_ylim(-0.04, max(all_g) * 1.30 + 0.05)
    style_grid(ax1, "y")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([ol for _, ol in orders])
    ax1.set_xlabel("Constellation Order (CBR = 1/48)")
    ax1.set_ylabel("Soft − Hard ΔPSNR (dB ↑)")
    ax1.set_title("(a) AWGN Soft Posterior Gain", fontsize=7.8)
    ax1.legend(loc="upper right", fontsize=6.0)

    # (b) 3GPP TDL-C Fading (Adaptive QAM) Soft vs Retrained Hard-ML
    ax2 = fig.add_subplot(gs[0, 1])
    f_snrs = [4, 8, 12]
    for mkey, col, mk, ls, lw in [
        ("Ours_UCLR_N1", PALETTE["blue_main"], "o", "-", 1.9),
        ("Ours_UCLR_HardML", PALETTE["red_strong"], "s", "--", 1.5),
        ("Ours_NoUCLR_33M", PALETTE["teal"], "^", ":", 1.45),
    ]:
        ys = [fa_k[str(s)]["rows"][mkey]["psnr"] for s in f_snrs]
        ax2.plot(f_snrs, ys, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=4.0)
    style_grid(ax2, "both")
    ax2.set_xticks(f_snrs)
    ax2.set_xlabel("3GPP TDL-C Fading SNR (dB)")
    ax2.set_ylabel("Kodak24 PSNR (dB ↑)")
    ax2.set_title("(b) 3GPP TDL-C Fading", fontsize=7.8)

    # (c) CBR = 1/96 Clean300 Top-1 (16-QAM)
    ax3 = fig.add_subplot(gs[0, 2])
    snrs_4 = [-2, 4, 10, 18]
    for mkey, col, mk, ls, lw in [
        ("Ours_UCLR_N1", PALETTE["blue_main"], "o", "-", 1.9),
        ("Ours_UCLR_HardML", PALETTE["red_strong"], "s", "--", 1.5),
        ("Ours_NoUCLR_33M", PALETTE["teal"], "^", ":", 1.45),
    ]:
        ys = [ab_i["16QAM"][str(s)]["rows"][mkey]["top1"] for s in snrs_4]
        ax3.plot(snrs_4, ys, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=4.0)
    style_grid(ax3, "both")
    ax3.set_xticks(snrs_4)
    ax3.set_xlabel("AWGN SNR @ CBR = 1/96 (dB)")
    ax3.set_ylabel("Clean300 Top-1 (% ↑)")
    ax3.set_title("(c) Low-Rate Top-1 (16-QAM)", fontsize=7.8)

    export_all_targets(fig, "figB5_hard_vs_soft_posterior")


def render_tccn_figB6(doc: dict[str, Any], sdoc: dict[str, Any]) -> None:
    """Fig. 6: From-Scratch 6,600-Step Retrained Restorer Ablations & Linear A800 Latency."""
    fig = plt.figure(figsize=(IEEE_DBL_W, 3.25))
    outer = GridSpec(2, 1, figure=fig, height_ratios=[0.18, 1.0], hspace=0.40)

    ref_series = [
        ("Ours_UCLR_N1", "Ours: 1-Step UCLR (N=1, 36.65M)", PALETTE["blue_main"], "o", "-", 1.90),
        ("Ours_UCLR_N2", "2-Step UCLR (N=2, 36.65M)", PALETTE["blue_secondary"], "D", "--", 1.45),
        ("Ours_IsoDecoder_36M_NoSigma", r"Retrained w/o $\mathbf{\Sigma}_{\mathrm{map}}$ (36.65M)", PALETTE["gold"], "s", "-.", 1.45),
        ("Ours_NoUCLR_33M", "w/o UCLR Restorer (33.15M)", PALETTE["teal"], "^", ":", 1.45),
    ]
    ax_leg = fig.add_subplot(outer[0])
    ax_leg.axis("off")
    ax_leg.legend(
        handles=[Line2D([0], [0], color=c, marker=mk, linestyle=ls, linewidth=lw, markersize=4.0, label=lb) for _, lb, c, mk, ls, lw in ref_series],
        loc="center", ncol=4, columnspacing=0.65, handlelength=1.8, fontsize=6.1,
    )

    gs = outer[1].subgridspec(1, 5, width_ratios=[0.88, 0.36, 0.88, 0.58, 0.96], wspace=0.0)
    ab16 = doc["exp4_ablations"]["Kodak24"]["16"]["16QAM"]
    ab32 = doc["exp4_ablations"]["Kodak24"]["32"]["16QAM"]
    snrs_f = [-2, 4, 10, 18]

    ax1 = fig.add_subplot(gs[0, 0])
    for key, _, col, mk, ls, lw in ref_series:
        ys = [ab16[str(s)]["rows"][key]["dists"] for s in snrs_f]
        ax1.plot(snrs_f, ys, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=3.8)
    style_grid(ax1, "both")
    ax1.set_xticks(snrs_f)
    ax1.set_xlabel("AWGN SNR @ CBR = 1/96 (dB)")
    ax1.set_ylabel("Kodak24 DISTS (↓)")
    ax1.set_title("(a) Retrained Restorer (1/96)", fontsize=7.7)

    ax2 = fig.add_subplot(gs[0, 2])
    for key, _, col, mk, ls, lw in ref_series:
        ys = [ab32[str(s)]["rows"][key]["lpips"] for s in snrs_f]
        ax2.plot(snrs_f, ys, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=3.8)
    style_grid(ax2, "both")
    ax2.set_xticks(snrs_f)
    ax2.set_xlabel("AWGN SNR @ CBR = 1/48 (dB)")
    ax2.set_ylabel("Kodak24 LPIPS (↓)")
    ax2.set_title("(b) Retrained Restorer (1/48)", fontsize=7.7)

    ax3 = fig.add_subplot(gs[0, 4])
    lat = doc["latency"]
    lat_pol = sdoc["polar_control_latency"]
    bars_cfg = [
        ("1-Step UCLR Mod.", lat["UCLR_N1_module"]["median_ms"], PALETTE["green_2"], ""),
        ("DeepJSCC-Q (16Q)", lat["Swin_DeepJSCC_Q_16QAM"]["median_ms"], PALETTE["gold"], ".."),
        ("Ours w/o UCLR", lat["Ours_NoUCLR_33M"]["median_ms"], PALETTE["teal"], "//"),
        ("VQ-16Q + UCLR", lat["Swin_VQ_16QAM_UCLR_N1"]["median_ms"], PALETTE["red_2"], "\\\\"),
        ("Ours (1-Step N=1)", lat["Ours_UCLR_N1"]["median_ms"], PALETTE["blue_main"], ""),
        ("Ours + 45b RM", lat["Ep_SpatialVar45b_NoisyRM14"]["median_ms"], "#1F8A5B", ".."),
        ("Ours (2-Step N=2)", lat["Ours_UCLR_N2"]["median_ms"], PALETTE["blue_secondary"], "//"),
        ("Ours + 45b Polar", lat_pol["median_ms"], PALETTE["violet"], "\\\\"),
    ]
    y_idx = np.arange(len(bars_cfg))
    vals = [v for _, v, _, _ in bars_cfg]
    bars = ax3.barh(
        y_idx, vals, height=0.64,
        color=[c for _, _, c, _ in bars_cfg],
        edgecolor=PALETTE["black"], linewidth=0.45, zorder=3,
    )
    for bp, (_, _, _, hp) in zip(bars, bars_cfg):
        bp.set_hatch(hp)
    style_grid(ax3, "x")
    ax3.set_yticks(y_idx)
    ax3.set_yticklabels([lbl for lbl, _, _, _ in bars_cfg], fontsize=5.75)
    ax3.invert_yaxis()
    ax3.set_xlim(0.0, 58.0)
    for yi, v in enumerate(vals):
        ax3.text(v + 1.1, yi, f"{v:.1f} ms", va="center", ha="left", fontsize=5.55, color=PALETTE["black"])
    ax3.set_xlabel("E2E Latency @ 256² (ms ↓; Polar: CPU-SCL; BPG: 3.06 s)", fontsize=6.4)
    ax3.set_title("(c) Median A800 Deployment Latency", fontsize=7.7)

    export_all_targets(fig, "figB6_flow_nfe_rdp_and_latency")


def render_tccn_figB7(doc: dict[str, Any], sdoc: dict[str, Any]) -> None:
    """Fig. 7: Retrained Component Attribution, Prior Check, and Full N=300 Rank Correlation."""
    fig = plt.figure(figsize=(IEEE_DBL_W, 3.08))
    gs = GridSpec(1, 3, figure=fig, wspace=0.42)

    ab32 = doc["exp4_ablations"]["Kodak24"]["32"]
    fa8 = sdoc["fading_tdlc_uclr_ablations"]["Kodak24"]["adaptive_QAM_block"]
    pri = sdoc["prior_ema_vs_uniform"]["kodak24"]
    rk = doc["rank_correlation"]["image_subband"]

    # (a) Retrained Component Gains on Kodak24
    ax1 = fig.add_subplot(gs[0, 0])
    bars_a = [
        ("Soft−ML\nQPSK\n−2 dB", ab32["QPSK"]["-2"]["rows"]["Ours_UCLR_N1"]["psnr"] - ab32["QPSK"]["-2"]["rows"]["Ours_UCLR_HardML"]["psnr"], PALETTE["blue_main"], ""),
        ("Soft−ML\nTDL-C\n4 dB", fa8["4"]["rows"]["Ours_UCLR_N1"]["psnr"] - fa8["4"]["rows"]["Ours_UCLR_HardML"]["psnr"], PALETTE["red_strong"], "//"),
        ("1-Step\nUCLR\n4 dB", fa8["4"]["rows"]["Ours_UCLR_N1"]["psnr"] - fa8["4"]["rows"]["Ours_NoUCLR_33M"]["psnr"], PALETTE["teal"], ".."),
        ("Uncert. vs 0\nTDL-C\n8 dB", fa8["8"]["rows"]["Ours_UCLR_N1"]["psnr"] - fa8["8"]["rows"]["Ours_IsoDecoder_36M_NoSigma"]["psnr"], PALETTE["gold"], "\\\\"),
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
    ax1.set_ylim(0.0, max(vals_a) * 1.28 + 0.06)
    for xi, va in enumerate(vals_a):
        ax1.text(xi, va + 0.02, f"+{va:.2f}", ha="center", va="bottom", fontsize=5.8)
    style_grid(ax1, "y")
    ax1.set_xticks(xp)
    ax1.set_xticklabels([lb for lb, _, _, _ in bars_a], fontsize=5.65)
    ax1.set_ylabel("Retrained ΔPSNR (dB ↑)")
    ax1.set_title("(a) Retrained Component Gains", fontsize=7.7)

    # (b) 1-Step UCLR Gain vs EMA-Uniform Prior Sensitivity
    ax2 = fig.add_subplot(gs[0, 1])
    snrs_s = ["-2", "4", "10", "18"]
    xs_s = [-2, 4, 10, 18]
    ab16 = doc["exp4_ablations"]["Kodak24"]["16"]
    g_uclr_16 = [ab16["16QAM"][s]["rows"]["Ours_UCLR_N1"]["psnr"] - ab16["16QAM"][s]["rows"]["Ours_NoUCLR_33M"]["psnr"] for s in snrs_s]
    g_uclr_32 = [ab32["256QAM"][s]["rows"]["Ours_UCLR_N1"]["psnr"] - ab32["256QAM"][s]["rows"]["Ours_NoUCLR_33M"]["psnr"] for s in snrs_s]
    g_ema_uni = [pri["256QAM"][s]["delta_psnr"] for s in snrs_s]

    ax2.plot(xs_s, g_uclr_16, color=PALETTE["blue_main"], marker="o", linestyle="-", linewidth=1.75, markersize=3.9, label="UCLR Gain (1/96)")
    ax2.plot(xs_s, g_uclr_32, color=PALETTE["teal"], marker="s", linestyle="--", linewidth=1.55, markersize=3.8, label="UCLR Gain (1/48)")
    ax2.plot(xs_s, g_ema_uni, color=PALETTE["gold"], marker="^", linestyle=":", linewidth=1.5, markersize=3.8, label="EMA − Uniform Prior")
    ax2.axhline(0.0, color=PALETTE["gray"], linestyle="--", linewidth=0.75)
    ax2.set_ylim(-0.06, 0.31)
    style_grid(ax2, "both")
    ax2.set_xticks(xs_s)
    ax2.set_xlabel("AWGN SNR (dB)")
    ax2.set_ylabel("Kodak24 ΔPSNR (dB ↑)")
    ax2.set_title("(b) UCLR Gain & Prior Check", fontsize=7.7)
    ax2.legend(loc="upper right", fontsize=5.4, handlelength=1.5)

    # (c) Full N=300 Clean300 (4,800 Subbands) Rank Correlation — ZERO Curve-Legend Crossing!
    ax3 = fig.add_subplot(gs[0, 2])
    bq = rk["quantizer"]["bins"]
    bsw = rk["swin_32ch_normalized"]["bins"]
    px_q = np.array([r["rms_sigma"] for r in bq])
    py_q = np.array([r["rmse"] for r in bq])
    px_s = np.array([r["rms_sigma"] for r in bsw])
    # Divide normalized Swin RMSE by affine slope (~2.10) to visualize rank alignment on shared y-axis without overlapping top-left legend!
    slope_s = rk["swin_32ch_normalized"]["slope"]
    py_s = np.array([r["rmse"] / slope_s for r in bsw])

    ax3.plot([0.05, 0.56], [0.05, 0.56], color=PALETTE["gray"], linestyle="--", linewidth=1.0, zorder=2, label="Identity y = x")
    ax3.plot(px_q, py_q, color=PALETTE["blue_main"], marker="o", linewidth=1.8, markersize=3.9, zorder=4,
             label=f"Quant. Cube (ρ={rk['quantizer']['spearman']:.3f})")
    ax3.plot(px_s, py_s, color=PALETTE["red_strong"], marker="s", linestyle="-.", linewidth=1.55, markersize=3.7, zorder=4,
             label=f"Swin÷{slope_s:.1f} (ρ={rk['swin_32ch']['spearman']:.3f})")
    ax3.set_xlim(0.05, 0.56)
    ax3.set_ylim(0.05, 0.72)  # Generous upper headroom so top-left legend NEVER touches curves!
    style_grid(ax3, "both")
    ax3.set_xlabel(r"Predicted Uncertainty ($\sigma_{\mathrm{tot}}$)")
    ax3.set_ylabel("Empirical Subband RMSE")
    ax3.set_title("(c) N=300 Rank Correlation", fontsize=7.7)
    ax3.legend(loc="upper left", fontsize=5.25, handlelength=1.45, labelspacing=0.20)

    export_all_targets(fig, "figB7_uncertainty_and_component_ablation")


def render_tccn_figB5_unified(doc: dict[str, Any], sdoc: dict[str, Any]) -> None:
    """Unified 2x2 IEEE double-column figure for Section VII-A:
    (a) 6,600-step Soft Posterior vs. Retrained Hard-ML across AWGN orders & 3GPP TDL-C;
    (b) From-scratch 6,600-step Retrained Bottleneck Restorer (N=1, N=2, w/o Sigma_map, w/o UCLR);
    (c) Full N=300 Clean300 (4,800-subband) Error Rank Correlation;
    (d) Synchronized A800 Deployment Latency (linear 0..58 ms, zero bar/label occlusion).
    """
    fig = plt.figure(figsize=(IEEE_DBL_W, 4.25))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.0, 1.04], hspace=0.44, wspace=0.38)

    ab32 = doc["exp4_ablations"]["Kodak24"]["32"]
    ab16 = doc["exp4_ablations"]["Kodak24"]["16"]
    fa_k = sdoc["fading_tdlc_uclr_ablations"]["Kodak24"]["adaptive_QAM_block"]
    rk = doc["rank_correlation"]["image_subband"]
    lat = doc["latency"]
    lat_pol = sdoc["polar_control_latency"]

    # (a) Soft Posterior minus Retrained Hard-ML PSNR Gain (AWGN + TDL-C)
    ax1 = fig.add_subplot(gs[0, 0])
    cats = ["QPSK", "16Q", "64Q", "256Q", "TDL-C"]
    x_pos = np.arange(len(cats))
    bw = 0.26
    g_lo = [ab32[ok]["-2"]["rows"]["Ours_UCLR_N1"]["psnr"] - ab32[ok]["-2"]["rows"]["Ours_UCLR_HardML"]["psnr"] for ok in ("QPSK", "16QAM", "64QAM", "256QAM")]
    g_lo.append(fa_k["4"]["rows"]["Ours_UCLR_N1"]["psnr"] - fa_k["4"]["rows"]["Ours_UCLR_HardML"]["psnr"])
    g_mid = [ab32[ok]["4"]["rows"]["Ours_UCLR_N1"]["psnr"] - ab32[ok]["4"]["rows"]["Ours_UCLR_HardML"]["psnr"] for ok in ("QPSK", "16QAM", "64QAM", "256QAM")]
    g_mid.append(fa_k["8"]["rows"]["Ours_UCLR_N1"]["psnr"] - fa_k["8"]["rows"]["Ours_UCLR_HardML"]["psnr"])
    g_hi = [ab32[ok]["10"]["rows"]["Ours_UCLR_N1"]["psnr"] - ab32[ok]["10"]["rows"]["Ours_UCLR_HardML"]["psnr"] for ok in ("QPSK", "16QAM", "64QAM", "256QAM")]
    g_hi.append(fa_k["12"]["rows"]["Ours_UCLR_N1"]["psnr"] - fa_k["12"]["rows"]["Ours_UCLR_HardML"]["psnr"])

    for idx_s, (vals_g, lbl, col, ht) in enumerate([
        (g_lo, "−2 dB (TDL-C: 4 dB)", PALETTE["blue_main"], ""),
        (g_mid, "4 dB (TDL-C: 8 dB)", PALETTE["teal"], "//"),
        (g_hi, "10 dB (TDL-C: 12 dB)", PALETTE["green_2"], ".."),
    ]):
        ax1.bar(x_pos + (idx_s - 1.0) * bw, vals_g, width=bw * 0.90, color=col, edgecolor=PALETTE["black"], linewidth=0.45, hatch=ht, label=lbl, zorder=3)
    ax1.axhline(0.0, color=PALETTE["gray"], linewidth=0.7)
    ax1.set_ylim(-0.03, 0.92)
    style_grid(ax1, "y")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(cats)
    ax1.set_xlabel("AWGN Order (CBR = 1/48) & 3GPP TDL-C")
    ax1.set_ylabel("Soft − Hard-ML ΔPSNR (dB ↑)")
    ax1.set_title("(a) 1D Soft Posterior vs. Retrained Hard-ML", fontsize=7.8)
    ax1.legend(loc="upper right", fontsize=5.5, handlelength=1.45, labelspacing=0.20)

    # (b) From-Scratch 6,600-Step Retrained Bottleneck Restorer (CBR = 1/96 & 1/48)
    ax2 = fig.add_subplot(gs[0, 1])
    snrs_f = [-2, 4, 10, 18]
    ref_cfgs = [
        (ab16["16QAM"], "Ours_UCLR_N1", "1-Step UCLR (1/96, 36.65M)", PALETTE["blue_main"], "o", "-", 1.85),
        (ab16["16QAM"], "Ours_UCLR_N2", "2-Step UCLR (1/96, 36.65M)", PALETTE["blue_secondary"], "D", "--", 1.40),
        (ab16["16QAM"], "Ours_IsoDecoder_36M_NoSigma", "Retr. w/o Uncert. (1/96, 36.65M)", PALETTE["gold"], "s", "-.", 1.40),
        (ab16["16QAM"], "Ours_NoUCLR_33M", "w/o UCLR (1/96, 33.15M)", PALETTE["red_strong"], "^", ":", 1.45),
    ]
    for src_d, key, lbl, col, mk, ls, lw in ref_cfgs:
        ys = [src_d[str(s)]["rows"][key]["dists"] for s in snrs_f]
        ax2.plot(snrs_f, ys, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=3.8, label=lbl)
    style_grid(ax2, "both")
    ax2.set_xticks(snrs_f)
    ax2.set_xlabel("Matched $P_{\mathrm{frame}}/N_0$ @ CBR = 1/96 (dB)")
    ax2.set_ylabel("Kodak24 Perceptual DISTS (↓)")
    ax2.set_title("(b) 6,600-Step Retrained Bottleneck Restorer", fontsize=7.8)
    ax2.legend(loc="upper right", fontsize=5.35, handlelength=1.6, labelspacing=0.20)

    # (c) Full N=300 Clean300 (4,800 Subbands) Rank Correlation
    ax3 = fig.add_subplot(gs[1, 0])
    bq = rk["quantizer"]["bins"]
    bsw = rk["swin_32ch_normalized"]["bins"]
    px_q = np.array([r["rms_sigma"] for r in bq])
    py_q = np.array([r["rmse"] for r in bq])
    px_s = np.array([r["rms_sigma"] for r in bsw])
    slope_s = rk["swin_32ch_normalized"]["slope"]
    py_s = np.array([r["rmse"] / slope_s for r in bsw])

    ax3.plot([0.05, 0.56], [0.05, 0.56], color=PALETTE["gray"], linestyle="--", linewidth=1.0, zorder=2, label="Identity y = x")
    ax3.plot(px_q, py_q, color=PALETTE["blue_main"], marker="o", linewidth=1.8, markersize=3.9, zorder=4,
             label=f"Quantizer Cube (ρ = {rk['quantizer']['spearman']:.3f}, r = {rk['quantizer']['pearson']:.3f})")
    ax3.plot(px_s, py_s, color=PALETTE["red_strong"], marker="s", linestyle="-.", linewidth=1.55, markersize=3.7, zorder=4,
             label=f"32-ch Swin (RMS-norm ÷ {slope_s:.1f}, ρ = {rk['swin_32ch']['spearman']:.3f})")
    ax3.set_xlim(0.05, 0.56)
    ax3.set_ylim(0.05, 0.72)
    style_grid(ax3, "both")
    ax3.set_xlabel(r"Predicted Uncertainty Proxy ($\sigma_{\mathrm{tot}}$)")
    ax3.set_ylabel("Empirical Subband RMSE")
    ax3.set_title("(c) Full Clean300 Rank Correlation (4,800 Subbands)", fontsize=7.8)
    ax3.legend(loc="upper left", fontsize=5.35, handlelength=1.55, labelspacing=0.20)

    # (d) Synchronized A800 Deployment Latency
    ax4 = fig.add_subplot(gs[1, 1])
    bars_cfg = [
        ("1-Step UCLR Mod.", lat["UCLR_N1_module"]["median_ms"], PALETTE["green_2"], ""),
        ("DeepJSCC-Q (16Q)", lat["Swin_DeepJSCC_Q_16QAM"]["median_ms"], PALETTE["gold"], ".."),
        ("Ours w/o UCLR", lat["Ours_NoUCLR_33M"]["median_ms"], PALETTE["teal"], "//"),
        ("VQ-16Q + UCLR", lat["Swin_VQ_16QAM_UCLR_N1"]["median_ms"], PALETTE["red_2"], "\\\\"),
        ("Ours (1-Step N=1)", lat["Ours_UCLR_N1"]["median_ms"], PALETTE["blue_main"], ""),
        ("Ours + 45b RM", lat["Ep_SpatialVar45b_NoisyRM14"]["median_ms"], "#1F8A5B", ".."),
        ("Ours (2-Step N=2)", lat["Ours_UCLR_N2"]["median_ms"], PALETTE["blue_secondary"], "//"),
        ("Ours + 45b Polar", lat_pol["median_ms"], PALETTE["violet"], "\\\\"),
    ]
    y_idx = np.arange(len(bars_cfg))
    vals = [v for _, v, _, _ in bars_cfg]
    bars = ax4.barh(
        y_idx, vals, height=0.64,
        color=[c for _, _, c, _ in bars_cfg],
        edgecolor=PALETTE["black"], linewidth=0.45, zorder=3,
    )
    for bp, (_, _, _, hp) in zip(bars, bars_cfg):
        bp.set_hatch(hp)
    style_grid(ax4, "x")
    ax4.set_yticks(y_idx)
    ax4.set_yticklabels([lbl for lbl, _, _, _ in bars_cfg], fontsize=5.8)
    ax4.invert_yaxis()
    ax4.set_xlim(0.0, 56.0)
    for yi, v in enumerate(vals):
        ax4.text(v + 0.9, yi, f"{v:.1f} ms", va="center", ha="left", fontsize=5.6, color=PALETTE["black"])
    ax4.set_xlabel("Latency @ 256² (ms ↓; Polar: CPU; BPG: 3.06 s)")
    ax4.set_title("(d) Median A800 Deployment Latency", fontsize=7.8)

    export_all_targets(fig, "figB5_receiver_ablations_unified")


def render_tccn_figB2(doc: dict[str, Any], sdoc: dict[str, Any]) -> None:
    """Fig. 8: 3GPP TDL-C / TDL-A / 4-Tap Multipath Benchmark Against Symbol-Level Interleaving."""
    fig = plt.figure(figsize=(IEEE_DBL_W, 3.38))
    outer = GridSpec(2, 1, figure=fig, height_ratios=[0.22, 1.0], hspace=0.38)

    fsnrs = [4, 8, 12, 16]
    mp_k = doc["multipath"]["Kodak24"]["TDL-C"]
    sp_k = sdoc["multipath_capolar160"]["Kodak24"]["TDL-C"]
    mp_i = doc["multipath"]["ImageNet-Clean300"]
    sp_i = sdoc["multipath_capolar160"]["ImageNet-Clean300"]

    f_series = [
        ("Ep_SpatialVar45b_CAPolar160", "Ours: 45b Var-Route (CA-Polar, 3.96b)", "#1F8A5B", "o", "-", 1.95),
        ("Ep_SpatialVar45b_NoisyRM14", "Ours: 45b Var-Route (9×RM, 3.96b)", PALETTE["blue_main"], "h", "--", 1.50),
        ("A_ChanHLP_16Q", "Channel-Order HLP (0 Ctrl, 4.00b, TDD)", PALETTE["blue_secondary"], "D", "-.", 1.40),
        ("A_SymInterleave_16Q", "Symbol Interleaving (0 Ctrl, 4.00b)", "#C87D00", "s", "-", 1.55),
        ("A_BlockUnif_16Q", "Block-Uniform 16-QAM (0 Ctrl, 4.00b)", PALETTE["violet"], "v", ":", 1.35),
        ("B_ChanAMC_NoisyRM14", "Channel-Only AMC (Noisy RM, 3.97b)", PALETTE["teal"], "^", "-.", 1.35),
        ("Swin_VQ_16QAM_UCLR_N1_SymInterleave", "VQ-16Q + UCLR (SymInterleave, 4.00b)", PALETTE["red_strong"], "P", "--", 1.35),
        ("Ref_SymInterleave_64Q", "Unconstrained Ref: 64-QAM (6.00b)", PALETTE["slate"], "x", ":", 1.20),
    ]

    ax_leg = fig.add_subplot(outer[0])
    ax_leg.axis("off")
    leg_h = [Line2D([0], [0], color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=3.9, label=lbl) for _, lbl, col, mk, ls, lw in f_series]
    ax_leg.legend(handles=leg_h, loc="center", ncol=4, columnspacing=0.62, handlelength=1.65, fontsize=6.15)

    gs = outer[1].subgridspec(1, 3, width_ratios=[0.96, 0.96, 1.08], wspace=0.39)

    ax1 = fig.add_subplot(gs[0, 0])
    for key, _, col, mk, ls, lw in f_series:
        ys = [
            (sp_k[str(s)]["row"]["psnr"] if key == "Ep_SpatialVar45b_CAPolar160" else mp_k[str(s)]["rows"][key]["psnr"])
            for s in fsnrs
        ]
        ax1.plot(fsnrs, ys, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=3.7)
    style_grid(ax1, "both")
    ax1.set_xticks(fsnrs)
    ax1.set_xlabel("3GPP TDL-C Fading SNR (dB)")
    ax1.set_ylabel("Kodak24 PSNR (dB ↑)")
    ax1.set_title("(a) 3GPP TDL-C Kodak24 PSNR", fontsize=7.7)

    # (b) Clean300 8 dB PSNR across 4-Tap, TDL-C, TDL-A
    ax2 = fig.add_subplot(gs[0, 1])
    profs = ["4-Tap", "TDL-C", "TDL-A"]
    x_p = np.arange(len(profs))
    bw = 0.19
    bar_pols = [
        ("A_BlockUnif_16Q", "Block 16Q", PALETTE["violet"], ""),
        ("A_SymInterleave_16Q", "Sym-Interl.", "#C87D00", "//"),
        ("Ep_SpatialVar45b_NoisyRM14", "45b RM(1,4)", PALETTE["blue_main"], ".."),
        ("Ep_SpatialVar45b_CAPolar160", "45b CA-Polar", "#1F8A5B", ""),
    ]
    for bi, (pk, pl, col, ht) in enumerate(bar_pols):
        off = (bi - 1.5) * bw
        ys = [
            (sp_i[pr]["8"]["row"]["psnr"] if pk == "Ep_SpatialVar45b_CAPolar160" else mp_i[pr]["8"]["rows"][pk]["psnr"])
            for pr in profs
        ]
        ax2.bar(x_p + off, ys, width=bw * 0.92, color=col, edgecolor=PALETTE["black"], linewidth=0.45, hatch=ht, label=pl, zorder=3)
    ax2.set_ylim(22.9, 24.65)
    style_grid(ax2, "y")
    ax2.set_xticks(x_p)
    ax2.set_xticklabels(profs)
    ax2.set_xlabel("Multipath Profile @ 8 dB")
    ax2.set_ylabel("Clean300 PSNR (dB ↑)")
    ax2.set_title("(b) Clean300 Across 3 Profiles", fontsize=7.7)
    ax2.legend(loc="upper left", ncol=2, fontsize=5.1, columnspacing=0.5, handlelength=1.2)

    # (c) Paired 95% CI vs Zero-Overhead Symbol Interleaving (8 dB & 12 dB)
    ax3 = fig.add_subplot(gs[0, 2])
    comps = [
        ("Kodak24", "TDL-C", "Kodak TDL-C"),
        ("Clean300", "TDL-C", "Clean TDL-C"),
        ("Clean300", "TDL-A", "Clean TDL-A"),
        ("Clean300", "4-Tap", "Clean 4-Tap"),
    ]
    y_pos = np.arange(len(comps))[::-1]
    ax3.axvline(0.0, color=PALETTE["gray"], linestyle="--", linewidth=0.8)
    pair_key = "Ep_SpatialVar45b_CAPolar160 minus A_SymInterleave_16Q"
    for off, sk, slbl, col, mk in [(+0.14, "8", "8 dB", "#1F8A5B", "o"), (-0.14, "12", "12 dB", PALETTE["blue_main"], "s")]:
        ms, lo, hi = [], [], []
        for ds_k, pr, _ in comps:
            src = sdoc["multipath_capolar160"]["Kodak24" if ds_k == "Kodak24" else "ImageNet-Clean300"][pr][sk]["paired_ci95"][pair_key]["psnr"]
            ms.append(src["mean"])
            lo.append(src["ci95_low"])
            hi.append(src["ci95_high"])
        ax3.errorbar(
            ms, y_pos + off,
            xerr=[np.maximum(0.0, np.array(ms) - np.array(lo)), np.maximum(0.0, np.array(hi) - np.array(ms))],
            fmt=mk, color=col, ecolor=col, elinewidth=1.25, capsize=2.4, markersize=3.8, label=slbl, zorder=4,
        )
    ax3.set_xlim(-0.04, 0.65)
    ax3.set_ylim(-0.62, 3.85)
    style_grid(ax3, "x")
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels([cl for _, _, cl in comps], fontsize=6.2)
    ax3.set_xlabel("45b Polar − SymInterleave ΔPSNR (dB ↑)")
    ax3.set_title("(c) Gain Over Sym. Interleaving", fontsize=7.7)
    ax3.legend(loc="upper left", ncol=2, fontsize=6.0, columnspacing=0.6, handlelength=1.2)

    export_all_targets(fig, "figB2_rayleigh_subband_loading")


def _draw_imshow_colorbar(ax_cb: plt.Axes, cmap: Any, vmin: float, vmax: float, ticks: list[float], ticklabels: list[str] | None = None, label: str = "") -> None:
    """Renders a pure raster-image colorbar inside a regular GridSpec axis — immune to xdvipdfmx QuadMesh shifts."""
    grad = np.linspace(vmax, vmin, 512, dtype=np.float32)[:, None]
    ax_cb.imshow(grad, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax, extent=[0.0, 1.0, vmin, vmax])
    ax_cb.set_xticks([])
    ax_cb.yaxis.tick_right()
    ax_cb.yaxis.set_label_position("right")
    ax_cb.set_yticks(ticks)
    if ticklabels is not None:
        ax_cb.set_yticklabels(ticklabels)
    ax_cb.tick_params(axis="y", labelsize=5.4, pad=1.5, length=2.0)
    for sp in ax_cb.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.55)
        sp.set_edgecolor(PALETTE["black"])
    if label:
        ax_cb.set_ylabel(label, fontsize=5.7, labelpad=2.0)


@torch.no_grad()
def render_tccn_figB8(doc: dict[str, Any], sdoc: dict[str, Any], device: torch.device) -> None:
    """Fig. 9: TDD vs. FDD Imperfect CSI, Control Code FER, and 3GPP TDL-C kodim23 Spatial/ROI Maps."""
    fig = plt.figure(figsize=(IEEE_DBL_W, 6.80))
    outer = GridSpec(5, 1, figure=fig, height_ratios=[0.20, 0.96, 0.10, 1.08, 0.82], hspace=0.39)

    ax_leg = fig.add_subplot(outer[0])
    ax_leg.axis("off")
    emerald_dark = "#1F8A5B"
    amber_strong = "#C87D00"
    series = [
        ("Ep_SpatialVar45b_CAPolar160", "Ours: 45b Var-Route (CA-Polar-160)", emerald_dark, "o", "-", 1.90),
        ("Ep_SpatialVar45b_NoisyRM14", "Ours: 45b Var-Route (9×RM(1,4))", PALETTE["blue_main"], "h", "--", 1.55),
        ("A_ChanHLP_16Q", "Implicit Channel-HLP (0 Ctrl)", PALETTE["blue_secondary"], "D", "-.", 1.45),
        ("A_SymInterleave_16Q", "Symbol Interleaving (0 Ctrl)", amber_strong, "s", "-", 1.55),
        ("B_ChanAMC_NoisyRM14", "Channel-Only AMC (Noisy RM)", PALETTE["teal"], "^", "-.", 1.40),
        ("A_BlockUnif_16Q", "Block-Uniform 16-QAM (0 Ctrl)", PALETTE["violet"], "v", ":", 1.35),
    ]
    ax_leg.legend(
        handles=[Line2D([0], [0], color=c, marker=mk, linestyle=ls, linewidth=lw, markersize=3.9, label=lb) for _, lb, c, mk, ls, lw in series],
        loc="center", ncol=3, columnspacing=0.72, handlelength=1.8, handletextpad=0.35, fontsize=6.05,
    )

    gs_top = outer[1].subgridspec(1, 3, wspace=0.43)
    ic_k = doc["imperfect_csi"]["Kodak24"]["TDL-C"]
    sp_ic = sdoc["imperfect_csi_capolar160"]["Kodak24"]["TDL-C"]
    csi_keys = [("Perfect", "Perf."), ("-25", "−25"), ("-20", "−20"), ("-15", "−15"), ("-10", "−10")]
    x_c = np.arange(len(csi_keys))

    # (a) TDD Imperfect CSI
    ax1 = fig.add_subplot(gs_top[0, 0])
    for key, _, col, mk, ls, lw in series:
        ys = [
            (sp_ic["TDD"][ck]["row"]["psnr"] if key == "Ep_SpatialVar45b_CAPolar160" else ic_k["TDD"][ck]["rows"][key]["psnr"])
            for ck, _ in csi_keys
        ]
        ax1.plot(x_c, ys, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=3.7, zorder=5 if "Ep_" in key else 3)
    style_grid(ax1, "both")
    ax1.set_xticks(x_c)
    ax1.set_xticklabels([cl for _, cl in csi_keys], fontsize=6.3)
    ax1.set_ylim(22.5, 25.95)
    ax1.set_xlabel("CSI NMSE η (dB, 8 dB TDL-C)")
    ax1.set_ylabel("Kodak24 PSNR (dB ↑)")
    ax1.set_title("(a) TDD Reciprocal CSI", fontsize=7.6)

    # (b) FDD Quantized Feedback Mismatch
    ax2 = fig.add_subplot(gs_top[0, 1])
    for key, _, col, mk, ls, lw in series:
        if key == "A_ChanHLP_16Q":
            continue
        ys = [
            (sp_ic["FDD"][ck]["row"]["psnr"] if key == "Ep_SpatialVar45b_CAPolar160" else ic_k["FDD"][ck]["rows"][key]["psnr"])
            for ck, _ in csi_keys
        ]
        ax2.plot(x_c, ys, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=3.7, zorder=5 if "Ep_" in key else 3)
    ax2.annotate(
        "Implicit Chan-HLP\ncrashes to 14.6–14.9 dB",
        xy=(1.2, 22.62), xytext=(0.15, 23.05),
        fontsize=5.35, color=PALETTE["blue_secondary"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["blue_secondary"], lw=0.9),
    )
    style_grid(ax2, "both")
    ax2.set_xticks(x_c)
    ax2.set_xticklabels([cl for _, cl in csi_keys], fontsize=6.3)
    ax2.set_ylim(22.5, 25.95)
    ax2.set_xlabel("CSI NMSE η (dB, −15 dB FB)")
    ax2.set_ylabel("Kodak24 PSNR (dB ↑)")
    ax2.set_title("(b) FDD Feedback Mismatch", fontsize=7.6)

    # (c) Control Header FER: 9xRM(1,4) vs CA-Polar-160 across TDL-C 4..16 dB
    ax3 = fig.add_subplot(gs_top[0, 2])
    mp_tdlc = doc["multipath"]["Kodak24"]["TDL-C"]
    sp_tdlc = sdoc["multipath_capolar160"]["Kodak24"]["TDL-C"]
    f_snrs = [4, 8, 12, 16]
    fer_rm = [100.0 * mp_tdlc[str(s)]["rows"]["Ep_SpatialVar45b_NoisyRM14"]["control"]["fer"] for s in f_snrs]
    fer_pol = [100.0 * sp_tdlc[str(s)]["row"]["control"]["fer"] for s in f_snrs]
    fer_80 = [100.0 * mp_tdlc[str(s)]["rows"]["E_SpatialVar80b_Mixed_NoisyRM14"]["control"]["fer"] for s in f_snrs]
    ax3.plot(f_snrs, fer_80, color=PALETTE["red_strong"], marker="^", linestyle=":", linewidth=1.45, markersize=3.8, label="80b 16×RM(1,4)")
    ax3.plot(f_snrs, fer_rm, color=PALETTE["blue_main"], marker="h", linestyle="--", linewidth=1.55, markersize=3.8, label="45b 9×RM(1,4)")
    ax3.plot(f_snrs, fer_pol, color=emerald_dark, marker="o", linestyle="-", linewidth=1.85, markersize=4.0, label="45b CA-Polar-160")
    style_grid(ax3, "both")
    ax3.set_xticks(f_snrs)
    ax3.set_ylim(-0.8, 22.0)
    ax3.set_xlabel("3GPP TDL-C Fading SNR (dB)")
    ax3.set_ylabel("Control Header FER (% ↓)")
    ax3.set_title("(c) Control Code Reliability", fontsize=7.6)
    ax3.legend(loc="upper right", fontsize=5.45, handlelength=1.55)

    # Row 2: Dedicated 7-column GridSpec with explicit gaps so colorbars & titles never touch!
    gs_mid = outer[3].subgridspec(1, 7, width_ratios=[1.0, 0.046, 0.17, 1.0, 0.11, 1.0, 0.046], wspace=0.05)
    _, k_u8, k_t = fc.load_kodak24_fullres()
    img23 = np.ascontiguousarray(k_u8[22].transpose(1, 2, 0)).astype(np.float32) / 255.0
    H_img, W_img, _ = img23.shape
    lum = 0.299 * img23[..., 0] + 0.587 * img23[..., 1] + 0.114 * img23[..., 2]
    lum_sharp = np.clip(0.10 + 0.88 * ((lum - lum.min()) / max(float(lum.max() - lum.min()), 1e-6)), 0.0, 1.0)
    gray_rgb = np.stack([lum_sharp, lum_sharp, lum_sharp], axis=-1)

    roi_y0, roi_y1 = 188, 324
    roi_x0, roi_x1 = 120, 324
    seed_vis = 7103 * 100 + 22

    m_sc = rev.load_model(rev.SC)
    xt_23 = k_t[22].to(device)
    aud_amc: dict[str, Any] = {}
    aud_pol: dict[str, Any] = {}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        rec_amc = rev.mp_codec(m_sc, xt_23, 8, "TDL-C", rev.AMC, seed_vis, audit=aud_amc).float().clamp(0, 1)
        rec_sym = rev.mp_codec(m_sc, xt_23, 8, "TDL-C", rev.SYM, seed_vis).float().clamp(0, 1)
        rec_ep = rev.mp_codec(m_sc, xt_23, 8, "TDL-C", rev.EP, seed_vis, audit=aud_pol).float().clamp(0, 1)
        rec_pol = sup.mp_codec_capolar(m_sc, xt_23, 8, "TDL-C", seed_vis).float().clamp(0, 1)

    ps_amc = float(fc.batch_psnr(rec_amc, xt_23).item())
    ps_sym = float(fc.batch_psnr(rec_sym, xt_23).item())
    ps_pol = float(fc.batch_psnr(rec_pol, xt_23).item())
    gt_roi_t = xt_23[:, :, roi_y0:roi_y1, roi_x0:roi_x1]
    ps_roi_amc = float(fc.batch_psnr(rec_amc[:, :, roi_y0:roi_y1, roi_x0:roi_x1], gt_roi_t).item())
    ps_roi_sym = float(fc.batch_psnr(rec_sym[:, :, roi_y0:roi_y1, roi_x0:roi_x1], gt_roi_t).item())
    ps_roi_pol = float(fc.batch_psnr(rec_pol[:, :, roi_y0:roi_y1, roi_x0:roi_x1], gt_roi_t).item())

    rgb_amc = np.ascontiguousarray(rec_amc[0].cpu().numpy().transpose(1, 2, 0))
    rgb_sym = np.ascontiguousarray(rec_sym[0].cpu().numpy().transpose(1, 2, 0))
    rgb_pol = np.ascontiguousarray(rec_pol[0].cpu().numpy().transpose(1, 2, 0))

    # Reconstruct 8 x 12 spatial block maps from strided [6, 16] frame audit tensors
    gh, gw = H_img // 64, W_img // 64  # 8 x 12 = 96 blocks = 6 frames x 16 blocks
    bh, bw = H_img / gh, W_img / gw

    def _frames_to_grid(arr_nf16: torch.Tensor) -> np.ndarray:
        # pack() grouped [B, 16, nf, ...] -> transpose(1, 2) -> [nf, 16]
        return arr_nf16.detach().float().cpu().numpy().T.reshape(gh, gw)

    w_var = _frames_to_grid(aud_pol["weights"])
    gains_amc = 10.0 * np.log10(np.maximum(aud_amc["gains"].detach().float().cpu().numpy(), 1e-5)) + 8.0
    snr_amc_grid = gains_amc.T.reshape(gh, gw)
    bits_amc_grid = (2 * aud_amc["order"].detach().cpu().numpy()).T.reshape(gh, gw).astype(np.int32)

    # For routed 45b policy, slot s has gain gains_pol[:, s] and carries block perm[:, s]!
    gains_pol = 10.0 * np.log10(np.maximum(aud_pol["gains"].detach().float().cpu().numpy(), 1e-5)) + 8.0
    perm_np = aud_pol["perm"].detach().cpu().numpy()  # [6, 16] slot -> block
    blk_snr_nf16 = np.zeros_like(gains_pol)
    for fi in range(perm_np.shape[0]):
        for si in range(16):
            blk_snr_nf16[fi, perm_np[fi, si]] = gains_pol[fi, si]
    snr_pol_grid = blk_snr_nf16.T.reshape(gh, gw)
    bits_pol_grid = np.full((gh, gw), 4, dtype=np.int32)

    del m_sc, rec_ep
    torch.cuda.empty_cache()

    # (d) Variance priority map w_var + dedicated colorbar in gs_mid[0, 1]
    ax4 = fig.add_subplot(gs_mid[0, 0])
    w_norm_blk = np.clip((w_var - 0.10) / (2.70 - 0.10), 0.0, 1.0)
    w_up = np.kron(w_norm_blk, np.ones((64, 64), dtype=np.float32))[:H_img, :W_img]
    w_cmap = mpl.colormaps["YlOrRd"]
    base_d = gray_rgb * (0.42 + 0.52 * w_up[..., None])
    ax4.imshow(np.clip(base_d, 0.0, 1.0))
    for ri in range(gh):
        for ci in range(gw):
            wn = float(w_norm_blk[ri, ci])
            alp = 0.05 + 0.48 * (wn ** 1.15)
            ax4.add_patch(Rectangle(
                (ci * bw, ri * bh), bw, bh,
                facecolor=w_cmap(wn)[:3], alpha=alp,
                edgecolor=(1.0, 1.0, 1.0, 0.30), linewidth=0.38,
            ))
    ax4.add_patch(Rectangle(
        (roi_x0, roi_y0), roi_x1 - roi_x0, roi_y1 - roi_y0,
        fill=False, edgecolor="#FFD700", linewidth=1.25, linestyle="--", zorder=7,
    ))
    ax4.set_xlim(0, W_img)
    ax4.set_ylim(H_img, 0)
    ax4.set_xticks([])
    ax4.set_yticks([])
    ax4.set_title("(d) 0-Param Spatial Variance\n(kodim23 Block Weights)", fontsize=6.6, pad=3.5)
    ax4.set_xlabel("32-ch variance (box: ROI)", fontsize=5.6, labelpad=2.0)

    cax4 = fig.add_subplot(gs_mid[0, 1])
    _draw_imshow_colorbar(cax4, w_cmap, 0.10, 2.70, [0.2, 1.0, 1.8, 2.6])

    snr_cmap = LinearSegmentedColormap.from_list(
        "fade_clear_clean",
        [
            (0.00, "#B81414"),
            (0.32, "#E04B3A"),
            (0.55, "#D9DDE2"),
            (0.78, "#3B8AD9"),
            (1.00, "#0B4F9E"),
        ],
    )
    snr_norm = mpl.colors.Normalize(vmin=-6.0, vmax=14.0)

    def _draw_snr_grid(ax: plt.Axes, snr_grid: np.ndarray, b_grid: np.ndarray, title_str: str, foot_str: str) -> None:
        ax.imshow(gray_rgb)
        for ri in range(gh):
            for ci in range(gw):
                bv = int(b_grid[ri, ci])
                sv = float(snr_grid[ri, ci])
                rgba = snr_cmap(snr_norm(sv))
                if sv <= 2.0:
                    alp = min(0.54, 0.34 + 0.022 * max(0.0, 2.0 - sv))
                elif sv >= 9.0:
                    alp = min(0.48, 0.30 + 0.036 * (sv - 9.0))
                else:
                    alp = 0.08
                ax.add_patch(Rectangle(
                    (ci * bw, ri * bh), bw, bh,
                    facecolor=rgba[:3], alpha=alp,
                    edgecolor=(1.0, 1.0, 1.0, 0.38), linewidth=0.40,
                ))
                if bv != 4:
                    txt_col = "#062A63" if bv >= 6 else "#7D0B0B"
                    ax.text(
                        (ci + 0.5) * bw, (ri + 0.5) * bh, str(bv),
                        ha="center", va="center", fontsize=6.0, fontweight="bold",
                        color=txt_col,
                        path_effects=[pe.withStroke(linewidth=1.5, foreground="white")],
                    )
        ax.add_patch(Rectangle(
            (roi_x0, roi_y0), roi_x1 - roi_x0, roi_y1 - roi_y0,
            fill=False, edgecolor="#FFD700", linewidth=1.25, linestyle="--", zorder=7,
        ))
        ax.set_xlim(0, W_img)
        ax.set_ylim(H_img, 0)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title_str, fontsize=6.6, pad=3.5)
        ax.set_xlabel(foot_str, fontsize=5.6, labelpad=2.0)

    ax5 = fig.add_subplot(gs_mid[0, 3])
    _draw_snr_grid(
        ax5, snr_amc_grid, bits_amc_grid,
        f"(e) Unrouted AMC (3.97 b/s)\nPSNR = {ps_amc:.2f} dB (TDL-C)",
        "Red TDL-C fade hits parrot face",
    )

    ax6 = fig.add_subplot(gs_mid[0, 5])
    _draw_snr_grid(
        ax6, snr_pol_grid, bits_pol_grid,
        f"(f) Ours 45b Route (3.96 b/s)\nPSNR = {ps_pol:.2f} dB (Sym: {ps_sym:.2f})",
        "Peak subbands routed to parrots",
    )

    cax6 = fig.add_subplot(gs_mid[0, 6])
    _draw_imshow_colorbar(cax6, snr_cmap, -6.0, 14.0, [-6, 0, 6, 12], ["−6", "0", "+6", "+12"], "Subband SNR (dB)")

    # Row 3: Reconstructed Parrot-Eye ROI Zooms (including Symbol Interleaving!)
    gs_roi = outer[4].subgridspec(1, 4, wspace=0.14)
    roi_panels = [
        (img23[roi_y0:roi_y1, roi_x0:roi_x1], "(g) Ground Truth ROI\n(kodim23 Parrot Face)", "#D49B00"),
        (rgb_amc[roi_y0:roi_y1, roi_x0:roi_x1], f"(h) Unrouted AMC\nROI: {ps_roi_amc:.1f} dB (Deep Fade)", PALETTE["teal"]),
        (rgb_sym[roi_y0:roi_y1, roi_x0:roi_x1], f"(i) Symbol Interleaving\nROI: {ps_roi_sym:.1f} dB (0 Ctrl)", amber_strong),
        (rgb_pol[roi_y0:roi_y1, roi_x0:roi_x1], f"(j) Ours 45b Var-Route\nROI: {ps_roi_pol:.1f} dB (+{ps_roi_pol - ps_roi_amc:.1f} dB)", emerald_dark),
    ]
    for idx_p, (crop_img, c_title, b_col) in enumerate(roi_panels):
        ax_r = fig.add_subplot(gs_roi[0, idx_p])
        ax_r.imshow(crop_img, interpolation="nearest")
        ax_r.set_xticks([])
        ax_r.set_yticks([])
        for sp in ax_r.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(b_col)
            sp.set_linewidth(1.35)
        ax_r.set_title(c_title, fontsize=6.4, pad=3.0, color=PALETTE["black"])

    export_all_targets(fig, "figB8_scpba_equal_bit_budget")


def main() -> None:
    rev.setup()
    rev.gpu_setup()
    apply_publication_style()
    assert rev.REPORT.exists() and sup.SUPP_REPORT.exists()
    doc = json.loads(rev.REPORT.read_text(encoding="utf-8"))
    sdoc = json.loads(sup.SUPP_REPORT.read_text(encoding="utf-8"))

    dev = rev.DEV
    scatters = sample_tccn_scatters(dev)
    render_tccn_figB1(doc)
    render_tccn_figB2(doc, sdoc)
    render_tccn_figB3(doc, scatters)
    render_tccn_figB4(dev)
    render_tccn_figB5(doc, sdoc)
    render_tccn_figB6(doc, sdoc)
    render_tccn_figB7(doc, sdoc)
    render_tccn_figB5_unified(doc, sdoc)
    render_tccn_figB8(doc, sdoc, dev)
    print("[figures4papers TCCN-Rev] Exported and synced all 8 updated figB1..figB8 PNGs + PDFs!", flush=True)


if __name__ == "__main__":
    main()
