"""Publication-Grade IEEE 7.14-in Double-Column `figures4papers` Suite for Round-2 Route B
(`Swin-NQ + 1-Step BLR + Spatial-Variance Subband Routing`), reading 100% programmatically from
`results_routeB_tccn_revision.json`, `results_routeB_tccn_supplement.json`, and
`results_routeB_tccn_round2.json`.

Round-2 Guarantees:
- Zero `UCLR` / explicit uncertainty marketing in headline architecture/main plots (`BLR` primary).
- Tier-symmetric `DeepJSCC-Q` & `VQ` comparisons across BOTH `33.15M` and `36.65M` (`+ BLR`) tiers.
- Dual `Iso-Bit` view: `(d)` Peak-PA-Power `Matched-Es/N0` (annotated `2x/3x` symbol bandwidth) AND
  `(e)` Frame-Energy-Matched `Matched-Eb/N0` across `0.250, 0.375, 0.500 bpp`.
- VQ codebook perplexity (`exp(H)`, `16/16` active codes) overlaid on 6,600-step convergence (`Fig. 3(e)`).
- Unified Stage-1 single-checkpoint multipath (`Fig. 6`, `Fig. 7`) including `256-QAM` reference in `Fig. 6(a)`,
  standard 5G 4-bit CRC-protected digital-CQI FDD (`A_hlp-Q`) in `Fig. 7(b)`, and single-seed ROI delta
  in `Fig. 7(j)` measured against strongest baseline `SymInterleave` (not weak `AMC`).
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
import run_routeB_tccn_round2 as r2mod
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
    if src_png.resolve() != (RESULTS_FIG_DIR / f"{stem}.png").resolve():
        shutil.copyfile(src_png, RESULTS_FIG_DIR / f"{stem}.png")


def render_tccn_figB1(r2: dict[str, Any]) -> None:
    """Fig. 2: Tier-Matched AWGN Benchmark & Dual Peak-Power (Es/N0) / Frame-Energy (Eb/N0) Iso-Bit."""
    fig = plt.figure(figsize=(IEEE_DBL_W, 5.45))
    outer = GridSpec(3, 1, figure=fig, height_ratios=[0.24, 1.0, 1.05], hspace=0.47)
    gs_top = outer[1].subgridspec(1, 2, wspace=0.31)
    gs_bot = outer[2].subgridspec(1, 3, wspace=0.41)

    ax_leg = fig.add_subplot(outer[0])
    ax_leg.axis("off")

    series = [
        ("Ours_BLR_36M_16QAM", "Ours: Swin-NQ + BLR (16Q, 36.65M)", PALETTE["blue_main"], "o", "-", 1.95),
        ("Swin_VQ_16QAM_BLR", "Swin-VQ-16Q + BLR (36.65M)", PALETTE["red_strong"], "s", "-", 1.50),
        ("Swin_DeepJSCC_Q_16QAM_BLR", "DeepJSCC-Q + BLR (16Q, 36.65M)", PALETTE["gold"], "^", "--", 1.45),
        ("Ours_NoBLR_33M_16QAM", "Ours w/o BLR (16Q, 33.15M)", PALETTE["teal"], "v", "-.", 1.40),
        ("Swin_DeepJSCC_Q_16QAM", "DeepJSCC-Q (16Q, 33.15M)", "#C87D00", "<", ":", 1.35),
        ("Ours_BLR_36M_64QAM", "Ours: Swin-NQ + BLR (64Q, 36.65M)", PALETTE["blue_secondary"], "D", "-", 1.50),
        ("Ours_BLR_36M_256QAM", "Ours: Swin-NQ + BLR (256Q, 36.65M)", "#1F8A5B", "p", "-.", 1.45),
        ("Adaptive-Scale BPG + 5G NR LDPC", "Adaptive-Scale BPG + 5G LDPC", PALETTE["slate"], "P", ":", 1.30),
        ("Official Analog SwinJSCC", "Official SwinJSCC (Analog Ref.)", PALETTE["violet"], "x", "--", 1.20),
    ]
    handles = [
        Line2D([0], [0], color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=3.9, label=lbl)
        for _, lbl, col, mk, ls, lw in series
    ]
    ax_leg.legend(
        handles=handles, loc="center", ncol=3, columnspacing=0.72,
        handlelength=1.85, handletextpad=0.32, fontsize=6.0,
    )

    snrs = [-2, 1, 4, 7, 10, 13, 18]
    kd = r2["exp1_awgn_blr"]["Kodak24"]
    im = r2["exp1_awgn_blr"]["ImageNet-Clean300"]

    ax1 = fig.add_subplot(gs_top[0, 0])
    for key, _, col, mk, ls, lw in series:
        ys = [kd[str(s)]["rows"][key]["psnr"] for s in snrs]
        ax1.plot(snrs, ys, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=3.6, zorder=5 if "Ours" in key else 3)
    style_grid(ax1, "both")
    ax1.set_xticks(snrs)
    ax1.set_xlabel("Matched $P_{\\mathrm{frame}}/N_0$ (dB, CBR = 1/48)", labelpad=2.0)
    ax1.set_ylabel("Kodak24 PSNR (dB ↑)")
    ax1.set_title("(a) Full-Resolution Kodak24 PSNR (↑)", fontsize=7.8, pad=4.0)

    ax2 = fig.add_subplot(gs_top[0, 1])
    for key, _, col, mk, ls, lw in series:
        ys = [kd[str(s)]["rows"][key]["dists"] for s in snrs]
        ax2.plot(snrs, ys, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=3.6, zorder=5 if "Ours" in key else 3)
    style_grid(ax2, "both")
    ax2.set_xticks(snrs)
    ax2.set_xlabel("Matched $P_{\\mathrm{frame}}/N_0$ (dB, CBR = 1/48)", labelpad=2.0)
    ax2.set_ylabel("Kodak24 Perceptual DISTS (↓)")
    ax2.set_title("(b) Full-Resolution Kodak24 DISTS (↓)", fontsize=7.8, pad=4.0)

    ax3 = fig.add_subplot(gs_bot[0, 0])
    for key, _, col, mk, ls, lw in series:
        ys = [im[str(s)]["rows"][key]["top1"] for s in snrs]
        ax3.plot(snrs, ys, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=3.5, zorder=5 if "Ours" in key else 3)
    style_grid(ax3, "both")
    ax3.set_xticks(snrs)
    ax3.set_xlabel("Matched $P_{\\mathrm{frame}}/N_0$ (dB)", labelpad=2.0)
    ax3.set_ylabel("Clean300 Top-1 (% ↑)")
    ax3.set_title("(c) Disjoint Clean300 Top-1", fontsize=7.5, pad=4.0)

    iso_cfgs = [
        ("32768", "16QAM_k64", "0.50b: 16Q (2× sym)", "#1F8A5B", "p", "--", 1.50),
        ("32768", "256QAM_k32", "0.50b: 256Q (1× sym)", PALETTE["violet"], "h", "-", 1.60),
        ("24576", "QPSK_k96", "0.375b: QPSK (3× sym)", PALETTE["teal"], "o", "--", 1.50),
        ("24576", "64QAM_k32", "0.375b: 64Q (1× sym)", PALETTE["blue_main"], "s", "-", 1.75),
        ("16384", "QPSK_k64", "0.25b: QPSK (2× sym)", PALETTE["gold"], "^", "--", 1.45),
        ("16384", "16QAM_k32", "0.25b: 16Q (1× sym)", PALETTE["red_strong"], "D", "-", 1.65),
    ]

    ax4 = fig.add_subplot(gs_bot[0, 1])
    ib_es = r2["exp2_iso_bit_es_and_eb"]["matched_es_n0"]
    for bkey, rkey, mlbl, mcol, mmk, mls, mlw in iso_cfgs:
        ys = [ib_es[bkey]["ImageNet-Clean300"][str(s)]["rows"][rkey]["psnr"] for s in snrs]
        ax4.plot(snrs, ys, color=mcol, marker=mmk, linestyle=mls, linewidth=mlw, markersize=3.3, label=mlbl)
    style_grid(ax4, "both")
    ax4.set_xticks(snrs)
    ax4.set_ylim(20.2, 28.5)
    ax4.set_xlabel("Matched Avg. Symbol $E_s/N_0$ (dB)", labelpad=2.0)
    ax4.set_ylabel("Clean300 PSNR (dB ↑)")
    ax4.set_title("(d) Iso-Bit: Symbol SNR ($E_s/N_0$)", fontsize=7.1, pad=4.0)
    ax4.legend(loc="lower right", fontsize=5.15, handlelength=1.40, labelspacing=0.17)

    ax5 = fig.add_subplot(gs_bot[0, 2])
    ib_eb = r2["exp2_iso_bit_es_and_eb"]["matched_eb_n0"]
    eb_snrs = [-5, -2, 1, 4, 7, 10, 12]
    for bkey, rkey, mlbl, mcol, mmk, mls, mlw in iso_cfgs:
        ys = [ib_eb[bkey]["ImageNet-Clean300"][str(s)]["rows"][rkey]["psnr"] for s in eb_snrs]
        ax5.plot(eb_snrs, ys, color=mcol, marker=mmk, linestyle=mls, linewidth=mlw, markersize=3.3, label=mlbl)
    style_grid(ax5, "both")
    ax5.set_xticks(eb_snrs)
    ax5.set_ylim(20.2, 28.5)
    ax5.set_xlabel("Matched Frame Energy $E_b/N_0$ (dB)", labelpad=2.0)
    ax5.set_ylabel("Clean300 PSNR (dB ↑)")
    ax5.set_title("(e) Iso-Bit: Frame Energy ($E_b/N_0$)", fontsize=7.1, pad=4.0)

    export_all_targets(fig, "figB1_awgn_4order_curves")


@torch.no_grad()
def sample_tccn_scatters(device: torch.device) -> dict[int, dict[str, np.ndarray]]:
    m = r2mod.load_model_any(rev.ISO)
    _, _, k_t = fc.load_kodak24_fullres()
    xt = k_t[22].to(device)
    out: dict[int, dict[str, np.ndarray]] = {}
    for idx, bits in enumerate((2, 4, 6, 8)):
        g = rev.gen(20261200 + idx)
        snr_vis = 8.0 if bits == 2 else (13.0 if bits == 4 else (17.0 if bits == 6 else 22.0))
        a: dict[str, Any] = {}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            r2mod.codec_any(m, xt, snr_vis, 32, bits, g, matched=True, audit=a)
        tx = a["tx"].reshape(-1, 2).float().cpu().numpy()[:600]
        n0 = float(a["n0"][0].item())
        rng = np.random.default_rng(20261200 + idx)
        rx = tx + rng.normal(0.0, math.sqrt(n0 * 0.5), size=tx.shape)
        out[bits] = {"tx": tx, "rx": rx}
    del m
    torch.cuda.empty_cache()
    return out


def render_tccn_figB3(doc: dict[str, Any], r2: dict[str, Any], scatters: dict[int, dict[str, np.ndarray]]) -> None:
    """Fig. 3: Nested Constellations, 6600-Step Convergence + VQ Perplexity, Multi-CBR & Tier-Matched CIs."""
    fig = plt.figure(figsize=(IEEE_DBL_W, 4.78))
    outer = GridSpec(2, 1, figure=fig, height_ratios=[0.95, 1.16], hspace=0.49)
    gs_top = outer[0].subgridspec(1, 4, wspace=0.30)
    gs_bot = outer[1].subgridspec(1, 3, wspace=0.41)

    pa = r2["power_audit_r2"]["ImageNet-Clean300"]["Ours_IsoDecoder_36M_NoSigma"]
    orders = [
        (2, "QPSK", "QPSK (2 bit/sym)"),
        (4, "16QAM", "16-QAM (4 bit/sym)"),
        (6, "64QAM", "64-QAM (6 bit/sym)"),
        (8, "256QAM", "256-QAM (8 bit/sym)"),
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

    # (e) 6,600-Step Convergence + 4 dB VQ Perplexity + Default BLR 6.6k Endpoint
    ax_conv = fig.add_subplot(gs_bot[0, 0])
    cv1 = doc["convergence_audit"]
    cv2 = r2["convergence_r2"]
    kd_blr = r2["exp1_awgn_blr"]["Kodak24"]
    steps = [1.1, 2.2, 4.4, 6.6]
    skeys = ["1100", "2200", "4400", "6600"]

    ax_conv.plot(steps, [cv1["Ours_UCLR_N1"][sk]["10"]["psnr"] for sk in skeys],
                 color=PALETTE["blue_main"], marker="o", linestyle="-", linewidth=1.55, markersize=3.5, label="Ours (+Unc.) 10 dB")
    ax_conv.plot(steps, [cv2["Swin_VQ_16QAM_BLR"][sk]["10"]["psnr"] for sk in skeys],
                 color=PALETTE["red_strong"], marker="s", linestyle="--", linewidth=1.5, markersize=3.5, label="VQ+BLR @ 10 dB")
    ax_conv.plot(steps, [cv1["Ours_UCLR_N1"][sk]["4"]["psnr"] for sk in skeys],
                 color=PALETTE["blue_secondary"], marker="^", linestyle="-", linewidth=1.5, markersize=3.5, label="Ours (+Unc.) 4 dB")
    ax_conv.plot(steps, [cv2["Swin_VQ_16QAM_BLR"][sk]["4"]["psnr"] for sk in skeys],
                 color="#C87D00", marker="v", linestyle="--", linewidth=1.5, markersize=3.5, label="VQ+BLR @ 4 dB")
    ax_conv.scatter([6.6, 6.6],
                    [kd_blr["10"]["rows"]["Ours_BLR_36M_16QAM"]["psnr"], kd_blr["4"]["rows"]["Ours_BLR_36M_16QAM"]["psnr"]],
                    marker="*", s=34, color="#1F8A5B", zorder=6, label="Ours+BLR (6.6k)")

    perps = [cv2["Swin_VQ_16QAM_BLR"][sk]["vq_codebook"]["kodak24_4db"]["perplexity"] for sk in skeys]
    acts = [cv2["Swin_VQ_16QAM_BLR"][sk]["vq_codebook"]["kodak24_4db"]["active_codes_gt0"] for sk in skeys]
    ax_conv.set_ylim(24.55, 27.05)
    style_grid(ax_conv, "both")
    ax_conv.set_xticks(steps)
    ax_conv.set_xticklabels(["1.1k", "2.2k", "4.4k", "6.6k"])
    ax_conv.set_xlabel("Training Steps (B = 16)")
    ax_conv.set_ylabel("Kodak24 PSNR (dB ↑)")
    ax_conv.set_title(f"(e) Conv. (4 dB VQ Perp. {min(perps):.1f}–{max(perps):.1f})", fontsize=6.95)
    ax_conv.legend(loc="upper left", ncol=2, columnspacing=0.38, handlelength=1.22, fontsize=4.85)

    # (f) 4-Rate Multi-CBR @ 10 dB
    ax_cbr = fig.add_subplot(gs_bot[0, 1])
    ks = ["16", "32", "64", "96"]
    xs_pos = np.arange(4)
    mc = r2["exp3_multi_cbr_blr"]["Kodak24"]
    for mkey, mlbl, mcol, mmk, mls in [
        ("Ours_BLR_36M_256QAM", "Ours+BLR (256Q)", "#1F8A5B", "p", "-"),
        ("Ours_BLR_36M_16QAM", "Ours+BLR (16Q)", PALETTE["blue_main"], "o", "-"),
        ("Swin_VQ_16QAM_BLR", "VQ-16Q+BLR", PALETTE["red_strong"], "s", "--"),
        ("Swin_DeepJSCC_Q_16QAM_BLR", "JSCC-Q 16Q+BLR", PALETTE["gold"], "^", "-."),
        ("Adaptive-Scale BPG + 5G NR LDPC", "Adapt. BPG+LDPC", PALETTE["slate"], "P", ":"),
    ]:
        ys = [mc[k]["10"]["rows"][mkey]["lpips"] for k in ks]
        ax_cbr.plot(xs_pos, ys, color=mcol, marker=mmk, linestyle=mls, linewidth=1.55, markersize=3.7, label=mlbl)
    ax_cbr.set_ylim(0.04, 0.46)
    style_grid(ax_cbr, "both")
    ax_cbr.set_xticks(xs_pos)
    ax_cbr.set_xticklabels(["1/96", "1/48", "1/24", "1/16"])
    ax_cbr.set_xlabel("Bandwidth Ratio CBR")
    ax_cbr.set_ylabel("Kodak24 LPIPS @ 10 dB (↓)")
    ax_cbr.set_title("(f) 4-Rate Multi-CBR (36.65M)", fontsize=7.1)
    ax_cbr.legend(loc="upper right", fontsize=5.0, handlelength=1.45, labelspacing=0.19)

    # (g) Strictly Tier-Matched All-7-SNR Iso-Order Paired 95% CIs
    ax_ci = fig.add_subplot(gs_bot[0, 2])
    snrs_7 = ["-2", "1", "4", "7", "10", "13", "18"]
    y_idx = np.arange(len(snrs_7))
    kd_main = r2["exp1_awgn_blr"]["Kodak24"]
    ax_ci.axvline(0.0, color=PALETTE["gray"], linestyle="--", linewidth=0.8)
    for off, pair, lbl, col, mk in [
        (+0.18, "Ours_BLR_36M_16QAM minus Swin_VQ_16QAM_BLR", "[36.65M] 16Q vs VQ+BLR", PALETTE["blue_main"], "o"),
        (0.0, "Ours_BLR_36M_16QAM minus Swin_DeepJSCC_Q_16QAM_BLR", "[36.65M] 16Q vs JSCCQ+BLR", PALETTE["gold"], "^"),
        (-0.18, "Ours_NoBLR_33M_16QAM minus Swin_DeepJSCC_Q_16QAM", "[33.15M] 16Q vs JSCCQ", PALETTE["teal"], "s"),
    ]:
        ms = [kd_main[s]["paired_ci95"][pair]["psnr"]["mean"] for s in snrs_7]
        lo = [kd_main[s]["paired_ci95"][pair]["psnr"]["ci95_low"] for s in snrs_7]
        hi = [kd_main[s]["paired_ci95"][pair]["psnr"]["ci95_high"] for s in snrs_7]
        ax_ci.errorbar(
            ms, y_idx + off,
            xerr=[np.maximum(0.0, np.array(ms) - np.array(lo)), np.maximum(0.0, np.array(hi) - np.array(ms))],
            fmt=mk, color=col, ecolor=col, elinewidth=1.15, capsize=2.0, markersize=3.3, label=lbl, zorder=4,
        )
    ax_ci.set_xlim(-0.06, 0.72)
    ax_ci.set_ylim(-0.55, 8.85)
    style_grid(ax_ci, "x")
    ax_ci.set_yticks(y_idx)
    ax_ci.set_yticklabels([f"{s}" for s in snrs_7], fontsize=6.2)
    ax_ci.set_ylabel("SNR (dB)")
    ax_ci.set_xlabel("Same-Tier ΔPSNR (dB ↑)")
    ax_ci.set_title("(g) All-7-SNR Same-Tier 95% CIs", fontsize=7.1)
    ax_ci.legend(loc="upper right", fontsize=4.85, handlelength=1.30, labelspacing=0.18)

    export_all_targets(fig, "figB3_constellation_audit_and_topology")


@torch.no_grad()
def render_tccn_figB4(device: torch.device) -> None:
    """Fig. 4: Capacity-Matched (36.65M BLR Tier) Full-Res Kodak24 Visual Plate."""
    _, k_u8, k_t = fc.load_kodak24_fullres()
    lpips_fn = fc.build_offline_lpips_loss(device)

    def _badge(rec_1chw: torch.Tensor, gt_1chw: torch.Tensor) -> str:
        ps = float(fc.batch_psnr(rec_1chw, gt_1chw).item())
        lp = float(lpips_fn(rec_1chw * 2.0 - 1.0, gt_1chw * 2.0 - 1.0).item())
        return f"{ps:.1f}dB | LP .{int(round(lp*1000)):03d}"

    def _to_hwc(t_1chw: torch.Tensor) -> np.ndarray:
        return t_1chw[0].detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy()

    m_dq = r2mod.load_model_any(r2mod.D16_BLR)
    m_vq = r2mod.load_model_any(r2mod.VQ_BLR)
    m_ours = r2mod.load_model_any(rev.ISO)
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
            rec_dq, _, _ = r2mod.codec_any(m_dq, gt, snr_v, 32, 4, rev.gen(seed_i), matched=True)
            rec_vq, _, _ = r2mod.codec_any(m_vq, gt, snr_v, 32, 4, rev.gen(seed_i), matched=True)
            rec_o16, _, _ = r2mod.codec_any(m_ours, gt, snr_v, 32, 4, rev.gen(seed_i), matched=True)
            rec_o256, _, _ = r2mod.codec_any(m_ours, gt, snr_v, 32, 8, rev.gen(seed_i), matched=True)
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
                {"title": "JSCC-Q+BLR (16Q)", "badge": _badge(rec_dq, gt), "img_hwc": _to_hwc(rec_dq)},
                {"title": "VQ-16Q + BLR", "badge": _badge(rec_vq, gt), "img_hwc": _to_hwc(rec_vq)},
                {"title": "Ours+BLR 16Q (4b)", "badge": _badge(rec_o16, gt), "img_hwc": _to_hwc(rec_o16), "is_ours": True},
                {"title": "Ours+BLR 256Q (8b)", "badge": _badge(rec_o256, gt), "img_hwc": _to_hwc(rec_o256), "is_ours": True},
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


def render_tccn_figB5_unified(doc: dict[str, Any], sdoc: dict[str, Any], r2: dict[str, Any]) -> None:
    """Fig. 5: Unified 2x2 Receiver & BLR Ablation Figure (BLR primary, uncertainty shown as redundant ablation)."""
    fig = plt.figure(figsize=(IEEE_DBL_W, 4.22))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.0, 1.04], hspace=0.44, wspace=0.38)

    ab32 = doc["exp4_ablations"]["Kodak24"]["32"]
    ab16 = doc["exp4_ablations"]["Kodak24"]["16"]
    fa_k = sdoc["fading_tdlc_uclr_ablations"]["Kodak24"]["adaptive_QAM_block"]
    rk = doc["rank_correlation"]["image_subband"]
    lat2 = r2["latency_r2"]
    lat1 = doc["latency"]

    # (a) Soft Posterior (Default BLR) minus Retrained Hard-ML PSNR Gain
    ax1 = fig.add_subplot(gs[0, 0])
    cats = ["QPSK", "16Q", "64Q", "256Q", "TDL-C"]
    x_pos = np.arange(len(cats))
    bw = 0.26
    g_lo = [ab32[ok]["-2"]["rows"]["Ours_IsoDecoder_36M_NoSigma"]["psnr"] - ab32[ok]["-2"]["rows"]["Ours_UCLR_HardML"]["psnr"] for ok in ("QPSK", "16QAM", "64QAM", "256QAM")]
    g_lo.append(fa_k["4"]["rows"]["Ours_IsoDecoder_36M_NoSigma"]["psnr"] - fa_k["4"]["rows"]["Ours_UCLR_HardML"]["psnr"])
    g_mid = [ab32[ok]["4"]["rows"]["Ours_IsoDecoder_36M_NoSigma"]["psnr"] - ab32[ok]["4"]["rows"]["Ours_UCLR_HardML"]["psnr"] for ok in ("QPSK", "16QAM", "64QAM", "256QAM")]
    g_mid.append(fa_k["8"]["rows"]["Ours_IsoDecoder_36M_NoSigma"]["psnr"] - fa_k["8"]["rows"]["Ours_UCLR_HardML"]["psnr"])
    g_hi = [ab32[ok]["10"]["rows"]["Ours_IsoDecoder_36M_NoSigma"]["psnr"] - ab32[ok]["10"]["rows"]["Ours_UCLR_HardML"]["psnr"] for ok in ("QPSK", "16QAM", "64QAM", "256QAM")]
    g_hi.append(fa_k["12"]["rows"]["Ours_IsoDecoder_36M_NoSigma"]["psnr"] - fa_k["12"]["rows"]["Ours_UCLR_HardML"]["psnr"])

    for idx_s, (vals_g, lbl, col, ht) in enumerate([
        (g_lo, "−2 dB (TDL-C: 4 dB)", PALETTE["blue_main"], ""),
        (g_mid, "4 dB (TDL-C: 8 dB)", PALETTE["teal"], "//"),
        (g_hi, "10 dB (TDL-C: 12 dB)", PALETTE["green_2"], ".."),
    ]):
        ax1.bar(x_pos + (idx_s - 1.0) * bw, vals_g, width=bw * 0.90, color=col, edgecolor=PALETTE["black"], linewidth=0.45, hatch=ht, label=lbl, zorder=3)
    ax1.axhline(0.0, color=PALETTE["gray"], linewidth=0.7)
    ax1.set_ylim(-0.03, 0.96)
    style_grid(ax1, "y")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(cats)
    ax1.set_xlabel("AWGN Order (CBR = 1/48) & 3GPP TDL-C")
    ax1.set_ylabel("Soft − Hard-ML ΔPSNR (dB)")
    ax1.set_title("(a) 1D Soft Posterior vs. Retrained Hard-ML", fontsize=7.6)
    ax1.legend(loc="upper right", fontsize=5.5, handlelength=1.45, labelspacing=0.20)

    # (b) 6,600-Step Retrained Bottleneck Restorer (BLR default vs +Uncert., N=2, w/o BLR)
    ax2 = fig.add_subplot(gs[0, 1])
    snrs_f = [-2, 4, 10, 18]
    ref_cfgs = [
        (ab16["16QAM"], "Ours_IsoDecoder_36M_NoSigma", "Ours: 1-Step BLR (36.65M)", PALETTE["blue_main"], "o", "-", 1.85),
        (ab16["16QAM"], "Ours_UCLR_N1", "+ Explicit Uncert. (36.65M)", PALETTE["gold"], "s", "-.", 1.40),
        (ab16["16QAM"], "Ours_UCLR_N2", "2-Step + Unc. (N=2, 36.65M)", PALETTE["blue_secondary"], "D", "--", 1.40),
        (ab16["16QAM"], "Ours_NoUCLR_33M", "w/o BLR Restorer (33.15M)", PALETTE["red_strong"], "^", ":", 1.45),
    ]
    for src_d, key, lbl, col, mk, ls, lw in ref_cfgs:
        ys = [src_d[str(s)]["rows"][key]["dists"] for s in snrs_f]
        ax2.plot(snrs_f, ys, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=3.8, label=lbl)
    style_grid(ax2, "both")
    ax2.set_xticks(snrs_f)
    ax2.set_xlabel("Matched $P_{\\mathrm{frame}}/N_0$ @ CBR = 1/96 (dB)")
    ax2.set_ylabel("Kodak24 DISTS (↓)")
    ax2.set_title("(b) Retrained BLR & Uncert. Ablation", fontsize=7.6)
    ax2.legend(loc="upper right", fontsize=5.35, handlelength=1.6, labelspacing=0.20)

    # (c) Diagnostic Posterior-Variance Rank Correlation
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
    ax3.set_xlabel("Pre-BLR Posterior Spread ($\\sigma_{\\mathrm{tot}}$, +Unc. Diag.)")
    ax3.set_ylabel("Empirical Subband RMSE")
    ax3.set_title("(c) Pre-BLR Posterior-Spread Rank Corr.", fontsize=7.5)
    ax3.legend(loc="upper left", fontsize=5.35, handlelength=1.55, labelspacing=0.20)

    # (d) Synchronized A800 Deployment Latency
    ax4 = fig.add_subplot(gs[1, 1])
    bars_cfg = [
        ("1-Step BLR Mod.", lat2["BLR_N1_module"]["median_ms"], PALETTE["green_2"], ""),
        ("DeepJSCC-Q (16Q)", lat2["Swin_DeepJSCC_Q_16QAM"]["median_ms"], PALETTE["gold"], ".."),
        ("Ours w/o BLR", lat2["Ours_NoUCLR_33M"]["median_ms"], PALETTE["teal"], "//"),
        ("VQ-16Q + BLR", lat2["Swin_VQ_16QAM_BLR"]["median_ms"], PALETTE["red_2"], "\\\\"),
        ("Ours + BLR (N=1)", lat2["Ours_IsoDecoder_36M_NoSigma"]["median_ms"], PALETTE["blue_main"], ""),
        ("Ours + 45b RM", lat2["ISO_Ep_RM14"]["median_ms"], "#1F8A5B", ".."),
        ("2-Step + Unc.", lat1["Ours_UCLR_N2"]["median_ms"], PALETTE["blue_secondary"], "//"),
        ("Ours + 45b Polar", lat2["ISO_Ep_CAPolar160"]["median_ms"], PALETTE["violet"], "\\\\"),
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
    ax4.set_xlabel("Latency @ 256² (ms; Polar: CPU; BPG: 3.1s)")
    ax4.set_title("(d) Median A800 Deployment Latency", fontsize=7.8)

    export_all_targets(fig, "figB5_receiver_ablations_unified")


def render_tccn_figB2(r2: dict[str, Any]) -> None:
    """Fig. 6: Unified Stage-1 Multipath Benchmark Under 16-QAM RF Ceiling + 64/256-QAM References."""
    fig = plt.figure(figsize=(IEEE_DBL_W, 3.42))
    outer = GridSpec(2, 1, figure=fig, height_ratios=[0.26, 1.0], hspace=0.39)

    fsnrs = [4, 8, 12, 16]
    mp_k = r2["multipath_stage1_unified"]["Kodak24"]["TDL-C"]
    mp_i = r2["multipath_stage1_unified"]["ImageNet-Clean300"]

    f_series = [
        ("Ep_SpatialVar45b_CAPolar160", "Ours: 45b Var-Route (CA-Polar, 16Q)", "#1F8A5B", "o", "-", 1.95),
        ("Ep_SpatialVar45b_NoisyRM14", "Ours: 45b Var-Route (9×RM, 16Q)", PALETTE["blue_main"], "h", "--", 1.50),
        ("A_ChanHLP_QuantCQI4b_16Q", "4b Digital-CQI HLP (0 Ctrl, 16Q)", PALETTE["blue_secondary"], "D", "-.", 1.40),
        ("A_SymInterleave_16Q", "Symbol Interleaving (0 Ctrl, 16Q)", "#C87D00", "s", "-", 1.55),
        ("A_BlockUnif_16Q", "Block-Uniform (0 Ctrl, 16Q)", PALETTE["violet"], "v", ":", 1.35),
        ("B_ChanAMC_NoisyRM14", "Channel-Only AMC (Noisy RM)", PALETTE["teal"], "^", "-.", 1.35),
        ("Swin_VQ_16QAM_BLR_SymInterleave", "VQ-16Q + BLR (SymInterleave)", PALETTE["red_strong"], "P", "--", 1.35),
        ("Ref_SymInterleave_64Q", "Higher-Order Ref: 64-QAM (6.0b)", PALETTE["slate"], "x", ":", 1.25),
        ("Ref_SymInterleave_256Q", "Higher-Order Ref: 256-QAM (8.0b)", "#222222", "+", "--", 1.25),
    ]

    ax_leg = fig.add_subplot(outer[0])
    ax_leg.axis("off")
    leg_h = [Line2D([0], [0], color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=3.8, label=lbl) for _, lbl, col, mk, ls, lw in f_series]
    ax_leg.legend(handles=leg_h, loc="center", ncol=3, columnspacing=0.68, handlelength=1.75, fontsize=5.85)

    gs = outer[1].subgridspec(1, 3, width_ratios=[0.96, 0.96, 1.08], wspace=0.39)

    ax1 = fig.add_subplot(gs[0, 0])
    for key, _, col, mk, ls, lw in f_series:
        ys = [mp_k[str(s)]["rows"][key]["psnr"] for s in fsnrs]
        ax1.plot(fsnrs, ys, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=3.6, zorder=5 if "Ep_" in key else 3)
    style_grid(ax1, "both")
    ax1.set_xticks(fsnrs)
    ax1.set_xlabel("3GPP TDL-C Fading SNR (dB)")
    ax1.set_ylabel("Kodak24 PSNR (dB ↑)")
    ax1.set_title("(a) 16-QAM Ceiling & 64/256Q", fontsize=7.3)

    # (b) Clean300 8 dB PSNR across 4-Tap, TDL-C, TDL-A
    ax2 = fig.add_subplot(gs[0, 1])
    profs = ["4-Tap", "TDL-C", "TDL-A"]
    x_p = np.arange(len(profs))
    bw = 0.19
    bar_pols = [
        ("Swin_VQ_16QAM_BLR_SymInterleave", "VQ+BLR Sym", PALETTE["red_strong"], ""),
        ("A_SymInterleave_16Q", "Ours SymInt", "#C87D00", "//"),
        ("A_ChanHLP_QuantCQI4b_16Q", "4b CQI-HLP", PALETTE["blue_secondary"], ".."),
        ("Ep_SpatialVar45b_CAPolar160", "45b CA-Polar", "#1F8A5B", ""),
    ]
    for bi, (pk, pl, col, ht) in enumerate(bar_pols):
        off = (bi - 1.5) * bw
        ys = [mp_i[pr]["8"]["rows"][pk]["psnr"] for pr in profs]
        ax2.bar(x_p + off, ys, width=bw * 0.92, color=col, edgecolor=PALETTE["black"], linewidth=0.45, hatch=ht, label=pl, zorder=3)
    ax2.set_ylim(22.7, 24.55)
    style_grid(ax2, "y")
    ax2.set_xticks(x_p)
    ax2.set_xticklabels(profs)
    ax2.set_xlabel("Multipath Profile @ 8 dB")
    ax2.set_ylabel("Clean300 PSNR (dB ↑)")
    ax2.set_title("(b) Same-Stage Clean300", fontsize=7.3)
    ax2.legend(loc="upper left", ncol=2, fontsize=5.0, columnspacing=0.45, handlelength=1.15)

    # (c) Paired 95% CI vs Zero-Overhead Symbol Interleaving (8 dB & 12 dB)
    ax3 = fig.add_subplot(gs[0, 2])
    comps = [
        ("Kodak24", "TDL-C", "Kodak TDL-C"),
        ("ImageNet-Clean300", "TDL-C", "Clean TDL-C"),
        ("ImageNet-Clean300", "TDL-A", "Clean TDL-A"),
        ("ImageNet-Clean300", "4-Tap", "Clean 4-Tap"),
    ]
    y_pos = np.arange(len(comps))[::-1]
    ax3.axvline(0.0, color=PALETTE["gray"], linestyle="--", linewidth=0.8)
    pair_key = "Ep_SpatialVar45b_CAPolar160 minus A_SymInterleave_16Q"
    for off, sk, slbl, col, mk in [(+0.14, "8", "8 dB", "#1F8A5B", "o"), (-0.14, "12", "12 dB", PALETTE["blue_main"], "s")]:
        ms, lo, hi = [], [], []
        for ds_k, pr, _ in comps:
            src = r2["multipath_stage1_unified"][ds_k][pr][sk]["paired_ci95"][pair_key]["psnr"]
            ms.append(src["mean"])
            lo.append(src["ci95_low"])
            hi.append(src["ci95_high"])
        ax3.errorbar(
            ms, y_pos + off,
            xerr=[np.maximum(0.0, np.array(ms) - np.array(lo)), np.maximum(0.0, np.array(hi) - np.array(ms))],
            fmt=mk, color=col, ecolor=col, elinewidth=1.25, capsize=2.4, markersize=3.8, label=slbl, zorder=4,
        )
    ax3.set_xlim(-0.10, 0.62)
    ax3.set_ylim(-0.62, 3.85)
    style_grid(ax3, "x")
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels([cl for _, _, cl in comps], fontsize=6.2)
    ax3.set_xlabel("45b Polar − SymInt ΔPSNR (dB)")
    ax3.set_title("(c) Gain Over SymInt (95% CI)", fontsize=7.3)
    ax3.legend(loc="upper left", ncol=2, fontsize=6.0, columnspacing=0.6, handlelength=1.2)

    export_all_targets(fig, "figB2_rayleigh_subband_loading")


def _draw_imshow_colorbar(ax_cb: plt.Axes, cmap: Any, vmin: float, vmax: float, ticks: list[float], ticklabels: list[str] | None = None, label: str = "") -> None:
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
def render_tccn_figB8(r2: dict[str, Any], device: torch.device) -> None:
    """Fig. 7: Reciprocal TDD vs. 5G 4-Bit Digital-CQI FDD, Control FER, and Stage-1 kodim23 ROI vs. SymInterleave."""
    fig = plt.figure(figsize=(IEEE_DBL_W, 6.72))
    outer = GridSpec(5, 1, figure=fig, height_ratios=[0.20, 0.96, 0.10, 1.08, 0.82], hspace=0.39)

    ax_leg = fig.add_subplot(outer[0])
    ax_leg.axis("off")
    emerald_dark = "#1F8A5B"
    amber_strong = "#C87D00"
    series = [
        ("Ep_SpatialVar45b_CAPolar160", "Ours: 45b Var-Route (CA-Polar-160)", emerald_dark, "o", "-", 1.90),
        ("Ep_SpatialVar45b_NoisyRM14", "Ours: 45b Var-Route (9×RM(1,4))", PALETTE["blue_main"], "h", "--", 1.55),
        ("A_ChanHLP_QuantCQI4b_16Q", "4b Digital-CQI HLP ($A_{\\mathrm{hlp}-\\mathrm{Q}}$, 0 Header)", PALETTE["blue_secondary"], "D", "-.", 1.45),
        ("A_ChanHLP_16Q", "Continuous-CSI HLP ($A_{\\mathrm{hlp}}$, TDD)", PALETTE["violet"], "v", ":", 1.35),
        ("A_SymInterleave_16Q", "Symbol Interleaving ($A_{\\mathrm{sym}}$, 0 Ctrl)", amber_strong, "s", "-", 1.55),
        ("B_ChanAMC_NoisyRM14", "Channel-Only AMC (Noisy RM)", PALETTE["teal"], "^", "-.", 1.40),
    ]
    ax_leg.legend(
        handles=[Line2D([0], [0], color=c, marker=mk, linestyle=ls, linewidth=lw, markersize=3.8, label=lb) for _, lb, c, mk, ls, lw in series],
        loc="center", ncol=3, columnspacing=0.68, handlelength=1.75, handletextpad=0.32, fontsize=5.95,
    )

    gs_top = outer[1].subgridspec(1, 3, wspace=0.43)
    ic_k = r2["imperfect_csi_three_modes"]["Kodak24"]["TDL-C"]
    csi_keys = [("Perfect", "Perf."), ("-25", "−25"), ("-20", "−20"), ("-15", "−15"), ("-10", "−10")]
    x_c = np.arange(len(csi_keys))

    # (a) TDD Reciprocal CSI
    ax1 = fig.add_subplot(gs_top[0, 0])
    for key, _, col, mk, ls, lw in series:
        ys = [ic_k["TDD"][ck]["rows"][key]["psnr"] for ck, _ in csi_keys]
        ax1.plot(x_c, ys, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=3.6, zorder=5 if "Ep_" in key else 3)
    style_grid(ax1, "both")
    ax1.set_xticks(x_c)
    ax1.set_xticklabels([cl for _, cl in csi_keys], fontsize=6.3)
    ax1.set_ylim(22.1, 25.80)
    ax1.set_xlabel("CSI NMSE η (dB, 8 dB TDL-C)")
    ax1.set_ylabel("Kodak24 PSNR (dB ↑)")
    ax1.set_title("(a) TDD Reciprocal CSI", fontsize=7.6)

    # (b) NR-Inspired 4-Bit Digital-CQI FDD (RX sorts by reported CQI -> NO crash!)
    ax2 = fig.add_subplot(gs_top[0, 1])
    for key, _, col, mk, ls, lw in series:
        if key == "A_ChanHLP_16Q":
            continue
        ys = [ic_k["FDD_QuantCQI4b"][ck]["rows"][key]["psnr"] for ck, _ in csi_keys]
        ax2.plot(x_c, ys, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=3.6, zorder=5 if "Ep_" in key else 3)
    style_grid(ax2, "both")
    ax2.set_xticks(x_c)
    ax2.set_xticklabels([cl for _, cl in csi_keys], fontsize=6.3)
    ax2.set_ylim(22.1, 25.80)
    ax2.set_xlabel("CSI NMSE η (dB, 4b Digital CQI)")
    ax2.set_ylabel("Kodak24 PSNR (dB ↑)")
    ax2.set_title("(b) FDD: 4-Bit Digital CQI", fontsize=7.6)

    # (c) Control Header FER: 80b 16xRM vs 45b 9xRM vs 45b CA-Polar-160
    ax3 = fig.add_subplot(gs_top[0, 2])
    mp_tdlc = r2["multipath_stage1_unified"]["Kodak24"]["TDL-C"]
    f_snrs = [4, 8, 12, 16]
    fer_80 = [100.0 * mp_tdlc[str(s)]["rows"]["E_SpatialVar80b_Mixed_NoisyRM14"]["control"]["fer"] for s in f_snrs]
    fer_rm = [100.0 * mp_tdlc[str(s)]["rows"]["Ep_SpatialVar45b_NoisyRM14"]["control"]["fer"] for s in f_snrs]
    fer_pol = [100.0 * mp_tdlc[str(s)]["rows"]["Ep_SpatialVar45b_CAPolar160"]["control"]["fer"] for s in f_snrs]
    ax3.plot(f_snrs, fer_80, color=PALETTE["red_strong"], marker="^", linestyle=":", linewidth=1.45, markersize=3.8, label="80b 16×RM(1,4)")
    ax3.plot(f_snrs, fer_rm, color=PALETTE["blue_main"], marker="h", linestyle="--", linewidth=1.55, markersize=3.8, label="45b 9×RM(1,4)")
    ax3.plot(f_snrs, fer_pol, color=emerald_dark, marker="o", linestyle="-", linewidth=1.85, markersize=4.0, label="45b CA-Polar-160")
    style_grid(ax3, "both")
    ax3.set_xticks(f_snrs)
    ax3.set_ylim(-1.0, 24.0)
    ax3.set_xlabel("3GPP TDL-C Fading SNR (dB)")
    ax3.set_ylabel("Control Header FER (% ↓)")
    ax3.set_title("(c) Control Code Reliability", fontsize=7.6)
    ax3.legend(loc="upper right", fontsize=5.45, handlelength=1.55)

    # Row 2: Stage-1 `ISO` kodim23 spatial variance & subband maps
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

    m_iso = r2mod.load_model_any(rev.ISO)
    xt_23 = k_t[22].to(device)
    aud_amc: dict[str, Any] = {}
    aud_pol: dict[str, Any] = {}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        rec_amc = r2mod.mp_codec_r2(m_iso, xt_23, 8, "TDL-C", rev.AMC, seed_vis, audit=aud_amc).float().clamp(0, 1)
        rec_sym = r2mod.mp_codec_r2(m_iso, xt_23, 8, "TDL-C", rev.SYM, seed_vis).float().clamp(0, 1)
        rec_pol = r2mod.mp_codec_r2(m_iso, xt_23, 8, "TDL-C", r2mod.POLAR_EP, seed_vis, audit=aud_pol).float().clamp(0, 1)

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

    gh, gw = H_img // 64, W_img // 64
    bh, bw = H_img / gh, W_img / gw

    def _frames_to_grid(arr_nf16: torch.Tensor) -> np.ndarray:
        return arr_nf16.detach().float().cpu().numpy().T.reshape(gh, gw)

    w_var = _frames_to_grid(aud_pol["weights"])
    gains_amc = 10.0 * np.log10(np.maximum(aud_amc["gains"].detach().float().cpu().numpy(), 1e-5)) + 8.0
    snr_amc_grid = gains_amc.T.reshape(gh, gw)
    bits_amc_grid = (2 * aud_amc["order"].detach().cpu().numpy()).T.reshape(gh, gw).astype(np.int32)

    gains_pol = 10.0 * np.log10(np.maximum(aud_pol["gains"].detach().float().cpu().numpy(), 1e-5)) + 8.0
    perm_np = aud_pol["perm"].detach().cpu().numpy()
    blk_snr_nf16 = np.zeros_like(gains_pol)
    for fi in range(perm_np.shape[0]):
        for si in range(16):
            blk_snr_nf16[fi, perm_np[fi, si]] = gains_pol[fi, si]
    snr_pol_grid = blk_snr_nf16.T.reshape(gh, gw)
    bits_pol_grid = np.full((gh, gw), 4, dtype=np.int32)

    del m_iso
    torch.cuda.empty_cache()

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
        f"(e) Unrouted AMC Diag. (1-Seed)\nImg PSNR = {ps_amc:.2f} dB",
        "Red TDL-C fade hits parrot face",
    )

    ax6 = fig.add_subplot(gs_mid[0, 5])
    _draw_snr_grid(
        ax6, snr_pol_grid, bits_pol_grid,
        f"(f) Ours 45b Route (1-Seed)\nImg PSNR = {ps_pol:.2f} (Sym: {ps_sym:.2f})",
        "Peak subbands routed to parrots",
    )

    cax6 = fig.add_subplot(gs_mid[0, 6])
    _draw_imshow_colorbar(cax6, snr_cmap, -6.0, 14.0, [-6, 0, 6, 12], ["−6", "0", "+6", "+12"], "Subband SNR (dB)")

    # Row 3: Single-Seed Reconstructed Parrot-Eye ROI Zooms — delta measured vs STRONGEST baseline SymInterleave!
    gs_roi = outer[4].subgridspec(1, 4, wspace=0.14)
    d_sym = ps_roi_pol - ps_roi_sym
    roi_panels = [
        (img23[roi_y0:roi_y1, roi_x0:roi_x1], "(g) Ground Truth ROI\n(kodim23 Parrot Face)", "#D49B00"),
        (rgb_amc[roi_y0:roi_y1, roi_x0:roi_x1], f"(h) AMC Diag. (1-Seed)\nROI: {ps_roi_amc:.2f} dB", PALETTE["teal"]),
        (rgb_sym[roi_y0:roi_y1, roi_x0:roi_x1], f"(i) SymInterleave (1-Seed)\nROI: {ps_roi_sym:.2f} dB (0 Header)", amber_strong),
        (rgb_pol[roi_y0:roi_y1, roi_x0:roi_x1], f"(j) Ours 45b Route (1-Seed)\nROI: {ps_roi_pol:.2f} dB ({d_sym:+.2f} vs Sym)", emerald_dark),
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
        ax_r.set_title(c_title, fontsize=6.25, pad=3.0, color=PALETTE["black"])

    export_all_targets(fig, "figB8_scpba_equal_bit_budget")


def main() -> None:
    r2mod.setup_env()
    rev.gpu_setup()
    apply_publication_style()
    assert rev.REPORT.exists() and sup.SUPP_REPORT.exists() and r2mod.R2_REPORT.exists()
    doc = json.loads(rev.REPORT.read_text(encoding="utf-8"))
    sdoc = json.loads(sup.SUPP_REPORT.read_text(encoding="utf-8"))
    r2 = json.loads(r2mod.R2_REPORT.read_text(encoding="utf-8"))

    dev = rev.DEV
    scatters = sample_tccn_scatters(dev)
    render_tccn_figB1(r2)
    render_tccn_figB2(r2)
    render_tccn_figB3(doc, r2, scatters)
    render_tccn_figB4(dev)
    render_tccn_figB5_unified(doc, sdoc, r2)
    render_tccn_figB8(r2, dev)
    print("[figures4papers TCCN-Round2] Exported and synced all updated publication figures!", flush=True)


if __name__ == "__main__":
    main()
