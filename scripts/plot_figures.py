#!/usr/bin/env python3
"""Regenerate Figures 2–6 as PDF and 300 dpi PNG from the archived measurements."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "paper" / "figures"

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_3": "#4E9F50",
    "green_light": "#8BCF8B",
    "red_strong": "#B64342",
    "red_soft": "#E07A78",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "orange": "#D97724",
    "neutral": "#767676",
    "gray_light": "#CFCECE",
}


def apply_style(font_size: int = 12, lw: float = 1.8) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": font_size,
            "axes.titlesize": font_size + 1,
            "axes.titleweight": "bold",
            "axes.labelsize": font_size,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": lw,
            "legend.frameon": False,
            "legend.fontsize": font_size - 1.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_both(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        out1 = FIG_DIR / f"{stem}.{ext}"
        fig.savefig(
            out1,
            metadata={"CreationDate": None} if ext == "pdf" else {},
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.06,
        )
    plt.close(fig)


def plot_fig2_mechanism_and_calibration(add: dict, d0: dict) -> None:
    apply_style(11, 1.7)
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.4))

    # (a) Exp D1: Controlled Single-Stage Trajectory Corruption
    ax = axes[0]
    d1 = d0["exp_d1_single_stage_corruption_diagnostic"]
    bers = [0.01, 0.03, 0.06, 0.12, 0.20]
    bkeys = [f"ber_{p:.2f}" for p in bers]
    x_pct = [p * 100.0 for p in bers]

    specs = [
        (
            "Stage1_EarlyCoarse_s0_7",
            "Hard_MAP",
            "Stage 1 Coarse (Hard)",
            PALETTE["red_strong"],
            "--",
            "s",
        ),
        (
            "Stage1_EarlyCoarse_s0_7",
            "Exact_Soft_MMSE",
            "Stage 1 Coarse (Soft $O(K)$)",
            PALETTE["blue_main"],
            "-",
            "o",
        ),
        (
            "Stage2_MidStructure_s8_15",
            "Hard_MAP",
            "Stage 2 Struct. (Hard)",
            PALETTE["orange"],
            "--",
            "^",
        ),
        (
            "Stage2_MidStructure_s8_15",
            "Exact_Soft_MMSE",
            "Stage 2 Struct. (Soft $O(K)$)",
            PALETTE["teal"],
            "-",
            "D",
        ),
        (
            "Stage3_LateDetail_s16_23",
            "Hard_MAP",
            "Stage 3 Detail (Hard)",
            PALETTE["neutral"],
            "--",
            "v",
        ),
        (
            "Stage3_LateDetail_s16_23",
            "Exact_Soft_MMSE",
            "Stage 3 Detail (Soft $O(K)$)",
            PALETTE["green_3"],
            "-",
            "P",
        ),
    ]
    for st, rxm, lbl, col, ls, mk in specs:
        ys = [d1[bk]["stages"][st][rxm]["psnr"] for bk in bkeys]
        ax.plot(
            x_pct, ys, color=col, linestyle=ls, marker=mk, linewidth=2.1, markersize=5.5, label=lbl
        )
    ax.set_xlabel("Single-Stage Bit Flip Probability (%)")
    ax.set_ylabel("Kodak24 PSNR (dB)")
    ax.set_title("(a) Single-Stage Corruption Sensitivity")
    ax.grid(True, alpha=0.22, linestyle=":")
    ax.legend(loc="lower left", fontsize=8.4, ncol=1)

    # (b) Stage-1 Early Coarse BLER & 1-Bit Switching Mechanism across 7 SNRs
    ax = axes[1]
    snrs = [-2, 0, 1, 2, 4, 6, 8]
    skeys = [f"{s}dB" for s in snrs]
    k7 = add["kodak24_full_7snr_and_1bit_adaptive"]
    bl_unif_e = [k7[sk]["stage_bler"]["unif_early"] * 100.0 for sk in skeys]
    bl_uep_e = [k7[sk]["stage_bler"]["uep_early"] * 100.0 for sk in skeys]
    bl_uep_l = [k7[sk]["stage_bler"]["uep_late"] * 100.0 for sk in skeys]

    ax.plot(
        snrs,
        bl_unif_e,
        color=PALETTE["red_strong"],
        marker="s",
        linestyle="--",
        lw=2.2,
        label="Uniform: Stage-1 Coarse BLER",
    )
    ax.plot(
        snrs,
        bl_uep_e,
        color=PALETTE["blue_main"],
        marker="o",
        linestyle="-",
        lw=2.4,
        label="Traj-UEP: Stage-1 Coarse BLER",
    )
    ax.plot(
        snrs,
        bl_uep_l,
        color=PALETTE["orange"],
        marker="^",
        linestyle=":",
        lw=1.9,
        label="Traj-UEP: Stage-3 Detail BLER",
    )
    ax.axvline(2.0, color=PALETTE["violet"], linestyle="-.", lw=1.7)
    ax.text(
        2.22,
        41,
        "Cal16 1-Bit Switch\n$\\tau_{\\mathrm{SNR}}^\\star = 2.0\\,$dB",
        color=PALETTE["violet"],
        fontsize=8.8,
        fontweight="bold",
    )
    ax.set_xlabel("Wireless Channel SNR (dB)")
    ax.set_ylabel("3GPP CRC Block Error Rate (%)")
    ax.set_ylim(-3, 104)
    ax.set_title("(b) Stagewise 3GPP BG2 BLER Waterfall")
    ax.grid(True, alpha=0.22, linestyle=":")
    ax.legend(loc="upper right", fontsize=8.6)

    # (c) Exp D2: Held-Out Post-LDPC Reliability Diagram (CRC-Failed Codeblocks)
    ax = axes[2]
    hcal = d0["exp_d2_syndrome_app_calibration"]["heldout_bit_calibration_metrics"]
    ax.plot([0.5, 1.0], [0.5, 1.0], color="black", linestyle=":", lw=1.5, label="Ideal Calibration")
    for m_key, lbl, col, mk in [
        (
            "M0_Uncalibrated",
            f"$M_0$ Raw BP (ECE={hcal['M0_Uncalibrated']['ece']:.3f})",
            PALETTE["red_strong"],
            "s",
        ),
        (
            "M1_Scalar",
            f"$M_1$ Scalar $\\tau_0^\\star$ (ECE={hcal['M1_Scalar']['ece']:.3f})",
            PALETTE["orange"],
            "^",
        ),
        (
            "M3_Syndrome_Dispersion",
            f"$M_3$ Synd.+Disp. (ECE={hcal['M3_Syndrome_Dispersion']['ece']:.3f})",
            PALETTE["blue_main"],
            "o",
        ),
    ]:
        bins = [b for b in hcal[m_key]["reliability_bins"] if b["count"] > 20]
        xs = [b["mean_conf"] for b in bins]
        ys = [b["emp_acc"] for b in bins]
        ax.plot(xs, ys, color=col, marker=mk, lw=2.2, markersize=5.5, label=lbl)
    ax.set_xlim(0.49, 1.01)
    ax.set_ylim(0.49, 1.01)
    ax.set_xlabel("Predicted Bit Confidence $\\max(p_0, p_1)$")
    ax.set_ylabel("Empirical Bit Accuracy")
    ax.set_title("(c) Post-LDPC CRC-Fail Reliability")
    ax.grid(True, alpha=0.22, linestyle=":")
    ax.legend(loc="upper left", fontsize=8.6)

    fig.tight_layout(pad=1.3)
    save_both(fig, "fig2_mechanism_and_syndrome_calibration")


def plot_fig3_cross_paradigm_and_3datasets(d0: dict, d2: dict) -> None:
    apply_style(10.8, 1.7)
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6))

    e5k = d2["exp_d5_cross_paradigm_kodak24"]
    snrs5 = [-2, 0, 2, 4, 8]
    skeys5 = [f"{s}dB" for s in snrs5]

    series_d5 = [
        ("BPG_5GNR_LDPC_6144RE", "BPG + 5G NR LDPC (Digital 1/128)", PALETTE["neutral"], ":", "v"),
        (
            "Quantized_SDVAE_5GNR_LDPC_6144RE",
            "Quantized SD-VAE + 5G NR LDPC (Digital 1/128)",
            PALETTE["orange"],
            "--",
            "^",
        ),
        (
            "Analog_SDVAE_DCTLMMSE_6144Sym",
            "Analog SD-VAE DCT-LMMSE (Analog 1/128)",
            PALETTE["teal"],
            "-.",
            "D",
        ),
        (
            "Analog_SwinJSCC_Iso6144Sym_CBR1_128",
            "Official SwinJSCC w/ SA&RA (Analog Iso-1/128)",
            PALETTE["red_strong"],
            "--",
            "s",
        ),
        (
            "Ours_NR_Adaptive_M3_Soft_Gamma0",
            "Ours: NR-LDPC + $M_3$ ($\\gamma=0$ MMSE, Digital 1/128)",
            PALETTE["blue_secondary"],
            "-",
            "o",
        ),
        (
            "Ours_NR_Adaptive_M3_Percep_Gamma1",
            "Ours: NR-LDPC + $M_3$ ($\\gamma=1$ Percep., Digital 1/128)",
            PALETTE["blue_main"],
            "-",
            "*",
        ),
    ]

    # (a) Cross-Paradigm Kodak24 PSNR vs SNR
    ax = axes[0, 0]
    for ak, lbl, col, ls, mk in series_d5:
        ys = [e5k[sk]["arms"][ak]["psnr"]["mean"] for sk in skeys5]
        ax.plot(snrs5, ys, color=col, linestyle=ls, marker=mk, lw=2.1, markersize=5.8, label=lbl)
    ax.set_xlabel("Wireless Channel SNR (dB)")
    ax.set_ylabel("Kodak24 PSNR (dB) $\\uparrow$")
    ax.set_title("(a) Cross-Paradigm Distortion @ Iso-CBR = 1/128")
    ax.grid(True, alpha=0.22, linestyle=":")

    # (b) Cross-Paradigm Kodak24 LPIPS vs SNR
    ax = axes[0, 1]
    for ak, lbl, col, ls, mk in series_d5:
        ys = [e5k[sk]["arms"][ak]["lpips"]["mean"] for sk in skeys5]
        ax.plot(snrs5, ys, color=col, linestyle=ls, marker=mk, lw=2.1, markersize=5.8, label=lbl)
    ax.set_xlabel("Wireless Channel SNR (dB)")
    ax.set_ylabel("Kodak24 Perceptual LPIPS $\\downarrow$")
    ax.set_title("(b) Cross-Paradigm Perceptual Quality @ Iso-CBR = 1/128")
    ax.grid(True, alpha=0.22, linestyle=":")
    handles_top, labels_top = ax.get_legend_handles_labels()

    # (c) Exp D5 Ext100 Downstream 1000-Class ImageNet Top-1 Accuracy @ 0 dB and 4 dB
    ax = axes[1, 0]
    e5e = d2["exp_d5_cross_paradigm_ext100"]
    methods_e = [
        ("Quantized_SDVAE_5GNR_LDPC", "Quant. SD-VAE\n+ 5G NR LDPC", PALETTE["orange"]),
        ("Analog_SDVAE_DCTLMMSE", "Analog SD-VAE\nDCT-LMMSE", PALETTE["teal"]),
        ("Analog_SwinJSCC_Iso6144Sym", "Official SwinJSCC\n(Iso-CBR 1/128)", PALETTE["red_strong"]),
        (
            "Ours_NR_Adaptive_M3_Gamma075",
            "Ours ($\\gamma=0.75$)\nSweet-Spot",
            PALETTE["blue_secondary"],
        ),
        ("Ours_NR_Adaptive_M3_Gamma1", "Ours ($\\gamma=1.0$)\nPerception", PALETTE["blue_main"]),
    ]
    x_pos = np.arange(len(methods_e))
    w = 0.35
    v0 = [e5e["0dB"][m[0]]["top1_acc"]["mean"] * 100.0 for m in methods_e]
    v4 = [e5e["4dB"][m[0]]["top1_acc"]["mean"] * 100.0 for m in methods_e]
    b0 = ax.bar(
        x_pos - w / 2,
        v0,
        width=w,
        color=PALETTE["red_soft"],
        edgecolor="black",
        lw=1.1,
        label="SNR = 0 dB",
    )
    b4 = ax.bar(
        x_pos + w / 2,
        v4,
        width=w,
        color=PALETTE["blue_main"],
        edgecolor="black",
        lw=1.1,
        label="SNR = 4 dB",
    )
    for bars in (b0, b4):
        for b in bars:
            h = b.get_height()
            ax.text(
                b.get_x() + b.get_width() / 2,
                h + 1.1,
                f"{h:.0f}%",
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
            )
    ax.set_xticks(x_pos)
    ax.set_xticklabels([m[1] for m in methods_e], fontsize=8.6)
    ax.set_ylabel("ConvNeXt-Tiny Top-1 Acc. (%) $\\uparrow$")
    ax.set_ylim(0, 82)
    ax.set_title("(c) ImageNet-Ext100 Recognition @ Iso-CBR = 1/128")
    ax.legend(loc="upper left", fontsize=8.8)

    # (d) Exp D3 COCO100 (512x512) Complex Multi-Object Zero-Ref Human Caption CLIP-T & DINOv2
    ax = axes[1, 1]
    e3 = d0["exp_d3_coco100_512_generalization"]["snrs"]
    snrs_c = [0, 2, 4, 8]
    skeys_c = [f"{s}dB" for s in snrs_c]
    for ak, lbl, col, ls, mk in [
        ("BPG_5GNR_LinkAdapted", "Link-Adapted BPG + 5G NR LDPC", PALETTE["neutral"], ":", "v"),
        (
            "Reverse_UEP_5GNR_LDPC_Soft",
            "Reverse-UEP 5G NR LDPC + Soft",
            PALETTE["red_strong"],
            "--",
            "s",
        ),
        ("Uniform_5GNR_LDPC_Hard", "Uniform 5G NR LDPC + Hard", PALETTE["orange"], "-.", "^"),
        (
            "Proposed_Adaptive_M3_Gamma075",
            "Ours: Adaptive + $M_3$ ($\\gamma=0.75$)",
            PALETTE["blue_secondary"],
            "-",
            "o",
        ),
        (
            "Proposed_Adaptive_M3_Hard_Gamma1",
            "Ours: Adaptive + $M_3$ ($\\gamma=1.0$)",
            PALETTE["blue_main"],
            "-",
            "*",
        ),
    ]:
        ys = [e3[sk]["arms"][ak]["clip_t"]["mean"] for sk in skeys_c]
        ax.plot(snrs_c, ys, color=col, linestyle=ls, marker=mk, lw=2.2, markersize=5.8, label=lbl)
    ceil_ct = d0["exp_d3_coco100_512_generalization"]["clean_ddcm_ceiling"]["clip_t"]
    ax.axhline(
        ceil_ct,
        color=PALETTE["green_3"],
        linestyle="--",
        lw=1.4,
        label=f"Clean DDCM Ceiling ({ceil_ct:.3f})",
    )
    ax.set_xlabel("Wireless Channel SNR (dB)")
    ax.set_ylabel("Zero-Ref Human Caption CLIP-T $\\uparrow$")
    ax.set_title("(d) COCO100 Multi-Object Semantic Alignment")
    ax.grid(True, alpha=0.22, linestyle=":")
    ax.legend(loc="lower right", fontsize=8.0)

    fig.tight_layout(pad=1.35, rect=[0.0, 0.0, 1.0, 0.93])
    fig.legend(
        handles_top,
        labels_top,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=3,
        fontsize=8.8,
        frameon=False,
    )
    save_both(fig, "fig3_cross_paradigm_and_3datasets")


def plot_fig4_multicbr_16qam_tdlc_rdp(master: dict, d2: dict) -> None:
    apply_style(10.8, 1.7)
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.4))

    # (a) Exp D6 Multi-CBR Scalability
    ax = axes[0, 0]
    e6c = d2["exp_d6_multi_cbr_scalability"]
    cbr_keys = ["CBR_1_256_3072RE", "CBR_1_128_6144RE", "CBR_3_256_9216RE", "CBR_1_64_12288RE"]
    cbr_x = [e6c[k]["n_re_qpsk"] / 1024.0 for k in cbr_keys]  # kREs: 3, 6, 9, 12
    y_clean = [e6c[k]["clean_ceiling"]["psnr"] for k in cbr_keys]
    y_8db = [e6c[k]["snrs"]["8dB"]["psnr"] for k in cbr_keys]
    y_4db = [e6c[k]["snrs"]["4dB"]["psnr"] for k in cbr_keys]
    y_0db = [e6c[k]["snrs"]["0dB"]["psnr"] for k in cbr_keys]
    ax.plot(
        cbr_x,
        y_clean,
        color=PALETTE["green_3"],
        linestyle="--",
        marker="D",
        lw=1.9,
        label="Clean Codebook Ceiling",
    )
    ax.plot(
        cbr_x,
        y_8db,
        color=PALETTE["teal"],
        linestyle="-",
        marker="^",
        lw=2.2,
        label="Ours @ SNR = 8 dB",
    )
    ax.plot(
        cbr_x,
        y_4db,
        color=PALETTE["blue_main"],
        linestyle="-",
        marker="o",
        lw=2.3,
        label="Ours @ SNR = 4 dB",
    )
    ax.plot(
        cbr_x,
        y_0db,
        color=PALETTE["blue_secondary"],
        linestyle="-",
        marker="s",
        lw=2.1,
        label="Ours @ SNR = 0 dB",
    )
    if "CBR_1_64_12288RE_M64_Overrate" in e6c:
        ov4 = e6c["CBR_1_64_12288RE_M64_Overrate"]["snrs"]["4dB"]["psnr"]
        ax.scatter(
            [12.0],
            [ov4],
            color=PALETTE["red_strong"],
            marker="X",
            s=65,
            zorder=5,
            label="Unmatched $M{=}64$ ($R{=}0.56$) @ 4 dB",
        )
    ax.set_xticks(cbr_x)
    ax.set_xticklabels(["3,072\n(1/256)", "6,144\n(1/128)", "9,216\n(3/256)", "12,288\n(1/64)"])
    ax.set_xlabel("QPSK Resource Elements $N_{\\mathrm{RE}}$ (CBR)")
    ax.set_ylabel("Kodak24 PSNR (dB) $\\uparrow$")
    ax.set_title("(a) Multi-Rate Bandwidth Scalability")
    ax.grid(True, alpha=0.22, linestyle=":")
    ax.legend(loc="lower right", fontsize=8.6)

    # (b) Exp D6 Higher-Order 3GPP 16-QAM Modulation @ Half Bandwidth (CBR = 1/256, 3,072 REs)
    ax = axes[0, 1]
    e6q = d2["exp_d6_16qam_cbr_1_256"]
    snrs16 = [4, 6, 8, 10, 12]
    sk16 = [f"{s}dB" for s in snrs16]
    for ak, lbl, col, ls, mk in [
        ("Uniform_16QAM_Hard", "Uniform 16-QAM + Hard", PALETTE["red_strong"], "--", "s"),
        ("Uniform_16QAM_Soft", "Uniform 16-QAM + $M_3$ Soft", PALETTE["orange"], "-.", "^"),
        (
            "TrajUEP_16QAM_Soft",
            "Traj-UEP 16-QAM + $M_3$ Soft ($\\gamma=0$)",
            PALETTE["blue_secondary"],
            "-",
            "o",
        ),
        (
            "TrajUEP_16QAM_Gamma075",
            "Traj-UEP 16-QAM + $M_3$ ($\\gamma=0.75$)",
            PALETTE["blue_main"],
            "-",
            "*",
        ),
    ]:
        ax.plot(
            snrs16,
            [e6q[sk][ak]["psnr"] for sk in sk16],
            color=col,
            linestyle=ls,
            marker=mk,
            lw=2.2,
            markersize=5.8,
            label=lbl,
        )
    ax.set_xlabel("Wireless Channel SNR (dB)")
    ax.set_ylabel("Kodak24 PSNR (dB) $\\uparrow$")
    ax.set_title("(b) 3GPP 16-QAM @ Half Symbols (3,072 REs, CBR=1/256)")
    ax.grid(True, alpha=0.22, linestyle=":")
    ax.legend(loc="lower right", fontsize=8.4)

    # (c) Exp D7 Realistic 3GPP TR 38.901 TDL-C Wideband OFDM + Imperfect DMRS CSI (SISO 120 km/h 16-QAM Waterfall)
    ax = axes[1, 0]
    e7 = d2["exp_d7_3gpp_tdlc_wideband_ofdm"]["configs"]
    c16 = e7["Nt1_Nr1_TDLC_120kmh_16QAM_CBR1_256"]
    s_tdl16 = [4, 6, 8, 10]
    sk_t16 = [f"{s}dB" for s in s_tdl16]
    ax.plot(
        s_tdl16,
        [c16[k]["arms"]["Uniform_Hard_EstCSI_NaiveDemap"]["psnr"] for k in sk_t16],
        color=PALETTE["red_strong"],
        ls="--",
        marker="s",
        lw=2.1,
        label="Uniform Hard (Est. CSI, Naive Demap.)",
    )
    ax.plot(
        s_tdl16,
        [c16[k]["arms"]["Ours_Adaptive_M3_EstCSI_NaiveDemap"]["psnr"] for k in sk_t16],
        color=PALETTE["orange"],
        ls="-.",
        marker="^",
        lw=2.0,
        label="Ours $M_3$ (Est. CSI, Naive $\\sigma_e^2=0$)",
    )
    ax.plot(
        s_tdl16,
        [c16[k]["arms"]["Ours_Adaptive_M3_EstCSI_HeteroDemap"]["psnr"] for k in sk_t16],
        color=PALETTE["blue_main"],
        ls="-",
        marker="o",
        lw=2.4,
        label="Ours $M_3$ (Est. CSI, Hetero. Demap.)",
    )
    ax.plot(
        s_tdl16,
        [c16[k]["arms"]["Oracle_Ours_PerfectCSI"]["psnr"] for k in sk_t16],
        color=PALETTE["green_3"],
        ls=":",
        marker="D",
        lw=1.9,
        label="Oracle Ours (Perfect CSI)",
    )
    ax.set_xlabel("3GPP TDL-C (120 km/h SISO) Slot SNR (dB)")
    ax.set_ylabel("Kodak24 PSNR (dB) $\\uparrow$")
    ax.set_title("(c) 3GPP TDL-C OFDM + Type-1 DMRS CSI (16-QAM, CBR=1/256)")
    ax.grid(True, alpha=0.22, linestyle=":")
    ax.legend(loc="lower right", fontsize=8.1)

    # (d) Zero-Bit Continuous Receiver RDP Trajectory on Kodak24
    ax = axes[1, 1]
    rdp = master["exp_p1b_zero_bit_continuous_rdp"]
    g_keys = ["gamma_0.00", "gamma_0.25", "gamma_0.50", "gamma_0.75", "gamma_1.00"]
    for sk, lbl, col, mk in [
        ("0dB", "SNR = 0 dB", PALETTE["red_strong"], "s"),
        ("2dB", "SNR = 2 dB", PALETTE["teal"], "^"),
        ("4dB", "SNR = 4 dB", PALETTE["blue_main"], "o"),
    ]:
        xs = [rdp[sk]["linear_interpolation_gamma"][gk]["lpips"] for gk in g_keys]
        ys = [rdp[sk]["linear_interpolation_gamma"][gk]["psnr"] for gk in g_keys]
        ax.plot(
            xs,
            ys,
            color=col,
            marker=mk,
            lw=2.3,
            markersize=6.0,
            label=f"{lbl} ($\\gamma \\in [0, 1]$)",
        )
        # Highlight gamma=0, 0.75, 1.0 on 4 dB curve
        if sk == "4dB":
            ax.annotate(
                "$\\gamma{=}0$ (MMSE)",
                (xs[0], ys[0]),
                xytext=(-64, -18),
                textcoords="offset points",
                fontsize=8.4,
                color=col,
                arrowprops=dict(arrowstyle="->", color=col, lw=0.9),
            )
            ax.annotate(
                "$\\gamma{=}0.75$ Sweet-Spot",
                (xs[3], ys[3]),
                xytext=(-8, 8),
                textcoords="offset points",
                fontsize=8.5,
                fontweight="bold",
                color=PALETTE["blue_main"],
            )
            ax.annotate(
                "$\\gamma{=}1$ (MAP)",
                (xs[4], ys[4]),
                xytext=(-18, -17),
                textcoords="offset points",
                fontsize=8.4,
                color=col,
            )
    ax.set_xlim(0.73, 0.34)
    ax.set_ylim(16.0, 20.68)
    ax.set_xlabel("Perceptual Distortion LPIPS ($\\leftarrow$ Worse  |  Better $\\rightarrow$)")
    ax.set_ylabel("Pixel Fidelity PSNR (dB) $\\uparrow$")
    ax.set_title("(d) Zero-Bit Receiver RDP Control ($z_\\gamma$, 0 Extra Bits)")
    ax.grid(True, alpha=0.22, linestyle=":")
    ax.legend(loc="lower left", fontsize=8.6)

    fig.tight_layout(pad=1.35)
    save_both(fig, "fig4_multicbr_16qam_tdlc_and_rdp")


def plot_fig5_visual_comparison_plate() -> None:
    """High-resolution 2-scene x 6-column Kodak24 (512x512) visual comparison plate with zoomed detail insets at SNR = 0 dB."""
    apply_style(10, 1.2)
    vis = np.load(RES_DIR / "cross_paradigm_visuals.npz")
    gt = vis["gt_kodak_512"]  # [4, 3, 512, 512] uint8 for kodak indices [0, 4, 14, 22]

    cols = [
        ("gt", "Ground Truth\n(512$\\times$512)"),
        ("BPG_5GNR_LDPC_6144RE_0dB", "BPG + 5G NR LDPC\n(Digital, Outage-Prone)"),
        ("Quantized_SDVAE_5GNR_LDPC_6144RE_0dB", "Quant. SD-VAE + LDPC\n(Digital One-Shot)"),
        ("Analog_SwinJSCC_Iso6144Sym_CBR1_128_0dB", "Official SwinJSCC\n(Analog Iso-CBR 1/128)"),
        ("Ours_NR_Adaptive_M3_Soft_Gamma0_0dB", "Ours ($\\gamma=0.0$)\nDistortion-Optimal"),
        ("Ours_NR_Adaptive_M3_Percep_Gamma1_0dB", "Ours ($\\gamma=1.0$)\nPerception-Optimal"),
    ]
    # Pick 2 iconic rich-detail Kodak scenes at SNR = 0 dB: idx 0 (kodim01 stone building/shutters) & idx 2 (kodim15 portrait)
    scenes = [
        (0, "Kodak kodim01 @ SNR = 0 dB (6,144 Complex Symbols, CBR = 1/128)", (168, 172, 128)),
        (2, "Kodak kodim15 @ SNR = 0 dB (6,144 Complex Symbols, CBR = 1/128)", (226, 152, 128)),
    ]

    fig, axes = plt.subplots(2, 6, figsize=(16.5, 6.2))
    for r_i, (s_idx, _, (cx, cy, csz)) in enumerate(scenes):
        gt_hwc = gt[s_idx].transpose(1, 2, 0)
        for c_i, (k_name, c_title) in enumerate(cols):
            ax = axes[r_i, c_i]
            img = gt_hwc if k_name == "gt" else vis[k_name][s_idx].transpose(1, 2, 0)
            ax.imshow(img)
            rect = Rectangle(
                (cx, cy), csz, csz, linewidth=1.4, edgecolor="#FFD700", facecolor="none"
            )
            ax.add_patch(rect)

            # Bottom-right zoomed inset (42% width/height)
            ins = ax.inset_axes([0.56, 0.02, 0.42, 0.42])
            ins.imshow(img[cy : cy + csz, cx : cx + csz])
            for sp in ins.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor("#FFD700")
                sp.set_linewidth(1.4)
            ins.set_xticks([])
            ins.set_yticks([])

            if k_name != "gt":
                mse = np.mean(((gt_hwc.astype(np.float32) - img.astype(np.float32)) / 255.0) ** 2)
                psnr_i = -10.0 * np.log10(max(mse, 1e-10))
                ax.text(
                    0.03,
                    0.96,
                    f"{psnr_i:.2f} dB",
                    transform=ax.transAxes,
                    va="top",
                    ha="left",
                    fontsize=8.8,
                    fontweight="bold",
                    color="white",
                    bbox=dict(
                        boxstyle="round,pad=0.2", facecolor="black", alpha=0.62, edgecolor="none"
                    ),
                )
            if r_i == 0:
                ax.set_title(c_title, fontsize=9.8, fontweight="bold", pad=5)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)

    fig.subplots_adjust(wspace=0.04, hspace=0.06)
    save_both(fig, "fig5_kodak24_visual_comparison_plate")


def plot_fig6_harq_and_fast_trajectory(data: dict) -> None:
    """Plot D8 mean forward overhead and D9 endpoint times at gamma=0.75."""
    apply_style(13, 1.7)
    fig = plt.figure(figsize=(14.4, 5.9))
    gs = fig.add_gridspec(
        2, 2, left=0.07, right=0.99, top=0.77, bottom=0.12, wspace=0.24, hspace=0.17
    )
    harq = fig.add_subplot(gs[:, 0])
    psnr = fig.add_subplot(gs[0, 1])
    lpips = fig.add_subplot(gs[1, 1], sharex=psnr)
    for ax, title in (
        (harq, "(a)  Stage-selective IR-HARQ · RV0 + RV2"),
        (psnr, "(b)  Few-step trajectories · 6,144 QPSK REs"),
    ):
        pos = ax.get_position()
        fig.text(
            pos.x0 + pos.width / 2, 0.985, title, ha="center", va="top", weight="bold", fontsize=14
        )
    for ax in (harq, psnr, lpips):
        ax.grid(axis="y", color=PALETTE["gray_light"], ls=":", lw=1)
        ax.set_axisbelow(True)

    snrs = [-4, -2, 0, 2, 4]
    rows = [data["exp_d8"]["Kodak24"][f"{snr}dB"]["arms"] for snr in snrs]
    proposed = "Proposed_Stage1_Gated_RV2_SoftDDCM"
    for arm, label, color, ls, marker in [
        (proposed, "Stage 1 RV2 (proposed)", "blue_main", "-", "o"),
        ("Stage3_Triggered_RV2_SoftDDCM", "Stage 3 RV2", "teal", "--", "s"),
        ("OneShot_Adaptive_SoftDDCM", "One-shot", "neutral", ":", "^"),
        ("BPG_5GNR_RV2_HARQ", "BPG + RV2 (gray)", "red_strong", "-.", "D"),
    ]:
        metric = "psnr" if arm.startswith("BPG") else "gamma0.75_psnr"
        y = [row[arm][metric]["mean"] for row in rows]
        harq.plot(
            snrs,
            y,
            color=PALETTE[color],
            label=label,
            ls=ls,
            lw=2.6,
            marker=marker,
            ms=8 if marker == "s" else 7,
            markerfacecolor="white" if marker == "s" else PALETTE[color],
            mew=1.6,
        )
    for snr, row in zip(snrs[1:-1], rows[1:-1]):
        arm = row[proposed]
        overhead = 100 * (arm["expected_re"]["mean"] / data["initial_re"] - 1)
        harq.annotate(
            f"+{overhead:.2f}%",
            (snr, arm["gamma0.75_psnr"]["mean"]),
            xytext=(-10, 14),
            textcoords="offset points",
            ha="center",
            weight="bold",
            color=PALETTE["blue_main"],
            fontsize=12,
        )
    harq.set(
        xlabel="Channel SNR (dB)",
        ylabel="Kodak24 PSNR (dB)",
        xticks=snrs,
        ylim=(12.3, 21.6),
        yticks=[13, 15, 17, 19, 21],
    )

    # Two aligned scales keep lower-is-better LPIPS separate from PSNR.
    schedules = [data["exp_d9"][f"Sched_{n}step"] for n in (8, 12, 16, 28)]
    for batch, ls in ((1, "-"), (4, "--")):
        x = [
            s["Kodak24"]["latency"][f"batch_{batch}"]["rx_gamma075"]["mean_ms_per_image"]
            for s in schedules
        ]
        for snr, color, marker in ((4, "blue_main", "o"), (0, "red_strong", "s")):
            metrics = [s["Kodak24"]["wireless"][f"{snr}dB"]["metrics"] for s in schedules]
            for ax, metric in ((psnr, "psnr"), (lpips, "lpips")):
                y = [m[f"gamma0.75_{metric}"]["mean"] for m in metrics]
                ax.plot(
                    x,
                    y,
                    ls=ls,
                    lw=2.3,
                    marker=marker,
                    ms=7,
                    mew=1.8,
                    color=PALETTE[color],
                    mfc="white" if batch == 4 else PALETTE[color],
                    label=f"{snr} dB, batch {batch}",
                )
                if ax is psnr and snr == 4:
                    for t, value, sched in zip(x, y, schedules):
                        steps = sched["config"]["S_tot"]
                        # The batch-4 endpoint sits just below the batch-1 line.
                        offset = -18 if batch == 4 and steps == 28 else 9
                        ax.annotate(
                            str(steps),
                            (t, value),
                            xytext=(0, offset),
                            textcoords="offset points",
                            ha="center",
                            weight="bold",
                            color=PALETTE[color],
                            fontsize=11.5,
                        )
    psnr.set(ylabel="PSNR (dB)", ylim=(17, 21.25), yticks=[17.5, 18.5, 19.5, 20.5])
    psnr.tick_params(labelbottom=False)
    lpips.set(
        ylabel="LPIPS",
        xlabel="A800 RX time (ms/image, log scale)",
        ylim=(0.385, 0.735),
        yticks=[0.4, 0.5, 0.6, 0.7],
    )
    lpips.set_xscale("log")
    lpips.set_xlim(129, 1070)
    ticks = [150, 200, 300, 400, 600, 800, 1000]
    lpips.set_xticks(ticks, labels=[str(t) for t in ticks])
    lpips.minorticks_off()
    for ax in (harq, psnr):
        pos = ax.get_position()
        ax.legend(
            loc="center",
            ncol=2,
            bbox_to_anchor=(pos.x0 + pos.width / 2, 0.855),
            bbox_transform=fig.transFigure,
            columnspacing=1.6,
            handlelength=2.8,
        )
    save_both(fig, "fig6_harq_and_fast_trajectory")


def main() -> None:
    master = json.loads((RES_DIR / "kodak24_main.json").read_text())
    add = json.loads((RES_DIR / "adaptive_7snr.json").read_text())
    d0 = json.loads((RES_DIR / "syndrome_and_coco100.json").read_text())
    d2 = json.loads((RES_DIR / "cross_paradigm_and_tdlc.json").read_text())

    plot_fig2_mechanism_and_calibration(add, d0)
    plot_fig3_cross_paradigm_and_3datasets(d0, d2)
    plot_fig4_multicbr_16qam_tdlc_rdp(master, d2)
    plot_fig5_visual_comparison_plate()
    plot_fig6_harq_and_fast_trajectory(
        json.loads((RES_DIR / "harq_and_fast_trajectory.json").read_text())
    )
    print("[plot_figures] Rendered fig2..fig6 (PDF + 300-DPI PNG) successfully!")


if __name__ == "__main__":
    main()
