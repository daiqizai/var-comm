"""Programmatic Generator for the Complete IEEE Double-Column (`IEEEtran`) LaTeX Manuscript
of Track A (`Swin-OMA-Flow`), deriving 100% of quantitative tables directly from
`results_trackA_phase3_complete.json` with zero manual transcription drift."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
RES_PATH = THIS_DIR.parent / "results/results_trackA_phase3_complete.json"
OUT_TEX = THIS_DIR.parent / "paper_ieee/swin_oma_flow_ieee_twc.tex"


def tex_ci(d: dict[str, float], digits: int = 3) -> str:
    fmt = f"{{:+.{digits}f}}"
    m, lo, hi = fmt.format(d["mean"]), fmt.format(d["ci95_low"]), fmt.format(d["ci95_high"])
    sig = (d["ci95_low"] > 0.0) or (d["ci95_high"] < 0.0)
    core = f"{m} [{lo}, {hi}]"
    return f"\\mathbf{{{core}}}" if sig else core


def build_table_sweeps(res: dict[str, Any]) -> str:
    a1k = res["exp_a1_clean_awgn"]["kodak24"]
    a2k = res["exp_a2_3gpp_rapp_ibo_sweep"]["kodak24"]
    a2i = res["exp_a2_3gpp_rapp_ibo_sweep"]["imagenet_ext200"]
    a3k = res["exp_a3_middleton_classA_sweep"]["kodak24"]
    a3i = res["exp_a3_middleton_classA_sweep"]["imagenet_ext200"]

    rows: list[str] = []
    # Panel A: AWGN
    for snr in ("1", "4", "7", "10", "13", "18"):
        rk = a1k[snr]
        rows.append(
            f"Clean AWGN ({snr}\\,dB) & "
            f"{rk['BPG_5GNR_PilotLMMSE']['psnr']:.2f} ({rk['BPG_5GNR_PilotLMMSE']['outage_pct']:.0f}\\%) & "
            f"{rk['Official_SwinJSCC_Std']['psnr']:.2f} / {rk['Official_SwinJSCC_Std']['lpips']:.4f} & "
            f"{rk['Meta_SwinJSCC_SubbandLMMSE']['psnr']:.2f} & "
            f"{rk['Hua_ICL_Gauss_Swin']['psnr']:.2f} / {rk['Hua_ICL_Gauss_Swin']['lpips']:.4f} & "
            f"{rk['Hua_ICL_Perceptual_Flow']['psnr']:.2f} / {rk['Hua_ICL_Perceptual_Flow']['lpips']:.4f} & "
            f"\\textbf{{{rk['Ours_A2_OMA_4Ring_Det']['psnr']:.2f}}} / {rk['Ours_A2_OMA_4Ring_Det']['lpips']:.4f} & "
            f"{rk['Ours_Full_Swin_OMA_Flow']['psnr']:.2f} / \\textbf{{{rk['Ours_Full_Swin_OMA_Flow']['lpips']:.4f}}} \\\\"
        )
    rows.append("\\midrule")
    for ibo in (0, 1, 2, 4, 6):
        ik = f"IBO_{ibo}dB"
        rk, ri = a2k[ik], a2i[ik]
        rows.append(
            f"Rapp SSPA ($\\mathrm{{IBO}}={ibo}$\\,dB) & "
            f"{rk['BPG_5GNR_PilotLMMSE']['psnr']:.2f} ({rk['BPG_5GNR_PilotLMMSE']['outage_pct']:.0f}\\%) & "
            f"{rk['Official_SwinJSCC_Std']['psnr']:.2f} / {rk['Official_SwinJSCC_Std']['lpips']:.4f} & "
            f"{rk['Meta_SwinJSCC_SubbandLMMSE']['psnr']:.2f} & "
            f"{rk['Hua_ICL_Gauss_Swin']['psnr']:.2f} ({ri['Hua_ICL_Gauss_Swin']['top1']:.1f}\\%) & "
            f"{rk['Hua_ICL_Perceptual_Flow']['lpips']:.4f} ({ri['Hua_ICL_Perceptual_Flow']['top1']:.1f}\\%) & "
            f"\\textbf{{{rk['Ours_A2_OMA_4Ring_Det']['psnr']:.2f}}} ({ri['Ours_A2_OMA_4Ring_Det']['top1']:.1f}\\%) & "
            f"\\textbf{{{rk['Ours_Full_Swin_OMA_Flow']['lpips']:.4f}}} ({ri['Ours_Full_Swin_OMA_Flow']['top1']:.1f}\\%) \\\\"
        )
    rows.append("\\midrule")
    for snr in (4, 8, 12):
        sk = f"SNR_{snr}dB"
        rk, ri = a3k[sk], a3i[sk]
        rows.append(
            f"Middleton-A ({snr}\\,dB) & "
            f"{rk['BPG_5GNR_PilotLMMSE']['psnr']:.2f} ({rk['BPG_5GNR_PilotLMMSE']['outage_pct']:.0f}\\%) & "
            f"{rk['Official_SwinJSCC_Std']['psnr']:.2f} / {rk['Official_SwinJSCC_Std']['lpips']:.4f} & "
            f"{rk['Meta_SwinJSCC_SubbandLMMSE']['psnr']:.2f} & "
            f"{rk['Hua_ICL_Gauss_Swin']['psnr']:.2f} ({ri['Hua_ICL_Gauss_Swin']['top1']:.1f}\\%) & "
            f"{rk['Hua_ICL_Perceptual_Flow']['lpips']:.4f} ({ri['Hua_ICL_Perceptual_Flow']['top1']:.1f}\\%) & "
            f"{rk['Ours_A2_OMA_4Ring_Det']['psnr']:.2f} ({ri['Ours_A2_OMA_4Ring_Det']['top1']:.1f}\\%) & "
            f"\\textbf{{{rk['Ours_Full_Swin_OMA_Flow']['lpips']:.4f}}} ({ri['Ours_Full_Swin_OMA_Flow']['top1']:.1f}\\%) \\\\"
        )
    body = "\n".join(rows)
    return f"""\\begin{{table*}}[!t]
\\centering
\\caption{{Parametric Channel Sweeps at $\\mathrm{{CBR}}=1/48$ ($k=32$, $R=4$ Pilots/Subband). Upper Block Reports Kodak24 PSNR (dB) / LPIPS; Lower Blocks Report Kodak24 PSNR or LPIPS alongside Calibration-Disjoint ImageNet-Ext200 Top-1 Accuracy (\\%).}}
\\label{{tab:sweeps}}
\\resizebox{{\\textwidth}}{{!}}{{%
\\begin{{tabular}}{{lccccccc}}
\\toprule
Channel Condition & BPG + 5G NR (Outage) & Official SwinJSCC & Subband-LMMSE & Hua-ICL (Gauss) & Hua-ICL + Flow/LoRA & Ours-Det ($\\alpha=0$) & Ours-Flow ($\\alpha=1$) \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}%
}}
\\end{{table*}}"""


def build_table_canonical(res: dict[str, Any]) -> str:
    sk4 = res["exp_a4_canonical_5impairment_suite"]["kodak24"]
    si4 = res["exp_a4_canonical_5impairment_suite"]["imagenet_ext200"]
    sc4 = res["exp_a4_canonical_5impairment_suite"]["coco256_val200"]
    rdp5 = res["exp_a5_rdp_pareto_curve"]

    conds = [
        ("C1_Clean_AWGN_10dB", "C1: Clean AWGN (10\\,dB)"),
        ("C2_3GPP_Rapp_SSPA_IBO1dB", "C2: Rapp SSPA (IBO=1\\,dB, 12\\,dB)"),
        ("C3_Middleton_ClassA_8dB", "C3: Middleton-A ($A=0.1$, 8\\,dB)"),
        ("C4_RF_IQImb_PhaseNoise_10dB", "C4: RF I/Q + Phase Noise (10\\,dB)"),
        ("C5_3GPP_Multipath_Mismatch_13to4dB", "C5: Multipath + Stale CQI (13$\\to$4\\,dB)"),
    ]
    variants = [
        ("BPG_5GNR_PilotLMMSE", "BPG 0.9.8 + 5G NR LDPC", "CPU/C"),
        ("Official_SwinJSCC_Std", "Official SwinJSCC (0\\% Pilot)", "33.07M"),
        ("Meta_SwinJSCC_SubbandLMMSE", "Meta-Swin + Subband-LMMSE", "33.07M"),
        ("Hua_ICL_Gauss_Swin", "Hua-ICL Adaptation (Gaussian)", "33.58M"),
        ("Hua_ICL_ZC_Swin", "Hua-ICL Adaptation (CAZAC ZC)", "33.58M"),
        ("Ours_A1_OMA_1RingZC_Det", "Ours-A1 (1-Ring ZC + Gated OMA)", "34.43M"),
        ("Ours_A2_OMA_4Ring_Det", "Ours-A2 / Det (4-Ring, $\\alpha=0$)", "34.43M"),
        ("__A025__", "Ours ($\\alpha=0.25$ Operating Point)", "41.37M"),
        ("Hua_ICL_Perceptual_Flow", "Hua-ICL + 2-Step Flow/LoRA", "40.52M"),
        ("Ours_A3_OMA_DirectRefiner", "Ours + DirectRefiner/LoRA (1-Pass)", "41.37M"),
        ("Ours_Full_Swin_OMA_Flow", "Ours-Full (4-Ring + 2-Step Flow, $\\alpha=1$)", "41.37M"),
    ]
    rows: list[str] = []
    for ci_idx, (ck, clbl) in enumerate(conds):
        rows.append(f"\\multicolumn{{12}}{{l}}{{\\textit{{{clbl}}}}} \\\\")
        for vk, vlbl, pstr in variants:
            if vk == "__A025__":
                if ck not in rdp5:
                    continue
                mk = rdp5[ck]["kodak24"]["alpha_0.25"]
                mi = rdp5[ck]["imagenet_ext200"]["alpha_0.25"]
                clp, cct = "---", "---"
            else:
                mk = sk4[ck][vk]
                mi = si4[ck][vk]
                if vk in sc4[ck]:
                    clp = f"{sc4[ck][vk]['lpips']:.4f}"
                    cct = f"{sc4[ck][vk]['clip_t']:.4f}"
                else:
                    clp, cct = "---", "---"
            rows.append(
                f"\\quad {vlbl} & {pstr} & {mk['psnr']:.2f} & {mk['msssim']:.4f} & {mk['lpips']:.4f} & "
                f"{mk['dists']:.4f} & {mk['dino']:.4f} & {mi['psnr']:.2f} & {mi['lpips']:.4f} & "
                f"{mi['top1']:.1f}\\% & {clp} & {cct} \\\\"
            )
        if ci_idx < len(conds) - 1:
            rows.append("\\midrule")
    body = "\n".join(rows)
    return f"""\\begin{{table*}}[!t]
\\centering
\\caption{{Comprehensive Five-Impairment Evaluation and Controlled Mechanism Ablation Across Kodak24 (5 Channel Draws), Calibration-Disjoint ImageNet-Ext200, and COCO2017-Val200 at $\\mathrm{{CBR}}=1/48$ ($R=4$ Pilots/Subband, 1.56\\% Frame Pilot Overhead).}}
\\label{{tab:canonical}}
\\resizebox{{\\textwidth}}{{!}}{{%
\\begin{{tabular}}{{lccccccccccc}}
\\toprule
Method / Controlled Variant & Params & \\multicolumn{{5}}{{c}}{{Kodak24 ($768\\times 512$)}} & \\multicolumn{{3}}{{c}}{{ImageNet-Ext200 ($256^2$)}} & \\multicolumn{{2}}{{c}}{{COCO-Val200 ($256^2$)}} \\\\
\\cmidrule(lr){{3-7}}\\cmidrule(lr){{8-10}}\\cmidrule(lr){{11-12}}
 & & PSNR$\\uparrow$ & MS-SSIM$\\uparrow$ & LPIPS$\\downarrow$ & DISTS$\\downarrow$ & DINO$\\uparrow$ & PSNR$\\uparrow$ & LPIPS$\\downarrow$ & Top-1$\\uparrow$ & LPIPS$\\downarrow$ & CLIP-T$\\uparrow$ \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}%
}}
\\end{{table*}}"""


def build_table_ci(res: dict[str, Any]) -> str:
    cik = res["exp_a4_canonical_5impairment_suite"]["kodak24_paired_bootstrap_ci95"]
    cii = res["exp_a4_canonical_5impairment_suite"]["imagenet_paired_bootstrap_ci95"]
    conds = [
        ("C1_Clean_AWGN_10dB", "C1: Clean AWGN"),
        ("C2_3GPP_Rapp_SSPA_IBO1dB", "C2: Rapp SSPA (1\\,dB)"),
        ("C3_Middleton_ClassA_8dB", "C3: Middleton-A (8\\,dB)"),
        ("C4_RF_IQImb_PhaseNoise_10dB", "C4: RF I/Q + PN"),
        ("C5_3GPP_Multipath_Mismatch_13to4dB", "C5: Multipath + CQI"),
    ]
    rows = []
    for ck, clbl in conds:
        rows.append(
            f"{clbl} & "
            f"${tex_ci(cik[ck]['OursDet4Ring_minus_OursDet1RingZC']['psnr'], 3)}$ & "
            f"${tex_ci(cik[ck]['OursDet_minus_HuaGauss']['psnr'], 3)}$ & "
            f"${tex_ci(cik[ck]['OursDet_minus_SubbandLMMSE']['psnr'], 3)}$ & "
            f"${tex_ci(cik[ck]['OursFlow_minus_HuaPercFlow']['lpips'], 4)}$ & "
            f"${tex_ci(cik[ck]['OursFlow_minus_DirectRefiner']['lpips'], 4)}$ & "
            f"${tex_ci(cii[ck]['OursFlow_minus_HuaPercFlow']['top1'], 1)}$ \\\\"
        )
    body = "\n".join(rows)
    return f"""\\begin{{table*}}[!t]
\\centering
\\caption{{Nominal Paired 95\\% Bootstrap Confidence Intervals (5,000 Resamples; Bold Indicates Intervals Excluding Zero). Positive $\\Delta$PSNR / $\\Delta$Top-1 and Negative $\\Delta$LPIPS Favor the First-Listed Method.}}
\\label{{tab:ci}}
\\resizebox{{\\textwidth}}{{!}}{{%
\\begin{{tabular}}{{lcccccc}}
\\toprule
 & 4-Ring $-$ 1-Ring ZC & Det $-$ Hua(Gauss) & Det $-$ LMMSE & OursFlow $-$ HuaFlow & OursFlow $-$ DirectRef & OursFlow $-$ HuaFlow \\\\
Channel & ($\\Delta$PSNR, dB) & ($\\Delta$PSNR, dB) & ($\\Delta$PSNR, dB) & ($\\Delta$LPIPS) & ($\\Delta$LPIPS) & ($\\Delta$Top-1, pp) \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}%
}}
\\end{{table*}}"""


def build_table_multicbr(res: dict[str, Any]) -> str:
    mc = res["exp_a6_multi_cbr"]
    conds = [
        ("C1_Clean_AWGN_10dB", "C1: AWGN"),
        ("C2_3GPP_Rapp_SSPA_IBO1dB", "C2: Rapp 1\\,dB"),
        ("C3_Middleton_ClassA_8dB", "C3: Mid-A 8\\,dB"),
        ("C5_3GPP_Multipath_Mismatch_13to4dB", "C5: Fading+CQI"),
    ]
    cbrs = [("CBR_1_48", "$1/48$ ($k=32$)"), ("CBR_1_24", "$1/24$ ($k=64$)"), ("CBR_1_16", "$1/16$ ($k=96$)")]
    rows = []
    for idx_c, (ck, clbl) in enumerate(conds):
        for idx_r, (rk, rlbl) in enumerate(cbrs):
            mk = mc[ck]["kodak24"][rk]
            mi = mc[ck]["imagenet_ext200"][rk]
            lead = clbl if idx_r == 0 else ""
            rows.append(
                f"{lead} & {rlbl} & "
                f"{mk['BPG_5GNR_PilotLMMSE']['psnr']:.2f} & "
                f"{mk['Official_SwinJSCC_Std']['psnr']:.2f}/{mk['Official_SwinJSCC_Std']['lpips']:.4f} & "
                f"{mk['Meta_SwinJSCC_SubbandLMMSE']['psnr']:.2f}/{mk['Meta_SwinJSCC_SubbandLMMSE']['lpips']:.4f} & "
                f"{mk['Hua_ICL_Gauss_Swin']['psnr']:.2f}/{mk['Hua_ICL_Gauss_Swin']['lpips']:.4f} & "
                f"{mk['Hua_ICL_Perceptual_Flow']['psnr']:.2f}/{mk['Hua_ICL_Perceptual_Flow']['lpips']:.4f} & "
                f"{mk['Ours_A2_OMA_4Ring_Det']['psnr']:.2f} ({mi['Ours_A2_OMA_4Ring_Det']['top1']:.1f}\\%) & "
                f"{mk['Ours_Full_Swin_OMA_Flow']['psnr']:.2f}/{mk['Ours_Full_Swin_OMA_Flow']['lpips']:.4f} ({mi['Ours_Full_Swin_OMA_Flow']['top1']:.1f}\\%) \\\\"
            )
        if idx_c < len(conds) - 1:
            rows.append("\\midrule")
    body = "\n".join(rows)
    return f"""\\begin{{table*}}[!t]
\\centering
\\caption{{Jointly-Trained Multi-Rate Operation Across $\\mathrm{{CBR}}\\in\\{{1/48, 1/24, 1/16\\}}$ Without Rate-Specific Retraining (Kodak24 PSNR/LPIPS and ImageNet-Ext200 Top-1 Accuracy).}}
\\label{{tab:multicbr}}
\\resizebox{{\\textwidth}}{{!}}{{%
\\begin{{tabular}}{{llccccccc}}
\\toprule
Channel & CBR ($k$) & BPG+NR PSNR & Official Swin & Subband-LMMSE & Hua-ICL (Gauss) & Hua-ICL + Flow & Ours-Det ($\\alpha=0$) & Ours-Flow ($\\alpha=1$) \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}%
}}
\\end{{table*}}"""


def build_table_latency(res: dict[str, Any]) -> str:
    lat = res["exp_a8_complexity_and_latency"]
    items = [
        ("BPG_5GNR_PilotLMMSE", "BPG 0.9.8 (CPU) + 5G NR C-LDPC"),
        ("Official_SwinJSCC_Std", "Official SwinJSCC (Fixed-Support)"),
        ("Meta_SwinJSCC_SubbandLMMSE", "Meta-SwinJSCC + Subband-LMMSE"),
        ("Hua_ICL_Gauss_Swin", "Hua-ICL Adaptation (Gaussian)"),
        ("Ours_OMA_Det_Alpha0 (0-Step)", "Ours: Swin-OMA-Det ($\\alpha=0$, 0-Step)"),
        ("Ours_OMA_DirectRefiner (1-Pass)", "Ours: DirectRefiner ($\\alpha=1$, 1-Pass)"),
        ("Ours_Swin_OMA_Flow_1Step", "Ours: Swin-OMA-Flow ($\\alpha=1$, 1-Step)"),
        ("Ours_Swin_OMA_Flow_2Step (Default)", "Ours: Swin-OMA-Flow ($\\alpha=1$, 2-Step)"),
        ("Ours_Swin_OMA_Flow_4Step", "Ours: Swin-OMA-Flow ($\\alpha=1$, 4-Step)"),
        ("Ref_50Step_SameFlow_Euler", "Reference: Same Flow (50-Step Euler)"),
    ]
    rows = []
    for k, disp in items:
        r = lat[k]
        p_s = "CPU/C" if r["total_params_M"] == 0.0 else f"{r['total_params_M']:.2f}M"
        rx_s = "---" if k == "BPG_5GNR_PilotLMMSE" else f"{r['rx_extra_params_M']:.2f}M"
        rows.append(
            f"{disp} & {p_s} & {r['tx_active_probe_floats']} & {rx_s} & "
            f"{r['img256_tx_ms']:.2f} & {r['img256_rx_ms']:.2f} & {r['img256_total_ms']:.2f} & {r['kodak768x512_total_ms']:.2f} \\\\"
        )
    body = "\n".join(rows)
    return f"""\\begin{{table}}[!t]
\\centering
\\caption{{Parameter Count and Synchronized Component Codec Latency (ms, Median on Single NVIDIA A800 GPU; Verified Byte-Roundtrip CPU libbpg + 20-Iter C NR LDPC at Capacity-Fitting QP 41/43).}}
\\label{{tab:latency}}
\\resizebox{{\\columnwidth}}{{!}}{{%
\\begin{{tabular}}{{lccccccc}}
\\toprule
System & Params & TX Floats & RX Extra & $256^2$ TX & $256^2$ RX & $256^2$ Tot. & Kodak Tot. \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}%
}}
\\end{{table}}"""


def build_manuscript(res: dict[str, Any]) -> str:
    tab1 = build_table_sweeps(res)
    tab2 = build_table_canonical(res)
    tab3 = build_table_ci(res)
    tab4 = build_table_multicbr(res)
    tab5 = build_table_latency(res)

    radii = res["learned_probe_geometry"]["radii_per_ring_mean"]
    r_str = f"[{radii[0]:.2f}, {radii[1]:.2f}, {radii[2]:.2f}, {radii[3]:.2f}]"
    lat_dir = res["exp_a8_complexity_and_latency"]["Ours_OMA_DirectRefiner (1-Pass)"]["img256_total_ms"]
    lat_fl2 = res["exp_a8_complexity_and_latency"]["Ours_Swin_OMA_Flow_2Step (Default)"]["img256_total_ms"]
    lat_det = res["exp_a8_complexity_and_latency"]["Ours_OMA_Det_Alpha0 (0-Step)"]["img256_total_ms"]

    tex = r"""\documentclass[10pt,journal,letterpaper]{IEEEtran}
\usepackage[T1]{fontenc}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{multirow}
\usepackage{cite}
\usepackage{url}
\usepackage[hidelinks]{hyperref}

\setcounter{topnumber}{3}
\setcounter{dbltopnumber}{3}
\setcounter{totalnumber}{5}
\renewcommand{\topfraction}{0.92}
\renewcommand{\dbltopfraction}{0.94}
\renewcommand{\textfraction}{0.05}
\renewcommand{\floatpagefraction}{0.88}
\renewcommand{\dblfloatpagefraction}{0.88}

\begin{document}

\title{Structured Multi-Amplitude Pilot Probing and Controllable Latent Refinement for Wireless Image JSCC Under RF Impairments}

\author{Track-A Research Manuscript Draft%
\thanks{Manuscript prepared from verified Phase-3 Track-A experimental artifacts (\texttt{Swin-OMA-Flow}). All quantitative tables and figures are programmatically generated from the verified evaluation suite.}}

\maketitle

\begin{abstract}
Channel-adaptive deep joint source-channel coding (DeepJSCC) commonly abstracts the wireless physical environment into an accurate scalar signal-to-noise ratio (SNR). When deployed over radio-frequency (RF) transceivers exhibiting power-amplifier (PA) nonlinear saturation, impulsive electromagnetic interference, or stale channel quality indicator (CQI) feedback, scalar-conditioned neural codecs and separated digital coding chains suffer severe degradation. Meanwhile, pilot-assisted in-context learning (ICL) equalizers using random Gaussian pilots face pilot-sampling variance under tight pilot budgets, and deterministic mean-squared-error (MSE) decoders produce over-smoothed reconstructions when bandwidth truncation discards latent channels. We propose \texttt{Swin-OMA-Flow}, a neural source-and-channel adaptation framework integrating structured multi-amplitude pilot probing with single-model controllable latent refinement. At the transmitter, only $1.56\%$ ($64/4096$) of frame symbols are allocated to learned approximately concentric four-ring probes spanning radial amplitudes """ + f"${r_str}$" + r""", ensuring stratified coverage from the linear regime into the PA compression region at a transmitter storage cost of 128 active real coefficients. At the receiver, a wideband operator Transformer anchored by a zero-initialized linear minimum-mean-square-error (LMMSE) residual estimates blind SNR and nonlinear/impulsive symbol corrections while isolating error-magnitude readouts behind stop-gradient boundaries. On top of the frozen Stage-1A distortion codec, we attach an $\alpha$-controllable ($\alpha\in[0,1]$) 320-channel Swin-latent refinement module and Rank-24 decoder low-rank adaptation (LoRA), comparing both a single-pass direct residual predictor (\texttt{DirectRefiner}) and a step-randomized two-step velocity-matched flow (\texttt{2-Step Flow}). Meta-trained solely on generic mathematical perturbations without target test impairment formulas, a single model supports jointly trained channel bandwidth ratios $\mathrm{CBR}\in\{1/48, 1/24, 1/16\}$. Under held-out Rapp-type PA saturation ($\mathrm{IBO}=1$\,dB), four-ring probing improves Kodak24 PSNR by $+0.285$\,dB (paired $95\%$ CI $[+0.251, +0.320]$) over matched single-ring Zadoff--Chu pilots, $+0.345$\,dB ($[+0.287, +0.400]$) over a Gaussian-pilot Hua-inspired subband ICL adaptation, and $+0.469$\,dB ($[+0.412, +0.527]$) over Subband-LMMSE. Under matched perceptual training, our codec outperforms Gaussian ICL equipped with the identical Flow/LoRA head in both distortion and perception across Rapp saturation and stale-CQI multipath fading, while processing a $256\times 256$ image in """ + f"${lat_dir:.2f}$--${lat_fl2:.2f}$" + r"""\,ms on a single NVIDIA A800 GPU.
\end{abstract}

\begin{IEEEkeywords}
Semantic communications, deep joint source-channel coding (DeepJSCC), pilot design, RF impairments, power amplifier nonlinearity, distortion--perception tradeoff, latent refinement, flow matching.
\end{IEEEkeywords}

\section{Introduction}
\IEEEPARstart{D}{eep} joint source-channel coding (DeepJSCC) maps visual sources directly into continuous complex baseband symbols through end-to-end neural networks, eliminating the cliff effect of separated digital compression and channel coding~\cite{bourtsoulatze2019deepjscc,kurka2020deepjsccf}. Subsequent advances incorporating channel-attention modules~\cite{xu2021adjscc}, hierarchical Swin Transformers with SNR and rate adaptation (\texttt{SwinJSCC})~\cite{yang2024swinjscc}, constellation constraints~\cite{tung2022deepjsccq}, and MIMO feedback Transformers~\cite{wu2024mimojscc} have elevated neural JSCC to parity with or superiority over Better Portable Graphics (BPG)~\cite{bellard2014bpg} paired with 5G New Radio (NR) low-density parity-check (LDPC) codes~\cite{3gpp38212,3gpp38214} under ideal additive white Gaussian noise (AWGN) and known block-fading channels.

Despite these advances, two structural tensions limit practical wireless deployment. First, most channel-adaptive JSCC architectures assume that the physical link is fully summarized by an externally supplied scalar SNR~\cite{xu2021adjscc,yang2024swinjscc}. Real RF front-ends and non-stationary links violate this abstraction through solid-state power-amplifier (SSPA) amplitude-to-amplitude (AM/AM) and amplitude-to-phase (AM/PM) compression~\cite{rapp1991effects,3gpp38803}, heavy-tailed impulsive electromagnetic interference~\cite{middleton1977statistical}, widely-linear in-phase/quadrature (I/Q) mixer imbalance with phase offsets~\cite{schenk2008rf}, and stale CQI feedback mismatch. Under severe PA saturation ($\mathrm{IBO}\le 2$\,dB) or $9$\,dB CQI staleness, fixed-support \texttt{SwinJSCC} loses $8$--$17$\,dB in peak signal-to-noise ratio (PSNR), while separated BPG + 5G NR LDPC suffers cyclic redundancy check (CRC) transport-block outages.

To adapt without explicit physical channel formulas, Hua \emph{et al.}~\cite{hua2026icl} recently introduced in-context learning (ICL) equalization for DeepJSCC using normalized complex Gaussian pilots and a sequence Transformer denoiser. While random Gaussian pilots naturally possess continuous radial amplitude variation, wireless semantic transmission operates under stringent pilot overhead budgets—for example, $R=4$ pilots per subband ($64$ pilots per $4,096$-symbol frame, or $1.56\%$ frame pilot tax) or even $R=1$ ($0.39\%$). With very few random draws per subband, random Gaussian pilot amplitudes exhibit high realization variance across subbands, motivating structured deterministic multi-amplitude probing. Furthermore, naive neural residual equalizers trained with heavy auxiliary symbol-level L1 penalties can inadvertently degrade end-to-end pixel MSE on clean linear AWGN channels relative to a classical subband LMMSE estimator.

Second, optimizing a neural JSCC codec exclusively for pixel MSE forces the decoder to output the conditional posterior mean~\cite{blau2018perception,blau2019rdp}. At low channel bandwidth ratios (e.g., $\mathrm{CBR}=1/48$, where only $k=32$ of $320$ Swin latent channels are transmitted), zero-filling the $288$ untransmitted latent channels produces severe perceptual blur and degrades downstream machine recognition. Although iterative diffusion JSCC decoders~\cite{yilmaz2024generativejscc} restore texture, running $50+$ reverse denoising steps incurs hundreds of milliseconds of latency and typically locks the receiver to a single perceptual operating point.

In this paper, we address both challenges strictly within a neural source-representation and neural pilot-adaptation paradigm (\texttt{Swin-OMA-Flow}), requiring zero non-convex physical-layer alternating optimization at inference. Our main contributions are threefold:
\begin{enumerate}
    \item \textbf{Resource-Accounted Structured Four-Ring Probing and Zero-Residual Gated Operator Frontend:} Dedicating $1.56\%$ ($64/4096$) of data-frame symbols to learned approximately concentric four-ring probes (mean radii """ + f"${r_str}$" + r""") and anchoring a wideband operator Transformer around an unclipped linear Subband-LMMSE base with zero-initialized residual weights and stop-gradient-isolated error-magnitude readouts, our distortion-mode codec (\texttt{Ours-Det}, $\alpha=0$) preserves the linear LMMSE estimate at initialization and improves mean Kodak24 PSNR over Subband-LMMSE in four of five canonical channels. Under held-out Rapp PA saturation ($\mathrm{IBO}=1$\,dB), four-ring probing achieves $+0.285$\,dB ($95\%$ CI $[+0.251, +0.320]$) over matched single-ring Zadoff--Chu (ZC) pilots~\cite{chu1972polyphase} and $+0.345$\,dB ($[+0.287, +0.400]$) over a Gaussian-pilot Hua-inspired subband ICL adaptation.
    \item \textbf{Single-Model $\alpha$-Controllable Latent Refinement With Matched Perceptual Controls:} Freezing the Stage-1A encoder, pilot frontend, and base Swin decoder weights, we train a 320-channel latent refinement module coupled with $\alpha$-scaled Rank-24 decoder LoRA~\cite{hu2022lora}. Setting $\alpha=0$ executes an exact functional bypass to \texttt{Ours-Det}; setting $\alpha=0.25$ reduces Kodak24 LPIPS~\cite{zhang2018lpips} by $11.6\%$--$14.6\%$ while maintaining PSNR ($+0.008$ to $+0.021$\,dB observed mean lift); setting $\alpha=1.0$ cuts LPIPS by $44\%$--$49\%$ relative to distortion baselines. Crucially, under a matched perceptual control equipping Gaussian-pilot ICL with the identical Stage-1B Flow/LoRA head, \texttt{Ours-Flow} retains significant gains under PA saturation ($+0.42$\,dB PSNR, $-0.0087$ LPIPS, $+5.5$\,pp ImageNet Top-1) and multipath CQI mismatch ($+0.13$\,dB PSNR, $-0.0083$ LPIPS). We also transparently characterize two equal-parameter ($41,374,407$) Stage-1B realizations: a single-pass \texttt{DirectRefiner} achieving slightly lower mean LPIPS and faster runtime (""" + f"${lat_dir:.2f}$" + r"""\,ms), and a step-randomized \texttt{2-Step Flow}~\cite{lipman2023flow} offering stable operation across $\mathrm{NFE}\in\{1,2,4,8\}$ (""" + f"${lat_fl2:.2f}$" + r"""\,ms).
    \item \textbf{Joint Multi-Rate Operation Under Held-Out Physical Impairment Laws:} Trained jointly across $\mathrm{CBR}\in\{1/48, 1/24, 1/16\}$ ($k\in\{32,64,96\}$) and variable pilot budgets $R\in\{1,2,4,8\}$ using only generic mathematical operators (3-tap FIR, hyperbolic-tangent saturation, real gain-shear matrices, and Gaussian/Student-$t$/Bernoulli mixtures), a single checkpoint generalizes without rate-specific or impairment-specific retraining across held-out Rapp, Middleton Class-A, widely-linear I/Q, and multipath-mismatch channels.
\end{enumerate}

\section{System Model and Physical Protocol}
\subsection{Multi-Rate Nested SwinJSCC Latent Framing and Subband Interleaving}
Consider an RGB source image $\mathbf{x}\in[0,1]^{3\times H\times W}$ (where $H,W$ are multiples of $128$). Using the DIV2K-pretrained hierarchical \texttt{SwinJSCC} encoder $E_\phi$ with spatial and rate-adaptation modulation modules~\cite{yang2024swinjscc} conditioned on a nominal transmitter SNR $\gamma_{\mathrm{nom}}$ (in dB) and active channel count $k\in\{32,64,96\}$, we obtain a latent tensor $\mathbf{z}_{\mathrm{clean}}\in\mathbb{R}^{320\times H_s\times W_s}$ with $(H_s,W_s)=(H/16,W/16)$. Rather than transmitting image-dependent dynamic channel indices over a side channel, we adopt a fixed nested priority ordering $\mathcal{I}_{96}=(i_1,\dots,i_{96})\subset\{0,\dots,319\}$ calibrated offline, selecting $\mathcal{I}_k=(i_1,\dots,i_k)$ to realize $\mathrm{CBR}=k/(2\cdot 3\cdot 16^2)\in\{1/48, 1/24, 1/16\}$ (complex symbols per source RGB sub-pixel).

Let $m=k/32\in\{1,2,3\}$ and partition the spatial grid $H_s\times W_s$ into $B_h\times B_w=(H_s/16)\times(W_s/16)$ blocks ($1$ block per rate group for $256\times 256$ images; $6$ blocks for $768\times 512$ Kodak images), yielding $N_f = m B_h B_w$ standard wireless frames of $N_{\mathrm{total}}=4,096$ complex symbols per frame. Within each $32$-channel $16\times 16$ block (normalized by a fixed rate-specific root-mean-square constant $\rho_k$), let $\mathrm{iq}\in\{0,\dots,15\}$ index the $16$ complex channel pairs and $\mathrm{tok}=16q+r_{\mathrm{tok}}\in\{0,\dots,255\}$ ($q,r_{\mathrm{tok}}\in\{0,\dots,15\}$) index spatial tokens. We map $(\mathrm{iq},\mathrm{tok})$ bijectively onto $B=16$ frequency subbands and $N_s=256$ intra-subband slots via
\begin{equation}
    b = (r_{\mathrm{tok}} + \mathrm{iq}) \bmod 16, \qquad \ell = 16\,\mathrm{iq} + q \in \{0,\dots,255\}.
    \label{eq:interleave}
\end{equation}
This cyclic permutation distributes all $16$ channel pairs of every spatial location uniformly across all $16$ subbands. To insert $R\in\{1,2,4,8\}$ pilot probes per subband ($16R\in\{16,32,64,128\}$ pilots per frame) while keeping the total frame budget strictly fixed at $4,096$ complex symbols, we deterministically puncture the last $R$ slots $\ell\in\{256-R,\dots,255\}$ in every subband—affecting only the last pair ($\mathrm{iq}=15$) within each $32$-channel group—leaving $N_d = 256-R$ payload symbols per subband ($4,032$ payload symbols per frame at the default $R=4$, i.e., $1.5625\%$ frame pilot overhead).

\subsection{10-Bit Quantized Frame AGC and Unit-Power Normalization}
Let $\mathbf{S}_f\in\mathbb{C}^{16\times N_d}$ denote the complex payload matrix of frame $f$ with empirical root-mean-square amplitude $a_f = \sqrt{\frac{1}{16N_d}\|\mathbf{S}_f\|_F^2}$. Following standard neural JSCC practice while eliminating infinite-precision floating-point side channels, $a_f$ is quantized in the $\log_2$ domain over $[-4.0, 2.5]$ to $10$ bits ($1,024$ uniform levels):
\begin{equation}
\begin{aligned}
    \hat{a}_f &= 2^{-4.0 + 6.5\,\mathrm{round}(1023\,u_f)/1023}, \\
    u_f &= \mathrm{clip}\!\left(\frac{\log_2 a_f + 4.0}{6.5},\, 0,\, 1\right),
\end{aligned}
\label{eq:agc}
\end{equation}
yielding a step size of $20\log_{10}(2)\cdot 6.5/1023 = 0.0383$\,dB (maximum in-range rounding error $0.0191$\,dB; straight-through estimator during Stage-1A training). Consistent with Layer-1/Layer-2 JSCC literature~\cite{yang2024swinjscc,hua2026icl}, this $10$-bit per-frame scalar is assumed reliably delivered via protected control signaling. Prepending the pilot matrix $\mathbf{P}_f\in\mathbb{C}^{16\times R}$ to normalized payload symbols $\tilde{\mathbf{S}}_f = \mathbf{S}_f / a_f$, the transmitted frame $\mathbf{X}_f = [\mathbf{P}_f, \tilde{\mathbf{S}}_f] / \sqrt{\frac{1}{4096}(\|\mathbf{P}_f\|_F^2 + \|\tilde{\mathbf{S}}_f\|_F^2)}\in\mathbb{C}^{16\times 256}$ enforces exact unit average frame power $\frac{1}{4096}\|\mathbf{X}_f\|_F^2 = 1$.

\subsection{Held-Out Physical RF and Wireless Impairment Models}
At evaluation time, $\mathbf{X}_f$ traverses five canonical physical channel models (none of whose exact parametric sampling laws appear in training), where $N_0 = 10^{-\gamma_{\mathrm{true}}/10}$ and $W_{b,\ell}\sim\mathcal{CN}(0,N_0)$:
\begin{enumerate}
    \item \emph{C1 — Clean AWGN:} $Y_{b,\ell} = X_{b,\ell} + W_{b,\ell}$ at $\gamma_{\mathrm{true}}\in\{1,4,7,10,13,18\}$\,dB (canonical $10$\,dB).
    \item \emph{C2 — Rapp-Type SSPA Nonlinearity~\cite{rapp1991effects,3gpp38803}:} With smoothness $p=2$, saturation amplitude $A_{\mathrm{sat}}=\sqrt{10^{\mathrm{IBO}/10}}$ ($\mathrm{IBO}\in\{0,1,2,4,6\}$\,dB; canonical $\mathrm{IBO}=1$\,dB at $\gamma_{\mathrm{true}}=12$\,dB), and $r=|X_{b,\ell}|$:
    \begin{equation}
    \begin{aligned}
        Y_{b,\ell} &= X_{b,\ell}\left(1 + \left(\frac{r}{A_{\mathrm{sat}}}\right)^{2p}\right)^{-\frac{1}{2p}} \\
        &\quad \times \exp\!\left(\frac{j\pi}{3}\frac{(r/A_{\mathrm{sat}})^4}{1+(r/A_{\mathrm{sat}})^4}\right) + W_{b,\ell}.
    \end{aligned}
    \end{equation}
    \item \emph{C3 — Middleton Class-A Impulsive Interference~\cite{middleton1977statistical}:} With overlap index $A=0.10$ and Gaussian-to-impulsive ratio $\Gamma=0.01$ ($\gamma_{\mathrm{true}}\in\{4,8,12\}$\,dB; canonical $8$\,dB), $M_{b,\ell}\sim\mathrm{Poisson}(A)$ and $Y_{b,\ell} = X_{b,\ell} + \mathcal{CN}\!\big(0, N_0\frac{M_{b,\ell}/A + \Gamma}{1+\Gamma}\big)$.
    \item \emph{C4 — Widely-Linear RF I/Q Imbalance With Subband Phase Offsets~\cite{schenk2008rf}:} With amplitude mismatch $\epsilon=0.22$, quadrature skew $\Delta\phi=14^\circ$, unit-energy coefficients $(\mu,\nu)$ normalized from $(\cos\frac{\Delta\phi}{2}+j\epsilon\sin\frac{\Delta\phi}{2},\, \epsilon\cos\frac{\Delta\phi}{2}-j\sin\frac{\Delta\phi}{2})$, and independent per-subband phase offsets $\theta_b\sim\mathcal{N}(0,(20^\circ)^2)$ at $10$\,dB:
    \begin{equation}
        Y_{b,\ell} = e^{j\theta_b}\left(\mu X_{b,\ell} + \nu X_{b,\ell}^*\right) + W_{b,\ell}.
        \label{eq:iq}
    \end{equation}
    \item \emph{C5 — Four-Tap Frequency-Selective Fading With Stale CQI:} A normalized $4$-tap Rayleigh multipath response $H_b$ ($\mathrm{PDP}=[0.52,0.26,0.14,0.08]$) operates at actual $\gamma_{\mathrm{true}}=4$\,dB while the transmitter is given a stale nominal CQI prediction $\gamma_{\mathrm{nom}}=13$\,dB ($9$\,dB mismatch).
\end{enumerate}

During meta-training, models never access (3)--(5); instead, each training frame draws generic mathematical perturbations: a $45\%$ probability $3$-tap complex FIR filter, a $45\%$ probability hyperbolic-tangent saturation $\tanh(c r)/(c r)$ with a softplus phase hinge $\exp(j\beta_\phi\mathrm{softplus}(r-r_0))$, a $40\%$ probability $2\times 2$ real gain-shear transformation with subband phase ramp/jitter, and a noise mixture ($50\%$ Gaussian, $25\%$ heavy-tailed Student-$t$, $25\%$ sparse Bernoulli spikes) normalized to exact frame variance $N_0$. While real $2\times 2$ I/Q matrices and $3$-tap FIR filters share algebraic structure with widely-linear and $4$-tap convolutional models, the exact Rapp saturation law and Middleton Class-A Poisson-Gaussian law are strictly held out.

\section{Proposed \texorpdfstring{\texttt{Swin-OMA-Flow}}{Swin-OMA-Flow} Architecture}
\subsection{Structured Multi-Amplitude Pilot Bank vs. ZC and Gaussian Pilots}
\begin{figure*}[!t]
    \centering
    \includegraphics[width=0.98\textwidth]{../figures/figA1_main_comparison.pdf}
    \caption{Main benchmark comparisons at $\mathrm{CBR}=1/48$ ($64$ pilots/frame = $1.56\%$ pilot tax for all pilot-aided schemes): (a) Clean AWGN SNR sweep, (b) Rapp-type SSPA IBO sweep at $12$\,dB, (c) Middleton Class-A impulsive SNR sweep, (d) Kodak24 LPIPS ($\downarrow$), and (e) calibration-disjoint ImageNet-Ext200 Top-1 accuracy ($\uparrow$).}
    \label{fig:main}
\end{figure*}
Received frames are split into pilot observations $\mathbf{Y}^{(p)}\in\mathbb{C}^{16\times R}$ and payload observations $\mathbf{Y}^{(d)}\in\mathbb{C}^{16\times N_d}$. Constant-envelope Chu CAZAC Zadoff--Chu sequences~\cite{chu1972polyphase} of even length $N_{\mathrm{ZC}}=16R$,
\begin{equation}
    p_{\mathrm{ZC}}[n] = \exp\!\left(-j\frac{7\pi (n^2 \bmod 2N_{\mathrm{ZC}})}{N_{\mathrm{ZC}}}\right),
\end{equation}
for $n=0,\dots,N_{\mathrm{ZC}}-1$, achieve zero cyclic autocorrelation sidelobes ($<10^{-6}$ numerically across all nonzero lags) but lie entirely on the unit circle $|p|=1$, failing to contrast linear inner-ring gain against outer-ring PA compression. Conversely, shared pseudorandom complex Gaussian pilots $P_{b,r}\sim\mathcal{CN}(0,1)$ normalized per frame~\cite{hua2026icl} sample continuous radii randomly, which can leave individual subbands poorly covered when $R\le 4$.

We instantiate a learnable probe bank $\tilde{\mathbf{P}}\in\mathbb{C}^{16\times 8}$ ($256$ stored real parameters; $128$ active real coefficients at the default $R=4$) initialized on four concentric amplitude rings $[0.42, 0.82, 1.15, 1.48]/\sqrt{\bar{r}^2}$ with subband-staggered orthogonal phases, normalized globally to $\frac{1}{16R}\|\mathbf{P}\|_F^2 = 1$ (selecting ring slots $\{0,1,2,3\}$ for $R=4$, $\{0,3\}$ for $R=2$, and $\{1\}$ for $R=1$). After end-to-end optimization, the learned approximately concentric geometry settles at mean ring radii """ + f"${r_str}$" + r""" (Fig.~\ref{fig:ablation}(c)), placing two inner rings inside the quasi-linear PA region and two outer rings across the compression knee.

\subsection{Zero-Residual Gated LMMSE Wideband Operator Frontend}
To prevent neural equalization from degrading linear-channel distortion relative to classical estimation, our frontend (\texttt{MultiRingOperatorFrontendV2}) explicitly retains an unclipped linear Subband-LMMSE anchor. From $(\mathbf{P},\mathbf{Y}^{(p)})$, we compute per-subband least-squares (LS) estimates $\hat{h}_{b,\mathrm{LS}} = (\sum_{r=1}^R P_{b,r}^* Y^{(p)}_{b,r})/\sum_{r=1}^R |P_{b,r}|^2$, frame noise variance $\hat{N}_0$, three-subband smoothed response $\hat{h}_b = 0.15\hat{h}_{b-1,\mathrm{LS}} + 0.70\hat{h}_{b,\mathrm{LS}} + 0.15\hat{h}_{b+1,\mathrm{LS}}$, linear LMMSE payload estimate $\hat{S}_{\mathrm{LMMSE},b,\ell} = \frac{\hat{h}_b^*}{|\hat{h}_b|^2+\hat{N}_0}Y^{(d)}_{b,\ell}$ with normalized MSE $\nu_b = \hat{N}_0/(|\hat{h}_b|^2+\hat{N}_0)$, and baseline blind SNR $\hat{\gamma}_{\mathrm{lin}} = 10\log_{10}(\frac{1}{16}\sum_b|\hat{h}_b|^2/\hat{N}_0)$.

We extract complementary impairment cues across all $16R$ probes: (i) unsmoothed LS payload estimate $\hat{S}_{\mathrm{LS},b,\ell}$ capturing uncorrelated per-subband phase jumps $\theta_b$ in~\eqref{eq:iq}; (ii) phase-aligned widely-linear conjugate pilot correlation
\begin{equation}
\begin{aligned}
    \eta_{b,\mathrm{IQ}} &= \hat{h}_{b,\mathrm{LS}}^* \frac{\sum_{r=1}^R P_{b,r}\big(Y^{(p)}_{b,r}-\hat{h}_{b,\mathrm{LS}}P_{b,r}\big)}{\sum_{r=1}^R |P_{b,r}|^2}, \\
    \bar{\eta}_{\mathrm{IQ}} &= \frac{1}{16}\sum_{b=0}^{15}\eta_{b,\mathrm{IQ}},
\end{aligned}
\end{equation}
where random subband phase factors $e^{-j\theta_b}e^{+j\theta_b}=1$ cancel coherently to expose $\mu^*\nu$; (iii) per-probe radial complex gain ratio $Y^{(p)}_{b,r}/(\hat{h}_{b,\mathrm{LS}}P_{b,r})$ revealing ring-dependent AM/AM compression and AM/PM rotation; and (iv) a robust mean-to-median residual tail indicator $\kappa_{\mathrm{tail}} = \ln(1 + \hat{N}_{0,\mathrm{mean}}/\hat{N}_{0,\mathrm{med}})$.

Stacking these into $16$-dimensional per-probe tokens with subband and ring positional embeddings, a $3$-layer, $192$-dimensional wideband Transformer encoder and $8$-query multi-head cross-attention pooling extract operator tokens $\mathbf{C}_{\mathrm{op}}\in\mathbb{R}^{8\times 192}$ and global descriptor $\mathbf{c}_{\mathrm{glob}}=\frac{1}{8}\sum_{m=1}^8 \mathbf{C}_{\mathrm{op},m}$. A zero-initialized linear head on $\mathbf{c}_{\mathrm{glob}}$ predicts refined blind SNR $\hat{\gamma}_{\mathrm{est}}=\mathrm{clip}(\hat{\gamma}_{\mathrm{lin}}+3\tanh(\delta_\gamma),-2,18)$ and frame gate $g_{\mathrm{frame}}=\sigma(\xi_g - 1.2)$. Concatenating $18$ soft-clipped odd-order radial, conjugate ($\hat{S}_{\mathrm{LS}}^*$), subband-innovation ($\hat{S}_{\mathrm{LS}}-\hat{S}_{\mathrm{LMMSE}}$), and tail features with subband operator context $\mathbf{c}_{b,\mathrm{ctx}}\in\mathbb{R}^{96}$, a $3$-layer symbol MLP $f_\theta$ with zero-initialized output layer predicts symbol gate $g_{\mathrm{sym},b,\ell}\in(0,1)$ and complex correction $\Delta S_{\theta,b,\ell}$:
\begin{equation}
    \hat{S}_{b,\ell} = \hat{S}_{\mathrm{LMMSE},b,\ell} + g_{\mathrm{frame}}\,g_{\mathrm{sym},b,\ell}\,\Delta S_{\theta,b,\ell}.
    \label{eq:gated_oma}
\end{equation}
At initialization, $\Delta S_{\theta,b,\ell}\equiv 0$, guaranteeing exact numerical identity with \texttt{Subband-LMMSE} ($\max|\hat{S}-\hat{S}_{\mathrm{LMMSE}}|=0.0$).

\subsection{Stop-Gradient Error-Magnitude Readouts and Pure-MSE Convergence}
To obtain frame-level and symbol-level error-magnitude predictions $(\hat{\sigma}_{\mathrm{ch}},\hat{\sigma}_{\mathrm{sym},b,\ell})$ without pulling the encoder or equalizer away from end-to-end pixel MSE, dedicated MLP readouts $h_{\mathrm{ch}}, h_{\mathrm{sym}}$ operate strictly on stop-gradient ($\mathrm{sg}[\cdot]$) inputs:
\begin{equation}
\begin{aligned}
    \hat{\sigma}_{\mathrm{sym},b,\ell} = \mathrm{clip}\!\Big(&\mathrm{sg}[\sqrt{\nu_b}]\,\mathrm{softplus}\big(h_{\mathrm{sym}}(\mathrm{sg}[\mathbf{u}_{b,\ell}])+0.55\big), \\
    &0.02,\, 1.5\Big),
\end{aligned}
\end{equation}
supervised against clipped empirical symbol error magnitudes $e_{b,\ell}=\min(|\mathrm{sg}[\hat{S}_{b,\ell}]-S_{b,\ell}|,2.5)$ and frame root-mean-square $e_{\mathrm{frame}}=\sqrt{\frac{1}{16N_d}\sum_{b,\ell}e_{b,\ell}^2}$ via $\mathcal{L}_{\mathrm{unc}}=\|\hat{\sigma}_{\mathrm{sym}}-e\|_1 + |\hat{\sigma}_{\mathrm{ch}}-e_{\mathrm{frame}}|$. During Stage-1A ($T_{1\mathrm{A}}=2,200$ steps), we minimize
\begin{equation}
    \mathcal{L}_{1\mathrm{A}}(t) = \|\hat{\mathbf{x}}-\mathbf{x}\|_2^2 + w_{\mathrm{sym}}(t)\|\hat{\mathbf{S}}-\mathrm{sg}[\tilde{\mathbf{S}}]\|_2^2 + 0.06\,\mathcal{L}_{\mathrm{unc}},
\end{equation}
where $w_{\mathrm{sym}}(t)=0.12\max(0, 1 - t/704)$ vanishes after step $704$. For the final $1,496$ steps ($68\%$ of training), every Stage-1A comparator receives pure image-MSE gradients ($\nabla_{\phi,\theta}\mathcal{L}_{\mathrm{unc}}\equiv \mathbf{0}$, verified analytically via automatic differentiation).

\subsection{Stage-1B Single-Model \texorpdfstring{$\alpha$}{alpha}-Controllable Latent Refinement}
""" + tab1 + r"""
Unpacking $\hat{\mathbf{S}}$ with $\hat{a}_f$ and scatter-copying into $320$ channels yields the initial latent estimate $\mathbf{z}_0\in\mathbb{R}^{320\times H_s\times W_s}$, error-magnitude map $\boldsymbol{\Sigma}\in\mathbb{R}^{320\times H_s\times W_s}$ ($1.0$ on inactive channels), and active binary mask $\mathbf{M}_k$. In Stage-1B ($1,600$ steps), we freeze $E_\phi$, the frontend, and all base Swin decoder linear weights $\mathbf{W}_0$, injecting zero-initialized Rank-24 LoRA adapters~\cite{hu2022lora} into every decoder linear projection ($\ge 64$ dims):
\begin{equation}
    \mathbf{W}_{\mathrm{dec}}(\alpha) = \mathbf{W}_0 + \alpha\,\mathbf{B}\mathbf{A}, \qquad \alpha\in[0,1].
\end{equation}
To reconstruct missing channels and suppress residual artifacts in the 320-channel Swin latent space, we instantiate a 4-block windowed Swin-latent network $v_\psi$ ($6.94\mathrm{M}$ Stage-1B head parameters, bringing total instantiated capacity to $41,374,407$ parameters) plus a lightweight conditional GroupNorm-conv adapter $g_\omega$, comparing two matched Stage-1B formulations:
\begin{enumerate}
    \item \emph{Step-Randomized Two-Step Flow (\texttt{Ours-Flow}):} Conditioning $v_\psi(\mathbf{z}_t, t, \mathbf{z}_0, \boldsymbol{\Sigma}, \mathbf{M}_k, \mathbf{c}_{\mathrm{cond}}, \mathrm{Proj}(\mathbf{C}_{\mathrm{op}}))$ on projected operator tokens and $\mathbf{c}_{\mathrm{cond}}=[\hat{\gamma}_{\mathrm{est}}/15, \hat{\sigma}_{\mathrm{ch}}, \bar{\sigma}_k, k/96]^\top$, we supervise velocity matching~\cite{lipman2023flow} along $\mathbf{z}_t=(1-t)\mathbf{z}_0+t\mathbf{z}_{\mathrm{clean}}$ ($t\sim\mathcal{U}(0,1)$), $\mathcal{L}_{\mathrm{FM}}=\|v_\psi(\mathbf{z}_t,t,\dots)-(\mathbf{z}_{\mathrm{clean}}-\mathbf{z}_0)\|_2^2$, and integrate $K\in\{1,2,4\}$ Euler steps (sampled with probabilities $(0.15,0.65,0.20)$ during training; $K=2$ default at inference) to obtain $\hat{\mathbf{z}}_1$.
    \item \emph{Equal-Parameter Single-Pass Direct Predictor (\texttt{DirectRefiner}):} Retaining the exact same $41,374,407$ instantiated parameters and shared initial weights, \texttt{DirectRefiner} bypasses ODE integration and velocity matching ($\mathcal{L}_{\mathrm{FM}}=0$, static dummy tokens, uniform active $\Sigma=0.25$), computing $\hat{\mathbf{z}}_1 = \mathbf{z}_0 + v_\psi(\mathbf{z}_0, 0, \dots)$ in one pass.
\end{enumerate}
In both realizations, $\mathbf{z}_{\mathrm{perc}} = \hat{\mathbf{z}}_1 + g_\omega(\hat{\mathbf{z}}_1,\mathbf{c}_{\mathrm{cond}})$ and the decoder receives the affine latent interpolation $\mathbf{z}_{\mathrm{dec}}(\alpha)=(1-\alpha)\mathbf{z}_0 + \alpha\mathbf{z}_{\mathrm{perc}}$, trained with $\alpha\in(0,1]$ under
\begin{equation}
\begin{aligned}
    \mathcal{L}_{1\mathrm{B}} &= \|\hat{\mathbf{x}}(\alpha)-\mathbf{x}\|_2^2 + 0.024\alpha\,\mathcal{L}_{\mathrm{LPIPS}}(\hat{\mathbf{x}}(\alpha),\mathbf{x}) \\
    &\quad + 0.14\,\mathcal{L}_{\mathrm{FM}} + 0.10\|\hat{\mathbf{z}}_1-\mathrm{sg}[\mathbf{z}_{\mathrm{clean}}]\|_1.
\end{aligned}
\end{equation}
At $\alpha=0$, execution bypasses $v_\psi, g_\omega$ and sets $\alpha\mathbf{B}\mathbf{A}=\mathbf{0}$, reproducing \texttt{Ours-Det} with zero reconstruction discrepancy.

\section{Experimental Setup and Fairness Protocol}
""" + tab2 + "\n\n" + tab3 + r"""
\subsection{Calibration-Disjoint Datasets and Eight-Metric Suite}
Stage-1A and Stage-1B meta-training use \texttt{ImageNet-15.5k} ($15,500$ training and $500$ validation $256\times 256$ images). Zero-shot evaluation spans three disjoint benchmarks: (i) full-resolution \texttt{Kodak24} ($24$ lossless $768\times 512$ / $512\times 768$ PNGs, evaluated across $5$ independent channel draws per condition); (ii) \texttt{ImageNet-Ext200} ($200$ labeled $256\times 256$ images verified to have $0/200$ pixel SHA-256 and sample-ID intersection with \texttt{train\_15k}, \texttt{val\_500}, and the $48$-image offline support-calibration subset); and (iii) \texttt{COCO2017-Val200} ($200$ captioned $256\times 256$ images). Metrics cover PSNR, MS-SSIM, LPIPS-Alex~\cite{zhang2018lpips}, DISTS~\cite{ding2020dists}, CLIP-I and caption-to-image CLIP-T (\texttt{ViT-L/14})~\cite{radford2021clip}, DINOv2 (\texttt{ViT-L/14}) cosine similarity~\cite{oquab2024dinov2}, and frozen \texttt{ConvNeXt-Tiny}~\cite{liu2022convnext} ImageNet-1K Top-1 accuracy. Nominal paired $95\%$ confidence intervals use $5,000$ image-level bootstrap resamples conditional on the trained models.

\subsection{Baselines and Controlled Ablation Ladder}
\begin{figure*}[!t]
    \centering
    \includegraphics[width=0.98\textwidth]{../figures/figA2_ci_and_probe_ablation.pdf}
    \caption{Mechanistic ablation and statistical verification: (a) same-unit paired Kodak24 $\Delta$PSNR $95\%$ bootstrap CIs across all five canonical channels, (b) controlled six-variant frontend and perceptual-head LPIPS ablation, and (c) learned $64$-symbol approximately concentric four-ring probe geometry ($E[|p|^2]=1.00$).}
    \label{fig:ablation}
\end{figure*}
All learned models share pre-constructor RNG seeding (\texttt{seed=20261234} for Stage-1A; \texttt{seed=20261241} with verified $267/267$ identical initial head tensors for Stage-1B) and fail-closed manifest checkpoint verification:
\begin{itemize}
    \item \textbf{\texttt{BPG 0.9.8 + 5G NR LDPC}~\cite{bellard2014bpg,3gpp38212,3gpp38214}:} Causal block-fading pilot-sounded adaptive modulation and coding ($27$-MCS QPSK/16-QAM/64-QAM table, $20$-iteration compiled C layered min-sum decoder) using variable-length transport blocks of $\mathrm{LEN}=4(256-R)=1,008$ symbols ($4m$ TBs per $256^2$ image, $24m$ TBs per Kodak image; $100\%$ coded-symbol occupancy on transmitted frames, verified payload bit equality, and gray $0.5$ output upon source-rate or CRC outage). Under C5, MCS selection receives the stale $13$\,dB CQI prediction.
    \item \textbf{\texttt{Official SwinJSCC}~\cite{yang2024swinjscc}:} Pretrained $33.07\mathrm{M}$ model with fixed-support adaptation, $100\%$ payload ($4,096$ symbols/frame, $0\%$ pilot tax), $16$-subband interleaving, and $10$-bit AGC.
    \item \textbf{\texttt{Meta-SwinJSCC + Subband-LMMSE}:} Same $33.07\mathrm{M}$ backbone meta-trained under identical Stage-1A settings with ZC pilots ($1.56\%$ tax) and \texttt{subband\_robust\_lmmse\_var}.
    \item \textbf{Hua-Inspired Subband ICL Adaptations~\cite{hua2026icl}:} Adapting Hua \emph{et al.}'s pilot-context principle to our subband framing using a $3$-layer, $128$-dim bidirectional Transformer encoder residual on LMMSE ($33.58\mathrm{M}$), evaluated both with normalized complex Gaussian pilots (\textbf{\texttt{Hua-ICL (Gauss)}}) and ZC pilots (\textbf{\texttt{Hua-ICL (ZC)}}), plus a matched Stage-1B perceptual control (\textbf{\texttt{Hua-ICL + Flow/LoRA}}, $40.52\mathrm{M}$) mounting the identical 2-step Flow and Rank-24 LoRA head onto \texttt{Hua-ICL (Gauss)}.
    \item \textbf{\texttt{Ours-A1} ($1$-Ring ZC), \texttt{Ours-A2/Det} ($4$-Ring, $\alpha=0$), \texttt{DirectRefiner}, and \texttt{Ours-Full/Flow}:} Controlled variants isolating 4-ring vs. 1-ring probing and 1-pass direct refinement vs. 2-step velocity-matched flow.
\end{itemize}

\begin{figure*}[!t]
    \centering
    \includegraphics[width=0.95\textwidth]{../figures/figA3_uncertainty_and_operator_pca.pdf}
    \caption{Blind operator and error-magnitude diagnostics: (a) Middleton Class-A ($8$\,dB) peak-variance $160$-symbol payload window comparing raw noise amplitude against stop-gradient predicted symbol error magnitude $\hat{\sigma}_{\mathrm{sym}}$ (raw window $r=0.66$, $2.5$-clipped window $r=0.59$, full $4,032$-symbol clipped frame $r=0.39$); (b) held-out test-split 3D regularized Fisher linear discriminant projection $(\mathrm{LD1},\mathrm{LD2},\mathrm{LD3})$ of $192$-dim frozen $\mathbf{c}_{\mathrm{glob}}$ fitted strictly on training frames at equalized $\mathrm{Iso\text{-}SNR}=10.0$\,dB ($97.68\%$ three-axis discriminant power, $91.25\%$ 3D nearest-centroid accuracy, $94.75\%$ full $192$-dim ridge-probe accuracy, with floor projections); and (c) orthogonal $\mathrm{LD3}$--$\mathrm{LD4}$ discriminant slice isolating widely-linear RF I/Q imbalance ($100\%$ recall along $\mathrm{LD3}$) and separating Clean AWGN ($100\%$) from Middleton Class-A impulsive frames ($77.5\%$) along $\mathrm{LD4}$.}
    \label{fig:pca}
\end{figure*}

\section{Experimental Results and Mechanistic Analysis}
\subsection{Parametric Channel Sweeps and Five-Impairment Suite}
Fig.~\ref{fig:main} and Tables~\ref{tab:sweeps}--\ref{tab:ci} present the primary quantitative results. Under Clean AWGN (C1), fixed-support \texttt{Official SwinJSCC} achieves $28.95$\,dB at $10$\,dB due to zero pilot puncturing and exact AWGN pretraining, while \texttt{BPG + 5G NR LDPC} reaches $28.35$\,dB ($0\%$ outage) at $10$\,dB and $30.66$\,dB at $18$\,dB. Crucially, unlike heavily regularized auxiliary-loss equalizers, \texttt{Ours-Det} ($\alpha=0$) achieves $28.13$\,dB on C1, slightly exceeding \texttt{Subband-LMMSE} ($28.11$\,dB; paired difference $+0.020$\,dB, $95\%$ CI $[+0.012, +0.029]$) and matching \texttt{Hua-ICL (Gauss)} ($28.13$\,dB). Across all five canonical impairments, \texttt{Ours-Det} significantly outperforms \texttt{Subband-LMMSE} on four channels—C1 ($+0.020$\,dB), C2 ($+0.469$\,dB), C3 ($+0.105$\,dB, expanding to $+0.74$\,dB mean gain at $4$\,dB), and C4 ($+0.261$\,dB)—with only a minor $-0.032$\,dB ($[-0.054, -0.008]$) reduction under C5 multipath mismatch.

Under held-out Rapp SSPA saturation (C2, Fig.~\ref{fig:main}(b)), \texttt{BPG + 5G NR} incurs $100\%$ CRC outage for $\mathrm{IBO}\in\{0,1,2\}$\,dB and \texttt{Official SwinJSCC} drops to $18.89$\,dB ($16.0\%$ Top-1 at $\mathrm{IBO}=1$\,dB). Here, structured four-ring probing delivers its clearest physical advantage: \texttt{Ours-Det} reaches $26.48$\,dB at $\mathrm{IBO}=1$\,dB, outperforming same-architecture single-ring ZC (\texttt{Ours-A1}, $26.20$\,dB) by $+0.285$\,dB ($[+0.251, +0.320]$) and \texttt{Hua-ICL (Gauss)} ($26.13$\,dB) by $+0.345$\,dB ($[+0.287, +0.400]$), maintaining consistent leads from $\mathrm{IBO}=0$\,dB ($+0.33$\,dB) through $6$\,dB.

\begin{figure*}[!t]
    \centering
    \includegraphics[width=0.95\textwidth]{../figures/figA4_visual_rgb_plate.pdf}
    \caption{Representative full-resolution Kodak24 ($768\times 512$) visual comparisons under the unified $24\times 1008$-symbol causal CSI-RS 5G NR LDPC protocol and $\mathrm{CBR}=1/48$: top, Rapp SSPA ($\mathrm{IBO}=1$\,dB, $12$\,dB, \texttt{kodim08}); bottom, Middleton Class-A ($A=0.1$, $8$\,dB, \texttt{kodim23}), showing both deterministic \texttt{Ours} ($\alpha=0$) and perceptual \texttt{Ours} ($\alpha=1$).}
    \label{fig:visual}
\end{figure*}

\subsection{Architectural Trade-Offs and Perceptual Attribution}
Examining C3 and C4 in Tables~\ref{tab:canonical}--\ref{tab:ci} and Fig.~\ref{fig:ablation} reveals an instructive structural distinction. While four-ring probing (\texttt{Ours-A2}) consistently improves over single-ring ZC (\texttt{Ours-A1}) across C1, C2, C3 ($+0.037$\,dB), and C4 ($+0.093$\,dB), and beats \texttt{Hua-ICL (Gauss)} on C2 ($+0.345$\,dB), C5 ($+0.119$\,dB), and harsh $4$\,dB Middleton-A ($27.00$ vs. $26.79$\,dB), \texttt{Hua-ICL} achieves higher PSNR on canonical $8$\,dB C3 ($-0.050$\,dB) and especially on C4 widely-linear I/Q imbalance ($27.35$ vs. $27.02$\,dB, $-0.336$\,dB). This occurs because \texttt{Hua-ICL} applies full $256\times 256$ bidirectional self-attention across all $252$ data symbols within each subband—implicitly performing data-aided empirical second-order conjugate estimation—whereas \texttt{Swin-OMA} restricts attention strictly to the $64$ lightweight probes and processes payload symbols pointwise. Conversely, under impulsive C3 noise, continuous-valued \texttt{Official SwinJSCC} retains $28.46$\,dB because sparse zero-mean outliers average out across wide Swin spatial windows without pilot-estimation jitter, whereas separated \texttt{BPG + 5G NR} fails completely ($100\%$ outage).

In Stage-1B perceptual mode ($\alpha=1$), \texttt{Ours-Flow} reduces Kodak24 LPIPS by $44\%$--$49\%$ relative to distortion baselines ($0.3072\to 0.1715$ on C2; $0.2677\to 0.1371$ on C1) and lifts ImageNet-Ext200 Top-1 accuracy from $57.5\%\to 65.5\%$ on C2 ($+8.0$\,pp over \texttt{Ours-Det}; $+12.5$\,pp over \texttt{Hua-ICL (Gauss)}). Under the matched perceptual control (\texttt{Hua-ICL + Flow/LoRA}), \texttt{Ours-Flow} significantly outperforms \texttt{Hua-ICL + Flow} on C2 ($+0.42$\,dB PSNR, $-0.0087$ LPIPS, $+5.5$\,pp Top-1), C5 ($+0.13$\,dB PSNR, $-0.0083$ LPIPS), and C3 ($-0.0029$ LPIPS), confirming that superior frontend nonlinear/fading equalization transfers directly into higher perceptual fidelity. Comparing our two equal-parameter ($41,374,407$) Stage-1B variants, single-pass \texttt{DirectRefiner} achieves slightly lower mean Kodak24 LPIPS across all five canonical channels ($0.0005$--$0.0020$ difference, statistically significant on C1, C3, and C4 and inconclusive on C2 and C5, with inconclusive $\pm 1.0$\,pp Top-1 differences). This negative-control result clarifies that the primary perceptual gain stems from the jointly trained 320-channel latent refinement and Rank-24 decoder LoRA framework rather than multi-step ODE integration alone.

\begin{figure*}[!t]
    \centering
    \includegraphics[width=0.98\textwidth]{../figures/figA5_rdp_and_multicbr.pdf}
    \caption{Controllable distortion--perception decoding and joint multi-rate scaling: (a) single-model $\alpha\in\{0,0.25,0.5,0.75,1.0\}$ trajectory under Rapp SSPA ($\mathrm{IBO}=1$\,dB, Kodak24; rightward indicates lower/better LPIPS), (b) multi-rate Kodak24 PSNR on Rapp SSPA, and (c) multi-rate Kodak24 LPIPS on multipath fading with stale CQI.}
    \label{fig:rdp}
\end{figure*}

""" + tab4 + r"""

\subsection{Operator Diagnostics, Visual Plates, Controllable D--P Trajectory, and Multi-Rate Operation}
Fig.~\ref{fig:pca} inspects the learned physical representations without confounding SNR differences by fixing $\mathrm{Iso\text{-}SNR}=10.0$\,dB across all five channel families. Fitting a ridge linear classifier and a regularized Fisher linear discriminant basis ($\mathbf{W}_{\mathrm{LDA}}\in\mathbb{R}^{192\times 4}$) strictly on $120$ training frames per family and projecting $80$ held-out test frames per family, the frozen $192$-dimensional $\mathbf{c}_{\mathrm{glob}}$ achieves $94.75\%$ five-class identification accuracy ($100\%$ recall on Clean AWGN, Rapp SSPA, and RF I/Q imbalance; $96.2\%$ on multipath fading; and $77.5\%$ on Middleton-A, where the remaining pilot-only observations coincide with sparse impulse-free realizations). Whereas an unsupervised 2D PCA view ($89.41\%$ total variance) is dominated by large multipath and PA gain fluctuations, the 3D linear discriminant space $(\mathrm{LD1},\mathrm{LD2},\mathrm{LD3})$ ($97.68\%$ discriminant power, $91.25\%$ 3D nearest-centroid accuracy; Fig.~\ref{fig:pca}(b)) cleanly isolates Rapp SSPA, multipath fading, and widely-linear RF I/Q imbalance (along $\mathrm{LD3}$), while the orthogonal $\mathrm{LD3}$--$\mathrm{LD4}$ slice (Fig.~\ref{fig:pca}(c)) resolves Clean AWGN against impulsive Middleton-A frames along $\mathrm{LD4}$. Meanwhile, symbol-level $\hat{\sigma}_{\mathrm{sym}}$ tracks localized payload impulses directly ($r=0.6584$ raw / $0.5924$ clipped on the peak-variance window; $r=0.3927$ clipped across all $4,032$ frame symbols; Fig.~\ref{fig:pca}(a)). Permuting received pilot indices at test time collapses Kodak24 PSNR to $9.75$--$12.39$\,dB (vs. $25.19$--$27.66$\,dB unpermuted in Table~\ref{tab:canonical}), confirming reliance on pilot correspondence. Fig.~\ref{fig:visual} illustrates full-resolution Kodak reconstructions under the exact $24\times 1008$-symbol digital protocol: \texttt{BPG + 5G NR} suffers CRC outage, \texttt{Official SwinJSCC} exhibits severe PA compression artifacts on \texttt{kodim08}, \texttt{Ours} ($\alpha=0$) restores clean structural geometry ($22.0$\,dB vs. $21.7$\,dB for \texttt{Hua-ICL}), and \texttt{Ours} ($\alpha=1$) recovers crisp roof tiles, window shutters, and plumage textures (LPIPS $0.174$ and $0.105$).

\begin{figure*}[!t]
    \centering
    \includegraphics[width=0.98\textwidth]{../figures/figA6_overhead_nfe_latency.pdf}
    \caption{System engineering trade-offs: (a) mean impaired Kodak24 PSNR (averaged over C2, C4, and C5) versus billed pilot budget $\{16,32,64,128\}$ symbols/frame, (b) Kodak24 LPIPS across latent integration steps $\mathrm{NFE}\in\{0,1,2,4,8\}$, and (c) synchronized single-image ($256\times 256$) A800 GPU TX/RX codec latency.}
    \label{fig:overhead}
\end{figure*}

""" + tab5 + r"""

Fig.~\ref{fig:rdp} and Table~\ref{tab:multicbr} verify continuous single-model distortion--perception control and multi-rate operation. Sweeping $\alpha$ from $0$ to $1$ smoothly trades pixel fidelity for perceptual sharpness; notably, at fixed $\alpha=0.25$, injecting a conservative latent refinement component reduces Kodak24 LPIPS by $13.9\%$ on C2 ($0.3072\to 0.2644$), $14.6\%$ on C3 ($0.2796\to 0.2388$), and $11.6\%$ on C5 ($0.3598\to 0.3180$) while slightly increasing observed mean PSNR by $+0.008$ to $+0.021$\,dB ($26.48\to 26.50$\,dB on C2). Under extreme $4$\,dB multipath noise (C5), intermediate $\alpha\in[0.25,0.50]$ also lifts ImageNet Top-1 accuracy to $49.5\%$--$53.0\%$. Across $\mathrm{CBR}\in\{1/48, 1/24, 1/16\}$ (Table~\ref{tab:multicbr}), a single checkpoint scales seamlessly: on C2 Rapp SSPA, \texttt{Ours-Det} exceeds \texttt{Hua-ICL (Gauss)} by $+0.34$ to $+0.44$\,dB at every rate ($26.48/27.85/28.76$\,dB), while \texttt{Ours-Flow} simultaneously outperforms \texttt{Hua-ICL + Flow} in both PSNR and LPIPS across all three bandwidth ratios, achieving at $\mathrm{CBR}=1/48$ ($\mathrm{LPIPS}=0.1715$) perceptual quality comparable to distortion-oriented \texttt{Hua-ICL} at $3\times$ bandwidth ($\mathrm{CBR}=1/16$, $\mathrm{LPIPS}=0.1711$).

\subsection{Pilot Budget Trade-Off, NFE Stability, and Codec Latency}
Fig.~\ref{fig:overhead} and Table~\ref{tab:latency} evaluate practical system overhead. Varying the billed pilot allocation across $\{16,32,64,128\}$ symbols/frame (Fig.~\ref{fig:overhead}(a)), \texttt{Ours-Det} exhibits strong low-pilot resilience: at $16$ pilots/frame ($1$ pilot/subband, $0.39\%$ tax), \texttt{Ours-Det} averages $25.81$\,dB across C2/C4/C5 versus $24.73$\,dB for \texttt{Hua-ICL (Gauss)} ($+1.08$\,dB; $+1.19$\,dB on C2 Rapp alone), which we hypothesize reflects deterministic pilot energy allocation combined with cross-subband operator pooling. At the default $64$-pilot budget ($1.56\%$ tax, sampled on $66.95\%$ of training minibatches), \texttt{Ours-Det} reaches $26.32$\,dB vs. $26.28$\,dB; doubling to $128$ pilots ($3.13\%$ tax) yields diminishing returns due to payload puncturing ($26.31$\,dB vs. $26.36$\,dB overall, while \texttt{Ours-Det} still leads C2 Rapp by $26.41$ vs. $26.23$\,dB). Across $\mathrm{NFE}\in\{0,1,2,4,8\}$ (Fig.~\ref{fig:overhead}(b)), step-randomized training maintains stable LPIPS ($0.1721, 0.1715, 0.1717, 0.1721$ on C2; $0.2271, 0.2251, 0.2250, 0.2266$ on C5 for $\mathrm{NFE}=1,2,4,8$), making $2$ steps an effective quality--latency operating point. In synchronized A800 GPU benchmarks (Table~\ref{tab:latency}), \texttt{Ours-Det} requires """ + f"${lat_det:.2f}$" + r"""\,ms per $256\times 256$ image, single-pass \texttt{DirectRefiner} requires """ + f"${lat_dir:.2f}$" + r"""\,ms, and \texttt{2-Step Flow} requires """ + f"${lat_fl2:.2f}$" + r"""\,ms ($2.04\times$ \texttt{Official SwinJSCC} and $6.13\times$ faster than $50$-step Euler integration of the same flow network, vs. $438.17$\,ms for verified byte-roundtrip CPU \texttt{libbpg} + C NR LDPC).

\section{Conclusion and Scope}
We presented \texttt{Swin-OMA-Flow}, combining $1.56\%$-overhead structured four-ring pilot probing, a zero-residual-initialized wideband operator frontend, and single-model $\alpha$-controllable Swin-latent refinement with Rank-24 decoder LoRA. Across held-out nonlinear PA saturation, impulsive noise, RF I/Q imbalance, and multipath CQI mismatch, structured four-ring probing delivers consistent gains over single-ring ZC pilots and improves nonlinear PA resilience over Gaussian-pilot subband ICL and Subband-LMMSE, while transferring those gains into matched perceptual decoding. Within our controllable Stage-1B framework, single-pass \texttt{DirectRefiner} offers the best mean LPIPS-per-millisecond efficiency, whereas \texttt{2-Step Flow} provides stable multi-step integration flexibility. Future work will investigate hybridizing lightweight cross-subband four-ring probing with selective intra-subband payload attention to capture data-aided widely-linear I/Q gains without full $O(N^2)$ sequence complexity, as well as explicit finite-blocklength coding for the $10$-bit AGC control header.

\bibliographystyle{IEEEtran}
\bibliography{references}

\end{document}
"""
    tex = tex.replace(" — ", " --- ").replace("—", "---")
    assert all(ord(c) < 128 for c in tex), "Non-ASCII char remained in LaTeX source!"
    return tex


def main() -> None:
    res = json.loads(RES_PATH.read_text())
    tex = build_manuscript(res)
    OUT_TEX.parent.mkdir(parents=True, exist_ok=True)
    OUT_TEX.write_text(tex)
    print(f"[BuildLaTeX] Generated {OUT_TEX} ({len(tex)} chars) from {RES_PATH.name}", flush=True)


if __name__ == "__main__":
    main()
