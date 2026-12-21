#!/usr/bin/env python3
"""Programmatic LaTeX Table Generator for Route B IEEE TCCN Manuscript.

Reads `results/routeB_swin_nq_uclr_20261221/results_routeB_clean_master.json` directly and derives
`tables/tab1_power_audit.tex` .. `tables/tab6_scpba_causal_and_csi.tex` with explicit consistency
assertions so every table entry matches the machine-verified JSON output.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
MASTER_JSON = REPO_ROOT / "results/routeB_swin_nq_uclr_20261221/results_routeB_clean_master.json"
TAB_DIR = HERE / "tables"


def _ci(d: dict[str, float], digits: int = 3) -> str:
    m, lo, hi = d["mean"], d["ci95_low"], d["ci95_high"]
    f = f"+.{digits}f"
    return f"${m:{f}}$ $[{lo:{f}}, {hi:{f}}]$"


def write_tab1_power_audit(m: dict[str, Any]) -> None:
    ph = m["protocol_and_hygiene"]["param_counts"]
    pa = m["power_and_constellation_audit"]
    rows = [
        ("SwinJSCC_16QAM", "SwinJSCC-16QAM (4 bit/sym, MSE)", ph["SwinJSCC_16QAM"]),
        ("SwinJSCC_64QAM", "SwinJSCC-64QAM (6 bit/sym, MSE)", ph["SwinJSCC_64QAM"]),
        ("Swin_VQ_16QAM_Flow", "Swin-VQ-16QAM-Flow (4 bit/sym, 2D VQ+Flow)", ph["Swin_VQ_16QAM_Flow"]),
        ("Ours_UCLR_QPSK", "\\textbf{Ours: Swin-NQ+UCLR (QPSK, 2 bit/sym)}", ph["Ours_UCLR_36M"]),
        ("Ours_UCLR_16QAM", "\\textbf{Ours: Swin-NQ+UCLR (16-QAM, 4 bit/sym)}", ph["Ours_UCLR_36M"]),
        ("Ours_UCLR_64QAM", "\\textbf{Ours: Swin-NQ+UCLR (64-QAM, 6 bit/sym)}", ph["Ours_UCLR_36M"]),
        ("Ours_UCLR_256QAM", "\\textbf{Ours: Swin-NQ+UCLR (256-QAM, 8 bit/sym)}", ph["Ours_UCLR_36M"]),
        ("Ours_UCLR_SCPBA_Mixed4b", "\\textbf{Ours: Swin-NQ+UCLR+SC-PBA (Mixed $\\le$4 bit/sym)}", ph["Ours_UCLR_SCPBA_36M"]),
    ]
    out = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Parameter Count, Standard Square-QAM Grid Distance, and Audited 300-Image Frame-Power Distribution on Disjoint \texttt{ImageNet-Clean300} ($\mathrm{CBR}=1/48$, $k=32$, $10$~dB Operating Point; Zero Test-Time Contraction; Mixed \texttt{SC-PBA} Includes Unit-Energy Reserved QPSK Control Slots)}",
        r"\label{tab:power_audit}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{5.0pt}",
        r"\renewcommand{\arraystretch}{1.04}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Digital Transceiver / Mode & Exact Params & Audited Frames & Mean $\mathbb{E}[|s|^2]$ & P95 Power & P99 Power & Max Power & Max QAM Grid Dist. \\",
        r"\midrule",
    ]
    for k, lbl, pcnt in rows:
        d = pa[k]
        out.append(
            f"{lbl} & {pcnt:,} & {d['n_frames']} & {d['mean_pwr']:.4f} & "
            f"{d['p95_pwr']:.4f} & {d['p99_pwr']:.4f} & {d['max_pwr']:.4f} & {d['max_3gpp_grid_dist']:.7f} \\\\"
        )
    out.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
    ])
    (TAB_DIR / "tab1_power_audit.tex").write_text("\n".join(out) + "\n", encoding="utf-8")


def write_tab2_awgn_main(m: dict[str, Any]) -> None:
    kd = m["exp1_awgn_main"]["kodak24"]
    im = m["exp1_awgn_main"]["imagenet_clean300"]
    co = m["exp1_awgn_main"]["coco256_val200"]
    rows = [
        ("BPG_5GNR_LDPC", "BPG 0.9.8 + 5G NR LDPC (AMC)"),
        ("ADJSCC", "ADJSCC (Analog Ref., 15.02M)~\\cite{xu2021adjscc}"),
        ("Official_SwinJSCC_Analog", "\\textit{Official SwinJSCC (Analog Ref., 33.07M)}~\\cite{yang2024swinjscc}"),
        ("SwinJSCC_16QAM", "SwinJSCC-16QAM (4 bit/sym, MSE, 33.15M)"),
        ("SwinJSCC_64QAM", "SwinJSCC-64QAM (6 bit/sym, MSE, 33.15M)"),
        ("Swin_VQ_16QAM_Flow", "Swin-VQ-16QAM-Flow (4 bit/sym, VQ+Flow, 36.65M)"),
        ("Ours_UCLR_Fixed_QPSK", "Ours: Swin-NQ+UCLR (Fixed QPSK, 2 bit/sym)"),
        ("Ours_UCLR_Fixed_16QAM", "\\textbf{Ours: Swin-NQ+UCLR (Iso-Order 16-QAM, 4 bit/sym)}"),
        ("Ours_UCLR_Fixed_64QAM", "\\textbf{Ours: Swin-NQ+UCLR (Iso-Order 64-QAM, 6 bit/sym)}"),
        ("Ours_UCLR_PHY_OrderCapped", "\\textbf{Ours: Swin-NQ+UCLR (SNR-Capped Ceiling)}"),
        ("Ours_UCLR_256QAM", "\\textbf{Ours: Swin-NQ+UCLR (256-QAM Mode, 8 bit/sym)}"),
    ]
    out = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Unified Multi-Dataset AWGN Benchmark ($\mathrm{CBR}=1/48$, $k=32$, Symmetric Average Frame-Power Target $P_{\mathrm{tgt}}=0.980$). Each Cell Reports Full-Resolution \texttt{Kodak24} PSNR (dB$\uparrow$) / LPIPS ($\downarrow$) / DISTS ($\downarrow$) and Disjoint \texttt{ImageNet-Clean300} Top-1 Accuracy (\%$\uparrow$); Rightmost Columns Report \texttt{MS-COCO-200} DISTS ($\downarrow$) and Image--Caption Cosine Similarity CLIP-T ($\uparrow$)}",
        r"\label{tab:awgn_main}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.4pt}",
        r"\renewcommand{\arraystretch}{1.05}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Method (Rate, Params) & SNR = $-2$~dB & SNR = $4$~dB & SNR = $10$~dB & SNR = $18$~dB & COCO $-2$~dB & COCO $10$~dB \\",
        r" & PSNR / LP / DI (Top-1) & PSNR / LP / DI (Top-1) & PSNR / LP / DI (Top-1) & PSNR / LP / DI (Top-1) & DI / CLIP-T & DI / CLIP-T \\",
        r"\midrule",
    ]
    for mk, mlbl in rows:
        if mk == "Ours_UCLR_Fixed_QPSK":
            out.append(r"\midrule")
        cells = []
        for sk in ("-2", "4", "10", "18"):
            dk, di = kd[mk][sk], im[mk][sk]
            cells.append(f"{dk['psnr']:.2f} / {dk['lpips']:.3f} / {dk['dists']:.3f} ({di['top1']:.1f}\\%)")
        for csk in ("-2", "10"):
            dc = co[mk][csk]
            cells.append(f"{dc['dists']:.3f} / {dc['clip_t']:.4f}")
        out.append(f"{mlbl} & " + " & ".join(cells) + r" \\")
    out.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
    ])
    (TAB_DIR / "tab2_awgn_main.tex").write_text("\n".join(out) + "\n", encoding="utf-8")


def write_tab3_iso_ci_and_bpg(m: dict[str, Any]) -> None:
    cik = m["exp1_awgn_main"]["paired_ci95_kodak24"]
    cii = m["exp1_awgn_main"]["paired_ci95_imagenet300"]
    kd_b = m["exp1_awgn_main"]["kodak24"]["BPG_5GNR_LDPC"]
    im_b = m["exp1_awgn_main"]["imagenet_clean300"]["BPG_5GNR_LDPC"]
    co_b = m["exp1_awgn_main"]["coco256_val200"]["BPG_5GNR_LDPC"]

    for ds_b, snrs_zero in [(kd_b, ("10", "18")), (im_b, ("10", "18")), (co_b, ("10", "18"))]:
        for s0 in snrs_zero:
            assert ds_b[s0]["outage_pct"] == 0.0 and ds_b[s0]["ldpc_crc_fail_pct"] == 0.0

    pairs = [
        ("UCLR_16QAM_minus_VQ_16QAM_Flow", "4", "Iso-4b: Ours-16Q $-$ VQ-16Q-Flow"),
        ("UCLR_16QAM_minus_VQ_16QAM_Flow", "10", "Iso-4b: Ours-16Q $-$ VQ-16Q-Flow"),
        ("UCLR_16QAM_minus_SwinJSCC_16QAM", "4", "Iso-4b: Ours-16Q $-$ SwinJSCC-16Q"),
        ("UCLR_64QAM_minus_SwinJSCC_64QAM", "4", "Iso-6b: Ours-64Q $-$ SwinJSCC-64Q"),
        ("UCLR_64QAM_minus_SwinJSCC_64QAM", "18", "Iso-6b: Ours-64Q $-$ SwinJSCC-64Q"),
        ("UCLR_256QAM_minus_VQ_16QAM_Flow", "10", "Nested: Ours-256Q $-$ VQ-16Q-Flow"),
        ("UCLR_256QAM_minus_SwinJSCC_64QAM", "18", "Nested: Ours-256Q $-$ SwinJSCC-64Q"),
    ]
    out = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{(a) Matched-Order and Cross-Order Paired Bootstrap 95\% Confidence Intervals (5,000 Image-Level Resamples on Matched Channel Seeds) on \texttt{Kodak24} ($N=24$) and \texttt{ImageNet-Clean300} ($N=300$); and (b) Outage Decomposition of Separated \texttt{BPG 0.9.8 + 5G NR LDPC} ($\mathrm{CBR}=1/48$, Effective-SINR Link Margin $=0.65$~dB)}",
        r"\label{tab:iso_ci_and_bpg}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4.0pt}",
        r"\renewcommand{\arraystretch}{1.05}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Paired Comparison (Matched Channel Realizations) & SNR & \texttt{Kodak24} $\Delta$PSNR (dB) & \texttt{Kodak24} $\Delta$LPIPS & \texttt{Clean300} $\Delta$PSNR (dB) & \texttt{Clean300} $\Delta$Top-1 (pp) \\",
        r"\midrule",
    ]
    for ctag, sk, clbl in pairs:
        dk, di = cik[sk][ctag], cii[sk][ctag]
        out.append(
            f"{clbl} & {sk}~dB & {_ci(dk['psnr'], 3)} & {_ci(dk['lpips'], 4)} & "
            f"{_ci(di['psnr'], 3)} & {_ci(di['top1'], 2)} \\\\"
        )
    out.extend([
        r"\midrule",
        r"\multicolumn{6}{l}{\textbf{(b) Separated BPG 0.9.8 + 5G NR LDPC Outage Decomposition:} Total Outage \% = Source \texttt{QP=51} Over-Budget \% + Channel LDPC CRC Fail \%} \\",
        r"\midrule",
        f"\\texttt{{Kodak24}} (24 TBs; $-2$~dB cap = 9,216~b = 0.0234~bpp) & $-2 / 1 / 4$~dB & "
        f"$-2$~dB: {kd_b['-2']['outage_pct']:.2f}\\% ({kd_b['-2']['src_over_budget_pct']:.2f}\\% + {kd_b['-2']['ldpc_crc_fail_pct']:.2f}\\%) & "
        f"$1$~dB: {kd_b['1']['outage_pct']:.2f}\\% ({kd_b['1']['src_over_budget_pct']:.2f}\\% + {kd_b['1']['ldpc_crc_fail_pct']:.2f}\\%) & "
        f"$4$~dB: {kd_b['4']['outage_pct']:.2f}\\% ({kd_b['4']['src_over_budget_pct']:.2f}\\% + {kd_b['4']['ldpc_crc_fail_pct']:.2f}\\%) & $10,18$~dB: {kd_b['10']['outage_pct']:.2f}\\% \\\\",
        f"\\texttt{{ImageNet-Clean300}} (4 TBs; $-2$~dB cap = 1,536~b = 0.0234~bpp) & $-2 / 1 / 4$~dB & "
        f"$-2$~dB: {im_b['-2']['outage_pct']:.2f}\\% ({im_b['-2']['src_over_budget_pct']:.2f}\\% + {im_b['-2']['ldpc_crc_fail_pct']:.2f}\\%) & "
        f"$1$~dB: {im_b['1']['outage_pct']:.2f}\\% ({im_b['1']['src_over_budget_pct']:.2f}\\% + {im_b['1']['ldpc_crc_fail_pct']:.2f}\\%) & "
        f"$4$~dB: {im_b['4']['outage_pct']:.2f}\\% ({im_b['4']['src_over_budget_pct']:.2f}\\% + {im_b['4']['ldpc_crc_fail_pct']:.2f}\\%) & $10,18$~dB: {im_b['10']['outage_pct']:.2f}\\% \\\\",
        f"\\texttt{{MS-COCO-200}} (4 TBs; $-2$~dB MCS-2 QPSK $R=193/1024$) & $-2 / 4$~dB & "
        f"$-2$~dB: {co_b['-2']['outage_pct']:.2f}\\% ({co_b['-2']['src_over_budget_pct']:.2f}\\% + {co_b['-2']['ldpc_crc_fail_pct']:.2f}\\%) & "
        f"-- & $4$~dB: {co_b['4']['outage_pct']:.2f}\\% ({co_b['4']['src_over_budget_pct']:.2f}\\% + {co_b['4']['ldpc_crc_fail_pct']:.2f}\\%) & $10,18$~dB: {co_b['10']['outage_pct']:.2f}\\% \\\\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
    ])
    (TAB_DIR / "tab3_iso_ci_and_bpg.tex").write_text("\n".join(out) + "\n", encoding="utf-8")


def write_tab4_multicbr_and_uclr(m: dict[str, Any]) -> None:
    cbr = m["exp2_multicbr_10dB_and_lowrate_1_96"]["kodak24_10dB"]
    fvk = m["exp3_hard_vs_soft_and_flow_vs_res"]["flow_vs_res_kodak24"]
    fvi = m["exp3_hard_vs_soft_and_flow_vs_res"]["flow_vs_res_imagenet"]
    fvc = m["exp3_hard_vs_soft_and_flow_vs_res"]["flow_minus_res_ci95_kodak24"]

    out = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{(a) Four-Rate Multi-CBR Evaluation ($\mathrm{CBR}\in\{1/96,1/48,1/24,1/16\}$ at $10$~dB AWGN on \texttt{Kodak24}: PSNR / LPIPS / DISTS; \texttt{Swin-NQ} Models Operate in 256-QAM Mode); and (b) Parameter-Identical ($36{,}654{,}015$-Param) Decoder-Coupled \texttt{UCLR} (w/o FM, Default) vs. \texttt{UCLR-FM} (w/ Velocity Loss) vs. No-Refiner ($33.150$M), Reporting \texttt{Kodak24} PSNR/LPIPS/DISTS and (\texttt{Clean300} Top-1 \%)}",
        r"\label{tab:multicbr_and_uclr}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4.2pt}",
        r"\renewcommand{\arraystretch}{1.05}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"\textbf{(a) 4-Rate Multi-CBR @ 10 dB AWGN} & $\mathrm{CBR}=1/96$ ($k=16$) & $\mathrm{CBR}=1/48$ ($k=32$) & $\mathrm{CBR}=1/24$ ($k=64$) & $\mathrm{CBR}=1/16$ ($k=96$) \\",
        r"\midrule",
    ]
    for mk, mlbl in [
        ("BPG_5GNR_LDPC", "BPG 0.9.8 + 5G NR LDPC"),
        ("SwinJSCC_16QAM", "SwinJSCC-16QAM (MSE, 33.15M)"),
        ("SwinJSCC_64QAM", "SwinJSCC-64QAM (MSE, 33.15M)"),
        ("Swin_VQ_16QAM_Flow", "Swin-VQ-16QAM-Flow (36.65M)"),
        ("Ours_NoFlow_Perc_33M", "Ours w/o UCLR Refiner (33.15M, MSE+LPIPS)"),
        ("Ours_Swin_NQ_Flow", "Ours Ablation: Swin-NQ + UCLR-FM (36.65M, 256Q)"),
        ("Ours_ResRefiner_NoFM_36M", "\\textbf{Ours: Swin-NQ + UCLR (Default, 36.65M, 256Q)}"),
    ]:
        cs = [
            f"{cbr[ck][mk]['psnr']:.2f} / {cbr[ck][mk]['lpips']:.4f} / {cbr[ck][mk]['dists']:.4f}"
            for ck in ("k16_cbr1_96", "k32_cbr1_48", "k64_cbr1_24", "k96_cbr1_16")
        ]
        out.append(f"{mlbl} & " + " & ".join(cs) + r" \\")

    out.extend([
        r"\midrule",
        r"\textbf{(b) Iso-Param Refiner (256Q; Clean300 Top-1)} & w/o UCLR ($33.150$M) & \textbf{Ours: UCLR Default ($36.654$M)} & UCLR-FM Ablation ($36.654$M) & Paired UCLR-FM $-$ UCLR $\Delta$LPIPS \\",
        r"\midrule",
    ])
    for rtag, rlbl in [("cbr1_96_k16", "CBR 1/96"), ("cbr1_48_k32", "CBR 1/48")]:
        for sk in ("-2", "4", "10", "18"):
            dnk, drk, dfk = fvk[rtag]["Ours_NoFlow_Perc_33M"][sk], fvk[rtag]["Ours_ResRefiner_NoFM_36M"][sk], fvk[rtag]["Ours_Flow_FM_36M"][sk]
            dni, dri, dfi = fvi[rtag]["Ours_NoFlow_Perc_33M"][sk], fvi[rtag]["Ours_ResRefiner_NoFM_36M"][sk], fvi[rtag]["Ours_Flow_FM_36M"][sk]
            ps_bold = f"\\textbf{{{drk['psnr']:.2f}}}" if drk["psnr"] >= dfk["psnr"] else f"{drk['psnr']:.2f}"
            out.append(
                f"{rlbl}, {sk}~dB & "
                f"{dnk['psnr']:.2f}/{dnk['lpips']:.4f}/{dnk['dists']:.4f} ({dni['top1']:.1f}\\%) & "
                f"{ps_bold}/\\textbf{{{drk['lpips']:.4f}}}/{drk['dists']:.4f} ({dri['top1']:.1f}\\%) & "
                f"{dfk['psnr']:.2f}/{dfk['lpips']:.4f}/{dfk['dists']:.4f} ({dfi['top1']:.1f}\\%) & "
                f"{_ci(fvc[rtag][sk]['lpips'], 4)} \\\\"
            )
    out.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
    ])
    (TAB_DIR / "tab4_multicbr_and_uclr.tex").write_text("\n".join(out) + "\n", encoding="utf-8")


def write_tab5_soft_and_calib(m: dict[str, Any]) -> None:
    hk = m["exp3_hard_vs_soft_and_flow_vs_res"]["hard_vs_soft_kodak24"]
    diag = m["exp3_uclr_diagnostics_clean_v3"]
    cal = diag["uncertainty_calibration_clean300"]
    nfe = diag["uclr_vs_fm_steps_10dB_kodak24"]
    dep = m["exp5_scpba_latency_ms"]

    out = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{(a) 2,200-Step \texttt{Swin-NQ} (\texttt{UCLR-FM}) Soft Posterior vs. Retrained Hard-ML Demapper (\texttt{Kodak24} PSNR$\uparrow$ / LPIPS$\downarrow$, $\mathrm{CBR}=1/48$); and (b) $10$~dB 256-QAM Refiner Step-Count Sweep (Matched NFE Timing) With Separate \texttt{no\_grad} Deployment Runtime}",
        r"\label{tab:soft_and_calib}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.3pt}",
        r"\renewcommand{\arraystretch}{1.04}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"(a) Order \& SNR & Soft (PSNR/LP) & Hard Retr. & Hard 0-Retr. & Soft$-$Retr. \\",
        r"\midrule",
    ]
    for ol, olbl in [("QPSK", "QPSK"), ("16QAM", "16-QAM"), ("64QAM", "64-QAM"), ("256QAM", "256-QAM")]:
        for sk in ("-2", "4", "10"):
            ds, dr, dz = hk[f"Soft_Full_{ol}"][sk], hk[f"Hard_Retrained_{ol}"][sk], hk[f"Hard_ZeroRetrain_{ol}"][sk]
            out.append(
                f"{olbl}, {sk}~dB & {ds['psnr']:.2f}/{ds['lpips']:.3f} & "
                f"{dr['psnr']:.2f}/{dr['lpips']:.3f} & {dz['psnr']:.2f}/{dz['lpips']:.3f} & "
                f"${ds['psnr'] - dr['psnr']:+.2f}$~dB \\\\"
            )
    out.extend([
        r"\midrule",
        r"\textbf{(b) Step Sweep ($10$~dB)} & PSNR (dB) & LPIPS & DISTS & Sweep Time \\",
        r"\midrule",
        f"UCLR ($N=0$, Bypassed) & {nfe['UCLR_NFE0']['psnr']:.2f} & {nfe['UCLR_NFE0']['lpips']:.4f} & {nfe['UCLR_NFE0']['dists']:.4f} & {nfe['UCLR_NFE0']['latency_256_ms']:.1f}~ms \\\\",
        f"UCLR ($N=1$ Step) & {nfe['UCLR_NFE1']['psnr']:.2f} & {nfe['UCLR_NFE1']['lpips']:.4f} & {nfe['UCLR_NFE1']['dists']:.4f} & {nfe['UCLR_NFE1']['latency_256_ms']:.1f}~ms \\\\",
        f"\\textbf{{UCLR ($N=2$, Default)}} & \\textbf{{{nfe['UCLR_NFE2']['psnr']:.2f}}} & \\textbf{{{nfe['UCLR_NFE2']['lpips']:.4f}}} & \\textbf{{{nfe['UCLR_NFE2']['dists']:.4f}}} & \\textbf{{{nfe['UCLR_NFE2']['latency_256_ms']:.1f}~ms}} \\\\",
        f"UCLR-FM ($N=2$ Steps) & {nfe['FM_NFE2']['psnr']:.2f} & {nfe['FM_NFE2']['lpips']:.4f} & {nfe['FM_NFE2']['dists']:.4f} & {nfe['FM_NFE2']['latency_256_ms']:.1f}~ms \\\\",
        f"50-Step Unrolled Ref. & {nfe['FM_NFE50_UnrolledRef']['psnr']:.2f} & {nfe['FM_NFE50_UnrolledRef']['lpips']:.4f} & {nfe['FM_NFE50_UnrolledRef']['dists']:.4f} & {nfe['FM_NFE50_UnrolledRef']['latency_256_ms']:.1f}~ms \\\\",
        r"\midrule",
        f"\\multicolumn{{5}}{{l}}{{Deploy (\\texttt{{no\\_grad}}, $256^2$): UCLR {dep['Ours_UCLR_Base_NFE2']:.2f}~ms, VQ-Flow {dep['Swin_VQ_16QAM_Flow']:.2f}~ms, $E'$ {dep['Ours_UCLR_PermOnly_Ep_NoisyRM14']:.2f}~ms, $G$ {dep['Ours_UCLR_Full_SCPBA_NoisyRM14']:.2f}~ms}} \\\\",
        f"\\multicolumn{{5}}{{l}}{{Clean300[:64] $8$~dB Fading RMSE Corr.: $r_{{\\mathrm{{cube}}}}={cal['pearson_r_subband_rmse_cube']:.4f}$, $r_{{\\mathrm{{swin,32}}}}={cal['pearson_r_subband_rmse_swin']:.4f}$}} \\\\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ])
    (TAB_DIR / "tab5_soft_and_calib.tex").write_text("\n".join(out) + "\n", encoding="utf-8")


def write_tab6_scpba_causal_and_csi(m: dict[str, Any]) -> None:
    u4 = m["exp4_uclr_scpba_causal_matrix"]
    fk = u4["fading16_4bits_kodak24"]
    fi = u4["fading16_4bits_imagenet"]
    csi = u4["imperfect_csi_8dB_kodak24"]
    aw = u4["awgn_checkerboard_12dB_kodak24"]

    dp_gaps = [
        fk[p]["8"]["max_dp_gap"]
        for p in (
            "B_ChannelOnly_NoisyCtrl",
            "C_SemanticOnly_NoisyCtrl",
            "E_HFVar_Heuristic_NoisyCtrl",
            "F_Joint_SCPBA_NoRoute_NoisyCtrl",
            "G_Joint_SCPBA_Full_NoisyCtrl",
            "H_Joint_SCPBA_Full_IdealCtrl",
        )
    ]
    max_dp_all = max(dp_gaps)
    max_dp_g = fk["G_Joint_SCPBA_Full_NoisyCtrl"]["8"]["max_dp_gap"]
    assert max_dp_all < 3.0e-7 and max_dp_g < 2.5e-7
    dp_all_tex = f"{max_dp_all * 1e7:.1f}\\times 10^{{-7}}"
    dp_g_tex = f"{max_dp_g * 1e7:.1f}\\times 10^{{-7}}"

    policy_rows = [
        ("SwinJSCC_16QAM", "SwinJSCC-16QAM (Fixed 16Q, MSE)"),
        ("Swin_VQ_16QAM_Flow", "Swin-VQ-16QAM-Flow (2D VQ + Flow)"),
        ("A0_UCLR2200_Fixed_16QAM", "$A_0$: Base 2.2k-Step UCLR Fixed 16Q"),
        ("A_Uniform_Fixed_16QAM", "$A$: Uniform Fixed 16-QAM (Zero Ctrl)"),
        ("B_ChannelOnly_NoisyCtrl", "$B$: Channel-Only AMC ($8\\times$RM(1,4) Noisy)"),
        ("C_SemanticOnly_NoisyCtrl", "$C$: Semantic-Only Alloc. ($8\\times$RM(1,4) Noisy)"),
        ("F_Joint_SCPBA_NoRoute_NoisyCtrl", "$F$: Prefix Alloc. w/o Routing ($8\\times$RM(1,4))"),
        ("Dp_Fixed16_LearnedPermOnly_NoisyCtrl", "\\textbf{$D'$: Fix16 + Learned 45b Route ($9\\times$RM, 80 slots)}"),
        ("Ep_Fixed16_HFVarPermOnly_NoisyCtrl", "\\textbf{$E'$: Fix16 + 0-Param 45b Route ($9\\times$RM, 80 slots)}"),
        ("D_Fixed16_SemRoute_NoisyCtrl", "$D$: Fix16 + Learned Route ($16\\times$RM Full Hdr)"),
        ("E_HFVar_Heuristic_NoisyCtrl", "\\textbf{$E$: 0-Param Var. + Mixed+Route ($16\\times$RM)}"),
        ("G_Joint_SCPBA_Full_NoisyCtrl", "\\textbf{$G$: Learned Full SC-PBA ($16\\times$RM Noisy Ctrl)}"),
        ("H_Joint_SCPBA_Full_IdealCtrl", "\\textit{$H$: Learned Full SC-PBA (Ideal Error-Free Ctrl)}"),
    ]

    out = [
        r"\begin{table*}[t]",
        r"\centering",
        f"\\caption{{Unified 13-Row \\texttt{{Swin-NQ + UCLR + SC-PBA}} Causal Matrix Under 16-Subband Multipath Fading ($\\mathrm{{CBR}}=1/48$, Billed Physical Rate $\\le 4.0000$~bit/sym Including Reserved $\\mathrm{{RM}}(1,4)$ $[16,5,d_{{\\min}}=8]$ QPSK Slots; $A_0$ Uses Base 2.2k-Step Checkpoint, $A$--$H$ Share the 2.2k+1.2k Jointly Fine-Tuned Checkpoint; $8$~dB \\texttt{{Kodak24}} Top-$K$ vs. DP Max Gap $={dp_all_tex}$, $G={dp_g_tex}$). Cells Report \\texttt{{Kodak24}} PSNR/LPIPS (\\texttt{{Kodak24}} Ctrl FER / \\texttt{{Clean300}} Top-1)}}",
        r"\label{tab:scpba_causal_and_csi}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.6pt}",
        r"\renewcommand{\arraystretch}{1.04}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Policy / Short-Block $\mathrm{RM}(1,4)$ Control Variant & Billed bit/sym & $4$~dB PSNR/LP (FER / Top-1) & $8$~dB PSNR/LP (FER / Top-1) & $12$~dB PSNR/LP (FER / Top-1) & $16$~dB PSNR/LP (FER / Top-1) \\",
        r"\midrule",
    ]
    for pk, plbl in policy_rows:
        if pk in ("A0_UCLR2200_Fixed_16QAM", "Dp_Fixed16_LearnedPermOnly_NoisyCtrl"):
            out.append(r"\midrule")
        bs = fk[pk]["8"]["billed_bits_per_sym"]
        cells = []
        for sk in ("4", "8", "12", "16"):
            dk, di = fk[pk][sk], fi[pk][sk]
            cells.append(f"{dk['psnr']:.2f}/{dk['lpips']:.3f} ({dk['ctrl_fer_pct']:.2f}\\% / {di['top1']:.1f}\\%)")
        out.append(f"{plbl} & {bs:.4f} & " + " & ".join(cells) + r" \\")

    out.extend([
        r"\midrule",
        r"\textbf{(b) Imperfect CSI @ 8 dB (\texttt{Kodak24})} & $A$: Uniform 16Q & $B$: Channel-Only AMC & \textbf{$E'$: 0-Param 45b Route} & \textbf{$D'$: Learned 45b Route} & \textbf{$G$: Full SC-PBA} \\",
        r"\midrule",
    ])
    for clbl, cdisp in [("Perfect", "Perfect CSI ($\\eta=0$)"), ("NMSE_-20dB", "Nominal CSI Err. $-20$~dB"), ("NMSE_-15dB", "Nominal CSI Err. $-15$~dB"), ("NMSE_-10dB", "Nominal CSI Err. $-10$~dB")]:
        cd = csi[clbl]
        out.append(
            f"{cdisp} & {cd['A_Uniform_Fixed_16QAM']['psnr']:.2f}/{cd['A_Uniform_Fixed_16QAM']['lpips']:.3f} & "
            f"{cd['B_ChannelOnly_NoisyCtrl']['psnr']:.2f}/{cd['B_ChannelOnly_NoisyCtrl']['lpips']:.3f} ({cd['B_ChannelOnly_NoisyCtrl']['ctrl_fer_pct']:.2f}\\%) & "
            f"\\textbf{{{cd['Ep_Fixed16_HFVarPermOnly_NoisyCtrl']['psnr']:.2f}}}/{cd['Ep_Fixed16_HFVarPermOnly_NoisyCtrl']['lpips']:.3f} ({cd['Ep_Fixed16_HFVarPermOnly_NoisyCtrl']['ctrl_fer_pct']:.2f}\\%) & "
            f"{cd['Dp_Fixed16_LearnedPermOnly_NoisyCtrl']['psnr']:.2f}/{cd['Dp_Fixed16_LearnedPermOnly_NoisyCtrl']['lpips']:.3f} ({cd['Dp_Fixed16_LearnedPermOnly_NoisyCtrl']['ctrl_fer_pct']:.2f}\\%) & "
            f"{cd['G_Joint_SCPBA_Full_NoisyCtrl']['psnr']:.2f}/{cd['G_Joint_SCPBA_Full_NoisyCtrl']['lpips']:.3f} ({cd['G_Joint_SCPBA_Full_NoisyCtrl']['ctrl_fer_pct']:.2f}\\%) \\\\"
        )

    b3, b4, b5, b6 = aw["3.0b"], aw["4.0b"], aw["5.0b"], aw["6.0b"]
    out.extend([
        r"\midrule",
        f"\\multicolumn{{6}}{{l}}{{\\textbf{{(c) 12 dB Flat AWGN Non-Routed Prefix Alloc. ($F$) vs. 2D Checkerboard:}} "
        f"$3.0$~bit/sym: \\textbf{{{b3['Ours_UCLR_SCPBA_NoisyCtrl']['psnr']:.2f}}} vs. {b3['Checkerboard_Uniform']['psnr']:.2f}~dB ({_ci(b3['paired_ci95_psnr'], 3)}, $\\Delta$DISTS {_ci(b3['paired_ci95_dists'], 4)}); "
        f"$4.0$~bit/sym: {b4['Ours_UCLR_SCPBA_NoisyCtrl']['psnr']:.2f} vs. {b4['Checkerboard_Uniform']['psnr']:.2f}~dB; "
        f"$5.0$~bit/sym: {b5['Ours_UCLR_SCPBA_NoisyCtrl']['psnr']:.2f} vs. {b5['Checkerboard_Uniform']['psnr']:.2f}~dB; "
        f"$6.0$~bit/sym: {b6['Ours_UCLR_SCPBA_NoisyCtrl']['psnr']:.2f} vs. {b6['Checkerboard_Uniform']['psnr']:.2f}~dB.}} \\\\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
    ])
    (TAB_DIR / "tab6_scpba_causal_and_csi.tex").write_text("\n".join(out) + "\n", encoding="utf-8")


def main() -> None:
    assert MASTER_JSON.exists(), f"Missing master JSON: {MASTER_JSON}"
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    m = json.loads(MASTER_JSON.read_text(encoding="utf-8"))
    write_tab1_power_audit(m)
    write_tab2_awgn_main(m)
    write_tab3_iso_ci_and_bpg(m)
    write_tab4_multicbr_and_uclr(m)
    write_tab5_soft_and_calib(m)
    write_tab6_scpba_causal_and_csi(m)
    print(f"[derive_latex_tables] Generated 6 verified LaTeX tables in {TAB_DIR}", flush=True)


if __name__ == "__main__":
    main()
