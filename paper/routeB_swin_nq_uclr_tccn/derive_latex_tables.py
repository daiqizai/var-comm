#!/usr/bin/env python3
"""Programmatic LaTeX Table Generator for Revised Route B IEEE TCCN Manuscript.

Reads `results_routeB_tccn_revision.json` and `results_routeB_tccn_supplement.json`
directly and writes legible, native-width tables `tables/tab1_power_audit.tex` ..
`tables/tab7_imperfect_csi.tex` (`Table I` and `Table VII` single-column `table`;
`Table II`..`Table VI` double-column `table*`), using `\\fitwidth` so double-column
tables render at natural `\\scriptsize` (~7 pt) without aggressive shrinkage while
both 10pt double-column and 12pt single-column compiles have zero Overfull \\hbox.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
REV_JSON = REPO_ROOT / "results/routeB_swin_nq_uclr_20261221/results_routeB_tccn_revision.json"
SUP_JSON = REPO_ROOT / "results/routeB_swin_nq_uclr_20261221/results_routeB_tccn_supplement.json"
TAB_DIR = HERE / "tables"


def _num_short(v: float, digits: int = 2) -> str:
    s = f"{v:+.{digits}f}"
    if s.startswith("+0."):
        return "+." + s[3:]
    if s.startswith("-0."):
        return "-." + s[3:]
    return s


def _ci_short(d: dict[str, float], digits: int = 2, scale: float = 1.0) -> str:
    m = d["mean"] * scale
    lo = d["ci95_low"] * scale
    hi = d["ci95_high"] * scale
    lo_s = _num_short(lo, 3 if (0.0 < abs(lo) < 0.005) else digits)
    hi_s = _num_short(hi, 3 if (0.0 < abs(hi) < 0.005) else digits)
    return f"${_num_short(m, digits)}[{lo_s},{hi_s}]$"


def _lp(v: float) -> str:
    return f"{v:.3f}".lstrip("0")


def write_tab1_power_audit(rev: dict[str, Any]) -> None:
    tr = rev["training"]
    pa = rev["power_audit"]["ImageNet-Clean300"]
    ver = rev["verification"]
    assert ver["max_abs_matched_esn0_error_db"] < 1.1e-6

    rows = [
        ("SwinJSCC_16QAM_Perc", "16QAM", "SwinJSCC-16Q-Perc"),
        ("SwinJSCC_64QAM_Perc", "64QAM", "SwinJSCC-64Q-Perc"),
        ("Swin_DeepJSCC_Q_16QAM", "16QAM", "DeepJSCC-Q (16Q)~\\cite{tung2022deepjsccq}"),
        ("Swin_DeepJSCC_Q_64QAM", "64QAM", "DeepJSCC-Q (64Q)~\\cite{tung2022deepjsccq}"),
        ("Ours_NoUCLR_33M", "16QAM", "Ours w/o UCLR (16Q)"),
        ("Ours_NoUCLR_33M", "64QAM", "Ours w/o UCLR (64Q)"),
        ("Swin_VQ_16QAM_UCLR_N1", "16QAM", "Swin-VQ-16Q + UCLR"),
        ("Ours_UCLR_N1", "QPSK", "\\textbf{Ours (QPSK, 2 bit/sym)}"),
        ("Ours_UCLR_N1", "16QAM", "\\textbf{Ours (16Q, 4 bit/sym)}"),
        ("Ours_UCLR_N1", "64QAM", "\\textbf{Ours (64Q, 6 bit/sym)}"),
        ("Ours_UCLR_N1", "256QAM", "\\textbf{Ours (256Q, 8 bit/sym)}"),
        ("Ours_UCLR_N1_SCPBA", "16QAM", "\\textbf{Ours Stage-2 (16Q)}"),
    ]
    out = [
        r"\begin{table}[!t]",
        r"\centering",
        r"\caption{Parameter Count and Unscaled $300$-Image \texttt{Clean300} Frame-Power Audit at $10$~dB AWGN ($\mathrm{CBR}=1/48$; Matched $P_{\mathrm{frame}}/N_0$ Error $<1.1\times 10^{-6}$~dB Across $1{,}506$ Digital Cells)}",
        r"\label{tab:power_audit}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\renewcommand{\arraystretch}{0.99}",
        r"\fitwidth{\columnwidth}{%",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Model / Mode & Params & Mean & P95 & P99 & Max \\",
        r"\midrule",
    ]
    for mkey, sl, lbl in rows:
        if (mkey, sl) == ("Swin_VQ_16QAM_UCLR_N1", "16QAM"):
            out.append(r"\midrule")
        d = pa[mkey][sl]
        assert d["max_grid_dist"] == 0.0
        pm = f"{tr[mkey]['parameters']/1e6:.3f}M"
        out.append(
            f"{lbl} & {pm} & {d['mean']:.3f} & {d['p95']:.3f} & {d['p99']:.3f} & {d['max']:.3f} \\\\"
        )
    out.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ])
    (TAB_DIR / "tab1_power_audit.tex").write_text("\n".join(out) + "\n", encoding="utf-8")


def write_tab2_awgn_main(rev: dict[str, Any]) -> None:
    kd = rev["exp1_awgn_main"]["Kodak24"]
    im = rev["exp1_awgn_main"]["ImageNet-Clean300"]
    co = rev["exp1_awgn_main"]["MS-COCO-200"]

    rows = [
        ("Full-Res BPG + 5G NR LDPC", "Full-Res BPG + 5G LDPC"),
        ("Adaptive-Scale BPG + 5G NR LDPC", "Adaptive-Scale BPG + 5G LDPC"),
        ("ADJSCC", "\\textit{ADJSCC (Analog, 15.0M)}~\\cite{xu2021adjscc}"),
        ("Official Analog SwinJSCC", "\\textit{Official SwinJSCC (Analog)}~\\cite{yang2024swinjscc}"),
        ("SwinJSCC_16QAM_Perc", "SwinJSCC-16Q-Perc (4b, 33.15M)"),
        ("Swin_DeepJSCC_Q_16QAM", "DeepJSCC-Q 16Q (4b, 33.15M)~\\cite{tung2022deepjsccq}"),
        ("Ours_NoUCLR_33M_16QAM", "\\textbf{Ours w/o UCLR (16Q, 33.15M)}"),
        ("SwinJSCC_64QAM_Perc", "SwinJSCC-64Q-Perc (6b, 33.15M)"),
        ("Swin_DeepJSCC_Q_64QAM", "DeepJSCC-Q 64Q (6b, 33.15M)~\\cite{tung2022deepjsccq}"),
        ("Ours_NoUCLR_33M_64QAM", "\\textbf{Ours w/o UCLR (64Q, 33.15M)}"),
        ("Swin_VQ_16QAM_UCLR_N1", "Swin-VQ-16Q + UCLR (4b, 36.65M)"),
        ("Ours_UCLR_N1_QPSK", "Ours: Swin-NQ + UCLR (QPSK, 2b)"),
        ("Ours_UCLR_N1_16QAM", "\\textbf{Ours: Swin-NQ + UCLR (16Q, 4b)}"),
        ("Ours_UCLR_N1_64QAM", "\\textbf{Ours: Swin-NQ + UCLR (64Q, 6b)}"),
        ("Ours_UCLR_N1_256QAM", "\\textbf{Ours: Swin-NQ + UCLR (256Q, 8b)}"),
    ]
    out = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{Multi-Dataset AWGN Benchmark ($\mathrm{CBR}=1/48$, $k=32$, Per-Frame Matched $P_{\mathrm{frame}}/N_0$, $6{,}600$-Step Common Perceptual Reconstruction Objective). \texttt{Kodak24} Columns Report PSNR (dB$\uparrow$) / LPIPS ($\downarrow$) / DISTS ($\downarrow$); Rightmost Columns Report Disjoint \texttt{ImageNet-Clean300} Top-1 (\%$\uparrow$) and \texttt{MS-COCO-200} DISTS ($\downarrow$) / CLIP-T ($\uparrow$)}",
        r"\label{tab:awgn_main}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\renewcommand{\arraystretch}{0.99}",
        r"\fitwidth{\textwidth}{%",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Method (Order, Tier) & \texttt{Kodak24} $-2$~dB & \texttt{Kodak24} $4$~dB & \texttt{Kodak24} $10$~dB & \texttt{Kodak24} $18$~dB & \texttt{Clean300} Top-1 (\%) & \texttt{COCO} $-2 / 10$~dB \\",
        r" & PSNR / LP / DI & PSNR / LP / DI & PSNR / LP / DI & PSNR / LP / DI & $-2 / 4 / 10 / 18$~dB & DISTS / CLIP-T \\",
        r"\midrule",
    ]
    for mk, mlbl in rows:
        if mk in ("SwinJSCC_16QAM_Perc", "SwinJSCC_64QAM_Perc", "Swin_VQ_16QAM_UCLR_N1"):
            out.append(r"\midrule")
        kcells = []
        for sk in ("-2", "4", "10", "18"):
            dk = kd[sk]["rows"][mk]
            kcells.append(f"{dk['psnr']:.2f}/{_lp(dk['lpips'])}/{_lp(dk['dists'])}")
        t1_s = "/".join(f"{im[sk]['rows'][mk]['top1']:.1f}" for sk in ("-2", "4", "10", "18"))
        c_m2, c_10 = co["-2"]["rows"][mk], co["10"]["rows"][mk]
        co_s = f"{_lp(c_m2['dists'])}/{_lp(c_m2['clip_t'])} $|$ {_lp(c_10['dists'])}/{_lp(c_10['clip_t'])}"
        out.append(f"{mlbl} & " + " & ".join(kcells) + f" & {t1_s} & {co_s} \\\\")
    out.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
    ])
    (TAB_DIR / "tab2_awgn_main.tex").write_text("\n".join(out) + "\n", encoding="utf-8")


def write_tab3_iso_ci_and_bpg(rev: dict[str, Any]) -> None:
    kd = rev["exp1_awgn_main"]["Kodak24"]
    im = rev["exp1_awgn_main"]["ImageNet-Clean300"]
    co = rev["exp1_awgn_main"]["MS-COCO-200"]
    nom_k = rev["nominal_unit_n0_sensitivity"]["Kodak24"]
    nom_i = rev["nominal_unit_n0_sensitivity"]["ImageNet-Clean300"]
    snrs = ("-2", "1", "4", "7", "10", "13", "18")

    p16_vq = "Ours_UCLR_N1_16QAM minus Swin_VQ_16QAM_UCLR_N1"
    p16_dq = "Ours_UCLR_N1_16QAM minus Swin_DeepJSCC_Q_16QAM"
    p16_sw = "Ours_UCLR_N1_16QAM minus SwinJSCC_16QAM_Perc"
    p64_dq = "Ours_UCLR_N1_64QAM minus Swin_DeepJSCC_Q_64QAM"
    p64_sw = "Ours_UCLR_N1_64QAM minus SwinJSCC_64QAM_Perc"

    ci_rows = [
        ("Kod. $\\Delta$PSNR: 16Q$-$VQ", kd, p16_vq, "psnr", 2, 1.0),
        ("Kod. $10^2\\Delta$LP: 16Q$-$VQ", kd, p16_vq, "lpips", 2, 100.0),
        ("Kod. $10^2\\Delta$DI: 16Q$-$VQ", kd, p16_vq, "dists", 2, 100.0),
        ("Cln. $\\Delta$PSNR: 16Q$-$VQ", im, p16_vq, "psnr", 2, 1.0),
        ("Cln. $10^2\\Delta$LP: 16Q$-$VQ", im, p16_vq, "lpips", 2, 100.0),
        ("Cln. $10^2\\Delta$DI: 16Q$-$VQ", im, p16_vq, "dists", 2, 100.0),
        ("Kod. $\\Delta$PSNR: 16Q$-$JSCCQ", kd, p16_dq, "psnr", 2, 1.0),
        ("Cln. $\\Delta$PSNR: 16Q$-$JSCCQ", im, p16_dq, "psnr", 2, 1.0),
        ("Kod. $\\Delta$PSNR: 16Q$-$Sw16Q", kd, p16_sw, "psnr", 2, 1.0),
        ("Kod. $\\Delta$PSNR: 64Q$-$JSCCQ", kd, p64_dq, "psnr", 2, 1.0),
        ("Kod. $\\Delta$PSNR: 64Q$-$Sw64Q", kd, p64_sw, "psnr", 2, 1.0),
    ]

    out = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{(a) All-Seven-SNR Pointwise Matched-Order Paired Bootstrap 95\% CIs ($5{,}000$ Resamples; $\Delta\text{PSNR}>0$ and $10^2\Delta\text{LP}, 10^2\Delta\text{DI}<0$ Favor Ours), (b) Nominal Unit-$N_0$ Power Check, and (c) Full-Res vs. Adaptive-Scale \texttt{BPG + 5G NR LDPC} Outage/Scale Audit}",
        r"\label{tab:iso_ci_and_bpg}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.35pt}",
        r"\renewcommand{\arraystretch}{0.99}",
        r"\fitwidth{\textwidth}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\textbf{(a) Iso-Order Paired 95\% CI} & $-2$~dB & $1$~dB & $4$~dB & $7$~dB & $10$~dB & $13$~dB & $18$~dB \\",
        r"\midrule",
    ]
    for lbl, src, pair, met, dig, sc in ci_rows:
        if lbl == "Kod. $\\Delta$PSNR: 16Q$-$JSCCQ":
            out.append(r"\midrule")
        cells = [_ci_short(src[s]["paired_ci95"][pair][met], dig, sc) for s in snrs]
        out.append(f"{lbl} & " + " & ".join(cells) + r" \\")

    nom_k_s = ", ".join(f"${s}$~dB {_ci_short(nom_k[s]['paired_ci95'][p16_vq]['psnr'], 2)}" for s in ("-2", "4", "10", "18"))
    nom_i_s = ", ".join(f"${s}$~dB {_ci_short(nom_i[s]['paired_ci95'][p16_vq]['psnr'], 2)}" for s in ("-2", "4", "10", "18"))
    out.extend([
        r"\midrule",
        f"\\multicolumn{{8}}{{p{{0.95\\textwidth}}}}{{\\textbf{{(b) Nominal-$N_0$ ($N_0=10^{{-\\mathrm{{SNR}}/10}}$, 16Q$-$VQ $\\Delta$PSNR):}} \\texttt{{Kodak24}}: {nom_k_s}; \\texttt{{Clean300}}: {nom_i_s}.}} \\\\",
        r"\midrule",
    ])

    def _bpg_part(ds_d: dict[str, Any], ds_lbl: str, s_list: tuple[str, ...]) -> str:
        parts = []
        for s in s_list:
            rf = ds_d[s]["rows"]["Full-Res BPG + 5G NR LDPC"]["nr"]
            ra = ds_d[s]["rows"]["Adaptive-Scale BPG + 5G NR LDPC"]["nr"]
            assert rf["ldpc_crc_fail_pct"] == 0.0 and ra["ldpc_crc_fail_pct"] == 0.0
            sc_d = ra["scale_counts"]
            s1, sh, sq = sc_d.get("1.0", 0), sc_d.get("0.5", 0), sc_d.get("0.25", 0)
            parts.append(
                f"${s}$~dB Full {rf['outage_pct']:.1f}\\% / Adapt {ra['outage_pct']:.1f}\\% ({s1}/{sh}/{sq})"
            )
        return f"\\textbf{{{ds_lbl}:}} " + ", ".join(parts)

    bpg_summary = "; ".join([
        _bpg_part(kd, "Kodak24", ("-2", "1", "4")),
        _bpg_part(im, "Clean300", ("-2", "1", "4")),
        _bpg_part(co, "COCO-200", ("-2", "4", "10")),
    ])
    out.append(
        f"\\multicolumn{{8}}{{p{{0.95\\textwidth}}}}{{\\textbf{{(c) BPG+LDPC Outage (\\%, CRC fail 0.0\\% everywhere) \\& Adaptive Scale Counts ($1\\!\\times$/$\\frac{{1}}{{2}}\\!\\times$/$\\frac{{1}}{{4}}\\!\\times$):}} {bpg_summary}.}} \\\\"
    )
    out.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
    ])
    (TAB_DIR / "tab3_iso_ci_and_bpg.tex").write_text("\n".join(out) + "\n", encoding="utf-8")


def write_tab4_isobit_and_multicbr(rev: dict[str, Any]) -> None:
    ib = rev["exp2_iso_bit"]
    mc_k = rev["exp3_multi_cbr"]["Kodak24"]
    mc_i = rev["exp3_multi_cbr"]["ImageNet-Clean300"]
    snrs = ("-2", "1", "4", "7", "10", "13", "18")

    out = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{(a) Single-Checkpoint Fixed-Payload (\texttt{Iso-Bit}: $2 b N_{\mathrm{sym}}(k) = \text{const}$ at $256^2$) Cross-Order Crossover Across All Seven AWGN SNRs (\texttt{Kodak24} / \texttt{Clean300} PSNR in dB); and (b) Four-Rate Multi-CBR Generalization at $10$~dB AWGN (\texttt{Kodak24} PSNR/LPIPS and \texttt{Clean300} PSNR)}",
        r"\label{tab:isobit_multicbr}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.5pt}",
        r"\renewcommand{\arraystretch}{0.99}",
        r"\fitwidth{\textwidth}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\textbf{(a) Single-Checkpoint Iso-Bit} & $-2$~dB & $1$~dB & $4$~dB & $7$~dB & $10$~dB & $13$~dB & $18$~dB \\",
        r"\midrule",
    ]
    iso_specs = [
        ("16384", "QPSK_k64", "$0.250$~bpp: QPSK ($k=64$)"),
        ("16384", "16QAM_k32", "$0.250$~bpp: 16-QAM ($k=32$)"),
        ("16384", "256QAM_k16", "$0.250$~bpp: 256-QAM ($k=16$)"),
        ("16384_ci", "QPSK_k64 minus 16QAM_k32", "\\textit{Clean300 CI: QPSK$_{64}-$16Q$_{32}$}"),
        ("24576", "QPSK_k96", "$0.375$~bpp: QPSK ($k=96$)"),
        ("24576", "64QAM_k32", "$0.375$~bpp: 64-QAM ($k=32$)"),
        ("24576_ci", "QPSK_k96 minus 64QAM_k32", "\\textit{Clean300 CI: QPSK$_{96}-$64Q$_{32}$}"),
        ("32768", "16QAM_k64", "$0.500$~bpp: 16-QAM ($k=64$)"),
        ("32768", "256QAM_k32", "$0.500$~bpp: 256-QAM ($k=32$)"),
    ]
    for bkey, rkey, lbl in iso_specs:
        if bkey in ("24576", "32768") and ("QPSK_k96" in rkey or "16QAM_k64" in rkey):
            out.append(r"\midrule")
        if bkey.endswith("_ci"):
            b_real = bkey.split("_")[0]
            cells = [_ci_short(ib[b_real]["ImageNet-Clean300"][s]["paired_ci95"][rkey]["psnr"], 2) for s in snrs]
        else:
            cells = [
                f"{ib[bkey]['Kodak24'][s]['rows'][rkey]['psnr']:.2f}/{ib[bkey]['ImageNet-Clean300'][s]['rows'][rkey]['psnr']:.2f}"
                for s in snrs
            ]
        out.append(f"{lbl} & " + " & ".join(cells) + r" \\")

    out.extend([
        r"\midrule",
        r"\textbf{(b) 4-Rate Multi-CBR @ 10 dB} & \multicolumn{2}{c}{$\mathrm{CBR}=1/96$ ($k=16$)} & $\mathrm{CBR}=1/48$ ($k=32$) & \multicolumn{2}{c}{$\mathrm{CBR}=1/24$ ($k=64$)} & \multicolumn{2}{c}{$\mathrm{CBR}=1/16$ ($k=96$)} \\",
        r"\midrule",
    ])
    for mk, mlbl in [
        ("Adaptive-Scale BPG + 5G NR LDPC", "Adapt. BPG + 5G LDPC"),
        ("Swin_DeepJSCC_Q_16QAM", "DeepJSCC-Q (16Q, 4 bit/sym)"),
        ("SwinJSCC_64QAM_Perc", "SwinJSCC-64Q-Perc (6 bit/sym)"),
        ("Swin_VQ_16QAM_UCLR_N1", "Swin-VQ-16Q + UCLR (4 bit/sym)"),
        ("Ours_UCLR_N1_16QAM", "\\textbf{Ours: Swin-NQ+UCLR (16Q)}"),
        ("Ours_UCLR_N1_256QAM", "\\textbf{Ours: Swin-NQ+UCLR (256Q)}"),
    ]:
        c16, c32, c64, c96 = (mc_k[k]["10"]["rows"][mk] for k in ("16", "32", "64", "96"))
        i16, i32, i64, i96 = (mc_i[k]["10"]["rows"][mk] for k in ("16", "32", "64", "96"))
        def _fmt(ck, ci):
            return f"{ck['psnr']:.2f}/{_lp(ck['lpips'])} ({ci['psnr']:.2f})"
        out.append(
            f"{mlbl} & \\multicolumn{{2}}{{c}}{{{_fmt(c16,i16)}}} & {_fmt(c32,i32)} & "
            f"\\multicolumn{{2}}{{c}}{{{_fmt(c64,i64)}}} & \\multicolumn{{2}}{{c}}{{{_fmt(c96,i96)}}} \\\\"
        )
    out.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
    ])
    (TAB_DIR / "tab4_isobit_and_multicbr.tex").write_text("\n".join(out) + "\n", encoding="utf-8")


def write_tab5_uclr_ablations(rev: dict[str, Any], sup: dict[str, Any]) -> None:
    ab_k = rev["exp4_ablations"]["Kodak24"]
    fa_k = sup["fading_tdlc_uclr_ablations"]["Kodak24"]
    fa_i = sup["fading_tdlc_uclr_ablations"]["ImageNet-Clean300"]
    lat = rev["latency"]
    lat_pol = sup["polar_control_latency"]
    rk = rev["rank_correlation"]

    models = [
        ("Ours_UCLR_N1", "\\textbf{Default $N=1$}"),
        ("Ours_UCLR_N2", "$N=2$ ($36.65$M)"),
        ("Ours_IsoDecoder_36M_NoSigma", "w/o Uncert. ($36.65$M)"),
        ("Ours_UCLR_wo_BinFloor", "w/o $1/(3L^2)$ ($36.65$M)"),
        ("Ours_NoUCLR_33M", "w/o UCLR ($33.15$M)"),
        ("Ours_UCLR_HardML", "Hard-ML ($36.65$M)"),
    ]

    regimes = [
        ("Kod. AWGN $1/96$, QPSK $-2$~dB", ab_k["16"]["QPSK"]["-2"]["rows"]),
        ("Kod. AWGN $1/96$, 16Q $4$~dB", ab_k["16"]["16QAM"]["4"]["rows"]),
        ("Kod. AWGN $1/96$, 256Q $10$~dB", ab_k["16"]["256QAM"]["10"]["rows"]),
        ("Kod. AWGN $1/48$, QPSK $-2$~dB", ab_k["32"]["QPSK"]["-2"]["rows"]),
        ("Kod. AWGN $1/48$, 16Q $4$~dB", ab_k["32"]["16QAM"]["4"]["rows"]),
        ("Kod. AWGN $1/48$, 16Q $10$~dB", ab_k["32"]["16QAM"]["10"]["rows"]),
        ("Kod. AWGN $1/48$, 256Q $10$~dB", ab_k["32"]["256QAM"]["10"]["rows"]),
        ("Kod. TDL-C Block-16Q, $4$~dB", fa_k["block_16QAM"]["4"]["rows"]),
        ("Kod. TDL-C Block-16Q, $8$~dB", fa_k["block_16QAM"]["8"]["rows"]),
        ("Kod. TDL-C Adapt-QAM, $4$~dB", fa_k["adaptive_QAM_block"]["4"]["rows"]),
        ("Kod. TDL-C Adapt-QAM, $8$~dB", fa_k["adaptive_QAM_block"]["8"]["rows"]),
        ("Cln. TDL-C Adapt-QAM, $8$~dB", fa_i["adaptive_QAM_block"]["8"]["rows"]),
    ]

    out = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{Independently Retrained ($6{,}600$-Step) Stage-1 Receiver and Bottleneck Restorer Ablations (PSNR in dB$\uparrow$ / LPIPS$\downarrow$), Full $300$-Image \texttt{ImageNet-Clean300} ($4{,}800$-Subband) Error Rank Correlation, and Median Synchronized A800 Latency ($256\times 256$, $B=1$)}",
        r"\label{tab:uclr_ablations}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.1pt}",
        r"\renewcommand{\arraystretch}{0.99}",
        r"\fitwidth{\textwidth}{%",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Dataset / Channel / Rate / Order & " + " & ".join(lbl for _, lbl in models) + r" \\",
        r"\midrule",
    ]
    for rlbl, rdict in regimes:
        if rlbl in ("Kod. AWGN $1/48$, QPSK $-2$~dB", "Kod. TDL-C Block-16Q, $4$~dB"):
            out.append(r"\midrule")
        cells = [f"{rdict[m]['psnr']:.2f}/{_lp(rdict[m]['lpips'])}" for m, _ in models]
        out.append(f"{rlbl} & " + " & ".join(cells) + r" \\")

    rc_q = rk["image_subband"]["quantizer"]
    rc_s = rk["image_subband"]["swin_32ch"]
    out.extend([
        r"\midrule",
        f"\\multicolumn{{7}}{{p{{0.94\\textwidth}}}}{{\\textbf{{Clean300 Rank Corr. ($4{{,}}800$ subbands, $8$~dB):}} "
        f"Quant. cube $r={rc_q['pearson']:.4f}, \\rho={rc_q['spearman']:.4f}$ (slope ${rc_q['slope']:.2f}$); "
        f"32-ch Swin $r={rc_s['pearson']:.4f}, \\rho={rc_s['spearman']:.4f}$ (slope ${rc_s['slope']:.2f}$). "
        f"\\textbf{{Latency ($256^2$):}} Mod. ${lat['UCLR_N1_module']['median_ms']:.2f}$~ms; "
        f"JSCC-Q ${lat['Swin_DeepJSCC_Q_16QAM']['median_ms']:.2f}$~ms; "
        f"w/o UCLR ${lat['Ours_NoUCLR_33M']['median_ms']:.2f}$~ms; "
        f"VQ ${lat['Swin_VQ_16QAM_UCLR_N1']['median_ms']:.2f}$~ms; "
        f"\\textbf{{Ours $N\\!=\\!1$ ${lat['Ours_UCLR_N1']['median_ms']:.2f}$~ms}}; "
        f"$N\\!=\\!2$ ${lat['Ours_UCLR_N2']['median_ms']:.2f}$~ms; "
        f"+RM ${lat['Ep_SpatialVar45b_NoisyRM14']['median_ms']:.2f}$~ms; "
        f"+Polar ${lat_pol['median_ms']:.2f}$~ms.}} \\\\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
    ])
    (TAB_DIR / "tab5_uclr_ablations.tex").write_text("\n".join(out) + "\n", encoding="utf-8")


def write_tab6_multipath_main(rev: dict[str, Any], sup: dict[str, Any]) -> None:
    mp_k = rev["multipath"]["Kodak24"]
    mp_i = rev["multipath"]["ImageNet-Clean300"]
    sp_k = sup["multipath_capolar160"]["Kodak24"]
    sp_i = sup["multipath_capolar160"]["ImageNet-Clean300"]

    pol_rows = [
        ("Swin_DeepJSCC_Q_16QAM_SymInterleave", "DeepJSCC-Q 16Q (SymInt.)", "4.0000"),
        ("Swin_VQ_16QAM_UCLR_N1_SymInterleave", "VQ-16Q+UCLR (SymInt.)", "4.0000"),
        ("A_BlockUnif_16Q", "$A_{\\mathrm{blk}}$: Block-Unif. 16Q (0 ctrl)", "4.0000"),
        ("A_SymInterleave_16Q", "$A_{\\mathrm{sym}}$: Sym.-Interl. 16Q (0 ctrl)", "4.0000"),
        ("A_ChanHLP_16Q", "$A_{\\mathrm{hlp}}$: Chan.-HLP (0 ctrl, TDD)", "4.0000"),
        ("B_ChanAMC_NoisyRM14", "$B$: Channel AMC ($8\\times$RM)", "3.9688"),
        ("F_PrefixOnly_NoRoute", "$F$: Prefix Only ($8\\times$RM)", "3.9688"),
        ("E_SpatialVar80b_Mixed_NoisyRM14", "$E$: 80b Route+Top-$K$ ($16\\times$RM)", "3.9375"),
        ("Dp_LearnedSemHead45b_NoisyRM14", "$D'$: 45b SemHead ($9\\times$RM)", "3.9609"),
        ("Ep_SpatialVar45b_NoisyRM14", "\\textbf{$E'_{\\mathrm{RM}}$: 45b Var-Route ($9\\times$RM)}", "3.9609"),
        ("Ep_SpatialVar45b_CAPolar160", "\\textbf{$E'_{\\mathrm{Pol}}$: 45b Var-Route (Polar)}", "3.9609"),
        ("Ep_SpatialVar45b_IdealCtrl", "\\textit{$E'_{\\mathrm{ideal}}$: 45b Route (Ideal)}", "3.9609"),
        ("Ref_SymInterleave_64Q", "\\textit{Ref.: 64-QAM (SymInt., 6b)}", "6.0000"),
        ("Ref_SymInterleave_256Q", "\\textit{Ref.: 256-QAM (SymInt., 8b)}", "8.0000"),
    ]

    def _get(ds_mp, ds_sp, prof: str, sk: str, pk: str) -> dict[str, Any]:
        if pk == "Ep_SpatialVar45b_CAPolar160":
            return ds_sp[prof][sk]["row"]
        return ds_mp[prof][sk]["rows"][pk]

    cp432 = 100.0 * (1.0 - 0.05 ** (1.0 / 432.0))
    cp300 = 100.0 * (1.0 - 0.05 ** (1.0 / 300.0))
    meta_rates = rev.get("multipath_policies_meta", {})
    for pk, _, bps in pol_rows:
        if pk in meta_rates and "billed_bits_per_symbol" in meta_rates[pk]:
            assert abs(float(bps) - float(meta_rates[pk]["billed_bits_per_symbol"])) < 1e-4

    out = [
        r"\begin{table*}[t]",
        r"\centering",
        f"\\caption{{Multipath OFDM Benchmark Across 3GPP TR~38.901 \\texttt{{TDL-C}}, \\texttt{{TDL-A}}, and 4-Tap Rayleigh Profiles ($\\mathrm{{CBR}}=1/48$, Matched $P_{{\\mathrm{{frame}}}}/N_0$, Reserved QPSK Control Slots Billed). \\texttt{{Kodak24}} Reports PSNR/LPIPS [Header FER \\%; $0/432$ \\& $0/300$ Give 95\\% Clopper--Pearson Bounds ${cp432:.2f}\\%$ \\& ${cp300:.2f}\\%$]; \\texttt{{Clean300}} Reports $8$~dB/$12$~dB PSNR ($8$~dB Top-1 \\%)}}",
        r"\label{tab:multipath_main}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.5pt}",
        r"\renewcommand{\arraystretch}{0.99}",
        r"\fitwidth{\textwidth}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Multipath Policy & Billed & \texttt{Kodak} \texttt{TDL-C} & \texttt{Kodak} \texttt{TDL-C} & \texttt{Kodak} \texttt{TDL-C} & \texttt{Clean300} \texttt{TDL-C} & \texttt{Clean300} \texttt{TDL-A} & \texttt{Clean300} \texttt{4-Tap} \\",
        r" & bit/sym & $4$~dB & $8$~dB & $12$~dB & $8/12$~dB (Top-1) & $8/12$~dB (Top-1) & $8/12$~dB (Top-1) \\",
        r"\midrule",
    ]
    for pk, plbl, bps in pol_rows:
        if pk in ("A_BlockUnif_16Q", "B_ChanAMC_NoisyRM14", "Ref_SymInterleave_64Q"):
            out.append(r"\midrule")
        c_k = []
        for sk in ("4", "8", "12"):
            rk = _get(mp_k, sp_k, "TDL-C", sk, pk)
            fer_s = f"[{100*rk['control']['fer']:.1f}\\%]" if ("control" in rk and not rk["control"].get("ideal_by_construction")) else ""
            c_k.append(f"{rk['psnr']:.2f}/{_lp(rk['lpips'])}{fer_s}")
        c_i = []
        for prof in ("TDL-C", "TDL-A", "4-Tap"):
            r8 = _get(mp_i, sp_i, prof, "8", pk)
            r12 = _get(mp_i, sp_i, prof, "12", pk)
            c_i.append(f"{r8['psnr']:.2f}/{r12['psnr']:.2f}({r8['top1']:.1f}\\%)")
        out.append(f"{plbl} & {bps} & " + " & ".join(c_k) + " & " + " & ".join(c_i) + r" \\")

    ci_pol_k8 = sp_k["TDL-C"]["8"]["paired_ci95"]["Ep_SpatialVar45b_CAPolar160 minus A_SymInterleave_16Q"]["psnr"]
    ci_pol_k12 = sp_k["TDL-C"]["12"]["paired_ci95"]["Ep_SpatialVar45b_CAPolar160 minus A_SymInterleave_16Q"]["psnr"]
    ci_pol_c8 = sp_i["TDL-C"]["8"]["paired_ci95"]["Ep_SpatialVar45b_CAPolar160 minus A_SymInterleave_16Q"]["psnr"]
    ci_pol_a8 = sp_i["TDL-A"]["8"]["paired_ci95"]["Ep_SpatialVar45b_CAPolar160 minus A_SymInterleave_16Q"]["psnr"]
    ci_pol_48 = sp_i["4-Tap"]["8"]["paired_ci95"]["Ep_SpatialVar45b_CAPolar160 minus A_SymInterleave_16Q"]["psnr"]
    out.extend([
        r"\midrule",
        f"\\multicolumn{{8}}{{p{{0.95\\textwidth}}}}{{\\textbf{{Paired 95\\% CI ($E'_{{\\mathrm{{Pol}}}} - A_{{\\mathrm{{sym}}}}$ vs. Symbol Interleaving):}} "
        f"\\texttt{{Kodak24}} \\texttt{{TDL-C}} $8$~dB {_ci_short(ci_pol_k8, 2)}, $12$~dB {_ci_short(ci_pol_k12, 2)}; "
        f"\\texttt{{Clean300}} $8$~dB: \\texttt{{TDL-C}} {_ci_short(ci_pol_c8, 2)}, \\texttt{{TDL-A}} {_ci_short(ci_pol_a8, 2)}, \\texttt{{4-Tap}} {_ci_short(ci_pol_48, 2)}.}} \\\\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
    ])
    (TAB_DIR / "tab6_multipath_main.tex").write_text("\n".join(out) + "\n", encoding="utf-8")


def write_tab7_imperfect_csi(rev: dict[str, Any], sup: dict[str, Any]) -> None:
    ic_k = rev["imperfect_csi"]["Kodak24"]["TDL-C"]
    sp_k = sup["imperfect_csi_capolar160"]["Kodak24"]["TDL-C"]
    sp_i = sup["imperfect_csi_capolar160"]["ImageNet-Clean300"]["TDL-C"]
    pair_pol = "Ep_SpatialVar45b_CAPolar160 minus A_SymInterleave_16Q"

    out = [
        r"\begin{table}[!t]",
        r"\centering",
        r"\caption{Orthogonal MMSE Imperfect-CSI Sweep on 3GPP \texttt{TDL-C} at $8$~dB (\texttt{Kodak24} PSNR in dB [Polar Header FER \%], Plus \texttt{Clean300} $\Delta$PSNR Summary) Under Reciprocal TDD and FDD ($-15$~dB Feedback Noise)}",
        r"\label{tab:imperfect_csi}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.3pt}",
        r"\renewcommand{\arraystretch}{0.99}",
        r"\fitwidth{\columnwidth}{%",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Duplex / CSIR $\eta$ & $A_{\mathrm{sym}}$ & $A_{\mathrm{hlp}}$ & $B_{\mathrm{AMC}}$ & $E'_{\mathrm{RM}}$ & \textbf{$E'_{\mathrm{Pol}}$} \\",
        r"\midrule",
    ]
    for mode in ("TDD", "FDD"):
        if mode == "FDD":
            out.append(r"\midrule")
        for nmse, nlbl in [
            ("Perfect", f"{mode} $\\eta\\!=\\!0$"),
            ("-25", f"{mode} $-25$~dB"),
            ("-20", f"{mode} $-20$~dB"),
            ("-15", f"{mode} $-15$~dB"),
            ("-10", f"{mode} $-10$~dB"),
        ]:
            rows = ic_k[mode][nmse]["rows"]
            pol_r = sp_k[mode][nmse]["row"]
            c_rm = rows["Ep_SpatialVar45b_NoisyRM14"]
            p_sym = rows["A_SymInterleave_16Q"]["psnr"]
            p_hlp = rows["A_ChanHLP_16Q"]["psnr"]
            p_amc = rows["B_ChanAMC_NoisyRM14"]["psnr"]
            p_rm = c_rm["psnr"]
            p_pol = pol_r["psnr"]
            best_p = max(p_sym, p_hlp, p_amc, p_rm, p_pol)
            s_sym = f"\\textbf{{{p_sym:.2f}}}" if abs(p_sym - best_p) < 1e-4 else f"{p_sym:.2f}"
            s_hlp = f"\\textbf{{{p_hlp:.2f}}}" if abs(p_hlp - best_p) < 1e-4 else f"{p_hlp:.2f}"
            s_pol = f"\\textbf{{{p_pol:.2f}}}" if abs(p_pol - best_p) < 1e-4 else f"{p_pol:.2f}"
            out.append(
                f"{nlbl} & {s_sym} & {s_hlp} & {p_amc:.2f} & {p_rm:.2f} & "
                f"{s_pol} [{100*pol_r['control']['fer']:.1f}\\%] \\\\"
            )
    cln_tdd = ", ".join(f"{lb}:{sp_i['TDD'][nk]['paired_ci95'][pair_pol]['psnr']['mean']:+.2f}" for nk, lb in [("Perfect", "$\\eta\\!=\\!0$"), ("-20", "$-20$"), ("-15", "$-15$"), ("-10", "$-10$")])
    cln_fdd = ", ".join(f"{lb}:{sp_i['FDD'][nk]['paired_ci95'][pair_pol]['psnr']['mean']:+.2f}" for nk, lb in [("Perfect", "$\\eta\\!=\\!0$"), ("-20", "$-20$"), ("-15", "$-15$"), ("-10", "$-10$")])
    out.extend([
        r"\midrule",
        f"\\multicolumn{{6}}{{p{{0.94\\columnwidth}}}}{{\\textbf{{Clean300 TDL-C ($E'_{{\\mathrm{{Pol}}}} - A_{{\\mathrm{{sym}}}}$):}} TDD {cln_tdd}; FDD {cln_fdd}~dB (significant through $-20$~dB; parity at $-15$~dB).}} \\\\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ])
    (TAB_DIR / "tab7_imperfect_csi.tex").write_text("\n".join(out) + "\n", encoding="utf-8")


def main() -> None:
    assert REV_JSON.exists() and SUP_JSON.exists()
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    rev = json.loads(REV_JSON.read_text(encoding="utf-8"))
    sup = json.loads(SUP_JSON.read_text(encoding="utf-8"))
    write_tab1_power_audit(rev)
    write_tab2_awgn_main(rev)
    write_tab3_iso_ci_and_bpg(rev)
    write_tab4_isobit_and_multicbr(rev)
    write_tab5_uclr_ablations(rev, sup)
    write_tab6_multipath_main(rev, sup)
    write_tab7_imperfect_csi(rev, sup)
    print(f"[derive_latex_tables] Generated 7 verified, native-width LaTeX tables in {TAB_DIR}", flush=True)


if __name__ == "__main__":
    main()
