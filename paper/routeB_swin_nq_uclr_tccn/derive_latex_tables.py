#!/usr/bin/env python3
r"""Programmatic LaTeX Table Generator for Round-2 Revised Route B IEEE TCCN Manuscript.

Reads `results_routeB_tccn_revision.json`, `results_routeB_tccn_supplement.json`,
and `results_routeB_tccn_round2.json` directly and writes legible, native-width tables
`tables/tab1_power_audit.tex` .. `tables/tab7_imperfect_csi.tex`:
- Unified uncertainty-free `Ours: Swin-NQ + 1-Step BLR (36.65M)` primary model and
  `Ours w/o BLR (33.15M)` restorer-free model;
- Parameter-symmetric `DeepJSCC-Q` baselines in BOTH `33.15M` and `36.65M` (`+ BLR`) tiers;
- Slimmed typography on Tables II & III (unary sign spacing `{+}`/`{-}` eliminating
  binary-operator `\medmuskip` bloat so tables render at crisp native `\scriptsize`);
- Dual `Matched-Es/N0` (annotated bandwidth cost) and `Matched-Eb/N0` `Iso-Bit` tables;
- Unified Stage-1 single-checkpoint 3GPP multipath table under a 16-QAM RF ceiling
  with `64-QAM` & `256-QAM` higher-order references, 4-bit digital CQI `A_hlp-Q`,
  and balanced Stage-2 (`1:1:1` AWGN/SymInt/Routed) `SemHead (D')` ablation.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
REV_JSON = REPO_ROOT / "results/routeB_swin_nq_uclr_20261221/results_routeB_tccn_revision.json"
SUP_JSON = REPO_ROOT / "results/routeB_swin_nq_uclr_20261221/results_routeB_tccn_supplement.json"
R2_JSON = REPO_ROOT / "results/routeB_swin_nq_uclr_20261221/results_routeB_tccn_round2.json"
TAB_DIR = HERE / "tables"


def _u_num(v: float, digits: int = 2) -> str:
    r"""Formats signed number with unary math sign `{+}`/`{-}` to eliminate `\medmuskip` bloat."""
    use_d = 3 if (digits == 2 and abs(v) < 0.005) else digits
    s = f"{v:+.{use_d}f}"
    sign = "{+}" if v >= 0.0 else "{-}"
    body = s[1:]
    if body.startswith("0."):
        body = "." + body[2:]
    return sign + body


def _ci_compact(d: dict[str, float], digits: int = 2, scale: float = 1.0) -> str:
    m = d["mean"] * scale
    lo = d["ci95_low"] * scale
    hi = d["ci95_high"] * scale
    return f"${_u_num(m, digits)}[{_u_num(lo, digits)},{_u_num(hi, digits)}]$"


def _lp(v: float) -> str:
    return f"{v:.3f}".lstrip("0")


def write_tab1_power_audit(rev: dict[str, Any], r2: dict[str, Any]) -> None:
    tr1 = rev["training"]
    tr2 = r2["training_r2"]
    pa1 = rev["power_audit"]["ImageNet-Clean300"]
    pa2 = r2["power_audit_r2"]["ImageNet-Clean300"]
    assert rev["verification"]["max_abs_matched_esn0_error_db"] < 5e-5
    assert r2["verification"]["max_abs_matched_esn0_error_db"] < 5e-5

    def _get(mkey: str, sl: str) -> tuple[int, dict[str, Any]]:
        if mkey in tr2:
            return tr2[mkey]["parameters"], pa2[mkey][sl]
        return tr1[mkey]["parameters"], pa1[mkey][sl]

    rows = [
        ("SwinJSCC_16QAM_Perc", "16QAM", "SwinJSCC-16Q-Perc"),
        ("SwinJSCC_64QAM_Perc", "64QAM", "SwinJSCC-64Q-Perc"),
        ("Swin_DeepJSCC_Q_16QAM", "16QAM", "DeepJSCC-Q (16Q)~\\cite{tung2022deepjsccq}"),
        ("Swin_DeepJSCC_Q_64QAM", "64QAM", "DeepJSCC-Q (64Q)~\\cite{tung2022deepjsccq}"),
        ("Ours_NoUCLR_33M", "16QAM", "\\textbf{Ours w/o BLR (16Q)}"),
        ("Ours_NoUCLR_33M", "64QAM", "\\textbf{Ours w/o BLR (64Q)}"),
        ("Swin_DeepJSCC_Q_16QAM_BLR", "16QAM", "DeepJSCC-Q + BLR (16Q)"),
        ("Swin_DeepJSCC_Q_64QAM_BLR", "64QAM", "DeepJSCC-Q + BLR (64Q)"),
        ("Swin_VQ_16QAM_BLR", "16QAM", "Swin-VQ-16Q + BLR"),
        ("Ours_IsoDecoder_36M_NoSigma", "QPSK", "\\textbf{Ours + BLR (QPSK, 2b)}"),
        ("Ours_IsoDecoder_36M_NoSigma", "16QAM", "\\textbf{Ours + BLR (16Q, 4b)}"),
        ("Ours_IsoDecoder_36M_NoSigma", "64QAM", "\\textbf{Ours + BLR (64Q, 6b)}"),
        ("Ours_IsoDecoder_36M_NoSigma", "256QAM", "\\textbf{Ours + BLR (256Q, 8b)}"),
    ]
    out = [
        r"\begin{table}[!t]",
        r"\centering",
        r"\caption{Parameter Tiers and Unscaled $300$-Image \texttt{Clean300} Frame-Power Audit at $10$~dB AWGN ($\mathrm{CBR}=1/48$; Matched-$P_{\mathrm{frame}}/N_0$ Error $<5\times 10^{-5}$~dB)}",
        r"\label{tab:power_audit}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\renewcommand{\arraystretch}{0.95}",
        r"\fitwidth{\columnwidth}{%",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Model / Constellation Slice & Params & Mean & P95 & P99 & Max \\",
        r"\midrule",
    ]
    for mkey, sl, lbl in rows:
        if (mkey, sl) == ("Swin_DeepJSCC_Q_16QAM_BLR", "16QAM"):
            out.append(r"\midrule")
        n_p, d = _get(mkey, sl)
        assert d["max_grid_dist"] == 0.0
        out.append(
            f"{lbl} & {n_p/1e6:.3f}M & {d['mean']:.3f} & {d['p95']:.3f} & {d['p99']:.3f} & {d['max']:.3f} \\\\"
        )
    out.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ])
    (TAB_DIR / "tab1_power_audit.tex").write_text("\n".join(out) + "\n", encoding="utf-8")


def write_tab2_awgn_main(r2: dict[str, Any]) -> None:
    kd = r2["exp1_awgn_blr"]["Kodak24"]
    im = r2["exp1_awgn_blr"]["ImageNet-Clean300"]
    co = r2["exp1_awgn_blr"]["MS-COCO-200"]

    rows = [
        ("Full-Res BPG + 5G NR LDPC", "Full-Res BPG + 5G LDPC"),
        ("Adaptive-Scale BPG + 5G NR LDPC", "Adaptive-Scale BPG + 5G LDPC"),
        ("ADJSCC", "\\textit{ADJSCC (Analog, 15.0M)}~\\cite{xu2021adjscc}"),
        ("Official Analog SwinJSCC", "\\textit{Official SwinJSCC (Analog)}~\\cite{yang2024swinjscc}"),
        ("SwinJSCC_16QAM_Perc", "SwinJSCC-16Q-Perc (4b, 33.15M)"),
        ("Swin_DeepJSCC_Q_16QAM", "DeepJSCC-Q 16Q (4b, 33.15M)~\\cite{tung2022deepjsccq}"),
        ("Ours_NoBLR_33M_16QAM", "\\textbf{Ours w/o BLR (16Q, 33.15M)}"),
        ("SwinJSCC_64QAM_Perc", "SwinJSCC-64Q-Perc (6b, 33.15M)"),
        ("Swin_DeepJSCC_Q_64QAM", "DeepJSCC-Q 64Q (6b, 33.15M)~\\cite{tung2022deepjsccq}"),
        ("Ours_NoBLR_33M_64QAM", "\\textbf{Ours w/o BLR (64Q, 33.15M)}"),
        ("Swin_DeepJSCC_Q_16QAM_BLR", "DeepJSCC-Q + BLR 16Q (4b, 36.65M)"),
        ("Swin_VQ_16QAM_BLR", "Swin-VQ-16Q + BLR (4b, 36.65M)"),
        ("Swin_DeepJSCC_Q_64QAM_BLR", "DeepJSCC-Q + BLR 64Q (6b, 36.65M)"),
        ("Ours_BLR_36M_QPSK", "Ours: Swin-NQ + BLR (QPSK, 2b)"),
        ("Ours_BLR_36M_16QAM", "\\textbf{Ours: Swin-NQ + BLR (16Q, 4b)}"),
        ("Ours_BLR_36M_64QAM", "\\textbf{Ours: Swin-NQ + BLR (64Q, 6b)}"),
        ("Ours_BLR_36M_256QAM", "\\textbf{Ours: Swin-NQ + BLR (256Q, 8b)}"),
    ]
    out = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{Tier-Matched AWGN Benchmark ($\mathrm{CBR}=1/48$, $k=32$, Per-Frame Matched $P_{\mathrm{frame}}/N_0$, $6{,}600$-Step Common Perceptual Objective): \texttt{Kodak24} PSNR (dB$\uparrow$) / LPIPS ($\downarrow$), Disjoint \texttt{Clean300} Top-1 (\%$\uparrow$), and \texttt{MS-COCO-200} DISTS ($\downarrow$) / CLIP-T ($\uparrow$)}",
        r"\label{tab:awgn_main}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.4pt}",
        r"\renewcommand{\arraystretch}{0.96}",
        r"\fitwidth{\textwidth}{%",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Method (Order, Parameter Tier) & \texttt{Kodak} $-2$~dB & \texttt{Kodak} $4$~dB & \texttt{Kodak} $10$~dB & \texttt{Kodak} $18$~dB & \texttt{Clean300} Top-1 (\%) & \texttt{COCO} $-2 / 10$~dB \\",
        r" & PSNR / LPIPS & PSNR / LPIPS & PSNR / LPIPS & PSNR / LPIPS & $-2 / 4 / 10 / 18$~dB & DISTS / CLIP-T \\",
        r"\midrule",
    ]
    for mk, mlbl in rows:
        if mk in ("SwinJSCC_16QAM_Perc", "SwinJSCC_64QAM_Perc", "Swin_DeepJSCC_Q_16QAM_BLR"):
            out.append(r"\midrule")
        kcells = []
        for sk in ("-2", "4", "10", "18"):
            dk = kd[sk]["rows"][mk]
            kcells.append(f"{dk['psnr']:.2f} / {_lp(dk['lpips'])}")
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


def write_tab3_iso_ci_and_bpg(rev: dict[str, Any], r2: dict[str, Any]) -> None:
    kd = r2["exp1_awgn_blr"]["Kodak24"]
    im = r2["exp1_awgn_blr"]["ImageNet-Clean300"]
    nom_k = r2["nominal_unit_n0_blr"]["Kodak24"]
    nom_i = r2["nominal_unit_n0_blr"]["ImageNet-Clean300"]
    kd_r1 = rev["exp1_awgn_main"]["Kodak24"]
    im_r1 = rev["exp1_awgn_main"]["ImageNet-Clean300"]
    co_r1 = rev["exp1_awgn_main"]["MS-COCO-200"]
    snrs = ("-2", "1", "4", "7", "10", "13", "18")

    p36_vq = "Ours_BLR_36M_16QAM minus Swin_VQ_16QAM_BLR"
    p36_dq16 = "Ours_BLR_36M_16QAM minus Swin_DeepJSCC_Q_16QAM_BLR"
    p36_dq64 = "Ours_BLR_36M_64QAM minus Swin_DeepJSCC_Q_64QAM_BLR"
    p33_dq16 = "Ours_NoBLR_33M_16QAM minus Swin_DeepJSCC_Q_16QAM"
    p33_dq64 = "Ours_NoBLR_33M_64QAM minus Swin_DeepJSCC_Q_64QAM"
    p_cross = "Ours_NoBLR_33M_16QAM minus Swin_VQ_16QAM_BLR"

    ci_rows = [
        ("{[36.65M]} Kod. $\\Delta$PSNR 16Q$-$VQ", kd, p36_vq, "psnr", 2, 1.0),
        ("{[36.65M]} Kod. $10^2\\Delta$LP 16Q$-$VQ", kd, p36_vq, "lpips", 2, 100.0),
        ("{[36.65M]} Kod. $10^2\\Delta$DI 16Q$-$VQ", kd, p36_vq, "dists", 2, 100.0),
        ("{[36.65M]} Cln. $\\Delta$PSNR 16Q$-$VQ", im, p36_vq, "psnr", 2, 1.0),
        ("{[36.65M]} Kod. $\\Delta$PSNR 16Q$-$JSCCQ", kd, p36_dq16, "psnr", 2, 1.0),
        ("{[36.65M]} Cln. $\\Delta$PSNR 16Q$-$JSCCQ", im, p36_dq16, "psnr", 2, 1.0),
        ("{[36.65M]} Kod. $\\Delta$PSNR 64Q$-$JSCCQ", kd, p36_dq64, "psnr", 2, 1.0),
        ("{[33.15M]} Kod. $\\Delta$PSNR 16Q$-$JSCCQ", kd, p33_dq16, "psnr", 2, 1.0),
        ("{[33.15M]} Kod. $\\Delta$PSNR 64Q$-$JSCCQ", kd, p33_dq64, "psnr", 2, 1.0),
        ("{[33.15/36.65M]} Kod. NoBLR$-$VQ", kd, p_cross, "psnr", 2, 1.0),
    ]

    out = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{(a) Tier-Matched All-Seven-SNR Paired Bootstrap 95\% CIs ($5{,}000$ Resamples; $\Delta\text{PSNR}>0$ and $10^2\Delta\text{LP}, 10^2\Delta\text{DI}<0$ Favor Ours), (b) Unadjusted Nominal-$N_0$ Check, and (c) Separated \texttt{BPG + 5G LDPC} Outage Audit}",
        r"\label{tab:iso_ci_and_bpg}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\renewcommand{\arraystretch}{0.96}",
        r"\fitwidth{\textwidth}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\textbf{(a) Tier-Matched Paired 95\% CI} & $-2$~dB & $1$~dB & $4$~dB & $7$~dB & $10$~dB & $13$~dB & $18$~dB \\",
        r"\midrule",
    ]
    for lbl, src, pair, met, dig, sc in ci_rows:
        if lbl in ("{[36.65M]} Kod. $\\Delta$PSNR 16Q$-$JSCCQ", "{[33.15M]} Kod. $\\Delta$PSNR 16Q$-$JSCCQ"):
            out.append(r"\midrule")
        cells = [_ci_compact(src[s]["paired_ci95"][pair][met], dig, sc) for s in snrs]
        out.append(f"{lbl} & " + " & ".join(cells) + r" \\")

    nom_k_s = ", ".join(f"${s}$~dB {_ci_compact(nom_k[s]['paired_ci95'][p36_vq]['psnr'], 2)}" for s in ("-2", "4", "10", "18"))
    nom_i_s = ", ".join(f"${s}$~dB {_ci_compact(nom_i[s]['paired_ci95'][p36_vq]['psnr'], 2)}" for s in ("-2", "4", "10", "18"))
    out.extend([
        r"\midrule",
        f"\\multicolumn{{8}}{{p{{0.96\\textwidth}}}}{{\\textbf{{(b) Nominal-$N_0$ ($N_0=10^{{-\\mathrm{{SNR}}/10}}$, [36.65M] 16Q$-$VQ+BLR $\\Delta$PSNR):}} \\texttt{{Kodak24}}: {nom_k_s}; \\texttt{{Clean300}}: {nom_i_s}.}} \\\\",
        r"\midrule",
    ])

    max_crc_fail = 0.0

    def _bpg_part(ds_d: dict[str, Any], ds_lbl: str, s_list: tuple[str, ...]) -> str:
        nonlocal max_crc_fail
        parts = []
        for s in s_list:
            rf = ds_d[s]["rows"]["Full-Res BPG + 5G NR LDPC"]["nr"]
            ra = ds_d[s]["rows"]["Adaptive-Scale BPG + 5G NR LDPC"]["nr"]
            max_crc_fail = max(max_crc_fail, float(rf["ldpc_crc_fail_pct"]), float(ra["ldpc_crc_fail_pct"]))
            sc_d = ra["scale_counts"]
            s1, sh, sq = sc_d.get("1.0", 0), sc_d.get("0.5", 0), sc_d.get("0.25", 0)
            parts.append(
                f"${s}$~dB Full {rf['outage_pct']:.1f}\\% / Adapt {ra['outage_pct']:.1f}\\% ({s1}/{sh}/{sq})"
            )
        return f"\\textbf{{{ds_lbl}:}} " + ", ".join(parts)

    bpg_summary = "; ".join([
        _bpg_part(kd_r1, "Kodak24", ("-2", "1", "4")),
        _bpg_part(im_r1, "Clean300", ("-2", "1", "4")),
        _bpg_part(co_r1, "COCO-200", ("-2", "4", "10")),
    ])
    assert max_crc_fail == 0.0
    out.append(
        f"\\multicolumn{{8}}{{p{{0.96\\textwidth}}}}{{\\textbf{{(c) BPG+LDPC Outage (\\%, CRC fail {max_crc_fail:.1f}\\%) \\& Adaptive Scale Counts ($1\\!\\times$/$\\frac{{1}}{{2}}\\!\\times$/$\\frac{{1}}{{4}}\\!\\times$):}} {bpg_summary}.}} \\\\"
    )
    out.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
    ])
    (TAB_DIR / "tab3_iso_ci_and_bpg.tex").write_text("\n".join(out) + "\n", encoding="utf-8")


def write_tab4_isobit_and_multicbr(r2: dict[str, Any]) -> None:
    ib_es = r2["exp2_iso_bit_es_and_eb"]["matched_es_n0"]
    ib_eb = r2["exp2_iso_bit_es_and_eb"]["matched_eb_n0"]
    mc_k = r2["exp3_multi_cbr_blr"]["Kodak24"]
    mc_i = r2["exp3_multi_cbr_blr"]["ImageNet-Clean300"]
    snrs_es = ("-2", "1", "4", "7", "10", "13", "18")
    snrs_eb = ("-5", "-2", "1", "4", "7", "10", "12")

    out = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{Single-Checkpoint Fixed-Payload (\texttt{Iso-Bit}: $2 b N_{\mathrm{sym}}(k) = \text{const}$ at $256^2$, Annotated Bandwidth Cost vs. $k=32$) Under (a) Matched Avg. Symbol SNR ($E_s/N_0$) and (b) Frame-Energy-Matched $E_b/N_0$ (\texttt{Kodak24}/\texttt{Clean300} PSNR in dB), Plus (c) Four-Rate Multi-CBR at $10$~dB AWGN}",
        r"\label{tab:isobit_multicbr}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.1pt}",
        r"\renewcommand{\arraystretch}{0.95}",
        r"\fitwidth{\textwidth}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\textbf{(a) Iso-Bit @ Matched Avg. $E_s/N_0$} & $-2$~dB & $1$~dB & $4$~dB & $7$~dB & $10$~dB & $13$~dB & $18$~dB \\",
        r"\midrule",
    ]
    iso_rows = [
        ("16384", "QPSK_k64", "$0.250$~bpp: QPSK ($k{=}64$, $2\\!\\times$ sym)"),
        ("16384", "16QAM_k32", "$0.250$~bpp: 16-QAM ($k{=}32$, $1\\!\\times$ sym)"),
        ("16384", "256QAM_k16", "$0.250$~bpp: 256-QAM ($k{=}16$, $0.5\\!\\times$ sym)"),
        ("24576", "QPSK_k96", "$0.375$~bpp: QPSK ($k{=}96$, $3\\!\\times$ sym)"),
        ("24576", "64QAM_k32", "$0.375$~bpp: 64-QAM ($k{=}32$, $1\\!\\times$ sym)"),
        ("32768", "16QAM_k64", "$0.500$~bpp: 16-QAM ($k{=}64$, $2\\!\\times$ sym)"),
        ("32768", "256QAM_k32", "$0.500$~bpp: 256-QAM ($k{=}32$, $1\\!\\times$ sym)"),
    ]
    for bkey, rkey, lbl in iso_rows:
        if (bkey, rkey) in (("24576", "QPSK_k96"), ("32768", "16QAM_k64")):
            out.append(r"\midrule")
        cells = [
            f"{ib_es[bkey]['Kodak24'][s]['rows'][rkey]['psnr']:.2f}/{ib_es[bkey]['ImageNet-Clean300'][s]['rows'][rkey]['psnr']:.2f}"
            for s in snrs_es
        ]
        out.append(f"{lbl} & " + " & ".join(cells) + r" \\")

    out.extend([
        r"\midrule",
        r"\textbf{(b) Iso-Bit @ Matched $E_b/N_0$ (Frame Energy)} & $-5$~dB & $-2$~dB & $1$~dB & $4$~dB & $7$~dB & $10$~dB & $12$~dB \\",
        r"\midrule",
    ])
    for bkey, rkey, lbl in iso_rows:
        if (bkey, rkey) in (("24576", "QPSK_k96"), ("32768", "16QAM_k64")):
            out.append(r"\midrule")
        cells = [
            f"{ib_eb[bkey]['Kodak24'][s]['rows'][rkey]['psnr']:.2f}/{ib_eb[bkey]['ImageNet-Clean300'][s]['rows'][rkey]['psnr']:.2f}"
            for s in snrs_eb
        ]
        out.append(f"{lbl} & " + " & ".join(cells) + r" \\")

    out.extend([
        r"\midrule",
        r"\textbf{(c) Multi-CBR @ 10 dB (Kod. PSNR/LP, Cln. PSNR)} & \multicolumn{2}{c}{$\mathrm{CBR}=1/96$ ($k=16$)} & $\mathrm{CBR}=1/48$ ($k=32$) & \multicolumn{2}{c}{$\mathrm{CBR}=1/24$ ($k=64$)} & \multicolumn{2}{c}{$\mathrm{CBR}=1/16$ ($k=96$)} \\",
        r"\midrule",
    ])
    for mk, mlbl in [
        ("Adaptive-Scale BPG + 5G NR LDPC", "Adapt. BPG + 5G LDPC"),
        ("Swin_DeepJSCC_Q_16QAM", "DeepJSCC-Q 16Q (33.15M)"),
        ("Ours_NoBLR_33M_16QAM", "\\textbf{Ours w/o BLR (16Q, 33.15M)}"),
        ("Swin_DeepJSCC_Q_16QAM_BLR", "DeepJSCC-Q + BLR 16Q (36.65M)"),
        ("Swin_VQ_16QAM_BLR", "Swin-VQ-16Q + BLR (36.65M)"),
        ("Ours_BLR_36M_16QAM", "\\textbf{Ours + BLR (16Q, 36.65M)}"),
        ("Ours_BLR_36M_256QAM", "\\textbf{Ours + BLR (256Q, 36.65M)}"),
    ]:
        c16, c32, c64, c96 = (mc_k[k]["10"]["rows"][mk] for k in ("16", "32", "64", "96"))
        i16, i32, i64, i96 = (mc_i[k]["10"]["rows"][mk] for k in ("16", "32", "64", "96"))

        def _fmt(ck: dict[str, Any], ci: dict[str, Any]) -> str:
            return f"{ck['psnr']:.2f}/{_lp(ck['lpips'])} ({ci['psnr']:.2f})"

        out.append(
            f"{mlbl} & \\multicolumn{{2}}{{c}}{{{_fmt(c16, i16)}}} & {_fmt(c32, i32)} & "
            f"\\multicolumn{{2}}{{c}}{{{_fmt(c64, i64)}}} & \\multicolumn{{2}}{{c}}{{{_fmt(c96, i96)}}} \\\\"
        )
    out.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
    ])
    (TAB_DIR / "tab4_isobit_and_multicbr.tex").write_text("\n".join(out) + "\n", encoding="utf-8")


def write_tab5_uclr_ablations(rev: dict[str, Any], sup: dict[str, Any], r2: dict[str, Any]) -> None:
    ab_k = rev["exp4_ablations"]["Kodak24"]
    fa_k = sup["fading_tdlc_uclr_ablations"]["Kodak24"]
    fa_i = sup["fading_tdlc_uclr_ablations"]["ImageNet-Clean300"]
    lat2 = r2["latency_r2"]
    lat1 = rev["latency"]
    rk = rev["rank_correlation"]

    models = [
        ("Ours_IsoDecoder_36M_NoSigma", "\\textbf{Default BLR ($N{=}1$, $36.65$M)}"),
        ("Ours_UCLR_N1", "+ Uncert. ($\\boldsymbol{\\Sigma}_{\\mathrm{map}}$, $36.65$M)"),
        ("Ours_UCLR_N2", "2-Step + Unc. ($N{=}2$, $36.65$M)"),
        ("Ours_NoUCLR_33M", "w/o BLR ($33.15$M)"),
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
        r"\caption{Independently Retrained ($6{,}600$-Step) Receiver and \texttt{BLR} Ablations (PSNR in dB$\uparrow$ / LPIPS$\downarrow$), Diagnostic $4{,}800$-Subband Posterior-Variance Rank Correlation, and Median A800 Latency ($256^2$, $B=1$)}",
        r"\label{tab:uclr_ablations}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.6pt}",
        r"\renewcommand{\arraystretch}{0.95}",
        r"\fitwidth{\textwidth}{%",
        r"\begin{tabular}{lccccc}",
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
        f"\\multicolumn{{6}}{{p{{0.95\\textwidth}}}}{{\\textbf{{Pre-BLR Posterior-Spread Rank Corr. (+Unc. diag., $4{{,}}800$ subbands, $8$~dB 4-Tap):}} "
        f"Quant. cube $r={rc_q['pearson']:.4f}, \\rho={rc_q['spearman']:.4f}$ (slope ${rc_q['slope']:.2f}$); "
        f"32-ch Swin $r={rc_s['pearson']:.4f}, \\rho={rc_s['spearman']:.4f}$. "
        f"\\textbf{{Latency ($256^2$):}} BLR mod. ${lat2['BLR_N1_module']['median_ms']:.2f}$~ms; "
        f"JSCC-Q ${lat2['Swin_DeepJSCC_Q_16QAM']['median_ms']:.2f}$~ms; "
        f"w/o BLR ${lat2['Ours_NoUCLR_33M']['median_ms']:.2f}$~ms; "
        f"VQ+BLR ${lat2['Swin_VQ_16QAM_BLR']['median_ms']:.2f}$~ms; "
        f"\\textbf{{Ours+BLR ${lat2['Ours_IsoDecoder_36M_NoSigma']['median_ms']:.2f}$~ms}}; "
        f"$N\\!=\\!2$+Unc. ${lat1['Ours_UCLR_N2']['median_ms']:.2f}$~ms; "
        f"+RM ${lat2['ISO_Ep_RM14']['median_ms']:.2f}$~ms; "
        f"+Polar ${lat2['ISO_Ep_CAPolar160']['median_ms']:.2f}$~ms.}} \\\\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
    ])
    (TAB_DIR / "tab5_uclr_ablations.tex").write_text("\n".join(out) + "\n", encoding="utf-8")


def write_tab6_multipath_main(r2: dict[str, Any]) -> None:
    mp_k = r2["multipath_stage1_unified"]["Kodak24"]
    mp_i = r2["multipath_stage1_unified"]["ImageNet-Clean300"]
    s2_k = r2["multipath_stage2_symmix_ablation"]["Kodak24"]

    pol_rows = [
        ("Swin_DeepJSCC_Q_16QAM_SymInterleave", "DeepJSCC-Q 16Q (SymInt., 33.15M)", "4.0000"),
        ("Ours_NoUCLR_33M_SymInterleave", "Ours w/o BLR 16Q (SymInt., 33.15M)", "4.0000"),
        ("Ours_NoUCLR_33M_Ep_CAPolar160", "\\textbf{Ours w/o BLR: 45b Polar (33.15M)}", "3.9609"),
        ("Swin_DeepJSCC_Q_16QAM_BLR_SymInterleave", "DeepJSCC-Q+BLR 16Q (SymInt., 36.65M)", "4.0000"),
        ("Swin_VQ_16QAM_BLR_SymInterleave", "VQ-16Q+BLR (SymInt., 36.65M)", "4.0000"),
        ("A_BlockUnif_16Q", "$A_{\\mathrm{blk}}$: Block-Unif. 16Q (0 hdr)", "4.0000"),
        ("A_SymInterleave_16Q", "$A_{\\mathrm{sym}}$: Sym.-Interl. 16Q (0 hdr)", "4.0000"),
        ("A_ChanHLP_16Q", "$A_{\\mathrm{hlp}}$: Chan.-HLP (0 hdr, TDD)", "4.0000"),
        ("A_ChanHLP_QuantCQI4b_16Q", "$A_{\\mathrm{hlp}\\text{-}\\mathrm{Q}}$: 4b Digital-CQI HLP (0 hdr)", "4.0000"),
        ("Ep_SpatialVar45b_NoisyRM14", "\\textbf{$E'_{\\mathrm{RM}}$: 45b Var-Route ($9\\times$RM, 16Q)}", "3.9609"),
        ("Ep_SpatialVar45b_CAPolar160", "\\textbf{$E'_{\\mathrm{Pol}}$: 45b Var-Route (CA-Polar, 16Q)}", "3.9609"),
        ("Ep_SpatialVar45b_IdealCtrl", "\\textit{$E'_{\\mathrm{ideal}}$: 45b Route (Ideal, 16Q)}", "3.9609"),
        ("B_ChanAMC_NoisyRM14", "\\textit{Mixed-Order Diag.} $B$: Chan. AMC ($8\\times$RM)", "3.9688"),
        ("F_VarPrefix_NoisyRM14", "\\textit{Mixed-Order Diag.} $F$: Var-Prefix ($8\\times$RM)", "3.9688"),
        ("E_SpatialVar80b_Mixed_NoisyRM14", "\\textit{Mixed-Order Diag.} $E$: 80b Route+Top-$K$", "3.9375"),
        ("Ref_SymInterleave_64Q", "\\textit{Higher-Order Ref.: 64-QAM (SymInt.)}", "6.0000"),
        ("Ref_SymInterleave_256Q", "\\textit{Higher-Order Ref.: 256-QAM (SymInt.)}", "8.0000"),
    ]

    cp432 = 100.0 * (1.0 - 0.05 ** (1.0 / 432.0))
    cln8_err = int(mp_i["TDL-C"]["8"]["rows"]["Ep_SpatialVar45b_CAPolar160"]["control"]["errors"])
    cln8_tot = int(mp_i["TDL-C"]["8"]["rows"]["Ep_SpatialVar45b_CAPolar160"]["control"]["frames"])

    out = [
        r"\begin{table*}[!t]",
        r"\centering",
        f"\\caption{{Same-Stage ($6{{,}}600$-Step Single-Checkpoint) Multipath OFDM Benchmark Under a 16-QAM RF Ceiling ($\\le 4$~bit/sym Max Order) Plus Mixed-Order Diagnostics \\& 64/256-QAM References ($\\mathrm{{CBR}}=1/48$, Matched $P_{{\\mathrm{{frame}}}}/N_0$). \\texttt{{Kodak24}}: PSNR/LPIPS [FER \\%; $0/432$ at $8$~dB \\texttt{{TDL-C/A}}, 95\\% One-Sided Bound ${cp432:.2f}\\%$; \\texttt{{Clean300}}: ${cln8_err}/{cln8_tot}$]; \\texttt{{Clean300}}: $8/12$~dB PSNR ($8$~dB Top-1)}}",
        r"\label{tab:multipath_main}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.6pt}",
        r"\renewcommand{\arraystretch}{0.95}",
        r"\fitwidth{\textwidth}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Multipath Policy (Same-Stage Checkpoint) & Billed & \texttt{Kodak} \texttt{TDL-C} & \texttt{Kodak} \texttt{TDL-C} & \texttt{Kodak} \texttt{TDL-C} & \texttt{Clean300} \texttt{TDL-C} & \texttt{Clean300} \texttt{TDL-A} & \texttt{Clean300} \texttt{4-Tap} \\",
        r" & bit/sym & $4$~dB & $8$~dB & $12$~dB & $8/12$~dB (Top-1) & $8/12$~dB (Top-1) & $8/12$~dB (Top-1) \\",
        r"\midrule",
    ]
    for pk, plbl, bps in pol_rows:
        if pk in ("Swin_DeepJSCC_Q_16QAM_BLR_SymInterleave", "A_BlockUnif_16Q", "B_ChanAMC_NoisyRM14", "Ref_SymInterleave_64Q"):
            out.append(r"\midrule")
        c_k = []
        for sk in ("4", "8", "12"):
            rk = mp_k["TDL-C"][sk]["rows"][pk]
            fer_s = f"[{100*rk['control']['fer']:.1f}\\%]" if ("control" in rk and not rk["control"].get("ideal_by_construction")) else ""
            c_k.append(f"{rk['psnr']:.2f}/{_lp(rk['lpips'])}{fer_s}")
        c_i = []
        for prof in ("TDL-C", "TDL-A", "4-Tap"):
            r8 = mp_i[prof]["8"]["rows"][pk]
            r12 = mp_i[prof]["12"]["rows"][pk]
            c_i.append(f"{r8['psnr']:.2f}/{r12['psnr']:.2f}({r8['top1']:.1f}\\%)")
        out.append(f"{plbl} & {bps} & " + " & ".join(c_k) + " & " + " & ".join(c_i) + r" \\")

    pair_sym = "Ep_SpatialVar45b_CAPolar160 minus A_SymInterleave_16Q"
    pair_hlpq = "Ep_SpatialVar45b_CAPolar160 minus A_ChanHLP_QuantCQI4b_16Q"
    ci_k8 = mp_k["TDL-C"]["8"]["paired_ci95"][pair_sym]["psnr"]
    ci_k12 = mp_k["TDL-C"]["12"]["paired_ci95"][pair_sym]["psnr"]
    ci_hlpq8 = mp_k["TDL-C"]["8"]["paired_ci95"][pair_hlpq]["psnr"]
    ci_c8 = mp_i["TDL-C"]["8"]["paired_ci95"][pair_sym]["psnr"]
    ci_a8 = mp_i["TDL-A"]["8"]["paired_ci95"][pair_sym]["psnr"]
    ci_48 = mp_i["4-Tap"]["8"]["paired_ci95"][pair_sym]["psnr"]

    # Balanced Stage-2 SemHead (D') vs 0-param E' check
    s2_8 = s2_k["8"]
    dp_8 = s2_8["rows"]["Dp_LearnedSemHead45b_CAPolar160"]["psnr"]
    ep_8 = s2_8["rows"]["Ep_SpatialVar45b_CAPolar160"]["psnr"]
    ci_ep_dp = s2_8["paired_ci95"]["Ep_SpatialVar45b_CAPolar160 minus Dp_LearnedSemHead45b_CAPolar160"]["psnr"]

    out.extend([
        r"\midrule",
        f"\\multicolumn{{8}}{{p{{0.96\\textwidth}}}}{{\\textbf{{Paired 95\\% CI ($E'_{{\\mathrm{{Pol}}}} - A_{{\\mathrm{{sym}}}}$):}} "
        f"\\texttt{{Kodak24}} \\texttt{{TDL-C}} $8$~dB {_ci_compact(ci_k8, 2)} (vs. $A_{{\\mathrm{{hlp}}\\text{{-}}\\mathrm{{Q}}}}$: {_ci_compact(ci_hlpq8, 2)}), $12$~dB {_ci_compact(ci_k12, 2)}; "
        f"\\texttt{{Clean300}} $8$~dB: \\texttt{{TDL-C}} {_ci_compact(ci_c8, 2)}, \\texttt{{TDL-A}} {_ci_compact(ci_a8, 2)}, \\texttt{{4-Tap}} {_ci_compact(ci_48, 2)}. "
        f"\\textbf{{Balanced-Mix Stage-2 SemHead Ablation (\\texttt{{Kodak24}} $8$~dB \\texttt{{TDL-C}}, Polar):}} "
        f"$0$-param $E'_{{\\mathrm{{Pol}}}}={ep_8:.2f}$~dB vs. $186$k-param $D'_{{\\mathrm{{Pol}}}}={dp_8:.2f}$~dB ($E'_{{\\mathrm{{Pol}}}}-D'_{{\\mathrm{{Pol}}}}$ {_ci_compact(ci_ep_dp, 2)}).}} \\\\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
    ])
    (TAB_DIR / "tab6_multipath_main.tex").write_text("\n".join(out) + "\n", encoding="utf-8")


def write_tab7_imperfect_csi(r2: dict[str, Any]) -> None:
    ic_k = r2["imperfect_csi_three_modes"]["Kodak24"]["TDL-C"]
    ic_i = r2["imperfect_csi_three_modes"]["ImageNet-Clean300"]["TDL-C"]
    pair_pol = "Ep_SpatialVar45b_CAPolar160 minus A_SymInterleave_16Q"

    out = [
        r"\begin{table}[!t]",
        r"\centering",
        r"\caption{Orthogonal MMSE Imperfect-CSI Sweep on $8$~dB 3GPP \texttt{TDL-C} (\texttt{Kodak24} PSNR in dB [Polar FER \%]) Across Reciprocal TDD and $4$-Bit Digital-CQI FDD}",
        r"\label{tab:imperfect_csi}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\renewcommand{\arraystretch}{0.95}",
        r"\fitwidth{\columnwidth}{%",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Duplex / CSIR $\eta$ & $A_{\mathrm{sym}}$ & $A_{\mathrm{hlp}} / A_{\mathrm{hlp}\text{-}\mathrm{Q}}$ & $B_{\mathrm{AMC}}$ & $E'_{\mathrm{RM}}$ & \textbf{$E'_{\mathrm{Pol}}$} \\",
        r"\midrule",
    ]
    for mode_key, mode_lbl, hlp_col in [
        ("TDD", "TDD", "A_ChanHLP_16Q"),
        ("FDD_QuantCQI4b", "FDD-4b", "A_ChanHLP_QuantCQI4b_16Q"),
    ]:
        if mode_key == "FDD_QuantCQI4b":
            out.append(r"\midrule")
        for nmse, nlbl in [
            ("Perfect", f"{mode_lbl} $\\eta\\!=\\!0$"),
            ("-25", f"{mode_lbl} $-25$~dB"),
            ("-20", f"{mode_lbl} $-20$~dB"),
            ("-15", f"{mode_lbl} $-15$~dB"),
            ("-10", f"{mode_lbl} $-10$~dB"),
        ]:
            rows = ic_k[mode_key][nmse]["rows"]
            pol_r = rows["Ep_SpatialVar45b_CAPolar160"]
            p_sym = rows["A_SymInterleave_16Q"]["psnr"]
            p_hlp = rows[hlp_col]["psnr"]
            p_amc = rows["B_ChanAMC_NoisyRM14"]["psnr"]
            p_rm = rows["Ep_SpatialVar45b_NoisyRM14"]["psnr"]
            p_pol = pol_r["psnr"]
            best_2d = max(round(p_sym, 2), round(p_hlp, 2), round(p_amc, 2), round(p_rm, 2), round(p_pol, 2))
            s_sym = f"\\textbf{{{p_sym:.2f}}}" if round(p_sym, 2) == best_2d else f"{p_sym:.2f}"
            s_hlp = f"\\textbf{{{p_hlp:.2f}}}" if round(p_hlp, 2) == best_2d else f"{p_hlp:.2f}"
            s_pol = f"\\textbf{{{p_pol:.2f}}}" if round(p_pol, 2) == best_2d else f"{p_pol:.2f}"
            out.append(
                f"{nlbl} & {s_sym} & {s_hlp} & {p_amc:.2f} & {p_rm:.2f} & "
                f"{s_pol} [{100*pol_r['control']['fer']:.1f}\\%] \\\\"
            )

    cln_tdd = ", ".join(
        f"{lb}:{ic_i['TDD'][nk]['paired_ci95'][pair_pol]['psnr']['mean']:+.2f}"
        for nk, lb in [("Perfect", "$\\eta\\!=\\!0$"), ("-20", "$-20$"), ("-15", "$-15$"), ("-10", "$-10$")]
    )
    cln_fddq = ", ".join(
        f"{lb}:{ic_i['FDD_QuantCQI4b'][nk]['paired_ci95'][pair_pol]['psnr']['mean']:+.2f}"
        for nk, lb in [("Perfect", "$\\eta\\!=\\!0$"), ("-20", "$-20$"), ("-15", "$-15$"), ("-10", "$-10$")]
    )
    an_p = ic_k["FDD_AnalogMismatch"]["Perfect"]["rows"]["A_ChanHLP_16Q"]["psnr"]
    an_e = ic_k["FDD_AnalogMismatch"]["Perfect"]["rows"]["Ep_SpatialVar45b_CAPolar160"]["psnr"]
    out.extend([
        r"\midrule",
        f"\\multicolumn{{6}}{{p{{0.94\\columnwidth}}}}{{\\textbf{{Clean300 ($E'_{{\\mathrm{{Pol}}}} - A_{{\\mathrm{{sym}}}}$):}} "
        f"TDD {cln_tdd}; FDD-4b {cln_fddq}~dB. "
        f"\\textbf{{Unsync. Analog Perturbation ($-15$~dB, $\\eta\\!=\\!0$):}} $A_{{\\mathrm{{hlp}}}}$ drops to ${an_p:.2f}$~dB vs. $E'_{{\\mathrm{{Pol}}}}={an_e:.2f}$~dB.}} \\\\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ])
    (TAB_DIR / "tab7_imperfect_csi.tex").write_text("\n".join(out) + "\n", encoding="utf-8")


def main() -> None:
    assert REV_JSON.exists() and SUP_JSON.exists() and R2_JSON.exists()
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    rev = json.loads(REV_JSON.read_text(encoding="utf-8"))
    sup = json.loads(SUP_JSON.read_text(encoding="utf-8"))
    r2 = json.loads(R2_JSON.read_text(encoding="utf-8"))
    write_tab1_power_audit(rev, r2)
    write_tab2_awgn_main(r2)
    write_tab3_iso_ci_and_bpg(rev, r2)
    write_tab4_isobit_and_multicbr(r2)
    write_tab5_uclr_ablations(rev, sup, r2)
    write_tab6_multipath_main(r2)
    write_tab7_imperfect_csi(r2)
    print(f"[derive_latex_tables R2] Generated 7 verified, slimmed LaTeX tables in {TAB_DIR}", flush=True)


if __name__ == "__main__":
    main()
