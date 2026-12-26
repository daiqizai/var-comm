#!/usr/bin/env python3
"""Regenerate seven tables and manuscript macros from the archived measurements."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results"
TAB_DIR = ROOT / "paper" / "tables"


ONCE = "OneShot_Adaptive_SoftDDCM"
DETAIL = "Stage3_Triggered_RV2_SoftDDCM"
COARSE = "Proposed_Stage1_Gated_RV2_SoftDDCM"
BPG_IR = "BPG_5GNR_RV2_HARQ"
GAMMA = "gamma0.75_"


def mean(metrics: dict, key: str) -> float:
    return metrics[key]["mean"]


def quality(metrics: dict, prefix: str = GAMMA) -> str:
    return f"{mean(metrics, prefix + 'psnr'):.2f} / {mean(metrics, prefix + 'lpips'):.3f}"


def paired_delta(row: dict, reference: str, metric: str = "psnr") -> str:
    # Difference of paired observations, never a subtraction of rounded table cells.
    d = row["proposed_minus"][reference][GAMMA + metric]
    n = 3 if metric == "lpips" else 2
    return rf"{d['mean']:+.{n}f}\,[{d['ci95_low']:+.{n}f},{d['ci95_high']:+.{n}f}]"


def latency(schedule: dict, batch: int, endpoint: str = "rx_gamma075") -> float:
    return schedule["Kodak24"]["latency"][f"batch_{batch}"][endpoint]["mean_ms_per_image"]


def harq_table(data: dict, output: Path) -> dict:
    """Write Table VII and return the measurements repeated in the narrative."""
    d8, d9 = data["exp_d8"], data["exp_d9"]
    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{Stage-Selective IR-HARQ and Few-Step Reception ($\gamma=0.75$). "
        r"P/L Gives PSNR (dB) / LPIPS. SNR in dB, Panel A Rates and Top-1 in \%. "
        r"$\bar N$ Counts Mean Forward REs. Three Seeds for D8 Kodak24, One Elsewhere.}",
        r"\label{tab:harq_fast}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\renewcommand{\arraystretch}{1.06}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lccccccccccc@{}}",
        r"\toprule",
        r"\multicolumn{12}{@{}l}{\textbf{Panel A. D8} \quad RV0 ($6{,}144$ REs) plus at most one RV2 ($1{,}024$ REs). "
        r"Paired PSNR gains include $95\%$ CIs.} \\",
        r" & & One-shot & \multicolumn{3}{c}{Stage 3 RV2} & \multicolumn{4}{c}{\textbf{Stage 1 RV2 (proposed)}} & \multicolumn{2}{c}{Stage 1 PSNR gain (dB)} \\",
        r"\cmidrule(lr){3-3}\cmidrule(lr){4-6}\cmidrule(lr){7-10}\cmidrule(l){11-12}",
        r"Set & SNR & P/L & Trigger & $\bar N$ & P/L & Trigger & $\bar N$ & BLER$_1$ & P/L & vs.\ one-shot & vs.\ Stage 3 \\",
        r"\midrule",
    ]
    bpg_lines = [
        r"\setlength{\tabcolsep}{6.5pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lccccccccccc@{}}",
        r"\midrule",
        r" & & \multicolumn{3}{c}{Ext100 Top-1 (DDCM)} & \multicolumn{7}{c}{BPG + NR RV2 (first failed block)} \\",
        r"\cmidrule(lr){3-5}\cmidrule(l){6-12}",
        r"Set & SNR & One-shot & Stage 3 & Stage 1 & Bits/CB & Trigger & $\bar N$ & No fit & Outage & Gray 0.5 P/L & Source mean P/L \\",
        r"\midrule",
    ]

    def budget(arm: dict) -> list[str]:
        return [f"{100 * mean(arm, 'p_harq'):.1f}", f"{mean(arm, 'expected_re'):,.0f}"]

    for ds, label, snrs in (
        ("Kodak24", "Kodak24", (-4, -2, 0, 2, 4)),
        ("ImageNet-Ext100", "Ext100", (-2, 0, 2)),
    ):
        for snr in snrs:
            row = d8[ds][f"{snr}dB"]
            one, detail, coarse, bpg = (row["arms"][k] for k in (ONCE, DETAIL, COARSE, BPG_IR))
            head = [label if snr == snrs[0] else "", f"${snr}$"]
            if ds == "ImageNet-Ext100" and snr == snrs[0]:
                lines.append(r"\addlinespace[2pt]")
                bpg_lines.append(r"\addlinespace[2pt]")

            cells = [
                *head,
                quality(one),
                *budget(detail),
                quality(detail),
                *budget(coarse),
                f"{100 * mean(coarse, 'stage1_post_bler'):.1f}",
                quality(coarse),
                f"${paired_delta(row, ONCE)}$",
                f"${paired_delta(row, DETAIL)}$",
            ]
            lines.append(" & ".join(cells) + r" \\")
            top1 = [
                f"{100 * mean(m, GAMMA + 'top1_acc'):.1f}" if GAMMA + "top1_acc" in m else "--"
                for m in (one, detail, coarse)
            ]
            cells = [
                *head,
                *top1,
                f"{row['bpg_bits_per_cb']:,}",
                *budget(bpg),
                f"{100 * mean(bpg, 'no_fit_rate'):.1f}",
                f"{100 * mean(bpg, 'outage_rate'):.1f}",
                quality(bpg, ""),
                quality(bpg, "source_mean_fallback_"),
            ]
            bpg_lines.append(" & ".join(cells) + r" \\")
    lines += [
        r"\end{tabular}}\par",
        *bpg_lines,
        r"\end{tabular}}\par",
        r"\setlength{\tabcolsep}{5pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}ccccccccccc@{}}",
        r"\midrule",
        r"\multicolumn{11}{@{}l}{\textbf{Panel B. D9} \quad One shot, $6{,}144$ QPSK REs ($1/128$), one BG2 block per stage. A800 times in ms/image (batch 1 / 4).} \\",
        r"\multicolumn{5}{c}{Schedule} & \multicolumn{3}{c}{Kodak24 P/L} & Ext100 & \multicolumn{2}{c}{Endpoint time} \\",
        r"\cmidrule(lr){1-5}\cmidrule(lr){6-8}\cmidrule(lr){9-9}\cmidrule(l){10-11}",
        r"$S_{\rm tot}/S_{\rm act}$ & $M$ & $K$ & Info bits & Rate & Clean & $0$ dB & $4$ dB & Top-1 at $4$ dB & TX & RX \\",
        r"\midrule",
    ]
    for steps in (28, 16, 12, 8):
        sched = d9[f"Sched_{steps}step"]
        c, kodak = sched["config"], sched["Kodak24"]
        if (c["S_tot"], c["BGN"], c["C"], c["n_re"], c["cbr"]) != (steps, 2, 1, 6144, 1 / 128):
            raise ValueError(f"Inconsistent D9 schedule or channel budget at {steps} steps")
        top = sched["ImageNet-Ext100"]["wireless"]["4dB"]["metrics"]
        cells = [
            f"{steps} / {c['S_act']}",
            str(c["M"]),
            f"{c['K']:,}",
            f"{c['info_bits']:,}",
            f"{c['info_bits'] / (2 * c['n_re']):.4f}",
            quality(kodak["clean_ceiling"], ""),
            *(quality(kodak["wireless"][snr]["metrics"]) for snr in ("0dB", "4dB")),
            f"{100 * mean(top, GAMMA + 'top1_acc'):.1f}",
        ]
        for endpoint in ("tx", "rx_gamma075"):
            cells.append(" / ".join(f"{latency(sched, b, endpoint):.1f}" for b in (1, 4)))
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    (output / "tab7_harq_and_fast_traj.tex").write_text("\n".join(lines) + "\n")

    zero = d8["Kodak24"]["0dB"]
    arms = zero["arms"]
    return {
        "HarqOncePSNR": f"{mean(arms[ONCE], GAMMA + 'psnr'):.2f}",
        "HarqCoarsePSNR": f"{mean(arms[COARSE], GAMMA + 'psnr'):.2f}",
        "HarqPSNRGain": f"{mean(zero['proposed_minus'][ONCE], GAMMA + 'psnr'):.2f}",
        "HarqMeanRE": f"{mean(arms[COARSE], 'expected_re'):,.0f}".replace(",", "{,}"),
        "HarqGain": paired_delta(zero, ONCE),
        "HarqLPIPS": paired_delta(zero, ONCE, "lpips"),
        "HarqVsDetail": paired_delta(zero, DETAIL),
        "HarqOverhead": f"{100 * (mean(arms[COARSE], 'expected_re') / data['initial_re'] - 1):.2f}",
        "HarqRatio": f"{mean(arms[DETAIL], 'p_harq') / mean(arms[COARSE], 'p_harq'):.2f}",
        "HarqBler": f"{100 * mean(arms[COARSE], 'stage1_post_bler'):.1f}",
        "HarqTrigger": f"{100 * mean(arms[COARSE], 'p_harq'):.1f}",
        "RxFull": f"{latency(d9['Sched_28step'], 1):.1f}",
        "RxSixteen": f"{latency(d9['Sched_16step'], 1):.1f}",
        "RxEight": f"{latency(d9['Sched_8step'], 1):.1f}",
        "RxEightBatch": f"{latency(d9['Sched_8step'], 4):.1f}",
        "RxEightFPS": f"{1000 / latency(d9['Sched_8step'], 4):.1f}",
    }


def generate(output: Path = TAB_DIR) -> None:
    output.mkdir(parents=True, exist_ok=True)
    master = json.loads((RES_DIR / "kodak24_main.json").read_text())
    add = json.loads((RES_DIR / "adaptive_7snr.json").read_text())
    d0 = json.loads((RES_DIR / "syndrome_and_coco100.json").read_text())
    d2 = json.loads((RES_DIR / "cross_paradigm_and_tdlc.json").read_text())

    # TABLE I: Full 7-SNR Kodak24 (512x512) Trajectory Protection & Soft Reception Ablation
    snrs_7 = ["-2dB", "0dB", "1dB", "2dB", "4dB", "6dB", "8dB"]
    k7 = add["kodak24_full_7snr_and_1bit_adaptive"]
    p1a = master["exp_p1a_kodak24_main_benchmark"]

    t1_lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{Iso-Channel-Use Ablation on \textsc{Kodak24} ($512\times 512$, $N_{\mathrm{RE}}=6{,}144$ QPSK REs, $\mathrm{CBR}=1/128$, 3 Seeds). We Report Mean PSNR (dB) / LPIPS ($\downarrow$) Across Seven SNRs and Paired Bootstrap 95\% CIs for $\Delta\mathrm{PSNR}$ at Low SNR.}",
        r"\label{tab:kodak_ablation}",
        r"\setlength{\tabcolsep}{4.0pt}",
        r"\renewcommand{\arraystretch}{1.12}",
        r"\footnotesize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\textbf{Scheme ($6{,}144$ QPSK REs)} & \textbf{$-2\,$dB} & \textbf{$0\,$dB} & \textbf{$1\,$dB} & \textbf{$2\,$dB} & \textbf{$4\,$dB} & \textbf{$6\,$dB} & \textbf{$8\,$dB} \\",
        r"\midrule",
    ]

    def fmt_pl(d_obj: dict) -> str:
        return f"{d_obj['psnr']['mean']:.2f} / {d_obj['lpips']['mean']:.3f}"

    # BPG LinkAdapted (available at -2, 0, 2, 4, 6, 8 dB in p1a)
    bpg_cells = []
    for s in snrs_7:
        if s in p1a:
            bpg_cells.append(fmt_pl(p1a[s]["arms"]["BPG_5GNR_LinkAdapted"]))
        else:
            bpg_cells.append("--")
    t1_lines.append("Link-Adapted BPG + 5G NR LDPC & " + " & ".join(bpg_cells) + r" \\")

    rep_cells = [fmt_pl(p1a[s]["arms"]["RepUEP_Soft_HDDCM"]) if s in p1a else "--" for s in snrs_7]
    t1_lines.append("3$\\times$ Repetition-UEP Soft-DDCM & " + " & ".join(rep_cells) + r" \\")

    for label, key in [
        ("Reverse-UEP 5G NR LDPC + Soft", "Reverse_UEP_Soft"),
        ("Uniform 5G NR LDPC + Hard ($\\gamma{=}1$)", "Uniform_Hard"),
        ("Uniform 5G NR LDPC + Calib.\\ Soft ($\\gamma{=}0$)", "Uniform_Soft"),
        ("Fixed Traj-UEP 5G NR LDPC + Soft", "Fixed_TrajUEP_Soft"),
        ("\\textbf{Ours (1-Bit Noisy $\\pm 1.5\\,$dB CSIT + Soft)}", "Adaptive_1Bit_Noisy1p5dB"),
        ("\\textbf{Ours (1-Bit Ideal CSIT + Soft)}", "Adaptive_1Bit_IdealCSIT"),
    ]:
        cells = [fmt_pl(k7[s]["arms"][key]) for s in snrs_7]
        t1_lines.append(f"{label} & " + " & ".join(cells) + r" \\")

    t1_lines.append(r"\midrule")
    # Paired bootstrap 95% CI row for Adaptive Ideal vs Uniform Soft
    ci_cells = []
    for s in snrs_7:
        dd = k7[s]["delta_adaptive_ideal_vs_unif_soft"]["psnr"]
        if abs(dd["mean"]) < 1e-4:
            ci_cells.append("$+0.00$ (Uniform)")
        else:
            ci_cells.append(f"${dd['mean']:+.2f}$ $[{dd['ci95_low']:+.2f},{dd['ci95_high']:+.2f}]$")
    t1_lines.append(r"$\Delta$PSNR vs.\ Uniform Soft [95\% CI] & " + " & ".join(ci_cells) + r" \\")

    # Early-stage BLER comparison row
    bl_cells = []
    for s in snrs_7:
        sb = k7[s]["stage_bler"]
        bl_cells.append(f"{sb['unif_early'] * 100:.0f}\\% $\\to$ {sb['uep_early'] * 100:.0f}\\%")
    t1_lines.append(r"Stage-1 Coarse BLER (Unif.\ $\to$ UEP) & " + " & ".join(bl_cells) + r" \\")
    t1_lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"]
    (output / "tab1_kodak_ablation.tex").write_text("\n".join(t1_lines) + "\n")

    # TABLE II: Post-LDPC Syndrome- & Dispersion-Aware APP Calibration (Exp D2)
    e2 = d0["exp_d2_syndrome_app_calibration"]
    hcal = e2["heldout_bit_calibration_metrics"]
    rec2 = e2["kodak24_downstream_reconstruction"]

    t2_lines = [
        r"\begin{table}[!t]",
        r"\centering",
        r"\caption{Post-LDPC APP-LLR Calibration on Held-Out \textsc{Kodak24} CRC-Failed Codeblocks ($N_{\mathrm{fail}}="
        + f"{e2['heldout_kodak24_failed_blocks_count']}"
        + r"$) and Downstream Reconstruction ($\gamma=0$).}",
        r"\label{tab:syndrome_calib}",
        r"\setlength{\tabcolsep}{3.6pt}",
        r"\renewcommand{\arraystretch}{1.12}",
        r"\footnotesize",
        r"\resizebox{\ifCLASSOPTIONonecolumn 0.72\textwidth\else\columnwidth\fi}{!}{%",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\textbf{Calibration} & \textbf{Bit NLL$\downarrow$} & \textbf{Brier$\downarrow$} & \textbf{ECE$\downarrow$} & \textbf{$-2\,$dB} & \textbf{$0\,$dB} & \textbf{$1\,$dB} \\",
        r"\midrule",
    ]
    for m_label, m_key in [
        ("$M_0$: Uncalib.\\ ($\\tau{=}1$)", "M0_Uncalibrated"),
        ("$M_1$: Scalar $\\tau_0^\\star$", "M1_Scalar"),
        ("$M_2$: Syndrome $\\tau(\\eta)$", "M2_Syndrome"),
        ("\\textbf{$M_3$: Synd.+Disp.\\ $\\tau(\\eta,\\bar{\\ell})$}", "M3_Syndrome_Dispersion"),
    ]:
        st = hcal[m_key]
        p_m2 = rec2["-2dB"]["models"][m_key]["psnr"]["mean"]
        p_0 = rec2["0dB"]["models"][m_key]["psnr"]["mean"]
        p_1 = rec2["1dB"]["models"][m_key]["psnr"]["mean"]
        t2_lines.append(
            f"{m_label} & {st['nll']:.4f} & {st['brier']:.4f} & {st['ece']:.4f} & {p_m2:.2f} & {p_0:.2f} & {p_1:.2f} \\\\"
        )
    t2_lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"]
    (output / "tab2_syndrome_calib.tex").write_text("\n".join(t2_lines) + "\n")

    # TABLE III: Cross-Paradigm Neural & Digital JSCC Head-to-Head (Exp D5)
    e5k = d2["exp_d5_cross_paradigm_kodak24"]
    e5e = d2["exp_d5_cross_paradigm_ext100"]

    t3_lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{Cross-Paradigm Comparison at Strictly Matched Wireless Bandwidth ($6{,}144$ Complex Symbols, $\mathrm{CBR}=1/128$) on \textsc{Kodak24} ($512\times 512$) and \textsc{ImageNet-Ext100} (Top-1 Accuracy). Continuous-Amplitude Analog Reference at $2.67\times$ Higher Bandwidth ($\mathrm{CBR}=1/48$) Is Separated at the Bottom.}",
        r"\label{tab:cross_paradigm}",
        r"\setlength{\tabcolsep}{3.6pt}",
        r"\renewcommand{\arraystretch}{1.13}",
        r"\footnotesize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llcccccccc}",
        r"\toprule",
        r"\multirow{2}{*}{\textbf{Paradigm / Method}} & \multirow{2}{*}{\textbf{PHY Interface}} & \multicolumn{3}{c}{\textbf{\textsc{Kodak24} @ $0\,$dB}} & \multicolumn{3}{c}{\textbf{\textsc{Kodak24} @ $4\,$dB}} & \multicolumn{2}{c}{\textbf{\textsc{Ext100} Top-1$\uparrow$}} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-10}",
        r" & & \textbf{PSNR$\uparrow$} & \textbf{LPIPS$\downarrow$} & \textbf{DINO$\uparrow$} & \textbf{PSNR$\uparrow$} & \textbf{LPIPS$\downarrow$} & \textbf{DINO$\uparrow$} & \textbf{$0\,$dB} & \textbf{$4\,$dB} \\",
        r"\midrule",
    ]

    ext_bpg_0 = (
        master["exp_p1c_ext100_imagenet_generalization"]["snrs"]["0dB"]["arms"][
            "BPG_5GNR_LinkAdapted"
        ]["top1_acc"]["mean"]
        * 100.0
    )
    ext_bpg_4 = (
        master["exp_p1c_ext100_imagenet_generalization"]["snrs"]["4dB"]["arms"][
            "BPG_5GNR_LinkAdapted"
        ]["top1_acc"]["mean"]
        * 100.0
    )

    rows_d5 = [
        (
            "BPG 0.9.8 + 5G NR LDPC",
            "Digital QPSK ($1/128$)",
            "BPG_5GNR_LDPC_6144RE",
            None,
            (ext_bpg_0, ext_bpg_4),
        ),
        (
            "Quantized SD-VAE + 5G NR LDPC",
            "Digital QPSK ($1/128$)",
            "Quantized_SDVAE_5GNR_LDPC_6144RE",
            "Quantized_SDVAE_5GNR_LDPC",
            None,
        ),
        (
            "Analog SD-VAE DCT-LMMSE",
            "Analog Cont.\\ ($1/128$)",
            "Analog_SDVAE_DCTLMMSE_6144Sym",
            "Analog_SDVAE_DCTLMMSE",
            None,
        ),
        (
            "Official SwinJSCC w/ SA\\&RA (Iso-$k{=}12$)",
            "Analog Cont.\\ ($1/128$)",
            "Analog_SwinJSCC_Iso6144Sym_CBR1_128",
            "Analog_SwinJSCC_Iso6144Sym",
            None,
        ),
        (
            "\\textbf{Ours (NR-LDPC + $M_3$ Soft, $\\gamma{=}0$)}",
            "Digital QPSK ($1/128$)",
            "Ours_NR_Adaptive_M3_Soft_Gamma0",
            None,
            None,
        ),
        (
            "\\textbf{Ours (NR-LDPC + $M_3$ Sweet-Spot, $\\gamma{=}0.75$)}",
            "Digital QPSK ($1/128$)",
            "Ours_NR_Adaptive_M3_SweetSpot_Gamma075",
            "Ours_NR_Adaptive_M3_Gamma075",
            None,
        ),
        (
            "\\textbf{Ours (NR-LDPC + $M_3$ Percep., $\\gamma{=}1$)}",
            "Digital QPSK ($1/128$)",
            "Ours_NR_Adaptive_M3_Percep_Gamma1",
            "Ours_NR_Adaptive_M3_Gamma1",
            None,
        ),
    ]
    for r_lbl, phy_lbl, k_key, e_key, fb_top1 in rows_d5:
        k0 = e5k["0dB"]["arms"][k_key]
        k4 = e5k["4dB"]["arms"][k_key]
        if fb_top1 is not None:
            t0_s, t4_s = f"{fb_top1[0]:.1f}\\%", f"{fb_top1[1]:.1f}\\%"
        elif e_key is not None:
            t0_s = f"{e5e['0dB'][e_key]['top1_acc']['mean'] * 100.0:.1f}\\%"
            t4_s = f"{e5e['4dB'][e_key]['top1_acc']['mean'] * 100.0:.1f}\\%"
        else:
            t0_s, t4_s = "--", "--"
        t3_lines.append(
            f"{r_lbl} & {phy_lbl} & {k0['psnr']['mean']:.2f} & {k0['lpips']['mean']:.3f} & {k0['dino_cls']['mean']:.3f} & "
            f"{k4['psnr']['mean']:.2f} & {k4['lpips']['mean']:.3f} & {k4['dino_cls']['mean']:.3f} & {t0_s} & {t4_s} \\\\"
        )
    t3_lines.append(r"\midrule")
    kr0 = e5k["0dB"]["arms"]["Ref_Analog_SwinJSCC_Native16384Sym_CBR1_48"]
    kr4 = e5k["4dB"]["arms"]["Ref_Analog_SwinJSCC_Native16384Sym_CBR1_48"]
    t3_lines.append(
        r"\textit{Unmatched-Rate Ref.: SwinJSCC ($k{=}32$, $2.67\times$ BW)} & \textit{Analog ($1/48$)} & "
        f"\\textit{{{kr0['psnr']['mean']:.2f}}} & \\textit{{{kr0['lpips']['mean']:.3f}}} & \\textit{{{kr0['dino_cls']['mean']:.3f}}} & "
        f"\\textit{{{kr4['psnr']['mean']:.2f}}} & \\textit{{{kr4['lpips']['mean']:.3f}}} & \\textit{{{kr4['dino_cls']['mean']:.3f}}} & -- & -- \\\\"
    )
    t3_lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"]
    (output / "tab3_cross_paradigm.tex").write_text("\n".join(t3_lines) + "\n")

    # TABLE IV: High-Res Multi-Object COCO100 (512x512) + Human Caption CLIP-T (Exp D3)
    e3 = d0["exp_d3_coco100_512_generalization"]
    t4_lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{Generalization to Complex Multi-Object Scenes on \textsc{COCO100} ($512\times 512$, $6{,}144$ QPSK REs, $\mathrm{CBR}=1/128$) Including Zero-Reference Human-Caption Alignment (\textsc{CLIP-T}$\uparrow$) and Structural Texture Fidelity (\textsc{DISTS}$\downarrow$).}",
        r"\label{tab:coco100}",
        r"\setlength{\tabcolsep}{4.0pt}",
        r"\renewcommand{\arraystretch}{1.12}",
        r"\footnotesize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccccccc}",
        r"\toprule",
        r"\multirow{2}{*}{\textbf{Method ($6{,}144$ QPSK REs)}} & \multicolumn{5}{c}{\textbf{\textsc{COCO100} @ $0\,$dB}} & \multicolumn{5}{c}{\textbf{\textsc{COCO100} @ $4\,$dB}} \\",
        r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}",
        r" & \textbf{PSNR$\uparrow$} & \textbf{LPIPS$\downarrow$} & \textbf{DISTS$\downarrow$} & \textbf{DINO$\uparrow$} & \textbf{CLIP-T$\uparrow$} & \textbf{PSNR$\uparrow$} & \textbf{LPIPS$\downarrow$} & \textbf{DISTS$\downarrow$} & \textbf{DINO$\uparrow$} & \textbf{CLIP-T$\uparrow$} \\",
        r"\midrule",
    ]
    for lbl, ak in [
        ("Link-Adapted BPG + 5G NR LDPC", "BPG_5GNR_LinkAdapted"),
        ("Reverse-UEP 5G NR LDPC + Soft", "Reverse_UEP_5GNR_LDPC_Soft"),
        ("Uniform 5G NR LDPC + Hard ($\\gamma{=}1$)", "Uniform_5GNR_LDPC_Hard"),
        ("Uniform 5G NR LDPC + Soft ($\\gamma{=}0$)", "Uniform_5GNR_LDPC_Soft"),
        ("\\textbf{Ours (Adaptive + $M_3$, $\\gamma{=}0$)}", "Proposed_Adaptive_M3_Soft_Gamma0"),
        ("\\textbf{Ours (Adaptive + $M_3$, $\\gamma{=}0.75$)}", "Proposed_Adaptive_M3_Gamma075"),
        ("\\textbf{Ours (Adaptive + $M_3$, $\\gamma{=}1$)}", "Proposed_Adaptive_M3_Hard_Gamma1"),
    ]:
        c0 = e3["snrs"]["0dB"]["arms"][ak]
        c4 = e3["snrs"]["4dB"]["arms"][ak]
        t4_lines.append(
            f"{lbl} & {c0['psnr']['mean']:.2f} & {c0['lpips']['mean']:.3f} & {c0['dists']['mean']:.3f} & {c0['dino_cls']['mean']:.3f} & {c0['clip_t']['mean']:.3f} & "
            f"{c4['psnr']['mean']:.2f} & {c4['lpips']['mean']:.3f} & {c4['dists']['mean']:.3f} & {c4['dino_cls']['mean']:.3f} & {c4['clip_t']['mean']:.3f} \\\\"
        )
    cl_c = e3["clean_ddcm_ceiling"]
    t4_lines.append(r"\midrule")
    t4_lines.append(
        f"\\textit{{Clean 4,224-Bit DDCM Ceiling}} & \\multicolumn{{5}}{{c}}{{\\textit{{PSNR {cl_c['psnr']:.2f} dB / LPIPS {cl_c['lpips']:.3f} / DISTS {cl_c['dists']:.3f} / DINO {cl_c['dino_cls']:.3f} / CLIP-T {cl_c['clip_t']:.3f}}}}} & \\multicolumn{{5}}{{c}}{{\\textit{{(Zero channel errors)}}}} \\\\"
    )
    t4_lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"]
    (output / "tab4_three_datasets.tex").write_text("\n".join(t4_lines) + "\n")

    # TABLE V: 3GPP TR 38.901 TDL-C Wideband OFDM + DMRS Imperfect CSI (Exp D7)
    e7 = d2["exp_d7_3gpp_tdlc_wideband_ofdm"]["configs"]
    t5_lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{Realistic Wideband 3GPP TR~38.901 TDL-C NLOS OFDM Slot ($300\,$ns Delay Spread, $30\,$kHz SCS, $4.5\,$GHz, $60\,$km/h Vehicular Mobility, Type-1 Comb-2 DMRS $14.3\%$ Pilot Overhead, 2D-Wiener Imperfect CSI) on \textsc{Kodak24}: PSNR (dB) / LPIPS ($\downarrow$).}",
        r"\label{tab:tdlc_ofdm}",
        r"\setlength{\tabcolsep}{4.0pt}",
        r"\renewcommand{\arraystretch}{1.12}",
        r"\footnotesize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"\textbf{3GPP TDL-C Configuration} & \textbf{Receiver / Demapper} & \textbf{SNR$_1$} & \textbf{SNR$_2$} & \textbf{SNR$_3$} & \textbf{SNR$_4$} \\",
        r"\midrule",
    ]
    cfg_specs = [
        (
            "SISO ($N_t{=}1,N_r{=}1$) QPSK, $60\\,$km/h, $\\mathrm{CBR}{=}1/128$",
            "Nt1_Nr1_TDLC_60kmh",
            ["0dB", "2dB", "4dB", "8dB"],
            True,
        ),
        (
            "SIMO MRC ($N_t{=}1,N_r{=}2$) QPSK, $60\\,$km/h, $\\mathrm{CBR}{=}1/128$",
            "Nt1_Nr2_TDLC_60kmh",
            ["-2dB", "0dB", "2dB", "4dB"],
            True,
        ),
        (
            "SISO ($N_t{=}1,N_r{=}1$) 16-QAM, $120\\,$km/h, $\\mathrm{CBR}{=}1/256$",
            "Nt1_Nr1_TDLC_120kmh_16QAM_CBR1_256",
            ["4dB", "6dB", "8dB", "10dB"],
            False,
        ),
    ]
    for idx_c, (c_title, c_key, s_list, has_bpg) in enumerate(cfg_specs):
        t5_lines.append(
            f"\\textit{{{c_title}}} & \\textit{{Evaluated Slot SNRs}} & \\textbf{{{s_list[0]}}} & \\textbf{{{s_list[1]}}} & \\textbf{{{s_list[2]}}} & \\textbf{{{s_list[3]}}} \\\\"
        )
        arm_rows = []
        if has_bpg:
            arm_rows.append(("BPG + 5G NR LDPC (Est.\\ CSI)", "BPG_5GNR_EstCSI"))
        arm_rows += [
            ("Uniform LDPC Hard (Est.\\ CSI, Naive)", "Uniform_Hard_EstCSI_NaiveDemap"),
            (
                "Ours ($M_3$ Soft, Est.\\ CSI, Naive $\\sigma_e^2{=}0$)",
                "Ours_Adaptive_M3_EstCSI_NaiveDemap",
            ),
            (
                "\\textbf{Ours ($M_3$ Soft, Est.\\ CSI, Hetero.\\ Demap.)}",
                "Ours_Adaptive_M3_EstCSI_HeteroDemap",
            ),
            ("\\textit{Oracle Ours (Perfect CSI)}", "Oracle_Ours_PerfectCSI"),
        ]
        for a_lbl, a_key in arm_rows:
            vals = [
                f"{e7[c_key][sv]['arms'][a_key]['psnr']:.2f} / {e7[c_key][sv]['arms'][a_key]['lpips']:.3f}"
                for sv in s_list
            ]
            t5_lines.append(" & " + a_lbl + " & " + " & ".join(vals) + r" \\")
        if idx_c + 1 < len(cfg_specs):
            t5_lines.append(r"\midrule")
    t5_lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"]
    (output / "tab5_multicbr_16qam_tdlc.tex").write_text("\n".join(t5_lines) + "\n")

    # TABLE VI: Operator Complexity & End-to-End A800 Latency Profiling (Exp D4)
    e4 = d0["exp_d4_complexity_and_latency_profiling"]
    ops = e4["per_block_arithmetic_ops"]
    lat = e4["posterior_operator_latency_per_image_ms"]
    e2e = e4["end_to_end_single_image_512x512_ms"]

    t6_lines = [
        r"\begin{table}[!t]",
        r"\centering",
        r"\caption{Exact Posterior Operator Complexity ($K=1{,}024$, $384$ Blocks/Image) and Synchronized End-to-End Latency on NVIDIA A800 ($512\times 512$ RGB).}",
        r"\label{tab:complexity}",
        r"\setlength{\tabcolsep}{3.8pt}",
        r"\renewcommand{\arraystretch}{1.12}",
        r"\footnotesize",
        r"\resizebox{\ifCLASSOPTIONonecolumn 0.70\textwidth\else\columnwidth\fi}{!}{%",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"\textbf{Posterior / Pipeline Stage} & \textbf{Ops / Block} & \textbf{CPU (ms)} & \textbf{A800 (ms)} \\",
        r"\midrule",
        f"Dense Dictionary Matrix $O(K^2)$ & ${ops['dense_O_K2_mult_adds']:,}$ & {lat['cpu_dense_O_K2_ms']:.2f} & {lat['a800_gpu_dense_O_K2_ms']:.3f} \\\\",
        f"Explicit PMF + FWHT $O(K\\log_2 K)$ & ${ops['fwht_O_KlogK_mult_adds']:,}$ & -- & {lat['a800_gpu_fwht_O_KlogK_ms']:.3f} \\\\",
        f"\\textbf{{Proposed Recursive Kronecker $O(K)$}} & $\\mathbf{{{ops['kronecker_O_K_core_mults']:,}}}$ & \\textbf{{{lat['cpu_kronecker_O_K_ms']:.2f}}} & \\textbf{{{lat['a800_gpu_kronecker_O_K_ms']:.3f}}} \\\\",
        r"\midrule",
        f"TX Frozen SD-v1.5 DDCM ($S{{=}}28$) & -- & -- & {e2e['tx_sd15_ddcm_28step_gpu_ms']:.1f} \\\\",
        f"TX 3GPP BG2 LDPC Encode ($3$ CBs) & -- & {e2e['tx_3gpp_bg2_ldpc_encode_cpu_ms']:.2f} & -- \\\\",
        f"RX 3GPP BG2 25-Iter BP + Syndrome & -- & {e2e['rx_3gpp_bg2_ldpc_25iter_syndrome_cpu_ms']:.2f} & -- \\\\",
        f"RX Frozen UNet + VAE Decode (Peak {e2e['peak_gpu_vram_gib_bs1']:.2f}\\,GiB) & -- & -- & {e2e['rx_sd15_trajectory_and_vae_decode_gpu_ms']:.1f} \\\\",
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
    ]
    (output / "tab6_complexity.tex").write_text("\n".join(t6_lines) + "\n")

    # DYNAMIC MACROS (`metrics_macros.tex`) FOR ZERO-DRIFT PROSE IN `paper_body.tex`
    e1 = d0["exp_d1_single_stage_corruption_diagnostic"]["ber_0.12"]["stages"]
    e6_cbr = d2["exp_d6_multi_cbr_scalability"]
    e6_16 = d2["exp_d6_16qam_cbr_1_256"]
    rdp4_g = master["exp_p1b_zero_bit_continuous_rdp"]["4dB"]["linear_interpolation_gamma"]
    g75, g0 = rdp4_g["gamma_0.75"], rdp4_g["gamma_0.00"]

    macros = {
        "MZeroNLL": f"{hcal['M0_Uncalibrated']['nll']:.4f}",
        "MOneNLL": f"{hcal['M1_Scalar']['nll']:.4f}",
        "MThreeNLL": f"{hcal['M3_Syndrome_Dispersion']['nll']:.4f}",
        "MZeroECE": f"{hcal['M0_Uncalibrated']['ece']:.4f}",
        "MOneECE": f"{hcal['M1_Scalar']['ece']:.4f}",
        "MThreeECE": f"{hcal['M3_Syndrome_Dispersion']['ece']:.4f}",
        "MThreeGainZeroVsMZero": f"{rec2['0dB']['delta_M3_vs_M0']['psnr']['mean']:+.2f}",
        "DiagEarlyHard": f"{e1['Stage1_EarlyCoarse_s0_7']['Hard_MAP']['psnr']:.2f}",
        "DiagEarlySoft": f"{e1['Stage1_EarlyCoarse_s0_7']['Exact_Soft_MMSE']['psnr']:.2f}",
        "DiagLateHard": f"{e1['Stage3_LateDetail_s16_23']['Hard_MAP']['psnr']:.2f}",
        "DiagLateSoft": f"{e1['Stage3_LateDetail_s16_23']['Exact_Soft_MMSE']['psnr']:.2f}",
        "CrossQuantVAEZeroPSNR": f"{e5k['0dB']['arms']['Quantized_SDVAE_5GNR_LDPC_6144RE']['psnr']['mean']:.2f}",
        "CrossQuantVAEZeroLPIPS": f"{e5k['0dB']['arms']['Quantized_SDVAE_5GNR_LDPC_6144RE']['lpips']['mean']:.3f}",
        "CrossSwinIsoZeroPSNR": f"{e5k['0dB']['arms']['Analog_SwinJSCC_Iso6144Sym_CBR1_128']['psnr']['mean']:.2f}",
        "CrossSwinIsoZeroLPIPS": f"{e5k['0dB']['arms']['Analog_SwinJSCC_Iso6144Sym_CBR1_128']['lpips']['mean']:.3f}",
        "CrossSwinIsoFourPSNR": f"{e5k['4dB']['arms']['Analog_SwinJSCC_Iso6144Sym_CBR1_128']['psnr']['mean']:.2f}",
        "CrossSwinIsoFourLPIPS": f"{e5k['4dB']['arms']['Analog_SwinJSCC_Iso6144Sym_CBR1_128']['lpips']['mean']:.3f}",
        "CrossOursZeroPSNR": f"{e5k['0dB']['arms']['Ours_NR_Adaptive_M3_Soft_Gamma0']['psnr']['mean']:.2f}",
        "CrossOursZeroLPIPS": f"{e5k['0dB']['arms']['Ours_NR_Adaptive_M3_Percep_Gamma1']['lpips']['mean']:.3f}",
        "CrossOursFourPSNR": f"{e5k['4dB']['arms']['Ours_NR_Adaptive_M3_SweetSpot_Gamma075']['psnr']['mean']:.2f}",
        "CrossOursFourLPIPS": f"{e5k['4dB']['arms']['Ours_NR_Adaptive_M3_Percep_Gamma1']['lpips']['mean']:.3f}",
        "ExtTopOneOursZero": f"{e5e['0dB']['Ours_NR_Adaptive_M3_Gamma1']['top1_acc']['mean'] * 100:.1f}",
        "ExtTopOneSwinZero": f"{e5e['0dB']['Analog_SwinJSCC_Iso6144Sym']['top1_acc']['mean'] * 100:.1f}",
        "ExtTopOneQuantZero": f"{e5e['0dB']['Quantized_SDVAE_5GNR_LDPC']['top1_acc']['mean'] * 100:.1f}",
        "CocoZeroOursPSNR": f"{e3['snrs']['0dB']['arms']['Proposed_Adaptive_M3_Soft_Gamma0']['psnr']['mean']:.2f}",
        "CocoZeroBPGPSNR": f"{e3['snrs']['0dB']['arms']['BPG_5GNR_LinkAdapted']['psnr']['mean']:.2f}",
        "CocoZeroOursCLIPT": f"{e3['snrs']['0dB']['arms']['Proposed_Adaptive_M3_Hard_Gamma1']['clip_t']['mean']:.3f}",
        "CocoZeroBPGCLIPT": f"{e3['snrs']['0dB']['arms']['BPG_5GNR_LinkAdapted']['clip_t']['mean']:.3f}",
        "CocoFourOursPSNR": f"{e3['snrs']['4dB']['arms']['Proposed_Adaptive_M3_Gamma075']['psnr']['mean']:.2f}",
        "CocoFourOursLPIPS": f"{e3['snrs']['4dB']['arms']['Proposed_Adaptive_M3_Hard_Gamma1']['lpips']['mean']:.3f}",
        "CBRMinFourPSNR": f"{e6_cbr['CBR_1_256_3072RE']['snrs']['4dB']['psnr']:.2f}",
        "CBRMaxFourPSNR": f"{e6_cbr['CBR_1_64_12288RE']['snrs']['4dB']['psnr']:.2f}",
        "CBRMaxFourLPIPS": f"{e6_cbr['CBR_1_64_12288RE']['snrs']['4dB']['lpips']:.3f}",
        "QAMUEPEightPSNR": f"{e6_16['8dB']['TrajUEP_16QAM_Gamma075']['psnr']:.2f}",
        "QAMUnifHardEightPSNR": f"{e6_16['8dB']['Uniform_16QAM_Hard']['psnr']:.2f}",
        "TDLCSISOZeroOursHetero": f"{e7['Nt1_Nr1_TDLC_60kmh']['0dB']['arms']['Ours_Adaptive_M3_EstCSI_HeteroDemap']['psnr']:.2f}",
        "TDLCSISOZeroOursNaive": f"{e7['Nt1_Nr1_TDLC_60kmh']['0dB']['arms']['Ours_Adaptive_M3_EstCSI_NaiveDemap']['psnr']:.2f}",
        "TDLCSISOZeroUnifHard": f"{e7['Nt1_Nr1_TDLC_60kmh']['0dB']['arms']['Uniform_Hard_EstCSI_NaiveDemap']['psnr']:.2f}",
        "TDLCQAMUnifFour": f"{e7['Nt1_Nr1_TDLC_120kmh_16QAM_CBR1_256']['4dB']['arms']['Uniform_Hard_EstCSI_NaiveDemap']['psnr']:.2f}",
        "TDLCQAMOursFour": f"{e7['Nt1_Nr1_TDLC_120kmh_16QAM_CBR1_256']['4dB']['arms']['Ours_Adaptive_M3_EstCSI_HeteroDemap']['psnr']:.2f}",
        "TDLCQAMNaiveSix": f"{e7['Nt1_Nr1_TDLC_120kmh_16QAM_CBR1_256']['6dB']['arms']['Ours_Adaptive_M3_EstCSI_NaiveDemap']['psnr']:.2f}",
        "TDLCQAMHeteroSix": f"{e7['Nt1_Nr1_TDLC_120kmh_16QAM_CBR1_256']['6dB']['arms']['Ours_Adaptive_M3_EstCSI_HeteroDemap']['psnr']:.2f}",
        "KronGPUMs": f"{lat['a800_gpu_kronecker_O_K_ms']:.3f}",
        "KronCPUSpeedup": f"{lat['cpu_speedup_x']:.1f}",
        "KronOverheadPct": f"{e2e['rx_posterior_overhead_pct_of_rx']:.3f}",
        "PeakVRAMGiB": f"{e2e['peak_gpu_vram_gib_bs1']:.2f}",
        "RDPDeltaLPIPSFour": f"{g75['lpips'] - g0['lpips']:+.4f}",
        "RDPDeltaMSSSIMFour": f"{g75['msssim'] - g0['msssim']:+.4f}",
        "RDPDeltaDINOFour": f"{g75['dino_cls'] - g0['dino_cls']:+.4f}",
    }
    harq = json.loads((RES_DIR / "harq_and_fast_trajectory.json").read_text())
    macros.update(harq_table(harq, output))
    m_lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
    (output / "metrics_macros.tex").write_text("\n".join(m_lines) + "\n")
    print("[derive_tables] Generated tab1..tab7.tex and metrics_macros.tex successfully!")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=TAB_DIR)
    generate(parser.parse_args().output)
