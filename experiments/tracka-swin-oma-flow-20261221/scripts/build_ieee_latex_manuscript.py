"""Generate focused 12-page IEEE TCCN manuscript + companion Supplemental Material from pinned V3.1, V3.2 & V3.3 releases."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import re
import statistics
from v31_publication_data import (
    ROOT, D, D32, D33, K, E, CO, W, H, R, G, Z, B, L, P, NC, GD, HD,
    KN, O, C, CAL, LAT, row, pair, accuracy, latency, constellation, gate_rates,
)

PAPER = ROOT / "paper_ieee"
TEX = PAPER / "swin_oma_flow_ieee_twc.tex"
SUPP_TEX = PAPER / "swin_oma_flow_ieee_tccn_supp.tex"
TEMPLATE = ROOT / "scripts/ieee_v31.tex.in"
SUPP_TEMPLATE = ROOT / "scripts/ieee_tccn_supp.tex.in"

CHAN_WIDE = {
    "C1": "AWGN (10 dB)",
    "C2": "Rapp PA (12 dB)",
    "C3": "Impulsive (8 dB)",
    "C4": "I/Q Imbal. (10 dB)",
    "C5": "Stale Fading (4 dB)",
}
CHAN_SHORT = {
    "C1": "AWGN",
    "C2": "Rapp PA",
    "C3": "Impulsive",
    "C4": "I/Q Imbal.",
    "C5": "Stale Fading",
}
LABEL = {
    W: "Gated WL-DA (4-Ring Chu + QPSK)",
    "N6_Chu4_JS_WLDA": "WL-DA (EB-Shrink, 4-Ring + QPSK)",
    H: "Subband ICL (4-Ring Chu + QPSK)",
    R: "Subband ICL (1-Ring ZC, Raw)",
    G: "Subband ICL (Gaussian, Raw)",
    Z: "WL-DA (1-Ring ZC + QPSK)",
    L: "SwinJSCC + LMMSE",
    "Official_LMMSE": "SwinJSCC (Official + LMMSE)",
    "Official_genie": "Known-Gain Linear (Official)",
    "Tuned_genie": "Known-Gain Linear (Tuned)",
    "N7_Anchor_Only_Trained": "Trained Anchor-Only (4-Ring + QPSK)",
    P: "WL-DA + Perc. LoRA",
    NC: "No-Context LoRA",
    HD: "ICL (4R + QPSK) + LoRA",
    GD: "ICL (Gauss.) + LoRA",
    B: "BPG + 5G NR (EVM-CQI)",
    "BPG_pilot": "BPG + 5G NR (Pilot-CQI)",
    "BPG_oracle_MCS": "BPG + 5G NR (Oracle MCS)",
}


def pm(v, digits=2):
    assert len(v) in (5, 9)
    s = f"{v[0]:.{digits}f}"
    if len(v) == 9:
        assert abs(statistics.stdev(v[2:5]) - v[1]) < 1.5e-5
        s += rf"\pm{v[1]:.{digits}f}"
    return "$" + s + "$"


def fmt_p(p):
    if p >= 0.001:
        return f"{p:.4f}"
    if p == 0.0 or p < 1e-99:
        return r"$<10^{-99}$"
    mantissa, exp = f"{p:.2e}".split("e")
    return r"$%s\times10^{%d}$" % (mantissa, int(exp))


def fmt_ci(lo, hi, digits=3):
    return f"$[{lo:+.{digits}f},{hi:+.{digits}f}]$"


def table(label, caption, columns, rows, wide=False, compact=False, align=None):
    env = "table*" if wide else "table"
    fsize = r"\scriptsize" if compact else r"\footnotesize"
    stretch = "0.94" if compact else "1.02"
    colsep = "2.0pt" if wide or not compact else "1.3pt"
    spec = align if align is not None else ("l" + "c" * (len(columns) - 1))
    out = [
        rf"\begin{{{env}}}[!t]",
        rf"\centering{fsize}",
        rf"\caption{{{caption}}}\label{{tab:{label}}}",
        rf"\setlength{{\tabcolsep}}{{{colsep}}}\renewcommand{{\arraystretch}}{{{stretch}}}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}" + spec + r"@{}}\toprule",
        " & ".join(columns) + r"\\ \midrule",
    ]
    for r in rows:
        if r is None:
            out.append(r"\midrule")
        else:
            assert len(r) == len(columns), (label, len(r), len(columns), r)
            out.append(" & ".join(r) + r"\\")
    return "\n".join(out + [r"\bottomrule\end{tabular*}", rf"\end{{{env}}}"])


def main_tables():
    data = {}
    ea_core = D33["expA_core_unscrambled_icl"]
    ea_pa = D33["expA_pa_continuum"]
    eb = D33["expB_gate_intervention"]
    eb_mix = D33["expB_mixture_and_worst_case"]

    # -----------------------------------------------------------------------
    # Table I: Primary Component-Step & External Dataset Benchmark
    # -----------------------------------------------------------------------
    def cell_main(ds_k, ch_k, spec):
        src, key = spec
        if src == "v31":
            v = row(ch_k, key, 0, ds_k)
        elif src == "v32":
            v = D32["core_v32"][ds_k][ch_k][key][0]
        elif src == "v33":
            v = ea_core[ds_k][ch_k]["arms"][key]["psnr"]
        else:
            raise KeyError(src)
        return f"${v[0]:.2f}$" if ds_k != K else pm(v, 2)

    t1_specs = [
        ("Tuned Known-Gain Linear", "1R-ZC*", "--", ("v31", "Tuned_genie"), True),
        ("SwinJSCC + LMMSE", "1-Ring ZC", "No", ("v31", L), False),
        ("BPG + 5G NR (EVM-CQI)", "Sounded", "--", ("v31", B), False),
        None,
        ("Subband ICL (Gaussian)", "Gauss.", "No", ("v31", G), False),
        ("Subband ICL (1-Ring ZC)", "1R-ZC", "No", ("v31", R), False),
        ("Subband ICL (1-Ring Chu)", "1R-Chu", "No", ("v33", "Chu1_Raw_ICL"), False),
        ("Subband ICL (2-Ring Chu)", "2R-Chu", "No", ("v33", "Chu2_Raw_ICL"), False),
        ("Subband ICL (4-Ring Chu)", "4R-Chu", "No", ("v32", "ICL_Chu4_Raw"), False),
        None,
        ("Subband ICL (ZC + QPSK)", "1R-ZC", "QPSK", ("v32", "ICL_ZC_Scram"), False),
        ("Subband ICL (4R + QPSK)", "4R-Chu", "QPSK", ("v31", H), False),
        ("Trained Anchor-Only", "4R-Chu", "QPSK", ("v32", "N7_Anchor_Only_Trained"), False),
        ("WL-DA (1-Ring ZC + QPSK)", "1R-ZC", "QPSK", ("v31", Z), False),
        ("Gated WL-DA (4R + QPSK)", "4R-Chu", "QPSK", ("v31", W), False),
    ]
    rows = []
    for item in t1_specs:
        if item is None:
            rows.append(None)
            continue
        rlbl, plbl, slbl, sp, kodak_only = item
        k_cells = [cell_main(K, c, sp) for c in C]
        ext_cells = ["--"] * 4 if kodak_only else [
            cell_main(E, "C2", sp),
            cell_main(E, "C4", sp),
            cell_main(CO, "C2", sp),
            cell_main(CO, "C4", sp),
        ]
        rows.append([rlbl, plbl, slbl, *k_cells, *ext_cells])
    data["main"] = table(
        "main",
        r"Primary PSNR (dB) benchmark at fixed frame length ($256$ symbols/subband, $k=32$, $R=4$; protected 10-bit gain header; *Tuned Known-Gain Linear transmits ZC pilots and uses oracle linear/WL subband channel gains). Rows step from unscrambled Subband ICL across pilot banks to QPSK-scrambled Subband ICL and Gated WL-DA. Kodak24 cells show mean $\pm$ seed SD over three paired seeds; right four columns report external ImageNet-Ext200 and COCO-Val200 means on Rapp PA and I/Q imbalance (complete three-dataset five-link means are in Supplemental Table~S1).",
        ["Receiver", "Pilot", "Scram.", "AWGN", "Rapp PA", "Impuls.", "I/Q Imb.", "Stale CQI",
         "ImgN PA", "ImgN I/Q", "COCO PA", "COCO I/Q"],
        rows, wide=True, compact=True, align="lllccccccccc",
    )

    # -----------------------------------------------------------------------
    # Table II: Experiment A — Unscrambled Subband ICL (1 / 2 / 4-Ring 2D Chu)
    # -----------------------------------------------------------------------
    pdiag = D33["pilot_v33_waveforms"]
    rows = []
    arm_meta = [
        ("Chu1_Raw_ICL", "1-Ring 2D Chu", "chu1"),
        ("Chu2_Raw_ICL", "2-Ring 2D Chu (2+2)", "chu2"),
        ("Chu4_Raw_ICL", "4-Ring 2D Chu", "chu4"),
        ("ZC1_Raw_ICL", "1-Ring ZC", "zc1"),
    ]
    for akey, albl, pmode in arm_meta:
        pd = pdiag[pmode]
        rows.append([
            albl,
            f"{pd['peak_symbol_power']:.2f}",
            f"{pd['max_column_papr_db']:.2f} / {pd['gram_condition_kappa']:.2f}",
            f"{pd['pa_ibo1_bias_sq']['Rapp']:.4f} / {pd['pa_ibo1_pseudo_conj_abs']['Rapp']:.3f}",
            pm(ea_core[K]["C2"]["arms"][akey]["psnr"], 3),
            f"{ea_core[K]['C2']['arms'][akey]['sym_mse'][0]:.4f}",
            pm(ea_core[E]["C2"]["arms"][akey]["psnr"], 3),
            pm(ea_core[CO]["C2"]["arms"][akey]["psnr"], 3),
            pm(ea_core[E]["C4"]["arms"][akey]["psnr"], 3),
        ])
    rows.append(None)
    rows.append([
        r"\textbf{Dataset (Link)}",
        r"\textbf{Contrast Pair}",
        r"$\boldsymbol{\Delta}$\textbf{PSNR}",
        r"\textbf{95\% BCa CI}",
        r"$\boldsymbol{p_{\rm Holm}}$",
        r"\textbf{Seeds}",
        r"$\boldsymbol{\Delta}$\textbf{SymMSE}",
        "",
        "",
    ])
    rows.append(None)
    for ds_k, ds_s, ch_k, ch_s in [
        (K, "Kodak24", "C2", "Rapp PA"),
        (E, "ImgNet200", "C2", "Rapp PA"),
        (CO, "COCO200", "C2", "Rapp PA"),
        (E, "ImgNet200", "C4", "I/Q Imb."),
    ]:
        for ckey, clbl in [
            ("Chu4_minus_Chu1", "4-Ring $-$ 1-Ring Chu"),
            ("Chu2_minus_Chu1", "2-Ring $-$ 1-Ring Chu"),
            ("Chu4_minus_Chu2", "4-Ring $-$ 2-Ring Chu"),
        ]:
            ct = ea_core[ds_k][ch_k]["primary_contrasts"][ckey]
            sm = ea_core[ds_k][ch_k]["sym_mse_contrasts"][ckey]
            rows.append([
                f"{ds_s} ({ch_s})",
                clbl,
                f"${ct['delta']:+.3f}$",
                fmt_ci(ct["bca_lo"], ct["bca_hi"], 3),
                fmt_p(ct["p_holm"]),
                f"{ct['pos_seeds']}/3",
                f"${sm['delta']:+.4f}$",
                "--",
                "--",
            ])
    data["expa_core"] = table(
        "expa_core",
        r"Experiment~A: Unscrambled Subband ICL across matched 0~dB-PAPR, $\kappa(G)=1$ 2D Chu pilot banks ($R=4$, total subband energy $4$). Top block reports waveform properties ($\max|p_m|^2$, column PAPR / $\kappa(G)$, and analytical Rapp PA Bussgang $\mathrm{Bias}^2$ / nonlinear pilot pseudo-conjugate $|\hat h_{\rm conj}|$) alongside three-seed PSNR (dB) and Kodak24 pre-decoder symbol MSE. Bottom block reports paired image-level contrasts (pointwise 95\% BCa intervals, two-sided Holm-adjusted $p$ over the 69-test Experiment~A family, positive seed count, and $\Delta\mathrm{SymMSE}$).",
        ["Pilot Bank", r"$\max|p_m|^2$", r"PAPR / $\kappa(G)$", r"Bias$^2$ / $|\hat h_{\rm c}|$",
         "Kodak24 PA", "Kodak MSE", "ImgNet200 PA", "COCO200 PA", "ImgNet200 I/Q"],
        rows, wide=True, compact=True, align="llccccccc",
    )

    # -----------------------------------------------------------------------
    # Table III: Proposition 1 Bias/MSE vs. PA Knee Sharpness Continuum
    # -----------------------------------------------------------------------
    pa_rows_spec = [
        ("Saleh", "PA_Saleh_ibo1", "Normalized Saleh TWT", True),
        ("Rapp_p1", "PA_Rapp_p1_ibo1", "Rapp SSPA ($p=1$, soft) + AM/PM", False),
        ("Rapp", "PA_Rapp_ibo1", "Rapp SSPA ($p=2$, baseline) + AM/PM", False),
        ("Rapp_p4", "PA_Rapp_p4_ibo1", "Rapp SSPA ($p=4$, sharp) + AM/PM", False),
        ("SoftLimiter", "PA_SoftLimiter_ibo1", "Soft Envelope Limiter + AM/PM", True),
        ("HardClipAM", "PA_HardClipAM_ibo1", "Pure AM/AM Clipper (0 AM/PM)", True),
    ]
    pw33 = D33["pilot_v33_waveforms"]
    rows = []
    for fkey, v33_k, flbl, has_ext in pa_rows_spec:
        ak = ea_pa[K][v33_k]
        ck_41 = ak["primary_contrasts"]["Chu4_minus_Chu1"]
        ck_42 = ak["primary_contrasts"]["Chu4_minus_Chu2"]
        if fkey == "Rapp":
            ext_41 = ea_core[E]["C2"]["primary_contrasts"]["Chu4_minus_Chu1"]["delta"]
            ext_str = f"${ext_41:+.2f}$"
        elif has_ext:
            ext_41 = ea_pa[E][v33_k]["primary_contrasts"]["Chu4_minus_Chu1"]["delta"]
            ext_str = f"${ext_41:+.2f}$"
        else:
            ext_str = "--"
        w12 = D32["n2_pa_empirical"][fkey]["ibo1"]
        rows.append([
            flbl,
            f"{pw33['chu1']['pa_ibo1_bias_sq'][fkey]:.4f}",
            f"{pw33['chu2']['pa_ibo1_bias_sq'][fkey]:.4f}",
            f"{pw33['chu4']['pa_ibo1_bias_sq'][fkey]:.4f}",
            f"${ak['arms']['Chu1_Raw_ICL']['psnr'][0]:.2f}$",
            f"${ak['arms']['Chu2_Raw_ICL']['psnr'][0]:.2f}$",
            f"${ak['arms']['Chu4_Raw_ICL']['psnr'][0]:.2f}$",
            f"${ck_41['delta']:+.2f}$",
            f"${ck_42['delta']:+.2f}$",
            ext_str,
            f"${w12['diff_Chu4_minus_ZC1_WLDA'][0]:+.2f}$",
            f"{w12['Nonlinear_Genie_Tuned'][0]:.2f}",
        ])
    data["pa_laws"] = table(
        "pa_laws",
        r"Proposition~1 Bussgang squared bias ($\mathrm{IBO}=1$~dB, breakpoint-split adaptive quadrature) versus empirical multi-ring PSNR response across six PA laws at 12~dB SNR. Middle columns report unscrambled Subband ICL with matched 1-, 2-, and 4-ring 2D Chu pilots on Kodak24 and $\Delta_{4\text{R}-1\text{R}}^{\rm ImgN}$ on ImageNet-Ext200; right two columns show scrambled Gated WL-DA ($\text{4R-Chu}-\text{1R-ZC}$) and the privileged Bayes NL-Genie.",
        ["PA Family ($\\mathrm{IBO}=1$~dB)", "1R Bias$^2$", "2R Bias$^2$", "4R Bias$^2$",
         "ICL 1R", "ICL 2R", "ICL 4R", r"$\Delta_{4-1}^{\rm Kod}$", r"$\Delta_{4-2}^{\rm Kod}$",
         r"$\Delta_{4-1}^{\rm ImgN}$", r"$\Delta_{\rm WLDA}$", "NL-Genie"],
        rows, wide=True, compact=True,
    )

    # -----------------------------------------------------------------------
    # Table IV: Experiment B — Frozen WL-DA Causal Gate Intervention
    # -----------------------------------------------------------------------
    rows = []
    cond_list_b = [
        ("C1", "AWGN (10 dB)", K),
        ("C2", "Rapp PA (12 dB)", K),
        ("C3", "Impulsive (8 dB)", K),
        ("C4", "I/Q Imbal. (10 dB)", K),
        ("C5", "Stale Fading (4 dB)", K),
        None,
        ("IRR20", "I/Q IRR 20 dB", K),
        ("IRR24", "I/Q IRR 24 dB", K),
        ("IRR28", "I/Q IRR 28 dB", K),
        ("IRR32", "I/Q IRR 32 dB", K),
        ("IRR36", "I/Q IRR 36 dB", K),
        None,
        ("C2", "ImgNet200 Rapp PA", E),
        ("C4", "ImgNet200 I/Q Imbal.", E),
        ("C5", "ImgNet200 Stale Fading", E),
    ]
    for item in cond_list_b:
        if item is None:
            rows.append(None)
            continue
        ckey, clbl, dsk = item
        cell = eb[dsk][ckey]
        pad = cell["policies"]["WLDA_adaptive"]
        pg0 = cell["policies"]["WLDA_g0"]
        pg1 = cell["policies"]["WLDA_g1"]
        pgv = cell["policies"]["WLDA_gval"]
        pns_str = f"${cell['policies']['WLDA_adaptive_nosmooth']['psnr'][0]:.3f}$" if "WLDA_adaptive_nosmooth" in cell["policies"] else "--"
        ct = cell["contrasts"]["adaptive_minus_gval"]
        p_cell = fmt_p(ct["p_holm"]) if "p_holm" in ct else r"--$^\dagger$"
        rows.append([
            clbl,
            f"{pad['gate']['gate_mean']:.3f} ({100.0 * pad['gate']['active_frac']:.1f}\\%)",
            f"{pad['gate']['smoothing_mean']:.2f}",
            f"${pad['psnr'][0]:.3f}$",
            f"${pg0['psnr'][0]:.3f}$",
            f"${pg1['psnr'][0]:.3f}$",
            f"${pgv['psnr'][0]:.3f}$",
            pns_str,
            f"{pad['sym_mse'][0]:.4f}/{pgv['sym_mse'][0]:.4f}",
            f"${ct['delta']:+.3f}$ " + fmt_ci(ct["bca_lo"], ct["bca_hi"], 3),
            p_cell,
        ])
    rows.append(None)
    rows.append([
        r"\textbf{5-Link Mixture}",
        "",
        "",
        r"\textbf{Mean}",
        r"\textbf{Loss $g{=}0$}",
        r"\textbf{Loss $g{=}1$}",
        r"\textbf{Loss $g^\star$}",
        "",
        "",
        r"\textbf{Mix $\Delta$ [95\% BCa]}",
        r"\textbf{Scope}",
    ])
    rows.append(None)
    for mkey, mlbl in [
        ("Kodak24__Core5_C1_to_C5", "Kodak24 Core-5 Mix"),
        ("ImageNet_Ext200__Core5_C1_to_C5", "ImgNet200 Core-5 Mix"),
    ]:
        md = eb_mix[mkey]
        wc = md["worst_condition_degradation"]
        mc = md["adaptive_minus_gval_mixture"]
        rows.append([
            mlbl,
            "--",
            "--",
            f"${md['equal_weight_psnr']['WLDA_adaptive'][0]:.3f}$",
            f"${wc['WLDA_g0']['policy_minus_adaptive_dB']:+.3f}$",
            f"${wc['WLDA_g1']['policy_minus_adaptive_dB']:+.3f}$",
            f"${wc['WLDA_gval']['policy_minus_adaptive_dB']:+.3f}$",
            "--",
            "--",
            f"${mc['delta']:+.3f}$ " + fmt_ci(mc["bca_lo"], mc["bca_hi"], 3),
            r"--$^\dagger$",
        ])
    data["expb_core"] = table(
        "expb_core",
        r"Experiment~B: Zero-retraining causal gate intervention on frozen three-seed Gated WL-DA checkpoints ($\alpha=0$), overriding $g$ after~\eqref{eq:gate} and before subband smoothing ($g^\star=0.2100$ selected on val[100:220], 120 validation images; No-Sm.\ locks $\lambda\equiv 0$). Bottom mixture rows report Adaptive five-link mean and each fixed policy's signed worst-link loss ($\text{fixed}-\text{Adaptive}$, dB). $p_{\rm Holm}$ adjusts over the prespecified 22-test Experiment~B family (10 core cells, IRR $20$--$32$~dB, and 8 compound cells in Table~\ref{tab:expb_comp}); $^\dagger$exploratory IRR 36~dB and mixtures report pointwise 95\% BCa intervals without familywise $p$-values.",
        ["Condition", r"$\bar g_{\rm WL}$ ($g>0$)", r"$\bar\lambda$", "Adaptive", "$g=0$", "$g=1$",
         r"$g^\star=0.21$", "No-Sm.", r"SymMSE (Ad/$g^\star$)", r"$\Delta(\text{Ad}-g^\star)$ [95\% BCa]", r"$p_{\rm Holm}$"],
        rows, wide=True, compact=True,
    )

    # -----------------------------------------------------------------------
    # Table V: Same-SNR (10 dB) 2x2 {TX PA} x {RX I/Q} Compound Cascade
    # -----------------------------------------------------------------------
    rows = []
    comp_map = [
        ("Comp10_Clean", "Clean AWGN"),
        ("Comp10_PA", "TX PA only ($\\mathrm{IBO}=1$~dB)"),
        ("Comp10_IQ", "RX I/Q only ($\\epsilon=0.22$)"),
        ("Comp10_PA_IQ", "Compound TX PA + RX I/Q"),
    ]
    for dsk, dsl in [(K, "Kodak"), (E, "ImgN")]:
        for ckey, clbl in comp_map:
            cell = eb[dsk][ckey]
            pol = cell["policies"]
            ct = cell["contrasts"]["adaptive_minus_gval"]
            rows.append([
                f"{dsl}: {clbl}",
                f"{pol['WLDA_adaptive']['gate']['gate_mean']:.2f}",
                f"${pol['WLDA_adaptive']['psnr'][0]:.3f}$",
                f"${pol['WLDA_g0']['psnr'][0]:.3f}$",
                f"${pol['WLDA_g1']['psnr'][0]:.3f}$",
                f"${pol['WLDA_gval']['psnr'][0]:.3f}$",
                f"${pol['Chu4_Scram_ICL']['psnr'][0]:.3f}$",
                f"${ct['delta']:+.3f}$",
                fmt_p(ct["p_holm"]),
            ])
        rows.append(None)
    data["expb_comp"] = table(
        "expb_comp",
        r"Same-SNR ($10$~dB true and nominal) $2\times 2$ $\{\text{TX Rapp PA}\}\times\{\text{RX I/Q}\}$ cascade ($\text{TX PA}\to\text{Channel}\to\text{RX I/Q}\to\text{AWGN}$) on Kodak24 and ImageNet-Ext200.",
        [r"Dataset \& Cascade State", r"$\bar g_{\rm WL}$", "Adaptive", "Forced $g=0$", "Forced $g=1$",
         r"Fixed $g^\star=0.21$", "Subband ICL (4R+QPSK)", r"$\Delta(\text{Adaptive}-g^\star)$", r"$p_{\rm Holm}$"],
        rows[:-1], wide=True, compact=True,
    )

    # -----------------------------------------------------------------------
    # Table VI: Single-Carrier & 16-pt OFDM Across WL-DA and Subband ICL
    # -----------------------------------------------------------------------
    pw = D32["pilot_waveforms"]
    ot = D32["n4_ofdm_table"]
    iofdm = D33["sec5c_icl_ofdm"]
    p33 = D33["pilot_v33_waveforms"]
    rows = []
    wlda_ofdm_rows = [
        ("Chu4_WLDA", "WL-DA: 4-Ring 2D Chu (std.)", "chu4"),
        ("Chu1_WLDA", "WL-DA: 1-Ring 2D Chu (std.)", "chu1"),
        ("Rand4_WLDA", "WL-DA: Rand-Phase 4R (std.)", "rand4"),
        ("ZC1_WLDA", "WL-DA: 1-Ring ZC (std.)", "zc1"),
        ("Ramp4_WLDA", "WL-DA: Coherent-Ramp 4R (std.)", "ramp4"),
        None,
        ("OFDMTrain_Chu4", "WL-DA: 4-Ring 2D Chu (50\\% OFDM)", "chu4"),
        ("OFDMTrain_Chu1", "WL-DA: 1-Ring 2D Chu (50\\% OFDM)", "chu1"),
        ("OFDMTrain_Ramp4", "WL-DA: Coherent-Ramp 4R (50\\% OFDM)", "ramp4"),
    ]
    for item in wlda_ofdm_rows:
        if item is None:
            rows.append(None)
            continue
        okey, olbl, pmode = item
        rows.append([
            olbl,
            f"{pw[pmode]['max_column_papr_db']:.2f}",
            f"{pw[pmode]['gram_condition_kappa']:.2f}",
            pm(ot["C2"][okey], 2),
            pm(ot["OFDM_Rapp"][okey], 2),
            pm(ot["OFDM_Rapp0"][okey], 2),
            pm(ot["OFDM_SoftLimiter"][okey], 2),
            pm(ot["OFDM_IQ"][okey], 2),
        ])
    rows.append(None)
    icl_ofdm_rows = [
        ("Chu4_Scram_ICL", "ICL: 4-Ring 2D Chu + QPSK", "chu4", pm(row("C2", H), 2)),
        ("ZC1_Scram_ICL", "ICL: 1-Ring ZC + QPSK", "zc1", pm(D32["core_v32"][K]["C2"]["ICL_ZC_Scram"][0], 2)),
        ("Chu4_Raw_ICL", "ICL: 4-Ring 2D Chu (Raw)", "chu4", pm(ea_core[K]["C2"]["arms"]["Chu4_Raw_ICL"]["psnr"], 2)),
        ("Chu2_Raw_ICL", "ICL: 2-Ring 2D Chu (Raw)", "chu2", pm(ea_core[K]["C2"]["arms"]["Chu2_Raw_ICL"]["psnr"], 2)),
        ("Chu1_Raw_ICL", "ICL: 1-Ring 2D Chu (Raw)", "chu1", pm(ea_core[K]["C2"]["arms"]["Chu1_Raw_ICL"]["psnr"], 2)),
        ("ZC1_Raw_ICL", "ICL: 1-Ring ZC (Raw)", "zc1", pm(ea_core[K]["C2"]["arms"]["ZC1_Raw_ICL"]["psnr"], 2)),
    ]
    for ikey, ilbl, pmode, sc_val in icl_ofdm_rows:
        rows.append([
            ilbl,
            f"{p33[pmode]['max_column_papr_db']:.2f}",
            f"{p33[pmode]['gram_condition_kappa']:.2f}",
            sc_val,
            pm(iofdm["OFDM_Rapp"]["arms"][ikey]["psnr"], 2),
            pm(iofdm["OFDM_Rapp0"]["arms"][ikey]["psnr"], 2),
            pm(iofdm["OFDM_SoftLimiter"]["arms"][ikey]["psnr"], 2),
            pm(iofdm["OFDM_IQ"]["arms"][ikey]["psnr"], 2),
        ])
    data["ofdm"] = table(
        "ofdm",
        r"Independently trained, pilot-matched Kodak24 single-carrier Rapp PA and 16-point OFDM benchmark across Gated WL-DA (standard domain-randomized prior and 50\% OFDM-PA prior) and Subband ICL (standard prior, zero-shot OFDM). Every row trains three paired seeds with its own pilot bank.",
        [r"Independently Trained Receiver \& Pilot Bank", "Col PAPR", r"$\kappa(G)$", "SC Rapp PA",
         "OFDM Rapp (1 dB)", "OFDM Rapp (0 dB)", "OFDM SoftLim", "OFDM I/Q"],
        rows, wide=True, compact=True,
    )

    # -----------------------------------------------------------------------
    # Table VII: Synchronized A800 Timing
    # -----------------------------------------------------------------------
    short_lbl = {
        L: "SwinJSCC + LMMSE",
        H: "Subband ICL (4R + QPSK)",
        W: "Gated WL-DA (4R + QPSK)",
    }
    rows = []
    for n, d in LAT.items():
        for tag, key in [(L, L), (H, D["methods"][H]), (W, D["methods"][W] + "_script")]:
            rows.append([n, short_lbl[tag]] + [f"{d[key][k]:.3f}" for k in
                        ("equalizer_eager_ms", "equalizer_graph_ms", "full_rx_graph_ms")])
        rows.append(None)
    data["timing"] = table(
        "timing",
        r"Median synchronized NVIDIA A800 latency (ms). First two timing columns measure equalization; Full RX measures CUDA Graph equalization plus SwinJSCC decoding.",
        [r"$N_d$", "Receiver", "Eager", "Graph", "Full RX (Graph)"],
        rows[:-1], compact=True,
    )
    return data


def supp_tables():
    data = {}
    ea_core = D33["expA_core_unscrambled_icl"]

    # Table S1: Complete 3-dataset 5-channel factorial + 1/2/4-ring means
    rows = []
    arm_names = [
        ("v33", "Gauss_Raw_ICL", "Subband ICL (Gaussian, Raw)"),
        ("v32", "ICL_ZC_Raw", "Subband ICL (1-Ring ZC, Raw)"),
        ("v33", "Chu1_Raw_ICL", "Subband ICL (1-Ring 2D Chu, Raw)"),
        ("v33", "Chu2_Raw_ICL", "Subband ICL (2-Ring 2D Chu, Raw)"),
        ("v32", "ICL_Chu4_Raw", "Subband ICL (4-Ring 2D Chu, Raw)"),
        ("v32", "ICL_ZC_Scram", "Subband ICL (1-Ring ZC + QPSK)"),
        ("v32", "ICL_Chu4_Scram", "Subband ICL (4-Ring 2D Chu + QPSK)"),
        ("v32", "WLDA_ZC_Raw", "WL-DA (1-Ring ZC, Raw)"),
        ("v32", "WLDA_ZC_Scram", "WL-DA (1-Ring ZC + QPSK)"),
        ("v32", "WLDA_Chu4_Raw", "WL-DA (4-Ring 2D Chu, Raw)"),
        ("v32", "WLDA_Chu4_Scram", "Gated WL-DA (4-Ring 2D Chu + QPSK)"),
        ("v32", "N6_Chu4_JS_WLDA", "WL-DA (EB-Shrink, 4-Ring + QPSK)"),
        ("v32", "N7_Anchor_Only_Trained", "Trained Anchor-Only (4-Ring + QPSK)"),
    ]
    for ds_key, ds_lbl in [(K, "Kodak24"), (E, "ImgNet200"), (CO, "COCO200")]:
        for src, akey, albl in arm_names:
            if src == "v33":
                cells = [pm(ea_core[ds_key][c]["arms"][akey]["psnr"], 3) for c in C]
            else:
                cells = [pm(D32["core_v32"][ds_key][c][akey][0], 3) for c in C]
            rows.append([ds_lbl, albl, *cells])
        rows.append(None)
    data["s_factorial"] = table(
        "s_factorial",
        r"Complete three-dataset PSNR (dB) across all five core test links for the $2\times 2\times 2$ pilot--scrambling--receiver factorial, matched 1- and 2-ring 2D Chu unscrambled Subband ICL controls (Experiment~A), combined empirical-Bayes shrinkage WL-DA, and independently trained Anchor-Only reference (mean $\pm$ sample SD across three seeds).",
        ["Dataset", "Arm", *[CHAN_WIDE[c] for c in C]],
        rows[:-1], wide=True, compact=True,
    )

    # Table S2: Separated Digital Policies + 5-Step AWGN Framing Cost Decomposition
    rows = []
    for c in C:
        for t in ["BPG_pilot", B, "BPG_oracle_MCS"]:
            rows.append([CHAN_SHORT[c], LABEL[t], f"{row(c, t)[0]:.2f}", f"{row(c, t, 3)[0]:.3f}",
                         f"{D['digital_outage_pct'][K][c][t]:.1f}"])
        rows.append(None)
    c1d = D32["n5_c1_decomposition"][K]
    step_labels = [
        ("0_Official_WholeImg_Direct", "Step 0: Whole-img, unpiloted"),
        ("1_Interleave_Bijection", "Step 1: Subband interleaving"),
        ("2_TileNorm_ExactGain", "Step 2: Per-tile RMS norm"),
        ("3_TileNorm_AGC10bit", "Step 3: + 10-bit AGC quant."),
        ("4_TileNorm_AGC10bit_Punc4_ZF", "Step 4: + 1.56\\% puncturing (ZF)"),
        ("5_TileNorm_AGC10bit_Punc4_MMSE", "Step 5: + Un-tuned LMMSE scale"),
    ]
    for skey, slbl in step_labels:
        sv = c1d[skey]
        d_str = "ref." if skey.startswith("0_") else f"${sv['delta_from_prev_dB']:+.3f}$"
        rows.append(["AWGN", slbl, f"{sv['psnr'][0]:.2f}", "--", d_str])
    data["s_digital"] = table(
        "s_digital",
        r"Top: Complete Kodak24 BPG + 5G NR LDPC baseline policies across all five channels (outages enter means; Oracle MCS is non-causal). Bottom: Five-step telescoping 10~dB AWGN framing decomposition on frozen Official SwinJSCC.",
        ["Channel", "Policy / Framing Stage", "PSNR", "LPIPS-VGG", r"Out\% / $\Delta$"],
        rows, compact=True,
    )

    # Table S3: In-Band [32,10,12] BCH AGC
    bch_label = {"BCH_soft": "Soft BCH", "BCH_hard": "Hard BCH"}
    rows = []
    for c, variants in D["agc"][K].items():
        for tag, v in variants.items():
            counts = [str(frame["errors"]) for frame in v["frames"]]
            rows.append([CHAN_SHORT[c], bch_label.get(tag, tag.replace("_", r"\_")), pm(v["psnr"], 3), *counts])
        rows.append(None)
    n = D["agc"][K]["C1"]["BCH_soft"]["frames"][0]["trials"]
    data["s_agc"] = table(
        "s_agc",
        rf"Kodak24 in-band $[32,10,12]$ BCH-coded 10-bit frame AGC ($5/256=1.953\%$ total non-payload slots). Last three columns count header errors per {n} frames across seeds 1--3 (rule-of-three 95\% upper bound $3/{n}={300/n:.3f}\%$ for zero errors).",
        ["Channel", "Decoder", "PSNR (dB)", "S1", "S2", "S3"],
        rows[:-1], compact=True,
    )

    # Table S4: Unseen Normalized Saleh TWT IBO Sweep
    saleh_ibos = D["sweep_axes"]["Saleh"]
    saleh_rows = []
    for tag, lbl in [
        ("BPG_pilot", LABEL["BPG_pilot"]),
        (B, LABEL[B]),
        (L, LABEL[L]),
        (G, LABEL[G]),
        (R, LABEL[R]),
        (H, LABEL[H]),
        (Z, LABEL[Z]),
        (W, LABEL[W]),
    ]:
        vals = [row(f"Saleh{x}", tag) for x in saleh_ibos]
        fmt_cells = [pm(v, 2) if len(v) == 9 else f"${v[0]:.2f}$" for v in vals]
        saleh_rows.append([lbl, *fmt_cells])
    data["s_saleh"] = table(
        "s_saleh",
        r"Unseen normalized Saleh TWT Kodak24 PSNR (dB) across IBO at 12~dB SNR ($k=32$, $R=4$; mean $\pm$ seed SD over three seeds).",
        ["Receiver / Policy", *[f"IBO {x} dB" for x in saleh_ibos]],
        saleh_rows, wide=True, compact=True,
    )

    # Table S5: Optional Perceptual LoRA Head Endpoint Controls (Kodak24)
    rows = []
    for c in C:
        for t in (W, GD, HD, NC, P):
            rows.append([CHAN_SHORT[c], LABEL[t], pm(row(c, t), 2), pm(row(c, t, 3), 4)])
        rows.append(None)
    data["s_heads"] = table(
        "s_heads",
        r"Kodak24 optional single-pass perceptual LoRA display-head controls across all five channels (held-out LPIPS-VGG, mean $\pm$ seed SD).",
        ["Channel", "Receiver", "PSNR (dB)", "LPIPS-VGG"],
        rows[:-1], compact=True,
    )

    # Table S6: Complete External Generalization & Downstream Metrics
    rows = []
    for c in C:
        for t in [B, G, H, W, HD, NC, P]:
            rows.append([CHAN_SHORT[c], LABEL[t], pm(row(c, t, 0, E), 3), pm(row(c, t, 5, E), 2),
                         pm(row(c, t, 0, CO), 3), pm(row(c, t, 5, CO), 5)])
        rows.append(None)
    data["s_tasks"] = table(
        "s_tasks",
        r"Complete external generalization and downstream task scores across all five channels on ImageNet-Ext200 (ConvNeXt Top-1 \%) and COCO-Val200 (CLIP image--text cosine).",
        ["Channel", "Receiver", "ImageNet (dB)", r"Top-1 (\%)", "COCO (dB)", "CLIP-T"],
        rows[:-1], wide=True, compact=True,
    )
    return data


def values():
    t = D["training"]
    ref = D["reference"]
    n = sum(ref[k]["n"] for k in (K, E, CO))
    matched = sum(ref[k]["identical_to_nested"] for k in (K, E, CO))
    assert n == matched
    false, true = gate_rates()
    two = [0.55, 1.30]
    norm2 = (two[0] ** 2 + two[1] ** 2) / 2.0
    r2 = [x / (norm2 ** 0.5) for x in (0.55, 0.55, 1.30, 1.30)]

    ofdm_c = D32["n4_ofdm_contrasts"]
    c1d_k = D32["n5_c1_decomposition"][K]
    irr_s = D32["n6_irr_sweep"]
    ea_core = D33["expA_core_unscrambled_icl"]
    ea_pa = D33["expA_pa_continuum"]
    eb = D33["expB_gate_intervention"]
    eb_mix = D33["expB_mixture_and_worst_case"]
    iofdm = D33["sec5c_icl_ofdm"]

    a = dict(
        total=n, matched=matched,
        cal48="48",
        train=f"{D['data']['train']['n']:,}", val=CAL["n"],
        bs=f"{t['base_steps']:,}", hs=f"{t['head_steps']:,}",
        radii=",".join(f"{abs(x):.3f}" for x in constellation()),
        radii2=",".join(f"{x:.3f}" for x in r2),
        low=f"{CAL['tau_low']:.4f}", high=f"{CAL['tau_high']:.4f}", quant=f"{100 * CAL['quantile']:.1f}",
        gstar=f"{D33['validation_g_star']['g_star']:.2f}",
        fp=f"{100 * false:.2f}", tp=f"{100 * true:.0f}",
        raw_c1_act=f"{100 * D32['n1_gate_scrambling_diagnostic']['C1']['Chu4_Raw_WLDA']['active_frac']:.2f}",
        scram_c1_act=f"{100 * D32['n1_gate_scrambling_diagnostic']['C1']['Chu4_Scram_WLDA']['active_frac']:.2f}",
        raw_c2_act=f"{100 * D32['n1_gate_scrambling_diagnostic']['C2']['Chu4_Raw_WLDA']['active_frac']:.2f}",
        raw_c3_act=f"{100 * D32['n1_gate_scrambling_diagnostic']['C3']['Chu4_Raw_WLDA']['active_frac']:.2f}",
        scram_c3_act=f"{100 * D32['n1_gate_scrambling_diagnostic']['C3']['Chu4_Scram_WLDA']['active_frac']:.2f}",
        raw_c5_act=f"{100 * D32['n1_gate_scrambling_diagnostic']['C5']['Chu4_Raw_WLDA']['active_frac']:.2f}",
        scram_c5_act=f"{100 * D32['n1_gate_scrambling_diagnostic']['C5']['Chu4_Scram_WLDA']['active_frac']:.2f}",
        fmean=f"{accuracy():.1f}",
        speed=f"{latency(1020, H) / latency(1020, W):.1f}",
        short=f"{latency(252, W):.2f}",
        eager_short_w=f"{latency(252, W, 'eager'):.2f}",
        eager_short_h=f"{latency(252, H, 'eager'):.2f}",
        graph_long_w=f"{latency(1020, W, 'graph'):.3f}",
        graph_long_h=f"{latency(1020, H, 'graph'):.3f}",
        gap=f"{D['C1_gap'][K]['reference_minus_proposed_dB']:.2f}",
        drift=f"{row('C1', W)[0] - row('drift45', W)[0]:.2f}",
        papr_ramp=f"{D32['pilot_waveforms']['ramp4']['max_column_papr_db']:.2f}",
        papr_rand=f"{D32['pilot_waveforms']['rand4']['max_column_papr_db']:.2f}",
        papr_zc=f"{D32['pilot_waveforms']['zc1']['max_column_papr_db']:.2f}",
        icl_p_c2_kod=f"{D32['n1_factorial_effects'][K]['C2']['ICL_pilot_given_raw'][0]:.3f}",
        icl_p_c2_ext=f"{D32['n1_factorial_effects'][E]['C2']['ICL_pilot_given_raw'][0]:.3f}",
        icl_p_c2_coco=f"{D32['n1_factorial_effects'][CO]['C2']['ICL_pilot_given_raw'][0]:.3f}",
        icl_s_c4_kod=f"{D32['n1_factorial_effects'][K]['C4']['ICL_scram_given_chu4'][0]:.3f}",
        icl_s_c4_ext=f"{D32['n1_factorial_effects'][E]['C4']['ICL_scram_given_chu4'][0]:.3f}",
        icl_s_c4_coco=f"{D32['n1_factorial_effects'][CO]['C4']['ICL_scram_given_chu4'][0]:.3f}",
        c2matched=f"{pair('C2', H)[0]:.3f}",
        c4matched=f"{pair('C4', H)[0]:.3f}",
        expa_c2_4m1_kod=f"{ea_core[K]['C2']['primary_contrasts']['Chu4_minus_Chu1']['delta']:.3f}",
        expa_c2_4m1_ext=f"{ea_core[E]['C2']['primary_contrasts']['Chu4_minus_Chu1']['delta']:.3f}",
        expa_c2_4m1_coco=f"{ea_core[CO]['C2']['primary_contrasts']['Chu4_minus_Chu1']['delta']:.3f}",
        expa_c2_2m1_kod=f"{ea_core[K]['C2']['primary_contrasts']['Chu2_minus_Chu1']['delta']:.3f}",
        expa_c2_2m1_ext=f"{ea_core[E]['C2']['primary_contrasts']['Chu2_minus_Chu1']['delta']:.3f}",
        expa_sel_4m1_kod=f"{ea_pa[K]['PA_SoftLimiter_ibo1']['primary_contrasts']['Chu4_minus_Chu1']['delta']:.2f}",
        expa_sel_4m1_ext=f"{ea_pa[E]['PA_SoftLimiter_ibo1']['primary_contrasts']['Chu4_minus_Chu1']['delta']:.2f}",
        expb_c4_kod=f"{eb[K]['C4']['contrasts']['adaptive_minus_gval']['delta']:.3f}",
        expb_c4_ext=f"{eb[E]['C4']['contrasts']['adaptive_minus_gval']['delta']:.3f}",
        expb_comp_kod=f"{eb[K]['Comp10_PA_IQ']['contrasts']['adaptive_minus_gval']['delta']:.3f}",
        expb_comp_ext=f"{eb[E]['Comp10_PA_IQ']['contrasts']['adaptive_minus_gval']['delta']:.3f}",
        expb_comp_icl_ext=f"{eb[E]['Comp10_PA_IQ']['policies']['WLDA_adaptive']['psnr'][0] - eb[E]['Comp10_PA_IQ']['policies']['Chu4_Scram_ICL']['psnr'][0]:.3f}",
        expb_worst_g1_ext=f"{abs(eb_mix['ImageNet_Ext200__Core5_C1_to_C5']['worst_condition_degradation']['WLDA_g1']['policy_minus_adaptive_dB']):.2f}",
        expb_worst_g0_ext=f"{abs(eb_mix['ImageNet_Ext200__Core5_C1_to_C5']['worst_condition_degradation']['WLDA_g0']['policy_minus_adaptive_dB']):.2f}",
        ofdm_tr_ramp_gain=f"{ofdm_c['OFDM_Rapp']['Trained_Chu4_minus_Trained_Ramp4'][0]:.2f}",
        ofdm_sel_chu1_gain=f"{ofdm_c['OFDM_SoftLimiter']['Trained_Chu4_minus_Trained_Chu1'][0]:.2f}",
        ofdm_aware_ramp_gain=f"{ofdm_c['OFDM_Rapp']['OFDMTrain_Chu4_minus_OFDMTrain_Ramp4'][0]:.2f}",
        ofdm_aware_rapp1_chu1=f"{ofdm_c['OFDM_Rapp']['OFDMTrain_Chu4_minus_OFDMTrain_Chu1'][0]:+.2f}",
        ofdm_aware_rapp0_chu1=f"{ofdm_c['OFDM_Rapp0']['OFDMTrain_Chu4_minus_OFDMTrain_Chu1'][0]:+.2f}",
        ofdm_aware_sel_chu1=f"{ofdm_c['OFDM_SoftLimiter']['OFDMTrain_Chu4_minus_OFDMTrain_Chu1'][0]:+.2f}",
        c1_off_loss=f"{c1d_k['0_Official_WholeImg_Direct']['psnr'][0] - c1d_k['5_TileNorm_AGC10bit_Punc4_MMSE']['psnr'][0]:.2f}",
        ofdm_icl_rapp_4m1=f"{iofdm['OFDM_Rapp']['contrasts']['Raw_Chu4_minus_Chu1']['delta']:.2f}",
        ofdm_icl_sel_4m1=f"{iofdm['OFDM_SoftLimiter']['contrasts']['Raw_Chu4_minus_Chu1']['delta']:.2f}",
        ofdm_icl_scram_gain=f"{iofdm['OFDM_Rapp']['arms']['Chu4_Scram_ICL']['psnr'][0] - iofdm['OFDM_Rapp']['arms']['ZC1_Scram_ICL']['psnr'][0]:.2f}",
        sel_gain12=f"{D32['n2_pa_empirical']['SoftLimiter']['ibo1']['diff_Chu4_minus_ZC1_WLDA'][0]:.2f}",
        sel_gain18=f"{D32['n2_pa_empirical']['SoftLimiter']['snr18_ibo1']['diff_Chu4_minus_ZC1_WLDA'][0]:.2f}",
        c1_tilenorm=f"{abs(c1d_k['2_TileNorm_ExactGain']['delta_from_prev_dB']):.2f}",
        c1_punc=f"{abs(c1d_k['4_TileNorm_AGC10bit_Punc4_ZF']['delta_from_prev_dB']):.2f}",
        c1_mmse_drop=f"{abs(c1d_k['5_TileNorm_AGC10bit_Punc4_MMSE']['delta_from_prev_dB']):.2f}",
        ramp_ofdm=f"{D32['n4_ofdm_table']['OFDM_Rapp']['Ramp4_WLDA'][0]:.2f}",
        irr32_old=f"{irr_s['IRR32']['V31_Ours_Det'][0]:.2f}",
        irr32_js=f"{irr_s['IRR32']['N6_JS_Smooth_Ours'][0]:.2f}",
        irr32_nosm=f"{eb[K]['IRR32']['policies']['WLDA_adaptive_nosmooth']['psnr'][0]:.2f}",
        ao_c2=f"{D32['core_v32'][K]['C2']['N7_Anchor_Only_Trained'][0][0]:.2f}",
        bch_c5=f"{D['agc'][K]['C5']['BCH_soft']['psnr'][0]:.3f}",
        main_c5=f"{row('C5', W)[0]:.3f}",
        perc_c2_cost=f"{row('C2', W)[0] - row('C2', P)[0]:.2f}",
        taskgain=f"{row('C2', P, 5, E)[0] - row('C2', W, 5, E)[0]:.2f}",
    )
    for key, c, tag in [
        ("official", "C1", O), ("bpg", "C2", B), ("sc", "C2", W),
        ("s4", "stale4", W), ("s16", "stale16", W),
        ("k64", "C2_k64_R4", W), ("k96", "C2_k96_R4", W),
    ]:
        a[key] = f"{row(c, tag)[0]:.2f}"
    for key, tag in [("vgg0", W), ("vgg1", P), ("vggB", B), ("vggN", NC)]:
        a[key] = f"{row('C2', tag, 3)[0]:.4f}"
    return {k: str(v) for k, v in a.items()}


C_CODE_RE = re.compile(r"\bC[1-5]\b")


def build_manuscript(res=None):
    if res is not None and res != D:
        raise ValueError("The publication requires the pinned release.")
    data = {**main_tables(), **values()}
    tex = re.sub(r"@(\w+)@", lambda m: data[m[1]], TEMPLATE.read_text())
    bib = re.findall(r"^@\w+\{([^,]+),", (PAPER / "references.bib").read_text(), re.M)
    cites = {k for g in re.findall(r"\\cite\{([^}]+)\}", tex) for k in g.split(",")}
    assert len(bib) == len(set(bib)) == 38 and set(bib) == cites, set(bib) ^ cites
    abs_txt = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)[1]
    assert 75 <= len(abs_txt.split()) <= 200, len(abs_txt.split())
    assert tex.count(r"\begin{table") == 7 and tex.count(r"\includegraphics") == 7
    assert "`" not in tex and "**" not in tex and "\t" not in tex
    leaked = C_CODE_RE.findall(tex)
    assert not leaked, f"Bare C1..C5 code name leaked into manuscript: {leaked}"
    for banned in ("V3.1", "V3.2", "V3.3", "legacy=False", "FastWLDABussgang", "run_step2", "wlda_bussgang",
                   "BCH_soft", "BCH_hard", "Ours-Det", "Ours-Perc", "Ours-ZC", "JS-Smooth", "Hua-ICL", "Chu-ICL", "Subband-LMMSE"):
        assert banned not in tex, f"Disallowed label leaked into manuscript: {banned}"
    return tex


def build_supplement():
    data = {**supp_tables(), **values()}
    stex = re.sub(r"@(\w+)@", lambda m: data[m[1]], SUPP_TEMPLATE.read_text())
    sbib = re.findall(r"^@\w+\{([^,]+),", (PAPER / "references_supp.bib").read_text(), re.M)
    scites = {k for g in re.findall(r"\\cite\{([^}]+)\}", stex) for k in g.split(",")}
    assert len(sbib) == len(set(sbib)) == 13 and set(sbib) == scites, set(sbib) ^ scites
    assert "`" not in stex and "**" not in stex and "\t" not in stex
    leaked_s = C_CODE_RE.findall(stex)
    assert not leaked_s, f"Bare C1..C5 code name leaked into supplement: {leaked_s}"
    for banned in ("V3.1", "V3.2", "V3.3", "BCH_soft", "BCH_hard", "Ours-Det", "Ours-Perc", "Ours-ZC", "JS-Smooth", "Hua-ICL", "Chu-ICL", "Subband-LMMSE"):
        assert banned not in stex, f"Disallowed label leaked into supplement: {banned}"
    return stex


if __name__ == "__main__":
    TEX.write_text(build_manuscript())
    SUPP_TEX.write_text(build_supplement())
    print("Wrote:", TEX, SUPP_TEX)
