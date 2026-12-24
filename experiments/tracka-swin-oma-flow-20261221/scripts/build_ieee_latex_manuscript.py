"""Generate focused IEEE TCCN main manuscript + companion Supplemental Material from pinned V3.1 & V3.2 releases."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import re
import statistics
from v31_publication_data import (ROOT, D, D32, K, E, CO, W, H, R, G, Z, B, L, P, NC, GD, HD,
    KN, O, C, CAL, LAT, row, pair, accuracy, latency, constellation, gate_rates)

PAPER = ROOT / "paper_ieee"
TEX = PAPER / "swin_oma_flow_ieee_twc.tex"
SUPP_TEX = PAPER / "swin_oma_flow_ieee_tccn_supp.tex"
TEMPLATE = ROOT / "scripts/ieee_v31.tex.in"
SUPP_TEMPLATE = ROOT / "scripts/ieee_tccn_supp.tex.in"

CHAN_WIDE = {
    "C1": "AWGN (10 dB)",
    "C2": "Rapp PA (12 dB)",
    "C3": "Impulsive (8 dB)",
    "C4": "I/Q Skew (10 dB)",
    "C5": "Stale Fading (4 dB)",
}
CHAN_SHORT = {
    "C1": "AWGN",
    "C2": "Rapp PA",
    "C3": "Impulsive",
    "C4": "I/Q Skew",
    "C5": "Fading",
}
LABEL = {
    W: "Ours",
    "N6_Chu4_JS_WLDA": "WL-DA (EB-Shrink)",
    H: "ICL + Our Pilot",
    R: "SwinJSCC + ICL (ZC)",
    G: "SwinJSCC + ICL (Gauss)",
    Z: "WL-DA (1-Ring ZC)",
    L: "SwinJSCC + LMMSE",
    "Official_LMMSE": "SwinJSCC (Official + LMMSE)",
    "Official_genie": "Known-Gain Linear (Official)",
    "Tuned_genie": "Known-Gain Linear (Tuned)",
    "N7_Anchor_Only_Trained": "Trained Anchor-Only",
    P: "+ Perc. LoRA",
    NC: "No-Context LoRA",
    HD: "ICL (Our Pilot) + LoRA",
    GD: "ICL (Gauss) + LoRA",
    B: "EVM-CQI",
    "BPG_pilot": "Pilot-CQI",
    "BPG_oracle_MCS": "Oracle MCS",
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


def table(label, caption, columns, rows, wide=False, compact=False):
    env = "table*" if wide else "table"
    fsize = r"\scriptsize" if compact else r"\footnotesize"
    stretch = "0.94" if compact else "1.03"
    colsep = "2pt" if wide or not compact else "1.2pt"
    out = [rf"\begin{{{env}}}[!t]", rf"\centering{fsize}",
           rf"\caption{{{caption}}}\label{{tab:{label}}}",
           rf"\setlength{{\tabcolsep}}{{{colsep}}}\renewcommand{{\arraystretch}}{{{stretch}}}",
           r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l" + "c" * (len(columns) - 1) + r"@{}}\toprule",
           " & ".join(columns) + r"\\ \midrule"]
    for r in rows:
        if r is None:
            out.append(r"\midrule")
        else:
            assert len(r) == len(columns), (label, len(r), len(columns), r)
            out.append(" & ".join(r) + r"\\")
    return "\n".join(out + [r"\bottomrule\end{tabular*}", rf"\end{{{env}}}"])


def main_tables():
    data = {}

    # Table I: Primary Kodak24 benchmark (single protagonist `Ours` at the bottom!)
    rows = []
    for t in ["Official_genie", "Official_LMMSE", "Tuned_genie", L, None,
              G, R, H, "N7_Anchor_Only_Trained", Z, W]:
        rows.append(None if t is None else [LABEL[t]] + [pm(row(c, t), 3) for c in C])
    data["dist"] = table(
        "dist",
        r"Kodak24 PSNR (dB) at fixed frame length ($256$ symbols/subband, $k=32$, $R=4$). Analog rows share the SwinJSCC backbone and assume protected 10-bit frame-gain signaling (in-band Soft BCH is in Supplemental Table~S4); Known-Gain Linear rows supply true scalar subband gains under identical framing. Trained rows show mean $\pm$ sample SD over three seeds.",
        ["Receiver", *[CHAN_WIDE[c] for c in C]], rows, wide=True, compact=True
    )

    # Table II: Separated Digital Baseline + Exact 5-Step AWGN Framing Cost Decomposition (N3 + N5)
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
    data["digital"] = table(
        "digital",
        r"Top: Kodak24 BPG + 5G NR LDPC (outages enter means; Oracle MCS is non-causal). Bottom: Five-step telescoping 10~dB AWGN framing decomposition on frozen Official SwinJSCC (last column shows incremental $\Delta$ dB).",
        ["Channel", "Policy / Framing Stage", "PSNR", "VGG", r"Out\% / $\Delta$"], rows, compact=True
    )

    # Table III: N1 Complete 2x2x2 Factorial Matrix & Holm-Adjusted Effects (Kodak24 + ImageNet-Ext200)
    f_arms = [
        ("ICL_ZC_Raw", "ICL", "1-Ring ZC", "No"),
        ("ICL_ZC_Scram", "ICL", "1-Ring ZC", "QPSK"),
        ("ICL_Chu4_Raw", "ICL", "2D Chu-4Ring", "No"),
        ("ICL_Chu4_Scram", "ICL", "2D Chu-4Ring", "QPSK"),
        None,
        ("WLDA_ZC_Raw", "WL-DA", "1-Ring ZC", "No"),
        ("WLDA_ZC_Scram", "WL-DA", "1-Ring ZC", "QPSK"),
        ("WLDA_Chu4_Raw", "WL-DA", "2D Chu-4Ring", "No"),
        ("WLDA_Chu4_Scram", "WL-DA", "2D Chu-4Ring", "QPSK"),
    ]
    rows = []
    for item in f_arms:
        if item is None:
            rows.append(None)
            continue
        key, rx, pl, sc = item
        g_c1 = D32["n1_gate_scrambling_diagnostic"]["C1"]
        act = "--"
        if rx == "WL-DA" and pl == "2D Chu-4Ring":
            g_dict = g_c1["Chu4_Raw_WLDA" if sc == "No" else "Chu4_Scram_WLDA"]
            act = f"{100 * g_dict['active_frac']:.1f}\\%"
        rows.append([
            rx, pl, sc,
            pm(D32["core_v32"][K]["C2"][key][0], 3),
            pm(D32["core_v32"][K]["C4"][key][0], 3),
            pm(D32["core_v32"][E]["C2"][key][0], 3),
            pm(D32["core_v32"][E]["C4"][key][0], 3),
            act,
        ])
    rows.append(None)
    # Key factorial contrasts row block (raw strings prevent \t tab corruption!)
    eff_rows = [
        (r"Pilot $|$ Raw ICL ($4\text{R}-\text{ZC}$)", "ICL_pilot_given_raw", "PA"),
        (r"Pilot $|$ Scram ICL ($4\text{R}-\text{ZC}$)", "ICL_pilot_given_scram", "PA"),
        (r"Scram $|$ Chu4 ICL ($\text{QPSK}-\text{No}$)", "ICL_scram_given_chu4", "I/Q"),
        (r"Pilot $|$ Scram WL-DA ($4\text{R}-\text{ZC}$)", "WLDA_pilot_given_scram", "PA"),
        (r"Receiver $|$ Matched ($\text{Ours}-\text{ICL}$)", "Matched_WLDA_minus_ChuICL", "I/Q"),
    ]
    for elbl, ekey, p_ch in eff_rows:
        ek_c2 = D32["n1_factorial_effects"][K]["C2"][ekey]
        ek_c4 = D32["n1_factorial_effects"][K]["C4"][ekey]
        ee_c2 = D32["n1_factorial_effects"][E]["C2"][ekey]
        ee_c4 = D32["n1_factorial_effects"][E]["C4"][ekey]
        p_val = max(ee_c2[6], 1e-99) if p_ch == "PA" else ee_c4[6]
        rows.append([
            r"\multicolumn{3}{@{}l}{" + elbl + "}",
            f"${ek_c2[0]:+.3f}$", f"${ek_c4[0]:+.3f}$",
            f"${ee_c2[0]:+.3f}$", f"${ee_c4[0]:+.3f}$",
            f"{p_ch}: {fmt_p(p_val)}",
        ])
    # Custom build for Table III because bottom block uses \multicolumn{3}
    t3 = [r"\begin{table*}[!t]", r"\centering\scriptsize",
          r"\caption{Full $2\times 2\times 2$ factorial decomposition ($\{\text{1-Ring ZC}, \text{2D Chu-4Ring}\}\times\{\text{Unscrambled}, \text{QPSK Scrambled}\}\times\{\text{ICL}, \text{WL-DA}\}$, three seeds per cell). Last column gives clean AWGN WL-gate false-activation rate (top) or ImageNet-Ext200 Holm-adjusted $p$ for the channel labeled in each row (bottom; complete three-dataset five-channel cell means are in Supplemental Table~S1).}\label{tab:factorial}",
          r"\setlength{\tabcolsep}{2.5pt}\renewcommand{\arraystretch}{0.97}",
          r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lllccccc@{}}\toprule",
          r"Receiver & Pilot Bank & Scram. & Kodak PA & Kodak I/Q & ImageNet PA & ImageNet I/Q & AWGN Gate / Holm $p$\\ \midrule"]
    for r in rows:
        if r is None:
            t3.append(r"\midrule")
        elif len(r) == 6:
            t3.append(" & ".join(r) + r"\\")
        else:
            t3.append(" & ".join(r) + r"\\")
    t3.extend([r"\bottomrule\end{tabular*}", r"\end{table*}"])
    data["factorial"] = "\n".join(t3)

    # Table IV: N2 Proposition 1 Gain Bias^2 / MSE vs. Empirical PA Sharpness Continuum (6 PA laws)
    pa_order = [
        ("Saleh", "Normalized Saleh TWT"),
        ("Rapp_p1", "Rapp SSPA ($p=1$, soft) + AM/PM"),
        ("Rapp", "Rapp SSPA ($p=2$, baseline) + AM/PM"),
        ("Rapp_p4", "Rapp SSPA ($p=4$, sharp) + AM/PM"),
        ("SoftLimiter", "Soft Envelope Limiter + AM/PM"),
        ("HardClipAM", "Pure AM/AM Clipper (0 AM/PM)"),
    ]
    rows = []
    for fkey, flbl in pa_order:
        th = D32["n2_pa_theory"][f"{fkey}_1"]["pilots"]
        e12 = D32["n2_pa_empirical"][fkey]["ibo1"]
        e18 = D32["n2_pa_empirical"][fkey]["snr18_ibo1"]
        rows.append([
            flbl,
            f"{th['ZC_1Ring']['bias_sq']:.4f}",
            f"{th['Chu_CO_4Ring']['bias_sq']:.4f}",
            f"{th['ZC_1Ring']['mse_12dB']:.4f}",
            f"{th['Chu_CO_4Ring']['mse_12dB']:.4f}",
            pm(e12["Chu4_WLDA"], 2),
            pm(e12["ZC1_WLDA"], 2),
            f"${e12['diff_Chu4_minus_ZC1_WLDA'][0]:+.2f}$",
            f"${e12['diff_Chu4_minus_ZC1_ScramICL'][0]:+.2f}$",
            f"${e18['diff_Chu4_minus_ZC1_WLDA'][0]:+.2f}$",
            f"{e12['Nonlinear_Genie_Tuned'][0]:.2f}",
        ])
    data["pa_laws"] = table(
        "pa_laws",
        r"Analytical Bussgang gain bias/MSE (Proposition~1, $\mathrm{IBO}=1$~dB) versus empirical Kodak24 multi-ring PSNR advantage across six PA laws. Sharp AM/PM saturation knees produce large single-ring bias and up to $+2.02$~dB four-ring gain, whereas smooth low-knee Saleh has minimal single-ring bias.",
        ["PA Family ($\\mathrm{IBO}=1$~dB)", "ZC Bias$^2$", "4R Bias$^2$", "ZC MSE", "4R MSE",
         "Ours", "WL-DA (1R-ZC)", r"$\Delta_{\rm WLDA}^{12\rm dB}$", r"$\Delta_{\rm ICL}^{12\rm dB}$",
         r"$\Delta_{\rm WLDA}^{18\rm dB}$", "NL-Genie"],
        rows, wide=True, compact=True
    )

    # Table V: N4 Confounder-Free Independently Trained & OFDM-Aware Trained Multicarrier Benchmark
    pw = D32["pilot_waveforms"]
    ofdm_rows_spec = [
        ("Chu4_WLDA", "2D Chu-CO-4Ring (std. prior)", "chu4"),
        ("Chu1_WLDA", "1-Ring 2D Chu (std. prior)", "chu1"),
        ("Rand4_WLDA", "Random-Phase 4-Ring (std. prior)", "rand4"),
        ("Ramp4_WLDA", "Coherent-Ramp 4-Ring (std. prior)", "ramp4"),
        ("ZC1_WLDA", "1-Ring ZC (std. prior)", "zc1"),
        None,
        ("OFDMTrain_Chu4", "2D Chu-CO-4Ring (50\\% OFDM prior)", "chu4"),
        ("OFDMTrain_Chu1", "1-Ring 2D Chu (50\\% OFDM prior)", "chu1"),
        ("OFDMTrain_Ramp4", "Coherent-Ramp 4-Ring (50\\% OFDM prior)", "ramp4"),
    ]
    rows = []
    ot = D32["n4_ofdm_table"]
    for item in ofdm_rows_spec:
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
    data["ofdm"] = table(
        "ofdm",
        r"Independently trained, pilot-matched Kodak24 single-carrier Rapp PA and multicarrier OFDM benchmark. Every row trains three independent seeds with its own pilot bank under either the standard domain-randomized prior (top) or 50\% time-domain OFDM PA training (bottom).",
        ["Independently Trained Pilot Arm", "Col PAPR", r"$\kappa(G)$", "SC Rapp PA", "OFDM Rapp (1 dB)",
         "OFDM Rapp (0 dB)", "OFDM SoftLim", "OFDM I/Q"],
        rows, wide=True, compact=True
    )

    # Table VI: Compact External Dataset Summary on PA, I/Q, and Stale Multipath
    compact_ch = {"C2": "PA", "C4": "I/Q", "C5": "Fade"}
    compact_rx = {B: "EVM-CQI", H: "ICL+Chu4", W: "Ours", P: "+Perc.LoRA"}
    rows = []
    for c in ("C2", "C4", "C5"):
        for t in (B, H, W, P):
            rows.append([compact_ch[c], compact_rx[t], pm(row(c, t, 0, E), 2), pm(row(c, t, 5, E), 1),
                         pm(row(c, t, 0, CO), 2), pm(row(c, t, 5, CO), 4)])
        rows.append(None)
    data["tasks"] = table(
        "tasks",
        r"External generalization summary on representative impaired channels ($k=32$, $R=4$: Rapp PA, I/Q imbalance, and stale-CQI multipath fading; complete five-channel external and perceptual-head tables are in Supplemental Tables~S2--S3). EVM-CQI has 100\% outage on stale-CQI fading.",
        ["Chan.", "Receiver", "ImgNet", r"Top-1\%", "COCO", "CLIP-T"],
        rows[:-1], compact=True
    )

    # Table VII: Synchronized A800 Timing
    rows = []
    for n, d in LAT.items():
        for tag, key in [(L, L), (H, D["methods"][H]), (W, D["methods"][W] + "_script")]:
            rows.append([n, LABEL[tag]] + [f"{d[key][k]:.3f}" for k in
                        ("equalizer_eager_ms", "equalizer_graph_ms", "full_rx_graph_ms")])
        rows.append(None)
    data["timing"] = table(
        "timing",
        r"Median A800 latency (ms). First two timing columns cover equalization; last column includes SwinJSCC decoding.",
        [r"$N_d$", "Receiver", "Eager", "Graph", "Full RX"],
        rows[:-1], compact=True
    )
    return data


def supp_tables():
    data = {}
    # Table S1: Complete 3-dataset 2x2x2 factorial means across all five channels
    rows = []
    arm_names = [
        ("ICL_ZC_Raw", "SwinJSCC + ICL (ZC, No Scram)"),
        ("ICL_ZC_Scram", "SwinJSCC + ICL (ZC, QPSK)"),
        ("ICL_Chu4_Raw", "ICL (Chu-4R, No Scram)"),
        ("ICL_Chu4_Scram", "ICL + Our Pilot (Chu-4R, QPSK)"),
        ("WLDA_ZC_Raw", "WL-DA (ZC, No Scram)"),
        ("WLDA_ZC_Scram", "WL-DA (1-Ring ZC, QPSK)"),
        ("WLDA_Chu4_Raw", "WL-DA (Chu-4R, No Scram)"),
        ("WLDA_Chu4_Scram", "Ours (Chu-4R, QPSK)"),
        ("N6_Chu4_JS_WLDA", "WL-DA (EB-Shrink)"),
        ("N7_Anchor_Only_Trained", "Trained Anchor-Only"),
    ]
    for ds_key, ds_lbl in [(K, "Kodak24"), (E, "ImgNet200"), (CO, "COCO200")]:
        for akey, albl in arm_names:
            rows.append([ds_lbl, albl, *[pm(D32["core_v32"][ds_key][c][akey][0], 3) for c in C]])
        rows.append(None)
    data["s_factorial"] = table(
        "s_factorial",
        r"Complete three-dataset PSNR (dB) across all five channels for the $2\times 2\times 2$ pilot--scrambling--receiver factorial, zero-parameter empirical-Bayes shrinkage variant (WL-DA (EB-Shrink)), and independently trained Anchor-Only reference (mean $\pm$ sample SD across three training seeds).",
        ["Dataset", "Arm", *[CHAN_WIDE[c] for c in C]], rows[:-1], wide=True, compact=True
    )

    # Table S2: Full 35-row External Generalization across all five channels
    rows = []
    for c in C:
        for t in [B, G, H, W, HD, NC, P]:
            rows.append([CHAN_SHORT[c], LABEL[t], pm(row(c, t, 0, E), 3), pm(row(c, t, 5, E), 2),
                         pm(row(c, t, 0, CO), 3), pm(row(c, t, 5, CO), 5)])
        rows.append(None)
    data["s_tasks"] = table(
        "s_tasks",
        r"Complete external generalization across all five channels on ImageNet-Ext200 (200 images, 3 draws) and COCO-Val200 (200 images, 3 draws).",
        ["Channel", "Receiver", "ImageNet (dB)", r"Top-1 (\%)", "COCO (dB)", "CLIP-T"],
        rows[:-1], wide=True, compact=True
    )

    # Table S3: Perceptual Endpoint Controls (Kodak24) + In-Band [32,10,12] BCH AGC
    rows = []
    for c in C:
        for t in (W, GD, HD, NC, P):
            rows.append([CHAN_SHORT[c], LABEL[t], pm(row(c, t), 2), pm(row(c, t, 3), 4)])
        rows.append(None)
    data["s_heads"] = table(
        "s_heads",
        r"Kodak24 single-pass perceptual LoRA head controls across all five channels (held-out LPIPS-VGG, mean $\pm$ seed SD).",
        ["Channel", "Receiver", "PSNR (dB)", "LPIPS-VGG"], rows[:-1], compact=True
    )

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
        rf"Kodak24 in-band $[32,10,12]$ BCH-coded 10-bit frame AGC ($5/256=1.953\%$ total non-payload slots). Last three columns count header errors per {n} frames across seeds 1--3 (assuming independent frames within each fixed seed, a zero-error count has rule-of-three 95\% upper bound $3/{n}={300/n:.3f}\%$).",
        ["Channel", "Decoder", "PSNR (dB)", "S1", "S2", "S3"], rows[:-1], compact=True
    )

    saleh_ibos = D["sweep_axes"]["Saleh"]
    saleh_rows = []
    for tag, lbl in [
        ("BPG_pilot", "BPG + 5G NR (Pilot-CQI)"),
        (B, "BPG + 5G NR (EVM-CQI)"),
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
        r"Unseen normalized Saleh TWT Kodak24 PSNR (dB) across IBO at 12~dB SNR ($k=32$, $R=4$; mean $\pm$ seed SD over three seeds for learned equalizers).",
        ["Receiver / Policy", *[f"IBO {x} dB" for x in saleh_ibos]], saleh_rows, wide=True, compact=True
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
    norm2 = (two[0]**2 + two[1]**2) / 2.0
    r2 = [x / (norm2 ** 0.5) for x in (0.55, 0.55, 1.30, 1.30)]

    ofdm_c = D32["n4_ofdm_contrasts"]
    c1d_k = D32["n5_c1_decomposition"][K]
    irr_s = D32["n6_irr_sweep"]

    a = dict(
        total=n, matched=matched,
        train=f"{D['data']['train']['n']:,}", val=CAL["n"],
        bs=f"{t['base_steps']:,}", hs=f"{t['head_steps']:,}",
        radii=",".join(f"{abs(x):.3f}" for x in constellation()),
        radii2=",".join(f"{x:.3f}" for x in r2),
        low=f"{CAL['tau_low']:.4f}", high=f"{CAL['tau_high']:.4f}", quant=f"{100 * CAL['quantile']:.1f}",
        fp=f"{100 * false:.2f}", tp=f"{100 * true:.0f}",
        raw_c1_act=f"{100 * D32['n1_gate_scrambling_diagnostic']['C1']['Chu4_Raw_WLDA']['active_frac']:.1f}",
        scram_c1_act=f"{100 * D32['n1_gate_scrambling_diagnostic']['C1']['Chu4_Scram_WLDA']['active_frac']:.2f}",
        fmean=f"{accuracy():.1f}",
        speed=f"{latency(1020, H) / latency(1020, W):.1f}",
        short=f"{latency(252, W):.2f}",
        eager_short_w=f"{latency(252, W, 'eager'):.2f}",
        eager_short_h=f"{latency(252, H, 'eager'):.2f}",
        gap=f"{D['C1_gap'][K]['reference_minus_proposed_dB']:.2f}",
        drift=f"{row('C1', W)[0] - row('drift45', W)[0]:.2f}",
        papr_ramp=f"{D32['pilot_waveforms']['ramp4']['max_column_papr_db']:.2f}",
        papr_rand=f"{D32['pilot_waveforms']['rand4']['max_column_papr_db']:.2f}",
        papr_zc=f"{D32['pilot_waveforms']['zc1']['max_column_papr_db']:.2f}",
        c2gain=f"{pair('C2', G)[0]:.2f}", c4gain=f"{pair('C4', G)[0]:.2f}",
        c2matched2=f"{pair('C2', H)[0]:.2f}", c4matched2=f"{pair('C4', H)[0]:.2f}",
        c2matched=f"{pair('C2', H)[0]:.3f}", c4matched=f"{pair('C4', H)[0]:.3f}",
        c5p=f"{pair('C5', H)[6]:.3f}",
        icl_p_c2=f"{D32['n1_factorial_effects'][K]['C2']['ICL_pilot_given_raw'][0]:.2f}",
        icl_p_c2_ext=f"{D32['n1_factorial_effects'][E]['C2']['ICL_pilot_given_raw'][0]:.2f}",
        icl_s_c4=f"{D32['n1_factorial_effects'][K]['C4']['ICL_scram_given_chu4'][0]:.2f}",
        wlda_p_c2=f"{D32['n1_factorial_effects'][K]['C2']['WLDA_pilot_given_scram'][0]:.2f}",
        ofdm_tr_ramp_gain=f"{ofdm_c['OFDM_Rapp']['Trained_Chu4_minus_Trained_Ramp4'][0]:.2f}",
        ofdm_tr_zc_gain=f"{ofdm_c['OFDM_Rapp']['Trained_Chu4_minus_Trained_ZC1'][0]:.2f}",
        ofdm_tr_rand_gain=f"{ofdm_c['OFDM_Rapp']['Trained_Chu4_minus_Trained_Rand4'][0]:.2f}",
        ofdm_sel_chu1_gain=f"{ofdm_c['OFDM_SoftLimiter']['Trained_Chu4_minus_Trained_Chu1'][0]:.2f}",
        ofdm_aware_ramp_gain=f"{ofdm_c['OFDM_Rapp']['OFDMTrain_Chu4_minus_OFDMTrain_Ramp4'][0]:.2f}",
        ofdm_aware_sel_chu1=f"{ofdm_c['OFDM_SoftLimiter']['OFDMTrain_Chu4_minus_OFDMTrain_Chu1'][0]:.2f}",
        sel_gain12=f"{D32['n2_pa_empirical']['SoftLimiter']['ibo1']['diff_Chu4_minus_ZC1_WLDA'][0]:.2f}",
        sel_gain18=f"{D32['n2_pa_empirical']['SoftLimiter']['snr18_ibo1']['diff_Chu4_minus_ZC1_WLDA'][0]:.2f}",
        p4_gain12=f"{D32['n2_pa_empirical']['Rapp_p4']['ibo1']['diff_Chu4_minus_ZC1_WLDA'][0]:.2f}",
        p4_icl12=f"{D32['n2_pa_empirical']['Rapp_p4']['ibo1']['diff_Chu4_minus_ZC1_ScramICL'][0]:.2f}",
        c1_tilenorm=f"{abs(c1d_k['2_TileNorm_ExactGain']['delta_from_prev_dB']):.2f}",
        c1_punc=f"{abs(c1d_k['4_TileNorm_AGC10bit_Punc4_ZF']['delta_from_prev_dB']):.2f}",
        c1_mmse_drop=f"{abs(c1d_k['5_TileNorm_AGC10bit_Punc4_MMSE']['delta_from_prev_dB']):.2f}",
        c1_whole_zf=f"{c1d_k['WholeImg_AGC10bit_Punc4_ZF']['psnr'][0]:.2f}",
        c1_whole_mmse=f"{c1d_k['WholeImg_AGC10bit_Punc4_LMMSE']['psnr'][0]:.2f}",
        c1_whole_ours=f"{c1d_k['WholeImg_Ours_Det']['psnr'][0]:.2f}",
        c1_off_loss=f"{c1d_k['0_Official_WholeImg_Direct']['psnr'][0] - c1d_k['5_TileNorm_AGC10bit_Punc4_MMSE']['psnr'][0]:.2f}",
        ramp_ofdm=f"{D32['n4_ofdm_table']['OFDM_Rapp']['Ramp4_WLDA'][0]:.2f}",
        perc_c2_cost=f"{row('C2', W)[0] - row('C2', P)[0]:.2f}",
        irr_drop_abs=f"{abs(D['empirical_checks']['WLDA_IRR24_minus_IRR20'][0]):.3f}",
        irr_lo=f"{D['empirical_checks']['WLDA_IRR24_minus_IRR20'][5]:.3f}",
        irr_hi=f"{D['empirical_checks']['WLDA_IRR24_minus_IRR20'][6]:.3f}",
        irr32_old=f"{irr_s['IRR32']['V31_Ours_Det'][0]:.2f}",
        irr32_js=f"{irr_s['IRR32']['N6_JS_Smooth_Ours'][0]:.2f}",
        irr32_h=f"{irr_s['IRR32']['Chu_ICL'][0]:.2f}",
        irr36_js_gain=f"{irr_s['IRR36']['diff_JSSmooth_minus_ChuICL'][0]:.2f}",
        js_c2=f"{D32['core_v32'][K]['C2']['N6_Chu4_JS_WLDA'][0][0]:.2f}",
        js_c4=f"{D32['core_v32'][K]['C4']['N6_Chu4_JS_WLDA'][0][0]:.2f}",
        js_c5=f"{D32['core_v32'][K]['C5']['N6_Chu4_JS_WLDA'][0][0]:.2f}",
        ao_c2=f"{D32['core_v32'][K]['C2']['N7_Anchor_Only_Trained'][0][0]:.2f}",
        taskgain=f"{row('C2', P, 5, E)[0] - row('C2', W, 5, E)[0]:.2f}",
        tgenie_c2_diff=f"{row('C2', W)[0] - row('C2', 'Tuned_genie')[0]:.2f}",
        tgenie_c4_gap=f"{row('C4', 'Tuned_genie')[0] - row('C4', W)[0]:.2f}",
        tgenie_c5_gap=f"{row('C5', 'Tuned_genie')[0] - row('C5', W)[0]:.2f}",
        bch_c5=f"{D['agc'][K]['C5']['BCH_soft']['psnr'][0]:.3f}",
        main_c5=f"{row('C5', W)[0]:.3f}",
        clip_c2_det=f"{row('C2', W, 5, CO)[0]:.5f}",
        clip_c2_perc=f"{row('C2', P, 5, CO)[0]:.5f}",
    )
    for key, c, tag in [
        ("official", "C1", O), ("known", "C2", KN), ("bpg", "C2", B),
        ("offc3", "C3", "Official_LMMSE"), ("genie", "C1", "Official_genie"),
        ("offl", "C1", "Official_LMMSE"), ("sc", "C2", W), ("cp", "C2", P),
        ("saleh0", "Saleh0", W), ("saleh6", "Saleh6", W),
        ("s4", "stale4", W), ("s16", "stale16", W),
        ("k64", "C2_k64_R4", W), ("k96", "C2_k96_R4", W),
    ]:
        a[key] = f"{row(c, tag)[0]:.2f}"
    for key, tag in [("vgg0", W), ("vgg1", P), ("vggB", B), ("vggN", NC), ("vggH", HD)]:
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
    assert len(bib) == len(set(bib)) == 48 and set(bib) == cites, set(bib) ^ cites
    assert len(re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)[1].split()) < 200
    assert tex.count(r"\begin{table") == 7 and tex.count(r"\includegraphics") == 7
    assert "`" not in tex and "**" not in tex and "\t" not in tex
    leaked = C_CODE_RE.findall(tex)
    assert not leaked, f"Bare C1..C5 code name leaked into manuscript: {leaked}"
    for banned in ("V3.1", "V3.2", "legacy=False", "FastWLDABussgang", "run_step2", "wlda_bussgang",
                   "BCH_soft", "BCH_hard", "Ours-Det", "Ours-Perc", "Ours-ZC", "JS-Smooth", "Hua-ICL", "Chu-ICL", "Subband-LMMSE"):
        assert banned not in tex, f"Disallowed label leaked into manuscript: {banned}"
    return tex


def build_supplement():
    data = {**supp_tables(), **values()}
    stex = re.sub(r"@(\w+)@", lambda m: data[m[1]], SUPP_TEMPLATE.read_text())
    assert "`" not in stex and "**" not in stex and "\t" not in stex
    leaked_s = C_CODE_RE.findall(stex)
    assert not leaked_s, f"Bare C1..C5 code name leaked into supplement: {leaked_s}"
    for banned in ("BCH_soft", "BCH_hard", "Ours-Det", "Ours-Perc", "Ours-ZC", "JS-Smooth", "Hua-ICL", "Chu-ICL", "Subband-LMMSE"):
        assert banned not in stex, f"Disallowed label leaked into supplement: {banned}"
    return stex


if __name__ == "__main__":
    TEX.write_text(build_manuscript())
    SUPP_TEX.write_text(build_supplement())
    print("Wrote:", TEX, SUPP_TEX)
