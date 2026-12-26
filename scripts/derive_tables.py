#!/usr/bin/env python3
"""Build the seven IEEEtran tables and numerical prose macros from results."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "paper" / "tables"
BUDGETS = (1024, 2048, 4096, 8192, 16384)
SNRS = (0, 4, 8, 12)
COCO_SNRS = SNRS[:3]
R3_KEYS = ("B_2048_g8_r64", "B_8192_g16_r64")
NFE = (0, 1, 2, 4, 6, 10)
TAU = (0., .2, .4, .6, .85, 1.)
BPG, SD, SWIN = "BPG_5GNR_LinkAdapted", "SD_VAE_EigenJSCC", "Official_SwinJSCC"
PCA, NF = "RAE_16x16_PCA_Wiener", "Kronecker_NoFlow"
DET, STOCH, AUTO = "AnisoBridge_Det", "AnisoBridge_Stoch", "AnisoBridge_Auto"
RECT = "Rectangular_Train4K_Auto"
STAIR_NF = "Staircase_NoFlow"
ZERO_SHOT = "Staircase_Train4K_ZeroShot_Auto"
STAIR = "Staircase_AnisoBridge_Auto"
STAIR_NAME = r"\textbf{Ours Staircase Auto (Train10K)}"
RADIO_SETS = ("Ext200_first100", "Kodak24")
CLEAN = "Clean_RAE_Ceiling"
ISO = "Proposed_SpatialSpectral_CondCovAlignFlow"
REPAINT = "Falsified_Uncond_CovAlign_RePaint"
ADD_NF, ADD_DET = "SpatialSpectral_Utility_NoFlow", "AnisoBridge_Determ"
ZD, PIX, RET = "zd_cls1000_top1", "pix_cls1000_top1", "zd_ret_top1"
QUALITY = ("psnr", "lpips", "dists", "dino_cls")
METHODS = {
    BPG: "BPG + 5G NR LDPC", SD: "SD-VAE EigenJSCC",
    SWIN: r"Official SwinJSCC (SA\&RA)", PCA: r"RAE $16\times16$ PCA",
    NF: "Kronecker No-Flow", DET: "Ours AnisoBridge-Det",
    STOCH: "Ours AnisoBridge-Stoch", AUTO: r"\textbf{Ours Auto Policy}",
}
TDLC = {
    "RAE_16x16_PCA_EstCSI_Naive": r"RAE $16\times16$ PCA, naive",
    "Kronecker_NoFlow_EstCSI_Aware": "Kronecker No-Flow, CSI-aware",
    "Ours_AnisoBridge_EstCSI_Naive": r"AnisoBridge, naive ($\sigma_e^2=0$)",
    "Ours_AnisoBridge_EstCSI_Aware": r"\textbf{AnisoBridge, aware ($\widetilde{\Gamma}$)}",
    "Oracle_Ours_AnisoBridge_PerfectCSI": "AnisoBridge, perfect-CSI oracle",
}
PATH_A, PATH_B, SWIN_RX = "rx_path_a", "rx_path_b_nfe6", "swinjscc_decode_and_classify"
MS, PEAK = "mean_ms_per_image", "peak_allocated_GiB"


def load_results():
    names = (
        "spatial_spectral_phase", "rectangular_anisobridge", "cross_paradigm_and_coco100",
        "rdp_tdlc_and_latency", "staircase_and_highdoppler",
    )
    return tuple(json.loads((RES / f"{name}.json").read_text()) for name in names)


def condition(cross, dataset, b, snr=4):
    exp = "R2" if dataset == "coco100" else "R1"
    return cross[exp][dataset]["conditions"][f"B_{b}_{snr}dB"]


def staircase(stair, dataset, b, snr=4):
    return stair["R6"][dataset]["conditions"][f"B_{b}_{snr}dB"]


def high_doppler(stair, dataset, nr, snr):
    return stair["R7"][dataset][f"Nt1_Nr{nr}"][f"{snr}dB"]


def phase(master, add, b):
    entry = master["exp_p2a_spatial_spectral_crossover_4dB"][f"B_{b}"]
    g, r = entry["selected_g_r"]
    return entry, add["ext200"][f"B_{b}_g{g}_r{r}"]


def grids(entry):
    for g in (4, 8, 16):
        r = 2 * entry["complex_symbols"] // (g * g)
        key = f"RAE_Grid{g}x{g}_r{r}_NoFlow"
        if key in entry["arms"]:
            yield g, r, entry["arms"][key]


def mean(metrics, key):
    value = metrics[key]
    return value["mean"] if isinstance(value, dict) else value


def fmt(metrics, key):
    x = mean(metrics, key)
    if key in (ZD, PIX, RET):
        return f"{100*x:.1f}"
    return f"{x:.2f}" if key == "psnr" else f"{x:.3f}"


def cells(metrics, keys):
    return [fmt(metrics, k) for k in keys]


def row(*items):
    return " & ".join(map(str, items)) + r" \\"


def header(*items):
    return row(*(r"\textbf{" + item + "}" for item in items))


def span(n, title):
    return rf"\multicolumn{{{n}}}{{c}}{{\textbf{{{title}}}}}"


def table(label, caption, columns, lines, single=False, second_block=None, spacing=4.0, single_width=1.0):
    env = "table" if single else "table*"
    width = (r"\ifCLASSOPTIONonecolumn 0.47\textwidth\else\columnwidth\fi"
             if single else rf"\ifCLASSOPTIONonecolumn {single_width}\textwidth\else\textwidth\fi")

    def block(spec, rows):
        return [r"\resizebox{" + width + r"}{!}{%", rf"\begin{{tabular}}{{{spec}}}",
                r"\toprule", *rows, r"\bottomrule", r"\end{tabular}%", "}"]

    return "\n".join([
        rf"\begin{{{env}}}[!t]", r"\centering", rf"\caption{{{caption}}}",
        rf"\label{{tab:{label}}}", rf"\setlength{{\tabcolsep}}{{{spacing}pt}}",
        r"\ifCLASSOPTIONonecolumn\else\renewcommand{\arraystretch}{1.05}\fi", r"\linespread{1}\footnotesize",
        *block(columns, lines),
        *([r"\par\smallskip", *block(*second_block)] if second_block else []),
        rf"\end{{{env}}}", ""
    ])


def main_table(master, add):
    lines = [header(r"$B_{\rm sym}$", "Receiver", r"$g\times g\times r$", "ZD Ret.",
                    "ZD Top-1", "LPIPS", "DINOv2", "Dec. Top-1", r"$\Delta$LPIPS [95\% CI]")]
    for b in BUDGETS:
        entry, sweep = phase(master, add, b)
        g, r = entry["selected_g_r"]
        arms, bridge = entry["arms"], sweep["4dB"]
        lines.append(r"\midrule")

        def fmt_ci(val):
            return f"{val:+.4f}" if 0 < abs(val) < 0.001 else f"{val:+.3f}"

        def record(name, grid, m, ci=None):
            delta = "--" if ci is None else (
                f"${ci['mean']:+.3f}\\;[{fmt_ci(ci['ci95_low'])},{fmt_ci(ci['ci95_high'])}]$")
            lines.append(row(b, name, grid, *cells(m, (RET, ZD, "lpips", "dino_cls", PIX)), delta))

        record("RAE PCA", rf"$16\times16\times{b//128}$", arms["RAE_16x16_ChannelOnly_PCA"])
        for size, rank, m in grids(entry):
            record("Kronecker No-Flow", rf"${size}\times{size}\times{rank}$", m)
        grid = rf"${g}\times{g}\times{r}$"
        record("Isotropic Cond-Flow", grid, arms[ISO], entry["delta_vs_16x16_pca_lpips"])
        record("PCA (bridge run)", rf"$16\times16\times{b//128}$", bridge[PCA])
        record("AnisoBridge-Det", grid, bridge[ADD_DET])
        record("AnisoBridge-Stoch", grid, bridge[STOCH], bridge["delta_stoch_vs_pca16"]["lpips"])
    return table("spatial_spectral_main",
        r"Kronecker Spatial--Spectral Phase Transition and Generative Reconstruction Ablations on Ext200 at 4 dB. "
        r"Zero-Decode (ZD) 200-Way Retrieval and 1000-Class Top-1 Before and After Decoding Are Percentages. "
        r"Grid and Isotropic-Flow Rows Use the Train6K Probe; Bridge Rows Use the Train4K Probe "
        r"(Rectangular Benchmark Rows Use a Seeded Train4K Refit). "
        r"Paired Bootstrap Intervals Compare LPIPS With the Same Run's $16\times16$ PCA.", "rlccccccc", lines, spacing=7.0, single_width=0.90)


def cross_table(d, stair):
    names = ("PSNR", "LPIPS", "DISTS", "DINOv2")
    lines = [row("", "", span(6, "Ext200"), span(4, "Kodak24")),
             r"\cmidrule(lr){3-8}\cmidrule(lr){9-12}",
             header(r"$B_{\rm sym}$", "Method", *names, "ZD", "Dec.", *names)]
    for b in BUDGETS[:-1]:
        ext, kod = [condition(d, ds, b) for ds in ("ext200", "kodak24")]
        lines.append(r"\midrule")
        for key, name in METHODS.items():
            if key == SWIN:
                rate = "native" if ext["swin_native_rate"] else "nested"
                name += f", $C={ext['swin_k_ch']}$ {rate}"
            x = ext["arms"][key]
            lines.append(row(b, name, *cells(x, QUALITY), fmt(x, ZD) if key in (PCA, NF, DET, STOCH, AUTO) else "--",
                             fmt(x, PIX), *cells(kod["arms"][key], QUALITY)))
        x, y = (staircase(stair, ds, b)["arms"][STAIR] for ds in ("Ext200", "Kodak24"))
        lines.append(row(b, STAIR_NAME, *cells(x, (*QUALITY, ZD, PIX)), *cells(y, QUALITY)))
    return table("cross_paradigm",
        r"Cross-Paradigm Comparison Under Matched Complex-Symbol Budgets at 4 dB. PSNR in dB. "
        r"Ext200 Zero-Decode and Decoded 1000-Class Top-1 in \%. Kodak24 Has No Class Labels. "
        r"At 1024 / 2048 Symbols, Rectangular Auto Uses $\tau=0.85/0.85$ and Staircase Auto "
        r"Uses $0.85/0.40$. Both Use $\tau=0$ at Higher Budgets.",
        "rl" + "c"*10, lines, spacing=4.6, single_width=0.94)


def sweep_table(d, stair):
    lines = [header("Method ($B_{\\rm sym}=4096$)", *[f"{s} dB" for s in SNRS]), r"\midrule"]
    for key, name in METHODS.items():
        for ds, short in (("ext200", "E"), ("kodak24", "K")):
            lines.append(row(f"{name} ({short})", *(
                " / ".join(cells(condition(d, ds, 4096, s)["arms"][key], QUALITY)) for s in SNRS)))
    lines.append(row(STAIR_NAME + " (E)", *(
        " / ".join(cells(staircase(stair, "Ext200", 4096, s)["arms"][STAIR], QUALITY)) for s in SNRS)))
    kodak = staircase(stair, "Kodak24", 4096)["arms"][STAIR]
    lines.append(row(STAIR_NAME + " (K)", "--", " / ".join(cells(kodak, QUALITY)), "--", "--"))
    for b in (1024, 4096):
        lines += [r"\midrule", header(f"COCO100, $B={b}$", "0 dB", "4 dB", "8 dB", "CLIP-T (0 / 4 / 8 dB)"),
                  r"\midrule"]
        for key, name in [*METHODS.items(), (CLEAN, "Clean RAE ceiling")]:
            if key == SD:
                continue
            series = [condition(d, "coco100", b, s)["arms"][key] for s in COCO_SNRS]
            lines.append(row(name, *(" / ".join(cells(m, QUALITY)) for m in series),
                             " / ".join(fmt(m, "clip_t") for m in series)))
        coco = staircase(stair, "COCO100", b)["arms"][STAIR]
        lines.append(row(STAIR_NAME, "--", " / ".join(cells(coco, QUALITY)), "--",
                         "-- / " + fmt(coco, "clip_t") + " / --"))
    return table("snr_and_kodak_coco",
        r"SNR Sweep on Ext200 (E) and Kodak24 (K) at $B_{\rm sym}=4096$ (CBR 0.0208), and Multi-Object "
        r"COCO100 ($256\times256$) Transfer. SNR Cells Give PSNR (dB) / LPIPS / DISTS / DINOv2. "
        r"CLIP-T Uses Human Captions Without a Reference Image. Dashes Indicate Untested SNRs.", "lcccc", lines)


def rdp_table(d):
    lines = [row("", span(2, r"$2048\ (8\times8\times64)$"), span(2, r"$8192\ (16\times16\times64)$")),
             header(r"$\tau_{\rm noise}$", "Ext200", "Kodak24", "Ext200", "Kodak24"), r"\midrule"]
    for t in TAU:
        lines.append(row(f"{t:.2f}", *(" / ".join(cells(d["R3-A"][k][ds]["metrics"][f"{t:.2f}"], QUALITY[:2]))
                                       for k in R3_KEYS for ds in ("Ext200", "Kodak24"))))
    lines += [r"\midrule", header("NFE", "PSNR", "LPIPS", "PSNR", "LPIPS"), r"\midrule"]
    for n in NFE:
        lines.append(row(n, *(v for k in R3_KEYS for v in cells(d["R3-B"][k]["metrics"][str(n)], QUALITY[:2]))))
    return table("rdp_and_nfe",
        r"Receiver Stochasticity With Zero Extra Symbols at 4 dB (Six Steps, PSNR in dB / LPIPS) "
        r"and Ext200 NFE Sweep at $\tau_{\rm noise}=0.85$ ($B_{\rm sym}=2048$) and $0$ ($B_{\rm sym}=8192$).",
        "ccccc", lines, True)


def tdlc_table(d):
    lines = [header("Receiver", *[f"{s} dB" for s in SNRS])]
    for ds in RADIO_SETS:
        for nr, mode in enumerate(("SISO", "SIMO"), 1):
            title = ds.replace("_", r"\_") + rf", {mode} ($N_r={nr}$)"
            lines += [r"\midrule", row(span(5, title))]
            for key, name in TDLC.items():
                lines.append(row(name, *(" / ".join(cells(d[ds][f"Nt1_Nr{nr}"][f"{s}dB"]["metrics"][key], QUALITY))
                                         for s in SNRS)))
    return table("tdlc_ofdm",
        r"TDL-C NLOS OFDM Evaluation (300 ns, 60 km/h, $B_{\rm sym}=4096$, 29 PRBs, Type-1 Comb-2 DMRS With "
        r"14.29\% Reserved-Symbol Overhead and 7.14\% Active Pilot REs, $\mathrm{CBR}_{\rm data}=0.0208$, "
        r"$\mathrm{CBR}_{\rm eff}=0.0248$). Estimated CSI Unless Marked Oracle. "
        r"PSNR (dB) / LPIPS / DISTS / DINOv2.", "lcccc", lines)


def latency_table(d):
    lines = [row("Operator", span(2, "ms/image"), span(2, "Peak GiB")),
             header("Batch size", "1", "16", "1", "16"), r"\midrule"]
    operators = {
        "tx_rae_encode": "TX RAE encode", "tx_dct_eigen": "TX Kronecker",
        PATH_A: "RX A, zero-decoder", "rx_rae_vit_decode": "RX RAE ViT decode",
        **{f"rx_bridge_nfe{n}": f"Bridge only, NFE {n}" for n in (2, 4, 6)},
        **{f"rx_path_b_nfe{n}": f"RX B, NFE {n} + ViT" for n in (2, 4, 6)},
        "swinjscc_decode": "SwinJSCC decode", "convnext_tiny_cls1000": "ConvNeXt-Tiny",
        SWIN_RX: "SwinJSCC + ConvNeXt-Tiny",
    }
    for key, name in operators.items():
        lines.append(row(name, *(f"{d[bs][key][metric]:.{digits}f}" for metric, digits in ((MS, 4), (PEAK, 2))
                                 for bs in ("bs_1", "bs_16"))))
    return table("latency_vram",
        r"Synchronized Mean Latency and Peak Allocated GPU Memory Including Resident Tensors on NVIDIA A800 "
        r"($B_{\rm sym}=4096$, 4 dB). Path B Includes ViT Decoding.", "lcccc", lines, True)


def interval(stats, digits=3):
    return f"$[{stats['ci95_low']:.{digits}f},{stats['ci95_high']:.{digits}f}]$"


def staircase_table(stair):
    top = [row(span(14, "A. Single-stream Rayleigh reception at 4 dB")),
           row("", "", span(7, "Ext200"), span(5, "Kodak24")),
           r"\cmidrule(lr){3-9}\cmidrule(lr){10-14}",
           header(r"$B_{\rm sym}$", "Receiver", "Ret.", "ZD", "IoU", "LPIPS", "DISTS", "Dec.",
                  r"$\Delta$LPIPS CI", "Ret.", "IoU", "LPIPS", "DISTS", r"$\Delta$LPIPS CI")]
    def results(run, key, labeled):
        keys = ((RET, ZD, "zd_seg_iou", "lpips", "dists", PIX) if labeled
                else (RET, "zd_seg_iou", "lpips", "dists"))
        ci = "--" if key == STAIR else interval(run["paired_auto_minus_arm"][key]["lpips"])
        return [*cells(run["arms"][key], keys), ci]

    zd_intervals = []
    for b in BUDGETS[:-1]:
        ext, kod = (staircase(stair, ds, b) for ds in ("Ext200", "Kodak24"))
        zd = ext["paired_auto_minus_arm"][RECT][ZD]
        zd_intervals.append(f"$[{100*zd['ci95_low']:.1f},{100*zd['ci95_high']:.1f}]$")
        top.append(r"\midrule")
        for key, name in [(RECT, "Rectangular Auto (Train4K)"), (STAIR_NF, "Staircase No-Flow"),
                          (ZERO_SHOT, "Zero-shot Staircase"), (STAIR, r"\textbf{Tuned Staircase Auto (Train10K)}")]:
            top.append(row(b, name, *results(ext, key, True), *results(kod, key, False)))

    top.extend([r"\midrule", row(r"\multicolumn{14}{l}{Paired 95\% CIs for the Ext200 ZD gain over "
                                  r"rectangular Auto (percentage points) in budget order are "
                                  + ", ".join(zd_intervals) + ".}")])
    radio = stair["R7"]["protocol"]
    bottom = [row(span(11, rf"B. 3GPP TDL-C OFDM at {radio['velocity_kmh']} km/h "
                       rf"($f_D={radio['doppler_hz']:g}$ Hz), {radio['B_sym']} symbols, "
                       rf"{radio['n_prb']} PRBs, one DMRS symbol")),
              row("", "", "", span(2, "CSI error"), span(3, "Active coefficient NMSE"),
                  span(3, "Decoded LPIPS")),
              r"\cmidrule(lr){4-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
              header("Set", "Link", "dB", r"$\sigma_e^2$", "MSE",
                     *(["Naive", "Aware", r"$\Delta$ [95\% CI]"] * 2))]
    for ds in RADIO_SETS:
        for nr, mode in enumerate(("SISO", "SIMO"), 1):
            bottom.append(r"\midrule")
            for s in SNRS:
                run = high_doppler(stair, ds, nr, s)
                values = []
                for metric in ("active_nmse", "lpips"):
                    diff = run["paired_aware_minus_naive"][metric]
                    values.extend(f"{mean(run['arms'][k], metric):.4f}" for k in ("Naive", "Aware"))
                    values.append(f"${diff['mean']:+.4f}$ " + interval(diff, 4))
                bottom.append(row(ds.replace("_", r"\_"), rf"{mode} ($N_r={nr}$)", s,
                                  fmt(run, "predicted_sigma_e2"), fmt(run, "empirical_csi_mse"), *values))
    return table("staircase_and_highdoppler",
        r"Staircase Ablations and Pilot-Limited Reception. A. Retrieval, Zero-Decode and Decoded Top-1 in \%. "
        r"IoU Uses Clean Token Masks. Paired 95\% LPIPS CIs Compare Train10K AnisoBridge Minus Each Row. "
        r"Zero-Shot Uses the Train4K Bridge With Train10K Moments and Probe. "
        rf"B. {100*radio['reserved_overhead']:.2f}\% Reserved, {100*radio['active_pilot_fraction']:.2f}\% Active Pilot REs, "
        rf"$\mathrm{{CBR}}_{{\rm data}}={radio['CBR_data']:.4f}$, $\mathrm{{CBR}}_{{\rm eff}}={radio['CBR_eff']:.4f}$. "
        r"CSI Error Is Predicted and Empirical. Paired Differences Are Aware Minus Naive.",
        "rl" + "c"*12, top, second_block=("llr" + "c"*8, bottom), single_width=0.96)


def macros(master, add, d, radio, stair):
    one, four = [condition(d, "ext200", b)["arms"] for b in (1024, 4096)]
    coco1, coco4 = [condition(d, "coco100", b)["arms"] for b in (1024, 4096)]
    tdl = radio["R4"]["Ext200_first100"]["Nt1_Nr1"]["8dB"]["metrics"]
    bs1 = radio["R5"]["bs_1"]
    grid4 = next(m for g, _, m in grids(phase(master, add, 4096)[0]) if g == 4)
    aniso = d["spectrum_stats"]["aniso_ratio_q99_q01"]
    values = {
        "AnisoRatio": f"{aniso:.1f}",
        "ZDCeil": fmt(master["clean_rae_ceiling_ext200"], ZD),
        "ZDFourK": fmt(grid4, ZD),
        "ZDPCAFourK": fmt(phase(master, add, 4096)[0]["arms"]["RAE_16x16_ChannelOnly_PCA"], ZD),
        "LPIPSOneKStoch": fmt(one[STOCH], "lpips"),
        "LPIPSOneKSDVAE": fmt(one[SD], "lpips"),
        "LPIPSOneKPCA": fmt(one[PCA], "lpips"),
        "CocoOneKOursCLIPT": fmt(coco1[AUTO], "clip_t"),
        "CocoOneKBPGCLIPT": fmt(coco1[BPG], "clip_t"),
        "CocoFourKOursCLIPT": fmt(coco4[AUTO], "clip_t"),
        "TDLCNaiveEightLPIPS": fmt(tdl["Ours_AnisoBridge_EstCSI_Naive"], "lpips"),
        "TDLCAwareEightLPIPS": fmt(tdl["Ours_AnisoBridge_EstCSI_Aware"], "lpips"),
        "PathAMs": f"{bs1[PATH_A][MS]:.4f}", "PathBSixMs": f"{bs1[PATH_B][MS]:.3f}",
        "SwinClsMs": f"{bs1[SWIN_RX][MS]:.3f}",
        "PeakVRAMGiB": f"{max(op[PEAK] for bs in ('bs_1','bs_16') for op in radio['R5'][bs].values()):.2f}",
    }
    for prefix, key in (("Swin", SWIN), ("Ours", AUTO)):
        for suffix, metric in (("LPIPS", "lpips"), ("PSNR", "psnr"), ("PixTop", PIX)):
            values[prefix + "FourK" + suffix] = fmt(four[key], metric)
    for b, label in zip(BUDGETS[:-1], ("OneK", "TwoK", "FourK", "EightK")):
        arm = staircase(stair, "Ext200", b)["arms"][STAIR]
        for suffix, key in (("ZD", ZD), ("LPIPS", "lpips"), ("PixTop", PIX)):
            values["Stair" + label + suffix] = fmt(arm, key)
    for b, label in ((1024, "OneK"), (4096, "FourK")):
        values["StairCoco" + label] = fmt(staircase(stair, "COCO100", b)["arms"][STAIR], "clip_t")
    for ds, label in zip(RADIO_SETS, ("Ext", "Kodak")):
        siso = high_doppler(stair, ds, 1, 12)["arms"]
        for name in ("Naive", "Aware"):
            values["Doppler" + label + name + "NMSE"] = fmt(siso[name], "active_nmse")
    comparisons = [high_doppler(stair, ds, nr, s)["paired_aware_minus_naive"]["active_nmse"]
                   for ds in RADIO_SETS for nr in (1, 2) for s in SNRS]
    wins = sum(m["ci95_high"] < 0 for m in comparisons)
    values["DopplerWins"] = f"{wins}/{len(comparisons)}"
    return "".join(rf"\newcommand{{\PII{k}}}{{{v}}}" + "\n" for k, v in values.items())


def render_tables():
    master, add, d, radio, stair = load_results()
    return {
        "tab1_spatial_spectral_main": main_table(master, add),
        "tab2_cross_paradigm": cross_table(d, stair),
        "tab3_snr_and_kodak_coco": sweep_table(d, stair),
        "tab4_rdp_and_nfe": rdp_table(radio["R3"]),
        "tab5_tdlc_ofdm": tdlc_table(radio["R4"]),
        "tab6_latency_vram": latency_table(radio["R5"]),
        "tab7_staircase_and_highdoppler": staircase_table(stair),
        "metrics_macros": macros(master, add, d, radio, stair),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify existing bytes without writing")
    parser.add_argument("--out", type=Path, default=OUT, help="Output directory")
    args = parser.parse_args()
    if not args.check:
        args.out.mkdir(exist_ok=True, parents=True)
    files = render_tables()
    for stem, content in files.items():
        path = args.out / f"{stem}.tex"
        expected = content.encode("utf-8")
        if args.check:
            if not path.exists() or path.read_bytes() != expected:
                raise SystemExit(f"Table mismatch in {path}")
        else:
            path.write_bytes(expected)
    print(f"{'Verified' if args.check else 'Generated'} {len(files)} LaTeX files")


if __name__ == "__main__":
    main()
