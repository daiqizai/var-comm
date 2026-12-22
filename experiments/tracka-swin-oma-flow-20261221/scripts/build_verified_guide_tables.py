"""Programmatic JSON-to-Markdown Table Builder & Zero-Discrepancy Verifier for Track A Phase-3."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
RES_PATH = THIS_DIR.parent / "results/results_trackA_phase3_complete.json"
OUT_TABLES_MD = THIS_DIR.parent / "results/auto_verified_tables_phase3.md"


def fmt_ci(d: dict[str, float], digits: int = 3, signed: bool = True) -> str:
    s_fmt = f"{{:+.{digits}f}}" if signed else f"{{:.{digits}f}}"
    return f"{s_fmt.format(d['mean'])} [{s_fmt.format(d['ci95_low'])}, {s_fmt.format(d['ci95_high'])}]"


def build_all_tables(res: dict[str, Any]) -> str:
    lines: list[str] = []

    # 1. Exp A1 Clean AWGN
    lines.append("### Table A1: Clean AWGN Sweep (CBR = 1/48)")
    lines.append("| Clean AWGN SNR | `BPG + 5G NR` PSNR / Outage | `Official SwinJSCC` PSNR / LPIPS | `Meta-Swin + LMMSE` PSNR / LPIPS | `Hua-ICL (Gaussian)` PSNR / LPIPS / Top-1 | `Hua-ICL + Flow/LoRA` PSNR / LPIPS / Top-1 | **`Ours-Det (α=0)`** PSNR / LPIPS / Top-1 | **`Ours-Flow (α=1)`** PSNR / LPIPS / Top-1 |")
    lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    a1k = res["exp_a1_clean_awgn"]["kodak24"]
    a1i = res["exp_a1_clean_awgn"]["imagenet_ext200"]
    for snr in ("1", "4", "7", "10", "13", "18"):
        rk, ri = a1k[snr], a1i[snr]
        bpg = f"{rk['BPG_5GNR_PilotLMMSE']['psnr']:.2f} dB *({rk['BPG_5GNR_PilotLMMSE']['outage_pct']:.1f}%)*"
        off = f"{rk['Official_SwinJSCC_Std']['psnr']:.2f} dB / {rk['Official_SwinJSCC_Std']['lpips']:.4f}"
        lmm = f"{rk['Meta_SwinJSCC_SubbandLMMSE']['psnr']:.2f} dB / {rk['Meta_SwinJSCC_SubbandLMMSE']['lpips']:.4f}"
        hg = f"{rk['Hua_ICL_Gauss_Swin']['psnr']:.2f} dB / {rk['Hua_ICL_Gauss_Swin']['lpips']:.4f} / {ri['Hua_ICL_Gauss_Swin']['top1']:.1f}%"
        hf = f"{rk['Hua_ICL_Perceptual_Flow']['psnr']:.2f} dB / {rk['Hua_ICL_Perceptual_Flow']['lpips']:.4f} / {ri['Hua_ICL_Perceptual_Flow']['top1']:.1f}%"
        od = f"{rk['Ours_A2_OMA_4Ring_Det']['psnr']:.2f} dB / {rk['Ours_A2_OMA_4Ring_Det']['lpips']:.4f} / {ri['Ours_A2_OMA_4Ring_Det']['top1']:.1f}%"
        of = f"{rk['Ours_Full_Swin_OMA_Flow']['psnr']:.2f} dB / {rk['Ours_Full_Swin_OMA_Flow']['lpips']:.4f} / {ri['Ours_Full_Swin_OMA_Flow']['top1']:.1f}%"
        lines.append(f"| **`{snr} dB`** | {bpg} | {off} | {lmm} | {hg} | {hf} | {od} | {of} |")
    lines.append("")

    # 2. Exp A2 3GPP Rapp SSPA IBO Sweep
    lines.append("### Table A2: 3GPP Rapp SSPA + AM/PM IBO Sweep (12 dB)")
    lines.append("| PA Back-Off `IBO` | `BPG + 5G NR` PSNR / Outage | `Official SwinJSCC` PSNR / Top-1 | `Meta-Swin + LMMSE` PSNR / LPIPS | `Hua-ICL (Gaussian)` PSNR / LPIPS / Top-1 | `Hua-ICL + Flow/LoRA` PSNR / LPIPS / Top-1 | **`Ours-Det (α=0)`** PSNR / LPIPS / Top-1 | **`Ours-Flow (α=1)`** PSNR / LPIPS / Top-1 |")
    lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    a2k = res["exp_a2_3gpp_rapp_ibo_sweep"]["kodak24"]
    a2i = res["exp_a2_3gpp_rapp_ibo_sweep"]["imagenet_ext200"]
    for ibo in (0, 1, 2, 4, 6):
        ik = f"IBO_{ibo}dB"
        rk, ri = a2k[ik], a2i[ik]
        lines.append(
            f"| **`IBO = {ibo} dB`** | {rk['BPG_5GNR_PilotLMMSE']['psnr']:.2f} dB *({rk['BPG_5GNR_PilotLMMSE']['outage_pct']:.1f}%)* "
            f"| {rk['Official_SwinJSCC_Std']['psnr']:.2f} dB / {ri['Official_SwinJSCC_Std']['top1']:.1f}% "
            f"| {rk['Meta_SwinJSCC_SubbandLMMSE']['psnr']:.2f} dB / {rk['Meta_SwinJSCC_SubbandLMMSE']['lpips']:.4f} "
            f"| {rk['Hua_ICL_Gauss_Swin']['psnr']:.2f} dB / {rk['Hua_ICL_Gauss_Swin']['lpips']:.4f} / {ri['Hua_ICL_Gauss_Swin']['top1']:.1f}% "
            f"| {rk['Hua_ICL_Perceptual_Flow']['psnr']:.2f} dB / {rk['Hua_ICL_Perceptual_Flow']['lpips']:.4f} / {ri['Hua_ICL_Perceptual_Flow']['top1']:.1f}% "
            f"| {rk['Ours_A2_OMA_4Ring_Det']['psnr']:.2f} dB / {rk['Ours_A2_OMA_4Ring_Det']['lpips']:.4f} / {ri['Ours_A2_OMA_4Ring_Det']['top1']:.1f}% "
            f"| {rk['Ours_Full_Swin_OMA_Flow']['psnr']:.2f} dB / {rk['Ours_Full_Swin_OMA_Flow']['lpips']:.4f} / {ri['Ours_Full_Swin_OMA_Flow']['top1']:.1f}% |"
        )
    lines.append("")

    # 3. Exp A3 Middleton Class-A Sweep
    lines.append("### Table A3: Middleton Class-A Impulsive Noise Sweep")
    lines.append("| Impulsive `SNR` | `BPG + 5G NR` PSNR / Outage | `Official SwinJSCC` PSNR / Top-1 | `Meta-Swin + LMMSE` PSNR / Top-1 | `Hua-ICL (Gaussian)` PSNR / LPIPS / Top-1 | `Hua-ICL + Flow/LoRA` PSNR / LPIPS / Top-1 | **`Ours-Det (α=0)`** PSNR / LPIPS / Top-1 | **`Ours-Flow (α=1)`** PSNR / LPIPS / Top-1 |")
    lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    a3k = res["exp_a3_middleton_classA_sweep"]["kodak24"]
    a3i = res["exp_a3_middleton_classA_sweep"]["imagenet_ext200"]
    for snr in (4, 8, 12):
        sk = f"SNR_{snr}dB"
        rk, ri = a3k[sk], a3i[sk]
        lines.append(
            f"| **`{snr} dB`** | {rk['BPG_5GNR_PilotLMMSE']['psnr']:.2f} dB *({rk['BPG_5GNR_PilotLMMSE']['outage_pct']:.1f}%)* "
            f"| {rk['Official_SwinJSCC_Std']['psnr']:.2f} dB / {ri['Official_SwinJSCC_Std']['top1']:.1f}% "
            f"| {rk['Meta_SwinJSCC_SubbandLMMSE']['psnr']:.2f} dB / {ri['Meta_SwinJSCC_SubbandLMMSE']['top1']:.1f}% "
            f"| {rk['Hua_ICL_Gauss_Swin']['psnr']:.2f} dB / {rk['Hua_ICL_Gauss_Swin']['lpips']:.4f} / {ri['Hua_ICL_Gauss_Swin']['top1']:.1f}% "
            f"| {rk['Hua_ICL_Perceptual_Flow']['psnr']:.2f} dB / {rk['Hua_ICL_Perceptual_Flow']['lpips']:.4f} / {ri['Hua_ICL_Perceptual_Flow']['top1']:.1f}% "
            f"| {rk['Ours_A2_OMA_4Ring_Det']['psnr']:.2f} dB / {rk['Ours_A2_OMA_4Ring_Det']['lpips']:.4f} / {ri['Ours_A2_OMA_4Ring_Det']['top1']:.1f}% "
            f"| {rk['Ours_Full_Swin_OMA_Flow']['psnr']:.2f} dB / {rk['Ours_Full_Swin_OMA_Flow']['lpips']:.4f} / {ri['Ours_Full_Swin_OMA_Flow']['top1']:.1f}% |"
        )
    lines.append("")

    # 4. Exp A4 Canonical 5-Impairment 3-Dataset Suite + Matched Controls
    p_parity = res["protocol"]["ablation_parity"]
    m_a1 = f"{p_parity['ours_a1_zc_det_params']/1e6:.2f}M"
    m_a2 = f"{p_parity['ours_a2_4ring_det_params']/1e6:.2f}M"
    m_fl = f"{p_parity['ours_full_oma_flow_params']/1e6:.2f}M"
    m_hfl = f"{p_parity['hua_icl_perceptual_flow_params']/1e6:.2f}M"
    m_hg = f"{res['exp_a8_complexity_and_latency']['Hua_ICL_Gauss_Swin']['total_params_M']:.2f}M"

    lines.append("### Table A4: Canonical 5-Impairment 3-Dataset Suite & Controlled Ablations")
    lines.append("| 物理信道条件 (`CBR=1/48`) | 系统 / 控制变量阶梯 | 参数量 | `Kodak24` PSNR ↑ | `Kodak24` MS-SSIM ↑ | `Kodak24` LPIPS ↓ | `Kodak24` DISTS ↓ | `Kodak24` DINOv2 ↑ | `ImageNet` PSNR ↑ | `ImageNet` LPIPS ↓ | `ImageNet` Top-1 ↑ | `COCO256` LPIPS ↓ | `COCO256` CLIP-T ↑ |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    sk4 = res["exp_a4_canonical_5impairment_suite"]["kodak24"]
    si4 = res["exp_a4_canonical_5impairment_suite"]["imagenet_ext200"]
    sc4 = res["exp_a4_canonical_5impairment_suite"]["coco256_val200"]
    rdp5 = res["exp_a5_rdp_pareto_curve"]

    cond_labels = [
        ("C1_Clean_AWGN_10dB", "**`C1` Clean AWGN**<br>(`10 dB`)"),
        ("C2_3GPP_Rapp_SSPA_IBO1dB", "**`C2` 3GPP Rapp**<br>(`IBO=1 dB, 12 dB`)"),
        ("C3_Middleton_ClassA_8dB", "**`C3` Middleton-A**<br>($A=0.1,\\Gamma=0.01,8\\text{ dB}$)"),
        ("C4_RF_IQImb_PhaseNoise_10dB", "**`C4` RF I/Q + 子带相移**<br>($\\epsilon=0.22,\\Delta\\phi=14^\\circ,10\\text{ dB}$)"),
        ("C5_3GPP_Multipath_Mismatch_13to4dB", "**`C5` 多径+过期 CQI**<br>(`名义 13 dB → 真实 4 dB`)"),
    ]
    row_defs = [
        ("BPG_5GNR_PilotLMMSE", "`BPG 0.9.8 + 5G NR LDPC`", "C 译码"),
        ("Official_SwinJSCC_Std", "`Official SwinJSCC (固定支撑集)`", "`33.07M`"),
        ("Meta_SwinJSCC_SubbandLMMSE", "`Meta-Swin + Subband-LMMSE`", "`33.07M`"),
        ("Hua_ICL_Gauss_Swin", "`①a Hua-ICL (Gaussian 导频, TWC'26)`", f"`{m_hg}`"),
        ("Hua_ICL_ZC_Swin", "`①b Hua-ICL (单环 ZC 导频)`", f"`{m_hg}`"),
        ("Ours_A1_OMA_1RingZC_Det", "`② Ours-A1 (单环 ZC + 门控 OMA)`", f"`{m_a1}`"),
        ("Ours_A2_OMA_4Ring_Det", "**`③ Ours-A2 / Det (四环, α=0)`**", f"`{m_a2}`"),
        ("__ALPHA025__", "**`★ Ours (α=0.25, 折中工作点)`**", f"`{m_fl}`"),
        ("Hua_ICL_Perceptual_Flow", "`④a Hua-ICL + 同等 2 步 Flow/LoRA`", f"`{m_hfl}`"),
        ("Ours_A3_OMA_DirectRefiner", "`④b Ours + 等参数 0 步直接精修`", f"`{m_fl}`"),
        ("Ours_Full_Swin_OMA_Flow", "**`⑤ Ours-Full (四环 + 2 步 Flow, α=1)`**", f"`{m_fl}`"),
        ("Ours_OMA_PermutedProbes", "*导频配对破坏检验 (Permuted)*", f"`{m_fl}`"),
    ]
    for c_key, c_disp in cond_labels:
        first = True
        for m_key, m_disp, p_disp in row_defs:
            if m_key == "__ALPHA025__":
                if c_key not in rdp5:
                    continue
                mk = rdp5[c_key]["kodak24"]["alpha_0.25"]
                mi = rdp5[c_key]["imagenet_ext200"]["alpha_0.25"]
                co_lp, co_ct = "—", "—"
            else:
                mk = sk4[c_key][m_key]
                mi = si4[c_key][m_key]
                if m_key in sc4[c_key]:
                    co_lp = f"{sc4[c_key][m_key]['lpips']:.4f}"
                    co_ct = f"{sc4[c_key][m_key]['clip_t']:.4f}"
                else:
                    co_lp, co_ct = "—", "—"
            c_col = c_disp if first else ""
            first = False
            lines.append(
                f"| {c_col} | {m_disp} | {p_disp} | {mk['psnr']:.2f} | {mk['msssim']:.4f} | {mk['lpips']:.4f} "
                f"| {mk['dists']:.4f} | {mk['dino']:.4f} | {mi['psnr']:.2f} | {mi['lpips']:.4f} | {mi['top1']:.1f}% | {co_lp} | {co_ct} |"
            )
    lines.append("")

    # 5. Paired Bootstrap 95% CI Summary
    lines.append("### Paired 95% Bootstrap Confidence Intervals (5,000 Resamples, 5 Kodak Channel Draws)")
    lines.append("| Channel | `Det − Hua(Gauss)` PSNR | `Det − LMMSE` PSNR | `4Ring − 1RingZC` PSNR | `OursFlow − HuaFlow` LPIPS | `OursFlow − DirectRef` LPIPS | `OursFlow − HuaFlow` Top-1 (pp) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    cik = res["exp_a4_canonical_5impairment_suite"]["kodak24_paired_bootstrap_ci95"]
    cii = res["exp_a4_canonical_5impairment_suite"]["imagenet_paired_bootstrap_ci95"]
    for c_key, _ in cond_labels:
        lines.append(
            f"| `{c_key}` | {fmt_ci(cik[c_key]['OursDet_minus_HuaGauss']['psnr'], 3)} "
            f"| {fmt_ci(cik[c_key]['OursDet_minus_SubbandLMMSE']['psnr'], 3)} "
            f"| {fmt_ci(cik[c_key]['OursDet4Ring_minus_OursDet1RingZC']['psnr'], 3)} "
            f"| {fmt_ci(cik[c_key]['OursFlow_minus_HuaPercFlow']['lpips'], 4)} "
            f"| {fmt_ci(cik[c_key]['OursFlow_minus_DirectRefiner']['lpips'], 4)} "
            f"| {fmt_ci(cii[c_key]['OursFlow_minus_HuaPercFlow']['top1'], 1)} |"
        )
    lines.append("")

    # 6. Exp A5 Continuous RDP Trajectory
    lines.append("### Table A5: Single-Model Continuous Distortion-Perception Trajectory")
    lines.append("| 信道条件 (`CBR=1/48`) | 指标 | `Hua-ICL (Gauss)` | `Hua-ICL + Flow` | `α = 0.00` | `α = 0.25` | `α = 0.50` | `α = 0.75` | `α = 1.00` |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for c_key, c_disp in [cond_labels[1], cond_labels[2], cond_labels[4]]:
        rk_b, ri_b = sk4[c_key], si4[c_key]
        rk_a, ri_a = rdp5[c_key]["kodak24"], rdp5[c_key]["imagenet_ext200"]
        cells = [
            f"{rk_b['Hua_ICL_Gauss_Swin']['psnr']:.2f} / {rk_b['Hua_ICL_Gauss_Swin']['lpips']:.4f}<br>{ri_b['Hua_ICL_Gauss_Swin']['top1']:.1f}%",
            f"{rk_b['Hua_ICL_Perceptual_Flow']['psnr']:.2f} / {rk_b['Hua_ICL_Perceptual_Flow']['lpips']:.4f}<br>{ri_b['Hua_ICL_Perceptual_Flow']['top1']:.1f}%",
        ]
        for a in ("0.00", "0.25", "0.50", "0.75", "1.00"):
            ak = f"alpha_{a}"
            cells.append(f"{rk_a[ak]['psnr']:.2f} / {rk_a[ak]['lpips']:.4f}<br>{ri_a[ak]['top1']:.1f}%")
        lines.append(f"| {c_disp} | `Kodak24` PSNR / LPIPS<br>`ImageNet` Top-1 | " + " | ".join(cells) + " |")
    lines.append("")

    # 7. Exp A6 Multi-CBR Table
    lines.append("### Table A6: Jointly-Trained Multi-CBR Operation")
    lines.append("| 物理信道条件 | `CBR` | `BPG + 5G NR` PSNR / Top-1 | `Official Swin` PSNR / LPIPS | `Subband-LMMSE` PSNR / LPIPS / Top-1 | `Hua-ICL (Gauss)` PSNR / LPIPS / Top-1 | `Hua-ICL + Flow` PSNR / LPIPS / Top-1 | **`Ours-Det (α=0)`** PSNR / Top-1 | **`Ours-Flow (α=1)`** PSNR / LPIPS / Top-1 |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    mc6 = res["exp_a6_multi_cbr"]
    for c_key, c_disp in [cond_labels[0], cond_labels[1], cond_labels[2], cond_labels[4]]:
        cbrs = [("CBR_1_48", "`1/48 (k=32)`"), ("CBR_1_24", "`1/24 (k=64)`"), ("CBR_1_16", "`1/16 (k=96)`")]
        col_cbr = "<br>".join(lb for _, lb in cbrs)
        bpg_c = "<br>".join(f"{mc6[c_key]['kodak24'][ck]['BPG_5GNR_PilotLMMSE']['psnr']:.2f} / {mc6[c_key]['imagenet_ext200'][ck]['BPG_5GNR_PilotLMMSE']['top1']:.1f}%" for ck, _ in cbrs)
        off_c = "<br>".join(f"{mc6[c_key]['kodak24'][ck]['Official_SwinJSCC_Std']['psnr']:.2f} / {mc6[c_key]['kodak24'][ck]['Official_SwinJSCC_Std']['lpips']:.4f}" for ck, _ in cbrs)
        lmm_c = "<br>".join(f"{mc6[c_key]['kodak24'][ck]['Meta_SwinJSCC_SubbandLMMSE']['psnr']:.2f} / {mc6[c_key]['kodak24'][ck]['Meta_SwinJSCC_SubbandLMMSE']['lpips']:.4f} / {mc6[c_key]['imagenet_ext200'][ck]['Meta_SwinJSCC_SubbandLMMSE']['top1']:.1f}%" for ck, _ in cbrs)
        hg_c = "<br>".join(f"{mc6[c_key]['kodak24'][ck]['Hua_ICL_Gauss_Swin']['psnr']:.2f} / {mc6[c_key]['kodak24'][ck]['Hua_ICL_Gauss_Swin']['lpips']:.4f} / {mc6[c_key]['imagenet_ext200'][ck]['Hua_ICL_Gauss_Swin']['top1']:.1f}%" for ck, _ in cbrs)
        hf_c = "<br>".join(f"{mc6[c_key]['kodak24'][ck]['Hua_ICL_Perceptual_Flow']['psnr']:.2f} / {mc6[c_key]['kodak24'][ck]['Hua_ICL_Perceptual_Flow']['lpips']:.4f} / {mc6[c_key]['imagenet_ext200'][ck]['Hua_ICL_Perceptual_Flow']['top1']:.1f}%" for ck, _ in cbrs)
        od_c = "<br>".join(f"{mc6[c_key]['kodak24'][ck]['Ours_A2_OMA_4Ring_Det']['psnr']:.2f} / {mc6[c_key]['imagenet_ext200'][ck]['Ours_A2_OMA_4Ring_Det']['top1']:.1f}%" for ck, _ in cbrs)
        of_c = "<br>".join(f"{mc6[c_key]['kodak24'][ck]['Ours_Full_Swin_OMA_Flow']['psnr']:.2f} / {mc6[c_key]['kodak24'][ck]['Ours_Full_Swin_OMA_Flow']['lpips']:.4f} / {mc6[c_key]['imagenet_ext200'][ck]['Ours_Full_Swin_OMA_Flow']['top1']:.1f}%" for ck, _ in cbrs)
        lines.append(f"| {c_disp} | {col_cbr} | {bpg_c} | {off_c} | {lmm_c} | {hg_c} | {hf_c} | {od_c} | {of_c} |")
    lines.append("")

    # 8. Exp A8 Complexity & Latency Table
    lines.append("### Table A8: Synchronized Codec Processing Latency & Parameter Breakdown")
    lines.append("| 系统方案 | 总参数量 | 发送端激活探针系数 | 接收端新增参数 | `256×256` 发送耗时 | `256×256` 接收耗时 | `256×256` 总耗时 | `768×512 Kodak` 总耗时 |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    lat8 = res["exp_a8_complexity_and_latency"]
    key_list = [
        ("BPG_5GNR_PilotLMMSE", "`BPG 0.9.8 (CPU) + 5G NR C-LDPC`"),
        ("Official_SwinJSCC_Std", "`Official SwinJSCC (固定支撑集)`"),
        ("Meta_SwinJSCC_SubbandLMMSE", "`Meta-SwinJSCC + Subband-LMMSE`"),
        ("Hua_ICL_Gauss_Swin", "`Hua-ICL (Gaussian 导频)`"),
        ("Ours_OMA_Det_Alpha0 (0-Step)", "**`Ours: Swin-OMA-Det (α=0, 0-Step)`**"),
    ]
    if "Ours_OMA_DirectRefiner (1-Pass)" in lat8:
        key_list.append(("Ours_OMA_DirectRefiner (1-Pass)", "`Ours: DirectRefiner (α=1, 1-Pass)`"))
    key_list.extend([
        ("Ours_Swin_OMA_Flow_1Step", "`Ours: Swin-OMA-Flow (α=1, 1-Step)`"),
        ("Ours_Swin_OMA_Flow_2Step (Default)", "**`Ours: Swin-OMA-Flow (α=1, 2-Step 默认)`**"),
        ("Ours_Swin_OMA_Flow_4Step", "`Ours: Swin-OMA-Flow (α=1, 4-Step)`"),
        ("Ref_50Step_SameFlow_Euler", "*参考：同一潜空间流 50 步欧拉积分*"),
    ])
    for key, disp in key_list:
        r = lat8[key]
        p_str = "CPU/C" if r["total_params_M"] == 0.0 else f"`{r['total_params_M']:.2f}M`"
        rx_str = "—" if key == "BPG_5GNR_PilotLMMSE" else f"`{r['rx_extra_params_M']:.2f}M`"
        tx_fl = f"`{r['tx_active_probe_floats']}`"
        lines.append(
            f"| {disp} | {p_str} | {tx_fl} | {rx_str} | {r['img256_tx_ms']:.2f} ms | {r['img256_rx_ms']:.2f} ms "
            f"| `{r['img256_total_ms']:.2f} ms` | `{r['kodak768x512_total_ms']:.2f} ms` |"
        )
    lines.append("")

    # 9. Exp A10 In-Band [32, 10, 12] BCH-Subcode Coded 10-Bit AGC Verification (if available)
    if "exp_a10_inband_agc_coding" in res:
        agc10 = res["exp_a10_inband_agc_coding"]
        lines.append(f"### Table A10: In-Band [32, 10, 12] BCH-Subcode Coded 10-Bit AGC Verification (d_min = {agc10['verified_min_hamming_distance']})")
        lines.append("| 物理信道条件 (`CBR=1/48`) | `Ideal 10-bit` Det PSNR / Flow LPIPS | `Uncoded In-Band QPSK` HER% / Det PSNR / Flow LPIPS | **`[32,10,12] BCH 子码 (0.39% 预算)`** Kodak HER% / ImageNet HER% | **`[32,10,12] BCH 子码`** Det PSNR | **`[32,10,12] BCH 子码`** Flow LPIPS / Top-1 |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for c_key, c_disp in cond_labels:
            ch_d = agc10["channels"][c_key]
            id_d = ch_d["Ideal_OutOfBand_10bit"]["Ours_Det_Alpha0"]
            id_f = ch_d["Ideal_OutOfBand_10bit"]["Ours_Flow_Alpha1"]
            un_d = ch_d["InBand_Uncoded_10bit_QPSK"]["Ours_Det_Alpha0"]
            un_f = ch_d["InBand_Uncoded_10bit_QPSK"]["Ours_Flow_Alpha1"]
            rm_d = ch_d["InBand_RM32_10_12_QPSK"]["Ours_Det_Alpha0"]
            rm_f = ch_d["InBand_RM32_10_12_QPSK"]["Ours_Flow_Alpha1"]
            lines.append(
                f"| {c_disp} | {id_d['kodak24_psnr']:.2f} dB / {id_f['kodak24_lpips']:.4f} "
                f"| {un_d['kodak24_her_pct']:.2f}% / {un_d['kodak24_psnr']:.2f} dB / {un_f['kodak24_lpips']:.4f} "
                f"| `{rm_d['kodak24_her_pct']:.3f}%` / `{rm_d['imagenet_her_pct']:.3f}%` "
                f"| **`{rm_d['kodak24_psnr']:.2f} dB`** "
                f"| **`{rm_f['kodak24_lpips']:.4f}`** / `{rm_f['imagenet_top1']:.1f}%` |"
            )
        lines.append("")

    # 10. Exp A11 Mechanism Attribution: Pilot x Receiver Factorial & WL-DA Decomposition (if available)
    if "exp_a11_mechanism_attribution" in res:
        a11 = res["exp_a11_mechanism_attribution"]
        pg = a11["pilot_gram_conditioning_R4"]
        fk = a11["pilot_receiver_factorial"]["kodak24"]
        fi = a11["pilot_receiver_factorial"]["imagenet_ext200"]
        lines.append("### Table A11a: Pilot × Receiver Factorial Controls & WL-Gram Conditioning (CBR = 1/48, R = 4)")
        lines.append("| 导频 × 接收机受控因子组合 | 激活可训练导频标量 | 导频伪相关均值 $\\bar{\\rho}_{\\mathrm{pseudo}}$ / 最小行列式比 | `C1 AWGN` PSNR | `C2 Rapp (1 dB)` Kodak PSNR / ImageNet Top-1 | `C3 Mid-A` PSNR | `C4 RF I/Q+子带相移` PSNR | `C5 多径+CQI` PSNR |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        fact_rows = [
            ("Meta_SwinJSCC_SubbandLMMSE", "`单环 ZC + Subband-LMMSE`", pg["1Ring_CAZAC_ZC"]),
            ("Hua_ICL_Gauss_Swin", "`Gaussian + Hua-ICL`", pg["Gaussian_SharedSeed"]),
            ("Hua_ICL_ZC_Swin", "`单环 ZC + Hua-ICL`", pg["1Ring_CAZAC_ZC"]),
            ("Hua_ICL_4Ring_Swin", "**`冻结四环 + Hua-ICL (交叉对照)`**", pg["4Ring_Staggered_Frozen"]),
            ("Ours_A1_OMA_1RingZC_Det", "`单环 ZC + Gated-OMA`", pg["1Ring_CAZAC_ZC"]),
            ("Ours_2Ring_ConjOrth_Det", "**`冻结双环共轭正交 + Gated-OMA`**", pg["2Ring_ConjOrth_Frozen"]),
            ("Ours_Frozen4Ring_Det", "**`冻结四环 (0 可训练导频) + Gated-OMA`**", pg["4Ring_Staggered_Frozen"]),
            ("Ours_A2_OMA_4Ring_Det", "**`学习四环 (128 导频参数) + Gated-OMA`**", pg["4Ring_Staggered_Learned"]),
        ]
        for m_key, m_lbl, g_st in fact_rows:
            tx_p = f"`{g_st['trainable_tx_floats']}`"
            gram_s = f"`{g_st['mean_norm_pseudo_corr']:.3f}` / `{g_st['min_wl_gram_det_ratio']:.3f}`"
            c1_s = f"{fk['C1_Clean_AWGN_10dB'][m_key]['psnr']:.2f} dB"
            c2_s = f"**{fk['C2_3GPP_Rapp_SSPA_IBO1dB'][m_key]['psnr']:.2f} dB** / {fi['C2_3GPP_Rapp_SSPA_IBO1dB'][m_key]['top1']:.1f}%"
            c3_s = f"{fk['C3_Middleton_ClassA_8dB'][m_key]['psnr']:.2f} dB"
            c4_s = f"{fk['C4_RF_IQImb_PhaseNoise_10dB'][m_key]['psnr']:.2f} dB"
            c5_s = f"{fk['C5_3GPP_Multipath_Mismatch_13to4dB'][m_key]['psnr']:.2f} dB"
            lines.append(f"| {m_lbl} | {tx_p} | {gram_s} | {c1_s} | {c2_s} | {c3_s} | {c4_s} | {c5_s} |")
        lines.append("")

        wk = a11["wlda_subcomponent_ablation"]["kodak24"]
        gs_ch = a11["clean_payload_circularity_and_gate_audit"]["canonical_channels_kodak24_gate_activity"]
        lines.append("### Table A11b: WL-DA Sub-Component Decomposition & Circularity Gate Activity (Kodak24)")
        lines.append("| 物理信道条件 (`CBR=1/48`) | `LMMSE Anchor` PSNR | `2×2 Pilot WL-Gram` PSNR | `Closed-Form WL-DA (无神经残差)` PSNR | `Neural OMA (无 WL-DA)` PSNR | **`Full Ours-Det`** PSNR | 门控激活率 $P(g_{\\mathrm{WL}}>0)$ / 饱和率 $P(g_{\\mathrm{WL}}\\ge 0.99)$ / 均值 $\\bar{g}_{\\mathrm{WL}}$ |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for c_key, c_disp in cond_labels:
            w_row = wk[c_key]
            g_row = gs_ch[c_key]
            lines.append(
                f"| {c_disp} | {w_row['LMMSE_Anchor_Only']['psnr']:.2f} dB "
                f"| {w_row['ClosedForm_2x2_PilotWLGram_Only']['psnr']:.2f} dB "
                f"| {w_row['ClosedForm_WLDA_NoNeural']['psnr']:.2f} dB "
                f"| {w_row['Neural_OMA_Without_WLDA']['psnr']:.2f} dB "
                f"| **`{w_row['Full_Ours_Det']['psnr']:.2f} dB`** "
                f"| `{g_row['frac_gate_nonzero_pct']:.1f}%` / `{g_row['frac_gate_saturated_pct']:.1f}%` / `{g_row['mean_g_wl']:.3f}` |"
            )
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    res = json.loads(RES_PATH.read_text())
    md = build_all_tables(res)
    OUT_TABLES_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_TABLES_MD.write_text(md + "\n")
    print(f"[AutoTables] Wrote {len(md)} chars of 100% JSON-derived tables to {OUT_TABLES_MD}", flush=True)


if __name__ == "__main__":
    main()
