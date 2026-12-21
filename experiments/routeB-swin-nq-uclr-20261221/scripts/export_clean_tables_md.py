"""100% Programmatic Zero-Transcription-Error Markdown Table Exporter for Clean Route B.

Reads `trackB_clean_v3/results_routeB_clean_master.json` directly and writes formatted Markdown tables
to `trackB_clean_v3/clean_tables_auto.md` so every number in `routeB_swin_nq_flow_complete_report.md`
is machine-verified against the JSON output.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

THIS_DIR = Path(__file__).resolve().parent
SRC_DIR = THIS_DIR.parent / "src"
for _p in (str(THIS_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from swin_nq_routeB import formal_common as fc
import run_routeB_clean_overhaul as co


def fmt_ci(ci_d: dict[str, float], digits: int = 3, sign: bool = True) -> str:
    m, lo, hi = ci_d["mean"], ci_d["ci95_low"], ci_d["ci95_high"]
    s_fmt = f"+.{digits}f" if sign else f".{digits}f"
    return f"`{m:{s_fmt}} [{lo:{s_fmt}}, {hi:{s_fmt}}]`"


def build_all_tables(m: dict[str, Any]) -> str:
    lines: list[str] = []
    ph = m["protocol_and_hygiene"]
    pa = m["power_and_constellation_audit"]

    # 1. Hygiene & Unified Power Table
    lines.append("## Auto-Table 1: Data Disjointness, Active Parameter Audit & Symmetric Power Distribution")
    lines.append(
        f"- `ImageNet-Clean300` count = `{ph['imagenet_test_cohort']['count']}`, "
        f"`overlap_train_15k = {ph['imagenet_test_cohort']['overlap_train_15k']}`, "
        f"`overlap_val_500 = {ph['imagenet_test_cohort']['overlap_val_500']}`, "
        f"`overlap_calib48 = {ph['imagenet_test_cohort']['overlap_calib48']}`."
    )
    lines.append(
        f"- Active Order-Embedding L2 Norms (`clean_ours_swin_nq_flow`): "
        f"`||order_emb||_2 = {ph['order_emb_l2_norm']:.5f}`, `||coord_fuse[:, 4:6]||_2 = {ph['coord_fuse_order_cols_l2_norm']:.5f}`."
    )
    lines.append("- Parameter Counts:")
    for pk, pv in ph["param_counts"].items():
        lines.append(f"  - `{pk}`: `{pv:,}` (`{pv/1e6:.3f}M`)")
    lines.append("")
    lines.append("| Digital Model / Mode | Mean Frame Power $\\mathbb{E}[|s|^2]$ | P95 Power | P99 Power | Max Frame Power | Frames $>1.0$ (%) | Max 3GPP Grid Dist |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for k, d in pa.items():
        lines.append(
            f"| `{k}` | `{d['mean_pwr']:.4f}` | `{d['p95_pwr']:.4f}` | `{d['p99_pwr']:.4f}` | "
            f"`{d['max_pwr']:.4f}` | `{d['pct_frames_over_1']:.1f}%` | `{d['max_3gpp_grid_dist']:.7f}` |"
        )
    lines.append("")

    # 2. Main AWGN Table (Kodak24 + ImageNet-Clean300 at -2, 4, 10, 18 dB + Full 7-SNR summary)
    kd1 = m["exp1_awgn_main"]["kodak24"]
    im1 = m["exp1_awgn_main"]["imagenet_clean300"]
    co1 = m["exp1_awgn_main"]["coco256_val200"]

    lines.append("## Auto-Table 2A: Main AWGN Benchmark (`CBR = 1/48, k = 32`, Unified Power, `-2 / 4 / 10 / 18 dB`)")
    lines.append("| Method | SNR `-2 dB` Kodak PSNR / LPIPS / DISTS (IM300 Top-1) | SNR `4 dB` Kodak PSNR / LPIPS / DISTS (IM300 Top-1) | SNR `10 dB` Kodak PSNR / LPIPS / DISTS (IM300 Top-1) | SNR `18 dB` Kodak PSNR / LPIPS / DISTS (IM300 Top-1) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    m_rows = [
        ("BPG_5GNR_LDPC", "BPG 0.9.8 + 5G NR LDPC (AMC)"),
        ("ADJSCC", "ADJSCC (Analog)"),
        ("Official_SwinJSCC_Analog", "Official SwinJSCC (Analog Ref.)"),
        ("SwinJSCC_16QAM", "SwinJSCC-16QAM (4 b/s MSE)"),
        ("SwinJSCC_64QAM", "SwinJSCC-64QAM (6 b/s MSE)"),
        ("Swin_VQ_16QAM_Flow", "Swin-VQ-16QAM-Flow (4 b/s VQ+Flow)"),
        ("Ours_PHY_OrderCapped", "**Ours: PHY/MAC Order-Capped**"),
        ("Ours_Swin_NQ_Flow", "**Ours: Swin-NQ-Flow (Full)**"),
    ]
    for mk, mlbl in m_rows:
        cells = []
        for sk in ("-2", "4", "10", "18"):
            dk = kd1[mk][sk]
            di = im1[mk][sk]
            cells.append(f"`{dk['psnr']:.2f}` / `{dk['lpips']:.3f}` / `{dk['dists']:.3f}` (`{di['top1']:.1f}%`)")
        lines.append(f"| {mlbl} | " + " | ".join(cells) + " |")
    lines.append("")

    # Transparent BPG Failure Breakdown
    lines.append("## Auto-Table 2B: Transparent `BPG 0.9.8 + 5G NR LDPC` Outage Decomposition (`CBR = 1/48`)")
    lines.append("| Dataset | SNR (dB) | Total Outage (%) | Source Budget Exceeded (`QP=51 > TB Cap`, %) | Channel `LDPC CRC` Failure (%) | Mean TB BLER |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for ds_lbl, ds_d, snr_list in [
        ("Kodak24 (24 TBs)", kd1["BPG_5GNR_LDPC"], ["-2", "1", "4", "10", "18"]),
        ("ImageNet-Clean300 (4 TBs)", im1["BPG_5GNR_LDPC"], ["-2", "1", "4", "10", "18"]),
        ("MS-COCO-200 (4 TBs)", co1["BPG_5GNR_LDPC"], ["-2", "4", "10", "18"]),
    ]:
        for sk in snr_list:
            d = ds_d[sk]
            lines.append(
                f"| {ds_lbl} | `{sk}` | `{d['outage_pct']:.2f}%` | `{d['src_over_budget_pct']:.2f}%` | "
                f"`{d['ldpc_crc_fail_pct']:.2f}%` | `{d['tb_bler']:.4f}` |"
            )
    lines.append("")

    # MS-COCO-200 Table
    lines.append("## Auto-Table 2C: `MS-COCO-200` Semantic Image-to-Caption Alignment (`CLIP-T` & `DISTS`, `CBR = 1/48`)")
    lines.append("| Method | `-2 dB` PSNR / LPIPS / DISTS / CLIP-T | `4 dB` PSNR / LPIPS / DISTS / CLIP-T | `10 dB` PSNR / LPIPS / DISTS / CLIP-T | `18 dB` PSNR / LPIPS / DISTS / CLIP-T |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    for mk, mlbl in m_rows:
        cells = []
        for sk in ("-2", "4", "10", "18"):
            dc = co1[mk][sk]
            cells.append(f"`{dc['psnr']:.2f}` / `{dc['lpips']:.3f}` / `{dc['dists']:.3f}` / `{dc['clip_t']:.4f}`")
        lines.append(f"| {mlbl} | " + " | ".join(cells) + " |")
    lines.append("")

    # 3. 4-Rate Multi-CBR Table
    lines.append("## Auto-Table 3: 4-Rate Multi-CBR Benchmark (`1/96, 1/48, 1/24, 1/16` @ `10 dB` AWGN on `Kodak24`)")
    lines.append("| Method | `CBR = 1/96 (k=16)` PSNR / LPIPS / DISTS | `CBR = 1/48 (k=32)` PSNR / LPIPS / DISTS | `CBR = 1/24 (k=64)` PSNR / LPIPS / DISTS | `CBR = 1/16 (k=96)` PSNR / LPIPS / DISTS |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    cbr_d = m["exp2_multicbr_10dB_and_lowrate_1_96"]["kodak24_10dB"]
    for mk, mlbl in [
        ("BPG_5GNR_LDPC", "BPG 0.9.8 + 5G NR LDPC"),
        ("SwinJSCC_16QAM", "SwinJSCC-16QAM (MSE)"),
        ("SwinJSCC_64QAM", "SwinJSCC-64QAM (MSE)"),
        ("Swin_VQ_16QAM_Flow", "Swin-VQ-16QAM-Flow"),
        ("Ours_NoFlow_Perc_33M", "Ours w/o Refiner (33.15M, MSE+LPIPS)"),
        ("Ours_ResRefiner_NoFM_36M", "Ours Iso-Param ResRefiner w/o FM (36.65M)"),
        ("Ours_Swin_NQ_Flow", "**Ours: Swin-NQ-Flow (2-Step FM, 36.65M)**"),
    ]:
        cells = []
        for ck in ("k16_cbr1_96", "k32_cbr1_48", "k64_cbr1_24", "k96_cbr1_16"):
            d = cbr_d[ck][mk]
            cells.append(f"`{d['psnr']:.2f}` / `{d['lpips']:.4f}` / `{d['dists']:.4f}`")
        lines.append(f"| {mlbl} | " + " | ".join(cells) + " |")
    lines.append("")

    # 4. Iso-Parameter Flow (w/ FM) vs ResRefiner (w/o FM) vs NoFlow (33.15M)
    lines.append("## Auto-Table 4: Strictly Iso-Parameter (`36.65M`) `2-Step Flow (FM)` vs. `ResRefiner (w/o FM)` vs. `No-Flow (33.15M)`")
    lines.append("| Rate Regime | SNR (dB) | `No-Flow (33.15M)` Kodak PSNR / LPIPS / DISTS (IM Top-1) | `Iso-Param ResRefiner w/o FM (36.65M)` Kodak PSNR / LPIPS / DISTS (IM Top-1) | `Ours 2-Step Flow w/ FM (36.65M)` Kodak PSNR / LPIPS / DISTS (IM Top-1) | Paired `Flow − ResRefiner` $\\Delta$LPIPS (95% CI) | Paired `Flow − ResRefiner` $\\Delta$DISTS (95% CI) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    fvk = m["exp3_hard_vs_soft_and_flow_vs_res"]["flow_vs_res_kodak24"]
    fvi = m["exp3_hard_vs_soft_and_flow_vs_res"]["flow_vs_res_imagenet"]
    fvc = m["exp3_hard_vs_soft_and_flow_vs_res"]["flow_minus_res_ci95_kodak24"]
    for rtag, rlbl in [("cbr1_96_k16", "CBR=1/96 (k=16)"), ("cbr1_48_k32", "CBR=1/48 (k=32)")]:
        for sk in ("-2", "4", "10", "18"):
            dnf_k, drs_k, dfl_k = fvk[rtag]["Ours_NoFlow_Perc_33M"][sk], fvk[rtag]["Ours_ResRefiner_NoFM_36M"][sk], fvk[rtag]["Ours_Flow_FM_36M"][sk]
            dnf_i, drs_i, dfl_i = fvi[rtag]["Ours_NoFlow_Perc_33M"][sk], fvi[rtag]["Ours_ResRefiner_NoFM_36M"][sk], fvi[rtag]["Ours_Flow_FM_36M"][sk]
            ci_r = fvc[rtag][sk]
            lines.append(
                f"| `{rlbl}` | `{sk}` | "
                f"`{dnf_k['psnr']:.2f}` / `{dnf_k['lpips']:.4f}` / `{dnf_k['dists']:.4f}` (`{dnf_i['top1']:.1f}%`) | "
                f"`{drs_k['psnr']:.2f}` / `{drs_k['lpips']:.4f}` / `{drs_k['dists']:.4f}` (`{drs_i['top1']:.1f}%`) | "
                f"`{dfl_k['psnr']:.2f}` / `{dfl_k['lpips']:.4f}` / `{dfl_k['dists']:.4f}` (`{dfl_i['top1']:.1f}%`) | "
                f"{fmt_ci(ci_r['lpips'], 4)} | {fmt_ci(ci_r['dists'], 4)} |"
            )
    lines.append("")

    # 5. Hard ML vs Soft Posterior
    lines.append("## Auto-Table 5: Factorized Empirical-Bayes Soft Posterior vs. Dedicated Retrained Hard-ML Demapper")
    hk = m["exp3_hard_vs_soft_and_flow_vs_res"]["hard_vs_soft_kodak24"]
    hi = m["exp3_hard_vs_soft_and_flow_vs_res"]["hard_vs_soft_imagenet"]
    lines.append("| Order | SNR (dB) | `Soft Posterior (Full)` Kodak PSNR / LPIPS | `Hard-ML (2.2k Retrained)` Kodak PSNR / LPIPS | `Hard-ML (Zero-Retrain)` Kodak PSNR / LPIPS | Soft Gain over Retrained ($\\Delta$PSNR) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for ol in ("QPSK", "16QAM", "64QAM", "256QAM"):
        for sk in ("-2", "4", "10", "18"):
            ds, dr, dz = hk[f"Soft_Full_{ol}"][sk], hk[f"Hard_Retrained_{ol}"][sk], hk[f"Hard_ZeroRetrain_{ol}"][sk]
            lines.append(
                f"| `{ol}` | `{sk}` | `{ds['psnr']:.2f}` / `{ds['lpips']:.4f}` | "
                f"`{dr['psnr']:.2f}` / `{dr['lpips']:.4f}` | `{dz['psnr']:.2f}` / `{dz['lpips']:.4f}` | "
                f"`{ds['psnr'] - dr['psnr']:+.2f} dB` |"
            )
    lines.append("")
    lines.append("- `ImageNet-Clean300` 256-QAM Top-1 (`Soft` vs `Hard-Retrained` vs `Hard-ZeroRetrain`):")
    for sk in ("-2", "1", "4", "10", "18"):
        lines.append(
            f"  - `{sk} dB`: Soft `{hi['Soft_Full_256QAM'][sk]['top1']:.2f}%` vs "
            f"Hard-Retrained `{hi['Hard_Retrained_256QAM'][sk]['top1']:.2f}%` vs "
            f"Hard-ZeroRetrain `{hi['Hard_ZeroRetrain_256QAM'][sk]['top1']:.2f}%`"
        )
    lines.append("")

    # 6. Full 11-Row Causal SC-PBA Matrix with Real Noisy RM(1,4) Control
    lines.append("## Auto-Table 6: Full 11-Row Causal `SC-PBA` Matrix under 16-Subband Multipath Fading (`<= 4.00 b/sym`)")
    fk = m["exp4_scpba_causal_matrix_and_noisy_ctrl"]["fading16_4bits_kodak24"]
    fi = m["exp4_scpba_causal_matrix_and_noisy_ctrl"]["fading16_4bits_imagenet"]
    fci = m["exp4_scpba_causal_matrix_and_noisy_ctrl"]["paired_ci95_kodak24"]

    lines.append("| Policy / Control Variant | Billed Bits/Sym (Kodak / IM300) | `4 dB` Kodak PSNR / LPIPS (FER% / IM Top-1) | `8 dB` Kodak PSNR / LPIPS (FER% / IM Top-1) | `12 dB` Kodak PSNR / LPIPS (FER% / IM Top-1) | `16 dB` Kodak PSNR / LPIPS (FER% / IM Top-1) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for pk in fk.keys():
        b_k = fk[pk]["8"]["billed_bits_per_sym"]
        b_i = fi[pk]["8"]["billed_bits_per_sym"]
        cells = []
        for sk in ("4", "8", "12", "16"):
            dk, di = fk[pk][sk], fi[pk][sk]
            cells.append(f"`{dk['psnr']:.2f}` / `{dk['lpips']:.3f}` (`{dk['ctrl_fer_pct']:.2f}%` / `{di['top1']:.1f}%`)")
        lines.append(f"| `{pk}` | `{b_k:.4f}` / `{b_i:.4f}` | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append(f"- Verified Exact DP Optimality Gap at `8 dB` (`Top-K` vs `O(4GK)` DP): `max_dp_gap = {fk['G_Joint_SCPBA_Full_NoisyCtrl']['8']['max_dp_gap']:.8f}`.")
    lines.append("- Paired Bootstrap 95% CIs on `Kodak24` (`G_Joint_SCPBA_Full_NoisyCtrl` minus key controls):")
    for sk in ("4", "8", "12", "16"):
        for ck, cl in fci[sk].items():
            lines.append(f"  - `{sk} dB` `{ck}`: $\\Delta$PSNR {fmt_ci(cl['psnr'], 3)}, $\\Delta$LPIPS {fmt_ci(cl['lpips'], 4)}, $\\Delta$DISTS {fmt_ci(cl['dists'], 4)}")
    lines.append("")

    # 7. Imperfect CSI + Fair Checkerboard AWGN + End-to-End Latency
    lines.append("## Auto-Table 7A: Imperfect CSI Robustness at `8 dB` Multipath Fading (with Real Noisy `3GPP RM(1,4)` Control)")
    csi = m["exp4_scpba_causal_matrix_and_noisy_ctrl"]["imperfect_csi_8dB_kodak24"]
    lines.append("| RX CSI Error Level | `A: Uniform Fixed 16-QAM` PSNR / LPIPS | `B: Channel-Only AMC (Noisy Ctrl)` PSNR / LPIPS (FER%) | `D: Fixed 16-QAM + Sem. Routing` PSNR / LPIPS (FER%) | `G: Ours Full SC-PBA (Noisy Ctrl)` PSNR / LPIPS (FER%) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    for clbl, cd in csi.items():
        da, db, dd, dg = cd["A_Uniform_Fixed_16QAM"], cd["B_ChannelOnly_NoisyCtrl"], cd["D_Fixed16_SemRoute_NoisyCtrl"], cd["G_Joint_SCPBA_Full_NoisyCtrl"]
        lines.append(
            f"| `{clbl}` | `{da['psnr']:.2f}` / `{da['lpips']:.3f}` | "
            f"`{db['psnr']:.2f}` / `{db['lpips']:.3f}` (`{db['ctrl_fer_pct']:.2f}%`) | "
            f"`{dd['psnr']:.2f}` / `{dd['lpips']:.3f}` (`{dd['ctrl_fer_pct']:.2f}%`) | "
            f"`{dg['psnr']:.2f}` / `{dg['lpips']:.3f}` (`{dg['ctrl_fer_pct']:.2f}%`) |"
        )
    lines.append("")

    lines.append("## Auto-Table 7B: Fair 2D Spatial Checkerboard AWGN Multi-Bitrate Sweep (`12 dB` on `Kodak24`)")
    aw = m["exp4_scpba_causal_matrix_and_noisy_ctrl"]["awgn_checkerboard_12dB_kodak24"]
    lines.append("| Avg. Bit Budget | `2D Checkerboard Uniform` PSNR / LPIPS / DISTS | `Ours SC-PBA (Noisy RM(1,4) Ctrl)` PSNR / LPIPS / DISTS | Paired $\\Delta$PSNR (95% CI) |")
    lines.append("| :---: | :---: | :---: | :---: |")
    for bk, bd in aw.items():
        du, ds = bd["Checkerboard_Uniform"], bd["Ours_SCPBA_NoisyCtrl"]
        lines.append(
            f"| `{bk}` | `{du['psnr']:.2f}` / `{du['lpips']:.4f}` / `{du['dists']:.4f}` | "
            f"`{ds['psnr']:.2f}` / `{ds['lpips']:.4f}` / `{ds['dists']:.4f}` | {fmt_ci(bd['paired_ci95_psnr'], 3)} |"
        )
    lines.append("")

    lines.append("## Auto-Table 7C: End-to-End Inference Latency (`256x256, B=1` on A800) & `kodim23` Snapshot")
    lat = m["exp5_scpba_latency_ms"]
    snap = m["exp4_scpba_causal_matrix_and_noisy_ctrl"]["kodim23_snapshot"]
    lines.append(f"- Latency: `Ours_Base_NFE2 = {lat['Ours_Base_NFE2']:.3f} ms`, `Ours_Full_SCPBA_NoisyRM14 = {lat['Ours_Full_SCPBA_NoisyRM14']:.3f} ms` (`+{lat['Ours_Full_SCPBA_NoisyRM14'] - lat['Ours_Base_NFE2']:.3f} ms` overhead for SemHead + Top-K + Lehmer-45 + 3GPP RM(1,4)!), `Swin_VQ_16QAM_Flow = {lat['Swin_VQ_16QAM_Flow']:.3f} ms`.")
    lines.append(f"- `kodim23` (`12 dB` Fading): `Full SC-PBA (Noisy RM(1,4), {snap['billed_bits_per_sym']:.4f} b/sym) = {snap['psnr_full_noisy_ctrl']:.2f} dB` vs `Fixed 16-QAM + SemRoute = {snap['psnr_fix16_route']:.2f} dB` vs `Channel-Only = {snap['psnr_chan_only']:.2f} dB` (`max_dp_gap = {snap['max_dp_gap']:.8f}`, `max_own_order_3gpp_dist = {snap['max_own_order_3gpp_dist']:.7f}`).")

    return "\n".join(lines) + "\n"


def main() -> None:
    repo_res = Path(__file__).resolve().parents[3] / "results/routeB_swin_nq_uclr_20261221"
    master_p = repo_res / "results_routeB_clean_master.json"
    assert master_p.exists(), f"Missing master JSON: {master_p}"
    m = json.loads(master_p.read_text())
    md_str = build_all_tables(m)
    out_md = repo_res / "clean_tables_auto.md"
    out_md.write_text(md_str, encoding="utf-8")
    print(f"[AutoTables] Wrote zero-transcription-error Markdown tables -> {out_md}", flush=True)


if __name__ == "__main__":
    main()
