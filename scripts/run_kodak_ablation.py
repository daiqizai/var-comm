#!/usr/bin/env python3
"""Cal16 selection, Kodak ablations, Ext100, noisy one-bit feedback and the RDP sweep."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from nr_soft_ddcm.baselines import (
    build_bpg_payloads,
    decode_rep_uep_6144,
    decode_uncoded_12288_rx,
    eval_bpg_5gnr_over_slot,
)
from nr_soft_ddcm.datasets import (
    load_cal16,
    load_ext_cohort,
)
from nr_soft_ddcm.ddcm_trajectory import (
    decode_sd_latents,
    encode_ddcm_bitstream,
    encode_sd_latents,
    encode_uncoded,
    pack_stages,
)
from nr_soft_ddcm.env import RESULTS
from nr_soft_ddcm.experiment import Kodak, Study, atomic_json_dump
from nr_soft_ddcm.ldpc_3gpp import (
    LDPCBlock,
    calibrate_app_llr_temperature,
)
from nr_soft_ddcm.link import (
    SLOT,
    UEP,
    UNIFORM,
    transmit_stages,
)
from nr_soft_ddcm.metrics import (
    evaluate_images_metrics,
    paired_bootstrap_ci,
)
from nr_soft_ddcm.phy_ofdm_3gpp import (
    rayleigh_qpsk,
)

N_RE_TOTAL, N_CODED_BITS_TOTAL = SLOT, 2 * SLOT


def calibrate(study):
    vae = study.traj.vae
    unet = study.traj.unet
    null_emb = study.traj.emb
    alphas_cumprod = study.traj.alpha
    timesteps = study.traj.ts
    M_24 = [16] * 24 + [0] * 4
    dev = study.dev
    get_blk = study.get_blk
    ev = study.ev
    cal_256, cal_512 = load_cal16(study.dev)
    cal_dino_ref = ev.dino_tokens(cal_256)
    cal_lat = encode_sd_latents(vae, cal_512)
    tx_cal = encode_ddcm_bitstream(cal_lat, unet, null_emb, alphas_cumprod, timesteps, 24, M_24)
    cal_stage_bits = pack_stages(tx_cal["packets"])

    # Collect CRC-failed blocks across SNR in {-2, 0, 2, 4} dB to calibrate tau_app
    unif_blks = [get_blk(1408, 2048), get_blk(1408, 2048), get_blk(1408, 2048)]
    failed_llrs_list, failed_bits_list = [], []
    for snr_c in [-2.0, 0.0, 2.0, 4.0]:
        coded_c = np.concatenate(
            [unif_blks[st].encode_batch(cal_stage_bits[:, st, :]) for st in range(3)], axis=1
        )
        ch_l = rayleigh_qpsk(coded_c, snr_db=snr_c, seed=707)
        off = 0
        for st in range(3):
            raw_app, _, ok_st = unif_blks[st].decode_soft_batch(
                ch_l[:, off : off + unif_blks[st].E]
            )
            off += unif_blks[st].E
            fail_m = ~ok_st
            if np.any(fail_m):
                failed_llrs_list.append(raw_app[fail_m])
                failed_bits_list.append(cal_stage_bits[fail_m, st, :])

    cal_fit = calibrate_app_llr_temperature(
        np.concatenate(failed_llrs_list, axis=0), np.concatenate(failed_bits_list, axis=0)
    )
    tau_star = cal_fit["tau_app_star"]
    print(
        f"[Kodak][Cal16] Post-LDPC APP-LLR Calibration: tau*={tau_star:.3f} | "
        f"NLL: {cal_fit['nll_uncalibrated_tau1']:.4f} -> {cal_fit['nll_calibrated']:.4f} | "
        f"ECE: {cal_fit['ece_uncalibrated_tau1']:.4f} -> {cal_fit['ece_calibrated']:.4f}",
        flush=True,
    )

    # Select UEP RE allocation on Cal16 across candidate symmetric tuples summing to 6,144 REs
    uep_candidates = [
        ("UEP_2560_2048_1536", (2560, 2048, 1536)),
        ("UEP_2688_2048_1408", (2688, 2048, 1408)),
        ("UEP_2816_2048_1280", (2816, 2048, 1280)),
    ]
    cal_uep_scores = {}
    best_uep_tuple = (2688, 2048, 1408)
    best_cal_score = -1e9
    for cname, tup in uep_candidates:
        blks_c = [get_blk(1408, tup[0]), get_blk(1408, tup[1]), get_blk(1408, tup[2])]
        psnrs_c, lpips_c = [], []
        for snr_c in [0.0, 2.0, 4.0]:
            pl, _ = transmit_stages(cal_stage_bits, blks_c, snr_c, seed=808, tau_app=tau_star)
            z_c = study.traj.reconstruct_latents(pl, 0.0)
            mm_c = evaluate_images_metrics(ev, cal_512, decode_sd_latents(vae, z_c), cal_dino_ref)
            psnrs_c.append(float(mm_c["psnr"].mean()))
            lpips_c.append(float(mm_c["lpips"].mean()))
        # Composite calibration utility: mean PSNR - 10 * mean LPIPS
        comp = float(np.mean(psnrs_c) - 10.0 * np.mean(lpips_c))
        cal_uep_scores[cname] = {
            "re_tuple": list(tup),
            "mean_psnr_0_2_4dB": float(np.mean(psnrs_c)),
            "mean_lpips_0_2_4dB": float(np.mean(lpips_c)),
            "composite_score": comp,
        }
        if comp > best_cal_score:
            best_cal_score = comp
            best_uep_tuple = tup
    print(
        f"[Kodak][Cal16] Frozen Winning Trajectory-UEP Tuple: {best_uep_tuple} (rates={[round(1408 / (2 * r), 3) for r in best_uep_tuple]})",
        flush=True,
    )

    # Also calibrate BPG link-adapted MCS table on Cal16 across candidate 3-CB rates
    bpg_rate_options = [
        ("R025", 1024),  # 3 * 1024 = 3,072 bits = 384 bytes
        ("R034", 1408),  # 3 * 1408 = 4,224 bits = 528 bytes
        ("R050", 2048),  # 3 * 2048 = 6,144 bits = 768 bytes
        ("R065", 2688),  # 3 * 2688 = 8,064 bits = 1,008 bytes
    ]
    bpg_max_bytes = [(3 * a_b) // 8 for (_, a_b) in bpg_rate_options]
    cal_bpg = build_bpg_payloads(cal_512, bpg_max_bytes)
    bpg_la_choice: dict[str, tuple[str, int, int]] = {}
    for snr_v in [-2.0, 0.0, 2.0, 4.0, 6.0, 8.0]:
        best_p = -1e9
        best_opt = ("R034", 1408, 528)
        for rtag, a_cb in bpg_rate_options:
            mb = (3 * a_cb) // 8
            blks3 = [get_blk(a_cb, 2048)] * 3
            rec_b, _ = eval_bpg_5gnr_over_slot(cal_bpg[mb], blks3, snr_v, seed=808, dev=dev)
            mse_b = (cal_512 - rec_b).square().mean(dim=(1, 2, 3)).clamp_min(1e-10)
            p_b = float((-10.0 * torch.log10(mse_b)).mean().item())
            if p_b > best_p:
                best_p = p_b
                best_opt = (rtag, a_cb, mb)
        bpg_la_choice[f"{snr_v:.0f}dB"] = best_opt
    print(f"[Kodak][Cal16] Frozen BPG Link-Adaptation Table: {bpg_la_choice}", flush=True)

    return (
        cal_fit,
        cal_uep_scores,
        best_uep_tuple,
        bpg_la_choice,
        bpg_max_bytes,
        cal_stage_bits,
        cal_512,
        cal_dino_ref,
    )


def benchmark_kodak(study, kodak, best_uep_tuple, bpg_la_choice, bpg_max_bytes, tau_star):
    vae = study.traj.vae
    unet = study.traj.unet
    null_emb = study.traj.emb
    alphas_cumprod = study.traj.alpha
    timesteps = study.traj.ts
    kodak_512 = kodak.images
    kodak_lat = kodak.latent
    kodak_dino_ref = kodak.dino
    k24_stage_bits = kodak.bits
    dev = study.dev
    get_blk = study.get_blk
    ev = study.ev
    clean_24_rec = decode_sd_latents(vae, kodak.clean)
    clean_24_m = evaluate_images_metrics(ev, kodak_512, clean_24_rec, kodak_dino_ref)

    unc_k24 = encode_uncoded(kodak_lat, unet, null_emb, alphas_cumprod, timesteps)
    clean_unc_m = evaluate_images_metrics(
        ev, kodak_512, decode_sd_latents(vae, unc_k24["x0_clean"]), kodak_dino_ref
    )
    kodak_bpg = build_bpg_payloads(kodak_512, bpg_max_bytes)

    n_e, n_m, n_l = best_uep_tuple
    blks_unif = [get_blk(1408, 2048), get_blk(1408, 2048), get_blk(1408, 2048)]
    blks_uep = [get_blk(1408, n_e), get_blk(1408, n_m), get_blk(1408, n_l)]
    blks_rev = [get_blk(1408, n_l), get_blk(1408, n_m), get_blk(1408, n_e)]  # exact reversed rates
    blks_perm = [
        get_blk(1408, n_m),
        get_blk(1408, n_l),
        get_blk(1408, n_e),
    ]  # exact cyclic permutation
    blks_bpg_r13 = [get_blk(1408, 2048)] * 3

    snrs_sweep = [-2.0, 0.0, 2.0, 4.0, 6.0, 8.0]
    seeds_3 = [101, 202, 303]
    arm_names = [
        "BPG_5GNR_FixedR13",
        "BPG_5GNR_LinkAdapted",
        "Uncoded_DDCM_Hard",
        "Uncoded_DDCM_Soft",
        "RepUEP_Soft_HDDCM",
        "Uniform_5GNR_LDPC_Hard",
        "Uniform_5GNR_LDPC_Soft",
        "Reverse_UEP_5GNR_LDPC_Soft",
        "Permuted_UEP_5GNR_LDPC_Soft",
        "Proposed_TrajUEP_5GNR_LDPC_UncalTau1",
        "Proposed_TrajUEP_5GNR_LDPC_Hard",
        "Proposed_TrajUEP_5GNR_LDPC_Soft",
    ]

    exp_p1a: dict[str, Any] = {}
    visual_plates_p1: dict[str, np.ndarray] = {
        "gt_kodak_512": (kodak_512[[0, 4, 14, 22]].cpu().numpy() * 255)
        .clip(0, 255)
        .astype(np.uint8)
    }

    for snr_v in snrs_sweep:
        skey = f"{snr_v:.0f}dB"
        per_arm_vecs: dict[str, dict[str, list[np.ndarray]]] = {
            a: {k: [] for k in ("psnr", "msssim", "lpips", "dino_cls", "fg_iou")} for a in arm_names
        }
        diagnostics: dict[str, list[float]] = {
            "bpg_r13_outage": [],
            "bpg_la_outage": [],
            "unif_stage_bler_early": [],
            "unif_stage_bler_mid": [],
            "unif_stage_bler_late": [],
            "uep_stage_bler_early": [],
            "uep_stage_bler_mid": [],
            "uep_stage_bler_late": [],
        }

        for sd in seeds_3:
            # 1) BPG Fixed R=1/3 & Link-Adapted
            rec_bpg_f, out_f = eval_bpg_5gnr_over_slot(kodak_bpg[528], blks_bpg_r13, snr_v, sd, dev)
            diagnostics["bpg_r13_outage"].append(out_f)
            rtag, a_la, mb_la = bpg_la_choice[skey]
            rec_bpg_la, out_la = eval_bpg_5gnr_over_slot(
                kodak_bpg[mb_la], [get_blk(a_la, 2048)] * 3, snr_v, sd, dev
            )
            diagnostics["bpg_la_outage"].append(out_la)

            # 2) Uncoded Hard & Soft (12,288 raw bits = 6,144 QPSK REs)
            z_unc_h = decode_uncoded_12288_rx(
                unc_k24["bits_12288"],
                unet,
                null_emb,
                alphas_cumprod,
                timesteps,
                snr_db=snr_v,
                seed=sd,
                hard=True,
            )
            z_unc_s = decode_uncoded_12288_rx(
                unc_k24["bits_12288"],
                unet,
                null_emb,
                alphas_cumprod,
                timesteps,
                snr_db=snr_v,
                seed=sd,
                hard=False,
            )

            # 3) Repetition-UEP Soft-HDDCM (6,144 QPSK REs -> isolates 5G NR LDPC coding gain)
            pl_rep = decode_rep_uep_6144(k24_stage_bits, snr_db=snr_v, seed=sd)
            z_rep = study.traj.reconstruct_latents(pl_rep, 0.0)

            # 4) Uniform 5G NR LDPC (Hard vs Soft)
            pl_unif, ok_unif = transmit_stages(k24_stage_bits, blks_unif, snr_v, sd, tau_star)
            diagnostics["unif_stage_bler_early"].append(float(1.0 - ok_unif[:, 0].mean()))
            diagnostics["unif_stage_bler_mid"].append(float(1.0 - ok_unif[:, 1].mean()))
            diagnostics["unif_stage_bler_late"].append(float(1.0 - ok_unif[:, 2].mean()))
            z_unif_h = study.traj.reconstruct_latents(pl_unif, 1.0)
            z_unif_s = study.traj.reconstruct_latents(pl_unif, 0.0)

            # 5) Negative Controls: Reverse-UEP & Permuted-UEP 5G NR LDPC
            pl_rev, _ = transmit_stages(k24_stage_bits, blks_rev, snr_v, sd, tau_star)
            z_rev_s = study.traj.reconstruct_latents(pl_rev, 0.0)
            pl_perm, _ = transmit_stages(k24_stage_bits, blks_perm, snr_v, sd, tau_star)
            z_perm_s = study.traj.reconstruct_latents(pl_perm, 0.0)

            # 6) Proposed Trajectory-UEP 5G NR LDPC (Uncalibrated tau=1, Hard gamma=1, Soft gamma=0)
            pl_uep_uncal, _ = transmit_stages(k24_stage_bits, blks_uep, snr_v, sd, tau_app=1.0)
            z_uep_uncal = study.traj.reconstruct_latents(pl_uep_uncal, 0.0)

            pl_uep, ok_uep = transmit_stages(k24_stage_bits, blks_uep, snr_v, sd, tau_star)
            diagnostics["uep_stage_bler_early"].append(float(1.0 - ok_uep[:, 0].mean()))
            diagnostics["uep_stage_bler_mid"].append(float(1.0 - ok_uep[:, 1].mean()))
            diagnostics["uep_stage_bler_late"].append(float(1.0 - ok_uep[:, 2].mean()))
            z_uep_h = study.traj.reconstruct_latents(pl_uep, 1.0)
            z_uep_s = study.traj.reconstruct_latents(pl_uep, 0.0)

            recs_map = {
                "BPG_5GNR_FixedR13": rec_bpg_f,
                "BPG_5GNR_LinkAdapted": rec_bpg_la,
                "Uncoded_DDCM_Hard": decode_sd_latents(vae, z_unc_h),
                "Uncoded_DDCM_Soft": decode_sd_latents(vae, z_unc_s),
                "RepUEP_Soft_HDDCM": decode_sd_latents(vae, z_rep),
                "Uniform_5GNR_LDPC_Hard": decode_sd_latents(vae, z_unif_h),
                "Uniform_5GNR_LDPC_Soft": decode_sd_latents(vae, z_unif_s),
                "Reverse_UEP_5GNR_LDPC_Soft": decode_sd_latents(vae, z_rev_s),
                "Permuted_UEP_5GNR_LDPC_Soft": decode_sd_latents(vae, z_perm_s),
                "Proposed_TrajUEP_5GNR_LDPC_UncalTau1": decode_sd_latents(vae, z_uep_uncal),
                "Proposed_TrajUEP_5GNR_LDPC_Hard": decode_sd_latents(vae, z_uep_h),
                "Proposed_TrajUEP_5GNR_LDPC_Soft": decode_sd_latents(vae, z_uep_s),
            }
            for aname, r_img in recs_map.items():
                mm = evaluate_images_metrics(ev, kodak_512, r_img, kodak_dino_ref)
                for mk in ("psnr", "msssim", "lpips", "dino_cls", "fg_iou"):
                    per_arm_vecs[aname][mk].append(mm[mk])
                if (
                    snr_v == 2.0
                    and sd == 101
                    and aname
                    in (
                        "BPG_5GNR_LinkAdapted",
                        "Uniform_5GNR_LDPC_Hard",
                        "Reverse_UEP_5GNR_LDPC_Soft",
                        "Proposed_TrajUEP_5GNR_LDPC_Hard",
                        "Proposed_TrajUEP_5GNR_LDPC_Soft",
                    )
                ):
                    visual_plates_p1[f"{aname}_2dB"] = (
                        (r_img[[0, 4, 14, 22]].cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
                    )

        seed_avg = {
            a: {
                mk: np.mean(np.stack(per_arm_vecs[a][mk], axis=0), axis=0)
                for mk in ("psnr", "msssim", "lpips", "dino_cls", "fg_iou")
            }
            for a in arm_names
        }
        arms_ci = {
            a: {
                mk: paired_bootstrap_ci(seed_avg[a][mk])
                for mk in ("psnr", "msssim", "lpips", "dino_cls", "fg_iou")
            }
            for a in arm_names
        }
        deltas_soft_vs = {
            b_a: {
                mk: paired_bootstrap_ci(
                    seed_avg["Proposed_TrajUEP_5GNR_LDPC_Soft"][mk], seed_avg[b_a][mk]
                )
                for mk in ("psnr", "msssim", "lpips", "dino_cls")
            }
            for b_a in (
                "BPG_5GNR_LinkAdapted",
                "RepUEP_Soft_HDDCM",
                "Uniform_5GNR_LDPC_Hard",
                "Uniform_5GNR_LDPC_Soft",
                "Reverse_UEP_5GNR_LDPC_Soft",
                "Permuted_UEP_5GNR_LDPC_Soft",
                "Proposed_TrajUEP_5GNR_LDPC_UncalTau1",
            )
        }
        exp_p1a[skey] = {
            "arms": arms_ci,
            "paired_deltas_proposed_soft_vs_baselines": deltas_soft_vs,
            "bler_and_outage_diagnostics": {k: float(np.mean(v)) for k, v in diagnostics.items()},
        }
        print(
            f"[Kodak][Kodak24 @ {skey}] PSNR: BPG_LA={arms_ci['BPG_5GNR_LinkAdapted']['psnr']['mean']:.2f} (out={np.mean(diagnostics['bpg_la_outage']) * 100:.0f}%) | "
            f"RepUEP={arms_ci['RepUEP_Soft_HDDCM']['psnr']['mean']:.2f} | "
            f"UnifHard={arms_ci['Uniform_5GNR_LDPC_Hard']['psnr']['mean']:.2f} | "
            f"UnifSoft={arms_ci['Uniform_5GNR_LDPC_Soft']['psnr']['mean']:.2f} | "
            f"RevUEP={arms_ci['Reverse_UEP_5GNR_LDPC_Soft']['psnr']['mean']:.2f} | "
            f"OursHard={arms_ci['Proposed_TrajUEP_5GNR_LDPC_Hard']['psnr']['mean']:.2f} (LPIPS={arms_ci['Proposed_TrajUEP_5GNR_LDPC_Hard']['lpips']['mean']:.4f}) | "
            f"OursSoft={arms_ci['Proposed_TrajUEP_5GNR_LDPC_Soft']['psnr']['mean']:.2f} dB (LPIPS={arms_ci['Proposed_TrajUEP_5GNR_LDPC_Soft']['lpips']['mean']:.4f})",
            flush=True,
        )

    return clean_24_m, clean_unc_m, exp_p1a, visual_plates_p1


def rdp_sweep(study, kodak, blks_uep, tau_star):
    vae = study.traj.vae
    kodak_512 = kodak.images
    kodak_dino_ref = kodak.dino
    k24_stage_bits = kodak.bits
    ev = study.ev
    seeds_3 = [101, 202, 303]
    print(
        "[Kodak][Step 3] Sweeping zero-bit receiver Distortion-Perception operator z_gamma on identical bitstreams...",
        flush=True,
    )
    exp_p1b_rdp: dict[str, Any] = {}
    for snr_r in [0.0, 2.0, 4.0]:
        skey = f"{snr_r:.0f}dB"
        exp_p1b_rdp[skey] = {
            "linear_interpolation_gamma": {},
            "temperature_sharpening_ablation": {},
        }
        pl_seeds = [
            transmit_stages(k24_stage_bits, blks_uep, snr_r, sd, tau_star)[0] for sd in seeds_3
        ]

        for gam in [0.00, 0.25, 0.50, 0.75, 1.00]:
            ms_l = []
            for pl_s in pl_seeds:
                z_g = study.traj.reconstruct_latents(pl_s, gam)
                ms_l.append(
                    evaluate_images_metrics(
                        ev, kodak_512, decode_sd_latents(vae, z_g), kodak_dino_ref
                    )
                )
            exp_p1b_rdp[skey]["linear_interpolation_gamma"][f"gamma_{gam:.2f}"] = {
                mk: float(np.mean([m[mk].mean() for m in ms_l]))
                for mk in ("psnr", "msssim", "lpips", "dino_cls")
            }

        for temp_t in [1.0, 0.5, 0.25]:
            ms_t = []
            for pl_s in pl_seeds:
                z_t = study.traj.reconstruct_latents(pl_s, 0.0, temp_sharpen=temp_t)
                ms_t.append(
                    evaluate_images_metrics(
                        ev, kodak_512, decode_sd_latents(vae, z_t), kodak_dino_ref
                    )
                )
            exp_p1b_rdp[skey]["temperature_sharpening_ablation"][f"T_{temp_t:.2f}"] = {
                mk: float(np.mean([m[mk].mean() for m in ms_t]))
                for mk in ("psnr", "msssim", "lpips", "dino_cls")
            }
        print(
            f"[Kodak][Zero-Bit RDP @ {skey}] {exp_p1b_rdp[skey]['linear_interpolation_gamma']}",
            flush=True,
        )

    return exp_p1b_rdp


def benchmark_ext100(study, bpg_la_choice, bpg_max_bytes, blks_unif, blks_uep, tau_star):
    blks_rev = blks_uep[::-1]
    vae = study.traj.vae
    unet = study.traj.unet
    null_emb = study.traj.emb
    alphas_cumprod = study.traj.alpha
    timesteps = study.traj.ts
    M_24 = [16] * 24 + [0] * 4
    dev = study.dev
    get_blk = study.get_blk
    ev = study.ev
    convnext = study.convnext
    print(
        "[Kodak][Step 4] Running 100-class ImageNet Ext100 generalization benchmark (with ConvNeXt-Tiny Top-1)...",
        flush=True,
    )
    ext_u8, ext_lbls = load_ext_cohort()
    if ext_u8.shape[1] != 3:
        ext_u8 = ext_u8.transpose(0, 3, 1, 2)
    ext100_256 = (
        torch.from_numpy(np.ascontiguousarray(ext_u8[:100])).to(dev, dtype=torch.float32) / 255.0
    )
    ext100_lbls = ext_lbls[:100]
    ext100_512 = F.interpolate(
        ext100_256, size=(512, 512), mode="bicubic", align_corners=False
    ).clamp(0, 1)
    ext100_dino_ref = ev.dino_tokens(ext100_256)

    # Encode Ext100 in batches of 25 to keep VRAM < 8 GiB
    ext_stage_chunks = []
    ext_clean_recs = []
    for b0 in range(0, 100, 25):
        lat_b = encode_sd_latents(vae, ext100_512[b0 : b0 + 25])
        tx_b = encode_ddcm_bitstream(lat_b, unet, null_emb, alphas_cumprod, timesteps, 24, M_24)
        ext_stage_chunks.append(pack_stages(tx_b["packets"]))
        ext_clean_recs.append(decode_sd_latents(vae, tx_b["x0_clean_codebook"]))
    ext100_stage_bits = np.concatenate(ext_stage_chunks, axis=0)
    ext100_clean_m = evaluate_images_metrics(
        ev, ext100_512, torch.cat(ext_clean_recs, dim=0), ext100_dino_ref, convnext, ext100_lbls
    )
    ext100_bpg = build_bpg_payloads(ext100_512, bpg_max_bytes)

    exp_p1c_ext100: dict[str, Any] = {
        "clean_ddcm_ceiling": {k: float(v.mean()) for k, v in ext100_clean_m.items()},
        "snrs": {},
    }
    for snr_e in [0.0, 4.0, 8.0]:
        skey = f"{snr_e:.0f}dB"
        rtag, a_la, mb_la = bpg_la_choice[skey]
        rec_bpg_e, out_e = eval_bpg_5gnr_over_slot(
            ext100_bpg[mb_la], [get_blk(a_la, 2048)] * 3, snr_e, seed=505, dev=dev
        )

        def run_batched_ddcm(blks_use: list[LDPCBlock], gam: float) -> torch.Tensor:
            pl_e, _ = transmit_stages(
                ext100_stage_bits, blks_use, snr_e, seed=505, tau_app=tau_star
            )
            outs_e = []
            for b0 in range(0, 100, 25):
                zb = study.traj.reconstruct_latents(pl_e[b0 : b0 + 25], gam)
                outs_e.append(decode_sd_latents(vae, zb))
            return torch.cat(outs_e, dim=0)

        arms_e = {
            "BPG_5GNR_LinkAdapted": rec_bpg_e,
            "Uniform_5GNR_LDPC_Hard": run_batched_ddcm(blks_unif, 1.0),
            "Uniform_5GNR_LDPC_Soft": run_batched_ddcm(blks_unif, 0.0),
            "Reverse_UEP_5GNR_LDPC_Soft": run_batched_ddcm(blks_rev, 0.0),
            "Proposed_TrajUEP_5GNR_LDPC_Hard": run_batched_ddcm(blks_uep, 1.0),
            "Proposed_TrajUEP_5GNR_LDPC_Soft": run_batched_ddcm(blks_uep, 0.0),
        }
        raw_e = {
            a: evaluate_images_metrics(ev, ext100_512, r_im, ext100_dino_ref, convnext, ext100_lbls)
            for a, r_im in arms_e.items()
        }
        ci_e = {a: {mk: paired_bootstrap_ci(v) for mk, v in raw_e[a].items()} for a in arms_e}
        deltas_e = {
            ba: {
                mk: paired_bootstrap_ci(raw_e["Proposed_TrajUEP_5GNR_LDPC_Soft"][mk], raw_e[ba][mk])
                for mk in ("psnr", "lpips", "dino_cls", "top1_acc")
            }
            for ba in (
                "BPG_5GNR_LinkAdapted",
                "Uniform_5GNR_LDPC_Hard",
                "Uniform_5GNR_LDPC_Soft",
                "Reverse_UEP_5GNR_LDPC_Soft",
            )
        }
        exp_p1c_ext100["snrs"][skey] = {
            "bpg_outage": out_e,
            "arms": ci_e,
            "paired_deltas_vs_proposed_soft": deltas_e,
        }
        print(
            f"[Kodak][Ext100 @ {skey}] PSNR/Top1: BPG={ci_e['BPG_5GNR_LinkAdapted']['psnr']['mean']:.2f}dB/{ci_e['BPG_5GNR_LinkAdapted']['top1_acc']['mean'] * 100:.1f}% | "
            f"UnifHard={ci_e['Uniform_5GNR_LDPC_Hard']['psnr']['mean']:.2f}dB/{ci_e['Uniform_5GNR_LDPC_Hard']['top1_acc']['mean'] * 100:.1f}% | "
            f"RevUEP={ci_e['Reverse_UEP_5GNR_LDPC_Soft']['psnr']['mean']:.2f}dB/{ci_e['Reverse_UEP_5GNR_LDPC_Soft']['top1_acc']['mean'] * 100:.1f}% | "
            f"OursHard={ci_e['Proposed_TrajUEP_5GNR_LDPC_Hard']['psnr']['mean']:.2f}dB/{ci_e['Proposed_TrajUEP_5GNR_LDPC_Hard']['top1_acc']['mean'] * 100:.1f}% | "
            f"OursSoft={ci_e['Proposed_TrajUEP_5GNR_LDPC_Soft']['psnr']['mean']:.2f}dB/{ci_e['Proposed_TrajUEP_5GNR_LDPC_Soft']['top1_acc']['mean'] * 100:.1f}%",
            flush=True,
        )

    return exp_p1c_ext100


def adaptive_sweep(study, kodak, tau_star, cal_bits, cal_512, cal_dino_ref):
    kodak_512 = kodak.images
    kodak_dino = kodak.dino
    k24_bits = kodak.bits
    ev = study.ev
    t0 = time.time()
    blks_unif = study.blocks(UNIFORM)
    blks_uep = study.blocks(UEP)
    blks_rev = blks_uep[::-1]
    cal_crossover = {}
    for snr_c in [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0]:
        pl_u, _ = transmit_stages(cal_bits, blks_unif, snr_c, seed=808, tau_app=tau_star)
        pl_p, _ = transmit_stages(cal_bits, blks_uep, snr_c, seed=808, tau_app=tau_star)
        mu = evaluate_images_metrics(ev, cal_512, study.traj.reconstruct(pl_u, 0.0), cal_dino_ref)
        mp = evaluate_images_metrics(ev, cal_512, study.traj.reconstruct(pl_p, 0.0), cal_dino_ref)
        cal_crossover[f"{snr_c:.0f}dB"] = {
            "cal_unif_psnr": float(mu["psnr"].mean()),
            "cal_uep_psnr": float(mp["psnr"].mean()),
            "uep_minus_unif_db": float(mp["psnr"].mean() - mu["psnr"].mean()),
        }
    # Determine switching threshold strictly from Cal16: lowest SNR where Uniform >= UEP
    snr_grid_cal = [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0]
    switch_thresh_db = next(
        (s for s in snr_grid_cal if cal_crossover[f"{s:.0f}dB"]["uep_minus_unif_db"] <= 0.0), 2.0
    )
    print(
        f"[Adaptive][Cal16] Zero-Leakage 1-Bit Switching Threshold tau_SNR* = {switch_thresh_db:.1f} dB | {cal_crossover}",
        flush=True,
    )

    seeds_3 = [101, 202, 303]
    kodak_1db_and_adaptive: dict[str, Any] = {}
    for snr_v in [-2.0, 0.0, 1.0, 2.0, 4.0, 6.0, 8.0]:
        skey = f"{snr_v:.0f}dB"
        vecs = {
            a: {"psnr": [], "msssim": [], "lpips": [], "dino_cls": []}
            for a in (
                "Uniform_Hard",
                "Uniform_Soft",
                "Reverse_UEP_Soft",
                "Fixed_TrajUEP_Soft",
                "Adaptive_1Bit_IdealCSIT",
                "Adaptive_1Bit_Noisy1p5dB",
            )
        }
        blers = {
            "unif_early": [],
            "unif_mid": [],
            "unif_late": [],
            "uep_early": [],
            "uep_mid": [],
            "uep_late": [],
        }

        for sd in seeds_3:
            pl_unif, ok_u = transmit_stages(k24_bits, blks_unif, snr_v, sd, tau_star)
            pl_uep, ok_p = transmit_stages(k24_bits, blks_uep, snr_v, sd, tau_star)
            pl_rev, _ = transmit_stages(k24_bits, blks_rev, snr_v, sd, tau_star)
            blers["unif_early"].append(float(1.0 - ok_u[:, 0].mean()))
            blers["unif_mid"].append(float(1.0 - ok_u[:, 1].mean()))
            blers["unif_late"].append(float(1.0 - ok_u[:, 2].mean()))
            blers["uep_early"].append(float(1.0 - ok_p[:, 0].mean()))
            blers["uep_mid"].append(float(1.0 - ok_p[:, 1].mean()))
            blers["uep_late"].append(float(1.0 - ok_p[:, 2].mean()))

            # Ideal 1-bit feedback selects UEP if snr_v < switch_thresh_db else Uniform
            pl_adap_ideal = pl_uep if snr_v < switch_thresh_db else pl_unif

            # Noisy 1-bit feedback: per-frame SNR estimate hat_snr = snr_v + N(0, 1.5^2 dB)
            rng_n = np.random.default_rng(sd * 919 + int((snr_v + 10) * 10))
            snr_est = snr_v + rng_n.normal(0.0, 1.5, size=(24,))
            use_uep_mask = snr_est < switch_thresh_db
            pl_adap_noisy = np.where(use_uep_mask[:, None, None], pl_uep, pl_unif)

            recs = {
                "Uniform_Hard": study.traj.reconstruct(pl_unif, 1.0),
                "Uniform_Soft": study.traj.reconstruct(pl_unif, 0.0),
                "Reverse_UEP_Soft": study.traj.reconstruct(pl_rev, 0.0),
                "Fixed_TrajUEP_Soft": study.traj.reconstruct(pl_uep, 0.0),
                "Adaptive_1Bit_IdealCSIT": study.traj.reconstruct(pl_adap_ideal, 0.0),
                "Adaptive_1Bit_Noisy1p5dB": study.traj.reconstruct(pl_adap_noisy, 0.0),
            }
            for an, rim in recs.items():
                mm = evaluate_images_metrics(ev, kodak_512, rim, kodak_dino)
                for mk in ("psnr", "msssim", "lpips", "dino_cls"):
                    vecs[an][mk].append(mm[mk])

        avg = {
            a: {
                mk: np.mean(np.stack(vecs[a][mk], 0), 0)
                for mk in ("psnr", "msssim", "lpips", "dino_cls")
            }
            for a in vecs
        }
        kodak_1db_and_adaptive[skey] = {
            "arms": {
                a: {
                    mk: paired_bootstrap_ci(avg[a][mk])
                    for mk in ("psnr", "msssim", "lpips", "dino_cls")
                }
                for a in avg
            },
            "delta_adaptive_noisy_vs_unif_soft": {
                mk: paired_bootstrap_ci(
                    avg["Adaptive_1Bit_Noisy1p5dB"][mk], avg["Uniform_Soft"][mk]
                )
                for mk in ("psnr", "lpips", "dino_cls")
            },
            "delta_adaptive_ideal_vs_unif_soft": {
                mk: paired_bootstrap_ci(avg["Adaptive_1Bit_IdealCSIT"][mk], avg["Uniform_Soft"][mk])
                for mk in ("psnr", "lpips", "dino_cls")
            },
            "delta_fixed_uep_vs_unif_soft": {
                mk: paired_bootstrap_ci(avg["Fixed_TrajUEP_Soft"][mk], avg["Uniform_Soft"][mk])
                for mk in ("psnr", "lpips", "dino_cls")
            },
            "stage_bler": {k: float(np.mean(v)) for k, v in blers.items()},
        }
        print(
            f"[Adaptive @ {skey}] PSNR: UnifHard={avg['Uniform_Hard']['psnr'].mean():.2f} | "
            f"UnifSoft={avg['Uniform_Soft']['psnr'].mean():.2f} | RevUEP={avg['Reverse_UEP_Soft']['psnr'].mean():.2f} | "
            f"FixedUEP={avg['Fixed_TrajUEP_Soft']['psnr'].mean():.2f} | "
            f"Adap1Bit(Ideal)={avg['Adaptive_1Bit_IdealCSIT']['psnr'].mean():.2f} | "
            f"Adap1Bit(Noisy+-1.5dB)={avg['Adaptive_1Bit_Noisy1p5dB']['psnr'].mean():.2f} dB",
            flush=True,
        )

    # 3) Paired 95% CI on Zero-Bit Receiver RDP Interior Pareto Point (gamma=0.75 vs gamma=0.00 at 4 dB)
    rdp_paired_ci_4db = {}
    g_vecs: dict[float, dict[str, list[np.ndarray]]] = {
        g: {mk: [] for mk in ("psnr", "msssim", "lpips", "dino_cls")} for g in (0.0, 0.5, 0.75, 1.0)
    }
    for sd in seeds_3:
        pl_4, _ = transmit_stages(k24_bits, blks_uep, 4.0, sd, tau_star)
        for g in (0.0, 0.5, 0.75, 1.0):
            mm = evaluate_images_metrics(ev, kodak_512, study.traj.reconstruct(pl_4, g), kodak_dino)
            for mk in ("psnr", "msssim", "lpips", "dino_cls"):
                g_vecs[g][mk].append(mm[mk])
    g_avg = {
        g: {
            mk: np.mean(np.stack(g_vecs[g][mk], 0), 0)
            for mk in ("psnr", "msssim", "lpips", "dino_cls")
        }
        for g in g_vecs
    }
    rdp_paired_ci_4db = {
        "gamma075_minus_gamma000": {
            mk: paired_bootstrap_ci(g_avg[0.75][mk], g_avg[0.0][mk])
            for mk in ("psnr", "msssim", "lpips", "dino_cls")
        },
        "gamma050_minus_gamma000": {
            mk: paired_bootstrap_ci(g_avg[0.5][mk], g_avg[0.0][mk])
            for mk in ("psnr", "msssim", "lpips", "dino_cls")
        },
        "gamma100_minus_gamma000": {
            mk: paired_bootstrap_ci(g_avg[1.0][mk], g_avg[0.0][mk])
            for mk in ("psnr", "msssim", "lpips", "dino_cls")
        },
    }
    print(
        f"[Adaptive][4dB RDP Paired 95% CI gamma=0.75 - gamma=0.00]: {rdp_paired_ci_4db['gamma075_minus_gamma000']}",
        flush=True,
    )

    atomic_json_dump(
        RESULTS / "adaptive_7snr.json",
        {
            "cal16_zero_leakage_switching_threshold_db": switch_thresh_db,
            "cal16_crossover_table": cal_crossover,
            "kodak24_full_7snr_and_1bit_adaptive": kodak_1db_and_adaptive,
            "rdp_4db_paired_bootstrap_ci": rdp_paired_ci_4db,
            "elapsed_sec": time.time() - t0,
        },
    )
    print(f"[Adaptive] DONE in {time.time() - t0:.1f}s", flush=True)


def main():
    t0 = time.time()
    study = Study(classification=True)
    (
        cal_fit,
        cal_uep_scores,
        best_uep_tuple,
        bpg_la_choice,
        bpg_max_bytes,
        cal_bits,
        cal_512,
        cal_dino_ref,
    ) = calibrate(study)
    tau_star = cal_fit["tau_app_star"]
    kodak = Kodak(study)
    clean_24_m, clean_unc_m, exp_p1a, visual_plates_p1 = benchmark_kodak(
        study, kodak, best_uep_tuple, bpg_la_choice, bpg_max_bytes, tau_star
    )
    blks_uep = study.blocks(best_uep_tuple)
    exp_p1b_rdp = rdp_sweep(study, kodak, blks_uep, tau_star)
    exp_p1c_ext100 = benchmark_ext100(
        study, bpg_la_choice, bpg_max_bytes, study.blocks(UNIFORM), blks_uep, tau_star
    )
    final_summary = {
        "paper": "Trajectory_UEP_3GPP_5GNR_LDPC_Soft_HDDCM",
        "target_venues": ["IEEE JSAC", "IEEE TWC"],
        "strict_iso_budget": {
            "n_re_qpsk_symbols": N_RE_TOTAL,
            "n_coded_bits": N_CODED_BITS_TOTAL,
            "bpp_on_512x512": N_CODED_BITS_TOTAL / (512.0 * 512.0),
            "cbr_on_512x512": N_RE_TOTAL / (3.0 * 512.0 * 512.0),
            "ldpc_standard": "3GPP TS 38.212 Base Graph 2 (Zc=144, C=1, CRC-attached, 25 layered BP iterations)",
            "fading_channel": "4-Subband Distributed VRB Rayleigh Block-Fading QPSK (strictly paired realizations)",
        },
        "zero_leakage_calibration_cal16": {
            "app_llr_calibration": cal_fit,
            "uep_candidate_selection": cal_uep_scores,
            "frozen_winning_uep_re_tuple": list(best_uep_tuple),
            "frozen_bpg_link_adaptation": bpg_la_choice,
        },
        "clean_codebook_ceilings_kodak24": {
            "ddcm_24x16_4224_infobits": {k: float(v.mean()) for k, v in clean_24_m.items()},
            "uncoded_ddcm_24x64_12288_rawbits": {
                k: float(v.mean()) for k, v in clean_unc_m.items()
            },
        },
        "exp_p1a_kodak24_main_benchmark": exp_p1a,
        "exp_p1b_zero_bit_continuous_rdp": exp_p1b_rdp,
        "exp_p1c_ext100_imagenet_generalization": exp_p1c_ext100,
        "elapsed_sec": time.time() - t0,
    }
    atomic_json_dump(RESULTS / "kodak24_main.json", final_summary)
    np.savez_compressed(RESULTS / "visual_plates.npz", **visual_plates_p1)
    print(f"[Kodak] ALL EXPERIMENTS COMPLETED SUCCESSFULLY in {time.time() - t0:.1f}s", flush=True)

    adaptive_sweep(study, kodak, tau_star, cal_bits, cal_512, cal_dino_ref)


if __name__ == "__main__":
    main()
