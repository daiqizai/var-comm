#!/usr/bin/env python3
"""Matched-RE baselines, multi-CBR, 16-QAM and wideband TDL-C experiments."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from nr_soft_ddcm.baselines import (
    bpg_reconstructions,
    build_bpg_payloads,
    build_orthonormal_dct_1d,
    eval_bpg_5gnr_over_slot,
    eval_sdvae_analog_and_digital_6144,
    eval_swinjscc_analog_rayleigh,
    load_official_swinjscc_512,
    packetize_bpg,
)
from nr_soft_ddcm.datasets import (
    load_ext_cohort,
)
from nr_soft_ddcm.ddcm_trajectory import (
    decode_sd_latents,
    encode_ddcm_bitstream,
    encode_sd_latents,
    pack_stages,
    reconstruct_from_post_llrs,
)
from nr_soft_ddcm.env import RESULTS
from nr_soft_ddcm.experiment import Kodak, Study, atomic_json_dump
from nr_soft_ddcm.ldpc_3gpp import (
    LDPCBlock,
)
from nr_soft_ddcm.link import (
    UEP,
    UNIFORM,
    decode_slot,
    encode_slot,
)
from nr_soft_ddcm.metrics import (
    paired_bootstrap_ci,
)
from nr_soft_ddcm.phy_ofdm_3gpp import (
    Wideband3GPPNRChannel,
    air_interface_nr_mimo,
    build_3gpp_qam_constellation,
    build_nr_type1_dmrs_positions,
    demap_heteroscedastic_logsumexp_llrs,
    modulate_bits_to_qam,
    rayleigh_16qam,
    rayleigh_qpsk,
    wiener_2d_estimate_nr_channel,
)


def cross_kodak(study, kodak, fit_models, swin, nested_96, F64, kodak_bpg, bpg_map):
    vae = study.traj.vae
    kodak_512 = kodak.images
    kodak_lat = kodak.latent
    kodak_dino = kodak.dino
    kodak_clip = kodak.clip
    k24_bits = kodak.bits
    s_blks_unif = study.blocks(UNIFORM)
    s_blks_uep = study.blocks(UEP)
    dl_lib = study.dl_lib
    dev = study.dev
    rich_ev = study.rich_ev
    exp_d5_kodak: dict[str, Any] = {}
    visual_cross_d5: dict[str, np.ndarray] = {
        "gt_kodak_512": (kodak_512[[0, 4, 14, 22]].cpu().numpy() * 255)
        .clip(0, 255)
        .astype(np.uint8)
    }

    for snr_v in [-2.0, 0.0, 2.0, 4.0, 8.0]:
        skey = f"{snr_v:.0f}dB"
        mkeys = ("psnr", "msssim", "lpips", "dists", "clip_i", "dino_cls")
        arm_names = [
            "BPG_5GNR_LDPC_6144RE",
            "Quantized_SDVAE_5GNR_LDPC_6144RE",
            "Analog_SDVAE_DCTLMMSE_6144Sym",
            "Analog_SwinJSCC_Iso6144Sym_CBR1_128",
            "Ref_Analog_SwinJSCC_Native16384Sym_CBR1_48",
            "Ours_NR_Adaptive_M3_Soft_Gamma0",
            "Ours_NR_Adaptive_M3_SweetSpot_Gamma075",
            "Ours_NR_Adaptive_M3_Percep_Gamma1",
        ]
        vecs = {a: {mk: [] for mk in mkeys} for a in arm_names}
        blks_adap = s_blks_uep if snr_v < 2.0 else s_blks_unif

        for sd in [101, 202, 303]:
            a_la, mb_la = bpg_map[snr_v]
            rec_bpg, _ = eval_bpg_5gnr_over_slot(
                kodak_bpg[mb_la], [LDPCBlock(a_la, 2048, dl_lib, 25)] * 3, snr_v, sd, dev
            )
            rec_vae_ana, rec_vae_dig = eval_sdvae_analog_and_digital_6144(
                vae, kodak_lat, F64, s_blks_unif, fit_models, snr_v, sd
            )
            rec_swin_iso = eval_swinjscc_analog_rayleigh(swin, nested_96, kodak_512, 12, snr_v, sd)
            rec_swin_ref = eval_swinjscc_analog_rayleigh(swin, nested_96, kodak_512, 32, snr_v, sd)

            channel = rayleigh_qpsk(encode_slot(k24_bits, blks_adap), snr_v, sd)
            _, pl_m3, _ = decode_slot(channel, blks_adap, fit_models)

            rec_g0 = study.traj.reconstruct(pl_m3, 0.0)
            rec_g75 = study.traj.reconstruct(pl_m3, 0.75)
            rec_g1 = study.traj.reconstruct(pl_m3, 1.0)

            rmap = {
                "BPG_5GNR_LDPC_6144RE": rec_bpg,
                "Quantized_SDVAE_5GNR_LDPC_6144RE": rec_vae_dig,
                "Analog_SDVAE_DCTLMMSE_6144Sym": rec_vae_ana,
                "Analog_SwinJSCC_Iso6144Sym_CBR1_128": rec_swin_iso,
                "Ref_Analog_SwinJSCC_Native16384Sym_CBR1_48": rec_swin_ref,
                "Ours_NR_Adaptive_M3_Soft_Gamma0": rec_g0,
                "Ours_NR_Adaptive_M3_SweetSpot_Gamma075": rec_g75,
                "Ours_NR_Adaptive_M3_Percep_Gamma1": rec_g1,
            }
            for an, rim in rmap.items():
                mm = rich_ev.evaluate(kodak_512, rim, kodak_dino, kodak_clip)
                for mk in mkeys:
                    vecs[an][mk].append(mm[mk])
                if snr_v in (0.0, 2.0) and sd == 101:
                    visual_cross_d5[f"{an}_{skey}"] = (
                        (rim[[0, 4, 14, 22]].cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
                    )

        avg = {a: {mk: np.mean(np.stack(vecs[a][mk], 0), 0) for mk in mkeys} for a in arm_names}
        exp_d5_kodak[skey] = {
            "arms": {a: {mk: paired_bootstrap_ci(avg[a][mk]) for mk in mkeys} for a in arm_names},
            "paired_deltas_ours_g075_vs_iso_baselines": {
                ba: {
                    mk: paired_bootstrap_ci(
                        avg["Ours_NR_Adaptive_M3_SweetSpot_Gamma075"][mk], avg[ba][mk]
                    )
                    for mk in ("psnr", "lpips", "dists", "dino_cls")
                }
                for ba in (
                    "BPG_5GNR_LDPC_6144RE",
                    "Quantized_SDVAE_5GNR_LDPC_6144RE",
                    "Analog_SDVAE_DCTLMMSE_6144Sym",
                    "Analog_SwinJSCC_Iso6144Sym_CBR1_128",
                )
            },
        }
        print(
            f"[Exp D5 Kodak24 @ {skey}] PSNR / LPIPS / DINO:\n"
            f"  QuantSDVAE+LDPC : {avg['Quantized_SDVAE_5GNR_LDPC_6144RE']['psnr'].mean():.2f} / {avg['Quantized_SDVAE_5GNR_LDPC_6144RE']['lpips'].mean():.3f} / {avg['Quantized_SDVAE_5GNR_LDPC_6144RE']['dino_cls'].mean():.3f}\n"
            f"  AnalogSDVAE     : {avg['Analog_SDVAE_DCTLMMSE_6144Sym']['psnr'].mean():.2f} / {avg['Analog_SDVAE_DCTLMMSE_6144Sym']['lpips'].mean():.3f} / {avg['Analog_SDVAE_DCTLMMSE_6144Sym']['dino_cls'].mean():.3f}\n"
            f"  SwinJSCC(Iso128): {avg['Analog_SwinJSCC_Iso6144Sym_CBR1_128']['psnr'].mean():.2f} / {avg['Analog_SwinJSCC_Iso6144Sym_CBR1_128']['lpips'].mean():.3f} / {avg['Analog_SwinJSCC_Iso6144Sym_CBR1_128']['dino_cls'].mean():.3f}\n"
            f"  Ours(g=0/0.75/1): {avg['Ours_NR_Adaptive_M3_Soft_Gamma0']['psnr'].mean():.2f}..{avg['Ours_NR_Adaptive_M3_Percep_Gamma1']['psnr'].mean():.2f} / "
            f"{avg['Ours_NR_Adaptive_M3_SweetSpot_Gamma075']['lpips'].mean():.3f}..{avg['Ours_NR_Adaptive_M3_Percep_Gamma1']['lpips'].mean():.3f} / "
            f"{avg['Ours_NR_Adaptive_M3_SweetSpot_Gamma075']['dino_cls'].mean():.3f}..{avg['Ours_NR_Adaptive_M3_Percep_Gamma1']['dino_cls'].mean():.3f}",
            flush=True,
        )

    return exp_d5_kodak, visual_cross_d5


def cross_ext100(study, fit_models, swin, nested_96, F64):
    vae = study.traj.vae
    unet = study.traj.unet
    null_emb = study.traj.emb
    alphas_cumprod = study.traj.alpha
    timesteps = study.traj.ts
    M_24 = [16] * 24 + [0] * 4
    s_blks_unif = study.blocks(UNIFORM)
    s_blks_uep = study.blocks(UEP)
    dev = study.dev
    ev = study.ev
    rich_ev = study.rich_ev
    convnext = study.convnext
    ext_u8, ext_lbls = load_ext_cohort()
    if ext_u8.shape[1] != 3:
        ext_u8 = ext_u8.transpose(0, 3, 1, 2)
    ext100_512 = F.interpolate(
        torch.from_numpy(np.ascontiguousarray(ext_u8[:100])).to(dev, dtype=torch.float32) / 255.0,
        size=(512, 512),
        mode="bicubic",
        align_corners=False,
    ).clamp(0, 1)
    ext100_lbls = ext_lbls[:100]
    ext100_dino = ev.dino_tokens(
        F.interpolate(ext100_512, size=(256, 256), mode="bicubic", align_corners=False)
    )
    ext100_clip = rich_ev.encode_clip_img(ext100_512)
    ext100_lat = torch.cat(
        [encode_sd_latents(vae, ext100_512[i : i + 25]) for i in range(0, 100, 25)], 0
    )
    ext100_bits = np.concatenate(
        [
            pack_stages(
                encode_ddcm_bitstream(
                    ext100_lat[i : i + 25], unet, null_emb, alphas_cumprod, timesteps, 24, M_24
                )["packets"]
            )
            for i in range(0, 100, 25)
        ],
        0,
    )
    mean_im = torch.tensor([0.485, 0.456, 0.406], device=dev)[None, :, None, None]
    std_im = torch.tensor([0.229, 0.224, 0.225], device=dev)[None, :, None, None]

    def cls_top1(rec_t: torch.Tensor) -> np.ndarray:
        x224 = (
            F.interpolate(rec_t.clamp(0, 1), size=(224, 224), mode="bicubic", align_corners=False)
            - mean_im
        ) / std_im
        pr = torch.cat([convnext(xb).argmax(dim=-1) for xb in x224.split(25)], 0).cpu().numpy()
        return (pr == ext100_lbls).astype(np.float32)

    exp_d5_ext100: dict[str, Any] = {}
    for snr_e in [0.0, 4.0]:
        skey = f"{snr_e:.0f}dB"
        r_va, r_vd = eval_sdvae_analog_and_digital_6144(
            vae, ext100_lat, F64, s_blks_unif, fit_models, snr_e, 505
        )
        r_sw_iso = eval_swinjscc_analog_rayleigh(swin, nested_96, ext100_512, 12, snr_e, 505)
        blks_e = s_blks_uep if snr_e < 2.0 else s_blks_unif
        channel = rayleigh_qpsk(encode_slot(ext100_bits, blks_e), snr_e, 505)
        _, pl_em, _ = decode_slot(channel, blks_e, fit_models)
        r_ours_75 = torch.cat(
            [study.traj.reconstruct(pl_em[i : i + 25], 0.75) for i in range(0, 100, 25)], 0
        )
        r_ours_1 = torch.cat(
            [study.traj.reconstruct(pl_em[i : i + 25], 1.0) for i in range(0, 100, 25)], 0
        )

        arms_ex = {
            "Quantized_SDVAE_5GNR_LDPC": r_vd,
            "Analog_SDVAE_DCTLMMSE": r_va,
            "Analog_SwinJSCC_Iso6144Sym": r_sw_iso,
            "Ours_NR_Adaptive_M3_Gamma075": r_ours_75,
            "Ours_NR_Adaptive_M3_Gamma1": r_ours_1,
        }
        exp_d5_ext100[skey] = {}
        for an, rim in arms_ex.items():
            mm = rich_ev.evaluate(ext100_512, rim, ext100_dino, ext100_clip)
            mm["top1_acc"] = cls_top1(rim)
            exp_d5_ext100[skey][an] = {mk: paired_bootstrap_ci(v) for mk, v in mm.items()}
        print(
            f"[Exp D5 Ext100 @ {skey}] Top-1 / LPIPS: QuantSDVAE={exp_d5_ext100[skey]['Quantized_SDVAE_5GNR_LDPC']['top1_acc']['mean'] * 100:.1f}%/{exp_d5_ext100[skey]['Quantized_SDVAE_5GNR_LDPC']['lpips']['mean']:.3f} | "
            f"AnalogSDVAE={exp_d5_ext100[skey]['Analog_SDVAE_DCTLMMSE']['top1_acc']['mean'] * 100:.1f}%/{exp_d5_ext100[skey]['Analog_SDVAE_DCTLMMSE']['lpips']['mean']:.3f} | "
            f"SwinIso={exp_d5_ext100[skey]['Analog_SwinJSCC_Iso6144Sym']['top1_acc']['mean'] * 100:.1f}%/{exp_d5_ext100[skey]['Analog_SwinJSCC_Iso6144Sym']['lpips']['mean']:.3f} | "
            f"Ours(g=1)={exp_d5_ext100[skey]['Ours_NR_Adaptive_M3_Gamma1']['top1_acc']['mean'] * 100:.1f}%/{exp_d5_ext100[skey]['Ours_NR_Adaptive_M3_Gamma1']['lpips']['mean']:.3f}",
            flush=True,
        )

    return exp_d5_ext100


def multi_cbr(study, kodak, fit_models):
    vae = study.traj.vae
    unet = study.traj.unet
    null_emb = study.traj.emb
    alphas_cumprod = study.traj.alpha
    timesteps = study.traj.ts
    kodak_512 = kodak.images
    kodak_lat = kodak.latent
    kodak_dino = kodak.dino
    kodak_clip = kodak.clip
    dl_lib = study.dl_lib
    rich_ev = study.rich_ev
    cbr_configs = [
        (
            "CBR_1_256_3072RE",
            3072,
            8,
            96,
            (1344, 1024, 704),
        ),  # M=8 (K=2048 -> 12b*8=96b/step * 8 = 768 info bits/stage), sum RE = 3072
        (
            "CBR_1_128_6144RE",
            6144,
            16,
            176,
            (2688, 2048, 1408),
        ),  # M=16 (K=1024 -> 11b*16=176b/step * 8 = 1408 info bits/stage), sum RE = 6144
        (
            "CBR_3_256_9216RE",
            9216,
            32,
            320,
            (4032, 3072, 2112),
        ),  # M=32 (K=512 -> 10b*32=320b/step * 8 = 2560 info bits/stage), sum RE = 9216
        ("CBR_1_64_12288RE", 12288, 64, 576, (5376, 4096, 2816)),  # BG1 carries the 4608-bit stage.
    ]
    exp_d6_cbr: dict[str, Any] = {}
    for ctag, n_re_tot, m_blk, bits_per_step, uep_tup in cbr_configs:
        A_st = 8 * bits_per_step
        M_sched = [m_blk] * 24 + [0] * 4
        tx_c = encode_ddcm_bitstream(
            kodak_lat, unet, null_emb, alphas_cumprod, timesteps, 24, M_sched
        )
        st_arr = pack_stages(tx_c["packets"])
        clean_m = rich_ev.evaluate(
            kodak_512, decode_sd_latents(vae, tx_c["x0_clean_codebook"]), kodak_dino, kodak_clip
        )
        exp_d6_cbr[ctag] = {
            "n_re_qpsk": n_re_tot,
            "cbr": n_re_tot / (3.0 * 512.0 * 512.0),
            "info_bits_total": 3 * A_st,
            "clean_ceiling": {k: float(v.mean()) for k, v in clean_m.items()},
            "snrs": {},
        }
        unif_re = n_re_tot // 3
        b_unif = [LDPCBlock(A_st, unif_re, dl_lib, q=2) for _ in range(3)]
        b_uep = [LDPCBlock(A_st, r_i, dl_lib, q=2) for r_i in uep_tup]

        for snr_c in [0.0, 4.0]:
            blks_use = b_uep if snr_c < 2.0 else b_unif
            coded_c = np.concatenate(
                [blks_use[s].encode_batch(st_arr[:, s, :]) for s in range(3)], axis=1
            )

            _, pl_cm, _ = decode_slot(rayleigh_qpsk(coded_c, snr_c, 101), blks_use, fit_models)
            xt = reconstruct_from_post_llrs(
                pl_cm, unet, null_emb, alphas_cumprod, timesteps, blocks=m_blk, gamma_rdp=0.75
            )
            mm_c = rich_ev.evaluate(kodak_512, decode_sd_latents(vae, xt), kodak_dino, kodak_clip)
            exp_d6_cbr[ctag]["snrs"][f"{snr_c:.0f}dB"] = {
                k: float(v.mean()) for k, v in mm_c.items()
            }
        print(
            f"[Exp D6 Multi-CBR {ctag}] Clean PSNR={clean_m['psnr'].mean():.2f}/LPIPS={clean_m['lpips'].mean():.3f} | 0dB={exp_d6_cbr[ctag]['snrs']['0dB']['psnr']:.2f} | 4dB={exp_d6_cbr[ctag]['snrs']['4dB']['psnr']:.2f} dB",
            flush=True,
        )

    return exp_d6_cbr


def qam_sweep(study, kodak, fit_models, blks16_uep, blks16_unif):
    vae = study.traj.vae
    kodak_512 = kodak.images
    kodak_dino = kodak.dino
    kodak_clip = kodak.clip
    k24_bits = kodak.bits
    rich_ev = study.rich_ev
    exp_d6_16qam: dict[str, Any] = {}
    for snr16 in [4.0, 6.0, 8.0, 10.0, 12.0]:
        skey = f"{snr16:.0f}dB"
        res_16 = {}
        for an16, blks_16, gam16 in [
            ("Uniform_16QAM_Hard", blks16_unif, 1.0),
            ("Uniform_16QAM_Soft", blks16_unif, 0.0),
            ("TrajUEP_16QAM_Soft", blks16_uep, 0.0),
            ("TrajUEP_16QAM_Gamma075", blks16_uep, 0.75),
        ]:
            coded16 = np.concatenate(
                [blks_16[s].encode_batch(k24_bits[:, s, :]) for s in range(3)], axis=1
            )  # [24, 12288]

            channel = rayleigh_16qam(coded16, snr16, 202)
            model = "M1_Scalar" if "Hard" in an16 else "M3_Syndrome_Dispersion"
            _, post, _ = decode_slot(channel, blks_16, fit_models, model)
            z16 = study.traj.reconstruct_latents(post, gam16)
            mm16 = rich_ev.evaluate(kodak_512, decode_sd_latents(vae, z16), kodak_dino, kodak_clip)
            res_16[an16] = {k: float(v.mean()) for k, v in mm16.items()}
        exp_d6_16qam[skey] = res_16
        print(
            f"[Exp D6 16-QAM CBR=1/256 @ {skey}] UnifHard={res_16['Uniform_16QAM_Hard']['psnr']:.2f} | UnifSoft={res_16['Uniform_16QAM_Soft']['psnr']:.2f} | UEP_Soft={res_16['TrajUEP_16QAM_Soft']['psnr']:.2f} | UEP_g075={res_16['TrajUEP_16QAM_Gamma075']['psnr']:.2f} dB (LPIPS={res_16['TrajUEP_16QAM_Gamma075']['lpips']:.3f})",
            flush=True,
        )

    return exp_d6_16qam


def tdlc_qpsk(study, kodak, fit_models, kodak_bpg, bpg_map):
    kodak_512 = kodak.images
    kodak_dino = kodak.dino
    kodak_clip = kodak.clip
    k24_bits = kodak.bits
    s_blks_unif = study.blocks(UNIFORM)
    s_blks_uep = study.blocks(UEP)
    dl_lib = study.dl_lib
    dev = study.dev
    rich_ev = study.rich_ev
    print(
        "[Exp D7] Running Authentic 3GPP TR 38.901 TDL-C (300ns, 30kHz SCS, 4.5GHz, 60km/h) + Type-1 DMRS CSI...",
        flush=True,
    )
    # 14 OFDM symbols (2 Type-1 Comb-2 DMRS pilot symbols -> 14.29% pilot overhead; 12 data symbols x 43 PRBs x 12 SC = 6,192 data REs, first 6,144 carry payload)
    p_blks, d_pos = build_nr_type1_dmrs_positions(14, "1+1")
    N_PRB_SLOT = 43  # 12 * 43 * 12 = 6,192 data REs >= 6,144
    const_qpsk, lbl_qpsk = build_3gpp_qam_constellation(2)

    exp_d7_tdlc: dict[str, Any] = {
        "phy_parameters": {
            "channel_model": "3GPP TR 38.901 TDL-C NLOS (24 multipath taps)",
            "carrier_freq_ghz": 4.5,
            "subcarrier_spacing_khz": 30.0,
            "delay_spread_ns": 300.0,
            "velocity_kmh": 60.0,
            "slot_ofdm_symbols": 14,
            "dmrs_config": "3GPP TS 38.211 Type-1 Comb-2 (1+1 symbols = 2/14 = 14.29% pilot overhead)",
            "n_prb": N_PRB_SLOT,
            "active_payload_res": 6144,
        },
        "configs": {},
    }

    for nr_ant in [1, 2]:  # 1x1 SISO & 1x2 SIMO MRC
        ch_3gpp = Wideband3GPPNRChannel(
            nt=1,
            nr=nr_ant,
            n_prb=N_PRB_SLOT,
            scs_hz=30e3,
            fc_hz=4.5e9,
            delay_spread_s=300e-9,
            profile="TDL-C",
            m_tot_syms=14,
            device=dev,
        )
        snr_list = [0.0, 2.0, 4.0, 8.0] if nr_ant == 1 else [-2.0, 0.0, 2.0, 4.0]
        cfg_tag = f"Nt1_Nr{nr_ant}_TDLC_60kmh"
        exp_d7_tdlc["configs"][cfg_tag] = {}

        for snr_t in snr_list:
            skey = f"{snr_t:.0f}dB"
            blks_t = s_blks_uep if (snr_t + (3.0 if nr_ant == 2 else 0.0)) < 2.0 else s_blks_unif
            coded_t = np.concatenate(
                [blks_t[s].encode_batch(k24_bits[:, s, :]) for s in range(3)], axis=1
            )  # [24, 12288]
            qpsk_syms = modulate_bits_to_qam(coded_t, 2, const_qpsk)  # [24, 6144]

            # Distributed frequency-time interleaving across the 6,192 slot data REs (unit-energy QPSK dummy filler on 48 guard REs so s_rms === 1.0)
            rng_int = np.random.default_rng(20261226)
            re_perm = rng_int.permutation(12 * N_PRB_SLOT * 12)[:6144]
            slot_flat = np.full((24, 12 * N_PRB_SLOT * 12), const_qpsk[0], dtype=np.complex64)
            slot_flat[:, re_perm] = qpsk_syms
            s_data = torch.from_numpy(slot_flat.reshape(24, 1, 12, N_PRB_SLOT, 12)).to(dev)

            gen_ch = torch.Generator(device=dev).manual_seed(
                9500 + nr_ant * 97 + int((snr_t + 10) * 10)
            )
            cb = ch_3gpp.sample_batch(24, snr_db=snr_t, velocity_kmh=60.0, generator=gen_ch)
            obs = air_interface_nr_mimo(
                s_data, cb["h_sc"], cb["n0"], p_blks, d_pos, generator=gen_ch
            )

            f_dopp = (60.0 / 3.6) * 4.5e9 / 3.0e8
            _, g_hat_data, err_var_all = wiener_2d_estimate_nr_channel(
                obs, delay_spread_s=300e-9, scs_hz=30e3, f_doppler_max_hz=f_dopp
            )
            # Extract data RE observations y_data [24, 12, 43, 12, Nr] and estimated/true channels
            y_d_np = obs["y_data"].reshape(24, -1, nr_ant)[:, re_perm, :].cpu().numpy()
            # Account for pa_scale energy normalization on data REs
            idx_d_t = torch.tensor(d_pos, device=dev, dtype=torch.long)
            h_true_d = (
                cb["h_sc"][:, idx_d_t, :, :, :, 0]
                .reshape(24, -1, nr_ant)[:, re_perm, :]
                .cpu()
                .numpy()
            )
            h_hat_d = (
                g_hat_data[:, :, :, :, :, 0].reshape(24, -1, nr_ant)[:, re_perm, :].cpu().numpy()
            )

            err_var_d = err_var_all[:, idx_d_t]  # [24, 12]
            err_grid = (
                err_var_d[:, :, None, None]
                .expand(24, 12, N_PRB_SLOT, 12)
                .reshape(24, -1)[:, re_perm]
                .cpu()
                .numpy()
            )
            emp_ce_mse = float(np.mean(np.abs(h_true_d - h_hat_d) ** 2))
            n0_val = float(cb["n0"][0].item())

            # Compare 4 physical receivers on this exact 3GPP TDL-C slot:
            # 1) BPG + 5G NR LDPC (Imperfect Estimated CSI)
            a_bpg, mb_bpg = bpg_map.get(snr_t, (1408, 528))
            bpg_blks3 = [LDPCBlock(a_bpg, 2048, dl_lib, 25)] * 3
            bpg_bits, need_cb = packetize_bpg(kodak_bpg[mb_bpg], a_bpg)
            bpg_coded = encode_slot(bpg_bits, bpg_blks3)
            bpg_qpsk = modulate_bits_to_qam(bpg_coded, 2, const_qpsk)
            sf_bpg = np.full((24, 12 * N_PRB_SLOT * 12), const_qpsk[0], dtype=np.complex64)
            sf_bpg[:, re_perm] = bpg_qpsk
            obs_bpg = air_interface_nr_mimo(
                torch.from_numpy(sf_bpg.reshape(24, 1, 12, N_PRB_SLOT, 12)).to(dev),
                cb["h_sc"],
                cb["n0"],
                p_blks,
                d_pos,
                generator=torch.Generator(device=dev).manual_seed(
                    9500 + nr_ant * 97 + int((snr_t + 10) * 10)
                ),
            )
            yb_np = obs_bpg["y_data"].reshape(24, -1, nr_ant)[:, re_perm, :].cpu().numpy()
            llb_bpg = demap_heteroscedastic_logsumexp_llrs(
                yb_np, h_hat_d, n0_val, err_grid, 2, const_qpsk, lbl_qpsk
            )
            _, _, ok_bpg = decode_slot(llb_bpg, bpg_blks3, {}, "M0_Uncalibrated")
            rec_bpg_tdl, _ = bpg_reconstructions(kodak_bpg[mb_bpg], need_cb, ok_bpg, dev)

            # 2) Uniform Hard LDPC (Imperfect CSI, Naive Demapper ignoring sigma_e^2)
            llr_naive = demap_heteroscedastic_logsumexp_llrs(
                y_d_np, h_hat_d, n0_val, 0.0, 2, const_qpsk, lbl_qpsk
            )
            # Also decode Uniform blocks over same channel for fair Uniform comparison
            unif_coded = np.concatenate(
                [s_blks_unif[s].encode_batch(k24_bits[:, s, :]) for s in range(3)], 1
            )
            sf_u = np.full((24, 12 * N_PRB_SLOT * 12), const_qpsk[0], dtype=np.complex64)
            sf_u[:, re_perm] = modulate_bits_to_qam(unif_coded, 2, const_qpsk)
            obs_u = air_interface_nr_mimo(
                torch.from_numpy(sf_u.reshape(24, 1, 12, N_PRB_SLOT, 12)).to(dev),
                cb["h_sc"],
                cb["n0"],
                p_blks,
                d_pos,
                generator=torch.Generator(device=dev).manual_seed(
                    9500 + nr_ant * 97 + int((snr_t + 10) * 10)
                ),
            )
            yu_np = obs_u["y_data"].reshape(24, -1, nr_ant)[:, re_perm, :].cpu().numpy()
            llru_naive = demap_heteroscedastic_logsumexp_llrs(
                yu_np, h_hat_d, n0_val, 0.0, 2, const_qpsk, lbl_qpsk
            )
            _, pl_uh, _ = decode_slot(llru_naive, s_blks_unif, fit_models, "M0_Uncalibrated")
            rec_uh_tdl = study.traj.reconstruct(pl_uh, 1.0)

            # 3) Ours (Imperfect CSI, Naive Demapper sigma_e^2 = 0 + M3 Soft)
            _, post, _ = decode_slot(llr_naive, blks_t, fit_models)
            rec_ours_naive = study.traj.reconstruct(post)

            # 4) Ours (Imperfect CSI, Heteroscedastic CSI-Error-Aware Demapper + M3 Soft)
            llr_hetero = demap_heteroscedastic_logsumexp_llrs(
                y_d_np, h_hat_d, n0_val, err_grid, 2, const_qpsk, lbl_qpsk
            )
            _, post, _ = decode_slot(llr_hetero, blks_t, fit_models)
            rec_ours_hetero = study.traj.reconstruct(post)

            # 5) Ours (Perfect CSI Oracle Reference + M3 Soft)
            llr_perf = demap_heteroscedastic_logsumexp_llrs(
                y_d_np, h_true_d, n0_val, 0.0, 2, const_qpsk, lbl_qpsk
            )
            _, post, _ = decode_slot(llr_perf, blks_t, fit_models)
            rec_ours_perf = study.traj.reconstruct(post)

            tdl_arms = {
                "BPG_5GNR_EstCSI": rec_bpg_tdl,
                "Uniform_Hard_EstCSI_NaiveDemap": rec_uh_tdl,
                "Ours_Adaptive_M3_EstCSI_NaiveDemap": rec_ours_naive,
                "Ours_Adaptive_M3_EstCSI_HeteroDemap": rec_ours_hetero,
                "Oracle_Ours_PerfectCSI": rec_ours_perf,
            }
            exp_d7_tdlc["configs"][cfg_tag][skey] = {
                "empirical_ce_nmse": emp_ce_mse,
                "arms": {
                    an: {
                        k: float(v.mean())
                        for k, v in rich_ev.evaluate(kodak_512, rim, kodak_dino, kodak_clip).items()
                    }
                    for an, rim in tdl_arms.items()
                },
            }
            ea = exp_d7_tdlc["configs"][cfg_tag][skey]["arms"]
            print(
                f"[Exp D7 {cfg_tag} @ {skey} (CE-MSE={emp_ce_mse:.3f})] PSNR: "
                f"BPG={ea['BPG_5GNR_EstCSI']['psnr']:.2f} | UnifHard={ea['Uniform_Hard_EstCSI_NaiveDemap']['psnr']:.2f} | "
                f"Ours(EstCSI-Naive)={ea['Ours_Adaptive_M3_EstCSI_NaiveDemap']['psnr']:.2f} -> "
                f"Ours(EstCSI-Hetero)={ea['Ours_Adaptive_M3_EstCSI_HeteroDemap']['psnr']:.2f} | "
                f"Oracle(PerfCSI)={ea['Oracle_Ours_PerfectCSI']['psnr']:.2f} dB",
                flush=True,
            )

    return exp_d7_tdlc


def tdlc_16qam(study, kodak, fit_models, blks16_uep, blks16_unif, exp_d7_tdlc):
    kodak_512 = kodak.images
    kodak_dino = kodak.dino
    kodak_clip = kodak.clip
    k24_bits = kodak.bits
    dev = study.dev
    rich_ev = study.rich_ev
    const16, lbl16 = build_3gpp_qam_constellation(4)
    p_blks, d_pos = build_nr_type1_dmrs_positions(14, "1+1")
    const_qpsk, lbl_qpsk = build_3gpp_qam_constellation(2)
    N_PRB_16 = 22  # 12 * 22 * 12 = 3,168 data REs >= 3,072 16-QAM REs
    ch_3gpp_16 = Wideband3GPPNRChannel(
        nt=1,
        nr=2,
        n_prb=N_PRB_16,
        scs_hz=30e3,
        fc_hz=4.5e9,
        delay_spread_s=300e-9,
        profile="TDL-C",
        m_tot_syms=14,
        device=dev,
    )
    cfg_16_tag = "Nt1_Nr2_TDLC_60kmh_16QAM_CBR1_256"
    exp_d7_tdlc["configs"][cfg_16_tag] = {}
    rng_i16 = np.random.default_rng(20261227)
    perm_16 = rng_i16.permutation(12 * N_PRB_16 * 12)[:3072]
    for snr_t16 in [4.0, 6.0, 8.0, 10.0]:
        skey = f"{snr_t16:.0f}dB"
        blks_t16 = blks16_uep if snr_t16 < 8.0 else blks16_unif
        coded_t16 = np.concatenate(
            [blks_t16[s].encode_batch(k24_bits[:, s, :]) for s in range(3)], axis=1
        )
        syms_t16 = modulate_bits_to_qam(coded_t16, 4, const16)
        sf16 = np.full((24, 12 * N_PRB_16 * 12), const_qpsk[0], dtype=np.complex64)
        sf16[:, perm_16] = syms_t16
        s_d16 = torch.from_numpy(sf16.reshape(24, 1, 12, N_PRB_16, 12)).to(dev)
        g16 = torch.Generator(device=dev).manual_seed(9800 + int(snr_t16 * 10))
        cb16 = ch_3gpp_16.sample_batch(24, snr_db=snr_t16, velocity_kmh=60.0, generator=g16)
        obs16 = air_interface_nr_mimo(s_d16, cb16["h_sc"], cb16["n0"], p_blks, d_pos, generator=g16)
        f_dopp = (60.0 / 3.6) * 4.5e9 / 3.0e8
        _, gh_d16, ev_a16 = wiener_2d_estimate_nr_channel(
            obs16, delay_spread_s=300e-9, scs_hz=30e3, f_doppler_max_hz=f_dopp
        )
        idx_dt = torch.tensor(d_pos, device=dev, dtype=torch.long)
        yd16 = obs16["y_data"].reshape(24, -1, 2)[:, perm_16, :].cpu().numpy()
        ht16 = cb16["h_sc"][:, idx_dt, :, :, :, 0].reshape(24, -1, 2)[:, perm_16, :].cpu().numpy()
        hh16 = gh_d16[:, :, :, :, :, 0].reshape(24, -1, 2)[:, perm_16, :].cpu().numpy()
        eg16 = (
            ev_a16[:, idx_dt][:, :, None, None]
            .expand(24, 12, N_PRB_16, 12)
            .reshape(24, -1)[:, perm_16]
            .cpu()
            .numpy()
        )
        n0_16v = float(cb16["n0"][0].item())

        arms16_tdl = {}
        for dtag, hh_u, eg_u, m_u, gm_u in [
            ("Uniform_Hard_EstCSI_NaiveDemap", hh16, 0.0, "M0_Uncalibrated", 1.0),
            ("Ours_Adaptive_M3_EstCSI_NaiveDemap", hh16, 0.0, "M3_Syndrome_Dispersion", 0.0),
            ("Ours_Adaptive_M3_EstCSI_HeteroDemap", hh16, eg16, "M3_Syndrome_Dispersion", 0.0),
            ("Oracle_Ours_PerfectCSI", ht16, 0.0, "M3_Syndrome_Dispersion", 0.0),
        ]:
            if "Uniform_Hard" in dtag:
                cu16 = np.concatenate(
                    [blks16_unif[s].encode_batch(k24_bits[:, s, :]) for s in range(3)], 1
                )
                sfu16 = np.full((24, 12 * N_PRB_16 * 12), const_qpsk[0], dtype=np.complex64)
                sfu16[:, perm_16] = modulate_bits_to_qam(cu16, 4, const16)
                obsu16 = air_interface_nr_mimo(
                    torch.from_numpy(sfu16.reshape(24, 1, 12, N_PRB_16, 12)).to(dev),
                    cb16["h_sc"],
                    cb16["n0"],
                    p_blks,
                    d_pos,
                    generator=torch.Generator(device=dev).manual_seed(9800 + int(snr_t16 * 10)),
                )
                y_use = obsu16["y_data"].reshape(24, -1, 2)[:, perm_16, :].cpu().numpy()
                b_use = blks16_unif
            else:
                y_use = yd16
                b_use = blks_t16
            ll16 = demap_heteroscedastic_logsumexp_llrs(
                y_use, hh_u, n0_16v, eg_u, 4, const16, lbl16
            )
            _, post, _ = decode_slot(ll16, b_use, fit_models, m_u)
            r16t = study.traj.reconstruct(post, gm_u)
            arms16_tdl[dtag] = {
                k: float(v.mean())
                for k, v in rich_ev.evaluate(kodak_512, r16t, kodak_dino, kodak_clip).items()
            }
        exp_d7_tdlc["configs"][cfg_16_tag][skey] = {
            "empirical_ce_nmse": float(np.mean(np.abs(ht16 - hh16) ** 2)),
            "arms": arms16_tdl,
        }
        print(
            f"[Exp D7 16-QAM TDL-C @ {skey}] UnifHard={arms16_tdl['Uniform_Hard_EstCSI_NaiveDemap']['psnr']:.2f} | "
            f"Ours(NaiveDemap)={arms16_tdl['Ours_Adaptive_M3_EstCSI_NaiveDemap']['psnr']:.2f} -> "
            f"Ours(HeteroDemap)={arms16_tdl['Ours_Adaptive_M3_EstCSI_HeteroDemap']['psnr']:.2f} | "
            f"Oracle={arms16_tdl['Oracle_Ours_PerfectCSI']['psnr']:.2f} dB",
            flush=True,
        )


def main():
    t0 = time.time()
    study = Study(rich=True, classification=True)
    dev, dl_lib = study.dev, study.dl_lib
    swin, nested_96 = load_official_swinjscc_512(dev)
    F64 = build_orthonormal_dct_1d(64, dev)
    fit_models = study.fit_models([-2.0, 0.0, 2.0, 4.0])
    kodak = Kodak(study)
    kodak_512 = kodak.images
    kodak_bpg = build_bpg_payloads(kodak_512, [384, 528, 768, 1008])
    bpg_map = {
        -2.0: (1024, 384),
        0.0: (1024, 384),
        2.0: (1408, 528),
        4.0: (2048, 768),
        8.0: (2688, 1008),
    }

    exp_d5_kodak, visual_cross_d5 = cross_kodak(
        study, kodak, fit_models, swin, nested_96, F64, kodak_bpg, bpg_map
    )
    exp_d5_ext100 = cross_ext100(study, fit_models, swin, nested_96, F64)
    exp_d6_cbr = multi_cbr(study, kodak, fit_models)
    blks16_uep = [
        LDPCBlock(1408, r // 2, dl_lib, q=4) for r in (2688, 2048, 1408)
    ]  # 1344 + 1024 + 704 = 3072 16-QAM REs
    blks16_unif = [
        LDPCBlock(1408, 1024, dl_lib, q=4) for _ in range(3)
    ]  # 1024 * 3 = 3072 16-QAM REs

    exp_d6_16qam = qam_sweep(study, kodak, fit_models, blks16_uep, blks16_unif)
    exp_d7_tdlc = tdlc_qpsk(study, kodak, fit_models, kodak_bpg, bpg_map)
    tdlc_16qam(study, kodak, fit_models, blks16_uep, blks16_unif, exp_d7_tdlc)
    atomic_json_dump(
        RESULTS / "cross_paradigm_and_tdlc.json",
        {
            "exp_d5_cross_paradigm_kodak24": exp_d5_kodak,
            "exp_d5_cross_paradigm_ext100": exp_d5_ext100,
            "exp_d6_multi_cbr_scalability": exp_d6_cbr,
            "exp_d6_16qam_cbr_1_256": exp_d6_16qam,
            "exp_d7_3gpp_tdlc_wideband_ofdm": exp_d7_tdlc,
            "elapsed_sec": time.time() - t0,
        },
    )
    np.savez_compressed(RESULTS / "cross_paradigm_visuals.npz", **visual_cross_d5)


if __name__ == "__main__":
    main()
