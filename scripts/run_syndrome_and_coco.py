#!/usr/bin/env python3
"""Single-stage perturbations, M0–M3 calibration, COCO100 and synchronized latency."""

from __future__ import annotations

import ctypes as ct
import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from nr_soft_ddcm.baselines import (
    build_bpg_payloads,
    eval_bpg_5gnr_over_slot,
)
from nr_soft_ddcm.datasets import (
    load_coco100_512_with_captions,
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
from nr_soft_ddcm.hadamard_posterior import (
    dense_posterior,
    fwht_lastdim,
    fwht_posterior,
    hadamard_soft_posterior_from_llrs,
    int_to_bits_lsb,
)
from nr_soft_ddcm.ldpc_3gpp import (
    LDPCBlock,
    apply_calib_model,
    calib_metrics_and_diagram,
    verify_syndrome_zero_on_clean_codeword,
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
    rayleigh_qpsk,
)


def run_exp_d4_complexity_benchmark(
    vae,
    unet,
    null_emb: torch.Tensor,
    alphas_cumprod: torch.Tensor,
    timesteps: list[int],
    dl_lib: ct.CDLL,
    dev: torch.device,
) -> dict[str, Any]:
    """Synchronized A800 GPU & CPU latency, exact arithmetic operation count, and peak VRAM benchmark."""
    M, b_bits, K = 16, 10, 1024
    gen = torch.Generator(device=dev).manual_seed(42)
    idx_llr = torch.randn((24, M, b_bits), device=dev, generator=gen) * 2.5
    sgn_llr = torch.randn((24, M), device=dev, generator=gen) * 2.5

    # Prebuild 2K x K dense signed Hadamard matrix for O(K^2) baseline
    H_pos = fwht_lastdim(torch.eye(K, device=dev)) * math.sqrt(K)  # [K, K]
    ks = torch.arange(K, device=dev)
    k_bits = int_to_bits_lsb(ks, b_bits).float()  # [K, b]

    def post_dense_ok2(il, sl):
        return dense_posterior(il, sl, H_pos, k_bits)

    def post_fwht_oklogk(il, sl):
        return fwht_posterior(il, sl, k_bits)

    def post_kronecker_ok(il: torch.Tensor, sl: torch.Tensor) -> torch.Tensor:
        zb, _, _ = hadamard_soft_posterior_from_llrs(il, sl)
        return zb

    # Verify numerical agreement < 1e-5 across all 3 implementations
    z1 = post_dense_ok2(idx_llr, sgn_llr)
    z2 = post_fwht_oklogk(idx_llr, sgn_llr)
    z3 = post_kronecker_ok(idx_llr, sgn_llr)
    max_err_13 = float((z1 - z3).abs().max().item())
    max_err_23 = float((z2 - z3).abs().max().item())
    assert max_err_13 < 1e-5 and max_err_23 < 1e-5

    def bench_gpu(fn, n_warm: int = 40, n_rep: int = 200) -> float:
        for _ in range(n_warm):
            _ = fn(idx_llr, sgn_llr)
        torch.cuda.synchronize(dev)
        t_s = time.perf_counter()
        for _ in range(n_rep):
            _ = fn(idx_llr, sgn_llr)
        torch.cuda.synchronize(dev)
        return (
            (time.perf_counter() - t_s) / n_rep
        ) * 1000.0  # ms per 1 image (24 steps x 16 blocks)

    ms_dense = bench_gpu(post_dense_ok2)
    ms_fwht = bench_gpu(post_fwht_oklogk)
    ms_kron = bench_gpu(post_kronecker_ok)

    # Also benchmark CPU single-image latency for edge terminal reference
    il_cpu, sl_cpu = idx_llr.cpu(), sgn_llr.cpu()
    H_cpu, kb_cpu = H_pos.cpu(), k_bits.cpu()

    def cpu_dense():
        return dense_posterior(il_cpu, sl_cpu, H_cpu, kb_cpu)

    def cpu_kron():
        return hadamard_soft_posterior_from_llrs(il_cpu, sl_cpu)[0]

    for _ in range(10):
        cpu_dense()
        cpu_kron()
    t_c0 = time.perf_counter()
    for _ in range(50):
        cpu_dense()
    ms_cpu_dense = ((time.perf_counter() - t_c0) / 50.0) * 1000.0
    t_c1 = time.perf_counter()
    for _ in range(50):
        cpu_kron()
    ms_cpu_kron = ((time.perf_counter() - t_c1) / 50.0) * 1000.0

    # End-to-end 1-image TX & RX latency + peak VRAM
    torch.cuda.reset_peak_memory_stats(dev)
    dummy_img = torch.rand((1, 3, 512, 512), device=dev)
    M_24 = [16] * 24 + [0] * 4
    torch.cuda.synchronize(dev)
    t_tx0 = time.perf_counter()
    z_lat = encode_sd_latents(vae, dummy_img)
    tx_out = encode_ddcm_bitstream(z_lat, unet, null_emb, alphas_cumprod, timesteps, 24, M_24)
    torch.cuda.synchronize(dev)
    tx_gpu_ms = (time.perf_counter() - t_tx0) * 1000.0

    st_bits = pack_stages(tx_out["packets"])
    blks = [LDPCBlock(1408, 2048, dl_lib, 25) for _ in range(3)]
    t_le0 = time.perf_counter()
    coded = np.concatenate([blks[s].encode_batch(st_bits[:, s, :]) for s in range(3)], axis=1)
    ldpc_enc_ms = (time.perf_counter() - t_le0) * 1000.0
    ch_l = rayleigh_qpsk(coded, 2.0, 101)
    t_ld0 = time.perf_counter()
    off = 0
    pl = np.empty((1, 3, 1408), dtype=np.float32)
    for s in range(3):
        do = blks[s].decode_with_syndrome_batch(ch_l[:, off : off + blks[s].E])
        off += blks[s].E
        pl[:, s] = do["raw_app"] * 0.66
    ldpc_dec_ms = (time.perf_counter() - t_ld0) * 1000.0

    torch.cuda.synchronize(dev)
    t_rx0 = time.perf_counter()
    z_rx = reconstruct_from_post_llrs(pl, unet, null_emb, alphas_cumprod, timesteps, gamma_rdp=0.75)
    _ = decode_sd_latents(vae, z_rx)
    torch.cuda.synchronize(dev)
    rx_gpu_ms = (time.perf_counter() - t_rx0) * 1000.0
    peak_vram_gib = torch.cuda.max_memory_allocated(dev) / (1024.0**3)

    return {
        "block_dim_K": K,
        "num_blocks_per_image": 24 * M,
        "exact_numerical_equivalence_max_err": {
            "dense_vs_kronecker": max_err_13,
            "fwht_vs_kronecker": max_err_23,
        },
        "per_block_arithmetic_ops": {
            "dense_O_K2_mult_adds": 2 * K * K + K * b_bits,
            "fwht_O_KlogK_mult_adds": K * b_bits + K * b_bits + K,
            "kronecker_O_K_core_mults": (K - 1)
            + K,  # K-1 recursive products + K sign scalings (+ 11 scalar tanhs)
            "kronecker_scalar_tanhs": b_bits + 1,
        },
        "posterior_operator_latency_per_image_ms": {
            "a800_gpu_dense_O_K2_ms": ms_dense,
            "a800_gpu_fwht_O_KlogK_ms": ms_fwht,
            "a800_gpu_kronecker_O_K_ms": ms_kron,
            "cpu_dense_O_K2_ms": ms_cpu_dense,
            "cpu_kronecker_O_K_ms": ms_cpu_kron,
            "cpu_speedup_x": ms_cpu_dense / max(ms_cpu_kron, 1e-6),
        },
        "end_to_end_single_image_512x512_ms": {
            "tx_sd15_ddcm_28step_gpu_ms": tx_gpu_ms,
            "tx_3gpp_bg2_ldpc_encode_cpu_ms": ldpc_enc_ms,
            "rx_3gpp_bg2_ldpc_25iter_syndrome_cpu_ms": ldpc_dec_ms,
            "rx_kronecker_soft_posterior_gpu_ms": ms_kron,
            "rx_sd15_trajectory_and_vae_decode_gpu_ms": rx_gpu_ms,
            "rx_posterior_overhead_pct_of_rx": (ms_kron / max(rx_gpu_ms, 1e-6)) * 100.0,
            "peak_gpu_vram_gib_bs1": peak_vram_gib,
        },
    }


def stage_corruption(study, kodak):
    vae = study.traj.vae
    kodak_512 = kodak.images
    kodak_dino = kodak.dino
    kodak_clip = kodak.clip
    k24_bits = kodak.bits
    rich_ev = study.rich_ev
    print(
        "[Exp D1] Running controlled single-stage trajectory corruption diagnostic on Kodak24...",
        flush=True,
    )
    exp_d1: dict[str, Any] = {}
    stage_names = {
        0: "Stage1_EarlyCoarse_s0_7",
        1: "Stage2_MidStructure_s8_15",
        2: "Stage3_LateDetail_s16_23",
    }
    for p_err in [0.01, 0.03, 0.06, 0.12, 0.20]:
        llr_mag = float(math.log((1.0 - p_err) / p_err))
        p_key = f"ber_{p_err:.2f}"
        exp_d1[p_key] = {"bit_flip_prob": p_err, "exact_bsc_llr_mag": llr_mag, "stages": {}}

        for st_idx, st_label in stage_names.items():
            for rx_mode, gam in [("Hard_MAP", 1.0), ("Exact_Soft_MMSE", 0.0)]:
                ms_seeds = []
                for sd in [11, 22]:
                    rng = np.random.default_rng(1000 + sd * 37 + st_idx * 7 + int(p_err * 1000))
                    noisy_bits = k24_bits.copy()
                    flips = (rng.random(size=(24, 1408)) < p_err).astype(np.uint8)
                    noisy_bits[:, st_idx, :] ^= flips
                    # Build LLRs: clean stages have +-36, corrupted stage has exact BSC LLR +-(log((1-p)/p))
                    llrs_st = (1.0 - 2.0 * noisy_bits.astype(np.float32)) * 36.0
                    llrs_st[:, st_idx, :] = (
                        1.0 - 2.0 * noisy_bits[:, st_idx, :].astype(np.float32)
                    ) * llr_mag
                    z_r = study.traj.reconstruct_latents(llrs_st, gam)
                    mm = rich_ev.evaluate(
                        kodak_512, decode_sd_latents(vae, z_r), kodak_dino, kodak_clip
                    )
                    ms_seeds.append(mm)
                exp_d1[p_key]["stages"].setdefault(st_label, {})[rx_mode] = {
                    mk: float(np.mean([m[mk].mean() for m in ms_seeds]))
                    for mk in ("psnr", "msssim", "lpips", "dists", "dino_cls")
                }
        print(
            f"[Exp D1 @ BER={p_err:.2f}] Early(Hard/Soft)={exp_d1[p_key]['stages']['Stage1_EarlyCoarse_s0_7']['Hard_MAP']['psnr']:.2f}/"
            f"{exp_d1[p_key]['stages']['Stage1_EarlyCoarse_s0_7']['Exact_Soft_MMSE']['psnr']:.2f} dB | "
            f"Mid(Hard/Soft)={exp_d1[p_key]['stages']['Stage2_MidStructure_s8_15']['Hard_MAP']['psnr']:.2f}/"
            f"{exp_d1[p_key]['stages']['Stage2_MidStructure_s8_15']['Exact_Soft_MMSE']['psnr']:.2f} dB | "
            f"Late(Hard/Soft)={exp_d1[p_key]['stages']['Stage3_LateDetail_s16_23']['Hard_MAP']['psnr']:.2f}/"
            f"{exp_d1[p_key]['stages']['Stage3_LateDetail_s16_23']['Exact_Soft_MMSE']['psnr']:.2f} dB",
            flush=True,
        )

    return exp_d1


def evaluate_calibration(study, kodak, fit_models):
    vae = study.traj.vae
    kodak_512 = kodak.images
    kodak_dino = kodak.dino
    kodak_clip = kodak.clip
    k24_bits = kodak.bits
    s_blks_unif = study.blocks(UNIFORM)
    s_blks_uep = study.blocks(UEP)
    rich_ev = study.rich_ev
    # Evaluate M0, M1, M2, M3 on held-out Kodak24 CRC-failed blocks (bit NLL, Brier, ECE, reliability diagram) + downstream reconstruction
    ho_raw, ho_true, ho_eta, ho_mabs = [], [], [], []
    exp_d2_recon: dict[str, Any] = {}
    for snr_v in [-2.0, 0.0, 1.0, 2.0, 4.0]:
        skey = f"{snr_v:.0f}dB"
        blks_use = s_blks_uep if snr_v < 2.0 else s_blks_unif
        coded_k = np.concatenate(
            [blks_use[s].encode_batch(k24_bits[:, s, :]) for s in range(3)], axis=1
        )
        m_vecs = {
            mt: {"psnr": [], "lpips": [], "dino_cls": []}
            for mt in ("M0_Uncalibrated", "M1_Scalar", "M2_Syndrome", "M3_Syndrome_Dispersion")
        }

        for sd in [101, 202, 303]:
            chl = rayleigh_qpsk(coded_k, snr_v, seed=sd)
            off = 0
            decs = []
            for s in range(3):
                do = blks_use[s].decode_with_syndrome_batch(chl[:, off : off + blks_use[s].E])
                off += blks_use[s].E
                decs.append(do)
                fm = ~do["crc_ok"]
                if np.any(fm):
                    ho_raw.append(do["raw_app"][fm])
                    ho_true.append(k24_bits[fm, s, :])
                    ho_eta.append(do["eta_synd"][fm])
                    ho_mabs.append(do["mean_abs_l"][fm])

            for mt in m_vecs:
                pl_m = np.stack(
                    [apply_calib_model(mt, fit_models, decs[s]) for s in range(3)], axis=1
                )
                zr = study.traj.reconstruct_latents(pl_m, 0.0)
                mm = rich_ev.evaluate(kodak_512, decode_sd_latents(vae, zr), kodak_dino, kodak_clip)
                for mk in ("psnr", "lpips", "dino_cls"):
                    m_vecs[mt][mk].append(mm[mk])

        avg_m = {
            mt: {
                mk: np.mean(np.stack(m_vecs[mt][mk], 0), 0) for mk in ("psnr", "lpips", "dino_cls")
            }
            for mt in m_vecs
        }
        exp_d2_recon[skey] = {
            "models": {
                mt: {mk: paired_bootstrap_ci(avg_m[mt][mk]) for mk in ("psnr", "lpips", "dino_cls")}
                for mt in avg_m
            },
            "delta_M3_vs_M0": {
                mk: paired_bootstrap_ci(
                    avg_m["M3_Syndrome_Dispersion"][mk], avg_m["M0_Uncalibrated"][mk]
                )
                for mk in ("psnr", "lpips")
            },
            "delta_M3_vs_M1": {
                mk: paired_bootstrap_ci(avg_m["M3_Syndrome_Dispersion"][mk], avg_m["M1_Scalar"][mk])
                for mk in ("psnr", "lpips")
            },
        }
        print(
            f"[Exp D2 Recon @ {skey}] PSNR: M0={avg_m['M0_Uncalibrated']['psnr'].mean():.3f} | "
            f"M1={avg_m['M1_Scalar']['psnr'].mean():.3f} | M2={avg_m['M2_Syndrome']['psnr'].mean():.3f} | "
            f"M3={avg_m['M3_Syndrome_Dispersion']['psnr'].mean():.3f} dB | "
            f"LPIPS M0->M3: {avg_m['M0_Uncalibrated']['lpips'].mean():.4f} -> {avg_m['M3_Syndrome_Dispersion']['lpips'].mean():.4f}",
            flush=True,
        )

    ho_dec_concat = {
        "raw_app": np.concatenate(ho_raw, 0),
        "hard": (np.concatenate(ho_raw, 0) < 0.0).astype(np.uint8),
        "crc_ok": np.zeros((sum(len(x) for x in ho_raw),), dtype=bool),
        "eta_synd": np.concatenate(ho_eta, 0),
        "mean_abs_l": np.concatenate(ho_mabs, 0),
    }
    ho_true_concat = np.concatenate(ho_true, 0)
    heldout_cal_stats = {
        mt: calib_metrics_and_diagram(
            apply_calib_model(mt, fit_models, ho_dec_concat), ho_true_concat
        )
        for mt in ("M0_Uncalibrated", "M1_Scalar", "M2_Syndrome", "M3_Syndrome_Dispersion")
    }
    # Check undetected error rate (crc_ok == False and eta_synd == 0)
    undet_frac = float(np.mean(ho_dec_concat["eta_synd"] <= 1e-6))
    print(
        f"[Exp D2 Held-Out Kodak24 Bit Calibration ({len(ho_true_concat)} failed blocks, undetected_zero_synd={undet_frac * 100:.2f}%)] "
        f"NLL: M0={heldout_cal_stats['M0_Uncalibrated']['nll']:.4f} -> M1={heldout_cal_stats['M1_Scalar']['nll']:.4f} -> "
        f"M2={heldout_cal_stats['M2_Syndrome']['nll']:.4f} -> M3={heldout_cal_stats['M3_Syndrome_Dispersion']['nll']:.4f} | "
        f"ECE: M0={heldout_cal_stats['M0_Uncalibrated']['ece']:.4f} -> M1={heldout_cal_stats['M1_Scalar']['ece']:.4f} -> "
        f"M3={heldout_cal_stats['M3_Syndrome_Dispersion']['ece']:.4f}",
        flush=True,
    )

    return len(ho_true_concat), undet_frac, heldout_cal_stats, exp_d2_recon


def evaluate_coco(study, fit_models):
    vae = study.traj.vae
    unet = study.traj.unet
    null_emb = study.traj.emb
    alphas_cumprod = study.traj.alpha
    timesteps = study.traj.ts
    M_24 = [16] * 24 + [0] * 4
    s_blks_unif = study.blocks(UNIFORM)
    s_blks_uep = study.blocks(UEP)
    dl_lib = study.dl_lib
    dev = study.dev
    ev = study.ev
    rich_ev = study.rich_ev
    print(
        "[Exp D3] Loading 100 native HR COCO2017 (512x512) multi-object scenes + human captions...",
        flush=True,
    )
    coco_512, coco_caps, coco_files = load_coco100_512_with_captions(dev)
    coco_dino = ev.dino_tokens(
        F.interpolate(coco_512, size=(256, 256), mode="bicubic", align_corners=False).clamp(0, 1)
    )
    coco_clip_i = rich_ev.encode_clip_img(coco_512)
    coco_clip_t = rich_ev.encode_text_refs(coco_caps)

    t_bpg0 = time.time()
    bpg_bytes_map = {0.0: (1024, 384), 2.0: (1408, 528), 4.0: (2048, 768), 8.0: (2688, 1008)}
    coco_bpg = build_bpg_payloads(coco_512, [384, 528, 768, 1008])
    print(
        f"[Exp D3] Parallel BPG encoded 100 512x512 COCO images in {time.time() - t_bpg0:.1f}s",
        flush=True,
    )

    coco_stage_chunks, coco_clean_recs = [], []
    for b0 in range(0, 100, 25):
        lat_c = encode_sd_latents(vae, coco_512[b0 : b0 + 25])
        tx_c = encode_ddcm_bitstream(lat_c, unet, null_emb, alphas_cumprod, timesteps, 24, M_24)
        coco_stage_chunks.append(pack_stages(tx_c["packets"]))
        coco_clean_recs.append(decode_sd_latents(vae, tx_c["x0_clean_codebook"]))
    coco_bits = np.concatenate(coco_stage_chunks, axis=0)
    coco_clean_m = rich_ev.evaluate(
        coco_512, torch.cat(coco_clean_recs, 0), coco_dino, coco_clip_i, coco_clip_t
    )

    s_blks_rev = [
        LDPCBlock(1408, 1408, dl_lib, 25),
        LDPCBlock(1408, 2048, dl_lib, 25),
        LDPCBlock(1408, 2688, dl_lib, 25),
    ]

    exp_d3_coco: dict[str, Any] = {
        "clean_ddcm_ceiling": {k: float(v.mean()) for k, v in coco_clean_m.items()},
        "snrs": {},
    }
    for snr_c in [0.0, 2.0, 4.0, 8.0]:
        skey = f"{snr_c:.0f}dB"
        a_la, mb_la = bpg_bytes_map[snr_c]
        rec_bpg_c, out_c = eval_bpg_5gnr_over_slot(
            coco_bpg[mb_la], [LDPCBlock(a_la, 2048, dl_lib, 25)] * 3, snr_c, seed=606, dev=dev
        )

        def decode_coco_arm(blks_arm: list[LDPCBlock], m_tag: str, gam: float) -> torch.Tensor:
            channel = rayleigh_qpsk(encode_slot(coco_bits, blks_arm), snr_c, 606)
            _, post, _ = decode_slot(channel, blks_arm, fit_models, m_tag)
            return torch.cat([study.traj.reconstruct(chunk, gam) for chunk in np.split(post, 4)])

        blks_adap = s_blks_uep if snr_c < 2.0 else s_blks_unif
        arms_coco = {
            "BPG_5GNR_LinkAdapted": rec_bpg_c,
            "Reverse_UEP_5GNR_LDPC_Soft": decode_coco_arm(s_blks_rev, "M1_Scalar", 0.0),
            "Uniform_5GNR_LDPC_Hard": decode_coco_arm(s_blks_unif, "M1_Scalar", 1.0),
            "Uniform_5GNR_LDPC_Soft": decode_coco_arm(s_blks_unif, "M1_Scalar", 0.0),
            "Proposed_Adaptive_M3_Gamma075": decode_coco_arm(
                blks_adap, "M3_Syndrome_Dispersion", 0.75
            ),
            "Proposed_Adaptive_M3_Hard_Gamma1": decode_coco_arm(
                blks_adap, "M3_Syndrome_Dispersion", 1.0
            ),
            "Proposed_Adaptive_M3_Soft_Gamma0": decode_coco_arm(
                blks_adap, "M3_Syndrome_Dispersion", 0.0
            ),
        }
        raw_c = {
            an: rich_ev.evaluate(coco_512, rim, coco_dino, coco_clip_i, coco_clip_t)
            for an, rim in arms_coco.items()
        }
        ci_c = {an: {mk: paired_bootstrap_ci(v) for mk, v in raw_c[an].items()} for an in raw_c}
        deltas_c = {
            bn: {
                mk: paired_bootstrap_ci(
                    raw_c["Proposed_Adaptive_M3_Soft_Gamma0"][mk], raw_c[bn][mk]
                )
                for mk in ("psnr", "lpips", "dists", "clip_t", "dino_cls")
            }
            for bn in (
                "BPG_5GNR_LinkAdapted",
                "Reverse_UEP_5GNR_LDPC_Soft",
                "Uniform_5GNR_LDPC_Hard",
                "Uniform_5GNR_LDPC_Soft",
            )
        }
        exp_d3_coco["snrs"][skey] = {
            "bpg_outage": out_c,
            "arms": ci_c,
            "paired_deltas_soft_vs_baselines": deltas_c,
        }
        print(
            f"[Exp D3 COCO100 @ {skey}] PSNR/LPIPS/CLIP-T: "
            f"BPG={ci_c['BPG_5GNR_LinkAdapted']['psnr']['mean']:.2f}/{ci_c['BPG_5GNR_LinkAdapted']['lpips']['mean']:.3f}/{ci_c['BPG_5GNR_LinkAdapted']['clip_t']['mean']:.3f} | "
            f"UnifHard={ci_c['Uniform_5GNR_LDPC_Hard']['psnr']['mean']:.2f}/{ci_c['Uniform_5GNR_LDPC_Hard']['lpips']['mean']:.3f}/{ci_c['Uniform_5GNR_LDPC_Hard']['clip_t']['mean']:.3f} | "
            f"Ours(g=0.75)={ci_c['Proposed_Adaptive_M3_Gamma075']['psnr']['mean']:.2f}/{ci_c['Proposed_Adaptive_M3_Gamma075']['lpips']['mean']:.3f}/{ci_c['Proposed_Adaptive_M3_Gamma075']['clip_t']['mean']:.3f} | "
            f"Ours(g=0)={ci_c['Proposed_Adaptive_M3_Soft_Gamma0']['psnr']['mean']:.2f}/{ci_c['Proposed_Adaptive_M3_Soft_Gamma0']['lpips']['mean']:.3f}/{ci_c['Proposed_Adaptive_M3_Soft_Gamma0']['clip_t']['mean']:.3f}",
            flush=True,
        )

    return exp_d3_coco


def main():
    t0 = time.time()
    study = Study(rich=True)
    vae = study.traj.vae
    unet = study.traj.unet
    null_emb = study.traj.emb
    alphas_cumprod = study.traj.alpha
    timesteps = study.traj.ts
    dl_lib = study.dl_lib
    dev = study.dev
    verify_syndrome_zero_on_clean_codeword(study.dl_lib)
    kodak = Kodak(study)
    exp_d1 = stage_corruption(study, kodak)
    fit_models = study.fit_models([-2.0, -1.0, 0.0, 1.0, 2.0, 4.0])
    count, undet_frac, heldout_cal_stats, exp_d2_recon = evaluate_calibration(
        study, kodak, fit_models
    )
    exp_d3_coco = evaluate_coco(study, fit_models)
    print(
        "[Exp D4] Benchmarking O(K) Kronecker vs O(K log K) FWHT vs O(K^2) Dense latency & end-to-end breakdown...",
        flush=True,
    )
    exp_d4_prof = run_exp_d4_complexity_benchmark(
        vae, unet, null_emb, alphas_cumprod, timesteps, dl_lib, dev
    )
    print(
        f"[Exp D4 Profiling] {exp_d4_prof['posterior_operator_latency_per_image_ms']} | E2E: {exp_d4_prof['end_to_end_single_image_512x512_ms']}",
        flush=True,
    )

    atomic_json_dump(
        RESULTS / "syndrome_and_coco100.json",
        {
            "exp_d1_single_stage_corruption_diagnostic": exp_d1,
            "exp_d2_syndrome_app_calibration": {
                "cal16_fitted_parameters": fit_models,
                "heldout_kodak24_failed_blocks_count": int(count),
                "undetected_zero_syndrome_crc_fail_rate": undet_frac,
                "heldout_bit_calibration_metrics": heldout_cal_stats,
                "kodak24_downstream_reconstruction": exp_d2_recon,
            },
            "exp_d3_coco100_512_generalization": exp_d3_coco,
            "exp_d4_complexity_and_latency_profiling": exp_d4_prof,
            "elapsed_sec": time.time() - t0,
        },
    )


if __name__ == "__main__":
    main()
