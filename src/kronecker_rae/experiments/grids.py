"""Grid selection, isotropic flow ablation and rectangular bridge sweeps."""
import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ..basis import RECT, covariance_eigenbasis
from ..bridge import (
    anisotropic_covalign_flow_repair, sample_conditional_covalign_flow,
    sample_anisotropic_posterior_bridge,
)
from ..data import atomic_json_dump
from ..env import RESULTS
from ..lmmse import make_meta_5d, zero_decode_machine_metrics
from ..metrics import batch_msssim, conv_input, paired_bootstrap_ci
from ..models import rae_decode_batches
from .common import prepare_training
from .training import train


@torch.no_grad()
def score(m, data, machine, human, *, bs=24):
    """Keep the task path fixed while varying the reconstruction method."""
    zm = zero_decode_machine_metrics(data.z, machine)
    pixels = rae_decode_batches(m.rae, human, bs=bs)
    vm = m.ev.evaluate_batch(data.x, pixels, data.dino)
    out = {key: vm[key].numpy() for key in ("psnr", "lpips", "dino_cls")}
    out.update(msssim=batch_msssim(pixels, data.x).cpu().numpy(),
               zd_ret_top1=zm["zd_top1_acc"], zd_feat_cos=zm["zd_feat_cos"],
               zd_seg_iou=zm["zd_seg_iou"])
    if data.labels is not None:
        pred = m.head(F.normalize(machine.mean(1), dim=-1)).argmax(-1)
        pix = torch.cat([m.conv(conv_input(x)).argmax(-1) for x in pixels.split(40)])
        out["zd_cls1000_top1"] = (pred.cpu().numpy() == data.labels).astype(np.float32)
        out["pix_cls1000_top1"] = (pix.cpu().numpy() == data.labels).astype(np.float32)
    return out


@torch.no_grad()
def select_grids(m):
    """Maximize the validation composite separately at each complex-symbol budget."""
    budgets_sym = [1024, 2048, 4096, 8192, 16384]
    val_grid_selection: dict[str, Any] = {}
    optimal_g_for_budget: dict[int, tuple[int, int]] = {}

    for b_sym in budgets_sym:
        cand_scores = {}
        best_g_r = (16, min(768, (2 * b_sym) // 256))
        best_u = -1e9
        for g_sp in [4, 8, 16]:
            r_cand = (2 * b_sym) // (g_sp * g_sp)
            if r_cand < 1 or r_cand > 768:
                continue
            ym_v, _, _, _ = m.kron.transmit_lmmse(m.val.y, g_sp, r_cand, snr_db=4.0, seed=404)
            zv = m.w.inverse(ym_v)
            zm_v = zero_decode_machine_metrics(m.val.z, zv)
            rv = rae_decode_batches(m.rae, zv, bs=32)
            vm_v = m.ev.evaluate_batch(m.val.x, rv, ref_dino_tok=m.val.dino)
            # Balanced human + zero-decode machine validation objective
            u_val = float(-vm_v["lpips"].mean().item() + 0.35 * vm_v["dino_cls"].mean().item() + 0.25 * zm_v["zd_top1_acc"].mean() + 0.25 * zm_v["zd_seg_iou"].mean())
            cand_scores[f"g{g_sp}x{g_sp}_r{r_cand}"] = {
                "g": g_sp, "r": r_cand,
                "val_psnr": float(vm_v["psnr"].mean()),
                "val_lpips": float(vm_v["lpips"].mean()),
                "val_dino": float(vm_v["dino_cls"].mean()),
                "val_zd_ret": float(zm_v["zd_top1_acc"].mean()),
                "val_zd_seg": float(zm_v["zd_seg_iou"].mean()),
                "composite_utility": u_val,
            }
            if u_val > best_u:
                best_u = u_val
                best_g_r = (g_sp, r_cand)
        optimal_g_for_budget[b_sym] = best_g_r
        val_grid_selection[f"B_{b_sym}"] = {"candidates": cand_scores, "selected_g_r": list(best_g_r)}
    return optimal_g_for_budget, val_grid_selection


@torch.no_grad()
def unconditional_cache(m):
    """Run the original null-class prior before inserting the conditional adapters."""
    repaint: dict[tuple[int, float], torch.Tensor] = {}
    with torch.no_grad():
        for b_sym_f in [2048, 8192, 16384]:
            r_f = (2 * b_sym_f) // 256
            for snr_f in [0.0, 4.0, 8.0, 12.0]:
                ym_f, Sm_f, Gm_f, _ = m.kron.transmit_lmmse(m.ext.y, 16, r_f, snr_db=snr_f, seed=909)

                c_mmse_f = ym_f @ m.basis
                gl_f = Gm_f.mean(dim=(1, 2), keepdim=True).reshape(-1, 1, 768).expand(-1, 256, 768)
                vp_f = m.values.view(1, 1, 768) * (1.0 - gl_f)
                y_uncond_f = anisotropic_covalign_flow_repair(m.dit, m.basis, c_mmse_f, vp_f, gl_f, t_start=0.50, steps=10, bs=40)
                repaint[(b_sym_f, snr_f)] = y_uncond_f.cpu()

    return repaint


@torch.no_grad()
def crossover(m, cond_dit, optimal_g_for_budget):
    """Reproduce the exploratory SD-VAE token PCA arm, excluded from paired comparisons."""
    budgets_sym = list(optimal_g_for_budget)
    with torch.no_grad():
        sd_lat = torch.cat([m.vae.encode((xb * 2.0 - 1.0).to(torch.float16)).latent_dist.mode().float() * 0.18215 for xb in m.ext.x.split(25)], dim=0)
        sd_tok = sd_lat.reshape(200, 4, 16, 2, 16, 2).permute(0, 2, 4, 3, 5, 1).reshape(200, 256, 16)
        sd_mu = sd_tok.mean(dim=(0, 1), keepdim=True)
        sd_cent = sd_tok - sd_mu
        sd_cov = (sd_cent.reshape(-1, 16).T @ sd_cent.reshape(-1, 16)) / (200 * 256 - 1)
        sd_ev_d, sd_U = covariance_eigenbasis(sd_cov)
        sd_ev_d = sd_ev_d.clamp_min(1e-6)
        sd_c_ext = sd_cent @ sd_U

    def eval_sdvae_at_budget(b_sym: int, snr_v: float, sd_seed: int) -> dict[str, np.ndarray]:

        if b_sym <= 2048:
            r_sd = max(1, (2 * b_sym) // 256)
            gain_rep = 1.0
        else:
            r_sd = 16
            gain_rep = b_sym / 2048.0  # Repetition gain beyond the latent dimension.
        gen_s = torch.Generator(device=m.dev).manual_seed(sd_seed)
        snr_l = (10.0 ** (snr_v / 10.0)) * gain_rep
        sig2 = 1.0 / snr_l
        x_u = sd_c_ext[:, :, :r_sd] / sd_ev_d[:r_sd].sqrt().view(1, 1, r_sd)
        hr = torch.randn((200, 1, 4), device=m.dev, generator=gen_s)
        hi = torch.randn((200, 1, 4), device=m.dev, generator=gen_s)
        h = torch.sqrt(0.5 * (hr.square() + hi.square())).clamp_min(1e-3).repeat_interleave(4, dim=-1)[:, :, :r_sd]
        y_r = h * x_u + torch.randn(x_u.shape, device=m.dev, generator=gen_s) * math.sqrt(sig2)
        c_h = ((h / (h.square() + sig2)) * y_r) * sd_ev_d[:r_sd].sqrt().view(1, 1, r_sd)
        c_full = torch.zeros_like(sd_c_ext)
        c_full[:, :, :r_sd] = c_h
        tok_rx = (c_full @ sd_U.T) + sd_mu
        lat_rx = tok_rx.reshape(200, 16, 16, 2, 2, 4).permute(0, 5, 1, 3, 2, 4).reshape(200, 4, 32, 32)
        rec_sd = torch.cat([((m.vae.decode((zb / 0.18215).to(torch.float16)).sample.float().clamp(-1, 1) + 1.0) * 0.5) for zb in lat_rx.split(25)], dim=0)

        vm_s = m.ev.evaluate_batch(m.ext.x, rec_sd, ref_dino_tok=m.ext.dino)
        g_ref = F.normalize(sd_tok.mean(dim=1), dim=-1)
        g_rx = F.normalize(tok_rx.mean(dim=1), dim=-1)
        zd_ret = ((g_rx @ g_ref.T).argmax(dim=-1) == torch.arange(200, device=m.dev)).float().cpu().numpy()
        x224 = conv_input(rec_sd)
        p_pix = torch.cat([m.conv(xb).argmax(dim=-1) for xb in x224.split(40)], dim=0).cpu().numpy()
        return {
            "psnr": vm_s["psnr"].numpy(),
            "msssim": batch_msssim(rec_sd.clamp(0, 1), m.ext.x).cpu().numpy(),
            "lpips": vm_s["lpips"].numpy(),
            "dino_cls": vm_s["dino_cls"].numpy(),
            "zd_ret_top1": zd_ret,
            "pix_cls1000_top1": (p_pix == m.ext.labels).astype(np.float32),
        }

    crossover_rows: dict[str, Any] = {}
    for b_sym in budgets_sym:
        cbr = b_sym / (3.0 * 256.0 * 256.0)
        b_entry: dict[str, Any] = {"complex_symbols": b_sym, "cbr": cbr, "arms": {}}

        sd_m = eval_sdvae_at_budget(b_sym, snr_v=4.0, sd_seed=909)
        b_entry["arms"]["SD_VAE_EigenJSCC"] = {k: paired_bootstrap_ci(v) for k, v in sd_m.items()}

        # Channel-only 16x16 PCA+Wiener baseline (r = 2*B / 256)
        r_16 = (2 * b_sym) // 256
        ym_pca16, _, _, _ = m.kron.transmit_lmmse(m.ext.y, 16, r_16, snr_db=4.0, mode_ordering="pca", power_alloc="uniform", seed=909)
        z_pca16 = m.w.inverse(ym_pca16)
        m_pca16 = score(m, m.ext, z_pca16, z_pca16)
        b_entry["arms"]["RAE_16x16_ChannelOnly_PCA"] = {k: paired_bootstrap_ci(v) for k, v in m_pca16.items()}

        for g_sp in [4, 8, 16]:
            r_g = (2 * b_sym) // (g_sp * g_sp)
            if r_g < 1 or r_g > 768:
                continue
            ym_g, Sm_g, Gm_g, tr_g = m.kron.transmit_lmmse(m.ext.y, g_sp, r_g, snr_db=4.0, seed=909)
            z_mmse_g = m.w.inverse(ym_g)
            m_g = score(m, m.ext, z_mmse_g, z_mmse_g)
            b_entry["arms"][f"RAE_Grid{g_sp}x{g_sp}_r{r_g}_NoFlow"] = {k: paired_bootstrap_ci(v) for k, v in m_g.items()}

        g_star, r_star = optimal_g_for_budget[b_sym]
        ym_st, Sm_st, Gm_st, tr_st = m.kron.transmit_lmmse(m.ext.y, g_star, r_star, snr_db=4.0, seed=909)
        z_mmse_st = m.w.inverse(ym_st)
        mt_st = make_meta_5d(200, 4.0, g_star, r_star, Gm_st, m.dev)
        y_flow_st = sample_conditional_covalign_flow(cond_dit, m.kron, ym_st, Sm_st, Gm_st, tr_st, mt_st, steps=8, stochastic=True, seed=2026)
        z_flow_st = m.w.inverse(y_flow_st)
        m_ours_st = score(m, m.ext, z_mmse_st, z_flow_st)
        b_entry["arms"]["Proposed_SpatialSpectral_CondCovAlignFlow"] = {k: paired_bootstrap_ci(v) for k, v in m_ours_st.items()}
        b_entry["selected_g_r"] = [g_star, r_star]
        b_entry["delta_vs_sdvae_lpips"] = paired_bootstrap_ci(m_ours_st["lpips"], sd_m["lpips"])
        b_entry["delta_vs_16x16_pca_lpips"] = paired_bootstrap_ci(m_ours_st["lpips"], m_pca16["lpips"])
        crossover_rows[f"B_{b_sym}"] = b_entry
    return crossover_rows


@torch.no_grad()
def snr_sweep(m, cond_dit, optimal_g_for_budget, repaint):
    sweep_rows: dict[str, Any] = {}
    for b_sym in [2048, 8192, 16384]:
        g_star, r_star = optimal_g_for_budget[b_sym]
        r_16 = (2 * b_sym) // 256
        cbr = b_sym / (3.0 * 256.0 * 256.0)
        bkey = f"B{b_sym}_cbr{cbr:.4f}_g{g_star}_r{r_star}"
        sweep_rows[bkey] = {"complex_symbols": b_sym, "cbr": cbr, "selected_g_r": [g_star, r_star], "snrs": {}}

        for snr_v in [0.0, 4.0, 8.0, 12.0]:
            skey = f"{snr_v:.0f}dB"
            # Isotropic whitened reference.
            y_zca = m.zca(m.ext.z)
            gen_z = torch.Generator(device=m.dev).manual_seed(909)
            snr_l = 10.0 ** (snr_v / 10.0)
            sig2 = 1.0 / snr_l
            hr = torch.randn((200, 1, max(1, (r_16 + 15) // 16)), device=m.dev, generator=gen_z)
            hi = torch.randn((200, 1, max(1, (r_16 + 15) // 16)), device=m.dev, generator=gen_z)
            hz = torch.sqrt(0.5 * (hr.square() + hi.square())).clamp_min(1e-3).repeat_interleave(16, dim=-1)[:, :, :r_16]
            yz_rx = torch.zeros_like(y_zca)
            yz_act = hz * y_zca[:, :, :r_16] + torch.randn((200, 256, r_16), device=m.dev, generator=gen_z) * math.sqrt(sig2)
            yz_rx[:, :, :r_16] = (hz / (hz.square() + sig2)) * yz_act
            z_zca_rx = m.zca.inverse(yz_rx)

            ym_pca, _, _, _ = m.kron.transmit_lmmse(m.ext.y, 16, r_16, snr_db=snr_v, mode_ordering="pca", power_alloc="uniform", seed=909)
            z_pca_rx = m.w.inverse(ym_pca)

            z_uncond_rx = m.w.inverse(repaint[(b_sym, snr_v)].to(m.dev))

            # The same LMMSE estimate feeds both paths.
            ym_ut, Sm_ut, Gm_ut, tr_ut = m.kron.transmit_lmmse(m.ext.y, g_star, r_star, snr_db=snr_v, seed=909)
            z_ut_mmse = m.w.inverse(ym_ut)

            mt_ut = make_meta_5d(200, snr_v, g_star, r_star, Gm_ut, m.dev)
            y_cond_det = sample_conditional_covalign_flow(cond_dit, m.kron, ym_ut, Sm_ut, Gm_ut, tr_ut, mt_ut, steps=8, stochastic=False, seed=2026)
            z_cond_det = m.w.inverse(y_cond_det)

            y_cond_stoch = sample_conditional_covalign_flow(cond_dit, m.kron, ym_ut, Sm_ut, Gm_ut, tr_ut, mt_ut, steps=8, stochastic=True, seed=2026)
            z_cond_stoch = m.w.inverse(y_cond_stoch)

            arms_eval = {
                "RAE_ZCA_Uniform": (z_zca_rx, z_zca_rx),
                "RAE_16x16_PCA_Wiener": (z_pca_rx, z_pca_rx),
                "Falsified_Uncond_CovAlign_RePaint": (z_ut_mmse, z_uncond_rx),
                "SpatialSpectral_Utility_NoFlow": (z_ut_mmse, z_ut_mmse),
                "Proposed_CondCovAlign_Determ": (z_ut_mmse, z_cond_det),
                "Proposed_CondCovAlign_StochFlow": (z_ut_mmse, z_cond_stoch),
            }
            raw_b: dict[str, dict[str, np.ndarray]] = {}
            ci_b: dict[str, Any] = {}
            for aname, (zm_in, zh_in) in arms_eval.items():
                raw_b[aname] = score(m, m.ext, zm_in, zh_in, bs=25)
                ci_b[aname] = {mk: paired_bootstrap_ci(v) for mk, v in raw_b[aname].items()}

            deltas_b = {
                base_n: {
                    mk: paired_bootstrap_ci(raw_b["Proposed_CondCovAlign_StochFlow"][mk], raw_b[base_n][mk])
                    for mk in ("psnr", "msssim", "lpips", "dino_cls", "zd_cls1000_top1", "zd_ret_top1", "zd_seg_iou", "pix_cls1000_top1")
                }
                for base_n in ("RAE_ZCA_Uniform", "RAE_16x16_PCA_Wiener", "Falsified_Uncond_CovAlign_RePaint", "SpatialSpectral_Utility_NoFlow", "Proposed_CondCovAlign_Determ")
            }
            sweep_rows[bkey]["snrs"][skey] = {"arms": ci_b, "paired_deltas_stoch_flow_vs_baselines": deltas_b}
    return sweep_rows


@torch.no_grad()
def kodak_transfer(m, cond_dit, optimal_g_for_budget):
    kodak_rows: dict[str, Any] = {}
    for b_sym in [2048, 8192]:
        g_star, r_star = optimal_g_for_budget[b_sym]
        r_16 = (2 * b_sym) // 256
        ym_kp, _, _, _ = m.kron.transmit_lmmse(m.kodak.y, 16, r_16, snr_db=4.0, mode_ordering="pca", power_alloc="uniform", seed=606)
        ym_ku, Sm_ku, Gm_ku, tr_ku = m.kron.transmit_lmmse(m.kodak.y, g_star, r_star, snr_db=4.0, seed=606)
        mt_ku = make_meta_5d(24, 4.0, g_star, r_star, Gm_ku, m.dev)
        y_kf = sample_conditional_covalign_flow(cond_dit, m.kron, ym_ku, Sm_ku, Gm_ku, tr_ku, mt_ku, steps=8, stochastic=True, seed=2026)

        m_kp = score(m, m.kodak, m.w.inverse(ym_kp), m.w.inverse(ym_kp))
        m_kn = score(m, m.kodak, m.w.inverse(ym_ku), m.w.inverse(ym_ku))
        m_kf = score(m, m.kodak, m.w.inverse(ym_ku), m.w.inverse(y_kf))

        kodak_rows[f"B_{b_sym}_4dB"] = {
            "selected_g_r": [g_star, r_star],
            "RAE_16x16_PCA_Wiener": {k: paired_bootstrap_ci(v) for k, v in m_kp.items()},
            "SpatialSpectral_Utility_NoFlow": {k: paired_bootstrap_ci(v) for k, v in m_kn.items()},
            "Proposed_CondCovAlign_StochFlow": {k: paired_bootstrap_ci(v) for k, v in m_kf.items()},
            "delta_lpips_vs_pca": paired_bootstrap_ci(m_kf["lpips"], m_kp["lpips"]),
            "delta_lpips_vs_noflow": paired_bootstrap_ci(m_kf["lpips"], m_kn["lpips"]),
        }
    return kodak_rows


def isotropic():
    start = time.monotonic()
    m, bank, rgb = prepare_training(6000, with_vae=True)
    grids, selection = select_grids(m)
    cache = unconditional_cache(m)
    net, history, _, _ = train(m, bank, rgb, grids, isotropic=True)
    del bank, rgb
    ceiling = score(m, m.ext, m.ext.z, m.ext.z)
    report = {
        "paper": "Kronecker spatial-spectral RAE conditional flow",
        "backbones": {
            "encoder_decoder": "NYU DINOv2-wReg-B RAE",
            "generative_prior": "CovAlign DiT-B 400k",
            "trainable_params_millions": sum(p.numel() for p in net.trainable_parameters()) / 1e6,
            "training_split": "Train6K",
        },
        "clean_rae_ceiling_ext200": {k: float(v.mean()) for k, v in ceiling.items()},
        "val64_spatial_spectral_selection": selection,
        "training_trajectory_val32": history,
        "exp_p2a_spatial_spectral_crossover_4dB": crossover(m, net, grids),
        "exp_p2b_ext200_snr_and_flow_benchmark": snr_sweep(m, net, grids, cache),
        "exp_p2c_kodak24_ood_transfer": kodak_transfer(m, net, grids),
        "elapsed_sec": time.monotonic() - start,
    }
    atomic_json_dump(RESULTS / "spatial_spectral_phase.json", report)


def rectangular():
    t0 = time.time()
    m, bank, rgb = prepare_training(4000)
    optimal_g_r = {**RECT, 16384: (16, 128)}
    bridge, _, step0_val, best_mean_lp = train(m, bank, rgb, optimal_g_r, isotropic=False)
    del bank, rgb
    out_bridge: dict[str, Any] = {"step0_noflow_val32": step0_val, "best_val32_mean_lpips": best_mean_lp, "ext200": {}, "kodak24_4dB": {}}

    for b_sym in [1024, 2048, 4096, 8192, 16384]:
        g_st, r_st = optimal_g_r[b_sym]
        r_16 = (2 * b_sym) // 256
        bkey = f"B_{b_sym}_g{g_st}_r{r_st}"
        out_bridge["ext200"][bkey] = {}
        snrs_list = [0.0, 4.0, 8.0, 12.0] if b_sym in (2048, 8192, 16384) else [4.0]
        for snr_v in snrs_list:
            skey = f"{snr_v:.0f}dB"
            ym_pca, _, _, _ = m.kron.transmit_lmmse(m.ext.y, 16, r_16, snr_db=snr_v, mode_ordering="pca", power_alloc="uniform", seed=909)
            ym_ut, Sm_ut, Gm_ut, tr_ut = m.kron.transmit_lmmse(m.ext.y, g_st, r_st, snr_db=snr_v, seed=909)
            mt_ut = make_meta_5d(200, snr_v, g_st, r_st, Gm_ut, m.dev)
            y_br_stoch = sample_anisotropic_posterior_bridge(bridge, m.kron, ym_ut, Sm_ut, Gm_ut, tr_ut, mt_ut, steps=6, stochastic=True, seed=2026)
            y_br_det = sample_anisotropic_posterior_bridge(bridge, m.kron, ym_ut, Sm_ut, Gm_ut, tr_ut, mt_ut, steps=6, stochastic=False, seed=2026)

            z_pca = m.w.inverse(ym_pca)
            z_nf = m.w.inverse(ym_ut)
            z_bs = m.w.inverse(y_br_stoch)
            z_bd = m.w.inverse(y_br_det)

            m_pca = score(m, m.ext, z_pca, z_pca)
            m_nf = score(m, m.ext, z_nf, z_nf)
            m_bd = score(m, m.ext, z_nf, z_bd)
            m_bs = score(m, m.ext, z_nf, z_bs)

            out_bridge["ext200"][bkey][skey] = {
                "RAE_16x16_PCA_Wiener": {k: paired_bootstrap_ci(v) for k, v in m_pca.items()},
                "SpatialSpectral_Utility_NoFlow": {k: paired_bootstrap_ci(v) for k, v in m_nf.items()},
                "AnisoBridge_Determ": {k: paired_bootstrap_ci(v) for k, v in m_bd.items()},
                "AnisoBridge_Stoch": {k: paired_bootstrap_ci(v) for k, v in m_bs.items()},
                "delta_stoch_vs_noflow": {k: paired_bootstrap_ci(m_bs[k], m_nf[k]) for k in ("psnr", "msssim", "lpips", "dino_cls", "pix_cls1000_top1")},
                "delta_stoch_vs_pca16": {k: paired_bootstrap_ci(m_bs[k], m_pca[k]) for k in ("psnr", "msssim", "lpips", "dino_cls", "zd_cls1000_top1", "zd_ret_top1", "pix_cls1000_top1")},
            }

    for b_sym in [2048, 8192, 16384]:
        g_st, r_st = optimal_g_r[b_sym]
        r_16 = (2 * b_sym) // 256
        ym_kp, _, _, _ = m.kron.transmit_lmmse(m.kodak.y, 16, r_16, snr_db=4.0, mode_ordering="pca", power_alloc="uniform", seed=606)
        ym_ku, Sm_ku, Gm_ku, tr_ku = m.kron.transmit_lmmse(m.kodak.y, g_st, r_st, snr_db=4.0, seed=606)
        mt_ku = make_meta_5d(24, 4.0, g_st, r_st, Gm_ku, m.dev)
        y_kb = sample_anisotropic_posterior_bridge(bridge, m.kron, ym_ku, Sm_ku, Gm_ku, tr_ku, mt_ku, steps=6, stochastic=True, seed=2026)

        m_kp = score(m, m.kodak, m.w.inverse(ym_kp), m.w.inverse(ym_kp))
        m_kn = score(m, m.kodak, m.w.inverse(ym_ku), m.w.inverse(ym_ku))
        m_kb = score(m, m.kodak, m.w.inverse(ym_ku), m.w.inverse(y_kb))
        out_bridge["kodak24_4dB"][f"B_{b_sym}"] = {
            "PCA16_lpips": paired_bootstrap_ci(m_kp["lpips"]),
            "UtilNoFlow_lpips": paired_bootstrap_ci(m_kn["lpips"]),
            "AnisoBridge_lpips": paired_bootstrap_ci(m_kb["lpips"]),
            "delta_vs_noflow_lpips": paired_bootstrap_ci(m_kb["lpips"], m_kn["lpips"]),
            "delta_vs_pca16_lpips": paired_bootstrap_ci(m_kb["lpips"], m_kp["lpips"]),
        }

    out_bridge["elapsed_sec"] = time.time() - t0
    atomic_json_dump(RESULTS / "rectangular_anisobridge.json", out_bridge)
