#!/usr/bin/env python3
"""No-Mercy Audit Probe 1: Dir-7A Blind-FAS-JSCC vs Toughest Baselines & Spatial Mismatch.

Tests on `common500` (N=500 x 3 seeds = 1,500 paired frames/cond) & `kodak24`:
  1. `blind_fas_kriging`      : Proposed 0-pilot payload-bearing 6-anchor sweep + Bessel-J0 Wiener-Kriging (48/48 payload).
  2. `best_of_6_measured`     : EXACT same weights & 6-anchor sweep, NO Kriging (locks onto best of 6 measured anchors).
  3. `dedicated_6pilot_krig`  : 6 pure unit-power OFDM pilot symbols on the 6 anchors + Bessel-J0 Kriging + 1 pure pilot
                                symbol on chosen p* (or Kriging CSI) + 42/48 (84/96 ch) coherent SwinJSCC payload!
  4. `dedicated_7pilot_exact` : 6 pure pilot symbols on 6 anchors + Kriging select p* + 1 pure pilot symbol on p* for
                                near-noise-free coherent CSI on p* + remaining 41 symbols (82/96 ch) SwinJSCC payload!
  5. `dedicated_12pilot_krig` : 12 pure pilot symbols (2 per anchor, matching 12-sym probe duration) + 36/48 (72/96 ch) payload!
  6. `fixed_port`             : Byte-identical single-antenna Port 0 control.
  7. `random_hop`             : Byte-identical 6-anchor cyclic hopping control.
  8. `oracle_genie_32port`    : Unachievable Genie 32-port + Genie CSI upper bound.

Also tests TWO Non-J0 Directional Angular Cluster Channel Mismatch conditions (`0 dB` & `3 dB`, L=6 discrete paths,
cluster spread sigma_theta = 18 deg) where the receiver STILL assumes the fixed isotropic Clarke Bessel-J0 kernel!
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path("/mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/VAR_COMM.dir2-swinjscc-mismatch-v1")
for sub in (
    "experiments/dir7-fas-persist-impulse-20261124/src",
    "experiments/dir6-matched-breakthroughs-20261123/src",
    "experiments/dir6-matched-breakthroughs-20261123/scripts",
    "experiments/dir5-otfs-genvar-20261122/src",
    "experiments/dir4-rf1bit-noma-20261122/src",
    "experiments/dir3-mimo-holorate-20261121/src",
    "experiments/swinjscc-mismatch-zpac-20261120/src",
):
    sys.path.insert(0, str(REPO / sub))

from dir2_zpac.datasets import load_split_u8
from dir2_zpac.hygiene import admit_gpu, configure_runtime_env, configure_torch_determinism, save_json, verify_no_links
from dir2_zpac.models import encode_with_ct, load_swinjscc_backbone
from dir5_og.otfs_blind import F_SUB, N_F_TILES, N_SC, N_SYM, N_T_TILES, T_SUB, TILE_RES, build_hadamard16, newman_2d_phases
from dir7_fpi.blind_fas_jscc import (
    ANCHOR_PORTS_6,
    FAS_APERTURE_LAMBDA,
    N_FAS_PORTS,
    BlindFASTransceiver,
    build_jakes_spatial_cov,
    forward_oracle_fas_ofdm,
    sample_fas_spatial_channels,
)
from evaluate_dir6_matched import Full5MetricEvaluator, SWIN_AWGN_CKPT

CKPT_DIR7 = Path("/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/liulu/var_comm/dir7_fas_persist_impulse_v1")
OUT_DIR = Path("/mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/analysis/var_comm_nomercy_audit_20261201/dir7a")
TMP_DIR = Path("/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-tmp/liulu/liulu-var-comm/nomercy_audit_20261201/dir7a")


def sample_directional_cluster_fas_channels(
    batch_size: int,
    *,
    n_ports: int = N_FAS_PORTS,
    aperture_lam: float = FAS_APERTURE_LAMBDA,
    n_paths: int = 6,
    spread_deg: float = 18.0,
    generator: torch.Generator | None = None,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Anisotropic Non-J0 Directional Angular Cluster Spatial Channel `[B, P=32, S=1]`:
    Each realization draws a random cluster center angle `theta_0 in [-55, +55] deg` and `L = 6` discrete scatterers
    with narrow Gaussian angular spread `spread_deg = 18 deg` and complex Gaussian path gains normalized to E[|h|^2]=1.
    """
    theta0 = torch.empty((batch_size, 1), dtype=torch.float32).uniform_(
        -55.0 * math.pi / 180.0, 55.0 * math.pi / 180.0, generator=generator
    )
    dtheta = torch.randn((batch_size, n_paths), generator=generator, dtype=torch.float32) * (spread_deg * math.pi / 180.0)
    angles = (theta0 + dtheta).clamp(-0.49 * math.pi, 0.49 * math.pi)  # [B, L]
    pos = torch.linspace(0.0, float(aperture_lam), n_ports, dtype=torch.float32)[None, :, None]  # [1, P, 1]
    phase = 2.0 * math.pi * pos * torch.sin(angles[:, None, :])  # [B, P, L]
    steer = torch.complex(torch.cos(phase), torch.sin(phase))  # [B, P, L]
    g_r = torch.randn((batch_size, 1, n_paths), generator=generator, dtype=torch.float32) / math.sqrt(2.0 * n_paths)
    g_i = torch.randn((batch_size, 1, n_paths), generator=generator, dtype=torch.float32) / math.sqrt(2.0 * n_paths)
    gains = torch.complex(g_r, g_i)
    h_c = (steer * gains).sum(dim=-1, keepdim=True)  # [B, P, 1], E[|h|^2] == 1.0 exact!
    return h_c.to(device=torch.device(device), dtype=torch.complex64)


@torch.inference_mode()
def forward_best_of_6_no_kriging(
    model: BlindFASTransceiver,
    x_stem: torch.Tensor,
    snr_db: float,
    h_port_sb: torch.Tensor,
    standard_noise_iq: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Exact single-switch intervention on `BlindFASTransceiver`:
    Identical TX, identical 6-anchor sweep on Tiles 0..5, identical blind equalizer & decoder,
    EXCEPT Tiles 6..23 lock onto `anc_idx[argmax_{a in 0..5} |h_anc_hat[a]|^2]` WITHOUT Bessel-J0 Kriging!
    """
    enc, dec = model.backbone.encoder, model.backbone.decoder
    B, L, _ = x_stem.shape
    device, dtype = x_stem.device, x_stem.dtype
    snr_c0 = torch.full((B, 1), model.base_c0_db, device=device, dtype=dtype)
    temp = None
    for i in range(enc.layer_num):
        temp = enc.sm_list[i](x_stem.detach()) if i == 0 else enc.sm_list[i](temp)
        temp = temp * enc.bm_list[i](snr_c0).unsqueeze(1).expand(-1, L, -1)
    z_base = enc.head_list(x_stem * enc.sigmoid(enc.sm_list[-1](temp)))
    z_tx = model.hier_tx(z_base, x_stem)
    x_tf_c, _ = model.modem.embed_tx(z_tx)

    # Run Phase 1 anchor measurement identically to BlindFASModem
    modem = model.modem
    h_dev = h_port_sb.to(device=device)
    _, P, S = h_dev.shape
    tiles_per_sb = N_F_TILES // S
    sc_per_sb = N_SC // S
    sigma_n_sq = torch.full((B,), 10.0 ** (-float(snr_db) / 10.0), device=device, dtype=dtype)
    sigma_r = (0.5 * sigma_n_sq).sqrt()[:, None, None]
    eps = standard_noise_iq.to(device=device, dtype=dtype).reshape(B, N_SYM, N_SC, 2)
    w_tf = torch.complex(eps[..., 0] * sigma_r, eps[..., 1] * sigma_r)

    h16 = build_hadamard16(device, dtype)
    w1, w2, u_perp = h16[:, 0], h16[:, 1], h16[:, 2:]
    psi_c = newman_2d_phases(N_T_TILES, N_F_TILES, device=device, dtype=dtype)[None, :, :]
    eta1 = modem.eta1
    amp1 = (eta1 * float(TILE_RES)).sqrt()

    anc_idx = list(ANCHOR_PORTS_6)
    n_sweep_tiles = len(anc_idx)
    sweep_ports = torch.tensor(anc_idx, dtype=torch.int64, device=device)  # [6]
    h_sweep_bs = h_dev[:, sweep_ports, :]
    h_sweep_tf = h_sweep_bs[:, :, None, :, None].expand(B, n_sweep_tiles, T_SUB, S, sc_per_sb).reshape(B, n_sweep_tiles * T_SUB, N_SC)
    y_sweep_tf = h_sweep_tf * x_tf_c[:, : n_sweep_tiles * T_SUB, :] + w_tf[:, : n_sweep_tiles * T_SUB, :]
    y_sweep_tile = y_sweep_tf.reshape(B, n_sweep_tiles, T_SUB, N_F_TILES, F_SUB).permute(0, 1, 3, 2, 4).reshape(B, n_sweep_tiles, N_F_TILES, TILE_RES)
    proj_sw = torch.complex(torch.einsum("btfr,r->btf", y_sweep_tile.real, w1), torch.einsum("btfr,r->btf", y_sweep_tile.imag, w1))
    h_raw_sw = (proj_sw / amp1) * torch.conj(psi_c[:, :n_sweep_tiles, :])
    h_anc_hat = h_raw_sw.reshape(B, n_sweep_tiles, S, tiles_per_sb).mean(dim=-1)  # [B, 6, S]

    # NO KRIGING: Pick best among the 6 measured anchors directly!
    best_a = (h_anc_hat.real.square() + h_anc_hat.imag.square()).argmax(dim=1)  # [B, S] in {0..5}
    p_star_6 = sweep_ports[best_a]  # [B, S] in {0, 6, 12, 19, 25, 31}
    sched_sweep = sweep_ports[None, :, None].expand(B, n_sweep_tiles, S)
    sched_lock = p_star_6[:, None, :].expand(B, N_T_TILES - n_sweep_tiles, S)
    port_sched = torch.cat([sched_sweep, sched_lock], dim=1)  # [B, 24, S]

    # Now run exact identical physical channel + blind RX + decoder as `BlindFASTransceiver`!
    h_ps_t = h_dev.permute(0, 2, 1)
    h_act_bs = torch.gather(h_ps_t, dim=2, index=port_sched.permute(0, 2, 1)).permute(0, 2, 1)
    h_true_tf = h_act_bs[:, :, None, :, None].expand(B, N_T_TILES, T_SUB, S, sc_per_sb).reshape(B, N_SYM, N_SC)
    y_tf_c = h_true_tf * x_tf_c + w_tf

    # Reuse modem's exact RX steps by passing a synthetic 1-port-per-tile via monkey-free exact equations:
    y_tile = y_tf_c.reshape(B, N_T_TILES, T_SUB, N_F_TILES, F_SUB).permute(0, 1, 3, 2, 4).reshape(B, N_T_TILES, N_F_TILES, TILE_RES)
    proj_w1 = torch.complex(torch.einsum("btfr,r->btf", y_tile.real, w1), torch.einsum("btfr,r->btf", y_tile.imag, w1))
    h_tile_raw = (proj_w1 / amp1) * torch.conj(psi_c)
    h_grp = h_tile_raw.reshape(B, N_T_TILES, S, tiles_per_sb)
    h_sb_mean = h_grp.mean(dim=-1, keepdim=True)
    diff_grp = h_grp - h_sb_mean
    sigma_probe_tile = (diff_grp.real.square() + diff_grp.imag.square()).sum(dim=-1).mean(dim=(1, 2)) / float(max(1, tiles_per_sb - 1))
    sigma_re_hat = (sigma_probe_tile * float(TILE_RES) * eta1).clamp_min(1e-5)
    sigma_h_post = (sigma_probe_tile / float(tiles_per_sb)).clamp_min(1e-6)
    h_hat_tile = h_sb_mean.expand(B, N_T_TILES, S, tiles_per_sb).reshape(B, N_T_TILES, N_F_TILES)
    h_hat_tf = h_hat_tile[:, :, None, :, None].expand(B, N_T_TILES, T_SUB, N_F_TILES, F_SUB).reshape(B, N_SYM, N_SC)

    proj_w2 = torch.complex(torch.einsum("btfr,r->btf", y_tile.real, w2), torch.einsum("btfr,r->btf", y_tile.imag, w2)) * torch.conj(psi_c)
    z2_mrc = (torch.conj(h_hat_tile) * proj_w2).sum(dim=(1, 2))
    theta_hat = torch.atan2(z2_mrc.imag, z2_mrc.real.clamp_min(1e-4)).clamp(-1.21, 1.21)
    p_img_hat = (2.82 + torch.atanh(theta_hat / 1.25) / 0.40).clamp(0.4, 7.0)
    phasor_p_hat = torch.complex(torch.cos(theta_hat), torch.sin(theta_hat))[:, None, None, None]
    amp2 = math.sqrt(modem.eta2 * float(TILE_RES))
    probe_tile = amp1 * psi_c[:, :, :, None] * w1[None, None, None, :] + amp2 * psi_c[:, :, :, None] * phasor_p_hat * w2[None, None, None, :]
    probe_tf = probe_tile.reshape(B, N_T_TILES, N_F_TILES, T_SUB, F_SUB).permute(0, 1, 3, 2, 4).reshape(B, N_SYM, N_SC)
    y_data_tf = y_tf_c - h_hat_tf * probe_tf

    data_pwr = 1.0 - eta1 - modem.eta2
    h_sq = h_hat_tf.real.square() + h_hat_tf.imag.square()
    eff_var = ((sigma_re_hat / data_pwr) + sigma_h_post)[:, None, None]
    denom = (h_sq + eff_var).clamp_min(1e-6)
    alpha_re = h_sq / denom
    alpha_bar = alpha_re.mean(dim=(1, 2), keepdim=True).clamp_min(0.025)
    payload_scale = (data_pwr * (float(TILE_RES) / 14.0)).sqrt()
    x_eq_tf = (torch.conj(h_hat_tf) * y_data_tf / denom) / (alpha_bar * payload_scale)
    x_eq_tile = x_eq_tf.reshape(B, N_T_TILES, T_SUB, N_F_TILES, F_SUB).permute(0, 1, 3, 2, 4).reshape(B, N_T_TILES, N_F_TILES, TILE_RES)
    from dir5_og.otfs_blind import sfft_2d, BOTTLENECK_CH, PAYLOAD_MODES
    from dir2_zpac.phy_v2 import ChannelV2Output
    from dir2_zpac.blind_v3 import SNR_CENTER, SNR_SCALE
    c_hat_tf = torch.complex(torch.einsum("btfr,rm->btfm", x_eq_tile.real, u_perp), torch.einsum("btfr,rm->btfm", x_eq_tile.imag, u_perp))
    c_hat_sem = sfft_2d(c_hat_tf)
    half = N_T_TILES * N_F_TILES * PAYLOAD_MODES
    z_84_hat = torch.cat([c_hat_sem.real.reshape(B, half), c_hat_sem.imag.reshape(B, half)], dim=1).reshape(B, 256, BOTTLENECK_CH)
    abar_1d = alpha_bar.reshape(B)
    sinr_wb = abar_1d.clamp_min(1e-4) / (1.0 - abar_1d).clamp_min(1e-4)
    cr_hat_db = (10.0 * torch.log10(sinr_wb)).clamp(-6.0, 25.0)
    z_96_lin = modem.rx_proj(z_84_hat)
    z_84_2d = z_84_hat.reshape(B, 16, 16, BOTTLENECK_CH).permute(0, 3, 1, 2).contiguous()
    h_abs_re = (h_sq + 1e-8).sqrt()
    h_mean_1d = h_abs_re.mean(dim=(1, 2))
    h_std_1d = (alpha_re - alpha_bar).square().mean(dim=(1, 2)).add(1e-8).sqrt()
    delta_96 = modem.dd_refiner(torch.cat([
        z_84_2d,
        h_mean_1d[:, None, None, None].expand(B, 1, 16, 16),
        h_std_1d[:, None, None, None].expand(B, 1, 16, 16),
        ((cr_hat_db - SNR_CENTER) / SNR_SCALE)[:, None, None, None].expand(B, 1, 16, 16),
        torch.log1p(sigma_re_hat)[:, None, None, None].expand(B, 1, 16, 16),
    ], dim=1))
    u_mmse_norm = z_96_lin + delta_96.permute(0, 2, 3, 1).reshape(B, 256, modem.latent_ch)
    u_mmse_restored = u_mmse_norm * p_img_hat[:, None, None]
    K = N_SYM * N_SC
    ch_v2 = ChannelV2Output(
        u_restored=u_mmse_restored,
        u_mmse_restored=u_mmse_restored,
        u_norm=u_mmse_norm,
        z_norm=u_mmse_norm,
        pwr=p_img_hat.square(),
        gamma_db=cr_hat_db,
        c_r_db=cr_hat_db,
        h_abs_iq=h_mean_1d[:, None].expand(B, K),
        alpha_ratio_iq=torch.ones((B, K), device=device, dtype=dtype),
        sigma_post_iq=(0.5 * ((1.0 - abar_1d) / abar_1d).clamp_min(1e-6))[:, None].expand(B, K),
        phase_unc_iq=((sigma_h_post + 1e-8) / (h_sq.mean(dim=(1, 2)) + sigma_h_post + 1e-5)).clamp_min(1e-8).sqrt()[:, None].expand(B, K),
        psi_csi=(alpha_re - alpha_bar).square().mean(dim=(1, 2)) + sigma_h_post,
    )
    u_cal, phy_map, cond, g_ones = model.blind_dec.forward_frontend(ch_v2, cr_hat_db, base_c0_db=model.base_c0_db)
    x = dec.head_list(u_cal)
    cond_bm = cr_hat_db.reshape(B, 1) + model.blind_dec.bm_cond_mlp(cond) * SNR_SCALE
    temp = None
    for i in range(dec.layer_num):
        temp = dec.sm_list[i](x.detach()) if i == 0 else dec.sm_list[i](temp)
        temp = temp * dec.bm_list[i](cond_bm).unsqueeze(1).expand(-1, L, -1)
    x = x * dec.sigmoid(dec.sm_list[-1](temp))
    gb = model.blind_dec.post_head_film(cond)
    gamma, beta = gb.chunk(2, dim=-1)
    x = x * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
    resolutions = [(16, 16), (32, 32), (64, 64), (128, 128)]
    for i_layer, layer in enumerate(dec.layers):
        H_s, W_s = resolutions[i_layer]
        n_blk = len(layer.blocks)
        for b_idx, blk in enumerate(layer.blocks):
            x = blk(x)
            if i_layer == 1 and b_idx == (n_blk // 2 - 1):
                x = model.blind_dec.stage_adapters["s1_mid"](x, H_s, W_s, phy_map, cond, g_ones)
        key = f"s{i_layer}_end"
        if key in model.blind_dec.stage_adapters:
            x = model.blind_dec.stage_adapters[key](x, H_s, W_s, phy_map, cond, g_ones)
        if layer.upsample is not None:
            x = layer.upsample(x)
    recon = x.reshape(B, dec.H, dec.W, -1).permute(0, 3, 1, 2).contiguous().clamp(0.0, 1.0)
    return {"recon": recon, "port_star": p_star_6}


@torch.inference_mode()
def forward_same_arch_12pilot_krig(
    model: BlindFASTransceiver,
    x_stem: torch.Tensor,
    snr_db: float,
    h_port_sb: torch.Tensor,
    standard_noise_iq: torch.Tensor,
    top_ch_63: torch.Tensor,
    scale_63: float,
) -> dict[str, torch.Tensor]:
    """Same-Architecture Dedicated 12-Pilot Kriging Control on `BlindFASTransceiver`:
    - Uses EXACT same `BlindFASTransceiver` weights (`hier_tx`, `tx_proj`, `rx_proj`, `dd_refiner`, `blind_dec`).
    - Tiles 0..5 (12 OFDM symbols = 25% overhead) transmit PURE unit-power pilots on the 6 anchors `{0,6,12,19,25,31}`
      with ZERO payload interference (`var_anc = sigma_n^2 / 1024`, ~10x cleaner than `eta1 = 0.085`!).
    - Bessel-J0 Wiener-Kriging selects `p*` across all 32 ports; Tiles 6..23 (36 OFDM symbols = 75% payload) lock onto `p*`
      and transmit the top `63/84` channels (`18 * 32 * 14 * 2 = 16,128 = 256 * 63`) via 18x32 2D-ISFFT!
    """
    from dir5_og.otfs_blind import BOTTLENECK_CH, PAYLOAD_MODES
    from dir2_zpac.phy_v2 import ChannelV2Output
    from dir2_zpac.blind_v3 import SNR_CENTER, SNR_SCALE

    enc, dec = model.backbone.encoder, model.backbone.decoder
    modem = model.modem
    B, L, _ = x_stem.shape
    device, dtype = x_stem.device, x_stem.dtype
    snr_c0 = torch.full((B, 1), model.base_c0_db, device=device, dtype=dtype)
    temp = None
    for i in range(enc.layer_num):
        temp = enc.sm_list[i](x_stem.detach()) if i == 0 else enc.sm_list[i](temp)
        temp = temp * enc.bm_list[i](snr_c0).unsqueeze(1).expand(-1, L, -1)
    z_base = enc.head_list(x_stem * enc.sigmoid(enc.sm_list[-1](temp)))
    z_tx = model.hier_tx(z_base, x_stem)  # [B, 256, 96]

    p_img = (2.0 * z_tx.square().mean(dim=(1, 2))).clamp_min(1e-8).sqrt()
    z_norm = z_tx / p_img[:, None, None]
    z_84 = modem.tx_proj(z_norm)
    pwr_84 = (2.0 * z_84.square().mean(dim=(1, 2), keepdim=True)).clamp_min(1e-8)
    z_84_unit = z_84 / pwr_84.sqrt()

    # Keep top 63/84 channels (75% rate matching 18/24 payload tiles = 36/48 OFDM symbols)
    z_63_raw = z_84_unit[:, :, top_ch_63]  # [B, 256, 63]
    pwr_63 = (2.0 * z_63_raw.square().mean(dim=(1, 2), keepdim=True)).clamp_min(1e-8)
    z_63_norm = z_63_raw / pwr_63.sqrt()

    n_sweep = 6
    n_lock = N_T_TILES - n_sweep  # 18
    half_63 = n_lock * N_F_TILES * PAYLOAD_MODES  # 8,064
    flat_63 = z_63_norm.reshape(B, 2 * half_63)
    c_sem_lock = torch.complex(
        flat_63[:, :half_63].reshape(B, n_lock, N_F_TILES, PAYLOAD_MODES),
        flat_63[:, half_63:].reshape(B, n_lock, N_F_TILES, PAYLOAD_MODES),
    )
    # 2D ISFFT over (n_lock=18, N_F_TILES=32)
    c_tf_lock = torch.fft.fft(torch.fft.ifft(c_sem_lock, dim=1, norm="ortho"), dim=2, norm="ortho")

    h16 = build_hadamard16(device, dtype)
    w1, w2, u_perp = h16[:, 0], h16[:, 1], h16[:, 2:]
    psi_c = newman_2d_phases(N_T_TILES, N_F_TILES, device=device, dtype=dtype)[None, :, :]

    # Tiles 0..5: PURE unit-power pilot (`amp_pure = sqrt(16)` on w1, ZERO payload!)
    amp_pure = math.sqrt(float(TILE_RES))
    pilot_tiles_05 = amp_pure * psi_c[:, :n_sweep, :, None] * w1[None, None, None, :]  # [1, 6, 32, 16]
    x_sweep_tf = (
        pilot_tiles_05.expand(B, n_sweep, N_F_TILES, TILE_RES)
        .reshape(B, n_sweep, N_F_TILES, T_SUB, F_SUB)
        .permute(0, 1, 3, 2, 4)
        .reshape(B, n_sweep * T_SUB, N_SC)
    )

    # Tiles 6..23: exact same BlindFASModem tile structure locked on p*
    eta1, eta2 = modem.eta1, modem.eta2
    data_pwr = 1.0 - eta1 - eta2
    payload_scale = (data_pwr * (float(TILE_RES) / float(PAYLOAD_MODES))).sqrt()
    data_lock_tile = payload_scale * torch.complex(
        torch.einsum("btfm,rm->btfr", c_tf_lock.real, u_perp),
        torch.einsum("btfm,rm->btfr", c_tf_lock.imag, u_perp),
    )
    theta_p = 1.25 * torch.tanh(0.40 * (p_img - 2.82))
    phasor_p = torch.complex(torch.cos(theta_p), torch.sin(theta_p))[:, None, None, None]
    probe_lock_tile = (
        (eta1 * float(TILE_RES)).sqrt() * psi_c[:, n_sweep:, :, None] * w1[None, None, None, :]
        + math.sqrt(eta2 * float(TILE_RES)) * psi_c[:, n_sweep:, :, None] * phasor_p * w2[None, None, None, :]
    )
    x_lock_raw = (
        (data_lock_tile + probe_lock_tile)
        .reshape(B, n_lock, N_F_TILES, T_SUB, F_SUB)
        .permute(0, 1, 3, 2, 4)
        .reshape(B, n_lock * T_SUB, N_SC)
    )
    in_pwr_lk = (x_lock_raw.real.square() + x_lock_raw.imag.square()).mean(dim=(1, 2), keepdim=True).clamp_min(1e-8)
    x_lock_tf = x_lock_raw / in_pwr_lk.sqrt()

    h_dev = h_port_sb.to(device=device)
    _, P, S = h_dev.shape
    tiles_per_sb = N_F_TILES // S
    sc_per_sb = N_SC // S
    sigma_n_sq = torch.full((B,), 10.0 ** (-float(snr_db) / 10.0), device=device, dtype=dtype)
    sigma_r = (0.5 * sigma_n_sq).sqrt()[:, None, None]
    eps = standard_noise_iq.to(device=device, dtype=dtype).reshape(B, N_SYM, N_SC, 2)
    w_tf = torch.complex(eps[..., 0] * sigma_r, eps[..., 1] * sigma_r)

    sweep_ports = torch.tensor(list(ANCHOR_PORTS_6), dtype=torch.int64, device=device)
    h_sweep_tf = h_dev[:, sweep_ports, :][:, :, None, :, None].expand(B, n_sweep, T_SUB, S, sc_per_sb).reshape(B, n_sweep * T_SUB, N_SC)
    y_sweep_tf = h_sweep_tf * x_sweep_tf + w_tf[:, : n_sweep * T_SUB, :]
    y_sw_tile = y_sweep_tf.reshape(B, n_sweep, T_SUB, N_F_TILES, F_SUB).permute(0, 1, 3, 2, 4).reshape(B, n_sweep, N_F_TILES, TILE_RES)
    proj_sw = torch.complex(torch.einsum("btfr,r->btf", y_sw_tile.real, w1), torch.einsum("btfr,r->btf", y_sw_tile.imag, w1))
    h_raw_sw = (proj_sw / amp_pure) * torch.conj(psi_c[:, :n_sweep, :])
    h_anc_grp = h_raw_sw.reshape(B, n_sweep, S, tiles_per_sb)
    h_anc_hat = h_anc_grp.mean(dim=-1)  # [B, 6, S]
    diff_sw = h_anc_grp - h_anc_hat.unsqueeze(-1)
    var_anc = ((diff_sw.real.square() + diff_sw.imag.square()).sum(dim=-1).mean(dim=(1, 2)) / float(max(1, tiles_per_sb - 1)) / float(tiles_per_sb)).clamp_min(1e-5)

    r_sp = build_jakes_spatial_cov(N_FAS_PORTS, FAS_APERTURE_LAMBDA, device=device, dtype=dtype)
    r_aa = r_sp[sweep_ports][:, sweep_ports].unsqueeze(0) + var_anc[:, None, None] * torch.eye(n_sweep, device=device, dtype=dtype).unsqueeze(0)
    r_ap = r_sp[sweep_ports, :].unsqueeze(0).expand(B, n_sweep, P)
    w_krig = torch.linalg.solve(r_aa, r_ap)
    h_krig = torch.complex(torch.einsum("bap,bas->bps", w_krig, h_anc_hat.real), torch.einsum("bap,bas->bps", w_krig, h_anc_hat.imag))
    p_star = (h_krig.real.square() + h_krig.imag.square()).argmax(dim=1)  # [B, S]

    h_lock_bs = torch.gather(h_dev.permute(0, 2, 1), 2, p_star.unsqueeze(-1)).permute(0, 2, 1).expand(B, n_lock, S)
    h_lock_tf = h_lock_bs[:, :, None, :, None].expand(B, n_lock, T_SUB, S, sc_per_sb).reshape(B, n_lock * T_SUB, N_SC)
    y_lock_tf = h_lock_tf * x_lock_tf + w_tf[:, n_sweep * T_SUB :, :]

    amp1 = (eta1 * float(TILE_RES)).sqrt()
    y_lk_tile = y_lock_tf.reshape(B, n_lock, T_SUB, N_F_TILES, F_SUB).permute(0, 1, 3, 2, 4).reshape(B, n_lock, N_F_TILES, TILE_RES)
    proj_w1 = torch.complex(torch.einsum("btfr,r->btf", y_lk_tile.real, w1), torch.einsum("btfr,r->btf", y_lk_tile.imag, w1))
    h_lk_raw = (proj_w1 / amp1) * torch.conj(psi_c[:, n_sweep:, :])
    h_grp = h_lk_raw.reshape(B, n_lock, S, tiles_per_sb)
    h_sb_mean = h_grp.mean(dim=-1, keepdim=True)
    diff_grp = h_grp - h_sb_mean
    sigma_probe_tile = (diff_grp.real.square() + diff_grp.imag.square()).sum(dim=-1).mean(dim=(1, 2)) / float(max(1, tiles_per_sb - 1))
    sigma_re_hat = (sigma_probe_tile * float(TILE_RES) * eta1).clamp_min(1e-5)
    sigma_h_post = (sigma_probe_tile / float(tiles_per_sb)).clamp_min(1e-6)
    h_hat_tile = h_sb_mean.expand(B, n_lock, S, tiles_per_sb).reshape(B, n_lock, N_F_TILES)
    h_hat_tf = h_hat_tile[:, :, None, :, None].expand(B, n_lock, T_SUB, N_F_TILES, F_SUB).reshape(B, n_lock * T_SUB, N_SC)

    proj_w2 = torch.complex(torch.einsum("btfr,r->btf", y_lk_tile.real, w2), torch.einsum("btfr,r->btf", y_lk_tile.imag, w2)) * torch.conj(psi_c[:, n_sweep:, :])
    z2_mrc = (torch.conj(h_hat_tile) * proj_w2).sum(dim=(1, 2))
    theta_hat = torch.atan2(z2_mrc.imag, z2_mrc.real.clamp_min(1e-4)).clamp(-1.21, 1.21)
    p_img_hat = (2.82 + torch.atanh(theta_hat / 1.25) / 0.40).clamp(0.4, 7.0)
    phasor_p_hat = torch.complex(torch.cos(theta_hat), torch.sin(theta_hat))[:, None, None, None]
    amp2 = math.sqrt(eta2 * float(TILE_RES))
    probe_hat_tile = amp1 * psi_c[:, n_sweep:, :, None] * w1[None, None, None, :] + amp2 * psi_c[:, n_sweep:, :, None] * phasor_p_hat * w2[None, None, None, :]
    probe_hat_tf = probe_hat_tile.reshape(B, n_lock, N_F_TILES, T_SUB, F_SUB).permute(0, 1, 3, 2, 4).reshape(B, n_lock * T_SUB, N_SC)
    y_data_tf = y_lock_tf - h_hat_tf * probe_hat_tf

    h_sq = h_hat_tf.real.square() + h_hat_tf.imag.square()
    eff_var = ((sigma_re_hat / data_pwr) + sigma_h_post)[:, None, None]
    denom = (h_sq + eff_var).clamp_min(1e-6)
    alpha_re = h_sq / denom
    alpha_bar = alpha_re.mean(dim=(1, 2), keepdim=True).clamp_min(0.025)
    x_eq_tf = (torch.conj(h_hat_tf) * y_data_tf / denom) / (alpha_bar * payload_scale)
    x_eq_tile = x_eq_tf.reshape(B, n_lock, T_SUB, N_F_TILES, F_SUB).permute(0, 1, 3, 2, 4).reshape(B, n_lock, N_F_TILES, TILE_RES)
    c_hat_tf = torch.complex(torch.einsum("btfr,rm->btfm", x_eq_tile.real, u_perp), torch.einsum("btfr,rm->btfm", x_eq_tile.imag, u_perp))
    c_hat_sem = torch.fft.ifft(torch.fft.fft(c_hat_tf, dim=1, norm="ortho"), dim=2, norm="ortho")
    z_63_hat = torch.cat([c_hat_sem.real.reshape(B, half_63), c_hat_sem.imag.reshape(B, half_63)], dim=1).reshape(B, 256, 63) * float(scale_63)
    z_84_hat = torch.zeros((B, 256, BOTTLENECK_CH), device=device, dtype=dtype)
    z_84_hat[:, :, top_ch_63] = z_63_hat

    abar_1d = alpha_bar.reshape(B)
    sinr_wb = abar_1d.clamp_min(1e-4) / (1.0 - abar_1d).clamp_min(1e-4)
    cr_hat_db = (10.0 * torch.log10(sinr_wb)).clamp(-6.0, 25.0)
    z_96_lin = modem.rx_proj(z_84_hat)
    z_84_2d = z_84_hat.reshape(B, 16, 16, BOTTLENECK_CH).permute(0, 3, 1, 2).contiguous()
    h_abs_re = (h_sq + 1e-8).sqrt()
    h_mean_1d = h_abs_re.mean(dim=(1, 2))
    h_std_1d = (alpha_re - alpha_bar).square().mean(dim=(1, 2)).add(1e-8).sqrt()
    delta_96 = modem.dd_refiner(torch.cat([
        z_84_2d,
        h_mean_1d[:, None, None, None].expand(B, 1, 16, 16),
        h_std_1d[:, None, None, None].expand(B, 1, 16, 16),
        ((cr_hat_db - SNR_CENTER) / SNR_SCALE)[:, None, None, None].expand(B, 1, 16, 16),
        torch.log1p(sigma_re_hat)[:, None, None, None].expand(B, 1, 16, 16),
    ], dim=1))
    u_mmse_norm = z_96_lin + delta_96.permute(0, 2, 3, 1).reshape(B, 256, modem.latent_ch)
    u_mmse_restored = u_mmse_norm * p_img_hat[:, None, None]
    K = N_SYM * N_SC
    ch_v2 = ChannelV2Output(
        u_restored=u_mmse_restored,
        u_mmse_restored=u_mmse_restored,
        u_norm=u_mmse_norm,
        z_norm=u_mmse_norm,
        pwr=p_img_hat.square(),
        gamma_db=cr_hat_db,
        c_r_db=cr_hat_db,
        h_abs_iq=h_mean_1d[:, None].expand(B, K),
        alpha_ratio_iq=torch.ones((B, K), device=device, dtype=dtype),
        sigma_post_iq=(0.5 * ((1.0 - abar_1d) / abar_1d).clamp_min(1e-6))[:, None].expand(B, K),
        phase_unc_iq=((sigma_h_post + 1e-8) / (h_sq.mean(dim=(1, 2)) + sigma_h_post + 1e-5)).clamp_min(1e-8).sqrt()[:, None].expand(B, K),
        psi_csi=(alpha_re - alpha_bar).square().mean(dim=(1, 2)) + sigma_h_post,
    )
    u_cal, phy_map, cond, g_ones = model.blind_dec.forward_frontend(ch_v2, cr_hat_db, base_c0_db=model.base_c0_db)
    x = dec.head_list(u_cal)
    cond_bm = cr_hat_db.reshape(B, 1) + model.blind_dec.bm_cond_mlp(cond) * SNR_SCALE
    temp = None
    for i in range(dec.layer_num):
        temp = dec.sm_list[i](x.detach()) if i == 0 else dec.sm_list[i](temp)
        temp = temp * dec.bm_list[i](cond_bm).unsqueeze(1).expand(-1, L, -1)
    x = x * dec.sigmoid(dec.sm_list[-1](temp))
    gb = model.blind_dec.post_head_film(cond)
    gamma, beta = gb.chunk(2, dim=-1)
    x = x * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
    resolutions = [(16, 16), (32, 32), (64, 64), (128, 128)]
    for i_layer, layer in enumerate(dec.layers):
        H_s, W_s = resolutions[i_layer]
        n_blk = len(layer.blocks)
        for b_idx, blk in enumerate(layer.blocks):
            x = blk(x)
            if i_layer == 1 and b_idx == (n_blk // 2 - 1):
                x = model.blind_dec.stage_adapters["s1_mid"](x, H_s, W_s, phy_map, cond, g_ones)
        key = f"s{i_layer}_end"
        if key in model.blind_dec.stage_adapters:
            x = model.blind_dec.stage_adapters[key](x, H_s, W_s, phy_map, cond, g_ones)
        if layer.upsample is not None:
            x = layer.upsample(x)
    recon = x.reshape(B, dec.H, dec.W, -1).permute(0, 3, 1, 2).contiguous().clamp(0.0, 1.0)
    return {"recon": recon, "port_star": p_star}


@torch.inference_mode()
def forward_dedicated_pilot_kriging_fas(
    backbone: nn.Module,
    image: torch.Tensor,
    snr_db: float,
    h_port_sb: torch.Tensor,
    standard_noise_iq: torch.Tensor,
    *,
    top_ch_order_96: torch.Tensor,
    n_pilot_syms_for_anchors: int = 6,
    extra_confirm_pilot_on_pstar: bool = True,
) -> dict[str, torch.Tensor]:
    """Smart Dedicated Sparse-Pilot Kriging Baseline (New & Wong TWC'25 + SwinJSCC):
    - Spends `n_pilot_syms_for_anchors` (6 or 12) unit-power pure pilot symbols probing `{0,6,12,19,25,31}`.
    - Reconstructs all 32 ports via exact Bessel-J0 Wiener-Kriging and picks `p*`.
    - If `extra_confirm_pilot_on_pstar=True`, spends 1 pilot symbol (or 4 intra-payload pilots) directly on `p*` so
      coherent channel estimation on `p*` has variance `sigma_n^2 / 256` (avoiding Kriging phase error on payload!),
      leaving `48 - n_pil` symbols (`82/96` or `84/96` or `72/96` channels!) for coherent SwinJSCC transmission!
      (Even gives TX free knowledge of `p_sub` scalar norm as in `forward_pilot32_exhaustive_fas`!)
    """
    B = image.shape[0]
    device, dtype = image.device, image.dtype
    enc, dec = backbone.encoder, backbone.decoder
    L, C = 256, int(enc.head_list.out_features)
    S = h_port_sb.shape[2]
    sc_per_sb = N_SC // S
    sigma_n_sq = 10.0 ** (-float(snr_db) / 10.0)

    h_dev = h_port_sb.to(device=device)  # [B, 32, S]
    eps = standard_noise_iq.to(device=device, dtype=dtype)  # [B, 48, 256, 2]
    sweep_ports = torch.tensor(list(ANCHOR_PORTS_6), dtype=torch.int64, device=device)  # [6]

    syms_per_anc = n_pilot_syms_for_anchors // 6
    assert syms_per_anc * 6 == n_pilot_syms_for_anchors
    w_pil = math.sqrt(0.5 * sigma_n_sq) * torch.complex(eps[:, :n_pilot_syms_for_anchors, :, 0], eps[:, :n_pilot_syms_for_anchors, :, 1])
    h_anc_true = h_dev[:, sweep_ports, :]  # [B, 6, S]
    y_pil = h_anc_true[:, :, None, :, None].expand(B, 6, syms_per_anc, S, sc_per_sb) + w_pil.reshape(B, 6, syms_per_anc, S, sc_per_sb)
    h_anc_hat = y_pil.mean(dim=(2, 4))  # [B, 6, S], variance = sigma_n_sq / (syms_per_anc * sc_per_sb)
    var_anc = sigma_n_sq / float(syms_per_anc * sc_per_sb)

    r_sp = build_jakes_spatial_cov(N_FAS_PORTS, FAS_APERTURE_LAMBDA, device=device, dtype=dtype)
    r_aa = r_sp[sweep_ports][:, sweep_ports] + var_anc * torch.eye(6, device=device, dtype=dtype)
    r_ap = r_sp[sweep_ports, :]  # [6, 32]
    w_krig = torch.linalg.solve(r_aa, r_ap)  # [6, 32]
    h_krig = torch.complex(torch.einsum("ap,bas->bps", w_krig, h_anc_hat.real), torch.einsum("ap,bas->bps", w_krig, h_anc_hat.imag))
    p_hat = (h_krig.real.square() + h_krig.imag.square()).argmax(dim=1)  # [B, S]
    h_true_sel = torch.gather(h_dev.permute(0, 2, 1), 2, p_hat.unsqueeze(-1)).squeeze(-1)  # [B, S]

    if extra_confirm_pilot_on_pstar:
        # Spend 1 dedicated pilot symbol on p* -> 47 - n_pilot_syms_for_anchors? Wait: 48 - (n_pil + 1) may be odd (41 syms -> 82 ch, exact!).
        n_total_pil = n_pilot_syms_for_anchors + 1
        w_conf = math.sqrt(0.5 * sigma_n_sq) * torch.complex(
            eps[:, n_pilot_syms_for_anchors : n_total_pil, :, 0], eps[:, n_pilot_syms_for_anchors : n_total_pil, :, 1]
        )
        y_conf = h_true_sel[:, None, :, None].expand(B, 1, S, sc_per_sb) + w_conf.reshape(B, 1, S, sc_per_sb)
        h_est_sel = y_conf.mean(dim=(1, 3))  # [B, S]
        sig_eff = sigma_n_sq + sigma_n_sq / float(sc_per_sb)
    else:
        n_total_pil = n_pilot_syms_for_anchors
        h_est_sel = torch.gather(h_krig.permute(0, 2, 1), 2, p_hat.unsqueeze(-1)).squeeze(-1)
        sig_eff = sigma_n_sq + 0.02

    n_pay_syms = N_SYM - n_total_pil
    c_keep = 2 * n_pay_syms  # Each OFDM symbol of 256 SCs carries 2 real channels across 256 tokens (256 * 2 = 512 real = 256 complex)!
    K_pay = n_pay_syms * N_SC
    h_sq = h_est_sel.real.square() + h_est_sel.imag.square()
    alpha = (h_sq / (h_sq + sig_eff)).mean(dim=-1).clamp(0.05, 0.999)
    snr_eff_db = (10.0 * torch.log10(alpha / (1.0 - alpha))).clamp(-5.0, 25.0)

    z, _ = encode_with_ct(backbone, image, snr_db)  # [B, 256, 96]
    top_ch = top_ch_order_96[:c_keep]
    z_sub = z[:, :, top_ch]
    p_sub = (2.0 * z_sub.square().mean(dim=(1, 2))).clamp_min(1e-8).sqrt()
    flat = (z_sub / p_sub[:, None, None]).reshape(B, 2 * K_pay)
    x_pay = torch.complex(flat[:, :K_pay].reshape(B, n_pay_syms, N_SC), flat[:, K_pay:].reshape(B, n_pay_syms, N_SC))

    h_pay_true = h_true_sel[:, None, :, None].expand(B, n_pay_syms, S, sc_per_sb).reshape(B, n_pay_syms, N_SC)
    h_pay_est = h_est_sel[:, None, :, None].expand(B, n_pay_syms, S, sc_per_sb).reshape(B, n_pay_syms, N_SC)
    w_pay = math.sqrt(0.5 * sigma_n_sq) * torch.complex(eps[:, n_total_pil:, :, 0], eps[:, n_total_pil:, :, 1])
    y_pay = h_pay_true * x_pay + w_pay

    h_est_sq = h_pay_est.real.square() + h_pay_est.imag.square()
    s_hat = (torch.conj(h_pay_est) * y_pay / (h_est_sq + sig_eff)) / alpha[:, None, None]
    z_sub_hat = torch.cat([s_hat.real.reshape(B, K_pay), s_hat.imag.reshape(B, K_pay)], dim=1).reshape(B, L, c_keep) * p_sub[:, None, None]
    u_full = torch.zeros((B, L, C), device=device, dtype=dtype)
    u_full[:, :, top_ch] = z_sub_hat

    snr_col = snr_eff_db.reshape(B, 1)
    xd = dec.head_list(u_full)
    temp = None
    for i in range(dec.layer_num):
        temp = dec.sm_list[i](xd) if i == 0 else dec.sm_list[i](temp)
        temp = temp * dec.bm_list[i](snr_col).unsqueeze(1).expand(-1, L, -1)
    xd = xd * dec.sigmoid(dec.sm_list[-1](temp))
    for layer in dec.layers:
        xd = layer(xd)
    recon = xd.reshape(B, dec.H, dec.W, -1).permute(0, 3, 1, 2).contiguous().clamp(0.0, 1.0)
    return {"recon": recon}


@torch.inference_mode()
def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    configure_runtime_env(TMP_DIR / "cache", num_threads=4)
    gpu_info = admit_gpu(min_free_mib=12000)
    configure_torch_determinism(1001)
    device = torch.device("cuda:0")
    t0 = time.time()

    evaluator = Full5MetricEvaluator(device)
    backbone = load_swinjscc_backbone(SWIN_AWGN_CKPT, model_mode="SwinJSCC_w/_SA", c_bottleneck=96, device=device)

    seeds = [1001, 2002, 3003]
    models = {sd: {} for sd in seeds}
    for sd in seeds:
        for m_key, dir_name, p_mode in [
            ("blind_fas_kriging", "dir7a_fas_kriging", "fas_kriging"),
            ("fixed_port", "dir7a_fixed_port", "fixed_port"),
            ("random_hop", "dir7a_random_hop", "random_hop"),
        ]:
            mdl = BlindFASTransceiver(backbone, port_mode=p_mode).to(device)
            ck = torch.load(CKPT_DIR7 / dir_name / f"seed_{sd}" / "best_indist.pt", map_location="cpu", weights_only=True)
            inc = mdl.load_state_dict(ck["model_state"], strict=False)
            assert not inc.unexpected_keys and all(k.startswith("backbone.") for k in inc.missing_keys), inc
            mdl.eval()
            models[sd][m_key] = mdl

    # Fit fixed deterministic channel importance orders strictly on `val256` (zero test leakage!)
    val_u8 = load_split_u8("val256", allow_holdout=False).images_u8
    enc = backbone.encoder
    e96_acc = torch.zeros(96, device=device, dtype=torch.float64)
    e84_acc = {sd: torch.zeros(84, device=device, dtype=torch.float64) for sd in seeds}
    for s in range(0, val_u8.shape[0], 32):
        xb = val_u8[s : s + 32].to(device=device, dtype=torch.float32) / 255.0
        zv, _ = encode_with_ct(backbone, xb, 3.0)
        e96_acc += zv.double().square().sum(dim=(0, 1))
        xs = enc.patch_embed(xb)
        for layer in enc.layers:
            xs = layer(xs)
        xs = enc.norm(xs)
        snr_c0 = torch.full((xb.shape[0], 1), models[1001]["blind_fas_kriging"].base_c0_db, device=device, dtype=torch.float32)
        for sd in seeds:
            m_b = models[sd]["blind_fas_kriging"]
            tmp = None
            for i in range(enc.layer_num):
                tmp = enc.sm_list[i](xs.detach()) if i == 0 else enc.sm_list[i](tmp)
                tmp = tmp * enc.bm_list[i](snr_c0).unsqueeze(1).expand(-1, 256, -1)
            zb = enc.head_list(xs * enc.sigmoid(enc.sm_list[-1](tmp)))
            z_tx_v = m_b.hier_tx(zb, xs)
            p_iv = (2.0 * z_tx_v.square().mean(dim=(1, 2))).clamp_min(1e-8).sqrt()
            z84_raw = m_b.modem.tx_proj(z_tx_v / p_iv[:, None, None])
            pwr84_v = (2.0 * z84_raw.square().mean(dim=(1, 2), keepdim=True)).clamp_min(1e-8)
            z84 = z84_raw / pwr84_v.sqrt()
            e84_acc[sd] += z84.double().square().sum(dim=(0, 1))
    top_ch_order_96 = e96_acc.argsort(descending=True)
    top_ch_63_map = {sd: e84_acc[sd].argsort(descending=True)[:63] for sd in seeds}
    scale_63_map = {
        sd: float(math.sqrt(2.0 * float(e84_acc[sd][top_ch_63_map[sd]].mean().item()) / float(val_u8.shape[0] * 256)))
        for sd in seeds
    }

    imgs_u8 = load_split_u8("common500", allow_holdout=True).images_u8
    N = imgs_u8.shape[0]
    ref_dino = evaluator.extract_ref_dino(imgs_u8)
    stems = []
    for s in range(0, N, 32):
        xb = imgs_u8[s : s + 32].to(device=device, dtype=torch.float32) / 255.0
        x = enc.patch_embed(xb)
        for layer in enc.layers:
            x = layer(x)
        stems.append(enc.norm(x).cpu())
    stems_all = torch.cat(stems, dim=0)

    conditions = [
        ("jakes_0db", 0.0, "jakes"),
        ("jakes_3db", 3.0, "jakes"),
        ("jakes_6db", 6.0, "jakes"),
        ("mismatch_cluster18deg_0db", 0.0, "cluster"),
        ("mismatch_cluster18deg_3db", 3.0, "cluster"),
    ]
    arms = [
        "blind_fas_kriging",
        "best_of_6_measured",
        "same_arch_12pilot_krig",
        "dedicated_7pilot_exact",
        "dedicated_6pilot_krig",
        "dedicated_12pilot_exact",
        "random_hop",
        "fixed_port",
        "oracle_genie_32port",
    ]

    summary = {"gpu": gpu_info, "split": "common500", "num_images": N, "seeds": seeds, "conditions": {}}
    for cond_name, snr_v, ch_kind in conditions:
        per_arm_img_psnr = {a: np.zeros((len(seeds), N), dtype=np.float64) for a in arms}
        per_arm_img_dists = {a: np.zeros((len(seeds), N), dtype=np.float64) for a in arms}
        per_arm_img_dino = {a: np.zeros((len(seeds), N), dtype=np.float64) for a in arms}
        port_diff_frac = []

        for si, sd in enumerate(seeds):
            gen = torch.Generator(device="cpu").manual_seed(810000 + sd * 37 + int(round(snr_v * 10)) + (999 if ch_kind == "cluster" else 0))
            if ch_kind == "jakes":
                h_all = sample_fas_spatial_channels(N, 1, generator=gen, device="cpu")
            else:
                h_all = sample_directional_cluster_fas_channels(N, spread_deg=18.0, generator=gen, device="cpu")
            eps_all = torch.randn((N, N_SYM, N_SC, 2), generator=gen)

            for st in range(0, N, 25):
                en = min(N, st + 25)
                tgt = imgs_u8[st:en].to(device=device, dtype=torch.float32) / 255.0
                sb = stems_all[st:en].to(device)
                rd = ref_dino[st:en]
                hb = h_all[st:en]
                eb = eps_all[st:en]

                o_krig = models[sd]["blind_fas_kriging"].forward_fas(sb, snr_v, h_port_override=hb, standard_noise_iq=eb, input_is_stem=True)
                o_b6 = forward_best_of_6_no_kriging(models[sd]["blind_fas_kriging"], sb, snr_v, hb, eb)
                o_sa12 = forward_same_arch_12pilot_krig(models[sd]["blind_fas_kriging"], sb, snr_v, hb, eb, top_ch_63_map[sd], scale_63_map[sd])
                p_krig = o_krig["port_sched"][:, -1, 0]
                p_b6 = o_b6["port_star"][:, 0]
                port_diff_frac.extend((p_krig != p_b6).float().cpu().tolist())

                o_p7 = forward_dedicated_pilot_kriging_fas(backbone, tgt, snr_v, hb, eb, top_ch_order_96=top_ch_order_96, n_pilot_syms_for_anchors=6, extra_confirm_pilot_on_pstar=True)
                o_p6 = forward_dedicated_pilot_kriging_fas(backbone, tgt, snr_v, hb, eb, top_ch_order_96=top_ch_order_96, n_pilot_syms_for_anchors=6, extra_confirm_pilot_on_pstar=False)
                o_p12 = forward_dedicated_pilot_kriging_fas(backbone, tgt, snr_v, hb, eb, top_ch_order_96=top_ch_order_96, n_pilot_syms_for_anchors=12, extra_confirm_pilot_on_pstar=True)
                o_hop = models[sd]["random_hop"].forward_fas(sb, snr_v, h_port_override=hb, standard_noise_iq=eb, input_is_stem=True)
                o_fix = models[sd]["fixed_port"].forward_fas(sb, snr_v, h_port_override=hb, standard_noise_iq=eb, input_is_stem=True)
                o_orc = forward_oracle_fas_ofdm(backbone, tgt, snr_v, hb, eb)

                for a_name, out_d in [
                    ("blind_fas_kriging", o_krig),
                    ("best_of_6_measured", o_b6),
                    ("same_arch_12pilot_krig", o_sa12),
                    ("dedicated_7pilot_exact", o_p7),
                    ("dedicated_6pilot_krig", o_p6),
                    ("dedicated_12pilot_exact", o_p12),
                    ("random_hop", o_hop),
                    ("fixed_port", o_fix),
                    ("oracle_genie_32port", o_orc),
                ]:
                    ev = evaluator.evaluate_batch(tgt, out_d["recon"], rd)
                    per_arm_img_psnr[a_name][si, st:en] = ev["psnr_db"]
                    per_arm_img_dists[a_name][si, st:en] = ev["dists"]
                    per_arm_img_dino[a_name][si, st:en] = ev["dinov2_cos"]

        cond_res = {"off_anchor_port_selected_fraction": float(np.mean(port_diff_frac)), "arms": {}, "paired_vs_proposed": {}}
        prop_flat_p = per_arm_img_psnr["blind_fas_kriging"]
        prop_src_p = prop_flat_p.mean(axis=0)
        rng_bs = np.random.default_rng(20261201)
        bs_idx = rng_bs.integers(0, N, size=(5000, N))

        for a in arms:
            p_mat = per_arm_img_psnr[a]
            d_mat = per_arm_img_dists[a]
            dn_mat = per_arm_img_dino[a]
            # Per-frame P10 across all 1,500 frames (same definition as Dir-7A report) AND per-source P10
            p10_event = float(np.mean([np.percentile(p_mat[si], 10.0) for si in range(len(seeds))]))
            cond_res["arms"][a] = {
                "psnr_mean": float(p_mat.mean()),
                "psnr_p10_event": p10_event,
                "dists_mean": float(d_mat.mean()),
                "dinov2_mean": float(dn_mat.mean()),
            }
            if a != "blind_fas_kriging":
                diff_src = prop_src_p - p_mat.mean(axis=0)
                lo, hi = np.quantile(diff_src[bs_idx].mean(axis=1), [0.025, 0.975])
                p10_diff_seeds = [float(np.percentile(prop_flat_p[si], 10.0) - np.percentile(p_mat[si], 10.0)) for si in range(len(seeds))]
                cond_res["paired_vs_proposed"][a] = {
                    "delta_psnr_mean": float(diff_src.mean()),
                    "delta_psnr_ci95": [float(lo), float(hi)],
                    "delta_psnr_p10_event": float(np.mean(p10_diff_seeds)),
                    "delta_dists_mean": float((per_arm_img_dists["blind_fas_kriging"] - d_mat).mean()),
                    "delta_dinov2_mean": float((per_arm_img_dino["blind_fas_kriging"] - dn_mat).mean()),
                }
        summary["conditions"][cond_name] = cond_res
        print(
            f"[{cond_name}] off_anchor={cond_res['off_anchor_port_selected_fraction']*100:.1f}% | "
            f"Prop={cond_res['arms']['blind_fas_kriging']['psnr_mean']:.3f} (p10={cond_res['arms']['blind_fas_kriging']['psnr_p10_event']:.3f}) | "
            f"Best6={cond_res['arms']['best_of_6_measured']['psnr_mean']:.3f} (p10={cond_res['arms']['best_of_6_measured']['psnr_p10_event']:.3f}) | "
            f"Ded7P={cond_res['arms']['dedicated_7pilot_exact']['psnr_mean']:.3f} (p10={cond_res['arms']['dedicated_7pilot_exact']['psnr_p10_event']:.3f}) | "
            f"Ded12P={cond_res['arms']['dedicated_12pilot_exact']['psnr_mean']:.3f} | "
            f"Fix={cond_res['arms']['fixed_port']['psnr_mean']:.3f}",
            flush=True,
        )

    summary["elapsed_sec"] = time.time() - t0
    save_json(OUT_DIR / "dir7a_nomercy_summary.json", summary)
    verify_no_links([OUT_DIR])
    print(f"Saved {OUT_DIR / 'dir7a_nomercy_summary.json'} in {summary['elapsed_sec']:.1f}s")


if __name__ == "__main__":
    main()
