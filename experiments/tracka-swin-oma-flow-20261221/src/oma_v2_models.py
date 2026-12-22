"""Phase-3 Hardened & Audit-Clean Unified Architecture for Track A (Swin-OMA-Flow):
  1. Multi-CBR (`rate_k in {32, 64, 96}` <=> `CBR in {1/48, 1/24, 1/16}`) & Variable Probe Budget
     (`n_probes_per_sb in {1, 2, 4, 8}` <=> `{16, 32, 64, 128}` probes per 4,096-symbol frame) with
     bijective cyclic 16-subband frequency diversity, tail-pair puncturing, and 10-bit log2-quantized
     frame AGC amplitude (0.0383 dB quantization step over [-4.0, 2.5] log2 range).
  2. Meta-Training on Generic Mathematical Impairments vs Held-Out Physical Impairment Laws:
     - Meta-training uses 3-tap complex FIR, hyperbolic-tangent envelope saturation + softplus phase slope,
       real I/Q gain-shear + affine phase ramp, and Gaussian / Student-t / Bernoulli spike mixtures.
     - Evaluation tests held-out 3GPP Rapp SSPA + quartic rational AM/PM, Middleton Class-A Poisson-Gaussian
       noise, widely-linear RF I/Q imbalance + per-subband Gaussian phase noise, and 4-tap multipath with stale CQI.
  3. Gated LMMSE-Anchor MultiRingOperatorFrontendV2 with Detached Error-Magnitude Readouts:
     - Preserves unclipped linear `subband_robust_lmmse_var` as the exact zero-residual anchor at initialization
       (`Delta s = 0` at step 0), while operator-gated nonlinear / widely-linear / outlier residuals compensate
       PA saturation, I/Q mirror interference, and impulsive spikes.
     - Supports both constant-envelope CAZAC Zadoff-Chu pilots and Hua et al. (IEEE TWC 2026) normalized complex
       Gaussian pilots (`hua_icl_gauss`), plus fixed 1-ring ZC vs learnable 4-ring concentric probes.
     - Uncertainty readouts (`sigma_sym`, `sigma_ch`) use stop-gradient (`.detach()`) inputs so supervised error-magnitude
       prediction never perturbs pure end-to-end Image-MSE optimization during Stage 1A.
  4. Stage-1B Same-Objective Perceptual & Flow Controls (`alpha in [0, 1]`):
     - Supports `Hua_ICL_Perceptual_Flow` (same 6.87M 2-step Flow + Rank-24 Decoder LoRA head on `hua_icl_gauss`),
       `Ours_OMA_DirectRefiner` (0-param-diff single-pass direct latent residual refiner without ODE velocity matching),
       and `Ours_Full_Swin_OMA_Flow` (operator-conditioned 2-step velocity-matched Swin-latent Flow with step-size
       randomization across `{1, 2, 4}` for monotonic NFE stability and exact `alpha = 0` deterministic bypass).
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import numpy as np
import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F

import formal_common as fc

N_SUBBANDS = 16
N_SYMS_PER_SB = 256  # 16 * 256 = 4,096 complex symbols per wireless frame


# ==============================================================================
# 1. 10-Bit Frame AGC & Meta-Training vs Held-Out Physical Impairment Laws
# ==============================================================================

def quantize_frame_amp_10bit(amp: Tensor, training: bool = False) -> Tensor:
    """Quantizes per-frame positive scalar `amp` in log2 domain to 10 bits over [-4.0, 2.5]
    (1,024 levels => 20*log10(2)*6.5/1023 = 0.0383 dB step, <0.02 dB max rounding error)."""
    log2_a = torch.log2(amp.clamp(2.0 ** -4.0, 2.0 ** 2.5))
    u = (log2_a - (-4.0)) / 6.5
    q = torch.round(u * 1023.0) / 1023.0
    u_use = u + (q - u).detach() if training else q
    return torch.pow(2.0, -4.0 + 6.5 * u_use)


def amp_to_10bit_index(amp: Tensor) -> Tensor:
    log2_a = torch.log2(amp.reshape(-1).clamp(2.0 ** -4.0, 2.0 ** 2.5))
    u = ((log2_a + 4.0) / 6.5).clamp(0.0, 1.0)
    return torch.round(u * 1023.0).to(dtype=torch.long).clamp(0, 1023)


def index_10bit_to_amp(q_idx: Tensor) -> Tensor:
    u = q_idx.to(dtype=torch.float32).clamp(0.0, 1023.0) / 1023.0
    return torch.pow(2.0, -4.0 + 6.5 * u).view(-1, 1, 1)


_RM32_10_12_CACHE: dict[tuple[str, int], tuple[Tensor, int]] = {}


def get_rm32_10_12_qpsk_codebook(device: torch.device) -> tuple[Tensor, int]:
    """Builds a minimum-distance-optimal [32, 10, 12] binary linear subcode of the extended primitive
    BCH [32, 11, 12] code (generator polynomial g(x) = 0x1626d5 over GF(2) plus overall even parity,
    verified d_min = 12 = d_max(32, 10)) mapped onto 16 unit-energy QPSK symbols (1 symbol per subband)."""
    key = (str(device), int(device.index or 0) if device.type == "cuda" else -1)
    if key in _RM32_10_12_CACHE:
        return _RM32_10_12_CACHE[key]
    g_poly = [1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1]  # BCH(31, 11, 11), deg 20
    rows = []
    for shift in range(10):
        r = [0] * 32
        for j, c in enumerate(g_poly):
            r[shift + j] = c
        r[31] = sum(r[:31]) & 1
        rows.append(r)
    gen_rows = torch.tensor(rows, dtype=torch.long)  # [10, 32] over GF(2)
    msgs = ((torch.arange(1024, dtype=torch.long)[:, None] >> torch.arange(10, dtype=torch.long)[None, :]) & 1)
    cwords = (msgs @ gen_rows) & 1  # [1024, 32]
    d_min = int(cwords[1:].sum(dim=-1).min().item())
    assert d_min == 12, f"Expected [32, 10, 12] code d_min=12, got {d_min}"
    bpsk = (1.0 - 2.0 * cwords.float()) / math.sqrt(2.0)
    qpsk_cb = torch.complex(bpsk[:, 0::2], bpsk[:, 1::2]).to(device)  # [1024, 16], |c| == 1.0
    _RM32_10_12_CACHE[key] = (qpsk_cb, d_min)
    return qpsk_cb, d_min


def encode_inband_agc_qpsk(q_idx: Tensor, mode: str, device: torch.device) -> Tensor:
    """Encodes `q_idx` [Nf] in {0..1023} into 16 unit-power QPSK header symbols [Nf, 16, 1]."""
    nf = q_idx.numel()
    if mode == "inband_rm32_16sym":
        cb, _ = get_rm32_10_12_qpsk_codebook(device)
        return cb.index_select(0, q_idx.reshape(-1)).unsqueeze(-1)
    if mode == "inband_uncoded_5sym":
        bits = ((q_idx.reshape(nf, 1) >> torch.arange(10, device=device, dtype=torch.long)[None, :]) & 1).float()
        bpsk5 = (1.0 - 2.0 * bits) / math.sqrt(2.0)
        q5 = torch.complex(bpsk5[:, 0::2], bpsk5[:, 1::2])  # [Nf, 5]
        # Place the 5 uncoded QPSK symbols on evenly spaced subbands [0, 3, 6, 9, 12], repeating deterministic QPSK padding elsewhere
        pad_p = make_zadoff_chu_pilots_var(device, 1).squeeze(-1).unsqueeze(0).expand(nf, -1).clone()
        pad_p[:, [0, 3, 6, 9, 12]] = q5
        return pad_p.unsqueeze(-1)
    raise ValueError(f"Unknown in-band AGC mode: {mode}")


def decode_inband_agc_qpsk(s_hdr: Tensor, sigma_hdr: Tensor, mode: str) -> Tensor:
    """Decodes equalized header symbols `s_hdr` [Nf, 16] back to 10-bit integer index `q_hat` [Nf]."""
    dev = s_hdr.device
    if mode == "inband_rm32_16sym":
        cb, _ = get_rm32_10_12_qpsk_codebook(dev)  # [1024, 16]
        s_clip = _soft_clip_complex(s_hdr, 2.2)
        w = 1.0 / sigma_hdr.float().square().clamp(0.01, 2.25)  # [Nf, 16]
        ws = s_clip * w
        corr = ws.real @ cb.real.T + ws.imag @ cb.imag.T  # [Nf, 1024]
        return corr.argmax(dim=-1)
    if mode == "inband_uncoded_5sym":
        q5 = s_hdr[:, [0, 3, 6, 9, 12]]  # [Nf, 5]
        b_even = (q5.real < 0.0).long()
        b_odd = (q5.imag < 0.0).long()
        bits = torch.stack([b_even, b_odd], dim=-1).reshape(s_hdr.shape[0], 10)
        weights = (1 << torch.arange(10, device=dev, dtype=torch.long))[None, :]
        return (bits * weights).sum(dim=-1).clamp(0, 1023)
    raise ValueError(f"Unknown in-band AGC mode: {mode}")


def apply_meta_training_random_operator_v2(
    x_sb: Tensor,
    snr_db: Tensor,
) -> tuple[Tensor, Tensor]:
    """Generic mathematical operator prior for Stage-1A/1B meta-training (excluding held-out
    Rapp rational saturation law and Middleton Class-A Poisson-Gaussian sampling law):
      1) Random 3-tap complex FIR filter.
      2) Hyperbolic-tangent envelope saturation `tanh(c*r)/(c*r)` + softplus hinge phase shift.
      3) 2x2 real I/Q gain-shear distortion + subband phase offset/ramp.
      4) Noise mixture: 50% Gaussian, 25% Student-t, 25% Bernoulli outlier spikes.
    """
    nf = x_sb.shape[0]
    dev = x_sb.device
    out = x_sb.clone()

    # 1) 45% prob: random 3-tap complex FIR filter
    use_fir = (torch.rand((nf, 1), device=dev) < 0.45)
    taps = torch.complex(
        torch.randn((nf, 3), device=dev) * torch.tensor([0.65, 0.26, 0.15], device=dev),
        torch.randn((nf, 3), device=dev) * torch.tensor([0.65, 0.26, 0.15], device=dev),
    )
    h_fir = torch.fft.fft(taps, n=N_SUBBANDS, dim=-1)
    h_fir = h_fir / h_fir.abs().square().mean(dim=-1, keepdim=True).clamp_min(1e-5).sqrt()
    out = out * torch.where(use_fir, h_fir, torch.ones_like(h_fir)).unsqueeze(-1)

    # 2) 45% prob: hyperbolic-tangent soft saturation + softplus threshold phase slope
    use_nl = (torch.rand((nf, 1, 1), device=dev) < 0.45)
    c_sat = torch.empty((nf, 1, 1), device=dev).uniform_(0.55, 1.60)
    r_knee = torch.empty((nf, 1, 1), device=dev).uniform_(0.55, 1.15)
    phi_slope = torch.empty((nf, 1, 1), device=dev).uniform_(-0.75, 0.75)
    mag = out.abs().clamp_min(1e-6)
    nl_gain = torch.tanh(c_sat * mag) / (c_sat * mag)
    nl_rot = torch.exp(1j * phi_slope * F.softplus(mag - r_knee, beta=4.0))
    out = torch.where(use_nl, out * nl_gain * nl_rot, out)

    # 3) 40% prob: 2x2 real/imag gain-shear distortion + affine/uncorrelated subband phase jitter
    use_wl = (torch.rand((nf, 1, 1), device=dev) < 0.40)
    g_i = torch.empty((nf, 1, 1), device=dev).uniform_(0.84, 1.16)
    g_q = torch.empty((nf, 1, 1), device=dev).uniform_(0.84, 1.16)
    sh_iq = torch.empty((nf, 1, 1), device=dev).uniform_(-0.24, 0.24)
    sh_qi = torch.empty((nf, 1, 1), device=dev).uniform_(-0.24, 0.24)
    re_s = g_i * out.real + sh_iq * out.imag
    im_s = sh_qi * out.real + g_q * out.imag
    sheared = torch.complex(re_s, im_s)
    sheared = sheared / ((g_i.square() + g_q.square() + sh_iq.square() + sh_qi.square()) * 0.5).sqrt()
    ph0 = torch.empty((nf, 1, 1), device=dev).uniform_(-0.45, 0.45)
    ph_sl = torch.empty((nf, 1, 1), device=dev).uniform_(-0.50, 0.50)
    f_grid = torch.linspace(-1.0, 1.0, N_SUBBANDS, device=dev).view(1, N_SUBBANDS, 1)
    ph_jit = torch.randn((nf, N_SUBBANDS, 1), device=dev) * 0.25 * (torch.rand((nf, 1, 1), device=dev) < 0.5).float()
    ramp_rot = torch.exp(1j * (ph0 + ph_sl * f_grid + ph_jit))
    out = torch.where(use_wl, sheared * ramp_rot, out)

    # 4) Additive noise normalized to exact empirical frame variance N0
    n0 = (10.0 ** (-snr_db.float() / 10.0)).view(nf, 1, 1)
    g_re = torch.randn(out.shape, device=dev)
    g_im = torch.randn(out.shape, device=dev)
    mode_draw = torch.rand((nf, 1, 1), device=dev)

    nu = torch.empty((nf, 1, 1), device=dev).uniform_(2.3, 6.0)
    gamma_s = torch._standard_gamma(0.5 * nu.expand_as(g_re)).clamp_min(1e-3) / (0.5 * nu)
    ht_scale = torch.sqrt((nu - 2.0) / nu / gamma_s).clamp(0.1, 11.0)

    p_sp = torch.empty((nf, 1, 1), device=dev).uniform_(0.04, 0.16)
    k_sp = torch.exp(torch.empty((nf, 1, 1), device=dev).uniform_(math.log(20.0), math.log(160.0)))
    is_spike = (torch.rand(out.shape, device=dev) < p_sp).float()
    bg_var = 1.0 / (1.0 + p_sp * (k_sp - 1.0))
    sp_scale = torch.sqrt(bg_var * (1.0 + is_spike * (k_sp - 1.0)))

    scale = torch.where(mode_draw < 0.50, torch.ones_like(ht_scale), torch.where(mode_draw < 0.75, ht_scale, sp_scale))
    raw_noise = torch.complex(g_re * scale, g_im * scale)
    emp_var = raw_noise.abs().square().mean(dim=(1, 2), keepdim=True).clamp_min(1e-6)
    noise = raw_noise * torch.sqrt(n0 / emp_var)
    return out + noise, n0.view(nf)


@torch.no_grad()
def sample_literature_channel_state(
    num_frames: int,
    condition_name: str,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> dict[str, Any]:
    """Samples quasi-static physical channel state independently of additive noise so causal CSI-RS
    pilot sounding observes the same block-fading hardware/channel state with fresh noise."""
    st: dict[str, Any] = {}
    if condition_name == "iq_phasenoise":
        sig_phi = math.radians(20.0)
        st["theta"] = torch.randn((num_frames, N_SUBBANDS, 1), device=device, generator=generator) * sig_phi
    elif condition_name == "multipath_mismatch":
        pdp = torch.tensor([0.52, 0.26, 0.14, 0.08], device=device, dtype=torch.float32)
        re = torch.randn((num_frames, 4), device=device, generator=generator) * (0.5 * pdp).sqrt()
        im = torch.randn((num_frames, 4), device=device, generator=generator) * (0.5 * pdp).sqrt()
        h_f = torch.fft.fft(torch.complex(re, im), n=N_SUBBANDS, dim=-1)
        st["H_sb"] = h_f / h_f.abs().square().mean(dim=-1, keepdim=True).clamp_min(1e-6).sqrt()
    return st


@torch.no_grad()
def apply_literature_named_channel(
    x_sb: Tensor,
    condition_name: str,
    *,
    snr_db: float = 10.0,
    ibo_db: float = 2.0,
    generator: torch.Generator | None = None,
    channel_state: dict[str, Any] | None = None,
    return_impulse_energy: bool = False,
) -> tuple[Tensor, dict[str, Any]]:
    """Held-out physical wireless / RF impairment test models with strict unit frame power check."""
    assert x_sb.shape[1:] == (N_SUBBANDS, N_SYMS_PER_SB)
    b = x_sb.shape[0]
    dev = x_sb.device
    frame_pwr = x_sb.abs().square().mean(dim=(1, 2))
    assert float((frame_pwr - 1.0).abs().max().item()) < 1e-5, f"TX unit power violated: {frame_pwr}"

    true_snr = 4.0 if condition_name == "multipath_mismatch" else float(snr_db)
    nom_snr = 13.0 if condition_name == "multipath_mismatch" else float(snr_db)
    n0 = 10.0 ** (-true_snr / 10.0)
    std_g = math.sqrt(n0 * 0.5)

    if channel_state is None:
        channel_state = sample_literature_channel_state(b, condition_name, dev, generator=generator)

    def _cgauss(shape: tuple[int, ...]) -> Tensor:
        re = torch.randn(shape, device=dev, generator=generator) * std_g
        im = torch.randn(shape, device=dev, generator=generator) * std_g
        return torch.complex(re, im)

    if condition_name == "awgn":
        w = _cgauss(x_sb.shape)
        meta: dict[str, Any] = {"true_snr_db": true_snr, "nominal_snr_db": nom_snr, "n0": n0}
        if return_impulse_energy:
            meta["noise_energy"] = w.abs().square()
        return x_sb + w, meta

    if condition_name == "rapp_sspa":
        p = 2.0
        a_sat = math.sqrt(10.0 ** (float(ibo_db) / 10.0))
        r = x_sb.abs().clamp_min(1e-7)
        ratio = r / a_sat
        g_am = torch.pow(1.0 + torch.pow(ratio, 2.0 * p), -1.0 / (2.0 * p))
        phi_pm = (math.pi / 3.0) * torch.pow(ratio, 4.0) / (1.0 + torch.pow(ratio, 4.0))
        y_pa = x_sb * g_am * torch.exp(1j * phi_pm)
        return y_pa + _cgauss(x_sb.shape), {"true_snr_db": true_snr, "nominal_snr_db": nom_snr, "ibo_db": ibo_db, "n0": n0}

    if condition_name == "middleton_a":
        a_idx, gamma = 0.10, 0.01
        lam = torch.full(x_sb.shape, a_idx, device=dev, dtype=torch.float32)
        m_counts = torch.poisson(lam, generator=generator)
        sig2_m = n0 * ((m_counts / a_idx + gamma) / (1.0 + gamma))
        std_m = (0.5 * sig2_m).sqrt()
        re = torch.randn(x_sb.shape, device=dev, generator=generator) * std_m
        im = torch.randn(x_sb.shape, device=dev, generator=generator) * std_m
        w = torch.complex(re, im)
        meta = {"true_snr_db": true_snr, "nominal_snr_db": nom_snr, "n0": n0}
        if return_impulse_energy:
            meta["noise_energy"] = w.abs().square()
            meta["m_counts"] = m_counts
        return x_sb + w, meta

    if condition_name == "iq_phasenoise":
        eps = 0.22
        dphi = math.radians(14.0)
        mu = complex(math.cos(0.5 * dphi), eps * math.sin(0.5 * dphi))
        nu = complex(eps * math.cos(0.5 * dphi), -math.sin(0.5 * dphi))
        nrm = math.sqrt(abs(mu) ** 2 + abs(nu) ** 2)
        mu, nu = mu / nrm, nu / nrm
        theta = channel_state["theta"]
        y_iq = torch.exp(1j * theta) * (mu * x_sb + nu * x_sb.conj())
        return y_iq + _cgauss(x_sb.shape), {"true_snr_db": true_snr, "nominal_snr_db": nom_snr, "n0": n0}

    if condition_name == "multipath_mismatch":
        h_f = channel_state["H_sb"]
        return h_f.unsqueeze(-1) * x_sb + _cgauss(x_sb.shape), {"true_snr_db": true_snr, "nominal_snr_db": nom_snr, "n0": n0, "H_sb": h_f}

    raise ValueError(f"Unknown channel condition: {condition_name}")


# ==============================================================================
# 2. Multi-CBR & Variable-Probe Bijective Subband-Interleaved Frame Packing
# ==============================================================================

_INTERLEAVE_CACHE: dict[tuple[str, int], tuple[Tensor, Tensor]] = {}


def _get_subband_interleave_perm(device: torch.device) -> tuple[Tensor, Tensor]:
    key = (str(device), int(device.index or 0) if device.type == "cuda" else -1)
    if key in _INTERLEAVE_CACHE:
        return _INTERLEAVE_CACHE[key]
    iq = torch.arange(16, device=device, dtype=torch.long)[:, None]
    tok = torch.arange(256, device=device, dtype=torch.long)[None, :]
    q = tok // 16
    rem = tok % 16
    sb = (rem + iq) % 16
    slot = 16 * iq + q
    idx_out = (sb * 256 + slot).reshape(-1)
    inv_perm = torch.argsort(idx_out)
    fwd_restore = idx_out
    _INTERLEAVE_CACHE[key] = (inv_perm, fwd_restore)
    return inv_perm, fwd_restore


def pack_kch_to_frames(
    z_sel: Tensor,
    rate_k: int = 32,
    n_probes_per_sb: int = 4,
    training: bool = False,
) -> tuple[Tensor, Tensor, tuple[int, int, int, int, int]]:
    """Packs `z_sel` [B, rate_k, Hs, Ws] into `Nf = B * (rate_k//32) * (Hs//16) * (Ws//16)` frames
    of `[Nf, 16, 256 - n_probes_per_sb]` unit-power complex symbols + 10-bit quantized AGC scalar."""
    b, c, hs, ws = z_sel.shape
    assert c == rate_k and rate_k % 32 == 0 and hs % 16 == 0 and ws % 16 == 0
    assert 1 <= n_probes_per_sb <= 16
    m = rate_k // 32
    bh, bw = hs // 16, ws // 16
    nf = b * m * bh * bw
    rate_rms = fc.SWIN_RATE_RMS[rate_k]
    n_data = N_SYMS_PER_SB - n_probes_per_sb

    tiles = (
        (z_sel / rate_rms)
        .view(b, m, 32, bh, 16, bw, 16)
        .permute(0, 1, 3, 5, 4, 6, 2)
        .reshape(nf, 256, 16, 2)
        .permute(0, 2, 1, 3)
        .reshape(nf, 4096, 2)
    )
    inv_perm, _ = _get_subband_interleave_perm(z_sel.device)
    iq_sb = tiles.index_select(1, inv_perm).view(nf, N_SUBBANDS, N_SYMS_PER_SB, 2)
    data_iq = iq_sb[:, :, :n_data, :]
    c_data = torch.complex(data_iq[..., 0].float(), data_iq[..., 1].float())
    amp_raw = c_data.abs().square().mean(dim=(1, 2), keepdim=True).clamp_min(1e-8).sqrt()
    amp_q10 = quantize_frame_amp_10bit(amp_raw, training=training)
    s_unit = c_data / amp_raw
    return s_unit, amp_q10, (b, m, bh, bw, n_probes_per_sb)


def unpack_frames_to_kch(
    s_hat: Tensor,
    sigma_sym: Tensor,
    amp_q10: Tensor,
    grid_meta: tuple[int, int, int, int, int],
) -> tuple[Tensor, Tensor]:
    b, m, bh, bw, n_probes = grid_meta
    rate_k = m * 32
    rate_rms = fc.SWIN_RATE_RMS[rate_k]
    nf = b * m * bh * bw

    rec_c = s_hat * amp_q10
    rec_iq = torch.stack([rec_c.real, rec_c.imag], dim=-1)
    full_iq = F.pad(rec_iq, (0, 0, 0, n_probes), value=0.0).reshape(nf, 4096, 2)
    full_sig = F.pad(sigma_sym.unsqueeze(-1).expand(-1, -1, -1, 2), (0, 0, 0, n_probes), value=1.0).reshape(nf, 4096, 2)

    _, fwd_restore = _get_subband_interleave_perm(s_hat.device)
    tok_iq = full_iq.index_select(1, fwd_restore).view(nf, 16, 256, 2).permute(0, 2, 1, 3).reshape(nf, 256, 32)
    sig_iq = full_sig.index_select(1, fwd_restore).view(nf, 16, 256, 2).permute(0, 2, 1, 3).reshape(nf, 256, 32)

    z_k = (
        (tok_iq * rate_rms)
        .view(b, m, bh, bw, 16, 16, 32)
        .permute(0, 1, 6, 2, 4, 3, 5)
        .reshape(b, rate_k, bh * 16, bw * 16)
        .contiguous()
    )
    sig_k = (
        sig_iq
        .view(b, m, bh, bw, 16, 16, 32)
        .permute(0, 1, 6, 2, 4, 3, 5)
        .reshape(b, rate_k, bh * 16, bw * 16)
        .contiguous()
    )
    return z_k, sig_k


# ==============================================================================
# 3. Pilots (CAZAC ZC, Normalized Complex Gaussian, 4-Ring) & Gated OMA Frontend
# ==============================================================================

def make_zadoff_chu_pilots_var(device: torch.device, n_probes_per_sb: int = 4) -> Tensor:
    """Chu (1972) even-length CAZAC Zadoff-Chu sequence [16, R]: exp(-j * pi * 7 * n^2 / N_ZC)."""
    total = N_SUBBANDS * n_probes_per_sb
    n = torch.arange(total, device=device, dtype=torch.float64)
    n2_mod = torch.remainder(7 * n * n, float(2 * total))
    ang = (-math.pi * n2_mod / float(total)).to(dtype=torch.float32)
    return torch.polar(torch.ones_like(ang), ang).view(N_SUBBANDS, n_probes_per_sb)


def make_gaussian_pilots_batch(
    nf: int,
    device: torch.device,
    n_probes_per_sb: int = 4,
    *,
    training: bool = False,
    seed_base: int = 20260501,
) -> Tensor:
    """Hua et al. (IEEE TWC 2026) shared pseudorandom complex Gaussian pilots [Nf, 16, R]:
    p ~ CN(0, 1) normalized per frame to unit mean pilot power (known to both TX and RX,
    without consuming the evaluation channel noise generator)."""
    shape = (nf, N_SUBBANDS, n_probes_per_sb)
    if training:
        re = torch.randn(shape, device=device, dtype=torch.float32)
        im = torch.randn(shape, device=device, dtype=torch.float32)
    else:
        gen = torch.Generator(device=device).manual_seed(seed_base + n_probes_per_sb * 997)
        re = torch.randn(shape, device=device, generator=gen, dtype=torch.float32)
        im = torch.randn(shape, device=device, generator=gen, dtype=torch.float32)
    p = torch.complex(re, im)
    nrm = p.abs().square().mean(dim=(1, 2), keepdim=True).clamp_min(1e-8).sqrt()
    return p / nrm


def _select_multiring_slot_ids(n_probes_per_sb: int) -> list[int]:
    if n_probes_per_sb == 4:
        return [0, 1, 2, 3]
    if n_probes_per_sb == 2:
        return [0, 3]
    if n_probes_per_sb == 1:
        return [1]
    if n_probes_per_sb == 8:
        return [0, 1, 2, 3, 4, 5, 6, 7]
    return list(range(n_probes_per_sb))


def make_multiring_bank_init(device: torch.device) -> Tensor:
    r4 = torch.tensor([0.42, 0.82, 1.15, 1.48], device=device, dtype=torch.float32)
    r4 = r4 / r4.square().mean().sqrt()
    rings8 = torch.cat([r4, r4], dim=0)
    sb_idx = torch.arange(N_SUBBANDS, device=device, dtype=torch.float32)[:, None]
    pr4 = torch.arange(4, device=device, dtype=torch.float32)[None, :]
    ph_first4 = pr4 * (0.5 * math.pi + 0.17) + sb_idx * 0.39
    ph_next4 = ph_first4 + 0.25 * math.pi + 0.11
    phases8 = torch.cat([ph_first4, ph_next4], dim=1)
    p_c = torch.polar(rings8[None, :].expand(N_SUBBANDS, 8), phases8)
    return torch.stack([p_c.real, p_c.imag], dim=-1)


def make_2ring_conjorth_bank_init(device: torch.device) -> Tensor:
    """Deterministic 2-radius conjugate-orthogonal pilot bank [16, 8, 2]:
    For R=4 (slots 0..3), p_b = exp(j*psi_b) * [r_low, j*r_low, r_high, j*r_high],
    providing two radial amplitudes (0.5510, 1.3024) with exact zero subband pilot
    pseudo-correlation sum_r (p_{b,r}^*)^2 == 0 (strictly diagonal 2x2 WL-Gram)."""
    r2 = torch.tensor([0.55, 1.30], device=device, dtype=torch.float32)
    r2 = r2 / r2.square().mean().sqrt()
    r_low, r_high = r2[0], r2[1]
    rings4 = torch.stack([r_low, r_low, r_high, r_high], dim=0)
    rings8 = torch.cat([rings4, rings4], dim=0)
    sb_idx = torch.arange(N_SUBBANDS, device=device, dtype=torch.float32)[:, None]
    psi_sb = sb_idx * 0.39
    base_ph4 = torch.tensor([0.0, 0.5 * math.pi, 0.0, 0.5 * math.pi], device=device, dtype=torch.float32)[None, :]
    ph_first4 = psi_sb + base_ph4
    ph_next4 = psi_sb + 0.25 * math.pi + base_ph4
    phases8 = torch.cat([ph_first4, ph_next4], dim=1)
    p_c = torch.polar(rings8[None, :].expand(N_SUBBANDS, 8), phases8)
    return torch.stack([p_c.real, p_c.imag], dim=-1)


def make_fixed_4ring_pilots_var(device: torch.device, n_probes_per_sb: int = 4) -> tuple[Tensor, list[int]]:
    """Deterministic unit-power 4-ring concentric pilot sequence [16, R] (0 trainable TX floats)."""
    bank = make_multiring_bank_init(device)
    slot_ids = _select_multiring_slot_ids(n_probes_per_sb)
    idx_t = torch.tensor(slot_ids, device=device, dtype=torch.long)
    sel = bank.index_select(1, idx_t)
    p = torch.complex(sel[..., 0].float(), sel[..., 1].float())
    nrm = p.abs().square().mean().clamp_min(1e-8).sqrt()
    return p / nrm, slot_ids


def subband_robust_lmmse_var(p_sb: Tensor, yp_sb: Tensor, yd_sb: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    r_cnt = p_sb.shape[-1]
    denom_p = p_sb.abs().square().sum(dim=-1).clamp_min(1e-6)
    h_ls = (p_sb.conj() * yp_sb).sum(dim=-1) / denom_p

    if r_cnt >= 2:
        res_ls = yp_sb - h_ls.unsqueeze(-1) * p_sb
        n0_hat_sb = (res_ls.abs().square().sum(dim=-1) / float(r_cnt - 1)).clamp(1e-4, 6.0)
    else:
        d2 = h_ls[:, 2:] - 2.0 * h_ls[:, 1:-1] + h_ls[:, :-2]
        n0_est = (d2.abs().square().mean(dim=-1, keepdim=True) / 6.0).clamp(1e-4, 6.0)
        n0_hat_sb = n0_est.expand_as(h_ls)
    n0_frame = n0_hat_sb.mean(dim=-1, keepdim=True)

    h_pad = torch.cat([h_ls[:, :1], h_ls, h_ls[:, -1:]], dim=-1)
    h_hat = 0.15 * h_pad[:, :-2] + 0.70 * h_pad[:, 1:-1] + 0.15 * h_pad[:, 2:]

    g2 = h_hat.abs().square()
    w_lmmse = h_hat.conj() / (g2 + n0_frame).clamp_min(1e-5)
    s_lmmse = w_lmmse.unsqueeze(-1) * yd_sb
    err_var = (n0_frame / (g2 + n0_frame).clamp_min(1e-5)).clamp(1e-4, 1.5)
    blind_snr_db = (10.0 * torch.log10((g2.mean(dim=-1) / n0_frame.squeeze(-1)).clamp(1e-3, 1e3))).clamp(-2.0, 18.0)
    return s_lmmse, h_hat, err_var, blind_snr_db


def _soft_clip_complex(z: Tensor, limit: float = 3.0) -> Tensor:
    mag = z.abs().clamp_min(1e-6)
    return z * (limit * torch.tanh(mag / limit) / mag)


def subband_widely_linear_da_var(
    p_sb: Tensor,
    yp_sb: Tensor,
    yd_sb: Tensor,
    s_lmmse_lin: Tensor,
    *,
    gram_only: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    """Closed-form O(N) 2x2 Widely-Linear Pilot Gram + Data-Aided Subband Second-Order Circularity Estimator.
    Mitigates conjugate pilot contamination via an identifiable 2x2 augmented pilot Gram anchor and estimates
    per-subband phase offsets + I/Q mirror interference using O(N) soft-clipped payload moments (m2_sb, c2_sb)
    without O(N^2) intra-subband attention. Gated by wideband circularity threshold `g_wl` so `ds_wl == 0`
    whenever empirical |eta_0| <= 0.042."""
    _, _, r_c = p_sb.shape
    g11 = p_sb.abs().square().sum(dim=-1)
    g12 = (p_sb.conj() * p_sb.conj()).sum(dim=-1)
    det_g = g11.square() - g12.abs().square()
    z1 = (p_sb.conj() * yp_sb).sum(dim=-1)
    z2 = (p_sb * yp_sb).sum(dim=-1)
    if r_c >= 2:
        cond_ok = (det_g > 0.15 * g11.square()).to(dtype=g11.dtype)
        det_safe = torch.where(det_g > 0.15 * g11.square(), det_g, g11.square()).clamp_min(1e-5)
        h1_2x2 = (g11 * z1 - g12 * z2) / det_safe
        h2_2x2 = (g11 * z2 - g12.conj() * z1) / det_safe
        h1_1d = z1 / g11.clamp_min(1e-6)
        h1_p = cond_ok * h1_2x2 + (1.0 - cond_ok) * h1_1d
        h2_p = cond_ok * h2_2x2
        res_p = yp_sb - h1_p.unsqueeze(-1) * p_sb - h2_p.unsqueeze(-1) * p_sb.conj()
        dof = max(float(r_c) - 1.5, 0.5)
    else:
        h1_p = z1 / g11.clamp_min(1e-6)
        h2_p = torch.zeros_like(h1_p)
        res_p = yp_sb - h1_p.unsqueeze(-1) * p_sb
        dof = 0.5
    n0_wl = (res_p.abs().square().sum(dim=-1) / dof).mean(dim=-1, keepdim=True).clamp(1e-4, 6.0)

    if gram_only:
        eta_p_wb = (h1_p.conj() * h2_p).mean(dim=-1, keepdim=True)
        p_tot_g = h1_p.abs().square() + h2_p.abs().square() + n0_wl
        q_tot_g = 2.0 * h1_p * h2_p
        det_wg = (p_tot_g.square() - q_tot_g.abs().square()).clamp_min(1e-5)
        diff_hg = h1_p.abs().square() - h2_p.abs().square()
        w1_g = h1_p.conj() * (diff_hg + n0_wl) / det_wg
        w2_g = -h2_p * (diff_hg - n0_wl) / det_wg
        s_wl_gram = w1_g.unsqueeze(-1) * yd_sb + w2_g.unsqueeze(-1) * yd_sb.conj()
        return s_wl_gram - s_lmmse_lin, eta_p_wb, torch.ones_like(n0_wl)

    yd_clip = _soft_clip_complex(yd_sb, 3.2)
    m2_sb = yd_clip.abs().square().mean(dim=-1)
    c2_sb = (yd_clip * yd_clip).mean(dim=-1)

    h1_abs = h1_p.abs()
    u1_p = torch.where(h1_abs > 1e-6, h1_p / h1_abs.clamp_min(1e-6), torch.ones_like(h1_p))
    eta_raw_wb = (0.5 * (u1_p.conj().square()) * c2_sb).mean(dim=-1, keepdim=True)
    g_wl = ((eta_raw_wb.abs() - 0.042).clamp_min(0.0) / 0.032).clamp(0.0, 1.0)

    ratio_2phi = c2_sb / (2.0 * eta_raw_wb + 1e-5 * torch.exp(1j * eta_raw_wb.angle()))
    dphi = 0.5 * torch.angle(ratio_2phi * (u1_p.conj().square()))
    u1_ref = u1_p * torch.exp(1j * (0.85 * g_wl * dphi))

    eta_da_wb = (0.5 * (u1_ref.conj().square()) * c2_sb).mean(dim=-1, keepdim=True)
    sig_pwr_da = (m2_sb - n0_wl).clamp_min(1e-4)
    disc = (sig_pwr_da.square() - 4.0 * (g_wl * eta_da_wb.abs()).square()).clamp_min(0.0).sqrt()
    h1_mag_da = (0.5 * (sig_pwr_da + disc)).clamp_min(1e-4).sqrt()
    w_mag = 0.85 * g_wl
    h1_ref = u1_ref * ((1.0 - w_mag) * h1_p.abs() + w_mag * h1_mag_da)

    h2_tx = eta_da_wb / (h1_ref.conj() + 1e-5 * u1_ref.conj())
    h2_sb = 0.5 * c2_sb / (h1_ref + 1e-5 * u1_ref)
    coh = (eta_da_wb.abs() / (0.5 * c2_sb.abs().mean(dim=-1, keepdim=True)).clamp_min(1e-5)).clamp(0.0, 1.0)
    h2_ref = g_wl * (coh * h2_tx + (1.0 - coh) * 0.50 * h2_sb)

    p_tot = h1_ref.abs().square() + h2_ref.abs().square() + n0_wl
    q_tot = 2.0 * h1_ref * h2_ref
    det_w = (p_tot.square() - q_tot.abs().square()).clamp_min(1e-5)
    diff_h = h1_ref.abs().square() - h2_ref.abs().square()
    w1 = h1_ref.conj() * (diff_h + n0_wl) / det_w
    w2 = -h2_ref * (diff_h - n0_wl) / det_w
    s_wl = w1.unsqueeze(-1) * yd_sb + w2.unsqueeze(-1) * yd_sb.conj()
    ds_wl = g_wl.unsqueeze(-1) * (s_wl - s_lmmse_lin)
    return ds_wl, eta_da_wb, g_wl


class HuaICLSubbandEqualizerV2(nn.Module):
    """Hua-inspired subband In-Context Transformer equalizer supporting both normalized Gaussian
    pilots (Hua et al., IEEE TWC 2026) and CAZAC Zadoff-Chu pilots, with detached uncertainty readout."""

    def __init__(self, d_model: int = 128, nhead: int = 4, num_layers: int = 3) -> None:
        super().__init__()
        self.in_proj = nn.Linear(8, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 3,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.tr = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.out_head = nn.Linear(d_model, 2)
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)
        self.unc_head = nn.Sequential(
            nn.Linear(d_model + 2, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.unc_head[-1].weight)
        nn.init.zeros_(self.unc_head[-1].bias)

    def forward(self, p_sb: Tensor, yp_sb: Tensor, yd_sb: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        nf, _, r_cnt = p_sb.shape
        n_data = yd_sb.shape[-1]
        s_lmmse, h_hat, err_var, blind_snr_db = subband_robust_lmmse_var(p_sb, yp_sb, yd_sb)
        p_lmmse = (h_hat.conj() / (h_hat.abs().square() + err_var).clamp_min(1e-5)).unsqueeze(-1) * yp_sb

        ev_p = err_var.unsqueeze(-1).expand(nf, N_SUBBANDS, r_cnt)
        ev_d = err_var.unsqueeze(-1).expand(nf, N_SUBBANDS, n_data)

        feat_p = torch.stack([
            yp_sb.real, yp_sb.imag, p_lmmse.real, p_lmmse.imag,
            p_sb.real, p_sb.imag, torch.ones_like(ev_p), ev_p,
        ], dim=-1)
        feat_d = torch.stack([
            yd_sb.real, yd_sb.imag, s_lmmse.real, s_lmmse.imag,
            torch.zeros_like(ev_d), torch.zeros_like(ev_d), torch.zeros_like(ev_d), ev_d,
        ], dim=-1)

        seq = torch.cat([feat_p, feat_d], dim=2).reshape(nf * N_SUBBANDS, r_cnt + n_data, 8)
        h = self.tr(self.in_proj(seq))
        h_d = h[:, r_cnt:, :]
        out_d = self.out_head(h_d).view(nf, N_SUBBANDS, n_data, 2)
        d_re = 0.85 * torch.tanh(out_d[..., 0].float())
        d_im = 0.85 * torch.tanh(out_d[..., 1].float())
        s_hat = s_lmmse + torch.complex(d_re, d_im)

        unc_in = torch.cat([h_d.detach().view(nf, N_SUBBANDS, n_data, -1), out_d.detach().float()], dim=-1)
        unc_raw = self.unc_head(unc_in).squeeze(-1).float()
        sigma_sym = (err_var.detach().sqrt().unsqueeze(-1) * F.softplus(unc_raw + 0.55)).clamp(0.02, 1.5)
        return s_hat, sigma_sym, blind_snr_db


class MultiRingOperatorFrontendV2(nn.Module):
    """Operator-Gated LMMSE-Anchor Wideband Multi-Ring Frontend:
      - Unclipped `s_lmmse_lin` base anchor guarantees zero degradation on linear channels (`Delta s = 0` at init).
      - Wideband Transformer processes all 16*R probes across subbands and concentric rings to detect PA AM/AM & AM/PM,
        phase-cancelled widely-linear I/Q conjugate leakage, unsmoothed per-subband phase jitter, and heavy-tail noise.
      - Detached uncertainty readouts (`unc_ch_head`, `unc_sym_head`) prevent uncertainty supervision from biasing
        end-to-end Image-MSE optimization."""

    def __init__(
        self,
        op_dim: int = 192,
        num_latents: int = 8,
        fixed_zc_probes: bool = False,
        freeze_probes: bool = False,
        conj_orth_2ring: bool = False,
    ) -> None:
        super().__init__()
        self.fixed_zc_probes = fixed_zc_probes
        self.freeze_probes = freeze_probes
        self.conj_orth_2ring = conj_orth_2ring
        if fixed_zc_probes:
            self.register_buffer("probe_bank", torch.zeros((N_SUBBANDS, 8, 2), dtype=torch.float32))
        elif conj_orth_2ring:
            self.register_buffer("probe_bank", make_2ring_conjorth_bank_init(torch.device("cpu")))
        elif freeze_probes:
            self.register_buffer("probe_bank", make_multiring_bank_init(torch.device("cpu")))
        else:
            self.probe_bank = nn.Parameter(make_multiring_bank_init(torch.device("cpu")))

        self.probe_in = nn.Linear(18, op_dim)
        self.sb_pos = nn.Parameter(torch.randn(1, N_SUBBANDS, 1, op_dim) * 0.02)
        self.ring_pos = nn.Parameter(torch.randn(1, 1, 8, op_dim) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=op_dim, nhead=6, dim_feedforward=op_dim * 3,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.op_tr = nn.TransformerEncoder(enc_layer, num_layers=3)
        self.latent_queries = nn.Parameter(torch.randn(1, num_latents, op_dim) * 0.02)
        self.pool_attn = nn.MultiheadAttention(op_dim, num_heads=6, batch_first=True)

        self.op_head = nn.Sequential(
            nn.LayerNorm(op_dim),
            nn.Linear(op_dim, 2),  # [snr_delta_db, frame_nl_gate_logit]
        )
        nn.init.zeros_(self.op_head[-1].weight)
        nn.init.zeros_(self.op_head[-1].bias)

        self.sb_ctx_proj = nn.Linear(op_dim * 2, 96)
        self.sym_net = nn.Sequential(
            nn.Linear(21 + 96, 144),
            nn.GELU(),
            nn.Linear(144, 96),
            nn.GELU(),
            nn.Linear(96, 3),  # [d_Re, d_Im, sym_gate_logit]
        )
        nn.init.zeros_(self.sym_net[-1].weight)
        nn.init.zeros_(self.sym_net[-1].bias)

        # Detached uncertainty readout heads (zero gradient interference on MSE frontend!)
        self.unc_ch_head = nn.Sequential(
            nn.LayerNorm(op_dim),
            nn.Linear(op_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.unc_ch_head[-1].weight)
        nn.init.zeros_(self.unc_ch_head[-1].bias)

        self.unc_sym_head = nn.Sequential(
            nn.Linear(21 + 96 + 2, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.unc_sym_head[-1].weight)
        nn.init.zeros_(self.unc_sym_head[-1].bias)

    def get_unit_probes(self, n_probes_per_sb: int = 4, device: torch.device | None = None) -> tuple[Tensor, list[int]]:
        dev = device or self.probe_bank.device
        if self.fixed_zc_probes:
            slot_ids = list(range(n_probes_per_sb))
            return make_zadoff_chu_pilots_var(dev, n_probes_per_sb), slot_ids

        slot_ids = _select_multiring_slot_ids(n_probes_per_sb)
        idx_t = torch.tensor(slot_ids, device=self.probe_bank.device, dtype=torch.long)
        sel = self.probe_bank.index_select(1, idx_t)
        p = torch.complex(sel[..., 0].float(), sel[..., 1].float())
        nrm = p.abs().square().mean().clamp_min(1e-8).sqrt()
        return (p / nrm).to(dev), slot_ids

    def forward(
        self,
        p_sb: Tensor,
        yp_sb: Tensor,
        yd_sb: Tensor,
        *,
        slot_ids: list[int] | None = None,
        permute_probes: bool = False,
        eq_mode: str = "full",
    ) -> dict[str, Tensor]:
        assert eq_mode in ("full", "lmmse_only", "wl_gram_closedform", "wlda_closedform", "oma_no_wlda")
        nf, _, r_cnt = p_sb.shape
        n_data = yd_sb.shape[-1]
        dev = yd_sb.device
        if slot_ids is None:
            slot_ids = list(range(r_cnt))

        yp_use = yp_sb
        if permute_probes:
            g_perm = torch.Generator(device=dev).manual_seed(20269991)
            tot_p = N_SUBBANDS * r_cnt
            perm = torch.randperm(tot_p, generator=g_perm, device=dev)
            yp_use = yp_sb.reshape(nf, tot_p)[:, perm].reshape(nf, N_SUBBANDS, r_cnt)

        # 1) Exact unclipped Subband-LMMSE anchor (guarantees linear-channel parity when residual = 0!)
        s_lmmse_lin, h_lin, err_var_lin, blind_snr_lin = subband_robust_lmmse_var(p_sb, yp_use, yd_sb)

        # 2) Unsmoothed per-subband LS, phase-invariant I/Q conjugate leakage, radial gain & tail indicator
        denom_p = p_sb.abs().square().sum(dim=-1).clamp_min(1e-6)
        h_ls_raw = (p_sb.conj() * yp_use).sum(dim=-1) / denom_p
        res_ls = yp_use - h_ls_raw.unsqueeze(-1) * p_sb
        if r_cnt >= 2:
            n0_frame = (res_ls.abs().square().sum(dim=-1) / float(r_cnt - 1)).mean(dim=-1, keepdim=True).clamp(1e-4, 6.0)
        else:
            n0_frame = (err_var_lin * h_lin.abs().square() / (1.0 - err_var_lin.clamp_max(0.98))).mean(dim=-1, keepdim=True).clamp(1e-4, 6.0)

        s_ls_raw = (h_ls_raw.conj() / (h_ls_raw.abs().square() + n0_frame).clamp_min(1e-5)).unsqueeze(-1) * yd_sb

        dof_scale = max(1.0 - 0.865 / float(max(r_cnt, 1)), 0.135)
        res_sq_flat = (yp_use - h_lin.unsqueeze(-1) * p_sb).abs().square().reshape(nf, N_SUBBANDS * r_cnt) / dof_scale
        n0_med = (res_sq_flat.median(dim=-1).values / 0.6931).view(nf, 1).clamp(1e-4, 4.0)
        n0_mean = res_sq_flat.mean(dim=-1, keepdim=True).clamp(1e-4, 25.0)
        kappa_tail = torch.log1p((n0_mean / n0_med).clamp(0.0, 200.0))

        # Phase-aligned widely-linear conjugate correlation (~ mu^* * nu across all 16 subbands!)
        g2_raw = (p_sb * res_ls).sum(dim=-1) / denom_p
        iq_cross_sb = h_ls_raw.conj() * g2_raw
        iq_cross_wb = iq_cross_sb.mean(dim=-1, keepdim=True)

        # Closed-form O(N) 2x2 Widely-Linear Gram + Data-Aided Subband Circularity Innovation
        ds_wl_raw, eta_da_wb, g_wl_act = subband_widely_linear_da_var(p_sb, yp_use, yd_sb, s_lmmse_lin)
        if eq_mode == "oma_no_wlda":
            ds_wl_c = torch.zeros_like(ds_wl_raw)
            eta_da_feat = torch.zeros_like(eta_da_wb)
            g_wl_feat = torch.zeros_like(g_wl_act)
        else:
            ds_wl_c = _soft_clip_complex(ds_wl_raw, 3.0)
            eta_da_feat = eta_da_wb
            g_wl_feat = g_wl_act

        # Radial probe gain ratio relative to subband linear response (reveals PA AM/AM & AM/PM across rings)
        ratios = yp_use / (p_sb + 1e-6 * torch.exp(1j * p_sb.angle()))
        h_ref = h_ls_raw.unsqueeze(-1) + 1e-5 * torch.exp(1j * h_ls_raw.angle().unsqueeze(-1))
        rad_gain = ratios / h_ref

        sb_grid = torch.linspace(-1.0, 1.0, N_SUBBANDS, device=dev).view(1, N_SUBBANDS, 1).expand(nf, N_SUBBANDS, r_cnt)
        p_feats = torch.stack([
            p_sb.real, p_sb.imag, p_sb.abs(),
            yp_use.real, yp_use.imag, yp_use.abs(),
            res_ls.real.clamp(-4.5, 4.5), res_ls.imag.clamp(-4.5, 4.5),
            (rad_gain.real - 1.0).clamp(-2.5, 2.5), rad_gain.imag.clamp(-2.5, 2.5),
            h_lin.real.unsqueeze(-1).expand_as(sb_grid), h_lin.imag.unsqueeze(-1).expand_as(sb_grid),
            iq_cross_sb.real.clamp(-2.0, 2.0).unsqueeze(-1).expand_as(sb_grid),
            iq_cross_sb.imag.clamp(-2.0, 2.0).unsqueeze(-1).expand_as(sb_grid),
            iq_cross_wb.real.clamp(-2.0, 2.0).unsqueeze(-1).expand_as(sb_grid),
            eta_da_feat.real.clamp(-2.0, 2.0).unsqueeze(-1).expand_as(sb_grid),
            eta_da_feat.imag.clamp(-2.0, 2.0).unsqueeze(-1).expand_as(sb_grid),
            sb_grid,
        ], dim=-1)

        ring_idx_t = torch.tensor(slot_ids, device=dev, dtype=torch.long)
        pos_emb = (self.sb_pos + self.ring_pos.index_select(2, ring_idx_t)).reshape(1, N_SUBBANDS * r_cnt, -1)
        h_probes = self.op_tr(self.probe_in(p_feats.reshape(nf, N_SUBBANDS * r_cnt, 18)) + pos_emb)
        q_lat = self.latent_queries.expand(nf, -1, -1)
        c_op, _ = self.pool_attn(q_lat, h_probes, h_probes, need_weights=False)
        c_global = c_op.mean(dim=1)

        op_scalars = self.op_head(c_global)
        est_snr_db = (blind_snr_lin + 3.0 * torch.tanh(op_scalars[:, 0])).clamp(-2.0, 18.0)
        g_frame = torch.sigmoid(op_scalars[:, 1] - 1.2)  # Smooth operator-conditioned frame residual gate

        c_sb = h_probes.view(nf, N_SUBBANDS, r_cnt, -1).mean(dim=2)
        ctx_sb = self.sb_ctx_proj(torch.cat([c_sb, c_global.unsqueeze(1).expand_as(c_sb)], dim=-1))

        sl_c = _soft_clip_complex(s_lmmse_lin, 3.0)
        sls_c = _soft_clip_complex(s_ls_raw, 3.0)
        yd_c = _soft_clip_complex(yd_sb, 3.2)
        ds_sb = sls_c - sl_c
        ml = sl_c.abs()
        ml2 = ml.square()

        ev_d = err_var_lin.sqrt().unsqueeze(-1).expand(nf, N_SUBBANDS, n_data)
        z_out = torch.log1p(s_lmmse_lin.abs().square() / (1.0 + n0_med.unsqueeze(-1))).clamp_max(5.5)
        kap_d = kappa_tail.unsqueeze(-1).expand_as(ev_d)
        gf_d = g_frame.view(nf, 1, 1).expand_as(ev_d)
        gwl_d = g_wl_feat.view(nf, 1, 1).expand_as(ev_d)
        iq_re_d = eta_da_feat.real.clamp(-2.0, 2.0).unsqueeze(-1).expand_as(ev_d)
        iq_im_d = eta_da_feat.imag.clamp(-2.0, 2.0).unsqueeze(-1).expand_as(ev_d)

        sym_basis = torch.stack([
            sl_c.real, sl_c.imag,
            ml * sl_c.real, ml * sl_c.imag,
            ml2 * sl_c.real, ml2 * sl_c.imag,
            sls_c.real, -sls_c.imag,
            ds_sb.real, ds_sb.imag,
            ds_wl_c.real, ds_wl_c.imag,
            yd_c.real, yd_c.imag,
            iq_re_d, iq_im_d,
            z_out, kap_d, ev_d, gf_d, gwl_d,
        ], dim=-1)

        ctx_exp = ctx_sb.unsqueeze(2).expand(nf, N_SUBBANDS, n_data, 96)
        sym_in = torch.cat([sym_basis, ctx_exp], dim=-1)
        raw_out = self.sym_net(sym_in)

        g_sym = torch.sigmoid(raw_out[..., 2].float())
        gate_tot = g_frame.view(nf, 1, 1).float() * g_sym
        d_re = gate_tot * (1.60 * torch.tanh(raw_out[..., 0].float()))
        d_im = gate_tot * (1.60 * torch.tanh(raw_out[..., 1].float()))
        if eq_mode == "lmmse_only":
            s_hat = s_lmmse_lin
            est_snr_db = blind_snr_lin
        elif eq_mode == "wl_gram_closedform":
            ds_gram, _, _ = subband_widely_linear_da_var(p_sb, yp_use, yd_sb, s_lmmse_lin, gram_only=True)
            s_hat = s_lmmse_lin + ds_gram
            est_snr_db = blind_snr_lin
        elif eq_mode == "wlda_closedform":
            s_hat = s_lmmse_lin + ds_wl_raw
            est_snr_db = blind_snr_lin
        else:
            s_hat = s_lmmse_lin + torch.complex(d_re, d_im)

        # Detached supervised error-magnitude predictions (zero gradient pull on MSE backbone/frontend)
        ch_unc_raw = self.unc_ch_head(c_global.detach()).squeeze(-1).float()
        sigma_ch = (err_var_lin.detach().mean(dim=-1).sqrt() * F.softplus(ch_unc_raw + 0.55)).clamp(0.02, 1.5)

        sym_unc_in = torch.cat([sym_in.detach(), d_re.detach().unsqueeze(-1), d_im.detach().unsqueeze(-1)], dim=-1)
        sym_unc_raw = self.unc_sym_head(sym_unc_in).squeeze(-1).float()
        sig_sym = (ev_d.detach() * F.softplus(sym_unc_raw + 0.55)).clamp(0.02, 1.5)

        return {
            "s_hat": s_hat,
            "sigma_sym": sig_sym,
            "est_snr_db": est_snr_db,
            "sigma_ch": sigma_ch,
            "c_op": c_op,
            "c_global": c_global,
            "g_frame": g_frame,
            "g_wl": g_wl_act.squeeze(-1),
            "eta_da_abs": eta_da_wb.abs().squeeze(-1),
            "kappa_tail": kappa_tail.squeeze(-1),
        }


# ==============================================================================
# 4. Alpha-Controllable Perceptual Latent Flow & Decoder LoRA (Exact Bypass at alpha=0)
# ==============================================================================

class _AlphaLoRALinear(nn.Module):
    """Zero-initialized Rank-R LoRA wrapper for SwinJSCC Decoder `nn.Linear` layers:
    Preserves exact state_dict keys `.weight` and `.bias` and guarantees zero residual
    at `alpha == 0.0` while adapting all 4 Swin Decoder stages for `alpha in (0, 1]`."""

    def __init__(self, base_linear: nn.Linear, rank: int = 24) -> None:
        super().__init__()
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.weight = base_linear.weight
        self.bias = base_linear.bias
        dev, dt = base_linear.weight.device, base_linear.weight.dtype
        self.lora_a = nn.Linear(self.in_features, rank, bias=False, device=dev, dtype=dt)
        self.lora_b = nn.Linear(rank, self.out_features, bias=False, device=dev, dtype=dt)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5.0))
        nn.init.zeros_(self.lora_b.weight)
        self.alpha: float = 0.0

    def forward(self, x: Tensor) -> Tensor:
        out = F.linear(x, self.weight, self.bias)
        if self.alpha > 0.0:
            out = out + self.alpha * self.lora_b(self.lora_a(x))
        return out


def inject_decoder_alpha_lora(decoder: nn.Module, rank: int = 24) -> None:
    for _, module in list(decoder.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and min(child.in_features, child.out_features) >= 64:
                setattr(module, child_name, _AlphaLoRALinear(child, rank=rank))
            elif isinstance(child, nn.Linear) and child_name == "head":
                setattr(module, child_name, _AlphaLoRALinear(child, rank=min(rank, child.out_features)))


def set_decoder_lora_alpha(decoder: nn.Module, alpha: float) -> None:
    a_val = float(alpha)
    for mod in decoder.modules():
        if isinstance(mod, _AlphaLoRALinear):
            mod.alpha = a_val


class AlphaPerceptualAdapter(nn.Module):
    """320-ch Swin-latent refinement adapter driven entirely through the Swin Transformer Decoder."""

    def __init__(self, latent_dim: int = 320, cond_dim: int = 4) -> None:
        super().__init__()
        self.lat_norm = nn.GroupNorm(16, latent_dim)
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_dim, 128),
            nn.SiLU(),
            nn.Linear(128, latent_dim * 2),
        )
        nn.init.zeros_(self.cond_mlp[-1].weight)
        nn.init.zeros_(self.cond_mlp[-1].bias)
        self.lat_conv = nn.Sequential(
            nn.Conv2d(latent_dim, latent_dim, 3, padding=1, groups=16),
            nn.GELU(),
            nn.Conv2d(latent_dim, latent_dim, 1),
        )
        nn.init.zeros_(self.lat_conv[-1].weight)
        nn.init.zeros_(self.lat_conv[-1].bias)

    def refine_latent(self, z_flow: Tensor, cond_vec: Tensor) -> Tensor:
        gb = self.cond_mlp(cond_vec.to(dtype=z_flow.dtype))
        g, b = gb.chunk(2, dim=-1)
        h = self.lat_norm(z_flow) * (1.0 + g[:, :, None, None]) + b[:, :, None, None]
        return z_flow + self.lat_conv(h)


# ==============================================================================
# 5. Unified Track-A Codec Wrapper (`subband_lmmse` | `hua_icl_zc` | `hua_icl_gauss` | `oma`)
# ==============================================================================

class SwinTrackACodecV2(nn.Module):
    def __init__(
        self,
        variant: str = "oma",
        *,
        use_flow: bool = True,
        flow_guidance: str = "full",  # "full" | "direct_refiner" | "hua_flow"
        fixed_zc_probes: bool = False,
        pretrained: bool = True,
        device: torch.device | str = "cuda:0",
    ) -> None:
        super().__init__()
        assert variant in (
            "subband_lmmse",
            "hua_icl",
            "hua_icl_zc",
            "hua_icl_gauss",
            "hua_icl_4ring",
            "oma",
            "oma_frozen4ring",
            "oma_2ring_conjorth",
        )
        assert flow_guidance in ("full", "vanilla", "direct_refiner", "hua_flow")
        self.variant = "hua_icl_zc" if variant == "hua_icl" else variant
        self.use_flow = use_flow
        self.flow_guidance = flow_guidance
        self.fixed_zc_probes = fixed_zc_probes
        self.pretrained_backbone = bool(pretrained)

        base = fc.build_official_swinjscc(pretrained=self.pretrained_backbone, device=device)
        self.encoder = base.encoder
        self.decoder = base.decoder
        self.encoder.patch_embed.requires_grad_(False)
        for i in (0, 1):
            self.encoder.layers[i].requires_grad_(False)

        if self.variant in ("hua_icl_zc", "hua_icl_gauss", "hua_icl_4ring"):
            self.icl_eq = HuaICLSubbandEqualizerV2(d_model=128, nhead=4, num_layers=3).to(device)
        elif self.variant in ("oma", "oma_frozen4ring", "oma_2ring_conjorth"):
            self.oma = MultiRingOperatorFrontendV2(
                op_dim=192,
                num_latents=8,
                fixed_zc_probes=fixed_zc_probes,
                freeze_probes=(self.variant == "oma_frozen4ring"),
                conj_orth_2ring=(self.variant == "oma_2ring_conjorth"),
            ).to(device)

        if use_flow:
            # Identical instantiated module capacity across `full`, `direct_refiner`, and `hua_flow`!
            inject_decoder_alpha_lora(self.decoder, rank=24)
            self.flow = fc.SwinLatentEndpointFlow320(
                hidden_dim=224, cond_in_dim=4, cond_dim=192, depth=4, has_cross_op=True,
            ).to(device)
            self.op_flow_proj = nn.Sequential(
                nn.LayerNorm(192),
                nn.Linear(192, 192),
            ).to(device)
            self.dummy_op_tokens = nn.Parameter(torch.randn(1, 8, 192, device=device) * 0.02)
            self.perc_adapter = AlphaPerceptualAdapter(latent_dim=320, cond_dim=4).to(device)

    def freeze_base_for_flow_stage(self) -> None:
        self.encoder.requires_grad_(False)
        self.decoder.requires_grad_(False)
        for mod in self.decoder.modules():
            if isinstance(mod, _AlphaLoRALinear):
                mod.lora_a.requires_grad_(True)
                mod.lora_b.requires_grad_(True)
        if hasattr(self, "oma"):
            self.oma.requires_grad_(False)
        if hasattr(self, "icl_eq"):
            self.icl_eq.requires_grad_(False)
        self.flow.requires_grad_(True)
        self.op_flow_proj.requires_grad_(self.flow_guidance == "full")
        self.dummy_op_tokens.requires_grad_(self.flow_guidance != "full")
        self.perc_adapter.requires_grad_(True)

    def forward_codec(
        self,
        x: Tensor,
        channel_callable,
        *,
        rate_k: int = 32,
        n_probes_per_sb: int = 4,
        tx_nominal_snr_db: float | Tensor = 10.0,
        flow_steps: int = 2,
        alpha: float = 1.0,
        permute_probes: bool = False,
        eq_mode: str = "full",
        gauss_seed_base: int = 20260501,
        agc_mode: str = "ideal_10bit",  # "ideal_10bit" | "inband_rm32_16sym" | "inband_uncoded_5sym"
        return_audit: bool = False,
    ) -> Tensor | tuple[Tensor, dict[str, Any]]:
        assert agc_mode in ("ideal_10bit", "inband_rm32_16sym", "inband_uncoded_5sym")
        b, _, h, w = x.shape
        hs, ws = h // 16, w // 16
        dev = x.device
        nom_snr = (
            torch.full((b,), float(tx_nominal_snr_db), device=dev, dtype=torch.float32)
            if not torch.is_tensor(tx_nominal_snr_db)
            else tx_nominal_snr_db.to(device=dev, dtype=torch.float32).reshape(b)
        )

        z_clean_320 = fc.swin_encode_320(self.encoder, self.decoder, x, nom_snr, rate_k=rate_k)
        ids_k = torch.tensor(fc.SWIN_NESTED_96[:rate_k], device=dev, dtype=torch.long)
        z_sel = z_clean_320.index_select(1, ids_k)

        is_base_train = self.encoder.layers[2].blocks[0].mlp.fc1.weight.requires_grad and self.training
        extra_hdr_slot = 0 if agc_mode == "ideal_10bit" else 1
        s_payload, amp_q10_true, grid_meta = pack_kch_to_frames(
            z_sel, rate_k=rate_k, n_probes_per_sb=n_probes_per_sb + extra_hdr_slot, training=is_base_train,
        )
        nf = s_payload.shape[0]
        q_idx_true = None
        if agc_mode == "ideal_10bit":
            s_data = s_payload
        else:
            q_idx_true = amp_to_10bit_index(amp_q10_true)
            s_hdr_tx = encode_inband_agc_qpsk(q_idx_true, agc_mode, dev)
            s_data = torch.cat([s_hdr_tx, s_payload], dim=-1)  # [Nf, 16, 256 - R]
        if self.variant in ("oma", "oma_frozen4ring", "oma_2ring_conjorth"):
            p_base, slot_ids = self.oma.get_unit_probes(n_probes_per_sb=n_probes_per_sb, device=dev)
            p_sb = p_base.unsqueeze(0).expand(nf, -1, -1)
        elif self.variant == "hua_icl_gauss":
            p_sb = make_gaussian_pilots_batch(
                nf, dev, n_probes_per_sb=n_probes_per_sb, training=is_base_train, seed_base=gauss_seed_base,
            )
            slot_ids = list(range(n_probes_per_sb))
        elif self.variant == "hua_icl_4ring":
            p_base, slot_ids = make_fixed_4ring_pilots_var(dev, n_probes_per_sb=n_probes_per_sb)
            p_sb = p_base.unsqueeze(0).expand(nf, -1, -1)
        else:
            p_base = make_zadoff_chu_pilots_var(dev, n_probes_per_sb=n_probes_per_sb)
            p_sb = p_base.unsqueeze(0).expand(nf, -1, -1)
            slot_ids = list(range(n_probes_per_sb))

        tx_frame = torch.cat([p_sb, s_data], dim=-1)
        pwr = tx_frame.abs().square().mean(dim=(1, 2), keepdim=True).clamp_min(1e-8)
        tx_frame = tx_frame / pwr.sqrt()

        rx_frame = channel_callable(tx_frame)
        yp_sb = rx_frame[:, :, :n_probes_per_sb]
        yd_sb = rx_frame[:, :, n_probes_per_sb:]

        sym_loss = z_clean_320.new_zeros(())
        unc_loss = z_clean_320.new_zeros(())
        c_op_img = None
        c_glob_img = None
        sigma_sym_raw = None
        g_wl_nf = None
        eta_da_abs_nf = None

        if self.variant == "subband_lmmse":
            s_hat, _, err_var, est_snr_nf = subband_robust_lmmse_var(p_sb, yp_sb, yd_sb)
            sigma_sym = err_var.sqrt().unsqueeze(-1).expand_as(s_hat.real)
            sigma_ch_nf = err_var.mean(dim=-1).sqrt()
        elif self.variant in ("hua_icl_zc", "hua_icl_gauss", "hua_icl_4ring"):
            s_hat, sigma_sym, est_snr_nf = self.icl_eq(p_sb, yp_sb, yd_sb)
            sigma_ch_nf = sigma_sym.mean(dim=(1, 2))
            if self.icl_eq.training and any(p.requires_grad for p in self.icl_eq.parameters()):
                sym_loss = F.mse_loss(s_hat.real, s_data.real.detach()) + F.mse_loss(s_hat.imag, s_data.imag.detach())
                err_mag = (s_hat.detach() - s_data.detach()).abs().clamp(0.0, 2.5)
                unc_loss = F.l1_loss(sigma_sym, err_mag)
        else:
            oma_out = self.oma(
                p_sb, yp_sb, yd_sb, slot_ids=slot_ids, permute_probes=permute_probes, eq_mode=eq_mode,
            )
            s_hat = oma_out["s_hat"]
            sigma_sym = oma_out["sigma_sym"]
            sigma_sym_raw = sigma_sym
            est_snr_nf = oma_out["est_snr_db"]
            sigma_ch_nf = oma_out["sigma_ch"]
            g_wl_nf = oma_out["g_wl"]
            eta_da_abs_nf = oma_out["eta_da_abs"]
            frames_per_img = nf // b
            c_op_img = oma_out["c_op"].view(b, frames_per_img, 8, 192).mean(dim=1)
            c_glob_img = oma_out["c_global"].view(b, frames_per_img, 192).mean(dim=1)
            if self.oma.training and any(p.requires_grad for p in self.oma.parameters()):
                # L2 MMSE symbol warmup guide + detached supervised error-magnitude readout loss
                sym_loss = F.mse_loss(s_hat.real, s_data.real.detach()) + F.mse_loss(s_hat.imag, s_data.imag.detach())
                err_mag = (s_hat.detach() - s_data.detach()).abs().clamp(0.0, 2.5)
                err_ch_rms = err_mag.square().mean(dim=(1, 2)).clamp_min(1e-8).sqrt()
                unc_loss = F.l1_loss(sigma_sym, err_mag) + F.l1_loss(sigma_ch_nf, err_ch_rms)

        agc_exact_ok = nf
        agc_total_frames = nf
        if agc_mode == "ideal_10bit":
            amp_q10 = amp_q10_true
            s_hat_pay = s_hat
            sigma_pay = sigma_sym
        else:
            assert q_idx_true is not None
            q_hat = decode_inband_agc_qpsk(s_hat[:, :, 0], sigma_sym[:, :, 0], agc_mode)
            agc_exact_ok = int((q_hat == q_idx_true).sum().item())
            amp_q10 = index_10bit_to_amp(q_hat)
            s_hat_pay = s_hat[:, :, 1:]
            sigma_pay = sigma_sym[:, :, 1:]

        zk_hat, sig_k = unpack_frames_to_kch(s_hat_pay, sigma_pay, amp_q10, grid_meta)
        frames_per_img = nf // b
        est_snr_img = est_snr_nf.view(b, frames_per_img).mean(dim=1)
        sigma_ch_img = sigma_ch_nf.view(b, frames_per_img).mean(dim=1)

        z_0 = z_clean_320.new_zeros((b, 320, hs, ws)).index_copy(1, ids_k, zk_hat.to(dtype=z_clean_320.dtype))
        sigma_map = z_clean_320.new_ones((b, 320, hs, ws)).index_copy(1, ids_k, sig_k.to(dtype=z_clean_320.dtype))
        active_mask = z_clean_320.new_zeros((b, 320, hs, ws))
        active_mask[:, ids_k, :, :] = 1.0

        fm_loss = z_clean_320.new_zeros(())
        lat_l1_loss = z_clean_320.new_zeros(())
        if self.use_flow and flow_steps > 0 and alpha > 0.0:
            if self.flow_guidance == "full":
                sig_in = sigma_map
                cop_in = self.op_flow_proj(c_op_img.detach().float()).to(dtype=z_0.dtype)
                cond_vec = torch.stack([
                    est_snr_img / 15.0,
                    sigma_ch_img,
                    sig_k.float().mean(dim=(1, 2, 3)),
                    torch.full((b,), float(rate_k) / 96.0, device=dev),
                ], dim=-1)
            elif self.flow_guidance == "hua_flow":
                sig_in = sigma_map
                cop_in = self.dummy_op_tokens.expand(b, -1, -1).to(dtype=z_0.dtype)
                cond_vec = torch.stack([
                    est_snr_img / 15.0,
                    sigma_ch_img,
                    sig_k.float().mean(dim=(1, 2, 3)),
                    torch.full((b,), float(rate_k) / 96.0, device=dev),
                ], dim=-1)
            else:
                # `direct_refiner` / `vanilla`: probe-blind static tokens & constant uncertainty prior
                sig_in = z_0.new_ones((b, 320, hs, ws)).index_fill(1, ids_k, 0.25)
                cop_in = self.dummy_op_tokens.expand(b, -1, -1).to(dtype=z_0.dtype)
                cond_vec = torch.stack([
                    est_snr_img / 15.0,
                    torch.full_like(sigma_ch_img, 0.25),
                    torch.full_like(sigma_ch_img, 0.25),
                    torch.full((b,), float(rate_k) / 96.0, device=dev),
                ], dim=-1)

            if self.flow_guidance == "direct_refiner":
                # Single-pass non-Flow direct residual latent predictor (0 ODE steps, fm_loss = 0)
                t_zero = torch.zeros((b,), device=dev, dtype=torch.float32)
                z_flow = z_0 + self.flow.velocity(z_0, t_zero, z_0, sig_in, active_mask, cond_vec, op_tokens=cop_in)
                if self.flow.training:
                    lat_l1_loss = F.l1_loss(z_flow.float(), z_clean_320.detach().float())
            else:
                z_flow = self.flow.integrate_2step(z_0, sig_in, active_mask, cond_vec, op_tokens=cop_in, steps=flow_steps)
                if self.flow.training:
                    z_target = z_clean_320.detach()
                    t_u = torch.rand((b,), device=dev, dtype=torch.float32)
                    t_view = t_u.view(b, 1, 1, 1).to(dtype=z_0.dtype)
                    z_t = (1.0 - t_view) * z_0.detach() + t_view * z_target
                    v_pred = self.flow.velocity(
                        z_t, t_u, z_0.detach(), sig_in.detach(), active_mask, cond_vec.detach(), op_tokens=cop_in,
                    )
                    fm_loss = F.mse_loss(v_pred.float(), (z_target - z_0.detach()).float())
                    lat_l1_loss = F.l1_loss(z_flow.float(), z_target.float())

            z_perc = self.perc_adapter.refine_latent(z_flow, cond_vec)
            z_dec = (1.0 - float(alpha)) * z_0 + float(alpha) * z_perc
            set_decoder_lora_alpha(self.decoder, float(alpha))
            x_rec = fc.swin_decode_320(self.encoder, self.decoder, z_dec, est_snr_img)
            set_decoder_lora_alpha(self.decoder, 0.0)
        else:
            if self.use_flow:
                set_decoder_lora_alpha(self.decoder, 0.0)
            x_rec = fc.swin_decode_320(self.encoder, self.decoder, z_0, est_snr_img)

        if return_audit:
            return x_rec, {
                "sym_loss": sym_loss,
                "unc_loss": unc_loss,
                "fm_loss": fm_loss,
                "lat_l1_loss": lat_l1_loss,
                "est_snr_db": est_snr_img,
                "sigma_ch": sigma_ch_img,
                "c_global": c_glob_img,
                "sigma_sym_raw": sigma_sym_raw,
                "g_wl_nf": g_wl_nf,
                "eta_da_abs_nf": eta_da_abs_nf,
                "s_payload_clean": s_payload,
                "agc_exact_ok": agc_exact_ok,
                "agc_total_frames": agc_total_frames,
            }
        return x_rec


# ==============================================================================
# 6. Fail-Closed Manifest Checkpointing (FP32 in /dev/shm + Compact FP16 Archive)
# ==============================================================================

_BASE_SWIN_CPU_SD: dict[str, Tensor] | None = None


def _get_base_swin_cpu_sd(*, required: bool = True) -> dict[str, Tensor] | None:
    global _BASE_SWIN_CPU_SD
    if _BASE_SWIN_CPU_SD is None:
        ckpt_p = fc.get_swin_pretrained_ckpt(required=required)
        if ckpt_p is None:
            return None
        _BASE_SWIN_CPU_SD = torch.load(ckpt_p, map_location="cpu", weights_only=True)
    return _BASE_SWIN_CPU_SD


def build_seeded_codec(seed: int, *args: Any, **kwargs: Any) -> SwinTrackACodecV2:
    """Sets global PyTorch & CUDA RNG seeds BEFORE instantiating `SwinTrackACodecV2` so module
    initializations are strictly reproducible and matched across paired ablations."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed % (2 ** 32 - 1))
    return SwinTrackACodecV2(*args, **kwargs)


def save_verified_ckpt(
    model: SwinTrackACodecV2,
    path: Path,
    *,
    head_only: bool = False,
    use_fp16: bool = False,
    meta: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    base_sd = _get_base_swin_cpu_sd(required=False) if (not head_only and model.pretrained_backbone) else None
    payload: dict[str, Tensor] = {}
    unchanged_base_keys: list[str] = []
    head_prefixes = ("flow.", "op_flow_proj.", "perc_adapter.", "dummy_op_tokens")
    for k, v in model.state_dict().items():
        if head_only and not (k.startswith(head_prefixes) or ".lora_" in k):
            continue
        v_cpu = v.detach().cpu()
        if not head_only and base_sd is not None and k in base_sd and v_cpu.shape == base_sd[k].shape:
            if torch.equal(v_cpu, base_sd[k]):
                unchanged_base_keys.append(k)
                continue
        payload[k] = v_cpu.to(torch.float16) if (use_fp16 and v_cpu.is_floating_point() and v_cpu.numel() > 256) else v_cpu
    manifest = {
        "variant": model.variant,
        "use_flow": model.use_flow,
        "flow_guidance": model.flow_guidance,
        "fixed_zc_probes": model.fixed_zc_probes,
        "total_params": int(sum(p.numel() for p in model.parameters())),
        "saved_tensor_count": len(payload),
        "unchanged_base_count": len(unchanged_base_keys),
        **(meta or {}),
    }
    tmp = path.with_suffix(".tmp")
    torch.save({
        "head_only": head_only,
        "use_fp16": use_fp16,
        "manifest": manifest,
        "unchanged_base_keys": unchanged_base_keys,
        "tensors": payload,
    }, tmp)
    tmp.replace(path)


def load_verified_ckpt(
    model: SwinTrackACodecV2,
    path: Path,
    device: torch.device | str,
    *,
    expected_head_only: bool | None = None,
) -> dict[str, Any]:
    """Strictly fail-closed checkpoint loader validating manifest presence, role, variant, probe config,
    flow_guidance, official unchanged-backbone membership, shape parity, and tensor finiteness."""
    if not path.exists():
        alt = fc.resolve_ckpt_path(path.name, required=False)
        if alt is not None:
            path = alt
        else:
            raise FileNotFoundError(
                f"Missing required checkpoint: {path}. Run `bash scripts/sync_assets.sh` (on cluster) "
                f"or place `{path.name}` under {fc.CKPT_LOCAL}."
            )
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(obj, dict) or "tensors" not in obj or "manifest" not in obj or not isinstance(obj["manifest"], dict) or not obj["manifest"]:
        raise ValueError(f"Malformed or manifest-missing checkpoint rejected: {path}")

    tensors: dict[str, Tensor] = obj["tensors"]
    head_only = bool(obj.get("head_only", False))
    manifest: dict[str, Any] = obj["manifest"]

    if expected_head_only is not None and head_only != bool(expected_head_only):
        raise ValueError(f"Checkpoint role mismatch for {path.name}: head_only={head_only} vs expected={expected_head_only}")

    if manifest.get("variant") != model.variant:
        raise ValueError(f"Variant mismatch loading {path.name}: ckpt={manifest.get('variant')} vs model={model.variant}")

    cur_sd = model.state_dict()
    head_prefixes = ("flow.", "op_flow_proj.", "perc_adapter.", "dummy_op_tokens")
    if head_only:
        if not model.use_flow:
            raise ValueError(f"Cannot load head checkpoint {path.name} into non-flow model")
        if manifest.get("flow_guidance") != model.flow_guidance:
            raise ValueError(
                f"flow_guidance mismatch loading {path.name}: ckpt={manifest.get('flow_guidance')} vs model={model.flow_guidance}"
            )
        expected_keys = {k for k in cur_sd if k.startswith(head_prefixes) or ".lora_" in k}
        if set(tensors.keys()) != expected_keys:
            missing = expected_keys - set(tensors.keys())
            extra = set(tensors.keys()) - expected_keys
            raise ValueError(f"Head key mismatch in {path.name}: missing={len(missing)}, extra={len(extra)}")
    else:
        if bool(manifest.get("fixed_zc_probes", False)) != bool(model.fixed_zc_probes):
            raise ValueError(
                f"Probe-config mismatch loading {path.name}: ckpt fixed_zc={manifest.get('fixed_zc_probes')} vs model={model.fixed_zc_probes}"
            )
        unchanged_list = obj.get("unchanged_base_keys", [])
        unchanged = set(unchanged_list)
        base_sd = _get_base_swin_cpu_sd(required=True) if unchanged else {}
        assert base_sd is not None
        for uk in unchanged:
            if uk not in base_sd:
                raise ValueError(f"Non-backbone key {uk} illegally declared in unchanged_base_keys in {path.name}")
        expected_non_flow = {k for k in cur_sd if not (k.startswith(head_prefixes) or ".lora_" in k)}
        if (set(tensors.keys()) | unchanged) != expected_non_flow or (set(tensors.keys()) & unchanged):
            missing = expected_non_flow - (set(tensors.keys()) | unchanged)
            raise ValueError(f"Incomplete or overlapping base checkpoint {path.name}: missing={sorted(missing)[:5]}")
        for uk in unchanged:
            if cur_sd[uk].shape != base_sd[uk].shape:
                raise ValueError(f"Base shape mismatch on {uk}")
            cur_sd[uk].copy_(base_sd[uk].to(dtype=cur_sd[uk].dtype))

    for k, v in tensors.items():
        if k not in cur_sd:
            raise ValueError(f"Unexpected key {k} in {path}")
        if cur_sd[k].shape != v.shape:
            raise ValueError(f"Shape mismatch for {k}: {cur_sd[k].shape} vs {v.shape}")
        if not torch.isfinite(v).all():
            raise ValueError(f"Non-finite tensor {k} in {path}")
        cur_sd[k].copy_(v.to(dtype=cur_sd[k].dtype))
    model.to(device)
    return manifest
