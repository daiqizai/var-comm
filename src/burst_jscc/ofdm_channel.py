"""Unitary CP-OFDM Modulation, Multipath Fading, Async Time-Domain Bursts, PAPR & Rapp SSPA."""

from __future__ import annotations

import math
import numpy as np
import torch


def cp_ofdm_modulate(X_fd: torch.Tensor, n_cp: int = 16) -> torch.Tensor:
    """Modulate `[N, N_sym, N_fft]` frequency-domain grid via unitary IFFT and prepend `n_cp`-sample cyclic prefix."""
    x_body = torch.fft.ifft(X_fd, dim=-1, norm="ortho")
    x_cp = torch.cat([x_body[..., -n_cp:], x_body], dim=-1)
    return x_cp.reshape(X_fd.shape[0], -1)


def strip_cp(y_cp_td: torch.Tensor, n_sym: int = 64, n_fft: int = 256, n_cp: int = 16) -> torch.Tensor:
    """Remove `n_cp` cyclic prefix samples -> `[N, N_sym, N_fft]` time-domain OFDM symbol bodies."""
    return y_cp_td.reshape(y_cp_td.shape[0], n_sym, n_fft + n_cp)[..., n_cp:]


def generate_multipath_and_async_burst(
    n_frames: int,
    snr_bg_db: float,
    p_burst: float,
    sir_active_db: float,
    seed: int,
    device: torch.device,
    *,
    n_sym: int = 64,
    n_fft: int = 256,
    n_cp: int = 16,
    l_tap: int = 8,
    pdp_decay: float = 2.5,
    n_clusters: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Generate unit-energy `l_tap`-tap Rayleigh multipath channel, complex AWGN, and pre-FFT async time-domain bursts."""
    if l_tap - 1 > n_cp:
        raise ValueError(f"Delay spread l_tap-1={l_tap - 1} exceeds cyclic prefix n_cp={n_cp}")

    n_td_total = n_sym * (n_fft + n_cp)
    gen = torch.Generator(device=device).manual_seed(int(seed))

    pdp = torch.exp(-torch.arange(l_tap, device=device, dtype=torch.float32) / float(pdp_decay))
    pdp = pdp / pdp.sum()
    hr = torch.randn((n_frames, l_tap), device=device, generator=gen)
    hi = torch.randn((n_frames, l_tap), device=device, generator=gen)
    h_taps = torch.complex(hr, hi) * torch.sqrt(0.5 * pdp)[None, :]

    h_pad = torch.zeros((n_frames, n_fft), dtype=torch.complex64, device=device)
    h_pad[:, :l_tap] = h_taps
    H_fd = torch.fft.fft(h_pad, dim=-1).unsqueeze(1)

    snr_lin = 10.0 ** (float(snr_bg_db) / 10.0)
    n0 = 1.0 / snr_lin
    nr_td = torch.randn((n_frames, n_td_total), device=device, generator=gen)
    ni_td = torch.randn((n_frames, n_td_total), device=device, generator=gen)
    n_td = torch.complex(nr_td, ni_td) * math.sqrt(0.5 * n0)

    b_td = torch.zeros((n_frames, n_td_total), device=device, dtype=torch.float32)
    burst_samples = int(round(n_td_total * float(p_burst)))
    if burst_samples > 0:
        rng = np.random.default_rng(int(seed) + 919)
        c_len = max(1, burst_samples // n_clusters)
        for i in range(n_frames):
            starts = rng.integers(0, n_td_total, size=n_clusters)
            for st in starts:
                idx_c = (np.arange(c_len) + int(st)) % n_td_total
                b_td[i, torch.from_numpy(idx_c).to(device)] = 1.0

    p_jam = 10.0 ** (-float(sir_active_db) / 10.0)
    jr_td = torch.randn((n_frames, n_td_total), device=device, generator=gen)
    ji_td = torch.randn((n_frames, n_td_total), device=device, generator=gen)
    j_td = torch.complex(jr_td, ji_td) * (math.sqrt(0.5 * p_jam) * b_td)
    return h_taps, H_fd, n_td, j_td, n0


def pass_multipath_time_domain(x_cp_td: torch.Tensor, h_taps: torch.Tensor) -> torch.Tensor:
    """Causal linear time-domain convolution `y[t] = sum_{l=0}^{L-1} h[l] x[t - l]`."""
    y = torch.zeros_like(x_cp_td)
    for l_idx in range(h_taps.shape[1]):
        if l_idx == 0:
            y = y + h_taps[:, 0:1] * x_cp_td
        else:
            y[:, l_idx:] = y[:, l_idx:] + h_taps[:, l_idx : l_idx + 1] * x_cp_td[:, :-l_idx]
    return y


def compute_oversampled_papr_db(X_fd: torch.Tensor, oversample: int = 4) -> np.ndarray:
    """Compute `oversample`-x oversampled OFDM symbol PAPR (dB) via band-centered zero-padded IFFT."""
    n_batch, n_sym, n_fft = X_fd.shape
    n_os = oversample * n_fft
    X_pad = torch.zeros((n_batch, n_sym, n_os), dtype=torch.complex64, device=X_fd.device)
    X_pad[..., : n_fft // 2] = X_fd[..., : n_fft // 2]
    X_pad[..., -n_fft // 2 :] = X_fd[..., n_fft // 2 :]
    x_os = torch.fft.ifft(X_pad, dim=-1, norm="ortho") * math.sqrt(float(oversample))
    p_inst = x_os.abs().square()
    papr = p_inst.amax(dim=-1) / p_inst.mean(dim=-1).clamp_min(1e-8)
    return (10.0 * torch.log10(papr.clamp_min(1.0))).reshape(-1).cpu().numpy()


def apply_rapp_sspa(
    x_td: torch.Tensor,
    ibo_db: float,
    fixed_post_gain: float | None = None,
    p_smooth: float = 2.0,
) -> tuple[torch.Tensor, float]:
    """Rapp Solid-State Power Amplifier `g(x) = x / (1 + (|x|/A_sat)^(2p))^(1/(2p))`.
    `IBO` is defined w.r.t. unit ensemble average pre-PA power; `fixed_post_gain` is calibrated once on a disjoint
    calibration ensemble so post-PA radiated average power equals 1.0 without per-image normalization.
    """
    a_sat = math.sqrt(10.0 ** (float(ibo_db) / 10.0))
    amp = x_td.abs()
    denom = torch.pow(1.0 + torch.pow(amp / a_sat, 2.0 * p_smooth), 1.0 / (2.0 * p_smooth))
    x_pa = x_td / denom
    if fixed_post_gain is None:
        p_out = float(x_pa.abs().square().mean().item())
        fixed_post_gain = 1.0 / math.sqrt(max(p_out, 1e-8))
    return x_pa * fixed_post_gain, fixed_post_gain
