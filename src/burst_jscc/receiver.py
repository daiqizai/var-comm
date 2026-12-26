"""Pre-FFT Complex Exponential-Median MAD-Bayes Shrinkage & Parseval ICI-Aware FD-MMSE Receiver."""

from __future__ import annotations

import torch

LN2 = 0.6931471805599453


def pre_fft_complex_mad_bayes_mmse(
    y_body_td: torch.Tensor,
    H_fd: torch.Tensor,
    n0: float,
    *,
    win_len: int = 32,
    bg_quantile: float = 0.25,
    win_ratio_thresh: float = 2.4,
    spike_power_thresh: float = 6.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pilot-free Pre-FFT Complex MAD-Bayes Shrinkage + Exact Parseval ICI-Aware Frequency-Domain MMSE.

    Proposition 1.2 guarantees:
      1. For `y ~ CN(0, V)`, `median(|y|^2) / ln(2) == V`.
      2. Diagonal time-domain weighting `W_m = diag(w_{m,t})` induces uniform frequency-domain signal gain
         `w_bar_m = mean_t(w_{m,t})` and exact total off-diagonal ICI variance `Var_t(w_{m,t})`.
    """
    n_batch, n_sym, n_fft = y_body_td.shape
    sig_pow = H_fd.abs().square().mean(dim=-1, keepdim=True)  # [N, 1, 1]

    yw = y_body_td.reshape(n_batch, n_sym * (n_fft // win_len), win_len)
    pow_elem = yw.abs().square()
    v_win = pow_elem.median(dim=-1, keepdim=True).values / LN2

    v_bg = torch.quantile(v_win.squeeze(-1), bg_quantile, dim=1, keepdim=True).unsqueeze(-1)
    v_bg = torch.maximum(v_bg, sig_pow + 0.5 * n0)
    n0_est = (v_bg - sig_pow).clamp_min(1e-4)

    is_burst_win = (v_win > (win_ratio_thresh * v_bg)).float()
    v_ni_win = is_burst_win * (v_win - sig_pow).clamp_min(0.5) + (1.0 - is_burst_win) * n0_est
    v_ni_elem = v_ni_win.expand_as(pow_elem).clone()
    spike_mask = pow_elem > (spike_power_thresh * v_bg)
    v_ni_elem = torch.where(spike_mask, pow_elem.clamp_min(2.0), v_ni_elem)

    w_td = (sig_pow / (sig_pow + v_ni_elem)).reshape(n_batch, n_sym, n_fft)
    Y_fd = torch.fft.fft(y_body_td * w_td, dim=-1, norm="ortho")

    w_sym = w_td.mean(dim=-1, keepdim=True)
    var_w = (w_td.square().mean(dim=-1, keepdim=True) - w_sym.square()).clamp_min(0.0)
    v_res_noise = (w_td * (1.0 - w_td)).mean(dim=-1, keepdim=True) * sig_pow
    v_eff = (var_w * sig_pow + v_res_noise).clamp_min(1e-5)

    g_eff = w_sym * H_fd
    g_abs2 = g_eff.abs().square()
    X_mmse = (torch.conj(g_eff) / (g_abs2 + v_eff)) * Y_fd
    alpha_bar = (g_abs2 / (g_abs2 + v_eff)).mean(dim=(1, 2), keepdim=True).clamp_min(0.15)
    return X_mmse / alpha_bar, w_td


def standard_fd_mmse(y_body_td: torch.Tensor, H_fd: torch.Tensor, n0: float) -> torch.Tensor:
    """Conventional single-tap CP-OFDM frequency-domain MMSE equalizer without pre-FFT despiking."""
    Y_fd = torch.fft.fft(y_body_td, dim=-1, norm="ortho")
    h2 = H_fd.abs().square()
    X_mmse = (torch.conj(H_fd) / (h2 + n0)) * Y_fd
    alpha_bar = (h2 / (h2 + n0)).mean(dim=(1, 2), keepdim=True).clamp_min(0.15)
    return X_mmse / alpha_bar


def complex_envelope_clipping_fd_mmse(
    y_body_td: torch.Tensor,
    H_fd: torch.Tensor,
    n0: float,
    clip_sigma: float = 2.5,
) -> torch.Tensor:
    """Conventional RF complex amplitude clipper (`clip_sigma` * RMS) prior to Rx FFT + FD-MMSE."""
    sig_rms = torch.sqrt(H_fd.abs().square().mean(dim=-1, keepdim=True) + n0)
    amp = y_body_td.abs().clamp_min(1e-8)
    scale = torch.minimum(torch.ones_like(amp), (clip_sigma * sig_rms) / amp)
    return standard_fd_mmse(y_body_td * scale, H_fd, n0)
