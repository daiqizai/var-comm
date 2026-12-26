"""Superposition and 2D-(tau, rho) Orthogonal Broadcast Waveforms and Rayleigh Fading Channel."""

from __future__ import annotations

import math
import numpy as np
import torch


def qpsk_modulate_bits(coded_bits: np.ndarray | torch.Tensor, device: torch.device | str = "cpu") -> torch.Tensor:
    """3GPP TS 38.211 Section 5.1.3 QPSK mapping `(1 - 2*b) / sqrt(2)` per real axis (`E[|d|^2] == 1.0`)."""
    if isinstance(coded_bits, np.ndarray):
        t = torch.from_numpy(coded_bits.astype(np.float32)).to(device)
    else:
        t = coded_bits.float().to(device)
    return (1.0 - 2.0 * t) / math.sqrt(2.0)


def compose_superposition_waveform(xd_real: torch.Tensor, xr_real: torch.Tensor, alpha: float) -> torch.Tensor:
    """Non-orthogonal superposition `x = sqrt(alpha) * x_digital + sqrt(1 - alpha) * x_analog`."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must lie in [0, 1], got {alpha}")
    return math.sqrt(alpha) * xd_real + math.sqrt(1.0 - alpha) * xr_real


def compose_orthogonal_waveform(
    xd_part: torch.Tensor,
    xr_part: torch.Tensor,
    tau: float,
    rho: float,
) -> torch.Tensor:
    """2D `(tau, rho)` Orthogonal HDA waveform preserving unit frame-average complex symbol energy.
    `tau` = fraction of complex channel uses allocated to digital base layer;
    `rho` = fraction of total frame energy allocated to digital base layer.
    """
    if not (0.0 < tau < 1.0 and 0.0 < rho < 1.0):
        raise ValueError(f"tau and rho must lie strictly in (0, 1), got tau={tau}, rho={rho}")
    return torch.cat(
        [math.sqrt(rho / tau) * xd_part, math.sqrt((1.0 - rho) / (1.0 - tau)) * xr_part],
        dim=1,
    )


def generate_subband_rayleigh_channel(
    n_frames: int,
    b_complex: int,
    snr_db: float,
    seed: int,
    device: torch.device | str = "cpu",
    m_subbands: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """Generate `m_subbands`-subband block Rayleigh fading (`E[|h|^2] == 1.0`) where I/Q of each complex symbol
    share identical fading amplitude.
    """
    dev = torch.device(device)
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    hr = torch.randn((n_frames, m_subbands), device=dev, generator=gen)
    hi = torch.randn((n_frames, m_subbands), device=dev, generator=gen)
    h_sub = torch.sqrt(0.5 * (hr.square() + hi.square())).clamp_min(1e-4)
    real_sub = (torch.arange(b_complex, device=dev) % m_subbands).repeat_interleave(2)
    h = h_sub[:, real_sub]

    snr_lin = 10.0 ** (float(snr_db) / 10.0)
    sig_1d = math.sqrt(1.0 / (2.0 * snr_lin))
    noise = torch.randn((n_frames, 2 * b_complex), device=dev, generator=gen) * sig_1d
    return h, noise, snr_lin, sig_1d


def superposition_qpsk_llrs(
    y_real: torch.Tensor,
    h_real: torch.Tensor,
    alpha: float,
    sig_1d: float,
    llr_clip: float = 40.0,
) -> np.ndarray:
    """Compute heteroscedastic QPSK bit LLRs (positive = bit 0, negative = bit 1) treating `(1 - alpha) * 0.5 * h^2`
    as Gaussian analog overlay interference.
    """
    var_eff = (1.0 - alpha) * 0.5 * h_real.square() + (sig_1d ** 2)
    llr = 2.0 * (math.sqrt(alpha / 2.0) * h_real) * y_real / var_eff
    return llr.clamp(-llr_clip, llr_clip).cpu().numpy()
