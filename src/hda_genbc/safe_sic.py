"""CRC-16-Gated Safe Successive Interference Cancellation (SIC), Continuous Fusion & Theoretical Bounds."""

from __future__ import annotations

import math
import numpy as np
import torch


def crc_gated_sic_analog_estimate(
    y_real: torch.Tensor,
    h_real: torch.Tensor,
    xd_reencoded_real: torch.Tensor,
    crc_ok: np.ndarray | torch.Tensor,
    alpha: float,
    snr_lin: float,
    *,
    crc_gated: bool = True,
) -> torch.Tensor:
    """Estimate normalized analog overlay vector `xr_hat` with Proposition 2.2 CRC-Gated Safe SIC.

    - On `crc_ok == True` frames: execute exact SIC `y - sqrt(alpha)*h*xd_hat` followed by post-SIC LMMSE
      `g_a / (g_a^2 + 1/snr_lin)`.
    - On `crc_ok == False` frames:
        * If `crc_gated=True` (Safe Fallback): NEVER subtract uncertified `xd_hat` (eliminating `2*alpha` / `4*alpha`
          hard-SIC error doubling!); instead apply safe LMMSE `g_a / (h^2 + 1/snr_lin) * y` treating digital power as background.
        * If `crc_gated=False` (Ungated ablation): blindly subtract corrupted `xd_hat`.
    """
    dev = y_real.device
    if isinstance(crc_ok, np.ndarray):
        c_mask = torch.from_numpy(crc_ok.astype(np.float32)).to(dev).unsqueeze(1)
    else:
        c_mask = crc_ok.float().to(dev).unsqueeze(1)

    g_a = math.sqrt(1.0 - alpha) * h_real
    xr_sic = (g_a / (g_a.square() + (1.0 / snr_lin))) * (y_real - math.sqrt(alpha) * h_real * xd_reencoded_real)
    if not crc_gated:
        return xr_sic

    xr_safe = (g_a / (h_real.square() + (1.0 / snr_lin))) * y_real
    return c_mask * xr_sic + (1.0 - c_mask) * xr_safe


def compute_fusion_lambda(gamma_ana: torch.Tensor, beta: float = 2.2) -> torch.Tensor:
    """Continuous receiver-SNR-aware Bayesian interpolation weight `lambda(gamma_u) = gamma_ana / (gamma_ana + beta)` in [0, 1)."""
    return (gamma_ana / (gamma_ana + float(beta))).clamp(0.0, 1.0)


def qpsk_mutual_information_bits(sinr_linear: float, n_mc: int = 40_000, seed: int = 0) -> float:
    """Monte-Carlo evaluation of Proposition 2.1 Eq. (2.7) QPSK constrained capacity `C_Q(g)` in bits/complex symbol."""
    if sinr_linear <= 0.0:
        return 0.0
    rng = np.random.default_rng(seed)
    q_pts = np.array([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j], dtype=np.complex128) / math.sqrt(2.0)
    idx = rng.integers(0, 4, size=n_mc)
    dq = q_pts[idx]
    z = (rng.standard_normal(n_mc) + 1j * rng.standard_normal(n_mc)) / math.sqrt(2.0)
    # Z ~ CN(0, 1): exponent in Eq. (2.7) is |Z|^2 - |Z + sqrt(g)*(Dq - d')|^2
    diff = math.sqrt(sinr_linear) * (dq[:, None] - q_pts[None, :])
    delta = (np.abs(z)[:, None] ** 2) - (np.abs(z[:, None] + diff) ** 2)
    return float(2.0 - np.mean(np.log2(np.sum(np.exp(delta), axis=1))))


def analog_lmmse_distortion_theory(
    variances: np.ndarray,
    m_kept: int,
    power_scale_p: float,
    gamma_s: float,
) -> float:
    """Exact Proposition 2.1 Eq. (2.11) per-dimension analog LMMSE distortion `D(m, p)` including truncation floor."""
    d_total = len(variances)
    v_kept = variances[:m_kept]
    s_m2 = float(np.mean(v_kept))
    active_err = np.sum(v_kept / (1.0 + power_scale_p * gamma_s * v_kept / max(s_m2, 1e-12)))
    trunc_err = float(np.sum(variances[m_kept:]))
    return float((active_err + trunc_err) / float(d_total))
