"""Orthonormal Walsh-Hadamard and Unitary DFT Latent Gaussianization Modules."""

from __future__ import annotations

import math
import torch


def fwht_lastdim(x: torch.Tensor) -> torch.Tensor:
    """In-place-free orthonormal Fast Walsh-Hadamard Transform along the last dimension (`O(L log L)`).
    Requires `x.shape[-1]` to be a positive power of two. Preserves Euclidean norm (`H_L H_L^T = I_L`).
    """
    n = x.shape[-1]
    if n <= 1:
        return x.clone()
    if (n & (n - 1)) != 0:
        raise ValueError(f"FWHT dimension must be a power of 2, got {n}")
    h = x
    step = 1
    while step < n:
        h = h.view(*x.shape[:-1], n // (2 * step), 2, step)
        a = h[..., 0, :]
        b = h[..., 1, :]
        h = torch.stack((a + b, a - b), dim=-2)
        step *= 2
    return h.reshape_as(x) / math.sqrt(float(n))


def real_to_complex_unit(x_real: torch.Tensor) -> torch.Tensor:
    """Pack `[N, 2*M]` real latent vector (`E[x_real^2] = 0.5`) -> `[N, M]` complex vector (`E[|s|^2] = 1.0`)."""
    n_batch, d_real = x_real.shape
    xr = x_real.reshape(n_batch, d_real // 2, 2)
    return torch.complex(xr[..., 0], xr[..., 1])


def complex_to_real_unit(s_c: torch.Tensor) -> torch.Tensor:
    """Unpack `[N, M]` complex vector -> `[N, 2*M]` real vector."""
    return torch.stack([s_c.real, s_c.imag], dim=-1).reshape(s_c.shape[0], -1)


def apply_block_hadamard_real(
    x_real: torch.Tensor,
    block_L: int,
    perm_pre: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply cross-patch permutation `P` followed by block-`L` orthonormal Walsh-Hadamard dispersion."""
    z = x_real if perm_pre is None else x_real[:, perm_pre]
    if block_L <= 1:
        return z
    n_batch, d_real = z.shape
    if d_real % block_L != 0:
        raise ValueError(f"Dimension {d_real} is not divisible by block_L={block_L}")
    return fwht_lastdim(z.reshape(n_batch, d_real // block_L, block_L)).reshape(n_batch, d_real)


def invert_block_hadamard_real(
    s_real: torch.Tensor,
    block_L: int,
    inv_perm_pre: torch.Tensor | None = None,
) -> torch.Tensor:
    """Invert block-`L` symmetric orthonormal Walsh-Hadamard dispersion and inverse permutation `P^T`."""
    if block_L <= 1:
        z = s_real
    else:
        n_batch, d_real = s_real.shape
        z = fwht_lastdim(s_real.reshape(n_batch, d_real // block_L, block_L)).reshape(n_batch, d_real)
    return z if inv_perm_pre is None else z[:, inv_perm_pre]


def apply_block_dft_complex(s_c: torch.Tensor, block_Lc: int, perm_pre_c: torch.Tensor) -> torch.Tensor:
    """Unitary block-`Lc` complex DFT dispersion baseline."""
    n_batch, n_sym = s_c.shape
    z = s_c[:, perm_pre_c].reshape(n_batch, n_sym // block_Lc, block_Lc)
    return torch.fft.fft(z, dim=-1, norm="ortho").reshape(n_batch, n_sym)


def invert_block_dft_complex(u_c: torch.Tensor, block_Lc: int, inv_perm_pre_c: torch.Tensor) -> torch.Tensor:
    """Invert unitary block-`Lc` complex DFT dispersion."""
    n_batch, n_sym = u_c.shape
    z = torch.fft.ifft(u_c.reshape(n_batch, n_sym // block_Lc, block_Lc), dim=-1, norm="ortho").reshape(n_batch, n_sym)
    return z[:, inv_perm_pre_c]


def empirical_kurtosis(x_real: torch.Tensor) -> float:
    """Compute fourth standardized moment `E[X^4] / (E[X^2])^2` (Gaussian benchmark = 3.0)."""
    xc = x_real.float() - x_real.float().mean()
    m2 = xc.square().mean().clamp_min(1e-12)
    m4 = xc.pow(4).mean()
    return float((m4 / (m2 * m2)).item())
