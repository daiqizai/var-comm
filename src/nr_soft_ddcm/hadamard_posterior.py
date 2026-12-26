"""Bipolar Walsh atoms with independent bit posteriors and LSB-first row indices."""

import math

import torch
from torch import Tensor


def fwht_lastdim(x: torch.Tensor) -> torch.Tensor:
    """Normalized orthonormal Fast Walsh-Hadamard Transform along last dimension K = 2^b.
    Entry (r, k) of induced matrix is (1/sqrt(K)) * prod_{j=0}^{b-1} (-1)^{r_j * k_j}.
    """
    orig_shape = x.shape
    K = orig_shape[-1]
    if K < 1 or K & (K - 1):
        raise ValueError("FWHT needs a positive power of two")
    y = x.reshape(-1, K).clone()
    h = 1
    while h < K:
        y = y.view(-1, K // (2 * h), 2, h)
        u = y[:, :, 0, :]
        v = y[:, :, 1, :]
        y = torch.stack([u + v, u - v], dim=2).reshape(-1, K)
        h *= 2
    return (y / math.sqrt(K)).reshape(orig_shape)


def int_to_bits_lsb(indices: torch.Tensor, num_bits: int) -> torch.Tensor:
    """Convert integer tensor [...] in {0..2^b-1} to bit tensor [..., b] in {0, 1} (LSB first: bit j = (idx >> j) & 1)."""
    shifts = torch.arange(num_bits, device=indices.device, dtype=indices.dtype)
    return (indices.unsqueeze(-1) >> shifts) & 1


def bits_lsb_to_int(bits: torch.Tensor) -> torch.Tensor:
    """Convert bit tensor [..., b] in {0, 1} (LSB first) back to integer tensor [...]."""
    b = bits.shape[-1]
    weights = 1 << torch.arange(b, device=bits.device, dtype=torch.long)
    return (bits.long() * weights).sum(dim=-1)


def _characters(means: Tensor, sign: Tensor) -> Tensor:
    # Starting with the sign incorporates it in the K-1 multiplies.
    result = sign.unsqueeze(-1)
    for factor in means.split(1, dim=-1) if means.size(-1) else ():
        result = torch.cat((result, result * factor), dim=-1)
    return result


def hadamard_soft_posterior_from_llrs(idx_llrs: Tensor, sign_llr: Tensor):
    """Return posterior mean, RMS confidence and MAP mass (Propositions 1 and 2).

    Positive log odds favor bit zero. Inputs have shapes (..., b) and (...,).
    The output mean has last dimension K = 2**b. No atom dictionary is needed.
    """
    mu = (idx_llrs * 0.5).tanh()
    sign = (sign_llr * 0.5).tanh()
    mean = _characters(mu, sign)
    energy = sign.square() * ((1 + mu.square()) * 0.5).prod(-1)
    p_map = sign_llr.abs().sigmoid() * idx_llrs.abs().sigmoid().prod(-1)
    return mean, energy.sqrt(), p_map


def z_gamma(idx_llrs: Tensor, sign_llr: Tensor, gamma: float = 0.0) -> Tensor:
    """Interpolate MMSE and MAP atoms in O(K), breaking bit ties toward zero."""
    if not 0 <= gamma <= 1:
        raise ValueError("gamma must be in [0, 1]")
    if gamma != 1:
        mean = _characters((idx_llrs * 0.5).tanh(), (sign_llr * 0.5).tanh())
        if gamma == 0:
            return mean

    def hard(llr):
        return 1 - 2 * (llr < 0).to(llr.dtype)

    atom = _characters(hard(idx_llrs), hard(sign_llr))
    return atom if gamma == 1 else (1 - gamma) * mean + gamma * atom


def _probabilities(llrs: Tensor, labels: Tensor | None) -> Tensor:
    b = llrs.size(-1)
    if labels is None:
        labels = int_to_bits_lsb(torch.arange(1 << b, device=llrs.device), b)
    p0 = llrs.sigmoid().unsqueeze(-2)
    return torch.where(labels.bool(), 1 - p0, p0).prod(-1)


def dense_posterior(idx: Tensor, sign: Tensor, dictionary=None, labels=None) -> Tensor:
    """O(K²) reference. Optional precomputed operands exclude setup from timing."""
    k = 1 << idx.size(-1)
    if dictionary is None:
        dictionary = fwht_lastdim(torch.eye(k, dtype=idx.dtype, device=idx.device)) * math.sqrt(k)
    return (2 * sign.sigmoid() - 1).unsqueeze(-1) * (_probabilities(idx, labels) @ dictionary.T)


def fwht_posterior(idx: Tensor, sign: Tensor, labels=None) -> Tensor:
    """O(K log K) reference via the transform of the marginal index distribution."""
    probs = _probabilities(idx, labels)
    return (2 * sign.sigmoid() - 1).unsqueeze(-1) * (
        fwht_lastdim(probs) * math.sqrt(probs.size(-1))
    )
