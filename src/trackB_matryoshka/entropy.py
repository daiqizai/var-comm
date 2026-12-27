"""Scalar spectral feedback and the four-draw nesting objective."""

import math

import torch


def spectral_entropy(s):
    """Normalized energy entropy over the last axis, with a balanced null fallback."""
    if s.dtype != torch.float64:
        s = s.float()
    # Rescale before squaring to avoid overflow or underflow across gain scales.
    peak = s.amax(-1, keepdim=True)
    energy = (s / torch.where(peak > 0, peak, 1)).square()
    total = energy.sum(-1, keepdim=True)
    p = energy / torch.where(total > 0, total, 1.0)
    term = torch.where(p > 0, p * p.clamp_min(torch.finfo(p.dtype).tiny).log(), 0.0)
    h = -term.sum(-1) / math.log(s.size(-1))
    h = torch.where(total.squeeze(-1) > 0, h.clamp(0, 1), 1.0)
    h = torch.where((s > 0).sum(-1) == 1, 0.0, h)
    return torch.where((s == peak).all(-1), 1.0, h)


def quantize_entropy(h, bits):
    """Return the reconstructed scalar, or None when feedback is disabled."""
    if bits in (0, None):
        return None
    if bits in ("inf", "continuous", math.inf):
        return h.clamp(0, 1)
    if bits not in (1, 2, 3):
        raise ValueError(bits)
    levels = 2**bits
    q = (h * levels).floor().clamp(0, levels - 1)
    return (q + 0.5) / levels


def gray_encode(q):
    return q ^ (q >> 1)


def gray_decode(g):
    q = g
    for shift in (1, 2, 4, 8, 16, 32):
        q = q ^ (q >> shift)
    return q


def corrupt_quantized_entropy(q, bits, ber, generator=None):
    """Flip independent Gray bits. Return both decoded indices and centroids."""
    if bits not in (1, 2, 3) or not 0 <= ber <= 1:
        raise ValueError((bits, ber))
    flips = torch.rand((*q.shape, bits), device=q.device, generator=generator) < ber
    mask = (flips.long() << torch.arange(bits, device=q.device)).sum(-1)
    decoded = gray_decode(gray_encode(q.long()) ^ mask)
    return decoded, (decoded + 0.5) / (2**bits)


def entropy_prefix_weights(h_cond):
    t = ((h_cond - 0.20) / (0.60 - 0.20)).clamp(0, 1)
    w = (1 + torch.cos(math.pi * t)) / 8
    return torch.stack((w, w, w, 1 - 3 * w), -1)


def prefix_draws(prefix, h_cond):
    """Replace zero-nesting rows by four independent full-mode draws."""
    weights = entropy_prefix_weights(h_cond)
    full = weights[:, :1] == 0
    return (torch.where(full[:, :, None, None], 1., prefix),
            torch.where(full, 0.25, weights))


def random_prefix(prefix, uniforms, weak_only=False):
    """Column order is the inverse of the sampled sequence of active modes."""
    order = uniforms.argsort(2)
    if weak_only:
        order = torch.cat((torch.zeros_like(order[:, :, :1]), 1 + order), 2)
    mask = prefix.expand(len(order), -1, -1, -1)
    return mask.gather(2, order.argsort(2).expand_as(mask))
