"""Unit-power complex Gaussian channels. The last axis holds coherence symbols."""

import math

import torch


def cn(shape, device, generator=None):
    return torch.randn(shape, device=device, generator=generator, dtype=torch.complex64)


def pilot_csi(shape, error, rho=0.0, device="cuda", generator=None):
    """Independent estimates, equicorrelated errors along the penultimate axis."""
    if not 0 <= rho <= 1:
        raise ValueError(rho)
    a = cn(shape, device, generator)
    e = cn(shape, device, generator)
    if rho:
        common = cn((*shape[:-2], 1, shape[-1]), device, generator)
        e = math.sqrt(1 - rho) * e + math.sqrt(rho) * common
    sqrt = torch.sqrt if torch.is_tensor(error) else math.sqrt
    return a * sqrt(1 - error), e * sqrt(error)


def block_rayleigh(z, n0, error, rho=0.0, generator=None):
    a, e = pilot_csi((*z.shape[:-1], 1), error, rho, z.device, generator)
    noise = cn(z.shape, z.device, generator) * (n0**0.5)
    return (a + e) * z + noise, a, e


def equalize(y, a, n0, error):
    den = a.abs().square() + n0 + error
    return y * a.conj() / den, a.abs().square() / den


def mimo(batch, nr=4, nt=4, rx=0.0, tx=0.0, k=0.0, los=None, device="cuda", generator=None):
    """Exponential Kronecker diffuse component and unit-RMS specular array."""

    def root(n, r):
        i = torch.arange(n, device=device)
        c = r ** (i[:, None] - i).abs().float()
        d, u = torch.linalg.eigh(c)
        return ((u * d.clamp_min(0).sqrt()) @ u.T).to(torch.complex64)

    h = root(nr, rx) @ cn((batch, nr, nt), device, generator) @ root(nt, tx)
    if los is None:
        los = torch.ones_like(h)
    return (h + math.sqrt(k) * los) / math.sqrt(1 + k)


def svd_link(h, symbols, n0, power=1.0, estimate=None, generator=None):
    """Symbols [batch, streams, uses]. Returns projected observations and true mixing."""
    u, s, vh = torch.linalg.svd(h if estimate is None else estimate, full_matrices=False)
    x = vh.mH @ (symbols * power**0.5)
    y = h @ x
    y = y + cn(y.shape, h.device, generator) * n0**0.5
    return u.mH @ y, s, u.mH @ h @ vh.mH
