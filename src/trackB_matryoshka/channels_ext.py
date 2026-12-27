"""Canonical B1 channels, exact waterfilling and gain-only counterfactuals."""

import torch

from l1l2_core.wave2 import physical

CHANNELS_11 = [
    ("norm", "Balanced", [1, 1, 1, 1]),
    ("norm", "Moderate", [1, 0.7, 0.35, 0.15]),
    ("norm", "Rank2", [1, 0.7, 0.03, 0.01]),
    ("norm", "Rank1", [1, 0.03, 0.01, 0.003]),
    ("fixed", "Moderate", [1, 0.5, 0.2, 0.05]),
    ("fixed", "Rank1", [1, 0.05, 0.01, 0.005]),
    ("physical", "Rayleigh", None),
    ("physical", "Kron0.7", None),
    ("physical", "Kron0.92", None),
    ("physical", "Rician", None),
    ("physical", "Keyhole", None),
]


def spectrum(channel, count, dataset_idx):
    family, kind, values = channel
    if family == "physical":
        return physical(kind, count, 245 + dataset_idx)
    s = torch.tensor(values, device="cuda", dtype=torch.float32).expand(count, 4)
    if family == "norm":
        s = s / s.square().mean(1, keepdim=True).sqrt()
    return s


def waterfill_exact(s, n0, total_power=4.0):
    """Solve over the mode axis of (...,4) or (...,4,1), including singular links."""
    gains = s.squeeze(-1) if s.shape[-1] == 1 else s
    noise = torch.as_tensor(n0, device=s.device, dtype=torch.float64)
    if noise.ndim and noise.numel() == gains.numel() // 4:
        noise = noise.reshape(*gains.shape[:-1], 1)
    ordered, indices = gains.double().sort(descending=True)
    floors = torch.where(ordered > 0, noise / ordered.square(), torch.inf)
    # Subtract the best floor before solving to avoid losing small power budgets.
    offset = torch.where(ordered[..., :1] > 0, floors[..., :1], 0.)
    floors = floors - offset
    k = torch.arange(1, 5, device=s.device)
    levels = (total_power + floors.cumsum(-1)) / k
    active = (levels > floors).sum(-1, keepdim=True)
    level = levels.gather(-1, (active - 1).clamp_min(0))
    p = torch.where(active > 0, (level - floors).clamp_min(0), total_power / 4)
    dtype = torch.float64 if s.dtype == torch.float64 else torch.float32
    return p.scatter(-1, indices, p).reshape_as(s).to(dtype)


def observe(z, gain, n0, noise):
    den = gain.square() + n0
    return (gain * z + n0**0.5 * noise) * gain / den, gain.square() / den


def weak_derangement(count, device, generator):
    """Equiprobable 3-cycles of the weak modes, with the strongest fixed."""
    shifts = torch.randint(1, 3, (count, 1), device=device, generator=generator)
    weak = 1 + (torch.arange(3, device=device) + shifts) % 3
    return torch.cat((torch.zeros_like(shifts), weak), 1).unsqueeze(-1)


def aged_channels(kind, count, seed, rho):
    """Return H_fb/2 and H_tx/2 with a common innovation for every rho."""
    from l1l2_core.channels import cn, mimo

    gen = torch.Generator(device="cuda").manual_seed(seed)
    scale = (1 - rho**2)**0.5
    if kind == "Keyhole":
        a = cn((count, 4, 1), "cuda", gen)
        b = cn((count, 1, 4), "cuda", gen)
        tx_a = rho * a + scale * cn(a.shape, "cuda", gen)
        tx_b = rho * b + scale * cn(b.shape, "cuda", gen)
        return (a @ b) / 2, (tx_a @ tx_b) / 2
    corr = float(kind[4:]) if kind.startswith("Kron") else 0.
    k = 10 if kind == "Rician" else 0
    fb = mimo(count, rx=corr, tx=corr, k=k, generator=gen)
    if rho == 1:
        return fb / 2, fb / 2
    # Fixed Kronecker roots commute with AR(1). Evolve only the diffuse term.
    innovation = mimo(count, rx=corr, tx=corr, generator=gen)
    los = (k / (1 + k))**0.5
    tx = los + rho * (fb - los) + scale * innovation / (1 + k)**0.5
    return fb / 2, tx / 2


def matrix_lmmse(z, g, n0, noise):
    """Use the true effective channel G = H_tx V_fb, even on singular links."""
    g = g.cdouble()
    eye = torch.eye(4, device=g.device, dtype=g.dtype)
    w = torch.linalg.solve(g @ g.mH + n0 * eye, g).mH
    y = g @ z.cdouble() + n0**0.5 * noise.cdouble()
    r = (w @ g).diagonal(dim1=-2, dim2=-1).real.clamp(0, 1)
    return (w @ y).to(z.dtype), r[..., None].to(z.real.dtype)


def pilot_estimate(h, nmse, generator):
    from l1l2_core.channels import cn

    return h + (nmse / 4)**0.5 * cn(h.shape, h.device, generator)


def pilot_observe(z, projected, s_hat, n0, nmse, projected_noise):
    """Projected true channel U_hat^H H V_hat includes all off-diagonal leakage."""
    y = projected.cdouble() @ z.cdouble() + n0**0.5 * projected_noise.cdouble()
    den = s_hat.square() + n0 + nmse
    return (y * s_hat / den).to(z.dtype), (s_hat.square() / den).to(z.real.dtype)
