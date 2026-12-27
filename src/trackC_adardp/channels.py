"""Block CSI experiments. Common random numbers couple all iso-SINR interventions."""
import math
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from l1l2_core.channels import cn, equalize
from l1l2_core.models import unpack

# Common draws within each evaluation family, disjoint across experiment roles.
CHANNEL_SEEDS = dict(calibration=450, fidelity=1032, train0=3000, train1=5000,
                     ofdm_inhomog=8000, mixed_iid=8500, c2=10000)

VARIANTS = ["Regime-T", "Regime-C-AmpOnly", "Regime-C-PhaseOnly", "Regime-C-Full"]
DIAGNOSTICS = ["iq_rotation_mse", "radial_mse", "phase_rms_deg", "amplitude_ratio_rmse",
               "h_power", "thermal_noise", "csi_nmse"]


@dataclass
class Link:
    a: torch.Tensor
    h: torch.Tensor
    n0: torch.Tensor
    err: torch.Tensor
    sinr: torch.Tensor
    noise_unit: torch.Tensor


def subbands(b, side, device, gen):
    # Rank a random oriented ramp with low-frequency perturbations. Quantile
    # cuts guarantee the requested fractions even on an 8x8 block lattice.
    axis = torch.linspace(-1, 1, side, device=device)
    theta = 2 * math.pi * torch.rand(b, 1, 1, device=device, generator=gen)
    field = theta.sin() * axis + theta.cos() * axis[:, None]
    warp = torch.randn(b, 1, 3, 3, device=device, generator=gen)
    field += 0.45 * F.interpolate(warp, size=side, mode="bicubic", align_corners=False)[:, 0]
    rank = (field.flatten(1).argsort().argsort().view(b, side, side, 1) + 0.5) / side**2
    idx = (rank >= 0.46).long() + (rank >= 0.73).long()
    bounds = field.new_tensor([[13, 21, -27, -18], [0, 5, -25, -16], [11, 19, -8, -4]])[idx]
    lo, hi, left, right = bounds.unbind(-1)
    snr = torch.lerp(lo, hi, torch.rand(lo.shape, device=device, generator=gen))
    nmse = torch.lerp(left, right, torch.rand(lo.shape, device=device, generator=gen))
    return 10 ** (-snr / 10), 10 ** (nmse / 10)


def draw(mode, b, side, seed, device="cpu", *, mean_sinr_db=3., err_db=-5.,
         variant="Regime-C-Full", deg=0.):
    gen = torch.Generator(device=device).manual_seed(seed)
    shape = (b, side, side, 1)
    zeta = cn(shape, device, gen)
    if mode == "mixed_iid":
        n0 = 10 ** (-torch.empty(shape, device=device).uniform_(1, 20, generator=gen) / 10)
        err = 10 ** (torch.empty(shape, device=device).uniform_(-25, -4, generator=gen) / 10)
    elif mode == "ofdm_inhomog":
        n0, err = subbands(b, side, device, gen)
    elif mode in ("natural_isosinr", "surgical_Mechanism", "phase_sweep"):
        if mode != "natural_isosinr":
            assert variant in VARIANTS
            mean_sinr_db = 3.
            err_db = -28. if mode == "surgical_Mechanism" and variant == "Regime-T" else -5.
        gamma, error = 10 ** (mean_sinr_db / 10), 10 ** (err_db / 10)
        noise = (1 - error) / gamma - error
        assert noise > 0, (mean_sinr_db, err_db)
        n0 = torch.full_like(zeta.real, noise)
        err = torch.full_like(n0, error)
    else:
        raise ValueError(mode)
    a = zeta * (1 - err).sqrt()
    h = a + cn(shape, device, gen) * err.sqrt()
    noise_unit = cn((*shape[:-1], 32), device, gen)
    if mode == "surgical_Mechanism":
        if variant == "Regime-C-AmpOnly":
            h = torch.polar(h.abs(), a.angle())
        elif variant == "Regime-C-PhaseOnly":
            h = torch.polar(a.abs(), h.angle())
    if mode == "phase_sweep":
        delta = torch.randn(shape, generator=gen, device=device) * math.radians(deg)
        h = a * torch.exp(1j * delta)
    if mode in ("ofdm_inhomog", "mixed_iid"):
        sinr = a.abs().square() / (n0 + err)
    else:
        # Evaluate the algebraic identity once, avoiding regime-specific rounding.
        sinr = gamma * zeta.abs().square()
    return Link(a, h, n0, err, sinr, noise_unit)


def natural_isosinr(*args, **kwargs):
    return draw("natural_isosinr", *args, **kwargs)


def surgical_Mechanism(*args, **kwargs):
    return draw("surgical_Mechanism", *args, **kwargs)


def phase_sweep(deg, *args, **kwargs):
    return draw("phase_sweep", *args, deg=deg, **kwargs)


def transmit(z, scale, seed, mode="ofdm_inhomog", **settings):
    """Return LMMSE codes, observations, CSI and finite-sample link diagnostics.

    The first two diagnostics average |u|² times (rho sin phase)² and
    (rho - 1)² over the image's blocks and symbols. These noiseless ZF
    mismatch measurements precede LMMSE regularization by |a|²+n0+err.
    Under Rayleigh estimation error E[1/|a|²] diverges. Radial sample
    averages for amplitude-only and full errors can be dominated by fades.
    For pure rotations rho=1 and the mixing term is bounded by max |u|².
    """
    b, length = z.shape
    side = math.isqrt(length // 32)
    blocks = z.view(b, side, 4, side, 4, 2).transpose(2, 3).reshape(b, side, side, 32)
    u = blocks / z.abs().square().mean(1).sqrt()[:, None, None, None]
    link = draw(mode, b, side, seed, z.device, **settings)
    a, h, n0, err, sinr = link.a, link.h, link.n0, link.err, link.sinr
    y = h * u + link.noise_unit * n0.sqrt()
    w, _ = equalize(y, a, n0, err)

    def raster(t):
        flat = t.view(b, side, side, 4, 4, 2).transpose(2, 3).reshape(b, -1)
        return unpack(flat, side*4, side*4)

    var = F.interpolate((scale**2 / 2 / sinr).movedim(-1, 1), scale_factor=4)
    csi = torch.cat((a.abs().square(), n0, err, sinr), -1).clamp_min(1e-8).log().movedim(-1, 1)
    # Decompose noiseless CSI mismatch (h/a - 1)u into the tangential
    # I/Q mixing term and the pure change in radius, before thermal noise.
    ratio, phase = h.abs() / a.abs(), (h * a.conj()).angle()
    power = u.abs().square()
    avg = lambda x: x.flatten(1).mean(1)
    diag = torch.stack([avg(power * (ratio * phase.sin()).square()),
                        avg(power * (ratio - 1).square()),
                        avg(phase.square()).sqrt().rad2deg(), avg((ratio - 1).square()).sqrt(),
                        avg(h.abs().square()), avg(n0), avg(err)], 1)
    return raster(w) * scale, raster(y / a * scale), var, csi, link, diag
