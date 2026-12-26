"""Numerical Bayes fusion of pilot CSI and block RMS, no true CSI at Rx."""

import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import ive


def energy_kernel(length, n0, device="cuda"):
    """p(observed RMS | noiseless RMS). Drop factors independent of the input.
    The scaled sum of squares is noncentral chi-square with 2L real DoF.
    """
    r = (np.arange(1000) + 0.5) * 0.005
    v, u = r[:, None], r[None, :]
    k = 2 * length * v * u / n0
    logp = (
        np.log(ive(length - 1, k).clip(min=1e-300))
        - length * (u - v) ** 2 / n0
        - (length - 1) * np.log(u)
    )
    likelihood = np.exp(logp - logp.max(1, keepdims=True))
    return torch.as_tensor(r, device=device), torch.as_tensor(likelihood, device=device)


def prior_logenergy(z, length):
    q = z.view(len(z), -1, length).abs().square().mean(-1).clamp_min(1e-10)
    return {"mu": q.log().mean().item(), "sd": q.log().std().item(), "variance": q.var().item()}


def marginalize(kernel, prior):
    r, lik = kernel
    # u = r * sqrt(Q), log Q fitted exclusively on COCO train.
    u = r[:, None]
    p = torch.exp(-0.5 * ((2 * (u / r).log() - prior["mu"]) / prior["sd"]) ** 2) / u
    return r, lik @ (p * 0.005 * (2 / prior["sd"]) / (2 * np.pi) ** 0.5)


def posterior(kernel, error):
    """Posterior E[h] projected on pilot phase and E[|h|^2] on an RMS grid."""
    r, lik = kernel
    a = r[:, None]
    t = 2 * a * r / error
    rice = r * torch.special.i0e(t) * torch.exp(-(a - r).square() / error)
    h = r * torch.special.i1e(t) / torch.special.i0e(t)
    weights = torch.stack((rice, rice * h, rice * r.square())) @ lik.T
    return (weights[1:] / weights[0].clamp_min(1e-300)).float()[None]


def fused(y, a, n0, table):
    coords = torch.cat((y.abs().square().mean(-1, keepdim=True).sqrt(), a.abs()), -1)
    moments = F.grid_sample(
        table, coords[None] * 0.4 - 1, mode="bilinear", padding_mode="border", align_corners=False
    )[0]
    amp, g = moments.unbind(0)
    h = a / a.abs().clamp_min(1e-10) * amp.unsqueeze(-1)
    g = g.unsqueeze(-1)
    return y * h.conj() / (g + n0), h.abs().square() / (g + n0), g
