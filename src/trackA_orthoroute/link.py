"""Physical complex MIMO with estimated singular vectors and offline receiver gains."""

import math
from typing import NamedTuple

import torch

from l1l2_core.channels import cn, mimo


def mmse_waterfill(s_hat, lam, n_eff, total_power=None):
    """Minimize sum lam*n/(n+s^2*p) via cancellation-free shifted KKT breakpoints."""
    batch, m = s_hat.shape
    power = float(m if total_power is None else total_power)
    s = s_hat.double()
    prior = lam.double().expand_as(s)
    valid = (s > 0) & (prior > 0)
    gain = torch.where(valid, s, 1.0)
    a = torch.where(valid, prior.sqrt() / gain, 0.0)
    theta = torch.where(valid, (n_eff / gain) / prior.clamp_min(1e-300).sqrt(), torch.inf)
    order = theta.argsort(1)
    a_ord = a.gather(1, order)
    t_ord = theta.gather(1, order)
    v_ord = valid.gather(1, order)
    a_cum = a_ord.cumsum(1)
    # Incremental water-filling cost C_k = sum_{j<k} A_j * (theta_{j+1} - theta_j) >= 0.
    finite_t = torch.where(v_ord, t_ord, 0.0)
    steps = (finite_t[:, 1:] - finite_t[:, :-1]).clamp_min(0.0)
    cost = torch.zeros_like(a_ord)
    cost[:, 1:] = (a_cum[:, :-1] * torch.where(v_ord[:, 1:], steps, 0.0)).cumsum(1)
    active = v_ord & (cost < power)
    k_idx = (active.long().sum(1, keepdim=True) - 1).clamp_min(0)
    t_star = finite_t.gather(1, k_idx)
    c_star = cost.gather(1, k_idx)
    a_star = a_cum.gather(1, k_idx).clamp_min(1e-300)
    delta = (power - c_star) / a_star
    p_ord = torch.where(active, a_ord * ((t_star - finite_t).clamp_min(0.0) + delta), 0.0)
    p = torch.zeros_like(p_ord).scatter(1, order, p_ord)
    return torch.where(valid.any(1, keepdim=True), p, power / m).to(s_hat.dtype)


def mimo_channel_matrices(kind, batch, m_ant, csi_nmse_db, seed, device="cuda"):
    rho, k = {"Rayleigh": (0., 0.), "Kron0.85": (0.85, 0.), "Rician": (0., 10.)}[kind]
    gen = torch.Generator(device=device).manual_seed(seed)
    h_true = mimo(batch, m_ant, m_ant, rho, rho, k, device=device, generator=gen) / math.sqrt(m_ant)
    if csi_nmse_db is None:
        return h_true, h_true, 0.0
    eta = 10.0 ** (csi_nmse_db / 10.0)
    gen_err = torch.Generator(device=device).manual_seed(seed + 100_000)
    err = cn(h_true.shape, device, gen_err) * math.sqrt(eta / m_ant)
    return h_true, h_true + err, eta


def packet_noise(z, m, seed):
    return cn((len(z), m, z[0].numel() // (2 * m)), z.device,
              torch.Generator(device=z.device).manual_seed(seed))


class LinkResult(NamedTuple):
    obs: torch.Tensor
    w_matched: torch.Tensor
    v_mode: torch.Tensor
    p_tx: torch.Tensor
    rms_img: torch.Tensor  # Tx diagnostic only
    scale_rx: torch.Tensor


def transmit_and_receive(u, lam, e_cal_per_img, h_true, h_hat, n0, eta, w_noise,
                         policy="beta", beta=1.0):
    """Rx scale depends only on calibration, estimated channel and policy."""
    batch, m, length = u.shape
    assert length % 2 == 0 and w_noise.shape == (batch, m, length // 2)
    left, s, vh = torch.linalg.svd(h_hat, full_matrices=False)
    n_eff = n0 + eta
    if policy == "beta":
        if not 0 <= beta <= 1:
            raise ValueError(beta)
        weights = lam.pow(beta)
        p = (m * weights / weights.sum(1, keepdim=True)).expand_as(s)
    elif policy == "mmse_cal":
        p = mmse_waterfill(s, lam, n_eff)
    elif policy == "per_img_eq_blind_cal":
        p = torch.ones_like(s)
    else:
        raise ValueError(policy)

    gamma = (p / lam.clamp_min(1e-18)).sqrt()
    if policy == "per_img_eq_blind_cal":
        # Tx normalizes each positive stream directly to unit complex power.
        stream_rms = (2 * u.square().mean(2)).sqrt()
        if not (stream_rms > 0).all():
            raise ValueError("per_img_eq_blind_cal requires positive energy in every stream")
        rms_img = (2 * u.square().mean((1, 2), keepdim=True)).sqrt()
        x_real = u / stream_rms[:, :, None]
        scale_rx = (2 * e_cal_per_img.mean(1)).sqrt().mean().reshape(1, 1, 1)
    else:
        weighted = u * gamma[:, :, None]
        raw_rms = (2 * weighted.square().mean((1, 2), keepdim=True)).sqrt()
        if not (raw_rms > 0).all():
            raise ValueError("Weighted packet has zero active energy after power allocation")
        rms_img = raw_rms
        x_real = weighted / rms_img
        gains = gamma if policy == "mmse_cal" else gamma[:1]
        scale_rx = (2 * (e_cal_per_img @ (gains.square().T / m))).sqrt().mean(0)[:, None, None]

    p_tx = 2 * x_real.square().mean(2)
    symbols = torch.view_as_complex(x_real.contiguous().reshape(batch, m, length // 2, 2))
    x_ant = vh.mH @ symbols
    y_ant = h_true @ x_ant + w_noise * math.sqrt(n0)
    y_real = torch.view_as_real(left.mH @ y_ant).reshape(batch, m, length)
    gain = s * gamma
    active = (s > 0) & (p > 0) & (gain > 0)
    safe_gain = torch.where(active, gain, torch.ones_like(gain))
    obs = torch.where(
        active[:, :, None], y_real * (scale_rx / safe_gain[:, :, None]), 0.
    )
    v_mode = torch.where(active, (n_eff / safe_gain) * (scale_rx.squeeze(-1).square() /
                         (2 * safe_gain)), 1e8)
    sig = s.square() * p
    denom = sig + n_eff
    safe_denom = torch.where(denom > 0, denom, torch.ones_like(denom))
    shrink = torch.where(denom > 0, sig / safe_denom, torch.zeros_like(sig))
    matched = obs * shrink[:, :, None]
    return LinkResult(obs, matched, v_mode, p_tx, rms_img, scale_rx)
