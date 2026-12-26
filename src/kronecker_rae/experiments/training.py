"""Training objectives and validation checkpoint selection for rectangular supports."""
import time

import numpy as np
import torch

from ..bridge import (
    ConditionalCovAlignDiT, AnisotropicBridgeCovAlignDiT, posterior_endpoint,
    sample_anisotropic_posterior_bridge, sample_conditional_covalign_flow,
)
from ..env import ISOTROPIC, RECTANGULAR
from ..lmmse import Slot, rayleigh
from ..models import adapter_state, rae_decode_batches
from .common import SEED

FLOW_GRIDS = (
    (4, 128), (8, 32), (16, 8), (8, 64), (16, 16), (8, 128),
    (16, 32), (8, 256), (16, 64), (16, 128), (16, 192),
)
BRIDGE_GRIDS = ((4, 128), (8, 64), (16, 32), (16, 64), (16, 128), (16, 64), (16, 128))


def bridge_objective(net, kron, y, coeff, rx):
    """Match the clean residual in uncertain coordinates with a variance floor."""
    ym, sm, gamma, rel, meta = rx
    prior = posterior_endpoint(kron, ym, gamma, tau_noise=.85)
    t = y.new_empty(len(y)).uniform_(.1, 1.)
    xt = torch.lerp(y, prior, t[:, None, None])
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=y.is_cuda):
        delta = net.predict_delta_y0(xt, t, ym, rel, meta).float()
    residual = kron.to_kronecker(delta)
    missing = 1 - gamma
    error = residual - (coeff - sm)
    loss = (missing * error.square() / kron.prior_var_3d.clamp_min(.05)).sum()
    loss = loss / missing.sum().clamp_min(1.)
    projected = kron.from_kronecker(sm[:8] + missing[:8] * residual[:8])
    return loss, projected


def flow_objective(net, kron, y, rx, paired):
    """Isotropic velocity matching with extra weight on missing coefficients."""
    ym, sm, gamma, rel, meta = rx
    t = torch.randn(len(y), device=y.device).sigmoid().clamp(.04, .99)
    if paired:
        t[:6].uniform_(.15, .80)
    eps = torch.randn_like(y)
    xt = torch.lerp(y, eps, t[:, None, None])
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=y.is_cuda):
        velocity = net(xt, t, ym, rel, meta).float()
    error = velocity - (eps - y)
    missing = 1 - gamma
    loss = (missing * kron.to_kronecker(error).square()).sum() / missing.sum().clamp_min(1.)
    pred = xt[:6] - t[:6, None, None] * velocity[:6]
    return loss + .15 * error.square().mean(), kron.project_consistent(pred, sm[:6], gamma[:6])


def image_loss(m, projected, target, *, backprop=False, isotropic=False):
    """The first two runs log a detached term. Train10K differentiates the affine inverse."""
    projected = projected.clamp(-5, 5)
    z = projected @ m.w.W_inv.T + m.w.mu if backprop else m.w.inverse(projected)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=projected.is_cuda):
        rec = m.rae.decode(z).float().clamp(0, 1)
    if backprop and not rec.requires_grad:
        raise RuntimeError("Detached staircase perceptual loss")
    lp = m.ev.lpips_fn(2*rec - 1, 2*target - 1).mean()
    l1 = (rec - target).abs().mean()
    return .32*lp + .12*l1 if isotropic else .85*lp + .20*l1


@torch.no_grad()
def validate(m, grids, net, isotropic):
    if net is not None:
        net.eval()
    lpips, psnr = {}, []
    for b in (2048, 8192, 16384):
        snr = 8 if isotropic and b == 16384 else 4
        y = m.val.y[:32]
        a = m.kron.allocate(*grids[b])
        rx, _ = rayleigh(a, m.kron.to_kronecker(y), Slot(y, b, snr, 555), snr)
        if net is None:
            output = rx[0]
        elif isotropic:
            output = sample_conditional_covalign_flow(net, m.kron, *rx, seed=777)
        else:
            output = sample_anisotropic_posterior_bridge(net, m.kron, *rx, seed=777)
        rec = rae_decode_batches(m.rae, m.w.inverse(output), bs=32)
        scores = m.ev.evaluate_batch(m.val.x[:32], rec, m.val.dino[:32])
        lpips[b] = float(scores["lpips"].mean())
        psnr.append(float(scores["psnr"].mean()))
    return lpips, float(np.mean(psnr))


def train(m, bank, rgb, grids, *, isotropic):
    net = ConditionalCovAlignDiT(m.dit)
    if isotropic:
        steps, lr, lr_min, configs = 1800, 2.2e-4, 1.5e-5, FLOW_GRIDS
        every, n_rgb, n_main, n_full = 3, 6, 48, 64
    else:
        net = AnisotropicBridgeCovAlignDiT(net)
        steps, lr, lr_min, configs = 1200, 2.5e-4, 2e-5, BRIDGE_GRIDS
        every, n_rgb, n_main, n_full = 2, 8, 40, 56
    params = net.trainable_parameters()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4, betas=(.9, .95))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr_min)
    rng = np.random.default_rng(SEED if isotropic else SEED + 1)
    baseline, _ = validate(m, grids, None if isotropic else net, isotropic)
    best, history, start = float("inf"), [], time.monotonic()
    for step in range(1, steps + 1):
        net.train()
        a = m.kron.allocate(*configs[rng.integers(len(configs))])
        paired = step % every == 0
        if paired:
            if isotropic:
                main = rng.integers(len(bank), size=n_main)
                subset = rng.integers(len(rgb), size=n_rgb)
            else:
                subset = rng.integers(len(rgb), size=n_rgb)
                main = rng.integers(len(bank), size=n_main)
            ids = np.concatenate((subset, main))
        else:
            ids = rng.integers(len(bank), size=n_full)
        y = bank[ids].to(m.dev, dtype=torch.float32)
        snr = y.new_empty(len(y)).uniform_(-1, 13) if isotropic else y.new_empty(len(y)).uniform_(0, 12)
        coeff = m.kron.to_kronecker(y)
        rx, _ = rayleigh(a, coeff, Slot(y, a.b, 0, None), snr)
        if isotropic:
            loss, projected = flow_objective(net, m.kron, y, rx, paired)
        else:
            loss, projected = bridge_objective(net, m.kron, y, coeff, rx)
        if paired:
            target = rgb[subset].to(m.dev, dtype=torch.float32)
            loss = loss + image_loss(m, projected, target, isotropic=isotropic)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        if step % (450 if isotropic else 400) == 0:
            scores, psnr = validate(m, grids, net, isotropic)
            score = float(np.mean(list(scores.values())))
            history.append(dict(step=step, loss=loss.item(), val32_lpips=score,
                                val32_psnr=psnr, elapsed_s=time.monotonic()-start))
            print(f"Step {step}/{steps}  Val32 LPIPS {score:.4f}", flush=True)
            if not np.isfinite(score):
                raise ValueError("Invalid validation score")
            if score < best:
                best, state = score, adapter_state(net)
    net.load_state_dict(state, strict=False)
    torch.save(state, ISOTROPIC if isotropic else RECTANGULAR)
    return net.eval(), history, baseline, best
