"""Shared latent endpoints and full-image constant-alpha calibration costs."""
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from l1l2_core.ddim import Restore
from l1l2_core.metrics import Evaluator
from l1l2_core.models import FrozenVAE, pack, unpack

from . import DOMAINS, load_pt, save_npz, save_pt
from .channels import CHANNEL_SEEDS, transmit
from .datasets import split


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(48, 48, 3, padding=1, groups=2)

    def forward(self, x):
        return x + F.silu(self.conv(x))


class LatentFidelityNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(5, 48, 3, padding=1), nn.SiLU(),
                                 *[Residual() for _ in range(3)], nn.Conv2d(48, 4, 3, padding=1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, w, log_sinr):
        log_sinr = F.interpolate(log_sinr, size=w.shape[-2:])
        return w + self.net(torch.cat((w, log_sinr), 1))


def decode(vae, z):
    return vae.decode(pack(z), None, z.shape[-1] * 8)


def blend(vae, batch, domain, alpha):
    if domain == DOMAINS[0]:
        return torch.lerp(batch["mu"], batch["g"], alpha)
    assert domain == DOMAINS[1]
    return decode(vae, torch.lerp(batch["fid"], batch["gen"], alpha))


def initial_state(w, obs, alpha, at, noise, variance=None):
    # SD receives scaled latents directly. The channel contributes at*variance
    # in those units, not at/SINR unless the empirical prior variance is one.
    if variance is None:
        variance = (1-alpha)/alpha
    innovation = (1-at-at*variance).clamp_min(0).sqrt()
    clean = at.sqrt() * w / alpha + innovation * noise
    return torch.where(alpha > at, clean, obs * alpha.sqrt())


@torch.no_grad()
def noise_matched(ddim, obs, variance, w, scale, seed):
    alpha = (1 / (1 + 2 * variance / scale**2)).clamp(1e-4, 0.999)
    q = alpha.flatten(1).quantile(0.20, dim=1)
    t0 = (ddim.alphas[None] - q[:, None]).abs().argmin(1).clamp(80, 680)
    gen = torch.Generator(device=w.device).manual_seed(seed)
    noise = torch.randn(w.shape, device=w.device, generator=gen)
    state = initial_state(w, obs, alpha, ddim.alphas[t0, None, None, None], noise, variance)
    for k in range(4):
        t = (t0 * (4 - k) / 4).round().long()
        at = ddim.alphas[t, None, None, None]
        eps = ddim.net(state.half(), t, encoder_hidden_states=ddim.empty.expand(len(t), -1, -1))
        pred = (state - (1 - at).sqrt() * eps.sample.float()) / at.sqrt()
        tau2 = (1 - at) / at * (0.35 if k == 3 else 1.)
        pred = torch.lerp(pred, obs, tau2 / (tau2 + variance))
        if k < 3:
            direction = (state - at.sqrt() * pred) / (1 - at).sqrt()
            an = ddim.alphas[(t0 * (3 - k) / 4).round().long(), None, None, None]
            state = an.sqrt() * pred + (1 - an).sqrt() * direction
    return pred, t0


def minibatch(data, idx, keys=None):
    # Cache decoder RGB in its native signed FP16 range. Mapping to [0,1]
    # before half conversion would lose a bit at the shared endpoints.
    result = {}
    for k in (data if keys is None else keys):
        v = data[k][idx].cuda()
        signed = v.dtype == torch.float16 and k in ("mu", "g")
        result[k] = v.float()*0.5+0.5 if signed else v.float()
    return result


def stream(data, bs=4):
    for start in range(0, len(data["x"]), bs):
        yield minibatch(data, slice(start, start+bs))


def concatenate(parts):
    return {k: torch.cat([part[k] for part in parts]) for k in parts[0]}


def lpips(ev, x, y, spatial=False):
    ev.lp.spatial = spatial
    try:
        with torch.autocast("cuda", dtype=torch.float16):
            return ev.lp(x, y, normalize=True).float()
    finally:
        ev.lp.spatial = False


def patch_scores(ev, x, y):
    mse = (x - y).square().mean(1, keepdim=True)
    return F.avg_pool2d(torch.cat((mse, lpips(ev, x, y, True)), 1), 32)


@torch.no_grad()
def grid_costs(vae, ev, batch, domain, intervals, *, scalar=True):
    # Spatial maps drive only the patch surrogate. Scalar calibration uses
    # the LPIPS network's real spatial=False layer reductions.
    x = batch["x"]
    local, global_scores = [], []
    chunk = max(1, (16 if x.shape[-1] == 256 else 4) // len(x))
    keys = ("mu", "g") if domain == DOMAINS[0] else ("fid", "gen")
    # Keep the alpha dimension outermost until scoring. The last chunk
    # can be shorter when the grid includes both endpoints.
    grid = torch.linspace(0, 1, intervals + 1, device=x.device)
    for levels in grid.split(chunk):
        n = len(levels)
        source = {k: batch[k].repeat(n, 1, 1, 1) for k in keys}
        ref = x.repeat(n, 1, 1, 1)
        alpha = levels.repeat_interleave(len(x)).view(-1, 1, 1, 1)
        y = blend(vae, source, domain, alpha)
        local.append(patch_scores(ev, ref, y).unflatten(0, (n, len(x))))
        if scalar:
            mse = (ref - y).square().mean((1, 2, 3))
            score = torch.stack((mse, lpips(ev, ref, y).flatten()), 1)
            global_scores.append(score.view(n, len(x), 2))
    maps = torch.cat(local).transpose(0, 1)
    totals = torch.cat(global_scores).transpose(0, 1) if scalar else None
    return maps, totals


class Engine:
    """Keep the frozen networks resident and materialize one CPU split at a time."""
    def __init__(self, run, train=False):
        self.run = run
        self.vae = FrozenVAE()
        self.ev = Evaluator()
        self.ddim = Restore()
        self.model = LatentFidelityNet().cuda()
        path = run.checkpoint("latent_fidelity")
        if not path.exists():
            if not train:
                raise FileNotFoundError(f"Run Study C1 first: {path}")
            self.fit(path)
            torch.cuda.empty_cache()
        state = load_pt(path)
        self.model.load_state_dict(state["weights"])
        self.model.eval().requires_grad_(False)
        self.calibration = state["calibration"]
        self.scale = self.calibration["scale"]
        strength = run.cache("strength", "npz")
        if not strength.exists():
            if not train:
                raise FileNotFoundError(strength)
            self.calibrate(strength)
        with np.load(strength) as fit:
            self.deep, self.weak, self.clean = fit["selected"].tolist()
        self.calibration.update(strength_file=strength.name, deep=self.deep, weak=self.weak,
                                clean=self.clean, knots_db=[-6, 3, 12])
        print("calibration", self.calibration, flush=True)

    @torch.no_grad()
    def calibrate(self, path):
        """Fit three residual strengths exclusively on the fidelity calibration split."""
        x, z, _ = self.source("coco_fit240")
        grid = [0., 0.2, 0.35, 0.45, 0.5, 0.6, 0.65, 0.8, 1.]
        totals, sizes = [], []
        for i in range(0, len(x), 4):
            seed = CHANNEL_SEEDS["calibration"] + i
            w, obs, var, _, link, _ = transmit(z[i:i+4].cuda(), self.scale, seed)
            raw, _ = noise_matched(self.ddim, obs, var, w, self.scale, 50000+seed)
            snr = link.sinr[..., 0]
            # Split the weak tail at -3 dB. The reported weak population
            # always includes both bins and uses the final spatial blend.
            deep = snr <= 10**(-0.3)
            masks = torch.stack([deep, (~deep) & (snr <= 10**0.3), snr >= 10**1.2], 1)
            costs = []
            for a in grid:
                y = decode(self.vae, torch.lerp(w, raw, a))
                score = patch_scores(self.ev, x[i:i+4].cuda(), y)
                costs.append(torch.einsum("bchw,brhw->brc", score.double(), masks.double()))
            totals.append(torch.stack(costs, 1).cpu())
            sizes.append(masks.sum((-2,-1)).cpu())
        sums, counts = torch.cat(totals).numpy(), torch.cat(sizes).numpy()
        values = sums.sum(0)/counts.sum(0)[None,:,None]
        # Constrain clean distortion to at most the unmodified LMMSE level.
        clean = np.where(values[:,2,0] <= values[0,2,0], values[:,2,1], np.inf)
        selected = [grid[values[:,i,1].argmin()] for i in (0, 1)] + [grid[clean.argmin()]]
        save_npz(path, grid=grid, sums=sums, counts=counts, selected=selected)

    @torch.no_grad()
    def source(self, name):
        path = self.run.cache(name + "_source")
        if not path.exists():
            x, names = split(name, self.run.smoke)
            z = torch.cat([self.vae.encode(b.cuda()).cpu() for b in x.split(4)])
            save_pt(path, (x, z, names))
            return x, z, names
        return load_pt(path)

    def fit(self, path):
        x, z, _ = self.source("coco_fit240")
        scale = z.abs().square().mean(1).sqrt().mean().item()
        raw = unpack(z, 32, 32)
        steps = 10 if self.run.smoke else 500
        cal = dict(scale=scale, std=raw.std().item(), second_moment=raw.square().mean().item(),
                   prior_variance=scale**2/2, vae_scale=float(self.vae.scale), n=len(x), steps=steps,
                   params=sum(p.numel() for p in self.model.parameters()))
        opt = torch.optim.AdamW(self.model.parameters(), lr=1.5e-3)
        scaler = torch.amp.GradScaler("cuda", init_scale=256.)
        rng = torch.Generator().manual_seed(310)
        for step in range(steps):
            idx = torch.randint(len(x), (4,), generator=rng)
            w, _, _, csi, *_ = transmit(z[idx].cuda(), scale, CHANNEL_SEEDS["fidelity"]+step)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                y = decode(self.vae, self.model(w, csi[:, -1:]))
                loss = F.mse_loss(y, x[idx].cuda())
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if step in (0, steps-1):
                cal[f"mse_step_{step}"] = loss.item()
        save_pt(path, dict(weights=self.model.state_dict(), calibration=cal))

    @torch.no_grad()
    def endpoints(self, name, key, seed, mode="ofdm_inhomog", probe=False, **settings):
        path = self.run.cache(key + "_endpoints")
        if path.exists():
            return load_pt(path)
        x, z, _ = self.source(name)
        train = name == "coco_train800"
        parts = []
        for start in range(0, len(x), 4):
            sl = slice(start, start+4)
            w, obs, var, csi, link, diag = transmit(z[sl].cuda(), self.scale, seed+start,
                                                   mode, **settings)
            fid = self.model(w, csi[:, -1:])
            gen, t0 = noise_matched(self.ddim, obs, var, w, self.scale, seed+50000+start)
            offset = (csi[:, -1:] * (10/math.log(10)) - 3)/9
            strength = (self.weak + (self.clean-self.weak)*offset.clamp(0, 1)
                        + (self.deep-self.weak)*(-offset).clamp(0, 1))
            strength = F.interpolate(strength, scale_factor=4, mode="bilinear", align_corners=False)
            gen = torch.lerp(w, gen, strength)
            if train:
                fid, gen = fid.half().float(), gen.half().float()
            part = dict(fid=fid, gen=gen, mu=decode(self.vae, fid), g=decode(self.vae, gen))
            if probe:
                fix = 0.65*w + 0.35*self.ddim(obs, var, consistent=False)
                part.update(fix=fix, g_fix=decode(self.vae, fix))
            if train:
                for k in ("mu", "g"):
                    part[k] = 2*part[k] - 1
                part = {k: t.half() for k, t in part.items()}
            else:
                part.update(t0=t0, diag=diag, sinr=link.sinr, gain=link.a.abs().square(),
                            n0=link.n0, err=link.err,
                            phase=(link.h * link.a.conj()).angle(),
                            amplitude=link.h.abs()/link.a.abs())
            part.update(csi=csi, x=x[sl].half() if train else x[sl])
            parts.append({k: v.cpu() for k, v in part.items()})
        result = concatenate(parts)
        save_pt(path, result)
        return result
