"""Spatial fidelity/perception gating. Readout grids are fixed before test evaluation."""

import json
import math
import sys

import torch
import torch.nn.functional as F
from torch import nn

from l1l2_core.channels import cn, equalize
from l1l2_core.ddim import Restore
from l1l2_core.metrics import Evaluator
from l1l2_core.models import pack, unpack
from l1l2_core.wave import (
    CACHE,
    CKPT,
    OUT,
    encode,
    images,
    load_model,
    log,
    references,
    save,
    setup,
)
from l1l2_core.wave2 import finish, record

LAM = [0.0, 0.05, 0.15, 0.35, 0.75, 1.5, 3.0]
NAMES = [
    "Endpoint-Fidelity",
    "Endpoint-Generative",
    "Global-Interp",
    "ImageOnly-Gate",
    "ChannelOnly-Gate",
    "EffSINR-FusionGate",
    "AdaRDP-FullGate",
    "Oracle-PatchAlpha",
]
FILE = "exp3_ada_rdp.json"
GRID = 20
PROJECTED = "--projected" in sys.argv
PREFIX = "e3p" if PROJECTED else "e3"


def map_channel(z, side, scale, seed, gdb=None, error=None):
    """Patch channel. Iso-SINR is conditional on pilot magnitude, not a Rayleigh average."""
    b = len(z)
    gen = torch.Generator(device=z.device).manual_seed(seed)
    u = z.view(b, side, 4, side, 4, 2).transpose(2, 3).reshape(b, side, side, 32)
    rms = z.abs().square().mean(1).sqrt()[:, None, None, None]
    shape = (b, side, side, 1)
    a = cn(shape, z.device, gen)
    if gdb is None:
        n0 = 10 ** (-torch.empty(shape, device=z.device).uniform_(1, 20, generator=gen) / 10)
        err = 10 ** (torch.empty(shape, device=z.device).uniform_(-25, -4, generator=gen) / 10)
        a = a * (1 - err).sqrt()
    else:
        gamma = 10 ** (gdb / 10)
        err = torch.full_like(a.real, error)
        n0 = torch.full_like(err, (1 - error) / gamma - error if error == 0.001 else 0.003)
        a = a / a.abs() * ((n0 + err) * gamma).sqrt()
    y = (a + cn(shape, z.device, gen) * err.sqrt()) * (u / rms) + cn(
        u.shape, z.device, gen
    ) * n0.sqrt()
    w, _r = equalize(y, a, n0, err)
    g = a.abs().square()
    sinr = g / (n0 + err)
    if gdb is not None:
        torch.testing.assert_close(10 * sinr.log10(), torch.full_like(g, gdb), atol=1e-5, rtol=0)

    def flatten(t):
        return t.view(b, side, side, 4, 4, 2).transpose(2, 3).reshape(b, -1)

    obs = flatten(y / a * scale)
    var = (scale**2 / 2 / sinr).permute(0, 3, 1, 2).repeat_interleave(4, 2).repeat_interleave(4, 3)
    features = torch.cat((g, n0, err, sinr), -1).clamp_min(1e-8).log().permute(0, 3, 1, 2)
    return flatten(w) * scale, unpack(obs, 4 * side, 4 * side), var, features


class Fidelity(nn.Module):
    """Low-capacity MSE estimator on top of the latent LMMSE reconstruction."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.PixelUnshuffle(4),
            nn.Conv2d(48, 48, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(48, 48, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(48, 48, 3, padding=1),
            nn.PixelShuffle(4),
        )

    def forward(self, x):
        return (x + self.net(x)).clamp(0, 1)


def fit_fidelity(vae, x, z, scale):
    torch.manual_seed(310)
    model = Fidelity().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    # Independent channel draws for fitting the fidelity residual and gate calibration.
    with torch.no_grad():
        w, *_ = map_channel(z, 8, scale, 1032)
        y = torch.cat([vae.decode(b, None, 256) for b in w.split(8)])
    for i in range(600):
        idx = torch.randint(len(x), (16,), device=x.device)
        loss = F.mse_loss(model(y[idx]), x[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    torch.save(model.state_dict(), CKPT / "rdp_fidelity.pt")
    return model.eval().requires_grad_(False)


def pooled(x):
    return F.avg_pool2d(x, 32)


def features(mu, g, ch):
    def image_stats(x):
        k = x.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 8
        edges = F.conv2d(x.mean(1, keepdim=True), torch.stack((k, k.T))[:, None], padding=1)
        return [pooled(x), pooled(x.square()), pooled(edges.abs())]

    return torch.cat(
        [*image_stats(mu), *image_stats(g), pooled((mu - g).square().mean(1, keepdim=True)), ch], 1
    )


@torch.no_grad()
def endpoints(vae, ddim, model, x, z, scale, seed, gdb=None, error=None):
    size = x.shape[-1]
    w, obs, v, ch = map_channel(z, size // 32, scale, seed, gdb, error)
    mus, gs = [], []
    for i in range(0, len(x), 8):
        sl = slice(i, i + 8)
        mus.append(model(vae.decode(w[sl], None, size)))
        code = ddim(obs[sl], v[sl])
        if PROJECTED:
            code = 0.35 * code + 0.65 * unpack(w[sl], size // 8, size // 8)
        gs.append(vae.decode(pack(code), None, size))
    mu, g = torch.cat(mus), torch.cat(gs)
    return mu, g, features(mu, g, ch)


@torch.no_grad()
def costs(ev, x, mu, g):
    # Spatial AlexNet LPIPS maps evaluated in context on constant-alpha images.
    # Oracle is an exact grid minimum of this separable surrogate only.
    all_cost = []
    ev.lp.spatial = True
    for a in torch.linspace(0, 1, GRID + 1, device=x.device):
        y = mu + a * (g - mu)
        ms = pooled((y - x).square().mean(1, keepdim=True))
        with torch.autocast("cuda", dtype=torch.float16):
            lp = torch.cat(
                [
                    pooled(ev.lp(a0, b0, normalize=True).float())
                    for a0, b0 in zip(x.split(8), y.split(8))
                ]
            )
        all_cost.append(torch.cat((ms, lp), 1))
    ev.lp.spatial = False
    return torch.stack(all_cost, 1)


def mask_features(f, kind):
    u = f.clone()
    if kind == 3:
        u[:, -4:] = 0
    if kind == 4:
        u[:, :-4] = 0
    if kind == 5:
        u[:, -4:-1] = 0
    return u


class Gate(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Conv2d(n, 48, 1), nn.SiLU(), nn.Conv2d(48, 48, 1), nn.SiLU(), nn.Conv2d(48, 2, 1)
        )

    def forward(self, f, lambdas):
        b, q = F.softplus(self.fc(f)).chunk(2, dim=1)
        q = q * 0.01
        b = b * 0.06
        return (lambdas * b / (2 * q + 1e-8)).clamp(0, 1), q


def fit_gates(f, c):
    mean = f.mean((0, 2, 3), keepdim=True)
    sd = f.std((0, 2, 3), keepdim=True).clamp_min(1e-5)
    lam = f.new_tensor(LAM)[None, :, None, None]
    objective = c[:, None, :, 0] + lam[:, :, None] * c[:, None, :, 1]
    scalar = objective.mean((0, 3, 4)).argmin(1) / GRID
    gates = []
    for kind in range(3, 7):
        torch.manual_seed(932)
        gate = Gate(f.size(1)).cuda()
        opt = torch.optim.AdamW(gate.parameters(), lr=0.003)
        u = mask_features((f - mean) / sd, kind)
        for i in range(700):
            idx = torch.randint(len(f), (48,), device="cuda")
            a, q = gate(u[idx], lam)
            left = (a * GRID).long().clamp_max(GRID - 1)
            frac = a * GRID - left

            def point(j, idx=idx):
                return objective[idx].gather(2, j.unsqueeze(2)).squeeze(2)

            risk = torch.lerp(point(left), point(left + 1), frac)
            # Anchor q to the exact RGB disagreement term of the quadratic distortion.
            q_true = 2 * (c[idx, -1:, 0] + c[idx, :1, 0] - 2 * c[idx, GRID // 2 : GRID // 2 + 1, 0])
            loss = (risk / (0.1 + lam)).mean() + 0.002 * (
                torch.log(q + 0.0001) - torch.log(q_true.clamp_min(0) + 0.0001)
            ).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        gates.append(gate.eval().requires_grad_(False))
    torch.save(
        {"models": [g.state_dict() for g in gates], "mean": mean, "sd": sd, "scalar": scalar},
        CKPT / f"{PREFIX}_gates.pt",
    )
    log("gate calibration", scalar.tolist())
    return gates, mean, sd, scalar


def endpoint_probe(c, f):
    gamma = f[:, -1] * 10 / math.log(10)
    stats = {}
    for j, name in [(0, NAMES[0]), (-1, NAMES[1])]:
        stats[name] = {}
        for region, mask in [("weak", gamma <= 3), ("clean", gamma >= 10)]:
            assert (mask.sum((1, 2)) > 0).all()
            for k, metric in enumerate(["mse", "lpips"]):
                stats[name][region + "_" + metric] = (c[:, j, k] * mask).sum((1, 2)) / mask.sum(
                    (1, 2)
                )
    return stats


@torch.no_grad()
def evaluate(ev, x, ref, mu, g, f, c, fit, name, condition):
    gates, mean, sd, scalar = fit
    lam = x.new_tensor(LAM)[None, :, None, None]
    alphas = [
        torch.zeros_like(f[:, :1]),
        torch.ones_like(f[:, :1]),
        scalar[None, :, None, None].expand(len(x), -1, *f.shape[2:]),
    ]
    for kind, gate in enumerate(gates, 3):
        alphas.append(gate(mask_features((f - mean) / sd, kind), lam)[0])
    alphas.append((c[:, None, :, 0] + lam[:, :, None] * c[:, None, :, 1]).argmin(2) / GRID)
    rows = []
    shared = {}
    for j, lamb in enumerate(LAM):
        data = {}
        for k, method in enumerate(NAMES):
            if k < 2 and method in shared:
                data[method] = shared[method]
                continue
            a = alphas[k][:, 0 if k < 2 else j]
            pieces = []
            for i in range(0, len(x), 8):
                sl = slice(i, i + 8)
                y = torch.lerp(
                    mu[sl], g[sl], F.interpolate(a[sl, None], scale_factor=32, mode="nearest")
                )
                metrics = ev(x[sl], y, ref[sl], full=False)
                metrics["mse"] = (x[sl] - y).square().mean((1, 2, 3))
                pieces.append(metrics)
            data[method] = {key: torch.cat([p[key] for p in pieces]) for key in pieces[0]}
            data[method]["alpha"] = a.mean((1, 2))
            if k < 2:
                shared[method] = data[method]
        rows.append(
            record(
                f"{PREFIX}_{name}_{condition}_{j}",
                data,
                NAMES[6],
                dataset=name,
                condition=condition,
                lam=lamb,
            )
        )
    return rows


def main():
    setup()
    vae = load_model("frozen")
    ddim = Restore()
    ev = Evaluator()
    cal = images("cal")[:240].cuda()
    z = encode(vae, cal)
    scale = z.abs().square().mean(1).sqrt().mean().item()
    if PROJECTED:
        model = Fidelity().cuda()
        model.load_state_dict(torch.load(CKPT / "rdp_fidelity.pt", weights_only=True))
        model.eval().requires_grad_(False)
    else:
        model = fit_fidelity(vae, cal, z, scale)
    mu, g, f = endpoints(vae, ddim, model, cal, z, scale, 450)
    c = costs(ev, cal, mu, g)
    probe = record(f"{PREFIX}_probe_cal", endpoint_probe(c, f), NAMES[1], dataset="cal")
    log("endpoint check", probe["means"])
    fit = fit_gates(f, c)
    result = {
        "ddim_residual": 0.35 if PROJECTED else 1.0,
        "scale": scale,
        "calibration": 240,
        "grid": GRID,
        "steps": 4,
        "lambdas": LAM,
        "global_alpha": fit[3].tolist(),
        "gate_params": [sum(p.numel() for p in m.parameters()) for m in fit[0]],
        "probes": [probe],
        "cells": [],
    }
    del cal, z, mu, g, c, f
    for j, name in enumerate(["test150", "kodak512", "coco120"]):
        x = images(name).cuda()
        z = encode(vae, x)
        ref = references(ev, x)
        conditions = [("mixed", None, None)]
        if j < 2:
            conditions.extend(
                (f"{db}_{err}", db, err) for db in [3, 6, 10] for err in [0.001, 0.15, 0.30]
            )
        for condition, gdb, error in conditions:
            mu, g, f = endpoints(vae, ddim, model, x, z, scale, 1004 + j, gdb, error)
            c = costs(ev, x, mu, g)
            if condition == "mixed":
                result["probes"].append(
                    record(f"{PREFIX}_probe_{name}", endpoint_probe(c, f), NAMES[1], dataset=name)
                )
            rows = evaluate(ev, x, ref, mu, g, f, c, fit, name, condition)
            result["cells"].extend(rows)
            log(name, condition, [round(v["alpha"], 3) for v in rows[2]["means"].values()])
            finish("cache/e3p.json" if PROJECTED else FILE, result)
    from match_rdp import postprocess

    if PROJECTED:
        postprocess(CACHE / "e3p.json")
        complete = json.loads((OUT / FILE).read_text())
        complete["projected"] = json.loads((CACHE / "e3p.json").read_text())
        save(OUT / FILE, complete)
    else:
        postprocess()


if __name__ == "__main__":
    main()
