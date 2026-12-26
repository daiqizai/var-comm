"""Compute-matched ablation of spectral prefix training."""

import argparse
import json

import torch

from l1l2_core.channels import cn
from l1l2_core.datasets import coco
from l1l2_core.metrics import Evaluator
from l1l2_core.models import ConvNeXtJSCC, normalize
from l1l2_core.wave import CACHE, CKPT, images, log, references, save, score, setup
from l1l2_core.wave2 import finish, physical, record

NAMES = [
    "Standard-MIMO-JSCC",
    "RandomSubsetDropout-MIMO-JSCC",
    "SpectrumAgnostic-Prefix-JSCC",
    "Matryoshka-Spectral-MIMO-JSCC",
]
FILE = "exp4_matryoshka_mimo.json"
STEPS, BATCH = 2500, 24


class ConvNeXtMIMOJSCC(ConvNeXtJSCC):
    def packets(self, x):
        # Two complex coordinates per mode per tile. Uniform puncturing for fractional rates.
        z = self.encode(x).view(len(x), -1, 4, 2).transpose(1, 2).reshape(len(x), 4, -1)
        n = x.size(-1) ** 2 // 48
        idx = torch.arange(n, device=z.device) * z.shape[2] // n
        return normalize(z[:, :, idx], n)

    def restore(self, w, r, size):
        h, q, c = self.grid(size)
        m = h * q * c // 4
        n = w.shape[-1]

        def native(u):
            if n != m:
                idx = torch.arange(n, device=w.device) * m // n
                v = u.new_zeros(len(w), 4, m)
                v[:, :, idx] = u
                u = v
            return u.view(len(w), 4, -1, 2).transpose(1, 2).reshape(len(w), -1)

        return native(w), native(r.expand_as(w))


def observe(z, s, n0, noise, power=1.0):
    gain = s * power**0.5
    den = gain.square() + n0
    return (gain * z + n0**0.5 * noise) * gain / den, gain.square() / den


def waterfill(s, n0):
    floors = n0 / s.square().clamp_min(1e-12)
    levels = (4 + floors.cumsum(1)) / torch.arange(1, 5, device=s.device)[None, :, None]
    return (levels.amin(1, keepdim=True) - floors).clamp_min(0)


def train():
    src = coco("train2017", 4000, 120, uint8=True).cuda()
    # A common fixed bank avoids an SVD synchronization in every training step.
    bank = physical("Rayleigh", STEPS * BATCH, 8123).view(STEPS, BATCH, 4, 1)
    prefix = torch.tril(torch.ones(4, 4, device="cuda"))[None, :, :, None]
    for j, name in enumerate(NAMES):
        torch.manual_seed(4412)
        model = ConvNeXtMIMOJSCC().to("cuda", memory_format=torch.channels_last)
        opt = torch.optim.AdamW(model.parameters(), lr=0.0008, fused=True)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=4e-5)
        trace = []
        for i in range(STEPS):
            x = src[torch.randint(len(src), (BATCH,), device="cuda")].float() / 255
            if i % 2:
                x = x.flip(3)
            n0 = 10 ** (-torch.empty(BATCH, 1, 1, 1, device="cuda").uniform_(4, 20) / 10)
            order = torch.rand(BATCH, 1, 4, 1, device="cuda").argsort(2)
            exponent = torch.empty(BATCH, 1, 1, device="cuda").uniform_(0.35, 4.5)
            s = bank[i]
            if j == 2:
                s = torch.ones_like(s)
            if j == 3:
                s = s.pow(exponent)
                s = s / s.square().mean(1, keepdim=True).sqrt()
            mask = prefix.expand(BATCH, -1, -1, -1)
            if j == 0:
                mask = torch.ones_like(mask)
            if j == 1:
                mask = mask.gather(2, order.expand_as(mask))
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = model.packets(x)
                noise = cn((BATCH, 4, 4, z.shape[-1]), "cuda")
                w, r = observe(z[:, None], s[:, None] * mask, n0, noise)
                zw, re = model.restore(w.flatten(0, 1), r.flatten(0, 1), 120)
                y = model.decode(zw, re, 120).view(BATCH, 4, 3, 120, 120)
                loss = (y - x[:, None]).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if (i + 1) % 250 == 0 or i == 0:
                trace.append([i + 1, loss.item()])
                log(name, trace[-1])
        torch.save(model.state_dict(), CKPT / f"mimo{j}.pt")
        save(
            CACHE / f"mimo{j}.json",
            {
                "name": name,
                "parameters": sum(t.numel() for t in model.parameters()),
                "trace": trace,
            },
        )


SPECTRA = {
    "norm": {
        "Balanced": [1, 1, 1, 1],
        "Moderate": [1, 0.7, 0.35, 0.15],
        "Rank2": [1, 0.7, 0.03, 0.01],
        "Rank1": [1, 0.03, 0.01, 0.003],
    },
    "fixed": {
        "Balanced": [1, 1, 1, 1],
        "Moderate": [1, 0.5, 0.2, 0.05],
        "Rank1": [1, 0.05, 0.01, 0.005],
    },
    "physical": dict.fromkeys(["Rayleigh", "Kron0.7", "Kron0.92", "Rician", "Keyhole"]),
}


@torch.inference_mode()
def evaluate():
    ev = Evaluator()
    models = []
    for j in range(4):
        model = ConvNeXtMIMOJSCC()
        model.load_state_dict(
            torch.load(CKPT / f"mimo{j}.pt", map_location="cpu", weights_only=True)
        )
        models.append(model.eval().to("cuda", memory_format=torch.channels_last))
    result = {
        "training": [json.loads((CACHE / f"mimo{j}.json").read_text()) for j in range(4)],
        "steps": STEPS,
        "batch": BATCH,
        "packet_symbols": 1365,
        "train_size": 120,
        "spectra": SPECTRA,
        "metrics": "Unprefixed sorted. order_db = sorted PSNR minus shuffled PSNR.",
        "cells": [],
    }
    for j, dataset in enumerate(["coco120", "test150", "kodak256"]):
        x = images(dataset).cuda()
        ref = references(ev, x)
        encoded = [torch.cat([m.packets(b) for b in x.split(16)]) for m in models]
        gen = torch.Generator(device="cuda").manual_seed(902 + j)
        noise = cn(encoded[0].shape, "cuda", gen)
        perm = torch.rand(len(x), 4, 1, device="cuda", generator=gen).argsort(1)
        for family, options in SPECTRA.items():
            for kind, values in options.items():
                if family == "physical":
                    s = physical(kind, len(x), 245 + j)
                else:
                    s = torch.tensor(values, device="cuda", dtype=torch.float32).expand(len(x), 4)
                    if family == "norm":
                        s = s / s.square().mean(1, keepdim=True).sqrt()
                s = s.unsqueeze(-1)
                for snr in (5, 12, 20):
                    n0 = 10 ** (-snr / 10)
                    p = waterfill(s, n0)
                    torch.testing.assert_close(
                        p.sum(1), 4 * torch.ones_like(p[:, 0]), atol=1e-5, rtol=1e-5
                    )
                    data = {}
                    for name, m, z in zip(NAMES, models, encoded):
                        metrics = {}
                        for label, gain, power in [
                            ("", s, 1.0),
                            ("shuffle_", s.gather(1, perm), 1.0),
                            ("wf_", s, p),
                        ]:
                            # Noise indexed by source packet for common random numbers. Only gains permute.
                            w, r = observe(z, gain, n0, noise, power)
                            zz, rr = m.restore(w, r, 256)
                            q = score(m, ev, x, ref, zz, rr, full=False)
                            metrics.update({label + k: v for k, v in q.items()})
                        metrics["order_db"] = metrics["psnr"] - metrics["shuffle_psnr"]
                        metrics["order_mse"] = 10 ** (-metrics["shuffle_psnr"] / 10) - 10 ** (
                            -metrics["psnr"] / 10
                        )
                        metrics["wf_gain_db"] = metrics["wf_psnr"] - metrics["psnr"]
                        data[name] = metrics
                    tag = f"e4_{dataset}_{family}_{kind}_{snr}"
                    result["cells"].append(
                        record(
                            tag,
                            data,
                            NAMES[-1],
                            dataset=dataset,
                            family=family,
                            channel=kind,
                            snr=snr,
                        )
                    )
                log(
                    dataset,
                    family,
                    kind,
                    [round(v["psnr"], 2) for v in result["cells"][-2]["means"].values()],
                )
                finish(FILE, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["train", "eval", "all"], default="all")
    stage = parser.parse_args().stage
    setup()
    if stage != "eval":
        train()
    if stage != "train":
        evaluate()
