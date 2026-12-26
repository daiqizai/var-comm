"""Matched spectral training. All four earlier checkpoints replay the Wave 2 draws."""

import argparse
import json

import torch
from run_exp4_matryoshka_mimo import BATCH, SPECTRA, STEPS, ConvNeXtMIMOJSCC, observe
from run_exp4_matryoshka_mimo import NAMES as OLD

from l1l2_core.channels import cn
from l1l2_core.datasets import coco
from l1l2_core.metrics import Evaluator
from l1l2_core.wave import CACHE, CKPT, OUT, images, log, references, save, score, setup
from l1l2_core.wave2 import physical, record

NAMES = [*OLD, "SpecMatched-RandomDropout", "TeleMatryoshka-MIMO"]
FILE = OUT / "exp4b_tele_matryoshka_mimo.json"


def gaps(gamma):
    """Last axis is sorted by decreasing SINR. Use full prefix for a null channel."""
    c = gamma.log1p()
    diff = c - torch.nn.functional.pad(c[..., 1:], (0, 1))
    full = torch.zeros_like(c)
    full[..., -1] = 1
    return torch.where(c[..., :1] > 0, diff / c[..., :1].clamp_min(torch.finfo(c.dtype).tiny), full)


def train():
    src = coco("train2017", 4000, 120, uint8=True).cuda()
    bank = physical("Rayleigh", STEPS * BATCH, 8123).view(STEPS, BATCH, 4, 1)
    prefix = torch.tril(torch.ones(4, 4, device="cuda"))[None, :, :, None]
    for j in (4, 5):
        torch.manual_seed(4412)
        model = ConvNeXtMIMOJSCC().to("cuda", memory_format=torch.channels_last)
        params = sum(t.numel() for t in model.parameters())
        assert params == 304544
        opt = torch.optim.AdamW(model.parameters(), lr=0.0008, fused=True)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=4e-5)
        trace = []
        for i in range(STEPS):
            # Preserve the Wave 2 RNG call order, including unused permutations.
            x = src[torch.randint(len(src), (BATCH,), device="cuda")].float() / 255
            if i % 2:
                x = x.flip(3)
            n0 = 10 ** (-torch.empty(BATCH, 1, 1, 1, device="cuda").uniform_(4, 20) / 10)
            order = torch.rand(BATCH, 1, 4, 1, device="cuda").argsort(2)
            exponent = torch.empty(BATCH, 1, 1, device="cuda").uniform_(0.35, 4.5)
            s = bank[i].pow(exponent)
            s = s / s.square().mean(1, keepdim=True).sqrt()
            mask = prefix.expand(BATCH, -1, -1, -1)
            weights = gaps(s.squeeze(-1).square() / n0.view(BATCH, 1))
            if j == 4:
                mask = mask.gather(2, order.expand_as(mask))
                weights = torch.full_like(weights, 0.25)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = model.packets(x)
                noise = cn((BATCH, 4, 4, z.shape[-1]), "cuda")
                w, r = observe(z[:, None], s[:, None] * mask, n0, noise)
                zw, re = model.restore(w.flatten(0, 1), r.flatten(0, 1), 120)
                y = model.decode(zw, re, 120).view(BATCH, 4, 3, 120, 120)
                loss = ((y - x[:, None]).square().mean((2, 3, 4)) * weights).sum(1).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if i == 0 or (i + 1) % 250 == 0:
                trace.append([i + 1, loss.item()])
                log(NAMES[j], trace[-1])
        torch.save(model.state_dict(), CKPT / f"mimo{j}.pt")
        save(CACHE / f"mimo{j}.json", {"name": NAMES[j], "parameters": params, "trace": trace})


@torch.inference_mode()
def evaluate(resume=False):
    ev = Evaluator()
    models = []
    for j in range(6):
        m = ConvNeXtMIMOJSCC()
        m.load_state_dict(torch.load(CKPT / f"mimo{j}.pt", map_location="cpu", weights_only=True))
        models.append(m.eval().to("cuda", memory_format=torch.channels_last))
    result = (
        json.loads(FILE.read_text())
        if resume and FILE.exists()
        else {
            "training": [json.loads((CACHE / f"mimo{j}.json").read_text()) for j in range(6)],
            "steps": STEPS,
            "batch": BATCH,
            "seed": 4412,
            "train_count": 4000,
            "train_size": 120,
            "packet_symbols": 1365,
            "spectra": SPECTRA,
            "cells": [],
        }
    )
    done = {r["tag"] for r in result["cells"]}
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
                    tag = f"e4b_{dataset}_{family}_{kind}_{snr}"
                    if tag in done:
                        continue
                    n0 = 10 ** (-snr / 10)
                    data = {}
                    for name, m, z in zip(NAMES, models, encoded):
                        stats = {}
                        for label, gain in [("", s), ("shuffle_", s.gather(1, perm))]:
                            w, r = observe(z, gain, n0, noise)
                            zz, rr = m.restore(w, r, 256)
                            q = score(m, ev, x, ref, zz, rr, full=False)
                            stats.update({label + k: v for k, v in q.items()})
                        stats["order_db"] = stats["psnr"] - stats["shuffle_psnr"]
                        stats["order_mse"] = 10 ** (-stats["shuffle_psnr"] / 10) - 10 ** (
                            -stats["psnr"] / 10
                        )
                        data[name] = stats
                    row = record(
                        tag, data, NAMES[-1], dataset=dataset, family=family, channel=kind, snr=snr
                    )
                    result["cells"].append(row)
                result["peak_reserved_bytes"] = max(
                    result.get("peak_reserved_bytes", 0), torch.cuda.max_memory_reserved()
                )
                save(FILE, result)
                log(dataset, family, kind, len(result["cells"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["train", "eval", "all"], default="all")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    setup()
    have_ckpts = all((CKPT / f"mimo{j}.pt").exists() for j in (4, 5))
    retrained = False
    if args.stage == "train" or (args.stage == "all" and not (args.resume and have_ckpts)):
        train()
        retrained = True
    if args.stage != "train":
        evaluate(args.resume and not retrained)
