"""Frozen and learned shell experiments. Run from the project root."""

import argparse
import json
import math

import torch
import torch.nn.functional as F

from l1l2_core import datasets
from l1l2_core.channels import block_rayleigh, cn, equalize, pilot_csi
from l1l2_core.metrics import Evaluator
from l1l2_core.models import ConvNeXtJSCC, normalize
from l1l2_core.payload import (
    energy_kernel,
    fused,
    marginalize,
    posterior,
    prior_logenergy,
)
from l1l2_core.wave import (
    CACHE,
    CKPT,
    OUT,
    aggregate,
    encode,
    images,
    load_model,
    log,
    references,
    save,
    score,
    setup,
)


def train():
    # Both see the same pilot-only decoder during training, isolating representation.
    x = datasets.coco("train2017", 4000, 128, uint8=True).cuda()
    log("training images", x.shape)
    for name, shell in [("global", None), ("shell", 32)]:
        torch.manual_seed(5522)
        model = ConvNeXtJSCC(shell=shell).to("cuda", memory_format=torch.channels_last)
        opt = torch.optim.AdamW(model.parameters(), lr=0.0008, fused=True)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 2000, eta_min=4e-5)
        trace = []
        for i in range(2000):
            src = x[torch.randint(len(x), (32,), device="cuda")].float() / 255
            if i % 2:
                src = src.flip(3)
            n = 10 ** (-torch.empty(32, 1, 1, device="cuda").uniform_(4, 20) / 10)
            err = 10 ** (torch.empty(32, 1, 1, device="cuda").uniform_(-25, -5) / 10)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = model.transmit(src).view(32, -1, 32)
                y, a, _ = block_rayleigh(z, n, err)
                w, r = equalize(y, a, n, err)
                out = model.decode(w.flatten(1), r.expand_as(w).flatten(1), 128)
                loss = F.mse_loss(out, src)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            schedule.step()
            if i == 0 or (i + 1) % 100 == 0:
                trace.append([i + 1, -10 * math.log10(loss.item())])
                log(name, trace[-1])
        torch.save(model.state_dict(), CKPT / f"{name}.pt")
        save(CACHE / f"{name}_trace.json", trace)


METHODS = [
    "GlobalNorm+PilotCSI",
    "GlobalNorm+CalibratedBayesPayload",
    "GlobalNorm+ExplicitPilotMatched",
    "Shell+PilotCSI",
    "Shell+ShellCSI",
]


def receive(z, s, length, noise, error, tables, seed):
    z, s = [v.reshape(len(z), -1, length) for v in (z, s)]
    rng = torch.Generator(device=z.device).manual_seed(seed)
    a, e = pilot_csi((*z.shape[:-1], 1), error, device=z.device, generator=rng)
    h = a + e
    n = cn(z.shape, z.device, rng) * math.sqrt(noise)
    y = h * z + n
    ys = h * s + n
    yield (*equalize(y, a, noise, error), a.abs().square() + error, h)
    yield (*fused(y, a, noise, tables[0]), h)
    # Cycle puncture position deterministically. The extra unit pilot occupies
    # a real channel use in every block. Remaining data use exactly B*(L-1) energy.
    idx = (torch.arange(z.shape[1], device=z.device) % length)[None, :, None]
    mask = idx == torch.arange(length, device=z.device)
    payload = normalize(z.masked_fill(mask, 0), power=(length - 1) / length)
    yp = h * payload.masked_fill(mask, 1) + n
    ap = a + (yp.masked_select(mask.expand_as(yp)).view_as(a) - a) * error / (noise + error)
    ep = error * noise / (noise + error)
    w, r = equalize(yp.masked_fill(mask, 0), ap, noise, ep)
    yield w, r.expand_as(w).masked_fill(mask, 0), ap.abs().square() + ep, h
    yield (*equalize(ys, a, noise, error), a.abs().square() + error, h)
    yield (*fused(ys, a, noise, tables[1]), h)


def decision(cell):
    m = cell["means"]
    best = max(METHODS[:3], key=lambda t: m[t]["psnr"])
    a, b = m[METHODS[-1]], m[best]
    gain = a["psnr"] - b["psnr"]
    low = cell["paired_95"][best]
    return {
        "best_global": best,
        "psnr_gain": gain,
        "passes_screen": bool(
            gain >= 0.3
            and low["psnr"][0] > 0
            and a["power_nmse"] < b["power_nmse"]
            and a["amplitude_nmse"] < b["amplitude_nmse"]
        ),
        "fusion_gain": a["psnr"] - m[METHODS[-2]]["psnr"],
    }


@torch.inference_mode()
def evaluate():
    path = OUT / "exp1_shell_csi.json"
    result = (
        json.loads(path.read_text())
        if path.exists()
        else {
            "design": "pilot-only train, plug-in receivers, power NMSE normalized by E[g^2]=2, amplitude by E[g]=1",
            "seed": 5522,
            "steps": 2000,
            "batch_size": 32,
            "train_count": 4000,
            "cal_count": 256,
            "training": {
                k: json.loads((CACHE / f"{k}_trace.json").read_text()) for k in ["global", "shell"]
            },
            "metadata": {},
            "clean": [],
            "cells": [],
        }
    )
    evaluator = Evaluator()
    cal = images("cal")
    for part in ("frozen", "learned"):
        frozen = part == "frozen"
        g = load_model("frozen" if frozen else "global")
        s = g if frozen else load_model("shell")
        raw = encode(g, cal)
        scale = raw.abs().square().mean(1).sqrt().mean().item() if frozen else 1.0
        zcal = normalize(raw)
        names = ["test150", "kodak256"] + ([] if frozen else ["coco120"])
        batches = {}
        for name in names:
            x = images(name).cuda()
            z = normalize(encode(g, x))
            zs = z if frozen else encode(s, x)
            batches[name] = x, references(evaluator, x), z, zs
        result["metadata"][part] = {
            "symbols": z.shape[1],
            "cbr": z.shape[1] / 256**2,
            "scale": scale,
            "priors": {},
        }
        log("ready", part)
        for length in [8, 16, 32, 64] if frozen else [32]:
            prior = prior_logenergy(zcal, length)
            result["metadata"][part]["priors"][str(length)] = prior
            for name, (x, ref, z, zs) in batches.items():
                key = {"part": part, "dataset": name, "L": length}
                clean_tag = f"clean_{part}_{name}_{length}"
                if (CACHE / f"{clean_tag}.npz").exists() and any(
                    all(row[k] == v for k, v in key.items()) for row in result["clean"]
                ):
                    continue
                result["clean"] = [
                    row for row in result["clean"] if not all(row[k] == v for k, v in key.items())
                ]
                clean = {}
                for label, m, codes in [
                    ("global", g, z),
                    ("shell", s, normalize(zs, length)),
                    ("posthoc_shell", g, normalize(z, length)),
                ]:
                    if frozen and label == "posthoc_shell":
                        continue
                    clean[label] = score(
                        m, evaluator, x, ref, codes * scale, torch.ones_like(z.real)
                    )
                result["clean"].append(
                    dict(**key, **aggregate(clean, "shell", f"clean_{part}_{name}_{length}"))
                )
                save(path, result)
                log("clean", key, {k: round(v["psnr"].mean().item(), 3) for k, v in clean.items()})
            for snr in [5, 10, 20]:
                n0 = 10 ** (-snr / 10)
                kernel = energy_kernel(length, n0)
                global_kernel = marginalize(kernel, prior)
                for nmse in [-25, -15, -5]:
                    err = 10 ** (nmse / 10)
                    tables = posterior(global_kernel, err), posterior(kernel, err)
                    for j, (name, (x, ref, z, zs)) in enumerate(batches.items()):
                        seed = 100000 * (j + 1) + 100 * snr + nmse
                        key = {
                            "part": part,
                            "dataset": name,
                            "L": length,
                            "snr": snr,
                            "nmse": nmse,
                            "seed": seed,
                        }
                        cell_tag = f"exp1_{part}_{name}_{length}_{snr}_{nmse}"
                        if (CACHE / f"{cell_tag}.npz").exists() and any(
                            all(row[k] == v for k, v in key.items()) for row in result["cells"]
                        ):
                            continue
                        result["cells"] = [
                            row
                            for row in result["cells"]
                            if not all(row[k] == v for k, v in key.items())
                        ]
                        data = {}
                        for label, (w, r, p, h) in zip(
                            METHODS,
                            receive(z, normalize(zs, length), length, n0, err, tables, seed),
                        ):
                            model = s if label.startswith("Shell") else g
                            stats = score(
                                model,
                                evaluator,
                                x,
                                ref,
                                w.flatten(1) * scale,
                                r.expand_as(w).flatten(1),
                            )
                            stats["power_nmse"] = (p - h.abs().square()).square().mean((1, 2)) / 2
                            stats["amplitude_nmse"] = (
                                ((r * (p + n0)).clamp_min(0).sqrt() - h.abs()).square().mean((1, 2))
                                if label != METHODS[2]
                                else ((p - err * n0 / (n0 + err)).clamp_min(0).sqrt() - h.abs())
                                .square()
                                .mean((1, 2))
                            )
                            data[label] = stats
                        row = dict(
                            **key,
                            **aggregate(
                                data, METHODS[-1], f"exp1_{part}_{name}_{length}_{snr}_{nmse}"
                            ),
                        )
                        row["screen"] = decision(row)
                        result["cells"].append(row)
                        result["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
                        save(path, result)
                        log(len(result["cells"]), key, row["screen"])
    assert len(result["cells"]) == 99 and len(result["clean"]) == 11


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["all", "train", "eval"], default="all")
    stage = parser.parse_args().stage
    setup()
    if stage != "eval":
        train()
    if stage != "train":
        evaluate()
