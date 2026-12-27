"""Shared Wave 1 experiment harness."""

import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from . import datasets
from .metrics import paired_bootstrap_ci
from .models import ConvNeXtJSCC, FrozenVAE

OUT = Path(__file__).resolve().parents[2] / "results"
CACHE = OUT / "cache"
CKPT = OUT / "checkpoints"
START = time.monotonic()


def setup():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "2"
    assert torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(
        12_000_000_000 / torch.cuda.get_device_properties(0).total_memory
    )
    torch.manual_seed(2107)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    for p in (CACHE, CKPT):
        p.mkdir(exist_ok=True)
    log(torch.cuda.get_device_name())


def log(*msg):
    print(
        round(time.monotonic() - START, 1),
        "s",
        *msg,
        "peak reserved GB",
        round(torch.cuda.max_memory_reserved() / 1e9, 2),
        flush=True,
    )


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, allow_nan=False, indent=1) + "\n")
    temp.replace(path)


def load_model(name):
    if name == "frozen":
        return FrozenVAE()
    m = ConvNeXtJSCC(shell=32 if name == "shell" else None)
    m.load_state_dict(torch.load(CKPT / f"{name}.pt", map_location="cpu", weights_only=True))
    return m.eval().requires_grad_(False).to("cuda", memory_format=torch.channels_last)


def images(name):
    if name == "cal":
        return datasets.coco("train2017", 256, offset=4000)
    if name == "coco120":
        return datasets.coco()
    if name == "test150":
        return datasets.imagenet300()
    return datasets.kodak24(int(name[5:]))


def encode(m, x):
    return torch.cat([m.encode(b.cuda()) for b in x.split(8)])


def references(evaluator, x):
    return torch.cat([evaluator.features(b.cuda()) for b in x.split(16)])


def score(m, evaluator, x, ref, z, r, full=True):
    size = x.shape[-1]
    bs = 8 if size == 512 else 16
    parts = []
    for i in range(0, len(z), bs):
        sl = slice(i, i + bs)
        y = m.decode(z[sl], r[sl], size)
        parts.append(evaluator(x[sl], y, ref[sl], full))
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}


def aggregate(data, target, tag):
    """All CIs are paired target minus comparator. One draw per image per cell."""
    methods, keys = list(data), list(data[target])
    raw = torch.stack([torch.stack([data[m][k] for k in keys], 1) for m in methods], 1)
    x = raw.double().cpu().numpy()
    if not np.isfinite(x).all():
        raise FloatingPointError(tag)
    np.savez(CACHE / f"{tag}.npz", values=x, methods=methods, metrics=keys)
    means = {m: dict(zip(keys, v)) for m, v in zip(methods, x.mean(0))}
    diff = x[:, methods.index(target), None] - x
    lo, hi = paired_bootstrap_ci(diff)
    cis = {
        m: {k: [a, b] for k, a, b in zip(keys, low, h)}
        for m, low, h in zip(methods, lo, hi)
        if m != target
    }
    return {"n": len(x), "means": means, "paired_95": cis, "contrast": target + " minus comparator"}
