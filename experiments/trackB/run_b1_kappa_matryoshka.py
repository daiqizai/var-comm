"""Study B1. Run --pilot-seed 4412 first, then --resume for the full study."""

import argparse
import hashlib
import io
import json
import pickle
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np
import torch

from l1l2_core.channels import cn
from l1l2_core.datasets import coco
from l1l2_core.metrics import Evaluator
from l1l2_core.wave import log, references, save
from l1l2_core.wave2 import physical
from trackB_matryoshka.channels_ext import CHANNELS_11, observe, spectrum, weak_derangement
from trackB_matryoshka.config import (
    BATCH, CACHE, CKPT, DATASETS, METHODS, METRICS, RESULT, SEEDS, SNRS, STEPS, setup_trackB,
)
from trackB_matryoshka.datasets_ext import (
    images, manifest_sha256, verify_dataset_fingerprints, verify_train_fingerprint,
)
from trackB_matryoshka.entropy import (
    prefix_draws, quantize_entropy, random_prefix, spectral_entropy,
)
from trackB_matryoshka.stats import cell_stats, macro_stats
from trackB_matryoshka.models import ConvNeXtMIMOJSCC, KappaConvNeXtMIMOJSCC

CHUNK = 32


def paths(seed, j):
    tag = f"trackB_b1_{seed}_{METHODS[j]}"
    return CKPT / (tag + ".pt"), CACHE / (tag + ".json")


def build(j, device="cuda"):
    model = KappaConvNeXtMIMOJSCC() if j >= 4 else ConvNeXtMIMOJSCC()
    return model.to(device, memory_format=torch.channels_last)


def save_checkpoint(checkpoint, state):
    """Publish a complete archive on the same filesystem as the destination."""
    f = NamedTemporaryFile(dir=checkpoint.parent, prefix=checkpoint.stem + "_",
                           suffix=".pt", delete=False)
    pending = Path(f.name)
    try:
        with f:
            torch.save(state, f)
        digest = hashlib.sha256(pending.read_bytes()).hexdigest()
        pending.replace(checkpoint)
        return digest
    finally:
        pending.unlink(missing_ok=True)


def valid_checkpoint(seed, j):
    """Check legacy runs structurally and verify the digest on new runs."""
    checkpoint, record = paths(seed, j)
    if not checkpoint.is_file() or not record.is_file():
        return False
    try:
        info = json.loads(record.read_text())
        expected = 307518 if j >= 4 else 304544
        trace_steps = [1] + list(range(250, STEPS + 1, 250))
        if (info["seed"] != seed or info["name"] != METHODS[j]
                or info["parameters"] != expected
                or [step[0] for step in info["trace"]] != trace_steps):
            return False
        if not all(len(step) == 2 and np.isfinite(step[1]) for step in info["trace"]):
            return False
        bins = info["training_hspec_bin_fractions"]
        if (not isinstance(bins, list) or len(bins) != 4
                or not np.isfinite(bins).all() or not np.isclose(sum(bins), 1)
                or (j != 0 and min(bins) <= 0)):
            return False
        if not isinstance(info["peak_reserved_bytes"], int) or info["peak_reserved_bytes"] < 0:
            return False
        data = checkpoint.read_bytes()
        if "checkpoint_sha256" in info:
            if hashlib.sha256(data).hexdigest() != info["checkpoint_sha256"]:
                return False
        elif checkpoint.stat().st_mtime_ns > record.stat().st_mtime_ns:
            # A replacement interrupted before the legacy trace was updated.
            return False
        state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        if not isinstance(state, dict) or not all(torch.is_tensor(v) for v in state.values()):
            return False
        if sum(v.numel() for v in state.values()) != expected:
            return False
        model = build(j, device="cpu")
        model.load_state_dict(state, strict=True)
        return all(torch.isfinite(p).all().item() for p in model.parameters())
    except (OSError, EOFError, BadZipFile, pickle.UnpicklingError, RuntimeError,
            ValueError, TypeError, KeyError, IndexError, AttributeError):
        return False


def train_one(src, bank, seed, j):
    torch.manual_seed(seed)
    model = build(j)
    params = sum(p.numel() for p in model.parameters())
    assert params == (307518 if j >= 4 else 304544)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=4e-5)
    prefix = torch.ones(4, 4, device="cuda").tril()[None, :, :, None]
    uniform = torch.full((BATCH, 4), 0.25, device="cuda")
    gen = torch.Generator(device="cuda").manual_seed(seed)
    rng = dict(device="cuda", generator=gen)
    entropies = torch.empty(STEPS, BATCH, device="cuda")
    trace = []
    for i in range(STEPS):
        # All methods consume the same draws, even when a mask or exponent is unused.
        x = src[torch.randint(len(src), (BATCH,), **rng)].float() / 255
        if i % 2:
            x = x.flip(3)
        n0 = 10 ** (-torch.empty(BATCH, 1, 1, 1, device="cuda").uniform_(4, 20, generator=gen) / 10)
        uniforms = torch.rand(BATCH, 1, 4, 1, **rng)
        u = torch.rand(BATCH, 1, 1, **rng)
        s = bank[i]
        if j != 0:
            s = s.pow(4.5 * u.pow(1.75))
            s = s / s.square().mean(1, keepdim=True).sqrt()
        h = spectral_entropy(s.squeeze(-1))
        entropies[i] = h
        weights = uniform
        if j == 0:
            mask = torch.ones_like(prefix)
        elif j == 1:
            mask = random_prefix(prefix, uniforms)
        elif j == 2:
            mask = random_prefix(prefix, uniforms[:, :, :3], weak_only=True)
        elif j == 3:
            mask = prefix
        else:
            h_cond = quantize_entropy(h, 2 if j == 4 else "inf")
            mask, weights = prefix_draws(prefix, h_cond)

        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = model.packets(x, h_cond) if j >= 4 else model.packets(x)
            noise = cn((BATCH, 4, 4, z.size(-1)), "cuda", gen)
            w, r = observe(z[:, None], s[:, None] * mask, n0, noise)
            zw, re = model.restore(w.flatten(0, 1), r.flatten(0, 1), 120)
            y = model.decode(zw, re, 120).view(BATCH, 4, 3, 120, 120)
            mse = (y - x[:, None]).square().mean((2, 3, 4))
            loss = (mse * weights).sum(1).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        sched.step()
        if not i or (i + 1) % 250 == 0:
            trace.append([i + 1, loss.item()])
            log(seed, METHODS[j], trace[-1])
            if not np.isfinite(trace[-1][1]):
                raise FloatingPointError(trace[-1])
    h = entropies.cpu().numpy()
    fractions = np.histogram(h, bins=4, range=(0, 1))[0] / h.size
    assert np.isclose(fractions.sum(), 1) and (j == 0 or fractions.min() > 0)
    checkpoint, record = paths(seed, j)
    digest = save_checkpoint(checkpoint, model.state_dict())
    save(record, dict(seed=seed, name=METHODS[j], parameters=params, trace=trace,
                      checkpoint_sha256=digest,
                      training_hspec_bin_fractions=fractions.tolist(),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved()))
    log("bins", fractions)


def train(seeds, resume):
    if not verify_train_fingerprint():
        raise RuntimeError("COCO train2017 4000-image subset does not match Track B fingerprint.")
    src = None
    for seed in seeds:
        bank = None
        for j in range(len(METHODS)):
            if resume and valid_checkpoint(seed, j):
                continue
            if src is None:
                src = coco("train2017", 4000, 120, uint8=True).cuda()
            if bank is None:
                bank = physical("Rayleigh", STEPS * BATCH, 8123 + SEEDS.index(seed))
                bank = bank.view(STEPS, BATCH, 4, 1)
            train_one(src, bank, seed, j)


def load_models(seeds):
    models = []
    for seed in seeds:
        for j in range(len(METHODS)):
            if not valid_checkpoint(seed, j):
                raise RuntimeError(
                    f"Invalid or incomplete B1 checkpoint/trace for seed={seed}, "
                    f"method={METHODS[j]}; run training before evaluation."
                )
            m = build(j)
            m.load_state_dict(torch.load(paths(seed, j)[0], map_location="cpu", weights_only=True))
            models.append(m.eval().requires_grad_(False))
    return models


def common_draws(x, idx):
    gen = torch.Generator(device="cuda").manual_seed(902 + idx)
    noise = cn((len(x), 4, 1365), "cuda", gen)
    perm = torch.rand(len(x), 4, 1, device="cuda", generator=gen).argsort(1)
    return noise, perm, weak_derangement(len(x), "cuda", gen)


def encode(m, x, h=None):
    return torch.cat([m.packets(b) if h is None else m.packets(b, h[sl])
                      for sl, b in chunks(x)])


def chunks(x):
    for i in range(0, len(x), CHUNK):
        sl = slice(i, i + CHUNK)
        yield sl, x[sl]


def decode(m, z, s, snr, noise):
    w, r = observe(z, s, 10 ** (-snr / 10), noise)
    return m.decode(*m.restore(w, r, 256), 256)


def psnr(x, y):
    return -10 * (x - y).square().mean((1, 2, 3)).clamp_min(1e-12).log10()


@torch.inference_mode()
def pilot(seed):
    models = load_models([seed])
    x = images("coco120").cuda()
    noise, _, _ = common_draws(x, 0)
    rows = {}
    for channel in CHANNELS_11:
        if channel[1] not in ("Balanced", "Rayleigh", "Rank2", "Kron0.92", "Rician",
                              "Rank1", "Keyhole"):
            continue
        s = spectrum(channel, len(x), 0)
        h = spectral_entropy(s)
        cols = []
        for j, model in enumerate(models):
            cond = quantize_entropy(h, 2 if j == 4 else "inf") if j >= 4 else None
            z = encode(model, x, cond)
            scores = []
            for snr in SNRS:
                scores.append(torch.cat([
                    psnr(b, decode(model, z[sl], s[sl, :, None], snr, noise[sl]))
                    for sl, b in chunks(x)
                ]).mean())
            cols.append(torch.stack(scores))
        key = "/".join(channel[:2])
        scores = torch.stack(cols)
        rows[key] = scores.tolist()
        log(key, scores.mean(1).cpu().numpy().round(4))
    save(CACHE / f"pilot_{seed}.json", dict(seed=seed, methods=METHODS, snrs=SNRS,
                                            coco120_psnr=rows))


def packet_cache(models, x):
    cached = []
    for i, model in enumerate(models):
        j = i % len(METHODS)
        if j == 4:
            cached.append(torch.stack([
                encode(model, x, x.new_full((len(x),), (q + 0.5) / 4)) for q in range(4)
            ]))
        elif j == 5:
            cached.append(None)
        else:
            cached.append(encode(model, x))
    return cached


def channel_packets(models, x, cached, h):
    q = (quantize_entropy(h, 2) * 4).long()
    idx = torch.arange(len(x), device=x.device)
    for model, z in zip(models, cached):
        if z is None:
            yield encode(model, x, h)
        elif z.ndim == 4:
            yield z[q, idx]
        else:
            yield z


def score_cell(models, packets, x, ref, evaluator, gains, noise, snr):
    columns = []
    for model, z in zip(models, packets):
        parts = []
        for sl, b in chunks(x):
            y = decode(model, z[sl], gains[0][sl], snr, noise[sl])
            metrics = evaluator(b, y, ref[sl], full=True)
            primary = [metrics[k] for k in METRICS[:4]]
            shuffled = [psnr(b, decode(model, z[sl], g[sl], snr, noise[sl])) for g in gains[1:]]
            parts.append(torch.stack(primary + shuffled, 1))
        columns.append(torch.cat(parts))
    scores = torch.stack(columns, 1).double().view(len(x), len(SEEDS), len(METHODS), 6)
    order = scores[..., :1] - scores[..., 4:6]
    return torch.cat((scores, order), -1).cpu().numpy()


def metadata():
    training = [json.loads(paths(seed, j)[1].read_text()) for seed in SEEDS
                for j in range(len(METHODS))]
    fractions = {}
    for seed in SEEDS:
        bins = [t["training_hspec_bin_fractions"] for t in training if t["seed"] == seed]
        assert all(b == bins[1] for b in bins[2:]) and min(bins[1]) > 0
        fractions[str(seed)] = bins[1]
    return dict(
        seeds=SEEDS, methods=METHODS, metrics=METRICS, datasets=DATASETS, snrs=SNRS,
        channels=CHANNELS_11, steps=STEPS, batch=BATCH, train_size=120, train_count=4000,
        complex_width=8, packet_symbols=1365, training_packet_symbols=300,
        parameters={t["name"]: t["parameters"] for t in training}, training=training,
        training_hspec_bin_fractions=fractions,
        prior="Wide prior for methods 1-5 (zero-based), exponent = 4.5 * u^1.75, unit RMS. "
              "Standard-MIMO uses raw Rayleigh. Bin fractions use edges [0,.25,.5,.75,1].",
        bank_seeds=[8123 + i for i in range(len(SEEDS))],
        optimizer="Fused AdamW 8e-4, cosine to 4e-5, bf16 autocast, clip norm 1.0",
        feedback="Uniform mid-riser. Cosine gate [0.20,0.60]. Four full draws at alpha=0.",
        evaluation="Wave 2 physical seed 245 + dataset_idx. Common packet-indexed noise and "
                   "permutations from seed 902 + dataset_idx. Only the gains permute. "
                   "weak_shuffle uses a uniform random derangement of modes {2,3,4} "
                   "per image, fixing mode 1. Order metrics subtract shuffled PSNR.",
        inference="2000 paired image resamples, percentile [2.5,97.5], after seed averaging. "
                  "Cell RNG 42. paired_95_vs_target is 2Bit-Kappa-Matryoshka minus comparator. "
                  "Macro averages SNRs and channels per image, then weights datasets equally "
                  "with RNG 180 + dataset_idx. Contrast mean_95 = [mean,lo95,hi95]. "
                  "seed_std uses ddof=1 across the three training seeds.",
        peak_reserved_bytes=max(t["peak_reserved_bytes"] for t in training),
    )


@torch.inference_mode()
def evaluate():
    if not verify_dataset_fingerprints():
        raise RuntimeError("Evaluation dataset files do not match verified Track B fingerprints.")
    result = metadata()
    models = load_models(SEEDS)
    evaluator = Evaluator()
    raw, rows = {}, []
    for idx, dataset in enumerate(DATASETS):
        x = images(dataset).cuda()
        ref = references(evaluator, x)
        noise, perm, weak = common_draws(x, idx)
        cached = packet_cache(models, x)
        for channel in CHANNELS_11:
            family, kind, _ = channel
            s = spectrum(channel, len(x), idx)
            packets = list(channel_packets(models, x, cached, spectral_entropy(s)))
            gain = s.unsqueeze(-1)
            gains = (gain, gain.gather(1, perm), gain.gather(1, weak))
            for snr in SNRS:
                tag = f"b1_{dataset}_{family}_{kind}_{snr}"
                values = score_cell(models, packets, x, ref, evaluator, gains, noise, snr)
                if kind == "Balanced":
                    assert (values[..., 6:] == 0).all()
                rows.append(cell_stats(values, tag=tag, dataset=dataset, family=family,
                                       channel=kind, snr=snr))
                raw[dataset, f"{family}/{kind}", snr] = values
                np.savez(CACHE / (tag + ".npz"), values=values, seeds=SEEDS,
                         methods=METHODS, metrics=METRICS)
            log(dataset, family, kind, len(rows), "cells")
    result.update(cells=rows, macro=macro_stats(raw), openimages100_sha256=manifest_sha256())
    result["peak_reserved_bytes"] = max(result["peak_reserved_bytes"],
                                        torch.cuda.max_memory_reserved())
    assert len(rows) == 132 and result["peak_reserved_bytes"] < 18_000_000_000
    # Stage the JSON in the ignored cache, then publish a single complete result.
    staged = CACHE / RESULT.name
    staged.write_text(json.dumps(result, allow_nan=False, indent=1) + "\n")
    staged.replace(RESULT)
    log(RESULT.name, len(rows))


def complete_evaluation():
    """Reuse only a complete, internally consistent B1 evaluation of these runs."""
    if not RESULT.is_file():
        return False
    try:
        saved = json.loads(RESULT.read_text())
        previous = RESULT.stat().st_mtime_ns
        for seed in SEEDS:
            for j in range(len(METHODS)):
                if any(p.stat().st_mtime_ns > previous for p in paths(seed, j)):
                    return False
                if not valid_checkpoint(seed, j):
                    return False
        meta = json.loads(json.dumps(metadata()))  # Channel tuples serialize as JSON arrays.
        if any(saved.get(k) != v for k, v in meta.items() if k != "peak_reserved_bytes"):
            return False
        peak = saved.get("peak_reserved_bytes")
        if (not isinstance(peak, int) or peak < meta["peak_reserved_bytes"]
                or not 0 < peak < 18_000_000_000):
            return False
        if saved["openimages100_sha256"] != manifest_sha256():
            return False
        if not verify_dataset_fingerprints():
            return False
        raw, rows = {}, []
        for dataset in DATASETS:
            for family, kind, _ in CHANNELS_11:
                for snr in SNRS:
                    tag = f"b1_{dataset}_{family}_{kind}_{snr}"
                    with np.load(CACHE / f"{tag}.npz") as data:
                        for key in ("seeds", "metrics", "methods"):
                            if data[key].tolist() != saved[key]:
                                return False
                        values = data["values"]
                    rows.append(cell_stats(values, tag=tag, dataset=dataset, family=family,
                                           channel=kind, snr=snr))
                    raw[dataset, f"{family}/{kind}", snr] = values
        return rows == saved["cells"] and macro_stats(raw) == saved["macro"]
    except (OSError, EOFError, BadZipFile, ValueError, KeyError, TypeError, IndexError):
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot-seed", type=int, choices=SEEDS)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stage", choices=["all", "train", "eval"], default="all")
    args = parser.parse_args()
    setup_trackB()
    seeds = [args.pilot_seed] if args.pilot_seed else SEEDS
    if args.stage != "eval":
        train(seeds, args.resume)
    if args.stage != "train":
        if args.pilot_seed:
            pilot(args.pilot_seed)
        elif args.resume and complete_evaluation():
            log("B1 cache validated", 132, "cells", 15, "macro tables")
        else:
            evaluate()


if __name__ == "__main__":
    main()
