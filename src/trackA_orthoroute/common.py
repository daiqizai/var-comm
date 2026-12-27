"""GPU isolation, paired image evaluation and dataset-stratified inference."""

import hashlib
import json
import os
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from l1l2_core import datasets
from l1l2_core.ddim import Restore
from l1l2_core.wave2 import record

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results"
CACHE = OUT / "cache"
METRICS = ("psnr", "ms_ssim", "lpips_alex", "dinov2_cos")
CHANNELS = ("Rayleigh", "Kron0.85", "Rician")
SNRS = (0, 6, 12)
BOOTSTRAP = (
    "2000 paired image resamples. Cell seed 42. Macro triples [mean, lower 95%, upper 95%] "
    "use seed 180+j in sorted dataset order, averaging each image over conditions first "
    "and weighting datasets equally. Seed std is the sample SD of dataset-balanced means."
)


def setup_gpu1(seed=2107):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1" or torch.cuda.device_count() != 1:
        raise RuntimeError("Track A requires CUDA_VISIBLE_DEVICES=1 with a single visible GPU")
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 17_500_000_000 / torch.cuda.get_device_properties(0).total_memory)
    )
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    CACHE.mkdir(exist_ok=True, parents=True)


def _load_raw_images(name):
    if name == "cal":
        return datasets.coco("train2017", count=240, size=256, seed=42, offset=4000)
    if name == "coco120":
        return datasets.coco("val2017", count=120, size=256, seed=42, offset=0)
    if name == "test150":
        return datasets.imagenet300("test")
    if name in ("kodak256", "kodak512"):
        return datasets.kodak24(int(name[5:]))
    if name == "openimages512":
        pos = datasets.BASE / "code/liulu/public_vision_datasets/openimages/pos"
        files = sorted(f for f in os.listdir(pos) if f.endswith(".jpg"))[:100]
        if len(files) != 100:
            raise ValueError(f"Expected 100 OpenImages JPEGs, found {len(files)}")
        manifest = hashlib.sha256("\n".join(files).encode()).hexdigest()
        if manifest != "0459f7b8dfab07c93f66e372a8f7dee9547180a05c9110f51e7b6f9c3d2673b4":
            raise ValueError(f"OpenImages512 manifest changed: {manifest}")
        with ThreadPoolExecutor(12) as pool:
            x = torch.stack(list(pool.map(lambda f: datasets._crop(pos / f, 512, False), files)))
        return x.float() / 255
    raise ValueError(name)


def load_images(name):
    x = _load_raw_images(name)
    expected = PINNED_DATASET_DIGESTS.get(name)
    if expected is not None and dataset_digest(x) != expected:
        raise ValueError(f"Dataset {name} tensor digest mismatch against pinned Track A corpus")
    return x


class RestoreSteps(Restore):
    """Reuse Restore's single frozen UNet, prompt and scheduler for scalar DDIM."""

    def _epsilon(self, state, t):
        return self.net(
            state.half(), t, encoder_hidden_states=self.empty.expand(len(t), -1, -1)
        ).sample.float()

    def __call__(self, observation, variance, inverse=lambda x: x, steps: int = 4, mode="scalar"):
        if mode != "scalar":
            raise ValueError(mode)
        return self.run_multi_steps(observation, variance, inverse, [steps])[steps]

    @torch.no_grad()
    def run_multi_steps(self, observation, variance, inverse, steps_list):
        steps_list = tuple(dict.fromkeys(steps_list))
        if not steps_list or not set(steps_list) <= {2, 4, 8, 12}:
            raise ValueError(steps_list)
        alpha = 1 / (1 + variance)
        mean_alpha = alpha.flatten(1).mean(1)
        raw = (self.alphas[None] - mean_alpha[:, None]).abs().argmin(1)
        initial = inverse(observation * alpha.sqrt())
        shared = None
        if len(steps_list) > 1 and (raw >= max(steps_list)).all():
            shared = self._epsilon(initial, raw)
        out = {}
        for steps in steps_list:
            t0 = raw.clamp_min(max(4, steps))
            state = initial
            for i in range(steps):
                t = (t0 * (steps - i) / steps).round().long()
                at = self.alphas[t, None, None, None]
                eps = shared if i == 0 and shared is not None else self._epsilon(state, t)
                pred = (state - (1 - at).sqrt() * eps) / at.sqrt()
                if i < steps - 1:
                    tn = (t0 * (steps - 1 - i) / steps).round().long()
                    an = self.alphas[tn, None, None, None]
                    state = an.sqrt() * pred + (1 - an).sqrt() * eps
            out[steps] = pred
        return out


def evaluate_batch(ev, x, y, ref):
    scores = ev(x, y, ref, full=True)
    return {k: scores[k] for k in METRICS}


def score_latents(ev, x, ref, latent, decode, batch=16):
    parts = []
    for start in range(0, len(x), batch):
        sl = slice(start, start + batch)
        parts.append(evaluate_batch(ev, x[sl], decode(latent[sl]), ref[sl]))
    return {k: torch.cat([p[k] for p in parts]) for k in METRICS}


def add_power(stats, p_tx):
    stats.update({f"p{i+1}": p for i, p in enumerate(p_tx.unbind(1))})
    stats["active_modes"] = (p_tx > 0).sum(1).float()
    return stats


def record_cell(tag, data, target, **meta):
    # Wave 2 record uses float64 caches and counts(n) with 2000 paired draws, seed 42.
    row = record("trackA_" + tag, data, target, **meta)
    with np.load(CACHE / (row["tag"] + ".npz")) as f:
        arr = np.ascontiguousarray(f["values"])
    row["values_sha256"] = hashlib.sha256(arr.tobytes()).hexdigest()
    return row


@lru_cache(None)
def _weights(n, seed):
    ids = np.random.default_rng(seed).integers(n, size=(2000, n))
    return np.array([np.bincount(d, minlength=n) for d in ids], dtype=float) / n


def summarize_macro(cells, group_fn, target_names):
    groups = defaultdict(lambda: defaultdict(list))
    schemas = {}
    for row in cells:
        with np.load(CACHE / (row["tag"] + ".npz")) as f:
            x = f["values"]
            schema = (f["methods"].tolist(), f["metrics"].tolist())
        for label in group_fn(row):
            expected_schema = schemas.setdefault(label, schema)
            if expected_schema != schema:
                raise ValueError(f"Schema mismatch for {label}: {schema} != {expected_schema}")
            groups[label][row["dataset"]].append((row.get("seed"), x))

    result = {}
    for label, datasets in groups.items():
        methods, keys = schemas[label]
        means, draws = [], []
        by_seed = defaultdict(list)
        for j, name in enumerate(sorted(datasets)):
            entries = datasets[name]
            raw = np.mean([x for _, x in entries], axis=0)
            n = len(raw)
            means.append(raw.mean(0))
            draws.append((_weights(n, 180 + j) @ raw.reshape(n, -1)).reshape(2000, *raw.shape[1:]))
            for seed in sorted({s for s, _ in entries} - {None}):
                by_seed[seed].append(np.mean([x for s, x in entries if s == seed], axis=(0, 1)))

        def pack(values, methods=methods, keys=keys):
            return {m: dict(zip(keys, v.tolist())) for m, v in zip(methods, values)}

        def stats(est, samples):
            lo, hi = np.quantile(samples, [0.025, 0.975], axis=0)
            return pack(np.stack([est, lo, hi], axis=-1))

        avg, samples = np.mean(means, axis=0), np.mean(draws, axis=0)
        table = {"scores": stats(avg, samples)}
        for target in target_names:
            i = methods.index(target)
            table[target + " minus comparator"] = stats(avg[i] - avg, samples[:, i, None] - samples)
        if len(by_seed) > 1:
            seed_means = [np.mean(v, axis=0) for v in by_seed.values()]
            table["seed_std"] = pack(np.std(seed_means, axis=0, ddof=1))
        result[label] = table
    return result


PINNED_DATASET_DIGESTS = {
    "cal": "a0e439c09c7bc72a50bc91c24a708a87fb2bc5bad4c9edc1e1861b78c29d4447",
    "kodak512": "0f4fd2ab49f14da1f804404a5d5530a0453d16f02da5a05370f415f1db4bbc44",
    "kodak256": "ebf69723f8884cf7a5f5e47b16e9cd24fcaf92dbc8799c55ccf764b989fcfc92",
    "openimages512": "fd7bd1ccc24d2c7b5957c959799de1429bcffd7878d451b871d6db4de98a9625",
    "test150": "433bc33bea2c3991d3da4a64a37a390f4876f582cc3c7fc47554262fccd7d96c",
    "coco120": "c6bfc785976b969acabf4236072e22e5fade6d45f2196bfec7d0203ef921d063",
}


def dataset_digest(images):
    arr = np.ascontiguousarray(images.detach().cpu().numpy())
    h = hashlib.sha256()
    h.update(str(arr.shape).encode())
    h.update(str(arr.dtype).encode())
    h.update(arr.tobytes())
    return h.hexdigest()


def checkpoint(path, result):
    reserved = torch.cuda.max_memory_reserved() if torch.cuda.is_available() else 0
    peak = max(result.get("peak_reserved_bytes", 0), reserved)
    if peak > 18_000_000_000:
        raise MemoryError(f"Peak reserved GPU memory {peak} exceeded 18 GB limit")
    result["peak_reserved_bytes"] = peak
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n")
    tmp.replace(path)
