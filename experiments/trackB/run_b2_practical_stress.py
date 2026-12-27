"""B2 practical wireless study. Resume at completed checkpoints and cell tables."""

import argparse
import hashlib
import io
import json
import pickle
from zipfile import BadZipFile

import numpy as np
import torch

from l1l2_core.channels import cn
from l1l2_core.datasets import coco
from l1l2_core.metrics import Evaluator
from l1l2_core.wave import log, references, save
from l1l2_core.wave2 import physical
from run_b1_kappa_matryoshka import (
    chunks, common_draws, complete_evaluation, encode, paths as b1_paths, psnr,
    save_checkpoint, valid_checkpoint as valid_b1_checkpoint,
)
from trackB_matryoshka.channels_ext import (
    CHANNELS_11, aged_channels, matrix_lmmse, observe, pilot_estimate, pilot_observe,
    spectrum, waterfill_exact,
)
from trackB_matryoshka.config import (
    BATCH, CACHE, CKPT, DATASETS, METHODS, METRICS, OUT, RESULT, SEEDS, SNRS, STEPS, setup_trackB,
)
from trackB_matryoshka.datasets_ext import images, manifest_sha256, verify_train_fingerprint
from trackB_matryoshka.entropy import (
    corrupt_quantized_entropy, prefix_draws, quantize_entropy, spectral_entropy,
)
from trackB_matryoshka.models import ConvNeXtMIMOJSCC, KappaConvNeXtMIMOJSCC
from trackB_matryoshka.stats import CHANNEL_KEYS, REGIMES, resample

OUTPUT = OUT / "trackB_b2_practical_stress.json"
STD, ZERO, TWO, INF = (METHODS[i] for i in (0, 3, 4, 5))
DUMMY, ONE, THREE = "0Bit-ParamMatched", "1Bit-Kappa-Matryoshka", "3Bit-Kappa-Matryoshka"
BITS = [ZERO, DUMMY, ONE, TWO, THREE, INF]
CORE = [STD, ZERO, TWO]
TRAIN = [(8, m) for m in (DUMMY, ONE, THREE)] + [(w, m) for w in (4, 16) for m in CORE]
FEEDBACK = {ONE: 1, TWO: 2, THREE: 3}


def paths(width, seed, method):
    if width == 8 and method in METHODS:
        return b1_paths(seed, METHODS.index(method))
    prefix = "b2" if width == 8 else f"cbr{width}"
    tag = f"trackB_{prefix}_{seed}_{method}"
    return CKPT / (tag + ".pt"), CACHE / (tag + ".json")


def build(width, method, device="cuda"):
    cls = ConvNeXtMIMOJSCC if method in (STD, ZERO) else KappaConvNeXtMIMOJSCC
    return cls(width).to(device, memory_format=torch.channels_last)


def expected_parameters(width, method):
    base = {4: 296728, 8: 304544, 16: 320176}[width]
    return base if method in (STD, ZERO) else base + 2974


def valid_b2_checkpoint(width, seed, method, expected_bins=None):
    """Validate B2 checkpoint and trace pairs, supporting legacy and digest-signed runs."""
    pt, record = paths(width, seed, method)
    if not pt.is_file() or not record.is_file():
        return False
    try:
        info = json.loads(record.read_text())
        expected = expected_parameters(width, method)
        trace_steps = [1] + list(range(250, STEPS + 1, 250))
        if (info["seed"] != seed or info["name"] != method or info["width"] != width
                or info["parameters"] != expected
                or [step[0] for step in info["trace"]] != trace_steps):
            return False
        if not all(len(step) == 2 and np.isfinite(step[1]) for step in info["trace"]):
            return False
        bins = info["training_hspec_bin_fractions"]
        if (not isinstance(bins, list) or len(bins) != 4
                or not np.isfinite(bins).all() or not np.isclose(sum(bins), 1)
                or (method != STD and min(bins) <= 0)):
            return False
        if expected_bins is not None and bins != expected_bins:
            return False
        if not isinstance(info["peak_reserved_bytes"], int) or info["peak_reserved_bytes"] < 0:
            return False
        data = pt.read_bytes()
        if "checkpoint_sha256" in info:
            if hashlib.sha256(data).hexdigest() != info["checkpoint_sha256"]:
                return False
        elif pt.stat().st_mtime_ns > record.stat().st_mtime_ns:
            return False
        state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        if not isinstance(state, dict) or not all(torch.is_tensor(v) for v in state.values()):
            return False
        if sum(v.numel() for v in state.values()) != expected:
            return False
        model = build(width, method, device="cpu")
        model.load_state_dict(state, strict=True)
        return all(torch.isfinite(p).all().item() for p in model.parameters())
    except (OSError, EOFError, BadZipFile, pickle.UnpicklingError, RuntimeError,
            ValueError, TypeError, KeyError, IndexError, AttributeError):
        return False


def training_noise(width, gen, extra):
    # Always consume B1's 300-symbol draw on the main stream, including at width 4.
    noise = cn((BATCH, 4, 4, 300), "cuda", gen)
    if width == 16:
        return torch.cat((noise, cn(noise.shape, "cuda", extra)), -1)
    return noise[..., :150] if width == 4 else noise


def train_one(src, bank, seed, width, method, expected_bins):
    torch.manual_seed(seed)
    model = build(width, method)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=4e-5)
    prefix = torch.ones(4, 4, device="cuda").tril()[None, :, :, None]
    uniform = torch.full((BATCH, 4), 0.25, device="cuda")
    gen = torch.Generator(device="cuda").manual_seed(seed)
    extra = torch.Generator(device="cuda").manual_seed(100000 + seed)
    rng = dict(device="cuda", generator=gen)
    entropies = torch.empty(STEPS, BATCH, device="cuda")
    trace = []
    for i in range(STEPS):
        x = src[torch.randint(len(src), (BATCH,), **rng)].float() / 255
        if i % 2:
            x = x.flip(3)
        n0 = 10 ** (-torch.empty(BATCH, 1, 1, 1, device="cuda").uniform_(4, 20, generator=gen) / 10)
        torch.rand(BATCH, 1, 4, 1, **rng)  # B1 permutation draw
        u = torch.rand(BATCH, 1, 1, **rng)
        s = bank[i]
        if method != STD:
            s = s.pow(4.5 * u.pow(1.75))
            s = s / s.square().mean(1, keepdim=True).sqrt()
        h = spectral_entropy(s.squeeze(-1))
        entropies[i] = h
        cond = None
        mask, weights = prefix, uniform
        if method == STD:
            mask = torch.ones_like(prefix)
        elif method == DUMMY:
            cond = torch.full_like(h, 0.5)
        elif method in FEEDBACK:
            cond = quantize_entropy(h, FEEDBACK[method])
            mask, weights = prefix_draws(prefix, cond)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = model.packets(x) if cond is None else model.packets(x, cond)
            noise = training_noise(width, gen, extra)
            w, r = observe(z[:, None], s[:, None] * mask, n0, noise)
            zw, re = model.restore(w.flatten(0, 1), r.flatten(0, 1), 120)
            y = model.decode(zw, re, 120).view(BATCH, 4, 3, 120, 120)
            loss = ((y - x[:, None]).square().mean((2, 3, 4)) * weights).sum(1).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        sched.step()
        if not i or (i + 1) % 250 == 0:
            trace.append([i + 1, loss.item()])
            if not np.isfinite(trace[-1][1]):
                raise FloatingPointError(trace[-1])
    fractions = np.histogram(entropies.cpu().numpy(), bins=4, range=(0, 1))[0] / (STEPS*BATCH)
    np.testing.assert_array_equal(fractions, expected_bins)
    pt, record = paths(width, seed, method)
    digest = save_checkpoint(pt, model.state_dict())
    save(record, dict(seed=seed, name=method, width=width, trace=trace,
                      checkpoint_sha256=digest,
                      parameters=sum(p.numel() for p in model.parameters()),
                      training_hspec_bin_fractions=fractions.tolist(),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved()))
    log(seed, width, method, trace[-1])


def require_b1():
    if not complete_evaluation():
        raise RuntimeError("B1 checkpoints, traces or scores are missing or inconsistent. "
                           "Run run_b1_kappa_matryoshka.py --resume before B2.")


def train(resume):
    require_b1()
    if not verify_train_fingerprint():
        raise RuntimeError("COCO train2017 4000-image subset does not match Track B fingerprint.")
    src = None
    baseline = json.loads(RESULT.read_text())["training"]
    for idx, seed in enumerate(SEEDS):
        bank = None
        for width, method in TRAIN:
            reference = next(t for t in baseline if t["seed"] == seed and
                             t["name"] == (STD if method == STD else ZERO))
            if resume and valid_b2_checkpoint(width, seed, method,
                                              reference["training_hspec_bin_fractions"]):
                continue
            if src is None:
                src = coco("train2017", 4000, 120, uint8=True).cuda()
            if bank is None:
                bank = physical("Rayleigh", STEPS * BATCH, 8123 + idx).view(STEPS, BATCH, 4, 1)
            train_one(src, bank, seed, width, method, reference["training_hspec_bin_fractions"])


PHYSICAL = CHANNEL_KEYS[6:]
STALE = [CHANNEL_KEYS[i] for i in (0, 6, 8, 10)]
RHOS = [1.0, 0.9, 0.7, 0.0]
PILOTS = ["perfect", "-20", "-10"]
RATES = ["1/24", "1/12", "1/6"]
SEMANTIC = "semantic_only_aging"
JOINT = "joint_precoder_and_semantic_aging"
PRIMARY = METRICS[:4]


def design():
    """Define score axes and paired contrasts before reading outcomes."""
    def table(channels, labels, pairs, metrics=PRIMARY):
        return dict(channels=channels, labels=labels, metrics=metrics, pairs=pairs)

    def sweep(channels, levels):
        labels = [f"{level}/{m}" for level in levels for m in CORE]
        pairs = []
        for i in range(0, len(labels), 3):
            pairs.extend([[i + 2, i], [i + 2, i + 1]])
            if i:
                pairs.extend([[i + j, i - 3 + j] for j in range(3)])
                if i > 3:
                    pairs.extend([[i + j, j] for j in range(3)])
        return table(channels, labels, pairs)

    wf_metrics = [p + k for p in ("eq_", "wf_") for k in PRIMARY] + ["wf_gain_db"]
    return {
        "bit_budget": table(CHANNEL_KEYS, BITS, [[3, i] for i in (0, 1, 2, 4, 5)] + [[1, 0]]),
        "ber_sweep": table(CHANNEL_KEYS, [STD, ZERO, "BER=0", "BER=0.05", "BER=0.15"],
                           [[i, j] for i in (2, 3, 4) for j in range(min(i, 3))]),
        SEMANTIC: sweep(PHYSICAL, RHOS),
        JOINT: sweep(PHYSICAL, RHOS),
        "stale_bin_mismatch": table(STALE, ["current", "q=0", "q=1", "q=2", "q=3"],
                                    [[i, 0] for i in range(1, 5)], ["psnr", "lpips_alex"]),
        "pilot_csi": sweep(PHYSICAL, PILOTS),
        "waterfilling": table(CHANNEL_KEYS, CORE, [[2, 0], [2, 1], [1, 0]], wf_metrics),
        "multi_cbr": sweep(CHANNEL_KEYS, RATES),
    }


def summary(seed_means, draws, pairs):
    """All matrices use the label and metric axes in the table header."""
    pos, neg = np.array(pairs).T
    def stats(s, b):
        return dict(seed_mean=s.mean(0).tolist(), seed_std=s.std(0, ddof=1).tolist(),
                    mean_95=np.percentile(b, [2.5, 97.5], axis=0).transpose(1, 2, 0).tolist())
    return dict(per_seed_means=seed_means.tolist(), **stats(seed_means, draws),
                paired=stats(seed_means[:, pos] - seed_means[:, neg], draws[:, pos] - draws[:, neg]))


def summarize(spec, cells):
    rows, averages = [], {}
    for channel in spec["channels"]:
        strata = []
        for idx, dataset in enumerate(DATASETS):
            values = []
            for snr in SNRS:
                tag, x = cells[dataset, channel, snr]
                values.append(x)
                rows.append(dict(dataset=dataset, channel=channel, snr=snr, tag=tag, n=len(x),
                                 **summary(x.mean(0), resample(x.mean(1), 42), spec["pairs"])))
            images_mean = np.mean(values, 0)
            strata.append((images_mean.mean(0), resample(images_mean.mean(1), 180 + idx)))
        averages[channel] = tuple(np.mean(group, 0) for group in zip(*strata))
    groups = {k: [k] for k in spec["channels"]}
    if spec["channels"] == CHANNEL_KEYS:
        groups.update(REGIMES)
    else:
        groups["regime/Physical5" if spec["channels"] == PHYSICAL else "regime/Mismatch4"] = spec["channels"]
    macro = {}
    for name, members in groups.items():
        means, draws = [np.mean(group, 0) for group in zip(*(averages[k] for k in members))]
        macro[name] = dict(channels=members, **summary(means, draws, spec["pairs"]))
    return dict(**spec, cells=rows, macro=macro)


def load_model(width, seed, method, expected_bins=None):
    if width == 8 and method in METHODS:
        if not valid_b1_checkpoint(seed, METHODS.index(method)):
            raise RuntimeError(f"Invalid B1 checkpoint for seed={seed}, method={method}")
    elif not valid_b2_checkpoint(width, seed, method, expected_bins):
        raise RuntimeError(
            f"Invalid or incomplete B2 checkpoint/trace for width={width}, "
            f"seed={seed}, method={method}; run training before evaluation."
        )
    model = build(width, method)
    state = torch.load(paths(width, seed, method)[0], map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.eval().requires_grad_(False)


def write_cache(tag, **data):
    temp = CACHE / (tag + ".tmp")
    with temp.open("wb") as f:
        np.savez(f, tag=tag, **data)
    temp.replace(CACHE / (tag + ".npz"))


DATASET_COUNTS = {"coco120": 120, "test150": 150, "kodak256": 24, "openimages100": 100}


def read_b2_cache(path, tag, signature, dataset, spec):
    """Validate a cached B2 cell archive; return None on corruption or schema mismatch."""
    if not path.is_file():
        return None
    try:
        with np.load(path) as f:
            if (f["tag"].item() != tag or f["signature"].item() != signature
                    or f["seeds"].tolist() != SEEDS
                    or f["labels"].tolist() != spec["labels"]
                    or f["metrics"].tolist() != spec["metrics"]):
                return None
            peak = int(f["peak_reserved_bytes"])
            if not 0 <= peak < 18_000_000_000:
                return None
            values = f["values"]
        expected_shape = (DATASET_COUNTS[dataset], len(SEEDS),
                          len(spec["labels"]), len(spec["metrics"]))
        if (values.shape != expected_shape
                or values.dtype != np.float64 or not np.isfinite(values).all()):
            return None
        return values, peak
    except (OSError, EOFError, BadZipFile, KeyError, ValueError, TypeError, IndexError):
        return None


def diagnostics(models):
    grid = torch.linspace(0, 1, 101, device="cuda")
    names, rotations = [], []
    for (width, seed, method), model in models.items():
        if isinstance(model, KappaConvNeXtMIMOJSCC):
            names.append(paths(width, seed, method)[0].name)
            rotations.append(model.cayley(grid).double().cpu().numpy())
    rotations = np.stack(rotations)
    norms = np.linalg.norm(rotations - np.eye(4), axis=(-2, -1))
    write_cache("b2_cayley", grid=grid.cpu().numpy(), names=names, rotations=rotations)
    return dict(h=grid.tolist(), frobenius=dict(zip(names, norms.tolist())))


class Link:
    """One dataset, with common noise, reference features and encoded packet banks."""
    def __init__(self, idx, evaluator, models):
        self.idx, self.ev, self.models = idx, evaluator, models
        self.x = images(DATASETS[idx]).cuda()
        self.ref = references(evaluator, self.x)
        noise = common_draws(self.x, idx)[0]
        extra = cn((len(self.x), 4, 1365), "cuda", self.generator(100902 + idx))
        self.noise = {4: noise[..., :682], 8: noise, 16: torch.cat((noise, extra), -1)}
        self.packets = {}
        self.rows = torch.arange(len(self.x), device="cuda")
        for key, model in models.items():
            method = key[2]
            if method == INF:
                continue  # Continuous scores are taken directly from the B1 cache.
            if method in FEEDBACK:
                levels = 2**FEEDBACK[method]
                bank = torch.stack([encode(model, self.x, self.x.new_full(
                    (len(self.x),), (q + 0.5) / levels)) for q in range(levels)])
            else:
                dummy = self.x.new_full((len(self.x),), 0.5) if method == DUMMY else None
                bank = encode(model, self.x, dummy)
            self.packets[key] = bank

    @staticmethod
    def generator(seed):
        return torch.Generator(device="cuda").manual_seed(seed)

    def channel(self, j):
        self.j = j
        self.s = spectrum(CHANNELS_11[j], len(self.x), self.idx)
        self.h = spectral_entropy(self.s)
        self.q = (4 * quantize_entropy(self.h, 2)).long()
        if j < 6:
            return
        kind = CHANNELS_11[j][1]
        fb, _ = aged_channels(kind, len(self.x), 245 + self.idx, 1.)
        torch.testing.assert_close(torch.linalg.svdvals(fb), self.s)
        u, _, vh = torch.linalg.svd(fb.cdouble())
        # The same antenna-domain noise for all stale precoders projects to B1
        # packet-indexed noise at perfect feedback. Keep the LoS term stationary.
        self.antenna = u @ self.noise[8].cdouble()
        self.aged = []
        for rho in RHOS[1:]:
            _, tx = aged_channels(kind, len(self.x), 245 + self.idx, rho)
            self.aged.append((torch.linalg.svdvals(tx), tx.cdouble() @ vh.mH))
        self.pilots = []
        for db in PILOTS[1:]:
            nmse = 10**(int(db)/10)
            est = pilot_estimate(fb, nmse, self.generator(7200 + self.idx))
            uh, sh, vh = torch.linalg.svd(est.cdouble())
            projected = uh.mH @ fb.cdouble() @ vh.mH
            q = (4 * quantize_entropy(spectral_entropy(sh), 2)).long()
            self.pilots.append((q, projected, sh[..., None], nmse, uh.mH @ self.antenna))

    def score(self, method, width=8, q=None, gain=None, g=None, pilot=None, fast=False):
        if method in FEEDBACK and q is None:
            levels = 2**FEEDBACK[method]
            q = (quantize_entropy(self.h, FEEDBACK[method]) * levels).long()
        scores = []
        for seed in SEEDS:
            key = width, seed, method
            model, z = self.models[key], self.packets[key]
            if method in FEEDBACK:
                z = z[q, self.rows]
            if g is not None:
                w, r = matrix_lmmse(z, g, self.n0, self.antenna)
            elif pilot is not None:
                _, mixing, sh, nmse, noise = pilot
                w, r = pilot_observe(z, mixing, sh, self.n0, nmse, noise)
            else:
                s = self.s if gain is None else gain
                w, r = observe(z, s[..., None], self.n0, self.noise[width])
            zw, re = model.restore(w, r, 256)
            parts = []
            for sl, x in chunks(self.x):
                y = model.decode(zw[sl], re[sl], 256)
                if fast:
                    with torch.autocast("cuda", dtype=torch.float16):
                        lp = self.ev.lp(x, y, normalize=True).float().flatten()
                    parts.append(torch.stack([psnr(x, y), lp], -1))
                else:
                    metrics = self.ev(x, y, self.ref[sl], full=True)
                    parts.append(torch.stack([metrics[k] for k in PRIMARY], -1))
            scores.append(torch.cat(parts))
        return torch.stack(scores, 1).double()

    def cell(self, name, snr, baseline):
        self.n0 = 10**(-snr/10)
        core = [baseline[m] for m in CORE]
        if name == "bit_budget":
            data = [baseline[m] if m in baseline else self.score(m) for m in BITS]
        elif name == "ber_sweep":
            data = core.copy()
            for ber in (0.05, 0.15):
                seed = 5200 + 100*self.idx + 3*self.j + SNRS.index(snr)
                q, _ = corrupt_quantized_entropy(self.q, 2, ber, self.generator(seed))
                data.append(self.score(TWO, q=q))
        elif name == "stale_bin_mismatch":
            data = [baseline[TWO][..., [0, 2]]] + [self.score(TWO, q=q, fast=True) for q in range(4)]
        elif name in (SEMANTIC, JOINT):
            # At rho=1 both reduce analytically to B1 (unit-tested).
            data = core.copy()
            for s_tx, g in self.aged:
                for method in CORE:
                    data.append(self.score(method, q=self.q, gain=s_tx,
                                           g=g if name == JOINT else None))
        elif name == "pilot_csi":
            data = core.copy()
            for pilot in self.pilots:
                data.extend(self.score(m, q=pilot[0], pilot=pilot) for m in CORE)
        elif name == "waterfilling":
            p = waterfill_exact(self.s, self.n0)
            torch.testing.assert_close(p.sum(-1), torch.full_like(p[:, 0], 4.))
            data = []
            for method, eq in zip(CORE, core):
                wf = self.score(method, gain=self.s * p.sqrt())
                data.append(torch.cat([eq, wf, wf[..., :1] - eq[..., :1]], -1))
        elif name == "multi_cbr":
            data = [baseline[m] if w == 8 else self.score(m, w) for w in (4, 8, 16) for m in CORE]
        else:
            raise ValueError(name)
        return torch.stack(data, 2).cpu().numpy()


def tasks(dataset, j, specs):
    channel = CHANNEL_KEYS[j]
    for snr in SNRS:
        base = f"{dataset}_{channel.replace('/', '_')}_{snr}"
        for name, spec in specs.items():
            if channel in spec["channels"]:
                yield name, snr, base, f"b2_{name}_{base}"


@torch.inference_mode()
def evaluate(resume):
    import hashlib

    # Training may take hours. Recheck the anchors before signing or reusing cells.
    require_b1()
    baseline = json.loads(RESULT.read_text())["training"]
    bins_for = {
        (seed, m): next(t["training_hspec_bin_fractions"] for t in baseline
                        if t["seed"] == seed and t["name"] == (STD if m == STD else ZERO))
        for seed in SEEDS for _, m in TRAIN
    }
    specs = design()
    keys = [(w, seed, m) for seed in SEEDS for w, m in TRAIN + [(8, m) for m in CORE + [INF]]]
    models = {key: load_model(*key, bins_for.get((key[1], key[2]))) for key in keys}
    training = [json.loads(paths(w, seed, m)[1].read_text())
                for seed in SEEDS for w, m in TRAIN]
    digest = hashlib.sha256(b"B2-v1")
    digest.update(RESULT.read_bytes())
    for key in keys:
        digest.update(paths(*key)[0].read_bytes())
    signature = digest.hexdigest()
    result = dict(
        seeds=SEEDS, datasets=DATASETS, snrs=SNRS, channels=CHANNEL_KEYS, core_methods=CORE,
        steps=STEPS, batch=BATCH, training=training, signature=signature,
        parameters={str(w): {m: sum(p.numel() for p in models[w, SEEDS[0], m].parameters())
                             for m in (CORE if w != 8 else [STD] + BITS)} for w in (4, 8, 16)},
        symbols={"4": 682, "8": 1365, "16": 2730}, cayley_diagnostics=diagnostics(models),
        inference="Values axes [image,seed,label,metric]. Pairs [i,j] mean label i minus j. "
                  "2000 image bootstraps, percentiles 2.5/97.5, seed 42 per cell. "
                  "Macro averages SNRs and member channels within image, uses RNG 180 + "
                  "dataset index, and weights datasets equally. Seed SD uses ddof=1.",
        protocol="B1 anchors reused exactly. B1 RNG draws of 300 symbols retained per step. "
                 "Width 4 uses the first half, width 16 adds an independent half seeded "
                 "100000 + training seed (evaluation 100902 + dataset index). "
                 "BER uses Gray flips, seed 5200 + 100*dataset_idx + 3*channel_idx + snr_idx. "
                 "Aging uses AR(1) on Gaussian factors, deterministic Rician LoS, common "
                 "antenna noise U_fb eta. Pilot error seed 7200 + dataset_idx, variance "
                 "NMSE/4 per entry, shrinkage denominator s_hat^2 + N0 + NMSE.",
        peak_reserved_bytes=max(t["peak_reserved_bytes"] for t in training),
    )
    evaluator = None
    cells = {name: {} for name in specs}
    for idx, dataset in enumerate(DATASETS):
        link = None
        entropy = []
        for j, channel in enumerate(CHANNEL_KEYS):
            ready = False
            for name, snr, base, tag in tasks(dataset, j, specs):
                spec = specs[name]
                path = CACHE / (tag + ".npz")
                values = None
                if resume:
                    cached = read_b2_cache(path, tag, signature, dataset, spec)
                    if cached is not None:
                        values, cached_peak = cached
                        result["peak_reserved_bytes"] = max(result["peak_reserved_bytes"],
                                                            cached_peak)
                if values is None:
                    if link is None:
                        if evaluator is None:
                            evaluator = Evaluator()
                        link = Link(idx, evaluator, models)
                    if not ready:
                        link.channel(j)
                        ready = True
                    with np.load(CACHE / f"b1_{base}.npz") as f:
                        ref = torch.from_numpy(f["values"][..., :4]).cuda()
                    baseline = {m: ref[:, :, METHODS.index(m)] for m in CORE + [INF]}
                    values = link.cell(name, snr, baseline)
                    write_cache(tag, values=values, seeds=SEEDS, labels=spec["labels"],
                                metrics=spec["metrics"], signature=signature,
                                peak_reserved_bytes=torch.cuda.max_memory_reserved())
                assert values.shape[1:] == (3, len(spec["labels"]), len(spec["metrics"]))
                assert np.isfinite(values).all() and values.dtype == np.float64
                cells[name][dataset, channel, snr] = (tag, values)
            entropy.append(spectral_entropy(spectrum(CHANNELS_11[j], len(values), idx)).cpu().numpy())
            log(dataset, channel, sum(map(len, cells.values())), "cells")
        write_cache("b2_entropy_" + dataset, values=np.stack(entropy, 1), channels=CHANNEL_KEYS)
    result["openimages100_sha256"] = manifest_sha256()
    for name, spec in specs.items():
        dest = result.setdefault("temporal_aging", {}) if name in (JOINT, SEMANTIC) else result
        dest[name] = summarize(spec, cells[name])
    result["peak_reserved_bytes"] = max(result["peak_reserved_bytes"], torch.cuda.max_memory_reserved())
    assert result["peak_reserved_bytes"] < 18_000_000_000
    temp = CACHE / OUTPUT.name
    temp.write_text(json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n")
    temp.replace(OUTPUT)
    log(OUTPUT.name, sum(map(len, cells.values())), "cells")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["train", "eval", "all"], default="all")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    setup_trackB()
    if args.stage != "eval":
        train(args.resume)
    if args.stage != "train":
        evaluate(args.resume)


if __name__ == "__main__":
    main()
