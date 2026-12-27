"""Study C1. All image, channel and model selection precedes transfer evaluation."""
import argparse
import hashlib
import json
import time
from zipfile import BadZipFile

import numpy as np
import torch
import torch.nn.functional as F

from trackC_adardp import DOMAINS, METHODS, METRICS, Run, save_npz, setup
from trackC_adardp.channels import CHANNEL_SEEDS, DIAGNOSTICS
from trackC_adardp.endpoints import Engine, blend, concatenate, grid_costs, patch_scores, stream
from trackC_adardp.gates import features, fit_domain, load_gates, patch_features, smooth
from trackC_adardp.matching import contrast, probe_stats, table


@torch.no_grad()
def probe(engine, data, name):
    path = engine.run.cache(name+"_probe", "npz")
    if not path.exists():
        sums, counts, curves = [], [], []
        for b in stream(data):
            sinr = b["sinr"][..., 0]
            mask = torch.stack((sinr <= 10**0.3, sinr >= 10**1.2), 1)
            counts.append(mask.sum((-2,-1)).cpu())
            scores = torch.stack([patch_scores(engine.ev, b["x"], b[k])
                                  for k in ("mu", "g_fix", "g")], 1)
            sums.append(torch.einsum("bmchw,brhw->bmrc", scores.double(), mask.double()).cpu())
            curves.append(torch.stack([grid_costs(engine.vae, engine.ev, dict(b, g=b[k]),
                                                  DOMAINS[0], engine.run.grid)[1]
                                       for k in ("g_fix", "g")], 1).cpu())
        save_npz(path, regions=torch.cat(sums).numpy(), counts=torch.cat(counts).numpy(),
                 curves=torch.cat(curves).double().numpy(), t0=data["t0"].numpy())
    with np.load(path) as raw:
        result = probe_stats(raw["regions"], raw["curves"], raw["counts"], raw["t0"])
    print(name, "weak/clean [MSE, LPIPS]", result["regions"], flush=True)
    return dict(file=path.name, endpoints=[METHODS[0], "Gen-GlobalFixed35", "Gen-NoiseMatched"],
                bins=["weak", "clean"], metrics=["mse", "lpips_alex"], **result)


def gate_maps(b, domain, fit, cost, levels, grid):
    """Return shared maps and per-seed policy maps at the blending resolution."""
    scalar, gates = fit
    size = b["mu" if domain == DOMAINS[0] else "fid"].shape[-2:]
    lams = levels[None, :, None, None]
    oracle = (cost[:, None, :, 0] + lams[:, :, None]*cost[:, None, :, 1]).argmin(2)/grid
    shared = {2: scalar[None, :, None, None].expand(len(oracle), -1, *size), 8: smooth(oracle, size)}
    f, patch = features(b, domain), patch_features(b)
    for seed, models in gates.items():
        maps = dict(shared)
        maps[7] = F.interpolate(models[-1](patch, lams)[0], size=size, mode="nearest")
        for i, net in enumerate(models[:-1], 3):
            maps[i] = torch.cat([net(f, lam.expand(len(f))) for lam in levels], 1)
        yield seed, maps


def metrics(engine, x, y, ref, alpha):
    m = engine.ev(x, y, ref, full=False)
    m.update(mse=(x-y).square().mean((1,2,3)), alpha=alpha.flatten(1).mean(1))
    return torch.stack([m[k] for k in METRICS], 1)


@torch.no_grad()
def score_batch(engine, b, domain, fit):
    run = engine.run
    x = b["x"]
    levels = x.new_tensor(run.lams)
    ref = engine.ev.features(x)
    cost, _ = grid_costs(engine.vae, engine.ev, b, domain, run.grid, scalar=False)
    output = x.new_empty(len(run.seeds), len(x), 9, len(levels), 6)
    for j, key in enumerate(("mu", "g")):
        output[:, :, j] = metrics(engine, x, b[key], ref, x.new_full((len(x),1), j))[:, None]
    # Shared scalar, oracle and endpoint reconstructions are evaluated once.
    tasks = []
    for si, (_, maps) in enumerate(gate_maps(b, domain, fit, cost, levels, run.grid)):
        for method, alpha in maps.items():
            if si and method in (2, 8):
                continue
            tasks.extend((si, method, j, a) for j, a in enumerate(alpha.split(1, dim=1)))
    chunk = max(1, (16 if x.shape[-1] == 256 else 4) // len(x))
    for start in range(0, len(tasks), chunk):
        group = tasks[start:start+chunk]
        alpha = torch.cat([a for *_, a in group])
        # Each task contains a full batch, but saturation is image-specific.
        # Copy endpoint scores before selecting the images that need a decode.
        low, high = torch.aminmax(alpha.flatten(1), dim=1)
        image = torch.arange(len(x), device=x.device).repeat(len(group))
        vals = output[0, image, (low == 1).long(), 0]
        active = torch.nonzero((high != 0) & (low != 1)).flatten()
        if active.numel():
            ids = image[active]
            keys = ("mu", "g") if domain == DOMAINS[0] else ("fid", "gen")
            y = blend(engine.vae, {k: b[k][ids] for k in keys}, domain, alpha[active])
            mixed = metrics(engine, x[ids], y, ref[ids], alpha[active])
            # A nearly constant map can have a float32 mean rounding to one.
            # Reserve the exact boundary values for truly constant endpoints.
            limits = torch.finfo(mixed.dtype)
            mixed[:, -1].clamp_(limits.tiny, 1-limits.eps/2)
            vals[active] = mixed
        for (si, m, j, _), v in zip(group, vals.split(len(x))):
            output[si, :, m, j] = v
    for m in (2, 8):
        output[1:, :, m] = output[:1, :, m]
    return output.double().cpu().numpy()


def score_fingerprint(run, key, domain):
    """Hash small checkpoints in full, and identify the large atomic endpoint by stat."""
    endpoint = run.cache(key+"_endpoints")
    stat = endpoint.stat()
    metadata = dict(version=1, domain=domain, seeds=run.seeds, lams=run.lams, grid=run.grid,
                    methods=METHODS, metrics=METRICS,
                    endpoint=[endpoint.name, stat.st_size, stat.st_mtime_ns])
    digest = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode())
    family = domain.split("-")[0]
    names = [family+"_scalar"] + [f"{family}_{s}_{m}" for s in run.seeds for m in range(3, 8)]
    for name in names:
        digest.update(hashlib.sha256(run.checkpoint(name).read_bytes()).digest())
    return digest.hexdigest()


def cached_values(path, shape, **metadata):
    """Legacy, incomplete or incompatible scores are cache misses."""
    try:
        with np.load(path, allow_pickle=False) as raw:
            if any(not np.array_equal(raw[k], value) for k, value in metadata.items()):
                return None
            values = raw["values"]
            if values.shape == shape and np.isfinite(values).all():
                return values
    except (FileNotFoundError, KeyError, ValueError, EOFError, BadZipFile):
        pass
    return None


def cache_summary(path, **arrays):
    """Refresh derived summaries when the underlying values or metadata change."""
    if path.exists():
        with np.load(path) as saved:
            if all(k in saved and np.array_equal(saved[k], v) for k, v in arrays.items()):
                return
    save_npz(path, **arrays)


def score(engine, data, key, domain, fit):
    run = engine.run
    prefix = key+"_"+domain.split("-")[0]
    fingerprint = score_fingerprint(run, key, domain)
    metadata = dict(fingerprint=fingerprint, methods=METHODS, metrics=METRICS)
    files = [[run.cache(f"{prefix}_{s}_{j}", "npz") for j in range(len(run.lams))]
             for s in run.seeds]
    shape = (len(data["x"]), len(METHODS), len(METRICS))
    cached = [[cached_values(p, shape, **metadata, seed=s, lam=lam)
               for p, lam in zip(row, run.lams)] for row, s in zip(files, run.seeds)]
    if all(v is not None for row in cached for v in row):
        scores = np.stack([np.stack(row, 2) for row in cached])
    else:
        parts = []
        for i, b in enumerate(stream(data)):
            shard = run.cache(f"{prefix}_batch{i}", "npz")
            batch_meta = dict(fingerprint=fingerprint, batch=i, seeds=run.seeds, lams=run.lams)
            batch_shape = (len(run.seeds), len(b["x"]), len(METHODS), len(run.lams), len(METRICS))
            values = cached_values(shard, batch_shape, **batch_meta)
            if values is None:
                values = score_batch(engine, b, domain, fit)
                save_npz(shard, values=values, **batch_meta)
            parts.append(values)
        scores = np.concatenate(parts, 1)
        for i, row in enumerate(files):
            for j, path in enumerate(row):
                save_npz(path, values=scores[i, :, :, j], **metadata,
                         seed=run.seeds[i], lam=run.lams[j])
    average = run.cache(prefix+"_average", "npz")
    cache_summary(average, values=scores.mean(0), **metadata, seeds=run.seeds, lams=run.lams)
    return scores, dict(files=[[p.name for p in row] for row in files], average=average.name,
                        **table(scores))


def evaluate(engine, data, key, fits):
    path = engine.run.cache(key+"_link", "npz")
    cache_summary(path, **{k: data[k].numpy() for k in ("sinr","n0","err","gain","diag","t0")})
    result = dict(link=path.name, n=len(data["x"]),
                  diagnostics=dict(zip(DIAGNOSTICS, data["diag"].double().mean(0).tolist())))
    scores = {}
    for domain in DOMAINS:
        scores[domain], result[domain] = score(engine, data, key, domain, fits[domain])
    result["latent_minus_pixel"] = contrast(*scores.values())
    print("scored", key, flush=True)
    return scores, result


def header(engine):
    return dict(calibration=engine.calibration, cells={},
                layout="rows [method, lambda, metric], alpha [method, lambda], matched methods 2..8; "
                       "binding rows per seed then estimate. CIs resample images after averaging seeds.")


def seed_range(role, size):
    """Inclusive seed bounds. Only fidelity training advances once per step."""
    first = CHANNEL_SEEDS[role]
    stride = 1 if role == "fidelity" else 4
    return dict(first=first, last=first + (size-1)//stride*stride, stride=stride)


def main(smoke):
    start = time.monotonic()
    setup()
    run = Run(smoke)
    engine = Engine(run, train=True)
    result = header(engine)
    result.update(training={}, probes={})
    sizes = dict(calibration=engine.calibration["n"], fidelity=engine.calibration["steps"],
                 train0=4 if smoke else 800, train1=4 if smoke else 800,
                 ofdm_inhomog=2 if smoke else 150, mixed_iid=2 if smoke else 150,
                 c2=2 if smoke else 150)
    result["channel_seed_ranges"] = {role: seed_range(role, n) for role, n in sizes.items()}
    for name in (["coco_fit240", "coco120"] if smoke else ["coco_fit240", "coco120", "test150"]):
        role = "calibration" if name == "coco_fit240" else "ofdm_inhomog"
        data = engine.endpoints(name, name+"_ofdm_inhomog", CHANNEL_SEEDS[role], probe=True)
        result["probes"][name] = probe(engine, data, name)
        del data
    train = concatenate([engine.endpoints("coco_train800", f"train{i}", CHANNEL_SEEDS[f"train{i}"])
                         for i in range(2)])
    with torch.no_grad():
        sample = next(stream(train))
        for a in (0., 1.):
            assert torch.equal(blend(engine.vae, sample, DOMAINS[0], a),
                               blend(engine.vae, sample, DOMAINS[1], a))
        del sample
    fits = {}
    for domain in DOMAINS:
        result["training"][domain] = fit_domain(engine, train, domain)
        torch.cuda.empty_cache()
        fits[domain] = load_gates(run, domain)
    del train
    tasks = [(n, "ofdm_inhomog") for n in ["coco120", "test150", "kodak512", "openimages512"]]
    tasks += [(n, "mixed_iid") for n in ("coco120", "test150")]
    for name, mode in tasks:
        if smoke and name != "coco120":
            continue
        key = name+"_"+mode
        data = engine.endpoints(name, key, CHANNEL_SEEDS[mode], mode)
        if name == "openimages512":
            result["openimages"] = engine.source(name)[2]
        _, result["cells"][key] = evaluate(engine, data, key, fits)
        result["cells"][key]["channel_seeds"] = seed_range(mode, len(data["x"]))
        run.progress("c1", result)
        del data
    run.finish("c1", result)
    print("C1 seconds", time.monotonic()-start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    main(parser.parse_args().smoke)
