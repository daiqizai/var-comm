"""Wave 2 paired evaluation. All rows keep the paired image as the sampling unit."""

from functools import lru_cache

import numpy as np
import torch

from .wave import CACHE, OUT, log, save


@lru_cache(None)
def counts(n):
    draws = np.random.default_rng(42).integers(n, size=(2000, n))
    return np.array([np.bincount(d, minlength=n) for d in draws], float) / n


def paired(x):
    x = np.asarray(x, dtype=float)
    draws = counts(len(x)) @ x.reshape(len(x), -1)
    return np.quantile(draws, [0.025, 0.975], axis=0).reshape(2, *x.shape[1:])


def record(tag, data, target, **key):
    methods = list(data)
    keys = list(data[target])
    x = torch.stack([torch.stack([data[m][k].float() for k in keys], 1) for m in methods], 1)
    x = x.double().cpu().numpy()
    if not np.isfinite(x).all():
        raise ArithmeticError(tag)
    np.savez(CACHE / (tag + ".npz"), values=x, methods=methods, metrics=keys)
    bounds = paired(x)
    ci = paired(x[:, methods.index(target), None] - x)
    return dict(
        **key,
        tag=tag,
        n=len(x),
        target=target,
        means={m: dict(zip(keys, v)) for m, v in zip(methods, x.mean(0))},
        mean_95={m: dict(zip(keys, bounds[:, j].T.tolist())) for j, m in enumerate(methods)},
        paired_95={
            m: dict(zip(keys, ci[:, j].T.tolist())) for j, m in enumerate(methods) if m != target
        },
    )


def finish(filename, result):
    result["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    save(OUT / filename, result)
    log(filename, len(result["cells"]))


def physical(kind, count, seed):
    from .channels import cn, mimo

    gen = torch.Generator(device="cuda").manual_seed(seed)
    if kind == "Keyhole":
        h = cn((count, 4, 1), "cuda", gen) @ cn((count, 1, 4), "cuda", gen)
    else:
        r = float(kind[4:]) if kind.startswith("Kron") else 0.0
        h = mimo(count, rx=r, tx=r, k=10 if kind == "Rician" else 0, generator=gen)
    return torch.linalg.svdvals(h / 2)
