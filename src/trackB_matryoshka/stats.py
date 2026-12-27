"""Paired image uncertainty and independent training-seed dispersion for B1."""

from functools import lru_cache

import numpy as np

from .channels_ext import CHANNELS_11
from .config import DATASETS, METHODS, METRICS, SEEDS, SNRS

CHANNEL_KEYS = [f"{family}/{kind}" for family, kind, _ in CHANNELS_11]
REGIMES = {
    "regime/HighEntropy_BalancedRayleighModerate": [
        "norm/Balanced", "physical/Rayleigh", "norm/Moderate",
    ],
    "regime/MidEntropy_Rank2Kron07FixedMod": [
        "norm/Rank2", "physical/Kron0.7", "fixed/Moderate",
    ],
    "regime/LowEntropy_Collapsed5": [
        "norm/Rank1", "fixed/Rank1", "physical/Kron0.92", "physical/Rician", "physical/Keyhole",
    ],
    "regime/All11Channels": CHANNEL_KEYS,
}
TARGET = 4


@lru_cache(None)
def bootstrap_counts(n, seed):
    indices = np.random.default_rng(seed).integers(n, size=(2000, n))
    return np.array([np.bincount(idx, minlength=n) for idx in indices], float) / n


def resample(images, seed):
    counts = bootstrap_counts(len(images), seed)
    return (counts @ images.reshape(len(images), -1)).reshape(len(counts), *images.shape[1:])


def bounds(draws):
    return np.quantile(draws, [0.025, 0.975], axis=0).transpose(1, 2, 0)


def named(array, exclude=None):
    return {name: dict(zip(METRICS, row.tolist())) for i, (name, row)
            in enumerate(zip(METHODS, array)) if i != exclude}


def summaries(seeds, draws):
    return dict(per_seed_means=[named(v) for v in seeds],
                seed_mean=named(seeds.mean(0)), seed_std=named(seeds.std(0, ddof=1)),
                mean_95=named(bounds(draws)))


def cell_stats(values, **metadata):
    if (values.shape[1:] != (len(SEEDS), len(METHODS), len(METRICS))
            or values.dtype != np.float64 or not np.isfinite(values).all()):
        raise ValueError(metadata)
    draws = resample(values.mean(1), 42)
    paired = bounds(draws[:, TARGET:TARGET + 1] - draws)
    return dict(**metadata, n=len(values), target=METHODS[TARGET],
                **summaries(values.mean(0), draws), paired_95_vs_target=named(paired, TARGET))


def macro_stats(cells):
    """Average SNRs and regime channels within image, then weight datasets equally.

    Keys are (dataset, family/channel, snr). Shared bootstrap counts within a
    dataset preserve all correlations between the methods and channel conditions.
    """
    channels = {}
    for channel in CHANNEL_KEYS:
        seeds, draws = [], []
        for idx, dataset in enumerate(DATASETS):
            images = np.mean([cells[dataset, channel, snr] for snr in SNRS], axis=0)
            seeds.append(images.mean(0))
            draws.append(resample(images.mean(1), 180 + idx))
        channels[channel] = np.mean(seeds, axis=0), np.mean(draws, axis=0)

    # Averaging paired bootstrap replicates commutes with the within-image mean.
    macro = {}
    for key, members in {**{k: [k] for k in CHANNEL_KEYS}, **REGIMES}.items():
        seeds = np.mean([channels[k][0] for k in members], axis=0)
        draws = np.mean([channels[k][1] for k in members], axis=0)
        contrasts = {}
        for i in (TARGET, 3, 2):
            diff = seeds[:, i:i + 1] - seeds
            ci = bounds(draws[:, i:i + 1] - draws)
            for j, comparator in enumerate(METHODS):
                if i == j or (i == 2 and j != 1):
                    continue
                name = METHODS[i] + " minus " + comparator
                metrics = {}
                for k, metric in enumerate(METRICS):
                    d = diff[:, j, k]
                    metrics[metric] = dict(mean_95=[d.mean(), *ci[j, k]],
                                           seed_std=d.std(ddof=1))
                contrasts[name] = metrics
        macro[key] = dict(channels=members, **summaries(seeds, draws), contrasts=contrasts)
    return macro
