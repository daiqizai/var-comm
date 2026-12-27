"""Frozen waveform, band magnitude, oracle residual and blind readouts."""

from functools import lru_cache
import numpy as np
from scipy.fft import rfft
from scipy.signal.windows import hann

BANDS = (0, 250, 500, 1000, 2000, 4000, 12001)
SEED = 20261228
DBS = (-6, -12, -18, -21, -24, -27, -30)
B1 = (-12, -18, -24)
DEPTHS = (2, 4, 8)


@lru_cache(None)
def windows(n):
    return hann(n, sym=False), np.searchsorted(np.fft.rfftfreq(n, 1 / 24000), BANDS)


def stft(x, n):
    win, edges = windows(n)
    z = np.lib.stride_tricks.sliding_window_view(x, n, axis=-1)[..., :: n // 2, :]
    return rfft(z * win) / n**0.5, edges


def bands(x):
    vectors = []
    for n in (600, 2400):
        z, edges = stft(x, n)
        e = np.add.reduceat(abs(z) ** 2, edges[:-1], axis=-1)
        vectors.append(np.sqrt(e).reshape(len(x), -1))
    return np.concatenate(vectors, axis=1)


def projection(y, x):
    return float(np.dot(y, x) / max(x @ x, 1e-30))


def corr(y, x):
    return float(y @ x / max(np.linalg.norm(x) * np.linalg.norm(y), 1e-30))


def gains(x, y, u, a, ex):
    ds = (y[0] - y[1]) / 2
    weak = projection((y[2] - y[3]) / (2 * a), u)
    strong = projection(ds, u)
    isolated = projection((y[4] - y[5]) / (2 * a), u)
    ey = bands(y)
    # Radial differences from the zero-target baseline. Direct + vs - magnitude
    # subtraction would make both roles identical for sign-equivariant codecs.
    es, ew = (
        projection((ey[i : i + 2] - ey[j]).ravel(), (ex[i : i + 2] - ex[j]).ravel())
        for i, j in ((0, 6), (2, 7))
    )
    # Strong role fidelity is evaluated on the central waveform response.
    spec = rfft(np.stack([ds, u]))[:, 8000:16000].view(float)
    return dict(
        G_strong=strong,
        G_weak=weak,
        D=strong - weak,
        S=1 - weak / max(strong, 1e-6),
        G_isolated=isolated,
        q_over_isolated=weak / max(isolated, 1e-6),
        G_env_strong=es,
        G_env_weak=ew,
        D_env=es - ew,
        corr_strong=corr(ds, u),
        rms_bias_db=float(10 * np.log10(max(ds @ ds, 1e-30) / (u @ u))),
        corr_4_8kHz=corr(*spec),
        MSE_mix=float(np.mean((x[2] - y[2]) ** 2)),
    )


def blind(x):
    """Same fixed map for all eight candidates and the received waveform."""
    pre = np.r_[x[0], x[1:] - 0.97 * x[:-1]]
    features = []
    for n in (600, 2400):
        z, edges = stft(pre, n)
        for a, b in zip(edges, edges[1:]):
            cell = abs(z[:, a:b])
            centered = cell.ravel() - cell.mean()
            features.append(centered / max(np.linalg.norm(centered), 1e-20))
    return np.concatenate(features) / np.sqrt(len(features))


def identify(received, bank):
    scores = bank @ blind(received)
    rank = 1 + int(np.sum(scores[1:] >= scores[0]))
    return dict(
        scores=scores.tolist(),
        M=float(scores[0] - scores[1:].max()),
        Acc8=int(rank == 1),
        MRR=1 / rank,
    )


class Residual:
    """Cache the clean strong direction for offline evaluation only."""

    def __init__(self, v):
        self.info = []
        for n in (600, 2400):
            z, edges = stft(v, n)
            self.info.append((n, z, edges, np.add.reduceat(abs(z) ** 2, edges[:-1], axis=1)))

    def orth(self, x):
        result = []
        for n, v, edges, power in self.info:
            z, _ = stft(x, n)
            numer = np.add.reduceat(v.conj() * z, edges[:-1], axis=1)
            z -= v * np.repeat(numer / (power + 1e-24), np.diff(edges), axis=1)
            result.append(z.ravel())
        return np.concatenate(result).view(float)


def recovery(r, t):
    return float(2 * (r @ t) / max(r @ r + t @ t, 1e-30))


def features(x):
    """Log spectral statistics, modulation entropy, energy floor and periodicity."""
    z, _ = stft(x, 1200)
    p = abs(z) ** 2 + 1e-18
    rms = np.sqrt(p.sum(axis=1))
    mod = abs(rfft(rms - rms.mean()))[1:] ** 2 + 1e-18
    mod /= mod.sum()
    ac = np.fft.irfft(p)
    peak = np.max(ac[:, 60:300], axis=1) / ac[:, 0]
    out = [np.log(np.percentile(rms, 10) / np.percentile(rms, 90)), -mod @ np.log(mod)]
    for q in [
        peak,
        np.log(rms),
        *(
            np.log(p[:, i:j]).mean(axis=1) - np.log(p[:, i:j].mean(axis=1))
            for i, j in ((1, 50), (50, 200), (200, 600))
        ),
    ]:
        out.extend([q.mean(), q.std(), np.abs(np.diff(q)).mean()])
    return np.asarray(out).tolist()
