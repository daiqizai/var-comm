"""Exact channel enumeration. Matrices are indexed by chemical entity and panel."""
from dataclasses import dataclass
from collections import Counter
from math import ceil, gcd
from functools import reduce
import numpy as np

from implementation import codec as c
from spectra import panels, SEED
from wire import send

GRID = (0., .10, .25, .40, .55, .70, .80, .90, 1.)
P = .10
MES = .005
STRATA = ("K_le_13", "K_14_20", "K_21_32", "K_gt_32")


def panel_words(decoded):
    return np.packbits(decoded, axis=-1, bitorder="little").view("<u2").reshape(-1, 32)


@dataclass
class Scores:
    error: np.ndarray
    exact: np.ndarray
    fn: np.ndarray
    fp: np.ndarray
    trunc: np.ndarray

    def mix(self, other, p):
        return Scores(*[(1 - p) * a + p * b for a, b in zip(
            (self.error, self.exact, self.fn, self.fp, self.trunc),
            (other.error, other.exact, other.fn, other.fp, other.trunc))])

    def risk(self):
        return self.error.mean(1) / 16

    def metrics(self, k):
        d = self.risk()
        strata = np.digitize(k, [14, 21, 33])
        return dict(D=d.mean(), panel_recovery=self.exact.mean(),
                    active_FNR=self.fn.sum() / k.sum() if k.sum() else None,
                    FP_per_panel=self.fp.mean(), truncation_fraction=self.trunc.mean(),
                    by_K={name: dict(G=int((strata == i).sum()),
                                     D=d[strata == i].mean() if (strata == i).any() else None)
                          for i, name in enumerate(STRATA)})


class Experiment:
    def __init__(self, data, arrays):
        self.data = data
        self.a = arrays
        self.truth = panels(s.x for s in data)
        self.k = np.array([s.k for s in data])
        self.ctx = [s.ctx if len(arrays["counts"]) == 64 else None for s in data]
        prior = c.Model(arrays, c.PRIOR)
        self.zero = self.score(panels(c.decode_full([], ctx, prior) for ctx in self.ctx))

    def score(self, predicted, truncated=None):
        error = np.bitwise_count(predicted ^ self.truth)
        fn = np.bitwise_count(self.truth & ~predicted)
        if truncated is None:
            truncated = np.zeros(len(self.k))
        return Scores(error, error == 0, fn, error - fn, np.asarray(truncated))

    def oneway(self, method, **config):
        m = c.Model(self.a, method, **config)
        if method == c.PRIOR:
            return self.zero, self.zero
        packets, truncated = zip(*(c.encode_oneway(s, ctx, m)
                                    for s, ctx in zip(self.data, self.ctx)))
        assert all(sum(map(len, row)) == 19 for row in packets)

        def state(mask):
            return self.score(panels(c.decode_full(
                [pkt if mask & (1 << i) else None for i, pkt in enumerate(row)], ctx, m)
                for row, ctx in zip(packets, self.ctx)), truncated)

        if method == c.SPLIT:
            full = state(3)
            expected = full.mix(state(1), P).mix(state(2).mix(state(0), P), P)
        else:
            full = state(1)
            expected = full.mix(state(0), P)
        return expected, full

    def known(self):
        m = c.Model(self.a, c.KNOWN)
        pred = panel_words([[c.decode_oneway([send(1, c.panel(s.x, j))], j, ctx, m)
                             for j in range(32)] for s, ctx in zip(self.data, self.ctx)])
        assert np.array_equal(pred, self.truth)
        return self.score(pred).mix(self.zero, P)

    def interactive(self, method, grid, shift=0, **config):
        m = c.Model(self.a, method, **config)
        # The erased-query response is identical for all 32 requested panels.
        # Reuse the same physical response for that branch and all channel weights.
        received = [[c.respond(s.x, send(3, (j + shift) % 32), ctx, m) for j in range(32)]
                    for s, ctx in zip(self.data, self.ctx)]
        fallback = [c.respond(s.x, None, ctx, m) for s, ctx in zip(self.data, self.ctx)]
        assert all(len(r) == 10 for row in received for r in row) and all(len(r) == 10 for r in fallback)

        def decode(q, arrived):
            if method == c.DIAG:
                def rx(raw, j, ctx):
                    return c.diagnostic(raw, j, ctx, m, arrived)
            else:
                def rx(raw, j, ctx):
                    return c.decode_interactive(raw, j, ctx, q, m)
            return self.score(panel_words([
                [rx(row[j] if arrived else fb, j, ctx) for j in range(32)]
                for row, fb, ctx in zip(received, fallback, self.ctx)]))

        scores = {}
        for i, q in enumerate(grid):
            if i == 0 or method == c.LATENT:
                direct, lost = decode(q, True), decode(q, False)
            scores[q] = direct.mix(lost, q).mix(self.zero, P)
        c.latent.cache_clear()
        return scores


def calibrate(data, arrays):
    exp = Experiment(data, arrays)
    scores, choice = {}, {}
    for method in c.OW:
        variants = [{}]
        if method == c.COMB:
            variants = [dict(ranking=r) for r in ("intensity", "surprise")]
        elif method == c.SUPPORT and len(arrays["counts"]) == 64:
            variants = [dict(domain=d) for d in ("domain", "nominal")]
        options = [dict(config=v, D=exp.oneway(method, **v)[0].risk().mean()) for v in variants]
        scores[method] = options
        choice[method] = min(options, key=lambda o: o["D"])["config"]
    for method in (c.EXPLICIT, c.LATENT):
        variants = [{}] if method == c.EXPLICIT else [
            dict(size=size, placement=placement, alpha=alpha)
            for size in (16, 64, 256) for placement in ("collide", "rare") for alpha in (1, 64)]
        options = [dict(config=v, D=exp.interactive(method, [.25], **v)[.25].risk().mean())
                   for v in variants]
        scores[method] = options
        choice[method] = min(options, key=lambda o: o["D"])["config"]

    def winner(methods):
        return min(methods, key=lambda m: min(o["D"] for o in scores[m]))

    choice[c.BESTOW] = winner(c.OW)
    choice[c.BESTINT] = winner((c.EXPLICIT, c.LATENT))
    return dict(choice=choice, cal_scores=scores)


def sign_flip(weights):
    """Exact inclusive two-sided paired test against zero by subset counting.

    Sign patterns start at -sum(abs(w)). Each switch contributes 2*abs(w).
    Keep only coefficients through the smaller tail. Zeros cancel exactly.
    """
    weights = list(map(int, weights))
    observed = abs(sum(weights))
    values = [abs(w) for w in weights if w]
    if not observed:
        return dict(p=1., numerator="1", denominator="1")
    factor = reduce(gcd, values)
    limit = (sum(values) - observed) // (2 * factor)
    ways = [1]
    for w, multiplicity in sorted(Counter(v // factor for v in values).items()):
        if w > limit:
            break
        for _ in range(multiplicity):
            end = min(limit + 1, len(ways) + w)
            ways.extend([0] * (end - len(ways)))
            for i in range(end - 1, w - 1, -1):
                ways[i] += ways[i - w]
    num, den = 2 * sum(ways), 1 << len(values)
    return dict(p=num / den, numerator=str(num), denominator=str(den))


def inference(deltas, idx, q):
    n = len(deltas)
    boot = np.sort(np.concatenate([deltas[chunk].mean(1) for chunk in np.array_split(idx, 40)]))
    loo = (deltas.sum() - deltas) / (n - 1)
    sd = float(deltas.std(ddof=1))
    req = ceil(10.51 * (sd / MES) ** 2)
    # Both split erasures and q=.25/.80 have exact masses on this lattice.
    scaled = deltas * (512 * 200)
    assert np.max(np.abs(scaled - np.rint(scaled))) < 1e-9
    weights = np.rint(scaled).astype(int)
    passes = (deltas.mean() > MES and boot[249] > MES) if q == .25 else (
        deltas.mean() < -MES and boot[19750] < -MES)
    return dict(delta=deltas.mean(), lcb_9875=boot[249], ucb_9875=boot[19750],
                lcb_95=boot[999], ucb_95=boot[19000], LOO_ext=[loo.min(), loo.max()],
                sd=sd, G_req=req, power_pass=bool(n >= max(50, req)), MES_CI_pass=bool(passes),
                paired_sign_flip_two_sided_zero=sign_flip(weights))


def bootstrap_indices(n):
    return np.random.default_rng(SEED).integers(0, n, size=(20000, n))
