"""R007 EXP2. Dev-only voting, packet coding and committee bootstrap."""
import argparse
import csv
import ctypes as ct
import hashlib
import json
import math
import os
import struct
import sys
import zlib
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, permutations, product
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
from scipy.optimize import minimize

OUT = Path(__file__).resolve().parents[1] / "results"
SEED = 20261228
BOOT = 20000
MC = 32
RATES = np.arange(5) / 4
MASK = np.array(list(product((0, 1), repeat=3)), dtype=np.int8)
KOBS = MASK.sum(axis=1)
WEIGHTS = RATES[:, None] ** KOBS * (1 - RATES[:, None]) ** (3 - KOBS)
ORDERS = list(permutations(range(3)))
EDGES = [(0, 1), (1, 2), (2, 0)]
VOTES = np.array([[1 if o.index(a) < o.index(b) else -1 for a, b in EDGES]
                  for o in ORDERS], dtype=np.int8)
SETS = ("strict", "all_corated", "strict_high", "all_corated_high")
PRIORS = ("empirical", "uniform")
EST = ("exact", "mc32")
METRICS = ("pair", "rank", "delta_real", "delta_obs")
MODES = ("RawRatingPack_Zstd_RS", "Borda_Scalar_RS", "BradleyTerry_LowRank_RS",
         "Hodge_Grad_Plus_SparseCurl_RS", "Pairwise_SignGraph_RS")
BUDGETS = (256, 512, 768, 960, 3072)
ERASE = (0., .2)


def write_csv(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def theory():
    # Integer counts per observed ballot sequence. No posterior approximation.
    coeff = []
    paths = list(product(ORDERS, repeat=3))
    assert len(paths) == 216
    cyclic = {(0, 1, 2), (1, 2, 0), (2, 0, 1)}
    for biased in (False, True):
        c = []
        for mask in MASK:
            groups = {}
            for votes in paths:
                if biased and not all(v in cyclic for v in votes):
                    continue
                y = tuple(v for v, ok in zip(votes, mask) if ok)
                sums = groups.setdefault(y, [0, 0, 0])
                for i, (a, b) in enumerate(EDGES):
                    sums[i] += 1 if sum(v.index(a) < v.index(b) for v in votes) >= 2 else -1
            diff = 0
            for sums in groups.values():
                best = max(sum(x * y for x, y in zip(sums, d)) for d in VOTES.tolist())
                diff += sum(map(abs, sums)) - best
            c.append(F(diff, 6 * (27 if biased else 216)))
        coeff.append(c)
    rows = []
    for pct in (0, 10, 20, 30, 40, 50, 52, 60, 70, 80, 90, 100):
        r = F(pct, 100)
        expected = [r**3 / 54, F(13, 81) * (1-r)**3 + F(2, 27)*(3*r*r*(1-r)+r**3)]
        row = {"r": float(r)}
        for label, c, closed in zip(("unif", "cyc"), coeff, expected):
            got = sum(x * r**int(k) * (1-r)**(3-int(k)) for x, k in zip(c, KOBS))
            assert got == closed
            row.update({label+"_enum": float(got), label+"_closed": float(closed),
                        label+"_fraction": str(got)})
        rows.append(row)
    # Derivative (1-r)(25r-13)/27 changes from negative to positive.
    assert min(rows, key=lambda x: x["cyc_enum"])["r"] == .52
    write_csv("theory_exact_curves.csv", rows)


def triples(items):
    return np.array(list(combinations(items, 3)), dtype=np.int16).reshape(-1, 3)


def ballot(x):
    return np.sign(x - np.roll(x, -1, axis=-1))


def fit(train):
    # Flatten disjoint training committees into individual voters.
    users = train.reshape(-1, 80)
    grid = triples(range(80))
    index = np.full((80, 80, 80), -1, dtype=int)
    index[tuple(grid.T)] = np.arange(len(grid))
    counts = np.zeros((len(grid), 6), dtype=np.int64)
    codes = np.array([9, 3, 1])
    lookup = np.full(27, -1)
    lookup[13 + VOTES @ codes] = np.arange(6)
    for x in users:
        t = triples(np.flatnonzero(x))
        b = lookup[13 + ballot(x[t]) @ codes]
        valid = b >= 0
        counts[index[tuple(t[valid].T)], b[valid]] += 1
    global_pi = counts.sum(0) / counts.sum()
    assert global_pi.min() > 0
    pi = (counts + global_pi) / (counts.sum(1, keepdims=True) + 1.)
    obs = users > 0
    means = users.sum(0) / obs.sum(0)
    var = (((users - means) * obs)**2).sum(0) / obs.sum(0)
    high = np.zeros(80, bool)
    high[np.argsort(-var, kind="stable")[:40]] = True
    center = users.sum(1) / np.maximum(1, obs.sum(1))
    centered = (users - center[:, None]) * obs
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    design = np.column_stack((vt[:8].T * np.sqrt(80), (means-means.mean())/means.std()))
    stats = dict(training_strict_ballots=int(counts.sum()), global_pi=global_pi.tolist(),
                 train_triples_with_votes=int((counts.sum(1)>0).sum()),
                 high_variance_positions=np.flatnonzero(high).tolist(),
                 min_selected_variance=float(var[high].min()))
    return index, pi, high, means, design, stats


# Each missing voter contributes one of six strict ballots. For an observed
# net score s, tabulate sign(s+sum(missing)) for every joint completion.
def completion_table(missing):
    states = np.array(list(product(range(6), repeat=missing)), dtype=int)
    sums = VOTES[states].sum(1)
    return states, np.sign(np.arange(-3, 4)[:, None, None] + sums)


TABLES = [completion_table(m) for m in range(4)]


def posterior(observed, pi, missing):
    """Return 2p-1 counting half the posterior tie mass on each side."""
    if missing == 0:
        return np.sign(observed).astype(float)
    states, outcomes = TABLES[missing]
    # Conditional iid ballots, correlated edges per ballot.
    if missing == 3:
        # The same enumeration for all 216 states, in batches.
        return np.vstack([np.prod(p[:, states], axis=2) @ outcomes[3]
                          for p in np.array_split(pi, math.ceil(len(pi)/1024))])
    prob = np.prod(pi[:, states], axis=2)
    values = outcomes[observed + 3, :, np.arange(3)]
    return np.einsum("ij,ikj->ik", prob, values)


def decisions(margins, truth):
    margins[np.abs(margins) < 1e-13] = 0
    cycle = (margins.min(1)>0) | (margins.max(1)<0)
    scores = margins @ VOTES.T
    # Deterministic optimum among tied orders. Share the rank optimum at
    # indifferent edges so the pair action adds no gratuitous cycles.
    rank = VOTES[(scores >= scores.max(1, keepdims=True)-1e-13).argmax(1)]
    pair = np.where(margins == 0, rank, np.sign(margins))
    closed = cycle * np.abs(margins).min(1) / 3
    assert np.allclose(((pair-rank)*margins).sum(1)/6, closed, atol=1e-12)
    pair_loss = (1 - (truth*pair).mean(1))/2
    rank_loss = (1 - (truth*rank).mean(1))/2
    return np.column_stack([pair_loss, rank_loss, rank_loss-pair_loss, closed])


def queries(x, high):
    common = np.flatnonzero((x > 0).all(0))
    t = triples(common)
    votes = ballot(x[:, t]).transpose(1, 0, 2)
    truth = np.sign(votes.sum(1))
    strict_user = (votes != 0).all(2)
    strict = strict_user.all(1)
    h = high[t].all(1)
    flags = [strict, np.ones(len(t), bool), strict & h, h]
    return common, t, votes, truth, flags, strict_user


def mechanism(t, votes, truth, flags, index, pi, uniforms, archive=None, committee=0):
    trained = pi[tuple_index(index, t)]
    freq = np.array([np.bincount((uniforms < r) @ np.array([4, 2, 1]), minlength=8)
                     for r in RATES]) / MC
    curve = np.full((4, 2, 2, 5, 4), np.nan)
    for j, prior in enumerate((trained, np.full_like(trained, 1/6))):
        risks = np.empty((8, len(t), 4))
        for z, mask in enumerate(MASK):
            observed = (votes * mask[None, :, None]).sum(1)
            risks[z] = decisions(posterior(observed, prior, 3-int(mask.sum())), truth)
        if archive is not None:
            detailed = (np.vstack((WEIGHTS, freq)) @ risks.reshape(8, -1)).reshape(10, len(t), 4)
            for q in range(len(t)):
                archive.writerow([committee, q+1, int(flags[0][q]), int(flags[3][q]),
                    int(abs(truth[q].sum()) == 3), PRIORS[j],
                    *(format(v, ".12g") for v in detailed[:, q].ravel())])
        for i, subset in enumerate(flags):
            if subset.any():
                curve[i, j] = np.stack((WEIGHTS, freq)) @ risks[:, subset].mean(1)
    assert np.allclose(curve[:, :, 0, [0, 4]], curve[:, :, 1, [0, 4]], equal_nan=True)
    return curve


def tuple_index(index, t):
    ids = index[tuple(t.T)]
    assert (ids >= 0).all()
    return ids

# Packet layer. Columns of the 48-byte source shards are independent
# polynomials evaluated at distinct GF(256) elements (modulus 0x11d).
HEADER = struct.Struct("<4sBBHII")
assert HEADER.size == 16


def field():
    log = np.zeros(256, int)
    exp = np.zeros(510, np.uint8)
    x = 1
    for i in range(255):
        exp[i] = exp[i+255] = x
        log[x] = i
        x <<= 1
        if x & 256:
            x ^= 0x11d
    assert len(set(exp)) == 255
    mul = exp[log[:, None]+log]
    mul[:, 0] = mul[0] = 0
    return mul, exp[255-log]


MUL, INV = field()


def gf_dot(a, b):
    return np.bitwise_xor.reduce(MUL[a[:, :, None], b[None, :, :]], axis=1)


def inverse(a):
    k = len(a)
    m = np.column_stack((a, np.eye(k, dtype=np.uint8)))
    for i in range(k):
        j = i + np.flatnonzero(m[i:, i])[0]
        m[[i, j]] = m[[j, i]]
        m[i] = MUL[INV[m[i, i]], m[i]]
        factor = m[:, i].copy()
        factor[i] = 0
        m ^= MUL[factor[:, None], m[i]]
    return m[:, k:]




@lru_cache(None)
def generator(n, k):
    v = np.ones((n, k), np.uint8)
    for i in range(1, k):
        v[:, i] = MUL[v[:, i-1], np.arange(1, n+1)]
    g = gf_dot(v, inverse(v[:k]))
    assert np.array_equal(g[:k], np.eye(k))
    return g


@lru_cache(4096)
def recovery(k, indices):
    return inverse(generator(48, k)[list(indices)])


def packets(mode, src, n):
    k = math.ceil(len(src)/48)
    assert 1 <= k <= n
    padded = src.ljust(48*k, b"\x00")
    shards = gf_dot(generator(n, k), np.frombuffer(padded, np.uint8).reshape(k, 48))
    frames = []
    for i, shard in enumerate(shards):
        prefix = HEADER.pack(b"R07F", 32+mode, int(i >= k), i, len(src), 0)[:12]
        body = shard.tobytes()
        frames.append(prefix + struct.pack("<I", zlib.crc32(prefix+body)) + body)
    assert sum(map(len, frames)) == 64*n
    return frames


def receive(frames):
    valid = {}
    stream = None
    for packet in frames:
        magic, mode, parity, i, size, crc = HEADER.unpack_from(packet)
        if magic != b"R07F" or crc != zlib.crc32(packet[:12]+packet[16:]):
            continue
        k = math.ceil(size/48)
        if stream is None:
            stream = mode, size
        assert stream == (mode, size) and parity == (i >= k)
        valid[i] = packet[16:]
        if len(valid) == k:
            selected = tuple(valid)
            data = b"".join(valid.values())
            if selected != tuple(range(k)):
                shards = np.frombuffer(data, np.uint8).reshape(k, 48)
                data = gf_dot(recovery(k, selected), shards).tobytes()
            return mode-32, data[:size]
    return None


Z = ct.CDLL("libzstd.so.1")
BUFFER = [ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t]
Z.ZSTD_compress.argtypes = BUFFER + [ct.c_int]
Z.ZSTD_decompress.argtypes = BUFFER
Z.ZSTD_compress.restype = Z.ZSTD_decompress.restype = ct.c_size_t


def zstd(data, decode=False):
    dst = ct.create_string_buffer(4096)
    n = (Z.ZSTD_decompress(dst, len(dst), data, len(data)) if decode else
         Z.ZSTD_compress(dst, len(dst), data, len(data), 9))
    assert 0 < n <= len(dst)
    return dst.raw[:n]


def compress(data, raw=False):
    options = [data, zstd(data)]
    if raw:
        options.append(zlib.compress(data, 9))
    i = min(range(len(options)), key=lambda j: len(options[j]))
    return bytes([i]) + options[i]


def decompress(blob):
    data = blob[1:]
    return (data if blob[0] == 0 else zstd(data, True) if blob[0] == 1 else zlib.decompress(data))


def pack(bits):
    return np.packbits(bits, bitorder="little").tobytes()


def bits(data):
    return np.unpackbits(np.frombuffer(data, np.uint8), bitorder="little")


def pack_ratings(x, delta):
    ratings = []
    for row in x:
        r = row[row > 0]
        ratings.extend((np.diff(r, prepend=0) % 5 if delta else r).tolist())
    return (bytes([int(delta)]) + pack(x > 0) +
            pack((np.asarray(ratings, int)[:, None] >> np.arange(3)) & 1))


def unpack_ratings(data):
    mask = bits(data[1:31]).reshape(3, 80).astype(bool)
    r = bits(data[31:])[:3*mask.sum()].reshape(-1, 3) @ np.array([1, 2, 4])
    x = np.zeros((3, 80), np.int8)
    x[mask] = r
    if data[0]:
        for row, seen in zip(x, mask):
            row[seen] = (np.cumsum(row[seen])-1) % 5 + 1
    assert ((x[mask] >= 1) & (x[mask] <= 5)).all()
    return x


def net(x):
    return np.sign(x[:, :, None] - x[:, None, :]).sum(0)


def rank_graph(s):
    diff = s[:, None]-s[None, :]
    # Only predicted scores use the fixed catalogue order to resolve equality.
    return np.where(diff == 0, np.sign(np.arange(len(s))[None, :] -
                                       np.arange(len(s))[:, None]), np.sign(diff))


def bt_vectors(x, design):
    params = []
    for row in x:
        i, j = np.where((row[:, None] > row[None, :]) & (row[None, :] > 0))
        features = design[i] - design[j]
        def objective(b):
            z = features @ b
            return (np.logaddexp(0, -z).sum() + .5*(b@b),
                    b - features.T @ np.exp(-np.logaddexp(0, z)))
        result = minimize(objective, np.zeros(9), jac=True, method="L-BFGS-B")
        assert result.success
        params.append(result.x)
    b = np.array(params)
    scale = np.float32(max(1e-7, np.abs(b).max()/127))
    return struct.pack("<f", scale) + np.rint(b/scale).astype(np.int8).tobytes()


def representations(x, design):
    common = np.flatnonzero(x.min(0) > 0)
    mask = pack(x.min(0) > 0)
    w = net(x[:, common])
    m = len(common)
    ii, jj = np.triu_indices(m, 1)
    raw = min((compress(pack_ratings(x, d), raw=True) for d in (False, True)), key=len)
    # Twice Borda (half credit to equal personal scores) minus 3*(m-1).
    b = w.sum(1)
    borda = compress(mask + b.astype(np.int8 if m <= 43 else "<i2").tobytes())
    bt = compress(bt_vectors(x, design))
    # Complete graph Laplacian = m I - 11'. Mean-zero LS solution b/m.
    s = b / max(1, m)
    quant = np.rint(s * 42).astype(np.int8)
    base = mask + quant.tobytes()
    pred = rank_graph(quant.astype(int))
    flip = np.flatnonzero(w[ii, jj] * pred[ii, jj] < 0)
    residual = np.abs(w[ii, jj] - (s[ii]-s[jj]))
    flip = flip[np.argsort(-residual[flip], kind="stable")]
    records = np.column_stack((ii[flip], jj[flip])).astype(np.uint8).tobytes()
    graph = compress(mask + pack(w[ii, jj] >= 0))
    by_budget = {}
    for budget in BUDGETS:
        cap = budget//64*48
        for keep in range(len(flip), -1, -1):
            hodge = compress(base + records[:2*keep])
            if len(hodge) <= cap:
                break
        assert max(map(len, (raw, borda, bt, hodge))) <= cap
        # If necessary, a graph prefix is decoded with train-only fallback.
        g = graph if len(graph) <= cap else compress(mask + pack(w[ii, jj] >= 0)[:cap-11])
        by_budget[budget] = ((raw, borda, bt, hodge, g), keep, len(flip), len(graph)>cap)
    return by_budget


def decode(mode, blob, design, fallback):
    data = decompress(blob)
    if mode == 0:
        x = unpack_ratings(data)
        w = net(x)
        return np.where(w == 0, fallback, np.sign(w)), x
    if mode == 2:
        scale, = struct.unpack_from("<f", data)
        b = np.frombuffer(data[4:], np.int8).reshape(3, 9) * scale
        return rank_graph(design @ b.mean(0)), None
    common = np.flatnonzero(bits(data[:10]))
    m = len(common)
    result = fallback.copy()
    if mode == 1:
        local = rank_graph(np.frombuffer(data[10:], np.int8 if m <= 43 else "<i2").astype(int))
    elif mode == 3:
        local = rank_graph(np.frombuffer(data[10:10+m], np.int8).astype(int))
        i, j = np.frombuffer(data[10+m:], np.uint8).reshape(-1, 2).T
        local[i, j] *= -1
        local[j, i] *= -1
    else:
        assert mode == 4
        local = result[np.ix_(common, common)]
        i, j = np.triu_indices(m, 1)
        signs = 2*bits(data[10:])[:len(i)].astype(int)-1
        i, j = i[:len(signs)], j[:len(signs)]
        local[i, j], local[j, i] = signs, -signs
    result[np.ix_(common, common)] = local
    return result, None


def graph_loss(graph, t, truth, flags):
    signs = graph[t, np.roll(t, -1, axis=1)]
    loss = (1 - (truth * signs).mean(1))/2
    return np.array([loss[f].mean() if f.any() else np.nan for f in flags[:2]])


def communication(x, design, fallback, uniforms, t, truth, flags):
    # TX sees only the rating matrix and shared training model.
    codes = representations(x, design)
    base = graph_loss(fallback, t, truth, flags)
    out = np.full((len(BUDGETS), 2, 5, 2, 2), np.nan)
    accounting = np.zeros((len(BUDGETS), 2, 5, 10))
    for bi, budget in enumerate(BUDGETS):
        n = budget // 64
        blobs, keep, total, truncated = codes[budget]
        for mode, src in enumerate(blobs):
            frames = packets(mode, src, n)
            k = math.ceil(len(src)/48)
            ok = receive(frames)
            assert ok == (mode, src)
            decoded, reconstructed = decode(*ok, design, fallback)
            if mode == 0:
                assert np.array_equal(reconstructed, x)
            good = graph_loss(decoded, t, truth, flags)
            if mode == 0 or (mode == 3 and keep == total) or (mode == 4 and not truncated):
                assert np.allclose(good, graph_loss(np.sign(net(x)), t, truth, flags),
                                   equal_nan=True)
            for ei, p in enumerate(ERASE):
                # Direct lower tail keeps very small failure probabilities.
                fail = sum(math.comb(n, j)*(1-p)**j*p**(n-j) for j in range(k))
                misses = 0
                if p:
                    for u in uniforms[:, :n]:
                        rx = receive([f for f, a in zip(frames, u) if a >= p])
                        assert (rx is None) == (np.count_nonzero(u >= p) < k)
                        if rx is None:
                            misses += 1
                        else:
                            assert rx == ok
                out[bi, ei, mode] = good[:, None] + (base-good)[:, None] * [fail, misses/MC]
                accounting[bi, ei, mode] = [len(src), k, 48*k-len(src), 48*(n-k),
                    fail, misses/MC, keep if mode == 3 else 0, total if mode == 3 else 0,
                    int((mode == 3 and keep < total) or (mode == 4 and truncated)),
                    src[0] == 1]
    return out, accounting, base


class Bootstrap:
    """Shared 500-cluster draws. Recompute denominators for empty queries."""
    def __init__(self, n):
        rng = np.random.default_rng(SEED)
        self.count = np.empty((BOOT, n), dtype=float)
        for j in range(0, BOOT, 500):
            picks = rng.integers(n, size=(500, n))
            picks += n*np.arange(500)[:, None]
            self.count[j:j+500] = np.bincount(picks.ravel(), minlength=n*500).reshape(500, n)
        self.cache = {}

    def stats(self, x, prefix=""):
        key = x.tobytes()
        if key not in self.cache:
            valid = np.isfinite(x)
            val = x[valid]
            if not len(val):
                q = [None]*3
            elif val.min() == val.max():
                q = [float(val[0])]*3
            else:
                den = self.count @ valid.astype(float)
                y = self.count @ np.nan_to_num(x)
                theta = y[den > 0] / den[den > 0]
                q = [float(val.mean()), *np.quantile(theta, [.05, .00625]).tolist()]
            self.cache[key] = q
        return dict(zip((prefix+"mean", prefix+"LCB95", prefix+"LCB99.375"), self.cache[key]))


def curve_reports(curves, boot):
    rows, contrasts = [], {}
    for si, name in enumerate(SETS):
        contrasts[name] = {}
        for j, prior in enumerate(PRIORS):
            for l, estimator in enumerate(EST):
                arr = curves[:, si, j, l]
                n = int(np.isfinite(arr[:, 0, 0]).sum())
                key = prior+"_"+estimator
                d = arr[:, 4, 2] - arr[:, 2, 2]
                contrasts[name][key] = dict(n=n, **boot.stats(d))
                for ri, r in enumerate(RATES):
                    row = dict(query=name, prior=prior, estimator=estimator, r=r, n=n)
                    for i, label in enumerate(METRICS):
                        row.update(boot.stats(arr[:, ri, i], label+"_"))
                    rows.append(row)
    write_csv("erasure_curve_summary.csv", rows)
    return contrasts


def wire_reports(wire, acc, base, boot):
    rows, veto, benefits = [], {}, {}
    for si, name in enumerate(SETS[:2]):
        for ei, p in enumerate(ERASE):
            tag = name+"_p"+str(p)
            hits, wins = [], []
            for bi, budget in enumerate(BUDGETS):
                a = wire[:, bi, ei, :, si]
                valid = np.isfinite(base[:, si])
                baseline = float(np.nanmean(base[:, si]))
                raw, hodge, graph = a[:, 0, 0], a[:, 3, 0], a[:, 4, 0]
                raw_gap = boot.stats(raw-graph)
                hodge_gap = boot.stats(hodge-graph)
                raw_gain = baseline-float(np.nanmean(raw))
                graph_gain = baseline-float(np.nanmean(graph))
                if (budget < 1024 and graph_gain > 0 and raw_gain >= .99*graph_gain
                        and raw_gap["LCB95"] <= 0):
                    hits.append(budget)
                if min(raw_gap["LCB95"], hodge_gap["LCB95"]) > 0:
                    wins.append(budget)
                for m, mode in enumerate(MODES):
                    risk = a[:, m, 0]
                    mean_acc = acc[valid, bi, ei, m].mean(0)
                    row = dict(query=name, budget_B=budget, supplemental=int(budget == 768),
                               p_erase=p, mode=mode, n=int(valid.sum()), packets=budget//64,
                               header_B=budget//4, fallback=baseline)
                    row.update(zip(("src_B", "k", "pad_B", "parity_B", "failure_exact",
                                    "failure_mc", "flips_sent", "flips_total",
                                    "truncated_fraction", "zstd_fraction"), mean_acc))
                    assert abs(budget-row["header_B"]-row["src_B"]-row["pad_B"]-
                               row["parity_B"]) < 1e-8
                    row.update(boot.stats(risk, "risk_"))
                    row.update(boot.stats(a[:, m, 1], "mc32_"))
                    row.update(boot.stats(raw-risk, "raw_minus_mode_"))
                    row.update(boot.stats(hodge-risk, "hodge_minus_mode_"))
                    row["gain_over_fallback"] = baseline-row["risk_mean"]
                    rows.append(row)
            veto[tag] = dict(micro_hits=hits, veto=len(hits) >= 3)
            benefits[tag] = wins
    write_csv("wire_budget_shootout.csv", rows)
    return veto, benefits


def ratio(a, b):
    return np.divide(a, b, out=np.full(len(a), np.nan), where=b>0)


def gate_reports(counts, cycles, ties, edges, boot):
    allq, strict = counts[:, 1], counts[:, 0]
    report = dict(
        with_common_triples=boot.stats((allq > 0).astype(float)),
        mean_common_triples=boot.stats(allq.astype(float)),
        strict_retention=boot.stats(ratio(strict, allq)),
        pooled_strict_retention=float(strict.sum()/allq.sum()),
        any_personal_tie=boot.stats(ratio(allq-strict, allq)),
        voter_triple_tie=boot.stats(ratio(ties, 3*allq)),
        pooled_voter_triple_tie=float(ties.sum()/(3*allq.sum())),
        majority_edge_tie=boot.stats(ratio(edges, 3*allq)),
        pooled_majority_edge_tie=float(edges.sum()/(3*allq.sum())))
    report["cycles"] = {}
    for i, name in enumerate(SETS):
        n, f = counts[:, i], cycles[:, i]
        report["cycles"][name] = dict(n=int((n>0).sum()), queries=int(n.sum()),
            cyclic=int(f.sum()), pooled=float(f.sum()/n.sum()) if n.sum() else None,
            **boot.stats(ratio(f, n)))
    return report


def compact(x):
    return format(x, ".8g") if np.isfinite(x) else ""


def committees(counts, cycles, common, ties, edges, curves, wire, base):
    rows = []
    for c in range(len(counts)):
        row = dict(committee=c+1, common_movies=common[c], tied_ballots=ties[c],
                   tied_edges=edges[c])
        for i, name in enumerate(SETS):
            n, f = counts[c, i], cycles[c, i]
            row.update({name+"_n": n, name+"_cyclic": f,
                        name+"_rate": compact(f/n) if n else ""})
            for j, prior in enumerate(PRIORS):
                for l, estimator in enumerate(EST):
                    v = curves[c, i, j, l, :, 2]
                    row[f"D_{name}_{prior}_{estimator}"] = compact(v[4]-v[2])
            if i < 2:
                for r, v in zip(RATES, curves[c, i, 0, 0]):
                    for m, value in zip(METRICS, v):
                        row[f"{name}_{m}_{r}"] = compact(value)
                row[name+"_fallback"] = compact(base[c, i])
                for bi, budget in enumerate(BUDGETS):
                    for ei, p in enumerate(ERASE):
                        for m, mode in enumerate(("raw", "borda", "bt", "hodge", "graph")):
                            row[f"{name}_{mode}_{budget}_{p}"] = compact(wire[c, bi, ei, m, i, 0])
        rows.append(row)
    write_csv("per_committee_metrics.csv", rows)


def read_manifest(local):
    buf = (local / "splits/R007/dev_only/exp2_dev_manifest.json").read_bytes()
    manifest = json.loads(buf)
    assert manifest["split"] == "dev_only"
    assert len(set(manifest["top80_movies_from_dev_train_only"])) == 80
    panels = []
    for role, n in (("dev_train", 800), ("dev_eval", 500)):
        users = manifest[role+"_users"]
        groups = [row["users"] for row in manifest[role+"_committees"]]
        assert np.shape(groups) == (n, 3) and len(set(users)) == len(users) == n*3
        assert set(users) == set(np.ravel(groups))
        panels.extend(groups)
    assert len(set(np.ravel(panels))) == 3900
    return manifest, panels, hashlib.sha256(buf).hexdigest()


def load_scores(local, manifest, panels):
    # Only run with explicit permission to stream the manifest's source.
    relative = Path(manifest["rel_extracted_dir"])
    assert relative == Path("datasets/r007_raw/movielens_1m/extracted/ml-1m")
    users = {str(u).encode(): i for i, u in enumerate(np.ravel(panels))}
    movies = {str(m).encode(): i for i, m in
              enumerate(manifest["top80_movies_from_dev_train_only"])}
    scores = np.zeros((3900, 80), np.int8)
    digest = hashlib.sha256()
    with (local / relative / "ratings.dat").open("rb") as f:
        for line in f:
            digest.update(line)
            user, _, rest = line.partition(b"::")
            if user not in users:
                continue
            movie, _, tail = rest.partition(b"::")
            if movie not in movies:
                continue
            i, j = users[user], movies[movie]
            rating = int(tail.partition(b"::")[0])
            assert 1 <= rating <= 5 and not scores[i, j]
            scores[i, j] = rating
    if digest.hexdigest() != manifest["ratings_sha256"]:
        raise ValueError("ratings SHA-256 mismatch")
    return scores[:2400].reshape(800, 3, 80), scores[2400:].reshape(500, 3, 80)


def evaluate(train, test, archive):
    index, pi, high, means, design, training = fit(train)
    fallback = rank_graph(means)
    print("Train model frozen", flush=True)
    n = len(test)
    curves = np.full((n, 4, 2, 2, 5, 4), np.nan)
    wire = np.full((n, len(BUDGETS), 2, 5, 2, 2), np.nan)
    acc = np.zeros((n, len(BUDGETS), 2, 5, 10))
    base = np.full((n, 2), np.nan)
    counts = np.zeros((n, 4), int)
    cycles = np.zeros_like(counts)
    common, ties, edges = np.zeros((3, n), int)
    channel_a = np.random.default_rng(SEED+1).random((n, MC, 3))
    channel_b = np.random.default_rng(SEED+2).random((n, MC, 48))
    archive.writerow(["committee", "local_query", "strict", "high", "cycle", "prior"] +
                     [f"{method}_{r}_{metric}" for method in EST
                      for r in RATES for metric in METRICS])
    for c, x in enumerate(test):
        movies, t, votes, truth, flags, valid = queries(x, high)
        common[c] = len(movies)
        counts[c] = [f.sum() for f in flags]
        ties[c] = (~valid).sum()
        edges[c] = (truth == 0).sum()
        assert not (truth[flags[0]] == 0).any()
        is_cycle = np.abs(truth.sum(1)) == 3
        cycles[c] = [(is_cycle & f).sum() for f in flags]
        if len(t):
            curves[c] = mechanism(t, votes, truth, flags, index, pi, channel_a[c], archive, c+1)
        wire[c], acc[c], base[c] = communication(x, design, fallback, channel_b[c],
                                                 t, truth, flags)
        if (c+1) % 100 == 0:
            print("Evaluated", c+1, flush=True)
    for i in range(4):
        full = curves[:, i, :, :, 4, 2:]
        expected = ratio(cycles[:, i], counts[:, i]) / 3
        assert np.allclose(full, expected[:, None, None, None], equal_nan=True)
    assert np.allclose(wire[:, :, 0, 0, 0], np.where(counts[:, 0, None, None]>0, 0, np.nan),
                       equal_nan=True)
    boot = Bootstrap(n)
    gates = gate_reports(counts, cycles, ties, edges, boot)
    contrasts = curve_reports(curves, boot)
    veto, benefits = wire_reports(wire, acc, base, boot)
    committees(counts, cycles, common, ties, edges, curves, wire, base)
    primary = gates["cycles"]["strict"]
    d = contrasts["strict"]["empirical_exact"]
    weak = contrasts["all_corated"]["empirical_exact"]
    tests = dict(gate1_cycle_frequency_passed=bool(primary["n"] and primary["LCB95"] > .005),
                 d_rank_passed=bool(d["n"] and d["LCB95"] > .001),
                 effective_committees_passed=primary["n"] >= 200,
                 tie_direction_passed=bool(d["n"] and weak["n"] and d["mean"]*weak["mean"]>0),
                 any_primary_wire_win=any(b != 768 for k, bs in benefits.items()
                                          if k.startswith("strict_") for b in bs),
                 bypass_clear=not any(v["veto"] for k, v in veto.items() if k.startswith("strict_")))
    return dict(experiment="R007-EXP2", status="DEV_COMPLETE", gpu_hours=0.0,
                train_committees=len(train), eval_committees=n,
                seed=SEED, bootstrap=BOOT, masks_exact=8, mc_trajectories=MC,
                theory={"profiles": 216, "r_min": "13/25", "exact_match": True},
                training=training, gate1=gates, D_rank=contrasts, micro_bypass=veto,
                graph_beats_raw_and_hodge_LCB95=benefits, **tests,
                all_necessary_conditions_passed=all(tests.values()))


def self_test():
    rng = np.random.default_rng(17)
    # Independent posterior check, including one abstaining observed voter.
    p = np.arange(1., 7.) / 21
    for observed in ([], [[1, -1, 0]], [[1, 1, -1], [-1, 1, 0]]):
        y = np.zeros((1, 3), int)
        for v in observed:
            y += v
        m = 3-len(observed)
        expected = sum(math.prod(p[i] for i in ids)*np.sign(y+sum(VOTES[i] for i in ids))
                       for ids in product(range(6), repeat=m))
        assert np.allclose(posterior(y, p[None], m), expected)
    for n in (4, 8):
        for k in range(1, n+1):
            data = rng.bytes(k*48-2)
            frames = packets(0, data, n)
            for size in range(n+1):
                for subset in combinations(frames, size):
                    assert receive(subset) == ((0, data) if size >= k else None)
            bad = frames[0][:-1] + bytes([frames[0][-1] ^ 1])
            assert receive([bad]+frames[1:k]) is None
    design = rng.normal(size=(80, 9))
    for m in (0, 3, 20, 80):
        x = rng.integers(1, 6, size=(3, 80), dtype=np.int8)
        x[:, m:] = 0
        for delta in (False, True):
            assert np.array_equal(x, unpack_ratings(pack_ratings(x, delta)))
        for budget, (sources, sent, total, cut) in representations(x, design).items():
            for mode, src in enumerate(sources):
                rx = receive(packets(mode, src, budget//64)[::-1])
                assert rx == (mode, src)
                g, rec = decode(*rx, design, rank_graph(np.zeros(80)))
                if mode == 0:
                    assert np.array_equal(x, rec)
                if mode == 0 or (mode == 3 and sent == total) or (mode == 4 and not cut):
                    assert (net(x[:, :m])*g[:m, :m] >= 0).all()
    print("Theory, posterior, GF(256), packet and representation checks passed.", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-dir", type=Path, required=True)
    parser.add_argument("--allow-ratings-stream", action="store_true")
    args = parser.parse_args()
    if not __debug__ or not sys.dont_write_bytecode:
        parser.error("Use -B without optimization")
    OUT.mkdir(exist_ok=True)
    theory()
    self_test()
    manifest, panels, sha = read_manifest(args.local_dir)
    if not args.allow_ratings_stream:
        path = OUT / "dev_summary.json"
        if not path.exists() or json.loads(path.read_text()).get("status") == "BLOCKED_NO_RATINGS":
            info = dict(experiment="R007-EXP2", status="BLOCKED_NO_RATINGS",
                        reason="Manifest has no rating values. Source stream not authorized.",
                        manifest_sha256=sha, gpu_hours=0.0, train_committees=len(panels[:800]),
                        eval_committees=len(panels[800:]), evaluated_committees=0,
                        theory=dict(profiles=216, exact_match=True, r_min="13/25",
                                    minimum_cyc="962/16875"),
                        gate1_cycle_frequency_passed=None, D_rank=None, wire=None, archive=None)
            path.write_text(json.dumps(info, indent=2)+"\n")
        print("Manifest checked. No rating records in manifest. Source read disabled.")
        return
    train, test = load_scores(args.local_dir, manifest, panels)
    folder = args.local_dir / "raw_outputs/R007_raw_csv_archive"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "exp2_dev_triples.csv"
    with path.open("w", encoding="utf8", newline="") as f:
        summary = evaluate(train, test, csv.writer(f, lineterminator="\n"))
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    summary.update(manifest_sha256=sha, ratings_sha256=manifest["ratings_sha256"],
                   archive=dict(file=path.name, bytes=path.stat().st_size, sha256=digest.hexdigest()))
    (OUT / "dev_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    assert all(f.stat().st_size < 1_000_000 for f in OUT.iterdir() if f.is_file())
    print("Dev evaluation complete.", flush=True)


if __name__ == "__main__":
    main()
