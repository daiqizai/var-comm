#!/usr/bin/env python3
"""R008 EXP1. Only the pinned development manifest can authorize image reads."""
import argparse
import csv
import hashlib
import io
import json
import os
import struct
import sys
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import PIL
import scipy
import sklearn
from PIL import Image
from scipy.fft import dctn, idctn
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

SEED = 20261228
PIN = "3f206e8475418bd9d1c70fbf4db8ff137a2171e8bd8df3422a703c280017da88"
OUT = Path(__file__).resolve().parents[1] / "results"
TRAIN, SEEN, TEST = "dev_train", "dev_seen_loc_control", "dev_eval_unseen_loc"
CLEAN, MIX = "RandomSketch_Clean", "RandomSketch_BgMix"
INDEX, DIRECT, MICRO = "Deployable_CandIndex_5bit", "Direct_FrozenFact_Bypass", "Classical_MicroROI_DCT_RS"
ORACLE = "Oracle_TrueLabel_CandCeiling"
BITS = (4, 8, 16, 32, 64, 128, 256)
KS = (4, 8, 16, 32)
HEADER = struct.Struct("<4sBBHII")
assert HEADER.size == 16 and sys.dont_write_bytecode and __debug__


def sha(data):
    return hashlib.sha256(data).hexdigest()


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-10)


def mse(a, b):
    return np.mean((a-b)**2, axis=(-3, -2, -1), dtype=np.float64)


def small(im):
    return np.asarray(im.resize((32, 32), Image.Resampling.BILINEAR), np.float32)/255


def read_one(local, r):
    rel = Path(r["rel_img"])
    assert rel.parent == Path("datasets/r008_raw/caltech_cct/images")
    assert rel.name == r["image_id"] + ".jpg"
    path = local / rel
    assert not path.is_symlink()
    raw = path.read_bytes()
    assert len(raw) == r["bytes"] and sha(raw) == r["sha256"]
    w, h = r["width"], r["height"]
    valid = []
    for a in r["annotations"]:
        x, y, bw, bh = a["bbox"]
        x0, y0, x1, y1 = max(0, x), max(0, y), min(w, x+bw), min(h, y+bh)
        if x1 > x0 and y1 > y0 and a["category_id"] not in (30, 33):
            valid.append(((x1-x0)*(y1-y0), a["category_id"], (x0, y0, x1, y1)))
    with Image.open(io.BytesIO(raw)) as src:
        assert src.format == "JPEG" and src.size == (w, h)
        im = src.convert("RGB")
    if not valid:
        return None
    _, label, (x, y, u, v) = max(valid, key=lambda a: a[0])
    box = (x/w, y/h, (u-x)/w, (v-y)/h)
    # Tile strips strictly outside the integer support of the selected box.
    l, t, rr, b = int(x), int(y), int(np.ceil(u)), int(np.ceil(v))
    dx, dy = max(1, (rr-l)//2), max(1, (b-t)//2)
    left, right = max(l-dx, 0), min(w, rr+dx)
    strips = [(left, max(0, t-dy), right, t), (left, b, right, min(h, b+dy)),
              (left, t, l, b), (rr, t, right, b)]
    tiles = [im.crop(q) for q in strips if q[2] > q[0] and q[3] > q[1]]
    assert tiles
    rows = np.array_split(np.arange(32), len(tiles))
    bg = np.concatenate([np.asarray(a.resize((32, len(idx)), Image.Resampling.BILINEAR), np.float32)
                         for a, idx in zip(tiles, rows)])/255
    return r["role"], int(r["location"]), label, box, small(im), small(im.crop((x, y, u, v))), bg


def load_data(local, workers):
    raw = (local/"splits/R008/dev_only/exp1_dev_manifest.json").read_bytes()
    assert sha(raw) == PIN
    doc = json.loads(raw)
    records = doc["images"]
    assert Counter(i["role"] for i in records) == {TRAIN: 183, SEEN: 60, TEST: 185}
    for key in ("seq_id", "sha256", "rel_img"):
        assert len(set(r[key] for r in records)) == len(records)
    sites = {role: {i["location"] for i in records if i["role"] == role} for role in (TRAIN, SEEN, TEST)}
    assert sites[SEEN] <= sites[TRAIN] and sites[TRAIN].isdisjoint(sites[TEST])
    assert [len(sites[s]) for s in (TRAIN, SEEN, TEST)] == [32, 31, 24]
    assert {a["id"] for a in doc["categories"] if a["name"] in ("empty", "car")} == {30, 33}
    with ThreadPoolExecutor(workers) as pool:
        data = list(pool.map(lambda r: read_one(local, r), records))
    excluded = Counter((r["role"], a["category_id"]) for r, d in zip(records, data)
                       if d is None for a in r["annotations"])
    assert excluded == {(TRAIN, 33): 4, (SEEN, 30): 2, (TEST, 30): 6}
    arrays = [np.asarray(x) for x in zip(*(d for d in data if d is not None))]
    roles, loc, y = arrays[:3]
    audit = dict(manifest_sha256=PIN, verified_jpegs=len(records), unique_sequences=len(records),
                 excluded=[dict(role=k, category_id=c, n=n) for (k, c), n in excluded.items()])
    for s in (TRAIN, SEEN, TEST):
        ix = roles == s
        assert len(np.unique(loc[ix])) == len(sites[s])
        audit[s] = dict(n=int(ix.sum()), locations=len(sites[s]),
                        category_counts=dict(Counter(map(int, y[ix]))))
    return arrays, audit


def phi(x):
    n = len(x)
    gray = x @ np.array([.299, .587, .114], np.float32)
    gy, gx = np.gradient(gray, axis=(1, 2))
    angle = np.floor((np.arctan2(gy, gx) % np.pi)*(9/np.pi)).astype(int) % 9
    hist = np.eye(9, dtype=np.float32)[angle]*np.hypot(gx, gy)[..., None]
    blocks = []
    for cells in (4, 8):
        s = 32//cells
        h = hist.reshape(n, cells, s, cells, s, 9).sum((2, 4))
        blocks.append(unit(np.sqrt(h.reshape(n, -1))))
    rgb = x.reshape(n, 8, 4, 8, 4, 3)
    color = np.concatenate([rgb.mean((2, 4))-.5, rgb.std((2, 4))], axis=-1)
    blocks.append(unit(color.reshape(n, -1)))
    low = dctn(x, axes=(1, 2), norm="ortho")[:, :8, :8].copy()
    low[:, 0, 0] = 0
    blocks.append(unit(low.reshape(n, -1)))
    return unit(np.concatenate(blocks, axis=1)).astype(np.float64)


# Channel order is Y, Cb, Cr, centered about neutral gray.
YCC = np.array([[.299, -.168736, .5], [.587, -.331264, -.418688],
                [.114, .5, -.081312]], dtype=np.float32)
RGB = np.linalg.inv(YCC)


def resize(x, size):
    if x.shape[1] == size:
        return x
    return np.stack([np.asarray(Image.fromarray(np.rint(a*255).astype('uint8')).resize(
        (size, size), Image.Resampling.BILINEAR), np.float32)/255 for a in x])


@lru_cache(None)
def layout(size):
    v, u, c = np.indices((size, size, 3))
    freq = (v*v + u*u)*np.where(c == 0, 1, 4)
    order = np.argsort(freq.ravel(), kind="stable")
    scale = size*np.where(freq.ravel()[order] == 0, .51, .24).astype(np.float32)
    return order, scale


def encode(x, size, cap, adaptive):
    order, scale = layout(size)
    coeff = dctn((resize(x, size)-.5) @ YCC, axes=(1, 2), norm="ortho")
    a = coeff.reshape(len(x), -1)[:, order] / scale
    # One signed companded byte per coefficient, DC first.
    q = np.rint(127*np.sign(a)*np.sqrt(np.minimum(1, np.abs(a)))).astype("i1").view("u1")
    if not adaptive:
        return q[:, :cap].copy()
    out = np.zeros((len(x), cap), "u1")
    for i, row in enumerate(q):
        raw = row[:cap-1].tobytes()
        zipped = zlib.compress(raw)
        if len(zipped) < len(raw):
            # zlib EOF delimits the stream even in a zero-padded packet.
            lo, hi = len(raw), len(row)+1
            while hi-lo > 1:
                mid = (hi+lo)//2
                trial = zlib.compress(row[:mid].tobytes())
                if len(trial) < cap:
                    zipped, lo = trial, mid
                else:
                    hi = mid
            raw = zipped
            out[i, 0] = 1
        out[i, 1:1+len(raw)] = np.frombuffer(raw, "u1")
    return out


def decode(buf, size, adaptive):
    order, scale = layout(size)
    q = np.zeros((len(buf), len(order)), "i1")
    if adaptive:
        for i, row in enumerate(buf):
            assert row[0] in (0, 1)
            raw = zlib.decompress(row[1:]) if row[0] else row[1:1+len(order)]
            v = np.frombuffer(raw, "i1")
            q[i, :len(v)] = v
    else:
        q[:, :buf.shape[1]] = buf.view("i1")
    a = q.astype(np.float32)/127
    coeff = np.empty_like(a)
    coeff[:, order] = a*np.abs(a)*scale
    ycc = idctn(coeff.reshape(len(buf), size, size, 3), axes=(1, 2), norm="ortho")
    return resize(np.clip(.5+ycc @ RGB, 0, 1), 32)


def pack_box(box):
    v = np.rint(box*4095).astype(np.uint64)
    z = sum(v[:, j] << (12*j) for j in range(4))
    return z.astype("<u8").view("u1").reshape(-1, 8)[:, :6].copy()


def unpack_box(buf):
    z = np.pad(buf, ((0, 0), (0, 2))).copy(order="C").view("<u8")[:, 0]
    return np.stack([(z >> (12*j)) & 4095 for j in range(4)], axis=1)/4095.


def local_view(base, boxes):
    # Bilinear interpolation at fractional pixel centers, with edge replication.
    x, y, w, h = boxes.T
    def grid(start, width):
        z = (32*start[:, None] + width[:, None]*(np.arange(32)+.5)-.5).clip(0, 31)
        return z.astype(int), (z-z.astype(int)).astype(np.float32)
    i, a = grid(x, w)
    j, b = grid(y, h)
    i, j = i[:, None, :], j[:, :, None]
    a, b = a[:, None, :, None], b[:, :, None, None]
    batch = np.arange(len(base))[:, None, None]
    def line(jj):
        return base[batch, jj, i]*(1-a) + base[batch, jj, np.minimum(i+1, 31)]*a
    return line(j)*(1-b) + line(np.minimum(j+1, 31))*b


# Shortened systematic Reed-Solomon via evaluation at n distinct field elements.
def field():
    exp = np.empty(255, int)
    x = 1
    for i in range(255):
        exp[i] = x
        x <<= 1
        if x >= 256:
            x ^= 0x11d
    assert len(set(exp)) == 255
    log = np.zeros(256, int)
    log[exp] = np.arange(255)
    table = exp[(log[:, None]+log[None, :]) % 255].astype("u1")
    table[:, 0] = table[0] = 0
    return table, exp[-log % 255]


MUL, INV = field()


def gf_dot(a, b):
    # Last two dimensions are shards and bytes. Leading dimension batches images.
    return np.stack([np.bitwise_xor.reduce(MUL[row[:, None], b], axis=-2)
                     for row in a], axis=-2)


def inverse(a):
    n = len(a)
    m = np.hstack([a, np.eye(n, dtype="u1")])
    for j in range(n):
        pivot = j + np.flatnonzero(m[j:, j])[0]
        m[[pivot, j]] = m[[j, pivot]]
        m[j] = MUL[INV[m[j, j]], m[j]]
        factors = m[:, j].copy()
        factors[j] = 0
        m ^= MUL[factors[:, None], m[j]]
    assert np.array_equal(m[:, :n], np.eye(n))
    return m[:, n:]


@lru_cache(None)
def generator(n, k):
    v = np.ones((n, k), "u1")
    for j in range(1, k):
        v[:, j] = MUL[v[:, j-1], np.arange(1, n+1)]
    return gf_dot(v, inverse(v[:k]))


def frame(mode, layer, j, meta, payload):
    header = HEADER.pack(b"R08F", mode, layer, j, meta, 0)
    crc = zlib.crc32(payload, zlib.crc32(header[:12]))
    return HEADER.pack(b"R08F", mode, layer, j, meta, crc) + payload


def parse(packet, expected):
    magic, mode, layer, idx, meta, crc = HEADER.unpack_from(packet)
    if (magic, mode, layer, idx, meta) != (b"R08F", *expected):
        return None
    if crc != zlib.crc32(packet[16:], zlib.crc32(packet[:12])):
        return None
    return packet[16:]


class Link:
    def __init__(self, wire, layer, p, count, budget):
        self.layer = layer
        self.size = wire if not p and layer == 0 else (32 if p and wire == 64 else 64)
        n = self.n = wire//self.size
        k = self.k = n if not p else {2: 1, 6: 4, 14: 10}[n]
        self.cap = k*(self.size-16)
        rng = np.random.default_rng([SEED, budget, layer, 101])
        self.lost = rng.random((count, n)) < p
        self.ok = (~self.lost).sum(1) >= k
        self.repairs = []
        groups = {}
        for i in np.flatnonzero(self.ok & self.lost[:, :k].any(1)):
            rows = tuple(np.flatnonzero(~self.lost[i])[:k])
            groups.setdefault(rows, []).append(i)
        for rows, idx in groups.items():
            self.repairs.append((idx, list(rows), inverse(generator(n, k)[list(rows)])))
        self.audit = dict(wire=wire, packet=self.size, n=n, k=k, headers=16*n,
                          parity=(n-k)*(self.size-16), net=self.cap, frames=0, streams=0,
                          losses_per_stream=int(self.lost.sum()), failed_per_stream=int((~self.ok).sum()),
                          repaired_per_stream=sum(len(g[0]) for g in self.repairs))

    def send(self, mode, meta, msg):
        assert msg.dtype == np.uint8 and msg.shape[1] <= self.cap
        rows = len(msg)
        data = np.zeros((rows, self.cap), "u1")
        data[:, :msg.shape[1]] = msg
        body = data.reshape(rows, self.k, -1)
        if self.n > self.k:
            check = gf_dot(generator(self.n, self.k)[self.k:], body)
            body = np.concatenate((body, check), axis=1)
        rx = np.zeros_like(body)
        for i in range(rows):
            stream = b"".join(frame(mode, self.layer, j, meta, payload.tobytes())
                              for j, payload in enumerate(body[i]))
            assert len(stream) == self.n*self.size
            for j in np.flatnonzero(~self.lost[i]):
                pkt = stream[j*self.size:(j+1)*self.size]
                buf = parse(pkt, (mode, self.layer, j, meta))
                assert buf is not None
                rx[i, j] = np.frombuffer(buf, "u1")
        rec = rx[:, :self.k].copy()
        for idx, rows_used, inv in self.repairs:
            rec[idx] = gf_dot(inv, rx[np.ix_(idx, rows_used)])
        rec = rec.reshape(rows, -1)
        rec[~self.ok] = 0
        assert np.array_equal(rec[self.ok], data[self.ok])
        self.audit["streams"] += 1
        self.audit["frames"] += rows*self.n
        return rec


def wire_tests():
    pkt = frame(1, 0, 0, 123, b"\0"*48)
    assert parse(pkt, (1, 0, 0, 123)) == bytes(48)
    for j in (0, 10, 12, 16, 63):
        bad = bytearray(pkt)
        bad[j] ^= 1
        assert parse(bad, (1, 0, 0, 123)) is None
    from itertools import combinations
    checked = 0
    for n, k in ((2, 1), (6, 4), (14, 10)):
        g = generator(n, k)
        assert np.array_equal(g[:k], np.eye(k))
        for idx in combinations(range(n), k):
            sub = g[list(idx)]
            assert np.array_equal(gf_dot(inverse(sub), sub), np.eye(k))
            checked += 1
    return dict(corrupt_packets_rejected=5, invertible_rs_subsets=checked)


class FrozenClassifier:
    def __init__(self, x, y, loc):
        self.classes = np.unique(y)
        self.folds = []
        for tr, val in GroupKFold(5).split(x, y, loc):
            self.folds.append((self.fit(x[tr], y[tr]), val))
        scores = self.oof(x)
        # A species absent in this fold is still a top-1 error. Its multiclass
        # negative log likelihood would be infinite for every temperature.
        correct = self.classes[scores.argmax(1)] == y
        missing = ~np.isfinite(scores[np.arange(len(y)), np.searchsorted(self.classes, y)])
        assert not correct[missing].any()

        def brier(temp):
            return np.mean((softmax(scores/temp, axis=1).max(1)-correct)**2)

        fit = minimize_scalar(brier, bounds=(.1, 10.), method="bounded")
        assert fit.success and np.isfinite(fit.fun)
        self.temp = float(fit.x)
        self.calibration = dict(oof_absent_true_class=int(missing.sum()), oof_brier=float(fit.fun),
                                initial_brier=float(brier(1.)), oof_correct=int(correct.sum()))
        self.model = self.fit(x, y)
        self.digest = sha(self.model.coef_.tobytes()+self.model.intercept_.tobytes()+self.classes.tobytes())

    @staticmethod
    def fit(x, y):
        model = LogisticRegression(C=10, max_iter=1000, tol=1e-6).fit(x, y)
        assert model.n_iter_.max() < 1000
        return model

    def oof(self, x):
        scores = np.full((len(x), len(self.classes)), -np.inf)
        for model, val in self.folds:
            scores[np.ix_(val, np.searchsorted(self.classes, model.classes_))] = model.decision_function(x[val])
        return scores

    def predict(self, x, training=False):
        z = self.oof(x) if training else self.model.decision_function(x)
        prob = softmax(z/self.temp, axis=1)
        top = np.argsort(-prob, axis=1, kind="stable")[:, :2]
        return np.column_stack((self.classes[top], np.rint(255*prob.max(1)))).astype("u1")


def lower_cut(score):
    return int(np.quantile(score, .10, method="lower"))


class Bank:
    def __init__(self, patches, y, loc):
        self.x, self.y, self.loc = patches, y, loc
        self.f = phi(patches)
        self.cluster = KMeans(n_clusters=32, random_state=SEED, n_init=10).fit_predict(self.f)
        self.w = np.random.default_rng(SEED).normal(size=(self.f.shape[1], 256))
        self.hash = self.f @ self.w >= 0

    def retrieve(self, local, overview, exclude=None):
        sim = (.8*phi(local)+.2*phi(overview)) @ self.f.T
        if exclude is not None:
            sim[exclude[:, None] == self.loc] = -np.inf
        # First member of each cluster in similarity order, then nearest remaining.
        result = []
        for scores in sim:
            order = np.argsort(-scores, kind="stable")
            order = order[np.isfinite(scores[order])]
            first = np.sort(np.unique(self.cluster[order], return_index=True)[1])
            result.append(np.r_[order[first], np.delete(order, first)][:32])
        return np.stack(result)


def index_scores(bank, ids, x, f, prediction):
    sim = np.einsum("nf,nkf->nk", f, bank.f[ids])
    same = bank.y[ids] == prediction[:, :1]
    score = sim - 2*mse(x[:, None], bank.x[ids]) + same*(.4 + prediction[:, 2:3]/255.)
    choice = score.argmax(1)
    return choice, score.max(1)


def hamming(bank, ids, query, bits):
    dist = (query[:, None, :bits] != bank.hash[ids, :bits]).sum(2)
    return dist.argmin(1), dist.min(1)


def calibrate_candidates(bank, train_ids, pred, k, bits_list):
    ids = train_ids[:, :k]
    _, score = index_scores(bank, ids, bank.x, bank.f, pred)
    thresholds, correct = {}, {}
    for bits in bits_list:
        choice, dist = hamming(bank, ids, bank.hash, bits)
        threshold = int(np.quantile(dist, .9, method="higher"))
        chosen = ids[np.arange(len(ids)), choice]
        thresholds[bits] = threshold
        correct[bits] = int(((bank.y[chosen] == bank.y) & (dist <= threshold)).sum())
    return dict(index_cut=float(np.quantile(score, .1, method="lower")),
                hamming_cut=thresholds, train_correct=correct, primary_b=max(correct, key=correct.get))


def choose_roi(cap, bank, clf, base):
    trials = []
    for size in (8, 16, 24, 32):
        decoded = decode(encode(bank.x, size, cap, True), size, True)
        for lam in (.5, .75, 1.):
            patch = lam*decoded+(1-lam)*base
            pred = clf.predict(phi(patch), training=True)
            cut = lower_cut(pred[:, 2])
            accept = pred[:, 2] >= cut
            q = ((pred[:, 0] == bank.y) & accept).mean()
            patch = np.where(accept[:, None, None, None], patch, base)
            trials.append(dict(size=size, lam=lam, cut=cut, Q=float(q), D=float(mse(bank.x, patch).mean())))
    best = max(trials, key=lambda r: (r["Q"], -r["D"]))
    return dict(best=best, trials=trials)


def metrics(y, pred, d, mask):
    truth, out = y[mask], pred[mask]
    count = len(truth)
    acc = int(np.count_nonzero(out))
    hits = int((out == truth).sum())
    # Index zero is the abstention atom. True species IDs are positive.
    tv = np.abs(np.bincount(truth, minlength=256)-np.bincount(out, minlength=256)).sum()/(2*count)
    return dict(n=count, accepted=acc, correct=hits, A=acc/count, T=1-hits/acc if acc else None,
                Q=hits/count, P_F=float(tv), D=float(d[mask].mean()))


def cover(matched, d):
    any_match = matched.any(1)
    return np.column_stack([any_match]+[(matched & (d <= eta)).any(1) for eta in (.02, .04)])


def bounds(m, cf, c2, c4):
    # delta = 1-A, tau = T. Hence (1-delta)*(1-tau) = Q, including A=0.
    tmin = max(0., 1-cf/m["A"]) if m["A"] else None
    d2, d4 = .02*max(0., m["Q"]-c2), .04*max(0., m["Q"]-c4)
    assert m["Q"] <= cf+1e-12
    assert tmin is None or m["T"]+1e-12 >= tmin
    assert m["D"]+1e-12 >= max(d2, d4)
    return dict(T_min=tmin, D_min02=d2, D_min04=d4)


def group_sums(x, loc):
    return np.stack([x[loc == l].sum(0) for l in np.unique(loc)])


@lru_cache(None)
def draw_groups(n):
    ix = np.random.default_rng(SEED).integers(n, size=(20000, n))
    counts = np.zeros((len(ix), n), dtype=int)
    np.add.at(counts, (np.arange(len(ix))[:, None], ix), 1)
    return counts


def summary_interval(point, samples, loo):
    s = np.sort(samples)
    return dict(point=float(point), LCB95=float(s[999]), LCB99_375=float(s[124]),
                UCB95=float(s[-1000]), UCB99_375=float(s[-125]),
                LOO_min=float(loo.min()), LOO_max=float(loo.max()))


def inference(loc, cov, correct, primary, chosen_metrics):
    keys = [INDEX, DIRECT, MICRO]+sorted(b for b in correct if isinstance(b, int))
    rows = np.column_stack([np.ones(len(loc)), cov]+[correct[key] for key in keys])
    grouped = group_sums(rows, loc)
    assert len(grouped) == 24
    draws = draw_groups(len(grouped))
    total = grouped.sum(0, keepdims=True)
    vals = np.vstack([total, draws @ grouped, total-grouped])
    rates = vals[:, 1:]/vals[:, :1]
    cf, c2, c4, qi, qf, qr = rates[:, :6].T
    best = np.maximum.reduce([qi, qf, qr])
    def ci(stat):
        return summary_interval(stat[0], stat[1:20001], stat[20001:])
    deltas = {b: ci(rates[:, 3+j]-best) for j, b in enumerate(keys[3:], 3)}
    ds = deltas[primary]
    dm = ci(np.maximum(qf, qr)-cf)
    forward = (ds["LCB99_375"] > .02 and chosen_metrics["A"] >= .80 and
               chosen_metrics["T"] is not None and chosen_metrics["T"] <= .10)
    return dict(primary_b=primary, c_F=ci(cf), c_eta02=ci(c2), c_eta04=ci(c4),
                delta_miss_direct=ci(qf-cf), delta_miss_micro=ci(qr-cf),
                delta_miss_max=dm, delta_sketch=ds, delta_sketch_by_b=deltas,
                strongest_Q=ci(best), reverse_LCB95_gt_002=dm["LCB95"] > .02,
                reverse_LCB99_375_gt_002=dm["LCB99_375"] > .02,
                forward_gate=forward, selected_clean=chosen_metrics)


def conditional_mean(v, mask):
    return float(v[mask].mean()) if mask.any() else None


def evaluate(profile, loc, roles, y, x, bank, ids, k, base, base_ok, side_ok,
             outputs, cal, diag, tables, audit):
    row = np.arange(len(x))
    labels = bank.y[ids]
    matched = labels == y[:, None]
    distance = mse(x[:, None], bank.x[ids])
    cov = cover(matched, distance)
    # Oracle uses labels here only, after all feasible decisions have been made.
    oracle = np.where(matched, distance, np.inf).argmin(1)
    outputs[(ORACLE, 0, 0.)] = (np.where(cov[:, 0], y, 0), bank.x[ids[row, oracle]])
    base_d = mse(x, base)
    for role in (SEEN, TEST):
        mask = roles == role
        cf, c2, c4 = cov[mask].mean(0)
        common = dict(**profile, role=role, K=k)
        correct = {}
        primary = cal["primary_b"]
        results = {}
        for (method, bits, beta), (pred, patch) in outputs.items():
            assert (pred >= 0).all() and (y > 0).all()
            cand = method in (INDEX, CLEAN, MIX, ORACLE)
            d = np.where(pred != 0, mse(x, patch), base_d)
            m = metrics(y, pred, d, mask)
            lb = dict(T_min=None, D_min02=None, D_min04=None)
            if cand:
                assert not ((pred == y) & ~cov[:, 0]).any()
                lb = bounds(m, cf, c2, c4)
                audit["bound_checks"] += 1
            param = dict(**common, method=method, bits=bits, beta=beta, primary_b=primary)
            if method != MIX:
                tables["sketch_vs_killers_curve"].append(dict(
                    **param, **m, c_F=cf, c_eta02=c2, c_eta04=c4, **lb))
                if method != ORACLE:
                    key = bits if method == CLEAN else method
                    correct[key] = (pred == y)[mask]
                    results[key] = m
            if method in (CLEAN, MIX):
                choice, angle = diag[bits, beta]
                # Gap in expected normalized Hamming distance to nearest wrong vs right.
                eligible = mask & side_ok & cov[:, 0]
                both = eligible & (~matched).any(1)
                gap = (np.where(~matched, angle, np.inf).min(1) -
                       np.where(matched, angle, np.inf).min(1))
                wrong = ~matched[row, choice]
                tables["bg_and_erasure_ablations"].append(dict(
                    **param, **m, c_F=cf, **lb, base_failed=int((mask & ~base_ok).sum()),
                    side_failed=int((mask & ~side_ok).sum()), gamma_n=int(both.sum()),
                    gamma=conditional_mean(gap, both), covered_rx_n=int(eligible.sum()),
                    wrong_pick_covered=conditional_mean(wrong, eligible),
                    wrong_pick_all_rx=conditional_mean(wrong, mask & side_ok)))
            if profile["B"] == 256 and k == 16:
                for site in np.unique(loc[mask]):
                    ix = mask & (loc == site)
                    lm = metrics(y, pred, d, ix)
                    lc = cov[ix].mean(0)
                    if cand:
                        bounds(lm, *lc)
                        audit["bound_checks"] += 1
                    tables["per_location_metrics"].append(dict(
                        **param, location=int(site), **lm, c_F=lc[0], c_eta02=lc[1], c_eta04=lc[2]))
        if profile["B"] == 256 and k == 16:
            summary = dict(**common, c_F=cf, c_eta02=c2, c_eta04=c4, primary_b=primary,
                           methods={name: results[key] for name, key in
                                    [(CLEAN, primary), (INDEX, INDEX), (DIRECT, DIRECT), (MICRO, MICRO)]})
            if role == TEST:
                summary["paired"] = inference(loc[mask], cov[mask], correct, primary, results[primary])
            audit["main"].append(summary)


def experiment(arrays, audit):
    roles, sites, truth, boxes, overview, patches, bg = arrays
    tr = roles == TRAIN
    bank = Bank(patches[tr], truth[tr], sites[tr])
    clf = FrozenClassifier(bank.f, bank.y, bank.loc)
    train_pred = clf.predict(bank.f, training=True)
    direct_cut = lower_cut(train_pred[:, 2])
    audit["freeze"] = dict(temperature=clf.temp, calibration=clf.calibration, model_sha256=clf.digest, direct_cut=direct_cut,
                           train_bank_sha256=sha(bank.x.tobytes()+bank.y.tobytes()+bank.cluster.tobytes()),
                           projection_sha256=sha(bank.w.tobytes()), dimensions=bank.f.shape[1])
    x, loc, y, role = patches[~tr], sites[~tr], truth[~tr], roles[~tr]
    f, background = phi(x), phi(bg[~tr])
    direct = clf.predict(f)
    queries = {beta: unit((1-beta)*f+beta*background) for beta in (0., .3, .6)}
    hashes = {beta: query @ bank.w >= 0 for beta, query in queries.items()}
    tables = {name: [] for name in ("per_location_metrics", "sketch_vs_killers_curve",
                                    "bg_and_erasure_ablations")}
    n = len(x)
    row = np.arange(n)
    for budget in (128, 256, 512, 1024):
        bw = 64 if budget == 128 else 128
        for p in (0., .2):
            base_link = Link(bw, 0, p, n, budget)
            side = Link(budget-bw, 1, p, n, budget)
            assert base_link.audit["wire"] + side.audit["wire"] == budget
            # One base transmission shared by all schemes in the paired comparison.
            base_bytes = encode(overview, 32, base_link.cap, False)
            sent = decode(base_bytes, 32, False)
            rx = base_link.send(0, budget + (int(p > 0) << 11), base_bytes[~tr])
            received = decode(rx, 32, False)
            assert np.array_equal(received[base_link.ok], sent[~tr][base_link.ok])
            log = dict(B=budget, p=p, base=base_link.audit, side=side.audit, profiles=[])
            audit["wire"].append(log)
            for cost in (0, 6):
                profile = dict(B=budget, p=p, box_B=cost, content_B=side.cap-cost)
                cap = side.cap-cost
                bits_list = [b for b in BITS if b <= cap*8]
                tx_boxes = unpack_box(pack_box(boxes)) if cost else boxes
                tx_base = local_view(sent, tx_boxes)
                train_ids = bank.retrieve(tx_base[tr], sent[tr], bank.loc)
                calibration = {k: calibrate_candidates(bank, train_ids, train_pred, k, bits_list) for k in KS}
                roi = choose_roi(cap, bank, clf, tx_base[tr])
                cfg = roi["best"]
                params = dict(**profile, calibration=calibration, roi=roi)
                log["profiles"].append(params)
                tx_ids = bank.retrieve(tx_base[~tr], sent[~tr])
                prefix = pack_box(boxes[~tr]) if cost else np.empty((n, 0), "u1")

                def send(mode, payload, k=0, bits=0, mix=0):
                    # Parameters are fixed per profile. No source-dependent bits in meta.
                    meta = (budget | (int(p > 0) << 11) | (int(cost > 0) << 12) |
                            (k << 13) | (bits << 19) | (mix << 28))
                    packet = side.send(mode, meta, np.column_stack([prefix, payload]))
                    assert np.array_equal(packet[side.ok, :cost], prefix[side.ok])
                    return packet

                # Prefix projection is identical across modes with paired erasures.
                # Decode only location first. Content is not passed to retrieval.
                pending = send(3, direct)
                if cost:
                    rx_boxes = unpack_box(pending[:, :6])
                    rx_boxes[~side.ok] = (0, 0, 1, 1)
                else:
                    rx_boxes = boxes[~tr]
                base = local_view(received, rx_boxes)
                rx_ids = bank.retrieve(base, received)
                synced = side.ok & base_link.ok
                assert np.array_equal(tx_ids[synced], rx_ids[synced])
                rx_ids.setflags(write=False)
                params["candidate_sha256"] = sha(rx_ids.tobytes())
                fact = pending[:, cost:cost+3]
                direct_out = np.where(side.ok & (fact[:, 2] >= direct_cut), fact[:, 0], 0)
                roi_bytes = encode(x, cfg["size"], cap, True)
                params["zlib_streams"] = int(roi_bytes[:, 0].sum())
                roi_rx = decode(send(4, roi_bytes)[:, cost:], cfg["size"], True)
                recon = cfg["lam"]*roi_rx + (1-cfg["lam"])*base
                micro = clf.predict(phi(recon))
                micro_out = np.where(side.ok & (micro[:, 2] >= cfg["cut"]), micro[:, 0], 0)
                for k in KS:
                    ids = rx_ids[:, :k]
                    cal = calibration[k]
                    outputs = {(DIRECT, 24, 0.): (direct_out, base), (MICRO, cap*8, 0.): (micro_out, recon)}
                    choice, score = index_scores(bank, tx_ids[:, :k], x, f, direct)
                    ibits = k.bit_length()
                    code = np.where(score >= cal["index_cut"], choice+1, 0).astype("u1")
                    assert code.max() < 2**ibits
                    # Low ibits encode the index, high padding bits are zero.
                    index_rx = send(2, code[:, None], k, ibits)[:, cost].astype(int)
                    assert index_rx.max() <= k
                    idx = ids[row, np.maximum(index_rx-1, 0)]
                    out = np.where(synced & (index_rx > 0), bank.y[idx], 0)
                    outputs[INDEX, ibits, 0.] = (out, bank.x[idx])
                    diag = {}
                    for mix, (beta, query) in enumerate(queries.items()):
                        angle = np.arccos(np.einsum("nf,nkf->nk", query, bank.f[ids]).clip(-1, 1))/np.pi
                        for bits in bits_list:
                            payload = np.packbits(hashes[beta][:, :bits], axis=1)
                            recovered = send(1, payload, k, bits, mix)[:, cost:cost+payload.shape[1]]
                            sketch = np.unpackbits(recovered, axis=1, count=bits).astype(bool)
                            choice, dist = hamming(bank, ids, sketch, bits)
                            idx = ids[row, choice]
                            out = np.where(side.ok & (dist <= cal["hamming_cut"][bits]), bank.y[idx], 0)
                            outputs[MIX if beta else CLEAN, bits, beta] = (out, bank.x[idx])
                            diag[bits, beta] = (choice, angle)
                    evaluate(profile, loc, role, y, x, bank, ids, k, base, base_link.ok, side.ok,
                             outputs, cal, diag, tables, audit)
                print("completed", profile, flush=True)
    return tables


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    audit = dict(experiment="R008-EXP1", seed=SEED, GPUh=0., holdout_read=False,
                 source_sha256=sha(Path(__file__).read_bytes()), wire_tests=wire_tests(),
                 versions=dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                               sklearn=sklearn.__version__, pillow=PIL.__version__, zlib=zlib.ZLIB_RUNTIME_VERSION),
                 bootstrap=dict(unit="location", draws=20000, replacement=True, seed=SEED,
                                aggregation="pooled counts", lower_ranks=[1000, 125]),
                 main=[], wire=[], bound_checks=0, raw_archives=[], files={})
    arrays, audit["data"] = load_data(args.local_dir, args.workers)
    print("verified", audit["data"]["verified_jpegs"], flush=True)
    tables = experiment(arrays, audit)
    primary = next(item["paired"] for item in audit["main"]
                   if item["role"] == TEST and item["p"] == 0 and item["box_B"] == 0)
    audit["decision"] = dict(primary_public_256_K16_no_loss=True,
                             forward_gate=primary["forward_gate"],
                             reverse_gate=primary["reverse_LCB95_gt_002"],
                             holdout_action="sealed")
    assert len(tables["per_location_metrics"]) == 55*4*25
    assert len(tables["sketch_vs_killers_curve"]) == 1384
    assert len(tables["bg_and_erasure_ablations"]) == 2616
    OUT.mkdir(exist_ok=True)
    for name, rows in tables.items():
        path = OUT/(name+".csv")
        with path.open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            for r in rows:
                writer.writerow({k: format(v, ".9g") if isinstance(v, float) else v for k, v in r.items()})
        assert path.stat().st_size < 1000000
        audit["files"][path.name] = dict(rows=len(rows), sha256=sha(path.read_bytes()))
    result = json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False)+"\n"
    assert len(result.encode()) < 1000000
    (OUT/"dev_summary.json").write_text(result, encoding="utf8")
    print(audit["files"])


if __name__ == "__main__":
    main()
