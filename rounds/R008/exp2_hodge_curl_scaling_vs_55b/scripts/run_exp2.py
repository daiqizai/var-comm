"""R008 EXP2. CPU only. Input is the pinned development manifest."""
import argparse
import csv
import ctypes as ct
import hashlib
import json
import math
import os
import struct
import zlib
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import combinations, product
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix
from scipy.stats import kendalltau

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261228
BUDGETS = (64, 96, 128, 192, 256, 512)
P = (0., .1, .2, .3)
PRIMARY = (128, .2)
TRACES, BOOT = 64, 20000
METHODS = ("Direct_TernaryCombinadic_RS", "Direct_QuantizedMargin_RS",
           "Borda_ScalarOnly_RS", "Borda_Plus_SignFlipExceptions_RS",
           "BordaSorted_2DDelta_Zstd_RS", "Hodge_Grad_Plus_SparseCurl_UEP_RS")
SHA = "098991f8ce1bf73c50337976b14663f881c202edd4df6e0cf6e8c6ce7278e154"


def read_pool(data, prefix, n, m):
    people = data[prefix + "_users"]
    rows = {u["user_id"]: u["ratings"] for u in people}
    groups = data[prefix + "_committees_64"]
    ids = [u for c in groups for u in c["user_ids"]]
    assert len(rows) == len(people) == n and len(groups) == n // 64
    assert len(set(ids)) == len(ids) == 64 * len(groups) and set(ids) <= rows.keys()
    assert all(len(c["user_ids"]) == 64 for c in groups)
    names = {c["committee_id"] for c in groups}
    assert len(names) == len(groups)
    a = np.array([rows[u] for u in ids + sorted(rows.keys() - set(ids))], float)
    assert a.shape == (n, m) and np.isfinite(a).all()
    return a, set(rows), names


@lru_cache(None)
def graph(m):
    i, j = np.triu_indices(m, 1)
    inc = np.eye(m)[i] - np.eye(m)[j]
    lookup = np.zeros((m, m), int)
    lookup[i, j] = lookup[j, i] = np.arange(len(i))
    a, b, c = np.array(list(combinations(range(m), 3))).T
    return i, j, inc, lookup, (lookup[a, b], lookup[b, c], lookup[a, c])


def compare(a, positive=False):
    i, j = graph(a.shape[1])[:2]
    valid = (a[:, i] > 0) & (a[:, j] > 0)
    x = np.sign(a[:, i] - a[:, j])
    return (x * valid if positive else x), valid


def norm2(a):
    return np.einsum("...i,...i->...", a, a)


def project(x, m):
    inc = graph(m)[2]
    s = (x @ inc) / m
    g = s @ inc.T
    r = x - g
    err = np.abs(norm2(x) - norm2(g) - norm2(r))
    assert err.max() < 1e-12 and np.abs(r @ inc).max() < 1e-12
    return s, r, float(err.max())


def committees(x):
    return x[:len(x)//64*64].reshape(-1, 64, x.shape[1]).mean(1)


def bounds(v, draws, loo):
    lo = np.partition(draws, (124, 999))
    return dict(estimate=float(v), LCB95=float(lo[999]), LCB99_375=float(lo[124]),
                loo_min=float(min(loo)), loo_max=float(max(loo)))


def mean_test(x):
    idx = np.random.default_rng(SEED).integers(len(x), size=(BOOT, len(x)))
    return bounds(x.mean(), x[idx].mean(1), (x.sum()-x)/(len(x)-1))


def structure(z, r, rt):
    n = len(z)
    # Independent-user covariance trace (B), distinct from the fixed-pool B_N.
    b = norm2(z-z.mean(0)).sum()/(n-1)
    pairs = np.sum(r[0:len(r)-1:2]*r[1::2], axis=1)
    out = {"B": float(b), "adjacent_pairs": mean_test(pairs), "pair_count": len(pairs)}
    if rt is not None:
        out["train_cross"] = mean_test(r @ rt.mean(0))
        # Propagate uncertainty in both independent pools too.
        rng = np.random.default_rng(SEED)
        def resample(a):
            return (rng.multinomial(len(a), np.full(len(a), 1/len(a)), BOOT)/len(a)) @ a
        boot = (resample(r)*resample(rt)).sum(1)
        loo = np.r_[((r.sum(0)-r) @ rt.mean(0))/(len(r)-1),
                    ((rt.sum(0)-rt) @ r.mean(0))/(len(rt)-1)]
        out["both_pools"] = bounds(r.mean(0) @ rt.mean(0), boot, loo)
    else:
        # Two disjoint halves of ALL 980 users. Cluster adjacent-pair test above
        # uses the registered full committees only.
        out["half_pool_dot"] = float(z[:n//2].mean(0) @ z[n//2:].mean(0))
    for item in list(out.values()):
        if isinstance(item, dict):
            a = item["estimate"]
            item["U_star"] = float(b/a) if a > 0 else None
    return out


def scale_real(args):
    domain, a, train, positive = args
    n, m = a.shape
    x, valid = compare(a, positive)
    _, z, _ = project(x, m)
    _, r, err = project(committees(x), m)
    rt = None
    if train is not None:
        _, rt, train_err = project(committees(compare(train, positive)[0]), m)
        err = max(err, train_err)
    info = structure(z, r, rt)
    info["registered_sparsity"] = {str(t): float((abs(r) > t+1e-14).mean())
                                   for t in (0, .01, .05, .1, .15, .2)}
    info.update(orth_max=err, both_positive=float(valid.mean()),
                min_edge_coverage=float(valid.mean(0).min()),
                max_edge_coverage=float(valid.mean(0).max()))
    mu = z.mean(0)
    floor, bn = norm2(mu), norm2(z-mu).mean()
    info.update(pool_floor=float(floor), B_N=float(bn))
    # Independent ordered-pair expansion, no reliance on the centered variance.
    gram = z @ z.T
    diag = gram.trace()/n
    cross = (gram.sum()-gram.trace())/(n*(n-1))
    info["off_diagonal_mean"] = float(cross)
    rows = []
    rng = np.random.default_rng(SEED+1)
    for u in (8, 16, 32, 64, 128, 256, 512, 1024):
        if u > n:
            break
        expected = floor + (n-u)*bn/(u*(n-1))
        check = (diag + (u-1)*cross)/u
        assert abs(check-expected) < 1e-12
        samples = np.stack([x[rng.choice(n, u, replace=False)].mean(0) for _ in range(4096)])
        _, resid, e = project(samples, m)
        rows.append(scaling_row(domain, "both_positive" if positive else "ordinal",
                                n, m, u, resid, e, expected, check, floor, bn))
    return rows, info


def scaling_row(domain, rule, n, m, u, r, err, theory, check, floor, bn):
    energies = norm2(r)
    se = energies.std(ddof=1)/math.sqrt(len(r))
    diff = energies.mean()-theory
    assert abs(diff) < 6*se+1e-12
    return dict(domain=domain, rule=rule, N=n, M=m, U=u, draws=len(r),
                pool_floor=floor, B_N=bn, theory=theory, pair_expansion=check,
                identity_abs=abs(check-theory), observed=energies.mean(),
                mc_se=se, mc_z=diff/se, orth_max=err,
                **{f"frac_abs_gt_{t}": (abs(r) > t+1e-14).mean()
                   for t in (0, .01, .05, .1, .15, .2)})


def synthetic(m):
    rng = np.random.default_rng(SEED+m)
    # Nested sizes of independent iid permutations, not resampled real users.
    i, j = graph(m)[:2]
    totals = np.zeros((2048, len(i)))
    coef = (m-1)*(m-2)/6
    rows = []
    last = 0
    for u in (8, 16, 32, 64, 128, 256, 512, 1024):
        for start in range(0, len(totals), 32):
            ranks = rng.random((32, u-last, m)).argsort(axis=2).astype(np.int8)
            votes = np.sign(ranks[..., i]-ranks[..., j])
            if start == last == 0:
                single_energy = norm2(project(votes[0].astype(float), m)[1])
                observed_single = single_energy.mean()
                assert np.max(abs(single_energy-coef)) < 1e-12
            totals[start:start+32] += votes.sum(1)
        last = u
        _, r, e = project(totals/u, m)
        rows.append(scaling_row("iid", "permutations", "", m, u, r, e, coef/u,
                                observed_single/u, 0., coef))
    return rows


# Systematic Reed-Solomon by evaluation of Lagrange basis polynomials.
def field():
    exp = np.zeros(255, int)
    log = np.zeros(256, int)
    a = 1
    for i in range(255):
        exp[i], log[a] = a, i
        a <<= 1
        if a & 256:
            a ^= 0x11d
    assert len(set(exp)) == 255
    mul = exp[(log[:, None]+log)%255].astype(np.uint8)
    mul[0] = mul[:, 0] = 0
    return mul, exp[-log % 255]


MUL, INV = field()
HEADER = struct.Struct("<4sBBHII")


@lru_cache(None)
def lagrange(src, dst):
    mat = np.ones((len(dst), len(src)), np.uint8)
    for h, x in enumerate(src):
        for y in src:
            if x != y:
                mat[:, h] = MUL[mat[:, h], MUL[np.array(dst)^y, INV[x^y]]]
    return mat


def transform(block, src, dst):
    return np.bitwise_xor.reduce(MUL[lagrange(src, dst)[:, :, None], block], axis=1)


def send(mode, layer, frame, count, budget, n, minimum=1):
    width, extra = divmod(budget-16*n, n)
    k = max(minimum, (len(frame)+width-1)//width)
    assert 1 <= k <= n <= 16 and 0 < len(frame) < 512 and 0 <= count < 512
    meta = len(frame) | count << 9 | k << 18 | n << 23
    raw = np.frombuffer(frame.ljust(k*width, b"\0"), np.uint8).reshape(k, width)
    coded = transform(raw, tuple(range(k)), tuple(range(n)))
    assert np.array_equal(coded[:k], raw)
    packets = []
    for idx, buf in enumerate(coded):
        body = buf.tobytes() + bytes(int(idx < extra))
        fields = (b"R08F", mode, layer, idx, meta)
        crc = zlib.crc32(HEADER.pack(*fields, 0)[:12] + body)
        packets.append(HEADER.pack(*fields, crc) + body)
    assert sum(map(len, packets)) == budget
    return packets, k


def receive(packets, mode, layer, budget, n):
    width, extra = divmod(budget-16*n, n)
    valid = {}
    meta = None
    for pkt in packets:
        if len(pkt) < 16:
            continue
        magic, mid, lid, idx, v, crc = HEADER.unpack_from(pkt)
        if (zlib.crc32(pkt[:12]+pkt[16:]) != crc or
                (magic, mid, lid) != (b"R08F", mode, layer) or idx >= n or
                len(pkt) != 16+width+(idx < extra)):
            continue
        if meta is not None and meta != v:
            return None
        meta = v
        valid[idx] = pkt[16:16+width]
    if not valid:
        return None
    size, count, k = meta & 511, (meta >> 9) & 511, (meta >> 18) & 31
    if meta >> 23 != n or not (1 <= k <= len(valid) and 0 < size <= k*width):
        return None
    ids = tuple(sorted(valid)[:k])
    data = b"".join(valid[i] for i in ids)
    if ids != tuple(range(k)):
        a = np.frombuffer(data, np.uint8).reshape(k, width)
        data = transform(a, ids, tuple(range(k))).tobytes()
    return data[:size], count


ZSTD = ct.CDLL("libzstd.so.1")
for func in (ZSTD.ZSTD_compress, ZSTD.ZSTD_decompress):
    func.restype = ct.c_size_t
    func.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_char_p, ct.c_size_t]
ZSTD.ZSTD_compress.argtypes += [ct.c_int]
ZBUF = ct.create_string_buffer(4096)


def zstd(raw, decode=False):
    size = (ZSTD.ZSTD_decompress(ZBUF, len(ZBUF), raw, len(raw)) if decode else
            ZSTD.ZSTD_compress(ZBUF, len(ZBUF), raw, len(raw), 5))
    assert size <= len(ZBUF)
    return ZBUF.raw[:size]


def wrap(*variants):
    best = None
    for i, raw in enumerate(variants):
        candidates = (raw, zlib.compress(raw, 9), zstd(raw))
        for j, body in enumerate(candidates):
            if best is None or len(body)+1 < len(best):
                best = bytes([3*i+j])+body
    return best


def unwrap(frame):
    variant, fmt = divmod(frame[0], 3)
    data = frame[1:]
    if fmt == 1:
        data = zlib.decompress(data)
    if fmt == 2:
        data = zstd(data, True)
    return variant, data


def nbytes(n, bits):
    return (n*bits+7)//8


def pack(values, bits):
    x = np.asarray(values, np.uint16)
    planes = (x[:, None] >> np.arange(bits, dtype=np.uint16)) & 1
    return np.packbits(planes, bitorder="little").tobytes()


def unpack(buf, n, bits):
    a = np.unpackbits(np.frombuffer(buf, np.uint8), bitorder="little")[:n*bits]
    return a.reshape(n, bits).astype(int) @ (1 << np.arange(bits))


def ternary(digits):
    x = 0
    for v in reversed(digits):
        x = x*3 + int(v)
    return x.to_bytes(((3**len(digits)-1).bit_length()+7)//8, "little")


def unternary(data, count):
    x = int.from_bytes(data, "little")
    out = np.empty(count, int)
    for i in range(count):
        x, out[i] = divmod(x, 3)
    assert x == 0
    return out


def tests():
    rng = np.random.default_rng(SEED)
    cases = 0
    for n in range(1, 17):
        for k in range(1, n+1):
            frame = rng.bytes(16*k-1)
            packets, actual = send(1, 0, frame, 276, 32*n, n)
            assert k == actual
            subsets = (combinations(range(n), k) if n <= 8 else
                       [rng.choice(n, k, replace=False) for _ in range(10)])
            for subset in subsets:
                got = [packets[i] for i in subset]
                assert receive(got, 1, 0, 32*n, n) == (frame, 276)
                bad = bytearray(got[0])
                bad[-1] ^= 1
                assert receive([bytes(bad)]+got[1:], 1, 0, 32*n, n) is None
                cases += 1
    assert len(ternary([2]*276)) == 55
    f = wrap(ternary([2, 0, 1]*92))
    for n, k in ((1, 1), (2, 2), (4, 4)):
        assert send(1, 0, b"\0"+bytes(55), 276, 128, n)[1] == k
    assert unwrap(f)[1] == ternary([2, 0, 1]*92)
    for b in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12):
        v = rng.integers(1 << b, size=276)
        assert np.array_equal(unpack(pack(v, b), 276, b), v)
    for raw in (bytes(200), rng.bytes(276)):
        assert zstd(zstd(raw), True) == raw
    return cases


# Profiles are public functions of (budget, design erasure probability, method).
# g=12 represents exactly the integer Borda sum in units 1/(64*M).
GBITS = (4, 5, 6, 7, 9, 12)
RBITS = (4, 6, 8, 10, 12)
QBITS = (2, 3, 4, 6)


def profiles():
    yield (0, 0, 0)
    for q in QBITS:
        for style in (0, 1, 2):
            yield (1, style, q)
    for g in GBITS:
        yield (2, g, 0)
        yield (3, g, 0)
        for q in (0, *QBITS):
            yield (4, g, q)
        for q in RBITS:
            yield (5, g, q)


def denominator(bits, m, curl=False):
    if bits == 12:
        return 64*m
    return {4: 32, 6: 64, 8: 128, 10: 512}[bits] if curl else 2**(bits-1)-1


def scores(s, g):
    den = denominator(g, len(s))
    v = np.round(s*den, 12)
    q = np.floor(v).astype(int)
    # Constrained rounding keeps the inferred last score in range.
    q[np.argsort(q-v, kind="stable")[:-q.sum()]] += 1
    assert q.sum() == 0 and abs(q).max() < 2**(g-1)
    return pack(q[:-1] + (1 << (g-1)), g)


def gradient(buf, g, m):
    q = unpack(buf, m-1, g) - (1 << (g-1))
    return np.r_[q, -q.sum()] @ graph(m)[2].T / denominator(g, m)


def uniform(y, bits, style):
    half = 1 << (bits-1)
    if style == 0:
        return np.clip(np.floor(y*half).astype(int)+half, 0, 2*half-1)
    scale = (half-1) * (1 if style == 1 else 4)
    return np.clip(np.rint(y*scale).astype(int), 1-half, half-1)+half


def inverse_uniform(code, bits, style):
    half = 1 << (bits-1)
    if style == 0:
        return (code-half+.5)/half
    return (code-half)/((half-1)*(1 if style == 1 else 4))


def sorted_edges(grad, m):
    i, j, inc, lookup, _ = graph(m)
    perm = np.argsort(-(grad @ inc).round(11), kind="stable")
    a, b = perm[i], perm[j]
    return lookup[a, b], np.sign(b-a)


def sparse_frames(header, ids, value, bits, e):
    # Both formats carry the full support. Count is in meta_u32.
    width = (e-1).bit_length()
    mask = np.zeros(e, np.uint8)
    for t in range(len(ids)+1):
        if t:
            mask[ids[t-1]] = 1
        vals = pack(value[:t], bits)
        by_id = header + pack(ids[:t], width) + vals
        ordered = value[:t][np.argsort(ids[:t])]
        by_mask = header + np.packbits(mask, bitorder="little").tobytes() + pack(ordered, bits)
        yield wrap(by_id, by_mask)


def rle(x):
    if not len(x):
        return b""
    starts = np.flatnonzero(np.r_[True, x[1:] != x[:-1]])
    counts = np.diff(np.r_[starts, len(x)])
    if counts.max() > 255:
        return bytes(1024)  # Never shorter than the direct representation.
    return np.stack((x[starts], counts), axis=1).astype(np.uint8).tobytes()


def sorted_frames(header, v, bits, m):
    delta = v.copy()
    i = graph(m)[0]
    delta[1:] = np.where(i[1:] == i[:-1], v[1:]-v[:-1], v[1:])
    delta %= (1 << bits) if bits else 3
    for t in range(len(v)+1):
        d = delta[:t]
        yield wrap(header + (pack(d, bits) if bits else ternary(d)),
                   header + rle(d), header + d.astype(np.uint8).tobytes())


def direct_frames(v, prior):
    diff = (v-prior) % 3
    for t in range(len(v)+1):
        a, b = v[:t], diff[:t]
        yield wrap(ternary(a), ternary(b), pack(b, 2), b.astype(np.uint8).tobytes())


def clip(x):
    return np.clip(x.round(12), -1., 1.)


def pure_gradient(g):
    # A single scale preserves the entire gradient subspace and all signs.
    return g/max(1., abs(g).max())


class Source:
    """All side information here is derived from training data or the wire."""
    def __init__(self, prior, magnitude, m):
        self.m = m
        self.prior = prior
        self.mag = magnitude
        self.order = np.argsort(abs(prior), kind="stable")

    def encode(self, y, profile, split=False):
        """Return base graph, ordered replacements, frames, optional UEP base."""
        mode, g, q = profile
        e = len(y)
        ids = self.order
        if mode == 0:
            v = np.sign(y[ids]).astype(int)+1
            ref = np.sign(self.prior[ids]).astype(int)+1
            frames = direct_frames(v, ref)
            return self.prior, ids, (v-1)*self.mag[ids], frames, None
        if mode == 1:
            v = uniform(y[ids], q, g)
            frames = (wrap(pack(v[:t], q)) for t in range(e+1))
            return self.prior, ids, inverse_uniform(v, q, g), frames, None
        s, r, _ = project(y, self.m)
        head = scores(s, g)
        base = gradient(head, g, self.m)
        if mode == 2:
            return base, ids[:0], y[:0], [wrap(head)], None
        if mode == 3:
            ids = np.flatnonzero(np.sign(base) != np.sign(y))
            ids = ids[np.argsort(-abs(y[ids]), kind="stable")]
            v = np.sign(y[ids]).astype(int)+1
            frames = sparse_frames(head, ids, v, 2, e)
            return base, ids, (v-1)*self.mag[ids], frames, None
        if mode == 4:
            ids, sign = sorted_edges(base, self.m)
            ordered = y[ids]*sign
            if q:
                v = uniform(ordered, q, 1)
                updated = inverse_uniform(v, q, 1)*sign
            else:
                v = np.sign(ordered).astype(int)+1
                updated = (v-1)*sign*self.mag[ids]
            return base, ids, updated, sorted_frames(head, v, q, self.m), None
        ids = np.argsort(-abs(r).round(12), kind="stable")
        den = denominator(q, self.m, True)
        half = 1 << (q-1)
        v = np.clip(np.rint(r[ids]*den).astype(int), -half, half-1)
        frames = sparse_frames(b"" if split else head, ids, v+half, q, e)
        return base, ids, base[ids]+v/den, frames, wrap(head) if split else None

    def decode(self, profile, block, enhancement=None, split=False):
        if block is None:
            return self.prior
        mode, g, q = profile
        m, e = self.m, len(self.prior)
        frame, t = block
        variant, raw = unwrap(frame)
        ids = self.order[:t]
        if mode in (0, 1):
            out = self.prior.copy()
            if mode == 0:
                if variant < 2:
                    v = unternary(raw, t)
                elif variant == 2:
                    v = unpack(raw, t, 2)
                else:
                    v = np.frombuffer(raw, np.uint8).astype(int)
                if variant:
                    v = (v+np.sign(self.prior[ids]).astype(int)+1) % 3
                out[ids] = (v-1)*self.mag[ids]
            else:
                out[ids] = inverse_uniform(unpack(raw, t, q), q, g)
            return out
        h = nbytes(m-1, g)
        out = gradient(raw[:h], g, m)
        raw = raw[h:]
        if mode == 2:
            clean = pure_gradient(out)
            assert norm2(project(clean, m)[1]) < 1e-20
            return clean
        if split:
            if enhancement is None:
                return clip(out)
            frame, t = enhancement
            variant, raw = unwrap(frame)
        if mode in (3, 5):
            width = (e-1).bit_length()
            if variant:
                ids = np.flatnonzero(unpack(raw, e, 1))
                raw = raw[nbytes(e, 1):]
            else:
                ids = unpack(raw, t, width)
                raw = raw[nbytes(t, width):]
            assert len(ids) == t and len(set(ids)) == t
            if mode == 3:
                out[ids] = (unpack(raw, t, 2)-1)*self.mag[ids]
            else:
                out[ids] += (unpack(raw, t, q)-(1 << (q-1)))/denominator(q, m, True)
        if mode == 4:
            ids, sign = sorted_edges(out, m)
            if variant == 0:
                v = unpack(raw, t, q) if q else unternary(raw, t)
            else:
                v = np.frombuffer(raw, np.uint8).astype(int)
                if variant == 1:
                    v = np.repeat(v[::2], v[1::2])
            i = graph(m)[0]
            for j in range(1, t):
                if i[j] == i[j-1]:
                    v[j] += v[j-1]
            v %= (1 << q) if q else 3
            val = inverse_uniform(v, q, 1) if q else (v-1)*self.mag[ids[:t]]
            out[ids[:t]] = val*sign[:t]
        return clip(out)


def single(b):
    for n in range(1, b//32+1):
        for k in range(1, n+1):
            yield (b, n, k)


@lru_cache(None)
def plans(b, split):
    if not split:
        return np.array([(*p, 0, 0, 0) for p in single(b)])
    return np.array([(*a, *c) for h in range(32, b, 32)
                     for a in single(h) for c in single(b-h) if a[1]*c[2] > c[1]*a[2]],
                    dtype=int).reshape(-1, 6)


def success_table():
    s = np.zeros((17, 18, len(P)))
    for n in range(1, 17):
        for k in range(n, 0, -1):
            for j, p in enumerate(P):
                s[n, k, j] = s[n, k+1, j]+math.comb(n, k)*(1-p)**k*p**(n-k)
    return np.clip(s, 0, 1)


SUCCESS = success_table()


def losses(y, a):
    return np.stack([np.sign(a) != np.sign(y), abs(y-a)], axis=-1).astype(float)


def curve(source, y, profile, split):
    base, ids, updates, frames, head = source.encode(y, profile, split)
    sizes = np.array(list(map(len, frames)))
    # Compression need not be monotone in prefix length.
    fit = np.full(497, -1, int)
    np.maximum.at(fit, sizes.clip(max=496), np.where(sizes <= 496, np.arange(len(sizes)), -1))
    fit = np.maximum.accumulate(fit)
    # Keep the originally frozen selection rule. Its secondary tie-breaker
    # uses clipped MAE as a proxy even for the pure-gradient mode.
    old = losses(y, clip(base))
    changes = losses(y[ids], clip(updates))-old[ids]
    sums = old.sum(0)+np.vstack((np.zeros(2), np.cumsum(changes, axis=0)))
    return (len(head) if head else 0, sizes[fit], sums[fit]/len(y),
            old.mean(0), losses(y, source.prior).mean(0), fit)


def tune_one(args):
    source, train, profile, split = args
    h, sizes, risk, grad, prior, fit = map(np.array, zip(*(
        curve(source, y, profile, split) for y in train)))
    results = {}
    for b in BUDGETS:
        options = plans(b, split)
        if not len(options):
            continue
        a, n, k, c, l, j = options.T
        width = a//n-16
        tail = c//l-16 if split else width
        cap = tail*j if split else width*k
        ok = (fit[:, cap] >= 0).all(0)
        if split:
            kh = (h[:, None]+width-1)//width
            ok &= (kh <= k).all(0)
            ph = SUCCESS[n, kh]
        if not ok.any():
            continue
        actual = (sizes[:, cap]+tail-1)//tail
        if split:
            actual = np.maximum(actual, (l*kh)//n+1)
        prob = SUCCESS[l if split else n, actual.clip(max=17)]
        ref = grad if split else prior
        diff = risk[:, cap, :]-ref[:, None, :]
        if split:
            mean = prior.mean(0) + np.einsum("ijk,il->jkl", ph, grad-prior)/len(train)
            prob = ph*prob
        else:
            mean = prior.mean(0)
        expected = mean + np.einsum("ijk,ijl->jkl", prob, diff)/len(train)
        for pi, p in enumerate(P):
            idx = np.flatnonzero(ok)
            tri, mae = expected[idx, pi].round(13).T
            best = idx[np.lexsort((n[idx]+l[idx], mae, tri))[0]]
            point = expected[best, pi].round(13).tolist()
            results[b, p] = (*point, int(n[best]+l[best]), profile, tuple(options[best].tolist()))
    return results


def tune(pool, source, train):
    candidates = [(source, train, pr, split) for pr in profiles()
                  for split in ((False, True) if pr[0] == 5 else (False,))]
    best = {}
    for job, table in zip(candidates, pool.map(tune_one, candidates)):
        for (b, p), item in table.items():
            key = (job[2][0], b, p, job[3])
            best[key] = min(best.get(key, item), item)
    chosen, report = {}, []
    for mode, b, p in product(range(6), BUDGETS, P):
        key = mode, b, p
        alt = [best[(*key, False)]]
        if (*key, True) in best:
            alt.append(best[(*key, True)])
        tri, mae, _, profile, plan = min(alt)
        chosen[key] = profile, plan
        report.append(dict(mode=mode, B=b, p=p, profile=profile, plan=plan,
                           train_tri=tri, train_mae=mae, single_tri=alt[0][0],
                           uep_tri=alt[1][0] if len(alt)>1 else None,
                           best_uep=alt[1][3:] if len(alt)>1 else None))
    return chosen, report


def selected(source, y, config):
    profile, (a, n, k, c, l, j) = config
    base, ids, new, frames, head = source.encode(y, profile, bool(c))
    capacity = (c//l-16)*j if c else (a//n-16)*k
    ready = [(t, f) for t, f in enumerate(frames) if len(f) <= capacity]
    assert ready and (not c or len(head) <= (a//n-16)*k)
    t, frame = ready[-1]
    expected = base.copy()
    expected[ids[:t]] = new[:t]
    blocks = [(frame, t, a, n)] if not c else [(head, 0, a, n), (frame, t, c, l)]
    if profile[0] == 2:
        return blocks, pure_gradient(expected), pure_gradient(base)
    return blocks, clip(expected), clip(base)

@lru_cache(None)
def transitivity(m):
    ab, bc, ac = graph(m)[-1]
    rows = np.repeat(np.arange(len(ab)), 3)
    cols = np.stack((ab, bc, ac), axis=1).ravel()
    mat = csr_matrix((np.tile([1., 1., -1.], len(ab)), (rows, cols)))
    return LinearConstraint(mat, 0, 1)


@lru_cache(1024)
def rankings(m, key):
    y = np.frombuffer(key, dtype=np.float64)
    inc = graph(m)[2]
    borda = (y @ inc).round(9)
    # Binary order variables x_ij. Enforce 0 <= x_ij+x_jk-x_ik <= 1.
    sol = milp(-y*10000, integrality=1, bounds=Bounds(0, 1),
               constraints=transitivity(m), options={"mip_rel_gap": 0.})
    assert sol.success
    x = np.rint(sol.x)
    rank = (2*x-1) @ inc
    assert len(set(rank)) == m and np.array_equal(rank @ inc.T > 0, x.astype(bool))
    return borda, rank


METRICS = ("tri", "non_tie", "weak", "margin_mae", "cycle_mae",
           "borda_tau_b", "borda_pair", "kemeny_tau_b", "kemeny_pair")


def metrics(y, yhat, m):
    mismatch = np.sign(y) != np.sign(yhat)
    def rate(mask):
        return float(mismatch[mask].mean()) if mask.any() else np.nan
    i, j, inc, _, (ab, bc, ac) = graph(m)
    d = y-yhat
    result = [mismatch.mean(), rate(y != 0), rate(abs(y) <= .15), abs(d).mean(),
              abs(d[ab]+d[bc]-d[ac]).mean()]
    for a, b in zip(rankings(m, y.tobytes()), rankings(m, yhat.tobytes())):
        pair = np.mean(np.sign(a[i]-a[j]) == np.sign(b[i]-b[j]))
        tau = kendalltau(a, b).statistic if np.ptp(b) and np.ptp(a) else float(pair == 1)
        result.extend([tau, pair])
    return np.array(result)


def transmit(profile, blocks, traces):
    """Simulate the entire packet channel. Cache RX by the actual erasure mask."""
    mode = profile[0]
    split = len(blocks) == 2
    offset, minimum = 0, 1
    info, complete, sample, probs = [], [], [], []
    for h, (frame, t, b, n) in enumerate(blocks):
        layer = 1+h if split else 0
        packets, k = send(mode, layer, frame, t, b, n, minimum)
        if split and h == 0:
            minimum = blocks[1][-1]*k//n+1
        obs = receive(packets, mode, layer, b, n)
        assert obs == (frame, t)
        complete.append(obs)
        prob = SUCCESS[n, k, P.index(traces[0])]
        mask = traces[1][:, offset:offset+n] >= traces[0]
        unique, inv = np.unique(mask, axis=0, return_inverse=True)
        good = []
        for keep in unique:
            got = receive([pkt for pkt, ok in zip(packets, keep) if ok], mode, layer, b, n)
            assert got == (obs if keep.sum() >= k else None)
            good.append(got is not None)
        sample.append(np.asarray(good)[inv.ravel()])
        offset += n
        probs.append(prob)
        info.extend([n, k, len(frame), frame[0]])
    if split:
        assert info[0]*info[5] > info[4]*info[1]
        weights = [1-probs[0], probs[0]*(1-probs[1]), probs[0]*probs[1]]
        state = sample[0].astype(int)*(1+sample[1].astype(int))
    else:
        info.extend([0]*4)
        weights = [1-probs[0], 0., probs[0]]
        state = sample[0].astype(int)*2
    assert abs(sum(weights)-1) < 1e-12
    return complete, info, np.array(weights), np.bincount(state, minlength=3)/TRACES


def raw_audit(y, source):
    d = np.sign(y[source.order]).astype(int)+1
    ref = np.sign(source.prior[source.order]).astype(int)+1
    diff = (d-ref) % 3
    raw = ternary(d)
    choices = (ternary(diff), pack(diff, 2), diff.astype(np.uint8).tobytes())
    shortest = wrap(raw, *choices)
    return [len(raw), 1+len(raw), 1+min(len(zlib.compress(a, 9)) for a in choices),
            1+min(len(zstd(a)) for a in choices), len(shortest), int(len(shortest) <= 48)]


def full_table_controls(y, source, trace, score):
    """Fixed 128 B checks. No prefix substitution or additional fitted parameters."""
    digits = np.sign(y[source.order]).astype(int)+1
    raw = b"\0"+ternary(digits)
    ref = np.sign(source.prior[source.order]).astype(int)+1
    delta = (digits-ref) % 3
    shortest = wrap(raw[1:], ternary(delta), pack(delta, 2), delta.astype(np.uint8).tobytes())
    controls = {}
    for label, payload, n in (("raw_n1", raw, 1), ("raw_n2", raw, 2),
                              ("raw_n4", raw, 4), ("shortest_n2", shortest, 2)):
        pr = (0, 0, 0)
        got, info, prob, mc = transmit(pr, [(payload, len(y), 128, n)], (.2, trace))
        full = source.decode(pr, *got)
        assert np.array_equal(np.sign(full), np.sign(y))
        states = np.stack([score(source.prior), score(full), score(full)])
        controls[label] = (info[1], len(payload), prob @ states, mc @ states)
    return controls


def evaluate_committee(args):
    domain, rule, idx, y, src, chosen = args
    m = src.m
    cached = {}
    def score(yhat):
        key = yhat.tobytes()
        if key not in cached:
            cached[key] = metrics(y, yhat, m)
        return cached[key]
    baseline = score(src.prior)
    results = []
    trace = np.random.default_rng([SEED, m, idx]).random((TRACES, 16))
    selected_cache = {}
    for (mode, b, p), config in chosen.items():
        profile, plan = config
        if config not in selected_cache:
            selected_cache[config] = selected(src, y, config)
        blocks, expected, base = selected_cache[config]
        assert sum(block[2] for block in blocks) == b
        received, info, prob, mc = transmit(profile, blocks, (p, trace))
        assert info[1] <= plan[2] and info[5] <= plan[5]
        split = len(blocks) == 2
        full = src.decode(profile, *received, split=split)
        assert np.allclose(full, expected, atol=1e-11, rtol=0)
        if split:
            partial = src.decode(profile, received[0], split=True)
            assert np.allclose(partial, base)
        else:
            partial = full
        states = np.stack([baseline, score(partial), score(full)])
        exact, simulated = prob @ states, mc @ states
        if p == 0:
            assert np.allclose(exact, simulated, equal_nan=True)
        results.append((domain, rule, idx, mode, b, p, *info, blocks[-1][1],
                        *prob[:2], *mc[:2], *exact, *simulated))
    return results, raw_audit(y, src), baseline[0], full_table_controls(y, src, trace, score)


def delta_tests(loss):
    # Committee rows, six method columns. Select the minimum after each draw.
    n = len(loss)
    rng = np.random.default_rng(SEED)
    ids = rng.integers(n, size=(BOOT, n))
    boot = loss[ids].mean(1)
    loo = (loss.sum(0)-loss)/(n-1)
    def stat(x, relative=False):
        best = x[..., :-1].min(-1)
        d = best-x[..., -1]
        if relative:
            if np.any(best <= 0):
                return None
            d = d/best
        return d
    report = dict(best_method=METHODS[loss.mean(0)[:-1].argmin()],
                  committee_count=n, loss_by_mode=loss.mean(0).tolist())
    for name, relative in (("delta4", False), ("relative", True)):
        pts = [stat(v, relative) for v in (loss.mean(0), boot, loo)]
        report[name] = None if any(q is None for q in pts) else bounds(*pts)
        if name == "delta4":
            report["loo_delta4"] = pts[-1].tolist()
            report["loo_best_mode"] = loo[:, :-1].argmin(1).tolist()
    return report


FIELDS = ("domain", "rule", "committee", "mode", "B", "p",
          "n1", "k1", "bytes1", "tag1", "n2", "k2", "bytes2", "tag2", "count",
          "fallback", "base_only", "mc_fallback", "mc_base_only",
          *METRICS, *["mc_"+s for s in METRICS])


def numeric(x):
    if isinstance(x, (np.floating, float)):
        if np.isnan(x):
            return ""
        return format(x, ".9g")
    return x


def save_csv(name, rows):
    with (ROOT/"results"/name).open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(rows[0].keys())
        for row in rows:
            w.writerow(map(numeric, row.values()))


def summarize(all_results, chosen):
    individual, grid, report = [], [], {}
    for (domain, rule), batch in all_results.items():
        rows = [dict(zip(FIELDS, r, strict=True)) for case in batch for r in case[0]]
        assert len(rows) == len(batch)*144
        key = domain+"_"+rule
        audit = np.array([case[1] for case in batch])
        prior = np.mean([case[2] for case in batch])
        report[key] = dict(mean_full_ternary_bytes=dict(zip(
            ("raw", "tagged", "delta_zlib", "delta_zstd", "shortest", "fit_48_fraction"),
            audit.mean(0).tolist())), prior_tri=float(prior),
            raw_single_128_p20_tri=float(.2*prior))
        primary = [r for r in rows if (r["B"], r["p"]) == PRIMARY]
        direct = [r for r in primary if r["mode"] == 0]
        report[key]["complete_count"] = sum(r["count"] == (276 if domain == "Europe" else 45)
                                             for r in direct)
        report[key]["full_table_controls"] = {}
        for label in batch[0][3]:
            items = [case[3][label] for case in batch]
            k, sizes, analytic, sim = map(np.array, zip(*items))
            control = dict(k_min=int(min(k)), k_max=int(max(k)),
                           bytes_min=int(min(sizes)), bytes_max=int(max(sizes)),
                           mean_bytes=float(sizes.mean()))
            for field, vals in (("tri", analytic), ("mc_tri", sim)):
                mat = np.array([r[field] for r in primary]).reshape(len(batch), 6)
                mat[:, 0] = vals[:, 0]
                control[field] = delta_tests(mat)
                control[field]["direct_metrics"] = dict(zip(METRICS, np.nanmean(vals, 0).tolist()))
            report[key]["full_table_controls"][label] = control
        for field in ("tri", "mc_tri"):
            mat = np.array([r[field] for r in primary]).reshape(len(batch), 6)
            report[key][field] = delta_tests(mat)
        for mode, b, p in product(range(6), BUDGETS, P):
            part = [r for r in rows if (r["mode"], r["B"], r["p"]) == (mode, b, p)]
            assert len(part) == len(batch)
            prof, plan = chosen[mode, b, p]
            rec = dict(domain=domain, rule=rule, method=METHODS[mode], B=b, p=p,
                       committees=len(part), profile="/".join(map(str, prof)),
                       plan="/".join(map(str, plan)))
            for field in FIELDS[6:]:
                if field not in ("tag1", "tag2"):
                    vals = np.array([r[field] for r in part])
                    rec[field] = np.nanmean(vals) if np.isfinite(vals).any() else np.nan
            headers = 16*(rec["n1"]+rec["n2"])
            rec.update(header_B=headers, payload_B=rec["bytes1"]+rec["bytes2"],
                       parity_and_pad_B=b-headers-rec["bytes1"]-rec["bytes2"],
                       weak_valid=sum(np.isfinite(r["weak"]) for r in part))
            grid.append(rec)
        for r in rows:
            if rule == "ordinal" or (r["B"], r["p"]) == PRIMARY:
                # A compact record of the full grid, with raw trace frequencies
                # recorded as integer counts. Detailed expectations in grid CSV.
                item = dict(d=domain[0], rule=int(rule!="ordinal"), c=r["committee"],
                            m=r["mode"], B=r["B"], p=r["p"])
                for name in FIELDS[6:15]:
                    item[name] = r[name]
                for field in ("mc_fallback", "mc_base_only"):
                    item[field+"_n"] = int(round(r[field]*TRACES))
                for name in (*METRICS, "mc_tri"):
                    v = r[name]
                    item[name] = "" if np.isnan(v) else format(v, ".10g" if name in ("tri", "mc_tri") else ".6g")
                individual.append(item)
    save_csv("wire_shootout_europe_and_asia.csv", grid)
    save_csv("per_committee_metrics.csv", individual)
    return report, grid

def make_source(train, m):
    edges = graph(24)
    keep = edges[1] < m
    return Source(train.mean(0)[keep], np.maximum(abs(train).mean(0)[keep], 1/64), m)


def check_train(args):
    src, y, frozen = args
    risks = []
    cache = {}
    traces = np.random.default_rng(SEED).random((4, 16))
    for entry in frozen:
        profile, plan = entry["profile"], entry["plan"]
        config = profile, plan
        if config not in cache:
            cache[config] = selected(src, y, config)
        blocks, expected, base = cache[config]
        received, _, prob, _ = transmit(profile, blocks, (entry["p"], traces))
        full = src.decode(profile, *received, split=bool(plan[3]))
        assert np.allclose(expected, full)
        states = [src.prior, base, full]
        risks.append(prob @ np.array([losses(y, v).mean(0) for v in states]))
    return risks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    assert __debug__, "Assertions required"
    blob = (args.local_dir/"splits"/"R008"/"dev_only"/"exp2_dev_manifest.json").read_bytes()
    if hashlib.sha256(blob).hexdigest() != SHA:
        raise ValueError("Unexpected development manifest")
    data = json.loads(blob)
    train, ids, names = read_pool(data, "dev_train", 1536, 24)
    train_y = committees(compare(train)[0])
    test_count = tests()
    print("RS and CRC checks passed", test_count, flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        synth = [pool.submit(synthetic, m) for m in (24, 10)]
        source = make_source(train_y, 24)
        chosen, frozen = tune(pool, source, train_y)
        freeze_hash = hashlib.sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest()
        assert freeze_hash == "66fb96b453b314ef0d31a1776a720a04e00146e8b63d9db5f4c1371ee5eb2a76"
        print("Train profiles frozen", freeze_hash, flush=True)
        # Verify the vectorized optimizer via the actual packet and RX path.
        checks = list(frozen)
        for rec in frozen:
            if rec["best_uep"] is not None and (rec["B"], rec["p"]) == PRIMARY:
                profile, plan = rec["best_uep"]
                checks.append(dict(profile=profile, plan=plan, p=rec["p"],
                                   train_tri=rec["uep_tri"]))
        train_scores = np.mean(list(pool.map(check_train, [(source, y, checks) for y in train_y])), 0)
        discrepancy = max(abs(a[0]-r["train_tri"]) for a, r in zip(train_scores, checks))
        assert discrepancy < 1e-11
        scaling = [row for job in synth for row in job.result()]
        print("Frozen train RX verified", discrepancy, flush=True)
        europe, ei, en = read_pool(data, "dev_eval", 1920, 24)
        assert ids.isdisjoint(ei) and names.isdisjoint(en)
        asia, _, _ = read_pool(data, "cross_domain_asia_484", 980, 10)
        mechanisms, batches = {}, {}
        for domain, a in (("Europe", europe), ("Asia", asia)):
            for positive in (False, True):
                rule = "both_positive" if positive else "ordinal"
                rows, stats = pool.submit(scale_real, (domain, a, train if domain=="Europe"
                                                       else None, positive)).result()
                scaling.extend(rows)
                mechanisms[domain+"_"+rule] = stats
                src = make_source(committees(compare(train, positive)[0]), a.shape[1])
                y = committees(compare(a, positive)[0])
                jobs = [(domain, rule, i, v, src, chosen) for i, v in enumerate(y)]
                batches[domain, rule] = list(pool.map(evaluate_committee, jobs))
                print("Evaluated", domain, rule, len(y), flush=True)
    (ROOT/"results").mkdir(exist_ok=True)
    save_csv("curl_scaling_law.csv", scaling)
    wire, grid = summarize(batches, chosen)
    primary = wire["Europe_ordinal"]["tri"]
    gate = bool(primary["delta4"]["LCB99_375"] > .01 and primary["relative"]
                and primary["relative"]["LCB99_375"] > .1)
    # Guard the first blinded primary endpoints during the reporting audit.
    endpoints = [[w["tri"], w["mc_tri"]] for w in wire.values()]
    endpoint_sha = hashlib.sha256(json.dumps(endpoints, sort_keys=True).encode()).hexdigest()
    assert endpoint_sha == "a4715f47c57a2192340b33a4f0b32bd313df956a912cbbee2430f64c9733d772"
    result = dict(first_pass_endpoints_sha256=endpoint_sha, experiment="R008-EXP2", manifest_sha256=SHA,
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  gpu_hours=0., holdout_accessed=False, seed=SEED, bootstrap=BOOT,
                  traces=TRACES, order_stats=[1000, 125], primary_budget=128, primary_p=.2,
                  train_committees=24, methods=METHODS, rs_crc_tests=test_count,
                  freeze_sha256=freeze_hash, train_rx_max_tri_error=discrepancy,
                  scaling_max_abs_z=max(abs(r["mc_z"]) for r in scaling),
                  max_orth_error=max(r["orth_max"] for r in scaling),
                  max_mc_analytic_tri_gap=max(abs(r["tri"]-r["mc_tri"]) for r in grid),
                  mechanism=mechanisms, primary=wire, frozen=frozen,
                  gate_passed=gate, verdict="eligible" if gate else "NEG-01/NEG-03")
    (ROOT/"results"/"dev_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)+"\n", encoding="utf8")
    for path in (ROOT/"results").iterdir():
        assert path.stat().st_size < 1_000_000, path.name
    print("Europe primary", primary["delta4"], "gate", gate)


if __name__ == "__main__":
    main()
