"""R008-EXP4. CPU-only, paired erasures, two-site conditional audit."""
import argparse
import csv
import ctypes as ct
import gzip
import hashlib
import io
import itertools as it
import json
import math
import random
import struct
import zipfile
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

SEED = 20261228
ROOT = Path(__file__).resolve().parents[1]
MANIFEST = 'ed55963811c5486a553586f848b9c3e7974f066c8269968c4532dc0fadc9915e'
SITES = ('Workplace', 'SFHH')
TIMES = (900, 3600, 14400)
BUDGETS = (128, 256, 512, 1024, 2048)
ERASURES = (0., .20, .35)
ORDERS = ('Orig_Order', 'Full_TimeReverse', 'Local_AdjSwap_50pct', 'Global_TimeShuffle')
METHODS = ('B0_ZeroBit_PriorDecision', 'B1_RawEvents_Delta_Zstd_RS',
           'B2_DirectReachMatrix_Bitpack_RS', 'B3_SparsePairs_Or_Complement_RS',
           'B4_StaticComponents_Only_Abstain', 'B5_StaticComp_Plus_ExactExceptions_SingleRS',
           'B6_Quotient_EqualProtection', 'Proposed_Quotient_LayeredException_UEP')
SHORT = ('B0', 'B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'UEP')
PACKET, PAY, TRACES = 128, 112, 32
HEADER = struct.Struct('<4sBBHII')
assert HEADER.size == PACKET - PAY == 16


def sha(b):
    return hashlib.sha256(b).hexdigest()


def read_site(folder, entry, site):
    name = ('workplace_InVS_tij.dat.zip', 'SFHH_tij.dat.gz')[site]
    rel = 'datasets/r008_raw/sociopatterns/' + name
    assert entry['rel_archive'] == rel
    assert entry['role'] == ('dev_train', 'dev_eval_cross_site')[site]
    blob = (folder / rel).read_bytes()
    assert sha(blob) == entry['archive_sha256']
    if site:
        data = gzip.decompress(blob)
    else:
        assert entry['archive_member'] == 'tij_InVS.dat'
        with zipfile.ZipFile(io.BytesIO(blob)) as f:
            data = f.read(entry['archive_member'])
    raw = [tuple(map(int, line.split())) for line in data.splitlines() if line.strip()]
    assert len(raw) == entry['n_events'] == (9827, 70261)[site]
    ids = sorted({i for _, u, v in raw for i in (u, v)})
    assert len(ids) == (92, 403)[site]
    table = {u: i for i, u in enumerate(ids)}
    assert len({t % 20 for t, _, _ in raw}) == 1 and all(u != v for _, u, v in raw)
    return sorted((t, table[min(u, v)], table[max(u, v)]) for t, u, v in raw), len(ids)


def windowize(data, sec):
    bins = defaultdict(list)
    for t, u, v in data:
        bins[t // sec].append((t % sec // 20, u, v))
    first = min(bins)
    valid = []
    for j, ev in bins.items():
        if len(ev) >= 5:
            nodes = sorted({i for _, u, v in ev for i in (u, v)})
            lookup = {u: i for i, u in enumerate(nodes)}
            valid.append((j - first, (j * sec // 86400) - first * sec // 86400, nodes,
                          [(t, lookup[u], lookup[v]) for t, u, v in ev]))
    total = max(bins) - first + 1
    return valid, dict(total_windows=total, active_windows=len(valid), empty_windows=total-len(bins),
                       excluded_events=sum(len(b) for b in bins.values() if len(b) < 5))


def variants(events, ticks, rng):
    yield events
    yield sorted((ticks-1-t, u, v) for t, u, v in events)
    times = sorted({t for t, _, _ in events})
    swapped = dict(zip(times, times))
    for x, y in zip(times[::2], times[1::2]):
        if rng.random() < .5:
            swapped[x], swapped[y] = y, x
    yield sorted((swapped[t], u, v) for t, u, v in events)
    ts = [t for t, _, _ in events]
    rng.shuffle(ts)
    yield sorted((t, u, v) for t, (_, u, v) in zip(ts, events))


def reach(events, a):
    # Suffix DP. Both endpoints read only the previous suffix at a tied timestamp.
    rows = [1 << i for i in range(a)]
    for _, block in it.groupby(reversed(events), key=lambda e: e[0]):
        old = rows.copy()
        for _, i, j in block:
            rows[i] |= old[j]
            rows[j] |= old[i]
    return [r ^ (1 << i) for i, r in enumerate(rows)]


def bits(x):
    while x:
        b = x & -x
        yield b.bit_length()-1
        x ^= b


def transpose(rows):
    out = [0]*len(rows)
    for i, row in enumerate(rows):
        for j in bits(row):
            out[j] |= 1 << i
    return out


def components(events, a):
    parent = list(range(a))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for _, i, j in events:
        x, y = find(i), find(j)
        parent[max(x, y)] = min(x, y)
    labels = {}
    return [labels.setdefault(find(i), len(labels)) for i in range(a)]


def groups(labels):
    g = [[] for _ in range(max(labels)+1)]
    for i, j in enumerate(labels):
        g[j].append(i)
    return g


def count_c(g):
    return sum(len(c)*(len(c)-1) for c in g)


def join(rows):
    return sum(x << (i*len(rows)) for i, x in enumerate(rows))


def action(q):
    return 0 if q < .5 else 1 if q > .9 else -1


def fano():
    def entropy(seq):
        c = Counter(seq)
        n = sum(c.values())
        return sum(v/n * math.log2(n/v) for v in c.values())

    def inverse(y):
        if y <= 0 or y == 1:
            return y/2
        lo, hi = 0., .5
        for _ in range(60):
            t = (lo+hi)/2
            if -t*math.log2(t)-(1-t)*math.log2(1-t) < y:
                lo = t
            else:
                hi = t
        return lo

    out = []
    for m, d, fixed in [(1, 2, False), (2, 2, False), (1, 1, True)]:
        atoms = []
        for order, delay in it.product(range(1 if fixed else 2**m), range(2**(m*d))):
            x = []
            for j in range(m):
                t = (delay >> (j*d)) % (2**d)
                e, f = (3*j, 3*j+1), (3*j+1, 3*j+2)
                if order >> j & 1:
                    e, f = f, e
                x += [(t, *e), (t+1, *f)]
            r = reach(sorted(x), 3*m)
            y = tuple((r[3*j] >> (3*j+2)) & 1 for j in range(m))
            atoms.append((tuple(sorted(x)), tuple(r), y, delay))
        hx, hr, hy = [entropy(z) for z in list(zip(*atoms))[:3]]
        assert hx-hr == m*d and hr == hy == (0 if fixed else m)
        for sent in range(m+1):
            for waste in range(2):
                msg = [(y[:sent], delay % (2**waste)) for _, _, y, delay in atoms]
                lam = entropy(zip(msg, (r for _, r, _, _ in atoms)))-hr
                b = sent+waste
                err = 0
                for j in range(m):
                    hist = defaultdict(Counter)
                    for z, (_, _, y, _) in zip(msg, atoms):
                        hist[z][y[j]] += 1
                    err += sum(min(c[0], c[1]) for c in hist.values())
                dist = err/(len(msg)*m)
                bound = inverse(max(0., (hr-b+lam)/m))
                assert dist+1e-12 >= bound and lam == waste
                old = inverse(max(0., (m-b+lam)/m))
                if fixed and not b:
                    assert dist == bound == 0 < old
                out.append(dict(m=m, d=d, atoms=len(atoms), H_X=hx, H_R=hr, H_X_given_R=hx-hr,
                                b=b, lambda_bits=lam, D=dist, corrected_bound=bound,
                                old_uniform_bound=old, old_violated=dist < old))
    return out


# Systematic generalized Reed-Solomon on evaluation points 0,...,n-1.
def field():
    exp = [1]
    for _ in range(254):
        x = exp[-1] << 1
        exp.append(x ^ 0x11d if x >= 256 else x)
    assert len(set(exp)) == 255
    log = {x: i for i, x in enumerate(exp)}
    return [bytes(exp[(log[i]+log[j]) % 255] if i*j else 0 for j in range(256))
            for i in range(256)], [0]+[exp[-log[i]] for i in range(1, 256)]


MUL, INV = field()


@lru_cache(maxsize=32768)
def coefficients(indices, x):
    row = []
    for i in indices:
        y = 1
        for j in indices:
            if i != j:
                y = MUL[y][MUL[x ^ j][INV[i ^ j]]]
        row.append(y)
    return row


def interpolate(parts, indices, x):
    if len(parts) == 1:
        return parts[0]
    val = 0
    for b, coef in zip(parts, coefficients(indices, x)):
        val ^= int.from_bytes(b.translate(MUL[coef]), 'little')
    return val.to_bytes(PAY, 'little')


def packets(method, layer, data, n):
    k = blocks(len(data))
    assert 1 <= k <= n <= 16
    src = [data[i:i+PAY].ljust(PAY, b'\0') for i in range(0, len(data), PAY)]
    meta = k | (n << 8) | (len(data) << 16)
    out = []
    for i in range(n):
        b = src[i] if i < k else interpolate(src, tuple(range(k)), i)
        h = HEADER.pack(b'R08F', method, layer, i, meta, 0)[:12]
        out.append(h+struct.pack('<I', zlib.crc32(h+b))+b)
    return out


def unpack(pkt):
    magic, mode, layer, i, meta, crc = HEADER.unpack_from(pkt)
    assert len(pkt) == PACKET and magic == b'R08F'
    assert zlib.crc32(pkt[:12]+pkt[16:]) == crc
    k, n, size = meta & 255, meta >> 8 & 255, meta >> 16
    assert i < n <= 16 and blocks(size) == k <= n
    return mode, layer, i, k, n, size, pkt[16:]


def blocks(n):
    return (n+PAY-1)//PAY


def recover(pieces, k, size):
    if len(pieces) >= k and any(i not in pieces for i in range(k)):
        ids = tuple(sorted(pieces)[:k])
        src = [pieces[i] for i in ids]
        for i in range(k):
            if i not in pieces:
                pieces[i] = interpolate(src, ids, i)
    return {i: b[:size-i*PAY] for i, b in pieces.items() if i < k}


# Bit fields are big-endian with leading zero padding. No compressor can hide the roster.
Z = ct.CDLL('libzstd.so.1')
Z.ZSTD_getFrameContentSize.restype = ct.c_ulonglong
Z.ZSTD_getFrameContentSize.argtypes = [ct.c_char_p, ct.c_size_t]
for func in (Z.ZSTD_compress, Z.ZSTD_decompress):
    func.restype = ct.c_size_t
    func.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_char_p, ct.c_size_t]
Z.ZSTD_compress.argtypes += [ct.c_int]


def zstd(b, decode=False):
    n = Z.ZSTD_getFrameContentSize(b, len(b)) if decode else len(b)*2+256
    assert n < 10000000
    buf = ct.create_string_buffer(n)
    size = (Z.ZSTD_decompress(buf, n, b, len(b)) if decode
            else Z.ZSTD_compress(buf, n, b, len(b), 3))
    assert size <= n
    return buf.raw[:size]


def var(x):
    assert x >= 0
    return bytes([(x & 127) | 128])+var(x >> 7) if x >= 128 else bytes([x])


def readvar(b, pos=0):
    x, shift = 0, 0
    while True:
        v = b[pos]
        pos += 1
        x |= (v & 127) << shift
        if v < 128:
            return x, pos
        shift += 7


def rle(b):
    return b''.join(bytes([v])+var(len(list(g))) for v, g in it.groupby(b))


def unrle(b):
    out = bytearray()
    i = 0
    while i < len(b):
        v = b[i]
        n, i = readvar(b, i+1)
        out.extend(bytes([v])*n)
    return bytes(out)


def best(*choices):
    # Tag: two codec bits, five representation bits, one polarity bit.
    variants = []
    for j, b in enumerate(choices):
        for c, payload in enumerate((b, rle(b), zlib.compress(b), zstd(b))):
            variants.append(bytes([4*j+c])+payload)
    return min(variants, key=len)


def expand(b):
    tag = b[0] & 127
    return tag >> 2, (lambda x: x, unrle, zlib.decompress, lambda x: zstd(x, True))[tag % 4](b[1:])


def nbytes(n):
    return (n+7)//8


def packed(values, w):
    if not w:
        return b''
    # Group to keep integer operations linear for large sparse lists.
    vals = list(values)
    if len(vals) > 128:
        rem = len(vals) % 128
        return packed(vals[:rem], w)+b''.join(packed(vals[i:i+128], w) for i in range(rem, len(vals), 128))
    x = 0
    for v in vals:
        x = (x << w) | v
    return x.to_bytes(nbytes(w*len(vals)), 'big')


def values(b, n, w):
    if not w:
        return [0]*n
    if n > 128:
        r = n % 128
        p = nbytes(w*r)
        return values(b[:p], r, w)+list(it.chain.from_iterable(
            values(b[i:i+16*w], 128, w) for i in range(p, nbytes(n*w), 16*w)))
    x = int.from_bytes(b[:nbytes(n*w)], 'big')
    mask = (1 << w)-1
    return [(x >> (i*w)) & mask for i in reversed(range(n))]


def with_map(bitmap, data):
    return data[:1]+bitmap+data[1:]


def read_map(b, m):
    i = 1+nbytes(m)
    nodes = list(bits(int.from_bytes(b[1:i], 'little')))
    return nodes, b[:1]+b[i:]


def fit_prefix(make, n, cap):
    # Largest tested feasible prefix. Compression sizes need not be monotone.
    lo, hi, chosen = 0, n+1, None
    while lo+1 < hi:
        j = (lo+hi)//2
        b = make(j)
        if len(b) <= cap:
            lo, chosen = j, b
        else:
            hi = j
    return lo, chosen


def event_frame(ev, a, total):
    w = (a*a-1).bit_length()
    t0 = p0 = 0
    words, delta = [], bytearray()
    for t, i, j in ev:
        pair = i*a+j
        words.append(((t-t0) << w) | pair)
        delta.extend(var(t-t0)+var((pair-p0) % (a*a)))
        t0, p0 = t, pair
    hdr = var(total)+var(len(ev))
    return best(hdr+packed(words, w+10), hdr+delta)


def event_read(b, a):
    tag, raw = expand(b)
    total, p = readvar(raw)
    n, p = readvar(raw, p)
    t = pair = 0
    out = []
    w = (a*a-1).bit_length()
    if tag:
        for _ in range(n):
            dt, p = readvar(raw, p)
            dp, p = readvar(raw, p)
            t += dt
            pair = (pair+dp) % (a*a)
            out.append((t, *divmod(pair, a)))
    else:
        for word in values(raw[p:], n, w+10):
            t += word >> w
            out.append((t, *divmod(word % (1 << w), a)))
    return total, out


def row_frame(rows, ids):
    a, n = len(rows), len(ids)
    width = (a-1).bit_length()
    head = var(n)+packed(ids, width)
    straight = [(rows[i] % (1 << i)) | ((rows[i] >> (i+1)) << i) for i in ids]
    # Selected rows first also defines a paid, reversible column permutation.
    tail = sorted(set(range(a))-set(ids))
    delta = []
    prev = 0
    for j, i in enumerate(ids):
        v = sum(((rows[i] >> col) & 1) << k for k, col in enumerate(ids+tail))
        v = (v % (1 << j)) | ((v >> (j+1)) << j)
        delta.append(v ^ prev)
        prev = v
    choices = [head+packed(straight, a-1), head+packed(delta, a-1)]
    if ids == list(range(ids[0], ids[0]+n)):
        choices.append(var(ids[0])+var(n)+packed(straight, a-1))
        # Indicate a complete matrix by an empty header via its own tag.
        if n == a:
            choices.append(packed(straight, a-1))
    return best(*choices)


def row_read(b, a):
    tag, raw = expand(b)
    if tag >= 2:
        if tag == 3:
            first, n, p = 0, a, 0
        else:
            first, p = readvar(raw)
            n, p = readvar(raw, p)
        words = values(raw[p:], n, a-1)
        return {i: (word % (1 << i)) | ((word >> i) << (i+1))
                for i, word in enumerate(words, first)}
    n, p = readvar(raw)
    w = (a-1).bit_length()
    ids = values(raw[p:], n, w)
    cols = ids+sorted(set(range(a))-set(ids))
    prev = 0
    rows = {}
    for j, (i, word) in enumerate(zip(ids, values(raw[p+nbytes(n*w):], n, a-1))):
        if tag:
            word ^= prev
            prev = word
            v = (word % (1 << j)) | ((word >> j) << (j+1))
            rows[i] = sum(1 << cols[k] for k in bits(v))
        else:
            rows[i] = (word % (1 << i)) | ((word >> i) << (i+1))
    return rows


def fragments(mode, bitmap, ev, rows, direct=False):
    a = len(rows)
    if mode == 1:
        source = ev
        limit = 160
    else:
        if not direct:
            return min((fragments(mode, bitmap, ev, rows, kind) for kind in (1, 2)),
                       key=lambda x: (not x[1], len(x[0]), sum(p[len(bitmap)+1] for p in x[0])))
        inc = transpose(rows)
        source = sorted(range(a), key=lambda i: (rows[i].bit_count(), inc[i].bit_count(), rows[i]))
        if direct == 1:
            source = list(range(a))
        limit = 160
    offset = 0
    out = []
    while offset < len(source) and len(out) < 16:
        def make(j):
            part = source[offset:offset+j]
            blob = event_frame(part, a, len(ev)) if mode == 1 else row_frame(rows, part)
            return with_map(bitmap, blob[:1]+bytes([len(blob)-1])+blob[1:]) if len(blob) <= 256 else blob
        n, b = fit_prefix(make, min(limit, len(source)-offset), PAY)
        assert n
        out.append(b.ljust(PAY, b'\0'))
        offset += n
    return out, offset == len(source)


def skeleton(labels, fc=None):
    g = groups(labels)
    w = (len(g)-1).bit_length()
    body = var(len(g))+packed(labels, w)
    if fc is not None:
        body += b''.join(var(n) for n in fc)
    return body


def skel_read(b, a, summary=False):
    n, p = readvar(b)
    w = (n-1).bit_length()
    labels = values(b[p:], a, w)
    p += nbytes(a*w)
    fc = []
    if summary:
        for _ in range(n):
            f, p = readvar(b, p)
            fc.append(f)
    return groups(labels), fc, b[p:]


def indices(g, a):
    result = []
    for c in g:
        x = np.array(c, dtype=np.int32)
        result.append((x[:, None]*a+x)[~np.eye(len(c), dtype=bool)])
    return np.concatenate(result)


def vect(mask, a):
    return np.unpackbits(np.frombuffer(mask.to_bytes(nbytes(a*a), 'little'), np.uint8),
                         bitorder='little')[:a*a]


def mask_for(ix, a):
    v = np.zeros(a*a, np.uint8)
    v[ix] = 1
    return int.from_bytes(np.packbits(v, bitorder='little').tobytes(), 'little')


def pair_list(v, hdr, polarity):
    # Sorted rank and gap lists. Polarity 1 means exceptions to all-positive.
    ids = np.flatnonzero(v != polarity).tolist()
    h = hdr+var(len(v))+var(len(ids))
    gaps = [i-j-1 for i, j in zip(ids, [-1]+ids)]
    choices = [h+packed(ids, (len(v)-1).bit_length()), h+b''.join(map(var, gaps))]
    if len(ids) <= 60:
        rank = sum(math.comb(vv, j+1) for j, vv in enumerate(ids))
        choices.append(h+rank.to_bytes(nbytes(rank.bit_length()), 'big'))
    b = best(*choices)
    return bytes([b[0] | (polarity << 7)])+b[1:]


def pair_read(b, a, static):
    tag, raw = expand(b)
    if static:
        g, _, raw = skel_read(raw, a)
    else:
        g = [list(range(a))]
    n, pos = readvar(raw)
    k, pos = readvar(raw, pos)
    if tag == 0:
        ids = values(raw[pos:], k, (n-1).bit_length())
    elif tag == 1:
        ids, i = [], -1
        for _ in range(k):
            delta, pos = readvar(raw, pos)
            i += delta+1
            ids.append(i)
    else:
        rank = int.from_bytes(raw[pos:], 'big')
        ids = []
        upper = n
        for j in reversed(range(1, k+1)):
            lo, hi = j-1, upper
            while lo+1 < hi:
                mid = (lo+hi)//2
                if math.comb(mid, j) <= rank:
                    lo = mid
                else:
                    hi = mid
            rank -= math.comb(lo, j)
            upper = lo
            ids.append(lo)
        assert rank == 0
    v = np.full(n, b[0] >> 7, np.uint8)
    v[ids] ^= 1
    return g, v


def pair_plans(v, hdr, bitmap, static):
    polarity = int(2*int(v.sum()) >= len(v))
    def make(n):
        data = pair_list(v[:n], hdr, polarity)
        if not static:
            data = min(data, pair_list(v[:n], hdr, 1-polarity), key=len)
        return with_map(bitmap, data)
    full = make(len(v))
    for budget in BUDGETS:
        cap = budget//PACKET*PAY
        if len(full) <= cap:
            yield full, True
        else:
            n, data = fit_prefix(make, min(len(v)-1, cap*40), cap)
            yield data, False


def mixed_groups(g, fc):
    return [c for c, f in zip(g, fc) if 0 < f < len(c)*(len(c)-1)]


def shards(g, fc, truth, a):
    # Contiguous ranges in the ordered pairs of mixed components.
    # Each carries a rank offset and is independently useful with the base.
    mixed = mixed_groups(g, fc)
    if not mixed:
        return []
    v = truth[indices(mixed, a)]
    cost = []
    for c, f in zip(g, fc):
        size = len(c)*(len(c)-1)
        if 0 < f < size:
            act = action((size-f)/size)
            cost.append(np.full(size, act, np.int8))
    acts = np.concatenate(cost)
    gain = np.where(acts == -1, 1, np.where(acts == 0, 2*v, 10*(1-v)))
    out = []
    for i in range(0, len(v), 768):
        x = v[i:i+768]
        h = var(i)+var(len(x))
        ids = np.flatnonzero(x != int(2*int(x.sum()) >= len(x))).tolist()
        polarity = int(2*int(x.sum()) >= len(x))
        data = best(h+np.packbits(x).tobytes(),
                    h+var(len(ids))+packed(ids, (len(x)-1).bit_length()))
        data = bytes([data[0] | (polarity << 7)])+data[1:]
        assert len(data) < PAY
        out.append((int(gain[i:i+len(x)].sum()), bytes([len(data)])+data))
    out.sort(key=lambda t: -t[0])
    parts = []
    for _, b in out:
        if not parts or len(parts[-1])+len(b) > PAY:
            parts.append(b)
        else:
            parts[-1] += b
    return [b.ljust(PAY, b'\0') for b in parts]


def shard_read(data):
    while data and data[0]:
        n = data[0]
        b, data = data[1:1+n], data[1+n:]
        tag, raw = expand(b)
        i, p = readvar(raw)
        size, p = readvar(raw, p)
        if tag == 0:
            x = np.unpackbits(np.frombuffer(raw[p:], np.uint8))[:size]
        else:
            k, p = readvar(raw, p)
            x = np.full(size, b[0] >> 7, np.uint8)
            x[values(raw[p:], k, (size-1).bit_length())] ^= 1
        yield i, x


def build(ev, rows, labels, bitmap):
    a = len(rows)
    g = groups(labels)
    tv = vect(join(rows), a)
    fc = [len(c)*(len(c)-1)-sum(rows[i].bit_count() for i in c) for c in g]
    sk = skeleton(labels)
    plain = with_map(bitmap, best(sk))
    summary = with_map(bitmap, best(skeleton(labels, fc)))
    extra = shards(g, fc, tv, a)
    frames = {j: fragments(j, bitmap, ev, rows) for j in (1, 2)}
    pairs = {j: list(pair_plans(tv[indices(gs, a)], h, bitmap, j == 5))
             for j, gs, h in [(3, [list(range(a))], b''), (5, g, sk)]}
    return frames, pairs, plain, summary, extra


def transmit(code, mode, bi, margin):
    frames, pairs, plain, base, extra = code
    n = BUDGETS[bi]//PACKET
    if mode == 0:
        return [], False
    if mode in frames:
        chunks, complete = frames[mode]
        data = b''.join(chunks[:n])
        complete = complete and len(chunks) <= n
    elif mode in pairs:
        data, complete = pairs[mode][bi]
    elif mode == 4:
        data, complete = plain, True
    else:
        k = blocks(len(base)+2)
        if k > n:
            return [], False
        base = struct.pack('<H', len(base))+base
        if mode == 6:
            data = base.ljust(k*PAY, b'\0')+b''.join(extra[:n-k])
            return packets(6, 0, data, n), len(extra) <= n-k
        # Reserve extra parity for layer 1 when there is space for layer 2.
        nb = min(n, k+margin) if extra and k+margin < n else n
        take = min(len(extra), n-nb)
        wire = packets(7, 1, base, nb)
        if take:
            wire += packets(7, 2, b''.join(extra[:take]), n-nb)
        return wire, take == len(extra)
    if not data or blocks(len(data)) > n:
        return [], False
    return packets(mode, 0, data, n), complete


def received(wire, mask):
    """Parse verified datagrams, interpolate lost symbols, keep surviving systematic data."""
    layers = defaultdict(dict)
    params = {}
    mode = None
    for idx in bits(mask):
        method, layer, i, k, n, size, b = wire[idx]
        assert mode in (None, method)
        mode = method
        assert params.setdefault(layer, (k, n, size)) == (k, n, size)
        layers[layer][i] = b
    out = {}
    for layer, pieces in layers.items():
        k, _, size = params[layer]
        data = recover(pieces, k, size)
        if data:
            out[layer] = k, data
    return mode, out


def base_bytes(parts, k):
    return b''.join(parts[i] for i in range(k))


def decision(act, ix):
    return (ix if act == 1 else 0, ix if act == -1 else 0)


def receiver(mode, layers, m, prior):
    # None -> no usable roster. The precommitted global constant is used then.
    layer = 1 if mode == 7 else 0
    if layer not in layers:
        return None
    k, parts = layers[layer]
    if mode in (1, 2):
        ev, partial = [], {}
        nodes = None
        for _, frame in sorted(parts.items()):
            roster, b = read_map(frame, m)
            assert nodes is None or roster == nodes
            nodes = roster
            a = len(nodes)
            raw = b[:1]+b[2:2+b[1]]
            if mode == 1:
                total, events = event_read(raw, a)
                ev.extend(events)
            else:
                partial.update(row_read(raw, a))
        allq = join([((1 << a)-1) ^ (1 << i) for i in range(a)])
        if mode == 1:
            yes = join(reach(sorted(ev), a))
            missing = max(1-len(parts)/k, 1-len(ev)/total)
            # P(no witness | positive) approximated by the larger loss fraction.
            prob = prior['active']
            q = prob*missing/(1-prob+prob*missing) if missing else 0
            return nodes, yes, (allq ^ yes) if q >= .5 else 0
        known = join([(((1 << a)-1) ^ (1 << i)) if i in partial else 0 for i in range(a)])
        yes = join([partial.get(i, 0) for i in range(a)])
        return nodes, yes, (allq ^ known) if prior['active'] >= .5 else 0

    if mode in (3, 4, 5):
        if len(parts) < k:
            return None
        nodes, b = read_map(base_bytes(parts, k), m)
        a = len(nodes)
        if mode == 4:
            g, _, _ = skel_read(expand(b)[1], a)
            return nodes, *decision(action(prior['component']), mask_for(indices(g, a), a))
        g, v = pair_read(b, a, mode == 5)
        ix = indices(g, a)
        q = prior['component' if mode == 5 else 'active']
        yes, abstain = decision(action(q), mask_for(ix[len(v):], a))
        yes |= mask_for(ix[:len(v)][v == 1], a)
        return nodes, yes, abstain

    if 0 not in parts:
        return None
    length = struct.unpack_from('<H', parts[0])[0]
    kb = blocks(2+length)
    if any(i not in parts for i in range(kb)):
        return None
    nodes, b = read_map(base_bytes(parts, kb)[2:2+length], m)
    a = len(nodes)
    g, fc, rest = skel_read(expand(b)[1], a, True)
    assert not rest
    confirmed = [c for c, f in zip(g, fc) if f == 0]
    mixed = mixed_groups(g, fc)
    yes = mask_for(indices(confirmed, a), a) if confirmed else 0
    if not mixed:
        return nodes, yes, 0
    ix = indices(mixed, a)
    acts = np.concatenate([np.full(size, action((size-f)/size), np.int8)
                           for c, f in zip(g, fc) if 0 < f < (size := len(c)*(len(c)-1))])
    refine = layers.get(2, (0, {}))[1] if mode == 7 else {
        i: v for i, v in parts.items() if i >= kb}
    for chunk in refine.values():
        for i, vals in shard_read(chunk):
            acts[i:i+len(vals)] = vals
    return nodes, yes | mask_for(ix[acts == 1], a), mask_for(ix[acts < 0], a)


def losses(pred, nodes, truth, prior):
    if pred is None:
        # Workplace global prior is below .5 at each duration (verified on fitting).
        assert action(prior['global']) == 0
        return 0, truth.bit_count(), 0, 0
    roster, yes, abst = pred
    assert nodes == roster and not yes & abst
    return (yes & ~truth).bit_count(), (truth & ~(yes | abst)).bit_count(), abst.bit_count(), 1


def simulate(wire, mode, masks, nodes, truth, m, prior, complete, cache):
    parsed = [unpack(p) for p in wire]
    assert all(p[0] == mode for p in parsed)
    # Cache only by the receiver-visible decoded payload and metadata.
    scores = []
    local = {}
    for p, traces in enumerate(masks):
        accum = np.zeros(4, np.int64)
        for mask, mult in traces.items():
            if not wire:
                mask = 0
            if mask not in local:
                mid, layers = received(parsed, mask)
                key = (mid, tuple((j, k, tuple(sorted(v.items()))) for j, (k, v) in layers.items()))
                if key not in cache:
                    pred = receiver(mid, layers, m, prior)
                    cache[key] = losses(pred, nodes, truth, prior)
                result = cache[key]
                if mode == 1:
                    assert result[0] == 0
                if p == 0 and complete and mode not in (0, 4):
                    assert result == (0, 0, 0, 1), (mode, result)
                local[mask] = result
            accum += np.asarray(local[mask])*mult
        scores.append(accum)
    return np.array(scores)


def channel(site, sec, wid):
    rng = np.random.default_rng([SEED, site, sec, wid, 1])
    u = rng.random((TRACES, 16))
    return [[Counter(((u[:, :n] >= p) @ (1 << np.arange(n))).tolist())
             for p in ERASURES] for n in [b//PACKET for b in BUDGETS]]


def fit(windows, m):
    pos = active = conn = 0
    for _, _, nodes, ev in windows:
        a = len(nodes)
        pos += sum(x.bit_count() for x in reach(ev, a))
        active += a*(a-1)
        conn += count_c(groups(components(ev, a)))
    q = {'global': pos/(len(windows)*m*(m-1)), 'active': pos/active, 'component': pos/conn}
    assert action(q['global']) == 0
    return q


def task(args):
    site, sec, wid, day, nodes, ev, m, prior, margin = args
    a = len(nodes)
    labels = components(ev, a)
    g = groups(labels)
    c = count_c(g)
    static = mask_for(indices(g, a), a)
    bitmap = sum(1 << i for i in nodes).to_bytes(nbytes(m), 'little')
    masks = channel(site, sec, wid)
    grid = np.zeros((4, 5, 8, 3, 4), np.int64)
    # wire, headers, parity (payload only), source including internal padding, RS padding, fit
    ledger = np.zeros((4, 5, 8, 6), np.int64)
    census = []
    edges = Counter((u, v) for _, u, v in ev)
    rng = random.Random(f'{SEED}/{site}/{sec}/{wid}')
    for order, seq in enumerate(variants(ev, sec//20, rng)):
        assert edges == Counter((u, v) for _, u, v in seq)
        assert labels == components(seq, a)
        rows = reach(seq, a)
        truth = join(rows)
        assert not truth & ~static
        if order == 0:
            orig, baseline = rows, truth
        if order == 1:
            assert rows == transpose(orig) and truth.bit_count() == baseline.bit_count()
        census.append([c, truth.bit_count(), c-truth.bit_count(), (truth ^ baseline).bit_count()])
        code = build(seq, rows, labels, bitmap)
        cache = {}
        for bi, budget in enumerate(BUDGETS):
            for mode in range(8):
                wire, complete = transmit(code, mode, bi, margin)
                gross = sum(map(len, wire))
                assert gross <= budget
                params = [unpack(b) for b in wire]
                src = sum(p[5] for p in params if not p[2])
                parity = sum(PAY for p in params if p[2] >= p[3])
                headers = 16*len(wire)
                padding = gross-headers-src-parity
                assert padding >= 0
                ledger[order, bi, mode] = gross, headers, parity, src, padding, complete
                grid[order, bi, mode] = simulate(wire, mode, masks[bi], nodes, truth,
                                                m, prior, complete, cache)
    return (wid, day, len(ev), a, np.array(census), grid, ledger)


def tune(args):
    site, sec, wid, _, nodes, ev, m, prior, _ = args
    assert site == 0 and sec == 3600
    a = len(nodes)
    rows = reach(ev, a)
    bitmap = sum(1 << i for i in nodes).to_bytes(nbytes(m), 'little')
    code = build(ev, rows, components(ev, a), bitmap)
    masks = channel(0, sec, wid)[2]
    result = []
    for margin in (1, 2):
        wire, complete = transmit(code, 7, 2, margin)
        fp, fn, ab, _ = simulate(wire, 7, masks, nodes, join(rows), m, prior, complete, {})[1]
        result.append(10*fp+2*fn+ab)
    return result


def self_test():
    assert reach([(0, 0, 1), (0, 1, 2)], 3) == [2, 5, 2]
    assert reach([(0, 0, 1), (1, 1, 2)], 3) == [6, 5, 2]
    assert [action(x) for x in (.499, .5, .9, .901)] == [0, -1, -1, 1]
    rng = random.Random(SEED)
    for k in range(1, 7):
        raw = rng.randbytes(k*PAY-17)
        wire = packets(3, 0, raw, 8)
        parsed = [unpack(p) for p in wire]
        for subset in it.combinations(range(8), k):
            _, layers = received(parsed, sum(1 << i for i in subset))
            assert base_bytes(layers[0][1], k) == raw
    for j in (5, 18):
        damaged = bytearray(wire[0])
        damaged[j] ^= 1
        try:
            unpack(damaged)
        except AssertionError:
            pass
        else:
            raise AssertionError('CRC failed to detect corruption')
    for n in (2, 7, 61, 135, 403):
        for w in (1, 5, 9, 16):
            x = [rng.randrange(1 << w) for _ in range(n)]
            assert values(packed(x, w), n, w) == x
        for density in (.01, .7, 1):
            v = (np.random.default_rng(n).random(n*(n-1)) < density).astype(np.uint8)
            for pol in (0, 1):
                b = pair_list(v, b'', pol)
                assert np.array_equal(pair_read(b, n, False)[1], v)
    # Independent forward simulation with sets, including simultaneous contacts.
    for a in range(2, 18):
        ev = sorted((rng.randrange(8), *rng.sample(range(a), 2)) for _ in range(3*a))
        rows = reach(ev, a)
        for start in range(a):
            seen = {start}
            for t in range(8):
                nxt = set(seen)
                for time, i, j in ev:
                    if time == t and (i in seen or j in seen):
                        nxt.update((i, j))
                seen = nxt
            assert set(bits(rows[start])) == seen-{start}
        ids = rng.sample(range(a), a)
        assert row_read(row_frame(rows, ids), a) == dict(enumerate(rows))
        assert event_read(event_frame(ev, a, len(ev)), a) == (len(ev), ev)
    # Stress mixed-component refinement with multiple independent layers.
    a = 91
    ev = sorted((rng.randrange(100), i, i+1) for i in range(a-1))
    rows = reach(ev, a)
    nodes = list(range(a))
    truth = join(rows)
    bitmap = ((1 << a)-1).to_bytes(12, 'little')
    code = build(ev, rows, [0]*a, bitmap)
    wire, fits = transmit(code, 7, 4, 1)
    assert fits
    parsed = list(map(unpack, wire))
    prev = a*a*10
    for i in range(len(parsed)+1):
        pred = receiver(*received(parsed, (1 << i)-1), 92, {'global': 0.})
        fp, fn, ab, ok = losses(pred, nodes, truth, {'global': 0.})
        if ok:
            new = 10*fp+2*fn+ab
            assert new <= prev
            prev = new
    assert prev == 0
    return fano()


def inference(cost, den, unit):
    # Pooled denominators are resampled with each paired numerator.
    ids, inverse = np.unique(unit, return_inverse=True)
    n = len(ids)
    assert n >= 2
    grouped = np.zeros((n, 9))
    np.add.at(grouped, inverse, np.column_stack((cost, den)))
    rng = np.random.default_rng(SEED)
    draws = rng.integers(n, size=(20000, n))
    weights = np.zeros((20000, n))
    np.add.at(weights, (np.arange(20000)[:, None], draws), 1)
    total = grouped.sum(axis=0)
    paired = np.vstack((total, weights @ grouped, total-grouped))
    scores = paired[:, :8]/paired[:, 8:]
    diffs = scores[:, :7] - scores[:, 7:]
    out = {}
    for name, col in zip((*SHORT[:7], 'best_B0_B5', 'best_B0_B6'),
                         [*diffs.T, diffs[:, :6].min(axis=1), diffs.min(axis=1)]):
        def stats(v):
            ordered = np.sort(v[1:20001])
            loo = v[20001:]
            return dict(delta=float(v[0]), LCB95=float(ordered[999]), LCB99_375=float(ordered[124]),
                        LOO_min=float(loo.min()), LOO_max=float(loo.max()))
        out[name] = dict(baseline_minus_UEP=stats(col), UEP_minus_baseline=stats(-col))
    return dict(clusters=n, contrasts=out)


def report_site(results, site, sec, m, counts, census, sweep, window, summary):
    name = SITES[site]
    q = m*(m-1)
    n = len(results)
    a = np.array([r[3] for r in results])
    den = a*(a-1)
    days = np.array([r[1] for r in results])
    cen = np.stack([r[4] for r in results])
    stats = np.stack([r[5] for r in results])
    pay = np.stack([r[6] for r in results])
    meta = dict(site=name, seconds=sec, **counts, active_days=len(set(days)),
                global_pairs=n*q, active_pairs=int(den.sum()))
    summary['windows'].append(meta)
    for oi, order in enumerate(ORDERS):
        c, r, f, changed = map(int, cen[:, oi].sum(axis=0))
        row = dict(kind='observed', **meta, order=order, C=c, R=r, F=f,
                   F_given_C=f/c, changed_vs_orig=changed)
        for field, val in zip(('C', 'R', 'F'), (c, r, f)):
            row[field+'_global'] = val/(q*n)
            row[field+'_active'] = val/int(den.sum())
        census.append(row)
    # Each row includes raw sums over 32 traces, including every zero-error window.
    for wi, (wid, day, num, size, _, _, _) in enumerate(results):
        for oi in range(4 if sec == 3600 else 1):
            c, r, f, changes = cen[wi, oi]
            for j, method in enumerate(SHORT):
                fp, fn, ab, ok = stats[wi, oi, 2, j, 1]
                loss = 10*fp+2*fn+ab
                gross, head, parity, src, pad, fits = pay[wi, oi, 2, j]
                window.append([name, sec, wid, day, oi, num, size, q, den[wi], c, r, f, changes,
                               method, gross, parity, src, pad, fits, ok, fp, fn, ab,
                               loss/(TRACES*q), loss/(TRACES*den[wi])])
    means = stats.mean(axis=0)/TRACES
    cost = (stats[..., 0]*10+stats[..., 1]*2+stats[..., 2])/TRACES
    scores = cost.mean(axis=0)/q
    led = pay.mean(axis=0)
    for oi, order in enumerate(ORDERS):
        for bi, budget in enumerate(BUDGETS):
            for pi, p in enumerate(ERASURES):
                risks = scores[oi, bi, :, pi]
                for j, method in enumerate(SHORT):
                    fp, fn, ab, ok = means[oi, bi, j, pi]
                    sweep.append([name, sec, order, budget, p, method, n, *led[oi, bi, j], ok,
                                  fp/q, fn/q, ab/q, risks[j],
                                  risks[j]*q*n/den.sum(), (cost[:, oi, bi, j, pi]/den).mean(),
                                  risks[j]-scores[0, bi, j, pi], risks[j]-risks[-1],
                                  risks[:7].min()-risks[-1], cen[:, oi, 2].mean()/q])
    if sec == 3600:
        primary = cost[:, 0, 2, :, 1]
        by = dict(window=np.arange(n))
        if not site:
            by['day'] = days
        main = dict(physical_days=len(set(days)), active_windows=n,
                    strongest_B0_B5=SHORT[primary.mean(axis=0)[:6].argmin()],
                    strongest_B0_B6=SHORT[primary.mean(axis=0)[:7].argmin()])
        main['loss'] = {s: dict(global_L5=float(v.mean()/q), active_micro=float(v.sum()/den.sum()),
                                active_macro=float((v/den).mean()))
                        for s, v in zip(SHORT, primary.T)}
        main['inference'] = {level: dict(
            global_L5=inference(primary, np.full(n, q), u),
            active_micro=inference(primary, den, u),
            active_macro=inference(primary/den[:, None], np.ones(n), u))
            for level, u in by.items()}
        summary['primary_by_site'][name] = main


def save(name, data):
    assert len(data) < 1000000, (name, len(data))
    path = ROOT/'results'/name
    path.write_bytes(data)
    return sha(data)


def write_csv(name, header, rows):
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator='\n')
    writer.writerow(header)
    for row in rows:
        assert len(row) == len(header)
        writer.writerow([format(x, '.9g') if isinstance(x, (np.floating, float)) else x for x in row])
    return save(name, buf.getvalue().encode())


def execute(folder, jobs, dev_check):
    rows = self_test()
    manifest = (folder/'splits/R008/dev_only/exp4_dev_manifest.json').read_bytes()
    assert sha(manifest) == MANIFEST
    meta = json.loads(manifest)
    assert meta['split'] == 'dev_only' and meta['experiment'] == 'R008-EXP4'
    assert meta['mechanism_audit_only_no_cross_site_unlock'] and len(meta['deployments']) == 2
    summary = dict(experiment='R008-EXP4', mechanism_audit_only=True, gpu_hours=0.00,
                   cross_deployment_population_unlock_permitted=False, independent_deployments_total=3,
                   deployments_evaluated=2, sealed_deployment_accessed=False, manifest_sha256=MANIFEST,
                   sites={}, methods=dict(zip(SHORT, METHODS)), orders=dict(enumerate(ORDERS)),
                   fano_enumerated=len(rows), windows=[], primary_by_site={},
                   primary=dict(window_s=3600, wire_bytes=512, erasure=.20, order=ORDERS[0],
                                queries='all site ordered nonself pairs; active micro and macro also reported'),
                   bootstrap=dict(seed=SEED, repetitions=20000, paired=True, conditional_within_site=True,
                                  LCB99_375_rank=125, LCB95_rank=1000, reselect_best_each_draw=True),
                   checks=['archive SHA-256', 'CRC32 header+payload', 'RS any k of 8 for k=1..6',
                           'one hop per tick', 'same undirected edge multiset and nodes',
                           'R subset C', 'reverse exact transpose and equal F count',
                           'B1 no false positives', 'full lossless streams exact at p=0',
                           'decoded roster equality', 'wire cap and padding'])
    census = [dict(kind='synthetic', **row) for row in rows]
    sweep, window = [], []
    source_hash = sha(Path(__file__).read_bytes())
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for site, entry in enumerate(meta['deployments']):
            if site and dev_check:
                break
            if site:
                assert source_hash == sha(Path(__file__).read_bytes())
                assert frozen == sha(json.dumps(config, sort_keys=True).encode())
            data, m = read_site(folder, entry, site)
            summary['sites'][SITES[site]] = dict(nodes=m, events=len(data), role=entry['role'],
                                                 archive_sha256=entry['archive_sha256'],
                                                 bitmap_bytes=nbytes(m))
            splits = {sec: windowize(data, sec) for sec in TIMES}
            if not site:
                priors = {s: fit(w, m) for s, (w, _) in splits.items()}
                tuning = [(0, 3600, *x, m, priors[3600], None) for x in splits[3600][0]]
                costs = np.sum(list(pool.map(tune, tuning)), axis=0)
                margin = 1+int(costs.argmin())
                config = dict(source_sha256=source_hash, priors=priors, UEP_margin=margin,
                              train_margin_1_2_L5=(costs/(TRACES*len(tuning)*m*(m-1))).tolist(),
                              packet_bytes=PACKET, header_bytes=16, seed=SEED, traces=TRACES,
                              windows_s=TIMES, budgets_B=BUDGETS, erasure=ERASURES,
                              codec_versions=dict(zstd=Z.ZSTD_versionNumber(), zlib=zlib.ZLIB_RUNTIME_VERSION,
                                                  numpy=np.__version__))
                frozen = sha(json.dumps(config, sort_keys=True).encode())
                summary.update(frozen_configuration=config, lock_sha256=frozen)
                print('Workplace freeze', frozen, 'margin', margin, flush=True)
            for sec, (w, counts) in splits.items():
                tasks = [(site, sec, *x, m, priors[sec], margin) for x in w]
                results = list(pool.map(task, tasks))
                report_site(results, site, sec, m, counts, census, sweep, window, summary)
                print(SITES[site], sec, counts, flush=True)
    if dev_check:
        print('Workplace-only preflight passed',len(window),'window rows')
        return
    assert len(sweep) == 2*3*4*5*3*8
    assert source_hash == sha(Path(__file__).read_bytes())
    (ROOT/'results').mkdir(exist_ok=True)
    columns = list(dict.fromkeys(k for row in census for k in row))
    files = {}
    for name, fields, data in [
        ('fano_and_window_census.csv', columns, [[r.get(k, '') for k in columns] for r in census]),
        ('per_window_metrics.csv', ('site seconds window day order_id events active_nodes global_pairs '
                                    'active_pairs C R F changed_vs_orig method wire_B parity_B source_B '
                                    'RS_pad_B fits roster_ok_32 FP_32 FN_32 abstain_32 L5_global L5_active').split(), window),
        ('time_order_and_budget_sweep.csv',
         ('site seconds order budget_B p method windows wire_B header_B parity_B source_B RS_pad_B '
          'fits_fraction roster_ok P_FP P_FN P_abstain L5_global L5_active_micro L5_active_macro '
          'delta_vs_orig delta_vs_UEP best_B0_B6_minus_UEP F_global').split(), sweep)]:
        files[name] = dict(sha256=write_csv(name, fields, data), rows=len(data))
    summary['csv'] = files
    summary['evaluated_window_method_traces'] = int(sum(r['active_windows'] for r in summary['windows'])
                                                    *4*5*3*8*TRACES)
    save('dev_summary.json', (json.dumps(summary, indent=2, allow_nan=False)+'\n').encode())
    print('Done', summary['evaluated_window_method_traces'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local-dir', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=6)
    parser.add_argument('--dev-check', action='store_true', help='Workplace only, no result writes')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    execute(args.local_dir, args.jobs, args.dev_check)

