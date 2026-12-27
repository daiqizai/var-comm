"""Spatial codecs. Decoded endpoints are inclusive ranks of physical thresholds."""
import heapq
import math
import struct
import zlib
import numpy as np
from wire import compress, expand, probability
from topology import ranks


def unknown(n):
    return np.zeros((n, n), np.uint8), np.full((n, n), 7, np.uint8)


def repeat(x, n):
    s = n//len(x)
    return x.repeat(s, 0).repeat(s, 1)


def blocks(z, m):
    s = len(z)//m
    a = z.reshape(m, s, m, s)
    return a.min((1, 3)), a.max((1, 3))


def png(p):
    # One-bit grayscale PNG with vertically stacked planes, filter 0.
    def chunk(tag, body):
        return struct.pack('>I', len(body))+tag+body+struct.pack('>I', zlib.crc32(tag+body))
    rows = p.reshape(-1, p.shape[-1])
    header = struct.pack('>IIBBBBB', rows.shape[1]*8, len(rows), 1, 0, 0, 0, 0)
    data = zlib.compress(np.pad(rows, ((0, 0), (1, 0))).tobytes(), 9)
    return b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR', header)+chunk(b'IDAT', data)+chunk(b'IEND', b'')


def mask_forms(z, hs):
    p = np.packbits(z > np.asarray(hs)[:, None, None], axis=2)
    return [bytes([mode, sum(1 << h for h in hs)])+data for mode, data in
            enumerate([zlib.compress(p.tobytes(), 9), png(p), binary_tree(z, hs)])]


def binary_tree(z, hs):
    pieces = []
    for h in hs:
        m = 1
        active = np.ones((1, 1), bool)
        while active.any():
            a, b = blocks(z, m)
            split = (a <= h) & (b > h)
            pieces.append(np.packbits(split[active]).tobytes())
            pieces.append(np.packbits(a[active & ~split] > h).tobytes())
            active = repeat(active & split, m*2)
            m *= 2
    return zlib.compress(b''.join(pieces), 9)


def readbits(src, pos, count):
    end = pos+(count+7)//8
    return np.unpackbits(np.frombuffer(src[pos:end], np.uint8), count=count).astype(bool), end


def read_mask(data, n):
    mode, flags = data[:2]
    hs = [h for h in range(7) if flags >> h & 1]
    lo, hi = unknown(n)
    if not hs:
        return lo, hi
    if mode == 1:
        rows = np.frombuffer(zlib.decompress(data[43:-16]), np.uint8).reshape(-1, n//8+1)
        src = rows[:, 1:].tobytes()
    else:
        src = zlib.decompress(data[2:])
    pos = 0
    for h in hs:
        if mode == 2:
            m = 1
            active = np.ones((1, 1), bool)
            mask = np.zeros_like(active)
            while active.any():
                split = np.zeros_like(active)
                split[active], pos = readbits(src, pos, active.sum())
                leaves = active & ~split
                mask[leaves], pos = readbits(src, pos, leaves.sum())
                if not split.any():
                    mask = repeat(mask, n)
                    break
                m *= 2
                active, mask = repeat(split, m), repeat(mask, m)
        else:
            mask, pos = readbits(src, pos, n*n)
            mask = mask.reshape(n, n)
        lo[mask] = np.maximum(lo[mask], h+1)
        hi[~mask] = np.minimum(hi[~mask], h)
    assert pos == len(src)
    return lo, hi


def adaptive_masks(z, hs, q, count):
    """Select among subset sizes using the prior and exact IID RS survival."""
    # Prior mass of bottleneck bins guides threshold ordering.
    y = ranks(z, q)
    chosen, best, value = [], bytes(2), 0.
    while len(chosen) < len(hs):
        def utility(h):
            sel = sorted(chosen+[h])
            a = np.maximum.reduce([np.where(y > v, v+1, 0) for v in sel])
            b = np.minimum.reduce([np.where(y <= v, v, 7) for v in sel])
            return int(((b[:, None] <= hs) | (a[:, None] > hs)).sum())
        t = max((v for v in hs if v not in chosen), key=utility)
        gain = utility(t)
        chosen.append(t)
        data = bytes([0, sum(1 << v for v in chosen)])+zlib.compress(
            np.packbits(z > np.asarray(sorted(chosen))[:, None, None], axis=2).tobytes(), 9)
        score = gain*probability(count, math.ceil((len(data)+10)/60))
        if score > value:
            best, value = data, score
    return best


def pyramid(z):
    return [blocks(z, 1 << d) for d in range(len(z).bit_length())]


def splitting(pyr, limit, q=None):
    """Priority queue over current leaves. Return split order for rate search."""
    n = len(pyr[-1][0])
    weights = []
    if q is not None:
        w = np.zeros((n, n))
        for i, j, a, b in q:
            w[i:a, j:b] += 1/((a-i)*(b-j))
        for lo, _ in pyr:
            m = len(lo)
            weights.append(.1 + w.reshape(m, n//m, m, n//m).mean((1, 3))*n*n/len(q))
    queue, order = [], []

    def add(d, i, j):
        lo, hi = pyr[d]
        width = int(hi[i, j])-int(lo[i, j])
        if width:
            score = width*(n >> d)**2
            if weights:
                score *= weights[d][i, j]
            heapq.heappush(queue, (-score, d, i, j))
    add(0, 0, 0)
    while queue and len(order) < limit:
        _, d, i, j = heapq.heappop(queue)
        order.append((d, i, j))
        for k in range(4):
            add(d+1, 2*i+k//2, 2*j+k%2)
    return order


def write_tree(pyr, order):
    flags = [np.zeros_like(lo, bool) for lo, _ in pyr]
    for d, i, j in order:
        flags[d][i, j] = True
    active = np.ones((1, 1), bool)
    pieces = []
    for (lo, hi), split in zip(pyr, flags):
        pieces.append(np.packbits(split[active]).tobytes())
        leaves = active & ~split
        pieces.append((8*lo[leaves]+hi[leaves]).tobytes())
        if not split.any():
            break
        active = repeat(split, len(lo)*2)
    return compress(b''.join(pieces))


def read_tree(data, n):
    raw = expand(data)
    pos, m = 0, 1
    active = np.ones((1, 1), bool)
    codes = np.zeros((1, 1), np.uint8)
    while True:
        split = np.zeros_like(active)
        split[active], pos = readbits(raw, pos, active.sum())
        leaves = active & ~split
        size = leaves.sum()
        codes[leaves] = np.frombuffer(raw, np.uint8, size, pos)
        pos += size
        if not split.any():
            assert pos == len(raw)
            field = repeat(codes, n)
            return field//8, field % 8
        m *= 2
        active, codes = repeat(split, m), repeat(codes, m)


def tree_search(pyr, order):
    cache = {}

    def fit(room):
        l, r = 0, len(order)+1
        while l+1 < r:
            i = (l+r)//2
            if i not in cache:
                cache[i] = write_tree(pyr, order[:i])
            if len(cache[i]) <= room:
                l = i
            else:
                r = i
        if l not in cache:
            cache[l] = write_tree(pyr, order[:l])
        return cache[l]
    return fit


def prior_best(fits, count, n, q, hs):
    # Re-score actual decoded trees on independent prior queries, including RS.
    choices = set(fit(60*k-10) for fit in fits for k in
                  range(count//2, int(.82*count)+1, max(1, count//16)))

    def merit(data):
        lo, hi = read_tree(data, n)
        a, b = ranks(lo, q), ranks(hi, q)
        c = ((a[:, None] > hs) | (b[:, None] <= hs)).mean()
        return c*probability(count, math.ceil((len(data)+10)/60)), -len(data), data
    return max(choices, key=merit)


def coarse(pyr, room):
    for a, b in reversed(pyr):
        if a.size > 5*room:
            continue
        raw = bytes([len(a).bit_length()-1])+compress((8*a+b).tobytes())
        if len(raw) <= room:
            return raw


def read_coarse(data, n):
    a = np.frombuffer(expand(data[1:]), np.uint8).reshape(1 << data[0], -1)
    c = repeat(a, n)
    return c//8, c % 8


def typical(n):
    # Shared deterministic lattice of anchor rectangles.
    out = []
    for h, w in [(32, 64), (64, 32), (16, 32), (32, 16), (64, 96),
                 (96, 64), (16, 16), (32, 32), (64, 64), (96, 96)]:
        for x in range(0, n-h+1, 8):
            for y in range(0, n-w+1, 8):
                out.append((x, y, x+h, y+w))
    np.random.default_rng(500331).shuffle(out)
    return np.asarray(out, np.int32)


def table_encode(z, room):
    rect = typical(len(z))
    y = ranks(z, rect)
    l, r = 0, len(y)+1
    while l+1 < r:
        m = (l+r)//2
        if len(compress(y[:m].tobytes())) <= room:
            l = m
        else:
            r = m
    return compress(y[:l].tobytes())


def table_decode(data, n, q):
    y = np.frombuffer(expand(data), np.uint8)
    t, l, b, r = typical(n)[:len(y)].T
    lower, upper = [], []
    for i, j, a, c in q:
        # A horizontal crossing implies a crossing on a narrower, taller box.
        lower.append(y[(t <= i) & (l >= j) & (b >= a) & (r <= c)].max(initial=0))
        upper.append(y[(t >= i) & (l <= j) & (b <= a) & (r >= c)].min(initial=7))
    return np.asarray(lower), np.asarray(upper)
