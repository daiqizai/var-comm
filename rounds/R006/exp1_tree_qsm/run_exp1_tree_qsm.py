"""CPU-only development experiment. Run in this directory with Python -B."""
import argparse
import binascii
import csv
import ctypes as ct
import hashlib
import io
import json
import math
import os
import struct
import subprocess
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.special import bdtrc

try:
    import zstandard as zstd
except ImportError:
    zstd = None

OUT = Path("results")
TOL = .002
P = .20
TRIALS = 256
ETA = (0., .1, .25, .5, .75, 1.)
CHANNELS = [('IID', p) for p in (.05, .1, .2, .3)] + [('GE4', .2)]
A = ['RSConvex_PathCluster', 'Demaine_MinAvgBlocks', 'HLD', 'DFS', 'BFS', 'Random']
B = ['B1_RawOrder_RS', 'B2_Random_RS', 'B3_DFS_SelfContained_Zstd_RS',
     'B4_BFS_SelfContained_Zstd_RS', 'B5_HLD_Delta_Zstd_RS',
     'B6_Demaine_MinAvgBlocks_Delta_Zstd_RS', 'B7_MinMaxBlocks_Delta_Zstd_RS',
     'B8_TrunkUEP_Sweep_DFS_Zstd', 'B9_JointAssassin_TrunkUEP_HLD_Delta_Zstd',
     'B10_JointAssassin_TrunkUEP_Demaine_Delta_Zstd',
     'Proposed_RSConvex_PathCluster_TrackB', 'Ablation_Convex_noUEP',
     'Ablation_Convex_paidUEP']
FRACTIONS = (.10, .15, .20, .25)
I = np.int32
Ptr = ct.c_void_p
Check = ct.CFUNCTYPE(ct.c_int, *([ct.c_int]*4))


def setup():
    global lib, zl
    lib = ct.CDLL(str(Path('.kernels.so').resolve()))
    lib.init()
    lib.cost.restype = ct.c_double
    if zstd is None:
        zl = ct.CDLL("libzstd.so.1")
        zl.ZSTD_compress.restype = zl.ZSTD_decompress.restype = ct.c_size_t


def native(name, *args):
    return getattr(lib, name)(*(Ptr(x.ctypes.data) if isinstance(x, np.ndarray) else x
                                for x in args))


@lru_cache(None)
def compressor(level):
    return zstd.ZstdCompressor(level=level)


def compress(data, level=3):
    if zstd:
        return compressor(level).compress(data)
    dest = ct.create_string_buffer(len(data)*2+128)
    n = zl.ZSTD_compress(dest, len(dest), data, len(data), level)
    assert n <= len(dest)
    return dest.raw[:n]


def decompress(data, size):
    if zstd:
        raw = zstd.ZstdDecompressor().decompress(data)
    else:
        dest = ct.create_string_buffer(size)
        assert zl.ZSTD_decompress(dest, size, data, len(data)) == size
        raw = dest.raw
    assert len(raw) == size
    return raw


def read(t):
    entry = t['zip_entry']
    assert 'holdout_locked' not in entry.lower()
    with zipfile.ZipFile(ARCHIVE) as z:
        raw = z.read(entry)
    assert hashlib.sha256(raw).hexdigest() == t['file_sha256']
    return loadmat(io.BytesIO(raw), simplify_cells=True)['cylinder']


def walk(ch, roots):
    stack = list(roots)[::-1]
    order = []
    while stack:
        v = stack.pop()
        order.append(v)
        stack.extend(reversed(ch[v]))
    return order


class Tree:
    def __init__(self, t):
        self.t = t
        c = read(t)
        par = np.asarray(c['parent'], dtype=I)-1
        assert len(par) == t['n_cylinders']
        ch = [[] for _ in par]
        order = []
        for i, p in enumerate(par):
            if p == -1:
                order.append(i)
            elif 0 <= p < len(par) and p != i:
                ch[p].append(i)
        for i in order:
            order.extend(ch[i])
        self.m = m = len(order)
        assert 0 < m < 65535
        self.N = 12*math.ceil(m/200)
        self.seed = int(hashlib.sha256(t['physical_tree_id'].encode()).hexdigest()[:7], 16)
        ids = np.array(sorted(order))
        if np.any(par[ids] >= ids):
            ids = np.array(order)
        rev = np.full(len(par)+1, -1, I)
        rev[ids] = np.arange(m)
        self.par = par = rev[par[ids]]
        assert np.all(par < np.arange(m))
        self.ch = [[] for _ in par]
        roots = []
        for i, p in enumerate(par):
            (roots if p == -1 else self.ch[p]).append(i)
        self.roots = roots
        self.dfs = walk(self.ch, roots)
        self.bfs = list(rev[order])
        self.raw = list(np.argsort(ids))
        self.rand = list(np.random.default_rng(self.seed).permutation(m))
        self.leaves = [v for v in self.dfs if not self.ch[v]]
        self.branch = [v for v in self.dfs if len(self.ch[v]) > 1]
        self.Q = len(self.leaves)
        self.left = np.empty(m, I)
        self.right = np.empty(m, I)
        self.left[self.leaves] = np.arange(self.Q)
        self.right[self.leaves] = self.left[self.leaves]+1
        size = np.ones(m, I)
        for v in reversed(self.dfs):
            if self.ch[v]:
                self.left[v] = self.left[self.ch[v][0]]
                self.right[v] = self.right[self.ch[v][-1]]
            if par[v] >= 0:
                size[par[v]] += size[v]
        self.flow = self.right-self.left
        self.rank = np.argsort(-self.flow, kind='stable')
        self.hld = walk([sorted(k, key=lambda v: -size[v]) for k in self.ch], roots)
        self.start, self.axis, self.length, self.radius = (
            np.asarray(c[k][ids], float) for k in ('start', 'axis', 'length', 'radius'))
        self.end = self.start + self.length[:, None]*self.axis
        self.origin = ((self.start.min(0)+self.start.max(0))/2).astype('<f4')
        self.paths = []
        for v in self.leaves:
            path = []
            while v >= 0:
                path.append(v)
                v = par[v]
            self.paths.append(path[::-1])
        self.qidx = np.repeat(np.arange(self.Q), list(map(len, self.paths)))
        self.vidx = np.asarray(sum_lists(self.paths), I)

    def quantize(self):
        dx, dl, dr = SCALE
        az = np.arctan2(self.axis[:, 1], self.axis[:, 0])
        el = np.arcsin(np.clip(self.axis[:, 2], -1, 1))
        q = np.rint(np.column_stack(((self.start-self.origin)/dx, az*(32767/math.pi),
                                     el*(65534/math.pi), self.length/dl, self.radius/dr))).astype(I)
        assert abs(q[:, :5]).max() <= 32767 and q[:, 5:].min() >= 0 and q[:, 5:].max() <= 65535
        self.q = q
        self.records = np.column_stack((np.arange(1, self.m+1), self.par+1, q)).astype('<u2')
        self.header = struct.pack('<6f', *self.origin, *SCALE)
        flags = np.array([int(not c)+2*(len(c)>1) for c in self.ch])
        self.fixed = np.column_stack((self.records[:, 0], np.zeros(self.m),
                                      self.records[:, 1], np.zeros(self.m), q, flags)).astype('<u2')
        self.geom = geometry(self, self.header, self.records[:, 2:])
        assert self.geom <= 1000*TOL


def sum_lists(x):
    return [v for a in x for v in a]


def geometry(t, header, values):
    x, y, z, dx, dl, dr = struct.unpack('<6f', header)
    q = values.astype(float)
    q[:, :5] = values[:, :5].view('<i2')
    start = q[:, :3]*dx + [x, y, z]
    a, b = q[:, 3]*math.pi/32767, q[:, 4]*math.pi/65534
    axis = np.column_stack((np.cos(a)*np.cos(b), np.sin(a)*np.cos(b), np.sin(b)))
    end = start + axis*(q[:, 5]*dl)[:, None]
    return float(1000*max(np.linalg.norm(start-t.start, axis=1).max(),
                          np.linalg.norm(end-t.end, axis=1).max(),
                          abs(q[:, 5]*dl-t.length).max(), abs(q[:, 6]*dr-t.radius).max()))


def gate(t):
    # Rectangular perturbations around each real displacement and radius.
    step = 2.05*TOL
    bits = float((3*np.log2(1+np.floor(.25*t.length/step)) +
                  np.log2(1+np.floor(t.radius/step))).sum())
    return dict(physical_tree_id=t.t['physical_tree_id'], role=t.t['role'],
                admissible_ge_1024=t.t['admissible_ge_1024'], valid_nodes=t.m,
                unreachable=t.t['n_cylinders']-t.m, roots=len(t.roots),
                log2_packing=bits, fano_bits_at_1pct=.99*bits-1)


def short_attack(t):
    # Implicit DFS topology via child counts. Independent packet restarts
    # carry explicit parent index for roots of fragments crossing a boundary.
    order = np.array(t.dfs)
    inv = np.empty(t.m+1, I)
    inv[order] = np.arange(1, t.m+1)
    inv[-1] = 0
    parent = inv[t.par[order]]
    degrees = np.array(list(map(len, t.ch)))[order]
    radius = np.rint(t.radius[order]/.0039).astype(I)
    modes = []
    for step in (.00115, .0015, .002, .00225):
        s = np.rint((t.start[order]-t.origin)/step).astype(I)
        e = np.rint((t.end[order]-t.origin)/step).astype(I)
        err = max(np.linalg.norm(s*step+t.origin-t.start[order], axis=1).max(),
                  np.linalg.norm(e*step+t.origin-t.end[order], axis=1).max(),
                  abs(np.linalg.norm((e-s)*step, axis=1)-t.length[order]).max(),
                  abs(radius*.0039-t.radius[order]).max())
        if err <= TOL:
            modes.append((step, s, e))
    assert modes

    def frame(i, j, mode, pred):
        step, s, e = mode
        p = parent[i:j]
        local = p > i
        ref = np.maximum(p-1, 0)
        # All columns are invertible given the packet and the DFS stack.
        start = s[i:j]-np.where(local[:, None], e[ref], 0)
        vec = e[i:j]-s[i:j]
        rad = radius[i:j].copy()
        if pred:
            vec -= np.where(local[:, None], e[ref]-s[ref], 0)
            rad -= np.where(local, radius[ref], 0)
        data = np.column_stack((degrees[i:j], np.where(local, 0, p), start, vec, rad))
        zz = ((data << 1) ^ (data >> 31)).astype('<u4')
        planes = zz.T.copy().view(np.uint8).reshape(9, -1, 4).transpose(0, 2, 1)
        raw = planes.tobytes()
        blob = compress(raw, 19)
        assert decompress(blob, len(raw)) == raw
        return struct.pack('<3fdHHBI', *t.origin, step, i, j-i, pred, len(blob))+blob

    def best(i, j):
        return min((frame(i, j, mode, pred) for mode in modes for pred in (0, 1)), key=len)
    def verify(payload):
        fmt = '<3fdHHBI'
        x, y, z, step, i, count, pred, length = struct.unpack_from(fmt, payload)
        offset = struct.calcsize(fmt)
        raw = decompress(payload[offset:offset+length], count*36)
        zz = np.frombuffer(raw, 'u1').reshape(9, 4, -1).transpose(0, 2, 1)
        arr = zz.copy().view('<u4').reshape(9, count).T.astype(np.int64)
        a = (arr >> 1) ^ -(arr & 1)
        stack = []
        for r, row in enumerate(a):
            if stack:
                j = stack[-1][0]
                stack[-1][1] -= 1
                if not stack[-1][1]:
                    stack.pop()
                row[1] = i+j+1
                row[2:5] += a[j, 2:5]+a[j, 5:8]
                if pred:
                    row[5:] += a[j, 5:]
            if row[0]:
                stack.append([r, row[0]])
        vs = order[i:i+count]
        assert np.array_equal(a[:, 1], parent[i:i+count])
        assert np.array_equal(a[:, 0], degrees[i:i+count])
        assert np.array_equal(a[:, 8], radius[i:i+count])
        starts = a[:, 2:5]*step+[x, y, z]
        ends = starts + a[:, 5:8]*step
        assert np.linalg.norm(starts-t.start[vs], axis=1).max() <= TOL
        assert np.linalg.norm(ends-t.end[vs], axis=1).max() <= TOL
        assert abs(np.linalg.norm(ends-starts, axis=1)-t.length[vs]).max() <= TOL
        assert abs(.0039*a[:, 8]-t.radius[vs]).max() <= TOL

    one = best(0, t.m)
    halves = [best(0, t.m//2), best(t.m//2, t.m)]
    for data in [one, *halves]:
        verify(data)
    # Also transmit binary-searched feasible DFS prefixes under both wire caps.
    stop = 0
    counts = []
    for part in range(2):
        lo, hi = stop, t.m+1
        while lo+1 < hi:
            mid = (lo+hi)//2
            if len(best(stop, mid)) <= 512:
                lo = mid
            else:
                hi = mid
        if lo > stop:
            payload = best(stop, lo).ljust(512, b'\0')
            wire = packet(3, part, 1, 1, 0, payload)
            verify(check_wire(wire)[1])
        stop = lo
        counts.append(stop)
    return dict(short_full_frame_B=len(one), short_two_max_frame_B=max(map(len, halves)),
                prefix_nodes_522=counts[0], prefix_nodes_1044=counts[1],
                complete_522=int(counts[0] == t.m or len(one) <= 512),
                complete_1044=int(stop == t.m or max(map(len, halves)) <= 512))


def external(t, cap, worst=False, omit=None):
    par = t.par.copy()
    if omit is not None:
        par[omit] = -1
    lab = np.empty(t.m, I)
    native('partition', t.m, cap, int(worst), par, t.flow, lab)
    parts = defaultdict(list)
    for v in t.dfs:
        if omit is None or not omit[v]:
            parts[lab[v]].append(v)
    # Best fit, then split only when the fixed packet budget forces it.
    bins = []
    free = defaultdict(list)
    for group in sorted(parts.values(), key=len, reverse=True):
        slot = next((s for s in range(len(group), cap) if free[s]), 0)
        if slot:
            j = free[slot].pop()
            bins[j].extend(group)
        else:
            j = len(bins)
            bins.append(group)
        free[cap-len(bins[j])].append(j)
    return sorted(bins, key=len, reverse=True)


def index_of(t, packs):
    idx = np.empty(t.m, I)
    for j, vs in enumerate(packs):
        idx[vs] = j
    return idx


def fixed(t, order):
    return [order[i:i+20] for i in range(0, len(order), 20)]


def dem_fixed(t):
    groups = external(t, 20)
    lim = t.N//12*10
    if len(groups) <= lim:
        return groups
    rem = sum_lists(groups[lim:])
    for vs in groups[:lim]:
        r = min(len(rem), 20-len(vs))
        if r:
            vs.extend(rem[-r:])
            del rem[-r:]
    assert not rem
    return groups[:lim]


def delta_frame(t, vs, delta):
    rows = t.records[vs].copy()
    if delta:
        loc = {int(v)+1: j for j, v in enumerate(vs)}
        pred = np.array([loc.get(int(p), -1) for p in rows[:, 1]], I)
        has = pred >= 0
        rows[has, 2:5] -= rows[pred[has], 2:5]
        rows[has, 8:9] -= rows[pred[has], 8:9]
    raw = rows.view('u1').T.tobytes()
    z = compress(raw)
    return t.header + struct.pack('<HH', len(vs), len(z)) + z


def pack(t, order, delta=True):
    # Start at the guaranteed incompressible capacity and probe larger frames.
    ans = []
    i = 0
    while i < len(order):
        count = min(26, len(order)-i)
        while i+count < len(order):
            test = min(count+1, len(order)-i)
            if len(delta_frame(t, order[i:i+test], delta)) > 512:
                break
            count = test
        ans.append(order[i:i+count])
        i += count
    return ans


def decode_frame(kind, payload):
    h = payload[:24]
    if kind == 0:
        count, = struct.unpack_from('<I', payload, 24)
        a = np.frombuffer(payload, '<u2', count*12, 32).reshape(-1, 12)
        assert not a[:, [1, 3]].any()
        return h, a[:, [0, 2, *range(4, 11)]]
    count, size = struct.unpack_from('<HH', payload, 24)
    if not count:
        return h, np.empty((0, 9), '<u2')
    data = decompress(payload[28:28+size], count*18)
    rows = np.frombuffer(data, 'u1').reshape(18, count).T.copy().view('<u2')
    if kind == 2:
        loc = {int(v): i for i, v in enumerate(rows[:, 0])}
        for v in sorted(loc):
            i = loc[v]
            p = int(rows[i, 1])
            if p in loc:
                assert p < v
                rows[i, 2:5] += rows[loc[p], 2:5]
                rows[i, 8:9] += rows[loc[p], 8:9]
    return h, rows


@lru_cache(None)
def logS(n, k, p=P):
    d = np.arange(k+1)
    # Failure iff > r total erasures AND at least one demanded packet erased.
    r = n-k
    tail = np.zeros(k+1)
    tail[:k] = bdtrc(r, n-d[:k], p)
    fail = tail[0] - (1-p)**d*tail
    return np.log1p(-fail)


@lru_cache(4096)
def tables(spec):
    block = np.repeat(np.arange(len(spec), dtype=I), [k for n, k in spec])
    offsets = np.cumsum([0]+[k+1 for n, k in spec[:-1]], dtype=I)
    logs = np.concatenate([logS(n, k) for n, k in spec])
    return block, offsets, logs


def incidence(t, idx, K):
    return np.unique((t.qidx*K + idx[t.vidx]).astype(I))


def cost(t, pairs, spec):
    block, offsets, logs = tables(spec)
    return native('cost', t.Q, len(block), len(pairs), pairs, block, offsets, logs)


def balanced(total, g):
    v, r = divmod(total, g)
    return [v+1]*r + [v]*(g-r)


def rate(t, packs, low=0):
    # Exhaust every balanced shortening of uniform-rate RS in GF(256).
    prefix = ((12, 6),)*(low//6)
    N = t.N-2*low
    K = len(packs)-low
    assert 0 < K <= N and low % 6 == 0, (K, N, low)
    pairs = incidence(t, index_of(t, packs), len(packs))
    best = math.inf
    for g in range(math.ceil(N/255), K+1):
        spec = prefix+tuple(zip(balanced(N, g), balanced(K, g)))
        val = cost(t, pairs, spec)
        if val < best:
            best, selected = val, spec
    return selected, best


def improve(t, packs, spec, low=0, compressed=False, passes=3):
    packs = [list(a) for a in packs]
    idx = index_of(t, packs)
    block, offsets, logs = tables(spec)

    @Check
    def feasible(u, v, i, j):
        a, b = packs[i], packs[j]
        x, y = a.index(u), b.index(v)
        a[x], b[y] = v, u
        if len(delta_frame(t, a, True)) <= 512 and len(delta_frame(t, b, True)) <= 512:
            return 1
        a[x], b[y] = u, v
        return 0

    acc = native('optimize', t.m, t.Q, len(block), len(spec), t.left, t.right, idx,
                 block, offsets, logs, low, passes*t.m, t.seed, feasible if compressed else None)
    if compressed:
        assert np.array_equal(idx, index_of(t, packs))
    else:
        packs = [[] for _ in packs]
        for v, j in enumerate(idx):
            packs[j].append(v)
    return packs, acc


def external_packs(t, worst=False, omit=None):
    groups = external(t, 26, worst, omit)
    # Preserve the DP cuts when they win the layout objective. Compete with
    # adaptive frame boundaries under the same total wire constraint.
    adaptive = pack(t, sum_lists(groups))
    def key(layout):
        idx = np.full(t.m, -1, I)
        for i, vs in enumerate(layout):
            idx[vs] = i
        mask = idx[t.vidx] >= 0
        pairs = np.unique(t.qidx[mask]*len(layout)+idx[t.vidx[mask]])
        costs = np.bincount(pairs//len(layout), minlength=t.Q)
        return ((costs.max(), costs.mean()) if worst else (costs.mean(), costs.max())) + (len(layout),)
    return min([groups, adaptive], key=key)


def trunk(t, f):
    mask = np.zeros(t.m, bool)
    mask[t.rank[:math.ceil(f*t.m)]] = True
    head = pack(t, [v for v in t.hld if mask[v]])
    head += [[] for _ in range(-len(head) % 6)]
    return mask, head


def layer(t, num, f):
    mask, head = trunk(t, f)
    if num == 9:
        tail = external_packs(t, omit=mask)
    else:
        order = [v for v in (t.dfs if num == 7 else t.hld) if not mask[v]]
        tail = pack(t, order)
    packs = head + tail
    spec, val = rate(t, packs, len(head))
    return packs, spec, len(head), val


def fit_one(meta):
    t = Tree(meta)
    t.quantize()
    out = []
    for f in FRACTIONS:
        for num in (7, 8, 9):
            packs, spec, low, val = layer(t, num, f)
            out.append([num, f, val])
            if num == 8:
                new, _ = improve(t, packs, spec, low, True)
                out.append([12, f, rate(t, new, low)[1]])
    pure = pack(t, t.hld)
    spec, val = rate(t, pure)
    new, _ = improve(t, pure, spec, 0, True)
    out.append([11, 0., rate(t, new)[1]])
    a_spec = ((12, 10),)*(t.N//12)
    sweep = []
    for steps in (1, 3):
        layout, _ = improve(t, fixed(t, t.hld), a_spec, passes=steps)
        loss_a = cost(t, incidence(t, index_of(t, layout), t.N//12*10), a_spec)
        if steps == 3:
            loss_b = out[-1][2]
        else:
            shorter, _ = improve(t, pure, spec, 0, True, passes=steps)
            loss_b = rate(t, shorter)[1]
        sweep.append([steps, loss_a, loss_b])
    return gate(t), out, sweep


def packet(kind, block, n, k, i, data):
    assert len(data) == 512
    body = struct.pack('<BBHBBBB', 1, kind, block, n, k, i, 0)+data
    return body+struct.pack('<H', binascii.crc_hqx(body, 0xffff))


def check_wire(wire):
    assert len(wire) == 522
    assert binascii.crc_hqx(wire[:-2], 0xffff) == int.from_bytes(wire[-2:], 'little')
    return struct.unpack_from('<BBHBBBB', wire), wire[8:-2]


def traces(t):
    rng = np.random.default_rng(t.seed+1)
    u = rng.random((TRIALS, t.N))
    parts = [u >= p for c, p in CHANNELS[:-1]]
    ge = np.empty_like(u, dtype=bool)
    ge[:, 0] = u[:, 0] >= P
    for j in range(1, t.N):
        ge[:, j] = u[:, j] >= np.where(ge[:, j-1], .25*P/(1-P), .75)
    return np.vstack(parts+[ge])


def transmit(t, kind, packs, spec, live):
    # Content-addressed decoding: check each unique recovered payload byte
    # for byte, so identical payloads can share a single decompression.
    assert sum(n for n, k in spec) == t.N
    K = sum(k for n, k in spec)
    assert len(packs) <= K and sorted(sum_lists(packs)) == list(range(t.m))
    packets = packs+[[] for _ in range(K-len(packs))]
    ok = np.empty((len(live), K), bool)
    pos = np.full(t.m, -1, I)
    records = np.zeros_like(t.records)
    x = y = rebuilt = 0
    for b, (n, k) in enumerate(spec):
        assert 1 <= k <= n <= 255
        frames = np.zeros((n, 512), 'u1')
        for i, vs in enumerate(packets[y:y+k]):
            if not kind:
                blob = t.header+struct.pack('<II', len(vs), 0)+t.fixed[vs].tobytes()
            else:
                blob = delta_frame(t, vs, kind == 2)
            assert len(blob) <= 512
            frames[i, :len(blob)] = np.frombuffer(blob, 'u1')
        native('encode', n, k, frames)
        for i in range(n):
            wire = packet(kind, b, n, k, i, frames[i].tobytes())
            header, pay = check_wire(wire)
            assert header == (1, kind, b, n, k, i, 0)
            frames[i] = np.frombuffer(pay, 'u1')
        received = np.ascontiguousarray(live[:, x:x+n])
        result = np.empty((len(live), k), bool)
        count = native('recover', n, k, len(live), frames, received, result)
        assert count >= 0
        rebuilt += count
        assert np.array_equal(result, received[:, :k] | (received.sum(1) >= k)[:, None])
        ok[:, y:y+k] = result
        for i in range(k):
            h, rows = decode_frame(kind, frames[i].tobytes())
            assert h == t.header
            ids = rows[:, 0].astype(I)-1
            pos[ids] = y+i
            records[ids] = rows
        x += n
        y += k
    assert pos.min() >= 0 and np.array_equal(records, t.records)
    assert geometry(t, h, records[:, 2:]) == t.geom
    return ok, pos, records[:, 1].astype(I)-1, rebuilt


def evaluate(t, track, method, kind, packs, spec, live, frac=0., moves=0):
    ok, idx, parent, rebuilt = transmit(t, kind, packs, spec, live)
    block, _, _ = tables(spec)
    K = len(block)
    pairs = incidence(t, idx, K)
    edges = pairs//K
    distinct = np.bincount(edges)
    groups, counts = np.unique(edges*len(spec)+block[pairs % K], return_counts=True)
    gb = np.bincount(groups//len(spec))
    # Parent-pointer reachability on the decoded records. Independently test
    # every query against the union of missing ancestor packet requirements.
    got = ok.T[idx].copy()
    recalled = got.sum(0)
    top = t.rank[:math.ceil(.1*t.m)]
    trunk_fail = ~got[top].all(0)
    for v, p in enumerate(parent):
        if p >= 0:
            got[v] &= got[p]
    truth = np.ones((t.Q, len(live)), bool)
    for j in np.argsort(pairs % K):
        truth[edges[j]] &= ok[:, pairs[j] % K]
    assert np.array_equal(got[t.leaves], truth)
    path = truth.sum(0)/t.Q
    branch = got[t.branch].mean(0) if t.branch else np.zeros(len(live))
    out = []
    for c, (channel, p) in enumerate(CHANNELS):
        sl = slice(TRIALS*c, TRIALS*(c+1))
        if channel == 'IID':
            sums = np.zeros(t.Q)
            for b, (n, k) in enumerate(spec):
                mask = groups % len(spec) == b
                sums[groups[mask]//len(spec)] += logS(n, k, p)[counts[mask]]
            pred = np.exp(sums).mean()
            marginal = np.average([math.exp(logS(n, k, p)[1]) for n, k in spec],
                                  weights=np.bincount(block[idx], minlength=len(spec)))
        else:
            pred = marginal = ''
        out.append(dict(physical_tree_id=t.t['physical_tree_id'],
                        admissible_ge_1024=t.t['admissible_ge_1024'], n_cylinders=t.m,
                        n_leaves=t.Q, wire_packets=t.N, wire_bytes=522*t.N,
                        track=track, channel=channel, erase_p=p, method=method,
                        path_delivery_rate=path[sl].mean(), segment_recall_rate=recalled[sl].mean()/t.m,
                        mean_blocks_per_path=distinct.mean(), p95_blocks_per_path=np.percentile(distinct, 95),
                        trunk_missing_rate=trunk_fail[sl].mean(), false_complete_claims=0,
                        geom_max_err_mm=t.geom, n_branch=len(t.branch), branch_delivery_rate=branch[sl].mean(),
                        path_closed=pred, segment_closed=marginal, mean_rs_blocks=gb.mean(),
                        path_mc_se=path[sl].std(ddof=1)/math.sqrt(TRIALS),
                        trunk_fraction=frac, system_packets=K, accepted_swaps=moves,
                        rs_spec=' '.join(f'{n}/{k}' for n, k in spec),
                        rebuilt_payloads_all_channels=rebuilt))
    return out


def mix(t, packs, eta):
    # A random cycle over a nested uniform sample across all paths.
    # Transpositions with the first selected node implement that cycle.
    idx = index_of(t, packs)
    rng = np.random.default_rng(t.seed+11)
    subset = rng.permutation(t.m)[:round(t.m*eta)]
    idx[subset] = np.roll(idx[subset], 1)
    result = [[] for _ in packs]
    for v, j in enumerate(idx):
        result[j].append(v)
    return result, max(0, len(subset)-1)


def track_a(t, live):
    spec = ((12, 10),)*(t.N//12)
    hld = fixed(t, t.hld)
    best, moves = improve(t, hld, spec, passes=STEPS_A)
    layouts = [best, dem_fixed(t), hld, fixed(t, t.dfs), fixed(t, t.bfs), fixed(t, t.rand)]
    rows = []
    for i, layout in enumerate(layouts):
        rows.extend(evaluate(t, 'A', A[i], 0, layout, spec, live, moves=moves if not i else 0))
    for eta in ETA:
        changed, num = mix(t, best, eta)
        rows.extend(evaluate(t, 'A', f'eta_{eta:g}', 0, changed, spec, live, moves=num))
    return rows


def track_b(t, live):
    rows = []
    for i, order in enumerate([t.raw, t.rand, t.dfs, t.bfs, t.hld,
                               None, None]):
        packs = external_packs(t, i == 6) if i >= 5 else pack(t, order, i >= 4)
        spec, _ = rate(t, packs)
        rows.extend(evaluate(t, 'B', B[i], 1+int(i >= 4), packs, spec, live))
        if i == 4:
            pure, moves = improve(t, packs, spec, compressed=True, passes=STEPS_B)
            pure_spec, _ = rate(t, pure)
            rows.extend(evaluate(t, 'B', B[11], 2, pure, pure_spec, live, moves=moves))
    for i in (7, 8, 9, 12):
        f = FROZEN[i]
        packs, spec, low, _ = layer(t, i, f)
        moves = 0
        if i == 12:
            packs, moves = improve(t, packs, spec, low, True)
            spec, _ = rate(t, packs, low)
        rows.extend(evaluate(t, 'B', B[i], 2, packs, spec, live, f, moves))
    rows.extend([dict(r, method=B[10]) for r in rows if r['method'] == B[CHOSEN]])
    return rows


@lru_cache(None)
def exact_candidates():
    # Subset DP: enumerate each unordered bipartition once per 6-node set.
    from itertools import combinations
    @lru_cache(None)
    def split(vertices, n):
        result = []
        for rem in combinations(vertices[1:], n-1):
            a = (vertices[0], *rem)
            b = tuple(i for i in vertices if i not in a)
            if n == 3:
                result.append((a, b))
            else:
                for x in split(a, 3):
                    for y in split(b, 3):
                        result.append(x+y)
        return result
    x = np.array(split(tuple(range(12)), 6), I)
    assert len(x) == 46200
    return (1 << x).sum(2)


def small(t):
    from types import SimpleNamespace
    # Connected breadth-first truncation rooted at a high-flow fork.
    for root in sorted(t.branch, key=lambda v: -t.flow[v]):
        nodes = [root]
        for v in nodes:
            nodes.extend(t.ch[v])
            if len(nodes) >= 12:
                break
        if len(nodes) >= 12:
            break
    nodes = nodes[:12]
    ch = [[nodes.index(w) for w in t.ch[v] if w in nodes] for v in nodes]
    order = walk(ch, [0])
    leaves = [v for v in order if not ch[v]]
    masks = np.zeros(12, I)
    size = np.ones(12, I)
    for v in reversed(order):
        masks[v] |= 1 << v
        for w in ch[v]:
            size[v] += size[w]
            masks[v] |= masks[w]
    paths = [sum(1 << v for v in order if masks[v] & (1 << q)) for q in leaves]
    left = np.array([min(i for i, p in enumerate(paths) if (p >> v) & 1) for v in range(12)], I)
    right = np.array([max(i for i, p in enumerate(paths) if (p >> v) & 1)+1 for v in range(12)], I)
    tiny = SimpleNamespace(m=12, Q=len(paths), left=left, right=right, seed=t.seed)
    spec = ((3, 2),)*2
    hld = walk([sorted(c, key=lambda v: -size[v]) for c in ch], [0])
    init = [hld[i:i+3] for i in range(0, 12, 3)]
    heur, _ = improve(tiny, init, spec)
    def score(candidates):
        total = 0.
        for mask in paths:
            d = ((candidates & mask) > 0).reshape(-1, 2, 2).sum(2)
            total += np.exp(logS(3, 2)[d].sum(1))
        return total/len(paths)
    exact = score(exact_candidates()).max()
    a, b = score((1 << np.array([init, heur])).sum(2))
    assert exact+1e-12 >= b >= a-1e-12
    return dict(physical_tree_id=t.t['physical_tree_id'], root_id=root+1,
                leaves=len(paths), hld=a, heuristic=b, optimum=exact, gap=exact-b)


def assess(meta):
    t = Tree(meta)
    t.quantize()
    live = traces(t)
    rows = track_a(t, live)+track_b(t, live)
    print('evaluated', meta['physical_tree_id'], t.m, flush=True)
    return rows, dict(gate(t), **short_attack(t)), small(t)


def write_csv(name, rows):
    with (OUT/name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def checks():
    sample = np.random.default_rng(1).bytes(512)
    assert subprocess.check_output(['zstd', '-q', '-d', '-c'], input=compress(sample)) == sample
    assert decompress(subprocess.check_output(['zstd', '-q', '-c'], input=sample), 512) == sample
    frames = np.zeros((12, 512), 'u1')
    frames[:10] = np.random.default_rng(2).integers(256, size=(10, 512), dtype='u1')
    native('encode', 12, 10, frames)
    live = ((np.arange(4096)[:, None] >> np.arange(12)) & 1).astype(bool)
    result = np.empty((4096, 10), bool)
    assert native('recover', 12, 10, 4096, frames, live, result) > 0
    assert np.array_equal(result, live[:, :10] | (live.sum(1) >= 10)[:, None])
    for p in (.05, .1, .2, .3):
        w = (1-p)**live.sum(1)*p**(12-live.sum(1))
        prob = np.array([w[result[:, :d].all(1)].sum() for d in range(11)])
        assert np.allclose(prob, np.exp(logS(12, 10, p)), atol=1e-13, rtol=0)
        assert np.diff(prob, 2).min() >= -1e-13


def fit(meta):
    t = Tree(meta)
    return [abs(t.start-t.origin).max(), t.length.max(), t.radius.max()]


def execute(args):
    global ARCHIVE, SCALE, FROZEN, CHOSEN, STEPS_A, STEPS_B
    assert __debug__
    for path in (args.raw_dir, args.dev_manifest):
        if 'holdout_locked' in str(path).lower() or 'holdout_locked' in str(path.resolve()).lower():
            raise ValueError('invalid development input')
    d = json.loads(args.dev_manifest.read_text())
    assert d['split'] == 'dev_only' and d['archive_rel'] == 'qsm_zenodo6981485/QSMs.zip'
    ARCHIVE = args.raw_dir/d['archive_rel']
    trees = d['trees']
    train = [t for t in trees if t['role'] == 'dev_train']
    cal = [t for t in trees if t['role'] == 'dev_cal']
    assert len(set(t['physical_tree_id'] for t in trees)) == len(trees) == len(train)+len(cal)
    setup()
    checks()
    OUT.mkdir(exist_ok=True)
    def run(fn, metas):
        import multiprocessing
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('fork')) as pool:
            return list(pool.map(fn, metas))
    bounds = np.max(run(fit, train), axis=0)
    steps = np.array([.001, .000125, .00002])
    SCALE = list(map(float, (np.ceil(1.1*bounds/[32767, 65535, 65535]/steps)*steps).astype('f4')))
    print('training', len(train), SCALE, flush=True)
    trained = run(fit_one, train)
    scores = defaultdict(list)
    for _, values, _ in trained:
        for i, f, val in values:
            scores[i, f].append(val)
    tuning = [dict(method=B[i], fraction=f, train_mean_failure=np.mean(vals), trees=len(vals))
              for (i, f), vals in scores.items()]
    FROZEN = {i: min(FRACTIONS, key=lambda f: np.mean(scores[i, f])) for i in (7, 8, 9, 12)}
    CHOSEN = 11 if np.mean(scores[11, 0.]) <= np.mean(scores[12, FROZEN[12]]) else 12
    sweep = np.mean([v for _, _, v in trained], axis=0)
    STEPS_A = int(sweep[np.argmin(sweep[:, 1]), 0])
    STEPS_B = int(sweep[np.argmin(sweep[:, 2]), 0])
    if STEPS_B == 1:
        scores[11, 0.] = [v[0][2] for _, _, v in trained]
        tuning[-1]["train_mean_failure"] = sweep[0, 2]
        CHOSEN = 11 if sweep[0, 2] <= np.mean(scores[12, FROZEN[12]]) else 12
    write_csv('train_tuning.csv', tuning)
    frozen = dict(train_max=bounds.tolist(), steps_m=SCALE, fractions={B[i]: v for i, v in FROZEN.items()},
                  chosen=B[CHOSEN], tolerance_mm=TOL*1000, optimizer_steps_A=STEPS_A, optimizer_steps_B=STEPS_B,
                  train_sweep_steps_A_loss_B_loss=sweep.tolist(),
                  train_n=len(train), dev_cal_n=len(cal), bootstrap_seed=60601,
                  bootstrap_replicates=50000, channels=CHANNELS, paired_traces=TRIALS,
                  gate_rule='conditional Fano > 8192, no complete short codes, A checks, zero false claims, all ten main IID .20 paired lower bounds positive')
    (OUT/'frozen.json').write_text(json.dumps(frozen, indent=2)+'\n')
    print('frozen', FROZEN, CHOSEN, flush=True)
    results = run(assess, sorted(cal, key=lambda t: -t['n_cylinders']))
    rows = sum_lists([r for r, g, s in results])
    write_csv('per_tree_metrics.csv', rows)
    write_csv('entropy_gate.csv', [g for g, v, sweep_values in trained]+[g for r, g, s in results])
    write_csv('exact_small.csv', [s for r, g, s in results])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw-dir', type=Path, required=True)
    parser.add_argument('--dev-manifest', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=6, choices=range(1, 17))
    args = parser.parse_args()
    os.environ['TMPDIR'] = str(Path.cwd())
    so = Path('.kernels.so')
    subprocess.run(['g++', '-O3', '-std=c++17', '-mssse3', '-fPIC', '-shared',
                    'kernels.cpp', '-o', str(so)], check=True)
    try:
        execute(args)
    finally:
        so.unlink(missing_ok=True)
    from summarize import summarize
    summarize()
