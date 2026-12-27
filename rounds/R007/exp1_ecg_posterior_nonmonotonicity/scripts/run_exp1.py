"""R007-EXP1. Frozen dev-only ECG experiment. All losses are in ADC units."""
import argparse
import csv
import ctypes as ct
import hashlib
import json
import struct
import sys
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy
from scipy.interpolate import CubicSpline
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

SEED = 20261228
TAU = (2, 4, 8)
RATES = (0, .25, .5, .75, 1)
BUDGETS = (44496, 51200)
MICRO = (400, 512, 768, 960)
BASE, ENH, GATE, OT = 'PS_Base', 'PS_Enh', 'PS_SafetyGate', 'PS_OTCoupled'
BAYES, MMSE = 'Det_MinTolBayes', 'Det_MMSE'
LIN, SPL, WIEN = 'Det_LinearInterp', 'Det_CubicSpline', 'Det_DualLeadWiener'
TRAD = 'Trad_DirectDPCM_Zstd'
HEAD = struct.Struct('<4sBBHII')
CUTS = ((-32, -12, -5, -1, 2, 6, 13, 33), (-12, -3, 4, 13), (-12, -3, 4, 13))
META = struct.pack('<BB16h', 1, 2, *sum(CUTS, ()))
V = np.arange(-4, 5, 2)
STATES = V[np.array(list(np.ndindex(5, 5, 5)))]
ONE = (STATES[:, :, None] == V).astype(float)
FLAGS = (STATES != 0) @ np.array([4, 2, 1])
ALPHA = .25
DRAWS = 4
sha = lambda b: hashlib.sha256(b).hexdigest()


def pack212(x):
    a, b = (np.asarray(x, dtype=np.int32).reshape(-1, 2).T & 4095)
    return np.column_stack((a & 255, (a >> 8) | ((b >> 4) & 240), b & 255)).astype('u1').tobytes()


def unpack212(data):
    a, b, c = np.frombuffer(data, 'u1').reshape(-1, 3).astype(np.int32).T
    x = np.column_stack((a | ((b & 15) << 8), c | ((b & 240) << 4)))
    return (x ^ 2048) - 2048


def load_dev(root):
    manifest = (root / 'splits/R007/dev_only/exp1_dev_manifest.json').read_bytes()
    doc = json.loads(manifest)
    groups = {k: set(doc[k + '_subjects']) for k in ('dev_train', 'dev_eval')}
    train, test = groups.values()
    assert len(train) == 16 and len(test) == 15 and not train & test
    data = {k: defaultdict(list) for k in groups}
    seen = set()
    for r in doc['records']:
        i, u, k = r['record_id'], r['subject_id'], r['role']
        assert i.isdigit() and i not in seen and u in groups[k]
        assert u == ('SUBJ_201_202' if i in ('201', '202') else 'SUBJ_' + i)
        seen.add(i)
        files = []
        for ext in ('dat', 'hea'):
            rel = r['rel_' + ext]
            assert rel == f'datasets/r007_raw/mitdb/{i}.{ext}'
            b = (root / rel).read_bytes()
            assert sha(b) == r[ext + '_sha256']
            files.append(b)
        raw, header = files
        h = [line.split() for line in header.decode('ascii').splitlines()[:3]]
        assert h[0][:4] == [i, '2', '360', '650000']
        x = unpack212(raw)
        assert x.shape == (650000, 2) and pack212(x) == raw
        for j, row in enumerate(h[1:]):
            assert row[:2] == [i + '.dat', '212']
            assert int(row[5]) == x[0, j] and (int(x[:, j].sum()) - int(row[6])) % 65536 == 0
        data[k][u].append((int(i), x[21600:67681].copy()))
    assert all(set(data[k]) == groups[k] for k in groups)
    assert len(seen) == doc['n_dev_records']
    return data, sha(manifest), len(seen)


def frame(payload, mode, layer, capacity, count=None, extra=0):
    """Loop back the actual frames. CRC covers header prefix and padded body."""
    n = count or ((len(payload) + capacity - 1) // capacity)
    assert 0 <= extra < n and capacity + int(extra > 0) <= 976
    assert 0 < len(payload) <= n * capacity + extra
    packets = []
    for i in range(n):
        size = capacity + (i < extra)
        start = i * capacity + min(i, extra)
        part = payload[start:start + size]
        body = part.ljust(size, b'\0')
        fields = (b'R07F', mode, layer, i, len(part))
        crc = zlib.crc32(HEAD.pack(*fields, 0)[:12] + body)
        packets.append(HEAD.pack(*fields, crc) + body)
    recovered = bytearray()
    for i, pkt in enumerate(packets):
        magic, md, ly, seq, size, check = HEAD.unpack_from(pkt)
        assert (magic, md, ly, seq) == (b'R07F', mode, layer, i)
        assert zlib.crc32(pkt[:12] + pkt[16:]) == check
        assert size <= len(pkt) - 16 and not any(pkt[16 + size:])
        recovered.extend(pkt[16:16 + size])
    assert recovered == payload
    return bytes(recovered), sum(map(len, packets))


def interp(a):
    m = np.arange(1, 4)
    return np.rint((a[:-1, :, None] * (4 - m) + a[1:, :, None] * m) / 4).astype(int)


def missing(x):
    return x[:-1].reshape(-1, 4, 2)[:, 1:].transpose(0, 2, 1)


def encode(x, budget=None):
    a = x[::4]
    res = missing(x) - interp(a)
    st = np.clip(np.rint(res / 2), -2, 2).astype(int)
    flags = np.packbits((st != 0).ravel()).tobytes()
    anchor = pack212(a)
    if budget is None:
        assert (len(anchor), len(flags)) == (34563, 8640)
        block, wb = frame(META + anchor, 1, 0, 976, 36)
        bits, we = frame(flags, 1, 1, 960, 9)
        assert block.startswith(META) and (wb, we) == (35712, 8784)
        ax, wire = block[len(META):], wb + we
    else:
        # Mode 2 uses the shared frozen quantizer and bin definitions.
        block, wire = frame(anchor + flags, 2, 2, budget - 16, 1)
        ax, bits = block[:273], block[273:]
        assert len(bits) == 68
    rx = unpack212(ax)
    w = np.unpackbits(np.frombuffer(bits, 'u1'), count=res.size).reshape(-1, 3) @ [4, 2, 1]
    assert np.array_equal(rx, a) and np.array_equal(w, FLAGS[(st.reshape(-1, 3) + 2) @ [25, 5, 1]])
    return rx, w, wire


def features(a):
    d = np.diff(a, axis=0)
    pad = np.pad(d, ((1, 1), (0, 0)), mode='edge')
    u, v, z = [np.searchsorted(cut, val, side='right') for cut, val in
               zip(CUTS, (d, pad[2:] - pad[:-2], d[:, ::-1]))]
    c = ((5 * u + v) * 5 + z).ravel()
    taps = np.pad(a, ((2, 2), (0, 0)), mode='edge')
    lags = np.stack([taps[t:t + len(d)] for t in range(6)], axis=-1)
    lags = lags - a[:-1, :, None]
    design = np.concatenate((np.ones((*d.shape, 1)), lags, lags[:, ::-1]), axis=-1)
    return c, design.reshape(-1, 13)


def train_model(train):
    counts = np.zeros((225, 125))
    xx, xy = np.zeros((13, 13)), np.zeros((13, 3))
    for records in train.values():
        for _, x in records:
            a = x[::4]
            c, design = features(a)
            r = (missing(x) - interp(a)).reshape(-1, 3)
            code = (np.clip(np.rint(r / 2), -2, 2).astype(int) + 2) @ [25, 5, 1]
            np.add.at(counts, (c, code), 1 / len(records))
            xx += design.T @ design / len(records)
            xy += design.T @ r / len(records)
    levels = np.zeros(4, int)
    post = np.empty_like(counts)
    for c in range(225):
        for level, width in enumerate((1, 5, 25, 225)):
            start = c // width * width
            freq = counts[start:start + width].sum(0)
            if freq.sum() >= 125:
                break
        levels[level] += 1
        post[c] = (freq + ALPHA) / (freq.sum() + ALPHA * 125)
    return post, np.linalg.pinv(xx) @ xy, levels.tolist()


def toy():
    # Equiprobable zero / nonzero message. Distortion in state units here only.
    p = np.array([[0, 0, 1, 0, 0], [.05, .36, 0, .54, .05]])
    diff = abs(V[:, None] - V) / 2
    out = {}
    for name, d, expected in [('mse', diff**2, [1.2838, 1.2676]),
                              ('risk', diff > 1, [.17095, .24190])]:
        vals = [p.mean(0) @ d @ p.mean(0), np.trace(p @ d @ p.T) / 2]
        assert np.allclose(vals, expected, atol=1e-12, rtol=0)
        out[name] = vals
    return out


def marginal(joint):
    return (joint @ ONE.reshape(125, 15)).reshape(*joint.shape[:-1], 3, 5)


def kernel_loss(p, q, d):
    return ((p @ d) * q).sum(-1)


def transport(post, mass, pw, d):
    # Full 8 x 125 transport, with one redundant column equation removed.
    eq = csr_matrix(np.vstack([np.repeat(np.eye(8), 125, axis=1),
                               np.tile(np.eye(125)[:-1], (1, 8))]))
    cost = (pw @ d).reshape(225, 8, 15) @ ONE.reshape(125, 15).T / 3
    pi = np.empty_like(cost)
    for c in range(225):
        result = linprog(cost[c].ravel(), A_eq=eq, b_eq=np.r_[mass[c], post[c, :-1]],
                         bounds=(0, None), method='highs',
                         options={'primal_feasibility_tolerance': 1e-10,
                                  'dual_feasibility_tolerance': 1e-10})
        assert result.success
        pi[c] = np.maximum(0, result.x.reshape(8, 125))
    err = max(abs(pi.sum(1) - post).max(), abs(pi.sum(2) - mass).max())
    assert err < 1e-9
    return pi / mass[:, :, None], err


def min_tol(p, tau):
    actions = np.arange(-4, 5)
    delta = abs(V[:, None] - actions)
    cov = p @ (delta <= tau).astype(float)
    mse = p @ (delta**2)
    return actions[np.argmin(np.where(cov >= cov.max(-1, keepdims=True) - 1e-13, mse, np.inf), -1)]


def build(post):
    un = post[:, None] * (FLAGS == np.arange(8)[:, None])
    mass = un.sum(-1)
    assert np.all(mass > 0)
    cond = un / mass[..., None]
    p, pw = marginal(post), marginal(cond)
    assert np.allclose((mass[..., None, None] * pw).sum(1), p)
    out = dict(post=post, cond=cond, p=p, pw=pw, mass=mass)
    dist = abs(V[:, None] - V)
    checks = {}
    for t in TAU:
        d = (dist > t).astype(float)
        delta = pw - p[:, None]
        g = (mass[..., None] * kernel_loss(delta, delta, d)).sum(1)
        g[abs(g) < 1e-14] = 0
        ot, err = transport(post, mass, pw, d)
        if not d.any():  # choose the posterior coupling among tied optima
            ot = cond
        pom = marginal(ot)
        gate = np.where((g <= 0)[:, None, :, None], pw, p[:, None])
        for q in (pom, gate):
            assert np.max(abs((q * mass[..., None, None]).sum(1) - p)) < 1e-9
        base = kernel_loss(p, p, d)
        enh, safe, opt = [(mass[..., None] * kernel_loss(pw, q, d)).sum(1)
                          for q in (pw, gate, pom)]
        gap = np.max(abs(enh - base - g))
        assert gap < 1e-12 and np.allclose(safe - base, np.minimum(0, g))
        assert np.max((opt - np.minimum(base, enh)).mean(1)) < 1e-9
        out[t] = dict(g=g, ot=ot, bayes=min_tol(p, t), bayes_w=min_tol(pw, t))
        proj = np.eye(5) - np.ones((5, 5)) / 5
        checks[t] = dict(max_G_identity_error=gap, max_LP_margin_error=err,
                         positive_cells=int((g > 0).sum()), min_G=g.min(), max_G=g.max(),
                         centered_D_eigenvalues=np.linalg.eigvalsh(proj @ d @ proj).tolist())
        print('frozen', t, checks[t], flush=True)
    return out, checks


Z = ct.CDLL('libzstd.so.1')
Z.ZSTD_compress.restype = Z.ZSTD_decompress.restype = ct.c_size_t
Z.ZSTD_compress.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_char_p, ct.c_size_t, ct.c_int]
Z.ZSTD_decompress.argtypes = Z.ZSTD_compress.argtypes[:-1]


def zstd(data, length=None):
    size = length or (len(data) * 2 + 1024)
    buf = ct.create_string_buffer(size)
    n = (Z.ZSTD_compress(buf, size, data, len(data), 9) if length is None
         else Z.ZSTD_decompress(buf, size, data, len(data)))
    assert n <= size and (length is None or n == length)
    return buf.raw[:n]


def dpcm_payload(x, q):
    y = np.rint((x - 1024) / q).astype(np.int32)
    d = np.diff(y, n=2, axis=0, prepend=np.zeros((2, 2), dtype=int))
    zz = (d << 1) ^ (d >> 31)
    assert zz.max() <= 65535
    # Try both interleaving orders, byte planes and a short-symbol escape code.
    choices = []
    for order, a in enumerate((zz, zz.T)):
        f = a.ravel()
        esc = f >= 255
        stream = np.minimum(f, 255).astype('u1').tobytes() + f[esc].astype('<u2').tobytes()
        for kind, raw in enumerate((stream, f.astype('<u2').view('u1').reshape(-1, 2).T.tobytes())):
            compressed = zstd(raw)
            choices.append(struct.pack('<HBBI', q, order, kind, len(raw)) + compressed)
    return min(choices, key=len)


def dpcm_read(body, shape):
    q, order, kind, length = struct.unpack_from('<HBBI', body)
    raw = zstd(body[8:], length)
    if kind == 0:
        n = int(np.prod(shape))
        f = np.frombuffer(raw[:n], 'u1').astype(int)
        f[f == 255] = np.frombuffer(raw[n:], '<u2')
    else:
        f = np.frombuffer(raw, 'u1').reshape(2, -1).T.copy().view('<u2').astype(int)
    zz = f.reshape(shape[::-1]).T if order else f.reshape(shape)
    rec = np.cumsum(np.cumsum((zz >> 1) ^ -(zz & 1), axis=0), axis=0)
    return 1024 + q * rec


def packet_sizes(budget):
    # Spread residual capacity across packets. Each payload is at most 976 bytes.
    n = (budget + 991) // 992
    cap = budget // n - 16
    return n, cap, budget - n * (cap + 16)


def select_q(x, budget, reserve=0):
    n, cap, rem = packet_sizes(budget)
    for q in range(1, 4097):
        payload = dpcm_payload(x, q)
        if len(payload) <= n * cap + rem - reserve:
            return q, payload
    raise RuntimeError('DPCM budget infeasible')


def direct(x, budget, fixed=None):
    q, payload = select_q(x, budget) if fixed is None else (fixed, dpcm_payload(x, fixed))
    n, cap, rem = packet_sizes(budget)
    # Charge every byte, including unused capacity in the last frames.
    block, wire = frame(payload, 3, 0, cap, n, extra=rem)
    rec = dpcm_read(block, x.shape)
    assert wire == budget and np.array_equal(rec, 1024 + q * np.rint((x - 1024) / q))
    return rec, dict(q=int(q), compressed=len(payload), packets=n, padding=wire-16*n-len(payload))


def draw(table, idx, u):
    # Chunk joint inverse CDF sampling to cap peak memory.
    if not isinstance(idx, tuple):
        idx = (idx,)
    out = np.empty(len(u), int)
    for k in range(0, len(out), 4096):
        j = slice(k, k + 4096)
        cum = np.cumsum(table[tuple(a[j] for a in idx)], axis=-1)
        cum[:, -1] = 1
        out[j] = (u[j, None] >= cum).sum(1)
    return STATES[out]


def key(name, t=0):
    return name, t


def fixed_predictions(a, design, coef):
    cs = CubicSpline(np.arange(len(a)) * 4, a, axis=0)
    sp = missing(cs(np.arange(4 * (len(a) - 1) + 1))) - interp(a)
    return {key(LIN): np.zeros_like(sp.reshape(-1, 3)), key(SPL): sp.reshape(-1, 3),
            key(WIEN): design @ coef}


def sampled(model, c, w, u, micro=False):
    base = draw(model['post'], c, u)
    enh = draw(model['cond'], (c, w), u)
    yield key(BASE), base, base
    yield key(ENH), base, enh
    if not micro:
        yield key(MMSE), model['p'][c] @ V, model['pw'][c, w] @ V
    for t in TAU:
        h = model[t]
        if not micro:
            yield key(GATE, t), base, np.where(h['g'][c] > 0, base, enh)
        yield key(OT, t), base, draw(h['ot'], (c, w), u) if t != 8 else enh
        yield key(BAYES, t), h['bayes'][c], h['bayes_w'][c, w]


LOSSES = ['mse', 'r2', 'r4', 'r8']
METRICS = LOSSES + ['nmse', 'q95', 'q99', 'tv', 'tv_round']
MISSING = ['miss_' + k for k in LOSSES]


def loss(e):
    return np.stack([np.square(e, dtype=float)] + [abs(e) > t for t in TAU], axis=-1)


def assemble(a, r):
    x = np.empty((4 * len(a) - 3, 2), dtype=float)
    x[::4] = a
    x[:-1].reshape(-1, 4, 2)[:, 1:] = (interp(a) + r.reshape(-1, 2, 3)).transpose(0, 2, 1)
    return x


def exact_tables(m):
    # Per-context, per-coordinate risks before/after message, integrated over W.
    p, pw, mw = m['p'], m['pw'], m['mass'][:, :, None, None]
    dist = loss(V[:, None] - V)
    def ps(src, pred):
        return np.stack([kernel_loss(src, pred, d) for d in np.moveaxis(dist, -1, 0)], -1)

    def det(src, pred):
        return (src[..., None] * loss(V - pred[..., None])).sum(-2)

    def mix(values):
        return (mw * values).sum(1)

    base, enh = ps(p, p), mix(ps(pw, pw))
    tabs = {key(BASE): (base, base), key(ENH): (base, enh),
            key(MMSE): (det(p, p @ V), mix(det(pw, pw @ V)))}
    for i, t in enumerate(TAU, 1):
        h = m[t]
        tabs[key(GATE, t)] = base, np.where(h['g'][..., None] <= 0, enh, base)
        tabs[key(OT, t)] = base, mix(ps(pw, marginal(h['ot'])))
        tabs[key(BAYES, t)] = det(p, h['bayes']), mix(det(pw, h['bayes_w']))
        assert np.allclose(enh[..., i] - base[..., i], h['g'])
    return tabs


def exact_record(c, m, tabs, fixed, a, pilot, validation, log):
    p = m['p'][c]
    frac = c.size * 3 / (len(a) * 8 - 6)
    stats = {}
    diag = {}
    for k, (b, e) in tabs.items():
        stats[k] = np.array([v[c].mean((0, 1)) for v in (b, e)])
    for k, y in fixed.items():
        val = (p[..., None] * loss(V - y[..., None])).sum(-2).mean((0, 1))
        stats[k] = np.stack([val, val])
    for t in TAU:
        mask = m[t]['g'][c] > 0
        diag[t] = {'coverage': mask.mean()}
        if mask.any():
            diag[t]['mean_G_positive'] = m[t]['g'][c][mask].mean()
            for k in (key(BASE), key(ENH), key(GATE, t), key(OT, t)):
                v = tabs[k][1][c][mask].mean(0)
                diag[t][k[0]] = dict(zip(LOSSES, v))
    output = {k: np.column_stack([v * frac, v]) for k, v in stats.items()}
    # A frozen rate decision on an independent draw makes the quantizer separable.
    possible = interp(a).reshape(-1, 3, 1) + V
    for budget in BUDGETS:
        q, _ = select_q(pilot, budget, reserve=1024)
        checks = [direct(z, budget, fixed=q)[1] for z in validation]
        info = checks[0]
        info['all_draws_compressed'] = [item['compressed'] for item in checks]
        log.append(dict(track='A', budget=budget, **info))
        def dist(x):
            return loss(1024 + np.rint((x - 1024) / q) * q - x)
        miss = (dist(possible) * p[..., None]).sum(-2).mean((0, 1))
        full = frac * miss + (1 - frac) * dist(a).mean((0, 1))
        output[key(TRAD, budget)] = np.tile(np.r_[full, miss], (2, 1))
    return output, diag


def hist(values):
    v = values.ravel()
    ok = v == np.rint(v)
    return np.bincount(v[ok].astype(int) + 8192, minlength=16384) / v.size


def tv(ref, estimate):
    # Reference is integer-valued. Noninteger predicted atoms have zero overlap.
    return max(0., 1 - np.minimum(ref, estimate).sum())


def errors(r, y, anchor_errors):
    e = (y - r).ravel()
    miss = loss(e).mean(0)
    full = np.r_[e, anchor_errors.ravel()]
    return loss(full).mean(0), miss, np.abs(full), hist(y), hist(np.rint(y))


def rate_metrics(r, y0, y1, anchors, var, rates=RATES):
    """Pool per-point laws over the packet channel before TV and quantiles."""
    h = hist(r)
    b = errors(r, y0, anchors)
    e = b if y0 is y1 else errors(r, y1, anchors)
    # An exact 4-trajectory stratification at each packet for all quarter rates.
    weight = np.rint(np.array(rates) * 4).astype(int)
    if b is e:
        quant = np.tile(np.quantile(b[2], [.95, .99], method='inverted_cdf'), (len(rates), 1))
    else:
        values = np.r_[b[2], e[2]]
        order = np.argsort(values)
        sorted_err = values[order]
        ne = np.cumsum(order >= len(b[2]))
        nb = np.arange(1, len(values)+1) - ne
        targets = np.ceil(4 * len(b[2]) * np.array([.95, .99])).astype(int)
        quant = [sorted_err[np.searchsorted((4 - w)*nb + w*ne, targets)] for w in weight]
    for s, qs in zip(rates, quant):
        full, miss, pred, rounded = [(1-s)*b[j] + s*e[j] for j in (0, 1, 3, 4)]
        yield dict(zip(METRICS + MISSING, [*full, full[0]/var, *qs, tv(h, pred),
                                           tv(h, rounded), *miss]))


def raw_diag(m, c, r, draws):
    result = {}
    for j, t in enumerate(TAU, 1):
        mask = m[t]['g'][c] > 0
        result[t] = {'coverage': mask.mean()}
        if not mask.any():
            continue
        a = r[mask]
        ref = hist(a)
        for k in (key(BASE), key(ENH), key(GATE, t), key(OT, t), key(BAYES, t)):
            pred = draws[k][1][mask]
            result[t][k[0]] = dict(zip(LOSSES, loss(pred - a).mean(0)), tv=tv(ref, hist(pred)))
    return result


def integration_check(m, c, w, r):
    """Supplementary check with actual W, integrating only decoder randomness."""
    mask = m[4]['g'][c] > 0
    p = m['p'][c][mask]
    pw = m['pw'][c, w][mask]
    result = {}
    for name, x in [('raw', r), ('quantized', 2 * np.clip(np.rint(r/2), -2, 2))]:
        costs = loss(x[mask, None] - V)
        base, enh = [(q[..., None] * costs).sum(1).mean(0) for q in (p, pw)]
        result[name] = dict(risk_increase=enh[2]-base[2], relative_mse_drop=1-enh[0]/base[0])
    return result


def sample_map(m, c, w, rng, micro=False):
    return {k: (b, e) for k, b, e in sampled(m, c, w, rng.random(len(c)), micro)}


def micro_eval(x, model, i, log):
    rows = {}
    # Both schemes scored on 360 samples/lead. The extra right anchor is billed.
    z = x[:360]
    var = z.var(0).mean()
    for budget in MICRO:
        a, w, wire = encode(x[:361], budget)
        assert wire == budget
        c, _ = features(a)
        r = (missing(x[:361]) - interp(a)).reshape(-1, 3)
        c, w, r = np.tile(c, 128), np.tile(w, 128), np.tile(r, (128, 1))
        d = sample_map(model, c, w, np.random.default_rng([SEED, i, 8]), True)
        for k, (_, y) in d.items():
            if k[0] != BASE:
                rows[budget, k] = next(rate_metrics(r, y, y, np.zeros((128, 90, 2)), var, [1]))
        rec, info = direct(z, budget)
        log.append(dict(track='micro', budget=budget, **info))
        est = missing(np.vstack([rec, x[360]])) - interp(a)
        # Last anchor is excluded from both the error and the DPCM score.
        rows[budget, key(TRAD)] = next(rate_metrics(r[:180], est.reshape(-1, 3),
                                        est.reshape(-1, 3), rec[::4] - z[::4], var, [1]))
    return rows


def run_record(i, x, m, coef, tabs, archive):
    a, w, wire = encode(x)
    c, design = features(a)
    fixed = fixed_predictions(a, design, coef)
    raw = (missing(x) - interp(a)).reshape(-1, 3)
    log = []
    rng = np.random.default_rng([SEED, i, 0])
    pilot = assemble(a, draw(m['post'], c, rng.random(len(c))))
    cc, ww = np.tile(c, DRAWS), np.tile(w, DRAWS)
    simulated = draw(m['post'], cc, rng.random(len(cc)))
    validation = [assemble(a, z) for z in np.split(simulated, DRAWS)]
    aw = (simulated != 0) @ [4, 2, 1]
    exact, diag_a = exact_record(c, m, tabs, fixed, a, pilot, validation, log)
    mc = {}
    for k, b, e in sampled(m, cc, aw, np.random.default_rng([SEED, i, 1]).random(len(cc))):
        mc[k] = np.stack([loss(y-simulated).mean((0, 1)) for y in (b, e)])
    for k, y in fixed.items():
        val = loss(np.tile(y, (DRAWS, 1))-simulated).mean((0, 1))
        mc[k] = np.stack([val, val])
    for item in log:
        q = item['q']
        truth = np.tile(interp(a).reshape(-1, 3), (DRAWS, 1)) + simulated
        val = loss(1024 + q * np.rint((truth - 1024) / q) - truth).mean((0, 1))
        mc[key(TRAD, item['budget'])] = np.stack([val, val])
    metrics = {}
    for k, vals in exact.items():
        for s in RATES:
            v = (1 - s)*vals[0] + s*vals[1]
            metrics['A', k, s] = dict(zip(LOSSES + MISSING, v))
    rng = np.random.default_rng([SEED, i, 2])
    draws = sample_map(m, cc, ww, rng)
    truth = np.tile(raw, (DRAWS, 1))
    diag_b = raw_diag(m, cc, truth, draws)
    # Restricted archive: first common-random-number replicate, no absolute ADC.
    out = np.column_stack([np.full(len(c), i), np.arange(len(c)), c, w, raw,
                           draws[key(BASE)][1][:len(c)], draws[key(ENH)][1][:len(c)],
                           draws[key(OT, 4)][1][:len(c)], simulated[:len(c)]])
    np.savetxt(archive, out, delimiter=',', fmt='%d')
    var = x.var(0).mean()
    for k, y in fixed.items():
        draws[k] = (y, y)
    anchor = np.zeros((DRAWS, *a.shape))
    for k, (b, e) in draws.items():
        target, zeros = (raw, anchor[0]) if k in fixed else (truth, anchor)
        for s, row in zip(RATES, rate_metrics(target, b, e, zeros, var)):
            metrics['B', k, s] = row
    for budget in BUDGETS:
        rec, info = direct(x, budget)
        log.append(dict(track='B', budget=budget, **info))
        y = (missing(rec) - interp(a)).reshape(-1, 3)
        row = next(rate_metrics(raw, y, y, rec[::4] - a, var, [1]))
        for s in RATES:
            metrics['B', key(TRAD, budget), s] = row
    micro = micro_eval(x, m, i, log)
    assert wire == BUDGETS[0]
    _, extra = frame(bytes(6592), 1, 3, 941, 7, extra=5)
    assert wire + extra == BUDGETS[1]
    return metrics, {'A': diag_a, 'B': diag_b}, micro, mc, log, integration_check(m, c, w, raw)


def average(items):
    if isinstance(items[0], dict):
        assert all(v.keys() == items[0].keys() for v in items)
        return {k: average([v[k] for v in items]) for k in items[0]}
    return np.mean(items, axis=0)


def resampling():
    counts = np.random.default_rng(SEED).integers(0, 15, (20000, 15))
    weights = np.zeros((20000, 15))
    np.add.at(weights, (np.arange(20000)[:, None], counts), 1/15)

    def boot(values):
        v = np.array(values)
        assert v.shape == (15,) and np.all(np.isfinite(v))
        samples = weights @ v
        lo, strict = np.quantile(samples, [.05, .00625])
        return dict(mean=v.mean(), se=samples.std(ddof=1), lcb95=lo, lcb99_375=strict,
                    positive=int((v > 0).sum()), negative=int((v < 0).sum()))
    return boot


def diagnostic(diags, boot):
    out = {}
    for track in ('A', 'B'):
        out[track] = {}
        for t in TAU:
            d = [a[track][t] for a in diags]
            item = dict(coverage=boot([a['coverage'] for a in d]))
            out[track][t] = item
            if not all(a['coverage'] > 0 for a in d):
                item['conditional'] = None
                continue
            if track == 'A':
                item['predicted_G'] = boot([a['mean_G_positive'] for a in d])
            def values(k, col):
                return np.array([a[k][col] for a in d])
            risk = 'r' + str(t)
            all_k = (BASE, ENH, GATE, OT) + ((BAYES,) if track == 'B' else ())
            item['conditional'] = {k: {col: boot(values(k, col)) for col in d[0][k]} for k in all_k}
            dr = values(ENH, risk) - values(BASE, risk)
            dm = 1 - values(ENH, 'mse') / values(BASE, 'mse')
            item.update(risk_increase=boot(dr), relative_mse_drop=boot(dm),
                        joint_direction=int(((dr > 0) & (dm > 0)).sum()))
            for k in (GATE, OT):
                item[k + '_minus_base_risk'] = boot(values(k, risk) - values(BASE, risk))
                item['enh_minus_' + k + '_risk'] = boot(values(ENH, risk) - values(k, risk))
            if track == 'A':
                assert abs(item['predicted_G']['mean'] - dr.mean()) < 1e-10
            for bound in ('lcb95', 'lcb99_375'):
                item['conditions_i_ii_' + bound] = bool(item['coverage']['mean'] >= .05 and
                    item['risk_increase'][bound] > .005 and item['relative_mse_drop'][bound] > .002
                    and item['joint_direction'] >= 12)
    return out


def info(k):
    name, arg = k
    wire = (arg if name == TRAD else 35712 if name in (BASE, LIN, SPL, WIEN) else 44496)
    return dict(method=name, tau=arg if name != TRAD and arg else '', wire_bytes=wire,
                wire_bytes_padded_400=51200 if wire == 44496 and name != TRAD else '')


def label(k):
    return k[0] + (f'_{k[1]}' if k[1] else '')


def save_csv(path, rows):
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: format(x, '.10g') if isinstance(x, (float, np.floating)) else x
                             for k, x in r.items()})


def reports(dest, subjects, metrics, diags, mc, boot):
    subject_rows, curves = [], []
    checks, comparisons = {}, {}
    def vector(track, k, s, col):
        return np.array([v[track, k, s][col] for v in metrics])
    for idx in metrics[0]:
        track, k, s = idx
        ident = dict(track=track, **info(k), s=s)
        row = ident.copy()
        for u, v, diag in zip(subjects, metrics, diags):
            sub = dict(subject=u, **ident, **v[idx])
            if s == 1 and k in (key(BASE), key(ENH), key(OT, 4), key(GATE, 4), key(BAYES, 4)):
                part = diag[track][4]
                sub['G4_positive_coverage'] = part['coverage']
                sub.update({'G4_' + f: val for f, val in part.get(k[0], {}).items()})
            subject_rows.append(sub)
        for col in metrics[0][idx]:
            stats = boot(vector(*idx, col))
            for stat, value in stats.items():
                row[col if stat == 'mean' else col + '_' + stat] = value
        curves.append(row)
        if track == 'A' and s in (0, 1):
            mcmean = average([item[k][int(s)] for item in mc])
            checks[label(k) + '_s' + str(s)] = dict(zip(LOSSES, mcmean))
            checks[label(k) + '_s' + str(s)]['mc_minus_exact'] = dict(zip(
                LOSSES, mcmean - [row['miss_' + f] for f in LOSSES]))
        if s == 1 and k != key(ENH):
            comparisons[track + '_' + label(k) + '_minus_Enh'] = {
                f: boot(vector(track, k, s, f) - vector(track, key(ENH), s, f))
                for f in metrics[0][idx]}
    for k in (key(BAYES, 4), key(TRAD, 44496), key(TRAD, 51200), key(ENH), key(GATE, 4)):
        comparisons['B_' + label(k) + '_minus_OT4'] = {
            f: boot(vector('B', k, 1, f) - vector('B', key(OT, 4), 1, f)) for f in METRICS + MISSING}
    save_csv(dest / 'per_subject_metrics.csv', subject_rows)
    save_csv(dest / 'channel_rate_curve.csv', curves)
    return comparisons, checks


def micro_report(dest, subjects, micro, logs, boot):
    rows, tests = [], {}
    for budget, k in micro[0]:
        ident = dict(method=k[0], tau=k[1] or '', wire_bytes=budget)
        for u, v in zip(subjects, micro):
            row = dict(subject=u, **ident, **v[budget, k])
            if k[0] == TRAD:
                row['q'] = average([a['q'] for a in logs[u] if a['track'] == 'micro' and
                                    a['budget'] == budget])
            rows.append(row)
        avg = average([v[budget, k] for v in micro])
        entry = dict(subject='MEAN', **ident, **avg)
        if k[0] != TRAD:
            result = {}
            for f in METRICS:
                trad = np.array([v[budget, key(TRAD)][f] for v in micro])
                cand = np.array([v[budget, k][f] for v in micro])
                result[f] = boot(trad - cand)
                if f in ('nmse', 'r4'):
                    result[f]['recovery_direct'] = 1 - trad.mean()
                    result[f]['recovery_candidate'] = 1 - cand.mean()
                    for bound in ('lcb95', 'lcb99_375'):
                        result[f]['veto_' + bound] = bool(1 - trad.mean() >= .99*(1 - cand.mean())
                                                         and result[f][bound] <= 0)
                    entry.update({f + '_adv_' + a: b for a, b in result[f].items()})
            tests.setdefault(label(k), {})[budget] = result
        rows.append(entry)
    save_csv(dest / 'micro_payload_veto.csv', rows)
    counts = {name: {f + '_' + b: sum(r[f]['veto_' + b] for r in obj.values())
                     for f in ('nmse', 'r4') for b in ('lcb95', 'lcb99_375')}
              for name, obj in tests.items()}
    return dict(veto_point_counts=counts, paired_direct_minus_candidate=tests)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--local-dir', required=True, type=Path)
    root = parser.parse_args().local_dir
    if not __debug__ or not sys.dont_write_bytecode:
        raise RuntimeError('Run with -B and assertions enabled')
    dest = Path(__file__).resolve().parents[1] / 'results'
    dest.mkdir(exist_ok=True)
    private = root / 'raw_outputs/R007_raw_csv_archive'
    private.mkdir(parents=True, exist_ok=True)
    data, manifest_sha, n = load_dev(root)
    post, coef, levels = train_model(data['dev_train'])
    model, checks = build(post)
    tabs = exact_tables(model)
    subjects, metrics, diags, micros, mcs, logs = [], [], [], [], [], {}
    integrated = []
    archive = private / 'exp1_paired_intervals.csv'
    with archive.open('w', encoding='ascii') as f:
        f.write('record,interval_lead_index,context,w,r1,r2,r3,b1,b2,b3,e1,e2,e3,ot1,ot2,ot3,a1,a2,a3\n')
        for u, records in data['dev_eval'].items():
            print('evaluating', u, flush=True)
            parts = [run_record(i, x, model, coef, tabs, f) for i, x in records]
            subjects.append(u)
            for j, collection in enumerate((metrics, diags, micros, mcs)):
                collection.append(average([p[j] for p in parts]))
            logs[u] = [item for p in parts for item in p[4]]
            integrated.append(average([p[5] for p in parts]))
    boot = resampling()
    pairs, validation = reports(dest, subjects, metrics, diags, mcs, boot)
    mechanism = diagnostic(diags, boot)
    veto = micro_report(dest, subjects, micros, logs, boot)
    verification = {domain: {k: boot([v[domain][k] for v in integrated])
                              for k in integrated[0][domain]} for domain in integrated[0]}
    decision = dict(track_B_primary_i_ii=mechanism['B'][4]['conditions_i_ii_lcb95'],
                    ot4_beats_enh_lcb95=bool(pairs['B_PS_Enh_minus_OT4']['r4']['lcb95'] > 0),
                    ot4_micro_veto=veto['veto_point_counts'][label(key(OT, 4))]['nmse_lcb95'] >= 3)
    results = dict(experiment='R007-EXP1', split='dev_only', gpu_hours=0.0,
        versions=dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                      libzstd=Z.ZSTD_versionNumber()),
        train_subjects=16, eval_subjects=15, verified_records=n, manifest_sha256=manifest_sha,
        verified=['sha256_dat_hea', 'length', 'initial', 'checksum_mod65536', 'repack212', 'CRC32'],
        seed=SEED, boot_draws=20000, signal_draws=DRAWS, micro_draws=128, rates=RATES,
        adc_thresholds=TAU, primary=4, delta_adc=2, cuts=CUTS, alpha=ALPHA,
        hierarchy_bins_per_level=levels, post_sha256=sha(post.astype('<f8').tobytes()),
        wiener_sha256=sha(coef.astype('<f8').tobytes()),
        toy_state_units=toy(), geometry=checks, mechanism=mechanism, decision=decision,
        supplementary_fixed_real_W_G4_positive=verification,
        wire=dict(base=35712, anchor=34563, metadata=len(META), enhancement=8784,
                  bits_bytes=8640, main=44496, padded=51200, micro=MICRO, dpcm=logs),
        paired=pairs, track_A_MC_missing=validation, micro=veto,
        archive=dict(name=archive.name, bytes=archive.stat().st_size, sha256=sha(archive.read_bytes())),
        script_sha256=sha(Path(__file__).read_bytes()),
        table_sha256={f.name: sha(f.read_bytes()) for f in dest.glob('*.csv')})
    (dest / 'dev_summary.json').write_text(json.dumps(results, ensure_ascii=False, allow_nan=False,
                indent=2, default=lambda a: a.item()) + '\n', encoding='utf8')
    for p in dest.iterdir():
        assert p.is_file() and p.stat().st_size < 1000000
    print('G4+ risk', mechanism['B'][4]['risk_increase'], 'MSE', mechanism['B'][4]['relative_mse_drop'])
    print('micro', veto['veto_point_counts'], flush=True)


if __name__ == '__main__':
    main()

