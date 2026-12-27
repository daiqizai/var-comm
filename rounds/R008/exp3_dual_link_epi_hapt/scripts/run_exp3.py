"""R008-EXP3. Linux CPU, dev manifest only. See README_zh.md."""
import argparse
import csv
import ctypes as ct
import hashlib
import io
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import struct
import subprocess
import sys
import zlib
from functools import lru_cache

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
import scipy
from scipy.fft import dct, idct
from scipy.optimize import linprog, brentq

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
SEED, N, T = 20261228, 8192, 1365
BUDGETS = (2080, 512, 1024, 4096, 256, 960)
MAIN, NEST = np.array([.09, .11, .80]), np.array([.2, 0, .8])
RHO = (.25, .4, .5, .6, .75)
SHA = "295c3ceade285c9b177b1890c7dd8921883b32591e483f126612045fad3f5817"
A = "Adaptive_PaidCSI_PredTransform"
DUP = "Fixed_Duplicate_ClosedLoopDPCM_Zstd"
OE = "Fixed_OddEven_Subsample_Wiener"
SPL = "Fixed_MSB_Shared_LSB_Split_DPCM"
MD = "Fixed_Vaishampayan_MDSQ_Zstd"
RS = "Fixed_CrossLink_SystematicRS"
LP = "Fixed_TimeSharing_LowerEnvelope"
MICRO = "Fixed_Segmented_DCT"
FREE = "Oracle_FreeCSI"
SCALAR = "Adaptive_PaidCSI_ScalarOnly"
SHUF = "Adaptive_PaidCSI_Shuffled"
ERRORS = (.05, .10, .20, .50)
NOISE = "Adaptive_PaidCSI_Noisy_"
HEADER = struct.Struct("<4sBBHII")
assert HEADER.size == 16


def sha(b):
    return hashlib.sha256(b).hexdigest()


def save(name, rows):
    f = io.StringIO()
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    write(name, f.getvalue())


def write(name, data):
    assert len(data.encode()) < 1000000
    (OUT / name).write_text(data, encoding="utf-8")


def packets(C, legacy=False):
    return 1 if legacy else {2080: 2, 4096: 4}.get(C, 1)


def net(C, paid, legacy=False):
    return C - 16 * (paid + packets(C, legacy))


def frame(mode, link, idx, meta, data):
    head = struct.pack("<4sBBHI", b"R08F", mode, link, idx, meta)
    return HEADER.pack(b"R08F", mode, link, idx, meta, zlib.crc32(head + data)) + data


def parse(b, link, idx):
    magic, mode, layer, index, meta, crc = HEADER.unpack_from(b)
    assert magic == b"R08F" and layer == link and idx == index
    assert crc == zlib.crc32(b[:12] + b[16:])
    return mode, meta, b[16:]


def send(C, streams, mode, pred=0, legacy=False):
    # Even a silent data link has paid for its probe and feedback.
    p = net(C, bool(pred), legacy)
    count = packets(C, legacy)
    wire = {}
    for link in (1, 2):
        cost = 0
        if pred:
            control = frame(255, link, 0, pred, b"")
            probe, feedback = control[:8], control[8:]
            assert parse(probe + feedback, link, 0) == (255, pred, b"")
            cost += len(control)
        if link not in streams:
            continue
        data = streams[link]
        assert len(data) <= p and p % count == 0
        data = data.ljust(p, b"\0")
        size = p // count
        wire[link] = tuple(frame(mode, link, i, count, data[i*size:(i+1)*size])
                           for i in range(count))
        assert cost + sum(map(len, wire[link])) == C
    return wire


def receive(wire, state):
    result = {}
    mode_id = None
    for link in (1, 2):
        if state & link and link in wire:
            parts = [parse(b, link, i) for i, b in enumerate(wire[link])]
            assert all(n == len(parts) and mode == parts[0][0] for mode, n, _ in parts)
            if mode_id is None:
                mode_id = parts[0][0]
            assert mode_id == parts[0][0]
            result[link] = b"".join(d for _, _, d in parts)
    return mode_id, result


def bits(q, b):
    if b == 0:
        return b""
    return np.packbits((q.astype(np.uint32)[:, None] >> np.arange(b, dtype=np.uint32)) & 1).tobytes()


def unbits(data, b, count):
    if b == 0:
        return np.zeros(count, dtype=int)
    arr = np.unpackbits(np.frombuffer(data, np.uint8), count=count*b)
    return arr.reshape(count, b).astype(np.int32) @ (1 << np.arange(b))


def envelope(costs):
    # Each point satisfies the same hard per-block cap. No inter-block borrowing.
    names = list(costs)
    sol = linprog([costs[k] for k in names], A_eq=np.ones((1, len(names))),
                  b_eq=[1.], bounds=(0, 1), method="highs", options={"presolve": True})
    assert sol.success and abs(sol.fun - min(costs.values())) < 1e-7
    return {k: float(w) for k, w in zip(names, sol.x) if w > 1e-10}


def epi(C):
    nx = 6 / (math.pi * math.e)
    a, b, c = MAIN
    R = C * 8 / N
    factor = a*b*c * nx * 2**(-4*R)
    def derivative(t):
        return factor**(1/3) * (nx + 2*t) / (t*(nx+t))**(2/3) - (a+b)
    t = brentq(derivative, 1e-20, 1e5, xtol=1e-15)
    return t, 3*(factor*t*(nx+t))**(1/3) - (a+b)*t


@lru_cache(None)
def diagonal(m):
    # Non-wrapping 2M-cell path, plus the reverse central edge.
    assert m >= 2
    seq = [(i, i+j) for i in range(m) for j in (0, 1) if i+j < m]
    seq.insert(m, (m//2, m//2-1))
    pair = np.array(seq)
    inv = np.full((m, m), -1, dtype=int)
    inv[tuple(pair.T)] = np.arange(2*m)
    assert (inv >= 0).sum() == 2*m
    return pair, inv


def alloc(total, length=N):
    return total//length + (np.arange(length) < total % length).astype(int)


@lru_cache(None)
def plan(P, kind):
    total = P*8
    full = alloc(2*total)
    z = np.zeros(N, dtype=int)
    if kind == "Fixed_OddEven":
        lo = z.copy()
        lo[::2] = alloc(total, N//2)
        x, y, common = lo, np.roll(lo, 1), z
    elif kind.startswith("Fixed_MSB_Shared"):
        r = 16*round(total * float(kind.split("=")[1])/16)
        common = alloc(r)
        u = z.copy()
        u[::2] = alloc(total-r, N//2)
        x, y = common+u, common+np.roll(u, 1)
    elif kind == "Fixed_Vaishampayan_MDSQ":
        x = y = alloc(total)
        common = z
    else:
        x = alloc(total)
        y, common = full-x, z
    assert sum(x) == sum(y) == total
    groups, ideal = [], np.zeros(3)
    cfg = np.stack([x, y, common], axis=1)
    for h, l, shared in np.unique(cfg, axis=0):
        ii = np.flatnonzero(np.all(cfg == (h, l, shared), axis=1))
        assert len(ii) % 8 == 0
        if kind == "Fixed_Vaishampayan_MDSQ" and h:
            code, _ = diagonal(2**int(h))
        else:
            q = np.arange(1 << (h+l-shared))
            # All shared bits are the prefix. One link carries the refinement.
            right = q >> (h-shared) if l == shared else q % (1 << l)
            code = np.column_stack((q >> (l-shared), right))
        m = len(code)
        center = math.sqrt(3)*((np.arange(m)+.5)*2/m-1)
        table = np.zeros((1 << h, 1 << l))
        table[tuple(code.T)] = center
        recon = []
        for j in (0, 1):
            idx = code[:, j]
            recon.append(np.bincount(idx, center)/np.bincount(idx))
        recon.append(table)
        for j, ix in enumerate([code[:, 0], code[:, 1], tuple(code.T)]):
            ideal[j] += len(ii)/N * (1/m**2 + np.mean((recon[j][ix]-center)**2))
        groups.append((ii, int(h), int(l), code, recon))
    return groups, ideal


def a_block(x, P, C, kind, legacy):
    groups, _ = plan(P, kind)
    left, right, alone = [], [], []
    for ii, h, l, code, _ in groups:
        q = np.floor((x[ii]/math.sqrt(3)+1)*(.5*len(code))).astype(int)
        left.append(bits(code[q, 0], h))
        right.append(bits(code[q, 1], l))
        alone.append(left[-1])
    pair = {1: b"".join(left), 2: b"".join(right)}
    assert all(len(b) == P for b in pair.values())
    paid = kind == "Paid"
    if not paid:
        wire = send(C, pair, 1, legacy=legacy)
    losses = []
    for state in (1, 2, 3):
        if paid:
            stream = pair if state == 3 else {state: b"".join(alone)}
            wire = send(C, stream, 2, state, legacy)
        mode, rx = receive(wire, state)
        if mode == 2 and state == 2:
            rx = {1: rx[2]}
        y = np.empty(N)
        pos = [0, 0]
        for ii, h, l, _, recon in groups:
            labels = []
            for j, width in enumerate((h, l)):
                if j+1 in rx:
                    labels.append(unbits(rx[j+1][pos[j]:], width, len(ii)))
                    pos[j] += len(ii)*width//8
            y[ii] = recon[sum(rx)-1][tuple(labels)]
        losses.append(np.mean((y-x)**2))
    return losses


def trajectories(loss, states):
    return loss[np.arange(len(loss)), states].mean(1)


def track_a():
    x = np.random.default_rng(SEED).uniform(-math.sqrt(3), math.sqrt(3), (64, N))
    rows = []
    kinds = ["Paid", "Fixed_Progressive", "Fixed_OddEven", "Fixed_Vaishampayan_MDSQ"]
    kinds += ["Fixed_MSB_Shared_LSB_Split="+str(r) for r in RHO]
    for C, legacy in [(2080, True)] + [(c, False) for c in BUDGETS[:4]]:
        t, outer = epi(C)
        obs, ideal = {}, {}
        for kind in kinds:
            p = net(C, kind == "Paid", legacy)
            obs[kind] = np.array([a_block(xx, p, C, kind, legacy) for xx in x])
            ideal[kind] = plan(p, kind)[1].copy()
            if kind == "Paid":
                ideal[kind][1] = ideal[kind][0]
        for name, prob in [("main", MAIN), ("nested", NEST)]:
            weights = envelope({k: ideal[k]@prob for k in kinds[1:]})
            obs[LP] = sum(w*obs[k] for k, w in weights.items())
            ideal[LP] = sum(w*ideal[k] for k, w in weights.items())
            states = np.random.default_rng(SEED+1).choice(3, (64, len(x)), p=prob)
            for k in kinds + [LP]:
                sample = trajectories(obs[k], states)
                rows.append(dict(C=C, packets=packets(C, legacy), regime=name, policy=k,
                                 ctrl=16*int(k=="Paid"), payload=net(C, k=="Paid", legacy),
                                 d1=obs[k][:, 0].mean(), d2=obs[k][:, 1].mean(),
                                 d12=obs[k][:, 2].mean(), analytic=ideal[k]@prob,
                                 measured=obs[k].mean(0)@prob, path64=sample.mean(),
                                 path64_se=sample.std(ddof=1)/8, t=t if prob[1] else "",
                                 outer=outer if prob[1] else "",
                                 lp_choice=next(iter(weights)) if k==LP else ""))
    save("track_a_epi_certificate.csv", rows)
    t, outer = epi(2080)
    chosen = [r for r in rows if r["C"] == 2080 and r["policy"] in ("Paid","Fixed_Progressive")]
    assert abs(rows[0]["analytic"]-.015625) < 1e-12 and 1-.015625/outer > .094
    assert all(r["analytic"]+1e-12 >= r["outer"] for r in rows
               if r["regime"]=="main" and r["policy"]!="Paid")
    return dict(Nx=6/(math.pi*math.e), R=2080*8/N, t=t, outer=outer,
                guaranteed_gain_two_packets=1-chosen[4]["analytic"]/outer,
                guaranteed_gain=1-.015625/outer, results=chosen)


def data(local):
    raw = (local / "splits/R008/dev_only/exp3_dev_manifest.json").read_bytes()
    assert sha(raw) == SHA
    m = json.loads(raw)
    sets = [m[f"dev_{s}_participants"] for s in ("train", "eval")]
    assert list(map(len, sets)) == [6, 12] and len(set(sum(sets, []))) == 18
    records, checked = [], set()
    for r in m["recordings"]:
        role, pid = r["role"], r["participant_id"]
        i = ("dev_train", "dev_eval").index(role)
        assert pid in sets[i]
        channels = []
        for sensor in ("acc", "gyro"):
            rel = Path(r["rel_"+sensor])
            assert not rel.is_absolute() and ".." not in rel.parts
            assert rel.parent.name == "RawData" and rel.suffix == ".txt"
            path = local / rel
            assert path.resolve() == path and path not in checked
            buf = path.read_bytes()
            assert sha(buf) == r[sensor+"_sha256"]
            checked.add(path)
            v = np.loadtxt(io.BytesIO(buf))
            assert v.shape == (r["n_samples_50hz"], 3) and np.isfinite(v).all()
            channels.append(v)
        y = np.zeros(len(v), dtype=int)
        for a in r["intervals"]:
            y[a["start_1based"]-1:a["end_1based"]] = a["activity_id"]
        records.append((i, sets[i].index(pid), np.column_stack(channels), y))
    assert len(checked) == 74
    train = np.concatenate([x for i, _, x, _ in records if not i])
    avg, std = train.mean(0), train.std(0)
    blocks = [[], []]
    for i, j, x, y in records:
        for pos in range(0, len(x)-T+1, T):
            blocks[i].append((j, (x[pos:pos+T]-avg)/std, y[pos:pos+T]))
    return blocks, dict(verified_files=len(checked), manifest_sha256=SHA,
                        recordings=len(records), discarded_samples=sum(len(y)%T for *_, y in records),
                        blocks=[len(b) for b in blocks], train_mean=avg.tolist(), train_std=std.tolist())


def features(x):
    w = np.lib.stride_tricks.sliding_window_view(x, 64, axis=0)[::32]
    spectrum = abs(np.fft.rfft(w, axis=-1))
    parts = [w.mean(-1), w.std(-1), np.abs(np.diff(w, axis=-1)).mean(-1),
             w.min(-1), w.max(-1)]
    parts.extend(np.log1p(spectrum[:, :, i:j].mean(-1)) for i, j in
                 ((1, 3), (3, 6), (6, 12), (12, 33)))
    return np.column_stack(parts)


def labels(y):
    return y[32:T-31:32]


def fit(train):
    global KLT, AR, WIENER, CLASS
    x = np.stack([v for _, v, _ in train])
    res = []
    AR = {}
    for s in (1, 2):
        past = np.stack([x[:, s:-s].ravel(), x[:, :-2*s].ravel()], 1)
        v = x[:, 2*s:].ravel()
        ar = np.linalg.lstsq(past, v, rcond=None)[0]
        assert max(abs(np.roots([1., -ar[0], -ar[1]]))) < 1
        AR[s] = ar
        res.append((v-past@ar).reshape(-1, 6))
    KLT = np.ascontiguousarray(np.linalg.eigh(np.cov(np.vstack(res).T))[1])
    pairs = np.stack([x[:, 2:-4]+x[:, 4:-2], x[:, :-6]+x[:, 6:]], -1)
    WIENER = np.array([np.linalg.lstsq(pairs[:, :, i].reshape(-1, 2),
                                      x[:, 3:-3, i].ravel(), rcond=None)[0] for i in range(6)])
    f = np.vstack([features(v) for _, v, _ in train])
    y = np.hstack([labels(y) for _, _, y in train])
    f, y = f[y>0], y[y>0]-1
    assert len(np.unique(y)) == 12
    # Class-balanced ridge regression on frozen window features.
    u, sd = f.mean(0), f.std(0)+1e-8
    z = np.column_stack(((f-u)/sd, np.ones(len(f))))
    w = len(f)/(12*np.bincount(y)[y, None])
    coef = np.linalg.solve(z.T@(w*z)+np.eye(z.shape[1])*5, z.T@(w*np.eye(12)[y]))
    CLASS = (u, sd, coef)
    return dict(ar={s: ar.tolist() for s, ar in AR.items()}, wiener=WIENER.tolist(),
                classifier_train_windows=len(f), KLT_sha256=sha(KLT.tobytes()),
                classifier_sha256=sha(b"".join(a.tobytes() for a in CLASS)))


def confusion(x, y):
    u, sd, coef = CLASS
    f = features(x)
    pred = np.argmax(((f-u)/sd)@coef[:-1]+coef[-1], 1)
    labs = labels(y)
    return np.bincount(((labs-1)*12+pred)[labs>0], minlength=144).reshape(12, 12)


def f1(cm):
    den = cm.sum(0)+cm.sum(1)
    return np.mean(2*cm.diagonal()/np.maximum(den, 1e-15))


# Compile directly into an anonymous in-memory shared object. No build cache.
NATIVE = r"""
#include <math.h>
#include <stdint.h>
void loop(int n, double *x, double *y, int32_t *q, double *K, double a, double b,
          double step, int encode) {
  for (int t=2; t<n; t++) {
    double pred[6];
    for (int j=0;j<6;j++) pred[j]=a*y[(t-1)*6+j]+b*y[(t-2)*6+j];
    if (encode) {
      for (int j=0;j<6;j++) {
        double v=0.;
        for (int k=0;k<6;k++) v+=(x[t*6+k]-pred[k])*K[k*6+j];
        q[(t-2)*6+j]=(int32_t)nearbyint(v/step);
      }
    }
    for (int j=0;j<6;j++) {
      double v=0.;
      for (int k=0;k<6;k++) v+=q[(t-2)*6+k]*K[j*6+k];
      y[t*6+j]=pred[j]+step*v;
    }
  }
}
"""


def native():
    global LOOP, ZSTD
    fd = os.memfd_create("exp3")
    path = f"/proc/self/fd/{fd}"
    subprocess.run(["gcc", "-pipe", "-x", "c", "-", "-O3", "-shared", "-fPIC",
                    "-o", path, "-lm"], input=NATIVE.encode(), pass_fds=(fd,), check=True,
                   env=dict(os.environ, TMPDIR=str(ROOT/"scripts")))
    LOOP = ct.CDLL(path).loop
    os.close(fd)
    LOOP.argtypes = [ct.c_int]+4*[ct.c_void_p]+3*[ct.c_double]+[ct.c_int]
    LOOP.restype = None
    ZSTD = ct.CDLL("libzstd.so.1")
    for fn, tail in [(ZSTD.ZSTD_compress, [ct.c_int]), (ZSTD.ZSTD_decompress, [])]:
        fn.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t]+tail
        fn.restype = ct.c_size_t
    ZSTD.ZSTD_versionString.restype = ct.c_char_p


def compress(q):
    q = q.ravel().astype(np.int32, copy=False)
    v = (q << 1) ^ (q >> 31)
    mx = int(v.max(initial=0))
    if mx == 0:
        return b"\x00"
    fmt = 1 if mx < 256 else 2 if mx < 65536 else 4
    data = v.astype("<u"+str(fmt)).tobytes()
    out = ct.create_string_buffer(len(data)+1024)
    n = ZSTD.ZSTD_compress(out, len(out), data, len(data), 3)
    assert n <= len(out)
    best = min(bytes([32+fmt])+out.raw[:n], bytes([40+fmt])+zlib.compress(data, 3), key=len)
    b = mx.bit_length()
    if (b*len(q)+7)//8+1 < len(best):
        best = bytes([b])+bits(v, b)
    return best


def expand(buf, count):
    tag, data = buf[0], buf[1:]
    if not tag:
        assert not data
        return np.zeros(count, np.int32)
    if tag < 32:
        v = unbits(data, tag, count).astype(np.int32)
    else:
        fmt = tag % 8
        if tag > 40:
            data = zlib.decompress(data)
        else:
            out = ct.create_string_buffer(count*fmt)
            assert ZSTD.ZSTD_decompress(out, len(out), data, len(data)) == len(out)
            data = out.raw
        assert len(data) == count*fmt
        v = np.frombuffer(data, "<u"+str(fmt)).astype(np.int32)
    return (v >> 1) ^ -(v & 1)


# 2 mode bytes, rounded six means, two six-axis anchors, step, split and lengths.
META = struct.Struct("<BB18efHHH")
assert META.size == 48


def local_stats(x):
    return np.r_[x.mean(0), x[:2].ravel()].astype("<f2").astype(float)


def fit_step(make, limit, start=.25):
    # Evaluate actual serialized length. Retain a feasible point even if
    # entropy coder length is not monotone near a threshold.
    lo, hi, best = 0., start, None
    for _ in range(22):
        val = make(hi)
        if val[0] <= limit:
            best = val[1]
            break
        lo, hi = hi, hi*2
    assert best is not None
    for _ in range(10):
        step = float(np.float32((lo+hi)/2))
        val = make(step)
        if val[0] <= limit:
            best, hi = val[1], step
        else:
            lo = step
    return best


def dpcm(x, cap, k=4, stride=1):
    info = local_stats(x)
    xx = np.ascontiguousarray(x-info[:6])
    yy = np.empty_like(xx)
    yy[:2] = info[6:].reshape(2, 6)-info[:6]
    q = np.empty((len(x)-2, 6), np.int32)
    def make(step):
        LOOP(len(x), xx.ctypes.data, yy.ctypes.data, q.ctypes.data, KLT.ctypes.data,
             *AR[stride], step, 1)
        cut = len(q) if k == 4 else len(q)*4//k
        one = compress(q[:cut])
        while k > 4 and len(one) > cap:
            cut = max(1, int(cut*cap/len(one)*.94))
            one = compress(q[:cut])
        two = compress(q[cut:]) if cut < len(q) else b""
        head = META.pack(stride, k, *info, step, cut, len(one), len(two))
        return len(one)+len(two), (head, one+two)
    head, body = fit_step(make, cap*k//4)
    # Audit causal state and lossless recovery of integer residuals after coding.
    span = META.unpack(head)
    LOOP(len(x), xx.ctypes.data, yy.ctypes.data, q.ctypes.data, KLT.ctypes.data,
         *AR[stride], span[-4], 1)
    assert np.array_equal(yy+info[:6], unpred(head, body, len(x)))
    return head, body


def unpred(head, body, n, part=0):
    stride, k, *info, step, cut, n1, n2 = META.unpack(head)
    assert stride in (1, 2) and 4 <= k <= 8
    y = np.zeros((n, 6))
    y[:2] = np.array(info[6:]).reshape(2, 6)-info[:6]
    if part != 2:
        q = expand(body[:n1], cut*6)
        if not part and n2:
            q = np.r_[q, expand(body[n1:n1+n2], (n-2-cut)*6)]
        LOOP(2+len(q)//6, None, y.ctypes.data, q.ctypes.data, KLT.ctypes.data,
             *AR[stride], step, 0)
    return y+info[:6]


def interleave(rx):
    out = np.empty((T, 6))
    for j, buf in rx.items():
        out[j-1::2] = unpred(buf[:48], buf[48:], len(out[j-1::2]))
    if len(rx) == 1:
        j = next(iter(rx))
        known = np.arange(j-1, T, 2)
        missing = np.arange(2-j, T, 2)
        ix = np.clip(missing[:, None]+np.array([-3, -1, 1, 3]), known[0], known[-1])
        a, b, c, d = out[ix].transpose(1, 0, 2)
        out[missing] = (b+c)*WIENER[:, 0]+(a+d)*WIENER[:, 1]
    return out


def field():
    ex = np.zeros(255, int)
    v = 1
    for i in range(255):
        ex[i] = v
        v <<= 1
        if v >= 256:
            v ^= 0x11d
    log = np.zeros(256, int)
    log[ex] = np.arange(255)
    g = ex[(log[:, None]+log)%255].astype(np.uint8)
    g[0] = g[:, 0] = 0
    assert len(set(ex)) == 255
    return g, ex[(-log)%255].astype(np.uint8)


GF, INV = field()


def gfmat(a, b):
    return np.bitwise_xor.reduce(GF[a[:, :, None], b[None, :, :]], axis=1)


def inverse(a):
    k = len(a)
    aug = np.column_stack([a, np.eye(k, dtype=np.uint8)])
    for i in range(k):
        p = i+np.flatnonzero(aug[i:, i])[0]
        aug[[i, p]] = aug[[p, i]]
        aug[i] = GF[INV[aug[i, i]], aug[i]]
        scale = aug[:, i].copy()
        scale[i] = 0
        aug ^= GF[scale[:, None], aug[i]]
    assert np.array_equal(aug[:, :k], np.eye(k))
    return aug[:, k:]


@lru_cache(None)
def rs_matrix(k):
    v = np.ones((8, k), np.uint8)
    for j in range(1, k):
        v[:, j] = GF[v[:, j-1], np.arange(1, 9)]
    return gfmat(v, inverse(v[:k]))


@lru_cache(None)
def rs_decoder(k, ids):
    return inverse(rs_matrix(k)[list(ids)])


def striped(head, body, cap, rs):
    k = head[1]
    if rs:
        src = np.frombuffer(body.ljust(cap*k//4, b"\0"), np.uint8).reshape(k, -1)
        stream = gfmat(rs_matrix(k), src).tobytes()
    else:
        assert k == 8
        stream = body.ljust(cap*2, b"\0")
    return {1: head+stream[:cap], 2: head+stream[cap:]}


def merge(rx, rs):
    head = next(iter(rx.values()))[:48]
    k = head[1]
    cap = len(next(iter(rx.values())))-48
    assert all(buf[:48] == head for buf in rx.values())
    if rs and len(rx)*4 >= k:
        ids = tuple(i for j in rx for i in range(4*j-4, 4*j))[-k:]
        encoded = np.vstack([np.frombuffer(buf[48:], np.uint8).reshape(4, -1)
                             for buf in rx.values()])
        body = gfmat(rs_decoder(k, ids), encoded[-k:]).tobytes()
        return unpred(head, body, T)
    if len(rx) == 2:
        return unpred(head, rx[1][48:]+rx[2][48:], T)
    j = next(iter(rx))
    return unpred(head, rx[j][48:48+cap], T, j)


def coeffs(x, info):
    return dct(((x-info[:6])@KLT).reshape(15, 91, 6), axis=1, norm="ortho")


def synth(v, info):
    x = idct(v, axis=1, norm="ortho").reshape(T, 6)@KLT.T+info[:6]
    x[:2] = np.array(info[6:]).reshape(2, 6)
    return x


def quant(v, cap):
    def pack(step):
        q = np.rint(v/step).astype(np.int32)
        blob = compress(q)
        return len(blob), (step, blob, q*step)
    return fit_step(pack, cap)


def shared(v, info, P, rho):
    # Two links share exactly the same coarse description.
    s, base, approx = quant(v, int((P-52)*rho))
    streams = {}
    for j in (1, 2):
        r, extra, _ = quant((v-approx)[j-1::2], P-52-len(base))
        streams[j] = (META.pack(3, j, *info, s, 0, len(base), len(extra))
                      +struct.pack("<f", r)+base+extra)
    return streams


def unshare(rx):
    v = None
    for j, buf in rx.items():
        mode, idx, *info, step, _, n, t = META.unpack_from(buf)
        assert mode == 3 and idx == j
        if v is None:
            v = expand(buf[52:52+n], 6*T).reshape(15, 91, 6)*step
        fine = v[j-1::2]
        fine += struct.unpack_from("<f", buf, 48)[0]*expand(buf[52+n:52+n+t], fine.size).reshape(fine.shape)
    return synth(v, info)


def mdsq(v, info, P, m):
    pair, _ = diagonal(m)
    def pack(step):
        idx = np.clip(np.rint(v.ravel()/step).astype(int)+m, 0, 2*m-1)
        streams = {}
        for j in (1, 2):
            blob = compress(pair[idx, j-1]-pair[m, j-1])
            streams[j] = META.pack(4, m.bit_length()-1, *info, step, j, len(blob), 0)+blob
        return max(map(len, streams.values())), streams
    return fit_step(pack, P)


def unmd(rx):
    sides = []
    for j, buf in rx.items():
        mode, power, *info, step, idx, n, _ = META.unpack_from(buf)
        m = 1 << power
        assert mode == 4 and idx == j
        pair, inv = diagonal(m)
        sides.append(expand(buf[48:48+n], T*6)+pair[m, j-1])
    if len(rx) == 2:
        q = inv[tuple(sides)]-m
        assert q.min() >= -m
    else:
        index = pair[:, j-1]
        center = np.bincount(index, np.arange(2*m)-m)/np.bincount(index)
        center[index[m]] = 0
        q = center[sides[0]]
    return synth((q*step).reshape(15, 91, 6), info)


def scalar(v, info, cap):
    # Uncompressed fixed-width key coefficients ordered by frequency.
    flat = v.transpose(1, 0, 2).flatten()
    best = np.inf
    for b in (2, 3, 4, 5, 6, 8, 10):
        n = min(len(flat), 8*cap//b)
        p = flat[:n]
        high = 1 << (b-1)
        peak = max(abs(p).max(), 1e-7)
        scales = (np.array([.125, .25, .5, .75, 1.])*peak/(high-1)).astype("f").astype(float)
        q = np.clip(np.rint(p/scales[:, None]), -high, high-1)
        loss = np.sum((q*scales[:, None]-p)**2, axis=1)+np.sum(flat[n:]**2)
        i = loss.argmin()
        if loss[i] < best:
            best = loss[i]
            body = bits((q[i]+high).astype(int), b)
            head = META.pack(5, b, *info, scales[i], n, len(body), 0)
    return head, body


def unscalar(rx):
    head = next(iter(rx.values()))[:48]
    mode, b, *info, step, n, size, _ = META.unpack(head)
    assert mode == 5
    body = b"".join(buf[48:] for buf in rx.values())
    q = unbits(body[:size], b, n)-(1 << (b-1))
    flat = np.zeros(6*T)
    flat[:n] = q*step
    return synth(flat.reshape(91, 15, 6).transpose(1, 0, 2), info)


def grid():
    return {DUP: [DUP], OE: [OE], SPL: [SPL+"="+str(r) for r in RHO],
            MD: [MD+"="+str(m) for m in (4, 8, 16, 32, 64, 128, 256, 512)],
            RS: [RS+"="+str(k) for k in range(4, 9)], MICRO: [MICRO]}


def duplicate(buf):
    return {1: buf, 2: buf}


def independent(rx):
    buf = next(iter(rx.values()))
    assert all(z == buf for z in rx.values())
    return unpred(buf[:48], buf[48:], T)


def fixed(cfg, x, info, v, C, get):
    P = net(C, 0)
    kind, _, param = cfg.partition("=")
    if kind == DUP:
        return duplicate(b"".join(get(P, 4)))
    if kind == OE:
        return {j: b"".join(dpcm(x[j-1::2], P-48, 4, 2)) for j in (1, 2)}
    if kind == SPL:
        return shared(v, info, P, float(param))
    if kind == MD:
        return mdsq(v, info, P, int(param))
    if kind == RS:
        return striped(*get(P, int(param)), P-48, True)
    assert cfg == MICRO
    return duplicate(b"".join(scalar(v, info, P-48)))


def decode_b(wire, state):
    # No argument for source, prediction, transmitter settings or original scale.
    mode, rx = receive(wire, state)
    if not rx:
        return np.zeros((T, 6))
    first = next(iter(rx.values()))
    if mode == 6:
        return unscalar(rx)
    if mode == 7:
        return independent(rx) if first[1] == 4 else merge(rx, False)
    kind = list(grid())[mode-10]
    if kind == RS:
        return merge(rx, True)
    if kind == MICRO:
        return unscalar({1: first})
    return {DUP: independent, OE: interleave, SPL: unshare, MD: unmd}[kind](rx)


def adaptive(kind, C, info, v, get):
    paid = kind != FREE
    P = net(C, paid)
    results = []
    for pred in (1, 2, 3):
        if kind == SCALAR:
            head, body = scalar(v, info, (P-48)*(1+(pred==3)))
            streams = ({1: head+body[:P-48], 2: head+body[P-48:]} if pred == 3
                       else {pred: head+body})
        elif pred == 3:
            streams = striped(*get(P, 8), P-48, False)
        else:
            streams = {pred: b"".join(get(P, 4))}
        wire = send(C, streams, 6 if kind == SCALAR else 7, pred if paid else 0)
        row = []
        for actual in ((1, 2, 3) if kind == A else (pred,)):
            row.append(decode_b(wire, actual))
        results.append(row)
    return results


def worker(task):
    idx, C, selected = task
    train = selected is None
    j, x, y = BLOCKS[int(not train)][idx]
    info = local_stats(x)
    v = coeffs(x, info)
    masks = [slice(None), (y>0)&(y<=6), y>=7]
    energy = [np.sum(x[m]**2) for m in masks]
    @lru_cache(None)
    def get(P, k):
        return dpcm(x, P-48, k)

    def score(out):
        err = (out-x)**2
        if train:
            return err.sum()/energy[0]
        loss = [err[m].sum()/e if e else 0. for m, e in zip(masks, energy)]
        return np.r_[loss, confusion(out, y).ravel()]

    results = {}
    configs = sum(grid().values(), []) if train else selected
    for cfg in configs:
        streams = fixed(cfg, x, info, v, C, get)
        wire = send(C, streams, 10+list(grid()).index(cfg.partition("=")[0]))
        results[cfg] = np.array([score(decode_b(wire, s)) for s in (1, 2, 3)])
    if not train:
        for kind in (A, FREE, SCALAR):
            out = adaptive(kind, C, info, v, get)
            # Dimensions: prediction, actual, metric for paid CSI.
            vals = np.array([[score(z) for z in row] for row in out])
            results[kind] = vals if kind == A else vals[:, 0]
        results["source"] = confusion(x, y)
        results["has"] = np.array(energy)>0
    get.cache_clear()
    return j, results


def by_subject(x, ids):
    return np.stack([x[ids==j].mean(0) for j in range(ids.max()+1)])


def freeze(train):
    ids = np.array([j for j, _ in train])
    assert len(set(ids)) == 6
    ds = {k: by_subject(np.stack([v[k] for _, v in train]), ids).mean(0)
          for k in train[0][1]}
    ans = {"train_states": {k: a.tolist() for k, a in ds.items()}}
    for regime, prob in [("main", MAIN), ("nested", NEST)]:
        costs = {k: float(d@prob) for k, d in ds.items()}
        ans[regime] = dict(family={f: min(ks, key=costs.get) for f, ks in grid().items()},
                           weights=envelope(costs))
    return ans


def bootstrap(x, ref, samples):
    vals = np.sort(1-x[samples].sum(1)/ref[samples].sum(1))
    return dict(gain=float(1-x.mean()/ref.mean()), boot_mean=float(vals.mean()),
                LCB95=float(vals[999]), LCB99_375=float(vals[124]),
                wins=int(sum(x<ref)), ties=int(sum(x==ref)), losses=int(sum(x>ref)),
                loo_min=float(np.min(1-(x.sum()-x)/(ref.sum()-ref))))


def aggregate(eval_rows, choice, C, regime, samples, participants, table):
    ids = np.array([j for j, _ in eval_rows])
    assert len(set(ids)) == 12
    d = {k: np.stack([row[k] for _, row in eval_rows]) for k in eval_rows[0][1]}
    assert all(np.isfinite(a).all() for a in d.values())
    n = len(ids)
    nested = regime == "nested"
    prob = NEST if nested else MAIN
    rng = np.random.default_rng(SEED+2)
    paths = rng.choice(3, size=(64, n), p=prob)
    perm = np.array([rng.permutation(row) for row in paths])
    assert all(np.array_equal(np.sort(a), np.sort(b)) for a, b in zip(paths, perm))
    flip = rng.random(paths.shape)
    wrong = (paths+rng.integers(1, 3, paths.shape)) % 3
    family, weights = choice["family"], choice["weights"]
    policies = {k: d[cfg] for k, cfg in family.items()}
    policies[LP] = sum(w*d[k] for k, w in weights.items())
    if nested:
        policies["Nested_Control_b0"] = policies[LP]
    policies[FREE], policies[SCALAR] = d[FREE], d[SCALAR]
    # Integrate predicted mode conditional on the actual state.
    paid = d[A].transpose(0, 2, 1, 3)
    predictions = {A: (np.eye(3), paths), SHUF: (np.tile(prob, (3, 1)), perm)}
    for e in ERRORS:
        confusion_prob = np.eye(3)*(1-1.5*e)+.5*e
        predictions[NOISE+str(e)] = (confusion_prob, np.where(flip < e, wrong, paths))
    for name, (p, _) in predictions.items():
        policies[name] = np.einsum("ij,nijf->nif", p, paid)
    support = d["has"]
    clean = np.array([f1(d["source"][ids==j].sum(0)) for j in range(12)])
    assert min(clean)>0
    metrics = {}
    for name, values in policies.items():
        expected = np.einsum("i,nif->nf", prob, values)
        per = []
        for j in range(12):
            mask = ids == j
            loss = [expected[mask & support[:, col], col].mean() for col in range(3)]
            macro = f1(expected[mask, 3:].sum(0).reshape(12, 12))
            per.append([*loss, macro, clean[j], macro/clean[j]])
            participants.append(dict(C=C, regime=regime, subject=f"E{j+1:02d}", policy=name,
                                     blocks=int(mask.sum()), steady_blocks=sum(mask & support[:, 1]),
                                     transition_blocks=sum(mask & support[:, 2]),
                                     nmse=loss[0], steady=loss[1], transition=loss[2],
                                     macro_f1=macro, source_f1=clean[j], retention=macro/clean[j]))
        per = np.array(per)
        assert np.isfinite(per).all()
        metrics[name] = per[:, 0]
        states = by_subject(values[:, :, 0], ids).mean(0)
        if name in predictions:
            sampled = paid[np.arange(n), paths, predictions[name][1], 0]
        else:
            sampled = values[np.arange(n), paths, 0]
        mc = by_subject(sampled.T, ids).mean(0)
        paid_ctrl = name in predictions or name == SCALAR
        nmse, steady, trans, macro, clean_f1, ret = per.mean(0)
        assert abs(states@prob-nmse)<1e-10
        table.append(dict(C=C, regime=regime, policy=name, config=family.get(name,
                          json.dumps(weights) if name in (LP, "Nested_Control_b0") else ""),
                          packets=packets(C), ctrl=16*int(paid_ctrl), payload=net(C, paid_ctrl),
                          d1=states[0], d2=states[1], d12=states[2], nmse=nmse, steady=steady,
                          transition=trans, macro_f1=macro, source_f1=clean_f1, retention=ret,
                          path64=mc.mean(), path64_se=mc.std(ddof=1)/8))
    stats = {k: bootstrap(metrics[a], metrics[b], samples)
             for k, a, b in [("G3", A, LP), ("G_shuf", A, SHUF),
                             ("G_noise10", NOISE+"0.1", LP), ("G_scalar", A, SCALAR)]}
    stats["vs_fixed"] = {f: bootstrap(metrics[A], metrics[f], samples) for f in grid()}
    stats["paid_nmse_actual_by_prediction"] = by_subject(paid[:, :, :, 0], ids).mean(0).tolist()
    return stats


def checks():
    from itertools import combinations
    for k in range(4, 9):
        for subset in combinations(range(8), k):
            inv = rs_decoder(k, subset)
            assert np.array_equal(gfmat(inv, rs_matrix(k)[list(subset)]), np.eye(k))
    b = frame(1, 1, 0, 1, b"hello")
    for i in (4, 8, 12, 16):
        bad = bytearray(b)
        bad[i] ^= 1
        try:
            parse(bad, 1, 0)
        except AssertionError:
            continue
        raise RuntimeError("corrupted packet accepted")
    rng = np.random.default_rng(SEED)
    for hi in (1, 2, 7, 100, 2048, 1000000):
        z = rng.integers(-hi+1, hi, 8190, dtype=np.int32)
        assert np.array_equal(expand(compress(z), len(z)), z)


def main():
    global BLOCKS
    arg = argparse.ArgumentParser()
    arg.add_argument("--local-dir", type=Path, required=True)
    arg.add_argument("--jobs", type=int, default=24)
    args = arg.parse_args()
    if not __debug__ or not sys.dont_write_bytecode:
        raise RuntimeError("Run with -B and assertions enabled")
    OUT.mkdir(exist_ok=True)
    native()
    checks()
    BLOCKS, audit = data(args.local_dir.resolve())
    audit.update(fit(BLOCKS[0]))
    print("Verified inputs and fitted training models", audit["blocks"], flush=True)
    cert = track_a()
    summary = dict(experiment="R008-EXP3", seed=SEED, gpu_hours=0., audit=audit, track_a=cert,
                   source_sha256=sha(Path(__file__).read_bytes()), train={}, contrasts={},
                   versions=dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                                 zstd=ZSTD.ZSTD_versionString().decode(), zlib=zlib.ZLIB_RUNTIME_VERSION),
                   paths=64, bootstrap=20000, holdout_accessed=False)
    samples = np.random.default_rng(SEED).integers(0, 12, (20000, 12))
    participants, table = [], []
    with mp.get_context("fork").Pool(args.jobs) as pool:
        for C in BUDGETS:
            rows = pool.map(worker, [(i, C, None) for i in range(len(BLOCKS[0]))], chunksize=2)
            choices = freeze(rows)
            summary["train"][C] = choices
            print("Frozen", C, choices["main"]["weights"], choices["nested"]["weights"], flush=True)
        for C in BUDGETS:
            choices = summary["train"][C]
            selected = sorted({cfg for r in ("main", "nested") for cfg in
                               [*choices[r]["family"].values(), *choices[r]["weights"]]})
            rows = pool.map(worker, [(i, C, selected) for i in range(len(BLOCKS[1]))], chunksize=2)
            stats = {r: aggregate(rows, choices[r], C, r, samples, participants, table)
                     for r in ("main", "nested")}
            summary["contrasts"][C] = stats
            print("Evaluated", C, stats["main"]["G3"], flush=True)
    s = summary["contrasts"][2080]["main"]
    summary["primary"] = [r for r in table if r["C"] == 2080 and r["regime"] == "main"]
    summary["gates"] = dict(G3=s["G3"]["LCB99_375"]>.05, shuffled=s["G_shuf"]["LCB99_375"]>.05,
                            noise10=s["G_noise10"]["LCB95"]>0,
                            scalar=s["G_scalar"]["gain"]>0,
                            all_fixed=all(v["gain"]>0 for v in s["vs_fixed"].values()))
    summary["passed_numeric_gates"] = all(summary["gates"].values())
    summary["protocol"] = dict(states=["1", "2", "12"], main=MAIN.tolist(), nested=NEST.tolist(),
                               block_shape=[T, 6], train_subjects=6, eval_subjects=12,
                               primary_budget=2080, bootstrap_ranks=[1000,125],
                               noise="uniform over the other two modes",
                               path_seed_a=SEED+1, path_seed_b=SEED+2)
    summary["wire_per_link"] = {
        C: dict(packets=packets(C), headers=16*packets(C), fixed=net(C,0),
                paid=net(C,1), paid_control=16, silent_paid_cost=16,
                fixed_packet_payload=net(C,0)//packets(C),
                paid_packet_payload=net(C,1)//packets(C)) for C in BUDGETS}
    summary["primary_subjects"] = [
        dict(subject=pa["subject"], G3=1-pa["nmse"]/pf["nmse"],
             G_shuf=1-pa["nmse"]/ps["nmse"]) for pa, pf, ps in zip(*[
                 [r for r in participants if r["C"]==2080 and r["regime"]=="main" and r["policy"]==k]
                 for k in (A, LP, SHUF)])]
    summary["decision"] = ("review_required" if summary["passed_numeric_gates"]
                           else "dev_rejected_keep_locked")
    save("per_participant_metrics.csv", participants)
    save("budget_and_noise_ablations.csv", table)
    write("dev_summary.json", json.dumps(summary, indent=2, allow_nan=False)+"\n")
    print(summary["gates"], flush=True)


if __name__ == "__main__":
    main()
