import sys


def guard(path):
    if isinstance(path, (str, bytes)):
        name = (path.decode(errors="replace") if isinstance(path, bytes) else path).lower()
        name = name.replace("\\", "/")
        if "confirm" in name or "locked" in name or (
                ("uci har" in name or "uci_har" in name) and "test" in name):
            raise PermissionError("Data firewall")
        if "uci har dataset/" in name and (
                not name.startswith(DATA_ROOT) or ".." in name.split("/")):
            raise PermissionError("Non-training path")


def audit(event, args):
    if event in ("open", "import", "os.listdir", "os.scandir", "os.chdir",
                 "os.remove", "os.mkdir", "os.rmdir", "os.rename", "os.link",
                 "os.symlink", "os.stat", "os.readlink", "glob.glob", "ctypes.dlopen"):
        for arg in args[:2]:
            guard(arg)


DATA_ROOT = "/mnt/pfs/pfs-yc2f4o/modelteam/code/liulu/code/.semcom_lead_cache/datasets_r7/uci_har/uci har dataset/train/"
sys.addaudithook(audit)
import os
import time

START = time.perf_counter()
CPU = time.process_time()


def checked(fn):
    def call(path, *a, **kw):
        guard(os.fspath(path) if hasattr(path, "__fspath__") else path)
        return fn(path, *a, **kw)
    return call


# CPython does not emit an audit event for stat.
for op in ("stat", "lstat", "access", "readlink"):
    setattr(os, op, checked(getattr(os, op)))
os.environ.update(CUDA_VISIBLE_DEVICES="0", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  OMP_NUM_THREADS="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
ROOT = Path(__file__).absolute().parent
MANIFEST = ROOT.parents[1] / "rounds/R7/manifests/ucihar_dev21.json"
TRAIN = [1, 3, 5, 6, 14, 15, 16, 17, 23, 25, 26, 27]
CAL = [7, 19, 28]
DEV = [8, 11, 21, 22, 29, 30]
SEEDS = [14, 114, 1014]
FREE = ["DescFree-UEP", "DescFree-RS86", "DescFree-RS83"]
NEURAL = ["IN", "OUT", "OUT-efficient", "SOFT"] + FREE
ARMS = NEURAL + ["POCS", "MMSE", "KLT"]
STEPS, BS = 1000, 64
B = np.cos(np.pi * (np.arange(128)[:, None] + .5) * np.arange(1, 128) / 128) / 8
SQ = np.sqrt(128.)
TRI = np.tril_indices(6)
MASK = np.arange(256)
E = np.array([int(m).bit_count() for m in MASK])
W = np.mean([p**E * (1-p)**(8-E) for p in (.10, .25, .40)], 0)
PRIMARY = (E >= 3) & (E <= 5)
BURST = np.isin(MASK, [((1 << k)-1) << i for k in (3, 4, 5) for i in range(9-k)])
REG = {"primary": PRIMARY, "all": E >= 0, "burst": BURST, "complete": E <= 2,
       "severe": E >= 6, **{f"e{i}": E == i for i in range(9)},
       **{f"burst{i}": BURST & (E == i) for i in (3, 4, 5)}}
WEIGHT = {k: W*v/(W@v) for k, v in REG.items()}
INFO = {}
GPU = None


def log(*s):
    print(round(time.perf_counter()-START, 2), round(time.process_time()-CPU, 2), *s, flush=True)
    assert time.process_time()-CPU < 1460
    assert GPU is None or time.perf_counter()-GPU < 2660


def save(path, obj):
    (ROOT/path).write_text(json.dumps(obj, indent=2, allow_nan=False,
                                      default=lambda x: x.tolist())+"\n")


def table(path, rows):
    with (ROOT/path).open("w") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load():
    raw = MANIFEST.read_bytes()
    d = json.loads(raw)
    assert d["dataset_id"] == "UCIHAR-DEV21"
    folds = d["fold_assignment_7fold_lopo"]
    for ids, fs in [(TRAIN, range(4)), (CAL, [4]), (DEV, [5, 6])]:
        assert sorted(int(k) for k, v in folds.items() if v in fs) == ids

    def read(path, suffix, sha=None):
        guard(path)
        assert path.lower() == DATA_ROOT + suffix.lower()
        if sha:
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == sha
        return np.loadtxt(path)

    sid = read(d["subject_file"], "subject_train.txt").astype(int)
    activity = read(d["y_file"], "y_train.txt")
    keys = [f"{a}_{b}" for a in ("total_acc", "body_gyro") for b in "xyz"]
    x = np.stack([read(d["inertial_files"][k], f"Inertial Signals/{k}_train.txt",
                       d["inertial_sha256"][k]) for k in keys], 1)
    assert x.shape == (7352, 6, 128) and sorted(set(sid)) == sorted(TRAIN+CAL+DEV)
    tr = np.flatnonzero(np.isin(sid, TRAIN))
    mu = x[tr].mean((0, 2))
    sd = x[tr].std((0, 2))
    info = INFO["data"] = dict(manifest_sha256=hashlib.sha256(raw).hexdigest(),
                              train=TRAIN, cal=CAL, dev=DEV, channels=keys, train_n=len(tr),
                              mean=mu, std=sd, selection={})

    def windows(s):
        ids = np.flatnonzero(sid == s)
        same = (np.diff(ids) == 1) & (np.diff(activity[ids]) == 0)
        match = (x[ids[:-1], :, 64:] == x[ids[1:], :, :64]).all((1, 2))
        link = same & match
        runs = np.split(ids, np.flatnonzero(~link)+1)
        pool = np.concatenate([run[::2] for run in runs])
        take = pool[np.rint(np.linspace(0, len(pool)-1, min(64, len(pool)))).astype(int)]
        # Never score both halves of a verified overlap, even across a label boundary.
        assert not np.any((np.diff(take) == 1) &
                          (x[take[:-1], :, 64:] == x[take[1:], :, :64]).all((1, 2)))
        info["selection"][str(s)] = dict(runs=len(runs), links=link.sum(),
                                        discontinuities=(same & ~match).sum(),
                                        eligible=len(pool), rows=take)
        return take

    ca, dv = [np.concatenate([windows(s) for s in ids]) for ids in (CAL, DEV)]
    return ((x-mu[:, None])/sd[:, None]), tr, ca, dv, sid, activity


def field():
    power = np.zeros(255, int)
    a = 1
    for i in range(255):
        power[i] = a
        a <<= 1
        if a & 256:
            a ^= 0x11d
    assert len(set(power)) == 255
    logt = np.zeros(256, int)
    logt[power] = np.arange(255)
    mul = power[(logt[:, None]+logt) % 255].astype(np.uint8)
    mul[0] = mul[:, 0] = 0
    return mul, power[-logt % 255]


MUL, INV = field()


def gf(a, b):
    # (..., n, bytes) shards. Limit peak memory of large encodes.
    return np.stack([np.bitwise_xor.reduce(MUL[row[:, None], b], axis=-2) for row in a], -2)


def inverse(a):
    n = len(a)
    t = np.hstack([a, np.eye(n, dtype=np.uint8)])
    for i in range(n):
        pivot = i + np.flatnonzero(t[i:, i])[0]
        t[[pivot, i]] = t[[i, pivot]]
        t[i] = MUL[INV[t[i, i]], t[i]]
        c = t[:, i].copy()
        c[i] = 0
        t ^= MUL[c[:, None], t[i]]
    assert np.array_equal(t[:, :n], np.eye(n))
    return t[:, n:]


class RS:
    def __init__(self, k):
        self.k = k
        v = np.ones((8, k), np.uint8)
        for j in range(1, k):
            v[:, j] = MUL[v[:, j-1], np.arange(1, 9)]
        self.g = gf(v, inverse(v[:k]))
        self.inv = {ii: inverse(self.g[list(ii)]) for ii in itertools.combinations(range(8), k)}
        for ii, inv in self.inv.items():
            assert np.array_equal(gf(inv, self.g[list(ii)]), np.eye(k))
        INFO[f"RS8{k}"] = dict(subsets=len(self.inv), generator=self.g)

    def encode(self, x):
        x = x.reshape(len(x), self.k, -1)
        return np.concatenate([x, gf(self.g[self.k:], x)], 1)

    def recover(self, pkt, ids):
        # Return all received linear equations even when not uniquely solvable.
        n, count, width = pkt.shape
        k = self.k
        if count >= k:
            src = pkt[:, :k] if ids[k-1] == k-1 else gf(self.inv[tuple(ids[:k])], pkt[:, :k])
            return src, np.ones(k, bool), None
        sysid = ids[ids < k]
        out = np.zeros((n, k, width), np.uint8)
        out[:, sysid] = pkt[:, :len(sysid)]
        have = np.zeros(k, bool)
        have[sysid] = True
        return out, have, (self.g[ids], pkt)


RS3, RS6 = RS(3), RS(6)
IDS = [np.flatnonzero((m & (1 << np.arange(8))) == 0) for m in range(256)]


def gram(z):
    return z @ z.swapaxes(-1, -2)/128


def relative(a, b):
    return np.linalg.norm(a-b, axis=(-2, -1))/np.linalg.norm(b, axis=(-2, -1))


def complete(q, ranks):
    # Batched pivoted modified Gram-Schmidt on canonical unit vectors.
    for j in range(q.shape[2]):
        ii = np.flatnonzero(ranks <= j)
        if not len(ii):
            continue
        prev = q[ii, :, :j]
        v = np.zeros((len(ii), q.shape[1], 1))
        v[np.arange(len(ii)), (prev**2).sum(2).argmin(1), 0] = 1
        for _ in range(2):
            v -= prev @ (prev.transpose(0, 2, 1) @ v)
        q[ii, :, j] = v[:, :, 0]/np.linalg.norm(v[:, :, 0], axis=1, keepdims=True)


def polar(z, l, soft=False, test=False):
    a = l.transpose(0, 2, 1) @ z.astype(float, copy=False)/SQ
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    ranks = (s > s[:, :1]*127*np.finfo(float).eps).sum(1)
    if np.any(ranks < s.shape[1]):
        complete(u, ranks)
        complete(vt.transpose(0, 2, 1), ranks)
    lu = SQ*l @ u
    exact = lu @ vt
    if test:
        truncated = (lu * (np.arange(s.shape[1]) < ranks[:, None])[:, None]) @ vt
        return exact, truncated, ranks
    if soft:
        return exact, (lu * (s/(s+0.01))[:, None]) @ vt
    return exact


def units(x):
    assert np.max(np.abs(B @ B.T - (np.eye(128)-1/128))) < 1e-13
    z = x @ B
    l = np.linalg.cholesky(gram(z)+np.eye(6)*1e-8)
    rows = []
    for k in range(7):
        # Restrict A to k nonzero columns. Its entries come from real DCT data.
        t = z.copy()
        t[:, :, k:] = 0
        y, bad, r = polar(t, l, test=True)
        assert np.all(r == k)
        target = l @ l.transpose(0, 2, 1)
        err = relative(gram(y @ B.T), target)
        trunc = relative(gram(bad), target)
        rows.append(dict(rank=k, n=len(z), maximum=err.max(), truncated_median=np.median(trunc),
                         truncated_max=trunc.max(), truncated_min=trunc.min()))
    save("rank_unit_tests.json", rows)
    return rows


def factor(x, eps):
    l = np.linalg.cholesky(gram(x @ B) + eps*np.eye(6))
    return np.column_stack([x.mean(2), l[:, TRI[0], TRI[1]]])


def unpack(t):
    l = np.zeros((len(t), 6, 6))
    l[:, TRI[0], TRI[1]] = t[:, 6:]
    return t[:, :6], l


class Descriptor:
    def __init__(self, ca):
        scores = {}
        for eps in [1e-9, 1e-7, 1e-5]:
            t = factor(ca, eps)
            self.lo, self.hi = t.min(0), t.max(0)
            _, l = unpack(self.decode(self.encode_t(t)))
            scores[eps] = float(relative(l @ l.transpose(0, 2, 1), gram(ca @ B)).mean())
        self.eps = min(scores, key=scores.get)
        t = factor(ca, self.eps)
        self.lo, self.hi = t.min(0), t.max(0)
        INFO["descriptor"] = dict(eps=self.eps, scores=scores, lo=self.lo, hi=self.hi)

    def encode_t(self, t):
        q = np.rint(np.clip((t-self.lo)/(self.hi-self.lo), 0, 1)*4095).astype(np.uint16)
        a, b = np.pad(q, ((0, 0), (0, 1))).reshape(len(q), 14, 2).transpose(2, 0, 1)
        return np.stack([a >> 4, ((a & 15) << 4) | (b >> 8), b & 255], 2).astype(np.uint8).reshape(-1, 42)

    def decode(self, src):
        a, b, c = src.reshape(-1, 14, 3).astype(np.uint16).transpose(2, 0, 1)
        q = np.stack([(a << 4) | (b >> 4), ((b & 15) << 8) | c], 2).reshape(-1, 28)
        assert not q[:, -1].any()
        return self.lo + q[:, :-1]/4095*(self.hi-self.lo)


def dct(x, free):
    z = x @ B
    if free:
        z[:, :, -1] = x.mean(2)*SQ
    return z


def time_signal(z, mu):
    if mu is None:
        return z[:, :, :-1] @ B[:, :-1].T + z[:, :, -1:]/SQ
    return z @ B.T + mu[:, :, None]


class Codec:
    def __init__(self, arm, ca, rot, alloc, stride, desc):
        self.arm = arm
        self.free = arm in FREE
        self.rot = rot
        self.desc = desc
        self.parts = {"DescFree-UEP": [(RS3, 42), (RS6, 288)],
                      "DescFree-RS86": [(RS6, 372)], "DescFree-RS83": [(RS3, 186)]}.get(arm, [(RS6, 288)])
        n = sum(b for _, b in self.parts)
        # Flat index is channel*127 + frequency. Last slot carries DC in free codecs.
        idx = np.arange(762).reshape(6, 127).T
        z = dct(rot @ ca, self.free).reshape(len(ca), -1)
        order = np.roll(idx, 1, axis=0) if self.free else idx
        if alloc == "energy":
            start = 7 if arm == FREE[0] else 1
            rest = order[start:96].ravel()
            order = np.r_[order[:start].ravel(), rest[np.argsort(-np.mean(z[:, rest]**2, 0))]]
        seq = order.ravel()[:n]
        perm = []
        for rs, size in self.parts:
            width = size//rs.k
            group = seq[:size].reshape(width, rs.k)
            seq = seq[size:]
            perm.extend(group[np.arange(width)[:, None],
                              (np.arange(rs.k)+stride*np.arange(width)[:, None]) % rs.k].T.ravel())
        self.idx = np.array(perm)
        assert len(set(perm)) == n
        raw = z[:, self.idx]
        self.scale = np.max(abs(raw), 0).clip(1e-8)
        self.alpha = min([0., 2., 8., 32.], key=lambda a: self.dist(raw, a))
        self.settings = dict(alloc=alloc, stride=stride, alpha=self.alpha, transform=rot,
                             indices=self.idx, scale=self.scale)

    def quant(self, raw):
        f = np.clip(raw/self.scale, -1, 1)
        if self.alpha:
            f = np.arcsinh(self.alpha*f)/np.arcsinh(self.alpha)
        return (128+np.rint(f*127)).astype(np.uint8)

    def dequant(self, q):
        f = (q.astype(float)-128)/127
        if self.alpha:
            f = np.sinh(f*np.arcsinh(self.alpha))/self.alpha
        return f*self.scale

    def dist(self, raw, alpha):
        self.alpha = alpha
        return np.mean((raw-self.dequant(self.quant(raw)))**2)

    def encode(self, x):
        pkt = np.empty((len(x), 8, 64), np.uint8)
        pkt[:, :, 0] = 1
        pkt[:, :, 1] = np.arange(8)
        j = 2
        if not self.free:
            pkt[:, :, j:j+14] = RS3.encode(self.desc.encode_t(factor(x, self.desc.eps)))
            j += 14
        z = dct(self.rot @ x, self.free).reshape(len(x), -1)
        q = self.quant(z[:, self.idx])
        for rs, size in self.parts:
            width = size//rs.k
            pkt[:, :, j:j+width] = rs.encode(q[:, :size])
            j += width
            q = q[:, size:]
        assert j == 64 and q.size == 0
        return pkt

    def receive(self, pkt):
        # Caller supplies only surviving datagrams in ascending header order.
        n = len(pkt)
        ids = pkt[0, :, 1].astype(int)
        assert np.all(pkt[:, :, 0] == 1) and np.all(pkt[:, :, 1] == ids)
        assert np.all(np.diff(ids) > 0) and np.all(ids < 8)
        h = np.zeros((n, 27))
        j = 2
        if not self.free:
            if len(ids) < 3:
                return None
            src, _, _ = RS3.recover(pkt[:, :, j:j+14], ids)
            h = self.desc.decode(src)
            j += 14
        else:
            h[:, ids] = 1
        qs, flags, equations = [], [], []
        for rs, size in self.parts:
            width = size//rs.k
            src, avail, eq = rs.recover(pkt[:, :, j:j+width], ids)
            j += width
            flags.extend(np.repeat(avail, width))
            qs.append(src.reshape(n, size))
            equations.append(eq)
        z = np.zeros((n, 762))
        known = np.zeros(762)
        z[:, self.idx] = self.dequant(np.hstack(qs))*flags
        known[self.idx] = flags
        return z.reshape(n, 6, 127), known.reshape(6, 127), h, equations, ids

    def features(self, obs):
        z, known, h, equations, ids = obs
        rx = z.copy().reshape(len(z), -1)
        mask = np.broadcast_to(known, z.shape).copy().reshape(len(z), -1)
        # Raw parity RHS and row identities in unused bins. Systematic RHS is
        # invertible from dequantized values and their availability indicators.
        slots = np.setdiff1d(np.arange(762), self.idx)
        for (rs, size), eq in zip(self.parts, equations):
            width = size//rs.k
            if eq is not None:
                for i, row in enumerate(ids):
                    if row >= rs.k:
                        loc = slots[(row-rs.k)*width:(row-rs.k+1)*width]
                        rx[:, loc] = (eq[1][:, i].astype(float)-128)/128
                        mask[:, loc] = -1
            slots = slots[(8-rs.k)*width:]
        return np.hstack([z.reshape(len(z), -1), rx, mask, h]).astype(np.float32)


def calibrate(tr, ca):
    desc = Descriptor(ca)
    _, vec = np.linalg.eigh(gram(tr @ B).mean(0))
    klt = vec[:, ::-1].T
    codecs = {}
    INFO["cal_search"] = {}
    for arm in ["shared", "KLT"] + FREE:
        options = []
        for rot in (["I", "K"] if arm in FREE else ["K" if arm == "KLT" else "I"]):
            for alloc in (["uniform", "energy"] if arm in FREE else ["uniform"]):
                for stride in (1, -1):
                    c = Codec(arm, ca, klt if rot == "K" else np.eye(6), alloc, stride, desc)
                    pkt = c.encode(ca)
                    cache = {}
                    risk = np.zeros(256)
                    for m, ids in enumerate(IDS):
                        obs = c.receive(pkt[:, ids])
                        if obs is None:
                            risk[m] = np.mean((ca-PRIOR)**2)
                            continue
                        z, known, h, _, _ = obs
                        key = known.tobytes()
                        if key not in cache:
                            if c.free:
                                y = c.rot.T @ time_signal(z, None)
                            else:
                                mu, l = unpack(h)
                                y = time_signal(polar(c.rot.T @ z, l), mu)
                            cache[key] = np.mean((ca-y)**2)
                        risk[m] = cache[key]
                    score = float((W+WEIGHT["primary"])@risk/2)
                    options.append((score, c, [rot, alloc, stride, score]))
        c = min(options, key=lambda item: item[0])[1]
        INFO["cal_search"][arm] = [o[2] for o in options]
        INFO.setdefault("codecs", {})[arm] = c.settings
        codecs[arm] = c
        log("CAL", arm, min(o[0] for o in options))
    return {arm: codecs.get(arm, codecs["shared"]) for arm in ARMS}


class Wiener:
    def __init__(self, tr):
        a = (tr @ B).reshape(len(tr), -1)
        self.mean = a.mean(0)
        self.cov = np.cov(a.T)
        self.cache = {}

    def __call__(self, z, known):
        idx = np.flatnonzero(known)
        key = tuple(idx)
        if key not in self.cache:
            self.cache[key] = np.linalg.solve(self.cov[np.ix_(idx, idx)]+np.eye(len(idx))*1e-7,
                                              self.cov[idx])
        return (self.mean+(z.reshape(len(z), -1)[:, idx]-self.mean[idx]) @ self.cache[key]).reshape(z.shape)


def classical(arm, codec, obs):
    z, known, h, equations, ids = obs
    mu, l = unpack(h)
    if arm == "MMSE":
        t = WIENER(z, known)
    elif arm == "POCS":
        t = z
        for _ in range(5):
            t = z+(1-known)*polar(t, l)
    else:
        t = codec.rot.T @ z
    return time_signal(polar(t, l), mu), l


def network(seed):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Conv1d(51, 32, 3, padding=1), nn.SiLU(),
                        nn.Conv1d(32, 32, 3, padding=1), nn.SiLU(),
                        nn.Conv1d(32, 6, 3, padding=1))
    nn.init.zeros_(net[-1].bias)
    params = sum(p.numel() for p in net.parameters())
    mac = sum(layer.weight.numel()*127 for layer in net if isinstance(layer, nn.Conv1d))
    assert params == 8614 and mac*3 == 3255264
    INFO["conv"] = dict(params=params, MAC_per_update=mac, MAC_three=mac*3)
    return net.cuda()


def gpu(x):
    return torch.as_tensor(x, dtype=torch.float32, device="cuda")


def ste(z, value):
    return gpu(value)+(z-z.detach())


def predict(net, arm, steps, features):
    free = arm in FREE
    h = features[:, -27:]
    l = None if free else unpack(h.astype(float))[1]
    inputs = gpu(features)
    z, rx, mask = inputs[:, :-27].reshape(-1, 3, 6, 127).unbind(1)
    aux = torch.zeros_like(z)
    cond = inputs[:, -27:, None].expand(-1, -1, 127)
    for i in range(steps):
        z = z + net(torch.cat((z, rx, mask, aux, cond), 1))
        if arm in ("IN", "OUT", "SOFT"):
            hard, soft = polar(z.detach().cpu().numpy(), l, soft=True)
            aux = ste(z, soft)
            if arm == "IN":
                z = ste(z, hard)
            if arm == "SOFT":
                z = aux
    if not free:
        z = ste(z, polar(z.detach().cpu().numpy(), l))
    return z


def decode(arm, codec, packets, net, steps):
    obs = codec.receive(packets)
    if obs is None:
        return np.broadcast_to(PRIOR, (len(packets), 6, 128)).copy(), None
    if net is None:
        return classical(arm, codec, obs)
    z = predict(net, arm, steps, codec.features(obs)).cpu().numpy()
    if codec.free:
        return (codec.rot.T @ time_signal(z, None)).astype(np.float32), None
    mu, l = unpack(obs[2])
    return time_signal(z, mu).astype(np.float32), l


def schedule(seed, n):
    rng = np.random.default_rng(seed)
    ii = rng.integers(n, size=STEPS*BS)
    mm = rng.choice(256, len(ii), p=(W+WEIGHT["primary"])/2)
    return ii, mm


def training_data(codec, tr, seed):
    pkt = codec.encode(tr)
    ii, mm = schedule(seed, len(tr))
    ff = np.zeros((len(ii), 762*3+27), np.float32)
    target = dct(codec.rot @ tr, codec.free)[ii].astype(np.float32)
    ok = np.ones(len(ii), np.float32)
    for m, ids in enumerate(IDS):
        take = np.flatnonzero(mm == m)
        if not len(take):
            continue
        obs = codec.receive(pkt[ii[take, None], ids])
        if obs is None:
            ok[take] = 0
        else:
            ff[take] = codec.features(obs)
    return ff, gpu(target), gpu(ok)


def fit(arm, steps, data, seed):
    net = network(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=.001)
    f, y, ok = data
    losses = []
    for j in range(STEPS):
        sl = slice(j*BS, (j+1)*BS)
        opt.param_groups[0]["lr"] = .0001+.0009*(1+math.cos(math.pi*j/STEPS))/2
        opt.zero_grad(set_to_none=True)
        z = predict(net, arm, steps, f[sl])
        loss = (((z-y[sl])**2).mean((1, 2))*ok[sl]).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        losses.append(float(loss.detach()))
        if j % 250 == 249:
            log(arm, steps, seed, j+1, np.mean(losses[-250:]))
    assert np.isfinite(losses).all()
    INFO.setdefault("training", {}).setdefault(arm, {})[seed] = np.mean(np.reshape(losses, (-1, 100)), 1)
    return net.eval()


@torch.no_grad()
def profile(cases, ca, warm, repeats, stage):
    packets = {a: c.encode(ca) for a, c, net, steps in cases}
    rng = np.random.default_rng(14003)
    # Shuffle paired cases to reduce drift. Include every erasure pattern.
    masks = np.hstack([rng.choice(256, warm), *[rng.permutation(256) for _ in range(repeats)]])
    samples = [[] for _ in cases]
    for i, m in enumerate(masks):
        for j in rng.permutation(len(cases)):
            a, c, net, steps = cases[j]
            pkt = packets[a][i % len(ca):i % len(ca)+1, IDS[m]]
            torch.cuda.synchronize()
            t = time.perf_counter_ns()
            decode(a, c, pkt, net, steps)
            torch.cuda.synchronize()
            dt = (time.perf_counter_ns()-t)/1e6
            if i >= warm:
                samples[j].append(dt)
    rows = []
    for (a, c, net, steps), values in zip(cases, samples):
        v = np.asarray(values)
        med, p99 = np.percentile(v, [50, 99])
        rows.append(dict(stage=stage, arm=a, steps=steps, n=len(v), median_ms=med, p99_ms=p99,
                         primary_median_ms=np.median(v[PRIMARY[masks[warm:]]]),
                         primary_p99_ms=np.percentile(v[PRIMARY[masks[warm:]]], 99)))
        log(stage, a, steps, med, p99)
    return rows


def tune(codecs, ca):
    net = network(14).eval()
    def bench(grid, name):
        return profile([(a, codecs[a], net, k) for a, k in [("IN", 3)]+[("OUT-efficient", i) for i in grid]],
                       ca, 48, 1, name)
    rows = bench([4, 8, 12], "pilot")
    slope = max(.01, (rows[-1]["median_ms"]-rows[1]["median_ms"])/8)
    k = 4+round((rows[0]["median_ms"]-rows[1]["median_ms"])/slope)
    k = max(4, min(24, k))
    refined = bench(range(max(4, k-2), k+3), "calibrate")
    target = refined[0]["median_ms"]
    best = min(refined[1:], key=lambda r: abs(r["median_ms"]/target-1))
    if best["median_ms"] > 1.05*target:
        below = [r for r in refined[1:] if r["median_ms"] <= target]
        if below:
            best = max(below, key=lambda r: r["steps"])
    return best["steps"], rows+refined


@torch.no_grad()
def evaluate(arm, codec, x, nets, steps):
    pkt = codec.encode(x)
    stats = np.zeros((len(x), 256, 2))
    errs = np.zeros(6)
    seed_losses = []
    for net in nets:
        losses = np.zeros_like(stats)
        for m, ids in enumerate(IDS):
            y, l = decode(arm, codec, pkt[:, ids], net, steps)
            if not codec.free and E[m] <= 5:
                assert l is not None
                c = gram(y.astype(float)-y.astype(float).mean(2, keepdims=True))
                errs[E[m]] = max(errs[E[m]], relative(c, l @ l.transpose(0, 2, 1)).max())
            if not codec.free and E[m] > 5:
                assert (y == PRIOR).all()
            residual = y-x
            losses[:, m, 0] = (residual**2).mean((1, 2))
            losses[:, m, 1] = (np.diff(residual, axis=2)**2).mean((1, 2))
        assert np.isfinite(losses).all()
        stats += losses/len(nets)
        seed_losses.append(np.einsum("nmi,m->i", losses, WEIGHT["primary"])/len(x))
        log("DEV", arm, seed_losses[-1], max(errs))
    INFO.setdefault("deployment_max_by_loss", {})[arm] = None if codec.free else errs
    INFO.setdefault("primary_seed_mse_diff", {})[arm] = seed_losses
    return stats


def summarize(stats, dv, sid, activity):
    windows, subjects, masks = [], [], []
    agg = {}
    for arm, values in stats.items():
        for regime, w in WEIGHT.items():
            bywin = np.einsum("nmi,m->ni", values, w)
            if regime == "primary":
                for row, (mse, diff) in zip(dv, bywin):
                    windows.append(dict(arm=arm, subject=sid[row], row0=row, activity=activity[row],
                                        mse=mse, diff_mse=diff))
            sub = np.stack([bywin[sid[dv] == s].mean(0) for s in DEV])
            agg[arm, regime] = sub
            for s, (mse, diff) in zip(DEV, sub):
                subjects.append(dict(arm=arm, regime=regime, subject=s, mse=mse, diff_mse=diff))
            masks.append(dict(arm=arm, regime=regime, n_masks=REG[regime].sum(), mass=W@REG[regime],
                              mse=sub[:, 0].mean(), diff_mse=sub[:, 1].mean()))
    table("per_window_primary.csv", windows)
    table("per_subject_metrics.csv", subjects)
    table("mask_regime_summary.csv", masks)
    table("by_mask.csv", [dict(arm=a, mask=m, losses=E[m], weight=W[m], burst=BURST[m],
                               mse=values[:, m, 0].mean(), diff_mse=values[:, m, 1].mean())
                          for a, values in stats.items() for m in MASK])
    boot = np.random.default_rng(14003).integers(6, size=(10000, 6))
    loso = np.array([np.delete(np.arange(6), i) for i in range(6)])

    def best(arms, regime):
        return min(arms, key=lambda a: agg[a, regime][:, 0].mean())

    def effect(a, reg="primary", j=0):
        b, y = agg[a, reg][:, j], agg["IN", reg][:, j]

        def ratio(idx):
            return 100*(1-y[idx].mean(-1)/b[idx].mean(-1))

        return dict(vs=a, gain=ratio(np.arange(6)), subject=100*(1-y/b), loso=ratio(loso),
                    ci=np.percentile(ratio(boot), [2.5, 97.5]))

    out = best(["OUT", "OUT-efficient"], "primary")
    free = best(FREE, "primary")
    effects = [effect(out), effect(out, j=1), effect(free), effect(best(FREE, "all"), "all")]
    INFO["effects_G2_G5"] = effects
    INFO["paired_positive"] = int(((effects[0]["subject"] > 0) & (effects[2]["subject"] > 0)).sum())
    INFO["all_primary_contrasts"] = {a: effect(a) for a in ARMS if a != "IN"}
    return effects


def main():
    global GPU, PRIOR, WIENER
    assert Path.cwd() == ROOT
    assert not sys.flags.optimize
    x, tr, ca, dv, sid, activity = load()
    PRIOR = x[tr].mean(0)
    WIENER = Wiener(x[tr])
    log("inputs", len(tr), len(ca), len(dv))
    codecs = calibrate(x[tr], x[ca])
    for c in set(codecs.values()):
        pkt = c.encode(x[ca][:4])
        reference = c.receive(pkt)
        for ids in IDS:
            obs = c.receive(pkt[:, ids])
            if len(ids) >= 6:
                for j in range(3):
                    # The free-codec context includes the actual survivor flags.
                    if j != 2 or not c.free:
                        assert np.array_equal(obs[j], reference[j])
            if not c.free and len(ids) >= 3:
                assert np.array_equal(obs[2], reference[2])
    save("calibration.json", INFO)
    GPU = time.perf_counter()
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    INFO["device"] = torch.cuda.get_device_name(0)
    INFO["versions"] = [sys.version, np.__version__, torch.__version__, torch.version.cuda]
    log(INFO["device"])
    efficient, latency = tune(codecs, x[ca])
    steps = {a: (efficient if a == "OUT-efficient" else 3 if a in NEURAL else 0) for a in ARMS}
    nets = {a: [] if a in NEURAL else [None] for a in ARMS}
    for seed in SEEDS:
        for first in ["IN"]+FREE:
            data = training_data(codecs[first], x[tr], seed)
            for a in (NEURAL[:4] if first == "IN" else [first]):
                nets[a].append(fit(a, steps[a], data, seed))
            del data
        save("fit_log.json", INFO["training"])
    log("Frozen", steps)
    checks = units(x[dv])
    stats = {a: evaluate(a, codecs[a], x[dv], nets[a], steps[a]) for a in ARMS}
    rows = profile([(a, codecs[a], nets[a][0], steps[a]) for a in ARMS], x[dv], 96, 4, "final")
    table("latency_profile.csv", latency+rows)
    torch.cuda.synchronize()
    gpu_s = time.perf_counter()-GPU
    effects = summarize(stats, dv, sid, activity)
    ratio = rows[2]["median_ms"]/rows[0]["median_ms"]
    err = max(max(v) for v in INFO["deployment_max_by_loss"].values() if v is not None)
    timing = dict(GPU_reserved_seconds=gpu_s, GPU_minutes=gpu_s/60,
                  CPU_seconds=time.process_time()-CPU, wall_seconds=time.perf_counter()-START)
    gates = [max(r["maximum"] for r in checks) < 1e-10 and err < 1e-4]
    gates += [e["gain"] >= threshold and e["ci"][0] > 0 for e, threshold in zip(effects, [3, 2, 2])]
    gates += [effects[3]["gain"] >= -1, INFO["paired_positive"] >= 5, rows[0]["p99_ms"] <= 20,
              abs(ratio-1) <= .05 and gpu_s <= 2700 and timing["CPU_seconds"] <= 1500]
    INFO.update(steps=steps, seeds=SEEDS, updates=STEPS, batch=BS, timing=timing, latency=rows,
                median_ratio=ratio, forbidden_reads=0, primary_mass=W@PRIMARY,
                gates={f"G{i+1}": bool(g) for i, g in enumerate(gates)},
                verdict="PASS" if all(gates) else "KILL",
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    save("summary_metrics.json", INFO)
    log(INFO["verdict"], INFO["gates"], timing)


if __name__ == "__main__":
    main()
