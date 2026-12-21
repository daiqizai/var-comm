"""Rank two NR link. s counts layer symbols. extra counts RV2 REs."""

import hashlib
import json
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import j0, ndtri

from arena_r1.dataset_r1 import HERE, dump

D, N_SB, N_RE = 2, 16, 1024
MCS_TABLE = [
    (2, 120),
    (2, 193),
    (2, 308),
    (2, 449),
    (2, 602),
    (4, 378),
    (4, 490),
    (4, 616),
    (6, 466),
    (6, 567),
    (6, 666),
    (6, 772),
    (6, 873),
]
M = MCS_TABLE
AWGN = tuple(f"AWGN_{s}dB" for s in range(0, 16, 3))
REGIMES = (
    *AWGN,
    *(f"TDLA_30kmh_{s}dB" for s in (6, 8, 10)),
    "TDLC_60kmh_8dB",
    "TDLC_120kmh_8dB",
    "StochBlockage_8dB",
    "StochBlockage_10dB",
)


def n_pilot(n_re, ratio=1 / 14):
    return max(8, 8 * round(n_re * ratio / 8))


N_PILOT = n_pilot(N_RE)
N_DATA = N_RE - N_PILOT
FULL = N_DATA * D


def seed(key):
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")


def dagger(a):
    return a.conj().swapaxes(-1, -2)


def rx(g, n):
    k = dagger(g) @ np.linalg.inv(g @ dagger(g) + n * np.eye(g.shape[-2]))
    u = 1 - np.diagonal(k @ g, axis1=-2, axis2=-1).real
    assert np.all((u > 0) & (u <= 1))
    return k, u


import ctypes
from functools import lru_cache

import py3gpp as nr
from py3gpp.nrDLSCHInfo import getCBSInfo, getZarray
from py3gpp.nrLDPCEncode import _load_basegraph

import subprocess

_so_path = HERE.parent / "runtime_r1/arena/nr_ldpc.so"
if not _so_path.exists():
    _so_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["gcc", "-O3", "-ffast-math", "-shared", "-fPIC", str(HERE / "nr.c"), "-o", str(_so_path)],
        check=True,
    )
try:
    lib = ctypes.CDLL(str(_so_path))
except OSError:
    _so_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["gcc", "-O3", "-ffast-math", "-shared", "-fPIC", str(HERE / "nr.c"), "-o", str(_so_path)],
        check=True,
    )
    lib = ctypes.CDLL(str(_so_path))
nms = lib.nms


def ptr(x):
    return ctypes.c_void_p(x.ctypes.data)


def crc(a, b=False):
    return lib.crc24(ptr(a), len(a), 0x1800063 if b else 0x1864CFB)


def append(a, b=False):
    return np.r_[a, np.unpackbits(np.frombuffer(crc(a, b).to_bytes(3, "big"), np.uint8))]


def cn(rng, shape):
    return (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(2)


import binascii


@lru_cache(None)
def cap(m, s=FULL):
    assert s % D == 0 and 0 < s <= 2 * 8192 and 0 <= m < len(M)
    q, r = M[m]
    # 38.214 TBS quantization. Supply the exact post-overhead number of RE.
    return nr.nrTBS({2: "QPSK", 4: "16QAM", 6: "64QAM"}[q], D, s // D, 1, r / 1024) // 8


def transport(payload):
    if len(payload) > 478:
        return append(np.unpackbits(np.frombuffer(payload, np.uint8)))
    crc16 = binascii.crc_hqx(payload, 0)
    return np.unpackbits(np.frombuffer(payload + crc16.to_bytes(2, "big"), np.uint8))


@lru_cache(None)
def code(m, s, d, extra=0):
    q, r = M[m]
    assert d == D and 0 <= extra <= 8192
    from py3gpp.nrDLSCHInfo import getBGNInfo

    info = getBGNInfo(8 * cap(m, s), r / 1024)
    B, bg = info["B"], info["BGN"]
    info = getCBSInfo(B, bg)
    z = int(info["Zc"])
    C = int(info["C"])
    cb = int(info["CBZ"])
    L = cb + int(info["Lcb"])
    a = _load_basegraph(next(i for i, g in enumerate(getZarray()) if z in g), bg)
    rows, cols = a.shape
    k = cols - rows
    pos = []
    start = [0]
    for row in a:
        for j in np.flatnonzero(row >= 0):
            pos.append(j * z + (np.arange(z) + int(row[j])) % z)
        start.append(len(pos))
    start = np.array(start, np.int32)
    pos = np.array(pos, np.int32)
    shift = int(a[1, k] if a[2, k] == -1 else a[2, k])
    idx = np.tile(np.arange(cols * z)[:, None], (1, C))
    idx[L : k * z] = -1
    mod = {2: "QPSK", 4: "16QAM", 6: "64QAM"}[q]
    groups = [
        nr.nrRateMatchLDPC(
            idx[2 * z :, :1],
            q * d * ((extra or s // d) // C + int(i >= C - (extra or s // d) % C)),
            2 if extra else 0,
            mod,
            1,
        ).astype(int)
        for i in range(C)
    ]
    return bg, z, C, cb, L, rows, cols, k, start, pos, shift, groups


def encodebits(payload, m, s, d, check=False, extra=0):
    bg, z, C, cb, L, rows, cols, k, start, pos, shift, groups = code(m, s, d, extra)
    assert len(payload) == cap(m, s)
    x = np.unpackbits(np.frombuffer(payload, np.uint8))
    block = transport(payload)
    if check:
        assert np.array_equal(block, nr.nrCRCEncode(x, "24A" if len(payload) > 478 else "16").ravel())
    words = []
    for a, idx in zip(np.pad(block, (0, C * cb - len(block))).reshape(C, -1), groups):
        w = np.zeros(cols * z, np.uint8)
        w[:L] = append(a, True) if C > 1 else a
        lib.parity(ptr(w), z, k, rows, ptr(start), ptr(pos), shift)
        words.append(w[idx])
    cw = np.concatenate(words)
    if check:
        seg = nr.nrCodeBlockSegmentLDPC(block, bg)
        # py3gpp infers the wrong lifting set for some short BG2 inputs.
        from py3gpp.nrLDPCEncode import _encode_thangaraj

        graph = _load_basegraph(next(i for i, g in enumerate(getZarray()) if z in g), bg)
        y = np.stack([_encode_thangaraj(graph, z, np.maximum(0, b)) for b in seg.T], 1).astype(int)
        y[: len(seg)][seg == -1] = -1
        y = y[2 * z :]
        if bg == 1 and z == 104:
            y = nr.nrLDPCEncode(seg, bg, algo="sionna")
        q = M[m][0]
        ref = np.concatenate(
            [
                nr.nrRateMatchLDPC(
                    y[:, i : i + 1],
                    len(g),
                    2 if extra else 0,
                    {2: "QPSK", 4: "16QAM", 6: "64QAM"}[q],
                    1,
                )
                for i, g in enumerate(groups)
            ]
        )
        assert np.array_equal(cw, ref), (m, s, d)
    return cw


def decodebits(ll, m, s, d, extra=0, ll2=None):
    bg, z, C, cb, L, rows, cols, k, start, pos, shift, groups = code(m, s, d)
    off = 0
    its = []
    blocks = []
    ok = True
    if extra:
        groups2 = code(m, s, d, extra)[-1]
        ll = np.concatenate(
            [
                np.r_[a, b]
                for a, b in zip(
                    np.split(ll, np.cumsum(list(map(len, groups)))[:-1]),
                    np.split(ll2, np.cumsum(list(map(len, groups2)))[:-1]),
                )
            ]
        )
        groups = [np.r_[a, b] for a, b in zip(groups, groups2)]
    for idx in groups:
        soft = (
            np.bincount(idx, weights=ll[off : off + len(idx)], minlength=cols * z)
            .clip(-1000, 1000)
            .astype(np.float32)
        )
        off += len(idx)
        soft[L : k * z] = 1000
        w = np.empty(cols * z, np.uint8)
        its.append(nms(ptr(soft), rows, cols, z, ptr(start), ptr(pos), 24, ptr(w)))
        if C > 1:
            ok &= crc(w[:L], True) == 0
        blocks.append(w[:cb])
    nbytes = cap(m, s)
    b = np.concatenate(blocks)[: nbytes * 8 + (24 if nbytes > 478 else 16)]
    data = np.packbits(b).tobytes()
    rem = crc(b) if nbytes > 478 else binascii.crc_hqx(data, 0)
    return data[:nbytes], bool(ok and rem == 0), its


@lru_cache(None)
def book(q):
    bits = np.arange(2 ** (q // 2))[:, None] >> np.arange(q // 2 - 1, -1, -1) & 1
    a = 1 - 2 * bits
    mag = 1
    for i in reversed(range(1, q // 2)):
        mag = 2 ** (q // 2 - i) - a[:, i] * mag
    return a[:, 0] * mag / np.sqrt({2: 2, 4: 10, 6: 42}[q]), bits


@lru_cache(None)
def scramble(n):
    # Fixed RNTI=1, cell ID 0, codeword 0.
    return nr.nrPRBS(1 << 15, n).astype(np.uint8)


BUDGETS = (512, 768, 1024, 1536, 2048, 4096, 8192)


@dataclass(frozen=True)
class Budget:
    n_re: int = 1024
    pilot_ratio: float = 1 / 14

    def __post_init__(self):
        if self.n_re not in BUDGETS or not 0 < self.pilot_ratio <= 0.25:
            raise ValueError("invalid grant or DMRS ratio")

    @property
    def n_pilot(self):
        return n_pilot(self.n_re, self.pilot_ratio)

    @property
    def n_data(self):
        return self.n_re - self.n_pilot

    @property
    def n1(self):
        return 24 * ((3 * self.n_data // 4 + 12) // 24)

    @property
    def n2(self):
        return self.n_data - self.n1

    def sizes(self, mode):
        return {
            "full": (D * self.n_data, 0),
            "first": (D * self.n1, 0),
            "ir": (D * self.n1, self.n2),
            "second": (D * self.n2, 0),
        }[mode]


MODES = ("full", "first", "ir", "second")


def check_codes():
    tests = []
    for n_re in BUDGETS:
        for mode in MODES:
            s, extra = Budget(n_re).sizes(mode)
            for m in range(len(M)):
                p = np.random.default_rng(100 * s + m).bytes(cap(m, s))
                ll = 20 * (1.0 - 2.0 * encodebits(p, m, s, D, True))
                ll2 = 20 * (1.0 - 2.0 * encodebits(p, m, s, D, True, extra)) if extra else None
                got, ok, _ = decodebits(ll, m, s, D, extra, ll2)
                assert ok and got == p, (n_re, mode, m)
                bg, z, C = code(m, s, D)[:3]
                tests.append(
                    dict(
                        n_re=n_re,
                        mode=mode,
                        mcs=m,
                        s=s,
                        tbs_bits=len(p) * 8,
                        bg=bg,
                        z=z,
                        C=C,
                        roundtrip=True,
                    )
                )
    return tests


def dispersion(gamma):
    """Complex AWGN dispersion per layer, bits squared per complex symbol."""
    return (1 - (1 + np.asarray(gamma, dtype=float)) ** -2) * np.log2(np.e) ** 2


def gamma_eff_miesm(gamma):
    return float(10 * np.log10(np.expm1(np.log1p(gamma).mean())))


def normal_bits(gamma, n_data, target=0.05):
    gamma = np.asarray(gamma, dtype=float)
    return n_data * (np.log2(1 + gamma)).sum(axis=-1).mean() + ndtri(target) * np.sqrt(
        n_data * dispersion(gamma).sum(axis=-1).mean()
    )


def offset_db(m, s, extra, threshold):
    g = brentq(lambda x: normal_bits(np.full((1, D), x), s // D + extra) - 8 * cap(m, s), 1e-10, 1e4)
    return threshold - 10 * np.log10(g)


def transmit_awgn(p, m, s, d, ch, extra=0, offset=0):
    start = s // d if extra else offset
    length = extra or s // d
    assert len(p) <= cap(m, s) and start >= 0 and start + length <= Budget(ch.n_re).n_data
    q = M[m][0]
    bits = encodebits(p.ljust(cap(m, s), b"\0"), m, s, d, False, extra)
    mask = scramble(len(bits))
    const, label = book(q)
    iq = const[
        (bits ^ mask).reshape(-1, q // 2, 2).transpose(0, 2, 1) @ (1 << np.arange(q // 2 - 1, -1, -1))
    ]
    x = (iq[:, 0] + 1j * iq[:, 1]).reshape(-1, d).T
    noise = cn(np.random.default_rng(ch.key), (Budget(ch.n_re).n_data, len(ch.g))).T
    y = ch.g @ x + np.sqrt(ch.noise) * noise[:, start : start + length]
    k, u = rx(ch.g_hat, ch.noise + ch.err_var)
    z = (k @ y / (1 - u[:, None])).T.ravel()
    dist = (np.stack([z.real, z.imag], 1)[:, :, None] - const) ** 2
    ll = np.stack([dist[:, :, a == 1].min(2) - dist[:, :, a == 0].min(2) for a in label.T], 1)
    ll = ll.reshape(-1, d, q) * ((1 - u) / u)[None, :, None]
    return ll.ravel() * (1.0 - 2.0 * mask)


def calibrate_one(pair):
    n_re, mode, m = pair
    file = HERE.parent / "runtime_r1/arena" / f"awgn400_{n_re}_{mode}_{m}.json"
    if file.exists():
        return json.loads(file.read_text())
    b = Budget(n_re)
    s, extra = b.sizes(mode)
    # Preserve the fixed pilot study seed namespace without reading any clips.
    namespace = ",".join(["AWGN"] * 10)
    rng = np.random.default_rng(seed("cal|" + namespace + f"|{s}|{m}"))
    samples = [(rng.bytes(cap(m, s)), seed(f"cal|AWGN|{i}|{s}|{m}")) for i in range(400)]
    g = np.eye(4, D, dtype=complex)
    curve = []

    def failures(db, n):
        count = undetected = 0
        for p, key in samples[:n]:
            ch = Calibration(g, 10 ** (-db / 10), key, n_re)
            ll = transmit_awgn(p, m, s, D, ch, offset=b.n1 if mode == "second" else 0)
            ll2 = transmit_awgn(p, m, s, D, ch, extra) if extra else None
            got, ok, _ = decodebits(ll, m, s, D, extra, ll2)
            undetected += int(ok and got != p)
            count += not ok or got != p
        curve.append(dict(db=db, trials=n, nack=count, undetected=undetected))
        return count > n * 0.05

    lo, hi = -12.0, 24.0
    for _ in range(6):
        mid = (lo + hi) / 2
        if failures(mid, 40):
            lo = mid
        else:
            hi = mid
    lo, hi = lo - 0.5, hi + 0.5
    while failures(hi, 400):
        hi += 0.5
    while not failures(lo, 400):
        lo -= 0.5
    while hi - lo > 0.05:
        mid = (lo + hi) / 2
        if failures(mid, 400):
            lo = mid
        else:
            hi = mid
    print(n_re, mode, m, hi, flush=True)
    row = dict(
        n_re=n_re,
        mode=mode,
        s=s,
        m=m,
        threshold=hi,
        delta_ldpc_db=offset_db(m, s, extra, hi),
        lower=lo,
        curve=curve,
    )
    dump(HERE.parent / "runtime_r1/arena" / f"awgn400_{n_re}_{mode}_{m}.json", row)
    return row


def calibrate():
    from multiprocessing import Pool

    pairs = [(b, mode, m) for m in reversed(range(len(M))) for b in reversed(BUDGETS) for mode in MODES]
    for n in {Budget(b).sizes(mode)[0] * q for b, mode, _ in pairs for q in (2, 4, 6)}:
        scramble(n)
    with Pool(18) as pool:
        rows = pool.map(calibrate_one, pairs, chunksize=1)
    tables = {
        b: {
            mode: [r["threshold"] for r in reversed(rows) if r["n_re"] == b and r["mode"] == mode]
            for mode in MODES
        }
        for b in BUDGETS
    }
    dump(
        HERE / "mcs_cal_r1.json",
        dict(
            channel="AWGN",
            samples=400,
            resolution_db=0.05,
            mcs=M,
            target_bler=0.05,
            tables=tables,
            measurements=rows,
        ),
    )


@dataclass
class Calibration:
    g: np.ndarray
    noise: float
    key: int
    n_re: int
    err_var: float = 0.0

    @property
    def g_hat(self):
        return self.g


# TR 38.901 Tables 7.7.2-1 and 7.7.2-3, normalized delay and dB.
TDLA = [
    (0.0, -13.4),
    (0.3819, 0.0),
    (0.4025, -2.2),
    (0.5868, -4.0),
    (0.461, -6.0),
    (0.5375, -8.2),
    (0.6708, -9.9),
    (0.575, -10.5),
    (0.7618, -7.5),
    (1.5375, -15.9),
    (1.8978, -6.6),
    (2.2242, -16.7),
    (2.1718, -12.4),
    (2.4942, -15.2),
    (2.5119, -10.8),
    (3.0582, -11.3),
    (4.081, -12.7),
    (4.4579, -16.2),
    (4.5695, -18.3),
    (4.7966, -18.9),
    (5.0066, -16.6),
    (5.3043, -19.9),
    (9.6586, -29.7),
]
TDLC = [
    (0.0, -4.4),
    (0.2099, -1.2),
    (0.2219, -3.5),
    (0.2329, -5.2),
    (0.2176, -2.5),
    (0.6366, 0.0),
    (0.6448, -2.2),
    (0.656, -3.9),
    (0.6584, -7.4),
    (0.7935, -7.1),
    (0.8213, -10.7),
    (0.9336, -11.1),
    (1.2285, -5.1),
    (1.3083, -6.8),
    (2.1704, -8.7),
    (2.7105, -13.2),
    (4.2589, -13.9),
    (4.6003, -13.9),
    (5.4902, -15.8),
    (5.6077, -17.1),
    (6.3065, -16.0),
    (6.6374, -15.7),
    (7.0427, -21.6),
    (8.6523, -22.8),
]


def doppler(kmh, interval=0.002, d=1, fc=3.5e9):
    fd = kmh / 3.6 * fc / 3e8
    return fd, fd * interval, float(j0(2 * np.pi * fd * interval * d))


def spatial(n, r):
    return r ** np.abs(np.subtract.outer(np.arange(n), np.arange(n)))


def frequency_response(profile, scs_khz=30, n_prb=None):
    # Evaluate the fractional-delay Fourier sum directly at PRB-group centers.
    if n_prb is None:
        n_prb = {15: 52, 30: 24}[scs_khz]
    hz = n_prb * 12 * scs_khz * 1000
    f = (np.arange(N_SB) + 0.5 - N_SB / 2) * hz / N_SB
    delay, power = np.array({"A": TDLA, "C": TDLC}[profile]).T
    power = 10 ** (power / 10)
    delay *= dict(A=100e-9, C=300e-9)[profile]
    return np.exp(-2j * np.pi * np.outer(f, delay)) * np.sqrt(power / power.sum())


def fading(gen, count, nr_rx, fdT, profile, scs_khz, n_prb=None):
    A = frequency_response(profile, scs_khz, n_prb)
    # Exact sampled Clarke process at every lag, including negative correlations.
    C = j0(2 * np.pi * fdT * np.subtract.outer(np.arange(count), np.arange(count)))
    eig, U = np.linalg.eigh(C)
    z = (U * np.sqrt(eig.clip(0))) @ cn(gen, (count, len(A.T) * nr_rx * 8))
    taps = z.reshape(count, -1, nr_rx, 8)
    lr = np.linalg.cholesky(spatial(nr_rx, 0.4))
    lt = np.linalg.cholesky(spatial(8, 0.6))
    taps = lr @ taps @ lt.T
    # Project physical taps onto the 16-point fractional-delay impulse basis
    # before the OFDM FFT. No delay rounding even for sub-sample paths.
    basis = np.fft.ifft(A, axis=0)
    impulse = basis @ taps.reshape(count, len(A.T), -1)
    return np.fft.fft(impulse, axis=1).reshape(count, N_SB, nr_rx, 8), A @ dagger(A)


def blockage(gen, count):
    loss = np.zeros((count, N_SB))
    t = 0
    while t < count:
        t += gen.geometric(1 / 18) - 1
        duration = gen.integers(2, 10)
        loss[t : t + duration] = gen.uniform(7, 15) + gen.uniform(-3, 3) * np.linspace(-1, 1, N_SB)
        t += duration
    return loss


def estimate(g, v, Rf, noise, n, gen, awgn=False):
    """LMMSE for the precoded channel with orthogonal layer pilots.

    Pilot REs carry one unit-energy layer. Receive eigenmodes are independent.
    Repeated observations of one band/layer are averaged before estimation.
    """
    nr_rx = g.shape[1]
    # Uniformly distribute pilot pairs including sparse 1/64 grants.
    bands = ((np.arange(n // 2) + 0.5) * N_SB / (n // 2)).astype(int)
    counts = np.repeat(np.bincount(bands, minlength=N_SB), D)
    idx = np.flatnonzero(counts)
    nv = noise / counts[idx]
    vec = v.transpose(0, 2, 1).reshape(-1, 8)
    if awgn:
        prior = np.kron(np.ones((N_SB, N_SB)), np.eye(D)) / nr_rx
        rr = np.eye(nr_rx)
    else:
        prior = (vec @ spatial(8, 0.6) @ vec.conj().T / D) * np.kron(Rf, np.ones((D, D)))
        rr = spatial(nr_rx, 0.4)
    e, U = np.linalg.eigh(rr)
    x = (U.T @ g).transpose(1, 0, 2).reshape(nr_rx, -1)
    obs = x[:, idx] + np.sqrt(nv) * cn(gen, (nr_rx, len(idx)))
    R = e[:, None, None] * prior
    cross = R[:, :, idx]
    W = dagger(np.linalg.solve(cross[:, idx, :] + np.diag(nv), dagger(cross)))
    hat = (W @ obs[..., None])[..., 0].reshape(nr_rx, N_SB, D).transpose(1, 0, 2)
    err = np.diagonal(R - W @ dagger(cross), axis1=1, axis2=2).real.reshape(nr_rx, N_SB, D).sum(-1).T
    return U @ hat, (U * err[:, None, :]) @ U.T


def mmse(g, cov):
    W = dagger(g) @ np.linalg.inv(g @ dagger(g) + cov)
    gain = np.diagonal(W @ g, axis1=1, axis2=2).real.clip(1e-14, 1 - 1e-14)
    return W / gain[:, :, None], gain / (1 - gain)


def eff_db(g, n):
    return gamma_eff_miesm(mmse(g, n * np.eye(g.shape[-2]))[1])


@dataclass
class Channel:
    h: np.ndarray
    v: np.ndarray
    g: np.ndarray
    g_hat: np.ndarray
    noise: float
    error_cov: np.ndarray
    predicted_gamma: np.ndarray
    rho: float
    key: int
    snr: float
    budget: Budget
    shadow_db: np.ndarray

    @property
    def n_re(self):
        return self.budget.n_re

    @property
    def predicted_db(self):
        return gamma_eff_miesm(self.predicted_gamma)

    @property
    def actual_db(self):
        return gamma_eff_miesm(self.gamma)

    @property
    def err_var(self):
        return np.trace(self.error_cov, axis1=1, axis2=2).real / self.g.shape[1]

    @property
    def gamma(self):
        return self.equalizer()[1]

    def equalizer(self):
        return mmse(self.g_hat, self.noise * np.eye(self.g.shape[1]) + self.error_cov)


def generate_channel_trace(
    name,
    regime,
    T=120,
    n_re=1024,
    nr_rx=4,
    rx_csi="pilot_lmmse",
    gop=None,
    seed_idx=0,
    K1_delay=1,
    T_csi=0.002,
    pilot_ratio=1 / 14,
    scs_khz=30,
    speed_kmh=None,
    n_prb=None,
):
    if regime not in REGIMES or nr_rx not in (2, 4) or rx_csi not in ("pilot_lmmse", "ideal"):
        raise ValueError((regime, nr_rx, rx_csi))
    if K1_delay not in (1, 2, 3) or seed_idx not in range(5) or T_csi <= 0:
        raise ValueError("trace parameters")
    b = Budget(n_re, pilot_ratio)
    db = float(regime.split("_")[-1][:-2])
    noise = 10 ** (-db / 10)
    key = f"{name}|{seed_idx}"
    gen = np.random.default_rng(seed(key + "|fading"))
    # Fixed burn-in for paired comparisons at all three CSI delays.
    count = T + 3
    fixed = regime in AWGN
    shadow = np.zeros((count, N_SB))
    if fixed:
        H = np.broadcast_to(np.sqrt(D) * np.eye(nr_rx, 8, dtype=complex), (count, N_SB, nr_rx, 8))
        Rf = np.ones((N_SB, N_SB))
        rho = 1.0
    else:
        speed = 30 if regime.startswith("Stoch") else int(regime.split("_")[1][:-3])
        _, fdT, rho = doppler(speed if speed_kmh is None else speed_kmh, T_csi, K1_delay)
        H, Rf = fading(
            gen, count, nr_rx, fdT, "C" if regime.startswith("TDLC") else "A", scs_khz, n_prb
        )
        if regime.startswith("Stoch"):
            shadow = blockage(np.random.default_rng(seed(key + "|block")), count)
            H *= 10 ** (-shadow[:, :, None, None] / 20)
    trace = []
    for t in range(3, count):
        past = H[t - K1_delay]
        v = dagger(np.linalg.svd(past, full_matrices=False)[2])[..., :D]
        pred = mmse(past @ v / np.sqrt(D), noise * np.eye(nr_rx))[1]
        g = H[t] @ v / np.sqrt(D)
        if rx_csi == "ideal":
            est, cov = g, np.zeros((N_SB, nr_rx, nr_rx))
        else:
            est, cov = estimate(
                g, v, Rf, noise, b.n_pilot, np.random.default_rng(seed(f"{key}|pilot|{t}")), fixed
            )
        trace.append(
            Channel(H[t], v, g, est, noise, cov, pred, rho, seed(f"{key}|air|{t}"), db, b, shadow[t])
        )
    return trace


def transmit(p, m, s, d, ch, extra=0, offset=0):
    start = s // d if extra else offset
    length = extra or s // d
    if len(p) > cap(m, s) or start < 0 or start + length > ch.budget.n_data:
        raise ValueError("grant exceeded")
    q = M[m][0]
    bits = encodebits(p.ljust(cap(m, s), b"\0"), m, s, d, False, extra)
    mask = scramble(len(bits))
    const, label = book(q)
    iq = const[
        (bits ^ mask).reshape(-1, q // 2, 2).transpose(0, 2, 1) @ (1 << np.arange(q // 2 - 1, -1, -1))
    ]
    x = (iq[:, 0] + 1j * iq[:, 1]).reshape(-1, d, 1)
    idx = np.arange(start, start + length) % N_SB
    noise = cn(np.random.default_rng(ch.key), (ch.budget.n_data, ch.g.shape[1], 1))
    y = ch.g[idx] @ x + np.sqrt(ch.noise) * noise[start : start + length]
    W, gamma = ch.equalizer()
    z = (W[idx] @ y).ravel()
    dist = (np.stack([z.real, z.imag], 1)[:, :, None] - const) ** 2
    ll = np.stack([dist[:, :, a == 1].min(2) - dist[:, :, a == 0].min(2) for a in label.T], 1)
    return (ll.reshape(-1, d, q) * gamma[idx, :, None]).ravel() * (1.0 - 2.0 * mask)


def feedback(name, regime, t, eps_n2a=0.0, eps_a2n=0.0, seed_idx=0):
    if not 0 <= eps_a2n <= 1 or not 0 <= eps_n2a <= 1:
        raise ValueError("probability")
    u = np.random.default_rng(seed(f"{name}|{regime}|{t}|{seed_idx}|fb")).random(2)
    return tuple((bool(x < eps_n2a), bool(x < eps_a2n)) for x in u)


def observe(ack, errors):
    flip = errors[int(ack)] if isinstance(errors, tuple) else errors
    return bool(ack) ^ bool(flip)


def air(p, m, ch, ir=False, *, mode=None, flips=(False, False)):
    """Final base CRC, TX observation and charged REs. Preserve a successful RV0."""
    b = ch.budget
    mode = mode or ("ir" if ir else "full")
    s, extra = b.sizes(mode)
    ll = transmit(p, m, s, D, ch, offset=b.n1 if mode == "second" else 0)
    got, ok, _ = decodebits(ll, m, s, D)
    first = ok
    tx_first = observe(first, flips[0])
    retry = bool(extra and not tx_first)
    if retry:
        ll2 = transmit(p, m, s, D, ch, extra)
        decoded, rescued, _ = decodebits(ll, m, s, D, extra, ll2)
        if not first:
            got, ok = decoded, rescued
    undetected = bool(ok and got != p.ljust(cap(m, s), bytes(1)))
    return dict(
        ack=ok,
        undetected=undetected,
        first=first,
        tx_first=tx_first,
        retry=retry,
        tx_ack=(observe(ok, flips[1])) if retry else tx_first,
        data_re=s // D + extra * retry,
        got=got if ok else None,
    )


@lru_cache(None)
def thresholds(ir=False, n_re=1024, mode=None):
    cal = json.loads((HERE / "mcs_cal_r1.json").read_text())
    assert cal["mcs"] == list(map(list, M))
    return np.asarray(cal["tables"][str(n_re)][mode or ("ir" if ir else "full")])


@lru_cache(None)
def delta_ldpc(m, n_re=1024, mode="full"):
    s, extra = Budget(n_re).sizes(mode)
    return offset_db(m, s, extra, thresholds(n_re=n_re, mode=mode)[m])


if __name__ == "__main__":
    calibrate()
