"""Orthogonal circular TDAC and self-contained, fixed-budget Bark MDCT packets."""

import numpy as np
from scipy.fft import dct, idct

N = 480
H = N // 2
WINDOW = np.sin(np.pi * (np.arange(2 * N) + 0.5) / (2 * N))
# Approximate equal Bark steps, with explicit splits at 4 and 8 kHz.
EDGES = np.array([0, 6, 12, 19, 26, 34, 44, 56, 70, 88, 110, 136, 160, 203, 256, 320, 480])
WIDTH = np.diff(EDGES)
DIMS = np.tile(4 * WIDTH, 25)
START = np.cumsum(DIMS) - DIMS
INDEX = np.ceil(np.log2(DIMS)).astype(int)
ORDER = np.concatenate(
    [np.arange(1920).reshape(4, N)[:, start:end].ravel() for start, end in zip(EDGES, EDGES[1:])]
)
ORDER = (ORDER + 1920 * np.arange(25)[:, None]).ravel()
MODES = ("T_Energy", "T_Mask")
SIZES = (375, 750, 1500)
CEP = np.array([6, 5, 4, 3, 3, 3, 2, 2])
BITS = np.r_[1, 11, 8, np.tile(CEP, 25)]
# Forward spreading is shallower on the high-frequency side.
DIST = np.subtract.outer(np.arange(16), np.arange(16))
SPREAD = np.where(DIST >= 0, 0.34**DIST, 0.15 ** (-DIST))
FLOOR = 1e-9 * (1 + ((EDGES[1:] + EDGES[:-1]) / 640) ** 4)
STEPS = np.array([1.0, 5.0, 7.0, 9.0, 8.0, 7.0, 12.0, 11.0])


def mdct(x):
    """100 sine-windowed 960-sample blocks. The last overlaps the first."""
    x = np.asarray(x, dtype=np.float64)
    if x.shape != (48000,) or not np.isfinite(x).all():
        raise ValueError("invalid clip")
    blocks = x.reshape(100, N)
    a, b, c, d = np.split(np.c_[blocks, np.roll(blocks, -1, axis=0)] * WINDOW, 4, axis=1)
    return dct(np.c_[-c[:, ::-1] - d, a - b[:, ::-1]], type=4, norm="ortho")


def imdct(coef):
    p, q = np.split(idct(coef, type=4, norm="ortho"), 2, axis=1)
    z = np.c_[q, -q[:, ::-1], -p[:, ::-1], -p] * WINDOW
    return (z[:, :N] + np.roll(z[:, N:], 1, axis=0)).ravel()


def _write(values, widths):
    # Network bit order, concatenating variable-width unsigned fields.
    offset = np.cumsum(widths)
    ids = np.repeat(np.arange(len(values)), widths)
    shifts = offset[ids] - 1 - np.arange(len(ids))
    return np.packbits((values[ids] >> shifts) & 1).tobytes()


def _read(data, widths):
    end = np.cumsum(widths)
    if end[-1] != len(data) * 8 or widths.min() < 1:
        raise ValueError("inconsistent bit ledger")
    shifts = end.repeat(widths) - 1 - np.arange(end[-1])
    return np.add.reduceat(
        np.unpackbits(np.frombuffer(data, "u1")).astype(int) << shifts, end - widths
    )


def _header(x, mode):
    power = np.add.reduceat(x * x, START) / DIMS
    db = 10 * np.log10(power.reshape(25, 16) + 1e-18)
    cep = dct(db, norm="ortho")[:, :8]
    top = int(np.clip(np.rint(cep[:, 0].max() * 2) + 1536, 0, 2047))
    gain = int(np.clip(np.rint(200 + 20 * np.log10(np.mean(x * x) + 1e-18)), 0, 255))
    q = np.rint(cep / STEPS + (1 << (CEP - 1)))
    q[:, 0] = np.rint(((top - 1536) / 2 - cep[:, 0]) * 63 / (4 * 144))
    return _write(
        np.r_[MODES.index(mode), top, gain, q.clip(0, (1 << CEP) - 1).astype(int).ravel()], BITS
    )


def _layout(header, size, mode):
    fields = _read(header, BITS)
    kind, top, gain = fields[:3]
    if mode is not None and mode != MODES[kind]:
        raise ValueError("mode mismatch")
    q = fields[3:].reshape(25, 8)
    cep = (q - (1 << (CEP - 1))) * STEPS
    cep[:, 0] = (top - 1536) / 2 - q[:, 0] * 4 * 144 / 63
    rms = 10 ** (idct(cep, n=16, norm="ortho").ravel() / 20)
    energy = rms**2 * DIMS
    budget = (size - 90) * 8
    cap = 8 * DIMS
    if kind:
        # Reverse water filling for sum_b E_b 2^(-2 bits_b/n_b) / M_b.
        density = (energy / DIMS).reshape(25, 16)
        mask = FLOOR + 0.08 * density.mean() + 0.25 * (density @ SPREAD.T)
        priority = 0.5 * np.log2(energy / (DIMS * mask.ravel()))
        lo, hi = priority.min() - 9, priority.max()
        for _ in range(40):
            level = (lo + hi) / 2
            ideal = np.clip((priority - level) * DIMS, 0, cap)
            if ideal.sum() > budget:
                lo = level
            else:
                hi = level
    else:
        ideal = budget * energy / energy.sum()
        while np.any(ideal > cap):
            full = ideal >= cap
            ideal[full] = cap[full]
            ideal[~full] = (budget - cap[full].sum()) * energy[~full] / energy[~full].sum()
    # Pool fractional pulses into complete signed positions, then use largest
    # remainders for integer precision. No map or unused padding is transmitted.
    active = ideal >= (INDEX + 1) * 0.5
    if not active.any():
        active[np.argmax(ideal)] = True
    order = np.argsort(-ideal, kind="stable")
    while cap[active].sum() < budget:
        active[order[~active[order]][0]] = True
    minimum = active * (INDEX + 1)
    if minimum.sum() > budget:
        active[order[np.cumsum(minimum[order]) > budget]] = False
        minimum = active * (INDEX + 1)
    bits = np.clip(ideal, minimum, cap) * active
    for _ in range(len(bits)):
        delta = budget - bits.sum()
        if abs(delta) < 1e-7:
            break
        room = (cap * active - bits) if delta > 0 else bits - minimum
        weights = np.where(room > 1e-9, np.maximum(ideal, 0.001), 0.0)
        bits += np.sign(delta) * np.minimum(room, abs(delta) * weights / weights.sum())
    count = np.floor(bits).astype(int)
    left = budget - count.sum()
    count[np.argsort(count - bits, kind="stable")[:left]] += 1
    assert count.sum() == budget and (count >= minimum).all()
    # Sparse cells send the largest signed pulses. At high rates switch to
    # scalar deadzone quantization in implicit coefficient order.
    dense = count >= 3 * DIMS
    pulses = np.where(dense, DIMS, np.where(active, np.maximum(1, count // (INDEX + 3)), 0))
    ids = np.repeat(np.arange(400), pulses)
    rank = np.arange(len(ids)) - np.repeat(np.cumsum(pulses) - pulses, pulses)
    posbits = np.where(dense[ids], 0, INDEX[ids])
    widths = count[ids] // pulses[ids] + (rank < count[ids] % pulses[ids])
    magbits = widths - posbits - 1
    # Peak scale accounts for the within-cell order statistic.
    scale = rms[ids] * np.where(posbits > 0, np.sqrt(2 * np.log(DIMS[ids] / (rank + 0.5))), 2.8)
    return ids, rank, widths, posbits, magbits, scale


def pack_mdct(x, budget_bytes, mode):
    if budget_bytes not in SIZES:
        raise ValueError("bad budget")
    z = mdct(x).ravel()[ORDER]
    header = _header(z, mode)
    ids, rank, widths, posbits, mb, scale = _layout(header, budget_bytes, mode)
    pos = rank.copy()
    sparse = posbits > 0
    for i in np.unique(ids[sparse]):
        loc = np.flatnonzero(ids == i)
        block = z[START[i] : START[i] + DIMS[i]]
        pos[loc] = np.argsort(-np.abs(block), kind="stable")[: len(loc)]
    val = z[START[ids] + pos]
    # A single magnitude level implicitly transmits the estimated peak.
    levels = (1 << mb) - 1
    mag = np.rint(np.abs(val) * levels / (1.55 * scale)).clip(0, levels).astype(int)
    words = ((np.where(sparse, pos, 0) * 2 + (val < 0)) << mb) | mag
    packet = header + _write(words, widths)
    assert len(header) == 90 and len(packet) == budget_bytes
    return packet


def unpack_mdct(packet, mode=None):
    if len(packet) not in SIZES:
        raise ValueError("bad packet length")
    ids, rank, widths, posbits, mb, scale = _layout(packet[:90], len(packet), mode)
    words = _read(packet[90:], widths)
    pos = np.where(posbits > 0, words >> (mb + 1), rank)
    if np.any(pos >= DIMS[ids]):
        raise ValueError("bad pulse index")
    levels = (1 << mb) - 1
    mag = np.where(levels, (words & levels) * 1.55 / np.maximum(levels, 1), 1.0)
    z = np.zeros(48000)
    z[ORDER[START[ids] + pos]] = scale * mag * (1 - 2 * ((words >> mb) & 1))
    gain = ((packet[1] & 15) << 4) | (packet[2] >> 4)
    if not gain:
        return z * 0.0
    z *= 10 ** ((gain - 200) / 40) / max(np.sqrt(np.mean(z * z)), 1e-20)
    return imdct(z.reshape(100, N))
