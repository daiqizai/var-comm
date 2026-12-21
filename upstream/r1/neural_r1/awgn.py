"""Pure complex AWGN calibration. py3gpp coding and rate matching, local LDPC NMS."""
import os, ctypes, subprocess, json
from pathlib import Path
from multiprocessing import Pool
from functools import lru_cache
import numpy as np
import py3gpp as nr
from py3gpp.nrDLSCHInfo import getBGNInfo, getZarray
from py3gpp.nrLDPCEncode import _load_basegraph, _encode_thangaraj
from neural_r1.fbl_theory import MCS

libpath = Path(os.environ['W']) / 'nms.so'


def book(q):
    bits = np.arange(2**(q // 2))[:, None] >> np.arange(q // 2 - 1, -1, -1) & 1
    a = 1 - 2 * bits
    mag = 1
    for i in reversed(range(1, q // 2)):
        mag = 2**(q // 2 - i) - a[:, i] * mag
    return a[:, 0] * mag / np.sqrt({2: 2, 4: 10, 6: 42}[q]), bits


@lru_cache(None)
def scramble(n):
    # Fixed RNTI=1, cell ID 0, codeword 0.
    return nr.nrPRBS(1 << 15, n).astype(np.uint8)


def ptr(x):
    return ctypes.c_void_p(x.ctypes.data)


def sample(m):
    lib = ctypes.CDLL(str(libpath))
    rng = np.random.default_rng(8181 + m)
    q, r = MCS[m]
    mod = {2: 'QPSK', 4: '16QAM', 6: '64QAM'}[q]
    n1, n2 = 756, 252
    k = int(nr.nrTBS(mod, 2, n1, 1, r / 1024))
    bg = getBGNInfo(k, r / 1024)['BGN']
    bits = rng.integers(0, 2, k, dtype=np.uint8)
    block = nr.nrCRCEncode(bits, '24A' if k > 3824 else '16').ravel()
    seg = nr.nrCodeBlockSegmentLDPC(block, bg)
    assert seg.shape[1] == 1
    z = len(seg) // (22 if bg == 1 else 10)
    graph = _load_basegraph(next(i for i, g in enumerate(getZarray()) if z in g), bg)
    word = _encode_thangaraj(graph, z, np.maximum(0, seg[:, 0])).astype(np.uint8)
    start = [0]
    pos = []
    for row in graph:
        for j in np.flatnonzero(row >= 0):
            pos.append(j * z + (np.arange(z) + int(row[j])) % z)
        start.append(len(pos))
    start = np.array(start, np.int32)
    pos = np.array(pos, np.int32)
    idx = np.arange(len(word))
    idx[:len(seg)][seg[:, 0] < 0] = -1
    const, label = book(q)

    def prepare(n, rv):
        ids = nr.nrRateMatchLDPC(idx[2 * z:, None], 2 * n * q, rv, mod, 1).astype(int)
        mask = scramble(len(ids))
        iq = const[(word[ids] ^ mask).reshape(-1, q // 2, 2).transpose(0, 2, 1)
                   @ (1 << np.arange(q // 2 - 1, -1, -1))]
        return ids, mask, iq

    a, b = prepare(n1, 0), prepare(n2, 2)

    def llr(data, noise):
        ids, mask, iq = data
        y = iq + rng.normal(size=iq.shape) * np.sqrt(noise / 2)
        dist = (y[:, :, None] - const)**2
        ll = np.stack(
            [dist[:, :, col == 1].min(2) - dist[:, :, col == 0].min(2) for col in label.T], 1)
        return np.bincount(ids, weights=ll.ravel() * (1. - 2. * mask) / noise, minlength=len(word))

    def fails(ll):
        v = ll.astype(np.float32)
        v[idx < 0] = 1000
        return lib.errors(ptr(v), z, len(graph), ptr(start), ptr(pos), ptr(word), len(block))

    assert not fails(llr(a, .001))

    def point(db, ir, N):
        noise = 10**(-db / 10)
        count = 0
        for _ in range(N):
            v = llr(a, noise)
            if ir: v += llr(b, noise)
            count += fails(v)
        return dict(db=db, trials=N, errors=count)

    rows = []
    for ir in (False, True):
        lo, hi = -14., 26.
        for _ in range(7):
            mid = (lo + hi) / 2
            if point(mid, ir, 12)['errors'] >= 6: lo = mid
            else: hi = mid
        curve = [
            point((lo + hi) / 2 + d, ir, 240)
            for d in (-2, -1, -.6, -.3, -.15, 0, .15, .3, .6, 1, 2)
        ]
        rows.append(dict(m=m, ir=ir, k=k, n=n1 + n2 * ir, curve=curve))
    print(m, flush=True)
    return rows


if __name__ == '__main__':
    subprocess.run(['gcc', '-O3', '-shared', '-fPIC', 'nms.c', '-lm', '-o', libpath], check=True)
    with Pool(6) as pool:
        data = sum(pool.map(sample, range(len(MCS))), [])
    Path('awgn_r1.json').write_text(json.dumps(data, indent=2) + '\n')
