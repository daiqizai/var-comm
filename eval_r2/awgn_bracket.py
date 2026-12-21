"""Independent rank-2 AWGN link trials with frozen RV0 and combined offsets."""

import json
from pathlib import Path
from multiprocessing import Pool
import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtri
from arena_r1 import phy_r1 as phy
from neural_r1.fbl_theory import ppv, offsets, MCS

HERE = Path(__file__).resolve().parent
CACHE = HERE / "runtime/ppv"
PAIRS = [(4096, 1368), (6144, 1904)]
EDGES = [(192, 64), (6080, 2112), (8192, 0)]
assert MCS == phy.M


def experiment(job):
    n1, n2, m = job
    path = CACHE / f"{n1}_{n2}_{m}.json"
    if path.exists():
        return json.loads(path.read_text())
    payload_rng, pilot, test = [
        np.random.default_rng(s)
        for s in np.random.SeedSequence([20261216, *job]).spawn(3)
    ]
    s = 2 * n1
    data = payload_rng.bytes(phy.cap(m, s))
    bits = 8 * len(data)
    q = MCS[m][0]
    const, label = phy.book(q)

    # Same fixed TB per curve as R1. Rate matching includes segmented TBs.
    def prepare(extra):
        cw = phy.encodebits(data, m, s, 2, True, extra)
        mask = phy.scramble(len(cw))
        a = (cw ^ mask).reshape(-1, q // 2, 2).transpose(0, 2, 1)
        iq = const[a @ (1 << np.arange(q // 2 - 1, -1, -1))]
        return iq, 1.0 - 2.0 * mask

    a, b = prepare(0), prepare(n2) if n2 else None

    def llr(rng, block, noise):
        iq, sign = block
        y = iq + rng.normal(size=iq.shape) * np.sqrt(noise / 2)
        # Max-log PAM marginal distance. Constellation subsets are small.
        dist = [(y - c) ** 2 for c in const]

        def minimum(col, bit):
            subset = [d for d, i in zip(dist, col) if i == bit]
            v = subset[0]
            for d in subset[1:]:
                v = np.minimum(v, d)
            return v

        ll = np.stack([minimum(col, 1) - minimum(col, 0) for col in label.T], axis=1)
        return ll.ravel() * sign / noise

    rows = []
    for ir in [(n2 > 0)] if (n1, n2) in EDGES else (False, True):
        n = n1 + n2 * ir
        off = offsets()[m, int(ir)]

        def point(db, rng, count):
            noise = 10 ** (-db / 10)
            errors = 0
            for _ in range(count):
                v = llr(rng, a, noise)
                w = llr(rng, b, noise) if ir else None
                got, ok, _ = phy.decodebits(v, m, s, 2, n2 if ir else 0, w)
                errors += int(not ok or got != data)
            return errors

        def pred(db):
            return float(ppv(db, bits, n, off))

        center = brentq(lambda db: pred(db) - 0.05, -25, 40)
        # Independent scouting for the 5% region. No adjustment of predictions.
        lo, hi = center - 3, center + 3
        for _ in range(7):
            mid = (lo + hi) / 2
            if point(mid, pilot, 48) >= 3:
                lo = mid
            else:
                hi = mid
        # Local probit slope from scouting samples, with a conservative width floor.
        mid = (lo + hi) / 2
        width = np.clip(7 / np.sqrt(n1), 0.16, 0.55)
        scout = np.array([mid - width, mid, mid + width * 0.5])
        freq = np.array([point(x, pilot, 96) for x in scout])
        z = ndtri((freq + 0.5) / 97)
        sd = np.clip(
            -1 / min(-0.01, np.polyfit(scout - mid, z, 1)[0]), width * 0.5, width * 1.8
        )
        anchor = np.median(scout + sd * z)
        grid = anchor - sd * ndtri([0.20, 0.10, 0.06, 0.03, 0.015, 0.005])
        for db in grid:
            errors = point(db, test, 200)
            rows.append(
                dict(
                    n1=n1,
                    n2=n2,
                    m=m,
                    ir=ir,
                    tbs_bits=bits,
                    db=db,
                    trials=200,
                    errors=errors,
                    bler=errors / 200,
                    ppv=pred(db),
                )
            )
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows))
    tmp.replace(path)
    print(job, flush=True)
    return rows


if __name__ == "__main__":
    import sys

    workers = int(sys.argv[1])
    assert 1 <= workers <= 24
    with Pool(workers) as pool:
        jobs = [
            (a, b, m) for m in reversed(range(13)) for a, b in reversed(PAIRS + EDGES)
        ]
        rows = sum(pool.map(experiment, jobs, chunksize=1), [])
    assert len(rows) == 546
    edges = [r for r in rows if (r["n1"], r["n2"]) in EDGES]
    (HERE / "awgn_edges.json").write_text(json.dumps(edges, allow_nan=False) + "\n")
    rows = [r for r in rows if (r["n1"], r["n2"]) in PAIRS]
    (HERE / "awgn_bracket.json").write_text(json.dumps(rows, allow_nan=False) + "\n")
