"""The sole data input is the authenticated development manifest."""
from dataclasses import dataclass
import hashlib
import json
import numpy as np

SEED = 20261228
DIGEST = "a4661de858073d607bcefc912b43e82339012c2646877118ef1cbf776380d79a"
SIZES = {"dev_train": 2500, "dev_cal": 665, "dev_eval": 1750}
TRACKS = ("Track_CtxFree", "Track_PublicPrecursor")


def manifest(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("unexpected development manifest")
    doc = json.loads(raw)
    splits = doc["splits"]
    assert {s: len(v) for s, v in splits.items()} == SIZES
    for key in ("chem_cluster_id", "all_heavy_graphs", "all_inchikey14", "all_splashes"):
        seen = set()
        for split in SIZES:
            for row in splits[split]:
                keys = {row[key]} if key == "chem_cluster_id" else set(row[key])
                assert seen.isdisjoint(keys), key
                seen.update(keys)
    return doc


@dataclass(frozen=True)
class Spectrum:
    name: str
    ctx: int
    x: int
    ranked: tuple  # active (bin, max intensity) pairs in transmission priority order

    @property
    def k(self):
        return self.x.bit_count()


def make(name, ctx, pairs):
    ranked = tuple(sorted(pairs, key=lambda pair: (-pair[1], pair[0])))
    return Spectrum(name, ctx, sum(1 << b for b, _ in ranked), ranked)


def quantize(rows, floor=0.01, exclude=False, retained_max=False):
    result = []
    for row in rows:
        mz0 = row["precursor_mz"]
        mode = row["ion_mode"]
        assert 60 <= mz0 <= 560 and mode in (0, 1)
        ctx = 2 * min(31, max(0, int((mz0 - 50) // 16))) + mode
        # Windowing may remove the original base peak. The release scale is 999.
        base = max((v for _, v in row["peaks"]), default=0) if retained_max else 999.0
        peaks = {}
        for mz, v in row["peaks"]:
            if 50 <= mz < 562 and base > 0 and v / base >= floor:
                if exclude and abs(mz - mz0) <= 1.5:
                    continue
                b = int(mz - 50)
                peaks[b] = max(peaks.get(b, 0), v)
        s = make(row["chem_cluster_id"], ctx, peaks.items())
        if floor == 0.01 and not exclude and not retained_max:
            assert s.k == row["k_1pct"], s.name
        result.append(s)
    return result


def permute(data, rng):
    out = []
    for s in data:
        perm = rng.permutation(512)
        out.append(make(s.name, s.ctx, [(int(perm[b]), v) for b, v in s.ranked]))
        assert s.k == out[-1].k
    return out


def synthetic(rng):
    return [make(str(i), 0, [(int(b), float(rng.random()))
                             for b in rng.choice(512, 32, replace=False)])
            for i in range(500)]


def panels(words):
    return np.frombuffer(b"".join(w.to_bytes(64, "little") for w in words),
                         dtype="<u2").reshape(-1, 32)


def distribution(data):
    k = np.array([s.k for s in data])
    return dict(G=len(k), mean_K=k.mean(), P_K_le_13=(k <= 13).mean(),
                P_K_gt_20=(k > 20).mean(), P_K_gt_32=(k > 32).mean(),
                mean_excess_over_13_per_bin=np.maximum(k - 13, 0).mean() / 512,
                histogram=np.bincount(k).tolist())
