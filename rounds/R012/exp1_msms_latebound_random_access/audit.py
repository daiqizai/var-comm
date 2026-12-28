"""Read-only replay with frozen receivers and an independent scalar risk calculation."""
import argparse
import csv
import gzip
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
from implementation import codec as c
from run_exp1 import reload_models, OUT
from spectra import manifest, quantize, TRACKS, SEED
from wire import send
from evaluate import GRID


def replay(data, arrays, choices, rows):
    models = {name: c.Model(arrays, name, **choices.get(name, {}))
              for name in (*c.OW, c.EXPLICIT, c.LATENT, c.DIAG)}
    worst = 0.
    for i, s in enumerate(data):
        ctx = s.ctx if models[c.COMB].public else None
        prior = models[c.COMB].prior[ctx or 0]
        zero = (prior ^ s.x).bit_count()
        ow = {}
        for name in c.OW:
            m = models[name]
            raw, _ = c.encode_oneway(s, ctx, m)
            full = (c.decode_full(raw, ctx, m) ^ s.x).bit_count()
            if name == c.COMB and s.k <= 13:
                assert full == 0
            if name == c.SPLIT:
                partial = sum((c.decode_full(r, ctx, m) ^ s.x).bit_count()
                              for r in ([raw[0], None], [None, raw[1]]))
                ow[name] = (81*full + 9*partial + zero) / 51200
            else:
                ow[name] = (9*full + zero) / 5120
        states = {}
        for name in (c.EXPLICIT, c.LATENT, c.DIAG):
            m = models[name]
            fb = c.respond(s.x, None, ctx, m)
            direct = [c.respond(s.x, send(3, j), ctx, m) for j in range(32)]
            for q in (GRID if name == c.LATENT else [0.]):
                counts = []
                for arrived in (True, False):
                    errors = 0
                    for j, pkt in enumerate(direct):
                        raw = pkt if arrived else fb
                        y = (c.diagnostic(raw, j, ctx, m, arrived) if name == c.DIAG
                             else c.decode_interactive(raw, j, ctx, q, m))
                        errors += (c.pack_bits(y) ^ c.panel(s.x, j)).bit_count()
                    counts.append(errors)
                states[name, q] = counts
        for q in GRID:
            row = rows[str(q)][i]
            assert row["chem_cluster_id"] == s.name and int(row["K"]) == s.k
            assert row["public_ctx"] == ("" if ctx is None else str(ctx))
            expected = ow.copy()
            for name in (c.EXPLICIT, c.LATENT, c.DIAG):
                hit, miss = states[name, q if name == c.LATENT else 0.]
                r = round(100*q)
                expected[name] = (9*((100-r)*hit + r*miss) + 100*zero) / 512000
            for alias in (c.BESTOW, c.BESTINT):
                expected[alias] = expected[choices[alias]]
            expected["delta"] = expected[c.BESTOW] - expected[c.BESTINT]
            worst = max(worst, *(abs(float(row[k]) - v) for k, v in expected.items()))
    c.latent.cache_clear()
    return worst


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev-splits", type=Path, required=True)
    data = quantize(manifest(parser.parse_args().dev_splits)["splits"]["dev_eval"])
    models = reload_models()
    summary = json.loads((OUT / "dev_summary.json").read_text())
    table = {t: defaultdict(list) for t in TRACKS}
    with gzip.open(OUT / "per_entity_dev_eval.csv.gz", "rt", newline="") as f:
        for row in csv.DictReader(f):
            table[row["track"]][row["q1"]].append(row)
    with (OUT / "q1_erasure_sweep.csv").open() as f:
        sweep = {(r["track"], r["q1"], r["method"]): float(r["D"]) for r in csv.DictReader(f)}
    assert len(sweep) == len(TRACKS)*len(GRID)*11
    idx = np.random.default_rng(SEED).integers(0, len(data), (20000, len(data)))
    for track in TRACKS:
        a, lock = models[track]
        result = summary["tracks"][track]
        assert lock == result["calibration"]
        assert set(table[track]) == set(map(str, GRID))
        worst = replay(data, a, lock["choice"], table[track])
        for q, rows in table[track].items():
            assert len(rows) == len(data)
            metric = result["q1_curve"][q]
            for name, stats in metric["methods"].items():
                d = np.mean([float(row[name]) for row in rows])
                worst = max(worst, abs(stats["D"] - d), abs(sweep[track, q, name] - d))
            v = np.array([float(row["delta"]) for row in rows])
            worst = max(worst, abs(v.mean() - metric["delta"]))
            if q in result["bootstrap"]:
                boot = np.sort(v[idx].mean(1))
                for k, j in zip(("lcb_9875", "ucb_9875", "lcb_95", "ucb_95"), (249, 19750, 999, 19000)):
                    worst = max(worst, abs(boot[j] - result["bootstrap"][q][k]))
        assert worst < 1e-15
        print(track, "E_max", worst, flush=True)


if __name__ == "__main__":
    main()
