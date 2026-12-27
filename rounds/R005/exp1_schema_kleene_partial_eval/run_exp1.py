"""CPU development run. Calibration then one frozen evaluation on common traces."""
import json
import random
from concurrent.futures import ProcessPoolExecutor
from audit import (arguments, source, sha, pack, NAMES, CELLS, cohorts, labels, HERE)
from queries import SEED
from semantics import HOLE, expression, tri, interval, exact
from subtree import blocks, send, receive, GRID
from wire import send_full, receive_full, kmin, z

TRACES = 16
BOOT = 5009875
CHANNEL = 516020


def masks(pair, n, ch):
    rng = random.Random(f"{CHANNEL}/channel/{pair}/{ch}")
    for _ in range(TRACES):
        bad = rng.random() < .2
        bits = []
        for _ in range(16):
            bits.append("0" if bad else "1")
            bad = rng.random() < (.2 if ch == "iid" else .75 if bad else .0625)
        yield "".join(bits[:n])


def survive(wire, mask):
    assert len(wire) == len(mask)
    return [p for p, b in zip(wire, mask) if b == "1"]


def marks(ast, xs, calibration=False):
    if ast is HOLE:
        return ["?"*len(xs)]*(1 if calibration else 4)
    result = []
    for x in xs:
        e = expression(ast, x)
        row = [tri(e, strict=True)]
        if not calibration:
            row.extend((tri(e), interval(e), exact(e)))
            assert row[1] == row[2]
        result.append(row)
    return ["".join("?" if y is None else str(y) for y in column) for column in zip(*result)]


def safe(pred, truth):
    assert len(pred) == len(truth)
    if any(a != "?" and a != b for a, b in zip(pred, truth)):
        raise AssertionError((pred, truth))


def tune(job):
    row, audit = job
    old = row["schema_old"]
    ops, _, _ = source(row)
    streams = [blocks(ops, split) for split in (False, True)]
    scores = {}
    for n, ch in CELLS:
        runs = list(masks(row["pair_id"], n, ch))
        vals = []
        for split, q in GRID:
            packets, _, _ = send(streams[split], n, ch, q)
            # Only the scorer below this point can see evaluation data.
            cache, total = {}, 0
            for mask in runs:
                ast, state = receive(old, survive(packets, mask))
                if state not in cache:
                    ids = audit["changed"]
                    p = marks(ast, [audit["queries"][i] for i in ids], True)[0]
                    safe(p, "".join(audit["new"][i] for i in ids))
                    cache[state] = len(ids) - p.count("?")
                total += cache[state]
            vals.append(total)
        scores[f"{n}_{ch}"] = vals
    return scores


def evaluate(job):
    row, r, choices = job
    old = row["schema_old"]
    ops, raw, frames = source(row)
    streams = [blocks(ops, s) for s in (False, True)]
    r["manifest_sizes"] = [[len(d.get(i, b"")) for i in (64, 80)] for d in streams]
    r["cells"] = {}
    for n, ch in CELLS:
        key = f"{n}_{ch}"
        split, q = GRID[choices[key]]
        wires = [send_full(f, n, m+1) for m, f in enumerate(frames[:3])]
        ast_wire, account, alloc = send(streams[split], n, ch, q)
        wires.append(ast_wire)
        hashes = [sha(b"".join(w)) for w in wires]
        assert all(len(w) == n and all(len(p) == 64 for p in w) for w in wires)
        trials, cache, decoded = [], {}, {}
        for mask in masks(r["pair_id"], n, ch):
            alive = [survive(w, mask) for w in wires]
            restored = [receive_full(old, a) for a in alive[:3]]
            ast, state = receive(old, alive[3])
            # No query, label, S1 or loss mask is passed to receive().
            xs = r["queries"]
            predictions = []
            for j, data in enumerate(restored):
                assert (data is not None) == (mask.count("1") >= kmin(frames[j]))
                if data is None:
                    predictions.append("?"*len(xs))
                else:
                    assert data == raw[0]
                    if data not in decoded:
                        decoded[data] = labels(json.loads(data), xs)
                    predictions.append(decoded[data])
            if state not in cache:
                cache[state] = marks(ast, xs)
            predictions.extend(cache[state])
            for p in predictions:
                safe(p, r["new"])
            trials.append(dict(mask=mask, state=state, predictions=predictions,
                               rx_sha256=sha(b"".join(alive[3]))))
        r["cells"][key] = dict(wire_sha256=hashes, ast_account=account,
                               allocation=alloc, trials=trials)
    return pack(r)+b"\n"


def main():
    args = arguments()
    audit = list(map(json.loads, (args.out/"audit.jsonl").open()))
    rows = list(map(json.loads, args.dev.open()))
    assert len(rows) == len(audit) and all(x["pair_id"] == y["pair_id"] for x, y in zip(rows, audit))
    assert len(set(r["pair_id"] for r in rows)) == len(rows)
    assert all(all(x[k] == r[k] for k in ("family_id", "sha256_old", "sha256_new"))
               for x, r in zip(rows, audit))
    for group in sorted(set(c for r in audit for c in cohorts(r))):
        subset = [r for r in audit if group in cohorts(r)]
        for key in audit[0]["P"]:
            ceiling = 1-sum(len(r["changed"])*max(r["P"][key]) for r in subset)/sum(
                len(r["changed"]) for r in subset)
            assert ceiling >= .05, (group, key, "analytic stop", ceiling)
    with ProcessPoolExecutor(max_workers=5) as pool:
        scores = list(pool.map(tune, [(x, r) for x, r in zip(rows, audit) if r["changed"]]))
        totals = {key: list(map(sum, zip(*(s[key] for s in scores)))) for key in scores[0]}
        choices = {k: v.index(max(v)) for k, v in totals.items()}
        lock = dict(protocol="R005-EXP1/dev1", input_sha256=sha(args.dev.read_bytes()),
                    census_sha256=sha((args.out/"audit.jsonl").read_bytes()),
                    query_seed=SEED, channel_seed=CHANNEL, bootstrap_seed=BOOT,
                    resamples=10000, trials=TRACES, grid=GRID, parent_scores=totals,
                    choices=choices, methods=NAMES, zstd_version=z.ZSTD_versionNumber(),
                    zstd_level=9, rate="minimum feasible k in 1..n else no recovery",
                    primary="All-Behavioral-Updates, n=16, equal mean over iid and ge4",
                    files={f.name: sha(f.read_bytes()) for f in HERE.glob("*.py")
                           if f.stem in ("run_exp1","audit","queries","semantics","subtree","wire")})
        (args.out/"calibration_lock.json").write_bytes(pack(lock))
        print("calibration", totals, choices, flush=True)
        tmp = args.out/"dev_records.partial"
        with tmp.open("wb") as file:
            for record in pool.map(evaluate, [(x, r, choices) for x, r in zip(rows, audit)]):
                file.write(record)
        tmp.replace(args.out/"dev_records.jsonl")


if __name__ == "__main__":
    main()
