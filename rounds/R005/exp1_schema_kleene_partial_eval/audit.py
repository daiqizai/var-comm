import argparse
import hashlib
import json
import os
from pathlib import Path
from wire import (pack, diff, delta, compress, full_decode, recovery, kmin)
from queries import generate, stripped
from semantics import eval_full

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
NAMES = ["Full_Snapshot_Zstd_RS", "ByteDiff_VCDIFF_Like_Zstd_RS",
         "JSON_Patch_RFC6902_Zstd_RS", "Subtree_Independent_UEP_Abstain",
         "Subtree_Kleene_3Valued", "Subtree_Interval_Boolean", "Subtree_Exact_Enum_SAT"]
CELLS = [(n, ch) for n in (16, 8) for ch in ("iid", "ge4")]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def arguments():
    p = argparse.ArgumentParser()
    p.add_argument("--dev", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "" and __debug__
    assert args.dev.name == "exp1_schemastore_dev_pairs.jsonl"
    assert args.dev.resolve().parent.name == "dev_only"
    assert not args.out.resolve().is_relative_to(REPO_ROOT)
    args.out.mkdir(parents=True, exist_ok=True)
    return args


def source(row):
    a, b = row["schema_old"], row["schema_new"]
    x, y = pack(a), pack(b)
    for tag, data in (("old", x), ("new", y)):
        assert sha(data) == row["sha256_"+tag] and len(data) == row["canon_bytes_"+tag]
    ops = list(diff(a, b))
    opnames = ["add", "replace", "remove"]
    compact = pack([[opnames.index(o["op"]), o["path"], o.get("value")] for o in ops])
    assert pack([{"op": opnames[i], "path": path, **({"value": v} if i != 2 else {})}
                 for i, path, v in json.loads(compact)]) == pack(ops)
    streams = [y, delta(x, y), pack(ops), compact]
    return ops, streams, list(map(compress, streams))


def labels(s, xs):
    return "".join("?" if y is None else str(int(y)) for y in (eval_full(s, x) for x in xs))


def census(row):
    ops, streams, frames = source(row)
    a, b = row["schema_old"], row["schema_new"]
    for i, f in enumerate(frames[:3], 1):
        assert full_decode(a, i, f) == streams[0]
    r = {k: v for k, v in row.items() if k not in ("schema_old", "schema_new")}
    r["dialects"] = [s.get("$schema", "") for s in (a, b)]
    r["raw"] = list(map(len, streams))
    r["zstd"] = list(map(len, frames))
    r["D"] = min(r["zstd"][1:3])
    r["P"] = {f"{n}_{ch}": [recovery(n, kmin(f), ch) for f in frames[:3]] for n, ch in CELLS}
    xs = generate(a, b, row["pair_id"])
    r["queries"] = xs
    r["old"], r["new"] = labels(a, xs), labels(b, xs)
    r["changed"] = [i for i, (u, v) in enumerate(zip(r["old"], r["new"])) if u+v in ("01", "10")]
    r["reason"] = ("behavioral" if r["changed"] else "identical" if not ops else
                   "annotations_only" if pack(stripped(a)) == pack(stripped(b)) else
                   "unresolved" if "?" in r["old"]+r["new"] else "no_observed_change")
    return r


def cohorts(r):
    if r["changed"]:
        yield "All-Behavioral-Updates"
        if r["D"] > 540:
            yield "Large-Real-Updates"
        yield r["pair_kind"]


if __name__ == "__main__":
    args = arguments()
    with (args.out/"audit.jsonl").open("wb") as file:
        for line in args.dev.open():
            file.write(pack(census(json.loads(line))) + b"\n")
