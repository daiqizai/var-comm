"""Run from the experiment directory after Stage A."""
import guard
import csv
import hashlib
import json
import numpy as np
from flow import P, GRID, initial, odds, sources, simulate
from analysis import LOW, HIGH, contrast, fit, intervals, metrics, verdict

RESULTS = guard.ROOT / "results"


def sha(path):
    return hashlib.sha256((guard.ROOT / path).read_bytes()).hexdigest()


def dump(name, obj):
    (RESULTS/name).write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n")


def run_split(split):
    data = sources(split)
    checks, full = {}, {}
    for condition in P["conditions"]:
        for mult in P["multipliers"]:
            key = condition+str(mult*64)
            print(split, key, flush=True)
            full[key], checks[key] = simulate(data, condition, mult)
    np.savez(guard.ROOT/".cache"/(split+".npz"), f=data[0], h=data[1], z=data[2], **full)
    return data, full, checks


def write_tables(ci, dev, data):
    with (RESULTS/"stage_b_intervals.csv").open("w") as file:
        w = csv.writer(file)
        w.writerow(["condition", "d", "metric", "estimate", "se", "lower", "upper"])
        for key, values in ci.items():
            w.writerow([*key, *values])
    with (RESULTS/"stage_b_sweep.csv").open("w") as file:
        w = csv.writer(file)
        names = [k for c, d, k in ci if c == "cal" and d == "0.25"]
        w.writerow(["condition", "d", *names])
        for c in P["conditions"]:
            for d in GRID:
                w.writerow([c, d, *(ci[c, str(d), k][0] for k in names)])
    with (RESULTS/"stage_b_per_source_primary.csv").open("w") as file:
        w = csv.writer(file)
        # A seven-bit mask (LSB = first arm) preserves every thresholded decision.
        names = ["source", "F", "H"]
        columns = [np.arange(len(data[0])), *data[:2]]
        for c in P["conditions"]:
            L = dev[c+"64"]
            sep = contrast(L)[1]
            for i, level in [(LOW, "L"), (HIGH, "H")]:
                names.extend([c+"_"+level+"_"+k for k in ("mask", "sep", "mask128")])
                mask = lambda a: (2**np.arange(7)) @ (a[i] > 0)
                columns.extend([mask(L), sep[i], mask(dev[c+"128"])])
        w.writerow(names)
        w.writerows(zip(*columns))
    assert (RESULTS/"stage_b_per_source_primary.csv").stat().st_size <= 2_000_000


def main():
    stage_a = json.loads((RESULTS/"stage_a_summary.json").read_text())
    assert len({P[k][1] for k in ["calibration", "dev", "bootstrap"]}) == 3
    cal, train, diagnostics = run_split("calibration")
    models = {c: fit(train[c+"64"], cal[0] == 1) for c in P["conditions"]}
    files = ["protocol.json", "guard.py", "flow.py", "run_stage_a.py", "analysis.py", "run_stage_b.py"]
    freeze = dict(sha256={file: sha(file) for file in files}, models=models, protocol=P)
    frozen = RESULTS/"freeze.json"
    if frozen.exists():
        assert json.loads(frozen.read_text()) == freeze
    else:
        dump("freeze.json", freeze)
    print("Frozen", sha("results/freeze.json"), flush=True)
    data, dev, checks = run_split("dev")
    ell = odds(*initial(data, .6), 1.5, .6)
    pm = ell + (GRID[:, None]+(-GRID[:, None]))
    mp = ell + (-GRID[:, None]+GRID[:, None])
    assert np.array_equal(pm, mp) and np.all(pm == ell)
    changes = int(np.any((pm > 0) != (mp > 0), axis=0).sum())
    rare = data[0] == 1
    rows = {}
    for c in P["conditions"]:
        m = metrics(dev[c+"64"], dev[c+"128"], models[c], rare)
        rows.update({(c, *k): v for k, v in m.items()})
    print("Resampling", len(rows), "columns", flush=True)
    ci, crit = intervals(rows, rare)
    write_tables(ci, dev, data)
    decision = verdict(ci, stage_a["B4.6"], changes)
    dump("gate_verdict.json", decision)
    summary = dict(freeze_sha256=sha("results/freeze.json"), calibration=diagnostics, dev=checks,
                   rare=int(rare.sum()), common=int((~rare).sum()), bayesian_changes=changes,
                   joint_columns=len(ci), max_t_95=crit, bootstrap=P["bootstrap"],
                   pairs={c: {k: ci[c, "pair", k].tolist() for k in ("W", "J_gap")}
                          for c in P["conditions"]},
                   pair_fields=["estimate", "se", "lower", "upper"])
    dump("stage_b_summary.json", summary)
    print(decision, crit)


if __name__ == "__main__":
    main()
