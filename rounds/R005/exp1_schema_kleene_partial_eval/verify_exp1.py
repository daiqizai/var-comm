"""Independent record verifier. No imports from the experiment or summarizer."""
import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
import random
import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
errors = []


def compare(a, b):
    errors.append(abs(float(a)-float(b)))
    assert errors[-1] < 1e-12, (a, b)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def survival(n, ch):
    # Exhaustive sequence probabilities, grouped by number of survivors.
    mass = np.zeros(n+1)
    for pattern in range(1 << n):
        prev = pattern & 1
        p = .8 if prev else .2
        for i in range(1, n):
            bit = pattern >> i & 1
            good = .8 if ch == "iid" else .9375 if prev else .25
            p *= good if bit else 1-good
            prev = bit
        mass[pattern.bit_count()] += p
    return np.cumsum(mass[::-1])[::-1]


def verify_record(r, lock, tables, false):
    assert len(r["queries"]) == len(r["old"]) == len(r["new"]) == 120
    ids = [i for i, (a,b) in enumerate(zip(r["old"], r["new"]))
           if a != b and "?" not in (a,b)]
    assert ids == r["changed"] and bool(ids) == (r["reason"] == "behavioral")
    assert r["D"] == min(r["zstd"][1:3])
    assert set(tables) == set(r["cells"])
    for key, cell in r["cells"].items():
        n, ch = key.split("_")
        n = int(n)
        assert len(cell["trials"]) == 16 and sum(cell["allocation"].values()) == n
        assert len(cell["wire_sha256"]) == 4 and sum(cell["ast_account"].values()) == 64*n
        assert cell["ast_account"]["header"] == cell["ast_account"]["crc"] == 2*n
        rng = random.Random(f"{lock['channel_seed']}/channel/{r['pair_id']}/{ch}")
        ks = [(d+59)//60 for d in r["zstd"][:3]]
        for j, k in enumerate(ks):
            compare(r["P"][key][j], tables[key][k] if k <= n else 0)
        counts = np.zeros(16, dtype=np.int64)
        for t in cell["trials"]:
            draws = [rng.random() for _ in range(17)]
            seq = ""
            for x in draws[:n]:
                p = .2 if not seq or ch == "iid" else (.75 if seq[-1]=="0" else .0625)
                seq += str(int(x >= p))
            assert t["mask"] == seq
            predictions = t["predictions"]
            assert len(predictions) == 7 and predictions[4] == predictions[5]
            if not t["state"]:
                assert all(p == "?"*120 for p in predictions[3:])
            counts[:2] += [120, len(ids)]
            for i, p in enumerate(predictions):
                assert len(p) == 120 and set(p) <= set("01?")
                if i < 3:
                    assert p == (r["new"] if seq.count("1") >= ks[i] else "?"*120)
                false[i] += sum(y != "?" and y != truth for y, truth in zip(p, r["new"]))
                counts[2+i] += p.count("0")+p.count("1")
                counts[9+i] += sum(p[q] in "01" for q in ids)
        cell["counts"] = counts


def check_interval(a, logged):
    a = np.asarray(a)
    compare(a[0], logged["point"])
    ordered = sorted(a[1:])
    for p, value in zip([.0125,.025,.975], [logged["lcb9875"], *logged["ci95"]]):
        x = p*9999
        i = int(x)
        compare(ordered[i]+(ordered[i+1]-ordered[i])*(x-i), value)


def check_group(rows, logged, lock):
    families = sorted({r["family_id"] for r in rows})
    assert len(families) == logged["families"] and len(rows) == logged["pairs"]
    assert sum(len(r["changed"]) for r in rows) == logged["changed_queries"]
    assert sum(r["new"].count("?") for r in rows) == logged["unknown_truth"]
    assert sum(sum("?" in pair for pair in zip(r["old"],r["new"])) for r in rows) == logged["unknown_change"]
    assert Counter(r["pair_kind"] for r in rows) == logged["kinds"]
    def check_dist(data, d):
        for q,k in zip([.5,.75,.9,.95,.99],["median","p75","p90","p95","p99"]):
            compare(np.quantile(data,q), d[k])
        for limit,p in d["fraction_gt"].items():
            compare(sum(v>int(limit) for v in data)/len(data),p)
    check_dist([r["D"] for r in rows], logged["D"])
    check_dist([r["manifest_sizes"][0][0] for r in rows], logged["manifest"])
    for size in ("raw","zstd"):
        for j, name in enumerate(lock["methods"][:3]+["Compact_Structured_Diff"]):
            check_dist([r[size][j] for r in rows],logged[size][name])
    draws = np.random.default_rng(lock["bootstrap_seed"]).choice(
        len(families), (10000, len(families)), replace=True)
    for key, s in logged["results"].items():
        keys = [key] if "pooled" not in key else [key.replace("pooled", c) for c in ("iid","ge4")]
        if len(keys)==1:
            for k, v in s["mean_ast_bytes"].items():
                compare(sum(r["cells"][key]["ast_account"][k] for r in rows)/len(rows),v)
            compare(sum(len(t["state"])>0 for r in rows for t in r["cells"][key]["trials"])
                    / (16*len(rows)),s["manifest_recovery"])
        for j, name in enumerate(lock["methods"][:3]+["adaptive_best_complete"]):
            for wt in ("uniform_pairs","weighted_changed"):
                num,den = 0.,0
                for r in rows:
                    w = len(r["changed"]) if wt == "weighted_changed" else 1
                    for k in keys:
                        ps = r["P"][k]
                        num += w*(ps[j] if j < 3 else max(ps))
                        den += w
                compare(num/den, s["analytic"][name][wt]["P_full"])
                compare(1-num/den, s["analytic"][name][wt]["ceiling"])
        by_family = np.array([sum(r["cells"][k]["counts"] for r in rows
                                  if r["family_id"] == f for k in keys) for f in families])
        # Materialize resampled families in small batches. No weight matrix.
        v = np.vstack([by_family.sum(axis=0)]+[by_family[b].sum(axis=1) for b in np.split(draws, 50)])
        assert v[0,:2].tolist() == s["denominators"]
        cov = []
        for j,name in enumerate(lock["methods"]):
            check_interval(v[:,2+j]/v[:,0],s["all_queries"][name])
            cov.append(v[:,9+j]/v[:,1])
            check_interval(cov[-1],s["changed"][name])
            assert s["false_certifications"][name] == 0
        base = np.maximum.reduce(cov[:4])
        vals = dict(best_traditional=base, delta_changed=cov[4]-base,
                    switch=cov[4]-cov[3], kleene_minus_interval=cov[4]-cov[5],
                    exact_minus_kleene=cov[6]-cov[4],
                    kleene_minus_best_complete=cov[4]-np.maximum.reduce(cov[:3]))
        for k,a in vals.items():
            check_interval(a,s["comparisons"][k])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    out = p.parse_args().out
    assert __debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    assert not out.resolve().is_relative_to(REPO_ROOT)
    report = json.loads((HERE/"dev_summary.json").read_bytes())
    lock = json.loads((out/"calibration_lock.json").read_bytes())
    assert report["calibration"] == lock and lock["resamples"] == 10000
    for name, value in lock["files"].items():
        assert digest(HERE/name) == value
    records = out/"dev_records.jsonl"
    assert digest(records) == report["records_sha256"]
    rows = list(map(json.loads, records.open()))
    assert len(rows) == len(set(r["pair_id"] for r in rows)) == report["admission"]["all"]["pairs"]
    tables = {f"{n}_{ch}": survival(n,ch) for n in (8,16) for ch in ("iid","ge4")}
    false = [0]*7
    for r in rows:
        verify_record(r,lock,tables,false)
    assert sum(false) == 0 and dict(zip(lock["methods"], false)) == report["false_certifications"]
    assert report["certifications"] == sum(sum(cell["counts"][2:9])
        for r in rows for cell in r["cells"].values())
    for k, summary in report["admission"].items():
        counts = Counter(r["reason"] for r in rows if k == "all" or r["pair_kind"] == k)
        assert counts == summary["counts"] and sum(counts.values()) == summary["pairs"]
        for reason, count in counts.items():
            compare(count/summary["pairs"],summary["fractions"][reason])
    for k, grid in lock["parent_scores"].items():
        assert grid.index(max(grid)) == lock["choices"][k]
        assert sum(r["cells"][k]["counts"][12] for r in rows) == max(grid)
    for name, group in report["cohorts"].items():
        selection = [r for r in rows if name == "All-Pairs" or (r["changed"] and
                     (name == "All-Behavioral-Updates" or name == r["pair_kind"] or
                      (name == "both_declared_draft7" and all("draft-07" in d for d in r["dialects"])) or
                     (name == "Large-Real-Updates" and r["D"]>540)))]
        check_group(selection, group, lock)
    main_results = report["cohorts"]["All-Behavioral-Updates"]["results"]["16_pooled"]["comparisons"]
    assert report["engineering_gate"] == (main_results["delta_changed"]["lcb9875"]>.05 and
                                           main_results["switch"]["lcb9875"]>0)
    result = dict(pairs=len(rows), comparisons=len(errors), E_max=max(errors),
                  false_certifications=sum(false), summary_sha256=digest(HERE/"dev_summary.json"))
    print(json.dumps(result))
    (out/"verification.json").write_text(json.dumps(result)+"\n")


if __name__ == "__main__":
    main()
