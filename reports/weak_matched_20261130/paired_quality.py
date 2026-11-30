"""Summarize the two frozen 4x2 receivers and verify matched frame identities."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PHYS = HERE / "physical"
CONDS = ("edge", "spread14")
DRAWS = (1001, 2002)
ARMS = ("semsic_native", "pnoma_matched", "pnoma_overlap")
G = 125


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(name, rows):
    with (HERE / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def flag(value):
    return {"True": 1, "False": 0, "0": 0, "1": 1}[str(value)]


def bootstrap():
    draws = np.random.default_rng(291129).integers(0, G, size=(5000, G))
    bank = np.array([np.bincount(row, minlength=G) for row in draws], dtype="<f8") / G
    assert hashlib.sha256(bank.tobytes()).hexdigest() == "b4c81407b7199f8ce747fcfa035b3cd6be3d3563cf2b490e81f8556ca5c75838"
    return bank


def interval(matrix, weights):
    group_means = matrix.mean(axis=1)
    bounds = np.quantile(weights @ group_means, (.025, .975))
    return dict(mean=float(group_means.mean()), lower95=float(bounds[0]), upper95=float(bounds[1]))


def main():
    samples = read_csv(PHYS / "events.csv")
    decisions = read_csv(PHYS / "frames.csv")
    frames, events = {}, {}
    for row in decisions:
        key = row["condition"], int(row["draw"]), int(row["group"]), int(row["mask"]), row["arm"]
        assert key not in frames and 0 <= int(row["detected_mask"]) <= 15
        frames[key] = int(row["detected_mask"])
    for row in samples:
        cond, draw, group, user = row["condition"], int(row["draw"]), int(row["group"]), int(row["user"])
        key = cond, draw, group, user, row["arm"]
        assert key not in events and int(row["mask"]) == 15
        assert row["source_id"] == f"common500/{group*4+user:04d}"
        assert flag(row["delivered"]) == (frames[cond,draw,group,15,row["arm"]] >> user) & 1
        for m in ("psnr", "dists"):
            assert np.isfinite(float(row[m]))
            if not flag(row["delivered"]):
                assert abs(float(row[m])-float(row["gray_"+m])) < 1e-5
        events[key] = row
    assert len(frames) == len(CONDS)*len(DRAWS)*G*2*len(ARMS)
    assert len(events) == len(CONDS)*len(DRAWS)*G*4*len(ARMS)
    bank = bootstrap()
    summary, paired, joint = [], [], []
    empty = {}
    tests = {}
    for arm in ARMS:
        empty[arm] = []
        for g in range(G):
            for d in DRAWS:
                values = [frames[c,d,g,0,arm] for c in CONDS]
                assert values[0] == values[1]
                empty[arm].append(values[0])
    assert all(empty[a] == empty[ARMS[0]] for a in ARMS)
    for c in CONDS:
        measures = {}
        for a in ARMS:
            grid = []
            for g in range(G):
                pair = []
                for d in DRAWS:
                    rows = [events[c,d,g,u,a] for u in range(4)]
                    r = min(rows, key=lambda v:float(v["assigned_db"]))
                    assert float(r["assigned_db"]) == (-15 if c=="edge" else 4)
                    assert flag(r["weakest"])
                    admitted, p, ds = flag(r["delivered"]), float(r["psnr"]), float(r["dists"])
                    pair.append([admitted, p, ds, *(admitted and p >= t for t in (15,20,25))])
                grid.append(pair)
            values = np.asarray(grid, dtype=float)
            metrics = ("delivery", "psnr", "dists", "delivered_psnr_ge15", "delivered_psnr_ge20", "delivered_psnr_ge25")
            measures[a] = dict(zip(metrics, values.transpose(2,0,1)))
            for metric, z in measures[a].items():
                summary.append(dict(condition=c, arm=a, metric=metric, n=G*2,
                                    count="" if metric in ("dists","psnr") else int(z.sum()), **interval(z,bank)))
        for a,b in ((ARMS[0],ARMS[1]),(ARMS[0],ARMS[2]),(ARMS[2],ARMS[1])):
            for m in metrics:
                paired.append(dict(condition=c, first=a, second=b, metric=m, **interval(measures[a][m]-measures[b][m], bank)))
            gate_a, gate_b = (measures[v]["delivery"].astype(bool) for v in (a,b))
            both = gate_a & gate_b
            joint.append(dict(condition=c, first=a, second=b, both=int(both.sum()),
                              first_only=int((gate_a & ~gate_b).sum()), second_only=int((~gate_a & gate_b).sum()),
                              neither=int((~gate_a & ~gate_b).sum()),
                              mean_paired_psnr_among_both=float((measures[a]["psnr"]-measures[b]["psnr"])[both].mean()) if both.any() else None))
        tests[c] = {a:sum(frames[c,d,g,15,a]!=15 for d in DRAWS for g in range(G)) for a in ARMS}
    write_csv("quality_summary.csv",summary)
    write_csv("quality_paired.csv",paired)
    write_csv("joint_delivery.csv",joint)
    (HERE/"statistical_audit.json").write_text(json.dumps(dict(
        distinct_empty_frames=G*2, false_empty_frames={a:sum(m!=0 for m in v) for a,v in empty.items()},
        all_empty_decisions_identical=True, observations_on_existing_common500=True, full_load_frames_with_any_miss=tests,
        bootstrap_unit="125 disjoint groups, 2 draws each", bootstrap_seed=291129, bootstrap_replicates=5000,
        hashes={f:hashlib.sha256((PHYS/f).read_bytes()).hexdigest() for f in ("frames.csv","events.csv")}
    ),indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
