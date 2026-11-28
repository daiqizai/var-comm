"""End-to-end quality with every transmitted image in the denominator."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

DETECTORS = ("force_one", "allow_empty", "calibrated_F")
POLICIES = (*DETECTORS, "oracle", "always_gray")
METRICS = ("psnr", "dists")
BOOT_SEED = 291129


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def number(value):
    return int({"True": "1", "False": "0"}.get(str(value), str(value)))


def main(events, frames_path, manifest, out):
    samples = read(events)
    decisions = read(frames_path)
    source_ids = json.loads(manifest.read_text(encoding="utf-8"))["ids"]
    groups = 125
    frame = {(r["condition"],int(r["draw"]),int(r["group"]),int(r["mask"])): r for r in decisions}
    assert len(frame) == len(decisions) == 8000 and len(samples) == 16000
    records = defaultdict(list)
    seen = set()
    members = defaultdict(list)
    for r in samples:
        co = r["condition"]
        draw,group,mask,user = (int(r[k]) for k in ("draw","group","mask","user"))
        key = (co,draw,group,mask)
        active_id = (*key, user)
        assert active_id not in seen and mask & (1<<user)
        seen.add(active_id)
        assert r["source_id"] == source_ids[4*group+user]
        d = frame[key]
        for p in DETECTORS:
            assert number(r[p]) == int(bool(int(d[p]) & (1<<user)))
        members[key].append(r)
        labels = ["all_active"]
        if number(r["weakest_active"]):
            labels += ["weakest_active", "weakest_load_"+str(mask.bit_count())]
        if number(r["registered_weakest"]):
            labels += ["lowest_power_registered_active"]
        for lab in labels:
            records[co,lab].append(r)
    for key,fr in frame.items():
        local = members[key]
        assert len(local)==key[-1].bit_count()
        if local:
            lowest = min(float(r["assigned_db"]) for r in local)
            assert all(number(r["weakest_active"])==int(float(r["assigned_db"])==lowest) for r in local)
    rng=np.random.default_rng(BOOT_SEED)
    idx=rng.integers(0,groups,(5000,groups))
    weights=np.asarray([np.bincount(row,minlength=groups) for row in idx],dtype=np.float64)/groups
    summary,paired=[],[]
    for (co,lab),data in sorted(records.items()):
        group=np.array([int(r["group"]) for r in data])
        count=np.bincount(group,minlength=groups)
        assert count.min()==count.max()>0
        n=len(data)
        def per_group(v):
            return np.bincount(group,weights=v,minlength=groups)/count
        primary={}
        for p in POLICIES:
            admitted=np.asarray([bool(number(r[p])) if p in DETECTORS else p=="oracle" for r in data])
            columns={"delivery_rate":admitted.astype(float)}
            beat_gray={}
            for m in METRICS:
                received=np.array([float(r["rx_"+m]) for r in data])
                gray=np.array([float(r["gray_"+m]) for r in data])
                columns[m]=np.where(admitted,received,gray)
                better = received>gray if m=="psnr" else received<gray
                beat_gray[m] = better[admitted].mean() if admitted.any() else ""
                assert np.isfinite(columns[m]).all()
            primary[p]={}
            for metric,z in columns.items():
                clustered=per_group(z);primary[p][metric]=clustered
                lo,hi=np.quantile(weights@clustered,[.025,.975])
                summary.append(dict(condition=co,population=lab,policy=p,metric=metric,active_events=n,
                              admitted=int(admitted.sum()),quartets=groups,mean=z.mean(),lower95=lo,upper95=hi,
                              admitted_only_mean=z[admitted].mean() if admitted.any() and metric in METRICS else "",
                              missed_only_gray_mean=z[~admitted].mean() if (~admitted).any() and metric in METRICS else "",
                              admitted_fraction_better_than_gray=beat_gray.get(metric,""),
                              event_p10=np.quantile(z,.1) if metric in METRICS else ""))
        for p,q in (("calibrated_F","force_one"),("calibrated_F","allow_empty"),("oracle","calibrated_F"),("oracle","force_one"),("calibrated_F","always_gray")):
            for metric in primary[p]:
                diff=primary[p][metric]-primary[q][metric]
                lo,hi=np.quantile(weights@diff,[.025,.975])
                paired.append(dict(condition=co,population=lab,first=p,second=q,metric=metric,
                              active_events=n,quartets=groups,delta=diff.mean(),lower95=lo,upper95=hi))
    out.mkdir(parents=True,exist_ok=False)
    write(out/"weak_quality.csv",summary);write(out/"weak_paired.csv",paired)
    (out/"statistics.json").write_text(json.dumps({"seed":BOOT_SEED,"draws":5000,"independent_unit":"disjoint four-image group",
        "summary":"all active opportunities pooled with fixed equal per-quartet exposure; admitted-only mean is descriptive",
        "oracle":"true membership for output delivery only; same noisy reconstruction",
        "events_sha256":hashlib.sha256(events.read_bytes()).hexdigest(),
        "decisions_sha256":hashlib.sha256(frames_path.read_bytes()).hexdigest(),
        "bootstrap_counts_sha256":hashlib.sha256(weights.astype("<f8").tobytes()).hexdigest()},indent=2)+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    for arg in ("events","frames","manifest","out"): cli.add_argument(arg,type=Path)
    args=cli.parse_args()
    main(args.events,args.frames,args.manifest,args.out)
