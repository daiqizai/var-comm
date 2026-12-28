import sys


def guard(path):
    if isinstance(path, (str, bytes)):
        name = (path.decode(errors="replace") if isinstance(path, bytes) else path).lower()
        name = name.replace("\\", "/")
        if "confirm" in name or "locked" in name or (
                ("uci har" in name or "uci_har" in name) and "test" in name):
            raise PermissionError("Data firewall")
        if "uci har dataset/" in name and (
                not name.startswith(DATA_ROOT) or ".." in name.split("/")):
            raise PermissionError("Non-training path")


def audit(event, args):
    if event in ("open", "import", "os.listdir", "os.scandir", "os.chdir",
                 "os.remove", "os.mkdir", "os.rmdir", "os.rename", "os.link",
                 "os.symlink", "os.stat", "os.readlink", "glob.glob", "ctypes.dlopen"):
        for arg in args[:2]:
            guard(arg)


DATA_ROOT = "/mnt/pfs/pfs-yc2f4o/modelteam/code/liulu/code/.semcom_lead_cache/datasets_r7/uci_har/uci har dataset/train/"
sys.addaudithook(audit)
import os
import time

START = time.perf_counter()
CPU = time.process_time()


def checked(fn):
    def call(path, *a, **kw):
        guard(os.fspath(path) if hasattr(path, "__fspath__") else path)
        return fn(path, *a, **kw)
    import functools
    return functools.partial(call)


# CPython does not emit an audit event for stat.
for op in ("stat", "lstat", "access", "readlink"):
    setattr(os, op, checked(getattr(os, op)))
os.environ.update(CUDA_VISIBLE_DEVICES="0", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  OMP_NUM_THREADS="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def read(name):
    return json.loads(Path(name+".json").read_text())


def rows(name):
    with open(name+".csv") as stream:
        return list(csv.DictReader(stream))


def pair(r):
    return np.array([float(r[k]) for k in ("mse", "diff_mse")])


def same(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-12)


def verify():
    s = read("summary_metrics")
    assert hashlib.sha256(Path("run_r14_p3.py").read_bytes()).hexdigest() == s["source_sha256"]
    assert s["RS83"]["subsets"] == 56 and s["RS86"]["subsets"] == 28
    assert all(s[k] == v for k, v in read("calibration").items())
    assert s["training"] == read("fit_log")
    assert len(s["training"]) == 7
    for seeds in s["training"].values():
        assert set(seeds) == {"14", "114", "1014"}
        for losses in seeds.values():
            assert len(losses) == 10 and np.isfinite(losses).all()
    subjects = [8, 11, 21, 22, 29, 30]
    assert s["data"]["dev"] == subjects
    arms = list(s["steps"])
    assert len(arms) == 10
    bywin, bysub, bymask, aggregate = (rows(k) for k in (
        "per_window_primary", "per_subject_metrics", "by_mask", "mask_regime_summary"))
    assert len(bywin) == 3840 and len(bymask) == 2560
    assert len(bysub) == 1020 and len(aggregate) == 170
    erasures = np.array([bin(i).count("1") for i in range(256)])
    primary = (erasures >= 3) & (erasures <= 5)
    bursts = primary & np.array(["0" not in bin(i)[2:].strip("0") for i in range(256)])
    assert bursts.sum() == 15 and primary.sum() == 182
    regimes = dict(all=np.ones(256, bool), primary=primary, burst=bursts,
                   severe=erasures >= 6, complete=erasures <= 2)
    regimes.update({f"e{i}": erasures == i for i in range(9)})
    regimes.update({f"burst{i}": bursts & (erasures == i) for i in range(3, 6)})
    weights = np.array([sum((p/100)**n*((100-p)/100)**(8-n) for p in [10, 25, 40])/3
                        for n in erasures])
    same(weights.sum(), 1)
    same(s["primary_mass"], weights[primary].sum())
    metrics = {}
    for a in arms:
        data = sorted([r for r in bymask if r["arm"] == a], key=lambda r: int(r["mask"]))
        assert [int(r["mask"]) for r in data] == list(range(256))
        same([float(r["weight"]) for r in data], weights)
        assert np.array_equal([r["burst"] == "True" for r in data], bursts)
        for k, subset in regimes.items():
            rr, = [r for r in aggregate if r["arm"] == a and r["regime"] == k]
            same(float(rr["mass"]), weights[subset].sum())
            same(pair(rr), np.average(np.stack([pair(r) for r in data])[subset], 0, weights[subset]))
            vals = []
            for p in subjects:
                sub, = [r for r in bysub if r["arm"] == a and r["regime"] == k and int(r["subject"]) == p]
                vals.append(pair(sub))
                if k == "primary":
                    win = [r for r in bywin if r["arm"] == a and int(r["subject"]) == p]
                    assert [int(r["row0"]) for r in win] == s["data"]["selection"][str(p)]["rows"]
                    assert len(win) == 64
                    same(np.mean([pair(r) for r in win], 0), pair(sub))
            metrics[a, k] = np.array(vals)
            same(np.mean(vals, 0), pair(rr))
        same(np.mean(s["primary_seed_mse_diff"][a], 0), metrics[a, "primary"].mean(0))
    for a in arms:
        if not a.startswith("DescFree"):
            same(metrics[a, "severe"], metrics["IN", "severe"])
    rng = np.random.default_rng(14003)
    multiplicity = np.stack([np.bincount(r, minlength=6) for r in rng.choice(6, (10000, 6))])
    gain = []
    indiv = []
    for i, record in enumerate(s["effects_G2_G5"]):
        regime = "all" if i == 3 else "primary"
        choices = ["OUT", "OUT-efficient"] if i < 2 else [a for a in arms if a.startswith("DescFree")]
        best = min(choices, key=lambda a: sum(metrics[a, regime][:, 0]))
        assert best == record["vs"]
        x, y = [metrics[a, regime][:, int(i == 1)] for a in (best, "IN")]
        delta = x-y
        g = 100*delta.sum()/x.sum()
        ci = np.quantile(100*(multiplicity@delta)/(multiplicity@x), [.025, .975])
        same(g, record["gain"])
        same(ci, record["ci"])
        same(100*delta/x, record["subject"])
        same(100*(delta.sum()-delta)/(x.sum()-x), record["loso"])
        gain.append((g, ci[0]))
        indiv.append(delta)
    tests = read("rank_unit_tests")
    assert [r["rank"] for r in tests] == list(range(7))
    err = max(max(row) for row in s["deployment_max_by_loss"].values() if row is not None)
    lat = {r["arm"]: r for r in rows("latency_profile") if r["stage"] == "final"}
    assert len(lat) == 10 and all(int(r["n"]) == 1024 for r in lat.values())
    ratio = float(lat["OUT-efficient"]["median_ms"])/float(lat["IN"]["median_ms"])
    same(ratio, s["median_ratio"])
    gates = [max(t["maximum"] for t in tests) < 1e-10 and err < 1e-4]
    gates += [g >= goal and low > 0 for (g, low), goal in zip(gain, [3, 2, 2])]
    gates += [gain[3][0] >= -1, sum((indiv[0] > 0) & (indiv[2] > 0)) >= 5,
              float(lat["IN"]["p99_ms"]) <= 20, .95 <= ratio <= 1.05 and
              s["timing"]["GPU_minutes"] <= 45 and s["timing"]["CPU_seconds"] <= 1500
              and s["forbidden_reads"] == 0]
    assert gates == [s["gates"][f"G{i}"] for i in range(1, 9)]
    assert s["verdict"] == ("PASS" if all(gates) else "KILL")
    print("Reconciled 3840 arm-window rows, 2560 arm-mask rows, 1020 participant rows,",
          "170 regime rows, all bootstrap intervals, LOSO effects and gates.", s["verdict"])
    print("Audit CPU seconds", time.process_time()-CPU)


if __name__ == "__main__":
    verify()


def geometry():
    """Additional rectangular-factor checks after freezing all model results."""
    import run_r14_p3 as r

    x, _, _, dv, _, _ = r.load()
    z = x[dv] @ r.B
    l = np.linalg.cholesky(r.gram(z)+np.eye(6)*read("calibration")["descriptor"]["eps"])
    records = []
    rng = np.random.default_rng(14003)
    for width in range(1, 7):
        f = l[:, :, :width]
        c = f @ f.transpose(0, 2, 1)
        # Decouple the orientation of A from L. Rotate real DCT columns by
        # fixed-seed orthogonal frames. Solve L^T Z = sqrt(T) A for each probe.
        rot, _ = np.linalg.qr(rng.normal(size=(len(z), width, width)))
        for k in range(width+1):
            a = rot @ z[:, :width, :k]
            probe = np.zeros_like(z)
            if k:
                probe[:, :width, :k] = np.linalg.solve(
                    f[:, :width].transpose(0, 2, 1), r.SQ*a)
            y, trunc, rank = r.polar(probe, f, test=True)
            assert (rank == k).all()
            err = r.relative(r.gram(y @ r.B.T), c)
            bad = r.relative(r.gram(trunc), c)
            assert err.max() < 1e-10
            same(y, r.polar(probe, f))
            # Check nearest-point objective via the nuclear norm identity.
            objective = np.sum(y*probe, (1, 2))/128
            singular = np.linalg.svd(f.transpose(0, 2, 1) @ probe/r.SQ, compute_uv=False)
            same(objective, singular.sum(1))
            records.append(dict(columns=width, rank=k, windows=len(z),
                                maximum=err.max(), truncated_median=np.median(bad),
                                objective_max_abs=np.max(abs(objective-singular.sum(1)))))
    r.save("rank_supplement.json", records)
    print("Rectangular and square factors verified.", time.process_time()-CPU, "CPU seconds")


if __name__ == "__main__" and "--geometry" in sys.argv:
    geometry()
