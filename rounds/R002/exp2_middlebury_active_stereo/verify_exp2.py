"""Independent audit. Does not import the acquisition, fitting or reporting code."""
import argparse
import hashlib
import json
import struct
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(1)
A = ["P_A", "P_B", "D_LL", "D_RR", "D_LR", "D_RL", "MD", "NP_A", "NP_B"]
M = ["roi_Bad2", "roi_MAE", "full_Bad2", "full_MAE"]
S = ["00", "10", "01", "11"]
Q = np.arange(5) / 8.
PROB = np.column_stack((Q, .5-Q, .5-Q, Q))
NAMES = ["Fixed-Dispersed (D)", "Fixed-Complementary-Stereo (P)",
         "Killer-Stereo-MultiDescription", "Best-Correlation-Blind",
         "Adaptive-True-q", "Adaptive-Shuffled-q", "No-Joint-Stereo-Ablation"]
LINKS = [["AL", "AR"], ["BL", "BR"], ["AL", "BL"], ["AR", "BR"],
         ["AL", "BR"], ["AR", "BL"], ["M0", "M1"]]


def require(ok, label):
    if not ok:
        raise ValueError(label)


def path(value):
    p = Path(value)
    require(not {"..", "holdout_locked"}.intersection(p.parts), "forbidden path")
    for parent in (*reversed(p.parents), p):
        require(not parent.is_symlink(), "unsafe path")
    return p


def sha(data):
    return hashlib.sha256(data).hexdigest()


class Audit:
    def __init__(self):
        self.error = 0.
        self.count = 0

    def compare(self, actual, expected, name):
        if isinstance(expected, dict):
            require(actual.keys() == expected.keys(), name + " keys")
            for k, v in expected.items():
                self.compare(actual[k], v, name + "/" + k)
        elif isinstance(expected, (str, bool)) or expected is None:
            require(actual == expected, name)
        else:
            x, y = np.asarray(actual, float), np.asarray(expected, float)
            require(x.shape == y.shape, name + " shape")
            diff = float(np.max(abs(x-y)))
            require(diff < 1e-12, f"{name} absolute discrepancy {diff}")
            self.error = max(self.error, diff)
            self.count += x.size


def wire_check(row, directory):
    h, w = row["shape"]
    a, b = row["targets"].values()
    require(a["risk"] >= b["risk"] and (abs(a["x"]-b["x"]) >= 112 or
            abs(a["y"]-b["y"]) >= 112), "window overlap/order")
    require(0 < row["counts"]["roi"] <= min(25088, row["counts"]["full"])
            and row["counts"]["full"] <= h*(w-96), "invalid mask counts")
    require(len(row["preview_bytes"]) == 2 and min(row["preview_bytes"]) > 0 and
            row["total_bytes"] == 16384 + sum(row["preview_bytes"]), "preview charge")
    require(set(row["packets"]) == set("AL AR BL BR M0 M1".split()), "packet set")
    for label, meta in row["packets"].items():
        data = path(directory / (label+".bin")).read_bytes()
        require(len(data) == meta["bytes"] == 8192 and sha(data) == meta["sha256"], "wire")
        sig, n, quality, length = struct.unpack(">4sBBH", data[:8])
        order = ["AL", "AR", "BL", "BR"] if label[0] == "M" else [label]
        scale = {"M0": .60, "M1": .67}.get(label, 1.)
        require(sig == b"ST01" and n == len(order) and scale == meta["scale"] and
                quality == meta["quality"] and 1 <= quality <= 98, "prefix")
        pos = 8+14*n
        require(pos == meta["header"] and length == meta["payload"], "overhead")
        for j, key in enumerate(order):
            code, x, y, dx, dy, size = struct.unpack_from(">2sHHHHI", data, 8+j*14)
            require(code.decode() == key and row["boxes"][key] == [x,y,dx,dy]
                    and x+dx <= w and y+dy <= h, "packet coordinates")
            t = row["targets"][key[0]]
            require(t["size"] == 112 and y <= t["y"] and y+dy >= t["y"]+112 and
                    x <= t["x"]-(95 if key[1] == "R" else 0) and
                    x+dx >= t["x"]+112, "search coverage")
            jpeg = data[pos:pos+size]
            require(jpeg[:2] == b"\xff\xd8" and jpeg[-2:] == b"\xff\xd9", "JPEG framing")
            decoded = cv2.imdecode(np.frombuffer(jpeg, np.uint8), 0)
            require(decoded.shape == (round(dy*scale), round(dx*scale)), "resolution")
            pos += size
        require(pos == 8+14*n+length and 8192-pos == meta["padding"]
                and not any(data[pos:]), "wire padding")


def scores(row, audit):
    states = row["states"]
    require(set(states) == set(A) and all(set(s) == set(S) for s in states.values()), "states")
    data = np.array([[[states[a][s][m] for m in M] for s in S] for a in A])
    require(np.isfinite(data).all() and data.min() >= 0 and data.max() <= 100, "errors")
    for i, name in ((0,"roi"), (2,"full")):
        count = data[:, :, i] * row["counts"][name] / 100
        require(abs(count-np.rint(count)).max() < 1e-8, "noninteger Bad2 count")
    require((data[:, 0] == data[0, 0]).all(), "different previews")
    require((data[7:, :3] == data[:2, :3]).all(), "ablation changed singles")
    for i, (left, right) in enumerate(LINKS[2:6], 2):
        require((data[i,1] == data[0,1+int(left[1]=="R")]).all() and
                (data[i,2] == data[1,1+int(right[1]=="R")]).all(), "single inconsistency")
    expected = PROB @ data
    gains = data[:, :1] - data
    gamma = gains[:,3] - gains[:,1] - gains[:,2]
    audit.compare(row["expected"], {a: dict(zip(M, expected[i].T)) for i,a in enumerate(A)},
                  "four-state expectation")
    audit.compare(row["gamma"], {m: dict(zip(A, gamma[:,i])) for i,m in enumerate(M)}, "gamma")
    require(abs(gamma[2:6]).max() < 1e-12, "dispersed disjoint additivity")
    return expected, gamma, gains[:7,1:,0].flatten()


def refit(x, y):
    mu, sd = x.mean(0), x.std(0)
    sd[sd < 1e-8] = 1
    z = (x-mu)/sd
    # Dual ridge check against the primal solution stored by the runner.
    beta = z.T @ np.linalg.solve(z @ z.T + 10*np.eye(len(z)), y-y.mean(0))
    return dict(center=mu, scale=sd, intercept=y.mean(0), coef=beta)


def selections(features, model):
    pred = model["intercept"] + ((features-model["center"])/model["scale"]) @ model["coef"]
    best = (pred.reshape(7, 3) @ PROB[:,1:].T).argmax(0)
    return np.array([[2]*5, [0]*5, [6]*5, [best[2]]*5, best, best[::-1],
                     [j+7 if j < 2 else j for j in best]])


def ci(series):
    # Independently interpolate percentile order statistics.
    a = np.sort(series[1:], axis=0)

    def at(p):
        i, f = divmod(p*(len(a)-1), 1)
        j = int(i)
        return a[j] + f*(a[j+1]-a[j])

    return dict(mean=series[0], ci95_low=at(.025), ci95_high=at(.975))


def cluster(rows, matrix):
    families = sorted({r["scene_family"] for r in rows})
    groups = [[i for i,r in enumerate(rows) if r["scene_family"] == f] for f in families]
    totals = np.stack([matrix[g].sum(0) for g in groups])
    n = len(groups)
    picks = np.random.default_rng(200602).integers(0, n, (2000,n))
    counts = np.array(list(map(len, groups)))[picks].sum(1)
    resampled = totals[picks].sum(1)/counts[:,None]
    return np.vstack((matrix.mean(0), resampled))


def metric(rows, errors, gamma, selected, bad2):
    front = np.arange(len(rows))[:,None,None]
    arms = errors[front, selected, np.arange(5)]
    diff = arms[:,[3,5,2]] - arms[:,4:5]
    batch = cluster(rows, np.column_stack((errors.reshape(len(rows),45), gamma,
                                          arms.reshape(len(rows),35), diff.reshape(len(rows),15))))
    e = batch[:,:45].reshape(-1,9,5)
    g = batch[:,45:54]
    policy = batch[:,54:89].reshape(-1,7,5)
    paired = batch[:,89:].reshape(-1,3,5)
    j = g[:,0]-g[:,2]
    i = g[:,7]-g[:,2]
    low = e[:,[0,1,6],0].min(1)-e[:,2:6,0].min(1)
    high = e[:,2:7,-1].min(1)-e[:,:2,-1].min(1)
    stats = dict(Gamma_P=g[:,0], Gamma_D=g[:,2], Gamma_P_indep=g[:,7],
                 DeltaGamma_joint=j, DeltaGamma_indep=i, I_stereo=g[:,0]-g[:,7],
                 fixed_D_at_0=e[:,0,0]-e[:,2,0], fixed_P_at_half=e[:,2,-1]-e[:,0,-1],
                 D_vs_rest_at_0=low, P_vs_rest_at_half=high,
                 reversal_joint=(e[:,2,-1]-e[:,0,-1])-(e[:,2,0]-e[:,0,0]),
                 reversal_indep=(e[:,2,-1]-e[:,7,-1])-(e[:,2,0]-e[:,7,0]))
    keep = abs(i[0]/j[0]) if abs(j[0]) > 1e-12 else None

    def grid(names, values):
        return {k: dict(by_q=ci(v), avg=ci(v.mean(1))) for k,v in zip(names, values.swapaxes(0,1))}

    reductions = grid([NAMES[k] for k in (3,5,2)], paired)
    result = dict(arms=grid(NAMES,policy), adaptive_reductions=reductions,
                  interactions={k:ci(v) for k,v in stats.items()},
                  action_errors={k:ci(e[:,idx]) for idx,k in enumerate(A)},
                  action_gamma={k:ci(v) for k,v in zip(A,g.T)}, retention=keep)
    if bad2:
        criteria = dict(stable_reversal=all(ci(v)["ci95_low"] > 0 for v in
                        [low, high, stats["fixed_D_at_0"], stats["fixed_P_at_half"]]),
                        positive_Gamma_P=ci(g[:,0])["ci95_low"] > 0,
                        attenuation_over_25pct=keep is not None and keep < .75,
                        positive_I_stereo=g[0,0] > g[0,7])
        for key, reduction in reductions.items():
            criteria[key] = reduction["avg"]["ci95_low"] > 0 and reduction["avg"]["mean"] >= .5
        result["mmi"] = dict(tests=criteria, passed=all(criteria.values()))
    return result


def verify(out, summary_path, cal_path=None):
    audit = Audit()
    summary = json.loads(path(summary_path).read_bytes())
    cfg = summary["config"]
    mode = summary["mode"]
    require(mode in ("dev","eval") and cfg["q"] == Q.tolist() and cfg["p"] == .5
            and cfg["states"] == S and cfg["arms"] == NAMES and cfg["budget"] == 8192
            and cfg["actions"] == dict(zip(A,LINKS)) and cfg["ridge"] == 10
            and cfg["seed"] == 200602 and cfg["reps"] == 2000, "protocol mismatch")
    for name in ("run_exp2.py", "analysis_exp2.py", "stereo.py"):
        require(cfg["source"][name] == sha(Path(__file__).with_name(name).read_bytes()), "source")
    raw = path(out/(mode+"_per_sample.jsonl")).read_bytes()
    cal = path(cal_path or out/"calibration.json").read_bytes()
    require(sha(raw) == summary["raw_sha256"] and sha(cal) == summary["calibration_sha256"],
            "file checksum mismatch")
    frozen = json.loads(cal)
    require(frozen["protocol"] == sha(json.dumps(cfg,separators=(",",":")).encode()) and
            frozen["fold"] == "dev_cal" and len(frozen["train_ids"]) == 7, "calibration")
    rows = [json.loads(line) for line in raw.splitlines()]
    pre = json.loads(path(out/(mode+"_preflight.json")).read_bytes())
    require(pre == summary["preflight"] and pre["scene_id"] == rows[0]["scene_id"] and
            pre["scale"] == 3 and pre["offset"] == 0 and
            (mode == "eval" or pre["median_abs_px"] < 2), "geometry")
    ids = [r["scene_id"] for r in rows]
    families = [r["scene_family"] for r in rows]
    require(len(ids) == len(set(ids)), "duplicate scene")
    for k,r in enumerate(rows):
        wire_check(r, out/(mode+"_packets")/str(k))
    expected, gamma, y = map(np.stack, zip(*(scores(r,audit) for r in rows)))
    x = np.array([r["features"] for r in rows])
    if mode == "dev":
        require([r["role"] for r in rows] == ["dev_cal"]*7+["dev_eval"]*8 and
                len(set(families)) == 9 and frozen["train_ids"] == ids[:7] and
                frozen["families"] == sorted(set(families[:7])), "split")
        model = refit(x[:7], y[:7])
        audit.compare({k:frozen[k] for k in model}, model, "frozen coefficients")
        parts = {"dev_eval":list(range(7,15)), "dev_explore_lofo":list(range(15))}
        folds = {f:[u for u,v in zip(ids,families) if v != f] for f in set(families)}
        require(summary["lofo_training_ids"] == folds, "family leak")
    else:
        model = {k:np.asarray(frozen[k]) for k in ("center","scale","intercept","coef")}
        parts = {"eval_only":list(range(len(rows)))}
    require(set(summary["tables"]) == set(parts), "table set")
    for name, indices in parts.items():
        table = summary["tables"][name]
        items = [rows[j] for j in indices]
        fam = {r["scene_family"] for r in items}
        require(table["scene_ids"] == [ids[j] for j in indices] and
                table["n_scenes"] == len(items) and table["n_families"] == len(fam), "table split")
        choices = []
        for j in indices:
            if name == "dev_explore_lofo":
                train = np.array(families) != families[j]
                estimator = refit(x[train],y[train])
            else:
                require(not fam.intersection(frozen["families"]) and
                        ids[j] not in frozen["train_ids"], "calibration leak")
                estimator = model
            chosen = selections(x[j], estimator)
            require(np.array(A)[chosen].tolist() == rows[j]["policies"][name], "wrong decision")
            choices.append(chosen)
        for k, arm in enumerate(NAMES):
            counts = {a: [sum(c[k,t] == u for c in choices) for t in range(5)]
                      for u, a in enumerate(A)}
            require(table["action_counts_by_q"][arm] == {a:v for a,v in counts.items() if sum(v)},
                    "policy frequencies")
        result = {m:metric(items,expected[indices,:,:,k],gamma[indices,:,k],
                           np.stack(choices), k in (0,2)) for k,m in enumerate(M)}
        audit.compare(table["metrics"], result, name)
        verdict = "PASS" if all(result[m]["mmi"]["passed"] for m in M[::2]) else "ARCHIVE"
        require(table["verdict"] == verdict, "MMI")
        if name != "dev_explore_lofo":
            require(summary["verdict"] == verdict, "primary verdict")
    return dict(audit="PASS", max_abs_error=audit.error, numbers_checked=audit.count,
                packets_checked=6*len(rows), verdict=summary["verdict"],
                raw_sha256=sha(raw), summary_sha256=sha(path(summary_path).read_bytes()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=path, required=True)
    parser.add_argument("--summary_out", type=path, default=Path("dev_summary.json"))
    parser.add_argument("--cal_file", type=path)
    args = parser.parse_args()
    print(json.dumps(verify(args.out_dir, args.summary_out, args.cal_file), indent=2))
