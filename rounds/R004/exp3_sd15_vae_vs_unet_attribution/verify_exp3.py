"""Independent CPU audit. No inference or production statistics imports."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

NAMES = ("FNR_bridge", "FPR_gap", "L_top", "PSNR", "bg_MSE", "LPIPS")
ARMS = ("bilateral", "gamma0", "gamma25", "gamma50", "gamma1", "vae_raw", "perm_residual",
        "bilat_morph_frontier", "local_likelihood_gate", "shuffled_likelihood_gate")
SIGMAS = ("0.00", "0.00_t10", "0.10", "0.20", "0.30")
HERE = Path(__file__).resolve().parent


def require(valid, message):
    if not valid:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def compare(x, y, path="summary"):
    if isinstance(x, dict):
        require(isinstance(y, dict) and x.keys() == y.keys(), "keys differ at "+path)
        return max((compare(x[k], y[k], path+"/"+k) for k in x), default=0.)
    if isinstance(x, list):
        require(isinstance(y, list) and len(x) == len(y), "length differs at "+path)
        return max((compare(a, b, path+"/"+str(i)) for i, (a, b) in enumerate(zip(x, y))), default=0.)
    if isinstance(x, (float, np.floating)):
        require(type(y) in (int, float), "not numeric at "+path)
        diff = abs(float(x)-y)
        require(diff < 1.e-12, f"error {diff} at {path}")
        return diff
    require(type(x) == type(y) and x == y, "mismatch at "+path)
    return 0.


def validate(rows, cal=False):
    require(len({r["image_id"] for r in rows}) == len(rows), "duplicate image")
    for r in rows:
        a = r["anchors"]
        p = np.asarray(a["pairs"])
        t = a["truth"]["1.0"]
        k = len(t)//2
        require(0 < k <= 6 and t == [1]*k+[0]*k, "truth imbalance")
        require(p.shape == (2*k, 2, 2) and p.min() >= 2 and p.max() <= 253, "disk bounds")
        d = np.linalg.norm(p[:, 1]-p[:, 0], axis=-1)
        require(min(d[:k]) >= 12 and max(d[:k]) <= 32 and
                min(d[k:]) >= 6 and max(d[k:]) <= 24, "anchor distance")
        m = np.asarray(a["margins"])
        require(max(abs(m)) <= .5*a["tau"] and np.all(m != 0), "anchor margin")
        for f in ("0.9", "1.0", "1.1"):
            require(a["truth"][f] == (m > (float(f)-1)*a["tau"]).astype(int).tolist(), "truth")
        require(set(r["conditions"]) == set(SIGMAS), "missing sigma")
        for v in r["conditions"].values():
            require(set(v["arms"]) == set(ARMS), "missing arm")
            require(v["residual_norm"] == v["perm_norm"] > 0 and v["candidates"] >= 0, "intervention")
            for item in v["arms"].values():
                validate_item(item, 2*k)
        for arm in ("gamma0", "vae_raw", "bilateral"):
            require(r["conditions"]["0.00"]["arms"][arm] ==
                    r["conditions"]["0.00_t10"]["arms"][arm], "clean control inconsistency")
        if cal:
            continue
        idx = [j for j, pair in enumerate(p) if np.min(pair)-7 >= 2]
        require(idx == r["phase_indices"], "phase alignment")
        require(set(r["phases"]) == {"0.00", "0.20"}, "phase sigma")
        for sigma, points in r["phases"].items():
            require(len(points) == 64, "phase count")
            for arm, measured in points[0].items():
                center = r["conditions"][sigma]["arms"][arm]["conn"]
                require(measured["conn"] == [center[j] for j in idx], "phase zero decisions")
            for v in points:
                require(set(v) == {"gamma0", "bilateral", "vae_raw"}, "phase arms")
                for item in v.values():
                    validate_item(item, len(idx))


def validate_item(item, n):
    require(0 < item["mse"] <= 1 and 0 < item["bg_mse"] <= 1 and
            math.isfinite(item["lpips"]), "distortion")
    require(len(item["conn"]) == n and set(item["conn"]) <= {0, 1}, "connectivity")


def distribution(rows, weight, phase=None):
    # Build independent matrices of image-wise counts. Resample by image multiplicity.
    targets = []
    for r in rows:
        truth = r["anchors"]["truth"]["1.0"]
        targets.append(truth if phase is None else [truth[j] for j in r["phase_indices"]])
    positives = weight @ np.array([sum(t) for t in targets])
    negatives = weight @ np.array([t.count(0) for t in targets])

    def compute(items):
        per_image = []
        for t, obs in zip(targets, items, strict=True):
            preds = obs["conn"]
            fn = sum(a == 1 and b == 0 for a, b in zip(t, preds))
            fp = sum(a == 0 and b == 1 for a, b in zip(t, preds))
            per_image.append([fn, fp, 10*math.log10(1/obs["mse"]), obs["bg_mse"], obs["lpips"]])
        totals = weight @ np.array(per_image)
        fnr, fpr = totals[:, 0]/positives, totals[:, 1]/negatives
        return np.column_stack([fnr, fpr, .5*fnr+.5*fpr, totals[:, 2:]/len(rows)])
    return compute, dict(bridges=int(positives[0]), gaps=int(negatives[0]))


def ci(x):
    v = np.sort(x[1:])
    require(len(v) == 10000 and np.isfinite(x).all(), "bootstrap shape or nonfinite")
    def percentile(p):
        j, part = divmod(p*9999, 1)
        return float(v[int(j)]*(1-part)+v[int(j)+1]*part)
    return dict(mean=float(x[0]), ci95=[percentile(.025), percentile(.975)])


def columns(values):
    return {key: ci(x) for key, x in zip(NAMES, values.T, strict=True)}


def replay(rows, holdout):
    n = len(rows)
    indices = np.random.default_rng(3004).choice(n, (10000, n), replace=True)
    weight = np.zeros((10001, n))
    weight[0, :] = 1
    np.add.at(weight[1:], (np.arange(10000)[:, None], indices), 1)
    compute, counts = distribution(rows, weight)
    results, changes = {}, {}
    for s in SIGMAS:
        values = {a: compute([r["conditions"][s]["arms"][a] for r in rows]) for a in ARMS}
        g = values["gamma1"]
        b = values["bilateral"]
        z = values["gamma0"]
        p = values["perm_residual"]
        gate = values["local_likelihood_gate"]
        vae = (z-b)[:, 1]
        u = changes[s] = (g-z)[:, 1]
        total = (g-b)[:, 1]
        require(np.allclose(total, vae+u, rtol=0, atol=1e-15), "additivity")
        att = dict(Delta_VAE=ci(vae), Delta_UNet=ci(u), Delta_total=ci(total),
                   UNet_minus_VAE=ci(u-vae), directed_minus_permuted=ci((g-p)[:, 1]),
                   permuted_minus_VAE=ci((p-z)[:, 1]))
        paired = dict(gamma1_minus_gate=columns(g-gate),
                      shuffled_minus_gate=columns(values["shuffled_likelihood_gate"]-gate),
                      gamma1_minus_bilateral=columns(g-b),
                      gamma1_minus_morph=columns(g-values["bilat_morph_frontier"]),
                      gamma1_minus_perm=columns(g-p))
        results[s] = dict(arms={a: columns(v) for a, v in values.items()}, paired=paired, attribution=att)
        if s == "0.20":
            if not holdout:
                require(n == 100 and counts == dict(bridges=600, gaps=600), "dev support")
                require(max(abs(np.r_[g[0, :2], b[0, :2]]-np.array([226, 87, 296, 47])/600)) < 1e-5,
                        "reference reproduction")
            flags = dict(VAE_dominant=bool(ci(vae-u)["ci95"][0] > 0 and ci(vae)["ci95"][0] > 0),
                         UNet_dominant=bool(ci(u-vae)["ci95"][0] > 0 and ci(u)["ci95"][0] > 0),
                         Dual_pathway=bool(min(ci(u)["ci95"][0], ci(vae)["ci95"][0]) > 0),
                         Gate_rescued=bool(ci(g[:, 1]-gate[:, 1])["ci95"][0] > 0 and
                             ci(values["shuffled_likelihood_gate"][:, 2]-gate[:, 2])["ci95"][0] > 0
                             and gate[0, 0] <= g[0, 0]))
    compute_phase, support = distribution(rows, weight, True)
    phases = {}
    for s in ("0.00", "0.20"):
        phases[s] = {}
        for arm in ("bilateral", "vae_raw", "gamma0"):
            points, curve = [], []
            for k in range(64):
                mat = compute_phase([r["phases"][s][k][arm] for r in rows])
                points.append(columns(mat))
                curve.append(mat[:, 1])
            grid = np.column_stack(curve)
            width = grid.max(1)-grid.min(1)
            sd = np.sqrt(np.mean(np.square(grid-grid.mean(1, keepdims=True)), 1))
            obj = dict(points=points, range=ci(width), std=ci(sd))
            if arm == "bilateral":
                basewidth, basesd = width, sd
            else:
                obj["minus_bilateral"] = dict(range=ci(width-basewidth), std=ci(sd-basesd))
                if s == "0.20" and arm == "gamma0":
                    flags["Phase_sensitive"] = ci(width-basewidth)["ci95"][0] > 0
            phases[s][arm] = obj
    return dict(experiment="R004-EXP3", split="holdout" if holdout else "dev_eval", n_images=n,
                bootstrap=dict(cluster="image_id", draws=10000, seed=3004, ci95="percentile"),
                pairs=counts, phase_pairs=support, phase_order="8*dy+dx", primary_sigma="0.20",
                phase=phases, results=results, I_ch=ci(changes["0.20"]-changes["0.00"]),
                I_ch_t10=ci(changes["0.20"]-changes["0.00_t10"]), lock=rows[0]["lock"],
                exploratory_gates=flags, preregistered_gates=dict.fromkeys(flags))


def check_lock(root, rows, prefix, log):
    lock = rows[0]["lock"]
    require(lock["manifest_sha256"] == "34110699427fba2903953b27e332f944a2f875b92535534214a97ca925aa7986"
            and lock["size"] == 512 and lock["eta"] == .70 and lock["n_cal"] == 50, "lock")
    require(lock["settings"]["0.00"]["t"] == lock["settings"]["0.10"]["t"]
            and lock["settings"]["0.00_t10"]["t"] == 10, "clean timing")
    ref_path = HERE.parents[1]/"R003"/"exp4_sd15_topological_catastrophe"/"dev_summary.json"
    require(digest(ref_path) == lock["reference_sha256"], "reference changed")
    orig = json.loads(ref_path.read_text())["lock"]["settings"]["0.20"]
    require(lock["settings"]["0.20"]["t"] == orig["t"] and
            lock["settings"]["0.20"]["bilateral"] == orig["filters"]["Killer-Matched-Bilateral"],
            "reference settings")
    for name in ("protocol.py", "phases.py"):
        require(digest(HERE/name) == lock["source_sha256"][name], "source changed")
    receipt = json.loads((root/(prefix+"_receipt.json")).read_text())
    frozen = root/"calibration_lock.json"
    require(digest(frozen) == digest(HERE/"calibration_lock.json") == receipt["lock_sha256"]
            and lock == json.loads(frozen.read_text()), "lock changed")
    require(receipt["log_sha256"] == digest(log) and receipt["phase_nfe"] == 0 and
            receipt["gpu"] == 3 and receipt["eval_nfe"] == len(rows)*5, "receipt")
    cal = [json.loads(line) for line in (root/"cal_per_image.jsonl").read_text().splitlines()]
    validate(cal, True)
    require(len(cal) == 50 and not {r["image_id"] for r in rows} & {r["image_id"] for r in cal}, "split")
    for s, cfg in lock["settings"].items():
        if "grid" in cfg:
            require(cfg["t"] == max(cfg["grid"], key=lambda v: v["delta_PSNR"]-10*v["delta_LPIPS"])["t"],
                    "t search")
        per, _ = distribution(cal, np.ones((1, 50)))
        for arm, key in [("gamma1", "cal_target"), ("bilat_morph_frontier", "cal_match"),
                         ("local_likelihood_gate", "cal_llr")]:
            values = per([r["conditions"][s]["arms"][arm] for r in cal])[0]
            target = cfg[key]
            if key == "cal_llr":
                target = min(target, key=lambda v: (round(v["FPR"]+v["FNR"], 12), v["FPR"], v["tau"]))
                require(target["tau"] == cfg["tau_llr"], "gate selection")
            compare(dict(FNR=values[0], FPR=values[1]), {k: target[k] for k in ("FNR", "FPR")}, key)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--summary_out", type=Path)
    parser.add_argument("--eval_holdout", action="store_true")
    parser.add_argument("--allow_holdout_confirm", action="store_true")
    a = parser.parse_args()
    require(a.eval_holdout == a.allow_holdout_confirm, "separate Stage 5 confirmation required")
    prefix = "holdout" if a.eval_holdout else "dev"
    summary = a.summary_out or HERE/(prefix+"_summary.json")
    require(not a.out_dir.resolve().is_relative_to(HERE.parents[2])
            and summary.resolve() == HERE/(prefix+"_summary.json"), "unexpected path")
    log = a.out_dir/(prefix+"_per_image.jsonl")
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    validate(rows)
    check_lock(a.out_dir, rows, prefix, log)
    result = replay(rows, a.eval_holdout)
    diff = compare(result, json.loads(summary.read_text()))
    print(f"Verified {len(rows)} images, 10000 paired draws, max_abs_diff={diff:.17g}")


if __name__ == "__main__":
    main()
