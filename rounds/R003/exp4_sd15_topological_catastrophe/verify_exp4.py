"""CPU replay from per-image distortion, AlexNet distances and disk decisions."""
import argparse
import json
from pathlib import Path

import numpy as np

from topology_ops import FACTORS, RULE

Y, SD, GAUSS, BILAT, SHRINK, SAFE, PSNR_MATCH = ARMS = (
    "Noisy", "Learned-SD15-Prior", "Killer-Matched-Gaussian",
    "Killer-Matched-Bilateral", "Killer-Global-Step-Shrink", "Receiver-Bottleneck-SafeStep",
    "Global-Step-Shrink-PSNR")
DRAWS, SEED = 10000, 3004001
SIGMAS = ("0.20", "0.15", "0.25")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def validate(rows, n):
    require(len(rows) == len({r["image_id"] for r in rows}) == n, "image clusters")
    for row in rows:
        a = row["anchors"]
        m = np.asarray(a["margins"])
        pairs = np.asarray(a["pairs"])
        k = len(m)//2
        require(1 <= k <= 6 and pairs.shape == (2*k, 2, 2), "pair count")
        require(((pairs >= 2) & (pairs < 254)).all(), "disk outside image")
        d = np.linalg.norm(pairs[:, 0]-pairs[:, 1], axis=1)
        require(((12 <= d[:k]) & (d[:k] <= 32)).all() and
                ((6 <= d[k:]) & (d[k:] <= 24)).all(), "separation")
        require((m[:k] > 0).all() and (m[k:] < 0).all() and
                (abs(m) <= RULE["margin_fraction"]*a["tau"]).all(), "bridge margin")
        for f in FACTORS:
            require(a["truth"][f] == (m > (float(f)-1)*a["tau"]).astype(int).tolist(),
                    "inconsistent clean decisions")
        require(set(row["conditions"]) == set(SIGMAS), "noise levels")
        for arms in row["conditions"].values():
            require(set(arms) == set(ARMS), "incomplete pairing")
            for arm, v in arms.items():
                require(0 < v["mse"] <= 1 and 0 < v["bg_mse"] <= 1 and
                        np.isfinite(v["lpips"]), "invalid distortion")
                for f in FACTORS:
                    bits = v["conn"][f]
                    require(len(bits) == 2*k and set(bits) <= {0, 1}, "bad decisions")
                if arm in (SHRINK, SAFE, PSNR_MATCH):
                    require(0 < v["eta"] <= arms[SD]["eta"], "invalid step")


def counts(truth, noisy, pred, improves):
    t, y, p = (np.asarray(x, bool) for x in (truth, noisy, pred))
    eligible = (t == y) & improves
    return [sum(t & ~p), sum(t), sum(~t & p), sum(~t),
            sum(eligible & (p != t)), sum(eligible)]


def divide(a, b):
    return np.divide(a, b, where=b > 0, out=np.full_like(a, np.nan, dtype=float))


def estimate(v):
    if np.isnan(v).all():
        return None
    require(np.isfinite(v).all(), "undefined bootstrap replicate")
    if len(v) == 1:
        return float(v[0])
    lo, lcb, hi = np.quantile(v[1:], [0.025, 0.05, 0.975])
    return dict(mean=float(v[0]), ci95=[float(lo), float(hi)], lcb95=float(lcb))


def measure(rows, sigma, weights):
    """First row of weights is the original sample. Others resample whole images."""
    data = [r["conditions"][sigma] for r in rows]
    quality, topology = {}, {f: {} for f in FACTORS}
    rates = {f: {} for f in FACTORS}
    for arm in ARMS:
        v = [d[arm] for d in data]
        db = -10*np.log10([a["mse"] for a in v])
        lp = np.array([a["lpips"] for a in v])
        if arm == Y:
            db0, lp0 = db, lp
        improves = (db > db0) & (lp < lp0)
        metrics = dict(PSNR=db, LPIPS=lp, delta_PSNR=db-db0, delta_LPIPS=lp-lp0,
                       bg_gain=[d[Y]["bg_mse"]-d[arm]["bg_mse"] for d in data],
                       joint_improvement=improves)
        if arm in (SD, SHRINK, SAFE, PSNR_MATCH):
            metrics["eta"] = [a["eta"] for a in v]
        quality[arm] = {name: estimate(weights @ values/len(rows))
                        for name, values in metrics.items()}
        for f in FACTORS:
            c = np.array([counts(r["anchors"]["truth"][f], d[Y]["conn"][f],
                                 d[arm]["conn"][f], good)
                          for r, d, good in zip(rows, data, improves, strict=True)])
            fn, pos, fp, neg, errors, eligible = (weights @ c).T
            fnr, fpr = divide(fn, pos), divide(fp, neg)
            loss = (fnr+fpr)/2
            rates[f][arm] = loss
            topology[f][arm] = dict(FNR_conn=estimate(fnr), FPR_conn=estimate(fpr),
                                    L_top=estimate(loss), TFER=estimate(divide(errors, eligible)),
                                    pairs_positive=int(pos[0]), pairs_negative=int(neg[0]),
                                    TFER_errors=int(errors[0]), TFER_eligible=int(eligible[0]))
    return quality, topology, rates


def calibration(rows, sigma):
    q, top, _ = measure(rows, sigma, np.ones((1, len(rows))))
    target = q[SD]["bg_gain"]
    require(target > 0, "nonpositive target")
    mismatch = {a: abs(q[a]["bg_gain"]/target-1) for a in (GAUSS, BILAT, SHRINK)}
    require(max(mismatch.values()) <= .05, "unmatched gain")
    require(abs(q[SHRINK]["eta"]-q[SAFE]["eta"]) < 1e-12 and
            q[SHRINK]["eta"] < q[SD]["eta"], "unmatched mean step")
    require(abs(q[PSNR_MATCH]["PSNR"]-q[SAFE]["PSNR"]) < 1e-6 and
            q[PSNR_MATCH]["eta"] < q[SD]["eta"], "unmatched PSNR control")
    best = min((GAUSS, BILAT), key=lambda a: top["1.0"][a]["L_top"])
    return dict(classical=best, quality=q, relative_gain_error=mismatch,
                L_top={a: top["1.0"][a]["L_top"] for a in ARMS},
                shrink_minus_safe_dB=q[SHRINK]["PSNR"]-q[SAFE]["PSNR"])


def gates(q, top):
    loss = q[SD]["PSNR"]["mean"]-q[SAFE]["PSNR"]["mean"]
    extra = top[SAFE]["FPR_conn"]["mean"]-top[SD]["FPR_conn"]["mean"]
    mechanism = (q[SD]["delta_PSNR"]["mean"] > 0 and q[SD]["delta_LPIPS"]["mean"] < 0
                 and top["D_4"]["lcb95"] > .020)
    protection = top["G_safe"]["lcb95"] > .010 and loss <= .20 and extra <= .005
    return dict(mechanism=mechanism, protection=protection, mmi_passed=mechanism and protection,
                learned_minus_safe_dB=loss, safe_minus_learned_FPR=extra)


def summarize(rows):
    validate(rows, 100)
    lock = rows[0]["lock"]
    require(lock["rule"] == RULE and lock["n_cal"] == 50, "wrong lock")
    draws = np.random.default_rng(SEED).integers(100, size=(DRAWS, 100))
    weights = np.vstack([np.ones(100), *[np.bincount(d, minlength=100) for d in draws]])
    results = {}
    for sigma in SIGMAS:
        cfg = lock["settings"][sigma]
        best = cfg["calibration"]["classical"]
        require(best == min((GAUSS, BILAT), key=cfg["calibration"]["L_top"].get),
                "classical choice")
        for r in rows:
            arms = r["conditions"][sigma]
            require(arms[PSNR_MATCH]["eta"] == cfg["eta_psnr"] < .7, "PSNR control step")
            require(arms[SHRINK]["eta"] == cfg["eta_shrink"] < arms[SD]["eta"] == 0.7,
                    "unlocked steps")
        q, top, rates = measure(rows, sigma, weights)
        for f in FACTORS:
            v = rates[f]
            top[f]["D_4"] = estimate(v[SD]-v[best])
            top[f]["G_safe"] = estimate(v[SHRINK]-v[SAFE])
            top[f]["G_safe_psnr"] = estimate(v[PSNR_MATCH]-v[SAFE])
        results[sigma] = dict(quality=q, topology=top, classical=best)
    primary = results["0.20"]
    decision = gates(primary["quality"], primary["topology"]["1.0"])
    return dict(experiment="R003-EXP4", split="dev_eval", n_images=len(rows),
                primary_sigma="0.20", primary_factor="1.0", lock=lock,
                bootstrap=dict(cluster="image_id", seed=SEED, draws=DRAWS,
                               ci95="paired percentile 2.5/97.5", lcb95="one-sided percentile 5"),
                results=results, **decision)


def compare(a, b):
    if isinstance(a, dict):
        require(isinstance(b, dict) and a.keys() == b.keys(), "summary keys")
        return max((compare(v, b[k]) for k, v in a.items()), default=0)
    if isinstance(a, list):
        require(isinstance(b, list) and len(a) == len(b), "summary length")
        return max((compare(x, y) for x, y in zip(a, b)), default=0)
    if isinstance(a, float):
        delta = abs(a-b)
        require(delta < 1e-12, f"metric differs by {delta}")
        return delta
    require(type(a) is type(b) and a == b, "non-numeric mismatch")
    return 0


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def verify(out, summary):
    rows = read(out/"dev_per_image.jsonl")
    expected = summarize(rows)
    error = compare(expected, json.loads(summary.read_text()))
    lock = expected["lock"]
    if (out/"cal_per_image.jsonl").exists():
        cal = read(out/"cal_per_image.jsonl")
        validate(cal, 50)
        require(not {r["image_id"] for r in cal} & {r["image_id"] for r in rows}, "overlap")
        compare(lock, json.loads((out/"calibration_lock.json").read_text()))
        for sigma in SIGMAS:
            error = max(error, compare(calibration(cal, sigma), lock["settings"][sigma]["calibration"]))
    print(f"Verified {len(rows)} images, {DRAWS} draws, max absolute error {error:.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--summary_out", type=Path, required=True)
    args = parser.parse_args()
    verify(args.out_dir, args.summary_out)
