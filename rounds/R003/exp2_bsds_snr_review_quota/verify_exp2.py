"""Reconstruct all reported results from the development image ledger."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

SEED = 20261228
N = 2400
GRID = (-18, -12, -6, 0, 6, 12, 18)
PAIR = (-12, 12)
ARMS = ("Adaptive-True-SNR-FreeQuota", "Killer-Monotonic-LowSNR-Priority",
        "Equal-Split-Quota", "Pooled-No-CSI", "Shuffled-SNR-CSI", "Digital-ProbMap-Baseline")
FEES = {"real_0.05": .05, "real_0.00": 0., "real_0.02": .02, "ideal_0.05": .05,
        "ideal_0.20": .20}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def check_counts(rows):
    require(len(rows) == 100 and sum("development" in r for r in rows) == 1, "ledger size")
    info = rows[0]["development"]
    dev = info["dev_train"] + info["dev_cal"]
    require(len(info["dev_train"]) == len(info["dev_cal"]) == 50, "development size")
    require(len({r["image_id"] for r in rows + dev}) == 200, "image overlap")
    for r in dev + rows:
        require(r["shape"] in ([40, 60], [60, 40]) and r["humans"] >= 4, "geometry or roles")
        require(abs(r["power"]-1) < 1e-12 and 0 <= r["positives"] <= N, "power or target")
    for r in dev:
        require(0 <= r["extra_variance_sum"] <= N/4 and 0 <= r["disagreements"] <= N,
                "invalid disagreement")
    for r in rows:
        require(set(r["chow"]) == set(map(str, GRID)) and set(r["review"]) == set(FEES),
                "missing conditions")
        for count, wrong, expected in r["chow"].values():
            require(0 <= count <= N and 0 <= wrong <= N-count and 0 <= expected <= .2*N+1e-9,
                    "invalid Chow counts")
        for s in PAIR:
            require(4 < r["packet_bytes"][str(s)] <= N*.5*math.log2(1+10**(s/10)),
                    "packet over capacity")
        for key, arms in r["review"].items():
            require(set(arms) == set(ARMS), "missing arm")
            for arm, ((l, el), (h, eh)) in arms.items():
                require(all(type(n) is int and 0 <= n <= N for n in (l, el, h, eh))
                        and l+h <= 240, "review budget or error count")
                if key.startswith("ideal"):
                    require(l+el <= N and h+eh <= N, "oracle errors")
                if arm == ARMS[1]:
                    require(h <= l, "monotonic quota")
                if arm == ARMS[2]:
                    require(max(l, h) <= 120, "equal quota")


def interval(value, draws):
    lo, lcb, hi = np.quantile(draws, [.025, .05, .975])
    return dict(estimate=float(value), lcb95=float(lcb), ci95=[float(lo), float(hi)])


def ratio(h, total):
    return h/np.maximum(total, 1e-12)


def paired(free, mono, fee, idx, audit):
    """Independent resampling paths for direct image draws and frequency weights."""
    low, high = free[:, 0, 0], free[:, 1, 0]
    total = low+high
    if audit:
        def risk(counts):
            return (counts[:, :, 1].sum(1) + fee*counts[:, :, 0].sum(1))/(2*N)
        diff = risk(mono)-risk(free)
        sampled = idx @ diff / len(diff)
        share = ratio(idx @ high, idx @ total)
    else:
        delta = (mono-free).sum(axis=1)
        diff = (delta[:, 1]+fee*delta[:, 0])/(2*N)
        sampled = diff[idx].mean(axis=1)
        share = ratio(high[idx].sum(1), total[idx].sum(1))
    return dict(delta_mono=interval(diff.mean(), sampled),
                share_H=interval(ratio(high.sum(), total.sum()), share))


def summarize(rows, audit=False):
    check_counts(rows)
    info = rows[0]["development"]
    result = dict(experiment="R003-EXP2", dataset="BSDS300", n_images=len(rows),
                  n_joint_decisions=len(rows)*2*N, blocks_per_image=N, quota=240,
                  bootstrap=dict(seed=SEED, draws=10000, unit="image_id",
                                 lcb_quantile=.05, ci_quantiles=[.025, .975]),
                  splits={}, chow={}, review={}, digital={})
    for name, split in [("dev_train", info["dev_train"]), ("dev_cal", info["dev_cal"]),
                        ("dev_eval", rows)]:
        summary = dict(images=len(split), prior=sum(r["positives"] for r in split)/(N*len(split)),
                       four_humans=sum(r["humans"] == 4 for r in split),
                       max_abs_power_error=max(abs(r["power"]-1) for r in split))
        if name != "dev_eval":
            summary.update(T_A_disagreement=sum(r["disagreements"] for r in split)/(N*len(split)),
                           extra_variance=sum(r["extra_variance_sum"] for r in split)/(N*len(split)))
        result["splits"][name] = summary
    require(.06 <= result["splits"]["dev_train"]["prior"] <= .16, "preflight prior")
    for s in PAIR:
        sizes = [r["packet_bytes"][str(s)] for r in rows]
        result["digital"][str(s)] = dict(capacity_bits=math.floor(N*4*math.log2(1+10**(s/10))),
                                        mean_bytes=sum(sizes)/len(rows), max_bytes=max(sizes))
    for s in map(str, GRID):
        a, e, bayes = np.array([r["chow"][s] for r in rows]).sum(0)/(len(rows)*N)
        d = info["disagreement"][s]
        n, v = d["inside"], d["variance_inside"]
        outside = sum(r["extra_variance_sum"] for r in info["dev_cal"])-v
        require(0 < n < 50*N and 0 <= v <= n/4 and 0 <= outside <= (50*N-n)/4,
                "invalid variance strata")
        result["chow"][s] = dict(abstention_rate=a, realized_risk=e+.2*a, bayes_risk=bayes,
                                 cal_inside_blocks=n, cal_variance_inside=v/n,
                                 cal_variance_outside=outside/(50*N-n))

    rng = np.random.default_rng(SEED)
    if audit:
        idx = np.stack([np.bincount(rng.choice(100, 100), minlength=100) for _ in range(10000)])
    else:
        idx = rng.integers(0, 100, size=(10000, 100))
    for key, fee in FEES.items():
        values = {arm: np.array([r["review"][key][arm] for r in rows]) for arm in ARMS}
        report = paired(values[ARMS[0]], values[ARMS[1]], fee, idx, audit)
        report["arms"] = {}
        for arm, counts in values.items():
            if audit:
                ((l, el), (h, eh)) = counts.mean(0)/N
                risk = (el + eh + fee*(l+h))/2
            else:
                l, h = counts[:, :, 0].sum(0)/(len(rows)*N)
                risk = (counts[:, :, 1]+fee*counts[:, :, 0]).mean()/N
            report["arms"][arm] = dict(risk=risk, b_L=l, b_H=h, share_H=ratio(h, l+h),
                                       review_rate=(l+h)/2)
        result["review"][key] = report
    main = result["review"]["real_0.05"]
    result["mmi_passed"] = bool(main["delta_mono"]["lcb95"] > .002 and main["share_H"]["lcb95"] > .65)
    result["chow_high_exceeds_low"] = bool(result["chow"]["12"]["abstention_rate"] >
                                           result["chow"]["-12"]["abstention_rate"])
    return result


def compare(actual, expected, key="summary"):
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and actual.keys() == expected.keys(), key)
        return max(compare(actual[k], v, key+"."+k) for k, v in expected.items())
    if isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), key)
        return max(compare(x, y, key) for x, y in zip(actual, expected))
    if isinstance(expected, (float, np.floating)):
        require(type(actual) in (int, float) and abs(actual-expected) < 1e-12, key)
        return abs(actual-expected)
    require(type(actual) is type(expected) and actual == expected, key)
    return 0.


def verify(out_dir, summary_out):
    payload = (out_dir/"dev_per_image.jsonl").read_bytes()
    rows = [json.loads(line) for line in payload.splitlines()]
    expected = summarize(rows, audit=True)
    expected["ledger_sha256"] = hashlib.sha256(payload).hexdigest()
    return compare(json.loads(summary_out.read_bytes()), expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--summary_out", type=Path, required=True)
    args = parser.parse_args()
    print("PASS. Maximum absolute difference", verify(args.out_dir, args.summary_out))
