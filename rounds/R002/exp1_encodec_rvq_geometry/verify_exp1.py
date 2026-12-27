"""Standalone audit, requiring only NumPy and the standard library."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

NAMES = ["Zero-Fill-KeepAll", "Prefix-Truncate", "Interp-KeepAll", "Interp-DropFine",
         "Killer-Binned-Wiener", "Adaptive-Directional-Gate", "Shuffled-Direction-InBin",
         "Oracle-Waveform-Alpha", "Calibrated-Directional-Gate"]
SEED = 20260201


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def distance(a, b):
    if isinstance(a, dict):
        check(a.keys() == b.keys(), "different keys")
        return max((distance(v, b[k]) for k, v in a.items()), default=0.)
    if isinstance(a, list):
        check(len(a) == len(b), "different lengths")
        return max((distance(x, y) for x, y in zip(a, b)), default=0.)
    if a is None or isinstance(a, (str, bool)):
        check(a == b, "different labels or missing values")
        return 0.
    err = abs(a - b)
    check(err < 1e-12, f"replay discrepancy {err}")
    return float(err)


def replay(rows, ref, reps=2000):
    # Resample using speaker multiplicities. Sort each arm separately for its tail.
    speakers, inverse = np.unique([r["speaker_id"] for r in rows], return_inverse=True)
    count = len(speakers)
    rng = np.random.Generator(np.random.PCG64(SEED))
    draws = rng.choice(count, (reps, count), replace=True)
    metrics = np.array([[r[ref]["arms"][a] for r in rows] for a in NAMES])
    selected = np.array([r["alpha_dir"] < 0.5 for r in rows])
    samples = defaultdict(list)
    for draw in [np.arange(count), *draws]:
        multiplicities = np.bincount(draw, minlength=count)[inverse]
        idx = np.repeat(np.arange(len(rows)), multiplicities)
        d = metrics[:, :, 0][:, idx]
        s = metrics[:, :, 1][:, idx]
        top = int(np.ceil(len(idx) * .05))
        worst = np.sort(d, axis=1)[:, -top:].sum(axis=1, dtype=np.longdouble) / top
        means = d.sum(axis=1, dtype=np.longdouble) / len(idx)
        for i, name in enumerate(NAMES):
            samples[name, "D_main"].append(means[i])
            samples[name, "SI_SDR_dB"].append(s[i].mean())
            samples[name, "worst5"].append(worst[i])
        diff = d[3]-d[2]
        subset = diff[selected[idx]]
        diag = "diagnostics"
        samples[diag, "H_fraction"].append(len(subset)/len(idx))
        samples[diag, "delta_wave"].append(diff.mean())
        samples[diag, "delta_wave_H"].append(subset.mean() if len(subset) else np.nan)
        samples[diag, "harmful_fraction"].append(np.mean(diff < 0))
        samples[diag, "harmful_fraction_H"].append(np.mean(subset < 0) if len(subset) else np.nan)
        for i in (4, 6):
            for label, values in [("mean", means), ("tail", worst)]:
                samples["vs_"+NAMES[i], label+"_reduction_pct"].append(100*(1-values[5]/values[i]))
        gain = means[4]-means[5]
        samples[diag, "shuffle_gain_loss_pct"].append(
            100*(means[6]-means[5])/gain if gain > 0 else np.nan)
    out = {}
    for (group, key), seq in samples.items():
        value = float(seq[0]) if np.isfinite(seq[0]) else None
        bootstrap = np.array(seq[1:], dtype=float)
        ci = np.percentile(bootstrap, [2.5, 97.5]).tolist() if np.isfinite(bootstrap).all() else None
        out.setdefault(group, {})[key] = {"point": value, "ci95": ci}
    return out


def audit_rows(rows, cal, evaluation=True):
    ids, groups = defaultdict(list), defaultdict(list)
    err = 0.
    for r in rows:
        ids[r["utterance_id"]].append(r)
        t, length = r["t0"], r["L"]
        check(r["start"] == 320*t-120 and r["end"] == 320*(t+length)+120, "sample bounds")
        check(r["min_rms"] > r["median_rms"] and t > 0, "inactive event")
        score = max(0., min(1., r["uw"]/(r["u2"]+1e-8)))
        err = max(err, distance(score, r["alpha_dir"]),
                  distance(r["u2"]+2*r["eu"], r["T_lat"]))
        if evaluation:
            b = r["j"]
            for feature in ("u2", "jump"):
                b = 3*b + sum(r[feature] >= cut for cut in cal["edges"][feature])
            check(b == r["bin"] and cal["table"][b] == r["alpha_B"], "Wiener assignment")
            groups[b].append(r)
            err = max(err, distance(max(0., min(1., cal["c0"]+cal["c1"]*score)), r["alpha_cal"]))
        for ref in ("full", "raw"):
            report = r[ref]
            grid = report["grid"]
            check(np.shape(grid) == (5, 2) and np.isfinite(grid).all(), "invalid grid")
            i = int(np.argmin(np.array(grid)[:, 0]))
            check(i/4 == report["alpha_oracle"], "wrong oracle")
            err = max(err, distance(grid[0][0]-grid[4][0], report["delta_wave"]))
            if evaluation:
                arms = report["arms"]
                check(set(arms) == set(NAMES), "missing arm")
                check(all(np.isfinite(pair).all() and pair[0] >= 0 for pair in arms.values()), "bad score")
                for arm, index in ((2, 4), (3, 0), (4, int(4*r["alpha_B"])), (7, i)):
                    err = max(err, distance(grid[index], arms[NAMES[arm]]))
    for events in ids.values():
        check(sorted(r["j"] for r in events) == [0, 1, 2] and
              sorted(r["L"] for r in events) == [1, 2, 4], "incomplete trajectory")
        ordered = sorted(events, key=lambda r: r["t0"])
        check(all(a["end"] <= b["start"] for a, b in zip(ordered, ordered[1:])), "overlap")
    rng = np.random.default_rng(SEED)
    for b in sorted(groups):
        group = groups[b]
        expected = rng.permutation([r["alpha_dir"] for r in group])
        check(np.array_equal(expected, [r["alpha_shuffle"] for r in group]), "shuffle mismatch")
    return err


def verify_calibration(rows, cal):
    check({r["role"] for r in rows} == {"dev_cal"}, "non-calibration data")
    check(len({r["speaker_id"] for r in rows}) == cal["speakers"] and len(rows) == cal["events"],
          "calibration population")
    error = audit_rows(rows, cal, False)
    cuts = {k: np.quantile([r[k] for r in rows], [1/3, 2/3]).tolist() for k in ("u2", "jump")}
    error = max(error, distance(cuts, cal["edges"]))
    bins = defaultdict(list)
    layers = defaultdict(list)
    for r in rows:
        b = r["j"]*9 + 3*sum(r["u2"] >= x for x in cuts["u2"]) + sum(r["jump"] >= x for x in cuts["jump"])
        loss = [pair[0] for pair in r["full"]["grid"]]
        bins[b].append(loss)
        layers[r["j"]].append(loss)
    for b in range(27):
        check(cal["counts"][b] == len(bins[b]), "calibration counts")
        expected = np.argmin(np.sum(bins[b] or layers[b//9], axis=0))/4
        check(expected == cal["table"][b], "calibration optimum")
    x = np.array([r["alpha_dir"] for r in rows])
    y = np.array([r["full"]["alpha_oracle"] for r in rows])
    slope = max(0., float(np.polyfit(x, y, 1)[0])) if x.var() else 0.
    return max(error, distance(slope, cal["c1"]), distance(float(np.mean(y-slope*x)), cal["c0"]))


def verify_decision(summary, full):
    diag = full["diagnostics"]
    harm = diag["delta_wave_H"]
    gains = full["vs_Killer-Binned-Wiener"]
    loss = diag["shuffle_gain_loss_pct"]["point"]
    tests = {"harmful_H": harm["ci95"] is not None and max(harm["point"], *harm["ci95"]) < 0,
             "shuffle_loss_gt25pct": (loss or 0.) > 25}
    for metric, threshold in [("mean", 3), ("tail", 5)]:
        effect = gains[metric+"_reduction_pct"]
        tests[f"{metric}_{threshold}pct"] = effect["point"] >= threshold and min(effect["ci95"]) > 0
    check(summary["MMI"] == dict(reference="full", tests=tests,
                                 verdict="REJECT" if False in tests.values() else "PASS"), "MMI")


def read_checked(path, digest, lines=False):
    check("holdout_locked" not in path.parts and "holdout_locked" not in path.resolve().parts, "locked")
    content = path.read_bytes()
    check(hashlib.sha256(content).hexdigest() == digest, "file digest mismatch")
    return [json.loads(line) for line in content.splitlines()] if lines else json.loads(content)


def verify(out, summary, cal_path):
    check(summary["bootstrap_reps"] == 2000 and summary["seed"] == SEED and
          summary["cluster"] == "speaker_id", "resampling configuration")
    for name in ("run_exp1.py", "exp1_stats.py"):
        check(hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
              == summary["source_sha256"][name], "source changed")
    cal = read_checked(cal_path, summary["cal_file_sha256"])
    check(cal["model"] == summary["model"] and cal["runner_sha256"] == summary["source_sha256"]["run_exp1.py"],
          "model or calibration lineage")
    pre = summary["preflight"]
    check(pre == cal["preflight"] and pre["n"] == len(pre["decoder_max_abs"]) == 4
          and max(pre["decoder_max_abs"]) < 1e-5 and pre["replay_max_abs"] < 1e-12
          and pre["erased_slot_invariance"], "invalid precheck")
    err = distance(summary["calibration"], {k: cal[k] for k in summary["calibration"]})
    log = "eval_per_sample.jsonl" if summary["eval_only"] else "dev_per_sample.jsonl"
    check(summary["log"] == log, "unexpected log")
    rows = read_checked(out/log, summary["log_sha256"], True)
    check(len(rows) == summary["events"] == 3*summary["utterances"] and
          len(set(r["speaker_id"] for r in rows)) == summary["speakers"] and
          {r["role"] for r in rows} == {summary["role"]} and
          sum(r["alpha_dir"] < .5 for r in rows) == summary["H_count"], "population")
    check(dict(Counter(f'j{r["j"]}_L{r["L"]}' for r in rows)) == summary["cells"] and
          np.bincount([r["bin"] for r in rows], minlength=27).tolist() == summary["bin_counts"], "coverage")
    cert = json.loads((Path(__file__).resolve().parent.parent/"splits_exp1_cert.json").read_text())
    split = "dev" if summary["role"] == "dev_eval" else "holdout"
    check(summary["manifest_sha256"] == cert[split+"_manifest_sha256"] and
          cal["dev_manifest_sha256"] == cert["dev_manifest_sha256"], "split certificate")
    if not summary["eval_only"]:
        read_checked(out/"preflight.jsonl", pre["log_sha256"], True)
        train = read_checked(out/"dev_cal.jsonl", cal["log_sha256"], True)
        for key in ("speaker_id", "utterance_id", "audio_sha256"):
            check(set(r[key] for r in train).isdisjoint(r[key] for r in rows), "calibration overlap")
        err = max(err, verify_calibration(train, cal))
    err = max(err, audit_rows(rows, cal))
    expected = {ref: replay(rows, ref) for ref in ("full", "raw")}
    err = max(err, distance(expected, summary["stats"]))
    verify_decision(summary, expected["full"])
    return {"audit": "PASS", "max_abs": err, "events": len(rows), "MMI": summary["MMI"]["verdict"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", required=True, type=Path)
    parser.add_argument("--summary", default=Path("dev_summary.json"), type=Path)
    parser.add_argument("--cal_file", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.out_dir, json.loads(args.summary.read_text()),
                            args.cal_file or args.out_dir/"calibration.json")))
