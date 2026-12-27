"""Independent, CPU-only validation of R003 EXP1 trial logs and reports."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

DEPTHS = (2, 4, 8)
CELLS = (-6, -12, -18, -24)
COHORTS = {"Mini-LibriSpeech": 8, "AudioMNIST_48kHz": 20}
DEV_SHA = "ea784b7f0c1d34917daa7b122e8bb06661162fb8a1cecb23dda0481f3acff70b"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def equal(actual, expected, key="report"):
    if isinstance(expected, dict):
        check(actual.keys() == expected.keys(), f"fields differ at {key}")
        for name, value in expected.items():
            equal(actual[name], value, f"{key}.{name}")
    elif isinstance(expected, list):
        check(len(actual) == len(expected), key)
        for i, value in enumerate(expected):
            equal(actual[i], value, f"{key}[{i}]")
    elif isinstance(expected, (float, np.floating)):
        check(type(actual) in (float, int) and abs(actual-expected) < 1e-12,
              f"{key} {actual} vs {expected}")
    else:
        check(type(actual) is type(expected) and actual == expected, key)


def validate_trials(rows):
    expected = {f"{method}_{k}" for k in DEPTHS for method in ("neural", "prefix", "awgn")}
    sizes = {f"{mode}_{k}": size for mode in ("deadzone", "dither")
             for k, size in [(2, 375), (8, 1500)]}
    counts = dict.fromkeys(sizes, 0)
    common = {"G_strong", "G_weak", "D", "MSE_mix", "SNR_mix"}
    for row in rows:
        check(0 < row["g_pair"] <= 1 and 0 < row["peak"] <= .92 + 1e-12, "bad scale")
        trials = row["trials"]
        check(len(trials) == 8 and {(t["alpha_dB"], t["target"]) for t in trials}
              == {(db, s) for db in CELLS for s in "ab"}, "incomplete grid")
        for t in trials:
            metrics = t["metrics"]
            check(metrics.keys() == expected | sizes.keys(), "codec grid")
            for name, m in metrics.items():
                equal(m["D"], m["G_strong"] - m["G_weak"], name)
                check(m["MSE_mix"] > 0, name)
                if name in sizes:
                    equal(m["packet_bytes"], [sizes[name]]*4)
                    counts[name] += 4
                    extra = {"packet_bytes"}
                elif name.startswith("awgn"):
                    equal(m["sigma2"], metrics["neural_"+name[-1]]["MSE_mix"])
                    extra = {"predicted_D2", "sigma2"}
                else:
                    check(0 <= m["R_idx"] <= 1 and m["Acc"] in (0, 1)
                          and m["Acc_stft"] in (0, 1), "receiver or RVQ")
                    extra = {"R_idx", "Acc", "Acc_stft"}
                check(m.keys() == common | extra, name)
    return {name: dict(count=counts[name], min=size, max=size) for name, size in sizes.items()}


def recompute(rows):
    n = len(rows)
    grid = {}
    # Take direct averages over the balanced two-direction trial set.
    for db in CELLS:
        trials = [t["metrics"] for row in rows for t in row["trials"] if t["alpha_dB"] == db]
        grid[str(db)] = {}
        for codec, fields in trials[0].items():
            cell = {key: math.fsum(t[codec][key] for t in trials)/(2*n)
                    for key in fields if key != "packet_bytes"}
            if codec.startswith("awgn"):
                cell["observed_D2"] = math.fsum(t[codec]["D"]**2 for t in trials)/(2*n)
            grid[str(db)][codec] = cell

    def vector(codec, key="D"):
        return np.array([sum(t["metrics"][codec][key] for t in r["trials"]
                             if t["alpha_dB"] == -18)/2 for r in rows])

    samples = {f"D_{k}_neural": vector(f"neural_{k}") for k in DEPTHS}
    samples["G_strong_2_neural"] = vector("neural_2", "G_strong")
    samples["I_neural"] = vector("neural_2") - vector("neural_8")
    samples["I_classical_deadzone"] = vector("deadzone_2") - vector("deadzone_8")
    samples["I_classical_dither"] = vector("dither_2") - vector("dither_8")
    samples["I_7"] = samples["I_neural"] - samples["I_classical_deadzone"]
    samples["I_7_vs_dither"] = samples["I_neural"] - samples["I_classical_dither"]
    samples["Delta_Acc"] = vector("neural_8", "Acc") - vector("neural_2", "Acc")
    samples["Delta_Acc_stft"] = vector("neural_8", "Acc_stft") - vector("neural_2", "Acc_stft")
    # Rebuild the bootstrap with multiplicities instead of indexing value arrays.
    ids = np.random.default_rng(20261228).choice(n, size=(10000, n), replace=True)
    counts = np.stack([np.bincount(draw, minlength=n) for draw in ids])
    stats = {}
    for name, x in samples.items():
        ordered = np.sort(counts @ x / n)
        bounds = np.interp([.025*9999, .975*9999], np.arange(10000), ordered)
        stats[name] = dict(mean=math.fsum(x)/n, ci95=bounds.tolist())
    return dict(n_pairs=n, trials_per_cell=2*n, grid_means=grid, primary=stats)


def check_metadata(meta, preflight):
    check(meta["manifest_sha256"] == DEV_SHA and meta["normalize"] is False, "provenance")
    check(meta["preflight"] is preflight, "wrong stage")
    cal = meta["calibration"]
    check(len(cal["G_clean"]) == 8 and abs(cal["d_codec"]) <= 512, "calibration")
    equal(cal["peak_lags"], [cal["d_codec"]]*4)
    equal(cal["first_four_mean"], math.fsum(cal["G_clean"][:4])/4)
    equal(cal["four_pair_mean"], math.fsum(cal["G_clean"])/8)
    equal(cal["clean_gate_passed"],
          (math.fsum(cal["G_clean"][:4])/4 > .80 and min(cal["G_clean"]) > .70))


def verify_block(out, report_path, prefix):
    meta = json.loads((out/f"{prefix}_calibration.json").read_bytes())
    check_metadata(meta, prefix == "preflight")
    check(not meta["calibration"]["clean_gate_passed"], "unexpected gain pass")
    report = json.loads(report_path.read_bytes())
    audit = report["input_audit"]
    n = 4 if prefix == "preflight" else 28
    check(len(audit) == n and len({r["pair_id"] for r in audit}) == n, "pair count")
    check(len({r["speaker_"+s] for r in audit for s in "ab"}) == 2*n, "speaker overlap")
    for row in audit:
        check(0 < row["g_pair"] <= 1 and 0 < row["max_input_peak"] <= .92, "scale")
        check(len(row["rms"]) == 4 and
              all(abs(x - .08*row["g_pair"]) < 1e-6 for x in row["rms"]), "RMS")
    equal(report, dict(**meta, status="BLOCKED_CLEAN_GAIN", scoring="NOT_RUN",
                       mmi_passed=None, n_scored_pairs=0, input_audit=audit,
                       max_input_peak=max(r["max_input_peak"] for r in audit)))
    equal(report, json.loads((out/f"{prefix}_blocked.json").read_bytes()))
    print(f"Verified calibration failure record and {n} input audits. "
          "Scoring, bootstrap and MMI verification NOT_RUN.")


def verify(path, report_path, preflight=False):
    data = path.read_bytes()
    rows = [json.loads(line) for line in data.splitlines()]
    report = json.loads(report_path.read_bytes())
    meta = rows[0].pop("metadata")
    check_metadata(meta, preflight)
    cal = meta["calibration"]
    check(cal["clean_gate_passed"], "failed calibration")
    n = 4 if preflight else 28
    check(len(rows) == n and len({r["pair_id"] for r in rows}) == n, "pair count")
    check(len({r["speaker_"+s] for r in rows for s in "ab"}) == 2*n, "speaker overlap")
    packets = validate_trials(rows)
    checks = {}
    for k in map(str, DEPTHS):
        cells = [r["prefix_checks"][k] for r in rows]
        checks[k] = dict(index_mismatches=sum(c["index_mismatches"] for c in cells),
                         max_abs_decode_diff=max(c["max_abs_decode_diff"] for c in cells))
    overall = recompute(rows)
    cohorts = {}
    for name, count in COHORTS.items():
        group = [r for r in rows if r["corpus"] == name]
        if not preflight:
            check(len(group) == count, "cohort size")
        if group:
            cohorts[name] = recompute(group)
    expected = dict(**meta, per_sample_sha256=hashlib.sha256(data).hexdigest(),
                    primary_alpha_dB=-18, overall=overall, cohorts=cohorts,
                    pairs=[{k: r[k] for k in ("pair_id", "speaker_a", "speaker_b", "corpus")}
                           for r in rows],
                    max_input_peak=max(r["peak"] for r in rows), packet_bytes=packets,
                    prefix_checks=checks,
                    bootstrap=dict(draws=10000, seed=20261228, unit="pair_id", method="percentile"))
    if not preflight:
        s = overall["primary"]
        tests = dict(I_7=s["I_7"]["ci95"][0] > .1, D_2_neural=s["D_2_neural"]["ci95"][0] > .15,
                     G_strong_2_neural=.8 <= s["G_strong_2_neural"]["mean"] <= 1.2,
                     Delta_Acc=s["Delta_Acc"]["ci95"][0] > .05)
        expected.update(mmi_checks=tests, mmi_passed=all(tests.values()))
    equal(report, expected)
    print(f"Verified {n} pairs, all means and percentile endpoints within 1e-12, "
          "packet lengths, provenance and decision fields.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--summary_out", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--failure_record", action="store_true")
    args = parser.parse_args()
    prefix = "preflight" if args.preflight else "dev"
    if args.failure_record:
        verify_block(args.out_dir, args.summary_out, prefix)
    else:
        verify(args.out_dir/f"{prefix}_per_sample.jsonl", args.summary_out, args.preflight)
