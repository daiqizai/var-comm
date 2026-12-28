"""Replay the numerical checks and independently rebuild DEV statistics and max-t bands."""
import guard
import csv
import hashlib
import json
import numpy as np
from scipy.special import expit
import flow

R = guard.ROOT / "results"


def read(name):
    def invalid(x):
        raise ValueError(x)
    return json.loads((R/name).read_text(), parse_constant=invalid)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def weights(x, y, s, c):
    # Direct squared distances to each of the four centroids.
    return np.stack([np.log(w) - ((x-f*(1+c*h))**2+(y-h)**2)/(2*s*s)
                     for f, w in [(-1, .45), (1, .05)] for h in [1, -1]])


def direct(x, y, s, c):
    a, b, u, v = weights(x, y, s, c)
    return np.logaddexp(u, v)-np.logaddexp(a, b)


def finite_difference(data):
    worst = 0.
    for c in (0., .6):
        for s in (1.5, 1., .4, .2):
            x, y = flow.initial(data, c)
            x, y = x.astype(np.longdouble), y.astype(np.longdouble)
            pts = np.array([x, y])
            def density(z):
                return np.logaddexp.reduce(weights(*z, np.longdouble(s), np.longdouble(c)))
            step = np.longdouble("0.000005")
            for j, exact in enumerate(flow.score(*pts.astype(float), s, c)):
                offset = np.zeros_like(pts)
                offset[j] = step
                numerical = (density(pts-2*offset)-8*density(pts-offset)
                             + 8*density(pts+offset)-density(pts+2*offset))/(12*step)
                worst = max(worst, float(np.max(abs(numerical-exact))))
    assert worst < 1e-9, worst
    return worst


def replay(summary):
    original = flow.pulse
    errors = []

    def audited(state, s, d, c, calibrated, checks):
        x, y = state
        new, other = original(state, s, d, c, calibrated, checks)
        assert np.array_equal(other, y)
        if calibrated and d:
            err = np.max(abs(direct(new, y, s, c)-direct(x, y, s, c)-d))
            assert err < 1e-11 and np.all((new-x)*d > 0)
            errors.append((err, x.size))
        else:
            assert np.array_equal(new, x+d)
        return new, other

    flow.pulse = audited
    try:
        for split in ["calibration", "dev"]:
            data = flow.sources(split)
            archive = np.load(".cache/"+split+".npz", allow_pickle=False)
            for key, arr in zip("fhz", data):
                np.testing.assert_array_equal(archive[key], arr)
            for cond in flow.P["conditions"]:
                for mult in (1, 2):
                    key = cond+str(mult*64)
                    print("Checking", split, key, flush=True)
                    saved = archive[key]
                    assert saved.shape == (7, 7, len(data[0])) and np.isfinite(saved).all()
                    result, check = flow.simulate(data, cond, mult)
                    np.testing.assert_array_equal(saved, result)
                    assert json.loads(json.dumps(check)) == summary[split][key]
                    assert check["bisections"] == (42*len(data[0]) if "cal" in cond else 0)
                    assert check["width"] < 1e-12 and check["residual"] < 1e-11
            archive.close()
    finally:
        flow.pulse = original
    return float(max(e for e, _ in errors)), sum(n for _, n in errors)


def rebuild(archive, frozen):
    rare = archive["f"] > 0
    n = len(rare)
    x, y = flow.initial(tuple(archive[k] for k in "fhz"), .6)
    initial = direct(x, y, 1.5, .6)
    table = np.genfromtxt(R/"stage_b_per_source_primary.csv", delimiter=",", names=True, dtype=int)
    assert np.array_equal(table["source"], np.arange(n))
    for col in ["F", "H"]:
        assert np.array_equal(table[col], archive[col.lower()])
    rows = {}
    for condition, model in frozen["models"].items():
        L, ref = (archive[condition+str(i)] for i in [64, 128])
        amplitudes = np.array(frozen["protocol"]["grid"])
        signs = np.concatenate((amplitudes, -amplitudes))
        def local(q):
            return np.array([signs @ (np.vstack((q[:, j], q[:, j+1]))-q[0, 6])/(signs@signs)
                             for j in (2, 4)])
        beta = local(L)
        with np.load(".cache/calibration.npz") as cal:
            np.testing.assert_allclose(local(cal[condition+"64"]).mean(1), model["slopes"])
        pair = {}
        for i, d in enumerate(amplitudes):
            assert np.array_equal(initial+d-d > 0, initial-d+d > 0)
            assert np.array_equal(initial+d-d > 0, initial > 0)
            a, b, e, f, g, h, z = L[i]
            values = {}
            for suffix, arr in [("", L[i]), ("128", ref[i])]:
                pm, mp = (arr[:2] > 0).astype(int)
                values["D"+suffix] = pm-mp
                for rate, first, second in [("FNR", 1-pm, 1-mp), ("FPR", pm, mp)]:
                    for arm, v in [("pm", first), ("mp", second), ("diff", first-second)]:
                        values[rate+suffix+"_"+arm] = v
            sep = (e+h-z > 0).astype(int)-(f+g-z > 0)
            delta = values["D"]
            values.update(D_sep=sep, J=delta-sep, plus=delta > 0, minus=delta < 0,
                          probability=expit(a)-expit(b), log_odds=a-b,
                          Brier=(expit(a)-expit(b))*(expit(a)+expit(b)-2*rare),
                          convergence=values["D128"]-delta)
            for key, coeff in [("global", model["slopes"]), ("local", beta)]:
                intercept, scale = model[key]
                assert scale > 0
                change = d*(coeff[0]-coeff[1])
                values["global_linear" if key == "global" else key] = (
                    (z+change > -intercept/scale).astype(int)-(z-change > -intercept/scale))
            rows.update({(condition, str(d), k): v for k, v in values.items()})
            if d in (.5, 3.):
                prefix = condition+("_L_" if d == .5 else "_H_")
                pair[d] = delta, values["J"]
                assert np.array_equal(table[prefix+"sep"], sep)
                for key, arr in [("mask", L), ("mask128", ref)]:
                    for j in range(7):
                        assert np.array_equal((table[prefix+key] >> j) & 1, arr[i, j] > 0)
        rows[condition, "pair", "W"] = (pair[.5][0] > 0) & (pair[3.][0] < 0)
        rows[condition, "pair", "J_gap"] = pair[.5][1]-pair[3.][1]
    return rows, rare


def bootstrap(rows, rare, summary):
    # Independent dense implementation with explicit separate class denominators.
    keys = sorted(rows)
    n = len(rare)
    X = np.asarray([rows[k] for k in keys], dtype=float).T.copy()
    pairs = []
    idx = {k: i for i, k in enumerate(keys)}
    for j, (c, d, k) in enumerate(keys):
        if k.startswith("FNR"):
            X[~rare, j] = 0
            pairs.append((j, idx[c, d, k.replace("FNR", "FPR")]))
        elif k.startswith("FPR"):
            X[rare, j] = 0
    r, f = np.asarray(pairs).T
    keys += [(keys[j][0], keys[j][1], keys[j][2].replace("FNR", "BE")) for j in r]
    assert len(keys) == summary["joint_columns"] == 848
    draws = 19999
    stats = np.empty((draws+1, len(keys)))
    rng = np.random.default_rng([902, 3001])
    for start in range(0, draws+1, 250):
        weights = np.ones((250, n))
        first = int(start == 0)
        samples = rng.integers(0, n, size=(250-first, n))
        for j, sample in enumerate(samples, first):
            weights[j] = np.bincount(sample, minlength=n)
        sizes = weights[:, rare].sum(1, keepdims=True)
        num = weights@X
        block = num/n
        block[:, r] = num[:, r]/sizes
        block[:, f] = num[:, f]/(n-sizes)
        stats[start:start+250] = np.hstack([block, (block[:, r]+block[:, f])/2])
    assert np.isfinite(stats).all()
    center = stats[0]
    diff = stats[1:]-center
    sd = diff.std(0, ddof=1)
    t = np.max(np.abs(diff[:, sd > 0])/sd[sd > 0], axis=1)
    crit = np.percentile(t, 95)
    assert abs(crit-summary["max_t_95"]) < 1e-10
    values = np.column_stack((center, sd, center-crit*sd, center+crit*sd))
    ci = dict(zip(keys, values))
    with (R/"stage_b_intervals.csv").open() as file:
        saved = {tuple(row[:3]): list(map(float, row[3:])) for row in list(csv.reader(file))[1:]}
    assert ci.keys() == saved.keys()
    np.testing.assert_allclose([saved[k] for k in keys], values, atol=1e-11, rtol=1e-12)
    expected = {k for k in keys if k[1] != "pair"}
    with (R/"stage_b_sweep.csv").open() as file:
        for row in csv.DictReader(file):
            c, d = row.pop("condition"), row.pop("d")
            for k, v in row.items():
                expected.remove((c, d, k))
                assert abs(float(v)-ci[c, d, k][0]) < 1e-11
    assert not expected
    for c, m in summary["pairs"].items():
        for k, v in m.items():
            np.testing.assert_allclose(ci[c, "pair", k], v, atol=1e-12)
    return ci


def main():
    frozen, summary = read("freeze.json"), read("stage_b_summary.json")
    assert summary["freeze_sha256"] == digest(R/"freeze.json")
    for path, sha in frozen["sha256"].items():
        assert digest(guard.ROOT/path) == sha
    assert all(p.stat().st_size <= 2_000_000 for p in R.glob("*.csv"))
    assert flow.P == frozen["protocol"]
    assert [flow.P[k] for k in ["calibration", "dev", "bootstrap"]] == [
        [2048, 1001], [16384, 2001], [19999, 3001]]
    score_error = finite_difference(flow.sources("calibration"))
    residual, count = replay(summary)
    with np.load(".cache/dev.npz", allow_pickle=False) as archive:
        rows, rare = rebuild(archive, frozen)
        gaps = archive["cal64"][:, 0]-archive["cal64"][:, 1]
    assert rare.sum() == summary["rare"] and (~rare).sum() == summary["common"]
    print("Recomputing all simultaneous intervals", flush=True)
    ci = bootstrap(rows, rare, summary)
    a = read("stage_a_summary.json")
    for unit, target in [("raw", [.0445, .0665, -.0252, -.5676, -.9509]),
                         ("calibrated", [.0293, .0590, .1213, .2654, .4367])]:
        np.testing.assert_allclose(a[unit]["exact"], target, atol=.00005, rtol=0)
        for s in (64, 128, 1024):
            assert np.all(np.sign(a[unit]["midpoint"+str(s)]) == np.sign(target))
    low, high = "0.5", "3.0"
    bounds = lambda d, k: ci["cal", d, k][2:]
    lo, hi = bounds(high, "FNR_diff")
    ok = [bounds(low, "D")[0] >= .03, bounds(high, "D")[1] <= -.03,
          bounds("pair", "W")[0] >= .02, bounds("pair", "J_gap")[0] >= .04,
          lo > .05 or hi < -.05, a["B4.6"], summary["bayesian_changes"] == 0,
          all(np.all(abs(bounds(d, "convergence")) <= .005) for d in [low, high])]
    assert read("gate_verdict.json") == dict(
        gates={f"B4.{j}": "PASS" if v else "FAIL" for j, v in enumerate(ok, 1)},
        overall="PASS" if all(ok) else "KILL")
    log = read("holdout_guard_log.json")
    assert log["violations"] == guard.violations == 0 and len(log["blocked"]) == 16
    assert all(r["violations"] == 0 for r in log["runs"])
    out = dict(verification="PASS", score_max_abs=score_error, independent_residual=residual,
               checked_bisections=count, joint_intervals=len(ci), bayesian_changes=0,
               calibrated_min_log_odds_gap=gaps.min(axis=1).tolist(), holdout_violations=0)
    (R/"verification.json").write_text(json.dumps(out, indent=2, allow_nan=False)+"\n")
    print(out)


if __name__ == "__main__":
    main()
