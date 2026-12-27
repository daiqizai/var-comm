"""Independent recomputation from raw mask tables. No experiment imports."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import json
from pathlib import Path
import sys
import numpy as np

ERRORS = []
ROOT = Path(__file__).parent
LABELS = ["Fixed_Repeat_ShortFacts", "Fixed_Split_JointTables",
          "Fixed_Complementary_Disjoint", "Fixed_Progressive_CorePlusBridge",
          "Fixed_DirectAnswerVector_Packed", "Fixed_Split_LinkedEvidence"]
SEM = "StateAware_SemanticExtraction"
TRAD = "StateAware_Traditional_2Desc_UEP"
SHUF = "StateAware_ShuffledZ_Control"


def compare(a, b):
    x, y = np.asarray(a, float), np.asarray(b, float)
    assert x.shape == y.shape
    err = float(np.max(np.abs(x-y)))
    ERRORS.append(err)
    assert err < 1e-12, (a, b, err)


def probs(t):
    return np.array([1+t, 1-t, 1-t, 1+t])/4


def resample(u, ids, selected, fixed, target):
    # Direct probability projection, independent grouped-sum and quantile code.
    states = np.stack([probs(.8), probs(-.8)])
    columns = [u[:, fixed] @ probs(0.)]
    for picks in selected:
        columns.append(((u[:, picks]*states).sum((1, 2))/2)[:, None])
    for picks in selected:
        columns.append(u[:, picks] @ ((probs(1)-probs(-1))/2))
    obs = np.concatenate(columns, axis=1)
    keys, groups = np.unique(ids, return_inverse=True)
    k = len(keys)
    assert k == target["n_clusters"]
    sizes = np.bincount(groups)
    totals = np.column_stack([np.bincount(groups, weights=v) for v in obs.T])
    rng = np.random.default_rng(500408)
    samples = [obs.mean(0, keepdims=True)]
    for _ in range(50):
        freq = rng.multinomial(k, np.ones(k)/k, size=200)
        samples.append(freq @ totals / (freq @ sizes)[:, None])
    table = np.vstack(samples)
    baseline = table[:, :len(fixed)].max(1)
    s, t, dp, dm, tp, tm = table[:, len(fixed):].T
    for label, v in dict(G4=s-baseline, traditional_minus_fixed=t-baseline,
                         semantic_minus_traditional=s-t, semantic_d_plus=dp,
                         semantic_d_minus=dm, traditional_d_plus=tp, traditional_d_minus=tm).items():
        record = target[label]
        compare(v[0], record["point"])
        ordered = np.sort(v[1:])
        quantiles = np.interp(np.array([.025, .975, .0125])*9999, np.arange(10000), ordered)
        compare(quantiles, [*record["ci95"], record["lcb9875"]])


def check(raw, report):
    with np.load(raw, allow_pickle=False) as f:
        u, by, modes, sizes = (f[k] for k in ("u", "by_rotation", "modes", "lengths"))
        months, tails, shuffled = f["cluster"], f["tail"], f["shuffled_z"]
        assert f["masks"].tolist() == ["00","10","01","11"]
        flight = f["rotation"].shape[1] > 0
        if flight:
            rotations = f["rotation"].ravel()
            assert len(np.unique(rotations)) == len(rotations)
    assert np.all((0 <= by) & (by <= 1))
    compare(by.mean(1), u)
    compare(np.ptp(u[:, :, 0], axis=1),
            np.zeros(len(u)))
    compare(shuffled, np.random.default_rng(500408).permutation([1,-1]*len(u)).reshape(-1,2))
    mean = u.mean(0)
    fixed = np.flatnonzero(modes[:, 0] == 0)
    c = mean @ probs(0)
    d = (mean @ probs(1)-mean @ probs(-1))/2
    top = c[fixed].max()
    ref = report["Best_Fixed_Envelope"]
    compare(top, ref["value"])
    compare(top, (3+mean[0,0])/4)
    compare(top, report["fixed_direct_ceiling"])
    uep = report["Fixed_Stratified_UEP_Envelope"]
    compare(c[fixed[6:]], uep["all_c"])
    compare(d[fixed[6:]], uep["all_d"])
    compare(c[fixed[6:]].max(), uep["value"])
    compare(c[fixed[6+uep["b1"]]], uep["value"])
    for h in (0, 2, 4):
        pool = np.flatnonzero(modes[:, 0] == h)
        assert modes[pool, 1].tolist() == list(range(6))+list(range(16,81-h))
        labels = LABELS + [f"UEP_b{b:02}" for b in range(65-h)]
        ix = dict(zip(labels, pool))
        l = sizes[:, pool]
        ledger = report["wire"][str(h)]
        for key, v in dict(n_pairs=l.size//2, n_actions=len(pool), max_bytes=l.max(),
                           min_bytes=l.min(), mean_bytes=l.mean(), max_payload=int(l.max())-h).items():
            compare(v, ledger[key])
        if h == 0:
            compare(top, c[ix[ref["action"]]])
            for label, j in ix.items():
                if label in report:
                    row = report[label]
                    compare(mean[j], row["u"])
                    compare([c[j], d[j]], [row["c"], row["d"]])
                    compare(row["curve"], [c[j]]*6)
            continue
        block = report[f"header_{h}B"]
        curves = block["curves"]
        for step, rho in enumerate([0., .2, .4, .6, .8, 1.]):
            selections = []
            p = np.stack([probs(rho), probs(-rho)])
            compare(p.mean(0), probs(0))
            for key, allowed in ((SEM, pool[[0,5]]), (TRAD, pool)):
                r = curves[key][step]
                js = [ix[r["plus"]], ix[r["minus"]]]
                assert all(j in allowed for j in js)
                selections.append(js)
                opt = (mean[allowed] @ p.T).max(0)
                compare((mean[js]*p).sum(1), opt)
                compare(r["d"], d[js])
                compare([r["value"], r["gain"]], [opt.mean(), opt.mean()-top])
            idx = np.array(selections[0])[(shuffled < 0).astype(int)]
            v = (u[np.arange(len(u))[:,None], idx]*p).sum(2).mean()
            r = curves[SHUF][step]
            compare([v, v-top], [r["value"], r["gain"]])
            if step == 4:
                boot = block["primary_rho08"]
                resample(u, months, selections, fixed, boot["month" if flight else "receipt"])
                if flight:
                    obs = by.reshape(-1, *u.shape[1:])
                    # A unique rotation per position, resampled in manifest order.
                    resample(obs, np.arange(len(rotations)), selections, fixed, boot["rotation"])
                    resample(obs, tails.ravel(), selections, fixed, boot["tailnum"])
        assert all(v[0]["gain"] <= 1e-12 for v in curves.values()) and boot["rho0_nonpositive"]
        assert not boot["passes_3pp"]


def main(raw):
    summary = json.loads((ROOT/"dev_summary.json").read_text())
    assert summary["rhos"] == [0, .2, .4, .6, .8, 1] and summary["bootstrap_reps"] == 10000
    assert summary["census"] == json.loads((raw/"census.json").read_text())
    for label, block in summary["results"].items():
        check(raw/(label+".npz"), block)
    result = dict(verified=True, E_max=max(ERRORS), comparisons=len(ERRORS),
                  cohorts=len(summary["results"]), bootstrap_reps=10000)
    print(json.dumps(result))
    (ROOT/"verification.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
