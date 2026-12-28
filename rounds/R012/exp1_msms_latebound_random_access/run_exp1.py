"""Fit, lock, reload and enumerate the R012-EXP1 development experiment."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import numpy as np

import selftest
from evaluate import Experiment, calibrate, inference, bootstrap_indices, c, GRID, P, MES
from spectra import (DIGEST, SEED, SIZES, TRACKS, manifest, quantize, distribution,
                     synthetic, permute)

OUT = Path("results")
SYN = "Ctrl1_SyntheticUniform32Peak"
SMALL = "Ctrl2_RealSubset_K_le_13"
SHARED = "Ctrl3_SharedKnownJ"
PERM = "Ctrl4_PermutedBins_PreservingK"
ACK = "Ctrl5_FreeACK_Gap"
WRONG = "Ctrl6_MismatchedQuery_NegativeControl"


def dump(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def freeze(groups):
    packed = {}
    for label, (train, cal, public) in groups.items():
        a = c.fit(train, public)
        lock = calibrate(cal, a)
        a["calibration"] = np.frombuffer(json.dumps(lock, sort_keys=True).encode(), dtype="u1")
        packed.update({label + "__" + k: v for k, v in a.items()})
        print("Locked", label, lock["choice"][c.BESTOW], lock["choice"][c.BESTINT], flush=True)
    packed["protocol"] = np.array([SEED, P, MES, 999, .01, 1.5, .001, .05, *GRID])
    path = OUT / "frozen_params.npz"
    np.savez_compressed(path, **packed)
    record = dict(filename=path.name, sha256=sha(path.read_bytes()), dev_manifest_sha256=DIGEST,
                  arrays={k: dict(sha256=sha(v.tobytes()), shape=v.shape, dtype=v.dtype.str)
                          for k, v in packed.items()})
    dump("frozen_params_sha256.json", record)


def reload_models():
    record = json.loads((OUT / "frozen_params_sha256.json").read_text())
    path = OUT / "frozen_params.npz"
    assert sha(path.read_bytes()) == record["sha256"]
    loaded = {}
    with np.load(path, allow_pickle=False) as z:
        assert set(record["arrays"]) == set(z.files)
        for key in z.files:
            v = z[key]
            assert record["arrays"][key] == dict(sha256=sha(v.tobytes()), shape=list(v.shape), dtype=v.dtype.str)
            v.flags.writeable = False
            if key == "protocol":
                continue
            label, variable = key.split("__")
            loaded.setdefault(label, {})[variable] = v
    return {label: (a, json.loads(a.pop("calibration").tobytes())) for label, a in loaded.items()}


def comparison(exp, choice, grid):
    ow, inter = choice[c.BESTOW], choice[c.BESTINT]
    one = exp.oneway(ow, **choice[ow])[0].risk()
    two = exp.interactive(inter, grid, **choice[inter])
    return {str(q): dict(OW=one.mean(), INT=two[q].risk().mean(),
                         delta=(one - two[q].risk()).mean()) for q in grid}


def synthetic_control(data, model):
    a, lock = model
    exp = Experiment(data, a)
    curve = comparison(exp, lock["choice"], (.25, .80))
    # H(X|M) >= log2(binomial(512,32))-88 and H(X|M) <= 512*h2(D).
    rate = (math.log2(math.comb(512, 32)) - 88) / 512
    lo, hi = 0., .5
    for _ in range(64):
        d = (lo + hi) / 2
        if -d * math.log2(d) - (1 - d) * math.log2(1 - d) < rate:
            lo = d
        else:
            hi = d
    conditional = {m: exp.oneway(m, **lock["choice"][m])[1].risk().mean() for m in c.OW}
    return dict(train=500, cal=500, eval=500, curve=curve, D88_converse=lo,
                nonerased=conditional, selection=lock["choice"],
                passed=bool(lo >= .023 and curve["0.25"]["delta"] > MES and
                            curve["0.8"]["delta"] < -MES))


def sensitivity(exp, choice, alt):
    one = exp.oneway(c.COMB, **choice[c.COMB])[0]
    best = exp.oneway(choice[c.BESTOW], **choice[choice[c.BESTOW]])[0]
    m = choice[c.BESTINT]
    inter = exp.interactive(m, [0., .25, .8], **choice[m])
    # Select equally sized groups using train-only density in disjoint mass halves.
    density = np.average(exp.a["prior"], axis=0, weights=exp.a["counts"]).reshape(32, 16).mean(1)
    bands = {"dense_low": np.argsort(-density[:16], kind="stable")[:4],
             "sparse_high": 16 + np.argsort(density[16:], kind="stable")[:4]}
    concentration = {}
    for band, ids in bands.items():
        curve = []
        for alpha in (0., .25, .5, .75, 1.):
            p = np.full(32, (1 - alpha) / 32)
            p[ids] += alpha / len(ids)
            ow, it = (float((s.error @ p).mean() / 16) for s in (best, inter[.25]))
            curve.append(dict(alpha=alpha, entropy_bits=-sum(v * math.log2(v) for v in p if v),
                              OW=ow, INT=it, delta=ow-it))
        concentration[band] = dict(panels=ids.tolist(), mean_train_density=density[ids].mean(), curve=curve)

    def report(e, ow, it):
        return dict(peak_counts=distribution(e.data),
                    curve={str(q): dict(OW_Combinadic13=ow.risk().mean(), INT_BestCal=v.risk().mean(),
                                        delta=(ow.risk() - v.risk()).mean()) for q, v in it.items()})

    preprocessing = {"primary": report(exp, one, inter)}
    for name, data in alt.items():
        e = Experiment(data, exp.a)
        ow = e.oneway(c.COMB, **choice[c.COMB])[0]
        it = e.interactive(m, [0., .25, .8], **choice[m])
        preprocessing[name] = report(e, ow, it)
    return dict(query_concentration=concentration, preprocessing=preprocessing)


def evaluate_track(track, data, model, shuffled, other, positive, idx, entity, sweep):
    arrays, lock = model
    exp = Experiment(data, arrays)
    ch = lock["choice"]
    ow, it = ch[c.BESTOW], ch[c.BESTINT]
    scores = {}
    full = {}
    for m in c.OW:
        s, delivered = exp.oneway(m, **ch[m])
        scores[m] = dict.fromkeys(GRID, s)
        full[m] = delivered
    for m in (c.EXPLICIT, c.LATENT, c.DIAG):
        scores[m] = exp.interactive(m, GRID, **ch.get(m, {}))
    scores[c.BESTOW], scores[c.BESTINT] = scores[ow], scores[it]
    known = exp.known().risk()
    mismatched = exp.interactive(it, GRID, shift=16, **ch[it])
    one = scores[ow][0.].risk()
    mask = exp.k <= 13
    low = full[c.COMB].risk()[mask]
    low_advantage = (scores[c.COMB][0.].risk() - scores[it][0.].risk())[mask]
    alt_arrays, alt_lock = other
    perm_curve = comparison(Experiment(shuffled, alt_arrays), alt_lock["choice"], GRID)
    shared, gap, mismatch, curve, tests = {}, {}, {}, {}, {}
    for q in GRID:
        label = str(q)
        two = scores[it][q].risk()
        delta = one - two
        if q in (.25, .8):
            tests[label] = inference(delta, idx, q)
        shared[label] = (known - two).mean()
        gap[label] = (two - scores[c.DIAG][q].risk()).mean()
        mismatch[label] = dict(INT=mismatched[q].risk().mean(),
                               delta=(one - mismatched[q].risk()).mean(),
                               increase=(mismatched[q].risk() - two).mean())
        perm_curve[label]["OW_permuted_minus_real"] = perm_curve[label]["OW"] - one.mean()
        metrics = {m: states[q].metrics(exp.k) for m, states in scores.items()}
        envelope = min(c.OW, key=lambda m: metrics[m]["D"])
        curve[label] = dict(delta=delta.mean(), methods=metrics,
                            OW_envelope=dict(method=envelope, D=metrics[envelope]["D"]))
        for m, values in metrics.items():
            sweep.writerow([track, q, m, values["D"], values["panel_recovery"],
                            values["active_FNR"], values["FP_per_panel"], values["truncation_fraction"],
                            *(row["D"] for row in values["by_K"].values()), delta.mean()])
        vectors = [scores[m][q].risk() for m in (*c.OW, c.EXPLICIT, c.LATENT, c.DIAG)]
        for i, s in enumerate(data):
            entity.writerow([track, s.name, exp.ctx[i], s.k, q, one[i], two[i], delta[i],
                             *(vec[i] for vec in vectors)])
    controls = {
        SYN: positive,
        SMALL: dict(G=len(low), nonerased_max=low.max(), nonerased_mean=low.mean(),
                    delta_q0=low_advantage.mean(), passed=bool(low.max() == 0 and low_advantage.max() <= 0)),
        SHARED: dict(OW_KnownJ=known.mean(), delta=shared, passed=bool(max(shared.values()) <= 0)),
        PERM: dict(selection=alt_lock["choice"], curve=perm_curve,
                   K_preserved=all(s.k == t.k for s, t in zip(data, shuffled))),
        ACK: dict(INT_minus_FreeACK=gap),
        WRONG: dict(curve=mismatch, collapse_at_025=bool(mismatch["0.25"]["delta"] <= 0
                                                       and mismatch["0.25"]["increase"] > 0))}
    kills = dict(failed_low_MES=bool(tests["0.25"]["delta"] <= MES),
                 failed_high_MES=bool(tests["0.8"]["delta"] >= -MES),
                 failed_corrected_bounds=not all(t["MES_CI_pass"] for t in tests.values()),
                 insufficient_power=not all(t["power_pass"] for t in tests.values()),
                 failed_positive_control=not positive["passed"],
                 failed_exact_subset=not controls[SMALL]["passed"],
                 failed_known_query=not controls[SHARED]["passed"],
                 failed_permutation=not controls[PERM]["K_preserved"],
                 failed_query_mismatch=not controls[WRONG]["collapse_at_025"],
                 illegal_selection=ow not in c.OW or it not in (c.EXPLICIT, c.LATENT))
    result = dict(calibration=lock, D0=exp.zero.risk().mean(), q1_curve=curve,
                  delivered_D={m: s.risk().mean() for m, s in full.items()},
                  controls=controls, bootstrap=tests, kill_criteria=kills, unlock_holdout=not any(kills.values()))
    if track == TRACKS[1]:
        result["support_check"] = {d: dict(N=arrays[d].tolist(),
            K_max=[c.capacity(int(n), 88) for n in arrays[d]],
            eval_D=exp.oneway(c.SUPPORT, domain=d)[0].risk().mean()) for d in ("domain", "nominal")}
        result["max_train_offset_from_panel_end"] = arrays["max_offset"].tolist()
    return result, exp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev-splits", required=True, type=Path)
    args = parser.parse_args()
    checks = selftest.run()
    doc = manifest(args.dev_splits)
    OUT.mkdir(exist_ok=True)
    rows = doc["splits"]
    train, cal = (quantize(rows[s]) for s in ("dev_train", "dev_cal"))
    rng, uniform = np.random.default_rng(SEED), np.random.default_rng(SEED)
    shuffled_train, shuffled_cal = permute(train, rng), permute(cal, rng)
    groups = {SYN: (synthetic(uniform), synthetic(uniform), False)}
    for track in TRACKS:
        groups[track] = train, cal, track == TRACKS[1]
        groups["permuted_" + track] = shuffled_train, shuffled_cal, track == TRACKS[1]
    freeze(groups)
    models = reload_models()
    data = quantize(rows["dev_eval"])
    shuffled = permute(data, rng)
    alt = {name: quantize(rows["dev_eval"], **settings) for name, settings in (
        ("fragment_only", dict(exclude=True)), ("floor_0.1pct", dict(floor=.001)),
        ("floor_5pct", dict(floor=.05)), ("retained_max_1pct", dict(retained_max=True)))}
    positive = synthetic_control(synthetic(uniform), models[SYN])
    idx = bootstrap_indices(len(data))
    summary = dict(experiment="R012-EXP1", dataset=doc["dataset_id"], source_sha256=doc["source_sha256"],
                   manifest_sha256=DIGEST, split_sizes=SIZES, selftest=checks,
                   seed=SEED, q1=list(GRID), p=P, q2=P, MES=MES, B=len(idx),
                   peak_counts={s: distribution(group) for s, group in zip(SIZES, (train, cal, data))},
                   registered_K_mismatches=0,
                   eval_retained_max_K_changes=sum(s.k != t.k for s, t in zip(data, alt["retained_max_1pct"])),
                   primary=TRACKS[0], tracks={})
    sens = {}
    with gzip.open(OUT / "per_entity_dev_eval.csv.gz", "wt", newline="", compresslevel=9) as ef, (
            OUT / "q1_erasure_sweep.csv").open("w", newline="") as sf:
        entity, sweep = csv.writer(ef), csv.writer(sf)
        entity.writerow(["track", "chem_cluster_id", "public_ctx", "K", "q1", c.BESTOW, c.BESTINT,
                         "delta", *c.OW, c.EXPLICIT, c.LATENT, c.DIAG])
        sweep.writerow(["track", "q1", "method", "D", "panel_recovery", "active_FNR", "FP_per_panel",
                        "truncation_fraction", "D_K_le_13", "D_K_14_20", "D_K_21_32", "D_K_gt_32",
                        "delta_BestCal"])
        for track in TRACKS:
            print("Evaluating", track, flush=True)
            result, exp = evaluate_track(track, data, models[track], shuffled, models["permuted_" + track],
                                         positive, idx, entity, sweep)
            summary["tracks"][track] = result
            sens[track] = sensitivity(exp, result["calibration"]["choice"], alt)
            print(track, [(q, t["delta"], t["G_req"]) for q, t in result["bootstrap"].items()], flush=True)
    summary["unlock_holdout"] = summary["tracks"][TRACKS[0]]["unlock_holdout"]
    dump("sensitivity_summary.json", sens)
    dump("dev_summary.json", summary)
    print("unlock_holdout", summary["unlock_holdout"])


if __name__ == "__main__":
    main()
