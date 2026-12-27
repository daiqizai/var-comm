"""Independent CPU reconstruction of the report from the pair log."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

SEED = 20261228
DIGEST = "c302b4af921fbbe924c27c1fc31c95d74876df4da63d8c591f935d9271881e9d"
MODES = ["T_Energy", "T_Mask"]
DB = [-6, -12, -18, -21, -24, -27, -30]
max_diff = 0.0


def check(ok, key):
    if not ok:
        raise ValueError(key)


def path(name):
    p = Path(name).absolute()
    check("holdout_locked" not in p.parts, "sealed path")
    for item in reversed([p, *p.parents]):
        check(not item.is_symlink(), "symlink")
    return p


def equal(actual, want, key="summary"):
    global max_diff
    if isinstance(want, dict):
        check(actual.keys() == want.keys(), (key, actual.keys() ^ want.keys()))
        for k, v in want.items():
            equal(actual[k], v, key + "." + k)
    elif isinstance(want, (list, tuple, np.ndarray)):
        check(len(actual) == len(want), key)
        for i, x in enumerate(want):
            equal(actual[i], x, f"{key}[{i}]")
    elif isinstance(want, (float, np.floating)):
        d = abs(actual - want)
        check(d < 1e-12, (key, actual, want))
        max_diff = max(max_diff, float(d))
    elif isinstance(want, (bool, np.bool_)):
        check(actual is bool(want), key)
    else:
        check(actual == want, key)


def validate(rows):
    n = len(rows)
    check(len({r["pair_id"] for r in rows}) == n, "pairs")
    check(len({r["speaker_" + s] for r in rows for s in "ab"}) == 2 * n, "speakers")
    check(sum(r["corpus"] == "Mini-LibriSpeech" for r in rows) == min(n, 8), "cohorts")
    check([r["cv_fold"] for r in rows] == list(range(4)) * (n // 4), "folds")
    sizes = {
        c + "_" + str(k): b
        for c in MODES + ["R003_NarrowDCT"]
        for k, b in [(2, 375), (4, 750), (8, 1500)]
        if k != 4 or c in MODES
    }
    b1 = set(sizes) | {"EnCodec_Bypass_DE", "EnCodec_2", "EnCodec_4", "EnCodec_8"}
    b2 = b1 | {"raw", "strong", "silence", "mismatch", "AWGN_2", "AWGN_4", "AWGN_8"}
    for r in rows:
        check(0 < r["g_pair"] <= 1 and r["peak"] <= 0.92 + 1e-12, "scale")
        check(r["pr_error"] < 1e-11 and r["scramble_error"] < 1e-10, "transforms")
        equal(r["packets"], {k: [b] * 104 for k, b in sizes.items()})
        a = {(t["condition"], t["db"], t["side"]): t["metrics"] for t in r["b1"]}
        b = {(t["db"], t["side"]): t["metrics"] for t in r["b2"]}
        check(
            len(r["b1"]) == 18
            and a.keys()
            == set(itertools.product(["natural", "171", "318"], [-12, -18, -24], [0, 1])),
            "interventions",
        )
        check(len(r["b2"]) == 14 and b.keys() == set(itertools.product(DB, [0, 1])), "mixtures")
        for (condition, db, i), grid in a.items():
            check(grid.keys() == b1, "B1 codecs")
            for name, m in grid.items():
                equal(m["D"], m["G_strong"] - m["G_weak"])
                equal(m["S"], 1 - m["G_weak"] / max(1e-6, m["G_strong"]))
                equal(m["D_env"], m["G_env_strong"] - m["G_env_weak"])
                equal(m["q_over_isolated"], m["G_weak"] / max(m["G_isolated"], 1e-6))
                if condition == "natural":
                    equal(m["MSE_mix"], b[db, i][name]["MSE"])
        for grid in b.values():
            check(grid.keys() == b2, "B2 codecs")
            equal(grid["raw"]["R_w"], 1.0)
            equal(grid["silence"]["R_w"], 0.0)
            check(abs(grid["strong"]["R_w"]) < 0.02, "residual leakage")
            for k in ("2", "4", "8"):
                equal(grid["AWGN_" + k]["MSE"], grid["EnCodec_" + k]["MSE"])
            for m in grid.values():
                s = m["scores"]
                check(len(s) == 8 and abs(m["R_w"]) <= 1 + 1e-12, "8AFC or R_w")
                equal(m["M"], s[0] - max(s[1:]))
                equal(m["Acc8"], int(s[0] > max(s[1:])))
                equal(m["MRR"], 1 / (1 + sum(score >= s[0] for score in s[1:])))
        check(len(r["stream"]) == 2, "stream")
        for i, s in enumerate(r["stream"]):
            check(i == s["side"] and np.shape(s["features"]) == (2, 17), "features")
            check(set(s["utility"]) == set(map(str, range(2, 9))), "prefixes")
            for k in ("2", "4", "8"):
                key = "EnCodec_" + k
                equal(s["utility"][k][1], a["natural", -18, 1 - i][key]["G_strong"])
                equal(s["utility"][k][2], b[-18, i][key]["R_w"])
    return {k: dict(count=n * 104, min=b, max=b) for k, b in sizes.items()}


def ledger(header):
    options = {}
    for layers in [[d] for d in range(2, 9)] + [[2, 4], [2, 4, 8]]:
        for k in itertools.product(range(1, 13), repeat=len(layers)):
            if k != tuple(sorted(k)):
                continue
            bits = np.diff([0] + layers) * 1500
            cost = sum((int(x) + 8 * y - 1) // (8 * y) for x, y in zip(bits, k))
            if cost + header > 125:
                continue
            levels = np.zeros(13, dtype=int)
            for pos, depth in zip(k, layers):
                levels[pos:] = depth
            options["+".join("%d@%d" % pair for pair in zip(layers, k))] = dict(
                payload=cost, padding=125 - header - cost, recv=levels.tolist()
            )
    return options


HISTORIES = np.array(list(itertools.product([0, 1], repeat=12)))


def probabilities(p, burst):
    # Enumerate all 4096 packet histories, using 1 for a delivered packet.
    recover = 1 / burst if burst else 1 - p
    failure = recover * p / (1 - p)
    trans = np.array([[1 - recover, recover], [failure, 1 - failure]])
    likelihood = np.array([p, 1 - p])[HISTORIES[:, 0]] * np.prod(
        trans[HISTORIES[:, :-1], HISTORIES[:, 1:]], axis=1
    )
    counts = HISTORIES.sum(axis=1)
    return np.array([math.fsum(likelihood[counts == j]) for j in range(13)])


def channel(rows, ci):
    f, a = ledger(0), ledger(1)
    n = len(rows)
    folds = np.array([row["cv_fold"] for row in rows])
    X = np.vstack([s["features"] for row in rows for s in row["stream"]])
    labels = np.arange(4 * n) % 2
    pred = np.zeros(len(labels))
    for fold in range(4):
        test = folds.repeat(4) == fold
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, tol=1e-10))
        clf.fit(X[~test], labels[~test])
        pred[test] = clf.predict_proba(X[test])[:, 1]
    gap = pred[1::2, None] - pred[None, ::2]
    auc = ((gap > 0) + 0.5 * (gap == 0)).mean()
    guess = (pred >= 0.5).astype(int)
    det = dict(auc=auc, oof=pred, accuracy=np.mean(guess == labels), folds=folds)
    shuffled = guess.copy()
    np.random.default_rng(SEED).shuffle(shuffled)

    def expectation(utility, book, p):
        levels = np.array([d["recv"] for d in book.values()])
        return (utility[..., levels] * p).sum(axis=-1)

    raw = np.array(
        [[[s["utility"][str(k)] for k in range(2, 9)] for s in row["stream"]] for row in rows]
    )
    clean, strong, weak = np.moveaxis(np.clip(raw, 0, 1), -1, 0)
    results, summaries = {}, {}
    for w in (0.5, 0.7, 0.3):
        util = np.stack((clean, w * strong + (1 - w) * weak), axis=2)
        util = np.pad(util, ((0, 0), (0, 0), (0, 0), (2, 0)))
        differences = []
        for burst, pc in itertools.product([0, 2, 4], range(5, 41, 5)):
            probs = probabilities(pc * 0.01, burst)
            fixed, paid = expectation(util, f, probs), expectation(util, a, probs)

            def average(z):
                return (0.7 * z[:, :, 0] + 0.3 * z[:, :, 1]).mean(axis=1)

            full = average(fixed)
            means = full.mean(axis=0)
            best = int(np.argmax(means))
            baseline = full[:, best]
            optimal = paid.mean(axis=(0, 1)).argmax(axis=1)
            oracle = average(paid[:, :, np.arange(2), optimal])
            choice = np.array([paid[folds != j].mean(axis=(0, 1)).argmax(axis=1) for j in range(4)])

            def apply(g):
                decisions = choice[folds.repeat(4), g]
                u = paid.reshape(4 * n, -1)[np.arange(4 * n), decisions]
                return average(u.reshape(n, 2, 2))

            blind, control = apply(guess), apply(shuffled)
            differences.append([blind - baseline, oracle - baseline, blind - control])
            grid = results.setdefault(f"{burst}_{pc}", dict(survival=probs, weights={}))
            grid["weights"][str(w)] = dict(
                Best_Fixed_Given_p_hat=baseline.mean(),
                Oracle_Overlap_Label=oracle.mean(),
                Blind_Detector_Adaptive=blind.mean(),
                Shuffled_Detector=control.mean(),
                best_action=list(f)[best],
                oracle_actions=[list(a)[i] for i in optimal],
                cv_actions=[[list(a)[i] for i in pair] for pair in choice],
                fixed_utilities=means,
                blind_minus_fixed=ci(blind - baseline),
            )
        summaries[str(w)] = dict(
            zip(
                ("blind_fixed", "oracle_fixed", "blind_shuffle"),
                map(ci, np.mean(differences, axis=0)),
            )
        )
    return dict(header_bytes=1, fixed=f, adaptive=a, grid=results, detector=det, averages=summaries)


def verify(raw, report, preflight):
    data = raw.read_bytes()
    rows = [json.loads(line) for line in data.splitlines()]
    n = len(rows)
    check(n == (4 if preflight else 28), "row count")
    meta = rows[0]["metadata"]
    check(
        meta["manifest_sha256"] == DIGEST and meta["prefix_match"] and meta["gpu"] == 3,
        "provenance",
    )
    check(
        meta["stage"] == ("preflight" if preflight else "dev") and meta["peak_lags"] == [0] * 8,
        "calibration",
    )
    check(meta["scramble_seeds"] == [171, 318] and meta["pr_random"] < 1e-11, "transform metadata")
    check(
        meta["model_sha256"]
        == dict(
            zip(
                ["config.json", "pytorch_model.bin"],
                [
                    "cd7da7da3b3b34daee262e213e3daa24dc01b4fdc3aadd38ed760f0d6f955871",
                    "723be8b6cb82e6c4ca60e315e71d1be1c1355fc027dadae352628341d5f0e1f1",
                ],
            )
        ),
        "model",
    )
    packets = validate(rows)
    counts = np.zeros((10000, n), dtype=int)
    ids = np.random.default_rng(SEED).choice(n, size=counts.shape)
    np.add.at(counts, (np.arange(10000)[:, None], ids), 1)

    def ci(x):
        ordered = np.sort(counts @ x / n)
        return dict(
            mean=math.fsum(x) / n, ci95=np.interp([249.975, 9749.025], np.arange(10000), ordered)
        )

    def select(section, condition, db):
        return [
            t["metrics"]
            for r in rows
            for t in r[section]
            if t["db"] == db and t.get("condition", "natural") == condition
        ]

    def means(section, condition, db):
        cells = select(section, condition, db)
        return {
            name: {k: math.fsum(m[name][k] for m in cells) / (2 * n) for k in vals if k != "scores"}
            for name, vals in cells[0].items()
        }

    b1 = {
        s: {str(db): means("b1", s, db) for db in (-12, -18, -24)}
        for s in ("natural", "171", "318")
    }
    b2 = {str(db): means("b2", "natural", db) for db in DB}

    def x(name, field, cond="natural", db=-18):
        cells = select("b2" if field in ("R_w", "Acc8") else "b1", cond, db)
        return np.asarray([m[name][field] for m in cells]).reshape(n, 2).mean(axis=1)

    admit = {
        c: bool(
            m["G_strong"] >= 0.7
            and m["corr_strong"] >= 0.7
            and -1 <= m["rms_bias_db"] <= 1
            and m["corr_4_8kHz"] > 0.3
        )
        for c, m in b1["natural"]["-18"].items()
    }
    eligible = [c for c in MODES if all(admit[c + "_" + k] for k in "248")]
    stats = {}

    def contrast(c, field, cond="natural"):
        return x(c + "_2", field, cond) - x(c + "_8", field, cond)

    losses = {}
    for c in ["EnCodec", "R003_NarrowDCT"] + MODES:
        for field in ("S", "D_env", "D"):
            stats["I_" + field + "_" + c] = ci(contrast(c, field))
        losses[c] = contrast(c, "D") - np.mean(
            [contrast(c, "D", s) for s in ("171", "318")], axis=0
        )
        stats["L_" + c] = ci(losses[c])
    comparator = max(eligible or MODES, key=lambda c: stats["I_D_" + c]["mean"])
    for c in MODES:
        for name, field in [("J", "D"), ("J_S", "S"), ("J_env", "D_env")]:
            stats[name + "_" + c] = ci(contrast("EnCodec", field) - contrast(c, field))
        stats["Q_" + c] = ci(losses["EnCodec"] - losses[c])
        for field in ("R_w", "Acc8"):
            stats[field + "_interaction_" + c] = ci(
                x("EnCodec_8", field)
                - x("EnCodec_2", field)
                - x(c + "_8", field)
                + x(c + "_2", field)
            )
        stats["Acc8_K2_" + c] = ci(x(c + "_2", "Acc8") - x("EnCodec_2", "Acc8"))
    for name in ("J", "J_S", "J_env", "Q", "R_w_interaction", "Acc8_interaction", "Acc8_K2"):
        stats[name] = stats[name + "_" + comparator]
    auc = {c: ci(sum(x(c, "R_w", db=db) for db in DB) / 7) for c in b2["-18"]}
    controls = {c: ci(x(c, "R_w")) for c in ("raw", "mismatch", "silence", "strong")}
    controls["strong_Acc8"] = ci(x("strong", "Acc8"))
    lo, hi = controls["strong_Acc8"]["ci95"]
    stratified = {}
    for group in {r["corpus"] for r in rows}:
        hits = [
            t["metrics"]["strong"]["Acc8"]
            for r in rows
            if r["corpus"] == group
            for t in r["b2"]
            if t["db"] == -18
        ]
        stratified[group] = dict(hits=sum(hits), trials=len(hits), accuracy=sum(hits) / len(hits))
    controls_ok = abs(controls["mismatch"]["mean"]) < 0.02 and lo <= 0.125 <= hi
    b3 = channel(rows, ci)
    gains = b3["averages"]["0.5"]
    gates = dict(
        B1_admission=len(eligible) > 0,
        B1_J=stats["J"]["ci95"][0] >= 0.05,
        B1_phase=stats["J_env"]["mean"] > 0,
        B2_recovery=stats["R_w_interaction"]["ci95"][0] >= 0.05,
        B2_retrieval=max(stats[k]["ci95"][0] for k in ("Acc8_K2", "Acc8_interaction")) >= 0.05,
        B3_vs_fixed=gains["blind_fixed"]["ci95"][0] > 0,
        B3_vs_shuffle=gains["blind_shuffle"]["ci95"][0] > 0,
    )
    passed = list(gates.values())
    cascade = dict(
        B1=all(passed[:3]), B2=all(passed[:5]) and controls_ok, B3=all(passed) and controls_ok
    )
    jlo, jhi = stats["J"]["ci95"]
    want = dict(
        metadata=meta,
        per_pair_sha256=hashlib.sha256(data).hexdigest(),
        n_pairs=n,
        n_speakers=2 * n,
        n_recordings=64 if preflight else 1568,
        primary_db=-18,
        bootstrap=dict(seed=SEED, draws=10000, unit="pair", percentiles=[2.5, 97.5]),
        max_abs_pr_error=max(meta["pr_random"], max(r["pr_error"] for r in rows)),
        max_scramble_error=max(r["scramble_error"] for r in rows),
        packets=packets,
        B1=b1,
        admission=admit,
        eligible=eligible,
        TradBest=comparator if eligible else None,
        diagnostic_comparator=comparator,
        primary=stats,
        J_equivalent=jlo >= -0.03 and jhi <= 0.03,
        B2=b2,
        AUC_R=auc,
        controls=controls,
        strong_only_8afc_by_corpus=stratified,
        controls_pass=controls_ok,
        B3=b3,
        gates=gates,
        cascade=cascade,
        gate_spec="Provisional grouping. Section 3.5 thresholds unavailable.",
        section_3_5_verified=False,
        all_7_holdout_unlock_gates_passed=False,
    )
    equal(json.loads(report.read_text()), want)
    print(f"PASS {n} pairs, 24 channels, all report fields, max_abs_diff={max_diff:.16g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=path, required=True)
    parser.add_argument("--summary_out", type=path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    stage = "preflight" if args.preflight else "dev"
    default = args.out_dir if args.preflight else Path(__file__).parent
    verify(
        path(args.out_dir / (stage + "_per_pair.jsonl")),
        args.summary_out or path(default / (stage + "_summary.json")),
        args.preflight,
    )
