"""Exhaustive threshold ledgers and exact survival expectations."""

from itertools import combinations_with_replacement
from math import ceil, comb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from metrics import SEED
from inputs import require


def actions(limit):
    result = {}
    for layers in [(k,) for k in range(2, 9)] + [(2, 4), (2, 4, 8)]:
        sizes = [ceil(187.5 * (end - start)) for start, end in zip((0,) + layers, layers)]
        for ks in combinations_with_replacement(range(1, 13), len(layers)):
            used = sum(ceil(b / k) for b, k in zip(sizes, ks))
            if used <= limit:
                key = "+".join(f"{d}@{k}" for d, k in zip(layers, ks))
                result[key] = dict(
                    payload=used,
                    padding=limit - used,
                    recv=[max([0] + [d for d, k in zip(layers, ks) if k <= n]) for n in range(13)],
                )
    return result


def survival(p, burst):
    if not burst:
        return np.array([comb(12, n) * (1 - p) ** n * p ** (12 - n) for n in range(13)])
    recover = 1 / burst
    fail = p * recover / (1 - p)
    # The initial state is stationary. Good and bad emit success and loss.
    good, bad = np.zeros((2, 13))
    good[1], bad[0] = 1 - p, p
    for _ in range(11):
        good, bad = (
            np.roll((1 - fail) * good + recover * bad, 1),
            fail * good + (1 - recover) * bad,
        )
    return good + bad


def detect(rows):
    x = np.array([s["features"] for r in rows for s in r["stream"]]).reshape(len(rows) * 4, -1)
    folds = np.repeat([r["cv_fold"] for r in rows], 4)
    labels = np.tile([0, 1], len(rows) * 2)
    scores = np.zeros(len(x))
    for f in range(4):
        test = folds == f
        require(test.sum() == len(rows), "unbalanced folds")
        scaler = StandardScaler().fit(x[~test])
        fit = LogisticRegression(C=1, max_iter=2000, tol=1e-10).fit(
            scaler.transform(x[~test]), labels[~test]
        )
        scores[test] = fit.predict_proba(scaler.transform(x[test]))[:, 1]
    return dict(
        auc=float(roc_auc_score(labels, scores)),
        oof=scores.tolist(),
        accuracy=float(np.mean((scores >= 0.5) == labels)),
        folds=folds[::4].tolist(),
    )


def evaluate(rows, ci):
    fixed, paid = actions(125), actions(124)
    require(
        "2@3" in fixed
        and "4@6" in fixed
        and "8@12" in fixed
        and not {"2@3", "4@6", "8@12"} & paid.keys()
        and "2@5+4@8" in paid
        and "2@4+4@12" not in fixed,
        "ledger",
    )
    det = detect(rows)
    n = len(rows)
    pred = np.array(det["oof"]).reshape(n, 2, 2) >= 0.5
    shuffled = np.random.default_rng(SEED).permutation(pred.ravel()).reshape(pred.shape)
    u = np.zeros((n, 2, 9, 3))
    u[:, :, 2:] = [[list(s["utility"].values()) for s in r["stream"]] for r in rows]
    u = np.clip(u, 0, 1)
    grid = {}
    prior = np.array([0.7, 0.3])
    delta = {str(w): [] for w in (0.5, 0.7, 0.3)}
    for burst in (0, 2, 4):
        for pi in range(5, 41, 5):
            probs = survival(pi / 100, burst)
            require(
                abs(probs.sum() - 1) < 1e-12
                and abs(probs @ np.arange(13) - 12 * (1 - pi / 100)) < 1e-12,
                "channel probabilities",
            )

            def matrix(action):
                return np.array(
                    [np.bincount(d["recv"], weights=probs, minlength=9) for d in action.values()]
                )

            fmat, amat = matrix(fixed), matrix(paid)
            cell = grid[f"{burst}_{pi}"] = dict(survival=probs.tolist(), weights={})
            for w in (0.5, 0.7, 0.3):
                utility = np.stack([u[..., 0], w * u[..., 1] + (1 - w) * u[..., 2]], axis=2)
                fval = utility @ fmat.T
                aval = utility @ amat.T
                fixed_means = prior @ fval.mean(axis=(0, 1))
                best = int(fixed_means.argmax())
                baseline = fval[..., best]
                oracle_idx = aval.mean(axis=(0, 1)).argmax(axis=-1)
                oracle = np.stack([aval[:, :, i, j] for i, j in enumerate(oracle_idx)], axis=-1)
                blind, shuffle = np.zeros_like(baseline), np.zeros_like(baseline)
                choices = []
                for f in range(4):
                    test = np.array(det["folds"]) == f
                    opt = aval[~test].mean(axis=(0, 1)).argmax(axis=-1)
                    choices.append([list(paid)[j] for j in opt])
                    for pred_label, dest in [(pred, blind), (shuffled, shuffle)]:
                        ids = opt[pred_label[test].astype(int)]
                        dest[test] = np.take_along_axis(aval[test], ids[..., None], axis=-1)[..., 0]

                def score(x):
                    return x.mean(axis=1) @ prior

                b, o, a, s = map(score, (baseline, oracle, blind, shuffle))
                delta[str(w)].append([a - b, o - b, a - s])
                cell["weights"][str(w)] = dict(
                    Best_Fixed_Given_p_hat=float(b.mean()),
                    Oracle_Overlap_Label=float(o.mean()),
                    Blind_Detector_Adaptive=float(a.mean()),
                    Shuffled_Detector=float(s.mean()),
                    best_action=list(fixed)[best],
                    oracle_actions=[list(paid)[j] for j in oracle_idx],
                    cv_actions=choices,
                    fixed_utilities=fixed_means.tolist(),
                    blind_minus_fixed=ci(a - b),
                )
    stats = {}
    for w, vals in delta.items():
        stats[w] = {
            k: ci(v)
            for k, v in zip(("blind_fixed", "oracle_fixed", "blind_shuffle"), np.mean(vals, axis=0))
        }
    return dict(header_bytes=1, fixed=fixed, adaptive=paid, detector=det, grid=grid, averages=stats)
