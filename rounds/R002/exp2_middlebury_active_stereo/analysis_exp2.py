"""Calibration, paired exact channel integration and family-cluster inference."""
import numpy as np
from stereo import ACTIONS, STATES

Q = (0., .125, .25, .375, .5)
METRICS = ("roi_Bad2", "roi_MAE", "full_Bad2", "full_MAE")
ARMS = ("Fixed-Dispersed (D)", "Fixed-Complementary-Stereo (P)",
        "Killer-Stereo-MultiDescription", "Best-Correlation-Blind",
        "Adaptive-True-q", "Adaptive-Shuffled-q", "No-Joint-Stereo-Ablation")
SEED, REPS = 200602, 2000
RIDGE = 10.


def fit(rows):
    x = np.array([r["features"] for r in rows])
    center, scale = x.mean(0), x.std(0)
    scale[scale < 1e-8] = 1
    z = (x-center)/scale
    y = np.array([[r["states"][a]["00"]["roi_Bad2"] - r["states"][a][s]["roi_Bad2"]
                   for a in ACTIONS for s in STATES[1:]] for r in rows])
    intercept = y.mean(0)
    coef = np.linalg.solve(z.T @ z + RIDGE * np.eye(z.shape[1]), z.T @ (y-intercept))
    return dict(train_ids=[r["scene_id"] for r in rows],
                families=sorted({r["scene_family"] for r in rows}),
                center=center.tolist(), scale=scale.tolist(),
                intercept=intercept.tolist(), coef=coef.tolist())


def choose(features, model):
    z = (np.array(features) - model["center"]) / model["scale"]
    gain = (model["intercept"] + z @ model["coef"]).reshape(-1, 3)
    decisions = []
    for q in Q:
        value = (.5-q)*(gain[:, 0]+gain[:, 1]) + q*gain[:, 2]
        decisions.append(tuple(ACTIONS)[int(np.argmax(value))])
    return [5*["D_LL"], 5*["P_A"], 5*["MD"], 5*[decisions[2]], decisions,
            decisions[::-1], ["N"+a if a.startswith("P") else a for a in decisions]]


def integrate(row):
    expected = {}
    for a, states in row["states"].items():
        expected[a] = {}
        for m in METRICS:
            e00, e10, e01, e11 = [states[s][m] for s in STATES]
            expected[a][m] = [q*(e00+e11) + (.5-q)*(e10+e01) for q in Q]
    row["expected"] = expected
    row["gamma"] = {m: {a: states["10"][m]+states["01"][m]-states["11"][m]-states["00"][m]
                        for a, states in row["states"].items()} for m in METRICS}


def weights(rows):
    families, index = np.unique([r["scene_family"] for r in rows], return_inverse=True)
    n = len(families)
    draws = np.random.default_rng(SEED).integers(n, size=(REPS, n))
    mult = np.array([(draws == j).sum(axis=1) for j in range(n)]).T[:, index]
    return np.vstack([np.ones(len(rows)), mult])


def interval(est):
    lo, hi = np.percentile(est[1:], [2.5, 97.5], axis=0)
    return dict(mean=est[0].tolist(), ci95_low=lo.tolist(), ci95_high=hi.tolist())


def report(rows, split):
    wt = weights(rows)

    def boot(values):
        return (wt @ np.asarray(values)) / wt.sum(1).reshape((-1,) + (1,)*(np.ndim(values)-1))

    result = dict(n_scenes=len(rows), n_families=len({r["scene_family"] for r in rows}),
                  scene_ids=[r["scene_id"] for r in rows], metrics={})
    selections = np.array([r["policies"][split] for r in rows])
    result["action_counts_by_q"] = {
        name: {action: (selections[:, j] == action).sum(0).tolist()
               for action in np.unique(selections[:, j])}
        for j, name in enumerate(ARMS)}
    for m in METRICS:
        actions = {a: boot([r["expected"][a][m] for r in rows]) for a in rows[0]["states"]}
        scores = np.array([[[r["expected"][a][m][i] for i, a in enumerate(seq)]
                            for seq in r["policies"][split]] for r in rows])
        arms = {}
        for j, name in enumerate(ARMS):
            values = boot(scores[:, j])
            arms[name] = dict(by_q=interval(values), avg=interval(values.mean(1)))
        gains = {}
        for j in (3, 5, 2):
            delta = boot(scores[:, j] - scores[:, 4])
            gains[ARMS[j]] = dict(by_q=interval(delta), avg=interval(delta.mean(1)))
        g = {a: boot([r["gamma"][m][a] for r in rows]) for a in actions}
        joint = g["P_A"] - g["D_LL"]
        indep = g["NP_A"] - g["D_LL"]
        d = np.minimum.reduce([v for a, v in actions.items() if a.startswith("D")])
        p = np.minimum(actions["P_A"], actions["P_B"])
        md = actions["MD"]
        stats = dict(Gamma_P=g["P_A"], Gamma_D=g["D_LL"], Gamma_P_indep=g["NP_A"],
                     DeltaGamma_joint=joint, DeltaGamma_indep=indep, I_stereo=joint-indep,
                     fixed_D_at_0=actions["P_A"][:, 0]-actions["D_LL"][:, 0],
                     fixed_P_at_half=actions["D_LL"][:, -1]-actions["P_A"][:, -1],
                     D_vs_rest_at_0=np.minimum(p, md)[:, 0]-d[:, 0],
                     P_vs_rest_at_half=np.minimum(d, md)[:, -1]-p[:, -1],
                     reversal_joint=.5*joint, reversal_indep=.5*indep)
        retention = abs(float(indep[0]/joint[0])) if abs(joint[0]) > 1e-12 else None
        summary = {k: interval(v) for k, v in stats.items()}
        entry = dict(arms=arms, adaptive_reductions=gains, interactions=summary,
                     action_errors={k: interval(v) for k, v in actions.items()},
                     action_gamma={k: interval(v) for k, v in g.items()},
                     retention=retention)
        if m.endswith("Bad2"):
            tests = dict(stable_reversal=all(summary[k]["ci95_low"] > 0 for k in
                         ("fixed_D_at_0", "fixed_P_at_half", "D_vs_rest_at_0", "P_vs_rest_at_half")),
                         positive_Gamma_P=summary["Gamma_P"]["ci95_low"] > 0,
                         attenuation_over_25pct=retention is not None and retention < .75,
                         positive_I_stereo=summary["I_stereo"]["mean"] > 0)
            tests.update({name: item["avg"]["mean"] >= .5 and item["avg"]["ci95_low"] > 0
                          for name, item in gains.items()})
            entry["mmi"] = dict(tests=tests, passed=all(tests.values()))
        result["metrics"][m] = entry
    result["verdict"] = "PASS" if all(result["metrics"][m]["mmi"]["passed"]
                                     for m in ("roi_Bad2", "full_Bad2")) else "ARCHIVE"
    return result
