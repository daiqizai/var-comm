"""Paired percentile intervals. Each bootstrap row reweights whole images jointly."""
import numpy as np

METRICS = ("FNR_bridge", "FPR_gap", "L_top", "PSNR", "bg_MSE", "LPIPS")
BASELINE = {"gamma1": [226/600, 87/600], "bilateral": [296/600, 47/600]}


def interval(samples):
    if not np.isfinite(samples).all():
        raise ValueError("undefined replicate")
    lo, hi = np.quantile(samples[1:], (.025, .975))
    return dict(mean=float(samples[0]), ci95=[float(lo), float(hi)])


def report(values):
    return {k: interval(v) for k, v in values.items()}


def measure(rows, values, weights, phase=False):
    records = []
    for row, item in zip(rows, values, strict=True):
        truth = np.asarray(row["anchors"]["truth"]["1.0"], bool)
        if phase:
            truth = truth[row["phase_indices"]]
        p = np.asarray(item["conn"], bool)
        records.append([sum(truth & ~p), sum(truth), sum(~truth & p), sum(~truth),
                        -10*np.log10(item["mse"]), item["bg_mse"], item["lpips"]])
    fn, pos, fp, neg, db, bg, lp = (weights @ records).T
    fnr, fpr = fn/pos, fp/neg
    return dict(zip(METRICS, (fnr, fpr, (fnr+fpr)/2, db/len(rows), bg/len(rows), lp/len(rows))))


def attribution(v):
    b, z, u, p = [v[k]["FPR_gap"] for k in ("bilateral", "gamma0", "gamma1", "perm_residual")]
    if np.max(abs((z-b)+(u-z)-(u-b))) >= 1e-12:
        raise ValueError("additivity failed")
    return dict(Delta_total=u-b, Delta_VAE=z-b, Delta_UNet=u-z,
                UNet_minus_VAE=(u-z)-(z-b), directed_minus_permuted=u-p, permuted_minus_VAE=p-z)


def phases(rows, sigma, weights):
    curves = {}
    ranges = {}
    for arm in ("gamma0", "vae_raw", "bilateral"):
        points = [measure(rows, [r["phases"][sigma][i][arm] for r in rows], weights, True)
                  for i in range(64)]
        fpr = np.stack([p["FPR_gap"] for p in points])
        ranges[arm] = {"range": np.ptp(fpr, axis=0), "std": fpr.std(axis=0)}
        curves[arm] = dict(points=[report(p) for p in points], **report(ranges[arm]))
    for name in ("gamma0", "vae_raw"):
        curves[name]["minus_bilateral"] = report({
            k: v-ranges["bilateral"][k] for k, v in ranges[name].items()})
    return curves


def exploratory(primary, phase):
    d, contrasts = primary["attribution"], primary["paired"]
    v = d["Delta_VAE"]["ci95"][0] > 0
    u = d["Delta_UNet"]["ci95"][0] > 0
    diff = d["UNet_minus_VAE"]["ci95"]
    gate, shuffled = contrasts["gamma1_minus_gate"], contrasts["shuffled_minus_gate"]
    return dict(VAE_dominant=v and diff[1] < 0, UNet_dominant=u and diff[0] > 0,
                Dual_pathway=v and u,
                Phase_sensitive=phase["gamma0"]["minus_bilateral"]["range"]["ci95"][0] > 0,
                Gate_rescued=gate["FPR_gap"]["ci95"][0] > 0 and
                shuffled["L_top"]["ci95"][0] > 0 and gate["FNR_bridge"]["mean"] >= 0)


def summarize(rows, prefix="dev"):
    n = len(rows)
    draws = np.random.default_rng(3004).integers(n, size=(10000, n))
    weights = np.vstack([np.ones(n), *[np.bincount(d, minlength=n) for d in draws]])
    results, unet = {}, {}
    for key in rows[0]["conditions"]:
        arms = rows[0]["conditions"][key]["arms"]
        v = {arm: measure(rows, [r["conditions"][key]["arms"][arm] for r in rows], weights)
             for arm in arms}
        attr = attribution(v)
        unet[key] = attr["Delta_UNet"]
        pairs = {"gamma1_minus_gate": ("gamma1", "local_likelihood_gate"),
                 "shuffled_minus_gate": ("shuffled_likelihood_gate", "local_likelihood_gate"),
                 "gamma1_minus_bilateral": ("gamma1", "bilateral"),
                 "gamma1_minus_morph": ("gamma1", "bilat_morph_frontier"),
                 "gamma1_minus_perm": ("gamma1", "perm_residual")}
        paired = {label: report({m: v[a][m]-v[b][m] for m in METRICS})
                  for label, (a, b) in pairs.items()}
        results[key] = dict(arms={arm: report(metrics) for arm, metrics in v.items()},
                            attribution=report(attr), paired=paired)
    primary = results["0.20"]
    if prefix == "dev":
        for arm, expected in BASELINE.items():
            for metric, target in zip(METRICS[:2], expected):
                if abs(primary["arms"][arm][metric]["mean"]-target) >= 1e-5:
                    raise ValueError("R003 baseline mismatch")
    phase = {s: phases(rows, s, weights) for s in ("0.00", "0.20")}
    def counts(shift):
        bits = [b for r in rows for i, b in enumerate(r["anchors"]["truth"]["1.0"])
                if not shift or i in r["phase_indices"]]
        return dict(bridges=sum(bits), gaps=len(bits)-sum(bits))
    g = exploratory(primary, phase["0.20"])
    return dict(experiment="R004-EXP3", split="dev_eval" if prefix == "dev" else "holdout",
                n_images=n, pairs=counts(False), phase_pairs=counts(True),
                bootstrap=dict(seed=3004, draws=10000, cluster="image_id", ci95="percentile"),
                phase_order="8*dy+dx", primary_sigma="0.20", results=results, phase=phase,
                I_ch=interval(unet["0.20"]-unet["0.00"]),
                I_ch_t10=interval(unet["0.20"]-unet["0.00_t10"]),
                preregistered_gates={k: None for k in g}, exploratory_gates=g, lock=rows[0]["lock"])
