"""Calibration-only fits and joint paired inference for the registered contrasts."""
import guard
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from flow import GRID, P, rng

LOW, HIGH = [P["grid"].index(x) for x in P["primary"]]


def slopes(L):
    return np.einsum("d,dkn->kn", GRID, L[:, [2, 4]]-L[:, [3, 5]])/(2*GRID.dot(GRID))


def fit(L, rare):
    local = slopes(L)
    global_slopes = local.mean(axis=1, keepdims=True)
    result = dict(slopes=global_slopes.ravel().tolist())
    for label, beta in (("local", local), ("global", global_slopes)):
        signed = beta[[0, 0, 1, 1]]*np.array([1, -1, 1, -1])[:, None]
        z = L[0, 6] + GRID[:, None, None]*signed
        scale = np.std(z)
        z = z/scale

        def loss(t):
            v = t[0]+t[1]*z
            err = expit(v)-rare
            return np.mean(np.logaddexp(0, v)-rare*v), [err.mean(), (err*z).mean()]

        opt = minimize(loss, [-2., .5], jac=True, bounds=[(None, None), (1e-8*scale, None)],
                       method="L-BFGS-B", options=dict(ftol=1e-14, gtol=1e-10))
        assert opt.success
        result[label] = [opt.x[0], opt.x[1]/scale]
    return result


def linear(L, model, label):
    beta = slopes(L) if label == "local" else model["slopes"]
    shift = GRID[:, None]*(beta[0]-beta[1])
    a, b = model[label]
    x = L[0, 6]
    return (a+b*(x+shift) > 0).astype(int) - (a+b*(x-shift) > 0)


def contrast(L):
    a, b, p, m, u, v, z = L.transpose(1, 0, 2)
    delta = (a > 0).astype(int)-(b > 0)
    sep = (p+v-z > 0).astype(int)-(m+u-z > 0)
    return delta, sep, delta-sep


def metrics(L, fine, model, rare):
    delta, sep, j = contrast(L)
    a, b = expit(L[:, 0]), expit(L[:, 1])
    d128 = contrast(fine)[0]
    result = dict(D=delta, D_sep=sep, J=j, D128=d128, convergence=d128-delta,
                  probability=a-b, Brier=(a-rare)**2-(b-rare)**2, log_odds=L[:, 0]-L[:, 1],
                  local=linear(L, model, "local"), global_linear=linear(L, model, "global"),
                  plus=(delta == 1), minus=(delta == -1))
    for suffix, arr in (("", L), ("128", fine)):
        for arm, k in (("pm", 0), ("mp", 1)):
            result["FNR"+suffix+"_"+arm] = arr[:, k] <= 0
            result["FPR"+suffix+"_"+arm] = arr[:, k] > 0
        for key in ["FNR"+suffix, "FPR"+suffix]:
            result[key+"_diff"] = result[key+"_pm"].astype(int)-result[key+"_mp"]
    output = {(str(d), key): item[i] for key, item in result.items() for i, d in enumerate(GRID)}
    output["pair", "W"] = (delta[LOW] == 1) & (delta[HIGH] == -1)
    output["pair", "J_gap"] = j[LOW]-j[HIGH]
    return output


def intervals(rows, rare):
    """Class-conditional ratios and balanced errors use the same resampled rows."""
    keys = list(rows)
    mask = np.array([1 if k.startswith("FNR") else 2 if k.startswith("FPR") else 0
                     for _, _, k in keys])
    mat = np.column_stack(list(rows.values())).astype(float)
    mat[:, mask == 1] *= rare[:, None]
    mat[:, mask == 2] *= (~rare)[:, None]
    n = len(rare)
    # Deduplicate exact columns before matrix multiplication.
    import hashlib
    indices, lookup = [], {}
    for k, col in enumerate(mat.T):
        digest = hashlib.sha256(col.tobytes()).digest()
        if digest not in lookup:
            lookup[digest] = len(indices)
            indices.append(k)
    pos = {k: i for i, k in enumerate(keys)}
    be = [(i, pos[c, d, k.replace("FNR", "FPR")]) for i, (c, d, k) in enumerate(keys)
          if k.startswith("FNR")]
    keys.extend([(keys[i][0], keys[i][1], keys[i][2].replace("FNR", "BE")) for i, _ in be])
    rev = [lookup[hashlib.sha256(col.tobytes()).digest()] for col in mat.T]
    X = np.ascontiguousarray(mat[:, indices])
    left, right = np.array(be).T

    def estimate(weights):
        r = weights @ rare.astype(float)
        assert np.all((r > 0) & (r < n))
        den = np.column_stack((np.full_like(r, n), r, n-r))
        m = (weights @ X)[:, rev]/den[:, mask]
        return np.column_stack((m, .5*(m[:, left]+m[:, right])))

    est = estimate(np.ones((1, n)))[0]
    B, seed = P["bootstrap"]
    g = rng(seed)
    dev = np.empty((B, len(keys)))
    for start in range(0, B, 256):
        size = min(256, B-start)
        ids = g.integers(n, size=(size, n))
        counts = np.stack([np.bincount(v, minlength=n) for v in ids]).astype(float)
        dev[start:start+size] = estimate(counts)-est
    sd = dev.std(axis=0, ddof=1)
    valid = sd > 0
    assert np.isfinite(dev).all() and np.all(dev[:, ~valid] == 0)
    t = np.max(np.abs(dev[:, valid]/sd[valid]), axis=1)
    crit = np.quantile(t, .95)
    bounds = np.stack([est, sd, est-crit*sd, est+crit*sd], axis=1)
    return dict(zip(keys, bounds)), crit


def verdict(ci, control, changes):
    l, h = [str(float(x)) for x in P["primary"]]
    t = P["gates"]
    def get(d, metric):
        return ci["cal", d, metric][2:]
    lo, hi = get(h, "FNR_diff")
    gates = [get(l, "D")[0] >= t["B4.1"], get(h, "D")[1] <= t["B4.2"],
             get("pair", "W")[0] >= t["B4.3"], get("pair", "J_gap")[0] >= t["B4.4"],
             lo > t["B4.5"] or hi < -t["B4.5"], control, changes == 0,
             all(max(abs(get(d, "convergence"))) <= t["B4.8"] for d in (l, h))]
    return {"gates": {k: "PASS" if v else "FAIL" for k, v in zip(t, gates)},
            "overall": "PASS" if all(gates) else "KILL"}
