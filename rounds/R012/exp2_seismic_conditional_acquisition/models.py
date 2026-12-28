"""Development-only fitting. All inference parameters are plain numeric arrays."""
import hashlib
import json

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.spatial.distance import cdist

from theory import GRID
from wire import TAU

ALPHAS = (1., .125, .25, .5, .75, 1.5, 2., 4., 8., 16.)


def logistic(x, y, penalty, center):
    def objective(w):
        z = x @ w
        diff = w-center
        cost = np.sum(np.logaddexp(0., z)-y*z)+.5*penalty @ (diff**2)
        return cost, x.T @ (expit(z)-y) + penalty*diff

    fit = minimize(objective, center, jac=True, method="L-BFGS-B",
                   options=dict(ftol=1e-13, gtol=1e-9, maxiter=1000))
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x


def fit_probability(x, y, xc, yc):
    mu, sd = x.mean(0), x.std(0)
    sd[sd == 0] = 1
    z = np.c_[(x-mu)/sd, np.ones(len(y))]
    zc = np.c_[(xc-mu)/sd, np.ones(len(yc))]
    best = np.inf
    for C in (.001, .01, .1, 1., 10., 100.):
        w = logistic(z, y, np.r_[np.full(x.shape[1], 1/C), 0.], np.zeros(z.shape[1]))
        score = np.c_[zc @ w, np.ones(len(yc))]
        platt = logistic(score, yc, np.array([1., .1]), np.array([1., 0.]))
        logits = score @ platt
        nll = np.mean(np.logaddexp(0., logits)-yc*logits)
        if nll < best:
            best = nll
            params = dict(mu=mu, sd=sd, w=w, platt=platt, C=C, cal_nll=nll)
    return params


def predict(x, f, key):
    w = f[key+"_w"]
    a, b = f[key+"_platt"]
    z = (x-f[key+"_mu"])/f[key+"_sd"]
    return expit(a*(np.sum(z*w[:-1], axis=1)+w[-1])+b)


def quantize(p):
    return np.rint(255*p).astype(np.int64)


def costs(q):
    p = q/255.
    return np.stack((20*p, 1-p), axis=-1)


def loss(y, action):
    return np.where(action, 1-y, 20*y)


def joint_rule(q, l, y, qc, lc, yc):
    counts = np.zeros((256, 256))
    pos = np.zeros_like(counts)
    np.add.at(counts, (q, l), 1)
    np.add.at(pos, (q, l), y)
    late_prior = np.arange(256)/255
    best = loss(yc, lc/255 >= TAU).sum()
    model, strength = np.broadcast_to(late_prior, counts.shape).copy(), 0.
    for k in (1., 4., 16., 64.):
        table = (pos+k*late_prior)/(counts+k)
        score = loss(yc, table[qc, lc] >= TAU).sum()
        if score < best:
            best, model, strength = score, table, k
    return model, strength


def kernel_input(xe, f):
    return np.c_[(xe-f["e_mu"])/f["e_sd"], predict(xe, f, "e")]


def smooth(z, f, width):
    logw = -.5*cdist(z, f["centers"], "sqeuclidean")/width**2
    w = np.exp(logw-logw.max(axis=1, keepdims=True))
    return np.sum(w*f["late_cost"], axis=1)/w.sum(axis=1)


def early_state(xe, f):
    q = quantize(predict(xe, f, "e"))
    c = costs(q)
    ce = c.min(axis=1)
    expected = smooth(kernel_input(xe, f), f, f["width"])
    return q, np.maximum(0, ce-expected), c-ce[:, None]


def route(state, rule):
    _, delta, kappa = state
    b, alpha, d = rule
    return .75*alpha*delta > b*kappa[:, int(d)]


def silence(q, mask, default):
    return int(q[mask].mean()/255 >= TAU) if mask.any() else int(default)


def tune_policies(state, ql, y, f, n):
    """n is the training length. Score routing candidates only on calibration."""
    q, delta, kappa = state
    default = int(f["default"])
    yc = y[n:]
    e = loss(yc, q[n:]/255 >= TAU)
    l = loss(yc, ql[n:]/255 >= TAU)
    both = loss(yc, f["joint"][q[n:], ql[n:]] >= TAU)

    def score(mask, b, d):
        wait = (.5+b)*both + (.25-b)*(e+l) + b*loss(yc, d)
        return float(np.where(mask[n:], wait, e).mean())

    def optimize(b, static=False):
        candidates = []
        for alpha in ALPHAS:
            for d in (default,) if static else (0, 1):
                rule = (b, alpha, d)
                mask = route(state, rule)
                if not static and silence(q, mask, default) != d:
                    continue
                # Break empirical ties by predicted advantage then grid order.
                gain = np.mean(mask*(.75*delta-b*kappa[:, d]))
                candidates.append(((score(mask, b, d), -gain), rule))
        return min(candidates, key=lambda pair: pair[0])[1]

    def heuristic(options):
        ranked = []
        for mask, params in options:
            d = silence(q, mask, default)
            ranked.append((score(mask, .125, d), (*params, d)))
        return min(ranked, key=lambda pair: pair[0])[1]

    # For any fixed route, expected risk is affine in b. Its optimal silence
    # action for b>0 is independent of b. At b=0 either action gives the same loss.
    f["matched"] = np.array([optimize(b) for b in GRID])
    f["static"] = np.array([optimize(b, True) for b in GRID])
    f["common"] = np.array(optimize(.125))
    f["cap_common"] = np.array(optimize(.0625))
    f["always_d"] = silence(q, np.ones(len(q), bool), default)
    f["band"] = np.array(heuristic(
        ((q/255 >= lo) & (q/255 <= hi), (lo, hi))
        for lo in (0., .005, .01, .02, .03, .04)
        for hi in (.055, .075, .1, .15, .25, .5, 1.)))
    f["top"] = np.array(heuristic((delta > t, (t,)) for t in
                                 (0., .005, .01, .025, .05, .1, .2, .3, .5)))
    perm = np.random.default_rng(20261228).permutation(delta)
    shuffled = q, perm, kappa
    f["perm_d"] = np.array([silence(q, route(shuffled, r), default)
                             for r in [*f["matched"], f["common"]]])


def fit(train, cal):
    x, y = train
    xc, yc = cal
    f = {}
    for key, k in (("e", 6), ("l", 12)):
        params = fit_probability(x[:, :k], y, xc[:, :k], yc)
        f.update({key+"_"+name: value for name, value in params.items()})
    X, Y = np.vstack((x, xc)), np.r_[y, yc]
    n = len(y)
    q = quantize(predict(X[:, :6], f, "e"))
    l = quantize(predict(X, f, "l"))
    f["default"] = int(Y.mean() >= TAU)
    f["joint"], f["joint_k"] = joint_rule(q[:n], l[:n], y, q[n:], l[n:], yc)
    f["centers"] = kernel_input(x[:, :6], f)
    f["late_cost"] = costs(l[:n]).min(axis=1)
    zc = kernel_input(xc[:, :6], f)
    target = costs(l[n:]).min(axis=1)
    f["width"] = min((.2, .4, .6, .8, 1., 1.5, 2., 4.),
                     key=lambda h: np.mean((smooth(zc, f, h)-target)**2))
    state = early_state(X[:, :6], f)
    tune_policies(state, l, Y, f, n)
    return {k: np.asarray(v) for k, v in f.items()}


def freeze(f, directory):
    path = directory/"frozen_params.npz"
    np.savez_compressed(path, **f)
    with np.load(path, allow_pickle=False) as archive:
        loaded = dict(archive)
    hashes = {}
    for key, array in loaded.items():
        assert np.array_equal(array, f[key]) and np.isfinite(array).all()
        hashes[key] = dict(shape=list(array.shape), dtype=array.dtype.str,
                           sha256=hashlib.sha256(array.tobytes(order="C")).hexdigest())
    record = dict(filename=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  arrays=hashes)
    (directory/"frozen_params_sha256.json").write_text(json.dumps(record, indent=2)+"\n")
    return loaded
