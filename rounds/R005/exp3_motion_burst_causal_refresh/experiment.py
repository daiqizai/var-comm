"""Paired single-decision trials with exact GE integration."""
import numpy as np
from protocol import D, H, P, LS, FILTERS, encode, decode, law
from motion import Receiver, windows, nonlinear, tr

TIMES = [np.arange(j, H, 2) for j in (1, 2)]
MAX = max(map(len, TIMES))
N = 2**MAX


def strata(prefix, c, ar):
    """The only screening interface. Input ends at t0 inclusive."""
    assert prefix.shape[2] == P+1
    k = np.arange(P)
    pilot = encode(prefix[:, k % 2, k], None, 0, k, k % 2, c)
    _, _, _, pos, _ = decode(pilot, c)
    errors = []
    for kind in range(len(FILTERS)):
        rx = Receiver(c, kind, ar)
        pred = [rx.position(rx.pilot(pos[:, i::2], i-2), 0) for i in range(2)]
        errors.append(np.linalg.norm(prefix[:, :, -1]-np.stack(pred, 1), axis=-1))
    err = np.stack(errors, 1)
    second = np.diff(prefix[:, :, -5:], n=2, axis=2)
    a = np.sqrt(np.mean((second**2).sum(-1), axis=-1))
    cut = c["acceleration_cut"]/c["scale"]
    low = a.argmin(1)
    sign = 1-2*low
    keep = ((a.min(1) < cut) & (a.max(1) >= cut) &
            (a.max(1) >= D["min_acceleration_ratio"]*a.min(1)) &
            np.all((err[..., 0]-err[..., 1])*sign[:, None] > 0, axis=1))
    return keep, low, err, a, pilot


def sample(tracks, c, rng, ar):
    x, ids, start = windows(tracks, rng, D["candidate_pairs_per_unit"], P, H, True)
    y = (x+rng.normal(size=x.shape)*c["sigma"])/c["scale"]
    keep, A, err, acc, pilot = strata(y[:, :, :P+1], c, ar)
    ix = np.flatnonzero(keep)[:D["accepted_cap"]]
    if not len(ix):
        raise ValueError("empty causal stratum")
    return dict(truth=x[ix]/c["scale"], noisy=y[ix], ids=ids[ix], start=start[ix],
                eligible=keep.sum(), A=A[ix], err=err[ix], acc=acc[ix], pilot=pilot[ix])


def forecast_benefit(rx, prior, z0, mode, expected):
    """Open-loop risk reduction until the next successful service."""
    post = rx.observe(prior, z0, 0, mode)
    diff = []
    for k in range(H):
        before = expected[:, k]-rx.position(prior, k)
        after = expected[:, k]-rx.position(post, k)
        diff.append(np.mean(before**2-after**2, axis=1))
        prior, post = rx.predict(prior), rx.predict(post)
    return np.stack(diff, 1)


def run_tree(rx, prior, z, mode, truth, times):
    """Branch only on this target's packets. False then True in each branch."""
    n = len(z)
    cost = np.zeros(n)
    state = prior
    for t in range(H):
        if t:
            state = rx.predict(state)
        if t == 0 or t in times:
            packets = np.repeat(z[:, t], len(cost)//n, 0)
            delivered = rx.observe(state, packets, t, mode)
            state = tuple(np.stack([old, new], 1).reshape(-1, *old.shape[1:])
                          for old, new in zip(state, delivered))
            cost = np.repeat(cost, 2)
        pos = rx.position(state, t).reshape(n, -1, truth.shape[-1])
        cost += ((pos-truth[:, t:t+1])**2).mean(-1).ravel()
    return cost.reshape(n, 2, -1)


def covariance_tree(rx, prior, mode, times):
    # CA covariance is measurement-independent and identical across trials.
    p = prior[1][:1]
    total = np.zeros(1)
    r = rx.rs[mode]
    m = len(r)
    for t in range(H):
        if t:
            p = rx.f @ p @ tr(rx.f)+rx.q
        if t == 0 or t in times:
            post = p-p[:, :, :m] @ np.linalg.solve(p[:, :m, :m]+r, p[:, :m])
            p = np.stack([p, post], 1).reshape(-1, 3, 3)
            total = np.repeat(total, 2)
        total += p[:, 0, 0]
    return total.reshape(2, -1)


def simulate(raw, c, nl, ar):
    x, y = raw["truth"], raw["noisy"]
    n = len(x)
    scores = np.empty((3, 4, 2, 2, n, 2, N))
    cov = np.empty((3, 2, 2, 2, N))
    growth = np.empty((3, 4, n, 2, H))
    pos = decode(raw["pilot"], c)[3]
    frames = []
    for mode in range(3):
        wire = encode(y[:, :, P:], np.diff(y[:, :, P-1:], axis=2), mode,
                      np.arange(P, P+H), np.arange(2)[:, None], c)
        frames.append(wire)
        _, _, _, p, v = decode(wire, c)
        z = p[..., None, :] if mode == 0 else np.stack([p, v], -2)
        for i in range(2):
            # Predictor sees only the sender prefix. Post-t0 data enter only run_tree.
            obs = y[:, i, :P+1]
            expected = obs[:, -1:]+nl @ nonlinear(obs, c)
            for kind in range(4):
                rx = Receiver(c, kind, ar)
                prior = rx.pilot(pos[:, i::2], i-2)
                growth[mode, kind, :, i] = forecast_benefit(rx, prior, z[:, i, 0], mode, expected)
                for j, times in enumerate(TIMES):
                    val = run_tree(rx, prior, z[:, i], mode, x[:, i, P:], times)
                    rep = N//val.shape[-1]
                    scores[mode, kind, i, j] = np.repeat(val, rep, -1)
                    if kind == 1:
                        ct = covariance_tree(rx, prior, mode, times)
                        cov[mode, i, j] = np.repeat(ct, rep, -1)
    raw.update(loss=scores, ca_trace=cov, growth=growth, wire=np.stack(frames), nl=nl, ar=ar)


def integrate(raw):
    """Return unrefreshed risk, savings, classic and learned utility, by L."""
    result = []
    for L in LS:
        base = 0.
        saving = 0.
        classic = 0.
        survival = np.zeros(H)
        for j, ts in enumerate(TIMES):
            p = law(ts, L)
            n = p.shape[-1]
            # The first axis of p denotes G/B at decision, unlike the loss branch.
            risk = raw["loss"][:, :, :, j, :, :, ::N//n]
            cov = raw["ca_trace"][:, :, j, :, ::N//n]
            base += (risk[..., 0, :] @ p.sum(0)).sum(2)/2
            saving += ((risk[..., 0, :]-risk[..., 1, :]) @ p[0]).transpose(0, 1, 3, 2)/2
            classic += ((cov[..., 0, :]-cov[..., 1, :]) @ p[0])/2
            for t in range(H):
                survival[t] += p[0, :n >> int(sum(ts <= t))].sum()/2
        learned = raw["growth"] @ survival
        result.append((base, saving, classic, learned))
    return tuple(np.stack(a) for a in zip(*result))
