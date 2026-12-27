"""Scheduled recovery probe. A sender never needs to know the erasure mask."""
import numpy as np
from protocol import D, ge, encode, decode, request, parse_request
from motion import windows, initial, matrices, noise, correct, tr

CAL = D["calibration"]
T, K = CAL["t"], CAL["H"]
METHODS = ["Retx_Latest_s1", "Retx_VarLag_2Point", "Retx_Kalman_RTS_TraceMin",
           "ZeroFeedback_StateReset_EqualSlot12B"]


def masks(rng, n):
    # Reversible stationary GE, conditional on G_t and at least six preceding B.
    # Condition also on a prior G so that the complete burst was observed.
    m = ge(CAL["L"])
    end = T-CAL["min_B"]
    selected = []
    while len(selected) < n:
        good = np.zeros((n, T+1), bool)
        good[:, T] = True
        for j in range(end-1, -1, -1):
            good[:, j] = rng.random(n) < m[(~good[:, j+1]).astype(int), 0]
        selected.extend(good[good[:, :end].any(1)])
    return np.array(selected[:n])


def filter_history(obs, good, c, ca):
    """Filter received positions only. Initialize on first successful frame."""
    f, q = matrices(c, ca)
    r = noise(c, 0)
    x, p0 = initial(c, np.zeros_like(obs[:, 0]))
    # Long gaps make covariance subtraction ill-conditioned. Preserve guard digits.
    x, p0 = x.astype(np.longdouble), p0.astype(np.longdouble)
    p = np.tile(p0, (len(x), 1, 1))
    xs, ps = [], []
    fresh = np.ones(len(obs), bool)
    for t, ok in enumerate(good.T):
        x, p = f @ x, f @ p @ f.T+q
        update = ok & ~fresh
        x[update], p[update], _ = correct(x[update], p[update], obs[update, t:t+1], r)
        start = ok & fresh
        x[start], p[start] = initial(c, obs[start, t])
        fresh &= ~ok
        xs.append(x.copy())
        ps.append(p.copy())
    return xs, ps


def two_point_scores(acc, c):
    # Physical seconds for CULM. acc is normalized displacement per tick squared.
    dt = c["dt"]
    s = np.arange(1, T)[:, None]*dt
    h = np.arange(1, K+1)*dt
    a2 = ((acc/dt**2)**2).mean(-1)
    var = noise(c, 0)[0, 0]*((1+h/s)**2+(h/s)**2)
    bias = h**2*(s+h)**2/4
    return var.sum(1)[None]+a2[:, None]*bias.sum(1)


def rts(xs, ps, c, forecast):
    """P(t,j | t)=P(t,j+1 | t) J_j^T. Score trace drop over the forecast."""
    f, q = matrices(c, True)
    sx, sp, cross = xs[-1], ps[-1], ps[-1]
    var = noise(c, 0)[0, 0]
    drop, means, gains = [], [], []
    for j in range(T-1, 0, -1):
        pred = f @ ps[j] @ f.T+q
        # One step of iterative refinement using an extended-precision residual.
        rhs = f @ ps[j]
        mat = pred.astype(float)
        sol = np.linalg.solve(mat, rhs.astype(float)).astype(np.longdouble)
        sol += np.linalg.solve(mat, (rhs-pred @ sol).astype(float))
        J = tr(sol)
        sx = xs[j]+J @ (sx-f @ xs[j])
        sp = ps[j]+J @ (sp-pred) @ tr(J)
        cross = cross @ tr(J)
        col = cross[:, :, 0]
        denom = sp[:, 0, 0]+var
        drop.append(np.sum((col @ forecast.T)**2, 1)/denom)
        gains.append(col/denom[:, None])
        means.append(sx[:, 0])
    return tuple(np.stack(b, 1) for b in (drop, means, gains))


def receiver_choice(obs, mask, c):
    if np.isfinite(obs[~mask]).any() or not mask[:, -1].all():
        raise ValueError("missing observations must be hidden")
    B = np.argmax(mask[:, :-1][:, ::-1], 1)
    assert (B >= CAL["min_B"]).all()
    xs, ps = filter_history(obs, mask, c, True)
    h = np.arange(1, K+1)
    f = np.stack([np.ones(K), h, h*h/2], 1)
    allowed = np.arange(1, T) <= B[:, None]
    risk = two_point_scores(xs[-1][:, 2], c)
    drop, means, gains = rts(xs, ps, c, f)
    lag = np.stack([np.ones(len(B), int), np.argmin(np.where(allowed, risk, np.inf), 1)+1,
                    np.argmax(np.where(allowed, drop, -np.inf), 1)+1])
    return lag, xs[-1], f, means, gains, drop, risk


def probe(y, mask, c):
    wire = encode(y, None, 0, np.arange(T+1), 0, c)
    pos = decode(wire, c)[3]
    obs = np.where(mask[..., None], pos, np.nan)
    lag, x, f, means, gains, drop, risk = receiver_choice(obs, mask, c)
    req = request(T, lag)
    current, back = parse_request(req)
    rows = np.arange(len(y))
    replies = wire[rows, current-back]
    hist = decode(replies, c)[3]
    now = obs[:, -1]
    forecasts = []
    for j in range(2):
        velocity = (now-hist[j])/lag[j, :, None]
        forecasts.append(now[:, None]+velocity[:, None]*np.arange(1, K+1)[:, None])
    k = lag[2]-1
    delayed = x+gains[rows, k, :, None]*(hist[2]-means[rows, k])[:, None]
    forecasts.append(f @ delayed)
    # Scheduled sender-side CV state, no access to receiver mask or requested lags.
    state = filter_history(y, np.ones(y.shape[:2], bool), c, False)[0][-1]
    reset = encode(state[:, 0], state[:, 1], 2, T, 0, c)
    _, _, _, p, v = decode(reset, c)
    forecasts.append(p[:, None]+v[:, None]*np.arange(1, K+1)[:, None])
    return dict(cal_req=req, cal_reply=np.concatenate([replies, reset[None]]),
                cal_frames=wire, cal_drop=drop, cal_risk=risk, cal_pred=np.stack(forecasts),
                cal_lag=lag, cal_sender=state, cal_ca=x)


def calibrate(tracks, c, rng):
    n = CAL["trials_per_unit"]
    truth, ids, start = windows(tracks, rng, n, T+1, K)
    good = masks(rng, n)
    e = rng.normal(size=truth[:, :T+1].shape)
    outputs = []
    for factor in CAL["sigma_multipliers"]:
        sigma = c["sigma"]*factor
        y = (truth[:, :T+1]+sigma*e)/c["scale"]
        outputs.append(probe(y, good, dict(c, sigma=sigma)))
    raw = {key: np.stack([o[key] for o in outputs]) for key in outputs[0]}
    for key, value in raw.items():
        if value.dtype == np.longdouble:
            raw[key] = value.astype(float)
    raw.update(cal_mask=good, cal_truth=truth/c["scale"], cal_ids=ids, cal_start=start,
               cal_e=e, cal_B=np.argmax(good[:, :-1][:, ::-1], 1))
    return raw
