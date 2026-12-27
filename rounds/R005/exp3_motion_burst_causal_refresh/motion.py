"""Axis-independent KF, interacting CV/CA modes, gap-aware autoregression."""
import numpy as np
from protocol import D, H, P, encode, decode, widths


def matrices(c, ca):
    # State coordinates are x, dt*v, dt^2*a (similarity transform of physical F).
    if ca:
        f = np.array([[1., 1, .5], [0, 1, 1], [0, 0, 1]])
        g = np.array([1/6, .5, 1])*c["ca_sd"]/c["scale"]
    else:
        f = np.array([[1., 1, 0], [0, 1, 0], [0, 0, 0]])
        g = np.array([.5, 1, 0])*c["cv_sd"]/c["scale"]
    return f, np.outer(g, g)


def initial(c, y):
    p = np.diag(np.square([c["sigma"], c["speed_sd"], c["cv_sd"]]))/c["scale"]**2
    return np.stack([y, y*0, y*0], -2), p


def noise(c, mode):
    d = c["dimension"]
    def rounding(n, bound):
        return np.mean([(2*bound/(2**b-1))**2/12 for b in widths(n, d)])
    s = (c["sigma"]/c["scale"])**2
    r = s+rounding(64-8*mode, c["position_limit"])
    if not mode:
        return np.array([[r]])
    # One-step difference shares y_t with the position field.
    return np.array([[r, s], [s, 2*s+rounding(8*mode, c["velocity_limit"])]])


def tr(a):
    return a.swapaxes(-1, -2)


def correct(x, p, z, r, likelihood=False):
    m = len(r)
    s = p[..., :m, :m]+r
    if m == 1:
        inv, det = 1/s, s[..., 0, 0]
    else:
        det = s[..., 0, 0]*s[..., 1, 1]-s[..., 0, 1]*s[..., 1, 0]
        inv = np.stack([s[..., 1, 1], -s[..., 0, 1], -s[..., 1, 0],
                        s[..., 0, 0]], -1).reshape(s.shape)/det[..., None, None]
    k = p[..., :, :m] @ inv
    e = z-x[..., :m, :]
    ll = 0.
    if likelihood:
        ll = -.5*(x.shape[-1]*np.log(det)+(e*(inv @ e)).sum(axis=(-1, -2)))
    post = p-k @ p[..., :m, :]
    return x+k @ e, (post+tr(post))*.5, ll


def mix(x, p, weight):
    # x: batch, model, state, axis. Moment match a common per-axis covariance.
    w = weight[..., None, None]
    avg = (w*x).sum(axis=1)
    diff = x-avg[:, None]
    return avg, (w*(p+diff @ tr(diff)/x.shape[-1])).sum(axis=1)


class Receiver:
    def __init__(self, c, kind, model):
        self.c, self.kind, self.model = c, kind, model
        self.imm = kind == 2
        if self.imm:
            self.f, self.q = map(np.stack, zip(matrices(c, False), matrices(c, True)))
        else:
            self.f, self.q = matrices(c, kind == 1)
        self.rs = [noise(c, m) for m in range(3)]

    def start(self, y, t):
        x, p = initial(self.c, y)
        if self.kind == 3:
            return (np.repeat(y[:, None], 3, axis=1), np.full((len(y), 3), t),
                    np.zeros_like(y), np.zeros(len(y), int))
        if self.imm:
            return (np.repeat(x[:, None], 2, axis=1),
                    np.tile(p, (len(y), 2, 1, 1)), np.full((len(y), 2), .5))
        return x, np.tile(p, (len(y), 1, 1))

    def predict(self, state):
        if self.kind == 3:
            return state
        if self.imm:
            x, p, w = state
            trans = np.array([[.94, .06], [.10, .90]])
            w1 = w @ trans
            m = w[:, :, None]*trans/w1[:, None, :]
            x, p = map(lambda xs: np.stack(xs, 1),
                       zip(*(mix(x, p, m[..., j]) for j in range(2))))
            return self.f @ x, self.f @ p @ tr(self.f)+self.q, w1
        x, p = state
        return self.f @ x, self.f @ p @ self.f.T+self.q


    def observe(self, state, z, t, mode):
        if self.kind == 3:
            x, times, _, _ = state
            return (np.concatenate([z[:, :1], x[:, :2]], 1),
                    np.column_stack([np.full(len(x), t), times[:, :2]]),
                    z[:, 1] if mode else np.zeros_like(z[:, 0]), np.full(len(x), mode))
        if self.imm:
            x, p, w = state
            x, p, ll = correct(x, p, z[:, None], self.rs[mode], True)
            w = np.log(np.maximum(w, 1e-200))+ll
            w = np.exp(w-w.max(1, keepdims=True))
            return x, p, w/w.sum(1, keepdims=True)
        return correct(*state, z, self.rs[mode])[:2]

    def position(self, state, t):
        if self.kind == 3:
            x, times, v, mode = state
            h = t-times[:, 0]
            gaps = np.maximum(1, times[:, :-1]-times[:, 1:])
            vel = (x[:, :-1]-x[:, 1:])/gaps[..., None]
            feat = np.concatenate([vel, v[:, None]], 1)
            return x[:, 0]+(feat*self.model[mode, h, :, None]).sum(1)
        if self.imm:
            x, _, w = state
            return (w[..., None]*x[:, :, 0]).sum(1)
        return state[0][:, 0]

    def pilot(self, pos, last):
        ts = np.arange(last-2*(pos.shape[1]-1), last+1, 2)
        state = self.start(pos[:, 0], ts[0])
        for j, t in enumerate(ts[1:], 1):
            state = self.observe(self.predict(self.predict(state)), pos[:, j:j+1], t, 0)
        for _ in range(-last):
            state = self.predict(state)
        return state


def nonlinear(y, c):
    # Component-wise cubic and cross-axis speed/turn terms, no absolute identity.
    v = np.diff(y[:, -5:], axis=1)/ (c["speed_sd"]/c["scale"])
    a = v[:, -1]-v[:, -2]
    v0 = v[:, -1]
    norm = lambda x: np.minimum(5, np.linalg.norm(x, axis=-1, keepdims=True))
    return np.concatenate([v, np.stack([v0*norm(v0), v0*norm(a), a*norm(a),
                           v0*(a*v0).sum(-1, keepdims=True).clip(-8, 8),
                           a*norm(v0), np.tanh(v0), np.tanh(a)], 1)], 1)


def windows(tracks, rng, n, before, after, pairs=False):
    # A complete evaluation window is required, no motion-dependent length test.
    ids = np.array([i for i, x in enumerate(tracks) if len(x) >= before+after])
    if len(ids) < 2:
        raise ValueError("insufficient tracks")
    ii = rng.integers(len(ids), size=n)
    if pairs:
        ii = np.stack([ii, (ii+rng.integers(1, len(ids), n)) % len(ids)], 1)
    ii = ids[ii]
    length = np.array(list(map(len, tracks)))[ii]
    start = rng.integers(length-before-after+1)
    xx = np.stack([tracks[i][t:t+before+after] for i, t in zip(ii.flat, start.flat)])
    return xx.reshape(*ii.shape, before+after, -1), ii, start


def train_stats(tracks, c, rng):
    """Sufficient statistics for leave-one-person-out ridge regression."""
    n, b = 1600, P
    x, _, _ = windows(tracks, rng, n, b, H+2)
    y = (x+rng.normal(size=x.shape)*c["sigma"])/c["scale"]
    x = x/c["scale"]
    target = x[:, b:b+H+2]-y[:, b:b+1]
    def stats(f):
        a = f.transpose(0, 2, 1).reshape(-1, f.shape[1])
        z = target.transpose(0, 2, 1).reshape(len(a), -1)
        return a.T @ a, a.T @ z
    nl = stats(nonlinear(y[:, :b+1], c))
    gaps = rng.integers(1, 6, (n, 2))
    ix = b-np.cumsum(np.column_stack([np.zeros(n, int), gaps]), axis=1)
    past = y[np.arange(n)[:, None], ix]
    u = -np.diff(past, axis=1)/gaps[..., None]
    ar = []
    for mode in range(3):
        wire = encode(y[:, b], y[:, b]-y[:, b-1], mode, b, 0, c)
        v = decode(wire, c)[-1]
        if mode == 0:
            v = np.zeros_like(y[:, b])
        ar.append(stats(np.concatenate([u, v[:, None]], 1)))
    return [nl, *ar]


def fit(stats, exclude):
    params = []
    for j in range(4):
        a, b = [np.sum([s[j][k] for uid, s in stats.items() if uid != exclude], 0)
                for k in range(2)]
        params.append(np.linalg.solve(a+np.eye(len(a))*np.trace(a)*1e-5, b).T)
    ar = np.stack(params[1:])
    ar[:, 0] = 0
    return params[0][:H], ar
