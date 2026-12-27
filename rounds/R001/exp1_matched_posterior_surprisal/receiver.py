"""Matched-posterior design, inference and probability calibration for EXP-1."""
from itertools import combinations, product

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize
from scipy.special import expit

from backbone import SEED, SIGMAS, S_GRID

LEVELS = [-1., 0., 1., 2.]
ARMS = ('Fidelity-ML', 'Exact-Bayes-MAP', 'Uncalibrated-GenRx', 'Killer-Global-Temp',
        'Killer-Global-2Weight', 'Adaptive-True-CSI', 'Adaptive-Shuffled-CSI')
VIEWS = ('direct', 'fixed', 'adaptive', 'shuffled')
VIEW_OF = ('direct', None, 'fixed', 'fixed', 'fixed', 'adaptive', 'shuffled')
STEPS = 12


def make_pairs(rows, seed):
    rng = np.random.default_rng(seed)
    digit = np.array([row['digit'] for row in rows])
    bins = [rng.permutation(np.flatnonzero(digit == d)).tolist() for d in range(10)]
    repetitions = min(17, min(map(len, bins)) // 9)
    if not repetitions:
        raise ValueError('Need at least 9 distinct images per digit for symmetric pairs')
    pairs = [(bins[a].pop(), bins[b].pop()) for a, b in combinations(range(10), 2)
             for _ in range(repetitions)]
    assert len(set(np.ravel(pairs))) == len(pairs) * 2
    return rng.permutation(pairs)


def design(pairs, rows, z, seed):
    rng = np.random.default_rng(seed)
    grid = np.array(list(product([0, 1], S_GRID, LEVELS, SIGMAS)))
    swap, s, level, sigma = np.tile(grid, (len(pairs), 1)).T
    cluster = np.arange(len(pairs)).repeat(len(grid))
    i = pairs[cluster, swap.astype(int)]
    j = pairs[cluster, 1 - swap.astype(int)]
    ids = np.array([row['mat_index'] for row in rows])
    digits = np.array([row['digit'] for row in rows])
    x = np.where(rng.random(len(i)) < expit(level), 1, -1)
    truth = np.where(x == 1, j, i)
    za, zb = z[i], z[j]
    delta = zb - za
    norm = np.linalg.norm(delta, axis=1, keepdims=True)
    assert norm.min() > 1.e-8
    u = delta / norm
    n = rng.normal(size=delta.shape) * sigma[:, None]
    perp = n - (n * u).sum(1, keepdims=True) * u
    y = (za + zb) / 2 + (sigma**2 * (level + s))[:, None] / norm * u + perp
    llr = (((y - za)**2).sum(1) - ((y - zb)**2).sum(1)) / (2 * sigma**2)
    error = np.abs(llr - s - level).max()
    assert error < 1.e-13, error
    data = dict(pair=cluster, minus_id=ids[i], plus_id=ids[j], minus_digit=digits[i],
                plus_digit=digits[j], S=s, L_star=level, sigma=sigma, X=x,
                shuffled_sigma=rng.permutation(sigma), Lambda=llr,
                delta_norm=norm[:, 0], perp_power=(perp**2).sum(1) / (15 * sigma**2))
    return data, y, truth


def denoise(score, y, ctx, visible=None):
    # VE coordinate v_t = x_t / cos(t), eta = tan(t). The corresponding
    # VP DDIM update in this coordinate is v_next = v_t + (eta_next-eta)*eps.
    sigma = torch.full_like(y[:, :1], SIGMAS[1]) if visible is None else visible
    start = torch.atan(sigma)
    v = y
    for k in range(STEPS, 0, -1):
        t = start * (k / STEPS)
        eta = t.tan()
        xt = t.cos() * v
        eps_u, eps_c = score(torch.cat([xt, xt]), torch.cat([t, t]),
                             torch.cat([torch.zeros_like(ctx), ctx])).chunk(2)
        gamma = 2. if visible is None else 2 * (sigma / SIGMAS[-1]) * (.5 + .5*k/STEPS)
        # epsilon = -eta * score in VE coordinates. Add the AWGN score.
        grad = (y - v) / sigma.square()
        eps = eps_u + gamma * (eps_c - eps_u) - eta * grad
        v = v + ((start * ((k-1) / STEPS)).tan() - eta) * eps
    return v


def receive(nets, y, minus, plus, s, sigma, shuffled):
    """Only Y, binary context and policy-visible noise levels enter inference."""
    reader, _, dec, score = nets
    p = torch.sigmoid(-s)
    ctx = torch.zeros(len(y), 10, device=y.device).scatter_(1, minus, 1-p).scatter_(1, plus, p)
    estimates = [y, denoise(score, y, ctx), denoise(score, y, ctx, sigma),
                 denoise(score, y, ctx, shuffled)]
    for zhat in estimates:
        rgb = dec(zhat)
        logits, features = reader(rgb, True)
        g = logits.gather(1, plus) - logits.gather(1, minus)
        yield g[:, 0], rgb, features


@torch.inference_mode()
def observe(nets, rows, images, pairs, seed):
    reader, enc, _, _ = nets
    z = torch.cat([enc(v) for v in images.split(512)]).double().cpu().numpy()
    assert np.max(np.abs(np.linalg.norm(z, axis=1)-4)) < 2.e-6
    data, y, truth = design(pairs, rows, z, seed)
    features = torch.cat([reader(v, True)[1] for v in images.split(512)])
    blocks = []
    for start in range(0, len(y), 512):
        sl = slice(start, start+512)
        def column(key, dtype=torch.float):
            return torch.as_tensor(data[key][sl, None], dtype=dtype, device='cuda')
        obs = torch.as_tensor(y[sl], dtype=torch.float, device='cuda')
        outputs = receive(nets, obs, column('minus_digit', torch.long),
                          column('plus_digit', torch.long), column('S'),
                          column('sigma'), column('shuffled_sigma'))
        ref = images[truth[sl]]
        values = []
        for g, rgb, feat in outputs:
            psnr = -10 * torch.log10((rgb-ref).square().mean((1, 2, 3)))
            distance = 1 - F.cosine_similarity(feat, features[truth[sl]])
            values.extend([g, psnr, distance])
        blocks.append(torch.stack(values, dim=1))
    out = torch.cat(blocks).double().cpu().numpy()
    for k, view in enumerate(VIEWS):
        for j, field in enumerate(['g', 'psnr', 'feature_distance']):
            data[view + '_' + field] = out[:, 3*k+j]
    return data, y


def fit_calibration(cal):
    s = cal['S']
    target = (cal['X'] == 1).astype(float)

    def fit(g, use_s=True, mask=slice(None)):
        design = np.column_stack([g, s, np.ones_like(g)])[mask]
        if not use_s:
            design = design[:, [0, 2]]
        def objective(w):
            v = design @ w
            return (np.mean(np.logaddexp(0., v) - target[mask] * v),
                    design.T @ (expit(v)-target[mask]) / len(v))
        result = minimize(objective, np.zeros(design.shape[1]), jac=True, method='BFGS',
                          options={'gtol': 1.e-9})
        assert np.linalg.norm(result.jac) < 1.e-7
        w = result.x.tolist()
        if not use_s:
            assert w[0] > 0, 'Nonpositive inverse temperature'
            w.insert(1, 0.)
        return w

    return dict(temp=fit(cal['fixed_g'], False), global2=fit(cal['fixed_g']),
                by_sigma=[fit(cal['adaptive_g'], True, cal['sigma'] == r) for r in SIGMAS])


def predict(data, weights):
    s = data['S']
    def apply(g, w):
        a, b, d = np.asarray(w).T
        return a*g + b*s + d

    def adaptive(view, key):
        tiers = np.searchsorted(SIGMAS, data[key])
        return apply(data[view+'_g'], np.asarray(weights['by_sigma'])[tiers])

    # Analytical endpoints use exact hyperplane values after checking measured
    # LLR. This preserves exact ties for the ROC even at floating-point precision.
    logits = [data['L_star'] + s, data['L_star'], data['fixed_g'],
              apply(data['fixed_g'], weights['temp']), apply(data['fixed_g'], weights['global2']),
              adaptive('adaptive', 'sigma'), adaptive('shuffled', 'shuffled_sigma')]
    for arm, g in zip(ARMS, logits):
        data[arm+'_logit'] = g
        data[arm+'_q'] = expit(g)
