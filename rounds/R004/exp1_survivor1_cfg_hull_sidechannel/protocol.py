"""R004-EXP1 input boundary, design and frozen inference."""
import os
import sys
import hashlib
import json
from itertools import combinations, product
from pathlib import Path

import numpy as np
from scipy.special import expit

DEV = '8e8efa7e2e61f2b834732e4df8a20bb53a69e204d0d5c371a127e9df6663dd9b'
CK = 'fe98b15e2182840550b915772608795fab9b837e0f32412cca655ec4edede53a'
REF = '5c118ba073738566d3df616b7929caf43360d36b6fd69f02e61a2ad091a00cef'
SEED = 41704
S = [0., 1.2, 2.4, 3.6]
SIG = [.65, 1.05, 1.55]
GRID = np.array(list(product(range(2), S, [-1., 0., 1., 2.], SIG)))
DIRECT, WIENER = 'Direct_Y', 'Wiener_Sharpen_0NFE'
CFG = {f'CFG_gamma{g}': g for g in [0, .5, 1, 1.5, 2]}
G0, G2 = 'CFG_gamma0', 'CFG_gamma2'
PROJ = 'Stepwise_Proj'
LEGACY = 'R001_fixed_sigma_gamma2'
GEN = [*CFG, 'VarMatched_gamma1', 'VarMatched_gamma0', PROJ]
ARMS = [DIRECT, WIENER, *GEN]
KAPPAS = [0., .25, .5, 1.]
TAUS = [.25, 1., 4.]


def cost(name):
    if name in (DIRECT, WIENER):
        return 0, 0
    return 12, 24 if name == LEGACY or CFG.get(name, 1) not in (0, 1) else 12


def check_path(value, confirm=False):
    p = Path(value)
    if not confirm and ('holdout_locked' in str(p) or 'holdout_locked' in str(p.resolve())):
        raise ValueError('Locked input denied')
    return p


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False,
                               default=lambda x: x.tolist()) + '\n')


def make_pairs(rows):
    rng = np.random.default_rng(SEED)
    d = np.array([r['digit'] for r in rows])
    bins = [rng.permutation(np.flatnonzero(d == i)).tolist() for i in range(10)]
    reps = min(map(len, bins)) // 9
    pairs = rng.permutation([(bins[a].pop(), bins[b].pop())
                             for a, b in combinations(range(10), 2) for _ in range(reps)])
    assert reps and len(np.unique(pairs)) == pairs.size
    return pairs


def channel(rng, n, c):
    if not c:
        return np.ones((n, 16)), np.full(n, -1)
    h = np.sqrt(rng.exponential(size=(n, 8)))
    start = rng.integers(8, size=n)
    h[np.arange(n)[:, None], (start[:, None] + [0, 1]) % 8] = 0
    return h.repeat(2, axis=1), start


def matched(src, c, seed):
    rng = np.random.default_rng(seed)
    pairs = src['pairs']
    cluster = np.arange(len(pairs)).repeat(len(GRID))
    swap, s, level, sig = np.tile(GRID, (len(pairs), 1)).T
    a = pairs[cluster, swap.astype(int)]
    b = pairs[cluster, 1-swap.astype(int)]
    rare = rng.random(len(s)) < expit(level)
    h, burst = channel(rng, len(s), c)
    za, zb = h * src['z'][a], h * src['z'][b]
    d = (zb - za) / sig[:, None]
    norm = np.linalg.norm(d, axis=1)
    ok = norm > 1.e-4
    # Fail closed on unsupported incomplete grids, never manufacture evidence.
    print('identifiable', ok.mean(), flush=True)
    if not ok.all():
        raise ValueError('Incomplete grid, need stratified inference')
    u = d / norm[:, None]
    noise = rng.standard_normal(d.shape)
    perp = noise - (noise*u).sum(1, keepdims=True)*u
    y = (za+zb)/2 + sig[:, None]*(perp + ((level+s)/norm)[:, None]*u)
    llr = ((y-(za+zb)/2)*d).sum(1)/sig
    assert np.max(abs(llr-level-s)) < 1.e-11
    return dict(pair=cluster, minus=src['digit'][a], plus=src['digit'][b],
                truth=np.where(rare, b, a), X=np.where(rare, 1, -1), S=s, L=level,
                sigma=sig, H=h, burst=burst, Y=y, Lambda=llr, norm=norm,
                coin=rng.random(len(s)))


def restore(ck):
    global torch, F, original
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '3':
        raise RuntimeError('Requires CUDA_VISIBLE_DEVICES=3')
    import torch
    import torch.nn.functional as F
    ref = Path(__file__).resolve().parents[2] / 'R001' / 'exp1_matched_posterior_surprisal'
    assert digest(ref/'receiver.py') == REF and digest(ck/'backbone.pt') == CK
    sys.path.insert(0, str(ref))
    import backbone
    import receiver as original
    assert original.STEPS == 12
    backbone.configure()
    torch.backends.cudnn.deterministic = True
    nets, state = backbone.restore(ck)
    for m in nets:
        assert not m.training and all(not p.requires_grad for p in m.parameters())
    for m in nets[:3]:
        m.to(memory_format=torch.channels_last)
    return nets, state


def gpu(a, integer=False):
    return torch.as_tensor(a, dtype=torch.long if integer else torch.float, device='cuda')


def cpu(a):
    return a.detach().cpu().numpy().astype(np.float64)


def source(nets, rows, images, pre, invert=False):
    pairs = make_pairs(rows)
    if pre:
        pairs = pairs[:32]
        idx, remap = np.unique(pairs, return_inverse=True)
        pairs = remap.reshape(-1, 2)
        images = images[idx]
        rows = [rows[i] for i in idx]
    if invert:
        images = 1-images
    reader, enc, dec, _ = nets
    blocks = []
    for x in images.split(512):
        x = x.contiguous(memory_format=torch.channels_last)
        z = enc(x)
        logits, features = reader(x, True)
        blocks.append((z, logits, features, reader(dec(z))))
    z, clean, feat, codec = [torch.cat(v) for v in zip(*blocks)]
    assert abs(cpu(z.norm(dim=1))-4).max() < 2.e-6
    return dict(digit=np.array([r['digit'] for r in rows]), pairs=pairs,
                ids=np.array([r.get('mat_index', r.get('mnist_index')) for r in rows]),
                z=cpu(z), clean=cpu(clean), codec=cpu(codec), features=feat)


def sample(score, y, h, sigma, ctx, arm, tau=None):
    if arm == LEGACY:
        return original.denoise(score, y, ctx)
    g = CFG.get(arm, 0 if arm.endswith('gamma0') else 1)
    start = sigma.atan()
    v = y
    calls = 0
    for k in range(12, 0, -1):
        t = start*(k/12)
        eta = t.tan()
        xt = t.cos()*v
        if g in (0, 1):
            eps = score(xt, t, ctx if g else torch.zeros_like(ctx))
            calls += 1
        else:
            eu, ec = score(torch.cat([xt, xt]), torch.cat([t, t]),
                           torch.cat([torch.zeros_like(ctx), ctx])).chunk(2)
            eps = eu + g*(ec-eu)
            calls += 2
        dt = (start*((k-1)/12)).tan()-eta
        if arm == PROJ:
            pred = v + dt*eps
            w = -tau*dt*eta/sigma.square()
            v = (pred+w*h*y)/(1+w*h.square())
        else:
            var = sigma.square()
            if arm.startswith('VarMatched'):
                var = var + (eta*h).square()
            grad = h*(y-h*v)/var
            v = v + dt*(eps-eta*grad)
    assert cost(arm) == (12, calls)
    return v


def measure(nets, src, data, arm, params, latent=None):
    reader, _, dec, score = nets
    result = []
    for start in range(0, len(data['S']), 1024):
        sl = slice(start, start+1024)
        y, h = [gpu(data[k][sl]) for k in ('Y','H')]
        a, b = [gpu(data[k][sl, None], True) for k in ('minus', 'plus')]
        sig = gpu(data['sigma'][sl, None])
        p = torch.sigmoid(-gpu(data['S'][sl, None]))
        ctx = torch.zeros(len(y), 10, device='cuda').scatter_(1,a,1-p).scatter_(1,b,p)
        if latent is not None:
            v = gpu(latent[sl])
        elif arm == DIRECT:
            v = y
        elif arm == WIENER:
            cov = gpu(params['cov'])
            ch = cov*h[:,None,:]
            reg = h[:,:,None]*ch + torch.diag_embed(sig.square().expand_as(h))
            v = (ch @ torch.linalg.solve(reg, y[:,:,None])).squeeze(-1)
            if params['sphere']:
                v = 4*F.normalize(v, dim=1)
        else:
            v = sample(score, y, h, sig, ctx, arm, params.get('tau'))
        rgb = dec(v)
        if arm == WIENER and params['kappa']:
            blur = F.avg_pool2d(rgb, 3, 1, 1, count_include_pad=False)
            rgb = (rgb + params['kappa']*(rgb-blur)).clamp(0, 1)
        logits, feat = reader(rgb, True)
        gap = logits.gather(1,b)-logits.gather(1,a)
        dist = 1-F.cosine_similarity(feat, src['features'][gpu(data['truth'][sl], True)])
        result.append(torch.cat([gap, dist[:,None], logits], dim=1))
    out = cpu(torch.cat(result))
    assert np.isfinite(out).all()
    return out
