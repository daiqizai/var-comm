"""Train-only causal encoders. No scorer or data access in the receiver."""
import itertools
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression

from edf_features import CFG

LOCAL = 'Local_EOG_Only_0B'
AR = 'Fixed_Continuous_KLT_AR'
MARK = 'Classical_Markov2_CausalEOG'
HS = 'Classical_HSMM_CSIAware'
HF = 'Fixed_HSMM'
TABLE = 'Quantized_Marginal_HorizonTable'
FIX = 'Fixed_Learned_JointPath'
CSI = 'CSIAware_Learned_JointPath'
FAST, SLOW = 'PureFast_F', 'PureSlow_L'
HULL = 'Fixed_ConvexHull_LP'
SHUFFLE, SHIFT = 'Shuffled_CSI_Hint', 'Misaligned_EOG_Control'
FIXED = [FAST, SLOW, AR, MARK, HF, TABLE, FIX]
CLASSICAL = [LOCAL, AR, MARK, HF, HS, TABLE, FAST, SLOW]
ALL = [LOCAL, *FIXED, HS, CSI]
R, J, MIX = 'S_R', 'S_J', 'Mixture'
W = {s: np.array([sum(p for t, p in law if h < t) for h in range(8)])/4
     for s, law in CFG['channels'].items()}
W[MIX] = (W[R]+W[J])/2
EYE = np.eye(5)


def normalize(x):
    return x / x.sum(axis=-1, keepdims=True)


def stats(x):
    return {'mu': x.mean(0), 'sd': x.std(0).clip(1e-6)}


def standard(x, ref):
    return ((x-ref['mu'])/ref['sd']).clip(-6, 6)


def train_logit(x, y):
    model = LogisticRegression(alpha=1/.15, max_iter=600, tol=1e-7).fit(x, y)
    assert np.array_equal(model.classes_, np.arange(5))
    return np.vstack((model.coef_.T, model.intercept_))


def linear(x, beta):
    return x @ beta[:-1] + beta[-1]


def ridge(x, y):
    x = np.column_stack((x, np.ones(len(x))))
    penalty = np.eye(x.shape[1])*12
    penalty[-1, -1] = 0
    return np.linalg.solve(x.T@x+penalty, x.T@y)


def dynamics(segments):
    # The last run is right-censored. Shrink sparse hazards to state exit rates.
    exposure = np.zeros((5, 384))
    exits = np.zeros_like(exposure)
    jumps = (1-EYE)*.25
    triples = np.full((5, 5, 5), .05)
    pairs = np.full((5, 5), .1)
    for _, _, y in segments:
        np.add.at(triples, (y[:-2], y[1:-1], y[2:]), 1)
        np.add.at(pairs, (y[:-1], y[1:]), 1)
        cuts = np.r_[0, np.flatnonzero(np.diff(y))+1, len(y)]
        for a, b in zip(cuts, cuts[1:]):
            k = y[a]
            exposure[k, :b-a] += 1
            if b < len(y):
                exits[k, b-a-1] += 1
                jumps[k, y[b]] += 1
    rate = (exits.sum(1)+1)/(exposure.sum(1)+2)
    hazard = (exits+6*rate[:, None])/(exposure+6)
    hazard[:, -1] = 1
    survival = np.cumprod(np.column_stack((np.ones(5), 1-hazard[:, :-1])), 1)
    return dict(hazard=hazard, duration=survival*hazard, jump=normalize(jumps),
                pairs=pairs/pairs.sum(), markov=normalize(triples+3*normalize(pairs)[None]))


def histories(x, n):
    return np.lib.stride_tricks.sliding_window_view(
        np.pad(x, ((n-1, 0), (0, 0)), mode='edge'), n, axis=0).transpose(0, 2, 1)


def local_features(e):
    return np.concatenate((e, histories(e, 4).mean(1), histories(e, 16).mean(1)), axis=1)


def tx_state(x, b):
    """Filter the EEG sequence once, exclusively left to right."""
    u = standard(x, b['eeg'])
    logp = linear(u, b['emission'])
    instant = softmax(logp, axis=1)
    evidence = (instant/b['prior'])**.65
    joint = np.zeros((5, 384))
    joint[:, 0] = b['prior']
    pair = b['pairs']
    summaries, pairs = [], []
    age = np.arange(384)
    for likelihood in evidence:
        joint *= likelihood[:, None]
        joint /= joint.sum()
        p = joint.sum(1)
        mean = (joint @ age)/p
        risk = (joint*b['hazard']).sum(1)
        spread = np.sqrt(max(0, (joint @ (age**2)).sum()-p@(mean**2)))
        summaries.append(np.r_[p, mean, risk/p, spread])
        joint *= (1-b['hazard'])
        joint[:, 1:] = joint[:, :-1].copy()
        joint[:, 0] = risk @ b['jump']
        pair = pair * likelihood
        pair /= pair.sum()
        pairs.append(pair.ravel())
        pair = (pair[:, :, None]*b['markov']).sum(0)
    summary = np.array(summaries)
    z = u[:, :10]
    smooth = histories(z, 8).mean(1)
    history = {key: histories(arr, 16).reshape(len(z), -1)
               for key, arr in [('full', z), ('fast', z-smooth), ('slow', smooth)]}
    # The slow classifier uses delayed pooled EEG evidence and dwell statistics.
    lag = histories(instant, 16)[:, :-3].mean(1)
    slow = np.column_stack((lag, np.log1p(summary[:, 5:10]), summary[:, 10:15], smooth))
    predictors = np.column_stack((u, histories(u, 4).mean(1), instant, summary[:, :5], slow))
    return dict(summary=summary, pair=np.array(pairs), instant=instant, slowX=slow,
                predictors=predictors, **history)


def fit_basis(x):
    val, vec = np.linalg.eigh(np.cov(x.T))
    vec = vec[:, :-57:-1]
    vec *= np.sign(vec[np.abs(vec).argmax(0), np.arange(56)])
    return dict(mu=x.mean(0), transform=vec/np.sqrt(val[:-57:-1].clip(1e-6)))


def coefficients(tx, b):
    return {k: (tx[k]-a['mu'])@a['transform'] for k, a in b['basis'].items()}


def fit_path(x, y, z, w, rank):
    """Weighted mixture of product paths with shared categorical and EEG heads."""
    rng = np.random.default_rng(CFG['seed'])
    # Initialize components with observed paths, stratified by initial stage.
    ix = [rng.choice(np.where(y[:, 0] == k % 5)[0]) for k in range(rank)]
    responsibility = softmax(12*((y[:, None] == y[ix]) @ w), axis=1)
    truth = EYE[y]
    for _ in range(CFG['path_iterations']):
        count = responsibility.sum(0)
        prob = normalize(np.einsum('nk,nhc->khc', responsibility, truth)+.2)
        center = (responsibility.T@z.reshape(len(z), -1)/(count[:, None]+1e-9)).reshape(rank, 8, 10)
        ll = np.einsum('nhc,khc,h->nk', truth, np.log(prob), w)
        ll += .035*(2*np.einsum('nhd,khd,h->nk', z, center, w)
                    - np.einsum('khd,khd,h->k', center, center, w))
        responsibility = softmax(np.log(count+.5)+8*ll, axis=1)
    # Soft-label multinomial regression predicts mixture weights from EEG only.
    x = np.column_stack((x, np.ones(len(x))))
    def objective(v):
        a = softmax(x@v.reshape(x.shape[1], rank), axis=1)
        loss = -(responsibility*np.log(a+1e-100)).sum()+2*v@v
        return loss, (x.T@(a-responsibility)).ravel()+4*v
    sol = minimize(objective, np.zeros(x.shape[1]*rank), jac=True, method='L-BFGS-B',
                   options=dict(maxiter=500))
    assert sol.success, sol.message
    return dict(gate=sol.x.reshape(x.shape[1], rank), prob=prob, center=center)


def fit(train):
    segments = [s for r in train for s in r['segments']]
    x, e, y = map(np.concatenate, zip(*segments))
    b = dict(eeg=stats(x), eog=stats(e), prior=normalize(np.bincount(y)),
             **dynamics(segments))
    b['transition'] = normalize(b['pairs'])
    b['emission'] = train_logit(standard(x, b['eeg']), y)
    b['eye'] = train_logit(standard(e, b['eog']), y)
    local = np.concatenate([local_features(standard(s[1], b['eog'])) for s in segments])
    b['local'] = train_logit(local, y)
    b['local_z'] = ridge(local, x[:, :10])
    rows = []
    for xx, ee, yy in segments:
        if len(yy) < 24:
            continue
        t = np.arange(16, len(yy)-7)
        at = t[:, None]+np.arange(8)
        tx = tx_state(xx, b)
        rows.append(dict(**{k: v[t] for k, v in tx.items()}, y=yy[at], z=xx[at, :10],
                         eye=local_features(standard(ee, b['eog']))[at]))
    d = {k: np.concatenate([row[k] for row in rows]) for k in rows[0]}
    b['basis'] = {k: fit_basis(d[k]) for k in ('full', 'fast', 'slow')}
    b['slow'] = train_logit(d['slowX'], d['y'][:, 0])
    b['table'] = np.stack([train_logit(d['predictors'], a) for a in d['y'].T])
    b['paths'] = {}
    z = (d['z']-b['eeg']['mu'][:10])/b['eeg']['sd'][:10]
    for size, rank in CFG['path_rank'].items():
        for key, w in W.items():
            b['paths'][size+key] = fit_path(d['predictors'], d['y'], z, w, rank)
    # Vector quantizer for the 8-byte marginal table.
    b['simplex'] = np.array([i for i in itertools.product(range(7), repeat=5)
                             if sum(i) == 6])/6
    b['regression'] = {}
    b['modes'] = {}
    return b, d


def quantize(a):
    return np.rint(32*a).clip(-127, 127).astype('i1')


def fit_regressions(b, d, layouts):
    codes = {k: quantize(v)/32. for k, v in coefficients(d, b).items()}
    for a in layouts:
        key = a['reg']
        if key in b['regression']:
            continue
        f, s = a['fast'], a['slow']
        c = (codes['full'][:, :f] if a['full'] else
             np.column_stack((codes['fast'][:, :f], codes['slow'][:, :s])))
        # Direct multihorizon autoregression, with a causal EOG correction.
        design = [np.column_stack((c, d['eye'][:, h])) for h in range(8)]
        reg = dict(z=np.stack([ridge(v, d['z'][:, h]) for h, v in enumerate(design)]))
        if a['method'] == AR:
            reg['stage'] = np.stack([train_logit(v, d['y'][:, h]) for h, v in enumerate(design)])
        b['regression'][key] = reg
