#!/usr/bin/env python3
"""R1-P6. CPU-only exact binary-list inference, with separate annotated-truth risk."""
import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CACHE = Path('$SEMCOM_CACHE_DIR')
DATA = CACHE / 'external_datasets' / 'cord_v2'
os.environ.update(TMPDIR=str(CACHE / 'tmp'), CUDA_VISIBLE_DEVICES='',
                  OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1')
import numpy as np

GRID = np.array([0., .02, .05, .08, .12, .16, .20, .25, .30])
BETAS = np.array([0., .25, .5, 1., 1.5, 2., 3., 4., 6., 8., 12.])
POL = ['No-Verification', 'Max-Marginal-Uncertainty', 'Fixed-Channel-Indep-VoI',
       'Shuffled-Channel-e', 'Channel-Aware-VoI', 'Equal-Bit-Forward-FEC']
SEED = 60427
REPS = 4096
FILES = {}
CHECK = Counter()
EXAMPLES = defaultdict(list)


def read_split(name):
    path = DATA / (name + '_structured.json')
    raw = path.read_bytes()
    docs = json.loads(raw)
    FILES[name] = dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest(), n=len(docs))
    return docs


def amount(raw):
    """Signed integer hundredths. A three-digit final group denotes thousands."""
    s = re.sub(r'(?i)rp\.?|\s|:', '', str(raw))
    if not re.fullmatch(r'[+-]?\d+(?:[.,]\d+)*', s):
        return None
    parts = re.split('[.,]', s.lstrip('+-'))
    frac = parts.pop().ljust(2, '0') if len(parts) > 1 and len(parts[-1]) <= 2 else '00'
    if any(len(p) != 3 for p in parts[1:]):
        return None
    return (-1 if s.startswith('-') else 1) * int(''.join(parts) + frac)


def extract(doc):
    gt = doc['ground_truth']
    p = gt['gt_parse']
    heights = defaultdict(list)
    for line in gt['valid_line']:
        for w in line['words']:
            if not w['is_key'] and re.search(r'\d', w['text']):
                ys = [w['quad']['y'+str(i)] for i in range(1, 5)]
                heights[line['category'], amount(w['text'])].append(max(ys)-min(ys))
    names, vals, sizes, lengths = [], [], [], []
    def add(key, cat, raw):
        v = amount(raw)
        if v is None:
            if raw is not None:
                CHECK['rejected_non_amounts'] += 1
            return
        h = heights[cat, v]
        names.append(key)
        vals.append(abs(v) if key in ('discount', 'change') else v)
        sizes.append(h.pop(0) if h else 0)
        lengths.append(len(re.findall(r'\d', str(raw))))
    menu = p.get('menu', [])
    for k, item in enumerate(menu if isinstance(menu, list) else [menu]):
        add(f'menu[{k}].price', 'menu.price', item.get('price'))
    for group, keys in [('sub_total', ['subtotal_price', 'tax_price', 'service_price', 'discount_price']),
                        ('total', ['total_price', 'cashprice', 'changeprice'])]:
        for key in keys:
            add(key.replace('_price', '').replace('price', ''), group+'.'+key,
                p.get(group, {}).get(key))
    return names, np.array(vals, dtype=int), np.array(sizes), np.array(lengths)


def factors(names, x):
    """Only field presence determines graph structure. No ground-truth edge filtering."""
    values = dict(zip(names, x.T))
    menu = [k for k in names if k.startswith('menu')]
    nodes, exact, loose = {}, [], []
    def add(label, keys, alternatives):
        nodes[label] = [names.index(k) for k in keys if k in names]
        exact.append(np.logical_and.reduce([a != b for a, b in alternatives]))
        loose.append(np.logical_and.reduce([100*abs(a-b) > np.maximum(abs(b), 1)
                                            for a, b in alternatives]))
    targets = [k for k in ('subtotal', 'total') if k in names]
    if menu and targets:
        s = sum(values[k] for k in menu)
        add('menu', menu + targets, [(s, values[k]) for k in targets])
    if 'subtotal' in names and 'total' in names:
        net = values['subtotal'] + values.get('tax', 0) + values.get('service', 0) - values.get('discount', 0)
        add('net', ['subtotal', 'tax', 'service', 'discount', 'total'], [(net, values['total'])])
    if all(k in names for k in ('cash', 'total', 'change')):
        add('cash', ['cash', 'total', 'change'], [(values['cash']-values['total'], values['change'])])
    return nodes, np.array(exact, bool).reshape(len(nodes), len(x)), np.array(loose, bool).reshape(len(nodes), len(x))


@lru_cache(None)
def binary(m):
    return ((np.arange(2**m)[:, None] >> np.arange(m)) & 1).astype(np.int64)


def distractor(v, rng):
    unit = 100 if v % 100 == 0 else 1
    s = str(abs(int(v)) // unit)
    sign = -1 if v < 0 else 1
    if v and rng.random() < .15:
        return v // 10 if v % (10*unit) == 0 and rng.random() < .5 else v * 10
    pos = rng.integers(len(s))
    digit = rng.choice(list(['86','7','7','8','9','6','50','12','039','84'][int(s[pos])]))
    return sign * int(s[:pos] + digit + s[pos+1:]) * unit


def prepare(idx, fields, split, replicate=0):
    names, v, h, lengths = fields
    m = len(names)
    if not 3 <= m <= 12:
        return None
    entropy = [SEED, idx, {'validation': 0, 'train200': 1, 'test': 2}[split]]
    rng = np.random.default_rng(entropy + ([replicate] if replicate else []))
    alt = np.array([distractor(a, rng) for a in v])
    assert np.all(alt != v)
    # Simulated per-character read error with relative text height and lognormal blur.
    median = np.median(h[h > 0]) if np.any(h > 0) else 1.
    scale = median / np.where(h > 0, h, median)
    char = np.clip(.04 * scale * np.exp(rng.normal(0, .65, m)), .005, .18)
    q = np.clip(1 - (1-char)**lengths, .02, .46)
    wrong = (rng.random(m) < q).astype(int)
    pairs = np.sort(np.stack([v, alt], axis=1), axis=1)
    truth = (v == pairs[:, 1]).astype(int)
    states = binary(m)
    x = pairs[np.arange(m), states]
    nodes, exact, loose = factors(names, x)
    ti = int(truth @ (1 << np.arange(m)))
    good = ~loose[:, ti]
    cohort = 'A' if good.any() else 'B'
    degree = np.zeros(m, int)
    for edge in nodes.values():
        degree[edge] += 1
    hub = max(range(m), key=lambda j: (degree[j], names[j]=='total', names[j]=='subtotal', -j))
    data = dict(idx=idx, names=names, m=m, pairs=pairs, truth=truth, ti=ti, nodes=nodes,
                hard=exact.sum(0), soft=loose.sum(0), hub=hub, cohort=cohort, q=q, wrong=wrong,
                heights=h, shuffle=rng.permutation(len(GRID)), strict=bool(exact[:, ti].any()),
                mismatch=bool(loose[:, ti].any()), failed=[k for k, f in zip(nodes, exact[:, ti]) if f])
    return observe(data)


def observe(d):
    top = d['truth'] ^ d['wrong']
    ll = np.log(np.where(binary(d['m']) == top, 1-d['q'], d['q'])).sum(1)
    return dict(d, top=top, ll=ll)


def broken(d):
    if d['cohort'] != 'A':
        return None
    # Toggle one true candidate with common observation noise. Require actual new violation.
    for i in [d['hub']] + [j for j in range(d['m']) if j != d['hub']]:
        ti = d['ti'] ^ (1 << i)
        if d['soft'][ti] > d['soft'][d['ti']]:
            truth = d['truth'].copy()
            truth[i] ^= 1
            return observe(dict(d, ti=ti, truth=truth, changed=d['names'][i]))
    return None


def fit(docs):
    loss = np.zeros(len(BETAS))
    for d in docs:
        z = d['ll'][None, :] - BETAS[:, None]*d['soft']
        loss += np.logaddexp.reduce(z, axis=1) - z[:, d['ti']]
    # Smoothed empirical log-odds of satisfying one identity. The conditional
    # log-loss grid is reported separately to diagnose overly rigid calibration.
    n = sum(len(d['nodes']) for d in docs)
    bad = sum(d['soft'][d['ti']] for d in docs)
    return max(0., math.log((n-bad+.5)/(bad+.5))), (loss/len(docs)).tolist()


def posterior(d, hard, beta):
    fallback = hard and d['hard'].min() > 0
    z = d['ll'] - (0 if hard else beta*d['soft'])
    if hard and not fallback:
        z = np.where(d['hard'] == 0, z, -np.inf)
    p = np.exp(z-z.max())
    p /= p.sum()
    CHECK['max_normalization_error'] = max(CHECK['max_normalization_error'], abs(p.sum()-1))
    return p, fallback


@lru_cache(None)
def parity(m):
    """Shortened systematic Hamming-style parity with non-unit, distinct columns."""
    b = (m-1).bit_length()+1
    columns = sorted([i for i in range(1, 2**b) if i & (i-1)],
                     key=lambda i: (-i.bit_count(), i))[:m]
    assert len(columns) == m
    code = (binary(m) @ binary(b)[columns]) % 2
    syndrome = code @ (1 << np.arange(b))
    dist = (binary(b)[:, None] != binary(b)[None, :]).sum(2)
    return b, syndrome, dist


def channel(k, dist):
    return GRID[:, None, None]**dist * (1-GRID[:, None, None])**(k-dist)


def decode(mass, ones, default):
    # mass[e,y], ones[e,y,j] are unnormalized joint probabilities.
    decision = (2*ones > mass[..., None]).astype(int)
    decision[mass == 0] = default
    return decision


def verify_risk(risk, direct):
    CHECK['max_recompute_error'] = max(CHECK['max_recompute_error'], float(np.max(abs(risk-direct))))


def queries(p, s, base, recompute=True):
    # Pairwise sufficient statistics for all Hamming risks, all channels.
    marg = p @ s
    both = s.T @ (p[:, None]*s)
    w = GRID[:, None]
    pos = w+(1-2*w)*marg
    neg = w+(1-2*w)*(p @ (1-s))
    joint = w[:, :, None]*marg + (1-2*w[:, :, None])*both
    other = w[:, :, None]*marg + (1-2*w[:, :, None])*((1-s).T @ (p[:, None]*s))
    mass = np.stack([neg, pos], axis=2)
    ones = np.stack([other, joint], axis=2)
    actions = decode(mass, ones, base)
    # A hard model can give zero support to a noiseless, contradictory response.
    for g, i, y in np.argwhere(mass == 0):
        actions[g, i, y] = base
        actions[g, i, y, i] = y
    risk = np.minimum(ones, mass[..., None]-ones).sum((2, 3))
    if not recompute:
        return risk, actions
    # Recompute from full state weights independently of pairwise formula.
    for i in range(s.shape[1]):
        likelihood = channel(1, np.array([[0, 1], [1, 0]]))[:, s[:, i], :]
        weighted = likelihood.transpose(0, 2, 1) * p
        CHECK['max_normalization_error'] = max(CHECK['max_normalization_error'],
                                               abs(weighted.sum((1, 2))-1).max())
        one = weighted @ s
        zero = weighted @ (1-s)
        verify_risk(risk[:, i], np.where(actions[:, i], zero, one).sum((1, 2)))
    return risk, actions


def forward(p, s, base, ll):
    m = s.shape[1]
    b, syn, dist = parity(m)
    W = channel(b, dist)
    bins = np.bincount(syn, weights=p, minlength=2**b)
    bits = np.stack([np.bincount(syn, weights=p*f, minlength=2**b) for f in s.T], axis=1)
    mass, ones = bins @ W, W.transpose(0, 2, 1) @ bits
    act = decode(mass, ones, base)
    # Off support at e=0, enforce received parity with fewest changes to base.
    for word in np.flatnonzero(mass[0] == 0):
        matches = np.flatnonzero(syn == word)
        if len(matches):
            dist_to_base = (s[matches] != base).sum(1)
            nearest = matches[dist_to_base == dist_to_base.min()]
            act[0, word] = s[nearest[ll[nearest].argmax()]]
    CHECK['max_normalization_error'] = max(CHECK['max_normalization_error'], abs(mass.sum(1)-1).max())
    risk = np.minimum(ones, mass[..., None]-ones).sum((1, 2))
    for g in range(len(GRID)):
        weighted = W[g, syn].T * p
        verify_risk(risk[g], np.where(act[g], weighted @ (1-s), weighted @ s).sum())
    return risk, act, W


def update_errors(actions, true, base, query, e, nodes, local=False):
    """Probability of introducing >=1 error in another connected field."""
    connected = {query}
    for _ in range(len(nodes)):
        for edge in nodes.values():
            if connected.intersection(edge):
                connected.update(edge)
    connected.discard(query)
    a = actions.copy()
    if local:
        a[:, np.arange(len(base)) != query] = base[np.arange(len(base)) != query]
    weights = np.array([1-e, e]) if true[query] == 0 else np.array([e, 1-e])
    new = (a != true) & (base == true) & np.isin(np.arange(len(true)), list(connected))
    return (float(weights @ new.any(1)), float(weights @ new.sum(1)),
            float(weights @ (a != true).sum(1)), new, weights)


def mc(d, p, base, selected, acts, fec):
    """10 independent streams. First draw also retained as literal ten-shot check."""
    m, ti = d['m'], d['ti']
    b, syn, _ = parity(m)
    s = binary(m)
    masks = 1 << np.arange(m)
    pop = s.sum(1)
    u = np.stack([np.random.default_rng([SEED, 771, d['idx'], k]).random((REPS, b+1))
                  for k in range(10)])
    obs = np.searchsorted(p.cumsum(), u[:, :, 0].ravel()).clip(max=len(p)-1)
    uniforms = u[:, :, 1:].reshape(-1, b)
    # Parallel draws from the receiver posterior and at fixed annotated truth.
    out = np.zeros((len(GRID), len(POL), 4))
    def store(g, policy, post, real):
        out[g, policy] = [post.mean(), real.mean(), post[::REPS].mean(), real[::REPS].mean()]
    for g, e in enumerate(GRID):
        flip = uniforms < e
        noise = flip @ (1 << np.arange(b))
        base_id = base @ masks
        store(g, 0, pop[obs ^ base_id], np.full(len(obs), pop[ti ^ base_id]))
        for i in set(selected[g]):
            decisions = acts[g, i] @ masks
            pred = decisions[s[obs, i] ^ flip[:, 0]]
            real_dec = decisions[s[ti, i] ^ flip[:, 0]]
            for j, q in enumerate(selected[g], 1):
                if q == i:
                    store(g, j, pop[obs ^ pred], pop[ti ^ real_dec])
        decisions = fec[g] @ masks
        store(g, 5, pop[obs ^ decisions[syn[obs] ^ noise]], pop[ti ^ decisions[syn[ti] ^ noise]])
    return out


def best(arr):
    return (arr <= arr.min(axis=-1, keepdims=True)+1e-12).argmax(axis=-1)


def measure(d, model, beta, arm, fold):
    m = d['m']
    truth, ti, names = d['truth'], d['ti'], d['names']
    s = binary(m)
    p, fallback = posterior(d, model == 'hard', beta)
    marg = p @ s
    base = (marg > .5).astype(int)
    r0 = np.minimum(marg, 1-marg).sum()
    verify_risk(r0, p @ (s != base).sum(1))
    risks, acts = queries(p, s, base)
    f_risk, fec, W = forward(p, s, base, d['ll'])
    b, syn, _ = parity(m)
    mu = int(best(np.abs(marg-.5)))
    aware = best(risks)
    fixed = int(aware[0])
    selected = np.column_stack([np.full(len(GRID), mu), np.full(len(GRID), fixed),
                                aware[d['shuffle']], aware])
    result = mc(d, p, base, selected, acts, fec)
    gain = risks[:, fixed] - risks[np.arange(len(GRID)), aware]
    switches = (aware != fixed) & (gain > .01) & (GRID <= .25)
    reversal = bool(switches.any())
    tied = np.flatnonzero(risks[0] <= risks[0, fixed]+1e-12)
    alt_fixed = int(tied[best(np.abs(marg[tied]-.5))])
    strict = bool(reversal and len(tied) == 1)
    new_winner = bool(np.any((risks[:, tied].min(1)-risks.min(1) > .01) & (GRID <= .25)))
    if reversal:
        g = int(np.argmax(np.where(switches, gain, -1)))
        EXAMPLES[model, arm, 'switch'].append(dict(
            idx=d['idx'], e=float(GRID[g]), gain=float(gain[g]), fixed=names[fixed],
            aware=names[aware[g]], r_fixed=float(risks[g, fixed]), r_aware=float(risks[g, aware[g]]),
            voi0=[float(r0-risks[0, j]) for j in (fixed, aware[g])]))
    def values(a):
        return (d['pairs'][np.arange(m), a] / 100).tolist()
    rows = []
    for g, e in enumerate(GRID):
        qs = selected[g]
        post = [r0, *risks[g, qs], f_risk[g]]
        real = [float((base != truth).sum())]
        row = dict(receipt=d['idx'], fold=fold, model=model, arm=arm, cohort=d['cohort'],
                   partition='B-counterfactual' if arm=='break' else d['cohort'],
                   unique_initial_reversal=strict, beats_all_initial_optima=new_winner, zero_noise_optima=len(tied),
                   fixed_mu_tiebreak=float(risks[g, alt_fixed]),
                   M=m, e=float(e), shuffled_e=float(GRID[d['shuffle'][g]]),
                   beta='inf' if model == 'hard' else beta, hard_fallback=fallback,
                   natural_strict_mismatch=d['strict'], natural_mismatch_1pct=d['mismatch'],
                   natural_failed_exact='|'.join(d['failed']), changed=d.get('changed', ''),
                   reverse_bits=b-1, reply_bits=1, fec_forward_bits=b, fec_reverse_bits=0,
                   no_verification_bits=0, reversal=reversal, consequential_here=bool(switches[g]),
                   gain=float(gain[g]), hub=names[d['hub']], fields=json.dumps(names),
                   truth=json.dumps(values(truth)), top1=json.dumps(values(d['top'])),
                   runner_up=json.dumps(values(1-d['top'])), initial_decode=json.dumps(values(base)),
                   initial_crossover=json.dumps(d['q'].tolist()), box_heights=json.dumps(d['heights'].tolist()),
                   marginal_high=json.dumps(marg.tolist()), voi=json.dumps((r0-risks[g]).tolist()))
        for key, i in zip(POL[1:5], qs):
            row[key+'_query'] = names[i]
            real.append(update_errors(acts[g, i], truth, base, i, e, d['nodes'])[2])
        real.append(float(W[g, syn[ti]] @ (fec[g] != truth).sum(1)))
        # Independent oracle-free decoding audit. Truth is used only for scoring.
        for j, i in enumerate(qs, 1):
            loss_correct, loss_flip = (acts[g, i, truth[i] ^ np.arange(2)] != truth).sum(1)
            verify_risk(real[j], (1-e)*loss_correct + e*loss_flip)
        err_patterns = binary(b)
        wt = err_patterns.sum(1)
        verify_risk(real[-1], (e**wt * (1-e)**(b-wt)) @
                    (fec[g, syn[ti] ^ np.arange(2**b)] != truth).sum(1))
        row['truth_gain'] = real[2]-real[4]
        for j, policy in enumerate(POL):
            row[policy] = float(post[j])
            row[policy+'_truth'] = real[j]
            for k, suffix in enumerate(['_mc', '_truth_mc', '_mc10', '_truth_mc10']):
                row[policy+suffix] = float(result[g, j, k])
        for label, i in [('hub', d['hub']), ('uncertain', mu), ('local_hub', d['hub']), ('aware', aware[g])]:
            prob, count, errors, new, weight = update_errors(
                acts[g, i], truth, base, i, e, d['nodes'], label=='local_hub')
            row[label+'_propagation'] = prob
            row[label+'_new_errors'] = count
            row[label+'_residual'] = errors
            if label == 'hub' and prob > 0 and (arm == 'break' or d['strict']):
                y = int(np.argmax(weight*new.any(1)))
                j = int(np.flatnonzero(new[y])[0])
                EXAMPLES[model, arm, 'harm'].append(dict(
                    idx=d['idx'], e=float(e), prob=prob, hub=names[i], received=float(d['pairs'][i, y]/100),
                    actual=float(values(truth)[i]), affected=names[j], before=values(base)[j],
                    after=values(acts[g, i, y])[j], changed=d.get('changed', '')))
        rows.append(row)
    return rows


def allocate(docs):
    strata = defaultdict(list)
    for d in docs:
        strata[d['cohort'], d['strict'], d['m'] >= 6].append(d)
    rng = np.random.default_rng(SEED)
    folds = [[] for _ in range(5)]
    n = 0
    for group in strata.values():
        rng.shuffle(group)
        for d in group:
            folds[n % 5].append(d)
            n += 1
    return folds


def ci(x):
    return np.percentile(x, [2.5, 97.5], axis=0).tolist()


def compare(a, indices):
    """a is document x channel x policy. Ratio of paired means, never mean of ratios."""
    avg = a.mean(0)
    boot = a[indices].mean(1)
    def relative(x):
        fixed, aware = x[..., 2], x[..., 4]
        return 100*np.divide(fixed-aware, fixed, out=np.zeros_like(fixed), where=fixed>0)
    return dict(means=avg.tolist(), mean_ci95=ci(boot),
                baseline_minus_aware=(avg-avg[..., 4:5]).tolist(),
                baseline_minus_aware_ci95=ci(boot-boot[..., 4:5]),
                relative_pct=relative(avg).tolist(), relative_ci95=ci(relative(boot)),
                fixed_minus_aware=(avg[..., 2]-avg[..., 4]).tolist(),
                difference_ci95=ci(boot[..., 2]-boot[..., 4]))


def interval(a):
    x = GRID[2:8]
    return np.trapezoid(a[:, 2:8], x, axis=1)/(x[-1]-x[0])


def matrix(group, keys):
    return np.array([[[row[k] for k in keys] for row in doc] for doc in group])


def summarize(group):
    n = len(group)
    rng = np.random.default_rng(SEED+10)
    ix = rng.integers(n, size=(2000, n))
    rev = np.array([doc[0]['reversal'] for doc in group])
    out = dict(n=n, reversal_count=int(rev.sum()), reversal_pct=100*rev.mean(),
               reversal_ci95=ci(100*rev[ix].mean(1)),
               fallback_count=sum(doc[0]['hard_fallback'] for doc in group))
    out['beats_all_initial_optima'] = sum(doc[0]['beats_all_initial_optima'] for doc in group)
    out['unique_initial_reversals'] = sum(doc[0]['unique_initial_reversal'] for doc in group)
    out['truth_gain_reversals'] = sum(any(r['e'] <= .25 and r['truth_gain'] > .01 and
        r[POL[2]+'_query'] != r[POL[4]+'_query'] for r in doc) for doc in group)
    out['tie_sensitivity_reduction_pct'] = float(compare(
        interval(matrix(group, POL[:2]+['fixed_mu_tiebreak']+POL[3:])), ix)['relative_pct'])
    for name, suffix in [('posterior', ''), ('truth', '_truth')]:
        a = matrix(group, [k+suffix for k in POL])
        grid, integrated = compare(a, ix), compare(interval(a), ix)
        out[name] = dict(grid=grid, integrated=integrated)
        for mode in ['_mc', '_mc10']:
            sample = matrix(group, [k+suffix+mode for k in POL])
            diff = sample.mean(0)-a.mean(0)
            out[name][mode[1:]] = dict(means=sample.mean(0).tolist(),
                                        max_abs_mean_gap=float(abs(diff).max()))
    for key in ['hub', 'uncertain', 'local_hub', 'aware']:
        a = matrix(group, [key+'_'+suffix for suffix in ['propagation', 'new_errors', 'residual']])
        integ = interval(a)
        out[key] = dict(grid=a.mean(0).tolist(), integrated=integ.mean(0).tolist(),
                        ci95=ci(integ[ix].mean(1)), docs_any=int(a[:, :, 0].max(1).astype(bool).sum()))
    for other in ('uncertain', 'local_hub', 'aware'):
        diff = interval(matrix(group, ['hub_propagation', other+'_propagation']))
        diff = diff[:, 0]-diff[:, 1]
        out['hub_minus_'+other] = dict(mean=float(diff.mean()), ci95=ci(diff[ix].mean(1)))
    return out


def verdict(stats):
    r = stats['posterior']['integrated']
    tests = dict(reversal_15pct=bool(stats['reversal_pct'] >= 15),
                 integrated_reduction_5pct=bool(r['relative_pct'] >= 5),
                 integrated_ci_lower_positive=bool(r['relative_ci95'][0] > 0))
    return {k: 'PASS' if v else 'FAIL' for k, v in dict(tests, joint=all(tests.values())).items()}


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False, default=lambda v: v.item())+'\n')


def sensitivity(fields, calibration, split):
    """Extra simulated OCR draws, same receipts and fit. Never used for gates."""
    output = []
    for replicate in range(1, 21):
        both = []
        switches = strict = 0
        for idx, obs in fields.items():
            d = prepare(idx, obs, split, replicate)
            p, _ = posterior(d, False, calibration[idx])
            s = binary(d['m'])
            risk, _ = queries(p, s, (p @ s > .5).astype(int), recompute=False)
            fixed = int(best(risk[0]))
            gain = risk[:, fixed] - risk.min(1)
            consequential = bool(np.any((gain > .01) & (GRID <= .25)))
            switches += consequential
            strict += int(consequential and (risk[0] <= risk[0, fixed]+1e-12).sum() == 1)
            both.append(np.stack([risk[:, fixed], risk.min(1)], axis=-1))
        fixed, aware = interval(np.array(both)).mean(0)
        output.append(dict(replicate=replicate, switches=switches, unique_initial=strict,
                           integrated_pct=100*(fixed-aware)/fixed))
    return output


def run(split):
    if split == 'test' and os.environ.get('R1_P6_PHASE5_AUTHORIZED') != '1':
        raise SystemExit('Locked. Phase 5 requires explicit authorization and R1_P6_PHASE5_AUTHORIZED=1.')
    allow = {'validation', 'train200'} if split != 'test' else {'validation', 'train200', 'test'}
    def guard(event, args):
        if event == 'open' and isinstance(args[0], (str, bytes, Path)):
            f = Path(os.fsdecode(args[0]))
            if f.name.endswith('_structured.json') and f not in {DATA/(s+'_structured.json') for s in allow}:
                raise PermissionError('Dataset outside split allowlist')
    sys.addaudithook(guard)
    out = ROOT if split == 'validation' else ROOT/'phase5'
    out.mkdir(exist_ok=True)
    train = (DATA/'train200_structured.json').is_file()
    eval_fields = {}
    def get(name):
        source = read_split(name)
        fields = {int(doc['row_idx']): extract(doc) for doc in source}
        assert len(fields) == len(source)
        parsed = [prepare(idx, field, name) for idx, field in fields.items()]
        if name == split:
            eval_fields.update({idx: f for idx, f in fields.items() if 3 <= len(f[0]) <= 12})
        docs = [d for d in parsed if d is not None]
        FILES[name]['eligible'] = len(docs)
        FILES[name]['excluded'] = [source[i]['row_idx'] for i, d in enumerate(parsed) if d is None]
        FILES[name]['excluded_M'] = {str(row['row_idx']): len(fields[int(row['row_idx'])][0])
                                    for row, d in zip(source, parsed) if d is None}
        assert len(set(d['idx'] for d in docs)) == len(docs)
        return docs
    docs = get(split)
    if train or split == 'test':
        jobs = [(get('train200' if train else 'validation'), docs)]
    else:
        folds = allocate(docs)
        jobs = [([d for j, f in enumerate(folds) if i != j for d in f], fold)
                for i, fold in enumerate(folds)]
    groups = defaultdict(list)
    fits = []
    calibration = {}
    with (out/'per_receipt_results.csv').open('w', newline='') as file:
        writer = None
        for fold, (train_set, held) in enumerate(jobs):
            if len(jobs) > 1:
                assert not set(d['idx'] for d in train_set).intersection(d['idx'] for d in held)
            beta, losses = fit(train_set)
            calibration.update({d['idx']: beta for d in held})
            fits.append(dict(fold=fold, beta=beta, fit_n=len(train_set), held_ids=[d['idx'] for d in held],
                             fit_equations=sum(len(d['nodes']) for d in train_set),
                             fit_violations=int(sum(d['soft'][d['ti']] for d in train_set)),
                             fit_loss=losses))
            print('Fold', fold, beta, len(held), flush=True)
            for d in held:
                for arm, item in [('real', d), ('break', broken(d))]:
                    if item is None:
                        continue
                    for model in ['soft', 'hard']:
                        rows = measure(item, model, beta, arm, fold)
                        if writer is None:
                            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
                            writer.writeheader()
                        writer.writerows(rows)
                        groups[model, arm].append(rows)
    stats = {}
    for (model, arm), group in groups.items():
        stats[model+'_'+arm] = summarize(group)
        if model == 'hard':
            feasible = [doc for doc in group if not doc[0]['hard_fallback']]
            if feasible:
                stats['hard_'+arm+'_feasible'] = summarize(feasible)
        if arm == 'real':
            for sub, key, target in [('A', 'cohort', 'A'), ('B', 'cohort', 'B'),
                                     ('strict', 'natural_strict_mismatch', True),
                                     ('mismatch', 'natural_mismatch_1pct', True)]:
                subset = [doc for doc in group if doc[0][key] == target]
                if subset:
                    stats[model+'_'+sub] = summarize(subset)
    gates = {model: verdict(stats[model+'_real']) for model in ['soft', 'hard']}
    gaps = {key: {target: val[target]['mc']['max_abs_mean_gap'] for target in ['posterior', 'truth']}
            for key, val in stats.items() if key.endswith(('_real', '_break'))}
    bits = all(row['reverse_bits'] == math.ceil(math.log2(row['M'])) and
               row['reply_bits'] == 1 and row['fec_forward_bits'] == row['reverse_bits']+1 and
               row['fec_reverse_bits'] == row['no_verification_bits'] == 0
               for group in groups.values() for doc in group for row in doc)
    short_gaps = {key: {target: val[target]['mc10']['max_abs_mean_gap'] for target in ['posterior', 'truth']}
                  for key, val in stats.items() if key.endswith(('_real', '_break'))}
    checks = dict(split=split, ten_single_draw_gaps=short_gaps,
                  ten_single_draw_ok=all(g < .01 for pair in short_gaps.values() for g in pair.values()),
                  mc_comparison='Maximum over policy and channel of absolute receipt-mean error per arm.',
                  cpu_only=True, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), inputs=FILES, test_accessed='test' in FILES, allowlist=sorted(allow),
                  phase4_lock_enforced=split=='validation' and 'test' not in FILES,
                  normalization_ok=bool(CHECK['max_normalization_error'] < 1e-12),
                  exact_recomputation_ok=bool(CHECK['max_recompute_error'] < 1e-12),
                  diagnostics=dict(CHECK), bit_cost_ok=bits, mc_seeds_per_receipt=10,
                  draws_per_seed=REPS, max_abs_mc_gap_per_arm=gaps,
                  mc_ok=all(g < .01 for pair in gaps.values() for g in pair.values()),
                  csv_rows=sum(len(doc) for group in groups.values() for doc in group),
                  bit_histogram=dict(Counter(parity(d['m'])[0] for d in docs)), gpu_minutes=0)
    diagnostic = dict(fields=sum(d['m'] for d in docs),
                      heights_matched=int(sum((d['heights']>0).sum() for d in docs)),
                      mean_q=float(np.hstack([d['q'] for d in docs]).mean()),
                      raw_top1_errors=int(sum(d['wrong'].sum() for d in docs)),
                      equations=sum(len(d['nodes']) for d in docs),
                      failed_1pct=int(sum(d['soft'][d['ti']] for d in docs)))
    matched = {}
    for model in ['soft', 'hard']:
        real = {doc[0]['receipt']: doc for doc in groups[model, 'real']}
        cf = groups[model, 'break']
        controls = [real[doc[0]['receipt']] for doc in cf]
        keys = ['hub_propagation', 'uncertain_propagation', 'local_hub_propagation', 'aware_propagation']
        delta = interval(matrix(cf, keys)-matrix(controls, keys))
        ix = np.random.default_rng(SEED+10).integers(len(cf), size=(2000,len(cf)))
        matched[model] = dict(order=keys, n=len(cf), break_minus_real=delta.mean(0).tolist(),
                              ci95=ci(delta[ix].mean(1)))
    summary = dict(split=split, matched_propagation=matched, observation=diagnostic,
                   inputs=FILES, seed=SEED, policies=POL, e=GRID.tolist(),
                   exploratory_soft_ocr_redraws=sensitivity(eval_fields, calibration, split),
                   beta_grid=BETAS.tolist(), calibration=fits, primary='soft_real.posterior',
                   bootstrap='2000 paired document resamples, percentile 95%, bounds first; frozen folds',
                   integration='normalized trapezoid 0.05 to 0.25, relative ratio of means',
                   audit_order=['Pr(any new connected error)', 'expected new connected errors', 'truth residual'],
                   stats=stats, gates=gates, propagation_gate='descriptive, no numerical threshold specified',
                   examples={'_'.join(k): v[:8] for k,v in EXAMPLES.items()})
    checks['csv_sha256'] = hashlib.sha256((out/'per_receipt_results.csv').read_bytes()).hexdigest()
    checks['fold_coverage_ok'] = sorted(calibration) == sorted(eval_fields) and sum(
        len(fit['held_ids']) for fit in fits) == len(eval_fields)
    checks['all_checks_except_single_draw_ok'] = all(checks[k] for k in (
        'fold_coverage_ok', 'normalization_ok', 'exact_recomputation_ok', 'bit_cost_ok', 'mc_ok'))
    dump(out/'summary.json', summary)
    dump(out/'sanity_check.json', checks)
    print(gates, checks, flush=True)
    if not checks['all_checks_except_single_draw_ok']:
        raise ArithmeticError('See sanity_check.json for failed audit')
    return out, summary, checks


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=['validation', 'test'], default='validation')
    run(parser.parse_args().split)
