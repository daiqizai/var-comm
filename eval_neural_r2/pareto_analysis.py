"""Paired contrasts and empirical Theorem 1 diagnostics for the two policies."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import norm
from scipy.stats import spearmanr
from inference import infer, mixed, holm
from plan import A3, M, S, F, MF, G, X, V, H, T, B, FADE, Job, ds
from pareto_b3 import B3, B6

PRIMARY = [(X, FADE), (V, [T, B]), (H, [T, B])]
NEURAL = [(F, MF), (F, A3), (F, G), (S, M)]
CONTRASTS = NEURAL + [(F, B3), (F, B6)]
ENDPOINTS = ('hold_pct', 'p10_psnr', 'psnr')


def contrast(a, b):
    return a + '_vs_' + b


def available_mixed(pairs):
    """REML on irregular B6 clip × seed pairs, profiling out the overall scale."""
    clip, seed, y = np.array(pairs).T
    n = len(y)
    if len(set(seed)) == 1:
        return None
    if np.ptp(y) == 0:
        return dict(estimate=y[0],se=0.,wald95=[y[0],y[0]],clip_variance=0.,
                    seed_variance=0.,residual_variance=0.,pairs=n)
    eye = np.eye(n)
    cc = np.equal.outer(clip, clip)
    ss = np.equal.outer(seed, seed)
    one = np.ones(n)

    def profile(log_ratios, details=False):
        rc, rs = np.expm1(log_ratios)
        fac = cho_factor(eye + rc*cc + rs*ss)
        precision = cho_solve(fac, one)
        weight = precision.sum()
        mu = precision @ y / weight
        res = y-mu
        scale = res @ cho_solve(fac, res)/(n-1)
        if details:
            se = np.sqrt(scale/weight)
            half = norm.ppf(.975)*se
            return dict(estimate=mu,se=se,wald95=[mu-half,mu+half],pairs=n,
                        clip_variance=rc*scale,seed_variance=rs*scale,residual_variance=scale)
        return 2*np.log(fac[0].diagonal()).sum()+np.log(weight)+(n-1)*np.log(scale)

    fits = [minimize(profile, start, bounds=[(0,20)]*2, method='L-BFGS-B')
            for start in ([0.,0.],[1.,1.],[3.,0.],[0.,3.])]
    fit = min((z for z in fits if z.success),key=lambda z:z.fun)
    assert max(fit.x) < 20
    return profile(fit.x,True)


def statistics(result):
    records = result['runs']
    conventional = result['conventional']
    out = {}
    for a, b in CONTRASTS:
        rng = np.random.default_rng(20261216)
        families = out[contrast(a, b)] = {}
        seeds = range(1 if b == B6 else 3)
        # Keep the original RNG order, including the secondary DAVIS P window.
        for suite, scope, regs in [(X, 'all', FADE), (V, 'all', [T, B]),
                                   (V, 'p_only', [T, B]), (H, 'all', [T, B])]:
            names = ds.names(suite)
            endpoints = {}
            for metric in ENDPOINTS:
                if scope == 'p_only' and b in (B3, B6) and metric == 'p10_psnr':
                    continue  # Not provided in the conventional export.
                cells = endpoints[metric] = {}
                for reg in regs:
                    tab = result['groups'][suite+'/'+reg]

                    def key(arm, n, i):
                        return Job(suite, n, arm, reg, tab[arm]['peak'], i).key()

                    def value(arm, n, i):
                        runs = conventional if arm in (B3, B6) else records
                        return runs[key(arm, n, i)]['metrics'][scope][metric]

                    def pair(clips, indices):
                        return np.array([[value(a, n, i)-value(b, n, i)
                                          for i in indices] for n in clips])

                    row = cells[reg] = infer(pair(names, seeds), rng)
                    if b == B6:
                        row['mixed_unavailable'] = 'Only seed 0 covers all clips.'
                        pairs = [(idx,i,value(a,n,i)-value(b,n,i))
                                 for idx,n in enumerate(names) for i in range(3)
                                 if key(b,n,i) in conventional]
                        row['secondary_available_pairs_mixed'] = available_mixed(pairs)
                        extra = [n for n in names if all(key(b, n, i) in conventional for i in range(3))]
                        if extra:
                            row['secondary_three_seed_subset'] = dict(
                                names=extra, mixed=mixed(pair(extra, range(3))))
                holm(list(cells.values()))
            families[suite+'/'+scope] = dict(m=len(regs), names=names, seeds=list(seeds),
                                             endpoints=endpoints)
    return dict(comparisons=out,
                contrast='First arm minus second. Hold in percentage points. RGB8 mean and within-run P10 PSNR in dB.',
                primary='All frames. DAVIS p_only (t >= 1) is secondary. AWGN is outside the primary families.',
                bootstrap='20000 paired percentile draws. Resample clips, then seed pairs within sampled clips. PCG64 reset to 20261216 per comparison.',
                test='Two-sided exact sign flips of clip-average paired differences, ties included. Holm per contrast, endpoint, suite and scope.',
                mixed='Crossed random intercepts for clip and seed, constrained REML and normal Wald intervals. Balanced full-cohort B6 has only seed 0. Secondary B6 fits use all available pairs (unbalanced REML) and the complete three-seed subset where possible.')


def summarize(left, right, ratio):
    def rate(rows, outcome):
        return sum(r['outcome'] == outcome for r in rows)/len(rows)
    h, b = rate(left, 'H'), rate(left, 'B')
    ref = rate(right, 'H')
    delta = np.mean([u['psnr']-v['psnr'] for u, v in zip(left, right, strict=True)])
    gaps = np.array([u['full_db']-v['full_db'] for u, v in zip(left, right)])
    recovery = np.mean([(v['full_db']-v['psnr'])-(u['full_db']-u['psnr'])
                        for u, v in zip(left, right)])
    assert abs(delta-gaps.mean()-recovery) < 1e-8
    margin = ref-h-b*ratio if ratio is not None else None
    return dict(n=len(left), h=h, b=b, h_comparator=ref, delta_thm=margin,
                delta_hold_pp=100*(h-ref), delta_psnr=delta,
                tx_full_psnr_gap=gaps.mean(), mean_abs_full_gap_db=np.abs(gaps).mean(),
                equal_full_db_frames=int((gaps == 0).sum()),
                realized_delivery_advantage_db=recovery,
                sign_psnr=None if margin is None else bool(np.sign(margin) == np.sign(delta)),
                sign_hold=None if margin is None else bool(np.sign(margin) == np.sign(ref-h)))


def cell(left, right):
    assert len(left) == len(right)
    assert all((u['t'], u['key']) == (v['t'], v['key']) for u, v in zip(left, right))
    subset = [(u, v) for u, v in zip(left, right) if u['cut']]
    L = A = ratio = split = None
    if subset:
        x, y = zip(*subset)
        L = np.mean([r['full_db']-r['base_db'] for r in x])*np.log(10)/10
        A = np.mean([r['full_db']-r['hold_db'] for r in x])*np.log(10)/10
        if A > 0:
            ratio = L/A
        split = summarize(x, y, ratio)
    return dict(split_frames=len(subset), mean_L=L, mean_A=A, L_over_A=ratio,
                all=summarize(left, right, ratio), split=split)


def check(cells, scope, endpoint):
    v = [c[scope] for c in cells.values() if c[scope] and c[scope]['delta_thm'] is not None]
    x = [u['delta_thm'] for u in v]
    y = [u['delta_psnr' if endpoint == 'psnr' else 'delta_hold_pp'] for u in v]
    valid = len(set(x)) > 1 and len(set(y)) > 1
    correct = sum(u['sign_'+endpoint] for u in v)
    return dict(n=len(v), excluded=len(cells)-len(v), correct=correct,
                accuracy=correct/len(v) if v else None,
                pearson=np.corrcoef(x, y)[0, 1] if valid else None,
                spearman=spearmanr(x, y).statistic if valid else None)


def theorem(result):
    comparisons = {contrast(a,b): dict(cells={}) for a,b in NEURAL}
    for label, tab in result['groups'].items():
        if label.split('/')[0] not in ds.TEST:
            continue
        frames = {}
        ordered = None
        for arm in (F, MF, A3, G, S, M):
            batch = [Job(**result['runs'][k]['job']) for k in tab[arm]['runs']]
            pairs = [(j.name, j.seed) for j in batch]
            if ordered is None:
                ordered = pairs
            assert ordered == pairs
            frames[arm] = [r for j in batch for r in j.read()['rows']]
        for a,b in NEURAL:
            d = cell(frames[a], frames[b])
            assert abs(d['all']['delta_psnr']-tab[a]['all']['psnr']+tab[b]['all']['psnr']) < 1e-8
            comparisons[contrast(a,b)]['cells'][label] = d
    for entry in comparisons.values():
        assert len(entry['cells']) == 18
        entry['checks'] = {scope: {metric: check(entry['cells'], scope, metric)
                                  for metric in ('hold','psnr')} for scope in ('all','split')}
    return dict(comparisons=comparisons,
                protocol='All frames primary. Split sensitivity pairs on the left policy split slots. L and A are mean log MSE differences on those slots for base vs full and TX hold vs full. Margin = h_comparator - h - b L/A. Undefined for no splits or nonpositive A. Positive predicts lower hold and higher PSNR. Exact sign ties require equal signs. Pearson and Spearman use signed left minus right changes, so inverse association is expected for hold.',
                premise='Frozen and its neural comparators share weights. Policies can choose different rates and reference histories. Equal weights alone do not establish a common full distortion. Full gaps are measured TX full PSNR differences. Displayed delta equals full gap plus realized delivery advantage. These are descriptive policy-level diagnostics.')
