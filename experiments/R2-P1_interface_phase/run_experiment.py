"""R2-P1. CPU-only finite alphabets, exact transport LPs, and paired resampling."""
import os
import sys

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True

import argparse
import csv
import hashlib
import itertools as it
import json
import math
import multiprocessing as mp
import time
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy import sparse
from scipy.optimize import linprog, brentq, OptimizeWarning
from scipy.special import entr

BASE = Path(__file__).resolve().parent
DATA = Path("$SEMCOM_CACHE_DIR/external_datasets")
PATHS = {"dev": ("cord_v2/validation_structured.json", "funsd/train.parquet"),
         "confirm": ("cord_v2/test_structured.json", "funsd/test.parquet")}
LABELS = {"dev": ("CORD-V2-VAL100", "FUNSD-TR149"), "confirm": ("CORD-V2-TEST100", "FUNSD-TE50")}
DELTAS = (0., .02, .05, .08, .10, .15, .25, 1.)
KEYS = {'identity': (0., .10), 'optimized': (0., 1.)}
SEED = 20261227
TOL = 1e-9
warnings.filterwarnings("ignore", message="Unrecognized options detected.*threads", category=OptimizeWarning)


def entropy(p, axis=None):
    return entr(p).sum(axis=axis) / math.log(2)


def h(p):
    return entropy(np.array([p, 1-p]))


EPS = (h(.05) + h(.15)) / 2
SOFT = np.array([[.475, .025, .425, .075], [.025, .475, .075, .425]])


def hard(e):
    return np.array([[1-e, 0, e], [0, 1-e, e]])


def kron_power(w, n):
    out = w
    for _ in range(n-1):
        out = np.kron(out, w)
    return out


@lru_cache(None)
def alphabet(n):
    b = np.array(list(it.product(range(2), repeat=n)))
    return b, np.mean(b[:, None] != b[None], axis=2), kron_power(SOFT, n)


def mi(p, w):
    return float(entropy(p @ w) - p @ entropy(w, axis=1))


def bec_info_coeff(p, f):
    """Sum entropies over all k-subsets of received coordinates, for k=0..n."""
    n = len(p).bit_length()-1
    out = np.zeros(n+1)
    for mask in range(1, 1 << n):
        out[mask.bit_count()] += entropy(np.bincount(np.asarray(f) & mask, weights=p))
    return out


def bec_info(coeff, eps):
    k = np.arange(coeff.shape[-1])
    return coeff @ ((1-eps)**k * eps**(len(k)-1-k))


def match(coeff, target):
    """Bisection, optionally on the upper envelope of all encoders."""
    if np.max(coeff[..., -1]) + 1e-11 < target:
        return None
    lo, hi = 0., 1.
    for _ in range(40):
        mid = (lo+hi)/2
        if np.max(bec_info(coeff, mid)) > target:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


def stats():
    return dict(solves=0, primal=0., dual=0., gap=0., tv_excess=0., mi_error=0.)


def combine(a, b):
    for k, v in b.items():
        a[k] = a[k]+v if k == 'solves' else max(a[k], v)


@lru_cache(512)
def constraints(m, k, kind):
    # Variables are transported masses x[z,y], followed by output excesses u[y].
    row = sparse.kron(sparse.eye(m), np.ones((1, k)), format="csr")
    col = sparse.hstack([sparse.eye(k)]*m, format="csr")
    if kind == 'fixed':
        return sparse.vstack([row, col[:-1]], format="csr"), None
    if kind == 'free':
        return row, None
    return (sparse.hstack([row, sparse.csr_matrix((m, k))], format="csr"),
            sparse.bmat([[col, -sparse.eye(k)],
                         [sparse.csr_matrix((1, m*k)), np.ones((1,k))]], format="csr"))


def decode(p, w, d, audit):
    """Minimize Bayes cost. TV is the sum of positive marginal excesses."""
    ham = alphabet(len(p).bit_length()-1)[1]
    joint = w.T*p
    joint = joint[joint.sum(1)>0]
    mass = joint.sum(1)
    keep = np.flatnonzero(p>0) if d == 0 else np.arange(len(p))
    cost = ((joint @ ham[:, keep])/mass[:, None]).ravel()
    kind = 'fixed' if d == 0 else 'free' if d == 1 else 'bounded'
    m, k = len(mass), len(keep)
    A, G = constraints(m, k, kind)
    scale = 1000.
    b = np.r_[mass, p[keep[:-1]]] if d == 0 else mass
    g = None
    if G is not None:
        g = np.r_[p, d]*scale
        cost = np.r_[cost, np.zeros(k)]
    b = b*scale
    r = linprog(cost, G, g, A, b, method="highs", bounds=(0, None),
                options=dict(threads=1, primal_feasibility_tolerance=1e-9,
                             dual_feasibility_tolerance=1e-9))
    if not r.success:
        raise RuntimeError(r.message)
    x, y = r.x, r.eqlin.marginals
    residual = max(abs(A@x-b).max(), -x.min())
    dual, rc = b@y, cost-A.T@y
    if G is not None:
        v = r.ineqlin.marginals
        residual = max(residual, (G@x-g).max())
        dual += g@v
        rc -= G.T@v
        audit['dual'] = max(audit['dual'], float(v.max()))
    out = x[:m*k].reshape(m, k).sum(0)/scale
    tv = abs(out-p[keep]).sum()/2
    audit['solves'] += 1
    for key, val in [('primal', residual/scale), ('dual', -rc.min()),
                     ('gap', abs(r.fun-dual)/scale), ('tv_excess', tv-d)]:
        audit[key] = max(audit[key], float(val))
    return float(r.fun/scale), float(tv)


def source(n, p, rho):
    # Exchangeable mixture of IID and a common Bernoulli draw.
    if n == 2:
        assert -min(p/(1-p), (1-p)/p) <= rho <= 1
    b = alphabet(n)[0]
    q = (1-rho)*np.prod(np.where(b, p, 1-p), axis=1)
    q[[0, -1]] += rho*np.array([1-p, p])
    assert np.allclose(q@b, p) and abs(q@(b[:,0]*b[:,1])-p*p-rho*p*(1-p))<1e-12
    return q


def load_docs(mode):
    """Only these two whitelisted byte streams reach the dataset parsers."""
    allowed = tuple(DATA / rel for rel in PATHS[mode])
    opened = []

    def audit_open(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes)):
            return
        path = os.fsdecode(args[0])
        if "external_datasets" in path or path.endswith(("test.parquet", "test_structured.json")):
            if Path(path) not in allowed:
                raise PermissionError(path)
            opened.append(path)

    sys.addaudithook(audit_open)
    raw = [path.read_bytes() for path in allowed]
    import io
    receipts = json.loads(raw[0])
    forms = pq.ParquetFile(io.BytesIO(raw[1]))
    schema = json.loads(forms.schema_arrow.metadata[b'huggingface'])
    assert schema['info']['features']['ner_tags']['feature']['names'] == [
        'O', 'B-HEADER', 'I-HEADER', 'B-QUESTION', 'I-QUESTION', 'B-ANSWER', 'I-ANSWER']
    docs = []
    cord, funsd = LABELS[mode]

    def add(label, idx, attrs, **extra):
        bits = list(map(int, attrs))
        docs.append(dict(record_type='document', dataset=label, doc_id=idx,
                         state=sum(v << (3-i) for i, v in enumerate(bits)),
                         **{f'F{i+1}': v for i, v in enumerate(bits)}, **extra))

    for row in receipts:
        gt = row['ground_truth']['gt_parse']
        sub, total = gt.get('sub_total', {}), gt.get('total', {})
        count = len(gt['menu']) if isinstance(gt['menu'], list) else 1
        add(cord, row['row_idx'], ['tax_price' in sub, 'discount_price' in sub or 'service_price' in sub,
                                  'creditcardprice' in total, 'menuqty_cnt' in total], menu_count=count,
            context='le2' if count <= 2 else 'gt2')
    for row in forms.read(columns=['id', 'ner_tags']).to_pylist():
        v = [row['ner_tags'].count(i) for i in (1, 0, 3, 5)]
        add(funsd, row['id'], [x >= y for x, y in zip(v, (6, 20, 25, 20))],
            headers=v[0], other_tokens=v[1], questions=v[2], answers=v[3])
    assert [sum(x['dataset']==s for x in docs) for s in LABELS[mode]] == (
        [100, 149] if mode=='dev' else [100, 50])
    assert len(set((x['dataset'],x['doc_id']) for x in docs)) == len(docs)
    assert opened == list(map(str, allowed))
    return docs, dict(mode=mode, dataset_opens=opened, sha256=[hashlib.sha256(x).hexdigest() for x in raw],
                      holdout_opens=sum(s.endswith(PATHS['confirm']) for s in opened))


def code(f):
    return ''.join(format(x, 'x') for x in f)


def point(meta, d, mode, H, S, **extra):
    # A solution is (distortion, TV, actual MI, mapping, channel epsilon).
    diff = H[0]-S[0]
    return {**meta, "delta": d, "matching_mode": mode, "encoder_H": code(H[3]),
            "encoder_S": code(S[3]), "eps_H": H[4], "MI_H": H[2], "MI_S": S[2],
            "D_H": H[0], "D_S": S[0], "diff_H_minus_S": diff,
            "winner": 'tie' if abs(diff)<=TOL else 'Soft' if diff>0 else 'Hard',
            'TV_H': H[1], 'TV_S': S[1], **extra}


def one_symbol():
    audit, rows, checks = stats(), [], {}
    f = (0, 1)

    def solve(p, d, mode, block=None):
        a = np.array([1-p, p])
        soft = SOFT
        e = EPS
        if mode == 'actual_MI':
            e = match(bec_info_coeff(a, f), mi(a, soft))
        elif mode == 'tag_rate':
            e = 1-(1-EPS)*block/(block+1)
        elif mode == 'tag_thin':
            soft = np.column_stack([SOFT*block/(block+1), np.full(2, 1/(block+1))])
        H = (*decode(a, hard(e), d, audit), mi(a, hard(e)), f, e)
        S = (*decode(a, soft, d, audit), mi(a, soft), f, None)
        if mode == 'actual_MI':
            audit['mi_error'] = max(audit['mi_error'], abs(H[2]-S[2]))
        return point(dict(part='A', dataset='Bernoulli', p=p, rho=''), d, mode, H, S,
                     B_tag=block, soft_rate=(1-EPS)*(block/(block+1) if block else 1))

    for mode, pr, dr in [('capacity', .104507, .072330), ('actual_MI', .039802, .089448)]:
        ps = brentq(lambda p: solve(p, 0., mode)['diff_H_minus_S'], .02, .15, xtol=1e-13)
        ds = brentq(lambda d: solve(.2, d, mode)['diff_H_minus_S'], .06, .1, xtol=1e-13)
        checks[mode] = dict(p_star=ps, delta_star=ds, p_error=abs(ps-pr), delta_error=abs(ds-dr))
        for p in sorted([.02, .05, .10, .15, .20, .35, ps]):
            for d in sorted((*DELTAS, .06, ds)):
                rows.append(solve(p, d, mode))
    for block in (1, 2, 4, 8, 16):
        for mode in ('tag_rate', 'tag_thin'):
            for d in DELTAS:
                rows.append(solve(.2, d, mode, block))
    checks['soft_formula_error'] = max(abs(r['D_S']-(16/145-5/29*min(.06, r['delta'])))
                                       for r in rows if r['p']==.2 and not r['B_tag'])
    checks['C_S'] = 1-EPS
    checks['max_target_error'] = max([checks['soft_formula_error']] +
        [checks[m][k] for m in ('capacity','actual_MI') for k in ('p_error','delta_error')])
    assert checks['max_target_error'] < 1e-6
    return rows, checks, audit


def orbits():
    """Prove output equivalence via full column permutations for both channels."""
    maps = list(it.product(range(4), repeat=4))
    groups = {}
    for f in maps:
        orbit = {tuple(((x//2+2*(x%2)) if swap else x)^mask for x in f)
                 for swap in (0, 1) for mask in range(4)}
        rep = min(orbit)
        groups.setdefault(rep, []).append(f)
        for w in (alphabet(2)[2], kron_power(hard(.371), 2)):
            assert sorted(map(tuple,w[list(f)].T)) == sorted(map(tuple,w[list(rep)].T))
    assert sum(map(len, groups.values())) == 256
    return groups


def schemes(p):
    """Structured 4-use codes. Bit 0 is the most significant source bit."""
    b = alphabet(4)[0]
    freq = p@b
    rare = np.argsort(freq, kind='stable')
    protect = np.argsort(-np.minimum(freq, 1-freq), kind='stable')[:3]
    info = b[:, protect]
    parity = np.column_stack([info, info.sum(1)%2])
    rep = b[:, np.repeat(rare[:2], 2)]
    focus = np.zeros_like(b)
    for x in range(16):
        active = [j for j in rare if b[x,j]]
        if active:
            focus[x, active[0]] = 1
    return dict(identity=tuple(range(16)), parity=tuple(parity@[8,4,2,1]),
                repetition=tuple(rep@[8,4,2,1]), rare_focus=tuple(focus@[8,4,2,1]))


class Search:
    """Exact scoring for a specified code. Exhaustion for n=2, one sweep for n=4."""
    def __init__(self, p, d, audit):
        self.p, self.d, self.audit = p, d, audit
        self.n = len(p).bit_length()-1
        _, self.ham, self.soft = alphabet(self.n)
        self.hard = kron_power(hard(EPS), self.n)
        self.support = np.flatnonzero(p)
        self.cache = {}
        self.coeff = {}
        self.target = None
        self.pruned = 0

    def score(self, f, mode, upper=np.inf):
        key = (mode, tuple(f[x] for x in self.support))
        if key in self.cache:
            sol = self.cache[key]
            return None if sol is None else (*sol[:3], f, sol[4])
        e = None
        if mode == 'soft':
            w = self.soft[list(f)]
        elif mode == 'capacity':
            e = EPS
            w = self.hard[list(f)]
        else:
            if mode == 'actual_MI':
                if f not in self.coeff:
                    self.coeff[f] = bec_info_coeff(self.p, f)
                e = match(self.coeff[f], self.target)
                if e is None:
                    self.cache[key] = None
                    return None
            else:
                e = self.budget_eps
            w = kron_power(hard(e), self.n)[list(f)]
        if np.isfinite(upper):
            # Dropping TV gives a rigorous lower bound, used only in local search.
            joint = w.T*self.p
            lb = (joint@self.ham).min(1).sum()
            if self.d == 0 and lb < upper-1e-12:
                # Relax joint realism to fixed bit marginals. Assign ones to
                # the most probable posterior states until each quota is met.
                bits = alphabet(self.n)[0]
                mass = joint.sum(1)
                good = mass > 0
                prob = mass[good,None]
                eta = (joint[good]@bits)/prob
                order = np.argsort(-eta,axis=0)
                quota = self.p@bits
                weights = mass[good][order]
                take = np.clip(quota-(np.cumsum(weights,axis=0)-weights),0,weights)
                lb = (quota.sum()+np.sum(take*(1-2*np.take_along_axis(eta,order,axis=0))))/self.n
            if lb >= upper-1e-12:
                self.pruned += 1
                return None
        info = mi(self.p, w)
        if mode == 'actual_MI':
            self.audit['mi_error'] = max(self.audit['mi_error'], abs(info-self.target))
        sol = (*decode(self.p, w, self.d, self.audit), info, f, e)
        self.cache[key] = sol
        return sol

    def local(self, mode, candidates):
        best = min((s for f in candidates if (s:=self.score(f, mode)) is not None), key=lambda s:s[0])
        for i in np.argsort(-self.p, kind='stable'):
            if self.p[i] == 0:
                continue
            start = best[3]
            for word in range(16):
                if word == start[i]:
                    continue
                f = start[:i]+(word,)+start[i+1:]
                s = self.score(f, mode, best[0])
                if s is not None and s[0] < best[0]-1e-12:
                    best = s
        return best


def best_of(solutions):
    # Break numerical ties by higher delivered MI, then lexicographic word table.
    items = [s for s in solutions if s is not None]
    opt = min(s[0] for s in items)
    return min((s for s in items if s[0]<=opt+1e-12), key=lambda s:(-s[2], s[3]))


def two(meta, p, d, reps, audit):
    search = Search(p, d, audit)
    soft = [search.score(f, 'soft') for f in reps]
    S = best_of(soft)
    search.target = S[2]
    coeff = np.array([bec_info_coeff(p, f) for f in reps])
    e = search.budget_eps = match(coeff, S[2])
    envelope = float(max(bec_info(coeff, e)))
    audit['mi_error'] = max(audit['mi_error'], abs(envelope-S[2]))
    cap, exact, budget = [[search.score(f, mode) for f in reps]
                          for mode in ('capacity', 'actual_MI', 'budget')]
    assert abs(max(s[2] for s in budget)-S[2]) < TOL
    rows = []
    for mode, H in [('capacity',best_of(cap)), ('actual_MI',best_of(exact)),
                    ('same_map_MI',search.score(S[3],'actual_MI')),
                    ('max_MI_budget',best_of(budget)),
                    ('max_MI_attaining',best_of(s for s in budget if abs(s[2]-S[2])<1e-10))]:
        rows.append(point(meta,d,mode,H,S,scheme='exhaustive', feasible_MI_reps=sum(s is not None for s in exact),
                          max_MI_H=envelope if mode.startswith('max_') else None))
    return rows


def four(meta, p, d, audit):
    search = Search(p, d, audit)
    seeds = schemes(p)
    rows = []
    for name, f in seeds.items():
        S = search.score(f, 'soft')
        search.target = S[2]
        for mode in ('capacity','actual_MI'):
            H = search.score(f, mode)
            rows.append(point(meta, d, mode, H, S, scheme=name))
    # Each exact-MI search has its own target. Do not reuse earlier calibrations.
    search.cache = {k:v for k,v in search.cache.items() if k[0]!='actual_MI'}
    start = list(seeds.values())
    S = search.local('soft', start)
    search.target = S[2]
    for mode in ('capacity','actual_MI'):
        H = search.local(mode, start+[S[3]])
        rows.append(point(meta,d,mode,H,S,scheme='one_pass'))
    return rows, search.pruned


def sweep_job(job):
    meta, p, d, reps = job
    audit = stats()
    if reps:
        rows, pruned = two(meta,p,d,reps,audit), 0
    else:
        rows, pruned = four(meta,p,d,audit)
    return rows, audit, pruned


def pooled(meta, p, d, candidates, audit):
    """Re-evaluate the same candidate set across the grid, conditioning on its discovery."""
    search = Search(p, d, audit)

    def select(mode):
        best = None
        for f in candidates:
            # Preserve near ties for deterministic MI tie-breaking.
            limit = best[0]+1e-10 if best else np.inf
            item = search.score(f, mode, limit)
            if item is not None:
                best = item if best is None else best_of([item,best])
        assert best is not None
        return best

    S = select('soft')
    search.target = S[2]
    return [point(meta,d,mode,select(mode),S,scheme='optimized',pool_size=len(candidates))
            for mode in ('capacity','actual_MI')], search.pruned


def bootstrap_job(job):
    label, index, counts, candidates = job
    audit, rows, skips = stats(), [], 0
    p = counts/counts.sum()
    f = tuple(range(16))
    meta = dict(part='D', dataset=label, record_type='bootstrap',
                replicate=index, counts=' '.join(map(str,counts)))
    for d in KEYS['identity']:
        search = Search(p, d, audit)
        S = search.score(f, 'soft')
        search.target = S[2]
        for mode in ('capacity','actual_MI'):
            H = search.score(f, mode)
            rows.append(point(meta, d, mode, H, S, scheme='identity'))
    for d in KEYS['optimized']:
        points, skipped = pooled(meta, p, d, candidates, audit)
        rows.extend(points)
        skips += skipped
    return rows, audit, skips


def pool_sweeps(rows, jobs, audit):
    pools = {}
    for r in rows:
        if r['part'] in ('C','D'):
            key = (r['dataset'],r['p'],r['rho'])
            for side in ('S','H'):
                pools.setdefault(key,set()).add(tuple(int(c,16) for c in r['encoder_'+side]))
    pools = {k:sorted(v) for k,v in pools.items()}
    skipped = 0
    for meta,p,d,reps in jobs:
        if not reps:
            key = (meta['dataset'],meta['p'],meta['rho'])
            new, count = pooled(meta,p,d,pools[key],audit)
            rows.extend(new)
            skipped += count
    return pools, skipped


def write_csv(path, rows):
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, cols, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False, default=lambda x:x.item())+'\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=PATHS, default='dev')
    parser.add_argument('--phase-5-approved', action='store_true')
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    if (args.mode=='confirm') != args.phase_5_approved:
        parser.error('Confirmation requires both --mode confirm and --phase-5-approved')
    out = BASE if args.mode=='dev' else BASE/'confirm'
    out.mkdir(exist_ok=True)
    docs, isolation = load_docs(args.mode)
    rows, checks, audit = one_symbol()
    groups = orbits()
    reps = list(groups)
    print('Part A', checks, 'Part B orbits',len(reps),flush=True)
    jobs, boots, emp = [], [], {}
    for p, rho, d in it.product((.02,.05,.10,.20,.35), (0.,.3,.6), DELTAS):
        jobs.append((dict(part='B',dataset='bivariate',p=p,rho=rho),source(2,p,rho),d,reps))
    for p, rho, d in it.product((.05,.15,.20), (0.,.4), DELTAS):
        jobs.append((dict(part='C',dataset='exchangeable',p=p,rho=rho),source(4,p,rho),d,None))
    rng = np.random.default_rng(SEED)
    for label in LABELS[args.mode]:
        for ctx in (['all','le2','gt2'] if label==LABELS[args.mode][0] else ['all']):
            states = np.array([r['state'] for r in docs if r['dataset']==label and
                               (ctx=='all' or r['context']==ctx)])
            name = label if ctx=='all' else label+'_'+ctx
            counts = np.bincount(states, minlength=16)
            q = counts/len(states)
            emp[name] = dict(n=len(states), counts=counts.tolist(), prevalence=(q@alphabet(4)[0]).tolist())
            for d in DELTAS:
                jobs.append((dict(part='D', dataset=name,p='',rho=''),q,d,None))
            if ctx=='all':
                for i in range(2000):
                    boots.append((label,i,np.bincount(rng.choice(states,len(states)), minlength=16)))
    print('Empirical',emp,flush=True)
    start = time.monotonic()
    pruned, resamples = 0, []
    with mp.get_context('fork').Pool(args.workers) as pool:
        for fun, work, dest, interval in [(sweep_job,jobs,rows,20),(bootstrap_job,boots,resamples,400)]:
            if fun == bootstrap_job:
                work = [(*b,pools[(b[0],'','')]) for b in boots]
            for idx, (results, a, skipped) in enumerate(pool.imap(fun,work),1):
                dest.extend(results)
                combine(audit,a)
                pruned += skipped
                if idx%interval==0:
                    print(fun.__name__,idx,round(time.monotonic()-start,1),audit,flush=True)
            if fun == sweep_job:
                pools, extra = pool_sweeps(rows, jobs, audit)
                pruned += extra
                write_csv(out/'results_sweep.csv',rows)
    assert all(v<1e-7 for k,v in audit.items() if k!='solves') and audit['mi_error']<TOL
    assert args.mode!='dev' or isolation['holdout_opens']==0
    sanity = dict(one_symbol=checks, isolation=isolation, LP=audit, encoder_count=256,
                  representatives=len(groups), column_permutations_verified=True,
                  orbit_members={code(f):[code(x) for x in members] for f,members in groups.items()},
                  bound_skips=pruned, cpu_only=True, seed=SEED)
    dump(out/'sanity_check.json',sanity)
    write_csv(out/'per_unit_results.csv', docs+[dict(record_type='point',**r) for r in rows]+resamples)
    summarize(out,rows,resamples,emp,sanity)


def summarize(out, rows, resamples, emp, sanity):
    ci = []
    conditions = [(name,d) for name,ds in KEYS.items() for d in ds]
    for label,(scheme,d),mode in it.product(sorted(set(x['dataset'] for x in resamples)),
                                             conditions, ('capacity','actual_MI')):
        vals = [r['diff_H_minus_S'] for r in resamples if r['scheme']==scheme and
                (r['dataset'], r['delta'], r['matching_mode'])==(label,d,mode)]
        obs = next(r['diff_H_minus_S'] for r in rows if r.get('scheme')==scheme and
                   (r['dataset'], r['delta'], r['matching_mode'])==(label,d,mode))
        assert len(vals)==2000
        low, high = np.quantile(vals,[.025,.975])
        ci.append(dict(dataset=label,delta=d,matching_mode=mode,scheme=scheme, estimate=obs,
                       low=low,high=high,n=2000,excludes_zero=bool(low>0 or high<0)))
    groups = {}
    for r in rows:
        if r['part']=='A':
            continue
        key = tuple(r[k] for k in ('part','dataset','p','rho','scheme','matching_mode'))
        groups.setdefault(key,[]).append(r)
    profiles = []
    for k, group in groups.items():
        assert tuple(r['delta'] for r in group)==DELTAS
        wins = [r['winner'] for r in group]
        profiles.append(dict(zip(('part','dataset','p','rho','scheme','matching_mode'),k),
                             winners=wins, reversal=('Soft' in wins and 'Hard' in wins),
                             soft_to_hard=any('Hard' in wins[i+1:] for i,w in enumerate(wins) if w=='Soft')))
    for pr in profiles:
        if pr['scheme'] == 'optimized' and pr['matching_mode']=='capacity':
            subset = [r for r in rows if all(r.get(k)==pr[k] for k in
                      ('part','dataset','p','rho','matching_mode','scheme'))]
            for name in ('D_H','D_S'):
                assert max(np.diff([r[name] for r in subset])) < 1e-9
    by_mode = []
    for part, scheme in [('B','exhaustive'),('C','optimized'),('D','identity'),('D','optimized')]:
        for mode in sorted({x['matching_mode'] for x in profiles if x['part']==part}):
            ps = [x for x in profiles if (x['part'],x['scheme'],x['matching_mode'])==(part,scheme,mode)]
            by_mode.append(dict(part=part, scheme=scheme, matching_mode=mode,
                           settings=len(ps), sign_reversals=sum(x['reversal'] for x in ps),
                           soft_to_hard=sum(x['soft_to_hard'] for x in ps),
                           hard_wins=sum(x['winners'].count('Hard') for x in ps)))
    dump(out/'summary.json',dict(descriptive=by_mode, rows=len(rows),empirical=emp,bootstrap=ci,seed=SEED,
         bootstrap_method='Paired percentile, 2000 document draws per dataset. Optimized conditions on full-sample candidate pool and reselects both codes.',
         gates=dict(one_symbol='PASS',LP='PASS',MI='PASS',enumeration='PASS',
                    isolation='PASS' if sanity['isolation']['mode']=='dev' else 'Phase 5',
                    other_thresholds='Unspecified. Profiles are descriptive, not pre-registered cutoffs.'),
         delta_grid=DELTAS,profiles=profiles))


if __name__=='__main__':
    main()
