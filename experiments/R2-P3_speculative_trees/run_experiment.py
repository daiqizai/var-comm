"""R2-P3. Run from this directory with the frozen Python and CUDA_VISIBLE_DEVICES=1."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from collections import Counter
from fractions import Fraction

import numpy as np
from scheduler import ACTIONS, ARRIVALS, solve, toy

HERE = Path(__file__).resolve().parent
PRIORS = {'uniform': np.full(4, .25), 'skewed': np.array([.40, .25, .20, .15])}
ACCS = (.75, .85, 1.)
WAIT, WIDE, DEEP, STATIC, NULL, SINGLE, ADAPT = POLICIES = (
    'Wait-and-Generate', 'Wide-Fixed', 'Deep-Fixed', 'Best-Static-Anytime',
    'Action-Indep-Precomp', 'Single-Path-Late-Correct', 'Adaptive-DP-Tree')
METRICS = ('completion', 'F_lat', 'F_dino', 'wall_ms', 'wasted_steps', 'executed_steps')
TICKS = 2_000_000  # half nanoseconds per ms
FOLDS = np.arange(48) % 4
BOOT = np.random.default_rng(2303).integers(48, size=(2000, 48))


def save(path, x):
    path.write_text(json.dumps(x, indent=2, allow_nan=False)+'\n')


def interval(v):
    return dict(mean=float(v.mean()), ci95=np.percentile(v[BOOT].mean(1), [2.5,97.5]).tolist())


def ticks(profile, name):
    return round(profile[name]['median_ms']*TICKS)


def fixed(costs, wide):
    # Wide greedily takes the largest batch that fits before the next possible
    # observation. Deep completes the highest-prior path before branching.
    d, spine, t = [0]*4, [], 0
    for slot in ARRIVALS:
        limit = slot*costs[0]
        while t < limit:
            order = sorted((a for a in ACTIONS if d[a] < 8), key=lambda a: d[a] if wide else a)
            sizes = [i for i, c in enumerate(costs, 1)
                     if t+c <= limit and i <= len(order) and (wide or i == 1)]
            if sizes:
                size = max(sizes)
                for a in order[:size]:
                    d[a] += 1
                t += costs[size-1]
            else:
                t = limit
            spine.append((t, tuple(d)))
    return spine


def state(plan, slot, unit):
    # Only the simulator observes slot. The policy receives a packet at the
    # first batch boundary at or after it.
    return next((t,d) for t,d in plan if t >= slot*unit)


def pmf(p):
    return [p/2, p/2, (1-p)/2, (1-p)/2]


def optimize(costs, deadline, calibrations, accs=ACCS, include_ceiling=True):
    names, distributions, rewards = [], [], []
    for prior_name, prior in PRIORS.items():
        for fold, u in enumerate(calibrations):
            for p in [.5]+[q for acc in accs for q in (acc, 1-acc)]:
                names.append((prior_name, fold, p))
                distributions.append(pmf(p))
                rewards.append(prior[:, None]*u)
        if include_ceiling:
            for p in [.5]+[q for acc in accs for q in (acc, 1-acc)]:
                names.append((prior_name, 'completion', p))
                distributions.append(pmf(p))
                rewards.append(prior[:, None]*(np.arange(9)==8))
    v, plans, count = solve(costs, deadline, np.array(distributions), np.array(rewards))
    errors = []
    for val, spine, weights, reward in zip(v, plans, distributions, rewards):
        expected = 0
        for q, slot in zip(weights, ARRIVALS):
            t, d = state(spine, slot, costs[0])
            left = (deadline-t)//costs[0]
            expected += q*sum(reward[a, min(8, d[a]+left)] for a in ACTIONS)
        errors.append(abs(expected-val))
    assert max(errors) < 1e-10
    return dict(zip(names, plans)), dict(zip(names, v.tolist())), dict(
        dp_replay_max_error=float(max(errors)), states=count, problems=len(names))


class Replay:
    def __init__(self, out, profile, scores, mode):
        self.profile = profile
        self.costs = [ticks(profile['step'], str(i)) for i in range(1, 5)]
        self.unit = self.costs[0]
        self.setup = ticks(profile, 'text_bank') + ticks(profile, 'init_noise_pair')
        self.decode = ticks(profile, 'decode')
        self.edit = ticks(profile, 'renoise')
        self.limit = 12*self.unit+self.edit
        self.deadline = self.limit+self.setup+self.decode
        assert self.edit < self.unit
        self.s = scores
        self.true = np.zeros((48, 4, 9, 2))
        for k in range(1, 9):
            self.true[:, :, k] = scores[f'true_{k}']
        # Each dev decision uses the other three folds. Confirm loads only
        # dev-estimated expected rewards and cannot tune on confirm references.
        if mode == 'dev':
            self.train = [{key: val[FOLDS != f].mean(0, dtype=float)
                           for key, val in scores.items()} for f in range(4)]
            save(out/'dev_calibration.json', {key: val.mean(0, dtype=float).tolist()
                                              for key, val in scores.items()})
        else:
            dev = json.loads((HERE/'dev_calibration.json').read_text())
            self.train = [{key: np.asarray(val) for key, val in dev.items()}]*4
        self.u = [np.stack([np.zeros(4)]+[tr[f'true_{k}'][:, 1] for k in range(1,9)], 1)
                  for tr in self.train]
        self.corrections = {}
        self.null_caps = {}
        self.select()

    def select(self):
        for f, tr in enumerate(self.train):
            for name, prior in PRIORS.items():
                def null_value(cap):
                    return sum(prior @ tr[null_key(cap,t)][:, 1] for t in ARRIVALS)
                self.null_caps[f, name] = max(range(1, 8), key=null_value)
            for t in ARRIVALS:
                pre, left = min(8,t), 12-t
                direct = [f'switch_{d}_{min(8-d,left)}' for d in range(1, min(7,pre)+1)]
                edit = [f'edit_{pre}_{r}_{min(r,left)}' for r in range(1,9)]
                for a in range(1,4):
                    def value(key):
                        return tr[key][a if key.startswith('true') else a-1, 1]
                    for kind, grid in [('direct', direct), ('edit', edit),
                                       ('best', direct+edit+[f'true_{left}'])]:
                        self.corrections[f,t,a,kind] = max(grid, key=value)

    def add(self, dest, f, weight, completion, scores, time_used, wasted, executed):
        wall = (self.setup+time_used+self.decode)/TICKS
        assert 0 <= time_used <= self.limit and wasted <= executed
        ids = FOLDS == f
        dest[ids] += weight*np.column_stack([np.broadcast_to(x, 12) for x in
            (completion, scores[ids,0], scores[ids,1], wall, wasted, executed)])

    def tree(self, plans, prior_name, p, t, dest, mass):
        for f in range(4):
            plan = plans[prior_name, f, p] if isinstance(plans, dict) else plans
            end, d = state(plan, t, self.unit)
            left = (self.limit-end)//self.unit
            for a, pa in enumerate(PRIORS[prior_name]):
                k = min(8, d[a]+left)
                assert k >= 1
                self.add(dest, f, pa*mass, float(k == 8), self.true[:,a,k],
                         end+(k-d[a])*self.unit, sum(d)-d[a], sum(d)+k-d[a])

    def baseline(self, name, prior_name, t, dest, kind='best'):
        pre, left = min(8,t), 12-t
        for f in range(4):
            for a, pa in enumerate(PRIORS[prior_name]):
                extra, wasted, full = 0, 0, False
                if name == WAIT:
                    cost_pre, post = 0, left
                    scores = self.true[:,a,left]
                elif name == NULL:
                    cap = self.null_caps[f,prior_name]
                    cost_pre = min(cap,t)
                    post = min(8-cost_pre, left)
                    scores = self.s[null_key(cap,t)][:,a]
                elif a == 0:
                    cost_pre, post, full = pre, 8-pre, True
                    scores = self.true[:,0,8]
                else:
                    cost_pre = pre
                    key = self.corrections[f,t,a,kind]
                    op, *params = key.split('_')
                    post = int(params[-1])
                    scores = self.s[key][:, a if op == 'true' else a-1]
                    if op == 'edit':
                        extra = self.edit
                    elif op == 'switch':
                        wasted = pre-int(params[0])
                    else:
                        wasted = pre
                self.add(dest, f, pa/2, float(full), scores,
                         (t+post)*self.unit+extra, wasted, cost_pre+post)

    def evaluate(self, costs, prior, acc, regime, plans):
        rows = {name: np.zeros((48, len(METRICS))) for name in (*POLICIES,'direct','edit')}
        wide, deep = fixed(costs, True), fixed(costs, False)
        for t in ARRIVALS[2*regime:2*regime+2]:
            for name in (WAIT, NULL, SINGLE, 'direct', 'edit'):
                self.baseline(name, prior, t, rows[name], name if name in ('direct','edit') else 'best')
            for name, spine in ((WIDE,wide), (DEEP,deep), (STATIC,plans)):
                self.tree(spine, prior, .5, t, rows[name], .5)
            for p in (acc, 1-acc):
                q = (1-p if regime else p)
                if q > 0:
                    self.tree(plans, prior, p, t, rows[ADAPT], .5*q)
        for mat in rows.values():
            assert np.isfinite(mat).all() and mat[:,:3].min() >= 0 and mat[:,:3].max() <= 1+1e-7
        return rows


def null_key(cap, t):
    d = min(t,cap)
    return f'null_{d}_{min(8-d,12-t)}'


def aggregate(rows):
    return {key: {m: interval(x[:,j]) for j,m in enumerate(METRICS)}
            for key,x in rows.items()}


def differences(rows, first, second):
    return {m: interval((rows[first][:,j]-rows[second][:,j])*100)
            for j,m in enumerate(METRICS[:3])}


def summarize(early, late, acc):
    pooled = {name: (early[name]+late[name])/2 for name in early}
    reversal = {'E_wide_minus_deep': differences(early,WIDE,DEEP),
                'L_deep_minus_wide': differences(late,DEEP,WIDE)}
    contrasts = {name: differences(pooled,ADAPT,name) for name in (STATIC,SINGLE,NULL)}
    g2 = all(row[m]['mean'] >= 5-1e-10 for row in reversal.values() for m in ('completion','F_dino'))
    g3 = all(row['F_dino']['mean'] >= (5 if name == STATIC else 3)-1e-10
             and row['F_dino']['ci95'][0] > 0 for name,row in contrasts.items())
    examples = {}
    for desc, r, i, j in [('early', early, WIDE, DEEP), ('late', late, DEEP, WIDE),
                          ('static', pooled, ADAPT, STATIC), ('correction', pooled, ADAPT, SINGLE)]:
        k = int(np.argmin(r[i][:,2]-r[j][:,2]))
        examples[desc] = dict(index=k, first=i, second=j, first_dino=float(r[i][k,2]),
                              second_dino=float(r[j][k,2]))
    return dict(E=aggregate(early), L=aggregate(late), pooled=aggregate(pooled),
                reversal_pp=reversal, adaptive_minus_pp=contrasts,
                gate2=g2, gate3=bool(g3 and acc <= .85), utility_thresholds_met=g3,
                worst_paired_examples=examples)


def check_information(plans, costs, limit):
    """Check prefix consistency across all counterfactual packet times."""
    n = 0
    for plan in plans.values():
        prev, before = 0, (0,)*4
        for end, depths in plan:
            assert prev < end <= limit
            diff = [x-y for x,y in zip(depths,before)]
            assert set(diff) <= {0,1} and max(depths) <= 8
            if sum(diff):
                assert end-prev == costs[sum(diff)-1]
            else:
                assert end == next(t*costs[0] for t in ARRIVALS if t*costs[0] > prev)
            prev, before = end, depths
        prefixes = []
        for slot in ARRIVALS:
            end, _ = state(plan, slot, costs[0])
            prefix = [s for s in plan if s[0] <= end]
            assert all(t < slot*costs[0] for t,_ in prefix[:-1])
            for earlier in prefixes:
                assert earlier == prefix[:len(earlier)]
                n += 1
            prefixes.append(prefix)
    return n


def analyze(out, mode):
    import phase
    profile = json.loads((out/'gpu_latency_profile.json').read_text())
    seeds = list(range(48)) if mode == 'dev' else list(range(10000,10048))
    assert profile['seeds'] == seeds and profile['visible'] == '1'
    assert profile['gpu_elapsed_s'] < 900
    for v in profile['step'].values():
        assert len(v['samples_ns']) == 100
        assert np.median(v['samples_ns'])/1e6 == v['median_ms']
    scores = dict(np.load(out/'cache'/'scores.npz', allow_pickle=False))
    assert list(scores)==profile['score_keys']
    replay = Replay(out, profile, scores, mode)
    pair = scores['wrong_final'][:, ~np.eye(4,dtype=bool)]
    checks = dict(mode=mode, seed_sequence=seeds, split_matches=profile['seeds']==seeds,
                  dev_confirm_disjoint=(max(seeds)<10000 if mode=='dev' else min(seeds)>=10000),
                  confirm_evaluated=mode=='confirm', toy=toy(),
                  gpu={k:profile[k] for k in ('gpu','visible','warmup','timed','clock','ratios',
                                             'gpu_elapsed_s','peak_allocated_gib')},
                  profile_sha256=hashlib.sha256((out/'gpu_latency_profile.json').read_bytes()).hexdigest(),
                  score_sha256=hashlib.sha256((out/'cache'/'scores.npz').read_bytes()).hexdigest(),
                  calibration_held_out=all(not set(np.flatnonzero(FOLDS==i)).intersection(
                      np.flatnonzero(FOLDS!=i)) for i in range(4)),
                  no_arrival_leakage={}, dp={})
    with (out/'fidelity_cache.csv').open('w',newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['episode','action','endpoint','F_lat','F_dino'])
        for key,block in scores.items():
            if key != 'wrong_final':
                for seed, sample in zip(seeds,block):
                    for a, pair_scores in enumerate(sample, start=4-len(sample)):
                        writer.writerow([seed, a, key, *map(float,pair_scores)])
    summary = dict(mode=mode, n=len(seeds), bootstrap=dict(resamples=2000,seed=2303,
                   unit='episode', method='paired percentile, fixed cross-fitted predictions'),
                   priors={k:p.tolist() for k,p in PRIORS.items()}, forecast_acc=ACCS,
                   delay_pmf=dict(E=[.5,.5,0,0],L=[0,0,.5,.5]), arrivals=ARRIVALS,
                   arrival_ms=[(replay.setup+t*replay.unit)/TICKS for t in ARRIVALS],
                   deadline_ms=replay.deadline/TICKS, setup_ms=replay.setup/TICKS,
                   c_ms=[c/TICKS for c in replay.costs], decode_ms=replay.decode/TICKS,
                   renoise_ms=replay.edit/TICKS, ratios=profile['ratios'],
                   different_action_DINO_cosine=dict(mean=float(pair.mean()),min=float(pair.min()),
                                                     max=float(pair.max())),
                   depth_means=replay.true[:,:,1:].mean((0,1)).tolist(),
                   null_caps={str(k):v for k,v in replay.null_caps.items()},
                   correction_choices={str(k):v for k,v in replay.corrections.items()},
                   correction_counts=Counter(v.split('_')[0] for k,v in replay.corrections.items()
                                             if k[-1]=='best'),
                   completion_optimal={}, results={})
    all_plans = {}
    with (out/'per_unit_results.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['episode','prior','forecast_acc','regime','batch_mode','policy',*METRICS])
        for label,costs in [('sequential',[replay.unit]),('measured',replay.costs)]:
            plans, ceilings, diag = optimize(costs, replay.limit, replay.u)
            checks['dp'][label] = diag
            checks['no_arrival_leakage'][label] = dict(passed=True,
                prefix_pairs=check_information(plans, costs, replay.limit))
            all_plans[label] = {str(k):v for k,v in plans.items()}
            all_plans[label].update({WIDE:fixed(costs,True),DEEP:fixed(costs,False)})
            summary['completion_optimal'][label] = {}
            result = summary['results'][label] = {}
            for prior in PRIORS:
                result[prior] = {}
                ceiling = summary['completion_optimal'][label][prior] = {}
                for acc in ACCS:
                    ceiling[str(acc)] = dict(static=ceilings[prior,'completion',.5],
                        adaptive=sum(ceilings[prior,'completion',p] for p in (acc,1-acc))/2)
                    rows = [replay.evaluate(costs,prior,acc,r,plans) for r in range(2)]
                    result[prior][str(acc)] = summarize(*rows,acc)
                    for regime,group in zip('EL',rows):
                        for name in POLICIES:
                            for seed,values in zip(seeds,group[name]):
                                writer.writerow([seed,prior,acc,regime,label,name,*values])
    save(out/'schedules.json', dict(unit='0.5 ns', spines=all_plans))
    save(out/'sanity_check.json', checks)
    def cells(labels):
        return [summary['results'][label][prior][str(acc)] for label in labels
                for prior in PRIORS for acc in (.75,.85)]
    main = cells(['sequential','measured'])
    # Both priors must pass at the same realistic accuracy in each mode.
    def succeeds(labels, gates):
        return any(all(summary['results'][label][p][str(acc)][g] for label in labels
                       for p in PRIORS for g in gates) for acc in (.75,.85))
    summary['gates'] = dict(toy=checks['toy']['passed'], reversal=all(x['gate2'] for x in main),
        utility=succeeds(['sequential','measured'],['gate3']),
        measured_survival=succeeds(['measured'],['gate2','gate3']))
    summary['passed'] = all(summary['gates'].values())
    summary['kill'] = not summary['passed']
    print('Gates',summary['gates'], flush=True)
    phase_rows = phase.sweep(out,replay.unit,replay.edit,replay.u,replay.true[:,:,:,1])
    summary['phase_boundary'] = phase.summarize_phase(phase_rows,summary['results'],
                                                       profile['ratios'][-1],out)
    save(out/'summary.json', summary)
    from report import write_report
    write_report(out, summary, profile, checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['dev','confirm'], required=True)
    parser.add_argument('--reuse', action='store_true', help='CPU analysis of existing GPU evidence')
    args = parser.parse_args()
    if args.mode == 'confirm' and os.environ.get('R2_P3_CONFIRM') != 'YES':
        parser.error('confirmation requires explicit R2_P3_CONFIRM=YES')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '1':
        parser.error('requires CUDA_VISIBLE_DEVICES=1')
    out = HERE if args.mode == 'dev' else HERE/'confirm'
    out.mkdir(exist_ok=True)
    toy()
    if not args.reuse:
        if (out/'gpu_latency_profile.json').exists():
            parser.error('profile exists, preserve it and use --reuse')
        if args.mode=='confirm' and not (HERE/'dev_calibration.json').exists():
            parser.error('frozen dev calibration required')
        subprocess.run([sys.executable,'-B','-u',str(HERE/'measure.py'),args.mode],
                       cwd=HERE,check=True,timeout=855)
    analyze(out,args.mode)


if __name__ == '__main__':
    main()
