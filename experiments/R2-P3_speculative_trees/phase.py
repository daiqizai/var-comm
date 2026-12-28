"""Parametric batching and correction analysis, conditional on the dev curves."""
import csv
import hashlib
import os
from fractions import Fraction
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scheduler import ARRIVALS


def intervals(slack):
    # Since the last possible wait, time equals an integer base plus q+n*delta.
    # q <= 10 batch launches, n <= 3q additional branches. Decisions change
    # only on packet boundaries or when another post step becomes feasible.
    roots = {Fraction(0), Fraction(1)}
    for q in range(1, 11):
        for n in range(1, 3*q+1):
            for m in range(13-q):
                for margin in (Fraction(0), slack):
                    x = (m+margin)/n
                    if x <= 1:
                        roots.add(x)
    last = None
    for x in sorted(roots):
        if last is not None:
            yield last, x, (last+x)/2
        yield x, x, x
        last = x


def point(args):
    from run_experiment import FOLDS, PRIORS, optimize, state
    (lo, hi, x), slack, train, test = args
    # Common denominator represents all costs without time rounding.
    unit = x.denominator*slack.denominator
    costs = [int(unit*(1+i*x)) for i in range(4)]
    limit = int((12+slack)*unit)
    plans, _, _ = optimize(costs, limit, train, (.85,), False)
    rows = []
    for name, prior in PRIORS.items():
        per_policy = []
        for informed in (False, True):
            result = np.zeros(48)
            for f in range(4):
                for p in ((.85, 1-.85) if informed else (.5,)):
                    plan = plans[name, f, p]
                    for t in ARRIVALS:
                        end, d = state(plan, t, unit)
                        left = (limit-end)//unit
                        weight = ((p if t < 9 else 1-p)/4 if informed else .25)
                        for a in range(4):
                            k = min(8, d[a]+left)
                            result[f::4] += weight*prior[a]*test[f::4,a,k]
            per_policy.append(float(result.mean()))
        static, adaptive = per_policy
        rows.append(dict(prior=name, lo=str(1+3*lo), hi=str(1+3*hi), point=lo==hi,
                         adaptive=adaptive, static=static, advantage_pp=100*(adaptive-static)))
    return rows


def sweep(out, unit, edit, train, test):
    from run_experiment import PRIORS
    slack = Fraction(edit,unit)
    args = [(interval,slack,train,test) for interval in intervals(slack)]
    # Cache only phase calculations, keyed by all inputs and implementation.
    root = Path(__file__).resolve().parent
    tag = hashlib.sha256(np.array(train).tobytes()+test.tobytes()+str(slack).encode())
    for file in ('phase.py', 'run_experiment.py', 'scheduler.py'):
        tag.update((root/file).read_bytes())
    cache = out/'cache'/('phase-'+tag.hexdigest()+'.csv')
    if cache.exists():
        with cache.open() as file:
            rows = list(csv.DictReader(file))
        for r in rows:
            for key in ['adaptive','static','advantage_pp']:
                r[key] = float(r[key])
            r['point'] = r['point']=='True'
    else:
        with get_context('fork').Pool(3) as workers:
            rows = [r for pair in workers.map(point, args, chunksize=2) for r in pair]
        with cache.open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    # At e=0 a miss restarts at the original noise and a hit is perfect.
    for row in rows:
        prior = PRIORS[row['prior']]
        base = prior[0] + sum(pa*test[:,a,[6,5,3,2]].mean() for a,pa in enumerate(prior) if a)
        row.update(base=float(base), tie_e=float((row['adaptive']-base)/(1-base)),
                   max_e_for_3pp=float((row['adaptive']-.03-base)/(1-base)))
    with (out/'phase_boundary.csv').open('w',newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def summarize_phase(rows, summary, ratio, out):
    stats = {}
    for name in ('uniform','skewed'):
        data = [r for r in rows if r['prior']==name]
        real = summary['measured'][name]['0.85']['pooled']
        adapt = real['Adaptive-DP-Tree']['F_dino']['mean']
        correction = real['Single-Path-Late-Correct']['F_dino']['mean']
        null = real['Action-Indep-Precomp']['F_dino']['mean']
        base = data[0]['base']
        eta = (correction-base)/(1-base)
        for row in data:
            row['ok'] = (row['advantage_pp'] >= 5 and row['max_e_for_3pp'] >= 0
                         and row['adaptive']-null >= .03)
        stats[name] = dict(measured_ratio=ratio, measured_tie_e=(adapt-base)/(1-base),
                           measured_max_e_for_3pp=(adapt-.03-base)/(1-base),
                           measured_correction_e=eta, measured_restart=base,
                           largest_adaptive_static_pp=max(r['advantage_pp'] for r in data),
                           any_mean_gate3_region=any(r['ok'] for r in data),
                           sweep_tie_e_range=[min(r['tie_e'] for r in data),
                                              max(r['tie_e'] for r in data)])
    plot(out, rows, stats)
    return stats


def plot(out, rows, stats):
    os.environ['MPLCONFIGDIR'] = str(out/'.cache'/'mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2,2, figsize=(10,6.4), sharex=True, sharey='row',
                             height_ratios=[2,1], layout='constrained')
    for col,(name,stat) in enumerate(stats.items()):
        top, bottom = axes[:,col]
        data = [r for r in rows if r['prior']==name and not r['point']]
        edges = [float(Fraction(r['lo'])) for r in data]+[4.]
        y = [r['tie_e'] for r in data]
        top.stairs(y, edges, fill=True, color='#c6e7ec', baseline=0)
        top.stairs(y, edges, color='#00586b', linewidth=2, baseline=None, label='DINO tie')
        top.stairs([r['max_e_for_3pp'] for r in data], edges, color='#884000', baseline=None,
                   linestyle='--', label='Tree leads by 3 pp')
        top.scatter(stat['measured_ratio'],stat['measured_correction_e'], s=72, marker='D',
                    facecolors='#6d3184', edgecolors='white', zorder=3, label='A800 and actual repair')
        top.set(title=name.capitalize()+' action prior', ylim=(0,1))
        top.text(.97,.9,'Correction wins',ha='right',transform=top.transAxes)
        top.text(.04,.05,'Tree wins',transform=top.transAxes)
        bottom.stairs([r['advantage_pp'] for r in data], edges, color='#00586b', baseline=None)
        bottom.axhline(5, ls='--', c='#884000', label='5 pp gate')
        bottom.set(xlabel='Batch-cost ratio  c(4) / c(1)', xlim=(1,4))
        for ax in (top,bottom):
            ax.spines[['right','top']].set_visible(False)
            ax.grid(axis='y', alpha=.25)
    axes[0,0].set_ylabel('Correction efficiency')
    axes[1,0].set_ylabel('Tree − static\nDINO (pp)')
    axes[0,0].legend(loc='upper center', bbox_to_anchor=(1,1.33), ncol=3, frameon=False)
    axes[1,0].legend(frameon=False, loc='center right')
    fig.savefig(out/'phase_diagram.png', dpi=180)
    plt.close(fig)
