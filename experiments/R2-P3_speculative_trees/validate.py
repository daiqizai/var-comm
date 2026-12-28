"""Independent CPU checks for the dev run. No model inference or confirmation."""
import csv
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path
import os

os.environ['OMP_NUM_THREADS'] = '2'
import numpy as np
import torch
from scheduler import solve

HERE = Path(__file__).resolve().parent


def exhaustive():
    # Small non-unit, non-preemptive case with an interior packet crossing.
    # A plain tuple recursion independently checks the vectorized DP, allowing
    # idle for just one tick (a superset of waiting to the next observation).
    prior = np.array([.4,.25,.2,.15])
    costs = [3,4,6,7]
    arrival = [6,9,12]
    limit = 17
    reward = np.array([[0,.1,.8,1],[0,.15,.5,1],[0,.6,.7,1],[0,.2,.9,1]])*prior[:,None]
    errors = []
    for p in ([.1,.4,.5],[.75,.125,.125],[.5,.5,0],[0,0,1]):
        @lru_cache(None)
        def search(d,t):
            if t >= arrival[-1]:
                return 0.
            best = 0.
            for b in range(5):
                end = t+(costs[b-1] if b else 1)
                if end > limit:
                    continue
                for batch in combinations([i for i in range(4) if d[i]<3],b):
                    nxt = tuple(x+int(i in batch) for i,x in enumerate(d))
                    paid = sum(reward[i,min(3,k+(limit-end)//3)] for i,k in enumerate(nxt))
                    crossed = sum(q for a,q in zip(arrival,p) if t<a<=end)
                    best = max(best, paid*crossed+search(nxt,end))
            return best
        v = solve(costs,limit,np.array([p]),reward[None],(2,3,4))[0][0]
        errors.append(abs(v-search((0,)*4,0)))
    assert max(errors) < 1e-10
    return float(max(errors))


def check_cache():
    cache = torch.load(HERE/'cache'/'trajectories.pt', weights_only=True, map_location='cpu')
    assert cache['seeds'] == list(range(48))
    dims = {key:list(x.shape) for key,x in cache.items() if key!='seeds'}
    assert dims == dict(states=[9,48,5,4,64,64], predictions=[8,48,5,4,64,64], dino=[48,4,768])
    assert all(torch.isfinite(cache[key]).all() for key in dims)
    x = cache['states'][0]
    assert torch.equal(x, x[:,:1].expand_as(x))
    assert len(torch.unique(x[:,0].flatten(1),dim=0)) == 48
    scores = np.load(HERE/'cache'/'scores.npz',allow_pickle=False)
    target = cache['states'][-1,:,:4].float().flatten(2)
    for depth, x0 in enumerate(cache['predictions'],1):
        sim = torch.cosine_similarity(x0[:,:4].float().flatten(2),target,dim=2).clamp(0,1)
        np.testing.assert_allclose(sim.numpy(), scores[f'true_{depth}'][:,:,0],atol=3e-6)
    assert torch.allclose(cache['dino'].norm(dim=-1),torch.ones(48,4),atol=1e-5)
    return dims


def check_output():
    summary = json.loads((HERE/'summary.json').read_text())
    assert summary['mode']=='dev'
    groups = {}
    with (HERE/'per_unit_results.csv').open() as file:
        for row in csv.DictReader(file):
            key = tuple(row[k] for k in ('batch_mode','prior','forecast_acc','regime','policy'))
            i = int(row['episode'])
            assert i not in groups.setdefault(key,{})
            assert 0 < float(row['wall_ms']) <= summary['deadline_ms']+1e-9
            groups[key][i] = row
    assert len(groups)==2*2*3*2*7
    for (b,p,q,r,method),g in groups.items():
        assert set(g)==set(range(48))
        for metric,stat in summary['results'][b][p][q][r][method].items():
            assert abs(sum(float(row[metric]) for row in g.values())/48-stat['mean'])<1e-10
    # Recompute all 36 paired DINO intervals directly from serialized rows.
    draws = np.random.default_rng(2303).integers(48,size=(2000,48))
    checked = 0
    for b, priors in summary['results'].items():
        for p, forecasts in priors.items():
            for q, cell in forecasts.items():
                def pooled(name):
                    return np.array([[float(groups[b,p,q,r,name][i]['F_dino'])
                                      for i in range(48)] for r in 'EL']).mean(0)
                for method, stats in cell['adaptive_minus_pp'].items():
                    diff = 100*(pooled('Adaptive-DP-Tree')-pooled(method))
                    ci = np.quantile(diff[draws].mean(1),[.025,.975])
                    np.testing.assert_allclose(ci,stats['F_dino']['ci95'],atol=1e-10)
                    checked += 1
                # A full null or wrong-action prefix never counts as a hit.
                assert cell['pooled']['Action-Indep-Precomp']['completion']['mean']==0
                hit = cell['pooled']['Single-Path-Late-Correct']['completion']['mean']
                assert abs(hit-summary['priors'][p][0])<1e-10
    with (HERE/'phase_boundary.csv').open() as file:
        phase = list(csv.DictReader(file))
    for p in ('uniform','skewed'):
        data = [r for r in phase if r['prior']==p]
        assert data[0]['lo']=='1' and data[-1]['hi']=='4'
        assert all(a['hi']==b['lo'] for a,b in zip(data,data[1:]))
        for key,method in [('adaptive','Adaptive-DP-Tree'),('static','Best-Static-Anytime')]:
            v = summary['results']['sequential'][p]['0.85']['pooled'][method]['F_dino']['mean']
            assert abs(v-float(data[-1][key]))<1e-10
    return dict(per_unit_rows=len(groups)*48, phase_rows=len(phase), csv_matches_summary=True,
                bootstrap_intervals_verified=checked)


if __name__ == '__main__':
    file = HERE/'sanity_check.json'
    checks = json.loads(file.read_text())
    checks.update(independent_dp_max_error=exhaustive(), verified_cache_shapes=check_cache(),
                  verification=check_output())
    file.write_text(json.dumps(checks,indent=2)+'\n')
    print(checks['verification'])
