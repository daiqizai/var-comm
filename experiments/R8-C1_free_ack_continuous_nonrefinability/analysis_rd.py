"""Equal-subject estimands and a paired simultaneous bootstrap family."""
import numpy as np

NAMES = dict(CF='Classical-Fixed-DP', CA='Classical-ACK-DP', CO='Classical endpoint pair',
             NF='Neural-Fixed-Matryoshka', NA='Neural-ACK-Switched',
             NO='Neural endpoint pair', NP='Neural retrained placebo',
             shuffle='Neural shuffled', swap='Neural swapped')
DRAWS = 10000
BOOT = 80147

def endpoints(cells, mode):
    # Condition on the endpoint actually reached. Bayes gives (.7,.3)
    # for a short arrival and (.2,.8) for a long arrival.
    post = np.array([[.7,.2],[.3,.8]]) if mode!='NP' else np.array([[.4,.4],[.6,.6]])
    return (cells*post[...,None]).sum(-3)

def losses(ep,task):
    w = 4 if task=='four' else 1
    return (ep @ np.array([w,1.]) @ np.array([.4,.6]))/(w+1)

def gain(a,b):
    return 100*(1-a/b)

def statistics(data):
    # Each cell tensor is [seed,participant,H,endpoint,target].
    rng = np.random.default_rng(BOOT)
    idx = rng.integers(0,21,(DRAWS,21))
    weights = np.vstack((np.ones(21),np.eye(21)[idx].sum(1)))/21
    family,summary = {},{}
    for (task,r),models in data.items():
        ep = {k:endpoints(v,k) for k,v in models.items()}
        ls = {k:losses(v,task) for k,v in ep.items()}
        avg = {k:v.mean(0) for k,v in ls.items()}
        z = {k:weights@v for k,v in avg.items()}
        ng = gain(z['NA'],z['NF'])
        cg = gain(z['CA'],z['CF'])
        sh = gain(z['shuffle'],z['NF'])
        adv = gain(z['NA'],z['CA'])
        stats = dict(neural=ng,classical=cg,advantage=adv,increment=ng-cg,
                     placebo=gain(z['NP'],z['NF']),shuffle=sh,swap=gain(z['swap'],z['NF']),
                     removal_margin=.2*ng-sh)
        seed_adv = gain(weights@ls['NA'].T,weights@ls['CA'].T)
        for j,s in enumerate([11,29,47]):
            stats[f'seed{s}'] = seed_adv[:,j]
        for j,key in enumerate(('short_A','short_B','long_A','long_B')):
            def endpoint(k):
                return weights@ep[k].mean(0).reshape(21,4)[:,j]
            stats[key] = -gain(endpoint('NA'),endpoint('CA'))
        info = dict(loss={k:v.mean() for k,v in ls.items()},
                    endpoints={k:v.mean((0,1)).tolist() for k,v in ep.items()},
                    contrasts_pct={k:v[0] for k,v in stats.items()},
                    seed_wins=int((seed_adv[0]>0).sum()),
                    participant_wins=int((avg['NA']<avg['CA']).sum()),
                    removed_pct=100*(1-sh[0]/ng[0]) if ng[0]>0 else None)
        summary[f'{task}_{r}'] = info
        if task=='equal':
            family.update({f'{r}_{k}':v for k,v in stats.items()})
        elif task=='four':
            family[f'{r}_four_advantage'] = adv
    matrix = np.stack(list(family.values()),axis=1)
    se = matrix[1:].std(0,ddof=1)
    active = se>1e-12
    deviations = abs(matrix[1:,active]-matrix[0,active])/se[active]
    q = np.quantile(deviations.max(1),.95,method='higher')
    ci = {k:[x[0]-q*sd,x[0]+q*sd] for (k,x),sd in zip(family.items(),se)}
    return dict(panels=summary,bootstrap=dict(draws=DRAWS,seed=BOOT,critical=q,
                family_size=len(ci),simultaneous95_pct=ci))

def gates(s):
    ci = s['bootstrap']['simultaneous95_pct']
    verdict = {}
    for r in [128,256]:
        panel = s['panels'][f'equal_{r}']
        d = panel['contrasts_pct']
        def bounds(k):
            return ci[f'{r}_{k}']
        verdict[str(r)] = dict(
            G1=d['neural']>=5 and bounds('neural')[0]>=2,
            G2=d['advantage']>=3 and bounds('advantage')[0]>=1,
            G3_strong=d['increment']>=2 and bounds('increment')[0]>0,
            G3_positive=d['increment']>0,
            G4=all(d[k]<=3 and bounds(k)[1]<=3 for k in ['short_A','short_B','long_A','long_B']),
            G5=min(bounds('placebo'))>=-1 and max(bounds('placebo'))<=1 and
               panel['removed_pct'] is not None and panel['removed_pct']>=80,
            G6=panel['seed_wins']==3 and panel['participant_wins']>=15 and
               s['panels'][f'four_{r}']['contrasts_pct']['advantage']>0,
            G7=s['integrity']['passed'])
    verdict = {rate:{k:bool(v) for k,v in tests.items()} for rate,tests in verdict.items()}
    final = {}
    for i in range(1,8):
        ok = (any(v['G3_strong'] for v in verdict.values()) and
              all(v['G3_positive'] for v in verdict.values())) if i==3 else all(v[f'G{i}'] for v in verdict.values())
        final[f'C1-G{i}'] = 'PASS' if ok else 'FAIL'
    return dict(by_rate=verdict,gates=final,verdict='PASS' if set(final.values())=={'PASS'} else 'KILL')
