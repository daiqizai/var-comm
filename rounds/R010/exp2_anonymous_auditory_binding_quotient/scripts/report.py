"""Cluster inference, exact erasure expectations and public, ID-free tables."""
import csv
from hashlib import sha256
import json
import platform

import numpy as np
import scipy
import soundfile

import evaluate as ev
import wire


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def group_table(arrays, mask):
    counts = mask.sum(1)
    valid = counts > 0
    means = {}
    if valid.any():
        for name, x in arrays.items():
            group = (x*mask[..., None]).sum(1)[valid] / counts[valid, None]
            means[name] = ev.metrics(group)
    return dict(pairs=int(valid.sum()), trials=int(counts.sum()), metrics=means)


def bootstrap(main, model):
    cfg = model['protocol']['bootstrap']
    n = 34
    draws = np.random.default_rng(cfg['seed']).integers(n, size=(cfg['draws'], n))
    counts = np.zeros((len(draws), n))
    np.add.at(counts, (np.arange(len(draws))[:, None], draws), 1)
    weights = np.vstack((np.ones(n)/n, (1-np.eye(n))/(n-1), counts/n))
    means = {name: weights @ x.mean(1)[:, :4] for name, x in main.items()}

    def summarize(v):
        ordered = np.sort(v[n+1:])
        return dict(mean=float(v[0]), LOO_min=float(v[1:n+1].min()),
                    **{key:float(ordered[i-1]) for key, i in cfg['order'].items()})

    def comparison(proposal, opponents):
        # Each statistic gets the most adverse competitor in each replicate.
        p = means[proposal]
        best_error = np.minimum.reduce([means[o][:, 0] for o in opponents])
        best_awr = np.maximum.reduce([means[o][:, 1] for o in opponents])
        best_mel = np.minimum.reduce([means[o][:, 3] for o in opponents])
        return dict(opponents=opponents, binding_gain=summarize(best_error-p[:, 0]),
                    attributed_gain=summarize(p[:, 1]-best_awr),
                    relative_nmse_gain=summarize(1-p[:, 3]/best_mel))

    out = {}
    classical = wire.CLASSICAL+[wire.OPT]
    for name in wire.LEARNED:
        k = model['layouts'][name]['k']
        same = [c for c in classical if model['layouts'][c]['k'] == k]
        out[name] = dict(locked=comparison(name, [model['primary_classical']]),
                         same_k_envelope=comparison(name, same),
                         all_classical_envelope=comparison(name, classical),
                         zero_byte=comparison(name, [c for c in classical if model['layouts'][c]['k']==0]),
                         low_rate=comparison(name, [c for c in classical if 4 <= model['layouts'][c]['k'] <= 16]))
    levels = {name:{key:summarize(x[:, j]) for j,key in enumerate(ev.METRICS)}
              for name,x in means.items()}
    return out, levels


def channel(main, model):
    cfg = model['protocol']['channel']
    p = cfg['marginal']
    w = model['utility_weights']
    rows, opt = [], []
    for joint in cfg['joint']:
        single = p-joint
        neither = max(0., 1-2*p+joint)
        assert abs(2*single+joint+neither-1) < 1e-12
        scan = []
        for name, x in main.items():
            s = model['layouts'][name]
            ber, attributed, total, nmse, t1, t2 = x.mean(1).mean(0)[:6]
            # Missing Mel vectors are zero-filled and each physical target appears
            # with marginal p. This expectation retains the full trial denominator.
            recall = joint*attributed + single*(t1+t2)
            distortion = 1-p+p*nmse
            risk = joint*ber
            utility = recall - w['binding']*risk - w['nmse']*distortion
            scan.append(dict(p11=joint, p10=single, p01=single, p00=neither, method=name,
                             k=s['k'], acoustic=s['acoustic'], content=s['content'],
                             attributed_word_recall=recall, total_word_recall=p*total,
                             binding_error=ber, joint_binding_error=risk, mel_nmse=distortion,
                             received_mel_nmse=nmse, utility=utility))
        cost = np.array([[-r['attributed_word_recall'], r['joint_binding_error'], r['mel_nmse']]
                         for r in scan]).round(13)
        for r, point in zip(scan, cost):
            r['pareto'] = bool(not np.any((cost <= point).all(1) & (cost < point).any(1)))
        def best(options):
            b = max(options, key=lambda r: (r['utility'], -r['k']))
            return dict(method=b['method'], k=b['k'], utility=b['utility'])
        opt.append(dict(p11=joint, learned=best([r for r in scan if r['method'] in wire.LEARNED]),
                        overall=best(scan)))
        rows.extend(scan)
    trends = {}
    for family in ['learned','overall']:
        ks = [x[family]['k'] for x in opt]
        trends[family] = dict(k_star=ks, changed_endpoints=ks[0]!=ks[-1],
                              nondecreasing=ks==sorted(ks), strictly_increasing=bool((np.diff(ks)>0).all()))
    return dict(optima=opt, trends=trends, rows=rows)


def decide(boot, model, swap):
    g = model['protocol']['gates']
    chosen = model['candidate']
    checks = {}
    for group, x in boot[chosen].items():
        checks[group] = dict(mes=x['binding_gain']['mean'] >= g['binding_gain'],
                             positive_lcb=x['binding_gain'][g['strict_lcb']] > 0,
                             words=x['attributed_gain']['mean'] >= -g['max_attributed_loss'],
                             mel=x['relative_nmse_gain']['mean'] >= -g['max_relative_nmse_increase'])
    checks['intervention'] = dict(candidate=swap[chosen]['within_tolerance'])
    return checks, all(all(c.values()) for c in checks.values())


def deliver(splits, data, model, audit, dest):
    cfg = model['protocol']
    tx = wire.prepare_tx(data, model)
    layouts = model['layouts']
    cal = list(ev.cases(splits['dev_cal'], data, tx))
    for name, spec in layouts.items():
        replay = ev.metrics(ev.measure(cal, model, spec))
        for key, v in replay.items():
            assert abs(model['cal_metrics'][name][key]-v) < 1e-12
    print('Locked cal replay verified', model['primary_classical'], model['candidate'], flush=True)
    pair_rows, rates, tables, swap = [], [], {}, {}
    mask = np.random.default_rng(cfg['swap_seed']).random(34*16) < .5
    for split in ['dev_eval', 'cross_gender_diag']:
        pairs = splits[split]
        corpus = list(ev.cases(pairs, data, tx))
        arrays = {}
        for name, spec in layouts.items():
            x = ev.measure(corpus, model, spec, channel=split=='dev_eval').reshape(len(pairs), 16, -1)
            arrays[name] = x
            common = dict(split=split, method=name, k=spec['k'], acoustic=spec['acoustic'],
                          content=spec['content'])
            rates.append(dict(**common, **ev.metrics(x.mean(1))))
            for p, group in zip(pairs, x):
                pair_rows.append(dict(**common, pair_id=p['pair_id'], gender=p['gender_a']+p['gender_b'],
                                      trials=len(group), **ev.metrics(group)))
            if split == 'dev_eval':
                altered = ev.measure(corpus, model, spec, swap=mask)
                assert np.array_equal(altered[:, 2], x.reshape(-1, x.shape[-1])[:, 2])
                before = ev.measure(corpus, model, spec, swap=mask, before=True)
                assert np.allclose(before[:, 2], altered[:, 2], atol=1e-14, rtol=0)
                rate = float(altered[:, 0].mean())
                swap[name] = dict(clean=ev.metrics(x)['binding_error'], binding_error=rate,
                                  within_tolerance=abs(rate-.5) <= cfg['swap_tolerance'],
                                  attributed_word_recall=float(altered[:, 1].mean()),
                                  before_sort_binding_error=float(before[:, 0].mean()))
        all_trials = np.ones((len(pairs), 16), bool)
        tables[split] = group_table(arrays, all_trials)
        if split == 'dev_eval':
            main = arrays
            for g in ('FF', 'MM'):
                tables[g] = group_table(main, all_trials & np.array([p['gender_a']==g[0] for p in pairs])[:, None])
            a, b = [np.array([[t['cross_chapter_'+s] for t in p['trials']] for p in pairs]) for s in 'ab']
            for key, condition in [('cross_any', a|b), ('cross_both', a&b), ('cross_a_only', a&~b),
                                   ('cross_b_only', b&~a), ('same_chapter', ~(a|b))]:
                tables[key] = group_table(main, condition)
    audit['blank_text_decisions_verified'] = len(main)*34*16
    audit['calibration_replay_verified'] = True
    boot, levels = bootstrap(main, model)
    checks, unlock = decide(boot, model, swap)
    scan = channel(main, model)
    write_csv(dest/'per_pair_metrics.csv', pair_rows)
    write_csv(dest/'signature_rate_curve.csv', rates)
    write_csv(dest/'channel_correlation_pareto.csv', scan['rows'])
    import plot
    figure = plot.draw(scan['rows'], dest)
    root = dest.parent
    files = [*sorted((root/'scripts').glob('*.py')), root/'configs/protocol.json']
    result = dict(config=cfg, selftest=audit, dev_cal={k:model[k] for k in (
        'layouts','cal_metrics','primary_classical','candidate','classical_layouts_searched',
        'best_by_family','utility_weights')}, tables=tables, bootstrap=boot, bootstrap_levels=levels,
        channel_correlation=scan, figure=figure, gates=checks, unlock_holdout=unlock,
        source_sha256={str(p.relative_to(root)):digest(p) for p in files},
        output_sha256={p.name:digest(p) for p in sorted(dest.iterdir()) if p.name!='dev_summary.json'},
        versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                      soundfile=soundfile.__version__))
    result[ev.SWAP] = dict(swapped_trials=int(mask.sum()), trials=len(mask), methods=swap)
    (dest/'dev_summary.json').write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+'\n')
    assert all(p.stat().st_size < 1400000 for p in dest.iterdir())
    print('Decision', checks, 'unlock_holdout', unlock)
