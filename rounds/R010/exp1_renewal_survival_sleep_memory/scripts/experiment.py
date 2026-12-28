"""Calibration, subject-level predictions and the evaluation firewall."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from models import (ALL, CLASSICAL, FAST, SLOW, HS, CSI, LOCAL, TABLE, MIX, R, J,
                    CFG, W, EYE, fit, fit_regressions)
from wire import candidates, tx_stream, encode, decode, decode_local
from selftest import (alignment, causal_view, gates, persist, verify_processes,
                      write_json, source_hash)


def predictions(r, b, shift=False):
    """Only returned p,z enter the scoring stage. One packet for all eight ages."""
    modes = list(b['modes'])
    if shift:
        modes = [k for k in modes if b['modes'][k]['method'] in (CSI, TABLE)]
    outputs = {mode: [] for mode in [*modes, LOCAL]}
    truth = []
    rotated = np.roll(np.vstack([s[1] for s in r['segments']]), r['valid']//2, axis=0)
    pos = 0
    for x, e, y in r['segments']:
        wrong = rotated[pos:pos+len(e)]
        pos += len(e)
        if len(y) < 24:
            continue
        tx = tx_stream(x, b)
        for t in range(16, len(y)-7, 8):
            views = [causal_view(wrong if shift else e, t, h) for h in range(8)]
            truth.append((y[t:t+8], y[t:t+8] != y[t-1:t+7], x[t:t+8, :10]))
            outputs[LOCAL].extend(decode_local(view, b) for view in views)
            for mode in modes:
                packet = encode(tx, t, mode, b)
                outputs[mode].extend(decode(packet, view, b) for view in views)
    y, changed, z = map(np.stack, zip(*truth))
    den = ((z-b['eeg']['mu'][:10])**2).sum(2)
    losses = {}
    for mode, items in outputs.items():
        p, zh = map(np.stack, zip(*items))
        p = p.reshape(*y.shape, 5)
        assert np.isfinite(p).all() and np.allclose(p.sum(2), 1) and np.isfinite(zh).all()
        losses[mode] = np.stack((((p-EYE[y])**2).sum(2),
                                 ((zh.reshape(z.shape)-z)**2).sum(2), p.argmax(2)), axis=-1)
    return dict(y=y, changed=changed, den=den, losses=losses)


def calibration_row(r, b):
    d = predictions(r, b)
    return {k: (loss[:, :, 0].mean(0), loss[:, :, 1].mean(0), d['den'].mean(0))
            for k, loss in d['losses'].items()}


def cal_score(rows, mode, channel):
    vals = []
    for row in rows:
        bs, err, den = row[mode]
        w = W[channel]
        vals.append([bs@w, (err@w)/(den@w)])
    return np.mean(vals, axis=0).tolist()


def lookup(b):
    return {(a['size'], a['method'], a['hint']): k for k, a in b['modes'].items()}


def select(b, groups, rows):
    selected, search = {}, {}
    for name, modes in groups.items():
        scores = {k: cal_score(rows, k, b['modes'][k]['hint']) for k in modes}
        winner = min(scores, key=scores.get)
        selected[winner] = b['modes'][winner]
        search[name] = dict(winner=winner, Brier_NMSE=scores[winner], candidates=len(modes))
        if selected[winner]['method'] in (HS, CSI):
            search[name]['grid'] = [dict(mode=k, layout=b['modes'][k], Brier_NMSE=v)
                                    for k, v in scores.items()]
    b['modes'] = selected
    used = {v['reg'] for v in selected.values()}
    b['regression'] = {k: v for k, v in b['regression'].items() if k in used}
    codes = lookup(b)
    locks = {}
    for size in CFG['budgets']:
        scores = {}
        for m in ALL:
            vals = []
            for s in [R, J]:
                mode = LOCAL if m == LOCAL else codes[size, m, s if m in (HS, CSI) else MIX]
                vals.append(cal_score(rows, mode, s)[0])
            scores[m] = sum(vals)/2
        locks[str(size)] = dict(method=min(CLASSICAL, key=scores.get), mixture_Brier=scores)
    return dict(layout_search=search, locked_classical=locks, choices=selected)


def audit_rows(rows, b):
    ids = lookup(b)
    report = {}
    for size in CFG['budgets']:
        f, l = [ids[size, m, MIX] for m in (FAST, SLOW)]
        bs = {key: np.mean([row[mode][0] for row in rows], axis=0)
              for key, mode in [(FAST, f), (SLOW, l), (LOCAL, LOCAL)]}
        d = bs[SLOW]-bs[FAST]
        report[str(size)] = dict(Brier={k: v.tolist() for k, v in bs.items()},
                                 d=d.tolist(), D_R=float(d@W[R]), D_J=float(d@W[J]),
                                 crosses=bool(d.min() < 0 < d.max()))
    return report


def prepare(data, workers, manifest_hash):
    counts = alignment(data)
    b, training = fit(data['dev_train'])
    groups = {}
    for size in CFG['budgets']:
        i = 0
        for name, layouts in candidates(size).items():
            groups[name] = []
            for layout in layouts:
                i += 1
                assert i <= 255
                key = f'{size}-{i}'
                b['modes'][key] = layout
                groups[name].append(key)
    fit_regressions(b, training, b['modes'].values())
    pre = gates(b, data['dev_train'][0])
    print('All candidate packet and causal gates passed. Calibrating.', flush=True)
    with ProcessPoolExecutor(workers) as pool:
        cal = list(pool.map(partial(calibration_row, b=b), data['dev_cal']))
    decisions = select(b, groups, cal)
    b, sha = persist(b)
    verify_processes(sha)
    tests = gates(b, data['dev_cal'][0])
    reduced = dict(b, modes={k: v for k, v in b['modes'].items() if v['method'] in (FAST, SLOW)})
    with ProcessPoolExecutor(workers) as pool:
        train = list(pool.map(partial(calibration_row, b=reduced), data['dev_train']))
    audit = {p: audit_rows(rows, b) for p, rows in [('dev_train', train), ('dev_cal', cal)]}
    summary = dict(config=CFG, counts=counts, manifest_sha256=manifest_hash, source=source_hash(),
                   frozen_sha256=sha, calibration=decisions, preaudit=audit,
                   selftest=dict(status='PASS', aligned_48=True, candidates=pre, frozen=tests,
                                 cross_process_reload=True), unlock_holdout=False, status='PRE_EVAL')
    write_json('dev_summary.json', summary)
    return b, summary
