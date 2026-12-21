"""Assemble only complete verified runs and compare rate-distortion over common support."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import PchipInterpolator

from frozen import names, dump, endpoint
from prog_weights import DEFAULT, install, PREFIXES
from prog_wire import QPS, digest

ROOT = Path('runtime/prog')
METHODS = ('frozen', 'lca', 'prog')
KINDS = ('P', 'I1', 'I2', 'I3')
ALTS = ('full', 'base')


def read(path):
    return json.loads(Path(path).read_text())


def weights_audit():
    result = {}
    original = endpoint('cpu')
    tuned = endpoint('cpu')
    step = install(DEFAULT, tuned)
    for k, a, b, prefix in zip(('I', 'P'), original, tuned, PREFIXES):
        old, new = a.state_dict(), b.state_dict()
        assert old.keys() == new.keys()
        count = Counter()
        for key, value in new.items():
            assert torch.isfinite(value).all()
            if key.startswith(prefix):
                count[key.split('.')[0]] += int(torch.count_nonzero(value != old[key]))
            else:
                assert torch.equal(old[key], value), key
        assert min(count.values()) > 0
        for attr in ('bit_estimator_z', 'gaussian_encoder'):
            for t, u in zip(getattr(a, attr).get_cdf_info(), getattr(b, attr).get_cdf_info()):
                assert np.array_equal(t, u)
        result[k] = dict(parameters=sum(v.numel() for v in b.parameters()),
                         tuned=sum(v.numel() for n, v in b.named_parameters()
                                   if n.startswith(prefix)),
                         changed_by_module=dict(count),
                         frozen_identical=True,
                         cdfs_identical=True)
    return dict(nets=result,
                step=step,
                added_parameters=0,
                checkpoint_sha256=digest(DEFAULT),
                tables_sha256=digest('checkpoints/frozen_cdf.npz'))


def assemble(info):
    rows, runs = [], []
    env = {}
    for name in names('cal'):
        data = read(ROOT / f'{name}.json')
        assert data['sha256'] == info['checkpoint_sha256'] and data['step'] == info['step']
        assert len(data['rows']) == 120
        assert [(r['name'], r['idx'], r['qp'])
                for r in data['runs']] == [(name, idx, q) for idx in range(4) for q in QPS]
        hw = {k: data[k] for k in ('gpu', 'threads', 'torch_version')}
        assert not env or env == hw
        env = hw
        rows.extend(data['rows'])
        runs.extend(data['runs'])
    env['cpu'] = next(
        s.split(':')[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines()
        if s.startswith('model name'))
    summary = {}
    for direction, counts in [('gpu_to_cpu', dict(mono=7, split=5, base=5, after_base=5)),
                              ('cpu_to_gpu', dict(split=4, base=4, after_base=4))]:
        sums = Counter()
        for event in runs:
            v = event[direction]
            assert v['checked'] == counts
            assert v['invalid_terminations'] == v['guard_rejects'] == v['silent_drift'] == 0
            sums.update(v['checked'])
        summary[direction] = dict(exact=sum(sums.values()),
                                  checks=dict(sums),
                                  invalid_terminations=0,
                                  guard_rejects=0,
                                  silent_drift=0)
    return rows, dict(env=env, summary=summary, runs=runs)


def measure(rows):

    def col(key):
        return np.array([x[key] for x in rows], dtype=float)

    total = col('base_bytes') + col('detail_bytes')
    full, base = col('full_mse'), col('base_map_mse')
    return dict(n=len(rows),
                bytes=float(total.mean()),
                base_bytes=float(col('base_bytes').mean()),
                base_share=float(col('base_bytes').sum() / total.sum()),
                full=float((10 * np.log10(65025 / full)).mean()),
                base=float((10 * np.log10(65025 / base)).mean()),
                L=float(np.log(base / full).mean()),
                next_base=float((10 * np.log10(65025 / col('next_base_map_mse'))).mean()))


def integrate(ax, ay, bx, by):
    a, b = np.argsort(ax), np.argsort(bx)
    x, y = ax[a], bx[b]
    lo, hi = max(x[0], y[0]), min(x[-1], y[-1])
    if hi <= lo or min(np.diff(x).min(), np.diff(y).min()) <= 0:
        return None
    f = PchipInterpolator(x, ay[a]).integrate(lo, hi)
    g = PchipInterpolator(y, by[b]).integrate(lo, hi)
    return float((g - f) / (hi - lo))


def bd(curves, key):

    def data(method, column):
        return np.array([r[column] for r in curves[method]])

    x, y = [np.log(data(m, 'bytes')) for m in ('frozen', key)]
    out = {}
    for side in ALTS:
        u, v = [data(m, side) for m in ('frozen', key)]
        db = integrate(x, u, y, v)
        dr = integrate(u, x, v, y)
        out[side] = dict(bd_psnr_db=db,
                         bd_rate_pct=None if dr is None else 100 * np.expm1(dr),
                         monotone=bool(
                             np.all(np.diff(u) > 0) and np.all(np.diff(v) > 0)
                             and np.all(np.diff(x) > 0) and np.all(np.diff(y) > 0)))
    return out


def matched_gap(curves):
    # Integrate both log distortion gaps on exactly the same log-byte interval.
    series = [curves[m] for m in ('frozen', 'prog')]
    x, y = [np.log([v['bytes'] for v in entries]) for entries in series]
    a, b = [np.array([v['L'] for v in entries]) for entries in series]
    baseline = -integrate(x, a, y, np.zeros_like(b))
    tuned = integrate(x, np.zeros_like(a), y, b)
    return dict(frozen=baseline, prog=tuned, reduction_pct=100 * (1 - tuned / baseline))


def compare(tables):
    means = {m: measure(rows) for m, rows in tables.items()}
    curves = {
        m: [measure([v for v in rows if v['qp'] == q]) for q in QPS]
        for m, rows in tables.items()
    }
    rates = [100 * (a['bytes'] / b['bytes'] - 1) for a, b in zip(curves['prog'], curves['frozen'])]
    return dict(means=means,
                curves=curves,
                prog_byte_delta_pct=rates,
                matched_L=matched_gap(curves),
                bd_vs_frozen={m: bd(curves, m)
                              for m in METHODS[1:]},
                prog_L_reduction_pct=100 * (1 - means['prog']['L'] / means['frozen']['L']))


def summarize(tables):
    groups = {'all': compare(tables)}
    for kind in (*KINDS, 'I', 'all'):
        for idx in (None, 0, 1, 2, 3):

            def keep(r):
                return ((kind == 'all' or r['type'].startswith(kind))
                        and (idx is None or r['idx'] == idx))

            key = kind if idx is None else f'{kind}_{idx}'
            groups[key] = compare({m: list(filter(keep, rows)) for m, rows in tables.items()})
    strat = {}
    for m in METHODS[1:]:
        strat[m] = {}
        for side in ALTS:
            entries = [
                groups[f'{kind}_{idx}']['bd_vs_frozen'][m][side] for kind in (*KINDS, 'P')
                for idx in range(4)
            ]
            strat[m][side] = {
                k: float(np.mean([e[k] for e in entries]))
                for k in ('bd_rate_pct', 'bd_psnr_db')
            }
    return groups, strat


def paired_uncertainty(tables):
    # Keep every scale, cut, time and QP of the same clip together.
    vals = []
    for name in names('cal'):
        clips = [[r for r in rows if r['name'] == name] for rows in tables.values()]
        m = [measure(clip) for clip in clips]
        vals.append([
            m[2]['base'] - m[0]['base'], m[2]['full'] - m[0]['full'], m[1]['base'] - m[0]['base'],
            m[0]['L'], m[2]['L']
        ])
    estimates = np.array(vals)[np.random.default_rng(119).integers(0, 20, (10000, 20))].mean(1)
    bootstrap = np.column_stack((estimates[:, :3], 100 * (1 - estimates[:, 4] / estimates[:, 3])))
    return dict(method='Fixed-QP clip-paired means, percentile 95%, 10000 draws, seed 119',
                columns=['prog_base_db', 'prog_full_db', 'lca_base_db', 'prog_L_reduction_pct'],
                intervals=np.percentile(bootstrap, [2.5, 97.5], axis=0).T.tolist())


def main():
    torch.set_num_threads(2)
    info = weights_audit()
    history = read('prog_training_r2.json')
    assert history['fit'] == read('prog_lambda_r2.json')['fit'] == names('fit')
    assert info['step'] == history['steps'] == history['history'][-1]['step']
    assert set(history['fit']).isdisjoint(names('cal'))
    match = read('prog_match_r2.json')
    assert match['fit'] == history['fit']
    assert match['offsets'] == torch.load(DEFAULT, map_location='cpu',
                                          weights_only=True)['intra_qp_offsets']
    prog, wire = assemble(info)
    ctrl, lca = read('source_cal_basemap_r2.json'), read('source_cal_r2.json')
    tables = dict(frozen=ctrl['rows'], lca=lca['rows'], prog=prog)
    assert all(len(v) == 2400 for v in tables.values())
    seen = set()
    for a, b, c in zip(*tables.values()):
        assert set(a) == set(b) == set(c)
        keys = ('name', 'idx', 'qp', 'type', 't')
        key = tuple(a[k] for k in keys)
        assert key not in seen and all(a[k] == b[k] == c[k] for k in keys)
        assert all(a[k] == b[k] for k in a if 'base_map' not in k)
        seen.add(key)
    dump(
        'source_cal_prog_r2.json',
        dict(size=[256, 256],
             header_bytes=4,
             fixed=True,
             rows=[{
                 k: v[k]
                 for k in a
             } for a, v in zip(ctrl['rows'], prog)]))
    groups, strat = summarize(tables)
    print('Stratified', strat)
    for kind in ('all', 'P', 'I1', 'I2', 'I3', 'all_0', 'P_0', 'I1_0', 'I2_0', 'I3_0'):
        g = groups[kind]
        print(kind, g['bd_vs_frozen']['prog'], g['prog_L_reduction_pct'], g['prog_byte_delta_pct'])
    dump(
        'prog_codec_audit_r2.json',
        dict(weights=info,
             wire=wire,
             qps=QPS,
             cal=names('cal'),
             fit=history['fit'],
             metrics=groups,
             fixed_qp_ci=paired_uncertainty(tables),
             stratified_bd_vs_frozen=strat,
             method='PCHIP over common PSNR or natural log of mean split bytes, no extrapolation. '
             'RGB8 dB averaged over rows per QP. Stratified BD averages per-scale and per-cut '
             'metrics with twice the weight for P. L is mean natural log of Base/Full MSE.'))


if __name__ == '__main__':
    main()
