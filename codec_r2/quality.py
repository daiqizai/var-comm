"""Paired log-distortion summaries and clip bootstrap for the wire tables."""
import json, math, hashlib
from pathlib import Path
from collections import Counter
import numpy as np
from frozen import DATA, dump


def summarize(pairs):

    def a(k, i=0):
        return np.array([v[i][k] for v in pairs])

    def avg(x):
        return float(np.mean(x))

    def psnr(x):
        return 10 * np.log10(65025 / x)

    df, dh, nf = a('full_mse'), a('hold_mse'), a('next_full_mse')
    A = avg(np.log(dh / df))
    result = dict(n=len(pairs), A=A, full_db=avg(psnr(df)), base_bytes=avg(a('base_bytes')),
                  detail_bytes=avg(a('detail_bytes')), mono_bytes=avg(a('mono_bytes')),
                  base_bpp=avg(a('base_bytes')) / 8192)
    for i, name in enumerate(('map', 'lca')):
        d, n = a('base_map_mse', i), a('next_base_map_mse', i)
        L = avg(np.log(d / df))
        result[name] = dict(base_db=avg(psnr(d)), next_db=avg(psnr(n)), L=L,
                            L_over_A=L / A if A > 0 else None,
                            G_B=avg(np.maximum(0, np.log(n / nf))))
    gain = psnr(a('base_map_mse', 1)) - psnr(a('base_map_mse'))
    clips = a('name')
    clip_mean = [avg(gain[clips == name]) for name in np.unique(clips)]
    ci = np.percentile(
        np.random.default_rng(909).choice(clip_mean, (5000, len(clip_mean))).mean(1), [2.5, 97.5])
    result.update(gain_db=avg(gain), gain_clip_ci95=ci.tolist(), wins=int(
        (gain > 0).sum()), next_gain_db=result['lca']['next_db'] - result['map']['next_db'],
                  G_reduction=result['map']['G_B'] - result['lca']['G_B'])
    return result


def main():

    def read(name):
        return json.loads(Path(name).read_text())

    a, b = [read(file)['rows'] for file in ['source_cal_basemap_r2.json', 'source_cal_r2.json']]
    manifest = DATA / 'davis.json'
    records = read(manifest)['sequences']
    splits = {
        k: sorted(r['name'] for r in records if r['split'] == k)
        for k in ('fit', 'cal', 'test')
    }
    assert len(set(sum(splits.values(), []))) == len(records) == 90
    files = [f for r in records for f in r['files']]
    assert len(files) == len(set(files))
    for m in ('train_history.json', 'refine_history.json'):
        assert sorted(read(m)['fit']) == splits['fit']
    pairs = list(zip(a, b))
    assert len(a) == len(b) == 2400
    keys = {(r['name'], r['idx'], r['qp'], r['type'], r['t']) for r in a}
    assert len(keys) == len(a)
    assert sorted(set(r['name'] for r in a)) == splits['cal']
    for r, s in pairs:
        assert set(r) == set(s)
        for k in set(r) - {'base_map_mse', 'next_base_map_mse'}:
            assert r[k] == s[k], k
    groups = {'all': summarize(pairs)}
    for kind in ['P', 'I1', 'I2', 'I3']:
        g = [(r, s) for r, s in pairs if r['type'] == kind]
        groups[kind] = summarize(g)
        for idx in range(4):
            h = [(r, s) for r, s in g if r['idx'] == idx]
            groups[f'{kind}_{idx}'] = summarize(h)
            for q in (0, 12, 24, 36, 48, 63):
                groups[f'{kind}_{idx}_{q}'] = summarize([(r, s) for r, s in h if r['qp'] == q])
    dump(
        'quality_r2.json',
        dict(
            manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(), split_counts={
                k: len(v)
                for k, v in splits.items()
            }, distinct_paths=len(files), matching_rate_and_full_rows=2400, method=
            'Unweighted means over paired RGB8 rows. L/A divides mean logs. G_B averages positive next log ratios. Equal-weight clip percentile bootstrap, 5000 resamples. Group keys type_scale_QP.',
            groups=groups))
    for k in ['all', 'P', 'P_0', 'I1', 'I2', 'I3']:
        print(k, groups[k])


if __name__ == '__main__':
    main()
