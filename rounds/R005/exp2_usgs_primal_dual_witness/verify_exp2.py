"""Independent truth, packet replay, denominators and paired count resampling."""
import base64
import binascii
import gzip
import json
import multiprocessing as mp
import struct
import time
from pathlib import Path
import numpy as np
from scipy.ndimage import label
from inputs import (arguments, tiles, bins, levels, windows, TEST, PRIOR, traces, BOOT, CHANNELS,
                    DEV_HASH)
from experiment import METHODS, TRAD, decode, reuse
from wire import receive, encode

HERE = Path(__file__).parent


def crossing(a, eight):
    ids, _ = label(a, np.ones((3, 3)) if eight else None)
    return bool(set(ids[:, 0]).intersection(ids[:, -1])-{0})


def truth_by_components(field, q, ab):
    truth = []
    for i, j, a, b in q:
        rect = field[i:a, j:b].astype(np.float64)
        row = []
        for h in levels(*ab):
            low = crossing(rect <= h, False)
            assert low != crossing(rect.T > h, True)
            row.append(low)
        truth.append(row)
    return np.array(truth)


def check_wire(m, method, budget, ab):
    blob = base64.b64decode(method['packets'], validate=True)
    assert len(blob) == budget
    pp = [blob[i:i+64] for i in range(0, budget, 64)]
    assert len(pp) == budget//64 and all(len(p) == 64 for p in pp)
    for p in pp:
        assert binascii.crc_hqx(p[:-2], 65535) == int.from_bytes(p[-2:], 'little')
    data = receive(pp)
    assert struct.unpack('<ff', data[0][:8]) == ab
    ledger = method['ledger']
    assert set(data) == set(range(len(ledger)))
    rebuilt, charges = [], np.zeros(5, int)
    for idx, entry in enumerate(ledger):
        n, k = entry['n'], entry['k']
        assert 1 <= k <= n <= 64
        rebuilt.extend(encode(data[idx], n, idx, k))
        actual = [len(data[idx]), 2, 60*(n-k), 60*k-2-len(data[idx]), 4*n]
        assert actual == [entry[f] for f in ('content','length','parity','padding','header_crc')]
        assert entry['feedback'] == 0 and min(actual) >= 0
        charges += actual
    assert pp == rebuilt and charges.sum() == budget
    return pp, data, charges


def verify_tile(item):
    start = time.process_time()
    key, field, raw = item
    with gzip.open(raw/(key+'.json.gz'), 'rt') as f:
        doc = json.load(f)
    n = len(field)
    ab = (float(field.min()), float(field.max()))
    z = bins(field, ab)
    assert doc['tile'] == key and doc['side'] == n
    q = windows(key, n, TEST)
    assert q.tolist() == doc['query'] and len(set(map(tuple, q[:, :2]))) == 80
    seen = set(map(tuple, windows(key, n, PRIOR, 64)))
    unseen = np.array([tuple(v) not in seen for v in q])
    assert unseen.sum() == doc['unseen']
    drops = traces(key)
    assert doc['erasures'] == drops
    truth = truth_by_components(field, q, ab)
    assert np.array_equal((~truth).sum(axis=1), doc['truth'])
    stats, errors, packets, total, checks = {}, 0, 0, 0, 0
    for protocol in 'AB':
        hs = [3] if protocol == 'A' else list(range(7))
        tests = truth[:, hs]
        for budget in (1024, 2048, 4096):
            case = doc['cases'][f'{protocol}_{budget}']
            assert set(case['methods']) == set(METHODS)
            frames = {}
            for m, r in case['methods'].items():
                frames[m] = check_wire(m, r, budget, ab)
                packets += len(frames[m][0])
            for m in ['uncertainty', 'scatter', 'witness', 'refine']:
                assert frames[m][0][:budget//128] == frames['coarse'][0][:budget//128]
            assert frames['hybrid'][0][:budget//128] == frames['hybrid_base'][0][:budget//128]
            a, b = decode('coarse', frames['coarse'][1], n, q)
            unclear = (a[:, None] <= hs) & (b[:, None] > hs)
            assert int(unclear.sum()) == case['initial_unknown'] and int(tests.sum()) == case['positives']
            for c, channel in enumerate(CHANNELS):
                result = stats[f'{protocol}_{n}_{budget}_{channel}'] = {}
                result['den'] = np.array([tests.size, tests.sum(), unclear.sum()])*8
                result['counts'] = []
                result['chains'] = {}
                for m in METHODS:
                    r = case['methods'][m]
                    pp, full, charges = frames[m]
                    states = {}
                    counts = np.zeros(3, int)
                    delivered = 0
                    for t, lost in enumerate(drops[c]):
                        got = receive([p for i, p in enumerate(pp) if (lost >> i) & 1 == 0])
                        for i, payload in got.items():
                            assert full[i] == payload
                        idx = sum(2**i for i in got)
                        assert idx == r['received'][8*c+t]
                        delivered += int(idx == 3)
                        if idx not in states:
                            def audit(header, lo, hi):
                                assert header == ab and ((lo <= z) & (z <= hi)).all()
                            l, u = decode(m, got, n, q, audit)
                            record = r['states'][str(idx)]
                            assert np.stack((l, u)).tobytes() == base64.b64decode(record['bounds'])
                            yes, no = u[:, None] <= hs, l[:, None] > hs
                            assert not np.any(yes & no)
                            bad = int((yes & ~tests).sum()+(no & tests).sum())
                            values = [int(yes.sum()+no.sum()), int(yes.sum()), int(((yes | no) & unclear).sum())]
                            assert values+[bad] == record['counts']
                            states[idx] = np.asarray(values), bad
                        v, bad = states[idx]
                        counts += v
                        errors += bad
                        total += tests.size
                        checks += 1
                    result['counts'].append(np.r_[counts, charges])
                    if m in case['chains']:
                        rows = case['chains'][m]
                        if not c:
                            replay = [dict(bytes=r['bytes']) for r in rows]
                            reuse(m, full, n, q, hs, unseen, replay)
                            assert all(all(r[k] == v for k, v in re.items()) for r, re in zip(rows, replay))
                        result['chains'][m] = [(r, delivered) for r in rows]
                result['counts'] = np.asarray(result['counts'])
    assert errors == 0
    return key.split('_')[0], stats, np.array([packets, total, errors, checks]), time.process_time()-start


def verify(args):
    summary_file = HERE/'dev_summary.json'
    assert summary_file.stat().st_size < 600000
    s = json.loads(summary_file.read_text())
    assert s['manifest_sha256'] == DEV_HASH and s['split'] == 'dev'
    assert s['methods'] == METHODS and s['traditional'] == TRAD
    assert s['primary'] == 'B_128_2048_IID' and len(s['groups']) == 24
    with mp.get_context('fork').Pool(8) as pool:
        runs = pool.map(verify_tile, [(k, f, args.raw) for k, f in tiles(args)], chunksize=1)
    cells = sorted(set(r[0] for r in runs))
    assert len(cells) == 12 and cells == s['cells']
    packets, total, errors, checks = map(int, sum(r[2] for r in runs))
    assert total == s['evaluation_count'] and errors == s['false_certifications'] == 0
    resample = np.random.default_rng(BOOT).choice(12, (10000, 12), replace=True)
    delta = []
    methods = list(METHODS)
    trad = [methods.index(m) for m in TRAD]

    def compare(a, b):
        if a is None or b is None:
            assert a is b
        else:
            delta.append(abs(float(a)-float(b)))

    def ci(row, point, draws):
        compare(row['point'], point)
        for got, val in zip([row['lcb9875'], *row['ci95']], np.percentile(draws, [1.25, 2.5, 97.5])):
            compare(got, val)

    for group, g in s['groups'].items():
        part = [(cell, data[group]) for cell, data, *_ in runs if group in data]
        assert len(part) == (48 if '_128_' in group else 12)
        den, positives, unknown = sum(d['den'] for _, d in part)
        assert [den, positives, unknown] == [g['queries'], g['positive'], g['rough_unknown']]
        per_cell = np.stack([sum(d['counts'] for name, d in part if name == c) for c in cells])
        if group == s['primary']:
            for i, cell in enumerate(cells):
                for j, method in enumerate(methods):
                    compare(g['cell_coverage'][cell][method], per_cell[i, j, 0]*12/den)
        counts = per_cell.sum(0)
        points = counts[:, 0]/den
        samples = per_cell[:, :, 0][resample].sum(axis=1)/den
        for i, m in enumerate(methods):
            row = g['methods'][m]
            ci(row, points[i], samples[:, i])
            all_y, low, hard = counts[i, :3]
            assert all_y == row['certified']
            compare(row['positive'], low/positives if positives else None)
            compare(row['negative'], (all_y-low)/(den-positives) if den > positives else None)
            compare(row['rough_unknown'], hard/unknown if unknown else None)
            for x, y in zip(row['mean_bytes'], counts[i, 3:]/len(part)):
                compare(x, y)
        w = methods.index('witness')
        assert points[methods.index(g['best_traditional'])] == points[trad].max()
        ci(g['G2'], points[w]-points[trad].max(), samples[:, w]-samples[:, trad].max(1))
        for pair, row in g['comparisons'].items():
            i, j = map(methods.index, pair.split('-'))
            ci(row, points[i]-points[j], samples[:, i]-samples[:, j])
        for m, row in g['chains'].items():
            pairs = [p for _, d in part for p in d['chains'][m]]
            def summed(k):
                return sum(r[k] for r, _ in pairs)
            def div(x, y):
                return x/y if y else None
            uses = sum(ok for r, ok in pairs)
            values = [len(pairs), summed('high'), summed('bytes'), div(summed('bytes'), len(pairs)),
                      summed('new'), summed('standalone'), sum(r['windows'] > 1 for r, _ in pairs),
                      div(sum(bool(r['new']) for r, _ in pairs), len(pairs)),
                      div(summed('overlap'), summed('standalone')), sum(r['new']*ok for r, ok in pairs),
                      uses, div(sum(bool(r['new'])*ok for r, ok in pairs), uses)]
            for key, v in zip(('count','high','coded_bytes','mean_bytes','new_unseen','alone_unseen',
                               'multi_window','reused_fraction','redundant_fraction','delivered_new_unseen',
                               'delivered_chain_uses','delivered_reused_fraction'), values, strict=True):
                compare(row[key], v)
    screen = json.loads((args.raw/'screen.json').read_text())
    from scipy.stats import binom
    for name, val in s['capacity_iid'].items():
        proto, size, budget = name.split('_')
        rows = [r for r in screen['census'] if r['protocol'] == proto and r['side'] == int(size)]
        k = [(min(r[f] for f in ('zlib','png','binary_tree','full_tree'))+59)//60 for r in rows]
        compare(val, binom.sf(np.array(k)-1, int(budget)//64, .8).mean())
    main = s['groups'][s['primary']]
    assert s['passes_dev_gate'] == (main['G2']['lcb9875'] > .05 and
                                    main['chains']['witness']['delivered_new_unseen'] > 0)
    assert np.isfinite(delta).all() and max(delta) < 1e-12
    out = dict(status='PASS', E_max=max(delta), numeric_checks=len(delta),
               false_certifications=errors, evaluations=total, packet_count=packets,
               wire_bytes_per_packet=64, primary_packets=32, primary_wire_bytes=2048,
               replayed_transmissions=checks, paired_cell_draws=10000,
               worker_cpu_seconds=sum(r[3] for r in runs))
    (HERE/'dev_verification.json').write_text(json.dumps(out, indent=2)+'\n')
    print(out)


if __name__ == '__main__':
    verify(arguments())
