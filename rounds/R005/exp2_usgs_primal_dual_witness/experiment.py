import base64
import gzip
import json
import multiprocessing as mp
import struct
import time
import numpy as np
from inputs import (arguments, tiles, windows, traces, bins, PRIOR, TEST, BUDGETS,
                    CHANNELS, BOOT, DEV_HASH)
from wire import transmit, receive
from spatial import (unknown, mask_forms, read_mask, adaptive_masks, pyramid, splitting,
                     tree_search, prior_best, read_tree, coarse, read_coarse,
                     table_encode, table_decode)
from topology import ranks, apply_path
from mechanism import (choose, chain_list, scatter, refine_scatter, plane_parts, read_planes,
                       residuals, read_residuals)

METHODS = dict(
    mask='Binary_PNG_or_Quadtree_Mask_RS',
    binary='Binary_Quadtree_RS',
    png='Binary_PNG_Zlib_RS',
    layered='Layered_Threshold_Masks_RS',
    adaptive='Adaptive_Nested_Masks_RS',
    tree='MinMax_Mipmap_Quadtree_Zstd_RS',
    prior='QueryPrior_MinMax_Quadtree_RS',
    planes='BitPlane_Progressive_Elevation_RS',
    predict='Predictive_Residual_BoundedQuant_RS',
    table='Typical_Rectangle_Bottleneck_Table_RS',
    coarse='CoarseField_RS',
    uncertainty='CoarseField_Plus_MaxUncertainty_RS',
    scatter='CoarseField_Plus_MatchedScatter_RS',
    refine='CoarseField_Plus_MinMax_Refinement_RS',
    witness='CoarseField_Plus_PrimalDual_Witness_RS',
    hybrid='Hybrid_Quadtree_Plus_Witness_RS',
    hybrid_base='Hybrid_Quadtree_Base_RS')
TRAD = [k for k in METHODS if k not in ('witness', 'hybrid')]


def thresholds(protocol):
    return [3] if protocol == 'A' else list(range(7))


def plans(field, tile):
    n = len(field)
    ab = float(field.min()), float(field.max())
    header = struct.pack('<ff', *ab)
    z = bins(field, ab)
    q = windows(tile, n, PRIOR, 64)
    pyr = pyramid(z)
    fits = [tree_search(pyr, splitting(pyr, 6000, prior)) for prior in (None, q)]
    schemes = {}
    for count in BUDGETS:
        half = count//2
        k = 5*half//8
        room = 60*k-2
        c = coarse(pyr, room-8)
        base = read_coarse(c, n)
        tree = fits[0](room-8)
        tree_base = read_tree(tree, n)
        table = table_encode(z, 60*int(.625*count)-10)
        p1, p2 = residuals(field, z, ab, (room-8, room))
        plane_layers = plane_parts(field, ab, count)
        for protocol in ('A', 'B'):
            hs = thresholds(protocol)
            forms = mask_forms(z, hs)
            adaptive = adaptive_masks(z, hs, q, count)

            def single(data):
                return [(count, None, header+data)]

            def pair(first, second):
                return [(half, k, header+first), (half, k, second)]

            def complete(data):
                # Over-capacity full masks fall back to a signalled subset.
                return single(data if len(data)+10 <= count*60 else adaptive)

            witness, meta = choose(z, base, q, hs, room)
            hybrid, meta_h = choose(z, tree_base, q, hs, room)
            low = adaptive_masks(z, hs, q, half)
            rest = [h for h in hs if not low[1] >> h & 1]
            high = adaptive_masks(z, rest, q, half)
            layered = [(half, None, header+low), (half, None, high)]
            parts = dict(mask=complete(min(forms, key=len)), binary=complete(forms[2]),
                         png=complete(min(forms[:2], key=len)), layered=layered,
                         adaptive=single(adaptive), tree=single(prior_best(fits[:1], count, n, q, hs)),
                         prior=single(prior_best(fits, count, n, q, hs)), planes=plane_layers,
                         predict=pair(p1, p2), table=single(table), coarse=pair(c, b''),
                         uncertainty=pair(c, scatter(field, base, room)),
                         scatter=pair(c, scatter(field, base, room, witness)),
                         refine=pair(c, fits[0](room)), witness=pair(c, witness),
                         hybrid=pair(tree, hybrid), hybrid_base=pair(tree, b''))
            schemes[protocol, count] = (dict((m, transmit(parts[m])) for m in METHODS),
                                        dict(witness=meta, hybrid=meta_h))
    return schemes


def decode(method, frames, n, q, audit=None):
    """Only public dimensions, received bytes and post-transmission rectangles enter."""
    if 0 not in frames:
        return np.zeros(len(q), np.uint8), np.full(len(q), 7, np.uint8)
    ab = struct.unpack_from('<ff', frames[0])
    data, extra = frames[0][8:], frames.get(1, b'')
    if method == 'table':
        return table_decode(data, n, q)
    if method in ('mask', 'binary', 'adaptive', 'png', 'layered'):
        lo, hi = read_mask(data, n)
        if extra:
            a, b = read_mask(extra, n)
            lo, hi = np.maximum(lo, a), np.minimum(hi, b)
    elif method in ('tree', 'prior', 'hybrid', 'hybrid_base'):
        lo, hi = read_tree(data, n)
    elif method == 'planes':
        lo, hi = read_planes(data+extra, n, ab)
    elif method == 'predict':
        lo, hi = read_residuals(data, extra, n, ab)
    else:
        lo, hi = read_coarse(data, n)
    if extra and method in ('scatter', 'uncertainty'):
        refine_scatter(extra, (lo, hi), ab)
    if extra and method == 'refine':
        l, u = read_tree(extra, n)
        lo, hi = np.maximum(lo, l), np.minimum(hi, u)
    if extra and method in ('witness', 'hybrid'):
        for chain, _ in chain_list(extra, n):
            apply_path(lo, hi, chain)
    if audit is not None:
        audit(ab, lo, hi)
    return ranks(lo, q), ranks(hi, q)


def certified(bounds, hs):
    a, b = bounds
    return (a[:, None] > hs) | (b[:, None] <= hs)


def reuse(method, frames, n, q, hs, unseen, meta):
    tree = method == 'hybrid'
    l, u = (read_tree if tree else read_coarse)(frames[0][8:], n)
    lo, hi = l.copy(), u.copy()
    start = certified((ranks(l, q), ranks(u, q)), hs)
    prev = start.copy()
    singles = []
    for row, (chain, length) in zip(meta, chain_list(frames[1], n), strict=True):
        assert row['bytes'] == length
        a, b = l.copy(), u.copy()
        apply_path(a, b, chain)
        alone = certified((ranks(a, q), ranks(b, q)), hs)
        apply_path(lo, hi, chain)
        now = certified((ranks(lo, q), ranks(hi, q)), hs)
        delta = (now & ~prev) & unseen[:, None]
        singles.append((alone & ~start) & unseen[:, None])
        row.update(new=int(delta.sum()), windows=int(delta.any(axis=1).sum()),
                   standalone=int(singles[-1].sum()))
        prev = now
    total = np.sum(singles, axis=0)
    for row, single in zip(meta, singles):
        row['overlap'] = int((single & (total > 1)).sum())
        row['overlap_rate'] = row['overlap']/max(1, row['standalone'])


def serialize_array(a):
    return base64.b64encode(a.tobytes()).decode()


def trial(tile, field, raw):
    start = time.process_time()
    n = len(field)
    schemes = plans(field, tile)
    # Test windows and actual erasures first materialize after ALL packets are built.
    q = windows(tile, n, TEST)
    masks = traces(tile)
    prior = set(map(tuple, windows(tile, n, PRIOR, 64)))
    unseen = np.array([tuple(v) not in prior for v in q])
    ab = float(field.min()), float(field.max())
    z = bins(field, ab)
    y = ranks(z, q)
    doc = dict(tile=tile, side=n, query=q.tolist(), erasures=masks, truth=y.tolist(),
               unseen=int(unseen.sum()), cases={})
    for (protocol, count), (tx, meta) in schemes.items():
        hs = thresholds(protocol)
        base = receive(tx['coarse'][0])
        initial = ~certified(decode('coarse', base, n, q), hs)
        truth = y[:, None] <= hs
        case = dict(initial_unknown=int(initial.sum()), positives=int(truth.sum()),
                    chains=meta, methods={})
        doc['cases'][f'{protocol}_{count*64}'] = case
        for m, (packets, ledger) in tx.items():
            assert len(packets) == count and all(len(p) == 64 for p in packets)
            if m in meta:
                reuse(m, receive(packets), n, q, hs, unseen, meta[m])
            cache = {}
            rows = []
            for drops in masks:
                for mask in drops:
                    frames = receive([p for i, p in enumerate(packets) if not mask >> i & 1])
                    key = sum(1 << i for i in frames)
                    if key not in cache:
                        def audit(header, lo, hi):
                            assert header == ab and np.all((lo <= z) & (z <= hi)), m
                        a, b = decode(m, frames, n, q, audit)
                        assert np.all((a <= y) & (y <= b)), m
                        cert = certified((a, b), hs)
                        errors = int((cert & ((b[:, None] <= hs) != truth)).sum())
                        assert errors == 0
                        cache[key] = dict(bounds=serialize_array(np.stack([a, b])),
                                          counts=[int(cert.sum()), int((cert & truth).sum()),
                                                  int((cert & initial).sum()), errors])
                    rows.append(key)
            case['methods'][m] = dict(packets=base64.b64encode(b''.join(packets)).decode(),
                                      ledger=ledger, states=cache, received=rows)
    doc['cpu_seconds'] = time.process_time()-start
    with gzip.open(raw/(tile+'.json.gz'), 'wt', compresslevel=2) as f:
        json.dump(doc, f, separators=(',', ':'))
    return tile, round(doc['cpu_seconds'], 2)


def worker(arg):
    return trial(*arg)


if __name__ == '__main__':
    args = arguments()
    screen = json.loads((args.raw/'screen.json').read_text())
    if screen['iid_full']['B_128_2048'] >= .95:
        raise SystemExit('Primary capacity stop')
    with mp.get_context('fork').Pool(8) as pool:
        for result in pool.imap_unordered(worker, [(k, z, args.raw) for k, z in tiles(args)]):
            print(result, flush=True)
