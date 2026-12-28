"""Reference construction is separate from the byte-only receiver."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

import wire

METRICS = ('binding_error', 'attributed_word_recall', 'total_word_recall', 'mel_nmse')
SWAP = 'TimbreContent_Decouple_Swap'


def cases(pairs, data, tx):
    for p in pairs:
        for t in p['trials']:
            refs, slots = [], []
            for i in [1, 2]:
                keys = [t[f'term{i}_utt_{side}'] for side in 'ab']
                if t[f'slot_perm_term{i}']:
                    keys.reverse()
                refs.append([data[key][1:] for key in keys])
                slots.append([tx[key] for key in keys])
            yield (slots, refs, t['true_relative_binding_B'], t['trial_idx'])


def score(result, references, link):
    # Only decoded words count, with exact positional multiplicity.
    error = float(result['binding'] != link)
    total = sum(len(w) for term in references for _, w in term)
    recovered, mse, energy = [0, 0], 0., 0.
    for i, obs in enumerate(result['terminals']):
        if obs is None:
            continue
        for (target, text), words, mel in zip(references[i], obs['words'], obs['mel']):
            assert words == tuple(text[:len(words)])
            recovered[i] += len(words)
            residual = target-mel
            mse += residual @ residual
            energy += target @ target
    out_count = sum(len(words) for pair in result['linked_words'] for words in pair)
    assert out_count == sum(recovered)
    recovered = [v/total for v in recovered]
    recall = sum(recovered)
    return [error, (1-error)*recall, recall, mse/energy, *recovered]


def measure(corpus, model, spec, swap=None, before=False, channel=False):
    rx = wire.receiver(model, spec)
    rows = []
    for j, (slots, refs, link, seq) in enumerate(corpus):
        change = swap is not None and swap[j]
        p, u = wire.transmit(slots[0], spec, seq, swap=change and not before,
                             before_sort=change and before)
        q, v = wire.transmit(slots[1], spec, seq)
        if change:
            clean, _ = wire.transmit(slots[0], spec, seq)
            offset = 10+spec['acoustic']+spec['k']
            if before:
                # Canonicalization may reorder the two text streams.
                assert sorted(wire.unpack(p, rx)[1]['words']) == sorted(wire.unpack(clean, rx)[1]['words'])
            else:
                assert clean[8:10] == p[8:10] and clean[offset:] == p[offset:]
        reference = [refs[0][::-1] if u else refs[0], refs[1][::-1] if v else refs[1]]
        out = wire.receive_and_bind(p, q, rx)
        row = score(out, reference, link ^ u ^ v)
        if channel:
            # Remove both text streams on the actual evaluation packets, then re-CRC.
            offset = 10+spec['acoustic']+spec['k']
            blank = [wire.packet(seq, spec['mode'], bytes(2)+pkt[10:offset]+bytes(144-offset))
                     for pkt in (p, q)]
            muted = wire.receive_and_bind(*blank, rx)
            assert muted['linked_words'] == (((), ()), ((), ()))
            for key in ('binding','mel_score','sig_score'):
                assert muted[key] == out[key]
            for i, pkts in enumerate(([p, None], [None, q])):
                single = wire.decode(pkts, None, rx)
                assert single['binding'] is None
                assert single['local_words'] == [out['terminals'][i]['words']]
                assert np.array_equal(single['terminals'][i]['mel'], out['terminals'][i]['mel'])
            assert wire.decode([None, None], None, rx)['terminals'] == [None, None]
        rows.append(row + [out['mel_score'], out['sig_score']])
    return np.array(rows)


def metrics(arr):
    return dict(zip(METRICS, map(float, arr[..., :4].reshape(-1, 4).mean(0))))


def rank(item):
    s, m = item
    return (m['binding_error'], -m['attributed_word_recall'], m['mel_nmse'], s['k'],
            s['method'], s['acoustic'])


def calibrate_one(spec, corpus, model, weights):
    obs = measure(corpus, model, spec)
    if spec['kind'] in wire.CANONICAL or spec['kind'] == 'direct':
        return spec, metrics(obs)
    truth = np.logical_xor(obs[:, 0], obs[:, 6] < 0)
    # Replay the receiver threshold grid using only its two decoded scores.
    w = np.asarray(weights)[:, None]
    margins = (obs[:, 6] + w*obs[:, 7])/(1+w)
    errors = (margins < 0) != truth
    loss = np.logaddexp(0., (2.*truth-1)*margins/.12).mean(1)
    def preference(item):
        return rank(item), loss[weights.index(item[0]['weight'])]
    return min([(dict(spec, weight=float(w)),
                 metrics(np.column_stack((err, (~err)*obs[:, 2], obs[:, 2:4]))))
                for w, err in zip(weights, errors)], key=preference)


def initialize_search(*args):
    global _search
    _search = partial(calibrate_one, corpus=args[0], model=args[1], weights=args[2])


def search(spec):
    return _search(spec)


def calibrate(corpus, model, cfg, workers):
    specs = [wire.layout(name) for name in wire.METHODS]
    specs += [wire.layout(name, a, optimized=True) for name in wire.CLASSICAL
              for a in range(135-wire.METHODS[name][1])]
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize_search,
                             initargs=(corpus, model, cfg['fusion_weights'])) as pool:
        items = list(pool.map(search, specs, chunksize=4))
    fixed = dict(zip(wire.METHODS, items[:len(wire.METHODS)]))
    optimized = items[len(fixed):]
    winners = {name: min((item for item in optimized if item[0]['method'] == name), key=rank)
               for name in wire.CLASSICAL}
    fixed[wire.OPT] = min(winners.values(), key=rank)
    locked = min([*wire.CLASSICAL, wire.OPT], key=lambda name: rank(fixed[name]))
    chosen = min(wire.LEARNED, key=lambda name: rank(fixed[name]))
    lam = float(np.mean([fixed[n][1]['total_word_recall'] for n in wire.LEARNED]))
    layouts = {n: item[0] for n, item in fixed.items()}
    record = dict(layouts=layouts, primary_classical=locked, candidate=chosen,
                  classical_layouts_searched=len(optimized), best_by_family={n:list(v) for n,v in winners.items()},
                  utility_weights=dict(binding=lam, nmse=lam/2),
                  cal_metrics={n: item[1] for n, item in fixed.items()})
    return record
