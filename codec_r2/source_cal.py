"""Paired FBL exports. Reuse already encoded full frames across all cuts."""
from dataclasses import replace
from pathlib import Path
import argparse, time
import torch
from frozen import load, dump, rgb2ycbcr, ycbcr2rgb, endpoint, names
from s2_plh_codec_r2 import S2PLHCodec, RefFrame, Header, pad, resize


def packets(c, v, ref, q, idx):
    size = c.shape(idx)
    src = pad(resize(v, size))
    h = Header(int(ref is None), 0, 0, idx, q, 0 if ref is None else ref.seq,
               0 if ref is None else ref.tag(0), 0)
    if ref is None:
        net = c.i
        ctx = None
        z, y, *syms = c.enc_i(src, net.q_scale_enc[q:q + 1])
    else:
        net = c.p
        ctx, ct = c.context(ref, size)
        z, y, *syms = c.enc_p(src, ctx, ct, net.q_encoder[q:q + 1], net.q_feature[q:q + 1])
    full = c.recon(h, y, ctx)
    mono = h.pack() + c.stream(net, q, z, syms)
    pairs = []
    for cut in range(1, len(syms)):
        b = replace(h, split=cut).pack() + c.stream(net, q, z, syms[:cut])
        d = replace(h, split=cut, part=1).pack() + c.stream(net, q, None, syms[cut:])
        pairs.append((b, d))
    return full, mono, pairs


def score(c, rgb, state, t):
    return ((255 * ycbcr2rgb(c.display(state))).round() -
            (255 * rgb[t:t + 1]).round()).double().square().mean().item()


def baseline(c, name, x, rgb):
    records = []
    for idx in range(4):
        for q in (0, 12, 24, 36, 48, 63):
            ref = None
            states = []
            for t in range(7):
                if t in (0, 1, 5):
                    full, mono, pairs = packets(c, x[t:t + 1], ref, q, idx)
                    states.append((ref, full, mono, pairs, t))
                    ref = full
                else:
                    _, ref = c.encode(x[t:t + 1], ref, q, idx=idx)
                if t in (1, 2, 6):
                    parent, full, mono, pairs, j = states.pop(0)
                    hold = parent or RefFrame(None, torch.full_like(full.frame, .5))
                    _, nxt = c.encode(x[t:t + 1], hold, q, idx=idx)
                    common = dict(full_mse=score(c, rgb, full,
                                                 j), next_full_mse=score(c, rgb, ref, t),
                                  hold_mse=score(c, rgb, hold,
                                                 j), next_hold_mse=score(c, rgb, nxt, t))
                    for cut, (b, d) in enumerate(pairs, 1):
                        row = dict(name=name, idx=idx, qp=q, t=j, type='P' if j else f'I{cut}',
                                   mono_bytes=len(mono), base_bytes=len(b), detail_bytes=len(d),
                                   **common)
                        base_metrics(c, x, rgb, b, parent, row)
                        r = None if parent is None else (parent.feature, parent.frame, parent.seq)
                        records.append((row, b, r))
    return records


def base_metrics(c, x, rgb, b, ref, row):
    t = row['t']
    base = c.decode(b, None, ref)
    _, nxt = c.encode(x[t + 1:t + 2], base, row['qp'], idx=row['idx'])
    row.update(base_map_mse=score(c, rgb, base, t), next_base_map_mse=score(c, rgb, nxt, t + 1))


@torch.inference_mode()
def run(control):
    torch.set_flush_denormal(True)
    c = S2PLHCodec(use_lca=not control, nets=endpoint('cuda'), cpu_nets=endpoint('cpu'))
    rows = []
    for name, rgb in load('cal'):
        start = time.monotonic()
        x = rgb2ycbcr(rgb)
        cache = Path(f'runtime/cal_{name}.pt')
        if control or not cache.exists():
            if not control:
                raise RuntimeError("First run source_cal.py --control to cache the identical wire prefixes")
            records = baseline(c, name, x, rgb)
            torch.save(records, cache)
        else:
            records = torch.load(cache, weights_only=True)
        for row, b, r in records:
            if not control:
                base_metrics(c, x, rgb, b, None if r is None else RefFrame(*r), row)
            rows.append(row)
        print(name, len(rows), time.monotonic() - start, flush=True)
    assert len(rows) == 2400
    dump('source_cal_basemap_r2.json' if control else 'source_cal_r2.json',
         dict(size=c.size, header_bytes=c.header_bytes, fixed=c.fixed, rows=rows))


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--control', action='store_true')
    control = a.parse_args().control
    if not control and any(not Path(f'runtime/cal_{name}.pt').exists() for name in names('cal')):
        run(True)
    run(control)
