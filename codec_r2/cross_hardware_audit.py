"""Full 14-frame GOPs. Identical TX packets fanned out to both TF32 listeners."""
from collections import Counter
import json, time, math
from pathlib import Path
import numpy as np
import torch
from frozen import dump, endpoint, load, rgb2ycbcr, ycbcr2rgb, names
from s2_plh_codec_r2 import S2PLHCodec, RefFrame, InvalidTermination, Desync, same, quant

MODES = ('canonical', 'float', 'boundary')
PAIRS = {'tf32': ['cpu', 'fp32'], 'fp32': ['cpu'], 'cpu': ['tf32']}


def precision(kind):
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = kind == 'tf32'


def stamp():
    torch.cuda.synchronize()
    return time.perf_counter()


def db(x, gt):
    err = (255 * ycbcr2rgb(x.cpu())).round() - gt
    return 10 * math.log10(65025 / max(1e-12, err.double().square().mean().item()))


def summary(rows):
    n = len(rows)
    first = {}
    for r in rows:
        key = r['clip'], r['qp']
        if first.get(key) is None:
            first[key] = r['t'] if r['status'] != 'exact' else None
    c = Counter(r['status'] for r in rows)
    valid = c['exact'] + c['silent']
    result = dict(frames=n, counts=dict(c), invalid_rate=c['InvalidTermination'] / n,
                  silent_rate=c['silent'] / n,
                  silent_per_valid=c['silent'] / valid if valid else None,
                  guard_rate=c['guard'] / n,
                  first_failure=dict(Counter(str(t) for t in first.values())))
    for k in ['tx_db', 'rx_db', 'loss_db', 'tx_ms', 'rx_ms', 'bytes', 'state_loss_db']:
        vals = [r[k] for r in rows if r[k] is not None]
        result[k] = float(np.mean(vals)) if vals else None
    return result


def aggregate():
    results = []
    for mode in MODES:
        for tx, receivers in PAIRS.items():
            for rx in receivers:
                rows = []
                for name in names('cal'):
                    rows.extend(
                        json.loads(Path(f'runtime/{mode}_{tx}_{name}.json').read_text())[rx])
                assert len(rows) == 840
                results.append(
                    dict(
                        mode=mode, tx=tx, rx=rx, summary=summary(rows),
                        by_qp={q: summary([r for r in rows if r['qp'] == q])
                               for q in (16, 32, 48)}, frames=rows))
    dump(
        'cross_hardware_r2.json',
        dict(
            gpu=torch.cuda.get_device_name(), cpu=next(
                l.split(':')[1].strip() for l in open('/proc/cpuinfo')
                if l.startswith('model name')), torch=str(torch.__version__),
            threads=torch.get_num_threads(), clips=names('cal'),
            method='14 frames, full split=1, IDR at t=0. Controls have native CDFs and zero tag. '
            'After failure RX holds last picture/reference (gray if none). No teacher resync. '
            'TF32 TX multicasts to both receivers. Times are synchronized wall ms including CRC, '
            'excluding input conversion and scoring. Canonical GPU RX runs native display synthesis '
            'alongside CPU authoritative state. RGB8 dB loss is TX minus displayed RX including holds. '
            'state_loss_db uses valid authoritative states only. First failure includes drift at zero-based t.',
            results=results))


@torch.inference_mode()
def run():
    torch.set_flush_denormal(True)
    gpu = [endpoint('cuda') for _ in range(2)]
    for mode in MODES:
        canon = mode == 'canonical'
        hosts = [endpoint('cpu', native_tables=not canon) for _ in range(3 if canon else 1)]

        def codec(kind, j):
            return S2PLHCodec(tag_bits=16 if canon else 0, fixed=mode != 'float',
                              nets=hosts[j if canon else 0] if kind == 'cpu' else gpu[int(j > 0)],
                              canonical_prior=canon, cpu_nets=hosts[j] if canon else None,
                              native_display=True)

        for tx, receivers in PAIRS.items():
            enc = codec(tx, 0)
            decs = {rx: codec(rx, j + 1) for j, rx in enumerate(receivers)}
            for name, rgb in load('cal'):
                out = f'runtime/{mode}_{tx}_{name}.json'
                rows = {rx: [] for rx in receivers}
                x = rgb2ycbcr(rgb).to(enc.device)
                gt = (rgb.cpu() * 255).round()
                start = stamp()
                for q in [16, 32, 48]:
                    u = None
                    refs = {rx: None for rx in receivers}
                    displays = {rx: torch.full_like(x[:1], .5) for rx in receivers}
                    for t, v in enumerate(x.split(1)):
                        precision(tx)
                        a = stamp()
                        pk, u = enc.encode(v, u, q, 1, salt=t % 4 if canon else 0)
                        tx_ms = (stamp() - a) * 1000
                        src = gt[t:t + 1]
                        tx_db = db(u.frame, src)
                        for rx, dec in decs.items():
                            precision(rx)
                            a = stamp()
                            try:
                                child = dec.decode(*pk, refs[rx])
                                status = 'valid'
                            except InvalidTermination:
                                status = 'InvalidTermination'
                            except Desync:
                                status = 'guard'
                            rx_ms = (stamp() - a) * 1000
                            state_loss = None
                            if status == 'valid':
                                refs[rx] = child
                                displays[rx] = dec.last_display
                                status = 'exact' if same(u, child) else 'silent'
                                state_loss = tx_db - db(child.frame, src)
                            elif refs[rx] is None:
                                refs[rx] = RefFrame(None, displays[rx].to(dec.device))
                            rx_db = db(displays[rx], src)
                            rows[rx].append(
                                dict(clip=name, qp=q, t=t, status=status, bytes=sum(map(len, pk)),
                                     tx_ms=tx_ms, rx_ms=rx_ms, tx_db=tx_db, rx_db=rx_db,
                                     loss_db=tx_db - rx_db, state_loss_db=state_loss))
                dump(out, rows)
                print(mode, tx, name, round(stamp() - start, 2),
                      [summary(v)['counts'] for v in rows.values()], flush=True)
    aggregate()


if __name__ == '__main__':
    run()
