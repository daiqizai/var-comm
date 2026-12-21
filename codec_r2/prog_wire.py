"""Cal-only canonical bidirectional replay. Every accepted packet is checked end to end."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

from frozen import DATA, dump, names, rgb2ycbcr, tensor
from prog_weights import DEFAULT
from s2_plh_codec_r2 import S2PLHCodec, RefFrame, same
from source_cal import packets, score

QPS = (0, 12, 24, 36, 48, 63)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Replay:

    def __init__(self, tx, rx):
        self.tx, self.rx = tx, rx
        self.count = Counter()
        self.sha = hashlib.sha256()

    def check(self, kind, expected, packet, parent):
        # decode checks digest, header, rANS state and cursor at every segment.
        actual = self.rx.decode(*packet, parent)
        if not same(expected, actual):
            raise RuntimeError(f'silent drift at {kind}')
        for v in packet:
            if v is not None:
                self.sha.update(len(v).to_bytes(4, 'big'))
                self.sha.update(v)
        self.count[kind] += 1
        return actual

    def report(self):
        return dict(checked=dict(self.count),
                    wire_sha256=self.sha.hexdigest(),
                    invalid_terminations=0,
                    guard_rejects=0,
                    silent_drift=0)


def forward(g, cpu, x, rgb, name, idx, q):
    rows = []
    log = Replay(g, cpu)
    ref = rx = None
    for t in range(7):
        src = x[t:t + 1]
        if t not in (0, 1, 5):
            pk, full = g.encode(src, ref, q, idx=idx)
            remote = log.check('mono', full, (pk[0], None), rx)
        else:
            full, mono, pairs = packets(g, src, ref, q, idx)
            remote = log.check('mono', full, (mono, None), rx)
            hold = ref or RefFrame(None, torch.full_like(full.frame, .5))
            nxt = x[t + 1:t + 2]
            _, held = g.encode(nxt, hold, q, idx=idx)
            common = dict(full_mse=score(g, rgb, full, t),
                          hold_mse=score(g, rgb, hold, t),
                          next_hold_mse=score(g, rgb, held, t + 1))
            for cut, (b, d) in enumerate(pairs, 1):
                log.check('split', full, (b, d), rx)
                base = g.decode(b, None, ref)
                remote_base = log.check('base', base, (b, None), rx)
                pk, follow = g.encode(nxt, base, q, idx=idx)
                log.check('after_base', follow, (pk[0], None), remote_base)
                rows.append(
                    dict(name=name,
                         idx=idx,
                         qp=q,
                         t=t,
                         type='P' if t else f'I{cut}',
                         mono_bytes=len(mono),
                         base_bytes=len(b),
                         detail_bytes=len(d),
                         **common,
                         base_map_mse=score(g, rgb, base, t),
                         next_base_map_mse=score(g, rgb, follow, t + 1)))
        for row in rows:
            if row['t'] == t - 1:
                row['next_full_mse'] = score(g, rgb, full, t)
        ref, rx = full, remote
    return rows, log.report()


def reverse(cpu, g, x, idx, q):
    # Start P from a rescued I, then confirm another P from the rescued P.
    log = Replay(cpu, g)
    ref = rx = None
    for t in range(2):
        full, _, pairs = packets(cpu, x[t:t + 1], ref, q, idx)
        for b, d in pairs:
            log.check('split', full, (b, d), rx)
            base = cpu.decode(b, None, ref)
            remote = log.check('base', base, (b, None), rx)
            pk, follow = cpu.encode(x[t + 1:t + 2], base, q, idx=idx)
            log.check('after_base', follow, (pk[0], None), remote)
        ref, rx = base, remote
    return log.report()


@torch.inference_mode()
def run(shard, workers, directory, weights):
    torch.set_flush_denormal(True)
    sha = digest(weights)
    gpu = S2PLHCodec(prog_weights=weights)
    cpu = S2PLHCodec(device='cpu', prog_weights=weights)
    assert gpu.prog_step == cpu.prog_step and digest(weights) == sha
    assert not gpu.use_lca and not cpu.use_lca
    for name in names('cal')[shard::workers]:
        start = time.monotonic()
        with np.load(DATA / 'davis' / f'{name}.npz') as src:
            rgb = tensor(src['frames'])
        x = rgb2ycbcr(rgb)
        host = x.cpu()
        rows, runs = [], []
        for idx in range(4):
            for q in QPS:
                more, fwd = forward(gpu, cpu, x, rgb, name, idx, q)
                rev = reverse(cpu, gpu, host, idx, q)
                rows.extend(more)
                runs.append(dict(name=name, idx=idx, qp=q, gpu_to_cpu=fwd, cpu_to_gpu=rev))
            print(name, idx, round(time.monotonic() - start, 2), flush=True)
        dump(
            str(directory / f'{name}.json'),
            dict(sha256=sha,
                 step=gpu.prog_step,
                 rows=rows,
                 runs=runs,
                 gpu=torch.cuda.get_device_name(),
                 threads=torch.get_num_threads(),
                 torch_version=str(torch.__version__)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('shard', type=int)
    parser.add_argument('workers', type=int)
    parser.add_argument('--directory', type=Path, default=Path('runtime/prog'))
    parser.add_argument('--weights', type=Path, default=DEFAULT)
    args = parser.parse_args()
    args.directory.mkdir(exist_ok=True)
    run(**vars(args))
