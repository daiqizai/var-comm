"""Serial wall latency including Python, rANS, guard, device transfers and synchronization."""
from time import perf_counter
import numpy as np
import torch
from neural_r1.frozen import load, dump, rgb2ycbcr
from neural_r1.s2_plh_codec import S2PLHCodec, resize, same, RefFrame


def timed(fn, *args):
    torch.cuda.synchronize()
    start = perf_counter()
    result = fn(*args)
    torch.cuda.synchronize()
    return result, 1000 * (perf_counter() - start)


def stats(samples):
    return dict(mean=np.mean(samples),
                p50=np.percentile(samples, 50),
                p95=np.percentile(samples, 95))


def fresh(ref):
    return RefFrame(ref.feature, ref.frame, ref.seq)


@torch.no_grad()
def benchmark(c, size):
    c.size = size
    samples = []
    # A fixed budget per pixel. No future lengths or untimed encodes inform fit.
    caps = [round(n * np.prod(size) / 65536) for n in (450, 310)]
    for name, rgb in load('cal'):
        x = rgb2ycbcr(resize(rgb, size))
        _, ref = c.encode(x[:1], None, 32)
        for v in x[1:13].split(1):
            (pk, tx), enc = timed(c.encode, v, fresh(ref), 32, 1)
            (_, chosen, _, info), search = timed(c.fit, v, fresh(ref), caps)
            _, base = timed(c.decode, pk[0], None, fresh(ref))
            rx, full = timed(c.decode, *pk, fresh(ref))
            assert same(tx, rx)
            samples.append(
                dict(encode=enc,
                     search=search,
                     base=base,
                     full=full,
                     probes=info['trials'],
                     qp=info['qp'],
                     idx=info['idx']))
            ref = chosen
        print(size, name, flush=True)
    rows = samples[20:]
    assert len(rows) == 100
    return dict(size_hw=size,
                caps=caps,
                warmup=20,
                timed=100,
                ms={k: stats([r[k] for r in rows])
                    for k in ('encode', 'search', 'base', 'full')},
                probes=stats([r['probes'] for r in rows]),
                samples=rows)


if __name__ == '__main__':
    c = S2PLHCodec()
    dump(
        'timing_audit.json',
        dict(
            device=torch.cuda.get_device_name(),
            gpu=3,
            torch=torch.__version__,
            fixed=c.fixed,
            tag_bits=c.tag_bits,
            protocol=
            '12 inter frames per cal clip. Bilinear resize for HD. Independent uncached parent digests. Split QP 32 encode and RX. Search includes local base decode, commits fitted full state.',
            results=[benchmark(c, s) for s in [(256, 256), (720, 1280)]]))
