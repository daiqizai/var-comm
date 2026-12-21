"""Paired native GPU wall timings. The progressive model adds no inference operators."""
import time

import numpy as np
import torch

from frozen import dump, load, rgb2ycbcr
from prog_weights import DEFAULT
from s2_plh_codec_r2 import S2PLHCodec, same


@torch.inference_mode()
def run():
    name, rgb = next(load('cal'))
    x = rgb2ycbcr(rgb)
    models = {
        key: S2PLHCodec(canonical_prior=False, use_lca=False, prog_weights=w)
        for key, w in [('frozen', None), ('prog', DEFAULT)]
    }
    out = {}
    for t in (0, 1):

        def prepare(c):
            ref = c.encode(x[:1], None, 32)[1] if t else None
            src = x[t:t + 1]

            def encode():
                return c.encode(src, ref, 32, split=1)

            (b, d), full = encode()
            assert same(full, c.decode(b, d, ref))
            return dict(encode=encode,
                        full=lambda: c.decode(b, d, ref),
                        base=lambda: c.decode(b, None, ref))

        calls = {k: prepare(c) for k, c in models.items()}
        for mode in ('encode', 'full', 'base'):
            data = {k: [] for k in models}
            for i in range(35):
                for k in list(models)[::1 if i % 2 == 0 else -1]:
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    calls[k][mode]()
                    torch.cuda.synchronize()
                    if i >= 5:
                        data[k].append(1000 * (time.perf_counter() - start))
            key = 'IP'[t] + '_' + mode
            out[key] = {k: float(np.median(v)) for k, v in data.items()}
            out[key]['paired_median_delta_ms'] = float(
                np.median(np.subtract(data['prog'], data['frozen'])))
            out[key]['samples_ms'] = data
            print(key, out[key]['paired_median_delta_ms'])
    dump(
        'prog_timing_r2.json',
        dict(cal=name,
             qp=32,
             split=1,
             canonical_prior=False,
             gpu=torch.cuda.get_device_name(),
             metrics=out))


if __name__ == '__main__':
    run()
