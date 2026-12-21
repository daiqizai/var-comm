"""Source-only rate and one-step continuation costs, calibration split."""
import numpy as np
import torch
from neural_r1.frozen import load, dump, ycbcr2rgb, rgb2ycbcr
from neural_r1.s2_plh_codec import S2PLHCodec, RefFrame


@torch.no_grad()
def run():
    c = S2PLHCodec()
    rows = []
    for name, rgb in load('cal'):
        x = rgb2ycbcr(rgb)
        for idx in range(4):
            for q in (0, 12, 24, 36, 48, 63):
                ref = None
                for t in range(6):
                    v = x[t:t + 1]
                    if t not in (0, 1, 5):
                        _, ref = c.encode(v, ref, q, idx=idx)
                        continue
                    mono, full = c.encode(v, ref, q, idx=idx)
                    for cut in ((1, 2, 3) if not t else (1, )):
                        (b, d), _ = c.encode(v, ref, q, cut, idx)
                        row = dict(name=name,
                                   idx=idx,
                                   qp=q,
                                   t=t,
                                   type='P' if t else 'I' + str(cut),
                                   mono_bytes=len(mono[0]),
                                   base_bytes=len(b),
                                   detail_bytes=len(d))

                        def mse(state, j):
                            err = (255 * ycbcr2rgb(c.display(state))).round() - (
                                255 * rgb[j:j + 1]).round()
                            return err.double().square().mean().item()

                        for label, state in [('full', full), ('base_map', c.decode(b, None, ref)),
                                             ('hold', ref
                                              or RefFrame(None, torch.full_like(full.frame, .5)))]:
                            row[label + '_mse'] = mse(state, t)
                            _, nxt = c.encode(x[t + 1:t + 2], state, q, idx=idx)
                            row['next_' + label + '_mse'] = mse(nxt, t + 1)
                        rows.append(row)
                    ref = full
        print(name, flush=True)
    dump('source_cal_r1.json',
         dict(size=c.size, header_bytes=c.header_bytes, fixed=c.fixed, rows=rows))


if __name__ == '__main__':
    run()
