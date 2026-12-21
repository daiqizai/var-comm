"""Vectorized, entropy-free full resolution validation, all 64 QPs."""
import math, argparse
import torch
from frozen import load, models, dump, rgb2ycbcr, ycbcr2rgb
from lca_model import ProgressiveLatticeAdapter
from train_lca import image_pair, video_pair, boundary


@torch.inference_mode()
def validate(limit=20, output='validation_r2.json'):
    nets = [m.to(memory_format=torch.channels_last) for m in models(False)]
    i, p = nets
    net = ProgressiveLatticeAdapter.trained('cuda').to(memory_format=torch.channels_last)
    zero = ProgressiveLatticeAdapter().cuda().to(memory_format=torch.channels_last)
    rows = []
    for j, (name, rgb) in enumerate(load('cal')):
        if j >= limit:
            break
        x = rgb2ycbcr(rgb)
        batch = 16
        for start in range(0, 64, batch):
            q = torch.arange(start, start + batch, device='cuda')
            one = torch.ones(batch, 1, 1, 1, device='cuda', dtype=torch.long)

            def src(t):
                return x[t:t + 1].expand(batch, -1, -1,
                                         -1).contiguous(memory_format=torch.channels_last)

            def score(t, v):
                return ((ycbcr2rgb(boundary(v)) * 255).round() -
                        (rgb[t:t + 1] * 255).round()).square().mean((1, 2, 3))

            def next_score(t, v, f=None):
                teacher = video_pair(p, zero, src(t + 1), q, boundary(v),
                                     None if f is None else boundary(f), one.bool())[2]
                return score(t + 1, teacher)

            for cut in [1, 2, 3, 0]:
                if cut:
                    a, full = image_pair(i, zero, src(0), q, one * cut)
                    b, _ = image_pair(i, net, src(0), q, one * cut)
                    cases = [(v, None) for v in (a, b, full)]
                    t = 0
                else:
                    a, fa, tf, ft = video_pair(p, zero, src(1), q, boundary(full), None, one.bool())
                    b, fb, _, _ = video_pair(p, net, src(1), q, boundary(full), None, one.bool())
                    cases = [(a, fa), (b, fb), (tf, ft)]
                    t = 1
                values = torch.stack(
                    [torch.stack([score(t, v), next_score(t, v, f)], 1) for v, f in cases],
                    1).cpu().tolist()
                for k, ((d0, n0), (d1, n1), (df, nf)) in enumerate(values):
                    rows.append(
                        dict(clip=name, qp=start + k, type=f'I{cut}' if cut else 'P', map=d0,
                             lca=d1, full=df, next_map=n0, next_lca=n1, next_full=nf,
                             gain_db=10 * math.log10(d0 / d1),
                             next_gain_db=10 * math.log10(n0 / n1), L_map=math.log(d0 / df),
                             L_lca=math.log(d1 / df), G_map=max(0, math.log(n0 / nf)),
                             G_lca=max(0, math.log(n1 / nf))))
        print(name, flush=True)
    summary = {}
    for kind in ['P', 'I1', 'I2', 'I3']:
        group = [r for r in rows if r['type'] == kind]

        def stats(g):
            return {
                k: sum(r[k] for r in g) / len(g)
                for k in ['gain_db', 'next_gain_db', 'L_map', 'L_lca', 'G_map', 'G_lca']
            }

        summary[kind] = dict(mean=stats(group),
                             qp=[stats([r for r in group if r['qp'] == q]) for q in range(64)])
        print(kind, summary[kind]['mean'], flush=True)
    dump(
        output,
        dict(
            method=
            'Strict CUDA FP32, channels-last, no entropy coding, 256x256. I at t=0 and P at t=1 after full I. Re-encode next P against each Q4.12 parent. RGB8 MSE.',
            summary=summary, rows=rows))


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--limit', type=int, default=20)
    a.add_argument('--output', default='validation_r2.json')
    validate(**vars(a.parse_args()))
