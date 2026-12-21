"""Six-frame progressive DCVC-RT training. Run after sourcing env.sh."""
import argparse
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from frozen import dump, load, models, names, rgb2ycbcr, ycbcr2rgb
from prog_weights import PREFIXES
from train_lca import boundary

B, T, N = 8, 6, 128
CL = torch.channels_last
OUT = Path('checkpoints/dcvc_prog_r2.pt')


def quant(x):
    return x.detach().round().clamp(-128, 127) + (x - x.detach())


def bits(symbol, scale):
    # Reflect into the survival tail to avoid cancellation of two near-one CDFs.
    u = symbol.abs()
    k = (1 / math.sqrt(2)) / scale.clamp(.11, 16.)
    pmf = .5 * (torch.erfc((u - .5) * k) - torch.erfc((u + .5) * k))
    return -pmf.clamp_min(1e-12).log2()


def surrogate(x, fn):
    # Exact rounded rate in the forward pass, noise relaxation for its derivative.
    hard = fn(quant(x))
    if not torch.is_grad_enabled():
        return hard
    smooth = fn(x + torch.empty_like(x).uniform_(-.5, .5))
    return hard.detach() + (smooth - smooth.detach())


def bpp(cost, x):
    return cost.sum((1, 2, 3)) / (x.size(-1) * x.size(-2))


def z_rate(net, z, q, x):
    cdf = net.bit_estimator_z
    return bpp(-(cdf(z + .5, q) - cdf(z - .5, q)).clamp_min(1e-9).log2(), x)


def image(i, x, q, cut):
    y = i.enc(x, i.q_scale_enc[q])
    z0 = i.hyper_enc(y)
    z = quant(z0)
    par = i.y_prior_fusion(i.hyper_dec(z))
    reduced = i.y_spatial_prior_reduction(par)
    qe, qd, s, m = i.separate_prior(par)
    y = y * qe
    full = base = rate = 0
    for j, mask in enumerate(i.get_mask_4x(*m.shape, m.dtype, m.device)):
        if j:
            ad = getattr(i, f'y_spatial_prior_adaptor_{j}')

            def prior(lat):
                return i.y_spatial_prior(ad(torch.cat((lat, reduced), 1))).chunk(2, 1)

            s, m = prior(full)
            mb = prior(base)[1] if j > 1 else m
        else:
            mb = m
        u = quant(y - m)
        rate = rate + bpp(mask * surrogate(y - m, lambda v: bits(v, s)), x)
        full = full + (m + u) * mask
        base = base + torch.where(cut > j, m + u, mb) * mask
    out = i.dec(torch.cat((full * qd, base * qd)), i.q_scale_dec[q.repeat(2)])
    return out.clamp(0, 1).chunk(2), (None, None), rate, surrogate(z0, lambda v: z_rate(i, v, q, x))


def video(p, x, q, ref, f):
    v = p.feature_adaptor_i(F.pixel_unshuffle(ref, 8)) if f is None else p.feature_adaptor_p(f)
    ctx, ct = p.feature_extractor(v, p.q_feature[q])
    y = p.encoder(x, ctx, p.q_encoder[q])
    z0 = p.hyper_encoder(y)
    z = quant(z0)
    par = p.res_prior_param_decoder(z, ct)
    y, qd, s, m = p.separate_prior_for_video_encoding(par, y)
    b, c = p.get_mask_2x(*m.shape, m.dtype, m.device)
    u = quant(y - m)
    a = (u + m) * b
    r = bpp(b * surrogate(y - m, lambda v: bits(v, s)), x)
    s, m = p.y_spatial_prior(torch.cat((a, par), 1)).chunk(2, 1)
    u = quant(y - m)
    r = r + bpp(c * surrogate(y - m, lambda v: bits(v, s)), x)
    lat = torch.cat(((a + (m + u) * c) * qd, (a + m * c) * qd))
    qr = q.repeat(2)
    out, feat = p.get_recon_and_feature(lat, torch.cat((ctx, ctx)), p.q_decoder[qr], p.q_recon[qr])
    return out.chunk(2), feat.chunk(2), r, surrogate(z0, lambda v: z_rate(p, v, q, x))


def mse(x, gt):
    return (ycbcr2rgb(x) - ycbcr2rgb(gt)).square().mean((1, 2, 3))


def rollout(nets, xs, q, cut, drops):
    rows = []
    for t, x in enumerate(xs):
        pics, fs, ry, rz = (video(nets[1], x, q, ref, f) if t else image(nets[0], x, q, cut))
        df, db = (mse(v, x) for v in pics)
        rows.append(torch.stack((df, db, ry, rz)))

        def choose(pair):
            return boundary(torch.where(drops[t], pair[1], pair[0]))

        ref = choose(pics)
        f = choose(fs) if t else None
    return torch.stack(rows, 1)


@torch.no_grad()
def calibrate(teacher, data):
    # Identical fit inputs at every QP. Smooth local linear D(bpp) slopes.
    xs = data[:, :T, :, 64:192, 64:192].transpose(0, 1).contiguous()
    cut = torch.full((40, 1, 1, 1), 2, device='cuda')
    drops = torch.zeros(T, 40, 1, 1, 1, device='cuda', dtype=torch.bool)
    curves = []
    for k in range(64):
        q = torch.full((40, ), k, device='cuda')
        v = rollout(teacher, xs, q, cut, drops).mean(-1)
        curves.append(torch.stack((v[:, 0], v[:, 1:].mean(1))))
    vals = torch.stack(curves).cpu().numpy().astype(float)
    r = vals[:, :, 2:].sum(-1)
    d = vals[:, :, 0]
    slopes = []
    for k in range(64):
        sl = slice(max(0, k - 4), k + 5)
        slopes.append([-np.polyfit(r[sl, j], d[sl, j], 1)[0] for j in range(2)])
    assert np.min(slopes) > 0
    dump(
        'prog_lambda_r2.json',
        dict(fit=names('fit'),
             columns=['I', 'P'],
             full_rgb_mse=d.tolist(),
             rate_y=vals[:, :, 2].tolist(),
             rate_z=vals[:, :, 3].tolist(),
             slope=slopes))
    return torch.tensor(np.stack((slopes, d, r)), device='cuda', dtype=torch.float32)


def train(steps):
    torch.manual_seed(119)
    random.seed(119)
    assert set(names('fit')).isdisjoint(names('cal'))
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = True
    data = rgb2ycbcr(torch.stack([x for _, x in load('fit')]))
    banks = [data] + [
        F.interpolate(data.flatten(0, 1), size=n, mode='bilinear', antialias=True).unflatten(
            0, (40, 14)) for n in (192, 128)
    ]
    teacher = [v.to(memory_format=CL) for v in models(False)]
    nets = [v.to(memory_format=CL) for v in models(False)]
    params = []
    for net, prefix in zip(nets, PREFIXES):
        for key, v in net.named_parameters():
            if key.startswith(prefix):
                params.append(v.requires_grad_())
    print('calibrating', sum(v.numel() for v in params), flush=True)
    table = calibrate(teacher, data)
    print('lambda endpoints', table[0, [0, 63]], flush=True)
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=1e-5, eps=2e-4, fused=True)
    xs = [torch.empty(B, 3, N, N, device='cuda', memory_format=CL) for _ in range(T)]
    q = torch.empty(B, dtype=torch.long, device='cuda')
    cut = torch.empty(B, 1, 1, 1, dtype=torch.long, device='cuda')
    drops = torch.empty(T, B, 1, 1, 1, dtype=torch.bool, device='cuda')
    alpha = torch.tensor([.20] + [.25] * (T - 1), device='cuda')[:, None]
    kind = torch.tensor([0] + [1] * (T - 1), device='cuda')[:, None]
    ids, qs = [], []

    def sample():
        if not ids:
            ids.extend(random.sample(range(40), 40))
        if not qs:
            qs.extend(random.sample(range(64), 64))
        clips = []
        for _ in range(B):
            bank = random.choice(banks)
            a, b = [random.randint(0, bank.shape[-1] - N) for _ in range(2)]
            t = random.randint(0, 14 - T)
            v = bank[ids.pop(), t:t + T, :, a:a + N, b:b + N]
            clips.append(
                (v.flip(-1) if random.random() < .5 else v).rot90(random.randrange(4), (-2, -1)))
        for dst, src in zip(xs, torch.stack(clips, 1)):
            dst.copy_(src)
        q.copy_(torch.tensor([qs.pop() for _ in range(B)]))
        cut.random_(1, 4)
        drops.bernoulli_(.4)

    def step():
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            tf, tb, ty, tz = rollout(teacher, xs, q, cut, drops)
        df, db, ry, rz = rollout(nets, xs, q, cut, drops)
        lam, d0, r0 = table[:, q, kind]
        rate, target = ry + rz, ty + tz
        # Each example is a separate rate target at its QP. Also match the batch mean.
        diff = rate - target
        match = 6 * diff.square() / (target + r0) + 2 * diff.mean(1, True).square() / r0.mean(
                1, True)
        loss = (((1 - alpha) * df + alpha * db + lam * (rate + match)) / d0).mean()
        loss.backward()
        stats = torch.stack(
            (10 * (tf / df).log10(), 10 * (tb / db).log10(), diff / (target + .01), ry, ty, rz, tz))
        return loss, torch.stack((stats[:, 0].mean(-1), stats[:, 1:].mean((1, 2))))

    sample()
    for _ in range(3):
        print('warmup', step()[0].item(), flush=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        loss, stats = step()
    history = []
    start = time.monotonic()
    total = torch.zeros_like(stats)
    for it in range(1, steps + 1):
        lr = 5e-6 + 9.5e-5 * (1 + math.cos(math.pi * (it - 1) / (steps - 1))) / 2
        opt.param_groups[0]['lr'] = lr
        sample()
        graph.replay()
        norm = torch.nn.utils.clip_grad_norm_(params, .5, error_if_nonfinite=True)
        opt.step()
        total += stats
        if it in (1, 10, steps) or it % 100 == 0:
            avg = total / (it - (history[-1]['step'] if history else 0))
            row = dict(step=it,
                       seconds=time.monotonic() - start,
                       lr=lr,
                       loss=loss.item(),
                       norm=norm.item(),
                       stats=avg.tolist())
            history.append(row)
            total.zero_()
            print(it,
                  round(row['seconds'], 2),
                  row['loss'],
                  row['norm'],
                  avg[:, :3].tolist(),
                  flush=True)
            if it % 500 == 0 or it in (100, steps):
                tmp = OUT.with_suffix('.tmp')
                state = {
                    k: {
                        n: v.detach().cpu()
                        for n, v in net.named_parameters() if v.requires_grad
                    }
                    for k, net in zip(('i', 'p'), nets)
                }
                torch.save(dict(**state, step=it), tmp)
                tmp.replace(OUT)
                dump(
                    'prog_training_r2.json',
                    dict(fit=names('fit'),
                         batch=B,
                         frames=T,
                         steps=steps,
                         columns=[
                             'full_db', 'base_db', 'relative_rate_delta_stabilized', 'y',
                             'teacher_y', 'z', 'teacher_z'
                         ],
                         rows=['I', 'P'],
                         history=history))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=2400)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(parser.parse_args().steps)
