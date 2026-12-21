"""Fixed-symbol, six-frame BPTT with a local full-lattice teacher."""
import argparse, math, random, time
import torch
import torch.nn.functional as F
from frozen import models, load, names, rgb2ycbcr, ycbcr2rgb, dump
from lca_model import ProgressiveLatticeAdapter, WEIGHTS

B, T = 8, 6
CL = torch.channels_last


def boundary(x):
    # Exact Q4.12 forward, straight-through gradient.
    return (x.detach() * 4096).round().clamp(-32768, 32767) / 4096 + (x - x.detach())


def distort(x, y):

    def mse(v):
        return v.square().mean((1, 2, 3))

    return mse(x - y) + mse(ycbcr2rgb(x) - ycbcr2rgb(y))


def image_pair(i, net, x, q, cut):
    y = i.enc(x, i.q_scale_enc[q])
    z = i.hyper_enc(y).round().clamp(-128, 127)
    par = i.y_prior_fusion(i.hyper_dec(z))
    reduced = i.y_spatial_prior_reduction(par)
    qe, qd, s, m = i.separate_prior(par)
    y = y * qe
    masks = i.get_mask_4x(*m.shape, m.dtype, m.device)
    full = base = known = missing = scales = means = 0
    for j, mask in enumerate(masks):
        if j:
            ad = getattr(i, f'y_spatial_prior_adaptor_{j}')

            def predict(v):
                return i.y_spatial_prior(ad(torch.cat((v, reduced), 1))).chunk(2, 1)

            s, m = predict(full)
            sb, mb = predict(base) if j > 1 else (s, m)
        else:
            sb, mb = s, m
        val = ((y - m).round().clamp(-128, 127) + m) * mask
        full = full + val
        miss = mask * (cut <= j)
        known = known + val * (cut > j)
        missing = missing + miss
        means = means + mb * miss
        scales = scales + sb * miss
        base = known + means
    comp = net.complete_i(known, means, scales, missing, reduced, qd, q)
    dec = lambda lat: i.dec(lat, i.q_scale_dec[q]).clamp(0, 1)
    return dec(comp), dec(full * qd)


def video_pair(p, net, x, q, ref, f, drop):
    v = p.feature_adaptor_i(F.pixel_unshuffle(ref, 8)) if f is None else p.feature_adaptor_p(f)
    ctx, ct = p.feature_extractor(v, p.q_feature[q])
    # The next encoder sees the actual impaired parent. Hold its discrete
    # symbols fixed during differentiation through the receiver.
    with torch.no_grad():
        y = p.encoder(x, ctx, p.q_encoder[q])
        z = p.hyper_encoder(y).round().clamp(-128, 127)
    par = p.res_prior_param_decoder(z, ct)
    y, qd, s, m = p.separate_prior_for_video_encoding(par, y)
    b, c = p.get_mask_2x(*m.shape, m.dtype, m.device)
    a = ((y - m).detach().round().clamp(-128, 127) + m) * b
    s, m = p.y_spatial_prior(torch.cat((a, par), 1)).chunk(2, 1)
    full = (a + ((y - m).detach().round().clamp(-128, 127) + m) * c) * qd
    comp = net.complete_p(a, m, s, c, par, qd, q)
    with torch.no_grad():
        teacher, ft = p.get_recon_and_feature(full, ctx, p.q_decoder[q], p.q_recon[q])
    f0 = p.decoder(torch.where(drop, comp, full), ctx, p.q_decoder[q])
    f = torch.where(drop, net.align(f0, ctx, c, q), f0)
    return p.recon_generation_net(f, p.q_recon[q]), f, teacher, ft


def rollout(nets, net, xs, q, cut, drops):
    i, p = nets
    x, teacher = image_pair(i, net, xs[0], q, cut)
    ref, f = boundary(x), None
    loss = distort(x, xs[0]) + .2 * distort(x, teacher)
    for t in range(1, T):
        x, f, teacher, ft = video_pair(p, net, xs[t], q, ref, f, drops[t])
        ref, f = boundary(x), boundary(f)
        loss = loss + distort(x, xs[t]) + .2 * distort(x, teacher) + .02 * (f - ft).square().mean(
            (1, 2, 3))
    return (loss * torch.exp(q.float() * .045)).mean() * 100 / T


def train(seconds):
    random.seed(72)
    torch.manual_seed(72)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = True
    assert set(names('fit')).isdisjoint(names('cal'))
    data = torch.stack([x for _, x in load('fit')])
    banks = [
        rgb2ycbcr(
            F.interpolate(data.flatten(0, 1), size=n, mode='bilinear',
                          antialias=True).unflatten(0, (40, 14))) for n in [256, 192, 128]
    ]
    nets = [m.to(memory_format=CL) for m in models(False)]
    net = ProgressiveLatticeAdapter().cuda().to(memory_format=CL)
    opt = torch.optim.AdamW(net.parameters(), lr=.0004, fused=True)
    xs = [torch.empty(B, 3, 128, 128, device='cuda', memory_format=CL) for _ in range(T)]
    q = torch.empty(B, dtype=torch.long, device='cuda')
    cut = torch.empty(B, 1, 1, 1, dtype=torch.long, device='cuda')
    drops = torch.empty(T, B, 1, 1, 1, dtype=torch.bool, device='cuda')
    ids, qs = [], []

    def sample():
        if not ids:
            ids.extend(random.sample(range(40), 40))
        if not qs:
            qs.extend(random.sample(range(64), 64))
        clips, patterns = [], []
        for j in range(B):
            bank = random.choice(banks)
            a, b = [random.randint(0, bank.shape[-1] - 128) for _ in range(2)]
            t = random.randint(0, 14 - T)
            v = bank[ids.pop(), t:t + T, :, a:a + 128, b:b + 128]
            if random.random() < .5:
                v = v.flip(-1)
            clips.append(v.rot90(random.randrange(4), (-2, -1)))
            if j == 0:
                pattern = [True] * T
            elif j <= 2:
                drop = random.randrange(T - 1)
                pattern = [k == drop for k in range(T)]
            else:
                pattern = [random.random() < .5 for _ in range(T)]
            patterns.append(pattern)
        for dst, src in zip(xs, torch.stack(clips, 1)):
            dst.copy_(src)
        q.copy_(torch.tensor([qs.pop() for _ in range(B)]))
        drops.copy_(torch.tensor(patterns).T[:, :, None, None, None])
        cut.random_(1, 4)
        cut.masked_fill_(~drops[0], 4)

    def step():
        opt.zero_grad(set_to_none=True)
        loss = rollout(nets, net, xs, q, cut, drops)
        loss.backward()
        return loss

    sample()
    for _ in range(3):
        print('warmup', step().item(), flush=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        loss = step()
    start = time.monotonic()
    history = []
    for it in range(1, 1000000):
        progress = min(1, (time.monotonic() - start) / seconds)
        lr = .00055 * min(1, it / 80) * (.04 + .96 * (1 + math.cos(math.pi * progress)) / 2)
        opt.param_groups[0]['lr'] = lr
        sample()
        graph.replay()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), .5, error_if_nonfinite=True)
        opt.step()
        if it % 100 == 0 or it in (1, 10) or progress == 1:
            row = dict(step=it, seconds=time.monotonic() - start, lr=lr, loss=loss.item(),
                       norm=norm.item())
            print(row, flush=True)
            history.append(row)
            if it % 500 == 0 or progress == 1 or it == 100:
                tmp = WEIGHTS.with_suffix('.tmp')
                torch.save(dict(adapter=net.state_dict(), step=it), tmp)
                tmp.replace(WEIGHTS)
                dump('train_history.json', dict(fit=names('fit'), batch=B, frames=T,
                                                history=history))
        if progress == 1:
            break


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seconds', type=int, default=1080)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(parser.parse_args().seconds)
