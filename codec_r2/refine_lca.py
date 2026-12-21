"""Short current-frame refinement after joint BPTT, using only fit frames."""
import math, random, time
import torch
from torch.nn import functional as F
from train_lca import CL, image_pair, video_pair, distort, boundary
from frozen import load, models, dump, rgb2ycbcr, names
from lca_model import ProgressiveLatticeAdapter, WEIGHTS


def objective(net, i, p, x, y, q, cut):
    xi, ti = image_pair(i, net, x, q, cut)
    # Local teacher comparisons at both depths. The first stage of
    # training already optimized long-horizon drift with the same weights.
    im = distort(xi, x) + .2 * distort(xi, ti)
    xp, fp, tp, ft = video_pair(p, net, y, q, boundary(ti), None, cut > 0)
    video = distort(xp, y) + .2 * distort(xp, tp) + .02 * (fp - ft).square().mean((1, 2, 3))
    return (torch.log(im + 1e-5) + torch.log(video + 1e-5)).mean()


def refine(seconds=330):
    random.seed(301)
    torch.manual_seed(301)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = True
    batch = 12
    path = WEIGHTS.with_name('joint.pt')
    if not torch.load(WEIGHTS, map_location='cpu', weights_only=True).get('scale_gate', False):
        path.write_bytes(WEIGHTS.read_bytes())
    net = ProgressiveLatticeAdapter.trained('cuda',
                                            path).to(memory_format=CL).requires_grad_(True).train()
    net.scale_gate = True
    nets = [m.to(memory_format=CL) for m in models(False)]
    opt = torch.optim.AdamW(net.parameters(), lr=.0002, fused=True)
    data = torch.stack([x for _, x in load('fit')])
    banks = [
        rgb2ycbcr(
            F.interpolate(data.flatten(0, 1), size=n, mode='bilinear',
                          antialias=True).unflatten(0, (40, 14))) for n in (256, 192, 128)
    ]
    x, y = [torch.empty(batch, 3, 128, 128, device='cuda', memory_format=CL) for _ in range(2)]
    q = torch.empty(batch, dtype=torch.long, device='cuda')
    cut = torch.empty(batch, 1, 1, 1, dtype=torch.long, device='cuda')

    def sample():
        pairs = []
        for idx in random.sample(range(40), batch):
            bank = random.choice(banks)
            a, b = [random.randrange(bank.shape[-1] - 127) for _ in range(2)]
            t = random.randrange(13)
            v = bank[idx, t:t + 2, :, a:a + 128, b:b + 128]
            if random.random() < .5:
                v = v.flip(-1)
            pairs.append(v.rot90(random.randrange(4), (-2, -1)))
        xx, yy = torch.stack(pairs, 1)
        x.copy_(xx)
        y.copy_(yy)
        cut.random_(1, 4)
        q.random_(0, 64)

    def step():
        opt.zero_grad(set_to_none=True)
        loss = objective(net, *nets, x, y, q, cut)
        loss.backward()
        return loss

    sample()
    for _ in range(3):
        print(step().item(), flush=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        loss = step()
    start = time.monotonic()
    history = []
    for it in range(1, 1000000):
        progress = min(1, (time.monotonic() - start) / seconds)
        lr = .00025 * (.05 + .95 * (1 + math.cos(math.pi * progress)) / 2)
        opt.param_groups[0]['lr'] = lr
        sample()
        graph.replay()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), .25, error_if_nonfinite=True)
        opt.step()
        if it % 200 == 0 or progress == 1:
            row = dict(step=it, seconds=time.monotonic() - start, lr=lr, loss=loss.item(),
                       norm=norm.item())
            print(row, flush=True)
            history.append(row)
        if progress == 1:
            tmp = WEIGHTS.with_suffix('.tmp')
            torch.save(
                dict(adapter=net.state_dict(), scale_gate=True, refine_step=it,
                     step=torch.load(path, map_location='cpu', weights_only=True)['step']), tmp)
            tmp.replace(WEIGHTS)
            dump('refine_history.json', dict(fit=names('fit'), batch=batch, history=history))
            return


if __name__ == '__main__':
    with torch.cuda.stream(torch.cuda.Stream()):
        refine()
