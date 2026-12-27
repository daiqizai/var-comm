"""EXP-1 training. Only manifest-selected backbone rows reach the optimizers."""
import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import scipy.io
import torch
from torch import nn
from torch.nn import functional as F

SEED = 41703
S_GRID = [0., 1.2, 2.4, 3.6]
SIGMAS = [.65, 1.05, 1.55]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def configure():
    import os
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '3' or torch.cuda.device_count() != 1:
        raise RuntimeError('Run with CUDA_VISIBLE_DEVICES=3')
    torch.manual_seed(SEED)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True


def load_rows(matfile, rows):
    ids = [r['mat_index'] for r in rows]
    hashes = [r['rgb_sha256'] for r in rows]
    assert len(set(ids)) == len(set(hashes)) == len(rows) and min(ids) >= 0
    mat = scipy.io.loadmat(matfile, variable_names=['X', 'y'])
    rgb = np.ascontiguousarray(mat['X'].transpose(3, 0, 1, 2)[ids])
    labels = mat['y'].reshape(-1)[ids].astype(np.int64) % 10
    assert labels.tolist() == [r['digit'] for r in rows]
    assert [hashlib.sha256(x).hexdigest() for x in rgb] == hashes
    return (torch.as_tensor(rgb, device='cuda').permute(0, 3, 1, 2).float() / 255,
            torch.as_tensor(labels, device='cuda'))


def conv(i, o, stride=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, stride, 1, bias=False),
                         nn.BatchNorm2d(o), nn.SiLU())


class Residual(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.block = nn.Sequential(conv(n, n), conv(n, n))

    def forward(self, x):
        return x + self.block(x)


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(conv(3, 48), conv(48, 64), nn.MaxPool2d(2), Residual(64),
                                 conv(64, 128), nn.MaxPool2d(2), Residual(128),
                                 conv(128, 256), nn.MaxPool2d(2), Residual(256))
        self.out = nn.Sequential(nn.AvgPool2d(2), nn.Flatten(), nn.Dropout(.25),
                                 nn.Linear(1024, 10))

    def forward(self, x, features=False):
        x = x - x.mean((2, 3), keepdim=True)
        x = x / (x.square().mean((1, 2, 3), keepdim=True) + .0004).sqrt()
        h = self.net(x)
        logits = self.out(h)
        return (logits, h.flatten(1)) if features else logits


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(conv(3, 48), conv(48, 64, 2), Residual(64),
                                 conv(64, 128, 2), Residual(128), conv(128, 192, 2),
                                 Residual(192), nn.Flatten(), nn.Linear(3072, 16))

    def forward(self, x):
        return F.normalize(self.net((x - .45) * 4), dim=1) * 4


class Decoder(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(16, 3072), nn.Unflatten(1, (192, 4, 4)),
                         Residual(192), nn.Upsample(scale_factor=2), conv(192, 128),
                         Residual(128), nn.Upsample(scale_factor=2), conv(128, 64),
                         Residual(64), nn.Upsample(scale_factor=2), conv(64, 32),
                         nn.Conv2d(32, 3, 3, padding=1), nn.Sigmoid())


class Score(nn.Module):
    """Variance-preserving diffusion with angle t, alpha=cos(t), std=sin(t)."""
    def __init__(self):
        super().__init__()
        self.register_buffer('freq', torch.arange(1., 9.))
        self.input = nn.Linear(42, 384)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(384), nn.Linear(384, 512), nn.SiLU(),
                          nn.Linear(512, 384)) for _ in range(4)])
        self.out = nn.Linear(384, 16)

    def forward(self, xt, t, ctx):
        phase = t * self.freq
        h = self.input(torch.cat([xt, phase.sin(), phase.cos(), ctx * 4], 1))
        for block in self.blocks:
            h = h + block(h)
        return self.out(h)


def frozen(model):
    return model.eval().requires_grad_(False)


def augment(x):
    n = len(x)
    r = torch.rand(n, 7, device=x.device) * 2 - 1
    a, b, c, d, e, f, g = r.unbind(1)
    theta = torch.stack([1 + .13*a, .15*b, .14*c, -.09*b, 1 + .13*d, .14*e], 1)
    grid = F.affine_grid(theta.view(n, 2, 3), x.size(), align_corners=False)
    x = F.grid_sample(x, grid, padding_mode='reflection', align_corners=False)
    x = torch.where((f < -.65)[:, None, None, None], 1 - x, x)
    return x + torch.randn_like(x) * (.012 * (1 + g[:, None, None, None]))


def batches(n):
    return torch.randperm(n, device='cuda').split(256)


def train_reader(x, y, epochs, name):
    net = Reader().cuda().to(memory_format=torch.channels_last)
    ema = frozen(copy.deepcopy(net))
    opt = torch.optim.AdamW(net.parameters(), lr=.003, fused=True)
    lr = torch.optim.lr_scheduler.OneCycleLR(opt, .003, epochs=epochs,
                                              steps_per_epoch=math.ceil(len(x)/256), pct_start=.12)
    for ep in range(epochs):
        for idx in batches(len(x)):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', torch.bfloat16):
                logits = net(augment(x[idx]).contiguous(memory_format=torch.channels_last))
                loss = F.cross_entropy(logits, y[idx], label_smoothing=.03)
            loss.backward()
            opt.step()
            lr.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), .065)
                for a, b in zip(ema.buffers(), net.buffers()):
                    a.copy_(b)
        if ep % 10 == 9 or ep == epochs - 1:
            print(name, ep+1, 'train loss', loss.item(), flush=True)
    return ema


def train_codec(x, teacher):
    enc, dec = [m.cuda().to(memory_format=torch.channels_last) for m in (Encoder(), Decoder())]
    targets = [teacher(v, True) for v in x.split(256)]
    logits, feat = [torch.cat(t) for t in zip(*targets)]
    opt = torch.optim.AdamW([*enc.parameters(), *dec.parameters()], fused=True)
    lr = torch.optim.lr_scheduler.OneCycleLR(opt, .002, epochs=60,
                                              steps_per_epoch=math.ceil(len(x)/256), pct_start=.1)
    for ep in range(60):
        for idx in batches(len(x)):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', torch.bfloat16):
                z = enc(x[idx].contiguous(memory_format=torch.channels_last))
                pred = dec(z + torch.randn_like(z) * .12)
                g, h = teacher(pred, True)
                pixel = F.mse_loss(pred, x[idx])
                percept = 1 - F.cosine_similarity(h.float(), feat[idx]).mean()
                distill = F.kl_div(g.log_softmax(1), logits[idx].softmax(1), reduction='batchmean')
                loss = pixel + .02 * percept + .004 * distill
            loss.backward()
            opt.step()
            lr.step()
        if ep % 10 == 9:
            print('codec', ep+1, pixel.item(), percept.item(), distill.item(), flush=True)
    return frozen(enc), frozen(dec)


def train_score(z, y):
    score = Score().cuda()
    opt = torch.optim.AdamW(score.parameters(), fused=True)
    steps, n = 8000, 1024
    lr = torch.optim.lr_scheduler.OneCycleLR(opt, .0015, total_steps=steps, pct_start=.06)
    order = y.argsort()
    count = y.bincount(minlength=10)
    start = count.cumsum(0) - count
    s = torch.tensor(S_GRID, device='cuda')
    eye = torch.eye(10, device='cuda')
    for i in range(steps):
        # Sample context first, then digit from the governed prior and a uniform
        # image within that digit. SVHN frequency skew cannot change P(d|ctx).
        a = torch.randint(10, (n,), device='cuda')
        b = (a + torch.randint(1, 10, (n,), device='cuda')) % 10
        p = torch.sigmoid(-s[torch.randint(len(s), (n,), device='cuda')])
        digit = torch.where(torch.rand_like(p) < p, b, a)
        idx = order[start[digit] + (torch.rand_like(p) * count[digit]).long()]
        ctx = torch.lerp(eye[a], eye[b], p[:, None])
        ctx *= (torch.rand(n, 1, device='cuda') >= .15)
        t = torch.rand(n, 1, device='cuda') * (math.pi/2)
        noise = torch.randn_like(z[idx])
        xt = t.cos() * z[idx] + t.sin() * noise
        opt.zero_grad(set_to_none=True)
        loss = F.mse_loss(score(xt, t, ctx), noise)
        loss.backward()
        opt.step()
        lr.step()
        if (i+1) % 2000 == 0:
            print('score', i+1, loss.item(), flush=True)
    return frozen(score)


def train(manifest, matfile, directory):
    rows = json.loads(manifest.read_text())['backbone_train']
    assert len(rows) == 10000
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'backbone.pt'
    if path.exists():
        raise FileExistsError('Use a fresh checkpoint directory or load the frozen backbone')
    x, y = load_rows(matfile, rows)
    reader = train_reader(x, y, 65, 'reader')
    # Separate perceptual teacher keeps C_eval independent of codec training.
    teacher = train_reader(x, y, 35, 'teacher')
    enc, dec = train_codec(x, teacher)
    z = torch.cat([enc(v) for v in x.split(256)])
    score = train_score(z, y)
    torch.save(dict(models=[m.state_dict() for m in (reader, enc, dec, score)],
                    train_hashes=[r['rgb_sha256'] for r in rows],
                    train_ids=[r['mat_index'] for r in rows],
                    source_sha256=digest(__file__), seed=SEED), path)
    print('saved', path.name, digest(path), flush=True)


def restore(directory):
    state = torch.load(directory / 'backbone.pt', map_location='cpu', weights_only=True)
    assert state['source_sha256'] == digest(__file__)
    nets = [Reader(), Encoder(), Decoder(), Score()]
    for model, weights in zip(nets, state.pop('models'), strict=True):
        model.load_state_dict(weights)
        frozen(model.cuda())
    return nets, state
