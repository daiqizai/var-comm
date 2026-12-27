"""Factorial gates, training-only normalization and Wave 2 patch control."""
import torch
import torch.nn.functional as F
from torch import nn

from . import DOMAINS, load_pt, save_pt
from .endpoints import blend, grid_costs, lpips, minibatch, stream


def sobel(x):
    k = x.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 8
    return F.conv2d(x.mean(1, keepdim=True), torch.stack((k, k.T))[:, None], padding=1)


def edges(x):
    return sobel(x).norm(dim=1, keepdim=True)


def local_std(x, pool):
    return (pool(x.square()) - pool(x).square()).clamp_min(0).mean(1, keepdim=True).sqrt()


def features(batch, domain):
    if domain == DOMAINS[0]:
        a, b = batch["mu"], batch["g"]
        d = b - a
        pool = lambda x: F.avg_pool2d(x, 4)
        lap = a.new_tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]])[None, None]
        imgs = (a, b, d)
        parts = [pool(x) for x in (*imgs, d.square())]
        parts += [pool(edges(x)) for x in imgs]
        parts += [local_std(x, pool) for x in imgs]
        parts += [pool(F.conv2d(x.mean(1, keepdim=True), lap, padding=1).square()) for x in (a,b)]
    else:
        assert domain == DOMAINS[1]
        a, b = batch["fid"], batch["gen"]
        d = b - a
        pool = lambda x: F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)
        parts = [a, b, d, d.square(), edges(a), edges(b), local_std(a, pool), local_std(d, pool)]
    return torch.cat([*parts, F.interpolate(batch["csi"], size=parts[0].shape[-2:])], 1)


def patch_features(batch):
    a, b = batch["mu"], batch["g"]
    parts = [t for x in (a, b) for t in (x, x.square(), sobel(x).abs())]
    parts.append((a-b).square().mean(1, keepdim=True))
    return torch.cat([F.avg_pool2d(torch.cat(parts, 1), 32), batch["csi"]], 1)


def smooth(a, size):
    return F.interpolate(a, size=size, mode="bilinear", align_corners=False)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.dw = nn.Conv2d(c, c, 5, padding=2, groups=c)
        self.norm = nn.LayerNorm(c)
        self.film = nn.Linear(1, 2*c)
        self.ff = nn.Sequential(nn.Linear(c, 2*c), nn.GELU(), nn.Linear(2*c, c))

    def forward(self, x, cond):
        f = self.norm(self.dw(x).movedim(1, -1))
        gain, bias = self.film(cond)[:, None, None].chunk(2, -1)
        return x + self.ff(f * (1+gain) + bias).movedim(-1, 1)


class ContextGateUNet(nn.Module):
    def __init__(self, domain, policy):
        super().__init__()
        assert domain in DOMAINS and policy in range(3, 7)
        self.domain = domain
        self.policy = policy
        self.register_buffer("mean", torch.zeros(1, 24, 1, 1))
        self.register_buffer("std", torch.ones_like(self.mean))
        self.stem = nn.Conv2d(24, 32, 1)
        self.blocks = nn.ModuleList(Block(c) for c in (32, 48, 64, 48, 32))
        self.down1 = nn.Conv2d(32, 48, 1)
        self.down2 = nn.Conv2d(48, 64, 1)
        self.up2 = nn.Conv2d(64, 48, 1)
        self.up1 = nn.Conv2d(48, 32, 1)
        self.head = nn.Conv2d(32, 1, 1)
        self.lambda_bias = nn.Linear(1, 1)
        nn.init.constant_(self.lambda_bias.weight, 3.)
        nn.init.constant_(self.lambda_bias.bias, -1.5)

    def standardize(self, f):
        x = (f - self.mean) / self.std
        if self.policy == 3:
            x[:, 20:] = 0
        elif self.policy == 4:
            x[:, :20] = 0
        elif self.policy == 5:
            x[:, 20:23] = 0
        return x

    def forward(self, f, lam):
        cond = lam.reshape(-1, 1).log1p()
        a, b, c, d, e = self.blocks
        x = a(self.stem(self.standardize(f)), cond)
        y = b(self.down1(F.avg_pool2d(x, 2)), cond)
        z = c(self.down2(F.avg_pool2d(y, 2)), cond)
        y = d(y + smooth(self.up2(z), y.shape[-2:]), cond)
        logits = self.head(e(x + smooth(self.up1(y), x.shape[-2:]), cond))
        if self.domain == DOMAINS[0]:
            logits = smooth(logits, (4*f.shape[-2], 4*f.shape[-1]))
        return (logits + self.lambda_bias(cond)[:, :, None, None]).sigmoid()


class PatchMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Sequential(nn.Conv2d(21, 48, 1), nn.SiLU(), nn.Conv2d(48, 48, 1),
                                nn.SiLU(), nn.Conv2d(48, 2, 1))
        self.register_buffer("mean", torch.zeros(1, 21, 1, 1))
        self.register_buffer("std", torch.ones_like(self.mean))

    def forward(self, f, lam):
        b, q = F.softplus(self.fc((f-self.mean)/self.std)).chunk(2, 1)
        q = q * 0.01
        return (lam * (b*0.06) / (2*q+1e-8)).clamp(0, 1), q


def normalize(model, f):
    sd, mean = torch.std_mean(f, (0, 2, 3), keepdim=True)
    model.mean.copy_(mean)
    model.std.copy_(sd.clamp_min(1e-5))


def fit_control(model, f, cost, lam, steps, grid):
    normalize(model, f)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    for _ in range(steps):
        ids = torch.randint(len(f), (48,))
        c = cost[ids].cuda()
        a, q = model(f[ids].cuda(), lam)
        risk = c[:, None, :, 0] + lam[:, :, None] * c[:, None, :, 1]
        j = (a*grid).long().clamp_max(grid-1)
        value = lambda i: risk.gather(2, i.unsqueeze(2)).squeeze(2)
        approx = torch.lerp(value(j), value(j+1), a*grid-j)
        target = 2*(c[:, -1:, 0] + c[:, :1, 0] - 2*c[:, grid//2:grid//2+1, 0])
        loss = (approx/(0.1+lam)).mean() + 0.002*((q+1e-4).log() -
                                                  (target.clamp_min(0)+1e-4).log()).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()


def fit_gate(engine, model, data, f, domain, seed, steps):
    normalize(model, f)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(1, steps-1), eta_min=2e-4)
    scaler = torch.amp.GradScaler("cuda", init_scale=128.)
    rng = torch.Generator().manual_seed(seed)
    levels = torch.tensor(engine.run.lams)
    bs, accum = (8, 1) if domain == DOMAINS[0] else (4, 2)
    keys = ["x", "mu", "g"] if domain == DOMAINS[0] else ["x", "fid", "gen"]
    for _ in range(steps):
        # Draw one stratified effective batch before splitting it so that
        # both domains and all four policies share the same sample stream.
        indices = torch.randint(len(f), (bs * accum,), generator=rng)
        strata = torch.randperm(len(levels), generator=rng)
        weights = levels[strata[torch.arange(bs * accum) % len(levels)]].cuda()
        opt.zero_grad(set_to_none=True)
        for idx, lam in zip(indices.split(bs), weights.split(bs)):
            batch = minibatch(data, idx, keys)
            alpha = model(f[idx].cuda(), lam)
            with torch.autocast("cuda"):
                out = blend(engine.vae, batch, domain, alpha)
            mse = (out - batch["x"]).square().mean((1, 2, 3))
            perceptual = lpips(engine.ev, batch["x"], out).flatten()
            loss = ((mse + lam * perceptual) / (0.05 + 0.35 * lam)).mean()
            scaler.scale(loss / accum).backward()
        scaler.step(opt)
        scaler.update()
        lr.step()
    assert torch.isfinite(loss)


def fit_domain(engine, data, domain):
    run = engine.run
    key = domain.split("-")[0]
    path = run.cache(key+"_train_costs")
    intervals = run.grid if run.smoke else 2 * run.grid
    if not path.exists():
        shards = []
        # Flush the costly VAE grid in chunks so an interrupted sweep loses
        # at most 32 images. Store patch maps at the Wave 2 resolution only.
        for start in range(0, len(data["x"]), 32):
            shard = run.cache(f"{key}_train_grid_{start}")
            if not shard.exists():
                maps, totals = [], []
                for i in range(start, min(start+32, len(data["x"])), 4):
                    b = minibatch(data, slice(i,i+4))
                    local, total = grid_costs(engine.vae, engine.ev, b, domain, intervals)
                    maps.append(local[:, ::intervals//run.grid].cpu())
                    totals.append(total.cpu())
                save_pt(shard, (torch.cat(maps), torch.cat(totals)))
            shards.append(load_pt(shard))
        save_pt(path, tuple(torch.cat(column) for column in zip(*shards)))
    cost, scores = load_pt(path)
    f = torch.cat([features(b, domain).cpu() for b in stream(data)])
    patch = torch.cat([patch_features(b).cpu() for b in stream(data)])
    lam = torch.tensor(run.lams, device="cuda")[None, :, None, None]
    mse, lp = scores.double().mean(0).T
    scalar = (mse + torch.tensor(run.lams)[:, None]*lp).argmin(1) / intervals
    scalar_path = run.checkpoint(key+"_scalar")
    if not scalar_path.exists() or not torch.equal(load_pt(scalar_path), scalar):
        save_pt(scalar_path, scalar)
    steps = 4 if run.smoke else (900 if domain == DOMAINS[0] else 450)
    for seed in run.seeds:
        for policy in range(3, 8):
            target = run.checkpoint(f"{key}_{seed}_{policy}")
            if target.exists():
                continue
            torch.manual_seed(seed)
            if policy == 7:
                model = PatchMLP().cuda()
                fit_control(model, patch, cost, lam, 3 if run.smoke else 700, run.grid)
            else:
                model = ContextGateUNet(domain, policy).cuda()
                fit_gate(engine, model, data, f, domain, seed, steps)
            save_pt(target, model.state_dict())
        print(domain, seed, "trained", flush=True)
    return dict(scalar=scalar.tolist(), steps=steps, pairs=len(f),
                micro_batch=8 if domain == DOMAINS[0] else 4,
                grad_accum=1 if domain == DOMAINS[0] else 2,
                params=[sum(p.numel() for p in ContextGateUNet(domain, i).parameters())
                        for i in range(3,7)], control_params=sum(p.numel() for p in PatchMLP().parameters()))


def load_gates(run, domain):
    key = domain.split("-")[0]
    gates = {}
    for seed in run.seeds:
        models = [ContextGateUNet(domain, i) for i in range(3, 7)] + [PatchMLP()]
        for i, model in enumerate(models, 3):
            model.load_state_dict(load_pt(run.checkpoint(f"{key}_{seed}_{i}")))
            model.eval().requires_grad_(False).cuda()
        gates[seed] = models
    return load_pt(run.checkpoint(key+"_scalar")).cuda(), gates
