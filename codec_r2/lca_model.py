"""Decoder-only residuals. All masks have the latent's channel permutation."""
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

WEIGHTS = Path(__file__).with_name('checkpoints') / 'lca_r2.pt'


class Block(nn.Module):

    def __init__(self, n, k):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(n, n, k, padding=k // 2, groups=n),
                                  nn.Conv2d(n, n * 2, 1), nn.SiLU(), nn.Conv2d(n * 2, n, 1))
        self.film = nn.Linear(1, 2 * n)
        nn.init.zeros_(self.film.bias)
        nn.init.normal_(self.film.weight, std=.05)

    def forward(self, x, q):
        g, b = self.film(q).unsqueeze(-1).unsqueeze(-1).chunk(2, 1)
        return x + .5 * self.body(x * (1 + g) + b)


class Head(nn.Module):

    def __init__(self, inputs, n, out, depth):
        super().__init__()
        self.input = nn.Conv2d(inputs, n, 1)
        self.blocks = nn.ModuleList(Block(n, 3 + 2 * (j % 2)) for j in range(depth))
        self.out = nn.Conv2d(n, out, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, inputs, q):
        x = self.input(torch.asinh(torch.cat(inputs, 1)))
        q = x.new_full(
            (x.size(0), 1), q / 63.) if isinstance(q, int) else q.float().reshape(-1, 1) / 63.
        for block in self.blocks:
            x = block(x, q)
        return self.out(x)


class ProgressiveLatticeAdapter(nn.Module):

    def __init__(self):
        super().__init__()
        self.scale_gate = False
        self.video = Head(7 * 128, 160, 128, 4)
        self.feature = Head(640, 128, 256, 3)
        self.image = Head(5 * 256, 192, 256, 4)

    def complete_p(self, a, m, s, c, par, qd, q):
        dy = self.video((a, m * c, s * c, c, par), q)
        if self.scale_gate:
            dy = dy * (2 * s).clamp(.05, 2.)
        return (a + (m + dy) * c) * qd

    def align(self, f, ctx, c, q):
        return f + .05 * self.feature((f, ctx, F.interpolate(c, scale_factor=2)), q)

    def complete_i(self, a, m, s, c, reduced, qd, q):
        dy = self.image((a, m, s, c, reduced), q)
        if self.scale_gate:
            dy = dy * (2 * s).clamp(.05, 2.)
        return (a + m + dy * c) * qd

    @classmethod
    def trained(cls, device='cpu', path=WEIGHTS):
        net = cls()
        state = torch.load(path, map_location="cpu", weights_only=True)
        net.scale_gate = state.get("scale_gate", False)
        net.load_state_dict(state["adapter"])
        return net.to(device).eval().requires_grad_(False)
