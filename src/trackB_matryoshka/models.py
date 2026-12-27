"""Rate-scalable packetization with optional transmitter-only conditioning."""

import torch
import torch.nn.functional as F
from torch import nn

from l1l2_core.models import ConvNeXtJSCC, normalize, pack


class ConvNeXtMIMOJSCC(ConvNeXtJSCC):
    def __init__(self, complex_width=8):
        if complex_width not in (4, 8, 16):
            raise ValueError(complex_width)
        super().__init__(complex_width)
        self.coords_per_mode = complex_width // 4

    def _streams(self, code):
        return code.view(len(code), -1, 4, self.coords_per_mode).transpose(1, 2).reshape(
            len(code), 4, -1
        )

    def _puncture(self, z, size):
        n = size**2 * self.width // (96 * 4)
        idx = torch.arange(n, device=z.device) * z.size(2) // n
        return normalize(z[:, :, idx], n)

    def packets(self, x):
        return self._puncture(self._streams(self.encode(x)), x.size(-1))

    def restore(self, w, r, size):
        h, q, c = self.grid(size)
        m = h * q * c // 4
        n = w.size(-1)

        def native(u):
            if n != m:
                idx = torch.arange(n, device=w.device) * m // n
                v = u.new_zeros(len(w), 4, m)
                v[:, :, idx] = u
                u = v
            return u.view(len(w), 4, -1, self.coords_per_mode).transpose(1, 2).reshape(
                len(w), -1
            )

        return native(w), native(r.expand_as(w))


class KappaConvNeXtMIMOJSCC(ConvNeXtMIMOJSCC):
    def __init__(self, complex_width=8, hidden_dim=8):
        super().__init__(complex_width)
        self.trunk = nn.Sequential(nn.Linear(4, hidden_dim), nn.SiLU())
        self.film1 = nn.Linear(hidden_dim, 128)
        self.film2 = nn.Linear(hidden_dim, 192)
        self.cayley_proj = nn.Linear(hidden_dim, 6)
        for head in (self.film1, self.film2, self.cayley_proj):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        self.register_buffer("upper", torch.triu_indices(4, 4, 1), persistent=False)
        self.register_buffer("eye", torch.eye(4), persistent=False)

    def _embedding(self, h):
        angle = torch.pi * h
        return self.trunk(torch.stack((h, 1 - h, angle.cos(), angle.sin()), -1))

    def cayley(self, h, hidden=None):
        with torch.autocast(h.device.type, enabled=False):
            h = h.float().reshape(-1)
            if hidden is None:
                hidden = self._embedding(h)
            a = h[:, None] * self.cayley_proj(hidden.float())
            upper = a.new_zeros(len(h), 4, 4)
            upper[:, self.upper[0], self.upper[1]] = a
            skew = upper - upper.mT
            return torch.linalg.solve(self.eye + skew, self.eye - skew)

    @staticmethod
    def _modulate(x, params):
        gamma, beta = params[:, :, None, None].chunk(2, 1)
        return x * (1 + gamma) + beta

    def packets(self, x, h_cond):
        h = h_cond.reshape(len(x)).float()
        hidden = self._embedding(h)
        size = x.size(-1)
        y = F.pad(x, (0, (-size) % 12, 0, 0), mode="reflect")
        y = y.contiguous(memory_format=torch.channels_last)
        for i, layer in enumerate(self.enc):
            y = layer(y)
            if i == 3:
                y = self._modulate(y, self.film1(hidden))
            if i == 5:
                y = self._modulate(y, self.film2(hidden))
        raw = self._streams(pack(y))
        q = self.cayley(h, hidden)
        mixed = torch.einsum("bij,bjn->bin", q.to(raw.dtype), raw)
        return self._puncture(mixed, size)
