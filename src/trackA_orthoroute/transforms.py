"""Fixed real orthogonal routes. Every fit and ordering decision uses CPU float64."""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


def _check(q):
    assert q.ndim == 2 and q.size(0) == q.size(1)
    assert (q @ q.T - torch.eye(len(q), dtype=q.dtype)).abs().max() < 1e-6


def _dct(n):
    i = torch.arange(n, dtype=torch.double)
    q = ((math.pi / n) * i[:, None] * (i + 0.5)).cos() * math.sqrt(2 / n)
    q[0] /= math.sqrt(2)
    return q


def _tiles(z, tile):
    return F.pixel_unshuffle(z, tile).movedim(1, -1).reshape(-1, z.size(1) * tile**2)


def _rank(q, tiles):
    order = (tiles @ q.T).square().mean(0).argsort(descending=True)
    return q[order]


def _klt(x):
    return torch.linalg.eigh((x.T @ x) / len(x)).eigenvectors.flip(1).T.contiguous()


@dataclass
class OrthoTransform:
    name: str
    tile: int
    matrix: torch.Tensor

    def __post_init__(self):
        _check(self.matrix)
        self.dim = len(self.matrix)

    def forward_streams(self, z, num_streams=4):
        if self.dim % num_streams or z[0].numel() % (2 * num_streams):
            raise ValueError("Streams need equal dimensions and pairs of real coordinates")
        tiles = F.pixel_unshuffle(z, self.tile)
        code = torch.einsum("ij,bjhw->bihw", self.matrix.to(z), tiles)
        return code.reshape(len(z), num_streams, -1)

    def inverse_streams(self, u, h, w, num_streams=4):
        assert u.size(1) == num_streams and h % self.tile == w % self.tile == 0
        code = u.reshape(len(u), self.dim, h // self.tile, w // self.tile)
        return F.pixel_shuffle(torch.einsum("ji,bjhw->bihw", self.matrix.to(u), code), self.tile)

    def serialize(self):
        return self.matrix.tolist()


class GlobalDCT16xKLT32:
    """Channel-major Kronecker basis followed by a fixed coefficient permutation."""

    name, dim, tile = "GlobalDCT16xKLT32", 8192, 16

    def __init__(self, cal, channel):
        self.channel = channel
        self.dct = _dct(16)
        _check(channel)
        _check(self.dct)
        self.order = self._project(cal).square().mean(0).argsort(descending=True)
        self.undo = self.order.argsort()

    def _project(self, z):
        assert z.shape[1:] == (32, 16, 16)
        d = self.dct.to(z)
        spatial = d @ z @ d.T
        return (self.channel.to(z) @ spatial.flatten(2)).flatten(1)

    def forward_streams(self, z, num_streams=4):
        if self.dim % (2 * num_streams):
            raise ValueError(num_streams)
        code = self._project(z).index_select(1, self.order.to(z.device))
        return code.reshape(len(z), num_streams, -1)

    def inverse_streams(self, u, h, w, num_streams=4):
        assert (h, w) == (16, 16) and u.size(1) == num_streams
        code = u.flatten(1).index_select(1, self.undo.to(u.device))
        spatial = self.channel.to(u).T @ code.reshape(len(u), 32, -1)
        d = self.dct.to(u)
        return d.T @ spatial.reshape(len(u), 32, h, w) @ d

    def serialize(self):
        return dict(channel=self.channel.tolist(), dct=self.dct.tolist(), order=self.order.tolist())


def fit_sd(cal):
    z = cal.detach().to(device="cpu", dtype=torch.double)
    assert z.size(1) == 4
    flat = z.movedim(1, -1).reshape(-1, 4)
    axes = torch.linalg.eigh(torch.cov(flat.T)).eigenvectors.T.contiguous()
    haar = torch.tensor(
        [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], dtype=z.dtype
    ) / 2
    spatial = torch.kron(torch.eye(4, dtype=z.dtype), haar).view(4, 4, 16).transpose(0, 1)
    a, b = _tiles(z, 2), _tiles(z, 4)
    d = _dct(4)
    matrices = {
        "RawIdentity16": torch.eye(16, dtype=z.dtype),
        "SpatialHaar16": spatial.reshape(16, 16),
        "SepHaarPCA16": _rank(torch.kron(axes, haar), a),
        "FullKLT16": _klt(a),
        "FullKLT16_Centered": _klt(a - a.mean(0)),
        "SepDCT4x4PCA64": _rank(torch.kron(axes, torch.kron(d, d)), b),
        "FullKLT64": _klt(b),
    }
    return {k: OrthoTransform(k, 2 if len(q) == 16 else 4, q) for k, q in matrices.items()}


def fit_vq(cal):
    z = cal.detach().to(device="cpu", dtype=torch.double)
    assert z.shape[1:] == (32, 16, 16)
    channel = _klt(z.movedim(1, -1).reshape(-1, 32))
    joint = _klt(_tiles(z, 2))
    gen = torch.Generator().manual_seed(31415)
    q, r = torch.linalg.qr(torch.randn(32, 32, dtype=z.dtype, generator=gen))
    eye = torch.eye(4, dtype=z.dtype)
    matrices = {
        "RawIdentity32": torch.eye(128, dtype=z.dtype),
        "RandomOrtho32": torch.kron((q * r.diagonal().sign()).contiguous(), eye),
        "ChannelKLT32": torch.kron(channel, eye),
        "JointKLT128": joint,
        "JointKLT128_AntiSorted": joint.view(4, 32, 128).flip(0).reshape(128, 128),
    }
    routes = {k: OrthoTransform(k, 2, mat) for k, mat in matrices.items()}
    routes[GlobalDCT16xKLT32.name] = GlobalDCT16xKLT32(z, channel)
    return routes


def calibrate(routes, cal, m=4):
    """Wave 3 lam averages relative powers per image. Ky Fan shares pool raw energy."""
    z = cal.detach().to(device="cpu", dtype=torch.double)
    tables, diagnostics = {}, {}
    for name, route in routes.items():
        u = route.forward_streams(z, m)
        e = u.square().mean(2)
        lam = (e / e.mean(1, keepdim=True)).mean(0, keepdim=True)
        tables[name] = (lam.to(cal), e.to(cal))
        if isinstance(route, OrthoTransform):
            coeff = u.reshape(len(u), route.dim, -1)
            centered = coeff.var((0, 2), correction=0).reshape(m, -1).sum(1)
        else:
            centered = u.var(0, correction=0).sum(1)
        diagnostics[name] = {
            "lam": lam[0].tolist(),
            "relative_pct": (100 * lam[0] / m).tolist(),
            "energy_pct": (100 * e.sum(0) / e.sum()).tolist(),
            "centered_pct": (100 * centered / centered.sum()).tolist(),
        }
    return tables, diagnostics


def subspaces(routes):
    comparisons = {}
    for left, right in [
        ("SepHaarPCA16", "SpatialHaar16"),
        ("SepHaarPCA16", "FullKLT16"),
        ("FullKLT16", "FullKLT16_Centered"),
        ("SepDCT4x4PCA64", "FullKLT64"),
    ]:
        k = routes[left].dim // 4
        a, b = routes[left].matrix[:k], routes[right].matrix[:k]
        angles = torch.linalg.svdvals(a @ b.T).clamp(0, 1).acos().rad2deg()
        comparisons[left + "/" + right] = {
            "principal_angles_deg": angles.tolist(),
            "projector_frobenius": (a.T @ a - b.T @ b).norm().item(),
        }
    return comparisons
