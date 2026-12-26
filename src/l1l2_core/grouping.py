"""Deterministic train-calibrated grouping and joint complex linear estimation."""

import torch


def tiles(grid, height, width, vertical, device):
    """Flat indices, returned in [plane, tile, adjacent-pair coordinate] order."""
    h, w, c = grid
    order = torch.arange(h * w * c, device=device).view(h // height, height, w // width, width, c)
    axes = (4, 0, 2, 3, 1) if vertical else (4, 0, 2, 1, 3)
    return order.permute(axes).reshape(c, -1, 16)


def calibrate(z, grid):
    """Select the tile size and pair axis on COCO only. No image-specific mapping."""
    h, w, c = grid
    candidates = []
    for height in (1, 2, 4, 8, 16):
        width = 16 // height
        if h % height or w % width:
            continue
        for vertical in (False, True):
            if (height if vertical else width) == 1:
                continue
            idx = tiles(grid, height, width, vertical, z.device)
            x = z[:, idx].transpose(0, 1).reshape(c, -1, 16)
            mu = x.mean(1, keepdim=True)
            centered = x - mu
            cov = centered.transpose(1, 2) @ centered.conj() / x.size(1)
            var = cov.diagonal(dim1=-2, dim2=-1).real.clamp_min(1e-9).sqrt()
            corr = cov.real / (var[:, :, None] * var[:, None, :])
            pair = corr[:, ::2, 1::2].diagonal(dim1=-2, dim2=-1).mean().item()
            group = ((corr.sum((1, 2)) - 16) / 240).mean().item()
            candidates.append(
                (
                    {
                        "height": height,
                        "width": width,
                        "vertical": vertical,
                        "pair_corr": pair,
                        "group_corr": group,
                    },
                    mu,
                    cov,
                )
            )
    return max(candidates, key=lambda a: a[0]["group_corr"] + a[0]["pair_corr"])


def haar(x, grid, inverse=False, variance=False):
    """Separable orthogonal Haar. The symmetric kernel is its own inverse.
    Squared coefficients transport reliability on synthesis.
    """
    h, w, c = grid
    a, b, d, e = (
        x.reshape(len(x), h // 2, 2, w // 2, 2, c).permute(0, 1, 3, 5, 2, 4).flatten(-2).unbind(-1)
    )
    if variance:
        parts = [(a + b + d + e) * 0.25] * 4
    else:
        parts = [
            (a + b + d + e) * 0.5,
            (a - b + d - e) * 0.5,
            (a + b - d - e) * 0.5,
            (a - b - d + e) * 0.5,
        ]
    y = torch.stack(parts, -1).reshape(len(x), h // 2, w // 2, c, 2, 2)
    return y.permute(0, 1, 4, 2, 5, 3).reshape_as(x)


def joint_lmmse(y, a, n0, error, rho, mu, cov):
    """Cov(z,y)=C A^H. Cov(y) includes E[zz^H] Hadamard Cov(e)."""
    size = y.shape
    y, a = [v.reshape(len(y), len(mu), -1, 16) for v in (y, a)]
    centered = y - a * mu
    cross = cov[:, None] * a.conj().unsqueeze(-2)
    eye = torch.eye(16, device=y.device)
    moment = cov + mu.transpose(1, 2) * mu.conj()
    residual = error * (rho + (1 - rho) * eye) * moment + n0 * eye
    yy = a.unsqueeze(-1) * cross + residual[:, None]
    # Independent positive-definite 16x16 systems. No iterations or channel oracle.
    weights, info = torch.linalg.solve_ex(yy, centered.unsqueeze(-1))
    if info.any():
        raise ArithmeticError("Singular observation covariance")
    return (mu + (cross @ weights).squeeze(-1)).reshape(size)


def differential(err):
    return (err[..., ::2] - err[..., 1::2]).abs().square().mean((1, 2))


class Layout:
    def __init__(self, grid, config, device):
        self.grid = grid
        self.index = tiles(
            grid, config["height"], config["width"], config["vertical"], device
        ).flatten()
        self.undo = self.index.argsort()
        count = self.index.numel() // 16
        assert count >= 16
        block = torch.arange(count, device=device)[:, None]
        slot = torch.arange(16, device=device)
        self.same = block.expand(-1, 16)
        self.spread = (block + (slot * count) // 16) % count
        gen = torch.Generator(device=device).manual_seed(302)
        self.random = torch.randperm(count * 16, device=device, generator=gen).view(count, 16) // 16
        self.sign = 1 - 2 * (slot % 2)

    def group(self, x):
        return x[:, self.index].view(len(x), -1, 16)

    def flatten(self, x):
        return x.flatten(1)[:, self.undo]
