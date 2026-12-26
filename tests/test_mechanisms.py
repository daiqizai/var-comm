"""Fast CPU regression tests for the two physical mechanisms."""

import unittest

import torch

from l1l2_core.channels import cn, equalize
from l1l2_core.grouping import Layout, calibrate, differential, haar, joint_lmmse
from l1l2_core.models import normalize
from l1l2_core.payload import energy_kernel, fused, posterior


class Mechanisms(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(785)

    def test_shell_variance(self):
        for length in (8, 32, 64):
            z = normalize(cn((20000, length), "cpu"), length)
            g, n0 = 1.6, 0.12
            y = g**0.5 * z + n0**0.5 * cn(z.shape, "cpu")
            power = y.abs().square().mean(1) - n0
            self.assertAlmostEqual(power.mean().item(), g, delta=0.006)
            self.assertAlmostEqual(power.var().item() * length, 2 * g * n0 + n0 * n0, delta=0.012)

    def test_bayes(self):
        # Under a constant shell, the posterior power error must be orthogonal
        # to bounded functions of the measurements, up to MC and grid error.
        length, n0, err = 16, 0.1, 0.2
        a = cn((1000, 64, 1), "cpu") * (1 - err) ** 0.5
        h = a + cn(a.shape, "cpu") * err**0.5
        y = h + n0**0.5 * cn((1000, 64, length), "cpu")
        table = posterior(energy_kernel(length, n0, "cpu"), err)
        _, _, g = fused(y, a, n0, table)
        residual = g - h.abs().square()
        self.assertLess(residual.square().mean(), 0.02)
        self.assertLess(abs(residual.mean()), 0.002)
        self.assertLess(abs((residual * a.abs()).mean()), 0.003)

    def test_layout_haar(self):
        for grid in [(32, 32, 2), (32, 22, 8)]:
            x = cn((8, grid[0] * grid[1] * grid[2]), "cpu")
            cfg, *_ = calibrate(x, grid)
            layout = Layout(grid, cfg, x.device)
            torch.testing.assert_close(x, layout.flatten(layout.group(x)))
            torch.testing.assert_close(x, haar(haar(x, grid), grid))
            for mapping in (layout.random, layout.same, layout.spread):
                self.assertTrue((mapping.flatten().bincount() == 16).all())
            self.assertTrue((layout.spread.sort(1).values.diff(dim=1) > 0).all())

    def test_covariance_receiver(self):
        y = cn((7, 16, 16), "cpu")
        a = cn(y.shape, "cpu")
        mu = torch.zeros(2, 1, 16, dtype=y.dtype)
        cov = torch.eye(16, dtype=y.dtype).expand(2, -1, -1)
        for rho in (0.0, 0.5, 1.0):
            w = joint_lmmse(y, a, 0.1, 0.2, rho, mu, cov)
            torch.testing.assert_close(w, equalize(y, a, 0.1, 0.2)[0])

    def test_sign_prediction(self):
        x = cn((2048, 32, 16), "cpu")
        x[..., 1::2] = x[..., ::2] * 0.7
        e = cn(x.shape, "cpu")
        shared = e[..., ::2].repeat_interleave(2, -1)
        for sign in (1, -1):
            y = x.clone()
            y[..., 1::2] *= sign
            delta = differential(e * y) - differential(shared * y)
            self.assertAlmostEqual(delta.mean().item(), 1.4 * sign, delta=0.03)


if __name__ == "__main__":
    unittest.main()
