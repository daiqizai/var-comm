"""Analytic controls for packet weighting, orthogonal transforms and power budgets."""

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from run_exp4b_tele_matryoshka_mimo import gaps
from run_exp5b_orthoroute_dissection import (
    band_power,
    inverse,
    mmse_power,
    project,
    receive,
    transforms,
)


class Wave3(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(83)

    def test_gaps(self):
        gamma = torch.tensor(
            [[8, 8, 8, 8], [12, 0, 0, 0], [15, 7, 3, 1], [0, 0, 0, 0]], dtype=torch.float64
        )
        torch.testing.assert_close(
            gaps(gamma),
            torch.tensor(
                [[0, 0, 0, 1], [1, 0, 0, 0], [0.25] * 4, [0, 0, 0, 1]], dtype=torch.float64
            ),
        )
        w = gaps(torch.rand(100, 4).sort(descending=True).values)
        self.assertTrue((w >= 0).all())
        torch.testing.assert_close(w.sum(1), torch.ones(100))

    def test_kkt(self):
        s = torch.rand(500, 4, dtype=torch.float64).sort(descending=True).values
        lam = torch.rand(1, 4, dtype=torch.float64) + 0.01
        for n0 in [1.0, 0.25, 0.01]:
            p = mmse_power(s, lam, n0)
            self.assertTrue((p >= 0).all())
            torch.testing.assert_close(p.sum(1), torch.full_like(p[:, 0], 4))
            utility = lam * s.square() * n0 / (n0 + p * s.square()).square()
            target = utility.amax(1, keepdim=True).expand_as(p)
            torch.testing.assert_close(utility[p > 0], target[p > 0], atol=1e-10, rtol=1e-10)

    def test_transforms(self):
        x = torch.randn(12, 4, 16, 16)
        mats = transforms(x)
        torch.testing.assert_close(mats[7].view(4, 4, 16), mats[5].view(4, 4, 16).flip(0))
        for mat in mats:
            torch.testing.assert_close(mat @ mat.T, torch.eye(16), atol=1e-6, rtol=0)
            torch.testing.assert_close(inverse(project(x, mat), mat), x)
        constant = torch.ones_like(x)
        self.assertTrue((project(constant, mats[3])[:, 4:] == 0).all())

    def test_rescaling(self):
        x = torch.randn(12, 16, 8, 8)
        s = torch.ones(len(x), 4)
        rms = (2 * x.square().mean((1, 2, 3), keepdim=True)).sqrt()
        prior = band_power(x).mean(0, keepdim=True)
        for i in (4, 5, 6):
            w, _, obs, _, p = receive(x, rms, 1.0, s, 1e-9, torch.zeros_like(x), prior, i)
            torch.testing.assert_close(obs, x / rms)
            torch.testing.assert_close(w, x / rms)
            tx = x.view(len(x), 4, -1) / rms.flatten()[:, None, None]
            tx = tx * (p / band_power(x)).sqrt().unsqueeze(-1)
            torch.testing.assert_close(2 * tx.square().mean(2), p)
            if i == 4:
                torch.testing.assert_close(p, s)
            torch.testing.assert_close(p.sum(1), torch.full_like(p[:, 0], 4.0))


if __name__ == "__main__":
    unittest.main()
