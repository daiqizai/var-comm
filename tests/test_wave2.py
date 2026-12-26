"""Fast CPU invariance tests for the Wave 2 controls."""

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from run_exp3_ada_rdp import map_channel, mask_features
from run_exp4_matryoshka_mimo import ConvNeXtMIMOJSCC, waterfill
from run_exp5_subband_mimo_diff import calibrate, inverse, project


class Wave2(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3214)

    def test_iso(self):
        z = torch.randn(4, 2048, dtype=torch.complex64)
        for db in (3, 6, 10):
            for err in (0.001, 0.15, 0.3):
                w, obs, v, f = map_channel(z, 8, 1.0, 24, db, err)
                self.assertTrue(w.isfinite().all() and obs.isfinite().all())
                torch.testing.assert_close(v, torch.full_like(v, 0.5 * 10 ** (-db / 10)))
                torch.testing.assert_close(f[:, 2], torch.full_like(f[:, 2], err).log())

    def test_masks(self):
        x = torch.randn(5, 21, 8, 8)
        self.assertEqual(mask_features(x, 3)[:, -4:].abs().sum(), 0)
        self.assertEqual(mask_features(x, 4)[:, :-4].abs().sum(), 0)
        self.assertEqual(mask_features(x, 5)[:, -4:-1].abs().sum(), 0)
        torch.testing.assert_close(mask_features(x, 5)[:, -1], x[:, -1])

    def test_rate(self):
        model = ConvNeXtMIMOJSCC()
        for size in (120, 256):
            z = model.packets(torch.rand(2, 3, size, size))
            self.assertEqual(z.shape, (2, 4, size * size // 48))
            torch.testing.assert_close(z.abs().square().mean(-1), torch.ones(2, 4))
            native, r = model.restore(z, torch.ones(2, 4, 1), size)
            self.assertEqual(r.sum().item(), z.numel())
            torch.testing.assert_close(native.abs().square().sum(), torch.tensor(float(z.numel())))

    def test_water(self):
        s = torch.tensor([[1.0, 1.0, 1.0, 1.0], [1.0, 0.01, 0.0, 0.0], [1.0, 0.7, 0.4, 0.02]])[
            :, :, None
        ]
        p = waterfill(s, 0.1)
        torch.testing.assert_close(p.sum(1), torch.full((3, 1), 4.0))
        torch.testing.assert_close(p[1, :, 0], torch.tensor([4.0, 0.0, 0.0, 0.0]))

    def test_orthogonal(self):
        x = torch.randn(9, 4, 32, 32)
        mat, energy = calibrate(x)
        y = project(x, mat)
        self.assertEqual(energy, sorted(energy, reverse=True))
        torch.testing.assert_close(y.square().sum(), x.square().sum())
        torch.testing.assert_close(inverse(y, mat), x)


if __name__ == "__main__":
    unittest.main()
