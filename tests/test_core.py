import unittest

import torch

from l1l2_core.channels import block_rayleigh, cn, mimo, pilot_csi, svd_link
from l1l2_core.metrics import basic, paired_bootstrap_ci
from l1l2_core.models import ConvNeXtJSCC, normalize


class Core(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(42)
        cls.device = "cuda" if torch.cuda.is_available() else "cpu"

    def test_csi(self):
        for rho in [0, 0.5, 1.0]:
            a, e = pilot_csi((60000, 4, 1), 0.3, rho, self.device)
            self.assertLess(abs((a * e.conj()).mean().item()), 0.01)
            self.assertAlmostEqual(e.abs().square().mean().item(), 0.3, delta=0.006)
            self.assertAlmostEqual(
                (e[:, 0] * e[:, 1].conj()).real.mean().item(), rho * 0.3, delta=0.008
            )
            g = (a + e).abs().square()
            self.assertAlmostEqual(g.mean().item(), 1, delta=0.015)
            self.assertAlmostEqual((g > 1).float().mean().item(), 0.36788, delta=0.01)

    def test_energy(self):
        z = cn((4096, 128), self.device)
        for length in [8, 16, 32, 64, None]:
            w = normalize(z, length, 2).view(len(z), -1, length or 128)
            torch.testing.assert_close(w.abs().square().mean(-1), w.real.new_full(w.shape[:-1], 2))
        y, a, e = block_rayleigh(w, 0.4, 0.1)
        self.assertAlmostEqual((y - (a + e) * w).abs().square().mean().item(), 0.4, delta=0.006)

    def test_svd(self):
        h = mimo(12, tx=0.6, k=2.0, device=self.device)
        x = cn((12, 4, 10), self.device)
        y, s, _ = svd_link(h, x, 0.0)
        torch.testing.assert_close(y, s[..., None] * x, atol=1e-5, rtol=1e-5)

    def test_metrics(self):
        x = torch.rand(2, 3, 192, 192, device=self.device)
        metrics = basic(x, x)
        for v in metrics.values():
            self.assertEqual(v.shape, (2,))
        torch.testing.assert_close(
            metrics["ms_ssim"], torch.ones_like(metrics["ssim"]), atol=2e-5, rtol=0
        )
        self.assertEqual(paired_bootstrap_ci([1, 1, 1]).tolist(), [1, 1])

    def test_codec(self):
        model = ConvNeXtJSCC(shell=32)
        x = torch.rand(2, 3, 128, 128)
        z = model.transmit(x)
        self.assertEqual(model.decode(z, torch.ones_like(z.real), 128).shape, x.shape)


if __name__ == "__main__":
    unittest.main()
