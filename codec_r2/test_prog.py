"""Check relaxed-training forward paths against the actual codec on a fit example."""
import unittest
import numpy as np
import torch
from scipy.special import ndtr

from frozen import DATA, names, rgb2ycbcr
from prog_weights import DEFAULT
from s2_plh_codec_r2 import S2PLHCodec, resize, same
from train_dcvc_prog import bits, image, video, quant


class Progressive(unittest.TestCase):

    def test_calibration(self):
        from fbl_r2 import R2Controller
        policy = R2Controller(prog=True)
        policy.observe(8., 1.)
        self.assertFalse(policy.use_lca)
        for idx in range(4):
            for kind in ('I1', 'I2', 'I3', 'P'):
                qs, values = policy.table(idx, kind)
                self.assertEqual(qs, [0, 12, 24, 36, 48, 63])
                self.assertEqual(values.shape, (6, 9))
        self.assertIsNotNone(policy.select(1000, 6))

    def test_gaussian_and_ste(self):
        u = torch.tensor([-3., -1., 0., 1., 3.], requires_grad=True)
        s = torch.tensor([2., .7, .11, .7, 2.], requires_grad=True)
        expected = -np.log2(
            ndtr((u.detach().numpy() + .5) / s.detach().numpy()) -
            ndtr((u.detach().numpy() - .5) / s.detach().numpy()))
        cost = bits(quant(u), s)
        np.testing.assert_allclose(cost.detach().numpy(), expected, atol=1e-6)
        cost.sum().backward()
        for v in (u, s):
            self.assertTrue(torch.isfinite(v.grad).all())
            self.assertGreater(float(v.grad.abs().sum()), 0)

    @torch.inference_mode()
    def test_train_wire(self):
        with np.load(DATA / 'davis' / f'{names("fit")[0]}.npz') as data:
            rgb = torch.from_numpy(data['frames'][:2]).permute(0, 3, 1, 2).float() / 255
        x = resize(rgb2ycbcr(rgb), (128, 128)).contiguous(memory_format=torch.channels_last)
        c = S2PLHCodec(size=(128, 128),
                       device='cpu',
                       fixed=False,
                       canonical_prior=False,
                       prog_weights=DEFAULT)
        self.assertFalse(c.use_lca)
        self.assertIsNone(c.adapter)
        self.assertEqual(c.calibration.name, 'source_cal_prog_r2.json')
        q = torch.tensor([32])
        for k in range(1, 4):
            (full, base), _, _, _ = image(c.i, x[:1], q, torch.tensor([k])[:, None, None, None])
            (b, d), tx = c.encode(x[:1], None, 32, split=k)
            self.assertTrue(same(tx, c.decode(b, d, None)))
            ref = c.decode(b, None, None)
            torch.testing.assert_close(tx.frame, full, atol=2e-5, rtol=1e-5)
            torch.testing.assert_close(ref.frame, base, atol=2e-5, rtol=1e-5)
        pics, features, _, _ = video(c.p, x[1:], q, ref.frame, None)
        (b, d), tx = c.encode(x[1:], ref, 32, split=1)
        self.assertTrue(same(tx, c.decode(b, d, ref)))
        for r, pic, f in zip((tx, c.decode(b, None, ref)), pics, features):
            torch.testing.assert_close(r.frame, pic, atol=2e-5, rtol=1e-5)
            torch.testing.assert_close(r.feature, f, atol=2e-5, rtol=1e-5)


if __name__ == '__main__':
    unittest.main(verbosity=2)
