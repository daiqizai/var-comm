"""Analytic checks for Track B, including the Wave 2 packet layout."""

import hashlib
import json
import math
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from l1l2_core.channels import cn
from l1l2_core.wave2 import physical
from trackB_matryoshka.channels_ext import (
    aged_channels, matrix_lmmse, observe, pilot_estimate, pilot_observe,
    waterfill_exact, weak_derangement,
)
from trackB_matryoshka.config import DATASETS, METHODS, SNRS, setup_trackB
from trackB_matryoshka.stats import CHANNEL_KEYS, cell_stats, macro_stats
from trackB_matryoshka.entropy import (
    corrupt_quantized_entropy, entropy_prefix_weights, gray_decode, gray_encode,
    prefix_draws, quantize_entropy, random_prefix, spectral_entropy,
)
from l1l2_core.models import ConvNeXtJSCC as _BaseConvNeXtJSCC, normalize as _base_normalize
from trackB_matryoshka.models import ConvNeXtMIMOJSCC, KappaConvNeXtMIMOJSCC

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"
sys.path[:0] = [str(EXPERIMENTS / "trackB")]
import run_b1_kappa_matryoshka as b1
import run_b2_practical_stress as b2


class WaveMIMO(_BaseConvNeXtJSCC):
    """Reference baseline 4-packet ConvNeXt-MIMO-JSCC specification for architectural parity check."""

    def packets(self, x):
        z = self.encode(x).view(len(x), -1, 4, 2).transpose(1, 2).reshape(len(x), 4, -1)
        n = x.size(-1) ** 2 // 48
        idx = torch.arange(n, device=z.device) * z.shape[2] // n
        return _base_normalize(z[:, :, idx], n)

    def restore(self, w, r, size):
        h, q, c = self.grid(size)
        m = h * q * c // 4
        n = w.shape[-1]

        def native(u):
            if n != m:
                idx = torch.arange(n, device=w.device) * m // n
                v = u.new_zeros(len(w), 4, m)
                v[:, :, idx] = u
                u = v
            return u.view(len(w), 4, -1, 2).transpose(1, 2).reshape(len(w), -1)

        return native(w), native(r.expand_as(w))


class TrackB(unittest.TestCase):
    def setUp(self):
        torch.random.default_generator.manual_seed(83)

    def require_gpu3(self):
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "3" or not torch.cuda.is_available():
            self.skipTest("Requires CUDA_VISIBLE_DEVICES=3")
        setup_trackB()
        torch.manual_seed(83)

    def test_lmmse_tracking(self):
        self.require_gpu3()
        z = cn((32, 4, 77), "cuda")
        noise = cn(z.shape, "cuda")
        for kind in ("Rayleigh", "Kron0.7", "Kron0.92", "Keyhole", "Rician"):
            fb, tx = aged_channels(kind, len(z), 245, 1.)
            self.assertTrue(torch.equal(fb, tx))
            torch.testing.assert_close(torch.linalg.svdvals(fb), physical(kind, len(z), 245))
            u, s, vh = torch.linalg.svd(fb.cdouble())
            for db in SNRS:
                n0 = 10**(-db / 10)
                actual = matrix_lmmse(z, tx.cdouble() @ vh.mH, n0, u @ noise.cdouble())
                expected = observe(z, s.float()[..., None], n0, noise)
                for a, b in zip(actual, expected):
                    self.assertLess((a - b).abs().max().item(), 1e-5)
            _, aged = aged_channels(kind, len(z), 245, 0.7)
            self.assertFalse(torch.equal(fb, aged))
            if kind == "Keyhole":
                self.assertLess(torch.linalg.svdvals(aged)[:, 1].max().item(), 1e-5)

    def test_stationary_aging(self):
        self.require_gpu3()
        # Correlation is rho^2 for the product of two evolving keyhole factors.
        for kind in ("Rayleigh", "Kron0.7", "Kron0.92", "Rician", "Keyhole"):
            fb, tx = aged_channels(kind, 16384, 247, 0.7)
            for h in (fb, tx):
                self.assertAlmostEqual(h.abs().square().sum((1, 2)).mean().item(), 4., delta=.12)
            if kind == "Rician":
                los = (10/11)**.5 / 2
                self.assertLess(abs(tx.mean().item()-los), .005)
                fb, tx = fb-los, tx-los
            corr = (fb.conj()*tx).real.mean() / fb.abs().square().mean()
            self.assertAlmostEqual(corr.item(), 0.49 if kind == "Keyhole" else 0.7, delta=.025)

    def test_pilot_calibration(self):
        self.require_gpu3()
        gen = torch.Generator(device="cuda").manual_seed(213)
        h = cn((65536, 4, 4), "cuda", gen) / 2
        self.assertAlmostEqual(4*h.abs().square().mean().item(), 1., delta=0.004)
        for nmse in (0.01, 0.10):
            est = pilot_estimate(h, nmse, gen)
            mse = (est-h).abs().square().mean()
            self.assertAlmostEqual((4*mse/nmse).item(), 1., delta=0.004)
            self.assertAlmostEqual((mse/h.abs().square().mean()/nmse).item(), 1., delta=0.005)
            u, s, vh = torch.linalg.svd(est[:16].cdouble())
            s = s[..., None]
            z = cn((16, 4, 100), "cuda", gen)
            noise = cn(z.shape, "cuda", gen)
            w, r = pilot_observe(z, u.mH @ h[:16].cdouble() @ vh.mH, s, 0.04, nmse, u.mH @ noise.cdouble())
            y = u.mH @ (h[:16].cdouble() @ (vh.mH @ z.cdouble()) + 0.2 * noise)
            torch.testing.assert_close(w, (y*s/(s.square()+0.04+nmse)).cfloat(), atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(r, (s.square()/(s.square()+0.04+nmse)).float())

    @torch.no_grad()
    def test_cbr_rng(self):
        self.require_gpu3()
        streams = [torch.Generator(device="cuda").manual_seed(5513) for _ in range(4)]
        extra = torch.Generator(device="cuda").manual_seed(105513)
        for _ in range(4):
            ref = cn((24, 4, 4, 300), "cuda", streams[0])
            for gen, width in zip(streams[1:], (4, 8, 16)):
                noise = b2.training_noise(width, gen, extra)
                self.assertTrue(torch.equal(noise[..., :300], ref[..., :noise.shape[-1]]))
                self.assertTrue(torch.equal(gen.get_state(), streams[0].get_state()))

    @torch.no_grad()
    def test_rates(self):
        self.require_gpu3()
        for width, params, n in [(4, 296728, 682), (8, 304544, 1365), (16, 320176, 2730)]:
            base = ConvNeXtMIMOJSCC(width).cuda()
            kappa = KappaConvNeXtMIMOJSCC(width).cuda()
            self.assertEqual(sum(p.numel() for p in base.parameters()), params)
            self.assertEqual(sum(p.numel() for p in kappa.parameters()), params+2974)
            self.assertLess(2974/params, 0.015)
            for size, symbols in ((120, 150*width//4), (256, n)):
                x = torch.rand(2, 3, size, size, device="cuda")
                self.assertEqual(base.packets(x).shape, (2,4,symbols))
                self.assertEqual(kappa.packets(x, x.new_ones(2)).shape, (2,4,symbols))

    def test_entropy(self):
        s = torch.tensor([[1]*4, [1, 0, 0, 0], [0]*4], dtype=torch.float64)
        for scale in (1e-22, 1, 1e22):
            self.assertEqual(spectral_entropy(s * scale).tolist(), [1, 0, 1])
        s = torch.rand(32, 10, 4, dtype=torch.float64)
        h = spectral_entropy(s)
        self.assertTrue(((0 <= h) & (h <= 1)).all())
        torch.testing.assert_close(h, spectral_entropy(s * 1e-9), atol=1e-14, rtol=0)
        self.assertIsNone(quantize_entropy(h, 0))
        self.assertIsNone(quantize_entropy(h, None))
        torch.testing.assert_close(quantize_entropy(h, "inf"), h)

    def test_entropy_rank_boundaries(self):
        for dtype in (torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                h = spectral_entropy(torch.tensor([1, 1, 0, 0], dtype=dtype))
                self.assertEqual(h.item(), 0.5)
                self.assertEqual(quantize_entropy(h, 2).item(), 0.625)
        h = spectral_entropy(torch.tensor([1, 1, 1, 0], dtype=torch.float64))
        self.assertLess(abs(h.item() - math.log(3) / math.log(4)), 1e-15)

    def test_checkpoint_resume(self):
        full_trace = [[step, 0.1] for step in [1] + list(range(250, b1.STEPS + 1, 250))]
        with TemporaryDirectory() as tmp, patch.multiple(b1, CACHE=Path(tmp), CKPT=Path(tmp)):
            checkpoint, record = b1.paths(4412, 0)
            state = ConvNeXtMIMOJSCC().state_dict()
            digest = b1.save_checkpoint(checkpoint, state)
            self.assertEqual(digest, hashlib.sha256(checkpoint.read_bytes()).hexdigest())
            info = dict(seed=4412, name=METHODS[0], parameters=304544, trace=full_trace,
                        training_hspec_bin_fractions=[0.25]*4, peak_reserved_bytes=1024)
            record.write_text(json.dumps(info))
            self.assertTrue(b1.valid_checkpoint(4412, 0))  # Legacy trace.
            record.write_text(json.dumps(dict(info, trace=[[b1.STEPS, 0.1]])))
            self.assertFalse(b1.valid_checkpoint(4412, 0))
            for missing in ("training_hspec_bin_fractions", "peak_reserved_bytes"):
                incomplete = {k: v for k, v in info.items() if k != missing}
                record.write_text(json.dumps(incomplete))
                self.assertFalse(b1.valid_checkpoint(4412, 0))
            with patch.object(torch, "save", side_effect=OSError("interrupted")):
                with self.assertRaises(OSError):
                    b1.save_checkpoint(checkpoint, state)
            record.write_text(json.dumps(dict(info, checkpoint_sha256=digest)))
            self.assertEqual(set(Path(tmp).iterdir()), {checkpoint, record})
            self.assertTrue(b1.valid_checkpoint(4412, 0))
            record.write_text(json.dumps(dict(info, checkpoint_sha256="0" * 64)))
            self.assertFalse(b1.valid_checkpoint(4412, 0))
            with self.assertRaisesRegex(RuntimeError, "Invalid or incomplete B1"):
                b1.load_models([4412])
            torch.save({"incorrect": torch.zeros(1)}, checkpoint)
            record.write_text(json.dumps(info))
            self.assertFalse(b1.valid_checkpoint(4412, 0))
            checkpoint.write_bytes(checkpoint.read_bytes()[:40])
            record.write_text(json.dumps(info))
            self.assertFalse(b1.valid_checkpoint(4412, 0))

        with TemporaryDirectory() as tmp, patch.multiple(b2, CACHE=Path(tmp), CKPT=Path(tmp)):
            pt, record = b2.paths(4, 4412, b2.TWO)
            state = KappaConvNeXtMIMOJSCC(4).state_dict()
            digest = b1.save_checkpoint(pt, state)
            bins = [0.2, 0.25, 0.2, 0.35]
            info = dict(seed=4412, name=b2.TWO, width=4, parameters=299702,
                        trace=full_trace, checkpoint_sha256=digest,
                        training_hspec_bin_fractions=bins, peak_reserved_bytes=1024)
            record.write_text(json.dumps(info))
            self.assertTrue(b2.valid_b2_checkpoint(4, 4412, b2.TWO, bins))
            record.write_text(json.dumps(dict(info, trace=[[b2.STEPS, 0.1]])))
            self.assertFalse(b2.valid_b2_checkpoint(4, 4412, b2.TWO, bins))
            record.write_text(json.dumps(info))
            self.assertFalse(b2.valid_b2_checkpoint(4, 4412, b2.TWO, [0.25]*4))
            record.write_text(json.dumps(dict(info, checkpoint_sha256="0" * 64)))
            self.assertFalse(b2.valid_b2_checkpoint(4, 4412, b2.TWO, bins))
            with self.assertRaisesRegex(RuntimeError, "Invalid or incomplete B2"):
                b2.load_model(4, 4412, b2.TWO, bins)
            spec = b2.design()[b2.SEMANTIC]
            tag = "b2_semantic_only_aging_kodak256_physical_Rayleigh_12"
            good = np.zeros((24, 3, len(spec["labels"]), len(spec["metrics"])), dtype=np.float64)
            b2.write_cache(tag, values=good, seeds=b2.SEEDS, labels=spec["labels"],
                           metrics=spec["metrics"], signature="sig1", peak_reserved_bytes=100)
            cache_file = Path(tmp) / (tag + ".npz")
            self.assertIsNotNone(b2.read_b2_cache(cache_file, tag, "sig1", "kodak256", spec))
            self.assertIsNone(b2.read_b2_cache(cache_file, tag, "sig1", "coco120", spec))
            self.assertIsNone(b2.read_b2_cache(cache_file, "b2_joint_other", "sig1", "kodak256", spec))
            cache_file.write_bytes(b"corrupt")
            self.assertIsNone(b2.read_b2_cache(cache_file, tag, "sig1", "kodak256", spec))

    def test_b2_refuses_stale_anchors(self):
        with patch.object(b2, "complete_evaluation", return_value=False):
            for stage in (b2.train, b2.evaluate):
                with self.assertRaisesRegex(RuntimeError, "B1 checkpoints"):
                    stage(resume=True)

    def test_manifest_recovery(self):
        import trackB_matryoshka.datasets_ext as ds
        from PIL import Image
        with TemporaryDirectory() as tmp:
            pos = Path(tmp) / "pos"
            pos.mkdir()
            for i in range(105):
                Image.new("RGB", (260, 260), color=(i, 0, 0)).save(pos / f"{i:04d}.jpg")
            manifest = Path(tmp) / "openimages100_manifest.json"
            manifest.write_text("{corrupted")
            with patch.multiple(ds, OPENIMAGES_POS=pos, MANIFEST=manifest, CACHE=Path(tmp)):
                recovered = ds.ensure_manifest()
                self.assertEqual(len(recovered), 100)
                self.assertEqual(json.loads(manifest.read_text()), recovered)

    def test_dataset_fingerprints_when_mounted(self):
        import trackB_matryoshka.datasets_ext as ds
        if not (ds.COCO.is_dir() and ds.ASSETS.is_dir() and ds.OPENIMAGES_POS.is_dir()):
            self.skipTest("Private PFS vision datasets are not mounted")
        self.assertTrue(ds.verify_train_fingerprint())
        self.assertTrue(ds.verify_dataset_fingerprints())

    def test_quantization_and_gray(self):
        for b in (1, 2, 3):
            n = 2**b
            q = torch.arange(n)
            edges = q.double() / n
            centers = (q.double() + 0.5) / n
            torch.testing.assert_close(quantize_entropy(edges, b), centers)
            torch.testing.assert_close(quantize_entropy(edges + 1/n - 1e-10, b), centers)
            self.assertEqual(quantize_entropy(torch.tensor(1.), b), centers[-1])
            g = gray_encode(q)
            torch.testing.assert_close(gray_decode(g), q)
            self.assertTrue(all(int(i).bit_count() == 1 for i in g[1:] ^ g[:-1]))
            for ber in (0., 0.3, 1.):
                gen = torch.Generator().manual_seed(7)
                out, h = corrupt_quantized_entropy(q, b, ber, gen)
                gen.manual_seed(7)
                flipped = torch.rand(n, b, generator=gen) < ber
                expected = (flipped.long() * (2 ** torch.arange(b))).sum(-1)
                torch.testing.assert_close(gray_encode(out) ^ g, expected)
                torch.testing.assert_close(h, (out.float() + 0.5) / n)

    def test_draws(self):
        h = torch.tensor([0., 0.125, 0.2, 0.375, 0.6, 0.625, 0.875, 1.])
        w = entropy_prefix_weights(h)
        self.assertTrue((w >= 0).all())
        torch.testing.assert_close(w.sum(1), torch.ones(len(h)))
        self.assertTrue((w[:3] == 0.25).all())
        self.assertAlmostEqual(w[3, 0].item(), 0.149386, places=5)
        self.assertTrue((w[4:, 3] == 1).all())
        prefix = torch.ones(4, 4).tril()[None, :, :, None]
        mask, weights = prefix_draws(prefix, h)
        self.assertTrue((mask[:4] == prefix).all() and (mask[4:] == 1).all())
        self.assertTrue((weights[:4] == w[:4]).all() and (weights[4:] == 0.25).all())

    def test_weak_hierarchy(self):
        prefix = torch.ones(4, 4).tril()[None, :, :, None]
        mask = random_prefix(prefix, torch.rand(12000, 1, 3, 1), True).squeeze(-1)
        self.assertTrue((mask[:, :, 0] == 1).all())
        self.assertTrue((mask.sum(2) == torch.arange(1, 5)).all())
        self.assertTrue((mask.diff(dim=1) >= 0).all())
        freq = mask[:, :, 1:].mean(0)
        torch.testing.assert_close(freq, (torch.arange(4)[:, None]/3).expand_as(freq),
                                   atol=0.015, rtol=0)
        shifts = weak_derangement(12000, "cpu", torch.Generator().manual_seed(8))
        orders, counts = shifts.squeeze(-1).unique(dim=0, return_counts=True)
        self.assertEqual(orders.tolist(), [[0, 2, 3, 1], [0, 3, 1, 2]])
        self.assertTrue(((counts - 6000).abs() < 200).all())

    def test_paired_bootstrap(self):
        rng = np.random.default_rng(833)
        cells, strata, draws = {}, [], []
        for i, dataset in enumerate(DATASETS):
            n = 7 + 3*i
            for channel in CHANNEL_KEYS:
                for snr in SNRS:
                    x = rng.normal(size=(n, 3, 6, 8))
                    cells[dataset, channel, snr] = x
            diffs = [v[:, :, 4, 0] - v[:, :, 1, 0] for k, v in cells.items() if k[0] == dataset]
            d = np.mean(diffs, axis=0)
            strata.append(d.mean(0))
            ix = np.random.default_rng(180 + i).integers(n, size=(2000, n))
            draws.append(d[ix].mean((1, 2)))
        key = METHODS[4] + " minus " + METHODS[1]
        summary = macro_stats(cells)["regime/All11Channels"]["contrasts"][key]["psnr"]
        ci = np.percentile(np.mean(draws, axis=0), [2.5, 97.5])
        np.testing.assert_allclose(summary["mean_95"], [np.mean(strata), *ci])
        self.assertAlmostEqual(summary["seed_std"], np.mean(strata, axis=0).std(ddof=1))
        row = cell_stats(x)
        ix = np.random.default_rng(42).integers(n, size=(2000, n))
        direct = (x[:, :, 4, 0] - x[:, :, 1, 0])[ix].mean((1, 2))
        np.testing.assert_allclose(row["paired_95_vs_target"][METHODS[1]]["psnr"],
                                   np.percentile(direct, [2.5, 97.5]))

    def test_waterfill(self):
        s = torch.rand(512, 4, dtype=torch.float64)
        s[::3, 1:3] = 0
        s[:3] = torch.tensor([[1.]*4, [0., 0., 0., 1.], [1e-9]*4])
        n0 = torch.rand(len(s), 1, dtype=s.dtype) + 0.001
        for total in (1.3, 4.):
            p = waterfill_exact(s, n0, total)
            self.assertTrue((p >= 0).all())
            torch.testing.assert_close(p.sum(1), torch.full_like(p[:, 0], total))
            marginal = s.square() / (n0 + s.square() * p)
            optimum = marginal.amax(1, keepdim=True).expand_as(p)
            torch.testing.assert_close(marginal[p > 0], optimum[p > 0], rtol=1e-10, atol=1e-12)
            torch.testing.assert_close(waterfill_exact(s[..., None], n0, total)[..., 0], p)
        self.assertEqual(waterfill_exact(torch.zeros(4), 1.).tolist(), [1.]*4)

    @torch.no_grad()
    def test_wave_compatibility(self):
        self.require_gpu3()
        base = ConvNeXtMIMOJSCC().cuda()
        original = WaveMIMO().cuda()
        original.load_state_dict(base.state_dict())
        self.assertEqual(sum(p.numel() for p in base.parameters()), 304544)
        for size, n in ((120, 300), (256, 1365)):
            x = torch.rand(3, 3, size, size, device="cuda")
            z = base.packets(x)
            self.assertEqual(z.shape, (3, 4, n))
            self.assertTrue(torch.equal(z, original.packets(x)))
            r = torch.rand(3, 4, 1, device="cuda")
            for a, b in zip(base.restore(z, r, size), original.restore(z, r, size)):
                self.assertTrue(torch.equal(a, b))

    @torch.no_grad()
    def test_cayley_and_power(self):
        self.require_gpu3()
        for width in (4, 8, 16):
            model = KappaConvNeXtMIMOJSCC(width).cuda()
            if width == 8:
                self.assertEqual(sum(p.numel() for p in model.parameters()), 307518)
            h = torch.linspace(0., 1., 32, device="cuda")
            eye = torch.eye(4, device="cuda")
            self.assertTrue((model.cayley(h) == eye).all())
            model.cayley_proj.weight.normal_()
            model.cayley_proj.bias.normal_()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                q = model.cayley(h)
            self.assertEqual(q.dtype, torch.float32)
            self.assertTrue(torch.equal(q[0], eye))
            self.assertLess((q.double().mT @ q.double() - eye).abs().max().item(), 1e-6)
            torch.testing.assert_close(torch.linalg.det(q), torch.ones_like(h), atol=1e-6, rtol=0)
            x = torch.rand(3, 3, 256, 256, device="cuda")
            z = model.packets(x, h[::12])
            self.assertEqual(z.size(-1), 256**2 * width // 384)
            power = z.abs().square().mean(-1)
            torch.testing.assert_close(power, torch.ones_like(power), atol=1e-6, rtol=0)
            y = model.decode(*model.restore(z, power[..., None], 256), 256)
            self.assertEqual(y.shape, x.shape)


if __name__ == "__main__":
    unittest.main()
