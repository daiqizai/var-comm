"""Track A mathematical and data contracts."""

import os
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from l1l2_core import datasets
from l1l2_core.ddim import Restore
from trackA_orthoroute.common import (
    RestoreSteps, checkpoint, load_images, setup_gpu1, summarize_macro,
)
from trackA_orthoroute.link import (
    mimo_channel_matrices, mmse_waterfill, packet_noise, transmit_and_receive,
)
from trackA_orthoroute.transforms import fit_sd, fit_vq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "trackA"))
import paired_contrasts

_GPU1_INITIALIZED = False


def _require_gpu1(case: unittest.TestCase):
    global _GPU1_INITIALIZED
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1" or not torch.cuda.is_available():
        case.skipTest("Requires CUDA_VISIBLE_DEVICES=1 and an available CUDA device")
    if not _GPU1_INITIALIZED:
        setup_gpu1()
        _GPU1_INITIALIZED = True


class TestTransforms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sd = torch.randn(32, 4, 32, 32, dtype=torch.double)
        cls.sd *= torch.tensor([1., 0.5, 2., 3.])[None, :, None, None]
        cls.vq = torch.randn(32, 32, 16, 16, dtype=torch.double)
        cls.routes = {**fit_sd(cls.sd), **fit_vq(cls.vq)}

    def test_orthogonal_and_inverse(self):
        self.assertEqual(len(self.routes), 13)  # Includes the centered diagnostic.
        for name, route in self.routes.items():
            z = self.vq if route.dim >= 128 else self.sd
            if route.dim == 8192:
                factors = (route.dct, route.channel)
                self.assertTrue(torch.equal(route.order.sort().values, torch.arange(8192)))
            else:
                factors = (route.matrix,)
            for q in factors:
                self.assertLess((q @ q.T - torch.eye(len(q))).abs().max(), 1e-6)
            for m in ((2, 4, 8) if route.dim == 16 else (4,)):
                with self.subTest(name=name, m=m):
                    u = route.forward_streams(z, m)
                    self.assertEqual(u.shape, (len(z), m, z[0].numel() // m))
                    self.assertEqual(u.size(2) % 2, 0)
                    y = route.inverse_streams(u, *z.shape[-2:], m)
                    torch.testing.assert_close(y, z, rtol=0, atol=1e-12)
                    torch.testing.assert_close(u.norm(), z.norm())

    def test_stream_order(self):
        for name, z in [("RawIdentity16", self.sd), ("RawIdentity32", self.vq)]:
            u = self.routes[name].forward_streams(z)
            self.assertTrue(torch.equal(u, F.pixel_unshuffle(z, 2).reshape(len(z), 4, -1)))
        a = self.routes["JointKLT128"].forward_streams(self.vq)
        b = self.routes["JointKLT128_AntiSorted"].forward_streams(self.vq)
        torch.testing.assert_close(a.flip(1), b)

    def test_ky_fan(self):
        def share(name):
            u = self.routes[name].forward_streams(self.sd)
            return u[:, 0].square().sum() / u.square().sum()

        self.assertGreaterEqual(share("FullKLT16"), share("SepHaarPCA16") - 1e-13)
        self.assertGreaterEqual(share("FullKLT64"), share("SepDCT4x4PCA64") - 1e-13)


class TestLink(unittest.TestCase):
    def test_kkt(self):
        for seed in (2107, 1135):
            torch.manual_seed(seed)
            for m in (2, 4, 8):
                s = torch.rand(128, m, dtype=torch.double) * 3
                s[0, 0] = 0
                lam = torch.rand(1, m, dtype=torch.double)
                lam /= lam.mean()
                for noise in (0.001, 0.1, 1., 10.):
                    for budget in (m, 1.5):
                        p = mmse_waterfill(s, lam, noise, budget)
                        self.assertGreaterEqual(p.min(), 0)
                        self.assertLess((p.sum(1) - budget).abs().max(), 1e-10)
                        marginal = noise * lam * s.square() / (noise + s.square() * p).square()
                        price = marginal.gather(1, p.argmax(1, keepdim=True))
                        self.assertLess((marginal - price)[p > 0].abs().max(), 1e-10)
                        self.assertTrue((marginal <= price + 1e-10).all())
        # Near-zero singular values must preserve exact budget without cancellation.
        tiny_s = torch.tensor([[1e-9, 0.0], [1e-12, 1e-15]], dtype=torch.double)
        p_tiny = mmse_waterfill(tiny_s, torch.ones(1, 2, dtype=torch.double), 1.0, 2.0)
        torch.testing.assert_close(p_tiny.sum(1), torch.tensor([2.0, 2.0], dtype=torch.double),
                                   rtol=0, atol=1e-14)
        self.assertAlmostEqual(p_tiny[0, 0].item(), 2.0, places=14)

    def test_physical_link(self):
        _require_gpu1(self)
        for m in (2, 4, 8):
            e = torch.rand(240, m, device="cuda", dtype=torch.double) + .05
            lam = (e / e.mean(1, keepdim=True)).mean(0, keepdim=True)
            u = torch.randn(21, m, 64, device="cuda", dtype=torch.double)
            h, _, _ = mimo_channel_matrices("Rayleigh", len(u), m, None, 600)
            h = h.cdouble()
            w = packet_noise(u, m, 321).cdouble()
            ratios = {}
            policies = [("beta", b) for b in (0., .25, .5, .75, 1.)]
            for policy, beta in policies + [("mmse_cal", 1.), ("per_img_eq_blind_cal", 1.)]:
                def run(noise, source):
                    return transmit_and_receive(source, lam, e, h, h, noise, 0., w, policy, beta)

                r = run(.5, u)
                self.assertLess((r.p_tx.sum(1) - m).abs().max(), 1e-10)
                self.assertTrue(torch.equal(r.scale_rx, run(.5, 3 * u).scale_rx))
                clean = run(0., u)
                expected = u
                if policy == "per_img_eq_blind_cal":
                    torch.testing.assert_close(r.p_tx, torch.ones_like(r.p_tx))
                    # Blind inversion leaves the specified relative-band mismatch.
                    actual = u.square().mean(2) / u.square().mean((1, 2))[:, None]
                    expected = u * (lam / actual).sqrt()[:, :, None]
                elif policy == "beta":
                    ratios[beta] = r.v_mode[:, -1] / r.v_mode[:, 0]
                else:
                    p = mmse_waterfill(torch.linalg.svdvals(h), lam, .5)
                    scales = (2 * (e @ (p / lam).T) / m).sqrt().mean(0)
                    torch.testing.assert_close(r.scale_rx.flatten(), scales)
                torch.testing.assert_close(clean.obs * clean.rms_img / clean.scale_rx, expected,
                                           atol=1e-10, rtol=1e-10)
            torch.testing.assert_close(ratios[0.], ratios[1.] * lam[0, -1] / lam[0, 0])

    def test_physical_mixing_and_antenna_noise(self):
        # A diagonal estimate fixes the SVD coordinates. Off-diagonal true gain must
        # reach the receiver, and antenna noise must pass through the estimated U.
        h = torch.tensor([[[2., .4j], [.3, 1.]]], dtype=torch.cdouble)
        estimate = torch.diag(torch.tensor([2., 1.], dtype=torch.cdouble))[None]
        lam = torch.ones(1, 2, dtype=torch.double)
        cal = torch.full((240, 2), .5, dtype=torch.double)
        noise = torch.tensor([[[1.j, 2.], [-1., 0.]]], dtype=torch.cdouble)
        u = torch.tensor([[[1., 0., 0., 1.], [0., 1., -1., 0.]]], dtype=torch.double)
        r = transmit_and_receive(u, lam, cal, h, estimate, .25, .01, noise)
        syms = torch.view_as_complex(u.reshape(1, 2, 2, 2))
        y = torch.linalg.solve(estimate, h @ syms + .5 * noise)
        torch.testing.assert_close(r.obs, torch.view_as_real(y).flatten(2))
        torch.testing.assert_close(r.v_mode, torch.tensor([[.0325, .13]], dtype=torch.double))
        power = torch.tensor([[4., 1.]], dtype=torch.double)
        torch.testing.assert_close(r.w_matched, r.obs * (power / (power + .26))[:, :, None])

    def test_imperfect_csi(self):
        _require_gpu1(self)
        m = 4
        for kind in ("Rayleigh", "Kron0.85", "Rician"):
            base, _, _ = mimo_channel_matrices(kind, 2000, m, None, 600)
            for db in (None, -20, -15, -10):
                h, estimate, eta = mimo_channel_matrices(kind, 2000, m, db, 600)
                self.assertTrue(torch.equal(h, base))
                left, _, vh = torch.linalg.svd(estimate, full_matrices=False)
                mix = left.mH @ h @ vh.mH
                off = mix[:, ~torch.eye(m, dtype=torch.bool, device=h.device)]
                if db is None:
                    self.assertLess(off.abs().max(), 1e-5)
                    continue
                ratio = (estimate - h).abs().square().sum() / h.abs().square().sum()
                self.assertLess(abs(ratio / 10**(db / 10) - 1), .03)
                self.assertGreater(off.abs().square().mean(), 0)
                if kind == "Rayleigh":
                    # Conditioning H on H+E gives residual variance eta/(M*(1+eta)).
                    var = off.abs().square().mean()
                    self.assertLess(abs(var * m * (1 + eta) / eta - 1), .03)
                    if db == -20:
                        self.assertLess(abs(var * m / eta - 1), .03)


class TestCommon(unittest.TestCase):
    def test_macro_averages_images_before_bootstrap(self):
        # Unequal dataset sizes and repeated conditions make pooling detectable.
        rows, cache = [], {}
        for dataset, base in [("b", np.arange(7.)), ("a", np.arange(2.) + 10)]:
            for seed in range(3):
                for sign in (-1., 1.):
                    tag = str(len(rows))
                    rows.append(dict(tag=tag, dataset=dataset, seed=seed))
                    vals = base + seed + sign * base**2
                    cache[tag] = np.stack([vals, 3 * vals], axis=1)[:, :, None]

        def read(path):
            values = cache[path.stem]
            data = {"values": values, "methods": np.array(["A", "B"]), "metrics": np.array(["p"])}
            return nullcontext(data)

        with patch("trackA_orthoroute.common.np.load", read):
            result = summarize_macro(rows, lambda row: ["all"], ["A"])["all"]
        draws = []
        for j, values in enumerate([np.arange(2.) + 11, np.arange(7.) + 1]):
            ids = np.random.default_rng(180+j).integers(len(values), size=(2000, len(values)))
            draws.append(values[ids].mean(1))
        samples = np.mean(draws, axis=0)
        np.testing.assert_allclose(result["scores"]["A"]["p"],
                                   [7.75, *np.percentile(samples, [2.5, 97.5])], atol=1e-12)
        np.testing.assert_allclose(result["A minus comparator"]["B"]["p"],
                                   [-15.5, *np.percentile(-2 * samples, [2.5, 97.5])], atol=1e-12)
        self.assertAlmostEqual(result["seed_std"]["B"]["p"], 3.)

    def test_blind_eq_rejects_zero_stream(self):
        u = torch.zeros(2, 4, 8, dtype=torch.double)
        u[:, 0] = 1.0
        lam = torch.ones(1, 4, dtype=torch.double)
        cal = torch.ones(16, 4, dtype=torch.double)
        h = torch.eye(4, dtype=torch.cdouble)[None].expand(2, -1, -1)
        w = torch.zeros(2, 4, 4, dtype=torch.cdouble)
        with self.assertRaises(ValueError):
            transmit_and_receive(u, lam, cal, h, h, 0.25, 0.0, w, "per_img_eq_blind_cal")
        # Also reject weighted packets whose active MMSE modes carry zero signal energy.
        u_sparse = torch.zeros(1, 2, 4, dtype=torch.double)
        u_sparse[:, 1] = 1.0
        h_diag = torch.diag(torch.tensor([2.0, 0.1], dtype=torch.cdouble))[None]
        with self.assertRaises(ValueError):
            transmit_and_receive(
                u_sparse,
                torch.ones(1, 2, dtype=torch.double),
                torch.ones(16, 2, dtype=torch.double),
                h_diag,
                h_diag,
                1.0,
                0.0,
                torch.zeros(1, 2, 2, dtype=torch.cdouble),
                "mmse_cal",
            )
        # Small positive inputs and small positive singular modes must preserve unit budget & recovery.
        u_tiny = torch.full((1, 2, 4), 1e-14, dtype=torch.double)
        u_tiny[:, 1, 1::2] = -1e-14
        h_tiny = torch.diag(torch.tensor([1.0, 1e-10], dtype=torch.cdouble))[None]
        lam2 = torch.ones(1, 2, dtype=torch.double)
        cal2 = torch.full((16, 2), 0.5, dtype=torch.double)
        w2 = torch.zeros(1, 2, 2, dtype=torch.cdouble)
        r_blind = transmit_and_receive(u_tiny, lam2, cal2, h_tiny, h_tiny, 0.0, 0.0, w2,
                                       "per_img_eq_blind_cal")
        torch.testing.assert_close(r_blind.p_tx, torch.ones_like(r_blind.p_tx), rtol=0, atol=1e-12)
        r_beta = transmit_and_receive(u_tiny, lam2, cal2, h_tiny, h_tiny, 0.0, 0.0, w2, "beta", 1.0)
        torch.testing.assert_close(r_beta.obs * r_beta.rms_img / r_beta.scale_rx, u_tiny,
                                   rtol=1e-10, atol=1e-24)
        torch.testing.assert_close(r_beta.w_matched * r_beta.rms_img / r_beta.scale_rx, u_tiny,
                                   rtol=1e-10, atol=1e-24)

    def test_openimages(self):
        pos = datasets.BASE / "code/liulu/public_vision_datasets/openimages/pos"
        if not pos.is_dir():
            self.skipTest("Local OpenImages directory is unavailable")
        x = load_images("openimages512")
        self.assertEqual(x.shape, (100, 3, 512, 512))
        self.assertEqual(x.dtype, torch.float32)
        self.assertTrue(0 <= x.min() <= x.max() <= 1)
        self.assertTrue(torch.equal(x, load_images("openimages512")))

    def test_ddim_shared_and_clamped(self):
        model = RestoreSteps.__new__(RestoreSteps)
        model.alphas = torch.linspace(1., .05, 100)
        model.empty = torch.zeros(1, 2, 3)
        calls = []

        def net(x, t, encoder_hidden_states):
            calls.append(t)
            return SimpleNamespace(sample=x * .1 + t[:, None, None, None] * .01)

        model.net = net
        x = torch.randn(3, 4, 4, 4)
        for variance, expected_calls in [(1., 23), (0., 26)]:
            v = torch.ones_like(x) * variance
            calls.clear()
            out = model.run_multi_steps(x, v, lambda a: a, [2, 4, 8, 12])
            self.assertEqual(len(calls), expected_calls)
            self.assertTrue(torch.equal(out[4], Restore.__call__(model, x, v, mode="scalar")))
            for steps, y in out.items():
                self.assertTrue(torch.equal(y, model(x, v, steps=steps)))

    def test_checkpoint_excludes_json_glob_collision(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            out = root / "trackA_a3_cross_backbone_vqvae.json"
            checkpoint(out, {"cells": []})
            self.assertEqual(list(root.glob("trackA_a3_*.json")), [out])

    def test_paired_contrasts_rejects_incomplete_checkpoint(self):
        incomplete = {"cells": [], "macro": {"Continuous_Wiener/all": {}}}
        with self.assertRaises(ValueError):
            paired_contrasts._validate_complete_table(incomplete, "a3", "cells")
        with self.assertRaises(ValueError):
            paired_contrasts._validate_complete_table({"cells": []}, "a3", "cells")

    def test_resume_validates_cached_cell_integrity(self):
        import hashlib
        from trackA_orthoroute.common import _weights
        from trackA_orthoroute.sd_study import Table, _valid_cached_cell

        # Test multi-method table where target is NOT index 0 (matching A1 basis and A2).
        table = Table(
            {"M0": ("RawIdentity16", "beta", 1.0), "M1": ("SepHaarPCA16", "beta", 0.0)},
            ("M1", "M0"),
            ("Wiener",),
        )
        keys = ["psnr", "ms_ssim", "lpips_alex", "dinov2_cos", "p1", "p2", "active_modes"]
        rng = np.random.default_rng(7)
        values = np.ascontiguousarray(rng.lognormal(size=(24, 2, len(keys))), dtype=np.float64)
        draws = (_weights(24, 42) @ values.reshape(24, -1)).reshape(2000, 2, len(keys))
        ci = np.quantile(draws, [0.025, 0.975], axis=0).transpose(1, 2, 0)
        paired = np.quantile(draws[:, 1, None] - draws[:, [0]], [0.025, 0.975], axis=0).transpose(
            1, 2, 0
        )
        expected_rows = {"unit_cell": {"snr": 6, "receiver": "Wiener", "target": "M1"}}
        row = {
            "tag": "unit_cell",
            "n": 24,
            "m_ant": 2,
            "snr": 6,
            "target": "M1",
            "receiver": "Wiener",
            "means": {m: dict(zip(keys, values.mean(0)[j].tolist())) for j, m in enumerate(["M0", "M1"])},
            "mean_95": {m: dict(zip(keys, ci[j].tolist())) for j, m in enumerate(["M0", "M1"])},
            "paired_95": {"M0": dict(zip(keys, paired[0].tolist()))},
            "values_sha256": hashlib.sha256(values.tobytes()).hexdigest(),
        }
        legacy_row = {k: v for k, v in row.items() if k != "values_sha256"}
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = Path(tmpdir)
            npz = cache_dir / "unit_cell.npz"
            with patch("trackA_orthoroute.sd_study.CACHE", cache_dir):
                np.savez(npz, values=values, methods=["M0", "M1"], metrics=keys)
                self.assertTrue(_valid_cached_cell(row, table, expected_rows))
                self.assertTrue(_valid_cached_cell(legacy_row, table, expected_rows))
                # Mismatched condition metadata vs expected plan must be rejected.
                self.assertFalse(_valid_cached_cell({**row, "snr": 0}, table, expected_rows))
                np.savez(npz, values=values[::-1], methods=["M0", "M1"], metrics=keys)
                self.assertFalse(_valid_cached_cell(row, table, expected_rows))
                self.assertFalse(_valid_cached_cell(legacy_row, table, expected_rows))
                np.savez(npz, values=values, methods=["M0", "M1"], metrics=keys)
                stale = dict(legacy_row, means={**row["means"], "M1": {**row["means"]["M1"], "psnr": -9.0}})
                self.assertFalse(_valid_cached_cell(stale, table, expected_rows))
                npz.write_bytes(b"corrupt")
                self.assertFalse(_valid_cached_cell(row, table, expected_rows))


if __name__ == "__main__":
    unittest.main()
