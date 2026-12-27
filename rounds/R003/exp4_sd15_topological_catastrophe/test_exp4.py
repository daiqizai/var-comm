"""CPU unit tests. Set EXP4_LOG_DIR to include independent replay on real logs."""
import inspect
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import run_exp4 as run
import topology_ops as op
import verify_exp4 as stats


class Geometry(unittest.TestCase):
    def test_disk_bottleneck_and_strict_threshold(self):
        r = np.zeros((32, 32))
        r[12, 5:25] = .8   # endpoint centers are absent, but both disks touch
        r[12, 13] = .4
        r[13, 13] = .6     # diagonal detour raises the max-min value
        pair = [[10, 5], [10, 24]]
        self.assertEqual(op.bottleneck(r, np.unique(r), pair), .6)
        self.assertFalse(op.shared_component(op.labels(r, .6), pair))
        self.assertTrue(op.shared_component(op.labels(r, .599), pair))
        r[12:14, 13] = 0
        self.assertFalse(op.shared_component(op.labels(r, 0), pair))

    def test_exclusion(self):
        mask = op.background((32, 32), [[[8, 8], [20, 20]]])
        self.assertFalse(mask[4, 4])
        self.assertFalse(mask[2, 8])
        self.assertTrue(mask[1, 8])
        self.assertTrue(mask[3, 3])

    def test_anchors(self):
        img = np.random.default_rng(33).random((256, 256, 3), dtype=np.float32)
        a = op.anchors(img, 42)
        self.assertEqual(a, op.anchors(img, 42))
        k = len(a["pairs"])//2
        self.assertTrue(0 < k <= 6)
        self.assertEqual(a["truth"]["1.0"], [1]*k+[0]*k)
        for f, labels in a["truth"].items():
            self.assertEqual(labels, [int(m > (float(f)-1)*a["tau"]) for m in a["margins"]])
        self.assertTrue(all(0 < abs(m) <= .5*a["tau"] for m in a["margins"]))

    def test_receiver_only(self):
        self.assertEqual(list(inspect.signature(op.safe_step).parameters), ["y", "prior", "eta"])
        y = np.zeros((9, 9, 3), "f")
        old = np.full((9, 9), .5, "f")
        old[3, 3] = .55
        old[6, 6] = .7
        new = old.copy()
        new[3, 3] = .1
        with patch.object(op, "response", side_effect=[old, new]):
            v, steps = op.safe_step(y, y+1, .7)
        np.testing.assert_allclose(v[:, :, 1], steps)
        self.assertEqual(np.count_nonzero(steps < .7), 1)
        self.assertAlmostEqual(steps[3, 3], .8*.05/(.45+1e-6), places=6)

    def test_noise_keyed_by_id(self):
        x = np.full((2, 4, 4, 3), .5, "f")
        a = run.observe(x, ["13", "14"], .2)
        b = run.observe(x, ["14", "13"], .2)
        np.testing.assert_array_equal(a, b[::-1])
        self.assertFalse(np.array_equal(a[0], a[1]))


class Statistics(unittest.TestCase):
    def test_match(self):
        self.assertAlmostEqual(run.matched_alpha(2, 1, .75), .5)
        self.assertIsNone(run.matched_alpha(2, 1, 1.1))

    def test_psnr_match(self):
        rng = np.random.default_rng(41)
        x, y, prior = rng.random((3, 6, 12, 12, 3), dtype=np.float32)
        v = run.blend(y, prior, .31)
        eta = run.psnr_step(x, y, prior, v)
        self.assertAlmostEqual(eta, .31, places=6)

    def test_tfer(self):
        args = ([1, 1, 0, 0], [0, 1, 0, 1], [0, 0, 1, 0])
        self.assertEqual(stats.counts(*args, True), [2, 2, 1, 2, 2, 2])
        self.assertEqual(stats.counts(*args, False), [2, 2, 1, 2, 0, 0])
        self.assertIsNone(stats.estimate(stats.divide(np.zeros(5), np.zeros(5))))

    def test_strict_gates(self):
        q = {stats.SD: dict(delta_PSNR=dict(mean=1), delta_LPIPS=dict(mean=-.1),
                            PSNR=dict(mean=20)), stats.SAFE: dict(PSNR=dict(mean=20))}
        top = {stats.SD: dict(FPR_conn=dict(mean=0)), stats.SAFE: dict(FPR_conn=dict(mean=.005)),
               "D_4": dict(lcb95=.021), "G_safe": dict(lcb95=.011)}
        self.assertTrue(stats.gates(q, top)["mmi_passed"])
        top["D_4"]["lcb95"] = .020
        self.assertFalse(stats.gates(q, top)["mechanism"])
        top["G_safe"]["lcb95"] = .010
        self.assertFalse(stats.gates(q, top)["protection"])
        with self.assertRaises(ValueError):
            stats.compare({"x": [1.]}, {"x": [1.00000000001]})

    @unittest.skipUnless(os.getenv("EXP4_LOG_DIR"), "real image log absent")
    def test_real_paired_draws(self):
        rows = stats.read(Path(os.environ["EXP4_LOG_DIR"])/"dev_per_image.jsonl")
        summary = stats.summarize(rows)
        idx = np.random.default_rng(stats.SEED).integers(100, size=(10000, 100))
        def check(v, draws):
            got = np.percentile(draws, [2.5, 5, 97.5])
            np.testing.assert_allclose(got, [v["ci95"][0], v["lcb95"], v["ci95"][1]],
                                       atol=1e-12, rtol=0)

        for s, result in summary["results"].items():
            improved = {}
            for arm in stats.ARMS:
                vals = [r["conditions"][s][arm] for r in rows]
                psnr = 10*np.log10([1/v["mse"] for v in vals])
                lp = np.array([v["lpips"] for v in vals])
                if arm == stats.Y:
                    p0, lp0 = psnr, lp
                improved[arm] = (psnr > p0) & (lp < lp0)
                metrics = dict(PSNR=psnr, delta_PSNR=psnr-p0, LPIPS=lp,
                               delta_LPIPS=lp-lp0, joint_improvement=improved[arm],
                               bg_gain=np.array([r["conditions"][s][stats.Y]["bg_mse"]-v["bg_mse"]
                                                 for v, r in zip(vals, rows)]))
                if "eta" in vals[0]:
                    metrics["eta"] = np.array([v["eta"] for v in vals])
                for key, values in metrics.items():
                    v = result["quality"][arm][key]
                    self.assertLess(abs(v["mean"]-values.mean()), 1e-12)
                    check(v, values[idx].mean(1))

            for f, metrics in result["topology"].items():
                truth = [np.array(r["anchors"]["truth"][f], bool) for r in rows]
                noisy = [r["conditions"][s][stats.Y]["conn"][f] for r in rows]
                rates = {}
                for name in stats.ARMS:
                    pred = [r["conditions"][s][name]["conn"][f] for r in rows]
                    errors = [t != p for t, p in zip(truth, pred)]
                    eligible = [(t == y) & good for t, y, good in zip(truth, noisy, improved[name])]
                    rates[name] = []
                    for key, mask in [("FNR_conn", truth), ("FPR_conn", [~t for t in truth]),
                                      ("TFER", eligible)]:
                        num = np.array([(e & m).sum() for e, m in zip(errors, mask)])
                        den = np.array([m.sum() for m in mask])
                        estimate = metrics[name][key]
                        if not den.sum():
                            self.assertIsNone(estimate)
                            continue
                        draws = num[idx].sum(1)/den[idx].sum(1)
                        self.assertLess(abs(estimate["mean"]-num.sum()/den.sum()), 1e-12)
                        check(estimate, draws)
                        if key != "TFER":
                            rates[name].append(draws)
                    rates[name] = np.mean(rates[name], axis=0)
                    check(metrics[name]["L_top"], rates[name])
                for key, a, b in [("D_4", stats.SD, result["classical"]),
                                  ("G_safe", stats.SHRINK, stats.SAFE),
                                  ("G_safe_psnr", stats.PSNR_MATCH, stats.SAFE)]:
                    check(metrics[key], rates[a]-rates[b])


if __name__ == "__main__":
    unittest.main()
