"""CPU tests. No files from either speech split or model weights are needed."""
import unittest
from pathlib import Path

import numpy as np

import run_exp1 as exp
from exp1_stats import ARMS, aggregate, decision
from verify_exp1 import distance, replay


class ReceiverTests(unittest.TestCase):
    def test_mask_and_context(self):
        q = np.random.default_rng(1).normal(size=(8, 5, 16)).astype(np.float32)
        for j in range(3):
            for length in (1, 2, 4):
                gap = slice(4, 4+length)
                damaged = q.copy()
                damaged[j, :, gap] = np.nan
                obs, parts = exp.receive(damaged, j, 4, length)
                damaged[j, :, gap] = -1e10
                alt, other = exp.receive(damaged, j, 4, length)
                self.assertEqual(obs, alt)
                repairs = exp.repair(parts, [0., 1., obs["alpha_dir"]])
                np.testing.assert_array_equal(repairs, exp.repair(other, [0., 1., alt["alpha_dir"]]))
                self.assertTrue(np.isfinite(repairs).all())
                prefix, fine = q[:j, :, gap].sum(0), q[j+1:, :, gap].sum(0)
                interp = np.linspace(q[j, :, 3], q[j, :, 4+length], length+2)[1:-1].T
                for index, expected in enumerate((prefix+fine, prefix, prefix+interp, prefix+interp+fine)):
                    np.testing.assert_allclose(repairs[index, :, gap], expected, atol=1e-6)
                for rec in repairs:
                    np.testing.assert_array_equal(rec[:, :4], sum(q)[:, :4])
                    np.testing.assert_array_equal(rec[:, 4+length:], sum(q)[:, 4+length:])
                e = q[j, :, gap].astype(float)-parts[3]
                self.assertAlmostEqual(obs["u2"]+2*np.sum(e*fine), np.sum((e+fine)**2)-np.sum(e**2))

    def test_direction_clip(self):
        q = np.zeros((8, 1, 5), dtype=np.float32)
        q[1, 0, 2] = 1.
        for value, expected in ((-1., 0.), (2., 1.), (.25, .25)):
            q[1, 0, [1, 3]] = value
            self.assertAlmostEqual(exp.receive(q, 0, 2, 1)[0]["alpha_dir"], expected)

    def test_active_windows(self):
        audio = np.repeat(np.arange(120), 320)
        events = list(exp.windows(audio, np.random.default_rng(exp.SEED)))
        self.assertEqual(events, list(exp.windows(audio, np.random.default_rng(exp.SEED))))
        self.assertEqual(sorted(r[0] for r in events), [0, 1, 2])
        occupied = set()
        for _, t, length, low, median in events:
            self.assertGreater(low, median)
            self.assertTrue(occupied.isdisjoint(range(t, t+length)))
            occupied.update(range(t-1, t+length+1))

    def test_metrics(self):
        x = np.sin(np.arange(560)/8)
        scores = exp.metrics(np.stack([x, 2*x, np.zeros_like(x)]), x)
        self.assertEqual(scores[0][0], 0)
        self.assertGreater(scores[1][0], 1)
        self.assertGreater(scores[1][1], 100)
        self.assertTrue(np.isfinite(scores).all())

    def test_locked_path_rejected(self):
        with self.assertRaisesRegex(ValueError, "locked"):
            exp.safe(Path("holdout_locked")/"example.json")


class AnalysisTests(unittest.TestCase):
    def test_fit_and_shuffle(self):
        rows = [dict(j=j, u2=i, jump=k, role="dev_cal", alpha_dir=h/4,
                     full={"grid": [[abs(h-m), 0.] for m in range(5)]})
                for j in range(3) for i in range(3) for k in range(3) for h in range(5)]
        cal = exp.fit(rows)
        self.assertEqual(cal["counts"], [5]*27)
        self.assertEqual(cal["table"], [.5]*27)
        self.assertAlmostEqual(cal["c0"], 0.)
        self.assertAlmostEqual(cal["c1"], 1.)
        for row in rows:
            row["role"] = "dev_eval"
        with self.assertRaises(ValueError):
            exp.fit(rows)
        exp.assign(rows, cal)
        for b in range(27):
            group = [r for r in rows if r["bin"] == b]
            self.assertEqual(sorted(r["alpha_shuffle"] for r in group), list(exp.GRID))
        self.assertTrue(any(r["alpha_dir"] != r["alpha_shuffle"] for r in rows))

    def test_cluster_tail_and_thresholds(self):
        rows = []
        for spk, size in enumerate([3, 21, 22]):
            for i in range(size):
                scores = [2., 3., 2., 1., 1., .9, .95, .5, .7]
                arms = {a: [v*(i+1), 10.] for a, v in zip(ARMS, scores)}
                rows.append(dict(speaker_id=str(spk), alpha_dir=.1, full=dict(arms=arms)))
        stats = aggregate(rows, "full", 100)
        self.assertLess(distance(stats, replay(rows, "full", 100)), 1e-12)
        self.assertAlmostEqual(stats[ARMS[4]]["worst5"]["point"], (22+21+21)/3)
        self.assertEqual(decision(stats)["verdict"], "PASS")
        stats["diagnostics"]["shuffle_gain_loss_pct"]["point"] = 25.
        self.assertEqual(decision(stats)["verdict"], "REJECT")
        for r in rows:
            r["full"]["arms"][ARMS[5]][0] *= 2.
        stats = aggregate(rows, "full", 50)
        self.assertIsNone(stats["diagnostics"]["shuffle_gain_loss_pct"]["point"])
        self.assertEqual(decision(stats)["verdict"], "REJECT")

    def test_replay_rejects_drift(self):
        with self.assertRaises(ValueError):
            distance({"point": 0.}, {"point": 1e-12})


if __name__ == "__main__":
    unittest.main()
