import itertools
import unittest
from unittest.mock import patch

import numpy as np

import run_exp2 as run
from bsds_seg import blocks, boundary_labels, parse_seg
from verify_exp2 import ARMS, N, compare, paired


class ExperimentTests(unittest.TestCase):
    def test_runs_and_rejection(self):
        head = b"format ascii cr\nimage 23\nuser 5\nwidth 3\nheight 2\nsegments 2\ndata\n"
        seg = parse_seg(head+b"1 1 0 2\n0 0 0 1\n1 0 2 2\n", 23, 5)
        np.testing.assert_array_equal(seg, [[0, 0, 1], [1, 1, 1]])
        for body in (b"1 0 0 2\n", b"0 0 0 2\n1 0 1 2\n1 1 0 2\n", b"1 0 0 3\n1 1 0 2\n"):
            with self.assertRaises(ValueError):
                parse_seg(head+body)

    def test_geometry_dilation_and_threshold(self):
        seg = np.zeros((17, 17), int)
        seg[:, 8:] = 1
        np.testing.assert_array_equal(boundary_labels(seg), [True]*4)
        np.testing.assert_array_equal(boundary_labels(seg.T), [True]*4)
        seg.fill(0)
        seg[0, 0] = 1
        self.assertFalse(boundary_labels(seg).any())
        for shape in ((321, 481), (481, 321)):
            self.assertEqual(blocks(np.zeros(shape)).size, 64*N)

    def test_rgb_and_noise(self):
        rgb = np.random.default_rng(1).integers(256, size=(481, 321, 3), dtype=np.uint8)
        f = run.features(rgb)
        x = run.normalize(f, f.mean(0), f.std(0))
        self.assertEqual(x.shape, (N, 8))
        self.assertAlmostEqual(np.mean(x*x), 1, places=14)
        for s in run.GRID:
            y = run.channel(x, run.noise("23"), s)
            np.testing.assert_allclose(y-10**(s/20)*x, run.noise("23"), atol=1e-13)

    def test_packet(self):
        p = np.random.default_rng(2).random(N)
        for shape, s in itertools.product(((40, 60), (60, 40)), run.PAIR):
            packet = run.encode(p, shape, s)
            self.assertLessEqual(len(packet)*8, run.capacity(s))
            recovered = run.decode(packet)
            self.assertEqual(recovered.shape, (N,))
            self.assertTrue(((recovered > 0) & (recovered < 1)).all())
            if s > 0:
                self.assertLess(np.max(np.abs(recovered-p)), .02)

    def test_optimum(self):
        rng = np.random.default_rng(3)
        for _ in range(50):
            v = rng.uniform(-.2, .4, (2, 4))
            for policy in ARMS[:3]:
                il, ih = run.select(v, policy, 4)
                value = v[0, il].sum()+v[1, ih].sum()
                best = 0
                for choices in itertools.product((0, 1), repeat=8):
                    l, h = sum(choices[:4]), sum(choices[4:])
                    if l+h > 4 or (policy == ARMS[1] and h > l):
                        continue
                    if policy == ARMS[2] and max(l, h) > 2:
                        continue
                    best = max(best, v.ravel() @ choices)
                self.assertAlmostEqual(value, best)
        self.assertEqual([len(a) for a in run.select((np.array([-.1]), np.array([.4])), ARMS[1], 2)],
                         [1, 1])

    def test_review_access_and_chow(self):
        p = np.array([.1, .2, .5, .8, .9])
        np.testing.assert_array_equal(run.chow_mask(p), [False, False, True, False, False])
        post = run.Posterior(p, p*0+.15, p*0+.95, p*0+.25)
        np.testing.assert_allclose(post.value(False, .05), np.minimum(p, 1-p)-.175, atol=1e-15)
        calls = []

        def query(indices):
            calls.append(list(indices))
            return np.zeros(len(indices), bool)

        decisions = run.decide([post, post], ARMS[0], False, .05, query)
        self.assertEqual(calls, [[2, 1, 3]]*2)
        self.assertEqual(run.score(decisions, np.zeros(5, bool), False), [[3, 1]]*2)
        run.decide([post, post], ARMS[0], True, .05, lambda _: self.fail("oracle queried A"))

    def test_role_order(self):
        # Exercise the real evaluation loop with an instrumented annotation reader.
        events = []
        original = run.decide

        def decide(*args):
            result = original(*args)
            events.append("decided")
            return result

        def read(_, index, shape):
            events.append(index)
            self.assertIn(index, (0, 1))
            return np.zeros(N, bool)

        zero = run.Linear((0.,)*8, 0.)
        cal = run.Calibration(run.Linear((1.,), 0.), run.Linear((0.,), 0.),
                              run.Linear((0., 10.), -5.))
        bases = dict.fromkeys((*run.GRID, "mix"), zero)
        models = (np.zeros(8), np.ones(8), zero, bases, dict.fromkeys(bases, cal),
                  dict.fromkeys(run.PAIR, cal))
        with patch.object(run, "annotation", read), patch.object(run, "decide", decide), \
                patch.object(run, "pixels", return_value=np.ones((321, 481, 3), np.uint8)), \
                patch.object(run, "features", return_value=np.ones((N, 8))):
            run.evaluate({"image_id": "1", "human_seg_paths": [None]*5}, models)
        self.assertEqual(events, [1]+["decided"]*(len(run.FEES)*len(ARMS))+[0])

    def test_bootstrap_and_tolerance(self):
        rng = np.random.default_rng(7)
        free, mono = rng.integers(0, 100, (2, 100, 2, 2))
        idx = rng.integers(0, 100, (1000, 100))
        freq = np.stack([np.bincount(x, minlength=100) for x in idx])
        self.assertLess(compare(paired(free, mono, .05, idx, False),
                                paired(free, mono, .05, freq, True)), 1e-12)
        with self.assertRaises(ValueError):
            compare(.000000000001, 0.)


if __name__ == "__main__":
    unittest.main()
