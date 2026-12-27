"""Protocol invariants and causal counterfactual tests, no file inputs beyond design."""
import binascii
import unittest
from protocol import D, H, P, LS, np, encode, decode, widths, request, parse_request, law, ge
from experiment import strata, simulate, integrate, TIMES
from motion import Receiver, train_stats, fit
from calibration import probe, masks, T, receiver_choice
from verify_exp3 import full_law


class TestExp3(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(57)

    def test_frames(self):
        for c in (D["UJI"], D["CULM"]):
            d = c["dimension"]
            p = self.rng.uniform(-3, 3, (128, d))
            v = self.rng.uniform(-.05, .05, p.shape)
            seq = np.arange(8150, 8278)
            for mode in range(3):
                frame = encode(p, v, mode, seq, seq % 2, c)
                self.assertEqual(frame.shape, (128, 12))
                self.assertEqual(frame.nbytes, 12*128)
                for row in frame:
                    b = row.tobytes()
                    self.assertEqual(int.from_bytes(b[-2:], "big"), binascii.crc_hqx(b[:-2], 65535))
                s, target, m, pos, vel = decode(frame, c)
                np.testing.assert_array_equal(seq % 8192, s)
                np.testing.assert_array_equal(seq % 2, target)
                self.assertEqual(mode, m)
                for actual, source, n, limit in [(pos, p, 64-8*m, c["position_limit"]),
                                                 (vel, v, 8*m, c["velocity_limit"])]:
                    if not n:
                        self.assertIsNone(actual)
                        continue
                    bound = limit/(2**np.array(widths(n, d))-1)
                    self.assertTrue((abs(actual-np.clip(source, -limit, limit)) <= bound+1e-15).all())
                frame[0, 4] ^= 1
                with self.assertRaises(ValueError):
                    decode(frame, c)

    def test_request(self):
        req = request(T, np.arange(1, T))
        self.assertEqual(req.nbytes, 4*(T-1))
        np.testing.assert_array_equal(parse_request(req)[1], np.arange(1, T))
        req[0, 0] ^= 1
        with self.assertRaises(ValueError):
            parse_request(req)

    def test_ge(self):
        paths, _ = full_law()
        np.testing.assert_allclose(ge(1.25), [[.8, .2], [.8, .2]])
        for i, L in enumerate(LS):
            np.testing.assert_allclose([.8, .2] @ ge(L), [.8, .2])
            for ts, w in zip(TIMES, paths):
                np.testing.assert_allclose(law(ts, L), 2*w[::-1, i, ::64//2**len(ts)], atol=1e-14)

    def test_no_future(self):
        c = D["UJI"]
        tracks = [self.rng.normal(size=(50, 2)).cumsum(0)*20 for _ in range(5)]
        stats = {i: train_stats(tracks, c, self.rng) for i in range(3)}
        nl, ar = fit(stats, 0)
        stats[0] = None
        for a, b in zip(fit(stats, 0), (nl, ar)):
            np.testing.assert_array_equal(a, b)
        obs = self.rng.normal(size=(3, 2, P+H, 2))*.01
        truth = obs.copy()
        with self.assertRaises(AssertionError):
            strata(obs, c, ar)
        def run():
            keep, a, e, acc, pilot = strata(obs[:, :, :P+1], c, ar)
            raw = dict(noisy=obs, truth=truth, pilot=pilot)
            simulate(raw, c, nl, ar)
            risk, _, known, learned = integrate(raw)
            return risk, [keep, a, e, acc, pilot, known, learned, raw["growth"]]
        r1, before = run()
        obs[:, :, P+1:] = self.rng.normal(size=obs[:, :, P+1:].shape)
        truth[:] = self.rng.normal(size=truth.shape)
        r2, after = run()
        self.assertFalse(np.array_equal(r1, r2))
        for x, y in zip(before, after):
            np.testing.assert_array_equal(x, y)

    def test_missing_hidden(self):
        c = D["CULM"]
        good = masks(self.rng, 12)
        y = self.rng.normal(size=(12, T+1, 3))*.001
        with self.assertRaises(ValueError):
            receiver_choice(y, good, c)
        a = probe(y, good, c)
        y[~good] += .05
        b = probe(y, good, c)
        for key in ("cal_req", "cal_drop", "cal_risk", "cal_ca"):
            np.testing.assert_array_equal(a[key], b[key])
        self.assertFalse(np.array_equal(a["cal_reply"], b["cal_reply"]))
        other = probe(y, masks(self.rng, 12), c)
        np.testing.assert_array_equal(other["cal_reply"][3], b["cal_reply"][3])

    def test_imm_mixes(self):
        rx = Receiver(D["UJI"], 2, None)
        state = rx.pilot(self.rng.normal(size=(10, 6, 2))*.01, -1)
        np.testing.assert_allclose(state[2].sum(1), 1)
        self.assertGreater(np.ptp(state[2]), .01)


if __name__ == "__main__":
    unittest.main(verbosity=2)
