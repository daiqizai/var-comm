"""Synthetic checks. No terrain is accessed."""
import itertools
import unittest
from collections import deque
import numpy as np
from topology import bottleneck, certify, ranks, paths, apply_path, encode_chain, decode_chain


def crosses(a, diagonal=False):
    pending = deque((i, 0) for i in range(len(a)) if a[i, 0])
    visited = set(pending)
    while pending:
        i, j = pending.popleft()
        if j == a.shape[1] - 1:
            return True
        for di, dj in itertools.product(range(-1, 2), repeat=2):
            if not diagonal and di * dj:
                continue
            x, y = i + di, j + dj
            if (0 <= x < len(a) and 0 <= y < a.shape[1] and a[x, y]
                    and (x, y) not in visited):
                visited.add((x, y))
                pending.append((x, y))
    return False


class Topology(unittest.TestCase):
    def test_duality(self):
        rng = np.random.default_rng(527)
        for h, w in itertools.product(range(1, 4), repeat=2):
            for mask in itertools.product([0, 1], repeat=h*w):
                a = np.array(mask, bool).reshape(h, w)
                self.assertEqual(crosses(a), not crosses(~a.T, True))
        for _ in range(100):
            z = rng.integers(-4, 6, (8, 9))
            for h in range(-5, 7):
                self.assertEqual(crosses(z <= h), not crosses(z.T > h, True))
                self.assertEqual(bottleneck(z) <= h, crosses(z <= h))

    def test_completions(self):
        false_certifications = 0
        for intervals in itertools.product([(0, 0), (0, 1), (1, 1)], repeat=6):
            lo, hi = np.array(intervals).T.reshape(2, 2, 3)
            decision = certify(lo, hi, 0)
            results = set()
            for values in itertools.product(*(range(a, b+1) for a, b in intervals)):
                y = crosses(np.array(values).reshape(2, 3) == 0)
                results.add(y)
                false_certifications += int(decision is not None and y != decision)
            self.assertEqual(decision is None, len(results) == 2)
        self.assertEqual(false_certifications, 0)

    def test_windows(self):
        rng = np.random.default_rng(311)
        z = rng.integers(0, 8, (8, 8), dtype=np.uint8)
        q = np.array([(i, j, a, b) for i, a in itertools.combinations(range(9), 2)
                      for j, b in itertools.combinations(range(9), 2)], np.int32)
        truth = ranks(z, q)
        lo, hi = z//3*3, np.minimum(z//3*3+2, 7)
        self.assertTrue(np.all(ranks(lo, q) <= truth))
        self.assertTrue(np.all(ranks(hi, q) >= truth))
        for (i, j, a, b), score in zip(q, truth):
            self.assertEqual(score, bottleneck(z[i:a, j:b]))
            for h in range(7):
                self.assertEqual(score <= h, not crosses(z[i:a, j:b].T > h, True))
        for chain in paths(z, lo, hi, q[::5], range(7)):
            wire = encode_chain(chain)
            got, end = decode_chain(wire, 0, 8)
            self.assertEqual(end, len(wire))
            self.assertEqual(chain, got)
            l, u = lo.copy(), hi.copy()
            apply_path(l, u, got)
            self.assertTrue(np.all((l <= z) & (z <= u)))


class WireAndFields(unittest.TestCase):
    def test_any_k_and_crc(self):
        from wire import encode, receive
        rng = np.random.default_rng(416)
        for k in range(1, 9):
            payload = rng.bytes(60*k-2)
            msg = encode(payload, 8)
            self.assertTrue(all(len(p) == 64 for p in msg))
            for got in itertools.combinations(msg, k):
                self.assertEqual(receive(list(reversed(got))), {0: payload})
            self.assertFalse(receive(msg[:k-1]))
            p = bytearray(msg[k-1])
            p[28] ^= 0x10
            self.assertFalse(receive([*msg[:k-1], bytes(p)]))
        for n in (16, 32, 64):
            src = rng.bytes(n*30-3)
            msg = encode(src, n, 1)
            self.assertEqual(receive(msg[n//2:]), {1: src})

    def test_physical_ties(self):
        from inputs import bins, levels
        from spatial import mask_forms, read_mask
        from mechanism import pack_plane, read_planes
        ab = (-100., 100.)
        h = levels(*ab)
        self.assertEqual(bins(h, ab).tolist(), list(range(7)))
        self.assertEqual(bins(np.nextafter(h, np.inf), ab).tolist(), list(range(1, 8)))
        field = np.arange(256).reshape(16, 16).astype(float)
        z = bins(field, (0, 255))
        for hs in ([3], [0, 2, 6], list(range(7))):
            for data in mask_forms(z, hs):
                lo, hi = read_mask(data, 16)
                self.assertTrue(((lo <= z) & (z <= hi)).all())
                for v in hs:
                    np.testing.assert_array_equal(lo > v, z > v)
                    np.testing.assert_array_equal(hi <= v, z <= v)
        prefix = b''
        for bit in range(7, -1, -1):
            prefix += pack_plane((field.astype(int) >> bit) & 1)
            lo, hi = read_planes(prefix, 16, (0., 255.))
            self.assertTrue(((lo <= z) & (z <= hi)).all())

    def test_tree_and_query_table(self):
        from inputs import windows, PRIOR
        from spatial import pyramid, splitting, write_tree, read_tree, table_encode, table_decode
        rng = np.random.default_rng(3120)
        q = windows('synthetic', 128, PRIOR)
        for z in (np.zeros((128, 128), np.uint8), rng.integers(8, size=(128, 128), dtype=np.uint8)):
            pyr = pyramid(z)
            order = splitting(pyr, z.size, q)
            for length in (0, 25, len(order)):
                lo, hi = read_tree(write_tree(pyr, order[:length]), 128)
                self.assertTrue(((lo <= z) & (z <= hi)).all())
                if length == len(order):
                    np.testing.assert_array_equal(lo, hi)
            a, b = table_decode(table_encode(z, 800), 128, q)
            y = ranks(z, q)
            self.assertTrue(((a <= y) & (y <= b)).all())


if __name__ == '__main__':
    unittest.main()
