"""Round trips, CRC rejection, missing manifests and independent block loss."""
import itertools
import json
import random
from wire import (rs, received, decode, diff, pack, compress, delta, send_full,
                  receive_full, kmin)
from subtree import blocks, send, receive
from semantics import HOLE, eval_full, eval_parent_abstain, eval_kleene, eval_interval_bool, eval_exact


def tests():
    rng = random.Random(505)
    checks = 0
    for n in (8, 16):
        for k in range(1, n+1):
            frame = rng.randbytes(k*60)
            packets = rs(frame, n, 1)
            bad = bytearray(packets[0])
            bad[8] ^= 1
            assert not received([bytes(bad)])
            assert decode(received(packets[:k-1]).get(1, {}), k) is None
            patterns = (itertools.combinations(packets, k) if n == 8 else
                        [rng.sample(packets, k) for _ in range(100)])
            for live in patterns:
                assert decode(received(live)[1], k) == frame
                checks += 1
    a = {"properties": {"x/y": True, "z~0": False, "title": {"const": 1}},
         "additionalProperties": False, "required": ["x/y"]}
    b = {"properties": {"x/y": {"type": "number"}, "z~0": {"enum": [True, None]},
                        "new": {"const": None}}, "required": ["new"]}
    ops = list(diff(a, b))
    for i, data in enumerate([pack(b), delta(pack(a), pack(b)), pack(ops)], 1):
        frame = compress(data)
        wire = send_full(frame, 16, i)
        assert receive_full(a, rng.sample(wire, kmin(frame))) == pack(b)
        assert receive_full(a, rng.sample(wire, kmin(frame)-1)) is None
    ntests = 0
    for partition in (False, True):
        d = blocks(ops, partition)
        wire, _, _ = send(d, 16, "iid", .9)
        assert receive(a, [p for p in wire if p[0] >= 80])[0] is HOLE
        assert pack(receive(a, wire)[0]) == pack(b)
        all_modes = sorted({p[0] for p in wire})
        for mask in range(1 << len(all_modes)):
            live = [p for p in wire if mask & 1 << all_modes.index(p[0])]
            ast, state = receive(a, live)
            for x in [{}, {"new": None}, {"x/y": "bad"}, {"z~0": 1, "new": None}, {"new": 1}]:
                for f in [eval_parent_abstain, eval_kleene, eval_interval_bool, eval_exact]:
                    y = f(ast, x)
                    assert y is None or y == eval_full(b, x)
                    ntests += 1
    return dict(rs_roundtrips=checks, partial_checks=ntests, false_certifications=0)


if __name__ == "__main__":
    print(json.dumps(tests()))
