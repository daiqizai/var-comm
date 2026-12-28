"""Standalone engineering checks and full frozen-model waveform invariance tests."""
from binascii import crc_hqx
import inspect
import json
import struct

import numpy as np

from models import early_state, predict, quantize, route
from mseed_causal import features, unpack_samples
from wire import F, U, L, HEADER, Receiver, decode_seismic, packet, parse


def test_seed():
    for enc in (10, 11):
        values = [45, 43, 46, 42]
        frame = struct.pack(">Iii4b48x", 1 << 24, 45, 42, 1, -2, 3, -4)
        assert unpack_samples(frame, enc, 4, ">").tolist() == values
        for offset in (7, 11):
            bad = bytearray(frame)
            bad[offset] ^= 1
            try:
                unpack_samples(bad, enc, 4, ">")
            except AssertionError:
                continue
            raise AssertionError("accepted altered integration constant")
    for endian in ("<", ">"):
        values = [-2147483648, 0, 2147483647]
        assert unpack_samples(struct.pack(endian+"3i", *values), 3, 3, endian).tolist() == values
    for code, dnib, count in [(2,1,1),(2,2,2),(2,3,3),(3,0,5),(3,1,6),(3,2,7)]:
        bits = 30//count
        word = (dnib << 30) | ((1 << (bits*count))-1)
        frame = struct.pack(">IiiI48x", code << 24, 8, 9-count, word)
        assert unpack_samples(frame, 11, count, ">").tolist() == list(range(8,8-count,-1))


def test_wire():
    assert HEADER.size == 8 and crc_hqx(b"123456789", 0xffff) == 0x29b1
    assert list(inspect.signature(decode_seismic).parameters) == ["raw_pkts","b_joint","frozen_rx"]
    corruptions = 0
    for q in range(0, 256, 16):
        f, u, l = (packet(role, q) for role in (F,U,L))
        assert len(f)+len(u) == len(f)+len(l) == 18
        for i, raw in enumerate((f,u,l)):
            assert HEADER.unpack_from(raw)[:4] == (0, 1 if i < 2 else 2, i, 1)
            assert parse(raw) == (i,bytes([q]))
            for j in range(72):
                bad = bytearray(raw)
                bad[j//8] ^= 1 << (j%8)
                try:
                    parse(bytes(bad))
                except ValueError as exc:
                    assert str(exc) == "CRC"
                    corruptions += 1
                else:
                    raise AssertionError("accepted corruption")
    assert corruptions >= 2000
    for d in (0,1):
        rx = Receiver((d,)*11)
        assert decode_seismic([None,None], .25, rx) == d
        assert decode_seismic([packet(F,12),None], .25, rx) == 0
        assert decode_seismic([None,packet(U,13)], .25, rx) == 1
        assert decode_seismic([packet(F,0),packet(L,13)], .25, rx) == 1
    return corruptions


def causality(segments, f):
    def early(x, fs):
        xe = features(x, fs)
        st = early_state(xe[None,:], f)
        q = st[0][0]
        rules = [*f["matched"], *f["static"], f["common"], f["cap_common"]]
        routes = tuple(bool(route(st, r)[0]) for r in rules)
        return xe.tobytes(), packet(F, q), packet(U, q), routes

    def late(x, fs):
        xl = features(x, fs, True)
        q = quantize(predict(xl[None,:], f, "l"))[0]
        return xl.tobytes(), packet(L, q)

    for segment, fs in segments:
        for fn, end in ((early, fs//2), (late, 2*fs)):
            base = fn(segment, fs)
            for value in (999., 0.):
                changed = segment.copy()
                changed[end+1:] = value
                assert base == fn(changed, fs)
    return dict(segments=len(segments), interventions=len(segments)*4, differing_bits=0)


def selftest():
    assert __debug__
    test_seed()
    f = dict(width=1., centers=np.zeros((1,7)), late_cost=np.array([.1]),
             common=(.125,1,0), cap_common=(.0625,1,1),
             matched=[(i/40,1,i%2) for i in range(11)], static=[(.25,.5,1)])
    for prefix,n in (("e",6),("l",12)):
        f.update({prefix+"_w": np.arange(n+1)/100, prefix+"_mu": np.zeros(n),
                  prefix+"_sd": np.ones(n), prefix+"_platt": (1.,0.)})
    rng = np.random.default_rng(0)
    waves = [(rng.normal(size=(22*fs+1,3)), fs) for fs in (100,200)]
    return dict(crc_rejections=test_wire(), bytes_per_event=18, decoder="bytes_only",
                synthetic=causality(waves, f))


def audit_results():
    """Recompute losses from bytes' values and frozen policies without evaluator code."""
    import csv
    import hashlib
    from pathlib import Path
    from math import ceil

    root = Path(__file__).resolve().parent
    directory = root/"results"
    summary = json.loads((directory/"dev_summary.json").read_text())
    for name, digest in summary["code_sha256"].items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest() == digest
    hashes = json.loads((directory/"frozen_params_sha256.json").read_text())
    path = directory/"frozen_params.npz"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == hashes["sha256"]
    with np.load(path, allow_pickle=False) as src:
        f = dict(src)
    assert f.keys() == hashes["arrays"].keys()
    for key, value in f.items():
        assert hashlib.sha256(value.tobytes()).hexdigest() == hashes["arrays"][key]["sha256"]
    entries = [json.loads(line) for line in (directory/"per_entity_dev_eval.jsonl").read_text().splitlines()]
    assert len({r["seq_cluster_id"] for r in entries}) == len(entries) == summary["G"]
    with (directory/"b_correlation_sweep.csv").open() as h:
        sweep = list(csv.DictReader(h))
    assert len(sweep) == len(summary["sweep"]) == 143
    errors = []
    matched = "Optimal_SilenceAware_Matched_18B"
    common = "Optimal_SilenceAware_CommonFixed_18B"
    for csv_row, row in zip(sweep, summary["sweep"]):
        name = row["method"]
        i = round(row["b"]*40)
        assert csv_row["method"] == name and float(csv_row["b"]) == i/40
        expected = []
        for r in entries:
            y, qe, ql = r["y"], r["q_e"], r["q_l"]
            def cost(action):
                return 1-y if action else 20*y
            e, l = cost(qe >= 13), cost(ql >= 13)
            both = cost(f["joint"][qe,ql] >= 1/21)
            silent = cost(row["silence_action"])
            wait = r["wait"][name][i]
            if name in (matched, common):
                b, scale, action = f["matched"][i] if name == matched else f["common"]
                assert wait == (.75*scale*r["delta"] > b*r["kappa"][int(action)])
                assert action == row["silence_action"]
            if "SingleLate" in name:
                risk = (3*cost(r["p_l"] >= 1/21)+silent)/4
            elif "LateReplicate" in name:
                risk = l
            elif "Fixed3Slot" in name:
                risk = (3*both+e)/4
            elif wait:
                j = min(i,10-i) if "FreeEarlySlot" in name else i
                risk = ((20+j)*both+(10-j)*(l+e)+j*silent)/40
            else:
                risk = e
            expected.append(risk)
            errors.append(abs(risk-r["risk"][name][i]))
        errors.extend(abs(np.mean(expected)-float(item["risk"])) for item in (csv_row,row))
    def pair(r, method):
        return (r["risk"][method][0]+r["risk"][method][-1])/2
    d = np.array([pair(r, common)-pair(r, matched) for r in entries])
    switches = [r["wait"][matched][0] != r["wait"][matched][-1] for r in entries]
    assert np.array_equal(d, [r["D"] for r in entries])
    assert switches == [r["switch"] for r in entries]
    assert np.mean(switches) == summary["rho_switch"]
    assert d.mean() == summary["V_b"]
    assert ceil(10.51*(np.std(d, ddof=1)/.005)**2) == summary["G_req"]
    boot = np.sort(np.random.default_rng(20261228).choice(d,(20000,len(d))).mean(axis=1))
    for key, k in zip(("lcb_9875","ucb_9875","lcb_95","ucb_95"), (249,19750,999,19000)):
        assert boot[k] == summary["bootstrap"][key]
    assert max(errors) < 1e-15
    return dict(E_max=float(max(errors)), rows=len(sweep), independent_sequences=len(d),
                frozen_arrays=len(f), bootstrap="verified")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    print(json.dumps(selftest()))
    if args.audit:
        print(json.dumps(audit_results()))
