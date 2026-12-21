"""Run from arena_r1 after sourcing env.sh. No fading traces enter calibration."""

import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from arena_r1 import codec_r1 as codec
from arena_r1 import dataset_r1 as ds
from arena_r1 import phy_r1 as phy
from arena_r1 import source_rd_audit as rd


def test_data():
    checks = json.loads((ds.HERE / "data/checksums.json").read_text())
    manifest = json.loads((ds.HERE / "data/hd720_manifest.json").read_text())
    assert len(manifest) == 12 and set(manifest) == set(ds.HD)
    hashes = set()
    xiph = {
        p.split("/")[-1]: h
        for h, p in (
            line.split(maxsplit=1)
            for line in (Path(os.environ["OLD"]) / "SHA256SUMS").read_text().splitlines()
            if "data/xiph120/" in line
        )
    }
    for s, count in dict(fit=35, cal=10, davis_test=20, xiph120=10, hd720=12).items():
        assert len(set(ds.names(s))) == count
        for name, a in ds.load(s):
            path = ds.location(s, name)
            h = ds.sha(path.read_bytes())
            assert checks[s + "/" + name] == h
            if s == "hd720":
                assert manifest[name]["decoded_sha256"] == h
            if s == "xiph120":
                assert xiph[path.name] == h
            hashes.add(ds.sha(a))
    assert len(hashes) == len(checks) == 87
    try:
        ds.frames("fit", ds.names("cal")[0])
    except ValueError:
        pass
    else:
        raise AssertionError("split leak")
    return dict(unique_sequences=len(hashes))


def test_codec():
    import re

    result = {}
    source = rd.originals("xiph120", "city")[:2]
    for method, (c, preset) in rd.CONV.items():
        if c == "vvenc":
            continue
        packets = codec.encode(source, c, preset, 30, 32)
        fields = re.findall(b"[ -~]{128,}", packets[0])[0].decode().split()
        assert "ref=1" in fields and "bframes=0" in fields
        assert "subme=0" not in fields
        if c == "x264":
            assert {"cabac=1", "deblock=1:0:0", "8x8dct=1"} <= set(fields)
        else:
            assert {"deblock=0:0", "sao", "no-temporal-mvp", "no-weightp", "rc-lookahead=0"} <= set(
                fields
            )
            assert "rd=" + dict(ultrafast="2", medium="3", veryslow="4")[preset] in fields
        stripped = [codec.payload(pkt, c) for pkt in packets]
        assert len(stripped[0]) < len(packets[0])
        assert np.array_equal(codec.decode(stripped, c), codec.decode(packets, c))
    seq = ds.frames("xiph120", "foreman")
    hd = ds.frames("hd720", ds.HD[0])
    for c in codec.DEC:
        rng = np.random.default_rng(33)
        link = codec.Link(c)
        scales = np.repeat(rng.permutation(codec.SCALES), 6)
        for j, s in enumerate(scales):
            before = link.rx.rec
            q = 35 if c == "vvenc" else int(rng.integers(27, 46))
            if j % 4 == 0:
                trial = link.tx.trial(seq[j], q + 1, s)
                assert link.tx.rec is before or np.array_equal(link.tx.rec, before)
            cand = link.tx.trial(seq[j], q, s)
            assert cand.packet[0] >> 6 == codec.SCALES.index(s)
            success = j % 6 in (0, 5) or rng.random() > 0.45
            row = link.finish(cand, success)
            assert row["outcome"] == ("ok_full" if success else "hold_phy_crc")
            if not success:
                assert link.rx.rec is before
            assert np.array_equal(link.tx.rec, link.rx.rec)
            assert link.rx.display().shape == seq[j].shape
        assert any(v["outcome"] == "hold_phy_crc" for v in link.log)
        cand = link.tx.trial(seq[25], link.tx.history[-1][1], scales[-1])
        assert not cand.idr
        assert link.rx.receive(bytes([cand.packet[0] ^ 1]) + cand.packet[1:]) == "hold_ref_reject"
        # Reject the damaged sync byte through the same production outcome logger.
        from dataclasses import replace

        invalid = replace(cand, packet=bytes([cand.packet[0] ^ 1]) + cand.packet[1:])
        assert link.finish(invalid)["outcome"] == "hold_ref_reject"
        assert np.array_equal(link.tx.rec, link.rx.rec)
        link.finish(None)
        assert link.log[-1]["outcome"] == "hold_src_overflow"
        trial = link.tx.fit(seq[26], 500, True, scales=(0.25,))
        assert trial and len(trial.packet) <= 500
        assert link.finish(trial)["outcome"] == "ok_full"
        assert np.array_equal(link.tx.rec, link.rx.rec)
        hdlink = codec.Link(c, 1280, 720, 24)
        for j, s in enumerate(codec.SCALES):
            cand = hdlink.tx.trial(hd[j], 41, s)
            assert hdlink.finish(cand)["outcome"] == "ok_full"
            assert np.array_equal(hdlink.tx.rec, hdlink.rx.rec)
            assert hdlink.rx.display().shape == hd[j].shape
        chain = codec.Link(c)
        channels = phy.generate_channel_trace("codec", "TDLA_30kmh_10dB", T=3, n_re=4096)
        for j, ch in enumerate(channels):
            packet = chain.tx.trial(seq[j], 40, 0.25)
            row = chain.transmit(packet, 4, ch, mode="ir")
            assert row["outcome"] == "ok_full" and np.array_equal(chain.tx.rec, chain.rx.rec)
        result[c] = dict(events=link.log, hd=hdlink.log, over_air=chain.log)
        if c == "vvenc":
            codec.encode(source, c, "medium", 30, 34, verify_vvc=True)
        print(c, Counter(v["outcome"] for v in link.log), flush=True)
    return result


def test_phy():
    assert phy.n_pilot(1024) == 72 and phy.Budget().n_data == 952
    assert (len(phy.TDLA), len(phy.TDLC)) == (23, 24)
    assert np.allclose(
        [phy.doppler(v)[1] for v in [3, 15, 45, 90, 120]],
        [0.019, 0.097, 0.292, 0.583, 0.778],
        atol=0.0005,
    )
    cal = json.loads((ds.HERE / "mcs_cal_r1.json").read_text())
    assert cal["channel"] == "AWGN" and cal["mcs"] == list(map(list, phy.MCS_TABLE))
    assert len(cal["measurements"]) == 364
    for row in cal["measurements"]:
        for k in ["threshold", "lower"]:
            a = next(r for r in row["curve"] if r["db"] == row[k] and r["trials"] == cal["samples"])
            assert (a["nack"] <= 0.05 * cal["samples"]) == (k == "threshold")
        assert np.isclose(phy.delta_ldpc(row["m"], row["n_re"], row["mode"]), row["delta_ldpc_db"])
    tests = phy.check_codes()
    result = {
        "roundtrips": len(tests),
        "awgn_points": len(cal["measurements"]),
        "crc_collisions": sum(r["undetected"] for row in cal["measurements"] for r in row["curve"]),
    }
    # Validate the fractional delay FFT against direct evaluation at all subbands.
    for p in ("A", "C"):
        a = phy.frequency_response(p)
        assert np.allclose(np.sum(abs(a) ** 2, axis=1), 1.0)
        assert np.allclose(np.fft.fft(np.fft.ifft(a, axis=0), axis=0), a)
    # Constant SINR must be an identity mapping. Check the AWGN calibration
    # optimization against the complete indexed subband transmitter.
    for d in (1, 2, 3):
        trace = phy.generate_channel_trace("pilot", "TDLA_30kmh_8dB", 10, K1_delay=d)
        c = trace[-1]
        v = phy.dagger(np.linalg.svd(trace[-1 - d].h, full_matrices=False)[2])[..., :2]
        assert np.allclose(c.v, v)
        assert np.isclose(c.rho, phy.doppler(30, d=d)[2])
    c = phy.generate_channel_trace("pilot", "AWGN_6dB", 1, rx_csi="ideal")[0]
    for m in (0, 6, 12):
        s, extra = c.budget.sizes("ir")
        a = phy.Calibration(c.g[0], c.noise, c.key, c.n_re)
        for e in (0, extra):
            assert np.allclose(
                phy.transmit(b"x", m, s, 2, c, e), phy.transmit_awgn(b"x", m, s, 2, a, e)
            )
    assert np.isclose(phy.gamma_eff_miesm(np.full((16, 2), 10)), 10)
    for regime in ("TDLA_30kmh_8dB", "TDLC_60kmh_8dB", "TDLC_120kmh_8dB"):
        errs = []
        for ratio in (1 / 64, 1 / 14, 2 / 14):
            seq = phy.generate_channel_trace("unit", regime, 60, pilot_ratio=ratio)
            errs.append(float(np.mean([abs(c.g_hat - c.g) ** 2 for c in seq])))
            assert np.isclose(errs[-1], np.mean([c.err_var for c in seq]) / 2, rtol=0.2)
            if ratio == 1 / 14:
                trace = seq
        assert errs[0] > errs[1] > errs[2]
        first = final = retries = 0
        for c in trace:
            assert c.gamma.shape == (16, 2)
            r = phy.air(b"ldpc", 9, c, True)
            first += int(r["first"])
            final += int(r["ack"])
            retries += int(r["retry"])
            assert not r["first"] or r["ack"]
            if r["ack"]:
                assert r["got"].startswith(b"ldpc")
            assert r["data_re"] <= c.budget.n_data
        assert retries and final > first, (first, final)
        result[regime] = dict(dmrs_mse=errs, rv0=first, combined=final, retries=retries)
    for s in range(5):
        c = phy.generate_channel_trace(
            "unit", "StochBlockage_8dB", 120, nr_rx=2, seed_idx=s, K1_delay=1 + s % 3
        )
        assert any(x.shadow_db.any() for x in c)
        assert all(np.allclose(phy.dagger(x.v) @ x.v, np.eye(2)) for x in c)
    for r in phy.AWGN:
        c = phy.generate_channel_trace("unit", r, T=1, rx_csi="ideal")[0]
        assert np.isclose(c.actual_db, c.snr)
    assert phy.feedback("a", "b", 1, 1, 0) == ((True, False),) * 2
    return result


def test_neural():
    from arena_r1.dcvc_r1 import S2WNVCCodec, rgb2ycbcr, rgb8, tensor, torch

    model = S2WNVCCodec()
    verified = 0
    with torch.no_grad():
        for suite in rd.SUITES:
            name = ds.names(suite)[0]
            src = ds.frames(suite, name)
            model.size = src.shape[1:3]
            x = rgb2ycbcr(tensor(src[:2].copy()))
            for q in rd.qps(rd.NEURAL[0]):
                f = b = None
                for j, frame in enumerate(x.split(1)):
                    f, m, a, e = model.packets(frame, f, q, check_mono=True)
                    b, k = model.packets(frame, b, q, True)
                    for method, rec, bits in zip(rd.NEURAL, [f, f, b], [m, a + e, k]):
                        p = rd.path((suite, name, method, q))
                        assert (
                            json.loads(p.with_suffix(".json").read_text())["frame_bits"][j] == 8 * bits
                        )
                        assert np.array_equal(
                            rgb8(rec.frame)[0], np.load(p.with_suffix(".npy"), mmap_mode="r")[j]
                        )
                    verified += 1
    return dict(mono_split_exact=verified)


def test_source():
    result = json.loads((ds.HERE / "source_rd_r1.json").read_text())
    assert (ds.HERE / "source_rd_summary.md").stat().st_size > 1000
    assert len(result["clips"]) == 1452
    assert {(r["suite"], r["name"], r["method"], r["qp"]) for r in result["clips"]} == set(
        rd.jobs(rd.METHODS)
    )
    for suite in rd.SUITES:
        for ref in rd.REFERENCES:
            for domain in rd.DOMAINS:
                self_bd = result["bd"][suite][ref][ref][domain]
                assert abs(self_bd["bd_rate_pct"]) < 1e-8 and abs(self_bd["bd_psnr_db"]) < 1e-8
    a = [dict(bpp=x, v=i) for i, x in enumerate([0.01, 0.02, 0.04, 0.08])]
    b = [dict(bpp=x["bpp"] * 2, v=x["v"]) for x in a]
    check = rd.bd(b, a, "v")
    assert np.isclose(check["bd_rate_pct"], 100) and np.isclose(check["bd_psnr_db"], -1)
    for r in result["clips"]:
        assert len(r["frame_bits"]) == ds.SPECS[r["suite"]][0]
        assert np.isfinite([r[m] for m in rd.METRICS]).all()
    for s in rd.SUITES:
        for m in rd.METHODS:
            assert len(result["curves"][s][m]) == 6
    return dict(clips=len(result["clips"]), frames=sum(len(r["frame_bits"]) for r in result["clips"]))


if __name__ == "__main__":
    results = {}
    for k in ["data", "phy", "codec", "neural", "source"]:
        if len(sys.argv) == 1 or k in sys.argv:
            results[k] = globals()["test_" + k]()
            print(k, "pass", flush=True)
    if len(sys.argv) == 1:
        ds.dump(ds.HERE / "verification.json", results)
