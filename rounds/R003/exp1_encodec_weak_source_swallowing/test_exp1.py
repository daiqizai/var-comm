import numpy as np
import pytest
from scipy.signal import lfilter

from codecs_exp1 import pack, unpack
from run_exp1 import (DBS, LENGTH, gains, gates, identify, interventions,
                      scale_pair, utterance)


def test_role_swap_linear_null():
    x, y = np.random.default_rng(9).normal(size=(2, LENGTH))
    for db in DBS:
        a = 10**(db/20)
        for u, v in ((x, y), (y, x)):
            out = lfilter([.81, .2, -.09], [1., -.04], interventions(u, v, a))
            measured = gains(out, u, a)
            expected = lfilter([.81, .2, -.09], [1., -.04], u) @ u / (u @ u)
            assert abs(measured["D"]) < 1e-12
            assert abs(measured["G_strong"] - expected) < 1e-12
            assert abs(measured["G_weak"] - expected) < 1e-12


@pytest.mark.parametrize("k, size", [(2, 375), (8, 1500)])
@pytest.mark.parametrize("dither", [False, True])
def test_packet(k, size, dither):
    x = np.random.default_rng(3).normal(scale=.08, size=LENGTH)
    packet = pack(x, k, dither)
    assert len(packet) == size
    assert pack(x, k, dither) == packet
    y = unpack(packet, dither)
    assert y.shape == x.shape and np.isfinite(y).all() and np.any(y)
    assert not np.any(unpack(pack(x*0, k, dither), dither))
    with pytest.raises(ValueError):
        unpack(packet[:-1], dither)


def test_dither_subtraction():
    from scipy.fft import idct
    from codecs_exp1 import dither_table
    c = np.zeros((150, 320))
    c[:, 2] = 1.
    x = idct(c, type=4, norm="ortho").ravel()
    for enabled in (False, True):
        y = unpack(pack(x, 2, enabled), enabled)
        expected = c.copy()
        if enabled:
            expected[:, 2] -= dither_table()[:, 2]
        np.testing.assert_allclose(y, idct(expected, type=4, norm="ortho").ravel(), atol=1e-12)


def test_pair_scale_zero_clipping():
    original = np.random.default_rng(8).normal(0., .08, (4, LENGTH))
    original[:, 0] = [.65, .9, .6, .72]
    waves, g = scale_pair(original)
    assert g == .92/(.65+.9)
    np.testing.assert_array_equal(waves, original*g)
    for db in (0, *DBS):
        for u, v in (waves[:2], waves[1::-1]):
            assert np.abs(interventions(u, v, 10**(db/20))).max() <= .92+1e-12


def test_stereo_resample_and_tile(tmp_path):
    import soundfile as sf
    path = tmp_path/"clip.wav"
    x = np.pad(np.sin(np.arange(1600)*.1), 1600)
    sf.write(path, np.stack((x, x/2), axis=1), 16000)
    y = utterance([path, path])
    assert y.shape == (LENGTH,) and abs(np.sqrt(np.mean(y*y)) - .08) < 1e-10
    np.testing.assert_array_equal(y, utterance([path, path]))


def test_receiver_and_strict_mmi():
    u, foil = np.random.default_rng(1).normal(size=(2, LENGTH))
    assert identify(u, u, foil) == {"Acc": 1, "Acc_stft": 1}
    assert identify(u, foil, u) == {"Acc": 0, "Acc_stft": 0}
    assert identify(u, u, u) == {"Acc": 0, "Acc_stft": 0}
    stats = dict(G_strong_2_neural=dict(mean=.80))
    for name, threshold in (("I_7", .1), ("Delta_Acc", .05), ("D_2_neural", .15)):
        stats[name] = dict(ci95=[threshold, .6])
    assert sum(gates(stats).values()) == 1
    for name in ("I_7", "Delta_Acc", "D_2_neural"):
        stats[name]["ci95"][0] += 1e-9
    assert all(gates(stats).values())


def test_paired_verification_and_tampering(tmp_path, monkeypatch):
    """Synthetic data exercise all grid, bootstrap and verifier paths on CPU."""
    import copy
    import json
    import run_exp1 as run
    from verify_exp1 import verify

    rng = np.random.default_rng(7)
    waves = rng.normal(0., .04, (4, LENGTH))
    monkeypatch.setattr(run, "prepare", lambda p: (waves, 1.))

    def fake_grid(model, batch, delay):
        results, checks = {}, {}
        for k in run.DEPTHS:
            reconstructed = batch + rng.normal(0., .1/k, batch.shape)
            codes = rng.integers(1024, size=(len(batch), k, 150))
            results[f"neural_{k}"] = results[f"prefix_{k}"] = (reconstructed, codes)
            checks[str(k)] = dict(index_mismatches=0, max_abs_decode_diff=0.)
        return results, checks

    monkeypatch.setattr(run, "neural_grid", fake_grid)
    pair = dict(pair_id="p", speaker_a="a", speaker_b="b", corpus="Mini-LibriSpeech")
    template = run.score_pair(None, pair, 0, 0)
    rows = []
    for i in range(28):
        row = copy.deepcopy(template)
        row.update(pair_id=f"test{i}", speaker_a=f"a{i}", speaker_b=f"b{i}")
        if i >= 8:
            row["corpus"] = "AudioMNIST_48kHz"
        for t in row["trials"]:
            for m in t["metrics"].values():
                m["G_strong"] += rng.normal()
                m["D"] = m["G_strong"] - m["G_weak"]
                if "Acc" in m:
                    m["Acc"] = int(rng.integers(2))
        rows.append(row)
    meta = dict(preflight=False, normalize=False, manifest_sha256=run.DEV_SHA,
                calibration=dict(G_clean=[1.]*8, d_codec=0, peak_lags=[0]*4,
                                 clean_gate_passed=True, first_four_mean=1., four_pair_mean=1.))
    rows[0]["metadata"] = meta
    log, summary = tmp_path/"synthetic.jsonl", tmp_path/"synthetic.json"
    log.write_text("".join(json.dumps(r)+"\n" for r in rows))
    report = run.build_summary(rows, meta, run.sha(log))
    run.write_report(summary, report)
    verify(log, summary)
    report["overall"]["primary"]["I_7"]["ci95"][0] += 2e-12
    run.write_report(summary, report)
    with pytest.raises(ValueError, match="I_7"):
        verify(log, summary)
