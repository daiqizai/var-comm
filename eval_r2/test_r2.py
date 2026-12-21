"""CPU-only regression and export checks. No video evaluation in the PPV tests."""

import json, math
import numpy as np
from ppv_len_model_r2 import (
    knots,
    delta,
    ppv,
    interp,
    FBLControllerLenR2,
    caps,
    nodes,
    CAL,
    HERE,
)
from conv_r2 import ds, ARMS, metrics


def check_model():
    for ir in [False, True]:
        ns = sorted(
            p["n1"] + ir * p["n2"] for p in knots() if p["db"][0][int(ir)] is not None
        )
        assert ns[0] == 256 and ns[-1] == 8192
        for a, b in zip(ns, ns[1:]):
            for m in range(13):
                assert np.isclose(
                    delta(m, math.sqrt(a * b), ir),
                    0.5 * (delta(m, a, ir) + delta(m, b, ir)),
                )
    for width in [True, False]:
        for sd in [0.1, 1.5]:
            c = FBLControllerLenR2(sigma_init=sd, use_width=width)
            c.observe(7.0)
            for n, total in [(256, 384), (512, 768), (640, 952), (7608, 7608)]:
                e, h = c.probs(n, total)
                assert np.all((h >= 0) & (h <= e) & (e <= 1))
                if not width:
                    g, w, _ = nodes(c.mu, c.sigma)
                    for m in range(13):
                        k = 8 * caps(n)[m]
                        assert np.allclose(e[m], ppv(g, k, n, delta(m, n)))
                        assert np.allclose(
                            h[m],
                            np.minimum(e[m], ppv(g, k, total, delta(m, total, True))),
                        )
            assert all(mode != "PLH_Eco" for mode, n in c.candidates(952))
            a = c.select(0.02, 1, 952, False, 72)
            g, w, _ = nodes(c.mu, c.sigma)
            e, _ = c.probs(a.n1, 952)
            assert abs(e[a.mcs] @ w - a.first_bler) < 1e-10
            for ack in [False, True]:
                from copy import copy

                post = copy(c)
                post.feedback(a, ack)
                u = w * (1 - e[a.mcs] if ack else e[a.mcs])
                if u.sum() > 1e-8:
                    assert np.isclose(post.mu, u @ g / u.sum())
                assert post.var >= post.floor**2 and np.isfinite(post.mu)
    c = FBLControllerLenR2(lambda_re=50.0)
    c.observe(-5.0, 1.0)
    a = c.select(0.02, 0, 952, False, 72)
    assert a.mode == "PLH_Eco" and a.rescue and a.hold_prob + a.base_prob == 1
    assert np.isclose(a.expected_re, 72 + a.n1 + a.first_bler * a.n2)
    for flags in [dict(mono=True), dict(g0_only=True), dict(split_no_rescue=True)]:
        assert all(
            m != "PLH_Eco"
            for m, n in FBLControllerLenR2(lambda_re=1, **flags).candidates(952)
        )
    cal = json.loads(CAL.read_text())
    assert np.isclose(cal["original"]["all"]["fixed"]["mae"], 0.041719055478256106)
    for r in cal["rows"]:
        d = interp(knots(), r["n"], r["ir"], r["m"], r["n1"])
        assert np.isclose(ppv(r["db"], r["tbs_bits"], r["n"], d), r["lolo"])
    print("Model checks passed")


def check_metrics():
    seq = [True, True, False, True, True, True, False]
    raw = dict(
        job=dict(n_re=1024),
        quality=dict(rgb_psnr_db=[10, 20, 30, 40, 50, 60, 70]),
        log=[
            dict(
                t=i,
                outcome="hold_phy_crc" if h else "ok_full",
                crc=not h,
                bytes=10,
                capacity=10,
                enh_bytes=0,
                charged_re=1024,
            )
            for i, h in enumerate(seq)
        ],
    )
    m = metrics(raw)
    assert m["p10_psnr_db"] == 16 and m["max_freeze_streak"] == 3
    assert (
        m["p_psnr_db"] == 45 and m["p_hold_rate"] == 4 / 6 and m["hold_rate"] == 5 / 7
    )


def check_outputs():
    data = json.loads((HERE / "results_conv_r2.json").read_text())
    assert len(data["runs"]) == 4548 and len(data["points"]) == 65 and data["complete"]
    assert len({r["job_id"] for r in data["runs"]}) == 4548
    for r in data["runs"]:
        m = r["metrics"]
        n = ds.SPECS[r["split"]][0]
        assert m["frames"] == n
        assert 0 <= m["max_freeze_streak"] <= m["holds_per_clip"] <= n
        assert math.isclose(m["hold_rate"], m["holds_per_clip"] / n)
        assert math.isclose(
            m["holds_per_clip"] - round(m["p_hold_rate"] * (n - 1)), 0
        ) or math.isclose(m["holds_per_clip"] - m["p_hold_rate"] * (n - 1), 1)
        assert all(math.isfinite(x) for k, x in m.items() if k != "final_bler")
        assert 0 <= m["ms_ssim"] <= 1.00001 and 0 <= m["lpips_alex"]
    for split in ds.TEST:
        for arm in ARMS[1:]:
            assert {
                r["name"]
                for r in data["runs"]
                if r["split"] == split and r["arm"] == arm
            } == set(ds.names(split))
    assert (
        len(json.loads((HERE / "source_rd_conv_r2.json").read_text())["clips"]) == 1512
    )
    assert (
        len(json.loads((HERE / "source_rd_xiph30.json").read_text())["clips"]) == 1080
    )
    print("Export checks passed")


if __name__ == "__main__":
    import sys

    check_model()
    check_metrics()
    if "--exports" in sys.argv:
        check_outputs()
