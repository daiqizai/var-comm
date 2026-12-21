"""Conventional R2 suite. Source env.sh before running with the frozen Python."""

import os

assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and os.environ["OMP_NUM_THREADS"] == "1"
import json, time, itertools, hashlib, traceback
from pathlib import Path
from collections import OrderedDict
from functools import lru_cache
from multiprocessing import Pool
import numpy as np
import dataset_r2 as ds
from std_arms_r1 import run_link, ARMS, CODEC, phy, co, ds as old
from suites import key


def dump(path, obj):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n")
    tmp.replace(path)


HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ["ROOT"])
R = HERE / "runtime"
OLD = {"xiph30": "xiph120", "davis30": "davis_test", "hd720": "hd720"}
X = (*phy.REGIMES[6:], "AWGN_9dB")
D = (X[1], X[6])
ARM = ARMS[1:]
NEW = {s: [n for n in ds.names(s) if n not in old.names(o)] for s, o in OLD.items()}
assert list(map(len, NEW.values())) == [20, 10, 0]


def job(s, n, a, r, i):
    return dict(
        split=s,
        name=n,
        arm=a,
        regime=r,
        seed_idx=i,
        n_re=8192 if s == "hd720" else 1024,
        nr_rx=4,
        rx_csi="pilot_lmmse",
        K1_delay=1,
        eps_n2a=0.0,
        eps_a2n=0.0,
    )


def path(j):
    return R / "jobs" / (key(j) + ".json")


def trace(j):
    params = {
        f: j[f]
        for f in ("name", "regime", "n_re", "nr_rx", "rx_csi", "seed_idx", "K1_delay")
    }
    ch = phy.generate_channel_trace(**params, T=ds.SPECS[j["split"]][0])
    for t, c in enumerate(ch):
        assert c.key == phy.seed(f"{j['name']}|{j['seed_idx']}|air|{t + 3}")
    return ch


def batches():
    for s in NEW:
        for n in NEW[s]:
            for codec in ["vvenc", "x264", "x265"]:
                yield [
                    job(s, n, a, r, i)
                    for r in (X if s == "xiph30" else D)
                    for i in range(1 if s == "xiph30" and codec == "vvenc" else 3)
                    for a in ARM
                    if CODEC[a] == codec
                ]


def batch(items):
    index = OrderedDict()
    j = items[0]
    frames = ds.frames(j["split"], j["name"])
    last = None
    for j in items:
        if path(j).exists():
            continue
        t = time.monotonic()
        k = j["regime"], j["seed_idx"]
        if k != last:
            ch = trace(j)
            last = k
        # The R1 arm reads only GOP length from the legacy split.
        assert ds.SPECS[j["split"]] == old.SPECS[OLD[j["split"]]]
        log, out, yuv, stats = run_link(
            dict(j, split=OLD[j["split"]]), frames, ch, index
        )
        quality = measure(frames, out, yuv)
        dump(path(j), dict(job=j, log=log, quality=quality, stats=stats))
        print(
            "done",
            j["name"],
            j["arm"][:2],
            *k,
            round(time.monotonic() - t, 2),
            stats,
            flush=True,
        )


@lru_cache(1)
def models():
    import torch, lpips
    from pytorch_msssim import ms_ssim

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    return torch, ms_ssim, lpips.LPIPS(net="alex", verbose=False).eval().cpu()


def measure(src, out, yuv):
    torch, ssim, model = models()

    def psnr(x):
        return 10 * torch.log10(
            65025 / x.square().flatten(1).mean(1).clamp_min(1.0e-10)
        )

    scores = []
    with torch.inference_mode():
        for t in range(0, len(src), 12):
            b = slice(t, t + 12)
            rgb = lambda x: torch.from_numpy(x[b]).permute(0, 3, 1, 2).float()
            x, z = rgb(src), rgb(out)
            yy = torch.from_numpy(
                np.stack(list(map(co.yuv, src[b])))
            ).float() - torch.from_numpy(yuv[b])
            n = src.shape[1] * src.shape[2]
            y, u, v = map(psnr, yy.flatten(1).split([n, n // 4, n // 4], dim=1))
            scores.append(
                torch.stack(
                    [
                        psnr(x - z),
                        y,
                        (6 * y + u + v) / 8,
                        ssim(x / 255, z / 255, data_range=1, size_average=False),
                        model(x / 127.5 - 1, z / 127.5 - 1).flatten(),
                    ]
                )
            )
    return dict(
        zip(
            ("rgb_psnr_db", "y_psnr_db", "yuv_psnr_db", "ms_ssim", "lpips_alex"),
            torch.cat(scores, 1).numpy().tolist(),
        )
    )


def safe(items):
    try:
        batch(items)
    except Exception:
        traceback.print_exc()


def run(workers, codec):
    assert 1 <= workers <= 24
    todo = [
        b
        for b in batches()
        if CODEC[b[0]["arm"]] in codec and any(not path(j).exists() for j in b)
    ]
    with Pool(workers) as pool:
        pool.map(safe, todo, chunksize=1)
    assert all(path(j).exists() for b in todo for j in b)


def metrics(raw):
    log = raw["log"]
    q = raw["quality"]
    n = len(log)
    assert [r["t"] for r in log] == list(range(n))
    assert all(len(v) == n and np.isfinite(v).all() for v in q.values())
    assert all(
        r["bytes"] <= r["capacity"]
        and r["enh_bytes"] <= r.get("enh_capacity", 0)
        and r["charged_re"] <= raw["job"]["n_re"]
        for r in log
    )
    psnr = np.array(q["rgb_psnr_db"])
    held = np.array([r["outcome"].startswith("hold_") for r in log])
    longest = max(
        (len(list(g)) for hold, g in itertools.groupby(held) if hold), default=0
    )
    sent = sum(r["crc"] is not None for r in log)
    holds = {
        f"holds_{k}": sum(r["outcome"] == "hold_" + k for r in log)
        for k in ("phy_crc", "ref_reject", "src_overflow")
    }
    assert sum(holds.values()) == held.sum() and sent + holds["holds_src_overflow"] == n
    return dict(
        **{k: float(np.mean(v)) for k, v in q.items()},
        frames=n,
        **holds,
        packets=sent,
        holds_per_clip=int(held.sum()),
        hold_rate=float(held.mean()),
        p10_psnr_db=float(np.percentile(psnr, 10)),
        max_freeze_streak=longest,
        p_psnr_db=float(psnr[1:].mean()),
        p_hold_rate=float(held[1:].mean()),
        charged_re_mean=sum(r["charged_re"] for r in log) / n,
        final_bler=holds["holds_phy_crc"] / sent if sent else None,
    )


def verify_trace(raw, ch):
    from std_arms_r1 import OLLAR1

    ctrl = OLLAR1(offset=1.0 if ch[0].rho == 1 else 0.0)
    for c, r in zip(ch, raw["log"], strict=True):
        assert abs(c.shadow_db.mean() - r["shadow_db"]) < 1e-9
        assert ctrl.select(c, r["mode"]) == r["mcs"]
        assert phy.cap(r["mcs"], c.budget.sizes(r["mode"])[0]) == r["capacity"]
        if r["crc"] is not None:
            ctrl.update(r["first"] if r["mode"] == "first" else r["crc"])


def reuse():
    conv = ROOT / "eval_r1/conv_baselines"
    sha = {}
    for folder, names in [
        (conv, ["results_conv_r1.json", "run_suites.py", "std_arms_r1.py"]),
        (
            ROOT / "arena_r1",
            [
                "phy_r1.py",
                "codec_r1.py",
                "source_rd_r1.json",
                "dataset_r1.py",
                "mcs_cal_r1.json",
                "nr_ldpc.so",
            ],
        ),
    ]:
        for line in (folder / "SHA256SUMS").read_text().splitlines():
            digest, fn = line.split(maxsplit=1)
            if Path(fn).name in names:
                assert hashlib.sha256((folder / fn).read_bytes()).hexdigest() == digest
                sha[Path(fn).name] = digest
        assert set(names) <= sha.keys()
    for s, o in OLD.items():
        assert ds.SPECS[s] == old.SPECS[o]
        for n in old.names(o):
            assert ds.location(s, n).samefile(old.location(o, n))
    data = json.loads((conv / "results_conv_r1.json").read_text())
    assert data["complete"]
    rev = {o: s for s, o in OLD.items()}
    by_trace = {}
    for p in data["points"]:
        c = p["condition"]
        if c["arm"] not in ARM or p["suite"] not in ("C1", "C4"):
            continue
        s = rev[c["split"]]
        if c["regime"] not in {"xiph30": X, "davis30": D, "hd720": (*D, "AWGN_6dB")}[s]:
            continue
        for i, n in enumerate(p["clips"]):
            for l, z in enumerate(p["seeds"]):
                if z > 2:
                    continue
                j = job(s, n, c["arm"], c["regime"], z)
                assert dict(j, split=OLD[s]) == dict(c, name=n, seed_idx=z)
                k = p["job_ids"][i][l]
                assert k == key(dict(j, split=OLD[s]))
                published = {m: v[i][l] for m, v in p["per_clip_seed"].items()}
                by_trace.setdefault((s, n, c["regime"], z), []).append(
                    (k, j, published)
                )
    rows = []
    h = hashlib.sha256()
    for items in by_trace.values():
        ch = trace(items[0][1])
        for c in ch:
            h.update(c.key.to_bytes(8, "big"))
            h.update(c.h.tobytes())
        for k, j, pub in items:
            raw = json.loads(
                (ROOT / "runtime_r1/eval_conv/jobs" / (k + ".json")).read_text()
            )
            assert (
                raw["job"] == dict(j, split=OLD[j["split"]]) and raw["metrics"] == pub
            )
            verify_trace(raw, ch)
            m = metrics(raw)
            for f in m.keys() & pub.keys():
                assert m[f] == pub[f] or np.isclose(m[f], pub[f], rtol=0, atol=1e-10)
            rows.append(
                dict(
                    **j,
                    job_id=k,
                    origin="R1",
                    metrics={**m, **{f: pub[f] for f in m.keys() & pub.keys()}},
                )
            )
    assert len(rows) == 10 * (8 * 12 + 22) + 20 * 2 * 13 + 12 * 3 * 13
    dump(
        R / "reuse.json",
        dict(
            inputs_sha256=sha,
            trace_count=len(by_trace),
            channel_and_air_sha256=h.hexdigest(),
            rows=rows,
        ),
    )
    print(len(rows), "reused", len(by_trace), "traces")


def verify_group(group):
    ch = trace(group[0])
    records = []
    for j in group:
        raw = json.loads(path(j).read_text())
        assert raw["job"] == j
        verify_trace(raw, ch)
        records.append(dict(**j, job_id=key(j), origin="R2", metrics=metrics(raw)))
    return records


def export(workers=1):
    audit = json.loads((R / "reuse.json").read_text())
    rows = audit.pop("rows")
    jobs = [j for b in batches() for j in b]
    assert len(jobs) == 2380 and len({key(j) for j in jobs}) == 2380
    pending = [j for j in jobs if not path(j).exists()]
    if pending:
        raise RuntimeError(f"{len(pending)} pending jobs, first {pending[0]}")
    assert 1 <= workers <= 24
    by_trace = {}
    for j in jobs:
        by_trace.setdefault(
            (j["split"], j["name"], j["regime"], j["seed_idx"]), []
        ).append(j)
    assert len(by_trace) == 540
    with Pool(workers) as pool:
        for verified in pool.imap(verify_group, by_trace.values(), chunksize=1):
            rows.extend(verified)
    idx = {
        (j["split"], j["name"], j["arm"], j["regime"], j["seed_idx"]): j for j in rows
    }
    assert len(idx) == len(rows) == 4548
    points = []
    for s, regimes in [("xiph30", X), ("davis30", D), ("hd720", (*D, "AWGN_6dB"))]:
        names = ds.names(s)
        for regime in regimes:
            for a in ARM:
                seeds = list(range(1 if a == ARM[-1] else 3))
                group = [[idx[s, n, a, regime, i] for i in seeds] for n in names]
                values = {
                    f: [[j["metrics"][f] for j in clip] for clip in group]
                    for f in rows[0]["metrics"]
                }
                means = {}
                for f, arr in values.items():
                    v = [x for clip in arr for x in clip if x is not None]
                    means[f] = float(np.mean(v)) if v else None
                c = job(s, None, a, regime, 0)
                del c["name"], c["seed_idx"]
                points.append(
                    dict(
                        condition=c,
                        clips=names,
                        seeds=seeds,
                        job_ids=[[j["job_id"] for j in clip] for clip in group],
                        mean=means,
                        per_clip_seed=values,
                    )
                )
    assert len(points) == 65
    dump(
        HERE / "results_conv_r2.json",
        dict(
            complete=True,
            reuse=audit,
            arms=ARM,
            protocol="runs contains every clip-seed record. points is balanced within each arm (B6 seed 0, "
            "others 0-2). R1 and R2 use T equal to the clip length. Hold rate is a fraction. "
            "p_* excludes only t=0. P10 uses linear interpolation across displayed frame PSNR.",
            runs=rows,
            points=points,
        ),
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    cmds.add_parser("reuse")
    batch_cmd = cmds.add_parser("run")
    batch_cmd.add_argument("workers", type=int)
    batch_cmd.add_argument("codecs", nargs="+", choices=("x264", "x265", "vvenc"))
    cmds.add_parser("export").add_argument("workers", type=int, nargs="?", default=1)
    args = parser.parse_args()
    if args.command == "run":
        run(args.workers, args.codecs)
    elif args.command == "reuse":
        reuse()
    else:
        export(args.workers)
