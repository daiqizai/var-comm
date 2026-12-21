"""R1 source-only settings. No link, packet headers, loss or resizing."""

from conv_r2 import ROOT, R, HERE, NEW, ds, co, dump, measure
import numpy as np
from multiprocessing import Pool
import json, sys
from arena_r1.source_rd_audit import CONV, qps, bd
import subprocess, os, shlex

METHODS = [m for m in CONV if "ultrafast" not in m]
FIELDS = ("bpp", "psnr_rgb", "psnr_y", "psnr_yuv611", "ms_ssim", "lpips")


def tasks():
    return [(n, m, q) for m in reversed(METHODS) for n in NEW["xiph30"] for q in qps(m)]


def cache(t):
    return R / "rd" / ("%s_%s_%d.json" % t)


def run(t):
    if cache(t).exists():
        return
    name, m, qp = t
    codec, preset = CONV[m]
    src = ds.frames("xiph30", name)
    gop = ds.SPECS["xiph30"][1]
    rec, bits, wire = [], [], []
    for j in range(0, len(src), gop):
        packets = co.encode(
            np.stack(list(map(co.yuv, src[j : j + gop]))), codec, preset, gop, qp
        )
        wire.extend(8 * len(p) for p in packets)
        packets = [co.payload(p, codec) for p in packets]
        rec.append(co.i420_8(co.decode(packets, codec)))
        bits.extend(8 * len(p) for p in packets)
    yuv = np.concatenate(rec)
    values = measure(src, np.stack(list(map(co.rgb, yuv))), yuv)
    row = dict(
        suite="xiph30",
        name=name,
        method=m,
        qp=qp,
        gop=gop,
        bpp=sum(bits) / (src.size // 3),
        frame_bits=bits,
        annexb_bits=wire,
        origin="R2",
    )
    for f, v in zip(
        FIELDS[1:], ("rgb_psnr_db", "y_psnr_db", "yuv_psnr_db", "ms_ssim", "lpips_alex")
    ):
        row[f] = float(np.mean(values[v]))
    dump(cache(t), row)
    print(t, flush=True)


def export():
    v = json.loads((ROOT / "arena_r1/source_rd_r1.json").read_text())
    assert v["vvenc"] == "1.14.0" and v["vvenc"] in subprocess.check_output(
        [os.environ["VV"], "--version"], text=True
    )
    assert co.av.__version__ == v["pyav"]
    rows = [
        dict(r, suite="xiph30" if r["suite"] == "xiph120" else r["suite"], origin="R1")
        for r in v["clips"]
        if r["method"] in METHODS
    ] + [json.loads(cache(t).read_text()) for t in tasks()]
    assert len(rows) == 1512
    for r in rows:
        size = 1280 * 720 if r["suite"] == "hd720" else 256**2
        assert len(r["frame_bits"]) == ds.SPECS[r["suite"]][0]
        assert (
            abs(sum(r["frame_bits"]) / size / len(r["frame_bits"]) - r["bpp"]) < 1e-10
        )
        opt = co.options(*CONV[r["method"]], r["gop"], r["qp"])
        if r["method"].startswith("VVC"):
            size = "1280x720" if r["suite"] == "hd720" else "256x256"
            opt = shlex.join(
                [
                    "vvencFFapp",
                    *opt,
                    "-s",
                    size,
                    "-f",
                    str(r["gop"]),
                    "-i",
                    "-",
                    "-b",
                    "/proc/self/fd/{fd}",
                ]
            )
        assert (
            opt
            == v["encoder_options"]["xiph120" if r["suite"] == "xiph30" else "hd720"][
                r["method"]
            ][str(r["qp"])]
        )
    curves = {}
    comparisons = {}
    for s in ["xiph30", "hd720"]:
        curves[s] = {}
        for m in METHODS:
            curve = []
            for q in qps(m):
                group = [
                    r for r in rows if (r["suite"], r["method"], r["qp"]) == (s, m, q)
                ]
                assert sorted(r["name"] for r in group) == sorted(ds.names(s))
                curve.append(
                    dict(
                        qp=q,
                        **{f: float(np.mean([r[f] for r in group])) for f in FIELDS},
                    )
                )
            curves[s][m] = curve
        comparisons[s] = {
            m: bd(curves[s][m], curves[s]["x265_medium_zl"], "psnr_rgb")
            for m in METHODS
        }
    meta = dict(
        pyav=v["pyav"],
        vvenc=v["vvenc"],
        rate=v["rate"],
        qps=list(qps(METHODS[0])),
        scoring="RGB8, Y and 6:1:1 YUV frame-mean PSNR, RGB MS-SSIM and AlexNet LPIPS. Equal clip means.",
    )
    dump(
        HERE / "source_rd_xiph30.json",
        dict(
            **meta,
            clips=[r for r in rows if r["suite"] == "xiph30"],
            curves=curves["xiph30"],
        ),
    )
    dump(
        HERE / "source_rd_conv_r2.json",
        dict(**meta, clips=rows, curves=curves, bd_vs_x265_medium_rgb=comparisons),
    )


if __name__ == "__main__":
    n = int(sys.argv[1])
    assert 0 <= n <= 24
    if n:
        with Pool(n) as pool:
            pool.map(run, tasks(), chunksize=1)
    export()
