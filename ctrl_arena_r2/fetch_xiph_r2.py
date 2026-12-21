"""Bounded Derf CIF downloads, matching arena_v2/fetch_xiph120.py."""
import io
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

EXTRA = """akiyo bowing bridge_close bridge_far container deadline flower highway husky ice
mad900 mother_daughter news pamphlet paris sign_irene silent students tempete waterfall""".split()
URL = "https://media.xiph.org/video/derf/y4m/"
OUT = Path(__file__).resolve().parent / "data/xiph30"


def download(name):
    import av
    dest = OUT / (name + ".npz")
    if dest.exists():
        return
    url = URL + name + "_cif.y4m"
    cache = OUT.parents[1] / "runtime/download"
    cache.mkdir(parents=True,exist_ok=True)
    def read(start, end):
        chunk = cache / f"{name}.{start}"
        if chunk.exists() and chunk.stat().st_size == end-start+1:
            return chunk.read_bytes()
        tmp = chunk.with_suffix(chunk.suffix+".part")
        cmd = [
            "curl", "-fsSL", "--retry", "6", "--retry-all-errors", "--max-time", "35",
            "-A", "Research-Video/1", "-r", f"{start}-{end}", "-o", str(tmp), url
        ]
        proxy = os.getenv("S2_HTTP_PROXY") or os.getenv("https_proxy") or os.getenv("HTTPS_PROXY")
        if proxy:
            cmd[1:1] = ["--proxy", proxy, "--noproxy", ""]
        subprocess.run(cmd, check=True)
        buf = tmp.read_bytes()
        if len(buf) != end - start + 1:
            raise ValueError((name, len(buf)))
        tmp.replace(chunk)
        return buf
    raw = b''.join(read(i,min(i+999999,19500000)) for i in range(0,19500001,1000000))
    assert raw.startswith(b'YUV4MPEG2 W352 H288')
    with av.open(io.BytesIO(raw), format='yuv4mpegpipe') as video:
        stream = video.decode(video=0)
        rgb = np.stack([next(stream).to_ndarray(format='rgb24')[16:272,48:304] for _ in range(120)])
    assert rgb.shape == (120,256,256,3) and rgb.dtype == np.uint8
    tmp = dest.with_suffix('.tmp.npz')
    np.savez(tmp, frames=rgb, source_checksum=[sha256(raw).hexdigest()])
    tmp.replace(dest)
    print(name, flush=True)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(10) as pool:
        list(pool.map(download, EXTRA))
