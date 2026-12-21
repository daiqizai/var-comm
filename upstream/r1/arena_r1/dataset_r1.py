"""Split-restricted access to the frozen RGB corpora."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_DEFAULT_REF = HERE.parent / "ref"
if not (_DEFAULT_REF / "data/davis.json").exists():
    _DEFAULT_REF = Path(os.environ.get("REF", str(_DEFAULT_REF)))
REF = Path(os.environ.get("REF", str(_DEFAULT_REF))) / "data"
if not (REF / "davis.json").exists() and (HERE.parent / "ref/data/davis.json").exists():
    REF = HERE.parent / "ref/data"
T, GOP = 120, 30
XIPH = "foreman bus city coastguard harbour mobile soccer crew football hall_monitor".split()


def dump(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sha(x):
    return hashlib.sha256(x).hexdigest()


EXTRA = "vidyo1_720p_60fps vidyo3_720p_60fps vidyo4_720p_60fps 720p50_shields_ter".split()
HD = [
    "FourPeople_1280x720_60",
    "KristenAndSara_1280x720_60",
    "old_town_cross_420_720p50",
    "park_joy_420_720p50",
    "Johnny_1280x720_60",
    "ducks_take_off_420_720p50",
    "in_to_tree_420_720p50",
    "720p50_mobcal_ter",
    *EXTRA,
]
SPECS = dict(fit=(14, 14), cal=(14, 14), xiph120=(120, 30), davis_test=(14, 14), hd720=(48, 24))


def select(src, split, count):
    seqs = json.loads((REF / (src + ".json")).read_text())["sequences"]
    rows = [r["name"] for r in seqs if r["split"] == split][:count]
    assert len(rows) == count
    return rows


EXT = select("davisdev", "external", 10)
SETS = dict(
    fit=select("davis", "fit", 35),
    cal=select("davis", "cal", 10),
    davis_test=select("davis", "test", 10) + EXT,
    xiph120=XIPH,
    hd720=HD,
)
DAVIS = SETS["fit"] + SETS["cal"] + SETS["davis_test"]
assert len(set(DAVIS)) == 65  # DAVIS and Xiph each have a different clip named bus


def names(split):
    return SETS[split].copy()


def frames(split, name):
    if name not in names(split):
        raise ValueError((split, name))
    T, _ = SPECS[split]
    if split == "hd720":
        a = np.load(location(split, name), mmap_mode="r")[:T]
        assert a.shape == (T, 720, 1280, 3)
    else:
        with np.load(location(split, name)) as f:
            a = f["frames"]
        assert a.shape == (T, 256, 256, 3), a.shape
    assert a.dtype == np.uint8
    return a


def load(split):
    for n in names(split):
        yield n, frames(split, n)


def location(split, name):
    if name not in SETS[split]:
        raise ValueError((split, name))
    if split == "hd720":
        return (HERE / "data/hd720_extra" if name in EXTRA else REF / split) / (name + ".npy")
    return (
        HERE / "data/xiph120" if split == "xiph120" else REF / ("davisdev" if name in EXT else "davis")
    ) / (name + ".npz")


def prepare():
    import shutil
    import subprocess

    import av

    hd = {}
    manifest = HERE / "data/hd720_manifest.json"
    previous = json.loads(manifest.read_text()) if manifest.exists() else {}
    (HERE / "data/xiph120").mkdir(exist_ok=True)
    (HERE / "data/hd720_extra").mkdir(exist_ok=True)
    for name in HD:
        dest = location("hd720", name)
        if name in EXTRA:
            url = "https://media.xiph.org/video/derf/y4m/" + name + ".y4m"
            raw = Path(os.environ["RT"]) / (name + ".y4m")
            total = 66365200
            if not raw.exists() or raw.stat().st_size != total:
                with raw.open("wb") as dst:
                    for start in range(0, total, 4_000_000):
                        end = min(total, start + 4_000_000) - 1
                        chunk = subprocess.check_output(
                            [
                                "curl",
                                "-kfLsS",
                                "--retry",
                                "4",
                                "--retry-all-errors",
                                "--proxy",
                                "http://127.0.0.1:21946",
                                "-r",
                                f"{start}-{end}",
                                url,
                            ]
                        )
                        if len(chunk) != end - start + 1:
                            raise ValueError("invalid range")
                        dst.write(chunk)
            assert raw.stat().st_size == total
            if name in previous:
                assert sha(raw.read_bytes()) == previous[name]["prefix_sha256"]
            with raw.open("rb") as f:
                header = f.readline().decode().strip()
                assert "W1280 H720" in header
            with av.open(str(raw)) as video:
                stream = video.decode(video=0)
                a = np.stack([next(stream).to_ndarray(format="rgb24") for _ in range(48)])
            assert a.shape == (48, 720, 1280, 3)
            tmp = dest.with_suffix(".tmp.npy")
            np.save(tmp, a)
            if name in previous:
                assert sha(tmp.read_bytes()) == previous[name]["decoded_sha256"]
            tmp.replace(dest)
            meta = dict(
                range_bytes=total,
                source=url,
                y4m_header=header,
                frame_count=48,
                prefix_sha256=sha(raw.read_bytes()),
                decoded_sha256=sha(dest.read_bytes()),
            )
        else:
            meta = json.loads(dest.with_suffix(".json").read_text())
            assert sha(dest.read_bytes()) == meta["decoded_sha256"]
        hd[name] = meta
    dump(HERE / "data/hd720_manifest.json", hd)
    sums = {
        f.split("/")[-1]: h
        for h, f in (
            line.split(maxsplit=1)
            for line in (Path(os.environ["OLD"]) / "SHA256SUMS").read_text().splitlines()
            if "data/xiph120/" in line
        )
    }
    checks = {}
    for split, seqs in SETS.items():
        for name in seqs:
            path = location(split, name)
            if split == "xiph120" and not path.exists():
                shutil.copyfile(Path(os.environ["OLD"]) / "data/xiph120" / path.name, path)
            digest = sha(path.read_bytes())
            if split == "xiph120":
                assert sums[path.name] == digest
            checks[split + "/" + name] = digest
    stored = HERE / "data/checksums.json"
    if stored.exists():
        assert json.loads(stored.read_text()) == checks
    dump(stored, checks)


if __name__ == "__main__":
    prepare()
