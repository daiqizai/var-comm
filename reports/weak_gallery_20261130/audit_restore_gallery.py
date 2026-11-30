"""Verify downloaded 8-bit images and their full-precision authoritative event records."""
import csv
from collections import Counter
import hashlib
import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "restore_all"
OLD = ROOT.parent / "weak_matched_20261130/physical"


def read_csv(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    cfg = json.loads((ROOT / "gallery_protocol.json").read_text())
    assert json.loads((OUT / "worker_wait.json").read_text())["actual_wait"] == 0
    assert sha(OLD / "events.csv") == cfg["original"]["physical/events.csv"]
    ref = {(int(r["group"]), int(r["draw"]), r["condition"], r["arm"], int(r["user"])): r
           for r in read_csv(OLD / "events.csv") if r["mask"] == "15"}
    records = read_csv(OUT / "manifest.csv")
    assert len(records) == 192
    images = {}
    seen = set()
    slots = Counter()
    for r in records:
        group, draw, slot = (int(r[k]) for k in ("group", "draw", "user"))
        key = group, draw, r["condition"], r["arm"], slot
        assert key not in seen
        seen.add(key)
        old = ref[key]
        assert r["source_id"] == old["source_id"] and old["weakest"] == "1"
        assert all(float(r[k]) == float(old[k]) for k in ("psnr", "dists", "assigned_db", "delivered"))
        assert r["source_id"] == f"common500/{4*group+slot:04d}"
        for kind, checksum in (("source","source_png_sha256"), ("path","png_sha256")):
            path = OUT / r[kind]
            assert OUT in path.resolve().parents and path.is_file() and not path.is_symlink()
            if path not in images:
                with Image.open(path) as im:
                    assert im.mode == "RGB" and im.size == (256, 256)
                    arr = b"".join(channel.tobytes() for channel in im.split())
                    images[path] = sha(path), hashlib.sha256(arr).hexdigest(), im.getextrema()
            checksum_png, checksum_chw, extrema = images[path]
            assert checksum_png == r[checksum]
            if kind == "source":
                assert checksum_chw == r["source_chw_uint8_sha256"]
            elif r["delivered"] == "0":
                assert extrema == ((128,128),)*3
        if r["condition"] == "edge" and r["arm"] == "semsic_native":
            slots[slot] += 1
    expected = {(g, d, c, a) for g in range(24) for d in (1001,2002)
                for c in cfg["conditions"] for a in cfg["arms"]}
    assert {(g,d,c,a) for g,d,c,a,s in seen} == expected
    assert dict(slots) == dict.fromkeys(range(4),12)
    assert len(images) == 240
    summary = dict(downloaded_regular_pngs=len(images), verified_source_pixel_identities=48,
                   unique_quartets=24, distinct_channel_draws=2, slots_on_each_weakest_stream=dict(slots),
                   records_in_original_event_csv=len(records), missing_or_unexpected_keys=0,
                   verified_gray_displays=sum(r["delivered"] == "0" for r in records),
                   manifest_sha256=sha(OUT / "manifest.csv"), archived_event_csv_sha256=sha(OLD / "events.csv"))
    report = ROOT / "display_integrity.json"
    body = json.dumps(summary,indent=2) + "\n"
    if report.exists():
        assert report.read_text() == body
    else:
        report.write_text(body)
    print(body)


if __name__ == "__main__":
    main()
