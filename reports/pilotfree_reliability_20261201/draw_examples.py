"""Build lossless visual comparisons from the three preselected source IDs.

Render complete 256x256 source and receiver RGB images without enlargement,
sharpening, cropping or aesthetic transformations. Below each reconstruction
print PSNR and DISTS from the corresponding native scientific output.
"""
import argparse
import csv
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parent
ARMS = ("blind", "oracle", "estimated", "pilot4")
TITLES = ("源图", "盲接收", "真实分块可靠度", "估计分块可靠度", "导频对照")
SIZE = 256
MARGIN = 28
STEP_X = 277
STEP_Y = 306
TOP = 127
W = MARGIN * 2 + (len(TITLES) - 1) * STEP_X + SIZE
H = TOP + 3 * STEP_Y + 50


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rgb(base, relative):
    location = (base / relative).resolve(strict=True)
    if base.resolve() not in location.parents:
        raise ValueError(f"Display image outside source directory: {relative}")
    with Image.open(location) as image:
        if image.format != "PNG" or image.size != (SIZE, SIZE):
            raise ValueError(f"Unexpected output format or size: {relative}")
        return image.convert("RGB")


@lru_cache(maxsize=24)
def face(path, size):
    return ImageFont.truetype(str(path), size)


def draw(events_file, manifest_file, out, source_ids, conditions, first_draw, regular, bold,
         identity_file=None):
    manifest = rows(manifest_file)
    ref_rows = rows(events_file)
    def key(row):
        return (float(row["snr_db"]), row["source_id"], int(row["repeat"]), row["arm"])
    ref = {key(r): r for r in ref_rows}
    if len(ref_rows) != len(ref):
        raise ValueError("Duplicate native scores")
    images = {key(r): r for r in manifest}
    if len(images) != len(manifest):
        raise ValueError("Duplicate display manifest entry")
    expected_source_pixels = {}
    if identity_file is not None:
        registered = json.loads(identity_file.read_text(encoding="utf-8-sig"))
        if len(registered) < 3:
            raise ValueError("Independent canonical source manifest is incomplete")
        expected_source_pixels = dict(zip(source_ids, [r["chw_u8_sha256"] for r in registered[:3]]))
    out.mkdir(exist_ok=True, parents=True)
    qa = {}
    for condition in conditions:
        canvas = Image.new("RGB", (W, H), "white")
        painter = ImageDraw.Draw(canvas)
        dark, muted, accent = "#162F3A", "#50626B", "#176C60"
        positions = [MARGIN + STEP_X*i for i in range(len(TITLES))]
        tiles = []
        def text(x, y, label, size, color=dark, anchor="ls", is_bold=False):
            f = face(bold if is_bold else regular, size)
            bbox = painter.textbbox((x, y), label, font=f, anchor=anchor)
            if min(bbox[:2]) < 0 or bbox[2] > W or bbox[3] > H:
                raise ValueError(f"Text outside page: {label}")
            painter.text((x, y), label, font=f, anchor=anchor, fill=color)
        text(MARGIN, 43, f"{condition:g} dB 下的单用户图像重建", 29, is_bold=True)
        text(MARGIN, 74, "按测试清单展示前三个源的第一次信道实现。每行是同一源图，指标在显示量化前计算。", 18, color=muted)
        for x, title in zip(positions, TITLES):
            text(x + SIZE/2, 111, title, 21, anchor="ms", is_bold=True)
        painter.line((MARGIN, 117, W - MARGIN, 117), fill="#BED1CF", width=2)
        for i, source in enumerate(source_ids):
            y = TOP + i * STEP_Y
            source_im = None
            for col, arm in enumerate(ARMS, start=1):
                k = (condition, source, first_draw, arm)
                mr, native = images[k], ref[k]
                for metric in ("psnr", "dists"):
                    if abs(float(mr[metric]) - float(native[metric])) > 5e-5:
                        raise ValueError(f"Metric mismatch: {k} {metric}")
                original = rgb(manifest_file.parent, mr["source"])
                if source_im is None:
                    source_im = original
                elif source_im.tobytes() != original.tobytes():
                    raise ValueError(f"Different source pixels: {k}")
                image = rgb(manifest_file.parent, mr["path"])
                x = positions[col]
                canvas.paste(image, (x, y))
                tiles.append((x, y, image))
                label = f"{float(native['psnr']):.2f} dB  /  {float(native['dists']):.3f}"
                text(x+SIZE/2, y+SIZE+27, label, 18, anchor="ms")
            canvas.paste(source_im, (positions[0], y))
            tiles.append((positions[0], y, source_im))
            if source in expected_source_pixels:
                chw = np.asarray(source_im, dtype=np.uint8).transpose(2, 0, 1)
                if hashlib.sha256(chw.tobytes()).hexdigest() != expected_source_pixels[source]:
                    raise ValueError(f"Source pixels disagree with canonical test order at position {i+1}")
            display_id = source
            if painter.textlength(display_id, font=face(bold, 18)) > SIZE:
                display_id = f"测试清单第 {i+1} 张"
            text(positions[0], y+SIZE+27, display_id, 18, color=accent, is_bold=True)
        painter.line((MARGIN, H-53, W-MARGIN, H-53), fill="#D2DDDF", width=1)
        text(MARGIN, H-20, "图下依次为 PSNR（越高越好）和 DISTS（越低越好）。真实分块可靠度仅在诊断组提供。", 18, color=muted)
        path = out / f"reconstructions_{condition:g}db.png"
        canvas.save(path, optimize=True)
        with Image.open(path) as reopened:
            for x, y, im in tiles:
                if reopened.crop((x, y, x+SIZE, y+SIZE)).tobytes() != im.tobytes():
                    raise ValueError(f"Altered image pixels in {path.name}")
        qa[path.name] = dict(sha256=checksum(path), compared_original_size_tiles=len(tiles),
                             verified_native_metric_pairs=3*len(ARMS), source_ids=source_ids, draw=first_draw)
    (out/"examples_qa.json").write_text(json.dumps(dict(events_sha256=checksum(events_file),
        manifest_sha256=checksum(manifest_file), checked_source_chw_u8=expected_source_pixels,
        canonical_manifest_sha256=checksum(identity_file) if identity_file else None,
        pages=qa), indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, default=HERE/"result/events.csv")
    parser.add_argument("--manifest", type=Path, default=HERE/"result/examples_manifest.csv")
    parser.add_argument("--output", type=Path, default=HERE/"figures")
    parser.add_argument("--source-ids", nargs=3, required=True)
    parser.add_argument("--source-identity", type=Path,
                        help="Independent ordered original manifest with source CHW uint8 SHA256")
    parser.add_argument("--conditions", nargs="+", type=float, default=[4, 10])
    parser.add_argument("--first-draw", type=int, default=0)
    root = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    parser.add_argument("--regular", type=Path, default=root/"Deng.ttf")
    parser.add_argument("--bold", type=Path, default=root/"Dengb.ttf")
    args = parser.parse_args()
    if len(set(args.source_ids)) != 3:
        parser.error("Require three distinct source IDs")
    draw(args.events, args.manifest, args.output, args.source_ids, args.conditions, args.first_draw,
         args.regular, args.bold, args.source_identity)


if __name__ == "__main__":
    main()
