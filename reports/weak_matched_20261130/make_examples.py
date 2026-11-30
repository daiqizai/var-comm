"""Show the registered weak slot in group zero on each channel draw, pixel for pixel."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parent
ARMS = (
    ("semsic_native", "SemSIC"),
    ("pnoma_matched", "PNOMA"),
    ("pnoma_overlap", "PNOMA · overlap filter"),
)
DRAWS = (1001, 2002)
SIZE = 256
GAP = 14
MARGIN = 24


def font(size, bold=False):
    names = ("DejaVuSans-Bold.ttf", "arialbd.ttf") if bold else ("DejaVuSans.ttf", "arial.ttf")
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def load_rgb(path):
    with Image.open(path) as original:
        assert original.mode == "RGB" and original.size == (SIZE, SIZE), path
        return original.copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", type=Path, default=HERE / "physical")
    parser.add_argument("--sources", type=Path, default=HERE.parents[1] /
                        "reports/inband_followup_20261129/access/common500.json")
    parser.add_argument("--out", type=Path, default=HERE / "weak_user_examples.png")
    args = parser.parse_args()
    ids = json.loads(args.sources.read_text(encoding="utf-8"))
    with (args.physical / "examples_manifest.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    table = {}
    for row in rows:
        if row["arm"] not in dict(ARMS):
            continue
        draw = int(row["draw"])
        key = draw, row["arm"]
        assert key not in table and draw in DRAWS and int(row["group"]) == 0
        if "condition" in row:
            assert row["condition"] == "edge"
        if "mask" in row:
            assert int(row["mask"]) == 15
        table[key] = row
    assert len(table) == len(DRAWS) * len(ARMS)
    with (args.physical / "events.csv").open(encoding="utf-8", newline="") as file:
        scored = [row for row in csv.DictReader(file) if row["condition"] == "edge"
                  and int(row["group"]) == 0 and int(row["mask"]) == 15 and int(row["weakest"]) == 1]
    assert len(scored) == len(table)
    for event in scored:
        selected = table[int(event["draw"]), event["arm"]]
        for field in ("user", "source_id", "delivered", "psnr", "dists"):
            assert selected[field] == event[field], (event, field)
    width = 2 * MARGIN + 4 * SIZE + 3 * GAP
    canvas = Image.new("RGB", (width, 772), "white")
    pen = ImageDraw.Draw(canvas)
    ink = "#202733"
    secondary = "#465266"
    pen.text((MARGIN, 15), "Weak-user reconstruction", font=font(25, True), fill=ink)
    pen.text((MARGIN, 49), "Four simultaneous users · two receive antennas · weakest link −15 dB",
             font=font(17), fill=secondary)
    for col, title in enumerate(["Source"] + [label for _, label in ARMS]):
        x = MARGIN + col * (SIZE + GAP)
        pen.text((x, 84), title, font=font(17, True), fill=ink)
    tiles = []
    for i, draw in enumerate(DRAWS):
        top = 116 + 312 * i
        weakest = (3 + draw) % 4
        source_id = ids["ids"][weakest]
        source = load_rgb(args.physical / "examples" / str(draw) / "source.png")
        source_pixels = np.asarray(source)
        assert hashlib.sha256(source_pixels.transpose(2, 0, 1).tobytes()).hexdigest() == ids["pixels"][weakest]
        canvas.paste(source, (MARGIN, top))
        tiles.append((MARGIN, top, source))
        pen.text((MARGIN, top + SIZE + 5), source_id, font=font(15, True), fill=ink)
        pen.text((MARGIN, top + SIZE + 25), f"Draw {draw} · slot {weakest}", font=font(14), fill=secondary)
        for col, (arm, _) in enumerate(ARMS, 1):
            row = table[draw, arm]
            assert row["source_id"] == source_id and int(row["user"]) == weakest
            path = args.physical / row["path"]
            output = load_rgb(path)
            x = MARGIN + col * (SIZE + GAP)
            canvas.paste(output, (x, top))
            tiles.append((x, top, output))
            image = np.asarray(output)
            psnr, dists = float(row["psnr"]), float(row["dists"])
            assert math.isfinite(psnr) and math.isfinite(dists)
            display_rmse = np.mean(((source_pixels.astype(float) - image) / 255) ** 2) ** .5
            # RGB PNGs round the scored floating-point image to the nearest byte.
            assert abs(display_rmse - 10 ** (-psnr / 20)) <= .5 / 255 + 2e-6, row
            flag = str(row["delivered"]).lower()
            assert flag in ("0", "1", "false", "true")
            received = flag in ("1", "true")
            if not received:
                assert (image == 128).all(), row
            pen.text((x, top + SIZE + 5), f"{psnr:.2f} dB  /  {dists:.3f}",
                     font=font(15, True), fill=ink)
            pen.text((x, top + SIZE + 25), "Delivered" if received else "Missed",
                     font=font(14), fill=secondary)
    pen.text((MARGIN, 742), "Scores show PSNR ↑ / DISTS ↓ for the displayed event. A miss returns a fixed gray image.",
             font=font(15), fill=secondary)
    canvas.save(args.out)
    with Image.open(args.out) as saved:
        for x, y, tile in tiles:
            assert saved.crop((x, y, x + SIZE, y + SIZE)).tobytes() == tile.tobytes()
    print(f"{len(tiles)} exact native RGB tiles in {args.out}")


if __name__ == "__main__":
    main()
