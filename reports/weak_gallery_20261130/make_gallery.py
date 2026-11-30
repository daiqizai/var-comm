"""Draw the registered weak-user images and verify the displayed pixels."""

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pypdf import PdfReader
from reportlab import rl_config
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas


HERE = Path(__file__).resolve().parent
TILE = 256
XS = (35, 315, 585, 875, 1145)
WIDTH, HEIGHT = 1436, 1420
FIRST_ROW, ROW_STEP = 162, 303
EVENT_KEYS = [(group, draw) for group in range(24) for draw in (1001, 2002)]
PAGE_COUNT = len(EVENT_KEYS) // 4
INK, MUTED = "#1B2934", "#495B67"
EDGE, SPREAD = "#3F526A", "#276B6B"
RULE, RED = "#CFD8DC", "#983A2A"
ARMS = ("semsic_native", "pnoma_matched")
CONDITIONS = {"edge": -15.0, "spread14": 4.0}
ORDER = [(condition, arm) for condition in CONDITIONS for arm in ARMS]


@lru_cache(maxsize=32)
def raster_font(path, size):
    return ImageFont.truetype(str(path), size=size)


def read_manifest(data_dir):
    with (data_dir / "manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    groups = defaultdict(dict)
    for row in rows:
        group = int(row["group"]), int(row["draw"])
        key = row["condition"], row["arm"]
        if key not in ORDER or key in groups[group]:
            raise ValueError(f"Unexpected or duplicated event {group}, {key}")
        if float(row["assigned_db"]) != CONDITIONS[key[0]]:
            raise ValueError(f"Incorrect assigned level in {row}")
        if row["delivered"] not in {"0", "1", "False", "True", "false", "true"}:
            raise ValueError(f"Invalid delivery flag {row['delivered']}")
        if not all(math.isfinite(float(row[k])) for k in ("psnr", "dists")):
            raise ValueError(f"Invalid quality metric in {row}")
        groups[group][key] = row
    if set(groups) != set(EVENT_KEYS) or len(rows) != len(EVENT_KEYS) * 4:
        raise ValueError("Expected 24 groups, two draws per group, and 192 reconstructions")
    source_ids = set()
    slots = defaultdict(int)
    for group, events in groups.items():
        if set(events) != set(ORDER):
            raise ValueError(f"Group {group} has incomplete conditions")
        identity = {(r["draw"], r["user"], r["source_id"]) for r in events.values()}
        if len(identity) != 1:
            raise ValueError(f"Group {group} has more than one source event")
        draw, user, source_id = identity.pop()
        if int(draw) != group[1]:
            raise ValueError(f"Group {group} has wrong draw {draw}")
        source_ids.add(source_id)
        slots[int(user)] += 1
        source_digests = {pixels(read_image(data_dir, r["source"])) for r in events.values()}
        if len(source_digests) != 1:
            raise ValueError(f"Source pixels differ across conditions for group {group}")
    if len(source_ids) != len(groups):
        raise ValueError("Source IDs are not unique")
    if dict(slots) != {0: 12, 1: 12, 2: 12, 3: 12}:
        raise ValueError(f"Unexpected user-slot distribution: {slots}")
    return groups


def read_image(root, relative):
    with Image.open(root / relative) as opened:
        if opened.size != (TILE, TILE) or opened.format != "PNG":
            raise ValueError(f"Expected 256-pixel square PNG at {relative}")
        return opened.convert("RGB")


def pixels(im):
    return hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()


class Page:
    def __init__(self, pdf, fonts):
        self.pdf = pdf
        self.fonts = fonts
        self.sheet = Image.new("RGB", (WIDTH, HEIGHT), "white")
        self.draw = ImageDraw.Draw(self.sheet)
        self.pdf.scale(0.5, 0.5)
        self.tiles = []
        self.label_boxes = []

    def label(self, x, baseline, string, size, *, bold=False, color=INK, align="left"):
        face = "GalleryBold" if bold else "GalleryRegular"
        font = raster_font(self.fonts[face], size)
        anchor = {"left": "ls", "center": "ms", "right": "rs"}[align]
        box = self.draw.textbbox((x, baseline), string, font=font, anchor=anchor)
        if box[0] < 0 or box[1] < 0 or box[2] >= WIDTH or box[3] >= HEIGHT:
            raise ValueError(f"Text leaves page: {string} {box}")
        unsupported = [ch for ch in string if ord(ch) not in pdfmetrics.getFont(face).face.charToGlyph]
        if unsupported:
            raise ValueError(f"Font missing glyphs {unsupported}")
        self.label_boxes.append((string, box))
        self.draw.text((x, baseline), string, font=font, fill=color, anchor=anchor)
        self.pdf.setFillColor(HexColor(color))
        self.pdf.setFont(face, size)
        painter = {"left": self.pdf.drawString, "center": self.pdf.drawCentredString,
                   "right": self.pdf.drawRightString}[align]
        painter(x, HEIGHT - baseline, string)

    def rule(self, x1, x2, y, color=RULE, thickness=1):
        self.draw.line((x1, y, x2, y), fill=color, width=thickness)
        self.pdf.setStrokeColor(HexColor(color))
        self.pdf.setLineWidth(thickness)
        self.pdf.line(x1, HEIGHT - y, x2, HEIGHT - y)

    def photo(self, image, x, top):
        self.sheet.paste(image, (x, top))
        self.pdf.drawImage(ImageReader(image), x, HEIGHT - top - TILE, TILE, TILE)
        self.tiles.append((x, top, image))


def make_page(pdf, fonts, groups, data_dir, page_num, out):
    page = Page(pdf, fonts)
    page.label(35, 49, "随机接入中的弱用户重建", 35, bold=True)
    page.label(1401, 46, f"{page_num:02d} / {PAGE_COUNT:02d}", 23, align="right", color=MUTED)
    page.label(35, 82, "四个用户同帧发送，两根天线接收。左组分配水平为 −6、−9、−12、−15 dB，右组为 +18、+13、+8、+4 dB。每行显示最弱用户。", 20, color=MUTED)
    page.label((XS[1] + XS[2] + TILE) / 2, 111, "弱用户 −15 dB", 22, bold=True, color=EDGE, align="center")
    page.label((XS[3] + XS[4] + TILE) / 2, 111, "弱用户 +4 dB", 22, bold=True, color=SPREAD, align="center")
    page.rule(XS[1], XS[2] + TILE, 120, color=EDGE, thickness=2)
    page.rule(XS[3], XS[4] + TILE, 120, color=SPREAD, thickness=2)
    for x, label in zip(XS, ["源图", "SemSIC", "PNOMA", "SemSIC", "PNOMA"]):
        page.label(x + TILE / 2, 149, label, 22, bold=True, align="center")
    for row_idx in range(4):
        group = EVENT_KEYS[(page_num - 1) * 4 + row_idx]
        events = groups[group]
        first = events[ORDER[0]]
        y = FIRST_ROW + ROW_STEP * row_idx
        page.photo(read_image(data_dir, first["source"]), XS[0], y)
        page.label(XS[0], y + TILE + 24, first["source_id"], 20, bold=True)
        page.label(XS[0] + TILE, y + TILE + 24, f"用户 {int(first['user']) + 1}", 17, color=MUTED, align="right")
        for x, key in zip(XS[1:], ORDER):
            row = events[key]
            im = read_image(data_dir, row["path"])
            missed = row["delivered"].lower() in {"0", "false"}
            if missed:
                extrema = im.getextrema()
                if len(set(extrema)) != 1 or extrema[0][0] != extrema[0][1] or extrema[0][0] not in {127, 128}:
                    raise ValueError(f"Missed event is not a fixed gray image: {row['path']}")
            page.photo(im, x, y)
            scores = f"{float(row['psnr']):.2f} dB   /   {float(row['dists']):.3f}"
            page.label(x, y + TILE + 24, scores, 20)
            if missed:
                page.label(x + TILE, y + TILE + 24, "漏检", 19, bold=True, color=RED, align="right")
    page.rule(XS[0], XS[-1] + TILE, 1364)
    page.label(XS[0], 1395, "图下指标为 PSNR（越高越好）与 DISTS（越低越好）。漏检按固定灰图评分。PNOMA 使用相同帧长和功率的本地适配。", 19, color=MUTED)
    tile_boxes = [(f"tile {x} {y}", (x, y, x + TILE, y + TILE)) for x, y, _ in page.tiles]
    for i, (label, box) in enumerate(page.label_boxes):
        for other, other_box in page.label_boxes[i + 1:] + tile_boxes:
            if max(box[0], other_box[0]) < min(box[2], other_box[2]) and max(box[1], other_box[1]) < min(box[3], other_box[3]):
                raise ValueError(f"Overlapping display elements: {label!r} and {other!r}")
    path = out / "plates" / f"page_{page_num:02d}.png"
    page.sheet.save(path, optimize=True)
    with Image.open(path) as reopened:
        for x, y, expected in page.tiles:
            if pixels(reopened.crop((x, y, x + TILE, y + TILE))) != pixels(expected):
                raise ValueError(f"PNG tile differs from original at {path.name}, {x}, {y}")
    pdf.showPage()
    return page.tiles


def verify_pdf(path, tiles_by_page, keep_renders=None):
    reader = PdfReader(path)
    if len(reader.pages) != PAGE_COUNT:
        raise ValueError(f"Expected {PAGE_COUNT} PDF pages")
    poppler = shutil.which("pdftocairo")
    if not poppler:
        raise RuntimeError("Install Poppler pdftocairo to validate the PDF")
    report = []
    with tempfile.TemporaryDirectory() as tmp:
        render_dir = Path(tmp)
        subprocess.run([poppler, "-r", "144", "-png", str(path), str(render_dir / "page")], check=True)
        if keep_renders:
            keep_renders.mkdir(parents=True, exist_ok=True)
        for i, (page, tiles) in enumerate(zip(reader.pages, tiles_by_page), start=1):
            if tuple(map(float, page.mediabox)) != (0, 0, WIDTH / 2, HEIGHT / 2):
                raise ValueError("Unexpected PDF page size")
            objects = {pixels(item.image) for item in page.images}
            if {pixels(im) for _, _, im in tiles} != objects:
                raise ValueError(f"PDF image bytes do not match originals on page {i}")
            rendered = render_dir / f"page-{i:0{len(str(PAGE_COUNT))}d}.png"
            with Image.open(rendered) as opened:
                visible = opened.convert("RGB")
            if visible.size != (WIDTH, HEIGHT):
                raise ValueError(f"Unexpected rendered dimensions {visible.size}")
            worst = 0
            for x, y, expected in tiles:
                observed = visible.crop((x, y, x + TILE, y + TILE))
                err = np.mean(np.abs(np.asarray(observed, dtype=np.int16) - np.asarray(expected, dtype=np.int16)))
                worst = max(float(err), worst)
            if worst != 0:
                raise ValueError(f"PDF rendering tile placement mismatch on page {i}, MAE {worst}")
            extracted = page.extract_text()
            for label in ("随机接入中的弱用户重建", "SemSIC", "PNOMA", "PSNR", "DISTS", "弱用户 +4 dB"):
                if label not in extracted:
                    raise ValueError(f"Missing searchable label on page {i}: {label}")
            for x, y, _ in tiles:
                if not (0 <= x <= WIDTH - TILE and 0 <= y <= HEIGHT - TILE):
                    raise ValueError("Tile outside page")
            if keep_renders:
                shutil.copyfile(rendered, keep_renders / f"page_{i:02d}.png")
            report.append({"page": i, "exact_png_tiles": len(tiles), "exact_pdf_image_objects": len(objects),
                           "max_rendered_tile_rgb_mae_0_255": round(worst, 4)})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "restore_all")
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--regular", type=Path, default=Path(os.getenv("WINDIR", "C:/Windows")) / "Fonts" / "msyh.ttc")
    parser.add_argument("--bold", type=Path, default=Path(os.getenv("WINDIR", "C:/Windows")) / "Fonts" / "msyhbd.ttc")
    parser.add_argument("--keep-pdf-renders", type=Path)
    args = parser.parse_args()
    groups = read_manifest(args.input)
    fonts = {"GalleryRegular": args.regular, "GalleryBold": args.bold}
    for name, font in fonts.items():
        pdfmetrics.registerFont(TTFont(name, str(font)))
    (args.out / "plates").mkdir(parents=True, exist_ok=True)
    path = args.out / "weak_user_gallery.pdf"
    rl_config.useA85 = False
    pdf = Canvas(str(path), pagesize=(WIDTH / 2, HEIGHT / 2), pageCompression=1, invariant=1)
    pdf.setTitle("随机接入中的弱用户重建")
    pdf.setAuthor("NeST-Com")
    pages = [make_page(pdf, fonts, groups, args.input, i, args.out) for i in range(1, PAGE_COUNT + 1)]
    pdf.save()
    report = verify_pdf(path, pages, args.keep_pdf_renders)
    result = {"n_groups": 24, "draws": [1001, 2002], "distinct_sources": len(groups),
              "reconstructions": len(groups) * 4, "tile_size_px": [TILE, TILE],
              "plate_size_px": [WIDTH, HEIGHT], "pdf_render_dpi": 144, "pages": report}
    (args.out / "gallery_qa.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
