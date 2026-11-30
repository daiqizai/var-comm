"""Assemble the 12 published PNG plates into a lossless 144-dpi reader PDF (ReportLab and Pillow)."""
import argparse
from pathlib import Path

from PIL import Image
from reportlab.pdfgen.canvas import Canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    directory = Path(__file__).resolve().parent / 'plates'
    pages = [directory / f'page_{n:02d}.png' for n in range(1, 13)]
    for page in pages:
        with Image.open(page) as image:
            if image.size != (1436, 1420) or image.format != 'PNG':
                raise ValueError(f'Unexpected page size or format in {page}')
    if args.output.exists():
        raise FileExistsError(args.output)
    width, height = 718, 710
    with args.output.open('xb') as destination:
        pdf = Canvas(destination, pagesize=(width, height), pageCompression=1)
        pdf.setTitle('Weak-user image reconstruction: 48 paired sources')
        for page in pages:
            pdf.drawImage(str(page), 0, 0, width=width, height=height)
            pdf.showPage()
        pdf.save()


if __name__ == '__main__':
    main()
