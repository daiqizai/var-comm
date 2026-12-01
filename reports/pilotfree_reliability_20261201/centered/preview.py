"""Native-size, first-repeat examples for the mean-removal comparison."""
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"result"
NEW=HERE/"result"


def font(size, bold=False):
    names=("arialbd.ttf","DejaVuSans-Bold.ttf") if bold else ("arial.ttf","DejaVuSans.ttf")
    for name in names:
        try:
            return ImageFont.truetype(name,size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def indexed(folder,file):
    with (folder/file).open(newline="") as f:
        return {(r["source_id"],r["snr_db"],r["arm"]):r for r in csv.DictReader(f)
                if r["repeat"]=="0" and r["snr_db"]=="4"}


def main():
    old=indexed(OLD,"examples_manifest.csv")
    new=indexed(NEW,"example_manifest.csv")
    arms=(None,"blind","oracle","center_blind","center_oracle")
    heads=("Original image","Blind","True block SNR","Blind","True block SNR")
    ids=sorted({k[0] for k in new})
    assert len(ids)==3
    w=256; gap=10; left=18
    sheet=Image.new("RGB",(left*2+5*w+4*gap,1012),"white")
    draw=ImageDraw.Draw(sheet)
    middle=lambda c:left+c*(w+gap)+w//2
    draw.text((left,10),"4 dB  |  First three test images, first channel draw",font=font(23,True),fill="#202936")
    for first,last,label in ((1,2,"Original waveform"),(3,4,"Mean-removed waveform")):
        center=(middle(first)+middle(last))//2
        draw.text((center,46),label,font=font(21,True),fill="#263b50",anchor="mt")
        draw.line((middle(first)-w//2,73,middle(last)+w//2,73),fill="#a0adb4",width=1)
    for c,label in enumerate(heads):
        draw.text((middle(c),82),label,font=font(17,True),fill="#27323b",anchor="mt")
    for r,source in enumerate(ids):
        top=116+r*293
        for c,arm in enumerate(arms):
            if arm is None:
                path=OLD/old[source,"4","blind"]["source"]
                footer=source
            else:
                table,folder=(old,OLD) if arm in ("blind","oracle") else (new,NEW)
                record=table[source,"4",arm]
                path=folder/record["path"]
                footer=f'{float(record["psnr"]):.2f} dB  /  {float(record["dists"]):.3f}'
            with Image.open(path) as img:
                assert img.size==(256,256)
                sheet.paste(img.convert("RGB"),(left+c*(w+gap),top))
            draw.text((middle(c),top+w+5),footer,font=font(17),fill="#27323b",anchor="mt")
    draw.text((left,990),"Values are PSNR / DISTS for the displayed reconstruction. True block SNR supplies no channel phase.",
              font=font(14),fill="#3d454e",anchor="lm")
    sheet.save(HERE/"centered_examples_4db.png")


if __name__=="__main__":
    main()
