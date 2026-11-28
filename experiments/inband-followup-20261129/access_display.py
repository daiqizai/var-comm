"""Generate a fixed-order contact sheet from the actual scored event PNGs."""
import csv
import json
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFont

ORDER=("nominal_first","edge_first","rescued","still_missed","both_deliver")
TITLES=("Original","Original detector (2.8)","1% false-alarm rule","True activity diagnostic")
FILES=("source","force_one","calibrated_F","oracle_activity")
LABELS={"nominal_first":"Nominal powers, first quartet","edge_first":"Weak powers, first quartet",
        "rescued":"Weak powers, first new delivery","still_missed":"Weak powers, first remaining miss",
        "both_deliver":"Weak powers, first common delivery"}


def sheet(folder):
    records=list(csv.DictReader((folder/"examples_manifest.csv").open()))
    assert len(records)==21
    lookup={(r["case"],r["arm"]):r for r in records}
    regular="/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    bold="/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    normal=ImageFont.truetype(regular,16); small=ImageFont.truetype(regular,14)
    title=ImageFont.truetype(bold,19); label=ImageFont.truetype(bold,16)
    tile=256; pad=20; gap=16; width=2*pad+4*tile+3*gap
    row_height=334; top=86
    canvas=Image.new("RGB",(width,top+row_height*len(ORDER)), "white")
    draw=ImageDraw.Draw(canvas)
    draw.text((pad,10),"Weakest active sender | Four users, two receive antennas",font=title,fill="#15191e")
    draw.text((pad,38),"All four users sent images. Noise draw 1001. Scores under images: PSNR (dB) / DISTS. Gray indicates no delivery.",font=normal,fill="#242b34")
    for i,ttl in enumerate(TITLES):
        draw.text((pad+i*(tile+gap),62),ttl,font=label,fill="#202830")
    for row,case in enumerate(ORDER):
        meta=lookup[case,"calibrated_F"]
        line=f"{LABELS[case]}   |   quartet {meta['group']}, sender {meta['user']}, assigned {float(meta['assigned_db']):.0f} dB   |   {meta['source_id']}"
        y=top+row*row_height
        draw.text((pad,y+3),line,font=normal,fill="#222b39")
        for col,f in enumerate(FILES):
            path=folder/"examples"/case/(f+".png")
            with Image.open(path) as image:
                assert image.size==(tile,tile)
                off=pad+col*(tile+gap)
                canvas.paste(image.convert("RGB"),(off,y+31))
            draw.rectangle((off,y+31,off+tile-1,y+31+tile-1),outline="#b7bfc8",width=1)
            if f!="source":
                r=lookup[case,f]
                note="missed  /  gray" if r["status"]=="missed" else ("given true activity" if f=="oracle_activity" else "delivered")
                draw.text((off,y+291),f"{float(r['psnr']):.2f} dB  /  {float(r['dists']):.3f}",font=label,fill="#15191e")
                draw.text((off,y+312),note,font=small,fill="#9e3424" if r["status"]=="missed" else "#39485a")
        if row+1<len(ORDER):draw.line((pad,y+row_height-1,width-pad,y+row_height-1),fill="#dde1e6")
    with (folder/"weakest_examples.png").open("xb") as out:
        canvas.save(out,format="PNG")
    return canvas.size


if __name__=="__main__":
    print(sheet(Path(sys.argv[1])))
