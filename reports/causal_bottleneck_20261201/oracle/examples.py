"""Display the original first three images, one fixed draw, and measured/diagnostic reconstructions."""
import csv
import json
import os
from pathlib import Path

from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"result"
FONT=Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"/"Deng.ttf"
BOLD=FONT.with_name("Dengb.ttf")
ARMS=[("source","原图"),("adaptive","实际补发"),("image_hindsight","后验选址"),
      ("exact4","选中四块全恢复"),("clean32","全波形无噪")]


def make():
    with (OUT/"events.csv").open() as f:
        metrics={(int(r["snr_db"]),r["source_id"],r["arm"]): (float(r["psnr"]),float(r["dists"]))
            for r in csv.DictReader(f) if int(r["repeat"])==0}
    ids=json.loads((OUT/"selection.json").read_text())["ids"][:3]
    font=ImageFont.truetype(str(FONT),18)
    sub=ImageFont.truetype(str(FONT),16)
    bold=ImageFont.truetype(str(BOLD),28)
    label=ImageFont.truetype(str(BOLD),19)
    ink="#183743"
    for snr in (4,10):
        canvas=Image.new("RGB",(1370,1030),"white")
        draw=ImageDraw.Draw(canvas)
        draw.text((24,13),f"{snr} dB | 同一信道上的实际补发与诊断性重建",fill=ink,font=bold)
        draw.text((24,57),"展示测试清单前三张、第一次信道实现。后验选址用源图和全部后续信道挑选补发地址；右侧两列直接恢复指定的发送符号。",font=font,fill=ink)
        for col,(arm,title) in enumerate(ARMS):
            left=22+col*269
            draw.text((left+128,105),title,font=label,fill=ink,anchor="mm")
            for i,sid in enumerate(ids):
                top=129+294*i
                name=f"source_{i}.png" if arm=="source" else f"{snr}_{i}_{arm}.png"
                with Image.open(OUT/"examples"/name) as im:
                    assert im.size==(256,256)
                    canvas.paste(im.convert("RGB"),(left,top))
                if arm=="source":
                    caption=sid
                else:
                    p,d=metrics[snr,sid,arm]
                    caption=f"{p:.2f} dB / {d:.3f}"
                draw.text((left+128,top+272),caption,fill=ink,font=sub,anchor="mm")
        draw.text((22,1005),"图下为显示这次重建的 PSNR（越高越好）和 DISTS（越低越好）。后验和无噪列只用于诊断。",font=sub,fill=ink)
        canvas.save(ROOT/"analysis"/f"diagnostic_examples_{snr}db.png",optimize=True)


if __name__=="__main__":make()
