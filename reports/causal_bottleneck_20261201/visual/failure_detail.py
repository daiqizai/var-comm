"""Show the two worst repeat-0 events and the most changed 64x64 patch in each."""
import csv
import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parent


def main():
    with (HERE/"display_pixel_checks.csv").open() as f:
        diagnostics = {int(r["snr_db"]):r for r in csv.DictReader(f) if r["pool"]=="all" and r["rank"]=="1"}
    with (HERE/"selected.csv").open() as f:
        scores = {int(r["snr_db"]):r for r in csv.DictReader(f) if r["pool"]=="all" and r["rank"]=="1"}
    fontdir=Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"
    page=Image.new("RGB",(854,1125),"white")
    d=ImageDraw.Draw(page)
    def put(x,y,s,n,strong=False,color="#233E4C"):
        font=ImageFont.truetype(str(fontdir/("Dengb.ttf" if strong else "Deng.ttf")),n)
        d.text((x,y),s,font=font,fill=color)
    put(19,10,"补发后 PSNR 下降最多的两张图",29,True)
    put(19,52,"各工况在 500 张图的第一次信道实现中选取。两例均收到四次正确确认，且无错误合并。",16)
    for x,t in zip((115,368,646),("原图","固定保护","自适应补发")):put(x,84,t,21,True)
    for i,snr in enumerate((4,10)):
        y=122+i*495
        r=diagnostics[snr];a=scores[snr]
        yc=64*(int(r["largest_abs_change_tile_row_from_top"])-1)
        xc=64*(int(r["largest_abs_change_tile_col_from_left"])-1)
        put(20,y,f"{snr} dB    ·    {r['source_id']}    ·    ΔPSNR {float(a['delta_psnr']):+.2f} dB，ΔDISTS {float(a['delta_dists']):+.4f}",19,True)
        with Image.open(HERE/f"all_{snr}db.png") as original:
            for x in (20,297,574):
                tile=original.crop((x,161,x+256,417))
                page.paste(tile,(x,y+32))
                patch=tile.crop((xc,yc,xc+64,yc+64))
                page.paste(patch.resize((128,128),Image.Resampling.NEAREST),(x+64,y+342))
        sd,ad=map(float,(a["fixed_dists"],a["adaptive_dists"]))
        sp,ap=map(float,(a["fixed_psnr"],a["adaptive_psnr"]))
        put(66,y+293,"完整源图",16)
        put(342,y+293,f"{sp:.2f} dB  /  {sd:.3f}",17)
        put(624,y+293,f"{ap:.2f} dB  /  {ad:.3f}",17)
        put(23,y+317,f"同位置 2 倍放大   ·   左上像素坐标 ({xc}, {yc})",15)
        d.line((20,y+482,830,y+482),fill="#D2DCE0")
    put(20,1106,"每图按 4×4 无重叠网格，展示固定与补发的相对源图均方误差变化幅度最大的 64×64 区域。",14)
    page.save(HERE/"failure_detail.png",optimize=True)


if __name__=="__main__":main()
