"""Show the same native reconstructed tiles and their first-draw scores across layouts."""
import argparse
import csv
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


HERE=Path(__file__).resolve().parent


def rows_by_key(path):
    with path.open(encoding='utf-8-sig',newline='') as file:
        return {(int(r['snr_db']),r['source_id'],r['arm']):r for r in csv.DictReader(file)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('original',type=Path)
    parser.add_argument('--font',type=Path,default=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts/Deng.ttf')
    args=parser.parse_args()
    old, new = args.original, HERE/'result'
    scores=[rows_by_key(old/'examples_manifest.csv'),rows_by_key(new/'examples.csv')]
    big,medium,small=[ImageFont.truetype(str(args.font),k) for k in [31,20,18]]
    for snr in (4,10):
        page=Image.new('RGB',(1396,1018),'white')
        draw=ImageDraw.Draw(page)
        draw.text((24,14),f'{snr} dB  ｜  首传排列与补发的同源对照',font=big,fill='#123b50')
        draw.text((24,57),'测试清单前三张，第一次信道实现。两种排列分别冻结固定保护与补发策略，图下为该次 PSNR / DISTS。',font=small,fill='#495761')
        labels=['源图','原排列 · 固定保护','原排列 · 按需补发','交织排列 · 固定保护','交织排列 · 按需补发']
        for j,label in enumerate(labels):
            draw.text((24+j*274+128,95),label,font=medium,fill='#13354a',anchor='mm')
        for i in range(3):
            sid=f'common500/{i:04d}'
            y=120+i*297
            for j in range(5):
                if j==0:
                    file=old/scores[0][snr,sid,'fixed']['source']; desc=sid
                else:
                    layout=(j-1)//2;arm='fixed' if j%2 else 'adaptive'
                    row=scores[layout][snr,sid,arm];file=(new if layout else old)/row['path']
                    desc=f'{float(row["psnr"]):.2f} dB  /  {float(row["dists"]):.3f}'
                with Image.open(file) as im:
                    im=im.convert('RGB');assert im.size==(256,256)
                    x=24+j*274
                    page.paste(im,(x,y))
                    assert page.crop((x,y,x+256,y+256)).tobytes()==im.tobytes()
                draw.text((x+128,y+273),desc,font=small,fill='#334d5c',anchor='mm')
        page.save(HERE/f'layout_{snr}db.png',optimize=True)


if __name__=='__main__':
    main()
