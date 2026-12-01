"""Select examples by native PSNR change, export frozen repeat-0 pixels, and verify each tile."""
import argparse
import base64
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parent
PFS = "/mnt/pfs/pfs-yc2F4O/modelTeam"
RANKS = ("worst", "p05", "p50", "p95")


def digest(b):
    return hashlib.sha256(b).hexdigest()


def write_rows(file, records):
    with file.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def pick(result):
    with (result / "events.csv").open() as f:
        data = list(csv.DictReader(f))
    manifest = json.loads((result / "common500.json").read_text())
    ids = manifest["ids"]
    lookup = {(int(r["snr_db"]), r["source_id"], int(r["repeat"]), r["arm"]):r for r in data}
    assert len(ids) == len(set(ids)) == 500 and len(lookup) == len(data) == 16000
    with (result / "decisions.csv").open() as f:
        decisions = {(int(r["snr_db"]), r["source_id"], int(r["repeat"]), int(r["round"])):r for r in csv.DictReader(f)}
    picked = []
    for snr in (4, 10):
        fixed = {s:np.mean([float(lookup[snr,s,k,"fixed"]["psnr"]) for k in range(4)]) for s in ids}
        delta = {s:float(lookup[snr,s,0,"adaptive"]["psnr"])-float(lookup[snr,s,0,"fixed"]["psnr"]) for s in ids}
        tail = sorted(ids, key=lambda s:(fixed[s],s))[:50]
        for pool, members in (("all",ids), ("fixed_tail",tail)):
            ranked = sorted(members, key=lambda s:(delta[s],s))
            for label, rank in zip(RANKS, [1]+[math.ceil(p*len(ranked)) for p in (.05,.50,.95)]):
                source = ranked[rank-1]
                f, a = (lookup[snr,source,0,arm] for arm in ("fixed","adaptive"))
                outcomes = [decisions[snr,source,0,k] for k in range(4)]
                picked.append(dict(snr_db=snr,pool=pool,qualifier=label,rank=rank,n=len(ranked),
                    source_id=source,index=ids.index(source),repeat=0,source_chw_sha256=manifest["pixels"][ids.index(source)],
                    fixed_psnr=float(f["psnr"]),adaptive_psnr=float(a["psnr"]),delta_psnr=delta[source],
                    fixed_dists=float(f["dists"]),adaptive_dists=float(a["dists"]),delta_dists=float(a["dists"])-float(f["dists"]),
                    accepted=sum(int(k["accepted"]) for k in outcomes),wrong_merge=sum(int(k["wrong_merge"]) for k in outcomes)))
    return picked


def remote_export(result, picked):
    needed = [(s,r["index"]) for s in (4,10) for r in picked if r["snr_db"]==s]
    needed = sorted(set(needed))
    manifest_hash = digest((result/"common500.json").read_bytes())
    events_hash = digest((result/"events.csv").read_bytes())
    code = """
import base64, contextlib, hashlib, io, json, sys
from pathlib import Path
import numpy as np
from PIL import Image
base = Path(BASE)
prev = base/'code/liulu/analysis/var_comm_causal_retransmit_20261201/result'
cache = base/'liberai-tmp/liulu/liulu-var-comm/causal_retransmit_20261201'
digest = lambda v:hashlib.sha256(v).hexdigest()
assert digest((prev/'events.csv').read_bytes()) == EVENT_HASH
assert digest((prev/'common500.json').read_bytes()) == MANIFEST_HASH
manifest=json.loads((prev/'common500.json').read_text())
snapshot = base/'liberai-tmp/liulu/liulu-var-comm/replica_routing_20261127_v1/snapshot/experiments'
for pkg in sorted(snapshot.iterdir()): sys.path.append(str(pkg/'src'))
with contextlib.redirect_stdout(sys.stderr):
    from dir2_zpac.datasets import load_split_u8
    data=load_split_u8('common500',allow_holdout=True)
assert data.source_ids==manifest['ids']
images={}
def record(name, pixels):
    assert pixels.dtype==np.uint8 and pixels.shape==(256,256,3)
    buf=io.BytesIO()
    Image.fromarray(pixels).save(buf,format='PNG')
    images[name]=base64.b64encode(buf.getvalue()).decode()
for snr,index in NEEDED:
    source=data.images_u8[index].contiguous().numpy()
    assert digest(source.tobytes())==manifest['pixels'][index]
    key='source_'+str(index)
    if key not in images:record(key,source.transpose(1,2,0))
    for arm in ('fixed','adaptive'):
        name=f'display_{snr}_{arm}.npy'
        arr=np.load(cache/name,mmap_mode='r',allow_pickle=False)
        assert arr.shape==(500,256,256,3)
        record(f'{snr}_{arm}_{index}',arr[index])
print(json.dumps(images))
"""
    pre = f"BASE={PFS!r}\nEVENT_HASH={events_hash!r}\nMANIFEST_HASH={manifest_hash!r}\nNEEDED={needed!r}\n"
    command = f"env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 {PFS}/code/liulu/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python -B -"
    raw = subprocess.run(["ssh","-T","-o","BatchMode=yes","-o","StrictHostKeyChecking=yes","-p","8415","10.64.112.3",command],
        input=(pre+code).encode(), check=True, stdout=subprocess.PIPE).stdout
    return {name:Image.open(io.BytesIO(base64.b64decode(payload))).convert("RGB") for name,payload in json.loads(raw).items()}


def render(picked, images, fonts):
    regular, bold = fonts
    def font(size, strong=False):
        return ImageFont.truetype(str(bold if strong else regular),size)
    titles={"worst":"最大退步","p05":"第 5 百分位","p50":"中位","p95":"第 95 百分位"}
    receipt = []
    for pool in ("all","fixed_tail"):
        for snr in (4,10):
            rows=[r for r in picked if r["pool"]==pool and r["snr_db"]==snr]
            width=850
            top=130
            step=343
            page=Image.new("RGB",(width,top+4*step+29),"white")
            draw=ImageDraw.Draw(page)
            def put(x,y,txt,size,color="#173342",strong=False):
                draw.text((x,y),txt,font=font(size,strong),fill=color)
            subtitle = "全部 500 张图" if pool=="all" else "固定保护平均画质最低的 50 张图"
            put(20,12,f"{snr} dB   |   {subtitle}",30,strong=True)
            put(21,57,"按第一次信道实现中自适应相对固定保护的 PSNR 变化选图。",17)
            put(90,91,"原图",20,strong=True)
            put(365,91,"固定保护",20,strong=True)
            put(634,91,"按已收块补发",20,"#1C588B",True)
            draw.line((20,119,829,119), fill="#C8D3D9")
            tiles=[]
            for j,r in enumerate(rows):
                y=top+step*j
                index=r["index"]
                label=titles[r["qualifier"]]
                if r["qualifier"]=="worst" and r["delta_psnr"]>=0:label="最小增益"
                put(20,y,f"{label}   ·   {r['rank']} / {r['n']}   ·   {r['source_id']}",17,strong=True)
                color="#943C33" if r["delta_psnr"]<0 else "#155883"
                put(470,y,f"ΔPSNR {r['delta_psnr']:+.2f} dB    ΔDISTS {r['delta_dists']:+.4f}",17,color,True)
                for x,k in zip((20,297,574),(f"source_{index}",f"{snr}_fixed_{index}",f"{snr}_adaptive_{index}")):
                    im=images[k]; assert im.size==(256,256)
                    page.paste(im,(x,y+31))
                    tiles.append((k,x,y+31,im.tobytes()))
                put(20,y+296,f"回显通过 {r['accepted']}/4   错合并 {r['wrong_merge']}",16)
                for x,arm in ((297,"fixed"),(574,"adaptive")):
                    put(x,y+296,f"{r[arm+'_psnr']:.2f} dB   /   {r[arm+'_dists']:.3f}",18)
                draw.line((20,y+330,829,y+330),fill="#D8DEDF")
            put(20,top+4*step+1,"PSNR 越高、DISTS 越低越好。指标取自同一事件的原生浮点重建。",15)
            name=f"{pool}_{snr}db.png"
            page.save(HERE/name, optimize=True)
            with Image.open(HERE/name) as proof:
                for key,x,y,b in tiles:
                    assert proof.crop((x,y,x+256,y+256)).tobytes()==b
                    receipt.append(dict(page=name,tile=key,sha256=digest(b)))
    return receipt


def audit_quantized_pixels(picked):
    """Validate scientific/display alignment and locate the largest signed pixel-error change."""
    checked = []
    for r in picked:
        p = HERE/f"{r['pool']}_{r['snr_db']}db.png"
        with Image.open(p) as panel:
            y=130+343*RANKS.index(r["qualifier"])+31
            original, fixed, adaptive = (np.asarray(panel.crop((x,y,x+256,y+256)),
                dtype=np.float64)/255 for x in (20,297,574))
        arrays=(fixed-original, adaptive-original)
        rms=[np.sqrt((z*z).mean()) for z in arrays]
        native=[10**(-r[k+"_psnr"]/20) for k in ("fixed","adaptive")]
        # Rounding an RGB value to the nearest of 256 levels moves it by <= half a level.
        assert all(abs(a-b)<=0.5/255+1e-6 for a,b in zip(rms,native)), (r,rms,native)
        difference=(arrays[0]**2-arrays[1]**2).mean(2)
        tiles=difference.reshape(4,64,4,64).mean((1,3))
        region=np.unravel_index(abs(tiles).argmax(),tiles.shape)
        biases=[z.mean((0,1)) for z in arrays]
        rowsum=difference.mean(1)
        checked.append(dict(snr_db=r["snr_db"],pool=r["pool"],rank=r["rank"],source_id=r["source_id"],
            fixed_display_psnr=-20*np.log10(rms[0]),adaptive_display_psnr=-20*np.log10(rms[1]),
            fixed_rmse_display_minus_float=rms[0]-native[0],adaptive_rmse_display_minus_float=rms[1]-native[1],
            display_mse_change_fixed_minus_adaptive=difference.mean(),largest_abs_change_tile_row_from_top=int(region[0])+1,
            largest_abs_change_tile_col_from_left=int(region[1])+1,largest_abs_change_tile_signed_mse=tiles[region],
            mse_change_of_spatial_mean_rgb_component=((biases[0]**2)-(biases[1]**2)).mean(),
            upper_half_mse_change=rowsum[:128].mean(),lower_half_mse_change=rowsum[128:].mean()))
    write_rows(HERE/"display_pixel_checks.csv",checked)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result",type=Path,default=HERE.parents[1]/"causal_retransmit_20261201/result")
    fontdir=Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"
    parser.add_argument("--regular",type=Path,default=fontdir/"Deng.ttf")
    parser.add_argument("--bold",type=Path,default=fontdir/"Dengb.ttf")
    args=parser.parse_args()
    picked=pick(args.result)
    write_rows(HERE/"selected.csv",picked)
    images=remote_export(args.result,picked)
    for row in picked:
        source=np.asarray(images[f"source_{row['index']}"]).transpose(2,0,1)
        assert digest(source.tobytes())==row["source_chw_sha256"]
    receipt=render(picked,images,(args.regular,args.bold))
    audit_quantized_pixels(picked)
    (HERE/"checks.json").write_text(json.dumps(dict(rule_sha256=digest((HERE/"selection_rule.json").read_bytes()),
        native_event_sha256=digest((args.result/"events.csv").read_bytes()),pages=4,source_occurrences=16,
        unique_sources=len({r["source_id"] for r in picked}),pixel_checks=receipt),indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":main()
