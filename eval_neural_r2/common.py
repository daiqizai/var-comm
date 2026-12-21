import os,sys,json,math,time,types
from pathlib import Path
from functools import lru_cache
import numpy as np
import dataset_r2 as ds
HERE=Path(__file__).resolve().parent
C=HERE.parent/'codec_r2'
D=HERE/'runtime'
def bind(name,path,*changes):
    mod=types.ModuleType(name)
    mod.__file__=str(path)
    src=path.read_text()
    for old,new in changes:
        assert src.count(old)==1,old
        src=src.replace(old,new)
    sys.modules[name]=mod
    exec(compile(src,str(path),'exec'),mod.__dict__)
    return mod

frozen=bind('frozen',C/'frozen.py',('!= "1"','not in ("1","3")'))
import torch
from s2_plh_codec_r2 import S2PLHCodec,same
from prog_weights import DEFAULT,install
from frozen import rgb2ycbcr,ycbcr2rgb
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
assert torch.cuda.device_count()==1 and 'A800' in torch.cuda.get_device_name()
torch.cuda.set_per_process_memory_fraction(.30)
@lru_cache(None)
def nets(prog,device='cuda',native=True):
    pair=frozen.endpoint(device,native_tables=native)
    if prog:install(DEFAULT,pair)
    return pair

def codec(size,prog,bits=16,canonical=False,cls=S2PLHCodec):
    c=cls(size=size,nets=nets(prog,'cuda',not canonical),device='cuda',fixed=True,tag_bits=bits,
          canonical_prior=canonical,use_lca=False,cpu_nets=nets(prog,'cpu',False) if canonical else None)
    c.calibration=C/('source_cal_prog_r2.json' if prog else 'source_cal_basemap_r2.json')
    return c

def dump(path,val):
    path=Path(path)
    tmp=path.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(val,default=lambda x:x.item(),separators=(',',':'),allow_nan=False)+'\n')
    tmp.replace(path)

@lru_cache(1)
def images(s,n):
    gt=frozen.tensor(ds.frames(s,n).copy())
    return gt,rgb2ycbcr(gt),(gt*255).round()
@lru_cache(1)
def lp():
    import lpips
    return lpips.LPIPS(net='alex',verbose=False).eval().cuda()
def score(gt,rec):
    from pytorch_msssim import ms_ssim
    batch=8 if gt.size(2)==720 else 48
    rows=[]
    for a,b in zip(gt.split(batch),rec.split(batch)):
        rows.append(torch.stack([10*torch.log10(65025/(a-b).square().flatten(1).mean(1).clamp_min(1e-10)),
             ms_ssim(a/255,b/255,data_range=1,size_average=False),lp()(a/127.5-1,b/127.5-1).flatten()],1))
    return torch.cat(rows).double().cpu().numpy()
def pic(c,r):
    return (255*ycbcr2rgb(c.display(r))).round() if r is not None else torch.full((1,3,*c.size),128.,device='cuda')
