"""Create the offline cache. Run from the track directory via run.sh."""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from tier12_common import load_sd15_vae,load_coco,load_kodak24,load_imagenet300,ImageEvaluator
from tier12_common.paths import COCO_ROOT
from tier12_common.data import _crop_img

torch.cuda.set_per_process_memory_fraction(0.12)
vae=load_sd15_vae()

@torch.no_grad()
def encode(x):
    return F.pixel_unshuffle(vae.encode(x,batch_size=16),2).permute(0,2,3,1).cpu().contiguous()

def save(obj,name):
    torch.save(obj,name+'.tmp')
    Path(name+'.tmp').replace(name)

if not Path('test.pt').exists():
    ev=ImageEvaluator()
    cache={}
    for name,x in [('coco',load_coco()),('kodak',load_kodak24()),('imagenet',load_imagenet300())]:
        z=encode(x)
        d=ev.dino_features(x,16).cpu()
        assert torch.isfinite(z).all() and torch.isfinite(d).all()
        cache[name]=(x,z,d)
        print(name,z.shape,d.shape)
    save(cache,'test.pt')
    del ev,cache
    torch.cuda.empty_cache()

n=int(sys.argv[1])
files=sorted((COCO_ROOT/'train2017').glob('*.jpg'))
order=np.random.default_rng(42).permutation(len(files))[:n]
assert len(order)==n
zs=[]
def read(i):
    return _crop_img(files[i],256,True)

with ThreadPoolExecutor(12) as pool:
    for start in range(0,n,1000):
        sub=order[start:start+1000]
        dest=f'z_{start}_{len(sub)}.pt'
        if not Path(dest).exists():
            buf=[]
            part=[]
            for img in pool.map(read,sub):
                buf.append(img)
                if len(buf)==64:
                    part.append(encode(torch.stack(buf).cuda().float()/255))
                    buf=[]
            if buf:
                part.append(encode(torch.stack(buf).cuda().float()/255))
            z=torch.cat(part)
            assert torch.isfinite(z).all()
            save(z,dest)
        zs.append(torch.load(dest,weights_only=True))
        print('cached',start+len(sub),torch.cuda.max_memory_reserved()/2**30)
z=torch.cat(zs)
std,mu=torch.std_mean(z,(0,1,2),unbiased=False)
save(dict(z=(z-mu)/std,mu=mu,std=std,ids=[files[i].stem for i in order]),'train.pt')
print(mu,std)
