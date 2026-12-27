"""Shared frozen codec, fixed data splits and latent cache."""
import time
import torch
from tier12_common import (load_official_swinjscc, swinjscc_encode, swinjscc_decode,
                           load_coco, load_imagenet300, load_kodak24, ImageEvaluator,
                           atomic_json_dump)
from config32 import CACHE,CKPT,DB,K,TEST
CACHE.mkdir(parents=True,exist_ok=True)
CKPT.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(6)
torch.cuda.set_per_process_memory_fraction(6 * 2**30 / torch.cuda.get_device_properties(0).total_memory, 0)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

def peak():
    return round(torch.cuda.max_memory_reserved()/2**30,3)

def codec(size):
    m,ids = load_official_swinjscc(size)
    assert not m.training and not any(p.requires_grad for p in m.parameters())
    return m,ids

def get(name):
    return torch.load(CACHE/f'{name}.pt',map_location='cpu',weights_only=True)

def size_of(name):
    return 512 if name.endswith('512') else 256

def source(name):
    if name=='train':
        return load_coco('train2017',3500,uint8=True)
    if name=='coco':
        return load_coco('val2017',200,uint8=True)
    if name in ('dev','imagenet'):
        return (255*load_imagenet300('dev' if name=='dev' else 'test')).round().byte()
    return (255*load_kodak24(size_of(name))).round().byte()

@torch.no_grad()
def extract():
    last=None
    info={}
    for name in ('train','dev',*TEST):
        size=size_of(name)
        path=CACHE/f'{name}.pt'
        if path.exists():
            continue
        if size!=last:
            m,ids=codec(size)
            last=size
            print('codec',size,ids[:K],peak())
        t=time.time()
        ims=source(name)
        print(name,ims.shape,'load',time.time()-t)
        out={'ids':ids[:K]}
        if name!='train':
            out['rgb']=ims
        for db in DB:
            chunks=[]
            for i,u in enumerate(ims.split(128)):
                x,r=swinjscc_encode(m,ids,u.cuda().float()/255,K,db,12 if size==256 else 3)
                chunks.append((x.cpu(),r.cpu()))
                if i==0 or i%8==7:
                    print(name,db,i,round(time.time()-t,2),'GiB',peak())
            x,r=[torch.cat(z) for z in zip(*chunks)]
            assert (x.square().mean((1,2,3))-.5).abs().max()<1e-5
            out[db]=(x,r)
        torch.save(out,path.with_suffix('.tmp'))
        path.with_suffix('.tmp').replace(path)
        info[name]=[len(ims),time.time()-t,peak()]
        print(info)
    if info:
        atomic_json_dump(info,CACHE/'extraction.json')
if __name__=='__main__':
    extract()
