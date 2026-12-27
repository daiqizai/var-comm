"""SD1.5 latent cache and reversible per-channel Haar analysis and synthesis."""
import os
from pathlib import Path
import torch
from tier12_common import load_coco,load_imagenet300,load_kodak24,load_sd15_vae

HERE=Path(__file__).resolve().parent
CACHE=HERE/'encoded.pt'
SPLITS={'COCO-val200':200,'Kodak24':24,'ImageNet-Test150':150}

def limit():
    assert os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID"
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "3"
    assert torch.cuda.device_count()==1
    (HERE / "cache").mkdir(exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(9*2**30/torch.cuda.get_device_properties(0).total_memory)
    print(torch.__version__,torch.cuda.get_device_name(),flush=True)

def haar(x):
    a,b,c,d=(x[:,:,i::2,j::2] for i in range(2) for j in range(2))
    return torch.stack([a+b+c+d,a-b+c-d,a+b-c-d,a-b-c+d],1)*.5

def inverse(x,stats):
    m,s,u,v=stats
    a,b,c,d=(x.reshape(-1,4,4,16,16)*v+u).unbind(1)
    out=torch.stack([a+b+c+d,a-b+c-d,a+b-c-d,a-b-c+d],2)*.5
    return torch.pixel_shuffle(out.flatten(1,2),2)*s+m

@torch.inference_mode()
def encode():
    if CACHE.exists():
        print("Reusing", CACHE)
        return
    vae=load_sd15_vae('cuda:0')
    def latents(rgb):
        return torch.cat([vae.encode(x.cuda().float()/255,batch_size=16).cpu() for x in rgb.split(128)])
    train=load_coco('train2017',count=4000,size=256,seed=42,offset=0,uint8=True)
    print(train.shape,flush=True)
    x=latents(train)
    del train
    ref=torch.cat([load_coco('val2017',count=200,size=256,seed=101),load_kodak24(256),load_imagenet300('test')])
    z=latents((ref*255).round())
    s,m=torch.std_mean(x,(0,2,3),unbiased=False,keepdim=True)
    h=haar((x-m)/s)
    v,u=torch.std_mean(h,(0,2,3,4),unbiased=False,keepdim=True)
    stats=(m,s,u,v)
    packed=((h-u)/v).flatten(1,2)
    test=((haar((z-m)/s)-u)/v).flatten(1,2)
    err=max((inverse(p,stats)-r).abs().max().item() for p,r in [(packed,x),(test,z)])
    assert err<5e-6
    peak=torch.cuda.max_memory_reserved()/2**30
    print(stats,err,peak,flush=True)
    torch.save(dict(train=packed,test=test,ref=(ref*255).round().byte(),stats=stats,
                    roundtrip_max=err,peak=peak),CACHE.with_suffix('.tmp'))
    CACHE.with_suffix('.tmp').replace(CACHE)

if __name__=='__main__':
    limit()
    encode()
