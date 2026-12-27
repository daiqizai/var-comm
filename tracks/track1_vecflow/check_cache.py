"""Check encoded.pt against raw references, training moments and sample encodings."""
import torch
from data_flow import (CACHE,HERE,limit,load_coco,load_kodak24,load_imagenet300,
                       inverse,load_sd15_vae)
from tier12_common import atomic_json_dump

@torch.inference_mode()
def check():
    limit()
    c=torch.load(CACHE,weights_only=True,map_location='cpu')
    x=c['train']
    assert x.shape==(4000,16,16,16) and c['test'].shape==(374,16,16,16)
    ref=torch.cat([load_coco('val2017',count=200,size=256,seed=101),load_kodak24(256),
                   load_imagenet300('test')])
    assert torch.equal(ref,c['ref'].float()/255)
    sd,mu=torch.std_mean(x.view(-1,4,4,16,16),(0,2,3,4),unbiased=False)
    assert (sd-1).abs().max()<1e-6 and mu.abs().max()<1e-6
    vae=load_sd15_vae("cuda:0")
    tr=load_coco('train2017',count=16,size=256,seed=42,offset=0)
    def err(img,latent):
        return (vae.encode(img.cuda(),batch_size=16).cpu()-inverse(latent,c['stats'])).abs().max().item()
    errors=[err(tr,x[:16])]+[err(ref[i:i+16],c['test'][i:i+16]) for i in [0,208,224]]
    assert max(errors)<5e-6
    info=dict(train_band_mean=mu.tolist(),train_band_std=sd.tolist(),all_rgb_exact=True,
              spot_max_errors=errors,peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
    print(info)
    atomic_json_dump(info,HERE/'cache/check.json')

if __name__=='__main__': check()
