from pathlib import Path
import time
import torch
from tier12_common import (load_frozen_vqvae,load_imagenet300,load_coco,load_kodak24,
                           ImageEvaluator,atomic_json_dump,paired_bootstrap_ci)
D='cuda'
def setup(seed=47):
    torch.cuda.set_per_process_memory_fraction(7.7*1024**3/torch.cuda.get_device_properties(0).total_memory)
    torch.manual_seed(seed)
    torch.backends.cudnn.allow_tf32=True
    torch.set_num_threads(4)
def mb():
    return round(torch.cuda.max_memory_reserved()/2**20)
def load(path):
    return torch.load(path,map_location='cpu',weights_only=True)
def nearest(z,E):
    return (2*z@E.T-E.square().sum(1)).argmax(-1)
def vae():
    return load_frozen_vqvae("cuda:0").to(memory_format=torch.channels_last)
@torch.no_grad()
def extract():
    setup()
    v=vae()
    E=v.quantize.embedding.weight.float()
    print('E',E.shape,E.std(),E.norm(dim=1).quantile(E.new_tensor([0,.5,1])))
    torch.save(E.cpu(),'E.pt')
    start=time.time()
    todo={f'train{i}':lambda i=i:load_coco('train2017',min(512,4000-i*512),offset=i*512,uint8=True) for i in range(8)}
    todo.update(dev=lambda:(load_imagenet300('dev')*255).byte(),
                coco=lambda:load_coco('val2017',200,uint8=True),
                kodak=lambda:(load_kodak24()*255).byte(),
                imagenet=lambda:(load_imagenet300('test')*255).byte())
    for name,fn in todo.items():
        path=Path(name+'.pt')
        if path.exists():continue
        rgb=fn()
        zs=[]; ids=[]
        for batch in rgb.split(12):
            x=(batch.cuda().float()/127.5-1).contiguous(memory_format=torch.channels_last)
            with torch.autocast('cuda',dtype=torch.float16):
                z=v.quant_conv(v.encoder(x)).permute(0,2,3,1).float()
            assert z.isfinite().all()
            zs.append(z.cpu());ids.append(nearest(z,E).cpu())
        z=torch.cat(zs); k=torch.cat(ids)
        torch.save((z,k,rgb),path.with_suffix('.part'))
        path.with_suffix('.part').replace(path)
        print(name,z.shape,z.std().item(),k.unique().numel(),k.flatten().bincount().max().item(),mb(),time.time()-start)
if __name__=='__main__':extract()
