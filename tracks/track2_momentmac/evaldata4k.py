"""Build disjoint semantic and random COCO pairs. All indices refer to the shared loaders."""
from pathlib import Path
import numpy as np
import torch
from tier12_common import ImageEvaluator, load_sd15_vae, load_coco, load_imagenet300, load_kodak24
from tier12_common.paths import COCO_ROOT

NAMES=['COCO-Random100Pairs','COCO-HardSemantic50Pairs','Kodak24-12Pairs','ImageNet-75Pairs']
COUNTS=[100,50,12,75]

@torch.no_grad()
def make_eval_data(vae,ev):
    path=Path('cache/eval4k.pt')
    if path.exists():
        return torch.load(path,weights_only=True)
    def encode(x):
        return torch.pixel_unshuffle(vae.encode(x,batch_size=12),2).permute(0,2,3,1).contiguous().cpu()
    if Path('test.pt').exists():
        base=torch.load('test.pt',weights_only=True)
    else:
        base={name:(x,encode(x),ev.dino_features(x,16).cpu()) for name,x in
              [('coco',load_coco()),('kodak',load_kodak24()),('imagenet',load_imagenet300())]}
    val=sorted((COCO_ROOT/'val2017').glob('*.jpg'))
    perm=np.random.default_rng(42).permutation(len(val))
    pool=load_coco(count=1000,offset=200)
    d=ev.dino_features(pool,16).cpu()
    sim=(d@d.T).triu(diagonal=1)
    idx=[]
    for _ in range(50):
        i,j=divmod(int(sim.argmax()),1000)
        assert i<j
        idx.extend([i,j])
        sim[[i,j],:]=-2
        sim[:,[i,j]]=-2
    assert len(set(idx))==100
    x=pool[idx]
    groups=[base['coco'], (x,encode(x),d[idx]), base['kodak'],base['imagenet']]
    ids=[[val[perm[i]].name for i in range(200)], [val[perm[i+200]].name for i in idx],
         [f'kodim{i:02}.png' for i in range(1,25)],list(range(150,300))]
    info={}
    for name,n,items,(_,z,f) in zip(NAMES,COUNTS,ids,groups):
        assert len(z)==2*n and z.isfinite().all() and f.isfinite().all()
        s=(f[::2]*f[1::2]).sum(1)
        info[name]=dict(n_pairs=n,pairs=list(map(list,zip(items[::2],items[1::2]))),
                        source_dino_cos_mean=s.mean().item(),source_dino_cos=s.tolist())
        print(name,n,s.mean().item())
    result=(*[torch.cat(t) for t in zip(*groups)],info)
    torch.save(result,path.with_suffix('.tmp'))
    path.with_suffix('.tmp').replace(path)
    return result

if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(0.05)
    make_eval_data(load_sd15_vae("cuda:0"),ImageEvaluator())
    print('peak GiB',torch.cuda.max_memory_reserved()/2**30)
