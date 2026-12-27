"""Calibration of the image evaluator on the true latents. No channel or learned codec."""
from pathlib import Path
import json
import numpy as np
import torch
from torch.nn import functional as F
from tier12_common import load_sd15_vae
from measure4k import Evaluator
from evaldata4k import NAMES,COUNTS


@torch.no_grad()
def calibrate():
    dest=Path('cache/vae_reference.json')
    if dest.exists():
        return json.loads(dest.read_text())
    vae=load_sd15_vae('cuda:0')
    ev=Evaluator()
    x,z,d,_=torch.load('cache/eval4k.pt',weights_only=True)
    assert ((x[::2]-x[1::2]).abs().flatten(1).sum(1)>0).all()
    control={}
    start=0
    for name,n in zip(NAMES,COUNTS):
        matches=[]
        scores=[]
        self_cos=[]
        for j in range(start,start+2*n,16):
            idx=slice(j,min(j+16,start+2*n))
            ref=x[idx].cuda()
            feat=d[idx].cuda()
            direct=ev.dino_features(ref,16)
            self_cos.append((direct*feat).sum(1).cpu().numpy())
            rec=vae.decode(F.pixel_shuffle(z[idx].cuda().permute(0,3,1,2),2),batch_size=8)
            score=ev.evaluate(ref,rec,ref_dino=feat,batch_size=8)
            scores.append(score)
            pair=feat.unflatten(0,(-1,2))
            margin=(ev.last_features.unflatten(0,(-1,2))*(pair-pair.flip(1))).sum(2)
            matches.append((margin>0).all(1).cpu().numpy())
        control[name]={k:float(np.concatenate([s[k] for s in scores]).mean()) for k in scores[0]}
        control[name]['min_cached_self_cosine']=float(np.concatenate(self_cos).min())
        control[name]['dino_pair_identity_accuracy']=float(np.concatenate(matches).mean())
        print(name,control[name])
        assert control[name]['min_cached_self_cosine']>.99
        start+=2*n
    dest.write_text(json.dumps(control,indent=2,allow_nan=False))
    return control


if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(0.037)
    calibrate()
    print('peak GiB',torch.cuda.max_memory_reserved()/2**30)
