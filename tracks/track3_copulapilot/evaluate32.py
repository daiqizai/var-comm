"""Decode once per distinct (sample, phase vector), preserving matched metrics."""
import time
import numpy as np
import torch
from frozen32 import CACHE,DB,TEST,get,peak,codec,size_of,swinjscc_decode,ImageEvaluator
from packets32 import channel,rotate,unpack,shuffle,permutation,join
from config32 import O,Y

def mosaic(ref,p):
    b,c,h,w=ref.shape
    blocks=ref.view(b,c,2,h//2,2,w//2).permute(0,2,4,1,3,5).reshape(b,4,c,h//2,w//2)
    return join(shuffle(blocks,p))

@torch.no_grad()
def measure(ev,model,ids,ref,emb,r,rms,angles,size,db):
    n=len(r)
    bs=6 if size==256 else 1
    eb=12 if size==256 else 3
    # Exact duplicate phase choices share metric computations.
    a=torch.stack(list(angles.values()))
    keys=torch.cat([torch.arange(n)[None,:,None].expand(len(a),-1,-1),a],2).flatten(0,1)
    keys,inv=keys.unique(dim=0,return_inverse=True)
    parts=[]
    for kb in keys.split(eb*4):
        idx=kb[:,0].long()
        y=unpack(rotate(r[idx],-kb[:,1:].cuda()))
        rec=swinjscc_decode(model,ids,y,rms[idx],size,db,bs)
        parts.append(ev.evaluate(ref[idx],rec,emb[idx],batch_size=eb))
    result={}
    for metric in parts[0]:
        vals=np.concatenate([part[metric] for part in parts])
        assert np.isfinite(vals).all()
        for k,row in zip(angles,vals[inv.numpy()].reshape(-1,n)):
            result.setdefault(k,{})[metric]=torch.from_numpy(row)
    return result,len(keys)

@torch.no_grad()
def run():
    torch.cuda.set_per_process_memory_fraction(2.75*2**30/torch.cuda.get_device_properties(0).total_memory,0)
    ev=ImageEvaluator()
    last=None
    for name in TEST:
        data=get(name)
        size=size_of(name)
        if size!=last:
            model,ids=codec(size)
            last=size
        ref=data['rgb'].float()/255
        emb=ev.dino_features(ref,16)
        for db in DB:
            path=CACHE/f'metrics-{name}-{db}.pt'
            if path.exists():
                continue
            cyc=CACHE/f'cycle-{name}-{db}.pt'
            if not cyc.exists():
                raise FileNotFoundError(f'Run cycle32.py first, missing {cyc}')
            t=time.time()
            ay,history,truth=torch.load(cyc,weights_only=True)
            rows=torch.load(CACHE/f'angles-{name}-{db}.pt',weights_only=True)
            assert torch.equal(truth,rows['A'][O])
            rows['A'][Y]=ay
            x,rms=[v.cuda() for v in data[db]]
            out={}
            for mode,angles in rows.items():
                r,phi=channel(x,name,db,mode=='B')
                target,feat,scale=ref,emb,rms
                if mode=='C':
                    p=permutation(len(x),db,x.device)
                    r,phi=shuffle(r,p),shuffle(phi,p)
                    # Restore the official gain of each source quadrant only at decoding.
                    r=r*rms[p,0][...,None,None,None]
                    scale=torch.ones_like(rms)
                    target=mosaic(ref,p.cpu())
                    feat=ev.dino_features(target,16)
                assert torch.equal(phi.cpu(),angles[O])
                metrics,count=measure(ev,model,ids,target,feat,r,scale,angles,size,db)
                out[mode]=dict(angles=angles,metrics=metrics)
                print(name,db,mode,count,round(time.time()-t,2),peak(),{k:round(float(v['psnr'].mean()),2) for k,v in metrics.items()})
            out['cycle_mse']=history.mean(1)
            out['peak_GiB']=peak()
            torch.save(out,path.with_suffix('.tmp'))
            path.with_suffix('.tmp').replace(path)
if __name__=='__main__':
    run()
