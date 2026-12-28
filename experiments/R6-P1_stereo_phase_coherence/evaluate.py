import guard
import time
import numpy as np
import torch
import torch.nn.functional as F
from data_bc import Y,X
from models import gpu, Models, check
from pvq import NAMES, RATES, load, warp
from stereo import zncc, mono, refine

QUALITY = ['mse_l','lpips_l','mse_r','lpips_r','latent_l','latent_r','native_r']
DEC = ['zncc','raft','direct']


def direct(left,right,k):
    # Local 3x3 latent cosine correlation, with channel mean removed
    # per view. One latent cell is eight pixels. Undo the signaled phase.
    a,b = [z-z.mean((2,3),keepdim=True) for z in (left,right)]
    def pool(z):
        return F.avg_pool2d(z.sum(1,keepdim=True),3,1,1,count_include_pad=False)
    costs = []
    for i in range(-3,7):
        p = b.roll(i,3)
        valid = (torch.arange(16,device=a.device)-i).reshape(1,1,1,16)
        v = ((valid>=0)&(valid<16)).float()
        num = pool(a*p*v)
        den = (pool(a*a*v)*pool(p*p*v)).clamp_min(1e-8).sqrt()
        costs.append(torch.where(v.bool(),num/den,-2.))
    d = refine(torch.cat(costs,1),-3)*8+k[:,None,None]
    return F.interpolate(d[:,None],size=128,mode='bilinear',align_corners=False)[:,0,Y,X]


def batch(m,arr,clean,left,right,sl):
    a,b,k,off,ref = [torch.as_tensor(arr[key][sl],device='cuda') for key in ('l','r','k','off','ref')]
    src = torch.as_tensor(clean[sl],device='cuda').permute(0,1,4,2,3).float()/255
    l0,r0 = [torch.as_tensor(t[sl],device='cuda') for t in (left,right)]
    unshifted = warp(b,k[:,None])
    def mse(x,y):
        return (x-y).square().mean((1,2,3))
    lat = direct(a,b,k)
    l,r = torch.cat([m.decode(z) for z in torch.cat((a,b)).split(16)]).chunk(2)
    # Last k pixels are filled solely from the received image by reflection.
    v = k[:,None]+torch.arange(128,device=k.device)
    r = F.pad(r,(0,7,0,0),'reflect').gather(3,v[:,None,None].expand(-1,3,128,-1))
    quality = torch.stack([*mono(m,l,src[:,0]),*mono(m,r,src[:,1]),mse(a,l0),mse(unshifted,r0),mse(b,ref)],1)
    z = zncc(l,r,-16,47,51,108,4,124,0)
    flow = m.flow(l,r)[:,Y,X]
    return torch.stack([z,flow,lat],1)+off[:,None,None,None],quality


def main():
    model = Models()
    inputs = {}
    for task in ('B','C'):
        base = load(task)
        inputs[task] = (np.load(guard.CACHE/(task+'pixels.npz'))['clean'],base['left'],base['base'])
    with gpu('BC decode and match'):
        model.cuda()
        for task in inputs:
            for rate in RATES:
                for c in range(len(NAMES)):
                    check()
                    key = f'{task}{rate}_{c}'
                    with np.load(guard.CACHE/(key+'.npz')) as data:
                        arr = dict(data)
                    maps,q = [],[]
                    for i in range(0,len(arr['l']),32):
                        check()
                        p,t = batch(model,arr,*inputs[task],slice(i,i+32))
                        maps.append(p.cpu().numpy())
                        q.append(t.cpu().numpy())
                    maps,q = np.concatenate(maps),np.concatenate(q)
                    assert np.isfinite(maps).all() and np.isfinite(q).all()
                    np.savez(guard.CACHE/(key+'out.npz'),maps=maps,q=q)
                    print(key,time.strftime('%T'),flush=True)


if __name__=='__main__':
    main()
