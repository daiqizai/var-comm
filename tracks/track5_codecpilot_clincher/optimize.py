"""Full-frame coarse searches and gradient-based receiver adaptation. No source RGB."""
import math
import time
import torch
from tier12_common import load_official_swinjscc
from tier12_common.backbones import _swin_mod
from protocol import (setup, SWIN_DATA, CACHE, load, save, peak, inputs, agc, equalize,
                      unpack, Q, SIZES)

class Projection:
    """Same frozen layers and normalization as tier12_common, with autograd and half activations."""
    def __init__(self):
        self.net,ids = load_official_swinjscc(256)
        assert not self.net.training and not any(p.requires_grad for p in self.net.parameters())
        self.net.half()
        self.ids = torch.tensor(ids[:32], device='cuda')

    def __call__(self, y, rms, db):
        e,d = self.net.encoder,self.net.decoder
        b = len(y)
        snr = y.new_full((b,1),db)
        z = (y*math.sqrt(2)*rms[:,:,None,None]).half()
        z = z.new_zeros(b,320,16,16).index_copy_(1,self.ids,z)
        z = _swin_mod(d,z.flatten(2).transpose(1,2).contiguous(),snr)
        for layer in d.layers:
            z = layer(z)
        rgb = z.reshape(b,256,256,3).permute(0,3,1,2).clamp(0,1)
        z = e.patch_embed(rgb)
        for layer in e.layers:
            z = layer(z)
        z = _swin_mod(e,e.norm(z),snr,'1')
        z = _swin_mod(e,z,torch.full_like(snr,32))
        z = z.transpose(1,2).reshape(b,320,16,16).index_select(1,self.ids).float()
        return z/(2*z.square().mean((1,2,3),keepdim=True).clamp_min(1e-8)).sqrt()

    def loss(self,r,rms,db,a,lg):
        y = unpack(equalize(r,a,lg.exp()))
        return (self(y,rms,db)-y).square().mean((1,2,3))

@torch.no_grad()
def search(project,r,rms,db,joint):
    a = r.real.new_zeros(len(r),4)
    lg = agc(r,db).log() if joint else torch.zeros_like(a)
    best = project.loss(r,rms,db,a,lg)
    history = [best]
    for group in range(4):
        losses = [best]
        for j in range(1,8):
            a[:,group] = j*Q/2
            losses.append(project.loss(r,rms,db,a,lg))
        best,k = torch.stack(losses).min(0)
        a[:,group] = k*Q/2
        history.append(best)
    coarse = a.clone()
    pars = [a,lg] if joint else [a]
    m,v = [[torch.zeros_like(p) for p in pars] for _ in range(2)]
    for i in range(12):
        with torch.enable_grad():
            for p in pars:
                p.requires_grad_(True)
            loss = project.loss(r,rms,db,a,lg)
            # Scale the backward pass to protect small half-precision gradients.
            grad = torch.autograd.grad(loss.sum()*128,pars)
        history.append(loss.detach())
        factor = .15+.85*.5*(1+math.cos(math.pi*i/11))
        for p,g,first,second,lr in zip(pars,grad,m,v,[.135,.012]):
            p.requires_grad_(False)
            g = g/128
            first.lerp_(g,.1)
            second.lerp_(g.square(),.001)
            step = (first/(1-.9**(i+1)))/((second/(1-.999**(i+1))).sqrt()+1e-8)
            p.add_(step,alpha=-lr*factor)
    history.append(project.loss(r,rms,db,a,lg))
    return dict(coarse=coarse,phase=a,gain=lg.exp(),losses=torch.stack(history,1))

def main():
    setup()
    project = Projection()
    for name in ['kodak','coco','imagenet']:
        data = load(SWIN_DATA/f'{name}.pt')
        assert project.ids.tolist()==data['ids']
        for joint in ([False,True] if name!='imagenet' else [False]):
            for db in ([4,10] if joint else [4,7,10]):
                path = CACHE/f'{"B" if joint else "A"}-{name}-{db}.pt'
                if path.exists():
                    continue
                start = time.monotonic()
                r,rms,target,alpha = inputs(name,db,data,joint)
                bs = 16
                rows = []
                for rb,sb in zip(r.split(bs),rms.split(bs)):
                    try:
                        rows.append(search(project,rb,sb,db,joint))
                    except torch.cuda.OutOfMemoryError:
                        print('retry in half batches',peak())
                        for x,y in zip(rb.chunk(2),sb.chunk(2)):
                            rows.append(search(project,x,y,db,joint))
                out = {k:torch.cat([row[k] for row in rows]).cpu() for k in rows[0]}
                assert all(v.isfinite().all() for v in out.values())
                out.update(truth=target.cpu(),peak=peak(),seconds=time.monotonic()-start)
                save(out,path)
                delta = (out['phase']-out['truth']).cos()
                print(path.name,round(out['seconds'],2),peak(),delta.mean().item(),
                      (delta<-.7071).float().mean().item(),out['losses'].mean(0)[[0,4,-1]].tolist())
if __name__=='__main__':
    main()
