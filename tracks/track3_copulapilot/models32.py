"""Frozen-codec receiver networks. Inputs are noisy complex TL/TR/BL/BR."""
import torch
from torch import nn
from packets32 import Q,unit,rotate,join,grid

LEFT,RIGHT=[0,1,3,2],[1,3,2,0]

class Marginal(nn.Module):
    """Four independent networks via grouped convolution; no batch statistics."""
    def __init__(self,w=48):
        super().__init__()
        def conv(a,b,k=3):
            return nn.Conv2d(4*a,4*b,k,padding=k//2,groups=4)
        self.net=nn.Sequential(conv(33,w,1),nn.SiLU(),conv(w,w),nn.SiLU(),
                               conv(w,w),nn.SiLU(),conv(w,1,1),nn.AdaptiveAvgPool2d(1))
    def forward(self,z,db):
        s=torch.full_like(z[:,:,:1].real,(db-7.)/6.)
        x=torch.cat([z.real,z.imag,s],2).flatten(1,2)
        return self.net(x.contiguous(memory_format=torch.channels_last)).flatten(1)*8

class Direct(nn.Module):
    """Discrete supervised baseline with full spatial context."""
    def __init__(self,w=96):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(33,w,1),nn.SiLU(),
                               nn.Conv2d(w,w,3,padding=1),nn.SiLU(),
                               nn.Conv2d(w,w,3,padding=1),nn.SiLU(),
                               nn.Conv2d(w,w,3,padding=1),nn.SiLU(),
                               nn.Conv2d(w,4,1),nn.AdaptiveAvgPool2d(2))
    def forward(self,z,db):
        raw=join(z)
        x=torch.cat([raw.real,raw.imag,torch.full_like(raw[:,:1].real,(db-7.)/6.)],1)
        return self.net(x.contiguous(memory_format=torch.channels_last)).flatten(2).transpose(1,2)*8

def seams(z):
    a,b,c,d=z.unbind(1)
    l=torch.stack([a[...,-1],b[...,-1,:],d[...,0],c[...,0,:]],1)
    r=torch.stack([b[...,0],d[...,0,:],c[...,-1],a[...,-1,:]],1)
    return l,r

def features(z):
    """No per-packet channels: only cross-products of distinct packets."""
    l,r=seams(z)
    def prod(a,b):
        return (a @ b.adjoint()).flatten(-2)/a.shape[-1]
    def norm(x):
        return x*(x.abs().square().mean(-2,keepdim=True)+.15).rsqrt()
    g=z.mean((-1,-2)).unsqueeze(-1)
    return torch.cat([prod(l,r),prod(norm(l),norm(r)),prod(g[:,LEFT],g[:,RIGHT])],-1)

class EdgeLayer(nn.Module):
    """ConvNeXt-style residual depthwise convolution on four seams."""
    def __init__(self,w):
        super().__init__()
        self.depth=nn.Conv1d(w,w,3,padding=1,padding_mode='circular',groups=w)
        self.mix=nn.Sequential(nn.LayerNorm(w),nn.Linear(w,2*w),nn.GELU(),nn.Linear(2*w,w))
    def forward(self,x):
        return x+self.mix(self.depth(x.transpose(1,2)).transpose(1,2))

class Copula(nn.Module):
    def __init__(self,w=96):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(1539,w),nn.GELU(),EdgeLayer(w),EdgeLayer(w),nn.Linear(w,1))
        self.register_buffer('direction',torch.tensor([[1.,0.],[0.,1.],[-1.,0.],[0.,-1.]]))
    def forward(self,f,db):
        s=torch.full_like(f[...,:1].real,(db-7.)/6.)
        x=torch.cat([f.real,f.imag,s,self.direction.expand(*f.shape[:-2],4,2)],-1)
        return self.net(x.flatten(0,-3)).sum((1,2)).view(*x.shape[:-2])
    def candidates(self,f,db,a):
        return self(f*unit(a[...,RIGHT]-a[...,LEFT])[...,None],db)

def networks():
    m=Marginal().cuda().to(memory_format=torch.channels_last)
    c=Copula().cuda()
    direct=Direct().cuda().to(memory_format=torch.channels_last)
    return nn.ModuleList([m,c,direct])

@torch.no_grad()
def scores(m,c,r,db):
    """One batched evaluation per network. Reuse each independent marginal logit."""
    a=grid(r.device)
    q=torch.arange(4,device=r.device)
    sm,sc=[],[]
    # Batch over images only. All 256 hypotheses of each image stay together.
    diff=(a[:,RIGHT]-a[:,LEFT])%4
    for z in r.split(24):
        y=rotate(z[:,None],-Q*q[None,:,None]).flatten(0,1)
        unary=m(y,db).view(len(z),4,4)
        sm.append(unary[:,a,q].sum(-1))
        sc.append(c(features(z)[:,None]*unit(diff*Q)[None,:,:,None],db))
    return torch.cat(sm),torch.cat(sc)

def refine(m,c,r,db,initial,lam):
    """Adam ascent in radians. lam=None selects the marginal-only receiver."""
    f=features(r)
    a=initial.clone().detach().requires_grad_()
    opt=torch.optim.Adam([a],lr=.12)
    pred=a.detach().clone()
    best=torch.full_like(a[:,0],-torch.inf)
    with torch.enable_grad():
        for i in range(21):
            e=m(rotate(r,-a),db).sum(-1)
            if lam is not None:
                e=lam*e+c.candidates(f,db,a)
            take=e.detach()>best
            pred=torch.where(take[:,None],a.detach(),pred)
            best=torch.maximum(best,e.detach())
            if i==20:
                break
            opt.zero_grad(set_to_none=True)
            (-e.sum()).backward()
            opt.step()
    return pred.remainder(4*Q)
