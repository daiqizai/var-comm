"""Phase conventions and zero-pilot receivers. Blocks are TL, TR, BL, BR."""
import math
import torch
from torch import nn
import torch.nn.functional as F

Q = math.pi/2
LEFT,RIGHT=[0,1,3,2],[1,3,2,0]

def pack(x):
    b,k,h,w=x.shape
    z=torch.complex(*x.chunk(2,1))
    return z.reshape(b,k//2,2,h//2,2,w//2).permute(0,2,4,1,3,5).reshape(b,4,k//2,h//2,w//2)

def join(p):
    b,_,c,h,w=p.shape
    return p.reshape(b,2,2,c,h,w).permute(0,3,1,4,2,5).reshape(b,c,2*h,2*w)

def unpack(z):
    p=join(z)
    return torch.cat((p.real,p.imag),1)

def unit(theta):
    return torch.complex(theta.cos(),theta.sin())

def rotate(z,theta):
    return z*unit(theta)[...,None,None,None]

def noisy(z,db):
    return z+torch.randn_like(z)*10**(-db/20)

def turns(device):
    return torch.arange(4,device=device)

def grid(device):
    return torch.cartesian_prod(*[turns(device)]*4)

def shuffled(z,offsets):
    return torch.stack([v.roll(d,0) for v,d in zip(z.unbind(1),offsets)],1)

def input_planes(z,db):
    x=torch.cat([z.real,z.imag],2)
    s=torch.full_like(x[:,:,:1],(db-7.)/6.)
    return torch.cat([x,s],2).flatten(1,2)

class Marginal(nn.Module):
    """Four separate scalar energies, implemented as grouped convolutions."""
    def __init__(self, width=40):
        super().__init__()
        def conv(a,b,k=3):
            return nn.Conv2d(4*a,4*b,k,padding=k//2,groups=4)
        self.net=nn.Sequential(conv(9,width,1),nn.SiLU(),conv(width,width),nn.SiLU(),
                               conv(width,width),nn.SiLU(),conv(width,width,1),nn.SiLU(),
                               conv(width,1,1))
    def forward(self,z,db):
        return self.net(input_planes(z,db).contiguous(memory_format=torch.channels_last)).sum((2,3))/8
    def candidates(self,z,db,a):
        b,n=a.shape[:2]
        x=rotate(z[:,None],-a).flatten(0,1)
        return self(x,db).view(b,n,4)

class Direct(nn.Module):
    """Supervised, full spatial context and four four-way prediction heads."""
    def __init__(self,width=80):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(9,width,1),nn.SiLU(),
                               nn.Conv2d(width,width,3,padding=1),nn.SiLU(),
                               nn.Conv2d(width,width,3,padding=1),nn.SiLU(),
                               nn.Conv2d(width,width,3,padding=1),nn.SiLU(),
                               nn.Conv2d(width,4,1),nn.AdaptiveAvgPool2d(2))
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
    """Complex cross-products transform by the difference of packet phases."""
    l,r=seams(z)
    def prod(a,b):
        return (a @ b.adjoint()).flatten(-2)/a.shape[-1]
    def norm(x):
        return x*(x.abs().square().mean(-2,keepdim=True)+.15).rsqrt()
    g=z.mean((-1,-2),keepdim=False).unsqueeze(-1)
    return torch.cat([prod(l,r),prod(norm(l),norm(r)),prod(g[:,LEFT],g[:,RIGHT])],-1)

class EdgeLayer(nn.Module):
    """ConvNeXt-style circular depthwise convolution on the four seams."""
    def __init__(self,w):
        super().__init__()
        self.depth=nn.Conv1d(w,w,3,padding=1,padding_mode='circular',groups=w)
        self.mix=nn.Sequential(nn.LayerNorm(w),nn.Linear(w,2*w),nn.GELU(),nn.Linear(2*w,w))
    def forward(self,x):
        return x+self.mix(self.depth(x.transpose(1,2)).transpose(1,2))

class Copula(nn.Module):
    def __init__(self,w=64):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(99,w),nn.GELU(),EdgeLayer(w),EdgeLayer(w),nn.Linear(w,1))
        self.register_buffer('direction',torch.tensor([[1.,0.],[0.,1.],[-1.,0.],[0.,-1.]]))
    def forward(self,f,db):
        s=torch.full_like(f[...,:1].real,(db-7.)/6.)
        x=torch.cat([f.real,f.imag,s,self.direction.expand(*f.shape[:-2],4,2)],-1)
        return self.net(x.flatten(0,-3)).sum((1,2)).view(*x.shape[:-2])
    def candidates(self,f,db,a):
        # Fix global gauge exactly on the integer grid. a is in radians.
        return self(f[:,None]*unit(a[...,RIGHT]-a[...,LEFT])[...,None],db)

def score(m,c,z,db):
    a=grid(z.device)
    states=a*Q
    n=len(z)
    m4=m.candidates(z,db,(turns(z.device)*Q)[None,:,None].expand(n,-1,4))
    sm=m4[:,a,turns(z.device)].sum(-1)
    f=features(z)
    # All 256 states, with identical features for globally equivalent choices.
    sc=c(f[:,None]*unit(((a[:,RIGHT]-a[:,LEFT])%4)*Q)[None,:,:,None],db)
    return sm,sc

def refine(m,c,z,db,initial,weight,steps=15):
    """Adam on four angles per sample, retaining the best iterate for each."""
    f=features(z)
    a=initial.detach().clone().requires_grad_()
    opt=torch.optim.Adam([a],lr=.15)
    best=torch.full_like(initial[:,0],-torch.inf)
    pred=a.detach().clone()
    with torch.enable_grad():
        for i in range(steps+1):
            e=m(z*unit(-a)[...,None,None,None],db).sum(-1)
            if weight:
                e=e+weight*c.candidates(f,db,a[:,None]).flatten()
            take=e.detach()>best
            pred=torch.where(take[:,None],a.detach(),pred)
            best=torch.maximum(best,e.detach())
            if i==steps:
                break
            opt.zero_grad(set_to_none=True)
            (-e.sum()).backward()
            opt.step()
    return pred

def tv(z):
    """Coordinate descent of unweighted squared latent seam differences."""
    l,r=seams(z)
    dot=(l*r.conj()).sum((-2,-1))
    states=grid(z.device)
    corr=unit((states[:,RIGHT]-states[:,LEFT])*Q)
    vals=(dot[:,None]*corr).real.sum(-1)
    # Four deterministic starts with TL pinned. No global reference is available.
    u=turns(z.device)
    a=torch.stack([torch.zeros_like(u),u,2*u%4,3*u%4],1).expand(len(z),-1,-1).clone()
    radix=torch.tensor([64,16,4,1],device=z.device)
    def quality(x):
        return vals.gather(1,(x*radix).sum(-1).reshape(len(z),-1)).reshape(x.shape[:-1])
    for _ in range(4):
        for j in (1,2,3):
            cand=a[:,:,None,:].expand(-1,-1,4,-1).clone()
            cand[...,j]=u
            a[...,j]=quality(cand).argmax(-1)
    return a[torch.arange(len(z),device=z.device),quality(a).argmax(1)]*Q
