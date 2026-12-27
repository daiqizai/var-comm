import math
import torch
from config32 import TEST

Q = math.pi/2
def pack(x):
    b,k,h,w=x.shape
    assert k==32 and h==w and h in (16,32)
    z=torch.complex(x[:,::2],x[:,1::2])
    return z.reshape(b,16,2,h//2,2,w//2).permute(0,2,4,1,3,5).reshape(b,4,16,h//2,w//2)

def join(p):
    b,_,c,h,w=p.shape
    return p.reshape(b,2,2,c,h,w).permute(0,3,1,4,2,5).reshape(b,c,2*h,2*w)

def unpack(z):
    p=join(z)
    return torch.stack([p.real,p.imag],2).flatten(1,2)

def unit(a):
    return torch.complex(a.cos(),a.sin())

def rotate(z,a):
    return z*unit(a)[...,None,None,None]

def grid(device):
    return torch.cartesian_prod(*[torch.arange(4,device=device)]*4)

def channel(x,name,db,continuous=False):
    s=321000+100*('dev',*TEST).index(name)+db+50*continuous
    rng=torch.Generator(device=x.device).manual_seed(s)
    z=pack(x)
    assert torch.equal(unpack(z),x)
    if continuous:
        phi=torch.rand(z.shape[:2],generator=rng,device=x.device)*(4*Q)
    else:
        phi=torch.randint(4,z.shape[:2],generator=rng,device=x.device)*Q
    n=torch.randn(z.shape,dtype=z.dtype,device=x.device,generator=rng)*10**(-db/20)
    return rotate(z,phi)+n,phi

def permutation(n,db,device):
    # A fresh random ordering and four different sources per row.
    g=torch.Generator().manual_seed(90210+100*n+db)
    p=torch.randperm(n,generator=g)
    d=torch.randperm(n,generator=g)[:4]
    return torch.stack([p.roll(int(i)) for i in d],1).to(device)

def shuffle(x,p):
    return x[p,torch.arange(4,device=x.device)]
