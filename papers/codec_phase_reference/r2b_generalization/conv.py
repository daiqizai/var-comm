"""Matched quadrant-local codecs. Odd layers trade additive biases for gains."""
import torch
from torch import nn
import torch.nn.functional as F

def tiles(x):
    b,c,h,w=x.shape
    return x.reshape(b,c,2,h//2,2,w//2).permute(0,2,4,1,3,5).reshape(4*b,c,h//2,w//2).contiguous(memory_format=torch.channels_last)

def merge(x):
    n,c,h,w=x.shape
    return x.reshape(n//4,2,2,c,h,w).permute(0,3,1,4,2,5).reshape(n//4,c,h*2,w*2)

class Conv(nn.Module):
    def __init__(self,i,o,k,odd,step=1,up=False,groups=1):
        super().__init__()
        self.op=(nn.ConvTranspose2d if up else nn.Conv2d)(i,o,k,step,(k-1)//2,groups=groups,bias=not odd)
        self.gain=nn.Parameter(torch.ones(o)) if odd else None
    def forward(self,x):
        x=self.op(x)
        return x if self.gain is None else x*self.gain.to(x.dtype)[None,:,None,None]

class Block(nn.Module):
    def __init__(self,d,odd):
        super().__init__()
        self.odd=odd
        self.dw=Conv(d,d,5,odd,groups=d)
        self.norm=nn.RMSNorm(d,eps=1e-5) if odd else nn.LayerNorm(d)
        self.a=Conv(d,d*4,1,odd)
        self.b=Conv(d*4,d,1,odd)
        self.act=nn.Tanh() if odd else nn.GELU()
        self.skip=nn.Parameter(torch.full((d,),.1))
        if odd:
            self.gate=nn.Parameter(torch.ones(d))
    def forward(self,x,film):
        y=self.dw(x).permute(0,2,3,1)
        y=self.norm(y).to(x.dtype)
        if self.odd:
            y=y*self.gate.to(x.dtype)
        s,t=film[:,None,None,:].chunk(2,-1)
        y=y*(1+s.tanh())
        y=y*(1+t.tanh()) if self.odd else y+t
        return x+self.b(self.act(self.a(y.permute(0,3,1,2))))*self.skip.to(x.dtype)[None,:,None,None]

class Side(nn.Module):
    def __init__(self,odd,dec,d=160):
        super().__init__()
        self.odd,self.dec=odd,dec
        act=nn.Tanh if odd else nn.GELU
        self.spatial=nn.Sequential(Conv(d,96,4,odd,2,True),act(),Conv(96,48,4,odd,2,True),nn.PixelShuffle(4)) if dec else nn.Sequential(nn.PixelUnshuffle(4),Conv(48,96,4,odd,2),act(),Conv(96,d,4,odd,2))
        self.link=Conv(32,d,3,odd) if dec else Conv(d,32,3,odd)
        self.blocks=nn.ModuleList([Block(d,odd) for _ in range(6)])
        self.film=nn.Sequential(nn.Linear(1,48),nn.Tanh(),nn.Linear(48,12*d))
        nn.init.zeros_(self.film[-1].bias)
        self.film[-1].weight.data.mul_(.05)
    def forward(self,x,snr):
        z=(self.link if self.dec else self.spatial)(tiles(x))
        f=self.film((snr.reshape(-1,1)-7)/6).repeat_interleave(4,0).chunk(6,1)
        for blk,cond in zip(self.blocks,f):
            z=blk(z,cond)
        z=merge((self.spatial if self.dec else self.link)(z)).float()
        if self.dec:
            z=z.tanh() if self.odd else z.sigmoid()
        return z

def normalized(z):
    scale=(2*z.square().mean((1,2,3),keepdim=True)).clamp_min(1e-10).sqrt()
    return z/scale,scale

class Codec(nn.Module):
    def __init__(self,odd):
        super().__init__()
        self.odd=odd
        self.encoder=Side(odd,False)
        self.decoder=Side(odd,True)
    def forward(self,x,snr,noise):
        z,r=normalized(self.encoder(2*x-1 if self.odd else x,snr))
        out=self.decoder((z+noise)*r,snr)
        return .5*(out+1) if self.odd else out
