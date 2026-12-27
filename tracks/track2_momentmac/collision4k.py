"""Anonymous encoders and receivers. Tokens have shape (N,16,16,C)."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

MODELS=['MomentMAC_Full','Unstructured_PIT_MAC','LocalQuad_MAC','RandomMoment_MAC','EqualEnergy_TDMA']
def rms(x):
    return x.square().mean((1,2,3),keepdim=True).clamp_min(1e-12).sqrt()

def edges(v):
    # Four directed offsets from each site with zero boundary values
    a,b,c,d=v.unbind(-1)
    return v*torch.stack((F.pad(a[:,:,1:],(0,1)),F.pad(b[:,1:],(0,0,0,1)),
                          F.pad(c[:,1:,1:],(0,1,0,1)),F.pad(d[:,1:,:-1],(1,0,0,1))),-1)

class Next(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.spatial=nn.Conv2d(d,d,5,padding=2,groups=d)
        self.mlp=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,4*d),nn.GELU(approximate='tanh'),nn.Linear(4*d,d))
    def forward(self,x):
        y=self.spatial(x.permute(0,3,1,2)).permute(0,2,3,1)
        return x+self.mlp(y).to(x.dtype)

class Attention(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.qkv=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,3*d))
        self.out=nn.Linear(d,d)
        self.mlp=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,3*d),nn.GELU(approximate='tanh'),nn.Linear(3*d,d))
    def forward(self,x):
        b,h,w,d=x.shape
        q,k,v=self.qkv(x).view(b,h*w,3,d//64,64).permute(2,0,3,1,4).unbind()
        z=F.scaled_dot_product_attention(q,k,v)
        x=x+self.out(z.transpose(1,2).reshape_as(x))
        return x+self.mlp(x)

def positions(d):
    t=torch.arange(16)[:,None]*torch.exp(torch.arange(d//4)*(-math.log(100.)/(d//4)))
    a=torch.cat((t.sin(),t.cos()),1)[:,None].expand(16,16,-1)
    return torch.cat((a,a.transpose(0,1)),2)[None]

def frame(d,n):
    return torch.cat([torch.linalg.qr(torch.randn(d,d))[0] for _ in range(math.ceil(n/d))])[:n]

class Collision(nn.Module):
    def __init__(self,kind,d=320):
        super().__init__()
        assert kind in MODELS
        self.kind=kind
        self.oma=kind=='EqualEnergy_TDMA'
        self.moment=kind in ('MomentMAC_Full','LocalQuad_MAC','RandomMoment_MAC')
        self.edge=kind in ('MomentMAC_Full','RandomMoment_MAC')
        self.nq=10 if self.edge else 12
        width=self.nq if self.moment else (12 if self.oma else 24)
        self.enc=nn.Sequential(nn.Linear(16,128),Next(128),nn.LayerNorm(128),nn.Linear(128,width))
        if self.moment:
            self.w=nn.Parameter(frame(width,self.nq+int(self.edge)*4),requires_grad=kind!='RandomMoment_MAC')
            self.register_buffer('scale',torch.ones(2))
        self.stem=nn.Linear(16 if self.oma else (48 if self.moment else 32),d)
        self.register_buffer('pos',positions(d))
        self.decoder=nn.Sequential(Next(d),Attention(d),Attention(d),nn.LayerNorm(d),
                                    nn.Linear(d,16 if self.oma else 32))
    def encode(self,x):
        u=self.enc(x).float()
        u=u/rms(u)
        if not self.moment:
            return u*math.sqrt(2) if self.oma else u
        with torch.autocast('cuda',enabled=False):
            f=F.linear(u,F.normalize(self.w,dim=1))
            q=f[...,:self.nq].square()-1
            rq=rms(q)
            branches=[u,q/rq]
            re=rq
            if self.edge:
                e=edges(f[...,self.nq:])
                re=rms(e)
                branches.append(e/re)
            if self.training:
                with torch.no_grad():
                    self.scale.lerp_(torch.stack((rq.mean(),re.mean())),0.02)
            v=torch.cat(branches,-1)
            return v/rms(v)
    def residual(self,y,H,sigma):
        # Remove the predicted weighted-mean moment. Use training statistics only.
        with torch.autocast('cuda',enabled=False):
            f=F.linear(y[...,:self.nq],F.normalize(self.w,dim=1))
            q=(f[...,:self.nq].square()-sigma.square())/H-H
            parts=[y,H*(self.scale[0]*y[...,self.nq:2*self.nq]-q)]
            if self.edge:
                parts.append(H*self.scale[1]*y[...,-4:]-edges(f[...,self.nq:]))
            return torch.cat(parts,-1)
    def receive(self,y,h,sigma):
        b=len(h)
        if self.oma:
            y=y.reshape(b,16,16,2,12).permute(0,3,1,2,4).reshape(-1,16,16,12)
            gain=h.reshape(-1,1,1,1)
            s=sigma.repeat_interleave(2,dim=0)
            cond=torch.cat((gain,s,gain.square(),s.square()),-1)
        else:
            hi,lo=h.amax(1),h.amin(1)
            H=(hi+lo).clamp_min(1e-4)
            if self.moment:
                y=self.residual(y,H,sigma)
            cond=torch.cat((hi,lo,sigma,H,hi-lo,sigma.square(),hi*lo),-1)
        inp=torch.cat((y,cond.expand(-1,16,16,-1)),-1)
        x=self.stem(F.pad(inp,(0,self.stem.in_features-inp.shape[-1])))
        z=self.decoder(x+0.08*self.pos.to(x.dtype)).float()
        if self.oma:
            return z.reshape(b,2,16,16,16)
        return z.reshape(b,16,16,2,16).permute(0,3,1,2,4)
    def forward(self,x,h,sigma,noise):
        c=self.encode(x.flatten(0,1)).unflatten(0,(-1,2))*h
        y=c.permute(0,2,3,1,4).flatten(-2) if self.oma else c.sum(1)
        return self.receive(y+sigma*noise,h,sigma)

def pit(pred,truth):
    # One assignment per pair across the entire spatial grid
    a=(pred-truth).abs().mean((2,3,4)).sum(1)
    b=(pred-truth.flip(1)).abs().mean((2,3,4)).sum(1)
    return torch.minimum(a,b).mean()
