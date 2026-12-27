from data import *
from torch import nn
import torch.nn.functional as F
import math

SNRS=[-4,-1,2,5,8,12]
def training_data():
    zs=[];ks=[]
    for i in range(8):
        z,k,_=load(f'train{i}.pt')
        zs.append(z);ks.append(k)
    return torch.cat(zs).cuda(),torch.cat(ks).cuda()

class Block(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.dw=nn.Conv2d(c,c,3,padding=1,groups=c)
        self.ff=nn.Sequential(nn.LayerNorm(c),nn.Linear(c,2*c),nn.GELU(),nn.Linear(2*c,c))
        self.scale=nn.Parameter(torch.full((c,),.15))
    def forward(self,x):
        h=self.dw(x.permute(0,3,1,2)).permute(0,2,3,1)
        return x+self.ff(h)*self.scale

def unit(x):
    x=x.float()
    return x*x.square().mean((1,2,3),keepdim=True).clamp_min(1e-9).rsqrt()

class Link(nn.Module):
    def __init__(self,d,continuous=False,rotate=False):
        super().__init__()
        self.d=d
        self.continuous=continuous
        self.register_buffer('rotation',torch.linalg.qr(torch.randn(32,32))[0] if rotate else torch.eye(32))
        self.enc=nn.Sequential(nn.Linear(32,64),Block(64),Block(64),nn.LayerNorm(64),nn.Linear(64,d))
        self.dec=nn.Sequential(nn.Linear(d+2,96),Block(96),Block(96),Block(96),nn.LayerNorm(96),
                               nn.Linear(96,32 if continuous else 4096))
    def encode(self,z):
        return unit(self.enc(z@self.rotation))
    def receive(self,y,sigma):
        scale=(1+sigma.square()).rsqrt()
        context=torch.cat([scale,sigma*scale],-1).expand(*y.shape[:-1],2)
        return self.dec(torch.cat([y*scale,context],-1))
    def forward(self,z,sigma,eps):
        return self.receive(self.encode(z)+sigma*eps,sigma)

def splitpower(B,n,pb):
    return (B-n*pb)/(B-n)
def fuse(logits,bit,bnoise,k,sigma,pb):
    u=bit[k]*math.sqrt(pb)+sigma*bnoise
    return logits.float()+(math.sqrt(pb)*u/sigma.square())@bit.T

def getnet(name):
    d=int(name[1])
    net=Link(d,name.startswith('c')).cuda()
    net.load_state_dict(load(name+'.pt'))
    return net.eval()

def train(name,z,k,E,steps=1600,init=None,bit=None,pb=1.,seed=73):
    torch.manual_seed(seed)
    d=int(name[1])
    net=getnet(init) if init else Link(d,name.startswith('c'),name.startswith('r')).cuda()
    net.train()
    rate=0.00045 if init else 0.002
    opt=torch.optim.AdamW(net.parameters(),lr=rate,fused=True)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,rate,steps,pct_start=.08,cycle_momentum=False)
    n=0 if bit is None else bit.shape[1]
    pa=splitpower(d+n,n,pb)
    t=time.time()
    batch=24 if net.continuous else 12
    for step in range(steps):
        j=torch.randint(len(z),(batch,),device=D)
        x,target=z[j],k[j]
        sigma=10**(-(torch.rand(batch,1,1,1,device=D)*16-4)/20)
        eps=torch.randn(*target.shape,d+n,device=D)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            out=net(x,sigma/math.sqrt(pa),eps[...,:d])
        if net.continuous:
            loss=F.mse_loss(out.float(),x)
        else:
            scores=out.float()
            if n:scores=fuse(scores,bit,eps[...,d:],target,sigma,pb)
            ce=F.cross_entropy(scores.flatten(0,2),target.flatten())
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred=scores.softmax(-1)@E
            loss=ce+40*F.mse_loss(pred.float(),E[target])
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step();sched.step()
        if step in (0,99,499,steps-1):
            print(name,step,round(loss.item(),6),mb(),round(time.time()-t,2))
    assert torch.isfinite(loss)
    torch.save(net.state_dict(),name+'.pt')
    return net.eval()

if __name__=='__main__':
    setup()
    z,k=training_data()
    assert len(z)==4000
    E=load('E.pt').cuda()
    for j,name in enumerate(['p3','p4','p5','p6','c4','c6','r3','r5']):
        if not Path(name+'.pt').exists():
            train(name,z,k,E,seed=73+j)
