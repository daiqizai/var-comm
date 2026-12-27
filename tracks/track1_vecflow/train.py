"""Train the two matched rectified flows. Captured steps retain GPU RNG state across replays."""
import copy,math,time
import torch
from torch import nn
from torch.nn import functional as F
from data_flow import CACHE,HERE,limit

def expand(t):
    return t.repeat_interleave(4,dim=1)[:,:,None,None]

class Block(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.conv=nn.Conv2d(c,c,3,padding=1)
        self.norm=nn.LayerNorm(c,elementwise_affine=False)
        self.out=nn.Conv2d(c,c,3,padding=1)
    def forward(self,x,ab):
        a,b=ab[:,None,None,:].chunk(2,-1)
        h=self.norm(self.conv(x).permute(0,2,3,1)).to(a.dtype)
        return x+self.out(F.silu(h*(1+a)+b).permute(0,3,1,2))

class Flow(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('freq',math.pi*torch.logspace(0,math.log10(16),16))
        self.widths=[128,128,192,192,192,128,128]
        self.time=nn.Sequential(nn.Linear(128,192),nn.SiLU(),nn.Linear(192,2*sum(self.widths)))
        self.stem=nn.Conv2d(16,128,3,padding=1)
        self.blocks=nn.ModuleList(Block(c) for c in self.widths)
        self.down=nn.Conv2d(128,192,2,stride=2)
        self.up=nn.Conv2d(192,128,1)
        self.read=nn.Conv2d(128,16,3,padding=1)
    def forward(self,x,t):
        angle=t[:,:,None]*self.freq
        ab=self.time(torch.cat([angle.cos(),angle.sin()],-1).flatten(1))
        h=self.stem(x.contiguous(memory_format=torch.channels_last))
        for i,(blk,film) in enumerate(zip(self.blocks,ab.split([2*c for c in self.widths],1))):
            if i==2:
                skip=h
                h=self.down(h)
            if i==5:
                h=skip+F.interpolate(self.up(h),scale_factor=2)
            h=blk(h,film)
        return self.read(h).float()

def train(data,vector):
    name='VecFlow' if vector else 'ScalarFlow'
    torch.manual_seed(27182)
    net=Flow().cuda().to(memory_format=torch.channels_last)
    ema=copy.deepcopy(net).requires_grad_(False)
    params=list(net.parameters())
    avg=list(ema.parameters())
    count=sum(p.numel() for p in params)
    print(name,count)
    start=time.monotonic()
    steps=4000
    idx=torch.arange(1,steps+1,device='cuda')
    rates=3e-4*torch.minimum(idx/120,torch.ones_like(idx))*(.55+.45*torch.cos(math.pi*idx/steps))
    lr=rates[0].clone()
    opt=torch.optim.AdamW(params,lr=lr,weight_decay=.01,betas=(.9,.99),fused=True,capturable=True)
    def step():
        opt.zero_grad(set_to_none=True)
        x=data[torch.randint(len(data),(64,),device='cuda')]
        eps=torch.randn_like(x)
        diag=torch.rand((64,1),device='cuda')
        ind=torch.rand((64,4),device='cuda')
        mask=torch.rand((64,1),device='cuda')<.75
        t=torch.where(mask,ind,diag) if vector else diag.expand(-1,4)
        z=x+expand(t)*(eps-x)
        with torch.autocast('cuda',torch.bfloat16):
            loss=F.mse_loss(net(z,t),eps-x)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.)
        opt.step()
        torch._foreach_lerp_(avg,[p.detach() for p in params],.01)
        return loss.detach()
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    losses=torch.empty_like(rates)
    with torch.cuda.stream(stream):
        for i in range(5):
            lr.copy_(rates[i])
            losses[i]=step()
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        value=step()
    for i in range(5,steps):
        lr.copy_(rates[i])
        graph.replay()
        losses[i]=value
        if (i+1)%500==0 or i==49:
            print(name,i+1,losses[max(i-99,0):i+1].mean().item(),time.monotonic()-start)
    assert torch.isfinite(losses).all() and losses.unique().numel()>3900
    assert all(int(opt.state[p]['step'].item())==steps for p in params)
    info=dict(independent_fraction=.75 if vector else 0.,params=count,steps=steps,loss_per_100=losses.reshape(-1,100).mean(1).tolist(),
              seconds=time.monotonic()-start,peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
    torch.save(dict(info=info,model=ema.state_dict(),loss=losses),HERE/(name+'.pt'))
    print(info)

if __name__=='__main__':
    limit()
    data=torch.load(CACHE,map_location='cpu',weights_only=True)['train'].cuda()
    for vector in [False,True]:
        train(data,vector)
        torch.cuda.empty_cache()
