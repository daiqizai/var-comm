import math,time,json,os
from pathlib import Path
from conv import *
torch.backends.cuda.matmul.allow_tf32=True
torch.backends.cudnn.allow_tf32=True
assert torch.cuda.device_count()==1 and os.environ['CUDA_VISIBLE_DEVICES']=='3'

def loss_fn(y,x):
    mse=(y-x).square().mean()
    a,b,aa,bb,ab=[F.avg_pool2d(v,8) for v in (x,y,x*x,y*y,x*y)]
    ssim=((2*a*b+.0001)*(2*(ab-a*b)+.0009)/((a*a+b*b+.0001)*(aa-a*a+bb-b*b+.0009))).mean()
    return torch.stack([mse+.1*(1-ssim),mse,ssim])

def train(data,odd):
    name='odd' if odd else 'standard'
    torch.manual_seed(9203)
    net=Codec(odd).cuda().to(memory_format=torch.channels_last)
    params=sum(p.numel() for p in net.parameters())
    print(name,params)
    lr=torch.tensor(.00004,device='cuda')
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.005,fused=True,capturable=True)
    # Identical random draws for both runs, including warm-up steps.
    torch.manual_seed(2809)
    def step():
        x=data.index_select(0,torch.randint(4000,(64,),device='cuda')).float()/255
        snr=torch.rand(64,device='cuda')*12+1
        noise=torch.randn(64,32,16,16,device='cuda')*(.5*10**(-snr*.1)).sqrt()[:,None,None,None]
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',torch.bfloat16):
            y=net(x,snr,noise)
        vals=loss_fn(y,x)
        vals[0].backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        return vals.detach()
    start=time.monotonic()
    for _ in range(5): step()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
        out=step()
    hist=[]
    for i in range(6,4001):
        rate=.00045*min(i/150,1)*(.06+.94*(1+math.cos(math.pi*max(0,i-150)/3850))/2)
        lr.fill_(rate)
        graph.replay()
        if i in (6,20,50) or i%100==0:
            vals=out.tolist()
            assert all(map(math.isfinite,vals))
            hist.append([i,rate,*vals,time.monotonic()-start])
            print(name,i,round(-10*math.log10(vals[1]),2),round(vals[2],4),round(hist[-1][-1],2))
        if i%1000==0:
            assert int(next(iter(opt.state.values()))['step'].item())==i
            torch.save(net.state_dict(),name+'.tmp')
            os.replace(name+'.tmp',name+'.pt')
            Path(name+'.json').write_text(json.dumps(dict(steps=i,params=params,log_columns=['step','lr','loss','mse','ssim','elapsed_s'],log=hist)))
    net.eval().requires_grad_(False)

with torch.cuda.stream(torch.cuda.Stream()):
    data=torch.load('train.pt',weights_only=True).cuda()
    for odd in (False,True):
        if not Path(('odd' if odd else 'standard')+'.json').exists():
            train(data,odd)
