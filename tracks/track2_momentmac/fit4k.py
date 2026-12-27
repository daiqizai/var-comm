import math,time,sys,json,gc
from pathlib import Path
import torch
from collision4k import Collision,MODELS,pit

B=64
STEPS=4500
def train(kind,data):
    torch.manual_seed(9723)
    net=Collision(kind).cuda().to(memory_format=torch.channels_last)
    params=[p for p in net.parameters() if p.requires_grad]
    counts=dict(trainable=sum(p.numel() for p in params),total=sum(p.numel() for p in net.parameters()))
    print(kind,counts)
    lr=torch.tensor(0.00003,device='cuda')
    opt=torch.optim.AdamW(params,lr=lr,fused=True,capturable=True,weight_decay=0.01)
    torch.cuda.manual_seed(3407)
    def step():
        opt.zero_grad(set_to_none=True)
        i=torch.randint(len(data),(B,),device='cuda')
        j=(i+torch.randint(1,len(data),(B,),device='cuda'))%len(data)
        x=data[torch.stack([i,j],1)]
        sigma=torch.exp(-math.log(10)*torch.rand(B,1,1,1,device='cuda'))
        g=torch.empty(B,2,1,1,1,device='cuda').exponential_().sqrt()
        h=torch.where(torch.rand(B,1,1,1,1,device='cuda')<0.2,g,1.)
        noise=torch.randn(B,16,16,24,device='cuda')
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred=net(x,h,sigma,noise)
        loss=pit(pred,x)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.)
        opt.step()
        return loss
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(6):
            warm=step().detach()
    torch.cuda.current_stream().wait_stream(stream)
    print(kind,'warm',warm.item())
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        loss=step()
    sched=torch.tensor([0.0004*min(1,(i+10)/200)*(0.55+0.45*math.cos(math.pi*i/STEPS))
                        for i in range(STEPS)],device='cuda')
    start=time.monotonic()
    losses=torch.empty(STEPS-6,device='cuda')
    for i in range(6,STEPS):
        lr.copy_(sched[i])
        graph.replay()
        losses[i-6].copy_(loss.detach())
        if (i+1)%250==0 or i==49:
            recent=losses[max(0,i-255):i-5].mean().item()
            print(kind,i+1,round(recent,5),'elapsed',round(time.monotonic()-start,1),
                  'reserved GiB',torch.cuda.max_memory_reserved()/2**30)
            assert math.isfinite(recent)
    assert opt.state[params[0]]['step'].item()==STEPS
    info=dict(kind=kind,steps=STEPS,batch_pairs=B,**counts,
              training_seconds=time.monotonic()-start,final_loss_250=recent,
              peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
    print(info)
    torch.save(dict(net=net.state_dict(),info=info,losses=losses.cpu()),'checkpoints/'+kind+'.tmp')
    Path('checkpoints/'+kind+'.tmp').replace('checkpoints/'+kind+'.pt')

def run_training():
    Path('checkpoints').mkdir(exist_ok=True)
    Path('cache').mkdir(exist_ok=True)
    if not all(Path(f'z_{k}_1000.pt').exists() for k in range(0,4000,1000)):
        from tier12_common import load_sd15_vae, load_coco
        vae=load_sd15_vae("cuda:0")
        for k in range(0,4000,1000):
            path=Path(f'z_{k}_1000.pt')
            if not path.exists():
                imgs=load_coco("train2017",count=1000,offset=k)
                z=vae.encode(imgs,batch_size=16)
                torch.save(torch.pixel_unshuffle(z,2).permute(0,2,3,1).contiguous().cpu(),path)
        del vae
    z=torch.cat([torch.load(f'z_{k}_1000.pt',weights_only=True) for k in range(0,4000,1000)])
    assert z.shape==(4000,16,16,16) and z.isfinite().all()
    std,mu=torch.std_mean(z,(0,1,2),unbiased=False)
    torch.save((mu,std),'cache/stats4k.pt')
    data=((z-mu)/std).cuda()
    for name in MODELS:
        if not Path('checkpoints/'+name+'.pt').exists():
            train(name,data)
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(0.07)
    run_training()
