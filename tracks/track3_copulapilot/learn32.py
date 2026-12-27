import random
import time
import torch
import torch.nn.functional as F
from frozen32 import CKPT,DB,get,peak,atomic_json_dump
from packets32 import pack,Q,rotate,channel,grid
from models32 import features,networks,scores

def contrastive(logits):
    pos,neg=logits.chunk(2)
    return (F.softplus(-pos).mean()+F.softplus(neg).mean())/2

@torch.no_grad()
def calibrate(nets):
    m,c,_=nets.eval().requires_grad_(False)
    dev=get('dev')
    options=(.0625,.125,.25,.5,1.,2.,4.,8.,16.)
    rows={w:[] for w in options}
    for db in DB:
        r,phi=channel(dev[db][0].cuda(),'dev',db)
        sm,sc=scores(m,c,r,db)
        for w in options:
            pred=grid(r.device)[(sc+w*sm).argmax(1)]*Q
            rows[w].append(pred.eq(phi))
    table={}
    for w in options:
        hits=torch.cat(rows[w])
        table[w]={'correct_blocks':int(hits.sum()),'exact_images':int(hits.all(1).sum())}
    w=max(options,key=lambda w:(*table[w].values(),min(w,1/w)))
    return {'lambda':w,'dev150_x_5':table}

def train(steps=2200,bs=128):
    torch.cuda.set_per_process_memory_fraction(2.65*2**30/torch.cuda.get_device_properties(0).total_memory,0)
    torch.manual_seed(327)
    gen=random.Random(327)
    data=get('train')
    clean={db:pack(data[db][0].cuda()) for db in DB}
    nets=networks()
    m,c,d=nets
    opt=torch.optim.AdamW(nets.parameters(),lr=.0015,weight_decay=.005,fused=True)
    lr=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0015,total_steps=steps,pct_start=.08)
    t=time.time()
    trace=[]
    history=[]
    for i in range(steps):
        db=gen.choice(DB)
        z=clean[db][torch.randperm(len(clean[db]),device='cuda')[:bs]]
        y=z+torch.randn_like(z)*10**(-db/20)
        # Exact multiset equality within each SNR/location, even for AWGN.
        shifts=gen.sample(range(bs),4)
        neg=torch.stack([b.roll(s,0) for b,s in zip(y.unbind(1),shifts)],1)
        lc=contrastive(c(features(torch.cat([y,neg])),db))
        theta=torch.rand(bs,4,device='cuda')*(4*Q)
        lm=contrastive(m(torch.cat([y,rotate(y,theta)]),db))
        k=torch.randint(4,(bs,4),device='cuda')
        ld=F.cross_entropy(d(rotate(y,k*Q),db).flatten(0,1),k.flatten())
        opt.zero_grad(set_to_none=True)
        (lm+lc+ld).backward()
        opt.step()
        lr.step()
        history.append(torch.stack((lm,lc,ld)).detach())
        if (i+1)%100==0:
            losses=torch.stack(history).mean(0).tolist()
            trace.append([i+1,*losses])
            print(trace[-1],round(time.time()-t,2),peak())
            history=[]
    torch.save(nets.state_dict(),CKPT/'receivers.pt')
    del clean,opt
    torch.cuda.empty_cache()
    info=calibrate(nets)
    info.update(steps=steps,batch_size=bs,seed=327,loss_M_C_D=trace,peak_reserved_GiB=peak(),
                params_M_C_D=[sum(p.numel() for p in net.parameters()) for net in nets])
    atomic_json_dump(info,CKPT/'fit.json')
    print(info['dev150_x_5'],info['lambda'],peak())
if __name__=='__main__':
    train()
