"""Use dev150 only for power selection. Fine-tune on COCO train only."""
from networks import *
import json

def bits(cuts,name,keys):
    return torch.stack([cuts[name][key] for key in keys],1).cuda()

CONFIGS={'j3':(4,'p3',['AliasBit_MaxCut']),'j5':(6,'p5',['AliasBit_MaxCut']),
         'j4':(6,'p4',['AliasBit_MaxCut','Second'])}
@torch.no_grad()
def tune(E,cuts):
    x,k,_=load('dev.pt')
    x,k=x.cuda(),k.cuda()
    result={}
    for name,(B,src,keys) in CONFIGS.items():
        net=getnet(src)
        d=net.d
        b=bits(cuts,src,keys)
        scores={}
        torch.manual_seed(928+B)
        z=net.encode(x)
        for snr in SNRS:
            eps=torch.randn(*k.shape,B,device=D)
            for pb in [.25,.5,1.,1.5,2.,2.5,3.] if d!=4 else [.25,.5,1.,1.5,2.,2.5]:
                pa=splitpower(B,len(keys),pb)
                sigma=z.new_full((len(x),1,1,1),10**(-snr/20))
                s=sigma/math.sqrt(pa)
                preds=[]
                for a,noise,w,y,truth in zip(z.split(16),eps.split(16),s.split(16),sigma.split(16),k.split(16)):
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        l=net.receive(a+w*noise[...,:d],w)
                    post=fuse(l,b,noise[...,d:],truth,y,pb).softmax(-1)
                    preds.append(post@E)
                scores.setdefault(pb,[]).append(float(F.mse_loss(torch.cat(preds),E[k])))
        pb=min(scores,key=lambda key:sum(scores[key]))
        result[name]=dict(pb=pb,pa=splitpower(B,len(keys),pb),mse_by_pb=scores)
        print(name,result[name],mb())
    atomic_json_dump(result,'power.json')
    return result
if __name__=='__main__':
    setup()
    E=load('E.pt').cuda()
    cuts=load('cuts.pt')
    power=tune(E,cuts)
    z,k=training_data()
    for name,(B,src,keys) in CONFIGS.items():
        train(name,z,k,E,steps=700,init=src,bit=bits(cuts,src,keys),pb=power[name]['pb'],seed=384+int(name[1]))
