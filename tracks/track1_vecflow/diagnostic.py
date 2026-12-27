"""Supplementary latent-only tests for order, numerical refinement and sampling noise."""
from collections import defaultdict
import numpy as np
import torch
from tier12_common import atomic_json_dump
from data_flow import HERE,CACHE,limit
from run_track1_vecflow import PROFILES,channel,fixed_random,Flow,expand,ode

DRAWS=8

def sequential(net,z,t,ix,clean,noise,innov):
    """Batch over draws, sharing per-step train-only calibration and per-band innovations."""
    state=z.expand(len(innov),*z.shape)
    times=t
    for g in ix.unbind(1):
        active=g[:,None]==torch.arange(4,device=z.device)
        variance=0.
        for x,e in zip(clean,noise):
            v=e-x
            err=expand(times)*(v-net(x+expand(times)*v,times))
            variance=variance+err.reshape(-1,4,1024).square().mean(-1)
        sd=(variance/len(clean)).sqrt()
        # Keep the original batch shape to reproduce the primary measurement exactly.
        mean=torch.stack([s-expand(times)*net(s,times) for s in state])
        state=torch.where(expand(active),mean+expand(sd)*innov,state)
        times=times.masked_fill(active,0.)
    return state

def diagnostics(net,x,z,t,aux,clean,noise,extra):
    # No innovation, the primary draw and seven fresh paired draws.
    innovations=torch.cat([torch.zeros_like(z)[None],aux[:,2][None],extra])
    order=t.argsort(1)
    seq=[]
    refined=[]
    for ix in [order,order.flip(1)]:
        seq.append(sequential(net,z,t,ix,clean,noise,innovations))
        a=torch.zeros_like(t).scatter(1,ix,t.new_tensor([[4,2,1,.5]]).expand_as(t))
        refined.append(ode(net,z,t,64,a))
    def per_image(u):
        return u.square().mean((-1,-2,-3))
    clean_err,noisy_err=[per_image(p-x) for p in seq]
    err=clean_err-noisy_err
    diff=seq[0]-seq[1]
    draws=diff[1:]
    # Average inner product between independent draws of the paired order difference.
    # Its expectation equals the squared distance between conditional means.
    cross=(per_image(draws.sum(0))-per_image(draws).sum(0))/(DRAWS*(DRAWS-1))
    return dict(mean_only_mse_delta=err[0],draw1_mse_delta=err[1],
                stochastic_mse_delta=err[1:].mean(0),
                stochastic_minus_mean_only_delta=err[1:].mean(0)-err[0],
                stochastic_distance=per_image(draws).mean(0),
                conditional_mean_distance=cross,mean_only_distance=per_image(diff[0]),
                refined_distance=per_image(refined[0]-refined[1]),
                refined_mse_delta=per_image(refined[0]-x)-per_image(refined[1]-x))

@torch.inference_mode()
def main():
    limit()
    cache=torch.load(CACHE,map_location='cpu',weights_only=True)
    x=cache['test'].cuda()
    net=Flow()
    net.load_state_dict(torch.load(HERE/'VecFlow.pt',map_location='cpu',weights_only=True)['model'])
    net=net.cuda().to(memory_format=torch.channels_last).eval()
    power,aux=fixed_random(len(x))
    generator=torch.Generator().manual_seed(89128)
    clean=cache['train'][torch.randperm(4000,generator=generator)[:16]].cuda()
    noise=torch.randn(clean.shape,generator=generator).cuda()
    extra=torch.randn((DRAWS-1,*x.shape),generator=torch.Generator().manual_seed(55810)).cuda()
    result=dict(draws=DRAWS,additional_seed=55810,profiles={})
    for key,profile in PROFILES.items():
        _,t,_,z=channel(x,profile,power,aux[:,0])
        parts=defaultdict(list)
        with torch.autocast('cuda',torch.bfloat16):
            for i in range(0,len(x),96):
                sl=slice(i,i+96)
                d=diagnostics(net,x[sl],z[sl],t[sl],aux[sl],clean,noise,extra[:,sl])
                for label,v in d.items():
                    parts[label].append(v)
        row={k:torch.cat(v).cpu().tolist() for k,v in parts.items()}
        print(key,{k:round(float(np.mean(v)),6) for k,v in row.items()})
        result['profiles'][key]=row
    result['peak_reserved_GiB']=torch.cuda.max_memory_reserved()/2**30
    atomic_json_dump(result,HERE/'cache/diagnostic.json')

if __name__=='__main__': main()
