"""Paired fading experiment. Run data_flow.py, train.py, then this script."""
import time
import numpy as np
import torch
from tier12_common import ImageEvaluator,load_sd15_vae,atomic_json_dump
from data_flow import HERE,CACHE,inverse,limit
from train import Flow,expand

PROFILES={**{f'Rayleigh_{db}dB':db for db in [-2,2,6,10]},
          'Profile-LowFreqClean':[12,4,0,-6],'Profile-LowFreqFaded':[-6,0,4,12]}
SCALAR=['ScalarFlow_ReNoise_tmax','ScalarFlow_Direct_tmean']
ONE='VecFlow_MMSE_1Step'
SIM='VecFlow_Simultaneous_NFE'
ORDERS=['CleanFirst','NoisyFirst']
COMMIT='VecFlow_StochasticCommit_'
LIN='Linear_MMSE_Wiener'
KNOB='VecFlow_RDP_Knob_eta'
def fixed_random(n):
    out=[]
    for i in range(n):
        g=torch.Generator().manual_seed(820000+i)
        out.append((torch.empty(4).exponential_(generator=g),torch.randn(6,16,16,16,generator=g)))
    return [torch.stack(v).cuda() for v in zip(*out)]

def channel(x,profile,power,noise):
    if isinstance(profile,int):
        gamma=power*(10**(profile/10))
    else:
        gamma=(10**(torch.tensor(profile,device=x.device)/10))[None].expand(len(x),-1)
    t=1/(1+gamma.sqrt())
    y=x+noise*expand(gamma.rsqrt())
    # Algebraically (1-t)*y, avoiding cancellation when a band is deeply faded.
    z=(1-expand(t))*x+expand(t)*noise
    assert torch.allclose(z,(1-expand(t))*y,atol=2e-5)
    return gamma,t,y,z

def ode(net,z,t,nfe,a=1):
    """Explicit midpoint over chords of the prescribed path, two calls per interval."""
    assert nfe%2==0
    n=nfe//2
    now=t
    for j in range(n):
        end=t*((1-(j+1)/n)**a)
        d=expand(end-now)
        mid=z+.5*d*net(z,now)
        z=z+d*net(mid,(now+end)*.5)
        now=end
    return z

def commit(net,z,t,order,aux,cal):
    """Condition on all observations, then replace each sampled band and set its time to 0.

    Estimate per-band prediction-error variance on train-only examples at the same
    time vector. Calibration uses true clean histories, inference uses sampled ones.
    """
    state=z
    times=t
    clean,eps=cal
    for g in order.unbind(1):
        active=g[:,None]==torch.arange(4,device=z.device)
        mask=expand(active)
        mean=state-expand(times)*net(state,times)
        moment=0.
        for x,e in zip(clean,eps):
            v=e-x
            residual=expand(times)*(v-net(x+expand(times)*v,times))
            moment=moment+residual.reshape(-1,4,1024).square().mean(-1)
        std=(moment/len(clean)).sqrt()
        state=torch.where(mask,mean+expand(std)*aux[:,2],state)
        times=times.masked_fill(active,0.)
    return state

def methods(A,B,z,y,t,gamma,aux,cal):
    # eta=0 and eta=1 alias the original endpoints during aggregation.
    out={LIN:expand(gamma/(1+gamma))*y}
    high=t.amax(1,keepdim=True).expand_as(t)
    mean=t.mean(1,keepdim=True).expand_as(t)
    k=(1-high)/(1-t)
    re=expand(k)*z+expand((high.square()-(k*t).square()).clamp_min(0).sqrt())*aux[:,1]
    for label,obs,ts in zip(SCALAR,[re,z],[high,mean]):
        out[label]=ode(A,obs,ts,4)
        out[label+'_4steps_NFE8']=ode(A,obs,ts,8)
    out[ONE]=z-expand(t)*B(z,t)
    for nfe in (2,4,16):
        out[SIM+str(nfe)]=ode(B,z,t,nfe)
    order=t.argsort(1)
    for name,ix in zip(ORDERS,[order,order.flip(1)]):
        a=torch.zeros_like(t).scatter(1,ix,t.new_tensor([[4,2,1,.5]]).expand_as(t))
        for nfe in [4,16]:
            out[f'VecFlow_{name}_NFE{nfe}']=ode(B,z,t,nfe,a)
        out[COMMIT+name]=commit(B,z,t,ix,aux,cal)
    for eta in [.5,.75]:
        out[KNOB+str(eta)]=torch.lerp(out[ONE],out[SIM+'4'],eta)
    return out

def order_distance(out):
    pairs={f'NFE{n}':[out[f'VecFlow_{o}_NFE{n}'] for o in ORDERS] for n in (4,16)}
    pairs['Stochastic']=[out[COMMIT+o] for o in ORDERS]
    return {k:(a-b).square().mean((1,2,3)).cpu().tolist() for k,(a,b) in pairs.items()}

@torch.inference_mode()
def main():
    limit()
    cache=torch.load(CACHE,map_location='cpu',weights_only=True)
    x=cache['test'].cuda()
    ref=cache['ref'].cuda().float()/255
    stats=[v.cuda() for v in cache['stats']]
    nets=[]
    for name in ('ScalarFlow','VecFlow'):
        net=Flow()
        ckpt=torch.load(HERE/(name+'.pt'),map_location='cpu',weights_only=True)
        assert ckpt['info']['independent_fraction']==(.75 if name=='VecFlow' else 0)
        net.load_state_dict(ckpt['model'])
        nets.append(net.cuda().to(memory_format=torch.channels_last).eval())
    power,aux=fixed_random(len(x))
    generator=torch.Generator().manual_seed(89128)
    clean=cache['train'][torch.randperm(4000,generator=generator)[:16]].cuda()
    noise=torch.randn(clean.shape,generator=generator).cuda()
    cal=(clean,noise)
    vae=load_sd15_vae('cuda:0')
    evaluator=ImageEvaluator('cuda:0')
    f=evaluator.dino_features(ref)
    for key,profile in PROFILES.items():
        start=time.monotonic()
        path=HERE/'cache'/(key+'.json')
        raw={'metrics':{}}

        gamma,t,y,z=channel(x,profile,power,aux[:,0])
        raw.update(gamma=gamma.cpu().tolist(),time=t.cpu().tolist())
        # Split only the network work. All outputs remain in the same global image order.
        parts=[]
        with torch.autocast('cuda',torch.bfloat16):
            for i in range(0,len(x),96):
                parts.append(methods(*nets,*(v[i:i+96] for v in (z,y,t,gamma,aux)),cal))
        out={k:torch.cat([p[k] for p in parts]) for k in parts[0]}
        raw['order_mse']=order_distance(out)
        for label,pred in out.items():
            rec=vae.decode(inverse(pred,stats).contiguous(memory_format=torch.channels_last),batch_size=32)
            scores=evaluator.evaluate(ref,rec,ref_dino=f,batch_size=32)
            scores['latent_mse']=(pred-x).square().mean((1,2,3)).cpu().numpy()
            scores['rgb_mse']=(rec-ref).square().mean((1,2,3)).cpu().numpy()
            scores['latent_power']=pred.square().mean((1,2,3)).cpu().numpy()
            assert all(v.shape==(len(ref),) and np.isfinite(v).all() for v in scores.values())
            raw['metrics'][label]={k:v.tolist() for k,v in scores.items()}
            print(key,label,*(round(float(v.mean()),5) for v in scores.values()),
                  round(time.monotonic()-start,2),torch.cuda.max_memory_reserved()/2**30)
        raw['peak_reserved_GiB']=torch.cuda.max_memory_reserved()/2**30
        raw['seconds']=time.monotonic()-start
        atomic_json_dump(raw,path)

if __name__=='__main__': main()
