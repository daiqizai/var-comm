"""Blind phase estimation in standardized Haar space, followed by frozen VecFlow."""
import time

import torch
from tier12_common import ImageEvaluator, load_sd15_vae
from protocol import (T1, CACHE, setup, peak, load, save, Q, UNSYNC, WIENER, FLOW, OF)
from data_flow import inverse, haar
from run_track1_vecflow import fixed_random, channel
from train import Flow, expand

def spin(x,a):
    """Adjacent channels within each band carry I/Q, with unit variance per real part."""
    i,q = x.reshape(-1,4,2,2,16,16).unbind(3)
    c,s = a.cos()[...,None,None,None],a.sin()[...,None,None,None]
    return torch.stack((i*c-q*s,i*s+q*c),3).reshape_as(x)

def encode_latent(z,stats):
    m,s,u,v = stats
    return ((haar((z-m)/s)-u)/v).flatten(1,2)

def decode(vae,x,stats):
    return vae.decode(inverse(x,stats).contiguous(memory_format=torch.channels_last),batch_size=24)

def sync(vae,stats,mmse,grid):
    def loss(theta):
        y = spin(mmse,-theta)
        z = vae.encode(decode(vae,y,stats),batch_size=24)
        proj = encode_latent(z,stats)
        return (proj-y).square().mean((1,2,3))

    a = mmse.new_zeros(len(mmse),4)
    best = loss(a)
    history = [best]
    for g in range(4):
        scores = [best]
        for k in range(1,grid):
            a[:,g] = 4*Q*k/grid
            scores.append(loss(a))
        best,ix = torch.stack(scores).min(0)
        a[:,g] = ix*(4*Q/grid)
        history.append(best)
        print('band',g,'mean cycle MSE',best.mean().item(),'peak',peak())
    return a,torch.stack(history,1)

def flow(net,z,t):
    """One midpoint interval, first velocity shared with one-step estimate."""
    with torch.autocast('cuda',torch.bfloat16):
        first = expand(t)*net(z,t)
        midpoint = z-expand(t)*net(z-.5*first,.5*t)
    return midpoint,torch.lerp(z-first,midpoint,.75)

@torch.inference_mode()
def main():
    setup()
    data = load(T1/'encoded.pt')
    idx = torch.cat((torch.arange(100), torch.arange(200,224)))
    x = data['test'][idx].cuda()
    ref = data['ref'][idx].cuda().float()/255
    stats = [v.cuda() for v in data['stats']]
    torch.testing.assert_close(encode_latent(inverse(x,stats),stats),x,atol=5e-6,rtol=1e-5)
    model = Flow()
    ckpt = load(T1/'VecFlow.pt')
    assert ckpt['info']['independent_fraction']==.75
    model.load_state_dict(ckpt['model'])
    model.cuda().to(memory_format=torch.channels_last).eval().requires_grad_(False)
    power,aux = fixed_random(len(data['test']))
    gamma,t,y,z = channel(x,6,power[idx],aux[idx,0])
    vae = load_sd15_vae()
    ev = ImageEvaluator()
    emb = ev.dino_features(ref,16)
    draws = torch.rand(len(data['test']),4,generator=torch.Generator().manual_seed(540006))[idx].cuda()
    for label,grid in [('D_quarter',4),('D_continuous',8)]:
        paths = [CACHE/f'metrics-{label}-{name}-6.pt' for name in ['coco','kodak']]
        if all(p.exists() for p in paths):
            continue
        start = time.monotonic()
        phi = (4*draws).floor()*Q if grid==4 else 4*Q*draws
        # Rotate the entire noisy draw, preserving the Track 1 oracle noise realization.
        # Conditional on phase, rotated white Gaussian noise is still white Gaussian.
        obs = spin(y,phi)
        boundary = spin(z,phi)
        torch.testing.assert_close(spin(boundary,-phi),z,atol=2e-6,rtol=1e-5)
        mmse = expand(gamma/(1+gamma))*obs
        a,history = sync(vae,stats,mmse,grid)
        raw,base = flow(model,boundary,t)
        other = 'Unsynced_VecFlow_RDP_eta0.75_NFE2'
        pred = {UNSYNC:raw,other:base,WIENER:spin(mmse,-a),
                FLOW:flow(model,spin(boundary,-a),t)[1],OF:flow(model,spin(boundary,-phi),t)[1]}
        angles = {k:(phi if k==OF else a if k in [FLOW,WIENER] else torch.zeros_like(a)) for k in pred}
        metrics = {}
        for k,val in pred.items():
            rec = decode(vae,val,stats)
            scores = ev.evaluate(ref,rec,emb,batch_size=16)
            metrics[k] = {key:torch.from_numpy(v) for key,v in scores.items()}
            print(label,k,round(time.monotonic()-start,2),peak(),{i:round(float(v.mean()),5) for i,v in scores.items()})
        assert all(v.shape==(len(x),) and v.isfinite().all() for m in metrics.values() for v in m.values())
        for sl,path in zip([slice(0,100),slice(100,None)],paths):
            info = dict(index=idx[sl],gamma=gamma[sl].cpu(),phase_rad=phi[sl].cpu(),
                        loss_history=history[sl].cpu(),est_phase_rad={k:v[sl].cpu() for k,v in angles.items()})
            part = {k:{i:v[sl] for i,v in row.items()} for k,row in metrics.items()}
            save(dict(metrics=part,channel=info,peak_GiB=peak(),both_sets_seconds=time.monotonic()-start),path)
if __name__=='__main__':
    main()
