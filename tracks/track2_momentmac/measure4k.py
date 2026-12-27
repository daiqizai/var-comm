"""Evaluate both anonymous outputs, one assignment per pair, shared draws for all codecs."""
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F
from tier12_common import ImageEvaluator,load_sd15_vae
from evaldata4k import make_eval_data,NAMES,COUNTS
from collision4k import Collision,MODELS

CHANNELS={f'AWGN_{db}dB':db for db in [0,5,10,15,20]}
CHANNELS['Rayleigh_10dB']=10


class Evaluator(ImageEvaluator):
    def dino_features(self,*args,**kwargs):
        self.last_features=super().dino_features(*args,**kwargs)
        return self.last_features


def binding(ref,rec,pixels=False):
    """ref/rec: [B,2,C,H,W] pixels or [B,2,H,W,C] tokens. PSNR pools pair MSE."""
    def patch_mse(x):
        err=(ref-x).square().mean(1)
        if pixels:
            return F.avg_pool2d(err.mean(1,keepdim=True),16,16).flatten(1)
        return err.mean(-1).flatten(1)
    a,b=patch_mse(rec),patch_mse(rec.flip(1))
    flip=b.mean(1)<a.mean(1)
    direct=torch.where(flip[:,None],b,a)
    other=torch.where(flip[:,None],a,b)
    def psnr(m):
        return -10*m.mean(1).clamp_min(1e-12).log10()
    g=psnr(direct)
    oracle=psnr(torch.minimum(a,b))
    label='pixel_' if pixels else 'latent_'
    return flip,{label+k:v for k,v in dict(psnr_global=g,psnr_patch_oracle=oracle,
             binding_gap_db=oracle-g,patch_swap_rate=(other<direct).float().mean(1)).items()}


def channel_draws(n,channel):
    gen=torch.Generator().manual_seed(87301+list(CHANNELS).index(channel))
    h=torch.ones(n,2,1,1,1)
    if channel.startswith('Rayleigh'):
        h.exponential_(generator=gen).sqrt_()
    sigma=torch.full((n,1,1,1),10**(-CHANNELS[channel]/20))
    noise=torch.randn(n,16,16,24,generator=gen)
    return h,sigma,noise


@torch.no_grad()
def score(net,vae,ev,data,stats,channel):
    images,z,d,_=data
    n=len(z)//2
    mu,std=stats
    h,sigma,noise=channel_draws(n,channel)
    out=[]
    for start in range(0,n,16):
        end=min(start+16,n)
        idx=slice(start,end)
        ims=slice(start*2,end*2)
        truth=(z[ims].cuda()-mu)/std
        ref=images[ims].cuda()
        f=d[ims].cuda()
        gain,sd,eps=(v[idx].cuda() for v in (h,sigma,noise))
        with torch.autocast('cuda',dtype=torch.bfloat16):
            codes=net.encode(truth).unflatten(0,(-1,2))
            c=codes*gain
            received=c.permute(0,2,3,1,4).flatten(-2) if net.oma else c.sum(1)
            pred=net.receive(received+sd*eps,gain,sd)
        energy=codes.square().sum((2,3,4))
        assert received.shape[1:]==(16,16,24)
        raw=pred.flatten(0,1)*std+mu
        recon=vae.decode(F.pixel_shuffle(raw.permute(0,3,1,2),2),batch_size=16)
        decode=recon.unflatten(0,(-1,2))
        flip_l,metrics=binding(truth.unflatten(0,(-1,2)),pred)
        flip,pm=binding(ref.unflatten(0,(-1,2)),decode,True)
        aligned=torch.where(flip[:,None,None,None,None],decode.flip(1),decode).flatten(0,1)
        scores=ev.evaluate(ref,aligned,ref_dino=f,batch_size=16)
        feat=ev.last_features.unflatten(0,(-1,2))
        f=f.unflatten(0,(-1,2))
        margins=(feat*(f-f.flip(1))).sum(2)
        metrics.update(pm)
        metrics.update(dino_pair_identity_accuracy=(margins>0).all(1).float(),
                       dino_source_accuracy=(margins>0).float().mean(1),
                       dino_same_source_rate=(margins.prod(1)<0).float(),
                       dino_identity_margin=margins.mean(1),
                       dino_output_cos=(feat[:,0]*feat[:,1]).sum(1),
                       assignment_disagreement=(flip!=flip_l).float(),
                       max_abs_user_energy_error=(energy-6144).abs().amax(1))
        row={k:v.cpu().numpy() for k,v in metrics.items()}
        row.update({k:v.reshape(-1,2).mean(1) for k,v in scores.items()})
        out.append(row)
    table={k:np.concatenate([r[k] for r in out]) for k in out[0]}
    assert all(len(t)==n and np.isfinite(t).all() for t in table.values())
    assert table['max_abs_user_energy_error'].max()<0.01
    return table


def evaluate(wait=False):
    vae,ev=load_sd15_vae('cuda:0'),Evaluator()
    data=make_eval_data(vae,ev)
    stats=[v.cuda() for v in torch.load('cache/stats4k.pt',weights_only=True)]
    for model in MODELS:
        path=Path('checkpoints')/(model+'.pt')
        if wait and not path.exists():
            print('Waiting for',model)
            limit=time.monotonic()+1800
            while not path.exists() and time.monotonic()<limit:
                time.sleep(3)
        weights=torch.load(path,map_location='cpu',weights_only=True)
        net=Collision(model)
        net.load_state_dict(weights['net'])
        net.eval().requires_grad_(False).cuda().to(memory_format=torch.channels_last)
        for channel in CHANNELS:
            dest=Path('cache')/f'{model}_{channel}.npz'
            if dest.exists() and dest.stat().st_mtime>=path.stat().st_mtime:
                continue
            start=time.monotonic()
            table=score(net,vae,ev,data,stats,channel)
            np.savez(dest.with_suffix('.tmp.npz'),**table)
            dest.with_suffix('.tmp.npz').replace(dest)
            print(model,channel,'PSNR',round(table['psnr'].mean(),4),
                  'BGap',round(table['pixel_binding_gap_db'].mean(),4),
                  'ID',round(table['dino_pair_identity_accuracy'].mean(),4),
                  'seconds',round(time.monotonic()-start,1),
                  'peak GiB',torch.cuda.max_memory_reserved()/2**30)
    Path('cache/measure_peak.txt').write_text(str(torch.cuda.max_memory_reserved()/2**30))


if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(0.05)
    evaluate(wait=True)
