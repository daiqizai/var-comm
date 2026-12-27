"""FP32 frozen decoder evaluation and the complex impulsive-noise experiment."""
import time
import math
import torch
from tier12_common import ImageEvaluator, load_official_swinjscc, swinjscc_decode, swinjscc_encode
from protocol import (CACHE, SWIN_DATA, SIZES, setup, peak, load, save, inputs, pack, unpack,
                      agc, equalize, seed, U, D, O, FC, PHASE, GAIN, COARSE, AGC, M4, OG,
                      STANDARD, CLIP, CLEAN, MASK)

def receivers(label,name,db,data):
    joint = label=='B'
    r,rms,phi,alpha = inputs(name,db,data,joint)
    fit = load(CACHE/f'{label}-{name}-{db}.pt')
    assert torch.equal(phi.cpu(),fit['truth'])
    details = dict(phase_rad=phi.cpu(),loss_history=fit['losses'],
                   fit_seconds=fit['seconds'],peak_fit_GiB=fit['peak'])
    if joint:
        pwr = agc(r,db)
        moment = r.pow(4).mean((2,3,4)).angle()/4
        zero = torch.zeros_like(phi)
        phases = {U:zero,AGC:zero,M4:moment,OG:phi}
        gains = {U:torch.ones_like(alpha),AGC:pwr,M4:pwr,OG:alpha}
        details.update(alpha=alpha.cpu())
        cached = {}
    else:
        track3 = load(SWIN_DATA/f'metrics-{name}-{db}.pt')['B']
        phases = {k:track3['angles'][k].cuda() for k in [U,D,FC,O]}
        cached = {k:track3['metrics'][k] for k in phases}
        pwr = torch.ones_like(phi)
        gains = {}
    main = GAIN if joint else PHASE
    phases.update({COARSE:fit['coarse'].cuda(),main:fit['phase'].cuda()})
    gains.update({COARSE:pwr,main:fit['gain'].cuda()})
    if joint:
        phases['Refined_Phase+AGC'] = phases[main]
        gains['Refined_Phase+AGC'] = pwr
    details['est_phase_rad'] = {k:v.cpu() for k,v in phases.items()}
    if joint:
        details['est_alpha'] = {k:v.cpu() for k,v in gains.items()}
    estimates = {k:equalize(r,a,gains[k]) for k,a in phases.items() if k not in cached}
    return rms,estimates,cached,details

def impulses(model,ids,name,db,data):
    x,rms = (v[:100].cuda() for v in data[db])
    z = pack(x)
    rng = torch.Generator(device='cuda').manual_seed(seed(53,name,db))
    noise = torch.randn(z.shape,device=z.device,dtype=z.dtype,generator=rng)*10**(-db/20)
    mask = torch.rand(z.shape,device=z.device,generator=rng)<.08
    shock = torch.randn(z.shape,device=z.device,dtype=z.dtype,generator=rng)*5
    r = z+noise+mask*shock
    limit = 3*math.sqrt((1+10**(-db/10))/2)
    clip = r*(limit/r.abs().clamp_min(limit))
    # Include a hard blanker as a second, stronger physical-layer control.
    blank = r.masked_fill(r.abs()>limit,0)
    clean = clip
    thresholds = []
    for _ in range(2):
        rec = swinjscc_decode(model,ids,unpack(clean),rms,256,db,16)
        proj = pack(swinjscc_encode(model,ids,rec,32,db,16)[0])
        e = (r-proj).abs()
        # For a zero-centered circular residual, the median radius estimates
        # sqrt(log(2)) times its complex RMS, even without a noise calibration.
        tau = (2.25*e.flatten(1).median(1).values).clamp_min(1e-6)
        thresholds.append(tau.cpu())
        w = (1+(e/tau[:,None,None,None,None]).pow(4)).reciprocal()
        clean = w*r+(1-w)*proj
    def frac(v):
        return v.flatten(1).float().mean(1).cpu()
    flagged = w<.5
    info = dict(clip_threshold=limit,residual_thresholds=torch.stack(thresholds,1),
                impulse_rate=frac(mask),true_positive_rate=frac(flagged&mask)/frac(mask),
                false_positive_rate=frac(flagged&~mask)/frac(~mask),
                impulse_power=(shock.abs().square()*mask).flatten(1).mean(1).cpu()/frac(mask))
    return rms,{STANDARD:r,CLIP:clip,'PHY_HardBlank':blank,CLEAN:clean,
                MASK:r.masked_fill(mask,0)}, {},info

@torch.no_grad()
def main():
    setup()
    model,ids = load_official_swinjscc(256)
    ev = ImageEvaluator()
    for name in ['kodak','coco','imagenet']:
        data = load(SWIN_DATA/f'{name}.pt')
        ref = data['rgb'].float().cuda()/255
        emb = ev.dino_features(ref,16)
        assert len(ref)==SIZES[name] and ids[:32]==data['ids']
        for label in ('ABC' if name!='imagenet' else 'A'):
            for db in ([4,7,10] if label=='A' else [4,10]):
                path = CACHE/f'metrics-{label}-{name}-{db}.pt'
                if path.exists():
                    continue
                start = time.monotonic()
                if label=='C':
                    rms,estimates,metrics,info = impulses(model,ids,name,db,data)
                else:
                    rms,estimates,metrics,info = receivers(label,name,db,data)
                n = len(rms)
                for k,y in estimates.items():
                    rec = swinjscc_decode(model,ids,unpack(y),rms,256,db,16)
                    scores = ev.evaluate(ref[:n],rec,emb[:n],batch_size=16)
                    metrics[k] = {key:torch.from_numpy(val) for key,val in scores.items()}
                assert all(v.shape==(n,) and v.isfinite().all() for m in metrics.values() for v in m.values())
                save(dict(metrics=metrics,channel=info,peak_GiB=peak(),seconds=time.monotonic()-start),path)
                print(path.name,round(time.monotonic()-start,2),peak(),
                      {k:round(v['psnr'].mean().item(),3) for k,v in metrics.items()})

if __name__=='__main__':
    main()
