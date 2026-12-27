"""Build the complete machine-readable result from paired evaluation rows."""
import json
import hashlib
import numpy as np
import torch
from tier12_common import atomic_json_dump,paired_bootstrap_ci
from data_flow import HERE,SPLITS,CACHE
from run_track1_vecflow import PROFILES,SCALAR,ONE,SIM,ORDERS,COMMIT,LIN,KNOB

RESULT=HERE.parents[1]/'results/track1_vecflow.json'
CACHE_DIR=HERE/'cache'
PRIMARY=['psnr','ssim','ms_ssim','lpips_alex','dinov2_cos']
METRICS=PRIMARY+['latent_mse','rgb_mse','latent_power']
FOUR=SIM+'4'
ALIASES={KNOB+'0.0':ONE,KNOB+'1.0':FOUR}
NFE={LIN:0,**{s:4 for s in SCALAR},**{s+'_4steps_NFE8':8 for s in SCALAR},
     ONE:1,**{SIM+str(n):n for n in (2,4,16)},
     **{f'VecFlow_{order}_NFE{n}':n for order in ORDERS for n in (4,16)},
     **{COMMIT+order:4 for order in ORDERS},KNOB+'0.5':4,KNOB+'0.75':4}
EXTRA=[(f'VecFlow_CleanFirst_NFE{n}',f'VecFlow_NoisyFirst_NFE{n}') for n in (4,16)]
EXTRA+=[(COMMIT+ORDERS[0],COMMIT+ORDERS[1]),(ONE,LIN),(ONE,SCALAR[1]),
        (KNOB+'0.5',ONE),(KNOB+'0.75',ONE)]
PAIRS=[(FOUR,k) for k in NFE if k!=FOUR]+EXTRA

def load(path):
    return json.loads(path.read_text())

def file_hash(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):
            h.update(chunk)
    return h.hexdigest()

def stat(diff):
    lo,hi=paired_bootstrap_ci(diff,n_boot=3000,seed=42)
    return dict(delta=diff.mean(),ci95=[lo,hi])

def summarize(values,orders):
    avg={k:dict(zip(METRICS,row.mean(axis=1))) for k,row in values.items()}
    for alias,k in ALIASES.items():
        avg[alias]=avg[k]
    paired={}
    for a,b in PAIRS:
        paired[a+' minus '+b]={m:stat(diff) for m,diff in zip(METRICS[:7],values[a]-values[b])}
    return dict(n=len(values[ONE][0]),means=avg,paired=paired,
                clean_noisy_latent_distance_mse={k:stat(row) for k,row in orders.items()})

def arrays(raw):
    assert raw['metrics'].keys()==NFE.keys()
    data={method:np.array([row[m] for m in METRICS]) for method,row in raw['metrics'].items()}
    for row in data.values():
        assert row.shape==(len(METRICS),374) and np.isfinite(row).all()
        np.testing.assert_allclose(row[0],-10*np.log10(row[6]),atol=5e-6)
    return data,{k:np.array(v) for k,v in raw['order_mse'].items()}

def average(parts):
    return {method:np.mean([p[method] for p in parts],axis=0) for method in parts[0]}

def splits(data,orders):
    start=0
    groups={}
    for name,n in SPLITS.items():
        ix=slice(start,start+n)
        groups[name]=summarize({k:v[:,ix] for k,v in data.items()},
                               {k:v[ix] for k,v in orders.items()})
        start+=n
    assert start==374
    groups['Pooled374']=summarize(data,orders)
    return groups

def metadata():
    cache=torch.load(CACHE,map_location='cpu',weights_only=True)
    stats={k:v.flatten().tolist() for k,v in zip(
        ('channel_mean','channel_std','band_mean','band_std'),cache['stats'])}
    training={}
    for name in ['ScalarFlow','VecFlow']:
        ckpt=HERE/(name+'.pt')
        obj=torch.load(ckpt,weights_only=True,map_location='cpu')
        info=obj['info']
        assert len(obj['loss'])==info['steps']==4000 and torch.isfinite(obj['loss']).all()
        assert info['independent_fraction']==(.75 if name=='VecFlow' else 0)
        assert sum(p.numel() for k,p in obj['model'].items() if k!='freq')==info['params']==3777424
        training[name]=dict(**info,sha256=file_hash(ckpt))
    return dict(torch_version=str(torch.__version__),train='COCO train2017 count=4000 offset=0 seed=42',
                eval_order=SPLITS,eval_coco_seed=101,imagenet_split='test',size=256,
                transform=dict(vae='frozen SD1.5 scaled posterior mean',bands=['LL','LH','HL','HH'],
                    shape_per_image=[4,4,16,16],stats=stats,roundtrip_max=cache['roundtrip_max'],
                    cache_sha256=file_hash(CACHE),cache_verification=load(CACHE_DIR/'check.json'),
                    encoding_peak_reserved_GiB=cache['peak']),
                training=training,optimizer=dict(seed=27182,name='AdamW',batch=64,betas=[.9,.99],
                    weight_decay=.01,peak_lr=.0003,warmup=120,cosine_floor_fraction=.1,
                    ema_decay=.99,clip_norm=1,precision='bf16 autocast, fp32 master'),
                profiles=PROFILES,channel_seed='CPU torch generator 820000 + global zero-based image index, held across profiles',
                nfe={**NFE,**{k:NFE[v] for k,v in ALIASES.items()}},aliases=ALIASES,
                commit=dict(calibration_train_images=16,calibration_seed=89128,
                            extra_calibration_forwards_per_image_per_order=64,
                            distribution='isotropic Gaussian per band, variance from train prediction MSE at current vector time'),
                schedule_exponents_ranked=[4,2,1,.5],solver='explicit midpoint on path chords, NFE/2 intervals',
                bootstrap=dict(samples=3000,seed=42,unit='paired image',level=.95,adjusted=False),
                summary_rule='Arithmetic means. For multi-profile aggregates first average within image, then pool images. Distances are paired standardized latent squared differences per element.')

def diagnostic_summary(diag,parts):
    rows={k:{m:np.array(a) for m,a in v.items()} for k,v in diag['profiles'].items()}
    assert rows.keys()==PROFILES.keys()
    for k,row in rows.items():
        data=parts[k][0]
        d=data[COMMIT+ORDERS[0]][5]-data[COMMIT+ORDERS[1]][5]
        np.testing.assert_allclose(d,row['draw1_mse_delta'],atol=2e-6)
    rows['Rayleigh_average']=average(list(rows.values())[:4])
    rows['All_average']=average([rows[k] for k in PROFILES])
    diag['summary']={}
    for k,row in rows.items():
        diag['summary'][k]={'Pooled374':{m:stat(a) for m,a in row.items()}}
        start=0
        for name,n in SPLITS.items():
            diag['summary'][k][name]={m:stat(a[start:start+n]) for m,a in row.items()}
            start+=n
    return diag

def main():
    raw={name:load(CACHE_DIR/(name+'.json')) for name in PROFILES}
    parts={name:arrays(row) for name,row in raw.items()}
    diag=diagnostic_summary(load(CACHE_DIR/'diagnostic.json'),parts)
    summaries={}
    for name,(data,orders) in parts.items():
        print('Summarizing',name)
        summaries[name]=splits(data,orders)
    for group,names in [('Rayleigh_average',list(PROFILES)[:4]),('All_average',list(PROFILES))]:
        data,orders=zip(*(parts[k] for k in names))
        summaries[group]=splits(average(data),average(orders))
    meta=metadata()
    meta['peak_eval_reserved_GiB']=max(row['peak_reserved_GiB'] for row in raw.values())
    assert meta['peak_eval_reserved_GiB']<9.1
    out=dict(track='VecFlow-JSCC',part1a=load(HERE/'analytical.json'),
             part1b=dict(metadata=meta,summary=summaries,per_image=raw,diagnostic=diag))
    json.dumps(out,allow_nan=False)
    atomic_json_dump(out,RESULT)
    print(RESULT,RESULT.stat().st_size)

if __name__=='__main__': main()
