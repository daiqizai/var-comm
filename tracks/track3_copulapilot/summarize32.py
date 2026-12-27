"""Compute phase errors, per-condition summaries and paired bootstrap intervals on CPU."""
import json
import numpy as np
import torch
from tier12_common import atomic_json_dump,paired_bootstrap_ci
from config32 import CACHE,CKPT,OUTPUT,TEST,DB,U,O,M4,Y,M,C,F,D,MC,FC
from packets32 import permutation

METHODS={'A':[U,O,M4,Y,M,C,F,D],'B':[U,O,M4,D,MC,FC],'C':[U,O,M,C,F]}
NUM={'coco':200,'imagenet':150,'kodak':24,'kodak512':24}
BCI=['block_accuracy','tuple_accuracy','relative_accuracy','within_10_deg',
     'psnr','ssim','ms_ssim','lpips_alex','dinov2_cos']
def phase(a,phi):
    d=(a.double()-phi.double()).numpy()
    err=np.rad2deg(np.arctan2(np.sin(d),np.cos(d)))
    good=np.abs(err)<45.
    k=np.rint(err/90).astype(int)%4
    pair_err=err[:,:,None]-err[:,None,:]
    mask=np.triu(np.ones((4,4),bool),1)
    rel=np.abs((pair_err[:,mask]+180)%360-180)
    return dict(block_accuracy=good.mean(1),tuple_accuracy=good.all(1).astype(float),
                relative_accuracy=(k==k[:,0:1]).all(1).astype(float),
                pair_relative_accuracy=(rel<45).mean(1),
                phase_rmse_deg=(err**2).mean(1),phase_mae_deg=np.abs(err).mean(1),
                mod180_rmse_deg=(((err+90)%180-90)**2).mean(1),
                within_10_deg=(np.abs(err)<10).mean(1),half_turn_rate=(k==2).mean(1))

def raw_data(cell,mode):
    angles=cell['angles']
    assert set(angles)==set(METHODS[mode])
    out={}
    for method in METHODS[mode]:
        row=phase(angles[method],angles[O])
        for k,v in cell['metrics'][method].items():
            row[k]=v.double().numpy()
        out[method]=row
    return out

def stacked(items):
    return {m:{k:np.stack([a[m][k] for a in items],axis=1) for k in items[0][m]}
            for m in items[0]}

def combine(items):
    return {m:{k:np.concatenate([a[m][k] for a in items]) for k in items[0][m]}
            for m in items[0]}

def transform(k,x):
    return np.sqrt(x) if k.endswith('rmse_deg') else x

def bootweights(n,pooled):
    # Multiplicities per cluster. The two Kodak crops use the same draw.
    rng=np.random.default_rng(42)
    def weights(size):
        idx=rng.integers(size,size=(3000,size))
        return np.array([np.bincount(v,minlength=size) for v in idx],dtype=float)
    if pooled:
        kodak=weights(24)
        return np.column_stack([weights(200),weights(150),kodak,kodak])/n
    return weights(n)/n

def summarize(raw,mode,pooled=False):
    n=len(raw[O]['block_accuracy'])
    row={m:{k:float(transform(k,v.mean())) for k,v in raw[m].items()} for m in raw}
    main=FC if mode=='B' else F
    ci={}
    weights=bootweights(n,pooled)
    def avg(arr):
        return arr.reshape(n,-1).mean(1)
    for base in raw:
        if base==main:
            continue
        stats={}
        for k in BCI+['phase_rmse_deg']:
            a,b=avg(raw[main][k]),avg(raw[base][k])
            if k=='phase_rmse_deg':
                lo,hi=np.quantile(np.sqrt(weights@a)-np.sqrt(weights@b),[.025,.975])
            elif pooled:
                lo,hi=np.quantile(weights@(a-b),[.025,.975])
            else:
                lo,hi=paired_bootstrap_ci(a-b)
            stats[k]=[row[main][k]-row[base][k],float(lo),float(hi)]
        ci[base]=stats
    out=dict(n_images_or_mosaics=n,n_transmissions=raw[O]['block_accuracy'].size,methods=row,
             full_minus_baseline_delta_ci95=ci)
    if C in raw:
        out['dependency_minus_chance_ci95']={}
        for k,chance in [('block_accuracy',.25),('tuple_accuracy',1/256),('relative_accuracy',1/64)]:
            interval=np.quantile(weights@avg(raw[C][k])-chance,[.025,.975])
            out['dependency_minus_chance_ci95'][k]=[row[C][k]-chance,*interval.tolist()]
    return out

def read(path):
    return json.loads(path.read_text())

def process(name,db):
    src=torch.load(CACHE/f'metrics-{name}-{db}.pt',map_location='cpu',weights_only=True)
    assert set(src)-{'cycle_mse','peak_GiB'}==({'A','B','C'} if db in [4,7,10] else {'A','C'})
    p=permutation(NUM[name],db,'cpu')
    assert (p.sort(1).values.diff(dim=1)>0).all()
    for key in [O,M]:
        assert torch.equal(src['A']['angles'][key][p,torch.arange(4)],src['C']['angles'][key])
    out={mode:raw_data(src[mode],mode) for mode in METHODS if mode in src}
    assert out['A'][M]['block_accuracy'].sum()==out['C'][M]['block_accuracy'].sum()
    return out,src['cycle_mse'].tolist(),src['peak_GiB']

def main():
    fit=read(CKPT/'fit.json')
    moments=read(CACHE/'moments.json')
    extraction=read(CACHE/'extraction.json')
    for row in moments.values():
        for k in ['real_skewness','real_excess_kurtosis','abs_Ez2','abs_Ez4']:
            row[k+'_mean_abs']=float(np.mean(np.abs(row[k])))
    ids=torch.load(CACHE/'dev.pt',map_location='cpu',weights_only=True)['ids']
    spec=dict(codec='Frozen official DIV2K SwinJSCC w/ SA&RA AWGN',k_ch=32,nested_channel_ids=ids,
              pairing='adjacent selected channels, even I odd Q',quadrants=['TL','TR','BL','BR'],
              complex_symbols_per_packet={'256':1024,'512':4096},complex_noise_power='10^(-SNR_dB/10)',
              channel_seed="321000 + 100 × index in [dev,coco,imagenet,kodak,kodak512] + dB + 50 × continuous",
              shuffle_seed="90210 + 100 × sample count + dB",moment_noise_seed=303,
              decoder_gain="Original RMS per source image, restored separately per block in C",
              learned_score="C + lambda * sum(M)",optimizer="AdamW, OneCycleLR 0.0015 peak, weight decay 0.005",
              phase_distribution_training="M uniform continuous rotated negatives, C unrotated paired/shuffled, D quarter turns",
              image_metrics=["psnr","ssim","ms_ssim","lpips_alex","dinov2_cos"],
              seed_coco=42,train_images=3500,moment_images=3000,imagenet_dev=150,
              test_images=NUM,db={'A':DB,'B':[4,7,10],'C':DB},phase_unit='degrees',
              A='Independent uniform quarter turns',B='Independent uniform continuous phases',
              C='A with noisy packets permuted among sources, distinct per row. RGB target is matching mosaic.',
              grid=256,refinement_steps=20,refinement_lr=.12,cycle_calls_per_image=13,
              block_accuracy='absolute wrapped error below 45 degrees',
              tuple_accuracy='all four blocks correct at the same tolerance',
              relative_accuracy='all four rounded quarter-turn residuals equal modulo 4',
              pair_relative_accuracy='fraction of six pairs with relative wrapped error below 45 degrees',
              half_turn_rate='fraction of residuals closest to 180 degrees',
              bootstrap='Full minus named baseline, [delta, 2.5%, 97.5%], 3000 paired resamples, seed 42. RMSE recomputed per draw. SNRs grouped by row, pooled stratified by dataset with Kodak sizes linked. C intervals descriptive conditional on mosaic layout.',
              moments='32 real component statistics, 16 complex moments in selected order. Subtile is top-left 4x4 per quadrant, diagnostic only.')
    result=dict(track='track3_copulapilot',protocol=spec,training=fit,moments=moments,
                extraction_count_seconds_peak_GiB=extraction,cycle_mse_history={},regimes={})
    allrows={}
    peaks=[]
    for name in TEST:
        result['cycle_mse_history'][name]={}
        for db in DB:
            allrows[name,db],history,peak=process(name,db)
            result['cycle_mse_history'][name][db]=history
            peaks.append(peak)
    result['evaluation_peak_reserved_GiB']=max(peaks)
    for mode in METHODS:
        by_set={}
        chunks=[]
        for name in TEST:
            by_db={}
            items=[]
            for db in spec['db'][mode]:
                raw=allrows[name,db][mode]
                by_db[db]=summarize(raw,mode)
                items.append(raw)
            chunks.append(stacked(items))
            by_set[name]=dict(by_snr_db=by_db,overall=summarize(chunks[-1],mode))
        pooled=summarize(combine(chunks),mode,True)
        result['regimes'][mode]=dict(datasets=by_set,pooled=pooled)
        print(mode,pooled['methods'])
    result['control']=dict(matched_marginal_predictions=True,distinct_sources_per_tuple=True)
    result['control']['independent_replications']=read(CACHE/'stress.json')
    result['phase_checks']=read(CACHE/'checks.json')
    json.dumps(result,allow_nan=False)
    atomic_json_dump(result,OUTPUT)

if __name__=='__main__':
    main()
