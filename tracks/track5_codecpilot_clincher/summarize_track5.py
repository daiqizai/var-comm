"""Paired per-image inference. Keep the entire SNR trajectory together on resampling."""
import hashlib
import json
import numpy as np
import torch
from tier12_common import paired_bootstrap_ci, atomic_json_dump
from protocol import (CACHE, HERE, SWIN_DATA, T1, SIZES, load, PHASE, GAIN, CLEAN, FLOW,
                      O, D, FC, seed)

OUTPUT = HERE.parents[1]/'results'/'track5_codecpilot_clincher.json'
CONFIG = {'A':(PHASE,(4,7,10)), 'B':(GAIN,(4,10)), 'C':(CLEAN,(4,10)),
          'D_quarter':(FLOW,(6,)), 'D_continuous':(FLOW,(6,))}
IMAGE = ['psnr','ssim','ms_ssim','lpips_alex','dinov2_cos']

def phase(est,true):
    d = (est.double()-true.double()).numpy()
    mag = np.abs(np.rad2deg(np.arctan2(np.sin(d),np.cos(d))))
    ok = mag<45
    return dict(block_accuracy=ok.mean(1),tuple_accuracy=ok.all(1).astype(float),
                half_turn_rate=(mag>=135).mean(1),within_10_deg=(mag<10).mean(1),
                phase_mae_deg=mag.mean(1),phase_mse_deg2=(mag**2).mean(1))

def lists(obj):
    if isinstance(obj,dict):
        return {k:lists(v) for k,v in obj.items()}
    if isinstance(obj,(np.ndarray,torch.Tensor)):
        return obj.tolist()
    return obj

def read(label,name,db):
    item = load(CACHE/f'metrics-{label}-{name}-{db}.pt')
    info = item['channel']
    raw = {}
    n = SIZES[name] if label=='A' else min(100,SIZES[name])
    for method,vals in item['metrics'].items():
        assert set(vals)==set(IMAGE)
        scores = {k:v.double().numpy() for k,v in vals.items()}
        if 'phase_rad' in info:
            scores.update(phase(info['est_phase_rad'][method],info['phase_rad']))
            if label.startswith("D"):
                for j,band in enumerate(("LL","LH","HL","HH")):
                    err = phase(info["est_phase_rad"][method][:,j:j+1],info["phase_rad"][:,j:j+1])
                    scores[band+"_accuracy"] = err["block_accuracy"]
        if 'alpha' in info:
            err = (info['est_alpha'][method]-info['alpha']).double().numpy()
            scores.update(gain_mae=np.abs(err).mean(1),gain_bias=err.mean(1))
        assert all(v.shape==(n,) and np.isfinite(v).all() for v in scores.values())
        raw[method] = scores
    if label=='A':
        assert raw[O]['block_accuracy'].min()==1
        info['track3_continuous_seed'] = 321000+100*(list(SIZES).index(name)+1)+db+50
    if label=='B':
        info['alpha_seed'] = seed(52,name,db)
    if label=='C':
        info['noise_seed'] = seed(53,name,db)
        for m in ("impulse_rate","impulse_power","true_positive_rate","false_positive_rate"):
            info["mean_"+m] = info[m].double().mean().item()
    if 'loss_history' in info:
        history = info['loss_history']
        assert (history[:,1:5]<=history[:,:4]).all()
        info['mean_losses'] = history.double().mean(0)
        if label in ('A','B'):
            assert history.shape==(n,18)
            # Scalar grid points and tensor index times pi/4 can round differently.
            torch.testing.assert_close(history[:,4],history[:,5],atol=2e-4,rtol=0)
            info['fraction_loss_reduced_after_adam'] = (history[:,-1]<history[:,4]).double().mean().item()
    return raw,lists(item)

def combine(items,op):
    return {m:{k:op([v[m][k] for v in items]) for k in items[0][m]} for m in items[0]}

def intervals(diff):
    return [float(diff.mean()),*paired_bootstrap_ci(diff,n_boot=3000,seed=42)]

def summary(raw,main,n_db):
    means = {m:{k:float(v.mean()) for k,v in scores.items()} for m,scores in raw.items()}
    for v in means.values():
        if 'phase_mse_deg2' in v:
            v['phase_rmse_deg'] = float(np.sqrt(v.pop('phase_mse_deg2')))
    n = len(raw[main]['psnr'])
    ci = {m:{k:intervals(raw[main][k]-scores[k]) for k in scores if k!='phase_mse_deg2'}
          for m,scores in raw.items() if m!=main}
    return dict(n_images=n,n_transmissions=n*n_db,methods=means,proposed_minus_baseline_ci95=ci)

def aggregate(label):
    main,dbs = CONFIG[label]
    names = list(SIZES) if label=='A' else ['coco','kodak']
    datasets,means,grouped = {},[],{db:[] for db in dbs}
    for name in names:
        conditions,rows = {},[]
        for db in dbs:
            raw,item = read(label,name,db)
            rows.append(raw)
            grouped[db].append(raw)
            conditions[db] = dict(**summary(raw,main,1),per_image=item)
        avg = combine(rows,lambda vs:np.mean(vs,axis=0))
        means.append(avg)
        datasets[name] = dict(by_snr_db=conditions,overall=summary(avg,main,len(dbs)))
    pooled = summary(combine(means,np.concatenate),main,len(dbs))
    by_db = {db:summary(combine(items,np.concatenate),main,1) for db,items in grouped.items()}
    print(label,pooled['n_transmissions'],{k:round(v['psnr'],3) for k,v in pooled['methods'].items()})
    return dict(proposed=main,datasets=datasets,pooled=pooled,pooled_by_snr_db=by_db)

def main():
    original = json.loads((OUTPUT.parent/'track3_copulapilot.json').read_text())
    old = original['regimes']['B']['pooled']['methods']
    protocol = dict(
        image_size=256,image_metrics=IMAGE,eval='tier12_common.ImageEvaluator, RGB in [0,1], per-image PSNR in dB. LPIPS lower is better.',
        datasets='A uses Track 3 COCO-val200 seed 42, ImageNet-Test150 and Kodak24. B/C use its first 100 COCO and all Kodak. D uses Track 1 COCO-val200 seed 101 rows 0..99 and Kodak rows 200..223.',
        uncertainty='Proposed minus baseline [mean, lower, upper]. paired_bootstrap_ci, percentile 95%, 3000 draws, seed 42. Average SNRs per source first, then pool images without stratification. One channel draw per image per condition. No multiplicity adjustment.',
        phase='Phase vectors in radians. Absolute wrapped error below 45 degrees for a block, all four for a tuple. Half turn means error at least 135 degrees. RMSE pools squared block errors before taking the root.',
        swin='Official DIV2K AWGN SwinJSCC SA&RA, 32 real channels. Track 3 nested channel order and cache. Unit complex power per frame. Four spatial quadrants, 1024 adjacent-channel IQ pairs each. Nominal SNR and codec RMS metadata available to all decoders.',
        nested_channel_ids=original['protocol']['nested_channel_ids'],
        search='A/B use FP16 frozen Swin layers with FP32 phase, gains, normalization and losses. Batch 16, one 8-PSK sweep, 29 full-frame scores. Adam 12 steps, beta=(0.9,0.999), epsilon=1e-8. Phase LR 0.135, log gain LR 0.012, both scaled by 0.15+0.425*(1+cos(pi*i/11)), i=0..11. FP32 final decoder with TF32 enabled.',
        loss_history='Per image, real coordinate cycle MSE at zero and after each of four decisions. A/B append pre-step losses for 12 Adam updates and one final check.',
        A='Identical packets32.channel on full Track 3 batches, continuous=True. Cached Regime B metrics and estimates reused for four baselines after exact phase assertion. Independent U[0,2pi) phases, circular complex AWGN power 10^(-SNR/10).',
        B='Same phases and noise as A for corresponding rows. Independent gains U[0.5,1.8). AGC = sqrt(max(mean |r|^2 - N0,0.01)) per packet. M4 = angle(mean r^4)/4. Estimate amplitude by exp(log_gain). Refined_Phase+AGC reuses final joint angles and initial AGC.',
        C='CUDA generator, draw complex background AWGN then independent Bernoulli(0.08) mask per complex symbol then circular complex impulses with E|n_imp|^2=25. Radial clip and hard blank at 3 sqrt((1+N0)/2). Two updates from clipped observation with w=1/(1+(|r-proj|/tau)^4), tau=2.25 times per-image median absolute residual around zero. Original r used each time. Oracle zero-fills mask. Detection diagnostics use last w<0.5.',
        D='Track 1 SD1.5 VAE, standardized Haar, adjacent channel IQ pairs within each band, known Rayleigh powers and 6 dB average SNR. Track 1 fixed_random CPU 820000+index. Rotate entire noisy draw to preserve paired oracle. Independent phase uniforms CPU seed 540006, floored to quarter turns for D_quarter. One 4- or 8-angle sweep of squared cycle residual on Wiener latents in standardized Haar space. Use estimated angles on original vector-time boundary. NFE2 shares first velocity between Euler and explicit midpoint, lerp weight 0.75 toward midpoint. Plain unsynced NFE2 uses midpoint only. BF16 autocast for VecFlow and FP16 VAE.',
        vecflow_sha256=hashlib.sha256((T1/'VecFlow.pt').read_bytes()).hexdigest(),
        precision_check=json.loads((CACHE/'precision.json').read_text()),
        track3_reference_including_kodak512={k:old[k] for k in (D,FC)},
        gpu='A800, CUDA_VISIBLE_DEVICES=3, per-process PyTorch reserved peaks in GiB. Flow timings cover both sets together.')
    runs = {label:aggregate(label) for label in CONFIG}
    payload = dict(track=HERE.name,protocol=protocol,experiments=runs)
    json.dumps(payload,allow_nan=False)
    atomic_json_dump(payload,OUTPUT)

if __name__=='__main__':
    main()
