"""Offline MomentMAC benchmark. Execute via ./run.sh run_track2_momentmac.py."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
import torch
from tier12_common import paired_bootstrap_ci
from collision4k import MODELS
from fit4k import run_training
from measure4k import evaluate,CHANNELS,NAMES,COUNTS,channel_draws
from part2a_algebraic_check import all_checks
from audit4k import calibrate
from test_momentmac import check_metrics,check_networks

ROOT=Path(__file__).resolve().parent
RESULT=ROOT.parents[1]/'results'/'track2_momentmac.json'
POOL='Pooled-237Pairs'
LOWER={'lpips_alex','latent_binding_gap_db','pixel_binding_gap_db','latent_patch_swap_rate',
       'pixel_patch_swap_rate','dino_same_source_rate'}


def collect():
    metadata=torch.load('cache/eval4k.pt',weights_only=True)[-1]
    mu,std=torch.load('cache/stats4k.pt',weights_only=True)
    training={}
    for m in MODELS:
        obj=torch.load(f'checkpoints/{m}.pt',map_location='cpu',weights_only=True)
        info=obj['info']
        assert info['kind']==m and info['batch_pairs']==64 and info['steps']==4500
        assert obj['losses'].isfinite().all()
        if 'scale' in obj['net']:
            info['receiver_ema']=obj['net']['scale'].tolist()
        training[m]=info
    limits=np.cumsum([0]+COUNTS)
    cases={k:slice(int(i),int(j)) for k,i,j in zip(NAMES,limits,limits[1:])}
    cases[POOL]=slice(0,sum(COUNTS))
    results={k:{} for k in cases}
    contrasts={k:{} for k in cases}
    energy={}
    for ch in CHANNELS:
        data={}
        energy[ch]={}
        for m in MODELS:
            path=Path('cache')/f'{m}_{ch}.npz'
            assert path.stat().st_mtime>=Path(f'checkpoints/{m}.pt').stat().st_mtime
            with np.load(path) as f:
                vals={k:f[k].astype(np.float64) for k in f.files}
            assert all(len(x)==sum(COUNTS) and np.isfinite(x).all() for x in vals.values())
            energy[ch][m]=float(vals.pop('max_abs_user_energy_error').max())
            assert energy[ch][m]<.01
            for domain in ['pixel','latent']:
                assert vals[domain+'_binding_gap_db'].min()>=-1e-5
                np.testing.assert_allclose(vals[domain+'_binding_gap_db'],
                    vals[domain+'_psnr_patch_oracle']-vals[domain+'_psnr_global'],atol=1e-5)
            data[m]=vals
        for name,idx in cases.items():
            results[name][ch]={m:{k:float(v[idx].mean()) for k,v in row.items()}
                               for m,row in data.items()}
            contrasts[name][ch]={}
            for m in MODELS[1:]:
                ci={}
                for key,full in data[MODELS[0]].items():
                    delta=full[idx]-data[m][key][idx]
                    lo,hi=paired_bootstrap_ci(delta,n_boot=3000,seed=42)
                    ci[key]=dict(delta=float(delta.mean()),ci95=[lo,hi])
                contrasts[name][ch][m]=ci
    protocol=dict(
        train='COCO train2017, first 4000 in shuffled order seed 42, per-token-channel standardization',
        latent='SD1.5 posterior mean scaled, PixelUnshuffle(2), 16x16x16',mu=mu.tolist(),std=std.tolist(),
        pairing='COCO val2017 seed 42 offsets 0:200 random, 200:1200 greedy highest DINO cosine without replacement. Kodak and ImageNet test in loader order.',
        budget=dict(real_uses=6144,per_patch=24,complex_CBR='1/64',real_uses_per_rgb_scalar='1/32',
                    simultaneous_per_user=[6144,1.0],TDMA_per_user=[3072,2.0],energy_per_user=6144),
        train_channel='Uniform 0-20 dB, 80% unit gains, 20% independent unit-second-moment Rayleigh',
        optimization='AdamW bf16 autocast, L1 best whole pair permutation, clip norm 1, model seed 9723, channel seed 3407',
        eval_channel='noise variance 10^(-SNR_dB/10), iid known Rayleigh amplitudes or unit AWGN, one common draw per pair and condition',
        eval_seeds={ch:87301+i for i,ch in enumerate(CHANNELS)},
        rayleigh_gains=channel_draws(sum(COUNTS),'Rayleigh_10dB')[0].reshape(-1,2).tolist(),
        assignment='Lowest summed pixel squared error. ImageEvaluator metrics averaged across both images. Latent assignment independent for latent diagnostics.',
        binding='Per-pair PSNR of pooled MSE (peak 1 for pixels and standardized latents). Oracle jointly swaps the two outputs per site. PatchSwapRate ignores ties.',
        dino_pair_identity_accuracy='After global pixel matching, both reconstructions must strictly prefer their matched source by DINO cosine.',
        comparison='MomentMAC_Full minus named baseline, 3000 paired bootstrap draws by collision, seed 42, percentile 95% unadjusted',
        lower_is_better=sorted(LOWER),pool='All 237 pairs weighted equally. Order follows datasets.',
        peak_eval_reserved_gib=float(Path('cache/measure_peak.txt').read_text()))
    return dict(track='track2_momentmac',protocol=protocol,algebraic_check=all_checks(),training=training,
                vae_reference=calibrate(),datasets=metadata,max_abs_user_energy_error=energy,results=results,
                paired_bootstrap_ci=contrasts)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summarize-only',action='store_true',help='Use complete existing checkpoints and per-pair evaluations')
    args=parser.parse_args()
    os.chdir(ROOT)
    with torch.no_grad():
        check_metrics()
        check_networks()
    if not args.summarize_only:
        torch.cuda.set_per_process_memory_fraction(0.09)
        run_training()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        evaluate()
    obj=collect()
    # Stage inside the track, then publish the single requested JSON.
    temp=ROOT/'cache'/'track2_momentmac.json'
    temp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    temp.replace(RESULT)
    from report4k import write_report
    write_report(obj)
    print('Verified and saved',RESULT,ROOT/'report.md')


if __name__=='__main__':
    main()
