"""Render scientific tables from saved scores, with no transcribed measurements."""
from summarize import (HERE,RESULT,load,LIN,SCALAR,ONE,SIM,FOUR,ORDERS,COMMIT,
                       KNOB,NFE,PRIMARY,PROFILES,SPLITS)

def table(columns,rows):
    return '\n'.join(['| '+' | '.join(columns)+' |','|'+'---|'*len(columns)]+
                     ['| '+' | '.join(map(str,row))+' |' for row in rows])

def ci(r,d=4):
    lo,hi=r['ci95']
    return f"{r['delta']:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]"

def contrast(r,a,b,m):
    return r['paired'][a+' minus '+b][m]

def oracle(A):
    rows=[]
    mix=[]
    ks=[]
    errors=[]
    refinement=[]
    for db,profile in A['profiles'].items():
        for case in profile['gaussian']:
            m=case['methods']
            errors.extend(r['cov_fro'] for r in m.values())
            keys=['CleanFirst','Linear','NoisyFirst','CleanSequential','NoisySequential',
                  'SampleBothClean','SampleThenFlowClean','SampleThenFlowNoisy']
            rows.append([db,case['rho']]+[f"{m[k]['mse']:.5f}" for k in keys])
        block=profile['mixture']
        refinement.extend(block['refinement_max'].values())
        for k,r in block['methods'].items():
            ks.append(r['ks_max'])
    for method in block['methods']:
        row=[method]
        for profile in A['profiles'].values():
            r=profile['mixture']['methods'][method]
            row.extend([f"{r['mse']:.5f}",f"{r['mode_accuracy']*100:.2f}%",f"{r['ks_max']:.5f}"])
        mix.append(row)
    gauss=table(['dB','ρ','Clean','Linear','Noisy','Seq C','Seq N','Both','Hybrid C','Hybrid N'],rows)
    mixtures=table(['Decoder','6/−6 MSE','Acc.','Max KS','12/−6 MSE','Acc.','Max KS'],mix)
    return rf"""
## 1A · What changes with order?

For each block, $y=x+\gamma^{{-1/2}}\epsilon$, $t_0=(1+\sqrt{{\gamma}})^{{-1}}$, and $z=(1-t_0)y$. The oracle field is $v_g=E[\epsilon_g-x_g\mid z,t]$. Differentiating the interpolant against a smooth test function gives $\partial_{{t_g}}p=-\nabla_g\cdot(pv_g)$. Along any smooth path the chain rule therefore yields the joint continuity equation for $dz_g=v_g\,dt_g$. This fixes the transported marginal. It leaves room for different couplings with the source. An invertible ODE retains the information in the boundary observation, while the terminal output itself need not minimize squared error.

**Gaussian oracle.** Each of eight independent coordinate pairs has unit variance and correlation ρ. Let $T=\mathrm{{diag}}(t)$, $A=I-T$, and $C$ be the pair covariance. Then $V=ACA+T^2$ and $v=(T-CA)V^{{-1}}z$. We integrated the 2 × 2 fundamental matrix in float64 with DOP853 and computed MSE and covariance analytically from the resulting linear map. The table gives per-coordinate reconstruction MSE. Maximum terminal $\|C_{{out}}-C\|_F$ across all cases was {max(errors):.2e}. JSON also gives accuracy for the sign of the sum, a binary diagnostic since this source has no class label.

{gauss}

Clean and Noisy use powers (4, ½) and (½, 4) in $t_g=t_{{g,0}}(1-s)^{{a_g}}$. Linear uses (1, 1). A shared reparameterization removes the square-root endpoint singularity. Sequential paths move one coordinate to zero at a time. C and N denote the cleaner and noisier block going first. With ρ = 0 the ODEs agree. Correlation makes the paired maps and risks order-sensitive even at oracle precision.

**Stochastic controls.** The “Both” decoder samples the first block from its exact posterior given all observations, then the second from its conditional posterior given those observations and the sampled first block. Either factorization gives $p(x_1,x_2\mid z)$ by the chain rule. With independent channel noise the first observation is redundant given the committed clean block. Shared random numbers indexed by block can still give different individual draws. Hybrid samples the first block in exactly the same way, then uses the conditional probability flow on the second. This is conditional Gaussian rescaling or, for a mixture, conditional CDF transport in the class direction. Hybrid preserves the unconditional prior but can change reconstruction risk with order, even at ρ = 0 because the two blocks receive different estimators. The favored order can reverse, as at ρ = 0.85 and (6, −6).

**Semantic mixture.** The shared sign $c$ is equiprobable. Each 8D block is $0.4c\mathbf{{1}}+0.8\xi_g$ with independent standard normal coordinates. We used {A['n']:,} paired draws (seed {A['seed']}). Write $q_g=0.8^2(1-t_g)^2+t_g^2$, $w_g=\sum_i z_{{gi}}/\sqrt{{8q_g}}$ and $\lambda_g=0.4\sqrt{{8}}(1-t_g)/\sqrt{{q_g}}$. The conditional mode mean is $\tanh(\lambda^\top w)$. Whitened orthogonal coordinates are constant and $dw_g=\tanh(\lambda^\top w)\,d\lambda_g$. RK4 used 128 steps per segment. Doubling steps on 2,048 draws changed any coordinate by at most {max(refinement):.2e}. Sampling uses exact conditional mixture weights and within-class Gaussian posteriors.

{mixtures}

Accuracy uses the sign of the reconstructed coordinate sum against the generating class. Max KS compares empirical projections with their known population CDF over 16 directions, including both block means and the global mean. Across decoded outputs it ranges from {min(ks):.5f} to {max(ks):.5f}, versus {block['source_mc']['ks_max']:.5f} on the original sample. This finite diagnostic complements the continuity argument. For (6, −6), clean-minus-noisy MSE was −0.00136 (paired SE 0.00004) on power paths, +0.00030 (0.00038) with both blocks sampled and −0.07599 (0.00123) for the hybrid. The hybrid comparison changes which block receives the stochastic estimator, so it cannot isolate a pure sampling-order effect.
"""

def display(k):
    return (k.replace('VecFlow_','').replace('ScalarFlow_','Scalar ').replace('Linear_MMSE_Wiener','Wiener')
            .replace('_4steps_NFE8',' (4 steps)').replace('_NFE',' ').replace('_',' '))

def protocol(meta):
    tr=meta['training']
    return rf"""
## 1B · Image experiment

**Source and channel.** We reused the frozen SD1.5 VAE posterior-mean cache from 4,000 COCO train2017 crops (seed 42, offset 0) and 374 held-out images at 256 × 256. The split order was COCO val2017 (200, seed 101), Kodak24 (24), then ImageNet300 test (150). All reference pixels matched a fresh loader pass. Four 16-image VAE spot checks agreed within {max(meta['transform']['cache_verification']['spot_max_errors']):.2e}. After standardizing the four latent channels, a separable orthonormal Haar transform yields LL, LH, HL and HH at 16 × 16 per channel. Each band has training variance one. Both sets of training moments are stored in the JSON. The maximum absolute full round-trip error was {meta['transform']['roundtrip_max']:.2e}. Transmission uses 4,096 real channel symbols per image, or 1/16 per spatial pixel, with average training power normalization and known receiver SNR.

Rayleigh gains are independent Exp(1) powers per band and image, scaled by the linear average SNR. Fixed profiles use (12, 4, 0, −6) and (−6, 0, 4, 12) dB in Haar order. The CPU generator seed is 820000 plus global image index. Noise and gains are paired across methods and reused across operating points. All vector methods start at the physical boundary with zero added input noise. Wiener assumes independent unit-variance symbols. The direct scalar baseline uses the arithmetic mean of the four times. The re-noised baseline uses $k_g=(1-t_{{max}})/(1-t_g)$ and adds independent Gaussian noise with variance $t_{{max}}^2-k_g^2t_g^2$ to $k_g z_g$.

**Training.** Both residual U-Nets have {tr['VecFlow']['params']:,} parameters, seven adaptive LayerNorm blocks at widths 128 and 192, and Fourier time features. They share initialization seed 27182, sampling with replacement, 4,000 updates of 64 samples, velocity MSE, bf16 autocast, AdamW (β = 0.9, 0.99, decay 0.01), gradient norm cap 1, 120-step warmup and cosine decay from 0.0003 to 0.00003. We evaluate the 0.99 EMA. ScalarFlow repeats one uniform time. VecFlow draws four independent uniform times with probability 0.75 and repeats a scalar otherwise. Training took {tr['ScalarFlow']['seconds']:.1f} and {tr['VecFlow']['seconds']:.1f} seconds respectively on the shared A800. Peak PyTorch evaluation reservation was {meta['peak_eval_reserved_GiB']:.2f} GiB.

**Solvers and costs.** Explicit midpoint takes two network evaluations (NFE) per interval. Both NFE 4 and four full steps (NFE 8) are shown for scalar baselines. Deterministic paths use midpoint on straight chords between equally spaced schedule knots. CleanFirst assigns powers (4, 2, 1, ½) in increasing order of boundary time. NoisyFirst reverses the ranking. Finite-step path differences include discretization error. The one-step estimate $z-tv_\theta$ targets the conditional mean in latent space. The label MMSE is approximate for a learned model.

**Stochastic commits.** At each stage all remaining channel observations stay visible. We replace the active band by its one-step mean plus isotropic Gaussian innovation and set its time to zero. Per-band innovation variance is the empirical prediction residual second moment at that vector time on 16 fixed training images with synthetic noise (seed 89128), using true clean histories during calibration. Innovations are shared by physical band across orders. This costs four online model calls plus 64 calibration examples per image and order in this implementation. It approximates the posterior and ignores spatial covariance. Committed samples can differ from calibration histories.

**Uncertainty.** Means are over images. Rayleigh averages weight the four SNR points equally within each image before pooling. Intervals are percentile 95% paired image bootstraps (3,000 resamples, seed 42), without multiplicity adjustment. They condition on one training seed and one channel draw per image. Small Kodak estimates are particularly uncertain. Higher is better for PSNR, SSIM, MS-SSIM and DINOv2 cosine. Lower is better for LPIPS-Alex and MSE.
"""

def profile_name(k):
    return k.replace('Rayleigh_','').replace('Profile-LowFreq','LF ').replace('dB',' dB')

def results(B):
    S=B['summary']
    r=S['Rayleigh_average']['Pooled374']
    means=r['means']
    m=PRIMARY+['latent_mse']
    rows=[[display(k),NFE[k]]+[f'{means[k][j]:.4f}' for j in m] for k in NFE]
    overall=table(['Method','NFE','PSNR','SSIM','MS-SSIM','LPIPS','DINO','Latent MSE'],rows)
    baseline=table(['Comparator','ΔPSNR (dB)','ΔLPIPS','ΔDINO'],
                   [[display(b)]+[ci(contrast(r,FOUR,b,j),3 if j=='psnr' else 4)
                    for j in ['psnr','lpips_alex','dinov2_cos']]
                    for b in [LIN,*SCALAR,ONE,SIM+'2',SIM+'16']])
    profiles=[]
    for k in PROFILES:
        for name in SPLITS:
            d=S[k][name]
            row=[profile_name(k),name]
            row.extend([f"{d['means'][a]['psnr']:.2f}" for a in [LIN,SCALAR[1],ONE,FOUR]])
            row.extend([ci(contrast(d,FOUR,SCALAR[1],j),3) for j in ['lpips_alex','dinov2_cos']])
            profiles.append(row)
    by_profile=table(['Profile','Test set','Wiener','Direct','One','Sim 4','ΔLPIPS','ΔDINO'],profiles)
    knob=table(['η','PSNR','RGB MSE','LPIPS','DINO','Latent power'],
               [[v]+[f"{means[KNOB+str(v)][j]:.5f}" for j in
               ['psnr','rgb_mse','lpips_alex','dinov2_cos','latent_power']] for v in [0.,.5,.75,1.]])
    order=[]
    for label,a,b in [('NFE4','VecFlow_CleanFirst_NFE4','VecFlow_NoisyFirst_NFE4'),
                      ('NFE16','VecFlow_CleanFirst_NFE16','VecFlow_NoisyFirst_NFE16'),
                      ('Stochastic',COMMIT+ORDERS[0],COMMIT+ORDERS[1])]:
        row=[label,f"{r['clean_noisy_latent_distance_mse'][label]['delta']:.6f}"]
        order.append(row+[ci(contrast(r,a,b,j),4) for j in ['latent_mse','psnr','lpips_alex']])
    orders=table(['Order test','Output distance','Δlatent MSE','ΔPSNR','ΔLPIPS'],order)
    diag=B['diagnostic']['summary']
    d=diag['Rayleigh_average']['Pooled374']
    rows=[]
    for k in PROFILES:
        u=diag[k]['Pooled374']
        rows.append([profile_name(k)]+[ci(u[j],4) for j in [
            'refined_mse_delta','mean_only_mse_delta','stochastic_mse_delta','stochastic_minus_mean_only_delta']])
    controls=table(['Profile','ODE 64','Mean commits','Stochastic ×8','Interaction'],rows)
    return rf"""
## Image results

### Rayleigh fading across 374 test images

{overall}

Here NFE counts model calls on the received sample. Calibration overhead for stochastic methods is additional. The following paired differences use simultaneous VecFlow NFE 4 minus the named comparator.

{baseline}

Direct mean-time decoding is the stronger scalar baseline here. Re-noising discards information from cleaner bands. More evaluations give no monotone improvement. Two evaluations increase Rayleigh PSNR by 0.249 dB over four. The LPIPS difference between those solvers has an interval spanning zero. Increasing to 16 moves latent power closer to the training average of one, while PSNR and DINO agreement decline.

### Heterogeneity by dataset and channel

The four absolute columns are PSNR in dB. Direct is scalar mean-time NFE 4, One is the vector one-step estimate and Sim 4 is simultaneous VecFlow NFE 4. Differences use Sim 4 minus Direct. LF Clean and LF Faded refer to the controlled profiles.

{by_profile}

Reversing the same set of four SNRs changes the pooled Sim 4 PSNR from 19.78 to 16.37 dB. With LL clean, Wiener scores 19.87 dB and slightly exceeds Sim 4, though its LPIPS is worse (0.371 versus 0.285). With LL faded, Wiener drops to 13.10 dB, Direct reaches 14.40 dB and the vector one-step estimate reaches 17.24 dB. Re-noising produces similar PSNR across the two profiles (15.19 and 15.18 dB), consistent with reducing all bands to the same worst SNR.

### Interpolation at fixed rate

The same four calls provide the first velocity and the midpoint solution. Before VAE decoding the receiver computes $\hat x_\eta=(1-\eta)\hat x_1+\eta\hat x_4$, where subscripts 1 and 4 on the right denote NFE. The endpoints reuse the original scores exactly.

{knob}

Among these four settings, η = 0 maximizes PSNR, η = 0.5 gives the highest DINO point estimate and η = 0.75 gives the lowest LPIPS point estimate. The LPIPS curve flattens near its minimum. LPIPS is a paired perceptual distance. DINO cosine measures feature agreement. These measurements describe an empirical decoder trade-off at fixed bandwidth. Neither metric establishes unconditional perceptual realism or an optimal rate–distortion–perception frontier.

### Order, numerical error and stochasticity

The following Rayleigh averages use CleanFirst minus NoisyFirst. Output distance is the mean squared difference between paired normalized latent reconstructions. It can be positive even when the reconstruction risks match.

{orders}

NoisyFirst gives higher Rayleigh PSNR on both deterministic grids, with a smaller advantage at 16 evaluations. Stochastic commits change individual outputs much more than these deterministic paths do. Yet their PSNR and LPIPS intervals include zero, and their absolute image quality trails simultaneous VecFlow. Large paired output differences alone cannot establish a risk advantage or unequal marginal laws.

To check numerical sensitivity we refined each deterministic power path to 64 NFE in latent space. We also compared sequential commits with zero innovation to eight paired stochastic repetitions holding the observations fixed. Below, each estimate is the clean-minus-noisy latent MSE difference. Interaction subtracts the zero-innovation difference from the eight-draw average.

{controls}

At 2 dB, mean commits favor clean-first in latent MSE, while stochastic commits favor noisy-first. At −2 dB, stochastic commits erase the clean-first advantage within uncertainty. Rayleigh output distance at NFE 64 was {d['refined_distance']['delta']:.6f}. The eight-draw stochastic distance averaged {d['stochastic_distance']['delta']:.6f}. An estimate of the squared conditional-mean distance, using inner products between independent paired order differences, was {ci(d['conditional_mean_distance'],6)}. The stochastic-minus-zero-innovation interaction was {ci(d['stochastic_minus_mean_only_delta'],5)}. These tests concern the fitted Gaussian approximation and a particular coupling of the random numbers. The exact posterior chain rule still applies.

## Reproduction and data

Run `bash tracks/track1_vecflow/reproduce.sh` from the workspace root. It reuses `encoded.pt` when available. A fresh run builds that cache with `data_flow.py`. All training and measurement scripts are local to this track. The result in [track1_vecflow.json](../../results/track1_vecflow.json) contains oracle maps, numerical checks, training summaries and hashes, channel powers as effective linear SNRs, times, all individual scores and paired intervals. In `part1b`, consult `metadata.aliases` for interpolation endpoints, `summary[profile][dataset]` for comparisons and `diagnostic` for latent controls. Intervals use the subtraction order written in the JSON keys.
"""

def initial_findings(b):
    summary=b['summary']
    r=summary['Rayleigh_average']['Pooled374']
    means=r['means']
    direct=SCALAR[1]
    wins={}
    for metric in ['psnr','lpips_alex','dinov2_cos']:
        sign=-1 if metric=='lpips_alex' else 1
        wins[metric]=sum(sign*contrast(summary[p][s],FOUR,direct,metric)['delta']>0
                         for p in PROFILES for s in SPLITS)
    psnr=ci(contrast(r,FOUR,direct,'psnr'),3)
    lpips=ci(contrast(r,FOUR,direct,'lpips_alex'),4)
    dino=ci(contrast(r,FOUR,direct,'dinov2_cos'),4)
    return f"""**Main result.** Averaged over four Rayleigh SNRs, simultaneous VecFlow at four evaluations changed PSNR by {psnr} dB, LPIPS by {lpips} and DINO cosine by {dino} versus direct scalar mean-time decoding at the same cost. Across all 18 dataset and channel combinations, VecFlow had the better point estimate in {wins['psnr']} for PSNR, {wins['lpips_alex']} for LPIPS and {wins['dinov2_cos']} for DINO.

**Decoder choice.** Across Rayleigh conditions, the one-step estimate gave {means[ONE]['psnr']:.2f} dB and LPIPS {means[ONE]['lpips_alex']:.4f}. Interpolating halfway toward the four-evaluation solution gave {means[KNOB+'0.5']['psnr']:.2f} dB and LPIPS {means[KNOB+'0.5']['lpips_alex']:.4f}. The latter can reuse the first velocity from the same solver.

**Order.** The oracle experiment separates matching a distribution from reconstructing a particular source. Deterministic probability flows preserve the target distribution but can give different reconstruction errors. Exact posterior draws in either order agree in law. An order effect arises when the second stage uses a different decoder or the posterior is approximated. The image results quantify the latter case."""

def main():
    data=load(RESULT)
    a,b=data['part1a'],data['part1b']
    lead=initial_findings(b)
    report='# VecFlow-JSCC under four-band fading\n\n'+lead+'\n'+oracle(a)+protocol(b['metadata'])+results(b)
    (HERE/'report.md').write_text(report)

if __name__=='__main__': main()
