"""Generate the paper-style report from the full structured results."""
import json
from config32 import OUTPUT,ROOT,TEST,U,O,M4,Y,M,C,F,D,MC,FC

LABELS={U:'Uncorrected',O:'Oracle CSI',M4:'M4',Y:'Cycle',M:'Marginal',C:'DepOnly',
        F:'Full',D:'Supervised',MC:'Marginal refined',FC:'Full refined'}
DATA={'coco':'COCO','imagenet':'ImageNet','kodak':'Kodak 256','kodak512':'Kodak 512'}

def pct(x):
    return f'{100*x:.2f}%'

def table(header,rows):
    lines=['| '+' | '.join(header)+' |','|:---|'+'---:|'*(len(header)-1)]
    lines.extend('| '+' | '.join(map(str,row))+' |' for row in rows)
    return '\n'.join(lines)

def write_report(data):
    regimes=data['regimes']
    a,b,c=[regimes[mode]['pooled']['methods'] for mode in 'ABC']
    def ci(mode,baseline,metric,scale=1):
        triple=regimes[mode]['pooled']['full_minus_baseline_delta_ci95'][baseline][metric]
        delta,lo,hi=[v*scale for v in triple]
        return f'{delta:+.2f} [{lo:+.2f}, {hi:+.2f}]'
    def overall(group):
        rows=[]
        for method,x in group.items():
            rows.append([LABELS[method],*(pct(x[k]) for k in ['block_accuracy','tuple_accuracy','relative_accuracy']),
                         f"{x['phase_rmse_deg']:.1f}",f"{x['psnr']:.2f}",
                         *(f'{x[k]:.4f}' for k in ['ssim','ms_ssim','lpips_alex','dinov2_cos'])])
        return table(['Receiver','Block','Tuple','Relative','RMSE °','PSNR dB','SSIM','MS-SSIM','LPIPS ↓','DINO ↑'],rows)
    def conditions(mode):
        rows=[]
        for name in TEST:
            cells=regimes[mode]['datasets'][name]['by_snr_db']
            for db,cell in cells.items():
                x=cell['methods']
                methods={ 'A':[M,F,D,Y],'B':[M4,MC,FC,D],'C':[M,F]}[mode]
                row=[DATA[name],db]
                for m in methods:
                    row.append(f"{x[m]['block_accuracy']*100:.1f} / {x[m]['psnr']:.2f}")
                if mode!='B':
                    row.extend([pct(x[C]['tuple_accuracy']),pct(x[C]['relative_accuracy'])])
                rows.append(row)
        head=['Set','dB']+[LABELS[m] for m in methods]
        if mode!='B':
            head+=['Dep tuple','Dep relative']
        return table(head,rows)
    moments=[]
    for db,v in data['moments'].items():
        w=v['noisy']
        moments.append([db,*(f'{v[k+"_mean_abs"]:.3f}' for k in ['real_skewness','real_excess_kurtosis','abs_Ez2','abs_Ez4']),
                        f"{w['abs_mean_m4']:.3f}",f"{w['complex_sd']:.3f}",f"{w['mean_over_sd']:.3f}",
                        f"{w['mod90_rmse_deg']:.2f}",f"{v['noisy_subtile']['mod90_rmse_deg']:.2f}"])
    moment_table=table(['dB','Skew','Excess','P₂','P₄','Pooled M4','SD','Ratio','RMSE 1024','RMSE 256'],moments)
    checks=data['phase_checks']
    coherence=checks['coherence_check']
    reps=data['control']['independent_replications']
    st,sh=reps['mean']
    contrasts=[]
    for mode,baselines in [('A',[M,D,Y]),('B',[MC,D]),('C',[M])]:
        for base in baselines:
            contrasts.append([mode,LABELS[base],ci(mode,base,'block_accuracy',100),
                              ci(mode,base,'tuple_accuracy',100),ci(mode,base,'psnr'),
                              ci(mode,base,'phase_rmse_deg')])
    contrasts=table(['Regime','Baseline','Block Δ pp','Tuple Δ pp','PSNR Δ dB','RMSE Δ °'],contrasts)
    transfer=[]
    for mode in 'ABC':
        for name in ['kodak','kodak512']:
            x=regimes[mode]['datasets'][name]['overall']['methods']
            mm,ff=(MC,FC) if mode=='B' else (M,F)
            transfer.append([mode,DATA[name],pct(x[mm]['block_accuracy']),pct(x[ff]['block_accuracy']),
                             pct(x[ff]['tuple_accuracy']),pct(x[ff]['relative_accuracy']),
                             f"{x[ff]['psnr']:.2f}",f"{x[O]['psnr']:.2f}"])
    transfer=table(['Regime','Crop','Marginal block','Full block','Full tuple','Full relative','Full dB','Oracle dB'],transfer)
    def split_psnr(name):
        v=regimes["B"]["datasets"][name]["overall"]["full_minus_baseline_delta_ci95"][D]["psnr"]
        return f"{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]"
    l=data['training']['lambda']
    text=f"""# CopulaPilot on frozen SwinJSCC

## Main finding

The learned dependence term helped when packets came from one image. Across 1,990 quarter-turn transmissions, it raised block accuracy from **{pct(a[M]['block_accuracy'])} to {pct(a[F]['block_accuracy'])}** and exact four-packet recovery from **{pct(a[M]['tuple_accuracy'])} to {pct(a[F]['tuple_accuracy'])}**. The paired mean PSNR gain was **{ci('A',M,'psnr')} dB** with a 95% interval. Shuffling the same received packets across images reversed the block gain to {ci('C',M,'block_accuracy',100)} percentage points.

The strongest discrete receiver was cycle consistency, with {pct(a[Y]['block_accuracy'])} block accuracy and {a[Y]['psnr']:.2f} dB PSNR. It used 13 frozen decode–encode evaluations per image. The direct classifier also outperformed Full on discrete block accuracy. Under continuous drift, refined Full reached {b[FC]['psnr']:.2f} dB and the classifier reached {b[D]['psnr']:.2f} dB. Large sign errors still dominated Full’s absolute phase RMSE.

## Physical model and splits

The official DIV2K SwinJSCC w/ SA&RA checkpoint was loaded in evaluation mode with all parameters frozen. Each image was separately encoded at 1, 4, 7, 10 and 13 dB with the first 32 channels of the supplied nested order. The complex value in channel m was x[2m] + j x[2m+1]. Every cached image passed the real mean-square check of 0.5 within 1e−5. Complex power averages one **over the image and channels**. Individual channels have different powers.

Four spatial quadrants in TL, TR, BL, BR order experience independent constant phases. The receiver sees r_g = exp(jφ_g) z_g + n_g, with independent circular complex noise of power 10^(−SNR/10). With 16 complex channels and stride 16, packet length is **16 × (H/32) × (W/32)**. This gives 1,024 symbols at 256 px and 4,096 at 512 px. The smaller counts in the task are incompatible with all 32 real channels and four quadrants. A separate 256-symbol measurement below uses a 4×4 subtile per packet.

Zero phase pilots were used. All methods know the nominal SNR. The shared decoder uses the original per-image RMS normalization gain, also available to cycle consistency. The other phase estimators never see that gain. This setup measures blind phase synchronization given the codec’s gain convention. It does not demonstrate recovery of an unknown amplitude.

* COCO train2017 supplied 3,500 images for receiver fitting, with the first 3,000 used for moment diagnostics. COCO val2017 supplied 200 held-out images. The shared loader uses seed 42, square center cropping and resizing to 256.
* ImageNet300 supplied the first 150 images for λ calibration and the remaining 150 for testing. Kodak24 uses both 256 and 512 center crops of the same 24 originals. No model was refit at 512.
* A and C each use 398 image views at five SNRs. B uses the same views at 4, 7 and 10 dB, giving 1,194 transmissions. Each primary condition uses one seeded phase/noise realization per image shared across receivers.

## Are the latents Gaussian?

{moment_table}

Each SNR uses 768,000 spatial samples per channel. Skew and excess are mean absolute standardized skewness and excess kurtosis across 32 real components. P₂ and P₄ are means of the magnitudes of uncentered E[z²] and E[z⁴] across 16 complex channels. The JSON also provides centered pseudo-covariance, power, means, standard deviations and all individual channel moments. Pooled M4 is the magnitude of the mean of the noisy packet statistic at zero phase, SD is its complex root-mean-square deviation over 12,000 packets, and ratio is magnitude divided by SD. The last columns are modulo-90° RMSE in degrees.

The marginals are nearly symmetric but heavy-tailed, with excess kurtosis around two. Both channel anisotropy and nonzero fourth moments remain. Packet variation dominates the pooled fourth moment. A uniformly random residual in [−45°, 45°] would give 25.98° RMSE. The 256-symbol diagnostic approaches this value. More fundamentally, multiplying by j leaves every fourth power unchanged. Thus **no statistic of fourth powers alone can identify the quarter-turn branch** under a uniform prior and circular noise. The tested receiver uses the principal argument of mean(r⁴) divided by four, with no oracle branch choice.

## Receiver training and inference

All three independent networks used 2,200 AdamW updates, batch size 128, seed 327, a one-cycle schedule with peak learning rate 0.0015 and weight decay 0.005. Each update samples one of the five SNRs, distinct training images and fresh noise.

* **Marginal** has 172,996 parameters in four disjoint groups of 2D convolutions, SiLU and global average pooling. Balanced logistic loss contrasts true noisy packets with independent uniform continuous rotations of those same packets. Its ideal logit is log p_g minus log of the rotation-averaged density. The denominator is constant along a phase orbit.
* **DepOnly** has 223,393 parameters. Each directed seam supplies complex channel cross-products from adjacent edge vectors, normalized edge vectors and whole-block means. Two ConvNeXt-style residual layers mix the four seams with circular depthwise convolutions and channel MLPs. SNR and seam orientation are covariates. Positives contain four unrotated noisy quadrants from one image. Negatives use four distinct cyclic offsets within a randomized batch. This preserves every noisy packet exactly once per location for each class. No phase-rotated negatives or phase labels enter this loss.
* **Full** scores C + λ Σ M_g. ImageNet dev selected λ = {l:g} from nine powers of two between 1/16 and 16 by total correct blocks, with exact tuples as tie-breaker. All 256 joint hypotheses are scored together per image. Each marginal logit is reused across compatible states. Cross-products rotate by the difference of the two trial angles. The accelerated computation was checked against explicit derotation of all 256 states at 7 dB for each test set.
* **Supervised** has 252,772 parameters, a spatial CNN over the reassembled lattice and four pooled four-way outputs. Its cross-entropy training sees only independent quarter turns. **Cycle** starts at zero and sweeps once through TL, TR, BL, BR. It minimizes full-frame normalized latent MSE after decoding and re-encoding at each of four candidate angles, reusing the current residual. No training or clean image reference is used in that search.

With exact densities, log p_joint = log(p_joint / ∏ p_g) + Σ log p_g. The ideal balanced discriminator on raw packets targets the first term. This implementation estimates a ratio **in a compressed feature space**. Equal packet marginals eliminate single-packet class cues in the training pairs. They do not prove that the fitted score contains only semantic information. Seam continuity, texture and common normalization can also contribute. The coherence classifier attained pooled AUC {coherence['auc']:.4f} on true-phase noisy test tuples versus their shuffles.

All dependence features are invariant to common phase, so DepOnly fixes the first estimated phase at zero by tie-breaking. Under independent uniform quarter turns, even perfect relative synchronization gives only 25% expected exact recovery in this convention. Chance without relative information is 1/256 for a tuple and 1/64 for relative alignment.

## Metrics

Block success requires wrapped absolute error below 45°. Tuple success requires four successes together. For discrete slips these correspond to exact nearest-grid decisions. Relative accuracy requires the four residuals, rounded to quarter turns, to coincide modulo four. For continuous phases these are tolerance metrics. The JSON additionally reports accuracy of pairwise differences across the six edges of the complete graph, absolute MAE, modulo-180° RMSE, half-turn error rate and the fraction within 10°. Reported phase RMSE takes the square root after averaging squared principal errors over packets.

The shared ImageEvaluator computes per-image PSNR, SSIM, MS-SSIM, LPIPS-Alex and DINOv2 with registers cosine similarity. Lower LPIPS and phase errors are better. Other image scores increase with quality. Duplicate phase estimates for an image share a single decode and evaluation.

## A · Independent quarter turns

{overall(a)}

DepOnly recovered the relative tuple on {pct(a[C]['relative_accuracy'])} of transmissions. Full lifted relative recovery to {pct(a[F]['relative_accuracy'])}. The most common ambiguity after marginal scoring is sign. A half-turn accounts for {pct(a[M]['half_turn_rate'])} of all marginal packet estimates. Full often resolves these errors together, which explains how tuple and block accuracy can move by very different amounts.

## B · Continuous drift

{overall(b)}

Each burst has a single independent uniform phase on [0, 2π). Starting at the best joint grid point, each refined receiver takes 20 Adam ascent steps on the four angles at learning rate 0.12, retaining the highest-scoring iterate per image. Full uses the same calibrated λ. Gradient updates affect only angles. The supervised output stays on the four-way grid. Continuous drift is unseen as a supervised class target, although the marginal density estimator **does see continuous rotations as negatives**.

The objective increased on every matched continuous transmission. The smallest measured Full score increase was {checks[FC]["min_score_gain"]:.3f}. Yet Full’s absolute phase RMSE **worsened from {checks[FC]["coarse"]["phase_rmse_deg"]:.2f}° to {b[FC]["phase_rmse_deg"]:.2f}°**. Moving toward a sharp mode near the opposite sign can improve alignment modulo 180° while amplifying a large absolute error.

Full’s fraction within 10° moved from {pct(checks[FC]['coarse']['within_10_deg'])} on the coarse grid to {pct(b[FC]['within_10_deg'])} after refinement, versus {pct(b[D]['within_10_deg'])} for the classifier. Full’s modulo-180° RMSE was {b[FC]['mod180_rmse_deg']:.2f}°, while {pct(b[FC]['half_turn_rate'])} of errors were nearest a half-turn. The classifier has lower absolute RMSE. Any four-way grid receiver under uniform drift has at least 25.98° RMSE even with perfect nearest-bin selection.

The PSNR comparison with the discrete classifier depends on the source distribution. Full minus Supervised was {split_psnr("coco")} dB on COCO and {split_psnr("imagenet")} dB on ImageNet. These paired estimates offer limited support for a general advantage across datasets.

## C · Cross-image falsification

{overall(c)}

Each composite receives its four noisy packets from distinct source images. Each location uses a permutation of A’s packets, including their original phases and noise, which is distributionally equivalent to shuffling before transmission. The marginal network was rerun. **Every marginal prediction matched its permuted A prediction exactly** across all 20 cells. Grouping into tuples changes, so tuple accuracy can change. Decoding restores each source packet’s own gain and compares with the corresponding RGB quadrant mosaic. The decoder sees artificial seams and contexts, even under oracle CSI. Image comparisons should therefore stay within C.

DepOnly’s relative accuracy fell to {pct(c[C]['relative_accuracy'])}, compared with 1.5625% chance. In 16 further paired phase-only runs using the same images with fresh noise, phases and permutations, mean relative success was {pct(st[3])} intact and {pct(sh[3])} shuffled (between-run SD {100*reps['sd'][1][3]:.2f} pp). Shuffled DepOnly block and tuple means were {pct(sh[1])} and {pct(sh[2])}. This is a large collapse with a small residual above the random relative benchmark. Exact chance is not established.

Full’s mean block gain over Marginal changed from {100*(st[4]-st[0]):+.2f} pp to {100*(sh[4]-sh[0]):+.2f} pp in these replications. The positive pooled gain disappeared and became a penalty. A claim of an exact 100% loss in every condition would be too strong. These replications characterize channel and shuffle variability on fixed images, without independent training runs.

## Paired uncertainty

{contrasts}

Entries are Full minus baseline with 95% percentile intervals. B uses refined Full. The shared paired bootstrap uses 3,000 resamples and seed 42 for mean differences within a set. RMSE is recomputed within each draw. Pooled intervals stratify by dataset and preserve both Kodak crops of an original together. Each resampled image row retains all SNRs. Point estimates weight each image view and SNR equally. C intervals are descriptive conditional on the mosaic assignment because different composites reuse quadrants from the same originals. No multiplicity correction was applied.

## Cross-resolution transfer

{transfer}

The 512 crop contains four times as many symbols and covers a different field of view. These paired crops test transfer of the same receivers. They cannot isolate a pure packet-length effect. Kodak has only 24 originals.

## Per-condition results

Paired entries give block accuracy in percent followed by PSNR in dB. The last two columns in A and C are dependence-only tuple and relative accuracies.

### A

{conditions('A')}

### B

{conditions('B')}

### C

{conditions('C')}

## Reproducibility

Run `bash reproduce32.sh` from this directory in the supplied workspace with a fresh k32 cache. The pinned wrapper selects physical GPU 0 and offline dependencies. The 32-channel pipeline uses `cache/k32/` and `checkpoints/k32/`. Prior eight-channel artifacts are separate. Cached stages skip existing outputs, so use a fresh cache for changed weights or settings. The initial fit and phase trials use fixed seeds and CUDA TF32. Small device-dependent numerical differences are possible.

The complete [structured results](../../results/track3_copulapilot.json) contain the selected channel order, moment vectors, calibration counts, training losses, mean cycle residuals after each coordinate, phase diagnostics, all five image scores and paired intervals for each comparison against Full. The primary results use one training seed. A synchronization gain from dependence does not establish that the physical signal is specifically semantic, or that a learned receiver beats decode–encode search.
"""
    return text

if __name__=='__main__':
    (ROOT/'report.md').write_text(write_report(json.loads(OUTPUT.read_text())))
