import guard
import json
import numpy as np
import pandas as pd
from analysis_bc import NAMES, RATES, QUALITY, REGIONS

SHORT = dict(zip(NAMES,['U','P','S','O','J','D']))
lines = []


def write(s):
    lines.extend([str(s),''])


def table(header,rows):
    def row(r):
        return '| '+' | '.join(map(str,r))+' |'
    lines.extend([row(header),row(['---']*len(header))])
    lines.extend(row(r) for r in rows)
    lines.append('')


def read(name):
    return json.loads((guard.OUT/(name+'.json')).read_text())


def pct(x):
    return f'{100*x:.2f}%'


def num(x):
    return f'{x:.6g}'


def label(key):
    return '/'.join([SHORT[key[0]],*key[1:]])


def verdict(a,bc):
    pair = [a['VAE0'][d] for d in ('zncc','raft')]
    g = list(bc['C']['gains'].values())
    ok = [all(v['r2']>=.30 for v in pair),all(v['modulation']>=.15 for v in pair),
          all(v['tracks']>=24 for v in pair),
          all(max(v['lin'],v['cov'])>=.4 for v in pair),
          all(a[k][d]['ratio']<=.25 for d in ('zncc','raft') for k in ('identity0','aa0'))
          and all(a[k][d]['tracks']>=24 for d in ('zncc','raft') for k in ('tight0','VAE3')),
          all(v['matched'] for t in bc.values() for v in t['checks'] if v['baseline']!=NAMES[3]),
          sum(v['gain']>=.10 for v in g)>=2,
          sum(v['ci'][0]>.03 and v['positive']>=6 for v in g)>=2]
    reasons = [
        'Held-out harmonic R² ≥ 0.30 each. '+', '.join(num(v['r2']) for v in pair),
        'Modulation ≥ 15% each. '+', '.join(pct(v['modulation']) for v in pair),
        'At least 24/32 within one. '+', '.join(str(v['tracks'])+'/32' for v in pair),
        'Held-out R² ≥ 0.40 each. Best single predictor '+', '.join(num(max(v['lin'],v['cov'])) for v in pair),
        'Identity and low-pass ≤ 25% each, padding and phase checks. Low-pass '+', '.join(pct(a['aa0'][d]['ratio']) for d in ('zncc','raft')),
        'All rates and deployable comparisons within 5% MSE and 0.01 LPIPS. '+str(sum(not v['matched'] for t in bc.values() for v in t['checks'] if v['baseline']!=NAMES[3]))+' unmatched',
        '≥ 10% at two rates. '+', '.join(pct(v['gain']) for v in g),
        'Lower bound > 3% and ≥ 6/8 at two rates. '+', '.join(pct(v['ci'][0])+' and '+str(v['positive'])+'/8' for v in g)]
    gates = {f'P1-G{i+1}':dict(verdict='PASS' if flag else 'FAIL',evidence=reason) for i,(flag,reason) in enumerate(zip(ok,reasons))}
    guard.dump('gate_verdict.json',dict(decision='PASS' if all(ok) else 'KILL',gates=gates))
    table(['Gate','Verdict','Criterion and observed evidence'],[(k,v['verdict'],v['evidence']) for k,v in gates.items()])


def mechanism(a):
    write('## A · Frozen representation and controls')
    write('All 128 DEV images cover 32 disparities × 8 phases for each of four codecs. Both matchers ran on every cell. Identical identity pairs reuse the same result across k. The first 32 images also cover absolute phase 3 and a tight-crop control. Images 0–63 fit the model. Images 64–127 alone score generalization. The two 32-image sensitivity runs are descriptive in-sample checks.')
    write('RGB lies in [0,1]. Input to KL-f8 is 2x−1. We use unscaled posterior means, fp16 frozen weights, and clipped decoder outputs. The common 128² region starts on an eight-pixel grid with real-image context. Crop origins move by −a and d−k−a. Slicing at 32+a and 32+a+k restores physical coordinates. A four-column right halo gives valid 9×9 windows even at x=36 and δ=35. The score uses x=36…123, y=16…111. ZNCC refines interior peaks by a parabola. RAFT-small uses 12 updates with mixed precision and negative horizontal flow. No flow clipping or outlier rejection is applied.')
    write('The 128² tight check has no input margin. It scores x=39…116 so all ZNCC candidates are valid. For RAFT the last k right columns come from a second tight reconstruction at q+8. Thus its field of view differs slightly. Decimation samples every eighth pixel before bicubic interpolation. The low-pass arm first applies a 25² Gaussian with σ=4. The image margins isolate the scored region from the filter edge.')
    write('Each cell is an image mean. Balanced least squares fits row and column means minus the grand mean, then projects the interaction onto cosine and sine. The strict test subtracts training main effects from test cells and uses 1−MSE/variance of that residual. The centered sensitivity subtracts test main effects without refitting the harmonic. Modulation uses the training mean. Tracking compares the empirical test minimum to d mod 8, with circular tolerance one. Identity has zero interaction, so its phase optimum and interaction R² are undefined.')
    rows = []
    for key in ['VAE0','VAE3','tight0','identity0','decimate0','aa0']:
        for d in ('zncc','raft'):
            v = a[key][d]
            rows.append([key,d,*[num(v[j]) for j in ('mean','c','s','amp')],pct(v['modulation']),
                         *(['—']*3 if key=='identity0' else [num(v['r2']),num(v['centered_r2']),v['tracks']])])
    table(['Arm','Matcher','Mean MSE','c','s','Amplitude','Modulation','R²','Centered R²','Hits /32'],rows)
    write('Luma uses weights 0.299, 0.587 and 0.114. The central clean horizontal derivative weights aligned residual products. The 9² linearized local error divides the summed gradient–residual difference by summed gradient energy plus 10⁻⁴. Regression uses separately double-centered predictor cells and training-only slopes. Single-predictor R² determines G4. A joint fit tests sensitivity to collinearity.')
    table(['Matcher','Linear R²','Covariance R²','Joint R²','Linear centered','Covariance centered'],
          [[d,*[num(a['VAE0'][d][s]) for s in ('lin','cov','lin_cov','centered_lin','centered_cov')]] for d in ('zncc','raft')])
    mono = a['VAE0']['mono_k']
    table(['k','Left MSE','Left LPIPS','Right MSE','Right LPIPS'],[[k,*[num(v[k]) for v in mono.values()]] for k in range(8)])
    write('Both matchers favor alignment. Only ZNCC clears the out-of-sample harmonic threshold. The phase preference survives real context and the second absolute phase. Anti-aliasing leaves too much interaction to claim the proposed specificity. Aliased RAFT errors can be extremely large, so their raw scale is retained. The centered RAFT covariance sensitivity cannot rescue the strict training-main-effect test.')


def methods(alloc):
    write('## B and C · Transmission protocol')
    table(['Key','Scheme'],[[v,k] for k,v in SHORT.items()])
    write('O is a ground-truth diagnostic only. No oracle enters selection of a deployable winner. P uses the rounded median of source-only ZNCC modulo eight. S permutes those indices across the split with seed 61. O uses ground truth for translations and the rounded median valid disparity for a real crop. Encoder input has 192² real context. Each packet represents two central 4×16×16 posterior means. A phase crop starts k pixels earlier. The decoder undoes k in image space and reflects the last k missing columns using received pixels. No other samples are supplied to the receiver.')
    write('B uses eight translations per DEV image, d=(7i+j) mod 32 for j=0…7. Each image spans all residues and each d occurs 32 times. FIT has 16 spatially distributed pairs per image. The first 96 FIT images train mean-centered PCA and product quantizers. The final 32 select predictive splits using total two-view latent squared error. FIT contributes no evaluation rows. Independent views share a basis. Joint PCA sees concatenated views and retains up to 1,536 coordinates. Four-dimensional groups share normalized FIT-only Lloyd dictionaries with 1–6 bits and a zero-bit mean option. Dynamic programming minimizes measured FIT distortion over these options at the exact payload. Optimality applies only to this allocation problem and the enumerated prediction grid.')
    write('D tests reference shares 37.5%, 50% and 62.5% of the post-header rate, each with a six-bit scalar or four six-bit block estimates over −16…47. Bilinear latent warping samples the decoded reference at x+d/8. A separate PCA and product quantizer fits each right residual. The complete search and packet digests are in results/allocation.json. Packet fields are integer indices, packed into bytes and parsed again. Codecs and rates are fixed operating points known to both ends. No adaptive codec identifier is sent.')
    rows = []
    for key,v in alloc.items():
        for i in (0,1,4,5):
            spec = v['codecs'][NAMES[i]]['bits']
            rows.append([key,'P/S/O' if i==1 else SHORT[NAMES[i]],*spec.values(),sum(spec.values())])
    table(['Task/rate','Codec','D₀ header','Phase','Left or joint','Disparity','Right or residual','Total'],rows)
    write('C uses canonical physical scenes only. Full-frame source ZNCC searches 0…160. D₀=8 floor(median/8), capped at 120, shifts the right crop left by D₀. All codecs pay four bits for D₀/8. Because D₀ is a multiple of eight, (d−D₀) mod 8 = d mod 8 exactly. GT is used only for evaluation eligibility, masks, oracle diagnostics and held-out calibration targets. An eight-pixel grid and greedy farthest-point selection give eight crops per scene, with overlap in small scenes. Context is at least 32 pixels. Both the full crop and evaluated interior have ≥60% valid non-occluded coverage. All scored disparities lie in −16…47 after the shift. This restricts generalization to eligible windows.')
    write('B and C score the same full-support rectangle x=51…107 and y=4…123 for all decoders. The primary mask includes every non-occluded valid pixel there. Texture uses the upper half of absolute horizontal luma gradient within that mask. Boundary uses Euclidean distance ≤3 to either endpoint of a valid horizontal or vertical disparity jump >2 px. Bad-2 uses strict absolute error >2. Inverse-depth MSE in m⁻² scales disparity MSE by [1000/(f·baseline_mm)]² using scene calibration. The additive principal-point offset cancels.')
    write('Direct matching correlates 3×3 patches of channel-centered received latents at integer shifts −3…6, refines the peak, multiplies by eight, adds signaled k and interpolates to pixel resolution. All matchers add the received D₀. Field reads the predictive disparity symbol itself. For each rate, codec and decoder, an affine least-squares mapping of absolute prediction to true disparity is fitted on non-occluded pixels from all other images in B or all other physical scenes in C. The same mapping scores all strata. Calibrated results measure cross-validation performance. Applying such a mapping in deployment requires representative labeled calibration data.')


def outcomes(bc):
    write('## Equal-bit results')
    write('MSE is in squared pixels. Each physical unit pools errors by pixel count and the headline averages the units equally. For the strongest comparison, both sides take their best mean across raw and calibrated decoders at each rate, excluding the oracle. This favors the candidate relative to fixing its decoder in advance. Baseline identity is fixed across 10,000 paired scene bootstrap samples, seed 61. Intervals are percentile intervals conditional on those choices and fitted predictions. The small DEV sample and decoder selection limit inference.')
    rows = []
    for r,g in bc['C']['gains'].items():
        rows.append([r,label(g['candidate']),num(g['mean_candidate']),label(g['baseline']),num(g['mean_baseline']),
                     pct(g['gain']),' to '.join(map(pct,g['ci'])),str(g['positive'])+'/8',label(g['best_image_or_latent']),
                     pct(g['gain_vs_image_or_latent']),label(g['best_direct']),pct(g['gain_vs_direct'])])
    table(['Bits','P decoder','P MSE','Best','Best MSE','Gain','95% CI','Wins','Best excluding field','Gain','Best direct','Gain'],rows)
    scene = pd.read_csv(guard.OUT/'stage_c_per_scene.csv')
    rows = []
    for r,g in bc['C']['gains'].items():
        for name,gain in zip(g['scenes'],g['scene_gains']):
            def value(triple):
                c,d,t = triple
                row = scene[(scene.rate==int(r))&(scene.scene_id==name)&(scene.codec==c)&(scene.decoder==d)]
                return num(row['nocc_'+t+'_mse'].iloc[0])
            rows.append([r,name,value(g['candidate']),value(g['baseline']),pct(gain)])
    table(['Bits','Physical scene','P MSE','Best baseline MSE','Gain'],rows)
    write('B has exact synthetic translations. The source estimator recovers every rounded scalar, so the deployable and oracle packet streams coincide. The predictive field alone has zero error. Relative gain against zero is undefined.')
    for task in ('B','C'):
        write('### Stage '+task+' decoder results')
        regs = REGIONS if task=='C' else REGIONS[:1]
        rows = []
        for r in bc[task]['metrics']:
            rows.append([r['rate'],SHORT[r['codec']],r['decoder'],
                        *[num(r[reg+'_'+t+'_mse']) for reg in regs for t in ('raw','cal')]])
        table(['Bits','Codec','Decoder',*[reg+' '+t for reg in regs for t in ('raw','cal')]],rows)
        if task=='C':
            write('Calibrated secondary metrics follow. The scene CSV retains both raw and calibrated values.')
            rows = []
            for r in bc[task]['metrics']:
                rows.append([r['rate'],SHORT[r['codec']],r['decoder'],
                            *[v for reg in regs for v in [pct(r[reg+'_cal_bad2']),num(r[reg+'_cal_inverse_mse'])]]])
            table(['Bits','Codec','Decoder',*[reg+' '+t for reg in regs for t in ('Bad-2','inverse MSE')]],rows)
        write('### Stage '+task+' monocular quality')
        write('RGB MSE and LPIPS cover each entire reconstructed 128² view. Aligned latent MSE compares the right reconstruction after a k/8 bilinear sampling correction to the original k=0 latent, with border replication. This includes interpolation and representation shift. Native right MSE uses its own phase reference and isolates quantization. Deltas compare P with the named row. LPIPS uses absolute units and MSE uses relative change. Matching tests absolute magnitudes.')
        rows = []
        for diff in bc[task]['checks']:
            v = next(u for u in bc[task]['quality'] if u['codec']==diff['baseline'] and u['rate']==diff['rate'])
            assert v['codec']==diff['baseline']
            rows.append([v['rate'],SHORT[v['codec']],*[num(v[s]) for s in QUALITY],
                         *[num(diff[s]) if 'lpips' in s else pct(diff[s]) for s in QUALITY[:-1]],
                         'yes' if diff['matched'] else 'no'])
        cols = ['RGB L','LPIPS L','RGB R','LPIPS R','Latent L','Latent R']
        table(['Bits','Key',*cols,'Native R',*['Δ '+s for s in cols],'Match'],rows)


def sensitivity(a,bc):
    import diagnostics
    ref = diagnostics.matched_control()
    quality = diagnostics.matched_quality(bc)
    boot = diagnostics.bootstrap_alternates(bc,quality)
    guard.dump('sensitivity.json',dict(control32=ref,quality=quality,alternates=boot))
    write('## Failure analysis')
    write('The aligned phase wins on both unquantized matchers. Its advantage is less regular on RAFT. For the same 32 images, fitted amplitudes below compare the reference, the altered absolute phase and the tight crop. The weak RAFT harmonic and changing coefficients do not establish invariance of the entire curve.')
    table(['Matcher','32 px, a=0','32 px, a=3','Tight, a=0'],[
        [d,num(ref[d]['amp']),num(a['VAE3'][d]['amp']),num(a['tight0'][d]['amp'])] for d in ('zncc','raft')])
    write('At 256 bits on synthetic translations, raw RAFT MSE drops from 150.60 to 64.99 px² with phase alignment. Predictive coding reaches 6.11 px². Its transmitted scalar identifies the whole synthetic displacement, while k alone identifies only a residue class. Real scenes contain multiple depths, so a single phase cannot align every local correspondence.')
    write('D wins all three real rates. Its scalar is identical across rates because the selected six-bit field is unchanged. Even excluding the field-only decoder, D with RAFT beats P at all rates. D also has better right-view RGB fidelity. At 256 bits the candidate’s right MSE is 42.15% higher and its LPIPS is 0.0761 higher. These large imbalances prevent attributing the observed disparity gaps solely to sampling phase.')
    write('Restricting the comparison to alternatives meeting every monocular tolerance leaves U and S at 256 bits and only S at the two higher rates. The matched subset crosses 10% at only one real rate. Its intervals include substantial uncertainty. The separate non-field and direct-only comparisons retain all competing codecs. None of these sensitivity analyses changes G6–G8.')
    table(['Bits','Subset','Comparator','Gain','95% CI','Wins'],[
        [v['rate'],v['subset'],label(v['key']),pct(v['gain']),' to '.join(map(pct,v['ci'])),str(v['positive'])+'/8'] for v in boot])
    write('The restricted predictive search selects its largest reference share at every rate. A wider search might improve it. Heavy crop overlap in ArtL and the source-derived coarse offset limit claims about full-frame performance. Only eight physical scenes are independent, and results apply to this development split and frozen implementation.')


def audit():
    runtime = read('gpu_runtime')
    runs = runtime['runs']
    a = next(r for r in runs if r['stage']=='A' and r['ok'])
    write('## Execution and audit')
    write(f"Device 2 only. Total synchronized GPU-stage wall time {runtime['seconds']:.6f} s, including pilot and retries. Maximum PyTorch reserved memory {max(r['peak_reserved_MiB'] for r in runs):.0f} MiB, allocator cap 2,700 MiB. These counters exclude driver overhead. GPU-free CPU fitting and scoring are outside the GPU clock. The initial decoder attempt stopped on a CPU/GPU grid mismatch. The corrected run uses device-local grids.")
    write(f"Pilot RAFT batch 64 took {runs[0]['raft64']:.6f} s. Four direct-index tests gave maximum absolute differences {a['q_max_abs']}. For two context crops fp16 versus fp32 RGB MAE was {a['fp32_mae']:.8g}, maximum {a['fp32_max']:.8g}. Reconstruction MSE was {a['fp16_mse']:.8g} versus {a['fp32_mse']:.8g}. These checks support similar average distortion, with local numerical differences.")
    if (guard.OUT/'precision.json').exists():
        tests = read('precision')
        write('A second audit directly encodes all 256 pairs for each of four images, in batches of eight. Maximum difference against q indexing was zero across 1,024 pairs. All 39 distinct contexts per image were also rerun in fp32, retaining the same matcher precision.')
        table(['Image','RGB MAE','fp16 MSE','fp32 MSE','ZNCC fp16','ZNCC fp32','RAFT fp16','RAFT fp32'],[
              [i,num(t['mae']),num(t['fp16_mse']),num(t['fp32_mse']),*[num(t[p+'_disparity'][j]) for j in (0,1) for p in ('fp16','fp32')]] for i,t in enumerate(tests)])
    write('The Python audit hook is installed by the first import of each entry point. See results/holdout_guard_log.json for blocked attempts. All data come from the two OI manifests and the eight canonical Middlebury DEV records. No confirmation experiment was performed.')
    write('From this directory use the specified frozen_visual_py310 Python with -B. Run models.py for the pilot, run_stage_a.py for the mechanism, precision.py for the expanded numerical audit, then run_stage_bc.py for transmission and reporting. Run verify.py to check the tables, OLS fits, packet hashes, bootstrap, finite values and runtime. Runtime accounting is cumulative. Per-image and per-crop logs are local. The A table averages by split and cell. B/C crop columns ending in sse, bad and inv are sums, with corresponding counts. Empty boundary crops contribute zero count. Calibration sufficient statistics are n, sx, sy, sxx and sxy.')


def main():
    a,bc = read('stage_a_summary'),read('stage_bc_summary')
    write('# R6-P1 · Blind-2 stereo phase coherence')
    write('**KILL on DEV.** A phase preference survives real-image context, yet the training harmonic fails to predict held-out RAFT errors and the low-pass control exceeds the cap. Equal-bit coding does not establish a matched-quality communication advantage.')
    write('Gate evidence lists ZNCC first and RAFT second. Rates are 256, 512 and 1,024 total bits per pair. G8 is evaluated at each rate alongside G7.')
    verdict(a,bc)
    mechanism(a)
    methods(read('allocation'))
    outcomes(bc)
    sensitivity(a,bc)
    audit()
    (guard.ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main()
