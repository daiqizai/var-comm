import guard
import csv
import json
from statistics import mean
from guard import OUT,ROOT


def read(name):
    with (OUT/name).open() as stream:
        return list(csv.DictReader(stream)) if name.endswith('csv') else json.load(stream)


def table(header,rows):
    def line(cells):
        return '| ' + ' | '.join(str(x) for x in cells) + ' |'
    out.extend([line(header),line(['---']*len(header)),*(line(row) for row in rows),''])


def fmt(x):
    return f'{float(x):.6f}'


def interval(ab):
    return '['+', '.join(map(fmt,ab))+']'


def add(s):
    out.extend([s.strip(),''])


out = []
a = read('stage_a_summary.json')
b = read('stage_b_fsdd_smoke.json')
fits = read('stage_c_fits.json')
s = read('stage_c_summary.json')['scopes']
sweep = read('stage_c_p_sweep.csv')
verdict = read('gate_verdict.json')
pgrid = b['p']
names = {'locomotion':'Causal modes, locomotion','all6':'Causal modes, all six',
         'raw_locomotion':'Physical axes, locomotion','raw_all6':'Physical axes, all six'}
methods = ['Remote-Fresh-Only','Remote-Old-Only','Privileged-Uncompressed-Fresh',
           'Best-Fixed-Allocation','Adaptive-Lag-Coder','Classical-CondGauss-RemoteRD']
tests = [('gain_ratio',1,'Fresh / old gain','LB ≥ 2'),
         ('C_low',2,'C(.01)','UB ≤ −.05'),
         ('C_high',3,'C(.995)','LB ≥ .015'),
         ('privileged',4,'(D∞ − Dₒ) / L₀','LB ≥ .01'),
         ('rotation',5,'C(AF) − C(AO)','LB ≥ .03'),
         ('rotated_C',5,'C(AO) at .995','UB < 0 and AF LB > 0'),
         ('older_shift',6,'Classical share change','LB > 0'),
         ('vs_fixed',7,'Savings vs fixed','LB ≥ .05'),
         ('vs_classical',7,'Savings vs classical','LB ≥ −.02')]


def gates(scope,label):
    result = s[scope][label]
    rows = []
    for key,num,metric,rule in tests:
        g = 'P2-G'+str(num)
        v = result['intervals'][key]
        rows.append([g,metric,fmt(v['value']),interval(v['unadjusted']),
                     interval(v['simultaneous']),rule,result['gates'][g]])
    table(['Gate','Measure','Point','Marginal 95%','Simultaneous 95%','Rule','Gate result'],rows)


def series(scope,label,method,sensor='AF',field='normalized'):
    return [float(r[field]) for r in sweep if r['scope']==scope and r['weighting']==label
            and r['sensor']==sensor and r['method']==method]


add(f"""
# R7-P2 · Does a reliable local sensor reverse freshness priority?

**{verdict['decision']} on UCIHAR-DEV21.** Only G2 and G6 pass for locomotion. Across 21 participants, fresh had 2.073 times the isolated predictive gain of old, but the simultaneous lower bound was 1.838. At high reliability the two sign encoders nearly tied. Old's advantage was 0.000079 of target variance, far below 0.015. Uncompressed fresh beat old by 0.012884 of target variance. The Gaussian necessity result survives only with its specified geometry and assumptions.

The adaptive code saved 0.055% against the best fixed split. Its integrated distortion was 90.31% higher than the full-history classical code's. The data give no basis for a claim about every optimal real encoder.

## Primary decision

Positive C favors old. All reductions and contrasts use fractions, so 0.01 means one percent. Both rows of a compound gate must pass. G5 also requires a positive fresh-aligned contrast.
""")
gates('locomotion','participant')
add('## Immediate kill checks')
table(['Representation and sample','Windows','C(.01)','C(.995)','∞ minus old','Adaptive vs classical','Decision'],
      [[title,s[k]['windows'],*[fmt(s[k]['participant']['intervals'][v]['value'])
        for v in ('C_low','C_high','privileged','vs_classical')],verdict['scopes'][k]['decision']]
       for k,title in names.items()])
add("""
* **All six activities** — Adding sitting, standing and laying changes the small positive high-p point estimate to a small negative one. The pooled six-activity sensitivity gives no evidence of reversal. It does not establish a separate effect in each activity.
* **History** — The 25-lag classical encoder wins on integrated distortion in all four analyses. This comparison changes both history and coding strategy, so it cannot isolate the causal contribution of buffer length.
* **Physical axes** — Fresh still wins at high p on the raw control. The tiny locomotion sign change appears only with the constructed modes. The raw target and sensor construction also change, so this comparison cannot establish that quadrature alone caused it.

## Stage A · Exact Gaussian geometry

There are 32 independent stationary two-dimensional modes. Rotation by π/8 and contraction by √0.6 per step with innovation variance 0.4 preserve unit covariance. The prediction directions are separated by 4π/8. All gains below refer to one mode, with total target variance 2. A 64-cell scalar quantizer has internal edges −3.875 through 3.875 at spacing 1/8 and saturating end cells. Reconstruction uses the Gaussian mean in each cell.
""")
table(['Quantity','Value'],[[key,f'{a[key]:.12g}'] for key in
      ['a','b','cov_FO','epsilon','sign_F','sign_O','aligned_sign_F_arrived',
       'literal_exact_fresh_increment','literal_ratio','low_half_bound','high_half_bound','low_upper','high_lower']])
add("""
With aligned A the local quantization error is below 0.0041. Literal e₁ instead leaves exact fresh evidence with gain a sin²(π/8) / (1 − a cos²(π/8)) given an exact local measurement. That is 3.638 times the old sign gain in isolation. This comparison uses uncompressed fresh and an exact literal sensor. The sign-coded aligned number uses quantized local data.

For r = I(O³², M given F³²) / 32 in bits and f(x) = 1 − 2^(−2x), independence and the message budget give I(F³², M) / 32 ≤ 1 − r. Gaussian squared-error rate bounds limit missed-state gain to a f(1 − r) + 3b/4. With delivery, total gain cannot exceed 2. At p = .01 the weighted upper bound must at least match the fresh sign code. At .995 the incremental gain over local alone is at most b f(r) + (1 − p)a + p·0.0041, which must match the old sign code. Solving yields **r★(.01) < .4823 and r★(.995) > .5689** for every optimum in this model. This r measures conditional information, distinct from literal bit positions.

### Aligned sweep

Incremental gains over local alone use exact two-state weighting. The half split uses 16 signs per lag. The best sign split searches all 33 counts. The Gaussian reference optimizes a blind two-coordinate Gaussian test channel with sum rate one bit per mode, including quantized local reconstruction by 24-node Gaussian quadrature. It is an ideal mutual-information rate calculation. Only the sign codes here are literal finite packets.
""")
sw = read('stage_a_sweep.csv')
table(['p','Fresh','Old','Half','Best old bits','Gaussian','Gaussian r'],
      [[r['p'],fmt(r['sign_F']),fmt(r['sign_O']),fmt(r['half_mix']),r['old_bits'],
        fmt(r['gaussian_extra']),fmt(r['gaussian_old_conditional_rate'])] for r in sw[:7]])
add('### Angle sweep at p = .995\n\nAngles start from the prediction direction of fresh. At p = .995 old wins through 15 degrees on this grid and fresh wins from 20 degrees onward. The [complete sweep](results/stage_a_sweep.csv) covers 19 angles and seven probabilities.')
table(['Degrees','Fresh','Old','Best old bits','Gaussian','Gaussian r'],
      [[r['psi_degrees'],fmt(r['sign_F']),fmt(r['sign_O']),r['old_bits'],fmt(r['gaussian_extra']),
        fmt(r['gaussian_old_conditional_rate'])] for r in sw[6::7]])

add("""
## Stage B · Four-speaker smoke test only

Three of four held-out speakers flipped. George strongly favored fresh at both endpoints. These four speakers provide no population estimate.

All 2,000 DEV WAVs passed manifest hashes. At 8 kHz, 400-sample trailing frames advance by 160 samples. A demeaned 320-sample tail must exceed 0.01 RMS and its strongest autocorrelation at lags 25–100 must exceed 40% of zero-lag energy. The three training speakers equally determine the strongest 80–320 Hz band on a 10 Hz grid. A trailing 240-tap complex exponential with 70-sample decay gives one complex target. Real observations use lag 1 and lag 1 plus a rounded quarter period. A training-fitted projection gives a six-bit local measurement and each remote code sends one sign in this single-mode smoke test. Separate least-squares conditional means score both delivery states.
""")
table(['Held-out speaker','Frames','Hz','Old lag','C(.01)','C(.995)','Flip'],
      [[r['speaker'],r['voiced_frames'],r['hz'],r['kO'],fmt(r['contrast'][0]),
        fmt(r['contrast'][-1]),r['flip']] for r in b['rows']])

add("""
## Stage C · Design and scope

The official train split contains 7,352 overlapping 128-sample windows from 21 people at 50 Hz. The manifest fixes seven three-person evaluation groups. Each fold gives equal mass to its 18 training participants and equal mass to each window within a participant. All transformations, means, standard deviations, code choices and regressions use those training weights. No participant appears on both sides of a fold. The locomotion analysis uses walking, upstairs and downstairs. The pooled all-six analysis refits on all training activities. The choices below specify implementation details left open by the experiment description.

### Observations and local sensors

* Standardize the nine supplied signals and take eight training principal components. For each, choose the highest training spectral power in each of four bands with edges 0.7, 1.5, 2.5, 4.5 and 8 Hz. The training spectrum uses Hann windows and a 256-point FFT. The deployed FIR uses only current and earlier samples, with 48 taps and exponential decay time 10 samples. The supplied signals define the causality boundary. No claim is made about preprocessing upstream of UCI HAR.
* The last real output in each of the 32 planes gives a standardized target coordinate. Remote history uses real outputs at lags 1 through 25. F uses lag 1 (20 ms). O chooses one lag out of 10–15 by maximizing the mean added univariate R² conditional on F. The lag is frozen per fold. In each plane residualize the imaginary component against the real one and standardize. AF and AO measure projections on the respective fitted two-component lag prediction directions. Angles need not be orthogonal. The local sensor measures current state and the encoder never observes that measurement. Six-bit quantization uses 64 saturating cells over ±4 training standard deviations.
* The raw control uses four disjoint 32-sample blocks, with eight physical axes per block rotated in index order across the nine available channels. The four endpoints form a 32-value packet target. Histories reference the respective endpoints at the same lags. The local sensor takes the four axes per block with largest squared training correlations to the designated lag, each at the endpoint and one sample earlier. This is an axis-selection control, with no synthetic phase rotation. It can include direct measurements of F. The same axes may be selected for AF and AO, as happens in raw all-six. That intervention is then uninformative.
* L₀ is squared error to the training mean, averaged out of fold. Gaussian conditional means use participant-weighted ridge regression on received features, separately with and without the local code. These are calibrated linear estimates and may differ from exact nonlinear conditional expectations. Every window contributes both losses. D(p) = (1 − p)D(missed) + pD(arrived). No state sample or target error is passed to the remote encoder.

### Rate ledger
""")
table(['Link','Payload','Header','Charged per update'],[
    ['Remote','32','16','48'],['Local','32 × 6 = 192','16','208'],['Total','224','32','256']])
add("""
The ledger charges attempted delivery even on a miss. Index costs are fixed length. A pre-shared training fit and historical p determine the codebook. No per-window flag is sent to the encoder. Privileged-Uncompressed-Fresh receives all 32 exact fresh coordinates outside this budget. No free bits are deducted from a competing code.

### Encoder search

The exclusive encoders send one sign per mode. Mixed codes replace fresh signs in decreasing order of training marginal old-minus-fresh predictive energy. All 33 prefix counts get their own joint decoder fit. Best-Fixed-Allocation minimizes equal-grid training risk and Adaptive-Lag-Coder minimizes training risk separately at each p. This exhausts the 33 counts in that ordering. It gives no global guarantee over all mode subsets or arbitrary codes.

Classical-CondGauss-RemoteRD sees the full 800-coordinate buffer H. Its vector AR regression uses the training joint covariance with Y and the quantized local features A. Write S and B for covariance of H and cross-covariance with Y. Sc and Bc remove the linear projection on A. At each p the transform solves the generalized eigenproblem with numerator (1 − p)BBᵀ + p Bc Bcᵀ and denominator (1 − p)S + p Sc + .015 I. The decoder and local covariance solves use .001 diagonal loading.

The resulting 64 predictive coordinates compete for 0–6 bits each. For each width, ordinary scalar quantization competes with modulo indices unwrapped around zero on misses and around a local linear prediction on arrivals. Dynamic programming exactly maximizes the sum of per-coordinate training gains at 32 bits. The final joint linear decoder is refitted on the chosen product code. The separable objective approximates joint risk when coordinates remain dependent. This is a finite baseline with an explicit search space, without a claim of global RD optimality.

For G6 each transmitted coordinate distributes its bits over lags in proportion to squared coefficients on standardized inputs. Older means lags 2–25. The metric depends on the transform basis. It is neither a count of dedicated old packets nor the Stage A conditional information. The table also gives the share on lags 10–25 and a second diagnostic, the bit-weighted fraction of projected variance left after regressing on lag 1. The latter barely changes for locomotion. A coefficient shift alone is weak evidence of a substantive age preference.
""")
rows = []
for scope,title in names.items():
    designs = [f for f in fits if f['scope']==scope]
    for j in [0,-1]:
        codes = [f['classical'][j] for f in designs]
        rows.append([title,pgrid[j],fmt(mean(1-c['lag_mass'][0] for c in codes)),
                     fmt(mean(sum(c['lag_mass'][9:]) for c in codes)),
                     fmt(mean(c['innovation'] for c in codes)),fmt(mean(c['modulo_bits'] for c in codes))])
table(['Analysis','p','Lags 2–25','Lags 10–25','Unexplained by F','Mean modulo bits'],rows)
add("""
### Uncertainty

Compute participant mean losses first. Take ratios of weighted means. The primary weighting is 1/21 each. Window sensitivity weights each participant by their window count while retaining participant resampling. Savings are 1 minus the ratio of equal-grid mean losses. The bootstrap draws 21 people with replacement 10,000 times using seed 72026, paired across codes, p and sensors. Marginal intervals are percentile intervals. Simultaneous intervals use the 95th percentile of the maximum absolute centered deviation divided by its bootstrap standard deviation over nine components of seven gates. Each scope and weighting has its own family. The primary decision uses locomotion and equal participant weights only.

These intervals condition on fitted cross-validation models. G6 in particular repeats a training-derived allocation for three held-out people. There are seven distinct, overlapping training designs. Its nominal interval does not capture variation from refitting on new participants. No inference treats overlapping windows as independent observations.
""")

for scope,title in names.items():
    add('## '+title)
    designs = [f for f in fits if f['scope']==scope]
    table(['Fold','Evaluation IDs','Old lag','Fixed old bits','Adaptive old bits in p order'],
          [[f['fold'],', '.join(map(str,f['test'])),f['kO'],f['fixed_bits_O'],
            ', '.join(map(str,f['adaptive_bits_O']))] for f in designs])
    for label,heading in [('participant','Equal participants'),('window','Window weighting')]:
        l0 = series(scope,label,methods[0],field='L0')[0]
        add(f'### {heading} · L₀ = {fmt(l0)}\n\nEntries are D / L₀. Lower is better. The last column averages the seven probabilities.')
        rows = []
        for sensor in ['AF','AO']:
            for method in methods[:6 if sensor=='AF' else 3]:
                values = series(scope,label,method,sensor)
                rows.append([sensor,method,*map(fmt,values),fmt(mean(values))])
        table(['Sensor','Code',*pgrid,'Mean'],rows)
        if scope!='locomotion' or label!='participant':
            gates(scope,label)
        else:
            add('The primary confidence intervals appear at the top of this report.')

add("""
## Reproduction and audit

Run `bash run_all.sh` here. It selects the frozen interpreter, hides CUDA devices, sets OMP_NUM_THREADS to 8 and keeps caches local. All Python entry points first import the shared audit hook. The [guard log](results/holdout_guard_log.json) records zero blocked accesses. The log covers Python audit events. The earlier incomplete verification entry records a checker error in normalizing share weights. Correcting that denominator left the experimental data unchanged. A second CPU run reproduced all eight [scientific output hashes](results/replay.sha256) byte for byte.

The [fold records](results/stage_c_fits.json) include chosen frequencies, orientations, assignments, bit maps and all lag shares. [Participant rows](results/stage_c_per_participant.csv) retain both delivery losses. The [sweep](results/stage_c_p_sweep.csv) gives unrounded averages. The [summary](results/stage_c_summary.json) contains all intervals. The independent checker reconstructs the rate ledger, p mixtures, weighted summaries, bootstraps and decisions. A [fold-zero perturbation check](results/freeze_check.json) replaces held-out signals with noise for both locomotion representations and verifies unchanged training choices. Changing the last sample alone leaves the remote buffer identical.

**Decision remains KILL.** No evaluation participant was used to tune a replacement representation. The Gaussian proof and speech smoke test do not override a failed development gate.
""")
assert read('holdout_guard_log.json')['violations']==0
(ROOT/'REPORT.md').write_text('\n'.join(out))
guard.done = True
