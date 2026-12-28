import sys
sys.addaudithook(__import__("guard").audit)
import csv
import json
import numpy as np
from guard import OUT, ROOT, log


def load(name):
    return json.loads((OUT/(name+'.json')).read_text())


def table(name):
    with (OUT/(name+'.csv')).open() as stream:
        return list(csv.DictReader(stream))


def interval(pair):
    return f'[{100*pair[0]:.4f}, {100*pair[1]:.4f}]'


def render():
    a = load('stage_a_summary')
    b = load('stage_b_summary')
    first = load('initial_summary')
    verdict = load('gate_verdict')
    initial = load('initial_verdict')
    ci = b['contrasts']
    point = lambda key: ci[key]['point']
    integrated = b['integrated']
    fixed = integrated['Fixed']
    sweep = {(r['method'],float(r['q'])): {k:float(v) for k,v in r.items() if k!='method'}
             for r in table('stage_b_q_sweep')}
    qs = [.001,.05,.15,.25,.35,.48]
    text = []
    def say(s):
        text.append(s.strip()+'\n')
    def tab(headers,rows):
        fmt = lambda r:'| '+' | '.join(str(x) for x in r)+' |'
        text.append('\n'.join([fmt(headers),fmt(['---']*len(headers))]+[fmt(r) for r in rows])+'\n')
    def contrast(key):
        return [f"{100*point(key):.4f}",interval(ci[key]['unadjusted']),interval(ci[key]['simultaneous'])]

    say(f"""
# R7-P1 · Does packet failure dependence reverse distributed feature allocation?

**{verdict['decision']} on STEREO-R7-DEV14.** The interaction-biased branch already wins at low joint success. Across 14 held-out physical scenes the explicit optimizer spends **{100*point('share_low'):.2f}% → {100*point('share_high'):.2f}%** on interactions. A larger high-q advantage produces a significant difference-in-differences without a reversal. The fixed split equals the interaction-biased choice in every fold. Switching increases integrated loss by {-100*point('gain'):.4f}%. Both continuous disparity errors increase slightly.

The independent Gaussian necessity result survives. The stereo experiment gives no basis for a universal real-source claim or for a neural or confirmation run. No neural training, GPU use or confirmation evaluation occurred.

## Decision table

All entries are percentages. G2, G3, G5 and G6 are percentages of the corresponding no-message loss. G5 uses the signed high-minus-low change in X minus U, so a negative interval wholly below −5 passes the magnitude test. G8 reports **excess** loss over DPVQ, where lower is better. G9 requires both errors to improve. G1 uses the largest upper bound across all audited single-view fits. All comparisons use full precision.
""")
    worst = max((k for k in b['primary'] if k.startswith('raw_')),key=lambda k:ci[k]['simultaneous'][1])
    specs = [(1,'Leakage UB <20, '+worst,worst),(2,'Low X−U ≥0.5','low'),(3,'High U−X ≥5','high'),
             (4,'Low share <45','share_low'),(4,'High share >55','share_high'),(5,'Absolute DiD ≥5','did'),
             (6,'Additive DiD within ±1','add_did'),(7,'Adaptive gain ≥5','gain'),
             (8,'Excess ≤2','excess'),(9,'MSE gain ≥3','mse'),(9,'EPE gain ≥3','epe')]
    tab(['Gate','Requirement (%)','Point','95% marginal','95% simultaneous','Gate verdict'],
        [[f'P1-G{i}',label,*contrast(k),verdict[f'P1-G{i}'] if k not in ('share_high','epe') else 'see above']
         for i,label,k in specs])
    say(f"""
Each physical scene contributes its mean over valid centers and coordinates, with exact state integration and equal q weights for integrated comparisons. We take ratios of equal-scene means. No-message loss is the held-out error of the train-only 00 decoder. Raw, additive and residual L₀ are {fixed['cbase']:.8f}, {fixed['addbase']:.8f} and {fixed['resbase']:.8f}. They need not equal their training scales.

The paired bootstrap samples 14 complete scene IDs with replacement 10,000 times (NumPy seed 71027). All methods, shifts, states and q values stay together. Marginal intervals use percentiles. For simultaneous inference we divide centered replicate differences by their bootstrap standard deviations and take the 95th percentile of the largest absolute standardized deviation across the {len(b['primary'])} primary quantities (critical value {b['critical']:.6f}). Constant statistics have zero radius. Intervals are point ± critical value times bootstrap SD. The high-share interval collapses because every fold chose 30/32. These are development intervals conditional on the fitted folds, with only 14 clusters and overlapping training sets.

## Stage A · Independent Gaussian model

Each of the two independent sites observes 32 iid pairs of independent standard normals (U,X). No-message MSE per pair is 1+2w = 1.04. Set w = 0.02. Marginals stay at 1/2 and the Bernoulli correlation coefficient is 4q−1. Uniform thresholds are 0, ±0.5, ±1 and ±1.5 with unbounded outer cells. For each interval [a,b], p = Φ(b)−Φ(a) and m = φ(a)−φ(b). The explained variance is g = Σ m²/p. Lloyd–Max iterates centroid midpoints.
""")
    tab(['Quantity','Computed'],[[label,f'{v:.9f}'] for label,v in [
        ('Uniform g',a['uniform_gain']),('Lloyd–Max g',a['lloyd_gains'][3]),
        ('D_U = 1.04−wg',a['DU']),('D_X(.48) = 1.04−.48g²',a['DX']),
        ('Pure crossing w/g',a['q_star']),('DiD = −.479g²',a['DiD']),
        ('Lloyd–Max D_X(.48)',a['lloyd_DX']),('2 X bits + 1 U bit at .020785',a['scalar'][-1]['D_by_X_bits'][2])]])
    say(f"""
### Asymmetric finite-block converse

Let rᵢ = I(Xᵢ³², Mᵢ)/32 in bits, with I denoting mutual information between the two arguments. Independence of U and X and the 96-bit cap imply I(Uᵢ³², Mᵢ)/32 ≤ 3−rᵢ by the chain rule. Gaussian squared-error rate distortion bounds average posterior-mean variance by f(r)=1−4⁻ʳ. Let aᵢⱼ be the variance explained for Xᵢⱼ. Independence across sites makes the product conditional mean factor on double receipt and makes a single receipt useless for the product. Thus the interaction gain is q times the coordinate average of a₁ⱼa₂ⱼ. Each product is bounded by either factor. This requires no equal allocation assumption.

If r₁ ≥ 1.5 at .001, gain ≤ .01 f(1.5) + max over r₂ of [.01 f(3−r₂)+.001 f(r₂)] = {a['low_bound']:.9f}, below feasible unary gain {a['low_feasible']:.9f}. Swapping sites gives the same contradiction. If either rate ≤ 1.5 at .48, gain ≤ .02+.48 f(1.5) = .44, below feasible interaction gain {a['high_feasible']:.9f}. Every optimum crosses the majority threshold at both sites for independent sources. This proof does not quantify a 1.5-bit change.

### Sharp asymptotic benchmark

For each coordinate use 2ab ≤ a²+b², the scalar Gaussian information bound and concavification. Independence across coordinates bounds the sum of marginal information by the block information. Jensen then symmetrizes the rates and bounds the gain by max over 0≤r≤3 of .02 f(3−r)+q cav[f(r)²]. Aligned time sharing between zero and the tangent point for X and independent Gaussian RD coding for U attain this asymptotically. The line from zero meets f² at r = y/ln(4) = {a['envelope']['knot']:.8f}, where exp(y)=1+2y for positive y. Above it use f². Setting the derivative to zero at 1.5 gives majority q = .02/[2 f(1.5)] = {a['envelope']['majority']:.8f}. Finite scalar columns use Lloyd–Max with 3−k unary bits and k interaction bits.
""")
    tab(['q','Asymptotic r','Asymptotic D','D k=0','D k=1','D k=2','D k=3'],
        [[x['q'],f"{x['r']:.6f}",f"{x['D']:.7f}",*[f'{v:.7f}' for v in y['D_by_X_bits']]]
         for x,y in zip(a['envelope']['sweep'],a['scalar'])])
    say(f"""
### Correlated Gaussian phase boundary

Write Y = ρX + √(1−ρ²)Z with Z independent. For T=XY, E[T]=ρ, E[T²]=1+2ρ² and E[T given X]=ρX². Thus Var(T)=1+ρ² and the explained variance is 2ρ². **R² = 2ρ²/(1+ρ²)** reaches 20% exactly at ρ=1/3. At .333 it is 19.9640%. Direct quadrature integrates the squared centered conditional mean independently of the formula.

For the same three-bit uniform encoder let A = Var(E[T given one bin]) and B = Var(E[T given both bins]). For each bin rectangle compute probability p and unnormalized product moment m by integrating over x. With conditional Y mean ρx and SD s, the truncated first moment on the Y bin is ρx ΔΦ + s(φ(lower)−φ(upper)), using standardized endpoints. Multiply by x and integrate against φ(x). Summing m²/p then subtracting ρ² yields B. Collapse columns before summation for A. With raw product units D₀ = 1+ρ²+2w and the interaction gain is A+q(B−2A). The pure crossing is **q* = (wg−A)/(B−2A)**, or replace wg by wg(1+ρ²) for unit-variance products. At zero slope compare A directly to the unary gain. Roots outside [0,.5] are extrapolations.

At q=.001 the low-q unary win disappears at **ρ={a['raw_low']:.8f}** (unit scale {a['unit_low']:.8f}). The pure crossing leaves the physical q domain at {a['raw_zero']:.8f} (unit scale {a['unit_zero']:.8f}). B−2A changes sign near {a['redundancy_boundary']:.8f}. Even below 20% leakage the unary win can disappear. These boundaries apply to the specified encoders. A necessity converse for general correlated inputs remains open.
""")
    phase = table('stage_a_rho_phase_diagram')
    tab(['ρ','R² analytic','R² quadrature','A','B','q* raw','q* unit','Winner over feasible q'],
        [[f"{float(r['rho']):.6f}",*[f'{float(r[k]):.7f}' for k in ('R2','integrated','single_gain','joint_gain','q_star_raw','q_star_unit')],
          'U then X' if r['raw_regime']=='U_to_X' else 'X throughout'] for r in phase if float(r['rho']) in (0,.1,.11,.2,1/3,.4,.6,.75,.9)])
    say("""
A separate finite scalar search checks all 16 ordered pairs of Lloyd–Max X bit counts from 0 to 3 with complementary unary rates. For splits i,j the gain line is .01(g₃₋ᵢ+g₃₋ⱼ)+(.5−q)(Aᵢ+Aⱼ)+qBᵢⱼ. Intersecting all pairwise half-spaces gives the winning intervals below, including ties at boundaries. Symmetry reduces the search to ten unordered pairs.
""")
    tab(['ρ','Winning X bits per terminal over q'],[[r['rho'],' → '.join(
        f"{x['bits']} on [{x['start']:.7f}, {x['end']:.7f}]" for x in r['intervals'])] for r in a['mixed_phase']])
    say(f"""
## Stage B · Design and accounting

The registered manifest SHA-256 is `9f2c67626ce322e7d8673317f8b152db29994e6f96a319ee92455e6ddd1f42cf`. Both images per canonical pair matched their hashes. Each of eight 2014-Q scenes and six 2006-Third families serves as test exactly once. The 2014 inclusion rule is finite positive disparity and mask0nocc=255. The 2006 manifest has no mask. Its visibility proxy divides disp1 by 3, rejects nonpositive and out-of-frame projections, and retains points within 1/3 pixel of the maximum disparity at the rounded right projection. It cannot identify all occlusions. The lattice is independent of visibility. Labels and visibility filter scoring examples and training samples only. A transmitter receives no disparity, mask or candidate choice from the other view.

For each fold, take the median across training scenes of their 99th percentile valid disparities, divide by seven, round up and impose a minimum of eight. The resulting integer step h fixes δ=0,h,…,7h. The public lattice has strides 8 vertically and 7h+8 horizontally. Every attempt uses one interior 8×8 left patch and eight non-overlapping 8×8 right alternatives. The held-out set includes all {sum(v['n_test'] for v in b['folds'].values())} valid centers across folds, including disparities beyond the grid. Training samples at most 240 centers per scene without replacement, with every fourth shuffled sample reserved for allocation validation. Fitting, validation and refitting all stay within the 13 outer training scenes. The step can differ by fold, never by q.

The 32 unary targets at each site concatenate 4×4 means of luminance and red minus blue at zero offset. Average signed vertical and horizontal luminance gradients over 2×2 cells and divide the resulting 32-vector by its norm plus .015. C has eight inner products of left and shifted right descriptors. Standardize each unary and target coordinate from fit examples. D = MSE(C) + w [MSE(U₁)+MSE(U₂)], with equal coordinate means within each term. Primary w=.02. Continuous disparity uses the unstandardized reconstructed costs, softmax temperature .08, and the expectation of δ. EPE is absolute pixel error and MSE is in pixels squared. This is a coarse matching proxy. Jadeplant has 69.34% of centers beyond the fitted range. Extrapolation is impossible with this decoder.
""")
    tab(['Held scene','Fit','Validation','Scored','Step px','Beyond grid %','Candidate pairs'],
        [[s,v['n_fit'],v['n_validation'],v['n_test'],v['step'],f"{100*v['beyond_grid']:.2f}",v['pairs_searched']] for s,v in b['folds'].items()])
    say("""
### Codecs

- Local PCA scores come from the 32 unary or 32/256 interaction inputs. Each explicit packet concatenates k leading interaction scores and 32−k leading unary scores, with independently fitted eight-level Lloyd quantizers. Enumerate k=0,…,32 jointly at both sites. Minimize training-validation risk averaged over the six regimes for Best-Fixed and, separately, for C_U (k≤14) and C_X (k≥18). Those branch choices remain fixed across q for the DiD. Adaptive minimizes the same score separately at each q. The result is optimal within this finite explicit grid.
- Classical-CorrAware-DPVQ starts from the adaptive pair and joint alternative seeds. Offline it alternates the terminal being updated and refits all four state decoders per candidate, using q-weighted validation risk. Candidate codebooks include PCA scalars, paired two-dimensional Lloyd VQ, 7/5-bit tilted VQ, and scalar or paired VQ of polynomial canonical scores. These use a whitened local linear/squared PCA expansion projected along singular vectors of the training cross-moment with the target and whitened opposite-view PCs. Offline paired fitting is shared. Online lookup uses local scores alone. Search uses joint seeds every four coordinates, asymmetric local changes and coarse restarts, stopping on stability or three sweeps. This optimizes over trained codebook banks and allocations. Continuous global codebook optimality is unproved.
- State conditional means are estimated by ridge regression (standardized inputs, penalty .032) on recovered coordinates and their squares. The 11 fit also sees dot products of locally reconstructed interaction features. The 00 estimate is the training mean. Final decoders use the combined fitting and validation examples. These are regression estimates with finite model capacity. Given a delivery state, source-independent erasures cancel from the posterior. Receiver-only refitting the fixed messages with normalized state weights reproduces every fixed risk. No side information enters the decoder.
- Each packet round-trips through 14 bytes. A 16-bit sequence header and 96 payload bits go out per terminal, including for erased packets. Scalar uses 32×3, paired uses 16×6 and tilted uses 8×7+8×5. Both attempted links therefore cost **224 bits** at every q. Same fixed link energy per bit is assumed. There is no feedback, retransmission or inter-camera exchange. Regime and codebooks are shared offline. A charged variant encodes one of six q indices in three bits per packet, leaving 29×3+3×2=93 feature bits. Bit counts are exact. The study has no physical energy measurement.
- All outcomes are evaluated exactly with weights (q,.5−q,.5−q,q) in order 11,10,01,00. Losses come from these four states even for extremely rare events. The sole channel intervention changes q. Both success marginals are .5.

## Single-view audit and control targets

Leakage R² is 1 minus the equal-scene mean squared error divided by the equal-scene variance, centering each target coordinate across held-out predictions' ground truths. Negative scores are retained. The initial probes use the local descriptors, grayscale pixels, color moments and gradient norms. They fit linear ridge, degree-two ridge on 20 local principal components with the original features and gradient variances, and separate 72-tree random forests (minimum leaf 6, square-root feature subsampling). Only outer training scenes supply fitted predictors.
""")
    best = max((k for k in b['primary'] if k.startswith('raw_')),key=point)
    ub = max(v['simultaneous'][1] for k,v in first['contrasts'].items() if k.startswith('raw_'))
    say(f"""
**Audit expansion after the first run.** The original six probes gave a largest upper endpoint of {100*ub:.4f}% (G1 {initial['P1-G1']}, overall {initial['decision']}, 16 contrasts). Inspection showed stronger single-view prediction by a deployed 01 decoder. For a conservative decision I added both single-packet sides of Fixed and DPVQ at every distinct regime plus a quadratic ridge on within-view shift autocorrelations, squared PCs, squared gradients and gradients. This expanded family was chosen after inspecting DEV. The original summaries remain in `initial_summary.json` and `initial_verdict.json`. The repeated run reproduced the per-scene, allocation and q-sweep CSVs byte for byte. The expanded correction changes only G1. Both analyses reject advancement. No held-out labels were used to fit fold parameters.

The strongest point is {best} at **{100*point(best):.4f}%**. The largest upper endpoint is **{100*ci[worst]['simultaneous'][1]:.4f}%**. We cannot certify leakage below 20%. No measured point exceeds 20%, and the test cannot establish that leakage caused the failure. DP0 through DP5 follow the q sweep in increasing order. The second table reports secondary residual probes with marginal intervals only.
""")
    tab(['Raw probe','R² %','95% marginal','95% simultaneous'],[[k[4:],*contrast(k)] for k in b['primary'] if k.startswith('raw_')])
    say("""
For the residual diagnostic, subtract each camera's fit-only polynomial conditional prediction from centered C, add back its zero training mean and restandardize. The predictors are approximations. Correlated predictors may remove shared signal twice and in-sample residual variance can be optimistic. The observed residual no-message error reflects this shift. Reoptimize the explicit splits for the residual target. The additive diagnostic uses eight whitened local PC scores per camera, projects the right scores off the left on training data, whitens the remainder and sums both terms divided by √2. This is a target-side linear operation. It gives identity fit covariance and vanishing cross-covariance, without ensuring nonlinear independence or test decorrelation. The same C_U and C_X packets feed additive decoders.
""")
    tab(['Secondary contrast','Estimate %','95% marginal'],[[k,f'{100*point(k):.4f}',interval(v['unadjusted'])]
        for k,v in ci.items() if k.startswith('res_') or k in ('metadata_gain','rx_gain')])
    say(f"""
Residualization shifts the low-q gap to {100*point('res_low'):.4f}% of residual L₀. The optimized low-q share stays above 45%. The additive DiD point lies within tolerance but its simultaneous upper endpoint exceeds 1%. Equivalence fails.

## Six-point sweep

All losses are equal-scene means. Cost is interaction MSE alone. Total includes both unary terms at .02. Columns labeled U and X use the respective biased allocations.
""")
    def lines(keys):
        return [[f'{q:.3f}',*[f'{sweep[m,q][k]:.7f}' for m,k in keys]] for q in qs]
    tab(['q','U total','X total','Fixed','Receiver','Adaptive','DPVQ','Charged','Adaptive X fraction'],
        lines([(m,'closs') for m in ('CU','CX','Fixed','Receiver','Adaptive','DPVQ','Charged')]+[('Adaptive','share')]))
    say('### Why the low-q sign fails')
    decomposition = []
    for q in (qs[0],qs[-1]):
        def delta(key):
            return sweep['CX',q][key]-sweep['CU',q][key]
        decomposition.append([q,f"{delta('c'):.8f}",f"{.02*delta('u'):.8f}",f"{delta('closs'):.8f}"])
    tab(['q','X−U cost','X−U weighted unary','Total X−U'],decomposition)
    say("""
At .001 the single-receipt states carry 99.8% probability. Even here, the interaction branch saves more cost-volume error than it adds in weighted unary error. Every adaptive fold chooses at least 26 interaction coordinates out of 32 at this endpoint. The two branches share input imagery and may encode overlapping information. Bit shares measure explicit assignments, without identifying the mutual information of independent latent variables.

### Cost and target controls
""")
    tab(['q','Fixed cost','Adaptive cost','U additive','X additive','U residual','X residual','Fixed residual','Adaptive residual'],
        lines([('Fixed','c'),('Adaptive','c'),('CU','addloss'),('CX','addloss')]+[(m,'resloss') for m in ('ResCU','ResCX','ResFixed','ResAdaptive')]))
    tab(['q','Fixed EPE','Adaptive EPE','DPVQ EPE','Fixed MSE','Adaptive MSE','DPVQ MSE'],
        lines([(m,k) for k in ('epe','mse') for m in ('Fixed','Adaptive','DPVQ')]))
    say('### Integrated raw task')
    tab(['Method','Total','Cost','Sum unary','EPE','MSE','X fraction'],
        [[m,*[f"{integrated[m][k]:.7f}" for k in ('closs','c','u','epe','mse','share')]]
         for m in ('CU','CX','Fixed','Receiver','Adaptive','DPVQ','Charged')])
    say(f"""
No-message EPE and MSE are {fixed['epe0']:.6f} and {fixed['mse0']:.6f}. Even the fixed codec increases MSE over no message in this implementation. The classical codec wins integrated task loss by a small amount. Adaptive excess is {100*point('excess'):.4f}% relative to DPVQ and remains within 2% at the simultaneous upper endpoint. Receiver-only gain is exactly zero. There is no positive adaptive gain to explain. Neither disparity metric reaches 3%.

### Unary weight sensitivity

Each split has loss C + wU for fixed q. Training score and test risk are affine in q for each fixed split. The allocation CSV records training endpoint coefficients and all four test states, so the full piecewise choice can be reconstructed at any w. Re-minimizing training risk at each listed weight gives the following. At w=.5 the two unit-scale unary terms together match the interaction term on the fit set. Weight choice never uses test risk.
""")
    tab(['w','Fixed','Adaptive','Gain %','Low share %','High share %'],
        [[r['w'],f"{r['fixed']:.8f}",f"{r['adaptive']:.8f}",*[f'{100*r[k]:.5f}' for k in ('gain','low','high')]] for r in b['weight_sensitivity']])
    say("""
## Reproduction and limitations

Run from this directory with the pinned CPU interpreter via the launcher.

```bash
./cpu.sh run_stage_a.py
./cpu.sh run_stage_b.py
./cpu.sh verify.py
./cpu.sh report.py
```

The verifier independently reconstructs all 32 contrasts and verdicts from the scene, allocation and leakage CSVs. It checks the 224-bit ledger, finite values, registered DEV file list and Python audit log. The audit recorded zero violations and exactly 50 distinct allowed dataset files. Audit hooks report Python-observed access. They cannot attest to unrelated processes. All model and statistical results are development-only. Quoted thresholds and design originate in the R7 experiment plan and adversarial review. Descriptor choice, grid rule, model classes, split discretization, stricter leakage audit and bootstrap implementation are operational choices. They limit generalization beyond this test.
""")
    (ROOT/'REPORT.md').write_text('\n'.join(text))
    log('report')


if __name__=='__main__':
    render()
