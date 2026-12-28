# R9-P2 · Blind-4 | Does equal evidence reverse the diffusion order effect?

**KILL.** The calibrated coupled flow favored the early positive pulse at both primary amplitudes.
The positive-decision contrast increased from **+7.29 to +47.47 percentage points**.
Of 16,384 paired DEV sources, 1,194 favored the early pulse at 0.5 and 7,777 did so at 3.
None favored the late pulse at either amplitude. Across the entire seven-point grid,
even the smallest continuous final log-odds difference was positive (+0.779).
The observed reversal count was **0/16,384**.

The nonseparable interaction passed its own gate. Relative to adding isolated effects, joint pulses reduced
the primacy contrast by 2.09 pp at 0.5 and 7.56 pp at 3. That additional suppression at 3 was too small
to turn primacy into recency. The conjunction required all eight gates.

## Registered decision

Intervals are simultaneous 95% bands. D, J and differences of rates use percentage points (pp).
W is a percentage. PM means early positive then late negative. MP reverses the signs.
Every order contrast subtracts MP from PM.

| Gate | Requirement | Estimate [CI] or check | Verdict |
| --- | --- | --- | --- |
| B4.1 | D(0.5), lower ≥ +3 pp | 7.288 [6.469, 8.106] | PASS |
| B4.2 | D(3), upper ≤ −3 pp | 47.467 [45.903, 49.031] | FAIL |
| B4.3 | W, lower ≥ 2% | 0.000 [0.000, 0.000] | FAIL |
| B4.4 | J(0.5) − J(3), lower ≥ +4 pp | 5.469 [4.515, 6.423] | PASS |
| B4.5 | FNR change at 3, CI disjoint from [−5, +5] pp | -70.226 [-74.728, -65.723] | PASS |
| B4.6 | 1D calibrated control, zero direction reversals | 0, analytic and numerical | PASS |
| B4.7 | Bayesian order changes, exactly zero | 0/16,384 at every d | PASS |
| B4.8 | Both primary convergence CIs within ±0.5 pp | 0.000 [0.000, 0.000] at both | PASS |

At 3, early-positive ordering reduced rare misses by 70.23 pp but increased common false alarms
by 44.94 pp. Balanced error fell by 12.64 pp while mean Brier loss increased by 0.3285.
The two metrics weight the common class differently. A large factual consequence can occur without recency.

## Stage A · Counterexamples

| Response | d = 0.5 | d = 3 | Interpretation |
| --- | ---: | ---: | --- |
| $2\tanh(d)-d$ | +0.424234 | −1.009890 | Positive crossing at 1.915008048 |
| $0.25\tanh(2d)-0.75\tanh(d/4)$ | +0.097134 | −0.226365 | Each subpopulation has a fixed direction under a linear logit followed by a bounded readout. Saturation changes their relative contributions. |
| $0.8\tanh(d)-0.5d$ | +0.119694 | −0.703956 | The first map has derivative at most 0.8. A contraction suffices for a crossing. |

### Exact 1D control

For $F=\pm1$ with positive prior 0.1, the noisy mixture has
$C_s(x)=0.9\Phi((x+1)/s)+0.1\Phi((x-1)/s)$ and
$T_{a\to b}=C_b^{-1}\circ C_a$. Starting at the final decision boundary
$x_* = 0.2^2\log(9)/2$, undo the three transports and both impulses in reverse order.
The initial upper-tail mass above the resulting point gives the positive-decision probability.
Independent forward midpoint shooting starts at 1.5, splits at 1 and 0.4, and ends at 0.2.
The table reports population PM minus MP as fractions. The JSON also includes the 128-step check.

| d | Raw exact | Raw 64 | Raw 1024 | Calibrated exact | Cal. 64 | Cal. 1024 |
| --- | --- | --- | --- | --- | --- | --- |
| 0.25 | +0.044472 | +0.044410 | +0.044471 | +0.029273 | +0.029257 | +0.029273 |
| 0.5 | +0.066516 | +0.066504 | +0.066516 | +0.058981 | +0.058949 | +0.058981 |
| 1.0 | -0.025208 | -0.025190 | -0.025208 | +0.121310 | +0.121245 | +0.121310 |
| 2.0 | -0.567620 | -0.567587 | -0.567620 | +0.265436 | +0.265319 | +0.265435 |
| 3.0 | -0.950899 | -0.950889 | -0.950899 | +0.436723 | +0.436597 | +0.436723 |

Let $b=-\log 9$ and $\ell=b+2x/s^2$. The posterior mean is $\tanh(\ell/2)$.
Substituting $dx/ds=(x-\tanh(\ell/2))/s$ gives

$$\frac{d\ell}{ds}=-\frac{\ell-b}{s}-\frac{2\tanh(\ell/2)}{s^3},\qquad
\partial_\ell\frac{d\ell}{ds}=-\frac1s-\frac{\mathrm{sech}^2(\ell/2)}{s^3}.$$

For decreasing $s$, the early-to-late flow expands every positive log-odds gap by at least
$1/0.4=2.5$. Calibrated kicks $\Delta x=\pm s^2d/2$ open a $2d$ gap, then subtract $2d$
after expansion, leaving at least $3d>0$. Final scalar transport preserves strict order.
The maps are increasing and onto, and the initial density is positive everywhere.
The distinct thresholds therefore enclose positive probability for every finite $d>0$.
Raw equal displacements deliver 6.25 times as much instantaneous evidence late as early.
Their sign change shows the sensitivity to units.

## Stage B · Coupled flow

Independent $P(F=+1)=0.1$ and $P(H=+1)=0.5$ generate
$X_0=(F(1+cH),H)$ with $c=0.6$ or $0$. Each starting state adds $1.5Z$ with standard Gaussian
$Z$ in two dimensions. The same F, H and Z are reused across conditions.
For each centroid $\mu_{fh}$ compute weights proportional to
$p_fp_h\exp(-\|x-\mu_{fh}\|^2/(2s^2))$. Their normalized mean $m$ yields the score
$(m-x)/s^2$ and drift $(x-m)/s$. The implementation factors the four weights by H for the mean
and by F for the log-odds.

At fixed second coordinate the log-odds derivative is the difference in conditional first-coordinate
means given positive and negative F, divided by $s^2$. It lies in $[2(1-c),2(1+c)]/s^2$.
Every calibrated nonzero pulse uses 47 bisections with a checked monotone bracket.
The decision is $\mathbf 1[\ell_{0.2}>0]$. For each source, subtract the two order decisions to get $\Delta$.
Then $D=E\Delta$ and $W=P(\Delta(0.5)=1,\Delta(3)=-1)$.
The separable comparison thresholds $L(a,0)+L(0,b)-L(0,0)$ separately for each sign order
and each source, retaining arbitrary isolated nonlinear responses. $J=D-D_{\rm sep}$ measures
the discrepancy on the decision scale.

### Decision contrasts and convergence

All columns except d use pp. The last column is the paired change when doubling integration steps.

#### Coupled, calibrated

| d | D [CI] | D sep | J [CI] | D128 | 128 − 64 [CI] |
| --- | --- | --- | --- | --- | --- |
| 0.25 | 3.558 [2.982, 4.135] | 4.401 | -0.842 [-1.127, -0.558] | 3.558 | 0.000 [0.000, 0.000] |
| 0.5 | 7.288 [6.469, 8.106] | 9.381 | -2.094 [-2.541, -1.646] | 7.288 | 0.000 [0.000, 0.000] |
| 1.0 | 14.728 [13.607, 15.848] | 19.727 | -4.999 [-5.674, -4.323] | 14.722 | -0.006 [-0.030, 0.018] |
| 1.5 | 22.607 [21.291, 23.924] | 30.121 | -7.513 [-8.337, -6.690] | 22.620 | 0.012 [-0.022, 0.047] |
| 2.0 | 31.018 [29.570, 32.466] | 40.289 | -9.271 [-10.181, -8.362] | 31.030 | 0.012 [-0.022, 0.047] |
| 3.0 | 47.467 [45.903, 49.031] | 55.029 | -7.562 [-8.386, -6.738] | 47.467 | 0.000 [0.000, 0.000] |
| 4.0 | 61.292 [59.769, 62.814] | 65.204 | -3.912 [-4.521, -3.304] | 61.292 | 0.000 [0.000, 0.000] |

#### Coupled, raw

| d | D [CI] | D sep | J [CI] | D128 | 128 − 64 [CI] |
| --- | --- | --- | --- | --- | --- |
| 0.25 | -1.965 [-2.625, -1.306] | -4.791 | 2.826 [2.268, 3.384] | -1.959 | 0.006 [-0.018, 0.031] |
| 0.5 | -4.608 [-5.572, -3.645] | -11.322 | 6.714 [5.871, 7.557] | -4.608 | 0.000 [0.000, 0.000] |
| 1.0 | -12.378 [-13.773, -10.983] | -23.077 | 10.699 [9.502, 11.897] | -12.378 | 0.000 [0.000, 0.000] |
| 1.5 | -23.730 [-25.122, -22.339] | -30.573 | 6.842 [5.636, 8.048] | -23.730 | 0.000 [0.000, 0.000] |
| 2.0 | -36.499 [-38.012, -34.986] | -37.354 | 0.854 [-1.309, 3.018] | -36.493 | 0.006 [-0.018, 0.030] |
| 3.0 | -73.950 [-75.322, -72.579] | -24.701 | -49.249 [-51.741, -46.758] | -73.938 | 0.012 [-0.022, 0.047] |
| 4.0 | -97.559 [-98.040, -97.078] | -37.311 | -60.248 [-61.909, -58.587] | -97.552 | 0.006 [-0.018, 0.030] |

#### Decoupled, calibrated

| d | D [CI] | D sep | J [CI] | D128 | 128 − 64 [CI] |
| --- | --- | --- | --- | --- | --- |
| 0.25 | 2.911 [2.384, 3.438] | 2.966 | -0.055 [-0.181, 0.071] | 2.911 | 0.000 [0.000, 0.000] |
| 0.5 | 5.872 [5.136, 6.607] | 6.024 | -0.153 [-0.326, 0.021] | 5.872 | 0.000 [0.000, 0.000] |
| 1.0 | 12.360 [11.327, 13.393] | 12.653 | -0.293 [-0.542, -0.043] | 12.378 | 0.018 [-0.024, 0.061] |
| 1.5 | 19.275 [18.027, 20.523] | 19.714 | -0.439 [-0.761, -0.118] | 19.281 | 0.006 [-0.018, 0.030] |
| 2.0 | 26.611 [25.223, 28.000] | 27.374 | -0.763 [-1.164, -0.362] | 26.611 | 0.000 [0.000, 0.000] |
| 3.0 | 43.866 [42.320, 45.412] | 44.983 | -1.117 [-1.638, -0.596] | 43.872 | 0.006 [-0.018, 0.030] |
| 4.0 | 61.682 [60.169, 63.195] | 63.440 | -1.758 [-2.376, -1.140] | 61.694 | 0.012 [-0.022, 0.047] |

#### Decoupled, raw

| d | D [CI] | D sep | J [CI] | D128 | 128 − 64 [CI] |
| --- | --- | --- | --- | --- | --- |
| 0.25 | 4.358 [3.718, 4.997] | 4.340 | 0.018 [-0.567, 0.604] | 4.364 | 0.006 [-0.019, 0.031] |
| 0.5 | 6.580 [5.804, 7.355] | 6.372 | 0.208 [-0.899, 1.314] | 6.580 | 0.000 [0.000, 0.000] |
| 1.0 | -2.594 [-3.091, -2.097] | -10.699 | 8.105 [6.937, 9.274] | -2.594 | 0.000 [0.000, 0.000] |
| 1.5 | -27.277 [-28.673, -25.881] | -41.632 | 14.355 [11.793, 16.918] | -27.277 | 0.000 [0.000, 0.000] |
| 2.0 | -56.958 [-58.497, -55.419] | -63.342 | 6.384 [3.668, 9.101] | -56.958 | 0.000 [0.000, 0.000] |
| 3.0 | -95.233 [-95.895, -94.571] | -100.000 | 4.767 [4.105, 5.429] | -95.233 | 0.000 [0.000, 0.000] |
| 4.0 | -99.890 [-99.994, -99.786] | -100.000 | 0.110 [0.006, 0.214] | -99.890 | 0.000 [0.000, 0.000] |

### Within-source reversals and interaction

| Condition | Reversals | W (%) [CI] | J gap (pp) [CI] |
| --- | --- | --- | --- |
| Coupled, calibrated | 0 | 0.000 [0.000, 0.000] | 5.469 [4.515, 6.423] |
| Coupled, raw | 417 | 2.545 [2.050, 3.041] | 55.963 [53.251, 58.675] |
| Decoupled, calibrated | 0 | 0.000 [0.000, 0.000] | 0.964 [0.421, 1.508] |
| Decoupled, raw | 1078 | 6.580 [5.804, 7.355] | -4.559 [-5.846, -3.273] |

Raw coupled D is negative throughout, even though 417 individual sources switch from primacy to recency.
In the decoupled flow, raw D crosses between 0.5 and 1, consistent with Stage A.
Calibration removes all observed within-source switches in both models.
Nuisance coupling increases the observed calibrated interaction gap from 0.96 to 5.47 pp.
It changes the response magnitude without overcoming the early evidence advantage on this grid.
The 1D proof does not establish a universal 2D theorem.

### Delivered evidence and continuous responses

The first two numeric columns are mean absolute instantaneous log-odds changes for raw coupled
pulses, averaging the two early sign choices and the four nonzero late paths. Calibrated values
equal d at both windows. Subsequent columns are coupled mean PM minus MP contrasts in final
posterior probability, Brier loss against the true positive indicator and final log-odds, in natural units.

| d | Raw early | Raw late | Cal. prob. | Cal. Brier | Cal. log-odds | Raw prob. | Raw Brier | Raw log-odds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.25 | 0.418 | 2.305 | 0.035 | 0.021 | 4.939 | -0.020 | -0.013 | 0.696 |
| 0.5 | 0.836 | 4.632 | 0.073 | 0.041 | 9.686 | -0.047 | -0.030 | 1.107 |
| 1.0 | 1.676 | 9.437 | 0.147 | 0.085 | 19.617 | -0.125 | -0.087 | -0.183 |
| 1.5 | 2.525 | 14.556 | 0.227 | 0.138 | 30.804 | -0.238 | -0.174 | -11.775 |
| 2.0 | 3.387 | 20.071 | 0.311 | 0.198 | 43.105 | -0.365 | -0.263 | -32.825 |
| 3.0 | 5.156 | 32.078 | 0.475 | 0.328 | 72.900 | -0.740 | -0.558 | -95.613 |
| 4.0 | 6.990 | 44.875 | 0.613 | 0.448 | 107.945 | -0.976 | -0.776 | -154.303 |

### Factual error rates

Values in each cell give PM / MP in percent. FNR conditions on 1,639 rare sources and FPR on
14,745 common sources. Balanced error is their unweighted mean. All rate and difference
intervals, including the refined integration, are in [the interval table](results/stage_b_intervals.csv).

| d | Coupled, calibrated FNR | Coupled, calibrated FPR | Coupled, calibrated BE | Coupled, raw FNR | Coupled, raw FPR | Coupled, raw BE |
| --- | --- | --- | --- | --- | --- | --- |
| 0.25 | 55.827 / 62.050 | 8.538 / 5.276 | 32.183 / 33.663 | 58.938 / 57.230 | 6.260 / 8.254 | 32.599 / 32.742 |
| 0.5 | 51.617 / 65.833 | 10.831 / 4.313 | 31.224 / 35.073 | 58.328 / 53.203 | 6.606 / 11.156 | 32.467 / 32.180 |
| 1.0 | 42.343 / 70.714 | 16.189 / 2.977 | 29.266 / 36.846 | 55.461 / 41.550 | 8.091 / 20.298 | 31.776 / 30.924 |
| 1.5 | 33.069 / 73.948 | 22.753 / 2.177 | 27.911 / 38.062 | 57.474 / 29.286 | 6.843 / 30.078 | 32.159 / 29.682 |
| 2.0 | 24.649 / 77.303 | 30.322 / 1.709 | 27.486 / 39.506 | 68.334 / 19.097 | 3.432 / 38.515 | 35.883 / 28.806 |
| 3.0 | 12.630 / 82.855 | 45.975 / 1.038 | 29.302 / 41.947 | 91.153 / 3.112 | 0.292 / 72.675 | 45.722 / 37.894 |
| 4.0 | 6.528 / 87.431 | 59.654 / 0.543 | 33.091 / 43.987 | 99.390 / 0.122 | 0.000 / 97.369 | 49.695 / 48.745 |

| d | Decoupled, calibrated FNR | Decoupled, calibrated FPR | Decoupled, calibrated BE | Decoupled, raw FNR | Decoupled, raw FPR | Decoupled, raw BE |
| --- | --- | --- | --- | --- | --- | --- |
| 0.25 | 54.545 / 61.867 | 7.860 / 5.439 | 31.203 / 33.653 | 52.227 / 63.453 | 8.606 / 5.012 | 30.417 / 34.233 |
| 0.5 | 50.946 / 65.162 | 9.332 / 4.388 | 30.139 / 34.775 | 47.956 / 63.819 | 10.417 / 4.869 | 29.187 / 34.344 |
| 1.0 | 42.526 / 71.690 | 13.442 / 2.950 | 27.984 / 37.320 | 52.715 / 47.041 | 8.505 / 10.756 | 30.610 / 28.899 |
| 1.5 | 35.326 / 77.730 | 18.650 / 1.946 | 26.988 / 39.838 | 70.775 / 23.368 | 3.160 / 28.199 | 36.968 / 25.784 |
| 2.0 | 26.907 / 82.367 | 24.693 / 1.289 | 25.800 / 41.828 | 86.455 / 6.955 | 0.868 / 55.320 | 43.662 / 31.138 |
| 3.0 | 14.521 / 90.604 | 40.739 / 0.454 | 27.630 / 45.529 | 99.207 / 0.244 | 0.007 / 94.825 | 49.607 / 47.535 |
| 4.0 | 5.735 / 95.119 | 58.711 / 0.109 | 32.223 / 47.614 | 100.000 / 0.000 | 0.000 / 99.878 | 50.000 / 49.939 |

### Linear and Bayesian references

For each window regress final log-odds minus the unperturbed value on all signed isolated amplitudes
through zero. Local slopes use each source's own isolated responses. Global slopes average over
calibration sources. For each condition and model, fit a positive-slope logistic calibration on isolated
calibration predictions against F and threshold at 0.5. These diagnostic fits never use paired-pulse
outcomes as training targets. The fixed per-source slope difference rules out an individual sign switch
under a monotone readout. The table gives linear D in pp. Strong shrinkage toward the rare prior
can leave both orders below threshold, especially for raw pulses.

| d | Cal. local | Cal. global | Raw local | Raw global |
| --- | --- | --- | --- | --- |
| 0.25 | 0.061 | 0.397 | 0.000 | 0.000 |
| 0.5 | 0.159 | 0.891 | 0.000 | 0.000 |
| 1.0 | 0.903 | 2.002 | 0.000 | 0.000 |
| 1.5 | 2.197 | 2.893 | 0.000 | 0.000 |
| 2.0 | 3.625 | 3.656 | 0.000 | 0.000 |
| 3.0 | 4.486 | 4.620 | 0.000 | 0.000 |
| 4.0 | 4.663 | 5.066 | -0.006 | 0.000 |

Bayesian fusion adds the opposite messages to the initial log-odds. Their sum vanishes identically.
There were zero decision changes for every amplitude, including a check with sequential addition.
The state interventions propagate through nonlinear reverse flow between messages. Their final
effect need not equal the sum of likelihood increments applied to one fixed observation.

## Reproducibility and limits

The [freeze record](results/freeze.json) binds equations, fits, thresholds and source hashes before DEV.
PCG64 SeedSequence pairs are [902, 1001] for 2,048 calibration sources, [902, 2001] for 16,384 DEV
sources, and [902, 3001] for 19,999 paired source resamples. Each draw reuses one set of source
indices across all conditions and recomputes class denominators. Calibration remains fixed.
The empirical 95th percentile of the maximum absolute centered deviation divided by each bootstrap
sample SD was 3.994506 across 848 columns. Bands use estimate ± critical value times SD, without
clipping. Columns constant across resamples receive zero width. In particular the bootstrap cannot
create an unobserved reversal. The zero-width W band is a property of this empirical procedure,
not proof of a zero population rate.

All seven arms use 24 + 28 + 12 midpoint steps on the three segments, or twice these counts in the
refinement. Each complete path has 128 or 256 score evaluations. Identical prefixes and the null path
are reused. Bisection and posterior readouts cost additional arithmetic. Two ternary signs use four
forward bits, with zero feedback and public times and amplitudes. Linear and separable controls
use extra diagnostic trajectories. No claim of equal total computational cost is made.

[Verification](results/verification.json) replayed the arrays, independently rebuilt all 848 intervals,
and checked 3,096,576 distinct calibrated pulse solves across both splits and resolutions.
Maximum residual against direct four-mode log weights was 1.31e-13.
Maximum absolute score error was 1.16e-11 against a five-point central difference
of the mixture log density on calibration states at all four knots and both coupling strengths.
All saved source arrays and estimates were finite. The [audit log](results/holdout_guard_log.json)
recorded zero holdout violations. Only synthetic CPU sources were used.

The [primary CSV](results/stage_b_per_source_primary.csv) stores zero-based source IDs, F, H,
and seven-bit decision masks for L = 0.5 and H = 3 at both resolutions. Bits from least to most
significant follow PM, MP, positive early only, negative early only, positive late only,
negative late only, null. The sep field is the signed 64-step separable decision contrast.
The full log-odds arrays stay in the ignored cache. Regenerate them before verification on a fresh copy.

Run from this directory with the frozen interpreter.

~~~bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
mkdir -p .cache results
export XDG_CACHE_HOME="$PWD/.cache" TMPDIR="$PWD/.cache" HOME="$PWD/.cache"
py=$SEMCOM_DATA_ROOT/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python
"$py" -B run_stage_a.py && "$py" -B run_stage_b.py && "$py" -B verify.py && "$py" -B report.py
~~~
