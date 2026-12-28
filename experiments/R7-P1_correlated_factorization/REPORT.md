# R7-P1 · Does packet failure dependence reverse distributed feature allocation?

**KILL on STEREO-R7-DEV14.** The interaction-biased branch already wins at low joint success. Across 14 held-out physical scenes the explicit optimizer spends **86.83% → 93.75%** on interactions. A larger high-q advantage produces a significant difference-in-differences without a reversal. The fixed split equals the interaction-biased choice in every fold. Switching increases integrated loss by 0.0604%. Both continuous disparity errors increase slightly.

The independent Gaussian necessity result survives. The stereo experiment gives no basis for a universal real-source claim or for a neural or confirmation run. No neural training, GPU use or confirmation evaluation occurred.

## Decision table

All entries are percentages. G2, G3, G5 and G6 are percentages of the corresponding no-message loss. G5 uses the signed high-minus-low change in X minus U, so a negative interval wholly below −5 passes the magnitude test. G8 reports **excess** loss over DPVQ, where lower is better. G9 requires both errors to improve. G1 uses the largest upper bound across all audited single-view fits. All comparisons use full precision.

| Gate | Requirement (%) | Point | 95% marginal | 95% simultaneous | Gate verdict |
| --- | --- | --- | --- | --- | --- |
| P1-G1 | Leakage UB <20, raw_R_quadratic | 14.2929 | [4.9085, 21.7101] | [1.1259, 27.4599] | FAIL |
| P1-G2 | Low X−U ≥0.5 | -0.8041 | [-1.2603, -0.3973] | [-1.4802, -0.1279] | FAIL |
| P1-G3 | High U−X ≥5 | 7.0910 | [6.4461, 7.7927] | [6.0347, 8.1472] | PASS |
| P1-G4 | Low share <45 | 86.8304 | [84.8214, 89.0625] | [83.4409, 90.2198] | FAIL |
| P1-G4 | High share >55 | 93.7500 | [93.7500, 93.7500] | [93.7500, 93.7500] | see above |
| P1-G5 | Absolute DiD ≥5 | -6.2869 | [-6.9391, -5.6767] | [-7.2867, -5.2871] | PASS |
| P1-G6 | Additive DiD within ±1 | 0.8032 | [0.4558, 1.2017] | [0.2094, 1.3970] | FAIL |
| P1-G7 | Adaptive gain ≥5 | -0.0604 | [-0.1371, 0.0136] | [-0.1790, 0.0581] | FAIL |
| P1-G8 | Excess ≤2 | 1.0322 | [0.6010, 1.5183] | [0.3076, 1.7567] | PASS |
| P1-G9 | MSE gain ≥3 | -0.1961 | [-0.6362, 0.0117] | [-0.6909, 0.2987] | FAIL |
| P1-G9 | EPE gain ≥3 | -0.1142 | [-0.2920, 0.0135] | [-0.3595, 0.1311] | see above |

Each physical scene contributes its mean over valid centers and coordinates, with exact state integration and equal q weights for integrated comparisons. We take ratios of equal-scene means. No-message loss is the held-out error of the train-only 00 decoder. Raw, additive and residual L₀ are 1.09016534, 0.98524608 and 1.98281262. They need not equal their training scales.

The paired bootstrap samples 14 complete scene IDs with replacement 10,000 times (NumPy seed 71027). All methods, shifts, states and q values stay together. Marginal intervals use percentiles. For simultaneous inference we divide centered replicate differences by their bootstrap standard deviations and take the 95th percentile of the largest absolute standardized deviation across the 32 primary quantities (critical value 3.073729). Constant statistics have zero radius. Intervals are point ± critical value times bootstrap SD. The high-share interval collapses because every fold chose 30/32. These are development intervals conditional on the fitted folds, with only 14 clusters and overlapping training sets.

## Stage A · Independent Gaussian model

Each of the two independent sites observes 32 iid pairs of independent standard normals (U,X). No-message MSE per pair is 1+2w = 1.04. Set w = 0.02. Marginals stay at 1/2 and the Bernoulli correlation coefficient is 4q−1. Uniform thresholds are 0, ±0.5, ±1 and ±1.5 with unbounded outer cells. For each interval [a,b], p = Φ(b)−Φ(a) and m = φ(a)−φ(b). The explained variance is g = Σ m²/p. Lloyd–Max iterates centroid midpoints.

| Quantity | Computed |
| --- | --- |
| Uniform g | 0.962239290 |
| Lloyd–Max g | 0.965452239 |
| D_U = 1.04−wg | 1.020755214 |
| D_X(.48) = 1.04−.48g² | 0.595565863 |
| Pure crossing w/g | 0.020784851 |
| DiD = −.479g² | -0.443508232 |
| Lloyd–Max D_X(.48) | 0.592592947 |
| 2 X bits + 1 U bit at .020785 | 1.011079451 |

### Asymmetric finite-block converse

Let rᵢ = I(Xᵢ³², Mᵢ)/32 in bits, with I denoting mutual information between the two arguments. Independence of U and X and the 96-bit cap imply I(Uᵢ³², Mᵢ)/32 ≤ 3−rᵢ by the chain rule. Gaussian squared-error rate distortion bounds average posterior-mean variance by f(r)=1−4⁻ʳ. Let aᵢⱼ be the variance explained for Xᵢⱼ. Independence across sites makes the product conditional mean factor on double receipt and makes a single receipt useless for the product. Thus the interaction gain is q times the coordinate average of a₁ⱼa₂ⱼ. Each product is bounded by either factor. This requires no equal allocation assumption.

If r₁ ≥ 1.5 at .001, gain ≤ .01 f(1.5) + max over r₂ of [.01 f(3−r₂)+.001 f(r₂)] = 0.018959431, below feasible unary gain 0.019244786. Swapping sites gives the same contradiction. If either rate ≤ 1.5 at .48, gain ≤ .02+.48 f(1.5) = .44, below feasible interaction gain 0.444434137. Every optimum crosses the majority threshold at both sites for independent sources. This proof does not quantify a 1.5-bit change.

### Sharp asymptotic benchmark

For each coordinate use 2ab ≤ a²+b², the scalar Gaussian information bound and concavification. Independence across coordinates bounds the sum of marginal information by the block information. Jensen then symmetrizes the rates and bounds the gain by max over 0≤r≤3 of .02 f(3−r)+q cav[f(r)²]. Aligned time sharing between zero and the tangent point for X and independent Gaussian RD coding for U attain this asymptotically. The line from zero meets f² at r = y/ln(4) = 0.90632354, where exp(y)=1+2y for positive y. Above it use f². Setting the derivative to zero at 1.5 gives majority q = .02/[2 f(1.5)] = 0.01142857. Finite scalar columns use Lloyd–Max with 3−k unary bits and k interaction bits.

| q | Asymptotic r | Asymptotic D | D k=0 | D k=1 | D k=2 | D k=3 |
| --- | --- | --- | --- | --- | --- | --- |
| 0.001 | 0.191055 | 1.0202994 | 1.0206910 | 1.0219444 | 1.0264888 | 1.0390679 |
| 0.05 | 2.059091 | 0.9810195 | 1.0206910 | 1.0020854 | 0.9883257 | 0.9933951 |
| 0.15 | 2.464688 | 0.8892061 | 1.0206910 | 0.9615569 | 0.9104419 | 0.9001853 |
| 0.25 | 2.651713 | 0.7948417 | 1.0206910 | 0.9210285 | 0.8325580 | 0.8069755 |
| 0.35 | 2.774534 | 0.6994225 | 1.0206910 | 0.8805000 | 0.7546742 | 0.7137657 |
| 0.48 | 2.889613 | 0.5744833 | 1.0206910 | 0.8278130 | 0.6534252 | 0.5925929 |

### Correlated Gaussian phase boundary

Write Y = ρX + √(1−ρ²)Z with Z independent. For T=XY, E[T]=ρ, E[T²]=1+2ρ² and E[T given X]=ρX². Thus Var(T)=1+ρ² and the explained variance is 2ρ². **R² = 2ρ²/(1+ρ²)** reaches 20% exactly at ρ=1/3. At .333 it is 19.9640%. Direct quadrature integrates the squared centered conditional mean independently of the formula.

For the same three-bit uniform encoder let A = Var(E[T given one bin]) and B = Var(E[T given both bins]). For each bin rectangle compute probability p and unnormalized product moment m by integrating over x. With conditional Y mean ρx and SD s, the truncated first moment on the Y bin is ρx ΔΦ + s(φ(lower)−φ(upper)), using standardized endpoints. Multiply by x and integrate against φ(x). Summing m²/p then subtracting ρ² yields B. Collapse columns before summation for A. With raw product units D₀ = 1+ρ²+2w and the interaction gain is A+q(B−2A). The pure crossing is **q* = (wg−A)/(B−2A)**, or replace wg by wg(1+ρ²) for unit-variance products. At zero slope compare A directly to the unary gain. Roots outside [0,.5] are extrapolations.

At q=.001 the low-q unary win disappears at **ρ=0.10840544** (unit scale 0.10908087). The pure crossing leaves the physical q domain at 0.11102809 (unit scale 0.11171882). B−2A changes sign near 0.62782894. Even below 20% leakage the unary win can disappear. These boundaries apply to the specified encoders. A necessity converse for general correlated inputs remains open.

| ρ | R² analytic | R² quadrature | A | B | q* raw | q* unit | Winner over feasible q |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.000000 | 0.0000000 | 0.0000000 | 0.0000000 | 0.9259045 | 0.0207849 | 0.0207849 | U then X |
| 0.100000 | 0.0198020 | 0.0198020 | 0.0156116 | 0.9337613 | 0.0040255 | 0.0042388 | U then X |
| 0.110000 | 0.0239107 | 0.0239107 | 0.0188900 | 0.9354106 | 0.0003952 | 0.0006546 | U then X |
| 0.200000 | 0.0769231 | 0.0769231 | 0.0624464 | 0.9573038 | -0.0518994 | -0.0509746 | X throughout |
| 0.333333 | 0.2000000 | 0.2000000 | 0.1734622 | 1.0129256 | -0.2315573 | -0.2283466 | X throughout |
| 0.400000 | 0.2758621 | 0.2758621 | 0.2497856 | 1.0509965 | -0.4180815 | -0.4124975 | X throughout |
| 0.600000 | 0.5294118 | 0.5294118 | 0.5620175 | 1.2048355 | -6.7174433 | -6.6316998 | X throughout |
| 0.750000 | 0.7200000 | 0.7200000 | 0.8781524 | 1.3557214 | 2.1441423 | 2.1171187 | X throughout |
| 0.900000 | 0.8950276 | 0.8950276 | 1.2645394 | 1.5252412 | 1.2405339 | 1.2250052 | X throughout |

A separate finite scalar search checks all 16 ordered pairs of Lloyd–Max X bit counts from 0 to 3 with complementary unary rates. For splits i,j the gain line is .01(g₃₋ᵢ+g₃₋ⱼ)+(.5−q)(Aᵢ+Aⱼ)+qBᵢⱼ. Intersecting all pairwise half-spaces gives the winning intervals below, including ties at boundaries. Symmetry reduces the search to ten unordered pairs.

| ρ | Winning X bits per terminal over q |
| --- | --- |
| 0.0 | [0, 0] on [0.0000000, 0.0040926] → [1, 1] on [0.0040926, 0.0131654] → [2, 2] on [0.0131654, 0.0830772] → [3, 3] on [0.0830772, 0.5000000] |
| 0.2 | [3, 3] on [0.0000000, 0.5000000] |
| 0.4 | [3, 3] on [0.0000000, 0.5000000] |
| 0.6 | [3, 3] on [0.0000000, 0.5000000] |
| 0.75 | [3, 3] on [0.0000000, 0.5000000] |
| 0.9 | [3, 3] on [0.0000000, 0.5000000] |

## Stage B · Design and accounting

The registered manifest SHA-256 is `9f2c67626ce322e7d8673317f8b152db29994e6f96a319ee92455e6ddd1f42cf`. Both images per canonical pair matched their hashes. Each of eight 2014-Q scenes and six 2006-Third families serves as test exactly once. The 2014 inclusion rule is finite positive disparity and mask0nocc=255. The 2006 manifest has no mask. Its visibility proxy divides disp1 by 3, rejects nonpositive and out-of-frame projections, and retains points within 1/3 pixel of the maximum disparity at the rounded right projection. It cannot identify all occlusions. The lattice is independent of visibility. Labels and visibility filter scoring examples and training samples only. A transmitter receives no disparity, mask or candidate choice from the other view.

For each fold, take the median across training scenes of their 99th percentile valid disparities, divide by seven, round up and impose a minimum of eight. The resulting integer step h fixes δ=0,h,…,7h. The public lattice has strides 8 vertically and 7h+8 horizontally. Every attempt uses one interior 8×8 left patch and eight non-overlapping 8×8 right alternatives. The held-out set includes all 5294 valid centers across folds, including disparities beyond the grid. Training samples at most 240 centers per scene without replacement, with every fourth shuffled sample reserved for allocation validation. Fitting, validation and refitting all stay within the 13 outer training scenes. The step can differ by fold, never by q.

The 32 unary targets at each site concatenate 4×4 means of luminance and red minus blue at zero offset. Average signed vertical and horizontal luminance gradients over 2×2 cells and divide the resulting 32-vector by its norm plus .015. C has eight inner products of left and shifted right descriptors. Standardize each unary and target coordinate from fit examples. D = MSE(C) + w [MSE(U₁)+MSE(U₂)], with equal coordinate means within each term. Primary w=.02. Continuous disparity uses the unstandardized reconstructed costs, softmax temperature .08, and the expectation of δ. EPE is absolute pixel error and MSE is in pixels squared. This is a coarse matching proxy. Jadeplant has 69.34% of centers beyond the fitted range. Extrapolation is impossible with this decoder.

| Held scene | Fit | Validation | Scored | Step px | Beyond grid % | Candidate pairs |
| --- | --- | --- | --- | --- | --- | --- |
| M14_Adirondack | 2256 | 752 | 632 | 8 | 1.90 | 399 |
| M14_ArtL | 2230 | 747 | 107 | 9 | 0.00 | 470 |
| M14_Jadeplant | 2256 | 752 | 486 | 8 | 69.34 | 476 |
| M14_Motorcycle | 2256 | 752 | 587 | 8 | 8.86 | 576 |
| M14_Piano | 2130 | 714 | 497 | 9 | 0.00 | 367 |
| M14_Pipes | 2256 | 752 | 568 | 8 | 5.11 | 447 |
| M14_Playtable | 2256 | 752 | 516 | 8 | 1.74 | 624 |
| M14_Shelves | 2130 | 714 | 537 | 9 | 0.00 | 554 |
| M06_Aloe | 2159 | 723 | 202 | 9 | 0.00 | 561 |
| M06_Baby1 | 2151 | 720 | 213 | 9 | 0.00 | 382 |
| M06_Bowling1 | 2256 | 752 | 266 | 8 | 18.80 | 366 |
| M06_Cloth1 | 2139 | 716 | 229 | 9 | 0.00 | 518 |
| M06_Flowerpots | 2256 | 752 | 245 | 8 | 13.06 | 518 |
| M06_Rocks1 | 2154 | 721 | 209 | 9 | 0.00 | 424 |

### Codecs

- Local PCA scores come from the 32 unary or 32/256 interaction inputs. Each explicit packet concatenates k leading interaction scores and 32−k leading unary scores, with independently fitted eight-level Lloyd quantizers. Enumerate k=0,…,32 jointly at both sites. Minimize training-validation risk averaged over the six regimes for Best-Fixed and, separately, for C_U (k≤14) and C_X (k≥18). Those branch choices remain fixed across q for the DiD. Adaptive minimizes the same score separately at each q. The result is optimal within this finite explicit grid.
- Classical-CorrAware-DPVQ starts from the adaptive pair and joint alternative seeds. Offline it alternates the terminal being updated and refits all four state decoders per candidate, using q-weighted validation risk. Candidate codebooks include PCA scalars, paired two-dimensional Lloyd VQ, 7/5-bit tilted VQ, and scalar or paired VQ of polynomial canonical scores. These use a whitened local linear/squared PCA expansion projected along singular vectors of the training cross-moment with the target and whitened opposite-view PCs. Offline paired fitting is shared. Online lookup uses local scores alone. Search uses joint seeds every four coordinates, asymmetric local changes and coarse restarts, stopping on stability or three sweeps. This optimizes over trained codebook banks and allocations. Continuous global codebook optimality is unproved.
- State conditional means are estimated by ridge regression (standardized inputs, penalty .032) on recovered coordinates and their squares. The 11 fit also sees dot products of locally reconstructed interaction features. The 00 estimate is the training mean. Final decoders use the combined fitting and validation examples. These are regression estimates with finite model capacity. Given a delivery state, source-independent erasures cancel from the posterior. Receiver-only refitting the fixed messages with normalized state weights reproduces every fixed risk. No side information enters the decoder.
- Each packet round-trips through 14 bytes. A 16-bit sequence header and 96 payload bits go out per terminal, including for erased packets. Scalar uses 32×3, paired uses 16×6 and tilted uses 8×7+8×5. Both attempted links therefore cost **224 bits** at every q. Same fixed link energy per bit is assumed. There is no feedback, retransmission or inter-camera exchange. Regime and codebooks are shared offline. A charged variant encodes one of six q indices in three bits per packet, leaving 29×3+3×2=93 feature bits. Bit counts are exact. The study has no physical energy measurement.
- All outcomes are evaluated exactly with weights (q,.5−q,.5−q,q) in order 11,10,01,00. Losses come from these four states even for extremely rare events. The sole channel intervention changes q. Both success marginals are .5.

## Single-view audit and control targets

Leakage R² is 1 minus the equal-scene mean squared error divided by the equal-scene variance, centering each target coordinate across held-out predictions' ground truths. Negative scores are retained. The initial probes use the local descriptors, grayscale pixels, color moments and gradient norms. They fit linear ridge, degree-two ridge on 20 local principal components with the original features and gradient variances, and separate 72-tree random forests (minimum leaf 6, square-root feature subsampling). Only outer training scenes supply fitted predictors.

**Audit expansion after the first run.** The original six probes gave a largest upper endpoint of 19.1848% (G1 PASS, overall KILL, 16 contrasts). Inspection showed stronger single-view prediction by a deployed 01 decoder. For a conservative decision I added both single-packet sides of Fixed and DPVQ at every distinct regime plus a quadratic ridge on within-view shift autocorrelations, squared PCs, squared gradients and gradients. This expanded family was chosen after inspecting DEV. The original summaries remain in `initial_summary.json` and `initial_verdict.json`. The repeated run reproduced the per-scene, allocation and q-sweep CSVs byte for byte. The expanded correction changes only G1. Both analyses reject advancement. No held-out labels were used to fit fold parameters.

The strongest point is raw_R_dp0 at **16.2938%**. The largest upper endpoint is **27.4599%**. We cannot certify leakage below 20%. No measured point exceeds 20%, and the test cannot establish that leakage caused the failure. DP0 through DP5 follow the q sweep in increasing order. The second table reports secondary residual probes with marginal intervals only.

| Raw probe | R² % | 95% marginal | 95% simultaneous |
| --- | --- | --- | --- |
| L_ridge | -1.1672 | [-3.0203, -0.4633] | [-3.1812, 0.8468] |
| L_poly | 5.6638 | [0.0591, 9.3293] | [-1.6955, 13.0232] |
| L_forest | 10.1064 | [5.7727, 12.9789] | [4.4230, 15.7899] |
| L_quadratic | 10.0396 | [4.5578, 14.1312] | [2.5482, 17.5309] |
| L_fixed | 7.7764 | [2.7516, 11.5009] | [0.8950, 14.6578] |
| L_dp0 | 9.2558 | [3.4807, 13.7204] | [1.2539, 17.2577] |
| L_dp1 | 8.4087 | [2.9580, 12.7235] | [0.8077, 16.0096] |
| L_dp2 | 8.3230 | [3.2604, 12.0285] | [1.4647, 15.1813] |
| L_dp3 | 8.4124 | [3.3405, 12.1174] | [1.5117, 15.3131] |
| L_dp4 | 8.1817 | [3.2075, 11.9270] | [1.3198, 15.0436] |
| L_dp5 | 8.1572 | [3.1332, 11.8792] | [1.2843, 15.0302] |
| R_ridge | -6.0933 | [-9.6182, -4.0439] | [-10.5242, -1.6625] |
| R_poly | 10.6354 | [4.3904, 15.3661] | [2.0382, 19.2326] |
| R_forest | 10.9627 | [7.1036, 13.5702] | [5.8948, 16.0306] |
| R_quadratic | 14.2929 | [4.9085, 21.7101] | [1.1259, 27.4599] |
| R_fixed | 13.8110 | [8.4981, 18.1349] | [6.2060, 21.4160] |
| R_dp0 | 16.2938 | [10.4271, 20.8914] | [8.0695, 24.5181] |
| R_dp1 | 14.8371 | [9.0824, 19.4957] | [6.5811, 23.0930] |
| R_dp2 | 14.4609 | [8.7676, 19.1886] | [6.2503, 22.6716] |
| R_dp3 | 14.4609 | [8.7676, 19.1886] | [6.2503, 22.6716] |
| R_dp4 | 14.4741 | [8.7988, 19.1886] | [6.2802, 22.6679] |
| R_dp5 | 14.2623 | [8.7039, 18.9348] | [6.1674, 22.3572] |

For the residual diagnostic, subtract each camera's fit-only polynomial conditional prediction from centered C, add back its zero training mean and restandardize. The predictors are approximations. Correlated predictors may remove shared signal twice and in-sample residual variance can be optimistic. The observed residual no-message error reflects this shift. Reoptimize the explicit splits for the residual target. The additive diagnostic uses eight whitened local PC scores per camera, projects the right scores off the left on training data, whitens the remainder and sums both terms divided by √2. This is a target-side linear operation. It gives identity fit covariance and vanishing cross-covariance, without ensuring nonlinear independence or test decorrelation. The same C_U and C_X packets feed additive decoders.

| Secondary contrast | Estimate % | 95% marginal |
| --- | --- | --- |
| res_L_ridge | 2.2544 | [0.8117, 3.1977] |
| res_L_poly | 6.1662 | [4.2640, 7.5727] |
| res_L_forest | 3.8804 | [2.2613, 4.9221] |
| res_R_ridge | 1.0599 | [-0.5017, 2.1805] |
| res_R_poly | 2.5652 | [0.9693, 3.7704] |
| res_R_forest | 2.5150 | [1.1731, 3.2026] |
| res_low | 0.1303 | [-0.2170, 0.4554] |
| res_high | 5.3429 | [4.6985, 6.0483] |
| res_did | -5.4732 | [-6.1633, -4.8610] |
| res_share_low | 65.4018 | [57.3661, 72.9911] |
| res_share_high | 92.8571 | [92.1875, 93.5268] |
| res_gain | 0.1275 | [0.0113, 0.2615] |
| metadata_gain | -0.2141 | [-0.3305, -0.0983] |
| rx_gain | 0.0000 | [0.0000, 0.0000] |

Residualization shifts the low-q gap to 0.1303% of residual L₀. The optimized low-q share stays above 45%. The additive DiD point lies within tolerance but its simultaneous upper endpoint exceeds 1%. Equivalence fails.

## Six-point sweep

All losses are equal-scene means. Cost is interaction MSE alone. Total includes both unary terms at .02. Columns labeled U and X use the respective biased allocations.

| q | U total | X total | Fixed | Receiver | Adaptive | DPVQ | Charged | Adaptive X fraction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.001 | 0.9544053 | 0.9456395 | 0.9456395 | 0.9456395 | 0.9472625 | 0.9248396 | 0.9468462 | 0.8683036 |
| 0.050 | 0.9438603 | 0.9280834 | 0.9280834 | 0.9280834 | 0.9300306 | 0.9249768 | 0.9310979 | 0.8839286 |
| 0.150 | 0.9223399 | 0.8922545 | 0.8922545 | 0.8922545 | 0.8923071 | 0.8863706 | 0.8947970 | 0.9285714 |
| 0.250 | 0.9008195 | 0.8564256 | 0.8564256 | 0.8564256 | 0.8564256 | 0.8503280 | 0.8580553 | 0.9352679 |
| 0.350 | 0.8792991 | 0.8205968 | 0.8205968 | 0.8205968 | 0.8203849 | 0.8143600 | 0.8220807 | 0.9375000 |
| 0.480 | 0.8513226 | 0.7740193 | 0.7740193 | 0.7740193 | 0.7737600 | 0.7659654 | 0.7753136 | 0.9375000 |

### Why the low-q sign fails

| q | X−U cost | X−U weighted unary | Total X−U |
| --- | --- | --- | --- |
| 0.001 | -0.00961929 | 0.00085346 | -0.00876583 |
| 0.48 | -0.07833251 | 0.00102923 | -0.07730328 |

At .001 the single-receipt states carry 99.8% probability. Even here, the interaction branch saves more cost-volume error than it adds in weighted unary error. Every adaptive fold chooses at least 26 interaction coordinates out of 32 at this endpoint. The two branches share input imagery and may encode overlapping information. Bit shares measure explicit assignments, without identifying the mutual information of independent latent variables.

### Cost and target controls

| q | Fixed cost | Adaptive cost | U additive | X additive | U residual | X residual | Fixed residual | Adaptive residual |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.001 | 0.9318450 | 0.9339025 | 0.5042086 | 0.4972227 | 1.9012246 | 1.9038076 | 1.9038076 | 1.8985808 |
| 0.050 | 0.9132845 | 0.9155629 | 0.5055525 | 0.4993761 | 1.8851584 | 1.8766398 | 1.8766398 | 1.8752117 |
| 0.150 | 0.8754059 | 0.8755123 | 0.5082951 | 0.5037708 | 1.8523702 | 1.8211955 | 1.8211955 | 1.8212058 |
| 0.250 | 0.8375273 | 0.8375273 | 0.5110378 | 0.5081655 | 1.8195820 | 1.7657512 | 1.7657512 | 1.7651783 |
| 0.350 | 0.7996487 | 0.7994251 | 0.5137804 | 0.5125602 | 1.7867938 | 1.7103068 | 1.7103068 | 1.7077463 |
| 0.480 | 0.7504065 | 0.7501356 | 0.5173458 | 0.5182733 | 1.7441691 | 1.6382292 | 1.6382292 | 1.6343432 |

| q | Fixed EPE | Adaptive EPE | DPVQ EPE | Fixed MSE | Adaptive MSE | DPVQ MSE |
| --- | --- | --- | --- | --- | --- | --- |
| 0.001 | 13.9858403 | 14.0387142 | 14.0793652 | 372.5259169 | 375.1286598 | 380.0871240 |
| 0.050 | 13.8902426 | 13.9340860 | 13.9645135 | 372.0654487 | 374.1705927 | 374.5632944 |
| 0.150 | 13.6951453 | 13.6962442 | 13.6830103 | 371.1257176 | 370.8452231 | 369.3331807 |
| 0.250 | 13.5000480 | 13.5000480 | 13.4858227 | 370.1859865 | 370.1859865 | 368.3953072 |
| 0.350 | 13.3049507 | 13.3032710 | 13.3073709 | 369.2462554 | 369.2241054 | 368.1645026 |
| 0.480 | 13.0513242 | 13.0481742 | 13.0296039 | 368.0246049 | 367.9790906 | 368.5433005 |

### Integrated raw task

| Method | Total | Cost | Sum unary | EPE | MSE | X fraction |
| --- | --- | --- | --- | --- | --- | --- |
| CU | 0.9086745 | 0.8914557 | 0.8609376 | 13.6534853 | 368.6379116 | 0.4375000 |
| CX | 0.8695032 | 0.8513530 | 0.9075095 | 13.5712585 | 370.5289883 | 0.9352679 |
| Fixed | 0.8695032 | 0.8513530 | 0.9075095 | 13.5712585 | 370.5289883 | 0.9352679 |
| Receiver | 0.8695032 | 0.8513530 | 0.9075095 | 13.5712585 | 370.5289883 | 0.9352679 |
| Adaptive | 0.8700285 | 0.8520110 | 0.9008749 | 13.5867563 | 371.2556097 | 0.9151786 |
| DPVQ | 0.8611401 | 0.8419830 | 0.9578545 | 13.5916144 | 371.5144516 | 0.8125620 |
| Charged | 0.8713651 | 0.8523879 | 0.9488622 | 13.5779244 | 371.6408070 | 0.8847966 |

No-message EPE and MSE are 13.723440 and 369.195364. Even the fixed codec increases MSE over no message in this implementation. The classical codec wins integrated task loss by a small amount. Adaptive excess is 1.0322% relative to DPVQ and remains within 2% at the simultaneous upper endpoint. Receiver-only gain is exactly zero. There is no positive adaptive gain to explain. Neither disparity metric reaches 3%.

### Unary weight sensitivity

Each split has loss C + wU for fixed q. Training score and test risk are affine in q for each fixed split. The allocation CSV records training endpoint coefficients and all four test states, so the full piecewise choice can be reconstructed at any w. Re-minimizing training risk at each listed weight gives the following. At w=.5 the two unit-scale unary terms together match the interaction term on the fit set. Weight choice never uses test risk.

| w | Fixed | Adaptive | Gain % | Low share % | High share % |
| --- | --- | --- | --- | --- | --- |
| 0.01 | 0.86042808 | 0.86108074 | -0.07585 | 87.94643 | 94.86607 |
| 0.02 | 0.86950318 | 0.87002845 | -0.06041 | 86.83036 | 93.75000 |
| 0.05 | 0.89685809 | 0.89700445 | -0.01632 | 81.02679 | 93.75000 |
| 0.1 | 0.94313229 | 0.94206407 | 0.11326 | 78.79464 | 93.75000 |
| 0.5 | 1.29683683 | 1.29582673 | 0.07789 | 63.39286 | 87.72321 |
| 1.0 | 1.73275959 | 1.73142928 | 0.07677 | 58.70536 | 80.58036 |

## Reproduction and limitations

Run from this directory with the pinned CPU interpreter via the launcher.

```bash
./cpu.sh run_stage_a.py
./cpu.sh run_stage_b.py
./cpu.sh verify.py
./cpu.sh report.py
```

The verifier independently reconstructs all 32 contrasts and verdicts from the scene, allocation and leakage CSVs. It checks the 224-bit ledger, finite values, registered DEV file list and Python audit log. The audit recorded zero violations and exactly 50 distinct allowed dataset files. Audit hooks report Python-observed access. They cannot attest to unrelated processes. All model and statistical results are development-only. Quoted thresholds and design originate in the R7 experiment plan and adversarial review. Descriptor choice, grid rule, model classes, split discretization, stricter leakage audit and bootstrap implementation are operational choices. They limit generalization beyond this test.
