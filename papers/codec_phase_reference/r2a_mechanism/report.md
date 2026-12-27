# What carries the phase reference in frozen SwinJSCC?

Round 2 mechanism study • Track 5A diagnostic images • SwinJSCC, 32 real latent channels

The codec retained **1,118 / 1,122** successful frames at 45° after removing its fitted mean and restoring transmit power. A zero-mean block Gaussian recovered **85.47%** of the blocks within 10° modulo 180°, yet chose the physical sign correctly only **49.62%** of the time. Independent hidden signs reproduced this loss of orientation even with the nonlinear receiver. These results distinguish axis estimation from orientation. They leave room for several sources of orientation, including within-patch asymmetry, nonlinear dependencies and conditioning on amplitude.

## Design and interpretation

The test consists of COCO val200, ImageNet test150 and Kodak24, each at 4, 7 and 10 dB. These are 374 distinct diagnostic images and 1,122 transmissions. All fitting used the 3,500 training latents per SNR from Track 3. No test images, labels, search errors or test moments entered the fit. The three SNRs of one source are dependent. The two known scoring failures and the diagnostic images were already examined in the earlier analysis. This is a mechanism study on the pinned data, with no claim of independent prospective validation.

Adjacent real channels form I/Q pairs. Each 16 × 16 complex map is split into TL, TR, BL, BR, each holding 1,024 complex symbols. Track 3 continuous channel seeds were replayed on each entire dataset. The four true angles match the Track 5 caches exactly. The complex noise variance is 1/ρ, with ρ = 10^(dB/10). The intact receiver uses the nominal SNR and the original per-image encoder RMS. The low-order models are fitted by SNR only. Their comparison therefore includes the codec’s use of RMS. The FP16 frozen cycle and FP32 angle updates follow Track 5. Final RGB PSNR uses the official FP32 decoder with Track 5 TF32 settings, clamping to [0,1] and averaging per-image dB. The divergence experiment separately disables TF32.

B45 and B10 are strict block success percentages. F45 and F10 require all four blocks to pass. M10 uses |wrap(2e)|/2 < 10°, with e = estimate − physical phase wrapped to the circle. Sign means |e| < 90°, distinct from the ≥135° severe-error criterion. The signed TV plug-in is 2 × sign accuracy − 1 on the probability scale. Small negative values are sampling fluctuations and provide only the trivial lower bound zero. A weak receiver does not establish small TV for the underlying observations.

At each SNR the shared protocol computes L₂ = 4 E[cos(2e)]² / E[sin²(2e)] and K₂ = L₂/(2ρ) using sample moments. K₂ is invariant to a π shift, and measures an estimator-dependent witness for a population information lower bound. It neither estimates total Fisher information nor assigns a fraction of it to a causal mechanism. SNRs are kept separate for K₂. The JSON also reports m = 1 and 4.

## A1 • Template, covariance and nonlinear cycle

For the direct matched filter the estimate is arg Σᵢ Yᵢ conj(μᵢ), computed separately in each block. The equivalent score minimizes −⟨R₋ₐY, μ⟩. The Gaussian likelihood ranks u = R₋ₐY by (u−μ)ᵀP(u−μ)/2. Normalization terms are constant across candidate angles. All 8,192 real coordinates are retained. The fixed covariance estimator is 0.25 times the training second moment around the assumed mean plus 0.75 times a block diagonal target repeating the pooled centered 32 × 32 channel covariance at each spatial site, plus I/(2ρ). This preserves I/Q imbalance and correlations. The full variant retains cross-quadrant terms, including seam correlations. The independent variant uses the four 2,048 × 2,048 principal submatrices before inversion. Both structures are tested with and without the mean. The regularizer was fixed without tuning on the diagnostic set.

Cholesky inversion in FP64 is well defined because the noise variance gives a strictly positive eigenvalue floor. On each received frame the rotated vector is a linear combination of eight fixed vectors with coefficients cos a_b and sin a_b. Precomputing that eight-dimensional quadratic makes all candidate evaluations exact up to rounding. The implementation compares this reduction with direct high-dimensional evaluation. For a zero-mean independent block, (−u)ᵀP(−u) = uᵀPu. The maximum measured 64-grid opposite-score discrepancy before tie handling was 1.82e-12. A full zero-mean Gaussian has simultaneous sign symmetry, even if the relative signs affect its score. With independent uniform nuisance phases that joint symmetry also prevents single-sign identification under the assumed Gaussian law. On real data we measure what these particular scores recover.

### Each model chooses its own path

The single-coordinate experiment holds the other three receive angles at zero and scans the target quadrant over 64 equally spaced angles. Only its own coordinate is refined. All four quadrants are tested independently on each pinned noisy frame. This choice keeps the experiment blind and preserves the original four independent phases. The four-block search begins at zero and scans eight angles per block in order 0123, tries the three extra flip patterns for blocks 0 and 1, then revisits 210. Incumbent reuse gives 53 evaluations. Both searches take 12 cosine-decayed Adam updates with initial learning rate 0.135 and report the final iterate. The direct mean filter needs neither grid nor Adam.

**Four-block search**

| Method | B45 | B10 | M10 | F45 | F10 | Sign | TV plug-in | K₂ at 4 / 7 / 10 dB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mean filter, direct | 46.99 | 18.14 | 27.07 | 8.56 | 0.09 | 61.54 | 0.2308 | 0.27 / 0.18 / 0.09 |
| Mean filter | 46.93 | 17.80 | 26.72 | 8.65 | 0.27 | 61.41 | 0.2282 | 0.26 / 0.18 / 0.09 |
| Gaussian, blocks, zero | 49.42 | 42.22 | 85.47 | 6.60 | 3.30 | 49.62 | -0.0076 | 11.04 / 5.96 / 3.47 |
| Gaussian, frame, mean | 51.52 | 42.34 | 81.22 | 28.61 | 16.40 | 51.67 | 0.0334 | 8.73 / 5.01 / 2.69 |
| Gaussian, blocks, mean | 62.17 | 54.08 | 85.41 | 20.32 | 13.73 | 62.30 | 0.2460 | 11.07 / 5.91 / 3.43 |
| Gaussian, frame, zero | 49.11 | 40.37 | 81.60 | 26.56 | 15.24 | 49.26 | -0.0147 | 8.87 / 5.00 / 2.76 |
| Cycle | 99.89 | 97.97 | 97.97 | 99.64 | 92.42 | 100.00 | 1.0000 | 30.88 / 19.60 / 9.10 |

**Single-coordinate search**

| Method | B45 | B10 | M10 | F45 | F10 | Sign | TV plug-in | K₂ at 4 / 7 / 10 dB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mean filter | 47.04 | 17.60 | 26.74 | 8.65 | 0.09 | 61.48 | 0.2295 | 0.26 / 0.18 / 0.08 |
| Gaussian, blocks, zero | 49.31 | 43.23 | 88.08 | 5.70 | 3.83 | 49.53 | -0.0094 | 12.74 / 7.07 / 3.97 |
| Gaussian, frame, mean | 51.02 | 42.31 | 83.09 | 8.91 | 5.88 | 51.23 | 0.0245 | 9.30 / 4.99 / 2.91 |
| Gaussian, blocks, mean | 61.94 | 55.15 | 88.08 | 19.88 | 14.35 | 62.08 | 0.2415 | 12.64 / 7.03 / 4.00 |
| Gaussian, frame, zero | 49.64 | 41.15 | 83.36 | 8.11 | 5.26 | 49.87 | -0.0027 | 9.18 / 5.03 / 2.87 |
| Cycle | 98.15 | 97.70 | 98.17 | 93.76 | 92.51 | 98.57 | 0.9715 | 30.74 / 23.97 / 14.26 |

As a check on finite search error, the independent zero-mean quadratic for one angle has the form c + β cos(2a) + γ sin(2a). Four evaluations recover β and γ by differencing the 0°/90° and 45°/135° pairs and dividing by two. Choosing ½ atan2(−γ,−β) modulo π minimizes this score continuously. This analytic fit reached **88.88% M10** with **49.49% sign accuracy** and K₂ = 13.28 / 7.40 / 4.21. It quantifies the precision attained by this fitted covariance when the search is exact.

### Each model scores exactly the same candidates

Different greedy decisions change subsequent points. To isolate the ranking question we also replay every model on the complete cycle-generated list per example, with the same 53 coarse plus 12 updated angles or the same 64 grid plus 12 updated scalar angles. Here the minimum score wins, so the cycle can differ from its last iterate. The 53-only and 64-only cuts are in A1.shared_53 and A1.shared_64. The reference path carries information from the nonlinear model. In particular the 65-point list need not be closed under sign reversals. A symmetric score on such a list may inherit orientation from candidate generation. The own-path experiment is the relevant test of standalone recovery.

**Shared four-dimensional candidates**

| Method | B45 | B10 | M10 | F45 | F10 | Sign | TV plug-in | K₂ at 4 / 7 / 10 dB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mean filter | 65.17 | 30.24 | 37.70 | 13.55 | 5.08 | 71.39 | 0.4278 | 1.25 / 0.67 / 0.30 |
| Gaussian, blocks, zero | 98.64 | 94.65 | 95.25 | 96.17 | 86.63 | 98.80 | 0.9759 | 21.25 / 13.44 / 6.08 |
| Gaussian, frame, mean | 93.85 | 84.18 | 87.08 | 81.19 | 71.48 | 94.12 | 0.8824 | 11.08 / 6.89 / 3.41 |
| Gaussian, blocks, mean | 97.42 | 92.80 | 94.12 | 92.96 | 83.78 | 97.57 | 0.9514 | 18.44 / 11.82 / 5.59 |
| Gaussian, frame, zero | 93.78 | 83.78 | 86.74 | 81.02 | 70.59 | 94.05 | 0.8810 | 10.99 / 6.98 / 3.35 |
| Cycle | 99.89 | 98.89 | 98.89 | 99.64 | 95.99 | 100.00 | 1.0000 | 37.82 / 27.07 / 14.02 |

**Shared single-coordinate candidates**

| Method | B45 | B10 | M10 | F45 | F10 | Sign | TV plug-in | K₂ at 4 / 7 / 10 dB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mean filter | 46.88 | 18.61 | 27.47 | 8.65 | 0.18 | 61.43 | 0.2286 | 0.27 / 0.18 / 0.09 |
| Gaussian, blocks, zero | 78.88 | 73.08 | 88.50 | 40.20 | 32.26 | 79.10 | 0.5820 | 13.18 / 7.36 / 4.21 |
| Gaussian, frame, mean | 51.07 | 42.69 | 83.38 | 9.00 | 5.79 | 51.27 | 0.0254 | 9.37 / 5.15 / 2.96 |
| Gaussian, blocks, mean | 62.66 | 56.39 | 88.48 | 20.68 | 15.42 | 62.79 | 0.2558 | 12.92 / 7.22 / 4.05 |
| Gaussian, frame, zero | 49.78 | 41.51 | 83.24 | 8.29 | 5.17 | 50.00 | 0.0000 | 9.24 / 5.19 / 2.97 |
| Cycle | 98.17 | 97.62 | 98.11 | 93.85 | 92.07 | 98.55 | 0.9710 | 31.25 / 26.36 / 17.80 |

**Candidate generation itself can convey the sign.** The independent Gaussian obtains 49.62% sign accuracy on its own four-block search and 98.80% on the cycle list. If every point on the latter list were paired with its opposite for the target block, the two minima of the independent score would tie by construction. The ranker alone cannot explain the 98.80%.

The direct template gives weak orientation. The frame Gaussian improves joint 45° success over independent zero-mean blocks, with only a small change in marginal sign accuracy. Correlated decisions can make entire frames succeed or fail together. The nonlinear receiver exceeds the tested Gaussian fits on its own path. These comparisons leave model misspecification, finite training data, regularization, side information and optimization as possible contributors. They cannot identify a unique higher-order statistic or establish a semantic explanation.

## A2 • Protocol-consistent intervention and negative controls

For each SNR, subtract the fixed training mean μ and transmit X′ = c(X−μ) with c = 64 / ‖X−μ‖₂. Replaying the original channel generator couples the same physical phases and AWGN to each intervention. The receiver evaluates the original normalized cycle on u / c̄ + μ, then subtracts μ from its normalized output and re-powers the result. The same inverse precedes final RGB decoding. The only new scalar c̄ is the training mean of c, approximately 1.0005. The individual c never enters the receiver. Clean re-powered energy is 4,096 to FP32 accuracy.

**Template power in percent, intact → re-powered**

| Sample | 4 dB | 7 dB | 10 dB |
| --- | --- | --- | --- |
| Fitting images | 0.07278 → -0.02858 | 0.06820 → -0.02858 | 0.06652 → -0.02858 |
| COCO | 0.05881 → 0.00724 | 0.05539 → 0.00792 | 0.05411 → 0.00825 |
| ImageNet | 0.03595 → 0.03935 | 0.03160 → 0.03757 | 0.03011 → 0.03699 |
| Kodak | 0.56368 → 0.46593 | 0.54715 → 0.45143 | 0.53703 → 0.44381 |
| All held-out | 0.06256 → 0.03006 | 0.05935 → 0.03021 | 0.05794 → 0.03019 |

For n source images, U = 100(‖ΣXᵢ‖² − Σ‖Xᵢ‖²)/[(n−1)Σ‖Xᵢ‖²]. The training residuals share their fitted mean. Their naive squared mean power is below 0.000001%, and the negative training U value follows mechanically from centering. It is not an independent estimate. The **held-out** pooled U value is about 0.030%, small but nonzero. Finite training-mean error, domain differences and noisy small-sample estimates matter here, particularly for 24 Kodak images. The pooled value includes cross-domain pairs. The original mean estimate is SNR-specific, not conditioned on continuous RMS. This experiment tests dependence on that fitted template and cannot rule out all side-information-dependent means.

**Reconstruction and phase by SNR**

Mean RGB PSNR across all 1,122 transmissions was **26.547 dB intact and 26.550 dB after re-powering**. Both had four F45 failures. F10 successes changed from 1,037 to 1,032. There was one wrong-sign block after re-powering and none intact. Neither condition had a ≥135° error.

| dB | Mode | PSNR | P05 | F45 | F10 | Sign | TV plug-in | K₂ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | Intact | 25.567 | 20.041 | 99.20 | 88.77 | 100.00 | 1.0 | 30.884 |
| 4 | Re-powered | 25.575 | 20.078 | 99.20 | 88.50 | 99.93 | 0.99866 | 30.534 |
| 7 | Intact | 26.732 | 21.254 | 100.00 | 94.65 | 100.00 | 1.0 | 19.602 |
| 7 | Re-powered | 26.733 | 21.253 | 100.00 | 94.39 | 100.00 | 1.0 | 19.822 |
| 10 | Intact | 27.342 | 21.705 | 99.73 | 93.85 | 100.00 | 1.0 | 9.097 |
| 10 | Re-powered | 27.342 | 21.706 | 99.73 | 93.05 | 100.00 | 1.0 | 9.101 |

**Re-powered minus intact**, paired percentile bootstrap with 5,000 resamples of images within dataset, keeping the three SNRs together, seed 12027. The intervals describe sampling variation on this diagnostic set.

| Paired quantity | Estimate | 2.5% | 97.5% |
| --- | --- | --- | --- |
| PSNR (dB) | 0.003 | -0.0181 | 0.0215 |
| F45 (pp) | 0.0 | -0.2674 | 0.2674 |
| F10 (pp) | -0.4456 | -1.1586 | 0.2674 |

**Symmetry controls**

| Method | B45 | B10 | M10 | F45 | F10 | Sign | TV plug-in | K₂ at 4 / 7 / 10 dB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Intact | 99.89 | 97.97 | 97.97 | 99.64 | 92.42 | 100.00 | 1.0000 | 30.88 / 19.60 / 9.10 |
| Re-powered | 99.89 | 97.84 | 97.84 | 99.64 | 91.98 | 99.98 | 0.9996 | 30.53 / 19.82 / 9.10 |
| F₊, 64-grid | 49.42 | 47.35 | 95.01 | 5.44 | 4.81 | 49.80 | -0.0040 | 17.45 / 13.32 / 8.65 |
| Hidden, physical | 49.26 | 48.28 | 97.88 | 5.08 | 4.90 | 49.38 | -0.0125 | 25.46 / 19.20 / 9.51 |
| Hidden, composite | 99.69 | 97.88 | 97.88 | 99.11 | 92.25 | 99.91 | 0.9982 | 25.46 / 19.20 / 9.51 |

For one target block, T negates its 2,048 real coordinates. The scoring control replaces the projector by F₊(u) = [F(u)+TF(Tu)]/2. Then F₊(Tu) = TF₊(u), so the residual norm is unchanged. Both members of every opposite pair use literal sign multiplication on the same input, avoiding trigonometric roundoff. The maximum observed absolute difference was zero. The blind 64-point single-coordinate grid uses the first representative of tied solutions and no refinement for this control. The symmetry is a property of the score. It does not destroy information in the intact observations.

In the distribution control each transmitted block receives an independent hidden Rademacher sign. The receiver sees no signs. Replacing φ_b by φ_b+π just exchanges the two equally likely transmitted signs, including conditional on RMS. Thus the physical half-turn laws coincide exactly. The blind receiver achieves 49.38% physical sign accuracy while retaining 97.88% M10. Redefining the target to include the sign recovers 99.91% sign accuracy, an audit of the target distinction. The modulo-π errors agree sample by sample.

The [earlier verification](../../../tracks/track5_codecpilot_clincher/phase_analysis/gpu_verification_results.json) supplies a separate Q4 check. Disabling RGB clipping changed the true-prefix mean flip margin from 0.047706 to 0.047712 with 100% positive margins in both cases. Fixed training RMS gave 99.89% positive margins. These are previous true-prefix checks. They do not guarantee equality of blind search or RGB performance across normalization protocols.

## A3 • Content and distribution shift

On the same 200 COCO images and three SNRs, the permutation reverses the order of the four latent quadrants without rotating their interiors. This preserves the pooled samples while changing their spatial positions. The mosaic uses Track 3’s seeded permutation without replacement in each position, with four distinct donors in each frame. Each position retains its empirical marginal exactly. Its scalar RMS is the square root of the mean squared donor RMS. No additional re-powering is applied because that would change the block samples. Mean energy remains 4,096, with frame standard deviation 611.91 for mosaics. The channel seeds and search are unchanged.

| Regime | J at truth, 4 / 7 / 10 dB | B45 | F45 | F10 | ≥135° | Sign | TV plug-in | K₂, 4 / 7 / 10 dB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Intact | 0.13313 / 0.06037 / 0.02897 | 99.88 | 99.67 | 93.83 | 0.00 | 100.00 | 1.0 | 30.44 / 21.28 / 9.66 |
| Permutation | 0.14330 / 0.06752 / 0.03397 | 99.12 | 97.67 | 89.00 | 0.75 | 99.21 | 0.9842 | 23.00 / 16.19 / 8.98 |
| Mosaic | 0.15523 / 0.07738 / 0.04202 | 98.42 | 93.83 | 85.00 | 0.79 | 98.75 | 0.975 | 19.99 / 12.95 / 8.44 |

Mean true-phase J rose from 0.07416 to 0.08160 and 0.09154. Frame failures rose from 2 to 14 and 37 out of 600. Sign recovery remained strong when neighboring blocks came from different images. That supports substantial local polarity cues. The loss of coherence also matters, but these interventions change the cycle’s input distribution. The mosaic additionally changes the association between content, power and one scalar RMS. These contrasts cannot assign the entire loss to seams.

## A4 • Signed margins, divergence and landscape data

Write F₋(u) = [F(u)−TF(Tu)]/2. Orthogonality of T gives

    J(Tu) − J(u) = (‖F₊−u−F₋‖² − ‖F₊−u+F₋‖²)/8192
                  = −4 ⟨F₊−u, F₋⟩ / 8192.

The maximum absolute error in this identity across the evaluated pairs was 1.27e-07. For each target the margin uses its true phase and a fixed context for the other three angles. Random contexts use independent uniform angles per target. The target decision separately scans all eight grid angles under that same context. A true context is an oracle diagnostic. Zero and random contexts use no neighbor truth. We also join the margins to actual fully blind 0123, 0123 plus Adam and RevisitFlip2 results on exactly the same blocks. A zero context reproduces a first decision, not every later step of a sequential scan.

| Other angles | Mean margin | Positive (%) | 8-way errors | 0123 coarse errors | 0123 Adam errors | Revisit errors |
| --- | --- | --- | --- | --- | --- | --- |
| True_Prefix | 0.047706 | 100.00 | 1 | 56 | 56 | 0 |
| Zero_Init_Prefix | 0.062988 | 98.86 | 81 | 56 | 56 | 0 |
| Random_Prefix | 0.062801 | 98.84 | 84 | 56 | 56 | 0 |

Each cell below gives **block count / context-specific 8-way wrong-sign % / blind 0123 wrong-sign % / blind 0123 plus Adam wrong-sign %**. Endpoints on the right are excluded. Empty bins have no rate. The JSON includes all counts, mean margins, single-coordinate errors and RevisitFlip2 rates.

| Margin interval | True | Zero | Random |
| --- | --- | --- | --- |
| [−∞, -0.02) | — | 12 / 91.67 / 66.67 / 66.67 | 10 / 90.00 / 40.00 / 40.00 |
| [-0.02, -0.01) | — | 13 / 92.31 / 46.15 / 46.15 | 10 / 100.00 / 60.00 / 60.00 |
| [-0.01, 0) | — | 26 / 73.08 / 61.54 / 61.54 | 32 / 71.88 / 25.00 / 25.00 |
| [0, 0.005) | 7 / 0.00 / 42.86 / 42.86 | 28 / 32.14 / 28.57 / 28.57 | 35 / 37.14 / 8.57 / 8.57 |
| [0.005, 0.01) | 30 / 0.00 / 23.33 / 23.33 | 51 / 11.76 / 9.80 / 9.80 | 47 / 19.15 / 6.38 / 6.38 |
| [0.01, 0.02) | 224 / 0.45 / 8.48 / 8.48 | 151 / 7.28 / 3.97 / 3.97 | 162 / 6.17 / 5.56 / 5.56 |
| [0.02, 0.03) | 584 / 0.00 / 2.23 / 2.23 | 323 / 2.79 / 0.93 / 0.93 | 294 / 1.70 / 2.38 / 2.38 |
| [0.03, 0.04) | 857 / 0.00 / 0.70 / 0.70 | 441 / 0.23 / 0.23 / 0.23 | 422 / 0.95 / 2.13 / 2.13 |
| [0.04, 0.05) | 930 / 0.00 / 0.54 / 0.54 | 584 / 0.51 / 0.34 / 0.34 | 605 / 0.17 / 0.50 / 0.50 |
| [0.05, 0.06) | 800 / 0.00 / 0.00 / 0.00 | 610 / 0.00 / 0.16 / 0.16 | 629 / 0.00 / 0.16 / 0.16 |
| [0.06, 0.08) | 766 / 0.00 / 0.39 / 0.39 | 1067 / 0.00 / 0.00 / 0.00 | 1082 / 0.00 / 0.18 / 0.18 |
| [0.08, 0.1) | 231 / 0.00 / 0.00 / 0.00 | 666 / 0.00 / 0.00 / 0.00 | 654 / 0.00 / 0.00 / 0.00 |
| [0.1, ∞) | 59 / 0.00 / 0.00 / 0.00 | 516 / 0.00 / 0.00 / 0.00 | 506 / 0.00 / 0.20 / 0.20 |

The mean margin increased when the neighboring estimates were unaligned, but the negative tail also grew. All true-context margins were positive. A different grid angle could still beat both members of that pair, as happened in one eight-way sign decision. With zero neighbors the context-specific search made 42 wrong-sign decisions among 51 negative margins (82.35%) versus 39 among 4,437 nonnegative margins (0.88%). Under random neighbors the counts were 42/52 and 42/4,436. The zero-context negative tail covered 30 of the 56 **block** sign errors on the blind 0123 path. The count of 56 **frame** failures at 45° happens to be equal and uses a different threshold. Zero-context margins are informative about vulnerability even though later coordinate updates change the context. The margin uses truth and cannot be computed as given during blind reception.

### Hyvärinen check

For the 2D mixture the three component weights are (0.57, 0.28, 0.15), the means are (1.4, 0.2), (−1, 0.9), (−0.6, −1.2), common per-coordinate variance τ = 0.4 and noise variance v = 0.3. Let m and V be the mean and covariance of the component centers under responsibilities computed with variance τ+v. The exact posterior is F = (τu+vm)/(τ+v), with div F = 2τ/(τ+v) + v tr(V)/(τ+v)². For s = (F−u)/v and n real dimensions,

    (v²/n)(‖s‖² + 2 div s) = J + (2v/n) div F − 2v.

FP64 automatic differentiation checked the pointwise identity to 2.2 × 10⁻¹⁴. Tensor-product Gauss–Hermite quadrature with 100 nodes per axis per component checked the expected corrected gap against v²/n times the mean squared score-field difference at 0°, 15°, 45°, 90°, 135° and 180°. Maximum error was below 5 × 10⁻¹⁰. This validates the formula for an exact posterior. SwinJSCC is an approximate cycle of unknown score error.

We replayed all 4,096 FP16 scores for each of the 56 original coarse failures and verified the signed grid gaps against the reference to 10⁻⁶. The lowest eight candidates by J form a truth-free shortlist. A correct point occurs on 56 lists and both classes occur on 50. We independently evaluated J in FP32, with TF32 disabled, and ranked by J + mean(zᵀ[F(u+tz)−F(u−tz)]/(2tn))/ρ using eight independent Rademacher vectors shared by all candidates in a frame and t = 0.01. The diagnostic list adds any missing original best good or best bad point using truth, exclusively to inspect contrasts. Missing classes give null margins. Counts below use the uncorrected FP32 top eight as the reference.

| FP32 score | Correct / 56 | Rescued | Harmed |
| --- | --- | --- | --- |
| top8_J | 54 | 0 | 0 |
| top8_Jcorr | 56 | 2 | 0 |
| top8_Jcorr4 | 56 | 2 | 0 |
| diagnostic_J | 54 | 0 | 0 |
| diagnostic_Jcorr | 56 | 2 | 0 |

**Both original scoring misses, COCO at 4 dB.** Δ is best bad score minus best good score. Only the first numerical column spans the entire grid. Subsequent columns use the same top eight.

| Image | Δ grid | Δ J | Δ corrected | 4 probes | t = 0.005 |
| --- | --- | --- | --- | --- | --- |
| 169 | -0.004036 | -0.004029 | 0.006014 | 0.006430 | 0.006018 |
| 198 | -0.003556 | -0.003577 | 0.009413 | 0.009449 | 0.009455 |

The two original misses moved to the correct side under eight probes. Four probes and the smaller step agreed on the sign in both cases. No selection changed from correct to wrong across the 56 lists. These are conditional results on preselected failures with unusually strong candidate coverage. They do not establish that corrected full-grid search succeeds, that two rescues will generalize, or that the compute cost is justified in a blind system.

### Main Figure 2 and reproducibility

The positive example has Δ = +0.007659. Its first successful point on the recorded path is the last reverse update. The negative example has Δ = −0.004036 and the path remains outside the correct region through refinement. A two-dimensional minimum is conditional on the fixed coordinates. The grid gap is computed in four dimensions and need not have the same interpretation on either slice.

A4.landscapes contains COCO 4 dB index 0 (positive grid gap, still incorrect after Flip2 and rescued on revisit) and index 169 (negative gap). Image indices start at zero. Each has two 65 × 65 matrices, initial.J with the last two estimates at zero and true.J with them at truth. Rows vary a₀−φ₀ and columns vary a₁−φ₁ on axis_rad = −π + 2πj/65 for j = 1,…,65. This half-open sampling includes π and misses exactly zero. exact_0_pi supplies the four exact 0/π intersections. minimum_ij indexes the slice, while grid_min_q holds the original four-dimensional grid winner in units of π/4. path_error_rad and path_J cover zero, four forward decisions, Flip2, three reverse decisions and 12 updates. Projecting this path onto a fixed slice changes the last two angles. Its actual costs need not lie on the plotted surface.

The numerical release is [phase_ref_r2a_mechanism.json](../../../results/phase_ref_r2a_mechanism.json). A1–A4 hold the tables and figure data. audit.frame_order describes the concatenated records. Each group is in original image order, with block order TL, TR, BL, BR. A3 arrays contain only the first 600 transmissions. The shared scalar list consists of 64 uniform grid points followed by audit.single_Adam_rad. audit.pool_four_rad holds the four-dimensional lists. A4.signed_m_pi has shape [1122,4,3] in A4.prefix_order. The model margins in audit use their own score units. Probe arrays are normalized by real dimension. No training codewords or RGB files are included.

Run the following from this directory on the specified dedicated GPU. The wrapper pins physical GPU 1, redirects caches here and uses the supplied offline interpreter. The long passes resume local checkpoints. Use a fresh local cache when changing model or search code.

```bash
for script in power.py core.py axis.py low.py divergence.py audit.py reporting.py verify.py
do
    bash run.sh "$script" || exit 1
done
```
