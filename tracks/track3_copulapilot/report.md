# CopulaPilot on frozen SwinJSCC

## Main finding

The learned dependence term helped when packets came from one image. Across 1,990 quarter-turn transmissions, it raised block accuracy from **69.28% to 76.93%** and exact four-packet recovery from **29.30% to 71.51%**. The paired mean PSNR gain was **+5.35 [+4.71, +5.98] dB** with a 95% interval. Shuffling the same received packets across images reversed the block gain to -8.08 [-9.32, -6.87] percentage points.

The strongest discrete receiver was cycle consistency, with 98.07% block accuracy and 25.89 dB PSNR. It used 13 frozen decode–encode evaluations per image. The direct classifier also outperformed Full on discrete block accuracy. Under continuous drift, refined Full reached 19.52 dB and the classifier reached 19.24 dB. Large sign errors still dominated Full’s absolute phase RMSE.

## Physical model and splits

The official DIV2K SwinJSCC w/ SA&RA checkpoint was loaded in evaluation mode with all parameters frozen. Each image was separately encoded at 1, 4, 7, 10 and 13 dB with the first 32 channels of the supplied nested order. The complex value in channel m was x[2m] + j x[2m+1]. Every cached image passed the real mean-square check of 0.5 within 1e−5. Complex power averages one **over the image and channels**. Individual channels have different powers.

Four spatial quadrants in TL, TR, BL, BR order experience independent constant phases. The receiver sees r_g = exp(jφ_g) z_g + n_g, with independent circular complex noise of power 10^(−SNR/10). With 16 complex channels and stride 16, packet length is **16 × (H/32) × (W/32)**. This gives 1,024 symbols at 256 px and 4,096 at 512 px. The smaller counts in the task are incompatible with all 32 real channels and four quadrants. A separate 256-symbol measurement below uses a 4×4 subtile per packet.

Zero phase pilots were used. All methods know the nominal SNR. The shared decoder uses the original per-image RMS normalization gain, also available to cycle consistency. The other phase estimators never see that gain. This setup measures blind phase synchronization given the codec’s gain convention. It does not demonstrate recovery of an unknown amplitude.

* COCO train2017 supplied 3,500 images for receiver fitting, with the first 3,000 used for moment diagnostics. COCO val2017 supplied 200 held-out images. The shared loader uses seed 42, square center cropping and resizing to 256.
* ImageNet300 supplied the first 150 images for λ calibration and the remaining 150 for testing. Kodak24 uses both 256 and 512 center crops of the same 24 originals. No model was refit at 512.
* A and C each use 398 image views at five SNRs. B uses the same views at 4, 7 and 10 dB, giving 1,194 transmissions. Each primary condition uses one seeded phase/noise realization per image shared across receivers.

## Are the latents Gaussian?

| dB | Skew | Excess | P₂ | P₄ | Pooled M4 | SD | Ratio | RMSE 1024 | RMSE 256 |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.037 | 2.082 | 0.125 | 0.260 | 0.174 | 0.944 | 0.184 | 23.38 | 24.49 |
| 4 | 0.036 | 2.097 | 0.110 | 0.257 | 0.185 | 0.800 | 0.232 | 22.54 | 23.79 |
| 7 | 0.036 | 2.111 | 0.106 | 0.249 | 0.172 | 0.740 | 0.232 | 22.21 | 23.52 |
| 10 | 0.037 | 2.092 | 0.103 | 0.242 | 0.169 | 0.697 | 0.243 | 21.98 | 23.25 |
| 13 | 0.037 | 2.061 | 0.103 | 0.237 | 0.162 | 0.667 | 0.243 | 21.84 | 23.25 |

Each SNR uses 768,000 spatial samples per channel. Skew and excess are mean absolute standardized skewness and excess kurtosis across 32 real components. P₂ and P₄ are means of the magnitudes of uncentered E[z²] and E[z⁴] across 16 complex channels. The JSON also provides centered pseudo-covariance, power, means, standard deviations and all individual channel moments. Pooled M4 is the magnitude of the mean of the noisy packet statistic at zero phase, SD is its complex root-mean-square deviation over 12,000 packets, and ratio is magnitude divided by SD. The last columns are modulo-90° RMSE in degrees.

The marginals are nearly symmetric but heavy-tailed, with excess kurtosis around two. Both channel anisotropy and nonzero fourth moments remain. Packet variation dominates the pooled fourth moment. A uniformly random residual in [−45°, 45°] would give 25.98° RMSE. The 256-symbol diagnostic approaches this value. More fundamentally, multiplying by j leaves every fourth power unchanged. Thus **no statistic of fourth powers alone can identify the quarter-turn branch** under a uniform prior and circular noise. The tested receiver uses the principal argument of mean(r⁴) divided by four, with no oracle branch choice.

## Receiver training and inference

All three independent networks used 2,200 AdamW updates, batch size 128, seed 327, a one-cycle schedule with peak learning rate 0.0015 and weight decay 0.005. Each update samples one of the five SNRs, distinct training images and fresh noise.

* **Marginal** has 172,996 parameters in four disjoint groups of 2D convolutions, SiLU and global average pooling. Balanced logistic loss contrasts true noisy packets with independent uniform continuous rotations of those same packets. Its ideal logit is log p_g minus log of the rotation-averaged density. The denominator is constant along a phase orbit.
* **DepOnly** has 223,393 parameters. Each directed seam supplies complex channel cross-products from adjacent edge vectors, normalized edge vectors and whole-block means. Two ConvNeXt-style residual layers mix the four seams with circular depthwise convolutions and channel MLPs. SNR and seam orientation are covariates. Positives contain four unrotated noisy quadrants from one image. Negatives use four distinct cyclic offsets within a randomized batch. This preserves every noisy packet exactly once per location for each class. No phase-rotated negatives or phase labels enter this loss.
* **Full** scores C + λ Σ M_g. ImageNet dev selected λ = 1 from nine powers of two between 1/16 and 16 by total correct blocks, with exact tuples as tie-breaker. All 256 joint hypotheses are scored together per image. Each marginal logit is reused across compatible states. Cross-products rotate by the difference of the two trial angles. The accelerated computation was checked against explicit derotation of all 256 states at 7 dB for each test set.
* **Supervised** has 252,772 parameters, a spatial CNN over the reassembled lattice and four pooled four-way outputs. Its cross-entropy training sees only independent quarter turns. **Cycle** starts at zero and sweeps once through TL, TR, BL, BR. It minimizes full-frame normalized latent MSE after decoding and re-encoding at each of four candidate angles, reusing the current residual. No training or clean image reference is used in that search.

With exact densities, log p_joint = log(p_joint / ∏ p_g) + Σ log p_g. The ideal balanced discriminator on raw packets targets the first term. This implementation estimates a ratio **in a compressed feature space**. Equal packet marginals eliminate single-packet class cues in the training pairs. They do not prove that the fitted score contains only semantic information. Seam continuity, texture and common normalization can also contribute. The coherence classifier attained pooled AUC 0.9818 on true-phase noisy test tuples versus their shuffles.

All dependence features are invariant to common phase, so DepOnly fixes the first estimated phase at zero by tie-breaking. Under independent uniform quarter turns, even perfect relative synchronization gives only 25% expected exact recovery in this convention. Chance without relative information is 1/256 for a tuple and 1/64 for relative alignment.

## Metrics

Block success requires wrapped absolute error below 45°. Tuple success requires four successes together. For discrete slips these correspond to exact nearest-grid decisions. Relative accuracy requires the four residuals, rounded to quarter turns, to coincide modulo four. For continuous phases these are tolerance metrics. The JSON additionally reports accuracy of pairwise differences across the six edges of the complete graph, absolute MAE, modulo-180° RMSE, half-turn error rate and the fraction within 10°. Reported phase RMSE takes the square root after averaging squared principal errors over packets.

The shared ImageEvaluator computes per-image PSNR, SSIM, MS-SSIM, LPIPS-Alex and DINOv2 with registers cosine similarity. Lower LPIPS and phase errors are better. Other image scores increase with quality. Duplicate phase estimates for an image share a single decode and evaluation.

## A · Independent quarter turns

| Receiver | Block | Tuple | Relative | RMSE ° | PSNR dB | SSIM | MS-SSIM | LPIPS ↓ | DINO ↑ |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Uncorrected | 25.62% | 0.55% | 1.91% | 108.9 | 10.67 | 0.3494 | 0.2570 | 0.6067 | 0.2243 |
| Oracle CSI | 100.00% | 100.00% | 100.00% | 0.0 | 26.43 | 0.7658 | 0.9317 | 0.2466 | 0.7689 |
| M4 | 25.62% | 0.55% | 1.91% | 103.9 | 10.78 | 0.3477 | 0.2608 | 0.6098 | 0.1965 |
| Cycle | 98.07% | 95.13% | 95.18% | 18.9 | 25.89 | 0.7553 | 0.9139 | 0.2570 | 0.7595 |
| Marginal | 69.28% | 29.30% | 32.11% | 99.6 | 16.26 | 0.5463 | 0.5599 | 0.3842 | 0.5755 |
| DepOnly | 25.75% | 17.69% | 68.19% | 108.2 | 12.83 | 0.3560 | 0.3031 | 0.5973 | 0.2504 |
| Full | 76.93% | 71.51% | 89.60% | 86.2 | 21.61 | 0.6097 | 0.7062 | 0.3400 | 0.6343 |
| Supervised | 92.25% | 76.08% | 76.38% | 49.5 | 23.47 | 0.7081 | 0.8351 | 0.2816 | 0.7212 |

DepOnly recovered the relative tuple on 68.19% of transmissions. Full lifted relative recovery to 89.60%. The most common ambiguity after marginal scoring is sign. A half-turn accounts for 30.55% of all marginal packet estimates. Full often resolves these errors together, which explains how tuple and block accuracy can move by very different amounts.

## B · Continuous drift

| Receiver | Block | Tuple | Relative | RMSE ° | PSNR dB | SSIM | MS-SSIM | LPIPS ↓ | DINO ↑ |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Uncorrected | 25.23% | 0.75% | 1.84% | 103.9 | 10.67 | 0.3470 | 0.2572 | 0.6065 | 0.1941 |
| Oracle CSI | 100.00% | 100.00% | 100.00% | 0.0 | 26.74 | 0.7753 | 0.9400 | 0.2373 | 0.7901 |
| M4 | 25.52% | 0.84% | 1.84% | 105.1 | 10.64 | 0.3478 | 0.2573 | 0.6050 | 0.2081 |
| Supervised | 80.44% | 46.65% | 46.98% | 62.4 | 19.24 | 0.6099 | 0.7192 | 0.3664 | 0.5812 |
| Marginal refined | 62.63% | 19.68% | 23.20% | 106.1 | 14.39 | 0.4975 | 0.4804 | 0.4186 | 0.5393 |
| Full refined | 68.15% | 61.06% | 86.43% | 97.6 | 19.52 | 0.5429 | 0.6199 | 0.3832 | 0.5893 |

Each burst has a single independent uniform phase on [0, 2π). Starting at the best joint grid point, each refined receiver takes 20 Adam ascent steps on the four angles at learning rate 0.12, retaining the highest-scoring iterate per image. Full uses the same calibrated λ. Gradient updates affect only angles. The supervised output stays on the four-way grid. Continuous drift is unseen as a supervised class target, although the marginal density estimator **does see continuous rotations as negatives**.

The objective increased on every matched continuous transmission. The smallest measured Full score increase was 0.375. Yet Full’s absolute phase RMSE **worsened from 90.62° to 97.55°**. Moving toward a sharp mode near the opposite sign can improve alignment modulo 180° while amplifying a large absolute error.

Full’s fraction within 10° moved from 15.03% on the coarse grid to 53.31% after refinement, versus 20.33% for the classifier. Full’s modulo-180° RMSE was 9.74°, while 31.60% of errors were nearest a half-turn. The classifier has lower absolute RMSE. Any four-way grid receiver under uniform drift has at least 25.98° RMSE even with perfect nearest-bin selection.

The PSNR comparison with the discrete classifier depends on the source distribution. Full minus Supervised was +1.35 [+0.40, +2.31] dB on COCO and -0.71 [-1.86, +0.48] dB on ImageNet. These paired estimates offer limited support for a general advantage across datasets.

## C · Cross-image falsification

| Receiver | Block | Tuple | Relative | RMSE ° | PSNR dB | SSIM | MS-SSIM | LPIPS ↓ | DINO ↑ |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Uncorrected | 25.62% | 0.35% | 1.71% | 108.9 | 10.32 | 0.3381 | 0.2330 | 0.6088 | 0.2662 |
| Oracle CSI | 100.00% | 100.00% | 100.00% | 0.0 | 23.15 | 0.7369 | 0.9013 | 0.2885 | 0.5475 |
| Marginal | 69.28% | 22.51% | 23.37% | 99.6 | 14.23 | 0.5288 | 0.5267 | 0.4041 | 0.4549 |
| DepOnly | 24.87% | 0.50% | 2.16% | 109.7 | 10.19 | 0.3326 | 0.2248 | 0.6122 | 0.2640 |
| Full | 61.21% | 13.37% | 15.48% | 111.2 | 12.65 | 0.4720 | 0.4297 | 0.4398 | 0.4214 |

Each composite receives its four noisy packets from distinct source images. Each location uses a permutation of A’s packets, including their original phases and noise, which is distributionally equivalent to shuffling before transmission. The marginal network was rerun. **Every marginal prediction matched its permuted A prediction exactly** across all 20 cells. Grouping into tuples changes, so tuple accuracy can change. Decoding restores each source packet’s own gain and compares with the corresponding RGB quadrant mosaic. The decoder sees artificial seams and contexts, even under oracle CSI. Image comparisons should therefore stay within C.

DepOnly’s relative accuracy fell to 2.16%, compared with 1.5625% chance. In 16 further paired phase-only runs using the same images with fresh noise, phases and permutations, mean relative success was 68.12% intact and 1.99% shuffled (between-run SD 0.30 pp). Shuffled DepOnly block and tuple means were 25.19% and 0.52%. This is a large collapse with a small residual above the random relative benchmark. Exact chance is not established.

Full’s mean block gain over Marginal changed from +7.93 pp to -7.65 pp in these replications. The positive pooled gain disappeared and became a penalty. A claim of an exact 100% loss in every condition would be too strong. These replications characterize channel and shuffle variability on fixed images, without independent training runs.

## Paired uncertainty

| Regime | Baseline | Block Δ pp | Tuple Δ pp | PSNR Δ dB | RMSE Δ ° |
|:---|---:|---:|---:|---:|---:|
| A | Marginal | +7.65 [+5.60, +9.66] | +42.21 [+38.34, +46.08] | +5.35 [+4.71, +5.98] | -13.34 [-17.23, -9.50] |
| A | Supervised | -15.31 [-18.39, -12.35] | -4.57 [-8.54, -0.70] | -1.86 [-2.51, -1.21] | +36.75 [+30.82, +42.60] |
| A | Cycle | -21.13 [-24.46, -17.96] | -23.62 [-27.59, -19.75] | -4.28 [-4.99, -3.59] | +67.29 [+60.84, +73.74] |
| B | Marginal refined | +5.53 [+3.33, +7.73] | +41.37 [+37.52, +45.14] | +5.13 [+4.52, +5.73] | -8.60 [-12.04, -5.30] |
| B | Supervised | -12.29 [-15.47, -9.15] | +14.41 [+10.30, +18.43] | +0.28 [-0.39, +0.96] | +35.14 [+30.04, +40.14] |
| C | Marginal | -8.08 [-9.32, -6.87] | -9.15 [-11.41, -6.93] | -1.58 [-1.86, -1.31] | +11.68 [+9.85, +13.57] |

Entries are Full minus baseline with 95% percentile intervals. B uses refined Full. The shared paired bootstrap uses 3,000 resamples and seed 42 for mean differences within a set. RMSE is recomputed within each draw. Pooled intervals stratify by dataset and preserve both Kodak crops of an original together. Each resampled image row retains all SNRs. Point estimates weight each image view and SNR equally. C intervals are descriptive conditional on the mosaic assignment because different composites reuse quadrants from the same originals. No multiplicity correction was applied.

## Cross-resolution transfer

| Regime | Crop | Marginal block | Full block | Full tuple | Full relative | Full dB | Oracle dB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| A | Kodak 256 | 71.25% | 71.04% | 56.67% | 72.50% | 20.98 | 27.15 |
| A | Kodak 512 | 72.08% | 82.50% | 77.50% | 89.17% | 24.18 | 27.85 |
| B | Kodak 256 | 61.11% | 60.76% | 43.06% | 66.67% | 18.74 | 27.39 |
| B | Kodak 512 | 64.24% | 71.53% | 66.67% | 90.28% | 21.86 | 28.06 |
| C | Kodak 256 | 71.25% | 65.83% | 18.33% | 20.00% | 15.17 | 24.08 |
| C | Kodak 512 | 72.08% | 71.67% | 34.17% | 35.83% | 17.16 | 25.80 |

The 512 crop contains four times as many symbols and covers a different field of view. These paired crops test transfer of the same receivers. They cannot isolate a pure packet-length effect. Kodak has only 24 originals.

## Per-condition results

Paired entries give block accuracy in percent followed by PSNR in dB. The last two columns in A and C are dependence-only tuple and relative accuracies.

### A

| Set | dB | Marginal | Full | Supervised | Cycle | Dep tuple | Dep relative |
|:---|---:|---:|---:|---:|---:|---:|---:|
| COCO | 1 | 69.0 / 14.92 | 77.8 / 19.40 | 86.1 / 19.23 | 90.8 / 21.75 | 15.00% | 55.50% |
| COCO | 4 | 71.2 / 16.13 | 79.2 / 21.28 | 91.2 / 21.80 | 98.5 / 24.63 | 20.00% | 65.00% |
| COCO | 7 | 72.5 / 16.80 | 84.6 / 23.28 | 93.6 / 23.92 | 99.8 / 26.42 | 15.50% | 70.50% |
| COCO | 10 | 73.4 / 17.50 | 80.1 / 22.92 | 93.5 / 24.66 | 99.6 / 27.05 | 19.50% | 75.00% |
| COCO | 13 | 72.9 / 17.41 | 81.0 / 23.24 | 94.4 / 25.03 | 99.5 / 27.38 | 18.00% | 75.50% |
| ImageNet | 1 | 63.7 / 14.03 | 68.0 / 18.47 | 84.5 / 19.24 | 94.5 / 23.25 | 17.33% | 59.33% |
| ImageNet | 4 | 65.5 / 14.90 | 73.3 / 20.37 | 90.8 / 22.38 | 98.5 / 25.39 | 16.67% | 68.67% |
| ImageNet | 7 | 64.3 / 14.86 | 73.3 / 21.29 | 91.8 / 23.71 | 99.7 / 26.75 | 19.33% | 73.33% |
| ImageNet | 10 | 65.2 / 15.61 | 73.0 / 21.59 | 94.5 / 24.88 | 99.8 / 27.53 | 18.00% | 72.00% |
| ImageNet | 13 | 67.2 / 16.07 | 73.2 / 22.02 | 95.2 / 25.85 | 99.3 / 27.53 | 21.33% | 76.67% |
| Kodak 256 | 1 | 66.7 / 16.04 | 62.5 / 17.98 | 86.5 / 20.69 | 92.7 / 22.87 | 8.33% | 37.50% |
| Kodak 256 | 4 | 65.6 / 17.42 | 66.7 / 19.63 | 93.8 / 24.87 | 100.0 / 26.53 | 12.50% | 45.83% |
| Kodak 256 | 7 | 77.1 / 19.31 | 72.9 / 21.73 | 96.9 / 26.22 | 96.9 / 25.84 | 25.00% | 58.33% |
| Kodak 256 | 10 | 77.1 / 20.12 | 77.1 / 22.90 | 97.9 / 27.38 | 100.0 / 28.15 | 16.67% | 54.17% |
| Kodak 256 | 13 | 69.8 / 18.64 | 76.0 / 22.65 | 99.0 / 28.15 | 100.0 / 28.54 | 4.17% | 66.67% |
| Kodak 512 | 1 | 77.1 / 20.09 | 80.2 / 22.49 | 96.9 / 24.83 | 100.0 / 25.97 | 16.67% | 66.67% |
| Kodak 512 | 4 | 70.8 / 18.70 | 86.5 / 24.82 | 99.0 / 27.02 | 100.0 / 27.28 | 20.83% | 70.83% |
| Kodak 512 | 7 | 72.9 / 18.45 | 83.3 / 24.15 | 100.0 / 28.16 | 100.0 / 28.16 | 12.50% | 66.67% |
| Kodak 512 | 10 | 69.8 / 19.01 | 83.3 / 24.85 | 100.0 / 28.74 | 100.0 / 28.74 | 16.67% | 75.00% |
| Kodak 512 | 13 | 69.8 / 19.44 | 79.2 / 24.57 | 100.0 / 29.10 | 100.0 / 29.10 | 20.83% | 79.17% |

### B

| Set | dB | M4 | Marginal refined | Full refined | Supervised |
|:---|---:|---:|---:|---:|---:|
| COCO | 4 | 25.1 / 10.49 | 66.9 / 14.76 | 74.2 / 19.56 | 75.1 / 17.41 |
| COCO | 7 | 24.8 / 10.46 | 65.1 / 14.62 | 72.1 / 20.06 | 82.2 / 19.40 |
| COCO | 10 | 25.9 / 10.49 | 64.8 / 14.57 | 71.6 / 20.45 | 80.0 / 19.20 |
| ImageNet | 4 | 25.8 / 10.19 | 58.5 / 13.30 | 64.7 / 18.48 | 79.8 / 18.94 |
| ImageNet | 7 | 25.7 / 10.66 | 57.5 / 13.29 | 63.0 / 18.70 | 78.7 / 19.15 |
| ImageNet | 10 | 24.7 / 10.46 | 60.0 / 13.65 | 60.7 / 18.62 | 81.5 / 19.84 |
| Kodak 256 | 4 | 29.2 / 12.35 | 60.4 / 15.17 | 54.2 / 16.58 | 85.4 / 20.61 |
| Kodak 256 | 7 | 39.6 / 13.82 | 59.4 / 15.11 | 60.4 / 18.58 | 80.2 / 19.51 |
| Kodak 256 | 10 | 27.1 / 11.53 | 63.5 / 15.47 | 67.7 / 21.06 | 81.2 / 19.66 |
| Kodak 512 | 4 | 20.8 / 11.68 | 64.6 / 17.88 | 74.0 / 21.63 | 93.8 / 23.13 |
| Kodak 512 | 7 | 25.0 / 11.27 | 62.5 / 16.83 | 64.6 / 20.87 | 90.6 / 22.05 |
| Kodak 512 | 10 | 20.8 / 11.19 | 65.6 / 17.71 | 76.0 / 23.07 | 92.7 / 23.40 |

### C

| Set | dB | Marginal | Full | Dep tuple | Dep relative |
|:---|---:|---:|---:|---:|---:|
| COCO | 1 | 69.0 / 13.64 | 59.9 / 12.11 | 0.00% | 0.50% |
| COCO | 4 | 71.2 / 14.35 | 61.6 / 11.90 | 0.00% | 0.50% |
| COCO | 7 | 72.5 / 14.95 | 62.5 / 12.69 | 0.00% | 2.50% |
| COCO | 10 | 73.4 / 15.70 | 62.0 / 12.57 | 0.50% | 2.00% |
| COCO | 13 | 72.9 / 15.02 | 65.2 / 13.07 | 0.00% | 2.50% |
| ImageNet | 1 | 63.7 / 12.43 | 57.0 / 11.48 | 0.67% | 1.33% |
| ImageNet | 4 | 65.5 / 12.97 | 57.3 / 11.72 | 0.67% | 2.00% |
| ImageNet | 7 | 64.3 / 13.02 | 59.0 / 12.59 | 1.33% | 3.33% |
| ImageNet | 10 | 65.2 / 13.01 | 56.5 / 11.29 | 0.67% | 1.33% |
| ImageNet | 13 | 67.2 / 13.25 | 57.2 / 11.77 | 0.67% | 2.00% |
| Kodak 256 | 1 | 66.7 / 15.77 | 60.4 / 14.18 | 0.00% | 0.00% |
| Kodak 256 | 4 | 65.6 / 14.89 | 67.7 / 15.28 | 0.00% | 0.00% |
| Kodak 256 | 7 | 77.1 / 17.14 | 67.7 / 15.64 | 0.00% | 12.50% |
| Kodak 256 | 10 | 77.1 / 17.18 | 63.5 / 14.93 | 4.17% | 8.33% |
| Kodak 256 | 13 | 69.8 / 15.30 | 69.8 / 15.81 | 0.00% | 0.00% |
| Kodak 512 | 1 | 77.1 / 17.08 | 69.8 / 15.84 | 0.00% | 4.17% |
| Kodak 512 | 4 | 70.8 / 16.13 | 70.8 / 16.58 | 8.33% | 8.33% |
| Kodak 512 | 7 | 72.9 / 16.81 | 67.7 / 16.50 | 0.00% | 0.00% |
| Kodak 512 | 10 | 69.8 / 15.85 | 76.0 / 18.65 | 0.00% | 8.33% |
| Kodak 512 | 13 | 69.8 / 15.76 | 74.0 / 18.21 | 0.00% | 8.33% |

## Reproducibility

Run `bash reproduce32.sh` from this directory in the supplied workspace with a fresh k32 cache. The pinned wrapper selects physical GPU 0 and offline dependencies. The 32-channel pipeline uses `cache/k32/` and `checkpoints/k32/`. Prior eight-channel artifacts are separate. Cached stages skip existing outputs, so use a fresh cache for changed weights or settings. The initial fit and phase trials use fixed seeds and CUDA TF32. Small device-dependent numerical differences are possible.

The complete [structured results](../../results/track3_copulapilot.json) contain the selected channel order, moment vectors, calibration counts, training losses, mean cycle residuals after each coordinate, phase diagnostics, all five image scores and paired intervals for each comparison against Full. The primary results use one training seed. A synchronization gain from dependence does not establish that the physical signal is specifically semantic, or that a learned receiver beats decode–encode search.
