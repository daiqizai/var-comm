# When can a frozen codec resolve direction?

**Round 2B · Predictive generalization across codecs, rates and coherence layouts**

**Finding.** Two measurements on aligned calibration images help choose a receiver for a fixed quadrant geometry. Their strongest success is an exact sign-symmetric codec with useful local precision. They overpredict reliability when the joint search has to align mutually interfering blocks. They do not support a universal threshold or a rate-only scaling law.

* **Direction and precision separate.** The odd CNN has zero measured sign gap and 94.8% of blind block errors within 10° modulo π. Only 6.9% of frames have all four absolute errors below 45°. Adding two unit pilots per block for sign decisions lifts that to 96.6% pooled and 99.4% at 4–10 dB. The 1 dB case is a material exception.
* **The ordinary CNN is not uniformly reliable either.** Blind joint success rises from 60.9% at 1 dB to 99.4% at 10 dB. The locked policy achieves 97.3% pooled, versus 84.3% blind. At the same SNRs, Swin reaches 100% on all three 4–10 dB cells but only 76.4% at 1 dB. The VAE’s low local index selects conventional pilots. Blind success is 20.7%, Sign2 reaches 43.7%, and eight conventional pilots per block reach 100% in this sample.
* **Packing matters even at matched rate.** At 7 dB with 1,024 symbols per block, four contiguous tiles give 100/100 successful frames. Stride interleaving gives 81/100 despite larger calibration indices. Under the fixed 512-symbol design, performance improves as G and rate increase together. These results constrain the generalization claim to the tested codec, side information, geometry and receiver.

[Audited per-frame JSON](../../../results/phase_ref_r2b_generalization.json) · [Predictions frozen before test](predictions.json) · [Reproduction script](pipeline.sh)

## Prospective decision audit

The [rule](design.py) compares two mean-to-SD ratios with 1. The flip gap Π measures the score penalty for a wrong sign, and κ measures consistency of local curvature at ±10°. Both use **only ImageNet dev150**. High κ predicts at least 90% of test blocks within 10° modulo π. Both high predict at least 97% of test frames with all absolute errors below 45°. The primary test uses 150 COCO validation images and 24 Kodak images across 1, 4, 7 and 10 dB. The additional sweeps use the same thresholds. The Methods section details channel draws, inference and metric definitions.

| Group | Target | Correct | TP | TN | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B1 | F45 ≥97% | 14/16 | 4 | 10 | 2 | 0 |
| B1 | Mod10 ≥90% | 14/16 | 10 | 4 | 2 | 0 |
| B2 | F45 ≥97% | 8/9 | 5 | 3 | 1 | 0 |
| B2 | Mod10 ≥90% | 8/9 | 5 | 3 | 1 | 0 |
| B3 | F45 ≥97% | 7/14 | 4 | 3 | 7 | 0 |
| B3 | Mod10 ≥90% | 9/14 | 6 | 3 | 5 | 0 |

TP, TN, FP and FN count correct positive, correct negative, false positive and false negative **conditions**. A condition has a fixed codec, rate, SNR and layout. These are descriptive transfer tests with shared images, reused conditions across experiments and only four codec families or variants. The G = 1 B3 control is counted for both layout labels. The rule is much better at screening the B1 and B2 cells than the B3 joint reliability target. No cutoff was refitted.

| Group | Π vs binary | κ vs Mod10 | κ vs K₂ |
| --- | ---: | ---: | ---: |
| B1 | 0.97 | 0.97 | 0.70 |
| B2 | 0.91 | 0.85 | 0.68 |
| B3 | 0.47 | 0.84 | 0.82 |

The entries are descriptive Spearman rank correlations across conditions. In B1 the joint-reliability misses are Swin at 1 dB and the standard CNN at 7 dB. The modulo misses are Swin and the odd CNN at 1 dB. In B2 both targets miss Swin k = 32 at 1 dB. In B3 seven of fourteen forecasts for joint success are false positives. The dev perturbation keeps the other blocks aligned, so it cannot measure the effect of errors in the remaining coordinates during search.

An exploratory calibration bootstrap resampled 150 ImageNet sources 5,000 times and kept their blocks together. Reapplying the locked rule retained the standard CNN policy in 89.0% of resamples at 4 dB and 83.2% at 7 dB. The k = 16 Swin policy at 7 dB repeated only 65.6% of the time. Its κ interval [0.83, 1.12] crosses the cutoff. In contrast, the incorrect Swin k = 32 decision at 1 dB persisted across calibration resamples. That failure points to a mismatch between the probe and the task, beyond threshold uncertainty.

## B1 · Four frozen codecs, same quadrants and receiver

**F45** and **F10** give the percentages of frames with every block within 45° or 10°. **Mod10** gives the percentage of blocks within 10° modulo π. **Binary** uses the 90° half-turn decision boundary. The severe-error column counts individual blocks. Π, κ and Δ > 0 come from dev150. Every other performance measurement comes from the test set. Each row contains 174 frames and 696 blocks. Each codec contributes 696 transmissions over four SNRs.

| Codec | dB | Π / κ | Δ>0 % | Policy | Binary % | TV | K₂ | Mod10 % | ≥135° % | F45 % | F10 % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Swin | 1 | 1.85 / 2.09 | 99.3 | blind | 91.7 | 0.83 | 9.24 | 78.0 | 2.7 | 76.4 | 51.7 |
| Swin | 4 | 2.28 / 2.80 | 100.0 | blind | 100.0 | 1.00 | 33.05 | 97.8 | 0.0 | 100.0 | 92.0 |
| Swin | 7 | 2.49 / 3.31 | 100.0 | blind | 100.0 | 1.00 | 18.03 | 97.8 | 0.0 | 100.0 | 91.4 |
| Swin | 10 | 2.55 / 3.08 | 100.0 | blind | 100.0 | 1.00 | 9.69 | 99.3 | 0.0 | 100.0 | 97.1 |
| Standard | 1 | 0.63 / 4.31 | 84.7 | sign2 | 84.2 | 0.68 | 97.16 | 99.6 | 15.8 | 60.9 | 59.2 |
| Standard | 4 | 0.89 / 4.51 | 93.0 | sign2 | 93.7 | 0.87 | 56.49 | 99.7 | 6.3 | 82.2 | 81.6 |
| Standard | 7 | 1.08 / 4.61 | 97.7 | blind | 98.4 | 0.97 | 29.53 | 100.0 | 1.6 | 94.8 | 94.8 |
| Standard | 10 | 1.18 / 4.59 | 99.8 | blind | 99.9 | 1.00 | 14.45 | 100.0 | 0.1 | 99.4 | 99.4 |
| Odd | 1 | 0.00 / 2.10 | 0.0 | sign2 | 49.4 | -0.01 | 20.51 | 86.6 | 49.1 | 6.3 | 4.6 |
| Odd | 4 | 0.00 / 3.04 | 0.0 | sign2 | 50.1 | 0.00 | 24.71 | 95.3 | 49.7 | 8.0 | 5.7 |
| Odd | 7 | 0.00 / 3.55 | 0.0 | sign2 | 51.1 | 0.02 | 19.96 | 98.0 | 48.7 | 9.2 | 8.0 |
| Odd | 10 | 0.00 / 3.71 | 0.0 | sign2 | 49.3 | -0.01 | 12.34 | 99.4 | 50.7 | 4.0 | 4.0 |
| VAE | 1 | 0.37 / 0.13 | 65.5 | pilot8 | 65.1 | 0.30 | 1.18 | 29.0 | 28.2 | 19.5 | 0.6 |
| VAE | 4 | 0.39 / 0.10 | 70.3 | pilot8 | 73.6 | 0.47 | 0.56 | 30.9 | 18.0 | 19.0 | 0.6 |
| VAE | 7 | 0.41 / 0.03 | 73.0 | pilot8 | 70.7 | 0.41 | 0.22 | 29.9 | 18.2 | 19.0 | 1.7 |
| VAE | 10 | 0.44 / 0.16 | 76.3 | pilot8 | 77.9 | 0.56 | 0.12 | 34.3 | 11.4 | 25.3 | 1.7 |

![Sign scores separate the exact odd ties from Swin, and SD1.5 has much lower local curvature than the three JSCC codecs. High calibration indices do not guarantee successful joint search.](b1_forecasts.png)

**Figure 1.** Each point is one codec × SNR. Marker sizes increase in order 1, 4, 7, 10 dB. Vertical intervals are test source-bootstrap 95% intervals. The vertical dotted lines mark the locked cutoffs. Horizontal guides mark chance at 0.5 and the 90% modulo target. [Editable SVG](b1_forecasts.svg)

### Performance under the predicted policy

| Codec | Blind F45 % | Chosen F45 % | Δ F45 pp | Extra symbols | Chosen PSNR | Known PSNR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| swin | 94.1 [92.5, 95.7] | 94.1 [92.5, 95.7] | 0.0 [0.0, 0.0] | 0.0 | 25.27 [24.65, 25.89] | 25.76 |
| standard | 84.3 [81.0, 87.6] | 97.3 [95.8, 98.4] | 12.9 [10.2, 15.8] | 4.0 | 21.74 [21.33, 22.16] | 22.05 |
| odd | 6.9 [4.9, 8.9] | 96.6 [95.0, 98.0] | 89.7 [87.2, 92.1] | 8.0 | 22.18 [21.76, 22.60] | 22.47 |
| vae | 20.7 [17.0, 24.7] | 100.0 [100.0, 100.0] | 79.3 [75.3, 83.0] | 32.0 | 16.43 [16.13, 16.74] | 16.61 |
 
The chosen policy reaches the 98% frame benchmark in **12 of 16** B1 conditions. The four exceptions are Swin at 1 dB, standard at 1 and 7 dB, and odd at 1 dB. Pilot8 alone passes all 696 frames for each codec using 32 extra symbols per image. Thus the potential benefit of selection here is lower pilot usage in some configurations, with a measurable reliability trade-off. These experiments do not establish superiority at equal bandwidth, energy or compute.

F45 and changes are percentages and percentage points, respectively, with paired source-bootstrap 95% intervals. Extra symbols are averages per frame for the chosen policy. The four SNRs have equal weight. Sign2 augments the existing blind receiver, Pilot8 replaces it. Swin’s predicted blind policy never switches within B1 and misses 41 frames at 1 dB. For the standard CNN, selecting Sign2 at 1 and 4 dB and blind at 7 and 10 dB adds four symbols per frame on average and gains 12.9 points. Always using Sign2 reaches 98.7% for that CNN at a cost of eight symbols. A threshold miss at 7 dB matters even though the binary accuracy there is 98.4%.

| Codec | COCO blind % | Kodak blind % | COCO chosen % | Kodak chosen % |
| --- | ---: | ---: | ---: | ---: |
| Swin | 93.5 | 97.9 | 93.5 | 97.9 |
| Standard | 82.7 | 94.8 | 97.0 | 99.0 |
| Odd | 7.0 | 6.2 | 96.3 | 97.9 |
| VAE | 21.0 | 18.8 | 100.0 | 100.0 |

COCO supplies 600 transmissions per codec, Kodak 96. Kodak’s smaller sample and historical use warrant treating it as a separate stress test.

### What exact odd symmetry proves

Each CNN processes its quadrants with shared weights. In the odd model all signal transformations commute with multiplying any selected quadrant by −1. The scale depends only on squared coordinates, so it is unchanged. For a block sign T and its corresponding image-domain sign U, the centered decoder obeys D(Tu) = U D(u) and the encoder obeys E(Ux) = T E(x). Hence F(Tu) = T F(u), F− = 0, and J(Tu) = J(u). The same argument works for every combination of block flips. This establishes the **score-level proposition B** constructively.

On all four dev conditions the largest measured absolute errors were exactly zero for the global raw encoder, power-normalized encoder, centered decoder and cycle checks. The first quadrant was separately checked at the raw encoder and decoder. The full cycle was checked for every quadrant, with 2,400/2,400 exact score ties. Consequently strict Pr(Δ > 0) is zero and a tie-randomized direction test would score one half. The centered decoder output stayed within [−1,1] without any clipping.

This is **insufficient to establish distribution-level proposition A** for natural images. Centered natural RGB and its negative need not be identically distributed conditional on scale. A different receiver could exploit that asymmetry. The causal statement is about the symmetry engineered into the tested score. The matched architectures change several layers together and do not isolate a single activation’s effect.

There is independent evidence of second-order structure. On normalized clean dev codes, form the complex channel vector at each image and site, subtract its pooled channel mean and compute the Frobenius ratio ‖E[zzᵀ]‖ / ‖E[zzᴴ]‖. For the odd model it ranges from 0.592 to 0.652 across SNR. Nonzero pseudocovariance is compatible with exact sign ambiguity. K₂, a separate receiver-derived witness, ranges from 12.34 to 24.71. The direct Mod10 fraction is 94.8% pooled, with a 95% interval of 93.6–95.9%. At 1 dB it falls to 86.6%. The model is a useful witness because it still reconstructs well when aligned. Mean known-phase PSNR is 22.47 dB versus 22.05 dB for the standard network, a paired advantage of 0.42 [0.38, 0.45] dB.

### Can two sign pilots repair it?

The table compares observed frame success percentages with the perfect-sign coverage of the *actual* blind angle and the expected success after noisy sign correction. Rescues and harms are relative to blind for Sign2, in frames.

| Codec | dB | Blind | Sign coverage | Sign2 expected | Sign2 observed | Pilot2 | Pilot8 | Rescued / harmed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Swin | 1 | 76.4 | 79.9 | 75.8 | 75.9 | 70.7 | 100.0 | 5 / 6 |
| Swin | 4 | 100.0 | 100.0 | 99.7 | 100.0 | 87.9 | 100.0 | 0 / 0 |
| Swin | 7 | 100.0 | 100.0 | 100.0 | 100.0 | 99.4 | 100.0 | 0 / 0 |
| Swin | 10 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 0 / 0 |
| Standard | 1 | 60.9 | 100.0 | 95.1 | 95.4 | 70.7 | 100.0 | 64 / 4 |
| Standard | 4 | 82.2 | 100.0 | 99.7 | 99.4 | 87.9 | 100.0 | 31 / 1 |
| Standard | 7 | 94.8 | 100.0 | 100.0 | 100.0 | 99.4 | 100.0 | 9 / 0 |
| Standard | 10 | 99.4 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 1 / 0 |
| Odd | 1 | 6.3 | 91.4 | 86.7 | 87.9 | 70.7 | 100.0 | 144 / 2 |
| Odd | 4 | 8.0 | 98.9 | 98.5 | 98.9 | 87.9 | 100.0 | 158 / 0 |
| Odd | 7 | 9.2 | 99.4 | 99.4 | 99.4 | 99.4 | 100.0 | 157 / 0 |
| Odd | 10 | 4.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 167 / 0 |
| VAE | 1 | 19.5 | 51.7 | 47.9 | 48.9 | 70.7 | 100.0 | 53 / 2 |
| VAE | 4 | 19.0 | 44.3 | 43.9 | 44.3 | 87.9 | 100.0 | 44 / 0 |
| VAE | 7 | 19.0 | 43.1 | 43.1 | 43.1 | 99.4 | 100.0 | 42 / 0 |
| VAE | 10 | 25.3 | 38.5 | 38.5 | 38.5 | 100.0 | 100.0 | 23 / 0 |

For a realized blind error e and d its unsigned distance modulo π, a noisy binary sign choice is correct with probability Φ(√(2Kρ) cos d). Projection of the circular complex noise onto the candidate axis gives independent real noise with variance 1/(2Kρ). The analytic column multiplies that probability and the indicator d < 45° over the four blocks, then averages over test frames. This uses labels only for offline integration. The observed column uses actual noisy pilots without labels.

For the odd codec, pooled binary accuracy is 50.0% [48.2, 51.8]. Blind succeeds on **48/696** frames, close to the 1/16 benchmark for four fair independent sign guesses with perfect modulo angles. Sign2 succeeds on **672/696**. At 4–10 dB alone the count is **519/522**, or 99.4%. At 1 dB even perfect modulo angles would yield at most Φ(√(4ρ))⁴ = 95.13% expected joint success for this independent selector. Actual modulo coverage is 91.38% and expected noisy success is 86.69%, consistent with the observed 153/174. A uniform 98% promise is untenable. The pooled paired gain is 89.7 points [87.2, 92.1], with mean PSNR rising from 9.85 to 22.18 dB.

### Image quality

| Codec | dB | Clean | Known | Blind | Sign2 | Pilot2 | Pilot8 | Chosen | Chosen F45 % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Swin | 1 | 28.18 | 23.62 | 21.85 | 22.01 | 20.18 | 22.95 | 21.85 | 76.4 |
| Swin | 4 | 28.23 | 25.51 | 25.47 | 25.47 | 23.53 | 25.22 | 25.47 | 100.0 |
| Swin | 7 | 28.28 | 26.59 | 26.54 | 26.54 | 25.90 | 26.44 | 26.54 | 100.0 |
| Swin | 10 | 28.31 | 27.30 | 27.23 | 27.23 | 26.94 | 27.21 | 27.23 | 100.0 |
| Standard | 1 | 22.59 | 20.95 | 16.32 | 20.59 | 19.50 | 20.72 | 20.59 | 95.4 |
| Standard | 4 | 23.07 | 21.89 | 19.59 | 21.79 | 21.07 | 21.77 | 21.79 | 99.4 |
| Standard | 7 | 23.27 | 22.50 | 21.80 | 22.49 | 22.19 | 22.44 | 21.80 | 94.8 |
| Standard | 10 | 23.32 | 22.87 | 22.79 | 22.86 | 22.73 | 22.84 | 22.79 | 99.4 |
| Odd | 1 | 22.56 | 21.10 | 9.81 | 20.18 | 19.48 | 20.82 | 20.18 | 87.9 |
| Odd | 4 | 23.61 | 22.17 | 9.79 | 22.02 | 21.21 | 22.03 | 22.02 | 98.9 |
| Odd | 7 | 24.12 | 23.02 | 10.29 | 22.94 | 22.58 | 22.92 | 22.94 | 99.4 |
| Odd | 10 | 24.29 | 23.60 | 9.49 | 23.57 | 23.37 | 23.56 | 23.57 | 100.0 |
| VAE | 1 | 24.31 | 12.74 | 9.15 | 11.40 | 11.81 | 12.52 | 12.52 | 100.0 |
| VAE | 4 | 24.31 | 15.39 | 10.87 | 13.43 | 14.52 | 15.20 | 15.20 | 100.0 |
| VAE | 7 | 24.31 | 18.05 | 11.79 | 15.16 | 17.40 | 17.90 | 17.90 | 100.0 |
| VAE | 10 | 24.31 | 20.25 | 13.70 | 16.40 | 19.67 | 20.11 | 20.11 | 100.0 |

Image quality is mean PSNR in dB, except the final percentage. Clean uses neither phase error nor channel noise. Known removes the actual phase from the same noisy payload. Even with good phase estimates, the VAE faces a channel mismatch. Standardization and matching spatial quadrants reduce the earlier packing confound, but they cannot isolate a training-objective effect across models with unequal rates. Its mean true-phase J ranges from 0.014 to 0.088 and κ is only 0.03–0.16. Small residuals alone would not prove local surjectivity. The calibration measurements and low blind precision support the narrower finding of weak angle restoration for this receiver.

## B2 · Rate and low-SNR phase diagram

![Swin at k 32 loses binary and joint reliability below 4 dB. The K2 witness peaks at 4 dB. At 4 and 7 dB the k 16 mode has lower joint reliability than k 32 and k 64.](b2_phase.png)

**Figure 2.** Source-bootstrap 95% intervals, n = 174 per point. Panel D spaces real channel counts on a base-2 log axis. Lines connect tested settings for readability. [Editable SVG](b2_phase.svg)

| k | dB | Lᵦ | Π / κ | L₂ | Binary % | TV | K₂ | Mod10 % | ≥135° % | F45 % | F10 % | Known dB | Blind dB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | -2 | 1024 | 1.12 / 0.88 | 1.26 | 66.5 | 0.33 | 1.00 | 36.4 | 13.5 | 25.3 | 10.9 | 19.53 | 14.51 |
| 32 | 1 | 1024 | 1.85 / 2.09 | 23.27 | 91.7 | 0.83 | 9.24 | 78.0 | 2.7 | 76.4 | 51.7 | 23.62 | 21.85 |
| 32 | 4 | 1024 | 2.28 / 2.80 | 166.03 | 100.0 | 1.00 | 33.05 | 97.8 | 0.0 | 100.0 | 92.0 | 25.51 | 25.47 |
| 32 | 7 | 1024 | 2.49 / 3.31 | 180.74 | 100.0 | 1.00 | 18.03 | 97.8 | 0.0 | 100.0 | 91.4 | 26.59 | 26.54 |
| 32 | 10 | 1024 | 2.55 / 3.08 | 193.77 | 100.0 | 1.00 | 9.69 | 99.3 | 0.0 | 100.0 | 97.1 | 27.30 | 27.23 |
| 16 | 4 | 512 | 1.44 / 0.77 | 11.05 | 83.5 | 0.67 | 2.20 | 57.5 | 10.8 | 55.2 | 17.2 | 17.66 | 15.35 |
| 16 | 7 | 512 | 1.65 / 0.96 | 19.22 | 89.9 | 0.80 | 1.92 | 70.4 | 7.3 | 68.4 | 27.6 | 18.41 | 16.66 |
| 64 | 4 | 2048 | 2.42 / 2.96 | 216.96 | 100.0 | 1.00 | 43.19 | 98.9 | 0.0 | 100.0 | 95.4 | 27.59 | 27.54 |
| 64 | 7 | 2048 | 2.58 / 3.29 | 223.98 | 100.0 | 1.00 | 22.34 | 99.7 | 0.0 | 100.0 | 98.9 | 28.80 | 28.73 |

For k = 32, decreasing SNR from 4 to 1 to −2 dB took binary accuracy from 100% to 91.7% to 66.5%. Joint success fell faster, from 174 to 133 to 44 successes out of 174. At 1 dB, 41 frames failed after the complete discrete search and the exact same 41 failed after Adam. At −2 dB, refinement changed 129 failures to 130. The sign index alone remains above one even at −2 dB. The local index is 0.88 there and correctly triggers the pilot fallback. It misses the transition at 1 dB.

K₂ peaks at 4 dB for k = 32, while the numerator-scale information witness L₂ continues rising from 166.0 to 193.8 from 4 to 10 dB. The increase in 2ρ explains the fall in pilot-normalized K₂. There is no evidence in these numbers that higher SNR destroys physical information.

The 16, 32 and 64 real channels give 2,048, 4,096 and 8,192 complex symbols per frame. Dividing by 3 × 256² gives CBR 1/96, 1/48 and 1/24. Doubling k from 32 to 64 increases K₂ by factors of 1.31 at 4 dB and 1.24 at 7 dB, while the 45° frame metric already saturates. Halving k to 16 sharply lowers even known-phase PSNR. This is a property of the tested nested modes and their conditioning. A smooth power law in symbol count cannot be justified from these three rates. The four k = 32 B1 cells are reused here once.

## B3 · Coherence blocks and spatial support

Every cell uses 7 dB and 100 paired images. The two layouts assign all I/Q channels of a spatial site to one block. The partition shapes for G = 1, 2, 4, 8, 16 are 1×1, 1×2, 2×2, 2×4 and 4×4. Tile IDs use integer bins. Stride IDs use row and column residues modulo the two grid dimensions. The 2-block stride case alternates columns. At G = 1 both algorithms gave identical estimates and PSNR, a duplicate control.

![At fixed total length, the two-pass receiver loses reliability with increasing block count. At 512 symbols per block, reliability generally increases as channel count increases along with G.](b3_scaling.png)

**Figure 3.** Columns separate all-block absolute success from single-block precision modulo π. Vertical lines are source-bootstrap 95% intervals. G uses a base-2 log axis. [Editable SVG](b3_scaling.svg)

### Fixed total payload

| G | Layout | k | Lᵦ | Scores | Π / κ | Binary % | K₂ | Mod10 % | Block45 % | F45 % | F10 % | Blind dB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | tile | 32 | 4096 | 8 | 3.06 / 5.04 | 100.0 | 26.59 | 100.0 | 100.0 | 100.0 | 100.0 | 26.54 |
| 1 | stride | 32 | 4096 | 8 | 3.06 / 5.04 | 100.0 | 26.59 | 100.0 | 100.0 | 100.0 | 100.0 | 26.54 |
| 2 | tile | 32 | 2048 | 22 | 2.98 / 4.24 | 100.0 | 24.79 | 100.0 | 100.0 | 100.0 | 100.0 | 26.53 |
| 2 | stride | 32 | 2048 | 22 | 2.98 / 4.83 | 88.0 | 9.91 | 93.0 | 87.5 | 87.0 | 86.0 | 23.84 |
| 4 | tile | 32 | 1024 | 50 | 2.49 / 3.31 | 100.0 | 17.53 | 97.5 | 100.0 | 100.0 | 90.0 | 26.52 |
| 4 | stride | 32 | 1024 | 50 | 3.12 / 4.44 | 83.5 | 4.90 | 88.2 | 82.5 | 81.0 | 77.0 | 22.89 |
| 8 | tile | 32 | 512 | 106 | 2.16 / 2.73 | 97.4 | 11.43 | 95.2 | 97.2 | 92.0 | 71.0 | 25.16 |
| 8 | stride | 32 | 512 | 106 | 2.82 / 3.94 | 82.1 | 2.80 | 80.6 | 79.2 | 74.0 | 58.0 | 21.43 |
| 16 | tile | 32 | 256 | 218 | 1.88 / 2.17 | 95.4 | 5.03 | 87.0 | 93.9 | 71.0 | 23.0 | 23.30 |
| 16 | stride | 32 | 256 | 218 | 2.73 / 3.14 | 85.8 | 2.35 | 77.0 | 83.1 | 74.0 | 31.0 | 22.01 |

Changing G at k = 32 changes both per-block length and the number of unknowns. With contiguous tiles, joint success is 100% through four blocks, then 92% and 71%. Block precision degrades more gradually. As an example, at G = 16, 95.4% of tile blocks still choose the correct binary side. Requiring all sixteen blocks below 45° is much harder. Interleaving loses 13, 19 and 18 percentage points of joint success at G = 2, 4 and 8. At G = 16 the +3 point difference is inconclusive, even though the local precision loss remains evident.

### Fixed 512 symbols per block

| G | Layout | k | Lᵦ | Scores | Π / κ | Binary % | K₂ | Mod10 % | Block45 % | F45 % | F10 % | Blind dB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | tile | 8 | 512 | 22 | 0.62 / 0.26 | 63.0 | 0.11 | 26.5 | 47.0 | 29.0 | 5.0 | 11.85 |
| 2 | stride | 8 | 512 | 22 | 0.74 / 0.34 | 55.0 | 0.05 | 20.5 | 38.5 | 27.0 | 4.0 | 11.37 |
| 4 | tile | 16 | 512 | 50 | 1.65 / 0.96 | 89.0 | 1.86 | 68.8 | 84.2 | 66.0 | 23.0 | 16.51 |
| 4 | stride | 16 | 512 | 50 | 2.29 / 1.27 | 69.8 | 0.73 | 51.2 | 62.7 | 52.0 | 18.0 | 14.49 |
| 8 | tile | 32 | 512 | 106 | 2.16 / 2.73 | 97.4 | 11.43 | 95.2 | 97.2 | 92.0 | 71.0 | 25.16 |
| 8 | stride | 32 | 512 | 106 | 2.82 / 3.94 | 82.1 | 2.80 | 80.6 | 79.2 | 74.0 | 58.0 | 21.43 |

The G = 8, k = 32 point is shared between designs. Increasing G while keeping 512 symbols per block improves frame success from 29% to 66% to 92% for tiles. Stride gives 27%, 52% and 74%. This reverses the simple story that increasing G necessarily reduces reliability. It also rules out predicting performance by length alone. Yet G, the selected channels, total rate and codec fidelity change together. For tiles, known-phase PSNR rises from 14.80 to 18.49 to 26.58 dB. A causal penalty for extra phase coordinates cannot be identified from this sweep. That would require a separate intervention holding the representation fixed while varying which phases are revealed.

### Paired stride minus tile effects

| G | k | Lᵦ | Δ F45 pp | Δ Mod10 pp | Δ PSNR dB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 32 | 4096 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.00 [0.00, 0.00] |
| 2 | 32 | 2048 | -13.0 [-20.0, -7.0] | -7.0 [-12.0, -3.0] | -2.69 [-4.13, -1.37] |
| 4 | 32 | 1024 | -19.0 [-27.0, -12.0] | -9.2 [-14.8, -4.2] | -3.63 [-5.23, -2.23] |
| 8 | 32 | 512 | -18.0 [-27.0, -9.0] | -14.6 [-20.9, -8.8] | -3.73 [-5.46, -2.08] |
| 16 | 32 | 256 | 3.0 [-8.0, 14.0] | -10.0 [-15.1, -5.1] | -1.29 [-2.84, 0.22] |
| 2 | 8 | 512 | -2.0 [-12.0, 7.0] | -6.0 [-12.5, 1.0] | -0.48 [-1.11, 0.11] |
| 4 | 16 | 512 | -14.0 [-25.0, -3.0] | -17.5 [-24.8, -10.5] | -2.01 [-3.00, -1.06] |

All entries are paired differences with 95% intervals. Equal symbol counts do not equalize spatial context. The strongest counterexample to the two-probe rule is G = 4, k = 32. Stride increases both true-alignment probes, yet loses 19 points of joint success and 3.63 dB. Probing a single wrong block with all its neighbors aligned can be a poor test of a search that starts with **all** neighbors misaligned.

### Exploratory error audit

| G | Layout | Coarse failures | Rescued | Harmed | Final failures | All ≥135° | Common offset |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | tile | 0 | 0 | 0 | 0 | 0 | 0 |
| 1 | stride | 0 | 0 | 0 | 0 | 0 | 0 |
| 2 | tile | 0 | 0 | 0 | 0 | 0 | 0 |
| 2 | stride | 14 | 1 | 0 | 13 | 9 | 11 |
| 4 | tile | 0 | 0 | 0 | 0 | 0 | 0 |
| 4 | stride | 19 | 0 | 0 | 19 | 9 | 10 |
| 8 | tile | 8 | 0 | 0 | 8 | 0 | 0 |
| 8 | stride | 26 | 0 | 0 | 26 | 6 | 6 |
| 16 | tile | 29 | 0 | 0 | 29 | 0 | 0 |
| 16 | stride | 27 | 1 | 0 | 26 | 0 | 0 |

Counts are frames out of 100. “Rescued” and “harmed” compare the complete coarse sweep with the same result after Adam. “All ≥135°” counts frames where every block is severely wrong. “Common offset” counts failed frames with every error within 45° of the circular mean error for that frame. Those columns can overlap. The common-offset diagnostic was added after seeing the stride failures. It uses test truth only for analysis. Nine of the 19 stride failures at G = 4 have every block ≥135° off, versus none for tiles. This is consistent with relative alignment surviving a shared direction error. Distinguishing local minima from incorrect global scoring would require additional score evaluations.

## Experimental design and reproducibility

### Which generalization claim was tested?

For each codec, rate, SNR and packing, the rule can see labelled **calibration** transmissions from ImageNet. It has no access to the blind test images or their phases at decision time. This is a transfer test from calibration images to held-out images with one rule across codecs. It does require probing the new codec. No supervised classifier was fitted, and there was no tuning of thresholds after seeing outcomes.

The [locked manifest](predictions.json) contains 32 distinct probe conditions for 35 evaluation cells. It reuses the same probes where the signal model is identical, including the two names for the one-block layout. Its SHA-256 is `02150cf1a102e1cb2d4f4b494673bc1ea830a1573ea0daa128ced4254d8204bb`. Each test record references that hash. A local snapshot separates the two stages. It does not constitute an externally timestamped registration.

| Item | Specification |
|---|---|
| Training | First 4,000 COCO train2017 examples after the common seed-42 permutation, center square resized to 256². Both new networks and the VAE channel statistics use precisely this pool. Swin and SD1.5 retain their original pretraining. |
| Calibration | ImageNet dev150, first half of the shared 300-image file, with one independent channel realization per SNR. |
| Test | The shared COCO blind loader, seed 42 offset 1,000, 150 validation images, followed by 24 Kodak 256² center crops. B3 takes the first 76 of those COCO images and all 24 Kodak images. |
| Scope of “unseen” | All three RGB pools are mutually disjoint by exact pixel hashes. Kodak was present in prior Track 5 diagnostics. It is held out of this calibration and training, with fresh channels. COCO supplies the new evaluation slice. There is no claim of disjointness from the original external pretraining corpora. |
| Simulation | One realization per image and SNR. Uniform independent phases in [0,2π), known unit gain, circular AWGN of power 1/ρ per complex symbol with ρ = 10^(dB/10). Adjacent real channels form I/Q. |
| Paired comparisons | Phase, noise and pilot generators use distinct seeds. For test channels the base is 840000 + 100(dB + 3), followed by offsets 0, 1 and 2. Calibration uses 420000 instead. Matched dimensions share the actual draws. Differing dimensions use prefixes of common random tensors. B3 retains the test indices for payload and phases. |
| Normalization | A single positive scale per image, s = √(2 mean(z²)) for the pre-power-normalization real tensor. The transmitter sends z/s. Average complex power is one per frame, with natural block-to-block variation. The receiver knows s and nominal SNR. No gain, phase or sign metadata are supplied. |

### Codec construction

* **Swin** uses the official DIV2K SA+RA AWGN weights, nested channel IDs, zero fill and the frozen encoder and decoder. Activation precision is FP16, including transmission, with FP32 power, score and angle arithmetic. Network conditioning follows the common helper, flooring the SNR at 1 dB and the rate condition at 32. Physical noise still follows the requested dB. The 8- and 16-channel settings truncate the nested sequence below the training rate range. This is a rate sweep of one checkpoint.
* **Standard and odd CNNs** have identical geometry and 3,442,960 trainable parameters each. Each side has six width-160 ConvNeXt residual blocks with depthwise 5×5 kernels and fourfold pointwise expansion. A 4× pixel unshuffle and two stride-2 convolutions lead to the 16² full-image output grid, with transposed convolutions and pixel shuffle for synthesis. The standard network uses biases, LayerNorm, GELU, affine SNR modulation, RGB in [0,1] and sigmoid output. The odd network uses bias-free signal convolutions, learned channel gains in place of biases, RMSNorm with multiplicative gains only, tanh, and two multiplicative factors of the form 1 + tanh(MLP(SNR)). Only conditioning depends on SNR. Its input is 2x − 1. The cycle stays in centered coordinates with no clipping or RGB round trip. Only display and distortion convert back through (x + 1)/2.
* Both CNNs apply shared weights independently to the four 128² quadrants, then merge before one frame-wide normalization. This deliberate boundary condition makes independent block flips testable. A spatial convolution across quadrant seams would generally preserve only the global sign. The CNNs therefore have different receptive-field boundaries from full-frame Swin and SD1.5. Equal parameter counts do not assert identical function classes.
* Both runs start from seed 9203, reset sampling to 2809, and use identical batch indices, SNRs and AWGN. Training uses 4,000 updates, 64 images with replacement per update, independent uniform 1–13 dB per image, BF16 autocast, FP32 loss, AdamW, weight decay 0.005 and gradient norm cap 1. The learning rate peaks at 0.00045 after warmup and decays by cosine. The objective is RGB MSE + 0.1(1 − SSIM) with non-overlapping 8×8 box statistics per channel and constants 0.01² and 0.03². Training includes the same scale restoration used at inference. Final weights are frozen without test-time parameter updates.
* **SD1.5** uses the local frozen FP16 VAE, deterministic posterior mean, model scaling factor and per-channel centering and standardization fitted on the same 4,000 training images. The decoder undoes all three transformations. Both VAE and Swin clamp decoded RGB to [0,1] before re-encoding. There is no Haar transform, auxiliary denoiser or VAE posterior sample. Each 16² quadrant contains two complex channels, or 512 symbols. The other B1 codecs each use sixteen complex channels over an 8² quadrant, or 1,024 symbols. Packet geometry and channel law match, while rate and pretraining differ.

### Probes, budgets and inference

Let u denote the received real I/Q tensor after true phase removal on calibration data. Write F for the frozen scale-restored decode and re-encode cycle with a fresh output power normalization. For n real coordinates, J(u) = ‖F(u) − u‖²/n. For each block b, flip only that block with T, and let F± = (F(u) ± T F(Tu))/2. The recorded flip gap is

**Δ = J(Tu) − J(u) = −4 ⟨F+ − u, F−⟩ / n.**

The local statistic is C = [J(Rδ u) + J(R−δ u) − 2J(u)] / δ², rotating only b by δ = π/18 radians. **Π** and **κ** are the mean divided by the population SD of Δ and C, respectively, pooled over calibration images and blocks within a condition. A degenerate all-zero gap maps to Π = 0 by convention. Strict positivity excludes ties. Each finite difference uses the same received sample at all angles. The ratios are dimensionless measures of consistency. They are neither calibrated probabilities nor raw second derivatives.

| Calibration | κ below 1 | κ at least 1 |
|---|---|---|
| Π below 1 | Pilot-only, K = 8 | Blind angle followed by K = 2 sign pilots |
| Π at least 1 | Pilot-only, K = 8 | Blind with K = 0 |

The one-SD threshold is a heuristic fixed here because the brief gave no numeric probe cuts. The associated binary predictions are block modulo-π success ≥90% at 10° for high κ, and all-block success ≥97% at 45° when both indices are high. The applied policy also has a 98% frame benchmark. We report point-estimate threshold checks separately from uncertainty.

The blind receiver sees only Y, s, nominal SNR, packing and frozen codec. From all zeros it sweeps an eight-angle grid in raster order, tests the three nonempty π flips of the first pair, then revisits blocks 2, 1, 0. The incumbent is reused, giving 1 + 28 + 3 + 21 = **53** full-frame scores. Antipodal entries are exact negatives and ties preserve the incumbent. The 12 joint Adam steps use β = (0.9, 0.999), ε = 10⁻⁸ and the Track 5 cosine factor from 1 to 0.15 on a base step of 0.135 rad. B3 omits pair flips, so the same forward and reverse traversal costs 1 + 7(2G − 1) scores. Repeating the turning coordinate contributes no new candidates. The gradient passes differentiate the entire cycle, including the observation term. No best-of-truth selection occurs.

Unit pilots are additional, independently noisy uses of the same phase channel. Sign2 chooses the closer of the blind angle and its antipode to the K = 2 sample-mean phase. Pilot2 and Pilot8 estimate angle solely from the pilot mean. All three use the same first two symbols. The latter two baselines avoid cycle search. The payload is never punctured, so comparisons include extra energy and bandwidth. K = 2 adds eight symbols per B1 frame, 0.195% of the CNN/Swin payload. K = 8 adds 32 symbols, 1.56% of the VAE payload.

### Statistical interpretation

For wrapped error e, binary accuracy uses |e| < 90°, severe errors use |e| ≥ 135°, and frame success requires **every** block strictly below the stated threshold. Modulo-π distance is min(|e|, π − |e|). The TV witness is 2 Pr(|e| < 90°) − 1. We preserve small negative sample values near chance. For m = 1, 2, 4 the JSON reports Lₘ = (m mean cos(me))² / mean sin²(me) and Kₘ = Lₘ/(2ρ). These are plug-in information witnesses from the common protocol. K₂ is invariant to π errors and its normalization varies with SNR. A larger K₂ does not imply an equivalent end-to-end pilot saving. A precise mode displaced by 90° can also make the squared numerator large, so the direct modulo success rate is essential.

All uncertainty intervals use 5,000 paired percentile bootstrap draws, seed 543730, sampling source images within dataset and carrying their blocks, methods and SNRs together. They describe source variability under one channel draw per image per SNR. At zero observed errors the percentile interval can collapse. It cannot certify population reliability. No cross-SNR average of K₂ is used. The two datasets are pooled by their actual counts. The JSON retains separate dataset results. Reported PSNR averages image dB values with RGB peak one. All percentages are on the stated samples.

## Audit trail and replication

The [audited JSON](../../../results/phase_ref_r2b_generalization.json) contains per-image phase truths, first sweep decisions, score histories, pre-Adam and final angles, measured pilot means, image PSNRs, probe samples, source hashes, checkpoint and script digests, plus interval and validation summaries. There are 35 distinct receiver cells and 5,054 frame evaluations including the duplicated G = 1 control. B1 and B2 share four cells. Both B3 designs share the G = 8 cases. Counts are evaluation workloads, not independent observations.

The [training code](train.py), [codec wrappers](base.py), [decision rule](design.py), [probe implementation](dev.py), [receiver](receiver.py), [evaluation](run.py) and [independent angle audit](audit.py) are local. The [common protocol](../common_protocol.py) remains read-only. To reproduce in this repository on the designated GPU, from this directory run

```bash
bash pipeline.sh
```

The script uses the specified offline Python environment on PCI GPU 3, the local dataset and weight paths, and local checkpoints. It reuses existing valid cell files. To recompute the numerical audit and figures from the saved records alone, source `env.sh`, run `"$PY" audit.py`, then `"$PY" figures.py`, `"$PY" tables.py` and `"$PY" assemble.py`. Full retraining uses [prepare.py](prepare.py) and [train.py](train.py) in a fresh experiment directory with no prior checkpoints or logs. Stochastic GPU training need not exactly reproduce checkpoint hashes.

The audit checks paired channel indices, exact G = 1 replication, absence of cross-pool pixel duplicates, finite outputs, per-frame power, coarse search cost and monotonicity, and every pilot choice from the recorded noisy means. For every condition it recomputes the probe moments from saved samples and calls the shared phase-witness helper on raw angles. The largest power error was 2.38 × 10⁻⁷ and the largest absolute flip-identity discrepancy was 1.04 × 10⁻⁷. Neither a successful numerical audit nor a high empirical proportion is a population guarantee.

To reduce overhead the receiver captures score and gradient calls in CUDA graphs, with synthetic warm-ups outside the candidate budget. The gradient with respect to equalized I/Q is multiplied by the analytic derivative (Q, −I) and summed over the block. The [synthetic check](check.py) compared this calculation with differentiating phase directly. Initial SD1.5 FP16 backward passes showed small nondeterministic discrepancies. The final implementation uses deterministic kernels and an explicit fixed-order sum for the adjoint of nearest-neighbor 2× upsampling. It checked identical forward outputs and exact repeated gradients on synthetic inputs. The largest difference against direct angle autograd was below 10⁻⁷ across the four checks. Run times include batch setup and diagnostic decodes. They do not estimate single-frame latency.

The hypotheses and witness definitions follow the repository [phase analysis, Sections 5.2–5.3 and 11–12](../../../tracks/track5_codecpilot_clincher/phase_analysis/README.md) and the [prior GPU receiver report](../../../tracks/track5_codecpilot_clincher/phase_analysis/GPU_VERIFICATION_REPORT_zh.md). Prior diagnostic frames were not used to choose an estimator per test image.
