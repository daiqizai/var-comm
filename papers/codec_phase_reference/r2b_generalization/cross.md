## B1 · Four frozen codecs, same quadrants and receiver

**F45** and **F10** give the percentages of frames with every block within 45° or 10°. **Mod10** gives the percentage of blocks within 10° modulo π. **Binary** uses the 90° half-turn decision boundary. The severe-error column counts individual blocks. Π, κ and Δ > 0 come from dev150. Every other performance measurement comes from the test set. Each row contains 174 frames and 696 blocks. Each codec contributes 696 transmissions over four SNRs.

{{b1}}

![Sign scores separate the exact odd ties from Swin, and SD1.5 has much lower local curvature than the three JSCC codecs. High calibration indices do not guarantee successful joint search.](b1_forecasts.png)

**Figure 1.** Each point is one codec × SNR. Marker sizes increase in order 1, 4, 7, 10 dB. Vertical intervals are test source-bootstrap 95% intervals. The vertical dotted lines mark the locked cutoffs. Horizontal guides mark chance at 0.5 and the 90% modulo target. [Editable SVG](b1_forecasts.svg)

### Performance under the predicted policy

{{agg}}
 
The chosen policy reaches the 98% frame benchmark in **12 of 16** B1 conditions. The four exceptions are Swin at 1 dB, standard at 1 and 7 dB, and odd at 1 dB. Pilot8 alone passes all 696 frames for each codec using 32 extra symbols per image. Thus the potential benefit of selection here is lower pilot usage in some configurations, with a measurable reliability trade-off. These experiments do not establish superiority at equal bandwidth, energy or compute.

F45 and changes are percentages and percentage points, respectively, with paired source-bootstrap 95% intervals. Extra symbols are averages per frame for the chosen policy. The four SNRs have equal weight. Sign2 augments the existing blind receiver, Pilot8 replaces it. Swin’s predicted blind policy never switches within B1 and misses 41 frames at 1 dB. For the standard CNN, selecting Sign2 at 1 and 4 dB and blind at 7 and 10 dB adds four symbols per frame on average and gains 12.9 points. Always using Sign2 reaches 98.7% for that CNN at a cost of eight symbols. A threshold miss at 7 dB matters even though the binary accuracy there is 98.4%.

{{split}}

COCO supplies 600 transmissions per codec, Kodak 96. Kodak’s smaller sample and historical use warrant treating it as a separate stress test.

### What exact odd symmetry proves

Each CNN processes its quadrants with shared weights. In the odd model all signal transformations commute with multiplying any selected quadrant by −1. The scale depends only on squared coordinates, so it is unchanged. For a block sign T and its corresponding image-domain sign U, the centered decoder obeys D(Tu) = U D(u) and the encoder obeys E(Ux) = T E(x). Hence F(Tu) = T F(u), F− = 0, and J(Tu) = J(u). The same argument works for every combination of block flips. This establishes the **score-level proposition B** constructively.

On all four dev conditions the largest measured absolute errors were exactly zero for the global raw encoder, power-normalized encoder, centered decoder and cycle checks. The first quadrant was separately checked at the raw encoder and decoder. The full cycle was checked for every quadrant, with 2,400/2,400 exact score ties. Consequently strict Pr(Δ > 0) is zero and a tie-randomized direction test would score one half. The centered decoder output stayed within [−1,1] without any clipping.

This is **insufficient to establish distribution-level proposition A** for natural images. Centered natural RGB and its negative need not be identically distributed conditional on scale. A different receiver could exploit that asymmetry. The causal statement is about the symmetry engineered into the tested score. The matched architectures change several layers together and do not isolate a single activation’s effect.

There is independent evidence of second-order structure. On normalized clean dev codes, form the complex channel vector at each image and site, subtract its pooled channel mean and compute the Frobenius ratio ‖E[zzᵀ]‖ / ‖E[zzᴴ]‖. For the odd model it ranges from 0.592 to 0.652 across SNR. Nonzero pseudocovariance is compatible with exact sign ambiguity. K₂, a separate receiver-derived witness, ranges from 12.34 to 24.71. The direct Mod10 fraction is 94.8% pooled, with a 95% interval of 93.6–95.9%. At 1 dB it falls to 86.6%. The model is a useful witness because it still reconstructs well when aligned. Mean known-phase PSNR is 22.47 dB versus 22.05 dB for the standard network, a paired advantage of {{gap}} dB.

### Can two sign pilots repair it?

The table compares observed frame success percentages with the perfect-sign coverage of the *actual* blind angle and the expected success after noisy sign correction. Rescues and harms are relative to blind for Sign2, in frames.

{{pilot}}

For a realized blind error e and d its unsigned distance modulo π, a noisy binary sign choice is correct with probability Φ(√(2Kρ) cos d). Projection of the circular complex noise onto the candidate axis gives independent real noise with variance 1/(2Kρ). The analytic column multiplies that probability and the indicator d < 45° over the four blocks, then averages over test frames. This uses labels only for offline integration. The observed column uses actual noisy pilots without labels.

For the odd codec, pooled binary accuracy is 50.0% [48.2, 51.8]. Blind succeeds on **48/696** frames, close to the 1/16 benchmark for four fair independent sign guesses with perfect modulo angles. Sign2 succeeds on **672/696**. At 4–10 dB alone the count is **519/522**, or 99.4%. At 1 dB even perfect modulo angles would yield at most Φ(√(4ρ))⁴ = 95.13% expected joint success for this independent selector. Actual modulo coverage is 91.38% and expected noisy success is 86.69%, consistent with the observed 153/174. A uniform 98% promise is untenable. The pooled paired gain is 89.7 points [87.2, 92.1], with mean PSNR rising from 9.85 to 22.18 dB.

### Image quality

{{quality}}

Image quality is mean PSNR in dB, except the final percentage. Clean uses neither phase error nor channel noise. Known removes the actual phase from the same noisy payload. Even with good phase estimates, the VAE faces a channel mismatch. Standardization and matching spatial quadrants reduce the earlier packing confound, but they cannot isolate a training-objective effect across models with unequal rates. Its mean true-phase J ranges from 0.014 to 0.088 and κ is only 0.03–0.16. Small residuals alone would not prove local surjectivity. The calibration measurements and low blind precision support the narrower finding of weak angle restoration for this receiver.

