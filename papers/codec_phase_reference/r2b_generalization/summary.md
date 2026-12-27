# When can a frozen codec resolve direction?

**Round 2B · Predictive generalization across codecs, rates and coherence layouts**

**Finding.** Two measurements on aligned calibration images help choose a receiver for a fixed quadrant geometry. Their strongest success is an exact sign-symmetric codec with useful local precision. They overpredict reliability when the joint search has to align mutually interfering blocks. They do not support a universal threshold or a rate-only scaling law.

* **Direction and precision separate.** The odd CNN has zero measured sign gap and 94.8% of blind block errors within 10° modulo π. Only 6.9% of frames have all four absolute errors below 45°. Adding two unit pilots per block for sign decisions lifts that to 96.6% pooled and 99.4% at 4–10 dB. The 1 dB case is a material exception.
* **The ordinary CNN is not uniformly reliable either.** Blind joint success rises from 60.9% at 1 dB to 99.4% at 10 dB. The locked policy achieves 97.3% pooled, versus 84.3% blind. At the same SNRs, Swin reaches 100% on all three 4–10 dB cells but only 76.4% at 1 dB. The VAE’s low local index selects conventional pilots. Blind success is 20.7%, Sign2 reaches 43.7%, and eight conventional pilots per block reach 100% in this sample.
* **Packing matters even at matched rate.** At 7 dB with 1,024 symbols per block, four contiguous tiles give 100/100 successful frames. Stride interleaving gives 81/100 despite larger calibration indices. Under the fixed 512-symbol design, performance improves as G and rate increase together. These results constrain the generalization claim to the tested codec, side information, geometry and receiver.

[Audited per-frame JSON](../../../results/phase_ref_r2b_generalization.json) · [Predictions frozen before test](predictions.json) · [Reproduction script](pipeline.sh)

## Prospective decision audit

The [rule](design.py) compares two mean-to-SD ratios with 1. The flip gap Π measures the score penalty for a wrong sign, and κ measures consistency of local curvature at ±10°. Both use **only ImageNet dev150**. High κ predicts at least 90% of test blocks within 10° modulo π. Both high predict at least 97% of test frames with all absolute errors below 45°. The primary test uses 150 COCO validation images and 24 Kodak images across 1, 4, 7 and 10 dB. The additional sweeps use the same thresholds. The Methods section details channel draws, inference and metric definitions.

{{validation}}

TP, TN, FP and FN count correct positive, correct negative, false positive and false negative **conditions**. A condition has a fixed codec, rate, SNR and layout. These are descriptive transfer tests with shared images, reused conditions across experiments and only four codec families or variants. The G = 1 B3 control is counted for both layout labels. The rule is much better at screening the B1 and B2 cells than the B3 joint reliability target. No cutoff was refitted.

{{correlations}}

The entries are descriptive Spearman rank correlations across conditions. In B1 the joint-reliability misses are Swin at 1 dB and the standard CNN at 7 dB. The modulo misses are Swin and the odd CNN at 1 dB. In B2 both targets miss Swin k = 32 at 1 dB. In B3 seven of fourteen forecasts for joint success are false positives. The dev perturbation keeps the other blocks aligned, so it cannot measure the effect of errors in the remaining coordinates during search.

An exploratory calibration bootstrap resampled 150 ImageNet sources 5,000 times and kept their blocks together. Reapplying the locked rule retained the standard CNN policy in 89.0% of resamples at 4 dB and 83.2% at 7 dB. The k = 16 Swin policy at 7 dB repeated only 65.6% of the time. Its κ interval [0.83, 1.12] crosses the cutoff. In contrast, the incorrect Swin k = 32 decision at 1 dB persisted across calibration resamples. That failure points to a mismatch between the probe and the task, beyond threshold uncertainty.

