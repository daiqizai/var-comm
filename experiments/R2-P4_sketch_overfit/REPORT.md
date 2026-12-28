# R2-P4 · Streaming sketches versus direct feature quantization

**Dev verdict — only the synthetic gate passed.** On 60 FUNSD training-split documents, larger pools raised harmful acceptance at 32 bits while **reducing** mean distortion. The fitted multiplicity correction lost to equal-bit direct PCA-PQ at all four full-pool rates. No evidence here supports advancing the sketch on communication efficiency. Confirmation remains locked.

## Gate decisions

The [protocol](PROTOCOL.md) fixed receiver-ranked K=1 → 256 at B=32 as the primary test before feature extraction. The task left the primary interval, order and rate open. The other rates and shuffled order are sensitivity checks. Brackets give pointwise 95% percentile intervals from 2,000 paired resamples of the same 60 documents, seed 4200. Each document contributes the mean of its four targets.

| Gate | Result | Evidence |
|---|---|---|
| 1 · Orthogonal edits | **PASS** | Maximum rational-vs-binomial discrepancy 6.78 × 10⁻²¹. Maximum error against the six rounded references 0.00000462402344 in probability. |
| 2 · Real overfitting | **FAIL** | Oracle D fell 0.435611 → 0.201610. Naive harmful acceptance rose 6.6667% → 20.0000%, +13.3333 pp [7.5000, 19.5833]. Naive D fell 0.471986 → 0.346960, a change of −26.4894% [−32.1705, −20.2330]. The required increase was ≥5%. |
| 3 · Correction and rightward shift | **FAIL** | No positive endpoint degradation to remove. The removal fraction is undefined. Naive, MultAware and SplitVal each achieved minimum observed D at K=256 at every rate, in both orders. No rightward shift. |
| 4 · Communication survival | **FAIL** | 0/4 full-pool rates passed. MultAware beat zero-bit D but had 24.2290% to 58.5999% higher D than direct PQ. Bigram similarity was lower than direct at every rate, with all four paired intervals below zero. No K in either order qualified. |

## Why harmful acceptance and distortion diverged

At 32 bits, the 240 target decisions break down as follows. Gain and loss columns are sums of positive improvements and absolute harmful changes respectively, each divided by **all** 240 targets. Counts are descriptive. Statistical inference uses documents.

| Ranked K | Helpful | Harmful | Kept fill | Mean gain contribution | Mean loss contribution | Oracle regret |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 48 | 16 | 176 | 0.100298 | 0.011611 | 0.036375 |
| 256 | 175 | 48 | 17 | 0.234287 | 0.020573 | 0.145350 |

The larger pool increased the cost of harmful choices by 0.008962 per target and increased the benefit of helpful choices by 0.133988. Regret grew because the oracle improved even faster. Regret growth does not satisfy the registered distortion gate.

Across 61,440 candidates, 37.8646% were helpful and 62.1354% harmful. At least one helpful candidate existed for 89.1667% of targets, and at least one harmful candidate for 96.6667%. Mean pairwise edit cosine was 0.556977 [0.539462, 0.574023]. Mean effective rank was 126.9546 [125.3833, 128.4647], computed as exp(entropy) of normalized singular values of the uncentered 256 × 768 edit matrix. Shared subtraction of the initial fill can itself induce alignment. These pools violate both the all-harmful and orthogonal assumptions of the synthetic calculation. The experiment does not isolate a causal effect of correlation.

## Search curves

Each cell shows mean normalized feature distortion, **ranked / shuffled**. Both orders use identical members at K=256. The oracle includes the initial fill. The zero-bit rule uses the same confidence score as the ranked ordering, so more ranked candidates cannot change its choice.

| Method | Bits | K=1 | K=4 | K=16 | K=64 | K=256 |
|---|---:|---:|---:|---:|---:|---:|
| Oracle | oracle | 0.435611 / 0.463479 | 0.380758 / 0.376125 | 0.321190 / 0.308272 | 0.271653 / 0.241797 | 0.201610 / 0.201610 |
| Zero-Bit-RxConf | 0 | 0.749638 / 0.638664 | 0.749638 / 0.662642 | 0.749638 / 0.657582 | 0.749638 / 0.683366 | 0.749638 / 0.749638 |
| Sketch-Naive | 32 | 0.471986 / 0.496376 | 0.434946 / 0.436616 | 0.392032 / 0.401058 | 0.388334 / 0.382158 | 0.346960 / 0.346960 |
| Sketch-Naive | 64 | 0.459837 / 0.484947 | 0.423993 / 0.424011 | 0.373829 / 0.379117 | 0.354659 / 0.331988 | 0.306232 / 0.306232 |
| Sketch-Naive | 128 | 0.443968 / 0.476177 | 0.404612 / 0.405503 | 0.356366 / 0.348921 | 0.320996 / 0.300737 | 0.272355 / 0.272355 |
| Sketch-Naive | 256 | 0.445006 / 0.470595 | 0.401147 / 0.398389 | 0.347953 / 0.339774 | 0.307800 / 0.279988 | 0.253223 / 0.253223 |
| Sketch-MultAware | 32 | 0.473404 / 0.497026 | 0.439852 / 0.442404 | 0.400702 / 0.401531 | 0.397410 / 0.386222 | 0.347301 / 0.347301 |
| Sketch-MultAware | 64 | 0.460181 / 0.485526 | 0.423993 / 0.424011 | 0.374885 / 0.379932 | 0.353823 / 0.335767 | 0.306232 / 0.306232 |
| Sketch-MultAware | 128 | 0.443968 / 0.476177 | 0.404612 / 0.405503 | 0.355632 / 0.350269 | 0.320996 / 0.300737 | 0.279655 / 0.279655 |
| Sketch-MultAware | 256 | 0.445006 / 0.470595 | 0.401226 / 0.401149 | 0.347953 / 0.339774 | 0.308023 / 0.279745 | 0.253223 / 0.253223 |
| Sketch-SplitVal | 32 | 0.493707 / 0.512547 | 0.477560 / 0.472131 | 0.447389 / 0.453567 | 0.455856 / 0.451277 | 0.445653 / 0.445653 |
| Sketch-SplitVal | 64 | 0.493995 / 0.503870 | 0.452796 / 0.452154 | 0.402158 / 0.421940 | 0.399587 / 0.393716 | 0.365795 / 0.365795 |
| Sketch-SplitVal | 128 | 0.446502 / 0.480599 | 0.430220 / 0.434040 | 0.380142 / 0.385865 | 0.360471 / 0.347465 | 0.310947 / 0.310947 |
| Sketch-SplitVal | 256 | 0.454399 / 0.484058 | 0.410138 / 0.418210 | 0.356144 / 0.355779 | 0.321174 / 0.303342 | 0.288582 / 0.288582 |
| Direct-PCA-VQ | 32 | 0.437529 / 0.464870 | 0.386615 / 0.382517 | 0.328713 / 0.320900 | 0.283828 / 0.259716 | 0.218980 / 0.218980 |
| Direct-PCA-VQ | 64 | 0.437136 / 0.465473 | 0.382991 / 0.379783 | 0.326361 / 0.314972 | 0.278955 / 0.251395 | 0.210096 / 0.210096 |
| Direct-PCA-VQ | 128 | 0.436299 / 0.464240 | 0.382061 / 0.377844 | 0.323387 / 0.310214 | 0.273732 / 0.245150 | 0.205682 / 0.205682 |
| Direct-PCA-VQ | 256 | 0.435701 / 0.463732 | 0.381179 / 0.377026 | 0.322290 / 0.309021 | 0.272747 / 0.242785 | 0.203836 / 0.203836 |

| Bits | Naive relative D change, ranked | Harmful change, ranked (pp) | Naive relative D change, shuffled | Harmful change, shuffled (pp) |
|---:|---:|---:|---:|---:|
|32|−26.4894%|+13.3333|−30.1014%|+10.0000|
|64|−33.4042%|+6.6667|−36.8524%|+4.5833|
|128|−38.6543%|+3.7500|−42.8037%|+1.2500|
|256|−43.0966%|+6.2500|−46.1908%|+1.6667|

At 32 bits and K=256, MultAware reduced harmful acceptance from 20.0000% to 12.0833% with D increasing slightly from 0.346960 to 0.347301. SplitVal reduced it to 11.2500% with D=0.445653. SplitVal accepted 51.6667% of targets versus 92.9167% for Naive. At 64 and 256 bits the fitted full-pool MultAware threshold was zero, so decisions matched Naive. Thresholds were selected for distortion and give no formal false-acceptance guarantee.

## Equal-bit communication test at K=256

MultAware won the fit-only comparison against SplitVal at each B. Positive relative excess below means the sketch had higher distortion, 100 × (D_sketch / D_direct − 1). Passing required ≤−3% at two consecutive rates, lower D than zero, and positive lower bounds for both paired content differences against both comparators.

| Bits | MultAware D | Direct D | Relative excess [95% CI] | NER match, sketch / direct | Bigram Dice, sketch / direct |
|---:|---:|---:|---:|---:|---:|
| 32 | 0.347301 | 0.218980 | 58.5999% [50.0738, 68.2856] | 0.512500 / 0.541667 | 0.070283 / 0.102140 |
| 64 | 0.306232 | 0.210096 | 45.7580% [38.3158, 54.7264] | 0.462500 / 0.541667 | 0.070135 / 0.115302 |
| 128 | 0.279655 | 0.205682 | 35.9649% [29.7835, 42.3413] | 0.533333 / 0.554167 | 0.087793 / 0.120474 |
| 256 | 0.253223 | 0.203836 | 24.2290% [20.0335, 28.8465] | 0.545833 / 0.595833 | 0.085981 / 0.126435 |

Paired content differences are sketch minus comparator in score units.

| Bits | NER vs direct | Bigram vs direct | NER vs zero | Bigram vs zero |
|---:|---:|---:|---:|---:|
| 32 | -0.029167 [-0.100000, +0.037500] | -0.031857 [-0.061140, -0.002512] | -0.004167 [-0.091667, +0.087500] | +0.004072 [-0.016467, +0.025873] |
| 64 | -0.079167 [-0.150000, -0.004167] | -0.045167 [-0.069844, -0.022807] | -0.054167 [-0.141667, +0.033333] | +0.003924 [-0.019394, +0.028115] |
| 128 | -0.020833 [-0.100000, +0.058333] | -0.032680 [-0.062622, -0.004514] | +0.016667 [-0.058333, +0.095833] | +0.021583 [-0.004697, +0.049007] |
| 256 | -0.050000 [-0.108333, +0.008333] | -0.040454 [-0.067419, -0.014811] | +0.029167 [-0.054167, +0.112500] | +0.019771 [-0.002794, +0.043986] |

Zero-bit confidence was weak. At K=256 it changed 99.1667% of fills, with D=0.749638, NER=0.516667 and bigram=0.066211. Keeping the initial fill had D=0.560674, NER=0.458333 and bigram=0.055205. The coarse-view score frequently favored a distractor. Beating it alone provides limited evidence. Even the feature oracle at K=256 reached only 0.616667 NER and 0.136145 bigram. Matching coarse entity type offers little assurance of recovering the actual text.

## Failure inspection

These are the largest harmful Naive changes at K=256 for the lowest and highest rates. Target IDs index the deterministic region list. No text is reproduced.

- **32 bits, document 99, target 1585 (question).** The fallback D was 0.243446 and no candidate improved it. Naive and MultAware chose rank 230 from form 28, another question with D=0.547164. Bigram fell from 0.108108 to 0.095238. SplitVal retained the fallback. Direct also failed, selecting an “other” region with D=0.449169 and zero bigram overlap.
- **256 bits, document 60, target 961 (question).** The fallback was already good, with D=0.067653 and bigram 0.761905. Naive and MultAware accepted rank 85 from form 95. The question tag remained correct while D rose to 0.148531 and bigram dropped to 0.111111. SplitVal, direct and the oracle kept the fallback.

## Synthetic check

Each of m sign products agrees with probability 1/2. For a harmful orthogonal edit with true gain −a², strict correlation >0.5 requires more than 3m/4 agreements. With p = Pr[Binomial(m, 1/2) > 3m/4], the false-acceptance probability is 1 − (1 − p)ᴷ. Values below are **exact / simulated percentages**. The simulation sampled independent binomial match counts for 200,000 pools per m and reused nested prefixes. Maximum absolute standardized error was 2.051, below the fixed five-standard-error check. The rarest cell had one simulated hit, so the simulation alone gives little precision there.

| m | K=1 | K=4 | K=16 | K=64 | K=256 |
|---:|---:|---:|---:|---:|---:|
| 16 | 1.0635376 / 1.0165000 | 4.1867636 / 4.1355000 | 15.7243636 / 15.6220000 | 49.5561572 / 49.6005000 | 93.5251061 / 93.5530000 |
| 32 | 0.1051201 / 0.1120000 | 0.4198178 / 0.4120000 | 1.6687258 / 1.6605000 | 6.5096755 / 6.4435000 | 23.6046949 / 23.4905000 |
| 64 | 0.0012182 / 0.0005000 | 0.0048728 / 0.0065000 | 0.0194899 / 0.0215000 | 0.0779367 / 0.0720000 | 0.3113826 / 0.3035000 |

## Implementation and limits

- **Isolation.** Only FUNSD train.parquet was opened, once, as bytes. Arrow read a memory buffer. The Python allowlist and directory open-event monitor recorded zero holdout accesses. The [audit](sanity_check.json) includes input, model and feature hashes, extraction events, cache reuse, and explicit document IDs. The frozen extractor on physical GPU 3 took 21.610439 seconds including worker startup and exit, 0.360174 GPU-minutes of the 15-minute ceiling. All remaining operations used CPU. The confirm command exited 2 before data access. This dev release has no holdout reader.
- **Sampling.** Seed 42 permuted sorted numeric form IDs. The first 89 supplied the library and training data. The first 69 of those supplied inner codebooks and donors for tuning on the other 20. Public codecs were then refit on the 89. The remaining 60 supplied only evaluation targets. BIO spans used union boxes, O words were individual “other” regions. Width ≥22 and height ≥8 on the 1000-unit grid, at least two characters and an alphanumeric were required. Farthest-first center spacing ≥0.035, starting at median area, gave up to 16 regions per page and four evaluation targets per page. 2,382 regions yielded 5,360 crops including masked contexts and 596 degraded views. Frozen DINOv2-wReg-B used full-crop bicubic 224 × 224 resizing, ImageNet normalization, FP32 and final CLS. Raw and L2-normalized 768-vectors remain in the ignored local cache.
- **Receiver simulation.** One region is missing at a time. A surviving grayscale base view has roughly 5× spatial downsampling per axis and Gaussian noise σ=12 in 8-bit units. The surrounding crop masks the target white. The private initial fill copies a nonoverlapping same-page region minimizing normalized center distance plus 0.23 times the L1 log-size difference. This uses existing receiver geometry and a real donor, with labels reserved for scoring. The simulated receiver has region locations, coarse evidence, and a public donor library before the incremental message. Results apply to these assumptions. The bit rates exclude delivery of an underlying page, segmentation or library.
- **Pools.** Confidence is 0.85 times coarse cosine plus 0.15 times masked-context cosine to each clean candidate, minus 0.045 times L1 log-size difference. Retrieval adds 0.20 times context-to-context cosine to choose 256 fit crops. The receiver sorts that set by confidence or shuffles it once per target (seed 713 for dev). Zero-bit chooses the most confident option including the fill. The generator uses no sketch or clean target vector. This tests adaptive selection over a fixed pool. It does not test sequential sketch-conditioned generation.
- **Scoring.** D is squared distance between unit features. All methods can retain the fill. Harmful acceptance is the fraction of all targets for which the selected D strictly exceeds fill D. Regret subtracts the best available D including the fill. NER uses exact type and OCR uses multiset Dice of adjacent characters in normalized, case-folded FUNSD transcriptions, including spaces. This measures annotated content overlap without running OCR. Cases with rejection score the actual copied donor.
- **Sketch.** A public standard Gaussian matrix (seed 4001) projects x minus the fit mean. Per-row Lloyd quantizers were fit using only library vectors. Decode y from the packed symbols. For a set of m rows, estimate x−b by Aᵀ(y−A(b−μ))/m and score edits by twice its inner product with the edit minus squared edit norm. Naive uses the largest strictly positive estimate. MultAware uses a fit-calibrated threshold per B and K. SplitVal nominates the maximum from the first half and checks only that candidate against a separately fitted threshold on the second half. All thresholds minimize inner calibration D on both orders over nonnegative cutoffs. They may equal zero. The 1/2/4-bit search favored one bit per row throughout.
- **Direct.** PCA of clean fit vectors followed by interleaved PC groups and independent k-means codebooks, two initializations per group. The inner search compared 4/8 bits per index and 64/128/256 PCs. The decoder selects the closest option to the reconstructed vector including the initial fill, without an acceptance margin. Both encoders take clean x and fixed public settings only. No fill, tag, text, target norm, per-patch scale or candidate index was sent. The oracle is an unimplementable reference. Zero-bit transmits nothing.

| Total bits | Sketch rows × bits | Split selection + validation | PQ indices × bits | PCs | Packet bytes |
|---:|---:|---:|---:|---:|---:|
|32|32 × 1|16 + 16|4 × 8|128|4|
|64|64 × 1|32 + 32|8 × 8|64|8|
|128|128 × 1|64 + 64|16 × 8|128|16|
|256|256 × 1|128 + 128|32 × 8|64|32|

## Reproduction and evidence

Run inside this experiment directory with the supplied environment. Feature extraction was initially invoked separately, then the dev command used its verified cache. The dev command also prepares the cache on a fresh run.

```bash
export CUDA_VISIBLE_DEVICES=3
PY=$SEMCOM_DATA_ROOT/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python
"$PY" -B run_experiment.py --mode dev
"$PY" -B verify_results.py
```

[Document results](per_unit_results.csv) contain 7,200 unique document × rate × K × method rows. Unprefixed columns are ranked and shuffled columns have the shuffled_ prefix. [Summary](summary.json) gives all cells, paired differences, confidence intervals, gates and failures. [Fit choices](fit_settings.json) include inner losses and thresholds. [Candidate metrics](candidate_metrics.csv.gz) contain 61,440 alternatives plus 240 rank-zero fills. [Selections](selected_ranks.csv.gz) use ranked IDs for both orders. The [independent check](verify_results.py) reconstructed every document row from these logs, verified all 240 aggregate cells and checked full-pool paired comparisons and gate decisions.
