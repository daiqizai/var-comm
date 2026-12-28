# R8-C3 | Does ordinary refinement reverse posterior axis risk?

**KILL at C3-G1.** On OI-R6-DEV128, energy-ranked PCA from 2 to 6 bits reduced posterior pixel MSE by **11.747%** (simultaneous 95% interval **11.284% to 12.210%**). Axis distortion **fell 23.786%** (22.534% to 25.038% decrease). All 128 image contributions fell. The joint gate required at least 20% MSE improvement and a 10% axis increase, including both lower bounds.

The independent FIT decoder also reduced axis risk by 23.996%. Haar reduced empirical axis risk by 7.341%. On the 32 external textures the PCA point estimate for MSE reduction reached 20.889%, with a lower bound of 14.891%, while axis risk fell 28.347%. For both ordinary codecs, even the simultaneous upper bound on aggregate axis change was negative for every registered refinement on both corpora with both decoders.

The deliberately folded code raised empirical axis risk **12.254%** on DEV, with a negligible **0.031%** MSE reduction. The instrumentation detects a reversal when perpendicular ambiguity is deliberately preserved. This does not establish a natural reversal or satisfy the joint trigger. The negative result is limited to these populations, DC treatment, reliability rule, codes and rates. It cannot disprove the existence theorem.

## Decision record

G1 is decisive. Later checks were run as requested for diagnosis only. No GPU, diffusion, further codec selection or confirmation experiment followed.

| Gate | Verdict | Evidence at the registered DEV PCA 2→6 comparison |
|---|---|---|
| C3-G1 | FAIL | Both lower bounds miss, with axis change −23.786% [−25.038, −22.534]. |
| C3-G2 | PASS | All exact empirical CND curves are nonincreasing within 1e−12. Independent relative change −21.480% [−22.622, −20.338], below the +1% ceiling. |
| C3-G3 | FAIL | 0/128 positive vs 80 required. Removing the seven largest absolute image-level axis differences gives −23.314% [−24.570, −22.058]. |
| C3-G4 | PASS | 100% mass at both endpoints with ≥20 distinct FIT images, zero backoff. Effective image count averages 113.97 at six bits. |
| C3-G5 | FAIL | FIT-only axis change −23.996% [−25.260, −22.731] vs required +5% and positive LB. MSE improves 11.859%. |
| C3-G6 | FAIL | Ineligible after G1. No positive excess exists to remove. Six-bit empirical MSE gap −1.727% [−1.945, −1.509] lies inside ±2%. |
| C3-G7 | FAIL | Same selected ordering, same payloads, reference law, MSE and axis risk. Proposed gain over classical 0% [0, 0] vs required 5%. |
| C3-G8 | PASS | All prefixes round-trip, every occupied parent splits, all data identities checked, ordinary ranks exclude folded features. Guard recorded zero violations. |

For G6 the registered ratio is (ordinary long axis − proposed long axis)/(ordinary long axis − ordinary short axis). The denominator is negative. The sequential rule prohibits evaluating this ratio after G1 fails. The stored linear contrast subtracts 0.8 times that denominator from the numerator and cannot certify removal here. At six bits both structural orders reduce empirical axis risk relative to PCA by 10.064% [9.117, 11.010]. **Classical optimization absorbs the entire observed gain.** Although the six-bit equivalence test succeeds, the two- and eight-bit empirical MSE intervals extend slightly below −2%. Whole-curve equivalence is unproven.

## Design and population

- OI-R6-FIT128 supplied all training data. The 128 disjoint OI-R6-DEV128 images are **reused DEV data from R6-P1**, previously exposed. The fresh external sensitivity check uses exactly the 32 canonical physical textures in USC-SIPI-TEX32-CLEAN, with 13 clean Brodatz, 12 outdoor, and 7 smaller textures. One cluster per base group. No duplicate scans, rotations, mosaics or masks were added. Every image byte hash and dimension was checked against a pinned manifest. Only the three specified manifests supplied image paths.
- Read the original raster with Pillow, convert to 8-bit L, divide by 255, take complete nonoverlapping 16×16 patches anchored at top left, dropping incomplete right/bottom edges. Subtract each patch mean before coding and scoring. MSE is per-pixel squared error of centered contrast. No DC, original brightness, grid position or retention mask reaches the decoder. This is a rate per retained patch experiment, with no full-image reconstruction claim.
- For every candidate use unit-grid horizontal and vertical differences (central inside, one-sided at edges). With a, b, c the patch averages of horizontal square, vertical square and cross product, respectively, take the gradient axis ½ atan2(2c,a−b) mod π. Retain energy a+b above the pooled FIT 10th percentile **0.00001728601980007689** and coherency hypot(a−b,2c)/(a+b) above the FIT 35th percentile **0.2815051947693743**. Flat patches have zero coherency. Thresholds were fixed before DEV decoding.
- Grid → retained counts were 366,400 → 225,154 FIT, 368,960 → 221,670 DEV and 109,568 → 55,221 USC. All clusters contributed, with minima 560, 686 and 47 respectively. Within each population choose an image uniformly then a retained patch uniformly within that image. Thus an image with more patches receives no extra weight. FIT quantile thresholds use pooled patches. The covariance, training objectives and reference probabilities use the image-balanced law.
- All codecs send fixed-length MSB-first binary prefixes, 2, 4, 6 or 8 bits, sharing a frozen transform/ordering. Group packing uses exactly r×n payload bits, with any terminal byte padding excluded. No mode choice per patch or variable-length cost. Integer right shift recovers every coarser label. Each occupied parent has at least two occupied children at the next registered rate across its population. The ledger stores cell counts at each depth separately for every original image. A single image need not occupy all its population's children.

## Frozen orderings

1. **Ordinary-Energy-PCA** uses the first eight eigenvectors of centered FIT covariance by descending variance. Each coordinate sends one sign bit about its FIT mean. No orientation statistic enters the ranking.
2. **Ordinary-Wavelet-BitPlane** uses an orthonormal 2D Haar pyramid with 255 detail coefficients. At these rates only the first binary sign plane is transmitted. Rank those scalar bits by decreasing exact FIT squared-error reduction from a single scalar centroid to two conditional centroids split at zero, with zero on the positive side. This is optimal for the additive orthogonal scalar reconstruction objective over that sign plane. Posterior sampling is scored separately. No folded or orientation signal determines the order.
3. **Deliberately-Folded** alone sends the high bits of floor(256 × fractional part of 2θ/π). This isolated diagnostic has no place in either optimization bank.
4. **Classical-StructOpt-Ordering** and **Proposed-CND-Aware-Ordering** share 18 one-bit coordinates, comprising the eight PCA signs (0–7), eight Haar signs (8–15), and two diagonal first derivatives of a Gaussian with σ=4 pixels (16–17). Each adds two unused bits at a time, starts each depth with all pair extensions plus the PCA fallback, retains feasible prefixes within ±2% of FIT posterior PCA MSE at every scored depth and tries one round of coordinate swaps/replacements around the four leaders. Beam width four, deterministic ties, common cached subset scores. This finite search does not establish global optimality.
5. Classical minimizes summed empirical FIT posterior axis risks at the scored depths. Proposed minimizes the sum of positive **local** excesses, then the same classical objective. For parent P of mass p with children Pj of conditional weights αj, the local quadratic term is p Σj αj (Pj−P)ᵀD(Pj−P). Expanding it gives the weighted child risk sum minus weighted parent risk, computed exactly from sorted-angle moments. Taking positive parts per parent prevents cancellation across parents. Both picked **16,17 → 2,3 → 1,4 → 6,7**. The classical winning path had no positive local term at any depth. All choices were frozen before DEV scoring.

## Risk and inference

The empirical posterior is an offline population functional. It conditions the whole declared evaluation law on a cell, including the source patch itself. Independent draws from that law preserve its marginal exactly. Population knowledge is unavailable to a deployed receiver. The separate reference decoder uses only the FIT bank, its weights and the received prefix. Where a FIT cell is empty it removes a trailing bit at a time until supported. FIT64 restricts the bank to the first 64 manifest images while retaining the full FIT transform.

For source vector x and conditional reference mean μ, analytic MSE is ‖x−μ‖²/256 plus the bank's within-cell variance V per pixel. Empirical averaging gives 2V. For independent decoding it equals source V + reference V + squared cell-mean bias per pixel. For axis loss sort reference angles and use weighted prefix sums of unit vectors to flip the sign of negative dot products outside θ ± π/2. This integrates 2−2|cos Δ| over all draws. For CND use 1 minus the source doubled-angle vector dotted with the conditional mean doubled-angle vector. In the empirical case this averages to 1−Σ p(c)|E(exp(2iθ) given c)|². Conditional expectation onto a finer partition increases the squared projected norm, so this risk cannot increase. The independent reference may differ.

For deterministic axis Bayes decoding, maximizing expected absolute projection is equivalent to maximizing the norm of a signed sum of weighted unit vectors. Along a half-circle the maximizing signs change at most once up to global sign. Enumerating the sorted cuts gives the optimal axis for the decoder's reference law. The independent column evaluates that FIT decision on new sources. No marginal realism credit is assigned to deterministic decisions.

Each image contributes its mean conditional losses. The paired bootstrap resamples these rows 10,000 times with replacement, independently for each corpus and jointly across all methods and rates within a corpus (NumPy seed 830621). It holds the fitted transforms and posterior functionals fixed. The intervals describe cluster variation in these scores. They omit uncertainty from refitting the empirical reference law or training bank. The 32-cluster check is exploratory.

For each contrast use the bootstrap SD. Take the higher empirical 95th percentile of the per-draw maximum absolute centered deviation divided by its SD across **464** contrasts (347 varying), giving **3.56500**. Intervals use estimate ± this multiplier times SD. Degenerate resamples retain point intervals, including 0/128 observed positives, which cannot exclude unseen population events. The joint family includes all four refinements, both corpora, both decoders, FIT64, support, sign and trim checks, linear remedy margins, MSE equivalence and axis comparisons. Integrity and exact nesting are deterministic checks. The raw contrast CSV preserves full precision. Symmetric support intervals are shown unclipped, so an upper endpoint can slightly exceed 100%. No discovery was selected from secondary comparisons.

## Stage A · synthetic verification

For uniform θ on [0,π), the source is (cos 2θ, sin 2θ, √2 cos 4θ, √2 sin 4θ). With w = π/(2m) the folded squared vector error is 6−4 sinc²(2w), using sinc(x) = sin(x)/x. Axis risk is 2−2(1−cos w+w−sin w)/w². The unresolved perpendicular branch cancels the doubled-angle mean. Independent quadrature integrates the triangular density of absolute angular differences over both branches. Synthetic MSE is the summed squared vector error.

| Bins | Bits | MSE | Axis | CND | Max absolute quadrature gap |
| --- | --- | --- | --- | --- | --- |
| 1 | 0 | 6.000000000 | 0.726760455 | 1.000000000 | 1.11e-16 |
| 2 | 1 | 4.378861062 | 0.796516380 | 1.000000000 | 4.44e-16 |
| 4 | 2 | 2.757722123 | 0.882891096 | 1.000000000 | 4.44e-16 |
| 8 | 3 | 2.201435186 | 0.937884838 | 1.000000000 | 1.78e-15 |
| 16 | 4 | 2.051140677 | 0.968093776 | 1.000000000 | 9.77e-15 |
| 32 | 5 | 2.012834544 | 0.983840291 | 1.000000000 | 1.23e-14 |
| 64 | 6 | 2.003211730 | 0.991869214 | 1.000000000 | 1.03e-13 |

From 1 to 64 bins the changes are -66.6131% MSE and +36.4781% axis. The four-bin direct code has MSE 2.757722123, axis 0.100717593 and CND 0.189430531. Folded/direct axis ratio is 8.7660067× at equal MSE.

At angles (0, π/4, π/2, 3π/4) use alternating signs z = (1, −1, 1, −1).

| Distance matrix | zᵀDz |
| --- | --- |
| Axis | +3.313708499 |
| Matched CND | +0.000000000 |
| Square root of axis | -0.466080668 |

The positive value on a zero-sum vector proves failure of conditional negative definiteness. One negative value for the square root proves nothing global about that distance.

## FIT search diagnostics

Training risks use the empirical FIT law. Q+ sums positive weighted quadratic terms over parents at the indicated two-bit extension. Coordinates are zero based.

PCA variances in order are 0.8730743, 0.7607387, 0.2595355, 0.2070713, 0.1865743, 0.1043990, 0.0887589, 0.0814828. Haar detail indices are [0, 1, 2, 6, 4, 5, 3, 8], with respective scalar MSE gains 0.2633874, 0.2234851, 0.0516716, 0.0373802, 0.0371616, 0.0370139, 0.0366988, 0.0321994.

| Codec | Bits | Prefix | FIT MSE | Gap vs PCA | FIT axis | Q+ |
| --- | --- | --- | --- | --- | --- | --- |
| PCA | 2 | 0,1 | 0.02348907 | +0.0000% | 0.68227582 | 0.00000000 |
| PCA | 4 | 0,1,2,3 | 0.02162374 | +0.0000% | 0.55727933 | 0.00000000 |
| PCA | 6 | 0,1,2,3,4,5 | 0.02066281 | +0.0000% | 0.51734068 | 0.00000000 |
| PCA | 8 | 0,1,2,3,4,5,6,7 | 0.01980332 | +0.0000% | 0.46538453 | 0.00000000 |
| Haar | 2 | 8,9 | 0.02355137 | +0.2653% | 0.68645745 | 0.00000000 |
| Haar | 4 | 8,9,10,11 | 0.02251220 | +4.1087% | 0.67470431 | 0.00000000 |
| Haar | 6 | 8,9,10,11,12,13 | 0.02172663 | +5.1484% | 0.63551745 | 0.00000000 |
| Haar | 8 | 8,9,10,11,12,13,14,15 | 0.02096479 | +5.8650% | 0.59460087 | 0.00000000 |
| Classical | 2 | 16,17 | 0.02303954 | -1.9138% | 0.59069187 | 0.00000000 |
| Classical | 4 | 16,17,2,3 | 0.02140201 | -1.0254% | 0.53065397 | 0.00000000 |
| Classical | 6 | 16,17,2,3,1,4 | 0.02031127 | -1.7013% | 0.46273208 | 0.00000000 |
| Classical | 8 | 16,17,2,3,1,4,6,7 | 0.01944380 | -1.8155% | 0.43095268 | 0.00000000 |
| Proposed | 2 | 16,17 | 0.02303954 | -1.9138% | 0.59069187 | 0.00000000 |
| Proposed | 4 | 16,17,2,3 | 0.02140201 | -1.0254% | 0.53065397 | 0.00000000 |
| Proposed | 6 | 16,17,2,3,1,4 | 0.02031127 | -1.7013% | 0.46273208 | 0.00000000 |
| Proposed | 8 | 16,17,2,3,1,4,6,7 | 0.01944380 | -1.8155% | 0.43095268 | 0.00000000 |

## OI-R6-DEV128 · 128 image clusters

### Rates and exact losses

Emp denotes the empirical posterior. FIT uses 128 independent reference images and FIT64 the smaller PCA bank. V refers to the reference variance weighted by target cell mass. Bayes is deterministic axis risk. TV compares the source and induced reference orientation marginals in 18 equal bins over [0,π). Bias² measures the cell-mean mismatch per pixel. Values are rounded for display.

| Codec | Law | Bits | V | MSE | Axis | CND | Bayes | TV | Bias² |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PCA | Emp | 2 | 0.01130800 | 0.02261601 | 0.67852772 | 0.93624057 | 0.49135042 | 0.00000000 | 0.00000000 |
| PCA | Emp | 4 | 0.01043997 | 0.02087994 | 0.55713191 | 0.78988137 | 0.36490325 | 0.00000000 | 0.00000000 |
| PCA | Emp | 6 | 0.00997964 | 0.01995929 | 0.51713161 | 0.73683588 | 0.33992417 | 0.00000000 | 0.00000000 |
| PCA | Emp | 8 | 0.00957078 | 0.01914157 | 0.46441265 | 0.66636553 | 0.30331449 | 0.00000000 | 0.00000000 |
| PCA | FIT | 2 | 0.01174525 | 0.02305507 | 0.68038925 | 0.93757729 | 0.49137304 | 0.01772369 | 0.00000182 |
| PCA | FIT | 4 | 0.01081038 | 0.02125622 | 0.55732267 | 0.78944348 | 0.36506672 | 0.01730006 | 0.00000587 |
| PCA | FIT | 6 | 0.01032874 | 0.02032088 | 0.51712535 | 0.73618834 | 0.34029767 | 0.01606446 | 0.00001249 |
| PCA | FIT | 8 | 0.00989421 | 0.01950017 | 0.46534607 | 0.66677425 | 0.30534865 | 0.01540660 | 0.00003518 |
| PCA | FIT64 | 2 | 0.01199897 | 0.02331052 | 0.67980706 | 0.93642895 | 0.49189236 | 0.02737927 | 0.00000355 |
| PCA | FIT64 | 4 | 0.01101168 | 0.02146327 | 0.55333562 | 0.78420875 | 0.36521874 | 0.02699344 | 0.00001162 |
| PCA | FIT64 | 6 | 0.01052258 | 0.02052449 | 0.51372057 | 0.73145386 | 0.34065794 | 0.02659310 | 0.00002227 |
| PCA | FIT64 | 8 | 0.01006327 | 0.01969016 | 0.46220756 | 0.66246109 | 0.30609563 | 0.02454949 | 0.00005611 |
| Haar | Emp | 2 | 0.01133579 | 0.02267159 | 0.68293244 | 0.94131819 | 0.49957029 | 0.00000000 | 0.00000000 |
| Haar | Emp | 4 | 0.01082597 | 0.02165195 | 0.67061902 | 0.92601671 | 0.49201520 | 0.00000000 | 0.00000000 |
| Haar | Emp | 6 | 0.01044874 | 0.02089748 | 0.63279689 | 0.87883867 | 0.44862664 | 0.00000000 | 0.00000000 |
| Haar | Emp | 8 | 0.01008743 | 0.02017487 | 0.59248560 | 0.82743030 | 0.40724796 | 0.00000000 | 0.00000000 |
| Haar | FIT | 2 | 0.01177393 | 0.02311138 | 0.68469767 | 0.94256240 | 0.49959496 | 0.01781077 | 0.00000166 |
| Haar | FIT | 4 | 0.01125439 | 0.02208487 | 0.67264604 | 0.92760845 | 0.49209142 | 0.01776482 | 0.00000451 |
| Haar | FIT | 6 | 0.01086630 | 0.02132752 | 0.63417294 | 0.87965496 | 0.44913639 | 0.01685214 | 0.00001247 |
| Haar | FIT | 8 | 0.01048854 | 0.02060980 | 0.59383740 | 0.82851011 | 0.40992544 | 0.01562217 | 0.00003383 |
| Folded | Emp | 2 | 0.01361411 | 0.02722822 | 0.88218536 | 0.99894689 | 0.59266433 | 0.00000000 | 0.00000000 |
| Folded | Emp | 4 | 0.01361323 | 0.02722645 | 0.96684965 | 0.99867544 | 0.58506683 | 0.00000000 | 0.00000000 |
| Folded | Emp | 6 | 0.01360985 | 0.02721970 | 0.99029223 | 0.99842980 | 0.58459159 | 0.00000000 | 0.00000000 |
| Folded | Emp | 8 | 0.01359631 | 0.02719262 | 0.99549185 | 0.99753176 | 0.58397498 | 0.00000000 | 0.00000000 |
| Folded | FIT | 2 | 0.01408309 | 0.02769834 | 0.88188238 | 0.99900630 | 0.59343214 | 0.01296517 | 0.00000115 |
| Folded | FIT | 4 | 0.01408116 | 0.02769789 | 0.96701849 | 0.99885565 | 0.58552611 | 0.00728832 | 0.00000350 |
| Folded | FIT | 6 | 0.01407065 | 0.02769117 | 0.99069155 | 0.99882487 | 0.58555543 | 0.00709729 | 0.00001067 |
| Folded | FIT | 8 | 0.01405570 | 0.02768872 | 0.99684812 | 0.99888782 | 0.58627914 | 0.00705387 | 0.00003671 |
| Classical | Emp | 2 | 0.01110595 | 0.02221191 | 0.59476242 | 0.83769962 | 0.41453063 | 0.00000000 | 0.00000000 |
| Classical | Emp | 4 | 0.01034548 | 0.02069096 | 0.53479968 | 0.76389388 | 0.40198082 | 0.00000000 | 0.00000000 |
| Classical | Emp | 6 | 0.00980733 | 0.01961466 | 0.46508934 | 0.67175018 | 0.31588693 | 0.00000000 | 0.00000000 |
| Classical | Emp | 8 | 0.00939406 | 0.01878811 | 0.43232480 | 0.62696398 | 0.28076503 | 0.00000000 | 0.00000000 |
| Classical | FIT | 2 | 0.01151478 | 0.02262224 | 0.59283764 | 0.83469330 | 0.41464275 | 0.01734331 | 0.00000151 |
| Classical | FIT | 4 | 0.01069021 | 0.02104044 | 0.53353769 | 0.76174097 | 0.40241296 | 0.01682518 | 0.00000476 |
| Classical | FIT | 6 | 0.01014986 | 0.01996951 | 0.46490307 | 0.67091558 | 0.31635307 | 0.01598384 | 0.00001233 |
| Classical | FIT | 8 | 0.00970477 | 0.01912846 | 0.43294667 | 0.62695622 | 0.28198375 | 0.01503678 | 0.00002963 |
| Proposed | Emp | 2 | 0.01110595 | 0.02221191 | 0.59476242 | 0.83769962 | 0.41453063 | 0.00000000 | 0.00000000 |
| Proposed | Emp | 4 | 0.01034548 | 0.02069096 | 0.53479968 | 0.76389388 | 0.40198082 | 0.00000000 | 0.00000000 |
| Proposed | Emp | 6 | 0.00980733 | 0.01961466 | 0.46508934 | 0.67175018 | 0.31588693 | 0.00000000 | 0.00000000 |
| Proposed | Emp | 8 | 0.00939406 | 0.01878811 | 0.43232480 | 0.62696398 | 0.28076503 | 0.00000000 | 0.00000000 |
| Proposed | FIT | 2 | 0.01151478 | 0.02262224 | 0.59283764 | 0.83469330 | 0.41464275 | 0.01734331 | 0.00000151 |
| Proposed | FIT | 4 | 0.01069021 | 0.02104044 | 0.53353769 | 0.76174097 | 0.40241296 | 0.01682518 | 0.00000476 |
| Proposed | FIT | 6 | 0.01014986 | 0.01996951 | 0.46490307 | 0.67091558 | 0.31635307 | 0.01598384 | 0.00001233 |
| Proposed | FIT | 8 | 0.00970477 | 0.01912846 | 0.43294667 | 0.62695622 | 0.28198375 | 0.01503678 | 0.00002963 |

### Paired refinements with simultaneous 95% intervals

All entries are percentages. GM = 1 − long/short for MSE. GA and GC = long/short − 1 for axis and CND. Positive GA indicates reversal.

| Codec | Law | Bits | GM % | GA % | GC % |
| --- | --- | --- | --- | --- | --- |
| PCA | Emp | 2→6 | 11.747 [11.284, 12.210] | -23.786 [-25.038, -22.534] | -21.298 [-22.428, -20.169] |
| PCA | Emp | 2→4 | 7.676 [7.346, 8.006] | -17.891 [-19.076, -16.706] | -15.633 [-16.667, -14.598] |
| PCA | Emp | 4→6 | 4.409 [4.197, 4.622] | -7.180 [-7.786, -6.573] | -6.716 [-7.249, -6.183] |
| PCA | Emp | 6→8 | 4.097 [3.868, 4.326] | -10.194 [-10.820, -9.569] | -9.564 [-10.161, -8.967] |
| PCA | FIT | 2→6 | 11.859 [11.383, 12.336] | -23.996 [-25.260, -22.731] | -21.480 [-22.622, -20.338] |
| PCA | FIT | 2→4 | 7.802 [7.468, 8.137] | -18.088 [-19.288, -16.887] | -15.800 [-16.847, -14.752] |
| PCA | FIT | 4→6 | 4.400 [4.163, 4.638] | -7.213 [-7.826, -6.599] | -6.746 [-7.285, -6.206] |
| PCA | FIT | 6→8 | 4.039 [3.818, 4.260] | -10.013 [-10.633, -9.392] | -9.429 [-10.025, -8.832] |
| PCA | FIT64 | 2→6 | 11.952 [11.468, 12.436] | -24.431 [-25.721, -23.142] | -21.889 [-23.056, -20.722] |
| PCA | FIT64 | 2→4 | 7.925 [7.584, 8.265] | -18.604 [-19.838, -17.370] | -16.255 [-17.336, -15.175] |
| PCA | FIT64 | 4→6 | 4.374 [4.134, 4.613] | -7.159 [-7.769, -6.549] | -6.727 [-7.264, -6.190] |
| PCA | FIT64 | 6→8 | 4.065 [3.839, 4.291] | -10.027 [-10.650, -9.405] | -9.432 [-10.029, -8.835] |
| Haar | Emp | 2→6 | 7.825 [7.494, 8.157] | -7.341 [-7.757, -6.925] | -6.637 [-7.013, -6.262] |
| Haar | Emp | 2→4 | 4.497 [4.307, 4.688] | -1.803 [-1.968, -1.638] | -1.626 [-1.765, -1.486] |
| Haar | Emp | 4→6 | 3.485 [3.296, 3.673] | -5.640 [-5.973, -5.307] | -5.095 [-5.399, -4.790] |
| Haar | Emp | 6→8 | 3.458 [3.320, 3.596] | -6.370 [-6.720, -6.021] | -5.850 [-6.163, -5.536] |
| Haar | FIT | 2→6 | 7.719 [7.391, 8.046] | -7.379 [-7.784, -6.974] | -6.674 [-7.043, -6.305] |
| Haar | FIT | 2→4 | 4.442 [4.250, 4.633] | -1.760 [-1.920, -1.600] | -1.587 [-1.722, -1.451] |
| Haar | FIT | 4→6 | 3.429 [3.251, 3.607] | -5.720 [-6.047, -5.392] | -5.170 [-5.471, -4.868] |
| Haar | FIT | 6→8 | 3.365 [3.227, 3.503] | -6.360 [-6.716, -6.005] | -5.814 [-6.135, -5.494] |
| Folded | Emp | 2→6 | 0.031 [-0.004, 0.067] | 12.254 [12.163, 12.346] | -0.052 [-0.109, 0.005] |
| Folded | Emp | 2→4 | 0.006 [-0.007, 0.020] | 9.597 [9.515, 9.679] | -0.027 [-0.078, 0.023] |
| Folded | Emp | 4→6 | 0.025 [-0.002, 0.052] | 2.425 [2.408, 2.441] | -0.025 [-0.040, -0.009] |
| Folded | Emp | 6→8 | 0.099 [0.076, 0.123] | 0.525 [0.500, 0.550] | -0.090 [-0.114, -0.065] |
| Folded | FIT | 2→6 | 0.026 [-0.026, 0.078] | 12.338 [12.218, 12.459] | -0.018 [-0.102, 0.066] |
| Folded | FIT | 2→4 | 0.002 [-0.013, 0.016] | 9.654 [9.569, 9.738] | -0.015 [-0.063, 0.033] |
| Folded | FIT | 4→6 | 0.024 [-0.018, 0.066] | 2.448 [2.401, 2.495] | -0.003 [-0.051, 0.044] |
| Folded | FIT | 6→8 | 0.009 [-0.011, 0.029] | 0.621 [0.596, 0.647] | 0.006 [-0.019, 0.032] |
| Classical | Emp | 2→6 | 11.693 [11.276, 12.110] | -21.802 [-22.974, -20.631] | -19.810 [-20.892, -18.728] |
| Classical | Emp | 2→4 | 6.847 [6.573, 7.122] | -10.082 [-10.956, -9.208] | -8.811 [-9.559, -8.062] |
| Classical | Emp | 4→6 | 5.202 [4.970, 5.434] | -13.035 [-14.025, -12.045] | -12.062 [-12.959, -11.165] |
| Classical | Emp | 6→8 | 4.214 [3.939, 4.489] | -7.045 [-7.613, -6.476] | -6.667 [-7.203, -6.131] |
| Classical | FIT | 2→6 | 11.726 [11.314, 12.138] | -21.580 [-22.746, -20.414] | -19.621 [-20.700, -18.542] |
| Classical | FIT | 2→4 | 6.992 [6.721, 7.263] | -10.003 [-10.881, -9.124] | -8.740 [-9.491, -7.989] |
| Classical | FIT | 4→6 | 5.090 [4.863, 5.317] | -12.864 [-13.844, -11.884] | -11.923 [-12.813, -11.034] |
| Classical | FIT | 6→8 | 4.212 [3.931, 4.493] | -6.874 [-7.430, -6.317] | -6.552 [-7.083, -6.022] |
| Proposed | Emp | 2→6 | 11.693 [11.276, 12.110] | -21.802 [-22.974, -20.631] | -19.810 [-20.892, -18.728] |
| Proposed | Emp | 2→4 | 6.847 [6.573, 7.122] | -10.082 [-10.956, -9.208] | -8.811 [-9.559, -8.062] |
| Proposed | Emp | 4→6 | 5.202 [4.970, 5.434] | -13.035 [-14.025, -12.045] | -12.062 [-12.959, -11.165] |
| Proposed | Emp | 6→8 | 4.214 [3.939, 4.489] | -7.045 [-7.613, -6.476] | -6.667 [-7.203, -6.131] |
| Proposed | FIT | 2→6 | 11.726 [11.314, 12.138] | -21.580 [-22.746, -20.414] | -19.621 [-20.700, -18.542] |
| Proposed | FIT | 2→4 | 6.992 [6.721, 7.263] | -10.003 [-10.881, -9.124] | -8.740 [-9.491, -7.989] |
| Proposed | FIT | 4→6 | 5.090 [4.863, 5.317] | -12.864 [-13.844, -11.884] | -11.923 [-12.813, -11.034] |
| Proposed | FIT | 6→8 | 4.212 [3.931, 4.493] | -6.874 [-7.430, -6.317] | -6.552 [-7.083, -6.022] |

### Reference coverage and calibration

Cell summaries include empty codes and show minimum / median / maximum. Effective images is the target-weighted inverse sum of squared conditional reference image shares. Support uses distinct images before backoff. Empty mass and patch counts refer to target codes without a same-depth FIT entry.

| Codec | Law | Bits | FIT patches/cell | Images/cell | Effective images | Support % [95%] | Empty mass % | Backed-off patches |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PCA | FIT | 2 | 55021 / 56286 / 57561 | 128 / 128 / 128 | 126.244 | 100.000 [100.000, 100.000] | 0.000000 | 0 |
| PCA | FIT | 4 | 12743 / 14065.5 / 15080 | 128 / 128 / 128 | 121.645 | 100.000 [100.000, 100.000] | 0.000000 | 0 |
| PCA | FIT | 6 | 2197 / 3104.5 / 6030 | 128 / 128 / 128 | 113.967 | 100.000 [100.000, 100.000] | 0.000000 | 0 |
| PCA | FIT | 8 | 360 / 758.5 / 2659 | 113 / 126 / 128 | 99.145 | 100.000 [100.000, 100.000] | 0.000000 | 0 |
| PCA | FIT64 | 2 | 27828 / 28547.5 / 29152 | 64 / 64 / 64 | 63.076 | 100.000 [100.000, 100.000] | 0.000000 | 0 |
| PCA | FIT64 | 4 | 6292 / 7131.5 / 7922 | 64 / 64 / 64 | 60.691 | 100.000 [100.000, 100.000] | 0.000000 | 0 |
| PCA | FIT64 | 6 | 1136 / 1563 / 3169 | 64 / 64 / 64 | 56.562 | 100.000 [100.000, 100.000] | 0.000000 | 0 |
| PCA | FIT64 | 8 | 179 / 386.5 / 1395 | 54 / 63 / 64 | 49.192 | 100.000 [100.000, 100.000] | 0.000000 | 0 |
| Haar | FIT | 2 | 54783 / 56330.5 / 57710 | 128 / 128 / 128 | 126.337 | 100.000 [100.000, 100.000] | 0.000000 | 0 |
| Haar | FIT | 4 | 7329 / 13971.5 / 21078 | 128 / 128 / 128 | 123.197 | 100.000 [100.000, 100.000] | 0.000000 | 0 |
| Haar | FIT | 6 | 521 / 2698.5 / 11512 | 120 / 128 / 128 | 115.662 | 100.000 [100.000, 100.000] | 0.000000 | 0 |
| Haar | FIT | 8 | 56 / 501.5 / 5795 | 42 / 122 / 128 | 102.775 | 100.000 [100.000, 100.000] | 0.000000 | 0 |
| Folded | FIT | 2 | 42264 / 56142 / 70606 | 128 / 128 / 128 | 118.664 | 100.000 [100.000, 100.000] | 0.000000 | 0 |
| Folded | FIT | 4 | 10045 / 11557.5 / 27800 | 128 / 128 / 128 | 112.499 | 100.000 [100.000, 100.000] | 0.000000 | 0 |
| Folded | FIT | 6 | 2470 / 2919 / 8877 | 128 / 128 / 128 | 108.191 | 100.000 [100.000, 100.000] | 0.000000 | 0 |
| Folded | FIT | 8 | 587 / 725.5 / 2290 | 119 / 126 / 128 | 97.831 | 100.000 [100.000, 100.000] | 0.000000 | 0 |
| Classical | FIT | 2 | 52391 / 56883 / 58997 | 128 / 128 / 128 | 123.611 | 100.000 [100.000, 100.000] | 0.000000 | 0 |
| Classical | FIT | 4 | 7896 / 14568.5 / 18843 | 128 / 128 / 128 | 119.800 | 100.000 [100.000, 100.000] | 0.000000 | 0 |
| Classical | FIT | 6 | 55 / 3385 / 9761 | 44 / 128 / 128 | 114.194 | 100.000 [100.000, 100.000] | 0.000000 | 0 |
| Classical | FIT | 8 | 0 / 738 / 3332 | 0 / 125 / 128 | 101.227 | 99.962 [99.946, 99.979] | 0.003691 | 8 |
| Proposed | FIT | 2 | 52391 / 56883 / 58997 | 128 / 128 / 128 | 123.611 | 100.000 [100.000, 100.000] | 0.000000 | 0 |
| Proposed | FIT | 4 | 7896 / 14568.5 / 18843 | 128 / 128 / 128 | 119.800 | 100.000 [100.000, 100.000] | 0.000000 | 0 |
| Proposed | FIT | 6 | 55 / 3385 / 9761 | 44 / 128 / 128 | 114.194 | 100.000 [100.000, 100.000] | 0.000000 | 0 |
| Proposed | FIT | 8 | 0 / 738 / 3332 | 0 / 125 / 128 | 101.227 | 99.962 [99.946, 99.979] | 0.003691 | 8 |

### Matched comparisons

Positive axis gain means lower proposed risk. The proposed and classical choices coincide. Both comparisons are retained for audit.

| Law | Bits | MSE gap vs PCA % | Axis gain vs PCA % | MSE gap vs classical % | Axis gain vs classical % |
| --- | --- | --- | --- | --- | --- |
| Emp | 2 | -1.787 [-2.029, -1.544] | 12.345 [10.997, 13.693] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| Emp | 4 | -0.905 [-1.092, -0.718] | 4.008 [2.876, 5.141] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| Emp | 6 | -1.727 [-1.945, -1.509] | 10.064 [9.117, 11.010] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| Emp | 8 | -1.847 [-2.060, -1.633] | 6.909 [5.863, 7.956] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| FIT | 2 | -1.877 [-2.115, -1.639] | 12.868 [11.510, 14.226] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| FIT | 4 | -1.015 [-1.194, -0.836] | 4.268 [3.139, 5.397] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| FIT | 6 | -1.729 [-1.964, -1.495] | 10.099 [9.146, 11.051] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| FIT | 8 | -1.906 [-2.123, -1.689] | 6.962 [5.920, 8.005] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |

## USC-SIPI-TEX32-CLEAN · 32 physical texture clusters

### Rates and exact losses

Emp denotes the empirical posterior. FIT uses 128 independent reference images and FIT64 the smaller PCA bank. V refers to the reference variance weighted by target cell mass. Bayes is deterministic axis risk. TV compares the source and induced reference orientation marginals in 18 equal bins over [0,π). Bias² measures the cell-mean mismatch per pixel. Values are rounded for display.

| Codec | Law | Bits | V | MSE | Axis | CND | Bayes | TV | Bias² |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PCA | Emp | 2 | 0.01529167 | 0.03058333 | 0.73264902 | 0.96363938 | 0.54702592 | 0.00000000 | 0.00000000 |
| PCA | Emp | 4 | 0.01343297 | 0.02686593 | 0.55576349 | 0.76112619 | 0.38049460 | 0.00000000 | 0.00000000 |
| PCA | Emp | 6 | 0.01209740 | 0.02419480 | 0.52496247 | 0.72096860 | 0.34515749 | 0.00000000 | 0.00000000 |
| PCA | Emp | 8 | 0.01070788 | 0.02141576 | 0.45561073 | 0.63349403 | 0.29366381 | 0.00000000 | 0.00000000 |
| PCA | FIT | 2 | 0.01174534 | 0.02721274 | 0.71691925 | 0.96909403 | 0.56408603 | 0.17382325 | 0.00017573 |
| PCA | FIT | 4 | 0.01082143 | 0.02475686 | 0.56798755 | 0.79385993 | 0.39376516 | 0.16770917 | 0.00050246 |
| PCA | FIT | 6 | 0.01069632 | 0.02388643 | 0.54515629 | 0.76149277 | 0.36666040 | 0.15424441 | 0.00109271 |
| PCA | FIT | 8 | 0.01048016 | 0.02321673 | 0.49299564 | 0.69282430 | 0.33168605 | 0.14900925 | 0.00202869 |
| PCA | FIT64 | 2 | 0.01199833 | 0.02747661 | 0.71949240 | 0.97124167 | 0.57096811 | 0.17572803 | 0.00018661 |
| PCA | FIT64 | 4 | 0.01102189 | 0.02495596 | 0.56591830 | 0.79052874 | 0.39547241 | 0.16796196 | 0.00050111 |
| PCA | FIT64 | 6 | 0.01089583 | 0.02407778 | 0.54412910 | 0.75923648 | 0.37024351 | 0.15436586 | 0.00108455 |
| PCA | FIT64 | 8 | 0.01065739 | 0.02339614 | 0.49229772 | 0.69113874 | 0.33758153 | 0.14841047 | 0.00203086 |
| Haar | Emp | 2 | 0.01529164 | 0.03058329 | 0.73615222 | 0.96748159 | 0.55640698 | 0.00000000 | 0.00000000 |
| Haar | Emp | 4 | 0.01428328 | 0.02856655 | 0.72829833 | 0.95764106 | 0.54060633 | 0.00000000 | 0.00000000 |
| Haar | Emp | 6 | 0.01291946 | 0.02583892 | 0.67681680 | 0.89557286 | 0.48369283 | 0.00000000 | 0.00000000 |
| Haar | Emp | 8 | 0.01094752 | 0.02189504 | 0.62652015 | 0.83303718 | 0.42697168 | 0.00000000 | 0.00000000 |
| Haar | FIT | 2 | 0.01177476 | 0.02727670 | 0.72080989 | 0.97349944 | 0.57442728 | 0.17399263 | 0.00021030 |
| Haar | FIT | 4 | 0.01124300 | 0.02593112 | 0.71476401 | 0.96514010 | 0.56429496 | 0.16920531 | 0.00040484 |
| Haar | FIT | 6 | 0.01085969 | 0.02488692 | 0.67424738 | 0.91352856 | 0.51978645 | 0.15653244 | 0.00110777 |
| Haar | FIT | 8 | 0.01045686 | 0.02385676 | 0.63847898 | 0.86802666 | 0.46954370 | 0.15235200 | 0.00245238 |
| Folded | Emp | 2 | 0.01724879 | 0.03449757 | 0.85822572 | 0.96600369 | 0.56277164 | 0.00000000 | 0.00000000 |
| Folded | Emp | 4 | 0.01719315 | 0.03438629 | 0.93045977 | 0.96082083 | 0.55761133 | 0.00000000 | 0.00000000 |
| Folded | Emp | 6 | 0.01708019 | 0.03416038 | 0.94978640 | 0.95755646 | 0.55589744 | 0.00000000 | 0.00000000 |
| Folded | Emp | 8 | 0.01662422 | 0.03324844 | 0.94752796 | 0.94947374 | 0.55077676 | 0.00000000 | 0.00000000 |
| Folded | FIT | 2 | 0.01401352 | 0.03141795 | 0.87868060 | 0.99360125 | 0.58373436 | 0.09635394 | 0.00015564 |
| Folded | FIT | 4 | 0.01401895 | 0.03142694 | 0.96148164 | 0.99298374 | 0.57836738 | 0.07174122 | 0.00021485 |
| Folded | FIT | 6 | 0.01402673 | 0.03143975 | 0.98531034 | 0.99338799 | 0.57801798 | 0.07152340 | 0.00033283 |
| Folded | FIT | 8 | 0.01401625 | 0.03144074 | 0.99106581 | 0.99309531 | 0.57841667 | 0.07179687 | 0.00080027 |
| Classical | Emp | 2 | 0.01484655 | 0.02969310 | 0.57225616 | 0.78096612 | 0.39761173 | 0.00000000 | 0.00000000 |
| Classical | Emp | 4 | 0.01311445 | 0.02622891 | 0.49221666 | 0.68492803 | 0.34677296 | 0.00000000 | 0.00000000 |
| Classical | Emp | 6 | 0.01173404 | 0.02346809 | 0.45949854 | 0.64224301 | 0.31379395 | 0.00000000 | 0.00000000 |
| Classical | Emp | 8 | 0.01037502 | 0.02075004 | 0.39839413 | 0.56542216 | 0.25638951 | 0.00000000 | 0.00000000 |
| Classical | FIT | 2 | 0.01151683 | 0.02660209 | 0.58400436 | 0.81471712 | 0.40964637 | 0.17330371 | 0.00023871 |
| Classical | FIT | 4 | 0.01074353 | 0.02444945 | 0.51095433 | 0.72527905 | 0.38515035 | 0.16711448 | 0.00059146 |
| Classical | FIT | 6 | 0.01016743 | 0.02327914 | 0.47427868 | 0.67467581 | 0.34363336 | 0.15358218 | 0.00137766 |
| Classical | FIT | 8 | 0.01007728 | 0.02271471 | 0.43603139 | 0.62470964 | 0.29346555 | 0.15080461 | 0.00226240 |
| Proposed | Emp | 2 | 0.01484655 | 0.02969310 | 0.57225616 | 0.78096612 | 0.39761173 | 0.00000000 | 0.00000000 |
| Proposed | Emp | 4 | 0.01311445 | 0.02622891 | 0.49221666 | 0.68492803 | 0.34677296 | 0.00000000 | 0.00000000 |
| Proposed | Emp | 6 | 0.01173404 | 0.02346809 | 0.45949854 | 0.64224301 | 0.31379395 | 0.00000000 | 0.00000000 |
| Proposed | Emp | 8 | 0.01037502 | 0.02075004 | 0.39839413 | 0.56542216 | 0.25638951 | 0.00000000 | 0.00000000 |
| Proposed | FIT | 2 | 0.01151683 | 0.02660209 | 0.58400436 | 0.81471712 | 0.40964637 | 0.17330371 | 0.00023871 |
| Proposed | FIT | 4 | 0.01074353 | 0.02444945 | 0.51095433 | 0.72527905 | 0.38515035 | 0.16711448 | 0.00059146 |
| Proposed | FIT | 6 | 0.01016743 | 0.02327914 | 0.47427868 | 0.67467581 | 0.34363336 | 0.15358218 | 0.00137766 |
| Proposed | FIT | 8 | 0.01007728 | 0.02271471 | 0.43603139 | 0.62470964 | 0.29346555 | 0.15080461 | 0.00226240 |

### Paired refinements with simultaneous 95% intervals

All entries are percentages. GM = 1 − long/short for MSE. GA and GC = long/short − 1 for axis and CND. Positive GA indicates reversal.

| Codec | Law | Bits | GM % | GA % | GC % |
| --- | --- | --- | --- | --- | --- |
| PCA | Emp | 2→6 | 20.889 [14.891, 26.887] | -28.347 [-37.634, -19.060] | -25.183 [-33.433, -16.932] |
| PCA | Emp | 2→4 | 12.155 [7.321, 16.989] | -24.143 [-33.685, -14.601] | -21.015 [-29.513, -12.518] |
| PCA | Emp | 4→6 | 9.942 [4.223, 15.662] | -5.542 [-7.225, -3.859] | -5.276 [-6.818, -3.734] |
| PCA | Emp | 6→8 | 11.486 [3.762, 19.210] | -13.211 [-18.102, -8.320] | -12.133 [-16.512, -7.754] |
| PCA | FIT | 2→6 | 12.223 [9.627, 14.820] | -23.958 [-33.527, -14.390] | -21.422 [-29.766, -13.078] |
| PCA | FIT | 2→4 | 9.025 [6.626, 11.423] | -20.774 [-29.610, -11.938] | -18.082 [-25.851, -10.313] |
| PCA | FIT | 4→6 | 3.516 [2.471, 4.561] | -4.020 [-6.799, -1.241] | -4.077 [-6.306, -1.848] |
| PCA | FIT | 6→8 | 2.804 [1.646, 3.962] | -9.568 [-13.619, -5.517] | -9.018 [-12.974, -5.061] |
| PCA | FIT64 | 2→6 | 12.370 [9.795, 14.944] | -24.373 [-34.178, -14.568] | -21.828 [-30.392, -13.265] |
| PCA | FIT64 | 2→4 | 9.174 [6.727, 11.621] | -21.345 [-30.388, -12.302] | -18.606 [-26.580, -10.633] |
| PCA | FIT64 | 4→6 | 3.519 [2.470, 4.568] | -3.850 [-6.738, -0.963] | -3.958 [-6.271, -1.646] |
| PCA | FIT64 | 6→8 | 2.831 [1.712, 3.950] | -9.526 [-13.657, -5.394] | -8.969 [-13.008, -4.930] |
| Haar | Emp | 2→6 | 15.513 [9.348, 21.678] | -8.060 [-10.631, -5.490] | -7.433 [-9.956, -4.910] |
| Haar | Emp | 2→4 | 6.594 [4.905, 8.283] | -1.067 [-1.605, -0.529] | -1.017 [-1.481, -0.553] |
| Haar | Emp | 4→6 | 9.548 [4.096, 15.001] | -7.069 [-9.620, -4.518] | -6.481 [-8.959, -4.003] |
| Haar | Emp | 6→8 | 15.263 [3.177, 27.350] | -7.431 [-10.429, -4.434] | -6.983 [-9.944, -4.022] |
| Haar | FIT | 2→6 | 8.761 [6.494, 11.028] | -6.460 [-9.241, -3.678] | -6.160 [-8.819, -3.502] |
| Haar | FIT | 2→4 | 4.933 [3.906, 5.960] | -0.839 [-1.352, -0.325] | -0.859 [-1.293, -0.424] |
| Haar | FIT | 4→6 | 4.027 [2.226, 5.828] | -5.669 [-8.529, -2.808] | -5.348 [-8.061, -2.634] |
| Haar | FIT | 6→8 | 4.139 [3.708, 4.570] | -5.305 [-7.378, -3.232] | -4.981 [-7.058, -2.903] |
| Folded | Emp | 2→6 | 0.977 [-0.530, 2.485] | 10.669 [9.350, 11.987] | -0.874 [-2.120, 0.371] |
| Folded | Emp | 2→4 | 0.323 [-0.375, 1.020] | 8.417 [7.326, 9.508] | -0.537 [-1.585, 0.512] |
| Folded | Emp | 4→6 | 0.657 [-0.222, 1.536] | 2.077 [1.695, 2.459] | -0.340 [-0.730, 0.051] |
| Folded | Emp | 6→8 | 2.670 [-0.579, 5.918] | -0.238 [-1.233, 0.757] | -0.844 [-1.836, 0.147] |
| Folded | FIT | 2→6 | -0.069 [-0.275, 0.136] | 12.135 [11.537, 12.734] | -0.021 [-0.400, 0.357] |
| Folded | FIT | 2→4 | -0.029 [-0.096, 0.039] | 9.423 [8.921, 9.926] | -0.062 [-0.346, 0.222] |
| Folded | FIT | 4→6 | -0.041 [-0.191, 0.110] | 2.478 [2.320, 2.637] | 0.041 [-0.104, 0.186] |
| Folded | FIT | 6→8 | -0.003 [-0.064, 0.058] | 0.584 [0.524, 0.645] | -0.029 [-0.091, 0.032] |
| Classical | Emp | 2→6 | 20.965 [14.331, 27.599] | -19.704 [-25.375, -14.033] | -17.763 [-22.847, -12.679] |
| Classical | Emp | 2→4 | 11.667 [8.415, 14.918] | -13.987 [-20.506, -7.467] | -12.297 [-18.038, -6.557] |
| Classical | Emp | 4→6 | 10.526 [2.986, 18.066] | -6.647 [-9.025, -4.269] | -6.232 [-8.566, -3.898] |
| Classical | Emp | 6→8 | 11.582 [3.765, 19.399] | -13.298 [-19.947, -6.649] | -11.961 [-17.663, -6.259] |
| Classical | FIT | 2→6 | 12.491 [10.114, 14.868] | -18.789 [-27.295, -10.282] | -17.189 [-24.447, -9.931] |
| Classical | FIT | 2→4 | 8.092 [5.983, 10.201] | -12.508 [-19.112, -5.905] | -10.978 [-16.720, -5.235] |
| Classical | FIT | 4→6 | 4.787 [3.713, 5.860] | -7.178 [-11.712, -2.644] | -6.977 [-10.727, -3.227] |
| Classical | FIT | 6→8 | 2.425 [1.251, 3.599] | -8.064 [-11.847, -4.281] | -7.406 [-10.754, -4.058] |
| Proposed | Emp | 2→6 | 20.965 [14.331, 27.599] | -19.704 [-25.375, -14.033] | -17.763 [-22.847, -12.679] |
| Proposed | Emp | 2→4 | 11.667 [8.415, 14.918] | -13.987 [-20.506, -7.467] | -12.297 [-18.038, -6.557] |
| Proposed | Emp | 4→6 | 10.526 [2.986, 18.066] | -6.647 [-9.025, -4.269] | -6.232 [-8.566, -3.898] |
| Proposed | Emp | 6→8 | 11.582 [3.765, 19.399] | -13.298 [-19.947, -6.649] | -11.961 [-17.663, -6.259] |
| Proposed | FIT | 2→6 | 12.491 [10.114, 14.868] | -18.789 [-27.295, -10.282] | -17.189 [-24.447, -9.931] |
| Proposed | FIT | 2→4 | 8.092 [5.983, 10.201] | -12.508 [-19.112, -5.905] | -10.978 [-16.720, -5.235] |
| Proposed | FIT | 4→6 | 4.787 [3.713, 5.860] | -7.178 [-11.712, -2.644] | -6.977 [-10.727, -3.227] |
| Proposed | FIT | 6→8 | 2.425 [1.251, 3.599] | -8.064 [-11.847, -4.281] | -7.406 [-10.754, -4.058] |

### Reference coverage and calibration

Cell summaries include empty codes and show minimum / median / maximum. Effective images is the target-weighted inverse sum of squared conditional reference image shares. Support uses distinct images before backoff. Empty mass and patch counts refer to target codes without a same-depth FIT entry.

| Codec | Law | Bits | FIT patches/cell | Images/cell | Effective images | Support % [95%] | Empty mass % | Backed-off patches |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PCA | FIT | 2 | 55021 / 56286 / 57561 | 128 / 128 / 128 | 126.243 | 100.000 [100.000, 100.000] | 0.000000 | 0 |
| PCA | FIT | 4 | 12743 / 14065.5 / 15080 | 128 / 128 / 128 | 121.596 | 100.000 [100.000, 100.000] | 0.000000 | 0 |
| PCA | FIT | 6 | 2197 / 3104.5 / 6030 | 128 / 128 / 128 | 113.690 | 100.000 [100.000, 100.000] | 0.000000 | 0 |
| PCA | FIT | 8 | 360 / 758.5 / 2659 | 113 / 126 / 128 | 97.423 | 100.000 [100.000, 100.000] | 0.000000 | 0 |
| PCA | FIT64 | 2 | 27828 / 28547.5 / 29152 | 64 / 64 / 64 | 63.076 | 100.000 [100.000, 100.000] | 0.000000 | 0 |
| PCA | FIT64 | 4 | 6292 / 7131.5 / 7922 | 64 / 64 / 64 | 60.651 | 100.000 [100.000, 100.000] | 0.000000 | 0 |
| PCA | FIT64 | 6 | 1136 / 1563 / 3169 | 64 / 64 / 64 | 56.360 | 100.000 [100.000, 100.000] | 0.000000 | 0 |
| PCA | FIT64 | 8 | 179 / 386.5 / 1395 | 54 / 63 / 64 | 48.219 | 100.000 [100.000, 100.000] | 0.000000 | 0 |
| Haar | FIT | 2 | 54783 / 56330.5 / 57710 | 128 / 128 / 128 | 126.338 | 100.000 [100.000, 100.000] | 0.000000 | 0 |
| Haar | FIT | 4 | 7329 / 13971.5 / 21078 | 128 / 128 / 128 | 122.985 | 100.000 [100.000, 100.000] | 0.000000 | 0 |
| Haar | FIT | 6 | 521 / 2698.5 / 11512 | 120 / 128 / 128 | 114.044 | 100.000 [100.000, 100.000] | 0.000000 | 0 |
| Haar | FIT | 8 | 56 / 501.5 / 5795 | 42 / 122 / 128 | 98.211 | 100.000 [100.000, 100.000] | 0.000000 | 0 |
| Folded | FIT | 2 | 42264 / 56142 / 70606 | 128 / 128 / 128 | 119.420 | 100.000 [100.000, 100.000] | 0.000000 | 0 |
| Folded | FIT | 4 | 10045 / 11557.5 / 27800 | 128 / 128 / 128 | 111.737 | 100.000 [100.000, 100.000] | 0.000000 | 0 |
| Folded | FIT | 6 | 2470 / 2919 / 8877 | 128 / 128 / 128 | 106.941 | 100.000 [100.000, 100.000] | 0.000000 | 0 |
| Folded | FIT | 8 | 587 / 725.5 / 2290 | 119 / 126 / 128 | 97.623 | 100.000 [100.000, 100.000] | 0.000000 | 0 |
| Classical | FIT | 2 | 52391 / 56883 / 58997 | 128 / 128 / 128 | 123.628 | 100.000 [100.000, 100.000] | 0.000000 | 0 |
| Classical | FIT | 4 | 7896 / 14568.5 / 18843 | 128 / 128 / 128 | 119.588 | 100.000 [100.000, 100.000] | 0.000000 | 0 |
| Classical | FIT | 6 | 55 / 3385 / 9761 | 44 / 128 / 128 | 113.241 | 100.000 [100.000, 100.000] | 0.000000 | 0 |
| Classical | FIT | 8 | 0 / 738 / 3332 | 0 / 125 / 128 | 99.698 | 99.982 [99.957, 100.006] | 0.005306 | 3 |
| Proposed | FIT | 2 | 52391 / 56883 / 58997 | 128 / 128 / 128 | 123.628 | 100.000 [100.000, 100.000] | 0.000000 | 0 |
| Proposed | FIT | 4 | 7896 / 14568.5 / 18843 | 128 / 128 / 128 | 119.588 | 100.000 [100.000, 100.000] | 0.000000 | 0 |
| Proposed | FIT | 6 | 55 / 3385 / 9761 | 44 / 128 / 128 | 113.241 | 100.000 [100.000, 100.000] | 0.000000 | 0 |
| Proposed | FIT | 8 | 0 / 738 / 3332 | 0 / 125 / 128 | 99.698 | 99.982 [99.957, 100.006] | 0.005306 | 3 |

### Matched comparisons

Positive axis gain means lower proposed risk. The proposed and classical choices coincide. Both comparisons are retained for audit.

| Law | Bits | MSE gap vs PCA % | Axis gain vs PCA % | MSE gap vs classical % | Axis gain vs classical % |
| --- | --- | --- | --- | --- | --- |
| Emp | 2 | -2.911 [-5.699, -0.123] | 21.892 [11.486, 32.298] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| Emp | 4 | -2.371 [-3.770, -0.972] | 11.434 [4.063, 18.806] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| Emp | 6 | -3.004 [-5.845, -0.162] | 12.470 [6.062, 18.878] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| Emp | 8 | -3.109 [-6.282, 0.065] | 12.558 [5.680, 19.436] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| FIT | 2 | -2.244 [-4.426, -0.062] | 18.540 [8.726, 28.353] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| FIT | 4 | -1.242 [-3.042, 0.559] | 10.041 [2.318, 17.764] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| FIT | 6 | -2.542 [-4.335, -0.750] | 13.001 [5.000, 21.003] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| FIT | 8 | -2.162 [-3.776, -0.548] | 11.555 [4.037, 19.072] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |

## Audit and reproduction

Run locally from this directory using the requested Python environment. All three entry points install the holdout audit hook before numerical and image imports. The guard checks raw and resolved path names. Manifest pinning and image digests additionally constrain image inputs. This is process-local evidence for the experiment.

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$PWD/.cache" TMPDIR="$PWD/.cache"
mkdir -p .cache
PY=$SEMCOM_DATA_ROOT/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python
"$PY" run_stage_a.py
"$PY" run_stage_bc.py
"$PY" verify.py
"$PY" report_tables.py
```

The full rerun matched SHA-256 for the frozen transform file, ledger, per-image rows, rate curve, intervals, occupancy and gate decision. The independent CSV checker reproduced the paired bootstrap using direct resampled image indices and checked every parent histogram, support, backoff and payload count.

- [Frozen FIT parameters](results/frozen.json), [actual bit ledger](results/bit_ledger.csv), [integrity record](results/integrity.json) and [audit log](results/holdout_guard_log.json)
- [Synthetic](results/stage_a_summary.json), [DEV](results/stage_bc_summary.json), [external](results/stage_bc_uscsipi_summary.json) and [gates](results/gate_verdict.json)
- [Per-image losses](results/stage_bc_per_image.csv), [rate curves](results/stage_bc_rate_curve.csv), [simultaneous intervals](results/stage_bc_intervals.csv) and [cell distributions and exact backoff destinations](results/occupancy.json)
