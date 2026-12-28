# R012-EXP1 · Late-bound MS/MS panel recovery

**Keep the holdout sealed.** On the 1,750 DS-043 development evaluation clusters, neither context track clears the required interaction gain at 25% query loss. The high-loss result and power checks pass. This is a controlled random-access experiment on MassBank 2026.11 spectra. It measures binary panel reconstruction, with no clinical endpoint.

## Development results

Delta is the one-way risk minus the legal interactive risk. Positive values favor interaction. Each bound is the relevant one-sided 98.75% paired bootstrap bound. The low-loss gate requires both the estimate and lower bound above 0.005. The high-loss gate requires both the estimate and upper bound below −0.005.

| Track | Query loss | One-way | Interactive | Delta | Bound | Required clusters | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| Context free | 0.25 | 0.006785 | 0.006339 | +0.000446 | L −0.000438 | 144 | Fail |
| Context free | 0.80 | 0.006785 | 0.015527 | −0.008742 | U −0.007929 | 82 | Pass |
| Public precursor | 0.25 | 0.006785 | 0.006778 | +0.000007 | L −0.000869 | 142 | Fail |
| Public precursor | 0.80 | 0.006785 | 0.014813 | −0.008028 | U −0.007177 | 86 | Pass |

The calibration winner for one-way transmission was the four-mode gap/bitmap encoder on both tracks. The legal interactive winners were latent MAP with 256 rare escape words on the primary track and the explicit flag on the precursor track. Even with perfect query delivery, the primary gain was 0.004687. At 25% loss, interaction reduced primary risk from 0.080228 to 0.034784 for the 95 clusters with more than 32 peaks. For the 1,368 clusters with at most 13 peaks (78.17%), risk rose from 0.001028 to 0.003091.

All six controls appear in the [development summary](results/dev_summary.json).

* For independent synthetic uniform 32-peak samples, the gains were +0.015106 and −0.015462. For an 88-bit message, the residual entropy is at least log2(binomial(512,32)) − 88. Bounding this by 512 times the binary entropy of mean bit error gives the population lower bound 0.023011 on the low-error branch.
* Delivered Combinadic13 recovered every low-count spectrum exactly. Sharing J in advance eliminated any positive interaction advantage.
* Permuting each molecule's bins independently increased primary one-way risk by 0.001348. This perturbation retains peak count and destroys both mass localization and co-occurrence. All three splits were permuted, with fresh training and calibration.
* At 25% query loss the primary free-ACK diagnostic reduced risk by 0.000340. It also uses a different fallback codebook, so the gap includes that difference. Shifting the sender's panel by 16 increased legal interactive risk by 0.027417.

## Reproduce

Run from this directory with the approved Python 3.12.8 interpreter and NumPy 2.5.5. Supply its executable in `PYTHON` and the development manifest filename in `DEV_SPLITS` through the environment. Run with assertions enabled.

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PYTHON" -B selftest.py
"$PYTHON" -B run_exp1.py --dev-splits "$DEV_SPLITS"
"$PYTHON" -B audit.py --dev-splits "$DEV_SPLITS"
```

The runner verifies the manifest SHA-256 and disjoint cluster, heavy-graph, InChIKey-prefix and Splash memberships across the three development partitions. The manifest supplies representative peaks. There is no raw library download. The source digest in the summary is manifest metadata. The runner refits and replaces the six result files. The audit reads existing artifacts without fitting or writing. It reuses the codec functions and independently accumulates channel errors with integer weights, checks each row and mean, and recomputes all four bootstrap order statistics. Maximum absolute discrepancies in this run were 1.11e-16 and 5.55e-17 respectively.

## Measurement and protocol choices

* The manifest stores only in-window peaks. The maximum recorded intensity is 999. Using 999 as the original spectrum scale reproduces every registered 1% count across 4,915 clusters. Renormalizing to the retained maximum changes two training counts, one calibration count and zero evaluation counts. The 0.1% and 5% runs use the same inferred scale. Fragment exclusion leaves the original scale intact. The input cannot recover peaks absent from the manifest.
* Each 1 Da bin retains its maximum intensity. Active bins use the inclusive floor. Integers store bin zero in the least significant bit. The 32 panels contain 16 bins each. The primary receiver gets no context. The other track exposes the same ion mode and coarse precursor bin to both endpoints. Empty training contexts use the pooled prior. Strict majority decides every prior tie in favor of zero.
* Every packet has a fixed zero sequence and a role-specific slot and size. CRC covers the first six bytes and payload. The 19-byte transaction is charged even on erasure. The prior reference alone sends zero bytes. All decoders use parsed bytes. The one-way receiver materializes all 32 panels together. A shared zero-bit score represents response erasure under either query state. The diagnostic alone sees the arrival flag. The self-test rejected 4,560 of 4,560 single-bit flips.
* Combinadic codes use weight offsets and colexicographic rank. Calibration compared intensity with ascending training probability, using intensity then bin index to break equal priorities. The context-free calibration scores agree to floating-point precision, with surprise selected by the computed minimum. Excess buckets use the context prior when empty. Adaptive support spends five bits on the highest occupied panel in the primary track. The public track compares the nominal formula with the higher empirical 99.5th percentile of nonempty training support lengths per precursor bin, clipped to 32–512 and falling back to nominal for missing groups. Calibration selected nominal. Both outcomes and observed offsets are saved.
* Golomb modes encode gaps minus one, with truncated binary for divisor 12. The encoder appends only complete tokens and pads with ones, which cannot terminate a unary quotient. The bitmap mode indexes a 54-bit local combination over flagged panels. Two in-payload bits choose the least Hamming error. The sender uses only its own spectrum.
* The Stage 4 specification sets the VQ split to 8/80 bits in place of the preregistration's illustrative 10/78. The weight-through-12 index needs 79.0121 bits before integer rounding, hence 80 bits. Binary Lloyd fitting uses 12 iterations at most and seed 20261228. Residual flips use ascending coordinates. The split encoder sends an 8-bit prototype and two 8-bit half-spectrum residual indices. When only the residual arrives, training-set marginal reconstructions are used.
* The explicit flag receiver predicts the omitted bin by its marginal. Its 15-bit fallback uses 8+7-bit product VQ. The free-ACK diagnostic extends this to 8+8 bits. The latent model compares low integer IDs with empirically rare panel words at sizes 16, 64 and 256. Equal rarity favors higher Hamming weight, then lower integer. Panel Dirichlet total mass is 1 or 64 over 65,536 values. A single pooled empirical observation smooths context-specific fallback counts and joint bit sums. The receiver compares the cross-multiplied posterior with one half. Words outside the fallback alphabet decode directly. If a word has zero mass under both hypotheses at certain query loss, the prior applies.
* All fitted arrays use the 2,500 training clusters. The 665 calibration clusters choose options and methods once. The runner serializes and verifies all models before quantizing development evaluation data. The synthetic control draws independent sets of 500 each for training, calibration and evaluation. It uses the same candidate families. No evaluation outcome changes any choice.

## Reading the outputs

[Per-entity CSV](results/per_entity_dev_eval.csv.gz) has one row per track, cluster and query loss with full-precision expected risks. [Sweep CSV](results/q1_erasure_sweep.csv) has 198 method rows. The last column repeats the two locked winners' delta. Whole-panel recovery and false positives average over panels and clusters. Active FNR divides total expected misses by total active peaks. Truncation counts source records exceeding the selected representation before erasure. For split VQ it counts inexact residuals. Fixed-length interactive summaries have no stream overflow. Each risk averages exactly over all panels, both single-packet states or all four two-packet states. Only bootstrap inference and the designated synthetic and permutation controls use resampling.

The summary records all method scores, the evaluation one-way envelope, sensitivity-independent gates, leave-one-out extrema and exact two-sided sign-flip p-values against zero. Sign flips use integer subset counts on the 1/102400 risk lattice. The 20,000 paired bootstrap draws use seed 20261228, zero-based indices 249, 19750, 999 and 19000, and sample standard deviation for power. The primary track determines the recommendation. Mismatch collapse is recorded as increased risk and loss of positive advantage at 0.25. The ACK gap and magnitude of permutation effects are descriptive.

[Diagnostics](results/sensitivity_summary.json) mix a uniform query with a uniform draw from four training-selected panels, using the densest four in the lower mass half or sparsest four in the upper half. The two families have identical entropy at each mixing weight. At full concentration their primary deltas are −0.004552 and +0.000510. Preprocessing comparisons use the frozen Combinadic13 and interactive winner. The 0.1% floor gives +0.008374 at 25% query loss against Combinadic13 alone. This secondary comparison cannot qualify the primary hypothesis.

The [parameter manifest](results/frozen_params_sha256.json) records file and C-order array hashes, shapes and dtypes for `results/frozen_params.npz`. Calibration choices are UTF-8 JSON stored as byte arrays. The protocol vector orders seed, forward loss, MES, base intensity, primary floor, exclusion radius, low and high floors, then the query grid. `implementation.py` loads the local `codecs.py` under a distinct module name to avoid Python's standard library module of the same name.
