# R012-EXP2 · DS-044 development study

**Decision — keep the holdout sealed.** On 194 independent sequence representatives (45 positive), the common rule averaged 0.96134021 loss and the correlation-matched rules averaged 0.96713918. The improvement was **−0.00579897** against a required **+0.005**. Routing changed for 15 sequences (7.73%). Twelve of those switches left expected loss unchanged. On the other three, all negatives, waiting at zero joint loss turned an early no-alarm decision into an alarm whenever L arrived. Each contributed −0.375 to the paired endpoint-average difference. There were no offsetting gains.

| Development metric | Result |
|---|---:|
| One-sided 98.75% lower and upper bounds | −0.01353093, 0 |
| One-sided 95% lower and upper bounds | −0.01159794, −0.00193299 |
| Leave-one-out range | −0.00582902 to −0.00388601 |
| Exact paired sign flips, upper tail / two-sided | 1 / 0.25 |
| Sample standard deviation of paired differences | 0.04639050 |
| Required sequences for the registered power check | 905 |

Only three nonzero differences support the observed contrast. The experiment clears the sequence-count and switching thresholds and fails the effect size, confidence and power gates. The default action fitted from prevalence was to always alert. Its evaluation loss of 0.76804124 was lower than either learned policy. These results provide no deployment evidence.

## Reproduction

Use the supplied Python 3.12.8 environment with NumPy 2.5.5 and SciPy 1.18.1. Set the shell variables PYTHON, DEV_SPLITS and MSEED_DIR to the designated interpreter, development manifest and raw waveform directory. Run here with assertions enabled.

```sh
export PYTHONDONTWRITEBYTECODE=1
"$PYTHON" -B selftest.py
"$PYTHON" -B run_exp2.py --dev-splits "$DEV_SPLITS" --mseed-dir "$MSEED_DIR"
"$PYTHON" -B selftest.py --audit
```

The runner verifies the development manifest digest before opening any listed waveform. It writes only to results. There is no discovery of other datasets or input splits. The final audit checks source and parameter hashes, reconstructs all 143 sweep rows from recorded decisions, posterior values and labels, and replays the paired bootstrap. The frozen binary is required for replay even if a repository-wide ignore pattern hides it.

## Measurement and limitations

- The split has 294 training, 97 calibration and 194 evaluation sequences. Sequence identifiers, event identifiers, filenames and waveform hashes are unique across the supplied splits. Independence relies on the supplied clustering. The threshold is 0.0646360332735491 m/s².
- The byte reader verifies file digests and Steim integration constants and sample counts, including the first inter-record difference convention. Actual records use Steim-1 or Steim-2. Int32 has no integration constants and is tested with both byte orders. The time grid uses record start times, the header corrections and nominal sample rate. There is no gap filling. One file, SEQ_27949781, has overlapping nominal record intervals. The first record covering each sample takes precedence. This reproduces the registered trigger ratio, but physical timing in that file remains uncertain. Removing it gives −0.00582902 on 193 sequences.
- The first four seconds supply 4 × sample-rate DC samples per axis. The trailing energy ratio ends at the registered trigger sample. All 585 ratios match the rounded manifest values and exceed or equal 4.5. There were earlier exceedances after the DC window in 57 traces, including four with the preceding sample above threshold. This verifies the supplied trigger at its recorded index. A unique first crossing from file start cannot be inferred without an arming rule. No catalog time, identifier, magnitude or distance enters prediction.
- Prefix features use inclusive endpoints and rectangular sums at the nominal sample interval, with velocity accumulated from the trigger. The label uses the open lower and closed upper future endpoints. One recalculated training peak differs from the cached peak. All binary labels agree. Cached values serve only as audit comparisons.
- The self-test covers 3,456 single-bit CRC corruptions and validates the constant zero sequence field and fixed role headers. The full run replaces waveform suffixes with zero and 999 after each cutoff on every real trace, checking bitwise invariance of the corresponding features, packets and early routes.

## Frozen decisions

Standardization and regularized logistic fitting use training sequences. Calibration minimizes log loss over six regularization choices with a regularized Platt transformation. Early and late C values were 100 and 0.01. The joint byte table uses training counts shrunk toward the late byte. Calibration chose the late byte alone, with ties favoring that rule. The threshold is 1/21. Rounded byte 13 is the first alert.

The Gaussian kernel regresses late Bayes cost on standardized early features and the early probability. Calibration selected bandwidth 0.6 by squared error. The sender clips early cost minus predicted late cost at zero. For any waiting set, its mean early byte probability over training and calibration determines the silence action. The matched search retains self-consistent action and route pairs, scores the registered asymmetric loss on calibration, then breaks ties by estimated advantage and grid order. The scale grid appears in models.py. The names containing “Optimal” refer to this fitted family. Global optimality concerns the finite-state theorem.

For a fixed rule, risk is affine in joint loss. The fixed rule for 0 and 0.25 therefore optimizes at 0.125, with the same silence posterior for all positive joint losses and no silence cost at zero. The capped comparison uses 0.0625 for its common rule. All fits, scales, decisions and calibration choices are serialized and reloaded before evaluation.

## Theory and diagnostic results

The three-state example crosses at 0.10614525. For the nested training calculation, the late byte probability supplies a common soft outcome. Its conditional mean within each observed early byte supplies the early posterior. This gives 119 occupied states, early risk 0.58119248, late risk 0.55906363 and crossover 0.07794587. At each state one silence action has zero penalty. Thus the two positive gains sum to at least 0.75 times the innovation and their larger expectation is at least half that amount for every correlation. The largest numerical discrepancy across checks is 1.11e−16.

The certificate separately reports the **direct** fitted early byte calculation. Here early risk is 0.53957583, below late risk 0.55906363. There is no in-range crossover and the sufficient condition for strict dominance fails. Separate calibration does not guarantee nested posteriors. Neither training calculation substitutes for labeled evaluation.

| Control or relaxation | Observed result |
|---|---|
| Zero innovation, equal correlation, complementary late copies | Each gives zero correlation value. Late-copy risk is 0.85051546. |
| Forbid silence update | Both fitted silence actions were already alert. The gap was zero. Pure waiting beat early replication at both endpoints. |
| Permute predicted gain | One seeded permutation gave +0.03286082. This control improved the contrast, weakening evidence for useful gain prediction. |
| Free early slot | Comparing 0 with 0.125 gave −0.00547680. Applying the actual minimum to 0 and 0.25 gives zero at both ends and zero value. |
| Single late transmission | Risk 0.83376289 from one 18-byte packet. |
| Billed CSI vs fixed three slots | Endpoint-average excess loss 0.09213918 for billed CSI. |

The permutation keeps scales fixed, recomputes silence on shuffled development gains and separately shuffles evaluation gains with the same seed. The pure-policy envelope is descriptive. It never selects a deployed rule. Single-late uses a float64 late posterior and both bytes as its ten-byte summary. Billed CSI assumes a reliable nine-byte control carrying the grid index. The primary comparison uses long-term public correlation. The fixed three-slot law assigns probability 0.5 to all arrivals, b to F+L only, 0.25−b to U+L only, 0.25−b to F only and b to U only. These probabilities realize both complementary early service and the free-slot loss relation.

## Audit files

- [Development summary](results/dev_summary.json) and [sweep](results/b_correlation_sweep.csv) cover 13 strategies at 11 correlations. Losses sum exact integer state masses in fortieths. No channel states are simulated.
- [Per-sequence records](results/per_entity_dev_eval.jsonl) store full-precision risks and routing flags by method in ascending correlation order. D is common minus matched, averaged over the two endpoints. Bootstrap sampling uses 20,000 paired draws from NumPy default_rng with seed 20261228. The sorted indices are 249, 19750, 999 and 19000. Exact sign flips use integer eighths and include ties.
- [Theory certificate](results/theory_certificate.json) includes both training conventions and the three-state inputs. [Frozen arrays](results/frozen_params.npz) and [SHA-256 manifest](results/frozen_params_sha256.json) use numeric arrays with C-order byte digests.
