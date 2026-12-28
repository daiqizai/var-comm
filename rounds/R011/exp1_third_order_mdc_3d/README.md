# R011-EXP1 · Third-order erasure moments on ModelNet10

**Development decision — keep the holdout sealed.** The binary coordinate-recovery theorem passed. On 300 evaluation families, cyclic P had lower classification error than spatial M in both full-support states. The difference changed by 4.25 percentage points across states, yet the preferred code stayed the same. The classification reversal appeared only under the original E/O parity comparison for this pair.

## Results

Errors below are percentages. The equal-prior column weights the two block states equally. Chamfer is the mean bidirectional squared distance in the public cube.

| Policy | Z+ error | Z− error | Equal-prior error | Chamfer |
|---|---:|---:|---:|---:|
| Spatial M | 37.7604 | 38.2813 | 38.0208 | 0.195670 |
| Spatial cyclic P | 36.1563 | 32.4271 | 34.2917 | 0.171276 |
| Adaptive M / cyclic P, 312 B | 37.7604 | 32.4271 | 35.0938 | 0.176316 |
| Fixed KLT-PET 128, 312 B | 34.7083 | 30.7917 | 32.7500 | 0.166166 |
| Adaptive KLT M / KLT-PET 128 | 40.0938 | 30.7917 | 35.4427 | 0.176698 |
| Adaptive with billed CSI, 320 B | 37.7604 | 32.4271 | 35.0938 | 0.176316 |
| Fixed KLT-PET 128, 320 B | 34.9688 | 30.9896 | 32.9792 | 0.165633 |

Clean 64-anchor classification accuracy was 86.5% on calibration and 88.0% on evaluation. The manifest has unequal class frequencies. Each CAD family contributes equal weight. The empty-mask class prior is the observed training frequency vector.

* **Reversal failed.** The P minus M error differences were −1.6042 pp in Z+ and −5.8542 pp in Z−. The E/O parity differences were +1.0417 pp and −15.9583 pp. For the full-support distributions, all four M/P pairs favored P in both states. Calibration selected KLT-PET 128 for each state separately and for the equal-prior fixed LP.
* **Best-fixed comparison failed.** Fixed minus adaptive error was −2.3438 pp. The one-sided 98.75% lower and upper bounds were −3.5729 and −1.1927 pp. The variance-based required family count at 0.5 pp was 2629.26, above 300. Adaptive Chamfer was 6.1083% worse, failing both the 1% non-inferiority margin and the separate 2% improvement target. Billed gain was −2.1146 pp.
* **Hint controls.** The matched law gave exactly zero interaction. At 10% hint error, gain against the locked fixed code was −2.5563 pp. Retention is undefined when the clean gain is nonpositive and the gate fails. Against a uniform random choice within the M/P pair, the hint advantage fell from 1.0625 pp to 0.8500 pp and reached zero at 50%. The single shuffled assignment gave +0.0417 pp against that random choice and −3.3646 pp against the locked fixed code. Its exact permutation expectation against the random choice is zero.
* **Low load.** The 48-point interaction shrank from 4.25 to 1.3333 pp. Both M/P differences already favored P at full load. The low-load PET decoder recovered all 48 points from every pair, but its error was 0.7708 pp higher than the low-load switch. These observations do not establish a universal PET advantage.

## Reproduction

Set `R011_LOCAL_ROOT` externally to the authorized local data and runtime directory. Run from this directory using the provisioned environment and a C++17 compiler.

```bash
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$R011_LOCAL_ROOT/tmp"
"$TMPDIR/r010_venv/bin/python3" -B "$PWD/run_exp1.py" --local-root "$R011_LOCAL_ROOT"
```

The only split input is `splits/R011/dev_only/exp1_dev_manifest.json`. The sender verifies mesh SHA-256 on cache creation. The local `tmp/r011_exp1_cache` holds digest-keyed surface arrays, the compiled rank helper and `frozen_params.npz`. The runner executes synthetic preflight tests, the exact certificate, fitting on 600 training families, selection on 200 calibration families, serialization and reload, then evaluation. No hint, source identifier, class or normalization parameters enter the decoder. The sequence field is constant for these isolated blocks.

## Interpretation and implementation choices

For a uniform binary source each bit has conditional variance zero if its coordinate unit vector is in the observed row span and 1/4 otherwise. A received XOR alone can have full packet rank with no known coordinates. The certificate counts unit rows in reduced echelon form and gives the overlap proof of the upper bound. M and P attain the two extreme utilities. Their normalized difference is +1/16 or −1/16. If utility measures total row rank alone, M saturates every mask's rank bound. The nine-point sweep uses exact rational mask weights and also records corresponding moving two-atom distributions. With deviations −u and +v from 1/2, uv = 1/8 and u − v = (1 − 2q)/4. The matched endpoint has third moment 5/16.

* Fan triangulation and area sampling produce 1,024 unquantized reference points after bounding-box normalization. The seed is the full SHA-256 integer of `SURF::` followed by the raw mesh digest. FPS starts farthest from the surface sample mean. Steps determine parity and priority. Spatial halves and whole-cloud transform inputs use lexicographic order. The public quantizer rounds (x + 1) × 127.5.
* The 112-feature descriptor uses moments, occupancy, radial and projected histograms, axial slices and distance quantiles. Training includes both parity halves and the full cloud. Standardized logistic and RBF kernel ridge scores are combined before softmax. Calibration maximizes accuracy over the same three views with NLL as tie-breaker. Brier is the sum over ten classes and NLL uses natural logs.
* The primary pair minimizes equal-prior calibration error among the four M/P switches in `families`. Cyclic P averages both AAB and BBA under three rotations each. The representative and all rotations use real packets. Spatial PET labels Rho33/50/67 follow the specified 16/24/28 core points, with 32/16/8 enhancement points. Byte time sharing gives 48 bytes to each code. Low-load M and P each use 24+24 source points and add eight opposite-half samples per packet, using parity plus eight known points to recover eight more when just the M parity packet arrives.
* The progressive lookup estimates each sorted coordinate conditional on its received nibble. Unseen cells use the coordinate mean. KLT uses centered sorted clouds and uniform scalar quantization over ±3.5 training standard deviations. Missing components take their centered mean, while received high-order coefficients always contribute. KLT-PET 128 repeats 128 five-bit coefficients and protects 64 four-bit coefficients in two 128-bit halves plus XOR. All five KLT-PET allocations are listed in the frozen configuration.
* Every data mask passes through `decode(raw_packets: list[bytes | None], frozen_model)`. Empty masks use the training mean cloud and class prior. An isolated XOR without systematic coordinates uses the training mean cloud. Repeated identical decoded clouds within one object share downstream metric computation. The CSI probe is an explicit eight-byte control charge outside the three data erasures. All wide fixed codes spend their extra 3/3/2 bytes on FPS anchors 65–67 at 8/8/8, 8/8/8 and 5/5/6 bits per axis. These are actual geometric refinements.
* Each bootstrap draw resamples 300 CAD families after mask expectation with the same indices for every contrast. Seed 20261228 gives 20,000 draws. Lower and upper ranks are zero-based 249/19750 and 999/19000. LOO_ext is the minimum leave-one-out benefit. G_req uses the paired sample variance and the listed MES. Chamfer margin tests scale MES by the fixed mean. A positive gain always favors the adaptive policy.

## Audit files

- [Development summary](results/dev_summary.json) contains calibration locks, all four metrics, the LP, controls, bootstrap contrasts and gate booleans. The evaluation LP is diagnostic only.
- [Theory certificate](results/theory_certificate.json) stores mask probabilities, proof, exact named-code results and 500 random triples per dimension. Fraction strings preserve exact values.
- [Frozen fingerprints](results/frozen_params_sha256.json) identifies the external archive, individual array bytes, configuration and source digests.
- [Family expectations](results/per_entity_dev_eval.jsonl) stores seven-decimal expectations in the summary's `per_entity_expected_order`, then Z+/Z−, then `metric_order`. Paired primary gains retain full precision.
- [Mask records](results/masks/) retain full-precision losses for all 300 families in each policy file, indexed by `mask_order` then `metric_order`. Cyclic policies store the exact average over six transmissions, so their classification entries can be fractional. Billed_0 and Billed_1 correspond to the two calibrated branches. The first mask digit denotes fragment zero before any physical rotation.
