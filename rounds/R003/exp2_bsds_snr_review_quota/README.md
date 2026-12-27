# R003-EXP2 · BSDS300 review allocation (Cand-6)

**The high-SNR review reversal failed both development thresholds.** At a 0.05 fee, the free policy allocated 15,837 of 24,000 reviews to +12 dB and made 62,556 errors. The optimal low-SNR-priority policy made 62,770 errors at the same total cost. Saving 214 errors over 480,000 decisions falls short of the required improvement. The result does not qualify for holdout evaluation.

| Real second-human review, fee 0.05 | Estimate | Paired 95% interval | One-sided 95% lower bound | Required lower bound |
|---|---:|---:|---:|---:|
| Constrained risk minus free risk (percentage points) | 0.04458 | 0.01020–0.08083 | 0.01521 | > 0.20 |
| High-SNR share of free reviews | 65.9875% | 62.4583–69.2001% | 63.1125% | > 65% |

The fee sweep gave the same free and constrained allocations and risk difference at 0, 0.02 and 0.05. With ideal review at 0.05 the difference was 0.07125 percentage points and the high-SNR share was 71.475%. The separate preregistration comparison at 0.20 yielded 0.07125 percentage points and 71.658% respectively. Ideal review assumes zero residual error.

| Real review, fee 0.05 | Risk including fees | Low review rate | High review rate |
|---|---:|---:|---:|
| Free, true SNR | 0.132825 | 3.4013% | 6.5988% |
| Monotonic low-SNR priority | 0.133271 | 5.2621% | 4.7379% |
| Equal split | 0.133044 | 5.0000% | 4.9500% |
| Pooled, no CSI | 0.133208 | 0.5496% | 9.4504% |
| Swapped CSI | 0.180301 | 0.7817% | 9.0567% |
| Digital probability map | 0.133352 | 4.2642% | 5.5692% |

## Chow abstention at cost 0.20

Abstention peaked at −6 dB. At the registered comparison points, abstention was slightly **lower** at +12 dB than at −12 dB. The two rightmost columns measure mean population variance of the extra humans' binary labels, conditional on the Chow decision on calibration images. The first three metrics use evaluation images. Posterior risk averages the minimum of p, 1−p and 0.20. Realized risk counts errors on answered blocks plus 0.20 per abstention, divided by all blocks.

| dB | Abstain | Posterior risk | Realized risk | Cal variance inside | Cal variance outside |
|---:|---:|---:|---:|---:|---:|
| −18 | 12.432% | 0.15023 | 0.14298 | 0.04548 | 0.03297 |
| −12 | 21.108% | 0.13878 | 0.13257 | 0.05041 | 0.03011 |
| −6 | 22.370% | 0.12405 | 0.11987 | 0.05848 | 0.02715 |
| 0 | 21.337% | 0.11452 | 0.11273 | 0.06405 | 0.02582 |
| +6 | 20.810% | 0.11009 | 0.10944 | 0.06686 | 0.02532 |
| +12 | 20.634% | 0.10793 | 0.10790 | 0.06827 | 0.02515 |
| +18 | 20.588% | 0.10669 | 0.10697 | 0.06868 | 0.02522 |

## Reproduction

Run here with the frozen visual Python 3.10.12 environment and the prescribed dependency search path. Set `PY` to its Python executable and `LOCAL_STATE_DIR` to the local state directory. The run used NumPy 2.2.6, SciPy 1.15.3, scikit-learn 1.7.2, OpenCV 5.1.0, Pillow 12.3.0 and zlib 1.3.

```bash
set -eu
: "${LOCAL_STATE_DIR:?Set the local state directory}"
: "${PY:?Set the frozen Python executable}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
MANIFEST="$LOCAL_STATE_DIR/splits/R003/dev_only/bsds300_dev_manifest.json"
OUT_DIR="$LOCAL_STATE_DIR/raw_outputs/R003_exp2"
mkdir -p "$OUT_DIR"
export TMPDIR="$OUT_DIR" XDG_CACHE_HOME="$OUT_DIR"
"$PY" -m unittest -v test_exp2
"$PY" run_exp2.py --manifest "$MANIFEST" --out_dir "$OUT_DIR" --summary_out dev_summary.json --preflight
"$PY" run_exp2.py --manifest "$MANIFEST" --out_dir "$OUT_DIR" --summary_out dev_summary.json
"$PY" verify_exp2.py --out_dir "$OUT_DIR" --summary_out dev_summary.json
```

## Information and accounting

- The runner checks disjoint IDs and image hashes, validates the manifest order and checks each opened file's SHA-256. The brief's minimum of four humans retains one calibration and one evaluation image below the five-human preregistration minimum. Roles follow lexicographic manifest order instead of a random draw. Index 0 is T, index 1 is A. Extra labels contribute only to training and calibration diagnostics. On evaluation images the simulated reviewer decodes A on first query and returns only selected entries to each policy. The scorer reads T after every decision. Evaluation never opens supplementary labels.
- The ASCII parser treats both run endpoints as inclusive. It flags differences to the right or below, dilates with a radius-one Euclidean disk, then discards incomplete bottom and right blocks. At least 7 of 64 pixels must be marked. Training prevalence was 17,737/120,000 (14.781%). T and A disagreed on 9.266% of training and 9.077% of calibration blocks.
- Eight RGB-derived features comprise three mean Sobel magnitudes at Gaussian scales 1, 2 and 4, the scale-1 maximum, the average of the two coarser maxima, luminance standard deviation, the larger horizontal or vertical Lab half-block contrast and mean squared luminance Laplacian. Standardization uses training statistics and each image is rescaled to unit mean squared symbol power. Maximum absolute power error was below 5 × 10⁻¹⁶. A common Gaussian draw seeded by [20261228, image ID] pairs all SNRs and analog arms. Each channel uses 19,200 real symbols per image.
- Logistic models fit T on training features for clean, per-SNR and equal-mixture inputs. Calibration fits Platt logits for T, logistic A probabilities from that logit and a conditional logistic T model on the logit and A. The pooled model sees both raw channel outputs in equal proportions during fitting and receives no SNR label. The swapped control uses the opposite SNR's predictor and calibration throughout.
- Each image has its own 240-review cap. Free allocation ranks positive expected error reductions net of fee. Real review subtracts the expected conditional Bayes error before ranking, integrating both potential answers. Predictions after review use the conditional posterior for the purchased answer. Equal split caps each side at 120. The constrained optimum enumerates every low count and takes its best feasible positive high prefix. A negative low marginal can make a more valuable high review feasible. Sorting is stable in block order. Each channel pays separately even for the same spatial location.
- Digital transmission assumes reliable delivery up to the AWGN capacity ceiling. It quantizes clean probabilities on a logit grid from −7 to 4 with 1–8 bits, testing spatial averaging factors 1, 2, 4, 5, 10 and 20. It selects the feasible reconstruction with lowest clean-map squared distortion. Each packet includes four bytes for rows, columns, scale and depth plus a zlib stream of packed codes. The decoder repeats cells and applies per-SNR calibration learned on decoded calibration maps. Maximum packet sizes were 105 and 2,018 bytes under ceilings of 847 and 39,116 bits. This is a capacity benchmark with unused headroom at high SNR. It does not simulate finite-length channel coding.

## Audit

[dev_summary.json](dev_summary.json) holds all conditions. The local `dev_per_image.jsonl` has 100 records in evaluation manifest order. Each Chow triple contains abstentions, answered errors and summed posterior risk. Each review entry contains low and high pairs of review and error counts. The first row also carries separate training and calibration statistics for reconstruction. The verifier checks ledger identity, split counts, geometry, power, packet ceilings and quotas, then rebuilds the summary with absolute tolerance strictly below 10⁻¹². It checks recorded outcomes without refitting models.

All bootstrap draws resample 100 image IDs with replacement, preserving every paired arm, block and SNR. High share is the ratio of summed high reviews to summed reviews in each draw. The runner indexes images directly and the verifier weights by resampled frequencies. Both use 10,000 draws with seed 20261228, the fifth percentile for the one-sided lower bound and the 2.5th and 97.5th percentiles for the two-sided interval. The maximum observed discrepancy was 1.11 × 10⁻¹⁶.
