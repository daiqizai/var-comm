# R22-EXP-P1-PILOT · Blind-6

**PASS**

The allocation reversal survives exact duplication. One view already supplies 4.602211 of the 4.605170 available nats. Higher-order delivery information improves allocation here even when all three packets carry the same view. This pilot cannot attribute that benefit to complementary visual information.

## Reproduction

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' TMPDIR=$SEMCOM_CACHE_DIR/tmp $SEMCOM_DATA_ROOT/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python -B run_r22_p1_pilot.py
```

- S1 · PASS 
- S2 · PASS 
- S3 · PASS 
- S4 · PASS 
- S5 · PASS 

## Integrity

Verified 7,200 official COIL-100 RGB images from 100 objects and 72 angles each. Each object contributes 24 gallery, 24 calibration and 24 dev_eval poses by pose index modulo three. All circular shifts preserve this split. No locked holdout was opened.

Archive SHA-256 `fcb4b8b01c0778f416d8d7a09f45082c4f7075cc74743dcddd5c44307bd4afe7`.

Each single moment is 0.5 and each pair is 0.375. The triple is 0.28125 in L and 0.34375 in H. The analytical third-A increments are 0.064 and 0.096 against 0.080 for B. The optimal allocations are AAB in L and AAA in H.

## Recognition and allocation

Pillow bilinear 16×16 RGB pixels were scaled to float64 [0,1]. The primary score minimizes summed squared distances over one common gallery pose. Inverse temperatures solve the convex calibration NLL by spacing and subset size. All fits preceded dev_eval decoding. Late fusion averages calibrated probabilities. The secondary log pool and product normalize the geometric mean and product respectively.

Utilities are NLL reductions in nats divided by the split’s mean single-view reduction. Intervals below use dev_eval margins ≥0.002. Width is the difference of grid endpoints. Support uses 1,000 paired object bootstraps with seed 2206 and requires both signs together. The JSON and CSV tables give every weight, including calibration and sign-only intervals.

| Receiver | ° | Single nats | κ₃ cal | κ₃ dev [95% CI] | Robust w (width) | L / H | Min margin | Supported weights |
|---|---:|---:|---:|---:|---|---|---:|---:|
| common_pose | 30 | 4.60221 | 0.99674 | 0.99871 [0.99724, 0.99969] | 0.07–0.18 (0.11) | L AAB, H AAA | 0.00363 | 12 |
| common_pose | 60 | 4.60221 | 0.99674 | 0.99871 [0.99724, 0.99969] | 0.07–0.18 (0.11) | L AAB, H AAA | 0.00363 | 12 |
| common_pose | 120 | 4.60221 | 0.99674 | 0.99871 [0.99724, 0.99969] | 0.07–0.18 (0.11) | L AAB, H AAA | 0.00363 | 12 |
| common_pose | 0 | 4.60221 | 1.00000 | 1.00000 [1.00000, 1.00000] | 0.07–0.18 (0.11) | L AAB, H AAA | 0.00375 | 12 |
| late_probability | 30 | 4.60221 | 0.99856 | 0.99994 [0.99986, 0.99999] | 0.07–0.18 (0.11) | L AAB, H AAA | 0.00374 | 12 |
| late_probability | 60 | 4.60221 | 0.99853 | 0.99991 [0.99981, 0.99999] | 0.07–0.18 (0.11) | L AAB, H AAA | 0.00373 | 12 |
| late_probability | 120 | 4.60221 | 0.99852 | 0.99990 [0.99977, 0.99999] | 0.07–0.18 (0.11) | L AAB, H AAA | 0.00373 | 12 |
| late_probability | 0 | 4.60221 | 1.00000 | 1.00000 [1.00000, 1.00000] | 0.07–0.18 (0.11) | L AAB, H AAA | 0.00375 | 12 |
| log_opinion_pool | 30 | 4.60221 | 0.99754 | 0.99947 [0.99896, 0.99984] | 0.07–0.18 (0.11) | L AAB, H AAA | 0.00366 | 12 |
| log_opinion_pool | 60 | 4.60221 | 0.99723 | 0.99918 [0.99829, 0.99977] | 0.07–0.18 (0.11) | L AAB, H AAA | 0.00361 | 12 |
| log_opinion_pool | 120 | 4.60221 | 0.99686 | 0.99882 [0.99739, 0.99976] | 0.07–0.18 (0.11) | L AAB, H AAA | 0.00363 | 12 |
| log_opinion_pool | 0 | 4.60221 | 1.00000 | 1.00000 [1.00000, 1.00000] | 0.07–0.18 (0.11) | L AAB, H AAA | 0.00375 | 12 |
| product_of_experts | 30 | 4.60221 | 0.99711 | 0.99907 [0.99815, 0.99969] | 0.07–0.18 (0.11) | L AAB, H AAA | 0.00362 | 12 |
| product_of_experts | 60 | 4.60221 | 0.99688 | 0.99886 [0.99760, 0.99969] | 0.07–0.18 (0.11) | L AAB, H AAA | 0.00362 | 12 |
| product_of_experts | 120 | 4.60221 | 0.99674 | 0.99872 [0.99724, 0.99969] | 0.07–0.18 (0.11) | L AAB, H AAA | 0.00363 | 12 |
| product_of_experts | 0 | 4.60221 | 1.00030 | 0.99945 [0.99898, 0.99983] | 0.07–0.18 (0.11) | L AAB, H AAA | 0.00366 | 12 |

When every calibration target maximizes the class score, the convex NLL reaches its infimum as temperature tends to zero. The implementation uses the exact limiting probabilities, uniform over tied maxima. Boundary fits (degrees, subset size) were [(30, 2), (30, 3), (60, 2), (60, 3), (120, 2), (120, 3)]. Per-mask strict top-1 counts are in the JSON.

Maximum eight-mask identity error was 2.08e-16. With one temperature shared across subset sizes, dev_eval κ₃ was 30° 0.999135, 60° 0.998885, 120° 0.998715.

## Causal history

Equal priors and exact multinomial likelihoods give the following balanced accuracies. Population moments give 50% and the static action. Policies use calibration utilities. Only the upper bound maximizes dev_eval utility directly.

| H | Vectors | Six-count groups | Six-count Bayes | Full Bayes |
|---:|---:|---:|---:|---:|
| 4 | 330 | 329 | 74.03564% | 74.36523% |
| 8 | 6435 | 6105 | 78.40556% | 82.50580% |
| 16 | 245157 | 194769 | 78.16965% | 90.73214% |

At H=16 the thresholds are 0.001 over six-count Bayes, 0.002 over calibration-selected static and 80% removal of the incremental gain by conditional shuffling. The ranges cover all individually supported weights. A dash denotes no eligible comparison. The independent-delivery control yields zero adaptation gain.

| Receiver | ° | Full − six | Full − static | Removed | Weights meeting all three |
|---|---:|---:|---:|---:|---:|
| common_pose | 30 | 0.000550 to 0.003873 | 0.000847 to 0.011528 | 1.378789 to 6.966084 | 10 |
| common_pose | 60 | 0.000550 to 0.003873 | 0.000847 to 0.011528 | 1.378789 to 6.966084 | 10 |
| common_pose | 120 | 0.000550 to 0.003873 | 0.000847 to 0.011528 | 1.378789 to 6.966084 | 10 |
| common_pose | 0 | 0.000572 to 0.003876 | 0.000883 to 0.011505 | 1.379755 to 6.716484 | 10 |
| late_probability | 30 | 0.000570 to 0.003876 | 0.000880 to 0.011509 | 1.379643 to 6.734868 | 10 |
| late_probability | 60 | 0.000569 to 0.003876 | 0.000879 to 0.011510 | 1.379610 to 6.742462 | 10 |
| late_probability | 120 | 0.000569 to 0.003876 | 0.000879 to 0.011510 | 1.379612 to 6.743287 | 10 |
| late_probability | 0 | 0.000572 to 0.003876 | 0.000883 to 0.011505 | 1.379755 to 6.716484 | 10 |
| log_opinion_pool | 30 | 0.000555 to 0.003876 | 0.000855 to 0.011536 | 1.378809 to 6.909755 | 10 |
| log_opinion_pool | 60 | 0.000546 to 0.003876 | 0.000840 to 0.011552 | 1.378382 to 7.024475 | 10 |
| log_opinion_pool | 120 | 0.000551 to 0.003874 | 0.000848 to 0.011529 | 1.378796 to 6.957414 | 10 |
| log_opinion_pool | 0 | 0.000572 to 0.003876 | 0.000883 to 0.011505 | 1.379755 to 6.716484 | 10 |
| product_of_experts | 30 | 0.000548 to 0.003876 | 0.000843 to 0.011544 | 1.378531 to 6.998456 | 10 |
| product_of_experts | 60 | 0.000548 to 0.003875 | 0.000843 to 0.011538 | 1.378597 to 6.998683 | 10 |
| product_of_experts | 120 | 0.000550 to 0.003873 | 0.000847 to 0.011528 | 1.378789 to 6.966190 | 10 |
| product_of_experts | 0 | 0.000555 to 0.003876 | 0.000853 to 0.011533 | 1.378772 to 7.172931 | 10 |

Among 36 primary spacing–weight pairs at shared supported weights, 30 cleared the H=16 thresholds. Weights clearing them at two or more primary spacings were [0.08, 0.09, 0.1, 0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.17].

For illustration at 30°, w=0.12 and H=16, full Bayes achieved 0.699271, six-count Bayes 0.695403, static 0.687822, direct empirical masks 0.692959, conditional shuffle 0.693930 and the oracle 0.702136. The removed fraction is (full − shuffle) / (full − six). Values above one mean that shuffling drops utility below six-count Bayes.

The ledger includes the initial run and a verification run using the analytic zero-temperature limit in place of floating-point saturation. All three CSV files were byte-identical across runs — True.

## Single-thread CPU ledger

| Stage | CPU s | Wall s | Charged s | Cumulative s | Cap s |
|---|---:|---:|---:|---:|---:|
| S1 | 0.6335 | 5.0639 | 5.0639 | 5.0639 | 60 |
| S2 | 9.0098 | 9.1979 | 9.1979 | 14.2618 | 480 |
| S3 | 0.0298 | 0.0298 | 0.0298 | 14.2916 | 600 |
| S4 | 0.8022 | 0.8023 | 0.8023 | 15.0939 | 810 |
| S5 | 3.1038 | 3.1040 | 3.1040 | 18.1979 | 900 |
| audit_output | 0.6731 | 0.6970 | 0.6970 | 18.8949 | 900 |
| S1 | 0.5356 | 0.7637 | 0.7637 | 19.6586 | 60 |
| S2 | 8.7370 | 8.8176 | 8.8176 | 28.4762 | 480 |
| S3 | 0.0302 | 0.0303 | 0.0303 | 28.5065 | 600 |
| S4 | 0.7824 | 0.7824 | 0.7824 | 29.2889 | 810 |
| S5 | 3.0341 | 3.0342 | 3.0342 | 32.3232 | 900 |
| audit_output | 1.1815 | 1.2110 | 1.2110 | 33.5342 | 900 |

Total including measured process overhead was 33.5371 s. GPU use was 0.0 minutes.
