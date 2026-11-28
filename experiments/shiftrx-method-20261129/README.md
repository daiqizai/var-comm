# Independent implementation of a ShiftRx-style digital receiver

This experiment transfers the published receiver mechanism to the project's image benchmark. [Method sources](../../reports/shiftrx_method_20261129/METHOD_SOURCES_zh.md) distinguishes the published structure from local settings. [Results](../../reports/shiftrx_method_20261129/README_zh.md) gives the image measurements, the adaptation cost and the multiuser physical-layer check.

## Image link

A frozen Swin encoder supplies 64-QAM payload symbols on a 32 × 384 grid. Every position carries a public balanced BPSK reference in addition to data. The transmitter solves a quadratic for the data gain so each realized frame has unit mean energy, including its reference and cross term. The receiver does not see the gain, source features, channel coefficients, transmitted payload or test labels. The configured noise variance is public. The digital receivers produce six logit planes, one per Gray bit, followed by hard decisions and the same frozen image decoder.

The learned receivers share their initialization, training batches, public pilot, loss, model size and validation protocol. Disabling the four-way channel shifts preserves both 3 × 3 convolutional layers. The conventional receiver estimates a scalar complex gain by correlating with the reference over all 384 positions of each block. It removes the reference and calculates bit likelihoods using an 8-PAM prior uniform on each axis and a data amplitude calibrated on the 192 training sources.

The [initial protocol](protocol.json) fixes the image benchmark and the separate synthetic adaptation diagnostic. [Convergence protocol](convergence_protocol.json) records the subsequent decision based on the two validation curves. Frozen model weights and intermediate checkpoints stay in the project's PFS checkpoint area. The original receipts are in the [run ledger](../../reports/shiftrx_method_20261129/ledger.json).

## Entry points

The study uses the existing PFS environment and frozen project dependencies in the adjacent `var_comm_inband_image_frontiers_20261128` directory. The source was deployed as regular files in `code/liulu/analysis/var_comm_shiftrx_method_20261129`. The GPU entry points below expect unused output directories. Measurements already published can be analyzed without a GPU.

| Entry point | Purpose |
|---|---|
| `run_job.py images 2` | Train the two image receivers for 1,200 updates each, freeze on 64 validation sources, score 500 test sources. |
| `run_job.py adaptation 3` | Learn and evaluate a first-order Reptile initializer on synthetic labeled channel tasks. |
| `followup_job.py extended 2` | Continue both image receivers from the initial weights for 3,600 additional updates. Reuse unaffected image scores after verifying identities. |
| `followup_job.py examples 2` | Restore the two fixed example images on the first test draw and check displayed image scores against the selected evaluation. |
| `mu_ofdm.py --out NEW_DIRECTORY` | Train and evaluate the separate multiuser OFDM bit receiver. |

The image statistics can be reproduced from the checked-in data. Replace the final output path for each separate invocation.

```sh
python experiments/shiftrx-method-20261129/paired_analysis.py \
  reports/inband_image_frontiers_20261128 \
  reports/shiftrx_method_20261129/extended /tmp/shift_stats_extended
```

Use `reports/shiftrx_method_20261129/images` in place of `extended` to reproduce the original 1,200-step result. The script checks pixel hashes and noise-bank identity before averaging the two paired channel draws per source. The 5,000 source-bootstrap resamples are byte-verified against the original benchmark.
