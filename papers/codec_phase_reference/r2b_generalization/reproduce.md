## Audit trail and replication

The [audited JSON](../../../results/phase_ref_r2b_generalization.json) contains per-image phase truths, first sweep decisions, score histories, pre-Adam and final angles, measured pilot means, image PSNRs, probe samples, source hashes, checkpoint and script digests, plus interval and validation summaries. There are 35 distinct receiver cells and 5,054 frame evaluations including the duplicated G = 1 control. B1 and B2 share four cells. Both B3 designs share the G = 8 cases. Counts are evaluation workloads, not independent observations.

The [training code](train.py), [codec wrappers](base.py), [decision rule](design.py), [probe implementation](dev.py), [receiver](receiver.py), [evaluation](run.py) and [independent angle audit](audit.py) are local. The [common protocol](../common_protocol.py) remains read-only. To reproduce in this repository on the designated GPU, from this directory run

```bash
bash pipeline.sh
```

The script uses the specified offline Python environment on PCI GPU 3, the local dataset and weight paths, and local checkpoints. It reuses existing valid cell files. To recompute the numerical audit and figures from the saved records alone, source `env.sh`, run `"$PY" audit.py`, then `"$PY" figures.py`, `"$PY" tables.py` and `"$PY" assemble.py`. Full retraining uses [prepare.py](prepare.py) and [train.py](train.py) in a fresh experiment directory with no prior checkpoints or logs. Stochastic GPU training need not exactly reproduce checkpoint hashes.

The audit checks paired channel indices, exact G = 1 replication, absence of cross-pool pixel duplicates, finite outputs, per-frame power, coarse search cost and monotonicity, and every pilot choice from the recorded noisy means. For every condition it recomputes the probe moments from saved samples and calls the shared phase-witness helper on raw angles. The largest power error was 2.38 × 10⁻⁷ and the largest absolute flip-identity discrepancy was 1.04 × 10⁻⁷. Neither a successful numerical audit nor a high empirical proportion is a population guarantee.

To reduce overhead the receiver captures score and gradient calls in CUDA graphs, with synthetic warm-ups outside the candidate budget. The gradient with respect to equalized I/Q is multiplied by the analytic derivative (Q, −I) and summed over the block. The [synthetic check](check.py) compared this calculation with differentiating phase directly. Initial SD1.5 FP16 backward passes showed small nondeterministic discrepancies. The final implementation uses deterministic kernels and an explicit fixed-order sum for the adjoint of nearest-neighbor 2× upsampling. It checked identical forward outputs and exact repeated gradients on synthetic inputs. The largest difference against direct angle autograd was below 10⁻⁷ across the four checks. Run times include batch setup and diagnostic decodes. They do not estimate single-frame latency.

The hypotheses and witness definitions follow the repository [phase analysis, Sections 5.2–5.3 and 11–12](../../../tracks/track5_codecpilot_clincher/phase_analysis/README.md) and the [prior GPU receiver report](../../../tracks/track5_codecpilot_clincher/phase_analysis/GPU_VERIFICATION_REPORT_zh.md). Prior diagnostic frames were not used to choose an estimator per test image.
