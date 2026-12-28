# R20-EXP-C1-PILOT | EnCodec 24 kHz on LibriSpeech dev-clean

**KILL_STOP at S1.** The raw FP32 Gram minimum exceeded the relative-error limit of 1e-5 on 7 of 32 frames from 6 speakers. The maximum was 8.5049134e-05. The native token and waveform checks passed. This run establishes no result about the effect of beam search on prefix quality or intelligibility.

## Gate evidence

|Check|Observed|Outcome|
|---|---|---|
|FIT and DEV|8 × 8 and 16 × 6 utterances, zero shared speaker IDs|Pass|
|Locked speaker overlap|The permitted arrays cannot establish disjointness from the 16 locked speakers.|Unverified|
|Greedy vs native, k = 2|75,376 tokens, zero differences|Pass|
|Greedy vs native, K = 4|150,752 tokens, zero differences|Pass|
|Native prefix agreement|75,376 of 75,376 tokens|Pass|
|Maximum absolute decoder difference|0 at both depths, limit 1e-4|Pass|
|Payload per ten frames|25 bytes at k = 2 and 50 bytes at K = 4|Pass|
|Exact two-stage objective|Maximum relative error 8.5049134e-05, limit 1e-5|Fail|
|S2 through S6|Fail-fast stop. No early S2/S3 addendum applies.|NOT_RUN|

Only FIT and DEV utterance records were used. All 96 DEV FLAC hashes matched. No FIT audio, locked speaker list, confirmation audio or confirmation transcripts were used for the run. The unverified check provides no evidence of overlap.

## Failure inspection

For each DEV speaker, the six utterances received 6, 5, 5, 6, 5 and 5 equally spaced bin midpoints. S1 used the third midpoint of the first and fourth utterances, fixed before scoring. The remaining planned S2 diagnostics were skipped. Frame offsets below start at zero within each utterance.

|Utterance|Frame|Gram minimum|Direct minimum|Relative error|
|---|---:|---:|---:|---:|
|5694-64029-0000|125|4.93339539|4.93381500|8.504913e-05|
|652-130737-0003|249|2.37275696|2.37260532|6.391043e-05|
|2412-153954-0012|253|20.33330536|20.33268738|3.039347e-05|
|3576-138058-0012|171|10.14474678|10.14451599|2.275014e-05|
|1462-170142-0034|78|7.62453127|7.62436962|2.120146e-05|
|2078-142845-0040|219|35.34558105|35.34510803|1.338297e-05|
|1462-170142-0032|86|33.69469452|33.69434357|1.041576e-05|

Each method evaluated all 1,048,576 pairs per frame. The gate compared the minimum expanded squared distance using the cached cross-Gram matrix with the direct loop minimum, divided by the direct minimum in absolute relative error. Both ran in FP32 with TF32 disabled.

Directly recomputing the residual for each Gram-selected pair reduced the maximum relative discrepancy to 2.2642953e-07. This pattern is consistent with cancellation in the expanded score. The direct loop retained minima only, so exact index agreement is unknown. The recomputation did not change the gate decision.

## Payload and compute

The 37,688 frames formed 3,722 complete packets and 91 final partial packets containing 468 frames. Each utterance ends on a byte boundary. No headers are counted.

|Depth|Payload bits|Bytes in partial packets|Total bytes including padding|
|---|---:|---:|---:|
|2|753,760|1,199|94,249|
|4|1,507,520|2,340|188,440|

On NVIDIA A800-SXM4-80GB, S1 synchronized at 27.6148 s of 120 s. The cumulative timer ended at 27.6205 s (0.4603 GPU-min of 12). Peak allocation was 566.02 MiB.

|Phase|Wall s|Peak MiB|Candidates|
|---|---:|---:|---:|
|CUDA initialization|0.1866|0.00|0|
|EnCodec transfer and codebooks|0.4722|126.79|0|
|native bandwidths and encoder capture|5.4906|284.74|231,555,072|
|G|0.1738|220.67|154,370,048|
|native comparisons and decoder validation|19.8977|393.51|0|
|Gram vs direct 32|1.3889|566.02|67,108,864|
|Total including validation|27.6205|566.02|453,033,984|

## Reproduction

The run used local frozen weights, unchunked encoding without normalization and the native length crop. The script refuses to overwrite an existing charge log. The command below records the original invocation.

```bash
cd $SEMCOM_WORKTREE/experiments/R20-C1_rvq_better_search
export PYTHONPATH=$SEMCOM_CACHE_DIR/py_overlay_r19
export TMPDIR=$SEMCOM_CACHE_DIR/tmp
export HF_HOME=$SEMCOM_CACHE_DIR/hf
export MPLCONFIGDIR=$SEMCOM_CACHE_DIR/mpl
export CUDA_VISIBLE_DEVICES=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export PYTHONDONTWRITEBYTECODE=1
export CUDA_CACHE_DISABLE=1
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8
$SEMCOM_DATA_ROOT/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python run_r20_c1_pilot.py
```
