# R20-EXP-C1-PILOT · Attempt 2

**KILL_STOP at S2** on LibriSpeech dev-clean with frozen EnCodec 24 kHz.

## Gate log

|Gate|Outcome|Cumulative s|Deadline s|Candidates|Failed checks|
|---|---|---:|---:|---:|---|
|S1|PASS|27.1643|120|453033984||
|S2|KILL_STOP|27.9163|240|2579443712|prefix|
|S3|NOT_RUN|—|320|—||
|S4|NOT_RUN|—|490|—||
|S5|NOT_RUN|—|610|—||
|S6|NOT_RUN|—|692|—||

## S1 · Implementation checks

FIT (8 speakers, 64 utterances), DEV (16 speakers, 96 utterances) and locked (16 speakers) had zero pairwise speaker overlap. Only the locked ID list was checked. No locked audio or transcripts were opened.

All 37,688 DEV frames used native FP32 with TF32 disabled for greedy search and decoding. Native prefix agreement was 100.000000%. There were 3,722 complete ten-frame packets and 91 final partial packets (468 frames). Byte totals include final padding.

|Depth|Greedy matched / total|Max waveform error|Full packet B|Partial B|Total B|
|---|---:|---:|---:|---:|---:|
|2|75,376 / 75,376|0|25|1,199|94,249|
|4|150,752 / 150,752|0|50|2,340|188,440|

FP64 Gram and direct search each evaluated all 1,048,576 pairs on 32 fixed frames. Maximum relative discrepancy was 6.017633e-13 (0 above 1e-5). Direct FP64 residual verification of the selected pairs gave 0. Beam scores used FP64, with L’s greedy prefix kept native.


## S2 · DEV latent distortion

Positive F means less full-depth error than G. Positive H or H1 means more prefix error. MSE pools frames within speaker. Relative changes are averaged across 16 speakers.

|Check|Observed|Required|
|---|---:|---:|
|F at K = 4|+9.57396%|≥ 2%|
|H at k = 2|+1.62429%|≥ 2%|
|Both positive|16/16|≥ 12/16|
|Changed pair|26,062/37,688 (69.1520%)|≥ 5%|
|H1 at k = 1|+6.56318%|Diagnostic only|

1/16 speakers reached a 2% two-stage MSE increase. The gate applies to mean H across speakers. The larger k = 1 effect cannot satisfy it.

### Speakers with the smallest two-stage H

|Speaker|Frames|F (%)|H (%)|H1 (%)|Changed pair (%)|
|---|---:|---:|---:|---:|---:|
|3853|2533|+6.5126|+1.0520|+4.6313|67.509|
|5694|1983|+9.5076|+1.1064|+6.0050|63.187|
|1462|2003|+9.6641|+1.3366|+7.2178|68.098|
|5536|2423|+10.2845|+1.3490|+6.3472|70.697|

### Frame-weighted selected-codeword norms

Ratios are means of framewise ratios. The suffix is the vector sum of codewords 2 through 4. Groups compare J against G.

|Arm|Group|Frames|c1|c2|c3|c4|c2 / c1|Suffix / c1|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|G|all|37,688|53.92150|4.78833|3.82232|3.28064|0.08470|0.12324|
|G|q1_flip|17,428|54.36272|5.09767|4.09316|3.52318|0.09070|0.13189|
|G|pair_flip|26,062|54.28544|4.96213|3.97871|3.42350|0.08793|0.12798|
|G|unchanged_prefix|11,626|53.10566|4.39875|3.47173|2.96037|0.07746|0.11261|
|G|unchanged_all|7,995|52.43824|4.15791|3.30599|2.83751|0.07357|0.10700|
|G|q2_only|8,634|54.12943|4.68852|3.74770|3.22230|0.08235|0.12010|
|J|all|37,688|53.81890|5.00460|4.00373|3.49684|0.08899|0.13040|
|J|q1_flip|17,428|54.14085|5.81904|4.30321|3.73815|0.10457|0.14839|
|J|pair_flip|26,062|54.13707|5.27487|4.27220|3.65931|0.09414|0.13847|
|J|unchanged_prefix|11,626|53.10566|4.39875|3.40190|3.13264|0.07746|0.11231|
|J|unchanged_all|7,995|52.43824|4.15791|3.30599|2.83751|0.07357|0.10700|
|J|q2_only|8,634|54.12943|4.17645|4.20962|3.50018|0.07307|0.11846|

### Active Voronoi boundaries

First-codeword flips occurred on 17,428/37,688 (46.2428%) frames. Among those flips, J picked the runner-up on 6,455/17,428 (37.0381%). Here a is the greedy first vector, b is J’s first vector and t is J’s suffix. The gap is the increase in squared distance from a to b. The margin divides the gap by twice the distance between the two codewords.

|Quantity on first-codeword flips|Mean|Median|95th percentile|
|---|---:|---:|---:|
|Nearest to second-nearest gap|7.12486|3.97899|23.8185|
|Runner-up margin|0.489583|0.330337|1.48864|
|Selected gap δ|14.9364|9.51626|46.6183|
|Selected margin|0.971322|0.73689|2.68228|
|2tᵀ(a−b)|58.2792|47.3256|152.039|

The projection reached or exceeded δ on 17,420/17,428 (99.9541%) flips. J lost to G at depth four on 42/37,688 (0.1114%) frames overall and 35/17,428 (0.2008%) first-codeword flips. J_safe substitutes G on precisely those losing frames. Absolute change in summed squared error below 1e-6 occurred on 0/17,428 (0.0000%) first-codeword flips and 0/26,062 (0.0000%) pair flips.

### Exhaustive two-stage reference

Across 512 fixed frames (32 per speaker, 6/5/5/6/5/5 per utterance), mean optimal D₂* was 0.678218006 per coordinate. Best pair refers to the stage-two minimum before suffix search. Final pair follows the depth-four winner.

|Search|Best D₂|Best excess|Exact pair hits|Final D₂|Final excess|D₄|
|---|---:|---:|---:|---:|---:|---:|
|G|—|—|—|0.701476338|0.023258332|—|
|J|—|—|—|0.709815858|0.031597853|—|
|J_safe|—|—|—|0.709694794|0.031476788|—|
|B = 4|0.685293858|0.007075852|428/512|0.698188261|0.019970256|0.442926509|
|B = 16|0.678527741|0.000309735|505/512|0.709815858|0.031597853|0.431140876|
|B = 64|0.678218006|0.000000000|512/512|0.728099350|0.049881344|0.426143884|

## DIAGNOSTIC_ONLY

COMPLETE in 23.8114 s of 45 s after S2. The verdict is unchanged. No diagnostic results count as later gate passes.

The first batched L calculation changed the greedy prefix on one of 37,688 frames. The assertion rejected that calculation. Its charge remains under L. The continuation restored the DEV latents and checked all per-utterance greedy MSEs against the saved results. L_native used G’s native per-utterance FP32 layout, then FP64 suffix scoring. All prefix tokens matched G. Only this verified L is included in the comparison. The GPU timer sums both allocations including reinitialization. No gates were repeated.


### Speaker-macro latent comparison

|Arm|MSE₁|MSE₂|MSE₄|H1 (%)|H (%)|F (%)|
|---|---:|---:|---:|---:|---:|---:|
|G|0.8447512|0.6486620|0.4354913|0.0000000|0.0000000|0.0000000|
|J|0.8983233|0.6588545|0.3951532|6.5631823|1.6242926|9.5739551|
|J_safe|0.8982516|0.6588908|0.3951396|6.5539952|1.6307716|9.5772431|
|P|0.8910591|0.6317165|0.4031822|5.7042039|-2.7278200|7.6671272|
|L|0.8447512|0.6486620|0.4247876|0.0000000|0.0000000|2.5648204|
|E|0.8971235|0.6269152|0.4234873|6.4983587|-3.4936257|2.8382081|

### SI-SDR at 24 kHz

Whole utterances were cropped to the reference length without alignment. Each speaker contributes the mean over six utterances. Positive J − G indicates better reconstruction by J.

|Depth|G (dB)|J (dB)|J − G (dB)|J better|G better|
|---|---:|---:|---:|---:|---:|
|4|3.38988|3.84815|+0.45827|16/16|0/16|
|2|0.16494|0.26341|+0.09847|13/16|3/16|
|1|-3.44658|-4.07703|-0.63045|0/16|16/16|

At k = 2, J increased mean latent MSE yet improved mean waveform SI-SDR. The latent penalty did not predict a lower mean SI-SDR at the primary prefix.

Whisper WER, receiver adaptation and packet erasures were not evaluated. The DEV results do not establish an intelligibility effect.

## GPU accounting

NVIDIA A800-SXM4-80GB. Attempt 2 used 51.7351 s of 692 s. Including 27.621 s from Attempt 1, the combined charge was 79.3561 s (1.3226 GPU-min of 12). Peak allocation was 1073.22 MiB. Total candidate evaluations were 10,750,980,096, including validation and diagnostics.

|Stage|Phase|Wall s|Peak MiB|Candidates|
|---|---|---:|---:|---:|
|S1|CUDA initialization|0.1667|0.00|0|
|S1|EnCodec transfer and codebooks|0.3237|134.79|0|
|S1|native bandwidths and encoder capture|5.1708|292.74|231,555,072|
|S1|G|0.1417|228.67|154,370,048|
|S1|native comparisons and decoder validation|19.9863|401.51|0|
|S1|Gram vs direct 32|1.3673|833.86|67,108,864|
|S2|J|0.4434|494.37|1,891,033,088|
|S2|geometry and incumbent|0.2553|444.44|17,846,272|
|S2|exact and width curve|0.0460|1073.22|670,564,352|
|DIAGNOSTIC_ONLY|G J waveform SI-SDR|19.0925|484.09|0|
|DIAGNOSTIC_ONLY|P|0.3253|497.59|1,891,033,088|
|DIAGNOSTIC_ONLY|P latent metrics|0.0060|407.82|0|
|DIAGNOSTIC_ONLY|L|0.1751|496.96|1,891,033,088|
|DIAGNOSTIC_ONLY|L latent metrics|0.0105|410.39|0|
|DIAGNOSTIC_ONLY|CUDA reinitialization|0.1677|0.00|0|
|DIAGNOSTIC_ONLY|restore DEV latents and native G|3.5944|277.07|154,370,048|
|DIAGNOSTIC_ONLY|L_native|0.2425|644.73|1,891,033,088|
|DIAGNOSTIC_ONLY|L latent metrics|0.0129|278.22|0|
|DIAGNOSTIC_ONLY|E|0.1680|368.04|1,891,033,088|
|DIAGNOSTIC_ONLY|E latent metrics|0.0057|279.80|0|

## Reproduction

The recorded invocation requires an unused charge log.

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

The following one-time continuation used the interrupted diagnostic state. A fresh run already uses the native layout and needs no continuation.

```bash
$SEMCOM_DATA_ROOT/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python run_r20_c1_pilot.py --finish-diagnostic
```
