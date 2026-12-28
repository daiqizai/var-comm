# R2-P3 · Speculative trees under delayed conditioning

**KILL on the dev split.** On the A800, batching four branches cost 2.424944892006 single steps. With the uniform prior, Wide beat Deep on early completion by 50.000 pp. Deep beat Wide on late completion by 25.000 pp. The late DINO difference (Deep minus Wide) was -22.584255 pp.

The static policy already scored 98.61455% and 98.70812% DINO under measured batching for uniform and skewed actions. Even perfect predictions at the 100% ceiling could not add the required five points. At 85% forecast accuracy the adaptive policy beat the single-path and null baselines under both priors. Its gains over static were -0.058120 pp and +0.028344 pp, respectively.

The task is delayed-conditioning sequential generative inference with frozen SD1.5. The packet identifies a text prompt. No physical control, environment dynamics, network traces or robotic outcomes were measured.

## Registered decision

| Gate | Requirement | Result |
|---|---|---|
| toy | Six-slot analytical and DP error below 1e-9 | PASS |
| reversal | Early Wide and late Deep each lead by ≥5 pp on completion and DINO | FAIL |
| utility | At accuracy 0.75 or 0.85, DINO gains ≥5 pp over static and ≥3 pp over each correction baseline, lower CIs >0 | FAIL |
| measured_survival | Both the reversal and the utility advantage hold with measured batching | FAIL |

Overall gates require both priors and both execution models at a common realistic accuracy. The measured-survival gate examines the measured model separately. The per-cell tests below also show what happens without that conjunction.

## A · Six-slot check

The two packet times follow slots four and five. If the packet is absent after slot four, one additional branch step maximizes coverage at depth two. The true branch then gets the remaining slots.

| Depths after slot four | Early | Late |
|---|---|---|
| (1, 1, 1, 1) | 100% | 25% |
| (2, 1, 1, 0) | 75% | 50% |
| (2, 2, 0, 0) | 50% | 50% |
| (3, 1, 0, 0) | 50% | 50% |

The two leading values are 0.25 + 0.75p and 0.50 + 0.25p for early probability p. The crossover is 0.5. Maximum error over the table, crossover and 101 DP comparisons was 1.11e-16.

## B · GPU 1 latency

| Operation | Median ms | p90 ms | Step ratio |
|---|---|---|---|
| DDIM B=1, CFG batch 2 | 25.8531005 | 26.7477600 | 1.000000000000 |
| DDIM B=2, CFG batch 4 | 37.0454260 | 37.1632388 | 1.432920047636 |
| DDIM B=3, CFG batch 6 | 50.7515695 | 50.8620600 | 1.963074777047 |
| DDIM B=4, CFG batch 8 | 62.6923440 | 62.8926359 | 2.424944892006 |
| Tokenize and encode four prompts plus null | 4.4791935 | 4.8272620 | — |
| Online single prompt plus null | 4.4017820 | 5.0380872 | — |
| Cached lookup alone | 0.0213130 | 0.0216624 | — |
| Initial and edit noise | 0.0221130 | 0.0224448 | — |
| Re-noise | 0.0635865 | 0.0643682 | — |
| VAE decode | 36.6791375 | 36.8434616 | — |
| DINO evaluation only | 4.5470670 | 4.6073327 | — |

NVIDIA A800-SXM4-80GB, fp16, one warm model, 20 warmups and 100 synchronized wall-clock samples per operation. The GPU measurement window was 758.295 s (12.6382 GPU-min). Raw nanoseconds and model versions are in [gpu_latency_profile.json](gpu_latency_profile.json).

Every policy has D = 351.4812365 ms, comprising 4.5013065 ms of prompt-bank and noise setup, 12 × 25.8531005 ms, 0.0635865 ms of edit headroom and one 36.6791375 ms decode. The bank is rebuilt once per episode for all methods. Context gathering and writing the next latent and clean estimate are included in every step. A re-noising call consumes its measured time only when used. The clock includes packet waiting and any in-flight batch. No early release before the packet.

These are deterministic replays of measured median service times. Tail jitter, CPU policy dispatch, cold loading, offline planning, evaluation-only DINO and archival disk I/O are outside the online service model. The reported wall times do not establish live deadline reliability. The counterfactual library used B=8 for UNet and B=4 for decoding across episodes. Each policy pays the corresponding B=1…4 service cost and one B=1 decode. Common cached outputs remove batch-specific fp16 variation from comparisons.

## C · Design and metrics

Each of 48 independent noise states supplies four paired references. Actions in prior order are a London bus, an underwater turtle, a kitten portrait and a mountain landscape. Exact prompts are in the profile. The mean within-episode off-diagonal DINO cosine was 0.022854. Action probabilities are uniform or (0.40, 0.25, 0.20, 0.15) in both regimes.

DDIM uses eight deterministic steps, CFG 7.5 and the local scheduler noise schedule at 876, 751, 626, 501, 376, 251, 126, 1. Latents are 4 × 64 × 64 and RGB images are 512 × 512. The full target is the final scheduler output. A partial path uses the Tweedie estimate from its last paid step. The latent and image scores are cosines clipped to [0,1] against the same episode and true action. Image features are normalized DINOv2-with-registers Base CLS vectors after bicubic resize to 256, 224 center crop and ImageNet normalization. Exact references score one by identity. Completion requires all eight steps under the true action. A repaired path can score well without completing.

Mean faithful-prefix scores, pooled equally across actions and episodes

| Paid steps | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Latent | 0.588373 | 0.731698 | 0.838468 | 0.915392 | 0.961319 | 0.989203 | 0.999161 | 1.000000 |
| DINO | 0.099470 | 0.365798 | 0.666379 | 0.819911 | 0.906325 | 0.967097 | 0.995331 | 1.000000 |

The two equiprobable regimes put equal mass on slots (6,7) or (9,10) after setup. Packet times from the common clock origin are 159.6199095, 185.4730100, 237.1792110, 263.0323115 ms. With symmetric accuracy q, an early forecast gives probabilities (q/2, q/2, (1−q)/2, (1−q)/2). A late forecast swaps those pairs. Even at q=1 the slot stays unknown. All actions, slots and forecast outcomes are integrated exactly for each episode.

### Scheduling and information

The DP state contains four depths, elapsed half-nanosecond ticks and packet status. Before arrival, each feasible batch advances a subset of distinct actions by one, or the scheduler waits to the next possible arrival. Sequential execution allows only singletons. A nonpreemptible batch can cross a packet time. On receipt, only the true branch continues to its endpoint or the deadline. Otherwise the scheduler optimizes again under the surviving arrival distribution. The recurrence sums the reward for arrivals crossed and the unnormalized future value for later arrivals. The DP fixes the no-packet plans before any slot is replayed. See [schedules.json](schedules.json) and [sanity_check.json](sanity_check.json).

Both primary DPs maximize expected DINO utility over this action space, using action-specific prefix curves. Static uses the equal regime mixture. Adaptive uses the forecast posterior. The separate completion-only optima below isolate the effect of changing the objective. Wide batches the shallowest branches that fit before each possible observation, breaking ties by prior order. Deep completes the most probable branch first. Wait starts a fresh path on receipt.

The null baseline chooses a fixed cap of 1–7 empty-prompt steps using average utility across arrivals and actions. Single-path speculates action 0 until receipt or depth eight. On a miss it selects among direct switches from any cached nonterminal prefix, SDEdit-style perturbation of the latest clean estimate at each of eight scheduler noise levels, and restart from the initial latent. Each repair uses the remaining paid steps up to the endpoint. The edit noise is shared across alternatives within an episode. This is a finite-grid comparison, with no claim of reproducing another implementation. Wasted steps count discarded branch work and rolled-back prefixes. Retained null or wrong-prompt work still counts toward executed steps and wall time.

Four-fold cross-fitting by episode index modulo four estimates every prefix curve, null cap and repair choice on 36 other episodes. At arrival the repair rule may condition on the observed slot and action. No choice sees its own reference. The confirm split was never loaded or evaluated.

### Reversal, percentage-point differences

| Cost | Prior | Early Wide − Deep completion | Early DINO [95% CI] | Late Deep − Wide completion | Late DINO [95% CI] | Gate 2 |
|---|---|---|---|---|---|---|
| sequential | uniform | +0.00000 | +3.764920 [+3.428404, +4.098022] | +25.00000 | -16.232656 [-17.250308, -15.172281] | FAIL |
| sequential | skewed | -7.50000 | +2.894353 [+2.633633, +3.164979] | +40.00000 | -10.412992 [-11.309312, -9.521620] | FAIL |
| measured | uniform | +50.00000 | +4.548122 [+4.171970, +4.929796] | +25.00000 | -22.584255 [-23.681675, -21.474513] | FAIL |
| measured | skewed | +42.50000 | +3.427657 [+3.143019, +3.718211] | +40.00000 | -16.130614 [-16.997948, -15.228966] | FAIL |

Late packets expose the difference between endpoints and useful previews. Wide can miss every late eight-step endpoint while returning several high-fidelity partial paths. Deep completes the top action and leaves the other actions with poorer previews.

### All policies at 0.85 accuracy

Completion, latent and DINO are percentages. Time and waste are equal-regime means.

**Sequential · uniform**

| Policy | E complete | L complete | E DINO | L DINO | Latent | DINO | ms | Waste |
|---|---|---|---|---|---|---|---|---|
| Wait-and-Generate | 0.00000 | 0.00000 | 93.67110 | 51.60887 | 88.01722 | 72.63998 | 351.4176 | 0.0000 |
| Wide-Fixed | 25.00000 | 0.00000 | 99.04488 | 89.16346 | 97.74558 | 94.10417 | 351.4176 | 6.0000 |
| Deep-Fixed | 25.00000 | 25.00000 | 95.27996 | 72.93081 | 92.99388 | 84.10538 | 330.4120 | 6.0000 |
| Best-Static-Anytime | 25.00000 | 0.00000 | 99.49592 | 90.55541 | 97.49926 | 95.02566 | 351.4176 | 6.0000 |
| Action-Indep-Precomp | 0.00000 | 0.00000 | 79.19183 | 53.18270 | 70.89665 | 66.18727 | 351.4176 | 0.0000 |
| Single-Path-Late-Correct | 25.00000 | 25.00000 | 95.27996 | 65.38904 | 86.35618 | 80.33450 | 330.4160 | 4.8750 |
| Adaptive-DP-Tree | 25.00000 | 0.00000 | 99.49592 | 90.55541 | 97.49926 | 95.02566 | 351.4176 | 6.0000 |

**Sequential · skewed**

| Policy | E complete | L complete | E DINO | L DINO | Latent | DINO | ms | Waste |
|---|---|---|---|---|---|---|---|---|
| Wait-and-Generate | 0.00000 | 0.00000 | 93.88298 | 52.67625 | 87.24144 | 73.27962 | 351.4176 | 0.0000 |
| Wide-Fixed | 32.50000 | 0.00000 | 99.35152 | 90.71737 | 97.89791 | 95.03444 | 351.4176 | 5.8625 |
| Deep-Fixed | 40.00000 | 40.00000 | 96.45717 | 80.30438 | 94.44597 | 88.38077 | 317.8086 | 4.9125 |
| Best-Static-Anytime | 27.50000 | 0.00000 | 99.57666 | 91.08645 | 97.68229 | 95.33155 | 351.4176 | 5.8438 |
| Action-Indep-Precomp | 0.00000 | 0.00000 | 78.95589 | 53.92164 | 69.09261 | 66.43876 | 351.4176 | 0.0000 |
| Single-Path-Late-Correct | 40.00000 | 40.00000 | 96.45717 | 72.76260 | 87.80827 | 84.60989 | 317.8126 | 3.7875 |
| Adaptive-DP-Tree | 27.50000 | 0.00000 | 99.57666 | 91.08645 | 97.68229 | 95.33155 | 351.4176 | 5.8438 |

**Measured · uniform**

| Policy | E complete | L complete | E DINO | L DINO | Latent | DINO | ms | Waste |
|---|---|---|---|---|---|---|---|---|
| Wait-and-Generate | 0.00000 | 0.00000 | 93.67110 | 51.60887 | 88.01722 | 72.63998 | 351.4176 | 0.0000 |
| Wide-Fixed | 75.00000 | 0.00000 | 99.82808 | 95.51506 | 99.29474 | 97.67157 | 349.8018 | 8.6250 |
| Deep-Fixed | 25.00000 | 25.00000 | 95.27996 | 72.93081 | 92.99388 | 84.10538 | 330.4120 | 6.0000 |
| Best-Static-Anytime | 75.00000 | 0.00000 | 99.96614 | 97.26297 | 99.44879 | 98.61455 | 350.2088 | 9.5625 |
| Action-Indep-Precomp | 0.00000 | 0.00000 | 79.19183 | 53.18270 | 70.89665 | 66.18727 | 351.4176 | 0.0000 |
| Single-Path-Late-Correct | 25.00000 | 25.00000 | 95.27996 | 65.38904 | 86.35618 | 80.33450 | 330.4160 | 4.8750 |
| Adaptive-DP-Tree | 75.00000 | 0.00000 | 99.96058 | 97.15228 | 99.42131 | 98.55643 | 350.2088 | 9.5625 |

**Measured · skewed**

| Policy | E complete | L complete | E DINO | L DINO | Latent | DINO | ms | Waste |
|---|---|---|---|---|---|---|---|---|
| Wait-and-Generate | 0.00000 | 0.00000 | 93.88298 | 52.67625 | 87.24144 | 73.27962 | 351.4176 | 0.0000 |
| Wide-Fixed | 82.50000 | 0.00000 | 99.88482 | 96.43499 | 99.37905 | 98.15991 | 348.8323 | 8.4750 |
| Deep-Fixed | 40.00000 | 40.00000 | 96.45717 | 80.30438 | 94.44597 | 88.38077 | 317.8086 | 4.9125 |
| Best-Static-Anytime | 78.75000 | 0.00000 | 99.91580 | 97.50044 | 99.42886 | 98.70812 | 350.2088 | 9.4719 |
| Action-Indep-Precomp | 0.00000 | 0.00000 | 78.95589 | 53.92164 | 69.09261 | 66.43876 | 351.4176 | 0.0000 |
| Single-Path-Late-Correct | 40.00000 | 40.00000 | 96.45717 | 72.76260 | 87.80827 | 84.60989 | 317.8126 | 3.7875 |
| Adaptive-DP-Tree | 75.75000 | 0.00000 | 99.95679 | 97.51614 | 99.44578 | 98.73647 | 350.2088 | 9.4913 |

### Pooled adaptive DINO gains in pp

Brackets are two-sided 95% percentile intervals from 2,000 paired bootstrap draws of the 48 episode IDs. The same draws preserve all within-episode dependence. Intervals condition on the fitted rules and measured profile. They exclude timing uncertainty and refitting. The unit CSV has 8,064 rows, with forecasts and actions integrated, so repeated settings do not increase the independent sample size.

| Cost | Prior | q | vs static | vs single path | vs null | Gate 3 |
|---|---|---|---|---|---|---|
| sequential | uniform | 0.75 | +0.000000 [+0.000000, +0.000000] | +14.691167 [+13.808149, +15.565967] | +28.838399 [+27.268570, +30.449959] | FAIL |
| sequential | uniform | 0.85 | +0.000000 [+0.000000, +0.000000] | +14.691167 [+13.808149, +15.565967] | +28.838399 [+27.268570, +30.449959] | FAIL |
| sequential | uniform | 1.0 | +0.000000 [+0.000000, +0.000000] | +14.691167 [+13.808149, +15.565967] | +28.838399 [+27.268570, +30.449959] | Upper bound |
| sequential | skewed | 0.75 | -0.000000 [-0.000000, +0.000000] | +10.721668 [+9.943197, +11.507335] | +28.892789 [+27.291514, +30.520492] | FAIL |
| sequential | skewed | 0.85 | +0.000000 [-0.000000, +0.000000] | +10.721668 [+9.943197, +11.507335] | +28.892789 [+27.291514, +30.520492] | FAIL |
| sequential | skewed | 1.0 | +0.000000 [+0.000000, +0.000000] | +10.721668 [+9.943197, +11.507335] | +28.892789 [+27.291514, +30.520492] | Upper bound |
| measured | uniform | 0.75 | +0.000000 [+0.000000, +0.000000] | +18.280054 [+17.357923, +19.215554] | +32.427286 [+30.750582, +34.208031] | FAIL |
| measured | uniform | 0.85 | -0.058120 [-0.114325, -0.005263] | +18.221934 [+17.295572, +19.174722] | +32.369166 [+30.685537, +34.169158] | FAIL |
| measured | uniform | 1.0 | -0.065107 [-0.129967, -0.003620] | +18.214947 [+17.286096, +19.171536] | +32.362179 [+30.677913, +34.159625] | Upper bound |
| measured | skewed | 0.75 | +0.023321 [+0.000200, +0.046334] | +14.121556 [+13.322433, +14.930789] | +32.292677 [+30.639395, +34.021600] | FAIL |
| measured | skewed | 0.85 | +0.028344 [+0.010307, +0.047157] | +14.126579 [+13.333979, +14.935223] | +32.297700 [+30.640342, +34.027088] | FAIL |
| measured | skewed | 1.0 | +0.035879 [+0.021174, +0.051393] | +14.134114 [+13.347771, +14.938314] | +32.305235 [+30.648340, +34.039456] | Upper bound |

### Repair and objective checks

| Prior | Direct only DINO % | Re-noise only DINO % | Selected DINO % | Null DINO % |
|---|---|---|---|---|
| uniform | 68.08889 | 69.46829 | 80.33450 | 66.18727 |
| skewed | 75.59254 | 76.54749 | 84.60989 | 66.43876 |

Across fold × arrival × wrong-action decisions, 4 selected direct switching, 4 selected re-noising and 40 selected a fresh start. These counts describe selected rules, without probability weighting. Each direct-only or re-noise-only score includes the same top-1 hits as the selected policy. The selected policy also allows restarting on a miss.

With exact completion as the sole DP objective, pooled completion percentages are

| Cost | Prior | Static | Adaptive 0.75 | Adaptive 0.85 | Adaptive 1.0 |
|---|---|---|---|---|---|
| sequential | uniform | 37.5000 | 37.5000 | 37.5000 | 37.5000 |
| sequential | skewed | 52.5000 | 52.5000 | 52.5000 | 52.5000 |
| measured | uniform | 50.0000 | 56.2500 | 58.7500 | 62.5000 |
| measured | skewed | 65.0000 | 69.3750 | 71.6250 | 75.0000 |

### Failure examples at measured cost and q = 0.85

| Prior | Comparison | Episode | First DINO % | Second DINO % | Gap pp |
|---|---|---|---|---|---|
| uniform | Deep-Fixed − Wide-Fixed | 43 | 66.619680 | 96.676528 | -30.056848 |
| uniform | Adaptive-DP-Tree − Best-Static-Anytime | 23 | 97.762012 | 98.531707 | -0.769695 |
| skewed | Deep-Fixed − Wide-Fixed | 36 | 74.368027 | 96.311823 | -21.943796 |
| skewed | Adaptive-DP-Tree − Best-Static-Anytime | 26 | 99.099020 | 99.189196 | -0.090176 |

These are minimum paired differences, averaged over the late regime for Deep versus Wide and over both regimes for the adaptive versus static comparison.

## D · Batch and repair sensitivity

For q = 0.85 the hypothetical cost family is c(B)/c(1) = 1 + (B−1)(ρ−1)/3. The exact sweep covers ρ from 1 to 4. Between waits the clock advances by an integer number of calls plus an integer number of additional branches times (ρ−1)/3. The sweep solves the DP at every candidate arrival or deadline equality and inside every open interval. Rational bounds and isolated points appear in [phase_boundary.csv](phase_boundary.csv). The full measured cost vector is evaluated separately. A single ratio cannot specify all real batch latencies.

Let R be the pooled utility of perfect top-1 hits and restarts on misses. Efficiency e recovers a fraction of the remaining gap, giving R + e(1−R). For tree score U the tie is (U−R)/(1−R), and the 3 pp limit is (U−R−0.03)/(1−R). This sensitivity parameter describes hypothetical repair quality. The A800 point uses actual chosen repair scores. All thresholds here compare means.

| Prior | A800 tie e | A800 e for 3 pp | Actual e | Max tree − static pp in sweep | Any mean gate 3 region |
|---|---|---|---|---|---|
| uniform | 0.9322282 | 0.7913860 | 0.0767555 | 0.5891474 | False |
| skewed | 0.9257837 | 0.7495727 | 0.0960306 | 0.6093749 | False |

![The hypothetical DINO tie threshold declines as batching gets more expensive. The adaptive gain over static remains below five points.](phase_diagram.png)

Curves show interval interiors. The CSV gives exact values at isolated boundaries. The forecast gain stays below five points across the entire sweep, even where the tree outperforms correction.

## Reproduction

The development run used these commands in the experiment directory. The GPU worker ran once. CPU replay and validation use the saved scores and trajectory cache.

```bash
export CUDA_VISIBLE_DEVICES=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TMPDIR="$PWD"
PY=$SEMCOM_DATA_ROOT/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python
timeout -k 3s 855s "$PY" -B -u measure.py dev > measurement.log 2>&1
"$PY" -B run_experiment.py --mode dev --reuse
"$PY" -B validate.py
```

In a fresh experiment directory the single entry point is `"$PY" -B run_experiment.py --mode dev`. It refuses to overwrite the GPU profile. Confirmation has a separate directory and requires both an explicit mode and environment guard. The loader appends an existing local fallback for MarkupSafe. The trajectory tensor and normalized reference embeddings live in `cache/trajectories.pt`. Endpoint scores are in [fidelity_cache.csv](fidelity_cache.csv). See [per_unit_results.csv](per_unit_results.csv) and [summary.json](summary.json) for full precision.
