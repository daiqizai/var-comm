# R6-P2 · Blind-3 pose observability feedback

**KILL on TUM-RGBD-DEV5.** The 12-bit translation direction (U12) produced gains of **{gain12}%** at 256, 512 and 1,024 bits against the best pooled no-feedback method. Across all six directional variants and three budgets, the highest observed gain was **{max_gain:.3f}%** ({winner}). Searching across cells gives an optimistic diagnostic. No holdout inference is warranted.

## Gate decisions

{gates}

The specification fixes two budgets for G3 and leaves the cross-budget rule for the other gates unspecified. We use the same two-of-three convention for the headline on G1–G8 and show every cell in [gate_verdict.json](results/gate_verdict.json). U12 was designated for the headline before inspecting Stage B metrics. V denotes the weakest direction and U the translation direction. Positive gain is 100 × (1 − method RMSE / reference RMSE). An undefined recovery or removal ratio fails its gate because it has no positive denominator. G2 uses squared RMSE and also records the RMSE fraction. G5 compares at the same rate. The table below also compares with the best policy rate.

{cells}

G5 passes for U12 at 256 and 512 bits only. If success is required at every budget, U12 fails G5 as well. U6 and U9 each meet the matched-rate G5 criterion at all three budgets. No direction and rate achieves even a single positive gain against the best pooled zero-feedback comparator.

{final}

**Immediate kill checks**

- The free-covariance oracle's gains over SourceOpt were {headroom}%. This greedy linearized oracle bounds access to private information. It cannot bound nonlinear ICP performance, and negative gains do not prove that all uses of receiver state are futile.
- Exact acknowledgement replay recovered the same whitened matrix, ordered indices and realized errors as the oracle. The largest gain of any charged direction against that disclosure baseline was {history:.3f}%. The median relative Frobenius error of the unacknowledged expected covariance was {expected:.2f}%. Only the disclosure audit grants the complete reception log.
- The **six-bit policy book** did not consistently dominate. It beat every directional rate at 1,024 total bits, but U12 gains against it across the three budgets were {policy6}%. Lower error against a policy book alone cannot establish the primary claim. The comparator optimizes a finite training proxy and has no global optimality guarantee.

## Communication ledger

A 160 × 120 raster has 19,200 positions and requires **15** bits. Every current update has a six-bit point-count header. Each point uses a raster index, one transmitted validity flag and an integer depth on [0.3, 5.5] m. Retained points always set the flag. The two reverse framing bits are charged for every positive index rate. Mode, rates, fold codebooks and circuit capacities are fixed before transmission. There is no per-update signaling of fitted parameters, source normals, target matches, private indices outside the code or extra poses. This is a bit-field simulation, without physical channel coding or an implemented CRC.

{partitions}

For Stage B the forward allocation is exhausted exactly. Divide depth payload by n, use the integer quotient for every point, and refine the first remainder points by one bit each. Enumerate **every** n whose mean depth is at least 8 and below 13 bits. Some points can therefore reach 13 bits. Zero feedback has a larger forward envelope at every pooled budget. The layout and sampling design minimize training mean squared translation error independently at each capacity. Charged arms use the training-optimal SourceOpt point count for their reduced forward capacity. This controls the packet format across feedback types. It does not guarantee optimal allocation for each feedback method individually.

Each entry below is points × base depth bits + number of refined points. The exact per-update design, point count and bit split are in the episode CSV.

{selected}

Direct depth check on valid in-range grid samples in all 300 frames, before normal filtering.

{depth}

In Stage A a nominal 32-bit measurement includes 15 position bits, one flag and 16 depth bits. Both directions pay the same header costs as Stage B. The three budgets carry 7, 15 and 31 points. All remaining forward bits refine depth using the same quotient rule. Consequently the reverse cost in A reduces precision only. The measurement noise model adds independent uniform-quantizer variance (step² / 12) to the Gaussian residual variance. No realized surface normals are sent in either stage.

## Physical model and feedback

Pose coordinates are rotation then translation, with prior standard deviations 0.05 rad and 0.05 m, giving characteristic length 1 m. A whitened row is [0.05 (p × n), σt n] / σres and H = I + Σ jᵀj. The centimeter replay multiplies coordinates, map depths, translations, length thresholds, σt and σres by 100. Dimensionless selection inputs are rounded to eight decimals to stabilize discrete choices. The ICP residuals and transforms use native floating-point coordinates in each pass.

With S = H⁻¹, a row reduces translation trace by ‖(Sjᵀ)ₜ‖² / (1 + jSjᵀ). Greedy selectors update the covariance after each choice by the rank-one inverse formula. V is the weakest axis of H. U is the principal axis of S Pₜᵀ Pₜ S. U maximizes the numerator for a unit vector. The denominator generally changes too, so U need not maximize the full ratio. Both use seven Lloyd iterations with antipodal alignment, nearest absolute dot product and train-fitted mean variances along and transverse to the decoded axis. The scalar comparator uses empirical quantiles of translation trace to decode an isotropic covariance. Shuffles derange labels within sorted trace blocks, separately for V and U. B uses blocks of six within held trajectory and map variant. A uses about 32 per block.

**Policy VQ.** Each of 64, 512 or 4,096 entries specifies a full prior for greedy translation-risk selection over sender normals and the depth- and position-dependent moment p × n. These joint attributes encode leverage and coupling. A policy can adapt after each selected sample. Starting from sampled training states, evaluate each policy's entire design on two fixed training source pools. Assign training states by minimizing the mean exact posterior translation trace over those two designs. For each occupied cell propose the inverse mean covariance as its new prior, retaining that change only if it reduces summed cell loss. One generalized Lloyd update uses up to 4,096 training states per rate and point count. The receiver exhaustively scores all codewords on the two reference designs using its own H, never the current source. The C routine accelerates these 6 × 6 Cholesky scores only and is checked against NumPy on random SPD matrices before running. The two-pool approximation, discrete updates, possible redundant entries and mismatch between Bayes risk and correspondence errors limit the baseline.

**Complexity for G5.** Per entry a direction stores six numbers and uses one six-coordinate dot product after the common eigensystem work. Its two variance parameters are global. A policy prior needs 21 independent entries and the receiver stores two additional symmetric design matrices (42 numbers) per point count, solving two SPD problems per candidate. At 12 bits that is 24,576 direction coordinates versus 258,048 independent policy/design entries per count. The transmitted indices have equal length. These counts quantify storage and operations. Latency was not measured.

## Stage A · exact posterior translation RMS in cm

10,000 independent training draws and 10,000 evaluation draws, with 2,000 per regime. Synthetic patch centers lie on camera rays with random local surface orientations. Two dominant perpendicular planes or one plane induce one or multiple weak modes. Other regimes vary depth scale (0.5–5 m with local scatter), displace the centroid, or vary the probability of sharing receiver normals from 0 to 0.9. Each map uses 48 rows, each candidate pool 200. Source estimates include 6 mm position noise and Gaussian normal perturbations of scale 0.07 before normalization. Measurement standard deviation varies from 12 to 35 mm. Risks use the true selected rows. The free oracle also gets true candidate rows. These are square roots of mean posterior trace, distinct from realized ICP errors.

{ae}

{byreg}

### Controlled single-axis intervention

At 256 bits with a six-bit index and two framing bits, rotate a rank-one design of seven identical 2 cm-noise rows relative to the weak translation axis of two walls. Project the added information on the actual weakest eigenvector. At each angle, 10,000 paired Gaussian prior and measurement-noise draws give the sampled error. This deliberately constructed case has projected gain 43.75 cos² θ by design. Its R² is a sanity check with no implication that a real map has one weak dimension.

{tref}

## Stage B · TUM-RGBD-DEV5

All 300 depth SHA-256 values and nearest official groundtruth.txt poses matched the supplied manifest. Depth uses the listed fr1/fr2/fr3 intrinsics, factor 5,000, and every fourth pixel at offset two. The ground-truth pose is used to score errors, initialize a controlled pose perturbation and align **earlier** views. This assumes accurate historical poses. The current receiver never sees the true current pose, current map correspondences, unsent depth or sender normals. TUM RGB-D data are credited to the Technical University of Munich benchmark authors under CC BY 4.0 as recorded in the DEV5 manifest.

Each of five trajectories contributes three 20-frame bursts. Frames 10–19 (zero-based) have two perturbations each, giving 300 primary episodes from 150 distinct source frames. Translation magnitude is uniform over 3–6 cm and rotation over 2–4°, with random axes. Four of eight previous views are retained and each 20 × 20 tile is independently erased with probability 0.4 (observed {erasure:.2f}%). Earlier dense depth packets and aligned past poses are pre-existing history outside the current update. History replay uses the same tile-local normals. The full disclosure result assumes acknowledgements are already shared, with no free acknowledgement in the private-map experiment.

The map matrix sums normals and moments in the initial pose frame at 4 cm residual scale, weighted by 1/1,000 per sample to limit correlated pixel evidence. This is an observability proxy, separate from the ICP solver. SourceOpt chooses on four training groups among greedy D-optimal design, identity-prior translation selection and expected history replay (0.3 marginal delivery per view/tile across all eight prior attempts). Uniform draws without replacement from eligible pixels. All samplers share a pool of 200 pixels. The no-acknowledgement source designs are independent of which four views arrived. LOTO fitting uses 240 training episodes per fold, with 24 masks per episode including the original, giving 5,760 training matrices for the largest book. Augmentation adds no independent trajectories. The unseen group's data enter neither layout selection nor codebook fitting.

The receiver decodes the transmitted points and runs five damped point-to-plane Gauss–Newton updates in the initial camera frame using SciPy cKDTree nearest neighbors, an 18 cm distance limit, a 2.5 cm Huber transition and identity damping in prior coordinates. Only map normals are available, so no source-normal angle test is used. Fewer than six matches freezes the estimate and counts as failure. Other failures have translation error above 10 cm. Every estimate remains in RMSE, including frozen cases. The initial translation RMSE was **{initial:.3f} cm**. Rotation is the geodesic angle to ground truth.

### Pooled translation RMSE in cm

{be}

### Held-out translation RMSE in cm

The gain column uses the pooled best zero-feedback family for the corresponding budget, kept fixed across trajectories. The last three columns before gain use 12 index bits.

{trajectories}

### Other pose metrics

{secondary}

### Where ICP lost accuracy

At 256 bits U12 increased the frozen fraction by 2 percentage points over SourceOpt. At 512 bits the two froze equally often, but the U12 90th percentile was 6.80 cm versus 5.96 cm. At 1,024 bits neither U12 nor SharedHist froze, yet U12 was worse by 8.87% in translation and 7.98% in rotation. Losses therefore extend beyond six-match failures. The 1,024-bit gap was especially large in desk2 and room. At all three budgets U12 won on only one held-out trajectory.

In A, a high-information row is guaranteed to contribute the specified Gaussian observation. In B, a row selected for its normal or leverage may match a different surface or land on an erased tile. The global map proxy does not encode the spatial probability of a successful match. We did not isolate the causal contribution of correspondence errors. The scalar control even had lower RMSE than U12 at every budget. The dedicated reverse-slot test below also finds no positive directional gain, so spending reverse bits alone does not explain the result.

### Fixed-source intervention

Replay perturbation zero against four maps for each source, holding the 200 candidates, initial pose and attempted history fixed. Variant zero overlaps the primary evaluation. The 600 registrations share 150 current source frames. Pairwise angles use unsigned axes. Distinct indices and angles show whether the manipulation changed receiver state.

{intervention}

{fe}

### Fixed asymmetric duplex

Reserve a dedicated reverse slot of b + 2 bits. The no-feedback arm leaves that capacity idle and reoptimizes at the same forward capacity as the feedback arm. Report the best of the three zero-feedback designs. This is a capacity-partition simulation with no reverse-to-forward conversion.

{duplex}

### Physical unit replay

The table compares U12 against SourceOpt in A and the strongest zero-feedback family in B. G9 uses the maximum absolute shift across both directions, all rates and budgets, including the intervention.

{invariance}

**Diagnostic history.** The initial B replay failed G9 by reaching a 5.951823 pp shift. Floating comparisons at the 45 mm discontinuity threshold changed 3,091 candidate memberships in 99 frames. The corrected implementation compares native integer depth ticks against 225 and uses integer input ticks for depth rounding. Both unit systems were rerun, including selection, all folds, ICP and allocation trials. The rerun also admits the expected-history design and applies slot-specific quantization variance in the Stage A oracle. First-run data and code are retained locally in .cache/first_run. The original A row-count assertion omitted the second shuffled control. A precision edit temporarily scaled the prior in the independent angle sweep. Replaying the sweep with the identity prior reproduced the original sweep byte for byte. The corrected verification checks 21 method/rate combinations at three budgets in both units, totaling 1,260,000 rows.

## Statistical interpretation and reproduction

The paired 10,000-draw percentile bootstrap resamples five whole trajectories with replacement, recomputing the strongest no-feedback family per draw. It conditions on out-of-fold predictions and does not retrain models. Five clusters mean coarse intervals, correlated folds and limited power. Frame reuse and repeated masks do not increase the independent group count. The policy and direction studies are development comparisons with no multiple-testing adjustment. All rates, both shuffles and every individual gate result remain available in the CSVs and JSONs.

Use the supplied frozen_visual_py310 interpreter from this directory. Run the following in order.

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
export TMPDIR="$PWD/.cache" XDG_CACHE_HOME="$PWD/.cache" PYTHONDONTWRITEBYTECODE=1
mkdir -p .cache
PY=$SEMCOM_DATA_ROOT/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python
"$PY" -B run_stage_a.py
"$PY" -B run_stage_b.py
"$PY" -B report.py
"$PY" -B verify.py
```

The guard installs sys.addaudithook before scientific imports and records **{nviol} violations** for monitored Python events. Its scope is Python audit events. The CSV reconstruction checks all numeric fields for finite values, recalculates tables and verdicts, and checks forward plus reverse plus explicitly idle capacity. See [results](results/) for all outputs, including layout trials and checksums. No locked holdouts were used.
