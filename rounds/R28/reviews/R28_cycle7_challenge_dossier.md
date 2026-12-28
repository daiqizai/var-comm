# Round 28 (Cycle 7 · R4: Survivor Challenge) Candidate Challenge Dossier

- **Cycle / Round**: Cycle 7 · Round 4 (Concentrated Challenge of Survivors & Top-3 PhD Research Lines before Mandatory 7th Advisor Comparative Report `ADVISOR_REPORT_R25_R28_zh.md`)
- **Remaining Rolling Budget**: `4.5268 / 6.00` A800 GPU-hours (`75.4%` remaining; `2` idle A800-80GB GPUs: GPU 1 & GPU 3).
- **Hard Governance & Audit Upgrades Enforced from R26–R27 Forensics**:
  1. **Zero Locked Holdout Opens**: All `18` existing locked confirmation holdouts remain strictly `0/18` unless explicitly unlocked by an audited Phase-B confirmation gate; any brand-new external dataset (`ALOI-VIEW`) MUST be physically pre-split offline BEFORE the pilot runs so reserved objects are never extracted or opened by the runner.
  2. **Strict Compute & Reserved-VRAM Compliance**: Every authorized pilot MUST enforce BOTH `peak_allocated_gib <= cap` AND `peak_reserved_gib <= cap` (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` or bounded batch size), hard cumulative stage interrupts (no post-kill budget overrun!), and honest all-attempt wall-clock accounting.
  3. **Full-Precision `<= 1e-12` Raw-Log Reproducibility**: Export full IEEE-754 float64 unit-level raw logs so independent `--effort xhigh` Codex audit reproduces every metric, CI, and ablation to `max_abs_diff <= 1e-12`.
- **Anti-Padding Rule**: Authorize **AT MOST 2** genuinely decisive challenges (`>= 28/40`); kill or defer any candidate whose baseline, feasibility, or scientific leverage falls short.

---

## Candidate `R28-C1` — Law 22/24A Stage-3 Phase-B Out-of-Dataset Validation on Official `ALOI-VIEW` (Layer 2 × Frozen `DINOv2-wReg-B`)

- **Lineage & Audited Status**:
  - `R22` -> `R24-C1` (`UPHOLD PASS_STAGE2_LAW22_CONFIRMED`, dev-only) -> `R25-C1-S3A` -> `R26-C1-P1FIX` (audited in `rounds/R26/reviews/R26_audit_C1_P1FIX_codex.md`: `12/12` SHA-256 PASS, `3/5` P1/P2 revisions fully closed, ALL numerical findings reproduced: `M1` ordered `-0.5910` = `28.83%` rigid shared-phase + `34.02%` relative-angle alignment + `37.15%` subset recalibration, interaction `-0.1908 [-0.2528, -0.0871]`; `L1–L3` moderate degradation `5/5` all 4 receivers; `5,557` shuffle rows min `128.91%` removal; `28,000` real-serialized codec rows).
  - **Formal Administrative Closure of the 2 Residual R26 Scope Caveats**:
    - `P1-2` Closure: Explicitly restrict the `RS(3,1)` matched-rate comparison to an **analytical upper bound that excludes inter-camera cooperation/synchronization bandwidth**, and never claim zero-overhead parity for cooperative coding in distributed unlinked camera deployments.
    - `P2-2` Closure: Formally designate the R26 `L1` probe (`84.54%`) as a replacement measurement for the missing R25 probe log (`83.83%`) rather than a reproduction of the original R25 log.
- **Core Scientific Question for Round 28**:
  - Does our #1 flagship finding (**Law 22/24A**: under equal 1st- and 2nd-order erasure statistics `E` vs `O`, standard neural fusion `feature_avg` retains higher-order 3rd-moment channel-adaptive gain at frozen `w = 0.23`, whereas geometric `common_pose` fusion suppresses $\kappa_3 = 1 - 2g_2 + g_3$ via a repeatable 3-way mix of rigid shared-phase, relative-angle alignment, and subset recalibration) **genuinely generalize out-of-dataset beyond `COIL-100`** onto a completely disjoint physical multi-view benchmark with `10×` more real objects?
- **Fresh Official External Dataset (`ALOI-VIEW`)**:
  - Official URL: `https://aloi.science.uva.nl/tars/aloi_red4_view.tar` (`1,913,379,328` B = `1.78 GB`, quarter-resolution `192×144` RGB, `1,000` distinct physical objects × `72` calibrated `5°` viewpoints, academic research license, `0` overlap with `COIL-100` & all `18` locked holdouts; HTTP `200 OK` already verified!).
  - **Offline Physical Pre-Split**: An offline prep script extracts **ONLY `200` deterministically hash-selected `ALOI-VIEW` objects** (`100` `ALOI-EVAL` objects for locked Phase-B evaluation + `100` disjoint `ALOI-CAL-AUX`? Wait: for a TRUE zero-tuning Phase-B test, freeze `w = 0.23`, `60°` spacing, `H = 16`, and degradation presets directly from `COIL-100`, using `ALOI`'s own `gallery24 / cal24 / deveval24` `mod-3` viewpoints per object strictly analogous to `COIL-100` — leaving the remaining `800` `ALOI` objects physically UNEXTRACTED for future camera-ready work!).
- **Locked Evaluation Contract (Zero-Tuning Transfer + Full `2×2` Factorial)**:
  - Evaluate frozen `DINOv2-wReg-B` on `ALOI-100` (and/or `ALOI-200` if fits in `<= 12` GPU-min) across `5` deterministic seeds × `3` optical degradation levels spanning the `COIL-100` moderate-to-severe range (`L2`, `L3`, `M1` calibrated purely by physical optical parameters, zero tuning on `ALOI`!).
  - Test ALL 4 receivers (`feature_avg`, `log_opinion_pool`, `late_probability`, `common_pose`) + `wrong_pose` + `indep_pose` × (`fixed_beta1`, `subset_beta`) + `0°` `D` & `I` controls + `H ∈ {4, 8, 16}` exact multinomial Bayes (`Full` vs `Six-Stat` vs `Conditional Shuffle`) + real-serialized `INT8` uncoded vs `+1`-block interleaving $\lambda_{\mathrm{lat}}^*$ vs analytical cooperative `RS(3,1)` upper bound (explicitly flagged as excluding inter-camera cooperation bandwidth).
- **Strongest Threat / Failure Mode**:
  - `ALOI-VIEW` objects (`192×144` against black turntable background, `100` or `200` classes) might have different intrinsic view-similarity geometry or `DINOv2` accuracy regime under `COIL`'s exact optical presets (`M1` could be too easy or saturated, or `common_pose` might NOT suppress $\kappa_3$ on `ALOI`, or `w = 0.23` might fail to transfer!). Either positive transfer OR clean out-of-dataset refutation is hugely decisive for our PhD Thesis Track #1!
- **Resource Ask**: `<= 12.0` A800 GPU-min (`<= 16.0 GiB` peak allocated AND reserved VRAM).

---

## Candidate `R28-C2` — Law 25 `VAR-d16` Soft-Prior Receiver vs Modern Soft-Input Short-Block Channel Codes at Exact `432` Bits (Layer 1 · Generative Semantic Comm)

- **Lineage & Audited Status**:
  - `R25-P1` (`rounds/R25/reviews/R25_audit_P1_codex.md`) established **Law 25** and showed that at `432` BPSK-AWGN bits (scale 6 = `36` × 12-bit tokens, `64` disjoint large-box `COCO2017` images), frozen `VAR-d16` `Joint-Bayes-MMSE` beat `Hard-Channel` (`+0.0021..+0.0064` LPIPS) and `RS(36,32)_SoftFallback` (`+0.0049..+0.0051` LPIPS).
  - **The #1 Unresolved Audit Critique (`R25_audit_P1_codex.md`)**: The huge nominal advantage (`+0.020..+0.070` LPIPS) over hard `RS(36,32)/RS(36,30)` was caused by whole-scale discard on RS failure, and **modern soft-input short-block FEC (`LDPC-BP` / `Polar-SCL` / `BCH-OSD`) was `NOT_RUN`**!
- **Core Scientific Question for Round 28**:
  - At **exact equal `432` BPSK-AWGN channel bits** across low-to-medium SNRs (`Es/N0 ∈ {1.0, 2.0, 3.0, 4.0, 5.0} dB`, where bit error rates span `~0.1%` to `~6%`), can a frozen generative autoregressive prior (`VAR-d16` `Joint-Bayes-MMSE` — zero redundancy bits, pure semantic prior) beat **real soft-input short-block linear channel codes** (`[432, 360]` rate-`5/6` and `[432, 324]` rate-`3/4` regular/QC LDPC decoded via iterative Min-Sum/Sum-Product BP + Order-1 OSD, plus soft-input Polar-SCL or BCH-OSD, carrying `30/36` or `27/36` protected scale-6 tokens with the remaining `6` or `9` tokens causally imputed by frozen `VAR-d16`!), OR does modern soft-input FEC + autoregressive inpainting crush pure JSCC soft-prior decoding?
  - Also test **Joint Soft-FEC + VAR-Prior List Reranking** (using `VAR-d16` conditional log-prior to score candidate OSD/SCL codewords near the decision boundary at zero extra channel bits!).
- **Metrics & Controls**:
  - Exact `432` BPSK channel uses (`0` hidden parity/header bits), paired noise realizations across all schemes on `64` unlocked `COCO-R25` images (`0/128` reserved COCO, `0/3,057` historical COCO).
  - Evaluate full-image `GT LPIPS`, `GT PSNR`, `DINOv2` cosine similarity, AND `Qwen2-VL-2B` 4-way object grounding accuracy (distinguishing perceptual reconstruction vs factual grounding!), plus exact decoding compute latency (ms/image).
- **Strongest Threat / Failure Mode**:
  - At `Es/N0 <= 3 dB`, rate-`3/4` `[432, 324]` soft-input LDPC+OSD protects `27` tokens nearly error-free while `VAR-d16` effortlessly inpaints the `9` omitted tokens (yielding almost ZERO GT LPIPS loss!), potentially **completely crushing** uncoded `VAR` `Joint-Bayes-MMSE` across the entire SNR curve — OR `Joint-Bayes-MMSE` might hold a genuine low-SNR grace-degradation crossover below the code threshold (`Es/N0 = 1–2 dB`)! Either result directly settles whether generative priors replace or merely complement modern soft short-block FEC in `VAR` semantic communication!
- **Resource Ask**: `<= 10.0` A800 GPU-min (`<= 24.0 GiB` peak allocated AND reserved VRAM).

---

## Candidate `R28-C3` — Law 20 `EnCodec-24kHz` Perceptual-Weighted Zero-Bit Channel-Adaptive RVQ Search vs Equal-Bit `Greedy + RS UEP` on `LibriSpeech dev-other` (Layer 1+2 · Neural Speech)

- **Lineage & Audited Status**:
  - `R20-C1` (`rounds/R20/reviews/R20_independent_audit.md`) showed on `16` `LibriSpeech dev-clean` speakers that zero-extra-bit Euclidean channel-adaptive beam search (`B=16`, `12.25×` encoder compute) lifted `SI-SDR` `+0.392 / +0.379 dB` (`16/16` speakers) at `1.5 / 3.0 kbps`, **but failed to improve `Whisper WER`** (`+0.402 pp`, 95% CI `[-1.351, +2.144]`).
- **Core Scientific Question for Round 28**:
  - On high-dynamic-range **`LibriSpeech dev-other`** (already offline-isolated in R27: `FIT_OTHER 8 spk / 48 utt`, `EVAL_OTHER 20 spk / 120 utt`, `0` new downloads, `0` locked holdouts!), if we replace Euclidean latent MSE with a **perceptual/decoder-weighted search objective** (short-window decoded Mel-L1 / multi-resolution STFT loss or pre-computed decoder local Jacobian weighting on candidate beam paths) at lightweight beam width **`B = 4`** (`<= 4×` encoder compute), does zero-bit channel-adaptive RVQ search genuinely beat BOTH native Greedy RVQ AND **equal-bitrate `Greedy + RS UEP`** (e.g. protecting `q=1..2` + coded `q=3` vs uncoded `q=1..4` at equal `3.0 kbps` channel budget under packet erasures) on **real `Whisper-small.en` WER AND `SI-SDR`**?
- **Strongest Threat / Failure Mode**:
  - Scoring beam paths through `EnCodec`'s stateful causal LSTM decoder requires sequential rollouts (or local-window approximations that may fail because of LSTM state memory), so `B=4` perceptual search might either be too slow (`>> 4×` compute) or STILL fail to beat simple `Greedy + RS UEP` on `Whisper WER` (especially given R27 just showed `Const-4cb` is `9.07%` vs `Base-2cb` `17.34%`!).
- **Resource Ask**: `<= 12.0` A800 GPU-min (`<= 20.0 GiB` peak allocated AND reserved VRAM).
