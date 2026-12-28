# Round 23 Blind Adversarial Review Dossier (`Blind-1` .. `Blind-7`)

Cycle 6 · Round 3 (Overturning Common Intuitions & Finding Counterexamples). Panelist identities and rankings are stripped. Judge strictly on dogma-refutation sharpness, causal rigor, resistance to trivial/classical/zero-bit baselines, non-preemption, and realistic falsifier feasibility (`<= 15 A800 GPU-min` or `<= 15 CPU-min`).

---

## `Blind-1` — The Stationary Artifact Trap: Break Temporal Compression Grid Consistency to Recover Optical Flow (Layer 1 · Vision/Video)
- **Dogma Attacked**: Maintain temporally consistent spatial compression partitioning across consecutive frames.
- **Counterintuitive Anomaly**: Construct two JPEG reconstructions per frame: `A` (original `8×8` grid) and `B` (`4`-pixel horizontal offset via padding/cropping). Compare Consistent (`AA, BB`) vs Inconsistent (`AB, BA`). Every reconstructed frame appears **exactly once** in both policies -> aggregate PSNR, LPIPS, bytes, and per-frame artifact distributions are **100% mathematically identical**! Predict inconsistent grids cut optical-flow endpoint error `>= 5%` on pixels with true horizontal flow near `4 mod 8` (`S_4`) while **reversing** near `0 mod 8` (`S_0`).
- **H1 vs H2**: H1 = Repeated `8×8` block boundaries create stationary features attracting frozen correspondence networks toward `0 mod 8` shifts; H2 = Ordinary reconstruction quality / border padding artifact.
- **Falsifier (`<= 15` A800 GPU-min)**: Frozen Torchvision `raft_small` (`Raft_Small_Weights.DEFAULT`, live), 32 labeled optical-flow pairs (KITTI 2015 or real ground-truth flow benchmark), JPEG Q=8 and Q=15, excluding 32-px border. Kill if inconsistent grids gain `< 5%` on `S_4` at both qualities OR `S_0`/`S_4` phase crossover fails.
- **Deadliest Baselines**: JPEG with decoder-side deblocking, equal-payload WebP/AV1, motion-compensated video coding, direct quantized dense flow transmission.

---

## `Blind-2` — The Continuation Curse: 100% Error-Free Transcript History Manufactures Unspoken Words (Layer 1 · Speech Receiver)
- **Dogma Attacked**: Supplying an autoregressive speech receiver with error-free preceding transcripts reduces errors under acoustic degradation.
- **Counterintuitive Anomaly**: Given error-free history `"one, two, three, four, five, six"` and a partially erased next spoken digit **`nine`** (`20–35%` voiced erasure), frozen `openai/whisper-small.en` confidently outputs the **unspoken** digit **`seven`**, while context-free decoding recognizes `nine`.
- **Single-Variable Intervention**: Compare Ordered (`"one, two, three, four, five, six"`) vs Token-Matched Permuted (`"three, one, four, two, five, six"`, preserving exact vocabulary, token count, AND final two words!), holding acoustic input & compute identical. Predict `>= 25 pp` higher false continuation `seven` under Ordered.
- **Falsifier (`<= 6` A800 GPU-min)**: Frozen `openai/whisper-small.en` (local) + 48+ speaker-disjoint real spoken digit recordings (`FSDD-DEV-4SPK` / `Google Speech Commands`). Kill if Ordered increases continuation-specific errors on `< 8/48` pairs OR effect is equally strong on intact audio.
- **Deadliest Baselines**: Zero-bit context reset (evaluated on a realistic mixture of true continuations AND unexpected deviations!), context-free/conditioned posterior averaging, 1-bit sender continuation flag / 4-bit digit bypass.

---

## `Blind-3` — The Consensus Inversion: 9-Sample Majority Voting Worsens Degraded Video VLM Factuality (Layer 1 · Video VLM Receiver)
- **Dogma Attacked**: Self-consistency / majority voting improves factual reliability by cancelling random errors.
- **Counterintuitive Anomaly**: On temporally degraded reversible action videos (e.g. opening vs closing), 9-sample majority voting drops `>= 5 pp` BELOW single-sample expected accuracy because weakened temporal evidence induces concentrated wrong canonical priors ($p_i < 0.5$ amplified by voting, while uncertain correct clips gain little). Diagnosed by temporal reversal inconsistency $R = P(\hat y(V) = \hat y(\text{rev}(V)))$.
- **Intervention**: Same 9 samples (or exact normalized binary token probabilities): compare single-sample expected accuracy $p_i$ vs exact 9-vote accuracy $\sum_{k=5}^9 \binom{9}{k} p_i^k (1-p_i)^{9-k}$ with counterbalanced answer labels.
- **Literature Flag**: [arXiv:2612.11523v1](https://arxiv.org/abs/2612.11523) (*When Majority Vote Hurts: LLM-Judge Panels Can Trail a Single Judge*, Dec 2026, abstract verified) already showed majority voting trails a single judge on adversarial LLM evaluation; plus Condorcet Jury Theorem trivially gives $\Delta_i < 0$ whenever $p_i < 0.5$!
- **Deadliest Baselines**: Zero-bit reverse-consistency inference (average forward & reversed-frame posteriors!), temperature scaling, posterior averaging, 1-bit sender action-direction bypass.

---

## `Blind-4` — Give the Better Channel to the Weaker Neural Expert (Layer 2 · Correlated-Erasure Multimodal Routing)
- **Dogma Attacked**: Always assign the individually stronger neural feature to the more reliable transmission link.
- **4-Part Contract**: Gateway observes recent joint reception masks of 3 links (`H` 0.70, `L` 0.60, `C` 0.50) -> before simultaneous transmission of 3 distributed sensor features (`A, B, C`) -> chooses routing `A->H, B->L` vs `B->H, A->L` (`C` fixed) -> wrong routing sends redundant features together and loses complementary evidence on key masks.
- **Exact Invariance & Analytical Witness**: Suppose $A$ beats $B$ BOTH marginally ($d_0 = U(A)-U(B)=0.12 > 0$) AND conditionally given $C$ ($d_1 = U(A,C)-U(B,C)=0.03 > 0$, because $A$ shares redundancy with $C$). Two joint erasure regimes `X` and `Y` preserve **EVERY individual link marginal (`0.70, 0.60, 0.50`), the entire received-packet-count histogram, expected wire bytes, AND the `(H,L)` joint distribution**, changing ONLY `C`'s coupling to `(H,L)`. Routing advantage of `A->H` flips from **`+2.55 pp` (Regime X)** to **`-1.05 pp` (Regime Y — protect weaker expert `B->H`!)**.
- **Falsifier (`<= 15` CPU-min)**: Real public UCI `PAMAP2` wearable activity dataset (3 physical sensor sites: hand, chest, ankle; live HTTP 200; subject-disjoint evaluation!), universal mask-trained fusion classifier across all 8 masks, causal history estimation of regime `X` vs `Y` from prior reception masks. Kill if no validated sensor ordering reverses, smaller margin `< 0.5 pp`, causal history retains `< 50%` of oracle gain, or equal-budget redundancy/UEP eliminates it.
- **Deadliest Baselines**: Optimal static routing, causal correlation-aware empirical scheduler, per-sensor RS/UEP/duplication, deadline-feasible interleaving, centralized cross-sensor coding (if sensors can communicate — must charge!).

---

## `Blind-5` — Anti-AoI Temporal Selection: A Fresher Remote Observation Makes an Older Local Frame More Valuable (Layer 2 · Delay-Jitter Video Inference)
- **Dogma Attacked**: Under limited compute, always execute neural inference on the freshest buffered frame (Age-of-Information freshness dogma).
- **4-Part Contract**: Receiver has a local video buffer and observes timestamp + content of a delivered remote detection (age $a$) -> before spending its 1-frame local neural inference budget -> selects which buffered local frame age $b$ to run the detector on -> picking two nearly simultaneous frames (`a=1, b=0`) yields noisy velocity extrapolation, whereas too-old frames introduce curvature/association error.
- **Analytical Witness**: Constant-velocity extrapolation variance $\text{Var}(\hat x_h) = \sigma^2 \frac{(h+b)^2+(h+a)^2}{(a-b)^2}$ ($h=4$): when remote observation is **fresh (`a=1`)**, processing an **older** local frame (`b=5`) gives `6.625 σ²` vs `41 σ²` for newest (`b=0`) (**`-84%` variance!**); when remote is **delayed (`a=4`)**, newest (`b=0`) gives `5 σ²` vs `145 σ²` for `b=5`!
- **Falsifier (`<= 15` CPU-min)**: Real `MOT17` pedestrian detections & trajectories (paired delay swaps preserving marginal delay distribution!), comparing static age, newest-first, temporal-separation heuristic, and timestamp-conditioned forecasting vs a **compute-matched classical timestamp-aware Kalman tracker + multi-frame optical flow** baseline. Kill if no age reversal, `< 5%` ADE gain vs best static, OR classical baseline recovers `>= 95%` of learned gain.
- **Deadliest Baselines**: Classical timestamp-aware Kalman tracker with geometric temporal-separation frame rule (fatal to AI-specific novelty if it captures `>= 95%`!), cheap multi-frame low-res processing, remote trajectory summary (`< 100` bits!).

---

## `Blind-6` — The Poisonous Keyframe: Recovering a Zero-Error Video Frame Destroys Tracking Identity (Layer 1+2 · Streaming Video MOT)
- **Dogma Attacked**: Recovering additional zero-error observations during a packet-loss burst improves temporal understanding.
- **Counterintuitive Anomaly**: During a 9-frame burst outage spanning a real `MOT17` high-overlap pedestrian crossing (`peak IoU > 0.4`), compare **Arm A (complete 9-frame outage)** vs **Arm B (also receives exact zero-error unordered bounding boxes at mid-burst frame 5)**. Predict Arm B causes `>= 10 pp` MORE persistent post-crossing identity swaps (`>= 5` consecutive frames reversed) than complete outage, while simultaneously improving instantaneous localization error!
- **Single-Variable Intervention**: Swap ONLY frame-5 association from Hungarian IoU matching to ground-truth identity assignment (holding boxes, timestamps, Kalman params, and outage fixed) — cleanly separating **H1 (association poisoning)** from **H2 (motion-model mismatch)**.
- **Literature Flag**: [arXiv:2611.19897v2](https://arxiv.org/abs/2611.19897) (`HIVE-ECIA`, Nov 2026, abstract verified: HR historical crop retrieval for bandwidth-efficient MOT).
- **Falsifier (`<= 5` CPU-min)**: Real `MOT17Labels.zip` pedestrian crossings (up to 100 pairs, clustered by video sequence, deduplicating detector variants), frozen SORT constant-velocity Kalman + Hungarian IoU. Kill if `< 30` crossings, swap increase `< 5 pp`, or oracle association removes `< 50%` of excess.
- **Deadliest Baselines**: Zero-bit **ambiguity-aware update gate** (simply reject/defer Kalman updates when top-2 Hungarian assignment gap `< \tau` or box IoU `> \tau`!), `< 150`-bit sender track-ID + velocity bypass, appearance-feature tracker (`DeepSORT`/`ByteTrack`).

---

## `Blind-7` — The Anti-Interleaving Effect: Concentrated Speech Erasure Preserves More Words Than Dispersed Erasure (Layer 1+2 · Speech ASR)
- **Dogma Attacked**: Interleaving / dispersing packet erasures across time makes speech easier to reconstruct and understand.
- **Counterintuitive Anomaly**: At identical total erased audio (`400 ms` out of `4–12 s` real `LibriSpeech` speech), compare **Concentrated (`1 × 400 ms`)** vs **Dispersed (`20 × 20 ms`)**. Predict Dispersed raises frozen ASR WER by `>= 5 pp` over Concentrated!
- **Decisive Single-Variable Intervention**: Hold **20 isolated 20-ms holes fixed** (identical erased duration `400 ms`, identical discontinuity/boundary count `40`, matched speech energy!), and change ONLY **how many distinct words are touched** (concentrated within `3–4` words vs dispersed across `>= 10` words via clean forced alignment) — cleanly isolating **H1 (lexical contamination across distinct words)** from **H2 (abrupt boundary discontinuities)**!
- **Falsifier (`<= 12` A800 GPU-min)**: Real unlocked `LibriSpeech` (`LIBRISPEECH-R21-DEV32SPK` / `DEV16SPK`, local, 0 holdout overlap!) + BOTH frozen `openai/whisper-small.en` (local seq2seq attention!) AND `facebook/wav2vec2-base-960h` (ModelScope HTTP 200 CTC!), testing zero-fill AND realistic **neural codec concealment** (e.g. `EnCodec-24kHz` causal concealment / linear cross-fade / PLC — noting system `opusenc` is not currently installed in `$PATH` unless installed in isolated overlay). Kill if dispersed raises WER `< 3 pp` OR matched-boundary lexical coverage penalty `< 2 pp` OR realistic concealment completely reverses the ordering!
- **Deadliest Baselines**: Realistic packet-loss concealment (`Opus` PLC / `EnCodec` concealment / cross-fade smoothing — **potentially lethal** because short 20-ms holes are vastly easier to conceal than a 400-ms crater!), sender-side ASR transcript bypass (`< 300` bits for ASR-only task).
