# Round 22 Blind Adversarial Review Dossier (`Blind-1` .. `Blind-7`)

All panelist identities and initial rankings have been stripped. Each candidate is evaluated strictly on scientific novelty, causal sharpness, resistance to trivial/classical/bypass baselines, factual/executable metric rigor, and falsifier feasibility (`<= 15 A800 GPU-min` or `<= 15 CPU-min`).

---

## `Blind-1` — Compensatory Mutation Coding (Double-Mutant Epistasis) in Frozen RVQ Audio Codecs (Layer 1)
- **Imported Discipline**: Molecular genetics / protein double-mutant cycles.
- **Core Question**: Can two RVQ tokens in a frozen neural audio codec (`facebook/encodec_24khz`) that appear individually indispensable become jointly disposable because their errors compensate ($D_{-ij} < \min(D_{-i}, D_{-j})$, epistasis $\epsilon_{ij} = D_{-ij} - D_{-i} - D_{-j} + D_{\varnothing} \ll 0$)?
- **Intervention (equal 43 bits/frame)**: Always keep codebooks 1–2 (`20` bits), select 2 of codebooks 3–6 (`20` bits + `3`-bit fixed selection index). Compare **Treatment** (actual decoded pair distortion including nonlinear decoder interaction) vs **Control** (linear-cancellation prediction from single-omission decoded waveforms including linear cross-term, identical 6 candidates & identical decoder evaluations).
- **Proposed Falsifier (`<= 15` A800 GPU-min)**: Frozen `facebook/encodec_24khz` + independent `facebook/wav2vec2-base-960h` (or `whisper-small.en`) on 24–32 distinct unlocked LibriSpeech speakers. Kill if `<5%` frames show reciprocal compensation `>1%` OR nonlinear selection improves median independent phonetic error by `<3%` over linear-cancellation control.
- **Closest Literature**: `ERVQ` (`2410.12359v2`, TASLP 2025, full-text verified: training-time codebook optimization, `epistasis=0, double=0, mask=0`); `VRVQ` (Sony AI 2024–2025, prefix depth allocation only).
- **Deadliest Baselines**: Prefix truncation (`codebooks 1..4`, 40 bits/frame — saves 3 bits/frame!), direct **latent-vector cancellation** (`||z - \sum c_k||^2`, zero decoder calls!), Opus at equal bitrate, encoder-side beam search over prefix `1..4` (`40` bits/frame, zero mask overhead!).

---

## `Blind-2` — Schur-Complement Boundary-Response Preservation for Queryable Images (Layer 1)
- **Imported Discipline**: Numerical PDEs / domain decomposition / static condensation.
- **Core Question**: Can an encoder discard interior image detail while preserving how a tile mediates unseen future segmentation queries by protecting its Schur complement $S_T = L_{BB} - L_{BI} L_{II}^{-1} L_{IB}$ (effective boundary connectivity operator) instead of local graph/pixel distortion?
- **Intervention**: Toggle interior elimination: **Treatment** ranks `16x16` tiles by $\|\Delta S_T\|_F / (\|S_T\|_F+\epsilon)$ vs **Control** ranks tiles by local graph perturbation $\|\Delta L_T\|_F$ (matched by gradient energy, pixel distortion, and local graph perturbation). Identical coarse codec (`CompressAI` quality-1 or low-bit neural/JPEG), restore 10% tiles with equal selection map, generate unseen foreground/background scribbles *after* encoding; test off-tile segmentation leakage!
- **Proposed Falsifier (`<= 15` A800 GPU-min / CPU-min)**: 16–24 distinct instance-rich natural images (`256x256`), 4-neighbor pixel-affinity graphs, Random-Walker segmentation with 10 unseen scribble sets per image, plus independent transfer check to a non-PDE segmenter. Kill if Schur-complement gains `<2 pp` mean IoU over matched local graph perturbation or fails to cut off-tile leakage by `10%`.
- **Closest Literature**: Grady (TPAMI 2006) Random Walker; inverse DtN PDE stability (`2306.14024`, `2406.01387`); zero visual semantic communication overlap.
- **Deadliest Baselines**: Edge/gradient-aware JPEG XL/WebP, local graph perturbation $\|\Delta L_T\|_F$ without Schur elimination, direct compressed instance masks / sparsified affinity graph / compressed SAM embeddings.

---

## `Blind-3` — Auditory Continuity Illusion & Phonemic Restoration in Pretrained Speech Receivers (Layer 1)
- **Imported Discipline**: Auditory psychophysics (Warren 1970 phonemic restoration / auditory continuity illusion).
- **Core Question**: Does replacing an erased critical word (e.g., "turn **on** / **off** the lights") with a **continuous** acoustic masker cause a frozen pretrained speech receiver (`openai/whisper-small.en`) to trust a misleading textual context prompt more aggressively than an **interrupted** masker built from the **exact same noise and silence samples**?
- **Intervention (identical received bits, energy, noise samples & silence samples)**: Within the fixed erased word interval, rearrange the exact same noise and silence samples into continuous vs interrupted masking. Evaluate identical ON-biased and OFF-biased textual context prompts via teacher-forced log-likelihood ratio $L_f = \log P(\text{ON}) - \log P(\text{OFF})$, measuring contextual susceptibility $G_f = L_f(\text{ON prompt}) - L_f(\text{OFF prompt})$.
- **Proposed Falsifier (`<= 8` A800 GPU-min)**: Frozen `openai/whisper-small.en`, 80 matched minimal-pair spoken commands across multiple speakers & fixed noise seeds. Kill if continuous masking increases median $G_f$ by `<0.5 nat` OR fails to increase confidently wrong decisions under misleading prompts.
- **Closest Literature**: Warren (Science 1970) human psychophysics; `2508.08027v1` (2025, dysarthric ASR+LLM); no causal masker-continuity rearrangement test on Whisper.
- **Deadliest Baselines**: Context-free decoding / simple textual-context reset (zero-cost receiver defense!), silence filling, opposite-prompt averaging, 1-bit sender polarity bypass.

---

## `Blind-4` — Frustrated Triangles as Hallucination Detectors in Vision-Language Models (Layer 1)
- **Imported Discipline**: Statistical mechanics (spin-glass frustration) & mathematical voting theory (Condorcet / probabilistic ranking triangle inequalities).
- **Core Question**: Can probabilistic transitivity violations ($1 \le p_{AB} + p_{BC} + p_{CA} \le 2$) among individually confident pairwise relative-depth judgments of a frozen VLM (`Qwen2.5-VL-3B-Instruct` or `Qwen2-VL-2B-Instruct`) reveal factual errors *without ground truth* beyond individual edge confidence?
- **Intervention (identical VLM forward passes & outputs)**: On 6 marked locations per RGB-D scene (`15` pairs, both prompt orders averaged), compute each edge's mean triangle violation magnitude. Compare **Treatment** (actual triangle frustration score per edge) vs **Control** (frustration scores permuted among **confidence-matched edges within the same scene**).
- **Proposed Falsifier (`<= 15` A800 GPU-min)**: Frozen `Qwen2.5-VL-3B-Instruct` (HTTP 200 on ModelScope) / `Qwen2-VL-2B-Instruct` (local) on 24+ real RGB-D scenes (sensor depth ground truth, excluding near-ties & invalid pixels). Kill if `<10%` of triangles violate bounds by `0.1` OR genuine frustration fails to improve error-detection AUROC by `>= 0.05` over confidence alone.
- **Closest Literature**: 2025–2026 VLM spatial reasoning & depth inconsistency studies focus on CoT/KV-cache/architecture changes; `2612.03258v2` (Bradley-Terry regression theory).
- **Deadliest Baselines**: Single-edge confidence rejection, order-swap disagreement (`|p_{AB} - (1 - p_{BA})|`!), Bradley-Terry MLE / exact Bayesian posterior over all `6! = 720` rankings (using the exact same `15` pairwise probabilities!), frozen monocular-depth estimator, `10`-bit sender depth permutation bypass.

---

## `Blind-5` — Channel-Dependent Meaning of a One-Bit Semantic Question (Layer 2)
- **Imported Discipline**: Clinical triage, Bayesian experimental design & optimal questionnaire construction.
- **Core Question**: Under equal marginal packet delivery probability ($P(S_i)=0.50$), can persistent bursty vs i.i.d. erasure reverse **which binary partition of private receiver intentions** should be encoded into a 1-bit semantic feedback question, even when the sender already knows the channel regime?
- **4-Part Contract**: Receiver privately knows its requested task & recent channel outcomes -> before 2 forward packets are formed -> receiver picks the channel-matched binary intention partition & sends its 1-bit answer -> wrong partition forces incompatible requests into one shared forward representation.
- **Analytical Witness**: 3 requests ($A$: 0.38 single token; $B$: 0.25 single token; $C$: 0.37 two complementary tokens), 2 equal packets ($P(S_i)=0.50$). Partition I (`{A} vs {B,C}`) wins under i.i.d. (`0.4725` vs `0.4075`), while Partition II (`{C} vs {A,B}`) wins under persistent bursty (`0.4815` vs `0.3755`), giving `47.7%` vs `44.45%` best fixed partition (`+3.25 pp`).
- **Intervention**: Shuffle ONLY the receiver's partition-selection cue across matched episodes while sender still receives correct causal regime indicator, partition ID, and binary answer.
- **Proposed Falsifier (`<= 10` CPU-min)**: Exhaustive enumeration of partitions + repetition/uncoded/XOR/erasure-coding actions + correlated token alphabets with exact posterior decoding; scale to `M >= 16`–`32` private intentions so 1–3 feedback bits cannot simply transmit the full request ID!
- **Deadliest Baselines**: Directly spending the 3 charged feedback bits to send the full intent ID (fatal for $M=3$, must test $M \gg 2^b$!), optimal fixed partition + channel-adaptive universal forward coding/XOR/RS, continuous utility / approximate completion instead of brittle all-or-nothing exact token completion.

---

## `Blind-6` — A Third View or a New Object? Active Perception Under Higher-Order Outages (Layer 2)
- **Imported Discipline**: Robotic active perception, ecological foraging & Bayesian experimental design.
- **Core Question**: Can a distributed perception coordinator reverse its active sensing allocation between revisiting high-priority object $A$ `(A,A,A)` vs exploring lower-priority object $B$ `(A,A,B)` across two channels with **identical 1st-moment marginal reliability ($P(S_i)=0.50$) AND identical 2nd-moment pairwise persistence ($P(S_iS_j)=0.375$)**, differing ONLY in 3rd-order joint delivery $P(S_1S_2S_3)$ (`0.28125` vs `0.34375`)?
- **4-Part Contract**: Coordinator observes source uncertainties + causal block history -> BEFORE 3 sensors acquire their views -> chooses whether sensor 3 observes a 3rd view of $A$ or 1st view of $B$ -> wrong decision wastes coverage or leaves $A$ under-observed during correlated outages.
- **Analytical Witness**: Block success probability $s \in \{0 (1/3), 0.75 (2/3)\}$ (Env L) vs $s \in \{0.25 (2/3), 1 (1/3)\}$ (Env H). Marginal value of 3rd view of $A$ is $\Delta_A = r[P(S_3)-2rP(S_1S_3)+r^2P(S_1S_2S_3)]$: `0.064` (Env L) vs `0.096` (Env H), crossing $\Delta_B = 0.080$! Invisible to ANY 1st+2nd moment controller; upstream of sensing so downstream FEC cannot recover unacquired views.
- **Intervention**: Shuffle ONLY the causal block-level history cue across episodes matched on source uncertainty, marginal reliability, AND pairwise persistence.
- **Closest Literature**: `2610.34532v1` (2026-10, full-text verified: MGIB wireless allocation, `erasure=0, burst=0, third=0, moment=0`).
- **Proposed Falsifier (`<= 15` CPU-min / GPU-min)**: Exact enumeration of 8 delivery masks & Bayes fusion decoder across discrete calibrated confusion matrices AND real multi-view object/image features, sweeping continuous log-loss (not only binary resolution!), view correlation, causal history estimation of 3rd-order moments, and realistic cross-view redundancy.
- **Deadliest Baselines**: Channel-blind static allocation `(A,A,A)` or `(A,A,B)` + universal subset-trained fusion, 1st+2nd moment adaptive controller, cross-block interleaving (if latency allows!), sensor feature sharing + RS(3,2) coding, sample-complexity bottleneck of causally estimating $P(S_1S_2S_3)$ in real non-stationary channels!

---

## `Blind-7` — Pore-Throat Percolation for Navigable 3D Occupancy Map Transmission (Layer 1+2)
- **Imported Discipline**: Porous-media physics (pore-network extraction & invasion percolation).
- **Core Question**: When compressing reusable 3D occupancy maps for embodied navigation (destination & robot radius unknown at encode time), does protecting free-space percolation constrictions weighted by connected component volume ($V_1 \cdot V_2$ when two free-space components merge in descending-clearance union-find) beat both ordinary geometric refinement AND local minimum-clearance refinement on executable collision-free A* navigation, even at worse voxel occupancy IoU?
- **Intervention (equal transmitted bits, equal 4³ refinement blocks, equal coarse octree)**: Replace the connected-component volume product $V_1 \cdot V_2$ in the constriction score with a constant (`1`), keeping candidate constrictions, local clearance, block size, and wire budget identical — cleanly separating **H1 (global topological connectivity)** from **H2 (local narrow-passage geometry)**!
- **Proposed Falsifier (`<= 15` CPU-min)**: Real public [Moving AI 3D Voxel Pathfinding Benchmark](https://www.movingai.com/benchmarks/voxels.html) (`warframe.zip` `41.8 MB` LIVE HTTP 200!), `8+` distinct real 3D Warframe maps (`96^3` crops), exact 3D Euclidean distance transform, descending-clearance union-find, 6-connected A* on 100 unseen post-transmission start-goal pairs across 3 robot radii; compare conservative coarse octree + zlib + geometric refinement vs local minimum-clearance refinement vs component-volume-weighted percolation refinement at equal exact compressed byte budgets! Kill if component-weighted gains `<5 pp` collision-free navigable success over minimum-clearance refinement or raises collision rate.
- **Closest Literature**: Massonnat & Verbrugge (CoG 2024) octree convex merging; `OctoMap` (2013); `OctOcc` (AAAI 2024); `2611.37657v1` & `2612.29959v1` (2026) — none apply porous-media invasion-percolation component-volume weighting to bit-budgeted 3D map transmission.
- **Deadliest Baselines**: Conservative octree + zlib + RS(6,4), uniform finer octree at matched compressed bytes, local distance-transform / narrowest-clearance refinement (exact H2 control!), sparse 3D topological skeleton / medial-axis transmission, and direct waypoint transmission when goal is known in advance.
