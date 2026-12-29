# Round 40 (Cycle 10 · R4) — Survivor & Lethal-Baseline Challenge Dossier

This dossier specifies three tightly scoped, high-falsifiability Round-40 challenge experiments targeting the three strongest unverified real-AI / exact-channel mechanisms surviving Cycle 10 (`R39-REV` `DEFER` mechanisms). Every challenge directly implements the exact lethal baseline and falsification protocol prescribed during Cycle-10 review, uses fresh non-overlapping datasets outside historical confirmation holdouts, and commits explicit prospective PASS/KILL gates prior to any data download (`G01–G08`).

---

## Blind-C1 (Layer 1 · Frozen `VAR-d16` Real-Image Challenge) — Does Prior-Dependent Soft-Evidence Attenuation Survive Token MAP, Tempered Posteriors, and Bit-Level Pseudo-Gray BSC?

### 1. Scientific question & tension resolved
- **Competing tension**:
  - **H1 (Genuine Prior-Dependent Rare-Token Suppression)**: In a frozen multiscale visual autoregressive model (`VAR-d16`, $K=4{,}096$ codebook, scales $(1,2,3,4,5,6,8,10,13,16)$) with reliable prefix scales $1\text{–}5$ ($55$ tokens) and an experimental $6\times 6$ refinement scale ($36 \times 12 = 432$ transmitted bits), soft-channel likelihood updates attenuate rare true tokens ($q_i(z_i) \ll 1$) even when delivered correctly ($a_i = \lambda q_i(y)/(1+\lambda q_i(y))$), causing an equal-bit, matched-conditional-MI hard erasure channel to preserve rare visual structures better than a soft channel.
  - **H2 (Decision-Rule / Sampling Collapse)**: Under a uniform prior with zero rare tokens, ancestral posterior sampling ($P(\widehat Z=Z)=(1-\delta)^2+(1-(1-\delta)^2)/K = 0.2502$ at $\delta=0.5$) already underperforms matched-MI hard erasure ($r = 0.4168$, recovery $0.4169$), whereas **Token MAP** achieves $0.5001 > 0.4169$. Furthermore, a realistic 12-bit binary symmetric channel (BSC) with bit-flip rate $e$ matched to the same conditional MI has a completely different likelihood geometry from uniform token substitution. Under H2, replacing ancestral posterior sampling with Token MAP, calibration-selected tempered posterior, or exact embedding MMSE—and testing realistic bit-level Pseudo-Gray BSC likelihoods—eliminates any rare-token reversal.

### 2. Frozen model, fresh non-ImageNet dataset, & visible-information contract
- **Frozen Model**: Official FoundationVision `VAR-d16` (`var_d16.pth`, `vae_ch160v4096z32.pth`, locally cached, `tf32=False`), conditioned strictly on the unconditional null class (`NULL_CLASS_LABEL = 1000`, $0$ class bits transmitted, avoiding single-class ImageNet mismatch on multi-object or non-ImageNet photos).
- **Fresh Public Dataset (Zero overlap with `DATASETS.csv` and all 18 holdouts)**: Official **Caltech-101** (`https://data.caltech.edu/records/mzrjq-6wc02/files/caltech-101.zip`, CC-BY-4.0, 101 object categories; exclude `BACKGROUND_Google`). Isolated intake (`G02/G03`): exact SHA-256 + 64-bit dHash ($\le 8$) near-duplicate clustering -> deterministic SHA-256 ordering of deduplicated object images (stratified at most 1 image per category before cycling) -> **`16` calibration images (`CAL16`)**, **`64` sealed evaluation images (`EVAL64`)**, remaining $>8{,}500$ images physically unextracted/sealed. Native center-crop to square and bicubic resize to $256\times 256$.
- **Visible-Information Contract**:
  - Sender transmits reliable prefix scales $1\text{–}5$ ($55 \times 12 = 660$ bits, identical across ALL arms) plus $36 \times 12 = 432$ bits for scale $6\times 6$ through the experimental channel. Zero ground-truth labels, zero token-rarity flags, zero oracle correctness indicators cross the channel.
  - Codebook bit-relabeling for Pseudo-Gray BSC is computed **strictly from the frozen VQ-VAE codebook weight matrix** (1D spectral/PCA ordering mapped to 12-bit Gray code, zero data access).

### 3. Matched-MI channels & ALL FOUR lethal receivers
- **Channel MI Calibration (Strictly on `CAL16` ONLY)**:
  - Compute exact frozen `VAR-d16` conditional priors $q_i \in \Delta^{4095}$ for all $16 \times 36 = 576$ scale-6 positions on `CAL16`.
  - **Soft-Unif**: Uniform token substitution $W_S(y\mid z)=(1-\delta)\mathbf 1[y=z]+\delta/4096$ at $\delta=0.50$. Compute empirical model-implied aggregate conditional MI $I_{\text{emp}}^{\text{Unif}} = \mathbb E_{\text{cal}}[\sum_i I_{q_i}(Z_i; Y_i^S)]$ and empirical entropy $H_{\text{emp}} = \mathbb E_{\text{cal}}[\sum_i H(q_i)]$.
  - **Hard-Erasure (`r_emp`)**: Set $r_{\text{emp}} = I_{\text{emp}}^{\text{Unif}} / H_{\text{emp}}$ so model-implied conditional MI matches Soft-Unif on `CAL16` (also log uniform-prior $r_{\text{unif}} = 0.4168034$ as a diagnostic control, and explicitly note source-vs-model MI mismatch!).
  - **Soft-BSC-Nat** and **Soft-BSC-PseudoGray**: 12 independent binary symmetric channels per token with bit-flip probability $e_{\text{nat}}, e_{\text{gray}} \in (0, 0.5)$ solved by bisection on `CAL16` so that $\mathbb E_{\text{cal}}[\sum_i I_{q_i}(Z_i; Y_i^{\text{BSC}})] = I_{\text{emp}}^{\text{Unif}}$ (matching BOTH operational transmitted bits $=432$ AND model-implied conditional MI!).
- **Four Receivers Evaluated on IDENTICAL Channel Outputs (Zero extra bits)**:
  1. **Ancestral Posterior Sampling (`Post-Sample`)**: Draw $Z_i \sim P_\theta(Z_i \mid Y_i, C)$, then ancestral completion of scales $8\text{–}16$ ($M=4$ independent seeds/image, no top-$k$/top-$p$ truncation).
  2. **Token MAP (`Token-MAP`)**: Select $\hat z_i = \arg\max_k P_\theta(Z_i = k \mid Y_i, C)$ at scale $6\times 6$, followed by matched ancestral and greedy completions of scales $8\text{–}16$.
  3. **Calibrated Tempered Posterior (`Temp-Post`)**: Sample/MAP from $P_\theta(Z_i \mid Y_i, C)^{1/\tau}$ (and separately tempered likelihood $q_i(k) W(Y_i\mid k)^\gamma$) with $(\tau, \gamma)$ selected STRICTLY on `CAL16` via leave-one-image-out CV for exact recovery and LPIPS.
  4. **Exact Embedding Posterior Mean (`Embed-MMSE`)**: Inject $\hat e_i = \sum_k P_\theta(Z_i=k \mid Y_i, C) e_k$ into the frozen VQ-VAE latent residual for scale $6\times 6$ (with matched scale $8\text{–}16$ completion), PLUS **Weight-Permutation Knockout** (swapping computed observation weights $a_i \leftrightarrow a_j$ on predeclared spatial pairs under Soft-Unif).
- **Uniform-Prior Analytical & Synthetic Sanity Control**: Verify on synthetic uniform-prior tokens that `Post-Sample` reproduces $0.2502$ vs Hard $0.4169$ vs `Token-MAP` $0.5001$ prior to real-image evaluation.

### 4. Metrics, prospective gates, & compute budget
- **Strata (Defined prospectively on `CAL16` BEFORE channel/outcomes)**: Rare-token stratum = tokens with $q_i(z_i) \le q_{20,\text{cal}}$ (bottom 20% prior mass on `CAL16`); Typical-token stratum = $q_i(z_i) \ge q_{80,\text{cal}}$ (top 20%).
- **Primary Endpoints (Independent unit = original image, 20,000 paired image-cluster bootstrap on `EVAL64`)**:
  - Exact scale-6 token recovery accuracy (overall, rare stratum, typical stratum, and correctly-delivered soft subset).
  - Scale-6 VQ embedding MSE (`L2^2` against ground-truth VQ embedding $e_{z_i}$).
  - Full-image decoded perceptual fidelity (`LPIPS-AlexNet` and frozen `DINOv2-wReg-Base` cosine similarity against clean original $256\times 256$ image).
- **Binding PASS Gates for H1 (Survival of Rare-Token Suppression)**:
  - **C1-P1**: Under **Soft-Unif**, `Hard(r_emp)` beats the **strongest calibration-selected soft receiver** (`Token-MAP` / `Temp-Post` / `Embed-MMSE`) on the rare-token stratum by $\ge 3.0\text{ pp}$ exact token recovery (or $\ge 5\%$ relative embedding MSE reduction), with positive 1-sided 95% LCB.
  - **C1-P2**: Under realistic **Bit-Level Pseudo-Gray BSC**, `Hard(r_emp)` STILL beats the strongest calibration-selected soft receiver on the rare-token stratum by $\ge 3.0\text{ pp}$ exact token recovery (or $\ge 5\%$ relative embedding MSE reduction), with positive 1-sided 95% LCB.
  - **C1-P3**: Rare-vs-typical interaction is significantly positive ($\ge 5.0\text{ pp}$, L95 $> 0$) AND weight-permutation knockout reverses $\ge 50\%$ of the correctly-delivered rare-token penalty.
  - **C1-P4**: Rare-token advantage transfers into full-image decoded `LPIPS` ($\ge 0.005$ improvement on top-quartile rare-token-density images, L95 $> 0$).
- **Clean Scientific Falsification (KILL H1 -> Publish Decision-Rule Collapse)**: If `Token-MAP` or `Temp-Post` beats or ties `Hard(r_emp)` overall AND eliminates the rare-token reversal (failing C1-P1 or C1-P2), archive `R39-B2` with an audited demonstration of why ancestral sampling vs MAP/tempering drove the claimed reversal.
- **Compute Budget**: Hard cap **`12.0` A800 GPU-minutes (`720` GPU-s)**; all weights 100% locally cached (`VAR-d16`, `DINOv2-wReg-Base`, `LPIPS`).

---

## Blind-C2 (Layer 2 · Pure CPU `0.0` GPU-min · Real ETH3D Stereo) — Does Matched-Count Correlated-Erasure Geometry Survive Rate-Optimized RS-FEC & Independent Distributed Senders?

### 1. Scientific question & tension resolved
- **Channel Construction (Verified Math `9/10`)**: Two distributed stereo cameras each transmit $n$ packets of equal size over links with identical marginal delivery $P(X_i=1)=P(Y_j=1)=0.80$ and **identical complete bivariate delivery-count generating function** $(0.12 + 0.08x + 0.08y + 0.72xy)^n$ (aligned joint $0.72$, unaligned $0.64$), differing ONLY in the hidden circular collision-offset support:
  - **Profile A**: $S_A = \{\pm 3, \pm 8\}$ (entropy 2 bits, mean 0, var 32.5, $\sigma_2 = 0.961940$).
  - **Profile B**: $S_B = \{\pm 1, \pm 9\}$ (entropy 2 bits, mean 0, var 32.5, $\sigma_2 = 0.853553$).
  - **Decorrelated Control (`Indep`)**: Independent links with exact same marginal delivery $0.80$ (joint $0.64$ everywhere).
- **Competing tension**:
  - **H1 (Nonlinear Stereo Amplification Survives FEC + Distributed Senders)**: Even after rate-optimized systematic MDS Reed–Solomon erasure coding `RS(n, k)` (strictly charging parity against payload feature count at fixed total transmitted bytes!) and strictly **independent camera packetization** (no cross-camera descriptor communication), matching the cyclic/epipolar-band packetization to Profile A vs Profile B preserves a practically meaningful ($\ge 1.0\text{ pp}$) nonlinear stereo matching F1 / epipolar accuracy gain.
  - **H2 (FEC & Distributed-Information Collapse)**: Because pairwise availability differences shrink from $2.00\text{ pp}$ (uncoded) to $0.82\text{ pp}$ (`RS(32,26)`), $0.23\text{ pp}$ (`RS(32,24)`), and $0.08\text{ pp}$ (`RS(96,72)`), and because independent cameras cannot compute cross-view Hungarian/QAP assignments without extra communication, rate-optimized `RS(n, k)` + distributed packetization collapses the profile-dependent stereo F1 advantage to $< 0.5\text{ pp}$ (even before deploying neural LightGlue).

### 2. Fresh public dataset, exact equal-byte packetization, & strict distributed contract
- **Fresh Public Dataset (Outside `DATASETS.csv` and all 18 holdouts)**: Official **ETH3D Two-View Stereo Training** (`https://www.eth3d.net/data/two_view_training.7z`, `14,283,045 B` + `https://www.eth3d.net/data/two_view_training_gt.7z`, `14,863,383 B`, CC-BY-NC-SA-4.0, 27 calibrated real indoor+outdoor stereo scenes with exact laser ground-truth disparity `.pfm` and occlusion masks). Isolated intake (`G02/G03`): exact SHA-256 verification, deduplication check, deterministic hash split -> **`9` calibration scenes (`CAL9`)** + **`18` sealed evaluation scenes (`EVAL18`)** (no Middlebury holdout touched!).
- **Exact Equal-Byte Payload & Systematic `RS(n, k)` Accounting**:
  - Total transmitted budget per camera = **exact `n = 32` packets × `512` bytes/packet = `16,384` bytes** (and extended interleaving test at `n = 96` packets × `170` bytes/packet $\approx$ `16,320` bytes for parity check!).
  - Each packet has a charged `4`-byte header (`packet_id`, `num_kpts`, `rs_k`). Each transmitted feature record uses exact `32` bytes: `4 B` quantized $(x, y)$ coordinates (`uint16 × 2`), `2 B` scale/response (`uint16`), `26 B` quantized descriptor (e.g., 208-bit binary ORB / 52-dim 4-bit oriented patch descriptor) -> exact `15` features/packet (`480 B` + `4 B` header + `28 B` zero pad = `512 B`).
  - Under systematic `RS(n, k)` ($k \in \{32, 30, 28, 26, 24, 22, 20\}$ for $n=32$; $k \in \{96, 84, 78, 72, 66\}$ for $n=96$): ONLY the first $k$ packets carry distinct features ($15k$ features/camera); the remaining $n - k$ packets carry systematic MDS parity symbols! Thus adding FEC strictly trades feature count for packet survival at **identical total transmitted bytes (`16,384 B`)**.
- **Strict Distributed Information Contract (Zero Cross-Camera Leakage)**:
  - **Camera 1** observes ONLY left image + public channel profile (`A` or `B`) + public rectified-epipolar row geometry.
  - **Camera 2** observes ONLY right image + public channel profile (`A` or `B`) + public rectified-epipolar row geometry.
  - **Deployable Assignments Compared**:
    1. `Epipolar-Strip Aligned` (bin keypoints into $k$ horizontal epipolar bands $y \in [0, H)$ mapped to packet indices $\{0, \dots, k-1\}$ identically across both cameras, with cyclic shift / spectral permutation matched to Profile `A` vs Profile `B`!),
    2. `Profile-Mismatched` (using Profile B's packet mapping on Profile A, and vice versa),
    3. `Random Permutation` (uniformly random packet assignment per view),
    4. `Cross-Camera Oracle QAP` (upper bound ONLY — explicitly labeled non-deployable, solving maximum-weight bipartite alignment of packet groups using ground-truth stereo overlap!).
- **Real Nonlinear Stereo Matcher (Pure CPU)**:
  - Extract local features independently per view (`skimage.feature.ORB` / multi-scale Harris+normalized oriented patch descriptors), transmit via simulated exact channel realizations ($R = 200$ paired channel draws/scene), decode systematic RS(n, k), then run **nonlinear Mutual-Nearest-Neighbor (MNN) with Lowe ratio test ($\rho = 0.80$) + RANSAC fundamental/epipolar inlier filtering**, scoring exact **Stereo Matching F1** against ETH3D `.pfm` laser disparity ground truth ($|d_{\text{pred}} - d_{\text{gt}}| \le 2.0\text{ px}$ on valid non-occluded pixels)!

### 3. Prospective gates & compute budget
- **Selection on `CAL9` ONLY**: Choose rate-optimal $k^*$ separately for Profile A, Profile B, and `Indep` on `CAL9` maximizing nonlinear Stereo F1.
- **Binding PASS Gates on `EVAL18` (20,000 paired scene-cluster bootstrap)**:
  - **C2-P1**: At the calibration-selected rate-optimal `RS(32, k*)`, the **independently implementable profile-matched assignment** beats the profile-mismatched assignment (AND random assignment) by $\ge +1.00\text{ pp}$ nonlinear Stereo F1 with positive 1-sided 95% LCB.
  - **C2-P2**: Profile-matched correlated links at `RS(32, k*)` beat the rate-optimal `Indep` decorrelated links by $\ge +0.50\text{ pp}$ Stereo F1 (L95 $> 0$).
  - **C2-P3**: Advantage remains $\ge +0.50\text{ pp}$ even if extended to longer codeblock `RS(96, k*)`.
- **Clean KILL Condition**: If rate-optimized `RS(32, k*)` collapses the deployable profile-matched Stereo F1 gain below $0.50\text{ pp}$ (or even the Cross-Camera Oracle QAP collapses below $0.50\text{ pp}$), permanently archive `Blind-6` at **`0.0` GPU-min** without touching LightGlue.
- **Compute Budget**: **`0.0` GPU-min** (pure CPU, $\le 8$ wall-min).

---

## Blind-C3 (Layer 2 · Pure CPU `0.0` GPU-min) — Does Delayed-Feedback Periodic-Channel Joint Scheduling Survive Exact Complete Causal HMM Filtering & Deadline-Feasible `RS(16,12)` FEC?

### 1. Scientific question & tension resolved
- **Exact Channel (Verified Exact Markov DP in `R39-REV`)**:
  - 32-state circular phase Markov chain $S_t \in \{0,\dots,31\}$ advancing by $J_t \in \{0, 1, 2\}$ with probabilities $(0.25, 0.50, 0.25)$ (stationary uniform). Loss probability is $0.04$ on quiet half $\{0..15\}$ and $0.36$ on busy half $\{16..31\}$ (exact mean loss $0.20$).
  - Delayed feedback at lag $H \in \{8, 16\}$ delivers BOTH the exact ACK/NACK $L_{t-H} \in \{0, 1\}$ AND a conditionally independent noisy phase bit $B_{t-H} \in \{\text{Quiet}, \text{Busy}\}$ with accuracy $0.90$.
- **Competing tension**:
  - **H1 (Higher-Order Joint Markov Correlation Survives Full HMM + Feasible FEC)**: Even after replacing a single noisy phase report with the **exact complete causal HMM forward belief filter** $\pi_t = P(S_t \mid \mathcal F_{t-H})$ over ALL prior ACKs and phase bits, AND adding deadline-feasible interleaved `RS(16, 12)` stride-4 coding within a strict $T=64$-slot deadline, optimizing for the **full joint Markov loss trajectory distribution** outperforms optimizing for the **exact HMM marginal delivery probabilities** on complementary / real-image semantic utilities by $\ge +1.50\text{ pp}$.
  - **H2 (Complete HMM Marginal & Feasible FEC Collapse)**: Once the controller maintains the complete causal HMM filter (eliminating the naive single-report reversal) and applies deadline-feasible interleaved `RS(16, 12)` (four blocks spanning $61 \le 64$ slots, raising block recovery above $90\text{–}97\%$), exact marginal-forecast scheduling captures nearly all achievable utility, collapsing the joint-vs-marginal gap below $0.50\text{ pp}$.

### 2. Exact causal controllers, four utility geometries, & real-data calibration
- **Strict Causal Information Contract**: At slot $t \in \{0,\dots,63\}$, the sender observes ONLY $\mathcal F_{t-H} = \{(L_\tau, B_\tau) : \tau \le t - H\}$ (plus $T_{\text{warmup}} = 32$ pre-episode feedback history slots from the stationary Markov chain so the HMM filter starts in realistic steady state!). ZERO future channel states or unreceived ACKs enter any controller.
- **Four Utility Geometries Evaluated Over $K=4$ Interleaved Semantic Groups (Budget = Exact 64 Channel Opportunities)**:
  1. **Additive Independent Utility** (exact sanity control: Marginal HMM MUST equal Joint HMM to Monte Carlo noise!).
  2. **Complementary Jointly-Required (`AND`-Gate / Multi-Region) Utility**: A semantic task succeeds iff a required subset of $m \in \{2, 3, 4\}$ coupled groups all survive (directly modeling multi-part segmentation / SAM mask dependencies).
  3. **Diminishing-Return Submodular Utility**: Concave coverage $U(S) = \sum_c w_c (1 - \prod_{g \in S} (1 - p_{c,g}))$.
  4. **Real-Scene Region-Importance Utility**: Group importance weights and pairwise spatial coupling matrices calibrated strictly from our **existing `iBims-1 CAL8` calibration scenes** (depth-edge regions across 4 quadrants — zero `EVAL16` or `SEALED59` access!).
- **Four Controllers at Strictly Matched Deadline $T = 64$ Slots**:
  1. `Myopic-1Report`: Uses only the single delayed noisy phase bit $B_{t-H}$.
  2. `HMM-Marginal-Uncoded`: Exact full causal HMM belief filter $\pi_t \to$ exact marginal delivery forecasts $p_t \to$ optimal marginal-independence slot assignment.
  3. `HMM-Joint-Uncoded`: Exact full causal HMM belief filter $\pi_t \to$ finite-horizon Monte Carlo / DP optimization over the **full joint correlated trajectory distribution** $P(L_{0..63} \mid \mathcal F_{-H}, \text{causal updates})$ (preserving exact causal belief updates on real future observations — fixing `R39-REV`'s Intervention-B critique!).
  4. `HMM-Marginal-RS(16,12)` vs `HMM-Joint-RS(16,12)`: Both controllers paired with deadline-feasible 4-way interleaved `RS(16, 12)` at stride 4 (each codeword spans slots $s, s+4, \dots, s+60$, finishing strictly inside $T=64$ slots! Also test adaptive-rate `RS(16, k)` for $k \in \{10, 12, 14, 16\}$!).

### 3. Prospective gates & compute budget
- **Sample Size**: $N_{\text{ep}} = 4{,}000$ independent stationary episodes per $(H, \text{utility}, \text{FEC})$ cell (paired across all 4 controllers on identical underlying Markov phase & loss trajectories!), with `20,000` paired episode bootstrap replicates.
- **Binding PASS Gates**:
  - **C3-P1 (Sanity)**: On Additive utility, `|Joint - Marginal| <= 0.10 pp` (proves zero non-causal leakage!).
  - **C3-P2 (Uncoded Joint Gain)**: On Complementary AND Real-Scene utilities at $H \in \{8, 16\}$, `HMM-Joint-Uncoded` beats `HMM-Marginal-Uncoded` by $\ge +1.50\text{ pp}$ normalized utility (L95 $> 0$).
  - **C3-P3 (Survival Under Feasible RS-FEC)**: Under the best deadline-feasible `RS(16, k*)` (chosen on separate `1,000` calibration episodes), `HMM-Joint-RS` STILL beats `HMM-Marginal-RS` by $\ge +1.00\text{ pp}$ normalized utility (L95 $> 0$), AND beats the best fixed non-adaptive `RS(16, k*)` baseline by $\ge +1.00\text{ pp}$.
- **Clean KILL Condition**: If complete causal HMM marginal forecasting + deadline-feasible `RS(16, k*)` collapses the joint-vs-marginal gain below $0.50\text{ pp}$ across all utility geometries, permanently archive `Blind-4` at **`0.0` GPU-min** without touching SAM.
- **Compute Budget**: **`0.0` GPU-min** (pure CPU, $\le 5$ wall-min).
