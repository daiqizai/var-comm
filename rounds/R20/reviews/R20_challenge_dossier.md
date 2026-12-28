# Round 20 · Cycle 5 Round 4 Concentrated Real-Neural Challenge Dossier (`Challenge-1` & `Challenge-2`)

**Context for Independent Hostile Reviewer:**  
Rounds 17, 18, and 19 (Cycle 5 Rounds 1–3) all ended in honest audited `KILL_STOP` verdicts (`0` survivors, `Laws 17–19`), preserving `100%` of the **17 locked confirmation holdouts (`0/17` opens)** and leaving **`5.28 / 6.00` A800 GPU-hours (`316.95` GPU-min)** available in the rolling budget.  
Round 20 is Cycle 5 Round 4 — a concentrated real-neural challenge of the **two highest-upside deferred real-model mechanisms from Cycle 5** (neither has ever been tested on real pretrained neural weights anywhere in Rounds 1–19). Both sit directly at the intersection of discrete residual/multiscale neural tokenization (`RVQ` & `VAR`) and lossy/erasure communication.

All models (`facebook/encodec_24khz`, `openai/whisper-small.en`, `FoundationVision/var` `VAR-d16 + VQVAE`, `DINOv2-wReg-B`, `LPIPS`) are already downloaded and verified loadable locally on this A800 node. **Your job is to attack BOTH challenges mercilessly, verify arithmetic and baselines, identify fatal flaws or loopholes, and output either `ADVANCE` (with exact conjunctive `S1..S6` fail-fast gates and `<= 12 A800 GPU-min` ceiling each), `REVISE_GATES`, or `KILL_NOW` for each challenge independently.**

---

## Challenge-1 — The Better Search Paradox on Real Pretrained Neural RVQ (`EnCodec-24kHz` + `Whisper-small.en`)

- **Core Scientific Question (Layer 1 + Layer 2 Erasure):**  
  *Does replacing standard greedy Residual Vector Quantization (`beam=1`) with deeper joint beam-search encoding (`beam ∈ {4, 16, 64}`) on a REAL frozen pretrained neural audio codec (`facebook/encodec_24khz`) improve full-depth (`K=4` `3.0 kbps` or `K=8` `6.0 kbps`) reconstruction quality while **degrading prefix-only (`k=1` `0.75 kbps` or `k=2` `1.5 kbps`) latent fidelity and downstream speech intelligibility (`Whisper-small.en` WER)** under refinement-layer erasure?*
- **Preflighted Real Codebook Geometry (`facebook/encodec_24khz`, `24 kHz`, `75 Hz` frames, `128-D` latent, `1024` codewords/stage = `10` bits/stage):**
  - `Q1`: norm mean `66.51` (`std 12.40`, median `67.37`, p95 `84.66`, max `107.25`)
  - `Q2`: norm mean `7.83` (`std 3.72`, median `7.28`, p95 `12.14`, max `53.23`)
  - `Q3`: norm mean `7.01` (median `6.03`, p95 `17.41`, max `47.30`)
  - `Q4`: norm mean `5.46` (median `5.18`, p95 `6.95`, max `46.84`)
  - `Q5..Q8`: norm mean `4.60–5.09` (max `37.7–58.2`).
  - **Why this is genuinely non-trivial:** Earlier blind review rightly criticized a synthetic 12-state witness because its refinement vector had $\|c_2\|/\|c_1\| = 1.118 > 1$. Real `EnCodec-24kHz` has average $\|c_2\|/\|c_1\| \approx 0.118$ (`8.5×` decay!), YET individual refinement vectors reach `47–58` and summed `Q2..Q4`/`Q2..Q8` residuals can cross Voronoi boundaries in `Q1`. It is genuinely unknown whether real trained RVQ produces material `Q1` flips and prefix semantic degradation, or whether strong empirical norm decay suppresses the paradox completely!
- **Dataset & Independent Unit (`0/17` existing holdouts touched):**
  - Official `LibriSpeech dev-clean` (`40` human speakers, CC-BY-4.0, zero prior use in this project):
    - `8` FIT speakers (`64` utterances) strictly for fitting a speaker-disjoint **calibrated prefix linear decoder probe**;
    - `16` DEV speakers (`96` utterances, `2.5–8.5 s` each, `6–22` words, `~25,000–35,000` `75 Hz` latent frames; **independent unit = human speaker, `N = 16`**);
    - `16` LOCKED CONFIRM speakers strictly unopened.
- **Exact Wire & Erasure Contract:**
  - Same frozen codebook (`10` bits/token/stage, `75` frames/s).
  - Full-depth operating points: `K = 4` (`3.0 kbps`, `40` bits/frame) and `K = 8` (`6.0 kbps`, `80` bits/frame).
  - Prefix depths: `k = 1` (`0.75 kbps`, `10` bits/frame) and `k = 2` (`1.5 kbps`, `20` bits/frame).
  - Packetization for channel erasure test: `10` frames/packet (`133.3 ms`), base layers `Q1..Qk` delivered, refinement layers `Q_{k+1}..Q_K` erased with probability $q \in \{0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0\}$ (both utterance-level prefix truncation for pure mechanism isolation AND packet-level random/bursty erasure with paired channel seeds across all arms!).
- **Decisive Intervention & Mandatory Geometry Diagnostics:**
  - Hold encoder latent $z$, frozen RVQ codebooks, frozen EnCodec decoder, bit count, and channel realization **100% identical**. Vary ONLY the encoder's multi-stage search objective/width:
    1. `Greedy (B=1)` (standard EnCodec);
    2. `Joint-Beam (B=4, 16, 64)` minimizing final depth-$K$ latent MSE $\|z - \sum_{j=1}^K c_j\|^2$;
    3. `Prefix-Aware-Beam (B=16)` minimizing erasure-weighted expected MSE $(1-\alpha)\|z - \hat z_K\|^2 + \alpha\|z - \hat z_k\|^2$ (identical codebook, bits, and beam width — zero wire overhead!);
    4. `Base-Locked-Beam (B=16)` (freeze `Q1` to greedy, beam search `Q2..Q_K` only);
    5. `Calibrated-Prefix-Head` (ridge linear map $\hat z_k \mapsto z$ fitted ONLY on the 8 FIT speakers before decoding, separating true prefix semantic loss from frozen EnCodec decoder distribution shift!);
    6. `Equal-Wire Greedy + RS UEP` (dropping higher refinement layers to protect base/prefix layers with equal total wire bytes under packet erasure).
  - **Mandatory Geometry Audit:** Measure (a) exact `%` of frames whose `Q1` and `Q1..Q2` codes change under `B ∈ {4, 16, 64}`, (b) exact $\|c_2\|/\|c_1\|$ and $\|\sum_{j=2}^K c_j\|/\|c_1\|$ specifically on **changed** vs **unchanged** frames, and (c) full-depth vs prefix-only latent MSE, waveform SI-SDR (dB), and frozen `Whisper-small.en` WER (plus clean-audio Whisper WER gate!).
- **Closest Verified 2024–2026 Literature:**
  - `CarryQ` (`arXiv:2611.35389`, Nov 2026, full-text verified) — carry-over quantization / multi-stage search;
  - `Agreeing on Allocation` (`arXiv:2612.38256v1`, 23 Dec 2026, full-text verified: `beam=0, erasure=0, whisper=0`) & `BAMU` (`arXiv:2608.08432`, Aug 2026) — dynamic frame-wise RVQ depth allocation on frozen speech codecs (orthogonal to uniform-depth joint beam-search prefix degradation).
- **Proposed Budget:** `<= 12 A800 GPU-min` (GPU 1 or 3).

---

## Challenge-2 — Autoregressive Cross-Scale Conditioning Drift in Real Frozen `VAR-d16` (`FoundationVision/var` on Disjoint `COCO 2017 val`)

- **Core Scientific Question (Layer 1 Generative Semantic Communication):**  
  *In frozen `VAR-d16 + VQVAE` (`4,096` vocab, 10 scales `1..16`), when the receiver has exact scales `1..6` (`91 × 12 = 1,092` bits) plus `4`-bit cluster IDs for all `64` scale-8 tokens (`256` bits, total `1,348` bits, unconditional `label=1000` so `0` class bits), and uses exact within-cluster restricted posterior sampling $q_i(v) \propto p_\theta(v \mid v_{1..6})\mathbf 1[c(v)=C_i]$: holding the emitted scale-8 tokens $v_8 \sim q_8$ identical in the final decoded image accumulator `f_hat`, does feeding $v_8$ vs an on-manifold in-cluster codebook representative $m_8$ vs restricted MAP vs continuous posterior mean $\mu_8$ into the `VAR-d16` transformer measurably change **evaluator-free true future-scale token NLL (`scales 10, 13, 16`)** and **complete `256×256` RGB image fidelity/semantics (`PSNR`, `LPIPS`, `DINOv2`)**?*
- **Why Earlier Objection Is Addressed:**  
  Earlier blind review (`R17-Blind-2`) noted that pitching `1,352` bits for `COCO Keypoints` is crushed by transmitting a `255`-bit estimated skeleton directly, while noting the **same-emitted-token conditioning switch** is scientifically clean. `Challenge-2` **eliminates the 255-bit skeleton vulnerability** by evaluating on (1) **evaluator-free true future-scale token NLL** (`scale 10`: 100 tokens; `scales 10+13+16`: 525 tokens) AND (2) **full `256×256` RGB image reconstruction** (`PSNR`, `LPIPS`, `DINOv2` cosine similarity), while directly confronting all lethal equal-bit visual baselines!
- **Dataset & Strict Unit Isolation (`0/17` existing holdouts touched):**
  - Strictly historically disjoint `COCO-R20-VAR-V1` (`coco_r20_var_manifest.json`, `sha16=f1e2727afc725ce5`): subtracted `3,057` historically evaluated / conservative COCO val2017 IDs (`COCO120`, `COCO200`, `VecFlow`, `MomentMAC`, `R2B/R3`, `RouteB`, `Story`):
    - `256` FIT images (`COCO-R20-FIT256`): strictly for fitting the `K = 16` (`4-bit`) k-means partition of the `4,096` VQ-VAE scale-8 codewords (plus a 2nd independent clustering seed/method for partition sensitivity);
    - `128` DEV images (`COCO-R20-DEV128`, **independent unit = source photograph, `N = 128`**): strictly unseen by clustering and zero overlap with all historical COCO evaluations;
    - `128` LOCKED RESERVED filenames strictly unopened.
- **Exact Wire Contract & Decisive Interventions (`1,348` bits total, `0` uncharged label bits):**
  - **Intervention A (Pure Conditioning Switch — Emitted Scale-8 Token Fixed in `f_hat`):** Keep `1,348` received bits, emitted scale-8 tokens $v_8 \sim q_8$ added to `f_hat`, and future sampling RNG identical; vary ONLY the scale-8 embedding fed into `vae.quantize.get_next_autoregressive_input` for `VAR-d16`:
    1. `Restricted-Sample` ($v_8 \sim q_8$);
    2. `In-Cluster-Medoid` ($m_8 = \arg\min_{u \in C_i} \|e_u - \mu_i\|^2$);
    3. `Restricted-MAP` ($\hat v_8^{\text{MAP}} = \arg\max_{u \in C_i} q_i(u)$);
    4. `Posterior-Mean-Continuous` ($\mu_8 = \sum_{u \in C_i} q_i(u) e_u$, continuous off-codebook conditional expectation);
    5. `Displacement-Matched-Sham` (discrete token $u \in C_i \setminus \{v_8\}$ matching $\|e_u - e_{v_8}\| \approx \|e_{m_8} - e_{v_8}\|$).
  - **Intervention B (Deployable Joint Accumulator + Transformer Switch):** Apply each of `Restricted-Sample`, `In-Cluster-Medoid`, `Restricted-MAP`, and `Posterior-Mean-Continuous` to **BOTH** `f_hat` and `VAR-d16` transformer input, comparing teacher-forced scale-10 NLL (`Δ_future`, nats/token & bits/token) AND end-to-end sampled `256×256` RGB `PSNR`, `LPIPS`, and `DINOv2` cosine similarity!
  - **Lethal Equal-Bit Sender Competitor (`1,348` bits, ZERO extra position bits!):**
    - `Top-21-Entropy Exact Scale-8`: Both sender and receiver deterministically compute the `VAR-d16` scale-8 predictive entropy $H(v_{8,j} \mid v_{1..6})$ from the already-received exact scales `1..6` (`0` extra index bits!), and spend the `256`-bit scale-8 budget sending **21 EXACT 12-bit scale-8 tokens** (`21 × 12 = 252 <= 256` bits!), filling the remaining 43 low-entropy positions via `VAR-d16` prior MAP / posterior-mean / sample!
    - Plus `Strided-21 Exact Scale-8` (`252` bits), `Prefix-Only` (`1,092` bits, `0` scale-8 bits), and `Oracle-Exact-Scale8` (`1,860` bits) diagnostic bounds!
    - Also test **equal-bit classical/entropy-coded baselines** (e.g., `WebP`/`JPEG` at `<= 1,348` bits = `168 B` if feasible or exact scale `1..6` arithmetic-coded rate comparison!).
- **Closest Verified 2025–2026 Literature:**
  - `IGG` (`2509.23876`), `LSRS` (`2512.03796`), `Logit Refiner` (`2609.11804`), `SAVAR` (`2611.11200`), `GLARE-Face` (`2612.32835`) (all full-text verified in R13/R15).
- **Proposed Budget:** `<= 12 A800 GPU-min` (GPU 1 or 3).
