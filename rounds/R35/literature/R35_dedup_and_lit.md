# Round 35 Deduplication, Literature Verification & Public Dataset Audit (`R35-DEDUP`)

- **Cycle / Round**: Cycle 9 · Round 35 (Overturning Common Intuitions & Seeking Sharp Counterexamples — Incorporating R34 3-Action Additive-Collapse Guardrail)
- **Inputs**: 12 independent cleanroom `--effort xhigh` counterexample proposals from [R35_A.md](../proposals/R35_A.md), [R35_B.md](../proposals/R35_B.md), [R35_C.md](../proposals/R35_C.md), [R35_D.md](../proposals/R35_D.md)
- **Literature Search Scope**: Executed via `literature-search-arxiv` rate-limited scripts (5 arXiv API queries through `2026-12-29`, 3 closest 2026 arXiv papers verified from **full HTML text**, plus web-verified classic precedents and zero-download HTTP `HEAD` / API metadata probes).

---

## 1. Historical Deduplication Matrix (12 Proposals vs R1–R34 Archive -> 7 Blind Candidates)

| Raw ID | Layer & Intuition Overturned | Core Mathematical Mechanism | Historical Overlap Check (R1–R34) | Disposition & Blind ID |
|---|---|---|---|---|
| `R35-D1` | L1 · Exact range-query perfection hurts single-hole generalization | `134`-bit exact Cartesian tree ($C_{72}$) forces `> 28.9%` worst-case pair error vs `133`-bit 4-band ranking `< 12.5%`; `O(n)` headroom screen on `1,300` `Fluvius` smart meters | **100% Novel** across all 34 rounds | **SELECT -> `Blind-1`** |
| `R35-C1` | L2 · Equal mean latency justifies a fixed semantic encoder | Assignment-cycle proof defeats ALL `1,296` additive encoder–decoder pairs (`+1/192`), ALL `16` additive encoders (`+1/48`), and source/channel-only (`1/2`); generalizes to `48` histories / `3.2×10^13` contexts | **100% Novel** (directly defeats R34's 3-action additive collapse!) | **SELECT -> `Blind-2`** |
| `R35-D2` | L1 · Exact nominal orientation suffices for post-hoc bias calibration | Non-commuting SO(3) trajectories separate by `7.3°` under `0.05` bias; `128`-bit `(R_0(T), A)` guarantees `< 0.40°` uniformly + exact prevalence bracket | Distinct from `R14-P3` (static Procrustes); **FLAG classic Forster 2015/2017 & `2310.08686v2` IMU bias-Jacobian preintegration!** | **SELECT -> `Blind-3`** |
| `R35-C3` | L2 · Lower latency variance improves time-critical inference | Equal mean `2` AND equal `50%` on-time prob, yet jittered `J` beats stable `S` (`0.270875 < 0.27225`, survives `0` cont. cost!) & defeats all 4 sequential additive policies; real `UCI 195` utterance endpoints | **100% Novel** (beats R34's 3-timeout collapse via 4-policy exhaustive table + natural utterance deadlines!) | **SELECT -> `Blind-4`** |
| `R35-B3` | L1 · More independently verified candidates improve reliability | Parallel first-to-pass verification race inflates silent factual error `18% -> 87%` at `K=64` despite equal mean latency `2` & 2-way tie; beats exact whole-program top-$K$ ranking (`90%` error) | **100% Novel** across all 34 rounds | **SELECT -> `Blind-5`** |
| `R35-B2` | L1 · Better geometric reconstruction preserves functional handedness | Averaging rotations projects to reflection `-I`, cutting Frobenius MSE `25%` below EVERY proper rotation while driving handedness error `0% -> 100%` | **100% Novel** across all 34 rounds | **SELECT -> `Blind-6`** |
| `R35-C2` | L2 · Diversity & interleaving always beat correlated failures | Correlated bank $C=(Z,Z,Z)$ vs diversified $D=W$ (equal `1/2` marginals); unique masks over all `42` subsets defeat additive (`+1/96`) AND paid 2-bit control beats unpaid 5-data channel-only (`7/48` vs `1/8`) | Partial conceptual cousin of `R22/R24` complementarity-redundancy ($\kappa_3$), EXCEPT here 2nd-order bank scheduling + paid control vs 5-data baseline on `PAMAP2` | **SELECT -> `Blind-7`** |
| `R35-A1` | L1 · 99.2% bit accuracy yields 50% parity query accuracy | Perfect Hamming ball splits weight-64 parity 50/50 | Pure uniform-bit parity theorem; proposer notes matched XOR sketch & rank-compressed answer bitmap tie 100% | **EXCLUDE (Matched linear ties)** |
| `R35-A2` | L1 · Globally optimal MSE erases topological holes | High-energy noise masks 63-vote majority holes; defeats raw linear sketches | Proposer notes ordinary majority filter + bitmap ties 100%; synthetic construction on Semeion | **EXCLUDE (Simple prefilter ties)** |
| `R35-A3` | L1 · Marginally zero-relevance stale tag saves 254 bits | $I(S;Y)=I(S;R)=0$ yet $I(S;Y|R)\approx 1$ | Classic Slepian–Wolf / index coding with side info; synthetic replacement cache | **EXCLUDE (Classic side-info coding)** |
| `R35-B1` | L1 · Exact parallel denoising reverses decision (`65% -> 35%`) | Synchronous block updates decay $m_i^{(t+1)}=\rho_i^2 m_i^{(t)}$ | Close conceptual overlap with `R31-Blind-1` / Gonzalez AISTATS 2011 synchronous Gibbs failure | **EXCLUDE (Overlaps R31-Blind-1)** |
| `R35-D3` | L1 · 3× lower interval MSE causes 70.8% clock drift | Independent vs cumulative rounding of intervals | Classical delta-sigma / cumulative timestamp quantization (proposer itself notes direct timestamp coding is identical) | **EXCLUDE (Classic timestamp coding)** |

---

## 2. Near-2-Year & Classic Literature Verification (Status Explicitly Tagged)

### `Blind-1` (`R35-D1`: Exact Cartesian-Tree RMQ Breaks under Single-Hole Generalization)
- **Full-Text Verified Preprint**: **Jin, Hong & Han (Oct 4, 2026)**, *"CT-Miner: Fast and Coarse-Grained Time-Series Pattern Mining via Cartesian Trees"*, [arXiv:2610.05330v1](https://arxiv.org/html/2610.05330v1) (`FULL HTML VERIFIED`).
  - **Overlap / Difference**: Uses Cartesian tree (CT) equivalence as a coarse-grained structural abstraction for time-series pattern mining (`O(n^2)` suffix tree); does NOT derive an equal-bit impossibility tradeoff proving exact CT compression (`134` bits) forces `> 28.9%` worst-case pair error on disconnected `Q_2` queries while a `133`-bit lossy 4-band ranking guarantees `< 12.5%`!
- **Abstract Verified & Classic Precedents**: **Fischer & Heun (SIAM J. Comput., 2011)** succinct $2n+o(n)$ RMQ Cartesian trees; **Munro et al. (`2104.13457v2`)** *Hypersuccinct Trees*; **Ferrada & Navarro (`1902.04427v2`)** *Compressed RMQ*; **CTM (`2606.18696v1`, Jun 2026)**. None quantifies the equal-rate lossy-ranking vs exact-CT generalization reversal on real smart-meter telemetry.
- **Strongest Baselines**: Enumerative Cartesian tree + ordering exceptions, DPCM/Rice/quantized source replay (check how compressible real 72-hour household meter traces are!), time-of-day prior tie-breaker, jointly optimized approximate ranking codec.

### `Blind-2` (`R35-C1`: Arrival-Time Dependent Semantic Coding — 1,296-Action Assignment Obstruction)
- **Literature Status**: Checked via arXiv & web through `2026-12-29`; no prior paper found establishing a Hall/assignment-cycle additive-selector impossibility over ALL `1,296` encoder–decoder pairs (explicitly blocking sign-flipped equivalent codewords) under equal mean latency (`4.5`) and equal `P(D<=4)=1/2`, scaling to `48` histories / `3.2×10^13` contexts.
- **Strongest Baselines**: 24-cell exact joint lookup table (oracle on the toy), fixed encoder + fully informed decoder (`1/2`), correlated source extrapolation at the receiver on 360° video.

### `Blind-3` (`R35-D2`: Non-Commutative SO(3) Gyroscope Bias Calibration Ambiguity)
- **Full-Text Verified Preprint**: **Li et al. (Sep 6, 2026)**, *"PLATO: Preintegration Learning from Accurate Trajectory Observations for Neural Inertial Odometry"*, [arXiv:2609.06450v1](https://arxiv.org/html/2609.06450v1) (`FULL HTML VERIFIED`) — learns continuous-time NODE bias dynamics with invariant-error preintegration.
- **CRITICAL CLASSIC & RECENT PRIOR ART (Abstract/Web Verified)**:
  - **Forster, Carlone, Dellaert & Scaramuzza (RSS 2015 / IEEE T-RO 2017)**, *On-Manifold Preintegration for Real-Time Visual-Inertial Odometry* — explicitly introduced preintegrated rotation $\Delta R_{ij}$ plus first-order bias Jacobian $J_{\Delta R}^{b_g} = \partial \Delta R_{ij}/\partial b_g$ to correct post-hoc constant gyro bias updates without re-integrating raw streams!
  - **Shalaby et al. ([arXiv:2310.08686v2](https://arxiv.org/abs/2310.08686v2), Oct 2023)**, *"IMU Preintegration for Multi-Robot Systems in the Presence of Bias and Communication Constraints"* — explicitly integrates bias Jacobians into communication-constrained multi-robot IMU preintegration!
- **Substantial Difference to Audit**: Does `Blind-3`'s `128`-bit quantized `(R_0(T), A = (1/T)\int R_0(t)dt)` + uniform commutator bound `< 0.40°` and exact prevalence bracket offer anything fundamentally beyond Forster's first-order bias Jacobian $\frac{\partial \Delta R}{\partial b_g}$ (which IS mathematically $-\int_0^T R_0(t)^\top dt$ in right-trivialized coordinates!)? Flag squarely for `R35-REV`!

### `Blind-4` (`R35-C3`: Higher Jitter Improves Optimal Time-Critical Inference at Equal Mean & Equal 50% On-Time Reliability)
- **Literature Status**: Zero hits on arXiv for `"latency variance" OR "jitter"` + `"optimal stopping"` + `"semantic communication"`; adjacent `UniExit` (`2611.09159v1`, verified in R34) optimizes mean/trend latency without equal-mean + equal-deadline-reliability variance reversals.
- **Strongest Baselines**: Free always-on packet buffer (architectural killer!), independently delayed duplicate transmission, exact 4-policy joint Bellman table, channel-only (`0.274`) & source-only DP (`0.2746875`).

### `Blind-5` (`R35-B3`: First-to-Pass Parallel Verification Race Bias in Generative Code Receivers)
- **Full-Text Verified Preprint**: **Ma et al. (Dec 17, 2026)**, *"Generative Verification of Evolving Code States for Early Feedback and RL Rewards"*, [arXiv:2612.29253v1](https://arxiv.org/html/2612.29253v1) (`FULL HTML VERIFIED`). Reviews code verifiers (`LEVER`, `CodeRanker`, `CodeJudge`, `CompassVerifier`), focusing on learned verification accuracy rather than order-statistic selection bias under parallel first-to-pass execution races!
- **Strongest Baselines**: Fixed pre-generation random priority (`18%`), behavioral consensus / clustering across public probes (`10%`, like AlphaCode / MBR-Exec), direct behavioral input-output predictor. *(Wait: flag whether "simply don't use first-to-pass; pick candidate #1 or wait for all K to finish" trivially eliminates the race — check exact wall-clock latency vs silent error tradeoff!)*

### `Blind-6` (`R35-B2`: Better Geometric Reconstruction Converges to Wrong Handedness on $O(3)$)
- **Classic Precedent**: **Kabsch (1976) / Umeyama (1991)** determinant-signed Procrustes projection onto $SO(3)$ vs $O(3)$; **Moakher (2002)** Euclidean vs geodesic means on $SO(3)$ (well-known that Euclidean mean of rotations can have negative determinant, e.g. $\frac{1}{3}(D_1+D_2+D_3) = -\frac{1}{3}I$!).
- **Substantial Difference to Audit**: Check whether `Blind-6`'s dual-context construction (allowing BOTH rotations AND legitimate reflections with identical elementwise marginals so a naive $SO(3)$ projection ALSO fails `50%`!) genuinely goes beyond Moakher (2002) & Kabsch–Umeyama!

### `Blind-7` (`R35-C2`: Correlated Failures Beat Even 5-Data Channel-Only Scheduler in Distributed Inference)
- **Literature & Internal Check**: Clean 2nd-order sensor-bank scheduling generalization of the complementarity-vs-redundancy principle (`PAMAP2` real wearable sensors); strong baseline resistance against unpaid 5-data channel-only (`7/48` vs `1/8`) and all `42` subset masks! Main vulnerability: centralized sensor fusion (`0` error) & tiny `PAMAP2` participant count (`9` subjects!).

---

## 3. Public Dataset Availability & Metadata Audit (Zero Data Downloaded)

| Candidate | Official Public Dataset | HTTP `HEAD` / API Status | Verified Size & License | Independent Source Unit & Zero-Install Readiness |
|---|---|---|---|---|
| `Blind-1` (`R35-D1`) | [MODERATE Fluvius Meters (Zenodo 20525554)](https://zenodo.org/records/20525554) | **`HTTP 200 OK`** | **`fluvius_wide_format.csv` `89.22 MB`** (MD5 verified) · CC BY 4.0 | Household smart meter (`1,300` real meters × `8,760` hrs); 100% zero-install (`numpy`/`pandas`) |
| `Blind-2` (`R35-C1`) | 360° Video Head Movement Dataset (Corbillon et al.) | Not yet probed directly; video decoding heavier | Multi-GB videos if raw 360° RGB required (trajectories small) | Viewer–video trajectory (grouped by viewer & video) |
| `Blind-3` (`R35-D2`) | [UCI 341 Smartphone Postural Transitions](https://archive.ics.uci.edu/static/public/341/smartphone+based+recognition+of+human+activities+and+postural+transitions.zip) | **`HTTP 200 OK`** | ~75.9 MB ZIP · CC BY 4.0 | Volunteer (`30` subjects, raw 50 Hz 3-axis gyro); 100% zero-install (`numpy`/`scipy`) |
| `Blind-4` (`R35-C3`) | [UCI 195 Spoken Arabic Digit](https://archive.ics.uci.edu/static/public/195/spoken+arabic+digit.zip) | **`HTTP 200 OK`** | Few MB ZIP · CC BY 4.0 | Speaker (`88` speakers, `8,800` utterances, real utterance endpoints!); 100% zero-install (`sklearn`/`numpy`) |
| `Blind-5` (`R35-B3`) | [CohereLabs/lbpp (HF)](https://huggingface.co/datasets/CohereLabs/lbpp) | **`HTTP 200 OK`** | Small Python benchmark | Original programming problem |
| `Blind-6` (`R35-B2`) | [Princeton ModelNet10](http://3dvision.princeton.edu/projects/2014/3DShapeNets/ModelNet10.zip) | **`HTTP 200 OK`** | `473.4 MB` ZIP | Original CAD mesh (`10` categories) |
| `Blind-7` (`R35-C2`) | [UCI 231 PAMAP2](https://archive.ics.uci.edu/static/public/231/pamap2+physical+activity+monitoring.zip) | **`HTTP 200 OK`** | ~688 MB ZIP · CC BY 4.0 | Participant (**only `9` participants** — severe cluster power limit!) |
