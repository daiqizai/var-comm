# Round 3 — Phase 2: Deduplication, Full-Text Literature Audit, and External Dataset Readiness

- **Date:** 2026-12-28
- **Round 3 Theme:** Deliberately overturning common intuitions and hunting for structural counterexamples/anomalies across L1 and L2 (non-homogeneous shift in research objects and decision variables after Rounds 1 & 2).
- **Skills & Sources Used:** `literature-search-arxiv` (`search_arxiv.py`, `download_paper.py`) and `literature-search-openalex` (`openalex_cli.py`). Full-text HTML verified locally in `rounds/R3/literature/papers/` for 4 Dec 2026 arXiv preprints: `2612.20472v1`, `2612.34290v1`, `2612.40035v1`, `2612.41317v1` (plus R1/R2 verified papers `2608.12222v1`, `2610.34697v1`).

---

## 1. Full 12-Proposal Deduplication Matrix (vs History `R1-E`, R1, and R2)

| ID | Layer | Intuition Overturned & Mechanism | Overlap w/ History, R1, or R2 | Decision | Blind ID |
|---|---|---|---|---|---|
| `R3-A Q1` | L1+L2 | **Posterior sampling breaks Blackwell order**: stronger channel + exact generative posterior $X'\sim P(X\mid M)$ improves factual agreement (`54.17%->55.56%`) & keeps exact realism, yet worsens optimal downstream log-loss & Brier ($K_1\succeq K_2 \not\Rightarrow K_1^2 \succeq K_2^2$) | Zero overlap (`R1-P1`/`R2-P1` compared constrained decoding vs posterior sampling, NOT whether exact posterior sampling inverts Blackwell monotonicity of downstream Bayes risk!) | **Shortlist** | `R3-Cand-2` |
| `R3-A Q2` | L1 | **Semantic forgetting under rate doubling**: globally optimal 1-bit code keeps top fact $A$ at 100%, globally optimal 2-bit code sets $I(A;M)=0$ (50% acc) to unlock complementary $(B,C,B\oplus C)$; exact price of progressive preservation $=2/13$ | Zero overlap w/ history/R1/R2. Directly engages Equitz-Cover (1991) successive refinement in multi-query semantic communication. | **Shortlist** | `R3-Cand-4` |
| `R3-A Q3` | L2 | Parity-alternating modality allocation (`C -> CE -> CCC -> CCCE -> CCCCC`) despite C dominating E on all 1-use metrics | Narrow binary repetition tie-breaking; less broadly consequential than the 7 shortlisted candidates. | Drop | — |
| `R3-B Q1` | L2 | **Credible disagreement**: improving channel creates low-high-low optimal verification (`0% -> 40.25% -> 0%`); intermediate channel has **zero immediate classification value** yet strictly lowers verification-aware risk (`0.20 -> 0.168`) | Zero overlap w/ `R1-P6` (interactive feedback query); here zero feedback, receiver-side compute escalation, survives `[3,1,3]` MDS/FEC & exact Bayes inference! | **Shortlist** | `R3-Cand-1` |
| `R3-B Q2` | L2 | Irreversible fusion aliasing: deliberately discarding 1 of 2 correctly received independent packets cuts error (`0.185 -> 0.175`) under equal-weight vote pooling | Narrow tie-symmetry effect (`0.33 pp` average gap); vanishes if source provenance is kept. `R3-A Q1` studies irreversible generative sampling far more cleanly. | Drop | — |
| `R3-B Q3` | L2 | Equal marginal reliability + fixed 2-packet delivery flips globally optimal 1-bit early feature (`A⊕C` vs `A⊕B` vs static `A`) | Shares correlated-erasure parity coding motif with R1-P4 / R2-P2; avoid 3rd-round homogeneity per Section 3.6. | Defer | — |
| `R3-C Q1` | L2 | Strategic information disclosure: higher reverse feedback reliability doubles error (`10% -> 20%`) when sender/receiver objectives conflict | Heavy overlap with classical Crawford-Sobel (1982) cheap talk / signaling games; drifts toward game theory. | Drop | — |
| `R3-C Q2` | L1+L2 | **Information arriving too early**: moving 1 bit from 100%-reliable early slot to 25%-erasure late slot raises exact Bayes accuracy (`75% -> 93.75%`) under finite AI persistent memory before query arrival | Zero overlap w/ history/R1/R2; completely immune to early FEC; directly targets streaming AI memory / KV-cache bottlenecks. | **Shortlist** | `R3-Cand-5` |
| `R3-C Q3` | L2 | **Reward curvature flips feedback value** from exactly `0` (saturating reward) to `r·min(1, 2^f(K-f)/n)` (`+32.14 pp` at $n=7, K=4$, optimal partial feedback $f=2<3$) under identical channels & total bits | Generalizes R2-P3's reward-curvature discovery into a brand-new decision variable (forward-vs-feedback bit split $f+k=K$), proven optimal over all nonlinear open-loop codes. | **Shortlist** | `R3-Cand-7` |
| `R3-D Q1` | L1+L2 | **Optimal noise-robust redundancy collapse destroys OOD detectability**: raising channel noise $p: 0.05\to 0.15$ flips every optimal proper-score encoder from `(A,B)` to `(A,A)`, improving ID log-loss while driving oracle OOD `AUROC* -> 0.50` | Zero overlap w/ history/R1/R2. Brand-new open-set semantic communication law; directly testable on newly acquired zero-overlap `CLINC150`! | **Shortlist** | `R3-Cand-6` |
| `R3-D Q2` | L1+L2 | **Cleaner channel + strictly proper scoring inverts selective risk**: cutting BSC noise 100x (`0.10 -> 0.001`) lowers optimal log-loss & Brier yet flips encoder ($f_S\to f_U$), making 50%-coverage selective error surge **3.6x** (`1.36% -> 4.90%`) even under exact Bayesian calibration! | Zero overlap w/ history/R1/R2. Directly tests whether channel-adaptive representation re-optimization breaks Blackwell safety monotonicity on real `CLINC150` / `FSDD` / `CORD-v2`! | **Shortlist** | `R3-Cand-3` |
| `R3-D Q3` | L2 | Metric inversion (field accuracy & joint log-loss prefer Split while complete-record accuracy flips Bundle vs Split) | Overlaps `R1-P4` (multi-field packet bundling vs splitting where equal-rate MDS dominated). | Drop | — |

**Shortlist Balance:** 7 genuinely distinct, non-repetitive anomalies (`1 pure L1`, `4 L1+L2`, `2 pure L2`; **0 R1/R2 continuations**!).

---

## 2. Literature Verification for All 7 Shortlisted Round 3 Candidates

1. **`R3-B Q1` (`R3-Cand-1`) — Credible Disagreement & Non-Monotonic Verification**:
   - *Arbiter: Preventing Destructive Escalation in Visual Grounding via Preservation-First Selection* — arXiv:2612.34290v1 (2026-12-21, **preprint, full-text HTML verified**): https://arxiv.org/abs/2612.34290 . Addresses non-nested cascades and when to escalate vs preserve local predictions, but with zero wireless channel model and no channel-induced low-high-low verification curve.
   - *Robust Calibration of Interactive Verification Systems for LLM Agents* — arXiv:2612.40035v1 (2026-12-23, **preprint, full-text HTML verified**): https://arxiv.org/abs/2612.40035 . Calibrates verifier error under $f$-divergence poisoning; does not study how improving a cooperative channel *increases* optimal verifier invocation when immediate classification accuracy is flat.
   - *Classic Precedent:* Chow (1970) optimal reject option & Madras et al. (2018) learning to defer (**classic precedents, full text not downloaded**).

2. **`R3-A Q1` (`R3-Cand-2`) — Posterior Sampling Breaks Blackwell Order ($K$ vs $K^2$)**:
   - *Lossy Compression, Realism, and Coordination* — arXiv:2608.12222v1 (2026-08-12, **preprint, full-text HTML verified in R2**): https://arxiv.org/abs/2608.12222 ; and *Semantic Transferability of Generative RDP Systems* — arXiv:2610.34697v1 (2026-10-26, **preprint, full-text HTML verified in R1**): https://arxiv.org/abs/2610.34697 . Neither characterizes when exact Bayesian posterior sampling reverses the Blackwell ordering of communication channels for downstream proper scoring rules.
   - *Classic Precedent:* Blackwell (1953) comparison of experiments; Blau & Michaeli (ICML 2019, OpenAlex verified, 610 cites): https://doi.org/10.48550/arxiv.1901.07821 .

3. **`R3-D Q2` (`R3-Cand-3`) — Cleaner Channel + Strictly Proper Scoring Inverts Selective Risk**:
   - *Semantic Communication over Noisy Channels: Semantics-Native Speaker–Listener Design* — arXiv:2612.20472v1 (2026-12-13, **preprint, full-text HTML verified**): https://arxiv.org/abs/2612.20472 . Derives Blahut-Arimoto noisy-channel speaker-listener optimality under channel-averaged distortion; does not investigate whether re-optimizing a proper-score encoder on a cleaner channel worsens calibrated selective risk at fixed coverage.
   - *When Can a Disconnected Agent Act? Budgeted Policy Leases and Safe Abstention Under Stale State* — arXiv:2612.41317v1 (2026-12-24, **preprint, full-text HTML verified**): https://arxiv.org/abs/2612.41317 . Studies safe abstention under stale authorization leases; orthogonal to channel-adaptive proper-score partition switching.

4. **`R3-A Q2` (`R3-Cand-4`) — Semantic Forgetting Under Rate Doubling**:
   - *Successive Refinement of Information* — Equitz & Cover, *IEEE Trans. Info. Theory* 1991 (**published, OpenAlex verified**, 643 cites): https://doi.org/10.1109/18.75242 ; and Rimoldi, *IEEE TIT* 1994 (**published, OpenAlex verified**, 277 cites): https://doi.org/10.1109/18.272493 . Characterizes classical single-distortion non-successive-refinability; does NOT analyze **complete mutual-information forgetting $I(A;M)=0$** of the highest-weight semantic fact under multi-query proper scoring loss and exact progressive preservation price.

5. **`R3-C Q2` (`R3-Cand-5`) — Information Arriving Too Early Under Finite AI Memory**:
   - *When Should Robot-Use Agents Forget?* — arXiv:2612.41181v1 (2026-12-24, **preprint, abstract verified**): https://arxiv.org/abs/2612.41181 . Studies discarding stale dialogue history when physical world state changes; distinct from optimal *delaying* of unchanging source facts past a finite-memory bottleneck when future query identity is unknown.

6. **`R3-D Q1` (`R3-Cand-6`) — Optimal Noise-Robust Redundancy Collapse Destroys OOD Evidence**:
   - *Invariance Principle Meets Information Bottleneck for Out-of-Distribution Generalization* — Ahuja et al., NeurIPS 2021 (**published, OpenAlex verified**, 405 cites): https://doi.org/10.48550/arxiv.2106.06607 ; and *IBPL: Information Bottleneck-based Prompt Learning for Graph OOD Detection* — *Neural Networks* 2025 (**published, OpenAlex verified**, 32 cites): https://doi.org/10.1016/j.neunet.2025.107381 . Neither characterizes a **channel-noise-induced phase transition** where optimal proper-score redundancy collapses cross-modal OOD detectability to `AUROC* = 0.50` while improving ID log-loss.

7. **`R3-C Q3` (`R3-Cand-7`) — Reward Curvature Flips Value of Feedback from 0 to $r\min(1,2^f(K-f)/n)$**:
   - *When Can a Disconnected Agent Act?* — arXiv:2612.41317v1 (2026-12-24, **preprint, full-text HTML verified**): https://arxiv.org/abs/2612.41317 .
   - *Classic Precedent:* Shannon (1956) zero-error capacity with feedback & classical feedback-for-memoryless-channels theory (feedback does not increase DMC capacity, yet under multi-object completion reward with fixed total bits $f+k=K$, `R3-C Q3` proves an exact multiplicative separation between saturating vs completion utility!).

---

## 3. Round 3 External Dataset Acquisition & Verification

- **Newly Acquired in R3:** **`CLINC150`** (`https://github.com/clinc/oos-eval`, CC-BY-3.0) — 150 fine-grained spoken-assistant intent classes + explicit real Out-of-Scope (`oos`) abstention class!
  - We caught 5 exact text duplicates (`3` `train∩val`, `2` `train∩test`; `0` `val∩test`), purged them from train, and built 3 mutually zero-overlap manifests registered in `DATASETS.csv`:
    - `CLINC150-TR-CLEAN` (`15,095` utterances, `d3460b03cc624f45`)
    - `CLINC150-DEV-VAL` (`3,100` utterances = 3,000 ID + 100 OOS, `79612f007ed746e6`)
    - `CLINC150-CONFIRM-TEST` (**LOCKED UNTOUCHED**, `5,500` utterances = 4,500 ID + 1,000 OOS, `70238c628dee9371`)
- **Additional Clean Real Multi-Modal Assets with Untouched Locked Holdouts:** `FSDD-DEV-4SPK` / `FSDD-HOLD-2SPK` (human speech, 6 speakers), `CORD-V2-VAL100` / `CORD-V2-TEST100` (multi-field receipts), `FUNSD-TR149` / `FUNSD-TE50` (scanned forms + NER + OCR).
- **Attempted & Rejected External Sources:** `UCI Multiple Features` (`archive.ics.uci.edu` TLS connection reset); `stanfordnlp/snli` on HF `datasets-server` exposes only aggregated single labels rather than raw 5-annotator disagreement votes.

---

## 4. Private Blind-Review Mapping (Withheld from `R3_candidates_blind.md`)

| Blind ID | Source Proposal | Layer |
|---|---|---|
| `R3-Cand-1` | `R3-B Q1` (Credible Disagreement & Non-Monotonic Verification) | L2 |
| `R3-Cand-2` | `R3-A Q1` (Posterior Sampling Breaks Blackwell Order $K$ vs $K^2$) | L1 + L2 |
| `R3-Cand-3` | `R3-D Q2` (Cleaner Channel + Proper Scoring Inverts Selective Risk 3.6x) | L1 + L2 |
| `R3-Cand-4` | `R3-A Q2` (Semantic Forgetting Under Rate Doubling; Price $=2/13$) | L1 |
| `R3-Cand-5` | `R3-C Q2` (Information Arriving Too Early Under Finite AI Memory) | L1 + L2 |
| `R3-Cand-6` | `R3-D Q1` (Noise-Robust Redundancy Collapse Destroys OOD Evidence) | L1 + L2 |
| `R3-Cand-7` | `R3-C Q3` (Reward Curvature Flips Feedback Value $0$ vs $2^f(K-f)/n$) | L2 |
