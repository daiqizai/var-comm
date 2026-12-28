# Round 19 · Panel D — Three Counterintuitive Communication Anomalies

**Scope.** All three proposals are zero-training experiments. Numerical magnitudes are preregistered predictions or analytical consequences of the specified interventions. No empirical results are claimed.

| Rank | Proposal | Intuition under attack | Predicted anomaly |
|---|---|---|---|
| 1 | **Repair the Unchanged Tokens** | Correcting corrupted tokens repairs a long-context receiver | Recomputing nearby unchanged tokens recovers 2–5× more predictive accuracy |
| 2 | **The 95%-Reliable Navigation Disaster** | More accurate distributed policy updates improve execution | Raising delivery reliability from 10% to 95% increases loop failures from 10% to 76% |
| 3 | **Make Both Microphones Fail Together** | Independent outages provide useful diversity | Perfectly correlated outages improve synchronization accuracy by 15–23 percentage points |

---

# Proposal 1 — Repair the Unchanged Tokens

**Modality:** Stateful code completion, long-context language models, incremental semantic communication.

**Research priority:** Highest. Strong potential for a genuinely new source-side communication mechanism.

## 1. Common intuition being refuted

A receiver maintains a long code context and its Transformer KV cache. An early identifier was transmitted incorrectly. The sender subsequently delivers its exact correction.

The conventional engineering response is:

- Replace the erroneous token.
- Recompute its KV entries.
- Preserve unchanged tokens and their cached representations.
- Resume generation.

The assumption is that the location of corrupted information identifies the location requiring computational repair.

## 2. Counterexample and predicted anomaly

Consider a long Python source file containing the following statement.

```python
customer_record = database.fetch(customer_id)
```

The receiver originally obtained `supplier_record` instead of `customer_record`. Thousands of tokens later, the programmer requests completion involving `customer_record`.

The identifier correction arrives perfectly.

The surprising possibility is that the most consequential corrupted KV entries belong to subsequent tokens such as `=`, `database`, `.`, and `fetch`.

These tokens were transmitted correctly, but their hidden representations were computed while attending to the wrong identifier. They may carry contextual associations that subsequent attention retrieves during code completion.

Consequently, the receiver can contain an exact source document alongside a computationally incorrect representation of that document.

### Predicted result

Define predictive recovery relative to stale and fully recomputed receivers:

\[
R(S)=1-
\frac{\sum_i D_{\mathrm{KL}}(P_i^{\mathrm{fresh}}\Vert P_i^S)}
{\sum_i D_{\mathrm{KL}}(P_i^{\mathrm{fresh}}\Vert P_i^{\mathrm{stale}})}
\]

Here \(S\) identifies the KV entries committed after repair. Negative recovery is permitted.

| Receiver repair policy | Predicted recovery |
|---|---:|
| Correct source text, retain stale cache | 0% |
| Commit corrected identifier KV only | 10–30% |
| Commit one immediately following unchanged token | 25–55% |
| Commit four neighboring unchanged tokens | 45–75% |
| Commit four distant unchanged tokens | 0–15% |
| Exact suffix replay | 100% |

The central discovery would be that **the most valuable repair target can be a token with zero transmission error**.

A stronger anomaly would occur if correcting only the identifier produces negative recovery because fresh and stale representations interact inconsistently.

## 3. Competing explanations

### H1 — Information migrates into neighboring representations

Causal attention transfers identifier-dependent information into subsequent token representations. Later retrieval depends substantially on these downstream associations.

The strongest repair locations should concentrate immediately after the edited identifier and shift when intervening syntax changes.

### H2 — Generic cache disturbance or additional computation

Any sufficiently large local recomputation improves consistency. Apparent successor-token importance comes from additional computation, position bias, or attention concentration around structurally important syntax.

Matched recomputation and randomized writeback should eliminate the advantage.

## 4. Decisive single-variable causal intervention

**Manipulated variable:** Which freshly recomputed KV entries are committed to the persistent receiver cache.

For each source file:

1. Construct a stale cache containing one erroneous identifier at position \(t\).
2. Deliver the same exact compressed correction to every experimental arm.
3. Recompute the same contiguous block \(t,\ldots,t+15\) against the valid preceding cache.
4. Commit exactly one KV position according to the experimental condition.
5. Process the identical fresh query suffix.
6. Compare its predictive distribution with exact recomputation.

| Arm | Committed KV position |
|---|---|
| A | Edited token \(t\) |
| B | First unchanged successor \(t+1\) |
| C | Second unchanged successor \(t+2\) |
| D | Uniformly sampled position \(t+8,\ldots,t+15\) |
| E | Random permutation of repair locations across examples |

Every arm performs identical forward computation, receives identical bytes, and writes the same number of KV vectors.

Repeat with four committed positions per arm.

**Clean negative control:** Perform the identical experiment when the original identifier was already correct. Differences should disappear within numerical tolerance.

**Mechanistic positive control:** Insert naturally occurring syntactic separators between an identifier and its associated value, then test whether the repair-importance peak moves with the association.

## 5. Cheapest decisive falsifier

| Component | Specification |
|---|---|
| Model | Qwen2.5-Coder-1.5B |
| Dataset | CodeSearchNet Python |
| Context | 2,048–4,096 tokens |
| Independent units | 64 repositories, maximum one primary example per repository |
| Corruption | One same-token-length identifier substitution using another identifier from the file |
| Evaluation | Held-out natural continuation after a distant identifier recurrence |
| Training | None |
| Budget | Hard cap of 15 A800 GPU-minutes |

Use only examples selected by source syntax and recurrence before inspecting model outputs.

Cache the fresh and stale reference computations once. Perform sparse repair comparisons using the shared references.

### Exact kill thresholds

Kill the primary hypothesis if any of the following occurs:

- Mean recovery advantage of the best preregistered unchanged-successor arm over the edited-token arm is below **15 percentage points**.
- The repository-bootstrap 95% confidence interval for that advantage includes zero.
- Fewer than **55% of repositories** favor successor repair.
- The distant-position control obtains over **80%** of the successor advantage.
- The aggregate stale-versus-fresh divergence is below **0.02 nats per evaluated prediction**.
- The advantage disappears when measuring held-out ground-truth token log likelihood.

Kill the long-context efficiency claim separately if optimized exact suffix replay costs less than **10×** the proposed local repair.

If the computational cap prevents the minimum sample from completing, classify the pilot as inconclusive.

## 6. Ideal public dataset and ground truth

**Primary dataset:** CodeSearchNet Python.

**Larger validation:** Long Python source files from public permissively licensed code corpora, maintaining repository-level separation.

Select natural identifier recurrences with:

- An early definition or assignment.
- At least 512 intervening tokens.
- A subsequent natural occurrence associated with a held-out completion.
- Tokenization-compatible corruption.

Ground-truth metrics:

1. KL divergence from exact corrected-context inference.
2. Negative log likelihood of the actual held-out continuation.
3. Exact next-token correctness.
4. Recovery per millisecond and per committed cache byte.
5. Functional test success where executable examples are available.

The independent statistical unit is the **repository**.

## 7. Self-hostile kill check

| Hostile baseline | Required comparison |
|---|---|
| zstd/lzma + optimal RS | Transmit a losslessly compressed identifier correction or complete corrected source. Optimize protection under the same channel trace. |
| Stronger RS | Measure how frequently early errors survive protection and become late corrections. |
| Direct answer | Evaluate unseen receiver-side completion requests issued after synchronization. Compare against sending compressed completions when the sender knows the request. |
| Exact edit log | Give every receiver the exact edit position, old identifier, new identifier, and checksum. |
| Binary sketch + checksum | Use block hashes and exact mismatch localization before cache repair. |
| Full restart | Compare complete prefill and optimized replay from the earliest affected token using retained valid prefix KV. |
| Exact inference | Use fresh corrected-context inference as the predictive oracle. |
| Strongest algorithmic competitor | Attention-guided selective recomputation, recent-window replay, and random equal-cost KV repair. |

**Why this could survive:** Even perfect edit localization and lossless correction leave a computational consistency problem. Better channel coding reduces its incidence, while late-arriving source revisions can create the same problem on an error-free link.

**Fatal collapse condition:** A simple fixed-window replay or optimized exact suffix replay matches the recovery–latency frontier. In that case, the observation remains interesting mechanistically but provides little justification for a new communication system.

**Potential paper thesis:** Semantic repair importance follows the receiver's computational dependencies rather than the source's transmission-error locations.

---

# Proposal 2 — The 95%-Reliable Navigation Disaster

**Modality:** Distributed game policies, executable spatial instructions, multi-step navigation agents.

**Research priority:** Strongest analytical counterexample. Particularly suitable for a three-minute presentation.

## 1. Common intuition being refuted

Suppose a distributed navigation system updates local routing instructions following a change in destination preference, congestion, or service availability.

Each successfully delivered update makes one local instruction closer to the globally optimal new policy.

The intuitive prediction is that increasing successful update delivery improves execution quality.

## 2. Counterexample and predicted anomaly

Imagine a corridor connecting two operational exits, A and B.

Originally, every sign directs travelers toward A. Following a change in congestion, B becomes preferable. A remains operational.

The controller broadcasts new instructions pointing toward B.

```text
OLD

A ← 1 ← 2 ← 3 ← 4 ← 5 ← 6 ← B

PARTIALLY UPDATED

A ← 1 → 2 → 3 → 4 ← 5 → 6 → B
                └──┘
             routing loop

NEW

A → 1 → 2 → 3 → 4 → 5 → 6 → B
```

A traveler following local instructions can become trapped between two individually reasonable neighboring instructions.

Consider \(m\) switchable locations and a traveler starting at location 1. Each location independently receives its update with probability \(p\).

Three outcomes exhaust the possibilities:

- Location 1 remains stale, and the traveler reaches A.
- Every location updates, and the traveler reaches B.
- Location 1 updates while some downstream location remains stale, creating a reachable two-cycle.

Therefore,

\[
P_{\mathrm{loop}}(p)=p-p^m.
\]

Meanwhile, expected normalized instruction distortion relative to the new policy is

\[
D_{\mathrm{policy}}(p)=1-p.
\]

For \(m=32\):

| Update reliability | Incorrect instructions | Execution loop probability |
|---:|---:|---:|
| 0% | 100% | 0% |
| 10% | 90% | 10.0% |
| 50% | 50% | 50.0% |
| 80% | 20% | 79.9% |
| 90% | 10% | 86.6% |
| 95% | 5% | 75.6% |
| 99% | 1% | 26.5% |
| 100% | 0% | 0% |

The maximum occurs at

\[
p^\star=m^{-1/(m-1)}\approx0.894.
\]

**Reducing instruction distortion from 90% to 5% increases catastrophic execution failure approximately 7.6-fold.**

The corridor supplies the analytical explanation. The actual research question is whether the effect survives realistic game maps, alternative routes, and optimized communication baselines.

## 3. Competing explanations

### H1 — Incompatible policy composition

Execution quality depends on whether neighboring instructions form a coherent transition graph.

An update can be locally correct while introducing a strongly connected component with no reachable exit.

The arrangement of repaired decisions should predict failures substantially better than their pointwise accuracy.

### H2 — Artificial corridor geometry and adversarial starting positions

The anomaly depends on a particular one-dimensional topology, a specially selected starting state, and a memoryless navigation rule.

Realistic two-dimensional environments with multiple paths should eliminate or sharply attenuate the effect.

## 4. Decisive single-variable causal intervention

**Manipulated variable:** Spatial arrangement of successfully installed policy updates.

For each real map and start–goal configuration:

1. Compute complete old and new shortest-path policies.
2. Identify locations where instructions differ.
3. Select exactly \(k\) locations for the new policy.
4. Keep all other locations on the old policy.
5. Execute the identical starting population.

| Arm | Update arrangement |
|---|---|
| A | Uniform independent placement conditioned on exactly \(k\) updates |
| B | Contiguous spatial clusters |
| C | Destination-outward installation |
| D | Start-outward installation |
| E | Random permutation of B's updated location labels |

All arms transmit the same padded update records, install exactly \(k\) changes, and receive the same aggregate useful bytes.

Each rollout uses the same fixed simulation budget, including padding after early termination.

The pointwise instruction distortion is exactly matched.

**Clean negative control:** Restrict evaluation to policy pairs whose combined transition graph is acyclic. The composition explanation predicts zero routing loops regardless of update placement.

**Second negative control:** Use identical old and new destinations with unchanged routing instructions.

## 5. Cheapest decisive falsifier

| Component | Specification |
|---|---|
| Dataset | Moving AI Lab pathfinding benchmarks |
| Map families | Commercial-game maps, rooms, mazes, random obstacles |
| Independent units | At least 40 distinct maps |
| Workload | 20 destination-change configurations per map |
| Starting population | Uniformly sampled reachable locations plus separately reported near-old-exit starts |
| Reliability levels | 0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 1 |
| Algorithm | Cached shortest-path trees and functional-graph cycle detection |
| Budget | Hard cap of 15 CPU-minutes |
| Training | None |

Use map crops defined before examining policy disagreements if runtime requires smaller environments.

### Exact kill thresholds

Kill the general anomaly if:

- Uniform-start execution failure at an intermediate reliability level exceeds the 10%-reliability failure by less than **15 percentage points**.
- Fewer than **40% of independent maps** exhibit a statistically discernible non-monotonic region.
- Matched-distortion update arrangement changes failure by fewer than **20 percentage points**.
- The effect exists exclusively in mazes or deliberately selected corridor starts.
- A one-step reversal detector reduces the excess failure to below **5 percentage points** without material additional communication or travel cost.

Require map-level bootstrap confidence intervals. Individual simulated trajectories do not count as independent datasets.

## 6. Ideal public dataset and ground truth

**Primary dataset:** Moving AI Lab pathfinding benchmarks.

**Secondary validation:** Public road-network graphs such as SNAP road networks, using changes in route preferences or destination service costs.

For every instance, both clean endpoint policies must terminate successfully.

Ground-truth metrics:

- Arrival at any operational destination.
- Arrival at the newly preferred destination.
- Reachable nonterminal cycle probability.
- Excess travel distance relative to the new optimal route.
- Deadline violation probability.
- Fraction of locally incorrect instructions.

A useful joint utility function is

\[
U=
\Pr(\text{preferred arrival})
-\lambda\Pr(\text{loop})
-\mu\mathbb E[\text{excess travel}].
\]

Report the complete trade-off over \(\lambda,\mu\). Otherwise, permanently retaining the old policy becomes a misleadingly strong solution.

The independent unit is the **map**.

## 7. Self-hostile kill check

| Hostile baseline | Required comparison |
|---|---|
| zstd/lzma + optimal RS | Compress complete policy maps, changed tiles, and coordinate-sorted deltas. Optimize RS across available packet allocations. |
| Stronger RS | Evaluate the actual post-decoding reliability distribution, including highly reliable regimes above 99%. |
| Direct answer | Transmit the final route to the traveler whenever the architecture permits personal navigation messages. |
| Destination-ID bypass | Preinstall both policies and broadcast a single activation bit. |
| Edit-log bypass | Send exact changed directions and version numbers to each location. |
| Binary sketch + checksum | Detect stale policy versions using checksums, version bits, or bitmap reconciliation. |
| Full restart | Install a complete consistent policy before allowing activation. Charge synchronization delay and unavailable receivers explicitly. |
| Exact Bayes | Optimize activation decisions with the true delivery probabilities and known map topology on small instances. |
| Strongest competitor | Version-tagged forwarding, coordinated activation, acknowledgment-based rollout, and loop-aware local navigation. |

### The particularly dangerous bypass

A version tag carried by the moving agent can completely eliminate mixed-policy loops when both instruction versions are already installed.

This must be tested first.

The scientifically defensible setting is a distributed system with independently updated local receivers and a genuine limit on coordination or onboard route storage. Examples include autonomous local sign controllers or independently hosted game-world navigation regions.

If inexpensive agent-carried state solves the problem, abandon the broader communication claim.

**Potential paper thesis:** Maximizing local semantic reconstruction accuracy can systematically destroy global executability during distributed policy updates.

---

# Proposal 3 — Make Both Microphones Fail Together

**Modality:** Distributed speech communication, microphone synchronization, acoustic event correspondence.

**Research priority:** Cleanest experimentally isolated counterexample to independent diversity. Strong analytical ceiling, with a deliberately aggressive bypass test.

## 1. Common intuition being refuted

Two independent microphones observe the same acoustic event and communicate with a fusion receiver.

The usual intuition favors independent transmission failures. If one microphone fails, the other remains available.

That intuition assumes that receiving one observation retains substantial task information.

For correspondence-dependent tasks, a single observation may contain essentially none.

## 2. Counterexample and predicted anomaly

The receiver must determine whether two microphone captures are synchronized within a specified tolerance.

For each event, independently assign each microphone one of two capture offsets:

\[
a,b\in\{0,\Delta\}.
\]

Set \(\Delta=40\) ms and define the target:

\[
Y=\mathbf{1}[a=b].
\]

The physical input consists of real multichannel speech recordings. Only the capture-window timing is manipulated.

The receiver must infer the relative alignment using the transmitted acoustic content.

Because the offsets are independent and balanced, either individual microphone observation is statistically independent of \(Y\).

Now compare three systems. Each microphone delivers exactly half of its event packets.

| System | Both received | Exactly one received | Neither received |
|---|---:|---:|---:|
| Complementary outages | 0% | 100% | 0% |
| Independent outages | 25% | 50% | 25% |
| Correlated outages | 50% | 0% | 50% |

All systems deliver exactly one microphone packet per event on average.

Suppose synchronization accuracy with both microphones is 95%.

Then

\[
A=0.5+P(\text{both received})(0.95-0.5).
\]

| System | Expected synchronization accuracy |
|---|---:|
| Complementary outages | 50.0% |
| Independent outages | 61.25% |
| Correlated outages | 72.5% |

**A system that loses all observations on half the events can outperform a system that successfully receives audio on every event by 22.5 percentage points.**

The more ambitious empirical question is whether this advantage survives partial packet loss, low-rate distributed sketches, and optimized channel coding.

## 3. Competing explanations

### H1 — Intrinsic cross-stream complementarity

Task information resides in the relationship between the observations.

Marginal audio fidelity and individual reception probability are insufficient predictors of utility. Jointly recoverable acoustic evidence is the relevant quantity.

### H2 — An avoidable weakness of waveform fusion

The anomaly arises because the receiver uses conventional waveform cross-correlation.

An efficient acoustic fingerprint, compressed timing feature, or redundant temporal sketch could recover the correspondence information even when conventional audio packets do not overlap.

## 4. Decisive single-variable causal intervention

**Manipulated variable:** Correlation between the two microphones' delivery masks.

Construct the same compressed audio packets once. Reuse them in every experimental arm.

For each speaker, partition the evaluation events into balanced groups of four.

| Event | Complementary | Independent-balanced | Correlated |
|---|---|---|---|
| 1 | A only | Both | Both |
| 2 | B only | A only | Both |
| 3 | A only | B only | Neither |
| 4 | B only | Neither | Neither |

Randomize the assignment of event identities to rows independently of audio content and synchronization labels.

Every condition has:

- Identical source waveforms.
- Identical transmitted packets.
- Identical delivered bytes per microphone.
- Identical total delivered bytes per four-event group.
- Identical evaluation events.
- Identical receiver computational allowance.

Use fixed-size padded payloads and execute the same fusion pipeline on missing-input placeholders to equalize computation.

### Negative controls

**Unary task control:** Predict a property available from either microphone, such as speaker identity within a fixed enrollment set. Complementary delivery should become advantageous.

**Permutation control:** Randomly mismatch microphone B with another speech event while preserving delivery masks. The synchronization advantage should disappear.

**Metadata control:** Remove source filenames, absolute timestamps, packet arrival-time cues, and offset-dependent packet lengths. Otherwise, the experiment measures metadata leakage.

## 5. Cheapest decisive falsifier

| Component | Specification |
|---|---|
| Dataset | VCTK paired microphone recordings |
| Independent units | 48 speakers with usable paired recordings |
| Events | 24 balanced speech windows per speaker |
| Window length | 320 ms |
| Audio | 16 kHz, mono per channel |
| Capture offsets | 0 or 40 ms |
| Compression | Opus at 12, 24 and 48 kbps per microphone |
| Receiver | GCC-PHAT, normalized cross-correlation, and binary spectral fingerprints |
| Training | None |
| Budget | Hard cap of 15 CPU-minutes |

Use an independent calibration portion to estimate any fixed recording-channel offset. Do not calibrate against the evaluation labels.

### Exact kill thresholds

Kill the elementary physical-audio anomaly if:

- Clean paired synchronization accuracy is below **85%**.
- Correlated delivery beats complementary delivery by less than **15 percentage points**.
- Correlated delivery beats independent delivery by less than **7 percentage points**.
- Any single-microphone classifier exceeds **55%** balanced accuracy.
- The lower speaker-bootstrap confidence bound for the correlated-versus-complementary gain falls below **10 percentage points**.

Kill the broader communication contribution if:

- A practical distributed sketch below **32 bytes per microphone per event** reduces the optimized scheduling advantage below **3 percentage points** under partial-loss conditions.
- Optimized conventional protection closes more than **90% of the empirical gain**.
- The effect disappears outside complete event-level outages.

The final criterion distinguishes an elementary missing-observation counterexample from a potentially useful coding result.

## 6. Ideal public dataset and ground truth

**Primary dataset:** VCTK paired microphone speech recordings.

**Secondary dataset:** AMI Meeting Corpus multichannel recordings for reverberation, overlapping speakers, and realistic microphone separation.

**Further validation:** Real multichannel speech recordings from CHiME or LOCATA for physically meaningful synchronization and localization experiments.

Ground truth is the deliberately introduced relative capture offset:

\[
\delta=a-b\in\{-40,0,40\}\text{ ms}.
\]

Evaluate:

- Balanced synchronization classification accuracy.
- Absolute relative-delay estimation error.
- Percentage within 2 ms of the calibrated reference.
- Jointly recoverable speech duration.
- Audio quality and bitrate separately for each microphone.
- Accuracy per transmitted byte.

Use **speaker-level** independence for VCTK and **meeting-level** independence for AMI.

## 7. Self-hostile kill check

| Hostile baseline | Required comparison |
|---|---|
| Opus + optimal RS | Sweep codec bitrate, packet duration, RS allocation, and interleaving depth under a common deadline. |
| Lossless compression | Compare FLAC or compressed PCM wherever the wire budget permits. |
| Stronger RS | Include unequal protection across microphones and cross-time redundancy. |
| Direct answer | Permit centralized synchronization estimation whenever an encoder legitimately observes both channels. |
| Timestamp bypass | Send exact capture timestamps when synchronized source clocks genuinely exist. |
| User-ID bypass | Transmit speaker and session identifiers, then verify that these do not reveal relative capture alignment. |
| Binary sketch + checksum | Evaluate sign-projected spectra, temporal energy hashes, acoustic landmarks, and checksummed timing fingerprints. |
| Full restart | Permit buffered retransmission and exact correlation whenever the latency budget allows it. |
| Exact Bayes | Exploit the exact single-observation independence result and compare paired performance to an oracle using the known offset prior. |

### Required second-stage stress test

Full-event outages automatically defeat every code confined to the missing event. That observation alone cannot justify a sophisticated semantic communication method.

Repeat the experiment with each event divided into 16 independently addressable packets. Vary cross-microphone erasure correlation while maintaining identical marginal erasure counts.

Allow:

- Systematic and nonsystematic RS.
- Unequal protection.
- Streaming parity.
- Low-rate redundant timing sketches.
- Previously buffered observations.
- Joint optimization of source bitrate and coding rate.

The publishable anomaly requires a residual advantage under these stronger conditions.

**Potential paper thesis:** For distributed semantic tasks carried by cross-stream relationships, deliberately correlated delivery can outperform conventional diversity-oriented communication.

---

# Cross-Proposal Evaluation Protocol

## A. Common wire-budget accounting

For every proposal, count

\[
B_{\mathrm{total}}=
B_{\mathrm{source}}+
B_{\mathrm{parity}}+
B_{\mathrm{metadata}}+
B_{\mathrm{feedback}}+
B_{\mathrm{retransmission}}.
\]

Include version identifiers, repair locations, checksums, synchronization messages, codebook updates, and any receiver-coordination traffic.

Charge preinstalled side information separately and report its amortization horizon.

## B. Conventional coding must be optimized

For each feasible packetization and source representation, determine the best conventional baseline under the same deadline and communication budget.

\[
(n^\star,k^\star,r^\star)
=
\underset{n,k,r}{\arg\max}\;
\mathbb E[U]
\quad
\text{subject to }
B\leq B_0,\ T\leq T_0.
\]

Optimize directly for downstream utility, including asymmetric allocations where applicable.

A comparison against one arbitrarily chosen RS rate is insufficient.

## C. Statistical discipline

- Freeze example selection before observing intervention outcomes.
- Use paired comparisons on identical channel traces and evaluation populations.
- Bootstrap independent repositories, maps, or speakers.
- Report unconditional results alongside results conditioned on actual corruption.
- Include unsuccessful repairs and negative recovery values.
- Separate analytically guaranteed effects from empirical generalization claims.
- Treat incomplete time-capped pilots as inconclusive.

# Final Recommendation

| Criterion | Unchanged-token repair | Navigation disaster | Correlated microphones |
|---|---|---|---|
| Three-minute explainability | High | Exceptional | Exceptional |
| Potential source-model novelty | Exceptional | Moderate | High |
| Analytical clarity | Moderate | Exceptional | Exceptional |
| Zero-training accessibility | High | Exceptional | Exceptional |
| Resistance to direct-answer bypass | High | Medium–Low | Medium–High |
| Resistance to optimal conventional coding | High for late revisions | Uncertain | Uncertain |
| Risk of rediscovering a known engineering effect | Medium | High | Medium–High |
| Recommended priority | **1** | **2** | **3** |

**Start with Proposal 1.** Its strongest feature is that the anomaly can survive perfect communication of the correction itself. A sender could supply an exact edit log, exact mismatch location, and lossless replacement while the receiver still repairs the wrong computational state.

Proposal 2 supplies the strongest visual and mathematical counterexample. Proposal 3 supplies the cleanest controlled demonstration that individual stream reliability can be a misleading optimization target. Both require aggressive testing against their inexpensive coordination and sketch-based bypasses before further investment.