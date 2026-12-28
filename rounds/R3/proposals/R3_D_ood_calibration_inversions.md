# Round 3-D — Three counterintuitive research questions

The strongest opportunities are cases where the anomaly survives **Bayes-optimal decoding, perfect calibration, and explicitly matched communication budgets**. Such cases expose a scientific problem beyond improving a particular neural architecture.

| Question | Intuition overturned | Underlying mechanism | Primary modality |
|---|---|---|---|
| **Q1** | Noise-robust representations should improve reliability | Optimal redundancy destroys evidence of distribution shift | Spoken intents + structured context |
| **Q2** | Better channels and better-calibrated predictions imply safer automation | Channel adaptation changes which distinctions the encoder preserves | Tool-use actions |
| **Q3** | Better semantic reconstruction implies better transaction recovery | Packet placement changes the dependence between semantic errors | Structured transactions and forms |

**Research status:** All three are proposed research hypotheses with constructed mathematical witnesses. I evaluated the finite numerical examples by enumeration or direct probability calculations. They are neither empirical findings nor verified novelty claims.

---

# Q1. Can optimal noise-robust training make unknown intents statistically undetectable?

**Three-minute pitch:** A user speaks one request while their selected interface context suggests another. Normally, these two signals agree. Their disagreement is valuable evidence that the request may be outside the supported workflow. A noise-robust encoder learns that the two signals are usually redundant and spends both transmission bits protecting the more important one. It becomes better at its training task while eliminating the receiver's ability to recognize unsupported requests.

The scientific question is whether there exists a **channel-dependent transition from preserving semantic distinctions to destroying the evidence needed for open-set recognition**.

## 1. Common intuition overturned and exact anomaly

The conventional expectation is that robust training improves the reliability of downstream intent recognition, including rejection of unfamiliar requests.

The proposed anomaly is stronger than ordinary OOD degradation:

- The noisy-channel-optimal encoder achieves lower in-distribution proper scoring loss.
- Both semantic attributes receive positive weight during training.
- The optimal representation becomes statistically identical under the ID and OOD populations.
- Even an oracle OOD detector operating on the complete received message becomes powerless.

The important mechanism is **irreversible information removal at the source**. A more sophisticated uncertainty estimator cannot recover the missing evidence.

## 2. Observability and decision contract

| Component | Contract |
|---|---|
| Source observation | Spoken request and associated interface context |
| L1 constraint | Exactly two transmitted binary symbols in the witness |
| Channel | Independent binary symmetric channel, crossover probability \(p\) |
| Transmitter knowledge | Current channel reliability before encoding, without access to the realized bit errors or OOD label |
| Receiver observation | Both received bits, channel state, and trained model |
| L2 decision | Allocate the second bit to contextual evidence or redundancy |
| Operational decision | Execute a supported intent or route the request to clarification |
| Wrong-decision cost | Executing an unsupported request costs 10 units, clarification costs 1 |

The receiver has no independent copy of the original audio or context.

## 3. Minimal mathematical witness

### Construction

Let \(A\) denote the primary intent and \(B\) its contextual corroboration. Both are binary.

In-distribution:

\[
A\sim\operatorname{Bernoulli}(1/2),\qquad
B=A\oplus N,\quad N\sim\operatorname{Bernoulli}(0.1).
\]

Out-of-distribution:

\[
A\sim\operatorname{Bernoulli}(1/2),\qquad
B=A\oplus N',\quad N'\sim\operatorname{Bernoulli}(0.9).
\]

Each individual attribute has exactly the same marginal distribution in both populations. Only their relationship changes.

Consider two encoders:

\[
f_{\mathrm{direct}}(A,B)=(A,B),
\]

\[
f_{\mathrm{repeat}}(A,B)=(A,A).
\]

Let \(R\) be the received two-bit word. Train using the weighted logarithmic loss whose Bayes risk is

\[
J_p(f)=H(A\mid R)+0.3H(B\mid A,R).
\]

This is a strictly proper joint prediction objective, since it scores both factors of the joint predictive distribution with positive weights.

### Exact finite optimization

There are only \(4^4=256\) deterministic two-bit encoders. Their Bayes risks can be evaluated by enumerating the four source states and four received words.

| Channel crossover \(p\) | Direct encoding loss | Repetition loss | Global optimum |
|---|---:|---:|---|
| 0.05 | 0.25073 | 0.25808 or higher* | Direct encoding |
| 0.15 | 0.57948 | **0.54127** | Repetition |

*At \(p=0.05\), 0.25808 is the best loss outside the optimal direct-encoding family. Repetition itself has a larger loss.*

Losses are in bits. At \(p=0.15\), every globally optimal deterministic encoder is equivalent to protecting \(A\) with two antipodal codewords.

### What happens to OOD detection?

Under repetition,

\[
P_{\rm ID}(R)=P_{\rm OOD}(R),
\]

because both populations have the same distribution of \(A\).

Consequently,

\[
\operatorname{TV}(P_{\rm ID},P_{\rm OOD})=0,
\qquad
\mathrm{AUROC}^{*}=0.5.
\]

Under direct coding, examine the received disagreement

\[
D=R_1\oplus R_2.
\]

At \(p=0.15\), the probability that the channel changes the disagreement indicator is

\[
e=2p(1-p)=0.255.
\]

Therefore,

\[
P_{\rm ID}(D=1)=0.304,
\qquad
P_{\rm OOD}(D=1)=0.696.
\]

The optimal equal-prior OOD classification error is 0.304, compared with 0.5 under repetition.

**The proper training loss improves while optimal OOD detection collapses completely.**

The same encoder transition occurs in this construction under a weighted sum of the two marginal Brier losses, providing a useful robustness check.

## 4. Competing explanations and discriminating intervention

**H1 — Source information destruction.**  
Noise-robust optimization removes cross-modal disagreement because its ID predictive value is small relative to the benefit of redundancy.

**H2 — Detector or decoder inadequacy.**  
The representation retains disagreement information, but conventional confidence scores and neural OOD detectors fail to extract it.

**Discriminating intervention**

Train otherwise identical systems with increasing channel augmentation. At each checkpoint, measure OOD predictability from:

1. Original source features.
2. The transmitted codeword before channel corruption.
3. The complete received message.
4. The reconstructed semantic representation.

Then replace one redundancy bit with a learned consistency indicator at exactly the same total rate.

H1 predicts a collapse already at stage 2. H2 predicts recoverable discrimination from the transmitted or received code.

A particularly revealing experiment would impose an explicit lower bound on recoverability of the consistency variable and measure its ID scoring cost.

## 5. Cheapest falsification probe and lethal baselines

**Cheapest probe:** Start with frozen text embeddings and categorical interface context. Train a two- to eight-bit discrete bottleneck on matched and legitimately mismatched intent-context pairs. Construct unsupported pairs by changing dependence while preserving intent and context frequencies.

No speech model training is initially required.

**Lethal baselines**

- Temperature scaling and channel-conditioned temperature scaling.
- Isotonic regression and flexible post-hoc calibration.
- Mahalanobis and energy-based OOD detection.
- A supervised oracle discriminator on the entire transmitted and received code.
- Equal-bit direct intent/context coding with optimized FEC and unequal error protection.
- Explicit consistency-bit coding.
- Joint log loss, marginal Brier loss, and OOD posterior log loss.

**Kill criteria**

- Kill the information-destruction explanation if the pre-channel code remains strongly OOD-discriminative and a competent post-hoc detector restores performance.
- Kill the proposed architectural contribution if direct coding plus FEC preserves the same OOD detection at equivalent ID loss and rate.
- Kill the broader research direction if the effect disappears once unsupported examples are defined independently of synthetic pair swapping.

## 6. Ideal dataset, statistical unit and metrics

**Ideal dataset:** A spoken assistant corpus paired with structured application state, containing ordinary commands, legitimate corrections, unsupported cross-domain combinations, and genuinely unknown intents.

A useful starting point would be an extended CLINC150-style intent benchmark with separately collected speech and interface context.

**Independent statistical unit:** A user-session or independently generated underlying request. Hold out speakers, paraphrase families and unsupported intent families. Multiple channel realizations are repeated measurements.

**Primary metrics**

- ID joint negative log-likelihood.
- OOD Bayes-error estimate and AUROC.
- False execution rate at fixed clarification rate.
- Expected operational cost.
- Conditional recoverability of cross-modal disagreement.

**1–2 year research opportunity:** Characterize which semantic relationships disappear first under robust source coding, then develop channel-adaptive representations that preserve evidence relevant to unknown-intent detection.

---

# Q2. Can a cleaner channel make a perfectly calibrated autonomous agent more dangerous?

**Three-minute pitch:** An agent has one bit to communicate whether a proposed tool action is safe. On a bad channel, it uses the bit to identify the safest actions. On a good channel, it discovers that identifying a small population of extremely unsafe actions yields better overall probability predictions. That change makes the remaining cases harder to distinguish. The agent's probability estimates improve globally, yet its approved actions become more dangerous.

The scientific question is whether **channel-adaptive source optimization can invert selective risk even at fixed coverage and perfect calibration**.

## 1. Common intuition overturned and exact anomaly

A natural expectation is that improving channel quality, predictive log loss and calibration should reduce the failure rate among accepted decisions.

The proposed anomaly satisfies all of the following simultaneously:

- Lower channel error probability.
- Lower optimal predictive log loss.
- Lower optimal Brier loss.
- Exact Bayesian calibration.
- Higher probability of a wrong execution at identical approval coverage.

This is particularly interesting because a frozen encoder with an improved channel cannot exhibit the same optimal fixed-coverage degradation. The encoder adaptation is essential.

## 2. Observability and decision contract

| Component | Contract |
|---|---|
| Source observation | Local evidence about a proposed tool call, including argument consistency and authorization context |
| Hidden outcome | \(Y=1\) if execution is correct and permitted |
| L1 constraint | Exactly one transmitted bit |
| Channel | Binary symmetric channel with known crossover \(p\) |
| L2 decision | Choose which source states the one-bit encoder separates, conditioned on channel quality |
| Receiver observation | Received bit and channel state |
| Receiver decision | Execute or defer |
| Cost | Incorrect execution costs 1, deferral costs 0.05, correct execution costs 0 |

The source observes evidence about the outcome. It cannot observe the future execution outcome itself.

## 3. Minimal mathematical witness

### Construction

Suppose the source recognizes three evidence categories.

| Evidence category \(X\) | Population probability | \(P(Y=1\mid X)\) |
|---|---:|---:|
| Clearly unsafe \(U\) | 0.02 | 0 |
| Ambiguous \(M\) | 0.48 | 0.90 |
| Clearly safe \(S\) | 0.50 | 1 |

The overall probability of a correct execution is 0.932.

There are three nontrivial deterministic binary partitions, up to complementation. Consider:

\[
f_S(X)=\mathbf 1\{X=S\},
\]

\[
f_U(X)=\mathbf 1\{X=U\}.
\]

The first identifies clearly safe cases. The second identifies clearly unsafe cases.

For any encoder, the receiver outputs the exact posterior

\[
q_r=P(Y=1\mid R=r).
\]

Its Bayes-optimal log and Brier losses are

\[
L_{\log}=\sum_r P(r)h(q_r),
\]

\[
L_{\mathrm{Brier}}=\sum_rP(r)q_r(1-q_r),
\]

where \(h\) is binary entropy in nats.

### Enumerating the possible encoders

| Channel | Optimal encoder under both scores | Log loss ↓ | Brier loss ↓ |
|---|---|---:|---:|
| Noisier, \(p=0.10\) | Identify \(S\) | 0.22182 | 0.06042 |
| Cleaner, \(p=0.001\) | Identify \(U\) | **0.19527** | **0.04651** |

Both optimized predictive scores improve.

### Selective execution at exactly 50% coverage

Under the noisier channel, the highest-confidence received group has mass 0.5 and correctness probability

\[
P(Y=1\mid R=1)=0.9864.
\]

Thus the selective error is

\[
\mathcal R_{0.5}^{\rm noisy}=1.36\%.
\]

Under the cleaner channel, the highest-confidence group consists of the cases whose received bit suggests they are not clearly unsafe. Its mass is 0.97904, and its correctness probability is

\[
P(Y=1\mid R=0)
=\frac{0.932(0.999)}{0.97904}
\approx0.951001.
\]

Randomly accepting the required fraction of this tied group gives exactly 50% coverage and

\[
\mathcal R_{0.5}^{\rm clean}\approx4.90\%.
\]

**The channel becomes 100 times less error-prone, yet selective failure increases by approximately 3.6 times.**

### The inversion also survives cost-sensitive optimal decisions

With deferral cost 0.05, the receiver executes whenever \(q_r\geq0.95\).

| Channel | Execution coverage | Expected operational cost ↓ |
|---|---:|---:|
| Noisier | 50.0% | **0.03180** |
| Cleaner | 97.904% | 0.04902 |

Each receiver is behaving optimally given its received information.

### Essential theoretical control

Freeze the noisier-channel encoder \(f_S\) and improve the channel to \(p=0.001\).

The fixed-coverage error then becomes

\[
0.0136\%.
\]

Thus the reversal is attributable to a change in source representation.

The broader theoretical principle is that the cleaner physical channel is more informative for a fixed encoder. After independently optimizing the encoders, the two end-to-end statistical experiments need no longer be ordered by informativeness.

## 4. Competing explanations and discriminating intervention

**H1 — Channel-dependent changes in the source partition.**  
Global scoring-rule optimization redirects scarce representation capacity toward a rare, highly informative population. It sacrifices distinctions within the population most relevant to execution.

**H2 — Channel-conditional miscalibration or changing coverage.**  
The apparent inversion results from confidence drift, an inappropriate threshold or a different mix of accepted examples.

**Discriminating intervention**

Perform a fully crossed experiment.

| Encoder | Noisier channel | Cleaner channel |
|---|---|---|
| Trained for noisy channel | Evaluate | Evaluate |
| Trained for clean channel | Evaluate | Evaluate |

For every cell, independently fit the best available receiver posterior and evaluate at identical approval coverage.

Then compare with a source encoder optimized directly for execution cost.

H1 predicts that the adverse effect follows the encoder switch. H2 predicts that recalibration or coverage matching removes it.

## 5. Cheapest falsification probe and lethal baselines

**Cheapest probe:** Use a frozen tool-calling model and a sandbox of executable structured actions. Generate source evidence categories from argument validity, ambiguous entity references, missing permissions, stale identifiers and conflicting user instructions.

Train small discrete encoders with budgets of one, two, four and eight bits over a channel-quality sweep.

**Lethal baselines**

- Global and channel-specific temperature scaling.
- Isotonic, beta and flexible post-hoc calibration.
- Mahalanobis and energy-based rejection for unusual action states.
- Exact empirical posterior lookup for small codebooks.
- Equal-bit quantized success-probability coding plus FEC.
- Equal-bit direct coding of the execution recommendation plus FEC.
- Frozen-encoder transfer across channel states.
- Direct selective-risk and expected-cost optimization.
- Log loss and Brier loss evaluated alongside operational risk.

**Kill criteria**

- Kill H1 if fixed-coverage inversion disappears under accurate posterior estimation.
- Kill the channel-adaptation explanation if freezing the encoder produces an equally large inversion under Bayes-optimal receiver decisions.
- Kill the practical research direction if modest additional bit budgets or direct quantized-risk coding eliminate the effect throughout realistic operating conditions.

## 6. Ideal dataset, statistical unit and metrics

**Ideal dataset:** Executable tool-use workflows with objectively verifiable outcomes. Examples include calendar modifications, record updates, simulated purchases and document routing.

The dataset should include abundant valid actions, ambiguous requests, and a small but meaningful population of deterministically invalid actions.

The ideal benchmark records source evidence available before transmission and actual sandbox outcomes afterward.

**Independent statistical unit:** An independently sampled user goal and its initial environment state. All paraphrases, retries, candidate actions and channel draws belonging to that goal remain grouped.

**Primary metrics**

- Selective error at predetermined coverages, particularly 10%, 25% and 50%.
- Expected execution-plus-deferral cost.
- Failure rate among predictions above 95% and 99% confidence.
- Log loss, Brier loss and conditional calibration.
- Change in the source partition across channel qualities.
- Regret relative to a cost-optimal encoder.

**1–2 year research opportunity:** Develop conditions under which channel-adaptive representations preserve the ordering of decision-relevant information, and quantify the price of enforcing monotonic selective safety.

**This is my strongest recommendation for the round.** The fixed-coverage witness eliminates several common explanations in advance and creates a clean theoretical question about when optimizing a proper score preserves downstream decision quality.

---

# Q3. Can the best semantic reconstruction policy systematically recover fewer complete transactions?

**Three-minute pitch:** Two transactions each contain a pair of related fields. A communication system can keep each transaction together or distribute its fields across packets. Spreading fields improves average reconstruction because every transaction receives some information. Yet a transaction must be entirely correct to execute. Under some channel conditions, concentrating information into fewer complete transactions is preferable. Surprisingly, increasing residual noise reverses that preference.

The scientific question is whether **semantic evaluation systematically misranks communication policies because it ignores how errors co-occur within operational decisions**.

## 1. Common intuition overturned and exact anomaly

The standard expectation is that a communication policy with better field reconstruction and better joint probabilistic prediction should recover more usable records.

The proposed anomaly is that:

- One policy has strictly better average field accuracy.
- The same policy has strictly better joint record log loss.
- The alternative policy produces more completely correct transactions.
- The optimal operational policy changes with channel quality, while the predictive metrics retain their original ranking.

This exposes a limitation even in a strictly proper joint scoring rule when it is used to choose a communication policy for a particular downstream loss.

## 2. Observability and decision contract

Each source record contains two binary fields, \(A_i,B_i\). A batch contains two independently sampled records.

| Component | Contract |
|---|---|
| Source observation | Both complete records |
| L1 constraint | Four bits in two packets of two bits each |
| Channel | Exactly one packet survives, chosen uniformly, with independent residual crossover \(p\) on surviving bits |
| Transmitter observation | Residual noise level before packet construction |
| L2 decision | Keep records together or distribute their fields |
| Receiver observation | Surviving packet, packet identity and channel state |
| Operational action | Recover one complete assignment per record |
| Wrong-decision cost | One unit per incorrectly recovered record, regardless of the number of incorrect fields |

Exactly one surviving packet is a deliberately minimal block-erasure model. The empirical extension should include random survival counts and correlated erasures.

The two layouts are

\[
\begin{aligned}
\text{Bundle: }&
[A_1,B_1]\quad[A_2,B_2],\\
\text{Split: }&
[A_1,A_2]\quad[B_1,B_2].
\end{aligned}
\]

They have identical bit budgets, packet counts and channel exposure.

## 3. Minimal mathematical witness

### Construction

Within each record,

\[
A\sim\operatorname{Bernoulli}(1/2),
\qquad
B=A\oplus N,\quad N\sim\operatorname{Bernoulli}(0.4).
\]

The joint record probabilities are

\[
P(00,01,10,11)=(0.3,0.2,0.2,0.3).
\]

Let \(u=1-p\).

### Metric A — Expected field accuracy

For bundling, half the records receive both fields and half receive neither.

For the noise levels considered,

\[
S_{\rm bundle}=\frac12u+\frac14.
\]

For splitting, one field is observed with accuracy \(u\). The other is inferred through the field correlation, with accuracy \(0.4+0.2u\).

Therefore,

\[
S_{\rm split}=0.2+0.6u.
\]

The difference is

\[
S_{\rm split}-S_{\rm bundle}
=0.1u-0.05>0
\]

for \(p<0.5\).

Field reconstruction always prefers splitting in this regime.

### Metric B — Proper joint logarithmic score

Let \(X=(A,B)\), and let \(Z_A,Z_B\) be noisy observations of the two fields.

The expected joint log-loss advantage of splitting is

\[
\begin{aligned}
L_{\rm bundle}-L_{\rm split}
&=\frac12\left[H(X)+H(X\mid Z_A,Z_B)\right]\\
&\quad-H(X\mid Z_A)\\
&=\frac12 I(Z_A;Z_B)>0.
\end{aligned}
\]

The last equality follows from symmetry and conditionally independent channel noise.

Thus the joint probabilistic score also prefers splitting.

### Operational metric — Entire record correct

Under splitting, the receiver must correctly recover the observed field and infer its partner.

The MAP record success probability is

\[
T_{\rm split}=0.6u.
\]

Under bundling, a fully erased record has maximum prior probability 0.3. A surviving record is recovered correctly with probability \(u^2\) in the channel range examined.

Hence

\[
T_{\rm bundle}=\frac12u^2+0.15.
\]

The operational ranking flips when

\[
0.6u=\frac12u^2+0.15.
\]

The relevant crossing is

\[
p^*\approx0.155.
\]

### Numerical witness

| Channel | Metric | Bundle | Split | Preferred |
|---|---|---:|---:|---|
| \(p=0.05\) | Field accuracy ↑ | 72.5% | **77.0%** | Split |
| | Joint log loss, bits ↓ | 1.2669 | **1.2573** | Split |
| | Complete-record accuracy ↑ | **60.125%** | 57.0% | Bundle |
| \(p=0.25\) | Field accuracy ↑ | 62.5% | **65.0%** | Split |
| | Joint log loss, bits ↓ | 1.7831 | **1.7822** | Split |
| | Complete-record accuracy ↑ | 43.125% | **45.0%** | Split |

**The metrics recommend the same policy across both channels. The operationally optimal policy switches.**

An additional useful result is that joint Brier loss prefers bundling at both illustrated channel states. It therefore misses the operational reversal from the opposite direction.

This creates a richer research problem than simply replacing semantic similarity with a proper scoring rule.

## 4. Competing explanations and discriminating intervention

**H1 — Dependence between field errors drives the reversal.**  
Bundling concentrates successful recovery and failures within records. Splitting distributes partial information across records. The operational value of these patterns depends on the channel.

**H2 — The effect comes from a poorly chosen semantic metric or inadequate structured decoder.**  
A joint predictive model with accurate uncertainty should resolve the ranking disagreement.

**Discriminating intervention**

Hold the following quantities fixed wherever possible:

- Marginal field distributions.
- Total transmitted bits.
- Individual field error rates.
- Channel error traces.

Then manipulate field-to-packet assignment and within-record error dependence.

A particularly strong experiment uses artificial couplings of the same marginal field errors. For two fields with error probabilities \(e_1,e_2\),

\[
P(\text{entire record correct})
=1-e_1-e_2+P(E_1\cap E_2).
\]

Even when both marginal errors are fixed, changing their overlap changes operational success.

Repeat with an exact joint decoder and with the field dependence removed. H1 predicts that the ranking disagreement changes systematically with the source dependence and the error coupling.

## 5. Cheapest falsification probe and lethal baselines

**Cheapest probe:** Generate categorical forms containing two to eight correlated fields. Use exact Bayesian decoding for small alphabets and compare all packet layouts under identical simulated channel traces.

Later replace the synthetic fields with real structured tool arguments.

**Lethal baselines**

- Temperature scaling of field and joint-record logits.
- Post-hoc calibration of complete-record correctness.
- Mahalanobis and energy-based OOD detection for anomalous field combinations.
- Equal-bit direct serialization plus FEC.
- Standard interleaving, record-wise repetition and unequal error protection.
- Exact joint Bayesian decoding and direct record-MAP optimization.
- Fieldwise and joint log loss and Brier loss.
- Token similarity, embedding similarity and field-weighted semantic similarity.
- A channel-adaptive layout selected directly by expected complete-record success.

**Kill criteria**

- Kill H1 if manipulating field-error dependence at matched marginal quality fails to affect complete-record recovery as predicted.
- Kill the evaluation contribution if one simple existing metric reliably predicts the operational crossover across held-out schemas, dependencies and channels.
- Kill the learned packet-allocation contribution if conventional equal-bit coding and interleaving match its operational performance across the tested conditions.
- Deprioritize the broader problem if the reversal only occurs under the exactly-one-surviving-packet construction and disappears under realistic erasure distributions.

## 6. Ideal dataset, statistical unit and metrics

**Ideal dataset:** Structured transactional records in which every required field has a verifiable meaning and joint correctness determines whether the transaction is usable.

Examples include:

- Calendar events with recipient, date, time and timezone.
- Purchase orders with product, quantity and destination.
- Database updates with entity identifier, field and replacement value.
- Tool calls with mutually constrained categorical arguments.

A particularly useful dataset would contain records with similar marginal field predictability but substantially different dependency structures.

**Independent statistical unit:** The independently sampled transaction batch sharing a channel realization. Records within a batch should be clustered for uncertainty estimation, since their packet losses are coupled.

**Primary metrics**

- Complete-record success probability.
- Executable transaction rate per transmitted bit.
- Fieldwise and joint proper scoring losses.
- Within-record error covariance.
- Frequency of metric-policy ranking reversals.
- Operational regret from selecting a policy using each candidate metric.

**1–2 year research opportunity:** Develop an evaluation theory connecting semantic error dependence, source structure and operational utility, followed by channel-adaptive packetization that optimizes the probability of recovering usable semantic objects.

---

# Comparative assessment

| Criterion | Q1 — OOD collapse | Q2 — Selective-risk inversion | Q3 — Evaluation reversal |
|---|---|---|---|
| Three-minute explainability | Excellent | Excellent | Excellent |
| Source-side AI depth | Very high | Very high | High |
| Channel-adaptive decision depth | High | Very high | Very high |
| Analytical accessibility | High | Very high | Very high |
| Cheapest experiment | Discrete intent encoder | Discrete action-risk encoder | Synthetic form simulation |
| Strongest scientific angle | Information sufficiency for distribution shift | Ordering of decision-relevant information | Dependence of semantic errors |
| Biggest research risk | Synthetic OOD construction | Inversion vanishes at larger rates | Conventional packetization solves most cases |
| Recommended priority | **2** | **1** | **3** |

## Final recommendation

I would prioritize **Q2**, followed by **Q1**.

Q2 has an unusually clean central question:

> **Under what conditions can improving the physical channel and optimizing a strictly proper predictive score make a perfectly calibrated autonomous system less safe at identical execution coverage?**

Its witness already rules out miscalibration, coverage mismatch and receiver suboptimality. The remaining explanation lies directly at the intersection of source representation learning and channel-adaptive communication.

Q1 is the strongest alternative for a researcher who prefers representation learning and open-set recognition. Q3 is particularly attractive for a researcher interested in evaluation methodology, structured semantics and the relationship between communication objectives and actual task success.