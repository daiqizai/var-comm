# Round 9 — Independent adversarial review

**Verdict: advance 2 of 7 candidates to DEV. Defer 2. Kill 3.**

| Rank | Candidate | Score | Verdict | Decisive reason |
|---:|---|---:|---|---|
| 1 | Blind-1 | **34/40** | **ADVANCE_DEV** | A real information-theoretic effect with an unusually clean executable experiment. Structured parity is the serious threat. |
| 2 | Blind-4 | **32/40** | **ADVANCE_DEV** | Sharp falsification opportunity. Equal guidance amplitude and equal statistical evidence behave differently. |
| 3 | Blind-2 | **28/40** | DEFER | Strong empirical prediction, but elementary additive synthesis reproduces the proposed signature. |
| 4 | Blind-5 | **26/40** | DEFER | Plausible causal mechanism, substantial benchmark and attribution problems. |
| 5 | Blind-7 | **25/40** | KILL | The claimed pathology admits an exact classical explanation and a zero-cost remedy. |
| 6 | Blind-3 | **24/40** | KILL | The miniature model establishes the value of CSI. It establishes nothing about generative ordering. |
| 7 | Blind-6 | **21/40** | KILL | A classical finite-horizon decision problem already solves the proposed miniature. |

The two advances are **mechanism investigations**, conditional on the narrowed hypotheses below. Neither receives an endorsement of its original full scientific narrative.

I independently executed the analytical audit in Python 3.12 using the standard library, including exhaustive enumeration, numerical root finding, probability calculations, Monte Carlo simulation and constructed counterexamples. I also checked the cited papers and benchmark documentation. The workspace contains no local benchmark data and is read-only. No pretrained-model experiment or held-out evaluation has been run. All empirical gates below are prospective.

---

# 1. Independent Python mathematical audit

## Blind-1 — Outcome redundancy

### Finding: the central effect is real, but substantially easier to obtain than advertised

Let the posterior probabilities of the candidate programs, conditional on received information \(r\), be \(p_i\). Let \(c_i\) denote execution outcome class, \(h_i\) the transmitted tag, and \(M=2^b\).

The optimal behavioral decoding accuracy for any fixed tagging function is

\[
A(h)=\sum_{j=0}^{M-1}
\max_c\sum_{i:c_i=c}p_i\,\mathbf 1[h_i=j].
\]

This incorporates posterior aggregation on **both** sides of the proposed comparison.

Assume independent uniform random tags for distinct syntax strings or distinct outcomes, correctly specified candidate probabilities, and deterministic execution.

Then

\[
\boxed{\mathbb E A(h_{\rm outcome})
\geq \mathbb E A(h_{\rm syntax}).}
\]

**Proof.** Hold all other outcome classes fixed. The decoding accuracy is a convex function of the vector of mass deposited by one class into the \(M\) bins. A split allocation is a convex combination of allocations placing the entire class mass into individual bins. Convexity favors the latter in expectation. Repeat for every class.

I checked the inequality by exhaustive tag enumeration on 240 randomly generated weighted candidate lists.

This is an important deflation. A positive average result against independent random syntax tags is substantially predicted by the construction.

### Exact miniature

Consider two equally likely outcome classes with \(k\) equiprobable programs each.

\[
A_{\rm outcome}=1-\frac{1}{2M}.
\]

For syntax tags, if \(X,Y\) are independent \(\operatorname{Binomial}(k,1/M)\),

\[
A_{\rm syntax}
=1-\frac{M}{2k}\mathbb E[\min(X,Y)].
\]

I evaluated this using the exact binomial survival probabilities and independently checked small cases through exhaustive enumeration.

| Tag bits | Programs per class | Outcome accuracy | Syntax accuracy | Gain |
|---:|---:|---:|---:|---:|
| 2 | 1 | 87.500% | 87.500% | 0.000 pp |
| 2 | 2 | 87.500% | 80.469% | 7.031 pp |
| 2 | 8 | 87.500% | 66.814% | 20.686 pp |
| 4 | 8 | 96.875% | 83.002% | 13.873 pp |
| 8 | 8 | 99.805% | 98.479% | 1.325 pp |
| 12 | 8 | 99.988% | 99.903% | 0.085 pp |

**The multiplicity prediction needs correction.** With two equally weighted programs per class, the 2-bit advantage is 7.031 pp. Giving each class three programs with probabilities \(0.498,0.001,0.001\) reduces the advantage to **0.074 pp**.

Raw program count is therefore an inadequate explanatory variable. Posterior mass concentration matters.

Use conditional effective multiplicity

\[
K_{\mathrm{eff}}(c)=
\frac{\left(\sum_{i:c_i=c}p_i\right)^2}
{\sum_{i:c_i=c}p_i^2}.
\]

Finally, for 15 independently tagged incorrect outcomes, the probability that at least one matches the true tag is

\[
1-(1-2^{-b})^{15}.
\]

Python gives 98.66%, 62.02%, 5.70% and 0.366% at 2, 4, 8 and 12 bits respectively. These are collision opportunities, not incorrect-execution probabilities.

**Audit verdict:** mathematical mechanism confirmed under explicit assumptions. Universal strict improvement and raw multiplicity monotonicity rejected. Safety remains unproved.

---

## Blind-2 — Negative marginal RVQ value

### Finding: the proposed sign pattern occurs with elementary additive reconstruction

Write \(r_1=z-q_1\). For squared latent reconstruction loss,

\[
V(3\mid 1)=2r_1^\top q_3-\|q_3\|^2,
\]

\[
V(3\mid 1,2)=2(r_1-q_2)^\top q_3-\|q_3\|^2.
\]

Consequently,

\[
V(3\mid1)=V(3\mid1,2)+2q_2^\top q_3.
\]

A sufficiently negative inner product already produces the desired reversal.

### Explicit nearest-neighbor RVQ counterexample

I executed this scalar example in Python:

```python
z = 0.4

def nearest(r, codebook):
    return min(codebook, key=lambda x: abs(r-x))

q1 = nearest(z, [1, 2])
q2 = nearest(z-q1, [0, -1])
q3 = nearest(z-q1-q2, [0, 0.4])

def error(x):
    return int(not (0.2 < x < 1.2))
```

The resulting codewords are \(1,-1,0.4\).

| Received stages | Additive reconstruction | Squared error | Classification error |
|---|---:|---:|---:|
| 1 | 1.0 | 0.36 | 0 |
| 1,3 | 1.4 | 1.00 | 1 |
| 1,2 | 0.0 | 0.16 | 1 |
| 1,2,3 | 0.4 | 0.00 | 0 |

Thus

\[
V_{\rm classification}(3\mid1)=-1,\qquad
V_{\rm classification}(3\mid1,2)=+1.
\]

There is no nonlinear waveform decoder in this example.

### The 10% prediction is unusually restrictive

For binary command error, I exhaustively enumerated all 16 quadruples of possible losses. Exactly one satisfies the joint prediction:

\[
(L_1,L_{13},L_{12},L_{123})=(0,1,1,0).
\]

Therefore,

\[
P(V_{3\mid1}<0,\ V_{3\mid12}>0)
\leq P(L_{12}=1).
\]

If stage-1-plus-2 accuracy exceeds 90% on the selected windows, the proposed 10% joint frequency is already severely constrained. A recognizer with near-ceiling performance creates a mathematical ceiling on the effect.

**Audit verdict:** the algebra permits negative marginal value. The sign pattern fails as evidence of nonlinear neural synthesis. The 10% frequency is an unverified empirical prediction.

---

## Blind-3 — Permuted Gaussian subchannels

### Finding: every quoted numerical error rate checks out

Assume independent Gaussian noises, independent unit Gaussian sources and equally probable profiles.

For each subchannel,

\[
\operatorname{Var}(Y_i)=\rho_i+(1-\rho_i)=1.
\]

Independence gives

\[
Y\mid A\sim Y\mid B\sim\mathcal N(0,I).
\]

Thus \(I(Y;\text{profile})=0\), under the exact stated source model.

The actual subchannel SNRs are \(\rho_i/(1-\rho_i)\), giving 99 and \(1/99\). Total capacity is

\[
C=-\tfrac12\log_2[(1-\rho_1)(1-\rho_2)]
=3.329178
\]

bits per pair of real channel uses under the specified individual input powers.

For profile A, define \(u=\sqrt{0.99}\), \(v=\sqrt{0.01}\). The posterior mean depth difference is \(uY_1-vY_2\).

For two jointly Gaussian zero-mean variables with correlation \(r\), sign disagreement is \(\arccos(r)/\pi\).

| Receiver | Correlation with true difference | Exact Python error | Dossier |
|---|---:|---:|---:|
| Correct profile | \(1/\sqrt2\) | 25.0000% | 25.00% |
| Optimal blind | \((u+v)/2\) | 31.5582% | 31.56% |
| Shuffled profile | Mixture | 35.2530% | 35.25% |
| Wrong profile | \(2uv/\sqrt2\) | **45.5061%** | **45.51%** |

The blind decision follows from

\[
P(S=1\mid y)
=\tfrac12\left[
\Phi(uy_1-vy_2)+\Phi(vy_1-uy_2)
\right].
\]

Its threshold is exactly \(y_1>y_2\). I checked this over 1,681 grid points.

An independent 300,000-draw simulation produced errors of 25.103%, 31.550% and 45.312% for correct, blind and wrong profiles.

### Fatal implication

The fixed-order receiver calculating

\[
\hat S=\operatorname{sign}(\mu_1-\mu_2)
\]

already attains Bayes risk.

There is no remaining statistical advantage available to adaptive commitment in this miniature.

**Audit verdict:** all quoted mathematics passes. The inference from CSI value to generative ordering fails.

---

## Blind-4 — Primacy-to-recency reversal

### Finding: the scalar theorem is correct. Its claimed diagnostic specificity is false.

For \(m,\kappa>0\),

\[
R(d)=m\tanh(\kappa d)-d.
\]

Then

\[
R'(0)=m\kappa-1,
\]

\[
R''(d)=-2m\kappa^2
\operatorname{sech}^2(\kappa d)\tanh(\kappa d)<0
\quad(d>0).
\]

Since \(R(d)\rightarrow-\infty\), for \(m\kappa>1\) there is exactly one positive crossing.

For \(m=2,\kappa=1\), Python gives

| \(d\) | \(R(d)\) |
|---:|---:|
| 0.5 | +0.424234 |
| 1.915008048 | approximately zero |
| 3 | −1.009890 |

I checked 36 parameter combinations spanning both sides of \(m\kappa=1\).

The restricted linear null also holds. For fixed gains, intercept and monotone calibration \(f\),

\[
D(d)=f(a+(g_1-g_2)d)-f(a-(g_1-g_2)d)
\]

cannot change sign with positive \(d\).

Three problems follow.

### Counterexample A — Heterogeneous linear receivers

Suppose 25% of examples have gain difference \(4\), while 75% have gain difference \(-0.5\). Each uses logistic calibration with zero intercept.

Then

\[
D(d)=0.25\tanh(2d)-0.75\tanh(d/4).
\]

Python produces

| \(d\) | Aggregate \(D(d)\) |
|---:|---:|
| 0.5 | +0.097134 |
| 3 | −0.226365 |

Every individual receiver is linear before calibration. The pooled population reverses.

### Counterexample B — A contracting nonlinear map

Consider

\[
g(z)=0.8\tanh(z),\qquad R(d)=g(d)-0.5d.
\]

This map is globally contracting because \(|g'|\leq0.8\). It has no bistability.

Nevertheless,

\[
R(0.5)=+0.119694,\qquad R(3)=-0.703956.
\]

Saturation with unequal effective impulse gains suffices.

### Counterexample C — An actual probability-flow ODE

This is the most consequential audit result.

Take \(F\in\{-1,+1\}\), \(P(F=+1)=0.1\), and

\[
X_\sigma=F+\sigma Z.
\]

Its exact mixture CDF is

\[
C_\sigma(x)=
0.9\Phi((x+1)/\sigma)+0.1\Phi((x-1)/\sigma).
\]

One-dimensional probability-flow transport between noise levels \(a>b\) is

\[
T_{a\to b}(x)=C_b^{-1}(C_a(x)).
\]

This follows from probability conservation, and provides a numerical check without discretization or pretrained-model error.

I implemented inverse CDF transport using 64 bisection iterations, with early and late noise levels \(1.0\) and \(0.4\).

The fact log odds are

\[
\ell_\sigma(x)=\log(0.1/0.9)+\frac{2x}{\sigma^2}.
\]

Therefore an equal log-odds impulse \(d\) requires the state displacement \(\sigma^2d/2\).

| Amplitude \(d\) | Equal state displacements | Equal log-odds displacements |
|---:|---:|---:|
| 0.25 | +0.04447 | +0.02927 |
| 0.50 | +0.06652 | +0.05898 |
| 1.00 | −0.02521 | +0.12131 |
| 2.00 | −0.56762 | +0.26544 |
| 3.00 | −0.95090 | +0.43672 |

**The spectacular reversal disappears when the impulses carry equal instantaneous statistical evidence.**

Indeed, in this particular model, with \(c=\log(\pi/(1-\pi))\),

\[
\frac{d\ell}{d\sigma}
=-\frac{\ell-c}{\sigma}
-\frac{2\tanh(\ell/2)}{\sigma^3}.
\]

Two ordered log-odds trajectories separate as \(\sigma\) decreases. Equal opposite log-odds impulses cannot reverse their ordering here.

The probability-flow interpretation rests on established diffusion theory, including [Song et al.](https://arxiv.org/abs/2011.13456).

**Audit verdict:** scalar theorem confirmed. Universal diagnostic claim rejected. The distinction between state displacement, score guidance and calibrated evidence deserves investigation.

---

## Blind-5 — Persistent descendants after restoration

### Finding: persistence is possible, but neither growth nor autoregressive attribution follows

Let \(C\) be the true coarse token, \(D_i\) generated descendant scales and \(R\) the deterministic rendering function.

After restoration,

\[
\hat X_h=R(C,D_1^{(h)},\ldots,D_L^{(h)}).
\]

Equal final received source tokens do not imply equal generated descendants. Persistence is therefore possible by construction.

I executed three elementary models, each with three descendant positions, a true coarse bit of zero and an erroneous temporary bit of one.

| Temporary lifetime \(h\) | Autoregressive copy | Parallel copy | Autoregressive XOR |
|---:|---|---|---|
| 0 | 000 | 000 | 000 |
| 1 | 111 | 100 | 111 |
| 2 | 111 | 110 | 100 |
| 3 | 111 | 111 | 101 |

These establish three counterexamples.

- Autoregressive persistence can saturate after a single step.
- A parallel predictor can produce damage increasing linearly with \(h\).
- Genuine autoregressive propagation can produce nonmonotonic final errors.

With a uniformly distributed threshold over the number of incorrect parallel descendants, the expected error is exactly \(h/3\).

There is also an important consistency condition. If all final renderer inputs, random numbers, caches and remaining hidden states are identical, deterministic rendering must be identical. Any claimed residual effect would indicate an uncontrolled pathway.

**Audit verdict:** persistence is possible. Monotonic growth, unique attribution to autoregression and irreversibility remain unproved.

---

## Blind-6 — Temporal correlation and recovery decisions

### Finding: the numbers are correct only after specifying the conditioning denominator

Assume independent fair bits \(R,G\), perfect slot 1, a one-bit repair in slot 2 when successful and immediate scoring of \(G\).

After a lost reference,

\[
L_{\rm refresh}=\tfrac12,
\qquad
L_{\rm motion}=2(1-p)\tfrac12=1-p.
\]

Thus

\[
L^*(p)=\min(0.5,1-p).
\]

I exhaustively enumerated all 16 Boolean first-slot encoders and all 16 second-slot encoders, including parity and nonlinear encoders, with optimal decoding.

| Future recovery probability | Refresh | Motion | Exhaustive optimum |
|---:|---:|---:|---:|
| 0.1 | 0.5 | 0.9 | 0.5 |
| 0.5 | 0.5 | 0.5 | 0.5 |
| 0.9 | 0.5 | 0.1 | 0.1 |

For equally likely profiles,

| Loss denominator | Profile-aware | Static/shuffled |
|---|---:|---:|
| Conditional on initial NACK | **0.30** | **0.50** |
| Unconditional, assuming zero loss after ACK | **0.15** | **0.25** |

The relative reduction is 40% in both cases.

Two additional corrections are necessary.

1. A guaranteed slot 1 cannot simultaneously have a 50% erasure marginal. The equal-marginal claim applies to the uncertain slots.
2. An ordinary symmetric first-order Markov chain with one-step persistence \(r\) has

\[
P(E_2=1\mid E_0=1)=r^2+(1-r)^2\geq0.5.
\]

Both \(r=0.1\) and \(r=0.9\) give 0.82 at lag two. The proposed lag-two profiles are valid using a directly specified joint distribution or another appropriate process.

**Audit verdict:** the conditional decision rule and 40% reduction pass. The absolute loss presentation needs correction. The classical optimum already achieves the entire gain.

---

## Blind-7 — Joint inconsistency in rectified flow

### Finding: the probability identity is correct under a specific commitment model

Suppose

\[
\hat A=Z_s,\qquad \hat B=Z_t,
\]

where both variables have marginal \(q\) and correlation \(\rho\), with \(0<q<1\).

Then

\[
P(\hat A\ne\hat B)
=2q(1-q)(1-\rho).
\]

For a persistent-versus-independent mixture, define

\[
\delta=q(1-q)(1-\rho).
\]

The output joint distribution, ordered as \(00,01,10,11\), is

\[
\hat p=(1-q-\delta,\delta,\delta,q-\delta).
\]

With true posterior \(p=(1-q,0,0,q)\),

\[
\operatorname{TV}(\hat p,p)=2\delta,
\]

and the excess expected multiclass Brier score, using the summed squared-error convention, is

\[
\|\hat p-p\|_2^2=4\delta^2.
\]

Both marginal probability forecasts remain exact.

Python verification across 35 combinations of \(q,\rho\) confirmed the identities.

| \(q\) | \(\rho\) | Impossible combinations | Joint TV | Excess joint Brier |
|---:|---:|---:|---:|---:|
| 0.10 | 0 | 18.0% | 0.180 | 0.0324 |
| 0.25 | 0 | 37.5% | 0.375 | 0.140625 |
| 0.50 | 0 | 50.0% | 0.500 | 0.2500 |
| 0.50 | 0.5 | 25.0% | 0.250 | 0.0625 |
| 0.50 | 1 | 0% | 0 | 0 |

The 50% bound assumes nonnegative correlation. At \(q=0.5,\rho=-1\), disagreement is 100%.

### Exact rectified-flow counterexample to necessity

For a conditional point target \(z\), consider

\[
v_t(x\mid z)=\frac{z-x}{1-t}.
\]

Euler integration on a uniform grid gives

\[
x_{i+1}=x_i+\frac{z_i-x_i}{N-i}.
\]

The final update sets \(x_N=z_{N-1}\). Two coordinates with the same conditioning draw both commit to the last draw.

I checked all 16 four-step conditioning histories. Disagreement was zero in every case.

### Exact rectified-flow construction showing sufficiency

Conversely, consider the straight conditional coupling

\[
X_1=aX_0+8Z,\qquad Z\in\{-1,+1\},
\]

with \(X_0\in[-1,1]\). Its velocity is

\[
v_t(x\mid Z)=
\frac{(a-1)x+8Z}{1+(a-1)t}.
\]

Use \(Z_1\) in the first half and \(Z_2\) in the second half. The final coordinate is exactly

\[
X_1=aX_0+8\frac{aZ_1+Z_2}{1+a}.
\]

For one coordinate with \(a=3\), the final sign equals \(Z_1\). For the other with \(a=1/3\), it equals \(Z_2\).

I verified these equalities over multiple initial conditions, all four draw pairs and 2-, 8- and 32-step grids.

Thus even an **affine** conditional rectified flow realizes the proposed pathological formula exactly. Nonlinear semantic commitment is unnecessary.

**Audit verdict:** probability identity confirmed. Universal rectified-flow interpretation rejected. Both zero disagreement and the full proposed effect occur in elementary models.

---

# 2. Per-candidate hostile critique and scoring

## Blind-1 — ADVANCE_DEV

**Score: 9 + 7 + 10 + 8 = 34/40**

| Dimension | Score |
|---|---:|
| Mechanism clarity | 9 |
| Resistance to classical/trivial baselines | 7 |
| Low-cost decisive falsifiability | 10 |
| Explainable scientific depth | 8 |

### Simplest explanation

This is functional source coding with decoder side information. The receiver cares about recovering an equivalence class, so assigning separate random identifiers to interchangeable programs wastes distinguishability.

There is a substantial classical literature on precisely this type of question, including [Functional Compression through Graph Coloring](https://www.mit.edu/~medard/2010papers/funccomp.pdf).

### Single deadliest baseline

**A state-aware, fixed-rate systematic syndrome encoder optimized for behavioral recovery, with an exact posterior outcome decoder.**

The encoder knows the clean program and shared initial state. It does not know the future erasure pattern. The decoder receives identical surviving symbols.

The syndrome family must include arithmetic checksums, linear parity, canonical instruction tags and inexpensive state-effect checksums. Selection occurs on calibration data before DEV.

### Fatal risks

- The random-tag comparison has a built-in expected advantage.
- Compact grammar-aware indexing may make syntax recovery easier.
- An outcome tag can certify an incomplete observational specification.
- Candidate generation can omit the true repair.
- Shared initial state is a substantial information assumption.
- If the sender transmits arbitrary compressed outcomes instead of programs, the source-coding problem changes.

The cited [multi-agent forensics paper](https://arxiv.org/abs/2612.35142) concerns attribution evidence, and is an indirect reference. Classical functional compression is the more serious novelty threat.

### Dataset feasibility

[BFCL v3](https://gorilla.cs.berkeley.edu/blogs/13_bfcl_v3_multi_turn.html) explicitly supports state-based and response-based evaluation. It is a reasonable eventual external benchmark.

It does not automatically supply a calibrated posterior over syntactically distinct valid repairs. A new controlled repair-generation layer is necessary.

**Independent unit:** complete session, grouped further by shared task template when sessions are generated from the same template.

**Decision:** advance an exact finite sandbox first. The full preregistration is in Section 3.

---

## Blind-2 — DEFER

**Score: 8 + 4 + 8 + 8 = 28/40**

### Simplest explanation

Residual cancellation, ordinary additive interference and recognizer decision boundaries already generate the proposed effect. Unequal opportunities to correct an intermediate quantization error create a further confound.

### Single deadliest baseline

**A mask-aware strict-prefix receiver with the six spare refinement tokens reallocated to protecting the missing intermediate stage using a causal parity or repetition scheme.**

The parity scheme must be specified before observing the realized loss. A sender that knows which future packet will disappear has an unfair information advantage.

At the receiver, a small mask-aware reconstruction adapter is an additional essential control.

### Fatal experimental problem

Swapping stage-3 tokens between windows simultaneously changes:

1. Where stage 3 is applied.
2. Whether its preceding residual is available.
3. The acoustic segment receiving extra bitrate.

This intervention alone cannot isolate negative marginal value.

The four reconstructions \(1,13,12,123\) must be formed on identical source segments. For neural synthesis \(D\), an appropriate additive waveform counterfactual is

\[
w_{13}^{\rm add}
=D(q_1)+[D(q_1+q_2+q_3)-D(q_1+q_2)].
\]

It uses a measured refinement contribution under prefix-compatible conditions. This is a diagnostic control, since forming it requires information unavailable during an actual erasure.

### Cheap reopening test

Use frozen 24 kHz EnCodec, 512 independent speakers, one preselected transition per speaker and two independently trained frozen recognizers.

The official [EnCodec implementation](https://github.com/facebookresearch/encodec) and [model source](https://raw.githubusercontent.com/facebookresearch/encodec/main/encodec/model.py) support fixed-rate calculations with 1,024-entry codebooks. The standard 24 kHz encoder has a 320-sample stride.

At 75 frames per second, the proposed received allocation is

\[
(75+69+6)\times10=1,500\text{ payload bits}.
\]

Transmitting all 75 stage-2 tokens before a six-token erasure costs **1,560 payload bits**. A fixed allocation must be distinguished from a realized received allocation. Charge any transmitted window indices and allocation flags.

**Reopen only if all gates pass:**

- Joint negative/positive event frequency has simultaneous 95% lower bound at least **10%** under both recognizers.
- Excess event frequency over the additive waveform counterfactual has lower bound at least **3 pp**.
- Excess remains at least **2 pp** after a frozen mask-aware adapter fitted on separate calibration speakers.
- The effect has the same direction on both recognizers and survives a matched-energy residual control.
- A deployment improvement claim requires at least **1 pp** command-accuracy gain over the parity-protected prefix baseline.

Otherwise kill the corresponding nonlinear or deployment claim.

[Speech Commands](https://www.tensorflow.org/datasets/catalog/speech_commands) supplies command labels. It does not establish verified phonetic transition locations. The [Buckeye Corpus](https://buckeyecorpus.osu.edu/corpusinfo) offers time-aligned linguistic annotations, but has far fewer independent speakers and conversational speech.

**Independent unit:** speaker.

**Decision:** defer. The event-frequency screen is cheap. A decisive nonlinear attribution experiment requires verified alignment, comparable recognizers, and a mask-aware control whose complete runtime and data preparation have yet to be established.

The cited [MOC-RVQ](https://arxiv.org/abs/2401.01272) concerns image semantic communication. [Towards Error-Resilient Neural Speech Coding](https://arxiv.org/abs/2207.00993) is materially closer prior art.

---

## Blind-3 — KILL

**Score: 8 + 2 + 8 + 6 = 24/40**

### Simplest explanation

The receiver gets one bit identifying which of two Gaussian observations is reliable. The value of that side information is fully captured by classical posterior inference.

### Single deadliest baseline

**The full Wiener posterior followed by the exact Bayes decision for the requested structural fact.**

For the miniature this is a subtraction and threshold. No generative model is required.

### Fatal flaws

- No irreversible decision exists in the mathematical model.
- There is no first-versus-second structural token.
- No cascading structural loss is specified.
- The standardized encoder fixes a substantial part of the design.
- For real learned latents, identical marginal distributions require verification. Equal empirical variances are insufficient.

### Cheap falsification and reopening gate

Construct a finite three- or four-object latent scene distribution with exact enumerated posterior, random post-transmission queries and explicit sequential decision constraints.

Use 4,096 independent scenes, all profiles crossed with every scene, and fixed equal decoding budgets.

Compare fixed order, adaptive order, random order and exact finite-horizon posterior decision making.

Reopen only if:

- The lower simultaneous confidence bound on adaptive-minus-best-fixed exact graph accuracy exceeds **3 pp**.
- The lower bound on improvement attributable specifically to ordering, after matching posterior features, exceeds **2 pp**.
- The effect disappears under reversible decisions, with the entire CI inside **±1 pp**.
- Gains persist against the compute-matched classical planning policy.

No approach can outperform a correctly specified unrestricted Bayes-optimal policy on its own loss. Any such reported result triggers an implementation audit.

**Independent unit:** latent scene.

**Decision:** kill the current proposal. A subsequent finite-compute planning problem could be interesting, but would require a new mechanism specification.

---

## Blind-4 — ADVANCE_DEV

**Score: 9 + 5 + 10 + 8 = 32/40**

### Simplest explanation

Time-varying conversion from guidance amplitude to statistical evidence, heterogeneous linear sensitivities and ordinary response saturation all explain apparent reversal.

### Single deadliest baseline

**A per-example, time-dependent linear log-odds model with monotone calibration, estimated from isolated window interventions.**

A single globally shared pair of fitted gains is too weak.

Additionally, a separable nonlinear response model should be computed from isolated pulses:

\[
L_{\rm sep}(d_1,d_2)=
L(d_1,0)+L(0,d_2)-L(0,0).
\]

This permits nonlinear amplitude response without a cross-window interaction.

### Why advance despite the counterexamples?

The remaining question is scientifically sharp.

> Does a genuine cross-window interaction survive statistical evidence calibration, within-example testing and removal of isolated nonlinear responses?

A negative answer would substantially narrow the interpretation of temporal guidance effects. A positive answer would justify pursuing more complicated generative receivers.

The relevant prior art includes [limited-interval diffusion guidance](https://arxiv.org/abs/2404.07724) and [dynamical regimes of diffusion models](https://www.nature.com/articles/s41467-024-54281-3). These support the general importance of temporal dynamics. They do not establish the proposed reversal diagnostic.

### Benchmark feasibility

An exactly specified Gaussian mixture with known fact labels is better for the first experiment than SD1.5. It supplies exact likelihood ratios, Bayesian decisions, factual labels and deterministic probability-flow dynamics.

[CLEVR](https://cs.stanford.edu/people/jcjohns/clevr/) provides ground-truth scene graphs and attributes for later validation. It does not provide an exact conditional posterior for an arbitrary text-to-image receiver.

**Independent unit:** independently generated source scene or latent mixture instance. Solver trajectories and repeated noise seeds remain nested.

**Decision:** advance the calibrated mechanism test in Section 3. Drop the claim that a reversal alone establishes bistability or irreversible rare-fact erasure.

---

## Blind-5 — DEFER

**Score: 8 + 5 + 5 + 8 = 26/40**

### Simplest explanation

Incorrectly conditioned fine-scale residuals remain in the final reconstruction. More contaminated descendants naturally produce more reconstruction damage. Parallel predictors can exhibit the same pattern.

### Single deadliest baseline

**An equal-compute parallel descendant predictor receiving identical tentative coarse information, followed by exact coarse restoration and the same VQ renderer.**

A weak parallel predictor would be a straw man. Its clean-condition factual accuracy and direct damage response must be matched.

### Fatal attribution problems

- Persistent wrong descendants are expected under ordinary conditional prediction.
- Incorrect cache invalidation can appear as causal persistence.
- Rolling back and regenerating descendants consumes extra compute.
- Matching direct VQ damage does not match conditional semantic uncertainty.
- The public [VAR implementation](https://github.com/FoundationVision/VAR) is ImageNet-oriented. A compatible pretrained CLEVR-domain checkpoint cannot be assumed.

The cited [AID-VAR paper](https://arxiv.org/abs/2605.24843) directly addresses cascading coarse-scale errors. [K2N](https://arxiv.org/abs/2608.01823) also directly challenges the necessity of complete coarse-to-fine generative paths.

### Cheap reopening test

Use 2,048 independently generated finite-grid scenes with exact count, color and relationship labels. Fit or construct matched small parallel and autoregressive predictors before DEV.

For \(h\in\{0,1,2,3\}\), cross:

- Correct versus temporarily incorrect coarse input.
- Autoregressive versus parallel descendants.
- Restoration with versus without descendant regeneration.
- Full cache reset versus retained legitimate descendant context.

Define the excess propagation effect

\[
I_h=
[A_{\rm AR}(h)-A_{\rm AR}(0)]
-
[A_{\rm parallel}(h)-A_{\rm parallel}(0)],
\]

where \(A\) denotes factual error.

**Reopen only if all gates pass:**

- Clean accuracy difference lies entirely within **±1 pp**.
- Lower bound on \(I_3\) exceeds **5 pp**.
- Lower bound on \(I_3-I_1\) exceeds **2 pp**.
- Regeneration removes at least **75%** of excess propagated error, by a simultaneous lower bound.
- Identical complete renderer inputs produce bit-identical outputs.
- The result survives a common generation budget, with the comparator permitted to use every additional regeneration evaluation.

**Independent unit:** source scene.

**Decision:** defer pending a credible matched predictor and measurable resource budget. A synthetic predictor result alone would establish an architectural mechanism, not a finding about pretrained VAR.

---

## Blind-6 — KILL

**Score: 8 + 1 + 8 + 4 = 21/40**

### Simplest explanation

The controller should spend a guaranteed transmission on information that is more expensive to lose, taking future repair opportunities into account. This is textbook finite-horizon expected-loss minimization.

### Single deadliest baseline

**A profile-aware, belief-state dynamic program with the same available actions, causal observations, bit budget and terminal factual loss.**

Its state includes current identity uncertainty, gesture deadline, transmission history and future channel belief. Restricting it to time since last refresh would unnecessarily handicap it.

### Fatal flaw

The proposed numerical gain is already attained by the classical optimum. The experiment would rediscover the value of knowing future recovery probabilities.

A learned method could improve over a restricted state approximation. That would establish a state-representation or approximation advantage, requiring a different scientific claim.

[GRACE](https://www.usenix.org/conference/nsdi24/presentation/cheng) is relevant practical prior art. The supplied [tube-structured HARQ preprint](https://arxiv.org/abs/2612.23055) is also relevant, although its public arXiv record describes submission for possible publication. I could not verify the claimed GLOBECOM acceptance from that record.

### Cheap falsification and reopening gate

Generate 4,096 independently seeded finite tracking sequences with crossing objects, latent identities, exact gesture deadlines, paired channel profiles and independently simulated loss trajectories.

Require:

- Exact agreement between exhaustive action enumeration and DP to numerical tolerance \(10^{-10}\).
- A learned receiver's normalized excess loss over exact DP must be reported.
- Reopen only if an explicitly resource-constrained classical approximation is beaten by a simultaneous lower bound of **5% relative loss**, while remaining within **2% relative loss** of the exact optimum.
- Require no degradation exceeding **1 pp** in either deadline recall or identity recovery success.
- Charge exactly two reverse bits and identical forward payloads.

The [TAPNet/Kubric resources](https://github.com/google-deepmind/tapnet) are relevant for point tracks and occlusions. A deadline gesture label and communication simulator would have to be added.

**Independent unit:** source video or independent simulator episode.

**Decision:** kill. The current miniature supplies no residual neural mechanism.

---

## Blind-7 — KILL

**Score: 9 + 1 + 10 + 5 = 25/40**

### Simplest explanation

A coherent latent hypothesis has been replaced by multiple posterior draws, and different output coordinates integrate those draws differently. The elementary affine-flow construction already explains this.

### Single deadliest baseline

**Draw one posterior hypothesis once and retain it for every integration step.**

It uses the same forward bits, no feedback, identical NFE and less random-number generation.

In the exact posterior model, persistent sampling gives the correct joint distribution immediately.

The posterior-mean embedding is also worth testing, although it requires caution. A mean embedding can lie outside the conditioning distribution and collapse posterior multimodality. It has no general guarantee of joint calibration.

### Fatal flaw

The proposed failure is introduced by a discretionary receiver design choice. The dossier supplies no independent reason why fresh posterior draws are required.

A physical scenario involving genuine posterior updates from newly arriving packets could change this assessment. Resampling an unchanged posterior is avoidable.

### Cheap falsification and reopening gate

Use an exact conditional flow or a small linked-factor generator, 4,096 independent source configurations, \(q\in\{0.1,0.25,0.5,0.75,0.9\}\), matched NFE and persistent versus refreshed draws.

A descriptive pathology is established only if:

- Refreshed-minus-persistent impossible-combination frequency has lower bound **≥10 pp**.
- Both marginal calibration discrepancies have confidence intervals entirely inside **±2 pp**.
- Joint TV improvement from persistence has lower bound **≥0.10**.
- The empirical covariance of the effective commitment draws is reported separately from adjacent-step correlation.

To reopen as a research program, require a changing-posterior setting where persistence and posterior-mean conditioning both incur at least **5 pp** additional factual error relative to a causal, equal-compute alternative.

The public [3D Shapes dataset](https://github.com/google-deepmind/3d-shapes) has six independently varied factors. Its impossible-combination constraint must be deliberately constructed and disclosed.

**Independent unit:** base nuisance-factor configuration, with linked counterfactual images grouped together.

**Decision:** kill the unchanged-posterior proposal. The exact affine-flow analysis is a useful negative result.

---

# 3. Non-negotiable preregistration for the two advances

## 3.1 Shared experimental contract

These rules apply before observing DEV outcomes.

### Data separation

- Zero access to official benchmark test examples or any reserved final holdout.
- Synthetic calibration and DEV seeds must come from disjoint namespaces.
- Freeze equations, code version, candidate-generation rules, metrics, baselines, thresholds, random seeds and stopping conditions before DEV.
- One DEV execution per frozen protocol.
- No post-result exclusion of inconvenient sessions, amplitude values, channels, fact types or seeds.
- A failed gate cannot be rescued by selecting a favorable subgroup.

### Resource accounting

Each arm must declare

\[
(B_{\rm payload},B_{\rm tag},B_{\rm metadata},
B_{\rm feedback},N_{\rm executions},
N_{\rm model},\text{compute}).
\]

Rules:

1. Count transmitted bits before channel loss.
2. Charge variable-length headers, candidate indices, profile indicators and sender-provided masks.
3. Shared fixed public protocols are free equally for every arm.
4. No realization-specific sender knowledge unavailable to the comparison method.
5. Match mathematical work and inference budget. NFE equality alone is inadequate if evaluations have materially different cost.
6. Offline fitted baselines and their training budgets are declared separately.
7. Diagnostics requiring counterfactual information are excluded from deployable receiver comparisons.

Both advances use CPU-only exact benchmarks. No pretrained weights or GPU time are necessary for the proposed first DEV.

### Simultaneous confidence intervals

Use paired, stratified cluster bootstrap with **19,999 resamples**.

For each registered estimand \(\theta_j\), calculate the original standard error \(s_j\), then

\[
T^*=\max_j
\left|
\frac{\theta_j^*-\hat\theta_j}{s_j}
\right|.
\]

The maximum spans every gate, baseline contrast, declared subgroup and amplitude across the two advanced experiments. Resample the two experiments independently within each bootstrap replicate.

Let \(c_{.95}\) be the empirical 95th percentile of \(T^*\). Report

\[
[\hat\theta_j-c_{.95}s_j,\;
 \hat\theta_j+c_{.95}s_j].
\]

All repeated interventions remain together within their source cluster. For ratios, recompute the complete ratio inside each bootstrap replicate.

Zero-variance and zero-event endpoints require exact enumeration where available, or a multiplicity-adjusted exact binomial bound for independent source-level event indicators. An empirical zero is never sufficient evidence of safety.

**Operational rule:** every required gate must pass simultaneously. An inconclusive interval ends advancement under the current protocol. It does not constitute proof of a null hypothesis.

Thresholds below are my proposed engineering and scientific decision thresholds, chosen before empirical DEV results. They are not estimates of expected performance.

---

## 3.2 Blind-1 — Frozen CPU experiment

### Exact source and sandbox

Use a ring of 16 resource counters.

- Initial state shared by both endpoints.
- An eight-instruction program.
- Each instruction is one 4-bit index \(i\).
- Instruction \(i\) transfers one resource unit from counter \(i\) to counter \(i+1\bmod16\), when available.
- A failed transfer is a deterministic no-op.
- The observable outcome comprises the complete terminal counter vector and number of successful transfers.
- Programs are sampled uniformly.
- Exactly two distinct instruction positions are erased uniformly.
- Erasure locations are observable through the fixed slotted channel.
- The receiver enumerates all \(16^2=256\) repairs.

Use three prespecified regimes:

| Regime | Initial state / outcome definition | Purpose |
|---|---|---|
| Sparse | Independent Bernoulli(0.25) units per counter | High execution multiplicity |
| Dense | Eight units at every counter | Lower multiplicity |
| Trace control | Sparse state, outcome additionally contains the entire ordered instruction trace | Unique outcomes |

Treat shared states as genuine pre-existing information. If a real deployment requires sending them, that cost must be added in a subsequent benchmark.

My Python spot check on one fixed repair list found 11 outcome classes in the sparse regime and 136 in the dense regime. This is a construction check, not a DEV performance result.

### Sample size

- 1,024 calibration sessions per regime.
- 4,096 DEV sessions per regime.
- 12,288 independent DEV source sessions in total.
- Full pairing across all arms and \(b\in\{2,4,8,12\}\).
- Sixteen independently precommitted public tag-table realizations nested within each session.

### Mandatory arms

| Arm | Sender redundancy | Receiver |
|---|---|---|
| S | Canonical syntax tag | Exact outcome-aggregated MAP |
| E | Execution-outcome tag | Exact outcome-aggregated MAP |
| P | Structured systematic parity | Exact outcome-aggregated MAP |
| C | State-aware classical syndrome family selected on calibration | Exact outcome-aggregated MAP |

Canonicalization must remove static commuting-instruction redundancy whenever sound, independent of the realized erasure.

The calibration-selected family C must include direct outcome indexing where available within the rate, instruction checksums, successful-transfer checksums and parity. The fixed family and selection rule must be disclosed before DEV. Per-instance selection requires charging its index.

### Bit and compute ledger

| Tag bits | Payload | Metadata | Feedback | Total forward bits |
|---:|---:|---:|---:|---:|
| 2 | 32 | 0 | 0 | 34 |
| 4 | 32 | 0 | 0 | 36 |
| 8 | 32 | 0 | 0 | 40 |
| 12 | 32 | 0 | 0 | 44 |

The tag is protected identically across arms. All receivers have the same maximum of 256 candidate executions. Each sender is allowed one execution of the original program and one bounded tagging operation.

The 8-bit control is especially important. Two 4-bit parity symbols

\[
s_0=\sum_i x_i,\qquad s_1=\sum_i a_i x_i
\]

over \(\mathrm{GF}(16)\), with distinct \(a_i\), recover any two erased symbols exactly.

I verified all 28 possible erased-position pairs and all 256 possible erased-symbol values in Python.

Thus an execution tag cannot improve over ordinary systematic erasure coding at 8 or 12 bits in this benchmark.

### Primary endpoint

Exact observable-outcome success \(A\), including both terminal state and response.

Secondary endpoints:

- Exact original program recovery.
- Incorrect state-mutation probability.
- Effective posterior multiplicity.
- Candidate posterior entropy.

### PASS/KILL gates

All lower or upper bounds below refer to the simultaneous intervals.

| Gate | PASS requirement |
|---|---|
| B1.1 — Basic effect | Sparse regime, 4 bits, lower bound on \(A_E-A_S\) **≥5 pp** |
| B1.2 — Classical resistance | Sparse regime, 4 bits, lower bound on \(A_E-A_C\) **≥2 pp** and on \(A_E-A_P\) **≥2 pp** |
| B1.3 — Mechanism | Lower bound on sparse-minus-dense difference in \(A_E-A_S\) **≥3 pp** |
| B1.4 — Unique-outcome control | Trace-control difference \(A_E-A_S\) entirely within **±1 pp** |
| B1.5 — Wrong mutation | Upper bound on excess wrong-state mutation versus C **≤0.5 pp** |
| B1.6 — FEC sanity | P recovers **100%** of programs at 8 and 12 bits |
| B1.7 — Robustness | At 2 bits, lower bound on \(A_E-A_S\) **>0** |

**KILL if any gate fails.**

If execution tags outperform syntax but lose to the classical syndrome, retain the functional-compression observation and terminate the proposed communication advantage.

Passing does not establish operational tool-execution safety. Safety would require a separately specified abstention policy, costs of incorrect execution, and substantially more independent sessions.

### Why this is worth advancing

The experiment can distinguish three outcomes cleanly:

1. The apparent effect is exhausted by syntax canonicalization.
2. Execution grouping has a measurable advantage over random syntax tags, but structured coding absorbs it.
3. Execution grouping retains a measurable low-rate advantage even against structured coding.

All three are informative, and the second is the outcome I consider most threatening.

---

## 3.3 Blind-4 — Frozen CPU experiment

### Narrow hypothesis

Test whether paired contradictory evidence produces a within-source reversal attributable to a nonseparable interaction across diffusion time, after calibrating the evidence.

A positive result would establish history-dependent nonlinear response. Additional evidence would still be required for bistability, metastability or irreversibility.

### Source distribution

Use a two-dimensional finite Gaussian mixture.

\[
F\in\{-1,+1\},\quad P(F=+1)=0.1,
\]

\[
H\in\{-1,+1\},\quad P(H=+1)=0.5,
\]

with independent \(F,H\), and clean latent

\[
X_0=(F(1+0.6H),H).
\]

At noise level \(\sigma\),

\[
X_\sigma=X_0+\sigma Z,\qquad Z\sim\mathcal N(0,I_2).
\]

The exact mixture posterior gives

\[
m_\sigma(x)=\mathbb E[X_0\mid X_\sigma=x],
\]

and the probability-flow ODE is

\[
\frac{dx}{d\sigma}=\frac{x-m_\sigma(x)}{\sigma}.
\]

The factual statistic is the exact mixture log odds

\[
\ell_\sigma(x)=
\log\frac{p(F=+1\mid x,\sigma)}
{p(F=-1\mid x,\sigma)}.
\]

I checked its score derivative against finite differences. Because every positive-class first-coordinate mean is positive and every negative-class first-coordinate mean is negative, \(\ell_\sigma\) is strictly increasing in the first coordinate.

An impulse therefore has an unambiguous implementation. Hold coordinate two fixed and solve

\[
\ell_\sigma(x+\Delta e_1)-\ell_\sigma(x)=\pm d
\]

with deterministic bisection.

### Frozen design

| Parameter | Value |
|---|---|
| Calibration sources | 2,048 |
| DEV sources | 16,384 |
| Noise interval | \(1.5\to0.2\) |
| Intervention levels | \(\sigma=1.0,0.4\) |
| Primary amplitudes | \(d_L=0.5,\ d_H=3\) |
| Diagnostic amplitudes | 0.25, 1, 1.5, 2, 4 |
| Main integration | 64 midpoint steps, split at intervention levels |
| Numerical check | 128 midpoint steps |
| Primary factual decision | \(\mathbf1[\ell_{0.2}(x)>0]\) |

Use an identical initial noisy observation for all interventions applied to a source instance.

Reserve the one-dimensional audited Gaussian-mixture case as a mandatory negative control.

### Intervention arms

For each amplitude, run

\[
(+d,-d),\quad(-d,+d),\quad
(+d,0),\quad(-d,0),\quad
(0,+d),\quad(0,-d),\quad(0,0).
\]

Use all seven arms for both state-displacement and calibrated log-odds interventions.

From the isolated responses, construct:

- Fixed linear temporal gains.
- Per-example linear temporal gains with monotone calibration.
- Separable nonlinear response \(L_{\rm sep}\).
- Exact Bayesian reference that combines the two opposing log-likelihood messages directly.

The Bayesian reference receives zero net log-likelihood evidence. It must therefore be invariant to order.

### Accounting

Use a fixed two-bit forward message for each applied sign from the ternary alphabet \(\{-1,0,+1\}\).

- Forward control payload: **4 bits per trajectory**.
- Feedback: **0 bits**.
- The amplitude and fixed intervention schedule are public experimental settings, constant across paired arms.
- No individual source information may be carried by timing or amplitude.
- Every integrated arm receives precisely **128 score evaluations** in the main run.
- Use identical fixed budgets for impulse inversion, including zero impulses.
- The 256-evaluation convergence run is a separate numerical diagnostic.

The isolated-response references use more total offline counterfactual evaluations. They are diagnostic mechanism controls, and cannot be presented as equal-cost deployed receivers.

### Metrics

For each source \(i\),

\[
\Delta_i(d)=
\hat F_i(+d,-d)-\hat F_i(-d,+d).
\]

Define

\[
D(d)=\mathbb E[\Delta_i(d)].
\]

The central within-example reversal metric is

\[
W=P\{\Delta_i(d_L)=1,\ \Delta_i(d_H)=-1\}.
\]

This explicitly excludes the heterogeneous-linear population counterexample.

Let \(D_{\rm sep}\) denote the corresponding order contrast from isolated nonlinear responses. Define

\[
J(d)=D(d)-D_{\rm sep}(d).
\]

Additional factual metrics are rare-fact false-negative rate, common-fact false-positive rate, balanced factual error and excess error relative to the exact Bayesian decision using the initial observation.

### PASS/KILL gates

| Gate | PASS requirement |
|---|---|
| B4.1 — Calibrated primacy | Lower bound on \(D(0.5)\) **≥+3 pp** |
| B4.2 — Calibrated recency | Upper bound on \(D(3)\) **≤−3 pp** |
| B4.3 — Within-example reversal | Lower bound on \(W\) **≥2%** |
| B4.4 — Interaction specificity | Lower bound on \(J(0.5)-J(3)\) **≥4 pp** |
| B4.5 — Factual consequence | Lower bound on absolute paired rare-fact false-negative-rate change between orders at \(d=3\) **≥5 pp** |
| B4.6 — Exact negative control | One-dimensional calibrated control has no direction reversal, verified analytically and numerically |
| B4.7 — Bayesian consistency | Exact opposite-message Bayesian fusion changes **zero** decisions under order exchange |
| B4.8 — Numerical convergence | Entire CI for each primary \(D_{128}-D_{64}\) lies inside **±0.5 pp** |

For B4.5, use a prespecified two-sided simultaneous interval on the signed difference and require it to lie completely outside \([-0.05,0.05]\). Do not choose the favorable direction after observing results.

**KILL if any gate fails.**

Interpret failure precisely:

- Reversal only with raw state impulses establishes an evidence-unit confound.
- Aggregate reversal without within-instance reversal supports heterogeneity.
- Reversal predicted by isolated nonlinear responses supports separable saturation.
- Reversal sensitive to solver resolution suggests a numerical artifact.
- Passing all gates establishes a calibrated, nonseparable history effect in the specified mixture.

None of these outcomes by itself licenses a claim about SD1.5, human-perceived factuality, or irreversible semantic memory.

---

# 4. Final ranked verdict

| Rank | Candidate | Clarity | Resistance | Falsifiability | Depth | Total | Final disposition |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | Blind-1 | 9 | 7 | 10 | 8 | **34** | **ADVANCE_DEV** — must beat structured parity and state-aware classical coding at 4 bits |
| 2 | Blind-4 | 9 | 5 | 10 | 8 | **32** | **ADVANCE_DEV** — must survive calibrated evidence and within-instance interaction tests |
| 3 | Blind-2 | 8 | 4 | 8 | 8 | **28** | DEFER — verify transition labels, additive excess and mask-aware comparison |
| 4 | Blind-5 | 8 | 5 | 5 | 8 | **26** | DEFER — obtain credible matched parallel predictor and factual benchmark |
| 5 | Blind-7 | 9 | 1 | 10 | 5 | **25** | KILL — persistent posterior sampling removes the specified pathology |
| 6 | Blind-3 | 8 | 2 | 8 | 6 | **24** | KILL — exact calibrated posterior attains the miniature's Bayes optimum |
| 7 | Blind-6 | 8 | 1 | 8 | 4 | **21** | KILL — exact classical DP already attains the quoted gain |

## Bottom line

**Blind-1** has the strongest combination of clean intervention, exact mathematical analysis and inexpensive classical competition. Its biggest threat is a successful conventional code.

**Blind-4** has the most interesting potential negative result. The independent audit already demonstrates that an impressive reversal can disappear under evidence calibration. A surviving within-instance interaction would be scientifically meaningful.

I would leave the third advancement slot empty. Blind-2 deserves a tightly controlled screening experiment, but its current proposed evidence cannot distinguish neural synthesis from elementary residual cancellation. None of the remaining candidates clears the classical-baseline burden.