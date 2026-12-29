# R40-REV — Independent Hostile Blind Review

**Verdict: `ZERO_ADVANCE` — 0/3 candidates authorized.**

The review found one decisive analytical elimination, two inadequately identified empirical mechanisms, and several incorrect numerical premises in the challenge dossier.

All channel calculations were independently performed using in-memory `python3 -B` from `/tmp`. I inspected the frozen model implementation, repository dataset ledger and public dataset metadata. **No dataset was downloaded, no model inference was performed, no holdout was opened, and no workspace file was modified.**

## 1. Executive decision

| Candidate | Math /10 | NonTriv /10 | Headroom /10 | Falsif /10 | Total /40 | Decision |
|---|---:|---:|---:|---:|---:|---|
| Blind-C1 — Rare-token suppression | 8 | 6 | 6 | 6 | **26** | **DEFER** |
| Blind-C2 — Stereo correlated erasures | 5 | 6 | 5 | 4 | **20** | **DEFER** |
| Blind-C3 — Delayed-feedback joint scheduling | 6 | 4 | 0 | 5 | **15** | **KILL** |

### Findings that determine the verdict

| Candidate | Decisive finding |
|---|---|
| **C1** | A zero-compute observation-copy receiver already defeats hard erasure on every nonmodal token under uniform substitution. The alternative embedding-MSE gate can pass even under a perfectly uniform prior with no rare-token mechanism. |
| **C2** | The advertised offset variances and Profile B spectral statistic are incorrect. Identical epipolar-band mapping gives zero direct alignment advantage. A deterministic shift repairs this, but the proposed payload accounting and independent-scene split remain invalid. |
| **C3** | The claimed 96% block recovery is false. Nevertheless, an exact information-relaxed bound proves that the required 1 pp gain over fixed scheduling is impossible under the specified interleaver at **every proposed coding rate**. |

**Authorized experiment expenditure: 0 GPU-minutes, 0 additional dataset bytes.**

C1 and C2 retain empirical uncertainty. Neither currently offers a clean enough positive or negative scientific resolution to justify execution. C3 has a stronger disposition because its binding success gate is analytically unreachable.

---

# 2. Deep hostile mathematical and baseline audit

## 2.1 Blind-C1 — Rare-token suppression

### 2.1.1 Frozen model and transmitted-bit accounting

The model dimensions in the dossier agree with the locally available upstream VAR implementation.

\[
\begin{aligned}
K&=4096=2^{12},\\
N_{\text{prefix}}&=1^2+2^2+3^2+4^2+5^2=55,\\
N_{\text{experimental}}&=6^2=36,\\
N_{\text{completion}}&=8^2+10^2+13^2+16^2=589.
\end{aligned}
\]

| Component | Tokens | Transmitted bits |
|---|---:|---:|
| Reliable prefix | 55 | 660 |
| Experimental scale | 36 | 432 |
| Generative completion | 589 | 0 |
| Total | 680 | **1,092** |

The prefix and scale-6 bit counts are correct.

I verified the presence of the cached VAR, VQ-VAE, DINOv2-with-registers and AlexNet backbone files. Their actual successful loading, exact evaluation environment and runtime remain `NOT_RUN`.

### 2.1.2 Uniform substitution — independent analytical reconstruction

Define

\[
a=1-\delta,\qquad b=\frac{\delta}{K},\qquad
W(y\mid z)=a\mathbf1[y=z]+b.
\]

At \(\delta=0.5\),

\[
a=0.5,\quad b=\frac1{8192},\quad
W(z\mid z)=0.5001220703125.
\]

For the uniform prior, the exact MI is

\[
I_U=\log_2K-H(a+b,b,\ldots,b).
\]

The posterior coincides with the corresponding likelihood row.

Independent Python results are as follows.

| Quantity | Recomputed value | Dossier |
|---|---:|---|
| Uniform-substitution MI | 5.0016409755 bits/token | Consistent |
| Matched hard retention | 0.4168034146 | Correct |
| Posterior-sampling recovery | 0.2501831055 | Correct |
| Hard recovery with uniform erased-token guessing | 0.4169457966 | Correct |
| Token-MAP recovery | 0.5001220703 | Correct |
| Matched 12-bit BSC crossover | **0.1396024001** | Unspecified |
| BSC Token-MAP recovery | **0.1645850119** | Unspecified |
| BSC posterior-sampling recovery | **0.0370003057** | Unspecified |

The BSC crossover solves

\[
12[1-h_2(e)]=5.0016409755.
\]

Consequently, the bit-level model has a radically different exact-token recovery curve even when its conditional MI agrees exactly.

**The dossier's uniform-prior sampling reversal is real. Its interpretation as evidence for rare-token suppression is unsupported.**

### 2.1.3 Fatal baseline — derive the exact Token-MAP region

Let \(m=\arg\max_k q_k\) be the prior mode. Given observation \(y\), uniform-substitution MAP compares

\[
(a+b)q_y
\quad\text{against}\quad
b\max_{k\ne y}q_k.
\]

Therefore,

\[
\boxed{
\widehat z_{\mathrm{MAP}}(y)=y
\iff
q_y\ge \frac{\max_{k\ne y}q_k}{4097}
}
\]

with ties resolved by a fixed convention.

For any true nonmodal token \(z\ne m\),

\[
P(\widehat Z=z\mid Z=z,q)=
\begin{cases}
0.5001220703,&q_z\ge q_m/4097,\\
0,&q_z<q_m/4097.
\end{cases}
\]

This is an exact consequence of the likelihood. A nonmodal token which loses at \(y=z\) cannot win at another observation.

For hard erasure with MAP fallback,

\[
P(\widehat Z=z\mid Z=z,q)
=r+(1-r)\mathbf1[z=m].
\]

Hence the actual MAP suppression region depends on the **prior odds against the strongest competing token**.

The proposed bottom-20% stratum based solely on \(q_z\) does not identify that region.

#### Independent numerical examples

I constructed synthetic priors with one dominant token of probability \(w\) and all remaining 4,095 tokens equally probable. Each row uses its own exact MI-matched hard channel.

| \(w\) | Nonmodal \(q_z\) | MAP cutoff \(q_m/4097\) | Matched \(r\) | Soft MAP recovery on \(z\) | Hard recovery on \(z\) |
|---:|---:|---:|---:|---:|---:|
| 0.20 | \(1.954\times10^{-4}\) | \(4.882\times10^{-5}\) | 0.413620 | **0.500122** | 0.413620 |
| 0.50 | \(1.221\times10^{-4}\) | \(1.220\times10^{-4}\) | 0.401636 | **0.500122** | 0.401636 |
| 0.51 | \(1.197\times10^{-4}\) | \(1.245\times10^{-4}\) | 0.401075 | 0 | **0.401075** |
| 0.90 | \(2.442\times10^{-5}\) | \(2.197\times10^{-4}\) | 0.355186 | 0 | **0.355186** |
| 0.99 | \(2.442\times10^{-6}\) | \(2.416\times10^{-4}\) | 0.298470 | 0 | **0.298470** |

**Token-MAP does not universally dominate hard erasure, including on rare tokens.** The genuine mathematical threshold is exceptionally simple.

#### The stronger missing receiver

Consider the receiver

\[
\boxed{\widehat z_{\mathrm{copy}}=Y.}
\]

This is maximum likelihood for uniform substitution. It requires no model, calibration, side information or extra transmission.

Uniform substitution can be generated by first passing through a retention-\(1-\delta\) erasure channel, then replacing each erasure with an independent uniform token. Data processing gives

\[
I_q(Z;Y_U)\le (1-\delta)H(q).
\]

Consequently,

\[
r_{\mathrm{emp}}\le 0.5.
\]

For every nonmodal token,

\[
P_{\mathrm{copy}}(\widehat Z=z\mid z)
=0.5001220703
>r_{\mathrm{emp}}.
\]

This conclusion holds for **every prior, every calibration collection, every image domain and every nonmodal true token** under the stated channel.

It directly defeats the exact-recovery interpretation of C1-P1 whenever the rare stratum contains only nonmodal tokens.

An absolute rarity threshold below \(1/4096\) guarantees that condition. The real calibration threshold has not been measured.

At the uniform-reference retention, if \(f\) denotes the proportion of nonmodal rare tokens falling below the MAP cutoff, the hard-minus-MAP difference is

\[
D=r-0.5001220703(1-f).
\]

A positive difference requires \(f>16.66\%\). The proposed 3 pp gate requires \(f\ge22.66\%\).

The real value of \(f\) remains empirically unknown. A frozen-prior census would determine it without any posterior sampling or completion.

### 2.1.4 Does likelihood tempering repair the mechanism?

Whole-posterior temperature satisfies

\[
\arg\max_z P(z\mid y)^{1/\tau}
=\arg\max_z P(z\mid y),
\qquad \tau>0.
\]

A temperature grid followed by MAP therefore produces the identical result at every positive temperature. Treating these as different MAP baselines artificially inflates the experimental comparison.

Likelihood tempering does change the decision boundary.

\[
\widehat z_{\gamma}
=\arg\max_z q_z W(y\mid z)^\gamma.
\]

For uniform substitution,

\[
q_y\ge \frac{q_m}{4097^\gamma}
\]

is sufficient to accept a nonmodal observation.

Increasing \(\gamma\) approaches the observation-copy receiver for full-support priors.

The challenge must explicitly include that limiting receiver. Restricting calibration to a finite grid that excludes it could manufacture an apparent survival of H1.

### 2.1.5 Bit-level BSC — exact decision regions

Write \(c(z)\) for the 12-bit label assigned to token \(z\), with Hamming distance \(d\). Define

\[
L=\log\frac{1-e}{e}.
\]

Then

\[
\widehat z_{\mathrm{MAP}}(y)
=\arg\max_k\left[\log q_k-Ld(c(k),y)\right].
\]

The exact region for token \(z\) is

\[
\mathcal R_z=
\bigcap_{k\ne z}
\left\{
y:
d(c(k),y)-d(c(z),y)
\ge\frac{\log(q_k/q_z)}{L}
\right\}.
\]

Its conditional recovery is

\[
P_z=\sum_{y\in\mathcal R_z}
e^{d(c(z),y)}(1-e)^{12-d(c(z),y)}.
\]

A useful immediate elimination test follows from the triangle inequality. If any competing token \(k\) satisfies

\[
\frac{q_k}{q_z}>
\left(\frac{1-e}{e}\right)^{d(c(k),c(z))},
\]

then \(\mathcal R_z\) is empty.

Even a perfectly delivered label cannot recover that token.

#### Exact enumeration of all 4,096 received words

Consider a sparse synthetic prior with two possible symbols, probabilities \(0.9\) and \(0.1\). The prior entropy and soft-uniform target MI remain identical across all rows.

| Hamming separation | MI-matched \(e\) | Rare-token BSC MAP | Hard MAP | Winner |
|---:|---:|---:|---:|---|
| 1 | 0.085172 | **0.914828** | 0.497405 | BSC |
| 6 | 0.287981 | 0.446510 | **0.497405** | Hard |
| 12 | 0.346185 | **0.594443** | 0.497405 | BSC |

The outcome changes sign twice while the source prior and target MI remain fixed.

For a more concentrated two-symbol prior with probabilities \(0.99\) and \(0.01\), the corresponding rare-token recoveries are \(0\), \(0.166150\) and \(0.199326\), all below matched hard retention \(0.489723\).

The result establishes two points.

- BSC Token-MAP has no universal dominance over hard erasure.
- A Pseudo-Gray comparison can conflate prior suppression with code-label geometry.

One-dimensional PCA followed by Gray coding only controls adjacency along the chosen ordering. It offers no general guarantee that all twelve one-bit neighbors are close in the original 32-dimensional embedding space.

An adequate attack requires natural labels, the specified Gray construction and fixed random label permutations. It also needs deterministic PCA orientation and tie handling.

#### Reproduction kernel

The following is the compact numerical kernel I independently checked, including the BSC convolution and exact MAP enumeration.

```python
import numpy as np

K = 4096
Y = np.arange(K)
wt = np.array([int(i).bit_count() for i in Y])

def entropy(p):
    x = np.asarray(p)
    x = x[x > 0]
    return -x @ np.log2(x)

def matched_bsc(q, z):
    w = np.full(K, .5 / K)
    w[0] += .5
    I = entropy(.5*q + .5/K) - entropy(w)

    lo, hi = 0., .5
    for _ in range(53):
        e = (lo + hi) / 2
        v = q.copy()
        for i in range(12):
            v = (1-e)*v + e*v[Y ^ (1 << i)]
        if entropy(v) - 12*entropy([e, 1-e]) > I:
            lo = e
        else:
            hi = e

    b = e**wt * (1-e)**(12-wt)
    top = np.zeros(K)
    who = np.zeros(K, int)
    for i in np.flatnonzero(q):
        a = q[i] * b[Y ^ i]
        who[a > top] = i
        top = np.maximum(top, a)

    return I, I/entropy(q), e, b[Y[who == z] ^ z].sum()
```

### 2.1.6 The hidden mismatch in \(r_{\mathrm{emp}}\)

The proposed calibration equation is algebraically valid:

\[
r_{\mathrm{emp}}=
\frac{\sum_i I_{q_i}(Z_i;Y_i)}
{\sum_i H(q_i)}.
\]

It is an entropy-weighted average of the local retention equivalents.

\[
r_{\mathrm{emp}}=
\sum_i
\frac{H(q_i)}{\sum_jH(q_j)}
\frac{I_{q_i}}{H(q_i)}.
\]

It matches the aggregate model-implied MI on CAL16.

There are four important limitations.

1. **Position mismatch.** Individual positions can receive different effective conditional information budgets across channels.
2. **Stratum mismatch.** Rare and typical strata need not have equal matched MI.
3. **Source mismatch.** A frozen ImageNet-trained model's \(q_i\) need not equal the conditional source law on Caltech.
4. **Joint mismatch.** Summing tokenwise MI represents the joint model MI only under the appropriate conditional-independence assumptions. The real source can retain dependencies within a scale.

A simple independently computed example demonstrates the first failure.

Take one uniform 4,096-symbol prior and one equiprobable two-symbol prior.

| Prior | Entropy | Uniform-substitution MI | Local \(I/H\) |
|---|---:|---:|---:|
| Uniform 4,096 | 12 | 5.001641 | 0.416803 |
| Uniform two-symbol | 1 | 0.498603 | 0.498603 |

The aggregate matched retention becomes \(0.4230957\).

The hard channel then receives an information surplus of \(0.0755074\) bits on the first position and a deficit of exactly the same magnitude on the second.

The aggregate mismatch is zero. The position-dependent mismatch is material.

This is particularly dangerous when the experimental endpoint is an interaction between prior-dependent strata.

### 2.1.7 Fatal alternative explanation for Embed-MMSE

For uniform substitution,

\[
P(Z=k\mid Y=y)
=(1-\alpha_y)q_k+\alpha_y\mathbf1[k=y],
\]

where

\[
\alpha_y=\frac{4096q_y}{1+4096q_y}.
\]

The dossier's observation-weight formula is correct for this mixture representation. The actual posterior probability assigned to the observed token additionally contains \((1-\alpha_y)q_y\).

Let

\[
\mu=\sum_k q_ke_k.
\]

The exact posterior mean is

\[
\widehat e_y=\mu+\alpha_y(e_y-\mu).
\]

It minimizes expected squared embedding error under the assumed model. It carries no corresponding theorem for LPIPS or for full autoregressive completion.

**The proposed embedding-MSE alternative can pass the 5% gate without any rare-token mechanism whatsoever.**

Under the uniform prior, let \(V=E\|e_Z-\mu\|^2\). For any fixed nondegenerate embedding codebook,

\[
\begin{aligned}
R_{\mathrm{hard}}&=(1-r)V,\\
R_{\mathrm{soft}}&=[1-(1-\delta)^2]V.
\end{aligned}
\]

At the dossier's settings,

\[
R_{\mathrm{hard}}=0.5831966V,\qquad
R_{\mathrm{soft}}=0.75V.
\]

The relative hard-channel improvement is

\[
\boxed{1-\frac{0.5831966}{0.75}=22.2405\%.}
\]

That exceeds the proposed 5% threshold by more than fourfold.

This is a generic channel-distortion effect. It arises with a perfectly flat prior.

#### Weight-permutation knockout

Conditioning on correct delivery \(Y=Z=z\) gives

\[
\|\widehat e_y-e_z\|^2
=(1-\alpha_z)^2\|\mu-e_z\|^2.
\]

Replacing a rare token's low weight with a typical token's high weight mechanically reduces this error.

A successful knockout measured only on correctly delivered rare tokens therefore risks rediscovering the estimator's definition.

The scientifically relevant quantity is the net effect across both correct and incorrect deliveries, including the cost of amplifying false evidence.

A permutation must preserve the weight distribution and be matched on position, prior concentration and plausible embedding difficulty. The receiver cannot condition its intervention on an oracle correctness flag.

### 2.1.8 Caltech-101 and unconditional VAR

The cached official implementation confirms the presence of the null-class embedding and a default class-drop probability of 0.1. Setting `NULL_CLASS_LABEL=1000` is a legitimate unconditional inference mode. It consumes zero class bits.

It does not eliminate source-domain mismatch.

Caltech-101 is an object-category dataset with approximately 300×200-pixel source images and substantial category-size imbalance. Its original release includes object annotations. The public metadata lists a 137.4 MB archive. [CaltechDATA original release](https://data.caltech.edu/records/mzrjq-6wc02)

The conventional object-only subset contains 8,677 images after removing the background category. [Caltech-101 dataset inventory](https://galilai-group.github.io/stable-datasets/datasets/caltech101/)

Four structural concerns follow.

- Center-cropping and resizing may change which objects and textures receive low model probabilities.
- A null-conditioned ImageNet prior may classify unfamiliar textures or category-specific patterns as rare.
- The proposed one-image-per-category ordering means CAL16 and EVAL64 occupy different categories. Calibration transfer across categories becomes another experimental factor.
- A global deduplication sweep requires screening source images. The dossier should distinguish in-memory screening from untouched holdouts.

Before deduplication, \(8,677-80=8,597\) images remain. The claimed greater-than-8,500 reserve survives only if at most 96 additional images are removed. That number is unverified.

No Caltech entry was found in `DATASETS.csv`. This establishes absence from the named ledger. Exact source independence and pretraining overlap remain unverified.

### 2.1.9 Completion fairness, statistical power and compute

The experimental scale contains 36 tokens. The completion contains 589.

Scale-6 embedding accuracy and final-image fidelity are consequently different endpoints.

The locally available quantizer implementation, `models/quant.py`, applies bicubic upsampling, the scale-specific residual transform and subsequent area downsampling before the next autoregressive input.

A fair Embed-MMSE implementation must enter exactly that path. Injecting a mean after the residual transform or substituting an unmodified token-index entry would change the intervention.

Every candidate channel and receiver needs both of the following matched completion policies.

- Greedy completion with deterministic tie handling.
- Ancestral completion with four paired random streams and no truncation.

A discrete MAP estimate and a continuous posterior mean also differ in their exposure to off-codebook latent values during completion.

Additional weaknesses:

- Embed-MMSE has no intrinsic exact-token prediction. Any nearest-embedding projection must be separately declared.
- The proposed exact-accuracy-or-MSE rule permits endpoint switching.
- Selecting independently for accuracy and LPIPS risks reporting an incoherent composite winner.
- The top-quartile perceptual gate contains only 16 evaluation images.
- Four completion seeds do not create additional independent source images.

A rough independent-token benchmark gives approximately 461 rare positions on EVAL64. The standard error of an unpaired 50%-versus-42% accuracy contrast at that count is approximately **3.27 pp**. Actual paired uncertainty depends on coupling and image clustering.

For an observed 0.005 LPIPS improvement over 16 images to obtain a positive normal-approximation one-sided 95% lower bound, the paired image-difference standard deviation would need to be below approximately 0.0122.

The complete four-channel, four-receiver, two-completion, four-seed factorial contains 8,192 evaluation image-completion instances before calibration, diagnostics and model loading. The 720-second budget allows an average of approximately 88 milliseconds per such instance if all are executed distinctly. Deterministic reuse and batching may reduce that burden. Actual feasibility remains `NOT_RUN`.

### C1 verdict — **DEFER, 26/40**

The empirical question that remains interesting is whether the frozen model's prior-dependent rejection of correct evidence creates a measurable net perceptual cost on real images after controlling for channel geometry.

The current gates cannot identify that mechanism.

**The decisive missing controls are observation-copy ML, exact prior-odds strata, position-dependent MI accounting and a uniform-prior embedding-risk null.**

Executing the present challenge could produce a statistically impressive positive result that merely re-establishes a known distortion difference between two channels.

---

## 2.2 Blind-C2 — Stereo correlated erasures

### 2.2.1 The proposed channels are not matched as claimed

Let \(D\) be one uniformly selected hidden offset per block, with independent joint Bernoulli pairs

\[
(X_i,Y_{i+D}),\qquad i=0,\ldots,n-1.
\]

The joint packet-count generating function is correctly specified:

\[
G(x,y)=(0.12+0.08x+0.08y+0.72xy)^n.
\]

Each marginal delivery probability is \(0.8\). An aligned pair has joint probability \(0.72\), and a nonaligned pair has joint probability \(0.64\).

This construction requires one blockwise offset and a bijection of the two packet sequences. Drawing unrelated offsets independently per packet does not generally preserve the stated law.

The advertised support statistics contain elementary mistakes.

\[
\begin{aligned}
\operatorname{Var}(D_A)
&=\frac{9+9+64+64}{4}=36.5,\\
\operatorname{Var}(D_B)
&=\frac{1+1+81+81}{4}=41.
\end{aligned}
\]

Both means are zero. Both entropies are two bits. Neither variance equals 32.5.

For a normalized circulant offset operator, the nonconstant singular values are

\[
\sigma_\ell=
\left|\frac14\sum_{d\in S}
e^{2\pi\mathrm i\ell d/n}\right|.
\]

Independent enumeration gives:

| \(n\) | Profile | Claimed variance | Actual variance | Actual largest nonconstant singular value |
|---:|---|---:|---:|---:|
| 32 | A | 32.5 | **36.5** | 0.9619397663 |
| 32 | B | 32.5 | **41.0** | **1.0000000000** |
| 96 | A | 32.5 | **36.5** | 0.9619397663 |
| 96 | B | 32.5 | **41.0** | **1.0000000000** |

Profile B has exclusively odd offsets. Its parity Fourier mode is exactly \(-1\), giving singular value one.

This introduces a deterministic parity structure absent from Profile A. The reported \(0.853553\) is incorrect for Profile B under the natural circulant definition.

The independent-link control also has a different bivariate generating function:

\[
G_{\mathrm{ind}}(x,y)
=(0.04+0.16x+0.16y+0.64xy)^n.
\]

It controls marginal reliability. The complete joint-count match holds only between A and B.

### 2.2.2 Exact finite-blocklength RS survival

I recomputed the entire proposed rate grid without Monte Carlo.

Assume a systematic MDS decoder which reconstructs all source packets when at least \(k\) coded packets arrive and otherwise retains any directly received systematic packets.

Let

\[
F_m(u,v)=P(N_X\le u,N_Y\le v)
\]

under \(m\) independent aligned Bernoulli pairs.

The probability that a particular systematic feature packet is unavailable is

\[
u_k=0.2P[\operatorname{Bin}(n-1,0.8)<k].
\]

The probability of joint availability for an aligned pair is

\[
J_{\mathrm{on}}
=1-2u_k+0.12F_{n-1}(k-1,k-1).
\]

For an unaligned pair, write \(c_0=0.12,c_1=0.08\). Then

\[
J_{\mathrm{off}}
=1-2u_k+
\sum_{i,j=0}^{1}c_ic_j
F_{n-2}(k-1-i,k-1-j).
\]

When the packet offset belongs to the four-element hidden support,

\[
J_{\mathrm{hit}}=
\frac{J_{\mathrm{on}}+3J_{\mathrm{off}}}{4}.
\]

The maximum direct pairwise advantage over an unsupported offset is

\[
\Delta_{\mathrm{pair}}
=\frac{J_{\mathrm{on}}-J_{\mathrm{off}}}{4}.
\]

#### Exact `RS(32,k)` results

Probabilities are percentages. The final column is in percentage points.

| \(k\) | One block fully decoded | Both blocks fully decoded | One systematic packet available | Unsupported pair | Supported pair | \(\Delta_{\rm pair}\) |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 0.0792 | 0.0027 | 80.0000 | 64.0000 | 66.0000 | **2.0000** |
| 30 | 3.1691 | 0.6077 | 80.1733 | 64.3083 | 66.2687 | **1.9604** |
| 28 | 20.4384 | 8.9918 | 82.1401 | 67.7545 | 69.3495 | **1.5950** |
| 26 | 53.5474 | 37.1962 | 87.8611 | 77.8177 | 78.6392 | **0.8215** |
| 24 | 82.5395 | 72.4881 | 94.6005 | 89.9236 | 90.1550 | **0.2314** |
| 22 | 95.8912 | 92.7854 | 98.5080 | 97.1505 | 97.1851 | **0.0346** |
| 20 | 99.3946 | 98.8648 | 99.7457 | 99.5048 | 99.5076 | **0.0028** |

#### Exact `RS(96,k)` results

| \(k\) | One block fully decoded | Both blocks fully decoded | One systematic packet available | Unsupported pair | Supported pair | \(\Delta_{\rm pair}\) |
|---:|---:|---:|---:|---:|---:|---:|
| 96 | <0.0001 | <0.0001 | 80.0000 | 64.0000 | 66.0000 | **2.0000** |
| 84 | 3.8301 | 0.8099 | 80.4420 | 64.7579 | 66.6679 | **1.9100** |
| 78 | 43.9023 | 27.4989 | 87.1719 | 76.4651 | 77.3943 | **0.9292** |
| 72 | 90.9032 | 84.7184 | 97.4889 | 95.2046 | 95.2851 | **0.0805** |
| 66 | 99.6919 | 99.4121 | 99.8976 | 99.7985 | 99.7994 | **0.0009** |

The dossier's quoted 0.82, 0.23 and 0.08 pp differences are correct under the specified systematic-salvage decoder.

They are **supported-versus-unsupported pair differences**. The comparison against independent links gives different numbers.

For example, `RS(32,24)` has a supported-versus-independent difference of approximately 0.6624 pp, while its supported-versus-unsupported difference is only 0.2314 pp.

#### Independent Python recurrence

```python
import numpy as np

D = [np.ones((1, 1))]
for n in range(1, 97):
    d = np.zeros((n+1, n+1))
    for i, j in np.ndindex(2, 2):
        p = [[.12, .08], [.08, .72]][i][j]
        d[i:i+n, j:j+n] += p*D[-1]
    D.append(d)

def rs(n, k):
    base = 1 - .4*D[n-1][:k].sum()
    on = base + .12*D[n-1][:k, :k].sum()

    off = base + sum(
        x*y*D[n-2][:k-i, :k-j].sum()
        for i, x in enumerate([.12, .08])
        for j, y in enumerate([.12, .08])
    )

    hit = off + (on-off)/4
    return (
        D[n][k:, k:].sum(),
        off,
        hit,
        100*(hit-off)
    )
```

### 2.2.3 Fatal geometry check — what happens at the same epipolar row?

The ETH3D documentation explicitly states that the stereo pairs are rectified and corresponding points lie on the same image row. It also specifies the left-view ground-truth disparity and nonocclusion masks. [ETH3D stereo documentation](https://www.eth3d.net/documentation)

Let the band mapping be

\[
i(y)=\left\lfloor\frac{ky}{H}\right\rfloor.
\]

For an ideal correspondence,

\[
y_L=y_R\implies i(y_L)=i(y_R).
\]

Consequently,

\[
d=j-i=0.
\]

But

\[
0\notin S_A,\qquad 0\notin S_B.
\]

Therefore,

\[
\boxed{
J_A(d=0)=J_B(d=0)=J_{\mathrm{off}}.
}
\]

Using an identical spectral permutation \(\pi\) for both cameras does not help.

\[
\pi(i)-\pi(i)=0.
\]

The direct availability mechanism is completely absent under identical band assignment.

This does not rule out every higher-order nonlinear matcher effect. It eliminates the proposed direct alignment explanation.

### 2.2.4 Can distributed cameras repair this with a deterministic shift?

**Yes.**

A fully distributed, zero-cross-camera-information solution is available.

Let the left camera map logical packet \(i\) to physical slot \(i\). Let the right camera map logical packet \(j\) to

\[
j'=(j+\Delta)\bmod n.
\]

Use, for example,

\[
\Delta_A=3,\qquad \Delta_B=1.
\]

For a same-band correspondence,

\[
j'-i=\Delta.
\]

| Physical channel | Right shift | Support membership | Expected direct availability |
|---|---:|---|---|
| A | 3 | Yes | \(J_{\mathrm{hit}}\) |
| A | 1 | No | \(J_{\mathrm{off}}\) |
| B | 1 | Yes | \(J_{\mathrm{hit}}\) |
| B | 3 | No | \(J_{\mathrm{off}}\) |

Both senders can implement this using public profile knowledge and deterministic packet ordering.

There is an important RS implementation detail. Apply the permutation to the **entire \(n\)-packet codeword**, including parity, and invert it at the receiver.

Rotating only the first \(k\) data packets modulo \(k\) produces two physical offsets,

\[
\Delta,\qquad\Delta-k\pmod n.
\]

At `RS(32,26)` with \(\Delta=3\), the wrapped offset is \(9\), which belongs to the competing Profile B.

The proposed mismatch control would then be contaminated.

#### Why this repair does not establish novelty

A deterministic shift already realizes the maximum direct support-membership gain for ideal same-band correspondences. It requires no spectral optimization and no learned assignment.

The relevant comparison consequently becomes whether any more sophisticated source-aware packetization beats that shift after FEC and bitrate normalization.

That question is missing from the dossier.

### 2.2.5 Exact byte accounting — the 96-packet arm is invalid

For 32 packets, the arithmetic works.

\[
32\times512=16,384\text{ B}.
\]

\[
4+15\times32+28=512\text{ B}.
\]

For 96 packets, it fails.

\[
96\times170=16,320\text{ B}.
\]

A 170-byte packet carrying a four-byte header accommodates

\[
\left\lfloor\frac{170-4}{32}\right\rfloor=5
\]

feature records, leaving six bytes of padding.

| Configuration | Total bytes | Features per systematic packet | Maximum distinct features |
|---|---:|---:|---:|
| `RS(32,k)` | 16,384 | 15 | \(15k\) |
| Proposed `RS(96,k)` | 16,320 | **5** | **\(5k\)** |
| Incorrect 96-packet interpretation | At least 46,464 | 15 | \(15k\) |

At rate \(3/4\), `RS(32,24)` and corrected `RS(96,72)` both carry 360 distinct features.

The 96-packet configuration can be repaired using equal 170-byte packet bodies and 64 additional charged padding bytes, with the padding schedule fixed independently of source content.

There is a second engineering issue. A standard ORB descriptor has 256 bits. The proposed 208-bit descriptor requires a frozen truncation or bit-selection algorithm. The feature budget and matcher cannot silently retain the original full descriptor.

### 2.2.6 Rate optimization and a bound for nonlinear stereo

As a deliberately simple proxy, maximize the expected number of available corresponding feature pairs:

\[
V(k)=kJ_{\mathrm{hit}}(n,k).
\]

This proxy assumes equally useful paired packets and identical payload quality.

| Block size | Best dossier-grid \(k\) | Best unrestricted integer \(k\) | Direct pair advantage at dossier-grid optimum |
|---|---:|---:|---:|
| 32 | 24 | 23 | 0.2314 pp |
| 96 | 72 | 71 | 0.0805 pp |

The actual stereo F1-optimal rate remains unknown. The table demonstrates why an uncoded 2 pp argument is weak once parity is charged.

A stronger calculation applies to arbitrary bounded nonlinear utilities.

Consider profile-dependent permutations of identical content with identical systematic-salvage decoding. When both blocks decode, the receiver obtains identical content. When exactly one block decodes, the distribution of the other camera's systematic subset is exchangeable conditional on the counts.

Therefore assignment-dependent expected utility can differ only through the event that both blocks fail full decoding.

For \(U\in[0,1]\),

\[
|\Delta E[U]|
\le P(N_X<k,N_Y<k).
\]

| Code | Both blocks fail | Maximum possible assignment-dependent utility gain |
|---|---:|---:|
| `RS(32,24)` | 7.4091% | 7.4091 pp |
| `RS(32,22)` | 1.0031% | 1.0031 pp |
| `RS(32,20)` | 0.0755% | 0.0755 pp |
| `RS(96,72)` | 2.9120% | 2.9120 pp |
| `RS(96,66)` | 0.0284% | 0.0284 pp |

This establishes genuine residual uncertainty for some coding rates.

The 0.2314 pp pairwise difference cannot be treated as a universal upper bound on nonlinear Stereo F1. A nonlinear matcher can amplify changes in surviving feature combinations.

At the stronger rates, the corresponding gates become mathematically impossible.

### 2.2.7 Dataset independence and metric defects

The public ETH3D training leaderboard contains 27 stereo pairs. Eleven numbered setups have both short- and long-baseline variants.

The dataset inventory contains only 16 distinct numbered setups across seven scene families. [ETH3D dataset inventory](https://www.eth3d.net/datasets), [two-view training leaderboard](https://www.eth3d.net/low_res_two_view?set=training)

A hash split into 9 calibration and 18 evaluation *files* can therefore place closely related scene content on both sides.

A physical-scene-cluster split is mandatory. Eighteen independent evaluation scenes cannot be obtained from the proposed collection.

I also found a prior ETH3D multiview `pipes` entry in `DATASETS.csv` at row 124. This does not establish actual overlap with the two-view training collection. It contradicts the broad claim that ETH3D is absent from the ledger.

The official website confirms the noncommercial share-alike license and approximate download sizes. The dossier's exact byte counts correspond to 13.62 and 14.17 MiB, consistent with the displayed rounded sizes. Exact archive bytes and hashes remain unverified under the no-download constraint. [ETH3D licensing](https://www.eth3d.net/)

Additional lethal flaws:

- Horizontal bands do not automatically satisfy a fixed feature capacity. Independent senders need a deterministic overflow, underflow and padding policy.
- The F1 recall denominator is undefined. Using only surviving detected features as the denominator can reward additional parity by shrinking the evaluation target.
- The receiver must never see disparity ground truth, occlusion masks or matching correspondences when assigning packets or estimating geometry.
- The cross-camera oracle maximizing overlap does not necessarily maximize downstream nonlinear matching F1. Its failure cannot prove failure of every deployable assignment.
- A point estimate below 0.5 pp does not establish equivalence. A scientific collapse claim requires an appropriate upper confidence bound below the materiality threshold.

### 2.2.8 CPU feasibility

A full factorial with 27 pairs, 200 draws, 12 rates and one matcher configuration already contains

\[
27\times200\times12=64,800
\]

matcher instances.

Seven profile/assignment combinations would yield 453,600 instances. The eight-minute cap would then allow approximately 1.06 ms per matcher instance, including filtering and scoring.

Precomputing descriptor distances and exploiting repeated fully decoded cases could reduce the cost. Runtime compliance remains unverified.

### C2 verdict — **DEFER, 20/40**

The channel-count construction and RS attenuation are mathematically sound under the specified assumptions.

The variance match, spectral premise, distributed mapping, longer-block payload and claimed evaluation independence are defective.

A nonlinear stereo effect could survive at intermediate coding rates. The present challenge cannot cleanly distinguish it from simple cyclic alignment, parity structure, payload selection and scene dependence.

**No ETH3D download is authorized.**

---

## 2.3 Blind-C3 — Delayed-feedback periodic Markov scheduling

This candidate produces the strongest analytical result of the review.

### 2.3.1 Exact Markov and feedback filter

Define the transition matrix

\[
A_{s,s}=0.25,\quad
A_{s,s+1}=0.5,\quad
A_{s,s+2}=0.25,
\]

with indices modulo 32.

The chain is doubly stochastic, and its stationary distribution is uniform.

The mean loss is exactly

\[
\frac{16(0.04)+16(0.36)}{32}=0.20.
\]

For observed loss \(l\) and noisy phase bit \(b\),

\[
g_s(l,b)=
p_s^l(1-p_s)^{1-l}
\begin{cases}
0.9,&b=\mathbf1[s\ge16],\\
0.1,&\text{otherwise}.
\end{cases}
\]

Writing \(\alpha_u\) for the filtered distribution after receiving observation \(u\),

\[
\alpha_u=
\frac{(\alpha_{u-1}A)\odot g(L_u,B_u)}
{\langle\alpha_{u-1}A,g(L_u,B_u)\rangle}.
\]

The exact causal prediction at physical slot \(t\) is

\[
\pi_t=\alpha_{t-H}A^H.
\]

No unreceived ACK enters this expression.

### 2.3.2 Independent steady-state simulation

I evaluated 49,152 independent stationary histories from a uniform initial state, using 320 observation updates per history and NumPy seed `4003`.

The forward update is exact for each realized history. The reported stationary expectations have Monte Carlo uncertainty.

| Feedback lag | Mean 32-state posterior entropy | Mean quiet/busy entropy | Exact-state MAP accuracy | Quiet/busy MAP accuracy |
|---|---:|---:|---:|---:|
| 0, diagnostic | 2.8353 bits | 0.1360 bits | 24.8449% | 96.4128% |
| **8** | **3.5025 bits** | **0.4693 bits** | **14.5324%** | **85.5796%** |
| **16** | **3.8152 bits** | **0.5330 bits** | **11.6710%** | **84.6681%** |

Monte Carlo standard errors for quiet/busy prediction are approximately 0.066 pp at \(H=8\) and 0.056 pp at \(H=16\).

The proposed warmup is reasonably close to steady state under this model.

| Number of received observations | \(H=8\) state entropy | \(H=16\) state entropy |
|---:|---:|---:|
| 32 | 3.5021 | 3.8150 |
| 128 | 3.5029 | 3.8155 |
| 320 | 3.5025 | 3.8152 |

A further exact calculation using only the latest noisy phase report gives:

| Lag | Single-report optimal half-state accuracy | Full-history HMM accuracy |
|---|---:|---:|
| 8 | 50.0000% | 85.5796% |
| 16 | 78.8040% | 84.6681% |

This establishes the weakness of the one-report baseline, especially at lag eight.

There is a separate pitfall in reporting ACK prediction accuracy. Every physical state's loss probability is below 0.5. The Bayes classifier for raw ACK versus NACK therefore always predicts ACK and achieves exactly 80% stationary accuracy.

Probability-sensitive metrics are required.

The approximate full-history Brier risks were 0.1451 and 0.1459 at lags eight and sixteen, compared with 0.16 for the constant loss-probability forecast.

### 2.3.3 The claimed 96% RS recovery is false

For stride four, a single block occupies

\[
s,s+4,\ldots,s+60.
\]

Its inclusive span is 61 slots. Four such blocks end at slots 60 through 63, satisfying the deadline.

For `RS(16,12)`, full recovery requires at most four losses.

Even an independent 20% loss channel gives only

\[
\sum_{j=0}^{4}
\binom{16}{j}0.2^j0.8^{16-j}
=0.7982454418.
\]

The exact Markov result can be computed using the loss-count probability generating function

\[
D(z)=\operatorname{diag}(1-p_s+p_sz),
\]

\[
F(z)=\pi D(z)[A^4D(z)]^{15}\mathbf1.
\]

Summing coefficients zero through four gives

\[
\boxed{P(\text{full RS(16,12) recovery})=0.8102277021.}
\]

I verified this independently with forward and backward loss-count dynamic programs.

#### Exact single-block recovery by stride

| Stride | Full recovery |
|---:|---:|
| 1 | 73.9820% |
| 2 | 80.7000% |
| 3 | 80.2659% |
| 4 | **81.0228%** |

Stride four helps, but it does not produce recovery above 96%.

#### Exact four-block joint survival

I calculated the complete joint loss-count law while preserving the shared underlying phase trajectory.

| Code | Source packets over four blocks | Single block | Required adjacent pair | Three consecutive blocks | All four blocks |
|---|---:|---:|---:|---:|---:|
| `RS(16,10)` | 40 | 98.1325% | 96.3119% | 94.5344% | **92.7999%** |
| `RS(16,12)` | 48 | 81.0228% | 65.9626% | 53.9005% | **44.2233%** |
| `RS(16,14)` | 56 | 33.6707% | 11.7792% | 4.2457% | **1.5819%** |
| `RS(16,16)` | 64 | 2.2340% | 0.0568% | 0.0016% | **0.000052%** |

The 96% figure is approximately attainable for a pair of `RS(16,10)` blocks. It does not describe `RS(16,12)`.

For `RS(16,12)`, the exact distribution of successfully decoded blocks is:

| Successfully decoded blocks | Probability |
|---:|---:|
| 0 | 0.1995% |
| 1 | 2.6200% |
| 2 | 14.2938% |
| 3 | 38.6634% |
| 4 | 44.2233% |

There is appreciable physical loss. The decisive question is whether the proposed scheduler has enough freedom to exploit it.

### 2.3.4 Fatal scheduling constraint — the interleaver consumes every slot

The proposed coding pattern fixes all four sets:

\[
\mathcal B_s=\{s+4j:j=0,\dots,15\},
\qquad s=0,1,2,3.
\]

They partition the entire deadline.

\[
\bigcup_{s=0}^{3}\mathcal B_s
=\{0,\ldots,63\}.
\]

There are no spare opportunities for extra retransmissions, time relocation, adaptive redundancy or channel avoidance.

With one semantic group per codeword, the remaining scheduling decision is a permutation of four semantic groups across the four residue classes.

There are only \(4!=24\) permutations.

For an AND utility requiring \(m\) groups, the number of distinct decisions reduces to

\[
\binom4m=
\begin{cases}
6,&m=2,\\
4,&m=3,\\
1,&m=4.
\end{cases}
\]

For \(m=4\), assignment has exactly zero effect.

Furthermore, once the first three physical codewords have been assigned at slots 0, 1 and 2, the fourth assignment is forced.

At both proposed lags, **no episode ACK has arrived by the last genuine assignment decision**.

The controller may process two additional pre-episode feedback reports. It cannot exploit feedback from the current episode to change the group assignment.

This defeats the proposed interpretation of full-horizon closed-loop scheduling.

### 2.3.5 Exact causal optimization — joint versus marginal

I implemented a finite causal decision-tree calculation using 24,576 independent stationary histories.

For each history:

1. Compute the exact delayed HMM belief.
2. Enumerate all 16 possible pairs of subsequent ACK/phase-bit observations available before the final assignment decision.
3. Compute exact conditional block-subset recovery using Markov dynamic programming.
4. Optimize the causal group assignment by backward induction.
5. Evaluate both selected policies under the same true joint distribution.

I tested two marginal approximations.

- **Block marginal:** calculate exact individual block survival probabilities, then assume independent semantic block outcomes.
- **Slot marginal:** calculate exact HMM slot probabilities, then use independent Poisson-binomial block-survival probabilities.

The following results use the first, stronger marginal baseline.

#### Joint-minus-marginal gain in percentage points

| Code | \(H=8,m=2\) | \(H=8,m=3\) | \(H=16,m=2\) | \(H=16,m=3\) |
|---|---:|---:|---:|---:|
| `RS(16,10)` | 0.000003 | 0.000001 | 0.000003 | 0.000001 |
| `RS(16,12)` | **0.000268** | **0.000165** | **0.000167** | **0.000165** |
| `RS(16,14)` | 0.000631 | 0.000361 | 0.000485 | 0.000301 |
| `RS(16,16)` | 0.000016 | <0.000001 | 0.000014 | <0.000001 |

All \(m=4\) differences are exactly zero.

For the slot-independence baseline, the largest estimated difference over these cells was approximately **0.000655 pp**.

Even the joint optimizer itself obtains little advantage over the best fixed assignment.

| Code | \(H=8,m=2\) | \(H=8,m=3\) | \(H=16,m=2\) | \(H=16,m=3\) |
|---|---:|---:|---:|---:|
| `RS(16,10)` | 0.1014 | 0.0742 | 0.1011 | 0.0745 |
| `RS(16,12)` | 0.4436 | 0.2683 | 0.4457 | 0.2690 |
| `RS(16,14)` | 0.2270 | 0.0604 | 0.2225 | 0.0590 |
| `RS(16,16)` | 0.0020 | 0.00004 | 0.0020 | 0.00004 |

These are conditional-expectation calculations integrated over simulated stationary histories. They avoid the variance of drawing a separate success/failure outcome for every candidate assignment.

The proposed 1 pp gain is many orders of magnitude larger than the observed joint-versus-marginal gain.

### 2.3.6 Decisive theorem — an upper bound for arbitrary normalized four-group utility

The preceding simulation strongly suggests collapse. A separate exact bound makes the elimination definitive.

I use an information-relaxed scheduler that receives the **exact hidden state \(S_{2-H}\)** before choosing its permutation.

This scheduler has at least as much relevant information as any legal controller whose assignment decisions finish by slot two.

For a fixed rate \(k\), let

\[
P_s(M)
\]

denote the conditional probability that exactly the codewords in subset \(M\subseteq\{0,1,2,3\}\) decode successfully, given the starting Markov state.

There are 16 possible subsets.

Calculate the 16 probabilities from exact all-required-subset recovery probabilities by inclusion-exclusion. Propagate the distributions from the relaxed observation time to slot zero using \(A^{H-2}\).

For any group permutation \(\sigma\), write \(P_s^\sigma\) for the resulting semantic survival distribution. Define its permutation average by

\[
\overline P_s=\frac1{24}\sum_\sigma P_s^\sigma.
\]

For every normalized utility \(0\le U(M)\le1\),

\[
E_{P_s^\sigma}U-E_{\overline P_s}U
\le \operatorname{TV}(P_s^\sigma,\overline P_s).
\]

The total variation on the right is invariant under relabeling.

The best fixed permutation is at least as good as the average fixed permutation. Therefore,

\[
\boxed{
V_{\mathrm{adaptive}}-V_{\mathrm{best\ fixed}}
\le
\frac1{32}\sum_s
\operatorname{TV}(P_s,\overline P_s).
}
\]

This applies to additive, complementary, submodular and arbitrary bounded real-scene utility tables over the four successful/failed semantic groups.

#### Exact upper bounds in percentage points

| Code | \(H=8\) upper bound | \(H=16\) upper bound | Required gate |
|---|---:|---:|---:|
| `RS(16,10)` | 0.131736 | 0.109963 | 1.00 |
| `RS(16,12)` | **0.669269** | **0.560489** | 1.00 |
| `RS(16,14)` | **0.767993** | **0.642651** | 1.00 |
| `RS(16,16)` | 0.100225 | 0.083551 | 1.00 |

Even giving the scheduler extra state information cannot make C3-P3 pass.

The bound also applies when a single rate is selected in advance on separate calibration episodes, since it holds separately for every selectable rate.

It does not cover a redesigned scheduler with dynamically changing codeword slot sets, rate-dependent source semantics or additional actions outside this interleaver.

#### Reproduction kernel for the exact closure

```python
import numpy as np

s = np.arange(32)
A = np.zeros((32, 32))
A[s[:, None], (s[:, None] + np.arange(3)) % 32] = [.25, .5, .25]
p = np.where(s < 16, .04, .36)

def joint(k, groups):
    # Remaining admissible loss counts, followed by phase.
    v = np.ones((17-k,) * len(groups) + (32,))

    for t in reversed(range(64)):
        v = v @ A.T
        if t % 4 in groups:
            j = groups.index(t % 4)
            w = np.roll(v, -1, j)
            w.swapaxes(0, j)[-1] = 0
            v = v*(1-p) + w*p

    return v[(0,) * len(groups)]

def bounds(k):
    z = np.column_stack([
        joint(k, [j for j in range(4) if a >> j & 1])
        for a in range(16)
    ])

    print("single, all", z[:, 1].mean(), z[:, 15].mean())

    # Convert containment probabilities into exact subset mass.
    for j in range(4):
        for a in range(16):
            if not a >> j & 1:
                z[:, a] -= z[:, a | (1 << j)]

    cardinality = np.array([i.bit_count() for i in range(16)])

    for h in (8, 16):
        v = np.linalg.matrix_power(A, h-2) @ z
        sym = np.column_stack([
            v[:, cardinality == d].mean(1)
            for d in cardinality
        ])
        print(h, 50 * abs(v-sym).sum(1).mean())

for k in (10, 12, 14, 16):
    bounds(k)
```

The multiplier 50 converts the half-\(L^1\) total variation distance into percentage points.

### 2.3.7 What about uncoded scheduling?

The dossier does not define uncoded group survival precisely enough to reproduce a unique optimization.

In particular, four groups and 64 channel opportunities admit materially different interpretations:

- Sixteen required packets per group.
- A repeated group packet.
- A thresholded packet subset.
- Independent semantic fragments with partial credit.
- One critical opportunity per group and additional background traffic.

These produce different scheduling problems.

For the interpretation in which all sixteen uncoded packets per group must arrive, the `RS(16,16)` row above already gives the relevant closure.

I also tested a permissive alternative with two critical uncoded packets freely assigned among all 64 slots, choosing their positions from the initial complete HMM belief. All \(\binom{64}{2}=2,016\) slot pairs were evaluated using exact conditional joint survival.

| Lag | Joint-minus-marginal gain | Joint-minus-fixed gain |
|---|---:|---:|
| 8 | 0.00100 pp | 23.7457 pp |
| 16 | 0.00607 pp | 22.3033 pp |

This alternative illustrates the distinction between the potentially large value of full-history channel prediction and the much smaller incremental value of joint-correlation optimization.

It is an illustrative uncoded interpretation, not a universal bound over unspecified causal packet-repetition policies.

Crucially, even a successful uncoded result cannot rescue the original candidate because its mandatory coded-survival gate has already failed analytically.

### 2.3.8 Additional structural defects

**Rate-dependent source utility is missing.** The four rate options carry 40, 48, 56 and 64 source packets. If every fully recovered block provides the same semantic value regardless of \(k\), the lowest rate weakly dominates the higher rates for monotone utilities on every loss trajectory.

A meaningful source/channel tradeoff requires a frozen relationship between source payload and task value.

**The additive sanity gate cannot certify absence of leakage.** Agreement between two controllers could result from shared leakage. Furthermore, slot-marginal independence approximations need not exactly reproduce block-level additive utility when losses are correlated.

**The real-scene geometry is underdefined.** The ledger confirms the existence of the eight iBims calibration scenes, but the normalization, region weights and coupling-to-utility conversion are unspecified. No iBims content was accessed during this review.

**The sample size is excessive for analytical closure and inadequate for resolving the measured tiny incremental gain through naive binary Monte Carlo.** At 4,000 episodes, even a paired binary disagreement rate of 5% produces an approximate one-sided uncertainty width of 0.58 pp.

### C3 verdict — **KILL, 15/40**

The reason for elimination is stronger than the dossier anticipated.

`RS(16,12)` has only 81.02% single-block recovery and 44.22% four-block recovery. The mechanism still fails because the specified interleaver leaves almost no useful scheduling freedom.

**The exact upper bound is below the registered 1 pp threshold for every proposed coding rate, every proposed feedback lag and every normalized four-group survival utility.**

There is no scientific justification for executing this challenge against iBims, SAM or any other real-image model.

---

# 3. Binding Section-3 disposition

## `ZERO_ADVANCE`

No candidate satisfies the combined score and scientific-resolution requirement. No experiment-specific G01–G08 preregistration is issued.

| Candidate | Binding disposition | Additional data | GPU authorization |
|---|---|---:|---:|
| Blind-C1 | Defer pending mechanism-identifying redesign | 0 B | 0 min |
| Blind-C2 | Defer pending corrected channel, packetization and scene protocol | 0 B | 0 min |
| Blind-C3 | Archive the specified fixed-interleaver challenge | 0 B | 0 min |

### Conditions for reconsideration

These are review requirements for a future proposal. They confer no execution authorization.

**Blind-C1**

- Include observation-copy ML as a mandatory receiver.
- Separate absolute prior rarity from exact prior-odds rejection.
- Quantify local and stratum-dependent MI mismatch.
- Separate exact-token and embedding-distortion hypotheses.
- Subtract or otherwise control the analytically established uniform-prior distortion advantage.
- Measure the net correct-versus-incorrect delivery effect of any observation-weight intervention.
- Lock identical completion policies and a single primary endpoint.

**Blind-C2**

- Correct the offset variances and spectral statistics.
- Include deterministic whole-codeword cyclic shifting as the strongest simple distributed baseline.
- Normalize both packet configurations to exactly equal byte and descriptor budgets.
- Freeze feature overflow handling, descriptor quantization and an invariant recall denominator.
- Split by physical scene clusters and keep paired-baseline variants together.
- Require uncertainty-based equivalence evidence before claiming collapse.

**Blind-C3**

The current challenge is analytically closed. A future submission would need a genuinely different feasible scheduling action space and a specified rate-dependent semantic source utility. Changing only the scene dataset, feedback noise or number of bootstrap replicates cannot repair the present impossibility.

---

## Final review record

| Verification item | Status |
|---|---|
| Independent uniform-substitution MI and MAP regions | PASS |
| Exact 4,096-word BSC enumeration | PASS |
| Exact finite-blocklength stereo RS curves | PASS |
| Offset-support moment and spectrum audit | **DOSSIER ERROR FOUND** |
| Stereo mapping and packet-budget audit | **DOSSIER ERROR FOUND** |
| Full causal HMM posterior simulation | PASS |
| Exact stride-four Markov RS survival | **DOSSIER ERROR FOUND** |
| Information-relaxed scheduling upper bound | **ANALYTICAL KILL** |
| Real-image inference | `NOT_RUN` |
| Dataset downloads | **0** |
| GPU expenditure | **0.0 minutes** |
| Workspace modifications | **0** |

**Round-40 recommendation: advance zero candidates.** Preserve C1 and C2 as unresolved mechanisms requiring tighter identification. Close C3 under its registered interleaver and success criteria.