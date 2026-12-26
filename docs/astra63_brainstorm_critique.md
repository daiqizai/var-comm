# L1 × L2 research strategy — Antigravity review

**My recommendation is to advance Ideas 2 and 3, substantially reformulate Idea 1, and park Idea 4.** I would introduce two additional directions exploiting the *structure* of channel uncertainty and semantic redundancy.

The most important literature finding is that **Idea 1 already has a dangerously close predecessor**. We should resolve this before investing GPU time.

All experiments below are planned for `CUDA_VISIBLE_DEVICES=2`. No files were edited, and no training or hardware probes were run.

---

# 1. Ruthless reviewer audit

| Idea | Originality risk | Mechanism potential | Immediate verdict |
|---|---|---|---|
| 1. EigenDiff | 🔴 Very high | High after reformulation | Reframe |
| 2. AdaRDP | 🟡 Medium | Very high | **Advance** |
| 3. Matryoshka-MIMO | 🟠 Medium-high | High | **Advance with controls** |
| 4. FadeToMe | 🔴 High | Medium | Park |

## Idea 1 — EigenDiff-JSCC

### Fatal reviewer objection

> How does this differ from DM-MIMO, which already determines diffusion sampling steps according to unequal MIMO subchannel noise powers and performs joint sampling?

This is a concrete prior-art collision. [DM-MIMO](https://arxiv.org/abs/2407.05289) explicitly describes essentially that mechanism. [DDNM-MIMO](https://ieeexplore.ieee.org/document/11603985/) further develops diffusion-based MIMO restoration with linear channel transformations and CSI embedding.

**Per-eigenmode diffusion timesteps alone cannot carry the novelty claim.**

### Mathematical correction

For a unit-variance real latent coordinate, write the equalized observation as

\[
r_m=z_m+\sqrt{v_m}\epsilon_m,
\qquad
v_m=\frac{N_0}{p_m s_m^2}.
\]

The exact normalized diffusion correspondence is

\[
x_{t_m}=\frac{r_m}{\sqrt{1+v_m}},
\qquad
\bar\alpha_{t_m}=\frac{1}{1+v_m}.
\]

Consequently,

\[
1-\bar\alpha_{t_m}=\frac{v_m}{1+v_m}.
\]

Directly equating arbitrary post-equalization noise variance to diffusion variance is generally incorrect. LMMSE outputs additionally contain deterministic shrinkage that must be accounted for.

There is another implementation problem. The frozen SD1.5 UNet receives a global timestep embedding. Feeding an anisotropically corrupted latent to it does not produce an exact anisotropic score.

### Salvage direction — Source-conditioned posterior anchoring

Focus the contribution on how **source-dependent latent geometry interacts with channel-dependent posterior precision**.

At a common diffusion timestep, generate a clean-latent prediction \(\hat z_0\), then apply a measurement-consistency update in the routed transform domain:

\[
z^{+}_{0,m}
=
\frac{\tau_{t,m}^{-2}\hat z_{0,m}+v_m^{-1}r_m}
{\tau_{t,m}^{-2}+v_m^{-1}}.
\]

Here \(\tau_{t,m}^2\) is an estimated prediction-error variance. This is a Gaussian fusion approximation, since the prediction and measurement errors may be correlated.

The interesting scientific question becomes whether source-dependent precision estimation protects meaningful structure beyond channel-only precision.

**No-mercy baseline:** Wiener shrinkage followed by a DM-MIMO-style joint diffusion sampler, with identical routing, UNet evaluations, and power.

**Decisive ablation:** Compare channel-only precision, source-only precision, combined precision, and randomly permuted source precision.

**Kill criterion:** If channel-only precision matches the proposed method, the new source-channel interaction is unsupported.

**Verdict:** Technically interesting, but relatively expensive and exposed to prior art. Keep as a reserve.

---

## Idea 2 — AdaRDP-JSCC

### Fatal reviewer objection

> Is the proposed gate simply a spatially varying image restoration blend that could be learned without knowing anything about wireless channels?

This is the strongest of the four original proposals, provided we establish a genuine interaction between local source uncertainty and physical channel uncertainty.

### Correct the theoretical premise

The frequently cited 3 dB penalty requires care. Given the true conditional mean \(\mu(Y)\) and an independent posterior sample \(G(Y)\),

\[
\mathbb E\|X-G(Y)\|^2
=
2\mathbb E\|X-\mu(Y)\|^2.
\]

That identity does not imply that every perceptually optimized decoder incurs exactly 3 dB. Interpolation-based distortion–perception control already has substantial theoretical groundwork, including [Yan et al.](https://proceedings.mlr.press/v162/yan22b.html).

For a local interpolation

\[
\hat x_j=\mu_j+\alpha_j(g_j-\mu_j),
\]

define \(\delta_j=g_j-\mu_j\). Under the conditional-mean assumption,

\[
D_j(\alpha_j)
=
D_j(0)+\alpha_j^2
\mathbb E[\|\delta_j\|^2\mid Y].
\]

Now approximate the local perceptual improvement around the fidelity endpoint by \(b_j\alpha_j\). Minimizing the resulting surrogate gives

\[
\boxed{
\alpha_j^*
=
\operatorname{clip}
\left(
\frac{\lambda b_j}{2q_j+\varepsilon},0,1
\right)
}
\]

where \(q_j=\mathbb E[\|\delta_j\|^2\mid Y]\).

For imperfect CSI, use the conditional channel mean and uncertainty:

\[
\gamma_j^{\rm eff}
=
\frac{P|\mathbb E[h_j\mid\hat h_j]|^2}
{N_0+P\operatorname{Var}(h_j\mid\hat h_j)}.
\]

Learn \(b_j,q_j\) from source features, effective SINR, and residual CSI uncertainty.

**Critical insight:** Deep fading need not imply a larger generative gate. A highly ambiguous object may have enormous hallucination cost. The optimal gate could be non-monotonic.

### No-mercy baseline

A parameter-matched spatial gating CNN receiving both candidate reconstructions and their disagreement, without explicit CSI.

Also include an **effective-SINR-only gate**. This tests whether separate CSI uncertainty provides information beyond effective SINR.

### Airtight mechanism test

Construct pairs of channels with approximately identical effective SINR but different CSI uncertainty. Compare the optimal gates and reconstruction outcomes.

Use a factorial ablation:

| Gate | Source features | Effective SINR | CSI uncertainty |
|---|---|---|---|
| Global interpolation | — | — | — |
| Image-only | ✓ | — | — |
| Channel-only | — | ✓ | ✓ |
| Effective-SINR fusion | ✓ | ✓ | — |
| Proposed | ✓ | ✓ | ✓ |

Evaluate LPIPS at matched PSNR and PSNR at matched LPIPS. Include distributional perception metrics separately.

**Kill criterion:** The image-only gate matches the full gate, or CSI uncertainty adds nothing after controlling effective SINR.

**Verdict:** **Priority A.** Strongest theoretical development opportunity among the original four.

---

## Idea 3 — Matryoshka-MIMO-JSCC

### Fatal reviewer objection

> Isn't this ordinary successive-refinement DeepJSCC with ordered dropout and an SVD precoder?

This is a legitimate concern. Progressive and bandwidth-agile JSCC already exists in [Bandwidth-Agile Image Transmission with Deep JSCC](https://arxiv.org/abs/2009.12480). [DeepJSCC-MIMO](https://ieeexplore.ieee.org/document/10597355/) already learns channel-dependent feature mapping and power allocation.

### Stronger formulation — Spectral-prefix robustness

Train one encoder producing four equal-size packets \(z_1,\ldots,z_4\), with a single reliability-conditioned decoder:

\[
\mathcal L
=
\sum_{k=1}^{4}w_k
\mathbb E_H
\left[
d\left(X,D(Y_{1:k},\gamma_{1:k})\right)
\right].
\]

The important distinction is the joint distribution of ordered channel reliabilities. Train with continuous singular-value attenuation alongside prefix erasures.

Use a shared encoder output across every prefix. No prefix-specific encoder branches and no extra retransmission.

### No-mercy baseline

**Random-subset dropout with matched surviving packet count, matched training compute, identical reliability-aware decoder, and identical physical channels.**

Also train an ordered-prefix baseline independent of the MIMO spectrum. This separates ordinary nesting benefits from spectrum-aware training.

### Airtight mechanism test

Generate controlled channels

\[
H=U\operatorname{diag}(s_1,s_2,s_3,s_4)V^H
\]

and normalize \(\sum_m s_m^2=4\).

| Regime | Relative singular values |
|---|---|
| Balanced | \(1,1,1,1\) |
| Moderate | \(1,.7,.35,.15\) |
| Near rank-2 | \(1,.7,.03,.01\) |
| Near rank-1 | \(1,.03,.01,.003\) |

Include unseen correlated Rayleigh and Rician channels.

Measure

\[
\Delta_{\rm order}
=
D_{\rm shuffled}-D_{\rm sorted}.
\]

Shuffle packet-to-mode assignments while preserving the receiver's knowledge of packet identity and reliability.

If the nested model develops an unusually strong ordering benefit that increases with spectral concentration, we have direct evidence of learned source hierarchy.

**Critical confounder:** Rank-1 channels with normalized Frobenius norm concentrate power into the dominant mode. Include a second experiment fixing \(s_1\) while progressively attenuating the remaining modes.

**Kill criterion:** Random dropout achieves the same rank-collapse robustness, or prefix training independent of spectrum matches the full method.

**Verdict:** **Priority A−.** Excellent fast experimental candidate, somewhat weaker novelty position.

---

## Idea 4 — FadeToMe-JSCC

### Fatal reviewer objection

> Have you transmitted the token correspondence map, or does your receiver possess an oracle?

This can destroy the entire result.

For \(N\) tokens reduced to \(K\), even identifying the retained subset under an unrestricted uniform model costs approximately

\[
B_{\rm subset}=\log_2{N\choose K}.
\]

At \(N=256,K=128\), this is approximately 252 bits. Explicit assignments of deleted tokens to retained representatives can add substantially more.

A fair budget must satisfy

\[
n_{\rm payload}+n_{\rm map}+n_{\rm routing}
\le n_{\rm total}.
\]

Any error-free capacity-based side-information accounting should be labelled optimistic.

Furthermore, semantic token merging is already an active research direction, including [Adaptive Pareto-Optimal Token Merging](https://arxiv.org/abs/2509.09168), and importance-aware spatial/temporal feature allocation has been explored in [existing SemCom work](https://arxiv.org/abs/2401.14614).

### No-mercy baseline

Fixed hierarchical spatial pooling with learned residual refinement, requiring zero correspondence metadata, followed by exactly the same channel-quality routing.

### Airtight mechanism test

Compare:

1. Fixed pooling.
2. Learned pruning with transmitted indices.
3. Adaptive merging with oracle map.
4. Adaptive merging with actual compressed map.
5. Adaptive merging with map corruption.

Match total complex channel uses and transmitted energy.

**Kill criterion:** Gains disappear when metadata is charged, or deterministic pooling matches adaptive merging.

**Verdict:** Park. Too many moving parts for the first execution round.

---

# 2. Two wildcard research directions

These are original research hypotheses for our portfolio. Absolute publication novelty remains to be established through a dedicated prior-art review.

## Wildcard A — ShellCSI-JSCC

### Can the source representation itself provide channel estimation?

**Counter-intuitive premise:** Ordinary JSCC power normalization may discard exactly the information needed to distinguish source amplitude from channel amplitude. Deliberately imposing known local energy shells could turn semantic payloads into implicit channel references.

### Mechanism

Consider a block-fading channel over \(L\) complex latent symbols:

\[
Y_b=h_bZ_b+N_b.
\]

Standard global normalization constrains total image energy but leaves block energy uncertain.

Instead impose

\[
\|Z_b\|^2=LP
\]

for each independently faded block.

The receiver now has

\[
\mathbb E\left[
\frac{\|Y_b\|^2}{L}\mid h_b
\right]
=
|h_b|^2P+N_0.
\]

Hence a payload-derived channel-power estimate is

\[
\hat g_b^{\rm shell}
=
\left[
\frac{\|Y_b\|^2/L-N_0}{P}
\right]_+.
\]

Fuse this observation with conventional imperfect CSI using a scalar reliability-weighted estimator.

The channel phase still requires a reference. The proposed mechanism specifically improves amplitude estimation.

### Why this could be interesting

There is a real L1 × L2 tradeoff:

- Local shell normalization destroys source-dependent radial information.
- It reduces channel-amplitude uncertainty.
- Larger blocks improve channel estimation but require longer coherence.
- Smaller blocks impose more source constraints.

This predicts an experimentally identifiable crossover between source distortion and channel-estimation benefit.

### Fast verification

Use frozen SD-VAE latents or a small learned convolutional JSCC codec.

| Variable | Sweep |
|---|---|
| Coherence length | 8, 32, 128 complex symbols |
| SNR | 5, 10, 20 dB |
| CSI NMSE | −30, −15, −5 dB |
| Representation | Global normalization / local shell |
| Receiver | Conventional CSI / payload-assisted CSI |

**No-mercy baseline:** Globally normalized latents with a payload-energy estimator calibrated to their actual source-energy distribution, plus an explicit pilot baseline charged against the same total channel budget.

**Decisive causal control:** Keep the shell representation fixed and disable payload-assisted estimation.

**Kill criterion:** Better channel estimation fails to offset lost source information, or a small conventional pilot allocation consistently dominates.

**Estimated pilot time:** 5–12 minutes with cached latents.

**Priority:** **A+.** Very clean mechanism, inexpensive verification, substantial analytical potential.

---

## Wildcard B — CommonFade-JSCC

### Can deliberately sharing a deep fade preserve semantic relationships?

**Counter-intuitive premise:** Frequency diversity is conventionally desirable. Under imperfect CSI, deliberately transmitting related source coordinates through the same fading coefficient may preserve relative structure more accurately than assigning them independent fades.

### Mechanism

Suppose two source coordinates form a meaningful relative feature. After imperfect equalization,

\[
r_i=(1+e_i)z_i+n_i.
\]

For the differential quantity \(d=z_1-z_2\), the CSI-induced error is

\[
\Delta d=e_1z_1-e_2z_2.
\]

Under independent zero-mean residual errors of variance \(\sigma_e^2\),

\[
\mathbb E|\Delta d|^2
=
\sigma_e^2(|z_1|^2+|z_2|^2).
\]

Under a shared residual error,

\[
\mathbb E|\Delta d|^2
=
\sigma_e^2|z_1-z_2|^2.
\]

Therefore,

\[
\boxed{
\text{CSI-error reduction}
=
2\sigma_e^2\operatorname{Re}(z_1z_2^*)
}
\]

for this differential feature.

Positive source correlation creates a measurable benefit. Negative correlation reverses it.

This is a precise, falsifiable interaction between source covariance and channel-error covariance.

### Proposed implementation

1. Estimate latent-coordinate or neighboring-patch correlations on COCO training images.
2. Construct a fixed grouping of positively correlated source coordinates.
3. Transmit each group within one coherence block.
4. Compare with independently faded and randomly grouped coordinates.
5. Decode using identical imperfect-CSI equalization.

The fixed grouping is shared offline and consumes no per-image metadata.

This study concerns multiplicative CSI-error covariance and differential source geometry. It does not require burst erasures, OFDM interleaving, or feedback.

### No-mercy baseline

A covariance-aware LMMSE receiver applied to both grouping strategies, with matched marginal channel gains, block sizes, total power, and CSI quality.

An additional baseline directly transmits a fixed orthogonal sum/difference transform.

### Decisive mechanism test

Independently vary residual-error correlation \(\rho_e\) while holding its marginal variance fixed:

\[
\mathbb E|\Delta d|^2
=
\sigma_e^2
\left(
|z_1|^2+|z_2|^2
-2\rho_e\operatorname{Re}(z_1z_2^*)
\right).
\]

Predicted signature:

- Positive source correlation produces a benefit.
- Near-zero correlation produces negligible benefit.
- Negative source correlation produces a penalty.
- Perfect CSI removes the proposed advantage.

Measure latent differential MSE, image gradient error, LPIPS, PSNR, and DINO semantic similarity.

**Kill criterion:** Differential error improves analytically but final image quality does not, or the benefit disappears under realistic fading and covariance-aware decoding.

**Estimated pilot time:** 5–10 minutes with cached latents.

**Priority:** **A.** Strongest counter-intuitive analytical hypothesis, with a meaningful risk of image-level falsification.

---

# 3. Final four-idea verification portfolio

| Rank | Direction | Scientific mechanism | Verification priority |
|---|---|---|---|
| **1** | **ShellCSI-JSCC** | Source geometry improves channel inference | Immediate |
| **2** | **AdaRDP-JSCC** | Source-dependent generation under CSI uncertainty | Immediate |
| **3** | **CommonFade-JSCC** | Source covariance × channel-error covariance | Immediate |
| **4** | **Matryoshka-MIMO-JSCC** | Nested source hierarchy under spectral collapse | Immediate |
| Reserve | EigenDiff-JSCC | Source-conditioned diffusion posterior precision | Following round |
| Parked | FadeToMe-JSCC | Adaptive semantic compression and routing | Deferred |

The four selected directions have distinct scientific questions, separate failure modes, and complementary experimental requirements.

---

# 4. Immediate A800 verification protocol

## Shared infrastructure

Use a single PyTorch-native channel library and cached source representations to minimize duplicated work.

| Component | Specification |
|---|---|
| GPU | `CUDA_VISIBLE_DEVICES=2` |
| Fast screening | ImageNet-Clean300 |
| Visual diagnostics | Kodak24 |
| Training/calibration | COCO2017 train |
| Independent confirmation | COCO2017 val |
| Frozen representation | Scaled SD1.5 VAE posterior means |
| Learned representation | Lightweight convolutional JSCC |
| Channels | Complex block Rayleigh, imperfect CSI, 4×4 SVD |
| Fidelity | PSNR, MS-SSIM |
| Perceptual quality | LPIPS, distributional KID on sufficiently large evaluation sets |
| Semantic preservation | Frozen DINOv2 cosine similarity |
| Statistical testing | Paired channel realizations, image-clustered bootstrap confidence intervals |

For complex AWGN use

\[
n=\sqrt{\frac{N_0}{2}}(n_I+jn_Q).
\]

Report total complex symbols per source pixel, total energy per image, transmit antennas, and channel uses separately. MIMO spatial parallelism must not silently multiply the energy budget.

## Proposed execution order

| Phase | Work | Estimated time |
|---|---|---:|
| 0 | Cache frozen latents and clean reconstructions | 2–5 min |
| 1 | ShellCSI analytical and reconstruction sweep | 5–12 min |
| 2 | CommonFade covariance and image-level sweep | 5–10 min |
| 3 | AdaRDP two-endpoint pilot and gate fitting | 12–20 min |
| 4 | Matryoshka versus matched dropout pilot | 15–25 min |

These are planning estimates for individual screening experiments, not measured runtimes or guarantees of convergence.

For AdaRDP, first establish an oracle blending advantage using held-out candidate reconstructions. Avoid training a sophisticated gate until a meaningful local-versus-global gap exists.

For Matryoshka, a short run establishes whether the mechanism emerges. Publication-level evaluation requires independently converged training runs.

## Predeclared screening thresholds

| Direction | Advance if | Reject or redesign if |
|---|---|---|
| ShellCSI | ≥0.3 dB PSNR gain at matched overhead with improved amplitude NMSE | Explicit pilot or calibrated source prior dominates |
| AdaRDP | ≥5% LPIPS reduction at matched PSNR over strongest gate | Image-only gating explains the gain |
| CommonFade | Predicted correlation-dependent crossover plus ≥3% LPIPS improvement in target regime | Only latent differential MSE improves |
| Matryoshka | ≥0.5 dB near-rank-collapse gain with ≤0.2 dB balanced-channel loss | Ordinary dropout or spectrum-independent nesting matches it |

These are proposed engineering screening thresholds. Require paired confidence intervals and replication before treating any result as established.

---

# 5. Chief Scientist recommendation

**ShellCSI and CommonFade deserve the first GPU minutes.** Both provide explicit mathematical predictions before introducing neural training, making them unusually easy to falsify.

**AdaRDP deserves the greatest longer-term investment.** Its strongest research question is whether channel uncertainty changes the optimal allocation of generative distortion across image regions, even when conventional effective SINR is controlled.

**Matryoshka is the dependable end-to-end engineering candidate.** Its publication prospects depend on demonstrating a measurable advantage from training against the ordered MIMO spectrum beyond existing progressive coding.

I would defer EigenDiff despite its attractive visual demonstrations. The DM-MIMO collision makes it the easiest proposal for a knowledgeable reviewer to dismantle.

**Next execution turn:** implement the shared analytical channel infrastructure, run the two frozen-latent wildcard falsification experiments first, and then launch the AdaRDP and Matryoshka pilots on GPU 2.