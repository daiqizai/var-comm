# Round 7 — Track A  
## Three counterintuitive Layer-1 research directions

The strongest opportunities I found involve three different mathematical mechanisms that can make additional information actively harmful to a generative or multi-scale decoder.

| | Scientific anomaly | Counterintuitive prediction | Underlying mechanism |
|---|---|---|---|
| **A1** | Posterior refinement paradox | More bits and lower MSE produce less accurate structural orientation, even with an exact posterior sampler | Geometry of the distortion function |
| **A2** | Intermediate-rate dynamical collapse | A 32× improvement in one-step prediction produces approximately 38× worse long-horizon prediction | Loss of dynamical closure |
| **A3** | Progressive phase decoherence | Refining an accurately reconstructed field reverses its physical energy transfer | Cross-scale phase coupling |

**My recommendation is A2 as the flagship PhD direction, A1 as the strongest theoretical opportunity, and A3 as the most immediately falsifiable multi-scale generative compression project.**

I developed these independently, without inspecting workspace files, external code, or repositories. I consulted public dataset landing pages for dataset and licensing information. I also numerically checked the analytical constructions using in-memory calculations. All real-data effects below remain falsifiable predictions.

---

## A necessary scientific boundary

There is a fundamental distinction between the value of information and the behavior of a particular decoder.

For nested messages \(M_R\subseteq M_{R'}\), with \(R'>R\), an unrestricted, task-optimal Bayes decision rule satisfies

\[
\inf_g\mathbb E[L(X,g(M_{R'}))]
\leq
\inf_g\mathbb E[L(X,g(M_R))].
\]

It can always ignore the additional information.

Consequently, a scientifically credible reversal must identify **which structural property of the decoder or representation prevents it from exploiting that information correctly**.

The following three proposals make that property explicit.

# Proposal A1 — The Posterior Refinement Paradox

### 1. Title and three-minute scientific question

**Can a perfectly calibrated generative decoder become structurally less accurate as it receives more information?**

Consider a generative image codec reconstructing directional textures such as fibers, roof tiles, fabric, or road markings.

A natural intuition is that improving the conditioning information supplied to an already calibrated diffusion or flow-matching decoder should improve the structural correspondence between its output and the source.

Surprisingly, this intuition can fail even when:

- The decoder samples the **exact conditional distribution**.
- The additional message is a genuine refinement of the previous message.
- Reconstruction MSE strictly decreases.
- The reconstruction distribution remains perfectly realistic.
- There is no neural estimation error.

The potential explanation is that the geometry of some physically meaningful structural metrics permits posterior refinement to increase their expected value.

This raises a broader question for generative semantic communication:

**Which continuous semantic distortion functions are guaranteed to improve under increasingly informative posterior sampling?**

---

### 2. Sharp phenomenon and analytical counterexample

#### Continuous source

Let a texture have an unoriented physical axis

\[
\theta\sim\operatorname{Uniform}[0,\pi).
\]

Represent its normalized directional components by

\[
X(\theta)=
\begin{bmatrix}
\cos 2\theta\\
\sin 2\theta\\
\sqrt{2}\cos 4\theta\\
\sqrt{2}\sin 4\theta
\end{bmatrix}.
\]

These can be realized as coefficients of orthonormal steerable image basis functions.

Every sample has exactly the same energy:

\[
\|X(\theta)\|^2=3.
\]

The first harmonic identifies the physical axis. The second identifies its orientation modulo \(90^\circ\).

#### Continuous structural metric

Define

\[
D_{\mathrm{axis}}(\theta,\hat\theta)
=
2-2|\cos(\theta-\hat\theta)|.
\]

This is the squared optimal matching distance between two unoriented unit axes. Equivalently, it is the squared Wasserstein distance between equal-weight antipodal point pairs representing those axes.

It is continuous and graded, ranging from zero to two.

#### Progressive representation

Suppose the base message conveys brightness or other independent appearance information.

Additional bits progressively quantize

\[
\phi=\theta\bmod \frac{\pi}{2}
\]

into \(m\) equal intervals.

The decoder samples \(\hat\theta\) from the exact posterior.

Set

\[
t=\frac{\pi}{2m}.
\]

Two independent posterior samples have within-interval difference \(Z\) with triangular density. Their unresolved \(90^\circ\) ambiguity gives

\[
\mathbb E[|\cos(\theta-\hat\theta)|]
=
\frac12\mathbb E[\cos Z+|\sin Z|].
\]

Direct integration yields

\[
\boxed{
D_m=
2-\frac{2(1-\cos t+t-\sin t)}{t^2}
}
\]

Meanwhile, the expected reconstruction squared error of the directional components is

\[
\boxed{
E_m=6-4\operatorname{sinc}^2(2t)
}
\]

where \(\operatorname{sinc}(x)=\sin(x)/x\).

For a packet containing 16 texture regions with a two-bit appearance base layer per region:

| Total bits | Orientation bins \(m\) | Reconstruction squared error | Structural distortion |
|---:|---:|---:|---:|
| 32 | 1 | 6.000 | 0.727 |
| 48 | 2 | 4.379 | 0.797 |
| 64 | 4 | 2.758 | 0.883 |
| 80 | 8 | 2.201 | 0.938 |
| 96 | 16 | 2.051 | 0.968 |
| 128 | 64 | 2.003 | 0.992 |

**Reconstruction error falls by approximately 67%, while structural distortion increases by approximately 37%.**

The limiting structural distortion is one. Increasing rate concentrates the posterior into two increasingly precise, mutually perpendicular alternatives.

#### Stronger equal-rate counterexample

At 64 bits, compare four-bin quantization of the physical angle against four-bin quantization of the folded angle.

| Quantity | Direct angle | Folded angle |
|---|---:|---:|
| Directional bits per region | 2 | 2 |
| Source energy | 3 | 3 |
| Mutual information per region | 2 bits | 2 bits |
| Expected reconstruction squared error | 2.758 | 2.758 |
| Structural distortion | 0.101 | 0.883 |

The difference is approximately **8.8× at identical MSE, rate, energy and mutual information**.

I independently checked this construction with 300,000 simulated samples, obtaining structural distortions of 0.101 and 0.882.

#### Why this could become a general theory

For a posterior distribution \(P\) and pairwise distortion \(d\), define

\[
F(P)=\iint d(x,y)\,dP(x)dP(y).
\]

Suppose a coarse posterior splits into two refined posteriors:

\[
P=pP_1+(1-p)P_2.
\]

Then

\[
\mathbb E[F(P_{\mathrm{refined}})]-F(P)
=
p(1-p)
\iint d(x,y)\,d(P_1-P_2)(x)d(P_1-P_2)(y).
\]

The sign is determined by the geometry of the distortion kernel.

For conditionally negative-definite distances, refinement cannot increase posterior-sampling risk. Other distances can exhibit the opposite behavior.

This gives the project a theorem-level research program beyond the orientation example.

---

### 3. Competing explanations

**H1 — Structural metric geometry**

Certain symmetry-invariant semantic quantities have distortion geometries that intrinsically permit calibrated posterior refinement to increase source-conditioned structural error.

The relevant variables are posterior mode geometry, symmetry and the distortion kernel.

**H2 — Ordinary representation aliasing**

The encoder simply wastes bits resolving a higher-order harmonic before transmitting the primary orientation. Direct angle coding or a properly constructed PCA and product-VQ representation avoids this problem.

Under H2, the anomaly has little significance beyond a poorly chosen feature ordering.

The critical scientific distinction is whether the reversal also occurs in naturally learned representations and whether its occurrence is predictable from the distortion geometry.

---

### 4. Decisive mechanistic intervention

**Change only the angular harmonic retained in the refinement message.**

Use the same:

- Source samples and orthonormal basis.
- Four-bin quantizer and two-bit allocation.
- Exact conditional sampler.
- Brightness and contrast reconstruction.
- Random sampling budget.
- Source and reconstruction energy.

Switch the refinement coordinate between \(2\theta\) and \(4\theta\).

The analytical construction makes their reconstruction MSE identical.

Then introduce a continuous angular distortion family:

\[
D_\alpha(\theta,\hat\theta)
=
(1-\alpha)
\left[1-\cos 2(\theta-\hat\theta)\right]
+\alpha D_{\mathrm{axis}}.
\]

Changing only \(\alpha\) provides a second, independent intervention on the evaluation geometry without modifying the codec.

H1 predicts that reversal strength should follow the distortion kernel's conditional quadratic form.

---

### 5. Cheapest falsification experiment and kill condition

**CPU-first experiment**

1. Extract \(32\times32\) directional texture patches from natural images.
2. Compute structure tensors and steerable harmonic coefficients.
3. Fit a small empirical conditional distribution using training patches.
4. Test nested quantization at 32–512 bits per fixed patch group.
5. Decode with conditional resampling, conditional mean and distortion-specific Bayes actions.
6. Repeat using frozen image-encoder features and ordinary progressive PCA ordering.

No diffusion training is required initially.

**Strong equal-resource baselines**

- Calibrated posterior mean reconstruction.
- Direct Bayes estimation of the structural axis.
- PCA with product-VQ.
- Direct orientation, contrast and residual coding.
- Progressive wavelet or steerable-pyramid coding.

The direct Bayes estimator is especially important because its optimal risk should remain monotonic.

**Immediate kill condition**

Kill the applied research direction if the reversal:

- Appears exclusively in deliberately folded synthetic encoders.
- Disappears under ordinary progressive representations.
- Cannot be predicted by the distortion-kernel diagnostic.
- Is eliminated by calibration across all practically relevant operating points.

A useful initial threshold would require at least a 10% structural-risk increase over two consecutive rate increments, accompanied by decreasing reconstruction MSE and a positive image-clustered confidence interval.

---

### 6. Public dataset and ground truth

| Item | Specification |
|---|---|
| Dataset | [DIV2K — official ETH Zürich dataset page](https://data.vision.ee.ethz.ch/cvl/DIV2K/) |
| License | Academic research purposes only. Copyright remains with the original image owners. |
| Available data | 800 training and 100 validation high-resolution images |
| Independent statistical unit | Original image |
| Primary continuous metric | Squared antipodal Wasserstein distance between source and reconstructed local orientation axes |
| Secondary metric | Normalized discrepancy between local directional power spectra |

Use source-defined orientation confidence weights fixed before reconstruction. This prevents a decoder from improving its score by suppressing directional texture.

The ground truth here is a reproducible structural measurement of the original image. It does not establish the underlying three-dimensional physical orientation of photographed objects.

**One-to-two-year research line:** characterize safe posterior-sampling distortions, identify problematic representation symmetries, and develop geometry-aware conditioning strategies for diffusion, flow matching and representation autoencoders.

---

# Proposal A2 — Intermediate-Rate Dynamical Collapse

### 1. Title and three-minute scientific question

**Can transmitting more of the true source state make an otherwise optimal autoregressive decoder predict the future catastrophically worse?**

Suppose a sender compresses the current state of a moving object, physiological waveform, or evolving visual scene.

At higher rates, the decoder receives additional latent dimensions. Its current reconstruction improves. Its one-step prediction improves dramatically.

Yet after one physical cycle, the higher-rate reconstruction predicts almost the opposite state.

The proposed mechanism is that introducing a new latent dimension can create an apparent oscillatory subsystem whose dynamics are incomplete. An autoregressive decoder repeatedly evolves that incomplete subsystem.

The lowest-rate representation avoids the erroneous oscillation entirely. The highest-rate representation resolves the full dynamics. The intermediate representation suffers the largest failure.

This predicts a distinctive **nonmonotonic, intermediate-rate failure region**.

---

### 2. Sharp phenomenon and exact derivation

Consider the continuous three-dimensional source

\[
X_0\sim\mathcal N(0,I_3),
\qquad
X_{t+1}=UX_t,
\]

where \(U\) is a rotation around

\[
n=\left(\frac{\sqrt3}{2},0,\frac12\right)
\]

with rotation angle

\[
\omega=\frac{2\pi}{H}.
\]

This is a stationary and perfectly stable dynamical system.

After one complete cycle,

\[
U^H=I.
\]

The target is the first physical coordinate \(x_t\).

Consider three nested representations:

\[
Z_1=x,\qquad Z_2=(x,y),\qquad Z_3=(x,y,z).
\]

Each decoder uses the exact conditional-mean one-step predictor of its available state.

Let

\[
c=\cos\omega,\quad
s=\sin\omega,\quad
a=\frac34+\frac14c.
\]

The scalar predictor is

\[
\hat x_{t+1}=a\hat x_t.
\]

The two-dimensional predictor is

\[
\hat Z_{t+1}
=
B\hat Z_t,
\qquad
B=
\begin{bmatrix}
a&-s/2\\
s/2&c
\end{bmatrix}.
\]

These are population-optimal one-step estimators.

#### One-step distortion

\[
D_1^{(1)}=1-a^2,
\]

\[
D_1^{(2)}=1-a^2-\frac{s^2}{4}.
\]

Therefore, adding the second coordinate always improves one-step prediction whenever \(s\neq0\).

#### Full-cycle distortion

Because \(x_H=x_0\),

\[
D_H^{(1)}=(1-a^H)^2.
\]

For the two-dimensional representation,

\[
D_H^{(2)}
=
\left\|e_1^\top B^H-e_1^\top\right\|^2.
\]

Now consider increasingly fine temporal sampling.

As \(H\rightarrow\infty\),

\[
a^H\rightarrow1,
\]

while

\[
B=
I+
\frac{\pi}{H}
\begin{bmatrix}
0&-1\\
1&0
\end{bmatrix}
+O(H^{-2}).
\]

Hence

\[
B^H\rightarrow-I.
\]

Consequently,

\[
\boxed{
D_H^{(1)}\rightarrow0,\qquad
D_H^{(2)}\rightarrow4,\qquad
D_H^{(3)}=0.
}
\]

The intermediate representation learns an effective half-frequency rotation.

At precisely the moment the physical system completes a full cycle, the intermediate decoder completes half a cycle.

#### Finite-bit numerical prediction

Use four independent continuous three-dimensional source blocks, each coordinate encoded with an eight-bit Gaussian centroid quantizer. This gives genuine nested packets of 32, 64 and 96 bits.

For \(H=16\), I calculated the finite-quantization distortion using a symmetric scalar quantizer with two overload cells and 254 interior cells over \([-4,4]\).

| Packet rate | Available coordinates | One-step MSE | Full-cycle MSE |
|---:|---|---:|---:|
| 32 bits | \(x\) | 0.037780 | 0.070122 |
| 64 bits | \(x,y\) | 0.001172 | **2.638686** |
| 96 bits | \(x,y,z\) | 0.000086 | 0.000086 |

Increasing rate from 32 to 64 bits produces:

- **32.2× lower one-step MSE.**
- **37.6× higher full-cycle MSE.**

The source is continuous, the dynamics conserve energy, the predictors are calibrated, and the effect survives finite quantization.

---

### 3. Competing explanations

**H1 — Dynamical closure failure**

A reconstruction-optimal ordering of latent dimensions can expose partial dynamical modes that are unsuitable for repeated autonomous evolution.

Writing \(P\) for the retained-state projection, the key discrepancy is

\[
\boxed{
PU^HP^\top
\neq
(PUP^\top)^H.
}
\]

The left side evolves the physical system before observing it. The right side repeatedly discards unresolved variables.

The difference may grow dramatically with rollout horizon.

**H2 — Standard omitted-variable and memory effects**

The decoder is an inadequate first-order autoregressive estimator. A classical delay embedding, Kalman predictor, higher-order AR model, or direct multi-horizon regression would recover the missing temporal information.

This is a serious competing explanation. The PhD opportunity depends on showing how the source representation determines the memory and rate needed to overcome the effect.

---

### 4. Decisive mechanistic intervention

**Change only whether unresolved latent variables are retained internally during rollout.**

At 64 transmitted bits, use the same quantized observation \((x,y)\) and initialize the missing coordinate at its conditional mean.

Compare:

\[
\hat X_{t+1}^{A}=P^\top PU\hat X_t^{A},
\]

against

\[
\hat X_{t+1}^{B}=U\hat X_t^{B}.
\]

Both can execute the identical three-dimensional matrix multiplication, with a fixed mask controlling whether the unresolved coordinate is discarded after each step.

Keep constant:

- Transmitted message and quantization.
- Initial posterior mean.
- Transition model and parameters.
- Number of matrix operations.
- Source energy and communication energy.
- Prediction horizon and evaluation coordinates.

The second decoder receives no additional source information.

For the constructed system, retaining the internally generated hidden coordinate reduces full-cycle MSE to the initial quantization error.

A secondary evaluation using normalized phase error establishes whether the effect is carried by phase drift independently of output amplitude.

---

### 5. Cheapest falsification experiment and kill condition

**Stage 1 — CPU experiment on real periodic motion**

1. Select walking and stair-motion sequences from smartphone inertial data.
2. Form fixed-length past windows from the six acceleration and angular-velocity channels.
3. Fit PCA or a small linear state-space model using training participants only.
4. Encode nested groups of coefficients at 32–1,024 bits per initial window.
5. Fit one-step conditional predictors at every representation dimension.
6. Evaluate open-loop forecasts at horizons from one sample through two estimated movement periods.

Estimate the characteristic walking period from training data and freeze the horizon protocol before test evaluation.

Measure

\[
D_H(R)=
\frac{\mathbb E\|X_{t+H}-\hat X_{t+H}^{(R)}\|^2}
{\mathbb E\|X_{t+H}-\bar X\|^2}.
\]

Plot the complete rate–horizon surface.

The predicted signature is a region where

\[
\frac{\partial D_1}{\partial R}<0,
\qquad
\frac{\partial D_H}{\partial R}>0.
\]

**Stage 2 — Neural relevance**

Only after observing this effect, repeat with a frozen temporal autoencoder or a small trained latent autoregressive model. Compare reconstruction-ranked and dynamical-mode-ranked latent transmission.

**Strong equal-resource baselines**

- Calibrated one-step and direct multi-horizon posterior means.
- PCA and product-VQ.
- Direct frequency, phase, amplitude and residual coding.
- Progressive transform coding.
- Memory-matched AR, Kalman and delay-embedding predictors.

**Immediate kill condition**

Kill the broader representation hypothesis if:

1. No intermediate-rate failure occurs on held-out participants despite clear one-step improvements.
2. The failure is unrelated to the measured discrepancy between projected and full dynamics.
3. A small, fixed-memory classical estimator removes the effect across rates, sources and horizons without additional resource requirements.

A practical initial gate would require at least a 25% reduction in one-step error alongside a 50% increase in cycle-scale error, repeated across two movement categories.

---

### 6. Public dataset and ground truth

| Item | Specification |
|---|---|
| Dataset | [UCI Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human%2Bactivity%2Brecognition%2Busing%2Bsmartphones) |
| License | CC BY 4.0 |
| Source | 30 participants, six activities, 50 Hz inertial measurements |
| Independent statistical unit | Participant |
| Primary metric | Normalized multi-horizon acceleration and angular-velocity MSE |
| Secondary metrics | Dominant-frequency error, cycle phase drift, integrated spectral coherence error |

The dataset provides 128-sample windows with 50% overlap. Overlapping windows from a participant must remain within the same statistical cluster.

The measured physical signals provide continuous future ground truth without requiring semantic labels or subjective evaluation.

**One-to-two-year research line:** establish dynamical closure criteria for scalable latent representations, characterize the rate–memory–horizon trade-off, and develop progressive neural codecs that transmit dynamically complete mode groups.

This directly connects to the design of temporal RAEs, autoregressive video codecs and predictive generative semantic communication.

---

# Proposal A3 — Progressive Phase Decoherence

### 1. Title and three-minute scientific question

**Can correcting a reconstruction error destroy a physical property that the erroneous reconstruction preserved perfectly?**

Consider an evolving velocity field reconstructed by a coarse-to-fine generative codec.

At low rate, the entire reconstructed field is slightly displaced. Its pointwise reconstruction error is relatively large, but all its spatial scales are coherently displaced together.

After receiving additional information, the decoder corrects the low-frequency structure while retaining previously generated high-frequency details.

Pixel fidelity improves.

The physical energy transfer between scales can deteriorate dramatically, including a reversal in its direction.

The central scientific hypothesis is that **a shared error across scales can be physically safer than a collection of individually smaller errors**.

This is particularly relevant to progressive VQ reconstruction, cached visual autoregressive decoding and multi-scale diffusion refinement.

---

### 2. Sharp phenomenon and exact derivation

Consider the one-dimensional Burgers nonlinear term:

\[
\frac{\partial u}{\partial t}
=
-u\frac{\partial u}{\partial x}.
\]

Use the continuous two-scale field

\[
u(x)=A\cos(kx)+B\sin(2kx).
\]

Define the energy transfer out of the low-frequency mode through the nonlinear term:

\[
\Pi_k
=
-\left.
\frac{d}{dt}
\frac12\langle u_L^2\rangle
\right|_{\mathrm{nonlinear}}.
\]

For this field,

\[
\Pi_k
=
-\frac12
\left\langle
(\partial_xu_L)u^2
\right\rangle
=
\frac{kA^2B}{4}.
\]

Now reconstruct the two scales with different spatial displacements:

\[
\hat u(x)
=
A\cos(k(x-\delta_L))
+
B\sin(2k(x-\delta_H)).
\]

Direct integration gives

\[
\boxed{
\hat\Pi_k
=
\Pi_k\cos\left(2k(\delta_L-\delta_H)\right).
}
\]

Meanwhile, reconstruction MSE is

\[
\boxed{
D=
A^2[1-\cos(k\delta_L)]
+
B^2[1-\cos(2k\delta_H)].
}
\]

#### Reversal under progressive refinement

Start with a coherent displacement

\[
\delta_L=\delta_H=\frac{\pi}{2k}.
\]

Then

\[
D_{\mathrm{coarse}}=A^2+2B^2,
\]

but

\[
\hat\Pi_{\mathrm{coarse}}=\Pi_k.
\]

The energy transfer is exactly correct.

Now send a low-frequency refinement that corrects \(\delta_L\) to zero while the high-frequency reconstruction remains cached.

The new error is

\[
D_{\mathrm{refined}}=2B^2,
\]

and

\[
\hat\Pi_{\mathrm{refined}}=-\Pi_k.
\]

For \(A=1\) and \(B=0.25\):

| Quantity | Coarse reconstruction | Refined reconstruction |
|---|---:|---:|
| MSE | 1.125 | 0.125 |
| Reconstruction energy | Identical | Identical |
| Power spectrum | Exact | Exact |
| Relative flux error | 0% | **200%** |

A ninefold MSE improvement has reversed the physical energy transfer.

#### Equal-MSE, equal-spectrum counterexample

Let

\[
d=\frac{\pi}{4k}.
\]

Compare two reconstructions:

\[
(\delta_L,\delta_H)=(d,d)
\]

and

\[
(\delta_L,\delta_H)=(d,-d).
\]

Since cosine is even, both have exactly the same:

- Reconstruction MSE.
- Error power at each frequency.
- Total reconstructed energy.
- Individual Fourier magnitudes.

However,

\[
\hat\Pi_k^{A}=+\Pi_k,
\qquad
\hat\Pi_k^{B}=-\Pi_k.
\]

Even perfect second-order spectral error measurements cannot distinguish the two failure modes.

#### Finite-rate prediction

Consider a uniformly distributed translation encoded initially with four bits, then refined to six bits using nested uniform quantization.

For \(k=8\), the displacement between the old and new quantizer centers takes four equally likely values:

\[
\Delta\in
\left\{-\frac{3\pi}{64},
-\frac{\pi}{64},
\frac{\pi}{64},
\frac{3\pi}{64}\right\}.
\]

If only the low-frequency scale is updated,

\[
\frac{\hat\Pi_k}{\Pi_k}
=
\cos(16\Delta).
\]

Therefore,

\[
\boxed{
\mathbb E\left[
\left(\frac{\hat\Pi_k-\Pi_k}{\Pi_k}\right)^2
\right]=1.5.
}
\]

The direction of transfer reverses for half the translation cells.

I independently verified the expected normalized squared error numerically, obtaining 1.498.

The same construction can operate within a 128-to-130-bit field packet containing 124 fixed shape-coefficient bits and four-to-six translation bits, or a 512-to-520-bit packet comprising four independent field blocks.

The crucial question is whether naturally occurring progressive codecs generate comparable cross-scale phase inconsistencies without explicitly separating translation parameters.

---

### 3. Competing explanations

**H1 — Cross-scale physical coherence**

The physically relevant information is encoded in relative phase relationships among interacting modes.

For general Fourier interactions, it is the phase combination

\[
\phi_p+\phi_q-\phi_{p+q}
\]

that governs a triad's nonlinear interaction.

A coherent translation preserves this combination exactly. Independently correcting scales can destroy it.

Under H1, distortion ordering by individual coefficient importance systematically overlooks interaction information.

**H2 — Ordinary misregistration or stale decoder states**

The effect is a straightforward implementation defect. The decoder should simply transport the fine-scale residual whenever the coarse coordinate frame changes.

Standard motion compensation, direct shift coding, phase-aware transform coding, or residual rewarping might solve the entire problem.

This is the strongest challenge to A3 and should be investigated before training a generative model.

---

### 4. Decisive mechanistic intervention

**Change only the cross-scale correlation of displacement errors.**

For each frozen decoded field, apply two matched perturbations:

\[
\begin{aligned}
A:&\quad(\delta_L,\delta_H)=(d,d),\\
B:&\quad(\delta_L,\delta_H)=(d,-d).
\end{aligned}
\]

Use identical:

- Transmitted packet.
- Fourier amplitudes.
- Per-band displacement magnitude.
- Source energy.
- Decoder parameters and sampling seed.
- Number of Fourier operations.

For general imperfect real reconstructions, evaluate both global signs of each perturbation and average. This matches the source-relative expected error power at every frequency between conditions.

The only manipulated variable is the correlation of phase perturbations across scales.

The primary measurement is physical flux distortion. A secondary measurement is the deviation of triadic phase relationships.

If the mechanism generalizes, flux distortion should track the latter even after conditioning on MSE and spectral error.

---

### 5. Cheapest falsification experiment and kill condition

**CPU-first experiment**

1. Select a subset of 1D Burgers trajectories at one viscosity.
2. Extract velocity snapshots and compute Fourier coefficients.
3. Construct progressive low-to-high-frequency and magnitude-ranked codecs at 32, 64, 128, 256, 512 and 1,024 bits per snapshot.
4. Compare ordinary progressive decoding, cached residual refinement, and phase-coherent residual updates.
5. Apply the matched displacement intervention.
6. Measure the full nonlinear energy flux across several fixed cutoffs.

For a low-pass operator \(P_{\leq K}\), use

\[
u_{\leq K}=P_{\leq K}u
\]

and evaluate

\[
\Pi_K(u)=
\left\langle
u_{\leq K}
P_{\leq K}(u\partial_xu)
\right\rangle.
\]

Use de-aliased spectral products and identical numerical differentiation for original and reconstructed fields.

Define the aggregate normalized error

\[
D_{\mathrm{flux}}
=
\frac{
\sum_K\mathbb E[
(\Pi_K(\hat u)-\Pi_K(u))^2]
}{
\sum_K\mathbb E[\Pi_K(u)^2]
}.
\]

This avoids unstable per-sample division when the reference flux is near zero.

**Strong equal-resource baselines**

- Conditional mean field and separately calibrated conditional mean flux.
- PCA with product-VQ.
- Direct Fourier amplitude and phase residual coding.
- Direct displacement coding with residual rewarping.
- Standard embedded wavelet and progressive spectral coding.

**Immediate kill condition**

Kill this direction if:

- The reversal disappears when evaluating full flux over realistic multi-mode fields.
- Naturally generated refinement errors lack sufficient cross-scale phase incoherence.
- Matched power-spectrum interventions cause negligible flux differences.
- Simple residual transport completely removes the effect across heterogeneous fields at negligible cost.

A first experimental gate would require at least a 20% median reduction in MSE accompanied by a 25% increase in aggregate flux error under an unmodified progressive codec.

---

### 6. Public dataset and ground truth

| Item | Specification |
|---|---|
| Dataset | [PDEBench — official University of Stuttgart DaRUS record](https://darus.uni-stuttgart.de/dataset.xhtml?persistentId=doi%3A10.18419%2FDARUS-2986&version=4.0) |
| License | CC BY 4.0 |
| Initial subset | 1D Burgers equation, fixed viscosity such as 0.001 or 0.01 |
| Independent statistical unit | Independently initialized simulation trajectory |
| Primary continuous metric | Normalized nonlinear spectral energy-flux error |
| Secondary metrics | Bispectral phase error, dissipation-rate error, short-horizon physical rollout error |

Use entire trajectories for partitioning and statistical resampling. Multiple snapshots from a trajectory are correlated observations.

The dataset supplies simulation-derived velocity fields. The physical quantities are computed directly from those fields using a fixed numerical operator.

**One-to-two-year research line:** develop interaction-aware rate allocation, phase-coherent progressive representations and generative multi-scale decoders whose refinement preserves nonlinear physical relationships.

---

# Comparative assessment

The following scores represent my research judgment, ahead of real-data validation.

| Criterion | A1 — Posterior geometry | A2 — Dynamical collapse | A3 — Phase coherence |
|---|---:|---:|---:|
| Counterintuitive strength | 9.5/10 | **10/10** | 9/10 |
| Analytical sharpness | **10/10** | **10/10** | 9.5/10 |
| Connection to generative representation learning | 9.5/10 | 9.5/10 | 9/10 |
| Real-data accessibility | 9/10 | **10/10** | 8/10 |
| Resistance to mundane explanations | 8/10 | **8.5/10** | 6.5/10 |
| Potential for a general scientific theory | **10/10** | 9.5/10 | 8/10 |
| PhD sustainability | 9/10 | **9.5/10** | 8/10 |

## What makes these genuinely distinct?

| | A1 | A2 | A3 |
|---|---|---|---|
| Failure occurs in | Posterior decision geometry | Repeated latent evolution | Nonlinear scale interactions |
| Essential mathematical object | Distortion kernel | Projected transition operator | Fourier phase triad |
| Can survive an exact posterior sampler? | Yes | One-step conditional calibration is insufficient | Depends on cross-scale posterior coupling |
| Can survive matched reconstruction MSE? | Yes | Possible, but unnecessary for the demonstrated reversal | Yes, including matched error spectra |
| Most dangerous classical competitor | Task-specific Bayes action | Memory-augmented state estimation | Residual transport |
| Main future architecture | Geometry-aware generative decoder | Dynamically closed progressive latent codec | Phase-coherent multi-scale generator |

## Recommended research priority

### First priority — A2

The most compelling question is:

> Why can a representation that reveals substantially more of the true physical state become substantially less predictive of that state's future?

Its analytical example is unusually strong because the source is stable, the decoder is population-optimal for one-step prediction, and the higher-rate failure is quantitatively large.

It also exposes a concrete architectural issue for autoregressive generative communication: the relationship between transmitted latent dimensions and internally retained generative state.

### Second priority — A1

A1 has the clearest potential for a general theory of posterior-sampling semantic distortion. Its central result could apply across directional textures, unordered geometric structures, symmetry-invariant representations and spatial distributions.

Its main risk is that useful real-world distortions may rarely exhibit the necessary posterior geometry under ordinary encoders.

### Third priority — A3

A3 is exceptionally attractive as a rapid experimental investigation because its intervention controls almost everything normally confounded in generative compression.

Its survival depends on demonstrating residual phase-coupling failures that remain after competent classical registration and progressive coding.

---

**Final assessment:** All three constructions establish actual mathematical reversals under continuous metrics. Their empirical prevalence, practical importance and literature-level novelty remain unverified under the cleanroom constraint. I would run the three inexpensive falsification experiments before committing resources to any large-scale model training.