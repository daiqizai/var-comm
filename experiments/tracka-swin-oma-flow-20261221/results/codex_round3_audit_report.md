# Round-3 Associate Editor Re-Audit — Swin-OMA-Flow

**Target journals:** IEEE TWC / IEEE TCCN  
**Package:** Phase-3 Track-A  
**Editorial recommendation:** **Proceed with LaTeX manuscript drafting, subject to targeted corrections before submission.**

Phase-3 represents a substantial improvement over Round 2. The calibration contamination is resolved, the gated frontend delivers convincing improvements under nonlinear saturation, the matched perceptual controls materially strengthen the experimental design, and the quantitative tables are consistent with the formal JSON.

However, **I would not certify complete audit closure yet.** Three consequential issues remain:

1. The checkpoint loader is still demonstrably fail-open for incompatible ablations.
2. The BPG latency benchmark does not complete the claimed byte round-trip for either benchmark image.
3. The guide understates statistically unfavorable results for FullFlow relative to DirectRefiner and contains several remaining numerical discrepancies.

These are sufficiently localized that I would authorize manuscript drafting now.

---

# 1. Independent verification scope

I inspected the Round-2 audit, the revised master guide, all six requested Python files, the Phase-3 results JSON, both accessible archival checkpoints and all six regenerated PNGs.

All computational checks used the requested interpreter:

`/mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python`

Python 3.10.12, PyTorch 2.11.0+cu128, CPU execution.

**No files were modified.** Tests requiring filesystem writes were adapted to run in memory.

### Verification results

| Independent check | Result |
|---|---|
| Fresh JSON-to-Markdown table reconstruction | **109/109 rows identical** |
| Bootstrap CI means and interval consistency | **450/450 passed** |
| Training pixel SHA-256 overlap | **0/200** |
| Validation pixel SHA-256 overlap | **0/200** |
| Calibration pixel SHA-256 overlap | **0/200** |
| Reconstructed training/validation ID overlap | **0/200 each** |
| Calibration ID overlap | **0/200** |
| Gaussian pilot normalization and RNG isolation | Passed |
| Zero-residual LMMSE initialization | **Maximum difference 0.0** |
| Isolated uncertainty gradient leakage | **None** |
| Isolated FM velocity gradient | Nonzero |
| Shared Stage-1B initialization | **267/267 tensors identical** |
| DirectRefiner versus FullFlow total parameters | **Exactly equal** |
| Archived checkpoint finiteness | Passed |
| Archived probe geometry versus JSON | Passed |
| Frame packing and puncturing | 12/12 configurations passed |
| CAZAC all-lag sidelobes | Passed |
| NR LDPC noiseless round-trips | **108/108 passed** |
| Archived α=0 standalone equivalence | Passed at all three rates tested |
| PNG resolution and integrity | 6/6 passed |
| In-memory pixel-exact figure reproduction | **5/5 quantitative figures passed** |
| A4 digital transmission CPU reproduction | Both displayed outages reproduced |
| Incompatible checkpoint rejection | **Failed** |
| BPG latency byte round-trip | **Failed** |
| Complete prose numerical parity | **Failed** |

### Verification limitation

As anticipated, the sandbox cannot access the eight lossless FP32 checkpoints under the host `/dev/shm` path. I used the two accessible mixed-precision archives, the actual vendor Swin implementation, upstream datasets, cached BPG bitstreams and compiled NR decoder.

I therefore verified the computational mechanisms and archived evidence independently, but could not reproduce the complete GPU training campaign, A800 timings, every A4 neural reconstruction or the original bootstrap distributions from raw per-image measurements.

---

# 2. Seven-defect Round-3 closure scorecard

| Round-2 defect | Round-3 verdict | Remaining severity |
|---|---|---|
| (a) Gaussian Hua-ICL and matched perceptual baseline | **Pass with attribution qualification** | Low–medium |
| (b) Gated LMMSE anchor, detached uncertainty and MSE convergence | **Implementation passes, claims need correction** | Medium |
| (c) Matched DirectRefiner versus FullFlow | **Parameter parity passes, attribution partial** | High scientific importance |
| (d) Training, validation and calibration disjointness | **Fully closed** | None for current cohort |
| (e) Pre-constructor seeding and checkpoint verification | **Seeding passes, loader fails** | High |
| (f) Six-figure integrity | **Substantially closed, BPG timing fails** | High for timing claim |
| (g) Guide-to-JSON numerical consistency | **Tables pass, prose partial** | Medium |

The research direction is now considerably more defensible. The remaining weaknesses concern reproducibility, precise attribution and evidence presentation.

---

# 3. Detailed defect verification

## 3.1 Defect A — Hua-ICL Gaussian and matched perceptual controls

**Verdict: Pass with attribution qualification.**

Relevant implementation:

- `oma_v2_models.py:353–375, 420–473`
- `run_phase12_train_and_eval.py:947–968, 1057–1085`

### Gaussian pilot implementation

The revised implementation correctly constructs complex Gaussian pilots with per-frame normalization:

\[
p_{b,r}=
\frac{g_{b,r}}
{\sqrt{\frac{1}{16R}\sum_{b,r}|g_{b,r}|^2}}.
\]

My CPU measurements were:

| Pilots/subband | Maximum pilot power error | Evaluation RNG isolation |
|---:|---:|---|
| 1 | \(2.38\times10^{-7}\) | Passed |
| 2 | \(1.19\times10^{-7}\) | Passed |
| 4 | \(1.19\times10^{-7}\) | Passed |
| 8 | \(2.38\times10^{-7}\) | Passed |

Repeated evaluation calls reproduce the pilot tensors without advancing the global channel-noise RNG.

The Gaussian pilot defect identified in Round 2 is resolved.

### Remaining literature-attribution qualification

The [Hua et al. paper, Sections II-B and VI](https://arxiv.org/pdf/2512.01567) describes normalized Gaussian pilots and a masked decoder-only GPT-2-family ICL denoiser with two attention layers, four heads and 64-dimensional embeddings.

The current implementation uses:

| Component | Published Hua method | Track-A adaptation |
|---|---|---|
| Gaussian pilots | Yes | Yes |
| Attention architecture | Masked decoder-only | Bidirectional Transformer encoder |
| Attention layers | 2 | 3 |
| Embedding dimension | 64 | 128 |
| Explicit LMMSE initialization | No | Yes |
| Processing context | MIMO ICL prompts | Subband-local pilot and payload sequence |
| Backbone | Published DeepJSCC implementation | Fixed-support SwinJSCC |

The local comparator is a credible and relatively strong adaptation. Its results cannot establish superiority over the exact published Hua system.

**Recommended manuscript label throughout:**

> Hua-inspired subband ICL with normalized Gaussian pilots.

Figure A1 already uses an appropriate adaptation label. The master guide should consistently follow it.

### Matched perceptual baseline

The revised `Hua_ICL_Perceptual_Flow` is a meaningful control. It receives the same instantiated Flow architecture, Rank-24 decoder LoRA, latent adapter and perceptual training objective.

The principal difference is conditioning. HuaFlow uses static learned operator tokens while FullFlow uses projected OMA operator tokens.

The matched-head evidence is genuinely useful:

| Channel | FullFlow − HuaFlow PSNR | FullFlow − HuaFlow LPIPS |
|---|---:|---:|
| C1 AWGN | +0.042 dB | −0.0004 |
| C2 Rapp | **+0.418 dB** | **−0.0087** |
| C3 Middleton | −0.043 dB | **−0.0029** |
| C4 I/Q | **−0.327 dB** | **+0.0054** |
| C5 Multipath | **+0.131 dB** | **−0.0083** |

The C2 and C5 advantages are defensible. C3 presents a distortion–perception tradeoff. C4 favors HuaFlow.

### Remaining experimental qualification

`make_gaussian_pilots_batch()` resets its evaluation generator from the same seed on every invocation. Consequently, the five Kodak channel draws repeat the same Gaussian pilot bank for corresponding batch positions.

This is acceptable for a shared deterministic pseudorandom pilot protocol. It limits claims about average performance over independent Gaussian pilot realizations.

A supplementary pilot-seed sensitivity check would strengthen the low-pilot-budget claim.

---

## 3.2 Defect B — Gated LMMSE frontend and pure-MSE convergence

**Verdict: Core implementation passes. The universal LMMSE-floor claim fails.**

### B1. Exact zero-residual initialization passes

The frontend implements

\[
\hat s =
\hat s_{\mathrm{LMMSE,lin}}
+
g_{\mathrm{frame}}g_{\mathrm{sym}}
\Delta s_\theta.
\]

The final residual projection has zero weights and biases at initialization.

I independently compared the frontend output against `subband_robust_lmmse_var()` using identical pilot and payload observations.

| Pilots/subband | Maximum absolute difference |
|---:|---:|
| 1 | 0.0 |
| 2 | 0.0 |
| 4 | 0.0 |
| 8 | 0.0 |

The unclipped anchor is implemented correctly. Internal clipped features do not replace the linear anchor in the final addition.

### B2. Detached uncertainty supervision passes

Using the trained archival frontend and a full Swin forward pass, I differentiated `unc_loss` alone against every trainable parameter.

| Diagnostic | Measured result |
|---|---:|
| Isolated uncertainty loss | 0.094728 |
| Maximum channel-readout output-weight gradient | 0.215820 |
| Maximum symbol-readout output-weight gradient | 0.021243 |
| Encoder gradient from uncertainty supervision | `None` |
| Equalizer gradient from uncertainty supervision | `None` |
| Other non-readout parameter gradients | **None** |

The `.detach()` boundaries and detached error targets are correct.

The label **supervised error-magnitude prediction** is also scientifically appropriate.

### B3. Warmup and pure-image-MSE convergence

`run_phase12_train_and_eval.py:407–449` implements

\[
w_{\mathrm{sym}}(t)
=
0.12\max\left(0,1-\frac{t}{704}\right).
\]

The symbol coefficient reaches zero at step 704. The final 1,496 steps are unquestionably free of symbol-loss gradients.

The full optimized loss remains

\[
\mathcal L =
\mathcal L_{\mathrm{image\text{-}MSE}}
+w_{\mathrm{sym}}\mathcal L_{\mathrm{sym}}
+0.06\mathcal L_{\mathrm{unc}}.
\]

Because the uncertainty branch is detached, the reconstruction backbone receives pure image-MSE supervision after warmup.

**One technical qualification remains.** Global gradient clipping is applied jointly to reconstruction and uncertainty parameters. When clipping activates, the uncertainty-gradient norm can indirectly change the reconstruction-gradient scaling.

This does not invalidate the isolated-gradient test. It means that completely independent optimization trajectories are not mathematically guaranteed.

For maximum rigor, clip readout and reconstruction gradients separately.

The archived Stage-1A manifest confirms:

- Seed `20261234`
- Total steps `2200`
- Warmup steps `704`

### B4. Actual empirical performance

These are the independently checked Kodak24 paired PSNR differences, using the formal JSON.

| Channel | Det − Subband-LMMSE | Det − 1-Ring ZC OMA | Det − Hua Gaussian |
|---|---:|---:|---:|
| C1 AWGN | **+0.020** [+.012, +.029] | **+0.035** [+.024, +.046] | +0.006 [−.003, +.016] |
| C2 Rapp | **+0.469** [+.412, +.527] | **+0.285** [+.251, +.320] | **+0.345** [+.287, +.400] |
| C3 Middleton | **+0.105** [+.067, +.139] | **+0.037** [+.018, +.059] | **−0.050** [−.083, −.016] |
| C4 I/Q | **+0.261** [+.176, +.363] | **+0.093** [+.061, +.131] | **−0.336** [−.470, −.222] |
| C5 Multipath | **−0.032** [−.054, −.008] | −0.002 [−.024, +.019] | **+0.119** [+.073, +.166] |

All entries are in dB. Bold differences have nominal paired 95% intervals excluding zero.

This is a strong improvement over Round 2.

| Comparator | Significant wins | Inconclusive | Significant losses |
|---|---:|---:|---:|
| Subband-LMMSE | 4 | 0 | 1 |
| Same-architecture 1-Ring ZC | 4 | 1 | 0 |
| Hua Gaussian | 2 | 1 | 2 |
| Hua ZC | 1 | 1 | 3 |

### Critical remaining overclaim — the LMMSE floor

Guide lines 7, 25, 41 and 161 and the model-file introductory documentation overstate this property.

On C5:

\[
\Delta \mathrm{PSNR}=-0.031521\text{ dB},
\qquad
95\%\mathrm{CI}=[-0.054118,-0.007728].
\]

The loss is practically small, but statistically detectable under the reported bootstrap.

The gate architecture guarantees the initialization property. Training can subsequently move the solution below the anchor.

Also, in an independent exploratory CPU check on 24 ImageNet images using the archived frontend, I observed the following mean gates:

| Channel | Frame gate | Combined frame-symbol gate |
|---|---:|---:|
| AWGN | 0.946 | 0.480 |
| Rapp | 0.939 | 0.528 |
| Middleton | 0.970 | 0.597 |
| I/Q | 0.953 | 0.481 |
| Multipath | 0.975 | 0.504 |

The frame gate remains high across these conditions. This diagnostic does not establish the guide's proposed mechanism of automatically shutting off nonlinear corrections on near-linear channels.

**Recommended replacement:**

> The zero-initialized residual preserves the linear LMMSE estimate at initialization. After training, OMA improves mean PSNR over Subband-LMMSE in four canonical conditions, with a small 0.032 dB reduction under multipath mismatch.

This wording is considerably stronger scientifically than claiming a guaranteed performance floor.

---

## 3.3 Defect C — DirectRefiner versus two-step Flow

**Verdict: Exact total parameter parity passes. The narrative still requires revision.**

### C1. Independent parameter reconstruction

I instantiated the actual vendor Swin architecture and all three perceptual configurations.

| Model | Total parameters | Stage-1B trainable parameters |
|---|---:|---:|
| OMA-A1 ZC | 34,432,807 | — |
| OMA-A2 Det | 34,433,063 | — |
| Hua-ICL + Flow | 40,520,819 | 6,903,904 |
| OMA DirectRefiner | **41,374,407** | 6,903,904 |
| OMA FullFlow | **41,374,407** | 6,939,808 |

The DirectRefiner and FullFlow total parameter counts are exactly equal.

The Stage-1B trainable parameter counts differ by **35,904**, approximately 0.52% of the trainable head.

This results from enabling `op_flow_proj` for FullFlow and enabling the dummy tokens for DirectRefiner.

The guide's exact count of `41,374,406` is incorrect by one parameter for both models.

### C2. DirectRefiner is a genuine control

`oma_v2_models.py:927–977` implements a single-pass residual prediction:

\[
\hat z_1=z_0+v_\theta(z_0,0,\ldots).
\]

It has zero ODE integration steps, one neural network evaluation, no FM supervision, the same latent adapter and decoder LoRA.

The competing FullFlow system has two inference velocity evaluations and FM supervision.

I independently confirmed a nonzero isolated FM gradient on the trained archival model:

\[
\max |\nabla_{W_{\mathrm{out}}}\mathcal L_{\mathrm{FM}}|
=0.007707.
\]

### C3. The scientific result favors DirectRefiner on LPIPS

This is the most important remaining manuscript-positioning issue.

| Channel | FullFlow − Direct LPIPS ↓ | Paired 95% CI | Interpretation |
|---|---:|---:|---|
| C1 | +0.001674 | [+0.000837, +0.002509] | Direct better |
| C2 | +0.000794 | [−0.000302, +0.001869] | Inconclusive |
| C3 | +0.001795 | [+0.000439, +0.003223] | Direct better |
| C4 | +0.002006 | [+0.000778, +0.003236] | Direct better |
| C5 | +0.000464 | [−0.001098, +0.001944] | Inconclusive |

**DirectRefiner achieves lower mean Kodak LPIPS in all five canonical conditions.** Three differences exclude zero.

The PSNR results similarly favor DirectRefiner significantly on C2, C3 and C4.

| Channel | FullFlow − Direct PSNR |
|---|---:|
| C1 | −0.0034 dB |
| C2 | **−0.0352 dB** |
| C3 | **−0.0210 dB** |
| C4 | **−0.0270 dB** |
| C5 | +0.0034 dB |

The guide correctly acknowledges that the LPIPS differences are small. However, omitting their consistent direction and statistically unfavorable intervals remains editorially problematic.

### C4. The Top-1 advantage is inconclusive

Guide line 163 highlights the +1.0 percentage-point advantage on C2 and C3.

The corresponding intervals are:

| Channel | FullFlow − Direct Top-1 | 95% CI |
|---|---:|---:|
| C2 | +1.0 pp | [−2.0, +4.0] |
| C3 | +1.0 pp | [−1.0, +3.0] |

Neither supports statistical superiority.

### C5. Remaining control-variable confounding

The compared implementations differ simultaneously in:

- FM supervision.
- Number of velocity evaluations.
- Operator-token conditioning.
- Uncertainty conditioning.
- Active trainable parameters.
- Training sample sequence.

The last difference arises because DirectRefiner skips the NumPy NFE draw at `run_phase12_train_and_eval.py:540`. Despite the shared initialization seed, subsequent random minibatches diverge.

I reproduced this directly from the training sampler.

The experimental result supports the value of **conditional latent refinement with perceptual training and decoder LoRA**. It does not isolate an incremental advantage from multi-step flow matching.

### Editorial recommendation

Keep both systems. Present DirectRefiner prominently, including its favorable outcomes.

A defensible manuscript statement would be:

> The parameter-matched direct refiner achieves slightly lower mean LPIPS across the five canonical channels. The two-step flow variant provides competitive reconstruction quality and stable operation over a range of integration steps. The main perceptual improvement is attributable to the jointly trained latent refinement and decoder-adaptation framework.

If the paper's primary novelty remains operator-guided flow, an additional control with identical conditioning and a shared minibatch schedule is needed.

If the paper centers on structured probing and controllable latent refinement, this additional experiment is optional.

---

## 3.4 Defect D — Dataset disjointness

**Verdict: Fully closed for the evaluated cohort.**

The previous 10/200 calibration contamination has been eliminated.

I executed `load_imagenet_ext200(200)` and independently hashed all supplied reference tensors.

I also reconstructed the original training and validation sample IDs from the upstream shard-selection algorithm, verifying every reconstructed sample against its corresponding saved `.npy` row.

| Reference set | Images audited | Pixel SHA-256 intersection | Stored ID intersection |
|---|---:|---:|---:|
| `train_15k.npy` | 15,500 | **0/200** | **0/200** |
| `val_500.npy` | 500 | **0/200** | **0/200** |
| `calibration48.npz` | 48 | **0/200** | **0/200** |
| `template.json` calibration IDs | 48 | Same calibration pixels | **0/200** |

Additional checks:

- All 200 test hashes are unique.
- All 200 test IDs are unique.
- The calibration ID sets in `template.json` and `calibration48.npz` agree exactly.
- Every reconstructed training and validation sample matches its saved pixel tensor.

The current zero-overlap statement is supported.

### Minor reproducibility improvement

`formal_common.py:408–443` explicitly excludes calibration hashes and IDs, while the evaluation assertion at `run_phase12_train_and_eval.py:934–938` checks calibration hashes only.

Training and validation disjointness therefore depends on the source cohort remaining unchanged.

For archival robustness, persist a dataset manifest with all 200 selected IDs and hashes and check the three intersections automatically during evaluation.

This is a reproducibility improvement. It does not invalidate the current cohort.

---

## 3.5 Defect E — Seeding and checkpoint validation

### E1. Pre-constructor seeding passes

`build_seeded_codec()` correctly seeds PyTorch, CUDA and NumPy before construction.

My independently instantiated A1 and A2 models had identical shared initial tensors. Their only differing state entry was the intended `oma.probe_bank`.

The Stage-1B reference initialization copying also works.

| Configuration | Identical reference-head tensors |
|---|---:|
| FullFlow | 267/267 |
| DirectRefiner | 267/267 |
| HuaFlow | 267/267 |

The previous initialization-order defect is resolved.

One remaining code-quality defect is the following assertion:

```python
assert torch.equal(cur_sd[k].cpu(), v) or True
```

It can never fail. The subsequent `copy_()` works correctly, so this did not prevent initialization parity in my test. Replace the assertion with an actual post-copy equality check.

### E2. Checkpoint loader still fails closedness tests

**Verdict: Fail.**

`oma_v2_models.py:1067–1097` checks missing keys, tensor shapes and finiteness.

Those are useful improvements. However, I tested incompatible and malformed checkpoint cases using the real archival payloads with in-memory substitutions.

| Test | Required behavior | Actual behavior |
|---|---|---|
| Ordinary missing learned key | Reject | Rejected |
| Missing manifest | Reject | **Accepted** |
| Incorrect training seed | Reject | **Accepted** |
| Learned probe bank falsely declared unchanged | Reject | **Accepted** |
| A2 learned-probe base into A1 fixed-ZC model | Reject | **Accepted** |
| FullFlow head into DirectRefiner | Reject | **Accepted** |
| OMA FullFlow head into HuaFlow | Reject | **Accepted** |

This is a genuine reproducibility defect.

The last two failures are particularly important because the models deliberately share compatible tensor shapes.

A wrong head can therefore load successfully while silently changing the scientific meaning of an experiment.

The current architecture checks are insufficient because:

- `manifest` is optional.
- Head-only checkpoints bypass variant checks.
- `flow_guidance` is unchecked.
- `fixed_zc_probes` is unchecked.
- Training seed and schedule are unchecked.
- `unchanged_base_keys` is trusted without validating membership and equality against the original backbone.
- Cached training returns immediately without validating the requested experiment configuration.

### Required correction

Require an explicit checkpoint role and expected manifest. Validate:

1. Variant, probe configuration and flow guidance.
2. Head-only versus base checkpoint role.
3. Expected seed, training steps and relevant schedule parameters.
4. Exact tensor-key coverage.
5. Unchanged tensors against the official base state.
6. Base checkpoint identity for separately saved heads.
7. Tensor shapes, finiteness and declared counts.

Use explicit validation exceptions for these mandatory checks.

### E3. Existing archive integrity

The two accessible archives themselves passed structural and finiteness checks.

| Archive | Saved tensors | Unchanged base tensors | Finite |
|---|---:|---:|---|
| A2 Det | 455 | 148 | Yes |
| FullFlow head | 267 | 0 | Yes |

All 148 omitted base tensors matched the original pretrained state in my reconstruction.

The archive evidence does not indicate actual checkpoint corruption. The problem is the loader's inability to prevent future or accidental configuration mismatches.

### E4. α=0 identity

Using the archived A2 and FullFlow weights and matched Rapp draws:

| Rate | Maximum absolute reconstruction difference |
|---|---:|
| \(k=32\) | 0.0 |
| \(k=64\) | 0.0 |
| \(k=96\) | 0.0 |

The functional bypass is verified on the tested CPU execution path.

The A5 endpoints and A7 NFE=0/2 entries also agree with the corresponding A4 results at the stored precision.

---

# 4. Six-figure integrity audit

All six PNGs passed integrity verification and contain 599.9988 DPI metadata, consistent with the requested 600 DPI export.

| Figure | Pixel dimensions | Verdict |
|---|---:|---|
| A1 | 3826 × 2875 | Pass |
| A2 | 4089 × 1873 | Pass |
| A3 | 3767 × 1710 | Pass with correlation disclosure correction |
| A4 | 3511 × 2246 | Unified digital protocol passes |
| A5 | 3727 × 1958 | Pass |
| A6 | 3783 × 1847 | Render passes, associated BPG timing claim fails |

I independently rendered A1, A2, A3, A5 and A6 from the current JSON into memory.

**Every RGBA pixel of all five regenerated figures matched the corresponding workspace PNG.**

This provides strong evidence that the quantitative PNGs are current and generated from the supplied formal results.

## Figure A1 — Main comparison

**Pass.**

The plot correctly incorporates:

- Gaussian Hua-ICL.
- Matched HuaFlow.
- Official fixed-support Swin.
- Subband-LMMSE.
- BPG + NR LDPC.
- Both OMA operating modes.

The figure also visibly retains unfavorable results for the proposed system, including Official Swin's strong clean-AWGN performance.

One editorial improvement would be to distinguish the matching hatch patterns in the legend for grayscale publication.

## Figure A2 — PSNR confidence intervals and probe geometry

**Pass.**

The previous mixed-unit CI problem is resolved.

Panel (a) contains same-unit paired PSNR differences. Panel (b) includes the six intended variants. Panel (c) uses the actual learned 64-symbol probe geometry.

Independent reconstruction from the saved JSON coordinates gives:

\[
E[|p|^2]=0.99999986.
\]

| Ring | Reconstructed mean radius |
|---|---:|
| R1 | 0.40613 |
| R2 | 0.77765 |
| R3 | 1.10898 |
| R4 | 1.41428 |

The maximum absolute coordinate discrepancy between the archival frontend's normalized probes and the rounded JSON geometry was approximately \(5.01\times10^{-6}\).

The figure is scientifically sound.

The paper should describe this as **learned approximately concentric probe geometry**. The implementation initializes ring structure and learns individual complex coordinates. It does not enforce exact shared radii throughout optimization.

## Figure A3 — Impulse tracking and held-out PCA

**Verdict: Major previous defect closed. Minor new disclosure correction required.**

### PCA verification

`run_phase12_train_and_eval.py:636–657` correctly separates fitting and evaluation.

| Component | Verified protocol |
|---|---|
| Channel families | 5 |
| Samples per family | 200 |
| PCA/ridge training | 120 per family |
| Held-out evaluation | 80 per family |
| Total held-out predictions | 400 |
| Plotted held-out points | 45 per family |
| Ridge classification accuracy | 94.75% |
| Two-PC explained variance | 89.41% |

PCA centering and the SVD use the training subset. Held-out points are subsequently projected.

This resolves the serious Round-2 leakage problem.

The 94.75% classification accuracy belongs to the full 192-dimensional operator representation. The plotted two-PC projection is a visualization.

### Impulse correlation mismatch

The revised JSON contains three distinct correlations.

| Statistic | Value |
|---|---:|
| Selected 160-symbol window, raw noise | **0.6584** |
| Selected window, noise clipped at 2.5 | **0.5924** |
| Full 4,032-symbol frame, clipped noise | **0.3927** |

I independently reconstructed the first two from the stored trace arrays, obtaining approximately 0.65846 and 0.59244.

Figure A3 currently plots the raw noise amplitude after maximum normalization, while its title reports the clipped correlation.

These are different statistics.

**Required correction:** Either plot the clipped noise trace or explicitly label the reported correlations as clipped-amplitude correlations.

Also disclose that the 160-symbol window was selected by maximizing observed noise standard deviation over candidate windows. The revised figure already identifies it as a peak-variance window, which is appropriate.

The evidence supports moderate local error tracking. It does not establish posterior calibration.

## Figure A4 — Unified full-resolution BPG visual plate

**Pass for the principal Round-2 protocol defect.**

`generate_trackA_phase12_figures.py:401–421` now invokes the same `transmit_single_bpg_5gnr_pilot()` used by the quantitative evaluation.

For both displayed Kodak images:

\[
6\text{ frames}\times4\text{ TB/frame}\times1008
=24,192
\]

payload symbols, with 384 pilot symbols across the six frames.

The transmission implementation correctly uses:

- Separate sounding and payload noise.
- Shared sampled channel state where applicable.
- Pilot-derived CQI.
- Variable-length NR LDPC transport blocks.
- Payload bit comparison after decoding.
- A consistent gray outage reconstruction.

I independently executed the digital path with the actual cached Kodak payloads and compiled decoder.

| Example | CPU reproduction |
|---|---|
| `kodim08`, Rapp | CRC outage |
| `kodim23`, Middleton | CRC outage |

Both agree with the displayed gray reconstruction panels.

### Minor qualification

A4 initializes its own generator using a per-image seed offset. The quantitative evaluation advances a shared generator sequentially across the dataset.

Therefore, the communication protocol is identical, while individual random realizations can differ.

The neural panels also use separately initialized generators.

Describe the plate as representative examples under the same evaluation protocol.

Both canonical digital conditions already have 100% Kodak outage in the formal JSON, so this distinction does not undermine the displayed qualitative conclusion.

## Figure A5 — Distortion–perception trajectory

**Pass.**

The LPIPS axis is correctly reversed, and the rightward `Better →` label is accurate.

The trajectory terminology is appropriate. The five sampled α operating points support controllability without claiming recovery of a complete Pareto frontier.

The multirate plots also correctly represent jointly trained rate operation.

## Figure A6 — Probe budget, NFE and latency

### Probe-budget results

The mean Kodak PSNR over C2, C4 and C5 is:

| Pilots/frame | OMA-Det | Hua Gaussian | Difference |
|---:|---:|---:|---:|
| 16 | 25.8083 | 24.7253 | **+1.0830** |
| 32 | 26.1221 | 25.8815 | +0.2406 |
| 64 | 26.3218 | 26.2791 | +0.0428 |
| 128 | 26.3134 | 26.3641 | −0.0507 |

These results support a meaningful low-budget advantage.

The guide should explicitly acknowledge the small reversal at 128 pilots.

At 16 pilots, the OMA implementation selects only one probe from the stored bank per subband. Consequently, the +1.08 dB result cannot be attributed to simultaneous four-ring radial coverage. Deterministic pilot energy allocation, receiver architecture and the one-pilot noise estimator are also relevant.

### NFE stability

I verified the reported values.

| NFE | C2 LPIPS ↓ | C5 LPIPS ↓ |
|---:|---:|---:|
| 0 | 0.3072 | 0.3598 |
| 1 | 0.1721 | 0.2271 |
| 2 | **0.1715** | 0.2251 |
| 4 | 0.1717 | **0.2250** |
| 8 | 0.1721 | 0.2266 |

The randomized training schedule is genuinely implemented.

Replaying the configured NumPy sampling sequence for the 1,600-step Flow training gives:

| Training NFE | Sampled steps |
|---:|---:|
| 1 | 232 |
| 2 | 1,047 |
| 4 | 321 |

The revised model demonstrates useful numerical stability over the tested range.

Two qualifications remain:

- Four steps achieve the lowest observed C5 LPIPS.
- The experiment lacks a matched fixed-step-training control that would establish randomization as the sole cause of the improved stability.

Replace the universal two-step optimum and complete elimination of degradation claims with a practical quality–latency operating-point statement.

---

# 5. Major remaining engineering defect — BPG latency round-trip

**Severity: High. Reproduced independently.**

Relevant code: `run_phase12_train_and_eval.py:831–875`.

The benchmark currently uses fixed QP 35 and MCS 14.

The instantiated NR transport block has

\[
A=2216\text{ information bits}.
\]

Therefore:

| Benchmark | Transport blocks | Available bytes | Actual QP-35 BPG bytes | Fits? |
|---|---:|---:|---:|---|
| ImageNet 256×256 | 4 | 1,108 | **3,162** | No |
| Kodak 768×512 | 24 | 6,648 | **28,008** | No |

I verified that the upstream cached source PNGs match the exact first images used by the current benchmark.

The benchmark truncates the BPG bitstream to the available capacity. It then executes:

```python
if len(bits) <= cap:
    dec_bytes = np.packbits(
        dec_u.reshape(-1)[:len(bits)]
    ).tobytes()
    dec_bpg.write_bytes(dec_bytes)
    bpg_in = dec_bpg
else:
    bpg_in = out_bpg
```

Both benchmark inputs take the `else` branch.

I independently exercised this exact benchmark branch with the real cached QP-35 bitstreams and filesystem operations intercepted in memory.

For both images:

- The LDPC path processed a truncated payload.
- No decoded BPG byte file was produced.
- `bpgdec` was directed to the original encoder output.

**The guide's byte-roundtrip claim at line 211 is false for the evaluated benchmark configuration.**

This finding does not invalidate the formal image-quality tables or Figure A4. Those use a different, correctly capacity-constrained ladder selection path.

It does invalidate the description of the BPG latency as a complete byte-roundtrip measurement.

### Straightforward correction

The existing cached ladders already contain suitable operating points.

| Benchmark image | Example fitting QP | Encoded bytes | Capacity |
|---|---:|---:|---:|
| ImageNet | 41 | 1,083 | 1,108 |
| Kodak | 43 | 6,590 | 6,648 |

Use a capacity-fitting QP selected before timing, then require:

```python
assert len(bits) <= cap
assert n_ok == num_tbs
assert dec_bytes == raw_bytes
```

Always decode `dec_bytes`. Remove the fallback to the original output bitstream.

Only the digital timing rows need to be remeasured.

The neural timing ratios are arithmetically correct:

| Comparison | Recomputed ratio |
|---|---:|
| FullFlow / Official Swin | 2.0195× |
| FullFlow / OMA-Det | 1.5791× |
| 50-step / 2-step | 6.1647× |

Figure A6(c) displays neural timing results only. Its current plotted numbers are unaffected by the BPG fallback defect.

---

# 6. Numerical integrity of the master guide

## 6.1 Generated tables — fully closed

I independently invoked `build_all_tables()` against `results_trackA_phase3_complete.json` and compared the resulting ordered Markdown table rows with the guide.

| Check | Result |
|---|---:|
| Expected table rows | 109 |
| Actual table rows | 109 |
| Missing rows | 0 |
| Additional rows | 0 |
| Ordering differences | 0 |
| Textual differences | 0 |

**All eight table blocks pass.**

This resolves the Round-2 transcription problem.

I also independently checked all 450 stored CI records against the corresponding reported method means. Every interval contained its stored paired mean, with maximum mean reconstruction discrepancy below \(9.68\times10^{-5}\), consistent with four-decimal metric storage.

The raw per-image bootstrap inputs are absent from the final JSON, so this verifies summary consistency rather than independently regenerating the percentile distributions.

## 6.2 Remaining prose discrepancies

The guide does not achieve 100% prose numerical agreement.

| Guide line | Current statement | Verified correction |
|---|---|---|
| 7 | C5 within 0.03 dB | Absolute paired difference **0.031521 dB** |
| 8 | 41,374,406 = 41,374,406 | **41,374,407 = 41,374,407** |
| 26 | α=.25 reduces LPIPS by 14–15% | **11.62–14.59%** across C2/C3/C5 |
| 47 | Two steps achieve perceptual optimum | C5 minimum occurs at **four steps** |
| 161 | C5 equivalent to LMMSE | Small statistically detectable loss of **0.032 dB** |
| 162 | C3 at 4 dB gains +0.21 dB over Hua | **+0.2174 dB**, rounding to **+0.22 dB** |
| 186 | Multirate advantage +0.35–0.44 dB | **+0.3447 to +0.4389 dB**, or +0.34–0.44 at two decimals |
| 194 | 68% of training batches use 64 pilots | Configured probability 68%, replayed frequency **66.95%** |
| 211 | Real BPG byte round-trip | Both timing inputs use the original-file fallback |
| 217 | Window correlation 0.59 against displayed raw trace | Raw **0.6584**, clipped **0.5924** |

The two minor PSNR rounding discrepancies appear to come from subtracting already rounded table entries.

For example:

\[
27.00-26.79=0.21,
\]

while subtraction of the underlying JSON means gives 0.2174.

Always derive differences before rounding.

### α=.25 operating points

The exact reductions derived from the stored JSON are:

| Channel | PSNR improvement | LPIPS reduction |
|---|---:|---:|
| C2 | +0.0214 dB | 13.93% |
| C3 | +0.0080 dB | 14.59% |
| C5 | +0.0178 dB | 11.62% |

This is an attractive result even after correcting the range.

Recommended wording:

> At α=0.25, the model reduces Kodak LPIPS by 11.6–14.6% while retaining approximately unchanged PSNR, with observed mean increases of 0.008–0.021 dB across the three evaluated impairments.

The PSNR increments should be described as observed mean differences because dedicated paired intervals for these α comparisons are absent.

## 6.3 Remaining limitation in `verify_guide_numbers.py`

The supplied verifier passes, but it only checks whether rows of a previously generated Markdown file occur somewhere in the guide.

It does not independently verify:

- Whether the intermediate Markdown file is current with respect to the JSON.
- Whether all guide rows appear in the intermediate file.
- Row ordering.
- Prose numbers.
- Derived percentage reductions.
- Derived differences and speedup ratios.

My independent fresh reconstruction closes the first three questions for the current package.

For future use, the verifier should directly load the formal JSON, call `build_all_tables()` in memory, and compare complete ordered table blocks. Prose claims should be generated or checked through separately defined numerical expressions.

---

# 7. Remaining genuine scientific overclaims

## 7.1 Rapp performance is the strongest physical contribution

The C2 evidence is persuasive:

\[
\boxed{
\Delta_{\mathrm{4Ring-1Ring}}
=+0.285\text{ dB},
\quad95\%\mathrm{CI}=[0.251,0.320]
}
\]

\[
\boxed{
\Delta_{\mathrm{Det-HuaGauss}}
=+0.345\text{ dB},
\quad95\%\mathrm{CI}=[0.287,0.400]
}
\]

\[
\boxed{
\Delta_{\mathrm{Det-LMMSE}}
=+0.469\text{ dB},
\quad95\%\mathrm{CI}=[0.412,0.527]
}
\]

Moreover, the advantage over Hua Gaussian persists across all three evaluated rates.

This is credible TWC-level experimental evidence for structured probing under nonlinear saturation.

The 1-Ring versus 4-Ring comparison is especially valuable because the shared frontend initialization is now verified.

A small qualification is that the comparison changes both probe geometry and learnability, adding 256 stored parameters. Claims specifically isolating radial diversity from pilot learning would benefit from a fixed four-ring control.

## 7.2 The Gaussian low-budget failure mechanism remains hypothetical

Guide lines 22 and 194 attribute the performance loss primarily to Gaussian radial sampling variance.

The results demonstrate a performance difference. They do not isolate that proposed cause.

The low-budget implementations also differ in:

- Pilot energy distribution.
- Transformer architecture.
- Operator features.
- Noise estimation.
- Training-time pilot realizations.

At one pilot per subband, the Gaussian method's LS channel estimation can become sensitive to small pilot magnitudes. This is a plausible mechanism deserving direct measurement.

I recommend presenting the explanation as a hypothesis unless supported by amplitude-conditioned error measurements or a same-receiver Gaussian-pilot control.

## 7.3 C4 and C3 results should be presented without selective emphasis

The guide acknowledges C4's disadvantage against Hua Gaussian. It gives less prominence to the canonical C3 loss.

At C3, 8 dB:

- OMA-Det versus Hua Gaussian: −0.050 dB.
- OMA-Det versus Hua ZC: −0.105 dB.
- FullFlow versus HuaFlow: −0.043 dB PSNR and −0.0029 LPIPS.

The improvement at the harsher 4 dB operating point is interesting, but the formal JSON contains no dedicated paired CI for that sweep point.

Remove the statistical significance claim for the 4 dB comparison unless an interval is calculated.

Guide line 22 also overgeneralizes Official Swin's degradation under impulsive noise. Official Swin achieves 28.46 dB at canonical C3, exceeding OMA-Det's 27.70 dB.

The impairment-specific operating regime should be explicit.

## 7.4 Statistical interpretation

I accept the disclosed Kodak24, ImageNet-Ext200 and COCO200 cohorts for the intended study.

The current statistical procedure is reasonable for exploratory paired comparisons:

- Five channel draws are averaged per Kodak image for neural methods.
- Bootstrap resampling operates over the 24 image-level differences.
- ImageNet-Ext200 uses one neural channel realization per image.
- Digital transmission uses a separately seeded simulation.
- Training uses one initialization per configuration.

The main disclosure needed is that the confidence intervals characterize image-sampling uncertainty conditional on the trained models and simulated channel draws.

They do not capture training-seed uncertainty, and the numerous reported intervals are unadjusted for multiple comparisons.

I would not demand larger datasets or a subjective human study as a prerequisite for drafting.

## 7.5 Physical-model terminology

The revised holdout terminology is substantially improved.

The paper should describe the exact implemented models as:

- Rapp-type SSPA with the specified rational AM/PM law.
- Middleton Class-A Poisson–Gaussian noise.
- Widely linear I/Q imbalance with independent Gaussian subband phase offsets.
- Normalized four-tap frequency-selective fading with nominal-to-actual SNR mismatch.

Avoid implying certification against a complete standardized link simulator.

The 10-bit AGC assumption is acceptable within the stated Layer-1 × Layer-2 scope. Its quantization step is correctly reported as approximately 0.0383 dB.

Separately clarify that the 1.56% pilot proportion accounts for the data frame pilots, with digital CSI-RS sounding treated under the specified external sounding/coherence assumption.

No Layer-3 retransmission simulator is required for this study.

---

# 8. Prioritized pre-LaTeX corrections

## P0 — Required before freezing manuscript claims

| Action | Requires neural retraining? |
|---|---|
| Correct `41,374,406` to `41,374,407` | No |
| Correct α=.25 LPIPS reduction range | No |
| Remove universal LMMSE-floor and C5-equivalence claims | No |
| Report DirectRefiner's consistently lower mean LPIPS and unfavorable CIs | No |
| Correct BPG benchmark overflow and remeasure digital latency | No |
| Implement genuinely fail-closed checkpoint validation | No |
| Correct A3 raw-versus-clipped correlation disclosure | No |
| Correct remaining prose rounding and sampling-frequency claims | No |
| Consistently label Hua-inspired adaptation | No |

## P1 — Strongly recommended for submission

| Action | Purpose |
|---|---|
| Report DirectRefiner component latency | Establish the practical cost of Flow |
| Archive all eight FP32 checkpoints with verified manifests | Reproducibility |
| Archive per-image and per-seed metrics | Independent statistical verification |
| Add Gaussian pilot-seed sensitivity | Strengthen the low-budget conclusion |
| Include fixed four-ring or Gaussian-OMA control | Separate geometry and receiver effects |
| Evaluate a same-conditioning direct refiner if claiming Flow novelty | Identify the incremental FM contribution |

## P2 — Optional strengthening

- Add uncertainty reliability curves.
- Report combined gate and residual magnitudes across channel families.
- Include multiple training seeds for the primary C2 comparison.
- Add a matched fixed-step-training comparison if retaining causal claims about NFE randomization.

These are useful strengthening experiments. They need not block the initial manuscript draft.

---

# 9. Updated Associate Editor assessment

These scores reflect my editorial judgment and are independent of journal acceptance probabilities.

| Dimension | Round 2 | Round 3 |
|---|---:|---:|
| Technical implementation quality | 7.5 | **8.7** |
| Physical-model rigor within stated scope | 6.0 | **8.0** |
| Baseline fairness | 4.0 | **8.0** |
| Statistical rigor | 5.0 | **7.5** |
| Reproducibility | 4.5 | **7.0** |
| Experimental breadth | 8.0 | **9.0** |
| Figure presentation | 7.0 | **8.8** |
| Scientific novelty established by evidence | 5.5 | **7.3** |
| Manuscript readiness | 4.5 | **8.0** |

## Recommended scientific positioning

I would organize the manuscript around three contributions.

### Contribution 1 — Structured multi-amplitude probing under nonlinear RF impairments

This is the strongest demonstrated scientific contribution. Lead with the matched 1-Ring versus 4-Ring result, followed by the Gaussian ICL and LMMSE comparisons.

### Contribution 2 — Controllable latent refinement with decoder adaptation

The continuous α mechanism, functional deterministic bypass, matched perceptual control and complementary recognition measurements support this contribution.

Present Flow and DirectRefiner as alternative implementations with empirically characterized tradeoffs.

### Contribution 3 — Joint multi-rate operation under held-out impairment laws

The three jointly trained rates, variable pilot budgets, impairment sweeps and multimetric evaluation provide a credible engineering contribution.

### Suggested manuscript title

**Structured Multi-Amplitude Probing and Controllable Latent Refinement for Image JSCC Under RF Impairments**

`Swin-OMA-Flow` can remain the system name.

---

# 10. Final verdict

| Decision | Recommendation |
|---|---|
| Continue the research direction | **Yes** |
| Begin IEEE LaTeX manuscript drafting | **Yes** |
| Retain the current principal architecture | **Yes** |
| Require complete neural retraining immediately | **No** |
| Claim all seven Round-2 defects fully closed | **No** |
| Claim guaranteed LMMSE performance preservation | **No** |
| Claim demonstrated Flow superiority over DirectRefiner | **No** |
| Submit the current package unchanged | **No** |

**My Round-3 recommendation is targeted revision concurrent with manuscript drafting.**

The most significant Round-2 scientific concerns have been addressed. In particular, the four-ring nonlinear-probing advantage now survives substantially stronger controls, the contaminated calibration cohort has been corrected, and the perceptual comparison is much more credible.

The remaining checkpoint-validation and BPG-timing bugs are concrete and repairable. The remaining scientific risk is overstating the incremental contribution of Flow when the matched direct predictor frequently performs slightly better.

With those issues corrected and the manuscript centered on the demonstrated structured-probing and controllable-refinement contributions, I consider this package a credible candidate for IEEE TWC or TCCN submission.