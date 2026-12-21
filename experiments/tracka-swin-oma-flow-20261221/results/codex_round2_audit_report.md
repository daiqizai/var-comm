# Independent IEEE TWC / JSAC Associate Editor Audit

**Editorial recommendation: Major revision before manuscript drafting.**

The Track-A implementation contains genuine technical improvements and several promising experimental results. However, I would **reject the master guide’s declaration that all 11 audit issues have been closed**.

The most consequential remaining problems are the fidelity of the Hua baseline, calibration-data overlap, unmatched initialization seeds, unsupported statistical superiority claims, inconsistent digital-baseline evaluation between figures and tables, and insufficient evidence for the additional operator-conditioned flow mechanism.

I would retain the research direction, correct the experimental protocol, and conduct targeted supplementary experiments before committing to the manuscript’s central claims.

---

## 1. Audit scope and verification evidence

I inspected all four requested Python files, the complete results JSON, the master guide, all six rendered PNG figures, the available checkpoints, and relevant upstream dependencies and dataset assets.

I also performed independent numerical and CPU-based checks.

| Independent verification | Result |
|---|---|
| Document-to-JSON numerical comparisons | 921 checked, 13 discrepancies |
| Bootstrap CI mean and interval consistency | 350 checked, consistent |
| Frame packing and puncturing | All 12 configurations passed |
| NR LDPC noiseless encode/decode | All 108 configurations passed |
| Stage-1A isolated uncertainty gradients | Nonzero |
| Stage-1B isolated FM gradients | Nonzero |
| Archived checkpoint tensor finiteness | Passed |
| Learned probe geometry versus JSON | Passed |
| Parameter-count reconstruction | Passed |
| Training versus ImageNet-Ext200 exact pixel overlap | 0/200 |
| **Template calibration versus ImageNet-Ext200 overlap** | **10/200** |
| Universal α=0 bit-exactness | Failed in independent CPU checks |
| Six PNG resolutions | Approximately 600 DPI confirmed |

**Verification limitation:** The original NVIDIA A800 runtime is unavailable, and the lossless `/dev/shm` checkpoints are absent. I used an isolated CPU harness with the available PyTorch, vendor Swin architecture, archived weights and compiled NR decoder. I could verify individual computational paths, but could not independently reproduce the entire training campaign, GPU timing measurements or bootstrap distributions from raw per-image results.

The following abbreviations identify source locations throughout this report.

- **M** — `oma_v2_models.py`
- **T** — `run_phase12_train_and_eval.py`
- **F** — `formal_common.py`
- **P** — `generate_trackA_phase12_figures.py`
- **G** — `trackA_swin_oma_flow_master_guide.md`

---

# 2. Eleven-point fix verification

## Summary scorecard

| # | Previous audit issue | Verdict | Severity |
|---|---|---|---|
| 1 | Active `self.flow.training` and FM loss | ✅ Pass | — |
| 2 | Stage-1A uncertainty supervision | ⚠️ Partial | Medium |
| 3 | Equation-disjoint meta-training | ⚠️ Partial | High |
| 4 | Causal CSI-RS and CQI | ⚠️ Partial | High |
| 5 | Variable-length NR LDPC and `nrTBS` | ✅ Core arithmetic passes | Medium caveats |
| 6 | Quantized 10-bit neural AGC | ⚠️ Partial | High |
| 7 | Even-length CAZAC Zadoff–Chu | ✅ Mathematical fix passes | Minor numerical caveat |
| 8 | Matched random seeds | ❌ Fail | Critical |
| 9 | Exact parameter parity | ⚠️ Partial | High |
| 10 | Real BPG and Official Swin latency | ⚠️ Partial | High |
| 11 | Verified checkpointing and deterministic smoke tests | ❌ Fail | Critical |

## 2.1 Active FM loss — PASS

**Evidence:** M:831–864, T:451–489.

The original training-mode defect has been corrected.

```python
model.eval()
model.flow.train()
model.perc_adapter.train()
```

The forward path correctly checks:

```python
if self.flow.training:
```

The FM objective is included in the optimized loss with coefficient `0.14`.

My independent CPU check produced:

| Diagnostic | Measured value |
|---|---:|
| `fm_loss` | 0.650717 |
| Maximum absolute gradient from FM alone on `flow.out_proj.weight` | 0.007427 |

This confirms an active differentiable velocity-matching objective.

**Remaining verification improvement:** The supplied smoke test differentiates a combined MSE and FM objective. It could pass even if only MSE provided gradients to the velocity head. Use `torch.autograd.grad(fm_loss, ...)` separately, as in the independent check.

---

## 2.2 Stage-1A uncertainty calibration — PARTIAL

**Evidence:** M:795–817, T:383–395.

Both uncertainty outputs receive supervision before freezing.

My isolated gradient checks produced:

| Diagnostic | Value |
|---|---:|
| `unc_loss` | 0.264446 |
| Channel uncertainty output gradient | 1.122427 |
| Symbol uncertainty output gradient | 0.070632 |

The original missing-gradient issue is genuinely fixed.

### Remaining defect A — The guide repeatedly claims pure MSE

The actual Stage-1A objectives are different.

| Model | Optimized objective |
|---|---|
| Subband-LMMSE | Image MSE |
| Hua-ICL-Swin | MSE + symbol L1 + symbol uncertainty L1 |
| OMA-A1/A2 | MSE + symbol L1 + symbol uncertainty L1 + channel uncertainty L1 |

This invalidates the repeated claims of identical pure-MSE optimization in G:5–8, 22, 25, 66, 149 and 216.

The difference matters because the auxiliary weights are substantial.

\[
\mathcal L=\mathcal L_{\rm MSE}
+0.24\mathcal L_{\rm sym}
+0.08\mathcal L_{\rm unc}.
\]

**Required correction:** Describe these models as *distortion-oriented training without perceptual loss*. Conduct an additional matched-objective experiment if claiming strictly identical training objectives.

### Remaining defect B — Supervision does not establish posterior calibration

The actual error target is clipped:

\[
e_i=\min(|\hat s_i-s_i|,2.5).
\]

The channel uncertainty target is consequently

\[
e_{\rm frame}=
\sqrt{\frac{1}{N}\sum_i e_i^2}.
\]

G:48 omits the clipping operation. It also expresses complex L1 imprecisely, since the implementation separately sums real and imaginary component losses.

Furthermore, L1 regression targets conditional medians. Calling these outputs precisely calibrated posterior standard deviations is scientifically unsupported.

**Recommended tests**

- Reliability diagrams for predicted uncertainty versus empirical error.
- Calibration error by channel family, SNR and rate.
- Risk–coverage curves.
- Impulse detection AUROC and AUPRC.
- Comparison against conventional pilot residual and received-magnitude statistics.

---

## 2.3 Equation-disjoint meta-training — PARTIAL

**Evidence:** M:61–134 and 137–239.

The intended held-out functional forms are substantially implemented.

| Component | Training | Evaluation |
|---|---|---|
| Nonlinear amplitude | Tanh saturation | Rapp rational saturation |
| AM/PM | Softplus hinge | Quartic rational phase |
| Impulses | Student-t-like and Bernoulli mixtures | Poisson-Gaussian Middleton |
| IQ distortion | Real gain/shear matrix | Widely linear transformation |
| Frequency selectivity | Three-tap FIR | Four-tap FIR |

However, **strict mathematical family disjointness is false**.

### IQ distortion is the clearest counterexample

Every real linear transformation of the complex plane

\[
\begin{bmatrix}y_I\\y_Q\end{bmatrix}
=
\begin{bmatrix}a&b\\c&d\end{bmatrix}
\begin{bmatrix}x_I\\x_Q\end{bmatrix}
\]

can be expressed as

\[
y=\mu x+\nu x^*
\]

with

\[
\mu=\frac{a+d+j(c-b)}2,\qquad
\nu=\frac{a-d+j(c+b)}2.
\]

Consequently, the training gain/shear transformation and evaluation widely linear IQ transformation belong to the same algebraic family.

Similarly, three-tap and four-tap FIR channels share the same underlying convolutional model, and Gaussian noise appears in both training and evaluation.

The evaluation phase noise at M:148–150 consists of independent Gaussian subband phase offsets. There is no temporal Wiener accumulation.

The Rapp implementation is a reasonable modified Rapp model, but the chosen parameters should be attributed explicitly. The [3GPP TR 38.803 PA-model discussion](https://itecspec.com/3gpp/38.803/s/annex-a) describes a parameterized model family.

**Defensible manuscript claim**

> Training excludes the exact Rapp saturation and Middleton Class-A sampling laws used during evaluation. Generalization is evaluated under held-out impairment parameterizations and noise distributions.

Remove “strict equation-disjoint,” “zero mathematical overlap,” and unqualified “standard 3GPP multipath” terminology.

---

## 2.4 Causal CSI-RS and CQI — PARTIAL

**Evidence:** T:229–285.

The evaluation now:

1. Samples the underlying channel state.
2. Generates a sounding transmission.
3. Obtains a noisy pilot observation.
4. Selects an MCS.
5. Generates fresh data-transmission noise.

The previous explicit noise-replay problem is resolved in the formal evaluation.

### Remaining fairness problems

- The CSI-RS sounding transmission is outside the nominal 4,096-symbol budget.
- A second pilot allocation is included in the data frame.
- The sounding procedure generates an entire dummy frame, although only pilot observations determine the CQI.
- C5 bypasses the sounding procedure and directly supplies a nominal 13 dB prediction.
- Multi-frame MCS selection jointly examines sounding observations across all image frames before choosing one MCS.

The last point requires an explicit channel-coherence and scheduling assumption.

At minimum, charging the additional 64 sounding symbols increases the nominal pilot cost from

\[
64/4096=1.5625\%
\]

to

\[
128/4096=3.125\%
\]

if the sounding is separately scheduled and not amortized.

There is also a major discrepancy in Figure A4, discussed in Section 4.

---

## 2.5 Variable-length NR LDPC and `nrTBS` — CORE IMPLEMENTATION PASSES

**Evidence:** T:56–138, 214–220.

The revised factorizations are arithmetically correct.

| Pilots/subband | Payload/frame | Symbols/TB | `nPRB × nRE` | Four-TB total |
|---:|---:|---:|---:|---:|
| 1 | 4,080 | 1,020 | 12 × 85 | 4,080 |
| 2 | 4,064 | 1,016 | 8 × 127 | 4,064 |
| 4 | 4,032 | 1,008 | 8 × 126 | 4,032 |
| 8 | 3,968 | 992 | 8 × 124 | 3,968 |

I instantiated all 27 implemented MCS configurations at all four lengths using the available `py3gpp` implementation and compiled C decoder.

**All 108 noiseless round-trip checks recovered the original payload bits and passed CRC.**

The factorization avoids the resource-element truncation problem in the `nrTBS` calculation. The relevant formal procedure is specified in [3GPP TS 38.214, Section 5.1.3.2](https://www.etsi.org/deliver/etsi_ts/138200_138299/138214/15.09.00_60/ts_138214v150900p.pdf#page=23).

### Remaining discrepancies

**1. The utilization metric is hardcoded.**

T:309 assigns:

```python
ev["means"]["payload_utilization_pct"] = 100.0
```

This does not measure actual source-bit utilization.

T:267–271 fills unused transport-block information bits with random padding. T:261–265 can record an outage without transmitting anything.

Report separately:

- Coded-symbol occupancy.
- Useful BPG source-bit utilization.
- Padding-bit fraction.
- Source-rate outage.
- CRC-induced outage.

**2. AMC thresholds remain calibrated for 1,024-symbol codewords.**

F:928–953 calibrates `NRLDPCWord1024`, whereas formal evaluation uses `NRLDPCWordVar`.

The cached thresholds use only 16 blocks per binary-search step. Recalibrate for each actual codeword length using a meaningful BLER target and adequate Monte Carlo samples.

**3. The claimed MIESM is an approximation.**

F:956–964 averages \(\log_2(1+\gamma)\). This is a Gaussian-input effective-capacity mapping without modulation-dependent mutual-information curves.

**4. The BPG decoder uses cached reconstructions.**

T:291–295 discards decoded payload bits and returns the cached reconstruction whenever CRC passes. This is a reasonable acceleration under an explicit CRC-success equivalence assumption, but the current evaluation does not demonstrate byte-exact end-to-end BPG reconstruction.

**Editorial conclusion:** The implementation supports a credible NR-LDPC-based link abstraction. Full standards-compliant NR system claims require additional validation.

---

## 2.6 Quantized 10-bit AGC — PARTIAL

**Evidence:** M:51–58, 295–298, 312; T:177–182.

The previous infinite-precision amplitude bypass is removed from the requested evaluation paths.

All neural codecs reconstruct using the quantized amplitude, including Official SwinJSCC.

### Numerical error in the quantizer documentation

M:53 claims a step below 0.003 dB.

The actual step is

\[
\Delta_{\rm dB}
=
20\log_{10}(2)\frac{6.5}{1023}
=
\boxed{0.038254\ {\rm dB}}.
\]

The maximum in-range rounding error is approximately 0.01913 dB.

### Remaining physical-layer issue

The 10-bit AGC value reaches the receiver through an error-free side channel without consuming transmission symbols.

For illustration, protecting 10 AGC bits with a 1/3-rate code and BPSK would require 30 additional symbols, before CRC or other framing overhead.

\[
\frac{64+30}{4096}=2.295\%.
\]

The claimed 1.56% therefore represents probe overhead alone.

Also measure:

- Quantizer clipping probability.
- Header decoding failure probability.
- Reconstruction sensitivity to AGC errors.
- A fixed-scale or receiver-estimated AGC alternative.

Official Swin and the other codecs use different pre-quantization amplitude scaling conventions, which makes the clipping-rate comparison particularly important.

---

## 2.7 Even-length Zadoff–Chu — PASS WITH NUMERICAL CAVEAT

**Evidence:** M:342–348.

The corrected sequence

\[
p[n]=e^{-j\pi 7n^2/N}
\]

is mathematically correct for all supported even lengths, with \(\gcd(7,N)=1\).

My CPU checks using the implemented FP32 phase calculation produced:

| Length | Absolute lag-1 correlation | Maximum absolute sidelobe |
|---:|---:|---:|
| 16 | 3.62×10⁻⁵ | 4.41×10⁻⁵ |
| 32 | 4.82×10⁻⁵ | 1.27×10⁻⁴ |
| 64 | 1.50×10⁻⁵ | 4.31×10⁻⁴ |
| 128 | 4.11×10⁻⁵ | 2.47×10⁻³ |

All lag-1 checks pass the supplied tolerance. The literal claim `lag1=0` in T:1286 is inaccurate.

Use integer modular phase reduction followed by FP64 computation, and test every nonzero cyclic lag.

The CAZAC property applies to the complete flattened sequence. It does not automatically extend to every individual four-symbol subband segment.

---

## 2.8 Matched random seeds — FAIL

**This is a genuine implementation bug.**

**Evidence:** T:317–335, 413–431, 1307–1342.

Model objects are constructed before the training functions set their seeds.

```python
train_stage1b_flow_head(
    "ours_a3_vanilla_flow_head",
    om.SwinTrackACodecV2(...),
    ...
    seed=20261241,
)
```

Python evaluates the constructor before entering `train_stage1b_flow_head()`.

The subsequent call to:

```python
torch.manual_seed(seed)
```

cannot restore identical initialization.

The comment at T:429 claims the heads are reinitialized identically, but no such operation occurs.

This affects:

- Hua and OMA front-end initialization.
- OMA-A1 versus OMA-A2 initialization.
- VanillaFlow versus FullFlow initialization.
- Reproducibility when some checkpoints exist and others are missing.

The matching training sampling seeds remain useful, but initialization parity is unverified.

### Required fix

Set seeds immediately before construction or create both models from a common initialized state dictionary.

For the flow comparison, explicitly verify equality of every shared trainable tensor before optimization.

```python
for name, tensor in vanilla.state_dict().items():
    assert torch.equal(tensor, full.state_dict()[name])
```

Conduct at least three independent training seeds for the principal ablations.

---

## 2.9 Exact parameter parity — PARTIAL

I independently reconstructed the counts from the upstream Swin checkpoint, the OMA modules and the saved flow-head archive.

| Component | Exact parameters |
|---|---:|
| Official Swin backbone | 33,073,488 |
| Hua equalizer | 497,667 |
| OMA fixed-ZC front end | 1,338,102 |
| OMA learned-probe front end | 1,338,358 |
| OMA-A1 total | 34,411,590 |
| OMA-A2 total | 34,411,846 |
| Flow + adapter + LoRA + dummy tokens | 6,792,544 |
| **VanillaFlow total** | **41,204,390** |
| **FullFlow total** | **41,204,390** |

The reported overall flow parameter equality is genuine.

### Three remaining problems

**A. Trainable parameter parity differs.**

M:736 makes the dummy tokens trainable only for VanillaFlow.

| Stage-1B model | Trainable parameters |
|---|---:|
| VanillaFlow | 6,792,544 |
| FullFlow | 6,791,008 |
| Difference | 1,536 |

FullFlow carries an unused parameter tensor to equalize total instantiated capacity.

**B. A1 versus A2 differs by 256 parameters.**

The learned probe bank has shape `[16, 8, 2]`.

The default four-ring transmission uses 128 real numbers, while the full trainable bank contains 256.

G:22 and G:198–201 should distinguish active probe coefficients from total stored probe parameters.

**C. A misleading assertion is present.**

T:858 ends with:

```python
... or True
```

This assertion cannot fail. Its expression also compares incompatible model configurations.

Delete it and replace it with explicit architectural count assertions.

**Conclusion:** Claim exact total instantiated parameter matching for VanillaFlow and FullFlow only. Remove the description of the entire five-model experiment as zero-parameter-difference orthogonal ablation.

---

## 2.10 Measured latency — PARTIAL

**Evidence:** T:637–812.

The improved benchmark genuinely invokes:

- `bpgenc`
- `bpgdec`
- NR LDPC encoding and decoding
- Official Swin forward processing
- Frame interleaving and AGC
- CUDA synchronization and median timing

I found no hardcoded latency offsets in the current benchmark.

However, **the BPG benchmark is disconnected from the simulated communication chain**.

T:759 generates random information bits before timing. These random bits enter the LDPC encoder, while `bpgdec` directly reads the original encoder output file.

The benchmark also:

- Uses fixed QP 35 and MCS 14.
- Supplies noiseless QAM observations.
- Excludes actual channel estimation and sounding.
- Uses an LDPC decoder with early termination and a maximum of 20 iterations.
- Includes CPU process-launch and file-processing overhead that has no equivalent in the GPU neural paths.

The neural benchmark likewise passes transmitted symbols directly into the receiver without a channel realization.

The 50-step reference is the same proposed flow model integrated for 50 Euler steps. It is not an independently trained diffusion or generative baseline.

**Required framing:** Synchronized component-level codec latency under the stated implementation and hardware.

Remove claims of demonstrated mobile real-time performance and general superiority over 50-step generative decoders.

---

## 2.11 Verified checkpointing and deterministic smoke tests — FAIL

**Evidence:** M:904–938, T:405–408, 501–504, 1216–1290.

The current implementation has meaningful improvements:

- Atomic temporary-file replacement.
- FP32 checkpoint option.
- Compact archival FP16 checkpoints.
- Existing-key and shape checks on load.
- Explicit α=0 bypass.

The available persistent checkpoint directory contains only:

```text
ours_a2_4ring_det_mcbr.pt
ours_full_oma_flow_head.pt
```

Both archives contain mixed FP16 and FP32 tensors.

The four missing model artifacts required for full evaluation include the LMMSE, Hua, fixed-ZC and VanillaFlow checkpoints.

### Checkpoint verification is incomplete

`load_verified_ckpt()` only checks keys that exist in the supplied payload. It does not verify:

- Completeness of required model tensors.
- Correct base checkpoint hash.
- Correct training configuration.
- Expected checkpoint type.
- Training seed and step count.
- Whether the checkpoint belongs to the intended ablation.
- Post-save reconstruction equality.

A truncated or stale delta checkpoint could silently leave portions of the model at initialization.

### Independent α=0 identity test

Using the available archives, identical loaded base tensors and repeated matched Rapp channel draws, I obtained the following maximum pixel differences between standalone Det and the Full model at α=0 under CPU inference.

| Rate | Maximum absolute difference |
|---|---:|
| k=32 | 0 |
| k=64 | 5.36×10⁻⁷ |
| k=96 | 5.96×10⁻⁷ |

These differences are negligible scientifically. They do invalidate an unconditional bit-exactness claim across execution environments.

The supplied smoke test also compares an effectively untrained model configuration at one rate and one channel, without loading the final trained flow-head archive.

### Further smoke-test weaknesses

- No global seed is established at smoke-test entry.
- Probe permutation uses the global random generator.
- The puncturing test uses constant-valued tensors and only verifies nonzero fraction.
- The channel uncertainty gradient test inspects the entire output layer, including its SNR output.
- The test does not execute all eleven claimed audits.

T:1286 should not print `ALL 11 AUDIT CHECKS PASSED`.

**Recommendation:** Preserve all six FP32 model artifacts, configuration manifests, source hashes and output reference tensors, and make checkpoint loading fail closed when required data are missing.

---

# 3. Additional critical finding — Calibration-data contamination

This issue extends beyond the eleven original fixes.

F:493–497 loads `SWIN_TEMPLATES` and `SWIN_NESTED_96` from the upstream `template.json`.

I traced this file to the upstream `side_control.py` calibration procedure and `inputs/calibration48.npz`.

### Independent dataset overlap verification

| Dataset comparison | Exact duplicate images |
|---|---:|
| Training-15,500 versus ImageNet-Ext200 | 0 |
| Validation-500 versus ImageNet-Ext200 | 0 |
| Test-500 versus ImageNet-Ext200 | 0 |
| **Template calibration-48 versus ImageNet-Ext200** | **10** |

The overlapping ImageNet-Ext200 indices, using one-based numbering, are:

```text
29, 46, 52, 107, 146, 149, 150, 175, 179, 193
```

I confirmed these through both source identities and exact pixel equality.

The calibration derives channel priorities using unlabeled images. This is limited transductive exposure rather than supervised label leakage. Nevertheless, 5% of the ImageNet evaluation set participated in determining the transmission support.

**Required action:** Recompute the channel template from training-only images, or evaluate downstream classification on a genuinely independent cohort. Include the calibration subset in the dataset-disjointness manifest.

The cleanest solution is to rebuild the templates using training-only data before the multi-seed rerun.

---

# 4. Data-to-document and figure integrity

## 4.1 Exact numerical discrepancies

I programmatically checked 921 numerical entries in the master guide's quantitative tables.

The following 13 entries disagree with the formal JSON beyond rounding tolerance.

| Guide line | Condition and metric | Guide | Correct value |
|---:|---|---:|---:|
| 73 | AWGN 13 dB, Det−Hua PSNR | +0.17 | **+0.18** |
| 88 | Middleton 4 dB, LMMSE Top-1 | 51.0% | **47.5%** |
| 90 | Middleton 12 dB, LMMSE Top-1 | 63.0% | **64.0%** |
| 90 | Middleton 12 dB, Det−Hua PSNR | +0.09 | **+0.08** |
| 113 | C2 α=.25, Kodak MS-SSIM | 0.9244 | **0.9252** |
| 113 | C2 α=.25, Kodak DISTS | 0.1729 | **0.1737** |
| 113 | C2 α=.25, Kodak DINO | 0.9310 | **0.9289** |
| 113 | C2 α=.25, ImageNet LPIPS | 0.2435 | **0.2494** |
| 141 | C5 α=.25, Kodak MS-SSIM | 0.8850 | **0.8857** |
| 141 | C5 α=.25, Kodak DISTS | 0.2039 | **0.2052** |
| 141 | C5 α=.25, Kodak DINO | 0.8819 | **0.8759** |
| 141 | C5 α=.25, ImageNet PSNR | 23.80 | **23.76** |
| 141 | C5 α=.25, ImageNet LPIPS | 0.3032 | **0.3091** |

The α=.25 discrepancies are concentrated in the two manually inserted highlighted rows. Nine incorrect cells occur in those two rows alone.

The remaining checked numerical entries agree with the JSON within displayed precision.

**Recommendation:** Generate every manuscript table automatically from the formal JSON. Eliminate manually transcribed highlight rows.

---

## 4.2 Confidence intervals and statistical claims

The current paired bootstrap implementation uses 5,000 resamples. Kodak metrics are averaged over two channel seeds before resampling images.

All 350 stored CI means agree with the corresponding aggregate differences within rounding tolerance. All stored intervals contain their reported means.

Independent bootstrap reproduction remains impossible because the final JSON discards per-image arrays.

### Actual Kodak24 paired PSNR results

All quantities below are in dB.

| Channel | Det − Hua, 95% CI | Det − LMMSE, 95% CI | Four-ring − fixed ZC, 95% CI |
|---|---|---|---|
| C1 | **+0.187 [0.143, 0.237]** | −0.363 [−0.444, −0.286] | **+0.039 [0.026, 0.053]** |
| C2 | +0.053 [−0.026, 0.128] | **+0.324 [0.188, 0.496]** | **+0.158 [0.102, 0.216]** |
| C3 | **+0.065 [0.031, 0.100]** | −0.339 [−0.442, −0.236] | +0.011 [−0.007, 0.029] |
| C4 | **+0.167 [0.040, 0.313]** | −0.410 [−0.513, −0.309] | **+0.076 [0.034, 0.124]** |
| C5 | +0.009 [−0.033, 0.052] | −0.596 [−0.686, −0.507] | **+0.048 [0.015, 0.083]** |

### Interpretation

- Det has higher mean PSNR than Hua in five canonical conditions.
- Only **three of five** Det-versus-Hua intervals exclude zero.
- The proposed four-ring geometry improves over the fixed ZC implementation in four of five nominal tests.
- LMMSE significantly outperforms Det in four of five canonical conditions.
- The positive C2 four-ring result is the strongest direct evidence for the probe design.

The guide selectively presents confidence intervals for favorable cases and omits the inconclusive C2 and C5 Det-versus-Hua intervals.

In particular, G:149 should explicitly disclose the inconclusive comparisons.

### ImageNet Top-1 evidence

| Channel | FullFlow − Hua | Paired 95% CI, percentage points |
|---|---:|---|
| C1 | +7.0 | [1.5, 12.5] |
| C2 | +5.5 | [−0.5, 11.5] |
| C3 | +6.0 | [0.0, 12.0] |
| C4 | +8.0 | [2.5, 14.0] |
| C5 | −2.5 | [−9.0, 4.0] |

Only C1 and C4 strictly exclude zero.

The reported +9.5 percentage-point maximum occurs at Rapp IBO=6 dB in the sweep. The canonical C2 result is +5.5 percentage points.

Use **percentage points** when reporting classification accuracy differences.

---

## 4.3 VanillaFlow versus FullFlow — The central scientific weakness

The formal JSON contains a result more serious than the guide acknowledges.

| Channel | Full − Vanilla PSNR | Full − Vanilla LPIPS | Full − Vanilla Top-1 |
|---|---:|---:|---:|
| C1 | −0.0135 | −0.00005 | 0.0 pp |
| C2 | −0.0246 | +0.00062 | −0.5 pp |
| C3 | −0.0130 | +0.00090 | −1.0 pp |
| C4 | −0.0481 | +0.00068 | 0.0 pp |
| C5 | −0.0170 | +0.000003 | −3.0 pp |

Positive LPIPS differences indicate worse performance.

### Statistically unfavorable results

- FullFlow loses Kodak PSNR in all five canonical conditions.
- Four of those PSNR losses have paired intervals entirely below zero.
- C3 LPIPS significantly worsens by approximately 0.00090, with CI [0.00043, 0.00143].
- C5 ImageNet Top-1 significantly decreases by 3.0 percentage points, with CI [−6.0, −0.5].

These are nominal intervals conditional on the trained models, before multiple-comparison correction.

FullFlow shows some small favorable DISTS and DINO differences, especially on C1. Those results do not establish broad superiority of the operator-conditioned velocity field.

**Associate Editor judgment:** The current evidence supports the usefulness of perceptual latent refinement. It does not establish that explicit operator and uncertainty conditioning improves that refinement.

G:151 must be substantially rewritten.

---

## 4.4 Other numerical and interpretive overclaims

| Guide location | Problem | Correct interpretation |
|---|---|---|
| G:22 | Official Swin collapses under all major impairments | Official Swin is strongest in PSNR on Middleton C3 |
| G:22 | LPIPS reduction 39–54% | Canonical Full versus Hua range is 38.63–51.54%. The AWGN sweep reaches 55.35% |
| G:29 | FullFlow beats every pilot baseline at k=96 | LMMSE has higher PSNR on C1, C3 and C5 |
| G:151 | Both flows exceed 45% LPIPS improvement generally | FullFlow gives 43.95% on C4 and 38.63% on C5 versus Hua |
| G:151 | Permutation collapse spans 15.1–16.9 dB | Full-versus-permuted differences span 12.03–16.66 dB |
| G:168 | α=.25 gains 0.03–0.05 dB over α=0 | C3 gains only 0.0083 dB |
| G:179 | C1 k=96 Top-1 strictly improves over Hua | Both achieve 77.0% |
| G:179 | More than 3× bandwidth saving | Only a comparison between two sampled rate points is established |
| G:188 | 16 probes average 25.34 dB | 25.33493 dB, conventionally 25.33 |
| G:189 | Two Euler steps fully converge | Four and eight steps worsen LPIPS |
| G:217 | Universal classification improvement | FullFlow loses 2.5 pp against Hua in C5 |

### Probe permutation comparison

The permuted model is evaluated with α=1 and two flow steps.

Its appropriate matched comparison is FullFlow with the original probe ordering.

| Channel | Matched PSNR degradation |
|---|---:|
| C1 | 15.14 dB |
| C2 | 16.66 dB |
| C3 | 15.84 dB |
| C4 | 14.75 dB |
| C5 | 12.03 dB |

The advertised 16.9 dB value compares Det to the permuted FullFlow setup, changing both probe ordering and decoder configuration.

---

## 4.5 Formula and terminology audit

### A. Frequency shrinkage limit is incorrect

G:45 correctly reproduces the implemented expression.

\[
\gamma_{\rm freq}
=
\operatorname{clip}
\left(
\frac{V_{\rm bet}-0.85\hat N_0/R}
{V_{\rm bet}+10^{-5}},0,1
\right).
\]

G:46 incorrectly states that large frequency variation leads to \(\gamma_{\rm freq}\rightarrow0.85\).

The correct limit is

\[
\boxed{\gamma_{\rm freq}\rightarrow1}.
\]

### B. The robust anchor is misidentified

M:513 implements

\[
w(e)=\frac{1}{1+(e/0.75)^2}.
\]

This is a Cauchy-type robust weight. The guide calls it Huber weighting.

### C. The median noise estimator is not demonstrably unbiased

I independently evaluated the implemented estimator on 1,000 AWGN frames per probe configuration, using the archived learned probes and true \(N_0=0.1\).

| Probes/subband | Mean estimated noise | Approximate bias |
|---:|---:|---:|
| 1 | 0.0880 | −12.0% |
| 2 | 0.0896 | −10.4% |
| 4 | 0.0928 | −7.2% |
| 8 | 0.0960 | −4.0% |

The empirical correction appears useful, but the unbiasedness claim fails this direct test.

The claimed exact 16-fold channel-estimation error reduction requires separate assumptions and derivation.

### D. The tail statistic is not kurtosis

M:524 computes

\[
\kappa_{\rm tail}=\log(1+\hat N_{\rm mean}/\hat N_{\rm med}).
\]

This is a mean-to-median tail indicator. Statistical kurtosis requires a normalized fourth central moment.

### E. The latent interpolation is not established as geodesic

G:51–53 implements ordinary affine interpolation and LoRA scaling.

There is no specified Riemannian metric, geodesic optimization or manifold-distance verification.

Use *latent interpolation*.

### F. The missing latent channels are not proven high-frequency channels

At k=32, the number of unselected channels is indeed 288. The support is derived from channel-importance templates.

No spectral study establishes that every omitted channel encodes high frequencies.

Similarly, for k=64 and k=96, puncturing affects the last pair within each 32-channel group, including intermediate-ranked groups. G:41 overstates protection of globally highest-priority content.

### G. The implementation supports a finite set of rates

The hardcoded RMS table and channel templates restrict the supported configuration.

Replace “arbitrary CBR and arbitrary probe budget” with the explicitly validated rate and pilot sets.

---

# 5. Figure-by-figure integrity audit

All six PNGs and corresponding PDF/SVG files exist. The PNG metadata confirms approximately 600 DPI.

The plotting library generally reads the formal JSON correctly. The exceptions below are significant.

| Figure | Data integrity | Editorial verdict |
|---|---|---|
| A1 | Correct quantitative extraction | Revise labels and readability |
| A2 | Correct CI transformation | Misleading significance labeling |
| A3 | Correct saved values | Diagnostic presentation overstates evidence |
| A4 | **Different digital-baseline protocol** | **Regenerate** |
| A5 | Correct plotted points | Incorrect direction arrow and Pareto claim |
| A6 | Correct plotted means and latencies | Revise convergence and baseline labels |

## Figure A1 — Main comparison

**P:131–225**

The plotted sweep and bar-chart values agree with the JSON.

Necessary changes:

- Remove `Pure MSE`.
- Replace the direct Hua attribution with an explicitly identified adaptation.
- Specify ImageNet-Ext200 consistently.
- Increase vertical separation between the upper x-axis labels and lower panel titles.
- Add an enlarged PSNR panel or difference plot for the closely overlapping robust neural methods.

The current shared scale makes differences around 0.05–0.2 dB difficult to inspect.

## Figure A2 — Confidence intervals and ablation

**P:232–315**

The negative scaling of LPIPS and interval-endpoint reversal are implemented correctly.

The x-axis label:

```text
Paired Gain vs. Hua-ICL (95% CI > 0 ↑)
```

is misleading because two displayed Det-versus-Hua confidence intervals cross zero.

Other concerns:

- C1 is omitted.
- PSNR and rescaled LPIPS share a numerical axis despite different units.
- The Top-1 bars start at 32%, visually exaggerating small differences.
- The five-stage comparison is neither strictly orthogonal nor uniformly parameter matched.

The learned ring geometry agrees with the archived weights and JSON.

**Recommended redesign:** Separate paired PSNR and LPIPS confidence-interval panels and include a dedicated four-ring versus ZC comparison.

## Figure A3 — Uncertainty and PCA

**P:322–368, T:514–616**

The JSON reports:

- Five-class linear-probe accuracy of 99.5%.
- Two-component explained variance of 96.66%.
- Selected-window correlation of 0.6710.
- Full-frame correlation of 0.4845.

The guide emphasizes only the selected-window result.

The implementation explicitly searches for the highest-variance 160-symbol window. It also clips noise magnitude at 3.5 before computing correlation, whereas the plotted trace uses the unclipped amplitudes.

I independently recomputed:

| Correlation definition | Pearson r |
|---|---:|
| Displayed 160-symbol raw traces | 0.7160 |
| Same traces with implemented clipping | 0.6709 |
| Full-frame clipped result in JSON | 0.4845 |

The figure should disclose the selection rule and clipping.

### PCA interpretation issue

The ridge classifier uses the original high-dimensional features, while PCA is fitted using the entire feature collection. The plotted first 45 examples per family belong to the classifier-training subset.

Consequently, the 99.5% figure is not two-dimensional PCA classification accuracy.

I also performed an independent supplementary pilot-only diagnostic using the archived front end and synthetic channel draws at 10 dB.

| Classifier inputs | Accuracy range across five CPU seeds |
|---|---:|
| Five elementary pilot statistics | 91.50–93.75% |
| Learned global operator representation | 99.25–99.75% |

The elementary statistics included complex mean channel response, subband variance, median residual and maximum residual.

This supports the presence of useful impairment information in the learned representation. It also demonstrates that the five fixed channel classes are relatively easy to distinguish using simple statistics.

A stronger test should interpolate impairment severities, mix impairments, and predict continuous unknown physical parameters.

## Figure A4 — Critical protocol inconsistency

**P:405–431**

The figure uses:

```python
nr_eng.transmit_image_over_channel(
    ...,
    23,
    10.0 ** (snr_v / 10.0),
    ...
)
```

This invokes the legacy fixed-length 1,024-symbol codec in F:1046–1097.

The formal evaluation instead uses 24 variable-length 1,008-symbol TBs.

| Item | Formal JSON evaluation | Figure A4 |
|---|---|---|
| TB length | 1,008 | 1,024 |
| TB count | 24 | 23 |
| Available coded symbols | 24,192 | 24,192 |
| Coded symbols used | 24,192 | 23,552 |
| Occupancy | 100% | 97.35% |
| CQI | Independent sounding | Direct nominal SNR |
| RNG handling | Fresh sequential draws | Explicit state reset in callback |

The legacy path therefore leaves 640 symbols outside the coded payload.

The callback's RNG reset is unnecessary. The current legacy function invokes the channel once, so this alone does not establish actual two-pass noise replay.

Additionally, the neural reconstructions are independently regenerated with seed 7201, rather than loaded from the exact formal evaluation outputs.

**Required action:** Regenerate Figure A4 through the same evaluation function and saved per-image realizations used for the quantitative tables.

The current visual comparison cannot be certified as implementing the formal protocol.

## Figure A5 — RDP and multi-CBR

**P:507–578**

The plotted C2 values agree with the JSON.

Two explicit plotting errors remain.

1. P:542 reverses the LPIPS axis so lower values appear to the right, while P:545 says `← Better`.
2. P:541 hardcodes `Official Swin: 18.9dB, LP 0.50`. The current rounded values are consistent, but the annotation should come directly from the JSON.

The plotted trajectory is also incorrectly characterized as a Pareto frontier.

On C2, α=.25 strictly dominates α=0 in both displayed metrics. The α=0 point therefore cannot belong to that empirical two-objective Pareto frontier.

Use **single-model distortion–perception trajectory**.

## Figure A6 — Overhead, NFE and latency

**P:585–657**

The averaging code and latency extraction are correct.

The actual probe means are:

| Probes | Hua PSNR | OMA-Det PSNR |
|---:|---:|---:|
| 16 | 25.4068 | 25.3349 |
| 32 | 25.6570 | 25.5844 |
| 64 | 25.7978 | 25.8746 |
| 128 | 25.7764 | 25.9060 |

The 64-probe operating point is a reasonable engineering choice.

However, observe the Stage-1A training probabilities in T:359–362:

\[
P(R=1,2,4,8)=(0.06,0.10,0.74,0.10).
\]

The default 64-probe configuration receives 74% of training batches. Stage-1B receives only 64-probe training.

The observed knee is consequently confounded by the training distribution.

### NFE convergence is overstated

| NFE | Rapp LPIPS | C5 LPIPS |
|---:|---:|---:|
| 0 | 0.3214 | 0.3797 |
| 1 | 0.1805 | 0.2406 |
| 2 | **0.1779** | **0.2386** |
| 4 | 0.1813 | 0.2464 |
| 8 | 0.1948 | 0.2677 |

Increasing NFE beyond two clearly worsens LPIPS.

This establishes a **two-step empirical optimum under the trained discretization**. It does not establish numerical convergence.

Moreover, NFE=0 also disables LoRA and latent refinement, introducing another experimental confound.

---

# 6. Latency and complexity reconciliation

The master latency table is numerically consistent with the formal JSON.

| System | TX ms | RX ms | 256² total ms | Kodak total ms |
|---|---:|---:|---:|---:|
| BPG + NR LDPC | 440.03 | 36.51 | 476.54 | 3,080.58 |
| Official Swin | 9.66 | 9.67 | 19.33 | 52.37 |
| Subband-LMMSE | 9.94 | 10.45 | 20.39 | 53.30 |
| Hua adaptation | 9.98 | 11.71 | 21.69 | 56.54 |
| OMA-Det | 10.05 | 14.21 | 24.26 | 57.84 |
| OMA-Flow, 1 step | 10.07 | 24.43 | 34.50 | 72.86 |
| **OMA-Flow, 2 steps** | **10.30** | **28.98** | **39.28** | **77.58** |
| OMA-Flow, 4 steps | 10.10 | 37.42 | 47.52 | 86.12 |
| Same flow, 50 steps | 10.45 | 237.19 | 247.64 | 279.49 |

The arithmetic behind the advertised ratios is correct:

- \(247.64/39.28=6.30\).
- \(476.54/39.28=12.13\).
- \(1000/39.28=25.46\) images/s.

For completeness, the paper must also report:

- FullFlow takes **2.03×** the latency of Official Swin.
- FullFlow takes **1.81×** the latency of the Hua adaptation.
- FullFlow takes **1.62×** the latency of OMA-Det.
- Full-resolution Kodak throughput is approximately **12.9 images/s**.

The A800 identity is printed by the script. The JSON lacks an automatically captured system manifest, device properties and raw timing samples.

These are verified reported numbers, not independently reproduced hardware measurements.

---

# 7. Harsh TWC / JSAC reviewer objections

## Reviewer objection 1 — The attributed Hua baseline is materially different from the published method

**Severity: Potential rejection by itself.**

The master guide characterizes Hua et al. as relying on fixed, constant-amplitude single-ring pilots.

The referenced [Hua et al. paper](https://arxiv.org/pdf/2512.01567), published in [IEEE TWC 2026](https://doi.org/10.1109/TWC.2026.3697658), describes normalized Gaussian pilots and a GPT-2-family decoder-only ICL denoiser with two attention layers, four heads and 64-dimensional embeddings.

The local implementation uses:

- Fixed Zadoff–Chu pilots.
- A three-layer Transformer encoder.
- 128-dimensional embeddings.
- Subband-local processing.
- An LMMSE residual architecture.
- A SwinJSCC backbone and custom auxiliary objectives.

These are substantial changes.

Most importantly, **Gaussian pilots already exhibit radial diversity**. The motivation that Hua's published pilot design cannot probe radial nonlinearities is therefore unsupported.

### Required remedy

Include the following controls:

1. Hua-inspired Swin with normalized Gaussian pilots.
2. Hua-inspired Swin with ZC pilots.
3. OMA with Gaussian pilots.
4. OMA with deterministic four-ring pilots.
5. OMA with learned four-ring pilots.
6. OMA with unconstrained learned pilots.

Label the present baseline **Hua-inspired subband ICL adaptation**.

This experiment determines whether the proposed innovation comes from radial diversity, learned geometry, receiver architecture or optimization.

---

## Reviewer objection 2 — The proposed method loses the strongest distortion baseline

**Severity: Critical to the paper's positioning.**

Subband-LMMSE is a particularly strong comparator.

Relative to it, OMA-Det changes Kodak PSNR by:

| Channel | ΔPSNR |
|---|---:|
| C1 | −0.363 dB |
| C2 | **+0.324 dB** |
| C3 | −0.339 dB |
| C4 | −0.410 dB |
| C5 | −0.596 dB |

An obvious reviewer question is:

> Why should a receiver employ an additional 1.34 million parameters when a simpler pilot-based estimator achieves higher distortion-oriented performance in four of five operating conditions?

The existing evidence makes universal physical robustness difficult to defend.

### Highest-leverage architectural improvement

Preserve the conventional estimator through an adaptive residual structure:

\[
\hat s
=
\hat s_{\rm LMMSE}
+
g(C_{\rm op},\hat\sigma)
\odot
\Delta s_\theta,
\qquad 0\leq g\leq1.
\]

Train the receiver to suppress unnecessary corrections in approximately linear conditions.

Also investigate the loss imbalance. The LMMSE baseline optimizes image MSE alone, whereas OMA receives strong symbol and uncertainty penalties that can constrain end-to-end representation learning.

A matched image-MSE-only comparison is essential.

---

## Reviewer objection 3 — The perceptual benefit may come entirely from LoRA and LPIPS training

**Severity: Critical to generative novelty.**

The current ablation changes several mechanisms simultaneously:

- Flow integration.
- Additional training.
- LPIPS optimization.
- Decoder LoRA.
- Latent refinement.
- Approximately 6.79 million additional parameters.

The present data cannot attribute the LPIPS gain specifically to flow matching.

### Required ablation matrix

| Variant | Flow | LoRA | LPIPS training | Operator guidance |
|---|---|---|---|---|
| Det | No | No | No | Front end only |
| LoRA-only | No | Yes | Yes | No |
| Residual latent refiner | No | Yes | Yes | No |
| Flow without FM objective | Yes | Yes | Yes | No |
| VanillaFlow | Yes | Yes | Yes | No |
| Flow + uncertainty | Yes | Yes | Yes | Uncertainty |
| Flow + operator tokens | Yes | Yes | Yes | Operator |
| FullFlow | Yes | Yes | Yes | Both |

A parameter-matched direct residual predictor is particularly important.

The flow starts from a deterministic latent estimate and uses deterministic integration. The current system does not demonstrate posterior sampling or generative diversity.

Manuscript terminology should reflect deterministic conditional latent refinement unless further experiments support stronger claims.

---

## Reviewer objection 4 — The LPIPS comparison is objective-mismatched

**Severity: High.**

FullFlow explicitly optimizes LPIPS-Alex and is evaluated using LPIPS-Alex.

The main baselines do not receive equivalent perceptual training.

Consequently, the reported 40–50% LPIPS reductions cannot directly establish the superiority of the physical operator framework or the proposed flow architecture.

### Required baselines

- Subband-LMMSE + perceptual LoRA.
- Hua-inspired ICL + perceptual LoRA.
- Official Swin + perceptual fine-tuning.
- OMA + direct latent residual refiner.

Match the perceptual objective, decoder adaptation capacity, optimization steps and training data.

Retain DISTS, DINO and downstream classification as complementary evaluation metrics. Add an independently trained perceptual metric or a blinded human preference study if perceptual quality remains central.

---

## Reviewer objection 5 — Missing AGC and control-plane accounting

**Severity: High.**

The scientific comparison should specify the total physical resource model:

\[
N_{\rm total}
=
N_{\rm payload}
+
N_{\rm pilot}
+
N_{\rm AGC}
+
N_{\rm control}
+
N_{\rm sounding}.
\]

All methods need a consistent treatment of:

- AGC headers.
- MCS and transport-block signaling.
- CQI feedback.
- Pilot positions.
- Frame synchronization.
- Channel coherence and sounding amortization.

A useful sensitivity experiment would compare ideal headers, protected headers, corrupted headers and no explicit AGC header.

The existing results can remain as an ideal-control-channel benchmark.

---

## Reviewer objection 6 — Test-time α selection and Pareto claims

**Severity: High.**

The current code evaluates a fixed α grid. It does not perform an explicit per-image ground-truth optimization.

That is acceptable for characterizing a controllable decoder.

The problem arises when the guide retrospectively selects the most favorable operating point and presents it as a practical adaptive policy.

### Correct positioning

| Operating policy | Scientific defensibility |
|---|---|
| Fixed α chosen by the application | Strong |
| Fixed α chosen on independent validation data | Strong |
| α predicted from receiver-available observations | Strong if independently evaluated |
| Best α selected separately for each test condition using reported ground truth | Oracle reference only |
| Best α selected per test image using ground truth | Invalid as a deployable comparison |

The observed α=.25 improvements over α=0 are:

| Channel | PSNR change | LPIPS reduction |
|---|---:|---:|
| C2 | +0.0457 dB | 16.6% |
| C3 | +0.0083 dB | 17.6% |
| C5 | +0.0302 dB | 13.0% |

These are promising operating points. The PSNR increments remain small and lack paired uncertainty intervals.

Also, α=.25 does not establish general strict dominance over the strongest baselines.

At C5, for example:

| Method | PSNR | LPIPS | Top-1 |
|---|---:|---:|---:|
| LMMSE | **25.54** | 0.3555 | 46.5% |
| OMA α=.25 | 24.97 | **0.3305** | **49.5%** |

This is a genuine tradeoff.

---

## Reviewer objection 7 — Insufficient statistical replication

**Severity: High.**

The current confidence intervals account primarily for image sampling.

They do not establish robustness to:

- Independent training initializations.
- Different training orders.
- Channel-seed variability.
- Alternative test cohorts.
- Multiple hypothesis testing.

The current protocol uses two neural channel seeds for Kodak, one for the 256-resolution datasets, and separately seeded digital simulations.

For ImageNet-Ext200, one additional correctly classified image changes accuracy by 0.5 percentage points.

### Recommended statistical protocol

| Component | Recommended minimum |
|---|---|
| Training replications | 3 independent seeds |
| Kodak channel draws | 10 per condition |
| ImageNet classification cohort | 1,000 or more independent images |
| Digital BLER evaluation | Sufficient blocks for stable outage estimates |
| Primary significance tests | Predeclared paired comparisons |
| Multiple comparisons | Holm correction or clearly exploratory reporting |
| Archival evidence | Per-image, per-seed results |

Use a hierarchical or clustered bootstrap that respects repeated channel draws and training replications.

---

## Reviewer objection 8 — Probe permutation does not establish physical causality

**Severity: Medium-high.**

Shuffling received probes destroys their correspondence with known transmitted probes.

A conventional LS or LMMSE receiver would also fail when supplied with incorrectly paired pilot observations.

The dramatic collapse demonstrates dependence on pilot correspondence. It does not isolate the value of multi-ring nonlinear probing or operator-token conditioning.

Include more discriminating controls:

- Jointly permute transmitted and received pilot pairs.
- Permute only within each subband.
- Shuffle operator tokens between frames while retaining the correct physical equalizer.
- Replace operator tokens with their dataset mean.
- Remove uncertainty inputs while preserving identical front-end estimates.
- Compare learned and fixed probe geometries using an identical receiver.

---

# 8. Recommended publication strategy

## 8.1 Strongest defensible scientific contributions

I would organize the paper around three contributions.

### Contribution 1 — Resource-accounted learned probing for nonlinear JSCC

The strongest existing physical result is the C2 four-ring improvement over the matched fixed-ZC OMA architecture:

\[
\boxed{+0.158\ {\rm dB},\quad
95\%\ {\rm CI}\ [0.102,0.216]}.
\]

The improvement over Subband-LMMSE is also encouraging:

\[
\boxed{+0.324\ {\rm dB},\quad
95\%\ {\rm CI}\ [0.188,0.496]}.
\]

These should be the starting point for the nonlinear-probing argument, subject to the Gaussian-pilot and initialization controls.

### Contribution 2 — Single-model controllable distortion–perception decoding

The α mechanism provides a useful continuous decoder control with a functional deterministic bypass.

The quantitative evidence supports a substantial distortion–perception tradeoff, including attractive intermediate operating points.

Avoid claiming that the entire continuous Pareto frontier has been recovered.

### Contribution 3 — Multi-rate operation under held-out impairment models

The architecture supports three jointly trained rates, variable pilot budgets, and several unseen impairment parameterizations.

This is a sound engineering contribution.

Describe it as **jointly trained multi-rate operation without rate-specific retraining**. All three tested rates already occur during training.

## 8.2 Claims to remove immediately

| Current claim | Recommended replacement |
|---|---|
| All eleven audit issues closed | Implementation and protocol verification with disclosed limitations |
| Pure MSE comparison | Distortion-oriented comparison without perceptual loss |
| Strict equation-disjoint training | Held-out impairment laws and parameterizations |
| Strict superiority across five channels | Higher mean PSNR than the local ICL adaptation in five canonical conditions |
| Unbiased noise estimator | Empirically corrected robust noise estimator |
| Precisely calibrated posterior uncertainty | Supervised error-magnitude prediction |
| Universal zero-parameter-difference ablation | Equal total parameter counts for the two flow variants |
| FullFlow proves operator-guided generative superiority | Additional guidance provides limited incremental benefit |
| More than 3× bandwidth saving | Lower LPIPS at one-third the tested bandwidth in the specified Rapp condition |
| Full numerical convergence in two steps | Best observed LPIPS at two integration steps |
| Mobile real-time deployment | Measured A800 codec processing latency |
| Unmodified Official SwinJSCC | Official pretrained Swin backbone with fixed-support protocol adaptation |

## 8.3 Suggested manuscript title

**Multi-Amplitude Pilot Probing and Controllable Latent Refinement for Image JSCC Under RF Impairments**

I would retain `Swin-OMA-Flow` as the system name while making the title emphasize the experimentally defensible contributions.

---

# 9. Prioritized pre-submission action plan

| Priority | Required action | Expected impact |
|---|---|---|
| **P0** | Correct the 13 numerical discrepancies | Data integrity |
| **P0** | Remove calibration/test overlap | Evaluation validity |
| **P0** | Fix initialization seeding and checkpoint validation | Reproducibility |
| **P0** | Implement Gaussian-pilot Hua-inspired controls | Baseline credibility |
| **P0** | Regenerate A4 through the formal digital evaluation path | Figure integrity |
| **P0** | Correct pure-MSE, statistical and equation-disjoint claims | Editorial credibility |
| **P1** | Run matched LPIPS/LoRA/direct-refiner controls | Establish flow novelty |
| **P1** | Run multi-seed and multi-channel-draw experiments | Statistical robustness |
| **P1** | Evaluate protected AGC and sounding overhead | Communication-system fairness |
| **P1** | Improve linear-channel performance or explicitly limit the operating scope | Competitive positioning |
| **P2** | Add calibrated uncertainty diagnostics and mixed impairments | Mechanistic evidence |
| **P2** | Report timing distributions and complete manifests | Engineering reproducibility |

---

# 10. Final Associate Editor assessment

| Evaluation dimension | Current assessment |
|---|---:|
| Technical implementation quality | 7.5/10 |
| Physical-model rigor | 6/10 |
| Baseline fairness | 4/10 |
| Statistical rigor | 5/10 |
| Reproducibility | 4.5/10 |
| Experimental breadth | 8/10 |
| Figure presentation | 7/10 |
| Scientific novelty demonstrated by current evidence | 5.5/10 |
| Manuscript readiness | 4.5/10 |

**My central conclusion is that this is a promising research prototype with an overstated experimental narrative.**

The strongest positive findings are genuine active flow supervision, correct variable-length LDPC construction, a statistically encouraging nonlinear four-ring probe advantage, verified parameter totals and a useful controllable perceptual decoder.

The most dangerous negative findings are equally substantive:

1. The published Hua method is mischaracterized.
2. Ten evaluation images participated in template calibration.
3. Initialization parity is broken.
4. FullFlow lacks demonstrated incremental superiority over VanillaFlow.
5. The strongest conventional distortion baseline wins four of five canonical channels.
6. Figure A4 uses a different digital communication protocol.
7. Thirteen documented quantitative entries disagree with the formal results.

**I would authorize targeted experimental revision immediately and postpone the final TWC/JSAC manuscript claims until the P0 and principal P1 experiments are complete.** The existing evidence is valuable, but the current declaration of complete audit closure should be withdrawn.