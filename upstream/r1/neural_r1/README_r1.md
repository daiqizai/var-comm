# S2-PLH neural R1

The default codec uses frozen DCVC-RT with zero new learned parameters, one
conditional-mean reconstruction per partial stream, Q4.12 checkpoints and a
16-bit state tag. The experiments use only the ten DAVIS calibration clips
and synthetic AWGN. No fading traces or evaluation clips enter calibration.

## Reproduce

Run from `neural_r1` in the supplied workspace. The environment script pins
physical GPU 3, the frozen Python 3.10 environment, the requested import
paths, and local runtime caches. It disables Python bytecode writes. The old
neural core provides read-only DCVC model code and the checked rANS extension.
The pilot directory provides the two original CVPR 2025 checkpoints.
The PyTorch inference fallback message is expected.

```bash
source env.sh
sha256sum -c SHA256SUMS
"$P" test_neural_r1.py
```

To regenerate all measurements run the following in order. Runtime-dependent
timings will change the checksums. The LDPC script builds its small CPU
decoder under `runtime_r1/neural`.

```bash
source env.sh
"$P" source_cal.py
"$P" entropy_drift_audit.py
"$P" timing_audit.py
"$P" awgn.py
"$P" fbl_theory.py
"$P" canary.py
"$P" test_neural_r1.py
sha256sum *.py *.c *.sh *.md *.json > SHA256SUMS
```

## Wire format and state

Negotiate `size=(height,width)`, `tag_bits` and `fixed` before a session.
Supply normalized FP32 CUDA tensors in NCHW format. Codec inputs are YCbCr.
Session quality measurements take RGB in [0,1]. Treat returned reference
tensors as immutable because fingerprints are cached. In fixed mode, use
only codec-produced states or canonicalize external picture and feature
tensors with `checkpoint` before use. The stored values are exact multiples
of 1/4096 in FP32. The neural operations themselves remain floating-point.

| Tag bits | Header bytes per TB | Salt choices | Check |
|---:|---:|---:|---|
| 0 | 2 | 1 | Active parent, no sequence or digest check |
| 4 | 3 | 8 | Sequence and V1 low nibble |
| 8 | 3 | 4 | Sequence and first digest byte |
| 16 | 4 | 4 | Sequence and first two digest bytes |

Byte zero contains intra, part, padding, two cut bits, two scale bits and
the parent sequence bit, most significant first. Byte one contains QP in
its top six bits. The low two bits hold salt for 8/16-bit modes and are
zero otherwise. The four-bit mode packs digest and three salt bits in byte
two. Multi-byte tags are big endian. The unsalted BLAKE2s input concatenates
each shape string and contiguous signed int16 bytes in picture then feature
order on this little-endian host. A second BLAKE2s hashes that fingerprint
and one salt byte. Intra has no parent. The sequence bit toggles on inter.
This guard detects accidental desynchronization. It provides no authentication.

Cut zero sends a single complete stream. Intra cuts 1 through 3 and inter
cut 1 send z plus the indicated prefix. The optional second packet carries
the remaining residuals. Omitting detail imputes zero residual at every
missing stage, recursively updating the prior. A truncated intra prefix
uses the same representation as a split with absent detail. The single
stream fitter can truncate intra at the smallest scale. The four supported
linear scales are 1, 3/4, 1/2 and 1/4. Padding sets bit 5 of byte zero and
appends 0x80 followed by zero fill. Decoding checks the exact rANS terminal
state and cursor independently for every received stream.

## API and feedback

- `S2PLHCodec.encode(x, ref, q, split, idx)` returns packets and the full
  TX reconstruction. Use `decode(first, detail_or_None, ref)` for RX.
  `fit(x, ref, caps)` returns packets, full, base and fit metadata. Caps
  include framing. The fitter inverts measured log lengths, corrects errors
  with actual bytes and returns the first feasible probe. It does not
  guarantee the highest feasible QP. Catch `NoFit` for exhausted grants.
- `TransceiverSession.step` simulates first and detail delivery and flipped
  feedback. Two parent slots support rollback. Three failed probes request
  intra. Known competing states guide salt selection. `receive` records
  the selected parent comparison and compares homologous TX/RX children
  after successful decoding. Pass the TX base if only the prefix arrived.
  Guards, invalid terminations, erasures and malformed headers are distinct.
  A streak counts consecutive valid silent mismatches. PSNR loss is signed
  expected minus actual, with a 10⁻¹² RGB8 MSE floor.
- For policy integration see `canary.py`. Call `observe(delayed_db,
  pilot_var, k1)` with variance in dB², then `session.plan`. It selects
  grants and measures TX-local rate and RGB8 errors. Pad to `Action.caps`.
  IR uses the same TB for RV2. PLH sends detail on first ACK. Call policy
  `feedback(action, ack)` with the observed first CRC bit and session
  `feedback` with the inferred child and alternate. Keep tracker data
  outside policy inputs. A source fit may change the predicted QP or scale.
- `FBLProgressiveController` searches G0, IR at 0.67/0.75/0.80 and PLH at
  0.50/0.57/0.67/0.75, rounding to integer REs. It uses the supplied 13
  MCS pairs, py3gpp TBS, a delayed innovation EWMA and binary PPV posterior
  moments with variance adaptation proportional to squared posterior shift.
  Knobs default to lambda_re 0, ewma_beta 0.15, gop_decay 0.9 and
  sigma_floor 0.1 dB. Ablations are full, no_var_tracking, no_ack_posterior,
  no_online_alpha, myopic_r0, fixed_eta_57 and two_mode_only. The last keeps
  G0 and PLH. The fixed split applies only to PLH. Source calibration in the
  policy and byte correction inside the packet fitter are separate.

## Measurements

`source_cal_r1.json` records 1,200 rows over four scales and six QPs.
`canary_r1.json` contains 140 successful full-state comparisons under
error-free delivery with constant 9 dB delayed CSI. The policy selected G0
119 times, IR 14 times and PLH 7 times. A constant observation does not
guarantee a single mode.

At QP 32 on 140 frames the FP32 and synchronized Q4.12 runs both had zero
state mismatches. Mean RGB8 PSNR changed from 27.64665 to 27.65824 dB
(+0.01159 dB), with 77,885 versus 77,967 framed bytes. This is a same-QP
comparison on one GPU configuration. It establishes neither a matched-rate
gain nor cross-hardware arithmetic determinism. Across all 130 FP32 inter
feature maps, RMS was 0.18841108, population standard deviation 0.18840923
and absolute p95 0.40374166. No values clipped. The entropy audit reports
σ/RMS and −20 log₁₀(σ/RMS) per perturbation.

The feedback audit conditions on a flipped detail ACK and a correct sequence
bit, using the same 1,000 full/base pairs for all widths. It disables active
salt separation to measure raw collision risk. Overhead is both headers
divided by the unframed split payload. No valid silent drifts occurred here.
A separate one-bit feature injection in the tests produces a valid but
different child and exercises drift loss, streaks and termination recovery.

| Tag bits | Overhead | Guard rejects | Collisions | Invalid terminations | Silent frames |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.726% | 0 | unguarded | 1000 | 0 |
| 4 | 1.089% | 946 | 54 | 54 | 0 |
| 8 | 1.089% | 997 | 3 | 3 | 0 |
| 16 | 1.452% | 1000 | 0 | 0 | 0 |

For uniform independent 16-bit outputs, one comparison collides with
probability 1/65536 and two distinct salts with probability 2⁻³².
Only one salt is carried per TB. Zero observed collisions cannot verify
such small probabilities.

### GPU 3 steady-state wall latency

Each cell gives mean / p50 / p95 milliseconds. The A800 runs used 20 warm-up
and 100 timed inter frames per size, synchronized around each operation,
with uncached reference fingerprints. The HD inputs are resized cal frames.
Search includes a local base reconstruction. Raw observations and budgets
are in `timing_audit.json`.

| Resolution | Split encode | Fit | Base RX | Full RX | Mean probes |
|---|---|---|---|---|---:|
| 256×256 | 16.32 / 15.91 / 20.34 | 32.59 / 30.87 / 44.20 | 14.80 / 15.06 / 19.40 | 15.21 / 15.36 / 20.33 | 1.53 |
| 1280×720 | 118.77 / 122.83 / 144.82 | 203.25 / 207.63 / 280.61 | 104.21 / 108.28 / 119.32 | 106.70 / 111.75 / 133.54 | 1.27 |

### Wireless model

The pooled AWGN shared-offset fit missed the requested targets (R² 0.9055,
MAE 0.0667). Separate RV0 and RV0+RV2 offsets achieved R² 0.9984 and MAE
0.00964 in sample, and 0.9968 and 0.01324 when leaving out one SNR at a
time. These are pooled metrics. Individual curves can miss the targets.
Nine-node prediction averaged 0.02046 ms for three probabilities, excluding
policy search. Against higher-order integration the single-shot BLER mean
absolute error was 0.0270 and maximum 0.1726 on the theory grid.

See `theory_notes_r1.md` for the conditional dominance proof, assumptions
and counterexamples. The 494-point grid includes σ = 0 controls and matches
expected charges to within 6 × 10⁻¹² RE. It does not support an unconditional
uncertainty threshold or universal monotonicity of the optimal split.
