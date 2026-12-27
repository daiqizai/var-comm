# R003-EXP3 · BSDS300 burst loss and the dual-precision SLA

**Development decision — MMI failed.** The locked burst policy had higher mean
remote utility at all nine PSNR cells. Only 30/32 dB cleared the simultaneous
lower-bound criterion. At 30/34 dB the bound equaled 0.05, which fails the
strict inequality. None of the four adjacent blocks passed, and no cell
reversed the ex-ante action. Archive Cand-5 at the development stage.
No confirmation data were used.

## Locked evaluation

Each row compares the codecs selected independently on 50 calibration images
at independence and at perfect co-loss. All values below use the same 100
evaluation images. The CI is the marginal two-sided 95% interval for D₅.
The last column is the one-sided 95% simultaneous lower bound within each
four-cell block containing the cell. Values are rounded here. Full precision,
all fixed-codec results, the five-point sweeps, calibration scores, policy
values and block decisions are in [dev_summary.json](dev_summary.json).

| Coarse/fine dB | Ind code | Burst code | V ind | V burst | D₅ | 95% CI | Sim. lower |
|---|---|---|---:|---:|---:|---:|---:|
| 26/32 | C6 | C2 | 0.1615 | 0.2120 | 0.0505 | [0.0230, 0.0795] | 0.0195 |
| 26/34 | C1 | C2 | 0.1620 | 0.1720 | 0.0100 | [−0.0200, 0.0420] | −0.0240 |
| 26/36 | C1 | C2 | 0.1380 | 0.1400 | 0.0020 | [−0.0225, 0.0285] | −0.0260 |
| 28/32 | C1 | C2 | 0.1575 | 0.1970 | 0.0395 | [0.0055, 0.0750] | 0.0010 |
| 28/34 | C1 | C2 | 0.1335 | 0.1570 | 0.0235 | [−0.0065, 0.0540] | −0.0105 |
| 28/36 | C1 | C2 | 0.1095 | 0.1250 | 0.0155 | [−0.0090, 0.0410] | −0.0125 |
| 30/32 | C2 | C2 | 0.0920 | 0.1840 | 0.0920 | [0.0690, 0.1150] | 0.0665 |
| 30/34 | C2 | C2 | 0.0720 | 0.1440 | 0.0720 | [0.0530, 0.0925] | 0.0500 |
| 30/36 | C1 | C2 | 0.0870 | 0.1120 | 0.0250 | [0.0010, 0.0495] | −0.0020 |

At 30/32 dB both regimes chose the split stream. Either half alone
produced zero SLA utility there, so doubling the joint arrival probability
doubled expected remote utility. Even the largest burst lower bound across
the grid was only 0.1780. Adaptive-True-q, Best-Fixed-Action and Shuffled-q
all earned **0.40** in every cell because calibration always selected local
processing. The envelope measures the best calibration choice among these
six implementations. Evaluation scores never change that choice.

## Error-norm sensitivity

Both error metrics use absolute luminance error divided by 255. The coarse
and fine tests are inclusive upper thresholds of 24/255 and 10/255.
The 95th percentile uses linear interpolation over all pixels per image.
These diagnostics have independent calibration locks and do not enter MMI.

| Metric | Ind code | Burst code | V ind | V burst | D₅ | 95% CI |
|---|---|---|---:|---:|---:|---:|
| Maximum absolute error | C2 | C2 | 0.0100 | 0.0200 | 0.0100 | [0.0040, 0.0180] |
| 95th percentile | C1 | C2 | 0.1545 | 0.1580 | 0.0035 | [−0.0245, 0.0335] |

## Wire and source specifications

The runner pins the certified development manifest by SHA-256, checks image
IDs, disjointness and JPEG digests, and opens only official training JPEGs
listed in `dev_cal` and `dev_eval`. It crops the RGB center with top and left
offsets rounded down, then applies Pillow's BT.601 conversion to 8-bit L.
The source field is 256 × 256, or 65,536 uncompressed bytes.

Each packet includes an eight-byte big-endian header. It carries magic M,
a packed codec ID (3 bits), description index (1 bit) and parameter index
(4 bits), width and height minus one, preview and detail quality bytes,
and a two-byte preview length. Preview quality 255 means absent. WebP
contains the coded dimensions. The parameter indexes a Gaussian radius
for full streams or a quantizer step for residuals. Payload starts with
the optional preview. Oversize packets raise an assertion at both ends.
No source data or encoder state are arguments to the decoder. With neither
packet it returns constant 128.

| Code | Payload design |
|---|---|
| C1 | Repeat one complete full-resolution packet, including description index 0, byte for byte. |
| C2 | Split a full-resolution WebP across two 2,040-byte bodies. Zero-pad the tail and use the RIFF length when joining. Either single packet returns 128. Headers leave 4,080 stream bytes in the 4,096-byte wire budget. |
| C3 | Repeat a preview of up to 600 bytes, with a different half of a full-resolution stream of up to 2,880 bytes in each description. |
| C4 | As C3, with 350 preview bytes and up to 3,380 full-stream bytes. |
| C5 | Repeat a 350-byte-budget low-frequency preview. Code complementary even and odd row-plus-column residuals as 256 × 128 WebP rasters. For one packet, combine horizontal and vertical four-tap cubic estimates weighted by inverse local contrast. For two, interleave the decoded samples directly. |
| C6 | Use the C1 full stream in packet 0. Packet 1 carries a preview of up to 450 bytes and a full-field quantized WebP residual of up to 1,590 bytes against the decoded first stream. |

The encoder searches integer WebP qualities from 100 down to 0 with method
4 for full streams, sharing candidates across budgets. If none fits, it
tries progressively stronger Gaussian prefilters at full resolution. C1
and C6 needed this on the same 3 calibration and 5 evaluation images.
The other full streams needed no filtering. Auxiliary streams use bounded
binary quality search. Preview sides start at 96 pixels and shrink if Q0
overflows. Residual coding rounds and clips signed differences around 128
using the first feasible step from 0.25 through 16 in powers of two.
Preview success is empirical. At 26 dB, the single-packet C3 and C4 previews
met the coarse target on 29 and 16 of 100 evaluation images respectively.

## Estimation and controls

* PSNR is 20 log10(255 / RMSE), with 99 dB for zero error. Award 0.20
  for reaching the coarse threshold and another 0.80 for reaching the fine
  threshold. Evaluate the entire field in states 00, 10, 01 and 11.
* At marginal arrival 0.5, compute
  `V(q) = q(U11 + U00) + (0.5 − q)(U10 + U01)` analytically.
  All arrays labeled by q follow `[0, 0.1, 0.25, 0.4, 0.5]`.
  Fixed-codec `Delta = U11 − U10 − U01 + U00` is the slope of V.
  The burst-minus-independent difference for one fixed codec is Delta/4.
* Maximize calibration mean V separately for each SLA and each q.
  Integer scoring resolves exact ties in favor of the lowest codec ID.
  Store and reload the lock before dispatching evaluation work. For D₅
  subtract the independent selection at 0.25 from the burst selection at 0.5.
* Use equal regime priors. Adaptive-True-q compares each calibration-selected
  remote mean with 0.40. Best-Fixed-Action makes one comparison using their
  average. Ties favor local. Shuffled-q averages exactly over independent
  balanced labels for the action, keeping transmission regime-specific.
  Shuffled-q-joint also shuffles codec choice. Best-Fixed-Pair fixes both.
* Use 10,000 paired image-cluster resamples of 100 images with replacement
  (NumPy default RNG, seed 20261228). Reuse the same indices across all
  states, codecs and cells, keeping calibration fixed. Report the central
  95% percentile interval and one-sided 5th and 95th percentile bounds.
  Use the 1.25th percentile for each D₅ lower bound by Bonferroni within
  each contiguous 2 × 2 block. MMI requires all four bounds strictly above
  0.05 and a cell in that block with independent upper bound below 0.38
  and burst lower bound above 0.42.

## CPU reproduction and verification

Run in this directory with the frozen Python 3.10.12 environment active
(NumPy 2.2.6, Pillow 12.2.0, libwebp 1.6.0). Set `LOCAL_STATE_DIR` to
the private state root. Use a fresh subdirectory for a repeat run.
The runner creates the raw JSONL and lock exclusively to protect existing
receipts. To verify an existing run, skip the runner command.

```bash
set -eu
: "${LOCAL_STATE_DIR:?Set the private state root}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
MANIFEST="$LOCAL_STATE_DIR/splits/R003/dev_only/bsds300_dev_manifest.json"
OUT_DIR="$LOCAL_STATE_DIR/raw_outputs/R003_exp3"
export TMPDIR="$OUT_DIR"
python -m unittest -v test_exp3
python run_exp3.py --manifest "$MANIFEST" --out_dir "$OUT_DIR" --summary_out dev_summary.json
python verify_exp3.py --manifest "$MANIFEST" --out_dir "$OUT_DIR" --summary_out dev_summary.json
```

Keep `dev_per_image.jsonl` and `dev_cal_lock.json` private. The JSONL has
50 calibration rows followed by 100 evaluation rows, with real base64 packets
and per-state metrics. The verifier replays all 600 calibration and 1,200
evaluation packets, reconstructs the lock and every summary table, and
requires absolute numeric discrepancies below 1e-12. A separate calculation
cross-checks selection, fixed-codec slopes, sweeps and bootstrap bounds by
direct indexing. Observed evaluation lengths were 680–2,048 bytes.
Maximum absolute replay and summary discrepancies were both zero.
