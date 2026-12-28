# R18-P1-PILOT · Blind-1 / R18-A1

**PILOT_VERDICT: KILL_STOP**

DCT beat Topo-CF on all six tiles, averaging **0.881113 m** against **2.648833 m**.
The sender chose DCT on every tile without seeing the receiver queries. Topo-CF won
three tiles against SSE, both transfer tiles went against it, and greedy rescoring
left its receiver MAE unchanged. S2 through S5 independently stop advancement.
S6 also stops under the review’s 64-pair specification. The all-pairs variant alone
passes S6.

Six independent AWS SRTM1 DEV tiles, four ordinary followed by two transfer tiles.
Every crop passed compressed-file and crop SHA-256 checks, [1672:1928) on both axes,
native signed metres, no voids. Each tile contributes one sixth. Pair and replicate counts
do not increase the number of independent units. No training or confirmation data.

## Immediate stops

| Gate | Result | Evidence |
|---|---|---|
| S1 Accounting | PASS | 930 scored streams, 8,192 B source and 10,320 B wire each. All 41,850 erasure checks passed. 18 infeasible arm/tile/scope rows carry no scores. |
| S2 Classical bypass | STOP | Lossless fits 0/6. At or below Topo-CF MAE — DCT-2D, Adaptive-BestClassical. |
| S3 Insufficient effect | STOP | 0.487% versus SSE, 3/6 strict wins. Requires ≥10% and ≥4 wins. |
| S4 Mechanism | STOP | R_perm = -0.591374, gain over matched mean 0.773%. Requires R < 0.50 and gain ≥5%. |
| S5 Transfer and unrestricted | STOP | Transfer -0.599%, unrestricted -12.653% versus SSE. Both must be positive. |
| S6 Compute and stability | STOP | 89.612 cumulative CPU s, 0.00 GPU min. Maximum Dijkstra difference 0 m. Primary sign changes for all pairs / 64 pairs — False / True. |

## Equal-tile bottleneck MAE in metres

Positive gain means primary Topo-CF beats that row. A dash means no six-tile estimate.
The 32 replicates are averaged within tile first. The oracle per-tile minimum across
available nonadaptive classical codecs averages 0.881113 m.
It is a receiver-informed diagnostic only.

| Arm | Protected | Unrestricted | Primary gain |
|---|---:|---:|---:|
| Base-Only | 2.673659 | 2.673659 | 0.929% |
| SSE-Rank | 2.661805 | 2.333447 | 0.487% |
| GradCurv-Rank | 2.672685 | 2.400110 | 0.892% |
| Topo-Heuristic | 2.604145 | 2.273188 | -1.716% |
| Topo-CF | 2.648833 | 2.628705 | 0.000% |
| Topo-CF-B | 2.654036 | 2.633155 | 0.196% |
| Topo-CF-64pairs | 2.671092 | 2.568635 | 0.833% |
| Topo-CF-64pairs-B | 2.658221 | 2.549404 | 0.353% |
| Topo-Greedy | 2.648833 | 2.628705 | 0.000% |
| Matched-Perm | 2.669477 | 2.551506 | 0.773% |
| Random-45 | 2.666970 | 2.561192 | 0.680% |
| Pred-Lossless | — | — | n/a |
| Pred-NearLossless | — | — | n/a |
| Haar-2D | 2.679866 | 2.679866 | 1.158% |
| DCT-2D | 0.881113 | 0.881113 | -200.623% |
| Direct-MST-Tree | 5.297198 | 5.297198 | 49.996% |
| Adaptive-BestClassical | 0.881113 | 0.881113 | -200.623% |

### Protected results by tile

| Tile | SSE | CF A | CF B | Matched | Greedy | Adaptive | Chosen mode |
|---|---:|---:|---:|---:|---:|---:|---|
| N39W106 | 2.755272 | 2.724397 | 2.720035 | 2.750092 | 2.724397 | 0.777689 | DCT-2D |
| N38W107 | 2.558451 | 2.607267 | 2.607267 | 2.604216 | 2.607267 | 0.728873 | DCT-2D |
| N44W111 | 1.012669 | 1.004286 | 1.005007 | 1.017175 | 1.004286 | 0.434304 | DCT-2D |
| N46E008 | 7.314823 | 7.213473 | 7.248028 | 7.303162 | 7.213473 | 2.267069 | DCT-2D |
| N36W112 | 0.737066 | 0.745486 | 0.745486 | 0.744434 | 0.745486 | 0.318009 | DCT-2D |
| N35E139 | 1.592550 | 1.598088 | 1.598392 | 1.597780 | 1.598088 | 0.760734 | DCT-2D |

### Bypass screening and independent evaluation

Byte counts include the header before padding. The predictor column shows the smallest
size attempted up to and including the first fit. No-fit rows remain in the CSV.
Every feasible predictive mode enters the adaptive search, with lossless taking priority.
The JSON includes every attempted size by entropy coder and step.

| Tile | Best lossless B | Best tested near B | Near MAE m | Dijkstra comparisons | Max diff m | Mean sweep ms |
|---|---:|---:|---:|---:|---:|---:|
| N39W106 | 23056 | 9764 | — | 814 | 0 | 1.000 |
| N38W107 | 22582 | 8996 | — | 814 | 0 | 1.000 |
| N44W111 | 17132 | 7684 | 2.823661 | 814 | 0 | 1.120 |
| N46E008 | 35844 | 12896 | — | 814 | 0 | 1.000 |
| N36W112 | 14576 | 7751 | 1.421901 | 814 | 0 | 1.240 |
| N35E139 | 23148 | 7874 | 4.494690 | 814 | 0 | 1.440 |

## Frozen choices and audit

* PCG64 seed 1801 reserves 128 of 1,024 blocks and draws two distinct pixels each.
  All 26,364 unordered pairs at Chebyshev separation ≥64 are identical
  across tiles and arms. The reference is computed before scoring. Four full Python
  minimax Dijkstra searches per tile check the vertex-ordered four-neighbor Kruskal
  sweep. Binary lifting also checks all eligible reference pairs on the recorded MST.
  Sweep timings average 100 calls per original raster, including a 256² answer matrix.
* Sender seeds 1811 and 1812 draw 64 locations outside the partition. Primary CF uses
  all 1611 eligible seed A pairs. B uses 1672 pairs.
  The 64-pair checks subsample each sender set without replacement. Protected gains
  versus SSE are 0.487% and 0.292% for all pairs,
  -0.349% and 0.135% for 64 pairs.
  S6 checks both protected signs. Unrestricted sensitivity is in the JSON.
* Base samples are 4×4 means quantized to 10 bits between tile extrema. Bilinear
  interpolation uses cell centres and clamped boundaries, rounded to integer metres.
  Correction streams use 64 + 5,120 + 90 + 2,880 + 38 bytes, with signed residuals
  clipped to ±127 m. Base-only replaces the corrections with padding.
* SSE uses exact clipped improvement. Geometry sums squared gradient and Laplacian.
  The heuristic sums original merge-size products at the activating pixel with stable
  row-major ties. CF ranks exact reductions in sender absolute-error sums. Score ties
  use SSE gain then block index. Shared sweeps cover all 1,024 blocks, filtering to
  896 for primary selection. Greedy refreshes the leading 64 remaining candidates
  after each selection. Permutations shuffle CF ranks within 4×4 residual-energy
  and gradient-energy quartiles, seeds 1820–1851. Random uses 1920–1951.
* All codecs pay the 64-byte header including mode byte, shape, bounds and applicable
  quantizer, entropy, probe and configuration fields. MED and horizontal delta use
  zigzag byte planes with zlib, LZMA and bzip2. PNG stores signed bit patterns as
  unsigned 16-bit samples, lossless WebP stores low/high bytes in R/G. Near-lossless
  uses rounded (X−minimum)/q before MED and tests 1,2,3,4,5,6,8,10,12,16 m in order.
  The q/2 bound follows by applying the elevation bound to every path maximum then
  taking minima. Orthonormal 2D Haar and DCT-II try integer steps from 1 upward.
  Both transforms and near-lossless use the smaller zlib/LZMA stream at first fit.
* Direct tree representatives are nearest to each 4×4 mean. Exact fine minimax
  distances weight the 8,064 coarse neighbor edges. Kruskal yields a tree rooted
  at cell 0. Directions cost 1,024 B and 4,095 12-bit heights cost 6,143 B.
  Of the remaining 1,025 B, 64 B cover framing and the four-value codebook and
  961 B correct the minimum incident height in the first 3,844 cells (2 bits each).
  The other 252 use the incident estimate. Endpoint estimates supply the raster
  RMSE proxy and are maximized with decoded tree path heights for each query.
  Adaptive compares candidate MAE on seed A sender pairs only, reusing the paid
  one-byte mode. No receiver query is passed to any encoder.
* GF(256) polynomial 0x11d, evaluation points 0–9, first eight systematic.
  Each 1,024 B packet has magic, version, index and CRC32 in eight bytes.
  All 45 erasure pairs are tested per scored row by interpolation with byte equality
  and SHA-256. Decoded rasters and trees are checked against clean decoding.
  CSV contains hashes, elevation and bottleneck RMSE, absolute-error p99, fraction
  of nonexact answers, and failure rate (missing or nonfinite answers).
* Runtime columns charge shared encoder work to each dependent row and all erasure
  checks to transport. They are not additive. Phase accounting uses process CPU plus
  child CPU including compilation and prior preflights. CPU at aggregation includes
  prior runs in cpu_seconds.log. Final process exit accounting is appended there.
  CUDA disabled. Audit hook and stat/lstat wrappers restrict data to the manifest
  and six named files. Pilot firewall events = 0. An initial
  import-only check blocked ancestor metadata before the allowlist was corrected.
  No protected data was accessed.

| CPU phase | Seconds | Cap |
|---|---:|---:|
| preflight | 24.755 | 90 |
| bypass | 20.489 | 150 |
| counterfactual | 39.091 | 420 |
| controls_and_evaluation | 5.256 | 180 |
| aggregation | 0.021 | 60 |

### Independent output audit

Recomputing the equal-tile means and decisions from all 948 CSV rows reproduced
the verdict. Cumulative CPU through that check was 89.940 s, including
preflights. Three Random-45 replicate timings fell below process-clock resolution
and read zero. They remain in the metric averages. The phase totals cover their work.
The initial import check logged 12 denied metadata checks before the pilot. The
corrected firewall logged zero events on all terrain runs and the CSV audit.
