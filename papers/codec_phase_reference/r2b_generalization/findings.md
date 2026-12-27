## B2 · Rate and low-SNR phase diagram

![Swin at k 32 loses binary and joint reliability below 4 dB. The K2 witness peaks at 4 dB. At 4 and 7 dB the k 16 mode has lower joint reliability than k 32 and k 64.](b2_phase.png)

**Figure 2.** Source-bootstrap 95% intervals, n = 174 per point. Panel D spaces real channel counts on a base-2 log axis. Lines connect tested settings for readability. [Editable SVG](b2_phase.svg)

{{b2}}

For k = 32, decreasing SNR from 4 to 1 to −2 dB took binary accuracy from 100% to 91.7% to 66.5%. Joint success fell faster, from 174 to 133 to 44 successes out of 174. At 1 dB, 41 frames failed after the complete discrete search and the exact same 41 failed after Adam. At −2 dB, refinement changed 129 failures to 130. The sign index alone remains above one even at −2 dB. The local index is 0.88 there and correctly triggers the pilot fallback. It misses the transition at 1 dB.

K₂ peaks at 4 dB for k = 32, while the numerator-scale information witness L₂ continues rising from 166.0 to 193.8 from 4 to 10 dB. The increase in 2ρ explains the fall in pilot-normalized K₂. There is no evidence in these numbers that higher SNR destroys physical information.

The 16, 32 and 64 real channels give 2,048, 4,096 and 8,192 complex symbols per frame. Dividing by 3 × 256² gives CBR 1/96, 1/48 and 1/24. Doubling k from 32 to 64 increases K₂ by factors of 1.31 at 4 dB and 1.24 at 7 dB, while the 45° frame metric already saturates. Halving k to 16 sharply lowers even known-phase PSNR. This is a property of the tested nested modes and their conditioning. A smooth power law in symbol count cannot be justified from these three rates. The four k = 32 B1 cells are reused here once.

## B3 · Coherence blocks and spatial support

Every cell uses 7 dB and 100 paired images. The two layouts assign all I/Q channels of a spatial site to one block. The partition shapes for G = 1, 2, 4, 8, 16 are 1×1, 1×2, 2×2, 2×4 and 4×4. Tile IDs use integer bins. Stride IDs use row and column residues modulo the two grid dimensions. The 2-block stride case alternates columns. At G = 1 both algorithms gave identical estimates and PSNR, a duplicate control.

![At fixed total length, the two-pass receiver loses reliability with increasing block count. At 512 symbols per block, reliability generally increases as channel count increases along with G.](b3_scaling.png)

**Figure 3.** Columns separate all-block absolute success from single-block precision modulo π. Vertical lines are source-bootstrap 95% intervals. G uses a base-2 log axis. [Editable SVG](b3_scaling.svg)

### Fixed total payload

{{B3_fixed_total}}

Changing G at k = 32 changes both per-block length and the number of unknowns. With contiguous tiles, joint success is 100% through four blocks, then 92% and 71%. Block precision degrades more gradually. As an example, at G = 16, 95.4% of tile blocks still choose the correct binary side. Requiring all sixteen blocks below 45° is much harder. Interleaving loses 13, 19 and 18 percentage points of joint success at G = 2, 4 and 8. At G = 16 the +3 point difference is inconclusive, even though the local precision loss remains evident.

### Fixed 512 symbols per block

{{B3_fixed_block}}

The G = 8, k = 32 point is shared between designs. Increasing G while keeping 512 symbols per block improves frame success from 29% to 66% to 92% for tiles. Stride gives 27%, 52% and 74%. This reverses the simple story that increasing G necessarily reduces reliability. It also rules out predicting performance by length alone. Yet G, the selected channels, total rate and codec fidelity change together. For tiles, known-phase PSNR rises from 14.80 to 18.49 to 26.58 dB. A causal penalty for extra phase coordinates cannot be identified from this sweep. That would require a separate intervention holding the representation fixed while varying which phases are revealed.

### Paired stride minus tile effects

{{paired}}

All entries are paired differences with 95% intervals. Equal symbol counts do not equalize spatial context. The strongest counterexample to the two-probe rule is G = 4, k = 32. Stride increases both true-alignment probes, yet loses 19 points of joint success and 3.63 dB. Probing a single wrong block with all its neighbors aligned can be a poor test of a search that starts with **all** neighbors misaligned.

### Exploratory error audit

{{pattern}}

Counts are frames out of 100. “Rescued” and “harmed” compare the complete coarse sweep with the same result after Adam. “All ≥135°” counts frames where every block is severely wrong. “Common offset” counts failed frames with every error within 45° of the circular mean error for that frame. Those columns can overlap. The common-offset diagnostic was added after seeing the stride failures. It uses test truth only for analysis. Nine of the 19 stride failures at G = 4 have every block ≥135° off, versus none for tiles. This is consistent with relative alignment surviving a shared direction error. Distinguishing local minima from incorrect global scoring would require additional score evaluations.

