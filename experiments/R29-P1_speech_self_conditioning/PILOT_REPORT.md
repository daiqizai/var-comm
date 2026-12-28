# R29-P1 (Blind-5) — Causal Linguistic Self-Conditioning Persistence After 400 ms Speech Outages

- **Verdict**: **`KILL_STOP_S2_NO_NATURAL_LATE_PERSISTENCE`**
- **Sample**: `240` fresh LibriSpeech utterances across `36` speakers (`129` `test-other` + `111` `test-clean`; `0` overlap with prior splits; `37` reserved speakers physically `0` B downloaded; `0/18` locked holdouts opened)
- **S1 Identifiability**: `enc_erased` bit-identity verified `240/240` (`max_abs_diff = 0.0`); natural gap substitutions = **`113`** utterances across **`36`** speakers (`102` clean-correct -> gap-substituted) -> **`S1=PASS`**
- **Cumulative Compute (Attempts 1 + 2)**: `844.10 s` (`14.068 / 15.0` GPU-min; Attempt 1 aborted & charged `532.05 s` + Attempt 2 batched `312.05 s`), `peak_alloc=4.680 GiB`, `peak_res=6.344 GiB`; self-replay `max_abs_diff = 0.000e+00`

## 1. Primary Endpoint: Late (`2–4 s`) & Early (`0–2 s`) Content-Word Substitution Excess

| Cohort | N utts (Spk) | Late Natural Excess (C2−C1) | Late Causal H1 Removed (C2−C3) | Late Acoustic Residual (C3−C1) | Early (0–2 s) Natural Excess (C2−C1) | Early Causal H1 Removed (C2−C3) | CTC Late Excess (C6E−C6C) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ALL_240_UTTS` | 240 (36) | -0.152 pp [-0.954, +0.623] | -0.457 pp [-1.719, +0.751] | +0.304 pp [-0.735, +1.343] | +2.112 pp [+0.939, +3.288] | +0.151 pp [-2.112, +2.219] | +0.152 pp [-0.479, +0.794] |
| `NATURAL_GAP_SUB_COHORT` | 113 (36) | +0.000 pp [-1.342, +1.347] | -0.326 pp [-2.098, +1.365] | +0.326 pp [-1.068, +1.829] | +4.262 pp [+2.405, +6.231] | +2.295 pp [-0.888, +5.243] | -0.326 pp [-1.466, +0.730] |

## 2. Deployable Controls (`Cond 4a/4b/4c` & `Cond 6 CTC`) + Wrong-History Probes (`Cond 5A/5B`)

| Cohort | Cond4a OmitGap Late Excess | Cond4b TsReset Late Excess | Cond4c SliceReset Late Excess | Cond5A WrongA Late Excess | Cond5B WrongB Late Excess | Whole WER (C1 / C2 / C3 / C4a / C4b / C4c / CTC-C / CTC-E) |
|---|---:|---:|---:|---:|---:|---|
| `ALL_240_UTTS` | +0.913 pp [-0.148, +2.031] | +1.218 pp [+0.155, +2.370] | +1.370 pp [+0.295, +2.553] | +2.283 pp [+0.442, +4.480] | +2.740 pp [+0.904, +4.724] | 12.15 / 15.72 / 18.67 / 21.78 / 25.50 / 20.85 / 6.15 / 10.38% |
| `NATURAL_GAP_SUB_COHORT` | +0.651 pp [-0.865, +2.326] | +1.629 pp [+0.000, +3.732] | +0.977 pp [-0.533, +2.963] | +1.629 pp [-0.690, +5.172] | +1.629 pp [-0.590, +4.096] | 11.52 / 16.68 / 18.13 / 22.38 / 26.98 / 20.51 / 5.62 / 10.53% |

## 3. S3 Semantic-Direction Screen (Excluding Literal Repetitions, Ties Counted)
- Divergent non-literal post-gap substitutions across Cond 5A vs 5B: **`231`** total (`aligned=142`, `opposite=85`, `tie=4`, `net_shift=+24.68 pp`; late `2–4 s` subset: `total=42`, `aligned=27`, `opposite=15`).
- Full divergent non-literal pairs exported to `s3_divergent_substitutions.json` for independent cross-model verification.
