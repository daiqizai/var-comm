# R46-V0 Independent Audit Amendment (`R46-AUDIT` `PASS_WITH_AMENDMENTS`)

- **Audit Reference**: [`rounds/R46/reviews/R46_audit_codex.md`](../../rounds/R46/reviews/R46_audit_codex.md) §§13–16 (`6/6` ledger files, checkpoint SHA-256, all `10` per-scale entropies to `<= 3.55e-15`, all `35` Walsh–Hadamard vs direct $4096^2$ BSC geometry rows to `<= 2.89e-15`, and all `21` BPSK/AWGN rows to `<= 2.22e-16` independently verified!).
- **Integrity Policy**: Original `REPORT.md`, `run_r46_v0.py`, CSVs, and `sha256_ledger.json` are preserved verbatim untouched; this attributed amendment corrects all five methodological & reporting items identified in `R46-AUDIT` §§14–16.

---

## Mandatory Corrections

1. **Cross-Assignment AWGN Source Pairing Discrepancy (`REPORT.md:50`) & Common-Source Verification (`R46-AUDIT` §§16.2–16.3)**:
   - In `run_r46_v0.py`, resetting the RNG and calling `rng.choice(V, p=p_scale6[perm])` separately for each assignment preserved identical marginal source distributions and identical Gaussian noise realizations, and properly paired Hard/MAP/MMSE **within** each assignment, but drew **different original token identities** across assignments (`0/4096` identical source tokens for `PCA-2opt` vs Native; `2/4096` for `RSGP-2opt` vs Native).
   - **Independent Common-Source Verification (`R46-AUDIT` §16.3)** — drawing identical original token IDs and identical Gaussian noise across all mappings and encoding each source through its inverse permutation confirms that the directional finding fully survives:
     | SNR (dB) | Native MMSE (Emp.) | Published PCA-2opt MMSE | **Common-Source PCA-2opt MMSE** | **Extra Reduction Over Native MMSE (PCA / RSGP)** |
     |---:|---:|---:|---:|---|
     | `-2.0` | `0.485264` | `0.446874` | **`0.446475`** | **`-7.99%` / `-6.96%`** |
     | `0.0` | `0.408848` | `0.361097` | **`0.361183`** | **`-11.66%` / `-10.13%`** |
     | `+2.0` | `0.267145` | `0.224368` | **`0.226201`** | **`-15.33%` / `-13.46%`** |
     | `+4.0` | `0.111059` | `0.089657` | **`0.091673`** | **`-17.46%` / `-15.56%`** |
2. **FEC Code-Rate Terminology (`REPORT.md:13, 26`)**:
   - Under an ideal marginal source-coding model within a fixed `432`-channel-use budget at Scale 6 (`36 * H_6 = 424.93 bits`, leaving `7.07 bits = 1.6364%` marginal redundancy), $H_6 / 12 \approx 0.983636$ is the approximate **minimum required channel-code rate** (not "maximum FEC code rate"), corresponding to a maximum nominal parity fraction of `1.6364%`.
3. **Native Codebook Z-Score & Permutation Description (`REPORT.md:43`)**:
   - The exact z-score of native `d1^2 = 1.248709` against `50` random permutations (`1.251114 ± 0.001594`) is **`-1.51`** (specifically `-1.5087`, not `-1.49`).
4. **Native MMSE Reduction Range (`REPORT.md:60`)**:
   - Across the four displayed SNRs (`-2, 0, +2, +4 dB`), Bayesian MMSE on native indices reduces MSE by **`31.81%` to `48.30%`** (including `+4 dB: 31.81%`, which was omitted by the earlier `38%–48%` range).
5. **Claim Calibration: "Complementary" Rather Than "Genuinely Additive" (`REPORT.md:60`)**:
   - Under common-source pairing, Hard-decision reassignment gain exceeds MMSE reassignment gain by `0.0586, 0.0552, 0.0320, 0.0132` squared-L2 units across `-2..+4 dB`, showing non-zero interaction. Replace *"genuinely additive"* with ***"complementary — static index reassignment retains `-7.0%` to `-17.5%` incremental MSE reduction on top of exact Bayesian MMSE at zero extra channel bits (requiring an identical pre-agreed `4,096`-entry lookup table at both endpoints)"***. Codebook-level MSE does not by itself establish downstream pixel or semantic readability improvements.
