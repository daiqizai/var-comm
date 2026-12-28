# Uniform quota curve and packet inversion without cached side information

This extension contains studies 106 to 109. [The protocols](protocols/) are dated project notes. The new results are exploratory. The previous source tables and comparator outcomes were already known. The input credits, transformations and acquisition limits are in [SOURCES.md](../SOURCES.md).

## Quick checks

Run from the extension directory, with assertions enabled. Python 3.10 or later with only its standard library is sufficient for the first command. See the parent directory for the full numerical environment.

```bash
python3 -B verify_extension.py
bash decoder/validate.sh
```

The second command requires NumPy and a C++17 compiler. It exercises synthetic cases with an arbitrary-precision reference. The full decoder is a single [C++17 header](decoder/receiver.hpp). Its [example](decoder/example.cpp) builds without Python. Its [notes](decoder/README.md) describe the field interface, inputs, count storage, restrictions and benchmarks.

## End-to-end reconstruction of these studies

Use the pinned environment from the parent folder. Set VAR_PY to the absolute path of its interpreter when it is not on PATH. GNU g++, Bash and Linux were used for this release. Use a new destination. The scripts create it and retain the generated wire streams and predicted actions there.

```bash
run="$(mktemp -d)"
bash rerun.sh .. "$run/packet"
bash decoder/validate.sh "$run/packet"
"${VAR_PY:-python3}" -B tools/plot.py "$run/figs"
```

The packet stage uses six concurrent single-thread participant folds. It starts from the preserved windows, earlier calibration weights for the common-weight comparison, and trial-level packet attempts in the replication package. It needs no archived predictions, external network or GPU. The ten CSV results are compared byte for byte. The decoder checks compare the precise stream digests, action indices, mandatory payloads and any declared records. Clock measurements can vary. A complete run was repeated in fresh staged trees, including rebuilding the shared libraries. Each of the ten tables, the original sender decisions across all 12 held-out folds against their precursors, and the packet stream hashes were checked. The final independent decoder was run twice on the same reference streams.

## Theory

* math/curve.py generates six tables for Theorem 8. Inputs to the discrete hull comparisons are integer weights and the comparisons with the analytic curve use real arithmetic. Arithmetic for precision.csv uses 70 decimal digits. The bound in the paper is analytic.
* math/prices.py generates three further tables including the two-row counterexample. It uses a direct enumeration of declaration sets for the alternative decoder. The finite counterexample is intentional. The uniform error is a bound on probability, with the multiplier of 100 needed to obtain percentage points.
* math/tables/knots.csv and rare.csv show the scale of vanishing quotas. tools/plot.py computes the curves for Figure 2 with the same function and writes both vector and raster files.
* The first implementation of the upper and lower bracketing results remains in the parent math directory for provenance. The proof and the tighter bracket in the current manuscript supersede those numerical values.

## Packet study

Each prefix is a pair of bytes. The old mandatory features include three prefixes and one residual byte, giving 56 bits plus six Hamming distances. The auxiliary record contributes 16 bits and six distances. All receiver calculations discard the prefix from six seconds earlier. We keep the original windows to avoid changing the population and use fixed slot order. The earlier cache-conditioned comparison is a reweighting on a common definition of opportunity. It does not assert that the physical slots match between protocols.

* In tools/link.py, each link trial uses its observed start counts and the exact 97-query calendar. Each trial gets equal weight. In tables/weights.csv, first_only and second_only refer to the physical slot received alone by the indicated attempt. tools/stats.py divides by every source tick. Select mode fixed for current fragment in slot one, swapped for slot two and common for earlier exposures. Consult tables/people.csv and trials.csv for the separate contribution and link records.
* In tables/summary.csv, local refits the full model without O. The original case uses the previous sender target and forbids declarations when the local full decision differs. In no_veto every fitting record is sent and that disagreement counts against both codes. In the latter two arms the original sender has private information. Here failed_declaration counts a disagreement on a correctly decoded record. It is never a damaged record. The original case can restrict more rows than a comparator with exact knowledge of which declarations can pass the check.
* The development sample consists of participants outside a held-out fold. The two candidate codes have distinct action models and block assignments. Both use the same declared records one input at a time. Receiver predictions are recomputed from reconstructed bytes. The primary switch uses ridge regression. In tools/controls.py the two tree predictors each have 64 trees, depth at most 16, minimum leaf size 20 and 32 candidate features. The alternate linear classifiers use inverse penalty 0.01. Two predictors additionally use the one-hot top action of the old reader. All are fit on development erasures on rows that can declare. They predict either the sender's label or its position in the receiver ranking.
* tools/strong.py selects the best switch per participant in hindsight among six choices. The joint-minus-selected agreement gain is best in tables/oracle.csv. The column same preserves the joint code on all other inputs. It isolates the supported erasures with those same selected predictors. The selector is an oracle over the listed menu. It is not an implementable prediction rule. The 10,000 paired resamples hold fits and link trials fixed. All intervals are pointwise, with no correction for selecting among analyses. tables/lookup.csv uses the fold and all seven restored data bytes to count conflicting labels. These floors are much smaller than fitted-model differences.
* tables/audits.csv and budgets.csv give every fitted address allocation and packet hash. A complete set of streams is generated by tools/transmit.py in the run directory. The reference decoder with the previous prefix complemented shares code with the encoder. The compact decoder uses polynomial division and has no dependency on that implementation.
* Code comparisons assume fixed roles, shared weights and an integrity-or-erasure channel. The clock results concern a host implementation only. No device-level performance, energy saving, transfer guarantee or clinical inference follows.

All changes in the present version, including proofs, experiments, C++ code and text, involved OpenAI Codex (GPT-6). The paper includes its own disclosure. Independent review of the mathematics and claims is still needed.
