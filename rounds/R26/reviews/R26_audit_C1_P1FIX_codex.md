# Verdict — **REMAINING GAPS**

Independent forensic verification confirms **3/5 revisions fully closed**. Two residual issues prevent unconditional Phase-B ALOI-VIEW freeze certification under R25 Section 7.

### 1. Integrity and compute

| Check | Result |
|---|---|
| SHA-256 ledger, including `pilot_summary.json` | **12/12 PASS** |
| Compute budget | **236.7649 / 240 s — PASS** |
| All cumulative stage caps | **PASS** |
| Bootstrap draw SHA-256 | **Exact match** |
| Locked holdouts | **0/18 recorded, 0 accessed by auditor** |

The historical holdout counter is consistent with the inspected source. Independent historical access logs are unavailable.

### 2. Revision findings

| Revision | Verdict | Independent verification |
|---|---|---|
| P1-1 | **PASS** | Ordered and reversed decompositions and interaction CIs reproduced across all four levels. No affirmative pure-geometry overclaim. |
| P1-2 | **PARTIAL** | Genuine serialization, FP32 metadata, 1,536 zero-padding bits and metadata accounting verified. All 288 codec CI entries reproduced from 28,000 rows. Cooperation cost remains unaccounted for. |
| P1-3 | **PASS** | All 1,280 beta records, including 80 diagnostic records, reconcile with calibration utilities. All 8,000 diagnostic rows and 5,557 qualifying shuffle rows verified. |
| P2-1 | **PASS** | Exact R24 reference `0.6895421954213246`, difference `0.0`. Frozen and exploratory survival independently reconciled. |
| P2-2 | **PARTIAL** | Live R26 receipt and separate 5.4681-second stage charge verified. The original R25 probe receipt remains unavailable. |

### 3. Independently reproduced M1 results

| Component | Δκ₃ | Share |
|---|---:|---:|
| Rigid shared-phase constraint | 0.170372 | 28.83% |
| Relative-angle alignment | 0.201080 | 34.02% |
| Common-pose recalibration | 0.219589 | 37.15% |
| **Total** | **0.591040** | **100%** |

Reversed order assigns **4.87%** to recalibration and **95.13%** to receiver change.

**Interaction = −0.190793399**, paired 95% CI **[−0.252781349, −0.087069564]**.

Bootstrap SHA-256 matches exactly.

`084076b498da5f28fcf5865559e88fc96cd9e09aaece11c54daefba98d95e87f`

Independent H=16 enumeration reproduced **5,557 qualifying, 4,644 passing**, zero zero-gain exceptions, and minimum shuffle removal of **128.9136%**.

Numerical reproduction discrepancies are consistent with the ten-significant-digit utility exports. Beta calibration losses reconcile within \(9.1\times10^{-11}\). Raw logits were unavailable for independent refitting.

### 4. Remaining certification conditions

1. **P1-2:** Quantify cross-camera cooperation costs or explicitly restrict matched-rate claims to analytical simulations excluding cooperation overhead. The current Boolean cooperation flag is insufficient.
2. **P2-2:** Identify the R26 probe as a replacement measurement and formally document the missing historical receipt. R25 reported **83.83%**, whereas the new receipt records **84.54%**.

**Retain `PHASE_A_MIXED`. Withhold unconditional freeze certification pending these two bounded corrections.** The substantive numerical evidence withstands independent scrutiny.

No Git commands executed. Zero files written. Zero locked holdouts inspected.