# R015-EXP2: Clinical 12-Lead ECG Multi-View Third-Order Error Coupling, Unanimity-vs-Dissent Test & Equal-Byte Soft/Hard Fusion

- **Dataset**: `DS-048` (`PhysioNet PTB-XL v1.0.3`, DOI: `10.13026/6sec-a640`, CC-BY 4.0; `1,600` unique physical patients `patient_id`, strictly `<= 1` earliest clean record per patient, balanced `800 NORM + 800 MI` partitioned along disjoint official `strat_fold` into `800 dev_train + 320 dev_cal + 240 dev_eval + 240 holdout_locked`; all `3,200` `.hea + .dat` native 16-bit WFDB format-16 files SHA-256 & checksum verified).
- **Closed Wire Budget**: `27 B` distributed across 3 anatomically separated lead-group witnesses (`W1` Limb `{I,II,III,aVR,aVL,aVF}`, `W2` Anterior/Septal `{V1,V2,V3}`, `W3` Lateral `{V4,V5,V6}`), each sending a closed `9 B` frame (`8 B` header with `0xB6` magic, witness ID, mode, zero flags, unused `patient_slot_u16`, `CRC-16/CCITT-FALSE` + `1 B` payload).
- **Competing Fusion Rules**: `M1_BestSingleWitness_Chow`, `M2_FixedPair_Minimax`, `M3_RandomPair_Symmetric`, `M4_Hard_Majority_UnanimityFirst`, `M5_Hard_NaiveBayes_Indep`, `M6_Hard_PairwiseMaxEnt`, `M7_Hard_8State_EmpBayes`, and `M8_Soft8bit_LogOdds_Fusion` (plus `Diag_Centralized12Lead_Soft8bit_9B` diagnostic).
- **Reproduce**:
  ```bash
  SEMCOM_LOCAL_STATE_DIR=/path/to/local_state python3 -B rounds/R015/exp2_ptbxl_multiview_unanimity/run_exp2.py
  ```
