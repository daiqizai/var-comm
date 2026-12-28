# R015-EXP1: Global Broadband Teleseismic P-Wave Instance Spatial Rotation vs `192D` Mixed-Bit Joint KLT

- **Dataset**: `DS-047` (`USGS ANSS ComCat` + `EarthScope FDSN` open broadband networks `IU, II, CU, IC, US, GT`, `2020–2025`, $M \ge 5.0$, strictly excluding Italy / `IV` network for `0` overlap with `DS-044`; `640` independent `30 km × 30 d` sequence-declustered earthquake clusters, `<= 1` station per cluster).
- **Closed Wire Budgets**: `20 B / 28 B / 44 B` (`8 B` header with `0xB5` magic, method ID, budget, public station slot for `K5` only, unused `event_slot_u16`, and `CRC-16/CCITT-FALSE` + `2 B` `fp16` Frobenius scale + `10 / 18 / 34 B` payload).
- **Competing Methods**: `K0_ZeroPayload`, `K1_Joint192_MixedBit_KLT`, `K2_Kronecker_SpaceTime_KLT`, `K3_FixedZNE_AsymTime_KLT`, `K4_VerticalOnly_Time_KLT`, `K5_StationPrior_StaticRot_KLT`, `K6_Fixed_3Axis_DCT`, `K7_Fixed_3Axis_Haar`, `K8_LearnedRotCodebook_1B_KLT`, `R1_2BAxis_PureRank1`, `R2_2BAxis_CanonicalFrame_MultiComp`, `R3_3BFullSO3_Rank2`, `R4_3BFullSO3_FreeMultiComp`, and `Diag_OracleFreeRot` (`0 B` diagnostic upper bound).
- **Reproduce**:
  ```bash
  SEMCOM_LOCAL_STATE_DIR=/path/to/local_state python3 -B rounds/R015/exp1_earthscope_pwave_polarization/run_exp1.py
  ```
