# Weak-user image delivery and matched ShiftRx reference

The fixed activity rules, receiver, source order and prior event bank come from main commit `fc38a19812f37e62dec89c161248801492dca62f`. [Access protocol](access_protocol.json) fixes the mask comparisons, missed-image output, image selection and test population. [Results and limitations](../../reports/inband_followup_20261129/README_zh.md) cover both requested comparisons.

## Rebuild the paired analysis from the released files

Run these commands from the repository root. Choose unused output directories. The statistics script reads native-image scores for every active event and substitutes that source's gray-image score on each missed delivery. Both channel draws and all activity patterns stay together within each resampled quartet.

```sh
results=reports/inband_followup_20261129
python experiments/inband-followup-20261129/weak_statistics.py \
  "$results/access/active_events.csv" "$results/access/frame_decisions.csv" \
  "$results/access/common500.json" /tmp/inband_weak_statistics
python experiments/inband-followup-20261129/shift_reference.py \
  reports/inband_image_frontiers_20261128 /tmp/inband_shift_reference
```

The ShiftRx script validates parent file hashes, frame length, source coverage and measured unit frame energy. It prepares the local reference scores and test conditions. The external receiver has no measured rows.

## Original A800 run

The deployed source directory is `/mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/analysis/var_comm_inband_followup_20261129`. It loads the frozen dependencies from the adjacent November 28 experiment. The scientific entry point is `access_receive.py`. The original invocation was `python launch_access.py 2`, using GPU 2, the registered project environment, and a fresh output directory. Its receipts and hashes are recorded in the [released ledger](../../reports/inband_followup_20261129/access/ledger.json).

`access_display.py` assembles the PNGs and event-specific measurements into the contact sheet. `access_audit.py` checks the prior mask decisions, denominator, actual exit, image hashes and delivery qualification in the deployed layout. Frozen weights and large runtime dependencies remain at their existing PFS locations.
