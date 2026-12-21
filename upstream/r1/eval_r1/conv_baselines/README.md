# Conventional link evaluation

Run `bash evaluate.sh` from this directory for a fresh evaluation or to resume incomplete jobs. The script sources `env_conv.sh`, which loads the frozen environment and redirects temporary files and caches to `runtime_r1/eval_conv`. It runs one 24-worker process pool, with one CPU thread per codec and one scorer on physical GPU 1. The AlexNet checkpoint, VVEnc and LDPC library are read through the frozen environment. The retry passes only schedule jobs that have neither a committed result nor a complete staging file.

To regenerate the reports from committed jobs, run the following after the evaluation stops.

```bash
source env_conv.sh
"$PY" report.py
sha256sum --check SHA256SUMS
```

## Scope and pairing

The canonical matrix in `suites.py` has 232 suite points and 6,848 distinct jobs covering 705,384 displayed frames. C1 uses three static and five fading seeds for B1–B5. VVC uses one static and three fading seeds. C2 uses three fading seeds and one static seed. C3 uses all three seeds on each axis, varying one factor at a time. Its pilot, K1=1, 8×4, error-free control uses the corresponding C1 subset. C4 uses three seeds except for VVC, which uses seed 0. The VVC allocation follows the 120-frame Foreman timing in the audit. C2 and C3 keep their full requested VVC coverage.

In `results_conv_r1.json`, each point contains a condition, ordered clip names, seed indices, job IDs, means and metric arrays. For each metric, entry [i][j] pairs clip i and seed j. Join on split, name, seed, regime and radio settings. Compare only shared seeds. Do not count shared jobs in overlapping suites as independent observations. The audit records how many jobs are complete. Null cells can be pending or undefined when a run sends no packets. Inspect the packets matrix to distinguish them.

Each job is stored as `$CONV/jobs/<job_id>.json`. It includes the full job specification, frame log, per-frame distortion scores, clip-level metrics, elapsed time and packet-cache counts. Job IDs hash the canonical settings. Changing implementation choices requires a fresh cache. A staging JSON is published only after the two arrays finish writing. GPU scoring atomically commits the final job before removing its temporary arrays.

## Link and source decisions

The controller maps delayed effective SINR to the largest supported MCS after subtracting pilot penalty and a fixed margin. Static headroom is 1.95 dB with initial OLLA offset +1 dB. Fading uses 1.25 + 7.5(1 − ρ²) dB and initial offset zero. These are engineering choices. The 5% target controls the ACK and NACK steps. It does not impose a measured 5% error rate. B4 uses combined thresholds. H.265 Two-Stage uses first-slot feedback for its base controller and a separate second-slot controller. On a first NACK, the frozen IR call replays the deterministic first sub-slot and combines RV2. The first transmission is charged once. An enhancement requires a lower QP, a legal same-scale P-picture and enough capacity. Failure to deliver the refinement leaves the base display intact.

All arms try scales in descending order and send headers and parameter sets at scale changes. VVC retains a feasible previous-QP P-picture and starts a new IDR when the QP changes. B1 advances even after a lost packet and rejects dependent data through the scheduled recovery boundary. Other arms commit on observed receiver success. Feedback flips come from the frozen per-trace generator. Reference rejection is distinct from failed TB CRC.

`fast_fit` checks the frozen binary-search path. The result is the frozen algorithm's choice, which need not be the global minimum for a nonmonotonic length curve. On Foreman frame 8 at quarter resolution, the AVC lengths at QP 45, 46 and 47 are 188, 189 and 173 bytes. With a 188-byte budget, the adjacent pair at 46 and 47 gives the wrong answer. Run `validate_search.py` for this regression and the OLLA step tests. A two- or three-trial guarantee would be unsafe. The cache reuses encoded access units on matching raw histories, scales and QPs within one clip and codec. VVC can batch fixed-QP low-delay continuations, with reuse conditional on the exact committed prefix. Only the current frame's packet enters a decision. Each new P replay checks its prefix byte-for-byte. A failed check aborts the batch before staging the affected job. Repeated 64×64 x265 probes showed allocation-dependent replay in the frozen build. The retry environment sets glibc MALLOC_PERTURB_=255 to initialize new memory consistently.

## Metric conventions

Frame-mean PSNR uses peak 255. YUV PSNR averages I420 component PSNRs with weights 6, 1, 1. Full-size reconstructions use decoded planes, including 10-to-8-bit rounding for VVC. Scaled displays and the initial gray display use I420 converted from final RGB. RGB MS-SSIM and AlexNet LPIPS use displayed RGB8, with TF32 disabled. Quality and charged RE means weight each clip-seed equally. The pilot charge applies on every source frame. Final BLER counts failed final base CRCs divided by transmitted base packets. Scale shares pool base attempts and sum to 100 percent when defined. Holds are counts per clip and partition into CRC, reference rejection and overflow. Missing enhancements are not display holds.

Figure filenames use zero-based indices. The two TDL-A scenes use frame 18. The FourPeople blockage example uses frame 6, with 11.68 dB mean attenuation. PNGs are lossless RGB display samples at native resolution.
